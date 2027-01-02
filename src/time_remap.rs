//! Time remapping: the speed curve, the frames it selects, the pictures built
//! between them and the audio stretched to match.
//!
//! The module holds:
//!
//! * [`SpeedRamp`] — the curve that says how fast the source travels, which
//!   way it travels and where the picture is held still.
//! * [`RampLayout`] — that curve measured against the output timeline.
//! * [`FrameSample`] — the source frames one output frame is built from.
//! * [`Picture`] — a picture whose samples are held at 16-bit precision.
//! * [`Flow`], [`MotionPair`] and [`Occlusion`] — the motion between two
//!   pictures and the places where the two do not agree.
//! * [`StretchPlan`] — the frames a time-stretch reads and writes, matched to
//!   one another so that the waveform stays whole.
//! * [`PhasePlan`] — the frames a time-stretch reads and writes, rebuilt from
//!   their own parts so that the pitch stays whole.
//!
//! # The curve
//!
//! A curve is a list of segments laid end to end on the source timeline. A
//! segment plays a stretch of the source at a speed that may change across
//! it, and the shape of that change is either a straight line or a smooth
//! curve through four points. The speed is a magnitude, so it may be any size
//! the caller asks for: the module holds no ceiling and no floor on it. A
//! segment that runs backwards is written the same way as one that runs
//! forwards, with the direction carried by the segment itself.
//!
//! The time a curve takes is integrated exactly. The mean of a segment is the
//! integral of its speed over the segment, and a constant speed, a straight
//! line and a smooth curve all integrate in closed form, so the length of the
//! output timeline is a number that can be checked against a sum rather than
//! against a tolerance. The same holds for the place on the output timeline
//! where any given moment of the source is shown.
//!
//! # The pictures
//!
//! Two pictures are mixed by blending them, and two pictures with a known
//! motion between them are mixed by moving each one along its own motion and
//! mixing them where both of them can be believed. The motion is measured
//! with a pyramid of the two pictures, a block search at each level of it and
//! a Lucas-Kanade pass that carries the motion down to a part of a pixel. The
//! motion is measured in both directions, and the places where the two
//! directions disagree are the places where one picture shows something the
//! other does not; those places are masked out, so a picture that moves into
//! the space a hidden picture left behind is taken from the picture that can
//! be seen.
//!
//! # The audio
//!
//! The audio is stretched in one of two ways. In the first, the frames of the
//! source are read a little ahead of where they are wanted and matched to the
//! frame before them, so that laying one over the other does not break the
//! waveform up. In the second, each frame is taken apart into the parts it is
//! made of, the parts are carried forward at the rate they were found at, and
//! the frames are put back together further apart than they were read. The
//! first keeps the waveform whole and the second keeps the pitch whole; both
//! hold the length of the output to the sample.
//!
//! # Precision
//!
//! Pictures are held at 16-bit precision. Every blend, every motion estimate
//! and every picture built between two frames carries its arithmetic at a
//! wider precision and rounds once, at the end, so a difference that no
//! 8-bit picture could hold survives the whole chain.
//!
//! # Purity
//!
//! The module holds no unsafe code, starts no program, depends on no crate
//! beyond the standard library, reads no clock and writes no file: the same
//! curve and the same pictures always produce the same result.

use std::cmp::Ordering;
use std::fmt;

// ---------------------------------------------------------------------------
// The refusal
// ---------------------------------------------------------------------------

/// Why a time-remapping operation was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimeRemapError {
    /// The curve does not describe the operation that was asked of it.
    Invalid(String),
    /// Two pictures, or a picture and a setting, do not have the same shape.
    Shape(String),
}

impl fmt::Display for TimeRemapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TimeRemapError::Invalid(text) => write!(f, "the curve is not allowed: {text}"),
            TimeRemapError::Shape(text) => write!(f, "the shapes do not agree: {text}"),
        }
    }
}

impl std::error::Error for TimeRemapError {}

fn invalid(text: impl Into<String>) -> TimeRemapError {
    TimeRemapError::Invalid(text.into())
}

fn mismatch(text: impl Into<String>) -> TimeRemapError {
    TimeRemapError::Shape(text.into())
}

// ---------------------------------------------------------------------------
// The curve
// ---------------------------------------------------------------------------

/// The shape a speed follows across a segment of the source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RampShape {
    /// The speed changes at a constant rate from one end of the segment to
    /// the other.
    Linear,
    /// The speed follows a smooth curve through four points: the speed at the
    /// start of the segment, a control speed a third of the way along it, a
    /// control speed two thirds of the way along it, and the speed at the end
    /// of the segment. A curve whose control speeds match the ends of the
    /// segment eases in and out of the change.
    Bezier { first: f64, second: f64 },
}

/// How the speed changes across a segment of the source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpeedProfile {
    /// The same speed for the whole segment.
    Constant(f64),
    /// A speed that runs from one value to another in the given shape.
    Ramp {
        from: f64,
        to: f64,
        shape: RampShape,
    },
}

/// The four coefficients of the cubic a smooth speed curve is written as.
fn bezier_coefficients(v0: f64, v1: f64, v2: f64, v3: f64) -> (f64, f64, f64, f64) {
    (
        v0,
        3.0 * (v1 - v0),
        3.0 * (v0 - 2.0 * v1 + v2),
        -v0 + 3.0 * v1 - 3.0 * v2 + v3,
    )
}

impl SpeedProfile {
    /// The speed at the given place in the segment, where zero is the start of
    /// the segment and one is its end.
    pub fn speed_at(&self, place: f64) -> f64 {
        match *self {
            SpeedProfile::Constant(speed) => speed,
            SpeedProfile::Ramp { from, to, shape } => match shape {
                RampShape::Linear => from + (to - from) * place,
                RampShape::Bezier { first, second } => {
                    let rest = 1.0 - place;
                    rest * rest * rest * from
                        + 3.0 * place * rest * rest * first
                        + 3.0 * place * place * rest * second
                        + place * place * place * to
                }
            },
        }
    }

    /// The exact integral of the speed across the whole segment, which is the
    /// mean speed of the segment.
    pub fn mean(&self) -> f64 {
        self.integral(0.0, 1.0)
    }

    /// The exact integral of the speed across part of the segment.
    pub fn integral(&self, low: f64, high: f64) -> f64 {
        match *self {
            SpeedProfile::Constant(speed) => speed * (high - low),
            SpeedProfile::Ramp { from, to, shape } => match shape {
                RampShape::Linear => {
                    from * (high - low) + (to - from) * (high * high - low * low) * 0.5
                }
                RampShape::Bezier { first, second } => {
                    let (c0, c1, c2, c3) = bezier_coefficients(from, first, second, to);
                    c0 * (high - low)
                        + c1 * (high * high - low * low) * 0.5
                        + c2 * (high * high * high - low * low * low) / 3.0
                        + c3 * (high * high * high * high - low * low * low * low) * 0.25
                }
            },
        }
    }

    /// The slowest speed the profile takes anywhere in the segment.
    pub fn slowest(&self) -> f64 {
        match *self {
            SpeedProfile::Constant(speed) => speed,
            SpeedProfile::Ramp { from, to, shape } => match shape {
                RampShape::Linear => from.min(to),
                RampShape::Bezier { first, second } => {
                    let (_, c1, c2, c3) = bezier_coefficients(from, first, second, to);
                    let mut slowest = from.min(to);
                    for place in critical_places(c1, c2, c3) {
                        if place > 0.0 && place < 1.0 {
                            let value = self.speed_at(place);
                            if value < slowest {
                                slowest = value;
                            }
                        }
                    }
                    slowest
                }
            },
        }
    }

    /// The place in the segment where the given share of the segment's own
    /// output time has been used.
    fn place_at_share(&self, share: f64, mean: f64) -> f64 {
        match *self {
            SpeedProfile::Constant(_) => share,
            SpeedProfile::Ramp { from, to, shape } => match shape {
                RampShape::Linear => {
                    // The share is the integral of a straight line, which is a
                    // quadratic in the place; the root inside the segment is
                    // the place that share names.
                    let curve = (to - from) * 0.5;
                    let straight = from;
                    let wanted = -share * mean;
                    if curve.abs() <= f64::EPSILON * straight.abs().max(1.0) {
                        return share;
                    }
                    let root = straight * straight - 4.0 * curve * wanted;
                    if root < 0.0 {
                        return self.place_by_search(share, mean);
                    }
                    let root = root.sqrt();
                    let first = (-straight + root) / (2.0 * curve);
                    let second = (-straight - root) / (2.0 * curve);
                    for candidate in [first, second] {
                        if candidate >= 0.0 && candidate <= 1.0 {
                            return candidate;
                        }
                    }
                    self.place_by_search(share, mean)
                }
                RampShape::Bezier { .. } => self.place_by_search(share, mean),
            },
        }
    }

    /// The place in the segment where the given share of the segment's own
    /// output time has been used, found by searching the segment.
    fn place_by_search(&self, share: f64, mean: f64) -> f64 {
        let mut low = 0.0;
        let mut high = 1.0;
        let mut steps = 0;
        while high - low > f64::EPSILON && steps < 128 {
            let middle = 0.5 * (low + high);
            if self.integral(0.0, middle) / mean < share {
                low = middle;
            } else {
                high = middle;
            }
            steps += 1;
        }
        0.5 * (low + high)
    }
}

/// The places inside a segment where a cubic speed curve turns around.
fn critical_places(c1: f64, c2: f64, c3: f64) -> Vec<f64> {
    let mut places = Vec::new();
    // The derivative of the cubic is a quadratic: c1 + 2*c2*u + 3*c3*u^2.
    let a = 3.0 * c3;
    let b = 2.0 * c2;
    let c = c1;
    if a.abs() <= f64::EPSILON {
        if b.abs() > f64::EPSILON {
            places.push(-c / b);
        }
        return places;
    }
    let root = b * b - 4.0 * a * c;
    if root < 0.0 {
        return places;
    }
    let root = root.sqrt();
    places.push((-b + root) / (2.0 * a));
    places.push((-b - root) / (2.0 * a));
    places
}

/// Which way a segment plays its own source material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// The source plays from the start of the segment towards its end.
    Forward,
    /// The source plays from the end of the segment back towards its start.
    Reverse,
}

/// One piece of a speed curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RampSegment {
    /// A stretch of the source that plays at a speed that may change across
    /// it.
    Play {
        /// The source time the stretch starts at.
        start: f64,
        /// The source time the stretch ends at.
        end: f64,
        /// The direction the source travels in.
        direction: Direction,
        /// How the speed changes across the stretch.
        profile: SpeedProfile,
    },
    /// One frame of the source held still on the output.
    Hold {
        /// The source time of the frame that is held.
        at: f64,
        /// How long the frame is held, in output seconds.
        seconds: f64,
    },
}

impl RampSegment {
    /// The source time the segment starts at.
    pub fn source_start(&self) -> f64 {
        match *self {
            RampSegment::Play { start, .. } => start,
            RampSegment::Hold { at, .. } => at,
        }
    }

    /// The source time the segment ends at.
    pub fn source_end(&self) -> f64 {
        match *self {
            RampSegment::Play { end, .. } => end,
            RampSegment::Hold { at, .. } => at,
        }
    }

    /// The output time the segment takes.
    pub fn output_length(&self) -> f64 {
        match *self {
            RampSegment::Play {
                start,
                end,
                profile,
                ..
            } => (end - start) * profile.mean(),
            RampSegment::Hold { seconds, .. } => seconds,
        }
    }
}

/// A curve that says how fast the source travels, which way it travels and
/// where the picture is held still.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeedRamp {
    segments: Vec<RampSegment>,
}

impl SpeedRamp {
    /// A curve with no segments.
    pub fn new() -> SpeedRamp {
        SpeedRamp {
            segments: Vec::new(),
        }
    }

    /// A curve that plays the whole source forwards at one speed.
    pub fn constant(duration: f64, speed: f64) -> Result<SpeedRamp, TimeRemapError> {
        let mut ramp = SpeedRamp::new();
        ramp.push(RampSegment::Play {
            start: 0.0,
            end: duration,
            direction: Direction::Forward,
            profile: SpeedProfile::Constant(speed),
        })?;
        Ok(ramp)
    }

    /// A curve that plays the whole source backwards at one speed.
    pub fn reversed(duration: f64, speed: f64) -> Result<SpeedRamp, TimeRemapError> {
        let mut ramp = SpeedRamp::new();
        ramp.push(RampSegment::Play {
            start: 0.0,
            end: duration,
            direction: Direction::Reverse,
            profile: SpeedProfile::Constant(speed),
        })?;
        Ok(ramp)
    }

    /// The segments of the curve, in the order they play.
    pub fn segments(&self) -> &[RampSegment] {
        &self.segments
    }

    /// Adds a segment to the end of the curve, checking that it follows the
    /// one before it and that it can be played.
    pub fn push(&mut self, segment: RampSegment) -> Result<(), TimeRemapError> {
        match segment {
            RampSegment::Play {
                start,
                end,
                profile,
                ..
            } => {
                if !start.is_finite() || !end.is_finite() {
                    return Err(invalid("a stretch of the source needs a finite place"));
                }
                if end <= start {
                    return Err(invalid("a stretch of the source must end after it starts"));
                }
                if !profile.mean().is_finite() || profile.mean() <= 0.0 {
                    return Err(invalid(
                        "a stretch of the source must take some time on the output",
                    ));
                }
                if !profile.slowest().is_finite() || profile.slowest() < 0.0 {
                    return Err(invalid("a speed cannot be negative"));
                }
            }
            RampSegment::Hold { at, seconds } => {
                if !at.is_finite() || !seconds.is_finite() {
                    return Err(invalid("a held frame needs a finite place and length"));
                }
                if seconds <= 0.0 {
                    return Err(invalid("a held frame must be held for some time"));
                }
            }
        }
        if let Some(previous) = self.segments.last() {
            if segment.source_start() < previous.source_end() {
                return Err(invalid(
                    "a segment must follow the one before it on the source",
                ));
            }
        }
        self.segments.push(segment);
        Ok(())
    }

    /// The curve measured against the output timeline.
    pub fn layout(&self) -> RampLayout {
        RampLayout::build(&self.segments)
    }
}

/// What the output timeline shows at one place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceMoment {
    /// The time on the source timeline that is shown.
    pub source_time: f64,
    /// The direction the content travels in.
    pub direction: Direction,
    /// Whether the content is held still rather than moving.
    pub held: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct LayoutPiece {
    base: f64,
    length: f64,
    segment: RampSegment,
}

/// A curve measured against the output timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct RampLayout {
    pieces: Vec<LayoutPiece>,
    output_duration: f64,
}

impl RampLayout {
    fn build(segments: &[RampSegment]) -> RampLayout {
        let mut pieces = Vec::with_capacity(segments.len());
        let mut base = 0.0;
        for segment in segments {
            let length = segment.output_length();
            pieces.push(LayoutPiece {
                base,
                length,
                segment: *segment,
            });
            base += length;
        }
        RampLayout {
            pieces,
            output_duration: base,
        }
    }

    /// The length of the output timeline, in seconds.
    pub fn output_duration(&self) -> f64 {
        self.output_duration
    }

    /// The output timeline pieces as `(output_start, output_length, segment)`.
    pub fn layout_segments(&self) -> Vec<(f64, f64, RampSegment)> {
        self.pieces
            .iter()
            .map(|piece| (piece.base, piece.length, piece.segment))
            .collect()
    }

    /// The source time shown at the given place on the output timeline.
    pub fn source_at(&self, position: f64) -> Option<SourceMoment> {
        if self.pieces.is_empty() || !position.is_finite() {
            return None;
        }
        let place = position.clamp(0.0, self.output_duration);
        for piece in &self.pieces {
            if piece.length <= 0.0 {
                continue;
            }
            if place < piece.base || place > piece.base + piece.length {
                continue;
            }
            return Some(self.moment_of(piece, place));
        }
        None
    }

    /// The place on the output timeline where the content at the given source
    /// time is shown.
    pub fn position_of_source(&self, source_time: f64) -> Option<f64> {
        if !source_time.is_finite() {
            return None;
        }
        for piece in &self.pieces {
            match piece.segment {
                RampSegment::Play {
                    start,
                    end,
                    direction,
                    profile,
                } => {
                    if source_time < start || source_time > end {
                        continue;
                    }
                    let place = (source_time - start) / (end - start);
                    let share = profile.integral(0.0, place) / profile.mean();
                    let share = match direction {
                        Direction::Forward => share,
                        Direction::Reverse => 1.0 - share,
                    };
                    return Some(piece.base + piece.length * share);
                }
                RampSegment::Hold { at, .. } => {
                    if (source_time - at).abs() <= f64::EPSILON * at.abs().max(1.0) {
                        return Some(piece.base);
                    }
                }
            }
        }
        None
    }

    /// The moment shown by a piece of the output timeline.
    fn moment_of(&self, piece: &LayoutPiece, position: f64) -> SourceMoment {
        match piece.segment {
            RampSegment::Play {
                start,
                end,
                direction,
                profile,
            } => {
                let share = if piece.length > 0.0 {
                    (position - piece.base) / piece.length
                } else {
                    0.0
                };
                let share = match direction {
                    Direction::Forward => share,
                    Direction::Reverse => 1.0 - share,
                };
                let place = profile.place_at_share(share.clamp(0.0, 1.0), profile.mean());
                SourceMoment {
                    source_time: start + place * (end - start),
                    direction,
                    held: false,
                }
            }
            RampSegment::Hold { at, .. } => SourceMoment {
                source_time: at,
                direction: Direction::Forward,
                held: true,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// The frames
// ---------------------------------------------------------------------------

/// One frame of the output timeline and the source frames it is built from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSample {
    /// The frame's place in the output timeline.
    pub output_index: u64,
    /// The time on the output timeline the frame starts at.
    pub output_time: f64,
    /// The time on the source timeline that is shown.
    pub source_time: f64,
    /// The source frame that is shown.
    pub source_frame: u64,
    /// The source frame that follows it.
    pub next_source_frame: u64,
    /// How far the content sits between the two source frames.
    pub fraction: f64,
    /// The direction the content travels in.
    pub direction: Direction,
}

/// The frames the output timeline shows, one for each output frame.
pub fn sample_frames(
    layout: &RampLayout,
    source_frames: u64,
    source_rate: f64,
    output_rate: f64,
) -> Result<Vec<FrameSample>, TimeRemapError> {
    if source_frames == 0 {
        return Err(invalid("the source must hold at least one frame"));
    }
    if !source_rate.is_finite() || source_rate <= 0.0 {
        return Err(invalid("the source must run at a positive rate"));
    }
    if !output_rate.is_finite() || output_rate <= 0.0 {
        return Err(invalid("the output must run at a positive rate"));
    }
    let duration = layout.output_duration();
    let count = if duration <= 0.0 {
        0
    } else {
        let raw = duration * output_rate;
        let slack = raw.abs() * 1e-12;
        ((raw - slack).ceil().max(0.0)) as u64
    };
    let last_source = source_frames - 1;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(usize::try_from(count).map_err(|_| invalid("frame count overflow"))?)
        .map_err(|_| invalid("cannot allocate the frame timeline"))?;
    for index in 0..count {
        let output_time = index as f64 / output_rate;
        let moment = match layout.source_at(output_time) {
            Some(moment) => moment,
            None => continue,
        };
        let place = moment.source_time * source_rate;
        let frame = if moment.held {
            // A held frame shows the frame it holds, which is the one nearest
            // to it rather than the one it falls inside.
            let nearest = place.round();
            if nearest <= 0.0 {
                0
            } else if nearest >= last_source as f64 {
                last_source
            } else {
                nearest as u64
            }
        } else if place <= 0.0 {
            0
        } else if place >= last_source as f64 {
            last_source
        } else {
            place.floor() as u64
        };
        let fraction = if moment.held {
            0.0
        } else {
            (place - frame as f64).clamp(0.0, 1.0)
        };
        samples.push(FrameSample {
            output_index: index,
            output_time,
            source_time: moment.source_time,
            source_frame: frame,
            next_source_frame: if moment.held {
                frame
            } else {
                (frame + 1).min(last_source)
            },
            fraction,
            direction: moment.direction,
        });
    }
    Ok(samples)
}

// ---------------------------------------------------------------------------
// The pictures
// ---------------------------------------------------------------------------

/// A colour whose channels are held at 16-bit precision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Colour {
    /// The red channel.
    pub r: u16,
    /// The green channel.
    pub g: u16,
    /// The blue channel.
    pub b: u16,
}

impl Colour {
    /// A colour from its three channels.
    pub fn new(r: u16, g: u16, b: u16) -> Colour {
        Colour { r, g, b }
    }
}

/// A picture whose samples are held at 16-bit precision, with optional
/// 16-bit alpha channel preservation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    width: u32,
    height: u32,
    pixels: Vec<Colour>,
    alpha: Option<Vec<u16>>,
}

impl Picture {
    /// A picture of the given size whose samples are all dark.
    pub fn new(width: u32, height: u32) -> Picture {
        Picture {
            width,
            height,
            pixels: vec![Colour::default(); width as usize * height as usize],
            alpha: None,
        }
    }

    /// A picture of the given size filled with one colour.
    pub fn solid(width: u32, height: u32, colour: Colour) -> Picture {
        Picture {
            width,
            height,
            pixels: vec![colour; width as usize * height as usize],
            alpha: None,
        }
    }

    /// A picture carrying 16-bit colour channels and an optional 16-bit alpha
    /// channel.
    pub fn with_alpha(
        width: u32,
        height: u32,
        pixels: Vec<Colour>,
        alpha: Option<Vec<u16>>,
    ) -> Result<Picture, TimeRemapError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| invalid("picture dimensions overflow"))?;
        if pixels.len() != expected {
            return Err(mismatch("pixel buffer length does not match picture dimensions"));
        }
        if let Some(ref plane) = alpha {
            if plane.len() != expected {
                return Err(mismatch("alpha plane length does not match picture dimensions"));
            }
        }
        Ok(Picture {
            width,
            height,
            pixels,
            alpha,
        })
    }

    /// Whether the picture carries an explicit 16-bit alpha channel.
    pub fn has_alpha(&self) -> bool {
        self.alpha.is_some()
    }

    /// The 16-bit alpha samples, row by row, when present.
    pub fn alpha(&self) -> Option<&[u16]> {
        self.alpha.as_deref()
    }

    /// Construct a 16-bit picture from packed 8-bit RGB24 bytes.
    pub fn from_rgb24(width: usize, height: usize, rgb: &[u8]) -> Result<Picture, TimeRemapError> {
        let w = u32::try_from(width).map_err(|_| invalid("picture width overflows u32"))?;
        let h = u32::try_from(height).map_err(|_| invalid("picture height overflows u32"))?;
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| invalid("RGB24 size overflow"))?;
        if rgb.len() != expected {
            return Err(mismatch("RGB24 buffer length does not match picture dimensions"));
        }
        let mut pixels = Vec::with_capacity(width * height);
        for px in rgb.chunks_exact(3) {
            pixels.push(Colour::new(
                u16::from(px[0]) * 257,
                u16::from(px[1]) * 257,
                u16::from(px[2]) * 257,
            ));
        }
        Ok(Picture {
            width: w,
            height: h,
            pixels,
            alpha: None,
        })
    }

    /// Convert this 16-bit picture to packed 8-bit RGB24 bytes.
    pub fn to_rgb24(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len() * 3);
        for c in &self.pixels {
            out.push(((u32::from(c.r) * 255 + 32768) / 65535) as u8);
            out.push(((u32::from(c.g) * 255 + 32768) / 65535) as u8);
            out.push(((u32::from(c.b) * 255 + 32768) / 65535) as u8);
        }
        out
    }

    /// Return the 16-bit `[r, g, b]` colour at `(x, y)` (clamped if out of range).
    pub fn rgb_at(&self, x: usize, y: usize) -> [u16; 3] {
        let px = self
            .pixels
            .get(y * self.width as usize + x)
            .copied()
            .unwrap_or_default();
        [px.r, px.g, px.b]
    }

    /// The alpha sample at `(x, y)` (65535 when opaque and in bounds).
    pub fn alpha_at(&self, x: u32, y: u32) -> Option<u16> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = y as usize * self.width as usize + x as usize;
        Some(self.alpha.as_ref().map_or(65535, |a| a[idx]))
    }

    /// Sets the 16-bit alpha sample at `(x, y)`, allocating the alpha channel
    /// initialized to opaque (65535) if needed.
    pub fn set_alpha(&mut self, x: u32, y: u32, value: u16) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let len = self.width as usize * self.height as usize;
        let alpha = self.alpha.get_or_insert_with(|| vec![65535; len]);
        alpha[y as usize * self.width as usize + x as usize] = value;
        true
    }

    /// The width of the picture in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height of the picture in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The colour at the given place, if the place is on the picture.
    pub fn pixel(&self, x: u32, y: u32) -> Option<Colour> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.pixels[y as usize * self.width as usize + x as usize])
    }

    /// Puts a colour at the given place, and reports whether the place was on
    /// the picture.
    pub fn set(&mut self, x: u32, y: u32, colour: Colour) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        self.pixels[y as usize * self.width as usize + x as usize] = colour;
        true
    }

    /// The samples of the picture, row by row.
    pub fn pixels(&self) -> &[Colour] {
        &self.pixels
    }

    /// Disjoint editing of colour and optional alpha without changing frame geometry.
    pub fn planes_mut(&mut self) -> (&mut [Colour], Option<&mut [u16]>) {
        (&mut self.pixels, self.alpha.as_deref_mut())
    }

    /// The brightness of a colour, between nothing and everything.
    fn luma(colour: Colour) -> f64 {
        (0.299 * f64::from(colour.r) + 0.587 * f64::from(colour.g) + 0.114 * f64::from(colour.b))
            / 65535.0
    }

    /// The brightness of every pixel of the picture, between nothing and
    /// everything.
    pub fn brightness(&self) -> Vec<f64> {
        self.pixels
            .iter()
            .map(|colour| Picture::luma(*colour))
            .collect()
    }
}

/// The picture that lies between two pictures.
pub fn blend(first: &Picture, second: &Picture, fraction: f64) -> Result<Picture, TimeRemapError> {
    if first.width != second.width || first.height != second.height {
        return Err(mismatch("the two pictures are not the same size"));
    }
    let share = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut pixels = Vec::with_capacity(first.pixels.len());
    for (left, right) in first.pixels.iter().zip(second.pixels.iter()) {
        pixels.push(Colour {
            r: mix(left.r, right.r, share),
            g: mix(left.g, right.g, share),
            b: mix(left.b, right.b, share),
        });
    }
    let alpha = if first.alpha.is_some() || second.alpha.is_some() {
        let len = first.pixels.len();
        let mut out = Vec::with_capacity(len);
        for index in 0..len {
            let left = first.alpha.as_ref().map_or(65535, |a| a[index]);
            let right = second.alpha.as_ref().map_or(65535, |a| a[index]);
            out.push(mix(left, right, share));
        }
        Some(out)
    } else {
        None
    };
    Ok(Picture {
        width: first.width,
        height: first.height,
        pixels,
        alpha,
    })
}

/// The mix of two 16-bit samples, rounded once at the end.
fn mix(left: u16, right: u16, share: f64) -> u16 {
    let left = f64::from(left);
    let right = f64::from(right);
    let value = left + (right - left) * share;
    value.round().clamp(0.0, 65535.0) as u16
}

/// The mean absolute difference between two pictures, as a share of the whole
/// range of a sample.
pub fn mean_absolute_difference(first: &Picture, second: &Picture) -> Result<f64, TimeRemapError> {
    if first.width != second.width || first.height != second.height {
        return Err(mismatch("the two pictures are not the same size"));
    }
    if first.pixels.is_empty() {
        return Ok(0.0);
    }
    let mut total = 0.0;
    for (left, right) in first.pixels.iter().zip(second.pixels.iter()) {
        total += (f64::from(left.r) - f64::from(right.r)).abs();
        total += (f64::from(left.g) - f64::from(right.g)).abs();
        total += (f64::from(left.b) - f64::from(right.b)).abs();
    }
    let count = first.pixels.len() as f64 * 3.0;
    Ok(total / count / 65535.0)
}

// ---------------------------------------------------------------------------
// The motion
// ---------------------------------------------------------------------------

/// The settings a motion estimate runs with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MotionSettings {
    /// The number of pixels the estimate may search on each side of its own
    /// guess, measured at the finest level of the picture.
    pub search_radius: u32,
    /// The radius of the window the estimate measures the motion over, in
    /// pixels of the finest level of the picture.
    pub window_radius: u32,
    /// How many times the estimate refines the motion at each level.
    pub refinements: u32,
}

impl MotionSettings {
    /// Settings for a picture of the given size, with a window and a search
    /// range taken from the size of the picture itself.
    pub fn for_picture(width: u32, height: u32) -> MotionSettings {
        let smaller = width.min(height);
        let window = (smaller / 16).max(2);
        let search = (smaller / 4).max(window);
        MotionSettings {
            search_radius: search,
            window_radius: window,
            refinements: 4,
        }
    }
}

/// The motion of every pixel of a picture.
#[derive(Clone, Debug, PartialEq)]
pub struct Flow {
    width: u32,
    height: u32,
    horizontal: Vec<f64>,
    vertical: Vec<f64>,
}

impl Flow {
    /// The width of the picture the motion was measured on.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height of the picture the motion was measured on.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The motion of the pixel at the given place.
    pub fn at(&self, x: u32, y: u32) -> Option<(f64, f64)> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let index = y as usize * self.width as usize + x as usize;
        Some((self.horizontal[index], self.vertical[index]))
    }

    /// The motion at a place that may fall between pixels, read from the
    /// four pixels around it.
    pub fn at_point(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        if x < -0.5 || y < -0.5 || x > self.width as f64 - 0.5 || y > self.height as f64 - 0.5 {
            return None;
        }
        let x = x.clamp(0.0, self.width as f64 - 1.0);
        let y = y.clamp(0.0, self.height as f64 - 1.0);
        let left = x.floor() as i64;
        let top = y.floor() as i64;
        let share_x = x - left as f64;
        let share_y = y - top as f64;
        let mut horizontal = 0.0;
        let mut vertical = 0.0;
        for (row, share_y) in [(top, 1.0 - share_y), (top + 1, share_y)] {
            for (column, share_x) in [(left, 1.0 - share_x), (left + 1, share_x)] {
                let column = column.clamp(0, self.width as i64 - 1);
                let row = row.clamp(0, self.height as i64 - 1);
                let index = row as usize * self.width as usize + column as usize;
                let weight = share_x * share_y;
                horizontal += self.horizontal[index] * weight;
                vertical += self.vertical[index] * weight;
            }
        }
        Some((horizontal, vertical))
    }
}

/// One level of the pyramid a motion estimate is measured on.
#[derive(Clone, Debug, PartialEq)]
struct Level {
    width: u32,
    height: u32,
    luma: Vec<f64>,
}

impl Level {
    fn at(&self, x: i64, y: i64) -> f64 {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return 0.0;
        }
        self.luma[y as usize * self.width as usize + x as usize]
    }

    /// The brightness at a place that may fall between pixels.
    fn at_point(&self, x: f64, y: f64) -> Option<f64> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        if x < -0.5 || y < -0.5 || x > self.width as f64 - 0.5 || y > self.height as f64 - 0.5 {
            return None;
        }
        let x = x.clamp(0.0, self.width as f64 - 1.0);
        let y = y.clamp(0.0, self.height as f64 - 1.0);
        let left = x.floor() as i64;
        let top = y.floor() as i64;
        let share_x = x - left as f64;
        let share_y = y - top as f64;
        let mut value = 0.0;
        for (row, weight_y) in [(top, 1.0 - share_y), (top + 1, share_y)] {
            for (column, weight_x) in [(left, 1.0 - share_x), (left + 1, share_x)] {
                let column = column.clamp(0, self.width as i64 - 1);
                let row = row.clamp(0, self.height as i64 - 1);
                value += self.at(column, row) * weight_x * weight_y;
            }
        }
        Some(value)
    }
}

/// Optional accelerator-backed horizontal 3-tap `[0.25, 0.5, 0.25]` smoother
/// used during pyramid construction. Returning `None` triggers exact
/// deterministic CPU fallback for that level.
pub type PyramidSmoother<'a> = &'a (dyn Fn(&[f64], u32, u32) -> Option<Vec<f64>> + Sync);

/// Optional accelerator-backed 3x3 cross-correlation operator (unit stride,
/// 1-pixel zero padding) used for pyramid smoothing and spatial image gradient
/// extraction (`Ix`, `Iy`) during optical-flow estimation. Returning `None`
/// triggers exact deterministic CPU fallback for that pass.
pub type Conv3x3Op<'a> = &'a (dyn Fn(&[f64], u32, u32, &[f32; 9]) -> Option<Vec<f64>> + Sync);

const SMOOTH_HORIZ_KERNEL: [f32; 9] = [0.0, 0.0, 0.0, 0.25, 0.5, 0.25, 0.0, 0.0, 0.0];
const GRAD_X_KERNEL: [f32; 9] = [0.0, 0.0, 0.0, -0.5, 0.0, 0.5, 0.0, 0.0, 0.0];
const GRAD_Y_KERNEL: [f32; 9] = [0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0];

/// The levels a picture is measured on: the picture itself and the smaller
/// pictures it is reduced to.
fn pyramid(luma: Vec<f64>, width: u32, height: u32) -> Vec<Level> {
    pyramid_with_conv(luma, width, height, None)
}

fn pyramid_with_smoother(
    luma: Vec<f64>,
    width: u32,
    height: u32,
    smoother: Option<PyramidSmoother<'_>>,
) -> Vec<Level> {
    let adapter = |buf: &[f64], w: u32, h: u32, _k: &[f32; 9]| smoother.and_then(|f| f(buf, w, h));
    let conv: Option<Conv3x3Op<'_>> = smoother.map(|_| &adapter as Conv3x3Op<'_>);
    pyramid_with_conv(luma, width, height, conv)
}

fn pyramid_with_conv(
    luma: Vec<f64>,
    width: u32,
    height: u32,
    conv: Option<Conv3x3Op<'_>>,
) -> Vec<Level> {
    let mut levels = vec![Level {
        width,
        height,
        luma,
    }];
    while levels
        .last()
        .map(|level| level.width >= 8 && level.height >= 8)
        == Some(true)
    {
        let reduced = reduce_with_conv(
            levels.last().expect("the last level is there"),
            conv,
        );
        levels.push(reduced);
    }
    levels
}

/// The next smaller picture: the brightness is smoothed and every other
/// pixel is kept.
fn reduce_with_conv(level: &Level, conv: Option<Conv3x3Op<'_>>) -> Level {
    let width = (level.width / 2).max(1);
    let height = (level.height / 2).max(1);
    let expected = level.width as usize * level.height as usize;
    let smoothed = conv
        .and_then(|f| f(&level.luma, level.width, level.height, &SMOOTH_HORIZ_KERNEL))
        .filter(|out| out.len() == expected && out.iter().all(|v| v.is_finite()))
        .unwrap_or_else(|| {
            let mut buf = vec![0.0; expected];
            for y in 0..level.height as i64 {
                for x in 0..level.width as i64 {
                    let left = level.at(x - 1, y);
                    let middle = level.at(x, y);
                    let right = level.at(x + 1, y);
                    buf[y as usize * level.width as usize + x as usize] =
                        0.25 * left + 0.5 * middle + 0.25 * right;
                }
            }
            buf
        });
    let mut luma = vec![0.0; width as usize * height as usize];
    for y in 0..height as i64 {
        for x in 0..width as i64 {
            let source_x = (2 * x).min(level.width as i64 - 1);
            let source_y = (2 * y).min(level.height as i64 - 1);
            let mut value = 0.0;
            for (offset_y, weight_y) in [(0, 0.5), (1, 0.5)] {
                for (offset_x, weight_x) in [(0, 0.5), (1, 0.5)] {
                    let column = (source_x + offset_x).min(level.width as i64 - 1);
                    let row = (source_y + offset_y).min(level.height as i64 - 1);
                    value += smoothed[row as usize * level.width as usize + column as usize]
                        * weight_x
                        * weight_y;
                }
            }
            luma[y as usize * width as usize + x as usize] = value;
        }
    }
    Level {
        width,
        height,
        luma,
    }
}

/// The motion from one picture to the next, with an optional accelerator-backed
/// 3x3 convolution operator for both pyramid smoothing and spatial gradients.
pub fn estimate_motion_with_conv(
    first: &Picture,
    second: &Picture,
    settings: MotionSettings,
    conv: Option<Conv3x3Op<'_>>,
) -> Result<Flow, TimeRemapError> {
    if first.width != second.width || first.height != second.height {
        return Err(mismatch("the two pictures are not the same size"));
    }
    if first.width == 0 || first.height == 0 {
        return Err(invalid("a picture must hold at least one pixel"));
    }
    let first_levels = pyramid_with_conv(first.brightness(), first.width, first.height, conv);
    let second_levels = pyramid_with_conv(second.brightness(), second.width, second.height, conv);
    Ok(estimate_through_levels_with_conv(
        &first_levels,
        &second_levels,
        settings,
        conv,
    ))
}

/// Single-direction optical flow directly on full-bit-depth YUV luma planes,
/// offloading both pyramid smoothing and spatial gradient passes via `conv`.
pub fn estimate_motion_yuv_with_conv(
    first: &YuvPicture,
    second: &YuvPicture,
    settings: MotionSettings,
    conv: Option<Conv3x3Op<'_>>,
) -> Result<Flow, TimeRemapError> {
    if first.width != second.width || first.height != second.height {
        return Err(mismatch("the two YUV pictures are not the same size"));
    }
    let first_levels = pyramid_with_conv(first.brightness(), first.width, first.height, conv);
    let second_levels = pyramid_with_conv(second.brightness(), second.width, second.height, conv);
    Ok(estimate_through_levels_with_conv(
        &first_levels,
        &second_levels,
        settings,
        conv,
    ))
}

/// Compute bidirectional occlusion masks from already-estimated forward and
/// backward motion fields (allowing callers to compute both directions in
/// parallel across CPU cores and accelerators).
pub fn occlusion_from_flows(forward: &Flow, backward: &Flow) -> Occlusion {
    measure_occlusion(forward, backward)
}

/// The motion from one picture to the next, with an optional accelerator-backed
/// pyramid smoother.
pub fn estimate_motion_with_smoother(
    first: &Picture,
    second: &Picture,
    settings: MotionSettings,
    smoother: Option<PyramidSmoother<'_>>,
) -> Result<Flow, TimeRemapError> {
    if first.width != second.width || first.height != second.height {
        return Err(mismatch("the two pictures are not the same size"));
    }
    if first.width == 0 || first.height == 0 {
        return Err(invalid("a picture must hold at least one pixel"));
    }
    let first_levels = pyramid_with_smoother(first.brightness(), first.width, first.height, smoother);
    let second_levels =
        pyramid_with_smoother(second.brightness(), second.width, second.height, smoother);
    Ok(estimate_through_levels(
        &first_levels,
        &second_levels,
        settings,
    ))
}

/// Bidirectional motion estimate with an optional accelerator-backed pyramid
/// smoother.
pub fn estimate_motion_pair_with_smoother(
    first: &Picture,
    second: &Picture,
    settings: MotionSettings,
    smoother: Option<PyramidSmoother<'_>>,
) -> Result<MotionPair, TimeRemapError> {
    let forward = estimate_motion_with_smoother(first, second, settings, smoother)?;
    let backward = estimate_motion_with_smoother(second, first, settings, smoother)?;
    let occlusion = measure_occlusion(&forward, &backward);
    Ok(MotionPair {
        forward,
        backward,
        occlusion,
    })
}

/// The motion from one picture to the next.
pub fn estimate_motion(
    first: &Picture,
    second: &Picture,
    settings: MotionSettings,
) -> Result<Flow, TimeRemapError> {
    if first.width != second.width || first.height != second.height {
        return Err(mismatch("the two pictures are not the same size"));
    }
    if first.width == 0 || first.height == 0 {
        return Err(invalid("a picture must hold at least one pixel"));
    }
    let first_levels = pyramid(first.brightness(), first.width, first.height);
    let second_levels = pyramid(second.brightness(), second.width, second.height);
    Ok(estimate_through_levels(
        &first_levels,
        &second_levels,
        settings,
    ))
}

/// The motion through a pyramid of two pictures.
fn estimate_through_levels(first: &[Level], second: &[Level], settings: MotionSettings) -> Flow {
    estimate_through_levels_with_conv(first, second, settings, None)
}

fn estimate_through_levels_with_conv(
    first: &[Level],
    second: &[Level],
    settings: MotionSettings,
    conv: Option<Conv3x3Op<'_>>,
) -> Flow {
    let coarsest = first.len() - 1;
    let mut motion =
        vec![(0.0f64, 0.0f64); (first[coarsest].width * first[coarsest].height) as usize];
    for level in (0..=coarsest).rev() {
        if level != coarsest {
            motion = scale_motion(
                &motion,
                first[level + 1].width,
                first[level + 1].height,
                first[level].width,
                first[level].height,
            );
        }
        measure_level_with_conv(
            &first[level],
            &second[level],
            level,
            settings,
            conv,
            &mut motion,
        );
    }
    let width = first[0].width;
    let height = first[0].height;
    let mut horizontal = Vec::with_capacity(motion.len());
    let mut vertical = Vec::with_capacity(motion.len());
    for (x, y) in motion {
        horizontal.push(x);
        vertical.push(y);
    }
    Flow {
        width,
        height,
        horizontal,
        vertical,
    }
}

/// The motion of a smaller picture carried onto a larger one.
///
/// The displacement is measured in the pixels of the level it was found on, so
/// it grows with the picture it is carried onto.
fn scale_motion(
    motion: &[(f64, f64)],
    from_width: u32,
    from_height: u32,
    to_width: u32,
    to_height: u32,
) -> Vec<(f64, f64)> {
    let mut scaled = Vec::with_capacity((to_width * to_height) as usize);
    for y in 0..to_height {
        for x in 0..to_width {
            let source_x = (x as f64 / 2.0).min(from_width as f64 - 1.0);
            let source_y = (y as f64 / 2.0).min(from_height as f64 - 1.0);
            let left = source_x.floor() as i64;
            let top = source_y.floor() as i64;
            let share_x = source_x - left as f64;
            let share_y = source_y - top as f64;
            let mut horizontal = 0.0;
            let mut vertical = 0.0;
            for (row, weight_y) in [(top, 1.0 - share_y), (top + 1, share_y)] {
                for (column, weight_x) in [(left, 1.0 - share_x), (left + 1, share_x)] {
                    let column = column.clamp(0, from_width as i64 - 1);
                    let row = row.clamp(0, from_height as i64 - 1);
                    let (dx, dy) = motion[row as usize * from_width as usize + column as usize];
                    let weight = weight_x * weight_y;
                    horizontal += dx * weight;
                    vertical += dy * weight;
                }
            }
            scaled.push((horizontal * 2.0, vertical * 2.0));
        }
    }
    scaled
}

fn compute_level_gradients(level: &Level, conv: Option<Conv3x3Op<'_>>) -> (Vec<f64>, Vec<f64>) {
    let w = level.width as usize;
    let h = level.height as usize;
    let expected = w * h;
    let grad_x = conv
        .and_then(|f| f(&level.luma, level.width, level.height, &GRAD_X_KERNEL))
        .filter(|out| out.len() == expected && out.iter().all(|v| v.is_finite()))
        .unwrap_or_else(|| {
            let mut buf = vec![0.0; expected];
            for y in 0..h as i64 {
                for x in 0..w as i64 {
                    buf[y as usize * w + x as usize] =
                        0.5 * (level.at(x + 1, y) - level.at(x - 1, y));
                }
            }
            buf
        });
    let grad_y = conv
        .and_then(|f| f(&level.luma, level.width, level.height, &GRAD_Y_KERNEL))
        .filter(|out| out.len() == expected && out.iter().all(|v| v.is_finite()))
        .unwrap_or_else(|| {
            let mut buf = vec![0.0; expected];
            for y in 0..h as i64 {
                for x in 0..w as i64 {
                    buf[y as usize * w + x as usize] =
                        0.5 * (level.at(x, y + 1) - level.at(x, y - 1));
                }
            }
            buf
        });
    (grad_x, grad_y)
}

/// The motion measured at one level of the pyramid.
fn measure_level_with_conv(
    first: &Level,
    second: &Level,
    level: usize,
    settings: MotionSettings,
    conv: Option<Conv3x3Op<'_>>,
    motion: &mut [(f64, f64)],
) {
    let window = (settings.window_radius >> level).max(1) as i64;
    let radius = (settings.search_radius >> level).max(1) as i64;
    let width = first.width as i64;
    let height = first.height as i64;
    if width <= 2 * window || height <= 2 * window {
        return;
    }
    let step = 2 * window + 1;
    let columns = ((width - 2 * window + step - 1) / step).max(1) as usize;
    let rows = ((height - 2 * window + step - 1) / step).max(1) as usize;
    let mut block_horizontal = vec![0.0f64; columns * rows];
    let mut block_vertical = vec![0.0f64; columns * rows];
    for row in 0..rows {
        for column in 0..columns {
            let centre_x = (window + column as i64 * step).min(width - window - 1);
            let centre_y = (window + row as i64 * step).min(height - window - 1);
            let index = centre_y as usize * width as usize + centre_x as usize;
            let guess = motion[index];
            let (dx, dy) = match_block(first, second, centre_x, centre_y, guess, radius, window);
            block_horizontal[row * columns + column] = dx;
            block_vertical[row * columns + column] = dy;
        }
    }
    for y in 0..height {
        for x in 0..width {
            let column = (((x - window) as f64 / step as f64).round() as i64)
                .clamp(0, columns as i64 - 1) as usize;
            let row = (((y - window) as f64 / step as f64).round() as i64).clamp(0, rows as i64 - 1)
                as usize;
            let index = y as usize * width as usize + x as usize;
            motion[index] = (
                block_horizontal[row * columns + column],
                block_vertical[row * columns + column],
            );
        }
    }
    let (grad_x, grad_y) = compute_level_gradients(first, conv);
    for y in window..height - window {
        for x in window..width - window {
            let index = y as usize * width as usize + x as usize;
            let mut displacement = motion[index];
            refine_pixel_with_gradients(
                first,
                second,
                &grad_x,
                &grad_y,
                x,
                y,
                window,
                settings.refinements,
                &mut displacement,
            );
            motion[index] = displacement;
        }
    }
}

/// The displacement of a block that matches its own place in the second
/// picture best.
fn match_block(
    first: &Level,
    second: &Level,
    centre_x: i64,
    centre_y: i64,
    guess: (f64, f64),
    radius: i64,
    window: i64,
) -> (f64, f64) {
    let base_x = guess.0.round() as i64;
    let base_y = guess.1.round() as i64;
    // Only whole blocks within the second picture can have finite cost.
    // Intersect with that rectangle before iterating, even for a very large
    // requested radius. Keep the original nearest-first tie break in place.
    let range = |centre: i64, base: i64, size: u32| {
        (-radius).max(window - centre - base)
            ..=radius.min(i64::from(size) - 1 - window - centre - base)
    };
    let mut best = (base_x as f64, base_y as f64);
    let mut best_cost = f64::INFINITY;
    let mut best_distance = (i128::MAX, i64::MAX);
    for dy in range(centre_y, base_y, second.height) {
        for dx in range(centre_x, base_x, second.width) {
            let cost = block_cost(
                first, second, centre_x, centre_y, base_x + dx, base_y + dy, window,
            );
            let distance = (
                i128::from(dx).pow(2) + i128::from(dy).pow(2),
                dx.abs() + dy.abs(),
            );
            if cost < best_cost || (cost == best_cost && distance < best_distance) {
                best_cost = cost;
                best_distance = distance;
                best = ((base_x + dx) as f64, (base_y + dy) as f64);
            }
        }
    }
    best
}

/// The difference between a block of the first picture and a block of the
/// second picture.
fn block_cost(
    first: &Level,
    second: &Level,
    centre_x: i64,
    centre_y: i64,
    offset_x: i64,
    offset_y: i64,
    window: i64,
) -> f64 {
    let mut cost = 0.0;
    for j in -window..=window {
        for i in -window..=window {
            let x = centre_x + i;
            let y = centre_y + j;
            let target_x = x + offset_x;
            let target_y = y + offset_y;
            if target_x < 0
                || target_y < 0
                || target_x >= second.width as i64
                || target_y >= second.height as i64
            {
                return f64::INFINITY;
            }
            cost += (first.at(x, y) - second.at(target_x, target_y)).abs();
        }
    }
    cost
}

/// The motion of one pixel, carried to a part of a pixel, using precomputed
/// horizontal/vertical spatial gradients.
#[allow(clippy::too_many_arguments)]
fn refine_pixel_with_gradients(
    first: &Level,
    second: &Level,
    grad_x: &[f64],
    grad_y: &[f64],
    x: i64,
    y: i64,
    window: i64,
    refinements: u32,
    displacement: &mut (f64, f64),
) {
    let w = first.width as usize;
    let mut gxx = 0.0;
    let mut gxy = 0.0;
    let mut gyy = 0.0;
    for j in -window..=window {
        let py = (y + j) as usize;
        let row_off = py * w;
        for i in -window..=window {
            let idx = row_off + (x + i) as usize;
            let ix = grad_x[idx];
            let iy = grad_y[idx];
            gxx += ix * ix;
            gxy += ix * iy;
            gyy += iy * iy;
        }
    }
    let trace = gxx + gyy;
    let determinant = gxx * gyy - gxy * gxy;
    if trace <= 0.0 || determinant <= f64::EPSILON * trace * trace {
        return;
    }
    for _ in 0..refinements {
        let mut bx = 0.0;
        let mut by = 0.0;
        for j in -window..=window {
            let py = y + j;
            let row_off = py as usize * w;
            for i in -window..=window {
                let px = x + i;
                let idx = row_off + px as usize;
                let ix = grad_x[idx];
                let iy = grad_y[idx];
                let warped =
                    second.at_point(px as f64 + displacement.0, py as f64 + displacement.1);
                let Some(warped) = warped else { continue };
                let residual = warped - first.at(px, py);
                bx -= ix * residual;
                by -= iy * residual;
            }
        }
        let step_x = (gyy * bx - gxy * by) / determinant;
        let step_y = (gxx * by - gxy * bx) / determinant;
        displacement.0 += step_x;
        displacement.1 += step_y;
        if step_x.hypot(step_y) <= 1e-9 {
            break;
        }
    }
}

/// The places where the two pictures do not show the same thing.
#[derive(Clone, Debug, PartialEq)]
pub struct Occlusion {
    width: u32,
    height: u32,
    hidden_in_second: Vec<bool>,
    hidden_in_first: Vec<bool>,
}

impl Occlusion {
    /// Whether the place in the first picture is hidden in the second one.
    pub fn hides_from_second(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return true;
        }
        self.hidden_in_second[y as usize * self.width as usize + x as usize]
    }

    /// Whether the place in the second picture is hidden in the first one.
    pub fn hides_from_first(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return true;
        }
        self.hidden_in_first[y as usize * self.width as usize + x as usize]
    }
}

/// The motion between two pictures, in both directions, and the places where
/// the two do not agree.
#[derive(Clone, Debug, PartialEq)]
pub struct MotionPair {
    /// The motion from the first picture to the second.
    pub forward: Flow,
    /// The motion from the second picture back to the first.
    pub backward: Flow,
    /// The places where one picture shows something the other does not.
    pub occlusion: Occlusion,
}

/// The motion between two pictures, measured in both directions.
pub fn estimate_motion_pair(
    first: &Picture,
    second: &Picture,
    settings: MotionSettings,
) -> Result<MotionPair, TimeRemapError> {
    let forward = estimate_motion(first, second, settings)?;
    let backward = estimate_motion(second, first, settings)?;
    let occlusion = measure_occlusion(&forward, &backward);
    Ok(MotionPair {
        forward,
        backward,
        occlusion,
    })
}

/// The places where the motion in one direction and the motion back do not
/// agree, which are the places where one picture shows something the other
/// does not.
fn measure_occlusion(forward: &Flow, backward: &Flow) -> Occlusion {
    let mut errors = Vec::with_capacity((forward.width * forward.height) as usize);
    for y in 0..forward.height {
        for x in 0..forward.width {
            let (dx, dy) = forward.at(x, y).unwrap_or((0.0, 0.0));
            let back = backward
                .at_point(x as f64 + dx, y as f64 + dy)
                .unwrap_or((0.0, 0.0));
            errors.push((dx + back.0).hypot(dy + back.1));
        }
    }
    let threshold = outlier_threshold(&errors);
    let mut hidden_in_second = vec![false; errors.len()];
    let mut hidden_in_first = vec![false; errors.len()];
    for (index, error) in errors.iter().enumerate() {
        if *error > threshold {
            hidden_in_second[index] = true;
        }
    }
    let mut backward_errors = Vec::with_capacity(errors.len());
    for y in 0..backward.height {
        for x in 0..backward.width {
            let (dx, dy) = backward.at(x, y).unwrap_or((0.0, 0.0));
            let forward_at = forward
                .at_point(x as f64 + dx, y as f64 + dy)
                .unwrap_or((0.0, 0.0));
            backward_errors.push((dx + forward_at.0).hypot(dy + forward_at.1));
        }
    }
    let threshold = outlier_threshold(&backward_errors);
    for (index, error) in backward_errors.iter().enumerate() {
        if *error > threshold {
            hidden_in_first[index] = true;
        }
    }
    Occlusion {
        width: forward.width,
        height: forward.height,
        hidden_in_second,
        hidden_in_first,
    }
}

/// The measure above which a disagreement is an outlier rather than the
/// ordinary disagreement of a picture with itself.
fn outlier_threshold(errors: &[f64]) -> f64 {
    if errors.is_empty() {
        return f64::INFINITY;
    }
    let middle = median(errors);
    let spread: Vec<f64> = errors.iter().map(|error| (error - middle).abs()).collect();
    middle + 3.0 * median(&spread)
}

/// The middle of a set of numbers.
fn median(values: &[f64]) -> f64 {
    let mut sorted: Vec<f64> = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        0.5 * (sorted[middle - 1] + sorted[middle])
    } else {
        sorted[middle]
    }
}

// ---------------------------------------------------------------------------
// The picture between two frames
// ---------------------------------------------------------------------------

/// The colour of a picture at a place that may fall between pixels.
fn sample_picture(picture: &Picture, x: f64, y: f64) -> Option<Colour> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let width = picture.width as f64;
    let height = picture.height as f64;
    if x < -0.5 || y < -0.5 || x > width - 0.5 || y > height - 0.5 {
        return None;
    }
    let x = x.clamp(0.0, width - 1.0);
    let y = y.clamp(0.0, height - 1.0);
    let left = x.floor() as i64;
    let top = y.floor() as i64;
    let share_x = x - left as f64;
    let share_y = y - top as f64;
    let mut red = 0.0;
    let mut green = 0.0;
    let mut blue = 0.0;
    for (row, weight_y) in [(top, 1.0 - share_y), (top + 1, share_y)] {
        for (column, weight_x) in [(left, 1.0 - share_x), (left + 1, share_x)] {
            let column = column.clamp(0, picture.width as i64 - 1);
            let row = row.clamp(0, picture.height as i64 - 1);
            let colour = picture.pixel(column as u32, row as u32)?;
            let weight = weight_x * weight_y;
            red += f64::from(colour.r) * weight;
            green += f64::from(colour.g) * weight;
            blue += f64::from(colour.b) * weight;
        }
    }
    Some(Colour {
        r: red.round().clamp(0.0, 65535.0) as u16,
        g: green.round().clamp(0.0, 65535.0) as u16,
        b: blue.round().clamp(0.0, 65535.0) as u16,
    })
}

/// Bilinear 16-bit sampling of a single u16 plane.
fn sample_plane_u16(
    plane: &[u16],
    width: u32,
    height: u32,
    x: f64,
    y: f64,
    max_val: f64,
) -> Option<u16> {
    if !x.is_finite() || !y.is_finite() || width == 0 || height == 0 {
        return None;
    }
    let wf = width as f64;
    let hf = height as f64;
    if x < -0.5 || y < -0.5 || x > wf - 0.5 || y > hf - 0.5 {
        return None;
    }
    let x = x.clamp(0.0, wf - 1.0);
    let y = y.clamp(0.0, hf - 1.0);
    let left = x.floor() as i64;
    let top = y.floor() as i64;
    let share_x = x - left as f64;
    let share_y = y - top as f64;
    let mut acc = 0.0;
    for (row, weight_y) in [(top, 1.0 - share_y), (top + 1, share_y)] {
        for (column, weight_x) in [(left, 1.0 - share_x), (left + 1, share_x)] {
            let column = column.clamp(0, width as i64 - 1) as usize;
            let row = row.clamp(0, height as i64 - 1) as usize;
            let sample = plane[row * width as usize + column];
            acc += f64::from(sample) * weight_x * weight_y;
        }
    }
    Some(acc.round().clamp(0.0, max_val) as u16)
}

/// The picture that lies between two pictures, built from the motion between
/// them.
pub fn synthesize(
    first: &Picture,
    second: &Picture,
    fraction: f64,
    motion: &MotionPair,
) -> Result<Picture, TimeRemapError> {
    if first.width != second.width || first.height != second.height {
        return Err(mismatch("the two pictures are not the same size"));
    }
    if motion.forward.width != first.width || motion.forward.height != first.height {
        return Err(mismatch("the motion was measured on another picture"));
    }
    let share = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let carry_alpha = first.alpha.is_some() || second.alpha.is_some();
    let mut pixels = Vec::with_capacity(first.pixels.len());
    let mut alpha_out = if carry_alpha {
        Some(Vec::with_capacity(first.pixels.len()))
    } else {
        None
    };
    for y in 0..first.height {
        for x in 0..first.width {
            let (dx, dy) = motion
                .forward
                .at_point(x as f64, y as f64)
                .unwrap_or((0.0, 0.0));
            let from_x = x as f64 - share * dx;
            let from_y = y as f64 - share * dy;
            let to_x = x as f64 + (1.0 - share) * dx;
            let to_y = y as f64 + (1.0 - share) * dy;
            let first_colour = sample_picture(first, from_x, from_y);
            let second_colour = sample_picture(second, to_x, to_y);
            let first_hidden = motion.occlusion.hides_from_second(
                from_x.round().clamp(0.0, first.width as f64 - 1.0) as u32,
                from_y.round().clamp(0.0, first.height as f64 - 1.0) as u32,
            );
            let second_hidden = motion.occlusion.hides_from_first(
                to_x.round().clamp(0.0, second.width as f64 - 1.0) as u32,
                to_y.round().clamp(0.0, second.height as f64 - 1.0) as u32,
            );
            let mut first_weight = (1.0 - share) * if first_hidden { 0.0 } else { 1.0 };
            let mut second_weight = share * if second_hidden { 0.0 } else { 1.0 };
            if first_colour.is_none() {
                first_weight = 0.0;
            }
            if second_colour.is_none() {
                second_weight = 0.0;
            }
            let total = first_weight + second_weight;
            let colour = if total > 0.0 {
                let first_colour = first_colour.unwrap_or_default();
                let second_colour = second_colour.unwrap_or_default();
                Colour {
                    r: mix(first_colour.r, second_colour.r, second_weight / total),
                    g: mix(first_colour.g, second_colour.g, second_weight / total),
                    b: mix(first_colour.b, second_colour.b, second_weight / total),
                }
            } else if let Some(colour) = first_colour {
                colour
            } else if let Some(colour) = second_colour {
                colour
            } else {
                Colour::default()
            };
            pixels.push(colour);
            if let Some(ref mut a_buf) = alpha_out {
                let first_a = match &first.alpha {
                    Some(plane) => sample_plane_u16(
                        plane,
                        first.width,
                        first.height,
                        from_x,
                        from_y,
                        65535.0,
                    ),
                    None => first_colour.map(|_| 65535),
                };
                let second_a = match &second.alpha {
                    Some(plane) => sample_plane_u16(
                        plane,
                        second.width,
                        second.height,
                        to_x,
                        to_y,
                        65535.0,
                    ),
                    None => second_colour.map(|_| 65535),
                };
                let a = if total > 0.0 {
                    mix(
                        first_a.unwrap_or(65535),
                        second_a.unwrap_or(65535),
                        second_weight / total,
                    )
                } else if let Some(v) = first_a {
                    v
                } else if let Some(v) = second_a {
                    v
                } else {
                    65535
                };
                a_buf.push(a);
            }
        }
    }
    Ok(Picture {
        width: first.width,
        height: first.height,
        pixels,
        alpha: alpha_out,
    })
}

/// How the picture between two source frames is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    /// The two pictures are mixed.
    Blend,
    /// The pictures are moved along their own motion and mixed where both of
    /// them can be believed.
    Motion,
}

/// The picture one output frame shows.
pub fn render_frame(
    first: &Picture,
    second: &Picture,
    sample: &FrameSample,
    method: Interpolation,
    motion: Option<&MotionPair>,
) -> Result<Picture, TimeRemapError> {
    match method {
        Interpolation::Blend => blend(first, second, sample.fraction),
        Interpolation::Motion => match motion {
            Some(motion) => synthesize(first, second, sample.fraction, motion),
            None => Err(invalid("the motion between the two pictures is needed")),
        },
    }
}

/// The pictures the output timeline shows, one for each output frame.
///
/// The motion between two pictures of the source is measured once for each
/// pair of neighbours, and is used again for every output frame that is
/// built from that pair.
pub fn render_frames(
    pictures: &[Picture],
    layout: &RampLayout,
    source_rate: f64,
    output_rate: f64,
    method: Interpolation,
) -> Result<Vec<Picture>, TimeRemapError> {
    let first = pictures
        .first()
        .ok_or_else(|| invalid("the source must hold at least one picture"))?;
    render_frames_with_settings(
        pictures,
        layout,
        source_rate,
        output_rate,
        method,
        MotionSettings::for_picture(first.width(), first.height()),
    )
}

/// Render with caller-selected motion search and refinement settings.
pub fn render_frames_with_settings(
    pictures: &[Picture],
    layout: &RampLayout,
    source_rate: f64,
    output_rate: f64,
    method: Interpolation,
    settings: MotionSettings,
) -> Result<Vec<Picture>, TimeRemapError> {
    if pictures.is_empty() {
        return Err(invalid("the source must hold at least one picture"));
    }
    let width = pictures[0].width;
    let height = pictures[0].height;
    for picture in pictures {
        if picture.width != width || picture.height != height {
            return Err(mismatch(
                "the pictures of the source are not all the same size",
            ));
        }
    }
    let samples = sample_frames(layout, pictures.len() as u64, source_rate, output_rate)?;
    render_samples(pictures, &samples, method, settings)
}

/// Render an ordered section of a timeline, retaining only its current
/// motion field. Independent sections can be assigned to separate workers.
pub fn render_samples(
    pictures: &[Picture],
    samples: &[FrameSample],
    method: Interpolation,
    settings: MotionSettings,
) -> Result<Vec<Picture>, TimeRemapError> {
    render_samples_with_smoother(pictures, samples, method, settings, None)
}

/// Render an ordered section of a timeline using an optional accelerator-backed
/// pyramid smoother during optical-flow estimation.
pub fn render_samples_with_smoother(
    pictures: &[Picture],
    samples: &[FrameSample],
    method: Interpolation,
    settings: MotionSettings,
    smoother: Option<PyramidSmoother<'_>>,
) -> Result<Vec<Picture>, TimeRemapError> {
    let mut measured = None;
    let mut rendered = Vec::new();
    rendered
        .try_reserve_exact(samples.len())
        .map_err(|_| invalid("cannot allocate output pictures"))?;
    for sample in samples {
        let picture = |index: u64| {
            usize::try_from(index).ok().and_then(|i| pictures.get(i))
                .ok_or_else(|| invalid("source frame is out of range"))
        };
        let first = picture(sample.source_frame)?;
        let second = picture(sample.next_source_frame)?;
        if sample.source_frame == sample.next_source_frame || sample.fraction == 0.0 {
            rendered.push(first.clone());
            continue;
        }
        match method {
            Interpolation::Blend => rendered.push(blend(first, second, sample.fraction)?),
            Interpolation::Motion => {
                let pair = (sample.source_frame, sample.next_source_frame);
                if measured.as_ref().is_none_or(|(key, _)| *key != pair) {
                    measured = Some((
                        pair,
                        estimate_motion_pair_with_smoother(first, second, settings, smoother)?,
                    ));
                }
                let (_, motion) = measured.as_ref().expect("the motion was measured");
                rendered.push(synthesize(first, second, sample.fraction, motion)?);
            }
        }
    }
    Ok(rendered)
}

// ---------------------------------------------------------------------------
// High-precision planar YCbCr (8/10/12/16-bit, 4:2:0 / 4:2:2 / 4:4:4 + HDR)
// ---------------------------------------------------------------------------

/// Planar chroma subsampling geometry preserved end-to-end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaSubsampling {
    Yuv420,
    Yuv422,
    Yuv444,
}

impl ChromaSubsampling {
    pub fn chroma_dimensions(self, width: u32, height: u32) -> (u32, u32) {
        match self {
            ChromaSubsampling::Yuv420 => (width.div_ceil(2), height.div_ceil(2)),
            ChromaSubsampling::Yuv422 => (width.div_ceil(2), height),
            ChromaSubsampling::Yuv444 => (width, height),
        }
    }

    pub fn chroma_scale(self) -> (f64, f64) {
        match self {
            ChromaSubsampling::Yuv420 => (0.5, 0.5),
            ChromaSubsampling::Yuv422 => (0.5, 1.0),
            ChromaSubsampling::Yuv444 => (1.0, 1.0),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ChromaSubsampling::Yuv420 => "420",
            ChromaSubsampling::Yuv422 => "422",
            ChromaSubsampling::Yuv444 => "444",
        }
    }
}

/// ISO/IEC 23091-2 (CICP / nclx) colourimetry carried alongside planar frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorMetadata {
    /// 1 = BT.709, 6 = BT.601 (SMPTE 170M), 9 = BT.2020.
    pub primaries: u16,
    /// 1 = BT.709, 6 = BT.601, 16 = PQ (ST 2084), 18 = HLG (ARIB STD-B67).
    pub transfer_characteristics: u16,
    /// 1 = BT.709, 6 = BT.601, 9 = BT.2020 NCL.
    pub matrix_coefficients: u16,
    pub full_range: bool,
}

impl Default for ColorMetadata {
    fn default() -> Self {
        Self {
            primaries: 1,
            transfer_characteristics: 1,
            matrix_coefficients: 1,
            full_range: false,
        }
    }
}

impl ColorMetadata {
    pub fn bt601() -> Self {
        Self {
            primaries: 6,
            transfer_characteristics: 6,
            matrix_coefficients: 6,
            full_range: false,
        }
    }

    pub fn bt709() -> Self {
        Self::default()
    }

    pub fn bt2020_pq() -> Self {
        Self {
            primaries: 9,
            transfer_characteristics: 16,
            matrix_coefficients: 9,
            full_range: false,
        }
    }

    pub fn bt2020_hlg() -> Self {
        Self {
            primaries: 9,
            transfer_characteristics: 18,
            matrix_coefficients: 9,
            full_range: false,
        }
    }

    pub fn is_hdr(self) -> bool {
        matches!(self.transfer_characteristics, 16 | 18) || self.primaries == 9
    }
}

/// High-precision planar YCbCr picture retaining source bit depth (8, 10, 12,
/// or 16 bits per component), chroma subsampling (4:2:0, 4:2:2, 4:4:4),
/// optional alpha plane, and HDR colourimetry end-to-end without RGB24 loss.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YuvPicture {
    width: u32,
    height: u32,
    bit_depth: u8,
    chroma: ChromaSubsampling,
    color: ColorMetadata,
    y: Vec<u16>,
    cb: Vec<u16>,
    cr: Vec<u16>,
    alpha: Option<Vec<u16>>,
}

/// Unpack an uncompressed 16-bit little-endian planar YCbCr frame (`P016`, `Y216`,
/// or `Y416`) back into a 16-bit `YuvPicture`.
pub fn unpack_yuv16(
    data: &[u8],
    width: usize,
    height: usize,
    chroma: ChromaSubsampling,
    color: ColorMetadata,
) -> Result<YuvPicture, String> {
    if width == 0 || height == 0 {
        return Err("yuv16 requires nonzero width and height".into());
    }
    let (sub_w, sub_h) = match chroma {
        ChromaSubsampling::Yuv420 => (2usize, 2usize),
        ChromaSubsampling::Yuv422 => (2usize, 1usize),
        ChromaSubsampling::Yuv444 => (1usize, 1usize),
    };
    if width % sub_w != 0 || height % sub_h != 0 {
        return Err("yuv16 dimensions do not align with chroma subsampling".into());
    }
    let y_len = width.checked_mul(height).ok_or("yuv16 luma overflow")?;
    let c_len = (width / sub_w)
        .checked_mul(height / sub_h)
        .ok_or("yuv16 chroma overflow")?;
    let expected = y_len
        .checked_add(c_len.checked_mul(2).ok_or("yuv16 size overflow")?)
        .and_then(|n| n.checked_mul(2))
        .ok_or("yuv16 byte length overflow")?;
    if data.len() < expected {
        return Err(format!(
            "Truncated yuv16 frame ({} bytes, expected {expected})",
            data.len()
        ));
    }
    let y_end = y_len * 2;
    let cb_end = y_end + c_len * 2;
    let cr_end = cb_end + c_len * 2;
    let y: Vec<u16> = data[..y_end]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let cb: Vec<u16> = data[y_end..cb_end]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let cr: Vec<u16> = data[cb_end..cr_end]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    YuvPicture::new(
        width as u32,
        height as u32,
        16,
        chroma,
        color,
        y,
        cb,
        cr,
        None,
    )
    .map_err(|e| e.to_string())
}

impl YuvPicture {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: u32,
        height: u32,
        bit_depth: u8,
        chroma: ChromaSubsampling,
        color: ColorMetadata,
        y: Vec<u16>,
        cb: Vec<u16>,
        cr: Vec<u16>,
        alpha: Option<Vec<u16>>,
    ) -> Result<Self, TimeRemapError> {
        if width == 0 || height == 0 {
            return Err(invalid("a YUV picture must hold at least one pixel"));
        }
        if !matches!(bit_depth, 8 | 10 | 12 | 16) {
            return Err(invalid("bit depth must be 8, 10, 12, or 16"));
        }
        let luma_len = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| invalid("YUV picture dimensions overflow"))?;
        let (cw, ch) = chroma.chroma_dimensions(width, height);
        let chroma_len = (cw as usize)
            .checked_mul(ch as usize)
            .ok_or_else(|| invalid("YUV chroma dimensions overflow"))?;
        if y.len() != luma_len || cb.len() != chroma_len || cr.len() != chroma_len {
            return Err(mismatch("YUV plane sizes do not match picture geometry"));
        }
        if let Some(ref a) = alpha {
            if a.len() != luma_len {
                return Err(mismatch("YUV alpha plane size does not match luma geometry"));
            }
        }
        Ok(Self {
            width,
            height,
            bit_depth,
            chroma,
            color,
            y,
            cb,
            cr,
            alpha,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn bit_depth(&self) -> u8 {
        self.bit_depth
    }
    pub fn chroma(&self) -> ChromaSubsampling {
        self.chroma
    }
    pub fn color(&self) -> ColorMetadata {
        self.color
    }
    pub fn y(&self) -> &[u16] {
        &self.y
    }
    pub fn cb(&self) -> &[u16] {
        &self.cb
    }
    pub fn cr(&self) -> &[u16] {
        &self.cr
    }
    /// Mutable sample slices retain the declared size and subsampling.
    pub fn color_planes_mut(&mut self) -> (&mut [u16], &mut [u16], &mut [u16]) {
        (&mut self.y, &mut self.cb, &mut self.cr)
    }
    pub fn alpha(&self) -> Option<&[u16]> {
        self.alpha.as_deref()
    }
    pub fn chroma_dimensions(&self) -> (u32, u32) {
        self.chroma.chroma_dimensions(self.width, self.height)
    }
    pub fn max_sample(&self) -> u16 {
        ((1u32 << self.bit_depth) - 1) as u16
    }

    /// Normalized `[0.0, 1.0]` luma plane preserving full source bit depth.
    pub fn brightness(&self) -> Vec<f64> {
        let scale = f64::from(self.max_sample()).max(1.0);
        self.y.iter().map(|&v| f64::from(v) / scale).collect()
    }

    /// Build an 8-bit 4:2:0 planar `YuvPicture` directly from 8-bit Y, U, V planes.
    pub fn from_yuv420p8(
        width: usize,
        height: usize,
        color: ColorMetadata,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> Result<Self, TimeRemapError> {
        let w = u32::try_from(width).map_err(|_| invalid("YUV width overflows u32"))?;
        let h = u32::try_from(height).map_err(|_| invalid("YUV height overflows u32"))?;
        Self::new(
            w,
            h,
            8,
            ChromaSubsampling::Yuv420,
            color,
            y.iter().copied().map(u16::from).collect(),
            u.iter().copied().map(u16::from).collect(),
            v.iter().copied().map(u16::from).collect(),
            None,
        )
    }

    /// Convert to 8-bit 4:2:0 planar `(Y, U, V)` byte buffers for H.264 / VP8 encoding.
    pub fn to_yuv420p8(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let converted;
        let src = if self.bit_depth == 8 && self.chroma == ChromaSubsampling::Yuv420 {
            self
        } else {
            converted = self.convert(8, ChromaSubsampling::Yuv420);
            &converted
        };
        (
            src.y.iter().map(|&v| v.min(255) as u8).collect(),
            src.cb.iter().map(|&v| v.min(255) as u8).collect(),
            src.cr.iter().map(|&v| v.min(255) as u8).collect(),
        )
    }

    /// Resample bit depth (`8 | 10 | 12 | 16`) and chroma subsampling (`4:2:0 | 4:2:2 | 4:4:4`)
    /// while preserving `ColorMetadata` and optional alpha.
    pub fn convert(&self, target_bit_depth: u8, target_chroma: ChromaSubsampling) -> Self {
        let dst_bd = match target_bit_depth {
            8 | 10 | 12 | 16 => target_bit_depth,
            _ => self.bit_depth,
        };
        if dst_bd == self.bit_depth && target_chroma == self.chroma {
            return self.clone();
        }
        let scale_sample = |v: u16| -> u16 {
            if dst_bd == self.bit_depth {
                v
            } else if dst_bd > self.bit_depth {
                let shift = dst_bd - self.bit_depth;
                (u32::from(v) << shift).min((1u32 << dst_bd) - 1) as u16
            } else {
                let shift = self.bit_depth - dst_bd;
                let half = 1u32 << (shift - 1);
                ((u32::from(v) + half) >> shift).min((1u32 << dst_bd) - 1) as u16
            }
        };
        let y: Vec<u16> = self.y.iter().copied().map(scale_sample).collect();
        let alpha = self
            .alpha
            .as_ref()
            .map(|a| a.iter().copied().map(scale_sample).collect());

        let (src_cw, src_ch) = self.chroma_dimensions();
        let (dst_cw, dst_ch) = target_chroma.chroma_dimensions(self.width, self.height);
        let resample_plane = |plane: &[u16]| -> Vec<u16> {
            if src_cw == dst_cw && src_ch == dst_ch {
                return plane.iter().copied().map(scale_sample).collect();
            }
            let sw = src_cw as usize;
            let sh = src_ch as usize;
            let dw = dst_cw as usize;
            let dh = dst_ch as usize;
            let mut out = Vec::with_capacity(dw * dh);
            let max_v = f64::from(((1u32 << dst_bd) - 1) as u16);
            for dy in 0..dh {
                let sy = ((dy as f64 + 0.5) * (sh as f64 / dh as f64) - 0.5)
                    .clamp(0.0, (sh - 1) as f64);
                let y0 = sy.floor() as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let fy = sy - y0 as f64;
                for dx in 0..dw {
                    let sx = ((dx as f64 + 0.5) * (sw as f64 / dw as f64) - 0.5)
                        .clamp(0.0, (sw - 1) as f64);
                    let x0 = sx.floor() as usize;
                    let x1 = (x0 + 1).min(sw - 1);
                    let fx = sx - x0 as f64;
                    let s00 = f64::from(scale_sample(plane[y0 * sw + x0]));
                    let s10 = f64::from(scale_sample(plane[y0 * sw + x1]));
                    let s01 = f64::from(scale_sample(plane[y1 * sw + x0]));
                    let s11 = f64::from(scale_sample(plane[y1 * sw + x1]));
                    let top = s00 + (s10 - s00) * fx;
                    let bot = s01 + (s11 - s01) * fx;
                    let val = top + (bot - top) * fy;
                    out.push(val.round().clamp(0.0, max_v) as u16);
                }
            }
            out
        };
        let cb = resample_plane(&self.cb);
        let cr = resample_plane(&self.cr);
        Self {
            width: self.width,
            height: self.height,
            bit_depth: dst_bd,
            chroma: target_chroma,
            color: self.color,
            y,
            cb,
            cr,
            alpha,
        }
    }

    /// Convert a 16-bit RGB(+Alpha) `Picture` into planar `YuvPicture` using
    /// the exact BT.601 / BT.709 / BT.2020 NCL matrix and range in `color`.
    pub fn from_picture(
        pic: &Picture,
        bit_depth: u8,
        chroma: ChromaSubsampling,
        color: ColorMetadata,
    ) -> Self {
        let bd = match bit_depth {
            8 | 10 | 12 | 16 => bit_depth,
            _ => 10,
        };
        let (kr, kb) = match color.matrix_coefficients {
            1 => (0.2126, 0.0722),        // BT.709
            9 | 10 => (0.2627, 0.0593),   // BT.2020
            _ => (0.299, 0.114),          // BT.601
        };
        let kg = 1.0 - kr - kb;
        let max_v = f64::from(((1u32 << bd) - 1) as u16);
        let shift_scale = f64::from(1u32 << (bd - 8));
        let (y_off, y_span, c_off, c_span) = if color.full_range {
            (0.0, max_v, max_v * 0.5 + 0.5, max_v)
        } else {
            (
                16.0 * shift_scale,
                219.0 * shift_scale,
                128.0 * shift_scale,
                224.0 * shift_scale,
            )
        };
        let w = pic.width() as usize;
        let h = pic.height() as usize;
        let mut y_plane = Vec::with_capacity(w * h);
        let mut cb_full = Vec::with_capacity(w * h);
        let mut cr_full = Vec::with_capacity(w * h);
        for c in pic.pixels() {
            let r = f64::from(c.r) / 65535.0;
            let g = f64::from(c.g) / 65535.0;
            let b = f64::from(c.b) / 65535.0;
            let y = kr * r + kg * g + kb * b;
            let cb = 0.5 * (b - y) / (1.0 - kb);
            let cr = 0.5 * (r - y) / (1.0 - kr);
            y_plane.push((y_off + y * y_span).round().clamp(0.0, max_v) as u16);
            cb_full.push((c_off + cb * c_span).round().clamp(0.0, max_v) as u16);
            cr_full.push((c_off + cr * c_span).round().clamp(0.0, max_v) as u16);
        }
        let alpha = pic.alpha().map(|a| {
            a.iter()
                .map(|&v| ((f64::from(v) / 65535.0) * max_v).round().clamp(0.0, max_v) as u16)
                .collect()
        });
        let full444 = Self {
            width: pic.width(),
            height: pic.height(),
            bit_depth: bd,
            chroma: ChromaSubsampling::Yuv444,
            color,
            y: y_plane,
            cb: cb_full,
            cr: cr_full,
            alpha,
        };
        if chroma == ChromaSubsampling::Yuv444 {
            full444
        } else {
            full444.convert(bd, chroma)
        }
    }

    /// Convert this planar `YuvPicture` to a 16-bit `Picture` using its exact
    /// bit depth, chroma subsampling, colour matrix, and optional alpha.
    pub fn to_picture16(&self) -> Picture {
        let (kr, kb) = match self.color.matrix_coefficients {
            1 => (0.2126, 0.0722),
            9 | 10 => (0.2627, 0.0593),
            _ => (0.299, 0.114),
        };
        let kg = 1.0 - kr - kb;
        let max_v = f64::from(self.max_sample()).max(1.0);
        let shift_scale = f64::from(1u32 << (self.bit_depth - 8));
        let (y_off, y_span, c_off, c_span) = if self.color.full_range {
            (0.0, max_v, max_v * 0.5 + 0.5, max_v)
        } else {
            (
                16.0 * shift_scale,
                219.0 * shift_scale,
                128.0 * shift_scale,
                224.0 * shift_scale,
            )
        };
        let w = self.width as usize;
        let h = self.height as usize;
        let (cw, ch) = self.chroma_dimensions();
        let cwu = cw as usize;
        let chu = ch as usize;
        let (sub_x, sub_y) = match self.chroma {
            ChromaSubsampling::Yuv420 => (2usize, 2usize),
            ChromaSubsampling::Yuv422 => (2usize, 1usize),
            ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        let mut pixels = Vec::with_capacity(w * h);
        for row in 0..h {
            let cy = (row / sub_y).min(chu.saturating_sub(1));
            for col in 0..w {
                let cx = (col / sub_x).min(cwu.saturating_sub(1));
                let yv = (f64::from(self.y[row * w + col]) - y_off) / y_span;
                let cb = (f64::from(self.cb[cy * cwu + cx]) - c_off) / c_span;
                let cr = (f64::from(self.cr[cy * cwu + cx]) - c_off) / c_span;
                let r = (yv + 2.0 * (1.0 - kr) * cr).clamp(0.0, 1.0);
                let b = (yv + 2.0 * (1.0 - kb) * cb).clamp(0.0, 1.0);
                let g = ((yv - kr * r - kb * b) / kg).clamp(0.0, 1.0);
                pixels.push(Colour::new(
                    (r * 65535.0).round() as u16,
                    (g * 65535.0).round() as u16,
                    (b * 65535.0).round() as u16,
                ));
            }
        }
        let alpha = self.alpha.as_ref().map(|plane| {
            plane
                .iter()
                .map(|&v| ((f64::from(v) / max_v) * 65535.0).round().clamp(0.0, 65535.0) as u16)
                .collect()
        });
        Picture {
            width: self.width,
            height: self.height,
            pixels,
            alpha,
        }
    }

    /// Convert this planar `YuvPicture` to packed 8-bit RGB24 bytes.
    pub fn to_rgb24(&self) -> Vec<u8> {
        self.to_picture16().to_rgb24()
    }
}

fn mix_depth(left: u16, right: u16, share: f64, max_val: f64) -> u16 {
    let value = f64::from(left) + (f64::from(right) - f64::from(left)) * share;
    value.round().clamp(0.0, max_val) as u16
}

/// Blend two high-precision planar YCbCr pictures directly at their native bit
/// depth and chroma subsampling without RGB conversion.
pub fn blend_yuv(
    first: &YuvPicture,
    second: &YuvPicture,
    fraction: f64,
) -> Result<YuvPicture, TimeRemapError> {
    if first.width != second.width
        || first.height != second.height
        || first.bit_depth != second.bit_depth
        || first.chroma != second.chroma
    {
        return Err(mismatch("the two YUV pictures do not share geometry, depth, and chroma"));
    }
    let share = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let max_val = f64::from(first.max_sample());
    let y: Vec<u16> = first
        .y
        .iter()
        .zip(&second.y)
        .map(|(&l, &r)| mix_depth(l, r, share, max_val))
        .collect();
    let cb: Vec<u16> = first
        .cb
        .iter()
        .zip(&second.cb)
        .map(|(&l, &r)| mix_depth(l, r, share, max_val))
        .collect();
    let cr: Vec<u16> = first
        .cr
        .iter()
        .zip(&second.cr)
        .map(|(&l, &r)| mix_depth(l, r, share, max_val))
        .collect();
    let alpha = if first.alpha.is_some() || second.alpha.is_some() {
        let opaque = first.max_sample();
        let len = first.y.len();
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            let l = first.alpha.as_ref().map_or(opaque, |a| a[idx]);
            let r = second.alpha.as_ref().map_or(opaque, |a| a[idx]);
            out.push(mix_depth(l, r, share, max_val));
        }
        Some(out)
    } else {
        None
    };
    Ok(YuvPicture {
        width: first.width,
        height: first.height,
        bit_depth: first.bit_depth,
        chroma: first.chroma,
        color: first.color,
        y,
        cb,
        cr,
        alpha,
    })
}

/// Estimate bidirectional optical flow directly on full-bit-depth YUV luma
/// planes, optionally using an accelerator-backed pyramid smoother.
pub fn estimate_motion_pair_yuv_with_smoother(
    first: &YuvPicture,
    second: &YuvPicture,
    settings: MotionSettings,
    smoother: Option<PyramidSmoother<'_>>,
) -> Result<MotionPair, TimeRemapError> {
    if first.width != second.width || first.height != second.height {
        return Err(mismatch("the two YUV pictures are not the same size"));
    }
    let first_levels =
        pyramid_with_smoother(first.brightness(), first.width, first.height, smoother);
    let second_levels =
        pyramid_with_smoother(second.brightness(), second.width, second.height, smoother);
    let forward = estimate_through_levels(&first_levels, &second_levels, settings);
    let backward = estimate_through_levels(&second_levels, &first_levels, settings);
    let occlusion = measure_occlusion(&forward, &backward);
    Ok(MotionPair {
        forward,
        backward,
        occlusion,
    })
}

/// Motion-compensated synthesis directly on high-precision YCbCr planes
/// (preserving 10/12/16-bit depth, 4:2:0/4:2:2/4:4:4 chroma, alpha, and HDR).
pub fn synthesize_yuv(
    first: &YuvPicture,
    second: &YuvPicture,
    fraction: f64,
    motion: &MotionPair,
) -> Result<YuvPicture, TimeRemapError> {
    if first.width != second.width
        || first.height != second.height
        || first.bit_depth != second.bit_depth
        || first.chroma != second.chroma
    {
        return Err(mismatch("the two YUV pictures do not share geometry, depth, and chroma"));
    }
    if motion.forward.width != first.width || motion.forward.height != first.height {
        return Err(mismatch("the motion was measured on another picture"));
    }
    let share = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let max_val = f64::from(first.max_sample());
    let opaque = first.max_sample();
    let carry_alpha = first.alpha.is_some() || second.alpha.is_some();

    let mut y_out = Vec::with_capacity(first.y.len());
    let mut a_out = if carry_alpha {
        Some(Vec::with_capacity(first.y.len()))
    } else {
        None
    };

    for y in 0..first.height {
        for x in 0..first.width {
            let (dx, dy) = motion
                .forward
                .at_point(x as f64, y as f64)
                .unwrap_or((0.0, 0.0));
            let from_x = x as f64 - share * dx;
            let from_y = y as f64 - share * dy;
            let to_x = x as f64 + (1.0 - share) * dx;
            let to_y = y as f64 + (1.0 - share) * dy;
            let s1 = sample_plane_u16(&first.y, first.width, first.height, from_x, from_y, max_val);
            let s2 = sample_plane_u16(&second.y, second.width, second.height, to_x, to_y, max_val);
            let first_hidden = motion.occlusion.hides_from_second(
                from_x.round().clamp(0.0, first.width as f64 - 1.0) as u32,
                from_y.round().clamp(0.0, first.height as f64 - 1.0) as u32,
            );
            let second_hidden = motion.occlusion.hides_from_first(
                to_x.round().clamp(0.0, second.width as f64 - 1.0) as u32,
                to_y.round().clamp(0.0, second.height as f64 - 1.0) as u32,
            );
            let mut w1 = (1.0 - share) * if first_hidden { 0.0 } else { 1.0 };
            let mut w2 = share * if second_hidden { 0.0 } else { 1.0 };
            if s1.is_none() {
                w1 = 0.0;
            }
            if s2.is_none() {
                w2 = 0.0;
            }
            let total = w1 + w2;
            let sample = if total > 0.0 {
                mix_depth(s1.unwrap_or(0), s2.unwrap_or(0), w2 / total, max_val)
            } else if let Some(v) = s1 {
                v
            } else if let Some(v) = s2 {
                v
            } else {
                0
            };
            y_out.push(sample);

            if let Some(ref mut a_buf) = a_out {
                let a1 = match &first.alpha {
                    Some(plane) => {
                        sample_plane_u16(plane, first.width, first.height, from_x, from_y, max_val)
                    }
                    None => s1.map(|_| opaque),
                };
                let a2 = match &second.alpha {
                    Some(plane) => {
                        sample_plane_u16(plane, second.width, second.height, to_x, to_y, max_val)
                    }
                    None => s2.map(|_| opaque),
                };
                let a = if total > 0.0 {
                    mix_depth(
                        a1.unwrap_or(opaque),
                        a2.unwrap_or(opaque),
                        w2 / total,
                        max_val,
                    )
                } else if let Some(v) = a1 {
                    v
                } else if let Some(v) = a2 {
                    v
                } else {
                    opaque
                };
                a_buf.push(a);
            }
        }
    }

    let (cw, ch) = first.chroma_dimensions();
    let (sx, sy) = first.chroma.chroma_scale();
    let neutral_chroma = 1u16 << (first.bit_depth - 1);
    let mut cb_out = Vec::with_capacity(first.cb.len());
    let mut cr_out = Vec::with_capacity(first.cr.len());
    for cy in 0..ch {
        for cx in 0..cw {
            let lx = (cx as f64 / sx).min(first.width as f64 - 1.0);
            let ly = (cy as f64 / sy).min(first.height as f64 - 1.0);
            let (dx, dy) = motion.forward.at_point(lx, ly).unwrap_or((0.0, 0.0));
            let cdx = dx * sx;
            let cdy = dy * sy;
            let from_cx = cx as f64 - share * cdx;
            let from_cy = cy as f64 - share * cdy;
            let to_cx = cx as f64 + (1.0 - share) * cdx;
            let to_cy = cy as f64 + (1.0 - share) * cdy;
            let from_lx = (lx - share * dx).round().clamp(0.0, first.width as f64 - 1.0) as u32;
            let from_ly = (ly - share * dy).round().clamp(0.0, first.height as f64 - 1.0) as u32;
            let to_lx = (lx + (1.0 - share) * dx)
                .round()
                .clamp(0.0, second.width as f64 - 1.0) as u32;
            let to_ly = (ly + (1.0 - share) * dy)
                .round()
                .clamp(0.0, second.height as f64 - 1.0) as u32;
            let first_hidden = motion.occlusion.hides_from_second(from_lx, from_ly);
            let second_hidden = motion.occlusion.hides_from_first(to_lx, to_ly);

            let cb1 = sample_plane_u16(&first.cb, cw, ch, from_cx, from_cy, max_val);
            let cb2 = sample_plane_u16(&second.cb, cw, ch, to_cx, to_cy, max_val);
            let cr1 = sample_plane_u16(&first.cr, cw, ch, from_cx, from_cy, max_val);
            let cr2 = sample_plane_u16(&second.cr, cw, ch, to_cx, to_cy, max_val);

            let mut w1 = (1.0 - share) * if first_hidden { 0.0 } else { 1.0 };
            let mut w2 = share * if second_hidden { 0.0 } else { 1.0 };
            if cb1.is_none() {
                w1 = 0.0;
            }
            if cb2.is_none() {
                w2 = 0.0;
            }
            let total = w1 + w2;
            let cb_v = if total > 0.0 {
                mix_depth(
                    cb1.unwrap_or(neutral_chroma),
                    cb2.unwrap_or(neutral_chroma),
                    w2 / total,
                    max_val,
                )
            } else if let Some(v) = cb1 {
                v
            } else if let Some(v) = cb2 {
                v
            } else {
                neutral_chroma
            };
            let cr_v = if total > 0.0 {
                mix_depth(
                    cr1.unwrap_or(neutral_chroma),
                    cr2.unwrap_or(neutral_chroma),
                    w2 / total,
                    max_val,
                )
            } else if let Some(v) = cr1 {
                v
            } else if let Some(v) = cr2 {
                v
            } else {
                neutral_chroma
            };
            cb_out.push(cb_v);
            cr_out.push(cr_v);
        }
    }

    Ok(YuvPicture {
        width: first.width,
        height: first.height,
        bit_depth: first.bit_depth,
        chroma: first.chroma,
        color: first.color,
        y: y_out,
        cb: cb_out,
        cr: cr_out,
        alpha: a_out,
    })
}

/// Render an ordered section of high-precision YCbCr pictures along a retimed
/// sample schedule, keeping full source bit depth, chroma subsampling, alpha,
/// and HDR colourimetry intact.
pub fn render_yuv_samples_with_smoother(
    pictures: &[YuvPicture],
    samples: &[FrameSample],
    method: Interpolation,
    settings: MotionSettings,
    smoother: Option<PyramidSmoother<'_>>,
) -> Result<Vec<YuvPicture>, TimeRemapError> {
    let mut measured = None;
    let mut rendered = Vec::new();
    rendered
        .try_reserve_exact(samples.len())
        .map_err(|_| invalid("cannot allocate output pictures"))?;
    for sample in samples {
        let picture = |index: u64| {
            usize::try_from(index)
                .ok()
                .and_then(|i| pictures.get(i))
                .ok_or_else(|| invalid("source frame is out of range"))
        };
        let first = picture(sample.source_frame)?;
        let second = picture(sample.next_source_frame)?;
        if sample.source_frame == sample.next_source_frame || sample.fraction == 0.0 {
            rendered.push(first.clone());
            continue;
        }
        match method {
            Interpolation::Blend => rendered.push(blend_yuv(first, second, sample.fraction)?),
            Interpolation::Motion => {
                let pair = (sample.source_frame, sample.next_source_frame);
                if measured.as_ref().is_none_or(|(key, _)| *key != pair) {
                    measured = Some((
                        pair,
                        estimate_motion_pair_yuv_with_smoother(first, second, settings, smoother)?,
                    ));
                }
                let (_, motion) = measured.as_ref().expect("the motion was measured");
                rendered.push(synthesize_yuv(first, second, sample.fraction, motion)?);
            }
        }
    }
    Ok(rendered)
}

// ---------------------------------------------------------------------------
// The audio
// ---------------------------------------------------------------------------

/// One frame of a time-stretch plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StretchFrame {
    /// The first sample of the source the frame reads.
    pub source_offset: usize,
    /// The first sample of the output the frame is written to.
    pub output_offset: usize,
    /// How many samples the frame covers.
    pub length: usize,
}

/// A plan that stretches or compresses audio without moving its pitch.
#[derive(Clone, Debug, PartialEq)]
pub struct StretchPlan {
    frames: Vec<StretchFrame>,
    input_samples: usize,
    output_samples: usize,
    ratio: f64,
}

impl StretchPlan {
    /// The frames of the plan, in the order they are written.
    pub fn frames(&self) -> &[StretchFrame] {
        &self.frames
    }

    /// How many samples of source the plan reads.
    pub fn input_samples(&self) -> usize {
        self.input_samples
    }

    /// How many samples of output the plan writes.
    pub fn output_samples(&self) -> usize {
        self.output_samples
    }

    /// The length of the output as a share of the length of the source.
    pub fn ratio(&self) -> f64 {
        self.ratio
    }
}

/// The plan that stretches or compresses the audio, keeping its pitch.
///
/// The plan reads the source in frames that overlap one another by half, and
/// each frame is moved to the place where it matches the frame before it
/// best, which is what keeps the waveform from breaking up when the frames
/// are laid over one another. The pitch is kept because no sample is ever
/// read at a different rate: the same samples are written in a different
/// order.
pub fn plan_stretch(
    input: &[f64],
    ratio: f64,
    frame: usize,
    search: usize,
) -> Result<StretchPlan, TimeRemapError> {
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(invalid(
            "the stretch must be a positive share of the source",
        ));
    }
    if frame < 2 {
        return Err(invalid("a frame must hold at least two samples"));
    }
    if input.len() < frame {
        return Err(invalid("the source is shorter than one frame"));
    }
    let exact_output = (input.len() as f64 * ratio).round();
    if !exact_output.is_finite() || exact_output < 0.0 || exact_output >= usize::MAX as f64 {
        return Err(invalid("the stretched audio length overflows addressable samples"));
    }
    let output_samples = exact_output as usize;
    let hop = frame / 2;
    let count = if output_samples == 0 {
        0
    } else {
        output_samples.div_ceil(hop)
    };
    let last_source = input.len() - frame;
    let mut frames = Vec::new();
    frames
        .try_reserve_exact(count)
        .map_err(|_| invalid("cannot allocate the audio stretch plan"))?;
    let mut previous: Option<usize> = None;
    for index in 0..count {
        let output_offset = index * hop;
        let nominal = ((index * hop) as f64 / ratio).round() as i64;
        let nominal = nominal.clamp(0, last_source as i64) as usize;
        let chosen = match previous {
            None => nominal,
            Some(previous_offset) => {
                let continuation = previous_offset + hop;
                let mut best = nominal;
                let mut best_score = f64::NEG_INFINITY;
                let low = nominal.saturating_sub(search);
                let high = nominal.saturating_add(search).min(last_source);
                for candidate in low..=high {
                    let score = match_score(input, continuation, candidate, hop);
                    if score > best_score {
                        best_score = score;
                        best = candidate;
                    }
                }
                best
            }
        };
        frames.push(StretchFrame {
            source_offset: chosen,
            output_offset,
            length: frame,
        });
        previous = Some(chosen);
    }
    Ok(StretchPlan {
        frames,
        input_samples: input.len(),
        output_samples,
        ratio,
    })
}

/// How well a candidate frame matches the frame that came before it.
fn match_score(input: &[f64], continuation: usize, candidate: usize, hop: usize) -> f64 {
    let mut first = 0.0;
    let mut second = 0.0;
    let mut product = 0.0;
    for index in 0..hop {
        let left = match input.get(continuation + index) {
            Some(value) => *value,
            None => return f64::NEG_INFINITY,
        };
        let right = match input.get(candidate + index) {
            Some(value) => *value,
            None => return f64::NEG_INFINITY,
        };
        first += left * left;
        second += right * right;
        product += left * right;
    }
    if first <= 0.0 || second <= 0.0 {
        return 0.0;
    }
    product / (first.sqrt() * second.sqrt())
}

/// The stretched audio, laid out from the plan.
pub fn synthesize_stretch(input: &[f64], plan: &StretchPlan) -> Vec<f64> {
    try_synthesize_stretch(input, plan).expect("stretch output allocation")
}

fn try_alloc_f64(len: usize, value: f64, what: &str) -> Result<Vec<f64>, TimeRemapError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| invalid(&format!("cannot allocate {what}")))?;
    out.resize(len, value);
    Ok(out)
}

fn try_synthesize_stretch(input: &[f64], plan: &StretchPlan) -> Result<Vec<f64>, TimeRemapError> {
    let mut output = try_alloc_f64(plan.output_samples, 0.0, "the WSOLA output buffer")?;
    let mut weight = try_alloc_f64(plan.output_samples, 0.0, "the WSOLA weight buffer")?;
    for frame in plan.frames() {
        let window = hann(frame.length);
        for index in 0..frame.length {
            let output_index = frame.output_offset + index;
            if output_index >= plan.output_samples {
                break;
            }
            let Some(sample) = input.get(frame.source_offset + index) else {
                break;
            };
            output[output_index] += sample * window[index];
            weight[output_index] += window[index];
        }
    }
    for (index, value) in output.iter_mut().enumerate() {
        if weight[index] > 0.0 {
            *value /= weight[index];
        }
    }
    Ok(output)
}

/// The window that lays one frame over the next, matched at the ends.
fn hann(length: usize) -> Vec<f64> {
    (0..length)
        .map(|index| {
            let place = index as f64 / length as f64;
            0.5 * (1.0 - (2.0 * std::f64::consts::PI * place).cos())
        })
        .collect()
}

/// The strength of a frequency in a set of samples.
pub fn strength_at(samples: &[f64], frequency: f64, rate: f64) -> f64 {
    if samples.is_empty() || rate <= 0.0 {
        return 0.0;
    }
    let mut real = 0.0;
    let mut imaginary = 0.0;
    for (index, sample) in samples.iter().enumerate() {
        let angle = 2.0 * std::f64::consts::PI * frequency * index as f64 / rate;
        real += sample * angle.cos();
        imaginary -= sample * angle.sin();
    }
    real.hypot(imaginary)
}

// ---------------------------------------------------------------------------
// The audio rebuilt from its own parts
// ---------------------------------------------------------------------------

/// One frame of a rebuild of the audio from its own parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseFrame {
    /// The first sample of the source the frame reads.
    pub source_offset: usize,
    /// The first sample of the output the frame is written to.
    pub output_offset: usize,
    /// How many samples the frame covers.
    pub length: usize,
}

/// A plan that rebuilds the audio from its own parts, keeping its pitch.
///
/// The plan reads the source a frame at a time and writes the frames further
/// apart than it reads them, so the audio lasts longer without being played
/// at a different pitch: the parts of the sound are put back together at the
/// same frequencies they were found at.
#[derive(Clone, Debug, PartialEq)]
pub struct PhasePlan {
    frames: Vec<PhaseFrame>,
    input_samples: usize,
    output_samples: usize,
    ratio: f64,
    frame: usize,
    analysis_hop: usize,
    synthesis_hop: usize,
}

impl PhasePlan {
    /// The frames of the plan, in the order they are written.
    pub fn frames(&self) -> &[PhaseFrame] {
        &self.frames
    }

    /// How many samples of source the plan reads.
    pub fn input_samples(&self) -> usize {
        self.input_samples
    }

    /// How many samples of output the plan writes.
    pub fn output_samples(&self) -> usize {
        self.output_samples
    }

    /// The length of the output as a share of the length of the source.
    pub fn ratio(&self) -> f64 {
        self.ratio
    }

    /// How far the source is read between one frame and the next.
    pub fn analysis_hop(&self) -> usize {
        self.analysis_hop
    }

    /// How far the output is written between one frame and the next.
    pub fn synthesis_hop(&self) -> usize {
        self.synthesis_hop
    }
}

/// The plan that rebuilds the audio from its own parts, keeping its pitch.
///
/// The frame length must be a power of two, because the parts of a frame are
/// found with a transform that works on powers of two.
pub fn plan_phase_stretch(
    input: &[f64],
    ratio: f64,
    frame: usize,
) -> Result<PhasePlan, TimeRemapError> {
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(invalid(
            "the stretch must be a positive share of the source",
        ));
    }
    if frame < 4 || !frame.is_power_of_two() {
        return Err(invalid(
            "a frame must be a power of two of at least four samples",
        ));
    }
    if input.is_empty() {
        return Err(invalid("the source holds no samples"));
    }
    let output_samples = (input.len() as f64 * ratio).round() as usize;
    let analysis_hop = frame / 4;
    let synthesis_hop = ((analysis_hop as f64 * ratio).round() as usize).max(1);
    let count = if output_samples == 0 {
        0
    } else {
        (output_samples + synthesis_hop - 1) / synthesis_hop
    };
    let frames = (0..count)
        .map(|index| PhaseFrame {
            source_offset: index * analysis_hop,
            output_offset: index * synthesis_hop,
            length: frame,
        })
        .collect();
    Ok(PhasePlan {
        frames,
        input_samples: input.len(),
        output_samples,
        ratio,
        frame,
        analysis_hop,
        synthesis_hop,
    })
}

/// The audio rebuilt from its own parts, laid out from the plan.
pub fn synthesize_phase_stretch(input: &[f64], plan: &PhasePlan) -> Vec<f64> {
    let length = plan.frame;
    let window = hann(length);
    let mut output = vec![0.0; plan.output_samples];
    let mut weight = vec![0.0; plan.output_samples];
    let mut real = vec![0.0f64; length];
    let mut imaginary = vec![0.0f64; length];
    let mut rebuilt_real = vec![0.0f64; length];
    let mut rebuilt_imaginary = vec![0.0f64; length];
    let mut phase = vec![0.0f64; length / 2 + 1];
    let mut analysis = vec![0.0f64; length / 2 + 1];
    let mut previous_analysis = vec![0.0f64; length / 2 + 1];
    let mut first = true;
    for frame in plan.frames() {
        for index in 0..length {
            let sample = input
                .get(frame.source_offset + index)
                .copied()
                .unwrap_or(0.0);
            real[index] = sample * window[index];
            imaginary[index] = 0.0;
        }
        transform(&mut real, &mut imaginary, false);
        for bin in 0..=length / 2 {
            let magnitude = real[bin].hypot(imaginary[bin]);
            analysis[bin] = imaginary[bin].atan2(real[bin]);
            let advance = 2.0 * std::f64::consts::PI * bin as f64 / length as f64;
            if first {
                phase[bin] = analysis[bin];
            } else {
                // The part of the sound at this bin is carried forward at the
                // rate it was found at, and the way it moved between the two
                // frames it was read at is carried with it.
                let expected = advance * plan.analysis_hop as f64;
                let deviation = wrap(analysis[bin] - previous_analysis[bin] - expected);
                phase[bin] += advance * plan.synthesis_hop as f64 + deviation;
            }
            let (sine, cosine) = phase[bin].sin_cos();
            rebuilt_real[bin] = magnitude * cosine;
            rebuilt_imaginary[bin] = magnitude * sine;
            if bin != 0 && bin != length / 2 {
                rebuilt_real[length - bin] = rebuilt_real[bin];
                rebuilt_imaginary[length - bin] = -rebuilt_imaginary[bin];
            }
        }
        transform(&mut rebuilt_real, &mut rebuilt_imaginary, true);
        for index in 0..length {
            let output_index = frame.output_offset + index;
            if output_index >= plan.output_samples {
                break;
            }
            output[output_index] += rebuilt_real[index] * window[index];
            weight[output_index] += window[index];
        }
        previous_analysis.copy_from_slice(&analysis);
        first = false;
    }
    for (index, value) in output.iter_mut().enumerate() {
        if weight[index] > 0.0 {
            *value /= weight[index];
        }
    }
    output
}

/// The angle brought back into the range a single turn covers.
fn wrap(angle: f64) -> f64 {
    let turn = 2.0 * std::f64::consts::PI;
    angle - turn * (angle / turn).round()
}

/// The transform of a set of samples into its parts, and back.
fn transform(real: &mut [f64], imaginary: &mut [f64], inverse: bool) {
    let length = real.len();
    if length < 2 {
        return;
    }
    let mut target = 0;
    for index in 1..length {
        let mut bit = length >> 1;
        while target & bit != 0 {
            target ^= bit;
            bit >>= 1;
        }
        target |= bit;
        if index < target {
            real.swap(index, target);
            imaginary.swap(index, target);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut size = 2;
    while size <= length {
        let angle = sign * 2.0 * std::f64::consts::PI / size as f64;
        let (step_sine, step_cosine) = angle.sin_cos();
        let mut start = 0;
        while start < length {
            let mut sine = 0.0;
            let mut cosine = 1.0;
            for offset in 0..size / 2 {
                let even_real = real[start + offset];
                let even_imaginary = imaginary[start + offset];
                let odd_real = real[start + offset + size / 2];
                let odd_imaginary = imaginary[start + offset + size / 2];
                let turned_real = odd_real * cosine - odd_imaginary * sine;
                let turned_imaginary = odd_real * sine + odd_imaginary * cosine;
                real[start + offset] = even_real + turned_real;
                imaginary[start + offset] = even_imaginary + turned_imaginary;
                real[start + offset + size / 2] = even_real - turned_real;
                imaginary[start + offset + size / 2] = even_imaginary - turned_imaginary;
                let next_cosine = cosine * step_cosine - sine * step_sine;
                sine = sine * step_cosine + cosine * step_sine;
                cosine = next_cosine;
            }
            start += size;
        }
        size *= 2;
    }
    if inverse {
        let scale = 1.0 / length as f64;
        for index in 0..length {
            real[index] *= scale;
            imaginary[index] *= scale;
        }
    }
}

// ---------------------------------------------------------------------------
// Curve-aware pitch-preserving audio remapping
// ---------------------------------------------------------------------------

/// How retimed audio handles pitch and duration changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioStretchMode {
    /// Phase vocoder (spectral phase propagation) — preserves original pitch
    /// across constant ratios, Linear/Bezier speed ramps, and Reverse segments.
    Phase,
    /// WSOLA (Waveform Similarity Overlap-Add) — preserves pitch and transient
    /// waveform coherence across constant speeds, ramps, and Reverse segments.
    Wsola,
    /// Varispeed linear resampling — pitch shifts proportionally with speed.
    Resample,
}

impl AudioStretchMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "phase" | "vocoder" | "pitch_preserve" => Some(Self::Phase),
            "wsola" | "overlap_add" => Some(Self::Wsola),
            "resample" | "varispeed" | "linear" => Some(Self::Resample),
            _ => None,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Phase => "phase",
            Self::Wsola => "wsola",
            Self::Resample => "resample",
        }
    }
}

fn sample_linear(samples: &[f64], position: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let last = (samples.len() - 1) as f64;
    let clamped = position.clamp(0.0, last);
    let lo = clamped.floor() as usize;
    let hi = (lo + 1).min(samples.len() - 1);
    let frac = clamped - lo as f64;
    samples[lo] * (1.0 - frac) + samples[hi] * frac
}

fn choose_fft_frame(src_len: usize, out_len: usize) -> usize {
    let cap = src_len.min(out_len).min(1024);
    let mut size = 1024usize;
    while size > cap && size > 16 {
        size >>= 1;
    }
    size
}

/// A spectral window and its output advance share the same size constraints.
/// Short input and output are zero-padded to the minimum transform length.
struct WindowPlan {
    length: usize,
    synthesis_hop: usize,
}

impl WindowPlan {
    fn for_segment(src_len: usize, out_len: usize, slowest: f64) -> Self {
        let length = choose_fft_frame(src_len, out_len);
        let base_hop = length / 4;
        let desired = if slowest < 1.0 {
            (base_hop as f64 * slowest.max(1e-6)).floor() as usize
        } else {
            base_hop
        };
        Self {
            length,
            synthesis_hop: desired.max(1).min(base_hop),
        }
    }
}

fn resample_segment(
    seg_src: &[f64],
    seg_out_len: usize,
    profile: SpeedProfile,
) -> Result<Vec<f64>, TimeRemapError> {
    if seg_out_len == 0 || seg_src.is_empty() {
        return try_alloc_f64(seg_out_len, 0.0, "the resampled audio segment");
    }
    let mean = profile.mean();
    let last_src = (seg_src.len() - 1) as f64;
    let denom = seg_out_len.max(1) as f64;
    let mut out = Vec::new();
    out.try_reserve_exact(seg_out_len)
        .map_err(|_| invalid("cannot allocate the resampled audio segment"))?;
    for idx in 0..seg_out_len {
        let share = (idx as f64 / denom).clamp(0.0, 1.0);
        let place = profile.place_at_share(share, mean);
        out.push(sample_linear(seg_src, place * last_src));
    }
    Ok(out)
}

/// Pitch-preserving phase vocoder operating along any `SpeedProfile`
/// (constant, linear ramp, or cubic Bezier ramp) with exact output length.
///
/// Caps the per-hop analysis advance to `<= frame / 2` during fast-forward
/// sections so phase unwrapping never aliases even at 4x-8x speed-up.
fn synthesize_phase_profile(
    seg_src: &[f64],
    seg_out_len: usize,
    profile: SpeedProfile,
) -> Result<Vec<f64>, TimeRemapError> {
    if seg_out_len == 0 {
        return Ok(Vec::new());
    }
    if seg_src.is_empty() {
        return try_alloc_f64(seg_out_len, 0.0, "the phase vocoder output buffer");
    }
    if let [sample] = seg_src {
        return try_alloc_f64(seg_out_len, *sample, "the phase vocoder output buffer");
    }
    let mean = profile.mean();
    if matches!(profile, SpeedProfile::Constant(speed) if (speed - 1.0).abs() < 1e-9)
        && seg_out_len == seg_src.len()
        && seg_src.len() >= 16
    {
        let mut out = Vec::new();
        out.try_reserve_exact(seg_src.len())
            .map_err(|_| invalid("cannot allocate the phase vocoder output buffer"))?;
        out.extend_from_slice(seg_src);
        return Ok(out);
    }

    let plan = WindowPlan::for_segment(seg_src.len(), seg_out_len, profile.slowest());
    let length = plan.length;
    // For fast-forward (duration ratio < 1.0), shrink the synthesis hop so the
    // analysis advance stays <= length / 4 and instantaneous-frequency phase
    // differences stay strictly inside (-pi, pi).
    let synthesis_hop = plan.synthesis_hop;
    let half = length / 2;
    let window = hann(length);
    let mut output = try_alloc_f64(seg_out_len, 0.0, "the phase vocoder output buffer")?;
    let mut weight = try_alloc_f64(seg_out_len, 0.0, "the phase vocoder weight buffer")?;
    let mut real = vec![0.0f64; length];
    let mut imaginary = vec![0.0f64; length];
    let mut rebuilt_real = vec![0.0f64; length];
    let mut rebuilt_imaginary = vec![0.0f64; length];
    let mut phase = vec![0.0f64; half + 1];
    let mut analysis = vec![0.0f64; half + 1];
    let mut previous_analysis = vec![0.0f64; half + 1];
    let mut previous_center = 0.0f64;
    let mut first = true;

    let src_span = (seg_src.len() - 1) as f64;
    let out_span = seg_out_len.max(1) as f64;
    let start_k = -((half as isize) / (synthesis_hop as isize) + 1);
    let end_k = ((seg_out_len + half) / synthesis_hop) as isize + 1;

    for k in start_k..=end_k {
        let out_center = k * synthesis_hop as isize;
        let out_start = out_center - half as isize;
        if out_start + length as isize <= 0 || out_start >= seg_out_len as isize {
            continue;
        }
        let share = (out_center as f64 / out_span).clamp(0.0, 1.0);
        let place = profile.place_at_share(share, mean);
        let src_center = place * src_span;

        for i in 0..length {
            let src_pos = src_center + (i as f64 - half as f64);
            let sample = if src_pos < 0.0 || src_pos > src_span {
                0.0
            } else {
                sample_linear(seg_src, src_pos)
            };
            real[i] = sample * window[i];
            imaginary[i] = 0.0;
        }
        transform(&mut real, &mut imaginary, false);

        let ha = src_center - previous_center;
        for bin in 0..=half {
            let magnitude = real[bin].hypot(imaginary[bin]);
            analysis[bin] = imaginary[bin].atan2(real[bin]);
            let omega = 2.0 * std::f64::consts::PI * bin as f64 / length as f64;
            if first {
                phase[bin] = analysis[bin];
            } else {
                let inst_freq = if ha.abs() > 1e-6 {
                    let expected = omega * ha;
                    let deviation = wrap(analysis[bin] - previous_analysis[bin] - expected);
                    omega + deviation / ha
                } else {
                    omega
                };
                phase[bin] += inst_freq * synthesis_hop as f64;
            }
            let (sine, cosine) = phase[bin].sin_cos();
            rebuilt_real[bin] = magnitude * cosine;
            rebuilt_imaginary[bin] = magnitude * sine;
            if bin != 0 && bin != half {
                rebuilt_real[length - bin] = rebuilt_real[bin];
                rebuilt_imaginary[length - bin] = -rebuilt_imaginary[bin];
            }
        }
        transform(&mut rebuilt_real, &mut rebuilt_imaginary, true);

        for i in 0..length {
            let dst = out_start + i as isize;
            if dst < 0 || dst >= seg_out_len as isize {
                continue;
            }
            let u = dst as usize;
            output[u] += rebuilt_real[i] * window[i];
            weight[u] += window[i] * window[i];
        }
        previous_analysis.copy_from_slice(&analysis);
        previous_center = src_center;
        first = false;
    }

    for i in 0..seg_out_len {
        if weight[i] > 1e-12 {
            output[i] /= weight[i];
        }
    }
    Ok(output)
}

/// Pitch-preserving WSOLA time-stretch along any `SpeedProfile`.
fn synthesize_wsola_profile(
    seg_src: &[f64],
    seg_out_len: usize,
    profile: SpeedProfile,
) -> Result<Vec<f64>, TimeRemapError> {
    if seg_out_len == 0 {
        return Ok(Vec::new());
    }
    let frame = choose_fft_frame(seg_src.len(), seg_out_len);
    if seg_src.len() < frame || frame < 16 || seg_out_len < frame {
        return resample_segment(seg_src, seg_out_len, profile);
    }
    let mean = profile.mean();
    if matches!(profile, SpeedProfile::Constant(speed) if (speed - 1.0).abs() < 1e-9)
        && seg_out_len == seg_src.len()
    {
        let mut out = Vec::new();
        out.try_reserve_exact(seg_src.len())
            .map_err(|_| invalid("cannot allocate the WSOLA output buffer"))?;
        out.extend_from_slice(seg_src);
        return Ok(out);
    }
    if let SpeedProfile::Constant(_) = profile {
        let ratio = seg_out_len as f64 / seg_src.len() as f64;
        let search = (frame / 4).max(16);
        if let Ok(plan) = plan_stretch(seg_src, ratio, frame, search) {
            let mut stretched = try_synthesize_stretch(seg_src, &plan)?;
            if seg_out_len > stretched.len() {
                stretched
                    .try_reserve_exact(seg_out_len - stretched.len())
                    .map_err(|_| invalid("cannot resize the WSOLA output buffer"))?;
            }
            stretched.resize(seg_out_len, 0.0);
            return Ok(stretched);
        }
    }
    // Curve-guided WSOLA for Linear / Bezier ramps.
    let hop = frame / 2;
    let search = (frame / 4).max(16);
    let last_source = seg_src.len() - frame;
    let count = seg_out_len.div_ceil(hop);
    let mut frames = Vec::new();
    frames
        .try_reserve_exact(count)
        .map_err(|_| invalid("cannot allocate the curve WSOLA frame plan"))?;
    let mut previous: Option<usize> = None;
    for index in 0..count {
        let output_offset = index * hop;
        let share = (output_offset as f64 / seg_out_len.max(1) as f64).clamp(0.0, 1.0);
        let place = profile.place_at_share(share, mean);
        let nominal = (place * last_source as f64).round().clamp(0.0, last_source as f64) as usize;
        let chosen = match previous {
            None => nominal,
            Some(prev_offset) => {
                let continuation = prev_offset + hop;
                let mut best = nominal;
                let mut best_score = f64::NEG_INFINITY;
                let low = nominal.saturating_sub(search);
                let high = nominal.saturating_add(search).min(last_source);
                for candidate in low..=high {
                    let score = match_score(seg_src, continuation, candidate, hop);
                    if score > best_score {
                        best_score = score;
                        best = candidate;
                    }
                }
                best
            }
        };
        frames.push(StretchFrame {
            source_offset: chosen,
            output_offset,
            length: frame,
        });
        previous = Some(chosen);
    }
    let plan = StretchPlan {
        frames,
        input_samples: seg_src.len(),
        output_samples: seg_out_len,
        ratio: seg_out_len as f64 / seg_src.len() as f64,
    };
    try_synthesize_stretch(seg_src, &plan)
}

/// The phase renderer keeps the special timeline cases explicit. Short play
/// uses the same padded spectral path as a full window.
enum PhaseSegment<'a> {
    Empty,
    Frozen,
    Short(&'a [f64], Direction, SpeedProfile),
    Forward(&'a [f64], SpeedProfile),
    Reverse(&'a [f64], SpeedProfile),
}

impl PhaseSegment<'_> {
    fn render(self, output_len: usize) -> Result<Vec<f64>, TimeRemapError> {
        match self {
            Self::Empty => Ok(Vec::new()),
            Self::Frozen => try_alloc_f64(output_len, 0.0, "the frozen audio segment"),
            Self::Short(samples, direction, profile) => {
                let mut ordered = Vec::new();
                ordered
                    .try_reserve_exact(samples.len())
                    .map_err(|_| invalid("cannot allocate the short phase segment buffer"))?;
                ordered.extend_from_slice(samples);
                if direction == Direction::Reverse {
                    ordered.reverse();
                }
                synthesize_phase_profile(&ordered, output_len, profile)
            }
            Self::Forward(samples, profile) => {
                synthesize_phase_profile(samples, output_len, profile)
            }
            Self::Reverse(samples, profile) => {
                let mut ordered = Vec::new();
                ordered
                    .try_reserve_exact(samples.len())
                    .map_err(|_| invalid("cannot allocate the reversed phase segment buffer"))?;
                ordered.extend(samples.iter().rev().copied());
                synthesize_phase_profile(&ordered, output_len, profile)
            }
        }
    }
}

impl<'a> PhaseSegment<'a> {
    fn play(
        samples: &'a [f64],
        output_len: usize,
        direction: Direction,
        profile: SpeedProfile,
    ) -> Self {
        if output_len == 0 || samples.is_empty() {
            Self::Empty
        } else if samples.len() < 16 || output_len < 16 {
            Self::Short(samples, direction, profile)
        } else if direction == Direction::Reverse {
            Self::Reverse(samples, profile)
        } else {
            Self::Forward(samples, profile)
        }
    }
}

/// Remap one mono audio channel along a complete `RampLayout` (including
/// forward/reverse segments, linear/Bezier speed ramps, and freeze-frame
/// holds) to an exact `output_frames` sample count.
pub fn stretch_audio_layout(
    input: &[f64],
    sample_rate: f64,
    layout: &RampLayout,
    output_frames: usize,
    mode: AudioStretchMode,
) -> Result<Vec<f64>, TimeRemapError> {
    if output_frames == 0 {
        return Ok(Vec::new());
    }
    if input.is_empty() {
        return Err(invalid("the audio source holds no samples"));
    }
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(invalid("the audio sample rate must be positive"));
    }
    let last = (input.len() - 1) as f64;
    if mode == AudioStretchMode::Resample {
        let mut out = Vec::new();
        out.try_reserve_exact(output_frames)
            .map_err(|_| invalid("cannot allocate the resampled audio track"))?;
        for idx in 0..output_frames {
            let moment = layout
                .source_at(idx as f64 / sample_rate)
                .ok_or_else(|| invalid("no audio source moment"))?;
            if moment.held {
                out.push(0.0);
            } else {
                let pos = (moment.source_time * sample_rate).clamp(0.0, last);
                out.push(sample_linear(input, pos));
            }
        }
        return Ok(out);
    }

    let mut out = try_alloc_f64(output_frames, 0.0, "the stretched audio track")?;
    let pieces = layout.layout_segments();
    let piece_count = pieces.len();
    for (piece_idx, (base, length, segment)) in pieces.into_iter().enumerate() {
        let out_start = (base * sample_rate).round().clamp(0.0, output_frames as f64) as usize;
        let out_end = if piece_idx + 1 == piece_count {
            output_frames
        } else {
            ((base + length) * sample_rate)
                .round()
                .clamp(out_start as f64, output_frames as f64) as usize
        };
        let seg_out_len = out_end.saturating_sub(out_start);
        if seg_out_len == 0 {
            continue;
        }
        match segment {
            RampSegment::Hold { .. } => {
                // Freeze-frame hold: clean silence across the held duration.
                if mode == AudioStretchMode::Phase {
                    let frozen = PhaseSegment::Frozen.render(seg_out_len)?;
                    out[out_start..out_end].copy_from_slice(&frozen);
                } else {
                    out[out_start..out_end].fill(0.0);
                }
            }
            RampSegment::Play {
                start,
                end,
                direction,
                profile,
            } => {
                let src_lo = (start * sample_rate).floor().clamp(0.0, last) as usize;
                let src_hi = ((end * sample_rate).ceil() as usize)
                    .clamp(src_lo + 1, input.len());
                let seg_src = &input[src_lo..src_hi];
                let mut rendered = match mode {
                    AudioStretchMode::Phase => {
                        let segment = PhaseSegment::play(seg_src, seg_out_len, direction, profile);
                        segment.render(seg_out_len)?
                    }
                    AudioStretchMode::Wsola => {
                        let mut seg_buf = Vec::new();
                        seg_buf
                            .try_reserve_exact(seg_src.len())
                            .map_err(|_| invalid("cannot allocate the WSOLA source slice"))?;
                        seg_buf.extend_from_slice(seg_src);
                        if direction == Direction::Reverse {
                            seg_buf.reverse();
                        }
                        synthesize_wsola_profile(&seg_buf, seg_out_len, profile)?
                    }
                    AudioStretchMode::Resample => unreachable!(),
                };
                // Smooth short de-click taper at segment transitions when
                // multiple curve pieces meet (e.g., Play -> Hold -> Reverse).
                if piece_count > 1 {
                    let fade = 64usize.min(rendered.len() / 4);
                    if fade > 0 {
                        if piece_idx > 0 {
                            for i in 0..fade {
                                rendered[i] *= i as f64 / fade as f64;
                            }
                        }
                        if piece_idx + 1 < piece_count {
                            let len = rendered.len();
                            for i in 0..fade {
                                rendered[len - 1 - i] *= i as f64 / fade as f64;
                            }
                        }
                    }
                }
                out[out_start..out_end].copy_from_slice(&rendered[..seg_out_len]);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod phase_profile_tests {
    use super::*;

    #[test]
    fn window_plan_orders_hop_bounds_at_minimum_fft_size() {
        for (source, output, speed) in [
            (16, 16, 0.25),
            (16, 16, 2.0),
            (3, 5, 0.01),
            (4096, 2048, 0.5),
        ] {
            let plan = WindowPlan::for_segment(source, output, speed);
            assert!(plan.length.is_power_of_two());
            assert!(plan.length >= 16);
            assert!((1..=plan.length / 4).contains(&plan.synthesis_hop));
        }
        assert_eq!(WindowPlan::for_segment(16, 16, 0.25).synthesis_hop, 1);
    }

    #[test]
    fn phase_profile_handles_empty_short_and_long_segments() {
        assert!(synthesize_phase_profile(&[1.0], 0, SpeedProfile::Constant(0.5))
            .unwrap()
            .is_empty());
        assert_eq!(
            synthesize_phase_profile(&[], 7, SpeedProfile::Constant(0.5)).unwrap(),
            vec![0.0; 7]
        );
        for (source_len, output_len, speed) in [
            (1, 3, 0.5),
            (7, 11, 2.0),
            (16, 16, 0.5),
            (16, 16, 2.0),
            (2048, 1024, 0.5),
        ] {
            let source: Vec<f64> = (0..source_len)
                .map(|i| ((i + 1) as f64 * 0.17).sin())
                .collect();
            let result =
                synthesize_phase_profile(&source, output_len, SpeedProfile::Constant(speed))
                    .unwrap();
            assert_eq!(result.len(), output_len);
            assert!(result.iter().all(|value| value.is_finite()));
            assert!(result.iter().any(|value| value.abs() > 1e-8));
        }
    }

    #[test]
    fn phase_segment_distinguishes_reverse_freeze_and_short_play() {
        let source: Vec<f64> = (0..64).map(|i| (i as f64 * 0.2).sin()).collect();
        let profile = SpeedProfile::Constant(1.0);
        assert!(PhaseSegment::play(&source, 0, Direction::Forward, profile)
            .render(0)
            .unwrap()
            .is_empty());
        assert_eq!(PhaseSegment::Frozen.render(12).unwrap(), vec![0.0; 12]);
        let reverse = PhaseSegment::play(&source, 64, Direction::Reverse, profile)
            .render(64)
            .unwrap();
        assert_eq!(reverse, source.iter().rev().copied().collect::<Vec<_>>());
        let short = PhaseSegment::play(
            &source[..8],
            12,
            Direction::Reverse,
            SpeedProfile::Constant(0.5),
        )
        .render(12)
        .unwrap();
        assert_eq!(short.len(), 12);
        assert!(short.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn phase_layout_renders_reverse_hold_and_short_forward_piece() {
        let source: Vec<f64> = (0..32).map(|i| ((i + 1) as f64 * 0.3).sin()).collect();
        let mut ramp = SpeedRamp::new();
        ramp.push(RampSegment::Play {
            start: 0.0,
            end: 16.0,
            direction: Direction::Reverse,
            profile: SpeedProfile::Constant(1.0),
        })
        .unwrap();
        ramp.push(RampSegment::Hold { at: 16.0, seconds: 8.0 })
            .unwrap();
        ramp.push(RampSegment::Play {
            start: 16.0,
            end: 24.0,
            direction: Direction::Forward,
            profile: SpeedProfile::Constant(0.5),
        })
        .unwrap();
        let rendered = stretch_audio_layout(
            &source,
            1.0,
            &ramp.layout(),
            28,
            AudioStretchMode::Phase,
        )
        .unwrap();
        assert_eq!(rendered.len(), 28);
        assert!(rendered.iter().all(|sample| sample.is_finite()));
        assert!(rendered[16..24].iter().all(|sample| *sample == 0.0));
    }
}
