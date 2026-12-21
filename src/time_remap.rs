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
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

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
    let mut samples = Vec::with_capacity(count as usize);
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

/// A picture whose samples are held at 16-bit precision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    width: u32,
    height: u32,
    pixels: Vec<Colour>,
}

impl Picture {
    /// A picture of the given size whose samples are all dark.
    pub fn new(width: u32, height: u32) -> Picture {
        Picture {
            width,
            height,
            pixels: vec![Colour::default(); width as usize * height as usize],
        }
    }

    /// A picture of the given size filled with one colour.
    pub fn solid(width: u32, height: u32, colour: Colour) -> Picture {
        Picture {
            width,
            height,
            pixels: vec![colour; width as usize * height as usize],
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
    Ok(Picture {
        width: first.width,
        height: first.height,
        pixels,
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

/// The starting refinement pass count when the caller does not specify one.
pub const DEFAULT_REFINEMENTS: u32 = 4;

/// Default worker count sized from host parallelism, with no artificial ceiling.
pub fn default_workers() -> usize {
    std::thread::available_parallelism().map_or(1, |count| count.get())
}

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
    /// There is no hard ceiling on this depth.
    pub refinements: u32,
    /// Number of worker threads for optical-flow estimation and frame synthesis.
    /// Zero auto-sizes from `std::thread::available_parallelism()`, with no fixed ceiling.
    pub workers: usize,
}

impl MotionSettings {
    /// Settings for a picture of the given size, with a window and a search
    /// range taken from the size of the picture itself and default refinement
    /// depth and host worker count.
    pub fn for_picture(width: u32, height: u32) -> MotionSettings {
        Self::for_picture_with_refinements(width, height, DEFAULT_REFINEMENTS)
    }

    /// Settings for a picture of the given size with caller-selected refinement
    /// iterations (uncapped) and host-sized worker threads.
    pub fn for_picture_with_refinements(
        width: u32,
        height: u32,
        refinements: u32,
    ) -> MotionSettings {
        let smaller = width.min(height);
        let window = (smaller / 16).max(2);
        let search = (smaller / 4).max(window);
        MotionSettings {
            search_radius: search,
            window_radius: window,
            refinements,
            workers: default_workers(),
        }
    }

    /// Set the worker thread count (any positive integer; zero is refused).
    pub fn with_workers(mut self, workers: usize) -> Result<Self, TimeRemapError> {
        if workers == 0 {
            return Err(invalid("worker count must be at least one"));
        }
        self.workers = workers;
        Ok(self)
    }

    /// Effective worker count, resolving zero to `default_workers()`.
    pub fn effective_workers(&self) -> usize {
        if self.workers == 0 {
            default_workers()
        } else {
            self.workers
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

/// The levels a picture is measured on: the picture itself and the smaller
/// pictures it is reduced to.
fn pyramid(luma: Vec<f64>, width: u32, height: u32) -> Vec<Level> {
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
        let reduced = reduce(levels.last().expect("the last level is there"));
        levels.push(reduced);
    }
    levels
}

/// The next smaller picture: the brightness is smoothed and every other
/// pixel is kept.
fn reduce(level: &Level) -> Level {
    let width = (level.width / 2).max(1);
    let height = (level.height / 2).max(1);
    let mut smoothed = vec![0.0; level.width as usize * level.height as usize];
    for y in 0..level.height as i64 {
        for x in 0..level.width as i64 {
            let left = level.at(x - 1, y);
            let middle = level.at(x, y);
            let right = level.at(x + 1, y);
            smoothed[y as usize * level.width as usize + x as usize] =
                0.25 * left + 0.5 * middle + 0.25 * right;
        }
    }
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
        measure_level(&first[level], &second[level], level, settings, &mut motion);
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

/// The motion measured at one level of the pyramid.
fn measure_level(
    first: &Level,
    second: &Level,
    level: usize,
    settings: MotionSettings,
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
    let workers = settings.effective_workers();
    if workers <= 1 || rows <= 1 {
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
    } else {
        let active = workers.min(rows);
        let chunk_rows = rows.div_ceil(active);
        let guess_field: &[(f64, f64)] = motion;
        std::thread::scope(|scope| {
            for (chunk_idx, (h_chunk, v_chunk)) in block_horizontal
                .chunks_mut(chunk_rows * columns)
                .zip(block_vertical.chunks_mut(chunk_rows * columns))
                .enumerate()
            {
                let row_start = chunk_idx * chunk_rows;
                let row_count = h_chunk.len() / columns;
                scope.spawn(move || {
                    for local_row in 0..row_count {
                        let row = row_start + local_row;
                        for column in 0..columns {
                            let centre_x = (window + column as i64 * step).min(width - window - 1);
                            let centre_y = (window + row as i64 * step).min(height - window - 1);
                            let index = centre_y as usize * width as usize + centre_x as usize;
                            let guess = guess_field[index];
                            let (dx, dy) =
                                match_block(first, second, centre_x, centre_y, guess, radius, window);
                            h_chunk[local_row * columns + column] = dx;
                            v_chunk[local_row * columns + column] = dy;
                        }
                    }
                });
            }
        });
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
    let refine_rows = (height - 2 * window).max(0) as usize;
    if workers <= 1 || refine_rows <= 1 {
        for y in window..height - window {
            for x in window..width - window {
                let index = y as usize * width as usize + x as usize;
                let mut displacement = motion[index];
                refine_pixel(
                    first,
                    second,
                    x,
                    y,
                    window,
                    settings.refinements,
                    &mut displacement,
                );
                motion[index] = displacement;
            }
        }
    } else {
        let w = width as usize;
        let start_y = window as usize;
        let end_y = (height - window) as usize;
        let active = workers.min(refine_rows);
        let chunk_rows = refine_rows.div_ceil(active);
        let refine_slice = &mut motion[start_y * w..end_y * w];
        std::thread::scope(|scope| {
            for (chunk_idx, row_slice) in refine_slice.chunks_mut(chunk_rows * w).enumerate() {
                let y_start = start_y + chunk_idx * chunk_rows;
                let local_rows = row_slice.len() / w;
                scope.spawn(move || {
                    for local_y in 0..local_rows {
                        let y = (y_start + local_y) as i64;
                        let row_base = local_y * w;
                        for x in window..width - window {
                            let index = row_base + x as usize;
                            let mut displacement = row_slice[index];
                            refine_pixel(
                                first,
                                second,
                                x,
                                y,
                                window,
                                settings.refinements,
                                &mut displacement,
                            );
                            row_slice[index] = displacement;
                        }
                    }
                });
            }
        });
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
    let mut candidates: Vec<(i64, i64)> = Vec::new();
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            candidates.push((dx, dy));
        }
    }
    candidates.sort_by(|left, right| {
        let left_distance = left.0 * left.0 + left.1 * left.1;
        let right_distance = right.0 * right.0 + right.1 * right.1;
        left_distance
            .cmp(&right_distance)
            .then_with(|| (left.0.abs() + left.1.abs()).cmp(&(right.0.abs() + right.1.abs())))
    });
    let mut best = (base_x as f64, base_y as f64);
    let mut best_cost = f64::INFINITY;
    for (dx, dy) in candidates {
        let cost = block_cost(
            first,
            second,
            centre_x,
            centre_y,
            base_x + dx,
            base_y + dy,
            window,
        );
        if cost < best_cost {
            best_cost = cost;
            best = ((base_x + dx) as f64, (base_y + dy) as f64);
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

/// The motion of one pixel, carried to a part of a pixel.
fn refine_pixel(
    first: &Level,
    second: &Level,
    x: i64,
    y: i64,
    window: i64,
    refinements: u32,
    displacement: &mut (f64, f64),
) {
    let mut gxx = 0.0;
    let mut gxy = 0.0;
    let mut gyy = 0.0;
    for j in -window..=window {
        for i in -window..=window {
            let px = x + i;
            let py = y + j;
            let ix = 0.5 * (first.at(px + 1, py) - first.at(px - 1, py));
            let iy = 0.5 * (first.at(px, py + 1) - first.at(px, py - 1));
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
            for i in -window..=window {
                let px = x + i;
                let py = y + j;
                let ix = 0.5 * (first.at(px + 1, py) - first.at(px - 1, py));
                let iy = 0.5 * (first.at(px, py + 1) - first.at(px, py - 1));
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
    if first.width != second.width || first.height != second.height {
        return Err(mismatch("the two pictures are not the same size"));
    }
    if first.width == 0 || first.height == 0 {
        return Err(invalid("a picture must hold at least one pixel"));
    }
    let workers = settings.effective_workers();
    let (forward, backward) = if workers >= 2 {
        let first_luma = first.brightness();
        let second_luma = second.brightness();
        let (first_levels, second_levels) = std::thread::scope(|scope| {
            let a = scope.spawn(|| pyramid(first_luma, first.width, first.height));
            let b = scope.spawn(|| pyramid(second_luma, second.width, second.height));
            (
                a.join().expect("first pyramid worker panicked"),
                b.join().expect("second pyramid worker panicked"),
            )
        });
        let fwd_workers = (workers / 2).max(1);
        let bwd_workers = (workers - fwd_workers).max(1);
        let fwd_settings = MotionSettings {
            workers: fwd_workers,
            ..settings
        };
        let bwd_settings = MotionSettings {
            workers: bwd_workers,
            ..settings
        };
        std::thread::scope(|scope| {
            let fwd = scope.spawn(|| {
                estimate_through_levels(&first_levels, &second_levels, fwd_settings)
            });
            let bwd = scope.spawn(|| {
                estimate_through_levels(&second_levels, &first_levels, bwd_settings)
            });
            (
                fwd.join().expect("forward optical-flow worker panicked"),
                bwd.join().expect("backward optical-flow worker panicked"),
            )
        })
    } else {
        let forward = estimate_motion(first, second, settings)?;
        let backward = estimate_motion(second, first, settings)?;
        (forward, backward)
    };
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

/// Synthesize one pixel of a motion-interpolated frame.
fn synthesize_pixel(
    first: &Picture,
    second: &Picture,
    share: f64,
    motion: &MotionPair,
    x: u32,
    y: u32,
) -> Colour {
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
    if total > 0.0 {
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
    }
}

/// The picture that lies between two pictures, built from the motion between
/// them, using host-sized worker parallelism.
pub fn synthesize(
    first: &Picture,
    second: &Picture,
    fraction: f64,
    motion: &MotionPair,
) -> Result<Picture, TimeRemapError> {
    synthesize_with_workers(first, second, fraction, motion, default_workers())
}

/// The picture that lies between two pictures, built from the motion between
/// them across `workers` scoped threads (bit-identical for any worker count).
pub fn synthesize_with_workers(
    first: &Picture,
    second: &Picture,
    fraction: f64,
    motion: &MotionPair,
    workers: usize,
) -> Result<Picture, TimeRemapError> {
    if first.width != second.width || first.height != second.height {
        return Err(mismatch("the two pictures are not the same size"));
    }
    if motion.forward.width != first.width || motion.forward.height != first.height {
        return Err(mismatch("the motion was measured on another picture"));
    }
    let workers = if workers == 0 {
        default_workers()
    } else {
        workers
    };
    let share = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let width = first.width as usize;
    let height = first.height as usize;
    if workers <= 1 || height <= 1 || width == 0 {
        let mut pixels = Vec::with_capacity(first.pixels.len());
        for y in 0..first.height {
            for x in 0..first.width {
                pixels.push(synthesize_pixel(first, second, share, motion, x, y));
            }
        }
        return Ok(Picture {
            width: first.width,
            height: first.height,
            pixels,
        });
    }
    let mut pixels = vec![Colour::default(); first.pixels.len()];
    let active = workers.min(height);
    let chunk_rows = height.div_ceil(active);
    std::thread::scope(|scope| {
        for (chunk_idx, row_slice) in pixels.chunks_mut(chunk_rows * width).enumerate() {
            let y_start = chunk_idx * chunk_rows;
            let local_rows = row_slice.len() / width;
            scope.spawn(move || {
                for local_y in 0..local_rows {
                    let y = (y_start + local_y) as u32;
                    let base = local_y * width;
                    for x in 0..first.width {
                        row_slice[base + x as usize] =
                            synthesize_pixel(first, second, share, motion, x, y);
                    }
                }
            });
        }
    });
    Ok(Picture {
        width: first.width,
        height: first.height,
        pixels,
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

/// Render with caller-selected motion search, refinement, and worker settings.
///
/// Unique neighbouring frame pairs have their bidirectional optical flow
/// estimated in parallel across `settings.effective_workers()` scoped worker
/// threads, and every output frame is synthesized in parallel across the same
/// worker budget. Results are bit-identical for any worker count.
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
    let workers = settings.effective_workers();
    let samples = sample_frames(layout, pictures.len() as u64, source_rate, output_rate)?;
    let mut measured: HashMap<(u64, u64), MotionPair> = HashMap::new();

    if method == Interpolation::Motion {
        let mut unique_pairs = BTreeSet::new();
        for sample in &samples {
            if sample.source_frame != sample.next_source_frame && sample.fraction != 0.0 {
                unique_pairs.insert((sample.source_frame, sample.next_source_frame));
            }
        }
        let pairs: Vec<(u64, u64)> = unique_pairs.into_iter().collect();
        if workers <= 1 || pairs.len() <= 1 {
            for pair in pairs {
                let first = &pictures[pair.0 as usize];
                let second = &pictures[pair.1 as usize];
                let motion = estimate_motion_pair(first, second, settings)?;
                measured.insert(pair, motion);
            }
        } else {
            let active = workers.min(pairs.len());
            let sub_workers = (workers / active).max(1);
            let pair_settings = MotionSettings {
                workers: sub_workers,
                ..settings
            };
            let next_pair = AtomicUsize::new(0);
            let pairs_ref = &pairs;
            let batch_results: Vec<Vec<(usize, Result<MotionPair, TimeRemapError>)>> =
                std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..active)
                        .map(|_| {
                            let next = &next_pair;
                            scope.spawn(move || {
                                let mut local = Vec::new();
                                loop {
                                    let idx = next.fetch_add(1, AtomicOrdering::Relaxed);
                                    if idx >= pairs_ref.len() {
                                        break;
                                    }
                                    let (a, b) = pairs_ref[idx];
                                    let result = estimate_motion_pair(
                                        &pictures[a as usize],
                                        &pictures[b as usize],
                                        pair_settings,
                                    );
                                    local.push((idx, result));
                                }
                                local
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("optical-flow worker panicked"))
                        .collect()
                });
            let mut ordered: Vec<Option<Result<MotionPair, TimeRemapError>>> =
                (0..pairs.len()).map(|_| None).collect();
            for chunk in batch_results {
                for (idx, result) in chunk {
                    ordered[idx] = Some(result);
                }
            }
            for (idx, item) in ordered.into_iter().enumerate() {
                let motion = item.expect("every pair was estimated")?;
                measured.insert(pairs[idx], motion);
            }
        }
    }

    if workers <= 1 || samples.len() <= 1 {
        let mut rendered = Vec::with_capacity(samples.len());
        for sample in samples {
            let first = &pictures[sample.source_frame as usize];
            let second = &pictures[sample.next_source_frame as usize];
            if sample.source_frame == sample.next_source_frame || sample.fraction == 0.0 {
                rendered.push(first.clone());
                continue;
            }
            match method {
                Interpolation::Blend => rendered.push(blend(first, second, sample.fraction)?),
                Interpolation::Motion => {
                    let pair = (sample.source_frame, sample.next_source_frame);
                    let motion = measured.get(&pair).expect("the motion was measured");
                    rendered.push(synthesize_with_workers(
                        first,
                        second,
                        sample.fraction,
                        motion,
                        workers,
                    )?);
                }
            }
        }
        return Ok(rendered);
    }

    let active = workers.min(samples.len());
    let sub_workers = (workers / active).max(1);
    let next_sample = AtomicUsize::new(0);
    let samples_ref = &samples;
    let measured_ref = &measured;
    let batch_frames: Vec<Vec<(usize, Result<Picture, TimeRemapError>)>> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..active)
                .map(|_| {
                    let next = &next_sample;
                    scope.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let idx = next.fetch_add(1, AtomicOrdering::Relaxed);
                            if idx >= samples_ref.len() {
                                break;
                            }
                            let sample = samples_ref[idx];
                            let first = &pictures[sample.source_frame as usize];
                            let second = &pictures[sample.next_source_frame as usize];
                            let result = if sample.source_frame == sample.next_source_frame
                                || sample.fraction == 0.0
                            {
                                Ok(first.clone())
                            } else {
                                match method {
                                    Interpolation::Blend => blend(first, second, sample.fraction),
                                    Interpolation::Motion => {
                                        let pair = (sample.source_frame, sample.next_source_frame);
                                        let motion = measured_ref
                                            .get(&pair)
                                            .expect("the motion was measured");
                                        synthesize_with_workers(
                                            first,
                                            second,
                                            sample.fraction,
                                            motion,
                                            sub_workers,
                                        )
                                    }
                                }
                            };
                            local.push((idx, result));
                        }
                        local
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("frame-synthesis worker panicked"))
                .collect()
        });
    let mut slots: Vec<Option<Result<Picture, TimeRemapError>>> =
        (0..samples.len()).map(|_| None).collect();
    for chunk in batch_frames {
        for (idx, result) in chunk {
            slots[idx] = Some(result);
        }
    }
    let mut rendered = Vec::with_capacity(samples.len());
    for item in slots {
        rendered.push(item.expect("every output frame was rendered")?);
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
    let output_samples = (input.len() as f64 * ratio).round() as usize;
    let hop = frame / 2;
    let count = if output_samples == 0 {
        0
    } else {
        (output_samples + hop - 1) / hop
    };
    let last_source = input.len() - frame;
    let mut frames = Vec::with_capacity(count);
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
    let mut output = vec![0.0; plan.output_samples];
    let mut weight = vec![0.0; plan.output_samples];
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
    output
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

/// Stretch multiple independent audio channels with WSOLA overlap-add across
/// `workers` scoped threads (bit-identical to single-thread output).
pub fn stretch_channels_wsola(
    channels: &[Vec<f64>],
    ratio: f64,
    frame: usize,
    search: usize,
    workers: usize,
) -> Result<Vec<Vec<f64>>, TimeRemapError> {
    let workers = if workers == 0 {
        default_workers()
    } else {
        workers
    };
    if workers <= 1 || channels.len() <= 1 {
        return channels
            .iter()
            .map(|ch| {
                let plan = plan_stretch(ch, ratio, frame, search)?;
                Ok(synthesize_stretch(ch, &plan))
            })
            .collect();
    }
    let results: Vec<Result<Vec<f64>, TimeRemapError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = channels
            .iter()
            .map(|ch| {
                scope.spawn(move || {
                    let plan = plan_stretch(ch, ratio, frame, search)?;
                    Ok(synthesize_stretch(ch, &plan))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("audio stretch worker panicked"))
            .collect()
    });
    results.into_iter().collect()
}

/// Stretch multiple independent audio channels with phase-vocoder synthesis
/// across `workers` scoped threads (bit-identical to single-thread output).
pub fn stretch_channels_phase(
    channels: &[Vec<f64>],
    ratio: f64,
    frame: usize,
    workers: usize,
) -> Result<Vec<Vec<f64>>, TimeRemapError> {
    let workers = if workers == 0 {
        default_workers()
    } else {
        workers
    };
    if workers <= 1 || channels.len() <= 1 {
        return channels
            .iter()
            .map(|ch| {
                let plan = plan_phase_stretch(ch, ratio, frame)?;
                Ok(synthesize_phase_stretch(ch, &plan))
            })
            .collect();
    }
    let results: Vec<Result<Vec<f64>, TimeRemapError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = channels
            .iter()
            .map(|ch| {
                scope.spawn(move || {
                    let plan = plan_phase_stretch(ch, ratio, frame)?;
                    Ok(synthesize_phase_stretch(ch, &plan))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("audio phase-stretch worker panicked"))
            .collect()
    });
    results.into_iter().collect()
}
