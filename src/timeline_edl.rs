//! A non-linear timeline, the edits that shape it and the two ways it travels.
//!
//! The module holds the parts of a cut and nothing else:
//!
//! * [`Rational`] — the exact fraction every position is measured in.
//! * [`Timebase`] and [`Timecode`] — the frame grid and the clock on it.
//! * [`Timeline`], [`Track`] and [`Clip`] — the edit itself.
//! * [`Marker`] and [`Curve`] — the notes and the animation over it.
//! * [`Edl`] — the published edit decision list, written and read.
//! * the XML interchange — the same timeline in a readable document.
//!
//! Every position is an exact number of seconds. A track carries the
//! [`Timebase`] it is measured on, so a cut can be placed on the frame grid
//! of its own track while the picture and the sound of the same edit can sit
//! on different points, which is what a J-cut and an L-cut are.
//!
//! The edit list carries positions on the frame grid, because that is the
//! resolution of the format. The XML interchange carries them exactly, as
//! fractions, so nothing is rounded away on the way through.
//!
//! The module reads no clock, no environment and no file, and writes nothing
//! but the timeline itself. The documents it produces carry no record of who
//! made them, where they were made or when.

use std::cmp::Ordering;
use std::fmt;

/// Why a timeline operation was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimelineError {
    /// The document is not a document this module can read.
    Malformed(String),
    /// The operation does not fit the timeline it was given.
    Invalid(String),
}

impl fmt::Display for TimelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TimelineError::Malformed(text) => write!(f, "the document is malformed: {text}"),
            TimelineError::Invalid(text) => write!(f, "the operation is not allowed: {text}"),
        }
    }
}

impl std::error::Error for TimelineError {}

fn malformed(text: impl Into<String>) -> TimelineError {
    TimelineError::Malformed(text.into())
}

fn invalid(text: impl Into<String>) -> TimelineError {
    TimelineError::Invalid(text.into())
}

/// An exact fraction with a positive denominator, always kept in lowest terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rational {
    num: i64,
    den: i64,
}

impl Rational {
    /// Builds a fraction and reduces it to lowest terms.
    ///
    /// # Panics
    ///
    /// Panics when the denominator is zero.
    pub fn new(num: i64, den: i64) -> Rational {
        assert!(den != 0, "a rational number needs a non-zero denominator");
        Rational::checked_new(num, den).expect("the fraction does not fit in sixty-four bits")
    }

    /// Builds a fraction, or reports that the denominator is zero.
    pub fn checked_new(num: i64, den: i64) -> Option<Rational> {
        Rational::wide(i128::from(num), i128::from(den))
    }

    fn wide(num: i128, den: i128) -> Option<Rational> {
        if den == 0 {
            return None;
        }
        let (num, den) = if den < 0 { (-num, -den) } else { (num, den) };
        let common = greatest_common_divisor(num.unsigned_abs(), den.unsigned_abs()) as i128;
        let num = num / common;
        let den = den / common;
        if num > i128::from(i64::MAX) || num < i128::from(i64::MIN) || den > i128::from(i64::MAX) {
            return None;
        }
        Some(Rational {
            num: num as i64,
            den: den as i64,
        })
    }

    /// The fraction of a whole number.
    pub fn from_int(value: i64) -> Rational {
        Rational {
            num: value,
            den: 1,
        }
    }

    /// The numerator.
    pub fn num(&self) -> i64 {
        self.num
    }

    /// The denominator.
    pub fn den(&self) -> i64 {
        self.den
    }

    /// Whether the fraction is zero.
    pub fn is_zero(&self) -> bool {
        self.num == 0
    }

    /// Whether the fraction is below zero.
    pub fn is_negative(&self) -> bool {
        self.num < 0
    }

    /// Whether the fraction is above zero.
    pub fn is_positive(&self) -> bool {
        self.num > 0
    }

    /// The fraction as a floating point number, for display and for curves.
    pub fn to_f64(&self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// The magnitude of the fraction.
    pub fn abs(&self) -> Rational {
        Rational::wide(i128::from(self.num).abs(), i128::from(self.den))
            .expect("the magnitude fits in sixty-four bits")
    }

    /// The sum of two fractions.
    pub fn checked_add(&self, other: &Rational) -> Option<Rational> {
        let left = i128::from(self.num).checked_mul(i128::from(other.den))?;
        let right = i128::from(other.num).checked_mul(i128::from(self.den))?;
        let num = left.checked_add(right)?;
        let den = i128::from(self.den).checked_mul(i128::from(other.den))?;
        Rational::wide(num, den)
    }

    /// The difference of two fractions.
    pub fn checked_sub(&self, other: &Rational) -> Option<Rational> {
        let left = i128::from(self.num).checked_mul(i128::from(other.den))?;
        let right = i128::from(other.num).checked_mul(i128::from(self.den))?;
        let num = left.checked_sub(right)?;
        let den = i128::from(self.den).checked_mul(i128::from(other.den))?;
        Rational::wide(num, den)
    }

    /// The product of two fractions.
    pub fn checked_mul(&self, other: &Rational) -> Option<Rational> {
        let num = i128::from(self.num).checked_mul(i128::from(other.num))?;
        let den = i128::from(self.den).checked_mul(i128::from(other.den))?;
        Rational::wide(num, den)
    }

    /// The quotient of two fractions.
    pub fn checked_div(&self, other: &Rational) -> Option<Rational> {
        if other.num == 0 {
            return None;
        }
        let num = i128::from(self.num).checked_mul(i128::from(other.den))?;
        let den = i128::from(self.den).checked_mul(i128::from(other.num))?;
        Rational::wide(num, den)
    }

    /// The largest whole number that is not greater than the fraction.
    pub fn floor(&self) -> i64 {
        self.num.div_euclid(self.den)
    }

    /// The smallest whole number that is not less than the fraction.
    pub fn ceil(&self) -> i64 {
        -((-self.num).div_euclid(self.den))
    }

    /// The nearest whole number, halfway cases away from zero.
    pub fn round(&self) -> i64 {
        let num = i128::from(self.num);
        let den = i128::from(self.den);
        let magnitude = (num.abs() * 2 + den) / (den * 2);
        let rounded = if num < 0 { -magnitude } else { magnitude };
        rounded as i64
    }

    /// The fraction written as `num/den`, whatever it reduces to.
    pub fn fraction_text(&self) -> String {
        format!("{}/{}", self.num, self.den)
    }
}

impl Default for Rational {
    fn default() -> Rational {
        Rational::from_int(0)
    }
}

impl std::ops::Add for Rational {
    type Output = Rational;

    fn add(self, other: Rational) -> Rational {
        self.checked_add(&other)
            .expect("the sum of two fractions fits in sixty-four bits")
    }
}

impl std::ops::Sub for Rational {
    type Output = Rational;

    fn sub(self, other: Rational) -> Rational {
        self.checked_sub(&other)
            .expect("the difference of two fractions fits in sixty-four bits")
    }
}

impl std::ops::Mul for Rational {
    type Output = Rational;

    fn mul(self, other: Rational) -> Rational {
        self.checked_mul(&other)
            .expect("the product of two fractions fits in sixty-four bits")
    }
}

impl std::ops::Div for Rational {
    type Output = Rational;

    fn div(self, other: Rational) -> Rational {
        self.checked_div(&other)
            .expect("the quotient of two fractions fits in sixty-four bits")
    }
}

impl std::ops::Neg for Rational {
    type Output = Rational;

    fn neg(self) -> Rational {
        Rational {
            num: -self.num,
            den: self.den,
        }
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Rational) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Rational) -> Ordering {
        let left = i128::from(self.num) * i128::from(other.den);
        let right = i128::from(other.num) * i128::from(self.den);
        left.cmp(&right)
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

fn greatest_common_divisor(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let hold = left % right;
        left = right;
        right = hold;
    }
    if left == 0 {
        1
    } else {
        left
    }
}

/// The frame grid a track is measured on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timebase {
    fps: Rational,
}

impl Timebase {
    /// Builds a timebase from an exact frame rate.
    ///
    /// # Panics
    ///
    /// Panics when the rate is not positive.
    pub fn new(fps: Rational) -> Timebase {
        assert!(
            !fps.is_negative() && !fps.is_zero(),
            "a timebase needs a positive frame rate"
        );
        Timebase { fps }
    }

    /// The exact frame rate of the grid.
    pub fn fps(&self) -> Rational {
        self.fps
    }

    /// The counting rate of the clock on the grid: 12, 24, 25, 30, 48, 50 or
    /// 60. A rate that is not one of these has no clock.
    pub fn nominal_rate(&self) -> Option<u32> {
        const RATES: [u32; 7] = [12, 24, 25, 30, 48, 50, 60];
        let mut best: Option<(u32, Rational)> = None;
        for rate in RATES {
            let distance = (self.fps - Rational::from_int(i64::from(rate))).abs();
            match best {
                Some((_, held)) if held <= distance => {}
                _ => best = Some((rate, distance)),
            }
        }
        let (rate, distance) = best?;
        if distance > Rational::new(1, 10) {
            None
        } else {
            Some(rate)
        }
    }

    /// Whether the clock on this grid skips numbers to keep the hour honest.
    pub fn drop_frame(&self) -> bool {
        match self.nominal_rate() {
            Some(nominal @ (30 | 60)) => self.fps != Rational::from_int(i64::from(nominal)),
            _ => false,
        }
    }

    /// The counting rate of the grid when the nominal clock does not reach
    /// it: the exact rate, when the rate counts whole pictures per second.
    /// A rate like ten pictures per second carries a plain clock even though
    /// it is not one of the broadcast rates.
    fn exact_count(&self) -> Option<u32> {
        if self.fps.den() == 1 {
            u32::try_from(self.fps.num()).ok().filter(|rate| *rate > 0)
        } else {
            None
        }
    }

    /// The length of one frame.
    pub fn frame_duration(&self) -> Rational {
        Rational::new(self.fps.den(), self.fps.num())
    }

    /// The index of the frame that holds the given time.
    pub fn media_index(&self, seconds: Rational) -> i64 {
        let scaled = seconds
            .checked_mul(&self.fps)
            .expect("the time does not fit in sixty-four bits");
        scaled.round()
    }

    /// The time the given frame index holds.
    pub fn seconds_of_index(&self, index: i64) -> Rational {
        Rational::from_int(index)
            .checked_div(&self.fps)
            .expect("the frame rate is not zero")
    }

    /// Whether the time lies exactly on the frame grid.
    pub fn is_on_grid(&self, seconds: Rational) -> bool {
        match seconds.checked_mul(&self.fps) {
            Some(scaled) => scaled.den() == 1,
            None => false,
        }
    }

    /// The nearest time that lies on the frame grid.
    pub fn snap_to_grid(&self, seconds: Rational) -> Rational {
        self.seconds_of_index(self.media_index(seconds))
    }

    /// The clock reading of the given frame index.
    pub fn timecode(&self, index: i64) -> Result<Timecode, TimelineError> {
        self.timecode_with(index, self.drop_frame())
    }

    /// The frame index the given clock reading holds.
    pub fn index_of(&self, reading: Timecode) -> Result<i64, TimelineError> {
        self.index_with(reading, self.drop_frame())
    }

    /// The clock reading of the given frame index, on a clock that skips
    /// numbers or one that does not.
    pub fn timecode_with(&self, index: i64, drop_frame: bool) -> Result<Timecode, TimelineError> {
        let nominal = self.nominal_rate().or_else(|| self.exact_count()).ok_or_else(|| {
            invalid(format!(
                "the frame rate {} carries no clock",
                self.fps
            ))
        })?;
        if drop_frame {
            Ok(drop_frame_timecode(index, nominal))
        } else {
            Ok(plain_timecode(index, nominal))
        }
    }

    /// The frame index the given clock reading holds, on a clock that skips
    /// numbers or one that does not.
    pub fn index_with(
        &self,
        reading: Timecode,
        drop_frame: bool,
    ) -> Result<i64, TimelineError> {
        let nominal = self.nominal_rate().or_else(|| self.exact_count()).ok_or_else(|| {
            invalid(format!(
                "the frame rate {} carries no clock",
                self.fps
            ))
        })?;
        if drop_frame {
            drop_frame_index(reading, nominal)
        } else {
            Ok(plain_index(reading, nominal))
        }
    }
}

/// A clock reading: hours, minutes, seconds and frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Timecode {
    /// The hour of the reading.
    pub hours: u32,
    /// The minute of the reading.
    pub minutes: u32,
    /// The second of the reading.
    pub seconds: u32,
    /// The frame of the reading.
    pub frames: u32,
}

impl Timecode {
    /// The reading of the first frame of an hour.
    pub fn hour() -> Timecode {
        Timecode {
            hours: 1,
            minutes: 0,
            seconds: 0,
            frames: 0,
        }
    }

    /// Reads a clock reading written as `HH:MM:SS:FF` or `HH:MM:SS;FF`.
    pub fn parse(text: &str) -> Result<Timecode, TimelineError> {
        let text = text.trim();
        let fields: Vec<&str> = text.split(':').collect();
        let (hours, minutes, seconds, frames) = match fields.len() {
            4 => (fields[0], fields[1], fields[2], fields[3]),
            3 => match fields[2].split_once(';') {
                Some((seconds, frames)) => (fields[0], fields[1], seconds, frames),
                None => {
                    return Err(malformed(format!(
                        "the clock reading {text:?} does not hold four parts"
                    )))
                }
            },
            _ => {
                return Err(malformed(format!(
                    "the clock reading {text:?} does not hold four parts"
                )))
            }
        };
        let hours: u32 = hours
            .trim()
            .parse()
            .map_err(|_| malformed(format!("the clock reading {text:?} has no hour")))?;
        let minutes: u32 = minutes
            .trim()
            .parse()
            .map_err(|_| malformed(format!("the clock reading {text:?} has no minute")))?;
        let seconds: u32 = seconds
            .trim()
            .parse()
            .map_err(|_| malformed(format!("the clock reading {text:?} has no second")))?;
        let frames: u32 = frames
            .trim()
            .parse()
            .map_err(|_| malformed(format!("the clock reading {text:?} has no frame")))?;
        if minutes > 59 || seconds > 59 {
            return Err(malformed(format!(
                "the clock reading {text:?} counts past the minute"
            )));
        }
        Ok(Timecode {
            hours,
            minutes,
            seconds,
            frames,
        })
    }

    /// The text of the reading. A clock that skips numbers separates the
    /// frames with a semicolon.
    pub fn to_text(&self, drop_frame: bool) -> String {
        format!(
            "{:02}:{:02}:{:02}{}{:02}",
            self.hours,
            self.minutes,
            self.seconds,
            if drop_frame { ';' } else { ':' },
            self.frames
        )
    }
}

/// Lays a frame count out on the clock without skipping any number.
fn plain_timecode(index: i64, nominal: u32) -> Timecode {
    let nominal = i64::from(nominal);
    let frames = index % nominal;
    let seconds = index / nominal;
    Timecode {
        hours: (seconds / 3600) as u32,
        minutes: ((seconds / 60) % 60) as u32,
        seconds: (seconds % 60) as u32,
        frames: frames as u32,
    }
}

/// Reads a frame count back from a clock that skipped no number.
fn plain_index(reading: Timecode, nominal: u32) -> i64 {
    let nominal = i64::from(nominal);
    i64::from(reading.hours) * 3600 * nominal
        + i64::from(reading.minutes) * 60 * nominal
        + i64::from(reading.seconds) * nominal
        + i64::from(reading.frames)
}

/// The number of frames a clock that skips numbers drops in a minute.
fn drop_count(nominal: u32) -> u32 {
    match nominal {
        30 => 2,
        60 => 4,
        _ => 0,
    }
}

/// Lays a frame count out on a clock that skips numbers, so that the hour on
/// the clock matches the hour on the wall.
fn drop_frame_timecode(index: i64, nominal: u32) -> Timecode {
    let dropped = drop_count(nominal);
    if dropped == 0 {
        return plain_timecode(index, nominal);
    }
    let frames_per_ten_minutes = i64::from(nominal) * 600 - i64::from(dropped) * 9;
    let frames_per_minute = i64::from(nominal) * 60 - i64::from(dropped);
    let mut count = index;
    let tens = count / frames_per_ten_minutes;
    let within = count % frames_per_ten_minutes;
    count += i64::from(dropped) * 9 * tens;
    if within > i64::from(dropped) {
        count += i64::from(dropped) * ((within - i64::from(dropped)) / frames_per_minute);
    }
    plain_timecode(count, nominal)
}

/// Reads a frame count back from a clock that skips numbers.
fn drop_frame_index(reading: Timecode, nominal: u32) -> Result<i64, TimelineError> {
    let dropped = drop_count(nominal);
    let minutes = i64::from(reading.hours) * 60 + i64::from(reading.minutes);
    if dropped > 0
        && reading.seconds == 0
        && reading.frames < dropped
        && minutes % 10 != 0
    {
        return Err(invalid(format!(
            "the clock reading {} names a frame the skipping clock never reaches",
            reading.to_text(true)
        )));
    }
    let count = plain_index(reading, nominal);
    let skipped = i64::from(dropped) * (minutes - minutes / 10);
    Ok(count - skipped)
}

/// The channel an audio track carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AudioChannel {
    /// One sound channel of a group.
    Mono {
        /// The 1-based channel group (groups 1 and 2 use traditional A/B; 3+ use G<n>).
        group: u32,
        /// The 1-based place of the channel inside the group (1..=4 per group).
        index: u8,
    },
    /// A pair of sound channels.
    Stereo {
        /// The 1-based channel group (groups 1 and 2 use traditional AA/BB; 3+ use G<n>).
        group: u32,
        /// The 1-based place of the pair inside the group (1..=4 per group).
        index: u8,
    },
}

impl AudioChannel {
    /// The name the channel carries in an edit list.
    pub fn designation(&self) -> String {
        match *self {
            AudioChannel::Mono { group, index } => {
                let g = group.max(1);
                let idx = index.max(1);
                if g <= 2 && idx <= 4 {
                    let letter = if g == 1 { 'A' } else { 'B' };
                    if idx == 1 {
                        letter.to_string()
                    } else {
                        format!("{letter}{idx}")
                    }
                } else {
                    format!("G{g}C{idx}")
                }
            }
            AudioChannel::Stereo { group, index } => {
                let g = group.max(1);
                let idx = index.max(1);
                if g <= 2 && idx <= 4 {
                    let letter = if g == 1 { 'A' } else { 'B' };
                    if idx == 1 {
                        format!("{letter}{letter}")
                    } else {
                        format!("{letter}{letter}{idx}")
                    }
                } else {
                    format!("G{g}S{idx}")
                }
            }
        }
    }

    /// The channel a name in an edit list stands for.
    pub fn from_designation(text: &str) -> Option<AudioChannel> {
        let text = text.to_ascii_uppercase();
        if let Some(rest) = text.strip_prefix('G') {
            if let Some((g_str, i_str)) = rest.split_once('C') {
                let group: u32 = g_str.parse().ok()?;
                let index: u8 = i_str.parse().ok()?;
                if group == 0 || index == 0 {
                    return None;
                }
                return Some(AudioChannel::Mono { group, index });
            }
            if let Some((g_str, i_str)) = rest.split_once('S') {
                let group: u32 = g_str.parse().ok()?;
                let index: u8 = i_str.parse().ok()?;
                if group == 0 || index == 0 {
                    return None;
                }
                return Some(AudioChannel::Stereo { group, index });
            }
            return None;
        }
        let mut characters = text.chars();
        let group_char = characters.next()?;
        let group = match group_char {
            'A' => 1u32,
            'B' => 2u32,
            _ => return None,
        };
        let rest: String = characters.collect();
        if rest.is_empty() {
            return Some(AudioChannel::Mono { group, index: 1 });
        }
        if rest.starts_with(group_char) {
            let index = &rest[1..];
            if index.is_empty() {
                return Some(AudioChannel::Stereo { group, index: 1 });
            }
            let index: u8 = index.parse().ok()?;
            if index == 0 || index > 4 {
                return None;
            }
            return Some(AudioChannel::Stereo { group, index });
        }
        let index: u8 = rest.parse().ok()?;
        if index == 0 || index > 4 {
            return None;
        }
        Some(AudioChannel::Mono { group, index })
    }
}

/// What a track carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TrackKind {
    /// A picture track.
    Video,
    /// A sound track.
    Audio(AudioChannel),
    /// A text track.
    Subtitle,
}

impl TrackKind {
    /// The name the kind carries in an edit list.
    pub fn designation(&self) -> Option<String> {
        match *self {
            TrackKind::Video => Some("V".to_owned()),
            TrackKind::Audio(channel) => Some(channel.designation()),
            TrackKind::Subtitle => None,
        }
    }

    /// The name the kind carries in the interchange document.
    pub fn kind_text(&self) -> &'static str {
        match *self {
            TrackKind::Video => "video",
            TrackKind::Audio(_) => "audio",
            TrackKind::Subtitle => "subtitle",
        }
    }

    /// The channel a sound track carries, if it is one.
    pub fn channel_text(&self) -> Option<String> {
        match *self {
            TrackKind::Audio(channel) => Some(channel.designation()),
            _ => None,
        }
    }

    /// The kind a name in an edit list stands for.
    pub fn from_designation(text: &str) -> Result<TrackKind, TimelineError> {
        if text == "V" {
            return Ok(TrackKind::Video);
        }
        let channel = AudioChannel::from_designation(text).ok_or_else(|| {
            malformed(format!("the track name {text:?} names no known track"))
        })?;
        Ok(TrackKind::Audio(channel))
    }
}

/// A piece of material on a track.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clip {
    /// The label the clip carries.
    pub name: String,
    /// The name of the source the clip draws from.
    pub reel: String,
    /// The time the clip starts at inside its source.
    pub source_in: Rational,
    /// The time the clip ends at inside its source.
    pub source_out: Rational,
    /// The time the clip starts at on the timeline.
    pub timeline_in: Rational,
    /// The sequence the clip holds, when the clip stands for another
    /// sequence rather than for a piece of a reel of media.
    pub sequence: Option<String>,
    /// The transition the clip opens with.
    pub transition: String,
}

impl Clip {
    /// A clip of the given length at the given place.
    pub fn new(
        name: &str,
        reel: &str,
        source_in: Rational,
        source_out: Rational,
        timeline_in: Rational,
    ) -> Clip {
        Clip {
            name: plain_label(name),
            reel: reel_label(reel),
            source_in,
            source_out,
            timeline_in,
            sequence: None,
            transition: "C".to_owned(),
        }
    }

    /// A clip that holds another sequence rather than a piece of a reel.
    ///
    /// The window the clip carries is measured on the sequence it holds: the
    /// part of that sequence the clip shows runs from `source_in` to
    /// `source_out`, and the clip itself starts at `timeline_in`.
    pub fn nested(
        name: &str,
        sequence: &str,
        source_in: Rational,
        source_out: Rational,
        timeline_in: Rational,
    ) -> Clip {
        Clip {
            name: plain_label(name),
            reel: String::new(),
            source_in,
            source_out,
            timeline_in,
            sequence: Some(plain_label(sequence)),
            transition: "C".to_owned(),
        }
    }

    /// Whether the clip holds another sequence.
    pub fn is_nested(&self) -> bool {
        self.sequence.is_some()
    }

    /// The clip with the given transition.
    pub fn with_transition(mut self, transition: &str) -> Clip {
        self.transition = transition.to_owned();
        self
    }

    /// The length of the clip.
    pub fn duration(&self) -> Rational {
        self.source_out
            .checked_sub(&self.source_in)
            .expect("the length of a clip fits in sixty-four bits")
    }

    /// The time the clip ends at on the timeline.
    pub fn timeline_out(&self) -> Rational {
        self.timeline_in
            .checked_add(&self.duration())
            .expect("the end of a clip fits in sixty-four bits")
    }
}

/// A track of the timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Track {
    /// What the track carries.
    pub kind: TrackKind,
    /// The label the track carries.
    pub name: String,
    /// The frame grid the positions on the track are measured on.
    pub timebase: Timebase,
    /// The material on the track, ordered by the time it starts at.
    pub clips: Vec<Clip>,
}

impl Track {
    /// The length of one frame of the track.
    pub fn frame_duration(&self) -> Rational {
        self.timebase.frame_duration()
    }
}

/// The colour a marker carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MarkerColor {
    /// Blue.
    Blue,
    /// Cyan.
    Cyan,
    /// Green.
    Green,
    /// Yellow.
    Yellow,
    /// Magenta.
    Magenta,
    /// Red.
    Red,
    /// White.
    White,
}

impl MarkerColor {
    /// The name the colour carries in the interchange document.
    pub fn text(&self) -> &'static str {
        match *self {
            MarkerColor::Blue => "blue",
            MarkerColor::Cyan => "cyan",
            MarkerColor::Green => "green",
            MarkerColor::Yellow => "yellow",
            MarkerColor::Magenta => "magenta",
            MarkerColor::Red => "red",
            MarkerColor::White => "white",
        }
    }

    /// The colour a name in the interchange document stands for.
    pub fn from_text(text: &str) -> Option<MarkerColor> {
        match text {
            "blue" => Some(MarkerColor::Blue),
            "cyan" => Some(MarkerColor::Cyan),
            "green" => Some(MarkerColor::Green),
            "yellow" => Some(MarkerColor::Yellow),
            "magenta" => Some(MarkerColor::Magenta),
            "red" => Some(MarkerColor::Red),
            "white" => Some(MarkerColor::White),
            _ => None,
        }
    }
}

/// A note on the timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct Marker {
    /// The label the marker carries.
    pub name: String,
    /// The time the marker sits at.
    pub position: Rational,
    /// The span the marker covers, when it covers one.
    pub range: Option<(Rational, Rational)>,
    /// The colour the marker carries.
    pub color: MarkerColor,
}

impl Marker {
    /// A marker at the given place.
    pub fn new(name: &str, position: Rational, color: MarkerColor) -> Marker {
        Marker {
            name: plain_label(name),
            position,
            range: None,
            color,
        }
    }
}

/// The handle of one end of a curve segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Handle {
    /// How far along the segment the handle sits, from none to all of it.
    pub x: f64,
    /// How far the handle pulls the curve, from none to the whole change.
    pub y: f64,
}

impl Handle {
    /// A handle at the given place.
    pub fn new(x: f64, y: f64) -> Handle {
        Handle { x, y }
    }
}

/// The shape of the segment that leaves a keyframe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Interpolation {
    /// The segment runs in a straight line to the next keyframe.
    Linear,
    /// The segment runs along a curve: the first handle belongs to the
    /// keyframe the segment starts at, the second to the one it ends at.
    Bezier {
        /// The handle of the keyframe the segment starts at.
        from: Handle,
        /// The handle of the keyframe the segment ends at.
        to: Handle,
    },
}

impl Interpolation {
    /// A straight run to the next keyframe.
    pub fn linear() -> Interpolation {
        Interpolation::Linear
    }

    /// The published ease that starts slowly and ends quickly.
    pub fn ease_in() -> Interpolation {
        Interpolation::Bezier {
            from: Handle::new(0.42, 0.0),
            to: Handle::new(1.0, 1.0),
        }
    }

    /// The published ease that starts quickly and ends slowly.
    pub fn ease_out() -> Interpolation {
        Interpolation::Bezier {
            from: Handle::new(0.0, 0.0),
            to: Handle::new(0.58, 1.0),
        }
    }

    /// The published ease that starts and ends slowly.
    pub fn ease_in_out() -> Interpolation {
        Interpolation::Bezier {
            from: Handle::new(0.42, 0.0),
            to: Handle::new(0.58, 1.0),
        }
    }
}

/// One point of a curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keyframe {
    /// The time the keyframe sits at.
    pub time: Rational,
    /// The value the curve holds at that time.
    pub value: f64,
    /// The shape of the segment that leaves the keyframe.
    pub interpolation: Interpolation,
}

impl Keyframe {
    /// A keyframe at the given place.
    pub fn new(time: Rational, value: f64, interpolation: Interpolation) -> Keyframe {
        Keyframe {
            time,
            value,
            interpolation,
        }
    }
}

/// A curve of values over time.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    /// The label the curve carries.
    pub name: String,
    /// The keyframes of the curve, ordered by the time they sit at.
    pub keys: Vec<Keyframe>,
}

impl Curve {
    /// A curve with no keyframes.
    pub fn new(name: &str) -> Curve {
        Curve {
            name: plain_label(name),
            keys: Vec::new(),
        }
    }

    /// Puts a keyframe on the curve, keeping the keyframes in order.
    pub fn add_key(&mut self, key: Keyframe) {
        let position = self.keys.partition_point(|held| held.time <= key.time);
        self.keys.insert(position, key);
    }

    /// The value the curve holds at the given time. A curve with no keyframes
    /// holds nothing, and a time outside the curve holds the value of the
    /// keyframe nearest to it.
    pub fn value_at(&self, time: Rational) -> Option<f64> {
        let first = self.keys.first()?;
        if self.keys.len() == 1 || time <= first.time {
            return Some(first.value);
        }
        let last = self.keys.last()?;
        if time >= last.time {
            return Some(last.value);
        }
        let mut index = 0usize;
        while index + 1 < self.keys.len() && self.keys[index + 1].time <= time {
            index += 1;
        }
        let start = self.keys[index];
        let end = self.keys[index + 1];
        let span = end
            .time
            .checked_sub(&start.time)
            .expect("the length of a segment fits in sixty-four bits");
        let position = time
            .checked_sub(&start.time)
            .and_then(|held| held.checked_div(&span))
            .expect("the length of a segment fits in sixty-four bits");
        let change = end.value - start.value;
        let value = match start.interpolation {
            Interpolation::Linear => start.value + change * position.to_f64(),
            Interpolation::Bezier { from, to } => {
                start.value + change * curve_value(position.to_f64(), from, to)
            }
        };
        Some(value)
    }

    /// Returns the curve restricted to `[window_in, window_out]` and shifted by
    /// `offset`, inserting interpolated boundary keys so any curve with a valid
    /// value across the window is preserved with exact Linear and Bezier
    /// segment fidelity.
    pub fn slice_shifted(
        &self,
        window_in: Rational,
        window_out: Rational,
        offset: Rational,
    ) -> Option<Curve> {
        if self.keys.is_empty() || window_out <= window_in {
            return None;
        }
        let mut mapped = Curve::new(&self.name);
        let has_in = self.keys.iter().any(|key| key.time == window_in);
        let has_out = self.keys.iter().any(|key| key.time == window_out);

        if !has_in {
            let value = self.value_at(window_in)?;
            let interpolation = match segment_strictly_containing(&self.keys, window_in) {
                Some((start, end)) => {
                    let next_time = if end.time < window_out {
                        end.time
                    } else {
                        window_out
                    };
                    sub_interpolation(start, end, window_in, next_time)
                }
                None => Interpolation::Linear,
            };
            mapped.add_key(Keyframe::new(
                window_in.checked_add(&offset)?,
                value,
                interpolation,
            ));
        }

        for (index, key) in self.keys.iter().enumerate() {
            if key.time < window_in || key.time > window_out {
                continue;
            }
            let interpolation = if key.time < window_out {
                match self.keys.get(index + 1) {
                    Some(next) if next.time > window_out => {
                        sub_interpolation(*key, *next, key.time, window_out)
                    }
                    Some(_) => key.interpolation,
                    None if !has_out => Interpolation::Linear,
                    None => key.interpolation,
                }
            } else {
                key.interpolation
            };
            mapped.add_key(Keyframe::new(
                key.time.checked_add(&offset)?,
                key.value,
                interpolation,
            ));
        }

        if !has_out {
            let value = self.value_at(window_out)?;
            mapped.add_key(Keyframe::new(
                window_out.checked_add(&offset)?,
                value,
                Interpolation::Linear,
            ));
        }

        if mapped.keys.is_empty() {
            return None;
        }
        Some(mapped)
    }
}

/// Returns the segment `(start, end)` strictly containing `time`
/// (`start.time < time < end.time`), if one exists.
fn segment_strictly_containing(keys: &[Keyframe], time: Rational) -> Option<(Keyframe, Keyframe)> {
    let first = keys.first()?;
    let last = keys.last()?;
    if keys.len() < 2 || time <= first.time || time >= last.time {
        return None;
    }
    let mut index = 0usize;
    while index + 1 < keys.len() && keys[index + 1].time <= time {
        index += 1;
    }
    let start = keys[index];
    let end = keys[index + 1];
    if start.time < time && time < end.time {
        Some((start, end))
    } else {
        None
    }
}

/// Computes the exact interpolation for the subsegment `[from_time, to_time]`
/// inside `[start.time, end.time]`.
fn sub_interpolation(
    start: Keyframe,
    end: Keyframe,
    from_time: Rational,
    to_time: Rational,
) -> Interpolation {
    let Interpolation::Bezier { from, to } = start.interpolation else {
        return Interpolation::Linear;
    };
    if to_time <= from_time || end.time <= start.time {
        return Interpolation::Linear;
    }
    let ratio = |time: Rational| -> f64 {
        if time <= start.time {
            return 0.0;
        }
        if time >= end.time {
            return 1.0;
        }
        if let (Some(span), Some(delta)) = (
            end.time.checked_sub(&start.time),
            time.checked_sub(&start.time),
        ) {
            if let Some(pos) = delta.checked_div(&span) {
                return pos.to_f64().clamp(0.0, 1.0);
            }
        }
        let span_f = end.time.to_f64() - start.time.to_f64();
        if span_f <= 0.0 {
            0.0
        } else {
            ((time.to_f64() - start.time.to_f64()) / span_f).clamp(0.0, 1.0)
        }
    };
    let u0 = if from_time <= start.time {
        0.0
    } else {
        solve_curve_parameter(ratio(from_time), from.x, to.x)
    };
    let u1 = if to_time >= end.time {
        1.0
    } else {
        solve_curve_parameter(ratio(to_time), from.x, to.x)
    };
    if u1 <= u0 {
        return Interpolation::Linear;
    }
    let (rx0, rx1, rx2, rx3) = subdivide_cubic_1d(0.0, from.x, to.x, 1.0, u0, u1);
    let (ry0, ry1, ry2, ry3) = subdivide_cubic_1d(0.0, from.y, to.y, 1.0, u0, u1);
    let dx = rx3 - rx0;
    let dy = ry3 - ry0;
    if dx.abs() <= 1e-12 || dy.abs() <= 1e-12 {
        return Interpolation::Linear;
    }
    let new_from = Handle::new(((rx1 - rx0) / dx).clamp(0.0, 1.0), (ry1 - ry0) / dy);
    let new_to = Handle::new(((rx2 - rx0) / dx).clamp(0.0, 1.0), (ry2 - ry0) / dy);
    if new_from.x.is_finite()
        && new_from.y.is_finite()
        && new_to.x.is_finite()
        && new_to.y.is_finite()
    {
        Interpolation::Bezier {
            from: new_from,
            to: new_to,
        }
    } else {
        Interpolation::Linear
    }
}

/// De Casteljau subdivision of a 1D cubic Bezier `(p0, p1, p2, p3)` onto
/// parameter interval `[u0, u1]`.
fn subdivide_cubic_1d(
    p0: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    u0: f64,
    u1: f64,
) -> (f64, f64, f64, f64) {
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    // First take left subsegment [0, u1].
    let q0 = p0;
    let m01 = lerp(p0, p1, u1);
    let m12 = lerp(p1, p2, u1);
    let m23 = lerp(p2, p3, u1);
    let q1 = m01;
    let m012 = lerp(m01, m12, u1);
    let m123 = lerp(m12, m23, u1);
    let q2 = m012;
    let q3 = lerp(m012, m123, u1);
    // Then take right subsegment [u0 / u1, 1] of [0, u1].
    let s = if u1 > 0.0 {
        (u0 / u1).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let n01 = lerp(q0, q1, s);
    let n12 = lerp(q1, q2, s);
    let n23 = lerp(q2, q3, s);
    let n012 = lerp(n01, n12, s);
    let n123 = lerp(n12, n23, s);
    let r0 = lerp(n012, n123, s);
    let r1 = n123;
    let r2 = n23;
    let r3 = q3;
    (r0, r1, r2, r3)
}

/// The value of a curve at a place along its segment.
fn curve_value(position: f64, from: Handle, to: Handle) -> f64 {
    let parameter = solve_curve_parameter(position, from.x, to.x);
    curve_coordinate(parameter, from.y, to.y)
}

/// The coordinate of a curve at a point along the segment.
fn curve_coordinate(parameter: f64, first: f64, second: f64) -> f64 {
    let c = 3.0 * first;
    let b = 3.0 * (second - first) - c;
    let a = 1.0 - c - b;
    ((a * parameter + b) * parameter + c) * parameter
}

/// The slope of a curve at a point along the segment.
fn curve_slope(parameter: f64, first: f64, second: f64) -> f64 {
    let c = 3.0 * first;
    let b = 3.0 * (second - first) - c;
    let a = 1.0 - c - b;
    (3.0 * a * parameter + 2.0 * b) * parameter + c
}

/// Finds the point along a curve whose place along the segment is the one
/// given. The curve is walked first by the slope and then, when the slope
/// will not lead, by halving the segment until the place is found.
fn solve_curve_parameter(position: f64, first: f64, second: f64) -> f64 {
    let mut parameter = position;
    for _ in 0..8 {
        let error = curve_coordinate(parameter, first, second) - position;
        if error.abs() < 1e-9 {
            return parameter;
        }
        let slope = curve_slope(parameter, first, second);
        if slope.abs() < 1e-9 {
            break;
        }
        parameter = (parameter - error / slope).clamp(0.0, 1.0);
    }
    let mut low = 0.0f64;
    let mut high = 1.0f64;
    parameter = position.clamp(0.0, 1.0);
    for _ in 0..64 {
        if (high - low).abs() < 1e-12 {
            break;
        }
        let value = curve_coordinate(parameter, first, second);
        if value > position {
            high = parameter;
        } else {
            low = parameter;
        }
        parameter = (low + high) / 2.0;
    }
    parameter
}

/// A cut: the tracks, the material on them, the notes and the curves.
#[derive(Clone, Debug, PartialEq)]
pub struct Timeline {
    /// The label the timeline carries.
    pub title: String,
    /// The frame rate the timeline is measured on.
    pub frame_rate: Rational,
    /// The tracks of the timeline.
    pub tracks: Vec<Track>,
    /// The notes on the timeline.
    pub markers: Vec<Marker>,
    /// The curves over the timeline.
    pub curves: Vec<Curve>,
}

impl Timeline {
    /// Builds an empty timeline.
    pub fn new(title: &str, frame_rate: Rational) -> Timeline {
        Timeline {
            title: plain_label(title),
            frame_rate,
            tracks: Vec::new(),
            markers: Vec::new(),
            curves: Vec::new(),
        }
    }

    /// The clock the timeline is measured on.
    pub fn timebase(&self) -> Timebase {
        Timebase::new(self.frame_rate)
    }

    /// The length of the cut: the time the picture ends at.
    ///
    /// The picture sets the length of a cut. A cut that carries no picture
    /// ends where its last clip ends.
    pub fn length(&self) -> Rational {
        let mut end = Rational::from_int(0);
        for track in self.tracks.iter().filter(|track| track.kind == TrackKind::Video) {
            for clip in &track.clips {
                let out = clip.timeline_out();
                if out > end {
                    end = out;
                }
            }
        }
        if end > Rational::from_int(0) {
            return end;
        }
        for track in &self.tracks {
            for clip in &track.clips {
                let out = clip.timeline_out();
                if out > end {
                    end = out;
                }
            }
        }
        end
    }

    /// Adds a track and returns where it stands.
    pub fn add_track(&mut self, kind: TrackKind, name: &str, timebase: Timebase) -> usize {
        self.tracks.push(Track {
            kind,
            name: plain_label(name),
            timebase,
            clips: Vec::new(),
        });
        self.tracks.len() - 1
    }

    /// The track at the given place.
    pub fn track(&self, index: usize) -> Option<&Track> {
        self.tracks.get(index)
    }

    /// The track at the given place, ready to be changed.
    pub fn track_mut(&mut self, index: usize) -> Option<&mut Track> {
        self.tracks.get_mut(index)
    }

    /// Puts a clip on a track and returns where it stands. The clip keeps the
    /// place it is given and the order of the track holds.
    pub fn add_clip(&mut self, track: usize, clip: Clip) -> Result<usize, TimelineError> {
        let slot = self
            .track_mut(track)
            .ok_or_else(|| invalid(format!("there is no track {track}")))?;
        if clip.source_out <= clip.source_in {
            return Err(invalid("the clip ends before it starts"));
        }
        if clip.timeline_in < Rational::from_int(0) {
            return Err(invalid("the clip would stand before the start of the timeline"));
        }
        let mut clip = clip;
        clip.reel = reel_label(&clip.reel);
        let position = slot.clips.partition_point(|held| held.timeline_in <= clip.timeline_in);
        slot.clips.insert(position, clip);
        Ok(position)
    }

    /// The clip at the given place of a track.
    pub fn clip(&self, track: usize, clip: usize) -> Option<&Clip> {
        self.tracks.get(track).and_then(|slot| slot.clips.get(clip))
    }

    /// Takes a clip off a track and closes the gap it leaves: every clip
    /// after it moves earlier by the length of the clip that was taken off.
    pub fn ripple_delete(&mut self, track: usize, clip: usize) -> Result<(), TimelineError> {
        let slot = self
            .track_mut(track)
            .ok_or_else(|| invalid(format!("there is no track {track}")))?;
        if clip >= slot.clips.len() {
            return Err(invalid(format!("there is no clip {clip} on the track")));
        }
        let length = slot.clips[clip].duration();
        slot.clips.remove(clip);
        for later in slot.clips.iter_mut().skip(clip) {
            later.timeline_in = later
                .timeline_in
                .checked_sub(&length)
                .ok_or_else(|| invalid("the move would reach before the start of the timeline"))?;
        }
        Ok(())
    }

    /// Puts a clip on a track and moves every clip that follows it later by
    /// the length of the new clip, so the material after the edit keeps its
    /// order and no gap opens. A clip that holds the place the new clip
    /// stands at is split there first.
    pub fn ripple_insert(
        &mut self,
        track: usize,
        at: Rational,
        clip: Clip,
    ) -> Result<usize, TimelineError> {
        let slot = self
            .track_mut(track)
            .ok_or_else(|| invalid(format!("there is no track {track}")))?;
        if clip.source_out <= clip.source_in {
            return Err(invalid("the clip ends before it starts"));
        }
        if at < Rational::from_int(0) {
            return Err(invalid("the clip would stand before the start of the timeline"));
        }
        let mut clip = clip;
        clip.reel = reel_label(&clip.reel);
        clip.timeline_in = at;
        let length = clip.duration();
        let holding = slot
            .clips
            .iter()
            .position(|held| held.timeline_in < at && at < held.timeline_out());
        if let Some(index) = holding {
            let offset = at
                .checked_sub(&slot.clips[index].timeline_in)
                .ok_or_else(|| invalid("the split point is not inside the clip"))?;
            let split = slot.clips[index]
                .source_in
                .checked_add(&offset)
                .ok_or_else(|| invalid("the split would reach past the end of the source"))?;
            let mut second = slot.clips[index].clone();
            second.source_in = split;
            second.timeline_in = at;
            slot.clips[index].source_out = split;
            slot.clips.insert(index + 1, second);
        }
        for later in slot.clips.iter_mut() {
            if later.timeline_in >= at {
                later.timeline_in = later
                    .timeline_in
                    .checked_add(&length)
                    .ok_or_else(|| invalid("the move would reach past the end of the timeline"))?;
            }
        }
        let position = slot.clips.partition_point(|held| held.timeline_in <= at);
        slot.clips.insert(position, clip);
        Ok(position)
    }

    /// Changes the length of a clip and moves every clip after it by as much,
    /// so the material after the edit holds its place in the cut.
    pub fn ripple_trim(
        &mut self,
        track: usize,
        clip: usize,
        delta: Rational,
    ) -> Result<(), TimelineError> {
        let slot = self
            .track_mut(track)
            .ok_or_else(|| invalid(format!("there is no track {track}")))?;
        if clip >= slot.clips.len() {
            return Err(invalid(format!("there is no clip {clip} on the track")));
        }
        let head = &slot.clips[clip];
        let new_out = head
            .source_out
            .checked_add(&delta)
            .ok_or_else(|| invalid("the trim would reach past the end of the source"))?;
        if new_out <= head.source_in {
            return Err(invalid("the trim would empty the clip"));
        }
        slot.clips[clip].source_out = new_out;
        for later in slot.clips.iter_mut().skip(clip + 1) {
            later.timeline_in = later
                .timeline_in
                .checked_add(&delta)
                .ok_or_else(|| invalid("the move would reach past the end of the timeline"))?;
        }
        Ok(())
    }

    /// Moves an edit point between two joined clips: the clip before the
    /// point grows by as much as the clip after it loses, and the material
    /// further on holds its place.
    pub fn roll_edit(
        &mut self,
        track: usize,
        cut: usize,
        delta: Rational,
    ) -> Result<(), TimelineError> {
        let slot = self
            .track_mut(track)
            .ok_or_else(|| invalid(format!("there is no track {track}")))?;
        if cut + 1 >= slot.clips.len() {
            return Err(invalid("there is no edit point there"));
        }
        let head = &slot.clips[cut];
        let tail = &slot.clips[cut + 1];
        if head.timeline_out() != tail.timeline_in {
            return Err(invalid(
                "the two clips are not joined, so there is no edit point to move",
            ));
        }
        let head_out = head
            .source_out
            .checked_add(&delta)
            .ok_or_else(|| invalid("the roll would reach past the end of the source"))?;
        let tail_in = tail
            .source_in
            .checked_add(&delta)
            .ok_or_else(|| invalid("the roll would reach before the start of the source"))?;
        let tail_start = tail
            .timeline_in
            .checked_add(&delta)
            .ok_or_else(|| invalid("the roll would reach past the end of the timeline"))?;
        if head_out <= head.source_in {
            return Err(invalid("the roll would empty the first clip"));
        }
        if tail_in >= tail.source_out {
            return Err(invalid("the roll would empty the second clip"));
        }
        slot.clips[cut].source_out = head_out;
        slot.clips[cut + 1].source_in = tail_in;
        slot.clips[cut + 1].timeline_in = tail_start;
        Ok(())
    }

    /// Moves the material a clip shows inside its own source: the clip holds
    /// its place on the timeline and its length, and the source it draws from
    /// moves under it.
    pub fn slip_edit(
        &mut self,
        track: usize,
        clip: usize,
        delta: Rational,
    ) -> Result<(), TimelineError> {
        let slot = self
            .track_mut(track)
            .ok_or_else(|| invalid(format!("there is no track {track}")))?;
        if clip >= slot.clips.len() {
            return Err(invalid(format!("there is no clip {clip} on the track")));
        }
        let head = &slot.clips[clip];
        let new_in = head
            .source_in
            .checked_add(&delta)
            .ok_or_else(|| invalid("the slip would reach before the start of the source"))?;
        let new_out = head
            .source_out
            .checked_add(&delta)
            .ok_or_else(|| invalid("the slip would reach past the end of the source"))?;
        if new_in < Rational::from_int(0) {
            return Err(invalid("the slip would reach before the start of the source"));
        }
        slot.clips[clip].source_in = new_in;
        slot.clips[clip].source_out = new_out;
        Ok(())
    }

    /// Moves a clip along the timeline: the clip keeps its length and the
    /// material it shows, and the clip before it takes up the slack.
    pub fn slide_edit(
        &mut self,
        track: usize,
        clip: usize,
        delta: Rational,
    ) -> Result<(), TimelineError> {
        let slot = self
            .track_mut(track)
            .ok_or_else(|| invalid(format!("there is no track {track}")))?;
        if clip >= slot.clips.len() {
            return Err(invalid(format!("there is no clip {clip} on the track")));
        }
        let start = slot.clips[clip]
            .timeline_in
            .checked_add(&delta)
            .ok_or_else(|| invalid("the slide would reach past the end of the timeline"))?;
        if start < Rational::from_int(0) {
            return Err(invalid("the slide would reach before the start of the timeline"));
        }
        if clip > 0 {
            let previous = &slot.clips[clip - 1];
            if previous.timeline_out() == slot.clips[clip].timeline_in {
                let new_out = previous
                    .source_out
                    .checked_add(&delta)
                    .ok_or_else(|| invalid("the slide would reach past the end of the source"))?;
                if new_out <= previous.source_in {
                    return Err(invalid("the slide would empty the clip before it"));
                }
                slot.clips[clip - 1].source_out = new_out;
            } else if start < previous.timeline_out() {
                return Err(invalid("the slide would run the clip into the one before it"));
            }
        }
        let end = start
            .checked_add(&slot.clips[clip].duration())
            .ok_or_else(|| invalid("the slide would reach past the end of the timeline"))?;
        if clip + 1 < slot.clips.len() {
            let next = &slot.clips[clip + 1];
            if next.timeline_in < end {
                return Err(invalid("the slide would run the clip into the one after it"));
            }
        }
        slot.clips[clip].timeline_in = start;
        Ok(())
    }

    /// Splits a clip in two at a point on the timeline. Both halves keep the
    /// source and the label, and the second half starts where the split was
    /// made.
    pub fn split_clip(
        &mut self,
        track: usize,
        clip: usize,
        at: Rational,
    ) -> Result<usize, TimelineError> {
        let slot = self
            .track_mut(track)
            .ok_or_else(|| invalid(format!("there is no track {track}")))?;
        if clip >= slot.clips.len() {
            return Err(invalid(format!("there is no clip {clip} on the track")));
        }
        let head = &slot.clips[clip];
        if at <= head.timeline_in || at >= head.timeline_out() {
            return Err(invalid("the split point is not inside the clip"));
        }
        let offset = at
            .checked_sub(&head.timeline_in)
            .ok_or_else(|| invalid("the split point is not inside the clip"))?;
        let split_source = head
            .source_in
            .checked_add(&offset)
            .ok_or_else(|| invalid("the split would reach past the end of the source"))?;
        let mut second = head.clone();
        second.source_in = split_source;
        second.timeline_in = at;
        slot.clips[clip].source_out = split_source;
        slot.clips.insert(clip + 1, second);
        Ok(clip + 1)
    }

    /// The points where the material on a track changes: the end of every
    /// clip but the last.
    pub fn edit_points(&self, track: usize) -> Vec<Rational> {
        match self.tracks.get(track) {
            Some(slot) => slot
                .clips
                .iter()
                .take(slot.clips.len().saturating_sub(1))
                .map(|clip| clip.timeline_out())
                .collect(),
            None => Vec::new(),
        }
    }

    /// The distance between the picture edit and the sound edit at the same
    /// point of the cut. A positive distance is a J-cut, where the sound
    /// leads the picture, and a negative distance is an L-cut, where the
    /// sound follows it.
    pub fn cut_offset(&self, video: usize, audio: usize, edit: usize) -> Option<Rational> {
        let picture = self.edit_points(video);
        let sound = self.edit_points(audio);
        let picture = picture.get(edit)?;
        let sound = sound.get(edit)?;
        picture.checked_sub(sound)
    }

    /// Puts a note on the timeline.
    pub fn add_marker(&mut self, marker: Marker) {
        self.markers.push(marker);
    }

    /// Puts a curve over the timeline.
    pub fn add_curve(&mut self, curve: Curve) {
        self.curves.push(curve);
    }

    /// The curve of the given name.
    pub fn curve(&self, name: &str) -> Option<&Curve> {
        self.curves.iter().find(|curve| curve.name == name)
    }

    /// Writes the timeline as an edit decision list.
    pub fn to_edl(&self) -> Result<Edl, TimelineError> {
        let timebase = self.timebase();
        let origin = timebase.index_of(Timecode::hour())?;
        let mut events: Vec<EdlEvent> = Vec::new();
        for track in &self.tracks {
            let designation = match track.kind.designation() {
                Some(text) => text,
                None => continue,
            };
            let mut previous = Rational::from_int(0);
            for clip in &track.clips {
                if clip.timeline_in > previous {
                    events.push(EdlEvent {
                        number: 0,
                        reel: BLACK_REEL.to_owned(),
                        track: designation.clone(),
                        transition: "C".to_owned(),
                        filler: BLACK_FILLER.to_owned(),
                        source_in: timebase.timecode(timebase.media_index(previous))?,
                        source_out: timebase.timecode(timebase.media_index(clip.timeline_in))?,
                        record_in: timebase.timecode(timebase.media_index(previous))?,
                        record_out: timebase.timecode(timebase.media_index(clip.timeline_in))?,
                        comment: None,
                        sequence: None,
                    });
                }
                let source_in = timebase
                    .media_index(clip.source_in)
                    .checked_add(origin)
                    .ok_or_else(|| invalid("the source time reaches past the end of the clock"))?;
                let source_out = timebase
                    .media_index(clip.source_out)
                    .checked_add(origin)
                    .ok_or_else(|| invalid("the source time reaches past the end of the clock"))?;
                events.push(EdlEvent {
                    number: 0,
                    reel: match &clip.sequence {
                        Some(sequence) => reel_label(sequence),
                        None => clip.reel.clone(),
                    },
                    track: designation.clone(),
                    transition: clip.transition.clone(),
                    filler: String::new(),
                    source_in: timebase.timecode(source_in)?,
                    source_out: timebase.timecode(source_out)?,
                    record_in: timebase.timecode(timebase.media_index(clip.timeline_in))?,
                    record_out: timebase.timecode(timebase.media_index(clip.timeline_out()))?,
                    comment: if clip.name.is_empty() {
                        None
                    } else {
                        Some(format!("{CLIP_NAME_TAG} {}", clip.name))
                    },
                    sequence: clip.sequence.clone(),
                });
                previous = clip.timeline_out();
            }
        }
        events.sort_by(|left, right| left.record_in.cmp(&right.record_in));
        for (index, event) in events.iter_mut().enumerate() {
            event.number = index as u32 + 1;
        }
        Ok(Edl {
            title: self.title.clone(),
            frame_rate: self.frame_rate,
            drop_frame: timebase.drop_frame(),
            events,
            markers: self.markers.clone(),
            comments: Vec::new(),
        })
    }

    /// Writes the timeline as the text of an edit decision list.
    pub fn to_edl_text(&self) -> Result<String, TimelineError> {
        self.to_edl().map(|list| list.to_text())
    }

    /// Reads a timeline from the text of an edit decision list.
    pub fn from_edl_text(text: &str, frame_rate: Rational) -> Result<Timeline, TimelineError> {
        Edl::parse(text, frame_rate).and_then(|list| list.to_timeline())
    }

    /// Writes the timeline as an interchange document.
    ///
    /// The document names the format it carries, so that a reader knows what
    /// it is holding, and it holds the cut exactly: every position is a
    /// fraction, so nothing is rounded on the way through.
    ///
    /// ```text
    /// <?xml version="1.0" encoding="UTF-8"?>
    /// <timeline format="timeline.interchange" title="Test Cut" frame-rate="25/1">
    ///   <track kind="video" name="Picture" timebase="25/1">
    ///     <clip name="Scene One" reel="REEL01" source-in="0/1" source-out="10/1" timeline-in="0/1"/>
    ///   </track>
    /// </timeline>
    /// ```
    pub fn to_xml(&self) -> Result<String, TimelineError> {
        let mut out = String::new();
        out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        out.push_str(&format!(
            "<timeline format=\"{}\" title=\"{}\" frame-rate=\"{}\">\n",
            INTERCHANGE_FORMAT,
            escape_attribute(&self.title),
            self.frame_rate.fraction_text()
        ));
        for track in &self.tracks {
            out.push_str(&format!(
                "  <track kind=\"{}\" name=\"{}\" timebase=\"{}\"",
                track.kind.kind_text(),
                escape_attribute(&track.name),
                track.timebase.fps().fraction_text()
            ));
            if let Some(channel) = track.kind.channel_text() {
                out.push_str(&format!(" channel=\"{}\"", channel));
            }
            out.push_str(">\n");
            for clip in &track.clips {
                out.push_str(&format!(
                    "    <clip name=\"{}\" reel=\"{}\" source-in=\"{}\" source-out=\"{}\" timeline-in=\"{}\"",
                    escape_attribute(&clip.name),
                    escape_attribute(&clip.reel),
                    clip.source_in.fraction_text(),
                    clip.source_out.fraction_text(),
                    clip.timeline_in.fraction_text()
                ));
                if let Some(sequence) = &clip.sequence {
                    out.push_str(&format!(" sequence=\"{}\"", escape_attribute(sequence)));
                }
                if clip.transition != "C" {
                    out.push_str(&format!(" transition=\"{}\"", escape_attribute(&clip.transition)));
                }
                out.push_str("/>\n");
            }
            out.push_str("  </track>\n");
        }
        if !self.markers.is_empty() {
            out.push_str("  <markers>\n");
            for marker in &self.markers {
                out.push_str(&format!(
                    "    <marker name=\"{}\" position=\"{}\" color=\"{}\"",
                    escape_attribute(&marker.name),
                    marker.position.fraction_text(),
                    marker.color.text()
                ));
                if let Some((start, end)) = marker.range {
                    out.push_str(&format!(
                        " range-start=\"{}\" range-end=\"{}\"",
                        start.fraction_text(),
                        end.fraction_text()
                    ));
                }
                out.push_str("/>\n");
            }
            out.push_str("  </markers>\n");
        }
        if !self.curves.is_empty() {
            out.push_str("  <curves>\n");
            for curve in &self.curves {
                out.push_str(&format!(
                    "    <curve name=\"{}\">\n",
                    escape_attribute(&curve.name)
                ));
                for key in &curve.keys {
                    out.push_str(&format!(
                        "      <key time=\"{}\" value=\"{}\"",
                        key.time.fraction_text(),
                        value_text(key.value)
                    ));
                    match key.interpolation {
                        Interpolation::Linear => out.push_str(" interpolation=\"linear\"/>\n"),
                        Interpolation::Bezier { from, to } => {
                            out.push_str(" interpolation=\"bezier\"");
                            out.push_str(&format!(" from-x=\"{}\"", value_text(from.x)));
                            out.push_str(&format!(" from-y=\"{}\"", value_text(from.y)));
                            out.push_str(&format!(" to-x=\"{}\"", value_text(to.x)));
                            out.push_str(&format!(" to-y=\"{}\"", value_text(to.y)));
                            out.push_str("/>\n");
                        }
                    }
                }
                out.push_str("    </curve>\n");
            }
            out.push_str("  </curves>\n");
        }
        out.push_str("</timeline>\n");
        Ok(out)
    }

    /// Reads a timeline from an interchange document.
    pub fn from_xml(text: &str) -> Result<Timeline, TimelineError> {
        let root = parse_document(text)?;
        if root.name != "timeline" {
            return Err(malformed("the document is not a timeline"));
        }
        let format = root.require("format")?;
        if format != INTERCHANGE_FORMAT {
            return Err(malformed(format!(
                "the document carries the format {format:?}, which this module does not read"
            )));
        }
        let title = root.require("title")?;
        let frame_rate = parse_rational(root.require("frame-rate")?)?;
        let mut timeline = Timeline::new(title, frame_rate);
        for child in &root.children {
            match child.name.as_str() {
                "track" => {
                    let kind_text = child.require("kind")?;
                    let kind = match kind_text {
                        "video" => TrackKind::Video,
                        "audio" => {
                            let channel = child.require("channel")?;
                            let channel = AudioChannel::from_designation(channel).ok_or_else(|| {
                                malformed(format!(
                                    "the document names the channel {channel:?}, which is not a channel"
                                ))
                            })?;
                            TrackKind::Audio(channel)
                        }
                        "subtitle" => TrackKind::Subtitle,
                        other => {
                            return Err(malformed(format!(
                                "the document names the track kind {other:?}, which is not a kind"
                            )))
                        }
                    };
                    let name = child.require("name")?;
                    let timebase = Timebase::new(parse_rational(child.require("timebase")?)?);
                    let slot = timeline.add_track(kind, name, timebase);
                    for entry in &child.children {
                        if entry.name != "clip" {
                            return Err(malformed(format!(
                                "the document carries the element {:?} inside a track",
                                entry.name
                            )));
                        }
                        let clip = Clip {
                            name: plain_label(entry.require("name")?),
                            reel: reel_label(entry.require("reel")?),
                            source_in: parse_rational(entry.require("source-in")?)?,
                            source_out: parse_rational(entry.require("source-out")?)?,
                            timeline_in: parse_rational(entry.require("timeline-in")?)?,
                            sequence: entry.attribute("sequence").map(plain_label),
                            transition: entry
                                .attribute("transition")
                                .unwrap_or("C")
                                .to_owned(),
                        };
                        timeline.add_clip(slot, clip)?;
                    }
                }
                "markers" => {
                    for entry in &child.children {
                        if entry.name != "marker" {
                            return Err(malformed(format!(
                                "the document carries the element {:?} among the markers",
                                entry.name
                            )));
                        }
                        let color = MarkerColor::from_text(entry.require("color")?).ok_or_else(
                            || malformed("the document names a colour that is not a colour"),
                        )?;
                        let mut marker = Marker::new(
                            entry.require("name")?,
                            parse_rational(entry.require("position")?)?,
                            color,
                        );
                        if entry.attribute("range-start").is_some() || entry.attribute("range-end").is_some()
                        {
                            let start = parse_rational(entry.require("range-start")?)?;
                            let end = parse_rational(entry.require("range-end")?)?;
                            marker.range = Some((start, end));
                        }
                        timeline.add_marker(marker);
                    }
                }
                "curves" => {
                    for entry in &child.children {
                        if entry.name != "curve" {
                            return Err(malformed(format!(
                                "the document carries the element {:?} among the curves",
                                entry.name
                            )));
                        }
                        let mut curve = Curve::new(entry.require("name")?);
                        for key in &entry.children {
                            if key.name != "key" {
                                return Err(malformed(format!(
                                    "the document carries the element {:?} inside a curve",
                                    key.name
                                )));
                            }
                            let time = parse_rational(key.require("time")?)?;
                            let value: f64 = key
                                .require("value")?
                                .parse()
                                .map_err(|_| malformed("the document carries a value that is not a number"))?;
                            let interpolation = match key.require("interpolation")? {
                                "linear" => Interpolation::Linear,
                                "bezier" => {
                                    let from = Handle::new(
                                        key.require("from-x")?.parse().map_err(|_| {
                                            malformed("the document carries a handle that is not a number")
                                        })?,
                                        key.require("from-y")?.parse().map_err(|_| {
                                            malformed("the document carries a handle that is not a number")
                                        })?,
                                    );
                                    let to = Handle::new(
                                        key.require("to-x")?.parse().map_err(|_| {
                                            malformed("the document carries a handle that is not a number")
                                        })?,
                                        key.require("to-y")?.parse().map_err(|_| {
                                            malformed("the document carries a handle that is not a number")
                                        })?,
                                    );
                                    Interpolation::Bezier { from, to }
                                }
                                other => {
                                    return Err(malformed(format!(
                                        "the document names the shape {other:?}, which is not a shape"
                                    )))
                                }
                            };
                            curve.add_key(Keyframe::new(time, value, interpolation));
                        }
                        timeline.add_curve(curve);
                    }
                }
                other => {
                    return Err(malformed(format!(
                        "the document carries the element {other:?}, which is not part of a timeline"
                    )))
                }
            }
        }
        Ok(timeline)
    }
}

/// The name of the interchange format the module reads and writes.
pub const INTERCHANGE_FORMAT: &str = "timeline.interchange";

/// The reel a gap carries in an edit list.
const BLACK_REEL: &str = "BL";

/// The filler a gap carries in an edit list.
const BLACK_FILLER: &str = "BB";

/// The tag that names the source of a clip in a comment.
const CLIP_NAME_TAG: &str = "FROM CLIP NAME:";

/// The tag that names a marker in a comment.
const MARKER_TAG: &str = "MARKER:";

/// The tag that names the sequence a clip holds, in a comment.
const SEQUENCE_TAG: &str = "SEQUENCE:";

/// One line of an edit decision list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdlEvent {
    /// The place of the event in the list, counted from one.
    pub number: u32,
    /// The name of the source the event cuts from.
    pub reel: String,
    /// The track the event belongs to.
    pub track: String,
    /// The transition the event opens with.
    pub transition: String,
    /// The filler that follows the transition.
    pub filler: String,
    /// The clock reading the source is cut from.
    pub source_in: Timecode,
    /// The clock reading the source is cut to.
    pub source_out: Timecode,
    /// The clock reading the event is recorded at.
    pub record_in: Timecode,
    /// The clock reading the event is recorded to.
    pub record_out: Timecode,
    /// The note that follows the event.
    pub comment: Option<String>,
    /// The sequence the event holds, when it stands for another sequence
    /// rather than for a piece of a reel of media.
    pub sequence: Option<String>,
}

impl EdlEvent {
    /// Whether the event holds nothing.
    pub fn is_black(&self) -> bool {
        self.filler == BLACK_FILLER || self.reel == BLACK_REEL
    }
}

/// An edit decision list: the cut as a published list of events.
///
/// The list is written as a title, a clock and the events themselves:
///
/// ```text
/// TITLE: Test Cut
/// FCM: NON-DROP FRAME
///
/// 001  REEL01   V     C      01:00:00:00 01:00:10:00 00:00:00:00 00:00:10:00
/// * FROM CLIP NAME: Scene One
/// ```
///
/// The fields of an event line are the number of the event, the name of the
/// source, the track, the transition, the filler, the clock reading the
/// source is cut from, the clock reading it is cut to, the clock reading the
/// event is recorded at and the clock reading it is recorded to. A gap in
/// the record is written as an event of its own, on the reel `BL` with the
/// filler `BB`, so the hole travels with the cut. The source reads from the
/// hour, and the record reads from the start of the cut.
///
/// A comment line begins with a star. The comment that names a source
/// follows its event; a comment that names a marker carries the label of the
/// marker, the clock reading where it sits, its colour and the span it
/// covers:
///
/// ```text
/// * MARKER: Opening @ 00:00:02:00 yellow 2/1..8/1
/// ```
///
/// The list carries the kind of each track, not the identity of the track,
/// so two tracks of the same kind read back as one. It carries no curve and
/// no subtitle, and the interchange document carries both.
#[derive(Clone, Debug, PartialEq)]
pub struct Edl {
    /// The label the list carries.
    pub title: String,
    /// The frame rate the list is measured on.
    pub frame_rate: Rational,
    /// Whether the clock on the list skips numbers.
    pub drop_frame: bool,
    /// The events of the list.
    pub events: Vec<EdlEvent>,
    /// The notes the list carries.
    pub markers: Vec<Marker>,
    /// The comments the list carries.
    pub comments: Vec<String>,
}

impl Edl {
    /// Writes the list as text.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("TITLE: {}\n", self.title));
        out.push_str(&format!(
            "FCM: {}\n",
            if self.drop_frame {
                "DROP FRAME"
            } else {
                "NON-DROP FRAME"
            }
        ));
        out.push('\n');
        for event in &self.events {
            out.push_str(&format!(
                "{:>3}  {:<8} {:<5} {:<2} {:<3} {} {} {} {}\n",
                event.number,
                event.reel,
                event.track,
                event.transition,
                event.filler,
                event.source_in.to_text(self.drop_frame),
                event.source_out.to_text(self.drop_frame),
                event.record_in.to_text(self.drop_frame),
                event.record_out.to_text(self.drop_frame)
            ));
            if let Some(comment) = &event.comment {
                out.push_str(&format!("* {comment}\n"));
            }
            if let Some(sequence) = &event.sequence {
                out.push_str(&format!("* {SEQUENCE_TAG} {sequence}\n"));
            }
        }
        for marker in &self.markers {
            let reading = self.marker_timecode(marker);
            let mut line = format!(
                "* {MARKER_TAG} {} @ {} {}",
                marker.name,
                reading,
                marker.color.text()
            );
            if let Some((start, end)) = marker.range {
                line.push_str(&format!(
                    " {}..{}",
                    start.fraction_text(),
                    end.fraction_text()
                ));
            }
            out.push_str(&line);
            out.push('\n');
        }
        for comment in &self.comments {
            out.push_str(&format!("* {comment}\n"));
        }
        out
    }

    fn marker_timecode(&self, marker: &Marker) -> String {
        let timebase = Timebase::new(self.frame_rate);
        match timebase.timecode_with(timebase.media_index(marker.position), self.drop_frame) {
            Ok(reading) => reading.to_text(self.drop_frame),
            Err(_) => String::new(),
        }
    }

    /// Reads a list from text.
    pub fn parse(text: &str, frame_rate: Rational) -> Result<Edl, TimelineError> {
        let timebase = Timebase::new(frame_rate);
        let mut title = String::new();
        let mut drop_frame: Option<bool> = None;
        let mut events: Vec<EdlEvent> = Vec::new();
        let mut markers: Vec<Marker> = Vec::new();
        let mut comments: Vec<String> = Vec::new();
        for line in text.lines() {
            let line = line.trim_end();
            if line.trim().is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("TITLE:") {
                title = plain_label(rest.trim());
                continue;
            }
            if let Some(rest) = line.strip_prefix("FCM:") {
                let marker = rest.trim().to_ascii_uppercase();
                drop_frame = match marker.as_str() {
                    "DROP FRAME" => Some(true),
                    "NON-DROP FRAME" => Some(false),
                    other => {
                        return Err(malformed(format!(
                            "the list declares the clock {other:?}, which is not a clock"
                        )))
                    }
                };
                continue;
            }
            if let Some(rest) = line.strip_prefix('*') {
                let comment = rest.trim();
                if comment.starts_with(CLIP_NAME_TAG) {
                    let event = events
                        .last_mut()
                        .ok_or_else(|| malformed("a comment names a source with no event to name it for"))?;
                    event.comment = Some(comment.to_owned());
                } else if let Some(name) = comment.strip_prefix(SEQUENCE_TAG) {
                    let event = events.last_mut().ok_or_else(|| {
                        malformed("a comment names a sequence with no event to name it for")
                    })?;
                    event.sequence = Some(plain_label(name.trim()));
                } else if let Some(marker) =
                    read_marker_comment(comment, timebase, drop_frame.unwrap_or(false))?
                {
                    markers.push(marker);
                } else {
                    comments.push(comment.to_owned());
                }
                continue;
            }
            let event = read_event(line, drop_frame.unwrap_or(false))?;
            events.push(event);
        }
        let drop_frame = drop_frame
            .ok_or_else(|| malformed("the list declares no clock, so it cannot be read"))?;
        Ok(Edl {
            title,
            frame_rate,
            drop_frame,
            events,
            markers,
            comments,
        })
    }

    /// Builds a timeline from the list.
    pub fn to_timeline(&self) -> Result<Timeline, TimelineError> {
        let timebase = Timebase::new(self.frame_rate);
        let origin = timebase.index_with(Timecode::hour(), self.drop_frame)?;
        let mut timeline = Timeline::new(&self.title, self.frame_rate);
        let mut order: Vec<String> = Vec::new();
        let mut groups: Vec<Vec<EdlEvent>> = Vec::new();
        for event in &self.events {
            if !matches!(event.transition.as_str(), "C" | "D") {
                return Err(invalid(format!(
                    "the list opens an event with the transition {:?}, which the timeline does not hold",
                    event.transition
                )));
            }
            let position = match order.iter().position(|held| *held == event.track) {
                Some(found) => found,
                None => {
                    order.push(event.track.clone());
                    groups.push(Vec::new());
                    order.len() - 1
                }
            };
            groups[position].push(event.clone());
        }
        for (position, track_name) in order.iter().enumerate() {
            let kind = TrackKind::from_designation(track_name)?;
            let slot = timeline.add_track(kind, track_name, timebase);
            let mut events = groups[position].clone();
            events.sort_by(|left, right| left.record_in.cmp(&right.record_in));
            for event in &events {
                if event.is_black() {
                    continue;
                }
                let source_in = timebase.index_with(event.source_in, self.drop_frame)?;
                let source_out = timebase.index_with(event.source_out, self.drop_frame)?;
                let record_in = timebase.index_with(event.record_in, self.drop_frame)?;
                let record_out = timebase.index_with(event.record_out, self.drop_frame)?;
                let source_start = source_in
                    .checked_sub(origin)
                    .ok_or_else(|| invalid("the source time reaches before the start of the source"))?;
                let source_start = timebase.seconds_of_index(source_start);
                let source_end = timebase.seconds_of_index(
                    source_out
                        .checked_sub(origin)
                        .ok_or_else(|| invalid("the source time reaches before the start of the source"))?,
                );
                let timeline_in = timebase.seconds_of_index(record_in);
                let timeline_out = timebase.seconds_of_index(record_out);
                let length = source_end
                    .checked_sub(&source_start)
                    .ok_or_else(|| invalid("the source ends before it starts"))?;
                let recorded = timeline_out
                    .checked_sub(&timeline_in)
                    .ok_or_else(|| invalid("the record ends before it starts"))?;
                if length != recorded {
                    return Err(invalid(
                        "the record and the source hold different lengths",
                    ));
                }
                let name = match &event.comment {
                    Some(comment) => match comment.strip_prefix(CLIP_NAME_TAG) {
                        Some(name) => plain_label(name.trim()),
                        None => String::new(),
                    },
                    None => String::new(),
                };
                let clip = Clip {
                    name,
                    reel: reel_label(&event.reel),
                    source_in: source_start,
                    source_out: source_end,
                    timeline_in,
                    sequence: event.sequence.clone(),
                    transition: event.transition.clone(),
                };
                timeline.add_clip(slot, clip)?;
            }
        }
        for marker in &self.markers {
            timeline.add_marker(marker.clone());
        }
        Ok(timeline)
    }
}

/// Reads one event line of an edit list.
fn read_event(line: &str, drop_frame: bool) -> Result<EdlEvent, TimelineError> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 8 {
        return Err(malformed(format!(
            "the event line {line:?} does not hold every field"
        )));
    }
    let number: u32 = fields[0]
        .parse()
        .map_err(|_| malformed(format!("the event line {line:?} has no number")))?;
    let reel = fields[1].to_owned();
    let track = fields[2].to_owned();
    let transition = fields[3].to_owned();
    let mut rest = &fields[4..];
    let filler = if rest
        .first()
        .map(|held| !held.contains(':'))
        .unwrap_or(false)
    {
        let held = rest[0].to_owned();
        rest = &rest[1..];
        held
    } else {
        String::new()
    };
    if rest.len() < 4 {
        return Err(malformed(format!(
            "the event line {line:?} does not hold every clock reading"
        )));
    }
    let source_in = Timecode::parse(rest[0])?;
    let source_out = Timecode::parse(rest[1])?;
    let record_in = Timecode::parse(rest[2])?;
    let record_out = Timecode::parse(rest[3])?;
    let _ = drop_frame;
    Ok(EdlEvent {
        number,
        reel,
        track,
        transition,
        filler,
        source_in,
        source_out,
        record_in,
        record_out,
        comment: None,
        sequence: None,
    })
}

/// Reads a marker out of a comment line.
fn read_marker_comment(
    comment: &str,
    timebase: Timebase,
    drop_frame: bool,
) -> Result<Option<Marker>, TimelineError> {
    let rest = match comment.strip_prefix(MARKER_TAG) {
        Some(rest) => rest.trim(),
        None => return Ok(None),
    };
    let (name, tail) = match rest.rsplit_once(" @ ") {
        Some((name, tail)) => (name.trim(), tail.trim()),
        None => {
            return Err(malformed(
                "the comment names a marker without saying where it sits",
            ))
        }
    };
    let mut fields = tail.split_whitespace();
    let reading = fields
        .next()
        .ok_or_else(|| malformed("the comment names a marker without a clock reading"))?;
    let color = match fields.next() {
        Some(text) => MarkerColor::from_text(text)
            .ok_or_else(|| malformed("the comment names a colour that is not a colour"))?,
        None => MarkerColor::White,
    };
    let range = match fields.next() {
        Some(text) => {
            let (start, end) = text
                .split_once("..")
                .ok_or_else(|| malformed("the comment names a span that has no two ends"))?;
            Some((
                parse_rational(start)?,
                parse_rational(end)?,
            ))
        }
        None => None,
    };
    let reading = Timecode::parse(reading)?;
    let position = timebase.seconds_of_index(timebase.index_with(reading, drop_frame)?);
    Ok(Some(Marker {
        name: plain_label(name),
        position,
        range,
        color,
    }))
}

/// A plain label: no path, no control character, nothing that names a place.
fn plain_label(raw: &str) -> String {
    let last = raw
        .rsplit(|held| held == '/' || held == '\\')
        .next()
        .unwrap_or(raw);
    let mut out = String::with_capacity(last.len());
    for held in last.chars() {
        if held.is_control() {
            out.push(' ');
        } else {
            out.push(held);
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        "Timeline".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// A reel name: the letters and digits a list can carry.
fn reel_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for held in raw.chars() {
        if held.is_ascii_alphanumeric() || held == '_' || held == '-' {
            out.push(held.to_ascii_uppercase());
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "REEL".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Writes a number so that reading it back gives the same number.
fn value_text(value: f64) -> String {
    format!("{value}")
}

/// Escapes a value for an attribute.
fn escape_attribute(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for held in text.chars() {
        match held {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

/// Reads a fraction written as `num/den`.
fn parse_rational(text: &str) -> Result<Rational, TimelineError> {
    let (num, den) = match text.split_once('/') {
        Some((num, den)) => (num, den),
        None => (text, "1"),
    };
    let num: i64 = num
        .trim()
        .parse()
        .map_err(|_| malformed(format!("the fraction {text:?} has no numerator")))?;
    let den: i64 = den
        .trim()
        .parse()
        .map_err(|_| malformed(format!("the fraction {text:?} has no denominator")))?;
    Rational::checked_new(num, den)
        .ok_or_else(|| malformed(format!("the fraction {text:?} has no denominator to divide by")))
}

/// An element of a document.
struct XmlNode {
    name: String,
    attributes: Vec<(String, String)>,
    children: Vec<XmlNode>,
}

impl XmlNode {
    fn attribute(&self, name: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    fn require(&self, name: &str) -> Result<&str, TimelineError> {
        self.attribute(name)
            .ok_or_else(|| malformed(format!("the element <{}> carries no {name}", self.name)))
    }
}

/// Reads a document and returns its root element.
fn parse_document(text: &str) -> Result<XmlNode, TimelineError> {
    let characters: Vec<char> = text.chars().collect();
    let mut cursor = 0usize;
    skip_prologue(&characters, &mut cursor)?;
    if cursor >= characters.len() || characters[cursor] != '<' {
        return Err(malformed("the document holds no element"));
    }
    let root = read_element(&characters, &mut cursor)?;
    loop {
        skip_space(&characters, &mut cursor);
        if cursor >= characters.len() {
            break;
        }
        if characters[cursor] == '<' && characters.get(cursor + 1) == Some(&'?') {
            skip_until(&characters, &mut cursor, "?>")?;
            continue;
        }
        if characters[cursor] == '<' && characters.get(cursor + 1) == Some(&'!') {
            skip_until(&characters, &mut cursor, "-->")?;
            continue;
        }
        return Err(malformed("the document holds more than one element"));
    }
    Ok(root)
}

/// Skips the space between the parts of a document.
fn skip_space(characters: &[char], cursor: &mut usize) {
    while *cursor < characters.len() && characters[*cursor].is_whitespace() {
        *cursor += 1;
    }
}

/// Skips the declaration and the comments before the root element.
fn skip_prologue(characters: &[char], cursor: &mut usize) -> Result<(), TimelineError> {
    loop {
        skip_space(characters, cursor);
        if *cursor >= characters.len() {
            return Ok(());
        }
        if characters[*cursor] == '<' && characters.get(*cursor + 1) == Some(&'?') {
            skip_until(characters, cursor, "?>")?;
            continue;
        }
        if characters[*cursor] == '<' && characters.get(*cursor + 1) == Some(&'!') {
            skip_until(characters, cursor, "-->")?;
            continue;
        }
        return Ok(());
    }
}

/// Skips to the end of a marked section.
fn skip_until(characters: &[char], cursor: &mut usize, mark: &str) -> Result<(), TimelineError> {
    let tail: Vec<char> = mark.chars().collect();
    let mut index = *cursor;
    while index + tail.len() <= characters.len() {
        if characters[index..index + tail.len()] == tail[..] {
            *cursor = index + tail.len();
            return Ok(());
        }
        index += 1;
    }
    Err(malformed(format!(
        "the document holds a section that is never closed, waiting for {mark:?}"
    )))
}

/// Reads the name of an element or an attribute.
fn read_name(characters: &[char], cursor: &mut usize) -> Result<String, TimelineError> {
    let start = *cursor;
    while *cursor < characters.len() {
        let held = characters[*cursor];
        if held.is_alphanumeric() || held == '_' || held == '-' || held == ':' || held == '.' {
            *cursor += 1;
        } else {
            break;
        }
    }
    if start == *cursor {
        return Err(malformed("the document holds a name that is not a name"));
    }
    Ok(characters[start..*cursor].iter().collect())
}

/// Reads the value of an attribute.
fn read_attribute_value(
    characters: &[char],
    cursor: &mut usize,
) -> Result<String, TimelineError> {
    let quote = match characters.get(*cursor) {
        Some('"') => '"',
        Some('\'') => '\'',
        _ => return Err(malformed("the document holds a value that is not quoted")),
    };
    *cursor += 1;
    let start = *cursor;
    while *cursor < characters.len() && characters[*cursor] != quote {
        *cursor += 1;
    }
    if *cursor >= characters.len() {
        return Err(malformed("the document holds a value that is never closed"));
    }
    let raw: String = characters[start..*cursor].iter().collect();
    *cursor += 1;
    decode_entities(&raw)
}

/// Reads the parts of a document that stand for other characters.
fn decode_entities(text: &str) -> Result<String, TimelineError> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(found) = rest.find('&') {
        out.push_str(&rest[..found]);
        let tail = &rest[found..];
        let end = tail
            .find(';')
            .ok_or_else(|| malformed("the document holds a part that is never closed"))?;
        let name = &tail[1..end];
        let held = match name {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            other => {
                let number = other
                    .strip_prefix('#')
                    .ok_or_else(|| malformed(format!("the document holds the unknown part {other:?}")))?;
                let code = if let Some(hex) = number.strip_prefix('x').or_else(|| number.strip_prefix('X')) {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    number.parse::<u32>().ok()
                };
                let code = code
                    .ok_or_else(|| malformed(format!("the document holds the unknown part {other:?}")))?;
                char::from_u32(code).ok_or_else(|| {
                    malformed(format!("the document holds the unknown part {other:?}"))
                })?
            }
        };
        out.push(held);
        rest = &tail[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Reads one element and everything inside it.
fn read_element(characters: &[char], cursor: &mut usize) -> Result<XmlNode, TimelineError> {
    if characters.get(*cursor) != Some(&'<') {
        return Err(malformed("the document holds no element"));
    }
    *cursor += 1;
    let name = read_name(characters, cursor)?;
    let mut node = XmlNode {
        name,
        attributes: Vec::new(),
        children: Vec::new(),
    };
    loop {
        skip_space(characters, cursor);
        match characters.get(*cursor) {
            None => return Err(malformed("the element is never closed")),
            Some('/') => {
                *cursor += 1;
                if characters.get(*cursor) != Some(&'>') {
                    return Err(malformed("the element is never closed"));
                }
                *cursor += 1;
                return Ok(node);
            }
            Some('>') => {
                *cursor += 1;
                break;
            }
            Some(_) => {
                let key = read_name(characters, cursor)?;
                skip_space(characters, cursor);
                if characters.get(*cursor) != Some(&'=') {
                    return Err(malformed(format!(
                        "the attribute {key:?} carries no value"
                    )));
                }
                *cursor += 1;
                skip_space(characters, cursor);
                let value = read_attribute_value(characters, cursor)?;
                node.attributes.push((key, value));
            }
        }
    }
    loop {
        skip_space(characters, cursor);
        match characters.get(*cursor) {
            None => return Err(malformed("the element is never closed")),
            Some('<') => match characters.get(*cursor + 1) {
                Some('/') => {
                    *cursor += 2;
                    let close = read_name(characters, cursor)?;
                    skip_space(characters, cursor);
                    if characters.get(*cursor) != Some(&'>') {
                        return Err(malformed("the closing tag is never closed"));
                    }
                    *cursor += 1;
                    if close != node.name {
                        return Err(malformed(format!(
                            "the element <{}> is closed by <{close}>",
                            node.name
                        )));
                    }
                    return Ok(node);
                }
                Some('?') => {
                    skip_until(characters, cursor, "?>")?;
                }
                Some('!') => {
                    skip_until(characters, cursor, "-->")?;
                }
                Some(_) => {
                    let child = read_element(characters, cursor)?;
                    node.children.push(child);
                }
                None => return Err(malformed("the element is never closed")),
            },
            Some(_) => {
                let start = *cursor;
                while *cursor < characters.len() && characters[*cursor] != '<' {
                    *cursor += 1;
                }
                let text: String = characters[start..*cursor].iter().collect();
                if !text.trim().is_empty() {
                    return Err(malformed(format!(
                        "the element <{}> carries text this module does not read",
                        node.name
                    )));
                }
            }
        }
    }
}
