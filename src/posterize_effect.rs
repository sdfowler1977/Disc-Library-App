//! Posterize effect: reduce every colour channel to a number of levels.
//!
//! The engine puts the red, green and blue channel of every pixel onto a
//! fixed ladder of levels, so a photograph reads as flat bands of colour
//! instead of a continuous tone. Alpha is never touched, so a picture that
//! carries alpha keeps it.
//!
//! A dither breaks the banding up. A strength blends the ladder back towards
//! the original picture, so the effect can be dialled in. Keyframes carry the
//! ladder and the strength over time, and an active time range bounds the
//! part of a clip the effect runs in.

use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use serde_json::{json, Map, Value};
use std::time::Instant;

type R<T> = Result<T, String>;

/// The name the operation surface uses.
pub const OPERATION: &str = "posterize_effect";

/// The dithers the posterizer can carry.
pub const DITHER_MODES: &[&str] = &["none", "ordered", "floyd_steinberg"];

/// The curves a keyframe can ease along.
pub const EASING_MODES: &[&str] = &[
    "ease_in_out",
    "linear",
    "ease_in",
    "ease_out",
    "hold",
];

/// The fewest levels a channel may be reduced to.
///
/// Mathematical floor (two-level binary quantization): a uniform quantization
/// ladder spanning `[0, maximum]` has step size `maximum / (levels - 1)`,
/// which requires at least two levels (`levels >= 2`) so the step denominator
/// `levels - 1` is positive. No upper ceiling is enforced, so high-depth
/// sources and arbitrary user-specified level counts above 256 are accepted.
pub const MIN_LEVELS: u32 = 2;

/// The fields one posterize request carries.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "levels",
    "dither",
    "strength",
    "keyframes",
    "start_seconds",
    "end_seconds",
    "workers",
    "bitrate_kbps",
];

/// The ordered dither matrix, eight rows by eight columns, as Bayer values.
const BAYER8: [[f64; 8]; 8] = [
    [0.0, 32.0, 8.0, 40.0, 2.0, 34.0, 10.0, 42.0],
    [48.0, 16.0, 56.0, 24.0, 50.0, 18.0, 58.0, 26.0],
    [12.0, 44.0, 4.0, 36.0, 14.0, 46.0, 6.0, 38.0],
    [60.0, 28.0, 52.0, 20.0, 62.0, 30.0, 54.0, 22.0],
    [3.0, 35.0, 11.0, 43.0, 1.0, 33.0, 9.0, 41.0],
    [51.0, 19.0, 59.0, 27.0, 49.0, 17.0, 57.0, 25.0],
    [15.0, 47.0, 7.0, 39.0, 13.0, 45.0, 5.0, 37.0],
    [63.0, 31.0, 55.0, 23.0, 61.0, 29.0, 53.0, 21.0],
];

/// The dither a posterizer can carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitherMode {
    /// No dither. The ladder shows as flat bands.
    None,
    /// A fixed Bayer threshold before every sample is quantized.
    Ordered,
    /// The quantization residual is diffused into the neighbouring pixels.
    FloydSteinberg,
}

impl DitherMode {
    /// The name the surfaces carry.
    pub fn key(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Ordered => "ordered",
            Self::FloydSteinberg => "floyd_steinberg",
        }
    }

    /// Read a dither by name, ignoring case and surrounding space.
    pub fn parse(text: &str) -> Option<Self> {
        let name = text.trim();
        if name.eq_ignore_ascii_case("none") {
            Some(Self::None)
        } else if name.eq_ignore_ascii_case("ordered") {
            Some(Self::Ordered)
        } else if name.eq_ignore_ascii_case("floyd_steinberg")
            || name.eq_ignore_ascii_case("error_diffusion")
        {
            Some(Self::FloydSteinberg)
        } else {
            None
        }
    }
}

/// The curve a keyframe eases along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Easing {
    /// The value eases in and out of the run.
    EaseInOut,
    /// The value runs in a straight line.
    Linear,
    /// The value eases into the run.
    EaseIn,
    /// The value eases out of the run.
    EaseOut,
    /// The value holds until the run ends.
    Hold,
}

impl Easing {
    /// The name the surfaces carry.
    pub fn key(self) -> &'static str {
        match self {
            Self::EaseInOut => "ease_in_out",
            Self::Linear => "linear",
            Self::EaseIn => "ease_in",
            Self::EaseOut => "ease_out",
            Self::Hold => "hold",
        }
    }

    /// Read a curve by name, ignoring case and surrounding space.
    pub fn parse(text: &str) -> Option<Self> {
        let name = text.trim();
        if name.eq_ignore_ascii_case("ease_in_out") || name.eq_ignore_ascii_case("auto") {
            Some(Self::EaseInOut)
        } else if name.eq_ignore_ascii_case("linear") {
            Some(Self::Linear)
        } else if name.eq_ignore_ascii_case("ease_in") {
            Some(Self::EaseIn)
        } else if name.eq_ignore_ascii_case("ease_out") {
            Some(Self::EaseOut)
        } else if name.eq_ignore_ascii_case("hold") || name.eq_ignore_ascii_case("step") {
            Some(Self::Hold)
        } else {
            None
        }
    }

    /// The share of the run the value has travelled at `progress`.
    fn travel(self, progress: f64) -> f64 {
        match self {
            Self::Linear => progress,
            Self::EaseIn => progress * progress,
            Self::EaseOut => 1.0 - (1.0 - progress) * (1.0 - progress),
            Self::EaseInOut => progress * progress * (3.0 - 2.0 * progress),
            Self::Hold => 0.0,
        }
    }
}

/// One moment of the source timeline the effect changes at.
#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    /// The moment on the source timeline, in milliseconds.
    pub time_ms: u64,
    /// The levels the channel is reduced to from this moment, or none to hold.
    pub levels: Option<u32>,
    /// The blend from this moment, or none to hold.
    pub strength: Option<f64>,
    /// The dither from this moment, or none to hold.
    pub dither: Option<DitherMode>,
    /// The curve the run that ends on this keyframe eases along.
    pub easing: Easing,
}

impl Keyframe {
    /// Read a keyframe from the plain form the surfaces carry.
    pub fn from_json(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("A posterize keyframe must be a JSON object")?;
        let time_ms = object
            .get("time_ms")
            .and_then(Value::as_u64)
            .ok_or("A posterize keyframe needs time_ms in whole milliseconds")?;
        let levels = match object.get("levels") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let levels = value
                    .as_u64()
                    .ok_or_else(|| format!("levels must be a whole number, got {value}"))?;
                let levels = u32::try_from(levels)
                    .map_err(|_| format!("levels carries {levels}, which is out of range"))?;
                if levels < MIN_LEVELS {
                    return Err(format!(
                        "levels must be at least {MIN_LEVELS}, got {levels}"
                    ));
                }
                Some(levels)
            }
        };
        let strength = match object.get("strength") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let strength = value
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| format!("strength must be a number, got {value}"))?;
                if !(0.0..=1.0).contains(&strength) {
                    return Err(format!(
                        "strength stays between 0 and 1, got {strength}"
                    ));
                }
                Some(strength)
            }
        };
        let dither = match object.get("dither") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let name = value
                    .as_str()
                    .ok_or_else(|| format!("dither must be a name, got {value}"))?;
                Some(
                    DitherMode::parse(name).ok_or_else(|| {
                        format!(
                            "dither is one of {}, got {name}",
                            DITHER_MODES.join(", ")
                        )
                    })?,
                )
            }
        };
        let easing = match object.get("easing") {
            None | Some(Value::Null) => Easing::EaseInOut,
            Some(value) => {
                let name = value
                    .as_str()
                    .ok_or_else(|| format!("easing must be a name, got {value}"))?;
                Easing::parse(name).ok_or_else(|| {
                    format!("easing is one of {}, got {name}", EASING_MODES.join(", "))
                })?
            }
        };
        Ok(Keyframe {
            time_ms,
            levels,
            strength,
            dither,
            easing,
        })
    }

    /// The keyframe as the plain form the surfaces carry.
    pub fn to_json(&self) -> Value {
        json!({
            "time_ms": self.time_ms,
            "levels": self.levels,
            "strength": self.strength,
            "dither": self.dither.map(DitherMode::key),
            "easing": self.easing.key(),
        })
    }
}

/// The ladder and blend in force at one moment of the source timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSettings {
    /// The levels each colour channel is reduced to.
    pub levels: u32,
    /// The dither the reduction carries.
    pub dither: DitherMode,
    /// The blend from the original picture towards the ladder.
    pub strength: f64,
}

/// Every bound the posterizer runs on.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The levels each colour channel is reduced to.
    pub levels: u32,
    /// The dither the reduction carries.
    pub dither: DitherMode,
    /// The blend from the original picture towards the ladder.
    pub strength: f64,
    /// The moments the ladder and the blend change at, in time order.
    pub keyframes: Vec<Keyframe>,
    /// The moment the effect starts being active at, in seconds.
    pub start_seconds: f64,
    /// The moment the effect stops being active at, in seconds, or none for
    /// the whole clip.
    pub end_seconds: Option<f64>,
    /// The workers the posterizer runs on. Zero lets the active resource
    /// policy choose.
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            levels: 6,
            dither: DitherMode::None,
            strength: 1.0,
            keyframes: Vec::new(),
            start_seconds: 0.0,
            end_seconds: None,
            workers: 0,
        }
    }
}

impl Settings {
    /// Read the settings a request carries.
    pub fn from_json(request: &Value) -> R<Self> {
        let mut settings = Settings::default();
        if let Some(value) = request.get("levels") {
            let levels = value
                .as_u64()
                .ok_or_else(|| format!("levels must be a whole number, got {value}"))?;
            let levels = u32::try_from(levels)
                .map_err(|_| format!("levels carries {levels}, which is out of range"))?;
            if levels < MIN_LEVELS {
                return Err(format!(
                    "levels must be at least {MIN_LEVELS}, got {levels}"
                ));
            }
            settings.levels = levels;
        }
        if let Some(value) = request.get("dither") {
            let name = value
                .as_str()
                .ok_or_else(|| format!("dither must be a name, got {value}"))?;
            settings.dither = DitherMode::parse(name)
                .ok_or_else(|| format!("dither is one of {}, got {name}", DITHER_MODES.join(", ")))?;
        }
        if let Some(value) = request.get("strength") {
            let strength = value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| format!("strength must be a number, got {value}"))?;
            if !(0.0..=1.0).contains(&strength) {
                return Err(format!("strength stays between 0 and 1, got {strength}"));
            }
            settings.strength = strength;
        }
        if let Some(value) = request.get("keyframes") {
            if value.is_null() {
                settings.keyframes = Vec::new();
            } else {
                let list = value
                    .as_array()
                    .ok_or("The posterize keyframes must be a list")?;
                let mut keyframes = Vec::with_capacity(list.len());
                for item in list {
                    keyframes.push(Keyframe::from_json(item)?);
                }
                keyframes.sort_by_key(|key| key.time_ms);
                settings.keyframes = keyframes;
            }
        }
        if let Some(value) = request.get("start_seconds") {
            let seconds = value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| format!("start_seconds must be a number, got {value}"))?;
            if seconds < 0.0 {
                return Err(format!("start_seconds stays at or after zero, got {seconds}"));
            }
            settings.start_seconds = seconds;
        }
        if let Some(value) = request.get("end_seconds") {
            if value.is_null() {
                settings.end_seconds = None;
            } else {
                let seconds = value
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| format!("end_seconds must be a number, got {value}"))?;
                if seconds < 0.0 {
                    return Err(format!("end_seconds stays at or after zero, got {seconds}"));
                }
                settings.end_seconds = Some(seconds);
            }
        }
        if let Some(value) = request.get("workers") {
            let workers = value
                .as_u64()
                .ok_or_else(|| format!("workers must be a whole number, got {value}"))?;
            settings.workers = usize::try_from(workers)
                .map_err(|_| format!("workers carries {workers}, which is out of range"))?;
        }
        settings.validate()?;
        Ok(settings)
    }

    /// Refuse settings the posterizer cannot run with.
    pub fn validate(&self) -> R<()> {
        if self.levels < MIN_LEVELS {
            return Err(format!(
                "levels must be at least {MIN_LEVELS}, got {}",
                self.levels
            ));
        }
        if !self.strength.is_finite() || !(0.0..=1.0).contains(&self.strength) {
            return Err(format!(
                "strength stays between 0 and 1, got {}",
                self.strength
            ));
        }
        for key in &self.keyframes {
            if let Some(levels) = key.levels {
                if levels < MIN_LEVELS {
                    return Err(format!(
                        "levels must be at least {MIN_LEVELS}, got {levels}"
                    ));
                }
            }
            if let Some(strength) = key.strength {
                if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
                    return Err(format!(
                        "strength stays between 0 and 1, got {strength}"
                    ));
                }
            }
        }
        if self.start_seconds < 0.0 {
            return Err("start_seconds stays at or after zero".into());
        }
        if let Some(end) = self.end_seconds {
            if end < self.start_seconds {
                return Err(format!(
                    "end_seconds ({end}) stays at or after start_seconds ({})",
                    self.start_seconds
                ));
            }
        }
        Ok(())
    }

    /// The ladder and blend in force at a moment of the source timeline.
    ///
    /// A keyframe that leaves a property out holds the value it had before
    /// it. The first keyframe that names a property holds from the start of
    /// the clip, and the run between two keyframes eases along the curve of
    /// the keyframe the run ends on.
    pub fn at(&self, time_ms: u64) -> FrameSettings {
        if self.keyframes.is_empty() {
            return FrameSettings {
                levels: self.levels,
                dither: self.dither,
                strength: self.strength,
            };
        }
        FrameSettings {
            levels: self
                .interpolate(time_ms, f64::from(self.levels), |key| {
                    key.levels.map(f64::from)
                })
                .round()
                .max(f64::from(MIN_LEVELS)) as u32,
            dither: self.step(time_ms, |key| key.dither),
            strength: self.interpolate(time_ms, self.strength, |key| key.strength),
        }
    }

    /// Whether the effect is active at a moment of the source timeline.
    pub fn active_at(&self, time_ms: u64) -> bool {
        let seconds = time_ms as f64 / 1000.0;
        if seconds < self.start_seconds {
            return false;
        }
        match self.end_seconds {
            Some(end) => seconds <= end,
            None => true,
        }
    }

    /// The value a property holds at a moment of the source timeline.
    fn interpolate(&self, time_ms: u64, base: f64, read: impl Fn(&Keyframe) -> Option<f64>) -> f64 {
        let keys: Vec<(&Keyframe, f64)> = self
            .keyframes
            .iter()
            .filter_map(|key| read(key).map(|value| (key, value)))
            .collect();
        if keys.is_empty() {
            return base;
        }
        if time_ms <= keys[0].0.time_ms {
            return keys[0].1;
        }
        let last = keys.len() - 1;
        if time_ms >= keys[last].0.time_ms {
            return keys[last].1;
        }
        let next = keys
            .iter()
            .position(|(key, _)| key.time_ms >= time_ms)
            .unwrap_or(last);
        let (first, from) = keys[next - 1];
        let (second, to) = keys[next];
        let span = second.time_ms.saturating_sub(first.time_ms);
        if span == 0 {
            return to;
        }
        let raw = (time_ms.saturating_sub(first.time_ms)) as f64 / span as f64;
        from + (to - from) * second.easing.travel(raw)
    }

    /// The discrete value a property holds at a moment of the source timeline.
    fn step(&self, time_ms: u64, read: impl Fn(&Keyframe) -> Option<DitherMode>) -> DitherMode {
        let mut value = self.dither;
        for key in &self.keyframes {
            if key.time_ms > time_ms {
                break;
            }
            if let Some(mode) = read(key) {
                value = mode;
            }
        }
        value
    }
}

/// Refuse a request that carries a field the posterizer does not read.
pub fn validate_request_object(fields: &Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !REQUEST_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown {OPERATION} field '{key}'"));
        }
    }
    Ok(())
}

/// Validate persisted `{OPERATION}` saved defaults before writing to or
/// reading from `studio.json`. Every control is checked so turning the effect
/// back on never uncovers invalid saved defaults.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The posterize defaults must be a JSON object")?;
    for field in ["source", "output"] {
        if fields.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    validate_request_object(fields)?;
    let settings = Settings::from_json(input)?;
    settings.validate()
}

/// A band of a picture the posterizer reads and writes in place.
///
/// The rows of a band are the rows of the whole picture from `top` on, so a
/// band can be read on a worker of its own.
pub trait PosterizePlane {
    /// The width of the picture, in pixels.
    fn width(&self) -> usize;
    /// The number of rows in the band.
    fn height(&self) -> usize;
    /// The row of the whole picture the band starts at.
    fn top(&self) -> usize;
    /// The largest value a colour channel can hold.
    fn maximum(&self) -> f64;
    /// Read the colour channels of a pixel, each from zero to the maximum.
    fn read(&self, row: usize, column: usize) -> [f64; 4];
    /// Write the colour channels of a pixel, each from zero to the maximum.
    fn write(&mut self, row: usize, column: usize, channels: [f64; 4]);
}

/// A picture of eight bit red, green, blue and alpha bytes.
struct Bytes<'a> {
    /// The rows of the band.
    rows: Vec<&'a mut [u8]>,
    /// The width of the picture, in pixels.
    width: usize,
    /// The row of the whole picture the band starts at.
    top: usize,
}

impl PosterizePlane for Bytes<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.rows.len()
    }

    fn top(&self) -> usize {
        self.top
    }

    fn maximum(&self) -> f64 {
        255.0
    }

    fn read(&self, row: usize, column: usize) -> [f64; 4] {
        let pixel = &self.rows[row][column * 4..column * 4 + 4];
        [
            f64::from(pixel[0]),
            f64::from(pixel[1]),
            f64::from(pixel[2]),
            f64::from(pixel[3]),
        ]
    }

    fn write(&mut self, row: usize, column: usize, channels: [f64; 4]) {
        let pixel = &mut self.rows[row][column * 4..column * 4 + 4];
        pixel[0] = channels[0].round().clamp(0.0, 255.0) as u8;
        pixel[1] = channels[1].round().clamp(0.0, 255.0) as u8;
        pixel[2] = channels[2].round().clamp(0.0, 255.0) as u8;
        pixel[3] = channels[3].round().clamp(0.0, 255.0) as u8;
    }
}

/// A picture of sixteen bit red, green, blue and alpha samples.
struct Samples<'a> {
    /// The rows of the band.
    rows: Vec<&'a mut [crate::video_filters::Sample16]>,
    /// The width of the picture, in pixels.
    width: usize,
    /// The row of the whole picture the band starts at.
    top: usize,
}

impl PosterizePlane for Samples<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.rows.len()
    }

    fn top(&self) -> usize {
        self.top
    }

    fn maximum(&self) -> f64 {
        65535.0
    }

    fn read(&self, row: usize, column: usize) -> [f64; 4] {
        let pixel = &self.rows[row][column];
        [
            f64::from(pixel.r),
            f64::from(pixel.g),
            f64::from(pixel.b),
            f64::from(pixel.a),
        ]
    }

    fn write(&mut self, row: usize, column: usize, channels: [f64; 4]) {
        let pixel = &mut self.rows[row][column];
        pixel.r = channels[0].round().clamp(0.0, 65535.0) as u16;
        pixel.g = channels[1].round().clamp(0.0, 65535.0) as u16;
        pixel.b = channels[2].round().clamp(0.0, 65535.0) as u16;
        pixel.a = channels[3].round().clamp(0.0, 65535.0) as u16;
    }
}

/// The ladder a channel value falls on.
fn quantize(value: f64, step: f64, maximum: f64) -> f64 {
    if step <= 0.0 {
        return value.clamp(0.0, maximum);
    }
    ((value / step).round() * step).clamp(0.0, maximum)
}

/// The bias an ordered dither gives a pixel before it is quantized.
fn ordered_offset(row: usize, column: usize, step: f64) -> f64 {
    let threshold = BAYER8[row & 7][column & 7];
    ((threshold + 0.5) / 64.0 - 0.5) * step
}

/// The blend from the original value towards the ladder.
fn blend(original: f64, quantized: f64, strength: f64) -> f64 {
    original + strength * (quantized - original)
}

/// Reduce a band of a picture in place, one pixel at a time.
///
/// Every pixel stands on its own here, so the band can be read on a worker
/// of its own.
fn posterize_independent<P: PosterizePlane>(plane: &mut P, frame: FrameSettings) -> u64 {
    let width = plane.width();
    let maximum = plane.maximum();
    let step = maximum / f64::from(frame.levels - 1);
    let top = plane.top();
    let mut changed = 0u64;
    for row in 0..plane.height() {
        for column in 0..width {
            let channels = plane.read(row, column);
            let mut out = channels;
            for channel in 0..3 {
                let offset = match frame.dither {
                    DitherMode::Ordered => ordered_offset(top + row, column, step),
                    _ => 0.0,
                };
                let biased = (channels[channel] + offset).clamp(0.0, maximum);
                let quantized = quantize(biased, step, maximum);
                out[channel] = blend(channels[channel], quantized, frame.strength);
            }
            if out != channels {
                changed += 1;
            }
            plane.write(row, column, out);
        }
    }
    changed
}

/// Reduce a picture in place, diffusing the quantization residual.
///
/// The residual of one pixel reaches the next pixel in the row and the row
/// below, so the whole picture is read in one run.
fn posterize_diffused<P: PosterizePlane>(
    plane: &mut P,
    frame: FrameSettings,
    policy: &BudgetPolicy,
) -> R<u64> {
    let width = plane.width();
    let height = plane.height();
    let maximum = plane.maximum();
    let step = maximum / f64::from(frame.levels - 1);
    let lease_bytes = u64::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(3))
        .and_then(|w| w.checked_mul(std::mem::size_of::<[f64; 4]>() as u64))
        .ok_or("Posterize error buffer byte count overflows")?;
    let mut lease = reserve_dispatch(policy, lease_bytes, None)
        .map_err(|err| format!("Posterize error buffer ({lease_bytes} bytes): {err}"))?;
    let mut vertical = vec![[0.0f64; 4]; width];
    let mut right = vec![[0.0f64; 4]; width];
    let mut below = vec![[0.0f64; 4]; width];
    let mut changed = 0u64;
    for row in 0..height {
        for column in 0..width {
            let channels = plane.read(row, column);
            let mut out = channels;
            for channel in 0..3 {
                let source = (channels[channel] + vertical[column][channel] + right[column][channel])
                    .clamp(0.0, maximum);
                let quantized = quantize(source, step, maximum);
                out[channel] = blend(channels[channel], quantized, frame.strength);
                let residual = source - out[channel];
                if column + 1 < width {
                    right[column + 1][channel] += residual * (7.0 / 16.0);
                }
                if row + 1 < height {
                    if column > 0 {
                        below[column - 1][channel] += residual * (3.0 / 16.0);
                    }
                    below[column][channel] += residual * (5.0 / 16.0);
                    if column + 1 < width {
                        below[column + 1][channel] += residual * (1.0 / 16.0);
                    }
                }
            }
            if out != channels {
                changed += 1;
            }
            plane.write(row, column, out);
        }
        std::mem::swap(&mut vertical, &mut below);
        for slot in below.iter_mut() {
            *slot = [0.0; 4];
        }
        for slot in right.iter_mut() {
            *slot = [0.0; 4];
        }
    }
    lease
        .resize(policy, 0)
        .map_err(|err| format!("Posterize error buffer: {err}"))?;
    Ok(changed)
}

/// How many workers a posterizer run may use.
pub fn effective_workers(requested: usize, policy: &BudgetPolicy) -> usize {
    let workers = if requested == 0 {
        crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
    } else {
        requested
    };
    workers.max(1)
}

/// The rows of every band a picture is read in.
fn band_plan(height: usize, workers: usize) -> Vec<usize> {
    if height == 0 {
        return Vec::new();
    }
    let bands = workers.max(1).min(height);
    let base = height / bands;
    let extra = height % bands;
    (0..bands)
        .map(|index| base + usize::from(index < extra))
        .collect()
}

/// What the posterizer measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The frames the posterizer ran on.
    pub frames: u64,
    /// The frames the effect was active in.
    pub active_frames: u64,
    /// The pixels the posterizer read.
    pub pixels: u64,
    /// The pixels the posterizer changed.
    pub changed_pixels: u64,
    /// The workers the posterizer ran on.
    pub workers: usize,
    /// The time the posterizer took, in milliseconds.
    pub elapsed_ms: u64,
}

impl Report {
    /// Merge the measurements of one frame into the run.
    pub fn merge(&mut self, other: &Report) {
        self.frames += other.frames;
        self.active_frames += other.active_frames;
        self.pixels += other.pixels;
        self.changed_pixels += other.changed_pixels;
        self.workers = self.workers.max(other.workers);
        self.elapsed_ms = self.elapsed_ms.max(other.elapsed_ms);
    }

    /// The measurements as the plain form the surfaces carry.
    pub fn to_json(&self, settings: &Settings) -> Value {
        json!({
            "levels": settings.levels,
            "dither": settings.dither.key(),
            "strength": settings.strength,
            "keyframes": settings
                .keyframes
                .iter()
                .map(Keyframe::to_json)
                .collect::<Vec<Value>>(),
            "frames": self.frames,
            "active_frames": self.active_frames,
            "pixels": self.pixels,
            "changed_pixels": self.changed_pixels,
            "workers": self.workers,
            "elapsed_ms": self.elapsed_ms,
        })
    }
}

/// Reduce a picture of eight bit pixels in place.
///
/// The picture is read in bands on several workers at once. A dither that
/// diffuses its residual from one pixel to the next cannot be split, so it
/// runs on one worker.
pub fn posterize_bytes(
    data: &mut [u8],
    width: usize,
    height: usize,
    frame: FrameSettings,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<Report> {
    if frame.levels < MIN_LEVELS {
        return Err(format!(
            "levels must be at least {MIN_LEVELS}, got {}",
            frame.levels
        ));
    }
    let started = Instant::now();
    let mut report = Report::default();
    if width == 0 || height == 0 {
        report.elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        return Ok(report);
    }
    let pixels = u64::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(height as u64))
        .ok_or("Picture pixel count overflows")?;
    report.pixels = pixels;
    report.frames = 1;
    report.active_frames = 1;
    if frame.dither == DitherMode::FloydSteinberg {
        let row_bytes = width.checked_mul(4).ok_or("Picture row byte count overflows")?;
        let rows: Vec<&mut [u8]> = data.chunks_mut(row_bytes).collect();
        let mut plane = Bytes {
            rows,
            width,
            top: 0,
        };
        report.changed_pixels = posterize_diffused(&mut plane, frame, policy)?;
        report.workers = 1;
    } else {
        let row_bytes = width.checked_mul(4).ok_or("Picture row byte count overflows")?;
        let mut rows: Vec<&mut [u8]> = data.chunks_mut(row_bytes).collect();
        let plan = band_plan(height, workers);
        let mut bands: Vec<(Vec<&mut [u8]>, usize)> = Vec::with_capacity(plan.len());
        let mut top = 0usize;
        for count in &plan {
            let band: Vec<&mut [u8]> = rows.drain(..*count).collect();
            bands.push((band, top));
            top += count;
        }
        let mut changed = 0u64;
        let mut worker_error: Option<String> = None;
        let mut spawned = 0usize;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(bands.len());
            for (index, (band, top)) in bands.into_iter().enumerate() {
                let band_width = width;
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut plane = Bytes {
                        rows: band,
                        width: band_width,
                        top,
                    };
                    posterize_independent(&mut plane, frame)
                }) {
                    Ok(handle) => {
                        spawned += 1;
                        handles.push((index, handle));
                    }
                    Err(err) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Posterize worker band {} could not start: {err}",
                                index + 1
                            ));
                        }
                        break;
                    }
                }
            }
            for (index, handle) in handles {
                match handle.join() {
                    Ok(band_changed) => changed += band_changed,
                    Err(payload) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Posterize worker band {} panicked: {}",
                                index + 1,
                                panic_message(payload.as_ref())
                            ));
                        }
                    }
                }
            }
        });
        if let Some(error) = worker_error {
            return Err(error);
        }
        report.changed_pixels = changed;
        report.workers = spawned.max(1);
    }
    report.elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    Ok(report)
}

/// Reduce a picture of sixteen bit samples in place.
pub fn posterize_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    frame: FrameSettings,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<Report> {
    if frame.levels < MIN_LEVELS {
        return Err(format!(
            "levels must be at least {MIN_LEVELS}, got {}",
            frame.levels
        ));
    }
    let started = Instant::now();
    let mut report = Report::default();
    if width == 0 || height == 0 {
        report.elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        return Ok(report);
    }
    let pixels = u64::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(height as u64))
        .ok_or("Picture pixel count overflows")?;
    report.pixels = pixels;
    report.frames = 1;
    report.active_frames = 1;
    if frame.dither == DitherMode::FloydSteinberg {
        let rows: Vec<&mut [crate::video_filters::Sample16]> = samples.chunks_mut(width).collect();
        let mut plane = Samples {
            rows,
            width,
            top: 0,
        };
        report.changed_pixels = posterize_diffused(&mut plane, frame, policy)?;
        report.workers = 1;
    } else {
        let mut rows: Vec<&mut [crate::video_filters::Sample16]> =
            samples.chunks_mut(width).collect();
        let plan = band_plan(height, workers);
        let mut bands: Vec<(Vec<&mut [crate::video_filters::Sample16]>, usize)> =
            Vec::with_capacity(plan.len());
        let mut top = 0usize;
        for count in &plan {
            let band: Vec<&mut [crate::video_filters::Sample16]> = rows.drain(..*count).collect();
            bands.push((band, top));
            top += count;
        }
        let mut changed = 0u64;
        let mut worker_error: Option<String> = None;
        let mut spawned = 0usize;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(bands.len());
            for (index, (band, top)) in bands.into_iter().enumerate() {
                let band_width = width;
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut plane = Samples {
                        rows: band,
                        width: band_width,
                        top,
                    };
                    posterize_independent(&mut plane, frame)
                }) {
                    Ok(handle) => {
                        spawned += 1;
                        handles.push((index, handle));
                    }
                    Err(err) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Posterize worker band {} could not start: {err}",
                                index + 1
                            ));
                        }
                        break;
                    }
                }
            }
            for (index, handle) in handles {
                match handle.join() {
                    Ok(band_changed) => changed += band_changed,
                    Err(payload) => {
                        if worker_error.is_none() {
                            worker_error = Some(format!(
                                "Posterize worker band {} panicked: {}",
                                index + 1,
                                panic_message(payload.as_ref())
                            ));
                        }
                    }
                }
            }
        });
        if let Some(error) = worker_error {
            return Err(error);
        }
        report.changed_pixels = changed;
        report.workers = spawned.max(1);
    }
    report.elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    Ok(report)
}

/// Reduce a clip of eight bit frames in place.
///
/// The frames of a clip stand on their own, so they are reduced on several
/// workers at once.
pub fn posterize_clip(
    frames: &mut [Vec<u8>],
    width: usize,
    height: usize,
    fps: f64,
    settings: &Settings,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<Report> {
    let started = Instant::now();
    let mut report = Report::default();
    if frames.is_empty() || width == 0 || height == 0 {
        report.elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        return Ok(report);
    }
    let workers = effective_workers(workers, policy).min(frames.len()).max(1);
    let chunk = frames.len().div_ceil(workers).max(1);
    let mut worker_error: Option<String> = None;
    let mut spawned = 0usize;
    let mut totals: Vec<Report> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (index, batch) in frames.chunks_mut(chunk).enumerate() {
            let start = index * chunk;
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                let mut batch_report = Report::default();
                for (offset, frame) in batch.iter_mut().enumerate() {
                    let number = (start + offset) as u64;
                    let time_ms = if fps > 0.0 {
                        (number as f64 * 1000.0 / fps).round() as u64
                    } else {
                        0
                    };
                    let frame_settings = settings.at(time_ms);
                    if !settings.active_at(time_ms) {
                        batch_report.frames += 1;
                        continue;
                    }
                    let measured = posterize_bytes(
                        frame,
                        width,
                        height,
                        frame_settings,
                        1,
                        policy,
                    )?;
                    batch_report.frames += 1;
                    batch_report.active_frames += 1;
                    batch_report.pixels += measured.pixels;
                    batch_report.changed_pixels += measured.changed_pixels;
                    batch_report.workers = batch_report.workers.max(measured.workers);
                    batch_report.elapsed_ms = batch_report.elapsed_ms.max(measured.elapsed_ms);
                }
                Ok::<_, String>(batch_report)
            }) {
                Ok(handle) => {
                    spawned += 1;
                    handles.push(handle);
                }
                Err(err) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Posterize clip worker {} could not start: {err}",
                            index + 1
                        ));
                    }
                    break;
                }
            }
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok(batch_report)) => totals.push(batch_report),
                Ok(Err(err)) => {
                    worker_error.get_or_insert(err);
                }
                Err(payload) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Posterize clip worker panicked: {}",
                            panic_message(payload.as_ref())
                        ));
                    }
                }
            }
        }
    });
    if let Some(error) = worker_error {
        return Err(error);
    }
    for batch_report in totals {
        report.merge(&batch_report);
    }
    report.workers = spawned.max(1);
    report.elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    Ok(report)
}

/// Extract a readable message from a panicked worker payload.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        (*msg).to_owned()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "worker thread aborted unexpectedly".to_owned()
    }
}

/// The picture the live preview carries: the source as it was and the source
/// as the effect leaves it.
pub struct Preview {
    /// The width of the picture, in pixels.
    pub width: usize,
    /// The height of the picture, in pixels.
    pub height: usize,
    /// The source pixels, red, green, blue and alpha each.
    pub before: Vec<u8>,
    /// The reduced pixels, red, green, blue and alpha each.
    pub after: Vec<u8>,
    /// Moves to the canvas along with the pixels.
    pub(crate) _lease: DispatchLease,
}

/// Read the first frame of a source and reduce it, for the live preview of the
/// operation panel.
pub fn preview(request: &Value) -> R<Preview> {
    let settings = Settings::from_json(request)?;
    let source = request
        .get("source")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The posterize preview needs a source picture")?;
    let policy = crate::memory_budget::shared_system_policy();
    let decoded = crate::color_scopes::read_source(
        std::path::Path::new(source),
        crate::color_scopes::VideoSelection::Default,
        false,
    )?;
    let (width, height) = (decoded.frame.width, decoded.frame.height);
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let rgba_bytes = count.checked_mul(4).ok_or("Posterize preview byte count overflows")?;
    let plane_bytes = crate::color_scopes::frame_resident_bytes(&decoded.frame);
    let lease = reserve_dispatch(&policy, plane_bytes, None)
        .map_err(|err| format!("Posterize preview source planes: {err}"))?;
    let frame = decoded.frame;
    let mut before = Vec::new();
    before
        .try_reserve_exact(rgba_bytes)
        .map_err(|_| "Posterize preview could not allocate the picture")?;
    let (red, green, blue) = frame.display_rgb();
    for index in 0..count {
        let alpha = frame
            .alpha
            .as_ref()
            .map_or(255, |plane| ((u32::from(plane[index]) + 128) / 257) as u8);
        before.extend_from_slice(&[red[index], green[index], blue[index], alpha]);
    }
    let mut after = before.clone();
    // The preview shows the first frame of the source. A clip whose range
    // starts after that frame leaves the frame untouched when it runs, so
    // the preview leaves it untouched as well. A still carries no timeline,
    // so the effect is always applied to it.
    if crate::color_scopes::is_still_source(std::path::Path::new(source)) || settings.active_at(0) {
        let frame_settings = settings.at(0);
        posterize_bytes(
            &mut after,
            width,
            height,
            frame_settings,
            effective_workers(settings.workers, &policy),
            &policy,
        )?;
    }
    Ok(Preview {
        width,
        height,
        before,
        after,
        _lease: lease,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat picture of one colour.
    fn flat(width: usize, height: usize, colour: [u8; 4]) -> Vec<u8> {
        let mut data = Vec::with_capacity(width * height * 4);
        for _ in 0..width * height {
            data.extend_from_slice(&colour);
        }
        data
    }

    #[test]
    fn a_two_level_ladder_puts_a_picture_on_its_two_steps() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 2,
            dither: DitherMode::None,
            strength: 1.0,
        };
        let mut data = flat(2, 1, [200, 100, 50, 255]);
        posterize_bytes(&mut data, 2, 1, frame, 1, &policy).unwrap();
        assert_eq!(data[0], 255, "a tone above half falls on the top step");
        assert_eq!(data[1], 0, "a tone below half falls on the bottom step");
        assert_eq!(data[2], 0, "a tone below half falls on the bottom step");
        assert_eq!(data[3], 255, "alpha is never touched");
        assert_eq!(data[7], 255, "alpha is never touched");
    }

    #[test]
    fn a_strength_blends_the_picture_back_towards_the_original() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 2,
            dither: DitherMode::None,
            strength: 0.5,
        };
        let mut data = flat(1, 1, [100, 100, 100, 255]);
        posterize_bytes(&mut data, 1, 1, frame, 1, &policy).unwrap();
        let value = f64::from(data[0]);
        assert!((value - 50.0).abs() < 1.5, "half strength halves the move, got {value}");
    }

    #[test]
    fn a_full_strength_picture_is_untouched() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 2,
            dither: DitherMode::None,
            strength: 0.0,
        };
        let mut data = flat(2, 2, [17, 200, 99, 128]);
        let before = data.clone();
        posterize_bytes(&mut data, 2, 2, frame, 1, &policy).unwrap();
        assert_eq!(data, before, "a strength of zero leaves the picture alone");
    }

    #[test]
    fn an_ordered_dither_spreads_a_flat_picture_over_two_steps() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 2,
            dither: DitherMode::Ordered,
            strength: 1.0,
        };
        let mut data = flat(8, 8, [128, 128, 128, 255]);
        posterize_bytes(&mut data, 8, 8, frame, 1, &policy).unwrap();
        let steps: Vec<u8> = data.chunks_exact(4).map(|pixel| pixel[0]).collect();
        assert!(
            steps.contains(&0) && steps.contains(&255),
            "the ordered dither spreads the flat picture over both steps"
        );
    }

    #[test]
    fn the_floyd_steinberg_dither_keeps_the_mean_of_the_picture() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 4,
            dither: DitherMode::FloydSteinberg,
            strength: 1.0,
        };
        let mut data = Vec::new();
        for index in 0..(64 * 64) {
            data.extend_from_slice(&[(index % 251) as u8, (index % 253) as u8, 90, 255]);
        }
        let before: u64 = data.chunks_exact(4).map(|pixel| u64::from(pixel[0])).sum();
        posterize_bytes(&mut data, 64, 64, frame, 1, &policy).unwrap();
        let after: u64 = data.chunks_exact(4).map(|pixel| u64::from(pixel[0])).sum();
        let drift = (after as f64 - before as f64).abs() / before as f64;
        assert!(drift < 0.02, "the diffused picture keeps its mean, drifted {drift}");
    }

    #[test]
    fn a_band_split_gives_the_same_picture_as_one_worker() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 5,
            dither: DitherMode::Ordered,
            strength: 1.0,
        };
        let mut data = Vec::new();
        for index in 0..(32 * 32) {
            data.extend_from_slice(&[(index % 256) as u8, 128, 64, 255]);
        }
        let mut one = data.clone();
        posterize_bytes(&mut one, 32, 32, frame, 1, &policy).unwrap();
        let mut many = data;
        posterize_bytes(&mut many, 32, 32, frame, 4, &policy).unwrap();
        assert_eq!(one, many, "the bands of a picture agree on every pixel");
    }

    #[test]
    fn a_keyframe_carries_the_ladder_over_time() {
        let settings = Settings {
            levels: 6,
            dither: DitherMode::None,
            strength: 1.0,
            keyframes: vec![
                Keyframe {
                    time_ms: 0,
                    levels: Some(2),
                    strength: None,
                    dither: None,
                    easing: Easing::Linear,
                },
                Keyframe {
                    time_ms: 1000,
                    levels: Some(8),
                    strength: None,
                    dither: None,
                    easing: Easing::Linear,
                },
            ],
            ..Settings::default()
        };
        assert_eq!(settings.at(0).levels, 2);
        assert_eq!(settings.at(500).levels, 5, "the ladder runs between the keyframes");
        assert_eq!(settings.at(1000).levels, 8);
        assert_eq!(settings.at(5000).levels, 8, "the last keyframe holds");
    }

    #[test]
    fn a_keyframe_that_leaves_a_property_out_holds_it() {
        let settings = Settings {
            strength: 0.25,
            keyframes: vec![Keyframe {
                time_ms: 1000,
                levels: Some(4),
                strength: None,
                dither: None,
                easing: Easing::Linear,
            }],
            ..Settings::default()
        };
        assert_eq!(settings.at(5000).strength, 0.25, "the strength holds");
        assert_eq!(settings.at(5000).levels, 4, "the ladder changed");
    }

    #[test]
    fn a_keyframe_steps_the_dither_at_its_moment() {
        let settings = Settings {
            keyframes: vec![Keyframe {
                time_ms: 1000,
                levels: None,
                strength: None,
                dither: Some(DitherMode::Ordered),
                easing: Easing::Linear,
            }],
            ..Settings::default()
        };
        assert_eq!(settings.at(999).dither, DitherMode::None);
        assert_eq!(settings.at(1000).dither, DitherMode::Ordered);
    }

    #[test]
    fn the_active_range_bounds_the_effect() {
        let settings = Settings {
            start_seconds: 1.0,
            end_seconds: Some(2.0),
            ..Settings::default()
        };
        assert!(!settings.active_at(999));
        assert!(settings.active_at(1000));
        assert!(settings.active_at(2000));
        assert!(!settings.active_at(2001));
    }

    #[test]
    fn a_request_carries_only_the_fields_the_posterizer_reads() {
        let fields = serde_json::Map::from_iter([(
            "levels".to_owned(),
            json!(4),
        )]);
        validate_request_object(&fields).unwrap();
        let fields = serde_json::Map::from_iter([(
            "cell_size".to_owned(),
            json!(4),
        )]);
        assert!(validate_request_object(&fields).is_err());
    }

    #[test]
    fn the_defaults_refuse_a_source_and_an_output() {
        assert!(validate_defaults(&json!({"source": "a.png"})).is_err());
        assert!(validate_defaults(&json!({"output": "b.png"})).is_err());
        assert!(validate_defaults(&json!({"levels": 8})).is_ok());
        assert!(validate_defaults(&json!({"levels": 1})).is_err());
    }

    #[test]
    fn the_dither_names_are_read_by_the_surfaces() {
        for name in DITHER_MODES {
            let mode = DitherMode::parse(name).expect("every published dither parses");
            assert_eq!(mode.key(), *name);
        }
        assert_eq!(
            DitherMode::parse("FLOYD_STEINBERG"),
            Some(DitherMode::FloydSteinberg)
        );
        assert_eq!(DitherMode::parse("nonsense"), None);
    }

    #[test]
    fn the_preview_shows_the_picture_before_and_after_the_effect() {
        let dir = std::env::temp_dir().join(format!(
            "posterize-effect-preview-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|span| span.as_nanos())
                .unwrap_or_default()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("picture.png");
        let tones = [0u8, 64, 128, 192, 255, 32, 96, 160];
        let mut rgba = Vec::with_capacity(tones.len() * 4);
        for tone in tones {
            rgba.extend_from_slice(&[tone, tone, tone, 255]);
        }
        let png = crate::color_scopes::encode_rgba8_png(4, 2, &rgba).unwrap();
        std::fs::write(&source, &png).unwrap();

        let request = json!({
            "source": source.to_string_lossy(),
            "levels": 2,
            "dither": "none",
        });
        let preview = preview(&request).unwrap();
        assert_eq!(preview.width, 4);
        assert_eq!(preview.height, 2);
        assert_eq!(preview.before.len(), 4 * 2 * 4);
        assert_eq!(preview.after.len(), 4 * 2 * 4);
        assert_eq!(
            &preview.before[..4],
            &[0, 0, 0, 255],
            "the picture before is the picture as it was read"
        );
        assert_ne!(
            preview.before, preview.after,
            "the preview shows the effect on the picture"
        );
        for index in (0..preview.after.len()).step_by(4) {
            assert!(
                preview.after[index] == 0 || preview.after[index] == 255,
                "the picture after is on the two step ladder"
            );
            assert_eq!(preview.after[index + 3], 255, "alpha is never touched");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn levels_above_256_are_accepted_in_settings_keyframes_and_defaults() {
        let parsed = Settings::from_json(&json!({"levels": 257})).unwrap();
        assert_eq!(parsed.levels, 257);

        let keyframed = Settings::from_json(&json!({
            "levels": 1024,
            "keyframes": [
                {"time_ms": 0, "levels": 512, "easing": "linear"},
                {"time_ms": 1000, "levels": 4096, "easing": "linear"}
            ]
        }))
        .unwrap();
        assert_eq!(keyframed.at(0).levels, 512);
        assert_eq!(keyframed.at(500).levels, 2304);
        assert_eq!(keyframed.at(1000).levels, 4096);

        let max_u32 = Settings::from_json(&json!({"levels": u32::MAX})).unwrap();
        assert_eq!(max_u32.levels, u32::MAX);

        validate_defaults(&json!({"levels": 1024})).unwrap();
        assert!(Settings::from_json(&json!({"levels": 0})).is_err());
        assert!(Settings::from_json(&json!({"levels": 1})).is_err());
        assert!(Settings::from_json(&json!({
            "keyframes": [{"time_ms": 0, "levels": 1}]
        }))
        .is_err());
    }

    #[test]
    fn high_depth_samples_posterize_above_256_levels() {
        let policy = crate::memory_budget::shared_system_policy();
        let mut samples = vec![
            crate::video_filters::Sample16 {
                r: 0,
                g: 64,
                b: 32768,
                a: 12345,
            },
            crate::video_filters::Sample16 {
                r: 65535,
                g: 1000,
                b: 50000,
                a: 54321,
            },
        ];
        let frame = FrameSettings {
            levels: 512,
            dither: DitherMode::None,
            strength: 1.0,
        };
        let report = posterize_samples(&mut samples, 2, 1, frame, 1, &policy).unwrap();
        assert_eq!(report.frames, 1);
        assert_eq!(report.pixels, 2);
        assert_eq!(samples[0].a, 12345, "alpha is never touched");
        assert_eq!(samples[1].a, 54321, "alpha is never touched");
        assert_eq!(samples[0].r, 0);
        assert_eq!(samples[1].r, 65535);
        let step: f64 = 65535.0 / 511.0;
        let expected_g0 = ((64.0_f64 / step).round() * step).round() as u16;
        let expected_b0 = ((32768.0_f64 / step).round() * step).round() as u16;
        assert_eq!(samples[0].g, expected_g0);
        assert_eq!(samples[0].b, expected_b0);

        let mut identity = vec![crate::video_filters::Sample16 {
            r: 123,
            g: 4567,
            b: 65000,
            a: 40000,
        }];
        let full = FrameSettings {
            levels: 65536,
            dither: DitherMode::None,
            strength: 1.0,
        };
        let full_report = posterize_samples(&mut identity, 1, 1, full, 1, &policy).unwrap();
        assert_eq!(full_report.changed_pixels, 0);
        assert_eq!(identity[0].r, 123);
        assert_eq!(identity[0].g, 4567);
        assert_eq!(identity[0].b, 65000);
        assert_eq!(identity[0].a, 40000);
    }

    #[test]
    fn eight_bit_bytes_accept_levels_above_256_across_dither_modes() {
        let policy = crate::memory_budget::shared_system_policy();
        for dither in [DitherMode::None, DitherMode::Ordered, DitherMode::FloydSteinberg] {
            for levels in [257u32, 1024, 65536] {
                let mut data = flat(4, 2, [73, 149, 211, 200]);
                let frame = FrameSettings {
                    levels,
                    dither,
                    strength: 1.0,
                };
                posterize_bytes(&mut data, 4, 2, frame, 2, &policy).unwrap();
                for pixel in data.chunks_exact(4) {
                    assert_eq!(pixel[3], 200, "alpha is never touched");
                }
            }
        }
    }

    /// A gradient picture whose tones a two-level ladder cannot leave whole.
    fn gradient_still(path: &std::path::Path) {
        let mut data = b"P6\n64 16\n255\n".to_vec();
        for y in 0..16u8 {
            for x in 0..64u8 {
                data.extend_from_slice(&[x * 4, y * 16, 128]);
            }
        }
        std::fs::write(path, data).unwrap();
    }

    /// A still carries no timeline, so the first-frame preview reduces it in
    /// full even when a time range that belongs to clips is present. The
    /// clip half of this fix - a range that starts after the first frame
    /// leaves that frame untouched - is pinned in the engine command line
    /// tests, where a real encoded clip can be built and decoded.
    #[test]
    fn the_preview_reduces_a_still_in_full_even_with_a_range() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("posterize-preview-still");
        let still = data.path.join("still.ppm");
        gradient_still(&still);
        let preview = preview(&json!({
            "source": still,
            "levels": 2,
            "dither": "none",
            "start_seconds": 1.0,
            "end_seconds": 2.0
        }))
        .expect("the preview reads the still");
        assert_ne!(
            preview.before, preview.after,
            "a still is reduced in full regardless of any range"
        );
    }
}
