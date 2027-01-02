//! Directional emboss and relief.
//!
//! A picture is read as a surface whose height is its luminance. A light
//! stands at a chosen azimuth and casts that surface into relief: the slope
//! of the height along the light decides how bright, or how dark, every
//! point of the picture becomes.
//!
//! Six controls shape the relief. The angle is the azimuth of the light,
//! measured clockwise from the top of the picture. The depth is the height
//! of the surface: a depth of zero leaves a flat sheet behind, and the relief
//! of a flat sheet is a plain mid tone. The strength is the amount of relief
//! the light casts. The contrast is the separation between the lit side of a
//! slope and the shadowed side. The blend is the share of the relief that is
//! mixed over the source, so a blend of zero hands the source back
//! untouched. The grey scale choice takes the colour out of the relief.
//!
//! A clip may carry keyframes, which move the controls over the length of
//! the clip, and a time range, which bounds the stretch of the clip the
//! relief acts inside. A picture outside the range is handed on unchanged.
//!
//! The relief is computed on the CPU only, over as many cores as the host
//! offers.

use crate::color_scopes::Frame;
use crate::disc::R;
use crate::footage::{PrecisionFrame, PrecisionHeader, PrecisionVideoReader};
use crate::memory_budget::DispatchLease;
use disc_library::time_remap::YuvPicture;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The name the operation answers to on the command line and the served
/// surface.
pub const OPERATION: &str = "emboss_effect";

/// The azimuth of the light when the request names none, in degrees
/// clockwise from the top of the picture.
pub const DEFAULT_ANGLE: f64 = 135.0;
/// The amount of relief when the request names none, as a percentage.
pub const DEFAULT_STRENGTH: f64 = 50.0;
/// The height of the surface when the request names none, as a percentage.
pub const DEFAULT_DEPTH: f64 = 50.0;
/// The contrast of the relief when the request names none, as a percentage.
pub const DEFAULT_CONTRAST: f64 = 50.0;
/// The share of the relief that is mixed over the source when the request
/// names none, as a percentage.
pub const DEFAULT_BLEND: f64 = 100.0;

/// The fields a request may carry.
const FIELDS: [&str; 13] = [
    "source",
    "output",
    "angle",
    "strength",
    "depth",
    "contrast",
    "blend",
    "grayscale",
    "keyframes",
    "time_range_start",
    "time_range_end",
    "workers",
    "bitrate_kbps",
];

/// The fields a saved default may carry. A saved default never names a file.
const DEFAULT_FIELDS: [&str; 11] = [
    "angle",
    "strength",
    "depth",
    "contrast",
    "blend",
    "grayscale",
    "keyframes",
    "time_range_start",
    "time_range_end",
    "workers",
    "bitrate_kbps",
];

/// The tonal window the relief is measured inside.
///
/// A picture carries its tones between a dark end and a bright end. The
/// relief is measured against that window, so the same controls cast the
/// same relief whether the picture is a full-range still or a studio-range
/// clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    /// The tone the relief is centred on.
    pub mid: f64,
    /// The distance between the dark and bright ends.
    pub span: f64,
}

impl Window {
    /// The window of a picture whose samples run from 0 to 255.
    pub const FULL: Window = Window {
        mid: 127.5,
        span: 255.0,
    };
    /// The window of a studio-range picture whose luma runs from 16 to 235.
    pub const STUDIO: Window = Window {
        mid: 125.5,
        span: 219.0,
    };

    fn for_depth(depth: u8, full_range: bool) -> Self {
        if full_range && depth == 8 {
            Self::FULL
        } else if full_range {
            let span = f64::from((1u32 << depth) - 1);
            Self {
                mid: span / 2.0,
                span,
            }
        } else {
            let scale = f64::from(1u32 << (depth - 8));
            Self {
                mid: Self::STUDIO.mid * scale,
                span: Self::STUDIO.span * scale,
            }
        }
    }
}

/// The controls that shape the relief.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The azimuth of the light, in degrees clockwise from the top of the
    /// picture.
    pub angle: f64,
    /// The amount of relief the light casts, as a percentage.
    pub strength: f64,
    /// The height of the surface, as a percentage.
    pub depth: f64,
    /// The separation between the lit side of a slope and the shadowed side,
    /// as a percentage.
    pub contrast: f64,
    /// The share of the relief that is mixed over the source, as a
    /// percentage.
    pub blend: f64,
    /// Whether the picture loses its colour.
    pub grayscale: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            angle: DEFAULT_ANGLE,
            strength: DEFAULT_STRENGTH,
            depth: DEFAULT_DEPTH,
            contrast: DEFAULT_CONTRAST,
            blend: DEFAULT_BLEND,
            grayscale: false,
        }
    }
}

impl Settings {
    /// The controls as a document, for the receipt of the operation.
    pub fn to_json(&self) -> Value {
        json!({
            "angle": self.angle,
            "strength": self.strength,
            "depth": self.depth,
            "contrast": self.contrast,
            "blend": self.blend,
            "grayscale": self.grayscale,
        })
    }
}

/// One moment where the controls of the relief change.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keyframe {
    /// The moment, in seconds from the start of the clip.
    pub time: f64,
    /// The azimuth of the light at that moment, when it is named.
    pub angle: Option<f64>,
    /// The amount of relief at that moment, when it is named.
    pub strength: Option<f64>,
    /// The height of the surface at that moment, when it is named.
    pub depth: Option<f64>,
    /// The contrast at that moment, when it is named.
    pub contrast: Option<f64>,
    /// The blend at that moment, when it is named.
    pub blend: Option<f64>,
    /// Whether the picture loses its colour at that moment, when it is named.
    pub grayscale: Option<bool>,
}

/// The stretch of a clip the relief acts inside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeRange {
    /// The first moment the relief acts, in seconds.
    pub start: f64,
    /// The last moment the relief acts, in seconds.
    pub end: f64,
}

/// The whole relief one request asks for.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    /// The controls in force before any keyframe.
    pub base: Settings,
    /// The moments the controls change.
    pub keyframes: Vec<Keyframe>,
    /// The stretch of the clip the relief acts inside, when it is bounded.
    pub time_range: Option<TimeRange>,
}

impl Request {
    /// The controls in force at the given moment, and whether the relief
    /// acts there at all.
    ///
    /// A moment outside the time range carries no relief: the picture there
    /// is handed on unchanged.
    pub fn at(&self, time: f64) -> Option<Settings> {
        if let Some(range) = self.time_range {
            if time < range.start || time > range.end {
                return None;
            }
        }
        Some(self.settings_at(time))
    }

    /// The controls in force at the given moment.
    pub fn settings_at(&self, time: f64) -> Settings {
        let mut settings = self.base;
        settings.angle = interpolate(
            self.base.angle,
            &points(&self.keyframes, |key| key.angle),
            time,
        );
        settings.strength = interpolate(
            self.base.strength,
            &points(&self.keyframes, |key| key.strength),
            time,
        );
        settings.depth = interpolate(
            self.base.depth,
            &points(&self.keyframes, |key| key.depth),
            time,
        );
        settings.contrast = interpolate(
            self.base.contrast,
            &points(&self.keyframes, |key| key.contrast),
            time,
        );
        settings.blend = interpolate(
            self.base.blend,
            &points(&self.keyframes, |key| key.blend),
            time,
        );
        settings.grayscale = hold(
            self.base.grayscale,
            &points(&self.keyframes, |key| key.grayscale),
            time,
        );
        settings
    }
}

/// The moments one control changes at, with the value it changes to.
fn points<T: Copy>(keyframes: &[Keyframe], pick: impl Fn(&Keyframe) -> Option<T>) -> Vec<(f64, T)> {
    let mut found: Vec<(f64, T)> = keyframes
        .iter()
        .filter_map(|key| pick(key).map(|value| (key.time, value)))
        .collect();
    found.sort_by(|left, right| {
        left.0
            .partial_cmp(&right.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    found
}

/// The value one control holds at the given moment.
///
/// The control moves on a straight line between the two moments that hold it,
/// and holds the value of the nearest moment outside them.
fn interpolate(base: f64, track: &[(f64, f64)], time: f64) -> f64 {
    if track.is_empty() {
        return base;
    }
    if time <= track[0].0 {
        return track[0].1;
    }
    let last = track[track.len() - 1];
    if time >= last.0 {
        return last.1;
    }
    for pair in track.windows(2) {
        let (start, from) = pair[0];
        let (end, to) = pair[1];
        if time >= start && time <= end {
            let span = end - start;
            if span <= 0.0 {
                return to;
            }
            return from + (to - from) * ((time - start) / span);
        }
    }
    last.1
}

/// The truth one control holds at the given moment.
///
/// A truth steps from one moment to the next; it does not travel between
/// them.
fn hold(base: bool, track: &[(f64, bool)], time: f64) -> bool {
    if track.is_empty() {
        return base;
    }
    let mut value = track[0].1;
    for (moment, held) in track {
        if *moment <= time {
            value = *held;
        } else {
            break;
        }
    }
    value
}

fn check_cancelled() -> R<()> {
    if crate::net::operation_cancelled() {
        return Err("Emboss cancelled".into());
    }
    Ok(())
}

fn reserve(bytes: u64) -> R<DispatchLease> {
    check_cancelled()?;
    let policy = crate::memory_budget::shared_system_policy();
    crate::memory_budget::reserve_dispatch(&policy, bytes, None)
        .map_err(|error| format!("Emboss memory budget ({bytes} bytes): {error}"))
}

fn buffer<T: Default + Clone>(len: usize) -> R<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate emboss buffer: {e}"))?;
    values.resize(len, T::default());
    Ok(values)
}

/// The rows one worker band carries.
///
/// The split follows the cores the request names, so an explicit worker
/// count above the number of cores the host offers is honoured rather than
/// pulled back to them.
fn band_row_count(height: usize, workers: usize) -> usize {
    height.div_ceil(core_count(workers))
}

/// The caller accounts for the returned plane for as long as it is in use.
/// The stencil reads the source directly, so workers need no private scanlines.
fn emboss_plane<T>(
    luma: &[T],
    width: usize,
    height: usize,
    settings: &Settings,
    window: Window,
    workers: usize,
) -> R<Vec<T>>
where
    T: Copy + Default + Into<f64> + TryFrom<u16> + Send + Sync,
{
    check_cancelled()?;
    let count = width
        .checked_mul(height)
        .ok_or("Emboss plane size overflow")?;
    if count == 0 || luma.len() < count {
        return Err("Invalid emboss plane geometry".into());
    }
    let mut out = buffer(count)?;
    let (sine, cosine) = settings.angle.to_radians().sin_cos();
    let depth_gain = settings.depth / 100.0;
    let strength_gain = settings.strength / 100.0;
    let contrast_gain = 1.0 + settings.contrast / 100.0;
    let blend_gain = settings.blend / 100.0;
    let band_rows = band_row_count(height, workers);
    let token = crate::net::operation_token();
    let run = |band: usize, chunk: &mut [T]| -> R<()> {
        let first = band * band_rows;
        for (offset, row) in chunk.chunks_exact_mut(width).enumerate() {
            if token
                .as_ref()
                .is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed))
            {
                return Err("Emboss cancelled".into());
            }
            let line = first + offset;
            let up = line.saturating_sub(1);
            let down = (line + 1).min(height - 1);
            let surface = |x: usize, y: usize| {
                let sample: f64 = luma[y * width + x].into();
                let tone = ((sample - window.mid) / window.span + 0.5).clamp(0.0, 1.0);
                0.5 + (tone - 0.5) * depth_gain
            };
            for (column, pixel) in row.iter_mut().enumerate() {
                let left = column.saturating_sub(1);
                let right = (column + 1).min(width - 1);
                let upper_left = surface(left, up);
                let upper_right = surface(right, up);
                let lower_left = surface(left, down);
                let lower_right = surface(right, down);
                let slope_x = (upper_right + 2.0 * surface(right, line) + lower_right
                    - upper_left
                    - 2.0 * surface(left, line)
                    - lower_left)
                    / 4.0;
                let slope_y = (lower_left + 2.0 * surface(column, down) + lower_right
                    - upper_left
                    - 2.0 * surface(column, up)
                    - upper_right)
                    / 4.0;
                let slope = -slope_x * sine + slope_y * cosine;
                let relief = 0.5 + strength_gain * slope;
                let relief = (0.5 + (relief - 0.5) * contrast_gain).clamp(0.0, 1.0);
                let cast = window.mid + window.span * (relief - 0.5);
                let source: f64 = luma[line * width + column].into();
                *pixel = T::try_from((source + (cast - source) * blend_gain).round() as u16)
                    .map_err(|_| "Emboss sample exceeds its output depth")?;
            }
        }
        Ok(())
    };
    std::thread::scope(|scope| -> R<()> {
        let (caller, rest) = out.split_at_mut(band_rows * width);
        let mut jobs = Vec::new();
        let job = &run;
        for (index, band) in rest.chunks_mut(band_rows * width).enumerate() {
            jobs.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || job(index + 1, band))
                    .map_err(|e| format!("Cannot start emboss worker: {e}"))?,
            );
        }
        run(0, caller)?;
        for job in jobs {
            job.join().map_err(|_| "Emboss worker stopped")??;
        }
        Ok(())
    })?;
    check_cancelled()?;
    Ok(out)
}

/// Still and video RGB samples share the same calculation. Alpha is never
/// modified. Recomputing chroma from each original pixel saves two planes.
enum Rgb<'a> {
    Planes(&'a mut Frame),
    Pixels(&'a mut [crate::video_filters::Sample16]),
}

impl Rgb<'_> {
    fn pixel(&mut self, index: usize) -> [&mut u16; 3] {
        match self {
            Self::Planes(frame) => [
                &mut frame.red[index],
                &mut frame.green[index],
                &mut frame.blue[index],
            ],
            Self::Pixels(samples) => {
                let sample = &mut samples[index];
                [&mut sample.r, &mut sample.g, &mut sample.b]
            }
        }
    }
}

fn emboss_rgb(
    mut rgb: Rgb<'_>,
    width: usize,
    height: usize,
    depth: u8,
    settings: &Settings,
    workers: usize,
) -> R<()> {
    let count = width
        .checked_mul(height)
        .ok_or("Emboss picture size overflow")?;
    let _planes = reserve(
        (count as u64)
            .checked_mul(4)
            .ok_or("Emboss luma size overflow")?,
    )?;
    let mut luma = buffer::<u16>(count)?;
    // The decoder expands byte samples by 257. Use their original grid for
    // the established eight-bit result, and all sixteen bits for deep input.
    let scale = if depth > 8 { 1 } else { 257 };
    let window = Window::for_depth(if depth > 8 { 16 } else { 8 }, true);
    let channels = |samples: [&mut u16; 3]| samples.map(|v| f64::from(*v / scale));
    let brightness = |[r, g, b]: [f64; 3]| 0.299 * r + 0.587 * g + 0.114 * b;
    for (i, sample) in luma.iter_mut().enumerate() {
        if i % width == 0 {
            check_cancelled()?;
        }
        *sample = brightness(channels(rgb.pixel(i))).round() as u16;
    }
    let cast = emboss_plane(&luma, width, height, settings, window, workers)?;
    for (i, &tone) in cast.iter().enumerate() {
        if i % width == 0 {
            check_cancelled()?;
        }
        let [r, g, b] = channels(rgb.pixel(i));
        let y = brightness([r, g, b]);
        let shade = f64::from(tone);
        let result = if settings.grayscale {
            [shade; 3]
        } else if depth > 8 {
            // Apply the exact luma change to every channel. This also keeps
            // a zero blend bit-exact, including low chroma bits.
            let delta = shade - f64::from(luma[i]);
            [r + delta, g + delta, b + delta]
        } else {
            let u = (b - y) / 1.772;
            let v = (r - y) / 1.402;
            [
                shade + 1.402 * v,
                shade - 0.344_136 * u - 0.714_136 * v,
                shade + 1.772 * u,
            ]
        };
        for (sample, value) in rgb.pixel(i).into_iter().zip(result) {
            *sample = (value.round().clamp(0.0, window.span) as u16) * scale;
        }
    }
    check_cancelled()
}

/// What one emboss request asks for.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// The file to read.
    pub source: PathBuf,
    /// The file to write.
    pub output: PathBuf,
    /// The relief the request asks for.
    pub request: Request,
    /// The number of cores the relief may use, or zero for every core the
    /// host offers.
    pub workers: usize,
    /// The bitrate of the written clip, in kilobits per second.
    pub bitrate_kbps: u32,
}

/// Refuse a field the operation does not know.
fn reject_unknown_fields(value: &Value, allowed: &[&str]) -> R<()> {
    let map = value.as_object().ok_or("The emboss takes a JSON object")?;
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("emboss_effect: unknown field {key:?}").into());
        }
    }
    Ok(())
}

/// Read a number the operation holds.
///
/// A field that is there but is not a number is refused by name, and a
/// number outside its bound is refused rather than pulled to the edge.
fn number(value: &Value, name: &str, low: f64, high: f64) -> R<Option<f64>> {
    match value.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let number = raw
                .as_f64()
                .ok_or_else(|| format!("The {name} must be a number"))?;
            if !number.is_finite() || !(low..=high).contains(&number) {
                return Err(format!("The {name} must sit between {low} and {high}").into());
            }
            Ok(Some(number))
        }
    }
}

/// Read a truth the operation holds.
fn truth(value: &Value, name: &str) -> R<Option<bool>> {
    match value.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => raw
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("The {name} must be true or false")),
    }
}

/// Read the keyframes the operation holds.
///
/// A keyframe names the moment it acts at and may name any of the controls.
/// A control a keyframe leaves out keeps the value of the last keyframe that
/// named it.
fn keyframes(value: &Value) -> R<Vec<Keyframe>> {
    let raw = match value.get("keyframes") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(raw) => raw,
    };
    let list = raw
        .as_array()
        .ok_or("The keyframes must be a list of moments")?;
    let mut found = Vec::with_capacity(list.len());
    for entry in list {
        let map = entry
            .as_object()
            .ok_or("Each keyframe must be a moment of the clip")?;
        let time = match map.get("time") {
            Some(raw) => {
                let time = raw.as_f64().ok_or("The keyframe time must be a number")?;
                if !time.is_finite() || time < 0.0 {
                    return Err("The keyframe time must be a moment of zero or more".into());
                }
                time
            }
            None => return Err("Each keyframe must name the moment it acts at".into()),
        };
        let mut key = Keyframe {
            time,
            angle: None,
            strength: None,
            depth: None,
            contrast: None,
            blend: None,
            grayscale: None,
        };
        for (name, low, high) in [
            ("angle", 0.0, f64::MAX),
            ("strength", 0.0, f64::MAX),
            ("depth", 0.0, f64::MAX),
            ("contrast", 0.0, f64::MAX),
            ("blend", 0.0, f64::MAX),
        ] {
            let held = number(entry, name, low, high)?;
            match name {
                "angle" => key.angle = held,
                "strength" => key.strength = held,
                "depth" => key.depth = held,
                "contrast" => key.contrast = held,
                _ => key.blend = held,
            }
        }
        key.grayscale = truth(entry, "grayscale")?;
        found.push(key);
    }
    found.sort_by(|left, right| {
        left.time
            .partial_cmp(&right.time)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(found)
}

/// Read the stretch of the clip the relief acts inside.
///
/// The stretch is named by two moments of the clip. A request that names
/// one of them without the other is refused, so the stretch is never half
/// known.
fn time_range(value: &Value) -> R<Option<TimeRange>> {
    let start = number(value, "time_range_start", 0.0, f64::MAX)?;
    let end = number(value, "time_range_end", 0.0, f64::MAX)?;
    match (start, end) {
        (None, None) => Ok(None),
        (Some(start), Some(end)) => {
            if end < start {
                return Err("The time range must end at or after it starts".into());
            }
            Ok(Some(TimeRange { start, end }))
        }
        _ => Err("The time range must name both a start and an end".into()),
    }
}

/// Read the choices an emboss request carries.
///
/// The source and the output are needed for a conversion, and are left out
/// when the saved defaults are checked: a saved default never names a file.
pub fn parse_options(x: &Value, require_paths: bool) -> R<Options> {
    reject_unknown_fields(x, &FIELDS)?;
    let file = |name: &str| -> R<Option<PathBuf>> {
        match x.get(name) {
            Some(Value::String(raw)) if !raw.trim().is_empty() => {
                Ok(Some(PathBuf::from(raw.trim())))
            }
            Some(Value::Null) | None => Ok(None),
            Some(_) => Err(format!("The {name} must be a file path").into()),
        }
    };
    let source = file("source")?;
    let output = file("output")?;
    if require_paths {
        if source.is_none() {
            return Err("The emboss needs a source file".into());
        }
        if output.is_none() {
            return Err("The emboss needs an output file".into());
        }
    }
    let base = Settings {
        angle: number(x, "angle", 0.0, f64::MAX)?.unwrap_or(DEFAULT_ANGLE),
        strength: number(x, "strength", 0.0, f64::MAX)?.unwrap_or(DEFAULT_STRENGTH),
        depth: number(x, "depth", 0.0, f64::MAX)?.unwrap_or(DEFAULT_DEPTH),
        contrast: number(x, "contrast", 0.0, f64::MAX)?.unwrap_or(DEFAULT_CONTRAST),
        blend: number(x, "blend", 0.0, f64::MAX)?.unwrap_or(DEFAULT_BLEND),
        grayscale: truth(x, "grayscale")?.unwrap_or(false),
    };
    // The worker count a request names is honoured as it stands; zero asks
    // for every core the host offers.
    let workers = number(x, "workers", 0.0, f64::MAX)?.unwrap_or(0.0) as usize;
    let bitrate_kbps = number(x, "bitrate_kbps", 1.0, u32::MAX as f64)?.unwrap_or(6000.0) as u32;
    Ok(Options {
        source: source.unwrap_or_default(),
        output: output.unwrap_or_default(),
        request: Request {
            base,
            keyframes: keyframes(x)?,
            time_range: time_range(x)?,
        },
        workers,
        bitrate_kbps,
    })
}

/// Check that a request names only the fields the emboss reads.
///
/// A field the operation reads but this list refuses would be unreachable
/// from the command line, and one listed here but not read would pass the
/// gate and then be refused deeper in.
pub fn validate_request_object(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown emboss_effect field '{key}'"));
        }
    }
    Ok(())
}

/// Check the saved defaults of the operation.
///
/// A saved default holds the choices the user made and never a file. The
/// choices are held to the same bounds a request is held to, so a broken
/// default is refused before it is stored rather than at the next run.
pub fn validate_defaults(x: &Value) -> R<()> {
    reject_unknown_fields(x, &DEFAULT_FIELDS)?;
    let options = parse_options(x, false)?;
    let _ = options;
    Ok(())
}

/// The number of cores the relief may use.
///
/// Zero requests all usable cores.
fn core_count(workers: usize) -> usize {
    if workers == 0 {
        std::thread::available_parallelism().map_or(1, |count| count.get())
    } else {
        workers
    }
}

/// The engine that carries the relief over the pictures of a clip.
///
/// The engine counts the pictures it is given, so a keyframe lands on the
/// moment it names.
struct Engine {
    request: Request,
    frame_rate: (u32, u32),
    workers: usize,
    frame: u64,
    cast: u64,
    spared: u64,
    planes: Option<DispatchLease>,
}

impl Engine {
    fn new(request: Request, frame_rate: (u32, u32), workers: usize) -> Self {
        Engine {
            request,
            frame_rate,
            workers,
            frame: 0,
            cast: 0,
            spared: 0,
            planes: None,
        }
    }

    /// The moment of the clip the picture belongs to, in seconds.
    fn moment(&self) -> f64 {
        let (numerator, denominator) = self.frame_rate;
        if numerator == 0 {
            return 0.0;
        }
        self.frame as f64 * f64::from(denominator) / f64::from(numerator)
    }

    fn finish_frame(&mut self, cast: bool) -> R<()> {
        check_cancelled()?;
        self.frame += 1;
        if cast {
            self.cast += 1;
        } else {
            self.spared += 1;
        }
        Ok(())
    }

    /// Keep the output planes charged until the pipeline consumes them.
    fn cast<T>(
        &mut self,
        luma: &[T],
        cb: &[T],
        cr: &[T],
        width: usize,
        height: usize,
        window: Window,
        neutral: T,
    ) -> R<(Vec<T>, Vec<T>, Vec<T>)>
    where
        T: Copy + Default + Into<f64> + TryFrom<u16> + Send + Sync,
    {
        check_cancelled()?;
        let bytes = luma
            .len()
            .checked_add(cb.len())
            .and_then(|n| n.checked_add(cr.len()))
            .and_then(|n| n.checked_mul(std::mem::size_of::<T>()))
            .ok_or("Emboss frame size overflow")?;
        match &mut self.planes {
            Some(lease) => {
                lease.resize(&crate::memory_budget::shared_system_policy(), bytes as u64)?
            }
            None => self.planes = Some(reserve(bytes as u64)?),
        }
        let settings = self.request.at(self.moment());
        let copy = |source: &[T], grey: bool| -> R<Vec<T>> {
            let mut out = buffer(source.len())?;
            if grey {
                out.fill(neutral);
            } else {
                out.copy_from_slice(source);
            }
            Ok(out)
        };
        let cast = match settings {
            Some(settings) => emboss_plane(luma, width, height, &settings, window, self.workers)?,
            None => copy(luma, false)?,
        };
        let grey = settings.is_some_and(|s| s.grayscale);
        let planes = (cast, copy(cb, grey)?, copy(cr, grey)?);
        self.finish_frame(settings.is_some())?;
        Ok(planes)
    }
}

impl crate::picture::ClipPainter for Engine {
    fn radius(&self) -> usize {
        0
    }

    fn paint_yuv(&mut self, source: &YuvPicture) -> R<Option<YuvPicture>> {
        let depth = source.bit_depth();
        let (y, cb, cr) = self.cast(
            source.y(),
            source.cb(),
            source.cr(),
            source.width() as usize,
            source.height() as usize,
            Window::for_depth(depth, source.color().full_range),
            1 << (depth - 1),
        )?;
        YuvPicture::new(
            source.width(),
            source.height(),
            depth,
            source.chroma(),
            source.color(),
            y,
            cb,
            cr,
            None,
        )
        .map(Some)
        .map_err(|e| e.to_string())
    }

    fn paint(
        &mut self,
        pixels: &mut [crate::video_filters::Sample16],
        _before: &[&[crate::video_filters::Sample16]],
        _after: &[&[crate::video_filters::Sample16]],
        width: usize,
        height: usize,
        _index: usize,
    ) -> R<()> {
        check_cancelled()?;
        let settings = self.request.at(self.moment());
        if let Some(settings) = settings {
            emboss_rgb(
                Rgb::Pixels(pixels),
                width,
                height,
                16,
                &settings,
                self.workers,
            )?;
        }
        self.finish_frame(settings.is_some())
    }
}

/// The emboss operation.
///
/// The operation reads one file, casts the relief over it and writes the
/// result. The sound, the timing and the size of the source are carried
/// into the result unchanged, and the source file itself is never touched.
pub fn operation(x: &Value) -> R<Value> {
    let options = parse_options(x, true)?;
    run(&options)
}

/// Inspect the coded depth before entering the byte-only delivery pipeline.
/// MPEG-2 in Matroska is handled by that pipeline's own demuxer.
fn precision_header(source: &Path) -> R<Option<PrecisionHeader>> {
    use crate::media_pipeline::source::{self, SourceKind};
    check_cancelled()?;
    let kind = source::detect(source)?;
    if !matches!(
        kind,
        SourceKind::Mp4 | SourceKind::Matroska | SourceKind::Avi
    ) {
        return Ok(None);
    }
    let header = if kind == SourceKind::Mp4 {
        let policy = crate::memory_budget::shared_system_policy();
        let tracks =
            crate::media_pipeline::mp4::read_tracks_budgeted(source, policy.mode.is_yolo())?;
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or("Missing video track")?;
        if matches!(video.codec.as_str(), "jpeg" | "mjpg") {
            return Ok(None);
        }
        crate::footage::mp4_precision_header(source, &tracks)
    } else {
        crate::footage::probe_precision_header(source)
    };
    match header {
        Ok(h) if h.bit_depth > 8 || h.has_alpha || h.color.is_hdr() => Ok(Some(h)),
        Ok(_) => Ok(None),
        Err(_)
            if kind == SourceKind::Matroska
                && source::probe(source)?.video == source::VIDEO_MPEG2 =>
        {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// The reader keeps two cached frames alongside its current decode, RGB
/// conversion, packing and codec reference pictures. Charge the coded group
/// separately since its size depends on the actual distances between keys.
fn precision_reader(
    source: &Path,
    h: &PrecisionHeader,
) -> R<(PrecisionVideoReader, DispatchLease)> {
    let bytes = h
        .width
        .checked_mul(h.height)
        .and_then(|n| n.checked_mul(8 * 8))
        .and_then(|n| n.checked_add(h.frame_count.checked_mul(128)?))
        .ok_or("Emboss video working size overflow")?;
    let mut lease = reserve(bytes as u64)?;
    let reader = PrecisionVideoReader::open(source, 2)?;
    let opened = reader.header();
    if (h.width, h.height, h.frame_count, h.bit_depth)
        != (
            opened.width,
            opened.height,
            opened.frame_count,
            opened.bit_depth,
        )
    {
        return Err("The video changed while opening it".into());
    }
    lease.reserve_more_host(
        &crate::memory_budget::shared_system_policy(),
        reader.decode_group_bytes()?,
    )?;
    Ok((reader, lease))
}

fn video_container(output: &Path) -> R<&'static str> {
    match output
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("mov") => Ok("mov"),
        Some("mkv") => Ok("mkv"),
        Some("mp4" | "m4v") => Ok("mp4"),
        _ => Err("Emboss video output requires a .mov, .mkv, .mp4 or .m4v extension".into()),
    }
}

fn run_precision_clip(options: &Options, header: PrecisionHeader, container: &str) -> R<Value> {
    use crate::media_pipeline::source::{detect, SourceKind};
    let (reader, _video) = precision_reader(&options.source, &header)?;
    let kind = detect(&options.source)?;
    let policy = crate::memory_budget::shared_system_policy();
    let compressed_bytes = header
        .audio_track_compressed_bytes
        .iter()
        .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
        .ok_or("Emboss audio size overflow")?;
    let mut audio = reserve(compressed_bytes)?;
    let tracks = match kind {
        _ if container == "mkv" => None,
        SourceKind::Mp4 => crate::footage::mp4_compressed_audio(&options.source)?,
        SourceKind::Matroska => crate::legacy_footage::matroska_compressed_audio(&options.source)?,
        _ => None,
    };
    if tracks.as_ref().is_none_or(Vec::is_empty) {
        let peak = header
            .audio_track_decode_peak_bytes
            .iter()
            .try_fold(header.estimated_audio_bytes, |sum, &bytes| {
                sum.checked_add(bytes)
            })
            .ok_or("Emboss audio decode size overflow")?;
        audio.resize(&policy, peak)?;
    }
    let chapters = if kind == SourceKind::Mp4 && container != "mkv" {
        crate::media_pipeline::mp4::read_chapters(&options.source)?
    } else {
        Vec::new()
    };
    let mut engine = Engine::new(options.request.clone(), header.fps, options.workers);
    check_cancelled()?;
    let result = crate::picture::high_depth_video(
        reader,
        &options.output,
        container,
        options.bitrate_kbps,
        &policy,
        tracks.as_deref(),
        &chapters,
        "Emboss",
        &mut engine,
    )?;
    Ok(clip_receipt(options, &engine, result))
}

/// Keep the stage on the destination filesystem. The only operation that
/// binds the requested filename is a no-replace publication of a whole file.
struct OutputStage(PathBuf);

impl OutputStage {
    fn open(output: &Path, suffix: &str) -> R<(Self, std::fs::File)> {
        let (path, file) = crate::media_pipeline::mp4::open_unique_scratch_file(output, suffix)?;
        Ok((Self(path), file))
    }

    fn into_matroska(self, output: &Path, expected_frames: u64) -> R<Self> {
        use crate::media_pipeline::{mkv, mp4, source};
        check_cancelled()?;
        // Allow 32 bytes per sample for track tables and 128 for the timeline,
        // interleave events and sorting, plus copies of the largest packet.
        let policy = crate::memory_budget::shared_system_policy();
        let tracks = mp4::read_tracks_budgeted(&self.0, policy.mode.is_yolo())?;
        let largest = tracks
            .iter()
            .flat_map(|t| &t.sizes)
            .copied()
            .max()
            .unwrap_or(0);
        let bytes = tracks
            .iter()
            .try_fold(
                mkv::WRITER_BUFFER_BYTES + 4 * u64::from(largest),
                |total, t| total.checked_add((t.sizes.len() as u64).checked_mul(160)?),
            )
            .ok_or("Emboss Matroska working size overflow")?;
        drop(tracks);
        let _mux = reserve(bytes)?;
        let (stage, file) = Self::open(output, "mkv")?;
        drop(file);
        let (frames, _) =
            mkv::remux_mp4_to_mkv(&self.0, &stage.0, "", &Default::default(), |_| {
                check_cancelled()
            })?;
        if frames != expected_frames || source::detect(&stage.0)? != source::SourceKind::Matroska {
            return Err("Emboss Matroska output does not match the encoded video".into());
        }
        Ok(stage)
    }

    fn publish(self, output: &Path) -> R<()> {
        check_cancelled()?;
        crate::queue::publish(&self.0, output)
    }
}

impl Drop for OutputStage {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn run_clip(options: &Options) -> R<Value> {
    use crate::media_pipeline::{
        self,
        h264::{H264EncoderConfig, RealH264Encoder},
    };
    let source = &options.source;
    let output = &options.output;
    let container = video_container(output)?;
    if let Some(header) = precision_header(source)? {
        return run_precision_clip(options, header, container);
    }
    let probe = crate::media_pipeline::probe(source)?;
    if probe.size.0 < 16 || probe.size.1 < 16 {
        return Err("The source carries no picture".into());
    }
    let frame_rate = if probe.fps.0 == 0 { (25, 1) } else { probe.fps };
    let config = H264EncoderConfig::new(
        probe.size.0 as usize,
        probe.size.1 as usize,
        media_pipeline::frame_rate(frame_rate),
        options.bitrate_kbps,
    );
    let topology = media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let encoder = RealH264Encoder::streaming_working_bytes(&config, &topology)?;
    // Match the video preview decoder's 64-pixel blocks for references,
    // prediction and block metadata, plus the streaming input buffer.
    let blocks = u64::from(probe.size.0).div_ceil(64) * u64::from(probe.size.1).div_ceil(64);
    let bytes = blocks
        .checked_mul(64 * 64 * 128)
        .and_then(|n| n.checked_add(4 << 20))
        .and_then(|n| n.checked_add(encoder))
        .ok_or("Emboss video working size overflow")?;
    let video = reserve(bytes)?;
    // The byte encoder writes MP4 or MOV. Matroska takes the encoded samples
    // from a private MP4 stage without a second video encode.
    let suffix = if container == "mkv" { "mp4" } else { container };
    let (stage, file) = OutputStage::open(output, suffix)?;
    drop(file);
    let engine = std::rc::Rc::new(std::cell::RefCell::new(Engine::new(
        options.request.clone(),
        frame_rate,
        options.workers,
    )));
    let driven = std::rc::Rc::clone(&engine);
    let hook: crate::media_pipeline::PictureHook = Box::new(move |luma, cb, cr, width, height| {
        driven
            .borrow_mut()
            .cast(luma, cb, cr, width, height, Window::STUDIO, 128)
    });
    let mut progress = |_fraction: f32| check_cancelled();
    let mut request = crate::media_pipeline::EncodeRequest {
        source,
        output: &stage.0,
        height: 0,
        bitrate_kbps: options.bitrate_kbps,
        tags: crate::media_pipeline::MediaTags::default(),
        chapters: Vec::new(),
        cleanup: crate::media_pipeline::cleanup::Cleanup::default(),
        deinterlace: None,
        resampler: crate::media_pipeline::scale::Resampler::Bicubic,
        frame_rate: None,
        target: None,
        pad: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        neural: None,
        reframe: None,
        picture_hook: Some(hook),
        progress: &mut progress,
    };
    crate::media_pipeline::transcode(&mut request)?;
    drop(video);
    let engine = engine.borrow();
    if engine.frame == 0 {
        return Err("No emboss frames were processed".into());
    }
    let stage = if container == "mkv" {
        stage.into_matroska(output, engine.frame)?
    } else {
        stage
    };
    stage.publish(output)?;
    Ok(clip_receipt(
        options,
        &engine,
        json!({
            "width": probe.size.0, "height": probe.size.1, "bit_depth": 8, "container": container,
        }),
    ))
}

fn clip_receipt(options: &Options, engine: &Engine, mut result: Value) -> Value {
    let frames = engine.frame;
    let summary = format!(
        "Relief cast over {} picture{}  ·  {}x{}  ·  {} cast, {} spared",
        frames,
        if frames == 1 { "" } else { "s" },
        result["width"],
        result["height"],
        engine.cast,
        engine.spared
    );
    result["operation"] = json!(OPERATION);
    result["source"] = json!(options.source);
    result["output"] = json!(options.output);
    result["format"] = json!("video");
    result["frames"] = json!(frames);
    result["cast_frames"] = json!(engine.cast);
    result["spared_frames"] = json!(engine.spared);
    result["frame_rate"] = json!(format!("{}:{}", engine.frame_rate.0, engine.frame_rate.1));
    result["settings"] = options.request.base.to_json();
    result["keyframes"] = json!(options.request.keyframes.len());
    result["time_range"] = json!(options.request.time_range.map(|range| json!({
        "start": range.start, "end": range.end,
    })));
    result["summary"] = json!(summary);
    result
}

/// Reserve the file before reading it and the decoded planes before expansion.
/// The decoder charges its own codec workspace. The plane lease survives the
/// decoder and covers the full lifetime of the picture, including preview.
fn read_still(source: &Path) -> R<(Frame, DispatchLease)> {
    use std::io::Read;
    let mut file = std::fs::File::open(source)
        .map_err(|e| format!("Cannot open {}: {e}", source.display()))?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let _input = reserve(len)?;
    let mut bytes = buffer::<u8>(usize::try_from(len).map_err(|_| "Picture file too large")?)?;
    for chunk in bytes.chunks_mut(1024 * 1024) {
        check_cancelled()?;
        file.read_exact(chunk)
            .map_err(|e| format!("Cannot read {}: {e}", source.display()))?;
    }
    let (bytes, pixels, scratch) =
        if bytes.starts_with(b"\x89PNG") || bytes.starts_with(&[0xff, 0xd8]) {
            let image = disc_library::cover_art::CoverArt::from_bytes(bytes)?;
            let (w, h, _) = image.dimensions();
            let pixels = u64::from(w) * u64::from(h);
            if pixels == 0 {
                return Err("Invalid emboss picture header".into());
            }
            // The decoder gathers compressed chunks before inflation. JPEG
            // also holds three byte planes while lifting the samples.
            let scratch = if image.data.starts_with(b"\x89PNG") {
                len.checked_mul(2).ok_or("PNG chunk size overflow")?
            } else {
                pixels.checked_mul(3).ok_or("JPEG plane size overflow")?
            };
            (image.data, pixels, scratch)
        } else {
            // A P6 pixel occupies at least three bytes. Packed bitmaps can
            // contain up to eight pixels per byte, so use their declared size.
            let pixels = if bytes.starts_with(b"BM") && bytes.len() >= 26 {
                if bytes[14..18] == 12u32.to_le_bytes() {
                    let width = u16::from_le_bytes([bytes[18], bytes[19]]);
                    let height = u16::from_le_bytes([bytes[20], bytes[21]]);
                    u64::from(width) * u64::from(height)
                } else {
                    let width = u32::from_le_bytes(bytes[18..22].try_into().unwrap());
                    let height = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
                    u64::from(width) * u64::from(height.unsigned_abs())
                }
            } else {
                len / 3
            };
            (
                bytes,
                pixels,
                pixels.checked_mul(3).ok_or("Picture plane size overflow")?,
            )
        };
    let mut lease = reserve(pixels.checked_mul(8).ok_or("Picture dimensions overflow")?)?;
    let _scratch = reserve(scratch)?;
    let (frame, _) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
    let used = crate::color_scopes::frame_resident_bytes(&frame);
    if used > lease.host_bytes() {
        return Err("Decoded picture exceeds the declared geometry".into());
    }
    lease.release_host(lease.host_bytes() - used);
    check_cancelled()?;
    Ok((frame, lease))
}

fn apply_picture(frame: &mut Frame, settings: &Settings, workers: usize) -> R<()> {
    let (width, height, depth) = (frame.width, frame.height, frame.depth);
    emboss_rgb(Rgb::Planes(frame), width, height, depth, settings, workers)
}

fn run_picture(options: &Options) -> R<Value> {
    use std::io::Write;
    let source = &options.source;
    let output = &options.output;
    let png = match output.extension().and_then(|ext| ext.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("png") => true,
        Some(ext) if ext.eq_ignore_ascii_case("ppm") => false,
        _ => return Err("The emboss picture output must be a PNG or PPM file".into()),
    };
    let (mut frame, _frame_lease) = read_still(source)?;
    let (width, height) = (frame.width, frame.height);
    apply_picture(&mut frame, &options.request.base, options.workers)?;
    // PPM needs at most six bytes per pixel including byte-plane conversion.
    // PNG also holds filtered rows, compressed data, a dictionary and chunks.
    let pixels = frame.red.len() as u64;
    let workspace = if png {
        crate::color_scopes::frame_resident_bytes(&frame)
            .checked_mul(6)
            .and_then(|n| n.checked_add(8192 * std::mem::size_of::<usize>() as u64 + 512))
    } else {
        pixels.checked_mul(6).and_then(|n| n.checked_add(64))
    };
    let _encoding = reserve(workspace.ok_or("Emboss encoder size overflow")?)?;
    let bytes = if png {
        crate::color_scopes::media::encode_png(&frame)?
    } else {
        crate::color_scopes::media::encode_ppm(&frame)?
    };
    check_cancelled()?;
    let (stage, mut file) = OutputStage::open(output, "picture")?;
    for chunk in bytes.chunks(1024 * 1024) {
        check_cancelled()?;
        file.write_all(chunk).map_err(|e| e.to_string())?;
    }
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    stage.publish(output)?;
    let summary = format!(
        "Relief cast over one picture  ·  {width}x{height}  ·  {}",
        if options.request.base.grayscale {
            "grey scale"
        } else {
            "colour kept"
        }
    );
    Ok(json!({
        "operation": OPERATION,
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "format": "picture",
        "width": width,
        "height": height,
        "frames": 1,
        "cast_frames": 1,
        "spared_frames": 0,
        "alpha": png && frame.alpha.is_some(),
        "bit_depth": if frame.depth > 8 { 16 } else { 8 },
        "settings": options.request.base.to_json(),
        "keyframes": options.request.keyframes.len(),
        "time_range": options.request.time_range.map(|range| json!({
            "start": range.start,
            "end": range.end,
        })),
        "summary": summary,
    }))
}

/// The picture a live preview carries: the source before the relief, and
/// the picture the relief is cast over.
pub struct Preview {
    /// The width of the picture, in pixels.
    pub width: usize,
    /// The height of the picture, in pixels.
    pub height: usize,
    /// The source picture before the relief, red, green, blue and alpha each.
    pub before: Vec<u8>,
    /// The picture the relief is cast over, red, green, blue and alpha each.
    pub after: Vec<u8>,
    /// Moves to the canvas along with the pixels.
    pub(crate) _lease: crate::memory_budget::DispatchLease,
}

fn preview_samples(frame: &Frame) -> R<Vec<u8>> {
    let count = frame.red.len();
    let _display = reserve(
        (count as u64)
            .checked_mul(3)
            .ok_or("Preview size overflow")?,
    )?;
    let (red, green, blue) = frame.display_rgb();
    let mut rgba = buffer(count.checked_mul(4).ok_or("Preview size overflow")?)?;
    for (i, pixel) in rgba.chunks_exact_mut(4).enumerate() {
        if i % frame.width == 0 {
            check_cancelled()?;
        }
        let alpha = frame
            .alpha
            .as_ref()
            .map_or(255, |a| ((u32::from(a[i]) + 128) / 257) as u8);
        pixel.copy_from_slice(&[red[i], green[i], blue[i], alpha]);
    }
    Ok(rgba)
}

fn preview_picture(
    picture: &disc_library::time_remap::Picture,
    header: &PrecisionHeader,
) -> R<Frame> {
    if picture.width() as usize != header.width || picture.height() as usize != header.height {
        return Err("Preview plane geometry mismatch".into());
    }
    let mut frame = Frame::new(header.width, header.height)?;
    frame.primaries = Some(header.color.primaries);
    frame.transfer = Some(header.color.transfer_characteristics);
    frame.matrix = Some(header.color.matrix_coefficients);
    for (i, p) in picture.pixels().iter().enumerate() {
        frame.red[i] = p.r;
        frame.green[i] = p.g;
        frame.blue[i] = p.b;
    }
    if let Some(alpha) = picture.alpha() {
        let mut plane = buffer(alpha.len())?;
        plane.copy_from_slice(alpha);
        frame.alpha = Some(plane);
    }
    Ok(frame)
}

/// Apply the relief at source depth. Only the final canvas copies are
/// converted to display bytes. Their lease travels with them to the panel.
pub fn preview(request: &Value) -> R<Preview> {
    use crate::picture::ClipPainter;
    let options = parse_options(request, false)?;
    let source = &options.source;
    if source.as_os_str().is_empty() {
        return Err("The emboss preview needs a source picture".into());
    }
    check_cancelled()?;
    let still = crate::color_scopes::still_source(source)?;
    let mut planar = None;
    let (mut frame, _decoded) = if still {
        read_still(source)?
    } else if let Some(header) = precision_header(source)? {
        let (mut reader, lease) = precision_reader(source, &header)?;
        let frame = match reader.load_frame(0)? {
            PrecisionFrame::Rgb16(pic) => preview_picture(&pic, &header)?,
            PrecisionFrame::Yuv(yuv) => {
                let frame = preview_picture(&yuv.to_picture16(), &header)?;
                planar = Some((yuv, header));
                frame
            }
        };
        (frame, lease)
    } else {
        let probe = crate::media_pipeline::probe(source)?;
        let pixels = u64::from(probe.size.0) * u64::from(probe.size.1);
        let lease = reserve(pixels.checked_mul(8).ok_or("Preview size overflow")?)?;
        let decoded = crate::color_scopes::read_source(
            source,
            crate::color_scopes::VideoSelection::Default,
            true,
        )?;
        if crate::color_scopes::frame_resident_bytes(&decoded.frame) > lease.host_bytes() {
            return Err("Preview exceeds the declared video geometry".into());
        }
        (decoded.frame, lease)
    };
    let (width, height) = (frame.width, frame.height);
    let lease = reserve(
        (frame.red.len() as u64)
            .checked_mul(8)
            .ok_or("Preview size overflow")?,
    )?;
    let before = preview_samples(&frame)?;
    if let Some((yuv, header)) = planar {
        let mut engine = Engine::new(options.request, header.fps, options.workers);
        let cast = engine
            .paint_yuv(&yuv)?
            .ok_or("Missing emboss preview frame")?;
        frame = preview_picture(&cast.to_picture16(), &header)?;
    } else if still {
        apply_picture(&mut frame, &options.request.base, options.workers)?;
    } else if let Some(settings) = options.request.at(0.0) {
        apply_picture(&mut frame, &settings, options.workers)?;
    }
    let after = preview_samples(&frame)?;
    check_cancelled()?;
    Ok(Preview {
        width,
        height,
        before,
        after,
        _lease: lease,
    })
}

/// Run the operation.
fn run(options: &Options) -> R<Value> {
    check_cancelled()?;
    if options.output.try_exists().map_err(|e| e.to_string())? {
        return Err(format!(
            "The output {} already exists",
            options.output.display()
        ));
    }
    if crate::color_scopes::still_source(&options.source)? {
        run_picture(options)
    } else {
        run_clip(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work_dir(tag: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "emboss-{tag}-{}-{}",
                std::process::id(),
                stamp.as_nanos()
            ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn still_and_preview_reserve_before_input_and_expansion() {
        use crate::memory_budget::{enter_local_config, BudgetConfig, Ceiling, ResourceMode};
        let dir = work_dir("budget");
        let source = dir.join("input.ppm");
        let output = dir.join("relief.ppm");
        let mut bytes = b"P6\n64 64\n255\n".to_vec();
        bytes.extend_from_slice(&[40, 99, 152].repeat(4096));
        std::fs::write(&source, &bytes).unwrap();
        let request = json!({"source":source, "output":output});
        // The second limit admits the file, but not its decoded planes.
        for limit in [1, bytes.len() as u64 + 4096] {
            let _config = enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(limit),
                reserve: None,
            });
            assert!(operation(&request).unwrap_err().contains("memory budget"));
            assert!(preview(&request).err().unwrap().contains("memory budget"));
            assert!(!output.exists());
        }
        let _config = enter_local_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: None,
        });
        operation(&request).unwrap();
        let rendered = preview(&request).unwrap();
        assert_eq!(rendered._lease.host_bytes(), 64 * 64 * 8);
        assert!(output.exists());
    }

    #[test]
    fn cancellation_neither_counts_a_frame_nor_publishes_pixels() {
        use std::sync::{atomic::AtomicBool, Arc};
        let dir = work_dir("cancel");
        let source = dir.join("input.ppm");
        let output = dir.join("result.png");
        std::fs::write(
            &source,
            [b"P6\n16 16\n255\n".as_slice(), &[80; 16 * 16 * 3]].concat(),
        )
        .unwrap();
        let request = json!({"source":source, "output":output});
        let mut engine = Engine::new(parse_options(&request, true).unwrap().request, (25, 1), 4);
        crate::net::with_operation_token(&Arc::new(AtomicBool::new(true)), || {
            let y = [100u8; 256];
            let cb = [90u8; 64];
            assert!(emboss_plane(&y, 16, 16, &Settings::default(), Window::FULL, 4).is_err());
            assert!(engine
                .cast(&y, &cb, &cb, 16, 16, Window::STUDIO, 128)
                .is_err());
            engine.request.time_range = Some(TimeRange {
                start: 1.0,
                end: 2.0,
            });
            assert!(engine
                .cast(&y, &cb, &cb, 16, 16, Window::STUDIO, 128)
                .is_err());
            assert_eq!((engine.frame, engine.cast, engine.spared), (0, 0, 0));
            assert!(operation(&request).unwrap_err().contains("cancel"));
            assert!(preview(&request).err().unwrap().contains("cancel"));
        });
        assert!(!output.exists());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        operation(&request).unwrap();
        assert!(output.exists());
    }

    fn cancel_staged_movie(source: &Path) {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };
        let dir = source.parent().unwrap();
        let output = dir.join("result.mov");
        let token = Arc::new(AtomicBool::new(false));
        let request = json!({"source":source,"output":output,"workers":2});
        let result = std::thread::scope(|scope| {
            let job =
                scope.spawn(|| crate::net::with_operation_token(&token, || operation(&request)));
            while !job.is_finished() {
                if std::fs::read_dir(dir).unwrap().count() > 1 {
                    token.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            job.join().unwrap()
        });
        assert!(result.unwrap_err().contains("cancel"));
        assert!(!output.exists());
        assert_eq!(std::fs::read_dir(dir).unwrap().count(), 1);
    }

    #[test]
    fn cancellation_during_movie_encoding_discards_the_stage() {
        use crate::media_pipeline::mp4::Mp4Writer;
        let source = work_dir("movie-cancel").join("movie.mov");
        let mut writer =
            Mp4Writer::create(&source, 256, 256, 25, &Default::default(), &[]).unwrap();
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        writer.set_video_sample_depth(64);
        let frame = [0xff, 0xff, 0x55, 0xab, 0x12, 0x12, 0x34, 0x51].repeat(256 * 256);
        for _ in 0..8 {
            writer.write_video_sample(&frame, true).unwrap();
        }
        writer.finish().unwrap();
        cancel_staged_movie(&source);
    }

    fn byte_movie() -> PathBuf {
        use disc_library::media_pipeline::mpeg2::{
            generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect,
        };
        let source = work_dir("byte-cancel").join("movie.m2v");
        let movie = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 320,
            height: 240,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 12,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        });
        std::fs::write(&source, movie).unwrap();
        source
    }

    #[test]
    fn cancellation_during_byte_video_discards_the_stage() {
        cancel_staged_movie(&byte_movie());
    }

    #[test]
    fn byte_video_rejects_unknown_or_missing_containers_before_staging() {
        let source = byte_movie();
        let dir = source.parent().unwrap();
        for name in [
            "result",
            "result.",
            "result.avi",
            "result.mp4.webm",
            "result.png",
        ] {
            let output = dir.join(name);
            let error = operation(&json!({"source":source, "output":output})).unwrap_err();
            assert!(error.contains("video output"), "{name}: {error}");
            assert_eq!(std::fs::read_dir(dir).unwrap().count(), 1);
        }
    }

    #[test]
    fn byte_movie_containers_follow_the_extension_regardless_of_case() {
        let source = byte_movie();
        let dir = source.parent().unwrap();
        for (extension, container, brand) in [
            ("MoV", "mov", b"ftypqt  "),
            ("MP4", "mp4", b"ftypisom"),
            ("m4V", "mp4", b"ftypisom"),
        ] {
            let output = dir.join(format!("result.{extension}"));
            let receipt = operation(&json!({"source":source, "output":output})).unwrap();
            assert_eq!(receipt["container"], container);
            assert_eq!(&std::fs::read(&output).unwrap()[4..12], brand);
        }
    }

    #[test]
    fn byte_video_reserves_codec_memory_before_staging() {
        use crate::memory_budget::{enter_local_config, BudgetConfig, Ceiling, ResourceMode};
        let source = byte_movie();
        let dir = source.parent().unwrap();
        let output = dir.join("result.mp4");
        let _config = enter_local_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(1024 * 1024),
            reserve: None,
        });
        let error = operation(&json!({"source":source, "output":output})).unwrap_err();
        assert!(error.contains("memory budget"), "{error}");
        assert_eq!(std::fs::read_dir(dir).unwrap().count(), 1);
    }

    #[test]
    fn png_preserves_every_alpha_bit_and_the_colour_description() {
        let dir = work_dir("alpha");
        let source = dir.join("source.png");
        let output = dir.join("relief.png");
        let values = |i: usize| [1025 + i as u16, 20001, 34567, 10000 + 3 * i as u16];
        let bytes =
            crate::color_scopes::encode_samples16_png(16, 16, values, true, Some(9), Some(16))
                .unwrap();
        std::fs::write(&source, bytes).unwrap();
        operation(&json!({"source":source,"output":output,"blend":0})).unwrap();
        let (decoded, _lease) = read_still(&output).unwrap();
        assert_eq!(
            (decoded.depth, decoded.primaries, decoded.transfer),
            (16, Some(9), Some(16))
        );
        for i in 0..256 {
            assert_eq!(
                [
                    decoded.red[i],
                    decoded.green[i],
                    decoded.blue[i],
                    decoded.alpha.as_ref().unwrap()[i]
                ],
                values(i)
            );
        }
    }

    #[test]
    fn hevc_retains_ten_and_twelve_bit_luma_chroma_and_range() {
        use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
        use crate::media_pipeline::mp4::Mp4Writer;
        use disc_library::time_remap::{ChromaSubsampling, ColorMetadata};
        for depth in [10, 12] {
            let dir = work_dir("hevc");
            let source = dir.join("input.mp4");
            let output = dir.join("relief.mp4");
            let chroma = ChromaSubsampling::Yuv420;
            let color = ColorMetadata::bt709();
            let encoder =
                HevcPrecisionIntraEncoder::new(32, 32, (25, 1), depth, chroma, color).unwrap();
            let neutral = 1u16 << (depth - 1);
            let y = (0..1024).map(|i| neutral + (i % 32) * 3 + 1).collect();
            let picture = YuvPicture::new(
                32,
                32,
                depth,
                chroma,
                color,
                y,
                vec![neutral - 1; 256],
                vec![neutral + 3; 256],
                None,
            )
            .unwrap();
            let mut writer =
                Mp4Writer::create(&source, 32, 32, 25, &Default::default(), &[]).unwrap();
            writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
            writer
                .write_video_sample(&encoder.encode_idr_hvcc(&picture).unwrap(), true)
                .unwrap();
            writer.finish().unwrap();
            let request = json!({"source":source, "output":output, "angle":270,
                "strength":100, "depth":100, "contrast":0});
            let screen = preview(&request).unwrap();
            assert_ne!(screen.before, screen.after);
            let receipt = operation(&request).unwrap();
            assert_eq!(receipt["bit_depth"], depth);
            let mut reader = PrecisionVideoReader::open(&output, 2).unwrap();
            let PrecisionFrame::Yuv(cast) = reader.load_frame(0).unwrap() else {
                panic!("Expected coded YUV planes");
            };
            assert_eq!(cast.bit_depth(), depth);
            assert_eq!(cast.cb(), picture.cb());
            assert_eq!(cast.cr(), picture.cr());
            assert_eq!(cast.y()[0], (251 << (depth - 9)) + 3);
            assert_eq!(cast.y()[1], (251 << (depth - 9)) + 6);
        }
    }

    fn settings(angle: f64) -> Settings {
        Settings {
            angle,
            ..Settings::default()
        }
    }

    /// The relief a bump receives on the face the light stands against and on
    /// the face it stands away from.
    ///
    /// The bump is raised in the middle of the picture. It is read down the
    /// picture when the light stands above it and across the picture when
    /// the light stands to one side.
    fn bump_relief(angle: f64) -> (u8, u8) {
        let width = 5;
        let height = 5;
        let profile = [40u8, 120, 200, 120, 40];
        let mut luma = vec![40u8; width * height];
        for (line, row) in luma.chunks_exact_mut(width).enumerate() {
            for column in 0..width {
                if angle == 0.0 || angle == 180.0 {
                    row[column] = profile[line];
                } else {
                    row[column] = profile[column];
                }
            }
        }
        let cast = emboss_plane(&luma, width, height, &settings(angle), Window::FULL, 1).unwrap();
        if angle == 0.0 || angle == 180.0 {
            (cast[1 * width + 2], cast[3 * width + 2])
        } else {
            (cast[2 * width + 1], cast[2 * width + 3])
        }
    }

    #[test]
    fn the_default_controls_are_the_ones_the_receipt_names() {
        let default = Settings::default();
        assert_eq!(default.angle, 135.0);
        assert_eq!(default.strength, 50.0);
        assert_eq!(default.depth, 50.0);
        assert_eq!(default.contrast, 50.0);
        assert_eq!(default.blend, 100.0);
        assert!(!default.grayscale);
    }

    #[test]
    fn a_blend_of_zero_hands_the_source_back() {
        let width = 8;
        let height = 4;
        let mut luma = vec![90u8; width * height];
        luma[10] = 200;
        let mut plain = settings(0.0);
        plain.blend = 0.0;
        let cast = emboss_plane(&luma, width, height, &plain, Window::FULL, 1).unwrap();
        assert_eq!(cast, luma);
    }

    #[test]
    fn a_flat_surface_casts_a_flat_relief() {
        let width = 6;
        let height = 3;
        let luma = vec![128u8; width * height];
        let mut flat = settings(45.0);
        flat.blend = 100.0;
        let cast = emboss_plane(&luma, width, height, &flat, Window::FULL, 1).unwrap();
        for sample in cast {
            assert!(
                (126..=129).contains(&sample),
                "a flat surface gave {sample}"
            );
        }
    }

    #[test]
    fn the_light_from_the_top_lights_the_top_of_a_bump() {
        let (top, bottom) = bump_relief(0.0);
        assert!(
            top > bottom,
            "the light from the top did not light the bump: {top} then {bottom}"
        );
    }

    #[test]
    fn the_light_from_the_bottom_lights_the_bottom_of_a_bump() {
        let (top, bottom) = bump_relief(180.0);
        assert!(
            bottom > top,
            "the light from the bottom did not light the bump: {top} then {bottom}"
        );
    }

    #[test]
    fn the_light_from_the_left_lights_the_left_of_a_bump() {
        let (left, right) = bump_relief(270.0);
        assert!(
            left > right,
            "the light from the left did not light the bump: {left} then {right}"
        );
    }

    #[test]
    fn the_light_from_the_right_lights_the_right_of_a_bump() {
        let (left, right) = bump_relief(90.0);
        assert!(
            right > left,
            "the light from the right did not light the bump: {left} then {right}"
        );
    }

    #[test]
    fn a_picture_that_leans_one_way_only_casts_a_relief_that_leans_with_it() {
        // A picture that changes from row to row and holds every row flat
        // has no slope across itself, so a light from the side casts nothing
        // over it and a light from above casts the whole of it.
        let width = 5;
        let height = 5;
        let mut luma = vec![0u8; width * height];
        for (line, row) in luma.chunks_exact_mut(width).enumerate() {
            for sample in row.iter_mut() {
                *sample = 40 + 40 * line as u8;
            }
        }
        let from_the_side =
            emboss_plane(&luma, width, height, &settings(270.0), Window::FULL, 1).unwrap();
        let from_above =
            emboss_plane(&luma, width, height, &settings(0.0), Window::FULL, 1).unwrap();
        assert!(
            from_the_side
                .iter()
                .all(|sample| (127..=129).contains(sample)),
            "a light from the side cast a relief over a picture with no side to it"
        );
        assert!(
            from_above[2 * width + 2] != from_above[0 * width + 2],
            "a light from above cast no relief over a picture that leans"
        );
    }

    #[test]
    fn the_relief_is_the_same_across_cores() {
        let width = 17;
        let height = 11;
        let luma: Vec<u8> = (0..width * height).map(|index| (index * 7) as u8).collect();
        let one = emboss_plane(&luma, width, height, &settings(30.0), Window::FULL, 1).unwrap();
        let many = emboss_plane(&luma, width, height, &settings(30.0), Window::FULL, 8).unwrap();
        assert_eq!(one, many);
    }

    #[test]
    fn a_keyframe_moves_the_light_over_the_clip() {
        let request = Request {
            base: settings(0.0),
            keyframes: vec![
                Keyframe {
                    time: 0.0,
                    angle: Some(0.0),
                    strength: None,
                    depth: None,
                    contrast: None,
                    blend: None,
                    grayscale: None,
                },
                Keyframe {
                    time: 10.0,
                    angle: Some(180.0),
                    strength: None,
                    depth: None,
                    contrast: None,
                    blend: None,
                    grayscale: None,
                },
            ],
            time_range: None,
        };
        assert_eq!(request.settings_at(0.0).angle, 0.0);
        assert_eq!(request.settings_at(5.0).angle, 90.0);
        assert_eq!(request.settings_at(10.0).angle, 180.0);
        assert_eq!(request.settings_at(20.0).angle, 180.0);
    }

    #[test]
    fn a_time_range_spares_the_pictures_outside_it() {
        let request = Request {
            base: settings(0.0),
            keyframes: Vec::new(),
            time_range: Some(TimeRange {
                start: 2.0,
                end: 4.0,
            }),
        };
        assert!(request.at(1.0).is_none());
        assert!(request.at(2.0).is_some());
        assert!(request.at(3.0).is_some());
        assert!(request.at(4.0).is_some());
        assert!(request.at(5.0).is_none());
    }

    #[test]
    fn a_request_refuses_a_field_it_does_not_know() {
        let request = json!({
            "source": "/tmp/a.png",
            "output": "/tmp/b.png",
            "tilt": 12,
        });
        let error = parse_options(&request, true).unwrap_err();
        assert!(error.contains("tilt"), "the error named {error}");
    }

    #[test]
    fn a_request_refuses_a_control_outside_its_bound() {
        let request = json!({
            "source": "/tmp/a.png",
            "output": "/tmp/b.png",
            "angle": -1.0,
        });
        let error = parse_options(&request, true).unwrap_err();
        assert!(error.contains("angle"), "the error named {error}");
    }

    #[test]
    fn a_request_carries_the_controls_above_the_old_ceilings() {
        // The relief controls carry no ceiling, so a request may name any
        // value above the floor and the operation reads it as it stands.
        let request = json!({
            "source": "/tmp/a.png",
            "output": "/tmp/b.png",
            "angle": 900.0,
            "strength": 250.0,
            "depth": 250.0,
            "contrast": 250.0,
            "blend": 250.0,
        });
        let options = parse_options(&request, true).unwrap();
        assert_eq!(options.request.base.angle, 900.0);
        assert_eq!(options.request.base.strength, 250.0);
        assert_eq!(options.request.base.depth, 250.0);
        assert_eq!(options.request.base.contrast, 250.0);
        assert_eq!(options.request.base.blend, 250.0);
        // The same holds for the moments and for a saved default.
        let keyed = json!({
            "source": "/tmp/a.png",
            "output": "/tmp/b.png",
            "keyframes": [{"time": 0.0, "angle": 900.0, "strength": 250.0}],
        });
        let options = parse_options(&keyed, true).unwrap();
        assert_eq!(options.request.keyframes.len(), 1);
        assert_eq!(options.request.keyframes[0].angle, Some(900.0));
        assert_eq!(options.request.keyframes[0].strength, Some(250.0));
        let saved = json!({"angle": 900.0, "strength": 250.0, "blend": 250.0});
        assert!(validate_defaults(&saved).is_ok());
    }

    #[test]
    fn a_request_refuses_a_keyframe_without_a_moment() {
        let request = json!({
            "source": "/tmp/a.png",
            "output": "/tmp/b.png",
            "keyframes": [{"angle": 90.0}],
        });
        let error = parse_options(&request, true).unwrap_err();
        assert!(error.contains("moment"), "the error named {error}");
    }

    #[test]
    fn a_saved_default_may_name_no_file() {
        let saved = json!({"angle": 200.0, "strength": 80.0});
        assert!(validate_defaults(&saved).is_ok());
    }

    #[test]
    fn a_saved_default_may_not_name_a_file() {
        let saved = json!({"source": "/tmp/a.png"});
        let error = validate_defaults(&saved).unwrap_err();
        assert!(error.contains("source"), "the error named {error}");
    }

    #[test]
    fn an_explicit_worker_count_is_honoured() {
        // The count a request names is taken as it stands, even when it
        // stands above the number of cores the host offers.
        let host = std::thread::available_parallelism().map_or(1, |count| count.get());
        assert_eq!(core_count(host * 4), host * 4);
        assert_eq!(core_count(1), 1);
        // The bands follow the count the request names, so a count above
        // the host cores is not pulled back to the host cores.
        let height = 64;
        assert_eq!(band_row_count(height, host * 4), height.div_ceil(host * 4));
        assert_eq!(band_row_count(height, 1), height);
        assert_eq!(band_row_count(height, 0), height.div_ceil(host));
        // The relief itself is cast over the picture at any such count.
        let width = 17;
        let luma: Vec<u8> = (0..width * height).map(|index| (index * 7) as u8).collect();
        let many = emboss_plane(&luma, width, height, &settings(30.0), Window::FULL, host * 4)
            .unwrap();
        assert_eq!(many.len(), width * height);
    }

    #[test]
    fn no_worker_count_takes_every_core_the_host_offers() {
        let host = std::thread::available_parallelism().map_or(1, |count| count.get());
        assert_eq!(core_count(0), host);
    }

    #[test]
    fn a_time_range_needs_both_of_its_moments() {
        let request = json!({
            "source": "/tmp/a.png",
            "output": "/tmp/b.png",
            "time_range_start": 1.0,
        });
        let error = parse_options(&request, true).unwrap_err();
        assert!(error.contains("time range"), "the error named {error}");
    }

    #[test]
    fn a_time_range_may_be_named_in_two_moments() {
        let request = json!({
            "source": "/tmp/a.png",
            "output": "/tmp/b.png",
            "time_range_start": 1.0,
            "time_range_end": 2.0,
        });
        let options = parse_options(&request, true).unwrap();
        let range = options.request.time_range.expect("the stretch was read");
        assert_eq!(range.start, 1.0);
        assert_eq!(range.end, 2.0);
    }

    #[test]
    fn a_time_range_may_not_end_before_it_starts() {
        let request = json!({
            "source": "/tmp/a.png",
            "output": "/tmp/b.png",
            "time_range_start": 4.0,
            "time_range_end": 2.0,
        });
        let error = parse_options(&request, true).unwrap_err();
        assert!(error.contains("time range"), "the error named {error}");
    }

    #[test]
    fn the_preview_carries_the_picture_before_and_the_picture_after() {
        let width = 8usize;
        let height = 6usize;
        let work = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("emboss-preview-{}", std::process::id()));
        std::fs::create_dir_all(&work).unwrap();
        let source = work.join("bump.ppm");
        let profile = [40u8, 90, 200, 240, 200, 90, 40, 20];
        let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
        for _ in 0..height {
            for sample in profile {
                bytes.extend_from_slice(&[sample, sample, sample]);
            }
        }
        std::fs::write(&source, bytes).unwrap();
        let request = json!({
            "source": source,
            "angle": 45.0,
            "strength": 70.0,
            "depth": 60.0,
            "contrast": 25.0,
            "blend": 90.0,
            "grayscale": false,
        });
        let preview = preview(&request).expect("the preview reads the picture");
        assert_eq!(preview.width, width);
        assert_eq!(preview.height, height);
        assert_eq!(preview.before.len(), width * height * 4);
        assert_eq!(preview.after.len(), width * height * 4);
        assert_eq!(preview.before[0], profile[0], "the source is carried whole");
        assert_eq!(preview.before[3], 255, "the source is opaque");
        assert_ne!(preview.after, preview.before, "the relief is cast over it");
        assert_eq!(preview.after[3], 255, "the relief keeps the alpha");
        let _ = std::fs::remove_file(&source);
    }
}
