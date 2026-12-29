//! The directional relief, the picture effect Premiere calls "Emboss".
//!
//! A picture is read as a surface whose height is its luminance. A light
//! stands at a chosen azimuth and casts that surface into relief: the slope
//! of the height along the light decides how bright, or how dark, every
//! point of the picture becomes. This is the same directional-relief effect
//! Premiere calls "Emboss".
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

use crate::disc::R;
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
    /// The distance from the centre of the window to either end.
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
        settings.grayscale = hold(self.base.grayscale, &points(&self.keyframes, |key| key.grayscale), time);
        settings
    }
}

/// The moments one control changes at, with the value it changes to.
fn points<T: Copy>(
    keyframes: &[Keyframe],
    pick: impl Fn(&Keyframe) -> Option<T>,
) -> Vec<(f64, T)> {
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

/// The relief the light casts over one luma plane.
///
/// The plane is read as a surface whose height is its tone. The slope of
/// the surface along the light decides the tone of every point of the
/// relief. The plane is measured across as many cores as the host offers.
pub fn emboss_plane(
    luma: &[u8],
    width: usize,
    height: usize,
    settings: &Settings,
    window: Window,
    workers: usize,
) -> Vec<u8> {
    let count = width.saturating_mul(height);
    let mut out = vec![0u8; count];
    if count == 0 || luma.len() < count {
        return out;
    }
    let (sine, cosine) = settings.angle.to_radians().sin_cos();
    let depth_gain = settings.depth / 100.0;
    let strength_gain = settings.strength / 100.0;
    let contrast_gain = 1.0 + settings.contrast / 100.0;
    let blend_gain = settings.blend / 100.0;
    let cores = core_count(workers);
    let band_rows = height.div_ceil(cores).max(1);
    let token = crate::net::operation_token();
    let run = |band: usize, chunk: &mut [u8]| {
        let first = band * band_rows;
        let mut above = vec![0.0f64; width];
        let mut here = vec![0.0f64; width];
        let mut below = vec![0.0f64; width];
        for (offset, row) in chunk.chunks_exact_mut(width).enumerate() {
            let line = first + offset;
            let up = line.saturating_sub(1);
            let down = (line + 1).min(height - 1);
            scale_row(&mut above, &luma[up * width..up * width + width], depth_gain, window);
            scale_row(&mut here, &luma[line * width..line * width + width], depth_gain, window);
            scale_row(&mut below, &luma[down * width..down * width + width], depth_gain, window);
            if let Some(stop) = token.as_ref() {
                if stop.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
            }
            for column in 0..width {
                let left = column.saturating_sub(1);
                let right = (column + 1).min(width - 1);
                // The slope of the surface across the picture, and the slope
                // of the surface down the picture. Both are measured across
                // the three lines that meet at the point.
                let slope_x = (above[right] + 2.0 * here[right] + below[right]
                    - above[left]
                    - 2.0 * here[left]
                    - below[left])
                    / 4.0;
                let slope_y = (below[left] + 2.0 * below[column] + below[right]
                    - above[left]
                    - 2.0 * above[column]
                    - above[right])
                    / 4.0;
                let slope = -slope_x * sine + slope_y * cosine;
                let mut relief = 0.5 + strength_gain * slope;
                relief = 0.5 + (relief - 0.5) * contrast_gain;
                let relief = relief.clamp(0.0, 1.0);
                let cast = window.mid + window.span * (relief - 0.5);
                let source = f64::from(luma[line * width + column]);
                row[column] = (source + (cast - source) * blend_gain)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    };
    if band_rows >= height {
        run(0, &mut out);
    } else {
        std::thread::scope(|scope| {
            let mut bands = out.chunks_mut(band_rows * width).enumerate();
            let caller = bands.next();
            let job = &run;
            for (index, band) in bands {
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || job(index, band))
                    .expect("Cannot start emboss worker");
            }
            if let Some((index, band)) = caller {
                job(index, band);
            }
        });
    }
    out
}

/// The height of one row of a picture, measured about the middle of the
/// window and scaled by the depth of the surface.
fn scale_row(row: &mut [f64], samples: &[u8], depth_gain: f64, window: Window) {
    for (slot, sample) in row.iter_mut().zip(samples.iter()) {
        let tone = ((f64::from(*sample) - window.mid) / window.span + 0.5).clamp(0.0, 1.0);
        *slot = 0.5 + (tone - 0.5) * depth_gain;
    }
}

/// The relief cast over one picture, in 8-bit RGB.
///
/// The picture is read as a surface whose height is its luma. The relief is
/// cast over the luma and the colour of the source is carried through, so
/// the relief changes the brightness of a picture without turning it grey.
pub fn emboss_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    settings: &Settings,
    workers: usize,
) -> Vec<u8> {
    let count = width.saturating_mul(height);
    let mut out = vec![0u8; count.saturating_mul(3)];
    if count == 0 || rgb.len() < count.saturating_mul(3) {
        return out;
    }
    let mut luma = vec![0u8; count];
    let mut chroma_u = vec![0f64; count];
    let mut chroma_v = vec![0f64; count];
    for index in 0..count {
        let red = f64::from(rgb[index * 3]);
        let green = f64::from(rgb[index * 3 + 1]);
        let blue = f64::from(rgb[index * 3 + 2]);
        let y = 0.299 * red + 0.587 * green + 0.114 * blue;
        luma[index] = y.round().clamp(0.0, 255.0) as u8;
        chroma_u[index] = (blue - y) / 1.772;
        chroma_v[index] = (red - y) / 1.402;
    }
    let cast = emboss_plane(&luma, width, height, settings, Window::FULL, workers);
    for index in 0..count {
        let y = f64::from(cast[index]);
        let (red, green, blue) = if settings.grayscale {
            (y, y, y)
        } else {
            (
                y + 1.402 * chroma_v[index],
                y - 0.344_136 * chroma_u[index] - 0.714_136 * chroma_v[index],
                y + 1.772 * chroma_u[index],
            )
        };
        out[index * 3] = red.round().clamp(0.0, 255.0) as u8;
        out[index * 3 + 1] = green.round().clamp(0.0, 255.0) as u8;
        out[index * 3 + 2] = blue.round().clamp(0.0, 255.0) as u8;
    }
    out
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
    let map = value
        .as_object()
        .ok_or("The emboss takes a JSON object")?;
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
                let time = raw
                    .as_f64()
                    .ok_or("The keyframe time must be a number")?;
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
            ("angle", 0.0, 360.0),
            ("strength", 0.0, 100.0),
            ("depth", 0.0, 100.0),
            ("contrast", 0.0, 100.0),
            ("blend", 0.0, 100.0),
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
        angle: number(x, "angle", 0.0, 360.0)?.unwrap_or(DEFAULT_ANGLE),
        strength: number(x, "strength", 0.0, 100.0)?.unwrap_or(DEFAULT_STRENGTH),
        depth: number(x, "depth", 0.0, 100.0)?.unwrap_or(DEFAULT_DEPTH),
        contrast: number(x, "contrast", 0.0, 100.0)?.unwrap_or(DEFAULT_CONTRAST),
        blend: number(x, "blend", 0.0, 100.0)?.unwrap_or(DEFAULT_BLEND),
        grayscale: truth(x, "grayscale")?.unwrap_or(false),
    };
    // The count of workers is taken as it stands. The work the relief has
    // to do bounds how many of them are ever busy, so a count above the
    // number of cores the host offers is honoured rather than refused.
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

/// Whether the file names a picture rather than a clip.
fn is_still_source(path: &Path) -> bool {
    match path.extension().and_then(|ext| ext.to_str()) {
        None => true,
        Some(ext) => matches!(
            ext.to_ascii_lowercase().as_str(),
            "ppm" | "png" | "bmp" | "jpg" | "jpeg"
        ),
    }
}

/// The number of cores the relief may use.
///
/// A request that names a count is honoured as it stands, even when it
/// asks for more cores than the host offers. A request that names none
/// takes every core the host offers.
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

    /// The relief carried over one picture.
    fn cast(&mut self, luma: &[u8], cb: &[u8], cr: &[u8], width: usize, height: usize) -> R<(
        Vec<u8>,
        Vec<u8>,
        Vec<u8>,
    )> {
        let moment = self.moment();
        let settings = match self.request.at(moment) {
            Some(settings) => settings,
            None => {
                self.frame += 1;
                self.spared += 1;
                return Ok((luma.to_vec(), cb.to_vec(), cr.to_vec()));
            }
        };
        let cast = emboss_plane(
            luma,
            width,
            height,
            &settings,
            Window::STUDIO,
            self.workers,
        );
        let (chroma_u, chroma_v) = if settings.grayscale {
            (vec![128u8; cb.len()], vec![128u8; cr.len()])
        } else {
            (cb.to_vec(), cr.to_vec())
        };
        self.frame += 1;
        self.cast += 1;
        Ok((cast, chroma_u, chroma_v))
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

/// The relief over one clip.
fn run_clip(options: &Options) -> R<Value> {
    let source = &options.source;
    let output = &options.output;
    if !source.exists() {
        return Err(format!("The source {} is not there", source.display()).into());
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            return Err(format!("The folder {} is not there", parent.display()).into());
        }
    }
    let probe = crate::media_pipeline::probe(source)?;
    if probe.size.0 < 16 || probe.size.1 < 16 {
        return Err("The source carries no picture".into());
    }
    let frame_rate = if probe.fps.0 == 0 { (25, 1) } else { probe.fps };
    let engine = std::rc::Rc::new(std::cell::RefCell::new(Engine::new(
        options.request.clone(),
        frame_rate,
        options.workers,
    )));
    let driven = std::rc::Rc::clone(&engine);
    let hook: crate::media_pipeline::PictureHook =
        Box::new(move |luma, cb, cr, width, height| {
            driven.borrow_mut().cast(luma, cb, cr, width, height)
        });
    let mut progress = |_fraction: f32| Ok(());
    let mut request = crate::media_pipeline::EncodeRequest {
        source,
        output,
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
    let engine = engine.borrow();
    let frames = engine.cast + engine.spared;
    let summary = format!(
        "Relief cast over {} picture{}  ·  {}x{}  ·  {} cast, {} spared",
        frames,
        if frames == 1 { "" } else { "s" },
        probe.size.0,
        probe.size.1,
        engine.cast,
        engine.spared
    );
    Ok(json!({
        "operation": OPERATION,
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "format": "video",
        "width": probe.size.0,
        "height": probe.size.1,
        "frames": frames,
        "cast_frames": engine.cast,
        "spared_frames": engine.spared,
        "frame_rate": format!("{}:{}", frame_rate.0, frame_rate.1),
        "settings": options.request.base.to_json(),
        "keyframes": options.request.keyframes.len(),
        "time_range": options.request.time_range.map(|range| json!({
            "start": range.start,
            "end": range.end,
        })),
        "summary": summary,
    }))
}

/// The relief over one picture.
fn run_picture(options: &Options) -> R<Value> {
    let source = &options.source;
    let output = &options.output;
    if !source.exists() {
        return Err(format!("The source {} is not there", source.display()).into());
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            return Err(format!("The folder {} is not there", parent.display()).into());
        }
    }
    let bytes = std::fs::read(source)
        .map_err(|error| format!("The source {} could not be read: {error}", source.display()))?;
    let (frame, _format) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
    let width = frame.width;
    let height = frame.height;
    let (red, green, blue) = frame.to_eight_bit();
    let count = width.checked_mul(height).ok_or("Picture dimensions overflow")?;
    let mut rgb = Vec::with_capacity(count.saturating_mul(3));
    for index in 0..count {
        rgb.push(red[index]);
        rgb.push(green[index]);
        rgb.push(blue[index]);
    }
    let cast = emboss_rgb(&rgb, width, height, &options.request.base, options.workers);
    let extension = output
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase());
    let written = match extension.as_deref() {
        Some("png") => {
            let mut rgba = Vec::with_capacity(count.saturating_mul(4));
            for index in 0..count {
                rgba.push(cast[index * 3]);
                rgba.push(cast[index * 3 + 1]);
                rgba.push(cast[index * 3 + 2]);
                rgba.push(match frame.alpha.as_ref() {
                    Some(alpha) => (alpha[index] >> 8) as u8,
                    None => 255,
                });
            }
            crate::color_scopes::encode_rgba8_png(width as u32, height as u32, &rgba)?
        }
        Some("ppm") => {
            let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
            ppm.extend_from_slice(&cast);
            ppm
        }
        _ => {
            return Err("The emboss picture output must be a PNG or PPM file".into());
        }
    };
    write_new(output, &written)?;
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
        "alpha": frame.alpha.is_some(),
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

/// Screen the first frame of a source and return the picture before the
/// relief and the picture the relief is cast over.
///
/// The two pictures are the native before-and-after of the operation panel:
/// the source on one side, the relief on the other. The source is read the
/// way it is written, so the alpha of the source is carried into the
/// preview.
pub fn preview(request: &Value) -> R<Preview> {
    let options = parse_options(request, false)?;
    if options.source.as_os_str().is_empty() {
        return Err("The emboss preview needs a source picture".into());
    }
    let policy = crate::memory_budget::shared_system_policy();
    let decoded = crate::color_scopes::read_source(
        &options.source,
        crate::color_scopes::VideoSelection::Default,
        true,
    )?;
    let width = decoded.frame.width;
    let height = decoded.frame.height;
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let (red, green, blue) = decoded.frame.display_rgb();
    if red.len() != count || green.len() != count || blue.len() != count {
        return Err("Preview plane geometry mismatch".into());
    }
    let alpha: Vec<u8> = match decoded.frame.alpha.as_ref() {
        Some(plane) => plane.iter().map(|sample| (sample >> 8) as u8).collect(),
        None => vec![255u8; count],
    };
    let mut rgb = Vec::with_capacity(count.saturating_mul(3));
    for index in 0..count {
        rgb.push(red[index]);
        rgb.push(green[index]);
        rgb.push(blue[index]);
    }
    let cast = emboss_rgb(
        &rgb,
        width,
        height,
        &options.request.base,
        options.workers,
    );
    let bytes = (count as u64).saturating_mul(8);
    let lease = crate::memory_budget::reserve_dispatch(&policy, bytes, None)
        .map_err(|error| format!("Emboss preview ({bytes} bytes): {error}"))?;
    let mut before = Vec::with_capacity(count.saturating_mul(4));
    let mut after = Vec::with_capacity(count.saturating_mul(4));
    for index in 0..count {
        before.extend_from_slice(&[red[index], green[index], blue[index], alpha[index]]);
        after.extend_from_slice(&[
            cast[index * 3],
            cast[index * 3 + 1],
            cast[index * 3 + 2],
            alpha[index],
        ]);
    }
    Ok(Preview {
        width,
        height,
        before,
        after,
        _lease: lease,
    })
}

/// Write a file that is not there yet.
///
/// The file is created new, so an existing file is never written over.
fn write_new(path: &Path, bytes: &[u8]) -> R<()> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("The output {} could not be created: {error}", path.display()))?;
    file.write_all(bytes)
        .map_err(|error| format!("The output {} could not be written: {error}", path.display()))
}

/// Run the operation.
fn run(options: &Options) -> R<Value> {
    if is_still_source(&options.source) {
        run_picture(options)
    } else {
        run_clip(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let cast = emboss_plane(
            &luma,
            width,
            height,
            &settings(angle),
            Window::FULL,
            1,
        );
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
        let cast = emboss_plane(&luma, width, height, &plain, Window::FULL, 1);
        assert_eq!(cast, luma);
    }

    #[test]
    fn a_flat_surface_casts_a_flat_relief() {
        let width = 6;
        let height = 3;
        let luma = vec![128u8; width * height];
        let mut flat = settings(45.0);
        flat.blend = 100.0;
        let cast = emboss_plane(&luma, width, height, &flat, Window::FULL, 1);
        for sample in cast {
            assert!((126..=129).contains(&sample), "a flat surface gave {sample}");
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
        let from_the_side = emboss_plane(&luma, width, height, &settings(270.0), Window::FULL, 1);
        let from_above = emboss_plane(&luma, width, height, &settings(0.0), Window::FULL, 1);
        assert!(
            from_the_side.iter().all(|sample| (127..=129).contains(sample)),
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
        let one = emboss_plane(&luma, width, height, &settings(30.0), Window::FULL, 1);
        let many = emboss_plane(&luma, width, height, &settings(30.0), Window::FULL, 8);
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
            "angle": 400.0,
        });
        let error = parse_options(&request, true).unwrap_err();
        assert!(error.contains("angle"), "the error named {error}");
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
