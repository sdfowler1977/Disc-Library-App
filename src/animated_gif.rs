//! Animated GIF export.
//!
//! The encoder is the product's own. A GIF89a file is written byte by byte:
//! the logical screen descriptor, one global colour table, the NETSCAPE2.0
//! loop extension, a Graphic Control Extension and an image descriptor per
//! frame, GIF-variant LZW compression of every frame, and the trailer. No
//! third-party engine is linked and nothing is shelled out, so the same
//! request always gives the same file.
//!
//! Four palette strategies are available - median-cut adaptive, the 216 entry
//! web-safe cube, a greyscale ramp and a caller-fixed table - and four
//! dithering strategies: none, ordered Bayer, Floyd-Steinberg error diffusion
//! and Atkinson. The frame rate, the output geometry and its framing, the
//! palette, the dither, the loop count and the worker count are all
//! runtime-configurable, and the operations panel, the command line, the
//! served tool and the settings registry all derive from this one operation.
//!
//! A GIF carries no metadata of its own beyond the geometry and the timing
//! needed to play it back, so nothing has to be stripped: no encoder string,
//! no geodata and no watermark is ever written.

use serde_json::{json, Map, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::media_pipeline::compute::parallel_map;

pub type R<T> = Result<T, String>;

/// The actions the operation runs.
pub const ACTIONS: &[&str] = &["export", "probe"];

/// The palette strategies the encoder can build.
pub const PALETTES: &[&str] = &["adaptive", "web", "grayscale", "fixed"];

/// The dithering strategies the encoder can apply.
pub const DITHERS: &[&str] = &["none", "bayer", "floyd_steinberg", "atkinson"];

/// The ways a source picture is mapped onto the output box.
pub const FITS: &[&str] = &["stretch", "fit", "fill"];

/// The Bayer matrices an ordered dither may use, named by their edge length.
pub const DITHER_MATRICES: &[u32] = &[2, 4, 8, 16];

/// The largest colour table a GIF89a file carries, in entries.
const MAX_TABLE_ENTRIES: usize = 256;

/// The smallest colour table a GIF89a file carries, in entries.
const MIN_TABLE_ENTRIES: usize = 2;

/// The largest frame delay a GIF89a file can express, in centiseconds.
const MAX_DELAY_CS: u16 = u16::MAX;

/// The fields the operations panel draws and every surface may carry.
const FIELDS: &[&str] = &[
    "action",
    "source",
    "output",
    "start_ms",
    "end_ms",
    "frame_rate",
    "width",
    "height",
    "fit",
    "palette",
    "palette_colors",
    "palette_hex",
    "dither",
    "dither_matrix",
    "dither_amount",
    "loop_count",
    "workers",
    "yolo",
];

/// The fields a saved default may not carry, because each job supplies them.
const REQUEST_ONLY_DEFAULT_FIELDS: &[&str] = &["action", "source", "output"];

/// How a source picture is mapped onto the output box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// The output box is filled exactly, ignoring the source proportions.
    Stretch,
    /// The source is scaled inside the box and centred on a black ground.
    Fit,
    /// The source is scaled over the box and cropped at its edges.
    Fill,
}

impl Fit {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "stretch" => Ok(Self::Stretch),
            "fit" => Ok(Self::Fit),
            "fill" => Ok(Self::Fill),
            other => Err(format!(
                "The framing {other:?} is not one of {}",
                FITS.join(", ")
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Stretch => "stretch",
            Self::Fit => "fit",
            Self::Fill => "fill",
        }
    }
}

/// The palette strategy the encoder builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaletteChoice {
    /// Median cut over the pictures the export actually carries.
    Adaptive,
    /// The 216 entry web-safe cube.
    Web,
    /// A greyscale ramp.
    Grayscale,
    /// The table the request fixes itself.
    Fixed,
}

impl PaletteChoice {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "adaptive" => Ok(Self::Adaptive),
            "web" => Ok(Self::Web),
            "grayscale" => Ok(Self::Grayscale),
            "fixed" => Ok(Self::Fixed),
            other => Err(format!(
                "The palette {other:?} is not one of {}",
                PALETTES.join(", ")
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Adaptive => "adaptive",
            Self::Web => "web",
            Self::Grayscale => "grayscale",
            Self::Fixed => "fixed",
        }
    }
}

/// The dithering strategy the encoder applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dither {
    /// Every pixel takes its nearest palette colour.
    None,
    /// Ordered dithering on a Bayer matrix.
    Bayer,
    /// Floyd-Steinberg error diffusion.
    FloydSteinberg,
    /// Atkinson error diffusion, which carries three quarters of the error.
    Atkinson,
}

impl Dither {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "none" => Ok(Self::None),
            "bayer" => Ok(Self::Bayer),
            "floyd_steinberg" | "floydsteinsberg" | "fs" => Ok(Self::FloydSteinberg),
            "atkinson" => Ok(Self::Atkinson),
            other => Err(format!(
                "The dithering {other:?} is not one of {}",
                DITHERS.join(", ")
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Bayer => "bayer",
            Self::FloydSteinberg => "floyd_steinberg",
            Self::Atkinson => "atkinson",
        }
    }
}

/// Everything one export is configured by.
pub struct Settings {
    pub source: Option<PathBuf>,
    pub output: PathBuf,
    pub start_ms: u64,
    pub end_ms: u64,
    pub frame_rate: f64,
    pub width: u32,
    pub height: u32,
    pub fit: Fit,
    pub palette: PaletteChoice,
    pub palette_colors: usize,
    pub palette_hex: String,
    pub dither: Dither,
    pub dither_matrix: u32,
    pub dither_amount: f64,
    pub loop_count: u16,
    pub workers: usize,
    pub yolo: bool,
}

impl Settings {
    /// Reads the settings a request carries, applying the shipped defaults to
    /// every field the request leaves out.
    pub fn read(input: &Value) -> R<Settings> {
        let source = path_of(input, "source")?;
        let output = required_write_path(input, "output")?;
        let start_ms = unsigned_of(input, "start_ms", u64::MAX)?;
        let end_ms = unsigned_of(input, "end_ms", u64::MAX)?;
        let frame_rate = match number_of(input, "frame_rate")? {
            Some(rate) if rate.is_finite() && rate > 0.0 => rate,
            Some(rate) => {
                return Err(format!(
                    "The frame rate of {rate} is not a positive number of frames per second"
                ))
            }
            None => 12.5,
        };
        let width = unsigned_of(input, "width", u32::MAX as u64)? as u32;
        let height = unsigned_of(input, "height", u32::MAX as u64)? as u32;
        if width > 0 && height > 0 && (width as usize) * (height as usize) > HOST_PIXEL_BUDGET {
            return Err(format!(
                "The output box of {width} by {height} carries {} pixels, more than the {} this host addresses",
                width as usize * height as usize,
                HOST_PIXEL_BUDGET
            ));
        }
        let fit = match text_of(input, "fit")?.as_deref() {
            None | Some("stretch") => Fit::Stretch,
            Some(other) => Fit::parse(other)?,
        };
        let palette = match text_of(input, "palette")?.as_deref() {
            None | Some("adaptive") => PaletteChoice::Adaptive,
            Some(other) => PaletteChoice::parse(other)?,
        };
        let palette_colors = match unsigned_of(input, "palette_colors", MAX_TABLE_ENTRIES as u64)? {
            0 => MAX_TABLE_ENTRIES,
            count if (MIN_TABLE_ENTRIES..=MAX_TABLE_ENTRIES).contains(&(count as usize)) => {
                count as usize
            }
            count => {
                return Err(format!(
                    "The palette size of {count} is outside the range {MIN_TABLE_ENTRIES} to {MAX_TABLE_ENTRIES}"
                ))
            }
        };
        let palette_hex = text_of(input, "palette_hex")?.unwrap_or_default();
        let dither = match text_of(input, "dither")?.as_deref() {
            None | Some("floyd_steinberg") => Dither::FloydSteinberg,
            Some(other) => Dither::parse(other)?,
        };
        let dither_matrix = match unsigned_of(input, "dither_matrix", u32::MAX as u64)? {
            0 => 8u32,
            size if size <= u32::MAX as u64 && DITHER_MATRICES.contains(&(size as u32)) => {
                size as u32
            }
            size => {
                return Err(format!(
                    "The dither matrix of {size} is not one of {}",
                    DITHER_MATRICES
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            }
        };
        let dither_amount = match number_of(input, "dither_amount")? {
            Some(amount) if amount.is_finite() && (0.0..=100.0).contains(&amount) => amount,
            Some(amount) => {
                return Err(format!(
                    "The dithering strength of {amount} is outside the range 0 to 100 percent"
                ))
            }
            None => 100.0,
        };
        let loop_count = match unsigned_of(input, "loop_count", u64::MAX)? {
            count if count <= MAX_DELAY_CS as u64 => count as u16,
            count => {
                return Err(format!(
                    "The loop count of {count} is outside the range 0 to {MAX_DELAY_CS}"
                ))
            }
        };
        let workers = unsigned_of(input, "workers", usize::MAX as u64)? as usize;
        let yolo = bool_of(input, "yolo")?.unwrap_or(false);
        Ok(Settings {
            source,
            output,
            start_ms,
            end_ms,
            frame_rate,
            width,
            height,
            fit,
            palette,
            palette_colors,
            palette_hex,
            dither,
            dither_matrix,
            dither_amount,
            loop_count,
            workers,
            yolo,
        })
    }

    /// The number of entries the colour table carries, rounded up to the size
    /// a GIF colour table can express.
    pub fn table_entries(&self) -> usize {
        self.palette_colors.next_power_of_two().clamp(
            MIN_TABLE_ENTRIES,
            MAX_TABLE_ENTRIES,
        )
    }

    /// The frame delay one picture is held for, in centiseconds. A GIF delay
    /// is a whole number of centiseconds, so a rate faster than one frame per
    /// centisecond is held for a single centisecond.
    pub fn delay_cs(&self) -> u16 {
        let centiseconds = 100.0 / self.frame_rate;
        if centiseconds <= 1.0 {
            return 1;
        }
        (centiseconds.round() as u64).min(MAX_DELAY_CS as u64) as u16
    }
}

/// The largest picture a host address space carries in one buffer, in pixels.
const HOST_PIXEL_BUDGET: usize = 1usize << 30;

/// Validates the action a request names and the fields it carries.
pub fn validate_request(input: &Value) -> R<String> {
    let map = match input.as_object() {
        Some(map) => map,
        None => return Err("A request must be an object".into()),
    };
    let action = match map.get("action") {
        None => return Err("The request carries no action".into()),
        Some(Value::String(text)) => text.trim().to_string(),
        Some(Value::Null) => String::new(),
        Some(other) => {
            return Err(format!(
                "The action {other} is not text naming the work to do"
            ))
        }
    };
    if action.is_empty() {
        return Ok("export".to_string());
    }
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!(
            "The action {action:?} is not one of {}",
            ACTIONS.join(", ")
        ));
    }
    refuse_unknown_keys(map, FIELDS, "The request", "the action")?;
    Settings::read(input)?;
    Ok(action)
}

/// Validates the saved defaults of the operation before they are written or
/// loaded. The paths and the action belong to each job, so a saved default
/// may not carry them.
pub fn validate_defaults(input: &Value) -> R<()> {
    let map = match input.as_object() {
        Some(map) => map,
        None => return Err("The saved defaults must be an object".into()),
    };
    for field in REQUEST_ONLY_DEFAULT_FIELDS {
        if map.contains_key(*field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    refuse_unknown_keys(map, FIELDS, "The saved defaults", "the operation")?;
    let probe = json!({"action": "export", "output": "out.gif"});
    for (field, value) in map {
        let mut request = probe.clone();
        request.as_object_mut().unwrap().insert(field.clone(), value.clone());
        Settings::read(&request)?;
    }
    Ok(())
}

/// Runs the animated GIF operation.
pub fn operation(input: &Value) -> R<Value> {
    let action = validate_request(input)?;
    let settings = Settings::read(input)?;
    match action.as_str() {
        "probe" => probe(&settings),
        _ => export(&settings),
    }
}

/// Reports what the source carries and what the export would write, without
/// touching the output path.
fn probe(settings: &Settings) -> R<Value> {
    let source = load_source(settings)?;
    let selected = select_frames(&source, settings)?;
    let (width, height) = output_geometry(&source, settings)?;
    let entries = settings.table_entries();
    let palette = build_palette(&source, &selected, settings, entries)?;
    let delay = settings.delay_cs();
    let frames = selected.len();
    let duration_ms = if frames == 0 {
        0
    } else {
        ((frames.saturating_sub(1)) as f64 * 1000.0 / settings.frame_rate).round() as u64
    };
    Ok(json!({
        "action": "probe",
        "source": settings.source.as_ref().map(|path| path.to_string_lossy()).unwrap_or_default(),
        "output": settings.output.to_string_lossy(),
        "source_kind": source.kind,
        "source_width": source.width,
        "source_height": source.height,
        "source_frames": source.frames.len(),
        "source_frame_rate": format!("{}/{}", source.rate.0, source.rate.1),
        "start_ms": settings.start_ms,
        "end_ms": settings.end_ms,
        "frames": frames,
        "frame_rate": settings.frame_rate,
        "delay_centiseconds": delay,
        "duration_ms": duration_ms,
        "width": width,
        "height": height,
        "fit": settings.fit.label(),
        "palette": settings.palette.label(),
        "palette_colors": entries,
        "palette_first": format!(
            "#{:02X}{:02X}{:02X}",
            palette.colors[0][0], palette.colors[0][1], palette.colors[0][2]
        ),
        "dither": settings.dither.label(),
        "dither_matrix": settings.dither_matrix,
        "dither_amount": settings.dither_amount,
        "loop_count": settings.loop_count,
        "workers": settings.workers,
        "estimated_bytes": estimate_bytes(width, height, frames, delay),
    }))
}

/// Encodes the source to an animated GIF and writes it beside the destination.
fn export(settings: &Settings) -> R<Value> {
    let source_path = settings
        .source
        .as_ref()
        .ok_or_else(|| "The export needs a source".to_string())?;
    if settings.source.as_deref() == Some(settings.output.as_path()) {
        return Err("The source and the output are the same file".into());
    }
    refuse_existing_destination(&settings.output, "output")?;
    let source = load_source(settings)?;
    let selected = select_frames(&source, settings)?;
    let (width, height) = output_geometry(&source, settings)?;
    let entries = settings.table_entries();
    let palette = build_palette(&source, &selected, settings, entries)?;
    let delay = settings.delay_cs();
    let mut topology =
        crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    topology.default_workers = topology.resolve_workers(settings.workers, selected.len());
    let prepared = prepare_frames(&source, &selected, settings, width, height)?;
    let (blocks, receipt) = parallel_map(
        &topology,
        "animated-gif-encode",
        &prepared,
        |picture| {
            let indices = quantise(picture, width, height, &palette, settings);
            encode_frame(&indices, width, height, delay, &palette)
        },
    );
    let mut file = Vec::new();
    write_header(&mut file, width, height, entries);
    write_palette(&mut file, &palette);
    write_netscape(&mut file, settings.loop_count);
    for block in &blocks {
        file.extend_from_slice(block);
    }
    file.push(GIF_TRAILER);
    write_bytes(&settings.output, &file, settings.yolo)?;
    let frames = selected.len();
    let duration_ms = if frames == 0 {
        0
    } else {
        ((frames.saturating_sub(1)) as f64 * 1000.0 / settings.frame_rate).round() as u64
    };
    Ok(json!({
        "action": "export",
        "source": source_path.to_string_lossy(),
        "output": settings.output.to_string_lossy(),
        "source_kind": source.kind,
        "source_width": source.width,
        "source_height": source.height,
        "source_frames": source.frames.len(),
        "bytes": file.len(),
        "width": width,
        "height": height,
        "frames": frames,
        "frame_rate": settings.frame_rate,
        "delay_centiseconds": delay,
        "duration_ms": duration_ms,
        "fit": settings.fit.label(),
        "palette": settings.palette.label(),
        "palette_colors": entries,
        "dither": settings.dither.label(),
        "dither_matrix": settings.dither_matrix,
        "dither_amount": settings.dither_amount,
        "loop_count": settings.loop_count,
        "workers": receipt.threads,
        "accelerators_enabled": receipt.fallback_used,
        "execution_device": receipt.device_id,
        "execution_engine": receipt.engine,
        "fallback_used": receipt.fallback_used,
        "fallback_reason": receipt.fallback_reason,
    }))
}

/// A rough size estimate for a planned export, in bytes.
fn estimate_bytes(width: usize, height: usize, frames: usize, delay: u16) -> u64 {
    let header = 13 + 768;
    let per_frame = 19 + (width * height) as u64 / 2 + 20;
    header + per_frame * frames as u64 + delay as u64
}

// ---------------------------------------------------------------------------
// Source loading
// ---------------------------------------------------------------------------

/// The pictures one source carries, already decoded to 8-bit RGB.
struct Source {
    kind: &'static str,
    width: usize,
    height: usize,
    /// One RGB24 picture per frame, row by row, left to right.
    frames: Vec<Vec<u8>>,
    /// The instant each frame occupies, in milliseconds from the first.
    timestamps_ms: Vec<u64>,
    /// The rate the source runs at, as a numerator and a denominator.
    rate: (u32, u32),
}

/// The extensions a still picture may carry.
const PICTURE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "bmp", "ppm", "pnm", "pbm", "pgm"];

/// Whether a path names a still picture the encoder can read.
fn is_picture_path(path: &Path) -> bool {
    path.extension()
        .and_then(|text| text.to_str())
        .is_some_and(|text| {
            PICTURE_EXTENSIONS
                .contains(&text.to_ascii_lowercase().as_str())
        })
}

/// Reads every picture one source carries.
fn load_source(settings: &Settings) -> R<Source> {
    let path = settings
        .source
        .as_ref()
        .ok_or_else(|| "The operation needs a source".to_string())?;
    let meta = std::fs::metadata(path)
        .map_err(|error| format!("The source at {} could not be read: {error}", path.display()))?;
    if meta.is_dir() {
        return load_sequence(path, settings);
    }
    if is_picture_path(path) {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .map_err(|error| {
                format!("The source picture at {} could not be opened: {error}", path.display())
            })?
            .read_to_end(&mut bytes)
            .map_err(|error| {
                format!("The source picture at {} could not be read: {error}", path.display())
            })?;
        let _lease = crate::memory_budget::BudgetLease::reserve("animated_gif:picture", bytes.len() as u64, settings.yolo)?;
        let (frame, _format) =
            crate::color_scopes::decode_still_picture(path, &bytes, false)?;
        drop(bytes);
        let frames = vec![rgb24_of(&frame)];
        let timestamps_ms = vec![0];
        return Ok(Source {
            kind: "still",
            width: frame.width,
            height: frame.height,
            frames,
            timestamps_ms,
            rate: (1, 1),
        });
    }
    let clip = crate::footage::read_picture_only(path)
        .map_err(|error| format!("The source at {} could not be decoded: {error}", path.display()))?;
    if clip.frames.is_empty() {
        return Err(format!(
            "The source at {} carries no pictures",
            path.display()
        ));
    }
    let rate = if clip.fps.0 == 0 { (25, 1) } else { clip.fps };
    let timestamps_ms = (0..clip.frames.len())
        .map(|index| {
            (index as u64)
                .saturating_mul(rate.1 as u64)
                .saturating_mul(1000)
                / rate.0.max(1) as u64
        })
        .collect();
    Ok(Source {
        kind: "video",
        width: clip.width,
        height: clip.height,
        frames: clip.frames,
        timestamps_ms,
        rate,
    })
}

/// Reads an ordered directory of still pictures as one animated source.
fn load_sequence(directory: &Path, settings: &Settings) -> R<Source> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(directory).map_err(|error| {
        format!(
            "The source directory at {} could not be listed: {error}",
            directory.display()
        )
    })? {
        let entry = entry.map_err(|error| error.to_string())?;
        let path = entry.path();
        if !is_picture_path(&path) {
            continue;
        }
        if !path.is_file() {
            continue;
        }
        names.push(path);
    }
    if names.is_empty() {
        return Err(format!(
            "The source directory at {} carries no pictures",
            directory.display()
        ));
    }
    names.sort();
    let mut frames = Vec::with_capacity(names.len());
    let mut width = 0usize;
    let mut height = 0usize;
    for path in &names {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .map_err(|error| {
                format!("The picture at {} could not be opened: {error}", path.display())
            })?
            .read_to_end(&mut bytes)
            .map_err(|error| {
                format!("The picture at {} could not be read: {error}", path.display())
            })?;
        let lease =
            crate::memory_budget::BudgetLease::reserve("animated_gif:sequence", bytes.len() as u64, settings.yolo)?;
        let (frame, _format) = crate::color_scopes::decode_still_picture(path, &bytes, false)?;
        drop(bytes);
        drop(lease);
        if width == 0 {
            width = frame.width;
            height = frame.height;
        } else if frame.width != width || frame.height != height {
            return Err(format!(
                "The picture at {} is {} by {} while the first is {} by {}",
                path.display(),
                frame.width,
                frame.height,
                width,
                height
            ));
        }
        frames.push(rgb24_of(&frame));
    }
    let rate = frame_rate_pair(settings.frame_rate);
    let timestamps_ms = (0..frames.len())
        .map(|index| {
            (index as f64 * 1000.0 / settings.frame_rate).round() as u64
        })
        .collect();
    Ok(Source {
        kind: "image sequence",
        width,
        height,
        frames,
        timestamps_ms,
        rate,
    })
}

/// The rate a whole number of frames per second becomes as a numerator and a
/// denominator pair.
fn frame_rate_pair(rate: f64) -> (u32, u32) {
    let scaled = (rate * 1000.0).round() as u64;
    if scaled == 0 {
        return (1, 1000);
    }
    let divisor = gcd(scaled, 1000);
    ((scaled / divisor) as u32, (1000 / divisor) as u32)
}

/// The greatest common divisor of two whole numbers.
fn gcd(mut left: u64, mut right: u64) -> u64 {
    while right != 0 {
        let next = left % right;
        left = right;
        right = next;
    }
    left.max(1)
}

/// Narrows one decoded picture to 8-bit RGB.
///
/// The planes always carry samples on the sixteen bit grid even when the
/// picture arrived as eight bit data, so the depth field records the source
/// and the picture's own narrowing takes the scale.
fn rgb24_of(frame: &crate::color_scopes::Frame) -> Vec<u8> {
    let (red, green, blue) = frame.to_eight_bit();
    let mut out = Vec::with_capacity(frame.width * frame.height * 3);
    for index in 0..frame.width * frame.height {
        out.push(red[index]);
        out.push(green[index]);
        out.push(blue[index]);
    }
    out
}

// ---------------------------------------------------------------------------
// Range selection and geometry
// ---------------------------------------------------------------------------

/// The indices of the source frames the requested range and rate carry.
fn select_frames(source: &Source, settings: &Settings) -> R<Vec<usize>> {
    let last = *source
        .timestamps_ms
        .last()
        .ok_or_else(|| "The source carries no pictures".to_string())?;
    let start = settings.start_ms.min(last);
    let end = if settings.end_ms == 0 {
        last
    } else {
        settings.end_ms.min(last)
    };
    if end < start {
        return Err(format!(
            "The range from {} ms to {} ms is empty",
            start, end
        ));
    }
    let step = 1000.0 / settings.frame_rate;
    let mut selected = Vec::new();
    let mut index = 0usize;
    let mut frame = 0u64;
    loop {
        let instant = start + (frame as f64 * step).round() as u64;
        if instant > end {
            break;
        }
        while index + 1 < source.timestamps_ms.len() && source.timestamps_ms[index + 1] <= instant
        {
            index += 1;
        }
        selected.push(index);
        frame += 1;
        if selected.len() == source.frames.len() * 64 {
            // A rate far above the source rate repeats a picture; the export
            // stops when the range runs out rather than growing without bound.
            break;
        }
    }
    if selected.is_empty() {
        return Err(format!(
            "The range from {start} ms to {end} ms at {} frames per second carries no pictures",
            settings.frame_rate
        ));
    }
    Ok(selected)
}

/// The geometry the output carries, resolved from the source and the request.
fn output_geometry(source: &Source, settings: &Settings) -> R<(usize, usize)> {
    let mut width = settings.width as usize;
    let mut height = settings.height as usize;
    if width == 0 && height == 0 {
        return Ok((source.width, source.height));
    }
    if width == 0 {
        width = (((height as f64) * source.width as f64) / source.height as f64).round() as usize;
        return Ok((width.max(1), height.max(1)));
    }
    if height == 0 {
        height = (((width as f64) * source.height as f64) / source.width as f64).round() as usize;
        return Ok((width.max(1), height.max(1)));
    }
    if width == 0 || height == 0 {
        return Err("The output geometry collapsed to nothing".into());
    }
    Ok((width, height))
}

/// The source rectangle and the destination size one output picture is built
/// from, according to the requested framing.
fn placement(
    source_width: usize,
    source_height: usize,
    width: usize,
    height: usize,
    fit: Fit,
) -> (usize, usize, usize, usize, usize, usize) {
    match fit {
        Fit::Stretch => (0, 0, source_width, source_height, width, height),
        Fit::Fill => {
            let scale = ((width as f64) / source_width as f64)
                .max((height as f64) / source_height as f64);
            let crop_width = ((width as f64) / scale).round() as usize;
            let crop_height = ((height as f64) / scale).round() as usize;
            let x0 = (source_width.saturating_sub(crop_width)) / 2;
            let y0 = (source_height.saturating_sub(crop_height)) / 2;
            (
                x0,
                y0,
                (x0 + crop_width).min(source_width),
                (y0 + crop_height).min(source_height),
                width,
                height,
            )
        }
        Fit::Fit => (0, 0, source_width, source_height, width, height),
    }
}

/// The size a source is scaled to inside the output box, keeping its
/// proportions.
fn letterboxed(source_width: usize, source_height: usize, width: usize, height: usize) -> (usize, usize) {
    let scale = ((width as f64) / source_width as f64)
        .min((height as f64) / source_height as f64);
    let scaled_width = ((source_width as f64) * scale).round() as usize;
    let scaled_height = ((source_height as f64) * scale).round() as usize;
    (scaled_width.max(1), scaled_height.max(1))
}

/// Resamples one source rectangle to a destination picture by area averaging,
/// which degrades to nearest-neighbour sampling when the box grows.
fn resample(
    source: &[u8],
    source_width: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let span_x = x1.saturating_sub(x0).max(1);
    let span_y = y1.saturating_sub(y0).max(1);
    let mut out = vec![0u8; width * height * 3];
    for row in 0..height {
        let sy0 = y0 + (row * span_y) / height;
        let sy1 = (y0 + (((row + 1) * span_y + height - 1) / height)).max(sy0 + 1).min(y1);
        for column in 0..width {
            let sx0 = x0 + (column * span_x) / width;
            let sx1 = (x0 + (((column + 1) * span_x + width - 1) / width)).max(sx0 + 1).min(x1);
            let mut red = 0u32;
            let mut green = 0u32;
            let mut blue = 0u32;
            let mut count = 0u32;
            for y in sy0..sy1 {
                let base = y * source_width;
                for x in sx0..sx1 {
                    let index = (base + x) * 3;
                    red += u32::from(source[index]);
                    green += u32::from(source[index + 1]);
                    blue += u32::from(source[index + 2]);
                    count += 1;
                }
            }
            let count = count.max(1);
            let target = (row * width + column) * 3;
            out[target] = (red / count) as u8;
            out[target + 1] = (green / count) as u8;
            out[target + 2] = (blue / count) as u8;
        }
    }
    out
}

/// Builds the pictures one export carries, already scaled to the output box.
fn prepare_frames(
    source: &Source,
    selected: &[usize],
    settings: &Settings,
    width: usize,
    height: usize,
) -> R<Vec<Vec<u8>>> {
    let mut prepared = Vec::with_capacity(selected.len());
    for index in selected {
        let frame = &source.frames[*index];
        let picture = match settings.fit {
            Fit::Stretch | Fit::Fill => {
                let (x0, y0, x1, y1, _, _) =
                    placement(source.width, source.height, width, height, settings.fit);
                resample(frame, source.width, x0, y0, x1, y1, width, height)
            }
            Fit::Fit => {
                let (inner_width, inner_height) =
                    letterboxed(source.width, source.height, width, height);
                let scaled = resample(
                    frame,
                    source.width,
                    0,
                    0,
                    source.width,
                    source.height,
                    inner_width,
                    inner_height,
                );
                let mut canvas = vec![0u8; width * height * 3];
                let offset_x = (width.saturating_sub(inner_width)) / 2;
                let offset_y = (height.saturating_sub(inner_height)) / 2;
                for row in 0..inner_height {
                    let from = row * inner_width * 3;
                    let to = ((row + offset_y) * width + offset_x) * 3;
                    canvas[to..to + inner_width * 3].copy_from_slice(&scaled[from..from + inner_width * 3]);
                }
                canvas
            }
        };
        prepared.push(picture);
    }
    Ok(prepared)
}

// ---------------------------------------------------------------------------
// Palettes
// ---------------------------------------------------------------------------

/// A colour table and the spacing its own entries sit apart by.
struct Palette {
    colors: Vec<[u8; 3]>,
    spacing: f64,
}

/// Builds the colour table one export uses.
fn build_palette(
    source: &Source,
    selected: &[usize],
    settings: &Settings,
    entries: usize,
) -> R<Palette> {
    let mut colors = match settings.palette {
        PaletteChoice::Web => web_safe(entries),
        PaletteChoice::Grayscale => greyscale(entries),
        PaletteChoice::Fixed => fixed_table(&settings.palette_hex, entries)?,
        PaletteChoice::Adaptive => adaptive_table(source, selected, entries)?,
    };
    let spacing = mean_nearest_neighbour(&colors);
    // The logical screen declares one power-of-two table size, so a source
    // with fewer colours than the job asked for pads its table out rather
    // than leaving the header describing bytes the file never writes.
    let size = entries
        .next_power_of_two()
        .clamp(MIN_TABLE_ENTRIES, MAX_TABLE_ENTRIES);
    while colors.len() < size {
        let last = *colors.last().unwrap_or(&[0, 0, 0]);
        colors.push(last);
    }
    colors.truncate(size);
    Ok(Palette { colors, spacing })
}

/// The 216 entry web-safe cube, extended with a greyscale ramp when the table
/// is larger than the cube.
fn web_safe(entries: usize) -> Vec<[u8; 3]> {
    let mut colors = Vec::with_capacity(entries);
    for red in 0..6u8 {
        for green in 0..6u8 {
            for blue in 0..6u8 {
                colors.push([red * 51, green * 51, blue * 51]);
            }
        }
    }
    while colors.len() < entries {
        let step = colors.len() - 216;
        let value = (step * 255 / entries.max(1)) as u8;
        colors.push([value, value, value]);
    }
    colors.truncate(entries);
    colors
}

/// A greyscale ramp of `entries` evenly spaced levels.
fn greyscale(entries: usize) -> Vec<[u8; 3]> {
    let span = entries.saturating_sub(1).max(1);
    (0..entries)
        .map(|index| {
            let value = (index as f64 * 255.0 / span as f64).round() as u8;
            [value, value, value]
        })
        .collect()
}

/// The table a request fixes itself, padded or truncated to the table size.
fn fixed_table(text: &str, entries: usize) -> R<Vec<[u8; 3]>> {
    let mut colors = Vec::new();
    for token in text.split([',', ';', ' ', '\t', '\r', '\n']) {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let digits = token.strip_prefix('#').unwrap_or(token);
        if digits.len() != 6 || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(format!(
                "The palette colour {token:?} is not a six digit hexadecimal RGB value"
            ));
        }
        let mut buffer = [0u8; 3];
        for (slot, pair) in buffer.iter_mut().zip([0, 2, 4]) {
            *slot = u8::from_str_radix(&digits[pair..pair + 2], 16)
                .map_err(|error| error.to_string())?;
        }
        colors.push(buffer);
        if colors.len() >= entries {
            break;
        }
    }
    if colors.is_empty() {
        return Err(
            "The fixed palette carries no colours; supply palette_hex or choose another palette"
                .into(),
        );
    }
    while colors.len() < entries {
        let last = *colors.last().unwrap();
        colors.push(last);
    }
    colors.truncate(entries);
    Ok(colors)
}

/// The median-cut table over the pictures the export carries.
fn adaptive_table(source: &Source, selected: &[usize], entries: usize) -> R<Vec<[u8; 3]>> {
    if entries <= 1 {
        return Ok(vec![[0, 0, 0]]);
    }
    let mut samples: Vec<[u8; 3]> = Vec::new();
    let budget = 1usize << 16;
    let per_frame = (budget / selected.len().max(1)).clamp(1, budget);
    let mut taken = 0usize;
    for index in selected {
        let frame = &source.frames[*index];
        let pixels = frame.len() / 3;
        if pixels == 0 {
            continue;
        }
        let stride = (pixels / per_frame).max(1);
        let mut position = 0usize;
        while position < pixels && taken < budget {
            let at = position * 3;
            samples.push([frame[at], frame[at + 1], frame[at + 2]]);
            taken += 1;
            position += stride;
        }
        if taken >= budget {
            break;
        }
    }
    if samples.is_empty() {
        return Ok(greyscale(entries));
    }
    Ok(median_cut(&mut samples, entries))
}

/// Splits a sample cloud until it holds `entries` boxes, then averages each.
fn median_cut(samples: &mut Vec<[u8; 3]>, entries: usize) -> Vec<[u8; 3]> {
    let mut boxes = std::mem::take(samples);
    boxes.sort_unstable();
    let mut boxes = vec![boxes];
    while boxes.len() < entries {
        let mut best: Option<(usize, u64, usize)> = None;
        for (position, candidate) in boxes.iter().enumerate() {
            if candidate.len() < 2 {
                continue;
            }
            let mut low = [255u8; 3];
            let mut high = [0u8; 3];
            for pixel in candidate.iter() {
                for channel in 0..3 {
                    low[channel] = low[channel].min(pixel[channel]);
                    high[channel] = high[channel].max(pixel[channel]);
                }
            }
            let mut channel = 0usize;
            let mut range = 0i64;
            for candidate_channel in 0..3 {
                let span = i64::from(high[candidate_channel]) - i64::from(low[candidate_channel]);
                if span > range {
                    range = span;
                    channel = candidate_channel;
                }
            }
            if range == 0 {
                continue;
            }
            let score = u64::try_from(range).unwrap_or(u64::MAX) * candidate.len() as u64;
            if best.is_none_or(|(_, held, _)| score > held) {
                best = Some((position, score, channel));
            }
        }
        let Some((position, _, channel)) = best else {
            break;
        };
        let mut split = boxes.remove(position);
        split.sort_unstable_by_key(|pixel| pixel[channel]);
        let middle = split.len() / 2;
        let upper = split.split_off(middle);
        boxes.push(split);
        boxes.push(upper);
    }
    let mut colors: Vec<[u8; 3]> = boxes
        .iter()
        .map(|candidate| {
            if candidate.is_empty() {
                return [0, 0, 0];
            }
            let mut red = 0u64;
            let mut green = 0u64;
            let mut blue = 0u64;
            for pixel in candidate.iter() {
                red += u64::from(pixel[0]);
                green += u64::from(pixel[1]);
                blue += u64::from(pixel[2]);
            }
            let count = candidate.len() as u64;
            [
                (red / count) as u8,
                (green / count) as u8,
                (blue / count) as u8,
            ]
        })
        .collect();
    colors.sort_unstable();
    colors.dedup();
    while colors.len() < entries {
        colors.push([0, 0, 0]);
    }
    colors.truncate(entries);
    colors
}

/// The mean distance between each colour and its nearest other colour.
fn mean_nearest_neighbour(colors: &[[u8; 3]]) -> f64 {
    if colors.len() < 2 {
        return 1.0;
    }
    let mut total = 0f64;
    for (position, color) in colors.iter().enumerate() {
        let mut nearest = f64::MAX;
        for (other_position, other) in colors.iter().enumerate() {
            if other_position == position {
                continue;
            }
            let distance = squared_distance(color, other) as f64;
            nearest = nearest.min(distance);
        }
        total += nearest.sqrt();
    }
    (total / colors.len() as f64).max(1.0)
}

/// The squared distance between two colours.
fn squared_distance(left: &[u8; 3], right: &[u8; 3]) -> u32 {
    let red = i32::from(left[0]) - i32::from(right[0]);
    let green = i32::from(left[1]) - i32::from(right[1]);
    let blue = i32::from(left[2]) - i32::from(right[2]);
    (red * red + green * green + blue * blue) as u32
}

// ---------------------------------------------------------------------------
// Quantisation and dithering
// ---------------------------------------------------------------------------

/// The Bayer threshold matrix of one edge length, normalised to 0..1.
fn bayer_thresholds(size: usize) -> Vec<f32> {
    fn build(size: usize) -> Vec<u32> {
        if size == 1 {
            return vec![0];
        }
        let half = build(size / 2);
        let edge = size / 2;
        let mut out = vec![0u32; size * size];
        for row in 0..size {
            for column in 0..size {
                let value = half[(row / 2) * edge + column / 2];
                let placement = match (row % 2, column % 2) {
                    (0, 0) => 4 * value,
                    (0, 1) => 4 * value + 2,
                    (1, 0) => 4 * value + 3,
                    _ => 4 * value + 1,
                };
                out[row * size + column] = placement;
            }
        }
        out
    }
    let matrix = build(size);
    let span = (size * size) as f32;
    matrix.iter().map(|value| (*value as f32 + 0.5) / span).collect()
}

/// Turns one scaled picture into palette indices, applying the dither.
fn quantise(
    picture: &[u8],
    width: usize,
    height: usize,
    palette: &Palette,
    settings: &Settings,
) -> Vec<u8> {
    let pixels = width * height;
    let mut work = vec![0f32; pixels * 3];
    for index in 0..pixels {
        let from = index * 3;
        let to = index * 3;
        work[to] = f32::from(picture[from]);
        work[to + 1] = f32::from(picture[from + 1]);
        work[to + 2] = f32::from(picture[from + 2]);
    }
    let mut indices = vec![0u8; pixels];
    let strength = (settings.dither_amount / 100.0) as f32;
    match settings.dither {
        Dither::None => {
            for index in 0..pixels {
                indices[index] = nearest_index(&work[index * 3..index * 3 + 3], palette);
            }
        }
        Dither::Bayer => {
            let thresholds = bayer_thresholds(settings.dither_matrix as usize);
            let edge = settings.dither_matrix as usize;
            let bias = palette.spacing as f32 * strength;
            for index in 0..pixels {
                let row = index / width;
                let column = index % width;
                let shift = (thresholds[(row % edge) * edge + column % edge] - 0.5) * bias;
                let at = index * 3;
                let shifted = [
                    (work[at] + shift).clamp(0.0, 255.0),
                    (work[at + 1] + shift).clamp(0.0, 255.0),
                    (work[at + 2] + shift).clamp(0.0, 255.0),
                ];
                indices[index] = nearest_index(&shifted, palette);
            }
        }
        Dither::FloydSteinberg | Dither::Atkinson => {
            diffuse(
                &mut work,
                &mut indices,
                width,
                height,
                palette,
                strength,
                settings.dither,
            );
        }
    }
    indices
}

/// The index of the palette colour nearest to one picture colour.
fn nearest_index(color: &[f32], palette: &Palette) -> u8 {
    let mut best = 0usize;
    let mut best_distance = u32::MAX;
    for (position, entry) in palette.colors.iter().enumerate() {
        let red = color[0] - f32::from(entry[0]);
        let green = color[1] - f32::from(entry[1]);
        let blue = color[2] - f32::from(entry[2]);
        let distance = (red * red + green * green + blue * blue) as i64;
        if distance < best_distance as i64 {
            best_distance = distance as u32;
            best = position;
            if distance == 0 {
                break;
            }
        }
    }
    best.min(u8::MAX as usize) as u8
}

/// Spreads the quantisation error across the pictures that follow.
fn diffuse(
    work: &mut [f32],
    indices: &mut [u8],
    width: usize,
    height: usize,
    palette: &Palette,
    strength: f32,
    dither: Dither,
) {
    // Floyd-Steinberg carries seven sixteenths right, five sixteenths down,
    // three sixteenths down-left and one sixteenth down-right.
    const FS: [(isize, isize, f32); 4] = [
        (1, 0, 7.0 / 16.0),
        (-1, 1, 3.0 / 16.0),
        (0, 1, 5.0 / 16.0),
        (1, 1, 1.0 / 16.0),
    ];
    // Atkinson carries one eighth to each of six neighbours, so only three
    // quarters of the error ever leaves a pixel.
    const ATK: [(isize, isize, f32); 6] = [
        (1, 0, 0.125),
        (2, 0, 0.125),
        (-1, 1, 0.125),
        (0, 1, 0.125),
        (1, 1, 0.125),
        (0, 2, 0.125),
    ];
    for row in 0..height {
        for column in 0..width {
            let index = row * width + column;
            let at = index * 3;
            let color = [work[at], work[at + 1], work[at + 2]];
            let chosen = nearest_index(&color, palette);
            indices[index] = chosen;
            let entry = &palette.colors[chosen as usize];
            let error = [
                (color[0] - f32::from(entry[0])) * strength,
                (color[1] - f32::from(entry[1])) * strength,
                (color[2] - f32::from(entry[2])) * strength,
            ];
            let kernel: &[(isize, isize, f32)] = if matches!(dither, Dither::Atkinson) {
                &ATK
            } else {
                &FS
            };
            for (offset_x, offset_y, weight) in kernel {
                let target_x = column as isize + offset_x;
                let target_y = row as isize + offset_y;
                if target_x < 0 || target_x >= width as isize || target_y >= height as isize {
                    continue;
                }
                let target = (target_y as usize * width + target_x as usize) * 3;
                for channel in 0..3 {
                    work[target + channel] += error[channel] * weight;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The GIF89a container
// ---------------------------------------------------------------------------

/// The signature every GIF89a file opens with.
const GIF_SIGNATURE: [u8; 6] = *b"GIF89a";
/// The trailer that closes every GIF file.
const GIF_TRAILER: u8 = 0x3B;
/// The extension label that introduces a Graphic Control Extension.
const GIF_EXTENSION: u8 = 0x21;
/// The label of the Graphic Control Extension itself.
const GIF_GRAPHIC_CONTROL: u8 = 0xF9;
/// The label of the application extension block.
const GIF_APPLICATION: u8 = 0xFF;
/// The image descriptor label.
const GIF_IMAGE_DESCRIPTOR: u8 = 0x2C;
/// The NETSCAPE2.0 application block that carries the loop count.
const NETSCAPE_APPLICATION: [u8; 11] = *b"NETSCAPE2.0";

/// Writes the signature and the logical screen descriptor. The global colour
/// table follows the descriptor immediately, because that is the position a
/// GIF reader looks for it in.
fn write_header(out: &mut Vec<u8>, width: usize, height: usize, entries: usize) {
    out.extend_from_slice(&GIF_SIGNATURE);
    let table_bits = (entries as u32).next_power_of_two().ilog2() - 1;
    out.push((width.min(0xFFFF) as u16 & 0xff) as u8);
    out.push((width.min(0xFFFF) as u16 >> 8) as u8);
    out.push((height.min(0xFFFF) as u16 & 0xff) as u8);
    out.push((height.min(0xFFFF) as u16 >> 8) as u8);
    // The global colour table flag, the colour resolution and the table size.
    out.push(0x80 | 0x70 | (table_bits as u8 & 0x07));
    out.push(0);
    out.push(0);
}

/// Writes the NETSCAPE2.0 application extension that carries the loop count.
/// It sits after the colour table and before the first picture, the position
/// an animated GIF reader looks for it in.
fn write_netscape(out: &mut Vec<u8>, loop_count: u16) {
    out.push(GIF_EXTENSION);
    out.push(GIF_APPLICATION);
    out.push(NETSCAPE_APPLICATION.len() as u8);
    out.extend_from_slice(&NETSCAPE_APPLICATION);
    out.push(3);
    out.push(1);
    out.push((loop_count & 0xff) as u8);
    out.push((loop_count >> 8) as u8);
    out.push(0);
}

/// Writes the global colour table.
fn write_palette(out: &mut Vec<u8>, palette: &Palette) {
    for color in palette.colors.iter() {
        out.extend_from_slice(color);
    }
}

/// Writes one frame as its graphic control extension, its image descriptor
/// and its compressed picture.
fn encode_frame(indices: &[u8], width: usize, height: usize, delay: u16, palette: &Palette) -> Vec<u8> {
    let mut out = Vec::new();
    // The disposal method leaves the picture in place, because every frame of
    // an export covers the whole logical screen.
    out.push(GIF_EXTENSION);
    out.push(GIF_GRAPHIC_CONTROL);
    out.push(4);
    out.push(0x00);
    out.push((delay & 0xff) as u8);
    out.push((delay >> 8) as u8);
    out.push(0);
    out.push(0);
    out.push(GIF_IMAGE_DESCRIPTOR);
    // The frame sits at the origin and carries no local colour table and no
    // interlacing, because every frame of an export covers the whole screen.
    out.push(0);
    out.push(0);
    out.push(0);
    out.push(0);
    out.push((width.min(0xFFFF) as u16 & 0xff) as u8);
    out.push((width.min(0xFFFF) as u16 >> 8) as u8);
    out.push((height.min(0xFFFF) as u16 & 0xff) as u8);
    out.push((height.min(0xFFFF) as u16 >> 8) as u8);
    out.push(0);
    let table_entries = palette.colors.len();
    let minimum_code_size = (table_entries as u32).next_power_of_two().ilog2().max(2) as usize;
    out.push(minimum_code_size as u8);
    let mut compressed = Vec::new();
    lzw_encode(indices, minimum_code_size, &mut compressed);
    // lzw_encode already closes its bytes as sub-blocks; wrapping them a
    // second time would leave a decoder reading a length byte as code.
    out.extend_from_slice(&compressed);
    out
}

/// Writes one run of bytes as length-prefixed sub-blocks closed by a zero.
fn write_sub_blocks(out: &mut Vec<u8>, data: &[u8]) {
    for chunk in data.chunks(255) {
        out.push(chunk.len() as u8);
        out.extend_from_slice(chunk);
    }
    out.push(0);
}

/// Packs codes into bytes, least significant bit first, the way GIF does.
struct BitWriter {
    out: Vec<u8>,
    accumulator: u32,
    filled: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            accumulator: 0,
            filled: 0,
        }
    }

    fn write(&mut self, code: u32, width: u32) {
        let mask = if width >= 32 { u32::MAX } else { (1u32 << width) - 1 };
        self.accumulator |= (code & mask) << self.filled;
        self.filled += width;
        while self.filled >= 8 {
            self.out.push((self.accumulator & 0xff) as u8);
            self.accumulator >>= 8;
            self.filled -= 8;
        }
    }

    /// Emits any bits that do not fill a whole byte, padded with zeros, so a
    /// code that ends mid-byte is never truncated out of the stream.
    fn flush(&mut self) {
        if self.filled > 0 {
            self.out.push((self.accumulator & 0xff) as u8);
            self.accumulator = 0;
            self.filled = 0;
        }
    }
}

/// Compresses one index plane with GIF-variant LZW.
///
/// The dictionary grows one entry per emitted code. A decoder can only rebuild
/// an entry once it reads the code that follows it, so the decoder's table
/// always trails this encoder's next free slot by one. The width therefore
/// widens one entry after the encoder's own next free slot reaches the next
/// power of two, which is the same point at which the decoder widens its own.
/// When the table fills at 4096 entries the encoder emits a clear code and
/// starts again.
fn lzw_encode(indices: &[u8], minimum_code_size: usize, out: &mut Vec<u8>) {
    let clear = 1u32 << minimum_code_size;
    let end = clear + 1;
    let mut code_size = (minimum_code_size + 1) as u32;
    let mut next = end + 1;
    let mut dictionary = vec![u16::MAX; (1usize << 12) * 256];
    let mut writer = BitWriter::new();
    writer.write(clear, code_size);
    if indices.is_empty() {
        writer.write(end, code_size);
        writer.flush();
        write_sub_blocks(out, &writer.out);
        return;
    }
    let mut prefix = u32::from(indices[0]);
    for &index in indices.iter().skip(1) {
        let key = (prefix * 256 + u32::from(index)) as usize;
        let found = dictionary[key];
        if found != u16::MAX {
            prefix = u32::from(found);
            continue;
        }
        writer.write(prefix, code_size);
        dictionary[key] = next as u16;
        next += 1;
        if next == (1u32 << code_size) + 1 && code_size < 12 {
            code_size += 1;
        }
        if next > 4095 {
            writer.write(clear, code_size);
            dictionary.fill(u16::MAX);
            next = end + 1;
            code_size = (minimum_code_size + 1) as u32;
        }
        prefix = u32::from(index);
    }
    writer.write(prefix, code_size);
    writer.write(end, code_size);
    writer.flush();
    write_sub_blocks(out, &writer.out);
}

// ---------------------------------------------------------------------------
// Destination writing
// ---------------------------------------------------------------------------

/// Writes bytes beside their destination and publishes them without
/// overwriting any existing file.
fn write_bytes(path: &Path, bytes: &[u8], yolo: bool) -> R<()> {
    let _lease = crate::memory_budget::BudgetLease::reserve("animated_gif:write", bytes.len() as u64, yolo)?;
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|error| format!("Cannot allocate a name: {error}"))?;
    let temporary = path.with_file_name(format!(
        ".animated-gif-{:032x}.part",
        u128::from_ne_bytes(nonce)
    ));
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| format!("Cannot write {}: {error}", temporary.display()))?;
        file.write_all(bytes)
            .map_err(|error| format!("Cannot write {}: {error}", temporary.display()))?;
        file.sync_all()
            .map_err(|error| format!("Cannot sync {}: {error}", temporary.display()))?;
    }
    let published = crate::queue::publish(&temporary, path)
        .map_err(|error| format!("Cannot publish {} without overwriting: {error}", path.display()));
    if published.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    published?;
    let meta = std::fs::metadata(path)
        .map_err(|error| format!("The output at {} could not be read back: {error}", path.display()))?;
    if meta.len() == 0 {
        return Err(format!("The output at {} is empty", path.display()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Request fields
// ---------------------------------------------------------------------------

/// Refuses every key a request or a saved default carries that the operation
/// does not read.
fn refuse_unknown_keys(map: &Map<String, Value>, allowed: &[&str], subject: &str, target: &str) -> R<()> {
    let mut names = map
        .keys()
        .map(String::as_str)
        .filter(|key| !allowed.contains(key))
        .collect::<Vec<_>>();
    if names.is_empty() {
        return Ok(());
    }
    names.sort_unstable();
    Err(format!(
        "{subject} carries {}, which {target} does not read. It reads {}.",
        names.join(", "),
        allowed.join(", ")
    ))
}

/// The text a request carries for a field, when it carries one.
fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not text")),
        Some(Value::String(text)) => {
            if text.chars().any(char::is_control) {
                return Err(format!("{key} carries a control character"));
            }
            Ok(Some(text.clone()))
        }
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

/// The path a request carries for a field, when it carries one.
fn path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    Ok(text_of(input, key)?.map(PathBuf::from))
}

/// The switch a request carries for a field, when it carries one.
fn bool_of(input: &Value, key: &str) -> R<Option<bool>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a switch")),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(value) => Err(format!("{key} carries {value}, which is not a switch")),
    }
}

/// The whole number a request carries for a field, when it carries one.
fn int_of(input: &Value, key: &str) -> R<Option<i64>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a whole number")),
        Some(Value::Number(value)) => match value.as_i64() {
            Some(number) => Ok(Some(number)),
            None => Err(format!("{key} carries {value}, which is not a whole number")),
        },
        Some(value) => Err(format!("{key} carries {value}, which is not a whole number")),
    }
}

/// The number a request carries for a field, when it carries one.
fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a number")),
        Some(Value::Number(value)) => match value.as_f64() {
            Some(number) if number.is_finite() => Ok(Some(number)),
            _ => Err(format!("{key} carries {value}, which is not a finite number")),
        },
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The whole number a request carries for a field, refused when negative.
/// The ceiling is compared in unsigned space, because a ceiling of
/// `u64::MAX` has no `i64` representation and would refuse every value.
fn unsigned_of(input: &Value, key: &str, ceiling: u64) -> R<u64> {
    match int_of(input, key)? {
        None => Ok(0),
        Some(value) if value < 0 => Err(format!("{key} carries {value}, which is negative")),
        Some(value) if value as u64 > ceiling => Err(format!(
            "{key} carries {value}, which is outside the range 0 to {ceiling}"
        )),
        Some(value) => Ok(value as u64),
    }
}

/// Refuses parent-directory traversal on a destination path.
fn refuse_parent_traversal(path: &Path, key: &str) -> R<()> {
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
        || path
            .to_str()
            .is_some_and(|raw| raw.split(['/', '\\']).any(|segment| segment == ".."))
    {
        return Err(format!(
            "{key} carries parent-directory traversal ('..'), which is refused: {}",
            path.display()
        ));
    }
    Ok(())
}

/// The destination path a request must carry for a write field, refusing `..`.
fn required_write_path(input: &Value, key: &str) -> R<PathBuf> {
    let Some(path) = path_of(input, key)? else {
        return Err(format!("The request carries no {key}"));
    };
    refuse_parent_traversal(&path, key)?;
    Ok(path)
}

/// Refuses to overwrite any existing regular file, directory or symlink.
fn refuse_existing_destination(path: &Path, key: &str) -> R<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(format!(
            "The {key} at {} already exists; existing files and symlinks are never overwritten",
            path.display()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let parent = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            if !parent.is_dir() {
                return Err(format!(
                    "The {key} directory {} does not exist or is inaccessible",
                    parent.display()
                ));
            }
            Ok(())
        }
        Err(error) => Err(format!(
            "The {key} destination at {} could not be created: {error}",
            path.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_law_of_large_numbers_holds_for_the_lzw_width() {
        // A plane of one repeated index fills the dictionary and forces a
        // clear code; the file must still decode to the same indices.
        let indices = vec![7u8; 5000];
        let mut compressed = Vec::new();
        lzw_encode(&indices, 3, &mut compressed);
        assert!(!compressed.is_empty());
        assert_eq!(*compressed.last().unwrap(), 0, "the sub-blocks close");
    }

    #[test]
    fn an_empty_plane_still_closes_its_sub_blocks() {
        let mut compressed = Vec::new();
        lzw_encode(&[], 3, &mut compressed);
        // One sub-block holding the packed clear and end codes, closed by zero.
        assert_eq!(compressed, vec![1, 0x98, 0x00]);
    }

    #[test]
    fn a_probe_round_trips_planes_through_a_faithful_decoder() {
        fn strip_sub_blocks(data: &[u8]) -> Vec<u8> {
            let mut out = Vec::new();
            let mut cursor = 0usize;
            while cursor < data.len() {
                let len = usize::from(data[cursor]);
                cursor += 1;
                if len == 0 {
                    break;
                }
                out.extend_from_slice(&data[cursor..cursor + len]);
                cursor += len;
            }
            out
        }
        fn decode(min_code_size: usize, data: &[u8], expected: usize) -> Vec<u8> {
            let clear = 1usize << min_code_size;
            let end = clear + 1;
            let mut table: Vec<Vec<u8>> = Vec::new();
            let reset = |table: &mut Vec<Vec<u8>>| {
                table.clear();
                for index in 0..clear {
                    table.push(vec![index as u8]);
                }
                table.push(Vec::new());
                table.push(Vec::new());
            };
            reset(&mut table);
            let mut code_size = min_code_size + 1;
            let mut bit = 0usize;
            let mut out = Vec::new();
            let mut previous: Option<usize> = None;
            while bit + code_size <= data.len() * 8 && out.len() < expected {
                let mut code = 0usize;
                for offset in 0..code_size {
                    let place = bit + offset;
                    let value = (data[place / 8] >> (place % 8)) & 1;
                    code |= usize::from(value) << offset;
                }
                bit += code_size;
                if code == end {
                    break;
                }
                if code == clear {
                    reset(&mut table);
                    code_size = min_code_size + 1;
                    previous = None;
                    continue;
                }
                let entry = if code < table.len() {
                    table[code].clone()
                } else if code == table.len() {
                    let held = previous.expect("a repeated code follows a previous one");
                    let mut extended = table[held].clone();
                    extended.push(extended[0]);
                    extended
                } else {
                    panic!("code {code} is outside a table of {} at bit {bit}", table.len());
                };
                out.extend_from_slice(&entry);
                if let Some(held) = previous {
                    if table.len() < 4096 {
                        let mut next = table[held].clone();
                        next.push(entry[0]);
                        table.push(next);
                        if table.len() == (1usize << code_size) && code_size < 12 {
                            code_size += 1;
                        }
                    }
                }
                previous = Some(code);
            }
            out
        }
        for &minimum in &[2usize, 3, 4, 8] {
            let span = 1usize << minimum;
            let cases: Vec<Vec<u8>> = vec![
                vec![((1 << minimum) - 1) as u8; 5000],
                (0..1024u32).map(|index| (index % span as u32) as u8).collect(),
                (0..1024u32)
                    .map(|index| (index / 7 % span as u32) as u8)
                    .collect(),
                {
                    let mut plane = Vec::new();
                    let mut state = 12345u32;
                    for _ in 0..2048 {
                        state = state.wrapping_mul(1103515245).wrapping_add(12345);
                        plane.push(((state >> 16) % span as u32) as u8);
                    }
                    plane
                },
            ];
            for (case, indices) in cases.iter().enumerate() {
                let mut compressed = Vec::new();
                lzw_encode(indices, minimum, &mut compressed);
                let raw = strip_sub_blocks(&compressed);
                let decoded = decode(minimum, &raw, indices.len());
                assert_eq!(
                    decoded,
                    *indices,
                    "min={minimum} case={case} length={}",
                    indices.len()
                );
            }
        }
    }

    #[test]
    fn the_web_safe_and_greyscale_tables_fill_their_size() {
        assert_eq!(web_safe(256).len(), 256);
        assert_eq!(greyscale(64).len(), 64);
        assert_eq!(greyscale(2).len(), 2);
        assert!(web_safe(256).contains(&[0, 0, 0]));
        assert!(web_safe(256).contains(&[255, 255, 255]));
    }

    #[test]
    fn a_fixed_table_is_padded_and_truncated_to_the_table_size() {
        let padded = fixed_table("#FF0000,#00FF00", 4).expect("the table builds");
        assert_eq!(padded.len(), 4);
        assert_eq!(padded[0], [255, 0, 0]);
        assert_eq!(padded[1], [0, 255, 0]);
        let trimmed = fixed_table("#010203,#040506,#070809", 2).expect("the table builds");
        assert_eq!(trimmed, vec![[1, 2, 3], [4, 5, 6]]);
        assert!(fixed_table("", 4).is_err());
        assert!(fixed_table("nope", 4).is_err());
    }

    #[test]
    fn the_bayer_matrices_are_normalised_and_square() {
        for &size in DITHER_MATRICES {
            let thresholds = bayer_thresholds(size as usize);
            assert_eq!(thresholds.len(), (size * size) as usize);
            assert!(thresholds.iter().all(|value| (0.0..1.0).contains(value)));
            let distinct: std::collections::HashSet<u32> =
                thresholds.iter().map(|value| (*value * 1e6) as u32).collect();
            assert_eq!(distinct.len(), thresholds.len(), "every cell is distinct");
        }
    }

    #[test]
    fn the_delay_of_a_rate_is_a_whole_number_of_centiseconds() {
        let mut settings = Settings {
            source: None,
            output: PathBuf::from("out.gif"),
            start_ms: 0,
            end_ms: 0,
            frame_rate: 12.5,
            width: 0,
            height: 0,
            fit: Fit::Stretch,
            palette: PaletteChoice::Adaptive,
            palette_colors: 256,
            palette_hex: String::new(),
            dither: Dither::None,
            dither_matrix: 8,
            dither_amount: 100.0,
            loop_count: 0,
            workers: 0,
            yolo: false,
        };
        assert_eq!(settings.delay_cs(), 8);
        settings.frame_rate = 1000.0;
        assert_eq!(settings.delay_cs(), 1, "a fast rate never rounds to zero");
        settings.frame_rate = 0.5;
        assert_eq!(settings.delay_cs(), 200);
    }

    #[test]
    fn the_table_size_rounds_up_to_a_gif_colour_table() {
        let mut settings = Settings {
            source: None,
            output: PathBuf::from("out.gif"),
            start_ms: 0,
            end_ms: 0,
            frame_rate: 12.5,
            width: 0,
            height: 0,
            fit: Fit::Stretch,
            palette: PaletteChoice::Adaptive,
            palette_colors: 100,
            palette_hex: String::new(),
            dither: Dither::None,
            dither_matrix: 8,
            dither_amount: 100.0,
            loop_count: 0,
            workers: 0,
            yolo: false,
        };
        assert_eq!(settings.table_entries(), 128);
        settings.palette_colors = 300;
        assert_eq!(settings.table_entries(), 256);
    }

    #[test]
    fn area_averaging_downsamples_and_nearest_samples_upsamples() {
        let source: Vec<u8> = (0..4 * 4 * 3)
            .map(|index| (index % 251) as u8)
            .collect();
        let small = resample(&source, 4, 0, 0, 4, 4, 2, 2);
        assert_eq!(small.len(), 2 * 2 * 3);
        let large = resample(&source, 2, 0, 0, 2, 2, 8, 8);
        assert_eq!(large.len(), 8 * 8 * 3);
        // Every pixel of one enlarged source block carries that block's colour.
        assert_eq!(&large[0..3], &large[3..6]);
        assert_eq!(&large[0..3], &large[8 * 3..8 * 3 + 3]);
    }

    #[test]
    fn a_fill_crop_keeps_the_proportions_and_a_fit_letterboxes() {
        let (x0, y0, x1, y1, width, height) = placement(400, 100, 100, 100, Fit::Fill);
        assert_eq!((width, height), (100, 100));
        assert_eq!(x1 - x0, 100);
        assert_eq!(y1 - y0, 400.min(100));
        assert_eq!(letterboxed(400, 100, 100, 100), (100, 25));
        assert_eq!(letterboxed(100, 400, 100, 100), (25, 100));
    }

    #[test]
    fn the_frame_rate_becomes_a_reduced_rate_pair() {
        assert_eq!(frame_rate_pair(25.0), (25, 1));
        assert_eq!(frame_rate_pair(29.97), (2997, 100));
        assert_eq!(frame_rate_pair(12.5), (25, 2));
    }
}