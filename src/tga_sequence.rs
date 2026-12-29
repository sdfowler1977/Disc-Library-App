//! Targa image-sequence export.
//!
//! The exporter writes a run of Targa pictures from a media or still source,
//! or from a timeline edit that draws its pictures from reels. Every picture
//! is a truecolour Targa at 24 or 32 bits per pixel, written either raw or
//! with run-length compression, at a chosen image origin and pixel order, and
//! named under a caller-chosen template, padding and start number.
//!
//! The picture data is read through the shared source reader, so every source
//! the product can read is a source this exporter can write, and the
//! authoritative 16-bit RGBA plane of each picture is what carries into the
//! 8-bit Targa samples.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

/// The name the operation carries in the catalog.
pub const OPERATION_NAME: &str = "tga_sequence_export";

/// The pixel depths an export writes. A 32-bit picture carries an alpha
/// channel; a 24-bit picture does not.
pub const BIT_DEPTHS: [&str; 2] = ["24", "32"];

/// The image origins an export writes.
pub const ORIGINS: [&str; 2] = ["bottom_left", "top_left"];

/// The pixel orders an export writes.
pub const ORDERS: [&str; 2] = ["left_right", "right_left"];

/// The ways exported colour relates to the alpha channel of a picture.
pub const ALPHA_MODES: [&str; 5] = ["keep", "opaque", "straight", "premultiplied", "discard"];

/// The ways a source stores colour against its own alpha channel.
pub const SOURCE_ALPHA_MODES: [&str; 3] = ["auto", "straight", "premultiplied"];

/// The Targa image type of a raw truecolour picture.
const IMAGE_TYPE_UNCOMPRESSED: u8 = 2;

/// The Targa image type of a run-length encoded truecolour picture.
const IMAGE_TYPE_RUN_LENGTH: u8 = 10;

/// The descriptor bit that marks a top-left image origin.
const DESCRIPTOR_ORIGIN_TOP: u8 = 0x20;

/// The descriptor bit that marks a right-to-left pixel order. Bit 4 carries
/// the order; bits 6 and 7 belong to the interleaving field, so a higher bit
/// here would falsely declare an interleaved picture.
const DESCRIPTOR_ORDER_RIGHT: u8 = 0x10;

/// The largest number of pixels one run-length packet carries.
const RLE_PACKET_PIXELS: usize = 128;

/// The number of digits the frame number is padded to when the request leaves
/// the padding unset.
const DEFAULT_NUMBER_PADDING: usize = 4;

/// The largest field width a numbering template or padding may carry, which
/// is the number of decimal digits a 64-bit frame number needs.
const MAX_NUMBER_PADDING: usize = 20;

/// The Targa image type of the raw truecolour picture.
const FILE_EXTENSION: &str = "tga";

/// Monotonic counter that keeps staging and backup file names unique inside
/// one process, so concurrent exports never collide on a temporary name.
static STAGE_NONCE: AtomicUsize = AtomicUsize::new(0);

/// True when the caller asked for cancellation or the process-wide shutdown
/// flag was raised (the native GUI and CLI interruption signal).
fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) || disc_os_ffi::fs::shutdown_requested()
}

/// Refuse to continue when cancellation has been requested.
fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), String> {
    if is_cancelled(cancel) {
        Err(format!("{OPERATION_NAME}: cancelled"))
    } else {
        Ok(())
    }
}

/// The pixel depth of an exported picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitDepth {
    /// Twenty-four bits per pixel: blue, green and red, one byte each.
    Depth24,
    /// Thirty-two bits per pixel: blue, green, red and alpha, one byte each.
    Depth32,
}

impl BitDepth {
    /// The bits per pixel the depth carries.
    pub fn bits(self) -> usize {
        match self {
            BitDepth::Depth24 => 24,
            BitDepth::Depth32 => 32,
        }
    }

    /// The bytes one pixel occupies in the file.
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            BitDepth::Depth24 => 3,
            BitDepth::Depth32 => 4,
        }
    }

    /// The number of alpha bits the descriptor declares.
    pub fn alpha_bits(self) -> u8 {
        match self {
            BitDepth::Depth24 => 0,
            BitDepth::Depth32 => 8,
        }
    }

    /// The depth a request names.
    pub fn from_text(text: &str) -> Option<BitDepth> {
        match text.trim() {
            "24" => Some(BitDepth::Depth24),
            "32" => Some(BitDepth::Depth32),
            _ => None,
        }
    }
}

/// The corner of the picture the first stored pixel row belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// The first stored row is the bottom row of the picture.
    BottomLeft,
    /// The first stored row is the top row of the picture.
    TopLeft,
}

impl Origin {
    /// The origin a request names.
    pub fn from_text(text: &str) -> Option<Origin> {
        match text.trim() {
            "bottom_left" => Some(Origin::BottomLeft),
            "top_left" => Some(Origin::TopLeft),
            _ => None,
        }
    }
}

/// The direction the pixels of one stored row run in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Pixels run from the left edge to the right edge.
    LeftToRight,
    /// Pixels run from the right edge to the left edge.
    RightToLeft,
}

impl Order {
    /// The order a request names.
    pub fn from_text(text: &str) -> Option<Order> {
        match text.trim() {
            "left_right" => Some(Order::LeftToRight),
            "right_left" => Some(Order::RightToLeft),
            _ => None,
        }
    }
}

/// The way exported colour relates to the alpha channel of a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    /// Write the source colour and the source alpha channel unchanged.
    Keep,
    /// Write every pixel fully opaque.
    Opaque,
    /// Write straight, unassociated colour.
    Straight,
    /// Write colour premultiplied by the alpha channel.
    Premultiplied,
    /// Composite the picture over the background colour and write it opaque.
    Discard,
}

impl AlphaMode {
    /// The mode a request names.
    pub fn from_text(text: &str) -> Option<AlphaMode> {
        match text.trim() {
            "keep" => Some(AlphaMode::Keep),
            "opaque" => Some(AlphaMode::Opaque),
            "straight" => Some(AlphaMode::Straight),
            "premultiplied" => Some(AlphaMode::Premultiplied),
            "discard" => Some(AlphaMode::Discard),
            _ => None,
        }
    }
}

/// The way a source stores colour against its own alpha channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceAlpha {
    /// Take the source colour as straight.
    Auto,
    /// The source colour is straight, unassociated.
    Straight,
    /// The source colour is already multiplied by its alpha channel.
    Premultiplied,
}

impl SourceAlpha {
    /// The mode a request names.
    pub fn from_text(text: &str) -> Option<SourceAlpha> {
        match text.trim() {
            "auto" => Some(SourceAlpha::Auto),
            "straight" => Some(SourceAlpha::Straight),
            "premultiplied" => Some(SourceAlpha::Premultiplied),
            _ => None,
        }
    }
}

/// One picture the exporter writes, with the number it carries and the source
/// picture it is read from.
#[derive(Clone, Debug)]
struct PlannedFrame {
    /// The number the picture carries in its name.
    number: i64,
    /// The path the picture is written to.
    path: PathBuf,
    /// The source the picture is read from.
    source: PathBuf,
    /// The zero-based frame index inside that source.
    source_frame: u64,
}

/// What a caller asked the exporter to write.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The media or still picture the sequence is read from.
    pub source: Option<PathBuf>,
    /// The timeline edit the sequence is read from.
    pub timeline: Option<PathBuf>,
    /// The path each reel of a timeline resolves to.
    pub reels: BTreeMap<String, PathBuf>,
    /// The output path, template or directory the pictures are written under.
    pub output: PathBuf,
    /// The number of digits the frame number is padded to.
    pub number_padding: usize,
    /// The number the first picture carries.
    pub start_number: i64,
    /// The first frame index the sequence starts at.
    pub frame_start: u64,
    /// The last frame index the sequence ends at, or zero for the end.
    pub frame_end: u64,
    /// The number of frames the sequence carries, or zero for the end.
    pub frame_count: u64,
    /// The frame rate the sequence is written at, when the request names one.
    pub frame_rate: Option<disc_library::timeline_edl::Rational>,
    /// The pixel depth of every picture.
    pub bit_depth: BitDepth,
    /// How exported colour relates to the alpha channel.
    pub alpha: AlphaMode,
    /// How the source stores colour against its own alpha channel.
    pub source_alpha: SourceAlpha,
    /// Whether pictures are written with run-length compression.
    pub rle: bool,
    /// The corner the first stored pixel row belongs to.
    pub origin: Origin,
    /// The direction the pixels of one stored row run in.
    pub order: Order,
    /// The colour a discarded alpha channel composites over.
    pub background: [u8; 3],
    /// The number of workers the export runs at, or zero for the host count.
    pub workers: usize,
    /// Whether the resource budgets are lifted.
    pub yolo: bool,
}

impl Settings {
    /// Resolves the effective worker count: an explicit positive worker count
    /// is honored directly per R16 without artificial clamping, while `0`
    /// selects the host's measured CPU core count so automatic and YOLO runs
    /// use all available CPU cores.
    pub fn effective_workers(&self) -> usize {
        if self.workers == 0 {
            disc_library::memory_budget::host_cpu_cores().max(1)
        } else {
            self.workers
        }
    }
}

/// The measured result of an export.
#[derive(Debug)]
pub struct Report {
    /// The source the sequence was read from.
    pub source: String,
    /// The timeline the sequence was read from, when there is one.
    pub timeline: Option<String>,
    /// The frame rate the sequence was written at.
    pub frame_rate: (i64, i64),
    /// The source frame rate the pictures were re-timed from.
    pub source_frame_rate: (i64, i64),
    /// The pixel depth of every picture.
    pub bit_depth: usize,
    /// Whether the pictures carry run-length compression.
    pub rle: bool,
    /// The image origin the pictures carry.
    pub origin: &'static str,
    /// The pixel order the pictures carry.
    pub order: &'static str,
    /// The alpha relation the pictures carry.
    pub alpha: &'static str,
    /// The width of every picture in pixels.
    pub width: u32,
    /// The height of every picture in pixels.
    pub height: u32,
    /// The workers the export ran at.
    pub workers: usize,
    /// Whether the resource budgets were lifted.
    pub yolo: bool,
    /// The number of pictures written.
    pub frames: usize,
    /// The bytes written across every picture.
    pub bytes_written: u64,
    /// The path, number and size of every picture written, in order.
    pub files: Vec<WrittenFile>,
}

/// One picture the exporter wrote.
#[derive(Debug)]
pub struct WrittenFile {
    /// The path the picture was written to.
    pub path: PathBuf,
    /// The number the picture carries in its name.
    pub number: i64,
    /// The zero-based frame index the picture was read from.
    pub source_frame: u64,
    /// The bytes the picture occupies.
    pub bytes: u64,
}

impl Report {
    /// The measured result as a JSON value.
    pub fn to_json(&self) -> Value {
        json!({
            "operation": OPERATION_NAME,
            "source": self.source,
            "timeline": self.timeline.clone().map(Value::from),
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "bit_depth": self.bit_depth,
            "rle": self.rle,
            "origin": self.origin,
            "order": self.order,
            "alpha": self.alpha,
            "frame_rate": [self.frame_rate.0, self.frame_rate.1],
            "source_frame_rate": [self.source_frame_rate.0, self.source_frame_rate.1],
            "workers": self.workers,
            "yolo": self.yolo,
            "bytes_written": self.bytes_written,
            "files": self.files.iter().map(|file| json!({
                "path": file.path.to_string_lossy(),
                "number": file.number,
                "source_frame": file.source_frame,
                "bytes": file.bytes,
            })).collect::<Vec<_>>(),
        })
    }
}

/// Reads a whole-number field of a request.
fn int_of(input: &Value, key: &str) -> Result<Option<i64>, String> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a whole number")),
        Some(Value::Number(value)) => match value.as_i64() {
            Some(number) => Ok(Some(number)),
            None => Err(format!(
                "{key} carries {value}, which is not a whole number"
            )),
        },
        Some(value) => Err(format!(
            "{key} carries {value}, which is not a whole number"
        )),
    }
}

/// Reads a boolean field of a request.
fn bool_of(input: &Value, key: &str) -> Result<Option<bool>, String> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a boolean")),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(value) => Err(format!("{key} carries {value}, which is not a boolean")),
    }
}

/// Reads a text field of a request.
fn text_of(input: &Value, key: &str) -> Result<Option<String>, String> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

/// Reads a path field of a request.
fn path_of(input: &Value, key: &str) -> Result<Option<PathBuf>, String> {
    let Some(text) = text_of(input, key)? else {
        return Ok(None);
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    Ok(Some(PathBuf::from(trimmed)))
}

/// A frame rate written as a fraction, a decimal, or a whole number.
fn parse_frame_rate(text: &str) -> Result<disc_library::timeline_edl::Rational, String> {
    let trimmed = text.trim();
    if let Some((numerator, denominator)) = trimmed.split_once('/') {
        let numerator = numerator
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("{trimmed:?} is not a frame rate"))?;
        let denominator = denominator
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("{trimmed:?} is not a frame rate"))?;
        disc_library::timeline_edl::Rational::checked_new(numerator, denominator)
            .filter(|rate| rate.num() > 0)
            .ok_or_else(|| format!("The frame rate {trimmed:?} is not positive"))
    } else {
        let value = trimmed
            .parse::<f64>()
            .map_err(|_| format!("{trimmed:?} is not a frame rate"))?;
        if !value.is_finite() || value <= 0.0 {
            return Err(format!("The frame rate {trimmed:?} is not positive"));
        }
        // A decimal rate is exact over its own decimal places, so a rate such
        // as 23.976 travels as 2997/125 rather than as a rounded fraction.
        let scale = 10f64.powi(
            i32::try_from(trimmed.split('.').nth(1).map_or(0, |part| part.len())).unwrap_or(0),
        );
        let numerator = (value * scale).round() as i64;
        disc_library::timeline_edl::Rational::checked_new(numerator, scale as i64)
            .filter(|rate| rate.num() > 0)
            .ok_or_else(|| format!("The frame rate {trimmed:?} is not positive"))
    }
}

/// Builds the settings a request carries.
pub fn settings_from_request(input: &Value) -> Result<Settings, String> {
    let source = path_of(input, "source")?;
    let timeline = path_of(input, "timeline")?;
    if source.is_none() && timeline.is_none() {
        return Err(format!(
            "{OPERATION_NAME}: needs a source picture or a timeline edit"
        ));
    }
    if source.is_some() && timeline.is_some() {
        return Err(format!(
            "{OPERATION_NAME}: name one source picture or one timeline edit, not both"
        ));
    }
    let mut reels = BTreeMap::new();
    if let Some(Value::Object(entries)) = input.get("reels") {
        for (reel, path) in entries {
            let path = path
                .as_str()
                .ok_or_else(|| format!("reels.{reel} carries {path}, which is not a path"))?;
            reels.insert(reel.clone(), PathBuf::from(path.trim()));
        }
    }
    let output = path_of(input, "output")?
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output path"))?;
    let number_padding = match int_of(input, "number_padding")? {
        Some(value) if value >= 1 && value <= i64::try_from(MAX_NUMBER_PADDING).unwrap() => {
            value as usize
        }
        Some(value) => {
            return Err(format!(
                "The frame number padding of {value} is outside 1..{MAX_NUMBER_PADDING}"
            ))
        }
        None => DEFAULT_NUMBER_PADDING,
    };
    let start_number = int_of(input, "start_number")?.unwrap_or(0);
    let frame_start = match int_of(input, "frame_start")? {
        Some(value) if value >= 0 => value as u64,
        Some(value) => return Err(format!("The first frame of {value} is negative")),
        None => 0,
    };
    let frame_end = match int_of(input, "frame_end")? {
        Some(value) if value >= 0 => value as u64,
        Some(value) => return Err(format!("The last frame of {value} is negative")),
        None => 0,
    };
    let frame_count = match int_of(input, "frame_count")? {
        Some(value) if value >= 0 => value as u64,
        Some(value) => return Err(format!("The frame count of {value} is negative")),
        None => 0,
    };
    if frame_count > 0 && frame_end > 0 {
        return Err(format!(
            "{OPERATION_NAME}: name a frame count or a last frame, not both"
        ));
    }
    let frame_rate = match text_of(input, "frame_rate")? {
        Some(text) => Some(parse_frame_rate(&text)?),
        None => None,
    };
    let bit_depth = match text_of(input, "bit_depth")? {
        Some(text) => BitDepth::from_text(&text).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} bit depth {text}; expected one of {}",
                BIT_DEPTHS.join(", ")
            )
        })?,
        None => BitDepth::Depth32,
    };
    let alpha = match text_of(input, "alpha")? {
        Some(text) => AlphaMode::from_text(&text).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} alpha mode {text}; expected one of {}",
                ALPHA_MODES.join(", ")
            )
        })?,
        None => AlphaMode::Keep,
    };
    let source_alpha = match text_of(input, "source_alpha")? {
        Some(text) => SourceAlpha::from_text(&text).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} source alpha mode {text}; expected one of {}",
                SOURCE_ALPHA_MODES.join(", ")
            )
        })?,
        None => SourceAlpha::Auto,
    };
    let rle = bool_of(input, "rle")?.unwrap_or(false);
    let origin = match text_of(input, "origin")? {
        Some(text) => Origin::from_text(&text).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} origin {text}; expected one of {}",
                ORIGINS.join(", ")
            )
        })?,
        None => Origin::BottomLeft,
    };
    let order = match text_of(input, "order")? {
        Some(text) => Order::from_text(&text).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} order {text}; expected one of {}",
                ORDERS.join(", ")
            )
        })?,
        None => Order::LeftToRight,
    };
    let background = match text_of(input, "background")? {
        Some(text) => {
            let colour = crate::alpha_channel::parse_background(&text).ok_or_else(|| {
                format!("The background colour {text:?} is not written as #rrggbb")
            })?;
            [
                (colour.r >> 8) as u8,
                (colour.g >> 8) as u8,
                (colour.b >> 8) as u8,
            ]
        }
        None => [0, 0, 0],
    };
    let workers = match int_of(input, "workers")? {
        Some(value) if value >= 0 => value as usize,
        Some(value) => return Err(format!("The worker count of {value} is negative")),
        None => 0,
    };
    Ok(Settings {
        source,
        timeline,
        reels,
        output,
        number_padding,
        start_number,
        frame_start,
        frame_end,
        frame_count,
        frame_rate,
        bit_depth,
        alpha,
        source_alpha,
        rle,
        origin,
        order,
        background,
        workers,
        yolo: bool_of(input, "yolo")?.unwrap_or(false),
    })
}

/// The prefix, the field width and the suffix a numbering template carries.
///
/// A template holds one whole-number field written as `%d` or `%0Nd`, and a
/// doubled number sign stands for itself.
fn split_numbering_template(template: &str) -> Result<(String, Option<usize>, String), String> {
    let characters: Vec<char> = template.chars().collect();
    let mut index = 0;
    let mut prefix = String::new();
    while index < characters.len() {
        if characters[index] != '%' {
            prefix.push(characters[index]);
            index += 1;
            continue;
        }
        if characters.get(index + 1) == Some(&'%') {
            prefix.push('%');
            index += 2;
            continue;
        }
        let mut cursor = index + 1;
        if characters.get(cursor) == Some(&'0') {
            cursor += 1;
        }
        let mut digits = String::new();
        while characters.get(cursor).is_some_and(char::is_ascii_digit) {
            digits.push(characters[cursor]);
            cursor += 1;
        }
        let width = if digits.is_empty() {
            None
        } else {
            Some(
                digits
                    .parse::<usize>()
                    .map_err(|_| format!("The field width in {template:?} is too large"))?,
            )
        };
        if characters.get(cursor) != Some(&'d') {
            return Err(format!(
                "The template {template:?} carries no whole-number field"
            ));
        }
        let suffix: String = characters[cursor + 1..].iter().collect();
        return Ok((prefix, width, suffix));
    }
    Err(format!(
        "The template {template:?} carries no whole-number field"
    ))
}

/// A frame number written with the requested padding.
fn format_number(number: i64, padding: usize) -> String {
    let magnitude = number.unsigned_abs();
    let digits = format!("{magnitude:0padding$}");
    if number < 0 {
        format!("-{digits}")
    } else {
        digits
    }
}

/// The path one picture of a sequence is written to.
///
/// A template carries its own whole-number field; otherwise the number is
/// inserted before the extension, and a directory receives the name of the
/// picture it holds.
fn sequence_path(
    output: &Path,
    number: i64,
    padding: usize,
    stem: &str,
) -> Result<PathBuf, String> {
    let text = output.to_string_lossy();
    if text.contains('%') {
        let (prefix, width, suffix) = split_numbering_template(&text)?;
        let width = width.unwrap_or(padding);
        if width > MAX_NUMBER_PADDING {
            return Err(format!(
                "The field width of {width} is outside 1..{MAX_NUMBER_PADDING}"
            ));
        }
        return Ok(PathBuf::from(format!(
            "{prefix}{}{suffix}",
            format_number(number, width)
        )));
    }
    if output.is_dir() {
        return Ok(output.join(format!(
            "{stem}.{}.{FILE_EXTENSION}",
            format_number(number, padding)
        )));
    }
    let stem = output
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or(stem);
    let extension = output
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| format!(".{value}"))
        .unwrap_or_else(|| format!(".{FILE_EXTENSION}"));
    Ok(output.with_file_name(format!(
        "{stem}.{}{extension}",
        format_number(number, padding)
    )))
}

/// The frame rate a source picture is measured on.
fn source_frame_rate(
    frame: &disc_library::preview_media_io::FrameData,
) -> disc_library::timeline_edl::Rational {
    let (numerator, denominator) = frame.media.fps;
    disc_library::timeline_edl::Rational::checked_new(
        i64::from(numerator.max(1)),
        i64::from(denominator.max(1)),
    )
    .unwrap_or_else(|| disc_library::timeline_edl::Rational::new(24, 1))
}

/// The frame index the source picture at timeline position `position` belongs
/// to, when `from` runs at `source` and the output runs at `output_rate`.
///
/// Equal rates map one to one; a different rate re-times the sequence by the
/// ratio of the two rates.
fn retime(
    position: i128,
    source: &disc_library::timeline_edl::Rational,
    output_rate: &disc_library::timeline_edl::Rational,
) -> i128 {
    let numerator = i128::from(source.num()) * i128::from(output_rate.den());
    let denominator = i128::from(source.den()) * i128::from(output_rate.num());
    (position * numerator * 2 + denominator) / (denominator * 2)
}

/// The last frame index whose source picture still exists.
fn last_frame_index(
    extent: u64,
    source: &disc_library::timeline_edl::Rational,
    output_rate: &disc_library::timeline_edl::Rational,
) -> u64 {
    if extent == 0 {
        return 0;
    }
    let numerator = i128::from(source.num()) * i128::from(output_rate.den());
    let denominator = i128::from(source.den()) * i128::from(output_rate.num());
    let extent = i128::from(extent);
    let bound = extent * denominator * 2 - denominator - 1;
    if bound < 0 || numerator == 0 {
        return 0;
    }
    let index = bound / (numerator * 2);
    u64::try_from(index).unwrap_or(u64::MAX)
}

/// One clip of a timeline picture track, resolved to a source and a frame
/// window.
struct TimelineSpan {
    /// The path the clip draws from.
    source: PathBuf,
    /// The first timeline frame index the clip covers.
    from: u64,
    /// The number of timeline frames the clip covers.
    length: u64,
    /// The time the clip starts at on the timeline, in seconds.
    timeline_in: disc_library::timeline_edl::Rational,
    /// The time the clip starts at inside its source, in seconds.
    source_in: disc_library::timeline_edl::Rational,
    /// The first source frame index the clip draws.
    source_from: u64,
    /// The exclusive last source frame index the clip may draw.
    source_end: u64,
    /// The frame rate the clip's source actually runs at.
    source_rate: disc_library::timeline_edl::Rational,
}

/// Reads a timeline edit and resolves every picture clip to a source.
///
/// Clip placements and durations are planned on the timeline's own frame rate
/// while each clip's source window and frame sampling use its reel's actual
/// frame rate, so a mixed-rate timeline covers the full timeline duration and
/// reports the reel's true source rate.
fn timeline_spans(
    settings: &Settings,
    local_budget: Option<disc_library::memory_budget::BudgetConfig>,
    effective_mode: disc_library::memory_budget::ResourceMode,
    cancel: Option<&AtomicBool>,
) -> Result<
    (
        Vec<TimelineSpan>,
        disc_library::timeline_edl::Rational,
        disc_library::timeline_edl::Rational,
        u32,
        u32,
    ),
    String,
> {
    timeline_spans_with_probe(settings, cancel, |reel_path| {
        read_export_frame(
            reel_path,
            &disc_library::preview_media_io::FrameSelector::default(),
            local_budget,
            effective_mode,
        )
    })
}

fn timeline_spans_with_probe<F>(
    settings: &Settings,
    cancel: Option<&AtomicBool>,
    mut probe_reel: F,
) -> Result<
    (
        Vec<TimelineSpan>,
        disc_library::timeline_edl::Rational,
        disc_library::timeline_edl::Rational,
        u32,
        u32,
    ),
    String,
>
where
    F: FnMut(&Path) -> Result<disc_library::preview_media_io::FrameData, String>,
{
    check_cancelled(cancel)?;
    let path = settings
        .timeline
        .as_deref()
        .ok_or_else(|| format!("{OPERATION_NAME}: needs a timeline edit"))?;
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let timeline = disc_library::timeline_edl::Timeline::from_xml(&text)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let directory = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    let mut reels: Vec<(String, PathBuf)> = Vec::new();
    for track in &timeline.tracks {
        if track.kind != disc_library::timeline_edl::TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            check_cancelled(cancel)?;
            let reel = settings
                .reels
                .get(&clip.reel)
                .cloned()
                .unwrap_or_else(|| directory.join(&clip.reel));
            if !reels.iter().any(|(name, _)| *name == clip.reel) {
                reels.push((clip.reel.clone(), reel));
            }
        }
    }
    if reels.is_empty() {
        return Err(format!(
            "{}: the timeline carries no picture track",
            path.display()
        ));
    }

    let mut reel_info: BTreeMap<
        String,
        (PathBuf, disc_library::timeline_edl::Rational, u64, u32, u32),
    > = BTreeMap::new();
    for (name, reel_path) in &reels {
        check_cancelled(cancel)?;
        let frame = probe_reel(reel_path)
            .map_err(|error| format!("{OPERATION_NAME}: reel {name}: {error}"))?;
        check_cancelled(cancel)?;
        reel_info.insert(
            name.clone(),
            (
                reel_path.clone(),
                source_frame_rate(&frame),
                frame.media.frame_count,
                frame.width,
                frame.height,
            ),
        );
    }
    let &(_, primary_source_rate, _, width, height) = reel_info
        .get(&reels[0].0)
        .expect("at least one reel was probed");

    let mut spans = Vec::new();
    for track in &timeline.tracks {
        if track.kind != disc_library::timeline_edl::TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            check_cancelled(cancel)?;
            let (source, reel_rate, reel_frame_count, _, _) = reel_info
                .get(&clip.reel)
                .expect("every video clip reel was probed")
                .clone();
            if clip.source_out <= clip.source_in {
                return Err(format!(
                    "The clip {} of reel {} covers no picture",
                    clip.name, clip.reel
                ));
            }
            let duration = clip.source_out - clip.source_in;
            let from = frame_of(clip.timeline_in, timeline.frame_rate);
            let timeline_to = frame_of(clip.timeline_in + duration, timeline.frame_rate);
            if timeline_to <= from {
                return Err(format!(
                    "The clip {} of reel {} covers no picture",
                    clip.name, clip.reel
                ));
            }
            let source_from = frame_of(clip.source_in, reel_rate);
            let source_to = frame_of(clip.source_out, reel_rate);
            let source_limit = if reel_frame_count > 0 {
                reel_frame_count
            } else {
                source_to
            };
            let source_end = source_to
                .max(source_from.saturating_add(1))
                .min(source_limit);
            if source_end <= source_from {
                return Err(format!(
                    "The clip {} of reel {} covers no picture",
                    clip.name, clip.reel
                ));
            }
            spans.push(TimelineSpan {
                source,
                from,
                length: timeline_to - from,
                timeline_in: clip.timeline_in,
                source_in: clip.source_in,
                source_from,
                source_end,
                source_rate: reel_rate,
            });
        }
    }
    spans.sort_by_key(|span| span.from);
    Ok((
        spans,
        timeline.frame_rate,
        primary_source_rate,
        width,
        height,
    ))
}

/// A timeline position in seconds as a frame index on the given rate.
fn frame_of(
    time: disc_library::timeline_edl::Rational,
    rate: disc_library::timeline_edl::Rational,
) -> u64 {
    let numerator = i128::from(time.num()) * i128::from(rate.num());
    let denominator = i128::from(time.den()) * i128::from(rate.den());
    if denominator <= 0 || numerator <= 0 {
        return 0;
    }
    u64::try_from((numerator * 2 + denominator) / (denominator * 2)).unwrap_or(u64::MAX)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a.max(1)
}

/// The zero-based source frame index inside `span` sampled for output frame
/// `output_index` at `output_rate` (which maps to `timeline_offset` inside the
/// span on `timeline_rate`).
fn source_frame_for_span(
    span: &TimelineSpan,
    output_index: u64,
    timeline_offset: u64,
    timeline_rate: &disc_library::timeline_edl::Rational,
    output_rate: &disc_library::timeline_edl::Rational,
) -> u64 {
    let max_source = span.source_end.saturating_sub(1).max(span.source_from);
    if span.source_rate == *timeline_rate {
        return span
            .source_from
            .saturating_add(timeline_offset)
            .min(max_source);
    }

    // Compute exact elapsed time from `span.timeline_in` at `output_rate`, then
    // sample from `span.source_in` at the reel's actual frame rate.
    let o_num = i128::from(output_rate.num());
    let o_den = i128::from(output_rate.den());
    let t_num = i128::from(span.timeline_in.num());
    let t_den = i128::from(span.timeline_in.den());
    let dt_num = (i128::from(output_index) * o_den * t_den - t_num * o_num).max(0);
    let dt_den = o_num * t_den;
    let dt_gcd = gcd_u128(dt_num as u128, dt_den as u128) as i128;
    let dt_num = dt_num / dt_gcd;
    let dt_den = dt_den / dt_gcd;

    let s_in_num = i128::from(span.source_in.num());
    let s_in_den = i128::from(span.source_in.den());
    let src_time_num = s_in_num * dt_den + dt_num * s_in_den;
    let src_time_den = s_in_den * dt_den;
    let st_gcd = gcd_u128(src_time_num.unsigned_abs(), src_time_den as u128) as i128;
    let src_time_num = src_time_num / st_gcd;
    let src_time_den = src_time_den / st_gcd;

    let r_num = i128::from(span.source_rate.num());
    let r_den = i128::from(span.source_rate.den());
    let sampled = if src_time_num <= 0 {
        0
    } else {
        u64::try_from((src_time_num * r_num) / (src_time_den * r_den)).unwrap_or(u64::MAX)
    };
    sampled.clamp(span.source_from, max_source)
}

/// The pictures a request asks for, in the order they are written.
fn plan_frames(
    settings: &Settings,
    local_budget: Option<disc_library::memory_budget::BudgetConfig>,
    effective_mode: disc_library::memory_budget::ResourceMode,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<PlannedFrame>, (i64, i64), (i64, i64), u32, u32), String> {
    check_cancelled(cancel)?;
    let (spans, timeline_rate, reported_source_rate, width, height) =
        match settings.timeline.as_deref() {
            Some(_) => timeline_spans(settings, local_budget, effective_mode, cancel)?,
            None => {
                let source = settings
                    .source
                    .as_deref()
                    .ok_or_else(|| format!("{OPERATION_NAME}: needs a source picture"))?;
                let frame = read_export_frame(
                    source,
                    &disc_library::preview_media_io::FrameSelector::default(),
                    local_budget,
                    effective_mode,
                )
                .map_err(|error| format!("{OPERATION_NAME}: {}: {error}", source.display()))?;
                check_cancelled(cancel)?;
                let rate = source_frame_rate(&frame);
                let spans = vec![TimelineSpan {
                    source: source.to_path_buf(),
                    from: 0,
                    length: frame.media.frame_count,
                    timeline_in: disc_library::timeline_edl::Rational::from_int(0),
                    source_in: disc_library::timeline_edl::Rational::from_int(0),
                    source_from: 0,
                    source_end: frame.media.frame_count,
                    source_rate: rate,
                }];
                (spans, rate, rate, frame.width, frame.height)
            }
        };

    let (width, height) = match (u16::try_from(width), u16::try_from(height)) {
        (Ok(width), Ok(height)) => (width, height),
        _ => {
            return Err(format!(
                "A Targa picture holds at most 65535 pixels per side, and this source is {width}x{height}"
            ))
        }
    };

    let output_rate = settings.frame_rate.unwrap_or(timeline_rate);
    if output_rate.num() <= 0 {
        return Err("The frame rate is not positive".to_owned());
    }

    let last = if settings.frame_count > 0 {
        settings
            .frame_start
            .saturating_add(settings.frame_count - 1)
    } else if settings.frame_end > 0 {
        settings.frame_end
    } else {
        let extent = spans
            .iter()
            .map(|span| span.from + span.length)
            .max()
            .unwrap_or(0);
        last_frame_index(extent, &timeline_rate, &output_rate)
    };
    if last < settings.frame_start {
        return Err(format!(
            "{OPERATION_NAME}: the frame range {}..{} holds no picture",
            settings.frame_start, last
        ));
    }

    let stem = settings
        .timeline
        .as_deref()
        .or(settings.source.as_deref())
        .and_then(|path| path.file_stem())
        .and_then(|value| value.to_str())
        .unwrap_or("frame")
        .to_owned();

    let mut planned = Vec::new();
    for index in settings.frame_start..=last {
        check_cancelled(cancel)?;
        let position = retime(i128::from(index), &timeline_rate, &output_rate);
        if position < 0 {
            continue;
        }
        let span = spans.iter().find(|span| {
            position >= i128::from(span.from) && position < i128::from(span.from + span.length)
        });
        let Some(span) = span else {
            continue;
        };
        let offset = (position - i128::from(span.from)) as u64;
        if offset >= span.length {
            continue;
        }
        let number =
            settings.start_number + i64::try_from(index - settings.frame_start).unwrap_or(i64::MAX);
        let source_frame = source_frame_for_span(span, index, offset, &timeline_rate, &output_rate);
        planned.push(PlannedFrame {
            number,
            path: sequence_path(&settings.output, number, settings.number_padding, &stem)?,
            source: span.source.clone(),
            source_frame,
        });
    }
    if planned.is_empty() {
        return Err(format!(
            "{OPERATION_NAME}: the frame range {}..{} holds no picture",
            settings.frame_start, last
        ));
    }
    Ok((
        planned,
        (output_rate.num(), output_rate.den()),
        (reported_source_rate.num(), reported_source_rate.den()),
        width as u32,
        height as u32,
    ))
}

/// The Targa header of one picture.
fn tga_header(width: u16, height: u16, settings: &Settings) -> [u8; 18] {
    let mut header = [0u8; 18];
    header[0] = 0;
    header[1] = 0;
    header[2] = if settings.rle {
        IMAGE_TYPE_RUN_LENGTH
    } else {
        IMAGE_TYPE_UNCOMPRESSED
    };
    header[3..5].copy_from_slice(&0u16.to_le_bytes());
    header[5..7].copy_from_slice(&0u16.to_le_bytes());
    header[7] = 0;
    header[8..10].copy_from_slice(&0u16.to_le_bytes());
    header[10..12].copy_from_slice(&0u16.to_le_bytes());
    header[12..14].copy_from_slice(&width.to_le_bytes());
    header[14..16].copy_from_slice(&height.to_le_bytes());
    header[16] = settings.bit_depth.bits() as u8;
    let mut descriptor = settings.bit_depth.alpha_bits();
    if settings.origin == Origin::TopLeft {
        descriptor |= DESCRIPTOR_ORIGIN_TOP;
    }
    if settings.order == Order::RightToLeft {
        descriptor |= DESCRIPTOR_ORDER_RIGHT;
    }
    header[17] = descriptor;
    header
}

/// The developer structure and footer that mark a Targa 2.0 picture.
fn tga_footer() -> [u8; 26] {
    let mut footer = [0u8; 26];
    // The extension area offset, the developer directory offset and the
    // signature occupy the last twenty-six bytes; both offsets stay zero
    // because this picture carries neither area.
    footer[0..4].copy_from_slice(&0u32.to_le_bytes());
    footer[4..8].copy_from_slice(&0u32.to_le_bytes());
    footer[8..25].copy_from_slice(b"TRUEVISION-XFILE.");
    footer[25] = 0;
    footer
}

/// Writes the pixels of one picture in the order the file stores them.
fn write_picture_pixels(
    pixels: &[u8],
    width: usize,
    height: usize,
    settings: &Settings,
    out: &mut Vec<u8>,
) {
    let bytes_per_pixel = settings.bit_depth.bytes_per_pixel();
    let right_to_left = settings.order == Order::RightToLeft;
    for row in 0..height {
        let source_row = if settings.origin == Origin::TopLeft {
            row
        } else {
            height - 1 - row
        };
        for column in 0..width {
            let source_column = if right_to_left {
                width - 1 - column
            } else {
                column
            };
            let base = (source_row * width + source_column) * 4;
            out.push(pixels[base + 2]);
            out.push(pixels[base + 1]);
            out.push(pixels[base]);
            if bytes_per_pixel == 4 {
                out.push(pixels[base + 3]);
            }
        }
    }
}

/// Writes the pixels as run-length encoded packets.
///
/// A run of two or more identical pixels becomes one packet; everything else
/// travels as a raw packet of up to 128 pixels.
fn write_run_length(
    pixels: &[u8],
    width: usize,
    height: usize,
    settings: &Settings,
    out: &mut Vec<u8>,
) {
    let bytes_per_pixel = settings.bit_depth.bytes_per_pixel();
    let ordered = {
        let mut buffer = Vec::with_capacity(width * height * bytes_per_pixel);
        write_picture_pixels(pixels, width, height, settings, &mut buffer);
        buffer
    };
    let total = width * height;
    let mut index = 0;
    while index < total {
        let run = run_length(&ordered, bytes_per_pixel, index, total);
        if run >= 2 {
            // A packet header carries the count less one.
            out.push(((run - 1) as u8) | 0x80);
            let base = index * bytes_per_pixel;
            out.extend_from_slice(&ordered[base..base + bytes_per_pixel]);
            index += run;
            continue;
        }
        let mut raw = 0;
        while index + raw < total && raw < RLE_PACKET_PIXELS {
            if run_length(&ordered, bytes_per_pixel, index + raw, total) >= 2 && raw > 0 {
                break;
            }
            raw += 1;
        }
        out.push(((raw - 1) as u8) & 0x7F);
        let base = index * bytes_per_pixel;
        out.extend_from_slice(&ordered[base..base + raw * bytes_per_pixel]);
        index += raw;
    }
}

/// The number of identical pixels starting at `index`.
fn run_length(pixels: &[u8], bytes_per_pixel: usize, index: usize, total: usize) -> usize {
    let base = index * bytes_per_pixel;
    let sample = &pixels[base..base + bytes_per_pixel];
    let mut run = 1;
    while run < RLE_PACKET_PIXELS && index + run < total {
        let next = (index + run) * bytes_per_pixel;
        if &pixels[next..next + bytes_per_pixel] != sample {
            break;
        }
        run += 1;
    }
    run
}

/// Encodes one picture into its complete Targa file image.
fn encode_picture(
    picture: &[u8],
    width: usize,
    height: usize,
    settings: &Settings,
) -> Result<Vec<u8>, String> {
    let mut file = Vec::new();
    file.extend_from_slice(&tga_header(
        u16::try_from(width).map_err(|_| "The picture is wider than 65535 pixels".to_owned())?,
        u16::try_from(height).map_err(|_| "The picture is taller than 65535 pixels".to_owned())?,
        settings,
    ));
    if settings.rle {
        write_run_length(picture, width, height, settings, &mut file);
    } else {
        write_picture_pixels(picture, width, height, settings, &mut file);
    }
    file.extend_from_slice(&tga_footer());
    Ok(file)
}

/// Writes one picture and reports the bytes it occupies.
fn write_frame(
    frame: &PlannedFrame,
    picture: &[u8],
    width: usize,
    height: usize,
    settings: &Settings,
) -> Result<u64, String> {
    let file = encode_picture(picture, width, height, settings)?;
    if let Some(parent) = frame.path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("{}: {error}", parent.display()))?;
        }
    }
    std::fs::write(&frame.path, &file)
        .map_err(|error| format!("{}: {error}", frame.path.display()))?;
    Ok(u64::try_from(file.len()).unwrap_or(u64::MAX))
}

/// The straight colour and alpha one source pixel carries.
fn source_pixel(
    frame: &disc_library::preview_media_io::FrameData,
    index: usize,
    settings: &Settings,
) -> ([u8; 3], u8) {
    let base = index * 4;
    let mut colour = [
        (frame.rgba16[base] >> 8) as u8,
        (frame.rgba16[base + 1] >> 8) as u8,
        (frame.rgba16[base + 2] >> 8) as u8,
    ];
    let alpha = if frame.has_alpha {
        (frame.rgba16[base + 3] >> 8) as u8
    } else {
        255
    };
    if settings.source_alpha == SourceAlpha::Premultiplied && alpha < 255 {
        for channel in colour.iter_mut() {
            *channel =
                u8::try_from((u32::from(*channel) * 255 + u32::from(alpha) / 2) / u32::from(alpha))
                    .unwrap_or(255);
        }
    }
    (colour, alpha)
}

/// The colour and alpha one picture pixel carries once the request has been
/// applied to it.
fn exported_pixel(
    frame: &disc_library::preview_media_io::FrameData,
    index: usize,
    settings: &Settings,
) -> ([u8; 3], u8) {
    let (mut colour, alpha) = source_pixel(frame, index, settings);
    match settings.alpha {
        AlphaMode::Keep | AlphaMode::Straight => (colour, alpha),
        AlphaMode::Premultiplied => {
            for channel in colour.iter_mut() {
                *channel = (u32::from(*channel) * u32::from(alpha) / 255) as u8;
            }
            (colour, alpha)
        }
        AlphaMode::Opaque => (colour, 255),
        AlphaMode::Discard => {
            let opacity = u32::from(alpha);
            for (channel, background) in colour.iter_mut().zip(settings.background) {
                *channel = ((u32::from(*channel) * opacity
                    + u32::from(background) * (255 - opacity))
                    / 255) as u8;
            }
            (colour, 255)
        }
    }
}

/// Build a unique sibling staging path in the same directory as `destination`
/// so the atomic rename never crosses filesystems and a failed or cancelled
/// run never touches a real destination.
fn staging_path_for(destination: &Path, index: u64) -> PathBuf {
    let nonce = STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = format!(".tga_seq_stage_{pid}_{nonce}_{index}.tmp");
    match destination.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

/// Build a unique sibling backup path holding the picture a commit replaces.
fn backup_path_for(destination: &Path, index: u64) -> PathBuf {
    let nonce = STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = format!(".tga_seq_bak_{pid}_{nonce}_{index}.tmp");
    match destination.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

/// Remove every staged or backup file, ignoring files already gone.
fn cleanup_staged_files(paths: &[PathBuf]) {
    for path in paths {
        let _ = std::fs::remove_file(path);
    }
}

/// One picture written into its staging file, awaiting an atomic commit.
struct StagedFrame {
    /// The receipt of the picture once committed.
    file: WrittenFile,
    /// The sibling staging file holding the encoded picture.
    staging: PathBuf,
    /// The final destination the picture is renamed to.
    destination: PathBuf,
}

/// Decode, convert and encode one planned picture into its sibling staging
/// file, checking cancellation before and after each expensive step so a
/// cancelled run leaves the destination directory untouched.
fn stage_frame(
    frame: &PlannedFrame,
    staging: &Path,
    width: usize,
    height: usize,
    settings: &Settings,
    local_budget: Option<disc_library::memory_budget::BudgetConfig>,
    effective_mode: disc_library::memory_budget::ResourceMode,
    cancel: Option<&AtomicBool>,
) -> Result<StagedFrame, String> {
    check_cancelled(cancel)?;
    if let Some(parent) = frame.path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("{}: {error}", parent.display()))?;
        }
    }
    let decoded = read_export_frame(
        &frame.source,
        &disc_library::preview_media_io::FrameSelector {
            frame: Some(frame.source_frame),
            ..Default::default()
        },
        local_budget,
        effective_mode,
    )
    .map_err(|error| format!("{OPERATION_NAME}: {}: {error}", frame.source.display()))?;
    check_cancelled(cancel)?;
    if decoded.width as usize != width || decoded.height as usize != height {
        return Err(format!(
            "{}: the picture is {}x{}, not the {}x{} the sequence was planned at",
            frame.source.display(),
            decoded.width,
            decoded.height,
            width,
            height
        ));
    }
    let mut pixels = vec![0u8; width * height * 4];
    for pixel in 0..width * height {
        let (colour, alpha) = exported_pixel(&decoded, pixel, settings);
        let base = pixel * 4;
        pixels[base] = colour[0];
        pixels[base + 1] = colour[1];
        pixels[base + 2] = colour[2];
        pixels[base + 3] = alpha;
    }
    // Release the decoded picture and its R16 memory lease before the encoded
    // file buffer is allocated, so the two working sets never overlap.
    drop(decoded);
    check_cancelled(cancel)?;
    let file = encode_picture(&pixels, width, height, settings)
        .map_err(|error| format!("{}: {error}", frame.path.display()))?;
    drop(pixels);
    check_cancelled(cancel)?;
    std::fs::write(staging, &file).map_err(|error| format!("{}: {error}", staging.display()))?;
    let bytes = u64::try_from(file.len()).unwrap_or(u64::MAX);
    drop(file);
    check_cancelled(cancel)?;
    Ok(StagedFrame {
        file: WrittenFile {
            path: frame.path.clone(),
            number: frame.number,
            source_frame: frame.source_frame,
            bytes,
        },
        staging: staging.to_path_buf(),
        destination: frame.path.clone(),
    })
}

/// Atomically commit every staged picture to its final destination, backing up
/// and restoring replaced pictures and rolling back cleanly if any rename
/// fails or cancellation arrives mid-commit, so a partial commit never leaves
/// a mixed or corrupted sequence.
fn commit_staged(
    staged: Vec<StagedFrame>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<WrittenFile>, String> {
    commit_staged_with_rename(staged, cancel, |from, to| std::fs::rename(from, to))
}

fn commit_staged_with_rename<F>(
    staged: Vec<StagedFrame>,
    cancel: Option<&AtomicBool>,
    mut rename: F,
) -> Result<Vec<WrittenFile>, String>
where
    F: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    let mut committed: Vec<(PathBuf, Option<PathBuf>)> = Vec::with_capacity(staged.len());
    let mut files: Vec<WrittenFile> = Vec::with_capacity(staged.len());
    let mut remaining: Vec<PathBuf> = staged.iter().map(|item| item.staging.clone()).collect();

    let rollback = |committed: &[(PathBuf, Option<PathBuf>)], remaining: &[PathBuf]| {
        for (destination, backup) in committed.iter().rev() {
            if let Some(backup) = backup {
                if std::fs::rename(backup, destination).is_err() {
                    let _ = std::fs::remove_file(destination);
                    let _ = std::fs::rename(backup, destination);
                }
            } else {
                let _ = std::fs::remove_file(destination);
            }
        }
        cleanup_staged_files(remaining);
    };

    for (position, item) in staged.into_iter().enumerate() {
        if is_cancelled(cancel) {
            rollback(&committed, &remaining[position..]);
            return Err(format!("{OPERATION_NAME}: cancelled"));
        }
        let mut backup: Option<PathBuf> = None;
        if item.destination.exists() {
            let bak = backup_path_for(&item.destination, position as u64);
            if let Err(error) = rename(&item.destination, &bak) {
                rollback(&committed, &remaining[position..]);
                return Err(format!("{}: {error}", item.destination.display()));
            }
            backup = Some(bak);
            if is_cancelled(cancel) {
                if let Some(backup) = &backup {
                    let _ = std::fs::rename(backup, &item.destination);
                }
                rollback(&committed, &remaining[position..]);
                return Err(format!("{OPERATION_NAME}: cancelled"));
            }
        }
        if let Err(error) = rename(&item.staging, &item.destination) {
            if let Some(backup) = &backup {
                let _ = std::fs::rename(backup, &item.destination);
            }
            rollback(&committed, &remaining[position..]);
            return Err(format!("{}: {error}", item.destination.display()));
        }
        remaining[position] = PathBuf::new();
        committed.push((item.destination.clone(), backup));
        files.push(item.file);
    }

    if is_cancelled(cancel) {
        rollback(&committed, &[]);
        return Err(format!("{OPERATION_NAME}: cancelled"));
    }

    for (_, backup) in committed {
        if let Some(backup) = backup {
            let _ = std::fs::remove_file(backup);
        }
    }
    Ok(files)
}

/// Resolves the effective R16 resource mode for an export without modifying
/// process-wide shared budget configuration.
fn effective_budget_mode(settings: &Settings) -> disc_library::memory_budget::ResourceMode {
    if settings.yolo {
        disc_library::memory_budget::ResourceMode::Yolo
    } else {
        disc_library::memory_budget::effective_config().mode
    }
}

/// Builds the thread-local budget configuration override for this export.
/// Per-export YOLO binds a thread-local `ResourceMode::Yolo` override without
/// mutating process-wide shared configuration, so concurrent operations keep
/// their own budgets and concurrent global budget changes are never clobbered.
fn export_local_budget(settings: &Settings) -> Option<disc_library::memory_budget::BudgetConfig> {
    if settings.yolo {
        let base = disc_library::memory_budget::effective_config();
        Some(disc_library::memory_budget::BudgetConfig {
            mode: disc_library::memory_budget::ResourceMode::Yolo,
            ..base
        })
    } else {
        disc_library::memory_budget::local_config()
    }
}

/// Decodes one source picture under `effective_mode` and any per-export
/// thread-local budget override without modifying process-wide shared budget
/// configuration.
fn read_export_frame(
    path: &Path,
    selector: &disc_library::preview_media_io::FrameSelector,
    local_budget: Option<disc_library::memory_budget::BudgetConfig>,
    effective_mode: disc_library::memory_budget::ResourceMode,
) -> Result<disc_library::preview_media_io::FrameData, String> {
    let override_config = local_budget.or_else(|| {
        let current = disc_library::memory_budget::effective_config();
        (current.mode != effective_mode).then_some(disc_library::memory_budget::BudgetConfig {
            mode: effective_mode,
            ..current
        })
    });
    let _guard = override_config.map(disc_library::memory_budget::enter_local_config);
    disc_library::preview_media_io::read_source_frame(path, selector, 0)
}

/// Reserves the export's R16 memory working set and fits the worker count to
/// the active budget.
///
/// The reservation covers the timeline planning structures, the written-file
/// receipts and every worker's conversion and encoding buffers for the full
/// lifetime of the export. Standard mode holds the working set within the
/// 50% ceiling and fits the worker count to the remaining headroom; Performance
/// mode raises the ceiling toward the measured maximum; YOLO mode, whether
/// global or selected per operation, lifts the ceiling entirely and runs at the
/// requested worker count. Returns the effective worker count and the live
/// reservation, which releases itself when dropped.
fn reserve_export_memory(
    settings: &Settings,
    planned: &[PlannedFrame],
    width: usize,
    height: usize,
    workers: usize,
    effective_mode: disc_library::memory_budget::ResourceMode,
) -> Result<(usize, disc_library::memory_budget::HostMemoryLease), String> {
    let pixels = (width as u64).saturating_mul(height as u64);
    let bytes_per_pixel = settings.bit_depth.bytes_per_pixel() as u64;
    // One worker's working set: the RGBA conversion raster, the ordered storage
    // raster the encoder walks, and the encoded picture buffer. A worst-case
    // run-length stream adds one header byte per 128-pixel packet.
    let per_worker = pixels
        .saturating_mul(4)
        .saturating_add(pixels.saturating_mul(bytes_per_pixel).saturating_mul(2))
        .saturating_add(pixels / RLE_PACKET_PIXELS as u64)
        .saturating_add(128);
    // Every planned picture and every written-file receipt travels as a path
    // plus numbers for the full lifetime of the export.
    let retained = (planned.len() as u64).saturating_mul(512);

    if settings.yolo || effective_mode.is_yolo() {
        return Ok((
            workers.max(1),
            disc_library::memory_budget::HostMemoryLease::empty(),
        ));
    }

    let status = disc_library::memory_budget::shared_status();
    let headroom = status.headroom_system;
    if retained.saturating_add(per_worker) > headroom {
        let needed = retained.saturating_add(per_worker);
        return Err(format!(
            "{OPERATION_NAME}: the export needs {needed} bytes, exceeding the available memory \
budget ({} bytes in {} mode)",
            headroom,
            status.mode.label()
        ));
    }
    let fit = headroom.saturating_sub(retained) / per_worker.max(1);
    let workers = (fit as usize).clamp(1, workers.max(1));
    let needed = retained.saturating_add((workers as u64).saturating_mul(per_worker));
    let lease = disc_library::memory_budget::reserve_host_memory(needed, 0)
        .map_err(|error| format!("{OPERATION_NAME}: {error}"))?;
    Ok((workers, lease))
}

/// Exports the pictures a request asks for.
pub fn export(settings: &Settings) -> Result<Report, String> {
    export_with_cancel(settings, None)
}

/// Runs the export with clean cancellation (R16), mode-aware memory budgeting,
/// multicore CPU execution (R4), and atomic staging, so a cancelled or failed
/// run leaves no partial or corrupted output.
pub fn export_with_cancel(
    settings: &Settings,
    cancel: Option<&AtomicBool>,
) -> Result<Report, String> {
    check_cancelled(cancel)?;
    let effective_mode = effective_budget_mode(settings);
    let local_budget = export_local_budget(settings);
    let (planned, frame_rate, source_frame_rate, width, height) =
        plan_frames(settings, local_budget, effective_mode, cancel)?;
    check_cancelled(cancel)?;
    let width = width as usize;
    let height = height as usize;
    let requested_workers = settings.effective_workers();
    let (workers, memory) = reserve_export_memory(
        settings,
        &planned,
        width,
        height,
        requested_workers,
        effective_mode,
    )?;

    let next = AtomicUsize::new(0);
    let staged: Mutex<Vec<StagedFrame>> = Mutex::new(Vec::new());
    let staged_paths: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let abort = AtomicBool::new(false);

    let drain = || {
        let _worker_budget = local_budget.map(disc_library::memory_budget::enter_local_config);
        loop {
            if abort.load(Ordering::Acquire) || is_cancelled(cancel) {
                abort.store(true, Ordering::Release);
                break;
            }
            let index = next.fetch_add(1, Ordering::Relaxed);
            let Some(frame) = planned.get(index) else {
                break;
            };
            let staging = staging_path_for(&frame.path, index as u64);
            staged_paths
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(staging.clone());
            let active_cancel = if cancel.is_some() {
                cancel
            } else {
                Some(&abort)
            };
            match stage_frame(
                frame,
                &staging,
                width,
                height,
                settings,
                local_budget,
                effective_mode,
                active_cancel,
            ) {
                Ok(staged_frame) => {
                    if abort.load(Ordering::Acquire) || is_cancelled(cancel) {
                        abort.store(true, Ordering::Release);
                        break;
                    }
                    staged
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push(staged_frame);
                }
                Err(error) => {
                    abort.store(true, Ordering::Release);
                    let mut guard = failure
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if guard.is_none() {
                        *guard = Some(error);
                    }
                    break;
                }
            }
        }
    };

    std::thread::scope(|scope| {
        for _ in 1..workers {
            if std::thread::Builder::new()
                .spawn_scoped(scope, &drain)
                .is_err()
            {
                break;
            }
        }
        drain();
    });

    let all_staging = staged_paths
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if is_cancelled(cancel) {
        drop(memory);
        cleanup_staged_files(&all_staging);
        return Err(format!("{OPERATION_NAME}: cancelled"));
    }
    if let Some(error) = failure
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    {
        drop(memory);
        cleanup_staged_files(&all_staging);
        return Err(error);
    }

    let mut staged = staged
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    staged.sort_by_key(|item| item.file.number);
    if staged.len() != planned.len() {
        drop(memory);
        cleanup_staged_files(&all_staging);
        return Err(format!(
            "{OPERATION_NAME}: exported {} of {} planned pictures; partial output discarded",
            staged.len(),
            planned.len()
        ));
    }

    let files = match commit_staged(staged, cancel) {
        Ok(files) => files,
        Err(error) => {
            drop(memory);
            cleanup_staged_files(&all_staging);
            return Err(error);
        }
    };
    // The reservation has served the full lifetime of the retained buffers.
    drop(memory);

    let bytes_written = files.iter().map(|file| file.bytes).sum();
    Ok(Report {
        source: settings
            .source
            .as_deref()
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_default(),
        timeline: settings
            .timeline
            .as_deref()
            .map(|path| path.to_string_lossy().into_owned()),
        frame_rate,
        source_frame_rate,
        bit_depth: settings.bit_depth.bits(),
        rle: settings.rle,
        origin: match settings.origin {
            Origin::BottomLeft => "bottom_left",
            Origin::TopLeft => "top_left",
        },
        order: match settings.order {
            Order::LeftToRight => "left_right",
            Order::RightToLeft => "right_left",
        },
        alpha: match settings.alpha {
            AlphaMode::Keep => "keep",
            AlphaMode::Opaque => "opaque",
            AlphaMode::Straight => "straight",
            AlphaMode::Premultiplied => "premultiplied",
            AlphaMode::Discard => "discard",
        },
        width: width as u32,
        height: height as u32,
        workers,
        yolo: settings.yolo,
        frames: files.len(),
        bytes_written,
        files,
    })
}

/// Runs the operation for a request.
pub fn operation(request: &Value) -> Result<Value, String> {
    operation_with_cancel(request, None)
}

/// Runs the operation for a request with cancellation support.
pub fn operation_with_cancel(
    request: &Value,
    cancel: Option<&AtomicBool>,
) -> Result<Value, String> {
    let settings = settings_from_request(request)?;
    let report = export_with_cancel(&settings, cancel)?;
    Ok(report.to_json())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose pixels are known, so the encoder can be read back.
    fn picture(width: usize, height: usize) -> Vec<u8> {
        let mut pixels = vec![0u8; width * height * 4];
        for row in 0..height {
            for column in 0..width {
                let base = (row * width + column) * 4;
                pixels[base] = (column * 7) as u8;
                pixels[base + 1] = (row * 11) as u8;
                pixels[base + 2] = ((column + row) * 13) as u8;
                pixels[base + 3] = 255;
            }
        }
        pixels
    }

    /// The raw pixels a written picture holds, read back through the product
    /// reader.
    fn read_back(path: &Path) -> disc_library::preview_media_io::FrameData {
        disc_library::preview_media_io::read_source_frame(path, &Default::default(), 0)
            .unwrap_or_else(|error| panic!("{} reads back: {error}", path.display()))
    }

    #[test]
    fn a_twenty_four_bit_picture_writes_and_reads_back() {
        let width = 9;
        let height = 5;
        let pixels = picture(width, height);
        let settings = Settings {
            source: None,
            timeline: None,
            reels: BTreeMap::new(),
            output: PathBuf::from("out.tga"),
            number_padding: 4,
            start_number: 0,
            frame_start: 0,
            frame_end: 0,
            frame_count: 0,
            frame_rate: None,
            bit_depth: BitDepth::Depth24,
            alpha: AlphaMode::Keep,
            source_alpha: SourceAlpha::Auto,
            rle: false,
            origin: Origin::BottomLeft,
            order: Order::LeftToRight,
            background: [0, 0, 0],
            workers: 1,
            yolo: false,
        };
        let mut file = Vec::new();
        file.extend_from_slice(&tga_header(
            u16::try_from(width).unwrap(),
            u16::try_from(height).unwrap(),
            &settings,
        ));
        write_picture_pixels(&pixels, width, height, &settings, &mut file);
        file.extend_from_slice(&tga_footer());

        let directory = std::env::temp_dir().join("tga-sequence-twenty-four");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("plain.tga");
        std::fs::write(&path, &file).unwrap();
        let frame = read_back(&path);
        assert_eq!(frame.width as usize, width);
        assert_eq!(frame.height as usize, height);
        assert!(!frame.has_alpha);
        for row in 0..height {
            for column in 0..width {
                // The reader normalises a bottom-up file back to top-down, so
                // the picture it answers with is the picture that was written.
                let base = (row * width + column) * 4;
                assert_eq!(
                    frame.rgba16[base],
                    u16::from(pixels[(row * width + column) * 4]) * 257
                );
                assert_eq!(
                    frame.rgba16[base + 1],
                    u16::from(pixels[(row * width + column) * 4 + 1]) * 257
                );
                assert_eq!(
                    frame.rgba16[base + 2],
                    u16::from(pixels[(row * width + column) * 4 + 2]) * 257
                );
            }
        }
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn run_length_compression_carries_the_same_pixels() {
        let width = 16;
        let height = 8;
        let mut pixels = picture(width, height);
        // Paint whole bands so the encoder meets long runs.
        for row in 0..height {
            for column in 0..width {
                let base = (row * width + column) * 4;
                if row % 2 == 0 {
                    pixels[base] = 3;
                    pixels[base + 1] = 4;
                    pixels[base + 2] = 5;
                }
            }
        }
        let settings = Settings {
            source: None,
            timeline: None,
            reels: BTreeMap::new(),
            output: PathBuf::from("out.tga"),
            number_padding: 4,
            start_number: 0,
            frame_start: 0,
            frame_end: 0,
            frame_count: 0,
            frame_rate: None,
            bit_depth: BitDepth::Depth32,
            alpha: AlphaMode::Keep,
            source_alpha: SourceAlpha::Auto,
            rle: true,
            origin: Origin::TopLeft,
            order: Order::LeftToRight,
            background: [0, 0, 0],
            workers: 1,
            yolo: false,
        };
        let directory = std::env::temp_dir().join("tga-sequence-rle");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("run.tga");
        let frame_planned = PlannedFrame {
            number: 0,
            path: path.clone(),
            source: PathBuf::from("unused"),
            source_frame: 0,
        };
        let bytes = write_frame(&frame_planned, &pixels, width, height, &settings).unwrap();
        assert!(bytes > 0);
        let frame = read_back(&path);
        assert_eq!(frame.width as usize, width);
        assert_eq!(frame.height as usize, height);
        for pixel in 0..width * height {
            let base = pixel * 4;
            assert_eq!(frame.rgba16[base], u16::from(pixels[base]) * 257);
            assert_eq!(frame.rgba16[base + 1], u16::from(pixels[base + 1]) * 257);
            assert_eq!(frame.rgba16[base + 2], u16::from(pixels[base + 2]) * 257);
            assert_eq!(frame.rgba16[base + 3], u16::from(pixels[base + 3]) * 257);
        }
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn the_descriptor_declares_origin_and_order_and_no_interleaving() {
        let mut settings = Settings {
            source: None,
            timeline: None,
            reels: BTreeMap::new(),
            output: PathBuf::from("out.tga"),
            number_padding: 4,
            start_number: 0,
            frame_start: 0,
            frame_end: 0,
            frame_count: 0,
            frame_rate: None,
            bit_depth: BitDepth::Depth24,
            alpha: AlphaMode::Keep,
            source_alpha: SourceAlpha::Auto,
            rle: false,
            origin: Origin::BottomLeft,
            order: Order::LeftToRight,
            background: [0, 0, 0],
            workers: 1,
            yolo: false,
        };
        assert_eq!(tga_header(4, 4, &settings)[17], 0x00);

        settings.origin = Origin::TopLeft;
        assert_eq!(tga_header(4, 4, &settings)[17], 0x20);

        settings.order = Order::RightToLeft;
        assert_eq!(tga_header(4, 4, &settings)[17], 0x30);

        settings.bit_depth = BitDepth::Depth32;
        assert_eq!(tga_header(4, 4, &settings)[17], 0x38);

        // Bits 6 and 7 carry the interleaving field, which this picture never
        // uses; setting either would misdeclare the storage layout.
        for origin in [Origin::BottomLeft, Origin::TopLeft] {
            for order in [Order::LeftToRight, Order::RightToLeft] {
                settings.origin = origin;
                settings.order = order;
                assert_eq!(tga_header(4, 4, &settings)[17] & 0xC0, 0);
            }
        }
    }

    #[test]
    fn a_right_to_left_picture_reads_back_the_way_it_was_written() {
        let width = 11;
        let height = 6;
        let pixels = picture(width, height);
        let settings = Settings {
            source: None,
            timeline: None,
            reels: BTreeMap::new(),
            output: PathBuf::from("out.tga"),
            number_padding: 4,
            start_number: 0,
            frame_start: 0,
            frame_end: 0,
            frame_count: 0,
            frame_rate: None,
            bit_depth: BitDepth::Depth32,
            alpha: AlphaMode::Keep,
            source_alpha: SourceAlpha::Auto,
            rle: false,
            origin: Origin::TopLeft,
            order: Order::RightToLeft,
            background: [0, 0, 0],
            workers: 1,
            yolo: false,
        };
        let directory = std::env::temp_dir().join("tga-sequence-order");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("mirror.tga");
        let planned = PlannedFrame {
            number: 0,
            path: path.clone(),
            source: PathBuf::from("unused"),
            source_frame: 0,
        };
        write_frame(&planned, &pixels, width, height, &settings).unwrap();

        // The descriptor declares both the origin and the order, and the reader
        // undoes both, so the picture it answers with is the one written.
        let written = std::fs::read(&path).unwrap();
        assert_eq!(written[17] & 0x30, 0x30);
        let frame = read_back(&path);
        assert_eq!(frame.width as usize, width);
        assert_eq!(frame.height as usize, height);
        for pixel in 0..width * height {
            let base = pixel * 4;
            assert_eq!(frame.rgba16[base], u16::from(pixels[base]) * 257);
            assert_eq!(frame.rgba16[base + 1], u16::from(pixels[base + 1]) * 257);
            assert_eq!(frame.rgba16[base + 2], u16::from(pixels[base + 2]) * 257);
            assert_eq!(frame.rgba16[base + 3], u16::from(pixels[base + 3]) * 257);
        }
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn a_numbering_template_takes_its_own_width() {
        let (prefix, width, suffix) = split_numbering_template("shot/frame_%06d.tga").unwrap();
        assert_eq!(prefix, "shot/frame_");
        assert_eq!(width, Some(6));
        assert_eq!(suffix, ".tga");
        assert_eq!(
            sequence_path(Path::new("shot/frame_%06d.tga"), 7, 4, "frame").unwrap(),
            PathBuf::from("shot/frame_000007.tga")
        );
        assert!(split_numbering_template("shot/frame.tga").is_err());
    }

    #[test]
    fn retime_maps_equal_rates_one_to_one_and_a_different_rate_by_the_ratio() {
        let twenty_four = disc_library::timeline_edl::Rational::new(24, 1);
        let twelve = disc_library::timeline_edl::Rational::new(12, 1);
        for index in 0..50i128 {
            assert_eq!(retime(index, &twenty_four, &twenty_four), index);
        }
        assert_eq!(retime(10, &twenty_four, &twelve), 20);
        assert_eq!(retime(10, &twelve, &twenty_four), 5);
        assert_eq!(last_frame_index(100, &twenty_four, &twenty_four), 99);
        assert_eq!(last_frame_index(100, &twenty_four, &twelve), 49);
    }

    #[test]
    fn mixed_rate_span_samples_full_timeline_duration_within_reel_bounds() {
        let timeline_rate = disc_library::timeline_edl::Rational::new(30, 1);
        let reel_rate = disc_library::timeline_edl::Rational::new(24, 1);
        let span = TimelineSpan {
            source: PathBuf::from("reel.mp4"),
            from: 0,
            length: 30,
            timeline_in: disc_library::timeline_edl::Rational::from_int(0),
            source_in: disc_library::timeline_edl::Rational::from_int(0),
            source_from: 0,
            source_end: 24,
            source_rate: reel_rate,
        };
        let sampled: Vec<u64> = (0..30)
            .map(|index| source_frame_for_span(&span, index, index, &timeline_rate, &timeline_rate))
            .collect();
        assert_eq!(sampled.len(), 30);
        assert_eq!(sampled[0], 0);
        assert_eq!(sampled[29], 23);
        assert!(sampled.windows(2).all(|pair| pair[0] <= pair[1]));
        for expected in 0..24u64 {
            assert!(
                sampled.contains(&expected),
                "source frame {expected} is covered across the 30 timeline frames"
            );
        }

        // Overriding output rate back to 24 fps maps one-to-one with no dropped
        // source frames.
        let native_sampled: Vec<u64> = (0..24)
            .map(|index| {
                let offset = retime(i128::from(index), &timeline_rate, &reel_rate) as u64;
                source_frame_for_span(&span, index, offset, &timeline_rate, &reel_rate)
            })
            .collect();
        let expected_linear: Vec<u64> = (0..24).collect();
        assert_eq!(native_sampled, expected_linear);
    }

    /// A real still picture written by the product's own slate encoder, so the
    /// export tests run on real media rather than a stub.
    fn slate_still(directory: &Path, name: &str) -> PathBuf {
        let output = directory.join(name);
        crate::timecode_slate::operation(&json!({
            "action": "slate",
            "burn_in": true,
            "start_timecode": "01:00:00:00",
            "width": 64,
            "height": 48,
            "output": output.to_string_lossy(),
        }))
        .unwrap_or_else(|error| panic!("the slate still is written: {error}"));
        assert!(output.is_file(), "the slate still is written");
        output
    }

    fn base_settings(output: PathBuf) -> Settings {
        Settings {
            source: None,
            timeline: None,
            reels: BTreeMap::new(),
            output,
            number_padding: 4,
            start_number: 0,
            frame_start: 0,
            frame_end: 0,
            frame_count: 0,
            frame_rate: None,
            bit_depth: BitDepth::Depth32,
            alpha: AlphaMode::Keep,
            source_alpha: SourceAlpha::Auto,
            rle: false,
            origin: Origin::BottomLeft,
            order: Order::LeftToRight,
            background: [0, 0, 0],
            workers: 0,
            yolo: false,
        }
    }

    #[test]
    fn cancelled_export_refuses_immediately() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("tga-sequence-cancelled");

        let cancel = AtomicBool::new(true);
        let err = operation_with_cancel(
            &json!({"source": "nonexistent.tga", "output": "out"}),
            Some(&cancel),
        )
        .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");

        // Verify engine_cli::operation_cancellable routes cancellation to
        // tga_sequence_export, the entry the CLI and the RPC surfaces use.
        let cli_err = crate::engine_cli::operation_cancellable(
            OPERATION_NAME,
            r#"{"source":"nonexistent.tga","output":"out"}"#,
            &cancel,
        )
        .unwrap_err();
        assert!(cli_err.contains("cancelled"), "{cli_err}");
    }

    #[test]
    fn a_cancelled_run_leaves_nothing_behind_and_a_later_export_succeeds() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("tga-sequence-cancel-then-export");
        let directory = std::env::temp_dir().join("tga-sequence-cancel-then-export");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();

        let source = slate_still(&directory, "slate.png");
        let folder = directory.join("out");
        std::fs::create_dir_all(&folder).unwrap();
        let request = json!({
            "source": source.to_string_lossy(),
            "output": folder.join("shot_%04d.tga").to_string_lossy(),
            "bit_depth": "32",
        });

        // The cancelled run refuses before writing anything.
        let cancel = AtomicBool::new(true);
        let err = operation_with_cancel(&request, Some(&cancel)).unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        let leftovers: Vec<String> = std::fs::read_dir(&folder)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            leftovers.is_empty(),
            "a cancelled run leaves no partial or staged output: {leftovers:?}"
        );

        // The very same request succeeds once cancellation is lifted, and the
        // picture reads back through the product reader.
        let receipt = operation_with_cancel(&request, None).unwrap();
        assert_eq!(receipt["operation"], OPERATION_NAME);
        assert_eq!(receipt["frames"], 1);
        assert_eq!(receipt["width"], 64);
        assert_eq!(receipt["height"], 48);
        let written = PathBuf::from(receipt["files"][0]["path"].as_str().unwrap());
        assert_eq!(
            written.file_name().unwrap(),
            "shot_0000.tga",
            "the receipt names the picture it wrote"
        );
        let frame = read_back(&written);
        assert_eq!(frame.width as usize, 64);
        assert_eq!(frame.height as usize, 48);

        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn standard_mode_accounts_the_export_and_releases_it() {
        use disc_library::memory_budget::{
            apply_shared_config, shared_config, shared_dispatch_host_bytes, shared_status,
            BudgetConfig, Ceiling, ResourceMode,
        };

        struct BudgetRestore(BudgetConfig);
        impl Drop for BudgetRestore {
            fn drop(&mut self) {
                let _ = apply_shared_config(self.0);
            }
        }

        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("tga-sequence-standard-budget");
        let _restore = BudgetRestore(shared_config());

        let directory = std::env::temp_dir().join("tga-sequence-standard-budget");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let source = slate_still(&directory, "slate.png");
        let mut settings = base_settings(directory.join("out").join("shot_%04d.tga"));
        settings.source = Some(source.clone());
        settings.workers = 4;

        // A generous ceiling: the export reserves its whole working set, runs,
        // and releases the reservation when it finishes.
        let _ = apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(256 << 20),
            reserve: Some(0),
        });
        let before = shared_dispatch_host_bytes();
        let report = export(&settings)
            .unwrap_or_else(|error| panic!("the export runs under Standard mode: {error}"));
        assert_eq!(report.frames, 1);
        assert!(!report.yolo);
        assert_eq!(
            shared_dispatch_host_bytes(),
            before,
            "the reservation is released when the export finishes"
        );

        // The reservation itself accounts the full working set for the full
        // lifetime of the retained buffers and fits the worker count.
        let pixels = 64u64 * 48;
        let bytes_per_pixel = settings.bit_depth.bytes_per_pixel() as u64;
        let per_worker = pixels
            .saturating_mul(4)
            .saturating_add(pixels.saturating_mul(bytes_per_pixel).saturating_mul(2))
            .saturating_add(pixels / RLE_PACKET_PIXELS as u64)
            .saturating_add(128);
        let retained = 512u64;
        let planned = vec![PlannedFrame {
            number: 0,
            path: settings.output.clone(),
            source: source.clone(),
            source_frame: 0,
        }];
        let pre = shared_dispatch_host_bytes();
        let (workers, lease) =
            reserve_export_memory(&settings, &planned, 64, 48, 4, ResourceMode::Standard).unwrap();
        assert!(
            (1..=4).contains(&workers),
            "the worker count fits the budget"
        );
        assert!(lease.bytes() > 0, "the reservation is live");
        assert_eq!(
            lease.bytes(),
            retained.saturating_add((workers as u64).saturating_mul(per_worker)),
            "the reservation covers planning plus every worker's working set"
        );
        assert_eq!(
            shared_dispatch_host_bytes(),
            pre.saturating_add(lease.bytes()),
            "the reservation is pinned in the ledger while it is live"
        );
        drop(lease);
        assert_eq!(
            shared_dispatch_host_bytes(),
            pre,
            "dropping the lease returns the headroom at once"
        );

        // A ceiling too tight for the working set refuses with a scoped error
        // naming the operation, the budget and the mode, and writes nothing.
        let _ = apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16 << 10),
            reserve: Some(0),
        });
        let status = shared_status();
        assert_eq!(status.mode, ResourceMode::Standard);
        let refused_folder = directory.join("refused");
        settings.output = refused_folder.join("shot_%04d.tga");
        let err = reserve_export_memory(&settings, &planned, 64, 48, 4, ResourceMode::Standard)
            .unwrap_err();
        assert!(
            err.contains("exceeding the available memory budget"),
            "the refusal names the budget: {err}"
        );
        assert!(
            err.contains("Standard"),
            "the refusal names the mode: {err}"
        );
        assert!(
            err.starts_with(OPERATION_NAME),
            "the refusal is scoped: {err}"
        );
        let err = export(&settings).unwrap_err();
        assert!(
            err.contains("exceeding the available memory budget"),
            "{err}"
        );
        let leftovers = std::fs::read_dir(&refused_folder)
            .map(|entries| entries.count())
            .unwrap_or(0);
        assert_eq!(leftovers, 0, "the refused run writes no pictures");

        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn yolo_lifts_the_export_budget_globally_and_per_operation() {
        use disc_library::memory_budget::{
            apply_shared_config, shared_config, shared_dispatch_host_bytes, BudgetConfig, Ceiling,
            ResourceMode,
        };

        struct BudgetRestore(BudgetConfig);
        impl Drop for BudgetRestore {
            fn drop(&mut self) {
                let _ = apply_shared_config(self.0);
            }
        }

        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("tga-sequence-yolo-budget");
        let _restore = BudgetRestore(shared_config());

        let directory = std::env::temp_dir().join("tga-sequence-yolo-budget");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let source = slate_still(&directory, "slate.png");
        let mut settings = base_settings(directory.join("out").join("shot_%04d.tga"));
        settings.source = Some(source.clone());
        settings.workers = 4;

        let planned = vec![PlannedFrame {
            number: 0,
            path: settings.output.clone(),
            source: source.clone(),
            source_frame: 0,
        }];

        // A ceiling far too tight for the working set, in global YOLO mode:
        // the reservation is lifted and the export still runs.
        let _ = apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(16 << 10),
            reserve: Some(0),
        });
        let (workers, lease) =
            reserve_export_memory(&settings, &planned, 64, 48, 4, ResourceMode::Yolo).unwrap();
        assert_eq!(workers, 4, "YOLO runs at the requested worker count");
        assert_eq!(lease.bytes(), 0, "YOLO imposes no ceiling reservation");
        let before = shared_dispatch_host_bytes();
        let report = export(&settings)
            .unwrap_or_else(|error| panic!("the export runs under global YOLO: {error}"));
        assert_eq!(report.frames, 1);
        assert_eq!(
            shared_dispatch_host_bytes(),
            before,
            "the global YOLO run releases its ledger entries"
        );

        // The same tight ceiling in Standard mode refuses, and the per-
        // operation yolo switch lifts the budget for this export alone.
        let _ = apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16 << 10),
            reserve: Some(0),
        });
        let standard_refused =
            reserve_export_memory(&settings, &planned, 64, 48, 4, ResourceMode::Standard).is_err();
        assert!(
            standard_refused,
            "Standard mode refuses the tight ceiling that YOLO lifts"
        );
        let mut yolo = settings.clone();
        yolo.yolo = true;
        let (workers, lease) =
            reserve_export_memory(&yolo, &planned, 64, 48, 4, ResourceMode::Yolo).unwrap();
        assert_eq!(
            workers, 4,
            "the per-operation switch runs at the requested count"
        );
        assert_eq!(
            lease.bytes(),
            0,
            "the per-operation switch imposes no ceiling"
        );
        let receipt = operation_with_cancel(
            &json!({
                "source": source.to_string_lossy(),
                "output": directory.join("yolo").join("shot_%04d.tga").to_string_lossy(),
                "bit_depth": "32",
                "yolo": true,
            }),
            None,
        )
        .unwrap_or_else(|error| panic!("the per-operation YOLO export runs: {error}"));
        assert_eq!(
            receipt["yolo"], true,
            "the receipt discloses the lifted budget"
        );
        assert_eq!(receipt["frames"], 1);

        std::fs::remove_dir_all(&directory).ok();
    }

    /// A real multi-frame H.264 movie written by the product's own slideshow
    /// encoder, used to exercise overlapping multi-worker exports on real media.
    fn real_movie(directory: &Path, still: &Path, name: &str, duration_ms: u64) -> PathBuf {
        let output = directory.join(name);
        crate::engine_cli::operation(
            "photo_slideshow",
            &json!({
                "images": [{"path": still.to_string_lossy(), "duration_ms": duration_ms}],
                "width": 64,
                "height": 48,
                "fps": 30,
                "denominator": 1,
                "transition": "cut",
                "transition_ms": 0,
                "motion": "still",
                "output": output.to_string_lossy(),
            })
            .to_string(),
        )
        .unwrap_or_else(|error| panic!("the real H.264 fixture is written: {error}"));
        assert!(output.is_file(), "the real H.264 fixture is written");
        output
    }

    #[test]
    fn explicit_workers_are_honored_without_clamping_and_yolo_auto_uses_all_cores() {
        let host = disc_library::memory_budget::host_cpu_cores().max(1);
        let mut settings = base_settings(PathBuf::from("out_%04d.tga"));
        settings.yolo = false;
        settings.workers = host + 3;
        assert_eq!(
            settings.effective_workers(),
            host + 3,
            "explicit user-requested worker counts are honored per R16 without clamping"
        );

        settings.yolo = true;
        settings.workers = 0;
        assert_eq!(
            settings.effective_workers(),
            host,
            "YOLO without an explicit worker count uses all measured host CPU cores"
        );
    }

    #[test]
    fn per_export_yolo_keeps_shared_budget_isolated_across_concurrent_operations() {
        use disc_library::memory_budget::{
            apply_shared_config, budget_config_epoch, local_config, shared_config,
            shared_dispatch_host_bytes, shared_mode, shared_status, BudgetConfig, Ceiling,
            ResourceMode,
        };
        use std::sync::Barrier;

        struct BudgetRestore(BudgetConfig);
        impl Drop for BudgetRestore {
            fn drop(&mut self) {
                let _ = apply_shared_config(self.0);
            }
        }

        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("tga-sequence-concurrent-yolo");
        let _restore = BudgetRestore(shared_config());

        let directory = std::env::temp_dir().join("tga-sequence-concurrent-yolo");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let still = slate_still(&directory, "slate.png");
        let movie = real_movie(&directory, &still, "reel.mp4", 1000);

        let tight_standard = BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16 << 10),
            reserve: Some(0),
        };
        let _ = apply_shared_config(tight_standard);
        let epoch_before = budget_config_epoch();
        let reserved_before = shared_dispatch_host_bytes();

        let mut yolo_a = base_settings(directory.join("yolo_a").join("a_%04d.tga"));
        yolo_a.source = Some(movie.clone());
        yolo_a.workers = 3;
        yolo_a.yolo = true;

        let mut yolo_b = base_settings(directory.join("yolo_b").join("b_%04d.tga"));
        yolo_b.source = Some(movie.clone());
        yolo_b.workers = 3;
        yolo_b.yolo = true;

        let mut standard = base_settings(directory.join("standard").join("s_%04d.tga"));
        standard.source = Some(still.clone());
        standard.workers = 1;
        standard.yolo = false;

        let start = Barrier::new(3);
        let finished = AtomicUsize::new(0);
        let observed_standard_refusals = AtomicUsize::new(0);

        let (res_a, res_b) = std::thread::scope(|scope| {
            let handle_a = scope.spawn(|| {
                start.wait();
                let res = export(&yolo_a);
                finished.fetch_add(1, Ordering::Release);
                res
            });
            let handle_b = scope.spawn(|| {
                start.wait();
                let res = export(&yolo_b);
                finished.fetch_add(1, Ordering::Release);
                res
            });
            let observer = scope.spawn(|| {
                start.wait();
                loop {
                    assert_eq!(
                        shared_config(),
                        tight_standard,
                        "per-export YOLO must never mutate process-wide shared_config"
                    );
                    assert_eq!(
                        shared_mode(),
                        ResourceMode::Standard,
                        "concurrent threads must continue observing Standard mode"
                    );
                    assert_eq!(
                        shared_status().mode,
                        ResourceMode::Standard,
                        "shared_status on concurrent threads must stay in Standard mode"
                    );
                    assert_eq!(
                        budget_config_epoch(),
                        epoch_before,
                        "per-export YOLO must not bump process-wide budget_config_epoch"
                    );
                    let err = export(&standard).expect_err(
                        "concurrent Standard export must still be refused under the tight ceiling",
                    );
                    assert!(
                        err.contains("exceeding the available memory budget")
                            && err.contains("Standard"),
                        "unexpected concurrent Standard refusal: {err}"
                    );
                    observed_standard_refusals.fetch_add(1, Ordering::Relaxed);
                    if finished.load(Ordering::Acquire) >= 2 {
                        break;
                    }
                    std::thread::yield_now();
                }
            });
            observer.join().unwrap();
            (handle_a.join().unwrap(), handle_b.join().unwrap())
        });

        let report_a = res_a.unwrap_or_else(|e| panic!("overlapping YOLO export A failed: {e}"));
        let report_b = res_b.unwrap_or_else(|e| panic!("overlapping YOLO export B failed: {e}"));
        assert_eq!(report_a.frames, 30);
        assert_eq!(report_b.frames, 30);
        assert!(report_a.yolo && report_b.yolo);
        assert!(
            observed_standard_refusals.load(Ordering::Relaxed) >= 1,
            "concurrent Standard refusal was verified during overlapping YOLO exports"
        );
        assert_eq!(shared_config(), tight_standard);
        assert_eq!(budget_config_epoch(), epoch_before);
        assert_eq!(local_config(), None);
        assert_eq!(shared_dispatch_host_bytes(), reserved_before);

        // Restore the shared budget before reading back the written Targa
        // frames under the default Standard reader.
        drop(_restore);
        assert_eq!(read_back(&report_a.files[0].path).width, 64);
        assert_eq!(read_back(&report_b.files[29].path).height, 48);

        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn per_export_yolo_does_not_overwrite_concurrent_shared_budget_change() {
        use disc_library::memory_budget::{
            apply_shared_config, shared_config, BudgetConfig, Ceiling, ResourceMode,
        };
        use std::sync::Barrier;

        struct BudgetRestore(BudgetConfig);
        impl Drop for BudgetRestore {
            fn drop(&mut self) {
                let _ = apply_shared_config(self.0);
            }
        }

        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("tga-sequence-concurrent-budget-update");
        let _restore = BudgetRestore(shared_config());

        let directory = std::env::temp_dir().join("tga-sequence-concurrent-budget-update");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let still = slate_still(&directory, "slate.png");
        let movie = real_movie(&directory, &still, "reel.mp4", 2000);

        let initial = BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16 << 10),
            reserve: Some(0),
        };
        let updated = BudgetConfig {
            mode: ResourceMode::Performance,
            ceiling: Ceiling::Bytes(64 << 20),
            reserve: Some(0),
        };
        let _ = apply_shared_config(initial);

        let mut yolo = base_settings(directory.join("yolo").join("y_%04d.tga"));
        yolo.source = Some(movie);
        yolo.workers = 2;
        yolo.yolo = true;

        let start = Barrier::new(2);
        let report = std::thread::scope(|scope| {
            let export_handle = scope.spawn(|| {
                start.wait();
                export(&yolo)
            });
            start.wait();
            std::thread::sleep(std::time::Duration::from_millis(20));
            let _ = apply_shared_config(updated);
            export_handle.join().unwrap()
        })
        .unwrap_or_else(|e| {
            panic!("per-export YOLO export failed during concurrent config update: {e}")
        });

        assert_eq!(report.frames, 60);
        assert!(report.yolo);
        assert_eq!(read_back(&report.files[59].path).width, 64);
        assert_eq!(
            shared_config(),
            updated,
            "finishing a per-export YOLO run must never restore a stale shared budget config"
        );

        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn plan_frames_honors_cancellation_inside_large_frame_range_loop() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("tga-sequence-cancel-plan-loop");
        let directory = std::env::temp_dir().join("tga-sequence-cancel-plan-loop");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();

        let source = slate_still(&directory, "slate.png");
        let out_dir = directory.join("out");
        std::fs::create_dir_all(&out_dir).unwrap();

        let mut settings = base_settings(out_dir.join("shot_%04d.tga"));
        settings.source = Some(source);
        // Without an in-loop cancellation check, scanning 10^12 frames would
        // keep planning busy for hours.
        settings.frame_count = 1_000_000_000_000;

        let cancel = AtomicBool::new(false);
        let started = std::time::Instant::now();
        let result = std::thread::scope(|scope| {
            let trigger = scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(25));
                cancel.store(true, Ordering::Release);
            });
            let res = export_with_cancel(&settings, Some(&cancel));
            trigger.join().unwrap();
            res
        });

        let err = result.expect_err("large frame_count planning stops promptly when cancelled");
        assert!(err.contains("cancelled"), "{err}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "planning cancellation returned promptly in {:?}",
            started.elapsed()
        );
        let leftovers = std::fs::read_dir(&out_dir).unwrap().count();
        assert_eq!(leftovers, 0, "cancelled planning writes nothing");

        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn timeline_reel_probing_honors_cancellation_inside_loop() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("tga-sequence-cancel-reel-probe");
        let directory = std::env::temp_dir().join("tga-sequence-cancel-reel-probe");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();

        let reel_one = slate_still(&directory, "reel_one.png");
        let reel_two = slate_still(&directory, "reel_two.png");
        let edit = directory.join("two_reels.xml");
        std::fs::write(
            &edit,
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <timeline format=\"timeline.interchange\" title=\"Two Reels\" frame-rate=\"30/1\">\n\
             <track kind=\"video\" name=\"Picture\" timebase=\"30/1\">\n\
             <clip name=\"ShotA\" reel=\"REEL01\" source-in=\"0/1\" source-out=\"1/30\" timeline-in=\"0/1\"/>\n\
             <clip name=\"ShotB\" reel=\"REEL02\" source-in=\"0/1\" source-out=\"1/30\" timeline-in=\"1/30\"/>\n\
             </track>\n\
             </timeline>\n",
        )
        .unwrap();

        let mut settings = base_settings(directory.join("out").join("cut_%04d.tga"));
        settings.timeline = Some(edit);
        settings.reels.insert("REEL01".to_owned(), reel_one);
        settings.reels.insert("REEL02".to_owned(), reel_two);

        let cancel = AtomicBool::new(false);
        let mut probed = 0usize;
        let err = timeline_spans_with_probe(&settings, Some(&cancel), |reel_path| {
            let frame = read_export_frame(
                reel_path,
                &disc_library::preview_media_io::FrameSelector::default(),
                None,
                disc_library::memory_budget::ResourceMode::Standard,
            )?;
            probed += 1;
            cancel.store(true, Ordering::Release);
            Ok(frame)
        })
        .err()
        .expect("cancelling after the first reel stops probing before the second reel");
        assert!(err.contains("cancelled"), "{err}");
        assert_eq!(
            probed, 1,
            "reel probing stopped after the first reel instead of probing remaining reels"
        );

        // Without cancellation, the exact same timeline probes both reels and
        // produces both spans.
        let uncancelled = AtomicBool::new(false);
        let mut uncancelled_probed = 0usize;
        let (spans, _, _, width, height) =
            timeline_spans_with_probe(&settings, Some(&uncancelled), |reel_path| {
                uncancelled_probed += 1;
                read_export_frame(
                    reel_path,
                    &disc_library::preview_media_io::FrameSelector::default(),
                    None,
                    disc_library::memory_budget::ResourceMode::Standard,
                )
            })
            .unwrap();
        assert_eq!(uncancelled_probed, 2);
        assert_eq!(spans.len(), 2);
        assert_eq!((width, height), (64, 48));

        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn commit_staged_honors_cancellation_and_rolls_back_without_partial_output() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("tga-sequence-cancel-commit");
        let directory = std::env::temp_dir().join("tga-sequence-cancel-commit");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();

        let width = 8usize;
        let height = 6usize;
        let settings = base_settings(directory.join("out").join("shot_%04d.tga"));
        let make_tga = |r: u8, g: u8, b: u8| -> Vec<u8> {
            let mut pixels = vec![0u8; width * height * 4];
            for pixel in 0..(width * height) {
                let base = pixel * 4;
                pixels[base] = r;
                pixels[base + 1] = g;
                pixels[base + 2] = b;
                pixels[base + 3] = 255;
            }
            encode_picture(&pixels, width, height, &settings).unwrap()
        };

        let stage_batch = |folder: &Path, count: usize, r: u8, g: u8, b: u8| -> Vec<StagedFrame> {
            std::fs::create_dir_all(folder).unwrap();
            let encoded = make_tga(r, g, b);
            (0..count)
                .map(|index| {
                    let destination = folder.join(format!("shot_{index:04}.tga"));
                    let staging = staging_path_for(&destination, index as u64);
                    std::fs::write(&staging, &encoded).unwrap();
                    StagedFrame {
                        file: WrittenFile {
                            path: destination.clone(),
                            number: index as i64,
                            source_frame: index as u64,
                            bytes: encoded.len() as u64,
                        },
                        staging,
                        destination,
                    }
                })
                .collect()
        };

        let dir_entries = |folder: &Path| -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(folder)
                .unwrap()
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        };

        // 1. Fresh destination: cancellation mid-rename rolls back already
        // renamed files and removes all remaining staged files.
        let fresh_dir = directory.join("fresh");
        let staged = stage_batch(&fresh_dir, 4, 200, 40, 20);
        let cancel = AtomicBool::new(false);
        let mut rename_calls = 0usize;
        let err = commit_staged_with_rename(staged, Some(&cancel), |from, to| {
            std::fs::rename(from, to)?;
            rename_calls += 1;
            if rename_calls == 2 {
                cancel.store(true, Ordering::Release);
            }
            Ok(())
        })
        .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert_eq!(
            rename_calls, 2,
            "commit stopped immediately after cancellation instead of renaming remaining frames"
        );
        assert!(
            dir_entries(&fresh_dir).is_empty(),
            "fresh commit cancellation leaves no partial published or staging files: {:?}",
            dir_entries(&fresh_dir)
        );

        // 2. Overwriting an existing published sequence: test cancellation
        // (a) after a frame rename, (b) right after backing up a destination
        // before placing its replacement, and (c) right after the final rename
        // before backup deletion. Every case must restore the exact original
        // sequence and leave zero staging or backup files behind.
        let overwrite_dir = directory.join("overwrite");
        std::fs::create_dir_all(&overwrite_dir).unwrap();
        let original_bytes: Vec<Vec<u8>> = (0..3)
            .map(|index| {
                let bytes = make_tga(10 + index as u8 * 20, 120, 220);
                std::fs::write(overwrite_dir.join(format!("shot_{index:04}.tga")), &bytes).unwrap();
                bytes
            })
            .collect();

        // Each overwritten frame does 2 renames (dest->bak, stage->dest), so
        // 3 frames perform 6 renames total: trigger at rename 2 (between frames),
        // rename 3 (after backup, before staging rename), and rename 6 (final rename).
        for trigger_at in [2usize, 3, 6] {
            let staged = stage_batch(&overwrite_dir, 3, 250, 15, 15);
            let cancel = AtomicBool::new(false);
            let mut renames = 0usize;
            let err = commit_staged_with_rename(staged, Some(&cancel), |from, to| {
                std::fs::rename(from, to)?;
                renames += 1;
                if renames == trigger_at {
                    cancel.store(true, Ordering::Release);
                }
                Ok(())
            })
            .unwrap_err();
            assert!(err.contains("cancelled"), "trigger_at={trigger_at}: {err}");
            assert_eq!(
                renames, trigger_at,
                "commit stopped immediately at rename {trigger_at}"
            );
            assert_eq!(
                dir_entries(&overwrite_dir),
                vec!["shot_0000.tga", "shot_0001.tga", "shot_0002.tga"],
                "no staging or backup files remain after rollback at trigger_at={trigger_at}"
            );
            for (index, expected) in original_bytes.iter().enumerate() {
                let path = overwrite_dir.join(format!("shot_{index:04}.tga"));
                let actual = std::fs::read(&path).unwrap();
                assert_eq!(
                    actual, *expected,
                    "original frame {index} was restored verbatim at trigger_at={trigger_at}"
                );
                let frame = read_back(&path);
                assert_eq!(
                    (frame.width as usize, frame.height as usize),
                    (width, height)
                );
            }
        }

        // 3. Control: without cancellation, the new sequence commits cleanly
        // and replaces all three frames with zero leftover backups.
        let staged = stage_batch(&overwrite_dir, 3, 40, 210, 90);
        let uncancelled = AtomicBool::new(false);
        let committed = commit_staged(staged, Some(&uncancelled)).unwrap();
        assert_eq!(committed.len(), 3);
        assert_eq!(
            dir_entries(&overwrite_dir),
            vec!["shot_0000.tga", "shot_0001.tga", "shot_0002.tga"]
        );
        let expected_new = make_tga(40, 210, 90);
        for index in 0..3 {
            let path = overwrite_dir.join(format!("shot_{index:04}.tga"));
            assert_eq!(std::fs::read(&path).unwrap(), expected_new);
            let frame = read_back(&path);
            assert_eq!(frame.rgba16[0], u16::from(40u8) * 257);
            assert_eq!(frame.rgba16[1], u16::from(210u8) * 257);
            assert_eq!(frame.rgba16[2], u16::from(90u8) * 257);
        }

        std::fs::remove_dir_all(&directory).ok();
    }
}
