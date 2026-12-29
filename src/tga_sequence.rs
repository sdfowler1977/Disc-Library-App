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
use std::sync::atomic::{AtomicUsize, Ordering};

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
    /// Resolves the effective worker count: the multicore host CPU baseline by
    /// default, bounded against oversubscription outside YOLO mode, and
    /// uncapped when YOLO mode is active.
    pub fn effective_workers(&self) -> usize {
        let host = disc_library::memory_budget::host_cpu_cores().max(1);
        let uncapped = self.yolo || disc_library::memory_budget::shared_config().mode.is_yolo();
        if self.workers == 0 {
            host
        } else if uncapped {
            self.workers
        } else {
            self.workers.min(host)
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
        let frame = disc_library::preview_media_io::read_source_frame(
            reel_path,
            &disc_library::preview_media_io::FrameSelector::default(),
            0,
        )
        .map_err(|error| format!("reel {name}: {error}"))?;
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
) -> Result<(Vec<PlannedFrame>, (i64, i64), (i64, i64), u32, u32), String> {
    let (spans, timeline_rate, reported_source_rate, width, height) =
        match settings.timeline.as_deref() {
            Some(_) => timeline_spans(settings)?,
            None => {
                let source = settings
                    .source
                    .as_deref()
                    .ok_or_else(|| format!("{OPERATION_NAME}: needs a source picture"))?;
                let frame = disc_library::preview_media_io::read_source_frame(
                    source,
                    &disc_library::preview_media_io::FrameSelector::default(),
                    0,
                )?;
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
        settings.frame_start + settings.frame_count - 1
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

/// Writes one picture and reports the bytes it occupies.
fn write_frame(
    frame: &PlannedFrame,
    picture: &[u8],
    width: usize,
    height: usize,
    settings: &Settings,
) -> Result<u64, String> {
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

/// Exports the pictures a request asks for.
pub fn export(settings: &Settings) -> Result<Report, String> {
    let (planned, frame_rate, source_frame_rate, width, height) = plan_frames(settings)?;
    let workers = settings.effective_workers();
    let width = width as usize;
    let height = height as usize;
    let next = AtomicUsize::new(0);
    let results: Vec<Result<(usize, WrittenFile), String>> = std::thread::scope(
        |scope| -> Result<Vec<Result<(usize, WrittenFile), String>>, String> {
            let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut produced = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(frame) = planned.get(index) else {
                            break;
                        };
                        let decoded = match disc_library::preview_media_io::read_source_frame(
                            &frame.source,
                            &disc_library::preview_media_io::FrameSelector {
                                frame: Some(frame.source_frame),
                                ..Default::default()
                            },
                            0,
                        ) {
                            Ok(decoded) => decoded,
                            Err(error) => {
                                produced.push(Err(error));
                                break;
                            }
                        };
                        if decoded.width as usize != width || decoded.height as usize != height {
                            produced.push(Err(format!(
                                "{}: the picture is {}x{}, not the {}x{} the sequence was planned at",
                                frame.source.display(),
                                decoded.width,
                                decoded.height,
                                width,
                                height
                            )));
                            break;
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
                        match write_frame(frame, &pixels, width, height, settings) {
                            Ok(bytes) => produced.push(Ok((
                                index,
                                WrittenFile {
                                    path: frame.path.clone(),
                                    number: frame.number,
                                    source_frame: frame.source_frame,
                                    bytes,
                                },
                            ))),
                            Err(error) => {
                                produced.push(Err(error));
                                break;
                            }
                        }
                    }
                    produced
                })
            })
            .collect();
            let mut collected = Vec::new();
            for handle in handles {
                let produced = handle
                    .join()
                    .map_err(|_| "A worker stopped while writing the sequence".to_owned())?;
                collected.extend(produced);
            }
            Ok(collected)
        },
    )?;

    let mut written: Vec<(usize, WrittenFile)> = results
        .into_iter()
        .map(|result| result)
        .collect::<Result<Vec<_>, _>>()?;
    written.sort_by_key(|(index, _)| *index);
    let files: Vec<WrittenFile> = written.into_iter().map(|(_, file)| file).collect();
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
    let settings = settings_from_request(request)?;
    let report = export(&settings)?;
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
}
