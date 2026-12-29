//! PNG image-sequence export: writes the requested frames of a movie as
//! numbered PNG files, one file per frame, through the native PNG encoder.
//!
//! The operation is the sequence-export counterpart of the alpha channel
//! export: the same precision reader, the same honest refusal of a field the
//! product cannot honour, and a report that states what was written. Every
//! encoding decision - colour type, bit depth, compression level, row filter
//! and interlacing - is a runtime setting; the frame range, the frame rate
//! and the file naming belong to the request.

use std::path::PathBuf;

use serde_json::{json, Map, Value};

use crate::footage::{PrecisionFrame, PrecisionVideoReader};
use crate::time_remap::Picture;
use disc_library::png_encoder::{
    self, ColourType, Interlace as EncoderInterlace, Options as EncoderOptions,
    Picture as EncodedPicture, RowFilter as EncoderRowFilter,
};

/// The operation's name in the settings registry and on every surface.
pub const OPERATION_NAME: &str = "png_sequence";

/// The file name pattern the export uses when the request names none.
pub const DEFAULT_NAME_PATTERN: &str = "frame_{index:05}.png";

/// The colour types the operation publishes.
pub const COLOUR_TYPES: &[&str] = &["rgb", "rgba"];

/// The bit depths the operation publishes.
pub const BIT_DEPTHS: &[&str] = &["8", "16"];

/// The row filters the operation publishes.
pub const ROW_FILTERS: &[&str] = &["auto", "none", "sub", "up", "avg", "paeth"];

/// The interlacing modes the operation publishes.
pub const INTERLACES: &[&str] = &["none", "adam7"];

/// The placeholders a file name pattern may carry.
pub const PLACEHOLDERS: [&str; 3] = ["index", "frame", "time"];

/// The default number of decoded frames cached in Standard resource mode
/// when `read_cache_frames` is automatic (`0`).
pub const DEFAULT_STANDARD_READ_CACHE_FRAMES: usize = 4;

/// The default number of decoded frames cached in Performance resource mode
/// when `read_cache_frames` is automatic (`0`).
pub const DEFAULT_PERFORMANCE_READ_CACHE_FRAMES: usize = 16;

/// The minimum reader frame cache capacity in YOLO resource mode when
/// `read_cache_frames` is automatic (`0`); sources with more frames cache
/// every frame without an artificial cap.
pub const DEFAULT_YOLO_MIN_READ_CACHE_FRAMES: usize = 32;

/// Resolve the reader cache frame capacity from the requested setting, the
/// active resource mode, and the source frame count.
///
/// A positive configured count is honoured directly (floored at 2 because the
/// precision video reader keeps two slots for decode lookback). Zero selects
/// automatically from the active resource mode: Standard uses 4 frames,
/// Performance uses 16 frames, and YOLO scales to hold the full source without
/// an artificial software cache cap.
pub fn resolve_read_cache_frames(
    requested: u64,
    mode: disc_library::memory_budget::ResourceMode,
    frame_count: usize,
) -> usize {
    if requested > 0 {
        usize::try_from(requested).unwrap_or(usize::MAX).max(2)
    } else {
        match mode {
            disc_library::memory_budget::ResourceMode::Standard => {
                DEFAULT_STANDARD_READ_CACHE_FRAMES
            }
            disc_library::memory_budget::ResourceMode::Performance => {
                DEFAULT_PERFORMANCE_READ_CACHE_FRAMES
            }
            disc_library::memory_budget::ResourceMode::Yolo => {
                frame_count.max(DEFAULT_YOLO_MIN_READ_CACHE_FRAMES)
            }
        }
    }
}

/// The colour type the PNG files carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourChoice {
    /// Three samples per pixel: red, green and blue.
    Rgb,
    /// Four samples per pixel: red, green, blue and alpha.
    Rgba,
}

impl ColourChoice {
    /// The name the request and the settings registry use.
    pub fn label(self) -> &'static str {
        match self {
            ColourChoice::Rgb => "rgb",
            ColourChoice::Rgba => "rgba",
        }
    }

    /// Work the choice out from its published name.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "rgb" => Some(ColourChoice::Rgb),
            "rgba" => Some(ColourChoice::Rgba),
            _ => None,
        }
    }

    fn encoder(self) -> ColourType {
        match self {
            ColourChoice::Rgb => ColourType::Rgb,
            ColourChoice::Rgba => ColourType::Rgba,
        }
    }
}

/// The bit depth the PNG files carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitDepthChoice {
    /// Eight bits per sample.
    Depth8,
    /// Sixteen bits per sample.
    Depth16,
}

impl BitDepthChoice {
    /// Work the choice out from its published name.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim() {
            "8" => Some(BitDepthChoice::Depth8),
            "16" => Some(BitDepthChoice::Depth16),
            _ => None,
        }
    }

    fn encoder(self) -> u8 {
        match self {
            BitDepthChoice::Depth8 => 8,
            BitDepthChoice::Depth16 => 16,
        }
    }
}

/// The row filter the encoder applies, or lets the encoder choose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowFilterChoice {
    /// Let the encoder pick the cheapest filter per row.
    Auto,
    /// No filter at all.
    None,
    /// Each sample against its left neighbour.
    Sub,
    /// Each sample against the sample above it.
    Up,
    /// The average of the left and upper neighbours.
    Average,
    /// The Paeth predictor of the three neighbours.
    Paeth,
}

impl RowFilterChoice {
    /// The name the request and the settings registry use.
    pub fn label(self) -> &'static str {
        match self {
            RowFilterChoice::Auto => "auto",
            RowFilterChoice::None => "none",
            RowFilterChoice::Sub => "sub",
            RowFilterChoice::Up => "up",
            RowFilterChoice::Average => "avg",
            RowFilterChoice::Paeth => "paeth",
        }
    }

    /// Work the choice out from its published name.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(RowFilterChoice::Auto),
            "none" => Some(RowFilterChoice::None),
            "sub" => Some(RowFilterChoice::Sub),
            "up" => Some(RowFilterChoice::Up),
            "avg" | "average" => Some(RowFilterChoice::Average),
            "paeth" => Some(RowFilterChoice::Paeth),
            _ => None,
        }
    }

    fn encoder(self) -> EncoderRowFilter {
        match self {
            RowFilterChoice::Auto => EncoderRowFilter::Auto,
            RowFilterChoice::None => EncoderRowFilter::None,
            RowFilterChoice::Sub => EncoderRowFilter::Sub,
            RowFilterChoice::Up => EncoderRowFilter::Up,
            RowFilterChoice::Average => EncoderRowFilter::Average,
            RowFilterChoice::Paeth => EncoderRowFilter::Paeth,
        }
    }
}

/// The interlacing the PNG files carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterlaceChoice {
    /// No interlacing: one pass of progressively refined rows.
    None,
    /// Adam7 interlacing: seven passes that refine the picture.
    Adam7,
}

impl InterlaceChoice {
    /// The name the request and the settings registry use.
    pub fn label(self) -> &'static str {
        match self {
            InterlaceChoice::None => "none",
            InterlaceChoice::Adam7 => "adam7",
        }
    }

    /// Work the choice out from its published name.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "none" => Some(InterlaceChoice::None),
            "adam7" => Some(InterlaceChoice::Adam7),
            _ => None,
        }
    }

    fn encoder(self) -> EncoderInterlace {
        match self {
            InterlaceChoice::None => EncoderInterlace::None,
            InterlaceChoice::Adam7 => EncoderInterlace::Adam7,
        }
    }
}

/// A frame rate as an exact rational number of frames per second.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rate {
    /// The numerator of the rate.
    pub num: u64,
    /// The denominator of the rate.
    pub den: u64,
}

impl Rate {
    /// Parse a frame rate written as a whole number, a decimal, or a
    /// fraction, e.g. `24`, `23.976` or `24000/1001`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let text = text.trim();
        let invalid = || {
            format!(
                "{OPERATION_NAME}: frame_rate needs a positive rate like \"24\" \
                 or \"24000/1001\", got {text:?}"
            )
        };
        if text.is_empty() {
            return Err(invalid());
        }
        let (num, den) = if let Some((left, right)) = text.split_once('/') {
            let num = parse_whole(left).ok_or_else(invalid)?;
            let den = parse_whole(right).ok_or_else(invalid)?;
            (num, den)
        } else {
            let (whole, fraction) = match text.split_once('.') {
                Some((whole, fraction)) => (whole, Some(fraction)),
                None => (text, None),
            };
            let num = parse_whole(whole).ok_or_else(invalid)?;
            match fraction {
                None => (num, 1u64),
                Some(fraction) => {
                    if fraction.is_empty()
                        || fraction.len() > 9
                        || !fraction.bytes().all(|byte| byte.is_ascii_digit())
                    {
                        return Err(invalid());
                    }
                    let scale = 10u64.pow(fraction.len() as u32);
                    let part = parse_whole(fraction).ok_or_else(invalid)?;
                    let scaled = num
                        .checked_mul(scale)
                        .and_then(|value| value.checked_add(part))
                        .ok_or_else(invalid)?;
                    (scaled, scale)
                }
            }
        };
        if num == 0 || den == 0 {
            return Err(invalid());
        }
        let divisor = gcd(num, den);
        Ok(Rate {
            num: num / divisor,
            den: den / divisor,
        })
    }

    /// The name the report and the settings registry use.
    pub fn label(self) -> String {
        if self.den == 1 {
            self.num.to_string()
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }

    /// The seconds one frame occupies at this rate.
    pub fn seconds_per_frame(self) -> f64 {
        self.den as f64 / self.num as f64
    }
}

/// The greatest common divisor of two positive numbers.
fn gcd(mut left: u64, mut right: u64) -> u64 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

/// Parse a run of decimal digits as a whole number.
fn parse_whole(text: &str) -> Option<u64> {
    let text = text.trim();
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// Everything one PNG sequence export run needs.
pub struct ExportOptions {
    /// The movie the pictures come from.
    pub source: PathBuf,
    /// The directory the numbered PNG files are written to.
    pub output: PathBuf,
    /// The colour type the files carry, or `None` to follow the source.
    pub colour_type: Option<ColourChoice>,
    /// The bit depth the files carry, or `None` to follow the source.
    pub bit_depth: Option<BitDepthChoice>,
    /// The deflate compression level, 0 to 9.
    pub compression_level: u8,
    /// The row filter the encoder applies.
    pub row_filter: RowFilterChoice,
    /// The interlacing the files carry.
    pub interlace: InterlaceChoice,
    /// The number of worker threads the encoder may use; zero is automatic.
    pub workers: u64,
    /// The reader frame cache capacity; zero follows the active resource mode.
    pub read_cache_frames: u64,
    /// The file name pattern each frame is written under.
    pub name_pattern: String,
    /// The first frame to export, zero based; `None` is the first frame.
    pub first_frame: Option<u64>,
    /// The last frame to export, zero based and inclusive; `None` is the last.
    pub last_frame: Option<u64>,
    /// The rate the `{time}` placeholder places frames at; `None` follows
    /// the source.
    pub frame_rate: Option<Rate>,
    /// The active resource mode governing automatic cache and memory ceilings.
    pub resource_mode: disc_library::memory_budget::ResourceMode,
    /// Whether the run may hold the full working set in memory.
    pub yolo: bool,
}

/// What one PNG sequence export run wrote.
pub struct ExportReport {
    /// The directory the numbered files were written to.
    pub directory: PathBuf,
    /// The number of files written.
    pub frames: u64,
    /// The picture width of every file.
    pub width: u32,
    /// The picture height of every file.
    pub height: u32,
    /// The colour type the files carry.
    pub colour_type: &'static str,
    /// The bit depth the files carry.
    pub bit_depth: u8,
    /// The interlacing the files carry.
    pub interlace: &'static str,
    /// The row filter the encoder applied.
    pub row_filter: &'static str,
    /// The deflate compression level used.
    pub compression_level: u8,
    /// The effective reader frame cache capacity applied during export.
    pub read_cache_frames: usize,
    /// The rate the `{time}` placeholder placed frames at.
    pub frame_rate: String,
    /// The first frame exported, zero based.
    pub first_frame: u64,
    /// The last frame exported, zero based and inclusive.
    pub last_frame: u64,
    /// Whether the source carried an alpha channel.
    pub source_has_alpha: bool,
    /// The total bytes written.
    pub bytes: u64,
}

impl ExportReport {
    /// The report as the JSON the surfaces publish.
    pub fn to_json(&self) -> Value {
        json!({
            "directory": self.directory.to_string_lossy(),
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "colour_type": self.colour_type,
            "bit_depth": self.bit_depth,
            "interlace": self.interlace,
            "row_filter": self.row_filter,
            "compression_level": self.compression_level,
            "read_cache_frames": self.read_cache_frames,
            "frame_rate": self.frame_rate,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "source_has_alpha": self.source_has_alpha,
            "bytes": self.bytes,
        })
    }
}

/// Write every requested frame of the source as a numbered PNG file.
pub fn export(options: &ExportOptions) -> Result<ExportReport, String> {
    let reader = PrecisionVideoReader::open(&options.source, 2)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read the source: {e}"))?;
    let header = reader.header().clone();
    if header.frame_count == 0 {
        return Err(format!(
            "{OPERATION_NAME}: needs at least one picture in the source"
        ));
    }
    if header.width == 0 || header.height == 0 {
        return Err(format!(
            "{OPERATION_NAME}: needs a source with a picture size"
        ));
    }
    let effective_mode = if options.yolo {
        disc_library::memory_budget::ResourceMode::Yolo
    } else {
        options.resource_mode
    };
    let read_cache_frames = resolve_read_cache_frames(
        options.read_cache_frames,
        effective_mode,
        header.frame_count,
    );
    let mut reader = reader.with_cache_capacity(read_cache_frames);
    let applied_cache_frames = reader.cache_capacity();

    let colour_type = match options.colour_type {
        Some(choice) => choice,
        None if header.has_alpha => ColourChoice::Rgba,
        None => ColourChoice::Rgb,
    };
    let bit_depth = match options.bit_depth {
        Some(choice) => choice,
        None if header.bit_depth > 8 => BitDepthChoice::Depth16,
        None => BitDepthChoice::Depth8,
    };
    let rate = match options.frame_rate {
        Some(rate) => rate,
        // The container reports the rate as a timescale ratio, which is not
        // reduced; reduce it the way parsing reduces it.
        None if header.fps.0 != 0 && header.fps.1 != 0 => {
            let num = u64::from(header.fps.0);
            let den = u64::from(header.fps.1);
            let divisor = gcd(num, den);
            Rate {
                num: num / divisor,
                den: den / divisor,
            }
        }
        None => Rate { num: 1, den: 1 },
    };

    let first = options.first_frame.unwrap_or(0);
    let last = options
        .last_frame
        .unwrap_or(header.frame_count.saturating_sub(1) as u64);
    if first > last {
        return Err(format!(
            "{OPERATION_NAME}: the frame range starts at {first} and ends at {last}, \
             which is empty"
        ));
    }
    if last >= header.frame_count as u64 {
        return Err(format!(
            "{OPERATION_NAME}: last_frame {last} is past the last picture, \
             which is frame {}",
            header.frame_count - 1
        ));
    }

    validate_name_pattern(&options.name_pattern)?;

    std::fs::create_dir_all(&options.output)
        .map_err(|e| format!("{OPERATION_NAME}: cannot create the output directory: {e}"))?;

    let encoder_options = EncoderOptions {
        colour_type: colour_type.encoder(),
        bit_depth: bit_depth.encoder(),
        compression_level: options.compression_level,
        row_filter: options.row_filter.encoder(),
        interlace: options.interlace.encoder(),
        workers: usize::try_from(options.workers).unwrap_or(usize::MAX),
        yolo: options.yolo,
    };

    let width = header.width as u32;
    let height = header.height as u32;
    let mut frames = 0u64;
    let mut bytes = 0u64;
    let mut written_names: std::collections::HashSet<String> = std::collections::HashSet::new();
    for frame in first..=last {
        let decoded = reader.load_frame(frame as usize)?;
        let picture = frame_to_picture(&decoded);
        let samples = png_samples(&picture, colour_type.encoder(), bit_depth.encoder());
        let picture = EncodedPicture::new(width, height, bit_depth.encoder() == 16, &samples);
        let encoded = png_encoder::encode(&picture, &encoder_options)
            .map_err(|e| format!("{OPERATION_NAME}: frame {frame} did not encode: {e}"))?;
        let name = render_name(&options.name_pattern, frame - first, frame, rate)?;
        if written_names.contains(&name) {
            return Err(format!(
                "{OPERATION_NAME}: the name pattern {:?} writes frame {frame} to {name}, \
                 which an earlier frame already took",
                options.name_pattern
            ));
        }
        let path = options.output.join(&name);
        std::fs::write(&path, &encoded)
            .map_err(|e| format!("{OPERATION_NAME}: cannot write {}: {e}", path.display()))?;
        written_names.insert(name);
        frames += 1;
        bytes += encoded.len() as u64;
    }

    Ok(ExportReport {
        directory: options.output.clone(),
        frames,
        width,
        height,
        colour_type: colour_type.label(),
        bit_depth: bit_depth.encoder(),
        interlace: options.interlace.label(),
        row_filter: options.row_filter.label(),
        compression_level: options.compression_level,
        read_cache_frames: applied_cache_frames,
        frame_rate: rate.label(),
        first_frame: first,
        last_frame: last,
        source_has_alpha: header.has_alpha,
        bytes,
    })
}

/// The picture a decoded frame carries, as 16-bit colour with any alpha.
fn frame_to_picture(frame: &PrecisionFrame) -> Picture {
    match frame {
        PrecisionFrame::Rgb16(picture) => picture.clone(),
        PrecisionFrame::Yuv(picture) => picture.to_picture16(),
    }
}

/// Lay a picture out as PNG samples: row-major, one value per channel, most
/// significant byte first at sixteen bits. A picture without alpha carries an
/// opaque alpha plane when the caller asks for one.
fn png_samples(picture: &Picture, colour_type: ColourType, bit_depth: u8) -> Vec<u8> {
    let two_byte = bit_depth == 16;
    let channels = match colour_type {
        ColourType::Rgb => 3,
        ColourType::Rgba => 4,
    };
    let sample_bytes = if two_byte { 2 } else { 1 };
    let alpha = picture.alpha();
    let mut samples = Vec::with_capacity(picture.pixels().len() * channels * sample_bytes);
    for (position, colour) in picture.pixels().iter().enumerate() {
        for value in [colour.r, colour.g, colour.b] {
            push_sample(&mut samples, value, two_byte);
        }
        if channels == 4 {
            let value = alpha.map_or(u16::MAX, |plane| plane[position]);
            push_sample(&mut samples, value, two_byte);
        }
    }
    samples
}

/// Append one sample to the byte stream, most significant byte first.
fn push_sample(samples: &mut Vec<u8>, value: u16, two_byte: bool) {
    if two_byte {
        samples.extend_from_slice(&value.to_be_bytes());
    } else {
        samples.push((value >> 8) as u8);
    }
}

/// Check that a file name pattern names one file and carries at least one
/// frame placeholder.
fn validate_name_pattern(pattern: &str) -> Result<(), String> {
    let pattern = pattern.trim();
    if pattern.is_empty() {
        return Err(format!("{OPERATION_NAME}: the name pattern is empty"));
    }
    if pattern.contains('/') || pattern.contains('\\') || pattern.contains('\0') {
        return Err(format!(
            "{OPERATION_NAME}: the name pattern {pattern:?} must be a file name, \
             not a path"
        ));
    }
    if !pattern.contains("{index") && !pattern.contains("{frame") && !pattern.contains("{time") {
        return Err(format!(
            "{OPERATION_NAME}: the name pattern {pattern:?} names no frame; \
             it must carry at least one of {}",
            PLACEHOLDERS.join(", ")
        ));
    }
    Ok(())
}

/// Render one frame's file name from the pattern, substituting the index,
/// the source frame and the time the frame occupies at the given rate. A
/// pattern that names no `.png` suffix receives one.
fn render_name(pattern: &str, index: u64, frame: u64, rate: Rate) -> Result<String, String> {
    let mut name = String::new();
    let mut rest = pattern;
    let mut carried = false;
    while let Some(open) = rest.find('{') {
        name.push_str(&rest[..open]);
        rest = &rest[open + 1..];
        let close = rest.find('}').ok_or_else(|| {
            format!("{OPERATION_NAME}: the name pattern {pattern:?} has an unclosed '{{'")
        })?;
        let token = &rest[..close];
        rest = &rest[close + 1..];
        let (placeholder, width) = match token.split_once(':') {
            Some((placeholder, width)) => {
                let width = width.parse::<usize>().map_err(|_| {
                    format!(
                        "{OPERATION_NAME}: the placeholder {token:?} is padded to {width:?}, \
                         which is not a number"
                    )
                })?;
                (placeholder, Some(width))
            }
            None => (token, None),
        };
        let value = match placeholder {
            "index" => index.to_string(),
            "frame" => frame.to_string(),
            "time" => format_time(frame, rate),
            other => {
                return Err(format!(
                    "{OPERATION_NAME}: the name pattern {pattern:?} carries the \
                     unknown placeholder '{other}'"
                ))
            }
        };
        carried = true;
        match width {
            Some(width) if width > value.len() => {
                name.push_str(&"0".repeat(width - value.len()));
                name.push_str(&value);
            }
            _ => name.push_str(&value),
        }
    }
    name.push_str(rest);
    if rest.contains('}') {
        return Err(format!(
            "{OPERATION_NAME}: the name pattern {pattern:?} has an unmatched '}}'"
        ));
    }
    if !carried {
        return Err(format!(
            "{OPERATION_NAME}: the name pattern {pattern:?} names no frame; \
             it must carry at least one of {}",
            PLACEHOLDERS.join(", ")
        ));
    }
    if !name.to_ascii_lowercase().ends_with(".png") {
        name.push_str(".png");
    }
    Ok(name)
}

/// The `HH_MM_SS_mmm` time a frame occupies at the given rate, with
/// underscores so the file name stays safe on every file system.
fn format_time(frame: u64, rate: Rate) -> String {
    let total_ms = (frame as f64 * rate.seconds_per_frame() * 1000.0).round() as u64;
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms / 60_000) % 60;
    let seconds = (total_ms / 1_000) % 60;
    let millis = total_ms % 1_000;
    format!("{hours:02}_{minutes:02}_{seconds:02}_{millis:03}")
}

/// Read a text field, accepting a string or a number rendered as text.
fn field_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    }
}

/// Read a whole-number field, accepting a number or a numeric string.
fn field_u64(value: &Value) -> Option<u64> {
    match value {
        Value::Number(number) => number.as_u64(),
        Value::String(text) => text.trim().parse().ok(),
        _ => None,
    }
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<ExportOptions, String> {
    let source = request
        .get("source")
        .and_then(field_text)
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs a source picture"))?;
    let output = request
        .get("output")
        .and_then(field_text)
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output directory"))?;

    let colour_type = match request.get("colour_type") {
        Some(value) => {
            let name = field_text(value)
                .ok_or_else(|| format!("{OPERATION_NAME}: colour_type must be a name"))?;
            Some(ColourChoice::parse(&name).ok_or_else(|| {
                format!(
                    "{OPERATION_NAME}: unknown colour type {}; expected one of {}",
                    name.trim(),
                    COLOUR_TYPES.join(", ")
                )
            })?)
        }
        None => None,
    };
    let bit_depth = match request.get("bit_depth") {
        Some(value) => {
            let name = field_text(value)
                .ok_or_else(|| format!("{OPERATION_NAME}: bit_depth must be 8 or 16"))?;
            Some(BitDepthChoice::parse(&name).ok_or_else(|| {
                format!(
                    "{OPERATION_NAME}: unknown bit depth {}; expected one of {}",
                    name.trim(),
                    BIT_DEPTHS.join(", ")
                )
            })?)
        }
        None => None,
    };

    let compression_level = match request.get("compression_level") {
        Some(value) => {
            let level = field_u64(value).ok_or_else(|| {
                format!("{OPERATION_NAME}: compression_level must be a whole number")
            })?;
            if level > 9 {
                return Err(format!(
                    "{OPERATION_NAME}: compression_level {level} is past 9"
                ));
            }
            level as u8
        }
        None => 6,
    };

    let row_filter = match request.get("row_filter") {
        Some(value) => {
            let name = field_text(value)
                .ok_or_else(|| format!("{OPERATION_NAME}: row_filter must be a name"))?;
            RowFilterChoice::parse(&name).ok_or_else(|| {
                format!(
                    "{OPERATION_NAME}: unknown row filter {}; expected one of {}",
                    name.trim(),
                    ROW_FILTERS.join(", ")
                )
            })?
        }
        None => RowFilterChoice::Auto,
    };

    let interlace = match request.get("interlace") {
        Some(value) => {
            let name = field_text(value)
                .ok_or_else(|| format!("{OPERATION_NAME}: interlace must be a name"))?;
            InterlaceChoice::parse(&name).ok_or_else(|| {
                format!(
                    "{OPERATION_NAME}: unknown interlace {}; expected one of {}",
                    name.trim(),
                    INTERLACES.join(", ")
                )
            })?
        }
        None => InterlaceChoice::None,
    };

    let workers = match request.get("workers") {
        Some(value) => field_u64(value)
            .ok_or_else(|| format!("{OPERATION_NAME}: workers must be a whole number"))?,
        None => 0,
    };

    let read_cache_frames = match request.get("read_cache_frames") {
        Some(value) => field_u64(value)
            .ok_or_else(|| format!("{OPERATION_NAME}: read_cache_frames must be a whole number"))?,
        None => 0,
    };

    let name_pattern = match request.get("name_pattern") {
        Some(value) => {
            let pattern = field_text(value)
                .ok_or_else(|| format!("{OPERATION_NAME}: name_pattern must be text"))?;
            let pattern = pattern.trim().to_owned();
            validate_name_pattern(&pattern)?;
            pattern
        }
        None => DEFAULT_NAME_PATTERN.to_owned(),
    };

    let first_frame = match request.get("first_frame") {
        Some(value) => Some(
            field_u64(value)
                .ok_or_else(|| format!("{OPERATION_NAME}: first_frame must be a whole number"))?,
        ),
        None => None,
    };
    let last_frame = match request.get("last_frame") {
        Some(value) => Some(
            field_u64(value)
                .ok_or_else(|| format!("{OPERATION_NAME}: last_frame must be a whole number"))?,
        ),
        None => None,
    };

    let frame_rate = match request.get("frame_rate") {
        Some(value) => {
            let text = field_text(value)
                .ok_or_else(|| format!("{OPERATION_NAME}: frame_rate must be text"))?;
            Some(Rate::parse(&text)?)
        }
        None => None,
    };

    let resource_mode = disc_library::memory_budget::shared_config().mode;
    Ok(ExportOptions {
        source: PathBuf::from(source),
        output: PathBuf::from(output),
        colour_type,
        bit_depth,
        compression_level,
        row_filter,
        interlace,
        workers,
        read_cache_frames,
        name_pattern,
        first_frame,
        last_frame,
        frame_rate,
        resource_mode,
        yolo: resource_mode.is_yolo(),
    })
}

/// Check that a saved `png_sequence` default document names fields the
/// operation accepts and values the product can honour.
pub fn validate_defaults(values: &Map<String, Value>) -> Result<(), String> {
    for key in values.keys() {
        if !matches!(
            key.as_str(),
            "colour_type"
                | "bit_depth"
                | "compression_level"
                | "row_filter"
                | "interlace"
                | "workers"
                | "read_cache_frames"
                | "name_pattern"
                | "first_frame"
                | "last_frame"
                | "frame_rate"
        ) {
            return Err(format!("Unknown {OPERATION_NAME} setting field {key:?}"));
        }
    }
    if let Some(value) = values.get("colour_type") {
        let name = field_text(value)
            .ok_or_else(|| format!("{OPERATION_NAME}: colour_type must be a name"))?;
        ColourChoice::parse(&name)
            .ok_or_else(|| format!("{OPERATION_NAME}: unknown colour type {}", name.trim()))?;
    }
    if let Some(value) = values.get("bit_depth") {
        let name = field_text(value)
            .ok_or_else(|| format!("{OPERATION_NAME}: bit_depth must be 8 or 16"))?;
        BitDepthChoice::parse(&name)
            .ok_or_else(|| format!("{OPERATION_NAME}: unknown bit depth {}", name.trim()))?;
    }
    if let Some(value) = values.get("compression_level") {
        let level = field_u64(value)
            .ok_or_else(|| format!("{OPERATION_NAME}: compression_level must be a whole number"))?;
        if level > 9 {
            return Err(format!(
                "{OPERATION_NAME}: compression_level {level} is past 9"
            ));
        }
    }
    if let Some(value) = values.get("row_filter") {
        let name = field_text(value)
            .ok_or_else(|| format!("{OPERATION_NAME}: row_filter must be a name"))?;
        RowFilterChoice::parse(&name)
            .ok_or_else(|| format!("{OPERATION_NAME}: unknown row filter {}", name.trim()))?;
    }
    if let Some(value) = values.get("interlace") {
        let name = field_text(value)
            .ok_or_else(|| format!("{OPERATION_NAME}: interlace must be a name"))?;
        InterlaceChoice::parse(&name)
            .ok_or_else(|| format!("{OPERATION_NAME}: unknown interlace {}", name.trim()))?;
    }
    for field in ["workers", "read_cache_frames", "first_frame", "last_frame"] {
        if let Some(value) = values.get(field) {
            field_u64(value)
                .ok_or_else(|| format!("{OPERATION_NAME}: {field} must be a whole number"))?;
        }
    }
    if let Some(value) = values.get("name_pattern") {
        let pattern = field_text(value)
            .ok_or_else(|| format!("{OPERATION_NAME}: name_pattern must be text"))?;
        validate_name_pattern(pattern.trim())?;
    }
    if let Some(value) = values.get("frame_rate") {
        let text = field_text(value)
            .ok_or_else(|| format!("{OPERATION_NAME}: frame_rate must be text"))?;
        Rate::parse(&text)?;
    }
    Ok(())
}

/// Run the operation for a request.
pub fn operation(request: &Value) -> Result<Value, String> {
    let options = options_from_request(request)?;
    let report = export(&options)?;
    Ok(report.to_json())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time_remap::Colour;

    #[test]
    fn a_rate_parses_whole_decimal_and_fraction_forms() {
        assert_eq!(Rate::parse("24").unwrap(), Rate { num: 24, den: 1 });
        assert_eq!(
            Rate::parse("24000/1001").unwrap(),
            Rate {
                num: 24000,
                den: 1001
            }
        );
        assert_eq!(
            Rate::parse("23.976").unwrap(),
            Rate {
                num: 2997,
                den: 125
            }
        );
        assert_eq!(Rate::parse(" 30 ").unwrap(), Rate { num: 30, den: 1 });
        assert!(Rate::parse("abc").is_err());
        assert!(Rate::parse("0").is_err());
        assert!(Rate::parse("-24").is_err());
        assert!(Rate::parse("24/0").is_err());
        assert!(Rate::parse("").is_err());
        assert_eq!(
            Rate {
                num: 24000,
                den: 1001
            }
            .label(),
            "24000/1001"
        );
        assert_eq!(Rate { num: 24, den: 1 }.label(), "24");
    }

    #[test]
    fn a_name_pattern_renders_index_frame_and_time() {
        let rate = Rate { num: 24, den: 1 };
        assert_eq!(
            render_name("frame_{index:05}.png", 3, 42, rate).unwrap(),
            "frame_00003.png"
        );
        assert_eq!(render_name("f_{frame}.png", 0, 7, rate).unwrap(), "f_7.png");
        assert_eq!(
            render_name("t_{time}.png", 0, 48, rate).unwrap(),
            "t_00_00_02_000.png"
        );
        assert_eq!(render_name("seq_{index}", 1, 1, rate).unwrap(), "seq_1.png");
        assert!(render_name("{nope}.png", 0, 0, rate).is_err());
        assert!(render_name("frame_{index}.png", 0, 0, rate)
            .unwrap()
            .ends_with(".png"));
    }

    #[test]
    fn a_name_pattern_must_name_a_frame_and_stay_a_file_name() {
        assert!(validate_name_pattern("frame_{index}.png").is_ok());
        assert!(validate_name_pattern("").is_err());
        assert!(validate_name_pattern("frames/frame_{index}.png").is_err());
        assert!(validate_name_pattern("frame.png").is_err());
    }

    #[test]
    fn samples_carry_one_value_per_channel_most_significant_byte_first() {
        let picture = Picture::with_alpha(
            2,
            1,
            vec![Colour::new(65_535, 0, 0), Colour::new(0, 65_535, 0)],
            Some(vec![32_768, 65_535]),
        )
        .unwrap();
        let rgba = png_samples(&picture, ColourType::Rgba, 16);
        assert_eq!(
            rgba,
            vec![
                0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00,
                0xFF, 0xFF,
            ]
        );
        let rgb = png_samples(&picture, ColourType::Rgb, 8);
        assert_eq!(rgb, vec![0xFF, 0x00, 0x00, 0x00, 0xFF, 0x00]);
    }

    #[test]
    fn a_request_refuses_a_value_the_product_cannot_honour() {
        let base = json!({"source": "/tmp/a.mov", "output": "/tmp/out"});
        let mut request = base.clone();
        request["colour_type"] = json!("cmyk");
        assert!(options_from_request(&request).is_err());
        let mut request = base.clone();
        request["bit_depth"] = json!("24");
        assert!(options_from_request(&request).is_err());
        let mut request = base.clone();
        request["compression_level"] = json!(10);
        assert!(options_from_request(&request).is_err());
        let mut request = base.clone();
        request["first_frame"] = json!("abc");
        assert!(options_from_request(&request).is_err());
        let options = options_from_request(&base).unwrap();
        assert_eq!(options.colour_type, None);
        assert_eq!(options.compression_level, 6);
        assert_eq!(options.name_pattern, DEFAULT_NAME_PATTERN);
    }

    #[test]
    fn a_saved_default_document_names_only_operation_fields() {
        let mut values = Map::new();
        values.insert("compression_level".into(), json!(9));
        assert!(validate_defaults(&values).is_ok());
        values.insert("output".into(), json!("/tmp/out"));
        assert!(validate_defaults(&values).is_err());
        values.remove("output");
        values.insert("frame_rate".into(), json!("24000/1001"));
        assert!(validate_defaults(&values).is_ok());
        values.insert("frame_rate".into(), json!("slow"));
        assert!(validate_defaults(&values).is_err());
        values.insert("frame_rate".into(), json!("18446744073709551615.1"));
        assert!(validate_defaults(&values).is_err());
        values.remove("frame_rate");
        values.insert("read_cache_frames".into(), json!(8));
        assert!(validate_defaults(&values).is_ok());
        values.insert("read_cache_frames".into(), json!(-1));
        assert!(validate_defaults(&values).is_err());
        values.insert("read_cache_frames".into(), json!("many"));
        assert!(validate_defaults(&values).is_err());
    }

    #[test]
    fn extreme_frame_rates_return_a_scoped_error_instead_of_panicking() {
        for bad in [
            "18446744073709551615.1",
            "18446744073709551615.0",
            "1844674407370955161.9",
            "99999999999999999999.5",
            "24. 5",
        ] {
            let err = Rate::parse(bad).expect_err(&format!("must reject {bad:?}"));
            assert!(
                err.contains("frame_rate"),
                "unexpected error for {bad:?}: {err}"
            );
        }
        // Largest one-decimal rate that fits in u64 still parses cleanly.
        let max_one_decimal = Rate::parse("1844674407370955161.5").unwrap();
        assert_eq!(
            max_one_decimal,
            Rate {
                num: 3_689_348_814_741_910_323,
                den: 2,
            }
        );

        let request: Value = serde_json::from_str(
            r#"{"source":"/tmp/a.mov","output":"/tmp/out","frame_rate":18446744073709551615.1}"#,
        )
        .unwrap();
        let err = options_from_request(&request)
            .err()
            .expect("overflowing JSON rate must fail");
        assert!(err.contains("frame_rate"), "unexpected error: {err}");
    }

    #[test]
    fn read_cache_frames_honors_explicit_values_and_resource_modes() {
        use disc_library::memory_budget::ResourceMode;

        assert_eq!(
            resolve_read_cache_frames(0, ResourceMode::Standard, 12),
            DEFAULT_STANDARD_READ_CACHE_FRAMES
        );
        assert_eq!(
            resolve_read_cache_frames(0, ResourceMode::Performance, 12),
            DEFAULT_PERFORMANCE_READ_CACHE_FRAMES
        );
        assert_eq!(
            resolve_read_cache_frames(0, ResourceMode::Yolo, 12),
            DEFAULT_YOLO_MIN_READ_CACHE_FRAMES
        );
        assert_eq!(resolve_read_cache_frames(0, ResourceMode::Yolo, 96), 96);
        assert_eq!(resolve_read_cache_frames(1, ResourceMode::Standard, 12), 2);
        assert_eq!(resolve_read_cache_frames(9, ResourceMode::Standard, 12), 9);
        assert_eq!(
            resolve_read_cache_frames(64, ResourceMode::Performance, 12),
            64
        );

        let req = json!({
            "source": "/tmp/a.mov",
            "output": "/tmp/out",
            "read_cache_frames": 12
        });
        assert_eq!(options_from_request(&req).unwrap().read_cache_frames, 12);
        let bad = json!({
            "source": "/tmp/a.mov",
            "output": "/tmp/out",
            "read_cache_frames": -4
        });
        assert!(options_from_request(&bad).is_err());
    }

    #[test]
    fn a_read_cache_count_past_the_32_bit_range_is_carried_whole() {
        let past_the_signed_range = json!({
            "source": "/tmp/a.mov",
            "output": "/tmp/out",
            "read_cache_frames": 4_294_967_296u64
        });
        assert_eq!(
            options_from_request(&past_the_signed_range)
                .unwrap()
                .read_cache_frames,
            4_294_967_296
        );

        let widest = json!({
            "source": "/tmp/a.mov",
            "output": "/tmp/out",
            "read_cache_frames": u64::MAX
        });
        assert_eq!(
            options_from_request(&widest).unwrap().read_cache_frames,
            u64::MAX
        );
    }
}
