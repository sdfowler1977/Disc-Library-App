//! SGI RGB image-sequence export.
//!
//! Writes one Silicon Graphics RGB image file per frame of a timeline, a
//! movie, a still or a folder of images. The SGI image file format is
//! implemented from the published format: a 512-byte big-endian header
//! (magic number 474, storage method, bits per channel, x/y/z dimensions,
//! display window, data range, image name, colormap, the uncompressed and
//! compressed data sizes and the offset of the image data) followed by
//! plane-major scanlines. The samples are stored verbatim or run-length
//! encoded, at eight or sixteen bits per channel, with one to four
//! channels. The headerless `.rgb` form carries the same data without the
//! header block. A probe action reads a written file back, decodes it and
//! reports the header facts and the samples.
//!
//! The storage method, the channel count, the bit depth, the orientation,
//! the frame range, the start number and the naming of the files are chosen
//! at run time on every surface, and every choice is checked before a file
//! is written. Pure Rust, no external code.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::footage::{PrecisionFrame, PrecisionVideoReader};
use crate::time_remap::{Colour, Picture};
use crate::timeline_edl::{Rational, Timeline, TrackKind};

type R<T> = Result<T, String>;

/// The operation this module handles.
pub const OPERATION: &str = "sgi_rgb_sequence";

/// The actions the operation accepts.
pub const ACTIONS: &[&str] = &["export", "export_timeline", "probe"];

/// The fields the configuration of the sequence is read from.
pub const CONFIG_FIELDS: &[&str] = &[
    "bit_depth",
    "channels",
    "compression",
    "orientation",
    "name_pattern",
    "frame_digits",
    "start_number",
    "frame_start",
    "frame_end",
    "frame_step",
    "fps",
    "denominator",
    "image_name",
    "overwrite",
    "workers",
    "yolo",
];

/// The fields the source export reads.
pub const SOURCE_FIELDS: &[&str] = &["source", "output_dir"];

/// The fields the timeline export reads.
pub const TIMELINE_FIELDS: &[&str] = &[
    "timeline",
    "timeline_text",
    "sources",
    "source",
    "output_dir",
];

/// The fields the probe reads.
pub const PROBE_FIELDS: &[&str] = &[
    "source",
    "width",
    "height",
    "channels",
    "bit_depth",
    "compression",
    "orientation",
    "sample_limit",
];

/// The magic number every SGI file with a header starts with.
const SGI_MAGIC: u16 = 474;
/// The size of the SGI header block.
const HEADER_LEN: usize = 512;
/// The length of the image name field of the header.
const NAME_TABLE_LEN: usize = 80;
/// The storage method of verbatim samples.
const STORAGE_VERBATIM: u16 = 0;
/// The storage method of run-length encoded samples.
const STORAGE_RLE: u16 = 1;
/// The longest run a run-length encoded row holds.
const MAX_RLE_RUN: usize = 128;
/// The number of frames the movie reader keeps in its cache.
const CACHE_FRAMES: usize = 4;

/// The bit depths a sample can carry.
pub const BIT_DEPTHS: [&str; 2] = ["8", "16"];
/// The channel counts an image can carry.
pub const CHANNEL_COUNTS: [&str; 4] = ["1", "2", "3", "4"];
/// The storage methods an export can use.
pub const COMPRESSIONS: [&str; 2] = ["verbatim", "rle"];

/// The orientations an export can store, with their codes.
///
/// The low bit mirrors the columns (right to left), the second bit stores
/// the rows bottom to top and the third bit stores the channel planes in
/// the reverse order. The SGI header carries no orientation, so a probe
/// decodes a file with the orientation it is given and defaults to the
/// bottom-to-top order the format stores pictures in.
pub const ORIENTATIONS: [(&str, u8); 8] = [
    ("left_to_right_top_to_bottom", 0),
    ("right_to_left_top_to_bottom", 1),
    ("left_to_right_bottom_to_top", 2),
    ("right_to_left_bottom_to_top", 3),
    (
        "left_to_right_top_to_bottom_column_plane_interleave",
        4,
    ),
    (
        "right_to_left_top_to_bottom_column_plane_interleave",
        5,
    ),
    (
        "left_to_right_bottom_to_top_column_plane_interleave",
        6,
    ),
    (
        "right_to_left_bottom_to_top_column_plane_interleave",
        7,
    ),
];

const DEFAULT_BIT_DEPTH: u8 = 8;
const DEFAULT_CHANNELS: u8 = 3;
const DEFAULT_ORIENTATION: u8 = 2;
const DEFAULT_NAME_PATTERN: &str = "{name}_{frame}.sgi";
const DEFAULT_FRAME_DIGITS: u32 = 4;
const DEFAULT_START_NUMBER: u64 = 1;
const SEQUENCE_NAME: &str = "sequence";

/// The fields an action accepts.
pub fn allowed_fields_for_action(action: &str) -> Result<Vec<&'static str>, String> {
    let mut fields = match action {
        "export" => {
            let mut all = vec!["action"];
            all.extend_from_slice(SOURCE_FIELDS);
            all.extend_from_slice(CONFIG_FIELDS);
            all
        }
        "export_timeline" => {
            let mut all = vec!["action"];
            all.extend_from_slice(TIMELINE_FIELDS);
            all.extend_from_slice(CONFIG_FIELDS);
            all
        }
        "probe" => {
            let mut all = vec!["action"];
            all.extend_from_slice(PROBE_FIELDS);
            all
        }
        other => {
            return Err(format!(
                "unknown action {other}; the actions are {}",
                ACTIONS.join(", ")
            ))
        }
    };
    fields.sort_unstable();
    fields.dedup();
    Ok(fields)
}

/// The settings that shape the written sequence.
#[derive(Clone, Debug)]
pub struct SequenceConfig {
    /// The bits each sample carries.
    pub bit_depth: u8,
    /// The number of channels the image carries.
    pub channels: u8,
    /// Whether the samples are run-length encoded.
    pub rle: bool,
    /// The orientation the samples are stored in.
    pub orientation: u8,
    /// The pattern every file name follows.
    pub name_pattern: String,
    /// The number of digits the file number is padded to.
    pub frame_digits: u32,
    /// The number the first written file carries.
    pub start_number: u64,
    /// The first frame of the sequence, counted from zero.
    pub frame_start: u64,
    /// The last frame of the sequence, counted inclusively; zero selects
    /// every frame.
    pub frame_end: u64,
    /// The number of frames skipped between written frames.
    pub frame_step: u64,
    /// The numerator of the frame rate of the sequence, zero for the rate
    /// of the source.
    pub fps: u32,
    /// The denominator of the frame rate of the sequence.
    pub denominator: u32,
    /// The image name the header records, when the caller picks it.
    pub image_name: Option<String>,
    /// Whether a file that is already there may be written again.
    pub overwrite: bool,
    /// The number of threads that write the frames, zero for every core.
    pub workers: usize,
    /// Whether the run is uncapped.
    pub yolo: bool,
    /// The number of samples a probe reports, zero for every sample.
    pub sample_limit: u64,
}

impl Default for SequenceConfig {
    fn default() -> Self {
        SequenceConfig {
            bit_depth: DEFAULT_BIT_DEPTH,
            channels: DEFAULT_CHANNELS,
            rle: false,
            orientation: DEFAULT_ORIENTATION,
            name_pattern: DEFAULT_NAME_PATTERN.to_owned(),
            frame_digits: DEFAULT_FRAME_DIGITS,
            start_number: DEFAULT_START_NUMBER,
            frame_start: 0,
            frame_end: 0,
            frame_step: 1,
            fps: 0,
            denominator: 1,
            image_name: None,
            overwrite: false,
            workers: 0,
            yolo: false,
            sample_limit: 0,
        }
    }
}

impl SequenceConfig {
    /// The size of one sample in bytes.
    pub fn sample_size(&self) -> usize {
        if self.bit_depth == 16 {
            2
        } else {
            1
        }
    }

    /// The name of the storage method.
    pub fn storage_name(&self) -> &'static str {
        if self.rle {
            "rle"
        } else {
            "verbatim"
        }
    }

    /// The name of the orientation.
    pub fn orientation_name(&self) -> &'static str {
        orientation_name(self.orientation)
    }
}

/// The orientation name a code carries.
pub fn orientation_name(code: u8) -> &'static str {
    ORIENTATIONS
        .iter()
        .find(|(_, value)| *value == code)
        .map(|(name, _)| *name)
        .unwrap_or("left_to_right_bottom_to_top")
}

/// The orientation code a name or a number carries.
fn orientation_code(value: &Value) -> R<u8> {
    if let Some(number) = value.as_u64() {
        if number <= 7 {
            return Ok(number as u8);
        }
        return Err(format!(
            "orientation {number} is not an orientation code; use 0 to 7"
        ));
    }
    let name = value
        .as_str()
        .ok_or("orientation must name or number the order the samples are stored in")?;
    let lowered = name.trim().to_ascii_lowercase().replace('-', "_");
    ORIENTATIONS
        .iter()
        .find(|(candidate, _)| *candidate == lowered)
        .map(|(_, code)| *code)
        .ok_or_else(|| {
            format!(
                "orientation {name} is not an orientation; use {}",
                ORIENTATIONS
                    .iter()
                    .map(|(candidate, _)| *candidate)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
}

fn field_text(fields: &Map<String, Value>, key: &str, default: &str) -> R<String> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(other) => Err(format!("the {key} must be text, not {}", type_name(other))),
    }
}

fn field_uint(fields: &Map<String, Value>, key: &str, default: u64) -> R<u64> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(number)) => number
            .as_u64()
            .ok_or_else(|| format!("the {key} must be a whole number of steps")),
        Some(Value::String(text)) => text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("the {key} must be a whole number, got {text:?}")),
        Some(other) => Err(format!("the {key} must be a number, not {}", type_name(other))),
    }
}

fn field_bool(fields: &Map<String, Value>, key: &str, default: bool) -> R<bool> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(Value::Number(number)) => match number.as_u64() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => Err(format!("the {key} must be true or false")),
        },
        Some(Value::String(text)) => match text.trim() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            other => Err(format!("the {key} must be true or false, got {other:?}")),
        },
        Some(other) => Err(format!("the {key} must be true or false, not {}", type_name(other))),
    }
}

fn choice_choice(fields: &Map<String, Value>, key: &str, choices: &[&str], default: &str) -> R<String> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| format!("the {key} must name one of {}", choices.join(", ")))?;
            if choices.contains(&text) {
                Ok(text.to_owned())
            } else {
                Err(format!(
                    "the {key} {text:?} is not one of {}",
                    choices.join(", ")
                ))
            }
        }
    }
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "text",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Reads the configuration of the sequence from the fields of a request.
pub fn config_from_request(fields: &Map<String, Value>) -> R<SequenceConfig> {
    let mut config = SequenceConfig::default();
    let depth = choice_choice(fields, "bit_depth", &BIT_DEPTHS, "8")?;
    config.bit_depth = depth
        .parse()
        .map_err(|_| format!("the bit depth {depth} is not a bit depth"))?;
    let channels = choice_choice(fields, "channels", &CHANNEL_COUNTS, "3")?;
    config.channels = channels
        .parse()
        .map_err(|_| format!("the channel count {channels} is not a channel count"))?;
    let compression = choice_choice(fields, "compression", &COMPRESSIONS, "verbatim")?;
    config.rle = compression == "rle";
    if let Some(value) = fields.get("orientation") {
        config.orientation = orientation_code(value)?;
    }
    config.name_pattern = field_text(fields, "name_pattern", DEFAULT_NAME_PATTERN)?;
    if config.name_pattern.trim().is_empty() {
        return Err("the name pattern must name the files of the sequence".to_owned());
    }
    config.frame_digits = field_uint(fields, "frame_digits", DEFAULT_FRAME_DIGITS as u64)? as u32;
    if !(1..=12).contains(&config.frame_digits) {
        return Err(format!(
            "the frame digits {} are not between 1 and 12",
            config.frame_digits
        ));
    }
    config.start_number = field_uint(fields, "start_number", DEFAULT_START_NUMBER)?;
    config.frame_start = field_uint(fields, "frame_start", 0)?;
    config.frame_end = field_uint(fields, "frame_end", 0)?;
    config.frame_step = field_uint(fields, "frame_step", 1)?;
    if config.frame_step == 0 {
        return Err("the frame step must skip at least no frame and write every frame".to_owned());
    }
    config.fps = field_uint(fields, "fps", 0)? as u32;
    config.denominator = field_uint(fields, "denominator", 1)? as u32;
    if config.denominator == 0 {
        return Err("the frame rate denominator must not be zero".to_owned());
    }
    let image_name = field_text(fields, "image_name", "")?;
    config.image_name = if image_name.trim().is_empty() {
        None
    } else {
        Some(image_name)
    };
    config.overwrite = field_bool(fields, "overwrite", false)?;
    config.workers = field_uint(fields, "workers", 0)? as usize;
    config.yolo = field_bool(fields, "yolo", false)?;
    config.sample_limit = field_uint(fields, "sample_limit", 0)?;
    Ok(config)
}

// ===========================================================================
// The SGI image file format
// ===========================================================================

/// The luma of a colour, Rec. 601 weights on sixteen-bit samples.
fn luma(colour: &Colour) -> u16 {
    ((77 * u32::from(colour.r) + 150 * u32::from(colour.g) + 29 * u32::from(colour.b)) >> 8)
        as u16
}

/// The value a sample carries at the precision of the file.
fn quantize(value: u16, bit_depth: u8) -> u16 {
    match bit_depth {
        8 => (((u32::from(value) + 128) / 257) as u16) * 257,
        _ => value,
    }
}

/// The samples of a picture, one to four channels per pixel, at the
/// precision of the file.
fn channel_values(picture: &Picture, channels: u8, bit_depth: u8) -> Vec<u16> {
    let pixels = picture.pixels();
    let alpha = picture.alpha();
    let mut values = Vec::with_capacity(pixels.len() * channels as usize);
    for (index, colour) in pixels.iter().enumerate() {
        let coverage = alpha
            .and_then(|plane| plane.get(index))
            .copied()
            .unwrap_or(65_535);
        match channels {
            1 => values.push(quantize(luma(colour), bit_depth)),
            2 => {
                values.push(quantize(luma(colour), bit_depth));
                values.push(quantize(coverage, bit_depth));
            }
            3 => {
                values.push(quantize(colour.r, bit_depth));
                values.push(quantize(colour.g, bit_depth));
                values.push(quantize(colour.b, bit_depth));
            }
            _ => {
                values.push(quantize(colour.r, bit_depth));
                values.push(quantize(colour.g, bit_depth));
                values.push(quantize(colour.b, bit_depth));
                values.push(quantize(coverage, bit_depth));
            }
        }
    }
    values
}

fn put_u16(buffer: &mut [u8], offset: usize, value: u16) {
    buffer[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
}

fn put_u32(buffer: &mut [u8], offset: usize, value: u32) {
    buffer[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

fn put_f32(buffer: &mut [u8], offset: usize, value: f32) {
    buffer[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

fn read_u16(bytes: &[u8], offset: usize) -> R<u16> {
    let end = offset
        .checked_add(2)
        .ok_or("the header field offset overflows")?;
    if end > bytes.len() {
        return Err("the header ends inside a field".to_owned());
    }
    Ok(u16::from_be_bytes([bytes[offset], bytes[offset + 1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> R<u32> {
    let end = offset
        .checked_add(4)
        .ok_or("the header field offset overflows")?;
    if end > bytes.len() {
        return Err("the header ends inside a field".to_owned());
    }
    Ok(u32::from_be_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]))
}

/// The image name the header carries, truncated to the name table.
fn sanitize_name(name: &str) -> String {
    let mut kept = String::new();
    for character in name.chars() {
        if character.is_control() {
            continue;
        }
        let mut candidate = kept.clone();
        candidate.push(character);
        if candidate.len() > NAME_TABLE_LEN - 1 {
            break;
        }
        kept = candidate;
    }
    kept
}

/// The 512-byte header of an SGI file.
fn write_header(
    width: u32,
    height: u32,
    channels: u8,
    bit_depth: u8,
    rle: bool,
    imasize: u32,
    datasize: u32,
    image_name: &str,
) -> Vec<u8> {
    let mut header = vec![0u8; HEADER_LEN];
    put_u16(&mut header, 0, SGI_MAGIC);
    put_u16(
        &mut header,
        2,
        if rle { STORAGE_RLE } else { STORAGE_VERBATIM },
    );
    put_u16(&mut header, 4, u16::from(bit_depth));
    put_u16(&mut header, 6, width as u16);
    put_u16(&mut header, 8, height as u16);
    put_u16(&mut header, 10, u16::from(channels));
    put_u16(&mut header, 12, 0);
    put_u16(&mut header, 14, 0);
    put_u16(&mut header, 16, u16::from(channels - 1));
    put_f32(&mut header, 18, 0.0);
    put_f32(
        &mut header,
        22,
        if bit_depth == 16 { 65_535.0 } else { 255.0 },
    );
    let name = sanitize_name(image_name);
    header[30..30 + name.len()].copy_from_slice(name.as_bytes());
    put_u32(&mut header, 116, imasize);
    put_u32(&mut header, 120, datasize);
    put_u32(&mut header, 124, HEADER_LEN as u32);
    header
}

/// One run-length encoded row of the image data.
fn rle_encode_row(row: &[u8], sample_size: usize, out: &mut Vec<u8>) {
    let sample_count = row.len() / sample_size;
    let mut index = 0;
    while index < sample_count {
        let mut run = 1;
        while run < MAX_RLE_RUN
            && index + run < sample_count
            && row[(index + run) * sample_size..(index + run + 1) * sample_size]
                == row[index * sample_size..(index + 1) * sample_size]
        {
            run += 1;
        }
        out.push((run - 1) as u8);
        out.extend_from_slice(&row[index * sample_size..(index + 1) * sample_size]);
        index += run;
    }
}

/// One run-length encoded row, decoded.
fn rle_decode_row(data: &[u8], position: &mut usize, sample_size: usize, count: usize) -> R<Vec<u8>> {
    let mut row = Vec::with_capacity(count * sample_size);
    while row.len() < count * sample_size {
        if *position + 1 + sample_size > data.len() {
            return Err("the run-length encoded data ends inside a run".to_owned());
        }
        let run = usize::from(data[*position]) + 1;
        let sample = &data[*position + 1..*position + 1 + sample_size];
        for _ in 0..run {
            row.extend_from_slice(sample);
        }
        *position += 1 + sample_size;
    }
    if row.len() != count * sample_size {
        return Err("the run-length encoded data overruns its row".to_owned());
    }
    Ok(row)
}

/// The plane, row and column a stored position holds.
fn plane_at(position: u8, channels: u8, orientation: u8) -> u8 {
    if orientation & 4 != 0 {
        channels - 1 - position
    } else {
        position
    }
}

fn row_at(position: u32, height: u32, orientation: u8) -> u32 {
    if orientation & 2 != 0 {
        height - 1 - position
    } else {
        position
    }
}

fn column_at(position: u32, width: u32, orientation: u8) -> u32 {
    if orientation & 1 != 0 {
        width - 1 - position
    } else {
        position
    }
}

/// Encodes one picture into a complete SGI file, header or not.
fn encode_frame(
    picture: &Picture,
    config: &SequenceConfig,
    image_name: &str,
    headerless: bool,
) -> R<Vec<u8>> {
    let width = picture.width();
    let height = picture.height();
    if width == 0 || height == 0 || width > u16::MAX as u32 || height > u16::MAX as u32 {
        return Err("the SGI format carries pictures up to 65535 by 65535 pixels".to_owned());
    }
    let channels = config.channels;
    let sample_size = config.sample_size();
    let values = channel_values(picture, channels, config.bit_depth);
    let mut data = Vec::new();
    for plane in 0..channels {
        let source_plane = plane_at(plane, channels, config.orientation);
        for row_position in 0..height {
            let source_row = row_at(row_position, height, config.orientation);
            let mut row = Vec::with_capacity(width as usize * sample_size);
            for column in 0..width {
                let source_column = column_at(column, width, config.orientation);
                let value = values[(source_row as usize * width as usize + source_column as usize)
                    * usize::from(channels)
                    + usize::from(source_plane)];
                if sample_size == 2 {
                    row.extend_from_slice(&value.to_be_bytes());
                } else {
                    row.push(value as u8);
                }
            }
            if config.rle {
                rle_encode_row(&row, sample_size, &mut data);
            } else {
                data.extend_from_slice(&row);
            }
        }
    }
    let imasize = (width as u64)
        .checked_mul(height as u64)
        .and_then(|area| area.checked_mul(u64::from(channels)))
        .and_then(|samples| samples.checked_mul(sample_size as u64))
        .and_then(|bytes| u32::try_from(bytes).ok())
        .ok_or("the image data is larger than the header can record")?;
    let datasize = if config.rle {
        u32::try_from(data.len()).map_err(|_| "the encoded data is larger than the header can record")?
    } else {
        0
    };
    let mut file = Vec::with_capacity(if headerless { 0 } else { HEADER_LEN } + data.len());
    if !headerless {
        file.extend_from_slice(&write_header(
            width,
            height,
            channels,
            config.bit_depth,
            config.rle,
            imasize,
            datasize,
            image_name,
        ));
    }
    file.extend_from_slice(&data);
    Ok(file)
}

/// The facts a decoded SGI file carries.
pub struct Decoded {
    /// Whether the file carries the header block.
    pub headered: bool,
    /// The width of the image in pixels.
    pub width: u32,
    /// The height of the image in pixels.
    pub height: u32,
    /// The number of channels the image carries.
    pub channels: u8,
    /// The bits each sample carries.
    pub bit_depth: u8,
    /// The storage method code.
    pub storage: u16,
    /// The left edge of the display window.
    pub xmin: u16,
    /// The bottom edge of the display window.
    pub ymin: u16,
    /// The far edge of the display window.
    pub zmax: u16,
    /// The smallest value the data range holds.
    pub minimum: f32,
    /// The largest value the data range holds.
    pub maximum: f32,
    /// The image name the header records.
    pub image_name: String,
    /// The colormap byte of the header.
    pub colormap: u8,
    /// The uncompressed size of the image data.
    pub imasize: u32,
    /// The compressed size of the image data.
    pub datasize: u32,
    /// The offset of the image data.
    pub offset: u32,
    /// The orientation the samples were decoded with.
    pub orientation: u8,
    /// The samples in the original pixel order, at sixteen bits.
    pub samples: Vec<u16>,
}

/// The hints a headerless file is decoded with.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeHints {
    /// The width the headerless file carries.
    pub width: Option<u32>,
    /// The height the headerless file carries.
    pub height: Option<u32>,
    /// The channel count the headerless file carries.
    pub channels: Option<u8>,
    /// The bit depth the headerless file carries.
    pub bit_depth: Option<u8>,
    /// The orientation the headerless file is stored in.
    pub orientation: Option<u8>,
    /// The storage method the headerless file uses.
    pub rle: Option<bool>,
}

/// The hints of a probe, read from the fields of a request.
pub fn probe_hints(fields: &Map<String, Value>) -> R<ProbeHints> {
    let mut hints = ProbeHints::default();
    if fields.contains_key("width") && !fields["width"].is_null() {
        hints.width = Some(
            field_uint(fields, "width", 0)?
                .try_into()
                .map_err(|_| "the width does not fit a picture")?,
        );
    }
    if fields.contains_key("height") && !fields["height"].is_null() {
        hints.height = Some(
            field_uint(fields, "height", 0)?
                .try_into()
                .map_err(|_| "the height does not fit a picture")?,
        );
    }
    if fields.contains_key("channels") && !fields["channels"].is_null() {
        let channels = choice_choice(fields, "channels", &CHANNEL_COUNTS, "3")?;
        hints.channels = Some(
            channels
                .parse()
                .map_err(|_| "the channel count does not fit a picture")?,
        );
    }
    if fields.contains_key("bit_depth") && !fields["bit_depth"].is_null() {
        let depth = choice_choice(fields, "bit_depth", &BIT_DEPTHS, "8")?;
        hints.bit_depth = Some(
            depth
                .parse()
                .map_err(|_| "the bit depth does not fit a picture")?,
        );
    }
    if let Some(value) = fields.get("orientation") {
        hints.orientation = Some(orientation_code(value)?);
    }
    if fields.contains_key("compression") && !fields["compression"].is_null() {
        let compression = choice_choice(fields, "compression", &COMPRESSIONS, "verbatim")?;
        hints.rle = Some(compression == "rle");
    }
    Ok(hints)
}

/// Decodes the run-length or verbatim samples of a picture.
fn decode_samples(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    bit_depth: u8,
    rle: bool,
    orientation: u8,
) -> R<Vec<u16>> {
    let sample_size = if bit_depth == 16 { 2 } else { 1 };
    let row_samples = width as usize;
    let mut position = 0usize;
    let mut stored = Vec::with_capacity(
        (width as usize)
            .checked_mul(height as usize)
            .and_then(|area| area.checked_mul(channels as usize))
            .ok_or("the image is larger than memory can index")?,
    );
    for _plane in 0..channels {
        for _row in 0..height {
            let row = if rle {
                rle_decode_row(data, &mut position, sample_size, row_samples)?
            } else {
                let end = position
                    .checked_add(row_samples * sample_size)
                    .ok_or("the image data offset overflows")?;
                if end > data.len() {
                    return Err("the image data ends inside a row".to_owned());
                }
                let slice = data[position..end].to_vec();
                position = end;
                slice
            };
            for sample in row.chunks(sample_size) {
                let value = if sample_size == 2 {
                    u16::from_be_bytes([sample[0], sample[1]])
                } else {
                    u16::from(sample[0]) * 257
                };
                stored.push(value);
            }
        }
    }
    if rle && position != data.len() {
        return Err(format!(
            "the run-length encoded data holds {} bytes past the last row",
            data.len() - position
        ));
    }
    let mut samples = Vec::with_capacity(stored.len());
    for y in 0..height {
        for x in 0..width {
            for channel in 0..channels {
                let plane = plane_at(channel, channels, orientation);
                let row = row_at(y, height, orientation);
                let column = column_at(x, width, orientation);
                samples.push(stored[(usize::from(plane) * height as usize + row as usize)
                    * width as usize
                    + column as usize]);
            }
        }
    }
    Ok(samples)
}

/// Reads an SGI file, with a header or without one.
pub fn decode_file(path: &Path, hints: &ProbeHints) -> R<Decoded> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let headered = bytes.len() >= 2 && u16::from_be_bytes([bytes[0], bytes[1]]) == SGI_MAGIC;
    if headered {
        if bytes.len() < HEADER_LEN {
            return Err(format!(
                "{} carries the SGI magic number but ends before the header does",
                path.display()
            ));
        }
        let storage = read_u16(&bytes, 2)?;
        let bit_depth = read_u16(&bytes, 4)?;
        let width = read_u16(&bytes, 6)?;
        let height = read_u16(&bytes, 8)?;
        let channels = read_u16(&bytes, 10)?;
        let xmin = read_u16(&bytes, 12)?;
        let ymin = read_u16(&bytes, 14)?;
        let zmax = read_u16(&bytes, 16)?;
        let minimum = f32::from_bits(u32::from_be_bytes([
            bytes[18], bytes[19], bytes[20], bytes[21],
        ]));
        let maximum = f32::from_be_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        let image_name = String::from_utf8_lossy(&bytes[30..30 + NAME_TABLE_LEN])
            .trim_end_matches('\0')
            .to_owned();
        let colormap = bytes[110];
        let imasize = read_u32(&bytes, 116)?;
        let datasize = read_u32(&bytes, 120)?;
        let offset = read_u32(&bytes, 124)?;
        if bit_depth != 8 && bit_depth != 16 {
            return Err(format!(
                "{} carries {} bits per channel; the operation reads 8 and 16",
                path.display(),
                bit_depth
            ));
        }
        if channels == 0 || channels > 4 {
            return Err(format!(
                "{} carries {} channels; the operation reads one to four",
                path.display(),
                channels
            ));
        }
        if storage != STORAGE_VERBATIM && storage != STORAGE_RLE {
            return Err(format!(
                "{} carries storage method {storage}; the operation reads 0 and 1",
                path.display()
            ));
        }
        if width == 0 || height == 0 {
            return Err(format!("{} carries an empty picture", path.display()));
        }
        let start = offset as usize;
        if start > bytes.len() {
            return Err(format!("{} names a data offset past its end", path.display()));
        }
        let data = &bytes[start..];
        let rle = storage == STORAGE_RLE;
        if rle {
            if datasize == 0 {
                return Err(format!("{} names no run-length encoded data", path.display()));
            }
            if datasize as usize > data.len() {
                return Err(format!(
                    "{} names {} encoded bytes but holds {}",
                    path.display(),
                    datasize,
                    data.len()
                ));
            }
        } else if imasize as usize > data.len() {
            return Err(format!(
                "{} names {} image bytes but holds {}",
                path.display(),
                imasize,
                data.len()
            ));
        }
        let orientation = hints.orientation.unwrap_or(DEFAULT_ORIENTATION);
        let samples = decode_samples(data, width as u32, height as u32, channels as u8, bit_depth as u8, rle, orientation)?;
        Ok(Decoded {
            headered: true,
            width: width as u32,
            height: height as u32,
            channels: channels as u8,
            bit_depth: bit_depth as u8,
            storage,
            xmin,
            ymin,
            zmax,
            minimum,
            maximum,
            image_name,
            colormap,
            imasize,
            datasize,
            offset,
            orientation,
            samples,
        })
    } else {
        let width = hints
            .width
            .ok_or_else(|| {
                format!(
                    "{} carries no header; the probe needs the width it stores",
                    path.display()
                )
            })?;
        let height = hints
            .height
            .ok_or_else(|| {
                format!(
                    "{} carries no header; the probe needs the height it stores",
                    path.display()
                )
            })?;
        if width == 0 || height == 0 {
            return Err(format!("{} carries an empty picture", path.display()));
        }
        let channels = hints.channels.unwrap_or(DEFAULT_CHANNELS);
        let bit_depth = hints.bit_depth.unwrap_or(DEFAULT_BIT_DEPTH);
        let rle = hints.rle.unwrap_or(false);
        let orientation = hints.orientation.unwrap_or(DEFAULT_ORIENTATION);
        let sample_size = if bit_depth == 16 { 2 } else { 1 };
        let imasize = (width as u64)
            .checked_mul(height as u64)
            .and_then(|area| area.checked_mul(u64::from(channels)))
            .and_then(|samples| samples.checked_mul(sample_size as u64))
            .and_then(|bytes| u32::try_from(bytes).ok())
            .ok_or("the image data is larger than the header can record")?;
        if !rle && imasize as usize != bytes.len() {
            return Err(format!(
                "{} holds {} bytes; a headerless {width}x{height} {channels}-channel {bit_depth}-bit picture holds {imasize}",
                path.display(),
                bytes.len()
            ));
        }
        let samples = decode_samples(&bytes, width, height, channels, bit_depth, rle, orientation)?;
        Ok(Decoded {
            headered: false,
            width,
            height,
            channels,
            bit_depth,
            storage: if rle { STORAGE_RLE } else { STORAGE_VERBATIM },
            xmin: 0,
            ymin: 0,
            zmax: u16::from(channels - 1),
            minimum: 0.0,
            maximum: if bit_depth == 16 { 65_535.0 } else { 255.0 },
            image_name: String::new(),
            colormap: 0,
            imasize,
            datasize: if rle { bytes.len() as u32 } else { 0 },
            offset: 0,
            orientation,
            samples,
        })
    }
}

/// A picture from the samples a decoded file carries.
fn picture_from_sgi(decoded: &Decoded) -> R<Picture> {
    let (width, height, channels) = (decoded.width, decoded.height, decoded.channels);
    let pixels_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("the picture is larger than memory can index")?;
    let mut pixels = Vec::with_capacity(pixels_count);
    let mut alpha = if channels == 2 || channels == 4 {
        Some(vec![0u16; pixels_count])
    } else {
        None
    };
    for index in 0..pixels_count {
        match channels {
            1 => {
                let value = decoded.samples[index];
                pixels.push(Colour::new(value, value, value));
            }
            2 => {
                let value = decoded.samples[index * 2];
                let coverage = decoded.samples[index * 2 + 1];
                pixels.push(Colour::new(value, value, value));
                if let Some(plane) = alpha.as_mut() {
                    plane[index] = coverage;
                }
            }
            3 => pixels.push(Colour::new(
                decoded.samples[index * 3],
                decoded.samples[index * 3 + 1],
                decoded.samples[index * 3 + 2],
            )),
            _ => {
                pixels.push(Colour::new(
                    decoded.samples[index * 4],
                    decoded.samples[index * 4 + 1],
                    decoded.samples[index * 4 + 2],
                ));
                if let Some(plane) = alpha.as_mut() {
                    plane[index] = decoded.samples[index * 4 + 3];
                }
            }
        }
    }
    Picture::with_alpha(width, height, pixels, alpha).map_err(|e| e.to_string())
}

// ===========================================================================
// Sources
// ===========================================================================

/// The frames of a movie, read through the precision reader.
struct Reader {
    reader: PrecisionVideoReader,
    fps: (u32, u32),
    width: u32,
    height: u32,
    frame_count: usize,
}

impl Reader {
    fn open(path: &Path) -> R<Reader> {
        let reader = PrecisionVideoReader::open(path, CACHE_FRAMES)?;
        let header = reader.header();
        let facts = (header.fps, header.width as u32, header.height as u32, header.frame_count);
        Ok(Reader {
            reader,
            fps: facts.0,
            width: facts.1,
            height: facts.2,
            frame_count: facts.3,
        })
    }

    fn frame(&mut self, index: usize) -> R<Picture> {
        let frame = self.reader.load_frame(index)?;
        Ok(precision_picture(frame))
    }
}

/// The picture a decoded movie frame carries.
fn precision_picture(frame: PrecisionFrame) -> Picture {
    match frame {
        PrecisionFrame::Yuv(picture) => picture.to_picture16(),
        PrecisionFrame::Rgb16(picture) => picture,
    }
}

/// The picture a still image file carries.
fn still_picture(path: &Path, data: &[u8]) -> R<Picture> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let scene = if extension == "jpg" || extension == "jpeg" {
        crate::photo_slideshow::jpeg::decode(data)?
    } else {
        crate::output_projector::still_picture(path, data)?
    };
    let width = scene.width();
    let height = scene.height();
    let samples = scene.samples();
    let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
    for chunk in samples.chunks_exact(4) {
        pixels.push(Colour::new(chunk[0], chunk[1], chunk[2]));
    }
    Picture::with_alpha(width, height, pixels, None).map_err(|e| e.to_string())
}

/// The pictures a folder of images holds, SGI files included.
fn folder_frames(folder: &Path, hints: &ProbeHints) -> R<Vec<Picture>> {
    let entries = fs::read_dir(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", folder.display()))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(extension.as_str(), "sgi" | "rgb" | "png" | "jpg" | "jpeg" | "bmp" | "ppm") {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(format!(
            "{} holds no images to import",
            folder.display()
        ));
    }
    // The dimensions the headerless frames are decoded with: the first
    // file that carries them, a still or a file with a header.
    let mut reference: Option<(u32, u32)> = None;
    for path in &paths {
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if extension == "sgi" {
            let decoded = decode_file(path, &ProbeHints::default())?;
            reference = Some((decoded.width, decoded.height));
            break;
        } else if extension != "rgb" {
            let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let picture = still_picture(path, &data)?;
            reference = Some((picture.width(), picture.height()));
            break;
        }
    }
    let mut frames = Vec::with_capacity(paths.len());
    for path in paths {
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if extension == "sgi" || extension == "rgb" {
            let mut file_hints = *hints;
            if file_hints.width.is_none() {
                file_hints.width = reference.map(|(width, _)| width);
            }
            if file_hints.height.is_none() {
                file_hints.height = reference.map(|(_, height)| height);
            }
            let decoded = decode_file(&path, &file_hints)?;
            frames.push(picture_from_sgi(&decoded)?);
        } else {
            let data = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            frames.push(still_picture(&path, &data)?);
        }
    }
    normalize_sizes(&mut frames);
    Ok(frames)
}

/// Scales every picture to the size of the first one.
fn normalize_sizes(frames: &mut [Picture]) {
    let (width, height) = match frames.first() {
        Some(first) => (first.width(), first.height()),
        None => return,
    };
    for frame in frames.iter_mut() {
        if (frame.width(), frame.height()) != (width, height) {
            *frame = resize_picture(frame, width, height).unwrap_or_else(|_| frame.clone());
        }
    }
}

/// A picture scaled to the given size, nearest neighbour.
fn resize_picture(picture: &Picture, width: u32, height: u32) -> R<Picture> {
    if picture.width() == width && picture.height() == height {
        return Ok(picture.clone());
    }
    let source = picture.pixels();
    let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
    for y in 0..height {
        for x in 0..width {
            let source_x = (u64::from(x) * u64::from(picture.width())) / u64::from(width);
            let source_y = (u64::from(y) * u64::from(picture.height())) / u64::from(height);
            let colour = source[(source_y * u64::from(picture.width()) + source_x) as usize];
            pixels.push(colour);
        }
    }
    let alpha = picture.alpha().map(|plane| {
        let mut scaled = Vec::with_capacity((width as usize) * (height as usize));
        for y in 0..height {
            for x in 0..width {
                let source_x = (u64::from(x) * u64::from(picture.width())) / u64::from(width);
                let source_y = (u64::from(y) * u64::from(picture.height())) / u64::from(height);
                scaled.push(plane[(source_y * u64::from(picture.width()) + source_x) as usize]);
            }
        }
        scaled
    });
    Picture::with_alpha(width, height, pixels, alpha).map_err(|e| e.to_string())
}

/// The frames of a movie reel, read whole for a timeline.
fn read_reel(path: &Path) -> R<((u32, u32), Vec<Picture>)> {
    let mut reader = Reader::open(path)?;
    let mut frames = Vec::with_capacity(reader.frame_count);
    for index in 0..reader.frame_count {
        frames.push(reader.frame(index)?);
    }
    Ok((reader.fps, frames))
}

/// The sources of a timeline, named by the reel they stand for.
fn timeline_sources(fields: &Map<String, Value>) -> R<BTreeMap<String, PathBuf>> {
    let mut sources = BTreeMap::new();
    if let Some(value) = fields.get("sources") {
        let map = value
            .as_object()
            .ok_or("sources must name the file every reel draws from")?;
        for (reel, path) in map {
            let path = path
                .as_str()
                .ok_or_else(|| format!("the source of reel {reel} must be a path"))?;
            sources.insert(reel.clone(), PathBuf::from(path));
        }
    }
    if let Some(value) = fields.get("source") {
        let path = value
            .as_str()
            .ok_or("source must be the path of the file the sequence is written from")?;
        sources
            .entry("AX".to_owned())
            .or_insert_with(|| PathBuf::from(path));
    }
    Ok(sources)
}

/// Reads a timeline from the text of an edit list or of an interchange document.
fn read_timeline(text: &str, rate: Rational) -> Result<Timeline, String> {
    let trimmed = text.trim_start();
    if trimmed.starts_with('<') {
        return Timeline::from_xml(text).map_err(|e| e.to_string());
    }
    Timeline::from_edl_text(text, rate).map_err(|e| e.to_string())
}

/// The frames an edit list cuts from its reels.
fn timeline_frames(
    text: &str,
    rate: Rational,
    sources: &BTreeMap<String, PathBuf>,
) -> R<Vec<Picture>> {
    let timeline = read_timeline(text, rate)?;
    let mut reels: BTreeMap<String, ((u32, u32), Vec<Picture>)> = BTreeMap::new();
    for (reel, path) in sources {
        if !path.is_file() {
            return Err(format!("the reel {reel} draws from {} which is not a file", path.display()));
        }
        reels.insert(reel.clone(), read_reel(path)?);
    }
    let mut frames = Vec::new();
    for track in &timeline.tracks {
        if track.kind != TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            let (rate, reel_frames) = reels
                .get(&clip.reel)
                .ok_or_else(|| format!("the timeline cuts the reel {} which was never supplied", clip.reel))?;
            let start = position(clip.source_in, rate.0, rate.1)?;
            let end = position(clip.source_out, rate.0, rate.1)?;
            if start >= end {
                return Err(format!("the clip of reel {} holds no frame", clip.reel));
            }
            if end > reel_frames.len() {
                return Err(format!(
                    "the clip of reel {} reaches past the {} frames it holds",
                    clip.reel,
                    reel_frames.len()
                ));
            }
            frames.extend_from_slice(&reel_frames[start..end]);
        }
    }
    if frames.is_empty() {
        return Err("the timeline cuts no pictures".to_owned());
    }
    normalize_sizes(&mut frames);
    Ok(frames)
}

/// The frame a timecode falls on at the given rate.
fn position(time: Rational, rate: u32, denominator: u32) -> R<usize> {
    if time.is_negative() {
        return Err("a timecode before zero holds no frame".to_owned());
    }
    let numerator = i128::from(time.num()) * i128::from(rate);
    let denominator = i128::from(time.den()) * i128::from(denominator);
    if denominator == 0 {
        return Err("the rate holds no frame".to_owned());
    }
    let frames = numerator / denominator;
    usize::try_from(frames).map_err(|_| format!("the timecode {frames} does not fit a frame count"))
}

// ===========================================================================
// The export
// ===========================================================================

/// The number of threads that write the frames. A worker count above the
/// number of cores of the host is bounded to the host, and uncapped in YOLO
/// mode.
fn worker_count(config: &SequenceConfig) -> usize {
    let host = thread::available_parallelism().map_or(1, |count| count.get());
    if config.workers == 0 {
        host
    } else if config.yolo {
        config.workers
    } else {
        config.workers.min(host)
    }
}

/// The frame of a source that a frame of the sequence falls on.
fn source_frame_for(sequence: u64, sequence_rate: (u32, u32), source_rate: (u32, u32)) -> u64 {
    let numerator = sequence as u128 * u128::from(sequence_rate.1) * u128::from(source_rate.0);
    let denominator = u128::from(sequence_rate.0) * u128::from(sequence_rate.1);
    (numerator / denominator) as u64
}

/// The number of frames of the sequence that a source of the given length
/// holds.
fn frames_in_source(source_frames: u64, source_rate: (u32, u32), sequence_rate: (u32, u32)) -> u64 {
    let numerator = source_frames as u128 * u128::from(source_rate.1) * u128::from(sequence_rate.0);
    let denominator = u128::from(source_rate.0) * u128::from(source_rate.1);
    (numerator / denominator) as u64
}

/// The first and the last frame of the sequence that are written.
fn frame_range(config: &SequenceConfig, available: u64) -> R<(u64, u64)> {
    if available == 0 {
        return Err("the source holds no frame to write".to_owned());
    }
    let last = if config.frame_end == 0 {
        available - 1
    } else {
        config.frame_end
    };
    if last < config.frame_start {
        return Err(format!(
            "the frame range {} to {last} holds no frame",
            config.frame_start
        ));
    }
    if last >= available {
        return Err(format!(
            "the frame range {} to {last} reaches past the {available} frames the source holds",
            config.frame_start
        ));
    }
    Ok((config.frame_start, last))
}

/// The positions of the frames that are written.
fn selection(config: &SequenceConfig, first: u64, last: u64) -> Vec<u64> {
    let step = config.frame_step.max(1);
    let mut positions = Vec::new();
    let mut position = first;
    while position <= last {
        positions.push(position);
        position = position.saturating_add(step);
    }
    positions
}

/// Whether a file name carries the data without a header.
fn headerless(name: &str) -> bool {
    Path::new(name)
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.eq_ignore_ascii_case("rgb"))
        .unwrap_or(false)
}

/// The file name one frame of the sequence carries.
fn frame_file_name(config: &SequenceConfig, name: &str, number: u64, source_frame: u64) -> R<String> {
    let width = config.frame_digits as usize;
    let mut out = config.name_pattern.replace("{name}", name);
    out = out.replace("{frame}", &format!("{number:0width$}"));
    out = out.replace("{source_frame}", &format!("{source_frame:0width$}"));
    if Path::new(&out).extension().is_none() {
        out.push_str(".sgi");
    }
    if out.len() > 255 {
        return Err(format!(
            "the file name {out} is longer than a file system accepts"
        ));
    }
    Ok(out)
}

/// One frame on its way to a worker.
struct Job {
    position: u64,
    name: String,
    picture: Picture,
}

/// The outcome of writing the sequence.
struct Written {
    frames: u64,
    bytes: u64,
    files: Vec<(String, String, u64)>,
    headerless: bool,
    first: u64,
    last: u64,
}

/// Writes the frames of the sequence into the output folder.
///
/// The frames are read one at a time and encoded and written by a bounded
/// pool of threads, so the work spreads over the cores of the machine
/// without the whole sequence being held in memory.
fn write_sequence(
    output: &Path,
    config: &SequenceConfig,
    image_name: &str,
    names: Vec<String>,
    source_frames: Vec<u64>,
    positions: &[u64],
    count: u64,
    mut load: impl FnMut(u64) -> R<Picture>,
) -> R<Written> {
    fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;
    // A file that is already there is never destroyed unless the caller
    // says so, and the check runs before a single frame is written.
    if !config.overwrite {
        for name in &names {
            let path = output.join(name);
            if path.exists() {
                return Err(format!(
                    "{} is already there; the export refuses to write over it",
                    name
                ));
            }
        }
    }
    let workers = worker_count(config).max(1).min(count.max(1) as usize);
    let (sender, receiver) = mpsc::sync_channel::<Job>(workers * 2);
    let receiver = Mutex::new(receiver);
    let failed = AtomicBool::new(false);
    let written = Mutex::new(Vec::with_capacity(count as usize));
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let failure = &failure;
    thread::scope(|scope| {
        for _ in 0..workers {
            let receiver = &receiver;
            let failed = &failed;
            let written = &written;
            scope.spawn(move || loop {
                if failed.load(Ordering::Relaxed) {
                    break;
                }
                let job = {
                    let guard = receiver.lock().expect("the job queue is not poisoned");
                    guard.recv()
                };
                let job = match job {
                    Ok(job) => job,
                    Err(_) => break,
                };
                let result = (|| -> R<u64> {
                    let path = output.join(&job.name);
                    if path.exists() && !config.overwrite {
                        return Err(format!(
                            "{} is already there; the export refuses to write over it",
                            job.name
                        ));
                    }
                    let bytes = encode_frame(
                        &job.picture,
                        config,
                        image_name,
                        headerless(&job.name),
                    )?;
                    fs::write(&path, &bytes).map_err(|e| format!("writing {}: {e}", job.name))?;
                    Ok(bytes.len() as u64)
                })();
                match result {
                    Ok(bytes) => {
                        let written_path = path_display(output, &job.name);
                        let mut list = written.lock().expect("the written list is not poisoned");
                        list.push((job.position, job.name, written_path, bytes));
                    }
                    Err(error) => {
                        failed.store(true, Ordering::Relaxed);
                        let mut guard = failure.lock().expect("the failure is not poisoned");
                        if guard.is_none() {
                            *guard = Some(error);
                        }
                        break;
                    }
                }
            });
        }
        for (index, name) in names.iter().enumerate() {
            if failed.load(Ordering::Relaxed) {
                break;
            }
            // The frame a file carries is the frame its position selects, not
            // the file's place in the list, so a range that starts past the
            // first frame writes the frames it names.
            let position = positions[index];
            let picture = match load(position) {
                Ok(picture) => picture,
                Err(error) => {
                    failed.store(true, Ordering::Relaxed);
                    let mut guard = failure.lock().expect("the failure is not poisoned");
                    if guard.is_none() {
                        *guard = Some(error);
                    }
                    break;
                }
            };
            let job = Job {
                position,
                name: name.clone(),
                picture,
            };
            if sender.send(job).is_err() {
                break;
            }
        }
        drop(sender);
    });
    if let Some(error) = failure.lock().expect("the failure is not poisoned").take() {
        return Err(error);
    }
    let mut list = written.lock().expect("the written list is not poisoned").clone();
    list.sort_by_key(|(position, _, _, _)| *position);
    if list.is_empty() {
        return Err("no frame was written".to_owned());
    }
    let bytes = list.iter().map(|(_, _, _, bytes)| *bytes).sum();
    let first = source_frames.first().copied().unwrap_or(0);
    let last = source_frames.last().copied().unwrap_or(0);
    let headerless = headerless(&list[0].1);
    Ok(Written {
        frames: list.len() as u64,
        bytes,
        files: list
            .into_iter()
            .map(|(_, name, path, bytes)| (name, path, bytes))
            .collect(),
        headerless,
        first,
        last,
    })
}

fn path_display(output: &Path, name: &str) -> String {
    output.join(name).to_string_lossy().into_owned()
}

/// Writes the frames of a source into the output folder and reports them.
#[allow(clippy::too_many_arguments)]
fn export_frames(
    config: &SequenceConfig,
    source: &str,
    output: &Path,
    width: u32,
    height: u32,
    available: u64,
    image_name: &str,
    source_frame_of: &dyn Fn(u64) -> u64,
    load: impl FnMut(u64) -> R<Picture>,
) -> R<Value> {
    let started = Instant::now();
    let (first, last) = frame_range(config, available)?;
    let positions = selection(config, first, last);
    let count = positions.len() as u64;
    if count == 0 {
        return Err("the frame range holds no frame to write".to_owned());
    }
    let mut names = Vec::with_capacity(count as usize);
    let mut source_frames = Vec::with_capacity(count as usize);
    for (index, &position) in positions.iter().enumerate() {
        let source_frame = source_frame_of(position);
        let number = config.start_number + index as u64;
        names.push(frame_file_name(config, image_name, number, source_frame)?);
        source_frames.push(source_frame);
    }
    let written = write_sequence(
        output,
        config,
        image_name,
        names,
        source_frames,
        &positions,
        count,
        load,
    )?;
    Ok(json!({
        "operation": OPERATION,
        "action": "export",
        "source": source,
        "output_dir": output.to_string_lossy(),
        "frames": written.frames,
        "bytes": written.bytes,
        "width": width,
        "height": height,
        "bit_depth": config.bit_depth,
        "channels": config.channels,
        "compression": config.storage_name(),
        "storage_code": if config.rle { STORAGE_RLE } else { STORAGE_VERBATIM },
        "orientation": config.orientation_name(),
        "orientation_code": config.orientation,
        "headerless": written.headerless,
        "image_name": image_name,
        "frame_start": written.first,
        "frame_end": written.last,
        "frame_step": config.frame_step,
        "start_number": config.start_number,
        "name_pattern": config.name_pattern,
        "files": written.files.iter().map(|(name, path, bytes)| json!({
            "name": name,
            "path": path,
            "bytes": bytes,
        })).collect::<Vec<_>>(),
        "workers": worker_count(config),
        "yolo": config.yolo,
        "overwrite": config.overwrite,
        "elapsed_ms": started.elapsed().as_millis(),
    }))
}

/// The stem a source name carries.
fn source_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or(SEQUENCE_NAME)
        .to_owned()
}

/// Writes the frames of a movie, still or folder of images.
fn export_source_action(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or("the request must be an object of fields")?;
    let config = config_from_request(fields)?;
    let source = field_text(fields, "source", "")?;
    if source.trim().is_empty() {
        return Err("the export needs the source it writes the frames from".to_owned());
    }
    let output_dir = field_text(fields, "output_dir", "")?;
    if output_dir.trim().is_empty() {
        return Err("the export needs the folder it writes the frames into".to_owned());
    }
    let output = PathBuf::from(&output_dir);
    let path = Path::new(&source);
    if path.is_dir() {
        let hints = probe_hints(fields)?;
        let frames = folder_frames(path, &hints)?;
        let (width, height) = (frames[0].width(), frames[0].height());
        let image_name = config
            .image_name
            .clone()
            .unwrap_or_else(|| source_stem(path));
        let count = frames.len() as u64;
        let available = count;
        return export_frames(
            &config,
            &source,
            &output,
            width,
            height,
            available,
            &image_name,
            &|position| position,
            |position| {
                frames
                    .get(position as usize)
                    .cloned()
                    .ok_or_else(|| format!("the folder holds no frame {position}"))
            },
        );
    }
    if !path.is_file() {
        return Err(format!("{} is neither a file nor a folder", path.display()));
    }
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if extension == "sgi" || extension == "rgb" {
        let hints = probe_hints(fields)?;
        let decoded = decode_file(path, &hints)?;
        let picture = picture_from_sgi(&decoded)?;
        let (width, height) = (picture.width(), picture.height());
        let image_name = config
            .image_name
            .clone()
            .unwrap_or_else(|| source_stem(path));
        return export_frames(
            &config,
            &source,
            &output,
            width,
            height,
            1,
            &image_name,
            &|_| 0,
            |_| Ok(picture.clone()),
        );
    }
    let image_name = config
        .image_name
        .clone()
        .unwrap_or_else(|| source_stem(path));
    match Reader::open(path) {
        Ok(mut reader) => {
            let source_rate = reader.fps;
            let sequence_rate = if config.fps == 0 {
                source_rate
            } else {
                (config.fps, config.denominator)
            };
            let available = frames_in_source(reader.frame_count as u64, source_rate, sequence_rate);
            let (width, height) = (reader.width, reader.height);
            export_frames(
                &config,
                &source,
                &output,
                width,
                height,
                available,
                &image_name,
                &|position| source_frame_for(position, sequence_rate, source_rate),
                move |position| {
                    let source_frame = source_frame_for(position, sequence_rate, source_rate);
                    reader.frame(source_frame as usize)
                },
            )
        }
        Err(movie_error) => {
            let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let picture = still_picture(path, &data)
                .map_err(|still_error| format!("{movie_error}; and {still_error}"))?;
            let (width, height) = (picture.width(), picture.height());
            export_frames(
                &config,
                &source,
                &output,
                width,
                height,
                1,
                &image_name,
                &|_| 0,
                |_| Ok(picture.clone()),
            )
        }
    }
}

/// Writes the frames an edit list cuts from its reels.
fn export_timeline_action(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or("the request must be an object of fields")?;
    let config = config_from_request(fields)?;
    let output_dir = field_text(fields, "output_dir", "")?;
    if output_dir.trim().is_empty() {
        return Err("the export needs the folder it writes the frames into".to_owned());
    }
    let text = match fields.get("timeline_text").and_then(Value::as_str) {
        Some(text) => text.to_owned(),
        None => {
            let path = fields
                .get("timeline")
                .and_then(Value::as_str)
                .ok_or("the export needs the timeline it writes the frames from")?;
            fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?
        }
    };
    let rate = if config.fps == 0 {
        Rational::new(24, 1)
    } else {
        Rational::new(i64::from(config.fps), i64::from(config.denominator))
    };
    let sources = timeline_sources(fields)?;
    if sources.is_empty() {
        return Err("the timeline needs the reels it draws from".to_owned());
    }
    let frames = timeline_frames(&text, rate, &sources)?;
    let (width, height) = (frames[0].width(), frames[0].height());
    let image_name = config
        .image_name
        .clone()
        .unwrap_or_else(|| SEQUENCE_NAME.to_owned());
    let available = frames.len() as u64;
    export_frames(
        &config,
        "timeline",
        &PathBuf::from(&output_dir),
        width,
        height,
        available,
        &image_name,
        &|position| position,
        |position| {
            frames
                .get(position as usize)
                .cloned()
                .ok_or_else(|| format!("the timeline holds no frame {position}"))
        },
    )
}

/// The checksum of the file, FNV-1a over its bytes.
fn checksum(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The name a channel carries.
fn channel_name(count: u8, index: u8) -> &'static str {
    match (count, index) {
        (1, _) => "Luma",
        (2, 0) => "Luma",
        (2, _) => "Alpha",
        (3, 0) => "Red",
        (3, 1) => "Green",
        (3, _) => "Blue",
        (4, 0) => "Red",
        (4, 1) => "Green",
        (4, 2) => "Blue",
        (4, _) => "Alpha",
        (_, _) => "Channel",
    }
}

/// Reads a written file back and reports what it carries.
fn probe_action(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or("the request must be an object of fields")?;
    let path_text = field_text(fields, "source", "")?;
    if path_text.trim().is_empty() {
        return Err("the probe needs the file it reads back".to_owned());
    }
    let hints = probe_hints(fields)?;
    let path = Path::new(&path_text);
    let size = fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let decoded = decode_file(path, &hints)?;
    let limit = hints_sample_limit(fields);
    let samples = if limit == 0 {
        decoded.samples.clone()
    } else {
        decoded.samples.iter().take(limit as usize).copied().collect()
    };
    let omitted = decoded.samples.len().saturating_sub(samples.len());
    let mut channels = Vec::new();
    for index in 0..decoded.channels {
        let mut minimum = u16::MAX;
        let mut maximum = 0u16;
        // The samples of one channel are every `channels`-th sample starting
        // at its own index, so the index is skipped before the step is taken.
        for sample in decoded
            .samples
            .iter()
            .skip(index as usize)
            .step_by(decoded.channels as usize)
        {
            minimum = minimum.min(*sample);
            maximum = maximum.max(*sample);
        }
        channels.push(json!({
            "name": channel_name(decoded.channels, index),
            "minimum": minimum,
            "maximum": maximum,
        }));
    }
    Ok(json!({
        "operation": OPERATION,
        "action": "probe",
        "path": path_text,
        "file_size": size,
        "headered": decoded.headered,
        "magic": if decoded.headered { json!(SGI_MAGIC) } else { Value::Null },
        "storage": if decoded.storage == STORAGE_RLE { "rle" } else { "verbatim" },
        "storage_code": decoded.storage,
        "bit_depth": decoded.bit_depth,
        "channel_count": decoded.channels,
        "width": decoded.width,
        "height": decoded.height,
        "xmin": decoded.xmin,
        "ymin": decoded.ymin,
        "zmax": decoded.zmax,
        "minimum": decoded.minimum,
        "maximum": decoded.maximum,
        "image_name": decoded.image_name,
        "colormap": decoded.colormap,
        "imasize": decoded.imasize,
        "datasize": decoded.datasize,
        "offset": decoded.offset,
        "orientation": orientation_name(decoded.orientation),
        "orientation_code": decoded.orientation,
        "samples_count": decoded.samples.len(),
        "samples_omitted": omitted,
        "samples": samples,
        "checksum": checksum(&fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?),
        "channels": channels,
        "sample_limit": limit,
    }))
}

/// The sample limit a probe reports.
fn hints_sample_limit(fields: &Map<String, Value>) -> u64 {
    field_uint(fields, "sample_limit", 0).unwrap_or(0)
}

/// Runs the operation on a request and returns its report.
pub fn operation(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or("the request must be an object of fields")?;
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("export")
        .to_owned();
    let allowed = allowed_fields_for_action(&action)?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("the {action} action does not read the field {key}"));
        }
    }
    match action.as_str() {
        "export" => export_source_action(input),
        "export_timeline" => export_timeline_action(input),
        "probe" => probe_action(input),
        other => Err(format!("unknown action {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(width: u32, height: u32, pixels: Vec<Colour>, alpha: Option<Vec<u16>>) -> Picture {
        Picture::with_alpha(width, height, pixels, alpha).expect("the picture is well formed")
    }

    fn test_picture() -> Picture {
        let mut pixels = Vec::new();
        let mut alpha = Vec::new();
        for y in 0..4u32 {
            for x in 0..6u32 {
                pixels.push(Colour::new(
                    ((x * 4_000 + 1_000) % 65_536) as u16,
                    ((y * 9_000 + 2_000) % 65_536) as u16,
                    (((x + y) * 3_000 + 500) % 65_536) as u16,
                ));
                alpha.push(if (x + y) % 2 == 0 { 65_535 } else { 32_768 });
            }
        }
        picture(6, 4, pixels, Some(alpha))
    }

    fn decode_bytes(file: &[u8], hints: &ProbeHints) -> Decoded {
        // Tests run in parallel and two of them can hold files of the same
        // length, so the name carries a counter and not only the length.
        static SEQUENCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let unique = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sgi-rgb-test-{}-{}-{}.sgi",
            std::process::id(),
            file.len(),
            unique
        ));
        fs::write(&path, file).expect("the test file is written");
        let decoded = decode_file(&path, hints).expect("the file decodes");
        let _ = fs::remove_file(&path);
        decoded
    }

    #[test]
    fn the_header_carries_the_format_facts() {
        let source = test_picture();
        let config = SequenceConfig::default();
        let file = encode_frame(&source, &config, "test name", false).expect("the frame encodes");
        assert!(file.len() >= HEADER_LEN);
        assert_eq!(u16::from_be_bytes([file[0], file[1]]), 474);
        assert_eq!(u16::from_be_bytes([file[2], file[3]]), STORAGE_VERBATIM);
        assert_eq!(u16::from_be_bytes([file[4], file[5]]), 8);
        assert_eq!(u16::from_be_bytes([file[6], file[7]]), 6);
        assert_eq!(u16::from_be_bytes([file[8], file[9]]), 4);
        assert_eq!(u16::from_be_bytes([file[10], file[11]]), 3);
        assert_eq!(u16::from_be_bytes([file[12], file[13]]), 0);
        assert_eq!(u16::from_be_bytes([file[14], file[15]]), 0);
        assert_eq!(u16::from_be_bytes([file[16], file[17]]), 2);
        assert_eq!(f32::from_be_bytes([file[18], file[19], file[20], file[21]]), 0.0);
        assert_eq!(f32::from_be_bytes([file[22], file[23], file[24], file[25]]), 255.0);
        assert_eq!(
            String::from_utf8_lossy(&file[30..110]).trim_end_matches('\0'),
            "test name"
        );
        assert_eq!(file[110], 0);
        assert_eq!(u32::from_be_bytes([file[116], file[117], file[118], file[119]]), 6 * 4 * 3);
        assert_eq!(u32::from_be_bytes([file[120], file[121], file[122], file[123]]), 0);
        assert_eq!(u32::from_be_bytes([file[124], file[125], file[126], file[127]]), 512);
        assert!(file[128..HEADER_LEN].iter().all(|byte| *byte == 0));
        let decoded = decode_bytes(&file, &ProbeHints::default());
        assert_eq!(decoded.width, 6);
        assert_eq!(decoded.height, 4);
        assert_eq!(decoded.channels, 3);
        assert_eq!(decoded.bit_depth, 8);
        assert_eq!(decoded.image_name, "test name");
        assert_eq!(decoded.samples.len(), 6 * 4 * 3);
    }

    #[test]
    fn verbatim_round_trip_at_every_depth_and_channel_count() {
        let source = test_picture();
        for bit_depth in [8u8, 16] {
            for channels in [1u8, 2, 3, 4] {
                let config = SequenceConfig {
                    bit_depth,
                    channels,
                    ..Default::default()
                };
                let file = encode_frame(&source, &config, "round", false).expect("encodes");
                let decoded = decode_bytes(&file, &ProbeHints::default());
                assert_eq!(decoded.bit_depth, bit_depth);
                assert_eq!(decoded.channels, channels);
                let expected = channel_values(&source, channels, bit_depth);
                assert_eq!(decoded.samples, expected, "the {channels}-channel {bit_depth}-bit round trip");
            }
        }
    }

    #[test]
    fn rle_round_trip_and_runs_split_at_the_longest_run() {
        let mut pixels = Vec::new();
        let mut alpha = None;
        for _ in 0..300 {
            pixels.push(Colour::new(1_000, 2_000, 3_000));
        }
        pixels.push(Colour::new(9_000, 8_000, 7_000));
        let source = picture(301, 1, pixels, alpha.take());
        let config = SequenceConfig {
            rle: true,
            ..Default::default()
        };
        let file = encode_frame(&source, &config, "runs", false).expect("encodes");
        let decoded = decode_bytes(&file, &ProbeHints::default());
        assert_eq!(decoded.storage, STORAGE_RLE);
        assert!(decoded.datasize > 0);
        assert!(u32::from(decoded.imasize) > decoded.datasize);
        assert_eq!(decoded.samples, channel_values(&source, 3, 8));
        // The 300 identical samples of a row split into runs of 128, 128 and
        // 44, and the one different sample is its own run, so every plane
        // holds four runs and every run costs a length byte and a sample.
        assert_eq!(decoded.datasize as usize, 3 * 4 * (1 + 1));
    }

    #[test]
    fn rle_decode_refuses_a_truncated_stream() {
        let mut data = Vec::new();
        data.push(5u8);
        data.extend_from_slice(&[1, 2, 3]);
        let error = rle_decode_row(&data, &mut 0usize, 1, 10).unwrap_err();
        assert!(error.contains("ends inside a run"), "{error}");
        let mut complete = Vec::new();
        complete.push(9u8);
        complete.extend_from_slice(&[7, 8, 9]);
        let row = rle_decode_row(&complete, &mut 0usize, 1, 10).expect("the row decodes");
        assert_eq!(row.len(), 10);
        assert!(row.iter().all(|sample| *sample == 7));
    }

    #[test]
    fn every_orientation_recovers_the_original_picture() {
        let source = test_picture();
        let baseline = {
            let config = SequenceConfig::default();
            let file = encode_frame(&source, &config, "orient", false).expect("encodes");
            decode_bytes(&file, &ProbeHints::default()).samples
        };
        for (_, code) in ORIENTATIONS {
            let config = SequenceConfig {
                orientation: code,
                ..Default::default()
            };
            let file = encode_frame(&source, &config, "orient", false).expect("encodes");
            let mut hints = ProbeHints::default();
            hints.orientation = Some(code);
            let decoded = decode_bytes(&file, &hints);
            assert_eq!(decoded.samples, baseline, "orientation {code}");
        }
    }

    #[test]
    fn the_bottom_up_orientation_stores_the_rows_reversed() {
        let pixels = vec![
            Colour::new(1, 0, 0),
            Colour::new(0, 1, 0),
            Colour::new(0, 0, 1),
            Colour::new(1, 1, 0),
        ];
        let source = picture(2, 2, pixels, None);
        let config = SequenceConfig {
            bit_depth: 16,
            orientation: 2,
            ..Default::default()
        };
        let file = encode_frame(&source, &config, "rows", false).expect("encodes");
        // The first stored row of a bottom-to-top file is the bottom row of
        // the picture, so the first two stored red samples are the third and
        // fourth pixels of the source.
        let data = &file[HEADER_LEN..];
        let stored_red = |index: usize| {
            u16::from_be_bytes([data[index * 2], data[index * 2 + 1]])
        };
        assert_eq!(stored_red(0), 0);
        assert_eq!(stored_red(1), 1);
        let mut hints = ProbeHints::default();
        hints.bit_depth = Some(16);
        hints.orientation = Some(2);
        let decoded = decode_bytes(&file, &hints);
        assert_eq!(decoded.samples, channel_values(&source, 3, 16));
    }

    #[test]
    fn the_channel_mapping_is_deterministic() {
        let red = Colour::new(65_535, 0, 0);
        let source = picture(1, 1, vec![red], None);
        let single = channel_values(&source, 1, 16);
        assert_eq!(single[0], ((77 * 65_535) >> 8) as u16);
        let four = channel_values(&source, 4, 16);
        assert_eq!(four, vec![65_535, 0, 0, 65_535]);
        let two = channel_values(&source, 2, 16);
        assert_eq!(two[0], single[0]);
        assert_eq!(two[1], 65_535);
    }

    #[test]
    fn quantization_survives_either_depth() {
        assert_eq!(quantize(1_234, 8), 5 * 257);
        assert_eq!(quantize(65_535, 8), 255 * 257);
        assert_eq!(quantize(0, 8), 0);
        assert_eq!(quantize(1_234, 16), 1_234);
        let pixels = vec![Colour::new(1_234, 0, 0)];
        let source = picture(1, 1, pixels, None);
        let config = SequenceConfig {
            bit_depth: 8,
            channels: 3,
            ..Default::default()
        };
        let file = encode_frame(&source, &config, "quant", false).expect("encodes");
        let decoded = decode_bytes(&file, &ProbeHints::default());
        assert_eq!(decoded.samples[0], 5 * 257);
    }

    #[test]
    fn headerless_files_carry_the_data_without_the_header() {
        let source = test_picture();
        let config = SequenceConfig::default();
        let file = encode_frame(&source, &config, "headerless", true).expect("encodes");
        assert_ne!(u16::from_be_bytes([file[0], file[1]]), SGI_MAGIC);
        assert_eq!(file.len(), 6 * 4 * 3);
        let mut hints = ProbeHints::default();
        hints.width = Some(6);
        hints.height = Some(4);
        let decoded = decode_bytes(&file, &hints);
        assert!(!decoded.headered);
        assert_eq!(decoded.samples, channel_values(&source, 3, 8));
        let bare = std::env::temp_dir().join(format!("sgi-rgb-bare-{}.sgi", std::process::id()));
        fs::write(&bare, &file).expect("the file is written");
        let error = match decode_file(&bare, &ProbeHints::default()) {
            Ok(_) => panic!("a headerless file must be given its dimensions"),
            Err(error) => error,
        };
        assert!(error.contains("width"), "{error}");
        let _ = fs::remove_file(&bare);
    }

    #[test]
    fn frame_file_names_follow_the_pattern_and_the_start_number() {
        let config = SequenceConfig::default();
        let name = frame_file_name(&config, "movie", 7, 6).expect("the name is built");
        assert_eq!(name, "movie_0007.sgi");
        let config = SequenceConfig {
            name_pattern: "{name}-{source_frame}.rgb".to_owned(),
            frame_digits: 6,
            start_number: 42,
            ..Default::default()
        };
        let name = frame_file_name(&config, "clip", 42, 6).expect("the name is built");
        assert_eq!(name, "clip-000006.rgb");
        assert!(headerless(&name));
        let config = SequenceConfig {
            name_pattern: "frames".to_owned(),
            ..Default::default()
        };
        let name = frame_file_name(&config, "x", 1, 0).expect("the name is built");
        assert_eq!(name, "frames.sgi");
    }

    #[test]
    fn the_frame_range_holds_the_source_to_its_account() {
        let mut config = SequenceConfig::default();
        assert_eq!(frame_range(&config, 5).expect("the range holds"), (0, 4));
        config.frame_start = 2;
        config.frame_end = 3;
        assert_eq!(frame_range(&config, 5).expect("the range holds"), (2, 3));
        config.frame_end = 9;
        assert!(frame_range(&config, 5).is_err());
        config.frame_start = 7;
        assert!(frame_range(&config, 5).is_err());
        assert!(frame_range(&config, 0).is_err());
        let positions = {
            config.frame_start = 0;
            config.frame_end = 0;
            config.frame_step = 2;
            selection(&config, 0, 4)
        };
        assert_eq!(positions, vec![0, 2, 4]);
    }

    #[test]
    fn the_allowed_fields_scope_every_action() {
        let export = allowed_fields_for_action("export").expect("the export fields");
        assert!(export.contains(&"source"));
        assert!(export.contains(&"output_dir"));
        assert!(export.contains(&"bit_depth"));
        assert!(!export.contains(&"timeline"));
        let timeline = allowed_fields_for_action("export_timeline").expect("the timeline fields");
        assert!(timeline.contains(&"timeline"));
        assert!(timeline.contains(&"sources"));
        let probe = allowed_fields_for_action("probe").expect("the probe fields");
        assert!(probe.contains(&"sample_limit"));
        assert!(!probe.contains(&"output_dir"));
        assert!(allowed_fields_for_action("nonsense").is_err());
    }

    #[test]
    fn the_configuration_refuses_a_choice_it_does_not_know() {
        let mut fields = Map::new();
        fields.insert("bit_depth".into(), json!("12"));
        assert!(config_from_request(&fields).is_err());
        fields.insert("bit_depth".into(), json!("16"));
        fields.insert("channels".into(), json!("5"));
        assert!(config_from_request(&fields).is_err());
        fields.insert("channels".into(), json!("4"));
        fields.insert("compression".into(), json!("zip"));
        assert!(config_from_request(&fields).is_err());
        fields.insert("compression".into(), json!("rle"));
        fields.insert("orientation".into(), json!("diagonal"));
        assert!(config_from_request(&fields).is_err());
        fields.insert("orientation".into(), json!("right_to_left_bottom_to_top"));
        let config = config_from_request(&fields).expect("the configuration holds");
        assert!(config.rle);
        assert_eq!(config.channels, 4);
        assert_eq!(config.bit_depth, 16);
        assert_eq!(config.orientation, 3);
    }

    #[test]
    fn an_sgi_folder_imports_back_sample_for_sample() {
        let directory = std::env::temp_dir().join(format!("sgi-rgb-folder-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("the folder is made");
        let first = test_picture();
        let config = SequenceConfig::default();
        let file = encode_frame(&first, &config, "import", false).expect("encodes");
        fs::write(directory.join("frame_0001.sgi"), &file).expect("the file is written");
        let frames = folder_frames(&directory, &ProbeHints::default()).expect("the folder imports");
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].width(), 6);
        assert_eq!(frames[0].height(), 4);
        let round = channel_values(&frames[0], 3, 8);
        let expected = channel_values(&first, 3, 8);
        assert_eq!(round, expected);
        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn the_worker_count_bounds_the_pool_to_the_host() {
        let mut config = SequenceConfig {
            workers: 3,
            ..Default::default()
        };
        let bounded = worker_count(&config);
        assert!(bounded >= 1 && bounded <= 3);
        config.yolo = true;
        assert_eq!(worker_count(&config), 3);
        config.workers = 0;
        assert!(worker_count(&config) >= 1);
    }

    #[test]
    fn the_checksum_is_stable() {
        assert_eq!(checksum(b"abc"), checksum(b"abc"));
        assert_ne!(checksum(b"abc"), checksum(b"abd"));
        assert_eq!(checksum(b"").len(), 16);
    }
}
