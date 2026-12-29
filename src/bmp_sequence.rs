//! Native BMP image-sequence export.
//!
//! The module writes Windows bitmap files, one file per frame, from a
//! decoded source or from an edit list. The bit depth, the row order, the
//! frame range, the frame rate and the file naming are all chosen by the
//! caller, and every choice is checked before a file is written.
//!
//! The bitmap writer is written from the published bitmap format: a file
//! header, an information header and the pixel rows. A 24-bit picture uses
//! the 40-byte information header with no compression; a 32-bit picture that
//! carries an alpha plane uses the 108-byte header, which holds the channel
//! masks and the colour space. The rows are padded to a four-byte boundary,
//! the colour is stored blue, green, red and alpha, and a negative height
//! writes the rows from the top down.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::thread;

use serde_json::{json, Map, Value};

use crate::footage::{PrecisionFrame, PrecisionVideoReader};
use crate::timeline_edl::{Rational, Timeline, TrackKind};

/// The actions the operation accepts.
pub const ACTIONS: &[&str] = &["export", "export_timeline", "status"];

/// The fields the configuration of the sequence is read from.
pub const CONFIG_FIELDS: &[&str] = &[
    "bit_depth",
    "row_order",
    "alpha",
    "frame_start",
    "frame_end",
    "fps",
    "denominator",
    "prefix",
    "start_number",
    "digits",
    "overwrite",
    "workers",
    "yolo",
];

/// The fields the source export reads.
pub const SOURCE_FIELDS: &[&str] = &["source", "output"];

/// The fields the timeline export reads.
pub const TIMELINE_FIELDS: &[&str] = &["timeline", "timeline_text", "sources", "source", "output"];

/// The bits a picture carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitDepth {
    /// Three bytes per pixel, blue, green and red.
    Bgr24,
    /// Four bytes per pixel, blue, green, red and alpha.
    Bgra32,
}

impl BitDepth {
    /// The bit depth that carries the given number of bits.
    pub fn from_bits(bits: u8) -> Option<BitDepth> {
        match bits {
            24 => Some(BitDepth::Bgr24),
            32 => Some(BitDepth::Bgra32),
            _ => None,
        }
    }

    /// The number of bits a pixel of this depth carries.
    pub fn bits(self) -> u16 {
        match self {
            BitDepth::Bgr24 => 24,
            BitDepth::Bgra32 => 32,
        }
    }

    /// The name the depth carries.
    pub fn name(self) -> &'static str {
        match self {
            BitDepth::Bgr24 => "bgr24",
            BitDepth::Bgra32 => "bgra32",
        }
    }
}

/// The order the rows of a picture are written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowOrder {
    /// The first row of the file is the top row of the picture.
    TopDown,
    /// The first row of the file is the bottom row of the picture.
    BottomUp,
}

impl RowOrder {
    /// The row order that carries the given name.
    pub fn from_name(name: &str) -> Option<RowOrder> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "top_down" | "topdown" | "top" => Some(RowOrder::TopDown),
            "bottom_up" | "bottomup" | "bottom" => Some(RowOrder::BottomUp),
            _ => None,
        }
    }

    /// The name the row order carries.
    pub fn name(self) -> &'static str {
        match self {
            RowOrder::TopDown => "top_down",
            RowOrder::BottomUp => "bottom_up",
        }
    }
}

/// Where the alpha plane of a written picture comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    /// The alpha plane of the source, or full coverage when it has none.
    Source,
    /// Full coverage on every pixel.
    Opaque,
}

impl AlphaMode {
    /// The alpha mode that carries the given name.
    pub fn from_name(name: &str) -> Option<AlphaMode> {
        match name.trim().to_ascii_lowercase().as_str() {
            "source" | "keep" => Some(AlphaMode::Source),
            "opaque" | "discard" => Some(AlphaMode::Opaque),
            _ => None,
        }
    }

    /// The name the alpha mode carries.
    pub fn name(self) -> &'static str {
        match self {
            AlphaMode::Source => "source",
            AlphaMode::Opaque => "opaque",
        }
    }
}

/// The settings that shape the written sequence.
#[derive(Clone, Debug)]
pub struct SequenceConfig {
    /// The bits each pixel carries.
    pub bit_depth: BitDepth,
    /// The order the rows are written in.
    pub row_order: RowOrder,
    /// Where the alpha plane comes from.
    pub alpha: AlphaMode,
    /// The first frame of the sequence, counted from zero.
    pub frame_start: u64,
    /// The last frame of the sequence, counted from the first.
    pub frame_end: Option<u64>,
    /// The numerator of the frame rate of the sequence.
    pub fps_num: u32,
    /// The denominator of the frame rate of the sequence.
    pub fps_den: u32,
    /// The text every file name starts with.
    pub prefix: String,
    /// The number the first written file carries.
    pub start_number: u64,
    /// The number of digits the file number is padded to.
    pub digits: u32,
    /// Whether a file that is already there may be written again.
    pub overwrite: bool,
    /// The number of threads that write the frames, zero for every core.
    pub workers: usize,
    /// Whether the run is uncapped.
    pub yolo: bool,
}

impl Default for SequenceConfig {
    fn default() -> Self {
        SequenceConfig {
            bit_depth: BitDepth::Bgr24,
            row_order: RowOrder::BottomUp,
            alpha: AlphaMode::Source,
            frame_start: 0,
            frame_end: None,
            fps_num: 0,
            fps_den: 1,
            prefix: "frame".to_owned(),
            start_number: 1,
            digits: 4,
            overwrite: false,
            workers: 0,
            yolo: false,
        }
    }
}

impl SequenceConfig {
    /// The frame rate of the sequence as a numerator and a denominator.
    pub fn rate(&self) -> (u32, u32) {
        (self.fps_num, self.fps_den)
    }
}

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
        "status" => {
            let mut all = vec!["action"];
            all.extend_from_slice(CONFIG_FIELDS);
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

/// Reads the configuration of the sequence from the fields of a request.
pub fn config_from_request(fields: &Map<String, Value>) -> Result<SequenceConfig, String> {
    let mut config = SequenceConfig::default();
    if let Some(value) = fields.get("bit_depth") {
        let bits = value
            .as_u64()
            .ok_or("bit_depth must be the number of bits a pixel carries")?;
        if bits > u8::MAX as u64 {
            return Err(format!("bit_depth {bits} is not a bit depth"));
        }
        config.bit_depth = BitDepth::from_bits(bits as u8)
            .ok_or_else(|| format!("bit_depth {bits} is not a bit depth; use 24 or 32"))?;
    }
    if let Some(value) = fields.get("row_order") {
        let name = value
            .as_str()
            .ok_or("row_order must name the order the rows are written in")?;
        config.row_order = RowOrder::from_name(name).ok_or_else(|| {
            format!("row_order {name} is not a row order; use top_down or bottom_up")
        })?;
    }
    if let Some(value) = fields.get("alpha") {
        let name = value
            .as_str()
            .ok_or("alpha must name where the alpha plane comes from")?;
        config.alpha = AlphaMode::from_name(name)
            .ok_or_else(|| format!("alpha {name} is not an alpha mode; use source or opaque"))?;
    }
    if let Some(value) = fields.get("frame_start") {
        config.frame_start = value
            .as_u64()
            .ok_or("frame_start must be the number of the first frame of the sequence")?;
    }
    if let Some(value) = fields.get("frame_end") {
        config.frame_end = match value {
            Value::Number(number) => Some(
                number
                    .as_u64()
                    .ok_or("frame_end must be the number of the last frame of the sequence")?,
            ),
            // An empty text stands for the end of the source.
            Value::String(text) if text.trim().is_empty() => None,
            Value::String(text) => Some(
                text.trim()
                    .parse::<u64>()
                    .map_err(|_| format!("frame_end {text:?} is not the number of a frame"))?,
            ),
            _ => {
                return Err("frame_end must be the number of the last frame of the sequence".into())
            }
        };
    }
    if let Some(value) = fields.get("fps") {
        let fps = value
            .as_u64()
            .ok_or("fps must be the numerator of the frame rate of the sequence")?;
        if fps > u32::MAX as u64 {
            return Err(format!("fps {fps} is larger than the frame rate can carry"));
        }
        // A rate of zero means the rate of the source is used.
        config.fps_num = fps as u32;
    }
    if let Some(value) = fields.get("denominator") {
        let denominator = value
            .as_u64()
            .ok_or("denominator must be the denominator of the frame rate of the sequence")?;
        if denominator == 0 {
            return Err("denominator must be greater than zero".to_owned());
        }
        if denominator > u32::MAX as u64 {
            return Err(format!(
                "denominator {denominator} is larger than the frame rate can carry"
            ));
        }
        config.fps_den = denominator as u32;
    }
    if let Some(value) = fields.get("prefix") {
        let prefix = value
            .as_str()
            .ok_or("prefix must be the text every file name starts with")?;
        config.prefix = prefix.to_owned();
    }
    if let Some(value) = fields.get("start_number") {
        config.start_number = value
            .as_u64()
            .ok_or("start_number must be the number the first written file carries")?;
    }
    if let Some(value) = fields.get("digits") {
        let digits = value
            .as_u64()
            .ok_or("digits must be the number of digits the file number is padded to")?;
        if digits == 0 {
            return Err("digits must be greater than zero".to_owned());
        }
        if digits > u32::MAX as u64 {
            return Err(format!(
                "digits {digits} is larger than the file name can carry"
            ));
        }
        config.digits = digits as u32;
    }
    if let Some(value) = fields.get("overwrite") {
        config.overwrite = value.as_bool().ok_or(
            "overwrite must say whether a file that is already there may be written again",
        )?;
    }
    if let Some(value) = fields.get("workers") {
        let workers = value
            .as_u64()
            .ok_or("workers must be the number of threads that write the frames")?;
        if workers > usize::MAX as u64 {
            return Err(format!(
                "workers {workers} is larger than this machine can hold"
            ));
        }
        config.workers = workers as usize;
    }
    if let Some(value) = fields.get("yolo") {
        config.yolo = value
            .as_bool()
            .ok_or("yolo must say whether the run is uncapped")?;
    }
    check_prefix(&config.prefix)?;
    Ok(config)
}

/// The file name one frame of the sequence is written under.
pub fn frame_file_name(prefix: &str, number: u64, digits: u32) -> String {
    format!("{prefix}{number:0width$}.bmp", width = digits as usize)
}

/// Checks that a file name prefix can be used on a file system.
fn check_prefix(prefix: &str) -> Result<(), String> {
    if prefix.contains('/') || prefix.contains('\\') {
        return Err(format!(
            "prefix {prefix:?} holds a path separator; the file names are written in one folder"
        ));
    }
    if prefix.chars().any(|c| c.is_control()) {
        return Err("prefix holds a control character".to_owned());
    }
    Ok(())
}

/// The number of bytes a picture of the given size takes in the file.
fn pixel_span(width: u32, height: u32, depth: BitDepth) -> Option<usize> {
    let bytes = usize::from(depth.bits() / 8);
    let stride = (width as usize).checked_mul(bytes)?;
    let padded = stride.checked_add(3)? & !3;
    padded.checked_mul(height as usize)
}

/// Writes one picture as a bitmap file.
///
/// The colour is given as red, green and blue bytes, one triple per pixel,
/// row after row from the top down. The alpha plane, when one is given,
/// holds one byte per pixel in the same order.
pub fn encode_bmp(
    width: u32,
    height: u32,
    rgb: &[u8],
    alpha: Option<&[u8]>,
    depth: BitDepth,
    row_order: RowOrder,
) -> Result<Vec<u8>, String> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("the picture is too large to write")?;
    if width == 0 || height == 0 {
        return Err("the picture has no pixels".to_owned());
    }
    if rgb.len() != pixels * 3 {
        return Err(format!(
            "the picture carries {} colour bytes but {pixels} pixels need {}",
            rgb.len(),
            pixels * 3
        ));
    }
    if let Some(plane) = alpha {
        if plane.len() != pixels {
            return Err(format!(
                "the alpha plane carries {} bytes but the picture has {pixels} pixels",
                plane.len()
            ));
        }
    }
    let span = pixel_span(width, height, depth).ok_or("the picture is too large to write")?;
    let header_size = match depth {
        BitDepth::Bgr24 => 40,
        BitDepth::Bgra32 => 108,
    };
    let offset = 14usize + header_size;
    let total = offset
        .checked_add(span)
        .ok_or("the picture is too large to write")?;
    if total > u32::MAX as usize {
        return Err("the picture is too large for the bitmap format".to_owned());
    }
    let mut out = Vec::with_capacity(total);
    // The file header.
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(offset as u32).to_le_bytes());
    // The information header.
    out.extend_from_slice(&(header_size as u32).to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    let height_field = match row_order {
        RowOrder::TopDown => -(height as i32),
        RowOrder::BottomUp => height as i32,
    };
    out.extend_from_slice(&height_field.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&depth.bits().to_le_bytes());
    let compression = match depth {
        BitDepth::Bgr24 => 0u32,
        BitDepth::Bgra32 => 3u32,
    };
    out.extend_from_slice(&compression.to_le_bytes());
    out.extend_from_slice(&(span as u32).to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    if depth == BitDepth::Bgra32 {
        // The channel masks and the colour space of the picture.
        out.extend_from_slice(&0x00FF_0000u32.to_le_bytes());
        out.extend_from_slice(&0x0000_FF00u32.to_le_bytes());
        out.extend_from_slice(&0x0000_00FFu32.to_le_bytes());
        out.extend_from_slice(&0xFF00_0000u32.to_le_bytes());
        out.extend_from_slice(&0x7352_4742u32.to_le_bytes());
        out.extend_from_slice(&[0u8; 36]);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    // The pixel rows. A bottom-up file holds the last row of the picture
    // first, and a top-down file holds the first row first.
    let stride = width as usize * usize::from(depth.bits() / 8);
    let padded = (stride + 3) & !3;
    let mut row = Vec::with_capacity(padded);
    let rows: Box<dyn Iterator<Item = usize>> = match row_order {
        RowOrder::TopDown => Box::new(0..height as usize),
        RowOrder::BottomUp => Box::new((0..height as usize).rev()),
    };
    for y in rows {
        row.clear();
        let line = &rgb[y * width as usize * 3..(y + 1) * width as usize * 3];
        for x in 0..width as usize {
            row.push(line[x * 3 + 2]);
            row.push(line[x * 3 + 1]);
            row.push(line[x * 3]);
            if depth == BitDepth::Bgra32 {
                row.push(alpha.map_or(255, |plane| plane[y * width as usize + x]));
            }
        }
        row.resize(padded, 0);
        out.extend_from_slice(&row);
    }
    Ok(out)
}

/// One frame of the sequence, ready to be written.
struct Frame {
    /// The place of the frame in the sequence.
    index: u64,
    /// The number the file carries.
    number: u64,
    /// The colour of the frame, red, green and blue, row after row.
    rgb: Vec<u8>,
    /// The alpha plane of the frame, when it has one.
    alpha: Option<Vec<u8>>,
}

/// The eight bit sample of a sixteen bit one.
fn to_byte(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

/// A source of frames, read one at a time.
struct Reader {
    reader: PrecisionVideoReader,
    width: usize,
    height: usize,
    fps: (u32, u32),
    frame_count: usize,
    has_alpha: bool,
}

impl Reader {
    /// Opens a source and reads its header.
    fn open(path: &Path) -> Result<Reader, String> {
        let reader =
            PrecisionVideoReader::open(path, 8).map_err(|e| format!("{}: {e}", path.display()))?;
        let header = reader.header().clone();
        if header.frame_count == 0 {
            return Err(format!("{} holds no picture", path.display()));
        }
        Ok(Reader {
            reader,
            width: header.width,
            height: header.height,
            fps: header.fps,
            frame_count: header.frame_count,
            has_alpha: header.has_alpha,
        })
    }

    /// Reads one picture of the source.
    fn frame(&mut self, index: usize) -> Result<(Vec<u8>, Option<Vec<u8>>), String> {
        let frame = self
            .reader
            .load_frame(index)
            .map_err(|e| format!("picture {index}: {e}"))?;
        match frame {
            PrecisionFrame::Rgb16(picture) => {
                let rgb = picture.to_rgb24();
                let alpha = picture
                    .alpha()
                    .map(|plane| plane.iter().map(|sample| to_byte(*sample)).collect());
                Ok((rgb, alpha))
            }
            PrecisionFrame::Yuv(picture) => {
                let rgb = picture.to_rgb24();
                let alpha = picture
                    .alpha()
                    .map(|plane| plane.iter().map(|sample| to_byte(*sample)).collect());
                Ok((rgb, alpha))
            }
        }
    }
}

/// The frame of a source that a frame of the sequence falls on.
fn source_frame_for(sequence: u64, sequence_rate: (u32, u32), source_rate: (u32, u32)) -> u64 {
    let numerator = sequence as u128 * u128::from(sequence_rate.1) * u128::from(source_rate.0);
    let denominator = u128::from(sequence_rate.0) * u128::from(source_rate.1);
    (numerator / denominator) as u64
}

/// The number of frames of the sequence that a source of the given length holds.
fn frames_in_source(source_frames: u64, source_rate: (u32, u32), sequence_rate: (u32, u32)) -> u64 {
    let numerator = source_frames as u128 * u128::from(source_rate.1) * u128::from(sequence_rate.0);
    let denominator = u128::from(source_rate.0) * u128::from(sequence_rate.1);
    (numerator / denominator) as u64
}

/// The frames of the sequence that are written.
///
/// The source holds the sequence frames from zero to the last one it covers,
/// so a frame range that reaches past that is refused rather than filled.
fn frame_range(config: &SequenceConfig, available: u64) -> Result<(u64, u64), String> {
    if available == 0 {
        return Err("the source holds no frame at the frame rate of the sequence".to_owned());
    }
    let last = match config.frame_end {
        Some(end) => end,
        None => available - 1,
    };
    if last < config.frame_start {
        return Err(format!(
            "the frame range {} to {last} holds no frame",
            config.frame_start
        ));
    }
    if last >= available {
        return Err(format!(
            "the frame range {} to {last} reaches past the {available} frames the source holds at that rate",
            config.frame_start
        ));
    }
    Ok((config.frame_start, last))
}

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

/// The outcome of writing the sequence.
struct Written {
    /// The number of frames that were written.
    frames: u64,
    /// The number of bytes that were written.
    bytes: u64,
    /// The name of the first file that was written.
    first_file: String,
    /// The name of the last file that was written.
    last_file: String,
}

/// Writes the frames of the sequence into the output folder.
///
/// The frames are read one at a time and written by a bounded pool of
/// threads, so the work spreads over the cores of the machine without the
/// whole sequence being held in memory.
fn write_sequence(
    output: &Path,
    config: &SequenceConfig,
    width: usize,
    height: usize,
    mut frames: impl FnMut(u64) -> Result<(Vec<u8>, Option<Vec<u8>>), String>,
    count: u64,
) -> Result<Written, String> {
    // The file numbers run from start_number upward, one per frame. Refuse a
    // sequence whose last number would pass the largest number there is
    // before the output folder or any picture is created.
    if count > 0 && config.start_number.checked_add(count - 1).is_none() {
        return Err(format!(
            "start_number {} plus {} frames passes the largest frame number {}; lower start_number or export fewer frames",
            config.start_number,
            count,
            u64::MAX
        ));
    }
    fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;
    let workers = worker_count(config).max(1).min(count.max(1) as usize);
    let (sender, receiver) = mpsc::sync_channel::<Frame>(workers * 2);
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
                let frame = {
                    let guard = receiver.lock().expect("the frame queue is not poisoned");
                    guard.recv()
                };
                let frame = match frame {
                    Ok(frame) => frame,
                    Err(_) => break,
                };
                match write_frame(output, config, width, height, &frame) {
                    Ok(bytes) => {
                        let mut list = written.lock().expect("the written list is not poisoned");
                        list.push((frame.index, frame.number, bytes));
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
        for index in 0..count {
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let (rgb, alpha) = match frames(config.frame_start + index) {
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
            let number = match config.start_number.checked_add(index) {
                Some(number) => number,
                None => {
                    failed.store(true, Ordering::Relaxed);
                    let mut guard = failure.lock().expect("the failure is not poisoned");
                    if guard.is_none() {
                        *guard = Some(format!(
                            "start_number {} plus frame {index} passes the largest frame number {}",
                            config.start_number,
                            u64::MAX
                        ));
                    }
                    break;
                }
            };
            let frame = Frame {
                index,
                number,
                rgb,
                alpha,
            };
            if sender.send(frame).is_err() {
                break;
            }
        }
        drop(sender);
    });
    if let Some(error) = failure.lock().expect("the failure is not poisoned").take() {
        return Err(error);
    }
    let mut list = written
        .lock()
        .expect("the written list is not poisoned")
        .clone();
    list.sort_by_key(|(index, _, _)| *index);
    if list.is_empty() {
        return Err("no frame was written".to_owned());
    }
    let bytes = list.iter().map(|(_, _, bytes)| *bytes).sum();
    let first = list.first().map(|(_, number, _)| *number).unwrap_or(0);
    let last = list.last().map(|(_, number, _)| *number).unwrap_or(0);
    Ok(Written {
        frames: list.len() as u64,
        bytes,
        first_file: frame_file_name(&config.prefix, first, config.digits),
        last_file: frame_file_name(&config.prefix, last, config.digits),
    })
}

/// Writes one frame of the sequence into the output folder.
fn write_frame(
    output: &Path,
    config: &SequenceConfig,
    width: usize,
    height: usize,
    frame: &Frame,
) -> Result<u64, String> {
    let name = frame_file_name(&config.prefix, frame.number, config.digits);
    if name.len() > 255 {
        return Err(format!(
            "the file name {name} is longer than a file system accepts"
        ));
    }
    let path = output.join(&name);
    if path.exists() && !config.overwrite {
        return Err(format!(
            "{name} is already there; the export refuses to write over it"
        ));
    }
    let alpha = match config.alpha {
        AlphaMode::Source => frame.alpha.as_deref(),
        AlphaMode::Opaque => None,
    };
    let bytes = encode_bmp(
        width as u32,
        height as u32,
        &frame.rgb,
        alpha,
        config.bit_depth,
        config.row_order,
    )?;
    fs::write(&path, &bytes).map_err(|e| format!("writing {name}: {e}"))?;
    Ok(bytes.len() as u64)
}

/// The sources of a timeline, named by the reel they stand for.
fn timeline_sources(fields: &Map<String, Value>) -> Result<BTreeMap<String, PathBuf>, String> {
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

/// Writes the frames of a source into the output folder.
fn export_source(config: &SequenceConfig, source: &Path, output: &Path) -> Result<Value, String> {
    if !source.is_file() {
        return Err(format!("{} is not a file", source.display()));
    }
    let mut reader = Reader::open(source)?;
    let source_rate = reader.fps;
    let sequence_rate = if config.fps_num == 0 {
        source_rate
    } else {
        config.rate()
    };
    let available = frames_in_source(reader.frame_count as u64, source_rate, sequence_rate);
    let (first, last) = frame_range(config, available)?;
    let count = last - first + 1;
    let width = reader.width;
    let height = reader.height;
    let has_alpha = reader.has_alpha;
    let written = write_sequence(
        output,
        config,
        width,
        height,
        |index| {
            let source_index = source_frame_for(index, sequence_rate, source_rate);
            reader.frame(source_index as usize)
        },
        count,
    )?;
    Ok(json!({
        "operation": "bmp_sequence",
        "action": "export",
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "frames": written.frames,
        "bytes": written.bytes,
        "width": width,
        "height": height,
        "bit_depth": config.bit_depth.bits(),
        "pixel_format": config.bit_depth.name(),
        "row_order": config.row_order.name(),
        "alpha": config.alpha.name(),
        "source_has_alpha": has_alpha,
        "fps": format!("{}/{}", sequence_rate.0, sequence_rate.1),
        "source_fps": format!("{}/{}", source_rate.0, source_rate.1),
        "frame_start": first,
        "frame_end": last,
        "prefix": config.prefix,
        "start_number": config.start_number,
        "digits": config.digits,
        "first_file": written.first_file,
        "last_file": written.last_file,
        "workers": worker_count(config),
        "yolo": config.yolo,
    }))
}

/// Writes the frames of a timeline into the output folder.
fn export_timeline(
    config: &SequenceConfig,
    timeline: &Timeline,
    sources: &BTreeMap<String, PathBuf>,
    output: &Path,
) -> Result<Value, String> {
    let mut readers: BTreeMap<String, Reader> = BTreeMap::new();
    let mut width = 0usize;
    let mut height = 0usize;
    let mut source_rates: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    for track in &timeline.tracks {
        if track.kind != TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            if readers.contains_key(&clip.reel) {
                continue;
            }
            let path = sources
                .get(&clip.reel)
                .ok_or_else(|| format!("the reel {} has no source file", clip.reel))?;
            let reader = Reader::open(path)?;
            width = width.max(reader.width);
            height = height.max(reader.height);
            source_rates.insert(clip.reel.clone(), reader.fps);
            readers.insert(clip.reel.clone(), reader);
        }
    }
    if readers.is_empty() {
        return Err("the timeline holds no picture on a picture track".to_owned());
    }
    let sequence_rate = if config.fps_num == 0 {
        (
            timeline.frame_rate.num() as u32,
            timeline.frame_rate.den() as u32,
        )
    } else {
        config.rate()
    };
    let duration = timeline_duration(timeline);
    let available = (duration.to_f64() * f64::from(sequence_rate.0) / f64::from(sequence_rate.1))
        .floor() as u64;
    let (first, last) = frame_range(config, available)?;
    let count = last - first + 1;
    let readers = &mut readers;
    let written = write_sequence(
        output,
        config,
        width,
        height,
        |index| {
            let time = Rational::new(
                ((index as i64) * i64::from(sequence_rate.1)) as i64,
                sequence_rate.0 as i64,
            );
            let Some((reel, source_time)) = clip_at(&timeline, time) else {
                // A hole in the timeline is written as a black picture, the
                // way the edit list reads.
                return Ok((vec![0u8; width * height * 3], None));
            };
            let rate = *source_rates
                .get(&reel)
                .ok_or_else(|| format!("the reel {reel} has no source"))?;
            let reader = readers
                .get_mut(&reel)
                .ok_or_else(|| format!("the reel {reel} has no source"))?;
            let index = (source_time.to_f64() * f64::from(rate.0) / f64::from(rate.1))
                .floor()
                .max(0.0) as usize;
            let (rgb, alpha) = reader.frame(index)?;
            Ok((rgb, alpha))
        },
        count,
    )?;
    Ok(json!({
        "operation": "bmp_sequence",
        "action": "export_timeline",
        "timeline": timeline.title,
        "output": output.to_string_lossy(),
        "frames": written.frames,
        "bytes": written.bytes,
        "width": width,
        "height": height,
        "bit_depth": config.bit_depth.bits(),
        "pixel_format": config.bit_depth.name(),
        "row_order": config.row_order.name(),
        "alpha": config.alpha.name(),
        "fps": format!("{}/{}", sequence_rate.0, sequence_rate.1),
        "frame_start": first,
        "frame_end": last,
        "prefix": config.prefix,
        "start_number": config.start_number,
        "digits": config.digits,
        "first_file": written.first_file,
        "last_file": written.last_file,
        "workers": worker_count(config),
        "yolo": config.yolo,
    }))
}

/// The length of the timeline.
fn timeline_duration(timeline: &Timeline) -> Rational {
    let mut end = Rational::from_int(0);
    for track in &timeline.tracks {
        if track.kind != TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            let out = clip.timeline_out();
            if out > end {
                end = out;
            }
        }
    }
    end
}

/// The clip of the picture track that stands at the given time.
fn clip_at(timeline: &Timeline, time: Rational) -> Option<(String, Rational)> {
    for track in &timeline.tracks {
        if track.kind != TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            if time < clip.timeline_in || time >= clip.timeline_out() {
                continue;
            }
            let source_time = clip.source_in + (time - clip.timeline_in);
            return Some((clip.reel.clone(), source_time));
        }
    }
    None
}

/// The answer of the status action.
fn status(config: &SequenceConfig) -> Value {
    json!({
        "operation": "bmp_sequence",
        "action": "status",
        "bit_depth": config.bit_depth.bits(),
        "pixel_format": config.bit_depth.name(),
        "row_order": config.row_order.name(),
        "alpha": config.alpha.name(),
        "frame_start": config.frame_start,
        "frame_end": config.frame_end,
        "fps": if config.fps_num == 0 {
            json!(null)
        } else {
            json!(format!("{}/{}", config.fps_num, config.fps_den))
        },
        "prefix": config.prefix,
        "start_number": config.start_number,
        "digits": config.digits,
        "overwrite": config.overwrite,
        "workers": config.workers,
        "yolo": config.yolo,
    })
}

/// Runs the operation.
pub fn operation(request: &Value) -> Result<Value, String> {
    let fields = request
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
    let config = config_from_request(fields)?;
    match action.as_str() {
        "status" => Ok(status(&config)),
        "export" => {
            let source = fields
                .get("source")
                .and_then(Value::as_str)
                .ok_or("the export needs the source it writes the frames from")?;
            let output = fields
                .get("output")
                .and_then(Value::as_str)
                .ok_or("the export needs the folder it writes the frames into")?;
            export_source(&config, Path::new(source), Path::new(output))
        }
        "export_timeline" => {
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
            let rate = if config.fps_num == 0 {
                Rational::new(25, 1)
            } else {
                Rational::new(config.fps_num as i64, config.fps_den as i64)
            };
            let timeline = read_timeline(&text, rate)?;
            let sources = timeline_sources(fields)?;
            let output = fields
                .get("output")
                .and_then(Value::as_str)
                .ok_or("the export needs the folder it writes the frames into")?;
            export_timeline(&config, &timeline, &sources, Path::new(output))
        }
        other => Err(format!("unknown action {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of a solid colour.
    fn picture(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
        vec![0u8; width as usize * height as usize * 3]
            .into_iter()
            .enumerate()
            .map(|(index, _)| rgb[index % 3])
            .collect()
    }

    #[test]
    fn a_bitmap_carries_the_file_header_and_the_rows() {
        let rgb = picture(2, 2, [1, 2, 3]);
        let bytes = encode_bmp(2, 2, &rgb, None, BitDepth::Bgr24, RowOrder::BottomUp)
            .expect("the picture is written");
        assert_eq!(&bytes[0..2], b"BM");
        let size = u32::from_le_bytes(bytes[2..6].try_into().unwrap()) as usize;
        assert_eq!(size, bytes.len());
        let offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        assert_eq!(offset, 54);
        assert_eq!(u32::from_le_bytes(bytes[14..18].try_into().unwrap()), 40);
        assert_eq!(i32::from_le_bytes(bytes[18..22].try_into().unwrap()), 2);
        assert_eq!(i32::from_le_bytes(bytes[22..26].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(bytes[28..30].try_into().unwrap()), 24);
        assert_eq!(u32::from_le_bytes(bytes[30..34].try_into().unwrap()), 0);
        // The colour is stored blue, green, red.
        assert_eq!(&bytes[offset..offset + 3], &[3, 2, 1]);
    }

    #[test]
    fn a_top_down_bitmap_carries_a_negative_height() {
        let rgb = picture(2, 2, [1, 2, 3]);
        let bytes = encode_bmp(2, 2, &rgb, None, BitDepth::Bgr24, RowOrder::TopDown)
            .expect("the picture is written");
        assert_eq!(i32::from_le_bytes(bytes[22..26].try_into().unwrap()), -2);
    }

    #[test]
    fn the_worker_count_is_bounded_to_the_host_outside_yolo_mode() {
        let host = thread::available_parallelism().map_or(1, |count| count.get());
        let mut config = SequenceConfig::default();
        config.workers = host + 4;
        assert_eq!(
            worker_count(&config),
            host,
            "the host bounds the writers of the frames"
        );
        config.yolo = true;
        assert_eq!(
            worker_count(&config),
            host + 4,
            "yolo mode lifts the bound on the writers of the frames"
        );
        config.workers = 0;
        assert_eq!(worker_count(&config), host, "no count means every core");
    }

    #[test]
    fn a_thirty_two_bit_bitmap_carries_the_channel_masks() {
        let rgb = picture(2, 2, [1, 2, 3]);
        let alpha = vec![7u8; 4];
        let bytes = encode_bmp(
            2,
            2,
            &rgb,
            Some(&alpha),
            BitDepth::Bgra32,
            RowOrder::BottomUp,
        )
        .expect("the picture is written");
        assert_eq!(u32::from_le_bytes(bytes[14..18].try_into().unwrap()), 108);
        assert_eq!(u16::from_le_bytes(bytes[28..30].try_into().unwrap()), 32);
        assert_eq!(u32::from_le_bytes(bytes[30..34].try_into().unwrap()), 3);
        assert_eq!(
            u32::from_le_bytes(bytes[54..58].try_into().unwrap()),
            0x00FF_0000
        );
        assert_eq!(
            u32::from_le_bytes(bytes[58..62].try_into().unwrap()),
            0x0000_FF00
        );
        assert_eq!(
            u32::from_le_bytes(bytes[62..66].try_into().unwrap()),
            0x0000_00FF
        );
        assert_eq!(
            u32::from_le_bytes(bytes[66..70].try_into().unwrap()),
            0xFF00_0000
        );
        let offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        assert_eq!(&bytes[offset..offset + 4], &[3, 2, 1, 7]);
    }

    #[test]
    fn the_rows_are_padded_to_a_four_byte_boundary() {
        let rgb = picture(3, 1, [9, 9, 9]);
        let bytes = encode_bmp(3, 1, &rgb, None, BitDepth::Bgr24, RowOrder::TopDown)
            .expect("the picture is written");
        let offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        assert_eq!(bytes.len() - offset, 12);
    }

    #[test]
    fn the_frame_number_is_padded_to_the_chosen_width() {
        assert_eq!(frame_file_name("frame", 1, 4), "frame0001.bmp");
        assert_eq!(frame_file_name("shot-", 42, 3), "shot-042.bmp");
        assert_eq!(frame_file_name("", 7, 1), "7.bmp");
    }

    #[test]
    fn the_frame_range_is_read_from_the_request() {
        let mut fields = Map::new();
        fields.insert("bit_depth".into(), json!(32));
        fields.insert("row_order".into(), json!("top_down"));
        fields.insert("frame_start".into(), json!(4));
        fields.insert("frame_end".into(), json!(9));
        fields.insert("digits".into(), json!(3));
        let config = config_from_request(&fields).expect("the request is read");
        assert_eq!(config.bit_depth, BitDepth::Bgra32);
        assert_eq!(config.row_order, RowOrder::TopDown);
        assert_eq!(config.frame_start, 4);
        assert_eq!(config.frame_end, Some(9));
        assert_eq!(config.digits, 3);
    }

    #[test]
    fn a_bad_bit_depth_is_refused() {
        let mut fields = Map::new();
        fields.insert("bit_depth".into(), json!(16));
        let error = config_from_request(&fields).expect_err("the bit depth is refused");
        assert!(
            error.contains("bit_depth 16"),
            "the refusal names the depth: {error}"
        );
    }

    #[test]
    fn a_prefix_with_a_path_separator_is_refused() {
        let mut fields = Map::new();
        fields.insert("prefix".into(), json!("a/b"));
        let error = config_from_request(&fields).expect_err("the prefix is refused");
        assert!(
            error.contains("path separator"),
            "the refusal names the reason: {error}"
        );
    }

    #[test]
    fn the_sequence_frames_are_mapped_onto_the_source_frames() {
        // A 25 frame source and a 50 frame sequence take every other frame.
        assert_eq!(source_frame_for(0, (50, 1), (25, 1)), 0);
        assert_eq!(source_frame_for(1, (50, 1), (25, 1)), 0);
        assert_eq!(source_frame_for(2, (50, 1), (25, 1)), 1);
        assert_eq!(source_frame_for(3, (50, 1), (25, 1)), 1);
        // A 24 frame source and a 24 frame sequence take one each.
        assert_eq!(source_frame_for(5, (24, 1), (24, 1)), 5);
    }

    #[test]
    fn the_number_of_frames_a_source_holds_is_measured() {
        assert_eq!(frames_in_source(10, (25, 1), (25, 1)), 10);
        assert_eq!(frames_in_source(10, (25, 1), (50, 1)), 20);
        assert_eq!(frames_in_source(10, (50, 1), (25, 1)), 5);
    }

    #[test]
    fn a_frame_range_past_the_source_is_refused() {
        let mut config = SequenceConfig::default();
        config.frame_start = 0;
        config.frame_end = Some(20);
        let error = frame_range(&config, 10).expect_err("the range is refused");
        assert!(
            error.contains("reaches past the 10 frames the source holds"),
            "the refusal counts: {error}"
        );
    }

    #[test]
    fn a_frame_range_that_starts_past_the_source_is_refused() {
        let mut config = SequenceConfig::default();
        config.frame_start = 12;
        let error = frame_range(&config, 10).expect_err("the range is refused");
        assert!(
            error.contains("holds no frame"),
            "the refusal names the range: {error}"
        );
    }
}
