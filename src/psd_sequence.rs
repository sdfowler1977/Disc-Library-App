//!
//! The module writes layered raster documents, one file per frame, from a
//! decoded source or from an edit list, and reads a folder of such documents
//! back into a source movie. The way the picture of a document is stored, the
//! transparency, the depth of the samples, the frame range, the frame rate
//! and the file naming are all chosen by the caller, and every choice is
//! checked before a file is written.
//!
//! A document keeps the layers of the picture it was written from and the
//! transparency of that picture, so the frames that are handed to a layered
//! editor carry the layers and the transparency of the source.
//!
//! A file is only written again when this operation wrote it before. The
//! names of the files the operation wrote are kept beside them in a small
//! list, together with the digest of every file, so a file that was written
//! by somebody else is never written over.
//!
//! Every file that was written is counted and named in the answer of the
//! operation, and every file that was not written is named as well, so the
//! answer of the operation says what is on the disk and what is not.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::thread;

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use disc_library::psd::{self, Compression, Depth};
use disc_library::timeline_edl::{Rational, Timeline, TrackKind};

use crate::footage::{Clip, PrecisionFrame, PrecisionVideoReader};

/// The actions the operation accepts.
pub const ACTIONS: &[&str] = &["export", "export_timeline", "import", "status"];

/// The fields the configuration of the sequence is read from.
pub const CONFIG_FIELDS: &[&str] = &[
    "compression",
    "alpha",
    "bit_depth",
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

/// The fields the import reads.
pub const IMPORT_FIELDS: &[&str] = &["source", "output", "bitrate_kbps", "fps", "denominator"];

/// The name of the list that holds the files the operation wrote.
const WRITTEN_LIST: &str = "written-files.json";

/// The name of the layer that holds the picture of a document.
const PICTURE_LAYER: &str = "Picture";

/// Where the transparency of a written picture comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    /// The transparency of the source, when the source carries one.
    Source,
    /// No transparency at all, so the picture is whole.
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
    /// The way the picture of a document is stored.
    pub compression: Compression,
    /// Where the transparency of a written picture comes from.
    pub alpha: AlphaMode,
    /// The number of bits a sample of a written picture carries.
    pub depth: Depth,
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
    /// Whether a file that this operation wrote may be written again.
    pub overwrite: bool,
    /// The number of threads that write the frames, zero for every core.
    pub workers: usize,
    /// Whether the run is uncapped.
    pub yolo: bool,
    /// The bit rate of the movie the import writes.
    pub bitrate_kbps: u32,
}

impl Default for SequenceConfig {
    fn default() -> Self {
        SequenceConfig {
            compression: Compression::Rle,
            alpha: AlphaMode::Source,
            depth: Depth::Eight,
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
            bitrate_kbps: 8000,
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
        "import" => {
            let mut all = vec!["action"];
            all.extend_from_slice(IMPORT_FIELDS);
            all
        }
        "status" => {
            let mut all = vec!["action"];
            all.extend_from_slice(CONFIG_FIELDS);
            // The status answers with the bit rate of the movie the import
            // writes, so it reads the setting that carries it rather than
            // reporting the default under a saved value.
            all.push("bitrate_kbps");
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
    if let Some(value) = fields.get("compression") {
        let name = value
            .as_str()
            .ok_or("compression must name the way the picture is stored")?;
        config.compression = Compression::from_name(name).ok_or_else(|| {
            format!("compression {name} is not a way to store a picture; use one of {}", Compression::names().join(", "))
        })?;
    }
    if let Some(value) = fields.get("alpha") {
        let name = value
            .as_str()
            .ok_or("alpha must name where the transparency comes from")?;
        config.alpha = AlphaMode::from_name(name)
            .ok_or_else(|| format!("alpha {name} is not an alpha mode; use source or opaque"))?;
    }
    if let Some(value) = fields.get("bit_depth") {
        let bits = value
            .as_u64()
            .ok_or("bit_depth must be the number of bits a sample carries")?;
        if bits > u16::MAX as u64 {
            return Err(format!("bit_depth {bits} is not a bit depth"));
        }
        config.depth = Depth::from_bits(bits as u16).ok_or_else(|| {
            format!("bit_depth {bits} is not a bit depth; use 8 or 16")
        })?;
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
            _ => return Err("frame_end must be the number of the last frame of the sequence".into()),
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
            return Err(format!("digits {digits} is larger than the file name can carry"));
        }
        config.digits = digits as u32;
    }
    if let Some(value) = fields.get("overwrite") {
        config.overwrite = value
            .as_bool()
            .ok_or("overwrite must say whether a file this operation wrote may be written again")?;
    }
    if let Some(value) = fields.get("workers") {
        let workers = value
            .as_u64()
            .ok_or("workers must be the number of threads that write the frames")?;
        if workers > usize::MAX as u64 {
            return Err(format!("workers {workers} is larger than this machine can hold"));
        }
        config.workers = workers as usize;
    }
    if let Some(value) = fields.get("yolo") {
        config.yolo = value.as_bool().ok_or("yolo must say whether the run is uncapped")?;
    }
    if let Some(value) = fields.get("bitrate_kbps") {
        let bitrate = value
            .as_u64()
            .ok_or("bitrate_kbps must be the bit rate of the written movie")?;
        if bitrate == 0 {
            return Err("bitrate_kbps must be greater than zero".to_owned());
        }
        if bitrate > u32::MAX as u64 {
            return Err(format!("bitrate_kbps {bitrate} is larger than the rate can carry"));
        }
        config.bitrate_kbps = bitrate as u32;
    }
    check_prefix(&config.prefix)?;
    Ok(config)
}

/// The file name one frame of the sequence is written under.
pub fn frame_file_name(prefix: &str, number: u64, digits: u32) -> String {
    format!("{prefix}{number:0width$}.psd", width = digits as usize)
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

/// One picture of a source, ready to be written.
#[derive(Clone, Debug)]
struct Picture {
    /// The width of the picture.
    width: u32,
    /// The height of the picture.
    height: u32,
    /// The colour of the picture, red, green and blue, row after row.
    rgb: Vec<u8>,
    /// The transparency of the picture, when it has one.
    alpha: Option<Vec<u8>>,
}

/// The digest of the bytes of a file.
fn digest_of(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let mut text = String::with_capacity(64);
    for byte in hasher.finalize() {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

/// One file the operation wrote, with the digest it had when it was written.
#[derive(Clone, Debug)]
struct WrittenFile {
    /// The number of bytes the file holds.
    size: u64,
    /// The digest of the bytes of the file.
    digest: String,
}

/// The files the operation wrote, kept beside them in the output folder.
#[derive(Clone, Debug, Default)]
struct WrittenList {
    /// The files, named by their name in the output folder.
    files: BTreeMap<String, WrittenFile>,
}

impl WrittenList {
    /// Reads the list from the output folder.
    ///
    /// A folder that holds no list yet holds no files this operation wrote.
    /// A file that is there but is not a list is never written over.
    fn read(output: &Path) -> Result<WrittenList, String> {
        let path = output.join(WRITTEN_LIST);
        if !path.exists() {
            return Ok(WrittenList::default());
        }
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| format!("{} is not a list of written files: {e}", path.display()))?;
        let mut list = WrittenList::default();
        if let Some(files) = value.get("files").and_then(Value::as_object) {
            for (name, entry) in files {
                let size = entry
                    .get("size")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| format!("{} names a file without a size", path.display()))?;
                let digest = entry
                    .get("digest")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("{} names a file without a digest", path.display()))?;
                list.files.insert(
                    name.clone(),
                    WrittenFile {
                        size,
                        digest: digest.to_owned(),
                    },
                );
            }
            return Ok(list);
        }
        Err(format!(
            "{} is already there and is not the list of files this operation wrote; the export refuses to write over it",
            path.display()
        ))
    }

    /// Writes the list into the output folder.
    fn write(&self, output: &Path) -> Result<(), String> {
        let mut files = serde_json::Map::new();
        for (name, entry) in &self.files {
            files.insert(
                name.clone(),
                json!({ "size": entry.size, "digest": entry.digest }),
            );
        }
        let value = json!({ "files": files });
        let text = serde_json::to_string_pretty(&value)
            .map_err(|e| format!("writing the list of written files: {e}"))?;
        let path = output.join(WRITTEN_LIST);
        fs::write(&path, text).map_err(|e| format!("writing {}: {e}", path.display()))
    }

    /// Whether the file of the given name may be written again.
    ///
    /// A file that is not there may always be written. A file that is there
    /// may only be written again when this operation wrote it and the file
    /// still holds the bytes that were written, so a file that was changed
    /// by somebody else is never lost.
    fn may_write(&self, output: &Path, name: &str, overwrite: bool) -> Result<bool, String> {
        let path = output.join(name);
        if !path.exists() {
            return Ok(true);
        }
        if !overwrite {
            return Ok(false);
        }
        let Some(entry) = self.files.get(name) else {
            return Ok(false);
        };
        let size = fs::metadata(&path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?
            .len();
        if size != entry.size {
            return Ok(false);
        }
        let bytes = fs::read(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        Ok(digest_of(&bytes) == entry.digest)
    }
}

/// The samples of a picture at the given depth, red, green and blue, and the
/// transparency when the picture has one.
fn samples_of(picture: &Picture, depth: Depth) -> (Vec<u16>, Vec<u16>, Vec<u16>, Option<Vec<u16>>) {
    let pixels = picture.width as usize * picture.height as usize;
    let mut red = Vec::with_capacity(pixels);
    let mut green = Vec::with_capacity(pixels);
    let mut blue = Vec::with_capacity(pixels);
    for pixel in 0..pixels {
        red.push(sample_at_depth(picture.rgb[pixel * 3], depth));
        green.push(sample_at_depth(picture.rgb[pixel * 3 + 1], depth));
        blue.push(sample_at_depth(picture.rgb[pixel * 3 + 2], depth));
    }
    let alpha = picture.alpha.as_ref().map(|plane| {
        plane
            .iter()
            .map(|sample| sample_at_depth(*sample, depth))
            .collect()
    });
    (red, green, blue, alpha)
}

/// One sample of a picture at the given depth.
fn sample_at_depth(sample: u8, depth: Depth) -> u16 {
    match depth {
        Depth::Eight => u16::from(sample),
        Depth::Sixteen => u16::from(sample) * 257,
    }
}

/// The eight bit sample of a sixteen bit one.
fn to_byte(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

/// The layer that holds a picture of a document.
fn layer_of(name: &str, picture: &Picture, depth: Depth, alpha: AlphaMode) -> psd::Layer {
    let (red, green, blue, transparency) = samples_of(picture, depth);
    let mut channels = vec![
        psd::LayerChannel {
            id: psd::CHANNEL_RED,
            width: picture.width,
            height: picture.height,
            samples: red,
        },
        psd::LayerChannel {
            id: psd::CHANNEL_GREEN,
            width: picture.width,
            height: picture.height,
            samples: green,
        },
        psd::LayerChannel {
            id: psd::CHANNEL_BLUE,
            width: picture.width,
            height: picture.height,
            samples: blue,
        },
    ];
    if alpha == AlphaMode::Source {
        if let Some(transparency) = transparency {
            channels.push(psd::LayerChannel {
                id: psd::CHANNEL_TRANSPARENCY,
                width: picture.width,
                height: picture.height,
                samples: transparency,
            });
        }
    }
    psd::Layer {
        name: name.to_owned(),
        top: 0,
        left: 0,
        bottom: picture.height as i32,
        right: picture.width as i32,
        opacity: 255,
        blend: "norm".to_owned(),
        channels,
    }
}

/// The document that holds the given layers and the given composite picture.
fn document_of(
    width: u32,
    height: u32,
    depth: Depth,
    layers: Vec<psd::Layer>,
    composite: &Picture,
    alpha: AlphaMode,
) -> psd::Document {
    let (red, green, blue, transparency) = samples_of(composite, depth);
    let mut planes = vec![
        psd::Plane::new(red),
        psd::Plane::new(green),
        psd::Plane::new(blue),
    ];
    if alpha == AlphaMode::Source {
        if let Some(transparency) = transparency {
            planes.push(psd::Plane::new(transparency));
        }
    }
    psd::Document {
        width,
        height,
        depth,
        color_mode: psd::ColorMode::Rgb,
        layers,
        composite: planes,
    }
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
        let reader = PrecisionVideoReader::open(path, 8)
            .map_err(|e| format!("{}: {e}", path.display()))?;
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
    fn frame(&mut self, index: usize) -> Result<Picture, String> {
        let frame = self
            .reader
            .load_frame(index)
            .map_err(|e| format!("picture {index}: {e}"))?;
        let (rgb, alpha) = match frame {
            PrecisionFrame::Rgb16(picture) => {
                let rgb = picture.to_rgb24();
                let alpha = picture
                    .alpha()
                    .map(|plane| plane.iter().map(|sample| to_byte(*sample)).collect());
                (rgb, alpha)
            }
            PrecisionFrame::Yuv(picture) => {
                let rgb = picture.to_rgb24();
                let alpha = picture
                    .alpha()
                    .map(|plane| plane.iter().map(|sample| to_byte(*sample)).collect());
                (rgb, alpha)
            }
        };
        Ok(Picture {
            width: self.width as u32,
            height: self.height as u32,
            rgb,
            alpha,
        })
    }
}

/// The frame of a source that a frame of the sequence falls on.
fn source_frame_for(sequence: u64, sequence_rate: (u32, u32), source_rate: (u32, u32)) -> u64 {
    let numerator = sequence as u128
        * u128::from(sequence_rate.1)
        * u128::from(source_rate.0);
    let denominator = u128::from(sequence_rate.0) * u128::from(source_rate.1);
    (numerator / denominator) as u64
}

/// The number of frames of the sequence that a source of the given length holds.
fn frames_in_source(source_frames: u64, source_rate: (u32, u32), sequence_rate: (u32, u32)) -> u64 {
    let numerator = source_frames as u128
        * u128::from(source_rate.1)
        * u128::from(sequence_rate.0);
    let denominator = u128::from(sequence_rate.0) * u128::from(source_rate.1);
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

/// One frame of the sequence, on its way to a file.
struct Frame {
    /// The place of the frame in the sequence.
    index: u64,
    /// The number the file carries.
    number: u64,
    /// The layers of the document of the frame.
    layers: Vec<psd::Layer>,
    /// The flattened picture of the document of the frame.
    composite: Picture,
}

/// The outcome of writing the sequence.
struct Written {
    /// The number of frames that were written.
    frames: u64,
    /// The number of bytes that were written.
    bytes: u64,
    /// The names of the files that were written, in the order they were written.
    files: Vec<String>,
    /// The names of the files that were not written.
    skipped: Vec<String>,
}

/// Writes the frames of the sequence into the output folder.
///
/// The frames are read one at a time and written by a bounded pool of
/// threads, so the work spreads over the cores of the machine without the
/// whole sequence being held in memory.
fn write_sequence(
    output: &Path,
    config: &SequenceConfig,
    mut frames: impl FnMut(u64) -> Result<Frame, String>,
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
    let list = WrittenList::read(output)?;
    let workers = worker_count(config).max(1).min(count.max(1) as usize);
    let (sender, receiver) = mpsc::sync_channel::<Frame>(workers * 2);
    let receiver = Mutex::new(receiver);
    let failed = AtomicBool::new(false);
    let written = Mutex::new(Vec::with_capacity(count as usize));
    let skipped = Mutex::new(Vec::new());
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let failure = &failure;
    thread::scope(|scope| {
        for _ in 0..workers {
            let receiver = &receiver;
            let failed = &failed;
            let written = &written;
            let skipped = &skipped;
            let list = &list;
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
                match write_frame(output, config, list, &frame) {
                    Ok(Some((name, bytes, digest))) => {
                        let mut held = written.lock().expect("the written list is not poisoned");
                        held.push((frame.index, name, bytes, digest));
                    }
                    Ok(None) => {
                        let name = frame_file_name(&config.prefix, frame.number, config.digits);
                        let mut held = skipped.lock().expect("the skipped list is not poisoned");
                        held.push(name);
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
            let frame = match frames(config.frame_start + index) {
                Ok(frame) => frame,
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
                layers: frame.layers,
                composite: frame.composite,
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
    let mut held = written.lock().expect("the written list is not poisoned").clone();
    held.sort_by_key(|(index, _, _, _)| *index);
    let mut files = Vec::with_capacity(held.len());
    let mut bytes = 0u64;
    let mut updated = list.clone();
    for (_, name, size, digest) in &held {
        files.push(name.clone());
        bytes += *size;
        updated.files.insert(
            name.clone(),
            WrittenFile {
                size: *size,
                digest: digest.clone(),
            },
        );
    }
    if held.is_empty() {
        let mut skipped = skipped.lock().expect("the skipped list is not poisoned").clone();
        skipped.sort();
        return Err(format!(
            "no frame was written; {} files were not written: {}",
            skipped.len(),
            skipped.join(", ")
        ));
    }
    // The list of the files that were written is kept beside them, so a later
    // run knows which files it may write again.
    updated.files.retain(|name, _| output.join(name).exists());
    updated.write(output)?;
    files.push(WRITTEN_LIST.to_owned());
    let mut skipped = skipped.lock().expect("the skipped list is not poisoned").clone();
    skipped.sort();
    Ok(Written {
        frames: held.len() as u64,
        bytes,
        files,
        skipped,
    })
}

/// Writes one frame of the sequence into the output folder.
///
/// The answer is the name of the file, the number of bytes it holds and the
/// digest of those bytes, or nothing when the file was not written because a
/// file that this operation did not write is already there.
fn write_frame(
    output: &Path,
    config: &SequenceConfig,
    list: &WrittenList,
    frame: &Frame,
) -> Result<Option<(String, u64, String)>, String> {
    let name = frame_file_name(&config.prefix, frame.number, config.digits);
    if name.len() > 255 {
        return Err(format!(
            "the file name {name} is longer than a file system accepts"
        ));
    }
    let path = output.join(&name);
    if !list.may_write(output, &name, config.overwrite)? {
        return Ok(None);
    }
    let document = document_of(
        frame.composite.width,
        frame.composite.height,
        config.depth,
        frame.layers.clone(),
        &frame.composite,
        config.alpha,
    );
    let bytes = psd::encode(&document, config.compression)
        .map_err(|e| format!("writing {name}: {e}"))?;
    fs::write(&path, &bytes).map_err(|e| format!("writing {name}: {e}"))?;
    let digest = digest_of(&bytes);
    Ok(Some((name, bytes.len() as u64, digest)))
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

/// The clips of the picture tracks that stand at the given time, in the order
/// the tracks are written.
fn clips_at(timeline: &Timeline, time: Rational) -> Vec<(String, Rational)> {
    let mut clips = Vec::new();
    for track in &timeline.tracks {
        if track.kind != TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            if time < clip.timeline_in || time >= clip.timeline_out() {
                continue;
            }
            let source_time = clip.source_in + (time - clip.timeline_in);
            clips.push((clip.reel.clone(), source_time));
        }
    }
    clips
}

/// Writes the frames of a source into the output folder.
fn export_source(
    config: &SequenceConfig,
    source: &Path,
    output: &Path,
) -> Result<Value, String> {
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
    let has_alpha = reader.has_alpha;
    let written = write_sequence(
        output,
        config,
        |index| {
            let source_index = source_frame_for(index, sequence_rate, source_rate);
            let picture = reader.frame(source_index as usize)?;
            let layer = layer_of(PICTURE_LAYER, &picture, config.depth, config.alpha);
            Ok(Frame {
                index: 0,
                number: 0,
                layers: vec![layer],
                composite: picture,
            })
        },
        count,
    )?;
    Ok(json!({
        "operation": "psd_sequence",
        "action": "export",
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "frames": written.frames,
        "files_written": written.files.len(),
        "written_files": written.files,
        "files_skipped": written.skipped.len(),
        "skipped_files": written.skipped,
        "bytes": written.bytes,
        "width": reader.width,
        "height": reader.height,
        "bit_depth": config.depth.bits(),
        "compression": config.compression.name(),
        "alpha": config.alpha.name(),
        "layers": 1,
        "source_has_alpha": has_alpha,
        "fps": format!("{}/{}", sequence_rate.0, sequence_rate.1),
        "source_fps": format!("{}/{}", source_rate.0, source_rate.1),
        "frame_start": first,
        "frame_end": last,
        "prefix": config.prefix,
        "start_number": config.start_number,
        "digits": config.digits,
        "first_file": frame_file_name(&config.prefix, config.start_number, config.digits),
        "last_file": frame_file_name(
            &config.prefix,
            config.start_number + written.frames - 1,
            config.digits,
        ),
        "workers": worker_count(config),
        "yolo": config.yolo,
    }))
}

/// Writes the frames of a timeline into the output folder.
///
/// Every reel that stands at a frame of the timeline becomes a layer of the
/// document of that frame, so the layers of the document are the reels of the
/// timeline, and the flattened picture of the document is the frame of the
/// timeline as it plays.
fn export_timeline(
    config: &SequenceConfig,
    timeline: &Timeline,
    sources: &BTreeMap<String, PathBuf>,
    output: &Path,
) -> Result<Value, String> {
    let mut readers: BTreeMap<String, Reader> = BTreeMap::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut source_rates: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    for track in &timeline.tracks {
        if track.kind != TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            if readers.contains_key(&clip.reel) {
                continue;
            }
            let path = sources.get(&clip.reel).ok_or_else(|| {
                format!("the reel {} has no source file", clip.reel)
            })?;
            let reader = Reader::open(path)?;
            width = width.max(reader.width as u32);
            height = height.max(reader.height as u32);
            source_rates.insert(clip.reel.clone(), reader.fps);
            readers.insert(clip.reel.clone(), reader);
        }
    }
    if readers.is_empty() {
        return Err("the timeline holds no picture on a picture track".to_owned());
    }
    let sequence_rate = if config.fps_num == 0 {
        (timeline.frame_rate.num() as u32, timeline.frame_rate.den() as u32)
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
        |index| {
            let time = Rational::new(
                ((index as i64) * i64::from(sequence_rate.1)) as i64,
                sequence_rate.0 as i64,
            );
            let mut layers = Vec::new();
            let mut composite: Option<Picture> = None;
            for (reel, source_time) in clips_at(timeline, time) {
                let rate = *source_rates
                    .get(&reel)
                    .ok_or_else(|| format!("the reel {reel} has no source"))?;
                let reader = readers
                    .get_mut(&reel)
                    .ok_or_else(|| format!("the reel {reel} has no source"))?;
                let index = (source_time.to_f64() * f64::from(rate.0) / f64::from(rate.1))
                    .floor()
                    .max(0.0) as usize;
                let picture = reader.frame(index)?;
                layers.push(layer_of(&reel, &picture, config.depth, config.alpha));
                if composite.is_none() {
                    composite = Some(picture);
                }
            }
            // A hole in the timeline is a whole transparent picture, the way
            // the edit list reads.
            let composite = composite.unwrap_or_else(|| Picture {
                width,
                height,
                rgb: vec![0u8; width as usize * height as usize * 3],
                alpha: Some(vec![0u8; width as usize * height as usize]),
            });
            Ok(Frame {
                index: 0,
                number: 0,
                layers,
                composite,
            })
        },
        count,
    )?;
    Ok(json!({
        "operation": "psd_sequence",
        "action": "export_timeline",
        "timeline": timeline.title,
        "output": output.to_string_lossy(),
        "frames": written.frames,
        "files_written": written.files.len(),
        "written_files": written.files,
        "files_skipped": written.skipped.len(),
        "skipped_files": written.skipped,
        "bytes": written.bytes,
        "width": width,
        "height": height,
        "bit_depth": config.depth.bits(),
        "compression": config.compression.name(),
        "alpha": config.alpha.name(),
        "fps": format!("{}/{}", sequence_rate.0, sequence_rate.1),
        "frame_start": first,
        "frame_end": last,
        "prefix": config.prefix,
        "start_number": config.start_number,
        "digits": config.digits,
        "first_file": frame_file_name(&config.prefix, config.start_number, config.digits),
        "last_file": frame_file_name(
            &config.prefix,
            config.start_number + written.frames - 1,
            config.digits,
        ),
        "workers": worker_count(config),
        "yolo": config.yolo,
    }))
}

/// The documents of a folder, in the order the frames of the movie run in.
fn documents_of(source: &Path) -> Result<Vec<PathBuf>, String> {
    if source.is_file() {
        return Ok(vec![source.to_path_buf()]);
    }
    if !source.is_dir() {
        return Err(format!("{} is neither a file nor a folder", source.display()));
    }
    let entries = fs::read_dir(source)
        .map_err(|e| format!("reading {}: {e}", source.display()))?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("reading {}: {e}", source.display()))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_document = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("psd"));
        if is_document {
            files.push(path);
        }
    }
    files.sort_by_key(|path| {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_lowercase();
        let digits: String = name
            .chars()
            .rev()
            .take_while(|character| character.is_ascii_digit())
            .collect();
        let number = digits.chars().rev().collect::<String>().parse::<u64>().unwrap_or(0);
        (number, name)
    });
    if files.is_empty() {
        return Err(format!(
            "{} holds no document of this format",
            source.display()
        ));
    }
    Ok(files)
}

/// The picture of a document, as the colour of a movie frame.
fn picture_of(document: &psd::Document, name: &str) -> Result<(Picture, bool), String> {
    if document.composite.len() < 3 {
        return Err(format!(
            "{name} carries {} channels, which is not a picture",
            document.composite.len()
        ));
    }
    let pixels = document.width as usize * document.height as usize;
    let red = &document.composite[0].samples;
    let green = &document.composite[1].samples;
    let blue = &document.composite[2].samples;
    if red.len() != pixels || green.len() != pixels || blue.len() != pixels {
        return Err(format!("{name} carries a picture of a different size"));
    }
    let mut rgb = Vec::with_capacity(pixels * 3);
    for pixel in 0..pixels {
        rgb.push(byte_of(red[pixel], document.depth));
        rgb.push(byte_of(green[pixel], document.depth));
        rgb.push(byte_of(blue[pixel], document.depth));
    }
    let transparency = document.composite_alpha();
    let carries = transparency.is_some();
    let alpha = transparency.map(|plane| {
        plane
            .samples
            .iter()
            .map(|sample| byte_of(*sample, document.depth))
            .collect()
    });
    Ok((
        Picture {
            width: document.width,
            height: document.height,
            rgb,
            alpha,
        },
        carries,
    ))
}

/// One sample of a document as a byte.
fn byte_of(sample: u16, depth: Depth) -> u8 {
    match depth {
        Depth::Eight => sample as u8,
        Depth::Sixteen => (sample >> 8) as u8,
    }
}

/// Reads a folder of documents, or one document, back into a source movie.
fn import_sequence(
    config: &SequenceConfig,
    source: &Path,
    output: &Path,
) -> Result<Value, String> {
    let files = documents_of(source)?;
    if output.exists() {
        return Err(format!(
            "{} is already there; the import refuses to write over it",
            output.display()
        ));
    }
    let rate = if config.fps_num == 0 {
        (25, 1)
    } else {
        config.rate()
    };
    let mut frames: Vec<Vec<u8>> = Vec::with_capacity(files.len());
    let mut width = 0usize;
    let mut height = 0usize;
    let mut carries_alpha = false;
    let mut read = Vec::with_capacity(files.len());
    for path in &files {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_owned();
        let bytes = fs::read(path).map_err(|e| format!("reading {name}: {e}"))?;
        let document =
            psd::decode(&bytes).map_err(|e| format!("reading {name}: {e}"))?;
        let (picture, carries) = picture_of(&document, &name)?;
        if frames.is_empty() {
            width = picture.width as usize;
            height = picture.height as usize;
        } else if picture.width as usize != width || picture.height as usize != height {
            return Err(format!(
                "{name} carries a picture of {} by {} pixels where the first document carries {width} by {height}",
                picture.width, picture.height
            ));
        }
        carries_alpha = carries_alpha || carries;
        frames.push(picture.rgb);
        read.push(name);
    }
    // The movie writer takes pictures of an even size of at least sixteen
    // pixels, so a document of another size is refused before anything is
    // written.
    if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!(
            "the documents carry pictures of {width} by {height} pixels; the movie writer needs an even size of at least sixteen pixels"
        ));
    }
    let clip = Clip {
        width,
        height,
        fps: rate,
        frames,
        audio: Vec::new(),
    };
    crate::footage::write(output, &clip, config.bitrate_kbps)
        .map_err(|e| format!("writing {}: {e}", output.display()))?;
    let bytes = fs::metadata(output)
        .map_err(|e| format!("reading {}: {e}", output.display()))?
        .len();
    Ok(json!({
        "operation": "psd_sequence",
        "action": "import",
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "frames": read.len(),
        "files_read": read,
        "files_written": 1,
        "written_files": [output
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()],
        "files_skipped": 0,
        "skipped_files": Vec::<String>::new(),
        "bytes": bytes,
        "width": width,
        "height": height,
        "fps": format!("{}/{}", rate.0, rate.1),
        "bitrate_kbps": config.bitrate_kbps,
        "alpha": if carries_alpha { "dropped" } else { "none" },
    }))
}

/// The answer of the status action.
fn status(config: &SequenceConfig) -> Value {
    json!({
        "operation": "psd_sequence",
        "action": "status",
        "compression": config.compression.name(),
        "compressions": Compression::names(),
        "alpha": config.alpha.name(),
        "bit_depth": config.depth.bits(),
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
        "bitrate_kbps": config.bitrate_kbps,
        "written_list": WRITTEN_LIST,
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
        "import" => {
            let source = fields
                .get("source")
                .and_then(Value::as_str)
                .ok_or("the import needs the folder it reads the documents from")?;
            let output = fields
                .get("output")
                .and_then(Value::as_str)
                .ok_or("the import needs the movie it writes")?;
            import_sequence(&config, Path::new(source), Path::new(output))
        }
        other => Err(format!("unknown action {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of a colour that changes from pixel to pixel.
    fn picture(width: u32, height: u32) -> Picture {
        let pixels = width as usize * height as usize;
        Picture {
            width,
            height,
            rgb: (0..pixels * 3).map(|index| (index % 251) as u8).collect(),
            alpha: Some((0..pixels).map(|index| (index % 256) as u8).collect()),
        }
    }

    #[test]
    fn the_frame_number_is_padded_to_the_chosen_width() {
        assert_eq!(frame_file_name("frame", 1, 4), "frame0001.psd");
        assert_eq!(frame_file_name("shot-", 42, 3), "shot-042.psd");
        assert_eq!(frame_file_name("", 7, 1), "7.psd");
    }

    #[test]
    fn a_prefix_with_a_path_separator_is_refused() {
        let mut fields = Map::new();
        fields.insert("prefix".into(), json!("a/b"));
        let error = config_from_request(&fields).expect_err("the prefix is refused");
        assert!(error.contains("path separator"), "the refusal names the reason: {error}");
    }

    #[test]
    fn a_bad_compression_is_refused() {
        let mut fields = Map::new();
        fields.insert("compression".into(), json!("rot13"));
        let error = config_from_request(&fields).expect_err("the compression is refused");
        assert!(error.contains("compression rot13"), "the refusal names it: {error}");
    }

    #[test]
    fn a_bad_bit_depth_is_refused() {
        let mut fields = Map::new();
        fields.insert("bit_depth".into(), json!(24));
        let error = config_from_request(&fields).expect_err("the depth is refused");
        assert!(error.contains("bit_depth 24"), "the refusal names the depth: {error}");
    }

    #[test]
    fn the_configuration_is_read_from_the_request() {
        let mut fields = Map::new();
        fields.insert("compression".into(), json!("zip"));
        fields.insert("alpha".into(), json!("opaque"));
        fields.insert("bit_depth".into(), json!(16));
        fields.insert("frame_start".into(), json!(4));
        fields.insert("frame_end".into(), json!(9));
        fields.insert("digits".into(), json!(3));
        let config = config_from_request(&fields).expect("the request is read");
        assert_eq!(config.compression, Compression::Zip);
        assert_eq!(config.alpha, AlphaMode::Opaque);
        assert_eq!(config.depth, Depth::Sixteen);
        assert_eq!(config.frame_start, 4);
        assert_eq!(config.frame_end, Some(9));
        assert_eq!(config.digits, 3);
    }

    #[test]
    fn a_field_the_action_does_not_read_is_refused() {
        let request = json!({ "action": "import", "prefix": "frame" });
        let error = operation(&request).expect_err("the field is refused");
        assert!(error.contains("does not read the field prefix"), "{error}");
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
    fn the_sequence_frames_are_mapped_onto_the_source_frames() {
        assert_eq!(source_frame_for(0, (50, 1), (25, 1)), 0);
        assert_eq!(source_frame_for(1, (50, 1), (25, 1)), 0);
        assert_eq!(source_frame_for(2, (50, 1), (25, 1)), 1);
        assert_eq!(source_frame_for(3, (50, 1), (25, 1)), 1);
        assert_eq!(source_frame_for(5, (24, 1), (24, 1)), 5);
    }

    #[test]
    fn a_frame_range_past_the_source_is_refused() {
        let mut config = SequenceConfig::default();
        config.frame_end = Some(20);
        let error = frame_range(&config, 10).expect_err("the range is refused");
        assert!(
            error.contains("reaches past the 10 frames the source holds"),
            "the refusal counts: {error}"
        );
    }

    #[test]
    fn a_document_carries_the_layers_and_the_transparency() {
        let picture = picture(4, 3);
        let layer = layer_of(PICTURE_LAYER, &picture, Depth::Eight, AlphaMode::Source);
        assert_eq!(layer.channels.len(), 4);
        assert_eq!(layer.channels[3].id, psd::CHANNEL_TRANSPARENCY);
        let document = document_of(4, 3, Depth::Eight, vec![layer], &picture, AlphaMode::Source);
        assert_eq!(document.composite.len(), 4);
        let bytes = psd::encode(&document, Compression::Rle).expect("the document is written");
        let back = psd::decode(&bytes).expect("the document is read");
        assert_eq!(back.layer_names(), vec![PICTURE_LAYER]);
        let alpha: Vec<u16> = picture
            .alpha
            .expect("the alpha")
            .into_iter()
            .map(u16::from)
            .collect();
        assert_eq!(back.composite[3].samples, alpha);
    }

    #[test]
    fn an_opaque_document_carries_no_transparency() {
        let picture = picture(4, 3);
        let layer = layer_of(PICTURE_LAYER, &picture, Depth::Eight, AlphaMode::Opaque);
        assert_eq!(layer.channels.len(), 3);
        let document = document_of(4, 3, Depth::Eight, vec![layer], &picture, AlphaMode::Opaque);
        assert_eq!(document.composite.len(), 3);
    }
}
