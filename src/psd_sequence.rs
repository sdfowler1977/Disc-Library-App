//!
//! The module writes layered raster documents, one file per frame, from a
//! decoded source or from an edit list, and reads a folder of such documents
//! back into a source movie. The way the picture of a document is stored, the
//! colour mode, the transparency, the depth of the samples, the frame range,
//! the frame rate, the reader cache, the in-flight queue depth, and the file
//! naming are all chosen by the caller, and every choice is checked before a
//! file is written.
//!
//! A document keeps the layers of the picture it was written from and the
//! transparency of that picture, so the frames that are handed to a layered
//! editor carry the layers and the transparency of the source. On import,
//! every supported colour mode and sample depth is decoded at full 16-bit
//! precision; callers choose either lossless 16-bit ARGB (`b64a`, default)
//! preserving 16-bit precision and alpha end to end, or bitrate-controlled
//! H.264 (`h264`) honoring `bitrate_kbps`.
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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::thread;

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use disc_library::psd::{self, ColorMode, Compression, Depth};
use disc_library::timeline_edl::{Rational, Timeline, TrackKind};

use crate::footage::{probe_precision_header, PrecisionFrame, PrecisionVideoReader};
use crate::media_pipeline::{
    color,
    h264::{H264EncoderConfig, RealH264Encoder},
    mp4::{Mp4Brand, Mp4Writer},
    types::MediaTags,
};
use crate::memory_budget::{
    self, reserve_host_memory, HostMemoryLease, MemoryCapacity, ResourceMode, UNBOUNDED_CEILING,
};

static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Default reader frame-cache capacities for Standard and Performance modes.
/// Automatic YOLO mode scales from measured available host memory with no
/// fixed software cap.
const STANDARD_READ_CACHE_FRAMES: usize = 4;
const PERFORMANCE_READ_CACHE_FRAMES: usize = 8;

/// The actions the operation accepts.
pub const ACTIONS: &[&str] = &["export", "export_timeline", "import", "status"];

/// The fields the configuration of the sequence is read from.
pub const CONFIG_FIELDS: &[&str] = &[
    "compression",
    "color_mode",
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
    "read_cache_frames",
    "queue_depth",
    "yolo",
];

/// The fields the source export reads.
pub const SOURCE_FIELDS: &[&str] = &["source", "output"];

/// The fields the timeline export reads.
pub const TIMELINE_FIELDS: &[&str] = &["timeline", "timeline_text", "sources", "source", "output"];

/// The fields the import reads.
pub const IMPORT_FIELDS: &[&str] = &[
    "source",
    "output",
    "codec",
    "bitrate_kbps",
    "fps",
    "denominator",
    "yolo",
];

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

/// The video encoding written by the import action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportCodec {
    /// Lossless 16-bit ARGB (`b64a`) preserving 16-bit precision and alpha.
    Lossless,
    /// Bitrate-controlled H.264 (`avc1`) honoring `bitrate_kbps`.
    H264,
}

impl ImportCodec {
    /// The import codec that carries the given name.
    pub fn from_name(name: &str) -> Option<ImportCodec> {
        match name.trim().to_ascii_lowercase().as_str() {
            "lossless" | "b64a" => Some(ImportCodec::Lossless),
            "h264" | "avc1" | "h.264" => Some(ImportCodec::H264),
            _ => None,
        }
    }

    /// The canonical name of this import codec.
    pub fn name(self) -> &'static str {
        match self {
            ImportCodec::Lossless => "lossless",
            ImportCodec::H264 => "h264",
        }
    }

    /// All canonical import codec names.
    pub fn names() -> &'static [&'static str] {
        &["lossless", "h264"]
    }
}

/// The settings that shape the written sequence.
#[derive(Clone, Debug)]
pub struct SequenceConfig {
    /// The way the picture of a document is stored.
    pub compression: Compression,
    /// The colour mode of a written document.
    pub color_mode: ColorMode,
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
    /// Reader frame-cache capacity (`0` = automatic per active resource mode).
    pub read_cache_frames: usize,
    /// In-flight export frame queue depth (`0` = automatic per active resource
    /// mode; uncapped in YOLO mode).
    pub queue_depth: usize,
    /// Whether the run is uncapped.
    pub yolo: bool,
    /// The video encoding written by the import action (`lossless` or `h264`).
    pub import_codec: ImportCodec,
    /// Whether `codec` was explicitly provided in the request or user settings.
    pub import_codec_explicit: bool,
    /// The target bit rate in kilobits per second for bitrate-controlled import.
    pub bitrate_kbps: u32,
    /// Whether `bitrate_kbps` was explicitly provided in the request or user settings.
    pub bitrate_explicit: bool,
}

impl Default for SequenceConfig {
    fn default() -> Self {
        SequenceConfig {
            compression: Compression::Rle,
            color_mode: ColorMode::Rgb,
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
            read_cache_frames: 0,
            queue_depth: 0,
            yolo: false,
            import_codec: ImportCodec::Lossless,
            import_codec_explicit: false,
            bitrate_kbps: 8000,
            bitrate_explicit: false,
        }
    }
}

impl SequenceConfig {
    /// The frame rate of the sequence as a numerator and a denominator.
    pub fn rate(&self) -> (u32, u32) {
        (self.fps_num, self.fps_den)
    }

    /// Resolves the active import codec: an explicit `codec` always wins;
    /// when `codec` is omitted and `bitrate_kbps` is explicitly supplied,
    /// bitrate-controlled H.264 is selected so the requested bitrate takes
    /// effect; otherwise the lossless 16-bit ARGB (`b64a`) path is used.
    pub fn effective_import_codec(&self) -> ImportCodec {
        if self.import_codec_explicit {
            self.import_codec
        } else if self.bitrate_explicit {
            ImportCodec::H264
        } else {
            self.import_codec
        }
    }
}

/// Active resource mode for a request (per-request `yolo` flag or shared mode).
fn effective_resource_mode(config: &SequenceConfig) -> ResourceMode {
    if config.yolo {
        ResourceMode::Yolo
    } else {
        memory_budget::shared_mode()
    }
}

/// Active host system-memory ceiling in bytes (`UNBOUNDED_CEILING` in YOLO mode
/// or when no finite ceiling applies).
fn active_system_ceiling(config: &SequenceConfig) -> u64 {
    let mode = effective_resource_mode(config);
    if mode.is_yolo() {
        return UNBOUNDED_CEILING;
    }
    let shared = memory_budget::effective_config();
    let policy = shared.to_policy(memory_budget::measure_system());
    policy.system_ceiling()
}

/// Measured available host system memory usable by automatic YOLO caching.
fn yolo_available_memory_bytes(capacity: MemoryCapacity) -> u64 {
    if capacity.system_available > 0 {
        capacity.system_available
    } else {
        capacity.system_total
    }
}

/// Computes effective reader frame-cache capacity for a source.
///
/// - An explicit `read_cache_frames > 0` is always honored.
/// - In YOLO mode with `read_cache_frames == 0`, the software cap is lifted
///   and sized from measured available host memory (up to the source frame count
///   when known, with no fixed 8-frame ceiling).
/// - In Standard and Performance modes with `read_cache_frames == 0`, uses the
///   mode default (`4` / `8`), bounded to fit the active memory ceiling.
fn effective_read_cache_frames(
    config: &SequenceConfig,
    per_frame_bytes: u64,
    frame_count: usize,
) -> usize {
    effective_read_cache_frames_with_capacity(
        config,
        per_frame_bytes,
        frame_count,
        memory_budget::measure_system(),
        active_system_ceiling(config),
    )
}

fn effective_read_cache_frames_with_capacity(
    config: &SequenceConfig,
    per_frame_bytes: u64,
    frame_count: usize,
    capacity: MemoryCapacity,
    ceiling: u64,
) -> usize {
    if config.read_cache_frames > 0 {
        return config.read_cache_frames;
    }
    let mode = effective_resource_mode(config);
    match mode {
        ResourceMode::Yolo => {
            let available = yolo_available_memory_bytes(capacity);
            let frame_bytes = per_frame_bytes.max(1);
            let fit = if available == 0 {
                frame_count.max(PERFORMANCE_READ_CACHE_FRAMES)
            } else {
                usize::try_from(available / frame_bytes).unwrap_or(usize::MAX)
            };
            let target = if frame_count > 0 {
                fit.min(frame_count)
            } else {
                fit
            };
            target.max(2)
        }
        ResourceMode::Performance => {
            let mut cap = PERFORMANCE_READ_CACHE_FRAMES;
            if ceiling != UNBOUNDED_CEILING && per_frame_bytes > 0 {
                let budget_cap = ((ceiling / 2) / per_frame_bytes).max(1) as usize;
                cap = cap.min(budget_cap).max(1);
            }
            cap
        }
        ResourceMode::Standard => {
            let mut cap = STANDARD_READ_CACHE_FRAMES;
            if ceiling != UNBOUNDED_CEILING && per_frame_bytes > 0 {
                let budget_cap = ((ceiling / 2) / per_frame_bytes).max(1) as usize;
                cap = cap.min(budget_cap).max(1);
            }
            cap
        }
    }
}

/// Queue bounding policy for the export worker pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueuePolicy {
    /// Bounded in-flight capacity (in frames).
    Bounded(usize),
    /// Unbounded queue (software queue cap lifted in YOLO mode).
    Unbounded,
}

impl QueuePolicy {
    fn is_uncapped(self) -> bool {
        matches!(self, QueuePolicy::Unbounded)
    }

    fn reported_depth(self) -> Option<usize> {
        match self {
            QueuePolicy::Bounded(n) => Some(n),
            QueuePolicy::Unbounded => None,
        }
    }
}

/// Resolves the export in-flight queue policy from `config`, `workers`, and
/// the active R16 resource mode / memory budget.
fn effective_queue_policy(
    config: &SequenceConfig,
    workers: usize,
    per_frame_bytes: u64,
) -> QueuePolicy {
    effective_queue_policy_with_ceiling(
        config,
        workers,
        per_frame_bytes,
        active_system_ceiling(config),
    )
}

fn effective_queue_policy_with_ceiling(
    config: &SequenceConfig,
    workers: usize,
    per_frame_bytes: u64,
    ceiling: u64,
) -> QueuePolicy {
    if config.queue_depth > 0 {
        return QueuePolicy::Bounded(config.queue_depth);
    }
    let mode = effective_resource_mode(config);
    if mode.is_yolo() {
        return QueuePolicy::Unbounded;
    }
    let base = match mode {
        ResourceMode::Standard => (workers.saturating_mul(2)).max(2),
        ResourceMode::Performance => (workers.saturating_mul(4)).max(4),
        ResourceMode::Yolo => unreachable!(),
    };
    if ceiling != UNBOUNDED_CEILING && per_frame_bytes > 0 {
        let budget_cap = (ceiling / per_frame_bytes).max(1) as usize;
        QueuePolicy::Bounded(base.min(budget_cap).max(1))
    } else {
        QueuePolicy::Bounded(base)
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
            all.push("codec");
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
    let mut explicit_color_mode = false;
    let mut explicit_bit_depth = false;

    if let Some(value) = fields.get("compression") {
        let name = value
            .as_str()
            .ok_or("compression must name the way the picture is stored")?;
        config.compression = Compression::from_name(name).ok_or_else(|| {
            format!(
                "compression {name} is not a way to store a picture; use one of {}",
                Compression::names().join(", ")
            )
        })?;
    }
    if let Some(value) = fields.get("color_mode") {
        let name = value
            .as_str()
            .ok_or("color_mode must name the colour mode of the document")?;
        config.color_mode = ColorMode::from_name(name).ok_or_else(|| {
            format!(
                "color_mode {name} is not a colour mode; use one of {}",
                ColorMode::names().join(", ")
            )
        })?;
        explicit_color_mode = true;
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
        config.depth = Depth::from_bits(bits as u16)
            .ok_or_else(|| format!("bit_depth {bits} is not a bit depth; use 1, 8, 16, or 32"))?;
        explicit_bit_depth = true;
    }
    // Automatically pair Bitmap <-> 1-bit when only one of the pair is specified.
    if explicit_color_mode && !explicit_bit_depth && config.color_mode == ColorMode::Bitmap {
        config.depth = Depth::One;
    } else if explicit_bit_depth && !explicit_color_mode && config.depth == Depth::One {
        config.color_mode = ColorMode::Bitmap;
    }
    config.color_mode.validate_depth(config.depth)?;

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
        config.overwrite = value
            .as_bool()
            .ok_or("overwrite must say whether a file this operation wrote may be written again")?;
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
    if let Some(value) = fields.get("read_cache_frames") {
        let cache = value
            .as_u64()
            .ok_or("read_cache_frames must be the reader frame-cache capacity")?;
        if cache > usize::MAX as u64 {
            return Err(format!(
                "read_cache_frames {cache} is larger than this machine can hold"
            ));
        }
        config.read_cache_frames = cache as usize;
    }
    if let Some(value) = fields.get("queue_depth") {
        let depth = value
            .as_u64()
            .ok_or("queue_depth must be the in-flight frame queue depth")?;
        if depth > usize::MAX as u64 {
            return Err(format!(
                "queue_depth {depth} is larger than this machine can hold"
            ));
        }
        config.queue_depth = depth as usize;
    }
    if let Some(value) = fields.get("yolo") {
        config.yolo = value
            .as_bool()
            .ok_or("yolo must say whether the run is uncapped")?;
    }
    if let Some(value) = fields.get("codec") {
        let name = value
            .as_str()
            .ok_or("codec must name the video encoding of the written movie")?;
        config.import_codec = ImportCodec::from_name(name).ok_or_else(|| {
            format!(
                "codec {name} is not an import codec; use one of {}",
                ImportCodec::names().join(", ")
            )
        })?;
        config.import_codec_explicit = true;
    }
    if let Some(value) = fields.get("bitrate_kbps") {
        let bitrate = value
            .as_u64()
            .ok_or("bitrate_kbps must be the bit rate of the written movie")?;
        if bitrate == 0 {
            return Err("bitrate_kbps must be greater than zero".to_owned());
        }
        if bitrate > u32::MAX as u64 {
            return Err(format!(
                "bitrate_kbps {bitrate} is larger than the rate can carry"
            ));
        }
        config.bitrate_kbps = bitrate as u32;
        config.bitrate_explicit = true;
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

/// One picture of a source, held at 16-bit precision end-to-end.
#[derive(Clone, Debug)]
struct Picture {
    /// The width of the picture.
    width: u32,
    /// The height of the picture.
    height: u32,
    /// The 16-bit colour of the picture, red, green and blue, row after row.
    rgb: Vec<u16>,
    /// The 16-bit transparency of the picture, when it has one.
    alpha: Option<Vec<u16>>,
}

impl Picture {
    fn resident_bytes(&self) -> u64 {
        let rgb_bytes = self.rgb.len() * std::mem::size_of::<u16>();
        let alpha_bytes = self
            .alpha
            .as_ref()
            .map_or(0, |a| a.len() * std::mem::size_of::<u16>());
        (rgb_bytes + alpha_bytes) as u64
    }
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
    fn read(output: &Path) -> Result<WrittenList, String> {
        let path = output.join(WRITTEN_LIST);
        if !path.exists() {
            return Ok(WrittenList::default());
        }
        let text =
            fs::read_to_string(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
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
        let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let stage = output.join(format!(
            ".psd-written-list-{}-{seq}.tmp",
            std::process::id()
        ));
        fs::write(&stage, text).map_err(|e| {
            let _ = fs::remove_file(&stage);
            format!("writing {}: {e}", path.display())
        })?;
        fs::rename(&stage, &path).map_err(|e| {
            let _ = fs::remove_file(&stage);
            format!("writing {}: {e}", path.display())
        })
    }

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

/// The layer that holds a picture of a document in the requested colour mode and depth.
fn layer_of(
    name: &str,
    picture: &Picture,
    color_mode: ColorMode,
    depth: Depth,
    alpha: AlphaMode,
) -> Result<psd::Layer, String> {
    let alpha_slice = if alpha == AlphaMode::Source {
        picture.alpha.as_deref()
    } else {
        None
    };
    let channels = psd::convert_rgb16_to_layer_channels(
        picture.width,
        picture.height,
        &picture.rgb,
        alpha_slice,
        color_mode,
        depth,
    )?;
    Ok(psd::Layer::full(
        picture.width,
        picture.height,
        name,
        channels,
    ))
}

/// The document that holds the given layers and the given composite picture.
fn document_of(
    width: u32,
    height: u32,
    color_mode: ColorMode,
    depth: Depth,
    layers: Vec<psd::Layer>,
    composite: &Picture,
    alpha: AlphaMode,
) -> Result<psd::Document, String> {
    let alpha_slice = if alpha == AlphaMode::Source {
        composite.alpha.as_deref()
    } else {
        None
    };
    let (planes, color_mode_data) = psd::convert_rgb16_to_planes(
        width,
        height,
        &composite.rgb,
        alpha_slice,
        color_mode,
        depth,
    )?;
    Ok(psd::Document {
        width,
        height,
        depth,
        color_mode,
        color_mode_data,
        layers,
        composite: planes,
    })
}

/// Estimates the host working-set bytes required to hold, convert, and encode
/// one frame for export (decoded 16-bit composite + every layer's expanded
/// channels + composite planes + encoded PSD output buffer).
fn estimate_export_frame_bytes(
    width: u32,
    height: u32,
    layer_count: usize,
    color_mode: ColorMode,
    depth: Depth,
    has_alpha: bool,
) -> Result<u64, String> {
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or("picture dimensions overflow")?;
    let extra_alpha = u64::from(has_alpha && color_mode != ColorMode::Bitmap);
    let doc_channels = (color_mode.base_channels() as u64)
        .checked_add(extra_alpha)
        .ok_or("channel count overflows")?;
    let sample_bytes = depth.decoded_sample_bytes() as u64;
    let raw_row_bytes = depth.row_bytes(width)? as u64;
    let raw_plane_bytes = raw_row_bytes
        .checked_mul(u64::from(height))
        .ok_or("encoded plane size overflows")?;

    // Decoded 16-bit source composite picture (RGB16 + optional Alpha16).
    let picture_bytes = pixels
        .checked_mul(if has_alpha { 8 } else { 6 })
        .ok_or("picture memory estimate overflows")?;
    // Decoded layers + composite planes held in psd::Document.
    let total_planes = doc_channels
        .checked_mul(layer_count as u64 + 1)
        .ok_or("plane count overflows")?;
    let doc_bytes = pixels
        .checked_mul(total_planes)
        .and_then(|s| s.checked_mul(sample_bytes))
        .ok_or("document memory estimate overflows")?;
    // Encoded PSD bytes (upper bound before compression).
    let encoded_bytes = raw_plane_bytes
        .checked_mul(total_planes)
        .and_then(|v| v.checked_add(4096))
        .ok_or("encoded memory estimate overflows")?;

    picture_bytes
        .checked_add(doc_bytes)
        .and_then(|v| v.checked_add(encoded_bytes))
        .ok_or_else(|| "export frame memory estimate overflows".to_owned())
}

/// Exact resident + encoding working-set bytes for an already-constructed `Frame`.
fn frame_working_bytes(frame: &Frame, color_mode: ColorMode, depth: Depth) -> Result<u64, String> {
    let pixels = u64::from(frame.composite.width)
        .checked_mul(u64::from(frame.composite.height))
        .ok_or("picture dimensions overflow")?;
    let layer_bytes: u64 = frame.layers.iter().map(|l| l.resident_bytes() as u64).sum();
    let has_alpha = frame.composite.alpha.is_some();
    let extra_alpha = u64::from(has_alpha && color_mode != ColorMode::Bitmap);
    let composite_channels = (color_mode.base_channels() as u64) + extra_alpha;
    let composite_bytes = pixels
        .checked_mul(composite_channels)
        .and_then(|v| v.checked_mul(depth.decoded_sample_bytes() as u64))
        .ok_or("composite memory estimate overflows")?;
    let raw_row = depth.row_bytes(frame.composite.width)? as u64;
    let raw_plane = raw_row
        .checked_mul(u64::from(frame.composite.height))
        .ok_or("encoded plane size overflows")?;
    let layer_channel_count: u64 = frame.layers.iter().map(|l| l.channels.len() as u64).sum();
    let encoded_bytes = raw_plane
        .checked_mul(composite_channels.saturating_add(layer_channel_count))
        .and_then(|v| v.checked_add(4096))
        .ok_or("encoded memory estimate overflows")?;
    frame
        .composite
        .resident_bytes()
        .checked_add(layer_bytes)
        .and_then(|v| v.checked_add(composite_bytes))
        .and_then(|v| v.checked_add(encoded_bytes))
        .ok_or_else(|| "export frame working-set overflows".to_owned())
}

/// Reserves host memory against the shared R16 memory budget.
///
/// Honors Standard, Performance, and YOLO modes from the active budget, and
/// lifts software ceiling refusals when `yolo_override` or shared YOLO mode is
/// active.
fn reserve_work_memory(bytes: u64, yolo_override: bool) -> Result<HostMemoryLease, String> {
    match reserve_host_memory(bytes, 0) {
        Ok(lease) => Ok(lease),
        Err(_) if yolo_override || memory_budget::shared_mode().is_yolo() => {
            Ok(HostMemoryLease::empty())
        }
        Err(error) => Err(error),
    }
}

/// Enters a thread-local YOLO budget override when `config.yolo` is set so
/// overlapping requests on other threads keep their own shared policy untouched.
fn enter_request_budget(config: &SequenceConfig) -> Option<memory_budget::LocalBudgetGuard> {
    if !config.yolo {
        return None;
    }
    let mut cfg = memory_budget::effective_config();
    cfg.mode = ResourceMode::Yolo;
    Some(memory_budget::enter_local_config(cfg))
}

/// A source of frames, read one at a time with a runtime-configured,
/// budget-accounted frame cache.
struct Reader {
    reader: PrecisionVideoReader,
    width: usize,
    height: usize,
    fps: (u32, u32),
    frame_count: usize,
    has_alpha: bool,
    cache_frames: usize,
    _cache_lease: HostMemoryLease,
}

impl Reader {
    /// Opens a source with runtime-configured frame caching and reserves host
    /// memory for its resident decoded frame cache.
    fn open(path: &Path, config: &SequenceConfig) -> Result<Reader, String> {
        let probed = probe_precision_header(path).ok();
        let (est_frame_bytes, est_frame_count) = match &probed {
            Some(header) => {
                let px = (header.width as u64).saturating_mul(header.height as u64);
                let per_px = if header.has_alpha { 8u64 } else { 6u64 };
                (px.saturating_mul(per_px).max(1), header.frame_count)
            }
            None => (1u64, 0usize),
        };
        let cache_frames = effective_read_cache_frames(config, est_frame_bytes, est_frame_count);
        let resident_slots = if est_frame_count > 0 {
            cache_frames.min(est_frame_count)
        } else {
            cache_frames
        };
        let cache_bytes = if probed.is_some() {
            est_frame_bytes.saturating_mul(resident_slots as u64)
        } else {
            0
        };
        let cache_lease = reserve_work_memory(cache_bytes, config.yolo)
            .map_err(|e| format!("{}: {e}", path.display()))?;

        let reader = PrecisionVideoReader::open(path, cache_frames)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let header = reader.header().clone();
        if header.frame_count == 0 {
            return Err(format!("{} holds no picture", path.display()));
        }
        // If header was not available prior to open, reserve cache bytes now.
        let cache_lease = if probed.is_none() {
            let px = (header.width as u64).saturating_mul(header.height as u64);
            let per_px = if header.has_alpha { 8u64 } else { 6u64 };
            let slots = cache_frames.min(header.frame_count) as u64;
            reserve_work_memory(px.saturating_mul(per_px).saturating_mul(slots), config.yolo)
                .map_err(|e| format!("{}: {e}", path.display()))?
        } else {
            cache_lease
        };
        Ok(Reader {
            reader,
            width: header.width,
            height: header.height,
            fps: header.fps,
            frame_count: header.frame_count,
            has_alpha: header.has_alpha,
            cache_frames,
            _cache_lease: cache_lease,
        })
    }

    /// Reads one picture of the source at 16-bit precision without 8-bit loss.
    fn frame(&mut self, index: usize) -> Result<Picture, String> {
        let frame = self
            .reader
            .load_frame(index)
            .map_err(|e| format!("picture {index}: {e}"))?;
        let picture = match frame {
            PrecisionFrame::Rgb16(picture) => picture,
            PrecisionFrame::Yuv(picture) => picture.to_picture16(),
        };
        let pixels = picture.pixels();
        let mut rgb = Vec::with_capacity(pixels.len() * 3);
        for colour in pixels {
            rgb.push(colour.r);
            rgb.push(colour.g);
            rgb.push(colour.b);
        }
        let alpha = picture.alpha().map(|plane| plane.to_vec());
        Ok(Picture {
            width: picture.width(),
            height: picture.height(),
            rgb,
            alpha,
        })
    }
}

/// The frame of a source that a frame of the sequence falls on.
fn source_frame_for(sequence: u64, sequence_rate: (u32, u32), source_rate: (u32, u32)) -> u64 {
    let denominator = u128::from(sequence_rate.0) * u128::from(source_rate.1);
    if denominator == 0 {
        return 0;
    }
    let numerator = sequence as u128 * u128::from(sequence_rate.1) * u128::from(source_rate.0);
    (numerator / denominator) as u64
}

/// The number of frames of the sequence that a source of the given length holds.
fn frames_in_source(source_frames: u64, source_rate: (u32, u32), sequence_rate: (u32, u32)) -> u64 {
    let denominator = u128::from(source_rate.0) * u128::from(sequence_rate.1);
    if denominator == 0 {
        return 0;
    }
    let numerator = source_frames as u128 * u128::from(source_rate.1) * u128::from(sequence_rate.0);
    (numerator / denominator) as u64
}

/// Exact count of frames at `rate` contained in a non-negative rational duration.
fn rational_frames(duration: Rational, rate: (u32, u32)) -> u64 {
    if duration.num() <= 0 || duration.den() <= 0 || rate.0 == 0 || rate.1 == 0 {
        return 0;
    }
    let numerator = (duration.num() as u128) * u128::from(rate.0);
    let denominator = (duration.den() as u128) * u128::from(rate.1);
    (numerator / denominator) as u64
}

/// The frames of the sequence that are written.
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

/// The number of threads that write the frames. When `config.workers == 0`,
/// uses every available host core; an explicit non-zero user-requested worker
/// count is always honored without clamping.
fn worker_count(config: &SequenceConfig) -> usize {
    if config.workers == 0 {
        thread::available_parallelism().map_or(1, |count| count.get())
    } else {
        config.workers
    }
}

/// One frame of the sequence, on its way to a file, carrying its active host
/// memory lease until the worker stages it to disk.
struct Frame {
    /// The place of the frame in the sequence.
    index: u64,
    /// The number the file carries.
    number: u64,
    /// The layers of the document of the frame.
    layers: Vec<psd::Layer>,
    /// The flattened picture of the document of the frame.
    composite: Picture,
    /// Host memory reservation held while this frame is queued and encoded.
    _lease: HostMemoryLease,
}

/// Queue sender supporting bounded queues in Standard/Performance modes and an
/// uncapped queue when YOLO mode lifts software queue caps.
enum FrameQueueSender {
    Bounded(mpsc::SyncSender<Frame>),
    Unbounded(mpsc::Sender<Frame>),
}

impl FrameQueueSender {
    fn send(&self, frame: Frame) -> Result<(), mpsc::SendError<Frame>> {
        match self {
            FrameQueueSender::Bounded(tx) => tx.send(frame),
            FrameQueueSender::Unbounded(tx) => tx.send(frame),
        }
    }
}

/// The outcome of writing the sequence.
struct Written {
    /// The number of frames that were written.
    frames: u64,
    /// The number of bytes that were written.
    bytes: u64,
    /// The first frame file actually written.
    first_file: String,
    /// The last frame file actually written.
    last_file: String,
    /// The names of the files that were written, in the order they were written.
    files: Vec<String>,
    /// The names of the files that were not written.
    skipped: Vec<String>,
    /// Queue policy applied during export.
    queue_policy: QueuePolicy,
}

/// One staged frame waiting to be committed into its final filename.
#[derive(Clone)]
struct StagedFrame {
    index: u64,
    name: String,
    stage_path: PathBuf,
    bytes: u64,
    digest: String,
}

/// Composites a slice of bottom-to-top pictures onto a `(width, height)` canvas
/// using straight-alpha Porter-Duff source-over blending at 16-bit precision.
fn composite_layers(width: u32, height: u32, layers: &[Picture]) -> Picture {
    let pixels = width as usize * height as usize;
    if layers.is_empty() {
        return Picture {
            width,
            height,
            rgb: vec![0u16; pixels * 3],
            alpha: Some(vec![0u16; pixels]),
        };
    }
    if layers.len() == 1 && layers[0].width == width && layers[0].height == height {
        return layers[0].clone();
    }
    let (mut dst, start) = if layers[0].width == width && layers[0].height == height {
        (layers[0].clone(), 1usize)
    } else {
        (
            Picture {
                width,
                height,
                rgb: vec![0u16; pixels * 3],
                alpha: Some(vec![0u16; pixels]),
            },
            0usize,
        )
    };
    for src in &layers[start..] {
        composite_over(&mut dst, src);
    }
    dst
}

/// Blends `src` over `dst` in place using straight-alpha source-over at 16-bit precision.
fn composite_over(dst: &mut Picture, src: &Picture) {
    let dst_w = dst.width as usize;
    let dst_h = dst.height as usize;
    let src_w = src.width as usize;
    let src_h = src.height as usize;
    let rows = src_h.min(dst_h);
    let cols = src_w.min(dst_w);
    if dst.alpha.is_none() && src.alpha.is_some() {
        dst.alpha = Some(vec![65_535u16; dst_w * dst_h]);
    }
    for y in 0..rows {
        for x in 0..cols {
            let si = y * src_w + x;
            let di = y * dst_w + x;
            let a_src = src.alpha.as_ref().map_or(65_535u16, |plane| plane[si]);
            if a_src == 0 {
                continue;
            }
            if a_src == 65_535 {
                dst.rgb[di * 3] = src.rgb[si * 3];
                dst.rgb[di * 3 + 1] = src.rgb[si * 3 + 1];
                dst.rgb[di * 3 + 2] = src.rgb[si * 3 + 2];
                if let Some(ref mut da) = dst.alpha {
                    da[di] = 65_535;
                }
                continue;
            }
            let a_dst = dst.alpha.as_ref().map_or(65_535u16, |plane| plane[di]);
            let as_f = f64::from(a_src) / 65_535.0;
            let ad_f = f64::from(a_dst) / 65_535.0;
            let inv_as = 1.0 - as_f;
            let a_out = as_f + ad_f * inv_as;
            if a_out <= 0.0 {
                dst.rgb[di * 3] = 0;
                dst.rgb[di * 3 + 1] = 0;
                dst.rgb[di * 3 + 2] = 0;
                if let Some(ref mut da) = dst.alpha {
                    da[di] = 0;
                }
            } else {
                for c in 0..3 {
                    let cs = f64::from(src.rgb[si * 3 + c]);
                    let cd = f64::from(dst.rgb[di * 3 + c]);
                    let blended = (cs * as_f + cd * ad_f * inv_as) / a_out;
                    dst.rgb[di * 3 + c] = blended.round().clamp(0.0, 65_535.0) as u16;
                }
                if let Some(ref mut da) = dst.alpha {
                    da[di] = (a_out * 65_535.0).round().clamp(0.0, 65_535.0) as u16;
                }
            }
        }
    }
}

/// Writes the frames of the sequence into the output folder.
///
/// Frames are encoded and written to staged temporary files by a worker pool
/// with runtime-configured queue depth (uncapped in YOLO mode) and per-frame
/// host-memory reservation against the shared R16 budget, then committed
/// atomically once every frame succeeds.
fn write_sequence(
    output: &Path,
    config: &SequenceConfig,
    estimated_per_frame_bytes: u64,
    mut frames: impl FnMut(u64) -> Result<Frame, String>,
    count: u64,
) -> Result<Written, String> {
    if count > 0 && config.start_number.checked_add(count - 1).is_none() {
        return Err(format!(
            "start_number {} plus {} frames passes the largest frame number {}; lower start_number or export fewer frames",
            config.start_number,
            count,
            u64::MAX
        ));
    }
    // Check single-frame memory admission up front before creating any output directory.
    if estimated_per_frame_bytes > 0 {
        let probe_lease = reserve_work_memory(estimated_per_frame_bytes, config.yolo)?;
        drop(probe_lease);
    }
    let created_output_dir = !output.exists();
    fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;
    let list = match WrittenList::read(output) {
        Ok(list) => list,
        Err(error) => {
            if created_output_dir {
                let _ = fs::remove_dir(output);
            }
            return Err(error);
        }
    };
    let run_id = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let workers = worker_count(config).max(1).min(count.max(1) as usize);
    let queue_policy = effective_queue_policy(config, workers, estimated_per_frame_bytes);
    let (sender, receiver) = match queue_policy {
        QueuePolicy::Bounded(cap) => {
            let (tx, rx) = mpsc::sync_channel::<Frame>(cap.max(1));
            (FrameQueueSender::Bounded(tx), rx)
        }
        QueuePolicy::Unbounded => {
            let (tx, rx) = mpsc::channel::<Frame>();
            (FrameQueueSender::Unbounded(tx), rx)
        }
    };
    let receiver = Mutex::new(receiver);
    let failed = AtomicBool::new(false);
    let staged = Mutex::new(Vec::<StagedFrame>::with_capacity(count as usize));
    let skipped = Mutex::new(Vec::new());
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let failure = &failure;
    let worker_budget_cfg = config.yolo.then(|| {
        let mut cfg = memory_budget::effective_config();
        cfg.mode = ResourceMode::Yolo;
        cfg
    });

    thread::scope(|scope| {
        for _ in 0..workers {
            let receiver = &receiver;
            let failed = &failed;
            let staged = &staged;
            let skipped = &skipped;
            let list = &list;
            scope.spawn(move || {
                let _local_budget = worker_budget_cfg.map(memory_budget::enter_local_config);
                loop {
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
                    match stage_frame(output, config, list, run_id, &frame) {
                        Ok(Some(item)) => {
                            let mut held = staged.lock().expect("the staged list is not poisoned");
                            held.push(item);
                        }
                        Ok(None) => {
                            let name = frame_file_name(&config.prefix, frame.number, config.digits);
                            let mut held =
                                skipped.lock().expect("the skipped list is not poisoned");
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
                    // Dropping `frame` releases its HostMemoryLease immediately.
                    drop(frame);
                }
            });
        }
        for index in 0..count {
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let mut frame = match frames(config.frame_start + index) {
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
            let frame_bytes = match frame_working_bytes(&frame, config.color_mode, config.depth) {
                Ok(bytes) => bytes,
                Err(error) => {
                    failed.store(true, Ordering::Relaxed);
                    let mut guard = failure.lock().expect("the failure is not poisoned");
                    if guard.is_none() {
                        *guard = Some(error);
                    }
                    break;
                }
            };
            let lease = match reserve_work_memory(frame_bytes, config.yolo) {
                Ok(lease) => lease,
                Err(error) => {
                    failed.store(true, Ordering::Relaxed);
                    let mut guard = failure.lock().expect("the failure is not poisoned");
                    if guard.is_none() {
                        *guard = Some(error);
                    }
                    break;
                }
            };
            frame.index = index;
            frame.number = number;
            frame._lease = lease;
            if sender.send(frame).is_err() {
                break;
            }
        }
        drop(sender);
    });
    let mut held = staged
        .lock()
        .expect("the staged list is not poisoned")
        .clone();
    if let Some(error) = failure.lock().expect("the failure is not poisoned").take() {
        for item in &held {
            let _ = fs::remove_file(&item.stage_path);
        }
        if created_output_dir {
            let _ = fs::remove_dir(output);
        }
        return Err(error);
    }
    held.sort_by_key(|item| item.index);
    if held.is_empty() {
        if created_output_dir {
            let _ = fs::remove_dir(output);
        }
        let mut skipped = skipped
            .lock()
            .expect("the skipped list is not poisoned")
            .clone();
        skipped.sort();
        return Err(format!(
            "no frame was written; {} files were not written: {}",
            skipped.len(),
            skipped.join(", ")
        ));
    }
    let mut committed: Vec<(String, bool, u64, String)> = Vec::with_capacity(held.len());
    let mut commit_error: Option<String> = None;
    for (pos, item) in held.iter().enumerate() {
        let final_path = output.join(&item.name);
        let existed_before = final_path.exists();
        if let Err(error) = fs::rename(&item.stage_path, &final_path) {
            for remaining in &held[pos..] {
                let _ = fs::remove_file(&remaining.stage_path);
            }
            commit_error = Some(format!("writing {}: {error}", item.name));
            break;
        }
        committed.push((
            item.name.clone(),
            existed_before,
            item.bytes,
            item.digest.clone(),
        ));
    }
    if let Some(error) = commit_error {
        let mut rollback_list = list.clone();
        let mut manifest_dirty = false;
        for (name, existed_before, size, digest) in &committed {
            let final_path = output.join(name);
            if !existed_before {
                if fs::remove_file(&final_path).is_err() && final_path.exists() {
                    rollback_list.files.insert(
                        name.clone(),
                        WrittenFile {
                            size: *size,
                            digest: digest.clone(),
                        },
                    );
                    manifest_dirty = true;
                }
            } else {
                rollback_list.files.insert(
                    name.clone(),
                    WrittenFile {
                        size: *size,
                        digest: digest.clone(),
                    },
                );
                manifest_dirty = true;
            }
        }
        if manifest_dirty {
            rollback_list
                .files
                .retain(|name, _| output.join(name).exists());
            let _ = rollback_list.write(output);
        }
        if created_output_dir {
            let _ = fs::remove_dir(output);
        }
        return Err(error);
    }
    let mut files = Vec::with_capacity(committed.len() + 1);
    let mut bytes = 0u64;
    let mut updated = list.clone();
    for (name, _, size, digest) in &committed {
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
    let first_file = committed.first().expect("committed is non-empty").0.clone();
    let last_file = committed.last().expect("committed is non-empty").0.clone();
    updated.files.retain(|name, _| output.join(name).exists());
    if let Err(error) = updated.write(output) {
        for (name, existed_before, _, _) in &committed {
            if !existed_before {
                let _ = fs::remove_file(output.join(name));
            }
        }
        if created_output_dir {
            let _ = fs::remove_dir(output);
        }
        return Err(error);
    }
    files.push(WRITTEN_LIST.to_owned());
    let mut skipped = skipped
        .lock()
        .expect("the skipped list is not poisoned")
        .clone();
    skipped.sort();
    Ok(Written {
        frames: committed.len() as u64,
        bytes,
        first_file,
        last_file,
        files,
        skipped,
        queue_policy,
    })
}

/// Encodes and writes one frame to a staged temporary file in the output folder.
fn stage_frame(
    output: &Path,
    config: &SequenceConfig,
    list: &WrittenList,
    run_id: u64,
    frame: &Frame,
) -> Result<Option<StagedFrame>, String> {
    let name = frame_file_name(&config.prefix, frame.number, config.digits);
    if name.len() > 255 {
        return Err(format!(
            "the file name {name} is longer than a file system accepts"
        ));
    }
    if !list.may_write(output, &name, config.overwrite)? {
        return Ok(None);
    }
    let document = document_of(
        frame.composite.width,
        frame.composite.height,
        config.color_mode,
        config.depth,
        frame.layers.clone(),
        &frame.composite,
        config.alpha,
    )?;
    let bytes =
        psd::encode(&document, config.compression).map_err(|e| format!("writing {name}: {e}"))?;
    let stage_path = output.join(format!(
        ".psd-sequence-stage-{}-{run_id}-{}.tmp",
        std::process::id(),
        frame.index
    ));
    if let Err(error) = fs::write(&stage_path, &bytes) {
        let _ = fs::remove_file(&stage_path);
        return Err(format!("writing {name}: {error}"));
    }
    let digest = digest_of(&bytes);
    Ok(Some(StagedFrame {
        index: frame.index,
        name,
        stage_path,
        bytes: bytes.len() as u64,
        digest,
    }))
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
fn export_source(config: &SequenceConfig, source: &Path, output: &Path) -> Result<Value, String> {
    let _local_budget = enter_request_budget(config);
    let effective_mode = effective_resource_mode(config);
    if !source.is_file() {
        return Err(format!("{} is not a file", source.display()));
    }
    let mut reader = Reader::open(source, config)?;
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
    let read_cache_frames = reader.cache_frames;
    let est_frame_bytes = estimate_export_frame_bytes(
        reader.width as u32,
        reader.height as u32,
        1,
        config.color_mode,
        config.depth,
        has_alpha && config.alpha == AlphaMode::Source,
    )?;
    let written = write_sequence(
        output,
        config,
        est_frame_bytes,
        |index| {
            let source_index = source_frame_for(index, sequence_rate, source_rate);
            let picture = reader.frame(source_index as usize)?;
            let layer = layer_of(
                PICTURE_LAYER,
                &picture,
                config.color_mode,
                config.depth,
                config.alpha,
            )?;
            Ok(Frame {
                index: 0,
                number: 0,
                layers: vec![layer],
                composite: picture,
                _lease: HostMemoryLease::empty(),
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
        "color_mode": config.color_mode.name(),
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
        "first_file": written.first_file,
        "last_file": written.last_file,
        "workers": worker_count(config),
        "read_cache_frames": read_cache_frames,
        "queue_depth": written.queue_policy.reported_depth(),
        "queue_uncapped": written.queue_policy.is_uncapped(),
        "memory_mode": effective_mode.key(),
        "yolo": effective_mode.is_yolo(),
    }))
}

/// Writes the frames of a timeline into the output folder.
fn export_timeline(
    config: &SequenceConfig,
    timeline: &Timeline,
    sources: &BTreeMap<String, PathBuf>,
    output: &Path,
) -> Result<Value, String> {
    let _local_budget = enter_request_budget(config);
    let effective_mode = effective_resource_mode(config);
    let mut readers: BTreeMap<String, Reader> = BTreeMap::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut any_alpha = false;
    let mut read_cache_frames = 0usize;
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
            let reader = Reader::open(path, config)?;
            width = width.max(reader.width as u32);
            height = height.max(reader.height as u32);
            any_alpha = any_alpha || reader.has_alpha;
            read_cache_frames = read_cache_frames.max(reader.cache_frames);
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
    let available = rational_frames(duration, sequence_rate);
    let (first, last) = frame_range(config, available)?;
    let count = last - first + 1;
    let est_frame_bytes = estimate_export_frame_bytes(
        width,
        height,
        readers.len().max(1),
        config.color_mode,
        config.depth,
        any_alpha && config.alpha == AlphaMode::Source,
    )?;
    let readers = &mut readers;
    let written = write_sequence(
        output,
        config,
        est_frame_bytes,
        |index| {
            let time = Rational::new(
                (index as i64) * i64::from(sequence_rate.1),
                i64::from(sequence_rate.0),
            );
            let mut layers = Vec::new();
            let mut active_pictures = Vec::new();
            for (reel, source_time) in clips_at(timeline, time) {
                let rate = *source_rates
                    .get(&reel)
                    .ok_or_else(|| format!("the reel {reel} has no source"))?;
                let reader = readers
                    .get_mut(&reel)
                    .ok_or_else(|| format!("the reel {reel} has no source"))?;
                let source_index = rational_frames(source_time, rate) as usize;
                let picture = reader.frame(source_index)?;
                layers.push(layer_of(
                    &reel,
                    &picture,
                    config.color_mode,
                    config.depth,
                    config.alpha,
                )?);
                active_pictures.push(picture);
            }
            let composite = composite_layers(width, height, &active_pictures);
            Ok(Frame {
                index: 0,
                number: 0,
                layers,
                composite,
                _lease: HostMemoryLease::empty(),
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
        "color_mode": config.color_mode.name(),
        "compression": config.compression.name(),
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
        "read_cache_frames": read_cache_frames,
        "queue_depth": written.queue_policy.reported_depth(),
        "queue_uncapped": written.queue_policy.is_uncapped(),
        "memory_mode": effective_mode.key(),
        "yolo": effective_mode.is_yolo(),
    }))
}

/// The documents of a folder, in the order the frames of the movie run in.
fn documents_of(source: &Path) -> Result<Vec<PathBuf>, String> {
    if source.is_file() {
        return Ok(vec![source.to_path_buf()]);
    }
    if !source.is_dir() {
        return Err(format!(
            "{} is neither a file nor a folder",
            source.display()
        ));
    }
    let entries = fs::read_dir(source).map_err(|e| format!("reading {}: {e}", source.display()))?;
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
        let stem = path
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_lowercase();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_lowercase();
        let digits: String = stem
            .chars()
            .rev()
            .take_while(|character| character.is_ascii_digit())
            .collect();
        let number = digits
            .chars()
            .rev()
            .collect::<String>()
            .parse::<u64>()
            .unwrap_or(0);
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

/// Packs 16-bit RGB and optional 16-bit alpha directly into QuickTime `b64a`
/// (16-bit big-endian ARGB) with zero precision or alpha loss.
fn pack_b64a_samples(
    width: u32,
    height: u32,
    rgb16: &[u16],
    alpha16: Option<&[u16]>,
    name: &str,
) -> Result<Vec<u8>, String> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!("{name} carries dimensions that overflow"))?;
    let byte_len = pixels
        .checked_mul(8)
        .ok_or_else(|| format!("{name} carries dimensions that overflow"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(byte_len)
        .map_err(|e| format!("reading {name}: cannot allocate 16-bit ARGB sample buffer: {e}"))?;
    for i in 0..pixels {
        let a = alpha16.map_or(65_535u16, |plane| plane[i]);
        out.extend_from_slice(&a.to_be_bytes());
        out.extend_from_slice(&rgb16[i * 3].to_be_bytes());
        out.extend_from_slice(&rgb16[i * 3 + 1].to_be_bytes());
        out.extend_from_slice(&rgb16[i * 3 + 2].to_be_bytes());
    }
    Ok(out)
}

/// Estimates the exact host bytes required to decode a PSD/PSB document,
/// counting composite planes, colour-mode data, AND every expanded layer channel.
fn estimate_decode_work_bytes(bytes: &[u8]) -> Result<u64, String> {
    psd::estimate_decoded_bytes(bytes)
}

/// Removes a staging file automatically if the import returns early on error.
struct StagingGuard(Option<PathBuf>);

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Builds a temporary staging path beside `output` preserving its `.mov`/`.mp4` extension.
fn import_staging_path(output: &Path) -> PathBuf {
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| e.eq_ignore_ascii_case("mov") || e.eq_ignore_ascii_case("mp4"))
        .unwrap_or("mp4");
    output.with_file_name(format!(
        ".psd-import-stage-{}-{seq}.{ext}",
        std::process::id()
    ))
}

/// Downscales 16-bit RGB samples to 8-bit RGB24 with rounding for H.264 import.
fn rgb16_to_rgb24(rgb16: &[u16], name: &str) -> Result<Vec<u8>, String> {
    let mut rgb24 = Vec::new();
    rgb24
        .try_reserve_exact(rgb16.len())
        .map_err(|e| format!("reading {name}: cannot allocate RGB24 conversion buffer: {e}"))?;
    for &sample in rgb16 {
        rgb24.push(((u32::from(sample) * 255 + 32_768) / 65_535) as u8);
    }
    Ok(rgb24)
}

/// Active container + encoder sink for streaming PSD sequence import.
enum ImportSink {
    Lossless {
        writer: Mp4Writer,
    },
    H264 {
        writer: Mp4Writer,
        encoder: Box<RealH264Encoder>,
        topology: crate::media_pipeline::compute::ComputeTopology,
        frame_index: u64,
        encoded_video_bytes: u64,
    },
}

/// Reads a folder of documents, or one document, back into a movie.
///
/// Supports lossless 16-bit ARGB (`b64a`, default) preserving 16-bit precision
/// and alpha end to end, and bitrate-controlled H.264 (`h264`) honoring
/// `bitrate_kbps`. Streams one decoded document at a time while reserving host
/// memory against the active R16 budget.
fn import_sequence(config: &SequenceConfig, source: &Path, output: &Path) -> Result<Value, String> {
    let _local_budget = enter_request_budget(config);
    let files = documents_of(source)?;
    if output.exists() {
        return Err(format!(
            "{} is already there; the import refuses to write over it",
            output.display()
        ));
    }
    let is_mov = output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mov"));
    let is_mp4 = output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"));
    if !is_mp4 && !is_mov {
        return Err("Video output must be MP4 or MOV".to_owned());
    }
    let rate = if config.fps_num == 0 {
        (25, 1)
    } else {
        config.rate()
    };
    let effective_mode = effective_resource_mode(config);
    let active_codec = config.effective_import_codec();

    let staging = import_staging_path(output);
    let mut staging_guard = StagingGuard(Some(staging.clone()));
    let mut _writer_lease = HostMemoryLease::empty();
    let mut sink: Option<ImportSink> = None;

    let mut width = 0u32;
    let mut height = 0u32;
    let mut carries_alpha = false;
    let mut max_source_depth = 0u16;
    let mut read = Vec::with_capacity(files.len());

    for path in &files {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_owned();
        let file_len = fs::metadata(path)
            .map_err(|e| format!("reading {name}: {e}"))?
            .len();
        let file_lease = reserve_work_memory(file_len, config.yolo)
            .map_err(|e| format!("reading {name}: {e}"))?;
        let bytes = fs::read(path).map_err(|e| format!("reading {name}: {e}"))?;
        let doc_bytes =
            estimate_decode_work_bytes(&bytes).map_err(|e| format!("reading {name}: {e}"))?;
        let doc_lease = reserve_work_memory(doc_bytes, config.yolo)
            .map_err(|e| format!("reading {name}: {e}"))?;
        let document = psd::decode(&bytes).map_err(|e| format!("reading {name}: {e}"))?;
        drop(bytes);
        drop(file_lease);

        let doc_w = document.width;
        let doc_h = document.height;
        max_source_depth = max_source_depth.max(document.depth.bits());

        let rgba16_bytes = u64::from(doc_w)
            .checked_mul(u64::from(doc_h))
            .and_then(|px| px.checked_mul(8))
            .ok_or_else(|| format!("{name} carries dimensions that overflow"))?;
        let convert_lease = reserve_work_memory(rgba16_bytes, config.yolo)
            .map_err(|e| format!("reading {name}: {e}"))?;
        let (rgb16, alpha16) = document
            .to_rgba16()
            .map_err(|e| format!("reading {name}: {e}"))?;
        let carries = alpha16.is_some();
        drop(document);
        drop(doc_lease);

        if sink.is_none() {
            match active_codec {
                ImportCodec::Lossless => {
                    _writer_lease = reserve_work_memory(rgba16_bytes, config.yolo)
                        .map_err(|e| format!("writing {}: {e}", output.display()))?;
                    let mut created = Mp4Writer::create(
                        &staging,
                        doc_w,
                        doc_h,
                        rate.0.max(1),
                        &MediaTags::default(),
                        &[],
                    )
                    .map_err(|e| format!("writing {}: {e}", output.display()))?;
                    created
                        .set_picture_rate(rate.0, rate.1)
                        .map_err(|e| format!("writing {}: {e}", output.display()))?;
                    created.set_video_codec(*b"b64a", [0; 4], Vec::new());
                    sink = Some(ImportSink::Lossless { writer: created });
                }
                ImportCodec::H264 => {
                    if doc_w < 16 || doc_h < 16 || doc_w % 2 != 0 || doc_h % 2 != 0 {
                        return Err(format!(
                            "H.264 import requires even picture dimensions of at least 16x16 pixels (got {doc_w}x{doc_h}); use codec \"lossless\" for arbitrary dimensions"
                        ));
                    }
                    let topology = crate::media_pipeline::active_topology(
                        crate::overrides::accelerators_enabled(),
                    );
                    let h264_cfg = H264EncoderConfig::new_rational(
                        doc_w as usize,
                        doc_h as usize,
                        rate.0,
                        rate.1,
                        config.bitrate_kbps,
                    );
                    let encoder_work =
                        RealH264Encoder::streaming_working_bytes(&h264_cfg, &topology)
                            .map_err(|e| format!("writing {}: {e}", output.display()))?;
                    _writer_lease = reserve_work_memory(encoder_work, config.yolo)
                        .map_err(|e| format!("writing {}: {e}", output.display()))?;
                    let rounded_fps = h264_cfg.fps.max(1);
                    let encoder = Box::new(RealH264Encoder::with_config(h264_cfg));
                    let mut created = Mp4Writer::create(
                        &staging,
                        doc_w,
                        doc_h,
                        rounded_fps,
                        &MediaTags::default(),
                        &[],
                    )
                    .map_err(|e| format!("writing {}: {e}", output.display()))?;
                    if is_mov {
                        created.set_brand(Mp4Brand::QuickTime);
                    }
                    created
                        .set_picture_rate(rate.0, rate.1)
                        .map_err(|e| format!("writing {}: {e}", output.display()))?;
                    created.set_video_config(encoder.avcc_record());
                    sink = Some(ImportSink::H264 {
                        writer: created,
                        encoder,
                        topology,
                        frame_index: 0,
                        encoded_video_bytes: 0,
                    });
                }
            }
            width = doc_w;
            height = doc_h;
        } else if doc_w != width || doc_h != height {
            return Err(format!(
                "{name} carries a picture of {doc_w} by {doc_h} pixels where the first document carries {width} by {height}"
            ));
        }

        match sink.as_mut().expect("sink initialized on first frame") {
            ImportSink::Lossless { writer } => {
                let sample_lease = reserve_work_memory(rgba16_bytes, config.yolo)
                    .map_err(|e| format!("writing {}: {e}", output.display()))?;
                let sample = pack_b64a_samples(doc_w, doc_h, &rgb16, alpha16.as_deref(), &name)?;
                drop(rgb16);
                drop(alpha16);
                drop(convert_lease);

                carries_alpha = carries_alpha || carries;
                writer
                    .write_video_sample(&sample, true)
                    .map_err(|e| format!("writing {}: {e}", output.display()))?;
                drop(sample);
                drop(sample_lease);
            }
            ImportSink::H264 {
                writer,
                encoder,
                topology,
                frame_index,
                encoded_video_bytes,
            } => {
                let rgb24_bytes = u64::from(doc_w)
                    .checked_mul(u64::from(doc_h))
                    .and_then(|px| px.checked_mul(3))
                    .ok_or_else(|| format!("{name} carries dimensions that overflow"))?;
                let sample_lease = reserve_work_memory(rgb24_bytes, config.yolo)
                    .map_err(|e| format!("writing {}: {e}", output.display()))?;
                let rgb24 = rgb16_to_rgb24(&rgb16, &name)?;
                drop(rgb16);
                drop(alpha16);
                drop(convert_lease);

                let (y, u, v) = color::rgb24_to_yuv420p(&rgb24, doc_w as usize, doc_h as usize)
                    .map_err(|e| format!("writing {}: {e}", output.display()))?;
                drop(rgb24);
                let pts = (u128::from(*frame_index) * 1_000_000 * u128::from(rate.1)
                    / u128::from(rate.0.max(1))) as u64;
                let (sample, _) =
                    encoder.encode_yuv420p(topology, &y, &u, &v, pts, *frame_index == 0);
                *encoded_video_bytes =
                    encoded_video_bytes.saturating_add(sample.avcc_sample.len() as u64);
                writer
                    .write_video_sample(&sample.avcc_sample, sample.keyframe)
                    .map_err(|e| format!("writing {}: {e}", output.display()))?;
                *frame_index += 1;
                drop(sample_lease);
            }
        }
        read.push(name);
    }

    let sink =
        sink.ok_or_else(|| format!("{} holds no document of this format", source.display()))?;
    let encoded_video_bytes = match sink {
        ImportSink::Lossless { writer } => {
            writer
                .finish()
                .map_err(|e| format!("writing {}: {e}", output.display()))?;
            None
        }
        ImportSink::H264 {
            writer,
            encoded_video_bytes,
            ..
        } => {
            writer
                .finish()
                .map_err(|e| format!("writing {}: {e}", output.display()))?;
            Some(encoded_video_bytes)
        }
    };
    drop(_writer_lease);

    if output.exists() {
        return Err(format!(
            "{} is already there; the import refuses to write over it",
            output.display()
        ));
    }
    fs::rename(&staging, output).map_err(|e| format!("writing {}: {e}", output.display()))?;
    staging_guard.0 = None;

    let bytes = fs::metadata(output)
        .map_err(|e| format!("reading {}: {e}", output.display()))?
        .len();
    let (reported_codec, reported_bit_depth, reported_alpha, reported_bitrate, bitrate_applied) =
        match active_codec {
            ImportCodec::Lossless => (
                "b64a",
                16u16,
                if carries_alpha { "preserved" } else { "none" },
                Value::Null,
                false,
            ),
            ImportCodec::H264 => ("h264", 8u16, "none", json!(config.bitrate_kbps), true),
        };
    let mut answer = json!({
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
        "codec": reported_codec,
        "import_codec": active_codec.name(),
        "bitrate_kbps": reported_bitrate,
        "bitrate_applied": bitrate_applied,
        "bit_depth": reported_bit_depth,
        "source_bit_depth": max_source_depth,
        "alpha": reported_alpha,
        "memory_mode": effective_mode.key(),
        "yolo": effective_mode.is_yolo(),
    });
    if let Some(video_bytes) = encoded_video_bytes {
        answer["encoded_video_bytes"] = json!(video_bytes);
    }
    Ok(answer)
}

/// The answer of the status action.
fn status(config: &SequenceConfig) -> Value {
    let effective_mode = effective_resource_mode(config);
    json!({
        "operation": "psd_sequence",
        "action": "status",
        "compression": config.compression.name(),
        "compressions": Compression::names(),
        "color_mode": config.color_mode.name(),
        "color_modes": ColorMode::names(),
        "alpha": config.alpha.name(),
        "bit_depth": config.depth.bits(),
        "bit_depths": [1, 8, 16, 32],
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
        "read_cache_frames": config.read_cache_frames,
        "queue_depth": config.queue_depth,
        "memory_mode": effective_mode.key(),
        "yolo": effective_mode.is_yolo(),
        "codec": config.import_codec.name(),
        "codecs": ImportCodec::names(),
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

    fn to_byte(sample: u16) -> u8 {
        ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
    }

    /// A 16-bit picture of a colour that changes from pixel to pixel.
    fn picture(width: u32, height: u32) -> Picture {
        let pixels = width as usize * height as usize;
        Picture {
            width,
            height,
            rgb: (0..pixels * 3)
                .map(|index| ((index % 251) as u16) * 257)
                .collect(),
            alpha: Some(
                (0..pixels)
                    .map(|index| ((index % 256) as u16) * 257)
                    .collect(),
            ),
        }
    }

    fn test_scratch(label: &str) -> PathBuf {
        let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("psd-unit-{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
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
        assert!(
            error.contains("path separator"),
            "the refusal names the reason: {error}"
        );
    }

    #[test]
    fn a_bad_compression_is_refused() {
        let mut fields = Map::new();
        fields.insert("compression".into(), json!("rot13"));
        let error = config_from_request(&fields).expect_err("the compression is refused");
        assert!(
            error.contains("compression rot13"),
            "the refusal names it: {error}"
        );
    }

    #[test]
    fn a_bad_bit_depth_is_refused() {
        let mut fields = Map::new();
        fields.insert("bit_depth".into(), json!(24));
        let error = config_from_request(&fields).expect_err("the depth is refused");
        assert!(
            error.contains("bit_depth 24"),
            "the refusal names the depth: {error}"
        );
    }

    #[test]
    fn all_depths_and_color_modes_parse_and_validate() {
        for mode_name in ColorMode::names() {
            let depth = match *mode_name {
                "bitmap" => 1,
                "indexed" => 8,
                _ => 32,
            };
            let mut fields = Map::new();
            fields.insert("color_mode".into(), json!(mode_name));
            fields.insert("bit_depth".into(), json!(depth));
            let cfg = config_from_request(&fields).expect("valid mode+depth parses");
            assert_eq!(cfg.color_mode.name(), *mode_name);
            assert_eq!(cfg.depth.bits(), depth as u16);
        }
        // Bitmap auto-selects 1-bit when bit_depth is omitted.
        let mut bm = Map::new();
        bm.insert("color_mode".into(), json!("bitmap"));
        let bm_cfg = config_from_request(&bm).unwrap();
        assert_eq!(bm_cfg.color_mode, ColorMode::Bitmap);
        assert_eq!(bm_cfg.depth, Depth::One);

        // 1-bit auto-selects bitmap when color_mode is omitted.
        let mut one = Map::new();
        one.insert("bit_depth".into(), json!(1));
        let one_cfg = config_from_request(&one).unwrap();
        assert_eq!(one_cfg.color_mode, ColorMode::Bitmap);
        assert_eq!(one_cfg.depth, Depth::One);

        // Incompatible explicit pair is refused.
        let mut bad = Map::new();
        bad.insert("color_mode".into(), json!("rgb"));
        bad.insert("bit_depth".into(), json!(1));
        assert!(config_from_request(&bad).is_err());
    }

    #[test]
    fn the_configuration_is_read_from_the_request() {
        let mut fields = Map::new();
        fields.insert("compression".into(), json!("zip"));
        fields.insert("color_mode".into(), json!("cmyk"));
        fields.insert("alpha".into(), json!("opaque"));
        fields.insert("bit_depth".into(), json!(16));
        fields.insert("frame_start".into(), json!(4));
        fields.insert("frame_end".into(), json!(9));
        fields.insert("digits".into(), json!(3));
        fields.insert("read_cache_frames".into(), json!(12));
        fields.insert("queue_depth".into(), json!(6));
        let config = config_from_request(&fields).expect("the request is read");
        assert_eq!(config.compression, Compression::Zip);
        assert_eq!(config.color_mode, ColorMode::Cmyk);
        assert_eq!(config.alpha, AlphaMode::Opaque);
        assert_eq!(config.depth, Depth::Sixteen);
        assert_eq!(config.frame_start, 4);
        assert_eq!(config.frame_end, Some(9));
        assert_eq!(config.digits, 3);
        assert_eq!(config.read_cache_frames, 12);
        assert_eq!(config.queue_depth, 6);
    }

    #[test]
    fn a_field_the_action_does_not_read_is_refused() {
        let request = json!({ "action": "import", "prefix": "frame" });
        let error = operation(&request).expect_err("the field is refused");
        assert!(error.contains("does not read the field prefix"), "{error}");
    }

    #[test]
    fn explicit_worker_counts_are_honored_without_clamping() {
        let mut standard = memory_budget::effective_config();
        standard.mode = ResourceMode::Standard;
        let _guard = memory_budget::enter_local_config(standard);
        let host = thread::available_parallelism().map_or(1, |count| count.get());
        let mut config = SequenceConfig::default();
        config.workers = host + 4;
        assert_eq!(
            worker_count(&config),
            host + 4,
            "explicit user-requested worker counts must be honored without clamping"
        );
        config.yolo = true;
        assert_eq!(
            worker_count(&config),
            host + 4,
            "yolo mode honors the user's requested worker count without clamping"
        );
        config.workers = 0;
        assert_eq!(worker_count(&config), host, "no count means every core");
    }

    #[test]
    fn import_codec_parsing_and_bitrate_auto_selection() {
        // Default uses lossless when neither codec nor bitrate_kbps is specified.
        let default_cfg = config_from_request(&Map::new()).unwrap();
        assert_eq!(default_cfg.import_codec, ImportCodec::Lossless);
        assert_eq!(default_cfg.effective_import_codec(), ImportCodec::Lossless);

        // Explicit bitrate_kbps without codec selects bitrate-controlled H.264.
        let mut br_only = Map::new();
        br_only.insert("bitrate_kbps".into(), json!(450));
        let br_cfg = config_from_request(&br_only).unwrap();
        assert_eq!(br_cfg.effective_import_codec(), ImportCodec::H264);
        assert_eq!(br_cfg.bitrate_kbps, 450);

        // Explicit codec=lossless wins even when a bitrate_kbps is present.
        let mut lossless = Map::new();
        lossless.insert("codec".into(), json!("lossless"));
        lossless.insert("bitrate_kbps".into(), json!(450));
        let lossless_cfg = config_from_request(&lossless).unwrap();
        assert_eq!(lossless_cfg.effective_import_codec(), ImportCodec::Lossless);

        // Explicit codec=h264 (and avc1 alias) selects H.264.
        for name in ["h264", "avc1"] {
            let mut h264 = Map::new();
            h264.insert("codec".into(), json!(name));
            let cfg = config_from_request(&h264).unwrap();
            assert_eq!(cfg.effective_import_codec(), ImportCodec::H264);
        }

        // Unknown codec is refused.
        let mut bad = Map::new();
        bad.insert("codec".into(), json!("vp9"));
        let err = config_from_request(&bad).expect_err("unknown codec refused");
        assert!(err.contains("codec vp9"), "{err}");
    }

    #[test]
    fn read_cache_and_queue_depth_are_configurable_and_uncapped_in_yolo() {
        let _guard = memory_budget::enter_local_config(memory_budget::BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: memory_budget::Ceiling::Auto,
            reserve: None,
        });
        let cap = MemoryCapacity::new(64 << 30, 32 << 30, 0, 0, false);

        // Standard mode defaults.
        let mut cfg = SequenceConfig::default();
        assert_eq!(
            effective_read_cache_frames_with_capacity(&cfg, 1024, 100, cap, 32 << 30),
            STANDARD_READ_CACHE_FRAMES
        );
        assert_eq!(
            effective_queue_policy_with_ceiling(&cfg, 4, 1024, 32 << 30),
            QueuePolicy::Bounded(8)
        );

        // Explicit runtime configuration overrides automatic defaults.
        cfg.read_cache_frames = 16;
        cfg.queue_depth = 12;
        assert_eq!(
            effective_read_cache_frames_with_capacity(&cfg, 1024, 100, cap, 32 << 30),
            16
        );
        assert_eq!(
            effective_queue_policy_with_ceiling(&cfg, 4, 1024, 32 << 30),
            QueuePolicy::Bounded(12)
        );

        // YOLO mode with automatic (0) lifts both the 8-frame cache cap and the queue cap.
        cfg.read_cache_frames = 0;
        cfg.queue_depth = 0;
        cfg.yolo = true;
        assert_eq!(
            effective_read_cache_frames_with_capacity(&cfg, 1024, 100, cap, UNBOUNDED_CEILING),
            100,
            "YOLO mode lifts the fixed 8-frame reader cache cap"
        );
        assert_eq!(
            effective_queue_policy_with_ceiling(&cfg, 4, 1024, UNBOUNDED_CEILING),
            QueuePolicy::Unbounded,
            "YOLO mode lifts the fixed software queue cap"
        );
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
    fn frames_in_source_converts_duration_for_downsampling_and_upsampling() {
        assert_eq!(frames_in_source(4, (24, 1), (12, 1)), 2);
        assert_eq!(source_frame_for(0, (12, 1), (24, 1)), 0);
        assert_eq!(source_frame_for(1, (12, 1), (24, 1)), 2);

        assert_eq!(frames_in_source(4, (24, 1), (48, 1)), 8);
        let mapped: Vec<u64> = (0..8)
            .map(|i| source_frame_for(i, (48, 1), (24, 1)))
            .collect();
        assert_eq!(mapped, vec![0, 0, 1, 1, 2, 2, 3, 3]);

        assert_eq!(frames_in_source(24, (24_000, 1001), (30_000, 1001)), 30);
        assert_eq!(frames_in_source(10, (60, 1), (24, 1)), 4);
        assert_eq!(frames_in_source(4, (0, 1), (24, 1)), 0);
        assert_eq!(frames_in_source(4, (24, 1), (24, 0)), 0);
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
        let layer = layer_of(
            PICTURE_LAYER,
            &picture,
            ColorMode::Rgb,
            Depth::Eight,
            AlphaMode::Source,
        )
        .unwrap();
        assert_eq!(layer.channels.len(), 4);
        assert_eq!(layer.channels[3].id, psd::CHANNEL_TRANSPARENCY);
        let document = document_of(
            4,
            3,
            ColorMode::Rgb,
            Depth::Eight,
            vec![layer],
            &picture,
            AlphaMode::Source,
        )
        .unwrap();
        assert_eq!(document.composite.len(), 4);
        let bytes = psd::encode(&document, Compression::Rle).expect("the document is written");
        let back = psd::decode(&bytes).expect("the document is read");
        assert_eq!(back.layer_names(), vec![PICTURE_LAYER]);
        let alpha: Vec<u16> = picture
            .alpha
            .expect("the alpha")
            .into_iter()
            .map(|sample| u16::from(to_byte(sample)))
            .collect();
        assert_eq!(back.composite[3].samples, alpha);
    }

    #[test]
    fn an_opaque_document_carries_no_transparency() {
        let picture = picture(4, 3);
        let layer = layer_of(
            PICTURE_LAYER,
            &picture,
            ColorMode::Rgb,
            Depth::Eight,
            AlphaMode::Opaque,
        )
        .unwrap();
        assert_eq!(layer.channels.len(), 3);
        let document = document_of(
            4,
            3,
            ColorMode::Rgb,
            Depth::Eight,
            vec![layer],
            &picture,
            AlphaMode::Opaque,
        )
        .unwrap();
        assert_eq!(document.composite.len(), 3);
    }

    #[test]
    fn sixteen_bit_document_preserves_exact_samples_without_eight_bit_quantization() {
        let pic = Picture {
            width: 2,
            height: 2,
            rgb: vec![
                4660, 22136, 39612, 12345, 54321, 1001, 65000, 32769, 258, 17, 4097, 61441,
            ],
            alpha: Some(vec![43210, 1234, 65535, 32767]),
        };
        for compression in [
            Compression::Raw,
            Compression::Rle,
            Compression::Zip,
            Compression::ZipPrediction,
        ] {
            let layer = layer_of(
                PICTURE_LAYER,
                &pic,
                ColorMode::Rgb,
                Depth::Sixteen,
                AlphaMode::Source,
            )
            .unwrap();
            let doc = document_of(
                2,
                2,
                ColorMode::Rgb,
                Depth::Sixteen,
                vec![layer],
                &pic,
                AlphaMode::Source,
            )
            .unwrap();
            let bytes = psd::encode(&doc, compression).expect("16-bit encode succeeds");
            let back = psd::decode(&bytes).expect("16-bit decode succeeds");
            assert_eq!(back.depth, Depth::Sixteen);
            assert_eq!(back.composite[0].samples, vec![4660, 12345, 65000, 17]);
            assert_eq!(back.composite[1].samples, vec![22136, 54321, 32769, 4097]);
            assert_eq!(back.composite[2].samples, vec![39612, 1001, 258, 61441]);
            assert_eq!(back.composite[3].samples, vec![43210, 1234, 65535, 32767]);
            let back_layer = &back.layers[0];
            assert_eq!(back_layer.channels[0].samples, vec![4660, 12345, 65000, 17]);
            assert_eq!(
                back_layer.channels[1].samples,
                vec![22136, 54321, 32769, 4097]
            );
            assert_eq!(
                back_layer.channels[2].samples,
                vec![39612, 1001, 258, 61441]
            );
            assert_eq!(
                back_layer.channels[3].samples,
                vec![43210, 1234, 65535, 32767]
            );
        }
    }

    #[test]
    fn failed_write_leaves_no_partial_files_and_keeps_manifest_consistent() {
        let fresh = test_scratch("failed-fresh");
        let config = SequenceConfig {
            workers: 2,
            ..SequenceConfig::default()
        };
        let err = write_sequence(
            &fresh,
            &config,
            0,
            |index| {
                if index == 2 {
                    return Err("simulated mid-sequence read fault".to_owned());
                }
                let pic = picture(4, 4);
                let layer = layer_of(
                    PICTURE_LAYER,
                    &pic,
                    config.color_mode,
                    config.depth,
                    config.alpha,
                )?;
                Ok(Frame {
                    index: 0,
                    number: 0,
                    layers: vec![layer],
                    composite: pic,
                    _lease: HostMemoryLease::empty(),
                })
            },
            4,
        )
        .err()
        .expect("mid-sequence read fault must fail");
        assert!(err.contains("simulated mid-sequence read fault"), "{err}");
        assert!(
            !fresh.exists() || fs::read_dir(&fresh).expect("dir readable").next().is_none(),
            "failed fresh export must leave no untracked partial files or staging temps"
        );
        let _ = fs::remove_dir_all(&fresh);

        let existing = test_scratch("failed-overwrite");
        let ok_res = write_sequence(
            &existing,
            &config,
            0,
            |_index| {
                let pic = picture(4, 4);
                let layer = layer_of(
                    PICTURE_LAYER,
                    &pic,
                    config.color_mode,
                    config.depth,
                    config.alpha,
                )?;
                Ok(Frame {
                    index: 0,
                    number: 0,
                    layers: vec![layer],
                    composite: pic,
                    _lease: HostMemoryLease::empty(),
                })
            },
            3,
        )
        .expect("initial export succeeds");
        assert_eq!(ok_res.frames, 3);
        let prior_frame1 = fs::read(existing.join("frame0001.psd")).unwrap();
        let prior_manifest = fs::read(existing.join(WRITTEN_LIST)).unwrap();

        let overwrite_cfg = SequenceConfig {
            overwrite: true,
            workers: 2,
            ..SequenceConfig::default()
        };
        let err2 = write_sequence(
            &existing,
            &overwrite_cfg,
            0,
            |index| {
                if index == 2 {
                    return Err("simulated overwrite fault".to_owned());
                }
                let mut pic = picture(4, 4);
                pic.rgb[0] = 65_535;
                let layer = layer_of(
                    PICTURE_LAYER,
                    &pic,
                    overwrite_cfg.color_mode,
                    overwrite_cfg.depth,
                    overwrite_cfg.alpha,
                )?;
                Ok(Frame {
                    index: 0,
                    number: 0,
                    layers: vec![layer],
                    composite: pic,
                    _lease: HostMemoryLease::empty(),
                })
            },
            3,
        )
        .err()
        .expect("mid-overwrite fault must fail");
        assert!(err2.contains("simulated overwrite fault"), "{err2}");
        assert_eq!(
            fs::read(existing.join("frame0001.psd")).unwrap(),
            prior_frame1,
            "previously committed frame must remain untouched on failed overwrite"
        );
        assert_eq!(
            fs::read(existing.join(WRITTEN_LIST)).unwrap(),
            prior_manifest,
            "ownership manifest must remain consistent on failed overwrite"
        );
        let mut names: Vec<String> = fs::read_dir(&existing)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "frame0001.psd",
                "frame0002.psd",
                "frame0003.psd",
                WRITTEN_LIST
            ],
            "no staging temp or untracked partial files may remain"
        );
        let _ = fs::remove_dir_all(&existing);
    }

    #[test]
    fn write_sequence_reports_actual_first_and_last_written_file_when_targets_are_skipped() {
        let dir = test_scratch("skipped-range");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("frame0001.psd"), b"foreign first").unwrap();
        fs::write(dir.join("frame0004.psd"), b"foreign last").unwrap();
        let config = SequenceConfig {
            overwrite: true,
            workers: 2,
            ..SequenceConfig::default()
        };
        let written = write_sequence(
            &dir,
            &config,
            0,
            |_index| {
                let pic = picture(4, 4);
                let layer = layer_of(
                    PICTURE_LAYER,
                    &pic,
                    config.color_mode,
                    config.depth,
                    config.alpha,
                )?;
                Ok(Frame {
                    index: 0,
                    number: 0,
                    layers: vec![layer],
                    composite: pic,
                    _lease: HostMemoryLease::empty(),
                })
            },
            4,
        )
        .expect("partial write skipping foreign files succeeds");
        assert_eq!(written.frames, 2);
        assert_eq!(written.first_file, "frame0002.psd");
        assert_eq!(written.last_file, "frame0003.psd");
        assert_eq!(written.skipped, vec!["frame0001.psd", "frame0004.psd"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_write_sequence_reserves_host_memory_and_lifts_caps_in_yolo() {
        let _guard = memory_budget::enter_local_config(memory_budget::BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: memory_budget::Ceiling::Bytes(2048),
            reserve: None,
        });

        let dir = test_scratch("export-budget");
        let cfg = SequenceConfig {
            workers: 2,
            ..SequenceConfig::default()
        };
        let est =
            estimate_export_frame_bytes(32, 32, 1, ColorMode::Rgb, Depth::Sixteen, true).unwrap();
        let err = write_sequence(
            &dir,
            &cfg,
            est,
            |_| {
                let pic = picture(32, 32);
                let layer = layer_of(PICTURE_LAYER, &pic, cfg.color_mode, cfg.depth, cfg.alpha)?;
                Ok(Frame {
                    index: 0,
                    number: 0,
                    layers: vec![layer],
                    composite: pic,
                    _lease: HostMemoryLease::empty(),
                })
            },
            2,
        )
        .err()
        .expect("Standard mode 2 KiB ceiling must refuse 32x32 16-bit export");
        assert!(err.to_ascii_lowercase().contains("memory budget"), "{err}");
        assert!(
            !dir.exists(),
            "refused export must leave no output directory"
        );

        // YOLO mode lifts the software budget ceiling and queue cap.
        let yolo_cfg = SequenceConfig {
            workers: 2,
            yolo: true,
            depth: Depth::Sixteen,
            ..SequenceConfig::default()
        };
        let written = write_sequence(
            &dir,
            &yolo_cfg,
            est,
            |_| {
                let pic = picture(32, 32);
                let layer = layer_of(
                    PICTURE_LAYER,
                    &pic,
                    yolo_cfg.color_mode,
                    yolo_cfg.depth,
                    yolo_cfg.alpha,
                )?;
                Ok(Frame {
                    index: 0,
                    number: 0,
                    layers: vec![layer],
                    composite: pic,
                    _lease: HostMemoryLease::empty(),
                })
            },
            2,
        )
        .expect("YOLO mode lifts export ceiling");
        assert_eq!(written.frames, 2);
        assert!(written.queue_policy.is_uncapped());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn composite_layers_blends_overlapping_clips_and_alpha_at_16_bit_precision() {
        let bg = Picture {
            width: 4,
            height: 2,
            rgb: vec![0, 65_535, 0].repeat(8),
            alpha: Some(vec![65_535; 8]),
        };
        let fg = Picture {
            width: 2,
            height: 2,
            rgb: vec![
                65_535, 0, 0, 65_535, 65_535, 65_535, 65_535, 0, 0, 65_535, 65_535, 65_535,
            ],
            alpha: Some(vec![32_768, 0, 32_768, 0]),
        };
        let out = composite_layers(4, 2, &[bg, fg]);
        assert_eq!(out.width, 4);
        assert_eq!(out.height, 2);
        assert!(
            (i32::from(out.rgb[0]) - 32_768).abs() <= 1,
            "r={}",
            out.rgb[0]
        );
        assert!(
            (i32::from(out.rgb[1]) - 32_767).abs() <= 1,
            "g={}",
            out.rgb[1]
        );
        assert_eq!(out.rgb[2], 0);
        assert_eq!(out.alpha.as_ref().unwrap()[0], 65_535);
        assert_eq!(&out.rgb[3..6], &[0, 65_535, 0]);
        let outside = (1 * 4 + 3) * 3;
        assert_eq!(&out.rgb[outside..outside + 3], &[0, 65_535, 0]);

        let semi_bg = Picture {
            width: 1,
            height: 1,
            rgb: vec![0, 0, 60_000],
            alpha: Some(vec![32_768]),
        };
        let semi_fg = Picture {
            width: 1,
            height: 1,
            rgb: vec![60_000, 0, 0],
            alpha: Some(vec![32_768]),
        };
        let semi = composite_layers(1, 1, &[semi_bg, semi_fg]);
        assert!(
            (i32::from(semi.rgb[0]) - 40_000).abs() <= 2,
            "r={}",
            semi.rgb[0]
        );
        assert_eq!(semi.rgb[1], 0);
        assert!(
            (i32::from(semi.rgb[2]) - 20_000).abs() <= 2,
            "b={}",
            semi.rgb[2]
        );
        assert!((i32::from(semi.alpha.unwrap()[0]) - 49_151).abs() <= 2);
    }

    #[test]
    fn reserve_work_memory_respects_standard_performance_and_yolo_modes() {
        {
            let _guard = memory_budget::enter_local_config(memory_budget::BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: memory_budget::Ceiling::Bytes(4096),
                reserve: None,
            });
            let err = reserve_work_memory(16_384, false)
                .expect_err("Standard mode must refuse reservation above configured ceiling");
            assert!(err.to_ascii_lowercase().contains("memory budget"), "{err}");

            let lease_override = reserve_work_memory(16_384, true)
                .expect("per-request YOLO override must lift software ceiling");
            drop(lease_override);
        }

        {
            let _guard = memory_budget::enter_local_config(memory_budget::BudgetConfig {
                mode: ResourceMode::Performance,
                ceiling: memory_budget::Ceiling::Bytes(65_536),
                reserve: Some(0),
            });
            let perf_lease = reserve_work_memory(16_384, false)
                .expect("Performance mode must admit reservation within its ceiling");
            assert_eq!(perf_lease.bytes(), 16_384);
            drop(perf_lease);
        }

        {
            let _guard = memory_budget::enter_local_config(memory_budget::BudgetConfig {
                mode: ResourceMode::Yolo,
                ceiling: memory_budget::Ceiling::Bytes(4096),
                reserve: None,
            });
            let yolo_lease =
                reserve_work_memory(16_384, false).expect("YOLO mode must lift software ceiling");
            assert_eq!(yolo_lease.bytes(), 16_384);
            drop(yolo_lease);
        }
    }

    #[test]
    fn layered_import_memory_estimate_counts_all_expanded_layer_channels() {
        let w = 16u32;
        let h = 16u32;
        let pixels = (w * h) as usize;
        let pic = picture(w, h);
        let layers: Vec<psd::Layer> = (0..5)
            .map(|i| {
                layer_of(
                    &format!("Layer{i}"),
                    &pic,
                    ColorMode::Rgb,
                    Depth::Sixteen,
                    AlphaMode::Source,
                )
                .unwrap()
            })
            .collect();
        let doc = document_of(
            w,
            h,
            ColorMode::Rgb,
            Depth::Sixteen,
            layers,
            &pic,
            AlphaMode::Source,
        )
        .unwrap();
        let bytes = psd::encode(&doc, Compression::Rle).unwrap();
        let est = estimate_decode_work_bytes(&bytes).unwrap();
        // Composite (4 ch) + 5 layers * 4 ch = 24 channels * 256 px * 2 B = 12,288 B.
        assert_eq!(est, 24 * (pixels as u64) * 2);
        assert_eq!(est, doc.resident_bytes());
    }
}
