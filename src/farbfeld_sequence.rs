//! Native farbfeld image-sequence export and import.
//!
//! The module writes farbfeld pictures, one file per frame, from a decoded
//! source or from an edit list, and reads a folder or a single farbfeld
//! picture back into a source movie. The file encoding, compression level,
//! alpha handling, sample depth, frame range, frame rate and file naming are
//! all chosen by the caller, and every choice is checked before a file is
//! published.
//!
//! By default the writer emits standard raw farbfeld files (`.ff`) per the
//! published specification: an eight-byte `"farbfeld"` magic, the width and
//! height as big-endian 32-bit unsigned integers, and immediately thereafter
//! the raw row-major red, green, blue and alpha samples of every pixel as
//! big-endian 16-bit unsigned integers (`width * height * 8` bytes). The
//! samples are straight and never premultiplied, so a picture whose alpha is
//! multiplied into its colour is divided back before it is written. When
//! `bit_depth = "8"` is selected, each 16-bit sample is quantized to 8-bit
//! precision using the chosen `conversion` rule (`scale` or `shift`) and
//! expanded back into the standard full-range 16-bit farbfeld sample range
//! (`0..=65535` via bit replication `v * 257`) so standard consumers read full
//! intensity accurately.
//!
//! When the caller explicitly selects `encoding = "gzip"` or `encoding = "zlib"`,
//! the writer wraps the complete standard farbfeld file (16-byte header plus
//! raw RGBA16 samples) in a standard external RFC 1952 gzip stream (`.ff.gz`)
//! or RFC 1950 zlib stream (`.ff.zz`) using this crate's own DEFLATE encoder.
//! Level zero stores the bytes in RFC 1951 stored blocks; every higher level
//! walks a longer hash chain and takes a lazy match, so the level decides how
//! much work the compressor does and how small the file becomes. The reader
//! streams and bounds all reads before allocating and accepts standard `.ff`,
//! `.ff.gz`, and `.ff.zz` files.

use std::cmp::Ordering as CmpOrdering;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::thread;

use serde_json::{json, Map, Value};

use crate::color_scopes::media::{adler32, crc32};
use crate::footage::{PrecisionFrame, PrecisionVideoReader};
use crate::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use crate::media_pipeline::MediaTags;
use crate::memory_budget::{
    self, BudgetConfig, BudgetLease, BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode,
    UNBOUNDED_CEILING,
};
use crate::timeline_edl::{Rational, Timeline, TrackKind};

/// Bytes per mebibyte for `memory_budget_mb`.
const BYTES_PER_MIB: u64 = 1 << 20;

/// Maximum byte length of a single filesystem filename component.
const MAX_FILENAME_BYTES: usize = 255;

/// Fixed streaming buffer size for bounded reads (8 KiB).
const STREAM_BUF_BYTES: usize = 8 * 1024;

/// Maximum compressed bytes scanned while probing only the 16-byte farbfeld
/// header of a `.ff.gz` or `.ff.zz` file.
const MAX_HEADER_PROBE_BYTES: u64 = 1024 * 1024;

/// The default uncompressed extension every raw frame is written under.
pub const EXTENSION: &str = "ff";

/// The actions the operation accepts.
pub const ACTIONS: &[&str] = &["export", "export_timeline", "import", "status"];

/// The fields the configuration of the sequence is read from.
pub const CONFIG_FIELDS: &[&str] = &[
    "encoding",
    "compression",
    "alpha",
    "bit_depth",
    "conversion",
    "frame_start",
    "frame_end",
    "fps",
    "denominator",
    "prefix",
    "start_number",
    "digits",
    "overwrite",
    "workers",
    "queue_depth",
    "memory_budget_mb",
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
    "overwrite",
    "fps",
    "denominator",
    "memory_budget_mb",
    "yolo",
];

/// The largest number of bytes a stored DEFLATE block carries.
const STORED_BLOCK: usize = 65_535;

/// The number of bytes back a match may reach.
const WINDOW: usize = 32_768;

/// The bits of the hash table that locates a previous occurrence.
const HASH_BITS: usize = 15;

/// The shortest match DEFLATE carries.
const MIN_MATCH: usize = 3;

/// The longest match DEFLATE carries.
const MAX_MATCH: usize = 258;

/// The length of a match, the extra bits of its symbol and the value of those
/// extra bits, for the length a match of `length` bytes encodes as.
const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];

/// The extra bits a length symbol carries.
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// The shortest distance a distance symbol covers.
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// The extra bits a distance symbol carries.
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];

/// The file container encoding a written farbfeld frame uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Standard uncompressed farbfeld (`.ff`): 16-byte header followed
    /// immediately by raw row-major big-endian RGBA16 samples.
    Raw,
    /// Standard gzip-compressed farbfeld (`.ff.gz`): an RFC 1952 gzip stream
    /// wrapping the complete standard raw farbfeld file.
    Gzip,
    /// Standard zlib-compressed farbfeld (`.ff.zz`): an RFC 1950 zlib stream
    /// wrapping the complete standard raw farbfeld file.
    Zlib,
}

impl Encoding {
    /// The encoding a name chooses.
    pub fn from_name(name: &str) -> Option<Encoding> {
        match name {
            "raw" => Some(Encoding::Raw),
            "gzip" => Some(Encoding::Gzip),
            "zlib" => Some(Encoding::Zlib),
            _ => None,
        }
    }

    /// The name the encoding answers to.
    pub fn name(self) -> &'static str {
        match self {
            Encoding::Raw => "raw",
            Encoding::Gzip => "gzip",
            Encoding::Zlib => "zlib",
        }
    }

    /// The standard file extension (without leading dot) written for this encoding.
    pub fn extension(self) -> &'static str {
        match self {
            Encoding::Raw => EXTENSION,
            Encoding::Gzip => "ff.gz",
            Encoding::Zlib => "ff.zz",
        }
    }

    /// Whether this encoding wraps the farbfeld file in a DEFLATE container.
    pub fn is_compressed(self) -> bool {
        matches!(self, Encoding::Gzip | Encoding::Zlib)
    }
}

/// The sample depth a farbfeld picture carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitDepth {
    /// Sixteen bits per channel, the depth the format carries.
    Sixteen,
    /// Eight bits of precision held in the sixteen bit slots.
    Eight,
}

impl BitDepth {
    /// The depth a name chooses.
    pub fn from_name(name: &str) -> Option<BitDepth> {
        match name {
            "16" => Some(BitDepth::Sixteen),
            "8" => Some(BitDepth::Eight),
            _ => None,
        }
    }

    /// The bits one channel carries.
    pub fn bits(self) -> u16 {
        match self {
            BitDepth::Sixteen => 16,
            BitDepth::Eight => 8,
        }
    }
}

/// How a sample is moved between the sixteen bit code range and eight bit
/// precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conversion {
    /// The whole code range is scaled onto the whole destination range.
    Scale,
    /// The low bits are dropped, the fast rule a shift carries out.
    Shift,
}

impl Conversion {
    /// The rule a name chooses.
    pub fn from_name(name: &str) -> Option<Conversion> {
        match name {
            "scale" => Some(Conversion::Scale),
            "shift" => Some(Conversion::Shift),
            _ => None,
        }
    }

    /// The name the rule answers to.
    pub fn name(self) -> &'static str {
        match self {
            Conversion::Scale => "scale",
            Conversion::Shift => "shift",
        }
    }
}

/// Where the alpha of a written picture comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    /// The picture's own alpha plane, or opaque where it carries none.
    Source,
    /// Every pixel is written opaque.
    Opaque,
    /// The colour samples are divided by the alpha so the file carries
    /// straight alpha.
    Unpremultiply,
}

impl AlphaMode {
    /// The mode a name chooses.
    pub fn from_name(name: &str) -> Option<AlphaMode> {
        match name {
            "source" => Some(AlphaMode::Source),
            "opaque" => Some(AlphaMode::Opaque),
            "unpremultiply" => Some(AlphaMode::Unpremultiply),
            _ => None,
        }
    }

    /// The name the mode answers to.
    pub fn name(self) -> &'static str {
        match self {
            AlphaMode::Source => "source",
            AlphaMode::Opaque => "opaque",
            AlphaMode::Unpremultiply => "unpremultiply",
        }
    }
}

/// The settings that shape the written sequence and the read back movie.
#[derive(Clone, Debug)]
pub struct SequenceConfig {
    /// Payload encoding: standard raw farbfeld by default, or optional zlib.
    pub encoding: Encoding,
    /// The DEFLATE compression level when `encoding` is `Encoding::Zlib`
    /// (zero stores the bytes, 1 to 9 compresses them).
    pub compression: u32,
    /// Where the alpha of a written picture comes from.
    pub alpha: AlphaMode,
    /// The sample depth a written picture carries.
    pub bit_depth: BitDepth,
    /// How a sample is moved between depths.
    pub conversion: Conversion,
    /// The first frame of the sequence, counted from zero.
    pub frame_start: u64,
    /// The last frame of the sequence, counted from the first.
    pub frame_end: Option<u64>,
    /// The numerator of the frame rate of the sequence, zero for the rate of
    /// the source.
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
    /// The number of threads that write the frames, zero for automatic
    /// R16 mode-proportional sizing.
    pub workers: usize,
    /// In-flight frame queue depth for export, zero for automatic sizing
    /// bounded by the active RAM budget; uncapped in YOLO mode.
    pub queue_depth: usize,
    /// Optional explicit resident system-memory budget in MiB; zero follows
    /// the active R16 memory budget policy, and YOLO mode lifts the cap.
    pub memory_budget_mb: u64,
    /// Whether the run lifts software thread, queue, and memory caps.
    pub yolo: bool,
}

impl Default for SequenceConfig {
    fn default() -> Self {
        SequenceConfig {
            encoding: Encoding::Raw,
            compression: 6,
            alpha: AlphaMode::Source,
            bit_depth: BitDepth::Sixteen,
            conversion: Conversion::Scale,
            frame_start: 0,
            frame_end: None,
            fps_num: 0,
            fps_den: 1,
            prefix: "frame".to_owned(),
            start_number: 1,
            digits: 4,
            overwrite: false,
            workers: 0,
            queue_depth: 0,
            memory_budget_mb: 0,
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
        "import" => {
            let mut all = vec!["action"];
            all.extend_from_slice(IMPORT_FIELDS);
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
    if let Some(value) = fields.get("encoding") {
        let name = value
            .as_str()
            .ok_or("encoding must name the farbfeld file encoding (raw, gzip or zlib)")?;
        config.encoding = Encoding::from_name(name).ok_or_else(|| {
            format!("encoding {name} is not a farbfeld encoding; use raw, gzip or zlib")
        })?;
    }
    if let Some(value) = fields.get("compression") {
        let level = value
            .as_u64()
            .ok_or("compression must be the DEFLATE compression level")?;
        if level > 9 {
            return Err(format!(
                "compression {level} is not a DEFLATE level; use 0 to store the bytes or 1 to 9"
            ));
        }
        config.compression = level as u32;
    }
    if let Some(value) = fields.get("alpha") {
        let name = value
            .as_str()
            .ok_or("alpha must name where the alpha of a picture comes from")?;
        config.alpha = AlphaMode::from_name(name).ok_or_else(|| {
            format!(
                "alpha {name} is not an alpha mode; use source, opaque or unpremultiply"
            )
        })?;
    }
    if let Some(value) = fields.get("bit_depth") {
        let name = value
            .as_str()
            .ok_or("bit_depth must name the sample depth a picture carries")?;
        config.bit_depth = BitDepth::from_name(name)
            .ok_or_else(|| format!("bit_depth {name} is not a sample depth; use 8 or 16"))?;
    }
    if let Some(value) = fields.get("conversion") {
        let name = value
            .as_str()
            .ok_or("conversion must name how a sample is moved between depths")?;
        config.conversion = Conversion::from_name(name).ok_or_else(|| {
            format!("conversion {name} is not a conversion; use scale or shift")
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
        config.overwrite = value.as_bool().ok_or(
            "overwrite must say whether a file that is already there may be written again",
        )?;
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
    if let Some(value) = fields.get("queue_depth") {
        let queue_depth = value
            .as_u64()
            .ok_or("queue_depth must be the in-flight frame queue depth")?;
        if queue_depth > usize::MAX as u64 {
            return Err(format!(
                "queue_depth {queue_depth} is larger than this machine can hold"
            ));
        }
        config.queue_depth = queue_depth as usize;
    }
    if let Some(value) = fields.get("memory_budget_mb") {
        let budget_mb = value
            .as_u64()
            .ok_or("memory_budget_mb must be the resident memory budget in MiB")?;
        if budget_mb.checked_mul(BYTES_PER_MIB).is_none() {
            return Err(format!(
                "memory_budget_mb {budget_mb} overflows byte accounting"
            ));
        }
        config.memory_budget_mb = budget_mb;
    }
    if let Some(value) = fields.get("yolo") {
        config.yolo = value
            .as_bool()
            .ok_or("yolo must say whether the run is uncapped")?;
    }
    check_prefix(&config.prefix)?;
    let first_name_len = frame_file_name_len(
        &config.prefix,
        config.start_number,
        config.digits,
        config.encoding,
    );
    if first_name_len > MAX_FILENAME_BYTES as u64 {
        return Err(format!(
            "the frame file name length ({first_name_len} bytes for digits {} and prefix {:?}) is longer than the {MAX_FILENAME_BYTES}-byte file system limit",
            config.digits, config.prefix
        ));
    }
    Ok(config)
}

/// Number of base-10 digits required to format `number`.
fn decimal_digits(number: u64) -> usize {
    if number == 0 {
        1
    } else {
        (number.ilog10() as usize) + 1
    }
}

/// Computes the exact byte length of one frame file name without allocating.
pub fn frame_file_name_len(prefix: &str, number: u64, digits: u32, encoding: Encoding) -> u64 {
    let number_width = u64::from(digits).max(decimal_digits(number) as u64);
    (prefix.len() as u64)
        .saturating_add(number_width)
        .saturating_add(1)
        .saturating_add(encoding.extension().len() as u64)
}

/// Formats one frame file name for `encoding`, rejecting names longer than
/// `MAX_FILENAME_BYTES` before allocating the formatted `String`.
pub fn frame_file_name_for_encoding(
    prefix: &str,
    number: u64,
    digits: u32,
    encoding: Encoding,
) -> Result<String, String> {
    let length = frame_file_name_len(prefix, number, digits, encoding);
    if length > MAX_FILENAME_BYTES as u64 {
        return Err(format!(
            "the frame file name length ({length} bytes) is longer than the {MAX_FILENAME_BYTES}-byte file system limit"
        ));
    }
    let ext = encoding.extension();
    Ok(format!(
        "{prefix}{number:0width$}.{ext}",
        width = digits as usize
    ))
}

/// The file name one raw frame of the sequence is written under, checked
/// against the 255-byte filesystem limit before allocating.
#[allow(dead_code)]
pub fn frame_file_name(prefix: &str, number: u64, digits: u32) -> Result<String, String> {
    frame_file_name_for_encoding(prefix, number, digits, Encoding::Raw)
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

// ---------------------------------------------------------------------------
// The zlib stream
// ---------------------------------------------------------------------------

/// A DEFLATE bit sink. DEFLATE packs its fields least significant bit first
/// and its Huffman codes most significant bit first, so the two writers below
/// differ only in the order they hand bits over.
struct BitSink {
    bytes: Vec<u8>,
    accumulator: u32,
    held: u8,
}

impl BitSink {
    fn new(capacity: usize) -> Self {
        BitSink {
            bytes: Vec::with_capacity(capacity),
            accumulator: 0,
            held: 0,
        }
    }

    /// Appends the low `count` bits of `value`, least significant bit first.
    fn bits(&mut self, value: u32, count: u8) {
        self.accumulator |= (value & ((1u32 << count) - 1)) << self.held;
        self.held += count;
        while self.held >= 8 {
            self.bytes.push((self.accumulator & 0xFF) as u8);
            self.accumulator >>= 8;
            self.held -= 8;
        }
    }

    /// Appends a Huffman code, most significant bit first.
    fn code(&mut self, code: u32, count: u8) {
        for shift in (0..count).rev() {
            self.bits((code >> shift) & 1, 1);
        }
    }

    /// Closes the sink and hands over the bytes.
    fn finish(mut self) -> Vec<u8> {
        if self.held > 0 {
            self.bytes.push((self.accumulator & 0xFF) as u8);
        }
        self.bytes
    }
}

/// The fixed-Huffman code and length of a literal or length symbol.
fn fixed_code(symbol: usize) -> (u32, u8) {
    match symbol {
        0..=143 => (0x30 + symbol as u32, 8),
        144..=255 => (0x190 + (symbol - 144) as u32, 9),
        256..=279 => ((symbol - 256) as u32, 7),
        _ => (0xC0 + (symbol - 280) as u32, 8),
    }
}

/// The length symbol, its extra bits and the value of those extra bits for a
/// match of `length` bytes.
fn length_symbol(length: usize) -> (usize, u8, u16) {
    let mut slot = 0usize;
    for (index, &base) in LENGTH_BASE.iter().enumerate() {
        if base <= length {
            slot = index;
        } else {
            break;
        }
    }
    (
        257 + slot,
        LENGTH_EXTRA[slot],
        (length - LENGTH_BASE[slot]) as u16,
    )
}

/// The distance symbol, its extra bits and the value of those extra bits for a
/// match that reaches `distance` bytes back.
fn distance_symbol(distance: usize) -> (usize, u8, u16) {
    let mut slot = 0usize;
    for (index, &base) in DIST_BASE.iter().enumerate() {
        if base <= distance {
            slot = index;
        } else {
            break;
        }
    }
    (slot, DIST_EXTRA[slot], (distance - DIST_BASE[slot]) as u16)
}

/// The length of the hash chain a compression level walks. Level zero stores
/// the bytes and never searches; every higher level searches further.
fn chain_length(level: u32) -> usize {
    match level {
        1 => 1,
        2 => 4,
        3 => 8,
        4 => 16,
        5 => 32,
        6 => 64,
        7 => 128,
        8 => 256,
        _ => 512,
    }
}

/// Whether a compression level takes a lazy match, deferring a short match to
/// look for a longer one at the next byte.
fn lazy_match(level: u32) -> bool {
    level >= 5
}

/// Locates the matches of one picture.
struct MatchFinder<'a> {
    raw: &'a [u8],
    head: Vec<usize>,
    prev: Vec<usize>,
}

impl<'a> MatchFinder<'a> {
    fn new(raw: &'a [u8]) -> Self {
        MatchFinder {
            raw,
            head: vec![usize::MAX; 1 << HASH_BITS],
            prev: vec![usize::MAX; WINDOW],
        }
    }

    /// The hash of the three bytes at `pos`.
    fn hash(&self, pos: usize) -> usize {
        (((usize::from(self.raw[pos]) << 5)
            ^ (usize::from(self.raw[pos + 1]) << 2)
            ^ usize::from(self.raw[pos + 2]))
            .wrapping_mul(2_654_435_761))
            & ((1 << HASH_BITS) - 1)
    }

    /// Records `pos` as the newest place that starts with the same three bytes.
    fn insert(&mut self, pos: usize) {
        let slot = self.hash(pos);
        self.prev[pos % WINDOW] = self.head[slot];
        self.head[slot] = pos;
    }

    /// The longest match at `pos` within `chain` previous occurrences, and the
    /// distance it reaches back.
    fn search(&self, pos: usize, chain: usize) -> (usize, usize) {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let longest = (self.raw.len() - pos).min(MAX_MATCH);
        let mut candidate = self.head[self.hash(pos)];
        let mut walked = 0usize;
        while candidate != usize::MAX && walked < chain {
            // The position itself was just recorded, and a match that reaches
            // zero bytes back is no match at all.
            if candidate == pos {
                candidate = self.prev[candidate % WINDOW];
                continue;
            }
            walked += 1;
            // A slot the ring has reused can name a place ahead of `pos`, and
            // one the window has left behind cannot be reached any more.
            let Some(dist) = pos.checked_sub(candidate) else {
                break;
            };
            if dist > WINDOW {
                break;
            }
            let mut len = 0usize;
            while len < longest && self.raw[candidate + len] == self.raw[pos + len] {
                len += 1;
            }
            if len > best_len {
                best_len = len;
                best_dist = dist;
                if len >= longest {
                    break;
                }
            }
            candidate = self.prev[candidate % WINDOW];
        }
        // The stride one and stride three runs a flat picture is full of are
        // cheaper to walk than to hash.
        for stride in [1usize, 3usize] {
            if pos >= stride {
                let mut len = 0usize;
                while len < longest && self.raw[pos - stride + len] == self.raw[pos + len] {
                    len += 1;
                }
                if len > best_len && len >= MIN_MATCH {
                    best_len = len;
                    best_dist = stride;
                }
            }
        }
        (best_len, best_dist)
    }
}

/// Compresses `raw` into RFC 1951 stored blocks, the level zero stream.
fn stored_deflate(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + raw.len() / STORED_BLOCK * 5 + 8);
    let mut pos = 0usize;
    loop {
        let take = (raw.len() - pos).min(STORED_BLOCK);
        let last = pos + take >= raw.len();
        // A stored block begins at a byte boundary, so the header is one byte
        // of the final flag and the two bit block type, then the length and
        // its complement, then the bytes themselves.
        out.push(if last { 1 } else { 0 });
        out.extend_from_slice(&(take as u16).to_le_bytes());
        out.extend_from_slice(&(!(take as u16)).to_le_bytes());
        out.extend_from_slice(&raw[pos..pos + take]);
        pos += take;
        if last {
            return out;
        }
    }
}

/// Compresses `raw` into one RFC 1951 fixed-Huffman block. The compression
/// level decides how far the match search reaches and whether a short match
/// is deferred, so a higher level writes a smaller stream.
fn fixed_deflate(raw: &[u8], level: u32) -> Vec<u8> {
    let mut sink = BitSink::new(raw.len() / 2 + 64);
    // BFINAL = 1, BTYPE = 01, the fixed Huffman codes.
    sink.bits(1, 1);
    sink.bits(1, 2);
    let mut finder = MatchFinder::new(raw);
    let chain = chain_length(level);
    let lazy = lazy_match(level);
    let mut pos = 0usize;
    while pos < raw.len() {
        let (mut best_len, mut best_dist) = (0usize, 0usize);
        if pos + MIN_MATCH <= raw.len() {
            finder.insert(pos);
            let found = finder.search(pos, chain);
            best_len = found.0;
            best_dist = found.1;
            // A short match may be the first half of a longer one that starts
            // at the next byte, so a higher level looks before it commits.
            if lazy && best_len >= MIN_MATCH && best_len < 8 && pos + MIN_MATCH + 1 <= raw.len() {
                let deferred = finder.search(pos + 1, chain);
                if deferred.0 > best_len {
                    let (code, bits) = fixed_code(raw[pos] as usize);
                    sink.code(code, bits);
                    pos += 1;
                    continue;
                }
            }
        }
        if best_len >= MIN_MATCH {
            let (symbol, extra, value) = length_symbol(best_len);
            let (code, bits) = fixed_code(symbol);
            sink.code(code, bits);
            if extra > 0 {
                sink.bits(u32::from(value), extra);
            }
            let (symbol, extra, value) = distance_symbol(best_dist);
            sink.code(symbol as u32, 5);
            if extra > 0 {
                sink.bits(u32::from(value), extra);
            }
            for step in 1..best_len {
                if pos + step + MIN_MATCH <= raw.len() {
                    finder.insert(pos + step);
                }
            }
            pos += best_len;
        } else {
            let (code, bits) = fixed_code(raw[pos] as usize);
            sink.code(code, bits);
            pos += 1;
        }
    }
    let (code, bits) = fixed_code(256);
    sink.code(code, bits);
    sink.finish()
}

/// Compresses `raw` into a complete RFC 1950 zlib stream at `level`.
fn zlib_stream(raw: &[u8], level: u32) -> Vec<u8> {
    let deflate = if level == 0 {
        stored_deflate(raw)
    } else {
        fixed_deflate(raw, level)
    };
    let mut stream = Vec::with_capacity(deflate.len() + 6);
    // CMF = 0x78 (DEFLATE, 32 KiB window); FLG encodes check bits and FLEVEL.
    stream.extend_from_slice(if level == 0 {
        &[0x78u8, 0x01]
    } else {
        &[0x78u8, 0x9C]
    });
    stream.extend_from_slice(&deflate);
    stream.extend_from_slice(&adler32(raw).to_be_bytes());
    stream
}

/// Compresses `raw` into a complete RFC 1952 gzip stream at `level`.
///
/// The header carries deterministic metadata (`MTIME = 0`, `OS = 0xFF`) so
/// identical pictures always produce identical bytes with no timestamps.
fn gzip_stream(raw: &[u8], level: u32) -> Vec<u8> {
    let deflate = if level == 0 {
        stored_deflate(raw)
    } else {
        fixed_deflate(raw, level)
    };
    let xfl = match level {
        9 => 2u8,
        1 => 4u8,
        _ => 0u8,
    };
    let mut stream = Vec::with_capacity(10 + deflate.len() + 8);
    stream.extend_from_slice(&[0x1Fu8, 0x8B, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, xfl, 0xFF]);
    stream.extend_from_slice(&deflate);
    stream.extend_from_slice(&crc32(raw).to_le_bytes());
    stream.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    stream
}

// ---------------------------------------------------------------------------
// Streaming bounded RFC 1951 / 1952 / 1950 reader
// ---------------------------------------------------------------------------

/// Maximum bytes allowed in optional RFC 1952 gzip header metadata fields
/// (`FNAME` or `FCOMMENT`).
const MAX_GZIP_META_BYTES: usize = 65_536;

/// Order of code-length alphabet symbols in RFC 1951 dynamic Huffman blocks.
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Streaming LSB-first bit reader backed by a fixed-size `BufReader`.
struct StreamBitReader<R: Read> {
    inner: BufReader<R>,
    buf: u64,
    bits: u32,
}

impl<R: Read> StreamBitReader<R> {
    fn from_buf_reader(inner: BufReader<R>) -> Self {
        Self {
            inner,
            buf: 0,
            bits: 0,
        }
    }

    fn fill_byte(&mut self) -> Result<(), String> {
        let mut byte = [0u8; 1];
        self.inner
            .read_exact(&mut byte)
            .map_err(|_| "unexpected end of compressed farbfeld stream".to_owned())?;
        self.buf |= u64::from(byte[0]) << self.bits;
        self.bits += 8;
        Ok(())
    }

    fn read_bit(&mut self) -> Result<u32, String> {
        if self.bits == 0 {
            self.fill_byte()?;
        }
        let bit = (self.buf & 1) as u32;
        self.buf >>= 1;
        self.bits -= 1;
        Ok(bit)
    }

    fn read_bits(&mut self, count: u32) -> Result<u32, String> {
        while self.bits < count {
            self.fill_byte()?;
        }
        let mask = if count == 32 {
            u32::MAX
        } else {
            (1u32 << count) - 1
        };
        let value = (self.buf as u32) & mask;
        self.buf >>= count;
        self.bits -= count;
        Ok(value)
    }

    fn align_to_byte(&mut self) {
        let discard = self.bits % 8;
        if discard > 0 {
            self.buf >>= discard;
            self.bits -= discard;
        }
    }

    fn read_exact_aligned(&mut self, dst: &mut [u8]) -> Result<(), String> {
        debug_assert_eq!(self.bits % 8, 0);
        let mut index = 0usize;
        while index < dst.len() && self.bits >= 8 {
            dst[index] = (self.buf & 0xFF) as u8;
            self.buf >>= 8;
            self.bits -= 8;
            index += 1;
        }
        if index < dst.len() {
            self.inner
                .read_exact(&mut dst[index..])
                .map_err(|_| "unexpected end of compressed farbfeld stream".to_owned())?;
        }
        Ok(())
    }

    fn has_trailing_bytes(&mut self) -> Result<bool, String> {
        self.align_to_byte();
        if self.bits >= 8 {
            return Ok(true);
        }
        let mut probe = [0u8; 1];
        match self.inner.read(&mut probe) {
            Ok(0) => Ok(false),
            Ok(_) => Ok(true),
            Err(e) => Err(format!("checking end of compressed farbfeld stream: {e}")),
        }
    }
}

/// Canonical RFC 1951 Huffman table.
struct HuffmanTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err("DEFLATE Huffman code length exceeds 15 bits".to_owned());
            }
            if len > 0 {
                counts[usize::from(len)] = counts[usize::from(len)]
                    .checked_add(1)
                    .ok_or("DEFLATE Huffman table overflow")?;
            }
        }
        let mut left: i32 = 1;
        for &count in &counts[1..=15] {
            left <<= 1;
            left -= i32::from(count);
            if left < 0 {
                return Err("oversubscribed DEFLATE Huffman tree".to_owned());
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for len in 1..=15 {
            offsets[len] = total;
            total = total
                .checked_add(counts[len])
                .ok_or("DEFLATE Huffman table overflow")?;
        }
        let mut symbols = vec![0u16; usize::from(total)];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = usize::from(offsets[usize::from(len)]);
                symbols[idx] = symbol as u16;
                offsets[usize::from(len)] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn fixed_lit_len() -> Result<Self, String> {
        let mut lengths = [0u8; 288];
        lengths[0..=143].fill(8);
        lengths[144..=255].fill(9);
        lengths[256..=279].fill(7);
        lengths[280..=287].fill(8);
        Self::build(&lengths)
    }

    fn fixed_dist() -> Result<Self, String> {
        Self::build(&[5u8; 32])
    }

    fn decode<R: Read>(&self, bits: &mut StreamBitReader<R>) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for &count in &self.counts[1..=15] {
            code |= bits.read_bit()? as i32;
            let count = i32::from(count);
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("invalid DEFLATE Huffman code".to_owned())
    }
}

/// Decodes dynamic Huffman tables for an RFC 1951 block (BTYPE = 2).
fn dynamic_huffman_tables<R: Read>(
    bits: &mut StreamBitReader<R>,
) -> Result<(HuffmanTable, HuffmanTable), String> {
    let hlit = bits.read_bits(5)? as usize + 257;
    let hdist = bits.read_bits(5)? as usize + 1;
    let hclen = bits.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err("invalid DEFLATE dynamic Huffman header counts".to_owned());
    }
    let mut cl_lengths = [0u8; 19];
    for idx in 0..hclen {
        cl_lengths[CODE_LENGTH_ORDER[idx]] = bits.read_bits(3)? as u8;
    }
    let cl_table = HuffmanTable::build(&cl_lengths)?;
    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_table.decode(bits)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths
                    .last()
                    .ok_or("DEFLATE repeat code with no previous length")?;
                let repeat = bits.read_bits(2)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err("DEFLATE code length repeat overflows table".to_owned());
                }
                for _ in 0..repeat {
                    lengths.push(prev);
                }
            }
            17 => {
                let repeat = bits.read_bits(3)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err("DEFLATE zero repeat overflows table".to_owned());
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = bits.read_bits(7)? as usize + 11;
                if lengths.len() + repeat > total {
                    return Err("DEFLATE long zero repeat overflows table".to_owned());
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            _ => return Err("invalid DEFLATE code length symbol".to_owned()),
        }
    }
    Ok((
        HuffmanTable::build(&lengths[..hlit])?,
        HuffmanTable::build(&lengths[hlit..])?,
    ))
}

/// Inflates an RFC 1951 DEFLATE stream from `bits`.
///
/// When `stop_at_max` is `true`, returns immediately once `max_output` bytes
/// have been decoded (used for bounded 16-byte header probes). When
/// `stop_at_max` is `false`, requires the entire stream to expand to exactly
/// `max_output` bytes and refuses any output beyond `max_output`.
fn inflate_deflate<R: Read>(
    bits: &mut StreamBitReader<R>,
    max_output: usize,
    stop_at_max: bool,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(max_output)
        .map_err(|e| format!("could not reserve {max_output} bytes for farbfeld inflate: {e}"))?;
    loop {
        let bfinal = bits.read_bit()?;
        let btype = bits.read_bits(2)?;
        match btype {
            0 => {
                bits.align_to_byte();
                let mut hdr = [0u8; 4];
                bits.read_exact_aligned(&mut hdr)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                if (len ^ nlen) != 0xFFFF {
                    return Err("corrupt stored DEFLATE block length complement".to_owned());
                }
                if stop_at_max {
                    let take = len.min(max_output - out.len());
                    let start = out.len();
                    out.resize(start + take, 0);
                    bits.read_exact_aligned(&mut out[start..start + take])?;
                    if out.len() >= max_output {
                        return Ok(out);
                    }
                } else {
                    if out.len().saturating_add(len) > max_output {
                        return Err(
                            "compressed farbfeld stream exceeds declared picture size".to_owned()
                        );
                    }
                    let start = out.len();
                    out.resize(start + len, 0);
                    bits.read_exact_aligned(&mut out[start..start + len])?;
                }
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    (HuffmanTable::fixed_lit_len()?, HuffmanTable::fixed_dist()?)
                } else {
                    dynamic_huffman_tables(bits)?
                };
                loop {
                    let sym = lit_table.decode(bits)? as usize;
                    if sym < 256 {
                        if out.len() >= max_output {
                            if stop_at_max {
                                return Ok(out);
                            }
                            return Err(
                                "compressed farbfeld stream exceeds declared picture size"
                                    .to_owned(),
                            );
                        }
                        out.push(sym as u8);
                        if stop_at_max && out.len() == max_output {
                            return Ok(out);
                        }
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let l_idx = sym - 257;
                        let length = LENGTH_BASE[l_idx]
                            + bits.read_bits(u32::from(LENGTH_EXTRA[l_idx]))? as usize;
                        let d_sym = dist_table.decode(bits)? as usize;
                        if d_sym >= 30 {
                            return Err("invalid DEFLATE distance symbol".to_owned());
                        }
                        let dist = DIST_BASE[d_sym]
                            + bits.read_bits(u32::from(DIST_EXTRA[d_sym]))? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("DEFLATE back-reference exceeds decoded window".to_owned());
                        }
                        if stop_at_max {
                            let take = length.min(max_output - out.len());
                            for _ in 0..take {
                                let byte = out[out.len() - dist];
                                out.push(byte);
                            }
                            if out.len() >= max_output {
                                return Ok(out);
                            }
                        } else {
                            if out.len().saturating_add(length) > max_output {
                                return Err(
                                    "compressed farbfeld stream exceeds declared picture size"
                                        .to_owned(),
                                );
                            }
                            for _ in 0..length {
                                let byte = out[out.len() - dist];
                                out.push(byte);
                            }
                        }
                    } else {
                        return Err("reserved DEFLATE literal/length code".to_owned());
                    }
                }
            }
            _ => return Err("reserved DEFLATE block type 3".to_owned()),
        }
        if bfinal == 1 {
            break;
        }
    }
    if out.len() != max_output {
        return Err(format!(
            "compressed farbfeld stream expanded to {} bytes, expected {max_output}",
            out.len()
        ));
    }
    Ok(out)
}

/// Validates and skips the remainder of an RFC 1952 gzip header after its
/// `[0x1F, 0x8B]` magic bytes have been read.
fn skip_gzip_header<R: Read>(reader: &mut BufReader<R>) -> Result<(), String> {
    let mut rest = [0u8; 8];
    reader
        .read_exact(&mut rest)
        .map_err(|_| "truncated gzip header".to_owned())?;
    let cm = rest[0];
    let flg = rest[1];
    if cm != 8 {
        return Err(format!("unsupported gzip compression method {cm}"));
    }
    if (flg & 0xE0) != 0 {
        return Err("gzip header sets reserved flag bits".to_owned());
    }
    // FEXTRA
    if (flg & 0x04) != 0 {
        let mut xlen_bytes = [0u8; 2];
        reader
            .read_exact(&mut xlen_bytes)
            .map_err(|_| "truncated gzip FEXTRA length".to_owned())?;
        let xlen = u64::from(u16::from_le_bytes(xlen_bytes));
        let skipped = io::copy(&mut reader.by_ref().take(xlen), &mut io::sink())
            .map_err(|e| format!("reading gzip FEXTRA: {e}"))?;
        if skipped != xlen {
            return Err("truncated gzip FEXTRA field".to_owned());
        }
    }
    // FNAME and FCOMMENT are NUL-terminated strings.
    for (flag, label) in [(0x08u8, "FNAME"), (0x10u8, "FCOMMENT")] {
        if (flg & flag) != 0 {
            let mut count = 0usize;
            let mut byte = [0u8; 1];
            loop {
                reader
                    .read_exact(&mut byte)
                    .map_err(|_| format!("truncated gzip {label} field"))?;
                if byte[0] == 0 {
                    break;
                }
                count += 1;
                if count > MAX_GZIP_META_BYTES {
                    return Err(format!(
                        "gzip {label} field exceeds {MAX_GZIP_META_BYTES} bytes"
                    ));
                }
            }
        }
    }
    // FHCRC
    if (flg & 0x02) != 0 {
        let mut crc16 = [0u8; 2];
        reader
            .read_exact(&mut crc16)
            .map_err(|_| "truncated gzip header CRC16".to_owned())?;
    }
    Ok(())
}

/// Whether two bytes form a valid RFC 1950 DEFLATE zlib header without a preset
/// dictionary.
fn is_valid_zlib_header(cmf: u8, flg: u8) -> bool {
    (cmf & 0x0F) == 8
        && (cmf >> 4) <= 7
        && (((u16::from(cmf) << 8) | u16::from(flg)) % 31 == 0)
        && (flg & 0x20) == 0
}

/// Conservative upper bound on the byte length of a valid compressed `.ff.gz`
/// or `.ff.zz` file for a raw farbfeld file of `raw_file_bytes` bytes (stored
/// DEFLATE worst-case framing plus generous gzip metadata allowance).
fn max_compressed_file_bytes(raw_file_bytes: u64) -> u64 {
    let stored_blocks = raw_file_bytes / STORED_BLOCK as u64 + 1;
    raw_file_bytes
        .saturating_add(stored_blocks.saturating_mul(5))
        .saturating_add(65_536)
}

/// Container framing detected on a farbfeld input file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContainerKind {
    Raw,
    Gzip,
    Zlib,
}

/// Validated metadata obtained before allocating frame pixel memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileHeader {
    kind: ContainerKind,
    width: u32,
    height: u32,
    file_bytes: u64,
}

/// Validates a 16-byte raw farbfeld header and returns `(width, height)`.
fn parse_farbfeld_header(header: &[u8; 16], path: &Path) -> Result<(u32, u32), String> {
    if &header[0..8] != b"farbfeld" {
        return Err(format!(
            "{} does not open with the farbfeld magic",
            path.display()
        ));
    }
    let width = u32::from_be_bytes([header[8], header[9], header[10], header[11]]);
    let height = u32::from_be_bytes([header[12], header[13], header[14], header[15]]);
    if width == 0 || height == 0 {
        return Err(format!(
            "{} carries a {}x{} picture",
            path.display(),
            width,
            height
        ));
    }
    Ok((width, height))
}

/// Computes the exact byte size of a standard raw farbfeld file (`16 + w*h*8`).
fn expected_raw_file_bytes(width: u32, height: u32, path: &Path) -> Result<u64, String> {
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(8))
        .and_then(|payload| payload.checked_add(16))
        .ok_or_else(|| format!("{} carries a picture too large to expand", path.display()))
}

/// Inspects a farbfeld file (`.ff`, `.ff.gz`, or `.ff.zz`) without reading or
/// allocating its pixel payload, verifying header magic, non-zero dimensions,
/// and exact/bounded on-disk file length.
fn inspect_file(path: &Path) -> Result<FileHeader, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_bytes = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let mut prefix = [0u8; 2];
    if file.read_exact(&mut prefix).is_err() {
        return Err(format!(
            "{} is shorter than a farbfeld header",
            path.display()
        ));
    }
    if &prefix == b"fa" {
        let mut header = [0u8; 16];
        header[0..2].copy_from_slice(&prefix);
        if file.read_exact(&mut header[2..16]).is_err() {
            return Err(format!(
                "{} is shorter than a farbfeld header",
                path.display()
            ));
        }
        let (width, height) = parse_farbfeld_header(&header, path)?;
        let expected_total = expected_raw_file_bytes(width, height, path)?;
        if file_bytes < expected_total {
            return Err(format!(
                "{} is truncated: expected {expected_total} bytes for {width}x{height} standard raw farbfeld, got {file_bytes}",
                path.display()
            ));
        }
        if file_bytes > expected_total {
            return Err(format!(
                "{} has {} unexpected trailing bytes beyond the {expected_total}-byte {width}x{height} standard raw farbfeld picture",
                path.display(),
                file_bytes - expected_total
            ));
        }
        return Ok(FileHeader {
            kind: ContainerKind::Raw,
            width,
            height,
            file_bytes,
        });
    }
    if prefix == [0x1F, 0x8B] {
        let mut reader = BufReader::with_capacity(
            STREAM_BUF_BYTES,
            file.take(MAX_HEADER_PROBE_BYTES),
        );
        skip_gzip_header(&mut reader).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut bits = StreamBitReader::from_buf_reader(reader);
        let probed = inflate_deflate(&mut bits, 16, true)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let header: [u8; 16] = probed.try_into().map_err(|_| {
            format!(
                "{} expands to fewer than 16 farbfeld header bytes",
                path.display()
            )
        })?;
        let (width, height) = parse_farbfeld_header(&header, path)?;
        let expected_total = expected_raw_file_bytes(width, height, path)?;
        let max_bytes = max_compressed_file_bytes(expected_total);
        if file_bytes > max_bytes {
            return Err(format!(
                "{} is {file_bytes} bytes on disk, exceeding the {max_bytes}-byte limit for a gzip-compressed {width}x{height} farbfeld picture",
                path.display()
            ));
        }
        return Ok(FileHeader {
            kind: ContainerKind::Gzip,
            width,
            height,
            file_bytes,
        });
    }
    if is_valid_zlib_header(prefix[0], prefix[1]) {
        let reader = BufReader::with_capacity(
            STREAM_BUF_BYTES,
            file.take(MAX_HEADER_PROBE_BYTES),
        );
        let mut bits = StreamBitReader::from_buf_reader(reader);
        let probed = inflate_deflate(&mut bits, 16, true)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let header: [u8; 16] = probed.try_into().map_err(|_| {
            format!(
                "{} expands to fewer than 16 farbfeld header bytes",
                path.display()
            )
        })?;
        let (width, height) = parse_farbfeld_header(&header, path)?;
        let expected_total = expected_raw_file_bytes(width, height, path)?;
        let max_bytes = max_compressed_file_bytes(expected_total);
        if file_bytes > max_bytes {
            return Err(format!(
                "{} is {file_bytes} bytes on disk, exceeding the {max_bytes}-byte limit for a zlib-compressed {width}x{height} farbfeld picture",
                path.display()
            ));
        }
        return Ok(FileHeader {
            kind: ContainerKind::Zlib,
            width,
            height,
            file_bytes,
        });
    }
    if file_bytes < 16 {
        Err(format!(
            "{} is shorter than a farbfeld header",
            path.display()
        ))
    } else {
        Err(format!(
            "{} does not open with the farbfeld magic",
            path.display()
        ))
    }
}

// ---------------------------------------------------------------------------
// The farbfeld file
// ---------------------------------------------------------------------------

/// The picture a farbfeld file holds: its size and its samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarbfeldFile {
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// The red, green, blue and alpha sample of every pixel, one group of four
    /// per pixel, row after row from the top down.
    pub samples: Vec<u16>,
}

impl FarbfeldFile {
    /// The picture as a sixteen bit picture with an alpha plane.
    pub fn picture(&self) -> Result<crate::time_remap::Picture, String> {
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or("the farbfeld picture is too large to hold")?;
        let mut colours = Vec::new();
        colours
            .try_reserve_exact(pixels)
            .map_err(|e| format!("could not reserve farbfeld colour buffer: {e}"))?;
        let mut alpha = Vec::new();
        alpha
            .try_reserve_exact(pixels)
            .map_err(|e| format!("could not reserve farbfeld alpha buffer: {e}"))?;
        for group in self.samples.chunks_exact(4) {
            colours.push(crate::time_remap::Colour::new(group[0], group[1], group[2]));
            alpha.push(group[3]);
        }
        crate::time_remap::Picture::with_alpha(self.width, self.height, colours, Some(alpha))
            .map_err(|e| e.to_string())
    }
}

/// Writes one picture as a standard raw farbfeld file.
///
/// The format carries the 8-byte `"farbfeld"` magic, big-endian 32-bit width
/// and height, and immediately thereafter the raw big-endian 16-bit red,
/// green, blue and alpha samples of every pixel, row after row from top to
/// bottom (`16 + width * height * 8` bytes).
pub fn encode_farbfeld(width: u32, height: u32, samples: &[u16]) -> Result<Vec<u8>, String> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("the picture is too large to write")?;
    if width == 0 || height == 0 {
        return Err("the picture has no pixels".to_owned());
    }
    let expected_samples = pixels
        .checked_mul(4)
        .ok_or("the picture is too large to write")?;
    if samples.len() != expected_samples {
        return Err(format!(
            "the picture carries {} samples but {pixels} pixels need {expected_samples}",
            samples.len(),
        ));
    }
    let raw_bytes = expected_samples
        .checked_mul(2)
        .ok_or("the picture is too large to write")?;
    let mut out = Vec::with_capacity(16 + raw_bytes);
    out.extend_from_slice(b"farbfeld");
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&height.to_be_bytes());
    for sample in samples {
        out.extend_from_slice(&sample.to_be_bytes());
    }
    Ok(out)
}

/// Writes one picture as a standard farbfeld file using the selected container
/// encoding.
///
/// - `Encoding::Raw` produces a standard `.ff` file (`16 + width * height * 8`
///   bytes).
/// - `Encoding::Gzip` wraps the complete standard `.ff` file in an RFC 1952
///   gzip stream (`.ff.gz`) at `compression` (`0` stored, `1..=9` compressed).
/// - `Encoding::Zlib` wraps the complete standard `.ff` file in an RFC 1950
///   zlib stream (`.ff.zz`) at `compression` (`0` stored, `1..=9` compressed).
pub fn encode_farbfeld_with_encoding(
    width: u32,
    height: u32,
    samples: &[u16],
    encoding: Encoding,
    compression: u32,
) -> Result<Vec<u8>, String> {
    let raw_file = encode_farbfeld(width, height, samples)?;
    match encoding {
        Encoding::Raw => Ok(raw_file),
        Encoding::Gzip => Ok(gzip_stream(&raw_file, compression)),
        Encoding::Zlib => Ok(zlib_stream(&raw_file, compression)),
    }
}

/// Reads one farbfeld file (`.ff`, `.ff.gz`, or `.ff.zz`) while bounding all
/// reads and allocations against the header and optional `memory_ceiling`
/// before allocating sample memory.
fn read_bounded(path: &Path, memory_ceiling: Option<u64>) -> Result<FarbfeldFile, String> {
    let info = inspect_file(path)?;
    let expected_total_u64 = expected_raw_file_bytes(info.width, info.height, path)?;
    let expected_payload_u64 = expected_total_u64 - 16;
    let expected_total = usize::try_from(expected_total_u64)
        .map_err(|_| format!("{} carries a picture too large to expand", path.display()))?;
    let expected_samples = usize::try_from(expected_payload_u64 / 2)
        .map_err(|_| format!("{} carries a picture too large to expand", path.display()))?;

    if let Some(ceiling) = memory_ceiling {
        let required_bytes = match info.kind {
            ContainerKind::Raw => expected_payload_u64,
            ContainerKind::Gzip | ContainerKind::Zlib => {
                expected_payload_u64.saturating_mul(2).saturating_add(16)
            }
        };
        if required_bytes > ceiling {
            return Err(format!(
                "{}: decoding {}x{} farbfeld requires {required_bytes} bytes of resident memory, which exceeds the active memory budget of {ceiling} bytes",
                path.display(),
                info.width,
                info.height
            ));
        }
    }

    match info.kind {
        ContainerKind::Raw => {
            let mut file =
                fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut header = [0u8; 16];
            file.read_exact(&mut header)
                .map_err(|_| format!("{} is shorter than a farbfeld header", path.display()))?;
            let (width, height) = parse_farbfeld_header(&header, path)?;
            if (width, height) != (info.width, info.height) {
                return Err(format!(
                    "{} changed dimensions while being read",
                    path.display()
                ));
            }
            let mut samples = Vec::new();
            samples.try_reserve_exact(expected_samples).map_err(|e| {
                format!(
                    "{}: could not reserve memory for {width}x{height} farbfeld samples: {e}",
                    path.display()
                )
            })?;
            let mut limited = file.take(expected_payload_u64);
            let mut chunk = [0u8; 16 * 1024];
            let mut pending: Option<u8> = None;
            let mut read_bytes = 0u64;
            loop {
                let got = limited
                    .read(&mut chunk)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                if got == 0 {
                    break;
                }
                read_bytes += got as u64;
                let mut slice = &chunk[..got];
                if let Some(hi) = pending.take() {
                    samples.push(u16::from_be_bytes([hi, slice[0]]));
                    slice = &slice[1..];
                }
                let pairs = slice.chunks_exact(2);
                let rem = pairs.remainder();
                for pair in pairs {
                    samples.push(u16::from_be_bytes([pair[0], pair[1]]));
                }
                if let Some(&byte) = rem.first() {
                    pending = Some(byte);
                }
            }
            if read_bytes != expected_payload_u64 || pending.is_some() || samples.len() != expected_samples {
                return Err(format!(
                    "{} is truncated: expected {expected_payload_u64} raw farbfeld payload bytes, got {read_bytes}",
                    path.display()
                ));
            }
            let mut extra = [0u8; 1];
            let inner = limited.into_inner();
            if inner
                .take(1)
                .read(&mut extra)
                .map_err(|e| format!("{}: {e}", path.display()))?
                > 0
            {
                return Err(format!(
                    "{} has unexpected trailing bytes beyond its {width}x{height} raw farbfeld payload",
                    path.display()
                ));
            }
            Ok(FarbfeldFile {
                width,
                height,
                samples,
            })
        }
        ContainerKind::Gzip => {
            let max_bytes = max_compressed_file_bytes(expected_total_u64);
            let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut reader = BufReader::with_capacity(
                STREAM_BUF_BYTES,
                file.take(max_bytes.saturating_add(1)),
            );
            let mut magic = [0u8; 2];
            reader
                .read_exact(&mut magic)
                .map_err(|_| format!("{}: truncated gzip header", path.display()))?;
            if magic != [0x1F, 0x8B] {
                return Err(format!("{}: invalid gzip magic", path.display()));
            }
            skip_gzip_header(&mut reader).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut bits = StreamBitReader::from_buf_reader(reader);
            let raw = inflate_deflate(&mut bits, expected_total, false)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            bits.align_to_byte();
            let mut trailer = [0u8; 8];
            bits.read_exact_aligned(&mut trailer)
                .map_err(|e| format!("{}: truncated gzip trailer ({e})", path.display()))?;
            let expected_crc =
                u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
            let expected_isize =
                u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
            if crc32(&raw) != expected_crc {
                return Err(format!("{}: gzip CRC-32 checksum mismatch", path.display()));
            }
            if (raw.len() as u32) != expected_isize {
                return Err(format!(
                    "{}: gzip ISIZE mismatch (expected {}, got {})",
                    path.display(),
                    expected_isize,
                    raw.len() as u32
                ));
            }
            if bits
                .has_trailing_bytes()
                .map_err(|e| format!("{}: {e}", path.display()))?
            {
                return Err(format!(
                    "{}: unexpected trailing bytes after gzip stream",
                    path.display()
                ));
            }
            let header: [u8; 16] = raw[0..16].try_into().expect("raw has at least 16 bytes");
            let (width, height) = parse_farbfeld_header(&header, path)?;
            if (width, height) != (info.width, info.height) {
                return Err(format!(
                    "{} changed dimensions while being read",
                    path.display()
                ));
            }
            let mut samples = Vec::new();
            samples.try_reserve_exact(expected_samples).map_err(|e| {
                format!(
                    "{}: could not reserve memory for {width}x{height} farbfeld samples: {e}",
                    path.display()
                )
            })?;
            for pair in raw[16..].chunks_exact(2) {
                samples.push(u16::from_be_bytes([pair[0], pair[1]]));
            }
            Ok(FarbfeldFile {
                width,
                height,
                samples,
            })
        }
        ContainerKind::Zlib => {
            let max_bytes = max_compressed_file_bytes(expected_total_u64);
            let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut reader = BufReader::with_capacity(
                STREAM_BUF_BYTES,
                file.take(max_bytes.saturating_add(1)),
            );
            let mut hdr = [0u8; 2];
            reader
                .read_exact(&mut hdr)
                .map_err(|_| format!("{}: truncated zlib header", path.display()))?;
            if !is_valid_zlib_header(hdr[0], hdr[1]) {
                return Err(format!("{}: invalid zlib header", path.display()));
            }
            let mut bits = StreamBitReader::from_buf_reader(reader);
            let raw = inflate_deflate(&mut bits, expected_total, false)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            bits.align_to_byte();
            let mut trailer = [0u8; 4];
            bits.read_exact_aligned(&mut trailer)
                .map_err(|e| format!("{}: truncated zlib trailer ({e})", path.display()))?;
            let expected_adler =
                u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
            if adler32(&raw) != expected_adler {
                return Err(format!(
                    "{}: zlib Adler-32 checksum mismatch",
                    path.display()
                ));
            }
            if bits
                .has_trailing_bytes()
                .map_err(|e| format!("{}: {e}", path.display()))?
            {
                return Err(format!(
                    "{}: unexpected trailing bytes after zlib stream",
                    path.display()
                ));
            }
            let header: [u8; 16] = raw[0..16].try_into().expect("raw has at least 16 bytes");
            let (width, height) = parse_farbfeld_header(&header, path)?;
            if (width, height) != (info.width, info.height) {
                return Err(format!(
                    "{} changed dimensions while being read",
                    path.display()
                ));
            }
            let mut samples = Vec::new();
            samples.try_reserve_exact(expected_samples).map_err(|e| {
                format!(
                    "{}: could not reserve memory for {width}x{height} farbfeld samples: {e}",
                    path.display()
                )
            })?;
            for pair in raw[16..].chunks_exact(2) {
                samples.push(u16::from_be_bytes([pair[0], pair[1]]));
            }
            Ok(FarbfeldFile {
                width,
                height,
                samples,
            })
        }
    }
}

/// Reads one farbfeld file (`.ff`, `.ff.gz`, or `.ff.zz`) and decodes its
/// pixels using bounded streaming reads.
#[allow(dead_code)]
pub fn read(path: &Path) -> Result<FarbfeldFile, String> {
    read_bounded(path, None)
}

// ---------------------------------------------------------------------------
// The sequence
// ---------------------------------------------------------------------------

/// The samples one picture contributes to a farbfeld file.
fn farbfeld_samples(picture: &crate::time_remap::Picture, config: &SequenceConfig) -> Vec<u16> {
    let alpha = picture.alpha();
    let mut samples = Vec::with_capacity(picture.pixels().len() * 4);
    for (index, colour) in picture.pixels().iter().enumerate() {
        let held = alpha
            .and_then(|plane| plane.get(index))
            .copied()
            .unwrap_or(65_535);
        // A farbfeld picture carries straight alpha, so a picture whose colour
        // is multiplied by its alpha is divided back before it is written. A
        // fully transparent pixel has nothing to divide by and keeps its
        // colour.
        let (r, g, b) = match config.alpha {
            AlphaMode::Unpremultiply if held > 0 => {
                let straight = |value: u16| -> u16 {
                    let widened = u32::from(value) * 65_535;
                    ((widened + u32::from(held) / 2) / u32::from(held)).min(65_535) as u16
                };
                (straight(colour.r), straight(colour.g), straight(colour.b))
            }
            _ => (colour.r, colour.g, colour.b),
        };
        let a = match config.alpha {
            AlphaMode::Opaque => 65_535,
            _ => held,
        };
        samples.push(depth_sample(r, config));
        samples.push(depth_sample(g, config));
        samples.push(depth_sample(b, config));
        samples.push(depth_sample(a, config));
    }
    samples
}

/// Moves one sample to the configured depth while keeping standard full-range
/// 16-bit farbfeld values (`0..=65535`).
///
/// When `BitDepth::Eight` is selected, the sample is quantized to 8 bits via
/// the chosen `Conversion` rule (`Scale` or `Shift`) and expanded back to full
/// 16-bit range by bit replication (`(v << 8) | v = v * 257`), so 0 maps to 0
/// and 255 maps to 65535 (100% intensity).
fn depth_sample(sample: u16, config: &SequenceConfig) -> u16 {
    match config.bit_depth {
        BitDepth::Sixteen => sample,
        BitDepth::Eight => {
            let eight = match config.conversion {
                Conversion::Scale => ((u32::from(sample) * 255 + 32_767) / 65_535) as u8,
                Conversion::Shift => (sample >> 8) as u8,
            };
            (u16::from(eight) << 8) | u16::from(eight)
        }
    }
}

/// One frame of the sequence, ready to be written.
struct Frame {
    /// The place of the frame in the sequence.
    index: u64,
    /// The number the file carries.
    number: u64,
    /// The samples of the frame, red, green, blue and alpha per pixel.
    samples: Vec<u16>,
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
    fn open(path: &Path, cache_frames: usize) -> Result<Reader, String> {
        let reader = PrecisionVideoReader::open(path, cache_frames.max(MIN_READER_CACHE_FRAMES))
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

    /// Applies the planned decoder frame cache capacity before decoding frames.
    fn with_cache_capacity(mut self, cache_frames: usize) -> Self {
        self.reader = self.reader.with_cache_capacity(cache_frames);
        self
    }

    /// Reads one picture of the source as farbfeld samples.
    fn frame(&mut self, index: usize, config: &SequenceConfig) -> Result<Vec<u16>, String> {
        let frame = self
            .reader
            .load_frame(index)
            .map_err(|e| format!("picture {index}: {e}"))?;
        let picture = match frame {
            PrecisionFrame::Rgb16(picture) => picture,
            PrecisionFrame::Yuv(picture) => picture.to_picture16(),
        };
        Ok(farbfeld_samples(&picture, config))
    }
}

/// The frame of a source that a frame of the sequence falls on.
fn source_frame_for(sequence: u64, sequence_rate: (u32, u32), source_rate: (u32, u32)) -> u64 {
    // Sequence frame n stands at n * sd / sn seconds; the source frame that
    // holds that moment is n * sd * rn / (sn * rd).
    let numerator = sequence as u128 * u128::from(sequence_rate.1) * u128::from(source_rate.0);
    let denominator = u128::from(sequence_rate.0) * u128::from(source_rate.1);
    (numerator / denominator) as u64
}

/// The number of frames of the sequence that a source of the given length holds.
fn frames_in_source(source_frames: u64, source_rate: (u32, u32), sequence_rate: (u32, u32)) -> u64 {
    // The source stands for source_frames * rd / rn seconds, which is
    // source_frames * rd * sn / (rn * sd) frames of the sequence.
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

/// Minimum decoded-frame cache capacity enforced by `PrecisionVideoReader`.
const MIN_READER_CACHE_FRAMES: usize = 2;

/// Unique staging-directory counter within the current process.
static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Approximate MatchFinder hash-table working memory per active worker when
/// DEFLATE compression is enabled (`head` + `prev`).
fn worker_deflate_scratch_bytes(config: &SequenceConfig) -> u64 {
    if !config.encoding.is_compressed() || config.compression == 0 {
        0
    } else {
        (((1usize << HASH_BITS) + WINDOW) * std::mem::size_of::<usize>()) as u64
    }
}

/// Resolved runtime R16 resource policy and worker budget for one operation.
#[derive(Clone, Copy, Debug)]
struct ResolvedResources {
    mode: ResourceMode,
    budget_config: BudgetConfig,
    policy: BudgetPolicy,
    overrides_shared: bool,
    workers: usize,
}

impl ResolvedResources {
    fn resolve(config: &SequenceConfig) -> Self {
        // CPU-only measurement of host system RAM; never probes GPUs/NPUs.
        Self::resolve_with_capacity(
            config,
            memory_budget::measure_system(),
            memory_budget::host_cpu_cores(),
        )
    }

    fn resolve_with_capacity(
        config: &SequenceConfig,
        capacity: MemoryCapacity,
        host_cores: usize,
    ) -> Self {
        let shared = memory_budget::effective_config();
        let mode = if config.yolo {
            ResourceMode::Yolo
        } else {
            shared.mode
        };
        let ceiling = if mode.is_yolo() {
            Ceiling::Uncapped
        } else if config.memory_budget_mb > 0 {
            let local_bytes = config.memory_budget_mb.saturating_mul(BYTES_PER_MIB);
            let effective_bytes = match shared.ceiling {
                Ceiling::Bytes(shared_bytes) => local_bytes.min(shared_bytes),
                Ceiling::Auto | Ceiling::Uncapped => local_bytes,
            };
            Ceiling::Bytes(effective_bytes)
        } else {
            shared.ceiling
        };
        let budget_config = BudgetConfig {
            mode,
            ceiling,
            reserve: shared.reserve,
        };
        let overrides_shared = config.yolo || config.memory_budget_mb > 0;
        let policy = budget_config.to_policy(capacity);
        let workers = resolve_workers(config, mode, host_cores);
        Self {
            mode,
            budget_config,
            policy,
            overrides_shared,
            workers,
        }
    }

    fn is_yolo(&self) -> bool {
        self.mode.is_yolo()
    }

    fn system_ceiling(&self) -> u64 {
        self.policy.system_ceiling()
    }

    fn memory_budget_bytes(&self) -> Option<u64> {
        let ceiling = self.system_ceiling();
        if ceiling == UNBOUNDED_CEILING {
            None
        } else {
            Some(ceiling)
        }
    }
}

/// Resolves the worker count for `config` under `mode` on a host exposing
/// `host_cores` logical cores:
/// - An explicit user-requested worker count (`config.workers > 0`) is honored
///   without clamping per R16.
/// - Automatic sizing (`config.workers == 0`) follows R16 mode-proportional
///   scaling: 50% of measured usable cores (minimum 2 on multicore hosts) in
///   Standard mode, and all available cores in Performance and YOLO modes.
fn resolve_workers(config: &SequenceConfig, mode: ResourceMode, host_cores: usize) -> usize {
    if config.workers > 0 {
        config.workers
    } else {
        memory_budget::auto_parallel_encodes(mode, host_cores)
    }
}

/// Queue strategy for frame dispatch between the reader and encoder workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueMode {
    /// Bounded backpressure queue sized from `queue_depth` (or automatic
    /// `workers * 2`) and constrained by the active R16 RAM budget.
    Bounded(usize),
    /// Uncapped queue used in YOLO mode.
    Unbounded,
}

/// Unified sender over a bounded `sync_channel` or an uncapped `channel`.
enum FrameSender {
    Bounded(mpsc::SyncSender<Frame>),
    Unbounded(mpsc::Sender<Frame>),
}

impl FrameSender {
    fn send(&self, frame: Frame) -> Result<(), mpsc::SendError<Frame>> {
        match self {
            FrameSender::Bounded(tx) => tx.send(frame),
            FrameSender::Unbounded(tx) => tx.send(frame),
        }
    }
}

/// Planned worker, queue, decoder-cache, and memory-reservation sizing for an
/// export run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExportPlan {
    /// Effective worker count reported for the run.
    workers: usize,
    /// Actual concurrent worker threads spawned (bounded by frame count).
    spawned_workers: usize,
    /// Bounded or uncapped queue strategy.
    queue_mode: QueueMode,
    /// Decoded-frame cache capacity applied to each `PrecisionVideoReader`.
    reader_cache_frames: usize,
    /// Resident bytes reserved in the R16 ledger for this run (`0` in YOLO).
    reserved_bytes: u64,
    /// Active resident memory ceiling in bytes (`None` when unbounded / YOLO).
    memory_budget_bytes: Option<u64>,
}

/// Plans workers, queue capacity, decoder frame cache, and resident memory
/// budget for an export with `reader_count` open source decoders.
fn plan_export(
    config: &SequenceConfig,
    resources: &ResolvedResources,
    width: usize,
    height: usize,
    count: u64,
    reader_count: usize,
) -> Result<ExportPlan, String> {
    let raw_frame_bytes = u64::try_from(width)
        .ok()
        .and_then(|w| u64::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|pixels| pixels.checked_mul(8))
        .ok_or("the picture is too large for resident memory accounting")?;
    let per_worker_bytes = raw_frame_bytes
        .saturating_mul(3)
        .saturating_add(worker_deflate_scratch_bytes(config));
    let count_usize = usize::try_from(count.max(1)).unwrap_or(usize::MAX);
    let reader_count_u64 = u64::try_from(reader_count.max(1)).unwrap_or(1);

    if resources.is_yolo() {
        let workers = resources.workers.max(1);
        let spawned_workers = workers.min(count_usize);
        let reader_cache_frames = if config.queue_depth > 0 {
            config.queue_depth
        } else {
            workers.saturating_mul(2)
        }
        .max(8);
        return Ok(ExportPlan {
            workers,
            spawned_workers,
            queue_mode: QueueMode::Unbounded,
            reader_cache_frames,
            reserved_bytes: 0,
            memory_budget_bytes: None,
        });
    }

    let ceiling = resources.system_ceiling();
    let memory_budget_bytes = resources.memory_budget_bytes();
    let min_cache_bytes = raw_frame_bytes
        .saturating_mul(MIN_READER_CACHE_FRAMES as u64)
        .saturating_mul(reader_count_u64);
    let min_working_bytes = per_worker_bytes
        .saturating_add(raw_frame_bytes)
        .saturating_add(min_cache_bytes);
    if ceiling != UNBOUNDED_CEILING && min_working_bytes > ceiling {
        return Err(format!(
            "farbfeld_sequence export requires at least {min_working_bytes} bytes of resident memory (including decoder cache) for {width}x{height} frames, which exceeds the active {} memory budget of {ceiling} bytes",
            resources.mode.label()
        ));
    }

    let mut workers = resources.workers.max(1);
    let mut spawned_workers = workers.min(count_usize);
    if ceiling != UNBOUNDED_CEILING {
        let worker_headroom = ceiling.saturating_sub(raw_frame_bytes.saturating_add(min_cache_bytes));
        let max_workers_by_ram = usize::try_from(worker_headroom / per_worker_bytes.max(1))
            .unwrap_or(usize::MAX)
            .max(1);
        if spawned_workers > max_workers_by_ram {
            if config.workers > 0 {
                let required = per_worker_bytes
                    .saturating_mul(spawned_workers as u64)
                    .saturating_add(raw_frame_bytes)
                    .saturating_add(min_cache_bytes);
                return Err(format!(
                    "farbfeld_sequence export with {workers} requested workers requires {required} bytes of resident memory (including decoder cache), which exceeds the active {} memory budget of {ceiling} bytes; lower workers, raise memory_budget_mb, or enable yolo",
                    resources.mode.label()
                ));
            }
            workers = max_workers_by_ram;
            spawned_workers = workers.min(count_usize);
        }
    }

    let workers_bytes = per_worker_bytes.saturating_mul(spawned_workers as u64);
    let desired_queue = if config.queue_depth > 0 {
        config.queue_depth
    } else {
        spawned_workers.saturating_mul(2).max(1)
    };
    let desired_reader_cache = if config.queue_depth > 0 {
        config.queue_depth.max(MIN_READER_CACHE_FRAMES)
    } else {
        spawned_workers.max(MIN_READER_CACHE_FRAMES)
    };

    let (effective_queue, effective_reader_cache) = if ceiling == UNBOUNDED_CEILING {
        (
            desired_queue.max(1),
            desired_reader_cache.max(MIN_READER_CACHE_FRAMES),
        )
    } else {
        // Reserve at least the mandatory decoder cache first, then size the
        // in-flight queue within remaining RAM, and finally allocate any
        // remaining headroom to additional decoder cache slots up to the
        // requested depth.
        let queue_budget = ceiling
            .saturating_sub(workers_bytes)
            .saturating_sub(min_cache_bytes);
        let max_queue_by_ram = usize::try_from(queue_budget / raw_frame_bytes.max(1))
            .unwrap_or(usize::MAX)
            .max(1);
        let queue = desired_queue.min(max_queue_by_ram).max(1);
        let cache_budget = ceiling
            .saturating_sub(workers_bytes)
            .saturating_sub(raw_frame_bytes.saturating_mul(queue as u64));
        let per_cache_slot_bytes = raw_frame_bytes.saturating_mul(reader_count_u64);
        let max_cache_by_ram = usize::try_from(cache_budget / per_cache_slot_bytes.max(1))
            .unwrap_or(usize::MAX)
            .max(MIN_READER_CACHE_FRAMES);
        let cache = desired_reader_cache
            .min(max_cache_by_ram)
            .max(MIN_READER_CACHE_FRAMES);
        (queue, cache)
    };

    let queue_bytes = raw_frame_bytes.saturating_mul(effective_queue as u64);
    let cache_bytes = raw_frame_bytes
        .saturating_mul(effective_reader_cache as u64)
        .saturating_mul(reader_count_u64);
    let reserved_bytes = workers_bytes
        .saturating_add(queue_bytes)
        .saturating_add(cache_bytes);

    Ok(ExportPlan {
        workers,
        spawned_workers,
        queue_mode: QueueMode::Bounded(effective_queue),
        reader_cache_frames: effective_reader_cache,
        reserved_bytes,
        memory_budget_bytes,
    })
}

/// The outcome of writing the sequence.
struct Written {
    /// The number of frames that were written.
    frames: u64,
    /// The number of bytes that were written.
    bytes: u64,
    /// The number of bytes the uncompressed pixel stream would have taken.
    stored: u64,
    /// The name of the first file that was written.
    first_file: String,
    /// The name of the last file that was written.
    last_file: String,
    /// The export resource plan used for the run.
    plan: ExportPlan,
}

/// Manages a staging folder so failed exports never leave a partial sequence
/// or empty destination directory behind.
struct StagingDir {
    path: PathBuf,
    output_existed: bool,
    created_parent: Option<PathBuf>,
    parent: PathBuf,
}

impl StagingDir {
    fn create(output: &Path) -> Result<Self, String> {
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let output_existed = output.exists();
        if output_existed {
            if !output.is_dir() {
                return Err(format!("{} is not a folder", output.display()));
            }
            let staging = output.join(format!(".farbfeld-staging-{pid}-{seq}"));
            fs::create_dir(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;
            return Ok(StagingDir {
                path: staging,
                output_existed: true,
                created_parent: None,
                parent: output.to_path_buf(),
            });
        }

        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let mut created_parent = None;
        if !parent.exists() {
            let mut cursor = parent.clone();
            while let Some(up) = cursor.parent() {
                if up.as_os_str().is_empty() || up.exists() {
                    break;
                }
                cursor = up.to_path_buf();
            }
            fs::create_dir_all(&parent).map_err(|e| format!("{}: {e}", parent.display()))?;
            created_parent = Some(cursor);
        }
        let base = output
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("farbfeld");
        let staging = parent.join(format!(".{base}.staging-{pid}-{seq}"));
        if let Err(e) = fs::create_dir(&staging) {
            if let Some(ref top) = created_parent {
                remove_empty_ancestors(&parent, top);
            }
            return Err(format!("{}: {e}", staging.display()));
        }
        Ok(StagingDir {
            path: staging,
            output_existed: false,
            created_parent,
            parent,
        })
    }

    fn cleanup(&self) {
        let _ = fs::remove_dir_all(&self.path);
        if let Some(ref top) = self.created_parent {
            remove_empty_ancestors(&self.parent, top);
        }
    }

    fn publish(self, output: &Path, file_names: &[String]) -> Result<(), String> {
        if !self.output_existed {
            if let Err(e) = fs::rename(&self.path, output) {
                self.cleanup();
                return Err(format!("{}: {e}", output.display()));
            }
            return Ok(());
        }
        for name in file_names {
            let from = self.path.join(name);
            let to = output.join(name);
            if let Err(e) = fs::rename(&from, &to) {
                self.cleanup();
                return Err(format!("publishing {name}: {e}"));
            }
        }
        let _ = fs::remove_dir_all(&self.path);
        Ok(())
    }
}

/// Removes empty directories from `leaf` up to and including `top`.
fn remove_empty_ancestors(leaf: &Path, top: &Path) {
    let mut cursor = Some(leaf);
    while let Some(dir) = cursor {
        if fs::remove_dir(dir).is_err() {
            break;
        }
        if dir == top {
            break;
        }
        cursor = dir.parent();
    }
}

/// Writes the frames of the sequence into the output folder.
///
/// The frames are read one at a time, written into a staging folder by a
/// worker pool governed by the active R16 RAM budget and queue policy, and
/// published into `output` only after every frame succeeds. On any failure,
/// the staging folder is removed so no partial sequence is left behind.
fn write_sequence(
    output: &Path,
    config: &SequenceConfig,
    resources: &ResolvedResources,
    plan: ExportPlan,
    width: usize,
    height: usize,
    mut frames: impl FnMut(u64) -> Result<Vec<u16>, String>,
    count: u64,
) -> Result<Written, String> {
    // The file numbers run from start_number upward, one per frame. Refuse a
    // sequence whose last number would pass the largest number there is
    // before any staging folder or picture is created.
    if count > 0 {
        let Some(last_number) = config.start_number.checked_add(count - 1) else {
            return Err(format!(
                "start_number {} plus {} frames passes the largest frame number {}; lower start_number or export fewer frames",
                config.start_number,
                count,
                u64::MAX
            ));
        };
        let _last_name = frame_file_name_for_encoding(
            &config.prefix,
            last_number,
            config.digits,
            config.encoding,
        )?;
        if output.exists() && !config.overwrite {
            for index in 0..count {
                let name = frame_file_name_for_encoding(
                    &config.prefix,
                    config.start_number + index,
                    config.digits,
                    config.encoding,
                )?;
                if output.join(&name).exists() {
                    return Err(format!(
                        "{name} is already there; the export refuses to write over it"
                    ));
                }
            }
        }
    }
    let _local_budget = resources
        .overrides_shared
        .then(|| memory_budget::enter_local_config(resources.budget_config));
    let _lease = BudgetLease::reserve(
        "farbfeld_sequence.export",
        plan.reserved_bytes,
        resources.is_yolo(),
    )?;
    let staging = StagingDir::create(output)?;
    let (sender, receiver) = match plan.queue_mode {
        QueueMode::Bounded(capacity) => {
            let (tx, rx) = mpsc::sync_channel::<Frame>(capacity);
            (FrameSender::Bounded(tx), rx)
        }
        QueueMode::Unbounded => {
            let (tx, rx) = mpsc::channel::<Frame>();
            (FrameSender::Unbounded(tx), rx)
        }
    };
    let receiver = Mutex::new(receiver);
    let failed = AtomicBool::new(false);
    let written = Mutex::new(Vec::with_capacity((count as usize).min(1024)));
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let failure = &failure;
    let staging_path = staging.path.as_path();
    thread::scope(|scope| {
        for _ in 0..plan.spawned_workers {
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
                match write_frame(staging_path, output, config, width, height, &frame) {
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
            let samples = match frames(config.frame_start + index) {
                Ok(samples) => samples,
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
                samples,
            };
            if sender.send(frame).is_err() {
                break;
            }
        }
        drop(sender);
    });
    if let Some(error) = failure.lock().expect("the failure is not poisoned").take() {
        staging.cleanup();
        return Err(error);
    }
    let mut list = written.lock().expect("the written list is not poisoned").clone();
    list.sort_by_key(|(index, _, _)| *index);
    if list.is_empty() {
        staging.cleanup();
        return Err("no frame was written".to_owned());
    }
    let mut file_names = Vec::with_capacity(list.len());
    for (_, number, _) in &list {
        match frame_file_name_for_encoding(&config.prefix, *number, config.digits, config.encoding)
        {
            Ok(name) => file_names.push(name),
            Err(error) => {
                staging.cleanup();
                return Err(error);
            }
        }
    }
    staging.publish(output, &file_names)?;
    let bytes = list.iter().map(|(_, _, bytes)| *bytes).sum();
    let first_file = file_names.first().cloned().unwrap_or_default();
    let last_file = file_names.last().cloned().unwrap_or_default();
    let stored = list.len() as u64 * u64::try_from(width * height * 8).unwrap_or(0);
    Ok(Written {
        frames: list.len() as u64,
        bytes,
        stored,
        first_file,
        last_file,
        plan,
    })
}

/// Writes one frame of the sequence into the staging folder.
fn write_frame(
    staging: &Path,
    output: &Path,
    config: &SequenceConfig,
    width: usize,
    height: usize,
    frame: &Frame,
) -> Result<u64, String> {
    let name =
        frame_file_name_for_encoding(&config.prefix, frame.number, config.digits, config.encoding)?;
    if !config.overwrite && output.join(&name).exists() {
        return Err(format!(
            "{name} is already there; the export refuses to write over it"
        ));
    }
    let bytes = encode_farbfeld_with_encoding(
        width as u32,
        height as u32,
        &frame.samples,
        config.encoding,
        config.compression,
    )?;
    let path = staging.join(&name);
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
fn export_source(
    config: &SequenceConfig,
    source: &Path,
    output: &Path,
) -> Result<Value, String> {
    if !source.is_file() {
        return Err(format!("{} is not a file", source.display()));
    }
    let resources = ResolvedResources::resolve(config);
    let reader = Reader::open(source, MIN_READER_CACHE_FRAMES)?;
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
    let plan = plan_export(config, &resources, width, height, count, 1)?;
    let mut reader = reader.with_cache_capacity(plan.reader_cache_frames);
    let written = write_sequence(
        output,
        config,
        &resources,
        plan,
        width,
        height,
        |index| {
            let source_index = source_frame_for(index, sequence_rate, source_rate);
            reader.frame(source_index as usize, config)
        },
        count,
    )?;
    let (queue_depth_json, queue_uncapped) = match written.plan.queue_mode {
        QueueMode::Bounded(capacity) => (json!(capacity), false),
        QueueMode::Unbounded => (json!(null), true),
    };
    let applied_compression = if config.encoding.is_compressed() {
        config.compression
    } else {
        0
    };
    Ok(json!({
        "operation": "farbfeld_sequence",
        "action": "export",
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "frames": written.frames,
        "bytes": written.bytes,
        "stored_bytes": written.stored,
        "width": width,
        "height": height,
        "bit_depth": config.bit_depth.bits(),
        "pixel_format": "rgba16",
        "conversion": config.conversion.name(),
        "alpha": config.alpha.name(),
        "source_has_alpha": has_alpha,
        "encoding": config.encoding.name(),
        "compression": applied_compression,
        "fps": format!("{}/{}", sequence_rate.0, sequence_rate.1),
        "source_fps": format!("{}/{}", source_rate.0, source_rate.1),
        "frame_start": first,
        "frame_end": last,
        "prefix": config.prefix,
        "start_number": config.start_number,
        "digits": config.digits,
        "first_file": written.first_file,
        "last_file": written.last_file,
        "workers": written.plan.workers,
        "queue_depth": queue_depth_json,
        "queue_uncapped": queue_uncapped,
        "reader_cache_frames": written.plan.reader_cache_frames,
        "memory_budget_mb": config.memory_budget_mb,
        "memory_budget_bytes": written.plan.memory_budget_bytes,
        "reserved_bytes": written.plan.reserved_bytes,
        "resource_mode": resources.mode.key(),
        "yolo": resources.is_yolo(),
    }))
}

/// Writes the frames of a timeline into the output folder.
fn export_timeline(
    config: &SequenceConfig,
    timeline: &Timeline,
    sources: &BTreeMap<String, PathBuf>,
    output: &Path,
) -> Result<Value, String> {
    let resources = ResolvedResources::resolve(config);
    let mut readers: BTreeMap<String, Reader> = BTreeMap::new();
    let mut expected_dims: Option<(usize, usize, String)> = None;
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
            let reader = Reader::open(path, MIN_READER_CACHE_FRAMES)?;
            if let Some((first_w, first_h, first_reel)) = &expected_dims {
                if (reader.width, reader.height) != (*first_w, *first_h) {
                    return Err(format!(
                        "reel {} carries a {}x{} picture while reel {first_reel} carries {first_w}x{first_h}; timeline sources must share one picture size",
                        clip.reel, reader.width, reader.height
                    ));
                }
            } else {
                expected_dims = Some((reader.width, reader.height, clip.reel.clone()));
            }
            source_rates.insert(clip.reel.clone(), reader.fps);
            readers.insert(clip.reel.clone(), reader);
        }
    }
    let Some((width, height, _)) = expected_dims else {
        return Err("the timeline holds no picture on a picture track".to_owned());
    };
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
    let plan = plan_export(config, &resources, width, height, count, readers.len())?;
    let mut readers: BTreeMap<String, Reader> = readers
        .into_iter()
        .map(|(reel, reader)| (reel, reader.with_cache_capacity(plan.reader_cache_frames)))
        .collect();
    let readers = &mut readers;
    let written = write_sequence(
        output,
        config,
        &resources,
        plan,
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
                return Ok(vec![0u16; width * height * 4]);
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
            reader.frame(index, config)
        },
        count,
    )?;
    let (queue_depth_json, queue_uncapped) = match written.plan.queue_mode {
        QueueMode::Bounded(capacity) => (json!(capacity), false),
        QueueMode::Unbounded => (json!(null), true),
    };
    let applied_compression = if config.encoding.is_compressed() {
        config.compression
    } else {
        0
    };
    Ok(json!({
        "operation": "farbfeld_sequence",
        "action": "export_timeline",
        "timeline": timeline.title,
        "output": output.to_string_lossy(),
        "frames": written.frames,
        "bytes": written.bytes,
        "stored_bytes": written.stored,
        "width": width,
        "height": height,
        "bit_depth": config.bit_depth.bits(),
        "pixel_format": "rgba16",
        "conversion": config.conversion.name(),
        "alpha": config.alpha.name(),
        "encoding": config.encoding.name(),
        "compression": applied_compression,
        "fps": format!("{}/{}", sequence_rate.0, sequence_rate.1),
        "frame_start": first,
        "frame_end": last,
        "prefix": config.prefix,
        "start_number": config.start_number,
        "digits": config.digits,
        "first_file": written.first_file,
        "last_file": written.last_file,
        "workers": written.plan.workers,
        "queue_depth": queue_depth_json,
        "queue_uncapped": queue_uncapped,
        "reader_cache_frames": written.plan.reader_cache_frames,
        "memory_budget_mb": config.memory_budget_mb,
        "memory_budget_bytes": written.plan.memory_budget_bytes,
        "reserved_bytes": written.plan.reserved_bytes,
        "resource_mode": resources.mode.key(),
        "yolo": resources.is_yolo(),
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

/// Reads the farbfeld header of `path` (`.ff`, `.ff.gz`, or `.ff.zz`) using
/// bounded streaming reads and returns `(width, height)`.
fn read_header(path: &Path) -> Result<(u32, u32), String> {
    let info = inspect_file(path)?;
    Ok((info.width, info.height))
}

/// Whether `path` carries a standard farbfeld sequence extension (`.ff`,
/// `.ff.gz`, or `.ff.zz`, case-insensitively).
fn is_farbfeld_sequence_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".ff") || lower.ends_with(".ff.gz") || lower.ends_with(".ff.zz")
}

/// Compares two strings in natural numeric order so embedded unsigned integer
/// runs (`frame1.ff` .. `frame12.ff`) sort by numeric value rather than
/// lexically. Ties (such as `"frame01.ff"` vs `"frame1.ff"`) fall back to
/// exact lexical order so the comparator defines a strict total order.
fn natural_cmp_str(a: &str, b: &str) -> CmpOrdering {
    let mut ai = a;
    let mut bi = b;
    while !ai.is_empty() && !bi.is_empty() {
        let a_digit = ai.as_bytes()[0].is_ascii_digit();
        let b_digit = bi.as_bytes()[0].is_ascii_digit();
        if a_digit && b_digit {
            let a_len = ai
                .bytes()
                .take_while(|byte| byte.is_ascii_digit())
                .count();
            let b_len = bi
                .bytes()
                .take_while(|byte| byte.is_ascii_digit())
                .count();
            let a_num = ai[..a_len].trim_start_matches('0');
            let b_num = bi[..b_len].trim_start_matches('0');
            let ord = a_num.len().cmp(&b_num.len()).then_with(|| a_num.cmp(b_num));
            if ord != CmpOrdering::Equal {
                return ord;
            }
            ai = &ai[a_len..];
            bi = &bi[b_len..];
        } else {
            let ca = ai.chars().next().unwrap();
            let cb = bi.chars().next().unwrap();
            // Comparing a non-digit against any ASCII digit ('0'..='9') always
            // agrees with comparing against '0', preserving transitivity.
            let ord = if a_digit {
                '0'.cmp(&cb)
            } else if b_digit {
                ca.cmp(&'0')
            } else {
                ca.cmp(&cb)
            };
            if ord != CmpOrdering::Equal {
                return ord;
            }
            ai = &ai[ca.len_utf8()..];
            bi = &bi[cb.len_utf8()..];
        }
    }
    ai.is_empty()
        .cmp(&bi.is_empty())
        .reverse()
        .then_with(|| a.cmp(b))
}

/// Compares two sequence file paths by natural numeric order on their file
/// names, breaking ties by full path.
fn natural_cmp_paths(a: &Path, b: &Path) -> CmpOrdering {
    let an = a
        .file_name()
        .map(|name| name.to_string_lossy())
        .unwrap_or_default();
    let bn = b
        .file_name()
        .map(|name| name.to_string_lossy())
        .unwrap_or_default();
    natural_cmp_str(&an, &bn).then_with(|| a.cmp(b))
}

/// Collects the naturally sorted farbfeld file paths from a folder or single
/// file and validates that every header carries matching non-zero dimensions
/// without loading every picture into memory at once.
fn collect_sequence_files(source: &Path) -> Result<(Vec<PathBuf>, u32, u32), String> {
    let files = if source.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(source)
            .map_err(|e| format!("{}: {e}", source.display()))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.is_file() && is_farbfeld_sequence_path(path))
            .collect();
        entries.sort_by(|a, b| natural_cmp_paths(a, b));
        if entries.is_empty() {
            return Err(format!(
                "{} holds no farbfeld picture",
                source.display()
            ));
        }
        entries
    } else if source.is_file() {
        vec![source.to_path_buf()]
    } else {
        return Err(format!("{} is neither a file nor a folder", source.display()));
    };
    let (width, height) = read_header(&files[0])?;
    for path in &files[1..] {
        let (file_width, file_height) = read_header(path)?;
        if (file_width, file_height) != (width, height) {
            return Err(format!(
                "{} carries a {}x{} picture while the first carries {width}x{height}",
                path.display(),
                file_width,
                file_height
            ));
        }
    }
    Ok((files, width, height))
}

/// Manages a sibling temporary output file for `import_sequence` so any read,
/// decode, or write failure leaves an existing destination file completely
/// untouched (even when `overwrite` is true).
struct StagedImportFile {
    path: PathBuf,
    created_parent: Option<PathBuf>,
    parent: PathBuf,
}

impl StagedImportFile {
    fn prepare(output: &Path, overwrite: bool) -> Result<Self, String> {
        if output.exists() {
            if output.is_dir() {
                return Err(format!(
                    "{} is a folder; the import writes a movie file",
                    output.display()
                ));
            }
            if !overwrite {
                return Err(format!(
                    "{} is already there; the import refuses to write over it",
                    output.display()
                ));
            }
        }
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let mut created_parent = None;
        if !parent.exists() {
            let mut cursor = parent.clone();
            while let Some(up) = cursor.parent() {
                if up.as_os_str().is_empty() || up.exists() {
                    break;
                }
                cursor = up.to_path_buf();
            }
            fs::create_dir_all(&parent).map_err(|e| format!("{}: {e}", parent.display()))?;
            created_parent = Some(cursor);
        }
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let base = output
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("farbfeld-import");
        let path = parent.join(format!(".{base}.importing-{pid}-{seq}.tmp"));
        Ok(Self {
            path,
            created_parent,
            parent,
        })
    }

    fn cleanup(&self) {
        let _ = fs::remove_file(&self.path);
        if let Some(ref top) = self.created_parent {
            remove_empty_ancestors(&self.parent, top);
        }
    }

    fn publish(self, output: &Path, overwrite: bool) -> Result<(), String> {
        if !overwrite && output.exists() {
            self.cleanup();
            return Err(format!(
                "{} is already there; the import refuses to write over it",
                output.display()
            ));
        }
        if let Err(e) = fs::rename(&self.path, output) {
            self.cleanup();
            return Err(format!("{}: {e}", output.display()));
        }
        Ok(())
    }
}

/// Reads the farbfeld pictures back into a source movie one frame at a time
/// under the active R16 resident memory budget.
///
/// The movie is written uncompressed as sixteen bit red, green, blue and alpha
/// samples into a sibling staging file and published only after every picture
/// has decoded and finalized cleanly, so an existing destination is preserved
/// on any failure even when `overwrite` is true.
fn import_sequence(config: &SequenceConfig, source: &Path, output: &Path) -> Result<Value, String> {
    let (files, width, height) = collect_sequence_files(source)?;
    let resources = ResolvedResources::resolve(config);
    let raw_frame_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(8))
        .ok_or("the farbfeld picture is too large for resident memory accounting")?;
    let import_working_bytes = raw_frame_bytes.saturating_mul(3).saturating_add(16);
    let ceiling = resources.system_ceiling();
    if !resources.is_yolo() && ceiling != UNBOUNDED_CEILING && import_working_bytes > ceiling {
        return Err(format!(
            "farbfeld_sequence import requires {import_working_bytes} bytes of resident memory for {width}x{height} frames, which exceeds the active {} memory budget of {ceiling} bytes",
            resources.mode.label()
        ));
    }
    let _local_budget = resources
        .overrides_shared
        .then(|| memory_budget::enter_local_config(resources.budget_config));
    let reserved_bytes = if resources.is_yolo() {
        0
    } else {
        import_working_bytes
    };
    let _lease = BudgetLease::reserve(
        "farbfeld_sequence.import",
        reserved_bytes,
        resources.is_yolo(),
    )?;
    let staged = StagedImportFile::prepare(output, config.overwrite)?;
    let rate = if config.fps_num == 0 {
        (25, 1)
    } else {
        config.rate()
    };
    let mut writer = match Mp4Writer::create_exclusive(
        &staged.path,
        width,
        height,
        rate.0,
        &MediaTags::default(),
        &[],
    ) {
        Ok(writer) => writer,
        Err(e) => {
            staged.cleanup();
            return Err(format!("{}: {e}", output.display()));
        }
    };
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    if let Err(e) = writer.set_picture_rate(rate.0, rate.1) {
        drop(writer);
        staged.cleanup();
        return Err(format!("{}: {e}", output.display()));
    }
    let read_ceiling = resources.memory_budget_bytes();
    let mut bytes = 0u64;
    for path in &files {
        let file = match read_bounded(path, read_ceiling) {
            Ok(file) => file,
            Err(error) => {
                drop(writer);
                staged.cleanup();
                return Err(error);
            }
        };
        if (file.width, file.height) != (width, height) {
            drop(writer);
            staged.cleanup();
            return Err(format!(
                "{} carries a {}x{} picture while the first carries {width}x{height}",
                path.display(),
                file.width,
                file.height
            ));
        }
        // The movie stores alpha first and then red, green and blue, while the
        // farbfeld file stores red, green, blue and alpha; the footage packer
        // already carries that order.
        let picture = match file.picture() {
            Ok(picture) => picture,
            Err(error) => {
                drop(writer);
                staged.cleanup();
                return Err(error);
            }
        };
        drop(file);
        let sample = crate::footage::pack_b64a(&picture);
        drop(picture);
        if let Err(e) = writer.write_video_sample(&sample, true) {
            drop(writer);
            staged.cleanup();
            return Err(format!("{}: {e}", output.display()));
        }
        bytes += sample.len() as u64;
    }
    if let Err(e) = writer.finish() {
        staged.cleanup();
        return Err(format!("{}: {e}", output.display()));
    }
    staged.publish(output, config.overwrite)?;
    Ok(json!({
        "operation": "farbfeld_sequence",
        "action": "import",
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "files": files.len(),
        "frames": files.len(),
        "bytes": bytes,
        "width": width,
        "height": height,
        "bit_depth": 16,
        "pixel_format": "rgba16",
        "alpha": "source",
        "fps": format!("{}/{}", rate.0, rate.1),
        "first_file": files.first().map(|path| path.to_string_lossy()).unwrap_or_default(),
        "last_file": files.last().map(|path| path.to_string_lossy()).unwrap_or_default(),
        "memory_budget_mb": config.memory_budget_mb,
        "memory_budget_bytes": resources.memory_budget_bytes(),
        "reserved_bytes": reserved_bytes,
        "resource_mode": resources.mode.key(),
        "yolo": resources.is_yolo(),
    }))
}

/// The answer of the status action.
fn status(config: &SequenceConfig) -> Value {
    let resources = ResolvedResources::resolve(config);
    json!({
        "operation": "farbfeld_sequence",
        "action": "status",
        "encoding": config.encoding.name(),
        "compression": config.compression,
        "alpha": config.alpha.name(),
        "bit_depth": config.bit_depth.bits(),
        "pixel_format": "rgba16",
        "conversion": config.conversion.name(),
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
        "effective_workers": resources.workers,
        "queue_depth": config.queue_depth,
        "queue_uncapped": resources.is_yolo(),
        "memory_budget_mb": config.memory_budget_mb,
        "memory_budget_bytes": resources.memory_budget_bytes(),
        "resource_mode": resources.mode.key(),
        "yolo": resources.is_yolo(),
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
            return Err(format!(
                "the {action} action does not read the field {key}"
            ));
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
                .ok_or("the import needs the source it reads the pictures from")?;
            let output = fields
                .get("output")
                .and_then(Value::as_str)
                .ok_or("the import needs the movie it writes the pictures into")?;
            import_sequence(&config, Path::new(source), Path::new(output))
        }
        other => Err(format!("unknown action {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose samples are known without running the codec.
    fn picture(width: u32, height: u32, colour: crate::time_remap::Colour) -> crate::time_remap::Picture {
        crate::time_remap::Picture::solid(width, height, colour)
    }

    #[test]
    fn a_farbfeld_file_carries_the_magic_the_size_and_the_raw_samples() {
        let samples = vec![1u16, 2, 3, 65_535, 4, 5, 6, 32_768];
        let bytes = encode_farbfeld(2, 1, &samples).expect("the picture is written");
        assert_eq!(bytes.len(), 16 + 2 * 1 * 8);
        assert_eq!(&bytes[0..8], b"farbfeld");
        assert_eq!(u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]), 2);
        assert_eq!(u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]), 1);
        let decoded: Vec<u16> = bytes[16..]
            .chunks_exact(2)
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
            .collect();
        assert_eq!(decoded, samples);
    }

    #[test]
    fn default_raw_farbfeld_file_imports_even_when_pixels_begin_with_zlib_magic() {
        let dir = std::env::temp_dir().join("farbfeld-sequence-unit-raw-magic");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the folder is made");
        // First pixel's R channel is 0x789C, which matches a zlib header if
        // misclassified; standard raw farbfeld must still decode by exact length.
        let samples = vec![0x789Cu16, 0x1234, 0xABCD, 0xFFFF, 0x7801, 0x0000, 0x5555, 0x8000];
        let mut raw_file = Vec::with_capacity(16 + samples.len() * 2);
        raw_file.extend_from_slice(b"farbfeld");
        raw_file.extend_from_slice(&2u32.to_be_bytes());
        raw_file.extend_from_slice(&1u32.to_be_bytes());
        for s in &samples {
            raw_file.extend_from_slice(&s.to_be_bytes());
        }
        let path = dir.join("standard.ff");
        fs::write(&path, &raw_file).expect("raw farbfeld file is written");
        let parsed = read(&path).expect("standard raw farbfeld file imports cleanly");
        assert_eq!(parsed.width, 2);
        assert_eq!(parsed.height, 1);
        assert_eq!(parsed.samples, samples);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_zlib_stored_stream_carries_the_complete_farbfeld_file_unchanged() {
        let samples: Vec<u16> = (0..400u16).collect();
        let expected_raw = encode_farbfeld(10, 10, &samples).expect("raw file encodes");
        let bytes = encode_farbfeld_with_encoding(10, 10, &samples, Encoding::Zlib, 0)
            .expect("the picture is written");
        assert_eq!(bytes[0], 0x78);
        assert_eq!((u16::from(bytes[0]) << 8 | u16::from(bytes[1])) % 31, 0);
        let expanded = crate::color_scopes::media::zlib_decompress(&bytes, expected_raw.len())
            .expect("the stream expands");
        assert_eq!(
            expanded, expected_raw,
            "the stored zlib stream wraps the complete standard farbfeld file"
        );
    }

    #[test]
    fn every_compression_level_round_trips_every_sample_for_gzip_and_zlib() {
        // 16 by 8 is 128 pixels, and every pixel carries four samples.
        let mut samples = Vec::new();
        for index in 0..128u32 {
            samples.push((index * 128) as u16);
            samples.push((index * 977) as u16);
            samples.push((index * 4_096) as u16);
            samples.push(if index % 3 == 0 { 0 } else { 65_535 });
        }
        let dir = std::env::temp_dir().join(format!(
            "farbfeld-sequence-unit-levels-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the folder is made");
        for encoding in [Encoding::Gzip, Encoding::Zlib] {
            for level in 0..=9 {
                let bytes = encode_farbfeld_with_encoding(16, 8, &samples, encoding, level)
                    .unwrap_or_else(|e| panic!("{} level {level} is written: {e}", encoding.name()));
                match encoding {
                    Encoding::Gzip => assert_eq!(&bytes[0..2], &[0x1F, 0x8B]),
                    Encoding::Zlib => assert_eq!(bytes[0], 0x78),
                    Encoding::Raw => unreachable!(),
                }
                let path = dir.join(format!("l{level}.{}", encoding.extension()));
                fs::write(&path, &bytes).expect("compressed frame is written");
                let parsed = read(&path).unwrap_or_else(|e| {
                    panic!("{} level {level} expands cleanly: {e}", encoding.name())
                });
                assert_eq!((parsed.width, parsed.height), (16, 8));
                assert_eq!(
                    parsed.samples,
                    samples,
                    "{} level {level} carries every sample",
                    encoding.name()
                );
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_higher_level_writes_a_smaller_or_equal_stream() {
        // A picture with long runs gives the match search something to find.
        let mut samples = vec![0u16; 64 * 64 * 4];
        for row in 0..64 {
            for column in 0..64 {
                let index = (row * 64 + column) * 4;
                let value = ((row * 7 + column) % 5) as u16 * 4_000;
                samples[index] = value;
                samples[index + 1] = value;
                samples[index + 2] = value;
                samples[index + 3] = 65_535;
            }
        }
        for encoding in [Encoding::Gzip, Encoding::Zlib] {
            let size = |level| {
                encode_farbfeld_with_encoding(64, 64, &samples, encoding, level)
                    .expect("the picture is written")
                    .len()
            };
            let mut previous = size(9);
            for level in (1..=8).rev() {
                let current = size(level);
                assert!(
                    current >= previous,
                    "{} level {level} writes {current} bytes against the {previous} of the level above",
                    encoding.name()
                );
                previous = current;
            }
            assert!(
                size(0) > previous,
                "{} storing the bytes writes the largest stream",
                encoding.name()
            );
        }
    }

    #[test]
    fn a_file_that_is_not_farbfeld_is_refused() {
        let dir = std::env::temp_dir().join("farbfeld-sequence-unit-magic");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the folder is made");
        let path = dir.join("plain.bmp");
        // The file carries a whole header so the refusal names the magic
        // rather than the short read.
        fs::write(&path, b"BM..............").expect("the file is written");
        let error = read(&path).expect_err("the file is refused");
        assert!(
            error.contains("farbfeld magic"),
            "the refusal names the reason: {error}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_truncated_stream_is_refused() {
        let dir = std::env::temp_dir().join("farbfeld-sequence-unit-truncated");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the folder is made");
        let samples = vec![7u16; 4 * 4 * 4];
        let mut raw_bytes = encode_farbfeld(4, 4, &samples).expect("raw picture is written");
        raw_bytes.truncate(raw_bytes.len() - 3);
        let raw_path = dir.join("short-raw.ff");
        fs::write(&raw_path, &raw_bytes).expect("the raw file is written");
        let raw_error = read(&raw_path).expect_err("truncated raw file is refused");
        assert!(
            raw_error.contains("short-raw.ff"),
            "the refusal names the raw file: {raw_error}"
        );

        let mut gzip_bytes =
            encode_farbfeld_with_encoding(4, 4, &samples, Encoding::Gzip, 6)
                .expect("gzip picture is written");
        gzip_bytes.truncate(gzip_bytes.len() - 3);
        let gzip_path = dir.join("short.ff.gz");
        fs::write(&gzip_path, &gzip_bytes).expect("the gzip file is written");
        let gzip_error = read(&gzip_path).expect_err("truncated gzip file is refused");
        assert!(
            gzip_error.contains("short.ff.gz"),
            "the refusal names the gzip file: {gzip_error}"
        );

        let mut zlib_bytes =
            encode_farbfeld_with_encoding(4, 4, &samples, Encoding::Zlib, 6)
                .expect("zlib picture is written");
        zlib_bytes.truncate(zlib_bytes.len() - 3);
        let path = dir.join("short.ff.zz");
        fs::write(&path, &zlib_bytes).expect("the file is written");
        let error = read(&path).expect_err("the file is refused");
        assert!(
            error.contains("short.ff.zz"),
            "the refusal names the file: {error}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_frame_number_is_padded_to_the_chosen_width() {
        assert_eq!(frame_file_name("frame", 1, 4).unwrap(), "frame0001.ff");
        assert_eq!(frame_file_name("shot-", 42, 3).unwrap(), "shot-042.ff");
        assert_eq!(frame_file_name("", 7, 1).unwrap(), "7.ff");
        assert_eq!(
            frame_file_name_for_encoding("frame", 1, 4, Encoding::Gzip).unwrap(),
            "frame0001.ff.gz"
        );
        assert_eq!(
            frame_file_name_for_encoding("frame", 1, 4, Encoding::Zlib).unwrap(),
            "frame0001.ff.zz"
        );
    }

    #[test]
    fn a_compression_level_past_nine_is_refused() {
        let mut fields = Map::new();
        fields.insert("compression".into(), json!(12));
        let error = config_from_request(&fields).expect_err("the level is refused");
        assert!(
            error.contains("compression 12"),
            "the refusal names the level: {error}"
        );
    }

    #[test]
    fn a_sample_depth_is_read_from_the_request() {
        let mut fields = Map::new();
        fields.insert("bit_depth".into(), json!("8"));
        fields.insert("conversion".into(), json!("shift"));
        fields.insert("alpha".into(), json!("unpremultiply"));
        fields.insert("compression".into(), json!(1));
        let config = config_from_request(&fields).expect("the request is read");
        assert_eq!(config.bit_depth, BitDepth::Eight);
        assert_eq!(config.conversion, Conversion::Shift);
        assert_eq!(config.alpha, AlphaMode::Unpremultiply);
        assert_eq!(config.compression, 1);
    }

    #[test]
    fn a_bad_alpha_mode_is_refused() {
        let mut fields = Map::new();
        fields.insert("alpha".into(), json!("premultiplied"));
        let error = config_from_request(&fields).expect_err("the mode is refused");
        assert!(
            error.contains("premultiplied"),
            "the refusal names the mode: {error}"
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
    fn an_eight_bit_sample_is_narrowed_by_the_chosen_rule() {
        let mut config = SequenceConfig::default();
        config.bit_depth = BitDepth::Eight;
        config.conversion = Conversion::Scale;
        assert_eq!(
            depth_sample(65_535, &config),
            65_535,
            "full scale stays 65535 (100% intensity) in standard 16-bit farbfeld"
        );
        assert_eq!(depth_sample(0, &config), 0);
        assert_eq!(depth_sample(255, &config), 0x0101);
        assert_eq!(depth_sample(0xE000, &config), 0xDFDF);
        config.conversion = Conversion::Shift;
        assert_eq!(
            depth_sample(65_535, &config),
            65_535,
            "full scale stays 65535 under shift conversion"
        );
        assert_eq!(depth_sample(0, &config), 0);
        assert_eq!(depth_sample(255, &config), 0);
        assert_eq!(depth_sample(0xE000, &config), 0xE0E0);
        config.bit_depth = BitDepth::Sixteen;
        assert_eq!(depth_sample(255, &config), 255, "a sixteen bit sample is kept");
    }

    #[test]
    fn an_opaque_picture_carries_a_full_alpha_sample() {
        let mut config = SequenceConfig::default();
        config.alpha = AlphaMode::Opaque;
        let held = picture(2, 1, crate::time_remap::Colour::new(1, 2, 3));
        let samples = farbfeld_samples(&held, &config);
        assert_eq!(samples, vec![1, 2, 3, 65_535, 1, 2, 3, 65_535]);
    }

    #[test]
    fn a_premultiplied_picture_is_divided_back_to_straight_alpha() {
        let mut config = SequenceConfig::default();
        config.alpha = AlphaMode::Unpremultiply;
        // Half bright colour multiplied by half alpha.
        let colours = vec![
            crate::time_remap::Colour::new(32_768, 16_384, 0),
            crate::time_remap::Colour::new(0, 0, 0),
        ];
        let alpha = vec![32_768u16, 0];
        let held = crate::time_remap::Picture::with_alpha(2, 1, colours, Some(alpha))
            .expect("the picture is built");
        let samples = farbfeld_samples(&held, &config);
        assert_eq!(samples[0], 65_535, "the colour is divided back to full");
        assert_eq!(samples[1], 32_768);
        assert_eq!(samples[3], 32_768, "the alpha is carried unchanged");
        assert_eq!(samples[4], 0, "a transparent pixel keeps its colour");
        assert_eq!(samples[7], 0);
    }

    #[test]
    fn the_sequence_frames_are_mapped_onto_the_source_frames() {
        assert_eq!(source_frame_for(0, (50, 1), (25, 1)), 0);
        assert_eq!(source_frame_for(1, (50, 1), (25, 1)), 0);
        assert_eq!(source_frame_for(2, (50, 1), (25, 1)), 1);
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
    fn explicit_workers_are_honored_and_auto_workers_scale_with_r16_mode() {
        let mut config = SequenceConfig::default();
        config.workers = 12;
        assert_eq!(
            resolve_workers(&config, ResourceMode::Standard, 8),
            12,
            "explicit user-requested worker counts are honored without clamping in Standard mode"
        );
        assert_eq!(
            resolve_workers(&config, ResourceMode::Performance, 8),
            12,
            "explicit user-requested worker counts are honored without clamping in Performance mode"
        );
        config.yolo = true;
        assert_eq!(
            resolve_workers(&config, ResourceMode::Yolo, 8),
            12,
            "explicit user-requested worker counts are honored in YOLO mode"
        );

        config.workers = 0;
        assert_eq!(
            resolve_workers(&config, ResourceMode::Standard, 8),
            4,
            "automatic Standard workers scale to 50% of measured usable cores"
        );
        assert_eq!(
            resolve_workers(&config, ResourceMode::Standard, 1),
            1,
            "single-core hosts keep one worker"
        );
        assert_eq!(
            resolve_workers(&config, ResourceMode::Performance, 8),
            8,
            "automatic Performance workers use all measured usable cores"
        );
        assert_eq!(
            resolve_workers(&config, ResourceMode::Yolo, 8),
            8,
            "automatic YOLO workers use all measured usable cores"
        );
    }

    #[test]
    fn queue_and_ram_budget_plan_enforces_standard_50_percent_and_uncaps_yolo() {
        let _lock = crate::overrides::test_env_lock();
        let _guard = memory_budget::enter_local_config(BudgetConfig::new(ResourceMode::Standard));
        let host_32g = MemoryCapacity::new(32u64 << 30, 24u64 << 30, 0, 0, false);

        // Standard mode enforces 50% of measured 32 GiB host RAM (16 GiB) and
        // honors a configured queue_depth that fits within the budget.
        let mut config = SequenceConfig::default();
        config.queue_depth = 12;
        let standard = ResolvedResources::resolve_with_capacity(&config, host_32g, 8);
        assert_eq!(standard.mode, ResourceMode::Standard);
        assert_eq!(standard.memory_budget_bytes(), Some(16u64 << 30));
        assert_eq!(standard.workers, 4);
        let plan = plan_export(&config, &standard, 64, 32, 20, 1).expect("standard plan fits");
        assert_eq!(plan.queue_mode, QueueMode::Bounded(12));
        assert_eq!(plan.reader_cache_frames, 12);
        assert!(plan.reserved_bytes > 0);
        assert!(plan.reserved_bytes <= (16u64 << 30));

        // Tight RAM ceiling bounds BOTH the in-flight queue AND the decoder
        // cache so total reserved memory never exceeds the Standard budget.
        // For 256x256 frames (512 KiB/frame) in raw mode (0 deflate scratch):
        // 1 worker uses 3 * 512 KiB = 1.5 MiB; mandatory 2-frame decoder cache
        // uses 2 * 512 KiB = 1.0 MiB; under a 3 MiB budget, 0.5 MiB remains
        // for the queue => 1 queued frame and 2 cached frames (total = 3.0 MiB).
        let mut tight = SequenceConfig::default();
        tight.workers = 1;
        tight.queue_depth = 16;
        tight.memory_budget_mb = 3;
        let tight_res = ResolvedResources::resolve_with_capacity(&tight, host_32g, 8);
        assert_eq!(tight_res.memory_budget_bytes(), Some(3 * BYTES_PER_MIB));
        let tight_plan = plan_export(&tight, &tight_res, 256, 256, 20, 1).expect("tight plan fits");
        assert_eq!(tight_plan.queue_mode, QueueMode::Bounded(1));
        assert_eq!(tight_plan.reader_cache_frames, 2);
        assert_eq!(tight_plan.reserved_bytes, 3 * BYTES_PER_MIB);

        // Audit regression: 1024x1024 frames (8 MiB/frame), 64 MiB Standard
        // budget, 1 worker, requested queue_depth=16.
        // 1 worker = 24 MiB, mandatory 2-frame decoder cache = 16 MiB, leaving
        // 24 MiB (3 frames) for queue => queue=3, reader_cache_frames=2,
        // reserved=64 MiB <= 64 MiB (never retains 16 frames = 128 MiB).
        let mut hd_tight = SequenceConfig::default();
        hd_tight.workers = 1;
        hd_tight.queue_depth = 16;
        hd_tight.memory_budget_mb = 64;
        let hd_res = ResolvedResources::resolve_with_capacity(&hd_tight, host_32g, 8);
        let hd_plan =
            plan_export(&hd_tight, &hd_res, 1024, 1024, 18, 1).expect("1024x1024 plan fits 64 MiB");
        assert_eq!(hd_plan.workers, 1);
        assert_eq!(hd_plan.queue_mode, QueueMode::Bounded(3));
        assert_eq!(hd_plan.reader_cache_frames, 2);
        assert!(
            hd_plan.reserved_bytes <= 64 * BYTES_PER_MIB,
            "reserved bytes {} must respect 64 MiB budget",
            hd_plan.reserved_bytes
        );

        // Multi-reader timeline accounts for every open reader's decoder cache:
        // with 3 open 1024x1024 readers (min 2 frames each = 48 MiB) plus 1
        // worker (24 MiB) plus 1 queued frame (8 MiB) = 80 MiB > 64 MiB.
        let multi_err = plan_export(&hd_tight, &hd_res, 1024, 1024, 18, 3)
            .expect_err("3 readers' decoder caches exceed 64 MiB budget");
        assert!(
            multi_err.contains("decoder cache") && multi_err.contains("memory budget"),
            "refusal explains decoder cache budget: {multi_err}"
        );

        // A frame whose minimum working set exceeds the active RAM budget is
        // refused cleanly in Standard mode, and succeeds uncapped in YOLO mode.
        let mut too_small = SequenceConfig::default();
        too_small.memory_budget_mb = 1;
        let small_res = ResolvedResources::resolve_with_capacity(&too_small, host_32g, 8);
        let err = plan_export(&too_small, &small_res, 512, 512, 4, 1)
            .expect_err("512x512 frame working set exceeds 1 MiB Standard budget");
        assert!(
            err.contains("memory budget"),
            "refusal explains the memory budget: {err}"
        );

        too_small.yolo = true;
        let yolo_res = ResolvedResources::resolve_with_capacity(&too_small, host_32g, 8);
        assert_eq!(yolo_res.mode, ResourceMode::Yolo);
        assert_eq!(yolo_res.workers, 8);
        assert_eq!(yolo_res.memory_budget_bytes(), None);
        let yolo_plan = plan_export(&too_small, &yolo_res, 512, 512, 4, 1)
            .expect("YOLO lifts memory and queue caps");
        assert_eq!(yolo_plan.queue_mode, QueueMode::Unbounded);
        assert_eq!(yolo_plan.reader_cache_frames, 16);
        assert_eq!(yolo_plan.memory_budget_bytes, None);
        assert_eq!(yolo_plan.reserved_bytes, 0);
    }

    #[test]
    fn queue_depth_encoding_and_memory_budget_mb_are_read_from_the_request() {
        let mut fields = Map::new();
        fields.insert("encoding".into(), json!("zlib"));
        fields.insert("queue_depth".into(), json!(9));
        fields.insert("memory_budget_mb".into(), json!(256));
        fields.insert("yolo".into(), json!(true));
        let config = config_from_request(&fields).expect("request fields parse");
        assert_eq!(config.encoding, Encoding::Zlib);
        assert_eq!(config.queue_depth, 9);
        assert_eq!(config.memory_budget_mb, 256);
        assert!(config.yolo);

        let mut bad = Map::new();
        bad.insert("encoding".into(), json!("lz4"));
        let err = config_from_request(&bad).expect_err("unknown encoding is refused");
        assert!(err.contains("lz4"), "refusal names bad encoding: {err}");
    }

    #[test]
    fn collect_sequence_files_sorts_unpadded_names_in_natural_numeric_order() {
        let dir = std::env::temp_dir().join("farbfeld-sequence-unit-natural-sort");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the folder is made");
        let samples = vec![100u16, 200, 300, 65_535];
        let raw = encode_farbfeld(1, 1, &samples).expect("raw frame encodes");
        for number in [12u32, 2, 10, 1, 11, 3, 9, 4, 8, 5, 7, 6] {
            fs::write(dir.join(format!("frame{number}.ff")), &raw).expect("frame writes");
        }
        let (files, width, height) =
            collect_sequence_files(&dir).expect("unpadded sequence collects");
        assert_eq!((width, height), (1, 1));
        let names: Vec<String> = files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        let expected: Vec<String> = (1..=12).map(|n| format!("frame{n}.ff")).collect();
        assert_eq!(names, expected, "unpadded sequence must sort naturally");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_sequence_failure_leaves_no_partial_output() {
        let _lock = crate::overrides::test_env_lock();
        let root = std::env::temp_dir().join("farbfeld-sequence-unit-atomic-failure");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("root folder created");

        let mut config = SequenceConfig::default();
        config.workers = 1;
        let resources = ResolvedResources::resolve(&config);
        let plan = plan_export(&config, &resources, 4, 2, 3, 1).expect("plan fits");

        // Case 1: output folder does not exist yet; failure on frame 1 leaves
        // no output folder and no frame0001.ff behind.
        let fresh_output = root.join("fresh-out");
        let err = write_sequence(
            &fresh_output,
            &config,
            &resources,
            plan,
            4,
            2,
            |index| {
                if index == 0 {
                    Ok(vec![1000u16; 4 * 2 * 4])
                } else {
                    Err("simulated second-frame decode error".to_owned())
                }
            },
            3,
        )
        .err()
        .expect("mid-sequence error must fail");
        assert!(err.contains("simulated second-frame decode error"));
        assert!(
            !fresh_output.exists(),
            "failed export must not leave output directory behind"
        );
        let leftovers: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(
            leftovers.is_empty(),
            "failed export must not leave staging folders behind: {leftovers:?}"
        );

        // Case 2: output folder already exists with an unrelated file; failure
        // on frame 1 preserves the existing file and leaves no frame0001.ff or
        // staging folder behind.
        let existing_output = root.join("existing-out");
        fs::create_dir_all(&existing_output).expect("existing folder created");
        fs::write(existing_output.join("keep.txt"), b"keep").expect("sentinel written");
        let err = write_sequence(
            &existing_output,
            &config,
            &resources,
            plan,
            4,
            2,
            |index| {
                if index == 0 {
                    Ok(vec![1000u16; 4 * 2 * 4])
                } else {
                    // Wrong sample count simulating mixed-size clip failure.
                    Ok(vec![1000u16; 2 * 1 * 4])
                }
            },
            2,
        )
        .err()
        .expect("wrong sample count on second frame must fail");
        assert!(err.contains("samples"));
        let entries: Vec<String> = fs::read_dir(&existing_output)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            entries,
            vec!["keep.txt".to_owned()],
            "failed export into existing directory must leave no partial frames or staging dir"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn nonstandard_embedded_zlib_ff_file_is_refused() {
        let dir = std::env::temp_dir().join(format!(
            "farbfeld-sequence-unit-nonstandard-ff-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("folder created");
        let samples = vec![1000u16; 8 * 8 * 4];
        let raw = encode_farbfeld(8, 8, &samples).expect("raw encodes");
        let mut legacy_nonstandard = Vec::new();
        legacy_nonstandard.extend_from_slice(&raw[..16]);
        legacy_nonstandard.extend_from_slice(&zlib_stream(&raw[16..], 6));
        let path = dir.join("nonstandard.ff");
        fs::write(&path, &legacy_nonstandard).expect("nonstandard file written");
        let err = read(&path).expect_err("nonstandard embedded-zlib .ff must be refused");
        assert!(
            err.contains("standard raw farbfeld"),
            "refusal explains standard raw farbfeld size mismatch: {err}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn oversized_trailing_bytes_are_rejected_before_allocating() {
        let dir = std::env::temp_dir().join(format!(
            "farbfeld-sequence-unit-oversized-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("folder created");

        // 1x1 raw .ff header + valid 8-byte pixel + 256 KiB of trailing junk.
        let mut bloated_raw = encode_farbfeld(1, 1, &[1, 2, 3, 65_535]).expect("1x1 raw");
        bloated_raw.resize(bloated_raw.len() + 256 * 1024, 0xAA);
        let raw_path = dir.join("bloated.ff");
        fs::write(&raw_path, &bloated_raw).expect("bloated raw written");
        let err = read_bounded(&raw_path, Some(1024))
            .expect_err("raw .ff with excessive trailing bytes must be rejected");
        assert!(
            err.contains("trailing bytes"),
            "refusal reports trailing bytes: {err}"
        );

        // 1x1 .ff.gz file with excessive trailing bytes beyond compressed bound.
        let mut bloated_gz =
            encode_farbfeld_with_encoding(1, 1, &[1, 2, 3, 65_535], Encoding::Gzip, 6)
                .expect("1x1 gzip");
        bloated_gz.resize(bloated_gz.len() + 128 * 1024, 0xBB);
        let gz_path = dir.join("bloated.ff.gz");
        fs::write(&gz_path, &bloated_gz).expect("bloated gzip written");
        let gz_err = read_bounded(&gz_path, Some(1024))
            .expect_err("oversized .ff.gz must be rejected before allocating");
        assert!(
            gz_err.contains("exceeding") || gz_err.contains("trailing"),
            "refusal reports oversized compressed file: {gz_err}"
        );

        // Small trailing byte right after valid gzip trailer is also rejected.
        let mut trailer_junk =
            encode_farbfeld_with_encoding(1, 1, &[1, 2, 3, 65_535], Encoding::Gzip, 6)
                .expect("1x1 gzip");
        trailer_junk.push(0x00);
        let junk_path = dir.join("junk.ff.gz");
        fs::write(&junk_path, &trailer_junk).expect("junk gzip written");
        let junk_err = read(&junk_path).expect_err("trailing byte after gzip trailer must fail");
        assert!(
            junk_err.contains("trailing bytes"),
            "refusal reports trailing bytes after gzip stream: {junk_err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn huge_digits_request_is_rejected_without_allocating_filename() {
        let mut fields = Map::new();
        fields.insert("digits".into(), json!(u32::MAX));
        let err = config_from_request(&fields)
            .expect_err("u32::MAX digits must be rejected without allocating");
        assert!(
            err.contains("255-byte"),
            "refusal explains 255-byte filename limit: {err}"
        );

        let direct_err = frame_file_name("frame", 1, u32::MAX)
            .expect_err("frame_file_name must check limit before allocating");
        assert!(direct_err.contains("255-byte"), "{direct_err}");

        let status_err = operation(&json!({
            "action": "status",
            "digits": u32::MAX,
        }))
        .expect_err("status with u32::MAX digits must fail cleanly");
        assert!(status_err.contains("255-byte"), "{status_err}");

        // Boundary check: exactly 255 bytes succeeds; 256 bytes is rejected.
        // prefix "f" (1) + digits (251) + ".ff" (3) = 255 for Raw.
        let ok_raw = frame_file_name_for_encoding("f", 1, 251, Encoding::Raw)
            .expect("255-byte raw filename fits");
        assert_eq!(ok_raw.len(), 255);
        // Same prefix + digits with ".ff.gz" (6) = 258 bytes -> rejected before allocating.
        let bad_gz = frame_file_name_for_encoding("f", 1, 251, Encoding::Gzip)
            .expect_err("258-byte gzip filename must be rejected");
        assert!(bad_gz.contains("255-byte"), "{bad_gz}");
    }

    #[test]
    fn import_overwrite_failure_preserves_existing_destination() {
        let _lock = crate::overrides::test_env_lock();
        let dir = std::env::temp_dir().join(format!(
            "farbfeld-sequence-unit-overwrite-preserve-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("folder created");

        let sentinel_bytes = b"EXISTING-MOVIE-SENTINEL-CONTENT-DO-NOT-DELETE";
        let dest = dir.join("existing.mov");
        fs::write(&dest, sentinel_bytes).expect("sentinel destination written");

        // Case 1: truncated 1x1 raw .ff file with overwrite=true.
        let truncated_path = dir.join("truncated.ff");
        let mut trunc = encode_farbfeld(1, 1, &[1, 2, 3, 65_535]).expect("1x1 raw");
        trunc.truncate(trunc.len() - 4);
        fs::write(&truncated_path, &trunc).expect("truncated .ff written");

        let mut config = SequenceConfig::default();
        config.overwrite = true;
        let err = import_sequence(&config, &truncated_path, &dest)
            .expect_err("truncated input must fail import");
        assert!(err.contains("truncated"), "{err}");
        assert_eq!(
            fs::read(&dest).expect("sentinel destination must still exist"),
            sentinel_bytes,
            "failed overwrite import must preserve existing destination untouched"
        );

        // Case 2: 2-frame .ff.gz folder where frame 2 has a valid header and
        // file length but a corrupted CRC-32 checksum (fails mid-import).
        let seq_dir = dir.join("corrupt-seq");
        fs::create_dir_all(&seq_dir).expect("seq dir created");
        let good = encode_farbfeld_with_encoding(2, 2, &[1000u16; 16], Encoding::Gzip, 6)
            .expect("good gzip frame");
        let mut bad = good.clone();
        let crc_pos = bad.len() - 8;
        bad[crc_pos] ^= 0xFF; // corrupt gzip CRC-32
        fs::write(seq_dir.join("frame0001.ff.gz"), &good).expect("frame 1 written");
        fs::write(seq_dir.join("frame0002.ff.gz"), &bad).expect("frame 2 written");

        let err2 = import_sequence(&config, &seq_dir, &dest)
            .expect_err("corrupt frame 2 CRC-32 must fail mid-import");
        assert!(err2.contains("CRC-32"), "{err2}");
        assert_eq!(
            fs::read(&dest).expect("sentinel destination must still exist after mid-import error"),
            sentinel_bytes,
            "mid-import failure with overwrite=true must preserve existing destination"
        );

        // Verify no leftover temp staging files remain in `dir`.
        let leftover_tmps: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "failed staged import must clean up temp file: {leftover_tmps:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}