//! Native APNG animation import and export for animated images.
//!
//! The decoder and the encoder are the product's own. An APNG is read as a
//! stream of PNG chunks with verified CRC-32 checksums: the IHDR geometry,
//! the animation control chunk, and the frame control and frame data chunks
//! that carry every frame. Each frame is inflated with a self-contained DEFLATE
//! decoder (stored, fixed and dynamic Huffman blocks), unfiltered, and expanded
//! to 8-bit RGBA, then composed onto a canvas that honours the disposal and
//! blending operators the file declares. The encoder writes the same chunks
//! back: an IHDR of colour type six, an animation control chunk carrying the
//! frame count and the loop count, one frame control chunk and one image chunk
//! per frame, compressed with a self-contained DEFLATE encoder of the kind the
//! request names, and the stream ends at IEND. No third-party engine is linked
//! and nothing is shelled out, so the same request always gives the same file.
//!
//! Import decodes an animated PNG onto the timeline: one clip per frame on a
//! video track, timed by the modal frame delay of the file, written as an edit
//! list, with optional per-frame RGBA pictures in a folder. Export encodes a
//! source video or a timeline that draws from video files and PNG folders into
//! a single APNG, with a runtime-configurable frame range, frame rate, loop
//! count, compression kind, alpha handling, blend and disposal operators,
//! output geometry and worker count. The frame rate, the loop count, the
//! compression, the alpha, the blend, the disposal, the geometry, the frame
//! range, the worker count and YOLO mode are all runtime-configurable, and the
//! operations panel, the command line, the served tool and the settings
//! registry all derive from this one operation.
//!
//! Frames are encoded in memory-budget-sized batches against the active R16
//! residency ledger rather than holding every source picture and the complete
//! output file in memory at once, and the staged output file is published
//! atomically.

use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::footage::{PrecisionFrame, PrecisionVideoReader};
use crate::media_pipeline::compute::{self, ComputeTopology};
use crate::media_pipeline::types::MemoryPolicy;
use crate::memory_budget::{
    measure_system, shared_ledger, shared_mode, BudgetLease, UNBOUNDED_CEILING,
};
use crate::timeline_edl::{Clip, Rational, Timebase, Timeline, TrackKind};

pub type R<T> = Result<T, String>;

/// The name the operation carries on every surface.
pub const OPERATION_NAME: &str = "apng_animation";

/// The actions the operation runs.
pub const ACTIONS: &[&str] = &["import", "export"];

/// The DEFLATE kinds the encoder can write.
pub const COMPRESSIONS: &[&str] = &["stored", "fixed", "dynamic"];

/// The alpha handlings the encoder can apply.
pub const ALPHAS: &[&str] = &["keep", "opaque"];

/// The blend operators a frame can carry.
pub const BLENDS: &[&str] = &["source", "over"];

/// The disposal operators a frame can carry.
pub const DISPOSALS: &[&str] = &["none", "background", "previous"];

/// The fields the operations panel draws and every surface may carry.
pub const FIELDS: &[&str] = &[
    "action",
    "source",
    "output",
    "timeline",
    "timeline_text",
    "sources",
    "frame_start",
    "frame_end",
    "frame_rate",
    "num_plays",
    "compression",
    "alpha",
    "blend",
    "disposal",
    "width",
    "height",
    "frames_dir",
    "overwrite",
    "workers",
    "yolo",
];

/// The fields that belong to each job and may not be carried by a saved
/// default.
const REQUEST_ONLY_DEFAULT_FIELDS: &[&str] = &[
    "action",
    "source",
    "output",
    "timeline",
    "timeline_text",
    "sources",
    "frames_dir",
];

/// The largest dimension an APNG frame or canvas carries, in pixels (the
/// unsigned 32-bit fields of a frame control chunk are larger, but the PNG
/// image itself is bounded by the 16-bit image dimensions of the IHDR of the
/// default image and by practical decoders).
pub const APNG_MAX_DIMENSION: u64 = u16::MAX as u64;

/// The PNG signature every PNG and APNG stream starts with.
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

/// The largest compressed block a stored DEFLATE stream carries, in bytes.
const STORED_BLOCK_BYTES: usize = 65535;

/// The size of the DEFLATE match hash table, in entries (power of two).
const HASH_BITS: u32 = 16;
const HASH_SIZE: usize = 1 << HASH_BITS;

/// The match chain length the fixed encoder walks.
const FIXED_CHAIN: usize = 128;

/// The match chain length the dynamic encoder walks.
const DYNAMIC_CHAIN: usize = 256;

/// The largest frame the batched encoder holds at once.
const MAX_BATCH: usize = 32;

/// The frame rate a timeline export falls back to when nothing names one.
const DEFAULT_FRAME_RATE: f64 = 25.0;

/// The capacity of the staged output writer, in bytes.
const STAGING_BUF_BYTES: usize = 64 * 1024;

/// The largest edit list text the timeline export reads, in bytes.
const MAX_TIMELINE_TEXT_BYTES: u64 = 16 * 1024 * 1024;

/// The length and distance tables of the DEFLATE format (RFC 1951).
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LENGTH_BITS: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_BITS: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];
/// The order the code-length code lengths travel in inside a dynamic block.
const CLCLEN: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

/// The configuration of one APNG animation request.
pub struct Settings {
    pub action: String,
    pub source: Option<PathBuf>,
    pub output: PathBuf,
    pub timeline: Option<PathBuf>,
    pub timeline_text: Option<String>,
    pub sources: BTreeMap<String, PathBuf>,
    pub frame_start: u64,
    pub frame_end: u64,
    pub frame_rate: Option<f64>,
    pub num_plays: u64,
    pub compression: String,
    pub alpha: String,
    pub blend: String,
    pub disposal: String,
    pub width: u64,
    pub height: u64,
    pub frames_dir: Option<PathBuf>,
    pub overwrite: bool,
    pub workers: u64,
    pub yolo: bool,
}

impl Settings {
    /// Reads the configuration of the operation from a request.
    pub fn read(request: &Value) -> R<Settings> {
        let map = request
            .as_object()
            .ok_or_else(|| "The request must be an object".to_owned())?;
        let mut settings = Settings {
            action: "export".to_owned(),
            source: None,
            output: PathBuf::new(),
            timeline: None,
            timeline_text: None,
            sources: BTreeMap::new(),
            frame_start: 0,
            frame_end: 0,
            frame_rate: None,
            num_plays: 0,
            compression: "fixed".to_owned(),
            alpha: "keep".to_owned(),
            blend: "over".to_owned(),
            disposal: "background".to_owned(),
            width: 0,
            height: 0,
            frames_dir: None,
            overwrite: false,
            workers: 0,
            yolo: false,
        };
        settings.action = choice(map.get("action"), "action", ACTIONS)?;
        settings.source = path_field(map.get("source"), "source")?;
        settings.output = path_field(map.get("output"), "output")?
            .ok_or_else(|| "The request carries no output path".to_owned())?;
        settings.timeline = path_field(map.get("timeline"), "timeline")?;
        settings.timeline_text = text_field(map.get("timeline_text"), "timeline_text")?;
        settings.sources = sources_field(map.get("sources"))?;
        settings.frame_start = u64_field(map.get("frame_start"), "frame_start")?;
        settings.frame_end = u64_field(map.get("frame_end"), "frame_end")?;
        settings.frame_rate = f64_field(map.get("frame_rate"), "frame_rate")?;
        settings.num_plays = u64_field(map.get("num_plays"), "num_plays")?;
        settings.compression = choice(map.get("compression"), "compression", COMPRESSIONS)?;
        settings.alpha = choice(map.get("alpha"), "alpha", ALPHAS)?;
        settings.blend = choice(map.get("blend"), "blend", BLENDS)?;
        settings.disposal = choice(map.get("disposal"), "disposal", DISPOSALS)?;
        settings.width = bounded_u64(map.get("width"), "width")?;
        settings.height = bounded_u64(map.get("height"), "height")?;
        settings.frames_dir = path_field(map.get("frames_dir"), "frames_dir")?;
        settings.overwrite = bool_field(map.get("overwrite"), "overwrite")?;
        settings.workers = u64_field(map.get("workers"), "workers")?;
        settings.yolo = bool_field(map.get("yolo"), "yolo")?;
        Ok(settings)
    }

    /// The frame rate of the export as a rational, from the setting or the
    /// given fallback.
    pub fn rate_or(&self, fallback: Rational) -> Rational {
        match self.frame_rate {
            Some(rate) => rational_from_f64(rate).unwrap_or(fallback),
            None => fallback,
        }
    }
}

/// Builds a rational from a frame rate in pictures per second.
fn rational_from_f64(rate: f64) -> Option<Rational> {
    if !rate.is_finite() || rate <= 0.0 {
        return None;
    }
    let scaled = (rate * 1000.0).round() as i64;
    if scaled <= 0 {
        return None;
    }
    Rational::checked_new(scaled, 1000)
}

/// The frame rate the operation falls back to when nothing names one.
fn default_rate() -> Rational {
    rational_from_f64(DEFAULT_FRAME_RATE).unwrap_or_else(|| Rational::new(25, 1))
}

/// Reads one field as a choice of the named set.
fn choice(value: Option<&Value>, name: &str, allowed: &[&str]) -> R<String> {
    match value {
        None | Some(Value::Null) => Ok(allowed[0].to_owned()),
        Some(Value::String(text)) => {
            let text = text.trim();
            if allowed.contains(&text) {
                Ok(text.to_owned())
            } else {
                Err(format!(
                    "The {name} {text:?} is not one of {}",
                    allowed.join(", ")
                ))
            }
        }
        Some(other) => Err(format!(
            "The {name} {other} is not text naming one of {}",
            allowed.join(", ")
        )),
    }
}

/// Reads one field as a path.
fn path_field(value: Option<&Value>, name: &str) -> R<Option<PathBuf>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(Some(PathBuf::from(text.trim()))),
        Some(Value::String(_)) => Err(format!("The {name} is empty")),
        Some(other) => Err(format!("The {name} {other} is not a path")),
    }
}

/// Reads one field as text.
fn text_field(value: Option<&Value>, name: &str) -> R<Option<String>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(other) => Err(format!("The {name} {other} is not text")),
    }
}

/// Reads the sources field: a map from the name of a reel to the path it
/// draws from.
fn sources_field(value: Option<&Value>) -> R<BTreeMap<String, PathBuf>> {
    let mut sources = BTreeMap::new();
    match value {
        None | Some(Value::Null) => {}
        Some(Value::Object(map)) => {
            for (reel, path) in map {
                let path = path
                    .as_str()
                    .ok_or_else(|| format!("The source of reel {reel} must be a path"))?;
                if path.trim().is_empty() {
                    return Err(format!("The source of reel {reel} is empty"));
                }
                sources.insert(reel.clone(), PathBuf::from(path.trim()));
            }
        }
        Some(other) => {
            return Err(format!(
                "The sources {other} are not a map from the name of a reel to a path"
            ))
        }
    }
    Ok(sources)
}

/// Reads one field as a whole number of pictures or loops.
fn u64_field(value: Option<&Value>, name: &str) -> R<u64> {
    match value {
        None | Some(Value::Null) => Ok(0),
        Some(Value::Number(number)) => {
            if let Some(signed) = number.as_i64() {
                if signed < 0 {
                    return Err(format!("The {name} {signed} is not zero or greater"));
                }
                Ok(signed as u64)
            } else if let Some(float) = number.as_f64() {
                if float < 0.0 || float.fract() != 0.0 {
                    return Err(format!(
                        "The {name} {float} is not a whole number of pictures"
                    ));
                }
                Ok(float as u64)
            } else {
                Err(format!("The {name} does not carry a whole number"))
            }
        }
        Some(Value::String(text)) => text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("The {name} {:?} is not a whole number", text.trim())),
        Some(other) => Err(format!("The {name} {other} is not a whole number")),
    }
}

/// Reads one field as a bounded dimension.
fn bounded_u64(value: Option<&Value>, name: &str) -> R<u64> {
    let parsed = u64_field(value, name)?;
    if parsed > APNG_MAX_DIMENSION {
        return Err(format!(
            "The {name} {parsed} reaches past the {} pixels an APNG carries",
            APNG_MAX_DIMENSION
        ));
    }
    Ok(parsed)
}

/// Reads one field as a positive fraction.
fn f64_field(value: Option<&Value>, name: &str) -> R<Option<f64>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let float = number.as_f64().ok_or_else(|| {
                format!("The {name} does not carry a number of pictures per second")
            })?;
            if !float.is_finite() || float <= 0.0 {
                return Err(format!(
                    "The {name} {float} is not a positive number of pictures per second"
                ));
            }
            Ok(Some(float))
        }
        Some(Value::String(text)) => {
            let text = text.trim();
            if text.is_empty() {
                // An empty text field carries no rate, so the timing of the
                // source or the timeline stands.
                return Ok(None);
            }
            let float = text
                .parse::<f64>()
                .map_err(|_| format!("The {name} {:?} is not a number", text.trim()))?;
            if !float.is_finite() || float <= 0.0 {
                return Err(format!(
                    "The {name} {float} is not a positive number of pictures per second"
                ));
            }
            Ok(Some(float))
        }
        Some(other) => Err(format!(
            "The {name} {other} is not a number of pictures per second"
        )),
    }
}

/// Reads one field as a switch.
fn bool_field(value: Option<&Value>, name: &str) -> R<bool> {
    match value {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(Value::String(text)) => match text.trim() {
            "true" => Ok(true),
            "false" => Ok(false),
            other => Err(format!("The {name} {other:?} is not true or false")),
        },
        Some(other) => Err(format!("The {name} {other} is not true or false")),
    }
}

/// Refuses keys the operation does not read.
fn refuse_unknown_keys(map: &Map<String, Value>, subject: &str, target: &str) -> R<()> {
    let mut names = map
        .keys()
        .map(String::as_str)
        .filter(|key| !FIELDS.contains(key))
        .collect::<Vec<_>>();
    if names.is_empty() {
        return Ok(());
    }
    names.sort_unstable();
    Err(format!(
        "{subject} carries {}, which {target} does not read. It reads {}.",
        names.join(", "),
        FIELDS.join(", ")
    ))
}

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
    refuse_unknown_keys(map, "The request", "the operation")?;
    Settings::read(input)?;
    Ok(action)
}

/// Validates the saved defaults of the operation before they are written or
/// loaded. The paths, the edit list and the action belong to each job, so a
/// saved default may not carry them.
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
    refuse_unknown_keys(map, "The saved defaults", "the operation")?;
    let probe = json!({"action": "export", "output": "out.png"});
    for (field, value) in map {
        let mut request = probe.clone();
        request
            .as_object_mut()
            .expect("the probe is an object")
            .insert(field.clone(), value.clone());
        Settings::read(&request)?;
    }
    Ok(())
}

/// The fields an action accepts.
pub fn allowed_fields_for_action(action: &str) -> Result<Vec<&'static str>, String> {
    let fields: Vec<&'static str> = match action {
        "import" => vec![
            "action",
            "source",
            "output",
            "frames_dir",
            "frame_start",
            "frame_end",
            "frame_rate",
            "width",
            "height",
            "overwrite",
            "workers",
            "yolo",
        ],
        "export" => vec![
            "action",
            "source",
            "timeline",
            "timeline_text",
            "sources",
            "output",
            "frame_start",
            "frame_end",
            "frame_rate",
            "num_plays",
            "compression",
            "alpha",
            "blend",
            "disposal",
            "width",
            "height",
            "overwrite",
            "workers",
            "yolo",
        ],
        other => {
            return Err(format!(
                "unknown action {other}; the actions are {}",
                ACTIONS.join(", ")
            ))
        }
    };
    Ok(fields)
}

/// Runs the APNG animation operation.
pub fn operation(input: &Value) -> R<Value> {
    let action = validate_request(input)?;
    let settings = Settings::read(input)?;
    match action.as_str() {
        "import" => import(&settings),
        _ => export(&settings),
    }
}

// ---------------------------------------------------------------------------
// Checksums
// ---------------------------------------------------------------------------

/// The CRC-32 of the PNG format, over the chunk type and its payload.
fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

/// The Adler-32 of the zlib format, over the uncompressed stream.
fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

// ---------------------------------------------------------------------------
// Bit reading (DEFLATE streams are packed least-significant bit first)
// ---------------------------------------------------------------------------

/// A bounded least-significant-bit-first reader over a DEFLATE stream.
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    buffer: u32,
    count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, byte_pos: 0, buffer: 0, count: 0 }
    }

    /// Fetches bytes until the buffer holds at least `at_least` bits, and no
    /// further. A read near the end of the stream must not demand bits the
    /// stream no longer carries when the buffer already holds enough.
    fn fill(&mut self, at_least: u32) -> R<()> {
        while self.count < at_least {
            let byte = *self
                .data
                .get(self.byte_pos)
                .ok_or_else(|| "The DEFLATE stream ends in the middle of a code".to_owned())?;
            self.buffer |= (byte as u32) << self.count;
            self.byte_pos += 1;
            self.count += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, count: u32) -> R<u32> {
        if count == 0 {
            return Ok(0);
        }
        self.fill(count)?;
        let value = self.buffer & ((1u32 << count) - 1);
        self.buffer >>= count;
        self.count -= count;
        Ok(value)
    }

    fn read_bit(&mut self) -> R<u32> {
        self.read_bits(1)
    }

    /// Drops the bits that remain in the current byte so the next read starts
    /// at a byte boundary, as a stored DEFLATE block requires.
    fn align_byte(&mut self) {
        let consumed = (self.byte_pos as u32) * 8 - self.count;
        let discard = (8 - consumed % 8) % 8;
        if discard > 0 {
            self.buffer >>= discard;
            self.count -= discard;
        }
    }
}

// ---------------------------------------------------------------------------
// Huffman decoding tables
// ---------------------------------------------------------------------------

/// A canonical Huffman decoding table of the DEFLATE format.
struct Tree {
    counts: Vec<u16>,
    symbols: Vec<u16>,
}

/// Builds the decoding table of the given code lengths.
fn build_tree(lengths: &[u8]) -> R<Tree> {
    let max_len = lengths.iter().map(|&l| l as usize).max().unwrap_or(0);
    if max_len > 15 {
        return Err("A DEFLATE code is longer than fifteen bits".to_owned());
    }
    let mut counts = vec![0u16; 16];
    for &l in lengths {
        if l > 0 {
            counts[l as usize] += 1;
        }
    }
    let mut offsets = vec![0u16; 16];
    for i in 1..16 {
        offsets[i] = offsets[i - 1] + counts[i - 1];
    }
    let mut symbols = vec![0u16; lengths.len()];
    for (i, &l) in lengths.iter().enumerate() {
        if l > 0 {
            symbols[offsets[l as usize] as usize] = i as u16;
            offsets[l as usize] += 1;
        }
    }
    Ok(Tree { counts, symbols })
}

/// Decodes one canonical Huffman symbol, one bit at a time.
fn decode_symbol(reader: &mut BitReader, tree: &Tree) -> R<u16> {
    let mut code: i32 = 0;
    let mut first: i32 = 0;
    let mut index: i32 = 0;
    for len in 1..=15 {
        code |= reader.read_bit()? as i32;
        let count = tree.counts[len] as i32;
        if code - first < count {
            return Ok(tree.symbols[(index + (code - first)) as usize]);
        }
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    Err("A DEFLATE code does not terminate".to_owned())
}

/// The code lengths of the fixed literal/length tree.
fn fixed_litlen_lengths() -> Vec<u8> {
    let mut lengths = vec![0u8; 288];
    for (i, slot) in lengths.iter_mut().enumerate() {
        *slot = match i {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    lengths
}

/// The code lengths of the fixed distance tree.
fn fixed_dist_lengths() -> Vec<u8> {
    vec![5; 30]
}

// ---------------------------------------------------------------------------
// DEFLATE decoding
// ---------------------------------------------------------------------------

/// Inflates a zlib stream, bounded by `max_out` uncompressed bytes.
fn inflate_zlib(data: &[u8], max_out: usize) -> R<Vec<u8>> {
    if data.len() < 2 {
        return Err("The zlib stream is truncated".to_owned());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0f != 8 {
        return Err(format!(
            "The zlib stream uses compression method {} rather than DEFLATE",
            cmf & 0x0f
        ));
    }
    if (u16::from(cmf) * 256 + u16::from(flg)) % 31 != 0 {
        return Err("The zlib header does not check out".to_owned());
    }
    if flg & 0x20 != 0 {
        return Err("The zlib stream carries a preset dictionary".to_owned());
    }
    let mut reader = BitReader::new(&data[2..]);
    let mut out: Vec<u8> = Vec::new();
    loop {
        let final_block = reader.read_bit()?;
        let block_type = reader.read_bits(2)?;
        match block_type {
            0 => {
                reader.align_byte();
                let len = reader.read_bits(16)? as usize;
                let nlen = reader.read_bits(16)? as usize;
                if len != (!(nlen as u16)) as usize {
                    return Err("A stored DEFLATE block does not check out".to_owned());
                }
                let start = out.len();
                out.reserve(start + len);
                for _ in 0..len {
                    let byte = reader.read_bits(8)? as u8;
                    out.push(byte);
                }
                if out.len() > max_out {
                    return Err("The inflated stream exceeds the memory budget".to_owned());
                }
            }
            1 => {
                let litlen = build_tree(&fixed_litlen_lengths())?;
                let dist = build_tree(&fixed_dist_lengths())?;
                inflate_block(&mut reader, &litlen, &dist, &mut out, max_out)?;
            }
            2 => {
                let (litlen, dist) = read_dynamic_trees(&mut reader)?;
                inflate_block(&mut reader, &litlen, &dist, &mut out, max_out)?;
            }
            other => {
                return Err(format!(
                    "A DEFLATE block carries the reserved type {other}"
                ))
            }
        }
        if final_block == 1 {
            break;
        }
    }
    // The Adler-32 of the uncompressed stream closes the zlib stream at the
    // byte boundary the last block left, so the reader aligns before it.
    reader.align_byte();
    let mut checksum = [0u8; 4];
    for slot in checksum.iter_mut() {
        *slot = reader.read_bits(8)? as u8;
    }
    let stored = u32::from_be_bytes(checksum);
    if stored != adler32(&out) {
        return Err("The inflated stream does not match its Adler-32".to_owned());
    }
    Ok(out)
}

/// Decodes the trees of one dynamic DEFLATE block.
fn read_dynamic_trees(reader: &mut BitReader) -> R<(Tree, Tree)> {
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    let mut cl_lengths = [0u8; 19];
    for i in 0..hclen {
        let value = reader.read_bits(3)? as u8;
        cl_lengths[CLCLEN[i]] = value;
    }
    let cl_tree = build_tree(&cl_lengths)?;
    let total = hlit + hdist;
    let mut lengths = vec![0u8; total];
    let mut i = 0;
    while i < total {
        let symbol = decode_symbol(reader, &cl_tree)?;
        match symbol {
            0..=15 => {
                lengths[i] = symbol as u8;
                i += 1;
            }
            16 => {
                if i == 0 {
                    return Err("A DEFLATE code-length repeat has nothing to repeat".to_owned());
                }
                let previous = lengths[i - 1];
                let repeat = reader.read_bits(2)? as usize + 3;
                for slot in lengths.iter_mut().take(i + repeat).skip(i) {
                    *slot = previous;
                }
                i += repeat;
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                i += repeat;
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                i += repeat;
            }
            other => {
                return Err(format!(
                    "The DEFLATE code-length alphabet carries the reserved symbol {other}"
                ))
            }
        }
        if i > total {
            return Err("A DEFLATE code-length repeat runs past the block".to_owned());
        }
    }
    let litlen = build_tree(&lengths[..hlit])?;
    let dist = build_tree(&lengths[hlit..])?;
    Ok((litlen, dist))
}

/// Decodes one DEFLATE block of literal, length and distance symbols.
fn inflate_block(
    reader: &mut BitReader,
    litlen: &Tree,
    dist: &Tree,
    out: &mut Vec<u8>,
    max_out: usize,
) -> R<()> {
    loop {
        let symbol = decode_symbol(reader, litlen)?;
        if symbol < 256 {
            out.push(symbol as u8);
            if out.len() > max_out {
                return Err("The inflated stream exceeds the memory budget".to_owned());
            }
        } else if symbol == 256 {
            return Ok(());
        } else {
            let index = symbol as usize - 257;
            if index >= LENGTH_BASE.len() {
                return Err(format!(
                    "The DEFLATE stream carries the reserved length symbol {symbol}"
                ));
            }
            let mut length = LENGTH_BASE[index] as usize;
            if LENGTH_BITS[index] > 0 {
                length += reader.read_bits(LENGTH_BITS[index] as u32)? as usize;
            }
            let dist_symbol = decode_symbol(reader, dist)? as usize;
            if dist_symbol >= DIST_BASE.len() {
                return Err(format!(
                    "The DEFLATE stream carries the reserved distance symbol {dist_symbol}"
                ));
            }
            let mut distance = DIST_BASE[dist_symbol] as usize;
            if DIST_BITS[dist_symbol] > 0 {
                distance += reader.read_bits(DIST_BITS[dist_symbol] as u32)? as usize;
            }
            if distance == 0 || distance > out.len() {
                return Err(format!(
                    "A DEFLATE match reaches {distance} bytes back into {} bytes",
                    out.len()
                ));
            }
            let start = out.len() - distance;
            out.reserve(out.len() + length);
            for k in 0..length {
                let byte = out[start + k];
                out.push(byte);
            }
            if out.len() > max_out {
                return Err("The inflated stream exceeds the memory budget".to_owned());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PNG chunk parsing
// ---------------------------------------------------------------------------

/// The geometry and pixel layout of the default image of a PNG.
#[derive(Debug)]
struct PngHeader {
    width: u32,
    height: u32,
    depth: u8,
    color: u8,
}

/// One frame of an APNG: its control chunk and its concatenated image data.
#[derive(Debug)]
struct AssembledFrame {
    seq: u32,
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    delay_num: u32,
    delay_den: u32,
    dispose: u8,
    blend: u8,
    data: Vec<u8>,
}

/// A parsed PNG or APNG file.
#[derive(Debug)]
struct PngFile {
    header: PngHeader,
    palette: Vec<u8>,
    transparency: Option<Vec<u8>>,
    num_plays: u32,
    frames: Vec<AssembledFrame>,
}

/// Parses the chunks of a PNG or APNG stream, verifying every CRC-32.
fn parse_png(data: &[u8], path: &str) -> R<PngFile> {
    if data.len() < 8 || data[..8] != PNG_SIGNATURE {
        return Err(format!("{path} lacks a valid PNG signature"));
    }
    let mut at = 8usize;
    let mut header: Option<PngHeader> = None;
    let mut palette: Vec<u8> = Vec::new();
    let mut transparency: Option<Vec<u8>> = None;
    let mut num_frames = 0u32;
    let mut num_plays = 0u32;
    let mut has_actl = false;
    let mut frames: Vec<AssembledFrame> = Vec::new();
    let mut seen_iend = false;
    while at < data.len() {
        if at + 12 > data.len() {
            return Err(format!("{path} ends in the middle of a chunk"));
        }
        let len = u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
            as usize;
        let kind: [u8; 4] = [data[at + 4], data[at + 5], data[at + 6], data[at + 7]];
        let data_start = at + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| format!("{path} carries a chunk length that overflows"))?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| format!("{path} carries a chunk CRC that overflows"))?;
        if crc_end > data.len() {
            return Err(format!("{path} ends in the middle of a chunk payload"));
        }
        let expected = u32::from_be_bytes([data[data_end], data[data_end + 1], data[data_end + 2], data[data_end + 3]]);
        if crc32(&data[data_start - 4..data_end]) != expected {
            return Err(format!(
                "The {} chunk of {path} fails CRC-32 verification",
                String::from_utf8_lossy(&kind)
            ));
        }
        let chunk = &data[data_start..data_end];
        match &kind {
            b"IHDR" => {
                if header.is_some() || len != 13 {
                    return Err(format!("{path} carries an invalid IHDR"));
                }
                let width = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let height = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                let depth = chunk[8];
                let color = chunk[9];
                let compression = chunk[10];
                let filter = chunk[11];
                let interlace = chunk[12];
                if width == 0 || height == 0 {
                    return Err(format!("{path} declares a zero width or height"));
                }
                if width > APNG_MAX_DIMENSION as u32 || height > APNG_MAX_DIMENSION as u32 {
                    return Err(format!(
                        "{path} declares {} by {}, past the {} pixels an APNG carries",
                        width,
                        height,
                        APNG_MAX_DIMENSION
                    ));
                }
                if compression != 0 || filter != 0 {
                    return Err(format!("{path} uses unsupported PNG compression or filter method"));
                }
                if interlace != 0 {
                    return Err(format!("{path} is interlaced, which this operation does not read"));
                }
                let valid_depth = match color {
                    0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
                    2 | 4 | 6 => matches!(depth, 8 | 16),
                    3 => matches!(depth, 1 | 2 | 4 | 8),
                    _ => false,
                };
                if !valid_depth {
                    return Err(format!(
                        "{path} has colour type {color} with bit depth {depth}"
                    ));
                }
                header = Some(PngHeader { width, height, depth, color });
            }
            b"PLTE" => {
                if len == 0 || len % 3 != 0 || len > 768 {
                    return Err(format!("{path} carries an invalid PLTE"));
                }
                palette = chunk.to_vec();
            }
            b"tRNS" => {
                transparency = Some(chunk.to_vec());
            }
            b"acTL" => {
                if len != 8 || has_actl {
                    return Err(format!("{path} carries an invalid acTL"));
                }
                num_frames = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                num_plays = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                has_actl = true;
            }
            b"fcTL" => {
                if len != 26 {
                    return Err(format!("{path} carries an invalid fcTL"));
                }
                frames.push(AssembledFrame {
                    seq: u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                    width: u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                    height: u32::from_be_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                    x: u32::from_be_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
                    y: u32::from_be_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]),
                    delay_num: u16::from_be_bytes([chunk[20], chunk[21]]) as u32,
                    delay_den: u16::from_be_bytes([chunk[22], chunk[23]]) as u32,
                    dispose: chunk[24],
                    blend: chunk[25],
                    data: Vec::new(),
                });
            }
            b"IDAT" => {
                match frames.last_mut() {
                    Some(frame) => frame.data.extend_from_slice(chunk),
                    None => {
                        let header = header.as_ref().ok_or_else(|| {
                            format!("{path} carries image data before its IHDR")
                        })?;
                        frames.push(AssembledFrame {
                            seq: 0,
                            width: header.width,
                            height: header.height,
                            x: 0,
                            y: 0,
                            delay_num: 0,
                            delay_den: 100,
                            dispose: 0,
                            blend: 0,
                            data: chunk.to_vec(),
                        });
                    }
                }
            }
            b"fdAT" => {
                if len < 4 {
                    return Err(format!("{path} carries an invalid fdAT"));
                }
                let seq = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                match frames.last_mut() {
                    Some(frame) if frame.seq == seq => frame.data.extend_from_slice(&chunk[4..]),
                    Some(frame) => {
                        return Err(format!(
                            "The fdAT of {path} carries sequence {seq} rather than the {}",
                            frame.seq
                        ))
                    }
                    None => {
                        return Err(format!("{path} carries an fdAT before any frame control"))
                    }
                }
            }
            b"IEND" => {
                seen_iend = true;
                break;
            }
            _ => {
                if (kind[0] & 0x20) == 0 {
                    return Err(format!(
                        "{path} carries the unsupported critical chunk {}",
                        String::from_utf8_lossy(&kind)
                    ));
                }
            }
        }
        at = crc_end;
    }
    let header = header.ok_or_else(|| format!("{path} carries no IHDR"))?;
    if !seen_iend {
        return Err(format!("{path} carries no IEND"));
    }
    if frames.is_empty() || frames.iter().all(|frame| frame.data.is_empty()) {
        return Err(format!("{path} carries no image data"));
    }
    for (i, frame) in frames.iter().enumerate() {
        if frame.seq != i as u32 {
            return Err(format!(
                "The frame {} of {path} carries sequence {} rather than {}",
                i,
                frame.seq,
                i
            ));
        }
        if frame.data.is_empty() {
            return Err(format!("{path} carries the empty frame {}", i));
        }
        if frame.dispose > 2 || frame.blend > 1 {
            return Err(format!(
                "The frame {} of {path} carries disposal {} and blend {}",
                i, frame.dispose, frame.blend
            ));
        }
        let width = header.width as u64;
        let height = header.height as u64;
        if u64::from(frame.x) + u64::from(frame.width) > width
            || u64::from(frame.y) + u64::from(frame.height) > height
        {
            return Err(format!(
                "The frame {} of {path} reaches past the canvas",
                i
            ));
        }
    }
    if has_actl {
        // The acTL counts every frame the file presents, the default image
        // included. A count that disagrees with the frames present is a
        // damaged file rather than a style choice.
        let presented = u32::try_from(frames.len())
            .map_err(|_| format!("{path} carries more frames than the counter counts"))?;
        if num_frames != presented {
            return Err(format!(
                "The acTL of {path} counts {num_frames} frames while the file carries {presented}"
            ));
        }
    }
    Ok(PngFile {
        header,
        palette,
        transparency,
        num_plays,
        frames,
    })
}

// ---------------------------------------------------------------------------
// Bit writing (DEFLATE streams are packed least-significant bit first)
// ---------------------------------------------------------------------------

/// A bounded least-significant-bit-first writer over a DEFLATE stream.
struct BitWriter {
    out: Vec<u8>,
    buffer: u32,
    count: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter { out: Vec::new(), buffer: 0, count: 0 }
    }

    fn write_bit(&mut self, bit: u32) {
        self.buffer |= (bit & 1) << self.count;
        self.count += 1;
        if self.count == 8 {
            self.out.push(self.buffer as u8);
            self.buffer = 0;
            self.count = 0;
        }
    }

    /// Writes `count` bits of `value`, least-significant bit first, as the
    /// extra bits of a DEFLATE length or distance travel.
    fn write_bits(&mut self, value: u32, count: u32) {
        for i in 0..count {
            self.write_bit((value >> i) & 1);
        }
    }

    /// Writes a canonical Huffman code, most-significant bit first, as the
    /// DEFLATE format carries codes.
    fn write_code(&mut self, code: u32, len: u32) {
        for i in (0..len).rev() {
            self.write_bit((code >> i) & 1);
        }
    }

    /// Closes the current byte with zero bits.
    fn align(&mut self) {
        while self.count != 0 {
            self.write_bit(0);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.out
    }
}

// ---------------------------------------------------------------------------
// DEFLATE encoding
// ---------------------------------------------------------------------------

/// The longest and nearest match a position offers, when one exists.
fn match_at(
    raw: &[u8],
    pos: usize,
    head: &[u32],
    prev: &[u32],
    max_chain: usize,
) -> Option<(usize, usize)> {
    if pos + 2 >= raw.len() {
        return None;
    }
    let h = hash3(raw, pos);
    let mut candidate = head[h];
    let mut steps = 0;
    let max_len = (raw.len() - pos).min(258);
    let mut best: Option<(usize, usize)> = None;
    while candidate != u32::MAX && steps < max_chain {
        let c = candidate as usize;
        if c < pos {
            let distance = pos - c;
            if distance <= 32768 {
                let mut len = 0;
                while len < max_len && raw[c + len] == raw[pos + len] {
                    len += 1;
                }
                if len >= 3 {
                    let better = match best {
                        None => true,
                        Some((best_len, _)) => len > best_len,
                    };
                    if better {
                        best = Some((len, distance));
                        if len == max_len {
                            break;
                        }
                    }
                }
            }
        }
        candidate = prev[c];
        steps += 1;
    }
    best
}

/// The hash of the three bytes at a position.
fn hash3(raw: &[u8], pos: usize) -> usize {
    let v = ((raw[pos] as u32) << 16) | ((raw[pos + 1] as u32) << 8) | raw[pos + 2] as u32;
    (v.wrapping_mul(2654435761) >> (32 - HASH_BITS)) as usize
}

/// Walks the matches of a stream and hands every token to `emit`, in the
/// order the encoder writes them. The walk is deterministic, so a counting
/// pass and a writing pass agree.
fn scan_matches(
    raw: &[u8],
    max_chain: usize,
    emit: &mut dyn FnMut(MatchToken),
) {
    let mut head = vec![u32::MAX; HASH_SIZE];
    let mut prev = vec![u32::MAX; raw.len().max(1)];
    let n = raw.len();
    let mut pos = 0;
    while pos + 2 < n {
        if let Some((len, distance)) = match_at(raw, pos, &head, &prev, max_chain) {
            emit(MatchToken::Match { len, distance });
            pos += len;
        } else {
            emit(MatchToken::Literal(raw[pos]));
            pos += 1;
        }
        let h = hash3(raw, pos.min(n - 3));
        prev[pos.min(n - 3)] = head[h];
        head[h] = pos.min(n - 3) as u32;
    }
    // The last one or two bytes sit too close to the end to hash, so they
    // can only travel as literals.
    while pos < n {
        emit(MatchToken::Literal(raw[pos]));
        pos += 1;
    }
}

/// One token of a DEFLATE stream: a literal byte or a length/distance match.
enum MatchToken {
    Literal(u8),
    Match { len: usize, distance: usize },
}

/// The length symbol, extra value and extra bit count of a match length.
fn len_code(len: usize) -> (usize, u32, u32) {
    for i in 0..LENGTH_BASE.len() {
        let base = LENGTH_BASE[i] as usize;
        let next = LENGTH_BASE.get(i + 1).map(|&b| b as usize).unwrap_or(usize::MAX);
        if len >= base && len < next {
            let extra = (len - base) as u32;
            return (257 + i, extra, LENGTH_BITS[i] as u32);
        }
    }
    (285, 0, 0)
}

/// The distance symbol, extra value and extra bit count of a match distance.
fn dist_code(distance: usize) -> (usize, u32, u32) {
    for i in 0..DIST_BASE.len() {
        let base = DIST_BASE[i] as usize;
        let span = 1usize << DIST_BITS[i];
        if distance >= base && distance < base + span {
            return (i, (distance - base) as u32, DIST_BITS[i] as u32);
        }
    }
    (0, 0, 0)
}

/// Builds the code lengths of a Huffman tree over the given frequencies,
/// bounded to `limit` bits. Heaviest frequencies are scaled down until the
/// tree fits; a flat tree at the limit is the last resort, which always fits
/// for the alphabets of the DEFLATE format.
fn huffman_lengths(freqs: &[u64], limit: u8) -> Vec<u8> {
    let n = freqs.len();
    let mut lengths = vec![0u8; n];
    let used: Vec<usize> = (0..n).filter(|&i| freqs[i] > 0).collect();
    if used.is_empty() {
        return lengths;
    }
    if used.len() == 1 {
        lengths[used[0]] = 1;
        return lengths;
    }
    let mut scaled = freqs.to_vec();
    for _ in 0..64 {
        lengths = build_huffman_lengths(&scaled);
        if lengths.iter().all(|&l| l == 0 || l <= limit) {
            return lengths;
        }
        let max_f = scaled.iter().copied().max().unwrap_or(1);
        let min_f = scaled.iter().copied().filter(|&f| f > 0).min().unwrap_or(1);
        if max_f == min_f {
            break;
        }
        let target = (max_f - max_f / 8).max(min_f);
        for f in scaled.iter_mut() {
            if *f == max_f {
                *f = target;
            }
        }
    }
    for &i in &used {
        lengths[i] = limit;
    }
    lengths
}

/// Builds an unconstrained Huffman tree over the given frequencies and
/// reports the code length of every symbol.
fn build_huffman_lengths(freqs: &[u64]) -> Vec<u8> {
    let n = freqs.len();
    let mut lengths = vec![0u8; n];
    let mut leaves: Vec<(u64, usize)> = freqs
        .iter()
        .enumerate()
        .filter(|(_, &f)| f > 0)
        .map(|(i, &f)| (f, i))
        .collect();
    if leaves.is_empty() {
        return lengths;
    }
    if leaves.len() == 1 {
        lengths[leaves[0].1] = 1;
        return lengths;
    }
    leaves.sort_unstable();
    let mut left: Vec<u32> = Vec::new();
    let mut right: Vec<u32> = Vec::new();
    let mut q1: VecDeque<(u64, u32)> = leaves.into_iter().map(|(w, i)| (w, i as u32)).collect();
    let mut q2: VecDeque<(u64, u32)> = VecDeque::new();
    let mut root: u32 = 0;
    let mut total = q1.len() + q2.len();
    while total > 1 {
        let (w1, i1) = if !q2.is_empty() && (q1.is_empty() || q2[0].0 <= q1[0].0) {
            q2.pop_front().expect("the queue holds a node")
        } else {
            q1.pop_front().expect("the queue holds a node")
        };
        let (w2, i2) = if !q2.is_empty() && (q1.is_empty() || q2[0].0 <= q1[0].0) {
            q2.pop_front().expect("the queue holds a node")
        } else {
            q1.pop_front().expect("the queue holds a node")
        };
        let idx = (n + left.len()) as u32;
        left.push(i1);
        right.push(i2);
        q2.push_back((w1 + w2, idx));
        root = idx;
        total -= 1;
    }
    let mut stack: Vec<(u32, u8)> = vec![(root, 0)];
    while let Some((node, depth)) = stack.pop() {
        if (node as usize) < n {
            lengths[node as usize] = depth;
        } else {
            let k = (node - n as u32) as usize;
            stack.push((left[k], depth + 1));
            stack.push((right[k], depth + 1));
        }
    }
    lengths
}

/// Assigns canonical Huffman codes to the given code lengths.
fn assign_codes(lengths: &[u8]) -> Vec<u32> {
    let mut codes = vec![0u32; lengths.len()];
    let max_len = lengths.iter().map(|&l| l as u32).max().unwrap_or(0);
    let mut bl_count = vec![0u32; (max_len + 1) as usize];
    for &l in lengths {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next_code = vec![0u32; (max_len + 2) as usize];
    let mut code = 0u32;
    for b in 1..=max_len as usize {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    for (i, &l) in lengths.iter().enumerate() {
        if l > 0 {
            codes[i] = next_code[l as usize];
            next_code[l as usize] += 1;
        }
    }
    codes
}

/// Writes stored DEFLATE blocks: the uncompressed kind of the format.
fn stored_blocks(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if raw.is_empty() {
        out.extend([1, 0, 0, 0xff, 0xff]);
        return out;
    }
    let chunks: Vec<&[u8]> = raw.chunks(STORED_BLOCK_BYTES).collect();
    for (i, chunk) in chunks.iter().enumerate() {
        let last = i + 1 == chunks.len();
        out.push(if last { 1 } else { 0 });
        out.extend((chunk.len() as u16).to_le_bytes());
        out.extend((!(chunk.len() as u16)).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

/// Deflates one raw stream with the fixed Huffman tree. The fixed tree is
/// known ahead of time, so the stream is written in a single pass.
fn deflate_fixed(raw: &[u8]) -> R<Vec<u8>> {
    let litlen_lengths = fixed_litlen_lengths();
    let dist_lengths = fixed_dist_lengths();
    let litlen_codes = assign_codes(&litlen_lengths);
    let dist_codes = assign_codes(&dist_lengths);
    let mut bw = BitWriter::new();
    bw.write_bit(1);
    bw.write_bits(1, 2);
    scan_matches(raw, FIXED_CHAIN, &mut |token| {
        match token {
            MatchToken::Literal(b) => {
                bw.write_code(litlen_codes[b as usize], litlen_lengths[b as usize] as u32);
            }
            MatchToken::Match { len, distance } => {
                let (ls, le, lb) = len_code(len);
                bw.write_code(litlen_codes[ls], litlen_lengths[ls] as u32);
                bw.write_bits(le, lb);
                let (ds, de, db) = dist_code(distance);
                bw.write_code(dist_codes[ds], dist_lengths[ds] as u32);
                bw.write_bits(de, db);
            }
        }
    });
    bw.write_code(litlen_codes[256], litlen_lengths[256] as u32);
    Ok(bw.finish())
}

/// Deflates one raw stream with a dynamic Huffman tree. The match walk runs
/// twice — once to count the symbols, once to write them — so the encoder
/// holds the match tables and nothing else beyond the stream itself.
fn deflate_dynamic(raw: &[u8]) -> R<Vec<u8>> {
    let mut lit_freq = vec![0u64; 288];
    let mut dist_freq = vec![0u64; 30];
    scan_matches(raw, DYNAMIC_CHAIN, &mut |token| {
        match token {
            MatchToken::Literal(b) => lit_freq[b as usize] += 1,
            MatchToken::Match { len, distance } => {
                let (ls, _, _) = len_code(len);
                let (ds, _, _) = dist_code(distance);
                lit_freq[ls] += 1;
                dist_freq[ds] += 1;
            }
        }
    });
    // The end-of-block code closes every block, so it counts once in the
    // frequencies the literal tree is built over.
    lit_freq[256] += 1;
    let mut litlen_lengths = huffman_lengths(&lit_freq, 15);
    let mut dist_lengths = huffman_lengths(&dist_freq, 15);
    // A stream with no match still carries a distance tree.
    if dist_freq.iter().all(|&f| f == 0) {
        dist_lengths[0] = 1;
    }
    let litlen_codes = assign_codes(&litlen_lengths);
    let dist_codes = assign_codes(&dist_lengths);

    // Trim the trailing empty code-length slots the header does not count.
    let mut hlit = litlen_lengths.len();
    while hlit > 257 && litlen_lengths[hlit - 1] == 0 {
        hlit -= 1;
    }
    let mut hdist = dist_lengths.len();
    while hdist > 1 && dist_lengths[hdist - 1] == 0 {
        hdist -= 1;
    }

    // Run-length encode the code lengths with the 16, 17 and 18 repeats.
    let mut cl_stream: Vec<(u8, u32, u32)> = Vec::new();
    run_length_encode(&litlen_lengths[..hlit], &mut cl_stream);
    run_length_encode(&dist_lengths[..hdist], &mut cl_stream);

    let mut cl_freq = [0u64; 19];
    for &(symbol, _, _) in &cl_stream {
        cl_freq[symbol as usize] += 1;
    }
    let cl_lengths = huffman_lengths(&cl_freq, 7);
    let mut hclen = cl_lengths.len();
    while hclen > 4 && cl_lengths[CLCLEN[hclen - 1]] == 0 {
        hclen -= 1;
    }
    hclen = hclen.max(4);
    let cl_codes = assign_codes(&cl_lengths);

    let mut bw = BitWriter::new();
    bw.write_bit(1);
    bw.write_bits(2, 2);
    bw.write_bits((hlit - 257) as u32, 5);
    bw.write_bits((hdist - 1) as u32, 5);
    bw.write_bits((hclen - 4) as u32, 4);
    for i in 0..hclen {
        bw.write_bits(cl_lengths[CLCLEN[i]] as u32, 3);
    }
    for &(symbol, extra, extra_bits) in &cl_stream {
        bw.write_code(cl_codes[symbol as usize], cl_lengths[symbol as usize] as u32);
        bw.write_bits(extra, extra_bits);
    }
    scan_matches(raw, DYNAMIC_CHAIN, &mut |token| {
        match token {
            MatchToken::Literal(b) => {
                bw.write_code(litlen_codes[b as usize], litlen_lengths[b as usize] as u32);
            }
            MatchToken::Match { len, distance } => {
                let (ls, le, lb) = len_code(len);
                bw.write_code(litlen_codes[ls], litlen_lengths[ls] as u32);
                bw.write_bits(le, lb);
                let (ds, de, db) = dist_code(distance);
                bw.write_code(dist_codes[ds], dist_lengths[ds] as u32);
                bw.write_bits(de, db);
            }
        }
    });
    bw.write_code(litlen_codes[256], litlen_lengths[256] as u32);
    Ok(bw.finish())
}

/// Run-length encodes code lengths into 16, 17 and 18 repeats.
fn run_length_encode(lengths: &[u8], out: &mut Vec<(u8, u32, u32)>) {
    let n = lengths.len();
    let mut i = 0;
    while i < n {
        let value = lengths[i];
        let mut run = 1;
        while i + run < n && lengths[i + run] == value {
            run += 1;
        }
        let total = run;
        if value == 0 {
            let mut zeros = run;
            while zeros >= 11 {
                let count = zeros.min(138);
                out.push((18, (count - 11) as u32, 7));
                zeros -= count;
            }
            while zeros >= 3 {
                let count = zeros.min(10);
                out.push((17, (count - 3) as u32, 3));
                zeros -= count;
            }
            for _ in 0..zeros {
                out.push((0, 0, 0));
            }
        } else {
            out.push((value, 0, 0));
            let mut rest = run - 1;
            while rest >= 3 {
                let count = rest.min(6);
                out.push((16, (count - 3) as u32, 2));
                rest -= count;
            }
            for _ in 0..rest {
                out.push((value, 0, 0));
            }
        }
        i += total;
    }
}

/// Wraps a DEFLATE stream in the zlib container of the PNG format.
fn zlib_encode(raw: &[u8], compression: &str) -> R<Vec<u8>> {
    let mut out = match compression {
        "stored" => vec![0x78, 0x01],
        "fixed" => vec![0x78, 0x9c],
        _ => vec![0x78, 0x9c],
    };
    let body = match compression {
        "stored" => stored_blocks(raw),
        "fixed" => deflate_fixed(raw)?,
        _ => deflate_dynamic(raw)?,
    };
    out.extend_from_slice(&body);
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    Ok(out)
}

// ---------------------------------------------------------------------------
// Pixel expansion
// ---------------------------------------------------------------------------

/// The number of samples and the bit depth of one PNG colour type.
fn samples_per_pixel(color: u8) -> R<usize> {
    match color {
        0 | 3 => Ok(1),
        4 => Ok(2),
        2 => Ok(3),
        6 => Ok(4),
        other => Err(format!("The PNG colour type {other} is not supported")),
    }
}

/// Reverses the per-line filters of a PNG image into plain rows.
fn unfilter_rows(src: &[u8], height: usize, bpp: usize, out: &mut [u8]) -> R<()> {
    let row_bytes = out.len() / height.max(1);
    for y in 0..height {
        let line = y * (row_bytes + 1);
        if line + 1 + row_bytes > src.len() {
            return Err("The PNG image data ends in the middle of a line".to_owned());
        }
        let filter = src[line];
        let line_src = &src[line + 1..line + 1 + row_bytes];
        let base = y * row_bytes;
        match filter {
            0 => out[base..base + row_bytes].copy_from_slice(line_src),
            1 => {
                for i in 0..row_bytes {
                    let left = if i >= bpp { out[base + i - bpp] as i32 } else { 0 };
                    out[base + i] = (line_src[i] as i32 + left) as u8;
                }
            }
            2 => {
                for i in 0..row_bytes {
                    let up = if y > 0 { out[base - row_bytes + i] as i32 } else { 0 };
                    out[base + i] = (line_src[i] as i32 + up) as u8;
                }
            }
            3 => {
                for i in 0..row_bytes {
                    let left = if i >= bpp { out[base + i - bpp] as i32 } else { 0 };
                    let up = if y > 0 { out[base - row_bytes + i] as i32 } else { 0 };
                    out[base + i] = (line_src[i] as i32 + (left + up) / 2) as u8;
                }
            }
            4 => {
                for i in 0..row_bytes {
                    let a = if i >= bpp { out[base + i - bpp] as i32 } else { 0 };
                    let b = if y > 0 { out[base - row_bytes + i] as i32 } else { 0 };
                    let c = if i >= bpp && y > 0 {
                        out[base - row_bytes + i - bpp] as i32
                    } else {
                        0
                    };
                    out[base + i] = (line_src[i] as i32 + paeth(a, b, c)) as u8;
                }
            }
            other => {
                return Err(format!(
                    "The PNG line {y} carries the reserved filter {other}"
                ))
            }
        }
    }
    Ok(())
}

/// The Paeth predictor of the PNG format.
fn paeth(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Reads one sample of a row at its native depth, most-significant bit first.
fn sample_at(row: &[u8], col: usize, depth: u8) -> u16 {
    match depth {
        16 => {
            let at = col * 2;
            u16::from_be_bytes([row[at], row[at + 1]])
        }
        8 => {
            let at = col;
            row[at] as u16
        }
        sub => {
            let bit = col * sub as usize;
            let byte = row[bit / 8];
            let shift = 8 - sub as usize - (bit % 8);
            ((byte >> shift) & ((1 << sub) - 1)) as u16
        }
    }
}

/// Scales one native sample to the eight bits of the output.
fn normalize8(value: u16, depth: u8) -> u8 {
    match depth {
        16 => (value >> 8) as u8,
        8 => value as u8,
        sub => {
            let max = (1u32 << sub) - 1;
            ((u32::from(value) * 255 + max / 2) / max) as u8
        }
    }
}

/// Expands one frame of filtered PNG samples into eight-bit RGBA.
fn expand_to_rgba(
    header: &PngHeader,
    palette: &[u8],
    transparency: Option<&[u8]>,
    filtered: &[u8],
    fw: usize,
    fh: usize,
) -> R<Vec<u8>> {
    let spp = samples_per_pixel(header.color)?;
    let bits = spp * header.depth as usize;
    let bpp = (bits + 7) / 8;
    let row_bytes = (fw * bits + 7) / 8;
    let mut rows = vec![0u8; row_bytes * fh];
    unfilter_rows(filtered, fh, bpp, &mut rows)?;
    let mut out = vec![0u8; fw * fh * 4];
    // The transparent value of a grey or truecolour image, at native scale.
    let trns_samples: Option<Vec<u16>> = match (header.color, transparency) {
        (0, Some(t)) if t.len() >= 2 => Some(vec![u16::from_be_bytes([t[0], t[1]])]),
        (2, Some(t)) if t.len() >= 6 => Some(vec![
            u16::from_be_bytes([t[0], t[1]]),
            u16::from_be_bytes([t[2], t[3]]),
            u16::from_be_bytes([t[4], t[5]]),
        ]),
        _ => None,
    };
    for y in 0..fh {
        let row = &rows[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..fw {
            let dst = &mut out[(y * fw + x) * 4..(y * fw + x) * 4 + 4];
            match header.color {
                0 => {
                    let v = sample_at(row, x, header.depth);
                    let g = normalize8(v, header.depth);
                    let transparent = trns_samples
                        .as_ref()
                        .map(|t| v == t[0])
                        .unwrap_or(false);
                    dst[0] = g;
                    dst[1] = g;
                    dst[2] = g;
                    dst[3] = if transparent { 0 } else { 255 };
                }
                2 => {
                    let r = sample_at(row, x * 3, header.depth);
                    let g = sample_at(row, x * 3 + 1, header.depth);
                    let b = sample_at(row, x * 3 + 2, header.depth);
                    let transparent = trns_samples
                        .as_ref()
                        .map(|t| r == t[0] && g == t[1] && b == t[2])
                        .unwrap_or(false);
                    dst[0] = normalize8(r, header.depth);
                    dst[1] = normalize8(g, header.depth);
                    dst[2] = normalize8(b, header.depth);
                    dst[3] = if transparent { 0 } else { 255 };
                }
                3 => {
                    let index = sample_at(row, x, header.depth) as usize;
                    let at = index * 3;
                    if at + 2 >= palette.len() {
                        return Err(format!(
                            "The PNG palette holds {} entries while line {y} indexes {}",
                            palette.len() / 3,
                            index
                        ));
                    }
                    dst[0] = palette[at];
                    dst[1] = palette[at + 1];
                    dst[2] = palette[at + 2];
                    dst[3] = transparency
                        .map(|t| *t.get(index).unwrap_or(&255))
                        .unwrap_or(255);
                }
                4 => {
                    let g = sample_at(row, x * 2, header.depth);
                    let a = sample_at(row, x * 2 + 1, header.depth);
                    dst[0] = normalize8(g, header.depth);
                    dst[1] = normalize8(g, header.depth);
                    dst[2] = normalize8(g, header.depth);
                    dst[3] = normalize8(a, header.depth);
                }
                _ => {
                    for c in 0..4 {
                        let v = sample_at(row, x * 4 + c, header.depth);
                        dst[c] = normalize8(v, header.depth);
                    }
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// APNG decoding and composition
// ---------------------------------------------------------------------------

/// One composed frame of an APNG, as the decoder reports it.
#[derive(Clone, Debug)]
pub struct DecodedFrame {
    /// The numerator of the frame delay, in seconds.
    pub delay_num: u32,
    /// The denominator of the frame delay, in seconds.
    pub delay_den: u32,
}

/// What one decoding of an APNG reports.
#[derive(Clone, Debug, Default)]
pub struct DecodeSummary {
    /// The number of frames the file presents.
    pub frames: usize,
    /// The delay of every frame, as the file declares it.
    pub delays: Vec<(u32, u32)>,
    /// The loop count of the animation control chunk.
    pub num_plays: u32,
    /// How many frames carry each disposal operator.
    pub dispose_counts: [usize; 3],
    /// How many frames carry each blend operator.
    pub blend_counts: [usize; 2],
}

/// Decodes an APNG and hands every composed frame, one full canvas of
/// eight-bit RGBA at a time, to `on_frame` together with the width and the
/// height of the canvas. The canvas, the snapshot of the frame before it and
/// the expanded frame of the moment are the only pixel buffers the decoder
/// holds.
fn decode_apng(
    data: &[u8],
    path: &str,
    mut on_frame: impl FnMut(usize, &DecodedFrame, usize, usize, &[u8]) -> R<()>,
) -> R<DecodeSummary> {
    let file = parse_png(data, path)?;
    let header = &file.header;
    let cw = header.width as usize;
    let ch = header.height as usize;
    let spp = samples_per_pixel(header.color)?;
    let bits = spp * header.depth as usize;
    let mut canvas = vec![0u8; cw * ch * 4];
    let mut summary = DecodeSummary {
        frames: file.frames.len(),
        num_plays: file.num_plays,
        ..Default::default()
    };
    let mut previous: Option<(usize, usize, usize, usize, u8)> = None;
    let mut snapshot: Option<(usize, usize, usize, usize, Vec<u8>)> = None;
    for (index, frame) in file.frames.iter().enumerate() {
        let fx = frame.x as usize;
        let fy = frame.y as usize;
        let fw = frame.width as usize;
        let fh = frame.height as usize;
        // Dispose the frame that was drawn before this one, as its control
        // chunk asks.
        if let Some((px, py, pw, ph, dispose)) = previous.take() {
            match dispose {
                1 => {
                    for y in py..py + ph {
                        let start = (y * cw + px) * 4;
                        canvas[start..start + pw * 4].fill(0);
                    }
                }
                2 => {
                    if let Some((sx, sy, sw, sh, pixels)) = snapshot.take() {
                        if (sx, sy, sw, sh) == (px, py, pw, ph) {
                            for y in 0..ph {
                                let start = ((py + y) * cw + px) * 4;
                                canvas[start..start + sw * 4]
                                    .copy_from_slice(&pixels[y * sw * 4..(y + 1) * sw * 4]);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        // Snapshot the region this frame covers when its disposal operator
        // asks for the previous picture to be restored later.
        if frame.dispose == 2 {
            let mut pixels = vec![0u8; fw * fh * 4];
            for y in 0..fh {
                let start = ((fy + y) * cw + fx) * 4;
                pixels[y * fw * 4..(y + 1) * fw * 4]
                    .copy_from_slice(&canvas[start..start + fw * 4]);
            }
            snapshot = Some((fx, fy, fw, fh, pixels));
        } else {
            snapshot = None;
        }
        // Inflate, unfilter and expand the frame.
        let row_bytes = (fw * bits + 7) / 8;
        let cap = fh * (row_bytes + 1) + 64;
        let filtered = inflate_zlib(&frame.data, cap)?;
        let rgba = expand_to_rgba(header, &file.palette, file.transparency.as_deref(), &filtered, fw, fh)?;
        // Draw the frame onto the canvas.
        match frame.blend {
            0 => {
                for y in 0..fh {
                    let start = ((fy + y) * cw + fx) * 4;
                    canvas[start..start + fw * 4].copy_from_slice(&rgba[y * fw * 4..(y + 1) * fw * 4]);
                }
            }
            _ => {
                for y in 0..fh {
                    for x in 0..fw {
                        let src = &rgba[(y * fw + x) * 4..(y * fw + x) * 4 + 4];
                        let start = ((fy + y) * cw + fx + x) * 4;
                        blend_pixel(&mut canvas[start..start + 4], src);
                    }
                }
            }
        }
        summary.dispose_counts[frame.dispose as usize] += 1;
        summary.blend_counts[frame.blend as usize] += 1;
        summary.delays.push((frame.delay_num, frame.delay_den));
        previous = Some((fx, fy, fw, fh, frame.dispose));
        let reported = DecodedFrame {
            delay_num: frame.delay_num,
            delay_den: frame.delay_den,
        };
        on_frame(index, &reported, cw, ch, &canvas)?;
    }
    Ok(summary)
}

/// Composites one source-over pixel of the APNG format.
fn blend_pixel(dst: &mut [u8], src: &[u8]) {
    let sa = src[3] as u32;
    if sa == 0 {
        return;
    }
    if sa == 255 {
        dst.copy_from_slice(src);
        return;
    }
    let da = dst[3] as u32;
    let inv = 255 - sa;
    let ws = sa * 255;
    let wd = da * inv;
    let total = ws + wd;
    for c in 0..3 {
        dst[c] = ((u32::from(src[c]) * ws + u32::from(dst[c]) * wd + total / 2) / total) as u8;
    }
    dst[3] = ((total + 127) / 255) as u8;
}

// ---------------------------------------------------------------------------
// PNG and APNG writing
// ---------------------------------------------------------------------------

/// Writes one PNG chunk: its length, its type and payload, and its CRC-32.
fn write_chunk<W: Write>(out: &mut W, kind: &[u8; 4], data: &[u8]) -> std::io::Result<()> {
    out.write_all(&(data.len() as u32).to_be_bytes())?;
    out.write_all(kind)?;
    out.write_all(data)?;
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.write_all(&crc32(&crc_input).to_be_bytes())
}

/// The IHDR payload of an eight-bit RGBA image.
fn ihdr_rgba(width: u32, height: u32) -> [u8; 13] {
    let mut ihdr = [0u8; 13];
    ihdr[..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;
    ihdr
}

/// The raw scanlines of an RGBA image, one filter byte of zero per line.
fn raw_rgba(rgba: &[u8], width: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(rgba.len() / 4 * (1 + width * 4));
    for line in rgba.chunks_exact(width * 4) {
        raw.push(0);
        raw.extend_from_slice(line);
    }
    raw
}

/// Writes one still PNG of an RGBA image, for the frame folder of an import.
fn png_single_image(width: usize, height: usize, rgba: &[u8], compression: &str) -> R<Vec<u8>> {
    let mut out = PNG_SIGNATURE.to_vec();
    let mut chunk = Vec::new();
    write_chunk(&mut chunk, b"IHDR", &ihdr_rgba(width as u32, height as u32))
        .map_err(|e| e.to_string())?;
    out.extend_from_slice(&chunk);
    let zled = zlib_encode(&raw_rgba(rgba, width), compression)?;
    let mut chunk = Vec::new();
    write_chunk(&mut chunk, b"IDAT", &zled).map_err(|e| e.to_string())?;
    out.extend_from_slice(&chunk);
    let mut chunk = Vec::new();
    write_chunk(&mut chunk, b"IEND", &[]).map_err(|e| e.to_string())?;
    out.extend_from_slice(&chunk);
    Ok(out)
}

/// The staged writer of an APNG file: the header goes down first, every frame
/// follows, and the file is published by a rename once IEND is written.
struct StagedApng {
    writer: BufWriter<fs::File>,
    staging: PathBuf,
    output: PathBuf,
    seq: u32,
    bytes: u64,
}

impl StagedApng {
    /// Creates the staged file beside the output and writes the signature,
    /// the image header and the animation control chunk.
    fn create(output: &Path, width: usize, height: usize, num_frames: u32, num_plays: u32) -> R<Self> {
        let staging = staging_path(output);
        let file = fs::File::create(&staging)
            .map_err(|e| format!("Creating {}: {e}", staging.display()))?;
        let writer = BufWriter::with_capacity(STAGING_BUF_BYTES, file);
        let mut staged = Self { writer, staging, output: output.to_path_buf(), seq: 0, bytes: 0 };
        staged.bytes += write_sig(&mut staged.writer).map_err(|e| e.to_string())?;
        staged.bytes +=
            write_chunk_data(&mut staged.writer, b"IHDR", &ihdr_rgba(width as u32, height as u32))?;
        let mut actl = Vec::new();
        actl.extend_from_slice(&num_frames.to_be_bytes());
        actl.extend_from_slice(&num_plays.to_be_bytes());
        staged.bytes += write_chunk_data(&mut staged.writer, b"acTL", &actl)?;
        Ok(staged)
    }

    /// Writes one frame: its control chunk and its already compressed image
    /// chunk.
    fn write_frame_bytes(
        &mut self,
        width: usize,
        height: usize,
        delay_num: u16,
        delay_den: u16,
        dispose: u8,
        blend: u8,
        zled: &[u8],
    ) -> R<()> {
        let seq = self.seq;
        let mut fctl = Vec::new();
        fctl.extend_from_slice(&seq.to_be_bytes());
        fctl.extend_from_slice(&(width as u32).to_be_bytes());
        fctl.extend_from_slice(&(height as u32).to_be_bytes());
        fctl.extend_from_slice(&0u32.to_be_bytes());
        fctl.extend_from_slice(&0u32.to_be_bytes());
        fctl.extend_from_slice(&delay_num.to_be_bytes());
        fctl.extend_from_slice(&delay_den.to_be_bytes());
        fctl.push(dispose);
        fctl.push(blend);
        self.bytes += write_chunk_data(&mut self.writer, b"fcTL", &fctl)?;
        if seq == 0 {
            self.bytes += write_chunk_data(&mut self.writer, b"IDAT", zled)?;
        } else {
            let mut fdat = Vec::with_capacity(4 + zled.len());
            fdat.extend_from_slice(&seq.to_be_bytes());
            fdat.extend_from_slice(zled);
            self.bytes += write_chunk_data(&mut self.writer, b"fdAT", &fdat)?;
        }
        self.seq += 1;
        Ok(())
    }

    /// Writes IEND, flushes, and publishes the staged file at the output.
    fn finish(mut self) -> R<u64> {
        self.bytes += write_chunk_data(&mut self.writer, b"IEND", &[])?;
        self.writer
            .flush()
            .map_err(|e| format!("Flushing {}: {e}", self.staging.display()))?;
        drop(self.writer);
        fs::rename(&self.staging, &self.output)
            .map_err(|e| format!("Publishing {}: {e}", self.output.display()))?;
        Ok(self.bytes)
    }
}

/// Writes the PNG signature to a staged file.
fn write_sig<W: Write>(out: &mut W) -> std::io::Result<u64> {
    out.write_all(&PNG_SIGNATURE)?;
    Ok(PNG_SIGNATURE.len() as u64)
}

/// Writes one chunk to a staged file and reports the bytes it took.
fn write_chunk_data<W: Write>(out: &mut W, kind: &[u8; 4], data: &[u8]) -> R<u64> {
    let len = 12 + data.len();
    write_chunk(out, kind, data).map_err(|e| e.to_string())?;
    Ok(len as u64)
}

/// The path of the staged file beside an output: the output with a staging
/// suffix, so a failed write never leaves a half file at the output.
fn staging_path(output: &Path) -> PathBuf {
    let mut staging = output.as_os_str().to_os_string();
    staging.push(".apng-tmp");
    PathBuf::from(staging)
}

// ---------------------------------------------------------------------------
// R16 resource policy
// ---------------------------------------------------------------------------

/// Resolves the compute topology and effective YOLO state for this operation.
/// Per-operation `settings.yolo` elevates both worker scheduling and memory
/// policy to YOLO for this call without mutating process-wide settings.
fn build_topology(settings: &Settings, work_items: usize) -> (ComputeTopology, bool) {
    let mut topology =
        crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let effective_yolo = settings.yolo
        || topology.memory.policy == MemoryPolicy::Yolo
        || shared_mode().is_yolo();
    if effective_yolo {
        topology.memory.policy = MemoryPolicy::Yolo;
        topology.memory.resident_ceiling_bytes = u64::MAX;
    }
    topology.default_workers =
        topology.resolve_workers(settings.workers as usize, work_items);
    (topology, effective_yolo)
}

/// Remaining system memory bytes available for a new pinned lease under the
/// active R16 residency ledger (`UNBOUNDED_CEILING` in YOLO mode).
fn available_budget_bytes(effective_yolo: bool) -> u64 {
    if effective_yolo || shared_mode().is_yolo() {
        return UNBOUNDED_CEILING;
    }
    let fresh = measure_system();
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    ledger.refresh_host_capacity(fresh);
    ledger.available_system_for_pinned(0)
}

/// Reserves memory for a streaming batch of up to `desired_workers` frames.
/// In Standard/Performance modes, scales the batch down to fit live headroom
/// and refuses truthfully if even one frame cannot fit; in YOLO mode, software
/// memory caps are lifted.
fn reserve_streaming_batch(
    desired_workers: usize,
    total_frames: usize,
    slot_bytes: u64,
    effective_yolo: bool,
) -> R<(usize, BudgetLease)> {
    let max_batch = desired_workers.min(total_frames).max(1);
    if effective_yolo {
        return Ok((max_batch, BudgetLease::empty()));
    }
    let avail = available_budget_bytes(false);
    let mut slots = if avail == UNBOUNDED_CEILING {
        max_batch
    } else {
        ((avail / slot_bytes.max(1)) as usize).clamp(1, max_batch)
    };
    loop {
        let needed = slot_bytes
            .checked_mul(slots as u64)
            .ok_or("The streaming batch memory size overflows")?;
        match BudgetLease::reserve("apng_animation:frame_batch", needed, false) {
            Ok(lease) => return Ok((slots, lease)),
            Err(err) if slots > 1 => {
                slots = (slots / 2).max(1);
                let _ = err;
            }
            Err(err) => return Err(err),
        }
    }
}

// ---------------------------------------------------------------------------
// Import: an animated PNG decoded onto a timeline
// ---------------------------------------------------------------------------

/// Imports an animated PNG: every frame becomes one clip of one picture track
/// of a new timeline, written as an edit list, and, when a frame folder is
/// named, every frame is also written as a still PNG.
fn import(settings: &Settings) -> R<Value> {
    let source = settings
        .source
        .as_ref()
        .ok_or_else(|| "The import carries no source file".to_owned())?;
    if !source.is_file() {
        return Err(format!("{} is not a file", source.display()));
    }
    let file_len = fs::metadata(source)
        .map(|m| m.len())
        .map_err(|e| format!("Cannot read {}: {e}", source.display()))?;
    let _lease = BudgetLease::reserve("apng_animation:input", file_len, settings.yolo)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(usize::try_from(file_len).unwrap_or(0))
        .map_err(|e| format!("Cannot allocate a buffer for {}: {e}", source.display()))?;
    fs::File::open(source)
        .map_err(|e| format!("Cannot open {}: {e}", source.display()))?
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Cannot read {}: {e}", source.display()))?;
    let name = source.display().to_string();
    let file = parse_png(&bytes, &name)?;
    let total = file.frames.len() as u64;
    if total == 0 {
        return Err(format!("{} holds no frame", source.display()));
    }
    let first = settings.frame_start;
    if first >= total {
        return Err(format!(
            "The frame range starting at {first} reaches past the {total} frames {} holds",
            source.display()
        ));
    }
    let last = if settings.frame_end == 0 {
        total - 1
    } else {
        settings.frame_end
    };
    if last < first {
        return Err(format!(
            "The frame range {first} to {last} holds no frame"
        ));
    }
    if last >= total {
        return Err(format!(
            "The frame range {first} to {last} reaches past the {total} frames {} holds",
            source.display()
        ));
    }
    let stem = source
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "animation".to_owned());
    let frames_dir = settings.frames_dir.as_ref();
    if let Some(dir) = frames_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("Cannot create {}: {e}", dir.display()))?;
    }
    let mut delays: Vec<(u32, u32)> = Vec::new();
    let mut canvas_width = 0usize;
    let mut canvas_height = 0usize;
    let mut written = 0usize;
    let summary = decode_apng(&bytes, &name, |index, frame, cw, ch, canvas| {
        let in_range = index as u64 >= first && index as u64 <= last;
        if !in_range {
            return Ok(());
        }
        canvas_width = cw;
        canvas_height = ch;
        delays.push((frame.delay_num, frame.delay_den));
        if let Some(dir) = frames_dir {
            let file_name = format!("frame-{:04}.png", written + 1);
            let path = dir.join(&file_name);
            if path.exists() && !settings.overwrite {
                return Err(format!(
                    "{file_name} is already there; the import refuses to write over it"
                ));
            }
            let (tw, th) = output_geometry(cw, ch, settings.width, settings.height)?;
            let resized;
            let pixels = if (tw, th) == (cw, ch) {
                canvas
            } else {
                resized = resize_nearest(canvas, cw, ch, tw, th);
                &resized
            };
            let png = png_single_image(tw, th, pixels, "fixed")?;
            fs::write(&path, &png)
                .map_err(|e| format!("Writing {}: {e}", path.display()))?;
            written += 1;
        }
        Ok(())
    })?;
    drop(_lease);
    let rate = settings
        .frame_rate
        .and_then(rational_from_f64)
        .or_else(|| modal_rate(&delays))
        .unwrap_or_else(default_rate);
    let mut timeline = Timeline::new(&stem, rate);
    let track = timeline.add_track(TrackKind::Video, "V1", Timebase::new(rate));
    for i in 0..delays.len() {
        let start = Rational::new(i as i64 * rate.den(), rate.num());
        let end = Rational::new((i + 1) as i64 * rate.den(), rate.num());
        let clip = Clip::new(&format!("frame-{:04}", i + 1), &stem, start, end, start);
        timeline.tracks[track].clips.push(clip);
    }
    let text = timeline.to_edl_text().map_err(|e| e.to_string())?;
    if settings.output.exists() && !settings.overwrite {
        return Err(format!(
            "{} is already there; the import refuses to write over it",
            settings.output.display()
        ));
    }
    fs::write(&settings.output, text.as_bytes())
        .map_err(|e| format!("Writing {}: {e}", settings.output.display()))?;
    Ok(json!({
        "operation": OPERATION_NAME,
        "action": "import",
        "source": source.display().to_string(),
        "output": settings.output.display().to_string(),
        "timeline": timeline.title,
        "frames": delays.len(),
        "frames_in_source": summary.frames,
        "width": canvas_width,
        "height": canvas_height,
        "frame_rate": format!("{}/{}", rate.num(), rate.den()),
        "delays": delays
            .iter()
            .map(|(num, den)| format!("{num}/{den}"))
            .collect::<Vec<_>>(),
        "num_plays": summary.num_plays,
        "loops": if summary.num_plays == 0 {
            json!("infinite")
        } else {
            json!(summary.num_plays)
        },
        "disposal_counts": {
            "none": summary.dispose_counts[0],
            "background": summary.dispose_counts[1],
            "previous": summary.dispose_counts[2],
        },
        "blend_counts": {
            "source": summary.blend_counts[0],
            "over": summary.blend_counts[1],
        },
        "frames_written": written,
        "frames_dir": frames_dir.map(|d| d.display().to_string()),
        "workers": 1,
        "yolo": settings.yolo,
    }))
}

/// The frame rate the delays of a set of frames agree on, as pictures per
/// second. The delay that occurs most often wins; a tie falls to the smallest
/// delay pair, so the answer is the same on every run.
fn modal_rate(delays: &[(u32, u32)]) -> Option<Rational> {
    let mut counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for &(num, den) in delays {
        if num > 0 && den > 0 {
            *counts.entry((num, den)).or_default() += 1;
        }
    }
    let mut best: Option<((u32, u32), usize)> = None;
    for (pair, count) in &counts {
        let better = match &best {
            None => true,
            Some((_, seen)) => *count > *seen,
        };
        if better {
            best = Some((*pair, *count));
        }
    }
    best.map(|((num, den), _)| Rational::new(den as i64, num as i64))
}

// ---------------------------------------------------------------------------
// Export: a timeline or a source video encoded to APNG
// ---------------------------------------------------------------------------

/// Runs the export action: a timeline when the request carries one, and the
/// source picture when it carries only a source.
fn export(settings: &Settings) -> R<Value> {
    if settings.timeline.is_some() || settings.timeline_text.is_some() || !settings.sources.is_empty()
    {
        return export_timeline(settings);
    }
    if settings.source.is_some() {
        return export_source(settings);
    }
    Err("The export carries neither a source nor a timeline".to_owned())
}

/// Encodes a source picture — a video file, a folder of PNG pictures, or one
/// PNG file — to an APNG.
fn export_source(settings: &Settings) -> R<Value> {
    let path = settings
        .source
        .as_ref()
        .ok_or_else(|| "The export carries no source".to_owned())?;
    if !path.exists() {
        return Err(format!("{} is not there", path.display()));
    }
    let mut source = open_reel_source(path)?;
    let source_rate = source.rate();
    let sequence_rate = settings.rate_or(source_rate);
    let available = match &source {
        ReelSource::Video { frame_count, .. } => {
            frames_in_source(*frame_count as u64, source_rate, sequence_rate)
        }
        ReelSource::Pictures { files, .. } => files.len() as u64,
    };
    let (first, last) = frame_range(settings, available)?;
    let count = (last - first + 1) as usize;
    let (topology, effective_yolo) = build_topology(settings, count);
    let (sw, sh) = source.dimensions();
    let (cw, ch) = output_geometry(sw, sh, settings.width, settings.height)?;
    let num_plays = u32::try_from(settings.num_plays).map_err(|_| {
        format!(
            "The loop count {} overflows the loop count an APNG carries",
            settings.num_plays
        )
    })?;
    let keep_alpha = settings.alpha == "keep";
    let mut produce = |index: usize| -> R<Vec<u8>> {
        let sindex = match &source {
            ReelSource::Video { fps, .. } => {
                source_frame_for(index as u64, sequence_rate, Rational::new(fps.0 as i64, fps.1 as i64)) as usize
            }
            ReelSource::Pictures { .. } => index,
        };
        let rgba = fetch_reel_frame(&mut source, sindex, keep_alpha)?;
        let (sw, sh) = source.dimensions();
        if (sw, sh) == (cw, ch) {
            Ok(rgba)
        } else {
            Ok(resize_nearest(&rgba, sw, sh, cw, ch))
        }
    };
    let written = write_apng(
        settings,
        &topology,
        effective_yolo,
        sequence_rate,
        count,
        cw,
        ch,
        num_plays,
        &mut produce,
    )?;
    Ok(json!({
        "operation": OPERATION_NAME,
        "action": "export",
        "source": path.display().to_string(),
        "output": settings.output.display().to_string(),
        "frames": count,
        "bytes": written.bytes,
        "width": cw,
        "height": ch,
        "fps": format!("{}/{}", sequence_rate.num(), sequence_rate.den()),
        "source_fps": format!("{}/{}", source_rate.num(), source_rate.den()),
        "num_plays": num_plays,
        "compression": settings.compression,
        "alpha": settings.alpha,
        "blend": settings.blend,
        "disposal": settings.disposal,
        "frame_start": first,
        "frame_end": last,
        "workers": topology.default_workers,
        "yolo": settings.yolo,
        "threads": written.threads,
        "engine": written.engine,
    }))
}

/// Encodes a timeline to an APNG: every clip of every picture track is read
/// from its reel, and holes in the timeline are written as transparent or
/// opaque pictures the way the alpha setting asks.
fn export_timeline(settings: &Settings) -> R<Value> {
    let timeline = read_timeline(settings)?
        .ok_or_else(|| "The export carries no timeline".to_owned())?;
    let sources = timeline_sources(settings)?;
    let mut readers: BTreeMap<String, ReelSource> = BTreeMap::new();
    let mut width = 0usize;
    let mut height = 0usize;
    for track in &timeline.tracks {
        if track.kind != TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            if readers.contains_key(&clip.reel) {
                continue;
            }
            let path = sources.get(&clip.reel).ok_or_else(|| {
                format!("The reel {} has no source file", clip.reel)
            })?;
            let source = open_reel_source(path)?;
            let (sw, sh) = source.dimensions();
            width = width.max(sw);
            height = height.max(sh);
            readers.insert(clip.reel.clone(), source);
        }
    }
    if readers.is_empty() {
        return Err("The timeline holds no picture on a picture track".to_owned());
    }
    let sequence_rate = settings
        .frame_rate
        .and_then(rational_from_f64)
        .unwrap_or_else(|| {
            let n = timeline.frame_rate.num();
            let d = timeline.frame_rate.den();
            if n > 0 && d > 0 {
                Rational::new(n, d)
            } else {
                default_rate()
            }
        });
    let duration = timeline_duration(&timeline);
    let available = (duration.to_f64()
        * sequence_rate.num() as f64
        / sequence_rate.den() as f64)
        .floor()
        .max(0.0) as u64;
    let (first, last) = frame_range(settings, available)?;
    let count = (last - first + 1) as usize;
    let (topology, effective_yolo) = build_topology(settings, count);
    let (cw, ch) = output_geometry(width, height, settings.width, settings.height)?;
    let num_plays = u32::try_from(settings.num_plays).map_err(|_| {
        format!(
            "The loop count {} overflows the loop count an APNG carries",
            settings.num_plays
        )
    })?;
    let keep_alpha = settings.alpha == "keep";
    let readers = &mut readers;
    let mut produce = |index: usize| -> R<Vec<u8>> {
        let absolute = first + index as u64;
        let time = Rational::new(
            absolute as i64 * sequence_rate.den(),
            sequence_rate.num(),
        );
        let Some((reel, source_time)) = clip_at(&timeline, time) else {
            // A hole in the timeline is written as a picture with no colour,
            // the way the edit list reads.
            let mut hole = vec![0u8; cw * ch * 4];
            if settings.alpha == "opaque" {
                for pixel in hole.chunks_exact_mut(4) {
                    pixel[3] = 255;
                }
            }
            return Ok(hole);
        };
        let source = readers
            .get_mut(&reel)
            .ok_or_else(|| format!("The reel {reel} has no source"))?;
        let (sw, sh) = source.dimensions();
        let rate = source.reel_rate(sequence_rate);
        let sindex = (source_time.to_f64() * rate.num() as f64 / rate.den() as f64)
            .floor()
            .max(0.0) as usize;
        let rgba = fetch_reel_frame(source, sindex, keep_alpha)?;
        if (sw, sh) == (cw, ch) {
            Ok(rgba)
        } else {
            Ok(resize_nearest(&rgba, sw, sh, cw, ch))
        }
    };
    let written = write_apng(
        settings,
        &topology,
        effective_yolo,
        sequence_rate,
        count,
        cw,
        ch,
        num_plays,
        &mut produce,
    )?;
    Ok(json!({
        "operation": OPERATION_NAME,
        "action": "export",
        "timeline": timeline.title,
        "output": settings.output.display().to_string(),
        "frames": count,
        "bytes": written.bytes,
        "width": cw,
        "height": ch,
        "fps": format!("{}/{}", sequence_rate.num(), sequence_rate.den()),
        "num_plays": num_plays,
        "compression": settings.compression,
        "alpha": settings.alpha,
        "blend": settings.blend,
        "disposal": settings.disposal,
        "frame_start": first,
        "frame_end": last,
        "workers": topology.default_workers,
        "yolo": settings.yolo,
        "threads": written.threads,
        "engine": written.engine,
    }))
}

/// The outcome of writing one APNG export.
struct Written {
    /// The number of bytes of the published file.
    bytes: u64,
    /// The number of distinct threads that compressed frames.
    threads: usize,
    /// The engine that performed the compression.
    engine: String,
}

/// Writes the frames of one export into a staged APNG file: frames are
/// decoded one batch at a time under an R16 lease, compressed in parallel,
/// and published by a rename once the last frame is down.
fn write_apng(
    settings: &Settings,
    topology: &ComputeTopology,
    effective_yolo: bool,
    sequence_rate: Rational,
    count: usize,
    width: usize,
    height: usize,
    num_plays: u32,
    produce: &mut dyn FnMut(usize) -> R<Vec<u8>>,
) -> R<Written> {
    if count == 0 {
        return Err("The export holds no frame".to_owned());
    }
    if settings.output.exists() && !settings.overwrite {
        return Err(format!(
            "{} is already there; the export refuses to write over it",
            settings.output.display()
        ));
    }
    let dispose = dispose_code(&settings.disposal);
    let blend = blend_code(&settings.blend);
    let (delay_num, delay_den) = delay_for_rate(sequence_rate);
    let workers = topology.default_workers.max(1);
    let slot_bytes = (width as u64)
        .checked_mul(height as u64)
        .and_then(|n| n.checked_mul(8))
        .ok_or("The frame working size overflows")?;
    let (batch, _lease) = reserve_streaming_batch(workers, count, slot_bytes, effective_yolo)?;
    let batch = batch.min(MAX_BATCH).max(1);
    let frame_count = u32::try_from(count)
        .map_err(|_| "The export holds more frames than an APNG counts".to_owned())?;
    let mut staged = StagedApng::create(&settings.output, width, height, frame_count, num_plays)?;
    let compression = settings.compression.clone();
    let mut threads = 1usize;
    let mut engine = "cpu-single".to_owned();
    let mut done = 0usize;
    while done < count {
        let end = (done + batch).min(count);
        let mut raw: Vec<Vec<u8>> = Vec::with_capacity(end - done);
        for index in done..end {
            raw.push(produce(index)?);
        }
        let (encoded, receipt) = compute::parallel_map(topology, OPERATION_NAME, &raw, |rgba| {
            zlib_encode(&raw_rgba(rgba, width), &compression)
        });
        threads = threads.max(receipt.threads);
        engine = receipt.engine;
        for item in encoded {
            let zled = item?;
            staged.write_frame_bytes(width, height, delay_num, delay_den, dispose, blend, &zled)?;
        }
        done = end;
    }
    let bytes = staged.finish()?;
    drop(_lease);
    Ok(Written {
        bytes,
        threads,
        engine,
    })
}

/// The frames of the export that are written, from the frame range the
/// request carries. An end of zero means the last frame the source holds.
fn frame_range(settings: &Settings, available: u64) -> R<(u64, u64)> {
    if available == 0 {
        return Err("The source holds no frame at the frame rate of the export".to_owned());
    }
    let last = if settings.frame_end == 0 {
        available - 1
    } else {
        settings.frame_end
    };
    if last < settings.frame_start {
        return Err(format!(
            "The frame range {} to {last} holds no frame",
            settings.frame_start
        ));
    }
    if last >= available {
        return Err(format!(
            "The frame range {} to {last} reaches past the {available} frames the source holds at that rate",
            settings.frame_start
        ));
    }
    Ok((settings.frame_start, last))
}

/// The geometry of the export. Dimensions that are not set keep the size of
/// the source; a dimension that is set scales the other one along, so the
/// pictures of the export keep their shape.
fn output_geometry(sw: usize, sh: usize, width: u64, height: u64) -> R<(usize, usize)> {
    if sw == 0 || sh == 0 {
        return Err("The source holds no pixel".to_owned());
    }
    let (cw, ch) = match (width, height) {
        (0, 0) => (sw as u64, sh as u64),
        (w, 0) => (w, (sh as u64 * w + sw as u64 / 2) / sw as u64),
        (0, h) => ((sw as u64 * h + sh as u64 / 2) / sh as u64, h),
        (w, h) => (w, h),
    };
    if cw == 0 || ch == 0 {
        return Err("The geometry of the export holds no pixel".to_owned());
    }
    if cw > APNG_MAX_DIMENSION || ch > APNG_MAX_DIMENSION {
        return Err(format!(
            "The geometry of the export reaches past the {} pixels an APNG carries",
            APNG_MAX_DIMENSION
        ));
    }
    Ok((cw as usize, ch as usize))
}

/// Resizes a picture to a new geometry by nearest neighbour sampling.
fn resize_nearest(rgba: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 4];
    for y in 0..dh {
        let sy = ((y as u64 * sh as u64) / dh as u64).min(sh as u64 - 1) as usize;
        for x in 0..dw {
            let sx = ((x as u64 * sw as u64) / dw as u64).min(sw as u64 - 1) as usize;
            let from = (sy * sw + sx) * 4;
            let to = (y * dw + x) * 4;
            out[to..to + 4].copy_from_slice(&rgba[from..from + 4]);
        }
    }
    out
}

/// The eight bit sample of a sixteen bit one, the way the BMP sequence reads
/// alpha.
fn alpha_byte(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

/// Turns one decoded source frame into eight-bit RGBA.
fn precision_frame_to_rgba(frame: PrecisionFrame, keep_alpha: bool) -> Vec<u8> {
    let rgb = match &frame {
        PrecisionFrame::Yuv(yuv) => yuv.to_rgb24(),
        PrecisionFrame::Rgb16(picture) => picture.to_rgb24(),
    };
    let alpha: Option<Vec<u8>> = if keep_alpha {
        match &frame {
            PrecisionFrame::Yuv(yuv) => yuv
                .alpha()
                .map(|plane| plane.iter().map(|&s| alpha_byte(s)).collect()),
            PrecisionFrame::Rgb16(picture) => picture
                .alpha()
                .map(|plane| plane.iter().map(|&s| alpha_byte(s)).collect()),
        }
    } else {
        None
    };
    let mut rgba = Vec::with_capacity(rgb.len() / 3 * 4);
    for pixel in rgb.chunks_exact(3) {
        rgba.extend_from_slice(pixel);
        rgba.push(255);
    }
    if let Some(plane) = alpha {
        for (i, sample) in plane.iter().enumerate() {
            if i * 4 + 3 < rgba.len() {
                rgba[i * 4 + 3] = *sample;
            }
        }
    }
    rgba
}

/// A source of pictures that an export draws frames from.
enum ReelSource {
    /// A video file, read frame by frame through the precision reader.
    Video {
        reader: PrecisionVideoReader,
        width: usize,
        height: usize,
        fps: (u32, u32),
        frame_count: usize,
    },
    /// PNG pictures: a folder of stills, or one PNG file whose frames stand
    /// as the pictures of the source.
    Pictures {
        files: Vec<(PathBuf, usize)>,
        width: usize,
        height: usize,
    },
}

impl ReelSource {
    /// The size of the pictures of the source.
    fn dimensions(&self) -> (usize, usize) {
        match self {
            ReelSource::Video { width, height, .. } => (*width, *height),
            ReelSource::Pictures { width, height, .. } => (*width, *height),
        }
    }

    /// The rate the pictures of the source run at.
    fn rate(&self) -> Rational {
        self.reel_rate(default_rate())
    }

    /// The rate at which the frames of this source are indexed by time on a
    /// timeline. Pictures have no timing of their own, so they follow the
    /// rate of the timeline.
    fn reel_rate(&self, sequence_rate: Rational) -> Rational {
        match self {
            ReelSource::Video { fps, .. } => Rational::new(fps.0 as i64, fps.1 as i64),
            ReelSource::Pictures { .. } => sequence_rate,
        }
    }
}

/// Opens a source: a folder of PNG pictures, one PNG file, or a video file.
fn open_reel_source(path: &Path) -> R<ReelSource> {
    let is_png = |path: &Path| {
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("png"))
            .unwrap_or(false)
    };
    if path.is_dir() {
        let mut entries = fs::read_dir(path)
            .map_err(|e| format!("Cannot read the folder {}: {e}", path.display()))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.is_file() && is_png(path))
            .collect::<Vec<_>>();
        entries.sort();
        if entries.is_empty() {
            return Err(format!("The folder {} holds no PNG picture", path.display()));
        }
        let bytes = fs::read(&entries[0])
            .map_err(|e| format!("Cannot read {}: {e}", entries[0].display()))?;
        let file = parse_png(&bytes, &entries[0].display().to_string())?;
        if file.frames.is_empty() {
            return Err(format!("{} holds no frame", entries[0].display()));
        }
        let files = entries
            .iter()
            .map(|path| (path.clone(), 0usize))
            .collect::<Vec<_>>();
        return Ok(ReelSource::Pictures {
            files,
            width: file.header.width as usize,
            height: file.header.height as usize,
        });
    }
    if is_png(path) {
        let bytes =
            fs::read(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        let file = parse_png(&bytes, &path.display().to_string())?;
        if file.frames.is_empty() {
            return Err(format!("{} holds no frame", path.display()));
        }
        let files = (0..file.frames.len())
            .map(|index| (path.to_path_buf(), index))
            .collect::<Vec<_>>();
        return Ok(ReelSource::Pictures {
            files,
            width: file.header.width as usize,
            height: file.header.height as usize,
        });
    }
    let reader =
        PrecisionVideoReader::open(path, 8).map_err(|e| format!("{}: {e}", path.display()))?;
    let header = reader.header().clone();
    if header.frame_count == 0 {
        return Err(format!("{} holds no picture", path.display()));
    }
    if header.fps.0 == 0 || header.fps.1 == 0 {
        return Err(format!("{} carries no picture timing", path.display()));
    }
    Ok(ReelSource::Video {
        reader,
        width: header.width,
        height: header.height,
        fps: header.fps,
        frame_count: header.frame_count,
    })
}

/// Reads one frame of a source at the given index, as eight-bit RGBA.
fn fetch_reel_frame(source: &mut ReelSource, index: usize, keep_alpha: bool) -> R<Vec<u8>> {
    match source {
        ReelSource::Video {
            reader, frame_count, ..
        } => {
            if index >= *frame_count {
                return Err(format!("The source holds no frame {index}"));
            }
            let frame = reader
                .load_frame(index)
                .map_err(|e| format!("Cannot read frame {index}: {e}"))?;
            Ok(precision_frame_to_rgba(frame, keep_alpha))
        }
        ReelSource::Pictures { files, .. } => {
            let (path, file_index) = files
                .get(index)
                .ok_or_else(|| format!("The source holds no frame {index}"))?;
            let (path, file_index) = (path.clone(), *file_index);
            let (rgba, _width, _height) = picture_frame(&path, file_index)?;
            Ok(rgba)
        }
    }
}

/// Reads one frame of a PNG file by its place in the animation.
fn picture_frame(path: &Path, want: usize) -> R<(Vec<u8>, usize, usize)> {
    let bytes =
        fs::read(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let name = path.display().to_string();
    let mut found: Option<(Vec<u8>, usize, usize)> = None;
    decode_apng(&bytes, &name, |index, _frame, cw, ch, canvas| {
        if index == want && found.is_none() {
            found = Some((canvas.to_vec(), cw, ch));
        }
        Ok(())
    })?;
    found.ok_or_else(|| format!("{} holds no frame {want}", path.display()))
}

/// Reads the timeline of an export, from the text of an edit list or an
/// interchange document, or from the file it names.
fn read_timeline(settings: &Settings) -> R<Option<Timeline>> {
    let text = if let Some(text) = &settings.timeline_text {
        if text.len() as u64 > MAX_TIMELINE_TEXT_BYTES {
            return Err(format!(
                "The edit list text reaches past the {} bytes an edit list carries",
                MAX_TIMELINE_TEXT_BYTES
            ));
        }
        text.clone()
    } else if let Some(path) = &settings.timeline {
        let len = fs::metadata(path)
            .map(|m| m.len())
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        if len > MAX_TIMELINE_TEXT_BYTES {
            return Err(format!(
                "The edit list at {} reaches past the {} bytes an edit list carries",
                path.display(),
                MAX_TIMELINE_TEXT_BYTES
            ));
        }
        fs::read_to_string(path)
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?
    } else {
        return Ok(None);
    };
    let rate = settings
        .frame_rate
        .and_then(rational_from_f64)
        .unwrap_or_else(default_rate);
    let timeline = if text.trim_start().starts_with('<') {
        Timeline::from_xml(&text)
    } else {
        Timeline::from_edl_text(&text, rate)
    }
    .map_err(|e| e.to_string())?;
    Ok(Some(timeline))
}

/// The sources of a timeline, named by the reel they stand for. A single
/// source stands for the reel the edit list names AX.
fn timeline_sources(settings: &Settings) -> R<BTreeMap<String, PathBuf>> {
    let mut sources = settings.sources.clone();
    if let Some(path) = &settings.source {
        sources
            .entry("AX".to_owned())
            .or_insert_with(|| path.clone());
    }
    Ok(sources)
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

/// The frame of a source that a frame of the export falls on.
fn source_frame_for(sequence: u64, sequence_rate: Rational, source_rate: Rational) -> u64 {
    let numerator = sequence as u128
        * sequence_rate.den() as u128
        * source_rate.num() as u128;
    let denominator = sequence_rate.num() as u128 * source_rate.den() as u128;
    (numerator / denominator) as u64
}

/// The number of frames of the export that a source of the given length holds
/// at the rate of the export.
fn frames_in_source(
    source_frames: u64,
    source_rate: Rational,
    sequence_rate: Rational,
) -> u64 {
    let numerator = source_frames as u128
        * source_rate.den() as u128
        * sequence_rate.num() as u128;
    let denominator = source_rate.num() as u128 * sequence_rate.den() as u128;
    (numerator / denominator) as u64
}

/// The disposal operator code a frame carries.
fn dispose_code(name: &str) -> u8 {
    match name {
        "none" => 0,
        "background" => 1,
        "previous" => 2,
        _ => 1,
    }
}

/// The blend operator code a frame carries.
fn blend_code(name: &str) -> u8 {
    match name {
        "source" => 0,
        "over" => 1,
        _ => 1,
    }
}

/// The delay one frame of a rate carries, as the numerator and the
/// denominator of a number of seconds. The delay is rounded up to the next
/// millisecond and bounded by the sixteen bit fields of a frame control
/// chunk.
fn delay_for_rate(rate: Rational) -> (u16, u16) {
    let n = rate.num().max(1);
    let ms = ((rate.den() as i64) * 1000 + n - 1) / n;
    (ms.clamp(1, 65535) as u16, 1000)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_DIR: AtomicUsize = AtomicUsize::new(0);

    /// A private scratch folder for one test.
    fn temp_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "disc-library-apng-{}-{}-{}",
            tag,
            std::process::id(),
            TEST_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).expect("the scratch folder is created");
        root
    }

    /// One flat colour of a given size, as eight-bit RGBA.
    fn solid(width: usize, height: usize, rgba: [u8; 4]) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 4);
        for _ in 0..width * height {
            out.extend_from_slice(&rgba);
        }
        out
    }

    /// Assembles a PNG or APNG stream from the given frames. Every frame is
    /// a tuple of its geometry, its place, its delay, its operators and its
    /// eight-bit RGBA pixels.
    fn build_apng(
        width: u32,
        height: u32,
        num_plays: u32,
        frames: &[(u32, u32, u32, u32, u16, u16, u8, u8, Vec<u8>)],
    ) -> Vec<u8> {
        let mut out = PNG_SIGNATURE.to_vec();
        let mut chunk = Vec::new();
        write_chunk(&mut chunk, b"IHDR", &ihdr_rgba(width, height)).unwrap();
        out.extend_from_slice(&chunk);
        let mut actl = Vec::new();
        actl.extend_from_slice(&(frames.len() as u32).to_be_bytes());
        actl.extend_from_slice(&num_plays.to_be_bytes());
        let mut chunk = Vec::new();
        write_chunk(&mut chunk, b"acTL", &actl).unwrap();
        out.extend_from_slice(&chunk);
        for (seq, (fw, fh, fx, fy, dn, dd, dispose, blend, rgba)) in frames.iter().enumerate() {
            let mut fctl = Vec::new();
            fctl.extend_from_slice(&(seq as u32).to_be_bytes());
            fctl.extend_from_slice(&fw.to_be_bytes());
            fctl.extend_from_slice(&fh.to_be_bytes());
            fctl.extend_from_slice(&fx.to_be_bytes());
            fctl.extend_from_slice(&fy.to_be_bytes());
            fctl.extend_from_slice(&dn.to_be_bytes());
            fctl.extend_from_slice(&dd.to_be_bytes());
            fctl.push(*dispose);
            fctl.push(*blend);
            let mut chunk = Vec::new();
            write_chunk(&mut chunk, b"fcTL", &fctl).unwrap();
            out.extend_from_slice(&chunk);
            let zled = zlib_encode(&raw_rgba(rgba, *fw as usize), "stored").unwrap();
            if seq == 0 {
                let mut chunk = Vec::new();
                write_chunk(&mut chunk, b"IDAT", &zled).unwrap();
                out.extend_from_slice(&chunk);
            } else {
                let mut fdat = Vec::with_capacity(4 + zled.len());
                fdat.extend_from_slice(&(seq as u32).to_be_bytes());
                fdat.extend_from_slice(&zled);
                let mut chunk = Vec::new();
                write_chunk(&mut chunk, b"fdAT", &fdat).unwrap();
                out.extend_from_slice(&chunk);
            }
        }
        let mut chunk = Vec::new();
        write_chunk(&mut chunk, b"IEND", &[]).unwrap();
        out.extend_from_slice(&chunk);
        out
    }

    #[test]
    fn checksums_match_the_format_values() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
        assert_eq!(adler32(b"Wikipedia"), 0x11e6_0398);
        assert_eq!(adler32(b""), 1);
    }

    #[test]
    fn zlib_round_trips_every_compression() {
        let mut raw = Vec::new();
        for i in 0..4096u32 {
            raw.push((i % 251) as u8);
            raw.extend_from_slice(&[0u8; 3]);
        }
        raw.extend_from_slice(b"the quick brown fox jumps over the lazy dog ");
        raw.extend_from_slice(&[0u8; 512]);
        let cases = [
            raw,
            vec![0u8],
            vec![255u8; 70_000],
            (0..1000u32).map(|i| (i % 256) as u8).collect::<Vec<_>>(),
            b"AAAAAAAAAA".to_vec(),
        ];
        for raw in &cases {
            for compression in COMPRESSIONS {
                let zled = zlib_encode(raw, compression).expect("the stream compresses");
                let back = inflate_zlib(&zled, raw.len() + 64)
                    .unwrap_or_else(|error| {
                        panic!(
                            "the {compression} round trip of {} bytes fails: {error}",
                            raw.len()
                        )
                    });
                assert_eq!(&back, raw, "the {compression} round trip differs");
            }
        }
    }

    #[test]
    fn huffman_lengths_stay_within_the_format() {
        let mut freqs = vec![0u64; 288];
        freqs[1] = 1;
        freqs[256] = 60_000;
        freqs[257] = 30_000;
        freqs[287] = 15_000;
        let lengths = build_huffman_lengths(&freqs);
        assert_eq!(lengths.len(), 288);
        let mut kraft: u64 = 0;
        for (symbol, &len) in lengths.iter().enumerate() {
            assert!(len <= 15, "symbol {symbol} carries the length {len}");
            if len > 0 {
                kraft += 1u64 << (15 - len);
            }
            if freqs[symbol] == 0 {
                assert_eq!(len, 0, "an absent symbol carries a length");
            }
        }
        assert_eq!(kraft, 1 << 15, "the tree is not complete");
        let limited = huffman_lengths(&freqs, 9);
        for &len in &limited {
            assert!(len <= 9, "the scaled tree overflows the limit");
        }
    }

    #[test]
    fn apng_composites_source_over_blending() {
        let data = build_apng(
            4,
            4,
            1,
            &[
                (4, 4, 0, 0, 100, 1000, 0, 0, solid(4, 4, [255, 0, 0, 255])),
                (2, 2, 1, 1, 100, 1000, 0, 1, solid(2, 2, [0, 0, 255, 128])),
                (4, 4, 0, 0, 100, 1000, 0, 0, solid(4, 4, [0, 255, 0, 255])),
            ],
        );
        let mut seen: Vec<Vec<u8>> = Vec::new();
        let summary = decode_apng(&data, "blend.apng", |_i, _f, _cw, _ch, canvas| {
            seen.push(canvas.to_vec());
            Ok(())
        })
        .expect("the animation decodes");
        assert_eq!(seen.len(), 3);
        assert_eq!(summary.dispose_counts, [3, 0, 0]);
        assert_eq!(summary.blend_counts, [2, 1]);
        // The first picture is red everywhere.
        assert!(seen[0].chunks(4).all(|px| px == [255, 0, 0, 255]));
        // The second blends half-alpha blue over red where it lands, and
        // leaves the red around it alone.
        assert_eq!(&seen[1][0..4], &[255, 0, 0, 255]);
        assert_eq!(&seen[1][(1 * 4 + 1) * 4..(1 * 4 + 1) * 4 + 4], &[127, 0, 128, 255]);
        assert_eq!(&seen[1][(3 * 4 + 3) * 4..(3 * 4 + 3) * 4 + 4], &[255, 0, 0, 255]);
        // The third replaces everything.
        assert!(seen[2].chunks(4).all(|px| px == [0, 255, 0, 255]));
    }

    #[test]
    fn apng_composites_background_disposal() {
        let data = build_apng(
            4,
            4,
            0,
            &[
                (4, 4, 0, 0, 100, 1000, 1, 0, solid(4, 4, [255, 0, 0, 255])),
                (2, 2, 1, 1, 100, 1000, 0, 0, solid(2, 2, [0, 0, 255, 255])),
            ],
        );
        let mut seen: Vec<Vec<u8>> = Vec::new();
        decode_apng(&data, "background.apng", |_i, _f, _cw, _ch, canvas| {
            seen.push(canvas.to_vec());
            Ok(())
        })
        .expect("the animation decodes");
        // The first frame disposes its region, so the second starts from a
        // cleared canvas: the blue lands on transparency, and so does the
        // red that is no longer there.
        assert_eq!(&seen[1][(1 * 4 + 1) * 4..(1 * 4 + 1) * 4 + 4], &[0, 0, 255, 255]);
        assert_eq!(&seen[1][0..4], &[0, 0, 0, 0]);
    }

    #[test]
    fn apng_composites_previous_disposal() {
        let data = build_apng(
            4,
            4,
            0,
            &[
                (4, 4, 0, 0, 100, 1000, 0, 0, solid(4, 4, [255, 0, 0, 255])),
                (2, 2, 1, 1, 100, 1000, 2, 0, solid(2, 2, [0, 0, 255, 255])),
                (1, 1, 3, 3, 100, 1000, 0, 0, solid(1, 1, [255, 255, 0, 255])),
            ],
        );
        let mut seen: Vec<Vec<u8>> = Vec::new();
        decode_apng(&data, "previous.apng", |_i, _f, _cw, _ch, canvas| {
            seen.push(canvas.to_vec());
            Ok(())
        })
        .expect("the animation decodes");
        // The blue lands on the red.
        assert_eq!(&seen[1][(1 * 4 + 1) * 4..(1 * 4 + 1) * 4 + 4], &[0, 0, 255, 255]);
        // The third frame restores the picture from before the blue landed,
        // then adds its own one pixel.
        assert_eq!(&seen[2][0..4], &[255, 0, 0, 255]);
        assert_eq!(
            &seen[2][(1 * 4 + 1) * 4..(1 * 4 + 1) * 4 + 4],
            &[255, 0, 0, 255]
        );
        assert_eq!(&seen[2][(3 * 4 + 3) * 4..(3 * 4 + 3) * 4 + 4], &[255, 255, 0, 255]);
    }

    #[test]
    fn parse_png_refuses_broken_files() {
        let data = build_apng(
            2,
            2,
            3,
            &[
                (2, 2, 0, 0, 100, 1000, 0, 0, solid(2, 2, [1, 2, 3, 4])),
                (2, 2, 0, 0, 100, 1000, 0, 0, solid(2, 2, [5, 6, 7, 8])),
            ],
        );
        // A file that ends in the middle of a chunk.
        let err = parse_png(&data[..data.len() - 5], "cut.png").unwrap_err();
        assert!(err.contains("middle"), "the refusal names the cut: {err}");
        // A damaged checksum.
        let mut broken = data.clone();
        let last = broken.len() - 1;
        broken[last] ^= 0xff;
        let err = parse_png(&broken, "crc.png").unwrap_err();
        assert!(err.contains("CRC-32"), "the refusal names the checksum: {err}");
        // A file without an IHDR.
        let mut bare = PNG_SIGNATURE.to_vec();
        let mut chunk = Vec::new();
        write_chunk(&mut chunk, b"IEND", &[]).unwrap();
        bare.extend_from_slice(&chunk);
        let err = parse_png(&bare, "bare.png").unwrap_err();
        assert!(err.contains("no IHDR"), "the refusal names the header: {err}");
        // An animation control chunk that counts the wrong number of frames.
        // The checksum follows the edit, so the refusal names the count and
        // not the checksum.
        let mut mismatch = data.clone();
        mismatch[41..45].copy_from_slice(&5u32.to_be_bytes());
        let crc = crc32(&mismatch[37..49]).to_be_bytes();
        mismatch[49..53].copy_from_slice(&crc);
        let err = parse_png(&mismatch, "count.png").unwrap_err();
        assert!(err.contains("counts"), "the refusal names the count: {err}");
        // A frame that reaches past the canvas.
        let overshoot = build_apng(
            2,
            2,
            0,
            &[(4, 4, 0, 0, 100, 1000, 0, 0, solid(4, 4, [1, 2, 3, 4]))],
        );
        let err = parse_png(&overshoot, "bounds.png").unwrap_err();
        assert!(
            err.contains("reaches past the canvas"),
            "the refusal names the bounds: {err}"
        );
        // A frame control chunk whose sequence jumps. The checksum follows
        // the edit, so the refusal names the sequence and not the checksum.
        let first = data.windows(4).position(|w| w == b"fcTL").unwrap();
        let second = data.windows(4).skip(first + 1).position(|w| w == b"fcTL").unwrap() + first + 1;
        let mut jumped = data.clone();
        jumped[second + 4..second + 8].copy_from_slice(&7u32.to_be_bytes());
        let crc = crc32(&jumped[second..second + 30]).to_be_bytes();
        jumped[second + 30..second + 34].copy_from_slice(&crc);
        let err = parse_png(&jumped, "seq.png").unwrap_err();
        assert!(err.contains("sequence"), "the refusal names the sequence: {err}");
        // A reserved PNG line filter.
        let mut raw = Vec::new();
        for _ in 0..2 {
            raw.push(5u8);
            raw.extend_from_slice(&[0u8; 8]);
        }
        let zled = zlib_encode(&raw, "stored").unwrap();
        let mut filtered = PNG_SIGNATURE.to_vec();
        let mut chunk = Vec::new();
        write_chunk(&mut chunk, b"IHDR", &ihdr_rgba(2, 2)).unwrap();
        filtered.extend_from_slice(&chunk);
        let mut chunk = Vec::new();
        write_chunk(&mut chunk, b"IDAT", &zled).unwrap();
        filtered.extend_from_slice(&chunk);
        let mut chunk = Vec::new();
        write_chunk(&mut chunk, b"IEND", &[]).unwrap();
        filtered.extend_from_slice(&chunk);
        parse_png(&filtered, "filter.png").expect("the chunks parse");
        let err = decode_apng(&filtered, "filter.png", |_, _, _, _, _| Ok(())).unwrap_err();
        assert!(
            err.contains("reserved filter"),
            "the refusal names the filter: {err}"
        );
    }

    #[test]
    fn rate_and_range_helpers_answer_truthfully() {
        // The modal rate follows the delay that occurs most often.
        assert_eq!(
            modal_rate(&[(100, 1000), (100, 1000), (40, 1000)]),
            Some(Rational::new(10, 1))
        );
        // A tie falls to the smallest delay pair.
        assert_eq!(
            modal_rate(&[(40, 1000), (100, 1000), (40, 1000), (100, 1000)]),
            Some(Rational::new(25, 1))
        );
        // Zero delays carry no rate, and neither does an empty set.
        assert_eq!(modal_rate(&[(0, 1000), (0, 0)]), None);
        assert_eq!(modal_rate(&[]), None);
        // The delay of a rate is its duration in milliseconds.
        assert_eq!(delay_for_rate(Rational::new(25, 1)), (40, 1000));
        assert_eq!(delay_for_rate(Rational::new(10, 1)), (100, 1000));
        assert_eq!(delay_for_rate(Rational::new(1000, 1)), (1, 1000));
        assert_eq!(delay_for_rate(Rational::new(1, 1)), (1000, 1000));
        assert_eq!(delay_for_rate(Rational::new(1, 65_535)), (65_535, 1000));
        // A frame range that ends at zero holds every frame.
        let settings = Settings {
            action: "export".to_owned(),
            source: None,
            output: PathBuf::from("out.apng"),
            timeline: None,
            timeline_text: None,
            sources: BTreeMap::new(),
            frame_start: 2,
            frame_end: 0,
            frame_rate: None,
            num_plays: 0,
            compression: "fixed".to_owned(),
            alpha: "keep".to_owned(),
            blend: "over".to_owned(),
            disposal: "background".to_owned(),
            width: 0,
            height: 0,
            frames_dir: None,
            overwrite: false,
            workers: 0,
            yolo: false,
        };
        assert_eq!(frame_range(&settings, 5).unwrap(), (2, 4));
        let err = frame_range(&settings, 0).unwrap_err();
        assert!(err.contains("no frame"), "the refusal names the empty source: {err}");
        let mut bounded = settings;
        bounded.frame_end = 3;
        assert_eq!(frame_range(&bounded, 5).unwrap(), (2, 3));
        bounded.frame_end = 9;
        let err = frame_range(&bounded, 5).unwrap_err();
        assert!(err.contains("reaches past"), "the refusal names the range: {err}");
        bounded.frame_start = 6;
        bounded.frame_end = 3;
        let err = frame_range(&bounded, 9).unwrap_err();
        assert!(err.contains("holds no frame"), "the refusal names the range: {err}");
    }

    #[test]
    fn geometry_and_sampling_helpers_answer_truthfully() {
        // An unset geometry keeps the source.
        assert_eq!(output_geometry(4, 2, 0, 0).unwrap(), (4, 2));
        // A set dimension scales the other one along.
        assert_eq!(output_geometry(4, 2, 8, 0).unwrap(), (8, 4));
        assert_eq!(output_geometry(4, 2, 0, 4).unwrap(), (8, 4));
        assert_eq!(output_geometry(4, 2, 8, 8).unwrap(), (8, 8));
        assert!(output_geometry(0, 0, 4, 4).is_err());
        assert!(output_geometry(4, 2, 70_000, 0).is_err());
        // Nearest neighbour sampling picks the right source pixels: the top
        // row repeats each of the two source pixels twice, and the bottom
        // row does the same for the second source row.
        let source = vec![
            1u8, 1, 1, 255, 2, 2, 2, 255, 3, 3, 3, 255, 4, 4, 4, 255,
        ];
        let scaled = resize_nearest(&source, 2, 2, 4, 2);
        assert_eq!(&scaled[0..4], &[1, 1, 1, 255]);
        assert_eq!(&scaled[4..8], &[1, 1, 1, 255]);
        assert_eq!(&scaled[8..12], &[2, 2, 2, 255]);
        assert_eq!(&scaled[12..16], &[2, 2, 2, 255]);
        assert_eq!(&scaled[16..20], &[3, 3, 3, 255]);
        assert_eq!(&scaled[20..24], &[3, 3, 3, 255]);
        assert_eq!(&scaled[24..28], &[4, 4, 4, 255]);
        assert_eq!(&scaled[28..32], &[4, 4, 4, 255]);
        // A frame of the export falls on the matching frame of a source that
        // runs at the same rate, and resamples when it does not.
        let at_25 = Rational::new(25, 1);
        assert_eq!(source_frame_for(5, at_25, at_25), 5);
        assert_eq!(source_frame_for(5, at_25, Rational::new(30, 1)), 6);
        assert_eq!(frames_in_source(100, Rational::new(30, 1), at_25), 83);
        assert_eq!(
            frames_in_source(100, at_25, Rational::new(30, 1)),
            120
        );
    }

    #[test]
    fn saved_defaults_and_requests_refuse_the_wrong_fields() {
        assert!(validate_defaults(&json!({})).is_ok());
        assert!(
            validate_defaults(
                &json!({"compression": "stored", "workers": 2, "yolo": false, "num_plays": 3, "frame_rate": 12.5})
            )
            .is_ok()
        );
        let err = validate_defaults(&json!({"output": "out.png"})).unwrap_err();
        assert!(err.contains("output"), "the refusal names the field: {err}");
        let err = validate_defaults(&json!({"source": "in.png"})).unwrap_err();
        assert!(err.contains("source"), "the refusal names the field: {err}");
        let err = validate_defaults(&json!({"compression": "bounce"})).unwrap_err();
        assert!(err.contains("compression"), "the refusal names the choice: {err}");
        let err = validate_defaults(&json!({"frame_rate": -5.0})).unwrap_err();
        assert!(err.contains("frame_rate"), "the refusal names the rate: {err}");
        // A request without an action carries none.
        let err = validate_request(&json!({"output": "out.png"})).unwrap_err();
        assert!(err.contains("no action"), "the refusal names the action: {err}");
        // An unknown action is refused, and an unknown field is named.
        let err = validate_request(&json!({"action": "bounce", "output": "o.png"})).unwrap_err();
        assert!(err.contains("bounce"), "the refusal names the action: {err}");
        let err =
            validate_request(&json!({"action": "export", "output": "o.png", "nonsense": 1}))
                .unwrap_err();
        assert!(err.contains("nonsense"), "the refusal names the field: {err}");
        assert_eq!(
            validate_request(&json!({"action": "import", "source": "i.png", "output": "o.edl"}))
                .unwrap(),
            "import"
        );
        // A request that carries no output path is refused.
        let err = validate_request(&json!({"action": "import", "source": "i.png"})).unwrap_err();
        assert!(err.contains("output"), "the refusal names the field: {err}");
        // Every action of the operation is among the fields it may carry.
        let import_fields = allowed_fields_for_action("import").unwrap();
        assert!(import_fields.contains(&"frames_dir"));
        assert!(!import_fields.contains(&"num_plays"));
        let export_fields = allowed_fields_for_action("export").unwrap();
        assert!(export_fields.contains(&"num_plays"));
        assert!(!export_fields.contains(&"frames_dir"));
    }

    #[test]
    fn import_writes_an_edit_list_and_a_frame_folder() {
        let root = temp_root("import");
        let source = root.join("clip.apng");
        let data = build_apng(
            2,
            2,
            3,
            &[
                (2, 2, 0, 0, 100, 1000, 1, 0, solid(2, 2, [255, 0, 0, 255])),
                (2, 2, 0, 0, 100, 1000, 1, 0, solid(2, 2, [0, 255, 0, 255])),
                (2, 2, 0, 0, 100, 1000, 0, 0, solid(2, 2, [0, 0, 255, 255])),
            ],
        );
        fs::write(&source, &data).unwrap();
        let output = root.join("clip.edl");
        let frames_dir = root.join("frames");
        let receipt = operation(&json!({
            "action": "import",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "frames_dir": frames_dir.to_str().unwrap(),
        }))
        .expect("the import runs");
        assert_eq!(receipt["action"], json!("import"));
        assert_eq!(receipt["frames"], json!(3));
        assert_eq!(receipt["frames_in_source"], json!(3));
        assert_eq!(receipt["frame_rate"], json!("10/1"));
        assert_eq!(receipt["num_plays"], json!(3));
        assert_eq!(receipt["frames_written"], json!(3));
        assert_eq!(receipt["delays"][0], json!("100/1000"));
        assert!(output.is_file());
        assert_eq!(fs::read_dir(&frames_dir).unwrap().count(), 3);
        // The edit list reads back as the timeline it stands for.
        let text = fs::read_to_string(&output).unwrap();
        let timeline =
            Timeline::from_edl_text(&text, Rational::new(10, 1)).expect("the edit list reads");
        assert_eq!(timeline.tracks[0].clips.len(), 3);
        assert_eq!(timeline.frame_rate, Rational::new(10, 1));
        // A second import refuses to write over the first.
        let err = operation(&json!({
            "action": "import",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(
            err.contains("already there"),
            "the refusal names the existing output: {err}"
        );
        // With the overwrite asked for, it runs over a frame range instead.
        let receipt = operation(&json!({
            "action": "import",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "frames_dir": frames_dir.to_str().unwrap(),
            "overwrite": true,
            "frame_start": 1,
            "frame_end": 2,
        }))
        .expect("the overwrite runs");
        assert_eq!(receipt["frames"], json!(2));
        assert_eq!(receipt["frames_written"], json!(2));
        // A frame range that reaches past the source is refused.
        let err = operation(&json!({
            "action": "import",
            "source": source.to_str().unwrap(),
            "output": root.join("other.edl").to_str().unwrap(),
            "frame_start": 5,
        }))
        .unwrap_err();
        assert!(err.contains("reaches past"), "the refusal names the range: {err}");
        // An unknown field is named in the refusal.
        let err = operation(&json!({
            "action": "import",
            "source": source.to_str().unwrap(),
            "output": root.join("third.edl").to_str().unwrap(),
            "nonsense": 1,
        }))
        .unwrap_err();
        assert!(err.contains("nonsense"), "the refusal names the field: {err}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn export_from_a_png_folder_writes_an_apng() {
        let root = temp_root("export");
        let folder = root.join("frames");
        fs::create_dir_all(&folder).unwrap();
        let colours = [[10u8, 20, 30, 255], [40, 50, 60, 255], [70, 80, 90, 255]];
        for (i, colour) in colours.iter().enumerate() {
            let png = png_single_image(2, 2, &solid(2, 2, *colour), "fixed").unwrap();
            fs::write(folder.join(format!("frame-{:04}.png", i + 1)), &png).unwrap();
        }
        let output = root.join("out.apng");
        let receipt = operation(&json!({
            "action": "export",
            "source": folder.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "frame_rate": 10.0,
            "num_plays": 2,
            "compression": "dynamic",
        }))
        .expect("the export runs");
        assert_eq!(receipt["action"], json!("export"));
        assert_eq!(receipt["frames"], json!(3));
        assert_eq!(receipt["width"], json!(2));
        assert_eq!(receipt["height"], json!(2));
        assert_eq!(receipt["fps"], json!("10/1"));
        assert_eq!(receipt["num_plays"], json!(2));
        assert!(output.is_file());
        // The written animation reads back with the timing it carries.
        let written = fs::read(&output).unwrap();
        let mut seen: Vec<Vec<u8>> = Vec::new();
        let summary = decode_apng(&written, "out.apng", |_i, _f, _cw, _ch, canvas| {
            seen.push(canvas.to_vec());
            Ok(())
        })
        .expect("the export reads back");
        assert_eq!(summary.frames, 3);
        assert_eq!(summary.num_plays, 2);
        assert_eq!(summary.delays, vec![(100, 1000); 3]);
        assert_eq!(seen[0].chunks(4).next().unwrap(), &colours[0]);
        assert_eq!(seen[2].chunks(4).next().unwrap(), &colours[2]);
        // A second export refuses to write over the first.
        let err = operation(&json!({
            "action": "export",
            "source": folder.to_str().unwrap(),
            "output": output.to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(
            err.contains("already there"),
            "the refusal names the existing output: {err}"
        );
        // With the overwrite asked for, it runs.
        operation(&json!({
            "action": "export",
            "source": folder.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "overwrite": true,
        }))
        .expect("the overwrite runs");
        // A frame range that reaches past the source is refused.
        let err = operation(&json!({
            "action": "export",
            "source": folder.to_str().unwrap(),
            "output": root.join("past.apng").to_str().unwrap(),
            "frame_end": 9,
        }))
        .unwrap_err();
        assert!(err.contains("reaches past"), "the refusal names the range: {err}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn export_from_a_timeline_reads_the_reels_and_the_holes() {
        let root = temp_root("timeline");
        // A timeline of two clips on one reel with a hole between them.
        let mut timeline = Timeline::new("test", Rational::new(10, 1));
        let track = timeline.add_track(
            TrackKind::Video,
            "V1",
            Timebase::new(Rational::new(10, 1)),
        );
        timeline.tracks[track].clips.push(Clip::new(
            "one",
            "AX",
            Rational::from_int(0),
            Rational::new(3, 10),
            Rational::from_int(0),
        ));
        timeline.tracks[track].clips.push(Clip::new(
            "two",
            "AX",
            Rational::from_int(0),
            Rational::new(3, 10),
            Rational::new(5, 10),
        ));
        let text = timeline.to_edl_text().unwrap();
        // The reel: three still pictures.
        let folder = root.join("reel");
        fs::create_dir_all(&folder).unwrap();
        let colours = [
            [11u8, 12, 13, 255],
            [21u8, 22, 23, 255],
            [31u8, 32, 33, 255],
        ];
        for (i, colour) in colours.iter().enumerate() {
            let png = png_single_image(2, 2, &solid(2, 2, *colour), "stored").unwrap();
            fs::write(folder.join(format!("picture-{}.png", i)), &png).unwrap();
        }
        let output = root.join("out.apng");
        let receipt = operation(&json!({
            "action": "export",
            "timeline_text": text,
            "source": folder.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "frame_rate": 10.0,
            "num_plays": 1,
        }))
        .expect("the timeline export runs");
        assert_eq!(receipt["timeline"], json!("test"));
        assert_eq!(receipt["frames"], json!(8));
        assert!(output.is_file());
        let written = fs::read(&output).unwrap();
        let mut seen: Vec<Vec<u8>> = Vec::new();
        decode_apng(&written, "out.apng", |_i, _f, _cw, _ch, canvas| {
            seen.push(canvas.to_vec());
            Ok(())
        })
        .expect("the export reads back");
        assert_eq!(seen.len(), 8);
        // The first clip reads the first three pictures.
        assert_eq!(seen[0].chunks(4).next().unwrap(), &colours[0]);
        assert_eq!(seen[1].chunks(4).next().unwrap(), &colours[1]);
        assert_eq!(seen[2].chunks(4).next().unwrap(), &colours[2]);
        // The hole is transparent.
        assert!(seen[3].chunks(4).all(|px| px == [0, 0, 0, 0]));
        assert!(seen[4].chunks(4).all(|px| px == [0, 0, 0, 0]));
        // The second clip reads the first three pictures again.
        assert_eq!(seen[5].chunks(4).next().unwrap(), &colours[0]);
        assert_eq!(seen[6].chunks(4).next().unwrap(), &colours[1]);
        assert_eq!(seen[7].chunks(4).next().unwrap(), &colours[2]);
        let _ = fs::remove_dir_all(&root);
    }
}