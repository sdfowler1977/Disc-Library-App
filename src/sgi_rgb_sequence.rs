//! SGI RGB image-sequence export.
//!
//! Writes one Silicon Graphics RGB image file per frame of a timeline, a
//! movie, a still or a folder of images. The SGI image file format is
//! implemented from the published Silicon Graphics specification: a 512-byte
//! big-endian header (magic number 474 at offsets 0..2, 1-byte storage method
//! at offset 2, 1-byte bytes-per-channel at offset 3, 2-byte dimension at
//! offsets 4..6, width/height/channels at offsets 6..12, pixmin/pixmax at
//! offsets 12..20, 80-byte image name at offsets 24..104, 4-byte colormap at
//! offsets 104..108) followed by plane-major scanlines (verbatim at offset
//! 512, or standard scanline offset and length tables at offset 512 followed
//! by run-length encoded scanlines). Headerless `.rgb` files carry raw
//! plane-major sample data without the 512-byte header.
//!
//! Movie, folder, and timeline sources stream frame by frame under a
//! runtime-configurable R16 memory budget honoring Standard, Performance, and
//! YOLO modes without artificial caps. Pure Rust, no external code.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::mem::size_of;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::footage::{probe_precision_header, PrecisionFrame, PrecisionVideoReader};
use crate::memory_budget::{
    auto_parallel_encodes, host_cpu_cores, measure_system, shared_config, BudgetConfig,
    BudgetLease, Ceiling, ResourceMode, UNBOUNDED_CEILING,
};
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
    "resource_mode",
    "memory_budget_bytes",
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
    "resource_mode",
    "memory_budget_bytes",
    "yolo",
];

/// The magic number every standard SGI file starts with (0x01da).
const SGI_MAGIC: u16 = 474;
/// The size of the standard SGI header block in bytes.
const HEADER_LEN: usize = 512;
/// Offset of the 80-byte null-terminated image name in the standard SGI header.
const NAME_OFFSET: usize = 24;
/// The length of the image name field of the standard SGI header.
const NAME_TABLE_LEN: usize = 80;
/// Offset of the 4-byte big-endian colormap field in the standard SGI header.
const COLORMAP_OFFSET: usize = 104;
/// The storage method byte of verbatim samples (offset 2).
const STORAGE_VERBATIM: u8 = 0;
/// The storage method byte of run-length encoded samples (offset 2).
const STORAGE_RLE: u8 = 1;
/// The longest packet count in standard SGI RLE (low 7 bits: 1..=127; 0 terminates a scanline).
const MAX_RLE_COUNT: usize = 127;
/// Minimum reader cache slots in YOLO mode when source length is smaller.
const YOLO_MIN_READ_CACHE_FRAMES: usize = 32;

/// The bit depths a sample can carry.
pub const BIT_DEPTHS: [&str; 2] = ["8", "16"];
/// The channel counts an image can carry.
pub const CHANNEL_COUNTS: [&str; 4] = ["1", "2", "3", "4"];
/// The storage methods an export can use.
pub const COMPRESSIONS: [&str; 2] = ["verbatim", "rle"];
/// The resource modes accepted on the operation surface.
pub const RESOURCE_MODES: [&str; 4] = ["auto", "standard", "performance", "yolo"];

/// The orientations an export can store, with their codes.
///
/// The low bit mirrors the columns (right to left), the second bit stores
/// the rows bottom to top and the third bit stores the channel planes in
/// the reverse order. The SGI header carries no orientation, so a probe
/// decodes a file with the orientation it is given and defaults to the
/// bottom-to-top order the standard SGI format stores pictures in.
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
    /// The bits each sample carries (8 or 16).
    pub bit_depth: u8,
    /// The number of channels the image carries (1 to 4).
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
    /// The number of threads that write the frames, zero for mode-scaled cores.
    pub workers: usize,
    /// Optional per-operation R16 resource mode override (`None` = `"auto"`).
    pub resource_mode: Option<ResourceMode>,
    /// Optional per-operation working memory budget in bytes (`0` = automatic).
    pub memory_budget_bytes: u64,
    /// Whether the run is uncapped (YOLO shorthand).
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
            resource_mode: None,
            memory_budget_bytes: 0,
            yolo: false,
            sample_limit: 0,
        }
    }
}

impl SequenceConfig {
    /// Bytes per channel (`1` for 8-bit, `2` for 16-bit).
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

    /// Effective R16 resource mode for this run.
    pub fn effective_resource_mode(&self) -> ResourceMode {
        resolve_resource_mode(self.resource_mode, self.yolo)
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

/// Rejects any file name or pattern that attempts to escape `output_dir`
/// through path separators, parent-directory references, NUL bytes, or drive prefixes.
pub fn validate_output_file_name(name: &str, label: &str) -> R<()> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    if name.contains('/') || name.contains('\\') || name.contains('\0') {
        return Err(format!(
            "{label} {name:?} must stay inside output_dir without path separators"
        ));
    }
    if trimmed == "." || trimmed == ".." {
        return Err(format!(
            "{label} {name:?} must not reference the current or parent directory"
        ));
    }
    if name.len() >= 2 && name.as_bytes()[0].is_ascii_alphabetic() && name.as_bytes()[1] == b':' {
        return Err(format!(
            "{label} {name:?} must not carry a drive prefix"
        ));
    }
    let mut components = Path::new(name).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(format!(
            "{label} {name:?} must stay inside output_dir as a single file name"
        )),
    }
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
            .ok_or_else(|| format!("the {key} must be a non-negative whole number")),
        Some(Value::String(text)) => text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("the {key} must be a whole number, got {text:?}")),
        Some(other) => Err(format!("the {key} must be a number, not {}", type_name(other))),
    }
}

fn field_u32(fields: &Map<String, Value>, key: &str, default: u32) -> R<u32> {
    let value = field_uint(fields, key, u64::from(default))?;
    u32::try_from(value).map_err(|_| {
        format!(
            "the {key} value {value} exceeds the maximum supported value ({})",
            u32::MAX
        )
    })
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

fn choice_choice(
    fields: &Map<String, Value>,
    key: &str,
    choices: &[&str],
    default: &str,
) -> R<String> {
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
    validate_output_file_name(&config.name_pattern, "name_pattern")?;
    config.frame_digits = field_u32(fields, "frame_digits", DEFAULT_FRAME_DIGITS)?;
    if config.frame_digits == 0 {
        return Err("the frame_digits must be at least 1".to_owned());
    }
    config.start_number = field_uint(fields, "start_number", DEFAULT_START_NUMBER)?;
    config.frame_start = field_uint(fields, "frame_start", 0)?;
    config.frame_end = field_uint(fields, "frame_end", 0)?;
    config.frame_step = field_uint(fields, "frame_step", 1)?;
    if config.frame_step == 0 {
        return Err("the frame step must be at least 1".to_owned());
    }
    config.fps = field_u32(fields, "fps", 0)?;
    config.denominator = field_u32(fields, "denominator", 1)?;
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
    config.workers = usize::try_from(field_uint(fields, "workers", 0)?)
        .map_err(|_| "the worker count exceeds the system's address range")?;
    let (resource_mode, memory_budget_bytes, yolo) = parse_budget_overrides(fields)?;
    config.resource_mode = resource_mode;
    config.memory_budget_bytes = memory_budget_bytes;
    config.yolo = yolo;
    config.sample_limit = field_uint(fields, "sample_limit", 0)?;
    Ok(config)
}

/// Parse optional per-operation R16 resource-mode and memory-budget overrides.
fn parse_budget_overrides(fields: &Map<String, Value>) -> R<(Option<ResourceMode>, u64, bool)> {
    let resource_mode = choice_choice(fields, "resource_mode", &RESOURCE_MODES, "auto")?;
    let parsed_mode = match resource_mode.as_str() {
        "auto" => None,
        "standard" => Some(ResourceMode::Standard),
        "performance" => Some(ResourceMode::Performance),
        "yolo" => Some(ResourceMode::Yolo),
        _ => None,
    };
    let memory_budget_bytes = field_uint(fields, "memory_budget_bytes", 0)?;
    let yolo = field_bool(fields, "yolo", false)?;
    Ok((parsed_mode, memory_budget_bytes, yolo))
}

/// Resolve the effective R16 resource mode from explicit per-request overrides
/// and the process-wide `shared_config()` default.
fn resolve_resource_mode(resource_mode: Option<ResourceMode>, yolo: bool) -> ResourceMode {
    if yolo {
        return ResourceMode::Yolo;
    }
    resource_mode.unwrap_or_else(|| shared_config().mode)
}

/// Resolve the active R16 mode, effective byte ceiling, and uncapped flag.
fn resolve_budget_ceiling(mode: ResourceMode, memory_budget_bytes: u64) -> (ResourceMode, u64, bool) {
    let shared = shared_config();
    let ceiling = if memory_budget_bytes > 0 {
        Ceiling::Bytes(memory_budget_bytes)
    } else {
        shared.ceiling
    };
    let policy = BudgetConfig {
        mode,
        ceiling,
        reserve: shared.reserve,
    }
    .to_policy(measure_system());
    let effective_bytes = policy.system_ceiling();
    let uncapped = mode.is_yolo() || effective_bytes == UNBOUNDED_CEILING;
    (mode, effective_bytes, uncapped)
}

/// Estimate resident bytes per frame for one JSON `files` report entry
/// (`{"name": ..., "path": ..., "bytes": ...}`).
fn estimate_manifest_entry_bytes(output: &Path, sample_name_len: usize) -> u64 {
    let path_len = output
        .as_os_str()
        .len()
        .saturating_add(1)
        .saturating_add(sample_name_len);
    let value_overhead = (size_of::<Value>() as u64)
        .saturating_mul(4)
        .saturating_add(64);
    value_overhead
        .saturating_add(sample_name_len as u64)
        .saturating_add(path_len as u64)
}

// ===========================================================================
// Runtime-configurable R16 streaming memory budget
// ===========================================================================

/// Tight upper bound on bytes emitted by `rle_encode_scanline` for a scanline
/// of `width` samples at `bpc` bytes per sample (`1` or `2`): every full
/// 127-sample literal packet adds one control token, any shorter literal packet
/// before a repeat of length >= 3 is offset by the repeat's savings, at most one
/// trailing literal packet adds one control token, plus the `0` terminator token.
fn max_rle_scanline_bytes(width: u32, bpc: usize) -> Option<u64> {
    let samples = u64::from(width);
    let max_literal_packets = samples.div_ceil(MAX_RLE_COUNT as u64);
    samples
        .checked_add(max_literal_packets)?
        .checked_add(1)?
        .checked_mul(bpc as u64)
}

/// Exact peak working allocation in bytes held inside `encode_frame` for a
/// frame of `(width, height)` under `config` and `headerless`.
///
/// Headered RLE writes directly into a single pre-allocated output buffer
/// (header + offset/length tables + scanlines) alongside one `width * bpc`
/// scanline staging row, avoiding any concurrent `rle_data` + `file` overlap.
fn encode_frame_peak_bytes(
    width: u32,
    height: u32,
    config: &SequenceConfig,
    headerless: bool,
) -> R<u64> {
    let bpc = config.sample_size();
    let header_bytes = if headerless { 0u64 } else { HEADER_LEN as u64 };
    let tablen = u64::from(height)
        .checked_mul(u64::from(config.channels))
        .ok_or("the image scanline count overflows memory accounting")?;
    if !config.rle {
        let raw_payload = u64::from(width)
            .checked_mul(tablen)
            .and_then(|samples| samples.checked_mul(bpc as u64))
            .ok_or("the image data size overflows memory accounting")?;
        return header_bytes
            .checked_add(raw_payload)
            .ok_or_else(|| "the encoded frame size overflows memory accounting".to_owned());
    }
    let rle_tables_bytes = if headerless {
        0u64
    } else {
        tablen
            .checked_mul(8)
            .ok_or("the RLE table byte length overflows memory accounting")?
    };
    let max_row_bytes = max_rle_scanline_bytes(width, bpc)
        .ok_or("the RLE scanline byte length overflows memory accounting")?;
    let max_rle_payload = tablen
        .checked_mul(max_row_bytes)
        .ok_or("the RLE payload byte length overflows memory accounting")?;
    let row_scratch_bytes = u64::from(width)
        .checked_mul(bpc as u64)
        .ok_or("the scanline scratch buffer overflows memory accounting")?;
    header_bytes
        .checked_add(rle_tables_bytes)
        .and_then(|v| v.checked_add(max_rle_payload))
        .and_then(|v| v.checked_add(row_scratch_bytes))
        .ok_or_else(|| "the RLE encoded frame size overflows memory accounting".to_owned())
}

/// Effective streaming execution budget derived from R16 resource mode and
/// runtime-configured memory limits.
#[derive(Clone, Copy, Debug)]
pub struct StreamBudget {
    /// Active R16 resource mode (`Standard`, `Performance`, or `Yolo`).
    pub mode: ResourceMode,
    /// Explicitly configured per-operation memory budget (`0` = automatic).
    pub configured_bytes: u64,
    /// Effective byte budget enforced (`UNBOUNDED_CEILING` when uncapped/YOLO).
    pub effective_bytes: u64,
    /// True when software memory caps are lifted (YOLO or unmeasured uncapped host).
    pub uncapped: bool,
    /// Estimated working memory in bytes for a single in-flight frame.
    pub per_frame_bytes: u64,
    /// Decoded `Picture` size in bytes for a single frame.
    pub decoded_frame_bytes: u64,
    /// Resident bytes reserved for export planning metadata (source index + compact written ledger).
    pub planning_bytes: u64,
    /// Estimated resident bytes for the final JSON `files` manifest array.
    pub manifest_bytes: u64,
    /// Bounded worker thread count.
    pub workers: usize,
    /// Bounded in-flight channel depth between producer and workers.
    pub queue_capacity: usize,
    /// Frames being encoded or waiting in the channel, excluding idle workers.
    pipeline_slots: usize,
    /// Frame cache capacity for streaming video readers.
    pub reader_cache_frames: usize,
    /// Whether video readers evict cached frames after each load under tight budgets.
    pub clear_reader_cache_after_frame: bool,
}

impl StreamBudget {
    /// Plan streaming concurrency, queue depth, and reader cache size from the
    /// active R16 resource mode and configured memory budget without artificial caps.
    #[cfg(test)]
    pub fn plan(
        config: &SequenceConfig,
        width: u32,
        height: u32,
        frame_count: u64,
        source_frames: usize,
    ) -> R<Self> {
        Self::plan_detailed(
            config,
            width,
            height,
            frame_count,
            source_frames,
            true,
            0,
            256,
        )
    }

    /// Plan streaming concurrency, queue depth, reader cache size, and
    /// planning/manifest overhead under the active R16 resource mode.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_detailed(
        config: &SequenceConfig,
        width: u32,
        height: u32,
        frame_count: u64,
        source_frames: usize,
        source_has_alpha: bool,
        source_index_bytes: u64,
        manifest_entry_bytes: u64,
    ) -> R<Self> {
        let (mode, effective_bytes, uncapped) =
            resolve_budget_ceiling(config.effective_resource_mode(), config.memory_budget_bytes);

        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or("picture dimensions overflow memory accounting")?;
        // Decoded Picture holds RGB16 (6 bytes/pixel) plus optional alpha16 (2 bytes/pixel).
        let bytes_per_pixel = if source_has_alpha { 8u64 } else { 6u64 };
        let decoded_frame_bytes = pixels.saturating_mul(bytes_per_pixel).max(1);
        let encoded_frame_bytes = encode_frame_peak_bytes(
            width,
            height,
            config,
            headerless(&config.name_pattern),
        )?;
        let per_frame_bytes = decoded_frame_bytes
            .saturating_add(encoded_frame_bytes)
            .max(1);

        // Export planning streams frame indices on the fly (no positions/names/source_frames
        // vectors), keeping only the source index and compact (index, bytes) written ledger
        // during execution, followed by the JSON `files` manifest after frames drop.
        let written_ledger_bytes =
            frame_count.saturating_mul(size_of::<(u64, u64)>() as u64);
        let planning_bytes = source_index_bytes.saturating_add(written_ledger_bytes);
        let manifest_bytes = frame_count.saturating_mul(manifest_entry_bytes);
        let streaming_minimum = planning_bytes.saturating_add(per_frame_bytes);
        let manifest_minimum = written_ledger_bytes.saturating_add(manifest_bytes);
        let required_minimum = streaming_minimum.max(manifest_minimum);

        if !uncapped && required_minimum > effective_bytes {
            return Err(format!(
                "SGI RGB sequence export ({width}x{height}, {frame_count} frame(s)) requires {required_minimum} bytes ({per_frame_bytes} frame + {planning_bytes} planning / {manifest_bytes} manifest), exceeding the {effective_bytes}-byte memory budget in {} mode",
                mode.label()
            ));
        }

        let host = host_cpu_cores().max(1);
        let target_frames = usize::try_from(frame_count.max(1)).unwrap_or(usize::MAX);
        let available_for_pipeline = effective_bytes.saturating_sub(planning_bytes);
        let total_slots = if uncapped {
            usize::MAX
        } else {
            usize::try_from((available_for_pipeline / per_frame_bytes).max(1))
                .unwrap_or(usize::MAX)
        };

        let workers = if config.workers != 0 {
            config.workers
        } else if mode.is_yolo() {
            host.min(target_frames)
        } else {
            auto_parallel_encodes(mode, host)
                .min(total_slots)
                .min(target_frames)
                .max(1)
        };

        // Limit resident frames independently of the requested worker pool.
        // At most two queued frames per worker can wait behind active work.
        let pipeline_slots = total_slots.min(target_frames).min(workers.saturating_mul(3));
        let queue_capacity = pipeline_slots.saturating_sub(workers);

        let (reader_cache_frames, clear_reader_cache_after_frame) = if uncapped {
            (source_frames.max(YOLO_MIN_READ_CACHE_FRAMES), false)
        } else {
            let pipeline_bytes = (pipeline_slots as u64).saturating_mul(per_frame_bytes);
            let cache_budget = available_for_pipeline.saturating_sub(pipeline_bytes);
            let cache_slots =
                usize::try_from(cache_budget / decoded_frame_bytes.max(1)).unwrap_or(usize::MAX);
            if cache_slots < 2 {
                (2, true)
            } else {
                let mode_target = match mode {
                    ResourceMode::Standard => (cache_slots / 2).max(2),
                    ResourceMode::Performance => cache_slots,
                    ResourceMode::Yolo => source_frames.max(YOLO_MIN_READ_CACHE_FRAMES),
                };
                (mode_target.min(source_frames.max(2)).max(2), false)
            }
        };

        Ok(StreamBudget {
            mode,
            configured_bytes: config.memory_budget_bytes,
            effective_bytes,
            uncapped,
            per_frame_bytes,
            decoded_frame_bytes,
            planning_bytes,
            manifest_bytes,
            workers,
            queue_capacity,
            pipeline_slots,
            reader_cache_frames,
            clear_reader_cache_after_frame,
        })
    }

    /// Active pipeline reservation in bytes for the in-flight working set plus planning metadata.
    fn pipeline_reservation_bytes(&self) -> u64 {
        let streaming = self.planning_bytes.saturating_add(
            (self.pipeline_slots as u64).saturating_mul(self.per_frame_bytes),
        );
        streaming.max(self.manifest_bytes)
    }

    /// Maximum number of timeline reel readers kept open simultaneously under
    /// this budget.
    fn max_open_readers(&self, total_reels: usize) -> usize {
        if self.uncapped {
            return total_reels.max(1);
        }
        let cache_budget = self
            .effective_bytes
            .saturating_sub(self.pipeline_reservation_bytes());
        let per_reader_bytes = if self.clear_reader_cache_after_frame {
            self.decoded_frame_bytes
        } else {
            self.decoded_frame_bytes
                .saturating_mul(self.reader_cache_frames.max(1) as u64)
        };
        let allowed =
            usize::try_from(cache_budget / per_reader_bytes.max(1)).unwrap_or(usize::MAX);
        allowed.min(total_reels.max(1)).max(1)
    }
}

/// Effective probe execution budget derived from R16 resource mode and
/// runtime-configured memory limits.
#[derive(Clone, Copy, Debug)]
pub struct ProbeBudget {
    /// Active R16 resource mode (`Standard`, `Performance`, or `Yolo`).
    pub mode: ResourceMode,
    /// Explicitly configured per-operation memory budget (`0` = automatic).
    pub configured_bytes: u64,
    /// Effective byte budget enforced (`UNBOUNDED_CEILING` when uncapped/YOLO).
    pub effective_bytes: u64,
    /// True when software memory caps are lifted (YOLO or unmeasured uncapped host).
    pub uncapped: bool,
    /// Total samples in the image (`width * height * channels`).
    pub total_samples: u64,
    /// Number of decoded samples retained for the JSON response.
    pub kept_samples: usize,
    /// Estimated working memory in bytes for streaming decode + sample report.
    pub required_bytes: u64,
}

impl ProbeBudget {
    /// Plan a streaming probe under the active R16 resource mode and memory budget.
    pub fn plan(
        width: u32,
        height: u32,
        channels: u8,
        bpc: u8,
        headered: bool,
        rle: bool,
        file_size: u64,
        sample_limit: u64,
        resource_mode: Option<ResourceMode>,
        memory_budget_bytes: u64,
        yolo: bool,
    ) -> R<Self> {
        let (mode, effective_bytes, uncapped) = resolve_budget_ceiling(
            resolve_resource_mode(resource_mode, yolo),
            memory_budget_bytes,
        );

        let total_samples = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|area| area.checked_mul(u64::from(channels)))
            .ok_or("probe image dimensions overflow memory accounting")?;
        let kept_u64 = if sample_limit == 0 {
            total_samples
        } else {
            sample_limit.min(total_samples)
        };
        let kept_samples = usize::try_from(kept_u64)
            .map_err(|_| "probe sample count does not fit in memory")?;

        let row_bytes = u64::from(width).saturating_mul(u64::from(bpc));
        let decode_row_bytes = u64::from(width).saturating_mul(2);
        let scanline_io_bytes = if headered && rle {
            let table_bytes = u64::from(height)
                .checked_mul(u64::from(channels))
                .and_then(|entries| entries.checked_mul(8))
                .ok_or("probe RLE scanline table overflows memory accounting")?;
            // Raw offset + length tables (8 bytes/entry, kept in place without
            // duplicate starts/lengths vectors) plus one worst-case RLE scanline buffer.
            let max_rle_data = file_size
                .saturating_sub((HEADER_LEN as u64).saturating_add(table_bytes));
            let worst_rle_row = max_rle_scanline_bytes(width, usize::from(bpc))
                .unwrap_or(u64::MAX)
                .max(row_bytes.saturating_mul(2).saturating_add(4))
                .min(max_rle_data);
            table_bytes.saturating_add(worst_rle_row)
        } else if !headered && rle {
            file_size.min(16_384)
        } else {
            row_bytes
        };
        let samples_vec_bytes = kept_u64.saturating_mul(2);
        let samples_json_bytes = kept_u64.saturating_mul(size_of::<Value>() as u64);
        let required_bytes = scanline_io_bytes
            .saturating_add(decode_row_bytes)
            .saturating_add(samples_vec_bytes)
            .saturating_add(samples_json_bytes)
            .max(1);

        if !uncapped && required_bytes > effective_bytes {
            return Err(format!(
                "SGI probe ({width}x{height}, {channels} channel(s), sample_limit={sample_limit}) requires {required_bytes} bytes, exceeding the {effective_bytes}-byte memory budget in {} mode",
                mode.label()
            ));
        }

        Ok(ProbeBudget {
            mode,
            configured_bytes: memory_budget_bytes,
            effective_bytes,
            uncapped,
            total_samples,
            kept_samples,
            required_bytes,
        })
    }

    /// Re-verify against actual measured RLE scanline table + row buffer bytes.
    fn verify_rle_io_bytes(&self, actual_io_bytes: u64, width: u32) -> R<u64> {
        let decode_row_bytes = u64::from(width).saturating_mul(2);
        let kept_u64 = self.kept_samples as u64;
        let samples_bytes = kept_u64
            .saturating_mul(2)
            .saturating_add(kept_u64.saturating_mul(size_of::<Value>() as u64));
        let total = actual_io_bytes
            .saturating_add(decode_row_bytes)
            .saturating_add(samples_bytes)
            .max(1);
        if !self.uncapped && total > self.effective_bytes {
            return Err(format!(
                "SGI probe RLE scanline buffers require {total} bytes, exceeding the {}-byte memory budget in {} mode",
                self.effective_bytes,
                self.mode.label()
            ));
        }
        Ok(total)
    }
}

// ===========================================================================
// The standard Silicon Graphics Image File Format (SGI RGB)
// ===========================================================================

/// Standard 512-byte SGI header metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SgiHeader {
    storage: u8,
    bpc: u8,
    dimension: u16,
    width: u32,
    height: u32,
    channels: u8,
    pixmin: u32,
    pixmax: u32,
    image_name: String,
    colormap: u32,
}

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
#[cfg(test)]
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

/// The image name the header carries, truncated to fit the 80-byte NUL-terminated field.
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

/// Standard 512-byte big-endian SGI RGB header.
///
/// Layout per the Silicon Graphics Image File Format Specification:
/// - `0..2`: `MAGIC` = 474 (`0x01da`)
/// - `2`: `STORAGE` (`0` = VERBATIM, `1` = RLE)
/// - `3`: `BPC` (`1` = 8-bit, `2` = 16-bit)
/// - `4..6`: `DIMENSION` (`1`, `2`, or `3`)
/// - `6..8`: `XSIZE` (width)
/// - `8..10`: `YSIZE` (height)
/// - `10..12`: `ZSIZE` (channels)
/// - `12..16`: `PIXMIN`
/// - `16..20`: `PIXMAX`
/// - `20..24`: `DUMMY` (0)
/// - `24..104`: `IMAGENAME` (80-byte null-terminated string)
/// - `104..108`: `COLORMAP` (`0` = NORMAL)
/// - `108..512`: `DUMMY` (404 zero bytes)
fn write_header(
    width: u32,
    height: u32,
    channels: u8,
    bit_depth: u8,
    rle: bool,
    image_name: &str,
) -> Vec<u8> {
    let mut header = vec![0u8; HEADER_LEN];
    let bpc: u8 = if bit_depth == 16 { 2 } else { 1 };
    let dimension: u16 = if channels > 1 {
        3
    } else if height > 1 {
        2
    } else {
        1
    };
    put_u16(&mut header, 0, SGI_MAGIC);
    header[2] = if rle { STORAGE_RLE } else { STORAGE_VERBATIM };
    header[3] = bpc;
    put_u16(&mut header, 4, dimension);
    put_u16(&mut header, 6, width as u16);
    put_u16(&mut header, 8, height as u16);
    put_u16(&mut header, 10, u16::from(channels));
    put_u32(&mut header, 12, 0);
    put_u32(&mut header, 16, if bpc == 2 { 65_535 } else { 255 });
    let name = sanitize_name(image_name);
    header[NAME_OFFSET..NAME_OFFSET + name.len()].copy_from_slice(name.as_bytes());
    put_u32(&mut header, COLORMAP_OFFSET, 0);
    header
}

/// Parses a standard 512-byte SGI header from a buffer starting with `SGI_MAGIC`.
fn parse_header(bytes: &[u8], label: &str) -> R<SgiHeader> {
    if bytes.len() < HEADER_LEN {
        return Err(format!(
            "{label} carries the SGI magic number but ends before the 512-byte header does"
        ));
    }
    let magic = read_u16(bytes, 0)?;
    if magic != SGI_MAGIC {
        return Err(format!("{label} does not start with SGI magic 474"));
    }
    let storage = bytes[2];
    let bpc = bytes[3];
    let dimension = read_u16(bytes, 4)?;
    let raw_width = read_u16(bytes, 6)?;
    let raw_height = read_u16(bytes, 8)?;
    let raw_channels = read_u16(bytes, 10)?;
    let pixmin = read_u32(bytes, 12)?;
    let pixmax = read_u32(bytes, 16)?;
    let name_slice = &bytes[NAME_OFFSET..NAME_OFFSET + NAME_TABLE_LEN];
    let name_end = name_slice
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(NAME_TABLE_LEN);
    let image_name = String::from_utf8_lossy(&name_slice[..name_end]).into_owned();
    let colormap = read_u32(bytes, COLORMAP_OFFSET)?;

    if storage != STORAGE_VERBATIM && storage != STORAGE_RLE {
        return Err(format!(
            "{label} carries storage method {storage}; standard SGI supports 0 (verbatim) and 1 (rle)"
        ));
    }
    if bpc != 1 && bpc != 2 {
        return Err(format!(
            "{label} carries {bpc} bytes per channel; standard SGI supports 1 (8-bit) and 2 (16-bit)"
        ));
    }
    if !(1..=3).contains(&dimension) {
        return Err(format!(
            "{label} carries dimension {dimension}; standard SGI supports 1, 2, or 3"
        ));
    }
    if colormap != 0 {
        return Err(format!(
            "{label} carries colormap {colormap}; only NORMAL (0) RGB/grayscale SGI files are supported"
        ));
    }
    if raw_width == 0 {
        return Err(format!("{label} carries an empty width"));
    }
    let height = match dimension {
        1 => {
            if raw_height > 1 {
                return Err(format!(
                    "{label} declares dimension 1 with height {raw_height}"
                ));
            }
            1u32
        }
        _ => {
            if raw_height == 0 {
                return Err(format!("{label} carries an empty height"));
            }
            u32::from(raw_height)
        }
    };
    let channels_u16 = match dimension {
        1 | 2 => {
            if raw_channels > 1 {
                return Err(format!(
                    "{label} declares dimension {dimension} with {raw_channels} channels"
                ));
            }
            1u16
        }
        _ => raw_channels,
    };
    if channels_u16 == 0 || channels_u16 > 4 {
        return Err(format!(
            "{label} carries {channels_u16} channels; the operation reads one to four"
        ));
    }
    Ok(SgiHeader {
        storage,
        bpc,
        dimension,
        width: u32::from(raw_width),
        height,
        channels: channels_u16 as u8,
        pixmin,
        pixmax,
        image_name,
        colormap,
    })
}

/// Reads only the first 512 bytes of a file to inspect a standard SGI header
/// without loading pixel data into memory. Returns `Ok(None)` when the file
/// does not begin with SGI magic `474`.
fn read_sgi_header_only(path: &Path) -> R<Option<SgiHeader>> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = [0u8; HEADER_LEN];
    let mut read_total = 0usize;
    while read_total < HEADER_LEN {
        let n = file
            .read(&mut buf[read_total..])
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        read_total += n;
    }
    if read_total < 2 || u16::from_be_bytes([buf[0], buf[1]]) != SGI_MAGIC {
        return Ok(None);
    }
    parse_header(&buf[..read_total], &path.display().to_string()).map(Some)
}

#[inline]
fn samples_equal(row: &[u8], bpc: usize, a: usize, b: usize) -> bool {
    row[a * bpc..(a + 1) * bpc] == row[b * bpc..(b + 1) * bpc]
}

#[inline]
fn push_rle_control(out: &mut Vec<u8>, bpc: usize, ctrl: u8) {
    if bpc == 2 {
        out.extend_from_slice(&u16::from(ctrl).to_be_bytes());
    } else {
        out.push(ctrl);
    }
}

/// Encodes one scanline using standard SGI RLE packets (repeat: bit 7 clear;
/// literal: bit 7 set; count in low 7 bits `1..=127`; terminated by `0`).
fn rle_encode_scanline(row: &[u8], bpc: usize, out: &mut Vec<u8>) {
    let sample_count = row.len() / bpc;
    let mut index = 0usize;
    while index < sample_count {
        let mut run = 1usize;
        while run < MAX_RLE_COUNT
            && index + run < sample_count
            && samples_equal(row, bpc, index, index + run)
        {
            run += 1;
        }
        let next = index + run;
        let followed_by_repeat = next + 2 < sample_count
            && samples_equal(row, bpc, next, next + 1)
            && samples_equal(row, bpc, next, next + 2);
        if run >= 3 || (run == 2 && (next == sample_count || followed_by_repeat)) {
            // Repeat run: bit 7 = 0, low 7 bits = count (1..=127).
            push_rle_control(out, bpc, run as u8);
            out.extend_from_slice(&row[index * bpc..(index + 1) * bpc]);
            index += run;
        } else {
            // Literal run: bit 7 = 1, low 7 bits = count (1..=127).
            let mut lit = 1usize;
            while lit < MAX_RLE_COUNT && index + lit < sample_count {
                let pos = index + lit;
                if pos + 2 < sample_count
                    && samples_equal(row, bpc, pos, pos + 1)
                    && samples_equal(row, bpc, pos, pos + 2)
                {
                    break;
                }
                lit += 1;
            }
            push_rle_control(out, bpc, 0x80 | (lit as u8));
            out.extend_from_slice(&row[index * bpc..(index + lit) * bpc]);
            index += lit;
        }
    }
    // Standard SGI RLE scanline terminator (count == 0).
    push_rle_control(out, bpc, 0);
}

/// Decodes one standard SGI RLE scanline into a reusable buffer `out`,
/// returning the number of bytes consumed from `data`.
fn rle_decode_scanline_into(
    data: &[u8],
    bpc: usize,
    width: usize,
    out: &mut Vec<u16>,
) -> R<usize> {
    out.clear();
    let mut pos = 0usize;
    while pos < data.len() {
        let pixel = if bpc == 2 {
            if pos + 2 > data.len() {
                return Err("the run-length encoded scanline ends inside a control word".to_owned());
            }
            let value = u16::from_be_bytes([data[pos], data[pos + 1]]);
            pos += 2;
            value
        } else {
            let value = u16::from(data[pos]);
            pos += 1;
            value
        };
        let count = (pixel & 0x7f) as usize;
        if count == 0 {
            break;
        }
        if out.len() + count > width {
            return Err("the run-length encoded data overruns its row".to_owned());
        }
        if pixel & 0x80 != 0 {
            let need = count
                .checked_mul(bpc)
                .ok_or("the run-length literal byte count overflows")?;
            if pos + need > data.len() {
                return Err("the run-length encoded data ends inside a literal run".to_owned());
            }
            if bpc == 2 {
                for k in 0..count {
                    let at = pos + k * 2;
                    out.push(u16::from_be_bytes([data[at], data[at + 1]]));
                }
            } else {
                for k in 0..count {
                    out.push(u16::from(data[pos + k]) * 257);
                }
            }
            pos += need;
        } else {
            if pos + bpc > data.len() {
                return Err("the run-length encoded data ends inside a run".to_owned());
            }
            let sample = if bpc == 2 {
                u16::from_be_bytes([data[pos], data[pos + 1]])
            } else {
                u16::from(data[pos]) * 257
            };
            pos += bpc;
            out.resize(out.len() + count, sample);
        }
    }
    if out.len() != width {
        return Err(format!(
            "the run-length encoded scanline decoded {} samples for a row width of {width}",
            out.len()
        ));
    }
    Ok(pos)
}

/// Decodes one standard SGI RLE scanline, returning the expanded 16-bit samples
/// and the number of bytes consumed from `data`.
#[cfg(test)]
fn rle_decode_scanline(data: &[u8], bpc: usize, width: usize) -> R<(Vec<u16>, usize)> {
    let mut out = Vec::with_capacity(width);
    let pos = rle_decode_scanline_into(data, bpc, width, &mut out)?;
    Ok((out, pos))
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

#[inline]
fn pixel_channel_sample(
    pixels: &[Colour],
    alpha: Option<&[u16]>,
    pixel_index: usize,
    channel: u8,
    channels: u8,
    bit_depth: u8,
) -> u16 {
    let colour = &pixels[pixel_index];
    let raw = match (channels, channel) {
        (1, _) => luma(colour),
        (2, 0) => luma(colour),
        (2, _) => alpha
            .and_then(|plane| plane.get(pixel_index))
            .copied()
            .unwrap_or(65_535),
        (3, 0) => colour.r,
        (3, 1) => colour.g,
        (3, _) => colour.b,
        (_, 0) => colour.r,
        (_, 1) => colour.g,
        (_, 2) => colour.b,
        (_, _) => alpha
            .and_then(|plane| plane.get(pixel_index))
            .copied()
            .unwrap_or(65_535),
    };
    quantize(raw, bit_depth)
}

/// Encodes one picture into a complete standard SGI file (or headerless `.rgb`),
/// converting scanlines on the fly without allocating an intermediate full-frame sample buffer.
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
    let bpc = config.sample_size();
    let pixels = picture.pixels();
    let alpha = picture.alpha();

    if !config.rle {
        let payload_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|area| area.checked_mul(usize::from(channels)))
            .and_then(|samples| samples.checked_mul(bpc))
            .ok_or("the image data size overflows")?;
        let total_len = if headerless {
            payload_len
        } else {
            HEADER_LEN
                .checked_add(payload_len)
                .ok_or("the image data size overflows")?
        };
        let mut file = Vec::with_capacity(total_len);
        if !headerless {
            let header = write_header(width, height, channels, config.bit_depth, false, image_name);
            file.extend_from_slice(&header);
        }
        for plane in 0..channels {
            let source_plane = plane_at(plane, channels, config.orientation);
            for row_position in 0..height {
                let source_row = row_at(row_position, height, config.orientation);
                let row_offset = source_row as usize * width as usize;
                for column in 0..width {
                    let source_column = column_at(column, width, config.orientation) as usize;
                    let value = pixel_channel_sample(
                        pixels,
                        alpha,
                        row_offset + source_column,
                        source_plane,
                        channels,
                        config.bit_depth,
                    );
                    if bpc == 2 {
                        file.extend_from_slice(&value.to_be_bytes());
                    } else {
                        file.push((value >> 8) as u8);
                    }
                }
            }
        }
        return Ok(file);
    }

    let fill_row = |row: &mut Vec<u8>, source_plane: u8, source_row: u32| {
        row.clear();
        let row_offset = source_row as usize * width as usize;
        for column in 0..width {
            let source_column = column_at(column, width, config.orientation) as usize;
            let value = pixel_channel_sample(
                pixels,
                alpha,
                row_offset + source_column,
                source_plane,
                channels,
                config.bit_depth,
            );
            if bpc == 2 {
                row.extend_from_slice(&value.to_be_bytes());
            } else {
                row.push((value >> 8) as u8);
            }
        }
    };

    let tablen = (height as usize)
        .checked_mul(usize::from(channels))
        .ok_or("the RLE scanline table overflows")?;
    let max_row_bytes = usize::try_from(
        max_rle_scanline_bytes(width, bpc)
            .ok_or("the RLE scanline byte length overflows")?,
    )
    .map_err(|_| "the RLE scanline byte length does not fit in memory")?;
    let max_rle_payload = tablen
        .checked_mul(max_row_bytes)
        .ok_or("the RLE payload byte length overflows")?;
    let mut row = Vec::with_capacity(width as usize * bpc);

    if headerless {
        let mut data = Vec::with_capacity(max_rle_payload);
        for plane in 0..channels {
            let source_plane = plane_at(plane, channels, config.orientation);
            for row_position in 0..height {
                let source_row = row_at(row_position, height, config.orientation);
                fill_row(&mut row, source_plane, source_row);
                rle_encode_scanline(&row, bpc, &mut data);
            }
        }
        return Ok(data);
    }

    // Standard SGI RLE: 512-byte header + starttab (ysize*zsize u32 BE) +
    // lengthtab (ysize*zsize u32 BE) + RLE scanlines, written directly into a
    // single pre-allocated output buffer so `rle_data` and `file` never overlap.
    let starttab_bytes = tablen
        .checked_mul(4)
        .ok_or("the RLE table byte length overflows")?;
    let tables_bytes = starttab_bytes
        .checked_mul(2)
        .ok_or("the RLE table byte length overflows")?;
    let data_base = HEADER_LEN
        .checked_add(tables_bytes)
        .ok_or("the RLE data offset overflows")?;
    let file_cap = data_base
        .checked_add(max_rle_payload)
        .ok_or("the RLE file size overflows")?;

    let header = write_header(width, height, channels, config.bit_depth, true, image_name);
    let mut file = Vec::with_capacity(file_cap);
    file.extend_from_slice(&header);
    file.resize(data_base, 0);

    for plane in 0..channels {
        let source_plane = plane_at(plane, channels, config.orientation);
        for row_position in 0..height {
            let source_row = row_at(row_position, height, config.orientation);
            fill_row(&mut row, source_plane, source_row);
            let scanline_start = file.len();
            rle_encode_scanline(&row, bpc, &mut file);
            let scanline_len = file.len() - scanline_start;
            debug_assert!(scanline_len <= max_row_bytes);
            let file_offset = u32::try_from(scanline_start)
                .map_err(|_| "RLE scanline offset exceeds 32-bit SGI offset table")?;
            let length_u32 = u32::try_from(scanline_len)
                .map_err(|_| "RLE scanline length exceeds 32-bit SGI length table")?;
            let entry = usize::from(plane) * height as usize + row_position as usize;
            let start_pos = HEADER_LEN + entry * 4;
            let len_pos = HEADER_LEN + starttab_bytes + entry * 4;
            file[start_pos..start_pos + 4].copy_from_slice(&file_offset.to_be_bytes());
            file[len_pos..len_pos + 4].copy_from_slice(&length_u32.to_be_bytes());
        }
    }
    Ok(file)
}

/// The facts a decoded SGI file carries.
#[cfg(test)]
pub struct Decoded {
    /// Whether the file carries the standard 512-byte SGI header block.
    pub headered: bool,
    /// The width of the image in pixels (`XSIZE`).
    pub width: u32,
    /// The height of the image in pixels (`YSIZE`).
    pub height: u32,
    /// The number of channels the image carries (`ZSIZE`).
    pub channels: u8,
    /// Bytes per channel (`BPC`: 1 or 2).
    pub bpc: u8,
    /// The bits each sample carries (8 or 16).
    pub bit_depth: u8,
    /// Standard SGI dimension (`1`, `2`, or `3`).
    pub dimension: u16,
    /// The storage method byte (`0` = verbatim, `1` = rle).
    pub storage: u8,
    /// Minimum pixel value from the header (`PIXMIN`).
    pub pixmin: u32,
    /// Maximum pixel value from the header (`PIXMAX`).
    pub pixmax: u32,
    /// The image name the header records (`IMAGENAME`).
    pub image_name: String,
    /// The colormap code of the header (`COLORMAP`, `0` = NORMAL).
    pub colormap: u32,
    /// The uncompressed byte size of the image data (`width * height * channels * bpc`).
    pub imasize: u64,
    /// The encoded scanline byte count for RLE files (`0` for verbatim).
    pub datasize: u64,
    /// The byte offset where image scanline data begins (`512` verbatim, `512 + 8*Y*Z` RLE, `0` headerless).
    pub offset: u64,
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

/// Scatters one decoded planar scanline directly into an interleaved sample slice
/// (or prefix of length `out.len()`), eliminating any intermediate planar buffer.
#[inline]
fn scatter_scanline_into_samples(
    row_samples: &[u16],
    stored_plane: u8,
    stored_row: u32,
    width: u32,
    height: u32,
    channels: u8,
    orientation: u8,
    out: &mut [u16],
) {
    let dest_channel = usize::from(plane_at(stored_plane, channels, orientation));
    let dest_y = row_at(stored_row, height, orientation) as usize;
    let row_base = dest_y * width as usize;
    let ch_count = usize::from(channels);
    for (stored_x, &sample) in row_samples.iter().enumerate() {
        let dest_x = column_at(stored_x as u32, width, orientation) as usize;
        let idx = (row_base + dest_x) * ch_count + dest_channel;
        if idx < out.len() {
            out[idx] = sample;
        }
    }
}

/// Decodes one standard SGI RLE scanline directly from a `BufRead` stream into `out`.
fn rle_decode_scanline_reader<B: BufRead>(
    reader: &mut B,
    bpc: usize,
    width: usize,
    out: &mut Vec<u16>,
) -> R<()> {
    out.clear();
    let mut b1 = [0u8; 1];
    let mut b2 = [0u8; 2];
    loop {
        let pixel = if bpc == 2 {
            match reader.read(&mut b2[..1]) {
                Ok(0) => break,
                Ok(_) => {
                    reader
                        .read_exact(&mut b2[1..2])
                        .map_err(|_| "the run-length encoded scanline ends inside a control word".to_owned())?;
                    u16::from_be_bytes(b2)
                }
                Err(e) => return Err(format!("reading RLE scanline: {e}")),
            }
        } else {
            match reader.read(&mut b1) {
                Ok(0) => break,
                Ok(_) => u16::from(b1[0]),
                Err(e) => return Err(format!("reading RLE scanline: {e}")),
            }
        };
        let count = (pixel & 0x7f) as usize;
        if count == 0 {
            break;
        }
        if out.len() + count > width {
            return Err("the run-length encoded data overruns its row".to_owned());
        }
        if pixel & 0x80 != 0 {
            if bpc == 2 {
                for _ in 0..count {
                    reader
                        .read_exact(&mut b2)
                        .map_err(|_| "the run-length encoded data ends inside a literal run".to_owned())?;
                    out.push(u16::from_be_bytes(b2));
                }
            } else {
                for _ in 0..count {
                    reader
                        .read_exact(&mut b1)
                        .map_err(|_| "the run-length encoded data ends inside a literal run".to_owned())?;
                    out.push(u16::from(b1[0]) * 257);
                }
            }
        } else {
            let sample = if bpc == 2 {
                reader
                    .read_exact(&mut b2)
                    .map_err(|_| "the run-length encoded data ends inside a run".to_owned())?;
                u16::from_be_bytes(b2)
            } else {
                reader
                    .read_exact(&mut b1)
                    .map_err(|_| "the run-length encoded data ends inside a run".to_owned())?;
                u16::from(b1[0]) * 257
            };
            out.resize(out.len() + count, sample);
        }
    }
    if out.len() != width {
        return Err(format!(
            "the run-length encoded scanline decoded {} samples for a row width of {width}",
            out.len()
        ));
    }
    Ok(())
}

/// Decodes contiguous verbatim or headerless-RLE planar scanlines directly into
/// interleaved pixel order without allocating a duplicate planar buffer.
#[cfg(test)]
fn decode_contiguous_samples(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    bpc: usize,
    rle: bool,
    orientation: u8,
) -> R<Vec<u16>> {
    let row_samples = width as usize;
    let total_samples = (width as usize)
        .checked_mul(height as usize)
        .and_then(|area| area.checked_mul(usize::from(channels)))
        .ok_or("the image is larger than memory can index")?;
    let mut samples = vec![0u16; total_samples];
    let mut row_buf = Vec::with_capacity(row_samples);
    let mut position = 0usize;
    for plane in 0..channels {
        for row in 0..height {
            if rle {
                let (decoded_row, consumed) =
                    rle_decode_scanline(&data[position..], bpc, row_samples)?;
                scatter_scanline_into_samples(
                    &decoded_row,
                    plane,
                    row,
                    width,
                    height,
                    channels,
                    orientation,
                    &mut samples,
                );
                position += consumed;
            } else {
                let row_bytes = row_samples
                    .checked_mul(bpc)
                    .ok_or("the row byte size overflows")?;
                let end = position
                    .checked_add(row_bytes)
                    .ok_or("the image data offset overflows")?;
                if end > data.len() {
                    return Err("the image data ends inside a row".to_owned());
                }
                let slice = &data[position..end];
                row_buf.clear();
                if bpc == 2 {
                    for chunk in slice.chunks_exact(2) {
                        row_buf.push(u16::from_be_bytes([chunk[0], chunk[1]]));
                    }
                } else {
                    for &byte in slice {
                        row_buf.push(u16::from(byte) * 257);
                    }
                }
                scatter_scanline_into_samples(
                    &row_buf,
                    plane,
                    row,
                    width,
                    height,
                    channels,
                    orientation,
                    &mut samples,
                );
                position = end;
            }
        }
    }
    if rle && position != data.len() {
        return Err(format!(
            "the run-length encoded data holds {} bytes past the last row",
            data.len() - position
        ));
    }
    Ok(samples)
}

/// Decodes standard headered SGI RLE using the scanline offset and length tables
/// directly into interleaved pixel order without allocating a duplicate planar buffer.
/// Supports deduplicated/shared scanline offsets produced by external SGI writers.
#[cfg(test)]
fn decode_rle_table_samples(
    bytes: &[u8],
    header: &SgiHeader,
    orientation: u8,
    label: &str,
) -> R<(Vec<u16>, u64, u64)> {
    let tablen = (header.height as usize)
        .checked_mul(usize::from(header.channels))
        .ok_or("the RLE scanline table overflows")?;
    let table_bytes = tablen
        .checked_mul(4)
        .ok_or("the RLE scanline table byte size overflows")?;
    let length_table_offset = HEADER_LEN
        .checked_add(table_bytes)
        .ok_or("the RLE length table offset overflows")?;
    let data_base = length_table_offset
        .checked_add(table_bytes)
        .ok_or("the RLE scanline data offset overflows")?;
    if data_base > bytes.len() {
        return Err(format!(
            "{label} ends inside its RLE scanline offset and length tables"
        ));
    }
    let total_samples = (header.width as usize)
        .checked_mul(header.height as usize)
        .and_then(|area| area.checked_mul(usize::from(header.channels)))
        .ok_or("the image is larger than memory can index")?;
    let mut samples = vec![0u16; total_samples];
    let bpc = usize::from(header.bpc);
    let mut min_offset = u64::MAX;

    for plane in 0..header.channels {
        for row in 0..header.height {
            let entry = usize::from(plane) * header.height as usize + row as usize;
            let start = read_u32(bytes, HEADER_LEN + entry * 4)? as usize;
            let len = read_u32(bytes, length_table_offset + entry * 4)? as usize;
            if start < data_base {
                return Err(format!(
                    "{label} RLE scanline entry {entry} points inside the header or tables (offset {start})"
                ));
            }
            let end = start
                .checked_add(len)
                .ok_or("the RLE scanline range overflows")?;
            if end > bytes.len() {
                return Err(format!(
                    "{label} RLE scanline entry {entry} (offset {start}, length {len}) reaches past the file end"
                ));
            }
            min_offset = min_offset.min(start as u64);
            let (decoded_row, _) =
                rle_decode_scanline(&bytes[start..end], bpc, header.width as usize)?;
            scatter_scanline_into_samples(
                &decoded_row,
                plane,
                row,
                header.width,
                header.height,
                header.channels,
                orientation,
                &mut samples,
            );
        }
    }
    let effective_offset = if min_offset == u64::MAX {
        data_base as u64
    } else {
        min_offset
    };
    let datasize = bytes.len().saturating_sub(data_base) as u64;
    Ok((samples, effective_offset, datasize))
}

/// Header and layout metadata inspected from disk in O(1) memory before streaming pixel data.
struct SgiFileMeta {
    headered: bool,
    width: u32,
    height: u32,
    channels: u8,
    bpc: u8,
    bit_depth: u8,
    dimension: u16,
    storage: u8,
    pixmin: u32,
    pixmax: u32,
    image_name: String,
    colormap: u32,
    imasize: u64,
    orientation: u8,
    file_size: u64,
}

/// Inspects an SGI (or headerless `.rgb`) file's metadata without loading its pixel payload.
fn inspect_sgi_file(path: &Path, hints: &ProbeHints, label: &str) -> R<SgiFileMeta> {
    let file_size = fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    if let Some(header) = read_sgi_header_only(path)? {
        let bit_depth = header.bpc * 8;
        let orientation = hints.orientation.unwrap_or(DEFAULT_ORIENTATION);
        let imasize = u64::from(header.width)
            .checked_mul(u64::from(header.height))
            .and_then(|area| area.checked_mul(u64::from(header.channels)))
            .and_then(|samples| samples.checked_mul(u64::from(header.bpc)))
            .ok_or("the image data size overflows")?;
        if header.storage == STORAGE_VERBATIM {
            let payload_len = file_size.saturating_sub(HEADER_LEN as u64);
            if payload_len < imasize {
                return Err(format!(
                    "{label} needs {imasize} image bytes after the header but holds {payload_len}"
                ));
            }
        }
        Ok(SgiFileMeta {
            headered: true,
            width: header.width,
            height: header.height,
            channels: header.channels,
            bpc: header.bpc,
            bit_depth,
            dimension: header.dimension,
            storage: header.storage,
            pixmin: header.pixmin,
            pixmax: header.pixmax,
            image_name: header.image_name,
            colormap: header.colormap,
            imasize,
            orientation,
            file_size,
        })
    } else {
        let width = hints.width.ok_or_else(|| {
            format!("{label} carries no header; the probe needs the width it stores")
        })?;
        let height = hints.height.ok_or_else(|| {
            format!("{label} carries no header; the probe needs the height it stores")
        })?;
        if width == 0 || height == 0 {
            return Err(format!("{label} carries an empty picture"));
        }
        let channels = hints.channels.unwrap_or(DEFAULT_CHANNELS);
        let bit_depth = hints.bit_depth.unwrap_or(DEFAULT_BIT_DEPTH);
        let bpc: u8 = if bit_depth == 16 { 2 } else { 1 };
        let rle = hints.rle.unwrap_or(false);
        let orientation = hints.orientation.unwrap_or(DEFAULT_ORIENTATION);
        let imasize = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|area| area.checked_mul(u64::from(channels)))
            .and_then(|samples| samples.checked_mul(u64::from(bpc)))
            .ok_or("the image data size overflows")?;
        if !rle && imasize != file_size {
            return Err(format!(
                "{label} holds {file_size} bytes; a headerless {width}x{height} {channels}-channel {bit_depth}-bit picture holds {imasize}"
            ));
        }
        let dimension: u16 = if channels > 1 {
            3
        } else if height > 1 {
            2
        } else {
            1
        };
        Ok(SgiFileMeta {
            headered: false,
            width,
            height,
            channels,
            bpc,
            bit_depth,
            dimension,
            storage: if rle { STORAGE_RLE } else { STORAGE_VERBATIM },
            pixmin: 0,
            pixmax: if bpc == 2 { 65_535 } else { 255 },
            image_name: String::new(),
            colormap: 0,
            imasize,
            orientation,
            file_size,
        })
    }
}

/// Streams an SGI file's scanlines from disk one row at a time without loading
/// the full file into memory. Calls `on_scanline(stored_plane, stored_row, samples)`
/// for every scanline and returns `(offset, datasize, peak_io_bytes)`.
fn stream_sgi_scanlines(
    file: &mut File,
    meta: &SgiFileMeta,
    label: &str,
    probe_budget: Option<&ProbeBudget>,
    mut on_scanline: impl FnMut(u8, u32, &[u16]),
) -> R<(u64, u64, u64)> {
    let bpc = usize::from(meta.bpc);
    let width = meta.width as usize;

    if meta.headered && meta.storage == STORAGE_RLE {
        let tablen = (meta.height as usize)
            .checked_mul(usize::from(meta.channels))
            .ok_or("the RLE scanline table overflows")?;
        let table_bytes = tablen
            .checked_mul(4)
            .ok_or("the RLE scanline table byte size overflows")?;
        let raw_tables_len = table_bytes
            .checked_mul(2)
            .ok_or("the RLE scanline table byte size overflows")?;
        let data_base = HEADER_LEN
            .checked_add(raw_tables_len)
            .ok_or("the RLE scanline data offset overflows")?;
        if (data_base as u64) > meta.file_size {
            return Err(format!(
                "{label} ends inside its RLE scanline offset and length tables"
            ));
        }

        // Verify the table allocation against the active probe budget BEFORE
        // allocating `raw_tables`. Keeping only `raw_tables` (8 bytes/entry)
        // in memory avoids allocating duplicate `starts`/`lengths` vectors
        // (which would triple peak table memory to 24 bytes/entry).
        let raw_tables_bytes = raw_tables_len as u64;
        if let Some(budget) = probe_budget {
            budget.verify_rle_io_bytes(raw_tables_bytes, meta.width)?;
        }

        file.seek(SeekFrom::Start(HEADER_LEN as u64))
            .map_err(|e| format!("{label}: {e}"))?;
        let mut raw_tables = vec![0u8; raw_tables_len];
        file.read_exact(&mut raw_tables)
            .map_err(|e| format!("{label}: {e}"))?;

        let mut min_offset = u64::MAX;
        let mut max_row_len = 0usize;
        for entry in 0..tablen {
            let start = read_u32(&raw_tables, entry * 4)? as u64;
            let len = read_u32(&raw_tables, table_bytes + entry * 4)? as u64;
            if start < data_base as u64 {
                return Err(format!(
                    "{label} RLE scanline entry {entry} points inside the header or tables (offset {start})"
                ));
            }
            let end = start
                .checked_add(len)
                .ok_or("the RLE scanline range overflows")?;
            if end > meta.file_size {
                return Err(format!(
                    "{label} RLE scanline entry {entry} (offset {start}, length {len}) reaches past the file end"
                ));
            }
            let len_usize = usize::try_from(len)
                .map_err(|_| "the RLE scanline length does not fit in memory")?;
            min_offset = min_offset.min(start);
            max_row_len = max_row_len.max(len_usize);
        }

        // Verify the true peak I/O allocation (`raw_tables` + `rle_buf`) BEFORE
        // allocating `rle_buf`.
        let io_bytes = raw_tables_bytes.saturating_add(max_row_len as u64);
        if let Some(budget) = probe_budget {
            budget.verify_rle_io_bytes(io_bytes, meta.width)?;
        }

        let mut rle_buf = Vec::with_capacity(max_row_len);
        let mut row_samples = Vec::with_capacity(width);
        let mut cursor = data_base as u64;
        for plane in 0..meta.channels {
            for row in 0..meta.height {
                let entry = usize::from(plane) * meta.height as usize + row as usize;
                let start = read_u32(&raw_tables, entry * 4)? as u64;
                let len = read_u32(&raw_tables, table_bytes + entry * 4)? as usize;
                if cursor != start {
                    file.seek(SeekFrom::Start(start))
                        .map_err(|e| format!("{label}: {e}"))?;
                    cursor = start;
                }
                rle_buf.resize(len, 0);
                file.read_exact(&mut rle_buf)
                    .map_err(|e| format!("{label}: {e}"))?;
                cursor = cursor.saturating_add(len as u64);
                rle_decode_scanline_into(&rle_buf, bpc, width, &mut row_samples)?;
                on_scanline(plane, row, &row_samples);
            }
        }
        let effective_offset = if min_offset == u64::MAX {
            data_base as u64
        } else {
            min_offset
        };
        let datasize = meta.file_size.saturating_sub(data_base as u64);
        return Ok((effective_offset, datasize, io_bytes));
    }

    if !meta.headered && meta.storage == STORAGE_RLE {
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("{label}: {e}"))?;
        let buf_cap = meta.file_size.clamp(1, 16_384) as usize;
        let mut reader = BufReader::with_capacity(buf_cap, file);
        let mut row_samples = Vec::with_capacity(width);
        for plane in 0..meta.channels {
            for row in 0..meta.height {
                rle_decode_scanline_reader(&mut reader, bpc, width, &mut row_samples)?;
                on_scanline(plane, row, &row_samples);
            }
        }
        let mut trailing = 0u64;
        let mut sink = [0u8; 4096];
        loop {
            let n = reader
                .read(&mut sink)
                .map_err(|e| format!("{label}: {e}"))?;
            if n == 0 {
                break;
            }
            trailing = trailing.saturating_add(n as u64);
        }
        if trailing > 0 {
            return Err(format!(
                "the run-length encoded data holds {trailing} bytes past the last row"
            ));
        }
        return Ok((0, meta.file_size, buf_cap as u64));
    }

    // Headered or headerless verbatim: stream one scanline at a time.
    let start_offset = if meta.headered { HEADER_LEN as u64 } else { 0u64 };
    file.seek(SeekFrom::Start(start_offset))
        .map_err(|e| format!("{label}: {e}"))?;
    let row_bytes = width
        .checked_mul(bpc)
        .ok_or("the row byte size overflows")?;
    let mut raw_row = vec![0u8; row_bytes];
    let mut row_samples = Vec::with_capacity(width);
    for plane in 0..meta.channels {
        for row in 0..meta.height {
            file.read_exact(&mut raw_row)
                .map_err(|_| "the image data ends inside a row".to_owned())?;
            row_samples.clear();
            if bpc == 2 {
                for chunk in raw_row.chunks_exact(2) {
                    row_samples.push(u16::from_be_bytes([chunk[0], chunk[1]]));
                }
            } else {
                for &byte in &raw_row {
                    row_samples.push(u16::from(byte) * 257);
                }
            }
            on_scanline(plane, row, &row_samples);
        }
    }
    Ok((start_offset, 0, row_bytes as u64))
}

/// Streams an SGI file directly from disk into a `Picture` without allocating
/// whole-file raw byte buffers or intermediate planar/interleaved sample buffers.
fn decode_sgi_file_to_picture(path: &Path, hints: &ProbeHints, need_alpha: bool) -> R<Picture> {
    let label = path.display().to_string();
    let meta = inspect_sgi_file(path, hints, &label)?;
    let pixels_count = (meta.width as usize)
        .checked_mul(meta.height as usize)
        .ok_or("the picture is larger than memory can index")?;
    let mut pixels = vec![Colour::new(0, 0, 0); pixels_count];
    let mut alpha = if need_alpha && (meta.channels == 2 || meta.channels == 4) {
        Some(vec![65_535u16; pixels_count])
    } else {
        None
    };
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    stream_sgi_scanlines(
        &mut file,
        &meta,
        &label,
        None,
        |stored_plane, stored_row, row_samples| {
            let dest_channel = plane_at(stored_plane, meta.channels, meta.orientation);
            let dest_y = row_at(stored_row, meta.height, meta.orientation) as usize;
            let row_base = dest_y * meta.width as usize;
            for (stored_x, &sample) in row_samples.iter().enumerate() {
                let dest_x = column_at(stored_x as u32, meta.width, meta.orientation) as usize;
                let idx = row_base + dest_x;
                match (meta.channels, dest_channel) {
                    (1, _) => pixels[idx] = Colour::new(sample, sample, sample),
                    (2, 0) => pixels[idx] = Colour::new(sample, sample, sample),
                    (2, _) => {
                        if let Some(plane) = alpha.as_mut() {
                            plane[idx] = sample;
                        }
                    }
                    (3, 0) | (_, 0) => pixels[idx].r = sample,
                    (3, 1) | (_, 1) => pixels[idx].g = sample,
                    (3, _) | (_, 2) => pixels[idx].b = sample,
                    (_, _) => {
                        if let Some(plane) = alpha.as_mut() {
                            plane[idx] = sample;
                        }
                    }
                }
            }
        },
    )?;
    Picture::with_alpha(meta.width, meta.height, pixels, alpha).map_err(|e| e.to_string())
}

/// Computes the FNV-1a checksum of a file by streaming in 16 KiB stack chunks.
fn checksum_file(file: &mut File, label: &str) -> R<String> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("{label}: {e}"))?;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut buf = [0u8; 16_384];
    loop {
        let n = file.read(&mut buf).map_err(|e| format!("{label}: {e}"))?;
        if n == 0 {
            break;
        }
        for &byte in &buf[..n] {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    Ok(format!("{hash:016x}"))
}

/// Decodes SGI bytes in memory (either a standard 512-byte headered SGI file
/// or a headerless `.rgb` payload).
#[cfg(test)]
fn decode_bytes_with_label(bytes: &[u8], hints: &ProbeHints, label: &str) -> R<Decoded> {
    let headered = bytes.len() >= 2 && u16::from_be_bytes([bytes[0], bytes[1]]) == SGI_MAGIC;
    if headered {
        let header = parse_header(bytes, label)?;
        let bit_depth = header.bpc * 8;
        let orientation = hints.orientation.unwrap_or(DEFAULT_ORIENTATION);
        let imasize = u64::from(header.width)
            .checked_mul(u64::from(header.height))
            .and_then(|area| area.checked_mul(u64::from(header.channels)))
            .and_then(|samples| samples.checked_mul(u64::from(header.bpc)))
            .ok_or("the image data size overflows")?;

        let (samples, offset, datasize) = if header.storage == STORAGE_RLE {
            decode_rle_table_samples(bytes, &header, orientation, label)?
        } else {
            let payload = &bytes[HEADER_LEN..];
            if (payload.len() as u64) < imasize {
                return Err(format!(
                    "{label} needs {imasize} image bytes after the header but holds {}",
                    payload.len()
                ));
            }
            let samples = decode_contiguous_samples(
                &payload[..imasize as usize],
                header.width,
                header.height,
                header.channels,
                usize::from(header.bpc),
                false,
                orientation,
            )?;
            (samples, HEADER_LEN as u64, 0u64)
        };
        Ok(Decoded {
            headered: true,
            width: header.width,
            height: header.height,
            channels: header.channels,
            bpc: header.bpc,
            bit_depth,
            dimension: header.dimension,
            storage: header.storage,
            pixmin: header.pixmin,
            pixmax: header.pixmax,
            image_name: header.image_name,
            colormap: header.colormap,
            imasize,
            datasize,
            offset,
            orientation,
            samples,
        })
    } else {
        let width = hints.width.ok_or_else(|| {
            format!("{label} carries no header; the probe needs the width it stores")
        })?;
        let height = hints.height.ok_or_else(|| {
            format!("{label} carries no header; the probe needs the height it stores")
        })?;
        if width == 0 || height == 0 {
            return Err(format!("{label} carries an empty picture"));
        }
        let channels = hints.channels.unwrap_or(DEFAULT_CHANNELS);
        let bit_depth = hints.bit_depth.unwrap_or(DEFAULT_BIT_DEPTH);
        let bpc: u8 = if bit_depth == 16 { 2 } else { 1 };
        let rle = hints.rle.unwrap_or(false);
        let orientation = hints.orientation.unwrap_or(DEFAULT_ORIENTATION);
        let imasize = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|area| area.checked_mul(u64::from(channels)))
            .and_then(|samples| samples.checked_mul(u64::from(bpc)))
            .ok_or("the image data size overflows")?;
        if !rle && imasize != bytes.len() as u64 {
            return Err(format!(
                "{label} holds {} bytes; a headerless {width}x{height} {channels}-channel {bit_depth}-bit picture holds {imasize}",
                bytes.len()
            ));
        }
        let samples = decode_contiguous_samples(
            bytes,
            width,
            height,
            channels,
            usize::from(bpc),
            rle,
            orientation,
        )?;
        let dimension: u16 = if channels > 1 {
            3
        } else if height > 1 {
            2
        } else {
            1
        };
        Ok(Decoded {
            headered: false,
            width,
            height,
            channels,
            bpc,
            bit_depth,
            dimension,
            storage: if rle { STORAGE_RLE } else { STORAGE_VERBATIM },
            pixmin: 0,
            pixmax: if bpc == 2 { 65_535 } else { 255 },
            image_name: String::new(),
            colormap: 0,
            imasize,
            datasize: if rle { bytes.len() as u64 } else { 0 },
            offset: 0,
            orientation,
            samples,
        })
    }
}

/// Byte footprint of a decoded `Picture`.
fn picture_resident_bytes(picture: &Picture) -> u64 {
    let pixels = (picture.pixels().len() as u64).saturating_mul(6);
    let alpha = picture
        .alpha()
        .map(|plane| (plane.len() as u64).saturating_mul(2))
        .unwrap_or(0);
    pixels.saturating_add(alpha)
}

// ===========================================================================
// Streaming sources (movie, folder, and timeline)
// ===========================================================================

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

fn is_sgi_extension(extension: &str) -> bool {
    matches!(extension, "sgi" | "rgb" | "rgba" | "bw")
}

/// Streaming folder source: indexes file paths under the active memory budget
/// and probes only target dimensions upfront, decoding one image at a time on
/// demand instead of holding the complete folder sequence in memory.
struct FolderStream {
    paths: Vec<PathBuf>,
    index_bytes: u64,
    target_width: u32,
    target_height: u32,
    reference: Option<(u32, u32)>,
    hints: ProbeHints,
    need_alpha: bool,
}

impl FolderStream {
    #[cfg(test)]
    fn open(folder: &Path, hints: &ProbeHints) -> R<Self> {
        Self::open_budgeted(folder, hints, true, None)
    }

    fn open_budgeted(
        folder: &Path,
        hints: &ProbeHints,
        need_alpha: bool,
        max_index_bytes: Option<u64>,
    ) -> R<Self> {
        let entries = fs::read_dir(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        let mut paths = Vec::new();
        let mut index_bytes = 0u64;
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
            if matches!(
                extension.as_str(),
                "sgi" | "rgb" | "rgba" | "bw" | "png" | "jpg" | "jpeg" | "bmp" | "ppm"
            ) {
                let entry_bytes = (size_of::<PathBuf>() as u64)
                    .saturating_add(path.as_os_str().len() as u64);
                index_bytes = index_bytes.saturating_add(entry_bytes);
                if let Some(limit) = max_index_bytes {
                    if index_bytes > limit {
                        return Err(format!(
                            "folder image index requires {index_bytes} bytes, exceeding the {limit}-byte memory budget"
                        ));
                    }
                }
                paths.push(path);
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(format!("{} holds no images to import", folder.display()));
        }

        // Probe reference dimensions for any headerless `.rgb` files without
        // retaining decoded frames in memory.
        let mut reference: Option<(u32, u32)> = None;
        for path in &paths {
            let extension = path
                .extension()
                .and_then(|extension| extension.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if is_sgi_extension(&extension) {
                if let Some(header) = read_sgi_header_only(path)? {
                    reference = Some((header.width, header.height));
                    break;
                }
            } else {
                if let Some(limit) = max_index_bytes {
                    let size = fs::metadata(path)
                        .map_err(|e| format!("{}: {e}", path.display()))?
                        .len();
                    if size.saturating_add(index_bytes) > limit {
                        return Err(format!(
                            "probing still image {} ({size} bytes) exceeds the {limit}-byte memory budget",
                            path.display()
                        ));
                    }
                }
                let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
                let picture = still_picture(path, &data)?;
                reference = Some((picture.width(), picture.height()));
                break;
            }
        }

        // Target dimensions follow the first image in sorted folder order.
        let first_path = &paths[0];
        let first_ext = first_path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let (target_width, target_height) = if is_sgi_extension(&first_ext) {
            if let Some(header) = read_sgi_header_only(first_path)? {
                (header.width, header.height)
            } else {
                let width = hints
                    .width
                    .or_else(|| reference.map(|(w, _)| w))
                    .ok_or_else(|| {
                        format!(
                            "{} carries no header; supply width to import headerless frames",
                            first_path.display()
                        )
                    })?;
                let height = hints
                    .height
                    .or_else(|| reference.map(|(_, h)| h))
                    .ok_or_else(|| {
                        format!(
                            "{} carries no header; supply height to import headerless frames",
                            first_path.display()
                        )
                    })?;
                (width, height)
            }
        } else {
            if let Some(limit) = max_index_bytes {
                let size = fs::metadata(first_path)
                    .map_err(|e| format!("{}: {e}", first_path.display()))?
                    .len();
                if size.saturating_add(index_bytes) > limit {
                    return Err(format!(
                        "probing still image {} ({size} bytes) exceeds the {limit}-byte memory budget",
                        first_path.display()
                    ));
                }
            }
            let data = fs::read(first_path).map_err(|e| format!("{}: {e}", first_path.display()))?;
            let picture = still_picture(first_path, &data)?;
            (picture.width(), picture.height())
        };

        Ok(FolderStream {
            paths,
            index_bytes,
            target_width,
            target_height,
            reference,
            hints: *hints,
            need_alpha,
        })
    }

    fn frame_count(&self) -> u64 {
        self.paths.len() as u64
    }

    fn index_bytes(&self) -> u64 {
        self.index_bytes
    }

    fn load_frame(&self, index: usize) -> R<(Picture, u64)> {
        let path = self
            .paths
            .get(index)
            .ok_or_else(|| format!("the folder holds no frame {index}"))?;
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut picture = if is_sgi_extension(&extension) {
            let mut file_hints = self.hints;
            if file_hints.width.is_none() {
                file_hints.width = self.reference.map(|(w, _)| w);
            }
            if file_hints.height.is_none() {
                file_hints.height = self.reference.map(|(_, h)| h);
            }
            decode_sgi_file_to_picture(path, &file_hints, self.need_alpha)?
        } else {
            let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            still_picture(path, &data)?
        };
        if (picture.width(), picture.height()) != (self.target_width, self.target_height) {
            picture = resize_picture(&picture, self.target_width, self.target_height)?;
        }
        Ok((picture, 0))
    }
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

struct ClipSpan {
    reel: String,
    source_start: usize,
    timeline_start: u64,
    count: u64,
}

/// Streaming timeline source: probes reel headers with zero pixel decoding,
/// validates clip ranges up front, and streams individual frames on demand
/// through an LRU-bounded pool of `PrecisionVideoReader`s sized to the active
/// R16 memory budget.
struct TimelineStream {
    spans: Vec<ClipSpan>,
    sources: BTreeMap<String, PathBuf>,
    reel_frame_counts: BTreeMap<String, usize>,
    index_bytes: u64,
    total_frames: u64,
    target_width: u32,
    target_height: u32,
    open_readers: BTreeMap<String, PrecisionVideoReader>,
    lru_reels: Vec<String>,
    max_open_readers: usize,
    reader_cache_frames: usize,
    clear_cache_after_frame: bool,
}

impl TimelineStream {
    fn open_budgeted(
        text: &str,
        rate: Rational,
        sources: &BTreeMap<String, PathBuf>,
        max_index_bytes: Option<u64>,
    ) -> R<Self> {
        let mut index_bytes = text.len() as u64;
        if let Some(limit) = max_index_bytes {
            if index_bytes > limit {
                return Err(format!(
                    "timeline document requires {index_bytes} bytes, exceeding the {limit}-byte memory budget"
                ));
            }
        }
        let timeline = read_timeline(text, rate)?;
        let mut reel_headers = BTreeMap::new();
        let mut reel_frame_counts = BTreeMap::new();
        for (reel, path) in sources {
            if !path.is_file() {
                return Err(format!(
                    "the reel {reel} draws from {} which is not a file",
                    path.display()
                ));
            }
            let header = probe_precision_header(path)?;
            index_bytes = index_bytes
                .saturating_add((size_of::<String>() + size_of::<PathBuf>()) as u64)
                .saturating_add(reel.len() as u64)
                .saturating_add(path.as_os_str().len() as u64);
            if let Some(limit) = max_index_bytes {
                if index_bytes > limit {
                    return Err(format!(
                        "timeline reel metadata requires {index_bytes} bytes, exceeding the {limit}-byte memory budget"
                    ));
                }
            }
            reel_frame_counts.insert(reel.clone(), header.frame_count);
            reel_headers.insert(reel.clone(), header);
        }

        let mut spans = Vec::new();
        let mut total_frames = 0u64;
        let mut target_size: Option<(u32, u32)> = None;

        for track in &timeline.tracks {
            if track.kind != TrackKind::Video {
                continue;
            }
            for clip in &track.clips {
                let header = reel_headers.get(&clip.reel).ok_or_else(|| {
                    format!(
                        "the timeline cuts the reel {} which was never supplied",
                        clip.reel
                    )
                })?;
                let start = position(clip.source_in, header.fps.0, header.fps.1)?;
                let end = position(clip.source_out, header.fps.0, header.fps.1)?;
                if start >= end {
                    return Err(format!("the clip of reel {} holds no frame", clip.reel));
                }
                if end > header.frame_count {
                    return Err(format!(
                        "the clip of reel {} reaches past the {} frames it holds",
                        clip.reel, header.frame_count
                    ));
                }
                if target_size.is_none() {
                    target_size = Some((header.width as u32, header.height as u32));
                }
                let count = (end - start) as u64;
                index_bytes = index_bytes
                    .saturating_add(size_of::<ClipSpan>() as u64)
                    .saturating_add(clip.reel.len() as u64);
                if let Some(limit) = max_index_bytes {
                    if index_bytes > limit {
                        return Err(format!(
                            "timeline clip index requires {index_bytes} bytes, exceeding the {limit}-byte memory budget"
                        ));
                    }
                }
                spans.push(ClipSpan {
                    reel: clip.reel.clone(),
                    source_start: start,
                    timeline_start: total_frames,
                    count,
                });
                total_frames = total_frames
                    .checked_add(count)
                    .ok_or("timeline frame count overflows")?;
            }
        }
        let (target_width, target_height) =
            target_size.ok_or_else(|| "the timeline cuts no pictures".to_owned())?;
        if total_frames == 0 {
            return Err("the timeline cuts no pictures".to_owned());
        }

        Ok(TimelineStream {
            spans,
            sources: sources.clone(),
            reel_frame_counts,
            index_bytes,
            total_frames,
            target_width,
            target_height,
            open_readers: BTreeMap::new(),
            lru_reels: Vec::new(),
            max_open_readers: 1,
            reader_cache_frames: 2,
            clear_cache_after_frame: false,
        })
    }

    fn max_reel_frames(&self) -> usize {
        self.reel_frame_counts.values().copied().max().unwrap_or(2)
    }

    fn index_bytes(&self) -> u64 {
        self.index_bytes
    }

    fn configure_budget(&mut self, budget: &StreamBudget) {
        self.reader_cache_frames = budget.reader_cache_frames;
        self.clear_cache_after_frame = budget.clear_reader_cache_after_frame;
        self.max_open_readers = budget.max_open_readers(self.sources.len());
    }

    fn load_frame(&mut self, position: u64) -> R<(Picture, u64)> {
        let span_index = self
            .spans
            .partition_point(|span| span.timeline_start + span.count <= position);
        let span = self
            .spans
            .get(span_index)
            .filter(|span| position >= span.timeline_start && position < span.timeline_start + span.count)
            .ok_or_else(|| format!("the timeline holds no frame {position}"))?;
        let reel = span.reel.clone();
        let source_index = span.source_start + (position - span.timeline_start) as usize;

        if !self.open_readers.contains_key(&reel) {
            while self.open_readers.len() >= self.max_open_readers {
                if let Some(evict) = self.lru_reels.first().cloned() {
                    self.lru_reels.remove(0);
                    self.open_readers.remove(&evict);
                } else {
                    break;
                }
            }
            let path = self
                .sources
                .get(&reel)
                .ok_or_else(|| format!("the timeline cuts the reel {reel} which was never supplied"))?;
            let reel_frames = self.reel_frame_counts.get(&reel).copied().unwrap_or(2);
            let cache_cap = self.reader_cache_frames.min(reel_frames.max(2)).max(2);
            let reader = PrecisionVideoReader::open(path, cache_cap)?;
            self.open_readers.insert(reel.clone(), reader);
        }

        self.lru_reels.retain(|name| name != &reel);
        self.lru_reels.push(reel.clone());

        let frame = {
            let reader = self
                .open_readers
                .get_mut(&reel)
                .ok_or_else(|| format!("reel reader {reel} unavailable"))?;
            let frame = reader.load_frame(source_index)?;
            if self.clear_cache_after_frame {
                reader.clear_cache();
            }
            frame
        };
        let cache_bytes: u64 = self
            .open_readers
            .values()
            .map(PrecisionVideoReader::cache_resident_bytes)
            .sum();
        let mut picture = precision_picture(frame);
        if (picture.width(), picture.height()) != (self.target_width, self.target_height) {
            picture = resize_picture(&picture, self.target_width, self.target_height)?;
        }
        Ok((picture, cache_bytes))
    }
}

// ===========================================================================
// The export
// ===========================================================================

/// The frame of a source that a frame of the sequence falls on.
fn source_frame_for(sequence: u64, sequence_rate: (u32, u32), source_rate: (u32, u32)) -> u64 {
    let numerator = u128::from(sequence) * u128::from(sequence_rate.1) * u128::from(source_rate.0);
    let denominator = u128::from(sequence_rate.0) * u128::from(source_rate.1);
    if denominator == 0 {
        return 0;
    }
    u64::try_from(numerator / denominator).unwrap_or(u64::MAX)
}

/// The number of frames of the sequence that a source of the given length
/// holds.
fn frames_in_source(source_frames: u64, source_rate: (u32, u32), sequence_rate: (u32, u32)) -> R<u64> {
    let numerator =
        u128::from(source_frames) * u128::from(source_rate.1) * u128::from(sequence_rate.0);
    let denominator = u128::from(source_rate.0) * u128::from(sequence_rate.1);
    if denominator == 0 {
        return Ok(0);
    }
    u64::try_from(numerator / denominator)
        .map_err(|_| "the resampled sequence frame count exceeds the supported 64-bit range".to_owned())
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

/// Number of frames written in `[first, last]` stepping by `config.frame_step` in O(1) memory.
fn selection_count(config: &SequenceConfig, first: u64, last: u64) -> u64 {
    let step = config.frame_step.max(1);
    ((last - first) / step).saturating_add(1)
}

/// Source timeline/sequence position for output frame `index` in `0..count`.
#[inline]
fn position_at(first: u64, step: u64, index: u64) -> u64 {
    first.saturating_add(index.saturating_mul(step.max(1)))
}

/// Whether a file name carries the data without a header.
fn headerless(name: &str) -> bool {
    Path::new(name)
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.eq_ignore_ascii_case("rgb"))
        .unwrap_or(false)
}

/// The file name one frame of the sequence carries, guaranteed to stay inside `output_dir`.
fn frame_file_name(config: &SequenceConfig, name: &str, number: u64, source_frame: u64) -> R<String> {
    validate_output_file_name(&config.name_pattern, "name_pattern")?;
    let width = usize::try_from(config.frame_digits)
        .map_err(|_| format!("frame_digits {} exceeds the system's address range", config.frame_digits))?;
    let mut out = config.name_pattern.replace("{name}", name);
    let frame_occurrences = out.matches("{frame}").count();
    if frame_occurrences > 0 {
        let digits = number.to_string();
        let expanded_len = digits.len().max(width);
        if expanded_len > 255 || frame_occurrences.saturating_mul(expanded_len) > 255 {
            return Err(format!(
                "frame_digits {} expands {{frame}} beyond the 255-byte file name limit",
                config.frame_digits
            ));
        }
        let formatted = format!("{number:0width$}");
        out = out.replace("{frame}", &formatted);
    }
    let source_frame_occurrences = out.matches("{source_frame}").count();
    if source_frame_occurrences > 0 {
        let digits = source_frame.to_string();
        let expanded_len = digits.len().max(width);
        if expanded_len > 255 || source_frame_occurrences.saturating_mul(expanded_len) > 255 {
            return Err(format!(
                "frame_digits {} expands {{source_frame}} beyond the 255-byte file name limit",
                config.frame_digits
            ));
        }
        let formatted = format!("{source_frame:0width$}");
        out = out.replace("{source_frame}", &formatted);
    }
    validate_output_file_name(&out, "expanded file name")?;
    if Path::new(&out).extension().is_none() {
        out.push_str(".sgi");
    }
    validate_output_file_name(&out, "output file name")?;
    if out.len() > 255 {
        return Err(format!(
            "the file name {out} is longer than a file system accepts"
        ));
    }
    Ok(out)
}

/// One frame on its way to a worker.
struct Job {
    index: u64,
    name: String,
    picture: Picture,
    picture_bytes: u64,
}

/// The outcome of writing the sequence.
struct Written {
    frames: u64,
    bytes: u64,
    /// Compact per-frame ledger `(output_index, bytes_written)` sorted by `output_index`.
    entries: Vec<(u64, u64)>,
    headerless: bool,
    first_source_frame: u64,
    last_source_frame: u64,
    peak_resident_bytes: u64,
}

fn record_peak(peak: &AtomicU64, candidate: u64) {
    let mut current = peak.load(Ordering::Relaxed);
    while candidate > current {
        match peak.compare_exchange_weak(current, candidate, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(observed) => current = observed,
        }
    }
}

/// RAII tracker that accounts for a worker's live working buffer in
/// `inflight_bytes` and updates `peak_resident` before encoding allocates.
struct InflightBytesGuard<'a> {
    inflight: &'a AtomicU64,
    cache_bytes: &'a AtomicU64,
    peak: &'a AtomicU64,
    planning_base: u64,
    reserved: u64,
}

impl<'a> InflightBytesGuard<'a> {
    fn acquire(
        inflight: &'a AtomicU64,
        cache_bytes: &'a AtomicU64,
        peak: &'a AtomicU64,
        planning_base: u64,
        bytes: u64,
    ) -> Self {
        let live = inflight.fetch_add(bytes, Ordering::Relaxed) + bytes;
        let cache = cache_bytes.load(Ordering::Relaxed);
        record_peak(
            peak,
            planning_base.saturating_add(live).saturating_add(cache),
        );
        Self {
            inflight,
            cache_bytes,
            peak,
            planning_base,
            reserved: bytes,
        }
    }

    fn resize(&mut self, new_bytes: u64) {
        if new_bytes > self.reserved {
            let delta = new_bytes - self.reserved;
            let live = self.inflight.fetch_add(delta, Ordering::Relaxed) + delta;
            let cache = self.cache_bytes.load(Ordering::Relaxed);
            record_peak(
                self.peak,
                self.planning_base.saturating_add(live).saturating_add(cache),
            );
        } else if new_bytes < self.reserved {
            let delta = self.reserved - new_bytes;
            self.inflight.fetch_sub(delta, Ordering::Relaxed);
        }
        self.reserved = new_bytes;
    }
}

impl Drop for InflightBytesGuard<'_> {
    fn drop(&mut self) {
        if self.reserved > 0 {
            self.inflight.fetch_sub(self.reserved, Ordering::Relaxed);
        }
    }
}

/// Validates output file containment, uniqueness across multi-frame exports,
/// and overwrite safety in O(1) memory before creating `output_dir` or touching disk.
fn validate_sequence_plan(
    output: &Path,
    config: &SequenceConfig,
    image_name: &str,
    first: u64,
    count: u64,
    source_frame_of: &dyn Fn(u64) -> u64,
) -> R<(bool, u64, u64)> {
    let step = config.frame_step.max(1);
    config
        .start_number
        .checked_add(count.saturating_sub(1))
        .ok_or("the sequence frame numbering overflows")?;

    let mut prev_name: Option<String> = None;
    let mut first_headerless = false;
    let mut first_source_frame = 0u64;
    let mut last_source_frame = 0u64;

    for index in 0..count {
        let position = position_at(first, step, index);
        let source_frame = source_frame_of(position);
        let number = config.start_number + index;
        let name = frame_file_name(config, image_name, number, source_frame)?;
        validate_output_file_name(&name, "output file name")?;
        let candidate = output.join(&name);
        if candidate.parent() != Some(output) {
            return Err(format!(
                "output file {name:?} escapes the selected output directory"
            ));
        }
        if prev_name.as_deref() == Some(name.as_str()) {
            return Err(format!(
                "multi-frame export ({count} frames) collides on output file {name:?}; include {{frame}} or {{source_frame}} in name_pattern so every frame writes a distinct file"
            ));
        }
        if !config.overwrite {
            match fs::symlink_metadata(&candidate) {
                Ok(_) => return Err(format!(
                    "{name} is already there; the export refuses to write over it"
                )),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("checking {}: {e}", candidate.display())),
            }
        }
        if index == 0 {
            first_headerless = headerless(&name);
            first_source_frame = source_frame;
        }
        last_source_frame = source_frame;
        prev_name = Some(name);
    }
    Ok((first_headerless, first_source_frame, last_source_frame))
}

/// Never open an existing output for writing. Exclusive creation protects
/// new frames even if a link appears after planning. For replacement, rename
/// a completed sibling over the directory entry without following its target.
fn write_frame(path: &Path, bytes: &[u8], overwrite: bool) -> std::io::Result<()> {
    if !overwrite {
        return File::create_new(path)?.write_all(bytes);
    }

    static NEXT_STAGE: AtomicU64 = AtomicU64::new(0);
    let (stage, mut file) = loop {
        let id = NEXT_STAGE.fetch_add(1, Ordering::Relaxed);
        let stage = path.with_file_name(format!(".sgi-{}-{id}.tmp", std::process::id()));
        if stage == path {
            continue;
        }
        match File::create_new(&stage) {
            Ok(file) => break (stage, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let result = file.write_all(bytes);
    drop(file);
    let result = result.and_then(|()| fs::rename(&stage, path));
    if result.is_err() {
        let _ = fs::remove_file(stage);
    }
    result
}

/// Writes the frames of the sequence into the output folder.
///
/// Frames stream one at a time through a bounded channel sized by `budget`,
/// without materializing `positions`, `names`, or `source_frames` vectors,
/// keeping resident memory within the active R16 policy across Standard,
/// Performance, and YOLO modes.
#[allow(clippy::too_many_arguments)]
fn write_sequence(
    output: &Path,
    config: &SequenceConfig,
    budget: &StreamBudget,
    image_name: &str,
    first: u64,
    count: u64,
    source_frame_of: &dyn Fn(u64) -> u64,
    mut load: impl FnMut(u64) -> R<(Picture, u64)>,
) -> R<Written> {
    let step = config.frame_step.max(1);
    let (first_headerless, first_source_frame, last_source_frame) =
        validate_sequence_plan(output, config, image_name, first, count, source_frame_of)?;

    // Reserve the active working set + planning metadata in the process-wide
    // R16 residency ledger when operating at or below the global resource mode;
    // YOLO lifts caps.
    let global_mode = shared_config().mode;
    let skip_global_cap = budget.uncapped || budget.mode.rank() > global_mode.rank();
    let _lease = BudgetLease::reserve(
        "sgi_rgb_sequence",
        budget.pipeline_reservation_bytes(),
        skip_global_cap,
    )?;

    fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;

    let (sender, receiver) = mpsc::sync_channel::<Job>(budget.queue_capacity);
    let receiver = Arc::new(Mutex::new(receiver));
    let (released, available) = mpsc::channel();
    let slots = budget.pipeline_slots as u64;
    let failed = AtomicBool::new(false);
    let written: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::with_capacity(
        usize::try_from(count).unwrap_or(0),
    ));
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let failure = &failure;
    let inflight_bytes = AtomicU64::new(0);
    let latest_cache_bytes = AtomicU64::new(0);
    let peak_resident = AtomicU64::new(budget.planning_bytes);
    let planning_base = budget.planning_bytes;

    thread::scope(|scope| -> R<()> {
        for _ in 0..budget.workers {
            let receiver = Arc::clone(&receiver);
            let released = released.clone();
            let failed = &failed;
            let written = &written;
            let inflight_bytes = &inflight_bytes;
            let latest_cache_bytes = &latest_cache_bytes;
            let peak_resident = &peak_resident;
            let worker = move || loop {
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
                let picture_bytes = job.picture_bytes;
                let result = (|| -> R<u64> {
                    let path = output.join(&job.name);
                    if path.parent() != Some(output) {
                        return Err(format!(
                            "output file {:?} escapes the selected output directory",
                            job.name
                        ));
                    }
                    let is_headerless = headerless(&job.name);
                    let working_bytes = encode_frame_peak_bytes(
                        job.picture.width(),
                        job.picture.height(),
                        config,
                        is_headerless,
                    )?;
                    let mut encode_guard = InflightBytesGuard::acquire(
                        inflight_bytes,
                        latest_cache_bytes,
                        peak_resident,
                        planning_base,
                        working_bytes,
                    );
                    let bytes =
                        encode_frame(&job.picture, config, image_name, is_headerless)?;
                    // Any temporary scanline row buffer has dropped; track the exact
                    // resident capacity of `bytes` while writing to disk.
                    encode_guard.resize(bytes.capacity() as u64);
                    let encoded_len = bytes.len() as u64;
                    let write_res = write_frame(&path, &bytes, config.overwrite)
                        .map_err(|e| format!("writing {}: {e}", job.name));
                    drop(bytes);
                    drop(encode_guard);
                    write_res?;
                    Ok(encoded_len)
                })();
                drop(job.picture);
                inflight_bytes.fetch_sub(picture_bytes, Ordering::Relaxed);
                match result {
                    Ok(bytes) => {
                        let mut list = written.lock().expect("the written list is not poisoned");
                        list.push((job.index, bytes));
                    }
                    Err(error) => {
                        failed.store(true, Ordering::Relaxed);
                        let mut guard = failure.lock().expect("the failure is not poisoned");
                        if guard.is_none() {
                            *guard = Some(error);
                        }
                    }
                }
                if count > slots {
                    let _ = released.send(());
                }
            };
            thread::Builder::new()
                .spawn_scoped(scope, worker)
                .map_err(|e| format!("starting an SGI export worker: {e}"))?;
        }
        // A blocked producer must wake up when the last writer fails.
        drop(receiver);
        drop(released);
        for index in 0..count {
            // Reserve the slot before decoding the next picture. If all
            // writers fail, dropping their senders also wakes this waiter.
            if index >= slots && available.recv().is_err() {
                break;
            }
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let position = position_at(first, step, index);
            let source_frame = source_frame_of(position);
            let number = config.start_number + index;
            let name = match frame_file_name(config, image_name, number, source_frame) {
                Ok(name) => name,
                Err(error) => {
                    failed.store(true, Ordering::Relaxed);
                    let mut guard = failure.lock().expect("the failure is not poisoned");
                    if guard.is_none() {
                        *guard = Some(error);
                    }
                    break;
                }
            };
            let (picture, cache_bytes) = match load(position) {
                Ok(loaded) => loaded,
                Err(error) => {
                    failed.store(true, Ordering::Relaxed);
                    let mut guard = failure.lock().expect("the failure is not poisoned");
                    if guard.is_none() {
                        *guard = Some(error);
                    }
                    break;
                }
            };
            latest_cache_bytes.store(cache_bytes, Ordering::Relaxed);
            let picture_bytes = picture_resident_bytes(&picture);
            let live = inflight_bytes.fetch_add(picture_bytes, Ordering::Relaxed) + picture_bytes;
            record_peak(
                &peak_resident,
                planning_base.saturating_add(live).saturating_add(cache_bytes),
            );
            let job = Job {
                index,
                name,
                picture,
                picture_bytes,
            };
            if sender.send(job).is_err() {
                inflight_bytes.fetch_sub(picture_bytes, Ordering::Relaxed);
                break;
            }
        }
        drop(sender);
        Ok(())
    })?;
    if let Some(error) = failure.lock().expect("the failure is not poisoned").take() {
        return Err(error);
    }
    let mut entries = std::mem::take(&mut *written.lock().expect("the written list is not poisoned"));
    entries.sort_by_key(|(index, _)| *index);
    if entries.is_empty() {
        return Err("no frame was written".to_owned());
    }
    let bytes = entries.iter().map(|(_, bytes)| *bytes).sum();
    Ok(Written {
        frames: entries.len() as u64,
        bytes,
        entries,
        headerless: first_headerless,
        first_source_frame,
        last_source_frame,
        peak_resident_bytes: peak_resident.load(Ordering::Relaxed),
    })
}

fn path_display(output: &Path, name: &str) -> String {
    output.join(name).to_string_lossy().into_owned()
}

/// Writes the frames of a source into the output folder and reports them.
#[allow(clippy::too_many_arguments)]
fn export_frames(
    config: &SequenceConfig,
    budget: &StreamBudget,
    source: &str,
    output: &Path,
    width: u32,
    height: u32,
    available: u64,
    image_name: &str,
    source_frame_of: &dyn Fn(u64) -> u64,
    load: impl FnMut(u64) -> R<(Picture, u64)>,
) -> R<Value> {
    let started = Instant::now();
    let (first, last) = frame_range(config, available)?;
    let count = selection_count(config, first, last);
    if count == 0 {
        return Err("the frame range holds no frame to write".to_owned());
    }
    let written = write_sequence(
        output,
        config,
        budget,
        image_name,
        first,
        count,
        source_frame_of,
        load,
    )?;
    let step = config.frame_step.max(1);
    let mut files = Vec::with_capacity(written.entries.len());
    for (index, bytes) in written.entries {
        let position = position_at(first, step, index);
        let source_frame = source_frame_of(position);
        let number = config.start_number + index;
        let name = frame_file_name(config, image_name, number, source_frame)?;
        let path = path_display(output, &name);
        files.push(json!({
            "name": name,
            "path": path,
            "bytes": bytes,
        }));
    }
    let peak_resident_bytes = written.peak_resident_bytes.max(budget.manifest_bytes);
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
        "bpc": config.sample_size(),
        "channels": config.channels,
        "compression": config.storage_name(),
        "storage_code": if config.rle { STORAGE_RLE } else { STORAGE_VERBATIM },
        "orientation": config.orientation_name(),
        "orientation_code": config.orientation,
        "headerless": written.headerless,
        "image_name": image_name,
        "frame_start": written.first_source_frame,
        "frame_end": written.last_source_frame,
        "frame_step": config.frame_step,
        "start_number": config.start_number,
        "name_pattern": config.name_pattern,
        "files": files,
        "workers": budget.workers,
        "resource_mode": budget.mode.key(),
        "memory_budget_bytes": if budget.uncapped { Value::Null } else { json!(budget.effective_bytes) },
        "configured_memory_budget_bytes": budget.configured_bytes,
        "memory_budget_uncapped": budget.uncapped,
        "planning_bytes": budget.planning_bytes,
        "reader_cache_frames": budget.reader_cache_frames,
        "peak_resident_bytes": peak_resident_bytes,
        "streaming": true,
        "yolo": budget.mode.is_yolo(),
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
    let (_, effective_bytes, uncapped) =
        resolve_budget_ceiling(config.effective_resource_mode(), config.memory_budget_bytes);
    let max_index_bytes = if uncapped { None } else { Some(effective_bytes) };
    let need_alpha = config.channels == 2 || config.channels == 4;

    if path.is_dir() {
        let hints = probe_hints(fields)?;
        let stream = FolderStream::open_budgeted(path, &hints, need_alpha, max_index_bytes)?;
        let available = stream.frame_count();
        let (first, last) = frame_range(&config, available)?;
        let selected_count = selection_count(&config, first, last);
        let image_name = config
            .image_name
            .clone()
            .unwrap_or_else(|| source_stem(path));
        let sample_name = frame_file_name(&config, &image_name, config.start_number, first)?;
        let budget = StreamBudget::plan_detailed(
            &config,
            stream.target_width,
            stream.target_height,
            selected_count,
            available as usize,
            need_alpha,
            stream.index_bytes(),
            estimate_manifest_entry_bytes(&output, sample_name.len()),
        )?;
        let (target_width, target_height) = (stream.target_width, stream.target_height);
        return export_frames(
            &config,
            &budget,
            &source,
            &output,
            target_width,
            target_height,
            available,
            &image_name,
            &|position| position,
            move |position| stream.load_frame(position as usize),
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
    if is_sgi_extension(&extension) {
        let hints = probe_hints(fields)?;
        let label = path.display().to_string();
        let meta = inspect_sgi_file(path, &hints, &label)?;
        let image_name = config
            .image_name
            .clone()
            .unwrap_or_else(|| source_stem(path));
        let sample_name = frame_file_name(&config, &image_name, config.start_number, 0)?;
        let source_has_alpha = need_alpha && (meta.channels == 2 || meta.channels == 4);
        let budget = StreamBudget::plan_detailed(
            &config,
            meta.width,
            meta.height,
            1,
            1,
            source_has_alpha,
            0,
            estimate_manifest_entry_bytes(&output, sample_name.len()),
        )?;
        let picture = decode_sgi_file_to_picture(path, &hints, need_alpha)?;
        let (width, height) = (meta.width, meta.height);
        return export_frames(
            &config,
            &budget,
            &source,
            &output,
            width,
            height,
            1,
            &image_name,
            &|_| 0,
            move |_| Ok((picture.clone(), 0)),
        );
    }
    let image_name = config
        .image_name
        .clone()
        .unwrap_or_else(|| source_stem(path));
    match probe_precision_header(path) {
        Ok(header) => {
            let source_rate = header.fps;
            let sequence_rate = if config.fps == 0 {
                source_rate
            } else {
                (config.fps, config.denominator)
            };
            let available =
                frames_in_source(header.frame_count as u64, source_rate, sequence_rate)?;
            let (first, last) = frame_range(&config, available)?;
            let selected_count = selection_count(&config, first, last);
            let (width, height) = (header.width as u32, header.height as u32);
            let first_source_frame = source_frame_for(first, sequence_rate, source_rate);
            let sample_name =
                frame_file_name(&config, &image_name, config.start_number, first_source_frame)?;
            let source_index_bytes = (header.frame_count as u64).saturating_mul(16);
            let budget = StreamBudget::plan_detailed(
                &config,
                width,
                height,
                selected_count,
                header.frame_count,
                true,
                source_index_bytes,
                estimate_manifest_entry_bytes(&output, sample_name.len()),
            )?;
            let mut reader = PrecisionVideoReader::open(path, budget.reader_cache_frames)?;
            let clear_after = budget.clear_reader_cache_after_frame;
            export_frames(
                &config,
                &budget,
                &source,
                &output,
                width,
                height,
                available,
                &image_name,
                &|position| source_frame_for(position, sequence_rate, source_rate),
                move |position| {
                    let source_frame = source_frame_for(position, sequence_rate, source_rate);
                    let frame = reader.load_frame(source_frame as usize)?;
                    if clear_after {
                        reader.clear_cache();
                    }
                    let cache_bytes = reader.cache_resident_bytes();
                    Ok((precision_picture(frame), cache_bytes))
                },
            )
        }
        Err(movie_error) => {
            let file_size = fs::metadata(path)
                .map_err(|e| format!("{}: {e}", path.display()))?
                .len();
            if !uncapped && file_size > effective_bytes {
                return Err(format!(
                    "still image {} ({file_size} bytes) exceeds the {effective_bytes}-byte memory budget",
                    path.display()
                ));
            }
            let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let picture = still_picture(path, &data)
                .map_err(|still_error| format!("{movie_error}; and {still_error}"))?;
            drop(data);
            let (width, height) = (picture.width(), picture.height());
            let sample_name = frame_file_name(&config, &image_name, config.start_number, 0)?;
            let budget = StreamBudget::plan_detailed(
                &config,
                width,
                height,
                1,
                1,
                false,
                0,
                estimate_manifest_entry_bytes(&output, sample_name.len()),
            )?;
            export_frames(
                &config,
                &budget,
                &source,
                &output,
                width,
                height,
                1,
                &image_name,
                &|_| 0,
                move |_| Ok((picture.clone(), 0)),
            )
        }
    }
}

/// Writes the frames an edit list cuts from its reels, streaming one frame at
/// a time under the active R16 memory budget.
fn export_timeline_action(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or("the request must be an object of fields")?;
    let config = config_from_request(fields)?;
    let output_dir = field_text(fields, "output_dir", "")?;
    if output_dir.trim().is_empty() {
        return Err("the export needs the folder it writes the frames into".to_owned());
    }
    let output = PathBuf::from(&output_dir);
    let (_, effective_bytes, uncapped) =
        resolve_budget_ceiling(config.effective_resource_mode(), config.memory_budget_bytes);
    let max_index_bytes = if uncapped { None } else { Some(effective_bytes) };

    let text = match fields.get("timeline_text").and_then(Value::as_str) {
        Some(text) => text.to_owned(),
        None => {
            let path = fields
                .get("timeline")
                .and_then(Value::as_str)
                .ok_or("the export needs the timeline it writes the frames from")?;
            if let Some(limit) = max_index_bytes {
                let size = fs::metadata(path)
                    .map_err(|e| format!("{path}: {e}"))?
                    .len();
                if size > limit {
                    return Err(format!(
                        "timeline file {path} ({size} bytes) exceeds the {limit}-byte memory budget"
                    ));
                }
            }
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
    let mut stream = TimelineStream::open_budgeted(&text, rate, &sources, max_index_bytes)?;
    drop(text);
    let available = stream.total_frames;
    let (first, last) = frame_range(&config, available)?;
    let selected_count = selection_count(&config, first, last);
    let image_name = config
        .image_name
        .clone()
        .unwrap_or_else(|| SEQUENCE_NAME.to_owned());
    let sample_name = frame_file_name(&config, &image_name, config.start_number, first)?;
    let budget = StreamBudget::plan_detailed(
        &config,
        stream.target_width,
        stream.target_height,
        selected_count,
        stream.max_reel_frames(),
        true,
        stream.index_bytes(),
        estimate_manifest_entry_bytes(&output, sample_name.len()),
    )?;
    stream.configure_budget(&budget);
    let (width, height) = (stream.target_width, stream.target_height);
    export_frames(
        &config,
        &budget,
        "timeline",
        &output,
        width,
        height,
        available,
        &image_name,
        &|position| position,
        move |position| stream.load_frame(position),
    )
}

/// The checksum of the file, FNV-1a over its bytes.
#[cfg(test)]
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

/// Reads a written SGI file back by streaming scanlines under the active R16
/// memory budget and reports its header, channel bounds, checksum, and samples.
fn probe_action(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or("the request must be an object of fields")?;
    let path_text = field_text(fields, "source", "")?;
    if path_text.trim().is_empty() {
        return Err("the probe needs the file it reads back".to_owned());
    }
    let hints = probe_hints(fields)?;
    let (resource_mode, memory_budget_bytes, yolo) = parse_budget_overrides(fields)?;
    let limit = field_uint(fields, "sample_limit", 0)?;
    let path = Path::new(&path_text);
    let meta = inspect_sgi_file(path, &hints, &path_text)?;
    let budget = ProbeBudget::plan(
        meta.width,
        meta.height,
        meta.channels,
        meta.bpc,
        meta.headered,
        meta.storage == STORAGE_RLE,
        meta.file_size,
        limit,
        resource_mode,
        memory_budget_bytes,
        yolo,
    )?;

    let global_mode = shared_config().mode;
    let skip_global_cap = budget.uncapped || budget.mode.rank() > global_mode.rank();
    let _lease = BudgetLease::reserve(
        "sgi_rgb_sequence_probe",
        budget.required_bytes,
        skip_global_cap,
    )?;

    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_checksum = checksum_file(&mut file, &path_text)?;

    let mut samples = vec![0u16; budget.kept_samples];
    let mut channel_min = vec![u16::MAX; usize::from(meta.channels)];
    let mut channel_max = vec![0u16; usize::from(meta.channels)];

    let (offset, datasize, peak_io_bytes) = stream_sgi_scanlines(
        &mut file,
        &meta,
        &path_text,
        Some(&budget),
        |stored_plane, stored_row, row_samples| {
            let dest_channel = usize::from(plane_at(stored_plane, meta.channels, meta.orientation));
            let cmin = &mut channel_min[dest_channel];
            let cmax = &mut channel_max[dest_channel];
            for &sample in row_samples {
                if sample < *cmin {
                    *cmin = sample;
                }
                if sample > *cmax {
                    *cmax = sample;
                }
            }
            if !samples.is_empty() {
                scatter_scanline_into_samples(
                    row_samples,
                    stored_plane,
                    stored_row,
                    meta.width,
                    meta.height,
                    meta.channels,
                    meta.orientation,
                    &mut samples,
                );
            }
        },
    )?;

    let total_samples = budget.total_samples;
    let omitted = total_samples.saturating_sub(samples.len() as u64);
    let mut channels = Vec::with_capacity(usize::from(meta.channels));
    for index in 0..meta.channels {
        channels.push(json!({
            "name": channel_name(meta.channels, index),
            "minimum": channel_min[usize::from(index)],
            "maximum": channel_max[usize::from(index)],
        }));
    }
    let kept_u64 = samples.len() as u64;
    let peak_resident_bytes = peak_io_bytes
        .saturating_add(u64::from(meta.width).saturating_mul(2))
        .saturating_add(kept_u64.saturating_mul(2))
        .saturating_add(kept_u64.saturating_mul(size_of::<Value>() as u64));

    Ok(json!({
        "operation": OPERATION,
        "action": "probe",
        "path": path_text,
        "file_size": meta.file_size,
        "headered": meta.headered,
        "magic": if meta.headered { json!(SGI_MAGIC) } else { Value::Null },
        "storage": if meta.storage == STORAGE_RLE { "rle" } else { "verbatim" },
        "storage_code": meta.storage,
        "bpc": meta.bpc,
        "bit_depth": meta.bit_depth,
        "dimension": meta.dimension,
        "channel_count": meta.channels,
        "width": meta.width,
        "height": meta.height,
        "pixmin": meta.pixmin,
        "pixmax": meta.pixmax,
        "minimum": meta.pixmin,
        "maximum": meta.pixmax,
        "image_name": meta.image_name,
        "colormap": meta.colormap,
        "imasize": meta.imasize,
        "datasize": datasize,
        "offset": offset,
        "orientation": orientation_name(meta.orientation),
        "orientation_code": meta.orientation,
        "samples_count": total_samples,
        "samples_omitted": omitted,
        "samples": samples,
        "checksum": file_checksum,
        "channels": channels,
        "sample_limit": limit,
        "resource_mode": budget.mode.key(),
        "memory_budget_bytes": if budget.uncapped { Value::Null } else { json!(budget.effective_bytes) },
        "configured_memory_budget_bytes": budget.configured_bytes,
        "memory_budget_uncapped": budget.uncapped,
        "peak_resident_bytes": peak_resident_bytes,
        "yolo": budget.mode.is_yolo(),
    }))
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
        decode_bytes_with_label(file, hints, "test-memory.sgi").expect("the file decodes")
    }

    /// Independent spec-derived SGI parser (does NOT share code with the module decoder)
    /// used to verify files emitted by `encode_frame`.
    fn independent_parse_standard_sgi(bytes: &[u8]) -> (u8, u8, u16, u16, u16, u16, String, Vec<u16>) {
        assert!(bytes.len() >= 512, "standard SGI file must have 512-byte header");
        assert_eq!(&bytes[0..2], &[0x01, 0xda], "SGI magic at 0..2");
        let storage = bytes[2];
        let bpc = bytes[3];
        let dim = u16::from_be_bytes([bytes[4], bytes[5]]);
        let xsize = u16::from_be_bytes([bytes[6], bytes[7]]);
        let ysize = u16::from_be_bytes([bytes[8], bytes[9]]);
        let zsize = u16::from_be_bytes([bytes[10], bytes[11]]);
        let pixmin = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let pixmax = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        assert_eq!(pixmin, 0);
        assert_eq!(pixmax, if bpc == 2 { 65_535 } else { 255 });
        let name_end = bytes[24..104].iter().position(|&b| b == 0).unwrap_or(80);
        let name = String::from_utf8_lossy(&bytes[24..24 + name_end]).into_owned();
        let colormap = u32::from_be_bytes([bytes[104], bytes[105], bytes[106], bytes[107]]);
        assert_eq!(colormap, 0);
        assert!(bytes[108..512].iter().all(|&b| b == 0));

        // Decode bottom-to-top planar data into top-down interleaved 16-bit samples.
        let mut planes = vec![vec![0u16; xsize as usize * ysize as usize]; zsize as usize];
        if storage == 0 {
            let mut cursor = 512usize;
            for z in 0..zsize as usize {
                for y_bottom in 0..ysize as usize {
                    for x in 0..xsize as usize {
                        let val = if bpc == 2 {
                            let v = u16::from_be_bytes([bytes[cursor], bytes[cursor + 1]]);
                            cursor += 2;
                            v
                        } else {
                            let v = u16::from(bytes[cursor]) * 257;
                            cursor += 1;
                            v
                        };
                        planes[z][y_bottom * xsize as usize + x] = val;
                    }
                }
            }
            assert_eq!(cursor, bytes.len(), "verbatim payload length must match exactly");
        } else {
            assert_eq!(storage, 1);
            let tablen = ysize as usize * zsize as usize;
            let start_base = 512usize;
            let len_base = 512 + tablen * 4;
            for z in 0..zsize as usize {
                for y_bottom in 0..ysize as usize {
                    let idx = z * ysize as usize + y_bottom;
                    let off = u32::from_be_bytes([
                        bytes[start_base + idx * 4],
                        bytes[start_base + idx * 4 + 1],
                        bytes[start_base + idx * 4 + 2],
                        bytes[start_base + idx * 4 + 3],
                    ]) as usize;
                    let len = u32::from_be_bytes([
                        bytes[len_base + idx * 4],
                        bytes[len_base + idx * 4 + 1],
                        bytes[len_base + idx * 4 + 2],
                        bytes[len_base + idx * 4 + 3],
                    ]) as usize;
                    let slice = &bytes[off..off + len];
                    let mut p = 0usize;
                    let mut x = 0usize;
                    loop {
                        let ctrl = if bpc == 2 {
                            let v = u16::from_be_bytes([slice[p], slice[p + 1]]);
                            p += 2;
                            v
                        } else {
                            let v = u16::from(slice[p]);
                            p += 1;
                            v
                        };
                        let cnt = (ctrl & 0x7f) as usize;
                        if cnt == 0 {
                            break;
                        }
                        if ctrl & 0x80 != 0 {
                            for _ in 0..cnt {
                                let v = if bpc == 2 {
                                    let val = u16::from_be_bytes([slice[p], slice[p + 1]]);
                                    p += 2;
                                    val
                                } else {
                                    let val = u16::from(slice[p]) * 257;
                                    p += 1;
                                    val
                                };
                                planes[z][y_bottom * xsize as usize + x] = v;
                                x += 1;
                            }
                        } else {
                            let v = if bpc == 2 {
                                let val = u16::from_be_bytes([slice[p], slice[p + 1]]);
                                p += 2;
                                val
                            } else {
                                let val = u16::from(slice[p]) * 257;
                                p += 1;
                                val
                            };
                            for _ in 0..cnt {
                                planes[z][y_bottom * xsize as usize + x] = v;
                                x += 1;
                            }
                        }
                    }
                    assert_eq!(x, xsize as usize, "RLE row width");
                    assert_eq!(p, len, "RLE row length matches length table");
                }
            }
        }
        let mut interleaved = Vec::with_capacity(xsize as usize * ysize as usize * zsize as usize);
        for y in 0..ysize as usize {
            let y_bottom = ysize as usize - 1 - y;
            for x in 0..xsize as usize {
                for plane in &planes {
                    interleaved.push(plane[y_bottom * xsize as usize + x]);
                }
            }
        }
        (storage, bpc, dim, xsize, ysize, zsize, name, interleaved)
    }

    #[test]
    fn standard_sgi_header_layout_matches_specification() {
        let source = test_picture();
        let config = SequenceConfig::default();
        let file = encode_frame(&source, &config, "test name", false).expect("the frame encodes");
        assert_eq!(file.len(), HEADER_LEN + 6 * 4 * 3);
        assert_eq!(u16::from_be_bytes([file[0], file[1]]), 474);
        assert_eq!(file[2], STORAGE_VERBATIM); // 1-byte storage at offset 2
        assert_eq!(file[3], 1); // 1-byte BPC at offset 3
        assert_eq!(u16::from_be_bytes([file[4], file[5]]), 3); // 2-byte dimension at offsets 4..6
        assert_eq!(u16::from_be_bytes([file[6], file[7]]), 6); // XSIZE
        assert_eq!(u16::from_be_bytes([file[8], file[9]]), 4); // YSIZE
        assert_eq!(u16::from_be_bytes([file[10], file[11]]), 3); // ZSIZE
        assert_eq!(u32::from_be_bytes([file[12], file[13], file[14], file[15]]), 0); // PIXMIN
        assert_eq!(u32::from_be_bytes([file[16], file[17], file[18], file[19]]), 255); // PIXMAX
        assert_eq!(&file[20..24], &[0, 0, 0, 0]);
        assert_eq!(
            String::from_utf8_lossy(&file[24..104]).trim_end_matches('\0'),
            "test name"
        );
        assert_eq!(u32::from_be_bytes([file[104], file[105], file[106], file[107]]), 0); // COLORMAP
        assert!(file[108..HEADER_LEN].iter().all(|&b| b == 0));

        // Verify with independent spec parser (not our decoder).
        let (storage, bpc, dim, w, h, z, name, samples) = independent_parse_standard_sgi(&file);
        assert_eq!((storage, bpc, dim, w, h, z), (0, 1, 3, 6, 4, 3));
        assert_eq!(name, "test name");
        assert_eq!(samples, channel_values(&source, 3, 8));
    }

    #[test]
    fn decodes_independently_authored_standard_sgi_verbatim_and_rle_files() {
        // 1. Hand-crafted 1x1 8-bit 3-channel standard SGI verbatim file (like the audit fixture).
        let mut verbatim_1x1 = vec![0u8; 512];
        verbatim_1x1[0..2].copy_from_slice(&474u16.to_be_bytes());
        verbatim_1x1[2] = 0; // VERBATIM
        verbatim_1x1[3] = 1; // BPC = 1 (8-bit)
        verbatim_1x1[4..6].copy_from_slice(&3u16.to_be_bytes()); // DIMENSION = 3
        verbatim_1x1[6..8].copy_from_slice(&1u16.to_be_bytes()); // XSIZE = 1
        verbatim_1x1[8..10].copy_from_slice(&1u16.to_be_bytes()); // YSIZE = 1
        verbatim_1x1[10..12].copy_from_slice(&3u16.to_be_bytes()); // ZSIZE = 3
        verbatim_1x1[16..20].copy_from_slice(&255u32.to_be_bytes()); // PIXMAX = 255
        verbatim_1x1[24..33].copy_from_slice(b"ext-rgb8\0");
        verbatim_1x1.extend_from_slice(&[0x10, 0x80, 0xf0]); // R, G, B planes
        let decoded = decode_bytes(&verbatim_1x1, &ProbeHints::default());
        assert!(decoded.headered);
        assert_eq!(decoded.width, 1);
        assert_eq!(decoded.height, 1);
        assert_eq!(decoded.channels, 3);
        assert_eq!(decoded.bpc, 1);
        assert_eq!(decoded.bit_depth, 8);
        assert_eq!(decoded.dimension, 3);
        assert_eq!(decoded.pixmin, 0);
        assert_eq!(decoded.pixmax, 255);
        assert_eq!(decoded.colormap, 0);
        assert_eq!(decoded.imasize, 3);
        assert_eq!(decoded.datasize, 0);
        assert_eq!(decoded.offset, HEADER_LEN as u64);
        assert_eq!(decoded.orientation, DEFAULT_ORIENTATION);
        assert_eq!(decoded.image_name, "ext-rgb8");
        assert_eq!(decoded.samples, vec![0x10 * 257, 0x80 * 257, 0xf0 * 257]);

        // 2. Hand-crafted 3x2 8-bit 3-channel standard SGI RLE file WITH shared scanline offsets
        // (bottom row y=0 and top row y=1 of Blue plane share the same RLE offset, as external tools emit).
        let mut rle_file = vec![0u8; 512];
        rle_file[0..2].copy_from_slice(&474u16.to_be_bytes());
        rle_file[2] = 1; // RLE
        rle_file[3] = 1; // BPC = 1
        rle_file[4..6].copy_from_slice(&3u16.to_be_bytes()); // DIMENSION = 3
        rle_file[6..8].copy_from_slice(&3u16.to_be_bytes()); // XSIZE = 3
        rle_file[8..10].copy_from_slice(&2u16.to_be_bytes()); // YSIZE = 2
        rle_file[10..12].copy_from_slice(&3u16.to_be_bytes()); // ZSIZE = 3
        rle_file[16..20].copy_from_slice(&255u32.to_be_bytes());
        rle_file[24..33].copy_from_slice(b"ext-rle8\0");
        // tablen = 2 * 3 = 6 entries => tables occupy 6*8 = 48 bytes; data starts at 560.
        let r_bot = [0x83u8, 10, 20, 30, 0x00]; // literal 3: 10, 20, 30
        let r_top = [0x03u8, 40, 0x00]; // repeat 3: 40, 40, 40
        let g_bot = [0x02u8, 50, 0x81, 60, 0x00]; // repeat 2 of 50, literal 1 of 60
        let g_top = [0x83u8, 70, 80, 90, 0x00]; // literal 3: 70, 80, 90
        let b_shared = [0x03u8, 100, 0x00]; // repeat 3: 100 (shared by both rows!)

        let base = 512 + 48;
        let off_r_bot = base;
        let off_r_top = off_r_bot + r_bot.len();
        let off_g_bot = off_r_top + r_top.len();
        let off_g_top = off_g_bot + g_bot.len();
        let off_b = off_g_top + g_top.len();

        for off in [off_r_bot, off_r_top, off_g_bot, off_g_top, off_b, off_b] {
            rle_file.extend_from_slice(&(off as u32).to_be_bytes());
        }
        for len in [
            r_bot.len(),
            r_top.len(),
            g_bot.len(),
            g_top.len(),
            b_shared.len(),
            b_shared.len(),
        ] {
            rle_file.extend_from_slice(&(len as u32).to_be_bytes());
        }
        rle_file.extend_from_slice(&r_bot);
        rle_file.extend_from_slice(&r_top);
        rle_file.extend_from_slice(&g_bot);
        rle_file.extend_from_slice(&g_top);
        rle_file.extend_from_slice(&b_shared);

        let decoded = decode_bytes(&rle_file, &ProbeHints::default());
        assert_eq!(decoded.storage, STORAGE_RLE);
        assert_eq!(decoded.width, 3);
        assert_eq!(decoded.height, 2);
        assert_eq!(decoded.channels, 3);
        // Top row (y=0 in Picture) came from *_top; bottom row (y=1 in Picture) came from *_bot.
        let expected_u8: [u8; 18] = [
            40, 70, 100, 40, 80, 100, 40, 90, 100, // top row
            10, 50, 100, 20, 50, 100, 30, 60, 100, // bottom row
        ];
        let expected_u16: Vec<u16> = expected_u8.iter().map(|&v| u16::from(v) * 257).collect();
        assert_eq!(decoded.samples, expected_u16);

        // 3. Hand-crafted 2x1 16-bit 1-channel (dimension=1) standard SGI RLE file.
        let mut rle16 = vec![0u8; 512];
        rle16[0..2].copy_from_slice(&474u16.to_be_bytes());
        rle16[2] = 1; // RLE
        rle16[3] = 2; // BPC = 2 (16-bit)
        rle16[4..6].copy_from_slice(&1u16.to_be_bytes()); // DIMENSION = 1
        rle16[6..8].copy_from_slice(&2u16.to_be_bytes()); // XSIZE = 2
        rle16[8..10].copy_from_slice(&1u16.to_be_bytes()); // YSIZE = 1
        rle16[10..12].copy_from_slice(&1u16.to_be_bytes()); // ZSIZE = 1
        rle16[16..20].copy_from_slice(&65_535u32.to_be_bytes());
        let scanline16 = [0x00, 0x82, 0x12, 0x34, 0xab, 0xcd, 0x00, 0x00];
        rle16.extend_from_slice(&(520u32).to_be_bytes()); // starttab[0]
        rle16.extend_from_slice(&(scanline16.len() as u32).to_be_bytes()); // lengthtab[0]
        rle16.extend_from_slice(&scanline16);
        let decoded16 = decode_bytes(&rle16, &ProbeHints::default());
        assert_eq!(decoded16.bpc, 2);
        assert_eq!(decoded16.bit_depth, 16);
        assert_eq!(decoded16.dimension, 1);
        assert_eq!(decoded16.channels, 1);
        assert_eq!(decoded16.samples, vec![0x1234, 0xabcd]);
    }

    #[test]
    fn rejects_nonstandard_legacy_header_layout() {
        // Old broken header wrote 16-bit storage at 2..4 (0x00, 0x00) and bit_depth=8 at 4..6.
        let mut legacy = vec![0u8; 515];
        legacy[0..2].copy_from_slice(&474u16.to_be_bytes());
        legacy[2..4].copy_from_slice(&0u16.to_be_bytes()); // bpc byte at offset 3 is 0!
        legacy[4..6].copy_from_slice(&8u16.to_be_bytes());
        legacy[6..8].copy_from_slice(&1u16.to_be_bytes());
        legacy[8..10].copy_from_slice(&1u16.to_be_bytes());
        legacy[10..12].copy_from_slice(&3u16.to_be_bytes());
        let err = decode_bytes_with_label(&legacy, &ProbeHints::default(), "legacy.sgi")
            .err()
            .expect("legacy broken layout must be rejected");
        assert!(err.contains("bytes per channel"), "{err}");
    }

    #[test]
    fn verbatim_and_rle_round_trip_at_every_depth_and_channel_count_with_independent_parser() {
        let source = test_picture();
        for rle in [false, true] {
            for bit_depth in [8u8, 16] {
                for channels in [1u8, 2, 3, 4] {
                    let config = SequenceConfig {
                        bit_depth,
                        channels,
                        rle,
                        ..Default::default()
                    };
                    let file = encode_frame(&source, &config, "round", false).expect("encodes");
                    // Independent spec parser verifies our encoder output directly.
                    let (storage, bpc, dim, w, h, z, name, parsed_samples) =
                        independent_parse_standard_sgi(&file);
                    assert_eq!(storage, if rle { 1 } else { 0 });
                    assert_eq!(bpc, if bit_depth == 16 { 2 } else { 1 });
                    assert_eq!(dim, if channels > 1 { 3 } else { 2 });
                    assert_eq!((w, h, z), (6, 4, u16::from(channels)));
                    assert_eq!(name, "round");
                    let expected = channel_values(&source, channels, bit_depth);
                    assert_eq!(parsed_samples, expected, "independent parser rle={rle} ch={channels} bd={bit_depth}");

                    // Our decoder also agrees.
                    let decoded = decode_bytes(&file, &ProbeHints::default());
                    assert_eq!(decoded.bit_depth, bit_depth);
                    assert_eq!(decoded.channels, channels);
                    assert_eq!(decoded.samples, expected);
                }
            }
        }
    }

    #[test]
    fn rle_splits_long_runs_at_127_and_writes_offset_and_length_tables() {
        let mut pixels = Vec::new();
        for _ in 0..300 {
            pixels.push(Colour::new(1_000, 2_000, 3_000));
        }
        pixels.push(Colour::new(9_000, 8_000, 7_000));
        let source = picture(301, 1, pixels, None);
        let config = SequenceConfig {
            rle: true,
            ..Default::default()
        };
        let file = encode_frame(&source, &config, "runs", false).expect("encodes");
        // Header (512) + 3 offsets (12) + 3 lengths (12) = 536 before RLE scanline bytes.
        let tablen = 3usize;
        let data_base = HEADER_LEN + tablen * 8;
        assert_eq!(data_base, 536);
        // Each plane has 300 identical samples -> runs of 127 + 127 + 46 (2 bytes each = 6 bytes),
        // then 1 literal sample (2 bytes), then 0x00 terminator (1 byte) = 9 bytes per plane.
        for plane in 0..3usize {
            let off = u32::from_be_bytes([
                file[512 + plane * 4],
                file[512 + plane * 4 + 1],
                file[512 + plane * 4 + 2],
                file[512 + plane * 4 + 3],
            ]) as usize;
            let len = u32::from_be_bytes([
                file[524 + plane * 4],
                file[524 + plane * 4 + 1],
                file[524 + plane * 4 + 2],
                file[524 + plane * 4 + 3],
            ]) as usize;
            assert_eq!(off, data_base + plane * 9);
            assert_eq!(len, 9);
        }
        let (_, _, _, _, _, _, _, parsed) = independent_parse_standard_sgi(&file);
        assert_eq!(parsed, channel_values(&source, 3, 8));
    }

    #[test]
    fn rle_decode_refuses_truncated_or_overrunning_scanline() {
        let truncated_repeat = [5u8]; // missing repeated sample byte
        let err = rle_decode_scanline(&truncated_repeat, 1, 5).unwrap_err();
        assert!(err.contains("ends inside a run"), "{err}");

        let truncated_literal = [0x84u8, 1, 2]; // claims 4 literal bytes, only 2 present
        let err = rle_decode_scanline(&truncated_literal, 1, 4).unwrap_err();
        assert!(err.contains("literal run"), "{err}");

        let overrun = [10u8, 7, 0]; // 10 samples into width 5
        let err = rle_decode_scanline(&overrun, 1, 5).unwrap_err();
        assert!(err.contains("overruns"), "{err}");
    }

    #[test]
    fn name_pattern_rejects_parent_traversal_and_path_separators() {
        for bad in [
            "../escaped_{frame}",
            "../escaped_{frame}.sgi",
            "..\\escaped_{frame}.sgi",
            "sub/frame_{frame}.sgi",
            "sub\\frame_{frame}.sgi",
            "/abs_{frame}.sgi",
            "..",
            ".",
            "C:escaped_{frame}.sgi",
            "",
        ] {
            let mut fields = Map::new();
            fields.insert("name_pattern".into(), json!(bad));
            let err = config_from_request(&fields)
                .err()
                .unwrap_or_else(|| panic!("expected {bad:?} to be rejected"));
            assert!(
                err.contains("name_pattern") || err.contains("output_dir") || err.contains("empty"),
                "unexpected error for {bad:?}: {err}"
            );
        }

        // Expanding an image_name that injects path traversal is also rejected.
        let config = SequenceConfig::default();
        assert!(frame_file_name(&config, "../escaped", 1, 0).is_err());
        assert!(frame_file_name(&config, "dir/name", 1, 0).is_err());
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
            let hints = ProbeHints {
                orientation: Some(code),
                ..Default::default()
            };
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
        let data = &file[HEADER_LEN..];
        let stored_red = |index: usize| u16::from_be_bytes([data[index * 2], data[index * 2 + 1]]);
        assert_eq!(stored_red(0), 0);
        assert_eq!(stored_red(1), 1);
        let hints = ProbeHints {
            bit_depth: Some(16),
            orientation: Some(2),
            ..Default::default()
        };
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
    fn headerless_files_carry_the_data_without_the_header() {
        let source = test_picture();
        let config = SequenceConfig::default();
        let file = encode_frame(&source, &config, "headerless", true).expect("encodes");
        assert_ne!(u16::from_be_bytes([file[0], file[1]]), SGI_MAGIC);
        assert_eq!(file.len(), 6 * 4 * 3);
        let hints = ProbeHints {
            width: Some(6),
            height: Some(4),
            ..Default::default()
        };
        let decoded = decode_bytes(&file, &hints);
        assert!(!decoded.headered);
        assert_eq!(decoded.samples, channel_values(&source, 3, 8));
        let err = decode_bytes_with_label(&file, &ProbeHints::default(), "bare.rgb")
            .err()
            .expect("a headerless file must be given its dimensions");
        assert!(err.contains("width"), "{err}");
    }

    #[test]
    fn stream_budget_honors_standard_performance_and_yolo_without_artificial_caps() {
        // Tight budget rejects a frame that does not fit in Standard or Performance mode...
        let tiny_standard = SequenceConfig {
            resource_mode: Some(ResourceMode::Standard),
            memory_budget_bytes: 128,
            ..Default::default()
        };
        let err = StreamBudget::plan(&tiny_standard, 64, 48, 10, 10)
            .err()
            .expect("Standard mode must reject frame exceeding explicit 128-byte budget");
        assert!(err.contains("exceeding"), "{err}");

        // ...while YOLO mode lifts software caps even with a tiny configured ceiling!
        let tiny_yolo = SequenceConfig {
            resource_mode: Some(ResourceMode::Yolo),
            memory_budget_bytes: 128,
            ..Default::default()
        };
        let yolo_plan = StreamBudget::plan(&tiny_yolo, 64, 48, 100, 100)
            .expect("YOLO mode lifts software budget caps");
        assert!(yolo_plan.uncapped);
        assert_eq!(yolo_plan.effective_bytes, UNBOUNDED_CEILING);
        assert_eq!(yolo_plan.reader_cache_frames, 100);

        // Tight single-frame + planning budget in Standard limits concurrency to 1 worker and 0 queue slots.
        let one_frame_bytes = 64u64 * 48 * 8 + 512 + 64 * 48 * 3;
        let planning_bytes = 8u64 * (size_of::<(u64, u64)>() as u64);
        let single_slot = SequenceConfig {
            resource_mode: Some(ResourceMode::Standard),
            memory_budget_bytes: one_frame_bytes + planning_bytes,
            ..Default::default()
        };
        let single_plan = StreamBudget::plan(&single_slot, 64, 48, 8, 8).expect("single slot fits");
        assert_eq!(single_plan.workers, 1);
        assert_eq!(single_plan.queue_capacity, 0);
        assert_eq!(single_plan.planning_bytes, planning_bytes);
        assert!(single_plan.clear_reader_cache_after_frame);

        // Explicit user-requested worker counts are honored without clamping to host cores (R16),
        // while YOLO without an explicit worker count scales to all host cores.
        let host = host_cpu_cores().max(1);
        let explicit_workers = host.saturating_add(4);
        let yolo_explicit = SequenceConfig {
            resource_mode: Some(ResourceMode::Yolo),
            workers: explicit_workers,
            ..Default::default()
        };
        let yolo_explicit_plan =
            StreamBudget::plan(&yolo_explicit, 16, 16, explicit_workers as u64, explicit_workers)
                .expect("YOLO explicit workers");
        assert_eq!(yolo_explicit_plan.workers, explicit_workers);

        let yolo_one = SequenceConfig {
            resource_mode: Some(ResourceMode::Yolo),
            workers: 1,
            ..Default::default()
        };
        let yolo_one_plan = StreamBudget::plan(&yolo_one, 16, 16, 8, 8).expect("YOLO workers=1");
        assert_eq!(yolo_one_plan.workers, 1);

        let yolo_auto = SequenceConfig {
            resource_mode: Some(ResourceMode::Yolo),
            workers: 0,
            ..Default::default()
        };
        let yolo_auto_plan =
            StreamBudget::plan(&yolo_auto, 16, 16, (host as u64).saturating_mul(2), host * 2)
                .expect("YOLO auto workers");
        assert_eq!(yolo_auto_plan.workers, host);

        let std_explicit = SequenceConfig {
            resource_mode: Some(ResourceMode::Standard),
            workers: explicit_workers,
            memory_budget_bytes: 16 * 1024 * 1024,
            ..Default::default()
        };
        let std_explicit_plan =
            StreamBudget::plan(&std_explicit, 16, 16, explicit_workers as u64, explicit_workers)
                .expect("Standard explicit workers");
        assert_eq!(std_explicit_plan.workers, explicit_workers);

        // Export planning/manifest overhead for huge frame counts is accounted for in Standard mode
        // and uncapped in YOLO mode.
        let tiny_manifest_budget = SequenceConfig {
            resource_mode: Some(ResourceMode::Standard),
            memory_budget_bytes: 65_536,
            ..Default::default()
        };
        let planning_err = StreamBudget::plan(&tiny_manifest_budget, 4, 4, 10_000, 10_000)
            .err()
            .expect("Standard mode must reject planning/manifest overhead exceeding budget");
        assert!(planning_err.contains("exceeding"), "{planning_err}");
        let yolo_huge = SequenceConfig {
            resource_mode: Some(ResourceMode::Yolo),
            memory_budget_bytes: 65_536,
            ..Default::default()
        };
        let yolo_huge_plan = StreamBudget::plan(&yolo_huge, 4, 4, 10_000, 10_000)
            .expect("YOLO mode lifts planning/manifest memory caps");
        assert!(yolo_huge_plan.uncapped);

        // Automatic Standard vs Performance scales reader cache and ceiling cleanly.
        let std_auto = SequenceConfig {
            resource_mode: Some(ResourceMode::Standard),
            ..Default::default()
        };
        let perf_auto = SequenceConfig {
            resource_mode: Some(ResourceMode::Performance),
            ..Default::default()
        };
        let std_plan = StreamBudget::plan(&std_auto, 64, 48, 64, 64).expect("standard auto");
        let perf_plan = StreamBudget::plan(&perf_auto, 64, 48, 64, 64).expect("perf auto");
        assert!(perf_plan.effective_bytes >= std_plan.effective_bytes);
        assert!(perf_plan.workers >= std_plan.workers);
    }

    #[test]
    fn streaming_folder_imports_back_sample_for_sample() {
        let directory = std::env::temp_dir().join(format!(
            "sgi-rgb-folder-{}-stream",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("the folder is made");
        let first = test_picture();
        let config = SequenceConfig::default();
        let file = encode_frame(&first, &config, "import", false).expect("encodes");
        fs::write(directory.join("frame_0001.sgi"), &file).expect("the file is written");
        let stream = FolderStream::open(&directory, &ProbeHints::default()).expect("stream opens");
        assert_eq!(stream.frame_count(), 1);
        assert_eq!((stream.target_width, stream.target_height), (6, 4));
        let (frame, _) = stream.load_frame(0).expect("streams frame 0");
        assert_eq!(channel_values(&frame, 3, 8), channel_values(&first, 3, 8));
        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn frame_publication_respects_late_collisions_and_cleans_failed_replacements() {
        let root = std::env::temp_dir().join(format!("sgi-publish-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let config = SequenceConfig {
            name_pattern: "frame.sgi".into(),
            ..Default::default()
        };
        validate_sequence_plan(&root, &config, "clip", 0, 1, &|n| n).unwrap();
        let frame = root.join("frame.sgi");
        let outside = root.with_extension("sentinel");
        let bytes = encode_frame(&test_picture(), &config, "clip", false).unwrap();
        // A competing writer installs another name for a file after planning.
        File::create_new(&outside)
            .unwrap()
            .write_all(b"keep")
            .unwrap();
        fs::hard_link(&outside, &frame).unwrap();
        assert_eq!(
            write_frame(&frame, &bytes, false).unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&frame).unwrap(), b"keep");
        write_frame(&frame, &bytes, true).unwrap();
        assert_eq!(fs::read(&outside).unwrap(), b"keep");
        assert_eq!(fs::read(&frame).unwrap(), bytes);

        // A failed rename must wake a producer waiting for its only frame
        // slot, leave the directory intact and clean up its staging file.
        let config = SequenceConfig {
            name_pattern: "occupied-{frame}.sgi".into(),
            frame_digits: 1,
            start_number: 1,
            overwrite: true,
            workers: 2,
            resource_mode: Some(ResourceMode::Standard),
            memory_budget_bytes: 1024,
            ..Default::default()
        };
        let budget = StreamBudget::plan(&config, 6, 4, 3, 3).unwrap();
        assert_eq!((budget.workers, budget.pipeline_slots), (2, 1));
        let occupied = root.join("occupied-1.sgi");
        fs::create_dir(&occupied).unwrap();
        let error = write_sequence(&root, &config, &budget, "clip", 0, 3, &|n| n, |_| {
            Ok((test_picture(), 0))
        })
        .err()
        .expect("the occupied frame must fail");
        assert!(error.contains("occupied-1.sgi"), "{error}");
        assert!(occupied.is_dir());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
        fs::remove_file(outside).unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn multi_frame_export_rejects_colliding_names_while_preserving_single_frame_pattern() {
        let root = std::env::temp_dir().join(format!(
            "sgi-rgb-collision-unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let input_dir = root.join("in");
        fs::create_dir_all(&input_dir).expect("input dir");
        let pic = test_picture();
        let bytes = encode_frame(&pic, &SequenceConfig::default(), "src", false).expect("encodes");
        fs::write(input_dir.join("frame_0001.sgi"), &bytes).expect("frame 1");
        fs::write(input_dir.join("frame_0002.sgi"), &bytes).expect("frame 2");

        // Multi-frame export without a frame token collides and must fail before creating output_dir.
        let collided_out = root.join("collided");
        let err = operation(&json!({
            "action": "export",
            "source": input_dir.to_string_lossy(),
            "output_dir": collided_out.to_string_lossy(),
            "name_pattern": "collision.sgi",
            "overwrite": true,
            "workers": 1,
        }))
        .expect_err("multi-frame export without frame token must fail");
        assert!(err.contains("collides") || err.contains("{frame}"), "{err}");
        assert!(!collided_out.exists(), "colliding export must not create output_dir");

        // Single-frame export with a literal filename remains valid.
        let single_out = root.join("single");
        let ok = operation(&json!({
            "action": "export",
            "source": input_dir.join("frame_0001.sgi").to_string_lossy(),
            "output_dir": single_out.to_string_lossy(),
            "name_pattern": "still.sgi",
            "overwrite": true,
        }))
        .expect("single-frame literal pattern remains valid");
        assert_eq!(ok["frames"], json!(1));
        assert!(single_out.join("still.sgi").is_file());

        // Multi-frame export with `{source_frame}` colliding due to duplicate source frames fails cleanly.
        let config = SequenceConfig {
            name_pattern: "{name}-{source_frame}.sgi".to_owned(),
            overwrite: true,
            ..Default::default()
        };
        let dup_out = root.join("dup-source-frame");
        let err = validate_sequence_plan(&dup_out, &config, "clip", 0, 2, &|_| 0)
            .expect_err("duplicate source_frame names must be rejected");
        assert!(err.contains("collides"), "{err}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn probe_action_enforces_standard_budget_streams_sample_limit_and_honors_yolo() {
        let root = std::env::temp_dir().join(format!(
            "sgi-rgb-probe-budget-unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("root dir");
        let pic = test_picture();
        for (label, rle) in [("verbatim.sgi", false), ("rle.sgi", true)] {
            let file_path = root.join(label);
            let cfg = SequenceConfig {
                rle,
                bit_depth: 16,
                channels: 4,
                ..Default::default()
            };
            let encoded = encode_frame(&pic, &cfg, "probe-budget", false).expect("encodes");
            let expected_checksum = checksum(&encoded);
            fs::write(&file_path, &encoded).expect("writes sgi");

            // Full probe has 6*4*4 = 96 samples; a 512-byte Standard budget rejects sample_limit=0.
            let err = operation(&json!({
                "action": "probe",
                "source": file_path.to_string_lossy(),
                "resource_mode": "standard",
                "memory_budget_bytes": 512,
                "sample_limit": 0,
            }))
            .expect_err("over-budget Standard probe must fail");
            assert!(err.contains("exceeding") && err.contains("Standard"), "{label}: {err}");

            // Limiting returned samples lets streaming probe succeed within a small budget
            // while still reporting exact full-image checksum and per-channel min/max.
            let bounded_budget = 1_024u64;
            let bounded = operation(&json!({
                "action": "probe",
                "source": file_path.to_string_lossy(),
                "resource_mode": "standard",
                "memory_budget_bytes": bounded_budget,
                "sample_limit": 8,
            }))
            .expect("bounded sample_limit probe fits");
            assert_eq!(bounded["samples_count"], json!(96));
            assert_eq!(bounded["samples_omitted"], json!(88));
            assert_eq!(bounded["samples"].as_array().unwrap().len(), 8);
            assert_eq!(bounded["checksum"], json!(expected_checksum));
            assert_eq!(bounded["resource_mode"], json!("standard"));
            assert_eq!(bounded["memory_budget_bytes"], json!(bounded_budget));
            assert!(
                bounded["peak_resident_bytes"].as_u64().unwrap() <= bounded_budget,
                "{label}: peak {} exceeded {bounded_budget}",
                bounded["peak_resident_bytes"]
            );

            // YOLO lifts software budget caps even with a tiny explicit memory_budget_bytes.
            let yolo = operation(&json!({
                "action": "probe",
                "source": file_path.to_string_lossy(),
                "resource_mode": "yolo",
                "memory_budget_bytes": 128,
                "sample_limit": 0,
            }))
            .expect("YOLO probe lifts budget cap");
            assert_eq!(yolo["resource_mode"], json!("yolo"));
            assert_eq!(yolo["memory_budget_uncapped"], json!(true));
            assert_eq!(yolo["yolo"], json!(true));
            assert_eq!(yolo["samples"].as_array().unwrap().len(), 96);
            assert_eq!(yolo["channels"], bounded["channels"]);
            assert_eq!(yolo["checksum"], json!(expected_checksum));
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn allowed_fields_include_memory_budget_and_resource_mode() {
        let export = allowed_fields_for_action("export").expect("export fields");
        assert!(export.contains(&"resource_mode"));
        assert!(export.contains(&"memory_budget_bytes"));
        assert!(export.contains(&"yolo"));
        let timeline = allowed_fields_for_action("export_timeline").expect("timeline fields");
        assert!(timeline.contains(&"resource_mode"));
        assert!(timeline.contains(&"memory_budget_bytes"));
        assert!(timeline.contains(&"yolo"));
        let probe = allowed_fields_for_action("probe").expect("probe fields");
        assert!(probe.contains(&"resource_mode"));
        assert!(probe.contains(&"memory_budget_bytes"));
        assert!(probe.contains(&"yolo"));
        assert!(probe.contains(&"sample_limit"));
        assert!(allowed_fields_for_action("nonsense").is_err());
    }

    #[test]
    fn configuration_refuses_unknown_choices() {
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
        fields.insert("resource_mode".into(), json!("turbo"));
        assert!(config_from_request(&fields).is_err());
        fields.insert("resource_mode".into(), json!("performance"));
        fields.insert("memory_budget_bytes".into(), json!(4_194_304));
        fields.insert("orientation".into(), json!("right_to_left_bottom_to_top"));
        let config = config_from_request(&fields).expect("the configuration holds");
        assert!(config.rle);
        assert_eq!(config.channels, 4);
        assert_eq!(config.bit_depth, 16);
        assert_eq!(config.orientation, 3);
        assert_eq!(config.resource_mode, Some(ResourceMode::Performance));
        assert_eq!(config.memory_budget_bytes, 4_194_304);
    }

    #[test]
    fn rle_export_avoids_buffer_overlap_budgets_true_working_set_and_reports_true_peak() {
        let root = std::env::temp_dir().join(format!(
            "sgi-rgb-rle-export-peak-unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("root dir");

        // 1. Incompressible 130x4 alternating pixels (crosses 127-sample literal packet boundary)
        //    and solid 130x4 pixels (highly compressible so encoded file len << allocated capacity).
        let width = 130u32;
        let height = 4u32;
        let mut noisy_pixels = Vec::with_capacity((width * height) as usize);
        let mut solid_pixels = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let v = (((x * 13 + y * 29) & 0xff) as u16) * 257;
                noisy_pixels.push(Colour::new(v, v.wrapping_add(1028), v.wrapping_add(2056)));
                solid_pixels.push(Colour::new(0x4040, 0x8080, 0xc0c0));
            }
        }
        let noisy = picture(width, height, noisy_pixels, None);
        let solid = picture(width, height, solid_pixels, None);

        for (bit_depth, channels) in [(8u8, 3u8), (16, 3), (8, 4), (16, 4)] {
            let cfg = SequenceConfig {
                bit_depth,
                channels,
                rle: true,
                ..Default::default()
            };
            let expected_peak = encode_frame_peak_bytes(width, height, &cfg, false).expect("peak");
            for pic in [&noisy, &solid] {
                let encoded = encode_frame(pic, &cfg, "rle-peak", false).expect("encodes");
                // Pre-allocated single output buffer never grows beyond its budgeted capacity.
                assert!(
                    (encoded.capacity() as u64) <= expected_peak,
                    "capacity {} exceeded budgeted peak {expected_peak}",
                    encoded.capacity()
                );
                assert!(encoded.len() <= encoded.capacity());
                let (storage, _, _, w, h, z, _, parsed) = independent_parse_standard_sgi(&encoded);
                assert_eq!((storage, w, h, z), (1, width as u16, height as u16, u16::from(channels)));
                assert_eq!(parsed, channel_values(pic, channels, bit_depth));
            }
        }

        // 2. Write solid source SGI (so RLE file output bytes are tiny, proving peak_resident_bytes
        //    captures the live encode working allocation BEFORE encoding returns, not just bytes.len()).
        let source_path = root.join("solid.sgi");
        let verbatim_bytes = encode_frame(&solid, &SequenceConfig::default(), "solid", false)
            .expect("source encodes");
        fs::write(&source_path, &verbatim_bytes).expect("writes source");

        let rle_cfg = SequenceConfig {
            bit_depth: 8,
            channels: 3,
            rle: true,
            ..Default::default()
        };
        let encode_working =
            encode_frame_peak_bytes(width, height, &rle_cfg, false).expect("working");
        let old_underestimated_encoded = (HEADER_LEN as u64)
            + u64::from(height) * 3 * 8
            + u64::from(width) * u64::from(height) * 3;
        assert!(
            encode_working > old_underestimated_encoded,
            "true RLE working set ({encode_working}) must exceed raw payload estimate ({old_underestimated_encoded})"
        );
        let decoded_bytes = u64::from(width) * u64::from(height) * 6;
        let ledger_bytes = size_of::<(u64, u64)>() as u64;
        let under_budget = decoded_bytes + old_underestimated_encoded + ledger_bytes;
        let exact_budget = decoded_bytes + encode_working + ledger_bytes;

        // Under-budget Standard RLE export must be rejected before creating output_dir.
        let refused_out = root.join("rle-refused");
        let err = operation(&json!({
            "action": "export",
            "source": source_path.to_string_lossy(),
            "output_dir": refused_out.to_string_lossy(),
            "compression": "rle",
            "bit_depth": "8",
            "channels": "3",
            "resource_mode": "standard",
            "memory_budget_bytes": under_budget,
        }))
        .expect_err("under-budget RLE export must fail");
        assert!(err.contains("exceeding"), "{err}");
        assert!(!refused_out.exists(), "refused RLE export must not create output_dir");

        // Exact-budget Standard RLE export succeeds and reports the true working peak during encode.
        let ok_out = root.join("rle-ok");
        let ok = operation(&json!({
            "action": "export",
            "source": source_path.to_string_lossy(),
            "output_dir": ok_out.to_string_lossy(),
            "compression": "rle",
            "bit_depth": "8",
            "channels": "3",
            "resource_mode": "standard",
            "memory_budget_bytes": exact_budget,
        }))
        .expect("exact-budget RLE export succeeds");
        let reported_peak = ok["peak_resident_bytes"].as_u64().expect("peak_resident_bytes");
        let written_bytes = ok["bytes"].as_u64().expect("bytes");
        assert!(
            written_bytes < encode_working,
            "solid RLE output ({written_bytes}) should compress well below working buffer ({encode_working})"
        );
        assert!(
            reported_peak >= exact_budget,
            "reported peak ({reported_peak}) must include live encode working buffer ({exact_budget}), not just final bytes ({written_bytes})"
        );
        assert!(
            reported_peak <= exact_budget,
            "reported peak ({reported_peak}) must stay within configured budget ({exact_budget})"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rle_probe_budgets_exact_table_peak_and_checks_before_allocating() {
        let root = std::env::temp_dir().join(format!(
            "sgi-rgb-rle-probe-peak-unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("root dir");

        // 1. Tall 2x512 3-channel 8-bit headered RLE image: 1536 scanline entries.
        //    Raw tables = 1536 * 8 = 12_288 bytes (whereas old raw_tables + starts + lengths held 36_864 bytes).
        let width = 2u32;
        let height = 512u32;
        let channels = 3u8;
        let pixels: Vec<Colour> = (0..(width * height))
            .map(|i| {
                let r = ((i * 7) % 256) as u16 * 257;
                let g = ((i * 13) % 256) as u16 * 257;
                let b = ((i * 29) % 256) as u16 * 257;
                Colour::new(r, g, b)
            })
            .collect();
        let tall = picture(width, height, pixels, None);
        let cfg = SequenceConfig {
            bit_depth: 8,
            channels,
            rle: true,
            ..Default::default()
        };
        let tall_bytes = encode_frame(&tall, &cfg, "tall-rle", false).expect("tall RLE encodes");
        let tall_checksum = checksum(&tall_bytes);
        let tall_path = root.join("tall.sgi");
        fs::write(&tall_path, &tall_bytes).expect("writes tall.sgi");

        let tablen = u64::from(height) * u64::from(channels);
        let raw_tables_bytes = tablen * 8;
        let sample_limit = 4u64;
        let samples_bytes =
            sample_limit * 2 + sample_limit * (size_of::<Value>() as u64);
        let decode_row_bytes = u64::from(width) * 2;
        let plan_budget = ProbeBudget::plan(
            width,
            height,
            channels,
            1,
            true,
            true,
            tall_bytes.len() as u64,
            sample_limit,
            Some(ResourceMode::Standard),
            u64::MAX / 2,
            false,
        )
        .expect("plan succeeds");
        let planned_required = plan_budget.required_bytes;
        // Budget strictly below 24 bytes/entry (old triple-buffer peak) yet >= true 8 bytes/entry peak!
        assert!(
            planned_required < tablen * 24,
            "true 8-byte/entry peak ({planned_required}) must be far below 24-byte/entry ({})",
            tablen * 24
        );

        // One byte below planned_required must be rejected in Standard mode.
        let err = operation(&json!({
            "action": "probe",
            "source": tall_path.to_string_lossy(),
            "resource_mode": "standard",
            "memory_budget_bytes": planned_required - 1,
            "sample_limit": sample_limit,
        }))
        .expect_err("probe below true peak must be rejected");
        assert!(err.contains("exceeding"), "{err}");

        // Exact planned_required budget succeeds and stays within budget.
        let ok = operation(&json!({
            "action": "probe",
            "source": tall_path.to_string_lossy(),
            "resource_mode": "standard",
            "memory_budget_bytes": planned_required,
            "sample_limit": sample_limit,
        }))
        .expect("probe at true 8-byte/entry peak succeeds");
        let peak = ok["peak_resident_bytes"].as_u64().expect("peak_resident_bytes");
        assert!(peak >= raw_tables_bytes + decode_row_bytes + samples_bytes);
        assert!(peak <= planned_required, "peak {peak} exceeded {planned_required}");
        assert_eq!(ok["checksum"], json!(tall_checksum));

        // 2. Direct pre-allocation check in `stream_sgi_scanlines` before allocating `raw_tables`.
        let meta = inspect_sgi_file(&tall_path, &ProbeHints::default(), "tall.sgi")
            .expect("inspects tall.sgi");
        let too_small_for_tables = ProbeBudget {
            mode: ResourceMode::Standard,
            configured_bytes: raw_tables_bytes - 1,
            effective_bytes: raw_tables_bytes - 1,
            uncapped: false,
            total_samples: u64::from(width) * u64::from(height) * u64::from(channels),
            kept_samples: 0,
            required_bytes: raw_tables_bytes - 1,
        };
        let mut f = File::open(&tall_path).expect("opens tall.sgi");
        let table_err = stream_sgi_scanlines(
            &mut f,
            &meta,
            "tall.sgi",
            Some(&too_small_for_tables),
            |_, _, _| {},
        )
        .expect_err("must reject before allocating raw_tables");
        assert!(table_err.contains("exceeding"), "{table_err}");

        // 3. Valid external-style headered RLE file with an oversized padded scanline entry
        //    (valid packets + 0x00 terminator + trailing padding inside lengthtab[0]) so
        //    `max_row_len` exceeds `ProbeBudget::plan`'s worst_rle_row estimate.
        //    `stream_sgi_scanlines` must catch the oversized `rle_buf` BEFORE allocating it.
        let padded_path = root.join("padded-rle.sgi");
        let pad_len = 2_048usize;
        let mut padded = vec![0u8; HEADER_LEN];
        padded[0..2].copy_from_slice(&SGI_MAGIC.to_be_bytes());
        padded[2] = STORAGE_RLE;
        padded[3] = 1; // bpc = 1
        padded[4..6].copy_from_slice(&2u16.to_be_bytes()); // dim = 2
        padded[6..8].copy_from_slice(&2u16.to_be_bytes()); // xsize = 2
        padded[8..10].copy_from_slice(&1u16.to_be_bytes()); // ysize = 1
        padded[10..12].copy_from_slice(&1u16.to_be_bytes()); // zsize = 1
        padded[16..20].copy_from_slice(&255u32.to_be_bytes());
        let data_base = HEADER_LEN + 8; // 1 entry * 8 bytes
        let mut scanline = vec![0x82u8, 0x33, 0x77, 0x00];
        scanline.resize(pad_len, 0x00);
        padded.extend_from_slice(&(data_base as u32).to_be_bytes());
        padded.extend_from_slice(&(scanline.len() as u32).to_be_bytes());
        padded.extend_from_slice(&scanline);
        fs::write(&padded_path, &padded).expect("writes padded-rle.sgi");

        // Budget fits ProbeBudget::plan's estimate (8 + 8 + 4 + 0 = 20 bytes) but NOT actual 8 + 2048 + 4 = 2060 bytes.
        let mid_budget = 512u64;
        let pad_err = operation(&json!({
            "action": "probe",
            "source": padded_path.to_string_lossy(),
            "resource_mode": "standard",
            "memory_budget_bytes": mid_budget,
            "sample_limit": 2,
        }))
        .expect_err("oversized scanline buffer must fail pre-allocation check");
        assert!(pad_err.contains("exceeding"), "{pad_err}");

        // Exact actual peak (8 + 2048 + 4 + 2*2 + 2*size_of::<Value>()) succeeds.
        let exact_pad_peak = 8u64 + (pad_len as u64) + 4 + 4 + 2 * (size_of::<Value>() as u64);
        let pad_ok = operation(&json!({
            "action": "probe",
            "source": padded_path.to_string_lossy(),
            "resource_mode": "standard",
            "memory_budget_bytes": exact_pad_peak,
            "sample_limit": 2,
        }))
        .expect("probe succeeds when budget covers actual padded scanline buffer");
        assert_eq!(pad_ok["peak_resident_bytes"], json!(exact_pad_peak));
        assert_eq!(pad_ok["samples"], json!([0x33 * 257, 0x77 * 257]));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn frame_digits_above_twelve_succeeds_and_narrowing_overflows_are_rejected() {
        // 13-digit and wider pads are valid filenames under the 255-byte filesystem limit.
        for width in [13u32, 20, 240] {
            let mut fields = Map::new();
            fields.insert("frame_digits".into(), json!(width));
            let config = config_from_request(&fields)
                .unwrap_or_else(|e| panic!("frame_digits={width} must be accepted: {e}"));
            assert_eq!(config.frame_digits, width);
            let name = frame_file_name(&config, "source", 1, 0)
                .unwrap_or_else(|e| panic!("width={width} filename should fit: {e}"));
            assert_eq!(name, format!("source_{:0width$}.sgi", 1, width = width as usize));
            assert!(name.len() <= 255);
        }

        // Exact 255-byte filename succeeds (`a_` + 249 digits + `.sgi` = 255), while 256 bytes fails.
        let exact_cfg = SequenceConfig {
            frame_digits: 249,
            ..Default::default()
        };
        let exact_name = frame_file_name(&exact_cfg, "a", 7, 0).expect("255-byte name fits");
        assert_eq!(exact_name.len(), 255);
        let over_cfg = SequenceConfig {
            frame_digits: 250,
            ..Default::default()
        };
        let over_err = frame_file_name(&over_cfg, "a", 7, 0)
            .expect_err("256-byte name must fail filesystem limit");
        assert!(over_err.contains("255") || over_err.contains("longer"), "{over_err}");

        // Huge in-range u32 frame_digits (e.g. u32::MAX) is refused before allocating when
        // expanding `{frame}` or `{source_frame}`, and succeeds without allocation when no
        // frame token appears in name_pattern.
        let huge_token_cfg = SequenceConfig {
            frame_digits: u32::MAX,
            ..Default::default()
        };
        let huge_err = frame_file_name(&huge_token_cfg, "clip", 1, 0)
            .expect_err("huge token expansion must fail 255-byte limit");
        assert!(huge_err.contains("255"), "{huge_err}");
        let huge_literal_cfg = SequenceConfig {
            frame_digits: u32::MAX,
            name_pattern: "still.sgi".to_owned(),
            ..Default::default()
        };
        assert_eq!(
            frame_file_name(&huge_literal_cfg, "clip", 1, 0).expect("literal pattern succeeds"),
            "still.sgi"
        );

        // frame_digits=0 is rejected.
        let mut zero_fields = Map::new();
        zero_fields.insert("frame_digits".into(), json!(0));
        let zero_err = config_from_request(&zero_fields).expect_err("frame_digits=0 must fail");
        assert!(zero_err.contains("at least 1"), "{zero_err}");

        // Out-of-range u64 values for frame_digits, fps, and denominator must be rejected
        // rather than silently wrapping via unchecked `as u32` casts.
        for key in ["frame_digits", "fps", "denominator"] {
            for bad in [
                json!(u64::from(u32::MAX) + 1),
                json!(u64::from(u32::MAX) + 2),
                json!(u64::MAX),
                json!("4294967297"),
            ] {
                let mut fields = Map::new();
                fields.insert(key.into(), bad.clone());
                let err = config_from_request(&fields)
                    .expect_err(&format!("{key}={bad} must be rejected instead of wrapping"));
                assert!(
                    err.contains(key) && err.contains("4294967295"),
                    "unexpected error for {key}={bad}: {err}"
                );
            }
        }

        // Resampled sequence length overflow returns an error rather than wrapping u128 -> u64.
        let overflow_err = frames_in_source(u64::MAX / 2, (1, 1), (u32::MAX, 1))
            .expect_err("u128 -> u64 overflow in frames_in_source must fail");
        assert!(overflow_err.contains("64-bit"), "{overflow_err}");
    }

    #[test]
    fn effective_resource_mode_precedence_drives_stream_budget_and_exports() {
        let default_cfg = SequenceConfig::default();
        assert_eq!(default_cfg.effective_resource_mode(), shared_config().mode);

        for mode in [
            ResourceMode::Standard,
            ResourceMode::Performance,
            ResourceMode::Yolo,
        ] {
            let explicit = SequenceConfig {
                resource_mode: Some(mode),
                yolo: false,
                ..Default::default()
            };
            assert_eq!(explicit.effective_resource_mode(), mode);

            let yolo_override = SequenceConfig {
                resource_mode: Some(mode),
                yolo: true,
                ..Default::default()
            };
            assert_eq!(yolo_override.effective_resource_mode(), ResourceMode::Yolo);
        }

        // StreamBudget::plan_detailed honors effective_resource_mode() when yolo overrides Standard.
        let std_overridden = SequenceConfig {
            resource_mode: Some(ResourceMode::Standard),
            memory_budget_bytes: 128,
            yolo: true,
            ..Default::default()
        };
        let budget = StreamBudget::plan_detailed(&std_overridden, 64, 48, 4, 4, false, 0, 256)
            .expect("yolo=true overriding Standard lifts memory cap");
        assert_eq!(budget.mode, ResourceMode::Yolo);
        assert!(budget.uncapped);
        assert_eq!(budget.effective_bytes, UNBOUNDED_CEILING);

        // End-to-end export_source_action honors effective_resource_mode() precedence.
        let root = std::env::temp_dir().join(format!(
            "sgi-rgb-effective-mode-unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("root dir");
        let pic = test_picture();
        let src_path = root.join("src.sgi");
        let encoded = encode_frame(&pic, &SequenceConfig::default(), "src", false)
            .expect("source encodes");
        fs::write(&src_path, &encoded).expect("writes src.sgi");

        let refused_out = root.join("refused");
        let err = operation(&json!({
            "action": "export",
            "source": src_path.to_string_lossy(),
            "output_dir": refused_out.to_string_lossy(),
            "resource_mode": "standard",
            "memory_budget_bytes": 128,
            "yolo": false,
        }))
        .expect_err("Standard with 128-byte budget and yolo=false must fail");
        assert!(err.contains("exceeding"), "{err}");
        assert!(!refused_out.exists(), "refused export must not create output_dir");

        let ok_out = root.join("yolo-override");
        let ok = operation(&json!({
            "action": "export",
            "source": src_path.to_string_lossy(),
            "output_dir": ok_out.to_string_lossy(),
            "resource_mode": "standard",
            "memory_budget_bytes": 128,
            "yolo": true,
        }))
        .expect("yolo=true overriding resource_mode=standard must succeed");
        assert_eq!(ok["resource_mode"], json!("yolo"));
        assert_eq!(ok["memory_budget_uncapped"], json!(true));
        assert_eq!(ok["yolo"], json!(true));
        assert_eq!(ok["frames"], json!(1));
        assert!(ok_out.join("src_0001.sgi").is_file());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_checksum_is_stable() {
        assert_eq!(checksum(b"abc"), checksum(b"abc"));
        assert_ne!(checksum(b"abc"), checksum(b"abd"));
        assert_eq!(checksum(b"").len(), 16);
    }
}
