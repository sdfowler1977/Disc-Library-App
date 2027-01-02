//! PCX image-sequence export and import.
//!
//! The exporter reads the pictures of a source movie and writes one PCX
//! picture per frame; the importer reads a written PCX sequence back as a
//! source the product can use. The pixel format, the way the picture data is
//! stored, the frame range, the rate the sequence runs at, the way the
//! written files are named and numbered and the overwrite policy are the
//! caller's to choose, and every one of them is set at run time.
//!
//! The pictures are written by the product's own codec in
//! [`disc_library::pcx`]; no third-party library takes part in it.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::footage::{probe_precision_header, PrecisionFrame, PrecisionVideoReader};
use crate::media_pipeline::compute;
use crate::media_pipeline::mp4::Mp4Writer;
use crate::media_pipeline::types::MediaTags;
use crate::memory_budget::{
    reserve_host_chunk, reserve_host_memory, HostMemoryLease, ResourceMode,
};
use crate::time_remap::Picture;
use disc_library::pcx::{self, Compression, Image, PixelFormat};

/// The name the operation is published under.
pub const OPERATION_NAME: &str = "pcx_sequence";

/// The actions the operation carries out.
pub const ACTIONS: &[&str] = &["export", "import"];

/// The pixel formats a picture can be written with.
pub const PIXEL_FORMATS: &[&str] = &["palette8", "rgb24", "rgba32"];

/// The ways the picture data can be stored.
pub const COMPRESSIONS: &[&str] = &["rle", "none"];

/// The choices for the alpha channel.
pub const ALPHA_MODES: &[&str] = &["keep", "discard"];

/// The number of digits a written file name carries when the caller names
/// none.
const DEFAULT_DIGITS: u32 = 4;

/// The number a written file name starts from when the caller names none.
const DEFAULT_START_NUMBER: u32 = 1;

/// The prefix a written file name carries when the caller names none.
const DEFAULT_PREFIX: &str = "frame";

/// The rate an imported sequence runs at when neither the caller nor the
/// written sequence names one.
const DEFAULT_RATE: (u32, u32) = (25, 1);

/// The name of the manifest that names the files the operation wrote.
const MANIFEST_NAME: &str = ".pcx-sequence.json";

/// Maximum filename length in path units.
const MAX_FILENAME_UNITS: u64 = 255;

/// Maximum zero-padding width for frame numbers (at least 1 prefix char + 4 for `.pcx`).
const MAX_DIGITS: u32 = 250;

/// What the operation does with the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Write the pictures of the source as a PCX sequence.
    Export,
    /// Read a PCX sequence back as a source the product can use.
    Import,
}

impl Action {
    /// The name the operation uses for this action.
    pub fn label(self) -> &'static str {
        match self {
            Action::Export => "export",
            Action::Import => "import",
        }
    }
}

/// What happens to the alpha channel of the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaChoice {
    /// The alpha channel of the source is written with the picture.
    Keep,
    /// The alpha channel of the source is dropped.
    Discard,
}

impl AlphaChoice {
    /// The name the operation uses for this choice.
    pub fn label(self) -> &'static str {
        match self {
            AlphaChoice::Keep => "keep",
            AlphaChoice::Discard => "discard",
        }
    }
}

/// The options the operation runs with.
#[derive(Clone, Debug)]
pub struct Options {
    /// What the operation does with the source.
    pub action: Action,
    /// The source the pictures are read from.
    pub source: PathBuf,
    /// The folder the sequence is written into, or the file the imported
    /// source is written to.
    pub output: PathBuf,
    /// The pixel format the pictures are written with.
    pub pixel_format: PixelFormat,
    /// The way the picture data is stored.
    pub compression: Compression,
    /// What happens to the alpha channel of the source.
    pub alpha: AlphaChoice,
    /// The first picture of the source the sequence holds.
    pub frame_start: u32,
    /// The number of pictures of the source the sequence holds; zero holds
    /// every picture from the first one on.
    pub frame_count: u32,
    /// The rate the sequence runs at; the rate of the source when the caller
    /// names none.
    pub frame_rate: Option<(u32, u32)>,
    /// The prefix a written file name carries.
    pub prefix: String,
    /// The number the first written file name carries.
    pub start_number: u32,
    /// The number of digits a written file name carries.
    pub digits: u32,
    /// Whether a file the operation wrote before may be replaced.
    pub overwrite: bool,
    /// Streaming buffer size in bytes used when saving the manifest (`0`
    /// selects automatically from the active resource mode; YOLO lifts caps).
    pub manifest_write_buffer_bytes: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            action: Action::Export,
            source: PathBuf::new(),
            output: PathBuf::new(),
            pixel_format: PixelFormat::Rgb24,
            compression: Compression::Rle,
            alpha: AlphaChoice::Keep,
            frame_start: 0,
            frame_count: 0,
            frame_rate: None,
            prefix: DEFAULT_PREFIX.to_owned(),
            start_number: DEFAULT_START_NUMBER,
            digits: DEFAULT_DIGITS,
            overwrite: false,
            manifest_write_buffer_bytes: 0,
        }
    }
}

/// What the operation did.
///
/// `_files_lease` is declared after `files` so the retained `Vec<PathBuf>`
/// drops before its R16 host-memory reservation is released, keeping the file
/// list accounted for through `Report::to_json` until the report is dropped.
#[derive(Debug)]
pub struct Report {
    /// What the operation did with the source.
    pub action: Action,
    /// The folder the sequence was written into, or the file the imported
    /// source was written to.
    pub output: PathBuf,
    /// The files the operation wrote or read.
    pub files: Vec<PathBuf>,
    /// The number of pictures the sequence holds.
    pub frames: usize,
    /// The width of the pictures.
    pub width: u32,
    /// The height of the pictures.
    pub height: u32,
    /// The pixel format the pictures carry.
    pub pixel_format: PixelFormat,
    /// The way the picture data is stored.
    pub compression: Compression,
    /// What happened to the alpha channel of the source.
    pub alpha: AlphaChoice,
    /// Whether the source carried an alpha channel.
    pub source_has_alpha: bool,
    /// Whether the written pictures carry an alpha plane.
    pub alpha_written: bool,
    /// Whether every picture kept every one of its samples.
    pub exact: bool,
    /// The rate the sequence runs at.
    pub fps: (u32, u32),
    /// The number of bytes written.
    pub bytes_written: u64,
    /// Effective manifest write buffer size in bytes used when saving the manifest.
    pub manifest_write_buffer_bytes: usize,
    /// Active R16 host-memory reservation keeping `files` (and its JSON
    /// serialization headroom) tracked until this `Report` is dropped.
    _files_lease: HostMemoryLease,
}

/// Owned JSON representation of a PCX sequence [`Report`] paired with an
/// active R16 host-memory lease keeping its serialized file entries and
/// payload tracked in the shared ledger for its entire lifetime.
///
/// `value` is declared before `memory_lease` so the JSON tree drops before its
/// ledger reservation is released.
#[derive(Debug)]
pub struct ReportJson {
    value: Value,
    memory_lease: HostMemoryLease,
}

impl ReportJson {
    /// Borrow the serialized JSON report value.
    #[allow(dead_code)]
    pub fn value(&self) -> &Value {
        &self.value
    }

    /// Host bytes currently reserved in the shared R16 ledger for this JSON
    /// report.
    #[allow(dead_code)]
    pub fn leased_bytes(&self) -> u64 {
        self.memory_lease.bytes()
    }

    /// Transfer ownership of the JSON [`Value`] together with its live
    /// [`HostMemoryLease`] so callers integrating with another owner keep the
    /// reservation attached.
    pub fn into_parts(self) -> (Value, HostMemoryLease) {
        (self.value, self.memory_lease)
    }
}

impl std::ops::Deref for ReportJson {
    type Target = Value;

    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl AsRef<Value> for ReportJson {
    fn as_ref(&self) -> &Value {
        &self.value
    }
}

impl Report {
    /// Host bytes currently reserved in the shared R16 ledger for `self.files`.
    #[cfg(test)]
    pub fn files_leased_bytes(&self) -> u64 {
        self._files_lease.bytes()
    }

    /// Serialize this report to an owned [`ReportJson`] backed by its own
    /// independent R16 host-memory lease, reserved before allocating the JSON
    /// copy so the returned JSON remains tracked even after `self` is dropped.
    #[allow(dead_code)]
    pub fn to_json(&self) -> Result<ReportJson, String> {
        let estimated = report_json_estimated_bytes(self)?;
        let mut lease = reserve_host_memory(estimated, 0)
            .map_err(|e| format!("{OPERATION_NAME}: the report: {e}"))?;
        let value = self.build_json_value()?;
        let live = report_json_live_bytes(&value)?;
        if let Err(err) = sync_host_lease(&mut lease, live, "the report") {
            drop(value);
            return Err(err);
        }
        Ok(ReportJson {
            value,
            memory_lease: lease,
        })
    }

    /// Consume this report and transfer its R16 host-memory lease into the
    /// resulting [`ReportJson`] after reserving peak simultaneous memory for
    /// both `self.files` and the constructed JSON value, dropping `self.files`
    /// before shrinking the lease to the live JSON footprint.
    pub fn into_json(self) -> Result<ReportJson, String> {
        let estimated_json = report_json_estimated_bytes(&self)?;
        let live_files = report_files_live_bytes(&self.files)?;
        let peak = live_files
            .checked_add(estimated_json)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
        let Report {
            action,
            output,
            files,
            frames,
            width,
            height,
            pixel_format,
            compression,
            alpha,
            source_has_alpha,
            alpha_written,
            exact,
            fps,
            bytes_written,
            manifest_write_buffer_bytes,
            mut _files_lease,
        } = self;
        if peak > _files_lease.bytes() {
            _files_lease
                .expand(peak - _files_lease.bytes(), 0)
                .map_err(|e| format!("{OPERATION_NAME}: the report: {e}"))?;
        }
        let value = build_report_json_value(
            action,
            &output,
            &files,
            frames,
            width,
            height,
            pixel_format,
            compression,
            alpha,
            source_has_alpha,
            alpha_written,
            exact,
            fps,
            bytes_written,
            manifest_write_buffer_bytes,
        )?;
        // Drop the Report's own buffers before shrinking the transferred lease
        // to the live JSON report footprint.
        drop(files);
        drop(output);
        let live_json = report_json_live_bytes(&value)?;
        if let Err(err) = sync_host_lease(&mut _files_lease, live_json, "the report") {
            drop(value);
            return Err(err);
        }
        Ok(ReportJson {
            value,
            memory_lease: _files_lease,
        })
    }

    fn build_json_value(&self) -> Result<Value, String> {
        build_report_json_value(
            self.action,
            &self.output,
            &self.files,
            self.frames,
            self.width,
            self.height,
            self.pixel_format,
            self.compression,
            self.alpha,
            self.source_has_alpha,
            self.alpha_written,
            self.exact,
            self.fps,
            self.bytes_written,
            self.manifest_write_buffer_bytes,
        )
    }
}

/// Number of top-level keys in a serialized PCX sequence JSON report.
const REPORT_JSON_KEYS: [&str; 16] = [
    "action",
    "output",
    "files",
    "frames",
    "width",
    "height",
    "pixel_format",
    "compression",
    "alpha",
    "source_has_alpha",
    "alpha_written",
    "exact",
    "fps",
    "fps_denominator",
    "bytes_written",
    "manifest_write_buffer_bytes",
];

/// Conservative byte size of one `BTreeMap<String, Value>` internal node used
/// by `serde_json::Map` (`alloc::collections::btree::node`: `B = 6`).
const fn json_map_node_bytes() -> usize {
    let header = 4 * std::mem::size_of::<usize>();
    let kv_slots = BTREE_MAX_KEYS * std::mem::size_of::<(String, Value)>();
    let edges = BTREE_MAX_EDGES * std::mem::size_of::<usize>();
    header + kv_slots + edges
}

fn json_map_nodes_bytes(entry_count: usize) -> Result<u64, String> {
    if entry_count == 0 {
        return Ok(0);
    }
    let max_nodes = 1usize
        .checked_add((entry_count - 1) / (BTREE_B - 1))
        .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
    let total = max_nodes
        .checked_mul(json_map_node_bytes())
        .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
    u64::try_from(total).map_err(|_| format!("{OPERATION_NAME}: working size overflow"))
}

fn report_files_live_bytes(files: &Vec<PathBuf>) -> Result<u64, String> {
    let mut total: u128 = (files.capacity() as u128) * (std::mem::size_of::<PathBuf>() as u128);
    for path in files {
        let cap = path.capacity().max(path.as_os_str().len());
        total = total
            .checked_add(cap as u128)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
    }
    bytes(total)
}

fn report_json_estimated_bytes(report: &Report) -> Result<u64, String> {
    let mut total: u128 = json_map_nodes_bytes(REPORT_JSON_KEYS.len())? as u128;
    for key in REPORT_JSON_KEYS {
        total += key.len() as u128;
    }
    total += report.action.label().len() as u128;
    total += report.output.to_string_lossy().len() as u128;
    total += report.pixel_format.name().len() as u128;
    total += report.compression.name().len() as u128;
    total += report.alpha.label().len() as u128;
    // Six integer JSON values (arbitrary_precision stores decimal strings up
    // to 20 digits for u64).
    total += 6 * 20;
    total = total
        .checked_add((report.files.len() as u128) * (std::mem::size_of::<Value>() as u128))
        .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
    for path in &report.files {
        total = total
            .checked_add(path.to_string_lossy().len() as u128)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
    }
    bytes(total)
}

fn json_value_heap_bytes(value: &Value) -> Result<u128, String> {
    match value {
        Value::Null | Value::Bool(_) => Ok(0),
        Value::Number(n) => Ok(n.as_u64().map_or(24, |v| decimal_digits(v) as u128)),
        Value::String(s) => Ok(s.capacity() as u128),
        Value::Array(items) => {
            let mut total = (items.capacity() as u128) * (std::mem::size_of::<Value>() as u128);
            for item in items {
                total = total
                    .checked_add(json_value_heap_bytes(item)?)
                    .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
            }
            Ok(total)
        }
        Value::Object(map) => {
            let mut total = json_map_nodes_bytes(map.len())? as u128;
            for (k, v) in map {
                total = total
                    .checked_add(k.capacity() as u128)
                    .and_then(|t| t.checked_add(json_value_heap_bytes(v).ok()?))
                    .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
            }
            Ok(total)
        }
    }
}

fn report_json_live_bytes(value: &Value) -> Result<u64, String> {
    bytes(json_value_heap_bytes(value)?)
}

#[allow(clippy::too_many_arguments)]
fn build_report_json_value(
    action: Action,
    output: &Path,
    files: &[PathBuf],
    frames: usize,
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    compression: Compression,
    alpha: AlphaChoice,
    source_has_alpha: bool,
    alpha_written: bool,
    exact: bool,
    fps: (u32, u32),
    bytes_written: u64,
    manifest_write_buffer_bytes: usize,
) -> Result<Value, String> {
    let mut json_files: Vec<Value> = Vec::new();
    json_files
        .try_reserve_exact(files.len())
        .map_err(|e| format!("{OPERATION_NAME}: the report: {e}"))?;
    for path in files {
        let text = path.to_string_lossy();
        let mut owned = String::new();
        owned
            .try_reserve_exact(text.len())
            .map_err(|e| format!("{OPERATION_NAME}: the report: {e}"))?;
        owned.push_str(&text);
        json_files.push(Value::String(owned));
    }
    let output_text = output.to_string_lossy();
    let mut output_owned = String::new();
    output_owned
        .try_reserve_exact(output_text.len())
        .map_err(|e| format!("{OPERATION_NAME}: the report: {e}"))?;
    output_owned.push_str(&output_text);

    Ok(json!({
        "action": action.label(),
        "output": output_owned,
        "files": Value::Array(json_files),
        "frames": frames,
        "width": width,
        "height": height,
        "pixel_format": pixel_format.name(),
        "compression": compression.name(),
        "alpha": alpha.label(),
        "source_has_alpha": source_has_alpha,
        "alpha_written": alpha_written,
        "exact": exact,
        "fps": fps.0,
        "fps_denominator": fps.1,
        "bytes_written": bytes_written,
        "manifest_write_buffer_bytes": manifest_write_buffer_bytes,
    }))
}

/// Default manifest write buffer size in Standard mode when
/// `manifest_write_buffer_bytes` is automatic (`0`) and `compute.io_chunk_bytes`
/// is unset: 64 KiB, directly referencing
/// [`crate::conversion_resources::STANDARD_IO_CHUNK_BYTES`] (`64 << 10`, exact
/// multiple of the 64-byte SHA-256 block size per FIPS 180-4 and 4 KiB page
/// size). Overridable at runtime with no upper cap, and lifted in YOLO mode.
pub const DEFAULT_STANDARD_MANIFEST_WRITE_BUFFER_BYTES: usize =
    crate::conversion_resources::STANDARD_IO_CHUNK_BYTES;

/// Default manifest write buffer size in Performance mode when
/// `manifest_write_buffer_bytes` is automatic (`0`) and `compute.io_chunk_bytes`
/// is unset: 1 MiB, directly referencing
/// [`crate::conversion_resources::PERFORMANCE_IO_CHUNK_BYTES`] (`1 << 20`,
/// matching `memory_budget::BudgetPolicy::runtime_limits` and
/// `conversion_resources::Profile::plan_with_overrides`; exact multiple of the
/// 64-byte SHA-256 block size per FIPS 180-4 and 4 KiB page size).
/// Overridable at runtime with no upper cap, and lifted in YOLO mode.
pub const DEFAULT_PERFORMANCE_MANIFEST_WRITE_BUFFER_BYTES: usize =
    crate::conversion_resources::PERFORMANCE_IO_CHUNK_BYTES;

/// Resolve the manifest write buffer size in bytes from the runtime setting,
/// the active R16 resource mode, any configured global `compute.io_chunk_bytes`
/// override, and the exact serialized manifest length.
///
/// - In YOLO mode all software I/O buffer caps are lifted so the full manifest
///   writes in a single pass (`serialized_len.max(1)`).
/// - In Standard and Performance modes, a positive `requested` value is
///   honoured directly with no hard-coded maximum (bounded only by
///   `serialized_len` so a small manifest does not reserve unused headroom).
/// - When `requested == 0`, Standard uses `io_chunk_override` or 64 KiB
///   (`STANDARD_IO_CHUNK_BYTES`) and Performance uses `io_chunk_override` or
///   1 MiB (`PERFORMANCE_IO_CHUNK_BYTES`), bounded by `serialized_len`.
pub fn resolve_manifest_write_buffer_bytes(
    requested: u64,
    mode: ResourceMode,
    io_chunk_override: Option<usize>,
    serialized_len: usize,
) -> usize {
    let needed = serialized_len.max(1);
    if mode.is_yolo() {
        return needed;
    }
    if requested > 0 {
        let cap = usize::try_from(requested).unwrap_or(usize::MAX).max(1);
        needed.min(cap)
    } else {
        let default_target = match mode {
            ResourceMode::Standard => DEFAULT_STANDARD_MANIFEST_WRITE_BUFFER_BYTES,
            ResourceMode::Performance => DEFAULT_PERFORMANCE_MANIFEST_WRITE_BUFFER_BYTES,
            ResourceMode::Yolo => return needed,
        };
        let target = io_chunk_override.unwrap_or(default_target).max(1);
        needed.min(target)
    }
}

/// Failure classification for [`Manifest::load`] so [`Manifest::load_lenient`]
/// ignores missing or malformed sidecar files without swallowing memory-budget
/// or allocation refusals.
enum ManifestLoadError {
    Budget(String),
    Allocation(String),
    IoOrParse(String),
}

impl ManifestLoadError {
    fn into_message(self) -> String {
        match self {
            ManifestLoadError::Budget(msg)
            | ManifestLoadError::Allocation(msg)
            | ManifestLoadError::IoOrParse(msg) => msg,
        }
    }
}

/// Rust standard-library `alloc::collections::btree::node::B = 6` branching
/// factor (exact value from Rust `alloc/src/collections/btree/node.rs`).
const BTREE_B: usize = 6;
/// Maximum keys stored in one `BTreeMap` node (`CAPACITY = 2 * B - 1 = 11` per
/// Rust `alloc::collections::btree::node`).
const BTREE_MAX_KEYS: usize = 2 * BTREE_B - 1;
/// Maximum child edges stored in one `BTreeMap` internal node (`2 * B = 12` per
/// Rust `alloc::collections::btree::node`).
const BTREE_MAX_EDGES: usize = 2 * BTREE_B;

/// Conservative byte size of one `BTreeMap<String, String>` internal node
/// (strictly larger than a leaf node): header covers Rust
/// `alloc::collections::btree::node::LeafNode` metadata (`parent` pointer,
/// `parent_idx: u16`, `len: u16`, alignment padding, and allocator rounding,
/// bounded conservatively by `4 * size_of::<usize>()`), plus all `2B - 1`
/// key/value slots and `2B` child edge pointers.
const fn btree_node_bytes() -> usize {
    let header = 4 * std::mem::size_of::<usize>();
    let kv_slots = BTREE_MAX_KEYS * std::mem::size_of::<(String, String)>();
    let edges = BTREE_MAX_EDGES * std::mem::size_of::<usize>();
    header + kv_slots + edges
}

/// Worst-case total heap allocation (in bytes) for all `BTreeMap<String, String>`
/// nodes when the map holds `entry_count` entries.
///
/// An empty `BTreeMap` allocates no nodes. A non-empty map allocates a full
/// node immediately on the first insertion and holds at most
/// `1 + (n - 1) / (B - 1)` nodes for `n` entries (covering split allocations
/// created when inserting the `n`-th entry).
fn btree_map_node_bytes(entry_count: usize) -> Result<u64, String> {
    if entry_count == 0 {
        return Ok(0);
    }
    let max_nodes = 1usize
        .checked_add((entry_count - 1) / (BTREE_B - 1))
        .ok_or_else(|| format!("{OPERATION_NAME}: manifest size overflow"))?;
    let total = max_nodes
        .checked_mul(btree_node_bytes())
        .ok_or_else(|| format!("{OPERATION_NAME}: manifest size overflow"))?;
    u64::try_from(total).map_err(|_| format!("{OPERATION_NAME}: manifest size overflow"))
}

/// Total resident memory (in bytes) attributed to `Manifest::files` given its
/// entry count and the exact sum of all key and value `String` capacities.
fn manifest_resident_bytes(entry_count: usize, string_bytes: u64) -> Result<u64, String> {
    btree_map_node_bytes(entry_count)?
        .checked_add(string_bytes)
        .ok_or_else(|| format!("{OPERATION_NAME}: manifest size overflow"))
}

/// Allocate an owned `String` copy of `text` with fallible exact reservation.
fn try_clone_str(text: &str, what: &str) -> Result<String, String> {
    let mut out = String::new();
    out.try_reserve_exact(text.len())
        .map_err(|e| format!("{OPERATION_NAME}: cannot allocate {what}: {e}"))?;
    out.push_str(text);
    Ok(out)
}

/// Sync a live [`HostMemoryLease`] to `target_bytes`.
fn sync_host_lease(
    lease: &mut HostMemoryLease,
    target_bytes: u64,
    context: &str,
) -> Result<(), String> {
    if target_bytes > lease.bytes() {
        lease
            .expand(target_bytes - lease.bytes(), 0)
            .map_err(|e| format!("{OPERATION_NAME}: {context}: {e}"))?;
    } else if target_bytes < lease.bytes() {
        lease.shrink(target_bytes);
    }
    Ok(())
}

/// Zero-allocation byte counter for measuring serialized manifest output.
struct ByteCounter(usize);

impl Write for ByteCounter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_add(buf.len())
            .ok_or_else(|| std::io::Error::other("manifest size overflow"))?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Buffered file writer backed by an R16 [`HostMemoryLease`] and fallible
/// `try_reserve_exact` buffer. `buf` is declared before `_lease` so the buffer
/// drops before its reservation is released.
struct BudgetedFileWriter {
    file: fs::File,
    buf: Vec<u8>,
    _lease: HostMemoryLease,
}

impl BudgetedFileWriter {
    fn new(file: fs::File, capacity: usize) -> Result<Self, String> {
        let mut lease = reserve_host_memory(capacity as u64, 0)
            .map_err(|e| format!("{OPERATION_NAME}: cannot write the manifest: {e}"))?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(capacity)
            .map_err(|e| format!("{OPERATION_NAME}: cannot allocate manifest write buffer: {e}"))?;
        sync_host_lease(
            &mut lease,
            buf.capacity() as u64,
            "cannot write the manifest",
        )?;
        Ok(Self {
            file,
            buf,
            _lease: lease,
        })
    }
}

impl Write for BudgetedFileWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }
        if self.buf.capacity() == 0 {
            return self.file.write(data);
        }
        if data.len() >= self.buf.capacity() {
            self.flush()?;
            self.file.write_all(data)?;
            return Ok(data.len());
        }
        if self.buf.len() + data.len() > self.buf.capacity() {
            self.flush()?;
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if !self.buf.is_empty() {
            self.file.write_all(&self.buf)?;
            self.buf.clear();
        }
        Ok(())
    }
}

/// Wire layout serialized directly from `&Manifest` without cloning into a
/// `serde_json::Value` DOM or temporary map.
#[derive(Serialize)]
struct ManifestWire<'a> {
    files: &'a BTreeMap<String, String>,
    rate: Option<[u32; 2]>,
}

/// What [`JsonScanner::skip_value`] expects the cursor to carry next while it
/// walks one JSON value: a value, an object key followed by its colon, or the
/// separator that closes a whole value against an open container.
enum SkipExpect {
    Value,
    Key,
    After,
}

/// A validated JSON string slice within the raw manifest buffer.
///
/// Unescaped strings borrow directly from the raw manifest buffer with zero
/// heap allocation. Escaped strings carry the raw inner slice and exact
/// decoded UTF-8 byte length so callers can reserve host memory before
/// allocating any owned `String`.
#[derive(Clone, Copy)]
enum JsonStr<'a> {
    Borrowed(&'a str),
    Escaped {
        raw_inner: &'a str,
        decoded_len: usize,
    },
}

impl<'a> JsonStr<'a> {
    fn decoded_len(self) -> usize {
        match self {
            JsonStr::Borrowed(s) => s.len(),
            JsonStr::Escaped { decoded_len, .. } => decoded_len,
        }
    }

    /// Write the decoded UTF-8 text into `out`, which must already have
    /// reserved at least `self.decoded_len()` bytes.
    fn write_into(self, out: &mut String) {
        match self {
            JsonStr::Borrowed(s) => out.push_str(s),
            JsonStr::Escaped { raw_inner, .. } => decode_json_escaped_into(raw_inner, out),
        }
    }

    /// Compare against a field name (such as `"files"` or `"rate"`) by
    /// streaming decoded UTF-8 bytes directly against `expected`, with zero
    /// heap allocation and no fixed length limit.
    fn eq_ascii(self, expected: &str) -> bool {
        match self {
            JsonStr::Borrowed(s) => s == expected,
            JsonStr::Escaped {
                raw_inner,
                decoded_len,
            } => {
                if decoded_len != expected.len() {
                    return false;
                }
                eq_json_escaped(raw_inner, expected.as_bytes())
            }
        }
    }
}

fn hex_nibble(byte: u8) -> Option<u16> {
    match byte {
        b'0'..=b'9' => Some(u16::from(byte - b'0')),
        b'a'..=b'f' => Some(u16::from(byte - b'a' + 10)),
        b'A'..=b'F' => Some(u16::from(byte - b'A' + 10)),
        _ => None,
    }
}

fn parse_hex4(bytes: &[u8]) -> Option<u16> {
    if bytes.len() < 4 {
        return None;
    }
    Some(
        (hex_nibble(bytes[0])? << 12)
            | (hex_nibble(bytes[1])? << 8)
            | (hex_nibble(bytes[2])? << 4)
            | hex_nibble(bytes[3])?,
    )
}

/// Decode a pre-validated escaped JSON string body into `out`.
fn decode_json_escaped_into(raw_inner: &str, out: &mut String) {
    let bytes = raw_inner.as_bytes();
    let mut pos = 0usize;
    let mut seg_start = 0usize;
    while pos < bytes.len() {
        if bytes[pos] != b'\\' {
            pos += 1;
            continue;
        }
        if seg_start < pos {
            out.push_str(&raw_inner[seg_start..pos]);
        }
        pos += 1;
        match bytes[pos] {
            b'"' => {
                out.push('"');
                pos += 1;
            }
            b'\\' => {
                out.push('\\');
                pos += 1;
            }
            b'/' => {
                out.push('/');
                pos += 1;
            }
            b'b' => {
                out.push('\u{0008}');
                pos += 1;
            }
            b'f' => {
                out.push('\u{000C}');
                pos += 1;
            }
            b'n' => {
                out.push('\n');
                pos += 1;
            }
            b'r' => {
                out.push('\r');
                pos += 1;
            }
            b't' => {
                out.push('\t');
                pos += 1;
            }
            b'u' => {
                pos += 1;
                let u1 = parse_hex4(&bytes[pos..]).unwrap_or(0);
                pos += 4;
                let ch = if (0xD800..=0xDBFF).contains(&u1) {
                    pos += 2; // validated `\u`
                    let u2 = parse_hex4(&bytes[pos..]).unwrap_or(0);
                    pos += 4;
                    let cp = 0x10000 + ((u32::from(u1 - 0xD800) << 10) | u32::from(u2 - 0xDC00));
                    char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER)
                } else {
                    char::from_u32(u32::from(u1)).unwrap_or(char::REPLACEMENT_CHARACTER)
                };
                out.push(ch);
            }
            _ => {
                pos += 1;
            }
        }
        seg_start = pos;
    }
    if seg_start < bytes.len() {
        out.push_str(&raw_inner[seg_start..]);
    }
}

/// Compare a pre-validated escaped JSON string body against `expected` bytes
/// by streaming each decoded UTF-8 byte directly (RFC 8259 Section 7 escape
/// sequences and UTF-16 surrogate pairs `U+D800..=U+DBFF` / `U+DC00..=U+DFFF`,
/// RFC 3629 up to 4-byte UTF-8 scalars) with zero heap allocation and no fixed
/// key-length limit.
fn eq_json_escaped(raw_inner: &str, expected: &[u8]) -> bool {
    let bytes = raw_inner.as_bytes();
    let mut pos = 0usize;
    let mut out = 0usize;
    while pos < bytes.len() {
        if bytes[pos] != b'\\' {
            if expected.get(out) != Some(&bytes[pos]) {
                return false;
            }
            out += 1;
            pos += 1;
            continue;
        }
        pos += 1;
        let single = match bytes[pos] {
            b'"' => Some(b'"'),
            b'\\' => Some(b'\\'),
            b'/' => Some(b'/'),
            // RFC 8259 Section 7: `\b` = U+0008, `\f` = U+000C.
            b'b' => Some(0x08),
            b'f' => Some(0x0C),
            b'n' => Some(b'\n'),
            b'r' => Some(b'\r'),
            b't' => Some(b'\t'),
            _ => None,
        };
        if let Some(b) = single {
            if expected.get(out) != Some(&b) {
                return false;
            }
            out += 1;
            pos += 1;
        } else if bytes[pos] == b'u' {
            pos += 1;
            let u1 = parse_hex4(&bytes[pos..]).unwrap_or(0);
            pos += 4;
            let ch = if (0xD800..=0xDBFF).contains(&u1) {
                pos += 2;
                let u2 = parse_hex4(&bytes[pos..]).unwrap_or(0);
                pos += 4;
                let cp = 0x10000 + ((u32::from(u1 - 0xD800) << 10) | u32::from(u2 - 0xDC00));
                char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER)
            } else {
                char::from_u32(u32::from(u1)).unwrap_or(char::REPLACEMENT_CHARACTER)
            };
            // RFC 3629: any Unicode scalar encodes to at most 4 UTF-8 bytes.
            let mut enc = [0u8; 4];
            let s = ch.encode_utf8(&mut enc);
            for &b in s.as_bytes() {
                if expected.get(out) != Some(&b) {
                    return false;
                }
                out += 1;
            }
        } else {
            pos += 1;
        }
    }
    out == expected.len()
}

/// Push one container flag onto `JsonScanner::skip_value`'s explicit nesting
/// stack while reserving both steady-state and transient reallocation peaks
/// against the active R16 host-memory ledger strictly before allocating.
fn push_skip_container(
    stack: &mut Vec<bool>,
    lease: &mut HostMemoryLease,
    path: &Path,
    is_object: bool,
) -> Result<(), ManifestLoadError> {
    if stack.len() == stack.capacity() {
        let old_cap = stack.capacity();
        let next_cap = if old_cap == 0 {
            1
        } else {
            old_cap.checked_mul(2).ok_or_else(|| {
                ManifestLoadError::Budget(format!("{OPERATION_NAME}: manifest size overflow"))
            })?
        };
        let new_bytes = next_cap
            .checked_mul(std::mem::size_of::<bool>())
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(|| {
                ManifestLoadError::Budget(format!("{OPERATION_NAME}: manifest size overflow"))
            })?;
        // Reserve the incoming backing array while the existing array is still
        // live so transient reallocation peak stays inside the active budget.
        lease.expand(new_bytes, 0).map_err(|e| {
            ManifestLoadError::Budget(format!(
                "{OPERATION_NAME}: manifest {}: {e}",
                path.display()
            ))
        })?;
        stack
            .try_reserve_exact(next_cap - stack.len())
            .map_err(|e| {
                ManifestLoadError::Allocation(format!(
                    "{OPERATION_NAME}: cannot allocate manifest nesting stack for {}: {e}",
                    path.display()
                ))
            })?;
        let live_bytes = stack
            .capacity()
            .checked_mul(std::mem::size_of::<bool>())
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(|| {
                ManifestLoadError::Budget(format!("{OPERATION_NAME}: manifest size overflow"))
            })?;
        if live_bytes > lease.bytes() {
            lease.expand(live_bytes - lease.bytes(), 0).map_err(|e| {
                ManifestLoadError::Budget(format!(
                    "{OPERATION_NAME}: manifest {}: {e}",
                    path.display()
                ))
            })?;
        } else if live_bytes < lease.bytes() {
            lease.shrink(live_bytes);
        }
    }
    stack.push(is_object);
    Ok(())
}

/// Zero-allocation RFC 8259 streaming JSON scanner for manifest documents.
///
/// Heap allocation happens only inside `Manifest::record_json_entry` (after
/// reserving exact decoded byte counts and `BTreeMap` node overhead against
/// the active R16 host-memory ledger) and inside the leased, fallible explicit
/// container stack that `skip_value` carries, so a manifest nested arbitrarily
/// deep is bounded by the active host-memory budget and never overflows the
/// call stack.
struct JsonScanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonScanner<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws();
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!(
                "expected '{}' at byte {}",
                expected as char, self.pos
            ))
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }

    /// Scan and validate a JSON string literal, returning either a zero-copy
    /// `&str` or a validated escaped slice with its exact decoded UTF-8 length.
    fn scan_string(&mut self) -> Result<JsonStr<'a>, String> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let mut has_escape = false;
        let mut decoded_len = 0usize;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    let end = self.pos;
                    self.pos += 1;
                    let inner = &self.src[start..end];
                    return if has_escape {
                        Ok(JsonStr::Escaped {
                            raw_inner: inner,
                            decoded_len,
                        })
                    } else {
                        Ok(JsonStr::Borrowed(inner))
                    };
                }
                0x00..=0x1F => {
                    return Err(format!(
                        "unescaped control character in JSON string at byte {}",
                        self.pos
                    ));
                }
                b'\\' => {
                    has_escape = true;
                    self.pos += 1;
                    if self.pos >= self.bytes.len() {
                        return Err("unterminated JSON string escape".to_owned());
                    }
                    match self.bytes[self.pos] {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.pos += 1;
                            decoded_len = decoded_len
                                .checked_add(1)
                                .ok_or_else(|| "JSON string length overflow".to_owned())?;
                        }
                        b'u' => {
                            self.pos += 1;
                            let u1 = parse_hex4(&self.bytes[self.pos..]).ok_or_else(|| {
                                format!("invalid \\u escape at byte {}", self.pos)
                            })?;
                            self.pos += 4;
                            let ch_len = if (0xD800..=0xDBFF).contains(&u1) {
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return Err(format!(
                                        "unpaired high surrogate at byte {}",
                                        self.pos
                                    ));
                                }
                                self.pos += 2;
                                let u2 = parse_hex4(&self.bytes[self.pos..]).ok_or_else(|| {
                                    format!("invalid low surrogate escape at byte {}", self.pos)
                                })?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err(format!(
                                        "invalid low surrogate value at byte {}",
                                        self.pos
                                    ));
                                }
                                self.pos += 4;
                                4usize
                            } else if (0xDC00..=0xDFFF).contains(&u1) {
                                return Err(format!("unpaired low surrogate at byte {}", self.pos));
                            } else {
                                char::from_u32(u32::from(u1))
                                    .ok_or_else(|| "invalid unicode scalar".to_owned())?
                                    .len_utf8()
                            };
                            decoded_len = decoded_len
                                .checked_add(ch_len)
                                .ok_or_else(|| "JSON string length overflow".to_owned())?;
                        }
                        _ => {
                            return Err(format!("invalid escape character at byte {}", self.pos));
                        }
                    }
                }
                _ => {
                    self.pos += 1;
                    decoded_len = decoded_len
                        .checked_add(1)
                        .ok_or_else(|| "JSON string length overflow".to_owned())?;
                }
            }
        }
        Err("unterminated JSON string".to_owned())
    }

    /// Scan and validate an RFC 8259 JSON number and return its raw slice.
    fn scan_number(&mut self) -> Result<&'a str, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at byte {}", self.pos)),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid JSON fraction at byte {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid JSON exponent at byte {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(&self.src[start..self.pos])
    }

    /// Validate and skip any JSON value.
    ///
    /// Open containers ride an explicit heap stack reserved against the active
    /// R16 host-memory ledger via [`push_skip_container`] instead of the call
    /// stack, so deeply nested input stays accounted for in the ledger, uses
    /// fallible allocation, and never overflows call-stack frames.
    fn skip_value(&mut self, path: &Path) -> Result<(), ManifestLoadError> {
        // Declare `stack_lease` before `stack` so `stack` drops before its
        // reservation is released on normal return or early error.
        let mut stack_lease = HostMemoryLease::empty();
        // One flag per open container: `true` is an object, `false` an array.
        let mut stack: Vec<bool> = Vec::new();
        let mut expect = SkipExpect::Value;
        loop {
            self.skip_ws();
            match expect {
                SkipExpect::Value => match self.peek() {
                    Some(b'"') => {
                        let _ = self
                            .scan_string()
                            .map_err(|msg| Self::parse_err(path, msg))?;
                        expect = SkipExpect::After;
                    }
                    Some(b't') => {
                        self.expect_literal(b"true")
                            .map_err(|msg| Self::parse_err(path, msg))?;
                        expect = SkipExpect::After;
                    }
                    Some(b'f') => {
                        self.expect_literal(b"false")
                            .map_err(|msg| Self::parse_err(path, msg))?;
                        expect = SkipExpect::After;
                    }
                    Some(b'n') => {
                        self.expect_literal(b"null")
                            .map_err(|msg| Self::parse_err(path, msg))?;
                        expect = SkipExpect::After;
                    }
                    Some(b'-' | b'0'..=b'9') => {
                        let _ = self
                            .scan_number()
                            .map_err(|msg| Self::parse_err(path, msg))?;
                        expect = SkipExpect::After;
                    }
                    Some(b'[') => {
                        self.pos += 1;
                        self.skip_ws();
                        if self.peek() == Some(b']') {
                            self.pos += 1;
                            expect = SkipExpect::After;
                        } else {
                            push_skip_container(&mut stack, &mut stack_lease, path, false)?;
                        }
                    }
                    Some(b'{') => {
                        self.pos += 1;
                        self.skip_ws();
                        if self.peek() == Some(b'}') {
                            self.pos += 1;
                            expect = SkipExpect::After;
                        } else {
                            push_skip_container(&mut stack, &mut stack_lease, path, true)?;
                            expect = SkipExpect::Key;
                        }
                    }
                    _ => {
                        return Err(Self::parse_err(
                            path,
                            format!("unexpected JSON token at byte {}", self.pos),
                        ));
                    }
                },
                SkipExpect::Key => {
                    let _ = self
                        .scan_string()
                        .map_err(|msg| Self::parse_err(path, msg))?;
                    self.expect_byte(b':')
                        .map_err(|msg| Self::parse_err(path, msg))?;
                    expect = SkipExpect::Value;
                }
                SkipExpect::After => {
                    // The innermost open container still owes a separator; it
                    // leaves the stack only when its own closer is consumed,
                    // so later elements of the same container keep their
                    // container to answer against.
                    let Some(&object) = stack.last() else {
                        return Ok(());
                    };
                    match (object, self.peek()) {
                        (false, Some(b',')) => {
                            self.pos += 1;
                            expect = SkipExpect::Value;
                        }
                        (true, Some(b',')) => {
                            self.pos += 1;
                            expect = SkipExpect::Key;
                        }
                        (false, Some(b']')) | (true, Some(b'}')) => {
                            self.pos += 1;
                            stack.pop();
                        }
                        (false, _) => {
                            return Err(Self::parse_err(
                                path,
                                format!("expected ',' or ']' at byte {}", self.pos),
                            ));
                        }
                        (true, _) => {
                            return Err(Self::parse_err(
                                path,
                                format!("expected ',' or '}}' at byte {}", self.pos),
                            ));
                        }
                    }
                }
            }
        }
    }

    fn parse_optional_u64(&mut self, path: &Path) -> Result<Option<u64>, ManifestLoadError> {
        self.skip_ws();
        if matches!(self.peek(), Some(b'-' | b'0'..=b'9')) {
            let text = self
                .scan_number()
                .map_err(|msg| Self::parse_err(path, msg))?;
            if text.bytes().all(|b| b.is_ascii_digit()) {
                return Ok(text.parse::<u64>().ok());
            }
            return Ok(None);
        }
        self.skip_value(path)?;
        Ok(None)
    }

    fn parse_optional_rate(
        &mut self,
        path: &Path,
    ) -> Result<Option<(u32, u32)>, ManifestLoadError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            self.skip_value(path)?;
            return Ok(None);
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(None);
        }
        let first = self.parse_optional_u64(path)?;
        self.skip_ws();
        match self.peek() {
            Some(b']') => {
                self.pos += 1;
                return Ok(None);
            }
            Some(b',') => self.pos += 1,
            _ => {
                return Err(Self::parse_err(
                    path,
                    format!("expected ',' or ']' at byte {}", self.pos),
                ));
            }
        }
        let second = self.parse_optional_u64(path)?;
        self.skip_ws();
        let mut extra = false;
        while self.peek() == Some(b',') {
            extra = true;
            self.pos += 1;
            self.skip_value(path)?;
            self.skip_ws();
        }
        if self.peek() != Some(b']') {
            return Err(Self::parse_err(
                path,
                format!("expected ']' at byte {}", self.pos),
            ));
        }
        self.pos += 1;
        if extra {
            return Ok(None);
        }
        if let (Some(numerator), Some(denominator)) = (first, second) {
            if let (Ok(numerator), Ok(denominator)) =
                (u32::try_from(numerator), u32::try_from(denominator))
            {
                if numerator > 0 && denominator > 0 {
                    return Ok(Some((numerator, denominator)));
                }
            }
        }
        Ok(None)
    }

    fn parse_err(path: &Path, msg: String) -> ManifestLoadError {
        ManifestLoadError::IoOrParse(format!(
            "{OPERATION_NAME}: cannot read {}: {msg}",
            path.display()
        ))
    }

    fn parse_files_object(&mut self, manifest: &mut Manifest) -> Result<(), ManifestLoadError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return self.skip_value(&manifest.path);
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            let name = self
                .scan_string()
                .map_err(|msg| Self::parse_err(&manifest.path, msg))?;
            self.expect_byte(b':')
                .map_err(|msg| Self::parse_err(&manifest.path, msg))?;
            self.skip_ws();
            if self.peek() == Some(b'"') {
                let digest = self
                    .scan_string()
                    .map_err(|msg| Self::parse_err(&manifest.path, msg))?;
                manifest.record_json_entry(name, digest)?;
            } else {
                self.skip_value(&manifest.path)?;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(Self::parse_err(
                        &manifest.path,
                        format!("expected ',' or '}}' at byte {}", self.pos),
                    ));
                }
            }
        }
    }

    fn parse_manifest(mut self, manifest: &mut Manifest) -> Result<(), ManifestLoadError> {
        self.skip_ws();
        if self.peek() == Some(b'{') {
            self.pos += 1;
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
            } else {
                loop {
                    let key = self
                        .scan_string()
                        .map_err(|msg| Self::parse_err(&manifest.path, msg))?;
                    self.expect_byte(b':')
                        .map_err(|msg| Self::parse_err(&manifest.path, msg))?;
                    if key.eq_ascii("files") {
                        self.parse_files_object(manifest)?;
                    } else if key.eq_ascii("rate") {
                        if let Some(rate) = self.parse_optional_rate(&manifest.path)? {
                            manifest.rate = Some(rate);
                        }
                    } else {
                        self.skip_value(&manifest.path)?;
                    }
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            break;
                        }
                        _ => {
                            return Err(Self::parse_err(
                                &manifest.path,
                                format!("expected ',' or '}}' at byte {}", self.pos),
                            ));
                        }
                    }
                }
            }
        } else {
            self.skip_value(&manifest.path)?;
        }
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(Self::parse_err(
                &manifest.path,
                format!("trailing JSON characters at byte {}", self.pos),
            ));
        }
        Ok(())
    }
}

/// The manifest that names the files the operation wrote.
///
/// The manifest is what makes the overwrite policy safe: a file may only be
/// replaced when the manifest still names it and the file on disk still
/// holds what the operation wrote. `files` is declared before `memory_lease`
/// so all owned entry strings drop before their ledger reservation is released.
struct Manifest {
    /// Where the manifest lives.
    path: PathBuf,
    /// The digest of every file the operation wrote.
    files: BTreeMap<String, String>,
    /// Exact sum of `key.capacity() + value.capacity()` across `files`.
    string_bytes: u64,
    /// The rate the written sequence runs at.
    rate: Option<(u32, u32)>,
    /// Active R16 host-memory reservation covering BTreeMap nodes and all
    /// entry strings in `files`.
    memory_lease: HostMemoryLease,
}

impl Manifest {
    /// The manifest of a folder of written pictures.
    fn folder(folder: &Path) -> Manifest {
        Manifest {
            path: folder.join(MANIFEST_NAME),
            files: BTreeMap::new(),
            string_bytes: 0,
            rate: None,
            memory_lease: HostMemoryLease::empty(),
        }
    }

    /// The manifest of a written source file.
    fn file(path: &Path) -> Manifest {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let folder = path.parent().unwrap_or_else(|| Path::new("."));
        Manifest {
            path: folder.join(format!(".{name}.pcx-sequence.json")),
            files: BTreeMap::new(),
            string_bytes: 0,
            rate: None,
            memory_lease: HostMemoryLease::empty(),
        }
    }

    /// Read the manifest, charging the raw file buffer, any escaped parse
    /// temporaries, all entry strings, and full `BTreeMap` node overhead
    /// against the active R16 memory budget before allocation.
    fn load(mut manifest: Manifest) -> Result<Manifest, ManifestLoadError> {
        let mut file = match fs::File::open(&manifest.path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(manifest),
            Err(error) => {
                return Err(ManifestLoadError::IoOrParse(format!(
                    "{OPERATION_NAME}: cannot read {}: {error}",
                    manifest.path.display()
                )));
            }
        };
        let metadata = file.metadata().map_err(|error| {
            ManifestLoadError::IoOrParse(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                manifest.path.display()
            ))
        })?;
        let file_len = metadata.len();
        let len = usize::try_from(file_len).map_err(|_| {
            ManifestLoadError::Budget(format!(
                "{OPERATION_NAME}: manifest {} is too large for memory",
                manifest.path.display()
            ))
        })?;

        // Declare `raw_lease` before `raw` so the file buffer always drops
        // before its ledger reservation is released.
        let mut raw_lease = reserve_host_memory(file_len, 0).map_err(|error| {
            ManifestLoadError::Budget(format!(
                "{OPERATION_NAME}: manifest {}: {error}",
                manifest.path.display()
            ))
        })?;
        let mut raw = Vec::new();
        raw.try_reserve_exact(len).map_err(|error| {
            ManifestLoadError::Allocation(format!(
                "{OPERATION_NAME}: cannot allocate manifest buffer for {}: {error}",
                manifest.path.display()
            ))
        })?;
        raw.resize(len, 0);
        if raw.capacity() as u64 > raw_lease.bytes() {
            raw_lease
                .expand(raw.capacity() as u64 - raw_lease.bytes(), 0)
                .map_err(|error| {
                    ManifestLoadError::Budget(format!(
                        "{OPERATION_NAME}: manifest {}: {error}",
                        manifest.path.display()
                    ))
                })?;
        }
        file.read_exact(&mut raw).map_err(|error| {
            ManifestLoadError::IoOrParse(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                manifest.path.display()
            ))
        })?;

        let parse_result = match std::str::from_utf8(&raw) {
            Ok(text) => JsonScanner::new(text).parse_manifest(&mut manifest),
            Err(error) => Err(ManifestLoadError::IoOrParse(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                manifest.path.display()
            ))),
        };
        drop(raw);
        drop(raw_lease);
        parse_result?;
        Ok(manifest)
    }

    /// Read the manifest when present and valid; return an empty manifest if
    /// missing or malformed so stale/corrupt bookkeeping never blocks creating
    /// an absent output while still refusing to overwrite unverified existing
    /// files. Memory-budget and allocation refusals are propagated truthfully.
    fn load_lenient(manifest: Manifest) -> Result<Manifest, String> {
        let path = manifest.path.clone();
        match Manifest::load(manifest) {
            Ok(loaded) => Ok(loaded),
            Err(ManifestLoadError::Budget(error)) | Err(ManifestLoadError::Allocation(error)) => {
                Err(error)
            }
            Err(ManifestLoadError::IoOrParse(_)) => Ok(Manifest {
                path,
                files: BTreeMap::new(),
                string_bytes: 0,
                rate: None,
                memory_lease: HostMemoryLease::empty(),
            }),
        }
    }

    /// Whether the file is one the operation wrote and still holds what it
    /// wrote.
    fn owns(&self, name: &str, digest: &str) -> bool {
        self.files
            .get(name)
            .is_some_and(|written| written == digest)
    }

    /// Record a parsed JSON `(name, digest)` entry, reserving any escaped-key
    /// temporary, entry string buffers, and full `BTreeMap` node overhead
    /// against the active R16 ledger strictly before every allocation.
    fn record_json_entry(
        &mut self,
        name: JsonStr<'_>,
        digest: JsonStr<'_>,
    ) -> Result<(), ManifestLoadError> {
        let prev_lease = self.memory_lease.bytes();
        let budget_err = |path: &Path, error: String| {
            ManifestLoadError::Budget(format!(
                "{OPERATION_NAME}: manifest {}: {error}",
                path.display()
            ))
        };
        let overflow_err =
            || ManifestLoadError::Budget(format!("{OPERATION_NAME}: manifest size overflow"));

        // If `name` contains JSON escapes, reserve its exact decoded length
        // before allocating and unescaping so the temporary key is fully
        // leased (and moved directly into `self.files` on insert without a
        // second clone).
        let mut escaped_name: Option<String> = None;
        if let JsonStr::Escaped { decoded_len, .. } = name {
            let name_est = u64::try_from(decoded_len).map_err(|_| overflow_err())?;
            self.memory_lease
                .expand(name_est, 0)
                .map_err(|e| budget_err(&self.path, e))?;
            let mut buf = String::new();
            if let Err(error) = buf.try_reserve_exact(decoded_len) {
                self.memory_lease.shrink(prev_lease);
                return Err(ManifestLoadError::Allocation(format!(
                    "{OPERATION_NAME}: cannot allocate manifest key: {error}"
                )));
            }
            name.write_into(&mut buf);
            let name_cap = u64::try_from(buf.capacity()).map_err(|_| overflow_err())?;
            let after_name = prev_lease.checked_add(name_cap).ok_or_else(overflow_err)?;
            if after_name > self.memory_lease.bytes() {
                if let Err(e) = self
                    .memory_lease
                    .expand(after_name - self.memory_lease.bytes(), 0)
                {
                    drop(buf);
                    self.memory_lease.shrink(prev_lease);
                    return Err(budget_err(&self.path, e));
                }
            }
            escaped_name = Some(buf);
        }

        let name_str: &str = match (&escaped_name, name) {
            (Some(buf), _) => buf.as_str(),
            (None, JsonStr::Borrowed(s)) => s,
            (None, JsonStr::Escaped { .. }) => unreachable!(),
        };

        if let Some((_, existing_digest)) = self.files.get_key_value(name_str) {
            let old_digest_cap = existing_digest.capacity() as u64;
            let digest_len = digest.decoded_len();
            let digest_est = u64::try_from(digest_len).map_err(|_| overflow_err())?;
            // Reserve the replacement digest while both `existing_digest` and
            // any `escaped_name` temporary remain live.
            if let Err(e) = self.memory_lease.expand(digest_est, 0) {
                drop(escaped_name);
                self.memory_lease.shrink(prev_lease);
                return Err(budget_err(&self.path, e));
            }
            let mut new_digest = String::new();
            if let Err(error) = new_digest.try_reserve_exact(digest_len) {
                drop(escaped_name);
                self.memory_lease.shrink(prev_lease);
                return Err(ManifestLoadError::Allocation(format!(
                    "{OPERATION_NAME}: cannot allocate manifest digest: {error}"
                )));
            }
            digest.write_into(&mut new_digest);
            let new_digest_cap =
                u64::try_from(new_digest.capacity()).map_err(|_| overflow_err())?;
            if new_digest_cap > digest_est {
                if let Err(e) = self.memory_lease.expand(new_digest_cap - digest_est, 0) {
                    drop(new_digest);
                    drop(escaped_name);
                    self.memory_lease.shrink(prev_lease);
                    return Err(budget_err(&self.path, e));
                }
            }
            if let Some(slot) = self.files.get_mut(name_str) {
                *slot = new_digest;
            }
            drop(escaped_name);
            self.string_bytes = self
                .string_bytes
                .saturating_sub(old_digest_cap)
                .checked_add(new_digest_cap)
                .ok_or_else(overflow_err)?;
            let target_lease = manifest_resident_bytes(self.files.len(), self.string_bytes)
                .map_err(ManifestLoadError::Budget)?;
            self.memory_lease.shrink(target_lease);
            return Ok(());
        }

        let next_len = self.files.len().checked_add(1).ok_or_else(overflow_err)?;
        let curr_node_bytes =
            btree_map_node_bytes(self.files.len()).map_err(ManifestLoadError::Budget)?;
        let next_node_bytes = btree_map_node_bytes(next_len).map_err(ManifestLoadError::Budget)?;
        let node_delta = next_node_bytes.saturating_sub(curr_node_bytes);
        let name_need = if escaped_name.is_some() {
            0
        } else {
            u64::try_from(name.decoded_len()).map_err(|_| overflow_err())?
        };
        let digest_len = digest.decoded_len();
        let digest_need = u64::try_from(digest_len).map_err(|_| overflow_err())?;
        let expand_by = node_delta
            .checked_add(name_need)
            .and_then(|v| v.checked_add(digest_need))
            .ok_or_else(overflow_err)?;
        if let Err(e) = self.memory_lease.expand(expand_by, 0) {
            drop(escaped_name);
            self.memory_lease.shrink(prev_lease);
            return Err(budget_err(&self.path, e));
        }

        let name_owned = match escaped_name {
            Some(buf) => buf,
            None => {
                let mut buf = String::new();
                if let Err(error) = buf.try_reserve_exact(name.decoded_len()) {
                    self.memory_lease.shrink(prev_lease);
                    return Err(ManifestLoadError::Allocation(format!(
                        "{OPERATION_NAME}: cannot allocate manifest key: {error}"
                    )));
                }
                name.write_into(&mut buf);
                buf
            }
        };
        let mut digest_owned = String::new();
        if let Err(error) = digest_owned.try_reserve_exact(digest_len) {
            drop(name_owned);
            self.memory_lease.shrink(prev_lease);
            return Err(ManifestLoadError::Allocation(format!(
                "{OPERATION_NAME}: cannot allocate manifest digest: {error}"
            )));
        }
        digest.write_into(&mut digest_owned);

        let entry_string_bytes = u64::try_from(name_owned.capacity())
            .ok()
            .and_then(|k| u64::try_from(digest_owned.capacity()).ok()?.checked_add(k))
            .ok_or_else(overflow_err)?;
        let new_string_bytes = self
            .string_bytes
            .checked_add(entry_string_bytes)
            .ok_or_else(overflow_err)?;
        let target_lease = manifest_resident_bytes(next_len, new_string_bytes)
            .map_err(ManifestLoadError::Budget)?;
        if target_lease > self.memory_lease.bytes() {
            if let Err(e) = self
                .memory_lease
                .expand(target_lease - self.memory_lease.bytes(), 0)
            {
                drop(digest_owned);
                drop(name_owned);
                self.memory_lease.shrink(prev_lease);
                return Err(budget_err(&self.path, e));
            }
        }
        self.files.insert(name_owned, digest_owned);
        self.string_bytes = new_string_bytes;
        if target_lease < self.memory_lease.bytes() {
            self.memory_lease.shrink(target_lease);
        }
        Ok(())
    }

    /// Record a written file entry while accounting for its heap and BTree
    /// node memory against the active R16 ledger.
    fn record_classified(&mut self, name: &str, digest: &str) -> Result<(), ManifestLoadError> {
        self.record_json_entry(JsonStr::Borrowed(name), JsonStr::Borrowed(digest))
    }

    /// Name a file the operation wrote.
    fn record(&mut self, name: &str, digest: &str) -> Result<(), String> {
        self.record_classified(name, digest)
            .map_err(ManifestLoadError::into_message)
    }

    /// Remove a tracked entry and release its reserved bytes immediately.
    fn remove(&mut self, name: &str) {
        if let Some((key, value)) = self.files.remove_entry(name) {
            let removed = (key.capacity() as u64).saturating_add(value.capacity() as u64);
            drop(key);
            drop(value);
            self.string_bytes = self.string_bytes.saturating_sub(removed);
            if let Ok(target) = manifest_resident_bytes(self.files.len(), self.string_bytes) {
                self.memory_lease.shrink(target);
            }
        }
    }

    /// Stream-write the manifest to disk through a runtime-configurable,
    /// R16-leased write buffer (uncapped in YOLO mode) without building an
    /// intermediate map, JSON DOM, or full string. Returns the effective write
    /// buffer size in bytes.
    fn save(&self, requested_buffer_bytes: u64) -> Result<usize, String> {
        let wire = ManifestWire {
            files: &self.files,
            rate: self
                .rate
                .map(|(numerator, denominator)| [numerator, denominator]),
        };
        let mut counter = ByteCounter(0);
        serde_json::to_writer_pretty(&mut counter, &wire)
            .map_err(|error| format!("{OPERATION_NAME}: cannot write the manifest: {error}"))?;
        let buf_len = resolve_manifest_write_buffer_bytes(
            requested_buffer_bytes,
            crate::memory_budget::shared_mode(),
            crate::memory_budget::shared_io_chunk_bytes(),
            counter.0,
        );

        let nonce = getrandom::u64()
            .map_err(|error| format!("{OPERATION_NAME}: cannot write the manifest: {error}"))?;
        let staging = self
            .path
            .with_file_name(format!(".{MANIFEST_NAME}-{nonce:016x}.tmp"));
        let file = fs::File::create_new(&staging).map_err(|error| {
            format!(
                "{OPERATION_NAME}: cannot write {}: {error}",
                self.path.display()
            )
        })?;
        let write_result: Result<(), String> = (|| {
            let mut writer = BudgetedFileWriter::new(file, buf_len)?;
            serde_json::to_writer_pretty(&mut writer, &wire)
                .map_err(|error| format!("{OPERATION_NAME}: cannot write the manifest: {error}"))?;
            writer.flush().map_err(|error| {
                format!(
                    "{OPERATION_NAME}: cannot write {}: {error}",
                    self.path.display()
                )
            })?;
            Ok(())
        })();
        if let Err(error) = write_result {
            let _ = fs::remove_file(&staging);
            return Err(error);
        }
        if let Err(error) = fs::rename(&staging, &self.path) {
            let _ = fs::remove_file(&staging);
            return Err(format!(
                "{OPERATION_NAME}: cannot write {}: {error}",
                self.path.display()
            ));
        }
        Ok(buf_len)
    }
}

/// The digest of the bytes a file holds.
fn digest(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format_digest(hasher.finalize())
}

/// The digest of a file on disk, streamed to EOF in fixed 64 KiB stack chunks
/// (`DEFAULT_STANDARD_MANIFEST_WRITE_BUFFER_BYTES`, matching the Standard I/O
/// chunk default in `src/conversion_resources.rs` and an exact multiple of the
/// 64-byte SHA-256 block size in FIPS 180-4) so files of any size are hashed
/// without wholesale heap allocation or truncation.
fn digest_file(path: &Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut chunk = [0u8; DEFAULT_STANDARD_MANIFEST_WRITE_BUFFER_BYTES];
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        hasher.update(&chunk[..read]);
    }
    Ok(format_digest(hasher.finalize()))
}

/// Format a SHA-256 digest as lowercase hexadecimal.
fn format_digest(sum: impl AsRef<[u8]>) -> String {
    let mut text = String::with_capacity(64);
    for byte in sum.as_ref() {
        use std::fmt::Write;
        let _ = write!(text, "{byte:02x}");
    }
    text
}

/// Replace the directory entry only after the complete file has been written.
/// Opening the destination directly could truncate a hard link or follow a
/// pre-existing symlink outside the requested directory.
fn publish(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let nonce = getrandom::u64().map_err(|e| std::io::Error::other(e.to_string()))?;
    let staging = path.with_file_name(format!(".pcx-{nonce:016x}.tmp"));
    let mut file = fs::File::create_new(&staging)?;
    let result = file.write_all(bytes);
    drop(file);
    let result = result.and_then(|()| fs::rename(&staging, path));
    if result.is_err() {
        let _ = fs::remove_file(staging);
    }
    result
}

/// Write a file, replacing it only when the operation wrote it before.
fn write_file(
    path: &Path,
    bytes: &[u8],
    overwrite: bool,
    manifest: &mut Manifest,
) -> Result<(), String> {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                path.display()
            ))
        }
        Ok(metadata) => {
            if !metadata.is_file() {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to replace {}: it is not a regular file",
                    path.display()
                ));
            }
            if !overwrite {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to replace {}: the file is already there",
                    path.display()
                ));
            }
            let existing_digest = digest_file(path).map_err(|error| {
                format!("{OPERATION_NAME}: cannot read {}: {error}", path.display())
            })?;
            if !manifest.owns(&name, &existing_digest) {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to destroy {}: it is not a file this operation wrote",
                    path.display()
                ));
            }
        }
    }
    publish(path, bytes)
        .map_err(|error| format!("{OPERATION_NAME}: cannot write {}: {error}", path.display()))?;
    manifest.record(&name, &digest(bytes))?;
    Ok(())
}

/// The number of decimal digits needed to format `number`.
fn decimal_digits(number: u64) -> u64 {
    if number == 0 {
        1
    } else {
        u64::from(number.ilog10()) + 1
    }
}

/// The name a written picture carries.
fn file_name(options: &Options, number: u64) -> Result<String, String> {
    validate_name(&options.prefix, options.digits, number)?;
    Ok(format!(
        "{}{:0width$}.pcx",
        options.prefix,
        number,
        width = options.digits as usize
    ))
}

/// The pictures a sequence holds when it runs at another rate than its source.
struct Rate {
    /// The number of pictures the sequence holds.
    len: usize,
    /// The number of pictures the source holds.
    count: usize,
    /// The source ticks one output picture spans.
    source_ticks: u128,
    /// The output ticks one source picture spans.
    output_ticks: u128,
}

/// The pictures a sequence holds when it runs at another rate than its source.
///
/// The products of two rational rates and a source index can need all 128
/// bits even for representable sequences.
fn rate(count: usize, source: (u32, u32), output: (u32, u32)) -> Result<Rate, String> {
    let source_ticks = u128::from(source.0) * u128::from(output.1);
    let output_ticks = u128::from(output.0) * u128::from(source.1);
    if count == 0 || source_ticks == 0 || output_ticks == 0 {
        return Err(format!(
            "{OPERATION_NAME}: needs pictures and positive frame rates"
        ));
    }
    let written = (count as u128 * output_ticks).div_ceil(source_ticks);
    let len = usize::try_from(written).map_err(|_| "the sequence length overflows".to_owned())?;
    Ok(Rate {
        len,
        count,
        source_ticks,
        output_ticks,
    })
}

impl Rate {
    /// The source picture the output picture at `step` shows.
    fn offset(&self, step: usize) -> usize {
        let numerator = step as u128 * self.source_ticks;
        // Nearest picture when downsampling, hold the current picture when
        // upsampling.
        let rounding = if self.output_ticks < self.source_ticks {
            self.output_ticks / 2
        } else {
            0
        };
        (((numerator + rounding) / self.output_ticks) as usize).min(self.count - 1)
    }
}

/// The greatest common divisor of two whole numbers.
fn greatest_common_divisor(a: u32, b: u32) -> u32 {
    let mut a = a;
    let mut b = b;
    while b != 0 {
        let rest = b;
        b = a % b;
        a = rest;
    }
    a.max(1)
}

/// A rate as the smallest whole numbers that hold it.
fn reduce_rate(rate: (u32, u32)) -> (u32, u32) {
    if rate.0 == 0 || rate.1 == 0 {
        return rate;
    }
    let divisor = greatest_common_divisor(rate.0, rate.1);
    (rate.0 / divisor, rate.1 / divisor)
}

/// The picture of a source frame as the exporter writes it, along with
/// whether converting the source frame into 8-bit samples preserved every
/// sample without loss.
fn frame_to_image(frame: &PrecisionFrame, alpha: AlphaChoice) -> Result<(Image, bool), String> {
    let converted;
    let (picture, mut exact): (&Picture, bool) = match frame {
        PrecisionFrame::Rgb16(picture) => (picture, true),
        PrecisionFrame::Yuv(picture) => {
            converted = picture.to_picture16();
            (&converted, false)
        }
    };
    let rgb = picture.to_rgb24();
    if exact {
        for (pixel, colour) in picture.pixels().iter().enumerate() {
            let r8 = rgb[pixel * 3];
            let g8 = rgb[pixel * 3 + 1];
            let b8 = rgb[pixel * 3 + 2];
            if u16::from(r8) * 257 != colour.r
                || u16::from(g8) * 257 != colour.g
                || u16::from(b8) * 257 != colour.b
            {
                exact = false;
                break;
            }
        }
    }
    let plane = match alpha {
        AlphaChoice::Discard => {
            if exact
                && picture
                    .alpha()
                    .is_some_and(|plane| plane.iter().any(|&sample| sample != u16::MAX))
            {
                exact = false;
            }
            None
        }
        AlphaChoice::Keep => match picture.alpha() {
            Some(plane) => {
                let mut out = Vec::new();
                out.try_reserve_exact(plane.len())
                    .map_err(|e| format!("{OPERATION_NAME}: cannot allocate alpha plane: {e}"))?;
                for &sample in plane {
                    let a8 = (sample >> 8) as u8;
                    if u16::from(a8) * 257 != sample {
                        exact = false;
                    }
                    out.push(a8);
                }
                Some(out)
            }
            None => None,
        },
    };
    let image = Image::new(picture.width(), picture.height(), rgb, plane)?;
    Ok((image, exact))
}

/// The clip reader retains packet indexes and may decode a whole legacy clip
/// before returning. Its fallback holds packed RGB and precision frames
/// together during conversion, plus the source bytes and decoded audio.
fn reader_peak(header: &crate::footage::PrecisionHeader, source_len: u64) -> Result<u64, String> {
    let pixels = header.width as u128 * header.height as u128;
    let count = header.frame_count as u128;
    let frame = pixels * 8 + std::mem::size_of::<PrecisionFrame>() as u128;
    let decoder = 3 * frame;
    if header.supports_streaming {
        bytes(decoder + count * 160 + 2 * frame)
    } else {
        let audio = u128::from(header.estimated_audio_bytes);
        bytes(
            decoder
                + frame
                + 2 * u128::from(source_len)
                + 2 * audio
                + count * (frame + pixels * 3 + 24),
        )
    }
}

/// Per-worker host memory held outside `pcx::encode` during sequence export:
/// one batch frame, one streaming reader cache entry when applicable,
/// `frame_to_image` conversion buffers, and the collected result slot.
fn export_non_encode_slot_bytes(
    header: &crate::footage::PrecisionHeader,
    alpha: AlphaChoice,
) -> Result<u64, String> {
    let pixels = (header.width as u128)
        .checked_mul(header.height as u128)
        .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
    let frame = pixels * 8 + std::mem::size_of::<PrecisionFrame>() as u128;
    let cache_frame = if header.supports_streaming { frame } else { 0 };
    let yuv_conversion = if header.is_native_yuv { frame } else { 0 };
    let image_rgb = pixels * 3;
    let image_alpha = if alpha == AlphaChoice::Keep && header.has_alpha {
        pixels
    } else {
        0
    };
    let result_slot = std::mem::size_of::<Result<(pcx::Encoded, bool, bool), String>>() as u128;
    bytes(frame + cache_frame + yuv_conversion + image_rgb + image_alpha + result_slot)
}

/// Per-worker export memory split into `(non_encode_slot, encode_slot, total_slot)`.
///
/// `non_encode_slot` covers reader cache, batch frame, and RGB/alpha conversion
/// buffers owned by `export`; `encode_slot` covers worst-case concurrent
/// `pcx::encode` scanline/quantise/output leases and live collected `Encoded`
/// results; `total_slot` is their sum used to scale worker concurrency against
/// the active R16 host memory budget.
fn export_slot_bytes(
    header: &crate::footage::PrecisionHeader,
    options: &Options,
) -> Result<(u64, u64, u64), String> {
    let width = u32::try_from(header.width)
        .map_err(|_| format!("{OPERATION_NAME}: picture dimensions overflow"))?;
    let height = u32::try_from(header.height)
        .map_err(|_| format!("{OPERATION_NAME}: picture dimensions overflow"))?;
    let non_encode = export_non_encode_slot_bytes(header, options.alpha)?;
    let encode = pcx::encode_peak_bytes(width, height, options.pixel_format, options.compression)
        .map_err(|e| format!("{OPERATION_NAME}: {e}"))?;
    let total = non_encode
        .checked_add(encode)
        .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
    Ok((non_encode, encode, total))
}

/// Reserve host memory for the output file list and its JSON report paths.
fn reserve_files(options: &Options, len: usize) -> Result<HostMemoryLease, String> {
    let last = u64::from(options.start_number)
        .checked_add(len as u64 - 1)
        .ok_or_else(|| format!("{OPERATION_NAME}: the file number overflows"))?;
    let last_name = file_name(options, last)?;
    let path = options.output.as_os_str().len() + 1 + last_name.len();
    let entry = std::mem::size_of::<PathBuf>() + std::mem::size_of::<Value>() + 3 * path;
    let total = bytes(entry as u128 * len as u128)?;
    reserve_host_memory(total, 0).map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))
}

/// The bytes a working size holds.
fn bytes(value: u128) -> Result<u64, String> {
    u64::try_from(value).map_err(|_| format!("{OPERATION_NAME}: working size overflow"))
}

/// Validate the prefix, padding width, and highest formatted frame number so
/// the resulting filename stays bounded and legal.
fn validate_name(prefix: &str, digits: u32, last_number: u64) -> Result<(), String> {
    if prefix.is_empty()
        || prefix.contains('/')
        || prefix.contains('\\')
        || prefix.contains('\0')
        || prefix == "."
        || prefix == ".."
    {
        return Err(format!(
            "{OPERATION_NAME}: the prefix must be a plain name without a path"
        ));
    }
    #[cfg(windows)]
    let units = prefix.encode_utf16().count();
    #[cfg(not(windows))]
    let units = prefix.len();
    let formatted_digits = u64::from(digits).max(decimal_digits(last_number));
    let total = (units as u64)
        .saturating_add(formatted_digits)
        .saturating_add(".pcx".len() as u64);
    if digits == 0 || digits > MAX_DIGITS || total > MAX_FILENAME_UNITS {
        return Err(format!(
            "{OPERATION_NAME}: prefix and digits must fit a filename (1 to {MAX_DIGITS} digits)"
        ));
    }
    Ok(())
}

fn validate_options(options: &Options) -> Result<(), String> {
    if options.start_number == 0 {
        return Err(format!(
            "{OPERATION_NAME}: start_number must be a positive number"
        ));
    }
    validate_name(
        &options.prefix,
        options.digits,
        u64::from(options.start_number),
    )
}

/// The pictures the exporter reads.
fn selection(
    options: &Options,
    header: &crate::footage::PrecisionHeader,
) -> Result<(Rate, (u32, u32)), String> {
    let first = options.frame_start as usize;
    if first >= header.frame_count {
        return Err(format!(
            "{OPERATION_NAME}: the first picture {first} lies past the end of the source, which holds {} pictures",
            header.frame_count
        ));
    }
    let remaining = header.frame_count - first;
    let count = match options.frame_count {
        0 => remaining,
        n => remaining.min(n as usize),
    };
    let fps = reduce_rate(options.frame_rate.unwrap_or(header.fps));
    let rate = rate(count, header.fps, fps)?;
    Ok((rate, fps))
}

/// Write the pictures of a source as a PCX sequence.
pub fn export(options: &Options) -> Result<Report, String> {
    validate_options(options)?;
    let probe = probe_precision_header(&options.source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot probe the source: {e}"))?;
    let source_len = fs::metadata(&options.source)
        .map_err(|e| e.to_string())?
        .len();
    let mut reader_lease = reserve_host_memory(reader_peak(&probe, source_len)?, 0)
        .map_err(|e| format!("{OPERATION_NAME}: source: {e}"))?;

    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let reader = PrecisionVideoReader::open(
        &options.source,
        topology.resolve_workers(0, probe.frame_count),
    )
    .map_err(|e| format!("{OPERATION_NAME}: cannot read the source: {e}"))?;
    let header = reader.header();
    if (header.width, header.height, header.supports_streaming)
        != (probe.width, probe.height, probe.supports_streaming)
        || (probe.supports_streaming
            && (header.frame_count, header.fps) != (probe.frame_count, probe.fps))
    {
        return Err(format!(
            "{OPERATION_NAME}: source changed during preparation"
        ));
    }
    drop(probe);
    if header.supports_streaming {
        // Admit the largest live packet/decode group before sizing workers
        // against remaining headroom.
        reader_lease
            .expand(reader.decode_group_bytes()?, 0)
            .map_err(|e| format!("{OPERATION_NAME}: source packets: {e}"))?;
    } else {
        let resident = bytes(
            u128::from(reader.cache_resident_bytes())
                + u128::from(header.estimated_audio_bytes)
                + header.frame_count as u128 * std::mem::size_of::<PrecisionFrame>() as u128,
        )?;
        if resident > reader_lease.bytes() {
            reader_lease.expand(resident - reader_lease.bytes(), 0)?;
        } else {
            reader_lease.shrink(resident);
        }
    }

    let (rate, fps) = selection(options, header)?;
    let files_lease = reserve_files(options, rate.len)?;
    let (non_encode_slot, _encode_slot, total_slot) = export_slot_bytes(header, options)?;
    let desired_workers = topology.resolve_workers(0, rate.len).max(1);
    let preferred = bytes(u128::from(total_slot) * desired_workers as u128)?;
    // Atomically admit as many concurrent workers (at least 1, up to
    // `desired_workers`) as fit both non-encode batch buffers and worst-case
    // per-worker `pcx::encode` temporaries + live `Encoded` outputs. Then keep
    // `workers * non_encode_slot` leased here while `pcx::encode` leases its
    // own scanline and output buffers without double-counting.
    let (mut batch_lease, granted) = reserve_host_chunk(preferred, total_slot, total_slot, 0)
        .map_err(|e| format!("{OPERATION_NAME}: encoding: {e}"))?;
    let workers = (granted / total_slot) as usize;
    batch_lease.shrink(bytes(u128::from(non_encode_slot) * workers as u128)?);

    let (width, height) = (header.width as u32, header.height as u32);
    let source_has_alpha = header.has_alpha;

    fs::create_dir_all(&options.output).map_err(|e| {
        format!(
            "{OPERATION_NAME}: cannot open the output folder {}: {e}",
            options.output.display()
        )
    })?;
    let mut manifest = Manifest::load_lenient(Manifest::folder(&options.output))?;

    let mut reader = reader.with_cache_capacity(workers);
    let mut files = Vec::new();
    files
        .try_reserve_exact(rate.len)
        .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
    let mut batch = Vec::new();
    batch
        .try_reserve_exact(workers)
        .map_err(|e| format!("{OPERATION_NAME}: the picture batch: {e}"))?;

    let mut written_names = BTreeSet::new();
    let mut manifest_dirty = false;
    let mut bytes_written = 0u64;
    let mut alpha_written = false;
    let mut exact = true;

    let loop_result: Result<(), String> = (|| {
        while files.len() < rate.len {
            let start = files.len();
            let batch_len = workers.min(rate.len - start);
            batch.clear();
            for step in start..start + batch_len {
                let index = options.frame_start as usize + rate.offset(step);
                batch.push(
                    reader.load_frame(index).map_err(|e| {
                        format!("{OPERATION_NAME}: cannot read picture {index}: {e}")
                    })?,
                );
            }
            let (encoded, _receipt) = compute::parallel_map_workers(
                &topology,
                OPERATION_NAME,
                workers,
                false,
                &batch,
                |frame| -> Result<(pcx::Encoded, bool, bool), String> {
                    let (image, conversion_exact) = frame_to_image(frame, options.alpha)?;
                    let encoded = pcx::encode(&image, options.pixel_format, options.compression)?;
                    // The paletted and the true colour formats carry no alpha
                    // plane, so a picture written with one of them keeps no
                    // alpha channel even when the caller asked for one.
                    let carries_alpha = image.alpha.is_some()
                        && matches!(options.pixel_format, PixelFormat::Rgba32);
                    let frame_exact = conversion_exact && encoded.exact;
                    Ok((encoded, frame_exact, carries_alpha))
                },
            );
            for result in encoded {
                let (encoded, frame_exact, frame_alpha) = result?;
                let number = u64::from(options.start_number) + files.len() as u64;
                let name = file_name(options, number)?;
                let path = try_join_path(&options.output, OsStr::new(&name))?;
                write_file(&path, encoded.bytes(), options.overwrite, &mut manifest)?;
                written_names.insert(name);
                manifest_dirty = true;
                bytes_written = bytes_written
                    .checked_add(encoded.len() as u64)
                    .ok_or_else(|| format!("{OPERATION_NAME}: the byte count overflows"))?;
                alpha_written |= frame_alpha;
                exact &= frame_exact;
                files.push(path);
            }
            if manifest_dirty {
                let _ = manifest.save(options.manifest_write_buffer_bytes)?;
                manifest_dirty = false;
            }
        }
        Ok(())
    })();

    if let Err(err) = loop_result {
        if manifest_dirty {
            let _ = manifest.save(options.manifest_write_buffer_bytes);
        }
        return Err(err);
    }

    // When overwriting an existing sequence with a shorter one, clean up any
    // previously owned trailing `.pcx` files that are still unmodified on disk
    // so folder import does not treat stale frames as current.
    if options.overwrite {
        let mut stale_lease = HostMemoryLease::empty();
        let mut stale_names: Vec<String> = Vec::new();
        let stale_count = manifest
            .files
            .keys()
            .filter(|name| !written_names.contains(*name))
            .count();
        if stale_count > 0 {
            let vec_bytes = bytes(stale_count as u128 * std::mem::size_of::<String>() as u128)?;
            stale_lease
                .expand(vec_bytes, 0)
                .map_err(|e| format!("{OPERATION_NAME}: stale manifest entries: {e}"))?;
            stale_names
                .try_reserve_exact(stale_count)
                .map_err(|e| format!("{OPERATION_NAME}: cannot allocate stale file list: {e}"))?;
            let mut live_bytes =
                bytes(stale_names.capacity() as u128 * std::mem::size_of::<String>() as u128)?;
            sync_host_lease(&mut stale_lease, live_bytes, "stale manifest entries")?;
            for name in manifest
                .files
                .keys()
                .filter(|name| !written_names.contains(*name))
            {
                let name_bytes = u64::try_from(name.len())
                    .map_err(|_| format!("{OPERATION_NAME}: working size overflow"))?;
                stale_lease
                    .expand(name_bytes, 0)
                    .map_err(|e| format!("{OPERATION_NAME}: stale manifest entries: {e}"))?;
                let owned = try_clone_str(name, "stale manifest entry")?;
                live_bytes = live_bytes.saturating_add(owned.capacity() as u64);
                sync_host_lease(&mut stale_lease, live_bytes, "stale manifest entries")?;
                stale_names.push(owned);
            }
        }
        for name in stale_names {
            let is_plain_pcx = !name.contains('/')
                && !name.contains('\\')
                && Path::new(&name)
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("pcx"));
            if !is_plain_pcx {
                continue;
            }
            let stale_path = options.output.join(&name);
            match fs::symlink_metadata(&stale_path) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    manifest.remove(&name);
                }
                Ok(meta) if meta.is_file() => {
                    if let Ok(existing_digest) = digest_file(&stale_path) {
                        if manifest.owns(&name, &existing_digest) {
                            fs::remove_file(&stale_path).map_err(|error| {
                                format!(
                                    "{OPERATION_NAME}: cannot remove stale {}: {error}",
                                    stale_path.display()
                                )
                            })?;
                        }
                    }
                    manifest.remove(&name);
                }
                _ => {
                    manifest.remove(&name);
                }
            }
        }
        drop(stale_lease);
    }

    manifest.rate = Some(fps);
    let manifest_write_buffer_bytes = manifest.save(options.manifest_write_buffer_bytes)?;
    drop(manifest);
    drop(batch);
    drop(reader);
    drop(batch_lease);
    drop(reader_lease);
    Ok(Report {
        action: Action::Export,
        output: options.output.clone(),
        files,
        frames: rate.len,
        width,
        height,
        pixel_format: options.pixel_format,
        compression: options.compression,
        alpha: options.alpha,
        source_has_alpha,
        alpha_written,
        exact,
        fps,
        bytes_written,
        manifest_write_buffer_bytes,
        _files_lease: files_lease,
    })
}

/// Collected PCX paths for an import together with an active R16 host-memory
/// reservation covering the `Vec<PathBuf>` backing array, every path buffer,
/// and its JSON report representation. `paths` is declared before
/// `memory_lease` so the paths drop before their reservation is released.
struct CollectedFiles {
    paths: Vec<PathBuf>,
    memory_lease: HostMemoryLease,
}

/// Initial scratch reservation covering one transient `fs::DirEntry` and its
/// `OsString` filename before a candidate `PathBuf` is reserved or skipped.
///
/// Derived from `std::mem::size_of::<fs::DirEntry>()` +
/// `std::mem::size_of::<OsString>()` + `MAX_FILENAME_UNITS * 3 + 1`: POSIX
/// `<limits.h>` `NAME_MAX` is 255 bytes (256 bytes with NUL), and NTFS allows
/// 255 UTF-16 code units whose worst-case WTF-8 encoding is 3 bytes per BMP
/// unit (RFC 3629) plus NUL. Expanded dynamically via `sync_host_lease` if a
/// filesystem returns a larger `OsString` capacity.
const DIR_ENTRY_SCRATCH_BYTES: u64 = (std::mem::size_of::<fs::DirEntry>()
    + std::mem::size_of::<OsString>()) as u64
    + MAX_FILENAME_UNITS * 3
    + 1;

/// Memory (in bytes) attributed to one collected path outside the `Vec<PathBuf>`
/// slot array given its OS string byte length and allocated capacity: the
/// `PathBuf` heap buffer plus the JSON report `Value` and serialized path
/// copies (matching `reserve_files` on export).
fn collected_path_bytes_for(path_len: usize, path_cap: usize) -> Result<u64, String> {
    let len = path_len as u128;
    let cap = (path_cap as u128).max(len);
    let value_bytes = std::mem::size_of::<Value>() as u128;
    bytes(value_bytes + cap + 2 * len)
}

/// Memory (in bytes) attributed to one collected `PathBuf` outside the
/// `Vec<PathBuf>` slot array.
fn collected_path_entry_bytes(path: &PathBuf) -> Result<u64, String> {
    collected_path_bytes_for(path.as_os_str().len(), path.capacity())
}

/// Construct an owned `PathBuf` from `&Path` using fallible exact reservation.
fn try_clone_path(source: &Path) -> Result<PathBuf, String> {
    let raw = source.as_os_str();
    let mut os = OsString::new();
    os.try_reserve_exact(raw.len())
        .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
    os.push(raw);
    Ok(PathBuf::from(os))
}

/// Construct `dir.join(file_name)` using fallible exact reservation so no
/// reallocation occurs after reserving `dir.len() + 1 + file_name.len()`.
fn try_join_path(dir: &Path, file_name: &OsStr) -> Result<PathBuf, String> {
    let est_len = dir
        .as_os_str()
        .len()
        .checked_add(1)
        .and_then(|v| v.checked_add(file_name.len()))
        .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
    let mut os = OsString::new();
    os.try_reserve_exact(est_len)
        .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
    let mut path = PathBuf::from(os);
    path.push(dir);
    path.push(file_name);
    Ok(path)
}

/// The PCX files of a folder, or the one file that was named, enumerated and
/// retained within the active R16 memory budget. Every candidate `PathBuf` is
/// reserved against the ledger before allocation.
fn collect_pcx_files(source: &Path) -> Result<CollectedFiles, String> {
    let metadata = fs::symlink_metadata(source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
    let mut memory_lease = HostMemoryLease::empty();
    let mut paths: Vec<PathBuf> = Vec::new();
    if !metadata.is_dir() {
        let source_len = source.as_os_str().len();
        let est_entry_bytes = collected_path_bytes_for(source_len, source_len)?;
        let vec_bytes = bytes(std::mem::size_of::<PathBuf>() as u128)?;
        let total = est_entry_bytes
            .checked_add(vec_bytes)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
        // Reserve before allocating either `single: PathBuf` or `paths`.
        memory_lease
            .expand(total, 0)
            .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
        let single = try_clone_path(source)?;
        let entry_bytes = collected_path_entry_bytes(&single)?;
        paths
            .try_reserve_exact(1)
            .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
        let live_vec_bytes =
            bytes(paths.capacity() as u128 * std::mem::size_of::<PathBuf>() as u128)?;
        let live_total = entry_bytes
            .checked_add(live_vec_bytes)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
        if let Err(err) = sync_host_lease(&mut memory_lease, live_total, "the file list") {
            drop(single);
            drop(paths);
            return Err(err);
        }
        paths.push(single);
        return Ok(CollectedFiles {
            paths,
            memory_lease,
        });
    }

    // Reserve scratch headroom covering the transient `DirEntry` / `OsString`
    // filename while enumerating entries. Declared before `entries` so the
    // iterator drops before its scratch lease releases.
    let mut entry_scratch_lease = reserve_host_memory(DIR_ENTRY_SCRATCH_BYTES, 0)
        .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
    let entries = fs::read_dir(source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
    let dir_len = source.as_os_str().len();
    let mut live_entry_bytes = 0u64;
    for entry in entries {
        let entry = entry
            .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
        let file_name = entry.file_name();
        let file_name_cap = file_name.capacity() as u64;
        if file_name_cap > entry_scratch_lease.bytes() {
            if let Err(err) =
                sync_host_lease(&mut entry_scratch_lease, file_name_cap, "the file list")
            {
                drop(file_name);
                return Err(err);
            }
        }
        if !Path::new(&file_name)
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("pcx"))
        {
            continue;
        }
        if paths.len() == paths.capacity() {
            let old_cap = paths.capacity();
            let next_cap = if old_cap == 0 {
                1
            } else {
                old_cap
                    .checked_mul(2)
                    .ok_or_else(|| format!("{OPERATION_NAME}: the file list overflows"))?
            };
            let new_vec_bytes = bytes(next_cap as u128 * std::mem::size_of::<PathBuf>() as u128)?;
            // Reserve the new backing array while the old array is still live
            // so transient reallocation peak stays inside the budget.
            memory_lease
                .expand(new_vec_bytes, 0)
                .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
            paths
                .try_reserve_exact(next_cap - paths.len())
                .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
            let live_vec_bytes =
                bytes(paths.capacity() as u128 * std::mem::size_of::<PathBuf>() as u128)?;
            let live_total = live_entry_bytes
                .checked_add(live_vec_bytes)
                .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
            sync_host_lease(&mut memory_lease, live_total, "the file list")?;
        }
        let est_path_len = dir_len
            .checked_add(1)
            .and_then(|v| v.checked_add(file_name.len()))
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
        let est_entry_bytes = collected_path_bytes_for(est_path_len, est_path_len)?;
        // Reserve the candidate `PathBuf` bytes strictly BEFORE allocating the
        // joined `PathBuf`, so failures never allocate an unleased path.
        memory_lease
            .expand(est_entry_bytes, 0)
            .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
        let path = try_join_path(source, &file_name)?;
        drop(file_name);
        let entry_bytes = collected_path_entry_bytes(&path)?;
        let next_entry_bytes = live_entry_bytes
            .checked_add(entry_bytes)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
        let live_vec_bytes =
            bytes(paths.capacity() as u128 * std::mem::size_of::<PathBuf>() as u128)?;
        let live_total = next_entry_bytes
            .checked_add(live_vec_bytes)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
        if let Err(err) = sync_host_lease(&mut memory_lease, live_total, "the file list") {
            drop(path);
            return Err(err);
        }
        live_entry_bytes = next_entry_bytes;
        paths.push(path);
    }
    drop(entry_scratch_lease);
    // Directory entry paths are unique, so unstable sort matches stable sort
    // identically without auxiliary heap allocation.
    paths.sort_unstable();
    Ok(CollectedFiles {
        paths,
        memory_lease,
    })
}

/// The pictures of one PCX file, bounded by the configured memory budget.
///
/// The encoded file buffer is reserved against the active R16 memory budget
/// before allocating or reading the file (matching the preview path's
/// `reserve_file_within_budget`) and remains leased while `pcx::decode`
/// reserves and fills its decoded picture buffers.
fn read_pcx(path: &Path) -> Result<pcx::Decoded, String> {
    pcx::decode_file(path).map_err(|e| format!("{OPERATION_NAME}: {e}"))
}

/// The bytes one picture's import sample holds.
fn sample_bytes(image: &pcx::Image) -> Result<usize, String> {
    image
        .pixels()
        .checked_mul(8)
        .ok_or_else(|| format!("{OPERATION_NAME}: the frame sample size overflows"))
}

/// The samples of one picture as the imported source carries them.
fn source_sample(image: &pcx::Image) -> Result<Vec<u8>, String> {
    let mut sample = Vec::new();
    sample
        .try_reserve_exact(sample_bytes(image)?)
        .map_err(|e| format!("{OPERATION_NAME}: cannot allocate the frame sample: {e}"))?;
    for pixel in 0..image.pixels() {
        let alpha = image.alpha.as_ref().map_or(255, |plane| plane[pixel]);
        let colour = image.colour(pixel);
        sample.extend_from_slice(&(u16::from(alpha) * 257).to_be_bytes());
        sample.extend_from_slice(&(u16::from(colour[0]) * 257).to_be_bytes());
        sample.extend_from_slice(&(u16::from(colour[1]) * 257).to_be_bytes());
        sample.extend_from_slice(&(u16::from(colour[2]) * 257).to_be_bytes());
    }
    Ok(sample)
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

/// Read a PCX sequence back as a source the product can use.
pub fn import(options: &Options) -> Result<Report, String> {
    let collected = collect_pcx_files(&options.source)?;
    let paths = &collected.paths;
    if paths.is_empty() {
        return Err(format!(
            "{OPERATION_NAME}: {} holds no PCX pictures",
            options.source.display()
        ));
    }
    // Load bookkeeping manifests leniently so a malformed sidecar never blocks
    // creating a new absent destination or reading valid PCX files, while still
    // refusing to overwrite any unverified pre-existing destination file and
    // enforcing the active R16 memory budget on manifest reads.
    let output_exists = match fs::symlink_metadata(&options.output) {
        Ok(_) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            return Err(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                options.output.display()
            ))
        }
    };
    let mut manifest = if output_exists {
        Manifest::load_lenient(Manifest::file(&options.output))?
    } else {
        Manifest::file(&options.output)
    };
    // A folder of written pictures carries the rate the sequence runs at in
    // its own manifest; a caller who names another rate still wins. Release
    // the source manifest reservation immediately after reading its rate.
    let written_rate = if options.frame_rate.is_none() && options.source.is_dir() {
        let written = Manifest::load_lenient(Manifest::folder(&options.source))?;
        let rate = written.rate;
        drop(written);
        rate
    } else {
        None
    };
    let fps = options
        .frame_rate
        .or(written_rate)
        .or(manifest.rate)
        .map(reduce_rate)
        .unwrap_or(DEFAULT_RATE);

    let (width, height, pixel_format, compression, alpha_written) = {
        let first = read_pcx(&paths[0])?;
        let image = first.image();
        (
            image.width,
            image.height,
            first.format,
            first.compression,
            image.alpha.is_some(),
        )
    };

    let staging = staging_path(&options.output)?;
    let mut staging_guard = StagingGuard(Some(staging.clone()));
    let mut writer =
        Mp4Writer::create_exclusive(&staging, width, height, fps.0, &MediaTags::default(), &[])
            .map_err(|e| {
                format!(
                    "{OPERATION_NAME}: cannot write {}: {e}",
                    options.output.display()
                )
            })?;
    writer.set_picture_rate(fps.0, fps.1).map_err(|e| {
        format!(
            "{OPERATION_NAME}: cannot write {}: {e}",
            options.output.display()
        )
    })?;
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());

    let mut bytes_written = 0u64;
    for path in paths {
        let decoded = read_pcx(path)?;
        let image = decoded.image();
        if image.width != width || image.height != height {
            return Err(format!(
                "{OPERATION_NAME}: {}: the picture is {} x {}, the sequence is {width} x {height}",
                path.display(),
                image.width,
                image.height
            ));
        }
        if decoded.format != pixel_format {
            return Err(format!(
                "{OPERATION_NAME}: {}: the picture is a {} picture, the sequence is a {} picture",
                path.display(),
                decoded.format.name(),
                pixel_format.name()
            ));
        }
        let sample_len = sample_bytes(image)?;
        // The sample buffer lives as long as the picture that filled it, so it
        // is reserved against the shared R16 memory ledger for that lifetime.
        let _sample_lease = reserve_host_memory(sample_len as u64, 0)
            .map_err(|e| format!("{OPERATION_NAME}: {}: {e}", path.display()))?;
        let sample = source_sample(image)?;
        writer
            .write_video_sample(&sample, true)
            .map_err(|e| format!("{OPERATION_NAME}: cannot write {}: {e}", path.display()))?;
        bytes_written = bytes_written
            .checked_add(sample.len() as u64)
            .ok_or_else(|| format!("{OPERATION_NAME}: the byte count overflows"))?;
    }
    writer.finish().map_err(|e| {
        format!(
            "{OPERATION_NAME}: cannot write {}: {e}",
            options.output.display()
        )
    })?;

    let name = options
        .output
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    match fs::symlink_metadata(&options.output) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                options.output.display()
            ));
        }
        Ok(metadata) => {
            if !metadata.is_file() {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to replace {}: it is not a regular file",
                    options.output.display()
                ));
            }
            if !options.overwrite {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to replace {}: the file is already there",
                    options.output.display()
                ));
            }
            let existing_digest = digest_file(&options.output).map_err(|error| {
                format!(
                    "{OPERATION_NAME}: cannot read {}: {error}",
                    options.output.display()
                )
            })?;
            if !manifest.owns(&name, &existing_digest) {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to destroy {}: it is not a file this operation wrote",
                    options.output.display()
                ));
            }
        }
    }
    fs::rename(&staging, &options.output).map_err(|error| {
        format!(
            "{OPERATION_NAME}: cannot write {}: {error}",
            options.output.display()
        )
    })?;
    staging_guard.0 = None;
    let written_digest = digest_file(&options.output).map_err(|error| {
        format!(
            "{OPERATION_NAME}: cannot read {}: {error}",
            options.output.display()
        )
    })?;
    manifest.record(&name, &written_digest)?;
    manifest.rate = Some(fps);
    let manifest_write_buffer_bytes = manifest.save(options.manifest_write_buffer_bytes)?;
    drop(manifest);

    let frames = collected.paths.len();
    let CollectedFiles {
        paths,
        memory_lease,
    } = collected;
    Ok(Report {
        action: Action::Import,
        output: options.output.clone(),
        files: paths,
        frames,
        width,
        height,
        pixel_format,
        compression,
        alpha: AlphaChoice::Keep,
        source_has_alpha: alpha_written,
        alpha_written,
        exact: true,
        fps,
        bytes_written,
        manifest_write_buffer_bytes,
        _files_lease: memory_lease,
    })
}

/// The file the imported source is written to before it takes the place of
/// the file the caller named.
fn staging_path(output: &Path) -> Result<PathBuf, String> {
    let nonce = getrandom::u64().map_err(|error| {
        format!(
            "{OPERATION_NAME}: cannot write {}: {error}",
            output.display()
        )
    })?;
    let name = output
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "source".to_owned());
    Ok(output.with_file_name(format!(".{name}-{nonce:016x}.tmp")))
}

/// The action the request names.
fn parse_action(text: &str) -> Option<Action> {
    match text {
        "export" => Some(Action::Export),
        "import" => Some(Action::Import),
        _ => None,
    }
}

/// The pixel format the request names.
fn parse_pixel_format(text: &str) -> Option<PixelFormat> {
    match text {
        "palette8" => Some(PixelFormat::Palette8),
        "rgb24" => Some(PixelFormat::Rgb24),
        "rgba32" => Some(PixelFormat::Rgba32),
        _ => None,
    }
}

/// The way the picture data is stored.
fn parse_compression(text: &str) -> Option<Compression> {
    match text {
        "rle" => Some(Compression::Rle),
        "none" => Some(Compression::None),
        _ => None,
    }
}

/// What happens to the alpha channel.
fn parse_alpha_choice(text: &str) -> Option<AlphaChoice> {
    match text {
        "keep" => Some(AlphaChoice::Keep),
        "discard" => Some(AlphaChoice::Discard),
        _ => None,
    }
}

/// The options the request asks for.
fn settings(request: &Value) -> Result<Options, String> {
    let text = |key: &str| -> Result<Option<&str>, String> {
        request
            .get(key)
            .map(|value| {
                value
                    .as_str()
                    .map(str::trim)
                    .ok_or_else(|| format!("{OPERATION_NAME}: {key} must be text"))
            })
            .transpose()
    };
    let number = |key: &str, default: u32| -> Result<u32, String> {
        match request.get(key) {
            None => Ok(default),
            Some(value) => value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| {
                    format!("{OPERATION_NAME}: {key} must be an unsigned 32-bit integer")
                }),
        }
    };
    let action = text("action")?.unwrap_or("export");
    let pixel_format = text("pixel_format")?.unwrap_or("rgb24");
    let compression = text("compression")?.unwrap_or("rle");
    let alpha = text("alpha")?.unwrap_or("keep");
    let options = Options {
        action: parse_action(action).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} action {action}; expected one of {}",
                ACTIONS.join(", ")
            )
        })?,
        pixel_format: parse_pixel_format(pixel_format).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} pixel format {pixel_format}; expected one of {}",
                PIXEL_FORMATS.join(", ")
            )
        })?,
        compression: parse_compression(compression).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} compression {compression}; expected one of {}",
                COMPRESSIONS.join(", ")
            )
        })?,
        alpha: parse_alpha_choice(alpha).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} alpha choice {alpha}; expected one of {}",
                ALPHA_MODES.join(", ")
            )
        })?,
        frame_start: number("frame_start", 0)?,
        frame_count: number("frame_count", 0)?,
        frame_rate: text("frame_rate")?
            .filter(|rate| !rate.is_empty())
            .map(|rate| {
                crate::autopilot::parse_frame_rate(rate).ok_or_else(|| {
                    format!("{OPERATION_NAME}: invalid frame rate {rate}")
                })
            })
            .transpose()?,
        prefix: text("prefix")?
            .filter(|prefix| !prefix.is_empty())
            .unwrap_or(DEFAULT_PREFIX)
            .to_owned(),
        start_number: number("start_number", DEFAULT_START_NUMBER)?,
        digits: number("digits", DEFAULT_DIGITS)?,
        overwrite: match request.get("overwrite") {
            None => Ok(false),
            Some(value) => value.as_bool().ok_or_else(|| {
                format!("{OPERATION_NAME}: overwrite must be true or false")
            }),
        }?,
        manifest_write_buffer_bytes: match request.get("manifest_write_buffer_bytes") {
            None => Ok(0),
            Some(value) => value.as_u64().ok_or_else(|| {
                format!(
                    "{OPERATION_NAME}: manifest_write_buffer_bytes must be an unsigned 64-bit integer"
                )
            }),
        }?,
        ..Options::default()
    };
    validate_options(&options)?;
    Ok(options)
}

/// Check the request without running the operation.
pub(crate) fn validate_defaults(request: &Value) -> Result<(), String> {
    settings(request).map(|_| ())
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<Options, String> {
    let path = |key: &str| {
        request
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| format!("{OPERATION_NAME}: needs a {key} path"))
    };
    Ok(Options {
        source: path("source")?,
        output: path("output")?,
        ..settings(request)?
    })
}

/// Run the operation for a request and return a leased [`ReportJson`] whose
/// R16 host-memory reservation stays active for the full lifetime of the
/// serialized report data.
pub fn operation(request: &Value) -> Result<ReportJson, String> {
    let options = options_from_request(request)?;
    let report = match options.action {
        Action::Export => export(&options)?,
        Action::Import => import(&options)?,
    };
    report.into_json()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_choice_is_refused() {
        assert!(parse_action("copy").is_none());
        assert!(parse_pixel_format("jpeg").is_none());
        assert!(parse_compression("zip").is_none());
        assert!(parse_alpha_choice("mix").is_none());
        assert_eq!(parse_action("export"), Some(Action::Export));
        assert_eq!(parse_pixel_format("rgba32"), Some(PixelFormat::Rgba32));
    }

    #[test]
    fn a_prefix_that_names_a_path_is_refused() {
        assert!(validate_name("../", 4, 1).is_err());
        assert!(validate_name("dir/", 4, 1).is_err());
        assert!(validate_name("", 4, 1).is_err());
        assert!(validate_name("frame", 0, 1).is_err());
        assert!(validate_name("frame", 4, 1).is_ok());
    }

    #[test]
    fn validate_name_accepts_normal_start_numbers_and_bounds_digits() {
        assert!(validate_name("frame", 4, 300).is_ok());
        assert!(validate_name("frame", 4, 1_000_000).is_ok());
        assert!(validate_name("frame", 246, 1).is_ok());
        assert!(validate_name("frame", 247, 1).is_err());
        assert!(validate_name("frame", u32::MAX, 1).is_err());

        let mut opts = Options::default();
        opts.prefix = "frame".to_owned();
        opts.digits = 4;
        assert_eq!(file_name(&opts, 300).unwrap(), "frame0300.pcx");

        opts.digits = u32::MAX;
        assert!(
            file_name(&opts, 1).is_err(),
            "extreme digits width must be refused before formatting"
        );
    }

    #[test]
    fn a_rate_holds_the_pictures_it_samples() {
        let held = rate(4, (25, 1), (25, 1)).unwrap();
        assert_eq!(held.len, 4);
        assert_eq!(held.offset(0), 0);
        assert_eq!(held.offset(3), 3);
        let doubled = rate(4, (25, 1), (50, 1)).unwrap();
        assert_eq!(doubled.len, 8);
        assert_eq!(doubled.offset(7), 3);
        assert!(rate(0, (25, 1), (25, 1)).is_err());
    }

    #[test]
    fn export_slot_budget_scales_with_workers_and_includes_encode_peak() {
        let streaming = crate::footage::PrecisionHeader {
            width: 256,
            height: 128,
            fps: (24, 1),
            frame_count: 8,
            bit_depth: 16,
            chroma: disc_library::time_remap::ChromaSubsampling::Yuv444,
            has_alpha: true,
            color: disc_library::time_remap::ColorMetadata::default(),
            color_explicit: false,
            icc_profile: None,
            is_native_yuv: false,
            audio_tracks: 0,
            audio_track_estimated_bytes: Vec::new(),
            audio_track_compressed_bytes: Vec::new(),
            audio_track_decode_peak_bytes: Vec::new(),
            estimated_audio_bytes: 0,
            supports_streaming: true,
            presentation_ns: None,
        };
        let mut opts = Options::default();
        opts.pixel_format = PixelFormat::Rgba32;
        opts.compression = Compression::Rle;
        opts.alpha = AlphaChoice::Keep;

        let (non_encode, encode, total) =
            export_slot_bytes(&streaming, &opts).expect("slot bytes compute");
        let expected_encode =
            pcx::encode_peak_bytes(256, 128, PixelFormat::Rgba32, Compression::Rle)
                .expect("encode peak computes");
        assert_eq!(encode, expected_encode);
        assert_eq!(total, non_encode + encode);
        assert!(
            non_encode >= 2 * (256u64 * 128 * 8) + (256u64 * 128 * 4),
            "streaming slot covers cache frame, batch frame, and RGBA conversion buffers"
        );

        // Non-streaming clip already holds all decoded frames in reader_lease,
        // so its per-worker non-encode slot excludes streaming cache duplication.
        let mut loaded = streaming.clone();
        loaded.supports_streaming = false;
        let (loaded_non_encode, loaded_encode, loaded_total) =
            export_slot_bytes(&loaded, &opts).expect("loaded slot bytes compute");
        assert_eq!(loaded_encode, expected_encode);
        assert!(loaded_non_encode < non_encode);
        assert_eq!(loaded_total, loaded_non_encode + loaded_encode);

        // Multi-worker reservation scales linearly with worker count.
        assert_eq!(total * 4, (non_encode + encode) * 4);
    }

    #[test]
    fn manifest_load_record_and_save_are_accounted_against_memory_budget() {
        use crate::memory_budget::{
            apply_shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling, ResourceMode,
            SharedBudgetTestGuard,
        };

        let _budget_guard = SharedBudgetTestGuard::lock();
        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let scratch_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("pcx-manifest-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch_dir);
        fs::create_dir_all(&scratch_dir).expect("scratch dir created");
        let _cleanup = CleanupDir(scratch_dir.clone());

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024 * 1024),
            reserve: None,
        });
        let base = shared_reserved_host_bytes();

        // Build and save a 400-entry manifest under roomy budget.
        let mut manifest = Manifest::folder(&scratch_dir);
        let dummy_digest = "a".repeat(64);
        for i in 0..400u32 {
            manifest
                .record(&format!("frame{i:06}.pcx"), &dummy_digest)
                .expect("record succeeds in roomy budget");
        }
        manifest.rate = Some((24, 1));
        let manifest_leased = manifest.memory_lease.bytes();
        assert!(manifest_leased > 400 * 100);
        assert_eq!(shared_reserved_host_bytes(), base + manifest_leased);
        manifest.save(0).expect("save succeeds in roomy budget");
        let on_disk_len = fs::metadata(&manifest.path).expect("manifest exists").len();
        assert!(on_disk_len > 30_000, "manifest file size is {on_disk_len}");

        // Tightening the ceiling to exact manifest_leased refuses save's write buffer.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + manifest_leased),
            reserve: None,
        });
        let save_err = manifest
            .save(0)
            .expect_err("Manifest::save must refuse when write buffer exceeds headroom");
        assert!(
            save_err.contains("memory budget"),
            "save refusal names memory budget: {save_err}"
        );
        // Dropping manifest releases its entire lease cleanly.
        drop(manifest);
        assert_eq!(shared_reserved_host_bytes(), base);

        // Manifest::load refuses when ceiling < on_disk_len and propagates via load_lenient.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + on_disk_len / 2),
            reserve: None,
        });
        let load_err = Manifest::load_lenient(Manifest::folder(&scratch_dir))
            .err()
            .expect("load_lenient must propagate memory-budget refusal");
        assert!(
            load_err.contains("memory budget"),
            "load refusal names memory budget: {load_err}"
        );
        assert_eq!(shared_reserved_host_bytes(), base);

        // Ceiling covering file size alone but not file + entries also refuses cleanly.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + on_disk_len + 1024),
            reserve: None,
        });
        let entries_err = Manifest::load_lenient(Manifest::folder(&scratch_dir))
            .err()
            .expect("load_lenient must refuse when file + parsed entries exceed ceiling");
        assert!(
            entries_err.contains("memory budget"),
            "entry refusal names memory budget: {entries_err}"
        );
        assert_eq!(shared_reserved_host_bytes(), base);

        // Roomy Standard ceiling loads cleanly, preserves entries & rate, and releases on drop.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024 * 1024),
            reserve: None,
        });
        let mut loaded =
            Manifest::load_lenient(Manifest::folder(&scratch_dir)).expect("roomy load succeeds");
        assert_eq!(loaded.files.len(), 400);
        assert_eq!(loaded.rate, Some((24, 1)));
        assert_eq!(
            shared_reserved_host_bytes(),
            base + loaded.memory_lease.bytes()
        );
        loaded.remove("frame000000.pcx");
        assert_eq!(loaded.files.len(), 399);
        drop(loaded);
        assert_eq!(shared_reserved_host_bytes(), base);

        // Small corrupt JSON sidecar still falls back leniently when within budget.
        let corrupt_dir = scratch_dir.join("corrupt");
        fs::create_dir_all(&corrupt_dir).expect("corrupt dir created");
        fs::write(corrupt_dir.join(MANIFEST_NAME), "{not-valid-json").expect("corrupt written");
        let empty = Manifest::load_lenient(Manifest::folder(&corrupt_dir))
            .expect("small corrupt manifest still falls back leniently");
        assert!(empty.files.is_empty());
        drop(empty);
        assert_eq!(shared_reserved_host_bytes(), base);

        // YOLO mode loads and saves uncapped even with a 1-byte ceiling.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: None,
        });
        let yolo_loaded = Manifest::load_lenient(Manifest::folder(&scratch_dir))
            .expect("YOLO loads large manifest uncapped");
        assert_eq!(yolo_loaded.files.len(), 400);
        yolo_loaded.save(0).expect("YOLO saves manifest uncapped");
        drop(yolo_loaded);
        assert_eq!(shared_reserved_host_bytes(), base);
    }

    #[test]
    fn collect_pcx_files_accounts_for_large_folder_against_memory_budget() {
        use crate::memory_budget::{
            apply_shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling, ResourceMode,
            SharedBudgetTestGuard,
        };

        let _budget_guard = SharedBudgetTestGuard::lock();
        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let scratch_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("pcx-collect-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch_dir);
        fs::create_dir_all(&scratch_dir).expect("scratch dir created");
        let _cleanup = CleanupDir(scratch_dir.clone());

        for i in 0..400u32 {
            fs::write(scratch_dir.join(format!("frame{i:06}.pcx")), b"pcx")
                .expect("fixture file created");
        }

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024 * 1024),
            reserve: None,
        });
        let base = shared_reserved_host_bytes();

        let roomy = collect_pcx_files(&scratch_dir).expect("roomy collection succeeds");
        assert_eq!(roomy.paths.len(), 400);
        let leased = roomy.memory_lease.bytes();
        assert!(
            leased > 400 * 100,
            "leased bytes ({leased}) must cover all 400 paths"
        );
        assert_eq!(shared_reserved_host_bytes(), base + leased);
        drop(roomy);
        assert_eq!(shared_reserved_host_bytes(), base);

        // Tight Standard ceiling refuses mid-enumeration and releases all leases.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + leased / 4),
            reserve: None,
        });
        let err = collect_pcx_files(&scratch_dir)
            .err()
            .expect("tight ceiling must refuse large folder collection");
        assert!(
            err.contains("the file list") && err.contains("memory budget"),
            "refusal must name file list and memory budget: {err}"
        );
        assert_eq!(shared_reserved_host_bytes(), base);

        // YOLO mode lifts finite cap while truthfully recording and releasing the lease.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: None,
        });
        let yolo = collect_pcx_files(&scratch_dir).expect("YOLO collects uncapped");
        assert_eq!(yolo.paths.len(), 400);
        assert_eq!(
            shared_reserved_host_bytes(),
            base + yolo.memory_lease.bytes()
        );
        drop(yolo);
        assert_eq!(shared_reserved_host_bytes(), base);
    }

    #[test]
    fn btree_map_node_overhead_is_reserved_before_first_insert_and_across_splits() {
        use crate::memory_budget::{
            apply_shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling, ResourceMode,
            SharedBudgetTestGuard,
        };

        let _budget_guard = SharedBudgetTestGuard::lock();

        let node_size = btree_node_bytes() as u64;
        assert!(
            node_size >= 512,
            "single BTreeMap<String, String> node reservation ({node_size}) must cover a full node"
        );
        assert_eq!(btree_map_node_bytes(0).unwrap(), 0);
        assert_eq!(btree_map_node_bytes(1).unwrap(), node_size);
        assert_eq!(btree_map_node_bytes(6).unwrap(), 2 * node_size);
        assert_eq!(btree_map_node_bytes(11).unwrap(), 3 * node_size);
        assert_eq!(btree_map_node_bytes(12).unwrap(), 3 * node_size);

        let base = shared_reserved_host_bytes();
        // A ceiling that covers only the old per-entry formula (128 + strings)
        // but NOT a full BTreeMap leaf/internal node must refuse the very first insert.
        let key = "frame0001.pcx";
        let digest = "b".repeat(64);
        let strings_only = (key.len() + digest.len()) as u64;
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + strings_only + 256),
            reserve: None,
        });
        let mut manifest = Manifest::folder(Path::new("."));
        let err = manifest
            .record(key, &digest)
            .expect_err("first insert must fail when ceiling cannot fit full BTreeMap node");
        assert!(err.contains("memory budget"), "unexpected error: {err}");
        assert!(manifest.files.is_empty());
        assert_eq!(manifest.memory_lease.bytes(), 0);
        assert_eq!(shared_reserved_host_bytes(), base);

        // Raising the ceiling to cover the full node + strings admits the insert.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + node_size + strings_only + 64),
            reserve: None,
        });
        manifest
            .record(key, &digest)
            .expect("first insert succeeds once full BTreeMap node fits");
        assert!(manifest.memory_lease.bytes() >= node_size + strings_only);
        assert_eq!(
            shared_reserved_host_bytes(),
            base + manifest.memory_lease.bytes()
        );

        // Updating an existing key reserves replacement digest while both old and new live,
        // then shrinks cleanly to exact resident bytes.
        let long_digest = "c".repeat(256);
        let update_err = manifest
            .record(key, &long_digest)
            .expect_err("update must refuse when old + new digest exceed ceiling");
        assert!(update_err.contains("memory budget"), "{update_err}");
        assert_eq!(
            manifest.files.get(key).map(String::as_str),
            Some(digest.as_str())
        );

        // Removing the final entry releases both string and node reservations to zero.
        manifest.remove(key);
        assert!(manifest.files.is_empty());
        assert_eq!(manifest.memory_lease.bytes(), 0);
        assert_eq!(shared_reserved_host_bytes(), base);

        // Splitting across 30 entries tracks node growth monotonically and releases cleanly.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + 1024 * 1024),
            reserve: None,
        });
        for i in 0..30u32 {
            manifest
                .record(&format!("frame{i:04}.pcx"), &digest)
                .expect("split insert succeeds");
        }
        assert!(
            manifest.memory_lease.bytes() >= btree_map_node_bytes(30).unwrap() + 30 * strings_only
        );
        drop(manifest);
        assert_eq!(shared_reserved_host_bytes(), base);
    }

    #[test]
    fn escaped_manifest_strings_are_reserved_before_allocation() {
        use crate::memory_budget::{
            apply_shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling, ResourceMode,
            SharedBudgetTestGuard,
        };

        let _budget_guard = SharedBudgetTestGuard::lock();
        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let scratch_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("pcx-manifest-escape-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch_dir);
        fs::create_dir_all(&scratch_dir).expect("scratch dir created");
        let _cleanup = CleanupDir(scratch_dir.clone());

        // Construct a manifest with:
        // - an escaped root key ("fi\u006ces")
        // - a large ignored escaped value (must consume 0 heap allocations)
        // - a large escaped key and escaped digest inside "files" (including unicode + surrogate pair)
        let big_escaped_key = format!("frame\\u005f{}\\uD83D\\uDE00.pcx", "k".repeat(4096));
        let big_escaped_digest = format!("\\u0061{}", "d".repeat(4096));
        let ignored_blob = format!("\\n{}", "x".repeat(2048));
        let json_doc = format!(
            "{{\"ignored\":\"{ignored_blob}\",\"fi\\u006ces\":{{\"{big_escaped_key}\":\"{big_escaped_digest}\",\"non_string\":[1,2,3]}},\"ra\\u0074e\":[24,1]}}"
        );
        let manifest_path = scratch_dir.join(MANIFEST_NAME);
        fs::write(&manifest_path, json_doc.as_bytes()).expect("escaped manifest written");
        let file_len = json_doc.len() as u64;

        let base = shared_reserved_host_bytes();
        // Ceiling covers raw file + 1024 bytes, which is NOT enough for the
        // 4 KiB escaped key allocation — must refuse cleanly BEFORE allocating.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + file_len + 1024),
            reserve: None,
        });
        let err = Manifest::load_lenient(Manifest::folder(&scratch_dir))
            .err()
            .expect("tight ceiling must refuse escaped key/digest before allocation");
        assert!(err.contains("memory budget"), "unexpected error: {err}");
        assert_eq!(shared_reserved_host_bytes(), base);

        // Ceiling covering raw file + escaped key + BTreeMap node, but NOT the
        // 4 KiB escaped digest, must also refuse cleanly and release everything.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + file_len + 4096 + btree_node_bytes() as u64 + 256),
            reserve: None,
        });
        let err = Manifest::load_lenient(Manifest::folder(&scratch_dir))
            .err()
            .expect("tight ceiling must refuse escaped digest before allocation");
        assert!(err.contains("memory budget"), "unexpected error: {err}");
        assert_eq!(shared_reserved_host_bytes(), base);

        // Roomy ceiling decodes escapes, surrogate pairs, and rate faithfully.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + file_len + 32 * 1024),
            reserve: None,
        });
        let loaded = Manifest::load_lenient(Manifest::folder(&scratch_dir))
            .expect("roomy ceiling loads escaped manifest");
        let expected_key = format!("frame_{}\u{1F600}.pcx", "k".repeat(4096));
        let expected_digest = format!("a{}", "d".repeat(4096));
        assert_eq!(loaded.files.len(), 1);
        assert_eq!(
            loaded.files.get(&expected_key).map(String::as_str),
            Some(expected_digest.as_str())
        );
        assert_eq!(loaded.rate, Some((24, 1)));
        assert_eq!(
            shared_reserved_host_bytes(),
            base + loaded.memory_lease.bytes()
        );
        drop(loaded);
        assert_eq!(shared_reserved_host_bytes(), base);
    }

    #[test]
    fn collect_pcx_files_reserves_single_and_folder_paths_before_allocation() {
        use crate::memory_budget::{
            apply_shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling, ResourceMode,
            SharedBudgetTestGuard,
        };

        let _budget_guard = SharedBudgetTestGuard::lock();
        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let scratch_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!(
                "pcx-collect-prereserve-unit-{}",
                std::process::id()
            ));
        let _ = fs::remove_dir_all(&scratch_dir);
        fs::create_dir_all(&scratch_dir).expect("scratch dir created");
        let _cleanup = CleanupDir(scratch_dir.clone());

        let single_file = scratch_dir.join("frame0001.pcx");
        fs::write(&single_file, b"pcx").expect("single pcx created");
        fs::write(scratch_dir.join("ignore.txt"), b"txt").expect("non-pcx created");

        let base = shared_reserved_host_bytes();
        // Single-file collection must refuse before allocating PathBuf when
        // ceiling is smaller than one path entry.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + 32),
            reserve: None,
        });
        let single_err = collect_pcx_files(&single_file)
            .err()
            .expect("single-file collection must refuse below path entry bytes");
        assert!(
            single_err.contains("the file list") && single_err.contains("memory budget"),
            "{single_err}"
        );
        assert_eq!(shared_reserved_host_bytes(), base);

        // Folder collection must refuse when ceiling covers scratch + 1 vec slot
        // but NOT the candidate `.pcx` PathBuf, leaving zero leased bytes.
        let vec_1_bytes = std::mem::size_of::<PathBuf>() as u64;
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + DIR_ENTRY_SCRATCH_BYTES + vec_1_bytes + 16),
            reserve: None,
        });
        let folder_err = collect_pcx_files(&scratch_dir)
            .err()
            .expect("folder collection must refuse before allocating candidate PathBuf");
        assert!(
            folder_err.contains("the file list") && folder_err.contains("memory budget"),
            "{folder_err}"
        );
        assert_eq!(shared_reserved_host_bytes(), base);

        // Roomy ceiling collects only the `.pcx` file, skips `ignore.txt`, and
        // releases the transient directory scratch lease before returning.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + 64 * 1024),
            reserve: None,
        });
        let collected = collect_pcx_files(&scratch_dir).expect("roomy folder collection succeeds");
        assert_eq!(collected.paths, vec![single_file]);
        assert_eq!(
            shared_reserved_host_bytes(),
            base + collected.memory_lease.bytes()
        );
        drop(collected);
        assert_eq!(shared_reserved_host_bytes(), base);
    }

    #[test]
    fn manifest_write_buffer_is_runtime_configurable_and_uncapped_in_yolo() {
        use crate::memory_budget::{
            apply_shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling, ResourceMode,
            SharedBudgetTestGuard,
        };

        let _budget_guard = SharedBudgetTestGuard::lock();
        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        // Pure resolver unit assertions across all modes and explicit overrides.
        let large_manifest = 2 * 1024 * 1024usize;
        assert_eq!(
            resolve_manifest_write_buffer_bytes(0, ResourceMode::Standard, None, large_manifest),
            DEFAULT_STANDARD_MANIFEST_WRITE_BUFFER_BYTES
        );
        assert_eq!(
            resolve_manifest_write_buffer_bytes(0, ResourceMode::Performance, None, large_manifest),
            DEFAULT_PERFORMANCE_MANIFEST_WRITE_BUFFER_BYTES
        );
        assert_eq!(
            DEFAULT_PERFORMANCE_MANIFEST_WRITE_BUFFER_BYTES,
            crate::conversion_resources::PERFORMANCE_IO_CHUNK_BYTES
        );
        assert_eq!(
            resolve_manifest_write_buffer_bytes(
                0,
                ResourceMode::Standard,
                Some(128 * 1024),
                large_manifest
            ),
            128 * 1024
        );
        // Explicit user buffer sizes are honoured both below and above 64 KiB.
        assert_eq!(
            resolve_manifest_write_buffer_bytes(4096, ResourceMode::Standard, None, large_manifest),
            4096
        );
        assert_eq!(
            resolve_manifest_write_buffer_bytes(
                196 * 1024,
                ResourceMode::Standard,
                None,
                large_manifest
            ),
            196 * 1024
        );
        assert_eq!(
            resolve_manifest_write_buffer_bytes(
                u64::MAX,
                ResourceMode::Standard,
                None,
                large_manifest
            ),
            large_manifest
        );
        // YOLO lifts all software buffer caps regardless of default or saved value.
        assert_eq!(
            resolve_manifest_write_buffer_bytes(0, ResourceMode::Yolo, None, large_manifest),
            large_manifest
        );
        assert_eq!(
            resolve_manifest_write_buffer_bytes(4096, ResourceMode::Yolo, None, large_manifest),
            large_manifest
        );

        // Request parsing accepts wide u64 values and rejects negative/non-integer values.
        let parsed = options_from_request(&json!({
            "source": "/tmp/a.mov",
            "output": "/tmp/out",
            "manifest_write_buffer_bytes": u64::MAX
        }))
        .expect("u64::MAX buffer setting parses");
        assert_eq!(parsed.manifest_write_buffer_bytes, u64::MAX);
        assert!(options_from_request(&json!({
            "source": "/tmp/a.mov",
            "output": "/tmp/out",
            "manifest_write_buffer_bytes": -1
        }))
        .is_err());

        // Real Manifest::save (> 64 KiB manifest on disk) verifies actual buffer behavior.
        let scratch_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("pcx-manifest-buf-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch_dir);
        fs::create_dir_all(&scratch_dir).expect("scratch dir created");
        let _cleanup = CleanupDir(scratch_dir.clone());

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024 * 1024),
            reserve: None,
        });
        let base = shared_reserved_host_bytes();
        let mut manifest = Manifest::folder(&scratch_dir);
        let dummy_digest = "e".repeat(64);
        for i in 0..1000u32 {
            manifest
                .record(&format!("frame{i:06}.pcx"), &dummy_digest)
                .expect("record succeeds");
        }
        manifest.rate = Some((24, 1));
        let manifest_leased = manifest.memory_lease.bytes();

        // Standard default uses 64 KiB for > 64 KiB manifest.
        let std_buf = manifest.save(0).expect("Standard default save succeeds");
        let on_disk_len = fs::metadata(&manifest.path)
            .expect("manifest written")
            .len() as usize;
        assert!(
            on_disk_len > 80 * 1024,
            "manifest must exceed 64 KiB (actual {on_disk_len})"
        );
        assert_eq!(std_buf, DEFAULT_STANDARD_MANIFEST_WRITE_BUFFER_BYTES);

        // Explicit 128 KiB buffer is NOT capped at 64 KiB.
        let wide_buf = manifest
            .save(128 * 1024)
            .expect("explicit > 64 KiB buffer succeeds");
        assert_eq!(wide_buf, on_disk_len.min(128 * 1024));
        assert!(wide_buf > DEFAULT_STANDARD_MANIFEST_WRITE_BUFFER_BYTES);

        // Tight headroom (16 KiB above manifest_leased) refuses 64 KiB default
        // but succeeds when runtime-configured to a 4 KiB buffer.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + manifest_leased + 16 * 1024),
            reserve: None,
        });
        assert!(
            manifest.save(0).is_err(),
            "64 KiB default write buffer must refuse under 16 KiB headroom"
        );
        let small_buf = manifest
            .save(4096)
            .expect("4 KiB configured buffer succeeds under 16 KiB headroom");
        assert_eq!(small_buf, 4096);

        // YOLO mode lifts the buffer cap to the full serialized manifest length.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: None,
        });
        let yolo_buf = manifest.save(0).expect("YOLO save succeeds uncapped");
        assert_eq!(yolo_buf, on_disk_len);

        drop(manifest);
        assert_eq!(shared_reserved_host_bytes(), base);
    }

    /// Write a sidecar manifest verbatim into `dir` and load it strictly, so a
    /// test sees exactly what the scanner accepts or refuses.
    fn load_manifest_text(dir: &Path, text: &str) -> Result<Manifest, String> {
        fs::write(dir.join(MANIFEST_NAME), text).expect("the sidecar is written");
        Manifest::load(Manifest::folder(dir)).map_err(|error| error.into_message())
    }

    /// The scratch folder and budget a scanner test runs under: a roomy
    /// Standard ceiling held until the scratch drops.
    struct ScannerScratch {
        dir: PathBuf,
        _budget_guard: crate::memory_budget::SharedBudgetTestGuard,
    }

    impl ScannerScratch {
        fn new(label: &str) -> Self {
            use crate::memory_budget::{
                apply_shared_config, BudgetConfig, Ceiling, ResourceMode, SharedBudgetTestGuard,
            };

            let budget_guard = SharedBudgetTestGuard::lock();

            let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("bloat")
                .join("tmp")
                .join(format!("pcx-scanner-unit-{label}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("scratch dir created");
            apply_shared_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(64 * 1024 * 1024),
                reserve: None,
            });
            ScannerScratch {
                dir,
                _budget_guard: budget_guard,
            }
        }

        fn path(&self) -> &Path {
            &self.dir
        }
    }

    impl Drop for ScannerScratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn a_manifest_nested_far_deeper_than_the_call_stack_loads() {
        let scratch = ScannerScratch::new("deep-nesting");

        // 250 000 nested arrays under an unknown key: far past the old fixed
        // cap, and far past any call stack a recursive scanner could walk.
        const DEPTH: usize = 250_000;
        let mut text = String::with_capacity(2 * DEPTH + 256);
        text.push_str("{\"version\":1,\"files\":{\"frame000000.pcx\":\"");
        text.push_str(&"a".repeat(64));
        text.push_str("\"},\"rate\":[24,1],\"deep\":");
        for _ in 0..DEPTH {
            text.push('[');
        }
        for _ in 0..DEPTH {
            text.push(']');
        }
        text.push('}');

        let loaded = load_manifest_text(scratch.path(), &text)
            .expect("a 250 000-deep manifest loads without overflowing the stack");
        assert_eq!(
            loaded.files.len(),
            1,
            "the deep key hides nothing from the files it sits beside"
        );
        assert_eq!(
            loaded.rate,
            Some((24, 1)),
            "the rate parses beside the deep key"
        );
        drop(loaded);
    }

    #[test]
    fn a_deeply_nested_malformed_manifest_fails_cleanly() {
        let scratch = ScannerScratch::new("deep-malformed");

        // A malformed token 100 000 arrays deep must be refused with the same
        // message the scanner reports at any other depth, not by crashing.
        const DEPTH: usize = 100_000;
        let mut text = String::with_capacity(2 * DEPTH + 64);
        text.push_str("{\"deep\":");
        for _ in 0..DEPTH {
            text.push('[');
        }
        text.push('x');
        for _ in 0..DEPTH {
            text.push(']');
        }
        text.push('}');

        let error = match load_manifest_text(scratch.path(), &text) {
            Ok(_) => panic!("the malformed token deep inside is refused, but it loaded"),
            Err(error) => error,
        };
        assert!(
            error.contains("unexpected JSON token"),
            "the deep refusal names the unexpected token: {error}"
        );
    }

    #[test]
    fn empty_containers_and_separator_errors_keep_their_original_shape() {
        let scratch = ScannerScratch::new("container-shape");

        // Empty containers at every nesting level load, and an empty rate
        // array carries no rate.
        let loaded = load_manifest_text(
            scratch.path(),
            "{\"files\":{},\"rate\":[],\"deep\":[[],{},[[[]]],{\"a\":[]}]}",
        )
        .expect("empty containers and an empty rate load");
        assert!(loaded.files.is_empty());
        assert_eq!(loaded.rate, None);
        drop(loaded);

        // The separator refusals keep the byte positions and wording the
        // recursive scanner reported, including the missing trailing commas.
        let refusals = [
            ("{\"deep\":[1 x]}", "expected ',' or ']'"),
            ("{\"deep\":{\"a\":1 2}}", "expected ',' or '}'"),
            ("{\"deep\":[1,]}", "unexpected JSON token"),
            ("{\"deep\":{\"a\":1,}}", "expected '\"'"),
            ("{\"deep\":[}", "unexpected JSON token"),
        ];
        for (text, reason) in refusals {
            let error = match load_manifest_text(scratch.path(), text) {
                Ok(_) => panic!("{text} is refused, but it loaded"),
                Err(error) => error,
            };
            assert!(
                error.contains(reason),
                "the refusal of {text} names {reason:?}: {error}"
            );
        }
    }

    #[test]
    fn skip_value_nesting_stack_is_accounted_against_memory_budget() {
        use crate::memory_budget::{
            apply_shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling, ResourceMode,
        };

        let scratch = ScannerScratch::new("skip-stack-budget");
        const DEPTH: usize = 65_536;

        // Build three deeply nested manifests exercising `skip_value` via an
        // unknown top-level key, a non-string value inside `"files"`, and an
        // extra/nested element inside `"rate"`.
        let mut deep_unknown = String::with_capacity(2 * DEPTH + 160);
        deep_unknown.push_str("{\"files\":{\"frame0001.pcx\":\"");
        deep_unknown.push_str(&"a".repeat(64));
        deep_unknown.push_str("\"},\"rate\":[24,1],\"deep\":");
        for _ in 0..DEPTH {
            deep_unknown.push('[');
        }
        for _ in 0..DEPTH {
            deep_unknown.push(']');
        }
        deep_unknown.push('}');

        let mut deep_in_rate = String::with_capacity(2 * DEPTH + 64);
        deep_in_rate.push_str("{\"rate\":[24,1,");
        for _ in 0..DEPTH {
            deep_in_rate.push('[');
        }
        for _ in 0..DEPTH {
            deep_in_rate.push(']');
        }
        deep_in_rate.push_str("]}");

        let mut deep_in_files = String::with_capacity(2 * DEPTH + 64);
        deep_in_files.push_str("{\"files\":{\"non_string\":");
        for _ in 0..DEPTH {
            deep_in_files.push('{');
            deep_in_files.push_str("\"k\":");
        }
        deep_in_files.push('0');
        for _ in 0..DEPTH {
            deep_in_files.push('}');
        }
        deep_in_files.push_str("}}");

        let base = shared_reserved_host_bytes();

        for (label, doc) in [
            ("unknown-key", deep_unknown.as_str()),
            ("rate-extra", deep_in_rate.as_str()),
            ("files-object", deep_in_files.as_str()),
        ] {
            fs::write(scratch.path().join(MANIFEST_NAME), doc).expect("manifest written");
            let file_len = doc.len() as u64;

            // Ceiling admits the raw file buffer plus 4 KiB (enough for small
            // manifest entries/metadata) but NOT the 65 536-byte nesting stack
            // (and its transient doubling peak of 98 304 bytes). Both strict
            // `load` and `load_lenient` must propagate the budget refusal and
            // release all leases cleanly.
            apply_shared_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(base + file_len + 4096),
                reserve: None,
            });
            let strict_err = Manifest::load(Manifest::folder(scratch.path()))
                .err()
                .expect("tight ceiling must refuse skip_value nesting stack")
                .into_message();
            assert!(
                strict_err.contains("memory budget"),
                "{label} strict refusal must name memory budget: {strict_err}"
            );
            assert_eq!(
                shared_reserved_host_bytes(),
                base,
                "{label} strict refusal must leave zero leaked reservation"
            );

            let lenient_err = Manifest::load_lenient(Manifest::folder(scratch.path()))
                .err()
                .expect("load_lenient must propagate skip_value budget refusal");
            assert!(
                lenient_err.contains("memory budget"),
                "{label} lenient refusal must name memory budget: {lenient_err}"
            );
            assert_eq!(
                shared_reserved_host_bytes(),
                base,
                "{label} lenient refusal must leave zero leaked reservation"
            );
        }

        // Roomy Standard ceiling admits the deep unknown-key manifest, parses
        // sibling `files` and `rate`, and releases the stack reservation once
        // `skip_value` returns.
        fs::write(scratch.path().join(MANIFEST_NAME), &deep_unknown).expect("manifest written");
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + 16 * 1024 * 1024),
            reserve: None,
        });
        let loaded = Manifest::load_lenient(Manifest::folder(scratch.path()))
            .expect("roomy ceiling loads deeply nested manifest");
        assert_eq!(loaded.files.len(), 1);
        assert_eq!(loaded.rate, Some((24, 1)));
        assert_eq!(
            shared_reserved_host_bytes(),
            base + loaded.memory_lease.bytes(),
            "skip_value stack lease must be released before Manifest::load returns"
        );
        drop(loaded);
        assert_eq!(shared_reserved_host_bytes(), base);

        // YOLO mode loads the deep manifest even with a 1-byte ceiling and
        // still tracks and releases every lease cleanly.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: None,
        });
        let yolo = Manifest::load_lenient(Manifest::folder(scratch.path()))
            .expect("YOLO loads deeply nested manifest uncapped");
        assert_eq!(yolo.files.len(), 1);
        assert_eq!(yolo.rate, Some((24, 1)));
        drop(yolo);
        assert_eq!(shared_reserved_host_bytes(), base);
    }

    #[test]
    fn report_files_stays_tracked_until_report_is_released() {
        use crate::memory_budget::{
            apply_shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling, ResourceMode,
        };

        let scratch = ScannerScratch::new("report-files-lease");
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024 * 1024),
            reserve: None,
        });

        // Build a 3-frame PCX sequence using the product's own codec so we can
        // exercise both `import` and `export` with real media and zero external
        // tools.
        let seed_dir = scratch.path().join("seed");
        fs::create_dir_all(&seed_dir).expect("seed dir created");
        for frame_idx in 1..=3u32 {
            let mut rgb = Vec::with_capacity(8 * 4 * 3);
            for pixel in 0..(8 * 4) {
                rgb.push((frame_idx * 40 + pixel as u32) as u8);
                rgb.push((pixel as u32 * 7) as u8);
                rgb.push(180);
            }
            let image = Image::new(8, 4, rgb, None).expect("seed image builds");
            let encoded =
                pcx::encode(&image, PixelFormat::Rgb24, Compression::Rle).expect("seed encodes");
            fs::write(
                seed_dir.join(format!("frame{frame_idx:04}.pcx")),
                encoded.bytes(),
            )
            .expect("seed frame written");
        }

        let base = shared_reserved_host_bytes();

        // 1. Import keeps `Report.files` tracked until the `Report` drops,
        //    and `Report::to_json` keeps the copied JSON report tracked under
        //    its own independent lease even after `Report` is dropped.
        let imported_movie = scratch.path().join("imported.mov");
        let import_opts = Options {
            action: Action::Import,
            source: seed_dir.clone(),
            output: imported_movie.clone(),
            frame_rate: Some((24, 1)),
            ..Options::default()
        };
        let import_report = import(&import_opts).expect("import succeeds");
        assert_eq!(import_report.files.len(), 3);
        let import_leased = import_report.files_leased_bytes();
        assert!(
            import_leased > 0,
            "import report must hold a nonzero lease for Report.files"
        );
        assert_eq!(
            shared_reserved_host_bytes(),
            base + import_leased,
            "import Report.files must remain reserved in the shared ledger while Report is live"
        );
        // Tight ceiling covering only `import_report` refuses copying JSON.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base + import_leased),
            reserve: None,
        });
        assert!(
            import_report.to_json().is_err(),
            "Report::to_json must refuse when ceiling has no headroom for the JSON copy"
        );
        assert_eq!(shared_reserved_host_bytes(), base + import_leased);
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024 * 1024),
            reserve: None,
        });

        let import_json = import_report.to_json().expect("import to_json succeeds");
        let import_json_leased = import_json.leased_bytes();
        assert!(
            import_json_leased > 0,
            "import ReportJson must hold a nonzero lease for transferred JSON report data"
        );
        assert_eq!(
            import_json.value()["files"].as_array().map(Vec::len),
            Some(3),
            "import JSON serializes retained files"
        );
        assert_eq!(
            shared_reserved_host_bytes(),
            base + import_leased + import_json_leased,
            "both Report and ReportJson must stay reserved while both are live"
        );
        drop(import_report);
        assert_eq!(
            shared_reserved_host_bytes(),
            base + import_json_leased,
            "import ReportJson must remain tracked after Report is dropped"
        );
        drop(import_json);
        assert_eq!(
            shared_reserved_host_bytes(),
            base,
            "dropping import ReportJson must release the remaining reservation"
        );

        // 2. Export keeps `Report.files` tracked until the `Report` drops,
        //    and `Report::to_json` keeps its transferred JSON tracked until
        //    `export_json` itself is dropped.
        let export_dir = scratch.path().join("exported");
        let export_opts = Options {
            action: Action::Export,
            source: imported_movie.clone(),
            output: export_dir.clone(),
            pixel_format: PixelFormat::Rgb24,
            compression: Compression::Rle,
            ..Options::default()
        };
        let export_report = export(&export_opts).expect("export succeeds");
        assert_eq!(export_report.files.len(), 3);
        let export_leased = export_report.files_leased_bytes();
        assert!(
            export_leased > 0,
            "export report must hold a nonzero lease for Report.files"
        );
        assert_eq!(
            shared_reserved_host_bytes(),
            base + export_leased,
            "export Report.files must remain reserved in the shared ledger while Report is live"
        );
        let export_json = export_report.to_json().expect("export to_json succeeds");
        let export_json_leased = export_json.leased_bytes();
        assert!(
            export_json_leased > 0,
            "export ReportJson must hold a nonzero lease for transferred JSON report data"
        );
        assert_eq!(
            export_json["files"].as_array().map(Vec::len),
            Some(3),
            "export JSON serializes retained files"
        );
        assert_eq!(
            shared_reserved_host_bytes(),
            base + export_leased + export_json_leased,
            "both export Report and ReportJson must stay reserved while both are live"
        );
        drop(export_report);
        assert_eq!(
            shared_reserved_host_bytes(),
            base + export_json_leased,
            "export ReportJson must remain tracked after Report is dropped"
        );
        drop(export_json);
        assert_eq!(
            shared_reserved_host_bytes(),
            base,
            "dropping export ReportJson must release the remaining reservation"
        );

        // 3. `operation` returns a leased `ReportJson` whose reservation stays
        //    live until the returned report data is dropped.
        let op_dir = scratch.path().join("exported-op");
        let op_json = operation(&json!({
            "action": "export",
            "source": imported_movie.to_string_lossy(),
            "output": op_dir.to_string_lossy(),
            "pixel_format": "rgb24",
            "compression": "rle",
        }))
        .expect("operation succeeds");
        let op_leased = op_json.leased_bytes();
        assert!(op_leased > 0);
        assert_eq!(op_json["files"].as_array().map(Vec::len), Some(3));
        assert_eq!(
            shared_reserved_host_bytes(),
            base + op_leased,
            "operation ReportJson must stay tracked until dropped"
        );
        drop(op_json);
        assert_eq!(shared_reserved_host_bytes(), base);
    }

    #[test]
    fn escaped_key_matching_has_no_length_limit() {
        let long_expected = "manifest_custom_field_name_over_sixteen_bytes";
        let escaped_raw = "manifest\\u005fcustom_field_name_over_sixteen_bytes";
        let key = JsonStr::Escaped {
            raw_inner: escaped_raw,
            decoded_len: long_expected.len(),
        };
        assert!(key.eq_ascii(long_expected));
        assert!(!key.eq_ascii("manifest_custom_field_name_over_sixteen_byteX"));
    }
}
