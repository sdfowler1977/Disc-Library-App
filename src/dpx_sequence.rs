//! DPX image-sequence export (SMPTE DPX).
//!
//! Writes DPX frames from a single source or from a multi-segment timeline
//! document, with the bit depth, endianness, descriptor, transfer
//! characteristic, frame range, output naming and runtime resource budget
//! controls all chosen at runtime through the CLI, the RPC surface, saved
//! settings and the GUI.
//!
//! The header and raster follow SMPTE 268M-2003 (DPX V2.0): a 1664-byte
//! generic header (file information, image information, and image source
//! information) whose u32/u16 fields carry the file's endianness behind an
//! SDPX/XPDS magic, R,G,B,(A) component ordering for descriptors 50 and 51
//! (and A,B,G,R for descriptor 52), ITU-R BT.709 luma matching colorimetric
//! code 6, packing 0 for 8- and 16-bit rasters, and packing 1 (Method A,
//! trailing LSB padding) for 10- and 12-bit rasters.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Value};

use crate::footage::{PrecisionFrame, PrecisionVideoReader};
use crate::memory_budget::{
    self, BudgetConfig, BudgetLease, BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode,
    UNBOUNDED_CEILING,
};
use crate::time_remap::Picture;
use disc_library::preview_media_io::{read_source_frame, FrameData, FrameSelector};

/// The operation this module implements.
pub const OPERATION_NAME: &str = "dpx_sequence_export";

/// The bit depths the writer emits.
const BIT_DEPTHS: [u8; 4] = [8, 10, 12, 16];
/// The endianness names the request accepts.
const ENDIANNESSES: [&str; 2] = ["big", "little"];
/// The descriptor names the request accepts.
const DESCRIPTORS: [&str; 5] = ["auto", "luma", "rgb", "rgba", "abgr"];
/// The transfer characteristic names the request accepts.
const TRANSFERS: [&str; 2] = ["linear", "bt709"];
/// The resource mode names the request accepts.
const RESOURCE_MODES: [&str; 4] = ["auto", "standard", "performance", "yolo"];

/// The SMPTE 268M-2003 generic DPX header occupies bytes 0 through 1663.
const HEADER_SIZE: usize = 1664;
/// The 8-byte ASCII version identifier at header offset 8.
const HEADER_VERSION: &[u8; 8] = b"V2.0\0\0\0\0";
/// SMPTE 268M-2003 sentinel for an unencrypted file (offset 764).
const ENCRYPTION_NONE: u32 = 0xFFFF_FFFF;
/// SMPTE 268M-2003 Table 3B packing code: packed into 32-bit words.
const PACKING_PACKED: u16 = 0;
/// SMPTE 268M-2003 Table 3B packing code: filled to word boundaries, Method A.
const PACKING_METHOD_A: u16 = 1;
/// The transfer characteristic code for linear data.
const TRANSFER_LINEAR: u8 = 2;
/// The transfer characteristic code for BT.709 data.
const TRANSFER_BT709: u8 = 6;
/// The colorimetric specification code for BT.709.
const COLORIMETRIC_BT709: u8 = 6;
/// Default reader frame cache capacities for Standard and Performance modes.
/// Automatic YOLO mode derives cache capacity from measured available host
/// memory rather than a fixed software frame cap.
const STANDARD_READ_CACHE_FRAMES: usize = 4;
const PERFORMANCE_READ_CACHE_FRAMES: usize = 8;
/// Default probe frame cache capacities for Standard and Performance modes.
const STANDARD_PROBE_CACHE_FRAMES: usize = 2;
const PERFORMANCE_PROBE_CACHE_FRAMES: usize = 4;
/// Reference decoded RGBA16 1080p frame footprint used to size automatic YOLO
/// cache capacity from measured available memory before source frame
/// dimensions are known (1920 x 1080 x 4 channels x 2 bytes).
const YOLO_REFERENCE_FRAME_BYTES: u64 = 1920 * 1080 * 8;
/// Bytes per mebibyte for `memory_budget_mb`.
const BYTES_PER_MIB: u64 = 1024 * 1024;

/// The byte order the raster samples carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endianness {
    /// Big-endian samples behind the SDPX magic.
    Big,
    /// Little-endian samples behind the XPDS magic.
    Little,
}

impl Endianness {
    /// The name the request and the report use.
    fn label(self) -> &'static str {
        match self {
            Self::Big => "big",
            Self::Little => "little",
        }
    }

    /// Whether the samples are stored most-significant byte first.
    fn big_endian(self) -> bool {
        matches!(self, Self::Big)
    }
}

/// The image descriptor the DPX header declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Descriptor {
    /// A single luma sample.
    Luma,
    /// Three colour samples.
    Rgb,
    /// Colour plus alpha.
    Rgba,
    /// Alpha, blue, green, red.
    Abgr,
}

impl Descriptor {
    /// The DPX descriptor code.
    fn code(self) -> u8 {
        match self {
            Self::Luma => 6,
            Self::Rgb => 50,
            Self::Rgba => 51,
            Self::Abgr => 52,
        }
    }

    /// The name the request and the report use.
    fn label(self) -> &'static str {
        match self {
            Self::Luma => "luma",
            Self::Rgb => "rgb",
            Self::Rgba => "rgba",
            Self::Abgr => "abgr",
        }
    }
}

/// The transfer characteristic the DPX header declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    /// Linear data.
    Linear,
    /// BT.709 data.
    Bt709,
}

impl Transfer {
    /// The DPX transfer characteristic code.
    fn code(self) -> u8 {
        match self {
            Self::Linear => TRANSFER_LINEAR,
            Self::Bt709 => TRANSFER_BT709,
        }
    }

    /// The name the request and the report use.
    fn label(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Bt709 => "bt709",
        }
    }
}

/// The options the operation request asks for.
#[derive(Clone, Debug)]
pub struct ExportOptions {
    /// The single source to export.
    pub source: Option<PathBuf>,
    /// The timeline document whose segments are exported in order.
    pub timeline: Option<PathBuf>,
    /// The output destination: a naming template, a directory, or a base path.
    pub output: PathBuf,
    /// The first frame index to export.
    pub first: u64,
    /// The last frame index to export, inclusive; a negative value means the
    /// last frame of the source.
    pub last: i64,
    /// How many frames to export starting at `first`; zero exports through
    /// `last`.
    pub count: u64,
    /// The sample bit depth to write.
    pub bit_depth: u8,
    /// The raster byte order.
    pub endianness: Endianness,
    /// The descriptor to write; `None` picks rgba or rgb from the source
    /// alpha.
    pub descriptor: Option<Descriptor>,
    /// The transfer characteristic to declare.
    pub transfer: Transfer,
    /// An explicit file-name template carrying one `%Nd` placeholder.
    pub name_template: String,
    /// The first sequence number used in file names.
    pub name_start: i64,
    /// Optional explicit R16 resource mode override (`None` follows process
    /// `memory_budget::shared_config().mode`).
    pub resource_mode: Option<ResourceMode>,
    /// CPU worker budget (`0` = automatic multicore sizing under active
    /// resource mode; `> 0` = explicit count, bounded to host cores outside
    /// YOLO mode).
    pub workers: usize,
    /// Reader frame-cache capacity (`0` = automatic per active resource mode).
    pub read_cache_frames: usize,
    /// Probe frame-cache capacity (`0` = automatic per active resource mode).
    pub probe_cache_frames: usize,
    /// Optional explicit resident system-memory ceiling in MiB (`0` = follow
    /// process `memory_budget::shared_config().ceiling`; ignored in YOLO mode).
    pub memory_budget_mb: u64,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            source: None,
            timeline: None,
            output: PathBuf::new(),
            first: 0,
            last: -1,
            count: 0,
            bit_depth: 16,
            endianness: Endianness::Big,
            descriptor: None,
            transfer: Transfer::Bt709,
            name_template: String::new(),
            name_start: 0,
            resource_mode: None,
            workers: 0,
            read_cache_frames: 0,
            probe_cache_frames: 0,
            memory_budget_mb: 0,
        }
    }
}

/// Resolved runtime R16 resource settings for one export run.
#[derive(Clone, Copy, Debug)]
struct ResolvedResources {
    mode: ResourceMode,
    config: BudgetConfig,
    policy: BudgetPolicy,
    overrides_shared: bool,
    total_workers: usize,
    read_cache_frames: usize,
    probe_cache_frames: usize,
    explicit_read_cache: bool,
}

/// Measured available host system memory usable by automatic YOLO caching.
fn yolo_available_memory_bytes(capacity: MemoryCapacity) -> u64 {
    if capacity.system_available > 0 {
        capacity.system_available
    } else {
        capacity.system_total
    }
}

/// Compute automatic YOLO frame-cache capacity from measured available host
/// memory and per-frame decoded byte footprint without fixed software caps.
fn yolo_cache_frames_from_memory(
    available_bytes: u64,
    frame_bytes: u64,
    workers: usize,
    encoded_reserve_bytes: u64,
    unmeasured_fallback: usize,
) -> usize {
    if available_bytes == 0 {
        return unmeasured_fallback.max(2);
    }
    let per_worker = available_bytes
        .checked_div(workers.max(1) as u64)
        .unwrap_or(available_bytes)
        .saturating_sub(encoded_reserve_bytes);
    let fit = per_worker / frame_bytes.max(1);
    usize::try_from(fit).unwrap_or(usize::MAX).max(2)
}

impl ResolvedResources {
    fn resolve(options: &ExportOptions) -> Self {
        Self::resolve_with_capacity(options, memory_budget::measure_system())
    }

    fn resolve_with_capacity(options: &ExportOptions, capacity: MemoryCapacity) -> Self {
        let shared = memory_budget::shared_config();
        let mode = options.resource_mode.unwrap_or(shared.mode);
        let ceiling = if options.memory_budget_mb > 0 {
            Ceiling::Bytes(options.memory_budget_mb.saturating_mul(BYTES_PER_MIB))
        } else {
            shared.ceiling
        };
        let config = BudgetConfig {
            mode,
            ceiling,
            reserve: shared.reserve,
        };
        let overrides_shared = options.resource_mode.is_some() || options.memory_budget_mb > 0;
        // CPU-only measurement of host system RAM; never probes GPUs/NPUs.
        let policy = config.to_policy(capacity);
        let cores = memory_budget::host_cpu_cores();
        let total_workers = if options.workers > 0 {
            if mode.is_yolo() {
                options.workers.max(1)
            } else {
                options.workers.min(cores).max(1)
            }
        } else {
            match mode {
                ResourceMode::Standard => (cores / 2).max(2).min(cores),
                ResourceMode::Performance => cores.saturating_sub(1).max(1),
                ResourceMode::Yolo => cores,
            }
        };
        let yolo_available = yolo_available_memory_bytes(capacity);
        let read_cache_frames = if options.read_cache_frames > 0 {
            options.read_cache_frames
        } else {
            match mode {
                ResourceMode::Standard => STANDARD_READ_CACHE_FRAMES,
                ResourceMode::Performance => PERFORMANCE_READ_CACHE_FRAMES,
                ResourceMode::Yolo => yolo_cache_frames_from_memory(
                    yolo_available,
                    YOLO_REFERENCE_FRAME_BYTES,
                    total_workers,
                    0,
                    PERFORMANCE_READ_CACHE_FRAMES,
                ),
            }
        };
        let probe_cache_frames = if options.probe_cache_frames > 0 {
            options.probe_cache_frames
        } else {
            match mode {
                ResourceMode::Standard => STANDARD_PROBE_CACHE_FRAMES,
                ResourceMode::Performance => PERFORMANCE_PROBE_CACHE_FRAMES,
                ResourceMode::Yolo => yolo_cache_frames_from_memory(
                    yolo_available,
                    YOLO_REFERENCE_FRAME_BYTES,
                    1,
                    0,
                    PERFORMANCE_PROBE_CACHE_FRAMES,
                ),
            }
        };
        Self {
            mode,
            config,
            policy,
            overrides_shared,
            total_workers,
            read_cache_frames,
            probe_cache_frames,
            explicit_read_cache: options.read_cache_frames > 0,
        }
    }

    fn system_ceiling(&self) -> u64 {
        self.policy.system_ceiling()
    }

    fn is_yolo(&self) -> bool {
        self.mode.is_yolo()
    }
}

/// How the exporter reads frames from a source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceKind {
    /// The product's precision video reader decodes it.
    Precision,
    /// A single still picture.
    Still,
    /// A video the generic preview reader decodes frame by frame.
    Stream,
}

/// What the exporter learns about a source before it plans frames.
struct SourceProbe {
    kind: SourceKind,
    frame_count: usize,
}

/// Work out how to read a source and how many frames it carries.
///
/// The precision reader answers for the containers it opens; a far frame
/// selector then separates a still (its decoder ignores the selector, so the
/// read succeeds) from a stream the generic reader serves (the decoder
/// refuses the index and names its own range).
fn probe_source(path: &Path, probe_cache_frames: usize) -> Result<SourceProbe, String> {
    if let Ok(reader) = PrecisionVideoReader::open(path, probe_cache_frames.max(1)) {
        let header = reader.header().clone();
        if header.frame_count == 0 {
            return Err(format!(
                "{OPERATION_NAME}: {} contains no decodable frames",
                path.display()
            ));
        }
        return Ok(SourceProbe {
            kind: SourceKind::Precision,
            frame_count: header.frame_count,
        });
    }
    let far = FrameSelector {
        frame: Some(u64::MAX),
        ..FrameSelector::default()
    };
    match read_source_frame(path, &far, 0) {
        Ok(_) => Ok(SourceProbe {
            kind: SourceKind::Still,
            frame_count: 1,
        }),
        Err(error) => match frame_count_from_range_error(&error) {
            Some(frame_count) => Ok(SourceProbe {
                kind: SourceKind::Stream,
                frame_count,
            }),
            None => Err(format!(
                "{OPERATION_NAME}: cannot read the source {}: {error}",
                path.display()
            )),
        },
    }
}

/// Read the frame count back out of a decoder's range refusal.
fn frame_count_from_range_error(error: &str) -> Option<usize> {
    const MARKER: &str = "outside the source range (0..>";
    let tail = error.split_once(MARKER)?.1;
    let last: usize = tail.split_once(')')?.0.trim().parse().ok()?;
    last.checked_add(1)
}

/// One segment of a timeline document.
struct TimelineSegment {
    source: PathBuf,
    first: u64,
    last: i64,
}

/// Read the timeline document's segments. The document is either an object
/// with a `segments` array or a bare array of segments; each segment names a
/// source and an optional inclusive frame range.
fn parse_timeline(path: &Path) -> Result<Vec<TimelineSegment>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| format!("{}: invalid timeline JSON: {e}", path.display()))?;
    let segments: &[Value] = if let Some(array) = value.get("segments").and_then(Value::as_array) {
        array
    } else if let Some(array) = value.as_array() {
        array
    } else {
        return Err(format!(
            "{}: the timeline needs a segments array",
            path.display()
        ));
    };
    if segments.is_empty() {
        return Err(format!(
            "{}: the timeline needs at least one segment",
            path.display()
        ));
    }
    segments
        .iter()
        .enumerate()
        .map(|(index, segment)| {
            let source = segment
                .get("source")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    format!(
                        "{}: timeline segment {index} needs a source",
                        path.display()
                    )
                })?;
            let first = match segment.get("first") {
                Some(value) => parse_u64(value)?,
                None => 0,
            };
            let last = match segment.get("last") {
                Some(value) => parse_i64(value)?,
                None => -1,
            };
            Ok(TimelineSegment {
                source: PathBuf::from(source),
                first,
                last,
            })
        })
        .collect()
}

/// One frame the exporter will write.
struct PlannedFrame {
    source: PathBuf,
    kind: SourceKind,
    source_index: u64,
    output_index: usize,
}

/// Resolve a frame range against a source's frame count.
fn resolve_range(
    first: u64,
    last: i64,
    count: u64,
    frame_count: usize,
) -> Result<(u64, u64), String> {
    let total = frame_count as u64;
    if total == 0 {
        return Err("the source contains no decodable frames".to_owned());
    }
    if first >= total {
        return Err(format!(
            "Requested frame {first} is outside the source range (0..{})",
            total - 1
        ));
    }
    if count > 0 {
        let end = first.saturating_add(count - 1).min(total - 1);
        return Ok((first, end));
    }
    let end = if last < 0 { total - 1 } else { last as u64 };
    if end < first {
        return Err(format!(
            "The frame range {first}..{end} is empty; the last frame must not precede the first"
        ));
    }
    if end >= total {
        return Err(format!(
            "Requested frame {end} is outside the source range (0..{})",
            total - 1
        ));
    }
    Ok((first, end))
}

/// Build the frame plan: every picture the export writes, in output order.
fn build_plan(
    options: &ExportOptions,
    probe_cache_frames: usize,
) -> Result<Vec<PlannedFrame>, String> {
    let mut plan: Vec<PlannedFrame> = Vec::new();
    let extend =
        |plan: &mut Vec<PlannedFrame>, source: &Path, kind: SourceKind, first: u64, last: u64| {
            for index in first..=last {
                plan.push(PlannedFrame {
                    source: source.to_owned(),
                    kind,
                    source_index: index,
                    output_index: plan.len(),
                });
            }
        };
    if let Some(source) = &options.source {
        let probe = probe_source(source, probe_cache_frames)?;
        let (first, last) = resolve_range(
            options.first,
            options.last,
            options.count,
            probe.frame_count,
        )
        .map_err(|e| format!("{OPERATION_NAME}: {}: {e}", source.display()))?;
        extend(&mut plan, source, probe.kind, first, last);
    } else {
        let timeline = options
            .timeline
            .as_ref()
            .ok_or_else(|| format!("{OPERATION_NAME}: needs a source or a timeline"))?;
        for segment in parse_timeline(timeline)? {
            let probe = probe_source(&segment.source, probe_cache_frames)?;
            let (first, last) = resolve_range(segment.first, segment.last, 0, probe.frame_count)
                .map_err(|e| format!("{OPERATION_NAME}: {}: {e}", segment.source.display()))?;
            extend(&mut plan, &segment.source, probe.kind, first, last);
        }
    }
    if plan.is_empty() {
        return Err(format!(
            "{OPERATION_NAME}: the frame range selects no frames"
        ));
    }
    Ok(plan)
}

/// Where and under what names the exporter writes.
struct Naming {
    directory: PathBuf,
    pattern: String,
}

/// Compute the signed sequence number for `output_index` without overflow.
fn checked_sequence_number(name_start: i64, output_index: usize) -> Result<i64, String> {
    let offset = i64::try_from(output_index).map_err(|_| {
        format!("{OPERATION_NAME}: output frame index {output_index} exceeds 64-bit numbering")
    })?;
    name_start.checked_add(offset).ok_or_else(|| {
        format!(
            "{OPERATION_NAME}: sequence number overflows 64-bit signed range for name_start {name_start} at frame index {output_index}"
        )
    })
}

impl Naming {
    /// The path one output index maps to.
    fn path(&self, output_index: usize, name_start: i64) -> Result<PathBuf, String> {
        let number = checked_sequence_number(name_start, output_index)?;
        Ok(self.directory.join(render_pattern(&self.pattern, number)))
    }
}

/// Count the `%Nd` or `%d` placeholders a naming text carries.
fn placeholder_count(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0;
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let mut cursor = index + 1;
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                cursor += 1;
            }
            if cursor < bytes.len() && bytes[cursor] == b'd' {
                count += 1;
                index = cursor + 1;
                continue;
            }
        }
        index += 1;
    }
    count
}

/// Substitute the sequence number into the naming pattern.
fn render_pattern(pattern: &str, number: i64) -> String {
    let bytes = pattern.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let mut cursor = index + 1;
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                cursor += 1;
            }
            if cursor < bytes.len() && bytes[cursor] == b'd' {
                let width: usize = pattern[index + 1..cursor].parse().unwrap_or(0);
                let rendered = if width > 0 {
                    format!("{number:0width$}")
                } else {
                    format!("{number}")
                };
                let mut out = String::with_capacity(pattern.len());
                out.push_str(&pattern[..index]);
                out.push_str(&rendered);
                out.push_str(&pattern[cursor + 1..]);
                return out;
            }
        }
        index += 1;
    }
    pattern.to_owned()
}

/// Complete a caller-supplied naming pattern with the DPX extension.
fn with_dpx_extension(pattern: String) -> String {
    let bytes = pattern.as_bytes();
    let carried = bytes.len() >= 4 && bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".dpx");
    if carried {
        pattern
    } else {
        format!("{pattern}.dpx")
    }
}

/// Is the output a directory rather than a file path?
fn is_directory_output(output: &Path) -> bool {
    let text = output.to_string_lossy();
    text.ends_with('/') || text.ends_with('\\') || output.is_dir()
}

/// The file stem the derived file names borrow from the source.
fn source_stem(source: &Path) -> String {
    source
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| "frame".to_owned())
}

/// The directory a path lives in, or the working directory.
fn parent_directory(path: &Path) -> PathBuf {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_owned()
}

/// Work out the output directory and the file-name pattern.
///
/// An output carrying a `%Nd` placeholder is the naming template itself. A
/// `name_template` names the files inside the output directory. A directory
/// output derives `<source stem>_%04d.dpx` inside it, and a base path derives
/// `<base stem>_%04d.dpx` beside it. A caller-supplied pattern that omits
/// the `.dpx` extension receives it, so every file the exporter writes is a
/// recognisable DPX file.
fn build_naming(options: &ExportOptions, first_source: &Path) -> Result<Naming, String> {
    let output = &options.output;
    let output_text = output.to_string_lossy().into_owned();
    if placeholder_count(&output_text) > 0 {
        if placeholder_count(&output_text) != 1 {
            return Err(format!(
                "{OPERATION_NAME}: the output template needs exactly one %d placeholder, found {}",
                placeholder_count(&output_text)
            ));
        }
        let file_name = output
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .filter(|name| {
                !name.is_empty() && !output_text.ends_with('/') && !output_text.ends_with('\\')
            })
            .ok_or_else(|| {
                format!(
                    "{OPERATION_NAME}: the output template needs a file name with a %d placeholder"
                )
            })?;
        if placeholder_count(&file_name) != 1 {
            return Err(format!(
                "{OPERATION_NAME}: the output template file name needs exactly one %d placeholder, found {}",
                placeholder_count(&file_name)
            ));
        }
        let directory = parent_directory(output);
        fs::create_dir_all(&directory).map_err(|e| format!("{}: {e}", directory.display()))?;
        return Ok(Naming {
            directory,
            pattern: with_dpx_extension(file_name),
        });
    }
    let template = options.name_template.trim();
    if !template.is_empty() {
        if placeholder_count(template) != 1 {
            return Err(format!(
                "{OPERATION_NAME}: the name template needs exactly one %d placeholder, found {}",
                placeholder_count(template)
            ));
        }
        let directory = if is_directory_output(output) {
            output.clone()
        } else {
            parent_directory(output)
        };
        fs::create_dir_all(&directory).map_err(|e| format!("{}: {e}", directory.display()))?;
        return Ok(Naming {
            directory,
            pattern: with_dpx_extension(template.to_owned()),
        });
    }
    if is_directory_output(output) {
        fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;
        return Ok(Naming {
            directory: output.clone(),
            pattern: format!("{}_%04d.dpx", source_stem(first_source)),
        });
    }
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| source_stem(first_source));
    let directory = parent_directory(output);
    fs::create_dir_all(&directory).map_err(|e| format!("{}: {e}", directory.display()))?;
    Ok(Naming {
        directory,
        pattern: format!("{stem}_%04d.dpx"),
    })
}

/// One decoded picture in the exporter's 16-bit RGBA form.
struct FrameSamples {
    width: u32,
    height: u32,
    rgba16: Vec<u16>,
    has_alpha: bool,
}

impl FrameSamples {
    fn resident_bytes(&self) -> u64 {
        (self.rgba16.len() as u64).saturating_mul(std::mem::size_of::<u16>() as u64)
    }
}

/// Decode one frame of a planned source.
fn decode_frame(
    readers: &mut HashMap<PathBuf, PrecisionVideoReader>,
    source: &Path,
    kind: SourceKind,
    index: u64,
    read_cache_frames: usize,
) -> Result<FrameSamples, String> {
    match kind {
        SourceKind::Precision => {
            if !readers.contains_key(source) {
                readers.insert(
                    source.to_owned(),
                    PrecisionVideoReader::open(source, read_cache_frames.max(1)).map_err(|e| {
                        format!("{OPERATION_NAME}: cannot open {}: {e}", source.display())
                    })?,
                );
            }
            let reader = readers
                .get_mut(source)
                .ok_or_else(|| format!("{}: the reader vanished", source.display()))?;
            let frame = reader.load_frame(index as usize).map_err(|e| {
                format!(
                    "{OPERATION_NAME}: cannot read frame {index} of {}: {e}",
                    source.display()
                )
            })?;
            let picture = match frame {
                PrecisionFrame::Rgb16(picture) => picture,
                PrecisionFrame::Yuv(picture) => picture.to_picture16(),
            };
            Ok(picture_samples(&picture))
        }
        SourceKind::Still => {
            let selector = FrameSelector {
                frame: Some(0),
                ..FrameSelector::default()
            };
            let frame = read_source_frame(source, &selector, 0)
                .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
            Ok(frame_samples(&frame))
        }
        SourceKind::Stream => {
            let selector = FrameSelector {
                frame: Some(index),
                ..FrameSelector::default()
            };
            let frame = read_source_frame(source, &selector, 0).map_err(|e| {
                format!(
                    "{OPERATION_NAME}: cannot read frame {index} of {}: {e}",
                    source.display()
                )
            })?;
            Ok(frame_samples(&frame))
        }
    }
}

/// The exporter's view of a precision picture.
fn picture_samples(picture: &Picture) -> FrameSamples {
    let alpha = picture.alpha();
    let mut rgba16 = Vec::with_capacity(picture.pixels().len() * 4);
    for (index, colour) in picture.pixels().iter().enumerate() {
        rgba16.push(colour.r);
        rgba16.push(colour.g);
        rgba16.push(colour.b);
        rgba16.push(
            alpha
                .and_then(|plane| plane.get(index))
                .copied()
                .unwrap_or(u16::MAX),
        );
    }
    FrameSamples {
        width: picture.width(),
        height: picture.height(),
        rgba16,
        has_alpha: picture.has_alpha(),
    }
}

/// The exporter's view of a preview frame.
fn frame_samples(frame: &FrameData) -> FrameSamples {
    if !frame.rgba16.is_empty() {
        return FrameSamples {
            width: frame.width,
            height: frame.height,
            rgba16: frame.rgba16.clone(),
            has_alpha: frame.has_alpha,
        };
    }
    let mut rgba16 = Vec::with_capacity((frame.width as usize) * (frame.height as usize) * 4);
    for pixel in frame.rgb.chunks_exact(3) {
        rgba16.push(u16::from(pixel[0]) * 257);
        rgba16.push(u16::from(pixel[1]) * 257);
        rgba16.push(u16::from(pixel[2]) * 257);
        rgba16.push(u16::MAX);
    }
    FrameSamples {
        width: frame.width,
        height: frame.height,
        rgba16,
        has_alpha: frame.has_alpha,
    }
}

/// Scale one 16-bit sample down to the requested bit depth.
#[inline]
fn scale_sample(sample: u16, bit_depth: u8) -> u32 {
    let value = u32::from(sample);
    match bit_depth {
        8 => (value * 255 + 32_768) / 65_535,
        10 => (value * 1_023 + 32_767) / 65_535,
        12 => (value * 4_095 + 32_767) / 65_535,
        _ => value,
    }
}

/// ITU-R BT.709 luma of one 16-bit colour, matching colorimetric code 6.
#[inline]
fn luma709(red: u16, green: u16, blue: u16) -> u16 {
    let luma = u32::from(red) * 2_126 + u32::from(green) * 7_152 + u32::from(blue) * 722;
    ((luma + 5_000) / 10_000).min(u32::from(u16::MAX)) as u16
}

/// The SMPTE 268M-2003 Table 3B packing code declared for `bit_depth`.
fn packing_for_bit_depth(bit_depth: u8) -> u16 {
    match bit_depth {
        10 | 12 => PACKING_METHOD_A,
        _ => PACKING_PACKED,
    }
}

/// Number of component datums stored per pixel for `descriptor`.
fn channel_count(descriptor: Descriptor) -> usize {
    match descriptor {
        Descriptor::Luma => 1,
        Descriptor::Rgb => 3,
        Descriptor::Rgba | Descriptor::Abgr => 4,
    }
}

/// Byte length of one encoded raster scanline.
fn scanline_bytes(width: u32, descriptor: Descriptor, bit_depth: u8) -> usize {
    let datums = (width as usize) * channel_count(descriptor);
    match bit_depth {
        8 => datums.div_ceil(4) * 4,
        10 => datums.div_ceil(3) * 4,
        12 | 16 => datums * 2,
        _ => datums * 2,
    }
}

/// Byte length of the full encoded raster.
fn raster_byte_len(width: u32, height: u32, descriptor: Descriptor, bit_depth: u8) -> usize {
    (height as usize) * scanline_bytes(width, descriptor, bit_depth)
}

/// Write the complete 1664-byte SMPTE 268M-2003 generic DPX header into `header`.
fn write_header(
    header: &mut [u8; HEADER_SIZE],
    width: u32,
    height: u32,
    descriptor: Descriptor,
    transfer: Transfer,
    endianness: Endianness,
    bit_depth: u8,
    raster_bytes: usize,
) {
    header.fill(0);
    let big = endianness.big_endian();
    header[0..4].copy_from_slice(if big { b"SDPX" } else { b"XPDS" });
    let put_u32 = |header: &mut [u8; HEADER_SIZE], offset: usize, value: u32| {
        let bytes = if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        header[offset..offset + 4].copy_from_slice(&bytes);
    };
    let put_u16 = |header: &mut [u8; HEADER_SIZE], offset: usize, value: u16| {
        let bytes = if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        header[offset..offset + 2].copy_from_slice(&bytes);
    };
    let total_size = u32::try_from(HEADER_SIZE + raster_bytes).unwrap_or(u32::MAX);
    let ref_high = if bit_depth >= 16 {
        u32::from(u16::MAX)
    } else {
        (1u32 << bit_depth) - 1
    };

    // File Information Header (bytes 0..767).
    put_u32(header, 4, HEADER_SIZE as u32);
    header[8..16].copy_from_slice(HEADER_VERSION);
    put_u32(header, 16, total_size);
    put_u32(header, 20, 1); // ditto key: new header
    put_u32(header, 24, HEADER_SIZE as u32); // generic section header length
    put_u32(header, 28, 0); // industry-specific header length
    put_u32(header, 32, 0); // user-defined header length
    put_u32(header, 764, ENCRYPTION_NONE);

    // Image Information Header (bytes 768..1407).
    put_u16(header, 768, 0); // orientation: left-to-right, top-to-bottom
    put_u16(header, 770, 1); // number of image elements
    put_u32(header, 772, width);
    put_u32(header, 776, height);

    // Image Element 1 (bytes 780..851).
    put_u32(header, 780, 0); // data sign: unsigned
    put_u32(header, 784, 0); // reference low data code
    put_u32(header, 788, 0.0_f32.to_bits()); // reference low quantity
    put_u32(header, 792, ref_high); // reference high data code
    put_u32(header, 796, 1.0_f32.to_bits()); // reference high quantity
    header[800] = descriptor.code();
    header[801] = transfer.code();
    header[802] = COLORIMETRIC_BT709;
    header[803] = bit_depth;
    put_u16(header, 804, packing_for_bit_depth(bit_depth));
    put_u16(header, 806, 0); // encoding: uncompressed
    put_u32(header, 808, HEADER_SIZE as u32); // image-element data offset
    put_u32(header, 812, 0); // end-of-line padding
    put_u32(header, 816, 0); // end-of-image padding

    // Image Source Information Header (bytes 1408..1663).
    put_u32(header, 1408, 0); // X offset
    put_u32(header, 1412, 0); // Y offset
    put_u32(header, 1628, 1); // pixel aspect ratio X
    put_u32(header, 1632, 1); // pixel aspect ratio Y
}

/// Map one RGBA16 pixel to its ordered on-disk component datums.
///
/// Descriptors 50 (RGB) and 51 (RGBA) emit R, G, B, (A) for interoperable
/// SMPTE 268M-2003 interchange across all bit depths; descriptor 52 (ABGR)
/// emits A, B, G, R; descriptor 6 (Luma) emits ITU-R BT.709 luma matching
/// colorimetric code 6.
#[inline]
fn pixel_datums(
    rgba16: &[u16],
    has_alpha: bool,
    pixel_index: usize,
    descriptor: Descriptor,
) -> [u16; 4] {
    let base = pixel_index * 4;
    let red = rgba16[base];
    let green = rgba16[base + 1];
    let blue = rgba16[base + 2];
    let alpha = if has_alpha {
        rgba16[base + 3]
    } else {
        u16::MAX
    };
    match descriptor {
        Descriptor::Luma => [luma709(red, green, blue), 0, 0, 0],
        Descriptor::Rgb => [red, green, blue, 0],
        Descriptor::Rgba => [red, green, blue, alpha],
        Descriptor::Abgr => [alpha, blue, green, red],
    }
}

/// Encode a contiguous band of scanlines `[start_row .. start_row + row_count)`
/// into its pre-allocated output slice. Every scanline is independent so
/// bands run safely in parallel with deterministic byte-for-byte results.
fn encode_row_band(
    samples: &FrameSamples,
    descriptor: Descriptor,
    bit_depth: u8,
    big: bool,
    start_row: usize,
    row_count: usize,
    line_bytes: usize,
    dst: &mut [u8],
) {
    let width = samples.width as usize;
    let channels_per_pixel = channel_count(descriptor);
    let write_u16 = |buf: &mut [u8], offset: usize, value: u16| {
        let bytes = if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        buf[offset..offset + 2].copy_from_slice(&bytes);
    };
    let write_u32 = |buf: &mut [u8], offset: usize, value: u32| {
        let bytes = if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        buf[offset..offset + 4].copy_from_slice(&bytes);
    };

    for local_row in 0..row_count {
        let row = start_row + local_row;
        let row_start = row * width;
        let line = &mut dst[local_row * line_bytes..(local_row + 1) * line_bytes];
        match bit_depth {
            8 => {
                let mut pos = 0usize;
                for col in 0..width {
                    let datums = pixel_datums(
                        &samples.rgba16,
                        samples.has_alpha,
                        row_start + col,
                        descriptor,
                    );
                    for channel in 0..channels_per_pixel {
                        line[pos] = scale_sample(datums[channel], 8) as u8;
                        pos += 1;
                    }
                }
                line[pos..].fill(0);
            }
            16 => {
                let mut pos = 0usize;
                for col in 0..width {
                    let datums = pixel_datums(
                        &samples.rgba16,
                        samples.has_alpha,
                        row_start + col,
                        descriptor,
                    );
                    for channel in 0..channels_per_pixel {
                        write_u16(line, pos, datums[channel]);
                        pos += 2;
                    }
                }
            }
            12 => {
                // SMPTE 268M-2003 Method A (packing = 1): 12-bit value in bits 15..4,
                // 4 trailing zero padding bits in bits 3..0.
                let mut pos = 0usize;
                for col in 0..width {
                    let datums = pixel_datums(
                        &samples.rgba16,
                        samples.has_alpha,
                        row_start + col,
                        descriptor,
                    );
                    for channel in 0..channels_per_pixel {
                        let packed = ((scale_sample(datums[channel], 12) & 0x0FFF) as u16) << 4;
                        write_u16(line, pos, packed);
                        pos += 2;
                    }
                }
            }
            _ => {
                // SMPTE 268M-2003 10-bit Method A (packing = 1): 3 datums per 32-bit word
                // with 2 trailing zero padding bits in bits 1..0.
                // - Multi-component descriptors (RGB/RGBA/ABGR): datum 0 in bits 31..22,
                //   datum 1 in bits 21..12, datum 2 in bits 11..2 (putting R in 31..22,
                //   G in 21..12, B in 11..2 for RGB).
                // - Single-component Luma (descriptor 6, Figure 3): datum 0 in bits 11..2,
                //   datum 1 in bits 21..12, datum 2 in bits 31..22.
                let luma_order = matches!(descriptor, Descriptor::Luma);
                let mut pos = 0usize;
                let mut slot = 0usize;
                let mut word = 0u32;
                for col in 0..width {
                    let datums = pixel_datums(
                        &samples.rgba16,
                        samples.has_alpha,
                        row_start + col,
                        descriptor,
                    );
                    for channel in 0..channels_per_pixel {
                        let sample = scale_sample(datums[channel], 10) & 0x3FF;
                        let shift = if luma_order {
                            2 + slot * 10
                        } else {
                            22 - slot * 10
                        };
                        word |= sample << shift;
                        slot += 1;
                        if slot == 3 {
                            write_u32(line, pos, word);
                            pos += 4;
                            word = 0;
                            slot = 0;
                        }
                    }
                }
                if slot > 0 {
                    write_u32(line, pos, word);
                }
            }
        }
    }
}

/// Encode one decoded picture as the bytes of a SMPTE 268M-2003 DPX file,
/// reserving its buffer under the active R16 memory budget and parallelizing
/// scanline conversion across `row_workers` CPU threads.
fn encode_frame_parallel(
    samples: &FrameSamples,
    options: &ExportOptions,
    descriptor: Descriptor,
    row_workers: usize,
    resources: &ResolvedResources,
) -> Result<(Vec<u8>, BudgetLease), String> {
    let height = samples.height as usize;
    let line_bytes = scanline_bytes(samples.width, descriptor, options.bit_depth);
    let raster_bytes =
        raster_byte_len(samples.width, samples.height, descriptor, options.bit_depth);
    let total_bytes = HEADER_SIZE
        .checked_add(raster_bytes)
        .ok_or_else(|| format!("{OPERATION_NAME}: encoded DPX buffer size overflows"))?;
    let required_bytes = samples.resident_bytes().saturating_add(total_bytes as u64);
    let ceiling = resources.system_ceiling();
    if !resources.is_yolo() && ceiling != UNBOUNDED_CEILING && required_bytes > ceiling {
        return Err(format!(
            "{OPERATION_NAME}: frame buffer requires {required_bytes} bytes of resident memory and the active {} memory budget allows {ceiling} bytes",
            resources.mode.key()
        ));
    }
    let lease = BudgetLease::reserve(
        "dpx_sequence_export.frame",
        total_bytes as u64,
        resources.is_yolo(),
    )?;

    let mut out = Vec::new();
    out.try_reserve_exact(total_bytes).map_err(|error| {
        format!(
            "{OPERATION_NAME}: could not allocate {total_bytes} bytes for DPX frame buffer: {error}"
        )
    })?;
    out.resize(total_bytes, 0);

    let (header_bytes, raster_bytes_slice) = out.split_at_mut(HEADER_SIZE);
    let header_array: &mut [u8; HEADER_SIZE] = header_bytes
        .try_into()
        .expect("header slice has exact HEADER_SIZE length");
    write_header(
        header_array,
        samples.width,
        samples.height,
        descriptor,
        options.transfer,
        options.endianness,
        options.bit_depth,
        raster_bytes,
    );

    let big = options.endianness.big_endian();
    let effective_row_workers = row_workers.min(height).max(1);
    if effective_row_workers <= 1 || height == 0 {
        encode_row_band(
            samples,
            descriptor,
            options.bit_depth,
            big,
            0,
            height,
            line_bytes,
            raster_bytes_slice,
        );
    } else {
        let base_rows = height / effective_row_workers;
        let extra_rows = height % effective_row_workers;
        std::thread::scope(|scope| {
            let mut remaining = raster_bytes_slice;
            let mut start_row = 0usize;
            for worker_idx in 0..effective_row_workers {
                let rows = base_rows + usize::from(worker_idx < extra_rows);
                if rows == 0 {
                    continue;
                }
                let band_bytes = rows * line_bytes;
                let (band_dst, rest) = remaining.split_at_mut(band_bytes);
                remaining = rest;
                let band_start = start_row;
                start_row += rows;
                scope.spawn(move || {
                    encode_row_band(
                        samples,
                        descriptor,
                        options.bit_depth,
                        big,
                        band_start,
                        rows,
                        line_bytes,
                        band_dst,
                    );
                });
            }
        });
    }

    Ok((out, lease))
}

/// What the exporter did.
#[derive(Clone, Debug)]
pub struct ExportReport {
    /// The first file written.
    pub output: PathBuf,
    /// The directory the files live in.
    pub directory: PathBuf,
    /// The number of pictures written.
    pub frames: usize,
    /// The width of the written pictures.
    pub width: u32,
    /// The height of the written pictures.
    pub height: u32,
    /// The bit depth written.
    pub bit_depth: u8,
    /// The endianness written.
    pub endianness: Endianness,
    /// The descriptor written.
    pub descriptor: Descriptor,
    /// The transfer characteristic declared.
    pub transfer: Transfer,
    /// The first source frame exported.
    pub first: u64,
    /// The last source frame exported.
    pub last: u64,
    /// The first sequence number used in file names.
    pub name_start: i64,
    /// The number of bytes written.
    pub bytes_written: u64,
    /// Every file written, in output order.
    pub files: Vec<PathBuf>,
    /// Active R16 resource mode governing this run.
    pub resource_mode: ResourceMode,
    /// Effective CPU worker budget applied to this run.
    pub workers: usize,
    /// Number of frame-level workers executed in parallel.
    pub frame_workers: usize,
    /// Number of intra-frame scanline workers used per frame.
    pub row_workers: usize,
    /// Effective reader frame-cache capacity used.
    pub read_cache_frames: usize,
    /// Effective probe frame-cache capacity used.
    pub probe_cache_frames: usize,
    /// Effective resident system-memory ceiling in bytes (`None` when uncapped/YOLO).
    pub memory_ceiling_bytes: Option<u64>,
}

impl ExportReport {
    /// The report as the operation result.
    pub fn to_json(&self) -> Value {
        json!({
            "output": self.output.to_string_lossy(),
            "directory": self.directory.to_string_lossy(),
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "bit_depth": self.bit_depth,
            "endianness": self.endianness.label(),
            "descriptor": self.descriptor.label(),
            "descriptor_code": self.descriptor.code(),
            "transfer": self.transfer.label(),
            "transfer_code": self.transfer.code(),
            "first": self.first,
            "last": self.last,
            "name_start": self.name_start,
            "bytes_written": self.bytes_written,
            "files": self.files.iter().map(|path| path.to_string_lossy().into_owned()).collect::<Vec<_>>(),
            "resource_mode": self.resource_mode.key(),
            "yolo": self.resource_mode.is_yolo(),
            "workers": self.workers,
            "frame_workers": self.frame_workers,
            "row_workers": self.row_workers,
            "read_cache_frames": self.read_cache_frames,
            "probe_cache_frames": self.probe_cache_frames,
            "memory_ceiling_bytes": self.memory_ceiling_bytes,
        })
    }
}

/// One file the exporter wrote.
struct WrittenFile {
    output_index: usize,
    path: PathBuf,
    bytes: u64,
    width: u32,
    height: u32,
}

/// Run the export across CPU workers under the active R16 resource policy and
/// collect what was written.
pub fn export(options: &ExportOptions) -> Result<ExportReport, String> {
    let resources = ResolvedResources::resolve(options);
    // Keep any per-request resource_mode or memory_budget_mb override strictly
    // thread-local so overlapping RPC/CLI requests never mutate process-wide
    // memory_budget state.
    let _local_budget = resources
        .overrides_shared
        .then(|| memory_budget::enter_local_config(resources.config));
    let plan = build_plan(options, resources.probe_cache_frames)?;
    checked_sequence_number(options.name_start, plan.len() - 1)?;
    let naming = build_naming(options, &plan[0].source)?;

    // Decode frame 0 once up front to establish dimensions, auto descriptor,
    // and exact per-frame memory footprint before scheduling parallel workers.
    let mut initial_readers: HashMap<PathBuf, PrecisionVideoReader> = HashMap::new();
    let first_samples = decode_frame(
        &mut initial_readers,
        &plan[0].source,
        plan[0].kind,
        plan[0].source_index,
        resources.read_cache_frames,
    )?;
    let expected_width = first_samples.width;
    let expected_height = first_samples.height;
    let descriptor = options.descriptor.unwrap_or_else(|| {
        if first_samples.has_alpha {
            Descriptor::Rgba
        } else {
            Descriptor::Rgb
        }
    });
    let encoded_frame_bytes = HEADER_SIZE
        .checked_add(raster_byte_len(
            expected_width,
            expected_height,
            descriptor,
            options.bit_depth,
        ))
        .ok_or_else(|| format!("{OPERATION_NAME}: encoded DPX buffer size overflows"))?
        as u64;
    let per_frame_bytes = first_samples
        .resident_bytes()
        .saturating_add(encoded_frame_bytes)
        .max(1);
    let ceiling = resources.system_ceiling();
    if !resources.is_yolo() && ceiling != UNBOUNDED_CEILING && per_frame_bytes > ceiling {
        return Err(format!(
            "{OPERATION_NAME}: frame requires {per_frame_bytes} bytes of resident memory and the active {} memory budget allows {ceiling} bytes",
            resources.mode.key()
        ));
    }

    // Bound concurrent frame workers to the active R16 memory budget and shift
    // remaining CPU workers into parallel intra-frame scanline encoding so
    // single-frame and small-batch exports utilize multicore CPU without
    // oversubscription.
    let budget_frame_cap = if !resources.is_yolo() && ceiling != UNBOUNDED_CEILING {
        (ceiling / per_frame_bytes).max(1) as usize
    } else {
        usize::MAX
    };
    let frame_workers = resources
        .total_workers
        .min(plan.len())
        .min(budget_frame_cap)
        .max(1);
    let row_workers = (resources.total_workers / frame_workers)
        .max(1)
        .min((expected_height as usize).max(1));
    let effective_read_cache = if resources.explicit_read_cache {
        resources.read_cache_frames
    } else if resources.is_yolo() {
        let available = yolo_available_memory_bytes(resources.policy.capacity);
        let decoded_bytes = first_samples.resident_bytes().max(1);
        yolo_cache_frames_from_memory(
            available,
            decoded_bytes,
            frame_workers,
            encoded_frame_bytes,
            plan.len().max(PERFORMANCE_READ_CACHE_FRAMES),
        )
    } else if ceiling != UNBOUNDED_CEILING {
        let per_worker_budget =
            (ceiling / frame_workers as u64).saturating_sub(encoded_frame_bytes);
        let decoded_bytes = first_samples.resident_bytes().max(1);
        let budget_cache_cap = (per_worker_budget / decoded_bytes).max(1) as usize;
        resources.read_cache_frames.min(budget_cache_cap).max(1)
    } else {
        resources.read_cache_frames
    };

    // Fast path for single-frame export: reuse already-decoded frame 0 and
    // parallelize scanline encoding across `row_workers` CPU threads.
    if plan.len() == 1 {
        let (bytes, _lease) =
            encode_frame_parallel(&first_samples, options, descriptor, row_workers, &resources)?;
        let path = naming.path(plan[0].output_index, options.name_start)?;
        fs::write(&path, &bytes).map_err(|error| format!("{}: {error}", path.display()))?;
        let byte_len = bytes.len() as u64;
        return Ok(ExportReport {
            output: path.clone(),
            directory: naming.directory.clone(),
            frames: 1,
            width: expected_width,
            height: expected_height,
            bit_depth: options.bit_depth,
            endianness: options.endianness,
            descriptor,
            transfer: options.transfer,
            first: plan[0].source_index,
            last: plan[0].source_index,
            name_start: options.name_start,
            bytes_written: byte_len,
            files: vec![path],
            resource_mode: resources.mode,
            workers: resources.total_workers,
            frame_workers,
            row_workers,
            read_cache_frames: effective_read_cache,
            probe_cache_frames: resources.probe_cache_frames,
            memory_ceiling_bytes: (!resources.is_yolo() && ceiling != UNBOUNDED_CEILING)
                .then_some(ceiling),
        });
    }

    // Multi-frame export: reuse already-decoded frame 0 in worker 0 and spread
    // frames across `frame_workers` threads, each encoding scanlines across
    // `row_workers` threads (keeping frame_workers * row_workers <= total_workers).
    let predecoded_zero: Mutex<Option<FrameSamples>> = Mutex::new(Some(first_samples));
    let written: Mutex<Vec<WrittenFile>> = Mutex::new(Vec::with_capacity(plan.len()));
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let written_ref = &written;
    let failure_ref = &failure;
    let naming_ref = &naming;
    let predecoded_ref = &predecoded_zero;
    let resources_ref = &resources;

    std::thread::scope(|scope| {
        let chunk_size = plan.len().div_ceil(frame_workers);
        for chunk in plan.chunks(chunk_size) {
            scope.spawn(move || {
                let _worker_budget = resources_ref
                    .overrides_shared
                    .then(|| memory_budget::enter_local_config(resources_ref.config));
                let mut readers: HashMap<PathBuf, PrecisionVideoReader> = HashMap::new();
                for frame in chunk {
                    if failure_ref.lock().unwrap().is_some() {
                        break;
                    }
                    let samples = if frame.output_index == 0 {
                        if let Some(predecoded) = predecoded_ref.lock().unwrap().take() {
                            predecoded
                        } else {
                            match decode_frame(
                                &mut readers,
                                &frame.source,
                                frame.kind,
                                frame.source_index,
                                effective_read_cache,
                            ) {
                                Ok(samples) => samples,
                                Err(error) => {
                                    *failure_ref.lock().unwrap() = Some(error);
                                    break;
                                }
                            }
                        }
                    } else {
                        match decode_frame(
                            &mut readers,
                            &frame.source,
                            frame.kind,
                            frame.source_index,
                            effective_read_cache,
                        ) {
                            Ok(samples) => samples,
                            Err(error) => {
                                *failure_ref.lock().unwrap() = Some(error);
                                break;
                            }
                        }
                    };
                    if (samples.width, samples.height) != (expected_width, expected_height) {
                        *failure_ref.lock().unwrap() = Some(format!(
                            "{OPERATION_NAME}: frame {} is {} x {}, but the first frame is {} x {}",
                            frame.output_index,
                            samples.width,
                            samples.height,
                            expected_width,
                            expected_height
                        ));
                        break;
                    }
                    let (bytes, _lease) = match encode_frame_parallel(
                        &samples,
                        options,
                        descriptor,
                        row_workers,
                        resources_ref,
                    ) {
                        Ok(encoded) => encoded,
                        Err(error) => {
                            *failure_ref.lock().unwrap() = Some(error);
                            break;
                        }
                    };
                    let path = match naming_ref.path(frame.output_index, options.name_start) {
                        Ok(path) => path,
                        Err(error) => {
                            *failure_ref.lock().unwrap() = Some(error);
                            break;
                        }
                    };
                    if let Err(error) = fs::write(&path, &bytes) {
                        *failure_ref.lock().unwrap() = Some(format!("{}: {error}", path.display()));
                        break;
                    }
                    written_ref.lock().unwrap().push(WrittenFile {
                        output_index: frame.output_index,
                        path,
                        bytes: bytes.len() as u64,
                        width: samples.width,
                        height: samples.height,
                    });
                }
            });
        }
    });
    if let Some(error) = failure.lock().unwrap().clone() {
        return Err(error);
    }
    let mut written = written.into_inner().unwrap();
    written.sort_by_key(|file| file.output_index);
    let first = written
        .first()
        .ok_or_else(|| format!("{OPERATION_NAME}: nothing was written"))?;
    Ok(ExportReport {
        output: first.path.clone(),
        directory: naming.directory.clone(),
        frames: written.len(),
        width: first.width,
        height: first.height,
        bit_depth: options.bit_depth,
        endianness: options.endianness,
        descriptor,
        transfer: options.transfer,
        first: plan.first().map(|frame| frame.source_index).unwrap_or(0),
        last: plan.last().map(|frame| frame.source_index).unwrap_or(0),
        name_start: options.name_start,
        bytes_written: written.iter().map(|file| file.bytes).sum(),
        files: written.into_iter().map(|file| file.path).collect(),
        resource_mode: resources.mode,
        workers: resources.total_workers,
        frame_workers,
        row_workers,
        read_cache_frames: effective_read_cache,
        probe_cache_frames: resources.probe_cache_frames,
        memory_ceiling_bytes: (!resources.is_yolo() && ceiling != UNBOUNDED_CEILING)
            .then_some(ceiling),
    })
}

/// Read a whole number from a request field that may be a number or a string.
fn parse_u64(value: &Value) -> Result<u64, String> {
    if let Some(number) = value.as_u64() {
        return Ok(number);
    }
    if let Some(text) = value.as_str() {
        return text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("expected a whole number, found {text:?}"));
    }
    Err(format!("expected a whole number, found {value}"))
}

/// Read a signed whole number from a request field.
fn parse_i64(value: &Value) -> Result<i64, String> {
    if let Some(number) = value.as_i64() {
        return Ok(number);
    }
    if let Some(text) = value.as_str() {
        return text
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("expected a whole number, found {text:?}"));
    }
    Err(format!("expected a whole number, found {value}"))
}

/// Read a `usize` from a request field.
fn parse_usize(field: &str, value: &Value) -> Result<usize, String> {
    let number = parse_u64(value)?;
    usize::try_from(number)
        .map_err(|_| format!("{OPERATION_NAME}: {field} {number} exceeds platform limits"))
}

/// Read the bit depth from a request field.
fn parse_bit_depth(value: &Value) -> Result<u8, String> {
    let number = if let Some(text) = value.as_str() {
        text.trim()
            .parse::<u64>()
            .map_err(|_| format!("unknown {OPERATION_NAME} bit depth {text:?}"))?
    } else if let Some(number) = value.as_u64() {
        number
    } else {
        return Err(format!("unknown {OPERATION_NAME} bit depth {value}"));
    };
    match number {
        8 | 10 | 12 | 16 => Ok(number as u8),
        _ => Err(format!(
            "unknown {OPERATION_NAME} bit depth {number}; expected one of {}",
            BIT_DEPTHS
                .iter()
                .map(u8::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// Read the optional R16 resource mode override from a request field.
fn parse_resource_mode(value: &Value) -> Result<Option<ResourceMode>, String> {
    let raw = value
        .as_str()
        .map(str::trim)
        .ok_or_else(|| format!("unknown {OPERATION_NAME} resource_mode {value}"))?;
    match raw {
        "" | "auto" => Ok(None),
        "standard" => Ok(Some(ResourceMode::Standard)),
        "performance" => Ok(Some(ResourceMode::Performance)),
        "yolo" => Ok(Some(ResourceMode::Yolo)),
        other => Err(format!(
            "unknown {OPERATION_NAME} resource_mode {other}; expected one of {}",
            RESOURCE_MODES.join(", ")
        )),
    }
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<ExportOptions, String> {
    let source = request
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let timeline = request
        .get("timeline")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    if source.is_none() && timeline.is_none() {
        return Err(format!("{OPERATION_NAME}: needs a source or a timeline"));
    }
    if source.is_some() && timeline.is_some() {
        return Err(format!(
            "{OPERATION_NAME}: needs either a source or a timeline, not both"
        ));
    }
    let output = request
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output path"))?;
    let first = match request.get("first") {
        Some(value) => parse_u64(value)?,
        None => 0,
    };
    let last = match request.get("last") {
        Some(value) => parse_i64(value)?,
        None => -1,
    };
    let count = match request.get("count") {
        Some(value) => parse_u64(value)?,
        None => 0,
    };
    let bit_depth = match request.get("bit_depth") {
        Some(value) => parse_bit_depth(value)?,
        None => 16,
    };
    let endianness = match request
        .get("endianness")
        .and_then(Value::as_str)
        .map(str::trim)
    {
        Some("big") => Endianness::Big,
        Some("little") => Endianness::Little,
        Some(name) => {
            return Err(format!(
                "unknown {OPERATION_NAME} endianness {name}; expected one of {}",
                ENDIANNESSES.join(", ")
            ))
        }
        None => Endianness::Big,
    };
    let descriptor = match request
        .get("descriptor")
        .and_then(Value::as_str)
        .map(str::trim)
    {
        Some(name) => match name {
            "auto" => None,
            "luma" => Some(Descriptor::Luma),
            "rgb" => Some(Descriptor::Rgb),
            "rgba" => Some(Descriptor::Rgba),
            "abgr" => Some(Descriptor::Abgr),
            _ => {
                return Err(format!(
                    "unknown {OPERATION_NAME} descriptor {name}; expected one of {}",
                    DESCRIPTORS.join(", ")
                ))
            }
        },
        None => None,
    };
    let transfer = match request
        .get("transfer")
        .and_then(Value::as_str)
        .map(str::trim)
    {
        Some("linear") => Transfer::Linear,
        Some("bt709") => Transfer::Bt709,
        Some(name) => {
            return Err(format!(
                "unknown {OPERATION_NAME} transfer {name}; expected one of {}",
                TRANSFERS.join(", ")
            ))
        }
        None => Transfer::Bt709,
    };
    let name_template = request
        .get("name_template")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_owned();
    let name_start = match request.get("name_start") {
        Some(value) => parse_i64(value)?,
        None => 0,
    };
    let resource_mode = match request.get("resource_mode") {
        Some(value) => parse_resource_mode(value)?,
        None => None,
    };
    let workers = match request.get("workers") {
        Some(value) => parse_usize("workers", value)?,
        None => 0,
    };
    let read_cache_frames = match request.get("read_cache_frames") {
        Some(value) => parse_usize("read_cache_frames", value)?,
        None => 0,
    };
    let probe_cache_frames = match request.get("probe_cache_frames") {
        Some(value) => parse_usize("probe_cache_frames", value)?,
        None => 0,
    };
    let memory_budget_mb = match request.get("memory_budget_mb") {
        Some(value) => parse_u64(value)?,
        None => 0,
    };
    Ok(ExportOptions {
        source,
        timeline,
        output: PathBuf::from(output),
        first,
        last,
        count,
        bit_depth,
        endianness,
        descriptor,
        transfer,
        name_template,
        name_start,
        resource_mode,
        workers,
        read_cache_frames,
        probe_cache_frames,
        memory_budget_mb,
    })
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

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn yolo_cache_frames_scale_from_available_memory_without_fixed_caps() {
        let mut opts = ExportOptions::default();
        opts.resource_mode = Some(ResourceMode::Yolo);
        opts.workers = 4;

        let cap_512m = MemoryCapacity::new(1 * GIB, 512 * MIB, 0, 0, false);
        let cap_16g = MemoryCapacity::new(32 * GIB, 16 * GIB, 0, 0, false);
        let cap_64g = MemoryCapacity::new(128 * GIB, 64 * GIB, 0, 0, false);
        let cap_unmeasured = MemoryCapacity::unmeasured();

        let res_512m = ResolvedResources::resolve_with_capacity(&opts, cap_512m);
        let res_16g = ResolvedResources::resolve_with_capacity(&opts, cap_16g);
        let res_64g = ResolvedResources::resolve_with_capacity(&opts, cap_64g);
        let res_unmeasured = ResolvedResources::resolve_with_capacity(&opts, cap_unmeasured);

        // Automatic YOLO probe and read caches scale monotonically with available memory
        // and lift the old fixed 8 / 16 frame caps.
        assert_eq!(
            res_512m.probe_cache_frames,
            (512 * MIB / YOLO_REFERENCE_FRAME_BYTES) as usize
        );
        assert_eq!(
            res_16g.probe_cache_frames,
            (16 * GIB / YOLO_REFERENCE_FRAME_BYTES) as usize
        );
        assert_eq!(
            res_64g.probe_cache_frames,
            (64 * GIB / YOLO_REFERENCE_FRAME_BYTES) as usize
        );
        assert!(res_16g.probe_cache_frames > 8);
        assert!(res_64g.probe_cache_frames > res_16g.probe_cache_frames);
        assert!(res_16g.read_cache_frames > 16);
        assert!(res_64g.read_cache_frames > res_16g.read_cache_frames);

        // Per-frame YOLO read cache sizing scales inversely with decoded frame size and worker count.
        let small_frame_bytes = 32u64 * 24 * 8;
        let hd_frame_bytes = 1920u64 * 1080 * 8;
        let small_fit = yolo_cache_frames_from_memory(16 * GIB, small_frame_bytes, 4, 8192, 8);
        let hd_fit = yolo_cache_frames_from_memory(16 * GIB, hd_frame_bytes, 4, 16 * MIB, 8);
        assert!(small_fit > hd_fit);
        assert!(hd_fit > 16);

        // Unmeasured host capacity falls back safely without panicking or inventing RAM.
        assert_eq!(
            res_unmeasured.read_cache_frames,
            PERFORMANCE_READ_CACHE_FRAMES
        );
        assert_eq!(
            res_unmeasured.probe_cache_frames,
            PERFORMANCE_PROBE_CACHE_FRAMES
        );

        // Explicit user overrides in YOLO mode remain respected verbatim.
        let mut explicit = opts.clone();
        explicit.read_cache_frames = 11;
        explicit.probe_cache_frames = 5;
        let res_explicit = ResolvedResources::resolve_with_capacity(&explicit, cap_64g);
        assert_eq!(res_explicit.read_cache_frames, 11);
        assert_eq!(res_explicit.probe_cache_frames, 5);
    }

    #[test]
    fn per_request_resource_override_never_mutates_shared_budget_config() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("dpx-local-budget-isolation");
        let ppm = data.path.join("primaries.ppm");
        fs::write(
            &ppm,
            b"P6\n4 4\n255\n"
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0x80u8, 4 * 4 * 3))
                .collect::<Vec<_>>(),
        )
        .expect("write ppm");

        let saved = memory_budget::shared_config();
        let tight = BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(1024),
            reserve: None,
        };
        memory_budget::apply_shared_config(tight);
        let epoch_before = memory_budget::budget_config_epoch();

        // Request with local YOLO override succeeds despite tight shared ceiling,
        // without changing shared_config or policy epoch.
        let yolo_out = data.path.join("local-yolo");
        let mut yolo_opts = ExportOptions::default();
        yolo_opts.source = Some(ppm.clone());
        yolo_opts.output = yolo_out.clone();
        yolo_opts.resource_mode = Some(ResourceMode::Yolo);
        let yolo_report = export(&yolo_opts).expect("local YOLO override succeeds");
        assert_eq!(yolo_report.resource_mode, ResourceMode::Yolo);
        assert_eq!(yolo_report.frames, 1);
        assert_eq!(memory_budget::shared_config(), tight);
        assert_eq!(memory_budget::budget_config_epoch(), epoch_before);
        assert_eq!(memory_budget::local_config(), None);

        // Request with local Standard + memory_budget_mb override also succeeds
        // without mutating shared_config or policy epoch.
        let mb_out = data.path.join("local-mb");
        let mut mb_opts = ExportOptions::default();
        mb_opts.source = Some(ppm.clone());
        mb_opts.output = mb_out.clone();
        mb_opts.resource_mode = Some(ResourceMode::Standard);
        mb_opts.memory_budget_mb = 64;
        let mb_report = export(&mb_opts).expect("local memory_budget_mb override succeeds");
        assert_eq!(mb_report.resource_mode, ResourceMode::Standard);
        assert_eq!(mb_report.frames, 1);
        assert_eq!(memory_budget::shared_config(), tight);
        assert_eq!(memory_budget::budget_config_epoch(), epoch_before);
        assert_eq!(memory_budget::local_config(), None);

        // Auto request still sees the untouched 1024-byte process-wide ceiling and refuses cleanly.
        let auto_out = data.path.join("auto-tight");
        let mut auto_opts = ExportOptions::default();
        auto_opts.source = Some(ppm);
        auto_opts.output = auto_out;
        let err =
            export(&auto_opts).expect_err("auto request must still enforce tight shared ceiling");
        assert!(
            err.contains("memory budget") || err.contains("resident memory"),
            "unexpected error: {err}"
        );

        memory_budget::apply_shared_config(saved);
    }
}
