//! DPX image-sequence export (SMPTE DPX).
//!
//! Writes DPX frames from a single source or from a multi-segment timeline
//! document, with the header version, sample format, bit depth, endianness,
//! descriptor, transfer characteristic, HDR metadata, frame range, output
//! naming and runtime resource budget controls all chosen at runtime through
//! the CLI, the RPC surface, saved settings and the GUI.
//!
//! The shared DPX codec handles word alignment, packing, byte order and
//! the ST 268-2 header and metadata sections for HDR/WCG and binary16.
//!
//! The sample format is chosen at runtime too: the integer depths the writer
//! has always emitted, one-bit samples, and IEEE 754 binary16, binary32 and
//! binary64 samples all travel through the same in-house codec.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Value};

use crate::footage::{PrecisionFrame, PrecisionVideoReader};
use crate::memory_budget::{
    self, BudgetConfig, BudgetLease, BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode,
    UNBOUNDED_CEILING,
};
use crate::time_remap::Picture;
use disc_library::dpx_codec::{
    self, Colorimetric, Datum, Descriptor, DpxHeader, DpxVersion, Endianness, HdrExtended,
    HdrMetadata, SampleFormat, Transfer,
};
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
const TRANSFERS: [&str; 5] = ["inherit", "linear", "bt709", "pq", "hlg"];
/// The header revision names the request accepts.
const VERSIONS: [&str; 2] = ["v1", "v2"];
/// The sample format names the request accepts.
const SAMPLE_FORMATS: [&str; 5] = ["integer", "bit1", "float16", "float32", "float64"];
/// The HDR metadata handling names the request accepts.
const HDR_METADATA_MODES: [&str; 2] = ["preserve", "replace"];
/// The colorimetric names the request accepts.
const COLORIMETRICS: [&str; 3] = ["inherit", "bt709", "bt2020"];
/// The resource mode names the request accepts.
const RESOURCE_MODES: [&str; 4] = ["auto", "standard", "performance", "yolo"];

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

/// The sample family the export writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleLayout {
    /// The unsigned integer format the requested bit depth names.
    Integer,
    /// One-bit samples, eight datums to a byte.
    Bit1,
    /// IEEE 754 binary16 samples.
    Float16,
    /// IEEE 754 binary32 samples.
    Float32,
    /// IEEE 754 binary64 samples.
    Float64,
}

impl SampleLayout {
    /// The name the request and the report use.
    fn label(self) -> &'static str {
        match self {
            Self::Integer => "integer",
            Self::Bit1 => "bit1",
            Self::Float16 => "float16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
        }
    }

    /// The layout a request name asks for.
    fn from_label(name: &str) -> Option<Self> {
        match name {
            "integer" => Some(Self::Integer),
            "bit1" => Some(Self::Bit1),
            "float16" => Some(Self::Float16),
            "float32" => Some(Self::Float32),
            "float64" => Some(Self::Float64),
            _ => None,
        }
    }

    /// The sample format the layout writes for a bit depth.
    fn format(self, bit_depth: u8) -> SampleFormat {
        match self {
            Self::Integer => match bit_depth {
                8 => SampleFormat::Bits8,
                10 => SampleFormat::Bits10,
                12 => SampleFormat::Bits12,
                _ => SampleFormat::Bits16,
            },
            Self::Bit1 => SampleFormat::Bits1,
            Self::Float16 => SampleFormat::Float16,
            Self::Float32 => SampleFormat::Float32,
            Self::Float64 => SampleFormat::Float64,
        }
    }
}

/// What the export does with the HDR metadata the source carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrMode {
    /// Carry the source's metadata into the output when the output can hold it.
    Preserve,
    /// Write only the metadata the request names.
    Replace,
}

impl HdrMode {
    /// The name the request and the report use.
    fn label(self) -> &'static str {
        match self {
            Self::Preserve => "preserve",
            Self::Replace => "replace",
        }
    }

    /// The mode a request name asks for.
    fn from_label(name: &str) -> Option<Self> {
        match name {
            "preserve" => Some(Self::Preserve),
            "replace" => Some(Self::Replace),
            _ => None,
        }
    }
}

impl Default for HdrMode {
    fn default() -> Self {
        Self::Preserve
    }
}

/// The extended HDR metadata the request asks the export to write.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HdrOptions {
    /// Whether the source's metadata is carried over.
    pub mode: HdrMode,
    /// The mastering display chromaticity coordinates, red, green and blue.
    pub mastering_primaries: Option<[f32; 6]>,
    pub mastering_white_point: Option<[f32; 2]>,
    pub mastering_min_luminance: Option<f64>,
    /// The mastering display peak luminance in nits.
    pub mastering_luminance: Option<f64>,
    /// The maximum content light level in nits.
    pub max_content_light_level: Option<u16>,
    /// The maximum frame average light level in nits.
    pub max_frame_average_light_level: Option<u16>,
}

impl HdrOptions {
    fn names_display(&self) -> bool {
        self.mastering_primaries.is_some()
            || self.mastering_white_point.is_some()
            || self.mastering_min_luminance.is_some()
            || self.mastering_luminance.is_some()
    }

    fn names_extended(&self) -> bool {
        self.names_display()
            || self.max_content_light_level.is_some()
            || self.max_frame_average_light_level.is_some()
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
    /// The DPX revision to write.
    pub version: DpxVersion,
    /// The sample family to write.
    pub sample_format: SampleLayout,
    /// The extended HDR metadata to write.
    pub hdr: HdrOptions,
    /// The raster byte order.
    pub endianness: Endianness,
    /// The descriptor to write; `None` picks rgba or rgb from the source
    /// alpha.
    pub descriptor: Option<Descriptor>,
    /// The transfer characteristic to declare; `None` inherits it from the
    /// source and falls back to BT.709.
    pub transfer: Option<Transfer>,
    /// The colorimetric specification to declare; `None` inherits it from the
    /// source and falls back to BT.709.
    pub colorimetric: Option<Colorimetric>,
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
            version: DpxVersion::V2,
            sample_format: SampleLayout::Integer,
            hdr: HdrOptions::default(),
            endianness: Endianness::Big,
            descriptor: None,
            transfer: None,
            colorimetric: None,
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
    /// A DPX still the in-house codec decodes, carrying its own metadata.
    Dpx,
}

/// What the exporter learns about a source before it plans frames.
struct SourceProbe {
    kind: SourceKind,
    frame_count: usize,
}

/// Whether the file opens with the DPX magic of either byte order.
fn is_dpx_file(path: &Path) -> bool {
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    match file.read_exact(&mut magic) {
        Ok(()) => magic == *b"SDPX" || magic == *b"XPDS",
        Err(_) => false,
    }
}

/// Work out how to read a source and how many frames it carries.
///
/// The precision reader answers for the containers it opens; a far frame
/// selector then separates a still (its decoder ignores the selector, so the
/// read succeeds) from a stream the generic reader serves (the decoder
/// refuses the index and names its own range). A DPX file is recognised by
/// its magic so the in-house codec reads it and its HDR metadata survives.
fn probe_source(path: &Path, probe_cache_frames: usize) -> Result<SourceProbe, String> {
    if is_dpx_file(path) {
        return Ok(SourceProbe {
            kind: SourceKind::Dpx,
            frame_count: 1,
        });
    }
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
    let segments: &[Value] = if let Some(array) = value.get("segments").and_then(Value::as_array)
    {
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
    let end = if last < 0 {
        total - 1
    } else {
        last as u64
    };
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
fn build_plan(options: &ExportOptions, probe_cache_frames: usize) -> Result<Vec<PlannedFrame>, String> {
    let mut plan: Vec<PlannedFrame> = Vec::new();
    let extend = |plan: &mut Vec<PlannedFrame>,
                      source: &Path,
                      kind: SourceKind,
                      first: u64,
                      last: u64| {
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
        let (first, last) =
            resolve_range(options.first, options.last, options.count, probe.frame_count)
                .map_err(|e| format!("{OPERATION_NAME}: {}: {e}", source.display()))?;
        extend(&mut plan, source, probe.kind, first, last);
    } else {
        let timeline = options.timeline.as_ref().ok_or_else(|| {
            format!("{OPERATION_NAME}: needs a source or a timeline")
        })?;
        for segment in parse_timeline(timeline)? {
            let probe = probe_source(&segment.source, probe_cache_frames)?;
            let (first, last) =
                resolve_range(segment.first, segment.last, 0, probe.frame_count)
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
        fs::create_dir_all(&directory)
            .map_err(|e| format!("{}: {e}", directory.display()))?;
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
        fs::create_dir_all(&directory)
            .map_err(|e| format!("{}: {e}", directory.display()))?;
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
    fs::create_dir_all(&directory)
        .map_err(|e| format!("{}: {e}", directory.display()))?;
    Ok(Naming {
        directory,
        pattern: format!("{stem}_%04d.dpx"),
    })
}

/// The floating-point samples of a floating-point source.
///
/// The exporter keeps the source's own precision so a binary64 source keeps
/// its values through a conversion instead of being flattened into 16-bit
/// codes first.
enum FloatSamples {
    /// IEEE 754 binary32 values.
    F32(Vec<f32>),
    /// IEEE 754 binary64 values.
    F64(Vec<f64>),
}

impl FloatSamples {
    /// The value at `index`, or zero when the index is past the end.
    fn get(&self, index: usize) -> f64 {
        match self {
            Self::F32(values) => values.get(index).copied().map(f64::from).unwrap_or(0.0),
            Self::F64(values) => values.get(index).copied().unwrap_or(0.0),
        }
    }
}

/// One decoded picture in the exporter's 16-bit RGBA form.
struct FrameSamples {
    width: u32,
    height: u32,
    rgba16: Vec<u16>,
    /// The floating-point samples of a floating-point source, when it carried
    /// them.
    values: Option<FloatSamples>,
    has_alpha: bool,
    /// Source colour signalling, before any export overrides.
    hdr: Option<HdrMetadata>,
}

impl FrameSamples {
    /// The resident footprint of the decoded samples.
    fn resident_bytes(&self) -> u64 {
        let base = (self.rgba16.len() as u64).saturating_mul(std::mem::size_of::<u16>() as u64);
        let floats = match &self.values {
            Some(FloatSamples::F32(values)) => (values.len() as u64).saturating_mul(4),
            Some(FloatSamples::F64(values)) => (values.len() as u64).saturating_mul(8),
            None => 0,
        };
        base.saturating_add(floats)
    }

    /// The descriptor-ordered component values of one pixel.
    ///
    /// Floating-point sources keep their own values, so a headroom above
    /// white survives the conversion; every other source reads back the
    /// normalised 16-bit codes.
    fn channel_values(&self, pixel_index: usize, descriptor: Descriptor) -> [f64; 4] {
        let base = pixel_index * 4;
        let (red, green, blue, alpha) = match &self.values {
            Some(values) => (
                values.get(base),
                values.get(base + 1),
                values.get(base + 2),
                values.get(base + 3),
            ),
            None => (
                f64::from(self.rgba16[base]) / 65_535.0,
                f64::from(self.rgba16[base + 1]) / 65_535.0,
                f64::from(self.rgba16[base + 2]) / 65_535.0,
                f64::from(self.rgba16[base + 3]) / 65_535.0,
            ),
        };
        let alpha = if self.has_alpha { alpha } else { 1.0 };
        match descriptor {
            Descriptor::Luma => [luma709f(red, green, blue), 0.0, 0.0, 0.0],
            Descriptor::Rgb => [red, green, blue, 0.0],
            Descriptor::Rgba => [red, green, blue, alpha],
            Descriptor::Abgr => [alpha, blue, green, red],
        }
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
                        format!(
                            "{OPERATION_NAME}: cannot open {}: {e}",
                            source.display()
                        )
                    })?,
                );
            }
            let reader = readers
                .get_mut(source)
                .ok_or_else(|| format!("{}: the reader vanished", source.display()))?;
            let (frame, mut color) = reader.load_frame_with_color(index as usize).map_err(|e| {
                format!(
                    "{OPERATION_NAME}: cannot read frame {index} of {}: {e}",
                    source.display()
                )
            })?;
            let picture = match frame {
                PrecisionFrame::Rgb16(picture) => picture,
                PrecisionFrame::Yuv(picture) => {
                    if !reader.header().color_explicit {
                        color = picture.color();
                    }
                    picture.to_picture16()
                }
            };
            Ok(picture_samples(&picture, video_hdr(color, reader.hdr_boxes())))
        }
        SourceKind::Still => {
            let selector = FrameSelector {
                frame: Some(0),
                ..FrameSelector::default()
            };
            let frame = read_source_frame(source, &selector, 0).map_err(|e| {
                format!("{OPERATION_NAME}: cannot read {}: {e}", source.display())
            })?;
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
        SourceKind::Dpx => {
            let bytes = fs::read(source)
                .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
            let image = dpx_codec::read(&bytes)
                .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
            Ok(dpx_samples(&image))
        }
    }
}

/// The exporter's view of a DPX still, carrying the source's HDR metadata.
fn dpx_samples(image: &dpx_codec::DpxImage) -> FrameSamples {
    let width = image.header.width as usize;
    let height = image.header.height as usize;
    let descriptor = image.header.descriptor;
    let channels = descriptor.channels();
    let pixel_count = width * height;
    let float_source = image.header.format.is_float();
    let mut rgba16 = Vec::with_capacity(pixel_count * 4);
    let mut floats32: Vec<f32> = Vec::new();
    let mut floats64: Vec<f64> = Vec::new();
    if float_source {
        floats32.reserve(pixel_count * 4);
        floats64.reserve(pixel_count * 4);
    }
    for pixel in 0..pixel_count {
        let base = pixel * channels;
        let mut rgb = [0.0f64; 3];
        let mut alpha = 1.0f64;
        for channel in 0..channels {
            let value = image
                .raster
                .normalised(base + channel, image.header.format)
                .unwrap_or(0.0);
            match descriptor {
                Descriptor::Luma => rgb = [value, value, value],
                Descriptor::Rgb => rgb[channel] = value,
                Descriptor::Rgba => {
                    if channel < 3 {
                        rgb[channel] = value;
                    } else {
                        alpha = value;
                    }
                }
                Descriptor::Abgr => {
                    if channel == 0 {
                        alpha = value;
                    } else {
                        rgb[3 - channel] = value;
                    }
                }
            }
        }
        rgba16.push(dpx_codec::quantise(rgb[0]));
        rgba16.push(dpx_codec::quantise(rgb[1]));
        rgba16.push(dpx_codec::quantise(rgb[2]));
        rgba16.push(dpx_codec::quantise(alpha));
        if float_source {
            match &image.raster {
                dpx_codec::Raster::Doubles(_) => {
                    floats64.extend_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
                }
                _ => {
                    floats32.extend_from_slice(&[
                        rgb[0] as f32,
                        rgb[1] as f32,
                        rgb[2] as f32,
                        alpha as f32,
                    ]);
                }
            }
        }
    }
    let values = if float_source {
        Some(if floats64.is_empty() {
            FloatSamples::F32(floats32)
        } else {
            FloatSamples::F64(floats64)
        })
    } else {
        None
    };
    FrameSamples {
        width: image.header.width,
        height: image.header.height,
        rgba16,
        values,
        has_alpha: descriptor.has_alpha(),
        hdr: Some(image.header.hdr.clone()),
    }
}

/// Translate CICP tags before converting a precision picture to RGBA.
/// The numeric tables for CICP and DPX are different.
fn video_hdr(
    color: disc_library::time_remap::ColorMetadata,
    boxes: &[([u8; 4], Vec<u8>)],
) -> HdrMetadata {
    let transfer = match color.transfer_characteristics {
        5 => Transfer::Bt601_625,
        6 => Transfer::Bt601_525,
        8 => Transfer::Linear,
        13 => Transfer::Srgb,
        14 | 15 => Transfer::Bt2020,
        16 => Transfer::St2084,
        18 => Transfer::Bt2100,
        _ => Transfer::Bt709,
    };
    let colorimetric = match color.primaries {
        5 => Colorimetric::Bt601_625,
        6 => Colorimetric::Bt601_525,
        9 => Colorimetric::Bt2020,
        11 => Colorimetric::DciP3,
        12 => Colorimetric::DisplayP3,
        _ => Colorimetric::Bt709,
    };
    let mut extended = None;
    for (kind, data) in boxes {
        match kind {
            b"mdcv" => {
                if let Some(display) = disc_library::hdr_metadata::parse_mastering(data) {
                    let block = extended.get_or_insert_with(HdrExtended::default);
                    let coordinate = |n| f32::from(n) / 50_000.0;
                    for (pair, (x, y)) in block
                        .mastering_primaries
                        .chunks_exact_mut(2)
                        .zip(display.display_primaries)
                    {
                        pair.copy_from_slice(&[coordinate(x), coordinate(y)]);
                    }
                    block.mastering_white_point = [
                        coordinate(display.white_point.0),
                        coordinate(display.white_point.1),
                    ];
                    block.mastering_min_luminance = display.min_luminance_cd_m2();
                    block.mastering_luminance = display.max_luminance_cd_m2();
                }
            }
            b"clli" => {
                if let Some(light) = disc_library::hdr_metadata::parse_content_light(data) {
                    let block = extended.get_or_insert_with(HdrExtended::light_levels);
                    block.max_content_light_level = light.max_content_light_level;
                    block.max_frame_average_light_level = light.max_frame_average_light_level;
                }
            }
            _ => {}
        }
    }
    HdrMetadata {
        transfer,
        colorimetric,
        extended,
        ..HdrMetadata::default()
    }
}

fn preview_hdr(color: &disc_library::preview_media_io::ColorMetadata) -> Option<HdrMetadata> {
    // Untagged stills receive the preview display defaults. They have no
    // source signalling to override the exporter's ordinary BT.709 default.
    if color == &disc_library::preview_media_io::ColorMetadata::default() {
        return None;
    }
    let transfer = match color.transfer.as_str() {
        "pq" | "smpte2084" => Transfer::St2084,
        "hlg" | "arib-std-b67" => Transfer::Bt2100,
        "linear" => Transfer::Linear,
        "srgb" => Transfer::Srgb,
        "bt601" => Transfer::Bt601_525,
        "bt2020" => Transfer::Bt2020,
        _ => Transfer::Bt709,
    };
    let colorimetric = match color.primaries.as_str() {
        "bt2020" => Colorimetric::Bt2020,
        "display_p3" | "p3" => Colorimetric::DisplayP3,
        "dci_p3" => Colorimetric::DciP3,
        "bt601" => Colorimetric::Bt601_525,
        _ => Colorimetric::Bt709,
    };
    let extended =
        (color.mastering_max_nits.is_some() || color.max_cll.is_some() || color.max_fall.is_some())
            .then(|| HdrExtended {
                mastering_luminance: color.mastering_max_nits.unwrap_or(0.0),
                max_content_light_level: color.max_cll.unwrap_or(0),
                max_frame_average_light_level: color.max_fall.unwrap_or(0),
                ..HdrExtended::default()
            });
    Some(HdrMetadata {
        transfer,
        colorimetric,
        extended,
        ..HdrMetadata::default()
    })
}

/// The exporter's view of a precision picture.
fn picture_samples(picture: &Picture, hdr: HdrMetadata) -> FrameSamples {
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
        values: None,
        has_alpha: picture.has_alpha(),
        hdr: Some(hdr),
    }
}

/// The exporter's view of a preview frame.
fn frame_samples(frame: &FrameData) -> FrameSamples {
    if !frame.rgba16.is_empty() {
        return FrameSamples {
            width: frame.width,
            height: frame.height,
            rgba16: frame.rgba16.clone(),
            values: None,
            has_alpha: frame.has_alpha,
            hdr: preview_hdr(&frame.color),
        };
    }
    let mut rgba16 =
        Vec::with_capacity((frame.width as usize) * (frame.height as usize) * 4);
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
        values: None,
        has_alpha: frame.has_alpha,
        hdr: preview_hdr(&frame.color),
    }
}

/// ITU-R BT.709 luma of one floating-point colour.
#[inline]
fn luma709f(red: f64, green: f64, blue: f64) -> f64 {
    red * 0.2126 + green * 0.7152 + blue * 0.0722
}

/// The HDR metadata one output frame declares.
#[derive(Clone, Debug)]
struct ResolvedHdr {
    /// The transfer characteristic.
    transfer: Transfer,
    /// The colorimetric specification.
    colorimetric: Colorimetric,
    /// The extended metadata block, when the output carries one.
    extended: Option<HdrExtended>,
}

/// Resolve the HDR metadata one output frame declares.
///
/// An explicit request value always wins. Otherwise the source's metadata is
/// carried over in preserve mode, and the export falls back to BT.709 when
/// the source carries none.
fn resolve_hdr(
    options: &ExportOptions,
    source: Option<&HdrMetadata>,
) -> Result<ResolvedHdr, String> {
    let inherit = options.hdr.mode == HdrMode::Preserve;
    let transfer = options
        .transfer
        .or_else(|| source.filter(|_| inherit).map(|hdr| hdr.transfer))
        .unwrap_or(Transfer::Bt709);
    let colorimetric = options
        .colorimetric
        .or_else(|| source.filter(|_| inherit).map(|hdr| hdr.colorimetric))
        .unwrap_or(Colorimetric::Bt709);
    let mut extended = match options.hdr.mode {
        HdrMode::Preserve => source.and_then(|hdr| hdr.extended.clone()),
        HdrMode::Replace => None,
    };
    if options.hdr.names_extended() {
        let mut block = extended.unwrap_or_else(HdrExtended::light_levels);
        if options.hdr.names_display() && block.mastering_luminance == 0.0 {
            block.mastering_luminance = HdrExtended::default().mastering_luminance;
        }
        if let Some(primaries) = options.hdr.mastering_primaries {
            block.mastering_primaries = primaries;
        }
        if let Some(point) = options.hdr.mastering_white_point {
            block.mastering_white_point = point;
        }
        if let Some(min) = options.hdr.mastering_min_luminance {
            block.mastering_min_luminance = min;
        }
        if let Some(luminance) = options.hdr.mastering_luminance {
            block.mastering_luminance = luminance;
        }
        if let Some(max_cll) = options.hdr.max_content_light_level {
            block.max_content_light_level = max_cll;
        }
        if let Some(max_fall) = options.hdr.max_frame_average_light_level {
            block.max_frame_average_light_level = max_fall;
        }
        block.validate()?;
        extended = Some(block);
    }
    if extended.is_some() && options.version == DpxVersion::V1 {
        if options.hdr.names_extended() {
            return Err(format!(
                "{OPERATION_NAME}: DPX V1.0 cannot carry standards-based HDR metadata, choose the v2 version"
            ));
        }
        extended = None;
    }
    Ok(ResolvedHdr {
        transfer,
        colorimetric,
        extended,
    })
}

/// The reference code and quantity range one output declares.
///
/// The codes always describe the raster the export writes, so the file stays
/// self-consistent. A floating-point output keeps the source's quantities,
/// which is where an HDR file records its light range.
fn reference_range(
    options: &ExportOptions,
    format: SampleFormat,
    source: Option<&HdrMetadata>,
) -> (u32, f32, u32, f32) {
    if format.is_float() {
        if let (HdrMode::Preserve, Some(hdr)) = (options.hdr.mode, source) {
            return (
                0,
                hdr.reference_low_quantity,
                dpx_codec::reference_high_code(format),
                hdr.reference_high_quantity,
            );
        }
    }
    (
        0,
        0.0,
        dpx_codec::reference_high_code(format),
        1.0,
    )
}

/// Encode a contiguous band of scanlines `[start_row .. start_row + row_count)`
/// into its pre-allocated output slice. Every scanline is independent so
/// bands run safely in parallel with deterministic byte-for-byte results.
fn encode_row_band(
    samples: &FrameSamples,
    image: &DpxHeader,
    start_row: usize,
    row_count: usize,
    line_bytes: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let width = samples.width as usize;
    let descriptor = image.descriptor;
    let format = image.format;
    let channels = descriptor.channels();
    let mut datums: Vec<Datum> = Vec::with_capacity(width * channels);
    for local_row in 0..row_count {
        let row = start_row + local_row;
        let row_start = row * width;
        let line = &mut dst[local_row * line_bytes..(local_row + 1) * line_bytes];
        datums.clear();
        if format.is_float() {
            for col in 0..width {
                let values = samples.channel_values(row_start + col, descriptor);
                for channel in 0..channels {
                    datums.push(Datum::Value(values[channel]));
                }
            }
        } else {
            for col in 0..width {
                let values = dpx_codec::pixel_datums(
                    &samples.rgba16,
                    samples.has_alpha,
                    row_start + col,
                    descriptor,
                );
                for channel in 0..channels {
                    datums.push(Datum::Code(dpx_codec::scale_code(values[channel], format)));
                }
            }
        }
        image.pack_scanline(&datums, line)?;
    }
    Ok(())
}

/// The HDR metadata one output frame declares.
///
/// The source's metadata is carried over in preserve mode, the request's
/// values win over it, and the reference range always describes the raster
/// the frame carries.
fn frame_hdr(
    options: &ExportOptions,
    format: SampleFormat,
    source: Option<&HdrMetadata>,
) -> Result<HdrMetadata, String> {
    let resolved = resolve_hdr(options, source)?;
    let (low_code, low_quantity, high_code, high_quantity) =
        reference_range(options, format, source);
    Ok(HdrMetadata {
        transfer: resolved.transfer,
        colorimetric: resolved.colorimetric,
        reference_low_code: low_code,
        reference_low_quantity: low_quantity,
        reference_high_code: high_code,
        reference_high_quantity: high_quantity,
        extended: resolved.extended,
    })
}

/// Encode one decoded picture as the bytes of a SMPTE 268M DPX file,
/// reserving its buffer under the active R16 memory budget and parallelizing
/// scanline conversion across `row_workers` CPU threads.
fn encode_frame_parallel(
    samples: &FrameSamples,
    options: &ExportOptions,
    descriptor: Descriptor,
    format: SampleFormat,
    hdr: &HdrMetadata,
    row_workers: usize,
    resources: &ResolvedResources,
) -> Result<(Vec<u8>, BudgetLease), String> {
    let height = samples.height as usize;
    let line_bytes = dpx_codec::scanline_bytes(samples.width, descriptor, format);
    let raster_bytes = dpx_codec::raster_bytes(samples.width, samples.height, descriptor, format);
    let image = DpxHeader {
        version: options.version,
        endianness: options.endianness,
        width: samples.width,
        height: samples.height,
        descriptor,
        format,
        hdr: hdr.clone(),
    };
    let layout = image.layout();
    let total_bytes = layout
        .length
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

    let (header_bytes, raster_bytes_slice) = out.split_at_mut(layout.length);
    dpx_codec::write_header(header_bytes, &image, raster_bytes)?;
    let image = &image;

    let effective_row_workers = row_workers.min(height).max(1);
    if effective_row_workers <= 1 || height == 0 {
        encode_row_band(
            samples,
            image,
            0,
            height,
            line_bytes,
            raster_bytes_slice,
        )?;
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
                        image,
                        band_start,
                        rows,
                        line_bytes,
                        band_dst,
                    )
                    .expect("scanline packing succeeds for a validated format");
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
    /// Configured integer depth. The sample family selects the actual precision.
    pub bit_depth: u8,
    /// The sample format written.
    pub sample_format: SampleFormat,
    /// The sample family the request asked for.
    pub sample_layout: SampleLayout,
    /// The DPX revision written.
    pub version: DpxVersion,
    /// The endianness written.
    pub endianness: Endianness,
    /// The descriptor written.
    pub descriptor: Descriptor,
    /// Colour and static metadata from the first written frame.
    pub hdr: HdrMetadata,
    /// What the export did with the source's HDR metadata.
    pub hdr_metadata: HdrMode,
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
        let levels = self.hdr.extended.as_ref();
        let display = levels.filter(|block| block.mastering_luminance != 0.0);
        let extension = self.hdr.needs_extension(self.sample_format);
        json!({
            "output": self.output.to_string_lossy(),
            "directory": self.directory.to_string_lossy(),
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "bit_depth": self.bit_depth,
            "sample_bit_depth": self.sample_format.bit_size(),
            "sample_format": self.sample_format.label(),
            "sample_layout": self.sample_layout.label(),
            "version": self.version.label(),
            "endianness": self.endianness.label(),
            "descriptor": self.descriptor.label(),
            "descriptor_code": self.descriptor.wire_code(extension),
            "header_version": if extension { "V2.0HDR" } else if self.version == DpxVersion::V1 { "V1.0" } else { "V2.0" },
            "depth_code": self.sample_format.depth_code(),
            "transfer": self.hdr.transfer.label(),
            "transfer_code": self.hdr.transfer.code(),
            "colorimetric": self.hdr.colorimetric.label(),
            "colorimetric_code": self.hdr.colorimetric.code(),
            "hdr_metadata": self.hdr_metadata.label(),
            "hdr_extended": levels.is_some(),
            "max_content_light_level": levels.map(|block| block.max_content_light_level).filter(|&n| n != 0),
            "max_frame_average_light_level": levels.map(|block| block.max_frame_average_light_level).filter(|&n| n != 0),
            "mastering_primaries": display.map(|block| block.mastering_primaries),
            "mastering_white_point": display.map(|block| block.mastering_white_point),
            "mastering_min_luminance": display.map(|block| block.mastering_min_luminance),
            "mastering_luminance": display.map(|block| block.mastering_luminance),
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
    let format = options.sample_format.format(options.bit_depth);
    let first_hdr = frame_hdr(options, format, first_samples.hdr.as_ref())?;
    // The budget estimate uses the largest header the chosen version can
    // carry, so a frame that gains the extended HDR block never overshoots
    // the ceiling.
    let budget_header_bytes = dpx_codec::header_layout(
        options.version,
        options.version == DpxVersion::V2,
    )
    .length;
    let encoded_frame_bytes = budget_header_bytes
        .checked_add(dpx_codec::raster_bytes(
            expected_width,
            expected_height,
            descriptor,
            format,
        ))
        .ok_or_else(|| format!("{OPERATION_NAME}: encoded DPX buffer size overflows"))? as u64;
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
        let per_worker_budget = (ceiling / frame_workers as u64).saturating_sub(encoded_frame_bytes);
        let decoded_bytes = first_samples.resident_bytes().max(1);
        let budget_cache_cap = (per_worker_budget / decoded_bytes).max(1) as usize;
        resources.read_cache_frames.min(budget_cache_cap).max(1)
    } else {
        resources.read_cache_frames
    };

    // Fast path for single-frame export: reuse already-decoded frame 0 and
    // parallelize scanline encoding across `row_workers` CPU threads.
    if plan.len() == 1 {
        let (bytes, _lease) = encode_frame_parallel(
            &first_samples,
            options,
            descriptor,
            format,
            &first_hdr,
            row_workers,
            &resources,
        )?;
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
            sample_format: format,
            sample_layout: options.sample_format,
            version: options.version,
            endianness: options.endianness,
            descriptor,
            hdr: first_hdr,
            hdr_metadata: options.hdr.mode,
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
                    let hdr = match frame_hdr(options, format, samples.hdr.as_ref()) {
                        Ok(hdr) => hdr,
                        Err(error) => {
                            *failure_ref.lock().unwrap() = Some(error);
                            break;
                        }
                    };
                    let (bytes, _lease) = match encode_frame_parallel(
                        &samples,
                        options,
                        descriptor,
                        format,
                        &hdr,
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
        sample_format: format,
        sample_layout: options.sample_format,
        version: options.version,
        endianness: options.endianness,
        descriptor,
        hdr: first_hdr,
        hdr_metadata: options.hdr.mode,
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

/// Read the extended HDR metadata a request asks for.
fn parse_hdr_options(request: &Value) -> Result<HdrOptions, String> {
    let mode = match request
        .get("hdr_metadata")
        .and_then(Value::as_str)
        .map(str::trim)
    {
        Some(name) => HdrMode::from_label(name).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} hdr_metadata {name}; expected one of {}",
                HDR_METADATA_MODES.join(", ")
            )
        })?,
        None => HdrMode::Preserve,
    };
    let mastering_primaries = coordinates(request, "mastering_primaries")?;
    let mastering_white_point = coordinates(request, "mastering_white_point")?;
    let luminance = |field: &str, unset: f64| -> Result<Option<f64>, String> {
        let Some(value) = request.get(field) else {
            return Ok(None);
        };
        let value = parse_f64(field, value)?;
        if value == unset {
            return Ok(None);
        }
        if !(0.0..=f64::from(u32::MAX) / 10_000.0).contains(&value) {
            return Err(format!("invalid {OPERATION_NAME} {field}, expected finite nonnegative nits in the DPX range"));
        }
        Ok(Some(value))
    };
    let mastering_luminance = luminance("mastering_luminance", 0.0)?;
    let mastering_min_luminance = luminance("mastering_min_luminance", -1.0)?;
    let max_content_light_level = match request.get("max_content_light_level") {
        Some(value) => {
            let level = parse_u16("max_content_light_level", value)?;
            (level > 0).then_some(level)
        }
        None => None,
    };
    let max_frame_average_light_level = match request.get("max_frame_average_light_level") {
        Some(value) => {
            let level = parse_u16("max_frame_average_light_level", value)?;
            (level > 0).then_some(level)
        }
        None => None,
    };
    Ok(HdrOptions {
        mode,
        mastering_primaries,
        mastering_white_point,
        mastering_min_luminance,
        mastering_luminance,
        max_content_light_level,
        max_frame_average_light_level,
    })
}

/// Check the original numbers before narrowing. Text settings also admit
/// values such as NaN and infinity that cannot occur as JSON numbers.
fn coordinates<const N: usize>(request: &Value, field: &str) -> Result<Option<[f32; N]>, String> {
    let invalid = || {
        format!("invalid {OPERATION_NAME} {field}, expected {N} finite xy coordinates in 0..1 with x + y <= 1")
    };
    let mut values = [0.0f64; N];
    match request.get(field) {
        None => return Ok(None),
        Some(Value::String(text)) if text.trim().is_empty() => return Ok(None),
        Some(Value::String(text)) => {
            let mut parts = text.split(',');
            for slot in &mut values {
                *slot = parts
                    .next()
                    .ok_or_else(invalid)?
                    .trim()
                    .parse()
                    .map_err(|_| invalid())?;
            }
            if parts.next().is_some() {
                return Err(invalid());
            }
        }
        Some(Value::Array(items)) if items.len() == N => {
            for (slot, item) in values.iter_mut().zip(items) {
                *slot = parse_f64(field, item)?;
            }
        }
        _ => return Err(invalid()),
    }
    if values.chunks_exact(2).any(|xy| {
        !(0.0..=1.0).contains(&xy[0]) || !(0.0..=1.0).contains(&xy[1]) || xy[0] + xy[1] > 1.0
    }) {
        return Err(invalid());
    }
    Ok(Some(values.map(|n| n as f32)))
}

/// Read one floating-point request field.
///
/// The value arrives as a number from the GUI and the served path, and as
/// text from a saved setting or a command-line parameter.
fn parse_f64(field: &str, value: &Value) -> Result<f64, String> {
    if let Some(number) = value.as_f64() {
        return Ok(number);
    }
    if let Some(text) = value.as_str() {
        return text.trim().parse::<f64>().map_err(|_| {
            format!("unknown {OPERATION_NAME} {field} {text:?}; expected a number")
        });
    }
    Err(format!("unknown {OPERATION_NAME} {field} {value}"))
}

/// Read one 16-bit unsigned request field.
fn parse_u16(field: &str, value: &Value) -> Result<u16, String> {
    let number = match value.as_u64() {
        Some(number) => number,
        None => match value.as_str() {
            Some(text) => text.trim().parse::<u64>().map_err(|_| {
                format!("unknown {OPERATION_NAME} {field} {text:?}; expected 0 to 65535")
            })?,
            None => return Err(format!("unknown {OPERATION_NAME} {field} {value}")),
        },
    };
    u16::try_from(number)
        .map_err(|_| format!("unknown {OPERATION_NAME} {field} {number}; expected 0 to 65535"))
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
    let endianness =
        match request.get("endianness").and_then(Value::as_str).map(str::trim) {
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
    let descriptor =
        match request.get("descriptor").and_then(Value::as_str).map(str::trim) {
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
    let transfer = match request.get("transfer").and_then(Value::as_str).map(str::trim) {
        Some("inherit") | None => None,
        Some("linear") => Some(Transfer::Linear),
        Some("bt709") => Some(Transfer::Bt709),
        Some("pq") => Some(Transfer::St2084),
        Some("hlg") => Some(Transfer::Bt2100),
        Some(name) => {
            return Err(format!(
                "unknown {OPERATION_NAME} transfer {name}; expected one of {}",
                TRANSFERS.join(", ")
            ))
        }
    };
    let colorimetric =
        match request.get("colorimetric").and_then(Value::as_str).map(str::trim) {
            Some("inherit") | None => None,
            Some("bt709") => Some(Colorimetric::Bt709),
            Some("bt2020") => Some(Colorimetric::Bt2020),
            Some(name) => {
                return Err(format!(
                    "unknown {OPERATION_NAME} colorimetric {name}; expected one of {}",
                    COLORIMETRICS.join(", ")
                ))
            }
        };
    let version = match request.get("version").and_then(Value::as_str).map(str::trim) {
        Some("v1") => DpxVersion::V1,
        Some("v2") | None => DpxVersion::V2,
        Some(name) => {
            return Err(format!(
                "unknown {OPERATION_NAME} version {name}; expected one of {}",
                VERSIONS.join(", ")
            ))
        }
    };
    let sample_format = match request
        .get("sample_format")
        .and_then(Value::as_str)
        .map(str::trim)
    {
        Some(name) => SampleLayout::from_label(name).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} sample_format {name}; expected one of {}",
                SAMPLE_FORMATS.join(", ")
            )
        })?,
        None => SampleLayout::Integer,
    };
    let hdr = parse_hdr_options(request)?;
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
        colorimetric,
        version,
        sample_format,
        hdr,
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
    fn the_request_names_the_version_the_sample_format_and_the_hdr_metadata() {
        let request = json!({
            "source": "/tmp/in.mov",
            "output": "/tmp/out",
            "version": "v1",
            "sample_format": "float32",
            "transfer": "pq",
            "colorimetric": "bt2020",
            "hdr_metadata": "replace",
            "mastering_luminance": 1000.0,
            "max_content_light_level": 4000,
            "max_frame_average_light_level": 600,
            "mastering_primaries": "0.708,0.292,0.170,0.797,0.131,0.046",
        });
        let options = options_from_request(&request).expect("the request parses");
        assert_eq!(options.version, DpxVersion::V1);
        assert_eq!(options.sample_format, SampleLayout::Float32);
        assert_eq!(options.transfer, Some(Transfer::St2084));
        assert_eq!(options.colorimetric, Some(Colorimetric::Bt2020));
        assert_eq!(options.hdr.mode, HdrMode::Replace);
        assert_eq!(options.hdr.mastering_luminance, Some(1000.0));
        assert_eq!(options.hdr.max_content_light_level, Some(4000));
        assert_eq!(options.hdr.max_frame_average_light_level, Some(600));
        assert_eq!(
            options.hdr.mastering_primaries,
            Some([0.708, 0.292, 0.170, 0.797, 0.131, 0.046])
        );
    }

    #[test]
    fn an_absent_choice_inherits_and_an_unknown_one_is_refused() {
        let options = options_from_request(&json!({
            "source": "/tmp/in.mov",
            "output": "/tmp/out"
        }))
        .expect("a bare request parses");
        assert_eq!(options.version, DpxVersion::V2);
        assert_eq!(options.sample_format, SampleLayout::Integer);
        assert_eq!(options.transfer, None);
        assert_eq!(options.colorimetric, None);
        assert_eq!(options.hdr.mode, HdrMode::Preserve);

        let error = options_from_request(&json!({
            "source": "/tmp/in.mov",
            "output": "/tmp/out",
            "sample_format": "float8"
        }))
        .expect_err("an unknown sample format is refused");
        assert!(error.contains("float8"), "{error}");
        assert!(error.contains("float64"), "{error}");
    }

    #[test]
    fn mastering_values_are_validated_before_narrowing_and_before_encoding() {
        for invalid in ["NaN", "Inf", "-inf", "1e400", "-0.1", "1.000000001", "0.9"] {
            let value = format!("0.64,0.33,0.30,0.60,0.15,{invalid}");
            let error = parse_hdr_options(&json!({"mastering_primaries": value})).unwrap_err();
            assert!(error.contains("mastering_primaries"));
        }
        for input in [
            json!({"mastering_white_point": "NaN,0.33"}),
            json!({"mastering_white_point": [0.81, 0.32]}),
            json!({"mastering_luminance": "Infinity"}),
            json!({"mastering_luminance": -0.01}),
            json!({"mastering_min_luminance": "NaN"}),
        ] {
            assert!(parse_hdr_options(&input).is_err(), "{input}");
        }
        let mut options = ExportOptions::default();
        options.hdr.mastering_min_luminance = Some(10.0);
        options.hdr.mastering_luminance = Some(5.0);
        assert!(resolve_hdr(&options, None).is_err());
    }

    #[test]
    fn hdr_metadata_resolution_prefers_the_request_then_the_source() {
        let source = HdrMetadata {
            transfer: Transfer::St2084,
            colorimetric: Colorimetric::Bt2020,
            extended: Some(HdrExtended {
                max_content_light_level: 1000,
                ..HdrExtended::default()
            }),
            ..HdrMetadata::default()
        };
        let mut options = ExportOptions::default();

        // Preserve mode carries the source metadata into the output.
        let resolved = resolve_hdr(&options, Some(&source)).expect("the metadata resolves");
        assert_eq!(resolved.transfer, Transfer::St2084);
        assert_eq!(resolved.colorimetric, Colorimetric::Bt2020);
        assert_eq!(
            resolved
                .extended
                .as_ref()
                .map(|block| block.max_content_light_level),
            Some(1000)
        );

        // An explicit request wins over the source.
        options.transfer = Some(Transfer::Linear);
        let resolved = resolve_hdr(&options, Some(&source)).expect("the metadata resolves");
        assert_eq!(resolved.transfer, Transfer::Linear);
        assert_eq!(resolved.colorimetric, Colorimetric::Bt2020);

        // Replace mode drops the source metadata the request does not name.
        options.hdr.mode = HdrMode::Replace;
        let resolved = resolve_hdr(&options, Some(&source)).expect("the metadata resolves");
        assert_eq!(resolved.transfer, Transfer::Linear);
        assert!(resolved.extended.is_none());
    }

    #[test]
    fn a_v1_header_refuses_the_extended_hdr_metadata_it_cannot_hold() {
        let mut options = ExportOptions::default();
        options.version = DpxVersion::V1;
        options.hdr.max_content_light_level = Some(4000);
        let error = resolve_hdr(&options, None).expect_err("the V1 header cannot hold the block");
        assert!(error.contains("v2"), "{error}");

        // A preserved block is dropped instead of failing the export.
        options.hdr.mode = HdrMode::Preserve;
        options.hdr.max_content_light_level = None;
        let source = HdrMetadata {
            extended: Some(HdrExtended::default()),
            ..HdrMetadata::default()
        };
        let resolved = resolve_hdr(&options, Some(&source)).expect("the preserved block is dropped");
        assert!(resolved.extended.is_none());
    }

    #[test]
    fn the_reference_range_describes_the_raster_the_export_writes() {
        let options = ExportOptions::default();
        assert_eq!(
            reference_range(&options, SampleFormat::Bits10, None),
            (0, 0.0, 1_023, 1.0)
        );
        assert_eq!(
            reference_range(&options, SampleFormat::Float32, None),
            (0, 0.0, 1.0f32.to_bits(), 1.0)
        );

        // A floating-point output keeps the source's light range.
        let source = HdrMetadata {
            reference_low_quantity: 0.0,
            reference_high_quantity: 100.0,
            ..HdrMetadata::default()
        };
        assert_eq!(
            reference_range(&options, SampleFormat::Float64, Some(&source)),
            (0, 0.0, 1.0f32.to_bits(), 100.0)
        );
        // An integer output cannot hold values above white, so it describes
        // its own range instead.
        assert_eq!(
            reference_range(&options, SampleFormat::Bits16, Some(&source)),
            (0, 0.0, 65_535, 1.0)
        );
    }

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
        assert_eq!(res_unmeasured.read_cache_frames, PERFORMANCE_READ_CACHE_FRAMES);
        assert_eq!(res_unmeasured.probe_cache_frames, PERFORMANCE_PROBE_CACHE_FRAMES);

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
        let _budget_guard = memory_budget::SharedBudgetTestGuard::lock();
        let data = crate::overrides::TestDataDir::new("dpx-local-budget-isolation");
        let ppm = data.path.join("primaries.ppm");
        fs::write(&ppm, b"P6\n4 4\n255\n".iter().copied().chain(std::iter::repeat_n(0x80u8, 4 * 4 * 3)).collect::<Vec<_>>())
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
        let err = export(&auto_opts).expect_err("auto request must still enforce tight shared ceiling");
        assert!(
            err.contains("memory budget") || err.contains("resident memory"),
            "unexpected error: {err}"
        );

        memory_budget::apply_shared_config(saved);
    }
}
