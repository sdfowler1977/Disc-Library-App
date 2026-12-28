//! DPX image-sequence export (SMPTE DPX).
//!
//! Writes DPX frames from a single source or from a multi-segment timeline
//! document, with the bit depth, endianness, descriptor, transfer
//! characteristic, frame range and output naming all chosen at runtime
//! through the CLI, the RPC surface, saved settings and the GUI.
//!
//! The header and raster follow SMPTE 268M-2003 (DPX V2.0): a 1664-byte
//! generic header (file information, image information, and image source
//! information) whose u32/u16 fields carry the file's endianness behind an
//! SDPX/XPDS magic, B,G,R,(A) on-disk sample ordering for descriptors 50 and
//! 51 (and A,B,G,R for descriptor 52), ITU-R BT.709 luma matching
//! colorimetric code 6, packing 0 for 8- and 16-bit rasters, and packing 1
//! (Method A, leading padding) for 10- and 12-bit rasters.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Value};

use crate::footage::{PrecisionFrame, PrecisionVideoReader};
use disc_library::preview_media_io::{read_source_frame, FrameData, FrameSelector};
use crate::time_remap::Picture;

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
/// The reader cache the exporter gives each source it decodes.
const READ_CACHE_FRAMES: usize = 4;
/// The reader cache the probe opens with while it counts frames.
const PROBE_CACHE_FRAMES: usize = 2;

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
        }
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
fn probe_source(path: &Path) -> Result<SourceProbe, String> {
    if let Ok(reader) = PrecisionVideoReader::open(path, PROBE_CACHE_FRAMES) {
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
    Some(last + 1)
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
        let end = (first + count - 1).min(total - 1);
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
fn build_plan(options: &ExportOptions) -> Result<Vec<PlannedFrame>, String> {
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
        let probe = probe_source(source)?;
        let (first, last) =
            resolve_range(options.first, options.last, options.count, probe.frame_count)
                .map_err(|e| format!("{OPERATION_NAME}: {}: {e}", source.display()))?;
        extend(&mut plan, source, probe.kind, first, last);
    } else {
        let timeline = options.timeline.as_ref().ok_or_else(|| {
            format!("{OPERATION_NAME}: needs a source or a timeline")
        })?;
        for segment in parse_timeline(timeline)? {
            let probe = probe_source(&segment.source)?;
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

impl Naming {
    /// The path one output index maps to.
    fn path(&self, output_index: usize, name_start: i64) -> PathBuf {
        let number = name_start + output_index as i64;
        self.directory.join(render_pattern(&self.pattern, number))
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
    let carried = pattern.len() >= 4
        && pattern[pattern.len() - 4..].eq_ignore_ascii_case(".dpx");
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
        let directory = parent_directory(output);
        fs::create_dir_all(&directory)
            .map_err(|e| format!("{}: {e}", directory.display()))?;
        return Ok(Naming {
            directory,
            pattern: with_dpx_extension(output_text),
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

/// One decoded picture in the exporter's 16-bit RGBA form.
struct FrameSamples {
    width: u32,
    height: u32,
    rgba16: Vec<u16>,
    has_alpha: bool,
}

/// Decode one frame of a planned source.
fn decode_frame(
    readers: &mut HashMap<PathBuf, PrecisionVideoReader>,
    source: &Path,
    kind: SourceKind,
    index: u64,
) -> Result<FrameSamples, String> {
    match kind {
        SourceKind::Precision => {
            if !readers.contains_key(source) {
                readers.insert(
                    source.to_owned(),
                    PrecisionVideoReader::open(source, READ_CACHE_FRAMES).map_err(|e| {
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
        has_alpha: frame.has_alpha,
    }
}

/// Scale one 16-bit sample down to the requested bit depth.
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

/// Write the complete 1664-byte SMPTE 268M-2003 generic DPX header.
fn write_header(
    out: &mut Vec<u8>,
    width: u32,
    height: u32,
    descriptor: Descriptor,
    transfer: Transfer,
    endianness: Endianness,
    bit_depth: u8,
    raster_bytes: usize,
) {
    let mut header = [0u8; HEADER_SIZE];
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
    put_u32(&mut header, 4, HEADER_SIZE as u32);
    header[8..16].copy_from_slice(HEADER_VERSION);
    put_u32(&mut header, 16, total_size);
    put_u32(&mut header, 20, 1); // ditto key: new header
    put_u32(&mut header, 24, HEADER_SIZE as u32); // generic section header length
    put_u32(&mut header, 28, 0); // industry-specific header length
    put_u32(&mut header, 32, 0); // user-defined header length
    put_u32(&mut header, 764, ENCRYPTION_NONE);

    // Image Information Header (bytes 768..1407).
    put_u16(&mut header, 768, 0); // orientation: left-to-right, top-to-bottom
    put_u16(&mut header, 770, 1); // number of image elements
    put_u32(&mut header, 772, width);
    put_u32(&mut header, 776, height);

    // Image Element 1 (bytes 780..851).
    put_u32(&mut header, 780, 0); // data sign: unsigned
    put_u32(&mut header, 784, 0); // reference low data code
    put_u32(&mut header, 788, 0.0_f32.to_bits()); // reference low quantity
    put_u32(&mut header, 792, ref_high); // reference high data code
    put_u32(&mut header, 796, 1.0_f32.to_bits()); // reference high quantity
    header[800] = descriptor.code();
    header[801] = transfer.code();
    header[802] = COLORIMETRIC_BT709;
    header[803] = bit_depth;
    put_u16(&mut header, 804, packing_for_bit_depth(bit_depth));
    put_u16(&mut header, 806, 0); // encoding: uncompressed
    put_u32(&mut header, 808, HEADER_SIZE as u32); // image-element data offset
    put_u32(&mut header, 812, 0); // end-of-line padding
    put_u32(&mut header, 816, 0); // end-of-image padding

    // Image Source Information Header (bytes 1408..1663).
    put_u32(&mut header, 1408, 0); // X offset
    put_u32(&mut header, 1412, 0); // Y offset
    put_u32(&mut header, 1628, 1); // pixel aspect ratio X
    put_u32(&mut header, 1632, 1); // pixel aspect ratio Y

    out.extend_from_slice(&header);
}

/// Encode one decoded picture as the bytes of a SMPTE 268M-2003 DPX file.
///
/// Descriptors 50 (RGB) and 51 (RGBA) emit components in on-disk B, G, R, (A)
/// order per SMPTE 268M-2003 Table 1, Note 2; descriptor 52 (ABGR) emits
/// A, B, G, R; descriptor 6 (Luma) emits ITU-R BT.709 luma matching
/// colorimetric code 6. 8-bit and 16-bit rasters declare packing 0 (packed),
/// with 8-bit scanlines zero-padded to 32-bit word boundaries. 10-bit rasters
/// declare packing 1 (Method A) and fill 3 datums per 32-bit word with 2
/// leading padding bits (bits 31..30). 12-bit rasters declare packing 1
/// (Method A) and store each 12-bit datum in bits 11..0 of a 16-bit word with
/// 4 leading padding bits (bits 15..12).
fn encode_frame(
    samples: &FrameSamples,
    options: &ExportOptions,
    descriptor: Descriptor,
) -> Vec<u8> {
    let width = samples.width as usize;
    let height = samples.height as usize;
    let channels_per_pixel = channel_count(descriptor);
    let raster_bytes = raster_byte_len(samples.width, samples.height, descriptor, options.bit_depth);
    let mut out = Vec::with_capacity(HEADER_SIZE + raster_bytes);
    write_header(
        &mut out,
        samples.width,
        samples.height,
        descriptor,
        options.transfer,
        options.endianness,
        options.bit_depth,
        raster_bytes,
    );
    let big = options.endianness.big_endian();
    let write_u16 = |out: &mut Vec<u8>, value: u16| {
        let bytes = if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        out.extend_from_slice(&bytes);
    };
    let write_u32 = |out: &mut Vec<u8>, value: u32| {
        let bytes = if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        out.extend_from_slice(&bytes);
    };
    let pixel_datums = |pixel_index: usize| -> [u16; 4] {
        let base = pixel_index * 4;
        let red = samples.rgba16[base];
        let green = samples.rgba16[base + 1];
        let blue = samples.rgba16[base + 2];
        let alpha = if samples.has_alpha {
            samples.rgba16[base + 3]
        } else {
            u16::MAX
        };
        match descriptor {
            Descriptor::Luma => [luma709(red, green, blue), 0, 0, 0],
            Descriptor::Rgb => [blue, green, red, 0],
            Descriptor::Rgba => [blue, green, red, alpha],
            Descriptor::Abgr => [alpha, blue, green, red],
        }
    };

    for row in 0..height {
        let row_start = row * width;
        match options.bit_depth {
            8 => {
                let raw_bytes = width * channels_per_pixel;
                for col in 0..width {
                    let datums = pixel_datums(row_start + col);
                    for channel in 0..channels_per_pixel {
                        out.push(scale_sample(datums[channel], 8) as u8);
                    }
                }
                let pad = (4 - (raw_bytes % 4)) % 4;
                for _ in 0..pad {
                    out.push(0);
                }
            }
            16 => {
                for col in 0..width {
                    let datums = pixel_datums(row_start + col);
                    for channel in 0..channels_per_pixel {
                        write_u16(&mut out, datums[channel]);
                    }
                }
            }
            12 => {
                // Method A: 4 leading zero padding bits (bits 15..12), 12-bit value in bits 11..0.
                for col in 0..width {
                    let datums = pixel_datums(row_start + col);
                    for channel in 0..channels_per_pixel {
                        write_u16(&mut out, (scale_sample(datums[channel], 12) & 0x0FFF) as u16);
                    }
                }
            }
            _ => {
                // 10-bit Method A: 3 datums per 32-bit word with 2 leading zero padding bits
                // (bits 31..30), datum 0 in bits 29..20, datum 1 in bits 19..10, datum 2 in bits 9..0.
                let mut slot = 0usize;
                let mut word = 0u32;
                for col in 0..width {
                    let datums = pixel_datums(row_start + col);
                    for channel in 0..channels_per_pixel {
                        let sample = scale_sample(datums[channel], 10) & 0x3FF;
                        let shift = 20 - slot * 10;
                        word |= sample << shift;
                        slot += 1;
                        if slot == 3 {
                            write_u32(&mut out, word);
                            word = 0;
                            slot = 0;
                        }
                    }
                }
                if slot > 0 {
                    write_u32(&mut out, word);
                }
            }
        }
    }
    out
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

/// Run the export across CPU workers and collect what was written.
pub fn export(options: &ExportOptions) -> Result<ExportReport, String> {
    let plan = build_plan(options)?;
    let naming = build_naming(options, &plan[0].source)?;
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(plan.len())
        .max(1);
    let written: Mutex<Vec<WrittenFile>> = Mutex::new(Vec::new());
    let state: Mutex<(Option<(u32, u32)>, Option<Descriptor>)> = Mutex::new((None, None));
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let written_ref = &written;
    let state_ref = &state;
    let failure_ref = &failure;
    let naming_ref = &naming;
    std::thread::scope(|scope| {
        for chunk in plan.chunks(plan.len().div_ceil(workers)) {
            scope.spawn(move || {
                let mut readers: HashMap<PathBuf, PrecisionVideoReader> = HashMap::new();
                for frame in chunk {
                    if failure_ref.lock().unwrap().is_some() {
                        break;
                    }
                    let samples =
                        match decode_frame(&mut readers, &frame.source, frame.kind, frame.source_index)
                        {
                            Ok(samples) => samples,
                            Err(error) => {
                                *failure_ref.lock().unwrap() = Some(error);
                                break;
                            }
                        };
                    let descriptor = match options.descriptor {
                        Some(descriptor) => descriptor,
                        None => {
                            let mut guard = state_ref.lock().unwrap();
                            match guard.1 {
                                Some(descriptor) => descriptor,
                                None => {
                                    let descriptor = if samples.has_alpha {
                                        Descriptor::Rgba
                                    } else {
                                        Descriptor::Rgb
                                    };
                                    guard.1 = Some(descriptor);
                                    descriptor
                                }
                            }
                        }
                    };
                    {
                        let mut guard = state_ref.lock().unwrap();
                        match guard.0 {
                            Some((width, height))
                                if (width, height) != (samples.width, samples.height) =>
                            {
                                *failure_ref.lock().unwrap() = Some(format!(
                                    "{OPERATION_NAME}: frame {} is {} x {}, but the first frame is {} x {}",
                                    frame.output_index,
                                    samples.width,
                                    samples.height,
                                    width,
                                    height
                                ));
                                break;
                            }
                            Some(_) => {}
                            None => guard.0 = Some((samples.width, samples.height)),
                        }
                    }
                    let bytes = encode_frame(&samples, options, descriptor);
                    let path = naming_ref.path(frame.output_index, options.name_start);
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
    let resolved = state
        .into_inner()
        .map(|guard| guard.1)
        .ok()
        .flatten();
    let descriptor = options.descriptor.or(resolved).unwrap_or(Descriptor::Rgb);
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
    })
}

/// Run the operation for a request.
pub fn operation(request: &Value) -> Result<Value, String> {
    let options = options_from_request(request)?;
    let report = export(&options)?;
    Ok(report.to_json())
}