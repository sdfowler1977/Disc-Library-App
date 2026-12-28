//! TIFF image-sequence export.
//!
//! Every frame of a source becomes one TIFF picture, written with the bit
//! depth, sample format, strip compression, predictor, plane layout, byte
//! order and strip size the caller chooses at run time. Each file is read back
//! and compared against the raster the encoder started from before the receipt
//! is assembled, so the operation reports what a reader will actually find on
//! disk rather than what it believes it wrote.

use disc_library::preview_media_io::{read_source_frame, FrameSelector};
use disc_library::tiff::{
    decode, encode, raster, Compression, EncodeOptions, PixelFormat, SampleFormat,
};
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The name the registry, the command line, the RPC catalog and the panel use.
pub const OPERATION_NAME: &str = "tiff_sequence_export";

/// The sample widths a request may name.
pub const BIT_DEPTHS: [u16; 5] = [1, 8, 16, 32, 64];

/// The sample storages a request may name.
pub const SAMPLE_FORMATS: [&str; 3] = ["unsigned", "signed", "float"];

/// The pixel layouts a request may name.
pub const PIXEL_FORMATS: [&str; 5] = ["auto", "gray", "rgb", "rgba", "cmyk"];

/// The frame index and the file it lands in, paired so a worker can claim work
/// without consulting any shared index.
type WorkItem = (u64, PathBuf);

/// One picture the export wrote and read back.
pub struct FrameRecord {
    /// The source frame index the picture holds.
    pub index: u64,
    /// The file the picture was written to.
    pub path: String,
    /// The file length in bytes.
    pub bytes: u64,
    /// The SHA-256 digest of the file.
    pub sha256: String,
}

/// What one export run measured.
pub struct ExportReport {
    /// The source the frames came from.
    pub source: PathBuf,
    /// The naming template the request carried.
    pub output: String,
    /// The first picture's path, the sequence's head.
    pub first: String,
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The frames the range selected.
    pub frames: Vec<FrameRecord>,
    /// The number of frames selected before the range ceiling applied.
    pub selected: usize,
    /// The frames the source holds.
    pub source_frames: usize,
    /// The source frame rate.
    pub fps: (u32, u32),
    /// The elapsed wall time of the run in milliseconds.
    pub elapsed_ms: u64,
    /// The sample width every picture was written at.
    pub bits_per_sample: u16,
    /// The sample storage every picture was written with.
    pub sample_format: SampleFormat,
    /// The strip compression every picture was written with.
    pub compression: Compression,
    /// The Deflate search effort.
    pub compression_level: u32,
    /// Whether the pictures carry the horizontal differencing predictor.
    pub predictor: bool,
    /// Whether the pictures store separate planes.
    pub planar: bool,
    /// Whether the pictures are BigTIFF.
    pub big_tiff: bool,
    /// Whether the pictures are most-significant-byte-first.
    pub big_endian: bool,
    /// The rows one strip holds, zero for a whole picture.
    pub rows_per_strip: u32,
    /// The colour layout every picture was written with.
    pub pixel_format: PixelFormat,
    /// Whether the pictures carry an alpha sample.
    pub alpha_written: bool,
    /// The workers the measured CPU topology supported.
    pub workers: usize,
    /// Every picture read back and matched the encoder's raster.
    pub verified: bool,
    /// The total bytes written.
    pub total_bytes: u64,
}

/// The options one export run carries.
#[derive(Clone, Debug)]
pub struct ExportOptions {
    /// The source to read frames from.
    pub source: PathBuf,
    /// The naming template, or the directory the sequence is written into.
    pub output: String,
    /// The first frame index; a negative value counts from the last frame.
    pub start: i64,
    /// The frame index the range stops before, exclusive.
    pub end: Option<i64>,
    /// The ceiling on how many frames the range yields.
    pub count: Option<u64>,
    /// The stride between two consecutive frames of the range.
    pub step: u64,
    /// The presentation time the range starts at, in milliseconds.
    pub start_time_ms: Option<u64>,
    /// The presentation time the range stops at, in milliseconds.
    pub end_time_ms: Option<u64>,
    /// The sample width to store.
    pub bits_per_sample: u16,
    /// The sample storage to use.
    pub sample_format: SampleFormat,
    /// The strip compression to apply.
    pub compression: Compression,
    /// The Deflate search effort.
    pub compression_level: u32,
    /// Store each sample as the difference from an earlier one.
    pub predictor: bool,
    /// Store each plane in its own strip section.
    pub planar: bool,
    /// Write BigTIFF instead of classic TIFF.
    pub big_tiff: bool,
    /// Write most-significant-byte-first samples and offsets.
    pub big_endian: bool,
    /// The rows one strip holds; zero holds the whole picture.
    pub rows_per_strip: u32,
    /// The colour layout, or `None` to follow the source's alpha channel.
    pub pixel_format: Option<PixelFormat>,
    /// The horizontal resolution in the chosen unit.
    pub resolution_x: f64,
    /// The vertical resolution in the chosen unit.
    pub resolution_y: f64,
    /// The unit the resolutions are expressed in, 1 inches, 2 centimetres.
    pub resolution_unit: u16,
    /// The workers to ask for; zero takes the measured CPU topology.
    pub workers: u64,
    /// Replace a destination that already exists.
    pub overwrite: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            source: PathBuf::new(),
            output: String::new(),
            start: 0,
            end: None,
            count: None,
            step: 1,
            start_time_ms: None,
            end_time_ms: None,
            bits_per_sample: 8,
            sample_format: SampleFormat::Unsigned,
            compression: Compression::None,
            compression_level: 6,
            predictor: false,
            planar: false,
            big_tiff: false,
            big_endian: false,
            rows_per_strip: 0,
            pixel_format: None,
            resolution_x: 0.0,
            resolution_y: 0.0,
            resolution_unit: 1,
            workers: 0,
            overwrite: false,
        }
    }
}

impl ExportReport {
    /// The receipt the operation returns.
    pub fn to_json(&self) -> Value {
        let files: Vec<Value> = self
            .frames
            .iter()
            .map(|frame| {
                json!({
                    "index": frame.index,
                    "path": frame.path,
                    "bytes": frame.bytes,
                    "sha256": frame.sha256,
                })
            })
            .collect();
        json!({
            "operation": OPERATION_NAME,
            "source": self.source.display().to_string(),
            "output": self.output,
            "first": self.first,
            "width": self.width,
            "height": self.height,
            "frames": self.frames.len(),
            "selected": self.selected,
            "source_frames": self.source_frames,
            "fps": [self.fps.0, self.fps.1],
            "elapsed_ms": self.elapsed_ms,
            "bit_depth": self.bits_per_sample,
            "sample_format": sample_format_label(self.sample_format),
            "compression": self.compression.label(),
            "compression_level": self.compression_level,
            "predictor": self.predictor,
            "planar": self.planar,
            "big_tiff": self.big_tiff,
            "big_endian": self.big_endian,
            "rows_per_strip": self.rows_per_strip,
            "pixel_format": self.pixel_format.label(),
            "alpha_written": self.alpha_written,
            "workers": self.workers,
            "verified": self.verified,
            "total_bytes": self.total_bytes,
            "files": files,
        })
    }
}

/// The name a sample storage is called in a request or a setting.
fn sample_format_label(format: SampleFormat) -> &'static str {
    match format {
        SampleFormat::Unsigned => "unsigned",
        SampleFormat::Signed => "signed",
        SampleFormat::Float => "float",
    }
}

/// Parse a sample storage name.
fn parse_sample_format(text: &str) -> Result<SampleFormat, String> {
    match text.trim().to_ascii_lowercase().as_str() {
        "" | "unsigned" | "uint" => Ok(SampleFormat::Unsigned),
        "signed" | "int" => Ok(SampleFormat::Signed),
        "float" | "ieee" | "fp" => Ok(SampleFormat::Float),
        other => Err(format!(
            "{OPERATION_NAME}: unknown sample format {other:?}; expected one of {}",
            SAMPLE_FORMATS.join(", ")
        )),
    }
}

/// The frame indices the request's range selects, in order.
///
/// A negative start or end counts back from the last frame, the step skips
/// frames, the count ceiling stops the run early, and a time range keeps only
/// the frames whose presentation time falls inside it.
fn selected_frames(total: usize, fps: (u32, u32), options: &ExportOptions) -> Result<Vec<u64>, String> {
    let span = total as i64;
    let from = if options.start < 0 {
        (span + options.start).max(0)
    } else {
        options.start.min(span)
    };
    let to = match options.end {
        Some(end) if end < 0 => (span + end).max(0),
        Some(end) => end.min(span),
        None => span,
    };
    if from >= to {
        return Ok(Vec::new());
    }
    let step = options.step.max(1) as i64;
    let mut frames: Vec<u64> = Vec::new();
    let mut index = from;
    while index < to {
        frames.push(index as u64);
        index += step;
        if let Some(count) = options.count {
            if frames.len() as u64 >= count {
                break;
            }
        }
    }
    if options.start_time_ms.is_none() && options.end_time_ms.is_none() {
        return Ok(frames);
    }
    if fps.0 == 0 || fps.1 == 0 {
        return Err(format!(
            "{OPERATION_NAME}: the source declares no frame rate, so a time range \
cannot be resolved to frames"
        ));
    }
    let first = options.start_time_ms.unwrap_or(0);
    let last = options.end_time_ms.unwrap_or(u64::MAX);
    if first > last {
        return Err(format!(
            "{OPERATION_NAME}: the time range starts at {first} ms and stops at {last} ms"
        ));
    }
    Ok(frames
        .into_iter()
        .filter(|&index| {
            let at = frame_milliseconds(index, fps);
            at >= first && at <= last
        })
        .collect())
}

/// The presentation time of one frame in milliseconds, from the declared rate.
fn frame_milliseconds(index: u64, fps: (u32, u32)) -> u64 {
    let (numerator, denominator) = (u128::from(fps.0), u128::from(fps.1));
    (u128::from(index) * 1000 * denominator / numerator) as u64
}

/// The file one frame of the sequence lands in.
///
/// A template carrying a frame placeholder names the file itself, so
/// `frames/pic_%04d.tif` and `frames/{index}.tif` both work. Any other value
/// names the directory the sequence is written into and the file is named from
/// the source stem and a five-digit frame number.
fn frame_destination(template: &str, stem: &str, index: u64) -> PathBuf {
    let (rendered, named) = render_naming(template, stem, index);
    if named {
        PathBuf::from(rendered)
    } else {
        Path::new(template).join(format!("{stem}_{index:05}.tif"))
    }
}

/// Substitute every placeholder a naming template carries.
///
/// The second element of the result says whether the template named a frame at
/// all, which is what tells a file template apart from a directory.
fn render_naming(template: &str, stem: &str, index: u64) -> (String, bool) {
    let mut out = String::with_capacity(template.len() + 16);
    let mut named = false;
    let mut rest = template;
    while !rest.is_empty() {
        let Some(percent) = rest.find('%') else {
            out.push_str(rest);
            break;
        };
        let tail = &rest[percent + 1..];
        // `%0Nd` and `%Nd` both name a frame; the width is the digits that
        // follow the padding flag, and no digits means no padding.
        let body = tail.strip_prefix('0').unwrap_or(tail);
        let digits = body.len()
            - body
                .trim_start_matches(|c: char| c.is_ascii_digit())
                .len();
        if let Some(after_d) = body[digits..].strip_prefix('d') {
            let width = body[..digits].parse::<usize>().unwrap_or(0);
            out.push_str(&rest[..percent]);
            out.push_str(&format!("{index:0width$}", width = width));
            named = true;
            rest = after_d;
            continue;
        }
        out.push_str(&rest[..=percent]);
        rest = &rest[percent + 1..];
    }
    for (placeholder, value, counts) in [
        ("{index}", index.to_string(), true),
        ("{frame}", index.to_string(), true),
        ("{sequence}", index.to_string(), true),
        ("{stem}", stem.to_owned(), false),
    ] {
        if out.contains(placeholder) {
            named |= counts;
            out = out.replace(placeholder, &value);
        }
    }
    (out, named)
}

/// The number of workers the measured CPU topology supports.
///
/// A request names a wish; the host answers with the real count, and a wish
/// above it is oversubscription rather than speed.
fn worker_count(asked: u64) -> usize {
    let measured = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1);
    if asked == 0 {
        return measured;
    }
    usize::try_from(asked).unwrap_or(usize::MAX).clamp(1, measured)
}

/// Write one picture and prove it reads back.
fn write_frame(
    source: &Path,
    index: u64,
    destination: &Path,
    format: PixelFormat,
    alpha: bool,
    options: &ExportOptions,
) -> Result<FrameRecord, String> {
    if let Some(parent) = destination.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("{}: {error}", parent.display()))?;
        }
    }
    let frame = read_source_frame(
        source,
        &FrameSelector {
            frame: Some(index),
            ..Default::default()
        },
        0,
    )
    .map_err(|error| format!("frame {index}: {error}"))?;
    let bytes = encode(
        frame.width,
        frame.height,
        &frame.rgba16,
        alpha,
        format,
        options.bits_per_sample,
        options.sample_format,
        &encode_options(options),
    )
    .map_err(|error| format!("frame {index}: {error}"))?;
    std::fs::write(destination, &bytes)
        .map_err(|error| format!("{}: {error}", destination.display()))?;
    verify_written(destination, &frame, format, alpha, options)
        .map_err(|error| format!("frame {index}: {error}"))?;
    Ok(FrameRecord {
        index,
        path: destination.display().to_string(),
        bytes: bytes.len() as u64,
        sha256: crate::hdr_replay_widgets::sha256_hex(&bytes),
    })
}

/// The encoder options one picture is written with.
fn encode_options(options: &ExportOptions) -> EncodeOptions {
    EncodeOptions {
        compression: options.compression,
        compression_level: options.compression_level,
        predictor: options.predictor,
        rows_per_strip: options.rows_per_strip,
        planar: options.planar,
        big_tiff: options.big_tiff,
        big_endian: options.big_endian,
        resolution_x: options.resolution_x,
        resolution_y: options.resolution_y,
        resolution_unit: options.resolution_unit,
    }
}

/// Read one written picture back and compare it against the raster the encoder
/// started from.
///
/// The comparison runs against [`raster`], the same conversion the encoder
/// itself performs, so a predictor, plane layout, strip split or byte order the
/// file cannot survive shows up here rather than in a reader somewhere else.
fn verify_written(
    path: &Path,
    frame: &disc_library::preview_media_io::FrameData,
    format: PixelFormat,
    alpha: bool,
    options: &ExportOptions,
) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let picture = decode(&bytes)?;
    if picture.width != frame.width || picture.height != frame.height {
        return Err(format!(
            "{}: read back {}x{} against {}x{}",
            path.display(),
            picture.width,
            picture.height,
            frame.width,
            frame.height
        ));
    }
    let expected = raster(
        frame.width,
        frame.height,
        &frame.rgba16,
        alpha,
        format,
        options.bits_per_sample,
        options.sample_format,
    )?;
    let byte_width = (options.bits_per_sample / 8).max(1) as usize;
    let expected: Vec<u8> = expected
        .iter()
        .flat_map(|sample| sample.to_le_bytes().into_iter().take(byte_width))
        .collect();
    if picture.samples == expected {
        return Ok(());
    }
    if picture.samples.len() != expected.len() {
        return Err(format!(
            "{}: read back {} samples against {} expected",
            path.display(),
            picture.samples.len(),
            expected.len()
        ));
    }
    let drifted = picture
        .samples
        .iter()
        .zip(expected.iter())
        .position(|(found, want)| found != want)
        .unwrap_or(0);
    Err(format!(
        "{}: sample {drifted} read back as {} against {}",
        path.display(),
        picture.samples[drifted],
        expected[drifted]
    ))
}

/// Run the export.
pub fn export(options: &ExportOptions) -> Result<ExportReport, String> {
    let source = options.source.clone();
    // The same reader the workers use answers the probe, so the geometry, the
    // frame count and the alpha channel come from the path that writes them.
    let first_frame = read_source_frame(
        &source,
        &FrameSelector {
            frame: Some(0),
            ..Default::default()
        },
        0,
    )
    .map_err(|error| format!("{OPERATION_NAME}: {}: {error}", source.display()))?;
    let total = first_frame.media.frame_count as usize;
    let fps = first_frame.media.fps;
    if total == 0 {
        return Err(format!(
            "{OPERATION_NAME}: {} holds no frames",
            source.display()
        ));
    }
    let frames = selected_frames(total, fps, options)?;
    if frames.is_empty() {
        return Err(format!(
            "{OPERATION_NAME}: the frame range holds no frames of {} \
({total} available)",
            source.display()
        ));
    }
    let stem = source
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .unwrap_or("sequence")
        .to_owned();
    let destinations: Vec<WorkItem> = frames
        .iter()
        .map(|&index| (index, frame_destination(&options.output, &stem, index)))
        .collect();
    // A collision inside the run and a file already on disk are both refused
    // before the first picture is written, so a refused run leaves no partial
    // sequence behind for the next one to trip over.
    let mut seen = HashSet::new();
    for (_, destination) in &destinations {
        if !seen.insert(destination.clone()) {
            return Err(format!(
                "{OPERATION_NAME}: the naming template sends two frames to {}",
                destination.display()
            ));
        }
        if destination.exists() && !options.overwrite {
            return Err(format!(
                "{OPERATION_NAME}: {} already exists; pass overwrite to replace it",
                destination.display()
            ));
        }
    }
    let alpha = match options.pixel_format {
        Some(format) => format.samples() == 4,
        None => first_frame.media.has_alpha || first_frame.has_alpha,
    };
    let format = options
        .pixel_format
        .unwrap_or(if alpha {
            PixelFormat::Rgba
        } else {
            PixelFormat::Rgb
        });
    let workers = worker_count(options.workers);
    let queue = Mutex::new(VecDeque::from(destinations));
    let written: Mutex<Vec<FrameRecord>> = Mutex::new(Vec::new());
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let started = std::time::Instant::now();
    // Claim one frame at a time, never a whole band, so a slow frame does not
    // hold up the workers that could have taken the next one.
    let drain = || loop {
        let next = {
            let mut guard = queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.pop_front()
        };
        let Some((index, destination)) = next else { break };
        match write_frame(&source, index, &destination, format, alpha, options) {
            Ok(record) => written
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(record),
            Err(error) => {
                let mut guard = failure.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                if guard.is_none() {
                    *guard = Some(error);
                }
                break;
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..workers {
            if std::thread::Builder::new()
                .spawn_scoped(scope, &drain)
                .is_err()
            {
                break;
            }
        }
        // The caller drains the queue too, including any work left over when
        // the operating system cannot start another thread.
        drain();
    });
    if let Some(error) = failure
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take()
    {
        return Err(error);
    }
    let mut frames_out = {
        let mut guard = written.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut *guard)
    };
    frames_out.sort_by_key(|record| record.index);
    let first = frames_out
        .first()
        .map(|record| record.path.clone())
        .unwrap_or_default();
    let total_bytes: u64 = frames_out.iter().map(|record| record.bytes).sum();
    Ok(ExportReport {
        source,
        output: options.output.clone(),
        first,
        width: first_frame.width,
        height: first_frame.height,
        frames: frames_out,
        selected: frames.len(),
        source_frames: total,
        fps,
        elapsed_ms: started.elapsed().as_millis() as u64,
        bits_per_sample: options.bits_per_sample,
        sample_format: options.sample_format,
        compression: options.compression,
        compression_level: options.compression_level,
        predictor: options.predictor,
        planar: options.planar,
        big_tiff: options.big_tiff,
        big_endian: options.big_endian,
        rows_per_strip: options.rows_per_strip,
        pixel_format: format,
        alpha_written: alpha,
        workers,
        verified: true,
        total_bytes,
    })
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<ExportOptions, String> {
    const FIELDS: [&str; 23] = [
        "source",
        "output",
        "start",
        "end",
        "count",
        "step",
        "start_time_ms",
        "end_time_ms",
        "bits_per_sample",
        "sample_format",
        "compression",
        "compression_level",
        "predictor",
        "planar",
        "big_tiff",
        "big_endian",
        "rows_per_strip",
        "pixel_format",
        "resolution_x",
        "resolution_y",
        "resolution_unit",
        "workers",
        "overwrite",
    ];
    let map = request
        .as_object()
        .ok_or_else(|| format!("{OPERATION_NAME}: expected a JSON object"))?;
    for key in map.keys() {
        if !FIELDS.contains(&key.as_str()) {
            return Err(format!("{OPERATION_NAME}: unknown field {key:?}"));
        }
    }
    let source = request
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs a source"))?;
    let output = request
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output template or directory"))?;
    let mut options = ExportOptions {
        source: PathBuf::from(source),
        output: output.to_owned(),
        ..Default::default()
    };
    options.start = signed(request, "start")?;
    options.end = match request.get("end") {
        None | Some(Value::Null) => None,
        Some(_) => Some(signed(request, "end")?),
    };
    options.count = whole(request, "count")?;
    options.step = whole(request, "step")?.unwrap_or(1);
    if options.step == 0 {
        return Err(format!("{OPERATION_NAME}: the step must be at least one frame"));
    }
    options.start_time_ms = whole(request, "start_time_ms")?;
    options.end_time_ms = whole(request, "end_time_ms")?;
    options.bits_per_sample = match whole(request, "bits_per_sample")? {
        Some(bits) if BIT_DEPTHS.contains(&(bits as u16)) => bits as u16,
        Some(bits) => {
            return Err(format!(
                "{OPERATION_NAME}: unknown bit depth {bits}; expected one of {}",
                BIT_DEPTHS
                    .iter()
                    .map(u16::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        }
        None => 8,
    };
    if let Some(name) = text(request, "sample_format") {
        options.sample_format = parse_sample_format(&name)?;
    }
    if let Some(name) = text(request, "compression") {
        options.compression = Compression::parse(&name)
            .map_err(|error| format!("{OPERATION_NAME}: {error}"))?;
    }
    options.compression_level = match whole(request, "compression_level")? {
        Some(level) if level <= 12 => level as u32,
        Some(level) => {
            return Err(format!(
                "{OPERATION_NAME}: the compression level {level} must be 0 to 12"
            ))
        }
        None => 6,
    };
    options.predictor = flag(request, "predictor")?;
    options.planar = flag(request, "planar")?;
    options.big_tiff = flag(request, "big_tiff")?;
    options.big_endian = flag(request, "big_endian")?;
    options.rows_per_strip = match whole(request, "rows_per_strip")? {
        Some(rows) => rows as u32,
        None => 0,
    };
    if let Some(name) = text(request, "pixel_format") {
        let lowered = name.trim().to_ascii_lowercase();
        if lowered == "auto" || lowered == "source" {
            options.pixel_format = None;
        } else if !PIXEL_FORMATS.contains(&lowered.as_str()) {
            return Err(format!(
                "{OPERATION_NAME}: unknown pixel format {name:?}; expected one of {}",
                PIXEL_FORMATS.join(", ")
            ));
        } else {
            options.pixel_format = Some(
                PixelFormat::parse(&lowered)
                    .map_err(|error| format!("{OPERATION_NAME}: {error}"))?,
            );
        }
    }
    options.resolution_x = number(request, "resolution_x")?.unwrap_or(0.0);
    options.resolution_y = number(request, "resolution_y")?.unwrap_or(0.0);
    options.resolution_unit = match whole(request, "resolution_unit")? {
        Some(unit) if (1..=2).contains(&unit) => unit as u16,
        Some(unit) => {
            return Err(format!(
                "{OPERATION_NAME}: the resolution unit {unit} must be 1 (inches) or 2 \
(centimetres)"
            ))
        }
        None => 1,
    };
    options.workers = whole(request, "workers")?.unwrap_or(0);
    options.overwrite = flag(request, "overwrite")?;
    Ok(options)
}

/// The signed whole number a request names, when it names one.
///
/// A number arrives as a JSON number from the command line and the RPC, and as
/// text from a form control, so both spellings are read.
fn signed(request: &Value, key: &str) -> Result<i64, String> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(Value::Number(number)) => number
            .as_i64()
            .ok_or_else(|| format!("{OPERATION_NAME}: {key} is not a whole number")),
        Some(Value::String(text)) => text
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("{OPERATION_NAME}: {key} is not a whole number, got {text:?}")),
        Some(other) => Err(format!(
            "{OPERATION_NAME}: {key} is not a whole number, got {other}"
        )),
    }
}

/// The whole number a request names, when it names one.
fn whole(request: &Value, key: &str) -> Result<Option<u64>, String> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{OPERATION_NAME}: {key} is not a whole number")),
        Some(Value::String(text)) => text.trim().parse::<u64>().map(Some).map_err(|_| {
            format!("{OPERATION_NAME}: {key} is not a whole number, got {text:?}")
        }),
        Some(other) => Err(format!(
            "{OPERATION_NAME}: {key} is not a whole number, got {other}"
        )),
    }
}

/// The real number a request names, when it names one.
fn number(request: &Value, key: &str) -> Result<Option<f64>, String> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => Ok(number.as_f64()),
        Some(Value::String(text)) => text
            .trim()
            .parse::<f64>()
            .map(Some)
            .map_err(|_| format!("{OPERATION_NAME}: {key} is not a number, got {text:?}")),
        Some(other) => Err(format!(
            "{OPERATION_NAME}: {key} is not a number, got {other}"
        )),
    }
}

/// The truth value a request names, when it names one.
fn flag(request: &Value, key: &str) -> Result<bool, String> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "on" | "yes" => Ok(true),
            "false" | "off" | "no" | "" => Ok(false),
            other => Err(format!(
                "{OPERATION_NAME}: {key} is not a truth value, got {other:?}"
            )),
        },
        Some(other) => Err(format!(
            "{OPERATION_NAME}: {key} is not a truth value, got {other}"
        )),
    }
}

/// The text a request names, when it names one.
fn text(request: &Value, key: &str) -> Option<String> {
    request
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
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

    #[test]
    fn a_frame_template_names_each_file_and_a_plain_value_names_the_directory() {
        assert_eq!(
            frame_destination("frames/pic_%04d.tif", "clip", 7),
            PathBuf::from("frames/pic_0007.tif")
        );
        assert_eq!(
            frame_destination("frames/pic_%d.tif", "clip", 7),
            PathBuf::from("frames/pic_7.tif")
        );
        assert_eq!(
            frame_destination("frames/{index}.tif", "clip", 12),
            PathBuf::from("frames/12.tif")
        );
        assert_eq!(
            frame_destination("{stem}_%06d.tif", "clip", 3),
            PathBuf::from("clip_000003.tif")
        );
        assert_eq!(
            frame_destination("frames", "clip", 3),
            PathBuf::from("frames/clip_00003.tif")
        );
        assert_eq!(render_naming("no placeholder", "clip", 1).1, false);
    }

    #[test]
    fn the_range_counts_from_the_end_steps_and_stops_at_its_ceiling() {
        let mut options = ExportOptions {
            start: -4,
            ..Default::default()
        };
        assert_eq!(selected_frames(10, (30, 1), &options).unwrap(), vec![6, 7, 8, 9]);
        options.step = 2;
        assert_eq!(selected_frames(10, (30, 1), &options).unwrap(), vec![6, 8]);
        options.count = Some(1);
        assert_eq!(selected_frames(10, (30, 1), &options).unwrap(), vec![6]);
    }

    #[test]
    fn a_time_range_keeps_only_the_frames_inside_it() {
        let options = ExportOptions {
            start: 0,
            start_time_ms: Some(1000),
            end_time_ms: Some(2000),
            ..Default::default()
        };
        // 30 fps: frame 30 starts at 1000 ms and frame 60 at 2000 ms.
        assert_eq!(selected_frames(120, (30, 1), &options).unwrap().len(), 31);
    }

    #[test]
    fn a_request_refuses_a_field_and_a_value_it_does_not_know() {
        let error = options_from_request(&json!({"source": "a.mp4", "colour": "red"}))
            .unwrap_err();
        assert!(error.contains("unknown field"), "{error}");
        let error = options_from_request(&json!({"source": "a.mp4", "output": "d", "bits_per_sample": 10}))
            .unwrap_err();
        assert!(error.contains("bit depth"), "{error}");
        let error = options_from_request(&json!({"source": "a.mp4", "output": "d", "step": 0}))
            .unwrap_err();
        assert!(error.contains("step"), "{error}");
    }

    #[test]
    fn a_request_defaults_everything_it_is_not_told() {
        let options = options_from_request(&json!({"source": "a.mp4", "output": "d"})).unwrap();
        assert_eq!(options.bits_per_sample, 8);
        assert_eq!(options.compression, Compression::None);
        assert_eq!(options.compression_level, 6);
        assert_eq!(options.step, 1);
        assert!(!options.predictor);
        assert!(!options.overwrite);
        assert_eq!(options.workers, 0);
    }

    #[test]
    fn a_request_takes_every_spelling_of_the_container_controls() {
        let options = options_from_request(&json!({
            "source": "a.mp4",
            "output": "d/%03d.tif",
            "start": 1,
            "end": 9,
            "count": 4,
            "step": 2,
            "start_time_ms": 0,
            "end_time_ms": 5000,
            "bits_per_sample": 16,
            "sample_format": "signed",
            "compression": "deflate",
            "compression_level": 9,
            "predictor": true,
            "planar": true,
            "big_tiff": true,
            "big_endian": true,
            "rows_per_strip": 16,
            "pixel_format": "rgba",
            "resolution_x": 300,
            "resolution_y": 300,
            "resolution_unit": 2,
            "workers": 3,
            "overwrite": true
        }))
        .unwrap();
        assert_eq!(options.bits_per_sample, 16);
        assert_eq!(options.sample_format, SampleFormat::Signed);
        assert_eq!(options.compression, Compression::Deflate);
        assert_eq!(options.compression_level, 9);
        assert!(options.predictor && options.planar && options.big_tiff && options.big_endian);
        assert_eq!(options.rows_per_strip, 16);
        assert_eq!(options.pixel_format, Some(PixelFormat::Rgba));
        assert_eq!(options.resolution_x, 300.0);
        assert_eq!(options.resolution_unit, 2);
        assert_eq!(options.workers, 3);
        assert!(options.overwrite);
    }

    #[test]
    fn a_form_control_that_sends_its_values_as_text_is_still_read() {
        let options = options_from_request(&json!({
            "source": "a.mp4",
            "output": "d",
            "start": "-2",
            "bits_per_sample": "16",
            "compression_level": "9",
            "predictor": "true",
            "resolution_unit": "2",
            "workers": "4"
        }))
        .unwrap();
        assert_eq!(options.start, -2);
        assert_eq!(options.bits_per_sample, 16);
        assert_eq!(options.compression_level, 9);
        assert!(options.predictor);
        assert_eq!(options.resolution_unit, 2);
        assert_eq!(options.workers, 4);
    }
}