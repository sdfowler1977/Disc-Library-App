//! TIFF image-sequence export.
//!
//! Every frame of a source becomes one TIFF picture, written with the bit
//! depth (uniform or per-channel), sample format (uniform or per-channel),
//! strip compression, predictor, plane layout, byte order, resolution and
//! strip size the caller chooses at run time. Each file is staged to a
//! sibling temporary file, read back and compared against the raster the
//! encoder started from, and committed only after every selected frame
//! succeeds—so a mid-run error or cancellation leaves no partial sequence
//! behind.

use disc_library::memory_budget::{effective_config, shared_mode, shared_status, AccountedVec};
use disc_library::preview_media_io::{
    read_source_frame, read_source_frame_timestamps_ms, FrameSelector,
};
use disc_library::tiff::{
    decode_with_workers, encode_with_cancel, pack_raster_channels, packed_row_bytes_channels,
    raster_channels, validate_channel_layouts, validate_sample_layout, Compression, EncodeOptions,
    PixelFormat, SampleFormat,
};
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

/// The name the registry, the command line, the RPC catalog and the panel use.
pub const OPERATION_NAME: &str = "tiff_sequence_export";

/// The uniform sample widths a request may name via `bits_per_sample`.
pub const BIT_DEPTHS: [u16; 5] = [1, 8, 16, 32, 64];

/// The sample storages a request may name.
pub const SAMPLE_FORMATS: [&str; 3] = ["unsigned", "signed", "float"];

/// The pixel layouts a request may name.
pub const PIXEL_FORMATS: [&str; 5] = ["auto", "gray", "rgb", "rgba", "cmyk"];

static STAGE_NONCE: AtomicU64 = AtomicU64::new(1);

/// The frame index and the destination file it lands in.
type WorkItem = (u64, PathBuf);

/// One staged picture awaiting atomic sequence commit.
struct StagedFrame {
    record: FrameRecord,
    staging: PathBuf,
    destination: PathBuf,
}

/// One picture the export wrote and read back.
pub struct FrameRecord {
    /// The source frame index the picture holds.
    pub index: u64,
    /// The presentation timestamp of the source frame in milliseconds.
    pub time_ms: u64,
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
    /// The primary sample width (channel 0, or uniform width).
    pub bits_per_sample: u16,
    /// The per-channel `BitsPerSample` values actually encoded.
    pub bits_per_sample_per_channel: Vec<u16>,
    /// The primary sample storage (channel 0, or uniform format).
    pub sample_format: SampleFormat,
    /// The per-channel `SampleFormat` values actually encoded.
    pub sample_format_per_channel: Vec<SampleFormat>,
    /// The strip compression every picture was written with.
    pub compression: Compression,
    /// The Deflate search effort.
    pub compression_level: u32,
    /// Whether the pictures carry a predictor tag (317 = 2 or 3).
    pub predictor: bool,
    /// The TIFF Predictor tag actually encoded (1 = none, 2 = horizontal
    /// differencing, 3 = floating-point horizontal differencing).
    pub predictor_tag: u16,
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
    /// The TIFF ResolutionUnit tag (1 = none, 2 = inches, 3 = centimetres).
    pub resolution_unit: u16,
    /// Whether the pictures carry an alpha sample.
    pub alpha_written: bool,
    /// Total CPU worker budget scheduled across frames and intra-frame strips.
    pub workers: usize,
    /// Concurrent frame workers scheduled under the active R16 memory budget.
    pub frame_workers: usize,
    /// Intra-frame multicore workers scheduled per frame (R4).
    pub intra_frame_workers: usize,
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
    /// The uniform sample width to store when `channel_bits` is not set.
    pub bits_per_sample: u16,
    /// The uniform sample storage to use when `channel_sample_formats` is not set.
    pub sample_format: SampleFormat,
    /// Optional per-channel `BitsPerSample` override (each 1..=64).
    pub channel_bits: Option<Vec<u16>>,
    /// Optional per-channel `SampleFormat` override.
    pub channel_sample_formats: Option<Vec<SampleFormat>>,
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
    /// The TIFF ResolutionUnit tag (296): 1 = none, 2 = inches (TIFF default),
    /// 3 = centimetres.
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
            channel_bits: None,
            channel_sample_formats: None,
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
            resolution_unit: 2,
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
                    "time_ms": frame.time_ms,
                    "path": frame.path,
                    "bytes": frame.bytes,
                    "sha256": frame.sha256,
                })
            })
            .collect();
        let format_labels: Vec<&'static str> = self
            .sample_format_per_channel
            .iter()
            .map(|f| sample_format_label(*f))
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
            "bits_per_sample_per_channel": self.bits_per_sample_per_channel,
            "sample_format": sample_format_label(self.sample_format),
            "sample_format_per_channel": format_labels,
            "compression": self.compression.label(),
            "compression_level": self.compression_level,
            "predictor": self.predictor,
            "predictor_tag": self.predictor_tag,
            "planar": self.planar,
            "big_tiff": self.big_tiff,
            "big_endian": self.big_endian,
            "rows_per_strip": self.rows_per_strip,
            "pixel_format": self.pixel_format.label(),
            "resolution_unit": self.resolution_unit,
            "alpha_written": self.alpha_written,
            "workers": self.workers,
            "frame_workers": self.frame_workers,
            "intra_frame_workers": self.intra_frame_workers,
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

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
        || disc_os_ffi::fs::shutdown_requested()
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), String> {
    if is_cancelled(cancel) {
        Err(format!("{OPERATION_NAME}: cancelled"))
    } else {
        Ok(())
    }
}

/// Resolve a signed frame bound (`start` or `end`) against `total` frames
/// without signed wraparound.
fn resolve_frame_bound(bound: i64, total: u64) -> u64 {
    if bound < 0 {
        total.saturating_sub(bound.unsigned_abs())
    } else {
        (bound as u64).min(total)
    }
}

/// The frame indices the request's range selects, in order.
fn selected_frames(
    total: usize,
    fps: (u32, u32),
    timestamps_ms: Option<&[u64]>,
    options: &ExportOptions,
) -> Result<Vec<u64>, String> {
    let span = u64::try_from(total)
        .map_err(|_| format!("{OPERATION_NAME}: source frame count overflows 64-bit range"))?;
    let from = resolve_frame_bound(options.start, span);
    let to = match options.end {
        Some(end) => resolve_frame_bound(end, span),
        None => span,
    };
    if from >= to {
        return Ok(Vec::new());
    }
    if options.step == 0 {
        return Err(format!(
            "{OPERATION_NAME}: the step must be at least one frame"
        ));
    }
    let step = options.step;
    let time_window = if options.start_time_ms.is_some() || options.end_time_ms.is_some() {
        let first = options.start_time_ms.unwrap_or(0);
        let last = options.end_time_ms.unwrap_or(u64::MAX);
        if first > last {
            return Err(format!(
                "{OPERATION_NAME}: the time range starts at {first} ms and stops at {last} ms"
            ));
        }
        if timestamps_ms.is_none() && (fps.0 == 0 || fps.1 == 0) {
            return Err(format!(
                "{OPERATION_NAME}: the source declares no frame rate or presentation timestamps, \
so a time range cannot be resolved to frames"
            ));
        }
        Some((first, last))
    } else {
        None
    };

    let mut frames: Vec<u64> = Vec::new();
    let mut index = from;
    while index < to {
        if let Some(count) = options.count {
            if frames.len() as u64 >= count {
                break;
            }
        }
        let include = match time_window {
            None => true,
            Some((first, last)) => {
                let at = if let Some(times) = timestamps_ms {
                    let idx = usize::try_from(index).map_err(|_| {
                        format!("{OPERATION_NAME}: frame index {index} overflows platform range")
                    })?;
                    match times.get(idx).copied() {
                        Some(ms) => ms,
                        None => frame_milliseconds(index, fps)?,
                    }
                } else {
                    frame_milliseconds(index, fps)?
                };
                at >= first && at <= last
            }
        };
        if include {
            frames.push(index);
            if let Some(count) = options.count {
                if frames.len() as u64 >= count {
                    break;
                }
            }
        }
        index = index.checked_add(step).ok_or_else(|| {
            format!(
                "{OPERATION_NAME}: frame index {index} plus step {step} overflows 64-bit range"
            )
        })?;
    }
    Ok(frames)
}

/// The presentation time of one frame in milliseconds, from the declared rate.
fn frame_milliseconds(index: u64, fps: (u32, u32)) -> Result<u64, String> {
    if fps.0 == 0 || fps.1 == 0 {
        return Err(format!(
            "{OPERATION_NAME}: the source declares no frame rate"
        ));
    }
    let (numerator, denominator) = (u128::from(fps.0), u128::from(fps.1));
    let ticks = u128::from(index)
        .checked_mul(1000)
        .and_then(|v| v.checked_mul(denominator))
        .ok_or_else(|| format!("{OPERATION_NAME}: frame timestamp calculation overflows"))?;
    u64::try_from(ticks / numerator)
        .map_err(|_| format!("{OPERATION_NAME}: frame timestamp overflows 64-bit milliseconds"))
}

/// The file one frame of the sequence lands in.
fn frame_destination(template: &str, stem: &str, index: u64) -> PathBuf {
    let (rendered, named) = render_naming(template, stem, index);
    if named {
        PathBuf::from(rendered)
    } else {
        Path::new(template).join(format!("{stem}_{index:05}.tif"))
    }
}

/// Substitute every placeholder a naming template carries.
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

/// The number of CPU workers supported for this export run (R4 / R16).
///
/// In Standard and Performance modes the worker count is bounded by the
/// measured CPU topology to prevent oversubscription; in YOLO mode an explicit
/// request lifts the software thread cap.
fn worker_count(asked: u64) -> usize {
    let measured = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1);
    if asked == 0 {
        return measured;
    }
    let requested = usize::try_from(asked).unwrap_or(usize::MAX).max(1);
    if shared_mode().is_yolo() {
        requested
    } else {
        requested.clamp(1, measured)
    }
}

/// Estimate the transient working-set memory required by one frame worker
/// (decoded frame + quantized sample raster + strip & serialized output).
fn estimate_per_worker_bytes(
    width: u32,
    height: u32,
    channel_bits: &[u16],
) -> Result<u64, String> {
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| format!("{OPERATION_NAME}: picture geometry overflows"))?;
    let channels = channel_bits.len() as u64;
    let decoded_rgba16_and_rgb = pixels
        .checked_mul(11)
        .ok_or_else(|| format!("{OPERATION_NAME}: frame buffer size overflows"))?;
    let sample_raster = pixels
        .checked_mul(channels)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| format!("{OPERATION_NAME}: sample raster size overflows"))?;
    let row_bytes = packed_row_bytes_channels(width as usize, channel_bits)
        .map_err(|err| format!("{OPERATION_NAME}: {err}"))? as u64;
    let packed_twice = row_bytes
        .checked_mul(u64::from(height))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| format!("{OPERATION_NAME}: packed frame size overflows"))?;
    decoded_rgba16_and_rgb
        .checked_add(sample_raster)
        .and_then(|v| v.checked_add(packed_twice))
        .ok_or_else(|| format!("{OPERATION_NAME}: worker working-set size overflows"))
}

/// Build a unique sibling staging path in the same directory as `destination`
/// so atomic rename never crosses filesystems and failed runs never touch real
/// destinations.
fn staging_path_for(destination: &Path, index: u64) -> PathBuf {
    let nonce = STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = format!(".tiff_seq_stage_{pid}_{nonce}_{index}.tmp");
    match destination.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

fn backup_path_for(destination: &Path, index: u64) -> PathBuf {
    let nonce = STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = format!(".tiff_seq_bak_{pid}_{nonce}_{index}.tmp");
    match destination.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

/// Write one picture into its sibling staging file and prove it reads back.
#[allow(clippy::too_many_arguments)]
fn stage_frame(
    source: &Path,
    index: u64,
    destination: &Path,
    staging: &Path,
    format: PixelFormat,
    alpha: bool,
    options: &ExportOptions,
    intra_workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<StagedFrame, String> {
    check_cancelled(cancel)?;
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
    check_cancelled(cancel)?;
    let enc_opts = encode_options(options, intra_workers);
    let bytes = encode_with_cancel(
        frame.width,
        frame.height,
        &frame.rgba16,
        alpha,
        format,
        options.bits_per_sample,
        options.sample_format,
        &enc_opts,
        cancel,
    )
    .map_err(|error| format!("frame {index}: {error}"))?;
    check_cancelled(cancel)?;
    std::fs::write(staging, &bytes)
        .map_err(|error| format!("{}: {error}", destination.display()))?;
    check_cancelled(cancel)?;
    verify_written(
        staging,
        &frame,
        format,
        alpha,
        options,
        &enc_opts,
        intra_workers,
        cancel,
    )
    .map_err(|error| format!("frame {index}: {error}"))?;
    Ok(StagedFrame {
        record: FrameRecord {
            index,
            time_ms: frame.media.time_ms,
            path: destination.display().to_string(),
            bytes: bytes.len() as u64,
            sha256: crate::hdr_replay_widgets::sha256_hex(&bytes),
        },
        staging: staging.to_path_buf(),
        destination: destination.to_path_buf(),
    })
}

/// The encoder options one picture is written with.
fn encode_options(options: &ExportOptions, intra_workers: usize) -> EncodeOptions {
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
        channel_bits: options.channel_bits.clone(),
        channel_sample_formats: options.channel_sample_formats.clone(),
        workers: intra_workers,
    }
}

/// Read one staged picture back and compare it against the raster the encoder
/// started from.
#[allow(clippy::too_many_arguments)]
fn verify_written(
    path: &Path,
    frame: &disc_library::preview_media_io::FrameData,
    format: PixelFormat,
    alpha: bool,
    options: &ExportOptions,
    enc_opts: &EncodeOptions,
    intra_workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<(), String> {
    check_cancelled(cancel)?;
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let picture = decode_with_workers(&bytes, intra_workers, cancel)?;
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
    let channels = format.samples();
    let expected_bits = enc_opts.resolve_channel_bits(channels, options.bits_per_sample)?;
    let expected_formats = enc_opts.resolve_channel_formats(channels, options.sample_format)?;
    if picture.bits_per_sample_per_channel != expected_bits {
        return Err(format!(
            "{}: read back {:?}-bit samples against {:?}-bit requested",
            path.display(),
            picture.bits_per_sample_per_channel,
            expected_bits
        ));
    }
    if picture.sample_format_per_channel != expected_formats {
        return Err(format!(
            "{}: read back {:?} sample format against {:?} requested",
            path.display(),
            picture.sample_format_per_channel,
            expected_formats
        ));
    }
    let expected_predictor_tag =
        enc_opts.effective_predictor_tag_for_channels(&expected_bits, &expected_formats);
    if picture.predictor_tag != expected_predictor_tag {
        return Err(format!(
            "{}: read back predictor tag {} against {} encoded",
            path.display(),
            picture.predictor_tag,
            expected_predictor_tag
        ));
    }
    if options.resolution_x > 0.0 || options.resolution_y > 0.0 {
        if picture.resolution_unit != Some(options.resolution_unit) {
            return Err(format!(
                "{}: read back resolution unit {:?} against {}",
                path.display(),
                picture.resolution_unit,
                options.resolution_unit
            ));
        }
    }
    let expected = raster_channels(
        frame.width,
        frame.height,
        &frame.rgba16,
        alpha,
        format,
        &expected_bits,
        &expected_formats,
        intra_workers,
        cancel,
    )?;
    let expected = pack_raster_channels(
        &expected,
        frame.width,
        frame.height,
        &expected_bits,
        intra_workers,
        cancel,
    )?;
    if picture.samples == expected {
        return Ok(());
    }
    if picture.samples.len() != expected.len() {
        return Err(format!(
            "{}: read back {} bytes against {} expected",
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
        "{}: byte {drifted} read back as {} against {}",
        path.display(),
        picture.samples[drifted],
        expected[drifted]
    ))
}

/// Collect per-frame presentation timestamps for the source when time-based
/// filtering is requested. The returned [`AccountedVec`] keeps its R16
/// [`disc_library::memory_budget::BudgetLease`] alive until dropped.
fn source_timestamps_for_range(
    source: &Path,
    total: usize,
    options: &ExportOptions,
    cancel: Option<&AtomicBool>,
) -> Result<Option<AccountedVec<u64>>, String> {
    if options.start_time_ms.is_none() && options.end_time_ms.is_none() {
        return Ok(None);
    }
    check_cancelled(cancel)?;
    if let Some(indexed) = read_source_frame_timestamps_ms(source, 0)? {
        if indexed.len() == total {
            return Ok(Some(indexed));
        }
    }
    let yolo = effective_config().mode.is_yolo();
    let mut times = AccountedVec::try_with_exact_capacity(
        total,
        "tiff_sequence:timestamp_index",
        "TIFF sequence frame timestamp index",
        yolo,
    )?;
    for idx in 0..total {
        check_cancelled(cancel)?;
        let frame = read_source_frame(
            source,
            &FrameSelector {
                frame: Some(idx as u64),
                ..Default::default()
            },
            0,
        )
        .map_err(|error| format!("{OPERATION_NAME}: frame {idx}: {error}"))?;
        times.push(frame.media.time_ms)?;
    }
    Ok(Some(times))
}

fn cleanup_staged_files(paths: &[PathBuf]) {
    for path in paths {
        let _ = std::fs::remove_file(path);
    }
}

/// Atomically commit staged files to their final destinations, rolling back
/// cleanly if any rename fails or cancellation arrives mid-commit.
fn commit_staged(
    staged: Vec<StagedFrame>,
    overwrite: bool,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<FrameRecord>, String> {
    let mut committed: Vec<(PathBuf, Option<PathBuf>)> = Vec::with_capacity(staged.len());
    let mut records: Vec<FrameRecord> = Vec::with_capacity(staged.len());
    let mut remaining_staging: Vec<PathBuf> = staged.iter().map(|s| s.staging.clone()).collect();

    let rollback = |committed: &[(PathBuf, Option<PathBuf>)], remaining: &[PathBuf]| {
        for (dest, backup) in committed.iter().rev() {
            let _ = std::fs::remove_file(dest);
            if let Some(bak) = backup {
                let _ = std::fs::rename(bak, dest);
            }
        }
        cleanup_staged_files(remaining);
    };

    for (pos, item) in staged.into_iter().enumerate() {
        if let Err(err) = check_cancelled(cancel) {
            rollback(&committed, &remaining_staging[pos..]);
            return Err(err);
        }
        let mut backup: Option<PathBuf> = None;
        if item.destination.exists() {
            if !overwrite {
                rollback(&committed, &remaining_staging[pos..]);
                return Err(format!(
                    "{OPERATION_NAME}: {} already exists; pass overwrite to replace it",
                    item.destination.display()
                ));
            }
            let bak = backup_path_for(&item.destination, item.record.index);
            if let Err(err) = std::fs::rename(&item.destination, &bak) {
                rollback(&committed, &remaining_staging[pos..]);
                return Err(format!("{}: {err}", item.destination.display()));
            }
            backup = Some(bak);
        }
        if let Err(err) = std::fs::rename(&item.staging, &item.destination) {
            if let Some(bak) = &backup {
                let _ = std::fs::rename(bak, &item.destination);
            }
            rollback(&committed, &remaining_staging[pos..]);
            return Err(format!("{}: {err}", item.destination.display()));
        }
        remaining_staging[pos] = PathBuf::new();
        committed.push((item.destination, backup));
        records.push(item.record);
    }

    for (_, backup) in committed {
        if let Some(bak) = backup {
            let _ = std::fs::remove_file(bak);
        }
    }
    Ok(records)
}

/// Run the export.
pub fn export(options: &ExportOptions) -> Result<ExportReport, String> {
    export_with_cancel(options, None)
}

/// Run the export with clean cancellation (R16), mode-aware memory budgeting,
/// intra-frame and inter-frame multicore CPU execution (R4), and atomic
/// staging so failed or cancelled runs leave zero partial output files.
pub fn export_with_cancel(
    options: &ExportOptions,
    cancel: Option<&AtomicBool>,
) -> Result<ExportReport, String> {
    check_cancelled(cancel)?;
    if options.channel_bits.is_none() && options.channel_sample_formats.is_none() {
        validate_sample_layout(options.bits_per_sample, options.sample_format)
            .map_err(|error| format!("{OPERATION_NAME}: {error}"))?;
    }
    let source = options.source.clone();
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
    let width = first_frame.width;
    let height = first_frame.height;
    let source_has_alpha = first_frame.media.has_alpha || first_frame.has_alpha;
    // Release the probe frame and its R16 memory lease before budgeting the
    // export workers so probe memory is never double-counted.
    drop(first_frame);

    if total == 0 {
        return Err(format!(
            "{OPERATION_NAME}: {} holds no frames",
            source.display()
        ));
    }
    check_cancelled(cancel)?;
    let timestamps_ms = source_timestamps_for_range(&source, total, options, cancel)?;
    let frames = selected_frames(total, fps, timestamps_ms.as_deref(), options)?;
    // Release the timestamp index and its R16 memory lease once frame
    // selection finishes so export workers can use the freed headroom.
    drop(timestamps_ms);
    if frames.is_empty() {
        return Err(format!(
            "{OPERATION_NAME}: the frame range holds no frames of {} \
({total} available)",
            source.display()
        ));
    }
    let alpha = match options.pixel_format {
        Some(format) => format.samples() == 4,
        None => source_has_alpha,
    };
    let format = options
        .pixel_format
        .unwrap_or(if alpha {
            PixelFormat::Rgba
        } else {
            PixelFormat::Rgb
        });
    let base_enc_opts = encode_options(options, 1);
    let resolved_bits = base_enc_opts
        .resolve_channel_bits(format.samples(), options.bits_per_sample)
        .map_err(|err| format!("{OPERATION_NAME}: {err}"))?;
    let resolved_formats = base_enc_opts
        .resolve_channel_formats(format.samples(), options.sample_format)
        .map_err(|err| format!("{OPERATION_NAME}: {err}"))?;
    validate_channel_layouts(&resolved_bits, &resolved_formats)
        .map_err(|err| format!("{OPERATION_NAME}: {err}"))?;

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

    let total_workers = worker_count(options.workers);
    let per_worker_bytes = estimate_per_worker_bytes(width, height, &resolved_bits)?;
    let budget_status = shared_status();
    let max_frame_workers = if budget_status.mode.is_yolo() {
        total_workers
    } else {
        let headroom = budget_status.headroom_system;
        if per_worker_bytes > headroom {
            return Err(format!(
                "{OPERATION_NAME}: frame export needs {per_worker_bytes} bytes, exceeding the \
available memory budget ({headroom} bytes in {} mode)",
                budget_status.mode.label()
            ));
        }
        let fit = (headroom / per_worker_bytes.max(1)).clamp(1, total_workers as u64) as usize;
        fit.min(total_workers)
    };
    let frame_workers = max_frame_workers.min(destinations.len()).max(1);
    let intra_frame_workers = (total_workers / frame_workers).max(1);

    let queue = Mutex::new(VecDeque::from(destinations));
    let staged_frames: Mutex<Vec<StagedFrame>> = Mutex::new(Vec::new());
    let staged_paths: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let abort = AtomicBool::new(false);
    let started = std::time::Instant::now();

    let drain = || loop {
        if abort.load(Ordering::Acquire) || is_cancelled(cancel) {
            abort.store(true, Ordering::Release);
            break;
        }
        let next = {
            let mut guard = queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.pop_front()
        };
        let Some((index, destination)) = next else { break };
        let staging = staging_path_for(&destination, index);
        staged_paths
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(staging.clone());
        let active_cancel = if cancel.is_some() { cancel } else { Some(&abort) };
        match stage_frame(
            &source,
            index,
            &destination,
            &staging,
            format,
            alpha,
            options,
            intra_frame_workers,
            active_cancel,
        ) {
            Ok(staged) => {
                if abort.load(Ordering::Acquire) || is_cancelled(cancel) {
                    abort.store(true, Ordering::Release);
                    break;
                }
                staged_frames
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(staged);
            }
            Err(error) => {
                abort.store(true, Ordering::Release);
                let mut guard = failure.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                if guard.is_none() {
                    *guard = Some(error);
                }
                break;
            }
        }
    };

    std::thread::scope(|scope| {
        for _ in 1..frame_workers {
            if std::thread::Builder::new()
                .spawn_scoped(scope, &drain)
                .is_err()
            {
                break;
            }
        }
        drain();
    });

    let all_staging = staged_paths
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if is_cancelled(cancel) {
        cleanup_staged_files(&all_staging);
        return Err(format!("{OPERATION_NAME}: cancelled"));
    }
    if let Some(error) = failure
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    {
        cleanup_staged_files(&all_staging);
        return Err(error);
    }

    let mut staged = staged_frames
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    staged.sort_by_key(|item| item.record.index);
    if staged.len() != frames.len() {
        cleanup_staged_files(&all_staging);
        return Err(format!(
            "{OPERATION_NAME}: exported {} of {} selected frames; partial output discarded",
            staged.len(),
            frames.len()
        ));
    }

    let frames_out = commit_staged(staged, options.overwrite, cancel)?;
    let first = frames_out
        .first()
        .map(|record| record.path.clone())
        .unwrap_or_default();
    let total_bytes: u64 = frames_out.iter().map(|record| record.bytes).sum();
    let predictor_tag =
        base_enc_opts.effective_predictor_tag_for_channels(&resolved_bits, &resolved_formats);
    let applied_predictor = predictor_tag != 1;
    Ok(ExportReport {
        source,
        output: options.output.clone(),
        first,
        width,
        height,
        frames: frames_out,
        selected: frames.len(),
        source_frames: total,
        fps,
        elapsed_ms: started.elapsed().as_millis() as u64,
        bits_per_sample: resolved_bits[0],
        bits_per_sample_per_channel: resolved_bits,
        sample_format: resolved_formats[0],
        sample_format_per_channel: resolved_formats,
        compression: options.compression,
        compression_level: options.compression_level,
        predictor: applied_predictor,
        predictor_tag,
        planar: options.planar,
        big_tiff: options.big_tiff,
        big_endian: options.big_endian,
        rows_per_strip: options.rows_per_strip,
        pixel_format: format,
        resolution_unit: options.resolution_unit,
        alpha_written: alpha,
        workers: total_workers,
        frame_workers,
        intra_frame_workers,
        verified: true,
        total_bytes,
    })
}

/// Parse optional per-channel `channel_bits` from either a JSON array of
/// integers or a comma-separated string.
fn parse_channel_bits(request: &Value) -> Result<Option<Vec<u16>>, String> {
    match request.get("channel_bits") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            let mut out = Vec::new();
            for part in trimmed.split(',') {
                let token = part.trim();
                let bits = token.parse::<u16>().map_err(|_| {
                    format!("{OPERATION_NAME}: channel_bits entry {token:?} is not an integer")
                })?;
                if !(1..=64).contains(&bits) {
                    return Err(format!(
                        "{OPERATION_NAME}: channel_bits entry {bits} must be between 1 and 64"
                    ));
                }
                out.push(bits);
            }
            Ok(Some(out))
        }
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let raw = match item {
                    Value::Number(n) => n.as_u64().ok_or_else(|| {
                        format!("{OPERATION_NAME}: channel_bits entry must be an integer")
                    })?,
                    Value::String(s) => s.trim().parse::<u64>().map_err(|_| {
                        format!("{OPERATION_NAME}: channel_bits entry {s:?} is not an integer")
                    })?,
                    other => {
                        return Err(format!(
                            "{OPERATION_NAME}: channel_bits entry is not an integer, got {other}"
                        ))
                    }
                };
                let bits = u16::try_from(raw).ok().filter(|&b| (1..=64).contains(&b)).ok_or_else(
                    || {
                        format!(
                            "{OPERATION_NAME}: channel_bits entry {raw} must be between 1 and 64"
                        )
                    },
                )?;
                out.push(bits);
            }
            Ok(Some(out))
        }
        Some(other) => Err(format!(
            "{OPERATION_NAME}: channel_bits must be a comma-separated string or array, got {other}"
        )),
    }
}

/// Parse optional per-channel `channel_sample_formats` from either a JSON
/// array of strings or a comma-separated string.
fn parse_channel_sample_formats(request: &Value) -> Result<Option<Vec<SampleFormat>>, String> {
    match request.get("channel_sample_formats") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            let mut out = Vec::new();
            for part in trimmed.split(',') {
                let token = part.trim();
                if token.is_empty() {
                    return Err(format!(
                        "{OPERATION_NAME}: channel_sample_formats contains an empty entry"
                    ));
                }
                out.push(parse_sample_format(token)?);
            }
            Ok(Some(out))
        }
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let s = item.as_str().ok_or_else(|| {
                    format!(
                        "{OPERATION_NAME}: channel_sample_formats entry must be text, got {item}"
                    )
                })?;
                if s.trim().is_empty() {
                    return Err(format!(
                        "{OPERATION_NAME}: channel_sample_formats contains an empty entry"
                    ));
                }
                out.push(parse_sample_format(s)?);
            }
            Ok(Some(out))
        }
        Some(other) => Err(format!(
            "{OPERATION_NAME}: channel_sample_formats must be a comma-separated string or array, got {other}"
        )),
    }
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<ExportOptions, String> {
    const FIELDS: [&str; 25] = [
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
        "channel_bits",
        "channel_sample_formats",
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
        return Err(format!(
            "{OPERATION_NAME}: the step must be at least one frame"
        ));
    }
    options.start_time_ms = whole(request, "start_time_ms")?;
    options.end_time_ms = whole(request, "end_time_ms")?;
    options.bits_per_sample = match whole(request, "bits_per_sample")? {
        Some(bits) => match u16::try_from(bits) {
            Ok(narrow) if BIT_DEPTHS.contains(&narrow) => narrow,
            _ => {
                return Err(format!(
                    "{OPERATION_NAME}: unknown bit depth {bits}; expected one of {}",
                    BIT_DEPTHS
                        .iter()
                        .map(u16::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            }
        },
        None => 8,
    };
    if let Some(name) = text(request, "sample_format") {
        options.sample_format = parse_sample_format(&name)?;
    }
    options.channel_bits = parse_channel_bits(request)?;
    options.channel_sample_formats = parse_channel_sample_formats(request)?;
    if options.channel_bits.is_none() && options.channel_sample_formats.is_none() {
        validate_sample_layout(options.bits_per_sample, options.sample_format)
            .map_err(|error| format!("{OPERATION_NAME}: {error}"))?;
    } else if let (Some(bits), Some(fmts)) = (&options.channel_bits, &options.channel_sample_formats)
    {
        if bits.len() == fmts.len() {
            validate_channel_layouts(bits, fmts)
                .map_err(|error| format!("{OPERATION_NAME}: {error}"))?;
        }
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
        Some(rows) => u32::try_from(rows).map_err(|_| {
            format!("{OPERATION_NAME}: rows_per_strip {rows} overflows 32-bit unsigned range")
        })?,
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
    if !options.resolution_x.is_finite()
        || !options.resolution_y.is_finite()
        || options.resolution_x < 0.0
        || options.resolution_y < 0.0
        || options.resolution_x > f64::from(u32::MAX)
        || options.resolution_y > f64::from(u32::MAX)
    {
        return Err(format!(
            "{OPERATION_NAME}: resolution_x and resolution_y must be finite and between 0 and {}",
            u32::MAX
        ));
    }
    options.resolution_unit = match whole(request, "resolution_unit")? {
        Some(unit) if (1..=3).contains(&unit) => unit as u16,
        Some(unit) => {
            return Err(format!(
                "{OPERATION_NAME}: the resolution unit {unit} must be 1 (none), 2 (inches), \
or 3 (centimetres)"
            ))
        }
        None => 2,
    };
    options.workers = whole(request, "workers")?.unwrap_or(0);
    options.overwrite = flag(request, "overwrite")?;
    Ok(options)
}

/// The signed whole number a request names, when it names one.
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
    operation_with_cancel(request, None)
}

/// Run the operation for a request with cancellation support.
pub fn operation_with_cancel(
    request: &Value,
    cancel: Option<&AtomicBool>,
) -> Result<Value, String> {
    let options = options_from_request(request)?;
    let report = export_with_cancel(&options, cancel)?;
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
        assert_eq!(
            selected_frames(10, (30, 1), None, &options).unwrap(),
            vec![6, 7, 8, 9]
        );
        options.step = 2;
        assert_eq!(
            selected_frames(10, (30, 1), None, &options).unwrap(),
            vec![6, 8]
        );
        options.count = Some(1);
        assert_eq!(
            selected_frames(10, (30, 1), None, &options).unwrap(),
            vec![6]
        );
    }

    #[test]
    fn a_time_range_keeps_only_the_frames_inside_it() {
        let options = ExportOptions {
            start: 0,
            start_time_ms: Some(1000),
            end_time_ms: Some(2000),
            ..Default::default()
        };
        assert_eq!(
            selected_frames(120, (30, 1), None, &options).unwrap().len(),
            31
        );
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
        assert!(options.channel_bits.is_none());
        assert!(options.channel_sample_formats.is_none());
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
            "channel_bits": [5, 6, 5],
            "channel_sample_formats": ["unsigned", "unsigned", "unsigned"],
            "compression": "deflate_legacy",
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
        assert_eq!(options.channel_bits, Some(vec![5, 6, 5]));
        assert_eq!(
            options.channel_sample_formats,
            Some(vec![SampleFormat::Unsigned; 3])
        );
        assert_eq!(options.compression, Compression::DeflateLegacy);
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
            "channel_bits": "10,12,10",
            "channel_sample_formats": "unsigned,unsigned,unsigned",
            "compression_level": "9",
            "predictor": "true",
            "resolution_unit": "2",
            "workers": "4"
        }))
        .unwrap();
        assert_eq!(options.start, -2);
        assert_eq!(options.bits_per_sample, 16);
        assert_eq!(options.channel_bits, Some(vec![10, 12, 10]));
        assert_eq!(
            options.channel_sample_formats,
            Some(vec![SampleFormat::Unsigned; 3])
        );
        assert_eq!(options.compression_level, 9);
        assert!(options.predictor);
        assert_eq!(options.resolution_unit, 2);
        assert_eq!(options.workers, 4);
    }

    #[test]
    fn selected_frames_refuses_step_overflow_and_handles_large_step_without_wrapping() {
        let large_step = ExportOptions {
            start: 0,
            step: (i64::MAX as u64) + 1,
            ..Default::default()
        };
        assert_eq!(
            selected_frames(6, (24, 1), None, &large_step).unwrap(),
            vec![0]
        );

        let overflow_step = ExportOptions {
            start: 1,
            step: u64::MAX,
            ..Default::default()
        };
        let err = selected_frames(6, (24, 1), None, &overflow_step).unwrap_err();
        assert!(err.contains("overflow"), "{err}");

        let extreme_start = ExportOptions {
            start: i64::MIN,
            end: Some(2),
            ..Default::default()
        };
        assert_eq!(
            selected_frames(6, (24, 1), None, &extreme_start).unwrap(),
            vec![0, 1]
        );
    }

    #[test]
    fn selected_frames_uses_vfr_presentation_timestamps() {
        let vfr_ms = [0u64, 20, 50, 400, 410, 900];
        let options = ExportOptions {
            start_time_ms: Some(350),
            end_time_ms: Some(500),
            ..Default::default()
        };
        assert_eq!(
            selected_frames(vfr_ms.len(), (24, 1), Some(&vfr_ms), &options).unwrap(),
            vec![3, 4]
        );
    }

    #[test]
    fn options_from_request_validates_resolution_units_bit_depths_and_overflow() {
        let defaults = options_from_request(&json!({"source": "a.mp4", "output": "d"})).unwrap();
        assert_eq!(defaults.resolution_unit, 2);

        for unit in [1u64, 2, 3] {
            let parsed = options_from_request(&json!({
                "source": "a.mp4",
                "output": "d",
                "resolution_unit": unit,
            }))
            .unwrap();
            assert_eq!(parsed.resolution_unit, unit as u16);
        }
        for bad in [0u64, 4] {
            assert!(options_from_request(&json!({
                "source": "a.mp4",
                "output": "d",
                "resolution_unit": bad,
            }))
            .is_err());
        }

        for bad in [
            json!({"source": "a.mp4", "output": "d", "bits_per_sample": 1, "sample_format": "signed"}),
            json!({"source": "a.mp4", "output": "d", "bits_per_sample": 1, "sample_format": "float"}),
            json!({"source": "a.mp4", "output": "d", "bits_per_sample": 8, "sample_format": "float"}),
            json!({"source": "a.mp4", "output": "d", "bits_per_sample": 65544}),
            json!({"source": "a.mp4", "output": "d", "rows_per_strip": 4294967296u64}),
        ] {
            assert!(options_from_request(&bad).is_err(), "must refuse {bad}");
        }
    }

    #[test]
    fn cancelled_export_refuses_immediately() {
        let cancel = AtomicBool::new(true);
        let err = operation_with_cancel(
            &json!({"source": "nonexistent.mp4", "output": "out"}),
            Some(&cancel),
        )
        .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");

        // Verify engine_cli::operation_cancellable routes cancellation to tiff_sequence_export.
        let cli_err = crate::engine_cli::operation_cancellable(
            OPERATION_NAME,
            r#"{"source":"nonexistent.mp4","output":"out"}"#,
            &cancel,
        )
        .unwrap_err();
        assert!(cli_err.contains("cancelled"), "{cli_err}");
    }
}
