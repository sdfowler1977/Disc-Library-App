//! JPEG image-sequence export.
//!
//! The exporter reads the pictures of a source movie and writes one JPEG
//! picture per frame: a baseline stream or a progressive stream, with the
//! chroma sampling, the sample range, the quality and the restart interval
//! the caller's to choose. The frame range, the rate the sequence runs at
//! and the way the written files are named and numbered are set at run time
//! as well.
//!
//! The JPEG files are written by the product's own encoder in
//! [`crate::jpeg`]; no third-party encoder takes part in it. The format
//! carries no alpha plane, so an alpha channel in the source is dropped and
//! the report says that the source held one.

use crate::footage::{
    probe_precision_header, PrecisionFrame, PrecisionHeader, PrecisionVideoReader,
};
use crate::jpeg::encoder::{JpegColorRange, JpegEncoderConfig, JpegMode, JpegSubsampling};
use crate::media_pipeline::compute;
use crate::memory_budget::{reserve_host_chunk, reserve_host_memory, HostMemoryLease};
use crate::time_remap::Picture;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The name of the operation.
pub const OPERATION_NAME: &str = "jpeg_sequence";

/// The stream kinds the operation writes.
pub const MODES: &[&str] = &["baseline", "progressive"];

/// The chroma samplings the operation writes.
pub const SUBSAMPLINGS: &[&str] = &["444", "422", "420"];

/// The sample ranges the operation writes.
pub const COLOR_RANGES: &[&str] = &["full", "limited"];

/// The quality an export starts from.
const DEFAULT_QUALITY: u8 = 85;

/// The number of digits a written file name carries when the caller names none.
const DEFAULT_DIGITS: u32 = 4;

/// The number the first written file name carries when the caller names none.
const DEFAULT_START_NUMBER: u32 = 1;

/// The prefix a written file name carries when the caller names none.
const DEFAULT_PREFIX: &str = "frame";

/// The largest picture the format can carry.
const MAX_DIMENSION: usize = 65535;

/// The stream kind named by `name`.
pub fn parse_mode(name: &str) -> Option<JpegMode> {
    match name {
        "baseline" => Some(JpegMode::Baseline),
        "progressive" => Some(JpegMode::Progressive),
        _ => None,
    }
}

/// The chroma sampling named by `name`.
pub fn parse_subsampling(name: &str) -> Option<JpegSubsampling> {
    match name {
        "444" => Some(JpegSubsampling::FourFourFour),
        "422" => Some(JpegSubsampling::FourTwoTwo),
        "420" => Some(JpegSubsampling::FourTwoZero),
        _ => None,
    }
}

/// The sample range named by `name`.
pub fn parse_color_range(name: &str) -> Option<JpegColorRange> {
    match name {
        "full" => Some(JpegColorRange::Full),
        "limited" => Some(JpegColorRange::Limited),
        _ => None,
    }
}

/// A rate written as whole numbers, as a fraction or as a decimal.
pub fn parse_frame_rate(text: &str) -> Option<(u32, u32)> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    if let Some((numerator, denominator)) = text.split_once('/') {
        let numerator = numerator.trim().parse::<u32>().ok()?;
        let denominator = denominator.trim().parse::<u32>().ok()?;
        if numerator == 0 || denominator == 0 {
            return None;
        }
        return Some((numerator, denominator));
    }
    if let Ok(whole) = text.parse::<u32>() {
        if whole == 0 {
            return None;
        }
        return Some((whole, 1));
    }
    // Keep decimal digits exact. Float-to-integer casts silently saturated
    // large rates and rounded small positive rates to zero.
    let text = text.strip_prefix('+').unwrap_or(text);
    let (mantissa, exponent) = match text.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().ok()?),
        None => (text, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let fraction = fraction.trim_end_matches('0');
    let mut numerator = 0u64;
    for digit in whole.bytes().chain(fraction.bytes()) {
        if !digit.is_ascii_digit() {
            return None;
        }
        numerator = numerator
            .checked_mul(10)?
            .checked_add(u64::from(digit - b'0'))?;
    }
    if numerator == 0 {
        return None;
    }
    let power = i32::try_from(fraction.len()).ok()?.checked_sub(exponent)?;
    let mut denominator = 1u64;
    if power < 0 {
        numerator = numerator.checked_mul(10u64.checked_pow(power.unsigned_abs())?)?;
    } else {
        denominator = 10u64.checked_pow(power as u32)?;
    }
    while numerator > u32::MAX as u64 || denominator > u32::MAX as u64 {
        let factor = [2, 5]
            .into_iter()
            .find(|f| numerator % f == 0 && denominator % f == 0)?;
        numerator /= factor;
        denominator /= factor;
    }
    Some((numerator as u32, denominator as u32))
}

/// Everything the exporter needs to run.
#[derive(Clone, Debug)]
pub struct ExportOptions {
    /// The source movie the pictures are read from.
    pub source: PathBuf,
    /// The folder the sequence is written into.
    pub output: PathBuf,
    /// The prefix the written file names carry.
    pub prefix: String,
    /// The number the first written file name carries.
    pub start_number: u32,
    /// The number of digits the written file names carry.
    pub digits: u32,
    /// Whether the pictures are written as a baseline or a progressive stream.
    pub mode: JpegMode,
    /// The chroma sampling the pictures are written with.
    pub subsampling: JpegSubsampling,
    /// The range the written samples carry.
    pub color_range: JpegColorRange,
    /// The quality of the written pictures, from one to a hundred.
    pub quality: u8,
    /// The number of units between two restart markers, or zero for none.
    pub restart_interval: u16,
    /// The first picture of the source that is written.
    pub frame_start: u32,
    /// The number of pictures of the source that are written, where zero
    /// writes every picture that follows the first.
    pub frame_count: u32,
    /// The rate the written sequence runs at, where the source's own rate is
    /// used when the caller names none.
    pub frame_rate: Option<(u32, u32)>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            source: PathBuf::new(),
            output: PathBuf::new(),
            prefix: DEFAULT_PREFIX.to_string(),
            start_number: DEFAULT_START_NUMBER,
            digits: DEFAULT_DIGITS,
            mode: JpegMode::Baseline,
            subsampling: JpegSubsampling::FourTwoZero,
            color_range: JpegColorRange::Full,
            quality: DEFAULT_QUALITY,
            restart_interval: 0,
            frame_start: 0,
            frame_count: 0,
            frame_rate: None,
        }
    }
}

/// What the exporter did.
#[derive(Debug)]
pub struct ExportReport {
    /// The folder the sequence was written into.
    pub output: PathBuf,
    /// The files that were written.
    pub files: Vec<PathBuf>,
    /// Whether the pictures were written as a baseline or a progressive stream.
    pub mode: JpegMode,
    /// The chroma sampling the pictures were written with.
    pub subsampling: JpegSubsampling,
    /// The range the written samples carry.
    pub color_range: JpegColorRange,
    /// The quality of the written pictures.
    pub quality: u8,
    /// The number of units between two restart markers, or zero for none.
    pub restart_interval: u16,
    /// Whether the source carried an alpha channel.
    pub source_has_alpha: bool,
    /// The number of pictures written.
    pub frames: usize,
    /// The width of the written pictures.
    pub width: usize,
    /// The height of the written pictures.
    pub height: usize,
    /// The rate the written sequence runs at.
    pub fps: (u32, u32),
    /// The number of bytes written.
    pub bytes_written: u64,
    /// Peak number of threads actually observed by the shared pool.
    pub encode_threads: usize,
    // Keep the file list admitted through construction of the JSON response.
    _files_lease: HostMemoryLease,
}

impl ExportReport {
    /// The report as the operation result.
    pub fn to_json(&self) -> Value {
        json!({
            "output": self.output.to_string_lossy(),
            "files": self.files,
            "mode": self.mode.label(),
            "subsampling": self.subsampling.label(),
            "color_range": self.color_range.label(),
            "quality": self.quality,
            "restart_interval": self.restart_interval,
            "source_has_alpha": self.source_has_alpha,
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "fps": self.fps.0,
            "fps_denominator": self.fps.1,
            "bytes_written": self.bytes_written,
            "encode_threads": self.encode_threads,
        })
    }
}

/// Borrow RGB frames directly. Planar input needs one colour conversion.
fn frame_to_picture(frame: &PrecisionFrame) -> Cow<'_, Picture> {
    match frame {
        PrecisionFrame::Rgb16(picture) => Cow::Borrowed(picture),
        PrecisionFrame::Yuv(picture) => Cow::Owned(picture.to_picture16()),
    }
}

/// A prefix is part of a single filename even when the request originated
/// on a different platform. Do not allow drive/stream syntax or separators.
fn validate_name(prefix: &str, digits: u32, last: u64) -> Result<(), String> {
    if prefix
        .chars()
        .any(|c| c.is_control() || r#"\/:*?"<>|"#.contains(c))
    {
        return Err(format!(
            "{OPERATION_NAME}: prefix must be filename text without a path"
        ));
    }
    let width = digits.max(last.ilog10() + 1);
    // Check the component limit before formatting any caller-supplied width.
    #[cfg(windows)]
    let units = prefix.encode_utf16().count();
    #[cfg(not(windows))]
    let units = prefix.len();
    if digits == 0 || units as u64 + u64::from(width) + ".jpg".len() as u64 > 255 {
        return Err(format!(
            "{OPERATION_NAME}: prefix and digits must fit a filename (1 or more digits)"
        ));
    }
    #[cfg(windows)]
    {
        // Device aliases are reserved even with an extension. Check the
        // completed stem: COM0001 is a file, while COM1 addresses a port.
        let stem = match prefix.split_once('.') {
            Some((stem, _)) => stem.trim_end_matches(' ').to_ascii_uppercase(),
            None => format!(
                "{}{:0width$}",
                prefix.to_ascii_uppercase(),
                last,
                width = width as usize
            ),
        };
        let port = stem
            .strip_prefix("COM")
            .or_else(|| stem.strip_prefix("LPT"));
        if matches!(
            stem.as_str(),
            "CON" | "NUL" | "AUX" | "PRN" | "CONIN$" | "CONOUT$"
        ) || port.is_some_and(|n| {
            matches!(
                n,
                "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        }) {
            return Err(format!(
                "{OPERATION_NAME}: prefix produces a reserved device name"
            ));
        }
    }
    Ok(())
}

fn file_name(options: &ExportOptions, number: u64) -> String {
    format!(
        "{}{:0width$}.jpg",
        options.prefix,
        number,
        width = options.digits as usize
    )
}

/// Replace the directory entry only after the complete file has been written.
/// Opening the destination directly could truncate a hard link or follow a
/// pre-existing symlink outside the requested directory.
fn publish(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let nonce = getrandom::u64().map_err(|e| std::io::Error::other(e.to_string()))?;
    let staging = path.with_file_name(format!(".jpg-{nonce:016x}.tmp"));
    let mut file = std::fs::File::create_new(&staging)?;
    let result = file.write_all(bytes);
    drop(file);
    let result = result.and_then(|()| std::fs::rename(&staging, path));
    if result.is_err() {
        let _ = std::fs::remove_file(staging);
    }
    result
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

/// Constant-space sampling. The products of two rational rates and a
/// source index can need all 128 bits even for representable sequences.
#[derive(Debug)]
struct Samples {
    len: usize,
    count: usize,
    source_ticks: u128,
    output_ticks: u128,
}

fn sampled_frames(count: usize, source: (u32, u32), output: (u32, u32)) -> Result<Samples, String> {
    let source_ticks = u128::from(source.0) * u128::from(output.1);
    let output_ticks = u128::from(output.0) * u128::from(source.1);
    if count == 0 || source_ticks == 0 || output_ticks == 0 {
        return Err(format!(
            "{OPERATION_NAME}: needs pictures and positive frame rates"
        ));
    }
    let written = (count as u128 * output_ticks).div_ceil(source_ticks);
    let len = usize::try_from(written).map_err(|_| "JPEG sequence length overflow")?;
    Ok(Samples {
        len,
        count,
        source_ticks,
        output_ticks,
    })
}

impl Samples {
    fn offset(&self, step: usize) -> usize {
        let numerator = step as u128 * self.source_ticks;
        // Nearest picture when downsampling, hold the current picture when upsampling.
        let rounding = if self.output_ticks < self.source_ticks {
            self.output_ticks / 2
        } else {
            0
        };
        (((numerator + rounding) / self.output_ticks) as usize).min(self.count - 1)
    }
}

/// Encode one picture as a JPEG stream.
fn encode_picture(picture: &Picture, options: &ExportOptions) -> Result<Vec<u8>, String> {
    let width = picture.width() as usize;
    let height = picture.height() as usize;
    // The format carries no alpha plane, so the alpha channel of the source
    // is dropped here and the report says that the source held one.
    let rgb = picture.to_rgb24();
    let config = JpegEncoderConfig {
        quality: options.quality,
        subsampling: options.subsampling,
        mode: options.mode,
        restart_interval: options.restart_interval,
        color_range: options.color_range,
    };
    crate::jpeg::encode(&rgb, width, height, &config)
        .map_err(|e| format!("{OPERATION_NAME}: cannot encode the picture: {e}"))
}

fn bytes(value: u128) -> Result<u64, String> {
    u64::try_from(value).map_err(|_| format!("{OPERATION_NAME}: working size overflow"))
}

/// The picture size the format can carry. The block grid is padded by the
/// encoder, so the written picture keeps the size of the source picture.
fn dimensions(width: usize, height: usize) -> Result<(usize, usize), String> {
    let (w, h) = (width, height);
    if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
        return Err(format!(
            "{OPERATION_NAME}: {w} x {h} exceeds the JPEG picture dimensions"
        ));
    }
    Ok((w, h))
}

/// The clip reader retains packet indexes and may decode a whole legacy
/// clip before returning. Its fallback holds packed RGB and precision frames
/// together during conversion, plus the source bytes and decoded audio.
fn reader_peak(header: &PrecisionHeader, source_len: u64) -> Result<u64, String> {
    let pixels = header.width as u128 * header.height as u128;
    let count = header.frame_count as u128;
    let frame = pixels * 8 + std::mem::size_of::<PrecisionFrame>() as u128;
    let decoder = 3 * frame; // reconstruction, reference and return buffers
    if header.supports_streaming {
        // Timing vectors, sample sizes/offsets, display/decode permutations,
        // sort scratch, and the reader's minimum two cached frames.
        bytes(decoder + count * 160 + 2 * frame)
    } else {
        let audio = u128::from(header.estimated_audio_bytes);
        // The demuxed input and the elementary decoder's copy can coexist.
        bytes(
            decoder
                + frame
                + 2 * u128::from(source_len)
                + 2 * audio
                + count * (frame + pixels * 3 + 24),
        )
    }
}

/// Each slot owns a returned frame, the RGB samples and the colour planes
/// the transform reads, the padded component planes, the quantised
/// coefficients of every block, the transform's scratch and the written
/// file. The reader may also hold a cache entry and a pending inter-frame
/// decode per slot.
fn slot_bytes(width: usize, height: usize, subsampling: JpegSubsampling) -> Result<u64, String> {
    let pixels = width as u128 * height as u128;
    let (max_h, max_v) = subsampling.frame_factors();
    // The component planes are cut into blocks on a grid of whole units; a
    // unit is the group of luma samples the frame's factors name.
    let unit_w = max_h as u128 * 8;
    let unit_h = max_v as u128 * 8;
    let grid_w = (width as u128).div_ceil(unit_w) * unit_w;
    let grid_h = (height as u128).div_ceil(unit_h) * unit_h;
    let units_w = grid_w / unit_w;
    let units_h = grid_h / unit_h;
    // The chrominance planes carry one sample against a group of luma
    // samples, so each of them covers its share of the grid.
    let chroma = grid_w * grid_h / max_h as u128 / max_v as u128;
    // The luma plane covers the whole grid, the two chrominance planes their
    // share of it.
    let planes = grid_w * grid_h + 2 * chroma;
    // Every block of every component carries its own coefficients.
    let blocks = units_w * units_h * (max_h as u128 * max_v as u128 + 2);
    let coefficients = blocks * 64 * 2;
    // The RGB samples and the colour planes the transform reads.
    let colour = 6 * pixels;
    // The written file, at the worst case of a picture that does not compress.
    let file = 8 * pixels + 4096;
    // The frame the reader returned, in 16-bit samples with its alpha.
    let frame = 16 * pixels + std::mem::size_of::<PrecisionFrame>() as u128;
    bytes(planes + coefficients + colour + file + frame)
}

fn selection(
    options: &ExportOptions,
    header: &PrecisionHeader,
) -> Result<(Samples, (u32, u32)), String> {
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
    let samples = sampled_frames(count, header.fps, fps)?;
    Ok((samples, fps))
}

fn reserve_files(options: &ExportOptions, len: usize) -> Result<HostMemoryLease, String> {
    let last = u64::from(options.start_number)
        .checked_add(len as u64 - 1)
        .ok_or("JPEG file number overflow")?;
    validate_name(&options.prefix, options.digits, last)?;
    // Path storage and its JSON string can coexist while constructing the report.
    let path = options.output.as_os_str().len() + 1 + file_name(options, last).len();
    let entry = std::mem::size_of::<PathBuf>() + std::mem::size_of::<Value>() + 3 * path;
    let total = bytes(entry as u128 * len as u128)?;
    reserve_host_memory(total, 0).map_err(|e| format!("{OPERATION_NAME}: file list: {e}"))
}

/// Decode in presentation order. Only a budgeted batch of frames and
/// compressed results is live at once. The pool returns results in input
/// order, so failures, publication and numbering are deterministic.
pub fn export(options: &ExportOptions) -> Result<ExportReport, String> {
    validate_options(options)?;
    let probe = probe_precision_header(&options.source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot probe the source: {e}"))?;
    let (width, height) = dimensions(probe.width, probe.height)?;
    let source_len = std::fs::metadata(&options.source)
        .map_err(|e| e.to_string())?
        .len();
    let mut reader_lease = reserve_host_memory(reader_peak(&probe, source_len)?, 0)
        .map_err(|e| format!("{OPERATION_NAME}: source: {e}"))?;

    // A legacy probe estimates duration. Use the admitted reader's actual
    // frame count for that case, including for range and output numbering.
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
        // The packet index is now available. Admit the largest live group
        // before assigning the remaining headroom to encoder workers.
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
    let (samples, fps) = selection(options, header)?;
    let files_lease = reserve_files(options, samples.len)?;
    let slot = slot_bytes(width, height, options.subsampling)?;
    let desired = topology
        .resolve_workers(0, samples.len)
        .min(compute::active_pool_threads(samples.len));
    let preferred = bytes(u128::from(slot) * desired as u128)?;
    let (_batch_lease, granted) = reserve_host_chunk(preferred, slot, slot, 0)
        .map_err(|e| format!("{OPERATION_NAME}: encoding: {e}"))?;
    let workers = (granted / slot) as usize;
    let source_has_alpha = header.has_alpha;
    let mut reader = reader.with_cache_capacity(workers);
    let mut files = Vec::new();
    files
        .try_reserve_exact(samples.len)
        .map_err(|e| format!("{OPERATION_NAME}: file list: {e}"))?;
    let mut batch = Vec::new();
    batch
        .try_reserve_exact(workers)
        .map_err(|e| format!("{OPERATION_NAME}: picture batch: {e}"))?;
    std::fs::create_dir_all(&options.output).map_err(|e| {
        format!(
            "{OPERATION_NAME}: cannot open the output folder {}: {e}",
            options.output.display()
        )
    })?;

    let mut bytes_written = 0u64;
    let mut encode_threads = 0;
    while files.len() < samples.len {
        let start = files.len();
        let batch_len = workers.min(samples.len - start);
        batch.clear();
        for step in start..start + batch_len {
            let index = options.frame_start as usize + samples.offset(step);
            batch.push(
                reader
                    .load_frame(index)
                    .map_err(|e| format!("{OPERATION_NAME}: cannot read picture {index}: {e}"))?,
            );
        }
        let (encoded, receipt) =
            compute::parallel_map(&topology, OPERATION_NAME, &batch, |frame| {
                let picture = frame_to_picture(frame);
                if (picture.width() as usize, picture.height() as usize) != (width, height) {
                    return Err(format!(
                        "{OPERATION_NAME}: picture size changed during export"
                    ));
                }
                encode_picture(&picture, options)
            });
        encode_threads = encode_threads.max(receipt.threads);
        for result in encoded {
            let bytes = result?;
            let number = u64::from(options.start_number) + files.len() as u64;
            let path = options.output.join(file_name(options, number));
            publish(&path, &bytes)
                .map_err(|e| format!("{OPERATION_NAME}: cannot write {}: {e}", path.display()))?;
            bytes_written = bytes_written
                .checked_add(bytes.len() as u64)
                .ok_or("JPEG byte count overflow")?;
            files.push(path);
        }
    }
    Ok(ExportReport {
        output: options.output.clone(),
        files,
        mode: options.mode,
        subsampling: options.subsampling,
        color_range: options.color_range,
        quality: options.quality,
        restart_interval: options.restart_interval,
        source_has_alpha,
        frames: samples.len,
        width,
        height,
        fps,
        bytes_written,
        encode_threads,
        _files_lease: files_lease,
    })
}

fn validate_options(options: &ExportOptions) -> Result<(), String> {
    if options.start_number == 0 || options.quality == 0 || options.quality > 100 {
        return Err(format!(
            "{OPERATION_NAME}: start_number must be positive and quality must be 1 to 100"
        ));
    }
    validate_name(
        &options.prefix,
        options.digits,
        u64::from(options.start_number),
    )
}

fn settings(request: &Value) -> Result<ExportOptions, String> {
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
    let mode = text("mode")?.unwrap_or("baseline");
    let subsampling = text("subsampling")?.unwrap_or("420");
    let color_range = text("color_range")?.unwrap_or("full");
    let options = ExportOptions {
        mode: parse_mode(mode).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} mode {mode}; expected one of {}",
                MODES.join(", ")
            )
        })?,
        subsampling: parse_subsampling(subsampling).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} subsampling {subsampling}; expected one of {}",
                SUBSAMPLINGS.join(", ")
            )
        })?,
        color_range: parse_color_range(color_range).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} colour range {color_range}; expected one of {}",
                COLOR_RANGES.join(", ")
            )
        })?,
        quality: u8::try_from(number("quality", DEFAULT_QUALITY.into())?)
            .map_err(|_| format!("{OPERATION_NAME}: quality must be 1 to 100"))?,
        restart_interval: u16::try_from(number("restart_interval", 0)?)
            .map_err(|_| format!("{OPERATION_NAME}: restart_interval must be 0 to 65535"))?,
        frame_start: number("frame_start", 0)?,
        frame_count: number("frame_count", 0)?,
        frame_rate: text("frame_rate")?
            .filter(|s| !s.is_empty())
            .map(|s| {
                parse_frame_rate(s)
                    .ok_or_else(|| format!("{OPERATION_NAME}: invalid frame rate {s}"))
            })
            .transpose()?,
        prefix: text("prefix")?
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_PREFIX)
            .to_owned(),
        start_number: number("start_number", DEFAULT_START_NUMBER)?,
        digits: number("digits", DEFAULT_DIGITS)?,
        ..ExportOptions::default()
    };
    validate_options(&options)?;
    Ok(options)
}

pub(crate) fn validate_defaults(request: &Value) -> Result<(), String> {
    settings(request).map(|_| ())
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<ExportOptions, String> {
    let path = |key: &str| {
        request
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| format!("{OPERATION_NAME}: needs a {key} path"))
    };
    Ok(ExportOptions {
        source: path("source")?,
        output: path("output")?,
        ..settings(request)?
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

    #[test]
    fn a_frame_rate_is_read_in_every_form() {
        assert_eq!(parse_frame_rate("24"), Some((24, 1)));
        assert_eq!(parse_frame_rate("30000/1001"), Some((30000, 1001)));
        assert_eq!(parse_frame_rate("23.976"), Some((23976, 1000)));
        assert_eq!(parse_frame_rate("0"), None);
        assert_eq!(parse_frame_rate(""), None);
        assert_eq!(parse_frame_rate("0/1"), None);
        assert_eq!(parse_frame_rate("0.00001"), Some((1, 100000)));
        assert_eq!(parse_frame_rate("2.4e1"), Some((24, 1)));
        assert_eq!(parse_frame_rate("4294967296"), None);
        assert_eq!(parse_frame_rate("0.000"), None);
        assert_eq!(parse_frame_rate("1e99"), None);
    }

    #[test]
    fn large_rates_use_exact_lazy_offsets_and_reject_length_overflow() {
        let max = u32::MAX;
        let samples = sampled_frames(3, (1, 1), (max, 1)).unwrap();
        assert_eq!(samples.len, max as usize * 3);
        // The written sequence runs far faster than the source, so its first
        // pictures all come from the first source picture.
        assert_eq!(samples.offset(0), 0);
        assert_eq!(samples.offset(1), 0);
        assert_eq!(samples.offset(2), 0);
        assert_eq!(samples.offset(max as usize), 1);
        assert_eq!(samples.offset(max as usize * 2), 2);
        // A sequence whose length cannot be counted is refused.
        assert!(sampled_frames(usize::MAX, (1, 1), (max, 1)).is_err());
    }

    #[test]
    fn the_sampling_of_a_rate_holds_the_nearest_picture() {
        let samples = sampled_frames(4, (30, 1), (15, 1)).unwrap();
        assert_eq!(samples.len, 2);
        assert_eq!(samples.offset(0), 0);
        assert_eq!(samples.offset(1), 2);
    }

    #[test]
    fn the_stream_kind_and_the_sampling_are_read_by_name() {
        assert_eq!(parse_mode("baseline"), Some(JpegMode::Baseline));
        assert_eq!(parse_mode("progressive"), Some(JpegMode::Progressive));
        assert_eq!(parse_mode("lossy"), None);
        assert_eq!(
            parse_subsampling("444"),
            Some(JpegSubsampling::FourFourFour)
        );
        assert_eq!(parse_subsampling("422"), Some(JpegSubsampling::FourTwoTwo));
        assert_eq!(parse_subsampling("420"), Some(JpegSubsampling::FourTwoZero));
        assert_eq!(parse_subsampling("4:2:0"), None);
        assert_eq!(parse_color_range("full"), Some(JpegColorRange::Full));
        assert_eq!(parse_color_range("limited"), Some(JpegColorRange::Limited));
        assert_eq!(parse_color_range("studio"), None);
    }

    #[test]
    fn a_request_names_the_stream_the_sampling_and_the_range() {
        let request = json!({
            "source": "/tmp/in.mov",
            "output": "/tmp/out",
            "mode": "progressive",
            "subsampling": "444",
            "color_range": "limited",
            "quality": 70,
            "restart_interval": 4,
            "frame_start": 2,
            "frame_count": 3,
            "frame_rate": "30000/1001",
            "prefix": "still",
            "start_number": 7,
            "digits": 3,
        });
        let options = options_from_request(&request).unwrap();
        assert_eq!(options.mode, JpegMode::Progressive);
        assert_eq!(options.subsampling, JpegSubsampling::FourFourFour);
        assert_eq!(options.color_range, JpegColorRange::Limited);
        assert_eq!(options.quality, 70);
        assert_eq!(options.restart_interval, 4);
        assert_eq!(options.frame_start, 2);
        assert_eq!(options.frame_count, 3);
        assert_eq!(options.frame_rate, Some((30000, 1001)));
        assert_eq!(options.prefix, "still");
        assert_eq!(options.start_number, 7);
        assert_eq!(options.digits, 3);
    }

    #[test]
    fn an_unknown_choice_names_the_choices_the_operation_accepts() {
        let request = json!({"source": "/tmp/in.mov", "output": "/tmp/out", "mode": "lossy"});
        let error = options_from_request(&request).unwrap_err();
        assert!(error.contains("baseline, progressive"), "{error}");
        let request = json!({"source": "/tmp/in.mov", "output": "/tmp/out", "subsampling": "411"});
        let error = options_from_request(&request).unwrap_err();
        assert!(error.contains("444, 422, 420"), "{error}");
        let request =
            json!({"source": "/tmp/in.mov", "output": "/tmp/out", "color_range": "studio"});
        let error = options_from_request(&request).unwrap_err();
        assert!(error.contains("full, limited"), "{error}");
    }

    #[test]
    fn a_quality_outside_the_range_is_refused() {
        let request = json!({"source": "/tmp/in.mov", "output": "/tmp/out", "quality": 0});
        assert!(options_from_request(&request).is_err());
        let request = json!({"source": "/tmp/in.mov", "output": "/tmp/out", "quality": 101});
        assert!(options_from_request(&request).is_err());
    }

    #[test]
    fn the_written_names_carry_the_prefix_and_the_number() {
        let options = ExportOptions {
            prefix: "still".into(),
            start_number: 7,
            digits: 3,
            ..ExportOptions::default()
        };
        assert_eq!(file_name(&options, 7), "still007.jpg");
        assert_eq!(file_name(&options, 12), "still012.jpg");
    }

    #[test]
    fn a_prefix_that_is_a_path_is_refused() {
        assert!(validate_name("../escape", 4, 1).is_err());
        assert!(validate_name("a/b", 4, 1).is_err());
        assert!(validate_name("ok", 0, 1).is_err());
        assert!(validate_name("ok", 4, 1).is_ok());
    }

    #[test]
    fn a_picture_beyond_the_format_is_refused() {
        assert!(dimensions(0, 100).is_err());
        assert!(dimensions(100, 0).is_err());
        assert!(dimensions(70000, 100).is_err());
        assert!(dimensions(100, 70000).is_err());
        assert_eq!(dimensions(640, 480).unwrap(), (640, 480));
    }
}
