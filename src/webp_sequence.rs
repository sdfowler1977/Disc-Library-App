//! WebP image-sequence export.
//!
//! The exporter reads the pictures of a source movie and writes one WebP
//! picture per frame: lossless (`VP8L`) or lossy (`VP8`), with or without an
//! alpha plane. The frame range, the rate the sequence runs at, the way the
//! written files are named and numbered, the encoding and the quality are
//! the caller's to choose, and every one of them is set at run time.
//!
//! The WebP files are written by the product's own encoders in
//! [`crate::webp`]; no third-party encoder takes part in it.

use crate::footage::{
    probe_precision_header, PrecisionFrame, PrecisionHeader, PrecisionVideoReader,
};
use crate::media_pipeline::color::rgb24_to_yuv420p;
use crate::media_pipeline::compute;
use crate::media_pipeline::vp8::Vp8Encoder;
use crate::memory_budget::{reserve_host_chunk, reserve_host_memory, HostMemoryLease};
use crate::time_remap::Picture;
use crate::webp;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The name of the operation.
pub const OPERATION_NAME: &str = "webp_sequence";

/// The encodings the operation accepts.
pub const MODES: &[&str] = &["lossless", "lossy"];

/// The alpha choices the operation accepts.
pub const ALPHA_MODES: &[&str] = &["keep", "discard"];

/// The quality a lossy export starts from.
const DEFAULT_QUALITY: u8 = 80;

/// The number of digits a written file name carries when the caller names
/// none.
const DEFAULT_DIGITS: u32 = 4;

/// The number a written file name starts from when the caller names none.
const DEFAULT_START_NUMBER: u32 = 1;

/// The prefix a written file name carries when the caller names none.
const DEFAULT_PREFIX: &str = "frame";

/// How the pictures are encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeMode {
    /// The lossless encoding: the picture is written exactly as it was read.
    Lossless,
    /// The lossy encoding: the picture is written as a keyframe.
    Lossy,
}

/// What happens to the alpha channel of the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaChoice {
    /// The alpha channel of the source is written with the picture.
    Keep,
    /// The alpha channel of the source is dropped.
    Discard,
}

impl EncodeMode {
    /// The name the operation uses for this encoding.
    pub fn label(self) -> &'static str {
        match self {
            EncodeMode::Lossless => "lossless",
            EncodeMode::Lossy => "lossy",
        }
    }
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

/// The encoding named by `name`.
pub fn parse_mode(name: &str) -> Option<EncodeMode> {
    match name {
        "lossless" => Some(EncodeMode::Lossless),
        "lossy" => Some(EncodeMode::Lossy),
        _ => None,
    }
}

/// The alpha choice named by `name`.
pub fn parse_alpha_choice(name: &str) -> Option<AlphaChoice> {
    match name {
        "keep" => Some(AlphaChoice::Keep),
        "discard" => Some(AlphaChoice::Discard),
        _ => None,
    }
}

/// The frame rate named by `text`.
///
/// A rate is written as a whole number of frames a second, as a fraction
/// such as `30000/1001`, or as a decimal such as `23.976`.
pub fn parse_frame_rate(text: &str) -> Option<(u32, u32)> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    if let Some((numerator, denominator)) = text.split_once('/') {
        let numerator: u32 = numerator.trim().parse().ok()?;
        let denominator: u32 = denominator.trim().parse().ok()?;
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
    /// How the pictures are encoded.
    pub mode: EncodeMode,
    /// The quality of a lossy export, from zero to a hundred.
    pub quality: u8,
    /// What happens to the alpha channel of the source.
    pub alpha: AlphaChoice,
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
            mode: EncodeMode::Lossless,
            quality: DEFAULT_QUALITY,
            alpha: AlphaChoice::Keep,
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
    /// How the pictures were encoded.
    pub mode: EncodeMode,
    /// The quality of a lossy export.
    pub quality: u8,
    /// What happened to the alpha channel of the source.
    pub alpha: AlphaChoice,
    /// Whether the source carried an alpha channel.
    pub source_has_alpha: bool,
    /// Whether the written pictures carry an alpha plane.
    pub alpha_written: bool,
    /// The number of pictures written.
    pub frames: usize,
    /// The width of the source pictures.
    pub width: usize,
    /// The height of the source pictures.
    pub height: usize,
    /// The width of the written pictures.
    pub written_width: usize,
    /// The height of the written pictures.
    pub written_height: usize,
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
            "quality": self.quality,
            "alpha": self.alpha.label(),
            "source_has_alpha": self.source_has_alpha,
            "alpha_written": self.alpha_written,
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "written_width": self.written_width,
            "written_height": self.written_height,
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

/// The lossy 4:2:0 grid repeats the last row/column, including its alpha.
/// Read both channels from the original plane, never from a partially padded row.
fn pad_to_even(picture: &Picture) -> Result<Cow<'_, Picture>, String> {
    let width = picture.width() as usize;
    let height = picture.height() as usize;
    let even_width = width.next_multiple_of(2);
    let even_height = height.next_multiple_of(2);
    if even_width == width && even_height == height {
        return Ok(Cow::Borrowed(picture));
    }
    let mut pixels = Vec::new();
    let mut plane = picture.alpha().map(|_| Vec::new());
    let size = even_width * even_height;
    pixels.try_reserve_exact(size).map_err(|e| e.to_string())?;
    if let Some(alpha) = &mut plane {
        alpha.try_reserve_exact(size).map_err(|e| e.to_string())?;
    }
    for row in 0..even_height {
        let start = row.min(height - 1) * width;
        for column in 0..even_width {
            let index = start + column.min(width - 1);
            pixels.push(picture.pixels()[index]);
            if let (Some(dst), Some(src)) = (&mut plane, picture.alpha()) {
                dst.push(src[index]);
            }
        }
    }
    Picture::with_alpha(even_width as u32, even_height as u32, pixels, plane)
        .map(Cow::Owned)
        .map_err(|e| format!("{OPERATION_NAME}: cannot pad the picture: {e}"))
}

/// The quality of a lossy export as the quantiser the encoder works with.
fn quality_to_qp(quality: u8) -> u8 {
    let quality = quality.min(100);
    (((100 - quality) as u32 * 51 + 50) / 100) as u8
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
    if digits == 0 || units as u64 + u64::from(width) + ".webp".len() as u64 > 255 {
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
        "{}{:0width$}.webp",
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
    let staging = path.with_file_name(format!(".webp-{nonce:016x}.tmp"));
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
    let len = usize::try_from(written).map_err(|_| "WebP sequence length overflow")?;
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

struct Encoded {
    bytes: Vec<u8>,
    alpha_written: bool,
}

fn encode_picture(picture: &Picture, options: &ExportOptions) -> Result<Encoded, String> {
    let picture = match options.mode {
        EncodeMode::Lossless => Cow::Borrowed(picture),
        EncodeMode::Lossy => pad_to_even(picture)?,
    };
    let width = picture.width() as usize;
    let height = picture.height() as usize;
    let rgb = picture.to_rgb24();
    let alpha = match options.alpha {
        AlphaChoice::Discard => None,
        AlphaChoice::Keep => picture.alpha().map(|plane| {
            plane
                .iter()
                .map(|&sample| (sample >> 8) as u8)
                .collect::<Vec<_>>()
        }),
    };
    let bytes = match options.mode {
        EncodeMode::Lossless => {
            let pixels = webp::argb_pixels(&rgb, alpha.as_deref())?;
            webp::encode_lossless(&pixels, width, height, alpha.is_some())
        }
        EncodeMode::Lossy => {
            let (y, u, v) = rgb24_to_yuv420p(&rgb, width, height)?;
            let mut encoder = Vp8Encoder::new(width, height, quality_to_qp(options.quality), 0);
            let frame = encoder.encode_keyframe_checked(&y, &u, &v)?;
            webp::encode_lossy(&frame, alpha.as_deref(), width, height)
        }
    }
    .map_err(|e| format!("{OPERATION_NAME}: cannot encode the picture: {e}"))?;
    Ok(Encoded {
        bytes,
        alpha_written: alpha.is_some(),
    })
}

fn bytes(value: u128) -> Result<u64, String> {
    u64::try_from(value).map_err(|_| format!("{OPERATION_NAME}: working size overflow"))
}

fn dimensions(header: &PrecisionHeader, mode: EncodeMode) -> Result<(usize, usize), String> {
    let (w, h) = (header.width, header.height);
    // VP8 stores the dimensions directly, VP8L stores dimension minus one.
    let limit = match mode {
        EncodeMode::Lossless => 1 << 14,
        EncodeMode::Lossy => (1 << 14) - 2,
    };
    if w == 0 || h == 0 || w > limit || h > limit {
        return Err(format!(
            "{OPERATION_NAME}: {w} x {h} exceeds the WebP picture dimensions"
        ));
    }
    Ok(match mode {
        EncodeMode::Lossless => (w, h),
        EncodeMode::Lossy => (w.next_multiple_of(2), h.next_multiple_of(2)),
    })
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

/// Each slot owns a returned frame, colour conversion, optional padding,
/// RGB/alpha planes and a completed file. The reader may also hold a cache
/// entry and a pending inter-frame decode per slot. Include the lossless
/// match table, chains, tokens, prefix trees and worst-case bit writer,
/// or the macroblock-aligned source/reconstruction and VP8 partitions.
fn slot_bytes(width: usize, height: usize, mode: EncodeMode) -> Result<u64, String> {
    let pixels = width as u128 * height as u128;
    let frames = (8 + 8 + 8 + 8 + 4) * pixels;
    let lossless = webp::lossless::working_bytes(pixels);
    let coding = match mode {
        EncodeMode::Lossless => lossless,
        EncodeMode::Lossy => {
            let coded = width.next_multiple_of(16) as u128 * height.next_multiple_of(16) as u128;
            // VP8 and the lossless ALPH encoder share a slot.
            24 * coded + lossless + 8 * pixels
        }
    };
    bytes(frames + coding)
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
        .ok_or("WebP file number overflow")?;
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
    let (written_width, written_height) = dimensions(&probe, options.mode)?;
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
    let slot = slot_bytes(written_width, written_height, options.mode)?;
    let desired = topology
        .resolve_workers(0, samples.len)
        .min(compute::active_pool_threads(samples.len));
    let preferred = bytes(u128::from(slot) * desired as u128)?;
    let (_batch_lease, granted) = reserve_host_chunk(preferred, slot, slot, 0)
        .map_err(|e| format!("{OPERATION_NAME}: encoding: {e}"))?;
    let workers = (granted / slot) as usize;
    let (width, height, source_has_alpha) = (header.width, header.height, header.has_alpha);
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
    let mut alpha_written = false;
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
            let encoded = result?;
            let number = u64::from(options.start_number) + files.len() as u64;
            let path = options.output.join(file_name(options, number));
            publish(&path, &encoded.bytes)
                .map_err(|e| format!("{OPERATION_NAME}: cannot write {}: {e}", path.display()))?;
            bytes_written = bytes_written
                .checked_add(encoded.bytes.len() as u64)
                .ok_or("WebP byte count overflow")?;
            alpha_written |= encoded.alpha_written;
            files.push(path);
        }
    }
    Ok(ExportReport {
        output: options.output.clone(),
        files,
        mode: options.mode,
        quality: options.quality,
        alpha: options.alpha,
        source_has_alpha,
        alpha_written,
        frames: samples.len,
        width,
        height,
        written_width,
        written_height,
        fps,
        bytes_written,
        encode_threads,
        _files_lease: files_lease,
    })
}

fn validate_options(options: &ExportOptions) -> Result<(), String> {
    if options.start_number == 0 || options.quality > 100 {
        return Err(format!(
            "{OPERATION_NAME}: start_number must be positive and quality must be 0 to 100"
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
    let mode = text("mode")?.unwrap_or("lossless");
    let alpha = text("alpha")?.unwrap_or("keep");
    let options = ExportOptions {
        mode: parse_mode(mode).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} mode {mode}; expected one of {}",
                MODES.join(", ")
            )
        })?,
        alpha: parse_alpha_choice(alpha).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} alpha choice {alpha}; expected one of {}",
                ALPHA_MODES.join(", ")
            )
        })?,
        quality: u8::try_from(number("quality", DEFAULT_QUALITY.into())?)
            .map_err(|_| format!("{OPERATION_NAME}: quality must be 0 to 100"))?,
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
        assert_eq!(samples.offset(samples.len - 1), 2);
        let samples = sampled_frames(8, (max, max - 1), (max - 1, max)).unwrap();
        assert_eq!(samples.offset(7), 7);
        assert!(sampled_frames(2, (1, max), (max, 1)).is_err());
        assert!(sampled_frames(1, (0, 1), (1, 1)).is_err());
    }

    #[test]
    fn unsafe_paths_and_invalid_field_types_are_refused() {
        for prefix in [
            "../",
            "dir/",
            r"..\",
            r"\\host\share",
            "D:",
            "stream:",
            "bad\0",
        ] {
            assert!(validate_name(prefix, 4, 1).is_err(), "{prefix}");
        }
        for invalid in [
            json!({"quality":101}),
            json!({"mode":false}),
            json!({"alpha":null}),
            json!({"frame_start":4294967296u64}),
            json!({"digits":0}),
            json!({"start_number":0}),
            json!({"frame_rate":23.4}),
        ] {
            assert!(validate_defaults(&invalid).is_err(), "{invalid}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn filenames_cannot_address_devices() {
        for prefix in ["CoN.", "nul.test", "LPT².", "com", "Lpt"] {
            assert!(validate_name(prefix, 1, 1).is_err(), "{prefix}");
        }
        assert!(validate_name("COM", 4, 1).is_ok());
        assert!(validate_name("LPT", 1, 10).is_ok());
    }

    #[test]
    fn a_written_file_name_carries_its_number() {
        let options = ExportOptions {
            prefix: "shot".to_string(),
            digits: 3,
            ..ExportOptions::default()
        };
        assert_eq!(file_name(&options, 7), "shot007.webp");
    }

    #[test]
    fn a_quality_becomes_a_quantiser() {
        assert_eq!(quality_to_qp(100), 0);
        assert_eq!(quality_to_qp(0), 51);
        assert_eq!(quality_to_qp(80), 10);
    }

    fn offsets(count: usize, fps: u32) -> Vec<usize> {
        let samples = sampled_frames(count, (24, 1), (fps, 1)).unwrap();
        (0..samples.len).map(|i| samples.offset(i)).collect()
    }

    #[test]
    fn a_sequence_that_runs_at_the_rate_of_its_source_keeps_every_picture() {
        assert_eq!(offsets(5, 24), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_sequence_that_runs_at_another_rate_samples_the_pictures_of_that_moment() {
        assert_eq!(offsets(4, 12), vec![0, 2]);
        assert_eq!(offsets(4, 48), vec![0, 0, 1, 1, 2, 2, 3, 3]);
    }

    #[test]
    fn a_request_without_a_source_is_refused() {
        let request = json!({"output": "/tmp/out"});
        assert!(options_from_request(&request).is_err());
    }

    #[test]
    fn a_request_with_an_unknown_mode_is_refused() {
        let request = json!({"source": "/tmp/in.mov", "output": "/tmp/out", "mode": "jxl"});
        assert!(options_from_request(&request).is_err());
    }

    #[test]
    fn a_request_names_the_frames_it_writes() {
        let request = json!({
            "source": "/tmp/in.mov",
            "output": "/tmp/out",
            "mode": "lossy",
            "quality": 60,
            "alpha": "discard",
            "frame_start": 3,
            "frame_count": 5,
            "frame_rate": "30000/1001",
            "prefix": "plate",
            "start_number": 9,
            "digits": 2,
        });
        let options = options_from_request(&request).unwrap();
        assert_eq!(options.mode, EncodeMode::Lossy);
        assert_eq!(options.quality, 60);
        assert_eq!(options.alpha, AlphaChoice::Discard);
        assert_eq!(options.frame_start, 3);
        assert_eq!(options.frame_count, 5);
        assert_eq!(options.frame_rate, Some((30000, 1001)));
        assert_eq!(options.prefix, "plate");
        assert_eq!(options.start_number, 9);
        assert_eq!(options.digits, 2);
    }
}
