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

use crate::footage::{PrecisionFrame, PrecisionVideoReader};
use crate::media_pipeline::color::rgb24_to_yuv420p;
use crate::media_pipeline::vp8::Vp8Encoder;
use crate::time_remap::Picture;
use crate::webp;
use serde_json::{json, Value};
use std::path::PathBuf;

/// The name of the operation.
pub const OPERATION_NAME: &str = "webp_sequence";

/// The encodings the operation accepts.
pub const MODES: &[&str] = &["lossless", "lossy"];

/// The alpha choices the operation accepts.
pub const ALPHA_MODES: &[&str] = &["keep", "discard"];

/// The quality a lossy export starts from.
const DEFAULT_QUALITY: u8 = 80;

/// The pictures the exporter reads at a time.
const READ_CACHE_FRAMES: usize = 4;

/// The number of digits a written file name carries when the caller names
/// none.
const DEFAULT_DIGITS: u32 = 4;

/// The number a written file name starts from when the caller names none.
const DEFAULT_START_NUMBER: u32 = 1;

/// The prefix a written file name carries when the caller names none.
const DEFAULT_PREFIX: &str = "frame";

/// The bytes of working memory one picture of the export holds.
const ENCODE_BYTES_PER_PIXEL: u64 = 8;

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
    let decimal: f64 = text.parse().ok()?;
    if !decimal.is_finite() || decimal <= 0.0 {
        return None;
    }
    // A decimal rate is held as a thousandth so that no rate is lost.
    Some((((decimal * 1000.0).round()) as u32, 1000))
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
#[derive(Clone, Debug)]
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
}

impl ExportReport {
    /// The report as the operation result.
    pub fn to_json(&self) -> Value {
        json!({
            "output": self.output.to_string_lossy(),
            "files": self.files.iter().map(|file| file.to_string_lossy()).collect::<Vec<_>>(),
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
        })
    }
}

/// The picture a decoded frame carries, as 16-bit colour with any alpha.
fn frame_to_picture(frame: &PrecisionFrame) -> Picture {
    match frame {
        PrecisionFrame::Rgb16(picture) => picture.clone(),
        PrecisionFrame::Yuv(picture) => picture.to_picture16(),
    }
}

/// The alpha plane of a picture as eight bit samples.
fn alpha_plane(picture: &Picture) -> Option<Vec<u8>> {
    picture
        .alpha()
        .map(|plane| plane.iter().map(|&sample| (sample >> 8) as u8).collect())
}

/// A picture padded to an even width and height.
///
/// The lossy picture is carried on a 4:2:0 grid, which needs a whole number
/// of chroma samples in each direction, so the last column and the last row
/// are repeated when the source carries an odd size.
fn pad_to_even(picture: &Picture) -> Result<(Picture, usize, usize), String> {
    let width = picture.width() as usize;
    let height = picture.height() as usize;
    let even_width = width + width % 2;
    let even_height = height + height % 2;
    if even_width == width && even_height == height {
        return Ok((picture.clone(), width, height));
    }
    let alpha = picture.alpha();
    let mut pixels = Vec::with_capacity(even_width * even_height);
    let mut plane = alpha.map(|plane| plane.to_vec()).unwrap_or_default();
    for row in 0..even_height {
        let source_row = row.min(height - 1);
        for column in 0..even_width {
            let source_column = column.min(width - 1);
            let index = source_row * width + source_column;
            pixels.push(picture.pixels()[index]);
        }
    }
    if alpha.is_some() {
        plane.resize(even_width * even_height, u16::MAX);
        for row in 0..even_height {
            let source_row = row.min(height - 1);
            for column in 0..even_width {
                let source_column = column.min(width - 1);
                let index = source_row * width + source_column;
                let target = row * even_width + column;
                plane[target] = plane[index];
            }
        }
    }
    let padded = Picture::with_alpha(
        even_width as u32,
        even_height as u32,
        pixels,
        if alpha.is_some() { Some(plane) } else { None },
    )
    .map_err(|e| format!("{OPERATION_NAME}: cannot pad the picture: {e}"))?;
    Ok((padded, even_width, even_height))
}

/// The quality of a lossy export as the quantiser the encoder works with.
fn quality_to_qp(quality: u8) -> u8 {
    let quality = quality.min(100);
    (((100 - quality) as u32 * 51 + 50) / 100) as u8
}

/// The name of one written file.
fn file_name(options: &ExportOptions, number: u32) -> String {
    let digits = options.digits.max(1) as usize;
    format!("{}{:0width$}.webp", options.prefix, number, width = digits)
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

/// The pictures of the source that are written, and where each one comes
/// from.
///
/// A sequence that runs at another rate than its source holds fewer or more
/// pictures than the source does, and every picture is taken from the source
/// picture that carries the same moment.
fn sampled_frames(count: usize, source: (u32, u32), output: (u32, u32)) -> Vec<usize> {
    if source == output || source.0 == 0 || source.1 == 0 || output.0 == 0 || output.1 == 0 {
        return (0..count).collect();
    }
    let source_ticks = u64::from(source.0) * u64::from(output.1);
    let output_ticks = u64::from(output.0) * u64::from(source.1);
    let written = (count as u64 * output_ticks).div_ceil(source_ticks);
    let mut frames = Vec::with_capacity(written as usize);
    for step in 0..written {
        let numerator = step * source_ticks;
        // A sequence that runs slower than its source takes the picture that
        // lies nearest the moment it carries; a sequence that runs faster
        // holds each picture of its source until the next one takes its
        // place.
        let moment = if output_ticks >= source_ticks {
            numerator / output_ticks
        } else {
            (numerator + output_ticks / 2) / output_ticks
        };
        frames.push((moment as usize).min(count - 1));
    }
    frames
}

/// The picture written for one frame.
fn encode_picture(picture: &Picture, options: &ExportOptions) -> Result<Vec<u8>, String> {
    match options.mode {
        EncodeMode::Lossless => {
            let rgb = picture.to_rgb24();
            let alpha = alpha_plane(picture);
            let pixels = webp::argb_pixels(&rgb, alpha.as_deref())
                .map_err(|e| format!("{OPERATION_NAME}: cannot lay out the picture: {e}"))?;
            webp::encode_lossless(
                &pixels,
                picture.width() as usize,
                picture.height() as usize,
                picture.has_alpha(),
            )
            .map_err(|e| format!("{OPERATION_NAME}: cannot encode the picture: {e}"))
        }
        EncodeMode::Lossy => {
            let (padded, width, height) = pad_to_even(picture)?;
            let rgb = padded.to_rgb24();
            let (y, u, v) = rgb24_to_yuv420p(&rgb, width, height)
                .map_err(|e| format!("{OPERATION_NAME}: cannot lay out the colour of the picture: {e}"))?;
            let mut encoder = Vp8Encoder::new(width, height, quality_to_qp(options.quality), 0);
            let frame = encoder.encode_keyframe(&y, &u, &v);
            let alpha = match options.alpha {
                AlphaChoice::Keep => alpha_plane(&padded),
                AlphaChoice::Discard => None,
            };
            webp::encode_lossy(&frame, alpha.as_deref(), width, height)
                .map_err(|e| format!("{OPERATION_NAME}: cannot encode the picture: {e}"))
        }
    }
}

/// Read the source, encode the pictures and write the sequence.
pub fn export(options: &ExportOptions) -> Result<ExportReport, String> {
    let mut reader = PrecisionVideoReader::open(&options.source, READ_CACHE_FRAMES)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read the source: {e}"))?;
    let header = reader.header().clone();
    if header.frame_count == 0 {
        return Err(format!("{OPERATION_NAME}: needs at least one picture in the source"));
    }
    if header.width == 0 || header.height == 0 {
        return Err(format!("{OPERATION_NAME}: needs a source with a picture size"));
    }
    let first = options.frame_start as usize;
    if first >= header.frame_count {
        return Err(format!(
            "{OPERATION_NAME}: the first picture {} lies past the end of the source, which holds {} pictures",
            first, header.frame_count
        ));
    }
    let count = if options.frame_count == 0 {
        header.frame_count - first
    } else {
        (options.frame_count as usize).min(header.frame_count - first)
    };
    let fps = reduce_rate(options.frame_rate.unwrap_or(header.fps));
    let frames = sampled_frames(count, header.fps, fps);

    std::fs::create_dir_all(&options.output).map_err(|e| {
        format!(
            "{OPERATION_NAME}: cannot open the output folder {}: {e}",
            options.output.display()
        )
    })?;

    let pixels = header.width as u64 * header.height as u64;
    let _lease = crate::memory_budget::reserve_host_memory(pixels * ENCODE_BYTES_PER_PIXEL, 0)
        .map_err(|e| format!("{OPERATION_NAME}: {e}"))?;

    let mut files = Vec::with_capacity(frames.len());
    let mut bytes_written = 0u64;
    let mut written_width = 0usize;
    let mut written_height = 0usize;
    let mut alpha_written = false;
    let mut number = options.start_number;

    for offset in &frames {
        let frame = reader.load_frame(first + offset)
            .map_err(|e| format!("{OPERATION_NAME}: cannot read the picture: {e}"))?;
        let picture = frame_to_picture(&frame);
        if picture.has_alpha() {
            alpha_written = options.alpha == AlphaChoice::Keep;
        }
        let encoded = encode_picture(&picture, options)?;
        let path = options.output.join(file_name(options, number));
        std::fs::write(&path, &encoded)
            .map_err(|e| format!("{OPERATION_NAME}: cannot write {}: {e}", path.display()))?;
        bytes_written += encoded.len() as u64;
        written_width = match options.mode {
            EncodeMode::Lossless => picture.width() as usize,
            EncodeMode::Lossy => picture.width() as usize + picture.width() as usize % 2,
        };
        written_height = match options.mode {
            EncodeMode::Lossless => picture.height() as usize,
            EncodeMode::Lossy => picture.height() as usize + picture.height() as usize % 2,
        };
        files.push(path);
        number = number.saturating_add(1);
    }

    Ok(ExportReport {
        output: options.output.clone(),
        files,
        mode: options.mode,
        quality: options.quality,
        alpha: options.alpha,
        source_has_alpha: header.has_alpha,
        alpha_written,
        frames: frames.len(),
        width: header.width,
        height: header.height,
        written_width,
        written_height,
        fps,
        bytes_written,
    })
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<ExportOptions, String> {
    let source = request
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs a source picture"))?;
    let output = request
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output path"))?;
    let mode = match request.get("mode").and_then(Value::as_str) {
        Some(name) => parse_mode(name.trim()).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} mode {name}; expected one of {}",
                MODES.join(", ")
            )
        })?,
        None => EncodeMode::Lossless,
    };
    let alpha = match request.get("alpha").and_then(Value::as_str) {
        Some(name) => parse_alpha_choice(name.trim()).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} alpha choice {name}; expected one of {}",
                ALPHA_MODES.join(", ")
            )
        })?,
        None => AlphaChoice::Keep,
    };
    let quality = match request.get("quality") {
        Some(value) => {
            let quality = value
                .as_u64()
                .ok_or_else(|| format!("{OPERATION_NAME}: the quality must be a whole number"))?;
            if quality > 100 {
                return Err(format!(
                    "{OPERATION_NAME}: the quality must be from zero to a hundred"
                ));
            }
            quality as u8
        }
        None => DEFAULT_QUALITY,
    };
    let frame_rate = match request
        .get("frame_rate")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
    {
        Some(text) => Some(parse_frame_rate(text).ok_or_else(|| {
            format!("{OPERATION_NAME}: the frame rate {text} is not a rate of frames a second")
        })?),
        None => None,
    };
    Ok(ExportOptions {
        source: PathBuf::from(source),
        output: PathBuf::from(output),
        prefix: request
            .get("prefix")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .unwrap_or(DEFAULT_PREFIX)
            .to_string(),
        start_number: request
            .get("start_number")
            .and_then(Value::as_u64)
            .map(|value| value.max(1) as u32)
            .unwrap_or(DEFAULT_START_NUMBER),
        digits: request
            .get("digits")
            .and_then(Value::as_u64)
            .map(|value| value.max(1) as u32)
            .unwrap_or(DEFAULT_DIGITS),
        mode,
        quality,
        alpha,
        frame_start: request
            .get("frame_start")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(u64::from(u32::MAX)) as u32,
        frame_count: request
            .get("frame_count")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(u64::from(u32::MAX)) as u32,
        frame_rate,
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

    #[test]
    fn a_sequence_that_runs_at_the_rate_of_its_source_keeps_every_picture() {
        assert_eq!(sampled_frames(5, (24, 1), (24, 1)), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_sequence_that_runs_at_another_rate_samples_the_pictures_of_that_moment() {
        assert_eq!(sampled_frames(4, (24, 1), (12, 1)), vec![0, 2]);
        assert_eq!(sampled_frames(4, (24, 1), (48, 1)), vec![0, 0, 1, 1, 2, 2, 3, 3]);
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
