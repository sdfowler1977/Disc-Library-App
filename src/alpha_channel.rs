//! Alpha-channel export.
//!
//! The exporter reads a picture source that may carry an alpha channel,
//! applies the caller's choice of how colour relates to that channel, and
//! writes the result through a format that carries a real alpha plane:
//! SMPTE RDD 36 ProRes 4444 or an uncompressed 16-bit RGBA stream. A source
//! that carries no alpha channel exports exactly as an opaque export: the
//! colour is left alone and no alpha plane is written, so the opaque path is
//! unchanged.

use crate::container_recording::{
    ContainerEncodeOptions, PrecisionMatroskaSink, RecordingContainer, TimedPacket,
};
use crate::footage::{PrecisionFrame, PrecisionVideoReader, pack_b64a};
use crate::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use crate::media_pipeline::types::MediaTags;
use crate::time_remap::{Colour, Picture};
use disc_library::mezzanine_codecs::{ProResProfile, encode_prores_rgba16};
use serde_json::{json, Value};
use std::path::PathBuf;

/// The choices the caller may make for the exported colour against its alpha
/// channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    /// Keep the source alpha plane and the source colour untouched.
    Keep,
    /// Write colour premultiplied by the alpha channel.
    Premultiplied,
    /// Write straight (unassociated) colour.
    Straight,
    /// Drop the alpha channel and composite the picture onto a background.
    Discard,
}

/// The choices the caller may make for how the source stores colour against
/// its own alpha channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceAlpha {
    /// Work the association out from the source picture.
    Auto,
    /// The source stores straight (unassociated) colour.
    Straight,
    /// The source stores premultiplied colour.
    Premultiplied,
}

/// The formats the exporter can write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    /// ProRes 4444 (`ap4h`), 4:4:4 with a 16-bit alpha plane.
    ProRes4444,
    /// ProRes 4444 XQ (`ap4x`), 4:4:4 with a 16-bit alpha plane.
    ProRes4444Xq,
    /// Uncompressed 16-bit RGBA (`b64a`).
    UncompressedRgba,
}

/// The containers the exporter can write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportContainer {
    /// QuickTime movie.
    Mov,
    /// Matroska.
    Mkv,
}

/// The name of the operation.
pub const OPERATION_NAME: &str = "alpha_channel_export";

/// The alpha modes the operation accepts.
pub const ALPHA_MODES: &[&str] = &["keep", "premultiplied", "straight", "discard"];

/// The source associations the operation accepts.
pub const SOURCE_ALPHA_MODES: &[&str] = &["auto", "straight", "premultiplied"];

/// The formats the operation accepts.
pub const EXPORT_FORMATS: &[&str] = &["prores_4444", "prores_4444_xq", "uncompressed_rgba"];

/// The containers the operation accepts.
pub const EXPORT_CONTAINERS: &[&str] = &["mov", "mkv"];

/// The alpha mode named by `name`.
pub fn parse_alpha_mode(name: &str) -> Option<AlphaMode> {
    match name {
        "keep" => Some(AlphaMode::Keep),
        "premultiplied" => Some(AlphaMode::Premultiplied),
        "straight" => Some(AlphaMode::Straight),
        "discard" => Some(AlphaMode::Discard),
        _ => None,
    }
}

/// The source association named by `name`.
pub fn parse_source_alpha(name: &str) -> Option<SourceAlpha> {
    match name {
        "auto" => Some(SourceAlpha::Auto),
        "straight" => Some(SourceAlpha::Straight),
        "premultiplied" => Some(SourceAlpha::Premultiplied),
        _ => None,
    }
}

/// The format named by `name`.
pub fn parse_export_format(name: &str) -> Option<ExportFormat> {
    match name {
        "prores_4444" => Some(ExportFormat::ProRes4444),
        "prores_4444_xq" => Some(ExportFormat::ProRes4444Xq),
        "uncompressed_rgba" => Some(ExportFormat::UncompressedRgba),
        _ => None,
    }
}

/// The container named by `name`.
pub fn parse_export_container(name: &str) -> Option<ExportContainer> {
    match name {
        "mov" => Some(ExportContainer::Mov),
        "mkv" => Some(ExportContainer::Mkv),
        _ => None,
    }
}

impl AlphaMode {
    /// The name the operation uses for this mode.
    pub fn label(self) -> &'static str {
        match self {
            AlphaMode::Keep => "keep",
            AlphaMode::Premultiplied => "premultiplied",
            AlphaMode::Straight => "straight",
            AlphaMode::Discard => "discard",
        }
    }
}

impl SourceAlpha {
    /// The name the operation uses for this association.
    pub fn label(self) -> &'static str {
        match self {
            SourceAlpha::Auto => "auto",
            SourceAlpha::Straight => "straight",
            SourceAlpha::Premultiplied => "premultiplied",
        }
    }
}

impl ExportFormat {
    /// The name the operation uses for this format.
    pub fn label(self) -> &'static str {
        match self {
            ExportFormat::ProRes4444 => "prores_4444",
            ExportFormat::ProRes4444Xq => "prores_4444_xq",
            ExportFormat::UncompressedRgba => "uncompressed_rgba",
        }
    }

    /// The ProRes profile this format uses, when it is a ProRes format.
    pub fn prores_profile(self) -> Option<ProResProfile> {
        match self {
            ExportFormat::ProRes4444 => Some(ProResProfile::Yuv4444),
            ExportFormat::ProRes4444Xq => Some(ProResProfile::Yuv4444Xq),
            ExportFormat::UncompressedRgba => None,
        }
    }
}

impl ExportContainer {
    /// The name the operation uses for this container.
    pub fn label(self) -> &'static str {
        match self {
            ExportContainer::Mov => "mov",
            ExportContainer::Mkv => "mkv",
        }
    }
}

/// Everything the exporter needs to run.
#[derive(Clone, Debug)]
pub struct ExportOptions {
    /// The source picture to read.
    pub source: PathBuf,
    /// The file to write.
    pub output: PathBuf,
    /// The format to write.
    pub format: ExportFormat,
    /// The container to write.
    pub container: ExportContainer,
    /// What the exported colour means against the alpha channel.
    pub alpha: AlphaMode,
    /// How the source stores colour against its own alpha channel.
    pub source_alpha: SourceAlpha,
    /// The colour the picture is composited onto when the alpha channel is
    /// discarded.
    pub background: Colour,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            source: PathBuf::new(),
            output: PathBuf::new(),
            format: ExportFormat::ProRes4444,
            container: ExportContainer::Mov,
            alpha: AlphaMode::Keep,
            source_alpha: SourceAlpha::Auto,
            background: Colour::new(0, 0, 0),
        }
    }
}

/// What the exporter did.
#[derive(Clone, Debug)]
pub struct ExportReport {
    /// The file that was written.
    pub output: PathBuf,
    /// The format that was written.
    pub format: ExportFormat,
    /// The container that was written.
    pub container: ExportContainer,
    /// The alpha mode that was applied.
    pub alpha: AlphaMode,
    /// The source association that was applied.
    pub source_alpha: SourceAlpha,
    /// What the exporter worked out about the source association, when it
    /// worked one out at all.
    pub source_alpha_detected: Option<&'static str>,
    /// Whether the source carried an alpha channel.
    pub source_has_alpha: bool,
    /// Whether the written file carries an alpha plane.
    pub alpha_written: bool,
    /// The number of pictures written.
    pub frames: usize,
    /// The width of the written pictures.
    pub width: usize,
    /// The height of the written pictures.
    pub height: usize,
    /// The frame rate of the written file.
    pub fps: (u32, u32),
    /// The number of bytes written.
    pub bytes_written: u64,
}

impl ExportReport {
    /// The report as the operation result.
    pub fn to_json(&self) -> Value {
        json!({
            "output": self.output.to_string_lossy(),
            "format": self.format.label(),
            "container": self.container.label(),
            "alpha": self.alpha.label(),
            "source_alpha": self.source_alpha.label(),
            "source_alpha_detected": self.source_alpha_detected,
            "source_has_alpha": self.source_has_alpha,
            "alpha_written": self.alpha_written,
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "fps": self.fps.0,
            "fps_denominator": self.fps.1,
            "bytes_written": self.bytes_written,
        })
    }
}

/// The largest number of pictures the exporter samples when it works out how
/// the source stores colour against its alpha channel.
const DETECTION_SAMPLES: usize = 8;

/// The number of pixels a picture must contribute before the exporter will
/// draw a conclusion from the variance of its colour.
const DETECTION_MIN_PIXELS: u64 = 32;

/// The exporter reads this many pictures at a time.
const READ_CACHE_FRAMES: usize = 4;

/// Divide a premultiplied colour sample by its alpha sample.
pub(crate) fn unpremultiply(colour: u16, alpha: u16) -> u16 {
    if alpha == 0 {
        return 0;
    }
    if alpha == u16::MAX {
        return colour;
    }
    let scaled = (u32::from(colour) * 65_535 + u32::from(alpha) / 2) / u32::from(alpha);
    scaled.min(65_535) as u16
}

/// Multiply a straight colour sample by its alpha sample.
pub(crate) fn premultiply(colour: u16, alpha: u16) -> u16 {
    let scaled = (u32::from(colour) * u32::from(alpha) + 32_767) / 65_535;
    scaled.min(65_535) as u16
}

/// Composite a straight colour sample over an opaque background.
fn composite_over(straight: u16, alpha: u16, background: u16) -> u16 {
    let coverage = f64::from(alpha) / 65_535.0;
    let colour = f64::from(straight) / 65_535.0;
    let base = f64::from(background) / 65_535.0;
    let mixed = colour * coverage + base * (1.0 - coverage);
    (mixed * 65_535.0).round().clamp(0.0, 65_535.0) as u16
}

/// The colour sample of a picture in the association the caller asked for.
fn as_straight(colour: u16, alpha: u16, source: SourceAlpha) -> u16 {
    match source {
        SourceAlpha::Premultiplied => unpremultiply(colour, alpha),
        _ => colour,
    }
}

/// What the exporter learned about how the source stores colour.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AlphaStatistics {
    /// Pixels whose colour is brighter than their alpha, which a premultiplied
    /// picture can never hold.
    violations: u64,
    /// Pixels that contributed to the variance comparison.
    pixels: u64,
    /// The sum of the brightness of the sampled colour.
    colour_sum: f64,
    /// The sum of the squares of the brightness of the sampled colour.
    colour_square_sum: f64,
    /// The sum of the brightness of the colour the alpha implies.
    implied_sum: f64,
    /// The sum of the squares of the brightness of the colour the alpha
    /// implies.
    implied_square_sum: f64,
}

impl AlphaStatistics {
    /// Fold one picture into the running statistics.
    fn observe(&mut self, picture: &Picture) {
        let Some(alpha) = picture.alpha() else {
            return;
        };
        for (index, colour) in picture.pixels().iter().enumerate() {
            let Some(&sample) = alpha.get(index) else {
                continue;
            };
            let brightest = colour.r.max(colour.g).max(colour.b);
            if brightest > sample {
                self.violations += 1;
            }
            if sample == 0 || sample == u16::MAX {
                continue;
            }
            let brightness = (f64::from(colour.r) + f64::from(colour.g) + f64::from(colour.b)) / 3.0;
            let implied = brightness * 65_535.0 / f64::from(sample);
            self.pixels += 1;
            self.colour_sum += brightness;
            self.colour_square_sum += brightness * brightness;
            self.implied_sum += implied;
            self.implied_square_sum += implied * implied;
        }
    }

    /// The standard deviation of a run of samples.
    fn deviation(sum: f64, square_sum: f64, count: u64) -> f64 {
        if count == 0 {
            return 0.0;
        }
        let count = count as f64;
        let mean = sum / count;
        let variance = (square_sum / count - mean * mean).max(0.0);
        variance.sqrt()
    }

    /// Work out how the source stores colour against its alpha channel.
    ///
    /// A premultiplied picture can never hold a colour brighter than its own
    /// alpha, so a single pixel that breaks that rule settles the question.
    /// When every pixel honours it, the exporter compares how much the colour
    /// varies with how much the colour the alpha implies varies: a
    /// premultiplied picture keeps the colour the alpha implies steady while
    /// the stored colour follows the alpha, and a straight picture does the
    /// opposite.
    pub(crate) fn verdict(&self) -> (SourceAlpha, &'static str) {
        if self.violations > 0 {
            return (SourceAlpha::Straight, "straight");
        }
        if self.pixels < DETECTION_MIN_PIXELS {
            return (SourceAlpha::Straight, "ambiguous");
        }
        let colour_deviation = Self::deviation(
            self.colour_sum,
            self.colour_square_sum,
            self.pixels,
        );
        let implied_deviation = Self::deviation(
            self.implied_sum,
            self.implied_square_sum,
            self.pixels,
        );
        if implied_deviation < colour_deviation {
            (SourceAlpha::Premultiplied, "premultiplied")
        } else {
            (SourceAlpha::Straight, "straight")
        }
    }
}

/// Apply the caller's alpha choice to one picture.
///
/// A picture with no alpha channel is returned untouched: there is nothing to
/// keep, premultiply, straighten or discard, so the opaque export stays
/// exactly as it was.
fn apply_alpha_mode(
    picture: &Picture,
    source: SourceAlpha,
    mode: AlphaMode,
    background: Colour,
) -> Picture {
    let Some(alpha) = picture.alpha() else {
        return picture.clone();
    };
    let width = picture.width();
    let height = picture.height();
    let pixels = picture.pixels();
    let mut out = Vec::with_capacity(pixels.len());
    match mode {
        AlphaMode::Keep => return picture.clone(),
        AlphaMode::Straight | AlphaMode::Premultiplied | AlphaMode::Discard => {}
    }
    for (index, colour) in pixels.iter().enumerate() {
        let Some(&sample) = alpha.get(index) else {
            out.push(*colour);
            continue;
        };
        let straight = Colour::new(
            as_straight(colour.r, sample, source),
            as_straight(colour.g, sample, source),
            as_straight(colour.b, sample, source),
        );
        match mode {
            AlphaMode::Premultiplied => out.push(Colour::new(
                premultiply(straight.r, sample),
                premultiply(straight.g, sample),
                premultiply(straight.b, sample),
            )),
            AlphaMode::Discard => out.push(Colour::new(
                composite_over(straight.r, sample, background.r),
                composite_over(straight.g, sample, background.g),
                composite_over(straight.b, sample, background.b),
            )),
            _ => out.push(straight),
        }
    }
    let out_alpha = match mode {
        AlphaMode::Discard => None,
        _ => Some(alpha.to_vec()),
    };
    Picture::with_alpha(width, height, out, out_alpha)
        .map_err(|e| e.to_string())
        .unwrap_or_else(|_| picture.clone())
}

/// The picture a decoded frame carries, as 16-bit colour with any alpha.
pub(crate) fn frame_to_picture(frame: &PrecisionFrame) -> Picture {
    match frame {
        PrecisionFrame::Rgb16(picture) => picture.clone(),
        PrecisionFrame::Yuv(picture) => picture.to_picture16(),
    }
}

/// The writer the exporter fills.
struct AlphaWriter {
    sink: AlphaSink,
    format: ExportFormat,
    output: PathBuf,
}

/// The container writer the exporter fills.
enum AlphaSink {
    Mov(Mp4Writer),
    Mkv(PrecisionMatroskaSink),
}

impl AlphaWriter {
    /// Open the output file for the chosen container and format.
    fn create(
        options: &ExportOptions,
        width: u32,
        height: u32,
        fps: (u32, u32),
    ) -> Result<Self, String> {
        let rate = if fps.1 == 0 {
            fps.0.max(1)
        } else {
            ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1)).max(1) as u32
        };
        match options.container {
            ExportContainer::Mov => {
                let mut writer = Mp4Writer::create(
                    &options.output,
                    width,
                    height,
                    rate,
                    &MediaTags::default(),
                    &[],
                )
                .map_err(|e| e.to_string())?;
                writer.set_brand(Mp4Brand::QuickTime);
                match options.format {
                    ExportFormat::UncompressedRgba => {
                        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
                        writer.set_video_sample_depth(0x0040);
                    }
                    ExportFormat::ProRes4444 => {
                        writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
                        writer.set_video_sample_depth(0x0028);
                    }
                    ExportFormat::ProRes4444Xq => {
                        writer.set_video_codec(*b"ap4x", [0; 4], Vec::new());
                        writer.set_video_sample_depth(0x0030);
                    }
                }
                Ok(AlphaWriter {
                    sink: AlphaSink::Mov(writer),
                    format: options.format,
                    output: options.output.clone(),
                })
            }
            ExportContainer::Mkv => {
                let mut encode = ContainerEncodeOptions::basic_default(
                    RecordingContainer::Matroska,
                    width as usize,
                    height as usize,
                    fps,
                    1_000_000,
                    None,
                );
                encode.video_bit_depth = 16;
                encode.write_colr_nclx = false;
                let fourcc = match options.format {
                    ExportFormat::UncompressedRgba => *b"b64a",
                    ExportFormat::ProRes4444 => *b"ap4h",
                    ExportFormat::ProRes4444Xq => *b"ap4x",
                };
                let sink = PrecisionMatroskaSink::create(&options.output, &encode, fourcc, &[], &[])
                    .map_err(|e| e.to_string())?;
                Ok(AlphaWriter {
                    sink: AlphaSink::Mkv(sink),
                    format: options.format,
                    output: options.output.clone(),
                })
            }
        }
    }

    /// Write one picture.
    fn write(
        &mut self,
        picture: &Picture,
        index: usize,
        frame_duration_ns: u64,
    ) -> Result<(), String> {
        let sample = encode_sample(picture, self.format)?;
        match &mut self.sink {
            AlphaSink::Mov(writer) => writer
                .write_video_sample(&sample, true)
                .map_err(|e| e.to_string()),
            AlphaSink::Mkv(sink) => {
                let pts_ns = u64::try_from(index).unwrap_or(0) * frame_duration_ns;
                sink.write_video_packet(TimedPacket {
                    data: &sample,
                    pts_ns,
                    duration_ns: frame_duration_ns,
                    keyframe: true,
                })
                .map_err(|e| e.to_string())
            }
        }
    }

    /// Close the output file and report how many bytes it holds.
    fn finish(self) -> Result<u64, String> {
        match self.sink {
            AlphaSink::Mov(writer) => {
                writer.finish().map_err(|e| e.to_string())?;
            }
            AlphaSink::Mkv(sink) => {
                sink.finish().map_err(|e| e.to_string())?;
            }
        }
        Ok(std::fs::metadata(&self.output)
            .map(|m| m.len())
            .unwrap_or(0))
    }
}

/// Encode one picture for the requested format.
fn encode_sample(picture: &Picture, format: ExportFormat) -> Result<Vec<u8>, String> {
    let Some(profile) = format.prores_profile() else {
        return Ok(pack_b64a(picture));
    };
    let width = picture.width() as usize;
    let height = picture.height() as usize;
    let mut rgba = Vec::with_capacity(width * height * 4);
    for (index, colour) in picture.pixels().iter().enumerate() {
        rgba.push(colour.r);
        rgba.push(colour.g);
        rgba.push(colour.b);
        rgba.push(
            picture
                .alpha()
                .and_then(|plane| plane.get(index))
                .copied()
                .unwrap_or(u16::MAX),
        );
    }
    encode_prores_rgba16(&rgba, width, height, picture.has_alpha(), profile, 1, 1, 1)
}

/// Read the source, apply the caller's alpha choice and write the result.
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

    let detection = if header.has_alpha
        && options.source_alpha == SourceAlpha::Auto
        && options.alpha != AlphaMode::Keep
    {
        let statistics = detect_source_alpha(&mut reader, &header)?;
        Some(statistics.verdict())
    } else {
        None
    };
    let source_alpha = match options.source_alpha {
        SourceAlpha::Auto => detection.map_or(SourceAlpha::Straight, |(verdict, _)| verdict),
        declared => declared,
    };

    let alpha_written = header.has_alpha && options.alpha != AlphaMode::Discard;
    let mut writer = AlphaWriter::create(
        options,
        header.width as u32,
        header.height as u32,
        header.fps,
    )?;
    let frame_duration_ns = if header.fps.0 == 0 || header.fps.1 == 0 {
        0
    } else {
        (1_000_000_000u64 * u64::from(header.fps.1)) / u64::from(header.fps.0)
    };
    for index in 0..header.frame_count {
        let frame = reader.load_frame(index)?;
        let picture = frame_to_picture(&frame);
        let converted = apply_alpha_mode(&picture, source_alpha, options.alpha, options.background);
        writer.write(&converted, index, frame_duration_ns)?;
    }
    let bytes_written = writer.finish()?;

    Ok(ExportReport {
        output: options.output.clone(),
        format: options.format,
        container: options.container,
        alpha: options.alpha,
        source_alpha,
        source_alpha_detected: detection.map(|(_, verdict)| verdict),
        source_has_alpha: header.has_alpha,
        alpha_written,
        frames: header.frame_count,
        width: header.width,
        height: header.height,
        fps: header.fps,
        bytes_written,
    })
}

/// Sample the source and work out how it stores colour against its alpha
/// channel.
pub(crate) fn detect_source_alpha(
    reader: &mut PrecisionVideoReader,
    header: &crate::footage::PrecisionHeader,
) -> Result<AlphaStatistics, String> {
    let mut statistics = AlphaStatistics::default();
    let count = DETECTION_SAMPLES.min(header.frame_count).max(1);
    for step in 0..count {
        let index = step * header.frame_count / count;
        let frame = reader.load_frame(index)?;
        statistics.observe(&frame_to_picture(&frame));
    }
    Ok(statistics)
}

/// The colour named by a `#rrggbb` string.
pub fn parse_background(name: &str) -> Option<Colour> {
    let text = name.trim();
    let text = text.strip_prefix('#').unwrap_or(text);
    if text.len() != 6 || !text.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let red = u16::from_str_radix(&text[0..2], 16).ok()?;
    let green = u16::from_str_radix(&text[2..4], 16).ok()?;
    let blue = u16::from_str_radix(&text[4..6], 16).ok()?;
    Some(Colour::new(
        red * 257,
        green * 257,
        blue * 257,
    ))
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<ExportOptions, String> {
    let source = request
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs a source picture"))?;
    let output = request
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output path"))?;
    let format = match request.get("format").and_then(Value::as_str) {
        Some(name) => parse_export_format(name.trim()).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} format {name}; expected one of {}",
                EXPORT_FORMATS.join(", ")
            )
        })?,
        None => ExportFormat::ProRes4444,
    };
    let container = match request.get("container").and_then(Value::as_str) {
        Some(name) => parse_export_container(name.trim()).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} container {name}; expected one of {}",
                EXPORT_CONTAINERS.join(", ")
            )
        })?,
        None => ExportContainer::Mov,
    };
    let alpha = match request.get("alpha").and_then(Value::as_str) {
        Some(name) => parse_alpha_mode(name.trim()).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} mode {name}; expected one of {}",
                ALPHA_MODES.join(", ")
            )
        })?,
        None => AlphaMode::Keep,
    };
    let source_alpha = match request.get("source_alpha").and_then(Value::as_str) {
        Some(name) => parse_source_alpha(name.trim()).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} source association {name}; expected one of {}",
                SOURCE_ALPHA_MODES.join(", ")
            )
        })?,
        None => SourceAlpha::Auto,
    };
    let background = match request.get("background").and_then(Value::as_str) {
        Some(name) => parse_background(name).ok_or_else(|| {
            format!("unknown {OPERATION_NAME} background colour {name}; expected #rrggbb")
        })?,
        None => Colour::new(0, 0, 0),
    };
    Ok(ExportOptions {
        source: PathBuf::from(source),
        output: PathBuf::from(output),
        format,
        container,
        alpha,
        source_alpha,
        background,
    })
}

/// Run the operation for a request.
pub fn operation(request: &Value) -> Result<Value, String> {
    let options = options_from_request(request)?;
    let report = export(&options)?;
    Ok(report.to_json())
}
