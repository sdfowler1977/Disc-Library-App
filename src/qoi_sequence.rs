//!
//! The QOI image-sequence exporter.
//!
//! The exporter reads a picture source, selects the frames of its timeline
//! the caller asked for, encodes each one as a QOI (Quite OK Image) file
//! with an in-house encoder and writes the files into a folder. Every
//! parameter the caller can change - the channel layout, the colour space,
//! the alpha handling, the frame range, the frame rate and the naming of the
//! written files - is a runtime choice carried by the request.
//!
//! The encoder writes the QOI container directly: a fourteen-byte header, a
//! stream of chunks that name each pixel by index, by difference from the
//! previous pixel or in full, and the eight-byte end marker. A decoded file
//! reproduces the samples that were encoded, so the export is lossless for
//! the samples it carries.

use crate::alpha_channel::{
    detect_source_alpha, frame_to_picture, premultiply, unpremultiply, SourceAlpha,
};
use crate::footage::PrecisionVideoReader;
use crate::time_remap::Picture;
use serde_json::{json, Value};
use std::path::PathBuf;

/// The name of the operation.
pub const OPERATION_NAME: &str = "qoi_sequence";

/// The channel layouts the exporter writes.
pub const CHANNEL_MODES: &[&str] = &["rgb", "rgba"];

/// The colour spaces the exporter declares.
pub const COLOR_SPACES: &[&str] = &["srgb", "linear"];

/// The alpha handling the exporter applies.
pub const ALPHA_MODES: &[&str] = &["keep", "premultiplied", "straight", "discard"];

/// The source associations the exporter accepts.
pub const SOURCE_ALPHA_MODES: &[&str] = &["auto", "straight", "premultiplied"];

/// The marker every QOI file opens with.
const MAGIC: [u8; 4] = *b"qoif";

/// The header byte that declares sRGB colour with linear alpha.
const COLORSPACE_SRGB: u8 = 0;

/// The header byte that declares linear colour in every channel.
const COLORSPACE_LINEAR: u8 = 1;

/// The chunk that names a pixel the colour index already holds.
const OP_INDEX: u8 = 0x00;

/// The chunk that carries a two-bit difference from the previous pixel.
const OP_DIFF: u8 = 0x40;

/// The chunk that carries a six-bit green difference.
const OP_LUMA: u8 = 0x80;

/// The chunk that repeats the previous pixel.
const OP_RUN: u8 = 0xc0;

/// The chunk that carries a full red, green and blue triple.
const OP_RGB: u8 = 0xfe;

/// The chunk that carries a full red, green, blue and alpha quad.
const OP_RGBA: u8 = 0xff;

/// The longest run of repeated pixels one chunk can carry.
const MAX_RUN: usize = 62;

/// The number of entries in the colour index.
const INDEX_SIZE: usize = 64;

/// The number of pictures the exporter holds at a time.
const READ_CACHE_FRAMES: usize = 4;

/// The longest file name the common filesystems accept.
const MAX_FILE_NAME: usize = 255;

/// The channel layout the exporter writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelMode {
    /// Three channels: red, green and blue.
    Rgb,
    /// Four channels: red, green, blue and alpha.
    Rgba,
}

/// The colour space the exporter declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorSpace {
    /// sRGB colour with linear alpha.
    Srgb,
    /// Linear colour in every channel.
    Linear,
}

/// The alpha handling the exporter applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    /// Keep the source alpha and the source colour untouched.
    Keep,
    /// Write colour multiplied by the alpha channel.
    Premultiplied,
    /// Write straight (unassociated) colour.
    Straight,
    /// Drop the alpha channel and write opaque colour.
    Discard,
}

/// The rate the written sequence carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameRate {
    /// The rate the source itself carries.
    Source,
    /// An explicit rate as a numerator over a denominator.
    Ratio(u32, u32),
}

/// The timeline the frames come from.
///
/// A timeline names the frames of one or more sources and the order they
/// are written in. The list is the edit decision list the product reads
/// everywhere else.
#[derive(Clone, Debug)]
pub struct TimelineInput {
    /// The edit decision list, as it reads.
    pub text: String,
    /// The rate the timeline is measured on; the source's own rate when the
    /// caller names none.
    pub fps: Option<u32>,
    /// The denominator of that rate.
    pub denominator: u32,
    /// The source each reel of the timeline draws from.
    pub sources: Vec<(String, PathBuf)>,
}

/// One frame of the list the written sequence draws from.
#[derive(Clone, Copy, Debug)]
enum Plan {
    /// A picture of a source.
    Picture { source: usize, index: usize },
    /// A black picture that fills a hole in the timeline.
    Black,
}

/// The options the operation request asks for.
#[derive(Clone, Debug)]
pub struct ExportOptions {
    /// The picture source the frames are read from.
    pub source: PathBuf,
    /// The folder the written files are placed in.
    pub output: PathBuf,
    /// The name each written file carries, with `{n}` standing for the number.
    pub name: String,
    /// The number the first written file carries.
    pub number_start: u64,
    /// The number of digits the written numbers are padded to.
    pub number_width: u32,
    /// The channel layout the files carry.
    pub channels: ChannelMode,
    /// The colour space the files declare.
    pub colorspace: ColorSpace,
    /// The alpha handling applied to every frame.
    pub alpha: AlphaMode,
    /// How the source stores colour against its own alpha channel.
    pub source_alpha: SourceAlpha,
    /// The first source frame of the range, counted from zero.
    pub frame_start: usize,
    /// How many source frames the range covers; zero covers every frame from
    /// the start to the end of the source.
    pub frame_count: u64,
    /// The rate the written sequence carries.
    pub frame_rate: FrameRate,
    /// The timeline the frames come from, when the caller asks for the
    /// timeline rather than the source's own range.
    pub timeline: Option<TimelineInput>,
}

/// What the exporter wrote.
#[derive(Clone, Debug)]
pub struct ExportReport {
    /// The number of files written.
    pub frames_written: usize,
    /// The number of bytes written across every file.
    pub bytes_written: u64,
    /// The width of every written file.
    pub width: u32,
    /// The height of every written file.
    pub height: u32,
    /// The number of channels every written file carries.
    pub channels: u8,
    /// The colour space every written file declares.
    pub colorspace: &'static str,
    /// The alpha handling applied to every frame.
    pub alpha: &'static str,
    /// How the source stores colour against its alpha channel, when the
    /// source carries one.
    pub source_alpha: Option<&'static str>,
    /// Whether the written files carry an alpha channel.
    pub alpha_written: bool,
    /// The colour transform applied to the written samples.
    pub color_transform: &'static str,
    /// The rate the written sequence carries.
    pub frame_rate: (u32, u32),
    /// The first source frame of the written range.
    pub source_frame_start: usize,
    /// The last source frame of the written range.
    pub source_frame_end: usize,
    /// Where the written frames came from.
    pub frames_from: &'static str,
    /// The title of the timeline the frames came from, when they came from a
    /// timeline.
    pub timeline: Option<String>,
    /// The number of frames the timeline drew, when they came from a
    /// timeline.
    pub timeline_frames: Option<usize>,
    /// The folder the files were written into.
    pub output: PathBuf,
    /// The name of the first written file.
    pub first_file: String,
    /// The name of the last written file.
    pub last_file: String,
}

impl ExportReport {
    /// The report the operation returns.
    pub fn to_json(&self) -> Value {
        json!({
            "frames_written": self.frames_written,
            "bytes_written": self.bytes_written,
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "colorspace": self.colorspace,
            "alpha": self.alpha,
            "source_alpha": self.source_alpha,
            "alpha_written": self.alpha_written,
            "color_transform": self.color_transform,
            "fps": self.frame_rate.0,
            "fps_denominator": self.frame_rate.1,
            "source_frame_start": self.source_frame_start,
            "source_frame_end": self.source_frame_end,
            "frames_from": self.frames_from,
            "timeline": self.timeline,
            "timeline_frames": self.timeline_frames,
            "output": self.output.to_string_lossy(),
            "first_file": self.first_file,
            "last_file": self.last_file,
        })
    }
}

/// The channel layout named by `name`.
pub fn parse_channel_mode(name: &str) -> Option<ChannelMode> {
    match name {
        "rgb" => Some(ChannelMode::Rgb),
        "rgba" => Some(ChannelMode::Rgba),
        _ => None,
    }
}

/// The colour space named by `name`.
pub fn parse_color_space(name: &str) -> Option<ColorSpace> {
    match name {
        "srgb" => Some(ColorSpace::Srgb),
        "linear" => Some(ColorSpace::Linear),
        _ => None,
    }
}

/// The alpha handling named by `name`.
pub fn parse_alpha_mode(name: &str) -> Option<AlphaMode> {
    match name {
        "keep" => Some(AlphaMode::Keep),
        "premultiplied" => Some(AlphaMode::Premultiplied),
        "straight" => Some(AlphaMode::Straight),
        "discard" => Some(AlphaMode::Discard),
        _ => None,
    }
}

/// The alpha mode of the source association named by `name`.
pub fn parse_source_alpha(name: &str) -> Option<SourceAlpha> {
    match name {
        "auto" => Some(SourceAlpha::Auto),
        "straight" => Some(SourceAlpha::Straight),
        "premultiplied" => Some(SourceAlpha::Premultiplied),
        _ => None,
    }
}

/// The rate named by `name`.
///
/// The rate is either the word `source`, a whole number of frames a second
/// or a numerator over a denominator.
pub fn parse_frame_rate(name: &str) -> Option<FrameRate> {
    let text = name.trim();
    if text.eq_ignore_ascii_case("source") {
        return Some(FrameRate::Source);
    }
    match text.split_once('/') {
        Some((numerator, denominator)) => {
            let numerator: u32 = numerator.trim().parse().ok()?;
            let denominator: u32 = denominator.trim().parse().ok()?;
            if numerator == 0 || denominator == 0 {
                return None;
            }
            Some(FrameRate::Ratio(numerator, denominator))
        }
        None => {
            let whole: u32 = text.parse().ok()?;
            if whole == 0 {
                return None;
            }
            Some(FrameRate::Ratio(whole, 1))
        }
    }
}

/// The linear-light value of an sRGB sample.
///
/// The transfer function is the one IEC 61966-2-1 names: a linear segment
/// below the threshold and a power curve above it.
pub fn srgb_to_linear(sample: u16) -> u16 {
    let value = f64::from(sample) / 65_535.0;
    let linear = if value <= 0.040_45 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    };
    (linear * 65_535.0).round().clamp(0.0, 65_535.0) as u16
}

/// The eight-bit value of a sixteen-bit sample.
fn to_u8(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

/// The QOI encoder.
///
/// The encoder keeps the colour index and the previous pixel across rows, so
/// a picture is written as one continuous stream rather than one stream per
/// row.
pub struct QoiEncoder {
    width: usize,
    height: usize,
    channels: u8,
    colorspace: u8,
    index: [[u8; 4]; INDEX_SIZE],
    previous: [u8; 4],
    run: usize,
    body: Vec<u8>,
}

impl QoiEncoder {
    /// Start an encoder for a picture of the given size.
    pub fn new(
        width: usize,
        height: usize,
        channels: ChannelMode,
        colorspace: ColorSpace,
    ) -> QoiEncoder {
        QoiEncoder {
            width,
            height,
            channels: match channels {
                ChannelMode::Rgb => 3,
                ChannelMode::Rgba => 4,
            },
            colorspace: match colorspace {
                ColorSpace::Srgb => COLORSPACE_SRGB,
                ColorSpace::Linear => COLORSPACE_LINEAR,
            },
            index: [[0, 0, 0, 0]; INDEX_SIZE],
            previous: [0, 0, 0, 255],
            run: 0,
            body: Vec::new(),
        }
    }

    /// The colour index slot a pixel occupies.
    fn slot(pixel: [u8; 4]) -> usize {
        (usize::from(pixel[0]) * 3
            + usize::from(pixel[1]) * 5
            + usize::from(pixel[2]) * 7
            + usize::from(pixel[3]) * 11)
            & (INDEX_SIZE - 1)
    }

    /// Write one row of red, green, blue and alpha samples.
    pub fn write_row(&mut self, row: &[u8]) -> Result<(), String> {
        let expected = self.width * 4;
        if row.len() != expected {
            return Err(format!(
                "row carries {} samples, expected {expected}",
                row.len()
            ));
        }
        for chunk in row.chunks_exact(4) {
            let mut pixel = [chunk[0], chunk[1], chunk[2], chunk[3]];
            if self.channels == 3 {
                pixel[3] = 255;
            }
            self.push(pixel);
        }
        Ok(())
    }

    /// Add one pixel to the stream.
    fn push(&mut self, pixel: [u8; 4]) {
        if pixel == self.previous {
            self.run += 1;
            if self.run == MAX_RUN {
                self.flush_run();
            }
        } else {
            self.flush_run();
            self.encode(pixel);
        }
        self.previous = pixel;
        self.index[Self::slot(pixel)] = pixel;
    }

    /// Write the run of repeated pixels, if one is open.
    fn flush_run(&mut self) {
        if self.run > 0 {
            self.body.push(OP_RUN | (self.run - 1) as u8);
            self.run = 0;
        }
    }

    /// Write the chunk that carries a pixel that differs from the previous.
    fn encode(&mut self, pixel: [u8; 4]) {
        let slot = Self::slot(pixel);
        if self.index[slot] == pixel {
            self.body.push(OP_INDEX | slot as u8);
            return;
        }
        let previous = self.previous;
        if pixel[3] == previous[3] {
            let red = i16::from(pixel[0]) - i16::from(previous[0]);
            let green = i16::from(pixel[1]) - i16::from(previous[1]);
            let blue = i16::from(pixel[2]) - i16::from(previous[2]);
            if (-2..=1).contains(&red) && (-2..=1).contains(&green) && (-2..=1).contains(&blue) {
                self.body.push(
                    OP_DIFF
                        | (((red + 2) as u8) << 4)
                        | (((green + 2) as u8) << 2)
                        | ((blue + 2) as u8),
                );
                return;
            }
            let red_green = red - green;
            let blue_green = blue - green;
            if (-32..=31).contains(&green)
                && (-8..=7).contains(&red_green)
                && (-8..=7).contains(&blue_green)
            {
                self.body.push(OP_LUMA | ((green + 32) as u8));
                self.body
                    .push((((red_green + 8) as u8) << 4) | ((blue_green + 8) as u8));
                return;
            }
            self.body.push(OP_RGB);
            self.body.extend_from_slice(&pixel[0..3]);
            return;
        }
        self.body.push(OP_RGBA);
        self.body.extend_from_slice(&pixel);
    }

    /// Finish the picture and return the whole file.
    pub fn finish(mut self) -> Vec<u8> {
        self.flush_run();
        let mut out = Vec::with_capacity(14 + self.body.len() + 8);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&(self.width as u32).to_be_bytes());
        out.extend_from_slice(&(self.height as u32).to_be_bytes());
        out.push(self.channels);
        out.push(self.colorspace);
        out.extend_from_slice(&self.body);
        out.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
        out
    }
}

/// The rate with the common factor of its numerator and denominator removed.
fn reduce_rate(rate: (u32, u32)) -> (u32, u32) {
    let divisor = gcd(rate.0, rate.1);
    if divisor == 0 {
        return rate;
    }
    (rate.0 / divisor, rate.1 / divisor)
}

/// The common factor of two numbers.
fn gcd(left: u32, right: u32) -> u32 {
    if left == 0 || right == 0 {
        return 0;
    }
    let mut a = left;
    let mut b = right;
    while b != 0 {
        let rest = a % b;
        a = b;
        b = rest;
    }
    a
}

/// The number of frames a rate produces over a span of source frames.
fn output_frame_count(span: usize, source: (u32, u32), output: (u32, u32)) -> usize {
    let numerator = span as u128 * u128::from(source.1) * u128::from(output.0);
    let denominator = u128::from(source.0) * u128::from(output.1);
    let rounded = (numerator + denominator / 2) / denominator;
    rounded.max(1) as usize
}

/// The source frame the output frame reads.
///
/// The output frame sits at `index / output` seconds from the start of the
/// range, so the source frame it reads is the one that covers that moment.
fn source_frame_for(index: usize, source: (u32, u32), output: (u32, u32)) -> usize {
    let numerator = index as u128 * u128::from(output.1) * u128::from(source.0);
    let denominator = u128::from(output.0) * u128::from(source.1);
    (numerator / denominator) as usize
}

/// The name the written file carries.
///
/// The name may name the number itself with `{n}`; a name that does not
/// carries the number after the name.
pub fn frame_file_name(name: &str, number: u64, width: u32) -> String {
    let digits = number.to_string();
    let padded = if digits.len() >= width as usize {
        digits
    } else {
        let mut out = String::with_capacity(width as usize);
        for _ in 0..(width as usize - digits.len()) {
            out.push('0');
        }
        out.push_str(&digits);
        out
    };
    let stem = if name.contains("{n}") {
        name.replace("{n}", &padded)
    } else {
        format!("{name}{padded}")
    };
    format!("{stem}.qoi")
}

/// Check that a name may be used for a file inside the output folder.
fn validate_name(name: &str) -> Result<(), String> {
    if name.trim().is_empty() {
        return Err(format!(
            "{OPERATION_NAME}: needs a name for the written files"
        ));
    }
    if name.contains('/') || name.contains('\\') || name.contains('\0') {
        return Err(format!(
            "{OPERATION_NAME}: the name {name:?} may not carry a path separator"
        ));
    }
    if name == "." || name == ".." {
        return Err(format!("{OPERATION_NAME}: the name {name:?} names no file"));
    }
    Ok(())
}

/// The colour samples of one row of a picture, in the association and the
/// colour space the caller asked for.
fn fill_row(
    picture: &Picture,
    y: usize,
    row: &mut [u8],
    options: &ExportOptions,
    source: SourceAlpha,
) {
    let width = picture.width() as usize;
    let pixels = picture.pixels();
    let alpha = picture.alpha();
    let linear = options.colorspace == ColorSpace::Linear;
    for x in 0..width {
        let index = y * width + x;
        let colour = pixels[index];
        let sample = alpha
            .and_then(|plane| plane.get(index).copied())
            .unwrap_or(u16::MAX);
        // The colour is carried into the target colour space first, so the
        // alpha association is applied to the samples that are written.
        let mut red = if linear {
            srgb_to_linear(colour.r)
        } else {
            colour.r
        };
        let mut green = if linear {
            srgb_to_linear(colour.g)
        } else {
            colour.g
        };
        let mut blue = if linear {
            srgb_to_linear(colour.b)
        } else {
            colour.b
        };
        match (options.alpha, source) {
            (AlphaMode::Straight, SourceAlpha::Premultiplied) => {
                red = unpremultiply(red, sample);
                green = unpremultiply(green, sample);
                blue = unpremultiply(blue, sample);
            }
            (AlphaMode::Premultiplied, SourceAlpha::Straight) => {
                red = premultiply(red, sample);
                green = premultiply(green, sample);
                blue = premultiply(blue, sample);
            }
            _ => {}
        }
        let alpha_sample = match options.alpha {
            AlphaMode::Discard => u16::MAX,
            _ => sample,
        };
        let offset = x * 4;
        row[offset] = to_u8(red);
        row[offset + 1] = to_u8(green);
        row[offset + 2] = to_u8(blue);
        row[offset + 3] = to_u8(alpha_sample);
    }
}

/// The reel the primary source answers to when the timeline names no reel.
const PRIMARY_REEL: &str = "AX";

/// The frames a timeline draws, in the order they are written.
fn build_plan(
    timeline: &TimelineInput,
    readers: &[PrecisionVideoReader],
    reel_of: &std::collections::BTreeMap<String, usize>,
    rate: (u32, u32),
) -> Result<(Vec<Plan>, String), String> {
    let grid = crate::timeline_edl::Rational::checked_new(i64::from(rate.0), i64::from(rate.1))
        .filter(|grid| grid.is_positive())
        .ok_or_else(|| format!("{OPERATION_NAME}: the timeline needs a rate above zero"))?;
    let parsed = crate::timeline_edl::Timeline::from_edl_text(&timeline.text, grid)
        .map_err(|e| format!("{OPERATION_NAME}: the timeline does not read: {e}"))?;
    let title = parsed.title.clone();
    let track = parsed
        .tracks
        .iter()
        .find(|track| matches!(track.kind, crate::timeline_edl::TrackKind::Video))
        .ok_or_else(|| format!("{OPERATION_NAME}: the timeline carries no picture track"))?;
    let mut plan: Vec<Plan> = Vec::new();
    for clip in &track.clips {
        let source = match reel_of.get(&clip.reel) {
            Some(index) => *index,
            None => {
                if timeline.sources.is_empty() || clip.reel == PRIMARY_REEL {
                    0
                } else {
                    return Err(format!(
                        "{OPERATION_NAME}: the timeline names the reel {} and no source was given for it",
                        clip.reel
                    ));
                }
            }
        };
        let media = readers[source].header();
        let place = crate::edit::position(clip.timeline_in, media.fps.0, media.fps.1)?;
        let start = crate::edit::position(clip.source_in, media.fps.0, media.fps.1)?;
        let end = crate::edit::position(clip.source_out, media.fps.0, media.fps.1)?;
        if start >= end {
            continue;
        }
        if end > media.frame_count {
            return Err(format!(
                "{OPERATION_NAME}: the timeline reaches the frame {end} of a source that carries {}",
                media.frame_count
            ));
        }
        if place < plan.len() {
            return Err(format!(
                "{OPERATION_NAME}: the timeline places a clip at the frame {place}, before the clip that ends there"
            ));
        }
        while plan.len() < place {
            plan.push(Plan::Black);
        }
        for index in start..end {
            plan.push(Plan::Picture { source, index });
        }
    }
    if plan.is_empty() {
        return Err(format!("{OPERATION_NAME}: the timeline draws no frames"));
    }
    Ok((plan, title))
}

/// Read the source, encode the frames of the requested range and write them.
pub fn export(options: &ExportOptions) -> Result<ExportReport, String> {
    validate_name(&options.name)?;
    let mut reader = PrecisionVideoReader::open(&options.source, READ_CACHE_FRAMES)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read the source: {e}"))?;
    let header = reader.header().clone();
    if header.frame_count == 0 {
        return Err(format!("{OPERATION_NAME}: the source carries no frames"));
    }
    let last = header.frame_count - 1;
    let frame_start = options.frame_start.min(last);
    // A count of zero covers every frame from the start to the end of the
    // source.
    let span = if options.frame_count == 0 {
        last - frame_start + 1
    } else {
        (options.frame_count as usize).min(last - frame_start + 1)
    };
    let frame_end = frame_start + span - 1;
    let source_rate = reduce_rate((header.fps.0.max(1), header.fps.1.max(1)));
    let width = header.width;
    let height = header.height;
    if width == 0 || height == 0 {
        return Err(format!("{OPERATION_NAME}: the source carries no picture"));
    }
    // The association the source stores colour against its own alpha channel.
    let (source_alpha, source_alpha_label) = match options.source_alpha {
        SourceAlpha::Auto => {
            if header.has_alpha {
                let (association, label) = detect_source_alpha(&mut reader, &header)?.verdict();
                (association, Some(label))
            } else {
                (SourceAlpha::Straight, None)
            }
        }
        SourceAlpha::Straight => (SourceAlpha::Straight, Some("straight")),
        SourceAlpha::Premultiplied => (SourceAlpha::Premultiplied, Some("premultiplied")),
    };
    // The sources the frames come from and the list they are drawn from.
    let mut readers: Vec<PrecisionVideoReader> = vec![reader];
    let mut reel_of: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    reel_of.insert(PRIMARY_REEL.to_string(), 0);
    let (plan, base_rate, timeline_title) = match &options.timeline {
        Some(timeline) => {
            for (reel, path) in &timeline.sources {
                if reel_of.contains_key(reel) {
                    continue;
                }
                let reel_reader =
                    PrecisionVideoReader::open(path, READ_CACHE_FRAMES).map_err(|e| {
                        format!("{OPERATION_NAME}: cannot read the source of the reel {reel}: {e}")
                    })?;
                reel_of.insert(reel.clone(), readers.len());
                readers.push(reel_reader);
            }
            // A rate of zero means the source's own rate.
            let numerator = match timeline.fps {
                Some(0) | None => source_rate.0,
                Some(value) => value,
            };
            let rate = reduce_rate((numerator.max(1), timeline.denominator.max(1)));
            let (plan, title) = build_plan(timeline, &readers, &reel_of, rate)?;
            (plan, rate, Some(title))
        }
        None => {
            let plan = (0..span)
                .map(|offset| Plan::Picture {
                    source: 0,
                    index: frame_start + offset,
                })
                .collect();
            (plan, source_rate, None)
        }
    };
    let output_rate = reduce_rate(match options.frame_rate {
        FrameRate::Source => base_rate,
        FrameRate::Ratio(numerator, denominator) => (numerator, denominator),
    });
    let count = output_frame_count(plan.len(), base_rate, output_rate);
    if count > 0 {
        let last_offset = (count - 1) as u64;
        if options.number_start.checked_add(last_offset).is_none() {
            return Err(format!(
                "{OPERATION_NAME}: frame numbering from {} overflows the largest frame number {} after {count} frames; lower number_start or export fewer frames",
                options.number_start,
                u64::MAX
            ));
        }
    }
    std::fs::create_dir_all(&options.output).map_err(|e| {
        format!(
            "{OPERATION_NAME}: cannot create the output folder {}: {e}",
            options.output.display()
        )
    })?;
    let mut row = vec![0u8; width * 4];
    let mut bytes_written = 0u64;
    let mut first_file = String::new();
    let mut last_file = String::new();
    let mut cached: Option<(usize, usize, Picture)> = None;
    let mut lowest = usize::MAX;
    let mut highest = 0usize;
    for index in 0..count {
        let offset = source_frame_for(index, base_rate, output_rate).min(plan.len() - 1);
        let mut encoder = QoiEncoder::new(width, height, options.channels, options.colorspace);
        match plan[offset] {
            Plan::Black => {
                for _ in 0..height {
                    for sample in row.chunks_exact_mut(4) {
                        sample[0] = 0;
                        sample[1] = 0;
                        sample[2] = 0;
                        sample[3] = 255;
                    }
                    encoder.write_row(&row)?;
                }
            }
            Plan::Picture {
                source,
                index: source_index,
            } => {
                lowest = lowest.min(source_index);
                highest = highest.max(source_index);
                if cached.as_ref().map(|(held, frame, _)| (*held, *frame))
                    != Some((source, source_index))
                {
                    let frame = readers[source].load_frame(source_index).map_err(|e| {
                        format!(
                            "{OPERATION_NAME}: cannot read the source frame {source_index}: {e}"
                        )
                    })?;
                    cached = Some((source, source_index, frame_to_picture(&frame)));
                }
                let Some((_, _, picture)) = cached.as_ref() else {
                    return Err(format!("{OPERATION_NAME}: cannot read the source frame"));
                };
                if picture.width() as usize != width || picture.height() as usize != height {
                    return Err(format!(
                        "{OPERATION_NAME}: the source frame {source_index} carries {} x {} samples, expected {width} x {height}",
                        picture.width(),
                        picture.height()
                    ));
                }
                for y in 0..height {
                    fill_row(picture, y, &mut row, options, source_alpha);
                    encoder.write_row(&row)?;
                }
            }
        }
        let bytes = encoder.finish();
        let number = options
            .number_start
            .checked_add(index as u64)
            .ok_or_else(|| {
                format!(
                "{OPERATION_NAME}: frame numbering from {} overflows the largest frame number {}",
                options.number_start,
                u64::MAX
            )
            })?;
        let file_name = frame_file_name(&options.name, number, options.number_width);
        if file_name.len() > MAX_FILE_NAME {
            return Err(format!(
                "{OPERATION_NAME}: the name {file_name:?} is longer than the {MAX_FILE_NAME} bytes a file name may carry"
            ));
        }
        let path = options.output.join(&file_name);
        std::fs::write(&path, &bytes)
            .map_err(|e| format!("{OPERATION_NAME}: cannot write {}: {e}", path.display()))?;
        bytes_written = bytes_written.saturating_add(bytes.len() as u64);
        if first_file.is_empty() {
            first_file = file_name.clone();
        }
        last_file = file_name;
    }
    // The range the written frames cover in the source they come from.
    let (report_start, report_end) = if timeline_title.is_some() {
        (lowest, highest)
    } else {
        (frame_start, frame_end)
    };
    Ok(ExportReport {
        frames_written: count,
        bytes_written,
        width: width as u32,
        height: height as u32,
        channels: match options.channels {
            ChannelMode::Rgb => 3,
            ChannelMode::Rgba => 4,
        },
        colorspace: match options.colorspace {
            ColorSpace::Srgb => "srgb",
            ColorSpace::Linear => "linear",
        },
        alpha: match options.alpha {
            AlphaMode::Keep => "keep",
            AlphaMode::Premultiplied => "premultiplied",
            AlphaMode::Straight => "straight",
            AlphaMode::Discard => "discard",
        },
        source_alpha: source_alpha_label,
        alpha_written: options.channels == ChannelMode::Rgba,
        color_transform: match options.colorspace {
            ColorSpace::Srgb => "none",
            ColorSpace::Linear => "srgb_to_linear",
        },
        frame_rate: output_rate,
        source_frame_start: report_start,
        source_frame_end: report_end,
        frames_from: if timeline_title.is_some() {
            "timeline"
        } else {
            "source"
        },
        timeline: timeline_title.clone(),
        timeline_frames: if timeline_title.is_some() {
            Some(plan.len())
        } else {
            None
        },
        output: options.output.clone(),
        first_file,
        last_file,
    })
}

/// The whole number a request field carries.
///
/// A field the caller left out, left null or left blank carries the default.
fn whole_number(request: &Value, key: &str, default: u64) -> Result<u64, String> {
    match request.get(key) {
        Some(Value::Number(number)) => number
            .as_u64()
            .ok_or_else(|| format!("{OPERATION_NAME}: {key} must be a whole number")),
        Some(Value::String(text)) if text.trim().is_empty() => Ok(default),
        Some(Value::Null) | None => Ok(default),
        Some(_) => Err(format!("{OPERATION_NAME}: {key} must be a whole number")),
    }
}

/// The whole number a request field carries when the caller names one.
///
/// A field the caller left out, left null or left blank carries no number.
fn optional_number(request: &Value, key: &str) -> Result<Option<u64>, String> {
    match request.get(key) {
        Some(Value::Number(number)) => number
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{OPERATION_NAME}: {key} must be a whole number")),
        Some(Value::String(text)) if text.trim().is_empty() => Ok(None),
        Some(Value::Null) | None => Ok(None),
        Some(_) => Err(format!("{OPERATION_NAME}: {key} must be a whole number")),
    }
}

/// The source each reel of the timeline draws from.
///
/// The reels may be named as a map from the reel to its source, or as a list
/// of rows that name the reel and its source.
fn reel_sources(request: &Value) -> Result<Vec<(String, PathBuf)>, String> {
    let Some(sources) = request.get("sources") else {
        return Ok(Vec::new());
    };
    if sources.is_null() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if let Some(map) = sources.as_object() {
        for (reel, path) in map {
            let Some(path) = path.as_str() else {
                return Err(format!(
                    "{OPERATION_NAME}: the source of the reel {reel} must be a path"
                ));
            };
            if path.trim().is_empty() {
                continue;
            }
            out.push((reel.clone(), PathBuf::from(path.trim())));
        }
        return Ok(out);
    }
    let Some(rows) = sources.as_array() else {
        return Err(format!(
            "{OPERATION_NAME}: the sources must name a source for every reel"
        ));
    };
    for row in rows {
        let Some(reel) = row.get("reel").and_then(Value::as_str) else {
            return Err(format!(
                "{OPERATION_NAME}: every source names the reel it draws from"
            ));
        };
        let Some(path) = row.get("path").and_then(Value::as_str) else {
            return Err(format!(
                "{OPERATION_NAME}: the source of the reel {reel} must be a path"
            ));
        };
        if path.trim().is_empty() {
            continue;
        }
        out.push((reel.to_owned(), PathBuf::from(path.trim())));
    }
    Ok(out)
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<ExportOptions, String> {
    let source = request
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs a source to read"))?;
    let output = request
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output folder"))?;
    let name = request
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("frame")
        .to_owned();
    validate_name(&name)?;
    let number_start = whole_number(request, "number_start", 1)?;
    let number_width = whole_number(request, "number_width", 4)? as u32;
    let channels = match request.get("channels").and_then(Value::as_str) {
        Some(name) => parse_channel_mode(name.trim()).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} channels {name}; expected one of {}",
                CHANNEL_MODES.join(", ")
            )
        })?,
        None => ChannelMode::Rgb,
    };
    let colorspace = match request.get("colorspace").and_then(Value::as_str) {
        Some(name) => parse_color_space(name.trim()).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} colour space {name}; expected one of {}",
                COLOR_SPACES.join(", ")
            )
        })?,
        None => ColorSpace::Srgb,
    };
    let alpha = match request.get("alpha").and_then(Value::as_str) {
        Some(name) => parse_alpha_mode(name.trim()).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} alpha mode {name}; expected one of {}",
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
    let frame_start = whole_number(request, "frame_start", 0)?;
    let frame_count = whole_number(request, "frame_count", 0)?;
    let frame_rate = match request.get("frame_rate").and_then(Value::as_str) {
        Some(name) => parse_frame_rate(name.trim()).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} frame rate {name}; expected source, a whole number of frames a second or a numerator over a denominator"
            )
        })?,
        None => FrameRate::Source,
    };
    let timeline = match request.get("text").and_then(Value::as_str) {
        Some(text) => {
            if text.trim().is_empty() {
                None
            } else {
                Some(TimelineInput {
                    text: text.to_owned(),
                    fps: optional_number(request, "fps")?.map(|value| value as u32),
                    denominator: whole_number(request, "denominator", 1)? as u32,
                    sources: reel_sources(request)?,
                })
            }
        }
        None => None,
    };
    Ok(ExportOptions {
        source: PathBuf::from(source),
        output: PathBuf::from(output),
        name,
        number_start,
        number_width,
        channels,
        colorspace,
        alpha,
        source_alpha,
        frame_start: frame_start as usize,
        frame_count,
        frame_rate,
        timeline,
    })
}

/// Run the operation for a request.
pub fn operation(request: &Value) -> Result<Value, String> {
    let options = options_from_request(request)?;
    let report = export(&options)?;
    Ok(report.to_json())
}
