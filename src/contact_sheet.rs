//! Contact sheet export.
//!
//! Decodes a video, samples representative frames by uniform time interval,
//! fixed frame count, scene change, or chapter boundary, and composes them
//! into one or more paginated sheets of thumbnails. The row and column count,
//! thumbnail size, spacing, margin, background, resampling filter, fit
//! behaviour, timestamp and chapter labels, output format, output name
//! pattern, and the start/end range are all runtime-configurable. Frames are
//! decoded on the active compute topology with one reader per page worker,
//! each frame is scaled and dropped before the next arrives, and every batch
//! of sheets is bounded by a host memory lease. Timestamps and chapter titles
//! are drawn with the in-house font renderer and written with the in-house
//! encoders; a sheet carries playback metadata only.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Value};

use crate::bmp_sequence::{encode_bmp, BitDepth, RowOrder};
use crate::capture_select::{encode_jpeg, GrabbedFrame};
use crate::footage::{
    probe_precision_header, PrecisionFrame, PrecisionHeader, PrecisionVideoReader,
};
use crate::interchange_atoms::Chapter;
use crate::live_chapter_markers::read_chapters;
use crate::media_pipeline::{active_topology, compute};
use crate::memory_budget::{reserve_host_chunk, reserve_host_memory, HostMemoryLease};
use crate::qoi_sequence::{ChannelMode, ColorSpace, QoiEncoder};
use crate::scene_qc;
use crate::time_remap::Picture;

use disc_library::ui_font;

type R<T> = Result<T, String>;

/// The operation name the registry, CLI, RPC, and GUI all carry.
pub const OPERATION: &str = "contact_sheet";

/// The width the in-house scene detector sees, so a scan stays cheap on any
/// source resolution while keeping every frame it compares on one scale.
const DETECT_WIDTH: usize = 160;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sampling {
    Interval,
    Count,
    Scene,
    Chapter,
}

impl Sampling {
    fn name(self) -> &'static str {
        match self {
            Sampling::Interval => "interval",
            Sampling::Count => "count",
            Sampling::Scene => "scene",
            Sampling::Chapter => "chapter",
        }
    }

    fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "interval" => Ok(Sampling::Interval),
            "count" => Ok(Sampling::Count),
            "scene" => Ok(Sampling::Scene),
            "chapter" => Ok(Sampling::Chapter),
            other => Err(format!(
                "The sampling must be one of interval, count, scene, chapter, got {other}"
            )),
        }
    }
}

/// The resampling filter a thumbnail is scaled with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScaleFilter {
    Nearest,
    Bilinear,
    Box,
}

impl ScaleFilter {
    pub(crate) fn name(self) -> &'static str {
        match self {
            ScaleFilter::Nearest => "nearest",
            ScaleFilter::Bilinear => "bilinear",
            ScaleFilter::Box => "box",
        }
    }

    pub(crate) fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "nearest" => Ok(ScaleFilter::Nearest),
            "bilinear" => Ok(ScaleFilter::Bilinear),
            "box" => Ok(ScaleFilter::Box),
            other => Err(format!(
                "The scale_filter must be one of nearest, bilinear, box, got {other}"
            )),
        }
    }
}

/// The way a frame is fitted into a thumbnail cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fit {
    Contain,
    Stretch,
    Crop,
}

impl Fit {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Fit::Contain => "contain",
            Fit::Stretch => "stretch",
            Fit::Crop => "crop",
        }
    }

    pub(crate) fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "contain" => Ok(Fit::Contain),
            "stretch" => Ok(Fit::Stretch),
            "crop" => Ok(Fit::Crop),
            other => Err(format!(
                "The fit must be one of contain, stretch, crop, got {other}"
            )),
        }
    }
}

/// The image format a sheet or thumbnail is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    Png,
    Jpeg,
    Bmp,
    Webp,
    Qoi,
}

impl Format {
    pub(crate) fn extension(self) -> &'static str {
        match self {
            Format::Png => "png",
            Format::Jpeg => "jpg",
            Format::Bmp => "bmp",
            Format::Webp => "webp",
            Format::Qoi => "qoi",
        }
    }

    pub(crate) fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "png" => Ok(Format::Png),
            "jpeg" | "jpg" => Ok(Format::Jpeg),
            "bmp" => Ok(Format::Bmp),
            "webp" => Ok(Format::Webp),
            "qoi" => Ok(Format::Qoi),
            other => Err(format!(
                "The format must be one of png, jpeg, bmp, webp, qoi, got {other}"
            )),
        }
    }
}

/// Everything one export run reads from its request.
struct Options {
    source: PathBuf,
    output_dir: PathBuf,
    sampling: Sampling,
    interval_ms: u64,
    frame_count: u32,
    scene_change_percent: u32,
    scene_gap: u32,
    scene_scan_frames: u32,
    rows: u32,
    columns: u32,
    thumbnail_width: u32,
    thumbnail_height: u32,
    scale_filter: ScaleFilter,
    fit: Fit,
    spacing: u32,
    margin: u32,
    background: u32,
    label_timestamp: bool,
    label_chapter: bool,
    label_px: u32,
    label_color: u32,
    format: Format,
    name_pattern: String,
    start_ms: u64,
    end_ms: u64,
    workers: u32,
}

pub(crate) fn field_text(input: &Value, key: &str, default: &str) -> String {
    match input.get(key) {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Number(value)) => value.to_string(),
        _ => default.to_string(),
    }
}

pub(crate) fn field_uint(input: &Value, key: &str, default: u32) -> R<u32> {
    match input.get(key) {
        Some(Value::Number(value)) => {
            if let Some(signed) = value.as_i64() {
                u32::try_from(signed).map_err(|_| format!("The {key} must not be negative"))
            } else if let Some(number) = value.as_f64() {
                if number.fract() != 0.0 {
                    Err(format!("The {key} must be a whole number"))
                } else {
                    u32::try_from(number as i64).map_err(|_| format!("The {key} is out of range"))
                }
            } else {
                Err(format!("The {key} must be a whole number"))
            }
        }
        Some(Value::Bool(flag)) => Ok(u32::from(*flag)),
        Some(Value::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a number")),
    }
}

pub(crate) fn field_float(input: &Value, key: &str, default: f64) -> R<f64> {
    match input.get(key) {
        Some(Value::Number(value)) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| format!("The {key} must be a finite number")),
        Some(Value::Bool(flag)) => Ok(if *flag { 1.0 } else { 0.0 }),
        Some(Value::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a number")),
    }
}

pub(crate) fn field_bool(input: &Value, key: &str, default: bool) -> R<bool> {
    match input.get(key) {
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(Value::Number(value)) => Ok(value.as_i64().is_some_and(|number| number != 0)),
        Some(Value::String(text)) => match text.trim() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" => Ok(false),
            _ => Err(format!("The {key} must be a switch")),
        },
        Some(Value::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a switch")),
    }
}

/// Reads a choice as a string, accepting a bare number for the settings and
/// CLI paths that carry choice values as numbers.
pub(crate) fn field_choice(input: &Value, key: &str, names: &[&str], default: &str) -> R<String> {
    let value = match input.get(key) {
        Some(Value::String(text)) => text.trim().to_string(),
        Some(Value::Number(number)) => number.to_string(),
        Some(Value::Null) | None => return Ok(default.to_string()),
        Some(_) => return Err(format!("The {key} must be one of {}", names.join(", "))),
    };
    if names.iter().any(|name| *name == value) {
        return Ok(value);
    }
    Err(format!("The {key} must be one of {}", names.join(", ")))
}

/// Reads a `#RRGGBB` colour, falling back to the default when unset.
pub(crate) fn field_color(input: &Value, key: &str, default: u32) -> R<u32> {
    let text = field_text(input, key, "");
    if text.trim().is_empty() {
        return Ok(default);
    }
    let text = text.trim().trim_start_matches('#');
    if text.len() != 6 {
        return Err(format!("The {key} must be a #RRGGBB colour, got {}", text));
    }
    u32::from_str_radix(text, 16)
        .map_err(|_| format!("The {key} must be a #RRGGBB colour, got {}", text))
}

fn parse_options(request: &Value) -> R<Options> {
    let source = field_text(request, "source", "");
    if source.trim().is_empty() {
        return Err(format!("{OPERATION}: the source is required"));
    }
    let source = PathBuf::from(source.trim());
    if !source.is_file() {
        return Err(format!("{OPERATION}: {} is not a file", source.display()));
    }
    let output_dir = PathBuf::from(field_text(request, "output_dir", "").trim());
    let sampling = Sampling::parse(&field_choice(
        request,
        "sampling",
        &["interval", "count", "scene", "chapter"],
        "interval",
    )?)?;
    let interval_seconds = field_float(request, "interval_seconds", 1.0)?;
    if !(interval_seconds > 0.0) {
        return Err(format!("{OPERATION}: interval_seconds must be greater than zero"));
    }
    let interval_ms = if interval_seconds > 1.0e15 {
        u64::MAX
    } else {
        (interval_seconds * 1000.0).round() as u64
    }
    .max(1);
    let frame_count = field_uint(request, "frame_count", 25)?.max(1);
    let scene_change_percent = field_uint(request, "scene_change_percent", 250)?.max(1);
    let scene_gap = field_uint(request, "scene_gap", 4)?;
    let scene_scan_frames = field_uint(request, "scene_scan_frames", 0)?;
    let rows = field_uint(request, "rows", 4)?.max(1);
    let columns = field_uint(request, "columns", 5)?.max(1);
    let thumbnail_width = field_uint(request, "thumbnail_width", 320)?.max(1);
    let thumbnail_height = field_uint(request, "thumbnail_height", 0)?;
    let scale_filter = ScaleFilter::parse(&field_choice(
        request,
        "scale_filter",
        &["nearest", "bilinear", "box"],
        "bilinear",
    )?)?;
    let fit = Fit::parse(&field_choice(request, "fit", &["contain", "stretch", "crop"], "contain")?)?;
    let spacing = field_uint(request, "spacing", 8)?;
    let margin = field_uint(request, "margin", 8)?;
    let background = field_color(request, "background", 0x00_00_00)?;
    let label_timestamp = field_bool(request, "label_timestamp", false)?;
    let label_chapter = field_bool(request, "label_chapter", false)?;
    let label_px = field_uint(request, "label_px", 14)?.max(1);
    let label_color = field_color(request, "label_color", 0xff_ff_ff)?;
    let format = Format::parse(&field_choice(
        request,
        "format",
        &["png", "jpeg", "bmp", "webp", "qoi"],
        "png",
    )?)?;
    let name_pattern = {
        let pattern = field_text(request, "name_pattern", "");
        if pattern.trim().is_empty() {
            "{name}_contact_sheet_{page}".to_string()
        } else {
            pattern.trim().to_string()
        }
    };
    let start_ms = field_uint(request, "start_ms", 0)? as u64;
    let end_ms = field_uint(request, "end_ms", 0)? as u64;
    let workers = field_uint(request, "workers", 0)?;
    Ok(Options {
        source,
        output_dir,
        sampling,
        interval_ms,
        frame_count,
        scene_change_percent,
        scene_gap,
        scene_scan_frames,
        rows,
        columns,
        thumbnail_width,
        thumbnail_height,
        scale_filter,
        fit,
        spacing,
        margin,
        background,
        label_timestamp,
        label_chapter,
        label_px,
        label_color,
        format,
        name_pattern,
        start_ms,
        end_ms,
        workers,
    })
}

// ---------------------------------------------------------------------------
// Time and sampling
// ---------------------------------------------------------------------------

/// The presentation time of one frame in milliseconds, from the container
/// timing when it carries any and from the frame rate otherwise.
pub(crate) fn frame_time_ms(header: &PrecisionHeader, frame: u64) -> u64 {
    if let Some(times) = header.presentation_ns() {
        if let Some(&nanoseconds) = times.get(frame as usize) {
            return nanoseconds / 1_000_000;
        }
    }
    let (numerator, denominator) = header.fps;
    if numerator == 0 {
        return 0;
    }
    frame.saturating_mul(1000).saturating_mul(u64::from(denominator)) / u64::from(numerator)
}

/// The length of one frame in milliseconds, at least one.
pub(crate) fn frame_duration_ms(header: &PrecisionHeader) -> u64 {
    let (numerator, denominator) = header.fps;
    if numerator == 0 {
        return 1;
    }
    ((1000u64 * u64::from(denominator) + u64::from(numerator) / 2) / u64::from(numerator)).max(1)
}

/// The frame that carries a presentation time, clamped to the last frame.
pub(crate) fn frame_at_time(header: &PrecisionHeader, milliseconds: u64) -> usize {
    let last = header.frame_count.saturating_sub(1);
    if let Some(times) = header.presentation_ns() {
        if !times.is_empty() {
            let nanoseconds = milliseconds.saturating_mul(1_000_000);
            let mut index = 0usize;
            for (position, &time) in times.iter().enumerate() {
                if time <= nanoseconds {
                    index = position;
                } else {
                    break;
                }
            }
            return index.min(last);
        }
    }
    let (numerator, denominator) = header.fps;
    if numerator == 0 || denominator == 0 {
        return 0;
    }
    let value = (u128::from(milliseconds) * u128::from(numerator)
        + u128::from(denominator) * 500)
        / (u128::from(denominator) * 1000);
    value.min(u128::try_from(last).unwrap_or(u128::MAX)) as usize
}

/// A presentation time as HH:MM:SS.mmm, the label a contact sheet carries.
pub(crate) fn format_timestamp(milliseconds: u64) -> String {
    let total_seconds = milliseconds / 1000;
    let millis = milliseconds % 1000;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        total_seconds / 3600,
        (total_seconds / 60) % 60,
        total_seconds % 60,
        millis
    )
}

/// The frames the requested range holds, as inclusive first and last indices
/// plus the resolved end time.
fn resolve_range(
    options: &Options,
    header: &PrecisionHeader,
) -> R<(usize, usize, u64, u64)> {
    let last_frame = header.frame_count - 1;
    let duration_ms = frame_time_ms(header, last_frame as u64) + frame_duration_ms(header);
    if options.start_ms > 0 && options.start_ms >= duration_ms {
        return Err(format!(
            "{OPERATION}: start_ms {} lies beyond the end of the source ({duration_ms} ms)",
            options.start_ms
        ));
    }
    let end_ms = if options.end_ms == 0 {
        duration_ms
    } else {
        options.end_ms
    };
    if end_ms < options.start_ms {
        return Err(format!(
            "{OPERATION}: end_ms {end_ms} lies before start_ms {}",
            options.start_ms
        ));
    }
    let first = frame_at_time(header, options.start_ms).min(last_frame);
    let last = frame_at_time(header, end_ms.min(duration_ms)).min(last_frame);
    if first > last {
        return Err(format!(
            "{OPERATION}: the range {}..{end_ms} ms holds no frames",
            options.start_ms
        ));
    }
    Ok((first, last, options.start_ms, end_ms))
}

/// Uniform time intervals: one frame per step across the range, each the
/// first frame at or after its sample time.
fn interval_frames(
    header: &PrecisionHeader,
    first: usize,
    last: usize,
    start_ms: u64,
    end_ms: u64,
    step_ms: u64,
) -> R<Vec<u64>> {
    let step = step_ms.max(1);
    let mut next_sample = start_ms;
    let mut picked = Vec::new();
    let mut index = first;
    while index <= last {
        let time = frame_time_ms(header, index as u64);
        if time >= next_sample {
            picked.push(index as u64);
            next_sample = time + step;
            if next_sample > end_ms {
                break;
            }
        }
        index += 1;
    }
    if picked.is_empty() {
        return Err(format!("{OPERATION}: the interval sampler found no frames"));
    }
    Ok(picked)
}

/// A fixed frame count spread evenly across the range.
fn count_frames(first: usize, last: usize, count: u32) -> Vec<u64> {
    let wanted = (count as usize).max(1);
    let span = last.saturating_sub(first) as u128;
    let mut picked = Vec::with_capacity(wanted.min(span as usize + 1));
    for position in 0..wanted {
        let index = if wanted == 1 {
            first + (span / 2) as usize
        } else {
            first + (span * position as u128 / (wanted - 1) as u128) as usize
        };
        picked.push(index.min(last) as u64);
    }
    picked.sort_unstable();
    picked.dedup();
    picked
}

/// The in-house detector picture: the frame reduced to the detection width
/// with luma and chroma planes, so one scan compares every frame on one scale.
fn detect_picture(picture: &Picture) -> R<scene_qc::Picture> {
    let source_width = picture.width() as usize;
    let source_height = picture.height() as usize;
    if source_width == 0 || source_height == 0 {
        return Err(format!("{OPERATION}: a decoded frame carries no pixels"));
    }
    let width = source_width.min(DETECT_WIDTH).max(1);
    let height = ((source_height * width) / source_width).max(1);
    let pixels = picture.pixels();
    let mut luma = vec![0u8; width * height];
    for row in 0..height {
        let source_y = (row * source_height / height).min(source_height - 1);
        for column in 0..width {
            let source_x = (column * source_width / width).min(source_width - 1);
            let colour = &pixels[source_y * source_width + source_x];
            luma[row * width + column] = ((u32::from(colour.r) * 77
                + u32::from(colour.g) * 150
                + u32::from(colour.b) * 29)
                >> 16) as u8;
        }
    }
    let chroma_width = (width + 1) / 2;
    let chroma_height = (height + 1) / 2;
    let mut cb = vec![128u8; chroma_width * chroma_height];
    let mut cr = vec![128u8; chroma_width * chroma_height];
    for chroma_row in 0..chroma_height {
        for chroma_column in 0..chroma_width {
            let mut red = 0u32;
            let mut green = 0u32;
            let mut blue = 0u32;
            let mut count = 0u32;
            for offset_y in 0..2 {
                let source_y = chroma_row * 2 + offset_y;
                if source_y >= source_height {
                    continue;
                }
                for offset_x in 0..2 {
                    let source_x = chroma_column * 2 + offset_x;
                    if source_x >= source_width {
                        continue;
                    }
                    let colour = &pixels[source_y * source_width + source_x];
                    red += u32::from(colour.r) >> 8;
                    green += u32::from(colour.g) >> 8;
                    blue += u32::from(colour.b) >> 8;
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let red = (red / count) as i32;
            let green = (green / count) as i32;
            let blue = (blue / count) as i32;
            let luma = (red * 77 + green * 150 + blue * 29) >> 8;
            cb[chroma_row * chroma_width + chroma_column] =
                (128 + ((blue - luma) * 127 + 127) / 255).clamp(0, 255) as u8;
            cr[chroma_row * chroma_width + chroma_column] =
                (128 + ((red - luma) * 127 + 127) / 255).clamp(0, 255) as u8;
        }
    }
    scene_qc::Picture::new(width as u32, height as u32, luma, cb, cr)
        .map_err(|e| format!("{OPERATION}: detection picture: {e}"))
}

/// Scene changes: a bounded coarse scan of the range through the in-house
/// scene detector, mapped back to the frames the detector marked.
fn scene_frames(
    options: &Options,
    header: &PrecisionHeader,
    first: usize,
    last: usize,
) -> R<Vec<u64>> {
    let span = last - first + 1;
    let wanted = if options.scene_scan_frames > 0 {
        options.scene_scan_frames as usize
    } else {
        span.min(512)
    };
    let limit = wanted.clamp(2, span);
    let step = span.div_ceil(limit);
    let scan: Vec<usize> = (first..=last).step_by(step).collect();
    let _lease = reserve_host_memory(
        (header.width.max(1) * header.height.max(1) * 2) as u64,
        0,
    )
    .map_err(|e| format!("{OPERATION}: scene scan: {e}"))?;
    let mut reader = PrecisionVideoReader::open(&options.source, 2)
        .map_err(|e| format!("{OPERATION}: scene scan reader: {e}"))?;
    let mut settings = scene_qc::Settings::default();
    settings.scene_change_percent = options.scene_change_percent.max(1);
    settings.scene_gap = options.scene_gap;
    let mut pictures = Vec::with_capacity(scan.len());
    for &frame in &scan {
        let picture = precision_picture(
            reader
                .load_frame(frame)
                .map_err(|e| format!("{OPERATION}: scene scan frame {frame}: {e}"))?,
        );
        pictures.push(detect_picture(&picture)?);
    }
    let mut frames = vec![first as u64];
    for start in scene_qc::scene_starts(&pictures, &settings) {
        if let Some(&frame) = scan.get(start as usize) {
            frames.push(frame as u64);
        }
    }
    frames.sort_unstable();
    frames.dedup();
    Ok(frames)
}

/// Chapter boundaries: the frame that carries each chapter start inside the
/// range. A source without chapters is a scoped failure, never a silent pass.
fn chapter_frames(
    options: &Options,
    header: &PrecisionHeader,
    first: usize,
    last: usize,
) -> R<Vec<u64>> {
    let chapters = read_chapters(&options.source)
        .map_err(|e| format!("{OPERATION}: chapters: {e}"))?;
    if chapters.is_empty() {
        return Err(format!("{OPERATION}: the source carries no chapters"));
    }
    let mut frames = Vec::with_capacity(chapters.len());
    for chapter in &chapters {
        let index = frame_at_time(header, chapter.start_ms);
        if first <= index && index <= last {
            frames.push(index as u64);
        }
    }
    frames.sort_unstable();
    frames.dedup();
    if frames.is_empty() {
        return Err(format!(
            "{OPERATION}: no chapter starts inside the selected range"
        ));
    }
    Ok(frames)
}

/// The chapter a presentation time falls inside, with its position.
pub(crate) fn chapter_at(chapters: &[Chapter], milliseconds: u64) -> Option<(usize, &Chapter)> {
    let mut found = None;
    for (index, chapter) in chapters.iter().enumerate() {
        if chapter.start_ms <= milliseconds {
            found = Some((index, chapter));
        }
    }
    found
}

// ---------------------------------------------------------------------------
// Scaling and composition
// ---------------------------------------------------------------------------

/// The eight bit of a sixteen bit sample, rounded the way the rest of the
/// product rounds.
pub(crate) fn to8(sample: f64) -> u32 {
    (((sample * 255.0 + 32_768.0) / 65_535.0).round()).clamp(0.0, 255.0) as u32
}

pub(crate) fn pack(r: u32, g: u32, b: u32) -> u32 {
    (r << 16) | (g << 8) | b
}

/// Resamples a picture to the destination size through the chosen filter.
pub(crate) fn resample(
    picture: &Picture,
    dw: usize,
    dh: usize,
    filter: ScaleFilter,
) -> R<Vec<u32>> {
    let sw = picture.width() as usize;
    let sh = picture.height() as usize;
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Err("a thumbnail carries no pixels".to_owned());
    }
    let pixels = picture.pixels();
    let count = dw
        .checked_mul(dh)
        .ok_or_else(|| "a thumbnail exceeds address space".to_owned())?;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|e| format!("cannot allocate thumbnail buffer ({dw}x{dh}): {e}"))?;
    out.resize(count, 0u32);
    match filter {
        ScaleFilter::Nearest => {
            for row in 0..dh {
                let source_y = (row * sh / dh).min(sh - 1);
                for column in 0..dw {
                    let source_x = (column * sw / dw).min(sw - 1);
                    let colour = &pixels[source_y * sw + source_x];
                    out[row * dw + column] = pack(
                        to8(f64::from(colour.r)),
                        to8(f64::from(colour.g)),
                        to8(f64::from(colour.b)),
                    );
                }
            }
        }
        ScaleFilter::Bilinear => {
            for row in 0..dh {
                let fy = ((f64::from(row as u32) + 0.5) * f64::from(sh as u32)
                    / f64::from(dh as u32)
                    - 0.5)
                    .clamp(0.0, (sh - 1) as f64);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let wy = fy - y0 as f64;
                for column in 0..dw {
                    let fx = ((f64::from(column as u32) + 0.5) * f64::from(sw as u32)
                        / f64::from(dw as u32)
                        - 0.5)
                        .clamp(0.0, (sw - 1) as f64);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(sw - 1);
                    let wx = fx - x0 as f64;
                    let top_left = &pixels[y0 * sw + x0];
                    let top_right = &pixels[y0 * sw + x1];
                    let bottom_left = &pixels[y1 * sw + x0];
                    let bottom_right = &pixels[y1 * sw + x1];
                    let mix = |a: u16, b: u16| {
                        let top = f64::from(a) * (1.0 - wx) + f64::from(b) * wx;
                        top
                    };
                    let r = mix(top_left.r, top_right.r) * (1.0 - wy)
                        + mix(bottom_left.r, bottom_right.r) * wy;
                    let g = mix(top_left.g, top_right.g) * (1.0 - wy)
                        + mix(bottom_left.g, bottom_right.g) * wy;
                    let b = mix(top_left.b, top_right.b) * (1.0 - wy)
                        + mix(bottom_left.b, bottom_right.b) * wy;
                    out[row * dw + column] = pack(to8(r), to8(g), to8(b));
                }
            }
        }
        ScaleFilter::Box => {
            for row in 0..dh {
                let y0 = f64::from(row as u32) * f64::from(sh as u32) / f64::from(dh as u32);
                let y1 = f64::from(row as u32 + 1) * f64::from(sh as u32) / f64::from(dh as u32);
                let sy0 = (y0.floor() as usize).min(sh - 1);
                let sy1 = (y1.ceil() as usize).min(sh);
                for column in 0..dw {
                    let x0 =
                        f64::from(column as u32) * f64::from(sw as u32) / f64::from(dw as u32);
                    let x1 = f64::from(column as u32 + 1) * f64::from(sw as u32)
                        / f64::from(dw as u32);
                    let sx0 = (x0.floor() as usize).min(sw - 1);
                    let sx1 = (x1.ceil() as usize).min(sw);
                    let mut sum_r = 0f64;
                    let mut sum_g = 0f64;
                    let mut sum_b = 0f64;
                    let mut weight = 0f64;
                    for sy in sy0..sy1 {
                        let wy = (y1.min((sy + 1) as f64) - y0.max(sy as f64)).max(0.0);
                        if wy <= 0.0 {
                            continue;
                        }
                        for sx in sx0..sx1 {
                            let wx = (x1.min((sx + 1) as f64) - x0.max(sx as f64)).max(0.0);
                            let covered = wx * wy;
                            if covered <= 0.0 {
                                continue;
                            }
                            let colour = &pixels[sy * sw + sx];
                            sum_r += f64::from(colour.r) * covered;
                            sum_g += f64::from(colour.g) * covered;
                            sum_b += f64::from(colour.b) * covered;
                            weight += covered;
                        }
                    }
                    let (r, g, b) = if weight > 0.0 {
                        (sum_r / weight, sum_g / weight, sum_b / weight)
                    } else {
                        let colour = &pixels
                            [(y0.floor() as usize).min(sh - 1) * sw
                                + (x0.floor() as usize).min(sw - 1)];
                        (f64::from(colour.r), f64::from(colour.g), f64::from(colour.b))
                    };
                    out[row * dw + column] = pack(to8(r), to8(g), to8(b));
                }
            }
        }
    }
    Ok(out)
}

/// Places a frame into one thumbnail cell through the chosen fit, then draws
/// the timestamp and chapter labels the request asks for.
pub(crate) fn fit_picture(
    picture: &Picture,
    cell_w: usize,
    cell_h: usize,
    fit: Fit,
    filter: ScaleFilter,
    background: u32,
) -> R<Vec<u32>> {
    let sw = picture.width() as usize;
    let sh = picture.height() as usize;
    if sw == 0 || sh == 0 {
        return Err("a decoded frame carries no pixels".to_owned());
    }
    match fit {
        Fit::Stretch => resample(picture, cell_w, cell_h, filter),
        Fit::Contain => {
            let scale = (f64::from(cell_w as u32) / f64::from(sw as u32))
                .min(f64::from(cell_h as u32) / f64::from(sh as u32));
            let dw = ((f64::from(sw as u32) * scale).round() as usize).clamp(1, cell_w);
            let dh = ((f64::from(sh as u32) * scale).round() as usize).clamp(1, cell_h);
            let small = resample(picture, dw, dh, filter)?;
            let count = cell_w
                .checked_mul(cell_h)
                .ok_or_else(|| "a thumbnail cell exceeds address space".to_owned())?;
            let mut canvas = Vec::new();
            canvas
                .try_reserve_exact(count)
                .map_err(|e| format!("cannot allocate thumbnail cell ({cell_w}x{cell_h}): {e}"))?;
            canvas.resize(count, background);
            let offset_x = (cell_w - dw) / 2;
            let offset_y = (cell_h - dh) / 2;
            for row in 0..dh {
                let start = (offset_y + row) * cell_w + offset_x;
                canvas[start..start + dw].copy_from_slice(&small[row * dw..(row + 1) * dw]);
            }
            Ok(canvas)
        }
        Fit::Crop => {
            let scale = (f64::from(cell_w as u32) / f64::from(sw as u32))
                .max(f64::from(cell_h as u32) / f64::from(sh as u32));
            let dw = ((f64::from(sw as u32) * scale).ceil() as usize).max(cell_w);
            let dh = ((f64::from(sh as u32) * scale).ceil() as usize).max(cell_h);
            let large = resample(picture, dw, dh, filter)?;
            let offset_x = (dw - cell_w) / 2;
            let offset_y = (dh - cell_h) / 2;
            let count = cell_w
                .checked_mul(cell_h)
                .ok_or_else(|| "a thumbnail cell exceeds address space".to_owned())?;
            let mut canvas = Vec::new();
            canvas
                .try_reserve_exact(count)
                .map_err(|e| format!("cannot allocate thumbnail cell ({cell_w}x{cell_h}): {e}"))?;
            canvas.resize(count, background);
            for row in 0..cell_h {
                let start = (offset_y + row) * cell_w;
                let from = (offset_y + row) * dw + offset_x;
                canvas[start..start + cell_w].copy_from_slice(&large[from..from + cell_w]);
            }
            Ok(canvas)
        }
    }
}

/// Draws one label with a dark shadow pass beneath it, so the text stays
/// readable on any thumbnail.
pub(crate) fn draw_label(
    cell: &mut [u32],
    cell_w: usize,
    cell_h: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    text: &str,
    px: i32,
    color: u32,
) {
    ui_font::draw_text(
        cell,
        cell_w as i32,
        cell_h as i32,
        x + 1,
        y + 1,
        w,
        h,
        text,
        px,
        true,
        0x00_10_10,
        0,
    );
    ui_font::draw_text(cell, cell_w as i32, cell_h as i32, x, y, w, h, text, px, true, color, 0);
}

fn render_cell(
    options: &Options,
    picture: &Picture,
    time_ms: u64,
    chapters: &[Chapter],
) -> R<Vec<u32>> {
    let cell_w = options.thumbnail_width as usize;
    let cell_h = options.thumbnail_height as usize;
    let mut cell = fit_picture(
        picture,
        cell_w,
        cell_h,
        options.fit,
        options.scale_filter,
        options.background,
    )?;
    let px = options.label_px as i32;
    if options.label_timestamp {
        let text = format_timestamp(time_ms);
        let y = (cell_h as i32 - px - 8).max(0);
        draw_label(
            &mut cell,
            cell_w,
            cell_h,
            4,
            y,
            (cell_w - 8) as i32,
            px + 8,
            &text,
            px,
            options.label_color,
        );
    }
    if options.label_chapter {
        if let Some((position, chapter)) = chapter_at(chapters, time_ms) {
            let text = if chapter.label.trim().is_empty() {
                format!("Chapter {}", position + 1)
            } else {
                chapter.label.clone()
            };
            draw_label(
                &mut cell,
                cell_w,
                cell_h,
                4,
                4,
                (cell_w - 8) as i32,
                px + 8,
                &text,
                px,
                options.label_color,
            );
        }
    }
    Ok(cell)
}

// ---------------------------------------------------------------------------
// Encoders
// ---------------------------------------------------------------------------

pub(crate) fn try_rgb_bytes(sheet_w: usize, canvas: &[u32]) -> R<Vec<u8>> {
    let rows = if sheet_w == 0 {
        0
    } else {
        canvas.len().div_ceil(sheet_w)
    };
    let cap = sheet_w
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| "RGB buffer size overflows".to_owned())?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(cap)
        .map_err(|e| format!("cannot allocate RGB buffer: {e}"))?;
    for &pixel in canvas {
        rgb.extend([(pixel >> 16) as u8, (pixel >> 8) as u8, pixel as u8]);
    }
    Ok(rgb)
}

/// Encodes a composed picture through the in-house encoder the format names.
/// The canvas holds packed red, green, and blue samples, one per pixel.
pub(crate) fn encode_canvas(
    format: Format,
    width: usize,
    height: usize,
    canvas: &[u32],
) -> R<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(format!(
            "image dimensions ({width}x{height}) must be positive"
        ));
    }
    match format {
        Format::Png => crate::snapshot_png::try_encode(width, height, canvas, &[]),
        Format::Jpeg => {
            // ITU-T T.81 (ISO/IEC 10918-1) Table B.2: SOF0 width (X) and height
            // (Y) are 16-bit unsigned integers (max u16::MAX = 65,535).
            let width_u16 = u16::try_from(width).map_err(|_| {
                format!(
                    "JPEG width ({width}) exceeds ITU-T T.81 16-bit SOF0 limit ({})",
                    u16::MAX
                )
            })?;
            let height_u16 = u16::try_from(height).map_err(|_| {
                format!(
                    "JPEG height ({height}) exceeds ITU-T T.81 16-bit SOF0 limit ({})",
                    u16::MAX
                )
            })?;
            let cap = width
                .checked_mul(height)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| "JPEG buffer size overflows".to_owned())?;
            let mut bgra = Vec::new();
            bgra.try_reserve_exact(cap)
                .map_err(|e| format!("cannot allocate JPEG buffer ({width}x{height}): {e}"))?;
            for &pixel in canvas {
                bgra.extend([pixel as u8, (pixel >> 8) as u8, (pixel >> 16) as u8, 255]);
            }
            Ok(encode_jpeg(&GrabbedFrame {
                width: u32::from(width_u16),
                height: u32::from(height_u16),
                bgra,
            }))
        }
        Format::Bmp => {
            // Microsoft BITMAPINFOHEADER biWidth/biHeight are 32-bit signed
            // integers (max i32::MAX = 2,147,483,647).
            let width_u32 = i32::try_from(width)
                .map(|v| v as u32)
                .map_err(|_| format!("BMP width ({width}) exceeds BITMAPINFOHEADER i32::MAX"))?;
            let height_u32 = i32::try_from(height)
                .map(|v| v as u32)
                .map_err(|_| format!("BMP height ({height}) exceeds BITMAPINFOHEADER i32::MAX"))?;
            let rgb = try_rgb_bytes(width, canvas)?;
            encode_bmp(
                width_u32,
                height_u32,
                &rgb,
                None,
                BitDepth::Bgr24,
                RowOrder::TopDown,
            )
        }
        Format::Webp => {
            let rgb = try_rgb_bytes(width, canvas)?;
            let argb = crate::webp::argb_pixels(&rgb, None)?;
            crate::webp::encode_lossless(&argb, width, height, false)
        }
        Format::Qoi => {
            let mut encoder =
                QoiEncoder::new(width, height, ChannelMode::Rgb, ColorSpace::Srgb);
            let row_cap = width
                .checked_mul(4)
                .ok_or_else(|| "QOI row size overflows".to_owned())?;
            let mut row = Vec::new();
            row.try_reserve_exact(row_cap)
                .map_err(|e| format!("cannot allocate QOI row buffer: {e}"))?;
            for scanline in canvas.chunks(width) {
                row.clear();
                for &pixel in scanline {
                    row.extend([
                        (pixel >> 16) as u8,
                        (pixel >> 8) as u8,
                        pixel as u8,
                        255,
                    ]);
                }
                encoder.write_row(&row)?;
            }
            Ok(encoder.finish())
        }
    }
}

/// Encodes one composed sheet through the in-house encoder the format names.
fn encode_sheet(options: &Options, sheet_w: usize, sheet_h: usize, canvas: &[u32]) -> R<Vec<u8>> {
    encode_canvas(options.format, sheet_w, sheet_h, canvas)
}

// ---------------------------------------------------------------------------
// Decoding helpers
// ---------------------------------------------------------------------------

pub(crate) fn precision_picture(frame: PrecisionFrame) -> Picture {
    match frame {
        PrecisionFrame::Yuv(picture) => picture.to_picture16(),
        PrecisionFrame::Rgb16(picture) => picture,
    }
}

/// Writes one sheet atomically through a staging sibling so partial bytes are
/// never exposed at the destination path.
fn publish(path: &Path, bytes: &[u8]) -> R<()> {
    let nonce = getrandom::u64().map_err(|e| format!("cannot generate staging name: {e}"))?;
    let staging = path.with_file_name(format!(".contact-sheet-{nonce:016x}.tmp"));
    let mut file = fs::File::create_new(&staging)
        .map_err(|e| format!("cannot create staging file {}: {e}", staging.display()))?;
    let write_result = file.write_all(bytes);
    drop(file);
    let result = write_result.and_then(|()| fs::rename(&staging, path));
    if let Err(error) = result {
        let _ = fs::remove_file(&staging);
        return Err(format!("cannot write {}: {error}", path.display()));
    }
    Ok(())
}

fn resolve_output_dir(options: &Options) -> PathBuf {
    if options.output_dir.as_os_str().is_empty() {
        options
            .source
            .parent()
            .map(|parent| parent.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."))
    } else {
        options.output_dir.clone()
    }
}

/// The file name one page carries, from the pattern with `{name}`, `{page}`,
/// `{pages}`, and `{format}` filled in. A pattern that already names an
/// extension keeps it; otherwise the format's extension is appended.
fn sheet_name(
    pattern: &str,
    source_stem: &str,
    page: usize,
    pages: usize,
    extension: &str,
) -> R<String> {
    let digits = pages.to_string().len().max(2);
    let name = pattern
        .replace("{name}", source_stem)
        .replace("{page}", &format!("{page:0digits$}"))
        .replace("{pages}", &pages.to_string())
        .replace("{format}", extension)
        .replace(['/', '\\'], "_");
    let name = name.trim().to_string();
    if name.is_empty() {
        return Err(format!("{OPERATION}: the name pattern produces an empty name"));
    }
    if Path::new(&name)
        .extension()
        .is_some_and(|extension| !extension.is_empty())
    {
        Ok(name)
    } else {
        Ok(format!("{name}.{extension}"))
    }
}

/// One page of the sheet set: the frames it holds and the bytes it encodes to.
struct PageJob {
    page: usize,
    frames: Vec<u64>,
}

struct PageOut {
    page: usize,
    bytes: Vec<u8>,
}

fn render_page(
    options: &Options,
    header: &PrecisionHeader,
    job: &PageJob,
    chapters: &[Chapter],
    sheet_w: usize,
    sheet_h: usize,
) -> R<PageOut> {
    let mut reader = PrecisionVideoReader::open(&options.source, 2)
        .map_err(|e| format!("{OPERATION}: page {} reader: {e}", job.page + 1))?;
    let mut canvas = vec![options.background; sheet_w * sheet_h];
    for (slot, &frame) in job.frames.iter().enumerate() {
        let row = slot / options.columns as usize;
        let column = slot % options.columns as usize;
        let picture = precision_picture(
            reader
                .load_frame(frame as usize)
                .map_err(|e| format!("{OPERATION}: page {} frame {frame}: {e}", job.page + 1))?,
        );
        let cell = render_cell(options, &picture, frame_time_ms(header, frame), chapters)
            .map_err(|e| format!("{OPERATION}: page {} frame {frame}: {e}", job.page + 1))?;
        let cell_w = options.thumbnail_width as usize;
        let cell_h = options.thumbnail_height as usize;
        let step_x = u64::from(options.thumbnail_width) + u64::from(options.spacing);
        let step_y = u64::from(options.thumbnail_height) + u64::from(options.spacing);
        let margin = u64::from(options.margin);
        let x = (margin + column as u64 * step_x) as usize;
        let y = (margin + row as u64 * step_y) as usize;
        for cell_row in 0..cell_h {
            let start = (y + cell_row) * sheet_w + x;
            canvas[start..start + cell_w].copy_from_slice(
                &cell[cell_row * cell_w..(cell_row + 1) * cell_w],
            );
        }
    }
    let bytes = encode_sheet(options, sheet_w, sheet_h, &canvas)?;
    Ok(PageOut {
        page: job.page,
        bytes,
    })
}

/// Peak host memory held by one concurrently executing page worker:
/// sheet RGBA canvas, encoded sheet buffer, thumbnail cell, and the
/// worker's two-frame `PrecisionVideoReader` working set.
fn worker_slot_bytes(
    header: &PrecisionHeader,
    sheet_w: usize,
    sheet_h: usize,
    thumb_w: u32,
    thumb_h: u32,
) -> u64 {
    let canvas_bytes = (sheet_w as u64)
        .saturating_mul(sheet_h as u64)
        .saturating_mul(4);
    let source_pixels = (header.width.max(1) as u64)
        .saturating_mul(header.height.max(1) as u64);
    let cell_bytes = (thumb_w as u64)
        .saturating_mul(thumb_h as u64)
        .saturating_mul(4);
    canvas_bytes
        .saturating_mul(2)
        .saturating_add(source_pixels.saturating_mul(24))
        .saturating_add(cell_bytes)
        .max(1)
}

struct WorkerPlan {
    _lease: HostMemoryLease,
    #[allow(dead_code)]
    granted_bytes: u64,
    #[allow(dead_code)]
    slot_bytes: u64,
    workers: usize,
    scheduled_workers: usize,
}

/// Resolves page rendering concurrency against both the caller's `workers`
/// setting and the active host memory budget so active threads and reserved
/// worker slots stay aligned.
fn plan_worker_batch(
    topology: &compute::ComputeTopology,
    requested_workers: u32,
    pages: usize,
    slot: u64,
) -> R<WorkerPlan> {
    let pages = pages.max(1);
    let slot = slot.max(1);
    let desired = topology
        .resolve_workers(requested_workers as usize, pages)
        .max(1);
    let preferred = slot.saturating_mul(desired as u64);
    let (lease, granted) = reserve_host_chunk(preferred, slot, slot, 0)
        .map_err(|e| format!("{OPERATION}: {e}"))?;
    let workers = ((granted / slot) as usize).clamp(1, desired).min(pages).max(1);
    // Keep auto cooperative budgeting (0) only when neither the caller nor the
    // memory grant tightened the worker count below the topology target.
    let scheduled_workers = if requested_workers == 0 && workers == desired {
        0
    } else {
        workers
    };
    Ok(WorkerPlan {
        _lease: lease,
        granted_bytes: granted,
        slot_bytes: slot,
        workers,
        scheduled_workers,
    })
}

/// Runs page jobs in batches bounded by `workers` so live readers, canvases,
/// and encoded sheet buffers never exceed the reserved host memory lease.
fn execute_page_batches<T, O, F, C>(
    topology: &compute::ComputeTopology,
    workers: usize,
    scheduled_workers: usize,
    jobs: &[T],
    render: F,
    mut on_result: C,
) -> R<usize>
where
    T: Sync,
    O: Send,
    F: Fn(&T) -> R<O> + Sync,
    C: FnMut(O) -> R<()>,
{
    let batch_size = workers.max(1);
    let mut max_threads = 0usize;
    for batch in jobs.chunks(batch_size) {
        let batch_requested = if scheduled_workers == 0 {
            0
        } else {
            scheduled_workers.min(batch.len()).max(1)
        };
        let (results, receipt) = compute::parallel_map_scheduled(
            topology,
            OPERATION,
            batch_requested,
            batch,
            &render,
        );
        max_threads = max_threads.max(receipt.threads);
        for result in results {
            on_result(result?)?;
        }
    }
    Ok(max_threads.max(1))
}

/// Runs the whole export: sample, compose, encode, and publish every page.
fn export(request: &Value) -> R<Value> {
    let started = Instant::now();
    let mut options = parse_options(request)?;
    let source = options.source.clone();
    let file_len = fs::metadata(&source)
        .map_err(|e| format!("{OPERATION}: cannot stat {}: {e}", source.display()))?
        .len();
    let _file_lease = reserve_host_memory(file_len, 0)
        .map_err(|e| format!("{OPERATION}: {e}"))?;
    let header = probe_precision_header(&source)
        .map_err(|e| format!("{OPERATION}: {e}"))?;
    if header.frame_count == 0 {
        return Err(format!("{OPERATION}: {} carries no frames", source.display()));
    }
    let reader_peak = (header.width.max(1) as u64)
        .saturating_mul(header.height.max(1) as u64)
        .saturating_mul(16)
        .saturating_add(file_len / 8)
        .saturating_add(1 << 20);
    let reader_lease = reserve_host_memory(reader_peak, 0)
        .map_err(|e| format!("{OPERATION}: reader: {e}"))?;

    if options.thumbnail_height == 0 {
        options.thumbnail_height = ((u64::from(options.thumbnail_width)
            * u64::try_from(header.height).unwrap_or(1))
            / u64::try_from(header.width).unwrap_or(1))
            .max(1) as u32;
    }

    let (first, last, start_ms, end_ms) = resolve_range(&options, &header)?;
    let frames = match options.sampling {
        Sampling::Interval => {
            interval_frames(&header, first, last, start_ms, end_ms, options.interval_ms)?
        }
        Sampling::Count => count_frames(first, last, options.frame_count),
        Sampling::Scene => scene_frames(&options, &header, first, last)?,
        Sampling::Chapter => chapter_frames(&options, &header, first, last)?,
    };

    let chapters = if options.label_chapter || options.sampling == Sampling::Chapter {
        let chapters = read_chapters(&source)
            .map_err(|e| format!("{OPERATION}: chapters: {e}"))?;
        if chapters.is_empty() {
            return Err(format!("{OPERATION}: the source carries no chapters"));
        }
        chapters
    } else {
        Vec::new()
    };

    // Release the sampling-phase reader lease before reserving the rendering
    // worker batch so sampling and rendering readers are not double-counted.
    drop(reader_lease);

    let per_page = options.rows as usize * options.columns as usize;
    let pages = frames.len().div_ceil(per_page);
    let sheet_w = (u64::from(options.margin) * 2
        + u64::from(options.columns) * u64::from(options.thumbnail_width)
        + u64::from(options.columns - 1) * u64::from(options.spacing))
        as usize;
    let sheet_h = (u64::from(options.margin) * 2
        + u64::from(options.rows) * u64::from(options.thumbnail_height)
        + u64::from(options.rows - 1) * u64::from(options.spacing))
        as usize;
    if sheet_w > u32::MAX as usize || sheet_h > u32::MAX as usize {
        return Err(format!("{OPERATION}: the sheet is too large to encode"));
    }

    let stem = source
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "source".to_string());
    let extension = options.format.extension();
    let mut names = Vec::with_capacity(pages);
    for page in 0..pages {
        names.push(sheet_name(
            &options.name_pattern,
            &stem,
            page + 1,
            pages,
            extension,
        )?);
    }

    let topology = active_topology(crate::overrides::accelerators_enabled());
    let slot = worker_slot_bytes(
        &header,
        sheet_w,
        sheet_h,
        options.thumbnail_width,
        options.thumbnail_height,
    );
    let plan = plan_worker_batch(&topology, options.workers, pages, slot)?;

    let directory = resolve_output_dir(&options);
    fs::create_dir_all(&directory)
        .map_err(|e| format!("{OPERATION}: cannot create {}: {e}", directory.display()))?;

    let jobs: Vec<PageJob> = frames
        .chunks(per_page)
        .enumerate()
        .map(|(page, chunk)| PageJob {
            page,
            frames: chunk.to_vec(),
        })
        .collect();

    let mut files = Vec::with_capacity(pages);
    let mut bytes = 0u64;
    let threads = execute_page_batches(
        &topology,
        plan.workers,
        plan.scheduled_workers,
        &jobs,
        |job| render_page(&options, &header, job, &chapters, sheet_w, sheet_h),
        |page| {
            let name = names[page.page].clone();
            let path = directory.join(&name);
            publish(&path, &page.bytes)?;
            bytes += page.bytes.len() as u64;
            files.push(name);
            Ok(())
        },
    )?;

    let elapsed_ms = started.elapsed().as_millis() as u64;
    Ok(json!({
        "operation": OPERATION,
        "action": "export",
        "source": source.display().to_string(),
        "output_dir": directory.display().to_string(),
        "sampling": options.sampling.name(),
        "interval_ms": if options.sampling == Sampling::Interval { Value::from(options.interval_ms) } else { Value::Null },
        "frame_count": if options.sampling == Sampling::Count { Value::from(options.frame_count) } else { Value::Null },
        "sampled_frames": frames.len(),
        "chapters": chapters.len(),
        "sheets": pages,
        "rows": options.rows,
        "columns": options.columns,
        "sheet_width": sheet_w,
        "sheet_height": sheet_h,
        "thumbnail_width": options.thumbnail_width,
        "thumbnail_height": options.thumbnail_height,
        "scale_filter": options.scale_filter.name(),
        "fit": options.fit.name(),
        "format": extension,
        "workers": plan.workers,
        "threads": threads,
        "bytes": bytes,
        "elapsed_ms": elapsed_ms,
        "files": files,
    }))
}

/// The operation entry the CLI, RPC, and GUI all dispatch through.
pub fn operation(request: &Value) -> R<Value> {
    let action = field_text(request, "action", "export");
    match action.as_str() {
        "export" => export(request),
        other => Err(format!(
            "{OPERATION}: unknown action '{other}' (expected export)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_names_round_trip() {
        for name in ["interval", "count", "scene", "chapter"] {
            assert_eq!(Sampling::parse(name).unwrap().name(), name);
        }
        assert!(Sampling::parse("slideshow").is_err());
    }

    #[test]
    fn formats_carry_their_extensions() {
        assert_eq!(Format::parse("png").unwrap().extension(), "png");
        assert_eq!(Format::parse("jpeg").unwrap().extension(), "jpg");
        assert_eq!(Format::parse("jpg").unwrap().extension(), "jpg");
        assert_eq!(Format::parse("bmp").unwrap().extension(), "bmp");
        assert_eq!(Format::parse("webp").unwrap().extension(), "webp");
        assert_eq!(Format::parse("qoi").unwrap().extension(), "qoi");
        assert!(Format::parse("tiff").is_err());
    }

    #[test]
    fn timestamps_format_as_clock_time() {
        assert_eq!(format_timestamp(0), "00:00:00.000");
        assert_eq!(format_timestamp(3_723_456), "01:02:03.456");
    }

    #[test]
    fn colours_parse_from_hex() {
        let request = json!({"background": "#102030", "label_color": "ffffff"});
        assert_eq!(field_color(&request, "background", 0).unwrap(), 0x10_20_30);
        assert_eq!(field_color(&request, "label_color", 0).unwrap(), 0xff_ff_ff);
        assert_eq!(field_color(&json!({}), "background", 7).unwrap(), 7);
        assert!(field_color(&json!({"background": "#12345"}), "background", 0).is_err());
    }

    #[test]
    fn sheet_names_fill_placeholders_and_keep_a_named_extension() {
        let name = sheet_name("{name}_sheet_{page}", "movie", 2, 10, "png").unwrap();
        assert_eq!(name, "movie_sheet_02.png");
        let kept = sheet_name("review_{page}.jpg", "movie", 1, 3, "png").unwrap();
        assert_eq!(kept, "review_01.jpg");
        let formatted = sheet_name("{name}_{page}_{pages}_{format}", "movie", 1, 3, "webp").unwrap();
        assert_eq!(formatted, "movie_01_3_webp.webp");
    }

    #[test]
    fn count_sampling_spreads_evenly_and_deduplicates() {
        let frames = count_frames(0, 99, 4);
        assert_eq!(frames, vec![0, 33, 66, 99]);
        assert_eq!(count_frames(0, 99, 1), vec![49]);
        assert_eq!(count_frames(5, 5, 3), vec![5]);
    }

    #[test]
    fn frame_times_follow_the_frame_rate() {
        let header = PrecisionHeader {
            width: 4,
            height: 2,
            fps: (24, 1),
            frame_count: 100,
            bit_depth: 8,
            chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
            has_alpha: false,
            color: disc_library::time_remap::ColorMetadata::default(),
            color_explicit: false,
            icc_profile: None,
            is_native_yuv: false,
            audio_tracks: 0,
            audio_track_estimated_bytes: Vec::new(),
            audio_track_compressed_bytes: Vec::new(),
            audio_track_decode_peak_bytes: Vec::new(),
            estimated_audio_bytes: 0,
            supports_streaming: true,
            presentation_ns: None,
        };
        assert_eq!(frame_time_ms(&header, 0), 0);
        assert_eq!(frame_time_ms(&header, 24), 1000);
        assert_eq!(frame_at_time(&header, 1000), 24);
        assert_eq!(frame_at_time(&header, 99_999_999), 99);
        assert_eq!(frame_duration_ms(&header), 42);
    }

    #[test]
    fn workers_setting_controls_actual_concurrency_and_aligns_memory_accounting() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let saved = crate::memory_budget::shared_config();
        struct Restore(crate::memory_budget::BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);

        let topology = compute::ComputeTopology::discover_with_memory(
            32 << 30,
            None,
            crate::media_pipeline::types::MemoryPolicy::Standard,
            false,
        );
        let jobs: Vec<usize> = (0..12).collect();
        let slot = 4 * 1024 * 1024u64;

        // 1. workers=1 reserves one slot, runs on one thread, and never executes
        //    more than one job concurrently.
        let plan_one = plan_worker_batch(&topology, 1, jobs.len(), slot).unwrap();
        assert_eq!(plan_one.workers, 1);
        assert_eq!(plan_one.scheduled_workers, 1);
        assert_eq!(plan_one.granted_bytes, slot);

        let in_flight = AtomicUsize::new(0);
        let max_concurrent = AtomicUsize::new(0);
        let mut collected = Vec::new();
        let threads_one = execute_page_batches(
            &topology,
            plan_one.workers,
            plan_one.scheduled_workers,
            &jobs,
            |&job| {
                let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                max_concurrent.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(2));
                in_flight.fetch_sub(1, Ordering::SeqCst);
                Ok(job)
            },
            |out| {
                collected.push(out);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(threads_one, 1);
        assert_eq!(max_concurrent.load(Ordering::SeqCst), 1);
        assert_eq!(collected, jobs);
        drop(plan_one);

        // 2. workers=2 reserves two slots (on multicore hosts), caps live
        //    concurrency at 2, and preserves deterministic output order.
        let expected_two = topology.resolve_workers(2, jobs.len()).max(1);
        let plan_two = plan_worker_batch(&topology, 2, jobs.len(), slot).unwrap();
        assert_eq!(plan_two.workers, expected_two);
        assert_eq!(plan_two.scheduled_workers, expected_two);
        assert_eq!(plan_two.granted_bytes, slot * expected_two as u64);

        let in_flight = AtomicUsize::new(0);
        let max_concurrent = AtomicUsize::new(0);
        let mut collected_two = Vec::new();
        let threads_two = execute_page_batches(
            &topology,
            plan_two.workers,
            plan_two.scheduled_workers,
            &jobs,
            |&job| {
                let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                max_concurrent.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(2));
                in_flight.fetch_sub(1, Ordering::SeqCst);
                Ok(job)
            },
            |out| {
                collected_two.push(out);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(threads_two, expected_two);
        assert!(max_concurrent.load(Ordering::SeqCst) <= expected_two);
        assert_eq!(collected_two, jobs);
        drop(plan_two);

        // 3. When the memory budget only grants one worker slot, both the
        //    planned worker count and the scheduled concurrency clamp to 1 even
        //    if the caller asked for 4 workers.
        let tight_slot = 8 * 1024 * 1024u64;
        let baseline = crate::memory_budget::apply_shared_config(saved);
        let resident = baseline
            .resident_system
            .saturating_add(baseline.resident_accelerator);
        let _ = crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(
                resident.saturating_add(tight_slot + tight_slot / 2),
            ),
            reserve: Some(0),
        });
        let plan_clamped = plan_worker_batch(&topology, 4, jobs.len(), tight_slot).unwrap();
        assert_eq!(plan_clamped.workers, 1);
        assert_eq!(plan_clamped.scheduled_workers, 1);
        assert_eq!(plan_clamped.granted_bytes, tight_slot);

        let in_flight = AtomicUsize::new(0);
        let max_concurrent = AtomicUsize::new(0);
        let threads_clamped = execute_page_batches(
            &topology,
            plan_clamped.workers,
            plan_clamped.scheduled_workers,
            &jobs,
            |&job| {
                let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                max_concurrent.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(1));
                in_flight.fetch_sub(1, Ordering::SeqCst);
                Ok(job)
            },
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(threads_clamped, 1);
        assert_eq!(max_concurrent.load(Ordering::SeqCst), 1);
    }
}