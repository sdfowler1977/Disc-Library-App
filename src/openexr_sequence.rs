//! OpenEXR image-sequence export.
//!
//! Writes one OpenEXR file for every selected image in a timeline or a source,
//! in the single-part scanline version 2.0 layout: a magic number and a version
//! field, an alphabetically sorted chain of eight typed attributes, a chunk
//! offset table, and one chunk per block of scan lines. Picture samples are
//! taken from the sixteen-bit media pipeline and mapped linearly onto the unit
//! interval of a channel, so a black picture writes zero and a white picture
//! writes one. Compression, sample precision, the channel set, the frame range,
//! the output naming and the timeline reel mapping are all runtime
//! configurable. Frames are selected and encoded in budget-checked streaming
//! batches across CPU cores. A probe action reads an OpenEXR file back, reports
//! every fact its header carries and decodes the picture it holds.

mod container;
mod deflate;

use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::footage::{
    probe_precision_header, PrecisionFrame, PrecisionHeader, PrecisionVideoReader,
};
use crate::media_pipeline::{active_topology, compute};
use crate::memory_budget::{reserve_host_chunk, reserve_host_memory, HostMemoryLease};
use crate::time_remap::{Colour, Picture};
use crate::timeline_edl::{Rational, TrackKind};

use container::{Channel, Image};

type R<T> = Result<T, String>;

/// The operation this module handles.
pub const OPERATION: &str = "openexr_sequence_export";

/// The name used when a source carries no stem of its own.
const SEQUENCE_NAME: &str = "sequence";
/// The default output naming pattern.
const NAME_PATTERN: &str = "{name}_{frame}.exr";
/// The default number of digits in a frame number.
const FRAME_DIGITS: u32 = 4;
/// The number of pictures held in flight while encoding.
const CACHE_FRAMES: usize = 4;
/// The head room allowed for a file header and offset table.
const HEADER_HEAD_ROOM: u64 = 4096;

/// The channel sets a picture can carry, in the order the panel offers them.
pub const CHANNEL_SETS: [&str; 2] = ["rgb", "rgba"];

/// The largest sample the media pipeline produces.
const SAMPLE_SCALE: f32 = 65535.0;

// ---------------------------------------------------------------------------
// Field readers
// ---------------------------------------------------------------------------

fn field_text(input: &Value, key: &str, default: &str) -> String {
    match input.get(key) {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Number(value)) => value.to_string(),
        _ => default.to_string(),
    }
}

fn field_uint(input: &Value, key: &str, default: u32) -> R<u32> {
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
        Some(Value::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a number")),
    }
}

/// Reads a choice as a string, accepting a bare number for the settings and
/// CLI paths that carry choice values as numbers.
fn field_choice(input: &Value, key: &str, names: &[&str], default: &str) -> R<String> {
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

/// Reads a choice whose legal names are held beside their codes.
fn field_code(input: &Value, key: &str, names: &[(&str, u8)], default: u8) -> R<u8> {
    let wanted = field_choice(
        input,
        key,
        &names.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
        names
            .iter()
            .find(|(_, code)| *code == default)
            .map(|(name, _)| *name)
            .unwrap_or_default(),
    )?;
    names
        .iter()
        .find(|(name, _)| *name == wanted)
        .map(|(_, code)| *code)
        .ok_or_else(|| format!("The {key} must be one of the known names"))
}

/// Parses reel sources from a JSON object (`{"REEL": "/path"}`), an array of
/// `{"reel": "REEL", "path": "/path"}` rows, or a JSON string encoding either.
fn parse_reel_sources_value(value: &Value) -> R<BTreeMap<String, PathBuf>> {
    match value {
        Value::Null => Ok(BTreeMap::new()),
        Value::String(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(BTreeMap::new());
            }
            let parsed: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("sources must be valid JSON object or array: {e}"))?;
            if parsed.is_string() {
                return Err("sources must be a JSON object or array of {reel, path}".into());
            }
            parse_reel_sources_value(&parsed)
        }
        Value::Object(map) => {
            let mut reels = BTreeMap::new();
            for (name, path_val) in map {
                let reel = name.trim();
                if reel.is_empty() {
                    return Err("sources contains an empty reel name".into());
                }
                let path = path_val
                    .as_str()
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .ok_or_else(|| format!("the reel {reel} must name a non-empty path"))?;
                reels.insert(reel.to_string(), PathBuf::from(path));
            }
            Ok(reels)
        }
        Value::Array(rows) => {
            let mut reels = BTreeMap::new();
            for (index, row) in rows.iter().enumerate() {
                let obj = row
                    .as_object()
                    .ok_or_else(|| format!("sources[{index}] must be an object with reel and path"))?;
                let reel = obj
                    .get("reel")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| format!("sources[{index}] must carry a non-empty reel name"))?;
                let path = obj
                    .get("path")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| format!("sources[{index}] must carry a non-empty path"))?;
                reels.insert(reel.to_string(), PathBuf::from(path));
            }
            Ok(reels)
        }
        _ => {
            Err("sources must be an object mapping reel names to paths, or an array of {reel, path}".into())
        }
    }
}

fn reel_map(input: &Value) -> R<BTreeMap<String, PathBuf>> {
    match input.get("sources") {
        None | Some(Value::Null) => Ok(BTreeMap::new()),
        Some(value) => parse_reel_sources_value(value),
    }
}

// ---------------------------------------------------------------------------
// Export settings
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Options {
    compression: u8,
    pixel_type: u8,
    /// Whether the picture carries an alpha channel.
    alpha: bool,
    name_pattern: String,
    frame_digits: u32,
    first_frame: u32,
    frame_count: u32,
    frame_step: u32,
    output_dir: PathBuf,
    cache_frames: usize,
}

fn options(request: &Value) -> R<Options> {
    let compression =
        field_code(request, "compression", &container::COMPRESSIONS, container::COMPRESSION_ZIP)?;
    let pixel_type =
        field_code(request, "pixel_type", &container::PIXEL_TYPES, container::PIXEL_FLOAT)?;
    let alpha = field_choice(request, "channels", &CHANNEL_SETS, "rgb")? == "rgba";
    let name_pattern = field_text(request, "name_pattern", NAME_PATTERN);
    if name_pattern.trim().is_empty() {
        return Err("the name pattern must not be empty".into());
    }
    let frame_digits = field_uint(request, "frame_digits", FRAME_DIGITS)?.clamp(1, 12);
    let first_frame = field_uint(request, "first_frame", 0)?;
    let frame_count = field_uint(request, "frame_count", 0)?;
    let frame_step = field_uint(request, "frame_step", 1)?;
    if frame_step == 0 {
        return Err(format!("{OPERATION}: frame_step must be at least 1"));
    }
    let output_dir = PathBuf::from(field_text(request, "output_dir", ""));
    let cache_frames = field_uint(request, "cache_frames", CACHE_FRAMES as u32)?.max(2) as usize;
    Ok(Options {
        compression,
        pixel_type,
        alpha,
        name_pattern,
        frame_digits,
        first_frame,
        frame_count,
        frame_step,
        output_dir,
        cache_frames,
    })
}

fn compression_name(compression: u8) -> &'static str {
    container::COMPRESSIONS
        .iter()
        .find(|(_, value)| *value == compression)
        .map(|(name, _)| *name)
        .unwrap_or("none")
}

fn pixel_type_name(pixel_type: u8) -> &'static str {
    container::PIXEL_TYPES
        .iter()
        .find(|(_, value)| *value == pixel_type)
        .map(|(name, _)| *name)
        .unwrap_or("float")
}

fn line_order_name(line_order: u8) -> &'static str {
    match line_order {
        0 => "increasing_y",
        1 => "decreasing_y",
        2 => "random_y",
        _ => "unknown",
    }
}

// ---------------------------------------------------------------------------
// Memory budget helpers
// ---------------------------------------------------------------------------

fn bytes(value: u128) -> R<u64> {
    u64::try_from(value).map_err(|_| format!("{OPERATION}: working size overflow"))
}

/// Estimates the peak host memory held by a `PrecisionVideoReader`.
fn reader_peak(header: &PrecisionHeader, source_len: u64) -> R<u64> {
    let pixels = header.width as u128 * header.height as u128;
    let count = header.frame_count as u128;
    let frame = pixels * 8 + std::mem::size_of::<PrecisionFrame>() as u128;
    let decoder = 3 * frame;
    if header.supports_streaming {
        bytes(decoder + count * 160 + 2 * frame)
    } else {
        let audio = u128::from(header.estimated_audio_bytes);
        bytes(
            decoder
                + frame
                + audio
                + count * std::mem::size_of::<PrecisionFrame>() as u128
                + u128::from(source_len),
        )
    }
}

/// Estimates the size of one encoded OpenEXR picture.
fn encoded_frame_bytes(width: usize, height: usize, options: &Options) -> R<u64> {
    let channels = if options.alpha { 4 } else { 3 };
    let sample = match options.pixel_type {
        container::PIXEL_HALF => 2,
        _ => 4,
    };
    let samples = width
        .checked_mul(height)
        .and_then(|value| value.checked_mul(channels))
        .and_then(|value| value.checked_mul(sample))
        .ok_or("working size overflow")?;
    bytes(samples as u128 + u128::from(HEADER_HEAD_ROOM))
}

fn reserve_file_list(planned: &[(usize, PathBuf)]) -> R<HostMemoryLease> {
    let total: u64 = planned
        .iter()
        .map(|(_, path)| path.as_os_str().len() as u64 + 64)
        .sum();
    reserve_host_memory(total, 0).map_err(|e| format!("{OPERATION}: file list: {e}"))
}

// ---------------------------------------------------------------------------
// Output naming and publication
// ---------------------------------------------------------------------------

fn output_name(pattern: &str, digits: u32, name: &str, frame: u32, source_frame: u32) -> String {
    let width = digits as usize;
    let pad = |value: u32| format!("{value:0width$}", width = width);
    pattern
        .replace("{name}", name)
        .replace("{frame}", &pad(frame))
        .replace("{source_frame}", &pad(source_frame))
}

fn validate_output_filename(name: &str) -> R<()> {
    if name.trim().is_empty() || name == "." || name == ".." {
        return Err(format!(
            "{OPERATION}: name_pattern produced an invalid filename '{name}'"
        ));
    }
    if name
        .chars()
        .any(|c| c.is_control() || r#"\/:*?"<>|"#.contains(c))
    {
        return Err(format!(
            "{OPERATION}: name_pattern must produce a filename without path separators or invalid characters ('{name}')"
        ));
    }
    Ok(())
}

/// Computes the exact `(source_frame, output_path)` plan, refusing out-of-range
/// `first_frame` and multi-frame filename collisions before any directory or
/// file is created.
fn plan_outputs(
    sequence_name: &str,
    available: usize,
    options: &Options,
    directory: &Path,
) -> R<Vec<(usize, PathBuf)>> {
    if available == 0 {
        return Err("the source carries no pictures".into());
    }
    let first = options.first_frame as usize;
    if first >= available {
        return Err(format!(
            "{OPERATION}: first_frame {first} is out of range for {available} available frames"
        ));
    }
    let step = options.frame_step as usize;
    if step == 0 {
        return Err(format!("{OPERATION}: frame_step must be at least 1"));
    }
    let max_by_step = (available - first).div_ceil(step);
    let take = if options.frame_count == 0 {
        max_by_step
    } else {
        (options.frame_count as usize).min(max_by_step)
    };
    if take == 0 {
        return Err(format!(
            "{OPERATION}: the frame range starting at {first} of {available} pictures takes none"
        ));
    }
    let mut planned = Vec::with_capacity(take);
    let mut seen: HashSet<String> = HashSet::with_capacity(take);
    for step_idx in 0..take {
        let source_frame = first
            .checked_add(
                step_idx
                    .checked_mul(step)
                    .ok_or("frame index overflow")?,
            )
            .ok_or("frame index overflow")?;
        if source_frame >= available {
            break;
        }
        let expanded = output_name(
            &options.name_pattern,
            options.frame_digits,
            sequence_name,
            step_idx as u32,
            source_frame as u32,
        );
        validate_output_filename(&expanded)?;
        #[cfg(windows)]
        let key = expanded.to_ascii_lowercase();
        #[cfg(not(windows))]
        let key = expanded.clone();
        if !seen.insert(key) {
            return Err(format!(
                "{OPERATION}: output filename collision: multiple frames map to '{expanded}' (include {{frame}} or {{source_frame}} in name_pattern)"
            ));
        }
        planned.push((source_frame, directory.join(expanded)));
    }
    if planned.is_empty() {
        return Err("the frame range takes no pictures".into());
    }
    Ok(planned)
}

fn source_directory(request: &Value) -> Option<PathBuf> {
    let source = field_text(request, "source", "");
    if !source.trim().is_empty() {
        let path = Path::new(&source);
        if path.is_file() {
            return path.parent().map(|value| value.to_path_buf());
        }
        if path.is_dir() {
            return Some(path.to_path_buf());
        }
    }
    let text_file = field_text(request, "text_file", "");
    if !text_file.trim().is_empty() {
        let path = Path::new(&text_file);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                return Some(parent.to_path_buf());
            }
        }
    }
    None
}

fn resolve_output_dir(request: &Value, options: &Options) -> PathBuf {
    if options.output_dir.as_os_str().is_empty() {
        source_directory(request).unwrap_or_else(|| PathBuf::from("."))
    } else {
        options.output_dir.clone()
    }
}

/// Writes an OpenEXR file atomically through a staging sibling so partial bytes
/// are never exposed at the destination path.
fn publish(path: &Path, bytes: &[u8]) -> R<()> {
    let nonce = getrandom::u64().map_err(|e| format!("cannot generate staging name: {e}"))?;
    let staging = path.with_file_name(format!(".openexr-{nonce:016x}.tmp"));
    let mut file = fs::File::create_new(&staging)
        .map_err(|e| format!("cannot create staging file {}: {e}", staging.display()))?;
    let write_res = file.write_all(bytes);
    drop(file);
    let res = write_res.and_then(|()| fs::rename(&staging, path));
    if let Err(err) = res {
        let _ = fs::remove_file(&staging);
        return Err(format!("cannot write {}: {err}", path.display()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Picture decoding helpers
// ---------------------------------------------------------------------------

fn precision_picture(frame: PrecisionFrame) -> Picture {
    match frame {
        PrecisionFrame::Yuv(picture) => picture.to_picture16(),
        PrecisionFrame::Rgb16(picture) => picture,
    }
}

fn still_picture(path: &Path) -> R<Picture> {
    let file_len = fs::metadata(path)
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .len();
    let _file_lease = reserve_host_memory(file_len, 0)
        .map_err(|e| format!("{OPERATION}: still source {}: {e}", path.display()))?;
    let data = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let scene = if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        crate::photo_slideshow::jpeg::decode(&data)?
    } else {
        crate::output_projector::still_picture(path, &data)?
    };
    let samples = scene.samples();
    let width = scene.width();
    let height = scene.height();
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("picture dimensions overflow")?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("cannot allocate picture pixels: {e}"))?;
    let mut alpha = Vec::new();
    alpha
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("cannot allocate picture alpha: {e}"))?;
    for chunk in samples.chunks_exact(4) {
        pixels.push(Colour::new(chunk[0], chunk[1], chunk[2]));
        alpha.push(chunk[3]);
    }
    Picture::with_alpha(width, height, pixels, Some(alpha)).map_err(|e| e.to_string())
}

fn is_still_image_path(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| {
                matches!(
                    e.to_ascii_lowercase().as_str(),
                    "png" | "jpg" | "jpeg" | "bmp" | "ppm"
                )
            })
}

fn list_folder_stills(folder: &Path) -> R<Vec<PathBuf>> {
    let entries =
        fs::read_dir(folder).map_err(|e| format!("cannot read {}: {e}", folder.display()))?;
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| is_still_image_path(path))
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Err(format!(
            "the folder {} holds no still images",
            folder.display()
        ));
    }
    Ok(paths)
}

fn resize_if_needed(picture: Picture, width: u32, height: u32) -> Picture {
    let source_width = picture.width();
    let source_height = picture.height();
    if source_width == width && source_height == height {
        return picture;
    }
    let pixels = picture.pixels();
    let source_alpha = picture.alpha();
    let total = (width as usize) * (height as usize);
    let mut resized = Vec::with_capacity(total);
    let mut resized_alpha = source_alpha.map(|_| Vec::with_capacity(total));
    for y in 0..height {
        let source_y = (u64::from(y) * u64::from(source_height)) / u64::from(height);
        for x in 0..width {
            let source_x = (u64::from(x) * u64::from(source_width)) / u64::from(width);
            let idx = (source_y * u64::from(source_width) + source_x) as usize;
            resized.push(pixels[idx]);
            if let (Some(src_plane), Some(dst_plane)) = (source_alpha, resized_alpha.as_mut()) {
                dst_plane.push(src_plane[idx]);
            }
        }
    }
    Picture::with_alpha(width, height, resized, resized_alpha).unwrap_or(picture)
}

/// Converts a timeline timecode to a frame index at the given rate.
fn position(time: Rational, rate: u32, den: u32) -> R<usize> {
    if time.is_negative() || rate == 0 || den == 0 {
        return Err("an invalid media time".into());
    }
    let numerator = i128::from(time.num())
        .checked_mul(i128::from(rate))
        .ok_or("media time overflow")?;
    let denominator = i128::from(time.den())
        .checked_mul(i128::from(den))
        .ok_or("media time overflow")?;
    usize::try_from(numerator / denominator).map_err(|_| "media time overflow".into())
}

fn edit_decision_list(request: &Value) -> R<String> {
    let direct = field_text(request, "text", "");
    if !direct.trim().is_empty() {
        return Ok(direct);
    }
    let path = field_text(request, "text_file", "");
    if path.trim().is_empty() {
        return Ok(String::new());
    }
    fs::read_to_string(&path).map_err(|e| format!("cannot read {path}: {e}"))
}

fn is_timeline_request(request: &Value) -> bool {
    !field_text(request, "text", "").trim().is_empty()
        || !field_text(request, "text_file", "").trim().is_empty()
}

// ---------------------------------------------------------------------------
// The OpenEXR picture
// ---------------------------------------------------------------------------

/// The channel names an OpenEXR picture carries, in the alphabetical order the
/// format requires.
fn channel_names(options: &Options) -> Vec<&'static str> {
    if options.alpha {
        vec!["A", "B", "G", "R"]
    } else {
        vec!["B", "G", "R"]
    }
}

/// Lays a media pipeline picture out for OpenEXR encoding: pixel-interleaved in
/// the alphabetical channel order the container packs planar per scan line,
/// samples normalised onto the unit interval of a channel.
fn encode_picture(picture: &Picture, options: &Options) -> R<Vec<u8>> {
    let names = channel_names(options);
    let width = picture.width();
    let height = picture.height();
    if width == 0 || height == 0 {
        return Err("the picture carries no pixels".into());
    }
    let count = names.len();
    let channels: Vec<Channel> = names
        .iter()
        .map(|name| Channel {
            name: (*name).to_owned(),
            pixel_type: options.pixel_type,
        })
        .collect();

    let pixels = picture.pixels();
    let alpha = picture.alpha();
    // With an alpha channel the colour samples start one slot further along.
    let colour_at = if options.alpha { 1 } else { 0 };
    let mut samples = vec![0.0f32; width as usize * height as usize * count];
    for y in 0..height as usize {
        for x in 0..width as usize {
            let colour = &pixels[y * width as usize + x];
            let at = (y * width as usize + x) * count;
            samples[at + colour_at] = f32::from(colour.b) / SAMPLE_SCALE;
            samples[at + colour_at + 1] = f32::from(colour.g) / SAMPLE_SCALE;
            samples[at + colour_at + 2] = f32::from(colour.r) / SAMPLE_SCALE;
            if options.alpha {
                let coverage = alpha
                    .map(|plane| plane[y * width as usize + x])
                    .unwrap_or(u16::MAX);
                samples[at] = f32::from(coverage) / SAMPLE_SCALE;
            }
        }
    }

    let image = Image {
        channels,
        width: width as usize,
        height: height as usize,
        samples,
    };
    container::encode(&image, options.compression)
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

struct ExportSummary {
    output_dir: PathBuf,
    width: u32,
    height: u32,
    workers: usize,
    bytes: u64,
    files: Vec<PathBuf>,
    _files_lease: HostMemoryLease,
}

fn finish(
    directory: PathBuf,
    width: u32,
    height: u32,
    workers: usize,
    total_bytes: u64,
    planned: Vec<(usize, PathBuf)>,
    files_lease: HostMemoryLease,
) -> ExportSummary {
    ExportSummary {
        output_dir: directory,
        width,
        height,
        workers,
        bytes: total_bytes,
        files: planned.into_iter().map(|(_, path)| path).collect(),
        _files_lease: files_lease,
    }
}

fn export_movie(request: &Value, path: &Path, options: &Options) -> R<ExportSummary> {
    let probe = probe_precision_header(path)
        .map_err(|e| format!("{OPERATION}: cannot probe {}: {e}", path.display()))?;
    let source_len = fs::metadata(path)
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .len();
    let seq_name = path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or(SEQUENCE_NAME)
        .to_string();
    let directory = resolve_output_dir(request, options);

    // For streaming containers, fail fast on out-of-range first_frame or
    // filename collisions before admitting or opening the decoder.
    if probe.supports_streaming {
        let _ = plan_outputs(&seq_name, probe.frame_count, options, &directory)?;
    }

    let mut reader_lease = reserve_host_memory(reader_peak(&probe, source_len)?, 0)
        .map_err(|e| format!("{OPERATION}: source: {e}"))?;
    let topology = active_topology(crate::overrides::accelerators_enabled());
    let reader = PrecisionVideoReader::open(
        path,
        topology
            .resolve_workers(0, probe.frame_count.max(1))
            .max(options.cache_frames),
    )
    .map_err(|e| format!("{OPERATION}: cannot read {}: {e}", path.display()))?;
    let header = reader.header();
    if (header.width, header.height, header.supports_streaming)
        != (probe.width, probe.height, probe.supports_streaming)
    {
        return Err(format!("{OPERATION}: source changed during preparation"));
    }
    if header.supports_streaming {
        reader_lease
            .expand(reader.decode_group_bytes()?, 0)
            .map_err(|e| format!("{OPERATION}: source packets: {e}"))?;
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
    let width = header.width;
    let height = header.height;
    let frame_count = header.frame_count;

    let planned = plan_outputs(&seq_name, frame_count, options, &directory)?;
    let files_lease = reserve_file_list(&planned)?;
    let slot = encoded_frame_bytes(width as usize, height as usize, options)?;
    let topology = active_topology(crate::overrides::accelerators_enabled());
    let desired = topology
        .resolve_workers(0, planned.len())
        .min(compute::active_pool_threads(planned.len()))
        .max(1);
    let preferred = bytes(u128::from(slot) * desired as u128)?;
    let (_batch_lease, granted) = reserve_host_chunk(preferred, slot, slot, 0)
        .map_err(|e| format!("{OPERATION}: encoding: {e}"))?;
    let workers = ((granted / slot) as usize).max(1);
    let mut reader = reader.with_cache_capacity(workers.max(2));

    fs::create_dir_all(&directory)
        .map_err(|e| format!("cannot create {}: {e}", directory.display()))?;

    let mut total_bytes = 0u64;
    let mut max_threads = 1usize;
    let mut batch: Vec<(usize, PathBuf, PrecisionFrame)> = Vec::new();
    batch
        .try_reserve_exact(workers)
        .map_err(|e| format!("{OPERATION}: picture batch: {e}"))?;

    for chunk in planned.chunks(workers) {
        batch.clear();
        for (source_frame, out_path) in chunk {
            let frame = reader
                .load_frame(*source_frame)
                .map_err(|e| format!("{OPERATION}: cannot read frame {source_frame}: {e}"))?;
            batch.push((*source_frame, out_path.clone(), frame));
        }
        let (encoded, receipt) = compute::parallel_map(&topology, OPERATION, &batch, |item| {
            let (_source_frame, out_path, frame) = item;
            let picture = precision_picture(frame.clone());
            let bytes = encode_picture(&picture, options)?;
            Ok::<(PathBuf, Vec<u8>), String>((out_path.clone(), bytes))
        });
        max_threads = max_threads.max(receipt.threads);
        for result in encoded {
            let (out_path, data) = result?;
            publish(&out_path, &data)?;
            total_bytes = total_bytes
                .checked_add(data.len() as u64)
                .ok_or("OpenEXR byte count overflow")?;
        }
    }

    Ok(finish(
        directory,
        width as u32,
        height as u32,
        max_threads.min(workers),
        total_bytes,
        planned,
        files_lease,
    ))
}

fn export_folder(request: &Value, folder: &Path, options: &Options) -> R<ExportSummary> {
    let paths = list_folder_stills(folder)?;
    let seq_name = folder
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or(SEQUENCE_NAME)
        .to_string();
    export_stills(request, &seq_name, &paths, options)
}

fn export_single_still(request: &Value, file: &Path, options: &Options) -> R<ExportSummary> {
    let seq_name = file
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or(SEQUENCE_NAME)
        .to_string();
    export_stills(request, &seq_name, &[file.to_path_buf()], options)
}

fn export_stills(
    request: &Value,
    seq_name: &str,
    paths: &[PathBuf],
    options: &Options,
) -> R<ExportSummary> {
    let directory = resolve_output_dir(request, options);
    let planned = plan_outputs(seq_name, paths.len(), options, &directory)?;
    let files_lease = reserve_file_list(&planned)?;

    // Decode only the first still to establish canonical dimensions for the sequence.
    let first_pic = still_picture(&paths[0])?;
    let width = first_pic.width();
    let height = first_pic.height();
    drop(first_pic);

    let max_still_len = planned
        .iter()
        .map(|(idx, _)| fs::metadata(&paths[*idx]).map(|m| m.len()).unwrap_or(0))
        .max()
        .unwrap_or(0);
    let slot = encoded_frame_bytes(width as usize, height as usize, options)?
        .checked_add(max_still_len.saturating_mul(2))
        .ok_or("working size overflow")?;
    let topology = active_topology(crate::overrides::accelerators_enabled());
    let desired = topology
        .resolve_workers(0, planned.len())
        .min(compute::active_pool_threads(planned.len()))
        .max(1);
    let preferred = bytes(u128::from(slot) * desired as u128)?;
    let (_batch_lease, granted) = reserve_host_chunk(preferred, slot, slot, 0)
        .map_err(|e| format!("{OPERATION}: encoding: {e}"))?;
    let workers = ((granted / slot) as usize).max(1);

    fs::create_dir_all(&directory)
        .map_err(|e| format!("cannot create {}: {e}", directory.display()))?;

    let mut total_bytes = 0u64;
    let mut max_threads = 1usize;

    for chunk in planned.chunks(workers) {
        let items: Vec<(usize, PathBuf, PathBuf)> = chunk
            .iter()
            .map(|(idx, out_path)| (*idx, paths[*idx].clone(), out_path.clone()))
            .collect();
        let (encoded, receipt) = compute::parallel_map(&topology, OPERATION, &items, |item| {
            let (_source_frame, src_path, out_path) = item;
            let picture = resize_if_needed(still_picture(src_path)?, width, height);
            let bytes = encode_picture(&picture, options)?;
            Ok::<(PathBuf, Vec<u8>), String>((out_path.clone(), bytes))
        });
        max_threads = max_threads.max(receipt.threads);
        for result in encoded {
            let (out_path, data) = result?;
            publish(&out_path, &data)?;
            total_bytes = total_bytes
                .checked_add(data.len() as u64)
                .ok_or("OpenEXR byte count overflow")?;
        }
    }

    Ok(finish(
        directory,
        width,
        height,
        max_threads.min(workers),
        total_bytes,
        planned,
        files_lease,
    ))
}

enum TimelineReelMeta {
    Movie {
        path: PathBuf,
        source_len: u64,
        header: PrecisionHeader,
    },
    Folder {
        paths: Vec<PathBuf>,
        fps: (u32, u32),
        width: u32,
        height: u32,
    },
}

impl TimelineReelMeta {
    fn fps(&self) -> (u32, u32) {
        match self {
            TimelineReelMeta::Movie { header, .. } => header.fps,
            TimelineReelMeta::Folder { fps, .. } => *fps,
        }
    }

    fn frame_count(&self) -> usize {
        match self {
            TimelineReelMeta::Movie { header, .. } => header.frame_count,
            TimelineReelMeta::Folder { paths, .. } => paths.len(),
        }
    }

    fn dimensions(&self) -> (u32, u32) {
        match self {
            TimelineReelMeta::Movie { header, .. } => (header.width as u32, header.height as u32),
            TimelineReelMeta::Folder { width, height, .. } => (*width, *height),
        }
    }

    fn estimated_reader_peak(&self) -> R<u64> {
        match self {
            TimelineReelMeta::Movie {
                header, source_len, ..
            } => reader_peak(header, *source_len),
            TimelineReelMeta::Folder { paths, .. } => Ok(paths
                .iter()
                .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
                .max()
                .unwrap_or(0)),
        }
    }
}

struct TimelineSpan {
    reel_name: String,
    source_start: usize,
    len: usize,
}

fn locate_timeline_frame<'a>(
    spans: &'a [TimelineSpan],
    timeline_index: usize,
) -> Option<(&'a str, usize)> {
    let mut cursor = 0usize;
    for span in spans {
        if timeline_index < cursor + span.len {
            return Some((
                span.reel_name.as_str(),
                span.source_start + (timeline_index - cursor),
            ));
        }
        cursor += span.len;
    }
    None
}

fn export_timeline(request: &Value, options: &Options) -> R<ExportSummary> {
    let text = edit_decision_list(request)?;
    if text.trim().is_empty() {
        return Err("a timeline needs an edit decision list".into());
    }
    let fps = field_uint(request, "fps", 24)?;
    let den = field_uint(request, "denominator", 1)?;
    let rate = Rational::checked_new(i64::from(fps), i64::from(den))
        .filter(|value| value.is_positive())
        .ok_or("the timeline frame rate must be a positive fraction")?;
    let timeline =
        crate::timeline_edl::Timeline::from_edl_text(&text, rate).map_err(|e| e.to_string())?;
    let reel_paths = reel_map(request)?;

    // Probe only the reels referenced by video clips (zero decoded frames yet).
    let mut reel_meta: BTreeMap<String, TimelineReelMeta> = BTreeMap::new();
    let mut spans: Vec<TimelineSpan> = Vec::new();
    let mut total_available = 0usize;

    for track in &timeline.tracks {
        if track.kind != TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            if !reel_meta.contains_key(&clip.reel) {
                let path = reel_paths.get(&clip.reel).ok_or_else(|| {
                    format!(
                        "the timeline cuts reel '{}' that was never supplied in sources",
                        clip.reel
                    )
                })?;
                let meta = if path.is_dir() {
                    let paths = list_folder_stills(path)?;
                    let first_pic = still_picture(&paths[0])?;
                    let (w, h) = (first_pic.width(), first_pic.height());
                    TimelineReelMeta::Folder {
                        paths,
                        fps: (fps, den.max(1)),
                        width: w,
                        height: h,
                    }
                } else if path.is_file() {
                    let header = probe_precision_header(path).map_err(|e| {
                        format!(
                            "{OPERATION}: cannot probe reel '{}' ({}): {e}",
                            clip.reel,
                            path.display()
                        )
                    })?;
                    let source_len = fs::metadata(path)
                        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
                        .len();
                    TimelineReelMeta::Movie {
                        path: path.clone(),
                        source_len,
                        header,
                    }
                } else {
                    return Err(format!(
                        "the reel '{}' ({}) does not name an existing media file or image folder",
                        clip.reel,
                        path.display()
                    ));
                };
                reel_meta.insert(clip.reel.clone(), meta);
            }
            let meta = &reel_meta[&clip.reel];
            let reel_fps = meta.fps();
            let start = position(clip.source_in, reel_fps.0, reel_fps.1)?;
            let end = position(clip.source_out, reel_fps.0, reel_fps.1)?;
            if start >= end || end > meta.frame_count() {
                return Err(format!(
                    "the timeline cuts a source range ({start}..{end}) that reel '{}' ({} frames) does not carry",
                    clip.reel,
                    meta.frame_count()
                ));
            }
            let len = end - start;
            total_available = total_available
                .checked_add(len)
                .ok_or("timeline frame count overflow")?;
            spans.push(TimelineSpan {
                reel_name: clip.reel.clone(),
                source_start: start,
                len,
            });
        }
    }
    if total_available == 0 || spans.is_empty() {
        return Err("the timeline cuts no pictures".into());
    }

    let directory = resolve_output_dir(request, options);
    let planned = plan_outputs(SEQUENCE_NAME, total_available, options, &directory)?;
    let files_lease = reserve_file_list(&planned)?;

    // Canonical sequence size comes from the first clip's reel.
    let (seq_width, seq_height) = reel_meta[&spans[0].reel_name].dimensions();
    if seq_width == 0 || seq_height == 0 {
        return Err("the timeline carries an empty picture".into());
    }

    // Resolve each selected output entry to (timeline_frame, reel_name, reel_frame, out_path).
    let mut resolved: Vec<(usize, String, usize, PathBuf)> = Vec::with_capacity(planned.len());
    let mut used_reels: HashSet<String> = HashSet::new();
    for (timeline_frame, out_path) in &planned {
        let (reel_name, reel_frame) = locate_timeline_frame(&spans, *timeline_frame)
            .ok_or("timeline frame mapping out of range")?;
        used_reels.insert(reel_name.to_string());
        resolved.push((
            *timeline_frame,
            reel_name.to_string(),
            reel_frame,
            out_path.clone(),
        ));
    }

    // Reserve memory for at most one active reel reader at a time (the largest
    // referenced by selected frames) plus a budgeted multicore encoding batch.
    let mut peak_reader_bytes = 0u64;
    for name in &used_reels {
        peak_reader_bytes = peak_reader_bytes.max(reel_meta[name].estimated_reader_peak()?);
    }
    let _reader_peak_lease = reserve_host_memory(peak_reader_bytes, 0)
        .map_err(|e| format!("{OPERATION}: timeline reel source: {e}"))?;

    let slot = encoded_frame_bytes(seq_width as usize, seq_height as usize, options)?;
    let topology = active_topology(crate::overrides::accelerators_enabled());
    let desired = topology
        .resolve_workers(0, resolved.len())
        .min(compute::active_pool_threads(resolved.len()))
        .max(1);
    let preferred = bytes(u128::from(slot) * desired as u128)?;
    let (_batch_lease, granted) = reserve_host_chunk(preferred, slot, slot, 0)
        .map_err(|e| format!("{OPERATION}: encoding: {e}"))?;
    let workers = ((granted / slot) as usize).max(1);

    fs::create_dir_all(&directory)
        .map_err(|e| format!("cannot create {}: {e}", directory.display()))?;

    let mut total_bytes = 0u64;
    let mut max_threads = 1usize;

    // Stream contiguous runs belonging to the same reel so at most one reel
    // reader is open at a time, in batches bounded by `workers`.
    let mut cursor = 0usize;
    let mut active_movie_reel: Option<(String, PrecisionVideoReader)> = None;

    while cursor < resolved.len() {
        let reel_name = resolved[cursor].1.clone();
        let mut run_end = cursor + 1;
        while run_end < resolved.len()
            && run_end - cursor < workers
            && resolved[run_end].1 == reel_name
        {
            run_end += 1;
        }
        let batch_slice = &resolved[cursor..run_end];

        match &reel_meta[&reel_name] {
            TimelineReelMeta::Movie { path, .. } => {
                let need_open = active_movie_reel
                    .as_ref()
                    .is_none_or(|(open_name, _)| open_name != &reel_name);
                if need_open {
                    // Assigning drops the previous reel reader before the next
                    // one is opened.
                    let reader = PrecisionVideoReader::open(path, workers.max(2))
                        .map_err(|e| format!("{OPERATION}: cannot read reel '{reel_name}': {e}"))?
                        .with_cache_capacity(workers.max(2));
                    active_movie_reel = Some((reel_name.clone(), reader));
                }
                let (_, reader) = active_movie_reel.as_mut().expect("active reader");
                let mut decoded: Vec<(usize, PathBuf, PrecisionFrame)> =
                    Vec::with_capacity(batch_slice.len());
                for (timeline_frame, _, reel_frame, out_path) in batch_slice {
                    let frame = reader.load_frame(*reel_frame).map_err(|e| {
                        format!(
                            "{OPERATION}: cannot read reel '{reel_name}' frame {reel_frame}: {e}"
                        )
                    })?;
                    decoded.push((*timeline_frame, out_path.clone(), frame));
                }
                let (encoded, receipt) =
                    compute::parallel_map(&topology, OPERATION, &decoded, |item| {
                        let (_timeline_frame, out_path, frame) = item;
                        let picture = resize_if_needed(
                            precision_picture(frame.clone()),
                            seq_width,
                            seq_height,
                        );
                        let bytes = encode_picture(&picture, options)?;
                        Ok::<(PathBuf, Vec<u8>), String>((out_path.clone(), bytes))
                    });
                max_threads = max_threads.max(receipt.threads);
                for result in encoded {
                    let (out_path, data) = result?;
                    publish(&out_path, &data)?;
                    total_bytes = total_bytes
                        .checked_add(data.len() as u64)
                        .ok_or("OpenEXR byte count overflow")?;
                }
            }
            TimelineReelMeta::Folder { paths, .. } => {
                active_movie_reel = None;
                let items: Vec<(usize, PathBuf, PathBuf)> = batch_slice
                    .iter()
                    .map(|(timeline_frame, _, reel_frame, out_path)| {
                        (*timeline_frame, paths[*reel_frame].clone(), out_path.clone())
                    })
                    .collect();
                let (encoded, receipt) =
                    compute::parallel_map(&topology, OPERATION, &items, |item| {
                        let (_timeline_frame, src_path, out_path) = item;
                        let picture =
                            resize_if_needed(still_picture(src_path)?, seq_width, seq_height);
                        let bytes = encode_picture(&picture, options)?;
                        Ok::<(PathBuf, Vec<u8>), String>((out_path.clone(), bytes))
                    });
                max_threads = max_threads.max(receipt.threads);
                for result in encoded {
                    let (out_path, data) = result?;
                    publish(&out_path, &data)?;
                    total_bytes = total_bytes
                        .checked_add(data.len() as u64)
                        .ok_or("OpenEXR byte count overflow")?;
                }
            }
        }
        cursor = run_end;
    }

    Ok(finish(
        directory,
        seq_width,
        seq_height,
        max_threads.min(workers),
        total_bytes,
        planned,
        files_lease,
    ))
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

/// Runs the operation: an export writes an OpenEXR sequence, a probe reads one
/// OpenEXR header back.
pub fn operation(request: &Value) -> R<Value> {
    match field_text(request, "action", "export").trim() {
        "export" => export(request),
        "probe" => probe(request),
        other => Err(format!("The action must be export or probe, not {other}")),
    }
}

fn export(request: &Value) -> R<Value> {
    let options = options(request)?;
    let started = Instant::now();
    let summary = if is_timeline_request(request) {
        export_timeline(request, &options)?
    } else {
        let source = field_text(request, "source", "");
        if source.trim().is_empty() {
            return Err("the source must name a media file or a folder of still images".into());
        }
        let path = Path::new(&source);
        if path.is_dir() {
            export_folder(request, path, &options)?
        } else if is_still_image_path(path) {
            export_single_still(request, path, &options)?
        } else if path.is_file() {
            export_movie(request, path, &options)?
        } else {
            return Err(format!("the source {} does not exist", path.display()));
        }
    };

    Ok(json!({
        "operation": OPERATION,
        "action": "export",
        "source": field_text(request, "source", ""),
        "output_dir": summary.output_dir.display().to_string(),
        "frames": summary.files.len(),
        "width": summary.width,
        "height": summary.height,
        "compression": compression_name(options.compression),
        "pixel_type": pixel_type_name(options.pixel_type),
        "channels": if options.alpha { "rgba" } else { "rgb" },
        "workers": summary.workers,
        "bytes": summary.bytes,
        "elapsed_ms": started.elapsed().as_millis(),
        "files": summary
            .files
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>(),
    }))
}

fn probe(request: &Value) -> R<Value> {
    let source = field_text(request, "source", "");
    let path = Path::new(&source);
    if path.as_os_str().is_empty() {
        return Err("the probe needs a source file".into());
    }
    let data = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let header = container::read_header(&data)?;
    let per_chunk = container::lines_per_chunk(header.compression);
    let image = container::decode(&data)?;
    Ok(json!({
        "operation": OPERATION,
        "action": "probe",
        "path": path.display().to_string(),
        "file_size": data.len(),
        "version": header.version,
        "width": header.width(),
        "height": header.height(),
        "compression": compression_name(header.compression),
        "compression_code": header.compression,
        "lines_per_chunk": per_chunk,
        "chunk_count": header.chunk_count,
        "line_order": line_order_name(header.line_order),
        "data_window": header.data_window,
        "display_window": header.display_window,
        "pixel_aspect_ratio": header.pixel_aspect_ratio,
        "screen_window_center": header.screen_window_center,
        "screen_window_width": header.screen_window_width,
        "channels": header
            .channels
            .iter()
            .map(|channel| json!({
                "name": channel.name,
                "pixel_type": pixel_type_name(channel.pixel_type),
            }))
            .collect::<Vec<_>>(),
        // The decoded picture in pixel-interleaved alphabetical channel order,
        // lines in the file's own line order.
        "samples": image.samples.iter().map(|sample| json!(f64::from(*sample))).collect::<Vec<_>>(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_default_to_float_and_allow_explicit_half() {
        let default_opts = options(&json!({})).expect("default options parse");
        assert_eq!(default_opts.pixel_type, container::PIXEL_FLOAT);
        assert_eq!(pixel_type_name(default_opts.pixel_type), "float");
        assert_eq!(default_opts.frame_step, 1);

        let half_opts = options(&json!({"pixel_type": "half"})).expect("explicit half parses");
        assert_eq!(half_opts.pixel_type, container::PIXEL_HALF);
        assert_eq!(pixel_type_name(half_opts.pixel_type), "half");

        let float_opts = options(&json!({"pixel_type": "float"})).expect("explicit float parses");
        assert_eq!(float_opts.pixel_type, container::PIXEL_FLOAT);

        assert!(options(&json!({"pixel_type": "uint32"})).is_err());
    }

    #[test]
    fn options_and_planner_reject_invalid_frame_step() {
        let err = options(&json!({"frame_step": 0}))
            .err()
            .expect("frame_step=0 must be rejected");
        assert!(err.contains("frame_step"), "error should mention frame_step: {err}");

        assert!(options(&json!({"frame_step": -1})).is_err());
        assert!(options(&json!({"frame_step": 1.5})).is_err());
        assert!(options(&json!({"frame_step": "0"})).is_err());
        assert!(options(&json!({"frame_step": false})).is_err());

        let mut opts = options(&json!({})).unwrap();
        opts.frame_step = 0;
        let plan_err = plan_outputs("clip", 3, &opts, Path::new(".")).unwrap_err();
        assert!(plan_err.contains("frame_step"), "planner error: {plan_err}");
    }

    #[test]
    fn resize_if_needed_preserves_alpha_plane() {
        let pic = Picture::with_alpha(
            2,
            1,
            vec![Colour::new(1000, 2000, 3000), Colour::new(4000, 5000, 6000)],
            Some(vec![0, 32768]),
        )
        .unwrap();
        let resized = resize_if_needed(pic, 4, 2);
        let alpha = resized.alpha().expect("resized picture must preserve alpha plane");
        assert_eq!(alpha.len(), 8);
        assert_eq!(alpha[0], 0);
        assert_eq!(alpha[1], 0);
        assert_eq!(alpha[2], 32768);
        assert_eq!(alpha[3], 32768);
        assert_eq!(alpha[4], 0);
        assert_eq!(alpha[6], 32768);
    }

    #[test]
    fn encode_picture_preserves_16_bit_precision_and_alpha_by_default() {
        let pic = Picture::with_alpha(
            2,
            1,
            vec![
                Colour::new(32768, 0, 65535),
                Colour::new(12345, 54321, 32768),
            ],
            Some(vec![0, 32896]),
        )
        .unwrap();
        let opts = options(&json!({"channels": "rgba"})).unwrap();
        assert_eq!(opts.pixel_type, container::PIXEL_FLOAT);

        let bytes = encode_picture(&pic, &opts).expect("encode succeeds");
        let decoded = container::decode(&bytes).expect("decode succeeds");
        assert_eq!(
            decoded.channels.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            vec!["A", "B", "G", "R"]
        );
        assert!(decoded.channels.iter().all(|c| c.pixel_type == container::PIXEL_FLOAT));
        // Pixel 0: A=0, B=1.0, G=0.0, R=32768/65535
        assert_eq!(decoded.samples[0], 0.0);
        assert_eq!(decoded.samples[1], 1.0);
        assert_eq!(decoded.samples[2], 0.0);
        assert!((decoded.samples[3] - 32768.0 / 65535.0).abs() < 1e-7);
        // Pixel 1: A=32896/65535 (=128/255), B=32768/65535
        assert!((decoded.samples[4] - 32896.0 / 65535.0).abs() < 1e-7);
        assert!((decoded.samples[5] - 32768.0 / 65535.0).abs() < 1e-7);
    }
}