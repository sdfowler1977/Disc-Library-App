//! Cineon image-sequence export.
//!
//! Writes one Cineon file for every selected image in a timeline or a source,
//! in the Kodak Cineon Draft 4.5 layout: a big-endian 1024-byte generic header,
//! a 1024-byte industry header, then the packed image samples (standard
//! packing-5 left-justified 32-bit cells for 10-bit RGB, 32-bit-aligned scanlines
//! for 8-bit, 16-bit left-justified cells for 12-bit, and 16-bit words for
//! 16-bit). Bit depth, image orientation, sample transfer, frame range, output
//! naming, and timeline reel mapping are all runtime-configurable. Frames are
//! selected and encoded in budget-checked streaming batches across CPU cores.
//! A probe action reads a Cineon file back, detecting endianness, respecting
//! the header's packing mode, and undoing the recorded Kodak 4.5 orientation.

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

type R<T> = Result<T, String>;

/// The operation this module handles.
pub const OPERATION: &str = "cineon_sequence_export";

/// The magic number every Cineon file starts with (big-endian `80 2A 5F D7`).
const MAGIC: u32 = 0x802A_5FD7;
/// The specification revision recorded in the generic header.
const SPEC_VERSION: &[u8; 8] = b"V4.5\0\0\0\0";
/// The size of the generic header block.
const GENERIC_HEADER_SIZE: u32 = 1_024;
/// The size of the industry header block.
const INDUSTRY_HEADER_SIZE: u32 = 1_024;
/// The number of header bytes before the first image sample.
const HEADER_SIZE: usize = (GENERIC_HEADER_SIZE + INDUSTRY_HEADER_SIZE) as usize;
/// The image elements a Cineon picture carries: Rec. 709 descriptor and name.
const ELEMENTS: [(u8, &str); 3] = [(4, "Red"), (5, "Green"), (6, "Blue")];

/// The bit depths a Cineon picture can carry.
pub const BIT_DEPTHS: [&str; 4] = ["8", "10", "12", "16"];

/// The orientation codes defined by Kodak Cineon File Format Draft 4.5 (offset 192).
pub const ORIENTATIONS: [(&str, u8); 8] = [
    ("left_to_right_top_to_bottom", 0),
    ("left_to_right_bottom_to_top", 1),
    ("right_to_left_top_to_bottom", 2),
    ("right_to_left_bottom_to_top", 3),
    ("top_to_bottom_left_to_right", 4),
    ("top_to_bottom_right_to_left", 5),
    ("bottom_to_top_left_to_right", 6),
    ("bottom_to_top_right_to_left", 7),
];

/// The sample transfers an export can carry.
pub const TRANSFERS: [&str; 2] = ["log", "linear"];

/// The name a still-image folder or a timeline carries when no single source
/// file names it.
const SEQUENCE_NAME: &str = "sequence";

/// The reference rendering values a Cineon picture is scanned against: the
/// standard Kodak log mapping from code value 685 at log exposure 0.0 to code
/// value 940 at log exposure 2.045.
const REFERENCE_LOW_CODE: f64 = 685.0;
const REFERENCE_LOW_VALUE: f64 = 0.0;
const REFERENCE_HIGH_CODE: f64 = 940.0;
const REFERENCE_HIGH_VALUE: f64 = 2.045;

/// The output name an export writes when no pattern is given.
const NAME_PATTERN: &str = "{name}_{frame}.cin";
/// The number of digits an export pads frame numbers to when none is given.
const FRAME_DIGITS: u32 = 4;
/// The default reader cache floor.
const CACHE_FRAMES: usize = 4;

// ---------------------------------------------------------------------------
// Request fields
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
        Some(Value::Bool(flag)) => Ok(u32::from(*flag)),
        Some(Value::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a number")),
    }
}

fn field_float(input: &Value, key: &str, default: f64) -> R<f64> {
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

/// Reads the image orientation as a name or as a bare code from 0 to 7.
fn orientation_code(request: &Value) -> R<u8> {
    match request.get("orientation") {
        Some(Value::String(text)) => {
            let text = text.trim();
            ORIENTATIONS
                .iter()
                .find(|(name, _)| *name == text)
                .map(|(_, code)| *code)
                .ok_or_else(|| {
                    format!(
                        "The orientation must be one of {}",
                        ORIENTATIONS
                            .iter()
                            .map(|(name, _)| *name)
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })
        }
        Some(Value::Number(number)) => number
            .as_u64()
            .filter(|code| *code <= 7)
            .map(|code| code as u8)
            .ok_or_else(|| "The orientation must be a code from 0 to 7".to_string()),
        Some(Value::Null) | None => Ok(ORIENTATIONS[0].1),
        Some(_) => Err("The orientation must be a name or a code from 0 to 7".to_string()),
    }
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
                let obj = row.as_object().ok_or_else(|| {
                    format!("sources[{index}] must be an object with reel and path")
                })?;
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
        _ => Err(
            "sources must be an object mapping reel names to paths, or an array of {reel, path}"
                .into(),
        ),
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

#[derive(Clone, Copy)]
enum Transfer {
    Linear,
    Log,
}

#[derive(Clone)]
struct Options {
    bit_depth: u8,
    orientation: u8,
    transfer: Transfer,
    reference: [f64; 4],
    name_pattern: String,
    frame_digits: u32,
    first_frame: u32,
    frame_count: u32,
    frame_step: u32,
    output_dir: PathBuf,
    cache_frames: usize,
}

fn options(request: &Value) -> R<Options> {
    let bit_depth = field_choice(request, "bit_depth", &BIT_DEPTHS, "10")?
        .parse::<u8>()
        .map_err(|_| "the bit depth must be 8, 10, 12 or 16".to_string())?;
    let orientation = orientation_code(request)?;
    let transfer = match field_choice(request, "encoding", &TRANSFERS, "log")?.trim() {
        "linear" => Transfer::Linear,
        _ => Transfer::Log,
    };
    let reference = [
        field_float(request, "reference_low_code", REFERENCE_LOW_CODE)?,
        field_float(request, "reference_low_value", REFERENCE_LOW_VALUE)?,
        field_float(request, "reference_high_code", REFERENCE_HIGH_CODE)?,
        field_float(request, "reference_high_value", REFERENCE_HIGH_VALUE)?,
    ];
    if reference[2] <= reference[0] {
        return Err("the reference high code must exceed the reference low code".into());
    }
    if (reference[3] - reference[1]).abs() < f64::EPSILON {
        return Err("the reference quantities must differ".into());
    }
    let name_pattern = field_text(request, "name_pattern", NAME_PATTERN);
    if name_pattern.trim().is_empty() {
        return Err("the name pattern must not be empty".into());
    }
    let frame_digits = field_uint(request, "frame_digits", FRAME_DIGITS)?.clamp(1, 12);
    let first_frame = field_uint(request, "first_frame", 0)?;
    let frame_count = field_uint(request, "frame_count", 0)?;
    let frame_step = field_uint(request, "frame_step", 1)?.max(1);
    let output_dir = PathBuf::from(field_text(request, "output_dir", ""));
    let cache_frames = field_uint(request, "cache_frames", CACHE_FRAMES as u32)?.max(2) as usize;
    Ok(Options {
        bit_depth,
        orientation,
        transfer,
        reference,
        name_pattern,
        frame_digits,
        first_frame,
        frame_count,
        frame_step,
        output_dir,
        cache_frames,
    })
}

// ---------------------------------------------------------------------------
// Memory budget helpers (R16)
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
                + 2 * u128::from(source_len)
                + 2 * audio
                + count * (frame + pixels * 3 + 24),
        )
    }
}

/// Encoded byte count of one Cineon frame at the given stored dimensions and bit depth.
fn encoded_frame_bytes(width: usize, height: usize, bit_depth: u8) -> R<u64> {
    let per_line = (width as u128) * (ELEMENTS.len() as u128);
    let line_bytes: u128 = match bit_depth {
        8 => (per_line + 3) & !3,
        10 => per_line.div_ceil(3) * 4,
        12 | 16 => per_line * 2,
        other => return Err(format!("{OPERATION}: unsupported bit depth {other}")),
    };
    bytes(HEADER_SIZE as u128 + line_bytes * height as u128)
}

/// Peak host memory for one concurrent Cineon encoding slot (decoded picture,
/// reader cache entry, oriented 16-bit RGB samples, quantized codes, encoded output).
fn slot_bytes(width: usize, height: usize, bit_depth: u8, orientation: u8) -> R<u64> {
    let pixels = (width as u128) * (height as u128);
    let (sw, sh) = if (orientation & 4) != 0 {
        (height, width)
    } else {
        (width, height)
    };
    let encoded = u128::from(encoded_frame_bytes(sw, sh, bit_depth)?);
    // Decoded Picture (8B/px) + cache slot (8B/px) + stored RGB16 (6B/px) + codes (12B/px)
    // + optional resize scratch (8B/px) + encoded Cineon buffer.
    bytes(pixels * 42 + encoded)
}

/// Reserves host memory for the planned output path list and JSON report strings.
fn reserve_file_list(planned: &[(usize, PathBuf)]) -> R<HostMemoryLease> {
    let mut total: u128 = 0;
    for (_, path) in planned {
        let path_len = path.as_os_str().len() as u128;
        let entry = std::mem::size_of::<(usize, PathBuf)>() as u128
            + std::mem::size_of::<Value>() as u128
            + 3 * path_len;
        total = total.saturating_add(entry);
    }
    reserve_host_memory(bytes(total)?, 0).map_err(|e| format!("{OPERATION}: file list: {e}"))
}

// ---------------------------------------------------------------------------
// Output naming, collision checks, and atomic publication
// ---------------------------------------------------------------------------

fn output_name(pattern: &str, digits: u32, name: &str, frame: u32, source_frame: u32) -> String {
    let pad = |value: u32| format!("{value:0width$}", width = digits as usize);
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
            .checked_add(step_idx.checked_mul(step).ok_or("frame index overflow")?)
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

/// Writes a Cineon file atomically through a staging sibling so partial bytes
/// are never exposed at the destination path.
fn publish(path: &Path, bytes: &[u8]) -> R<()> {
    let nonce = getrandom::u64().map_err(|e| format!("cannot generate staging name: {e}"))?;
    let staging = path.with_file_name(format!(".cineon-{nonce:016x}.tmp"));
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
    for chunk in samples.chunks_exact(4) {
        pixels.push(Colour::new(chunk[0], chunk[1], chunk[2]));
    }
    Picture::with_alpha(width, height, pixels, None).map_err(|e| e.to_string())
}

fn list_folder_stills(folder: &Path) -> R<Vec<PathBuf>> {
    let entries =
        fs::read_dir(folder).map_err(|e| format!("cannot read {}: {e}", folder.display()))?;
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.is_file()
                && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    matches!(
                        e.to_ascii_lowercase().as_str(),
                        "png" | "jpg" | "jpeg" | "bmp" | "ppm"
                    )
                })
        })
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
    let mut resized = Vec::with_capacity((width as usize) * (height as usize));
    for y in 0..height {
        let source_y = (u64::from(y) * u64::from(source_height)) / u64::from(height);
        for x in 0..width {
            let source_x = (u64::from(x) * u64::from(source_width)) / u64::from(width);
            resized.push(pixels[(source_y * u64::from(source_width) + source_x) as usize]);
        }
    }
    Picture::with_alpha(width, height, resized, None).unwrap_or(picture)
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
// The Cineon container (Kodak Cineon Draft 4.5, big-endian)
// ---------------------------------------------------------------------------

fn put_u32(buffer: &mut [u8], at: usize, value: u32) {
    buffer[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

fn put_i32(buffer: &mut [u8], at: usize, value: i32) {
    buffer[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

fn put_f32(buffer: &mut [u8], at: usize, value: f32) {
    buffer[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

fn put_text(buffer: &mut [u8], at: usize, length: usize, value: &str) {
    let bytes = value.as_bytes();
    let count = bytes.len().min(length);
    buffer[at..at + count].copy_from_slice(&bytes[..count]);
}

/// Standard Kodak Cineon Draft 4.5 packing code for each bit depth:
/// - 8-bit:  5 (32-bit boundary, left-justified; scanlines padded to 4-byte boundary)
/// - 10-bit: 5 (32-bit boundary, left-justified; 3x10-bit RGB samples per 32-bit BE word)
/// - 12-bit: 3 (16-bit boundary, left-justified; 12-bit sample in upper 12 bits of 16-bit BE word)
/// - 16-bit: 4 (16-bit boundary; 16-bit BE words)
fn packing(bit_depth: u8) -> u8 {
    match bit_depth {
        8 => 5,
        10 => 5,
        12 => 3,
        16 => 4,
        _ => 5,
    }
}

#[allow(clippy::too_many_arguments)]
fn header(
    width: u32,
    height: u32,
    bit_depth: u8,
    orientation: u8,
    transfer: Transfer,
    reference: [f64; 4],
    file_name: &str,
    frame_position: i64,
    frame_rate: f64,
) -> Vec<u8> {
    let highest = ((1u32 << bit_depth) - 1) as f64;
    let (low_code, low_value, high_code, high_value) = match transfer {
        Transfer::Linear => (0.0, 0.0, highest, 1.0),
        Transfer::Log => (reference[0], reference[1], reference[2], reference[3]),
    };
    let mut buffer = vec![0u8; HEADER_SIZE];
    put_u32(&mut buffer, 0, MAGIC);
    put_u32(&mut buffer, 4, HEADER_SIZE as u32);
    put_u32(&mut buffer, 8, GENERIC_HEADER_SIZE);
    put_u32(&mut buffer, 12, INDUSTRY_HEADER_SIZE);
    put_u32(&mut buffer, 16, 0);
    put_u32(&mut buffer, 20, 0);
    buffer[24..32].copy_from_slice(SPEC_VERSION);
    put_text(&mut buffer, 32, 100, file_name);
    buffer[192] = orientation;
    buffer[193] = ELEMENTS.len() as u8;
    for (index, &(descriptor, _)) in ELEMENTS.iter().enumerate() {
        let at = 196 + index * 28;
        buffer[at] = 0;
        buffer[at + 1] = descriptor;
        buffer[at + 2] = bit_depth;
        put_u32(&mut buffer, at + 4, width);
        put_u32(&mut buffer, at + 8, height);
        put_f32(&mut buffer, at + 12, low_code as f32);
        put_f32(&mut buffer, at + 16, low_value as f32);
        put_f32(&mut buffer, at + 20, high_code as f32);
        put_f32(&mut buffer, at + 24, high_value as f32);
    }
    // Rec. 709 primaries and white point.
    put_f32(&mut buffer, 420, 0.3127);
    put_f32(&mut buffer, 424, 0.3290);
    put_f32(&mut buffer, 428, 0.6400);
    put_f32(&mut buffer, 432, 0.3300);
    put_f32(&mut buffer, 436, 0.3000);
    put_f32(&mut buffer, 440, 0.6000);
    put_f32(&mut buffer, 444, 0.1500);
    put_f32(&mut buffer, 448, 0.0600);
    buffer[680] = 0; // Pixel interleave
    buffer[681] = packing(bit_depth);
    buffer[682] = 0; // Unsigned
    buffer[683] = 0; // Positive sense
    put_u32(&mut buffer, 684, 0); // End-of-line padding
    put_u32(&mut buffer, 688, 0); // End-of-image padding
    put_i32(&mut buffer, 712, 0);
    put_i32(&mut buffer, 716, 0);
    put_f32(&mut buffer, 972, 1.0);
    put_f32(&mut buffer, 976, 1.0);
    put_f32(&mut buffer, 980, 1.0);
    // Industry header: undefined film edge code, then frame position and rate.
    let industry = GENERIC_HEADER_SIZE as usize;
    buffer[industry] = 0xFF;
    buffer[industry + 1] = 0xFF;
    buffer[industry + 2] = 0xFF;
    buffer[industry + 3] = 0xFF;
    put_u32(&mut buffer, industry + 4, u32::MAX);
    put_u32(&mut buffer, industry + 8, u32::MAX);
    put_u32(&mut buffer, industry + 44, frame_position.max(0) as u32);
    put_f32(&mut buffer, industry + 48, frame_rate as f32);
    buffer
}

/// Maps one full-range 16-bit sample to a Cineon code value.
fn code(sample: u16, bit_depth: u8, transfer: Transfer, reference: [f64; 4]) -> u32 {
    let highest = ((1u32 << bit_depth) - 1) as f64;
    let exposure = f64::from(sample) / 65_535.0;
    let value = match transfer {
        Transfer::Linear => exposure * highest,
        Transfer::Log => {
            let slope = (reference[2] - reference[0]) / (reference[3] - reference[1]);
            let log_exposure = exposure.log10();
            reference[0] + (log_exposure - reference[1]) * slope
        }
    };
    value.clamp(0.0, highest).round() as u32
}

/// Lays a picture's samples out in stored scanline order per Kodak Cineon
/// Draft 4.5 orientation codes 0..=7:
/// - bit 2 (`orientation & 4 != 0`): transpose (`fast = y, slow = x`)
/// - bit 1 (`orientation & 2 != 0`): reverse fast axis (`stored_x`)
/// - bit 0 (`orientation & 1 != 0`): reverse slow axis (`stored_y`)
fn stored_samples(picture: &Picture, orientation: u8) -> (u32, u32, Vec<u16>) {
    let width = picture.width();
    let height = picture.height();
    let pixels = picture.pixels();
    let transpose = (orientation & 4) != 0;
    let reverse_fast = (orientation & 2) != 0;
    let reverse_slow = (orientation & 1) != 0;
    let (stored_width, stored_height) = if transpose {
        (height, width)
    } else {
        (width, height)
    };
    let mut samples = vec![0u16; (stored_width as usize) * (stored_height as usize) * 3];
    for y in 0..height {
        for x in 0..width {
            let colour = &pixels[(y * width + x) as usize];
            let (mut stored_x, mut stored_y) = if transpose { (y, x) } else { (x, y) };
            if reverse_fast {
                stored_x = stored_width - 1 - stored_x;
            }
            if reverse_slow {
                stored_y = stored_height - 1 - stored_y;
            }
            let at = ((stored_y * stored_width + stored_x) * 3) as usize;
            samples[at] = colour.r;
            samples[at + 1] = colour.g;
            samples[at + 2] = colour.b;
        }
    }
    (stored_width, stored_height, samples)
}

/// Packs one scanline of samples in standard big-endian Kodak Cineon Draft 4.5 layout.
fn pack_line(out: &mut Vec<u8>, samples: &[u32], bit_depth: u8) {
    match bit_depth {
        8 => {
            let start = out.len();
            for &sample in samples {
                out.push(sample as u8);
            }
            // Pad scanline to 32-bit boundary (packing 5).
            let rem = (out.len() - start) % 4;
            if rem != 0 {
                out.resize(out.len() + (4 - rem), 0);
            }
        }
        10 => {
            // Standard Kodak Cineon packing-5: three 10-bit samples left-justified
            // in a 32-bit big-endian word with 2 trailing zero bits.
            for chunk in samples.chunks(3) {
                let s0 = chunk[0] & 0x3FF;
                let s1 = chunk.get(1).copied().unwrap_or(0) & 0x3FF;
                let s2 = chunk.get(2).copied().unwrap_or(0) & 0x3FF;
                let word = (s0 << 22) | (s1 << 12) | (s2 << 2);
                out.extend_from_slice(&word.to_be_bytes());
            }
        }
        12 => {
            // Standard packing-3: each 12-bit sample left-justified in a 16-bit big-endian word.
            for &sample in samples {
                let word = ((sample & 0xFFF) as u16) << 4;
                out.extend_from_slice(&word.to_be_bytes());
            }
        }
        16 => {
            for &sample in samples {
                out.extend_from_slice(&(sample as u16).to_be_bytes());
            }
        }
        _ => {}
    }
}

fn encode_cineon(
    picture: &Picture,
    options: &Options,
    file_name: &str,
    frame_position: i64,
    frame_rate: f64,
) -> R<Vec<u8>> {
    let (width, height, samples) = stored_samples(picture, options.orientation);
    if width == 0 || height == 0 {
        return Err("the picture carries no pixels".into());
    }
    let expected_total =
        encoded_frame_bytes(width as usize, height as usize, options.bit_depth)? as usize;
    let mut buffer = header(
        width,
        height,
        options.bit_depth,
        options.orientation,
        options.transfer,
        options.reference,
        file_name,
        frame_position,
        frame_rate,
    );
    buffer
        .try_reserve_exact(expected_total.saturating_sub(buffer.len()))
        .map_err(|e| format!("{OPERATION}: cannot allocate encoded Cineon frame: {e}"))?;
    let mut codes = Vec::new();
    codes
        .try_reserve_exact(samples.len())
        .map_err(|e| format!("{OPERATION}: cannot allocate code buffer: {e}"))?;
    for sample in &samples {
        codes.push(code(
            *sample,
            options.bit_depth,
            options.transfer,
            options.reference,
        ));
    }
    let per_line = width as usize * ELEMENTS.len();
    for y in 0..height as usize {
        pack_line(
            &mut buffer,
            &codes[y * per_line..(y + 1) * per_line],
            options.bit_depth,
        );
    }
    let file_size = u32::try_from(buffer.len())
        .map_err(|_| format!("{OPERATION}: Cineon file size exceeds 32-bit header field"))?;
    put_u32(&mut buffer, 20, file_size);
    Ok(buffer)
}

// ---------------------------------------------------------------------------
// Reading a Cineon picture back
// ---------------------------------------------------------------------------

/// One image element described by a Cineon header.
#[derive(Clone, Debug)]
pub struct CineonElement {
    pub descriptor: u8,
    pub name: &'static str,
    pub bit_depth: u8,
    pub pixels_per_line: u32,
    pub lines_per_element: u32,
    pub low_data: f32,
    pub low_quantity: f32,
    pub high_data: f32,
    pub high_quantity: f32,
}

/// A Cineon file read back from disk: its header, its image elements and its
/// samples in the picture's own orientation.
#[derive(Clone, Debug)]
pub struct CineonFile {
    pub version: String,
    pub width: u32,
    pub height: u32,
    pub stored_width: u32,
    pub stored_height: u32,
    pub bit_depth: u8,
    pub orientation: u8,
    pub packing: u8,
    pub interleave: u8,
    pub image_offset: u64,
    pub file_size: u64,
    pub frame_position: i64,
    pub frame_rate: f64,
    pub elements: Vec<CineonElement>,
    pub samples: Vec<u32>,
}

fn read_word16(data: &[u8], at: usize, big_endian: bool) -> u16 {
    if big_endian {
        u16::from_be_bytes([data[at], data[at + 1]])
    } else {
        u16::from_le_bytes([data[at], data[at + 1]])
    }
}

fn read_word32(data: &[u8], at: usize, big_endian: bool) -> u32 {
    let bytes = [data[at], data[at + 1], data[at + 2], data[at + 3]];
    if big_endian {
        u32::from_be_bytes(bytes)
    } else {
        u32::from_le_bytes(bytes)
    }
}

/// Computes the byte length of one packed scanline (excluding `eol_padding`).
fn line_data_bytes(
    per_line: usize,
    bit_depth: u8,
    packing_code: u8,
    body_len: usize,
    height: usize,
    eol_padding: usize,
) -> R<usize> {
    let method = packing_code & 0x07;
    match bit_depth {
        8 => {
            let aligned = (per_line + 3) & !3;
            if matches!(method, 5 | 6) {
                Ok(aligned)
            } else if eol_padding == 0
                && aligned != per_line
                && height
                    .checked_mul(aligned)
                    .is_some_and(|need| body_len == need)
            {
                Ok(aligned)
            } else {
                Ok(per_line)
            }
        }
        16 => per_line
            .checked_mul(2)
            .ok_or_else(|| "scanline size overflow".to_string()),
        10 => match method {
            5 | 6 => per_line
                .div_ceil(3)
                .checked_mul(4)
                .ok_or_else(|| "scanline size overflow".to_string()),
            3 | 4 => per_line
                .checked_mul(2)
                .ok_or_else(|| "scanline size overflow".to_string()),
            0 => per_line
                .checked_mul(10)
                .map(|bits| bits.div_ceil(32))
                .and_then(|words| words.checked_mul(4))
                .ok_or_else(|| "scanline size overflow".to_string()),
            _ => Err(format!(
                "unsupported Cineon packing {packing_code} for 10-bit samples"
            )),
        },
        12 => match method {
            3 | 4 | 5 => per_line
                .checked_mul(2)
                .ok_or_else(|| "scanline size overflow".to_string()),
            0 => per_line
                .checked_mul(12)
                .map(|bits| bits.div_ceil(32))
                .and_then(|words| words.checked_mul(4))
                .ok_or_else(|| "scanline size overflow".to_string()),
            _ => Err(format!(
                "unsupported Cineon packing {packing_code} for 12-bit samples"
            )),
        },
        other => Err(format!("the picture carries {other} bits per sample")),
    }
}

/// Unpacks `count` samples of one scanline honoring both `bit_depth` and `packing_code`.
fn unpack_line(
    data: &[u8],
    count: usize,
    bit_depth: u8,
    packing_code: u8,
    big_endian: bool,
    out: &mut Vec<u32>,
) -> R<()> {
    let method = packing_code & 0x07;
    match bit_depth {
        8 => {
            if data.len() < count {
                return Err("the picture runs past the end of the file".into());
            }
            out.extend(data[..count].iter().map(|&byte| u32::from(byte)));
        }
        16 => {
            if data.len() < count * 2 {
                return Err("the picture runs past the end of the file".into());
            }
            for index in 0..count {
                out.push(u32::from(read_word16(data, index * 2, big_endian)));
            }
        }
        10 => match method {
            5 => {
                // Standard Kodak Cineon packing-5: 3x10-bit left-justified in 32-bit word.
                let words_needed = count.div_ceil(3);
                if data.len() < words_needed * 4 {
                    return Err("the picture runs past the end of the file".into());
                }
                let mut remaining = count;
                for word_idx in 0..words_needed {
                    let word = read_word32(data, word_idx * 4, big_endian);
                    if remaining > 0 {
                        out.push((word >> 22) & 0x3FF);
                        remaining -= 1;
                    }
                    if remaining > 0 {
                        out.push((word >> 12) & 0x3FF);
                        remaining -= 1;
                    }
                    if remaining > 0 {
                        out.push((word >> 2) & 0x3FF);
                        remaining -= 1;
                    }
                }
            }
            6 => {
                // Packing-6: 3x10-bit right-justified in 32-bit word (2 MSBs zero).
                let words_needed = count.div_ceil(3);
                if data.len() < words_needed * 4 {
                    return Err("the picture runs past the end of the file".into());
                }
                let mut remaining = count;
                for word_idx in 0..words_needed {
                    let word = read_word32(data, word_idx * 4, big_endian);
                    if remaining > 0 {
                        out.push((word >> 20) & 0x3FF);
                        remaining -= 1;
                    }
                    if remaining > 0 {
                        out.push((word >> 10) & 0x3FF);
                        remaining -= 1;
                    }
                    if remaining > 0 {
                        out.push(word & 0x3FF);
                        remaining -= 1;
                    }
                }
            }
            3 => {
                if data.len() < count * 2 {
                    return Err("the picture runs past the end of the file".into());
                }
                for index in 0..count {
                    out.push(u32::from(read_word16(data, index * 2, big_endian) >> 6));
                }
            }
            4 => {
                if data.len() < count * 2 {
                    return Err("the picture runs past the end of the file".into());
                }
                for index in 0..count {
                    out.push(u32::from(read_word16(data, index * 2, big_endian) & 0x3FF));
                }
            }
            0 => unpack_tight_bitstream(data, count, 10, big_endian, out)?,
            _ => {
                return Err(format!(
                    "unsupported Cineon packing {packing_code} for 10-bit samples"
                ))
            }
        },
        12 => match method {
            3 | 5 => {
                // 16-bit left-justified cells (standard packing-3 and ImageMagick packing-5).
                if data.len() < count * 2 {
                    return Err("the picture runs past the end of the file".into());
                }
                for index in 0..count {
                    out.push(u32::from(read_word16(data, index * 2, big_endian) >> 4));
                }
            }
            4 => {
                if data.len() < count * 2 {
                    return Err("the picture runs past the end of the file".into());
                }
                for index in 0..count {
                    out.push(u32::from(read_word16(data, index * 2, big_endian) & 0xFFF));
                }
            }
            0 => unpack_tight_bitstream(data, count, 12, big_endian, out)?,
            _ => {
                return Err(format!(
                    "unsupported Cineon packing {packing_code} for 12-bit samples"
                ))
            }
        },
        other => return Err(format!("the picture carries {other} bits per sample")),
    }
    Ok(())
}

fn unpack_tight_bitstream(
    data: &[u8],
    count: usize,
    bit_depth: u8,
    big_endian: bool,
    out: &mut Vec<u32>,
) -> R<()> {
    let depth = u32::from(bit_depth);
    let words_needed = (count * usize::from(bit_depth)).div_ceil(32);
    if data.len() < words_needed * 4 {
        return Err("the picture runs past the end of the file".into());
    }
    let mask = (1u64 << depth) - 1;
    let mut accumulator: u64 = 0;
    let mut held: u32 = 0;
    let mut word_index = 0usize;
    for _ in 0..count {
        while held < depth {
            let word = read_word32(data, word_index * 4, big_endian);
            accumulator |= u64::from(word) << held;
            held += 32;
            word_index += 1;
        }
        out.push((accumulator & mask) as u32);
        accumulator >>= depth;
        held -= depth;
    }
    Ok(())
}

/// Undoes the Kodak Cineon Draft 4.5 stored orientation, the exact inverse of
/// `stored_samples`.
fn recover_orientation(
    stored: &[u32],
    stored_width: u32,
    stored_height: u32,
    channels: usize,
    orientation: u8,
) -> (u32, u32, Vec<u32>) {
    let transpose = (orientation & 4) != 0;
    let reverse_fast = (orientation & 2) != 0;
    let reverse_slow = (orientation & 1) != 0;
    let (width, height) = if transpose {
        (stored_height, stored_width)
    } else {
        (stored_width, stored_height)
    };
    let mut samples = vec![0u32; (width as usize) * (height as usize) * channels];
    for y in 0..height {
        for x in 0..width {
            let (mut stored_x, mut stored_y) = if transpose { (y, x) } else { (x, y) };
            if reverse_fast {
                stored_x = stored_width - 1 - stored_x;
            }
            if reverse_slow {
                stored_y = stored_height - 1 - stored_y;
            }
            let from = ((stored_y * stored_width + stored_x) * channels as u32) as usize;
            let to = ((y * width + x) * channels as u32) as usize;
            for channel in 0..channels {
                samples[to + channel] = stored[from + channel];
            }
        }
    }
    (width, height, samples)
}

/// Reads a Cineon file, detecting its endianness from the magic number,
/// decoding according to its recorded packing method, and undoing the Kodak 4.5
/// image orientation.
pub fn read(path: &Path) -> R<CineonFile> {
    let file_len = fs::metadata(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?
        .len();
    let _file_lease = reserve_host_memory(file_len, 0)
        .map_err(|e| format!("{OPERATION}: probe {}: {e}", path.display()))?;
    let data = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if data.len() < HEADER_SIZE {
        return Err(format!(
            "{} is too short to be a Cineon file",
            path.display()
        ));
    }
    let magic_be = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let big_endian = if magic_be == MAGIC {
        true
    } else if magic_be == MAGIC.swap_bytes() {
        false
    } else {
        return Err(format!("{} is not a Cineon file", path.display()));
    };
    let read_u32 = |at: usize| -> u32 { read_word32(&data, at, big_endian) };
    let read_f32 = |at: usize| -> f32 { f32::from_bits(read_u32(at)) };
    let image_offset = u64::from(read_u32(4));
    let file_size = u64::from(read_u32(20));
    let version = String::from_utf8_lossy(&data[24..32])
        .trim_matches('\0')
        .to_string();
    let orientation = data[192];
    if orientation > 7 {
        return Err(format!(
            "{} carries invalid Cineon orientation code {orientation}",
            path.display()
        ));
    }
    let element_count = usize::from(data[193]);
    if element_count == 0 || element_count > 8 {
        return Err(format!(
            "{} describes {element_count} image elements",
            path.display()
        ));
    }
    let mut elements = Vec::with_capacity(element_count);
    let mut stored_width = 0u32;
    let mut stored_height = 0u32;
    let mut bit_depth = 0u8;
    for index in 0..element_count {
        let at = 196 + index * 28;
        let descriptor = data[at + 1];
        let depth = data[at + 2];
        let pixels_per_line = read_u32(at + 4);
        let lines_per_element = read_u32(at + 8);
        let name = ELEMENTS
            .iter()
            .find(|(value, _)| *value == descriptor)
            .map(|(_, name)| *name)
            .unwrap_or("Unknown");
        elements.push(CineonElement {
            descriptor,
            name,
            bit_depth: depth,
            pixels_per_line,
            lines_per_element,
            low_data: read_f32(at + 12),
            low_quantity: read_f32(at + 16),
            high_data: read_f32(at + 20),
            high_quantity: read_f32(at + 24),
        });
        if index == 0 {
            stored_width = pixels_per_line;
            stored_height = lines_per_element;
            bit_depth = depth;
        }
    }
    if stored_width == 0 || stored_height == 0 {
        return Err(format!("{} describes an empty picture", path.display()));
    }
    let start = usize::try_from(image_offset)
        .map_err(|_| format!("{} places its picture past its end", path.display()))?;
    if start > data.len() {
        return Err(format!(
            "{} places its picture past its end",
            path.display()
        ));
    }
    let packing_code = data[681];
    let eol_padding = read_u32(684) as usize;
    let per_line = (stored_width as usize)
        .checked_mul(element_count)
        .ok_or("picture scanline overflow")?;
    let total_samples = per_line
        .checked_mul(stored_height as usize)
        .ok_or("picture sample count overflow")?;
    // Admit decoded + recovered sample buffers against the active R16 budget.
    let sample_bytes = bytes((total_samples as u128) * 8)?;
    let _decode_lease = reserve_host_memory(sample_bytes, 0)
        .map_err(|e| format!("{OPERATION}: probe {}: {e}", path.display()))?;

    let body = &data[start..];
    let line_bytes = line_data_bytes(
        per_line,
        bit_depth,
        packing_code,
        body.len(),
        stored_height as usize,
        eol_padding,
    )?;
    let stride = line_bytes
        .checked_add(eol_padding)
        .ok_or("scanline stride overflow")?;
    let required_bytes = stride
        .checked_mul(stored_height as usize)
        .ok_or("picture body size overflow")?;
    if required_bytes > body.len() {
        return Err(format!("{} runs its picture past its end", path.display()));
    }
    let mut stored = Vec::new();
    stored
        .try_reserve_exact(total_samples)
        .map_err(|e| format!("cannot allocate Cineon samples: {e}"))?;
    for line in 0..stored_height as usize {
        let offset = line * stride;
        unpack_line(
            &body[offset..offset + line_bytes],
            per_line,
            bit_depth,
            packing_code,
            big_endian,
            &mut stored,
        )?;
    }
    let (width, height, samples) = recover_orientation(
        &stored,
        stored_width,
        stored_height,
        element_count,
        orientation,
    );
    let industry = GENERIC_HEADER_SIZE as usize;
    Ok(CineonFile {
        version,
        width,
        height,
        stored_width,
        stored_height,
        bit_depth,
        orientation,
        packing: packing_code,
        interleave: data[680],
        image_offset,
        file_size,
        frame_position: i64::from(read_u32(industry + 44)),
        frame_rate: f64::from(read_f32(industry + 48)),
        elements,
        samples,
    })
}

// ---------------------------------------------------------------------------
// Streaming export engines (movie, still folder, timeline EDL)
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
    let fps = header.fps;
    let frame_rate = fps.0 as f64 / f64::from(fps.1.max(1));

    let planned = plan_outputs(&seq_name, frame_count, options, &directory)?;
    let files_lease = reserve_file_list(&planned)?;
    let slot = slot_bytes(width, height, options.bit_depth, options.orientation)?;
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
            let (source_frame, out_path, frame) = item;
            let picture = precision_picture(frame.clone());
            let file_name = out_path
                .file_name()
                .and_then(|v| v.to_str())
                .unwrap_or("frame");
            let bytes = encode_cineon(
                &picture,
                options,
                file_name,
                *source_frame as i64,
                frame_rate,
            )?;
            Ok::<(PathBuf, Vec<u8>), String>((out_path.clone(), bytes))
        });
        max_threads = max_threads.max(receipt.threads);
        for result in encoded {
            let (out_path, data) = result?;
            publish(&out_path, &data)?;
            total_bytes = total_bytes
                .checked_add(data.len() as u64)
                .ok_or("Cineon byte count overflow")?;
        }
    }

    let (stored_w, stored_h) = if (options.orientation & 4) != 0 {
        (height as u32, width as u32)
    } else {
        (width as u32, height as u32)
    };
    let files = planned.into_iter().map(|(_, p)| p).collect();
    Ok(ExportSummary {
        output_dir: directory,
        width: stored_w,
        height: stored_h,
        workers: max_threads.min(workers),
        bytes: total_bytes,
        files,
        _files_lease: files_lease,
    })
}

fn export_folder(request: &Value, folder: &Path, options: &Options) -> R<ExportSummary> {
    let paths = list_folder_stills(folder)?;
    let seq_name = folder
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or(SEQUENCE_NAME)
        .to_string();
    let directory = resolve_output_dir(request, options);
    let planned = plan_outputs(&seq_name, paths.len(), options, &directory)?;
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
    let base_slot = slot_bytes(
        width as usize,
        height as usize,
        options.bit_depth,
        options.orientation,
    )?;
    let slot = base_slot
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
            let (source_frame, src_path, out_path) = item;
            let picture = resize_if_needed(still_picture(src_path)?, width, height);
            let file_name = out_path
                .file_name()
                .and_then(|v| v.to_str())
                .unwrap_or("frame");
            let bytes = encode_cineon(&picture, options, file_name, *source_frame as i64, 0.0)?;
            Ok::<(PathBuf, Vec<u8>), String>((out_path.clone(), bytes))
        });
        max_threads = max_threads.max(receipt.threads);
        for result in encoded {
            let (out_path, data) = result?;
            publish(&out_path, &data)?;
            total_bytes = total_bytes
                .checked_add(data.len() as u64)
                .ok_or("Cineon byte count overflow")?;
        }
    }

    let (stored_w, stored_h) = if (options.orientation & 4) != 0 {
        (height, width)
    } else {
        (width, height)
    };
    let files = planned.into_iter().map(|(_, p)| p).collect();
    Ok(ExportSummary {
        output_dir: directory,
        width: stored_w,
        height: stored_h,
        workers: max_threads.min(workers),
        bytes: total_bytes,
        files,
        _files_lease: files_lease,
    })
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

    let slot = slot_bytes(
        seq_width as usize,
        seq_height as usize,
        options.bit_depth,
        options.orientation,
    )?;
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

    let frame_rate = fps as f64 / f64::from(den.max(1));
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
                    // Drop the previous reel reader before opening the next one.
                    active_movie_reel = None;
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
                        let (timeline_frame, out_path, frame) = item;
                        let picture = resize_if_needed(
                            precision_picture(frame.clone()),
                            seq_width,
                            seq_height,
                        );
                        let file_name = out_path
                            .file_name()
                            .and_then(|v| v.to_str())
                            .unwrap_or("frame");
                        let bytes = encode_cineon(
                            &picture,
                            options,
                            file_name,
                            *timeline_frame as i64,
                            frame_rate,
                        )?;
                        Ok::<(PathBuf, Vec<u8>), String>((out_path.clone(), bytes))
                    });
                max_threads = max_threads.max(receipt.threads);
                for result in encoded {
                    let (out_path, data) = result?;
                    publish(&out_path, &data)?;
                    total_bytes = total_bytes
                        .checked_add(data.len() as u64)
                        .ok_or("Cineon byte count overflow")?;
                }
            }
            TimelineReelMeta::Folder { paths, .. } => {
                active_movie_reel = None;
                let items: Vec<(usize, PathBuf, PathBuf)> = batch_slice
                    .iter()
                    .map(|(timeline_frame, _, reel_frame, out_path)| {
                        (
                            *timeline_frame,
                            paths[*reel_frame].clone(),
                            out_path.clone(),
                        )
                    })
                    .collect();
                let (encoded, receipt) =
                    compute::parallel_map(&topology, OPERATION, &items, |item| {
                        let (timeline_frame, src_path, out_path) = item;
                        let picture =
                            resize_if_needed(still_picture(src_path)?, seq_width, seq_height);
                        let file_name = out_path
                            .file_name()
                            .and_then(|v| v.to_str())
                            .unwrap_or("frame");
                        let bytes = encode_cineon(
                            &picture,
                            options,
                            file_name,
                            *timeline_frame as i64,
                            frame_rate,
                        )?;
                        Ok::<(PathBuf, Vec<u8>), String>((out_path.clone(), bytes))
                    });
                max_threads = max_threads.max(receipt.threads);
                for result in encoded {
                    let (out_path, data) = result?;
                    publish(&out_path, &data)?;
                    total_bytes = total_bytes
                        .checked_add(data.len() as u64)
                        .ok_or("Cineon byte count overflow")?;
                }
            }
        }
        cursor = run_end;
    }

    let (stored_w, stored_h) = if (options.orientation & 4) != 0 {
        (seq_height, seq_width)
    } else {
        (seq_width, seq_height)
    };
    let files = planned.into_iter().map(|(_, p)| p).collect();
    Ok(ExportSummary {
        output_dir: directory,
        width: stored_w,
        height: stored_h,
        workers: max_threads.min(workers),
        bytes: total_bytes,
        files,
        _files_lease: files_lease,
    })
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

/// Runs the operation: an export writes a Cineon sequence, a probe reads one
/// Cineon file back.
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
        } else if path.is_file() {
            export_movie(request, path, &options)?
        } else {
            return Err(format!("the source {} does not exist", path.display()));
        }
    };

    let orientation = ORIENTATIONS
        .iter()
        .find(|entry| entry.1 == options.orientation)
        .map(|entry| entry.0)
        .unwrap_or("unknown");
    Ok(json!({
        "operation": OPERATION,
        "action": "export",
        "source": field_text(request, "source", ""),
        "output_dir": summary.output_dir.display().to_string(),
        "frames": summary.files.len(),
        "width": summary.width,
        "height": summary.height,
        "bit_depth": options.bit_depth,
        "orientation": orientation,
        "encoding": if matches!(options.transfer, Transfer::Log) { "log" } else { "linear" },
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
    let file = read(path)?;
    let mut channels = Vec::with_capacity(ELEMENTS.len());
    for channel in 0..ELEMENTS.len() {
        let name = ELEMENTS[channel].1;
        let mut minimum = u32::MAX;
        let mut maximum = 0u32;
        let mut total = 0u64;
        let mut count = 0u64;
        for pixel in file.samples.chunks_exact(ELEMENTS.len()) {
            let sample = pixel[channel];
            minimum = minimum.min(sample);
            maximum = maximum.max(sample);
            total += u64::from(sample);
            count += 1;
        }
        channels.push(json!({
            "name": name,
            "minimum": if count == 0 { 0 } else { minimum },
            "maximum": maximum,
            "mean": if count == 0 { 0.0 } else { total as f64 / count as f64 },
        }));
    }
    let orientation = ORIENTATIONS
        .iter()
        .find(|entry| entry.1 == file.orientation)
        .map(|entry| entry.0)
        .unwrap_or("unknown");
    Ok(json!({
        "operation": OPERATION,
        "action": "probe",
        "path": path.display().to_string(),
        "version": file.version,
        "width": file.width,
        "height": file.height,
        "stored_width": file.stored_width,
        "stored_height": file.stored_height,
        "bit_depth": file.bit_depth,
        "orientation": file.orientation,
        "orientation_name": orientation,
        "packing": file.packing,
        "interleave": file.interleave,
        "image_offset": file.image_offset,
        "file_size": file.file_size,
        "frame_position": file.frame_position,
        "frame_rate": file.frame_rate,
        "elements": file
            .elements
            .iter()
            .map(|element| json!({
                "descriptor": element.descriptor,
                "name": element.name,
                "bit_depth": element.bit_depth,
                "pixels_per_line": element.pixels_per_line,
                "lines_per_element": element.lines_per_element,
                "low_data": element.low_data,
                "low_quantity": element.low_quantity,
                "high_data": element.high_data,
                "high_quantity": element.high_quantity,
            }))
            .collect::<Vec<_>>(),
        "channels": channels,
        "samples": file.samples,
    }))
}
