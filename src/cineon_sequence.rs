//! Cineon image-sequence export.
//!
//! Writes one Cineon file for every image in a timeline or a source, in the
//! Kodak Cineon layout: a 1024-byte generic header, a 1024-byte industry
//! header, then the packed image samples. Bit depth, image orientation,
//! sample transfer, the frame range and the output naming are all
//! runtime-configurable. A probe action reads a Cineon file back, detecting
//! the file's endianness and undoing the recorded image orientation.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::time_remap::{Colour, Picture};
use crate::timeline_edl::{Rational, TrackKind};

type R<T> = Result<T, String>;

/// The operation this module handles.
pub const OPERATION: &str = "cineon_sequence_export";

/// The magic number every Cineon file starts with.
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

/// The orientation codes the generic header records, with their names.
pub const ORIENTATIONS: [(&str, u8); 8] = [
    ("left_to_right_top_to_bottom", 0),
    ("right_to_left_top_to_bottom", 1),
    ("left_to_right_bottom_to_top", 2),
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
/// The number of decoded pictures held for random access.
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

fn reel_map(input: &Value) -> R<Vec<(String, PathBuf)>> {
    let Some(sources) = input.get("sources").and_then(Value::as_object) else {
        return Ok(Vec::new());
    };
    let mut reels = Vec::with_capacity(sources.len());
    for (name, value) in sources {
        let path = value
            .as_str()
            .ok_or_else(|| format!("the reel {name} must name a path"))?;
        reels.push((name.clone(), PathBuf::from(path)));
    }
    Ok(reels)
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
// Sources
// ---------------------------------------------------------------------------

struct Sequence {
    name: String,
    frame_rate: f64,
    frames: Vec<Picture>,
}

struct Reel {
    fps: (u32, u32),
    frames: Vec<Picture>,
}

fn precision_picture(frame: crate::footage::PrecisionFrame) -> Picture {
    match frame {
        crate::footage::PrecisionFrame::Yuv(picture) => picture.to_picture16(),
        crate::footage::PrecisionFrame::Rgb16(picture) => picture,
    }
}

fn read_reel(path: &Path, cache_frames: usize) -> R<Reel> {
    let mut reader = crate::footage::PrecisionVideoReader::open(path, cache_frames)?;
    let (frame_count, fps) = {
        let header = reader.header();
        (header.frame_count, header.fps)
    };
    let mut frames = Vec::with_capacity(frame_count);
    for index in 0..frame_count {
        frames.push(precision_picture(reader.load_frame(index)?));
    }
    Ok(Reel { fps, frames })
}

fn still_picture(path: &Path) -> R<Picture> {
    let data = fs::read(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let scene = if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        crate::photo_slideshow::jpeg::decode(&data)?
    } else {
        crate::output_projector::still_picture(path, &data)?
    };
    let samples = scene.samples();
    let width = scene.width();
    let height = scene.height();
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for chunk in samples.chunks_exact(4) {
        pixels.push(Colour::new(chunk[0], chunk[1], chunk[2]));
    }
    Picture::with_alpha(width, height, pixels, None).map_err(|e| e.to_string())
}

fn folder_pictures(folder: &Path) -> R<Vec<Picture>> {
    let entries = fs::read_dir(folder)
        .map_err(|e| format!("cannot read {}: {e}", folder.display()))?;
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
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
        })
        .collect();
    paths.sort();
    let mut frames = Vec::with_capacity(paths.len());
    for path in &paths {
        frames.push(still_picture(path)?);
    }
    if frames.is_empty() {
        return Err(format!(
            "the folder {} holds no still images",
            folder.display()
        ));
    }
    normalize_sizes(&mut frames);
    Ok(frames)
}

/// Brings every picture in a sequence to the size of the first, so one Cineon
/// header describes the whole sequence.
fn normalize_sizes(frames: &mut Vec<Picture>) {
    let Some(first) = frames.first() else {
        return;
    };
    let width = first.width();
    let height = first.height();
    for frame in frames.iter_mut() {
        if frame.width() != width || frame.height() != height {
            *frame = resize(frame, width, height);
        }
    }
}

fn resize(picture: &Picture, width: u32, height: u32) -> Picture {
    let source_width = picture.width();
    let source_height = picture.height();
    if source_width == width && source_height == height {
        return picture.clone();
    }
    let pixels = picture.pixels();
    let mut resized = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let source_y = (u64::from(y) * u64::from(source_height)) / u64::from(height);
        for x in 0..width {
            let source_x = (u64::from(x) * u64::from(source_width)) / u64::from(width);
            resized.push(pixels[(source_y * u64::from(source_width) + source_x) as usize].clone());
        }
    }
    Picture::with_alpha(width, height, resized, None).unwrap_or_else(|_| picture.clone())
}

/// Converts a timeline timecode to a frame index at the given rate, the same
/// way the edit lane does.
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

fn timeline_frames(request: &Value, cache_frames: usize) -> R<Sequence> {
    let text = edit_decision_list(request)?;
    if text.trim().is_empty() {
        return Err("a timeline needs an edit decision list".into());
    }
    let fps = field_uint(request, "fps", 24)?;
    let den = field_uint(request, "denominator", 1)?;
    let rate = Rational::checked_new(i64::from(fps), i64::from(den))
        .filter(|value| value.is_positive())
        .ok_or("the timeline frame rate must be a positive fraction")?;
    let timeline = crate::timeline_edl::Timeline::from_edl_text(&text, rate)
        .map_err(|e| e.to_string())?;
    let mut reels: BTreeMap<String, Reel> = BTreeMap::new();
    for (reel, path) in reel_map(request)? {
        if !path.is_file() {
            return Err(format!("the reel {reel} does not name a media file"));
        }
        reels.insert(reel, read_reel(&path, cache_frames)?);
    }
    let mut frames: Vec<Picture> = Vec::new();
    for track in &timeline.tracks {
        if track.kind != TrackKind::Video {
            continue;
        }
        for clip in &track.clips {
            let reel = reels
                .get(&clip.reel)
                .ok_or("the timeline cuts a reel that was never supplied")?;
            let start = position(clip.source_in, reel.fps.0, reel.fps.1)?;
            let end = position(clip.source_out, reel.fps.0, reel.fps.1)?;
            if start >= end || end > reel.frames.len() {
                return Err("the timeline cuts a source range the reel does not carry".into());
            }
            for index in start..end {
                frames.push(reel.frames[index].clone());
            }
        }
    }
    if frames.is_empty() {
        return Err("the timeline cuts no pictures".into());
    }
    normalize_sizes(&mut frames);
    let frame_rate = fps as f64 / f64::from(den.max(1));
    Ok(Sequence {
        name: SEQUENCE_NAME.to_string(),
        frame_rate,
        frames,
    })
}

fn sequence(request: &Value, cache_frames: usize) -> R<Sequence> {
    if !field_text(request, "text", "").trim().is_empty() {
        return timeline_frames(request, cache_frames);
    }
    let source = field_text(request, "source", "");
    if source.trim().is_empty() {
        return Err("the source must name a media file or a folder of still images".into());
    }
    let path = Path::new(&source);
    if path.is_dir() {
        let frames = folder_pictures(path)?;
        let name = path
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or(SEQUENCE_NAME)
            .to_string();
        return Ok(Sequence {
            name,
            frame_rate: 0.0,
            frames,
        });
    }
    if !path.is_file() {
        return Err(format!("the source {} does not exist", path.display()));
    }
    let reel = read_reel(path, cache_frames)?;
    if reel.frames.is_empty() {
        return Err(format!("the source {} carries no pictures", path.display()));
    }
    let name = path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or(SEQUENCE_NAME)
        .to_string();
    let denominator = reel.fps.1.max(1);
    let frame_rate = reel.fps.0 as f64 / denominator as f64;
    Ok(Sequence {
        name,
        frame_rate,
        frames: reel.frames,
    })
}

// ---------------------------------------------------------------------------
// Output naming
// ---------------------------------------------------------------------------

fn output_name(pattern: &str, digits: u32, name: &str, frame: u32, source_frame: u32) -> String {
    let pad = |value: u32| format!("{value:0width$}", width = digits as usize);
    pattern
        .replace("{name}", name)
        .replace("{frame}", &pad(frame))
        .replace("{source_frame}", &pad(source_frame))
}

fn source_directory(request: &Value) -> Option<PathBuf> {
    let source = field_text(request, "source", "");
    let path = Path::new(&source);
    if path.is_file() {
        return path.parent().map(|value| value.to_path_buf());
    }
    if path.is_dir() {
        return Some(path.to_path_buf());
    }
    None
}

// ---------------------------------------------------------------------------
// The Cineon container
// ---------------------------------------------------------------------------

fn put_u32(buffer: &mut [u8], at: usize, value: u32) {
    buffer[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_i32(buffer: &mut [u8], at: usize, value: i32) {
    buffer[at..at + 4].copy_from_slice(&(value as u32).to_le_bytes());
}

fn put_f32(buffer: &mut [u8], at: usize, value: f32) {
    buffer[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_text(buffer: &mut [u8], at: usize, length: usize, value: &str) {
    let bytes = value.as_bytes();
    let count = bytes.len().min(length);
    buffer[at..at + count].copy_from_slice(&bytes[..count]);
}

/// The packing method recorded in the generic header. Tight bit packing is
/// the only method the reference reader dispatches on for 10 and 12 bit; for
/// 8 and 16 bit the reader dispatches on the component data size and ignores
/// this field, so the byte and word boundary codes are recorded for clarity.
fn packing(bit_depth: u8) -> u8 {
    match bit_depth {
        8 => 2,
        16 => 4,
        _ => 0,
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
    // The Rec. 709 primaries and white point.
    put_f32(&mut buffer, 420, 0.3127);
    put_f32(&mut buffer, 424, 0.3290);
    put_f32(&mut buffer, 428, 0.6400);
    put_f32(&mut buffer, 432, 0.3300);
    put_f32(&mut buffer, 436, 0.3000);
    put_f32(&mut buffer, 440, 0.6000);
    put_f32(&mut buffer, 444, 0.1500);
    put_f32(&mut buffer, 448, 0.0600);
    buffer[680] = 0;
    buffer[681] = packing(bit_depth);
    buffer[682] = 0;
    buffer[683] = 0;
    put_u32(&mut buffer, 684, 0);
    put_u32(&mut buffer, 688, 0);
    put_i32(&mut buffer, 712, 0);
    put_i32(&mut buffer, 716, 0);
    put_f32(&mut buffer, 972, 1.0);
    put_f32(&mut buffer, 976, 1.0);
    put_f32(&mut buffer, 980, 1.0);
    // The industry header: an empty film edge code, then the frame position
    // and rate. The industry header carries no frame count.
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

/// Maps one full-range sample to a Cineon code value. A log picture carries
/// the base-10 logarithm of the exposure between the two reference points; a
/// linear picture carries the exposure scaled to the deepest code.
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

/// Lays a picture's samples out in stored order, applying the image
/// orientation: codes 4 to 7 transpose, the odd codes mirror horizontally and
/// codes 2, 3, 6 and 7 mirror vertically.
fn stored_samples(picture: &Picture, orientation: u8) -> (u32, u32, Vec<u16>) {
    let width = picture.width();
    let height = picture.height();
    let pixels = picture.pixels();
    let mirror_horizontal = matches!(orientation, 1 | 3 | 5 | 7);
    let mirror_vertical = matches!(orientation, 2 | 3 | 6 | 7);
    let transpose = orientation >= 4;
    let (stored_width, stored_height) = if transpose {
        (height, width)
    } else {
        (width, height)
    };
    let mut samples = vec![0u16; (stored_width * stored_height * 3) as usize];
    for y in 0..height {
        for x in 0..width {
            let colour = &pixels[(y * width + x) as usize];
            let (mut stored_x, mut stored_y) = if transpose { (y, x) } else { (x, y) };
            if mirror_horizontal {
                stored_x = stored_width - 1 - stored_x;
            }
            if mirror_vertical {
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

/// Packs one line of samples. An 8 bit sample is one byte and a 16 bit sample
/// one little-endian word; a 10 or 12 bit sample is packed tightly into a
/// stream of little-endian 32 bit words, the method the reference reader
/// dispatches on for those depths.
fn pack_line(out: &mut Vec<u8>, samples: &[u32], bit_depth: u8) {
    match bit_depth {
        8 => {
            for &sample in samples {
                out.push(sample as u8);
            }
        }
        16 => {
            for &sample in samples {
                out.extend_from_slice(&(sample as u16).to_le_bytes());
            }
        }
        _ => {
            let mut accumulator: u64 = 0;
            let mut held: u32 = 0;
            for &sample in samples {
                accumulator |= u64::from(sample) << held;
                held += u32::from(bit_depth);
                while held >= 32 {
                    out.extend_from_slice(&(accumulator as u32).to_le_bytes());
                    accumulator >>= 32;
                    held -= 32;
                }
            }
            if held > 0 {
                out.extend_from_slice(&(accumulator as u32).to_le_bytes());
            }
        }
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
    let mut codes = Vec::with_capacity(samples.len());
    for sample in &samples {
        codes.push(code(*sample, options.bit_depth, options.transfer, options.reference));
    }
    let per_line = width as usize * ELEMENTS.len();
    let mut line = Vec::with_capacity(per_line);
    for y in 0..height as usize {
        line.clear();
        line.extend_from_slice(&codes[y * per_line..(y + 1) * per_line]);
        pack_line(&mut buffer, &line, options.bit_depth);
    }
    let file_size = buffer.len() as u32;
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

/// Unpacks `count` samples of the given bit depth. The 32 bit words of a
/// tightly packed 10 or 12 bit line are read with the file's endianness and
/// then unwound least-significant-bit first, the inverse of `pack_line`.
fn unpack(data: &[u8], count: usize, bit_depth: u8, big_endian: bool) -> R<Vec<u32>> {
    let mut samples = Vec::with_capacity(count);
    match bit_depth {
        8 => {
            if data.len() < count {
                return Err("the picture runs past the end of the file".into());
            }
            samples.extend(data[..count].iter().map(|&byte| u32::from(byte)));
        }
        16 => {
            if data.len() < count * 2 {
                return Err("the picture runs past the end of the file".into());
            }
            for index in 0..count {
                let at = index * 2;
                let word = if big_endian {
                    u16::from_be_bytes([data[at], data[at + 1]])
                } else {
                    u16::from_le_bytes([data[at], data[at + 1]])
                };
                samples.push(u32::from(word));
            }
        }
        10 | 12 => {
            let depth = u32::from(bit_depth);
            let words_needed = (count * usize::from(bit_depth) + 31) / 32;
            if data.len() < words_needed * 4 {
                return Err("the picture runs past the end of the file".into());
            }
            let mut words = Vec::with_capacity(words_needed);
            for chunk in data[..words_needed * 4].chunks(4) {
                let mut bytes = [0u8; 4];
                bytes.copy_from_slice(chunk);
                words.push(if big_endian {
                    u32::from_be_bytes(bytes)
                } else {
                    u32::from_le_bytes(bytes)
                });
            }
            let mask = (1u64 << depth) - 1;
            let mut accumulator: u64 = 0;
            let mut held: u32 = 0;
            let mut word_index = 0usize;
            for _ in 0..count {
                while held < depth {
                    accumulator |= u64::from(words[word_index]) << held;
                    held += 32;
                    word_index += 1;
                }
                samples.push((accumulator & mask) as u32);
                accumulator >>= depth;
                held -= depth;
            }
        }
        other => return Err(format!("the picture carries {other} bits per sample")),
    }
    Ok(samples)
}

/// Undoes the stored image orientation, the exact inverse of the forward
/// transform in `stored_samples`.
fn recover_orientation(
    stored: &[u32],
    stored_width: u32,
    stored_height: u32,
    channels: usize,
    orientation: u8,
) -> (u32, u32, Vec<u32>) {
    let mirror_horizontal = matches!(orientation, 1 | 3 | 5 | 7);
    let mirror_vertical = matches!(orientation, 2 | 3 | 6 | 7);
    let transpose = orientation >= 4;
    let (width, height) = if transpose {
        (stored_height, stored_width)
    } else {
        (stored_width, stored_height)
    };
    let mut samples = vec![0u32; (width as usize) * (height as usize) * channels];
    for y in 0..height {
        for x in 0..width {
            let (mut stored_x, mut stored_y) = if transpose { (y, x) } else { (x, y) };
            if mirror_horizontal {
                stored_x = stored_width - 1 - stored_x;
            }
            if mirror_vertical {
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

/// Reads a Cineon file, detecting its endianness from the magic number and
/// undoing the recorded image orientation.
pub fn read(path: &Path) -> R<CineonFile> {
    let data = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if data.len() < HEADER_SIZE {
        return Err(format!("{} is too short to be a Cineon file", path.display()));
    }
    let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let big_endian = if magic == MAGIC {
        false
    } else if magic == MAGIC.swap_bytes() {
        true
    } else {
        return Err(format!("{} is not a Cineon file", path.display()));
    };
    let read_u32 = |at: usize| -> u32 {
        let bytes = [data[at], data[at + 1], data[at + 2], data[at + 3]];
        if big_endian {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        }
    };
    let read_f32 = |at: usize| -> f32 { f32::from_bits(read_u32(at)) };
    let image_offset = u64::from(read_u32(4));
    let file_size = u64::from(read_u32(20));
    let version = String::from_utf8_lossy(&data[24..32])
        .trim_matches('\0')
        .to_string();
    let orientation = data[192];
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
        return Err(format!(
            "{} describes an empty picture",
            path.display()
        ));
    }
    let start = image_offset as usize;
    if start > data.len() {
        return Err(format!(
            "{} places its picture past its end",
            path.display()
        ));
    }
    let per_line = stored_width as usize * element_count;
    let body = &data[start..];
    let mut stored = Vec::with_capacity(per_line * stored_height as usize);
    for line in 0..stored_height as usize {
        let (offset, end) = match bit_depth {
            8 => (line * per_line, (line + 1) * per_line),
            16 => (line * per_line * 2, (line + 1) * per_line * 2),
            _ => {
                let words = (per_line * usize::from(bit_depth) + 31) / 32;
                (line * words * 4, (line + 1) * words * 4)
            }
        };
        if end > body.len() {
            return Err(format!(
                "{} runs its picture past its end",
                path.display()
            ));
        }
        stored.extend(unpack(&body[offset..end], per_line, bit_depth, big_endian)?);
    }
    let (width, height, samples) =
        recover_orientation(&stored, stored_width, stored_height, element_count, orientation);
    let industry = GENERIC_HEADER_SIZE as usize;
    Ok(CineonFile {
        version,
        width,
        height,
        stored_width,
        stored_height,
        bit_depth,
        orientation,
        packing: data[681],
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

fn planned(request: &Value, options: &Options) -> R<(Sequence, Vec<(u32, PathBuf)>)> {
    let sequence = sequence(request, options.cache_frames)?;
    let available = sequence.frames.len() as u32;
    if available == 0 {
        return Err("the source carries no pictures".into());
    }
    let first = options.first_frame.min(available - 1);
    let take = if options.frame_count == 0 {
        available - first
    } else {
        options.frame_count.min(available - first)
    };
    if take == 0 {
        return Err(format!(
            "the frame range starting at {first} of {available} pictures takes none"
        ));
    }
    let directory = if options.output_dir.as_os_str().is_empty() {
        source_directory(request).unwrap_or_else(|| PathBuf::from("."))
    } else {
        options.output_dir.clone()
    };
    fs::create_dir_all(&directory)
        .map_err(|e| format!("cannot create {}: {e}", directory.display()))?;
    let mut written = Vec::with_capacity(take as usize);
    for step in 0..take {
        let source_frame = first + step * options.frame_step;
        if source_frame >= available {
            break;
        }
        let name = output_name(
            &options.name_pattern,
            options.frame_digits,
            &sequence.name,
            step,
            source_frame,
        );
        written.push((source_frame, directory.join(name)));
    }
    if written.is_empty() {
        return Err("the frame range takes no pictures".into());
    }
    Ok((sequence, written))
}

fn export(request: &Value) -> R<Value> {
    let options = options(request)?;
    let (sequence, written) = planned(request, &options)?;
    let Sequence {
        frame_rate,
        frames,
        name: _,
    } = sequence;
    let pictures = Arc::new(frames);
    let total = written.len();
    let written = Arc::new(written);
    let options = Arc::new(options);
    let next = Arc::new(AtomicUsize::new(0));
    let failures: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let workers = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .min(total);
    let started = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let next = Arc::clone(&next);
            let pictures = Arc::clone(&pictures);
            let written = Arc::clone(&written);
            let options = Arc::clone(&options);
            let failures = Arc::clone(&failures);
            scope.spawn(move || loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= total {
                    break;
                }
                let (source_frame, path) = &written[index];
                let picture = &pictures[*source_frame as usize];
                let file_name = path
                    .file_name()
                    .and_then(|value| value.to_str())
                    .unwrap_or("frame")
                    .to_string();
                let result = encode_cineon(
                    picture,
                    &options,
                    &file_name,
                    i64::from(*source_frame),
                    frame_rate,
                )
                .and_then(|bytes| {
                    fs::write(path, bytes)
                        .map_err(|e| format!("cannot write {}: {e}", path.display()))
                });
                if let Err(error) = result {
                    failures
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push(error);
                }
            });
        }
    });
    let failures = failures.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if !failures.is_empty() {
        return Err(failures.join("; "));
    }
    let bytes: u64 = written
        .iter()
        .map(|(_, path)| fs::metadata(path).map(|metadata| metadata.len()).unwrap_or(0))
        .sum();
    let (width, height, _) = stored_samples(&pictures[0], options.orientation);
    let orientation = ORIENTATIONS
        .iter()
        .find(|entry| entry.1 == options.orientation)
        .map(|entry| entry.0)
        .unwrap_or("unknown");
    Ok(json!({
        "operation": OPERATION,
        "action": "export",
        "source": field_text(request, "source", ""),
        "output_dir": options.output_dir.display().to_string(),
        "frames": written.len(),
        "width": width,
        "height": height,
        "bit_depth": options.bit_depth,
        "orientation": orientation,
        "encoding": if matches!(options.transfer, Transfer::Log) { "log" } else { "linear" },
        "workers": workers,
        "bytes": bytes,
        "elapsed_ms": started.elapsed().as_millis(),
        "files": written
            .iter()
            .map(|(_, path)| path.display().to_string())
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