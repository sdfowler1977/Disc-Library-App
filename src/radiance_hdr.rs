//! Radiance HDR RGBE export: a high-dynamic-range image sequence written and
//! read by the product's own encoder and decoder, with no third-party engine.
//!
//! The Radiance HDR (`.hdr`) container stores each picture as RGBE pixels —
//! three 8-bit mantissas and an 8-bit shared exponent — behind an ASCII header
//! (the `#?RADIANCE` magic, a `FORMAT` line, an `EXPOSURE` line, and a
//! `-Y <rows> +X <columns>` resolution line). A pixel whose channels all sit
//! below 1e-32 is stored as zero; values above 2^127 saturate at the largest
//! representable exponent. Run-length encoding introduces 1..=128 literal
//! bytes with a leading count and repeats the next byte 257 minus a leading
//! count of 129..=255.
//!
//! The operation exports the frames of a media timeline or still source as a
//! numbered sequence of `.hdr` pictures. Source pixels are lifted to light
//! values through their transfer curve — PQ signals become absolute nits
//! against the 10000 nit reference, HLG signals against the frame's content
//! peak, and standard signals become relative linear light — then composited
//! over the chosen background when the source carries alpha, exposed by the
//! configured factor, and encoded. Every written file is re-read and decoded
//! and compared against the light values that produced it before the export
//! reports success.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::hdr_color::{TransferFunction, QUANTISER_PEAK};
use crate::memory_budget::host_cpu_cores;
use crate::preview_media_io::{read_source_frame, FrameData, FrameSelector};

/// A pixel whose every channel sits below this is stored as a zero pixel.
const ZERO_THRESHOLD: f64 = 1e-32;
/// The largest exponent a stored channel can carry; 2^127 saturates above it.
const MAX_EXPONENT: i32 = 127;
/// The largest picture the decoder allocates: 268 million pixels, one gibibyte
/// of RGBE data.
const MAX_PIXELS: usize = 1 << 28;

/// The field names a request, a saved default, or a dotted setting may carry.
const FIELDS: [&str; 12] = [
    "source",
    "output_dir",
    "compression",
    "exposure",
    "row_order",
    "start_frame",
    "end_frame",
    "frame_rate",
    "name_prefix",
    "number_digits",
    "number_start",
    "background",
];

/// One decoded Radiance HDR picture.
#[derive(Debug)]
pub struct DecodedHdr {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// True when the pixel data carries run-length encoding.
    pub rle: bool,
    /// The EXPOSURE the header records.
    pub exposure: f64,
    /// The GAMMA the header records; 1.0 when the header omits it.
    pub gamma: f64,
    /// The picture's light values, top row first, row major.
    pub pixels: Vec<[f64; 3]>,
}

// ---------------------------------------------------------------------------
// Validation of the operation's fields.
// ---------------------------------------------------------------------------

/// Validate a partial or complete set of the operation's field values. Every
/// field is optional; a supplied value must name a path, carry a supported
/// choice, or hold a number inside the field's range.
pub fn validate_defaults(values: &Map<String, Value>) -> Result<(), String> {
    for key in values.keys() {
        if !FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown radiance_hdr_export field {key:?}"));
        }
    }
    if let Some(value) = values.get("compression") {
        choice(value, "compression", &["rle", "none"])?;
    }
    if let Some(value) = values.get("exposure") {
        let number = number(value, "exposure")?;
        if !number.is_finite() || number < 0.0 {
            return Err(format!(
                "exposure must be a finite number of 0 or more, found {number}"
            ));
        }
    }
    if let Some(value) = values.get("row_order") {
        choice(value, "row_order", &["top_down", "bottom_up"])?;
    }
    if let Some(value) = values.get("frame_rate") {
        let text = text(value, "frame_rate")?;
        if !text.eq_ignore_ascii_case("source") {
            parse_frame_rate(text)?;
        }
    }
    if let Some(value) = values.get("name_prefix") {
        let prefix = text(value, "name_prefix")?;
        if prefix.contains('/')
            || prefix.contains('\\')
            || prefix.contains('\0')
            || prefix.chars().any(char::is_control)
        {
            return Err(format!(
                "name_prefix must not carry a path separator or control character, found {prefix:?}"
            ));
        }
    }
    if let Some(value) = values.get("number_digits") {
        let number = number(value, "number_digits")?;
        if !number.is_finite() || number.fract() != 0.0 || number < 1.0 || number > 12.0 {
            return Err(format!(
                "number_digits must be a whole number of 1 to 12, found {number}"
            ));
        }
    }
    if let Some(value) = values.get("number_start") {
        let number = number(value, "number_start")?;
        if !number.is_finite() || number.fract() != 0.0 || number < 0.0 || number > u64::MAX as f64
        {
            return Err(format!(
                "number_start must be a whole number of 0 or more, found {number}"
            ));
        }
    }
    if let Some(value) = values.get("background") {
        choice(value, "background", &["black", "white"])?;
    }
    for key in ["start_frame", "end_frame"] {
        if let Some(value) = values.get(key) {
            let number = number(value, key)?;
            if !number.is_finite() || number.fract() != 0.0 || number < 0.0 || number > u64::MAX as f64
            {
                return Err(format!(
                    "{key} must be a whole number of 0 or more, found {number}"
                ));
            }
        }
    }
    for key in ["source", "output_dir"] {
        if let Some(value) = values.get(key) {
            match value.as_str() {
                Some(text) if !text.trim().is_empty() => {}
                _ => return Err(format!("{key} must name a path")),
            }
        }
    }
    Ok(())
}

fn text<'a>(value: &'a Value, key: &'a str) -> Result<&'a str, String> {
    value
        .as_str()
        .ok_or_else(|| format!("{key} must be text, found {}", kind(value)))
}

fn kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "text",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn choice<'a>(
    value: &'a Value,
    key: &'a str,
    allowed: &[&'a str],
) -> Result<&'a str, String> {
    let found = text(value, key)?;
    if allowed.contains(&found) {
        Ok(found)
    } else {
        Err(format!(
            "{key} must be one of {}, found {found:?}",
            allowed.join(", ")
        ))
    }
}

fn number(value: &Value, key: &str) -> Result<f64, String> {
    value
        .as_f64()
        .ok_or_else(|| format!("{key} must be a number, found {}", kind(value)))
}

fn required_text(values: &Map<String, Value>, key: &str) -> Result<PathBuf, String> {
    match values.get(key).and_then(Value::as_str) {
        Some(found) if !found.trim().is_empty() => Ok(PathBuf::from(found.trim())),
        _ => Err(format!("{key} must name a path")),
    }
}

fn optional_choice(
    values: &Map<String, Value>,
    key: &str,
    allowed: &[&str],
    default: &str,
) -> Result<String, String> {
    match values.get(key) {
        None => Ok(default.to_owned()),
        Some(value) => Ok(choice(value, key, allowed)?.to_owned()),
    }
}

fn optional_number(values: &Map<String, Value>, key: &str, default: f64) -> Result<f64, String> {
    match values.get(key) {
        None => Ok(default),
        Some(value) => number(value, key),
    }
}

/// The rate a `frame_rate` field names, or None for the source's own rate.
fn parse_frame_rate(found: &str) -> Result<Option<f64>, String> {
    let trimmed = found.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("source") {
        return Ok(None);
    }
    let rate = match trimmed.split_once('/') {
        Some((numerator, denominator)) => {
            let numerator: f64 = numerator
                .trim()
                .parse()
                .map_err(|_| rate_error(found))?;
            let denominator: f64 = denominator
                .trim()
                .parse()
                .map_err(|_| rate_error(found))?;
            if numerator <= 0.0 || denominator <= 0.0 {
                return Err(rate_error(found));
            }
            numerator / denominator
        }
        None => trimmed.parse::<f64>().map_err(|_| rate_error(found))?,
    };
    if !rate.is_finite() || rate <= 0.0 {
        return Err(rate_error(found));
    }
    Ok(Some(rate))
}

fn rate_error(found: &str) -> String {
    format!(
        "frame_rate must be \"source\", a positive rate, or a numerator/denominator pair, found {found:?}"
    )
}

// ---------------------------------------------------------------------------
// The RGBE codec.
// ---------------------------------------------------------------------------

/// Split a positive finite value into a mantissa in [0.5, 1) and an exponent
/// so that the value equals mantissa * 2^exponent.
fn split_power_of_two(value: f64) -> (f64, i32) {
    let mut exponent = value.log2().floor() as i32 + 1;
    let mut mantissa = value * 2f64.powi(-exponent);
    if mantissa >= 1.0 {
        mantissa *= 0.5;
        exponent += 1;
    } else if mantissa < 0.5 {
        mantissa *= 2.0;
        exponent -= 1;
    }
    (mantissa, exponent)
}

/// Encode one pixel into its four RGBE bytes. Channels below the zero
/// threshold leave the pixel black; the shared exponent tracks the largest
/// channel and saturates at 2^127 above it.
fn encode_rgbe_pixel(rgb: [f64; 3], out: &mut [u8; 4]) {
    let mut channels = [0.0f64; 3];
    let mut value = 0.0f64;
    for (channel, sample) in channels.iter_mut().zip(rgb) {
        let sample = if sample.is_nan() {
            0.0
        } else {
            sample.clamp(0.0, f64::MAX)
        };
        *channel = sample;
        value = value.max(sample);
    }
    if !(value > ZERO_THRESHOLD) {
        out.copy_from_slice(&[0, 0, 0, 0]);
        return;
    }
    let (_, exponent) = split_power_of_two(value);
    let exponent = exponent.clamp(-127, MAX_EXPONENT);
    let scale = 2f64.powi(8 - exponent);
    for (channel, mantissa) in out[..3].iter_mut().zip(channels) {
        *channel = (mantissa * scale).round().clamp(0.0, 255.0) as u8;
    }
    out[3] = (exponent + 128) as u8;
}

/// Run-length encode the pixel bytes: a count of 1..=128 introduces that many
/// literal bytes, and a count of 129..=255 repeats the next byte 257 minus the
/// count times.
fn run_length_encode(input: &[u8], out: &mut Vec<u8>) {
    let mut position = 0;
    while position < input.len() {
        let mut run = 1;
        while run < 128
            && position + run < input.len()
            && input[position + run] == input[position]
        {
            run += 1;
        }
        if run >= 3 {
            out.push((257 - run) as u8);
            out.push(input[position]);
            position += run;
            continue;
        }
        let mut literal = 0;
        while literal < 128 && position + literal < input.len() {
            let next = position + literal;
            if next + 2 < input.len()
                && input[next] == input[next + 1]
                && input[next] == input[next + 2]
            {
                break;
            }
            literal += 1;
        }
        out.push(literal as u8);
        out.extend_from_slice(&input[position..position + literal]);
        position += literal;
    }
}

/// Decode a run-length stream into exactly `expected` bytes.
fn run_length_decode(input: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(expected);
    let mut position = 0;
    while out.len() < expected {
        let Some(&count) = input.get(position) else {
            return Err(
                "Radiance HDR run-length stream ends before the resolution is filled".into()
            );
        };
        position += 1;
        if count > 128 {
            let repeat = 257 - count as usize;
            let Some(&byte) = input.get(position) else {
                return Err("Radiance HDR run-length stream ends mid-run".into());
            };
            position += 1;
            out.resize(out.len() + repeat, byte);
        } else {
            let end = position + count as usize;
            let Some(chunk) = input.get(position..end) else {
                return Err("Radiance HDR run-length literal run is truncated".into());
            };
            out.extend_from_slice(chunk);
            position = end;
        }
    }
    if out.len() != expected {
        return Err(format!(
            "Radiance HDR run-length stream carries {} bytes, expected {expected}",
            out.len()
        ));
    }
    Ok(out)
}

/// Encode `pixels` as one Radiance HDR picture. `exposure` is recorded in the
/// header; the caller has already applied it to the light values. `top_down`
/// selects whether the first stored row is the top or the bottom row.
pub fn encode_frame(
    pixels: &[[f64; 3]],
    width: u32,
    height: u32,
    rle: bool,
    exposure: f64,
    top_down: bool,
) -> Vec<u8> {
    let columns = width as usize;
    let rows = height as usize;
    assert_eq!(
        pixels.len(),
        columns * rows,
        "the pixel count matches the resolution"
    );
    let mut header = String::new();
    header.push_str("#?RADIANCE\n");
    header.push_str("FORMAT=32-bit");
    header.push_str(if rle { "-rle" } else { "-no-rle" });
    header.push_str("\n");
    header.push_str(&format!("EXPOSURE={}\n", exposure));
    header.push_str(&format!("-Y {} +X {}\n", rows, columns));
    let mut out = Vec::new();
    out.extend_from_slice(header.as_bytes());
    let mut rgba = Vec::with_capacity(columns * rows * 4);
    let mut pixel = [0u8; 4];
    for row in 0..rows {
        let source_row = if top_down { row } else { rows - 1 - row };
        for column in 0..columns {
            encode_rgbe_pixel(pixels[source_row * columns + column], &mut pixel);
            rgba.extend_from_slice(&pixel);
        }
    }
    if rle {
        run_length_encode(&rgba, &mut out);
    } else {
        out.extend_from_slice(&rgba);
    }
    out
}

/// Decode a Radiance HDR file into its light values. The stored rows are
/// returned top row first; a file written bottom-up reads back upside down
/// because the format records no row order.
pub fn decode(data: &[u8]) -> Result<DecodedHdr, String> {
    if !data.starts_with(b"#?RADIANCE") {
        return Err("Not a Radiance HDR file: the #?RADIANCE magic is missing".into());
    }
    // The magic line may carry a trailing comment; the header ends at the
    // resolution line, after which the pixel data begins.
    let mut cursor = data[10..]
        .iter()
        .position(|&byte| byte == b'\n')
        .map(|offset| 11 + offset)
        .unwrap_or(data.len());
    let mut rle = None;
    let mut exposure = 1.0f64;
    let mut gamma = 1.0f64;
    let mut width = None;
    let mut height = None;
    while cursor < data.len() {
        let end = data[cursor..]
            .iter()
            .position(|&byte| byte == b'\n')
            .map(|offset| cursor + offset)
            .unwrap_or(data.len());
        let line = String::from_utf8_lossy(&data[cursor..end]).trim().to_owned();
        cursor = (end + 1).min(data.len());
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('-') || line.starts_with('+') {
            let mut columns = None;
            let mut rows = None;
            let mut tokens = line.split_whitespace();
            while let Some(token) = tokens.next() {
                match token {
                    "-Y" | "-y" => {
                        rows = tokens.next().and_then(|value| value.parse::<u32>().ok())
                    }
                    "+X" | "+x" => {
                        columns = tokens.next().and_then(|value| value.parse::<u32>().ok())
                    }
                    _ => {}
                }
            }
            let (Some(columns), Some(rows)) = (columns, rows) else {
                return Err(format!(
                    "Radiance HDR resolution line is incomplete: {line:?}"
                ));
            };
            if columns == 0 || rows == 0 {
                return Err(format!(
                    "Radiance HDR resolution must be positive: {line:?}"
                ));
            }
            width = Some(columns);
            height = Some(rows);
            break;
        }
        let Some((key, value)) = line.split_once('=') else {
            return Err(format!("Radiance HDR header line is unsupported: {line:?}"));
        };
        let key = key.trim();
        let value = value.trim();
        match key {
            "FORMAT" => match value {
                "32-bit-rle" | "32-bit" => rle = Some(true),
                "32-bit-no-rle" => rle = Some(false),
                _ => return Err(format!("Radiance HDR FORMAT is unsupported: {value:?}")),
            },
            "EXPOSURE" => {
                exposure = value
                    .parse()
                    .map_err(|_| format!("Radiance HDR EXPOSURE is not a number: {value:?}"))?;
            }
            "GAMMA" => {
                gamma = value
                    .parse()
                    .map_err(|_| format!("Radiance HDR GAMMA is not a number: {value:?}"))?;
            }
            _ => {}
        }
    }
    let (Some(width), Some(height)) = (width, height) else {
        return Err("Radiance HDR header carries no resolution line".into());
    };
    let rle = rle.unwrap_or(true);
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("Radiance HDR dimensions overflow")?;
    if pixels > MAX_PIXELS {
        return Err(format!(
            "Radiance HDR resolution {width}x{height} exceeds the decoder limit"
        ));
    }
    let expected = pixels * 4;
    let rgbe = if rle {
        run_length_decode(&data[cursor..], expected)?
    } else {
        if data.len() - cursor < expected {
            return Err(format!(
                "Radiance HDR pixel data is truncated: {} of {expected} bytes",
                data.len() - cursor
            ));
        }
        data[cursor..cursor + expected].to_vec()
    };
    let mut decoded = Vec::with_capacity(pixels);
    for chunk in rgbe.chunks_exact(4) {
        if chunk[0] == 0 && chunk[1] == 0 && chunk[2] == 0 {
            decoded.push([0.0; 3]);
            continue;
        }
        let shift = i32::from(chunk[3]) - 136;
        decoded.push([
            f64::from(chunk[0]) * 2f64.powi(shift),
            f64::from(chunk[1]) * 2f64.powi(shift),
            f64::from(chunk[2]) * 2f64.powi(shift),
        ]);
    }
    Ok(DecodedHdr {
        width,
        height,
        rle,
        exposure,
        gamma,
        pixels: decoded,
    })
}

// ---------------------------------------------------------------------------
// Light conversion.
// ---------------------------------------------------------------------------

/// The light value one 0..1 signal sample carries under the source's transfer
/// curve. PQ signals become absolute nits against the 10000 nit reference;
/// HLG signals become nits against the frame's content peak; a linear signal
/// passes through; and standard signals become relative linear light.
fn signal_to_light(transfer: &str, content_peak_nits: f64, signal: f64) -> f64 {
    let signal = signal.clamp(0.0, 1.0);
    match transfer {
        "pq" => TransferFunction::PerceptualQuantiser.to_linear(signal) * QUANTISER_PEAK,
        "hlg" => TransferFunction::HybridLogarithmic.to_linear(signal) * content_peak_nits.max(1.0),
        "linear" => signal,
        "bt601" => TransferFunction::StandardDefinition.to_linear(signal),
        _ => TransferFunction::HighDefinition.to_linear(signal),
    }
}

/// Lift a decoded frame to its light values, compositing alpha over the
/// background signal in the source's own signal space before the transfer
/// curve, then applying the exposure factor.
pub fn frame_light_values(
    frame: &FrameData,
    exposure: f64,
    background: [f64; 3],
) -> Vec<[f64; 3]> {
    let columns = frame.width as usize;
    let rows = frame.height as usize;
    let count = columns * rows;
    let has_alpha = frame.media.has_alpha;
    let transfer = frame.color.transfer.as_str();
    let peak = frame.color.content_peak_nits;
    let mut light = vec![[0.0f64; 3]; count];
    for pixel in 0..count {
        let base = pixel * 4;
        let alpha = if has_alpha {
            f64::from(frame.rgba16[base + 3]) / 65_535.0
        } else {
            1.0
        };
        for channel in 0..3 {
            let signal = f64::from(frame.rgba16[base + channel]) / 65_535.0;
            let composited = if has_alpha {
                signal * alpha + background[channel] * (1.0 - alpha)
            } else {
                signal
            };
            light[pixel][channel] = signal_to_light(transfer, peak, composited) * exposure;
        }
    }
    light
}

// ---------------------------------------------------------------------------
// The operation.
// ---------------------------------------------------------------------------

/// One exported frame: its output index, file name, size, and the worst
/// difference the re-read verification found against the light values that
/// produced it.
#[derive(Clone)]
struct FrameOutcome {
    k: usize,
    name: String,
    bytes: u64,
    max_error: f64,
}

/// The immutable settings every worker frame shares.
struct ExportPlan {
    source: PathBuf,
    output_dir: PathBuf,
    rle: bool,
    exposure: f64,
    top_down: bool,
    name_prefix: String,
    number_digits: usize,
    number_start: u64,
    background: [f64; 3],
    start: u64,
    end: u64,
    source_fps: f64,
    output_fps: f64,
    width: u32,
    height: u32,
}

impl ExportPlan {
    /// The source frame index output frame `k` shows: the frame whose timeline
    /// position `k / output_fps` reaches, clamped to the exported range. Equal
    /// rates reproduce the source one to one.
    fn source_index(&self, k: usize) -> u64 {
        let seconds = k as f64 / self.output_fps;
        let offset = (seconds * self.source_fps).floor() as i64;
        (self.start as i64 + offset).clamp(self.start as i64, self.end as i64) as u64
    }

    fn file_name(&self, k: usize) -> Result<String, String> {
        let number = self
            .number_start
            .checked_add(k as u64)
            .ok_or("The frame numbering overflows the counter")?;
        Ok(format!(
            "{}{number:0>width$}.hdr",
            self.name_prefix,
            width = self.number_digits
        ))
    }
}

/// Export one output frame: read its source frame, lift it to light, encode,
/// write, then re-read and verify the written file.
fn export_frame(plan: &ExportPlan, k: usize) -> Result<FrameOutcome, String> {
    let index = plan.source_index(k);
    let frame = read_source_frame(
        &plan.source,
        &FrameSelector {
            frame: Some(index),
            ..Default::default()
        },
        0,
    )?;
    if frame.width != plan.width || frame.height != plan.height {
        return Err(format!(
            "Source frame {index} changed resolution mid-export: {}x{} against {}x{}",
            frame.width, frame.height, plan.width, plan.height
        ));
    }
    let light = frame_light_values(&frame, plan.exposure, plan.background);
    let encoded = encode_frame(
        &light,
        plan.width,
        plan.height,
        plan.rle,
        plan.exposure,
        plan.top_down,
    );
    let name = plan.file_name(k)?;
    let path = plan.output_dir.join(&name);
    fs::write(&path, &encoded)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let bytes = u64::try_from(encoded.len()).unwrap_or(u64::MAX);

    let written = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let decoded = decode(&written)?;
    if decoded.width != plan.width
        || decoded.height != plan.height
        || decoded.rle != plan.rle
        || (decoded.exposure - plan.exposure).abs() > plan.exposure.abs().max(1.0) * 1e-9
    {
        return Err(format!(
            "{}: the re-read header does not describe the exported picture",
            name
        ));
    }
    let columns = decoded.width as usize;
    // A pixel above the largest representable RGBE value saturates, so its
    // error carries no bound; every other pixel stays within half a shared
    // exponent step of the light value that produced it.
    let max_representable = 255.0 * 2f64.powi(119);
    let mut max_error = 0.0f64;
    for file_row in 0..decoded.height as usize {
        let expected_row = if plan.top_down {
            file_row
        } else {
            decoded.height as usize - 1 - file_row
        };
        for column in 0..columns {
            let expected = light[expected_row * columns + column];
            let actual = decoded.pixels[file_row * columns + column];
            let peak = expected[0].max(expected[1]).max(expected[2]).max(0.0);
            let tolerance = if peak.is_finite() && peak <= max_representable {
                (peak / 256.0).max(ZERO_THRESHOLD)
            } else {
                f64::INFINITY
            };
            for channel in 0..3 {
                let error = (actual[channel] - expected[channel]).abs();
                if error > tolerance {
                    return Err(format!(
                        "{}: pixel {file_row},{column} channel {channel} drifted past its bound: {error} against {tolerance}",
                        name
                    ));
                }
                if error.is_finite() {
                    max_error = max_error.max(error);
                }
            }
        }
    }
    Ok(FrameOutcome {
        k,
        name,
        bytes,
        max_error,
    })
}

/// Export the Radiance HDR image sequence described by `input`.
pub fn operation(input: &Value) -> Result<Value, String> {
    let started = Instant::now();
    let values = input.as_object().ok_or("Expected an argument object")?;
    validate_defaults(values)?;
    let source = required_text(values, "source")?;
    let output_dir = required_text(values, "output_dir")?;
    let compression = optional_choice(values, "compression", &["rle", "none"], "rle")?;
    let exposure = optional_number(values, "exposure", 1.0)?;
    let row_order = optional_choice(values, "row_order", &["top_down", "bottom_up"], "top_down")?;
    let frame_rate = values
        .get("frame_rate")
        .and_then(Value::as_str)
        .unwrap_or("source");
    let name_prefix = values
        .get("name_prefix")
        .and_then(Value::as_str)
        .unwrap_or("frame")
        .to_owned();
    let number_digits = optional_number(values, "number_digits", 4.0)? as usize;
    let number_start = optional_number(values, "number_start", 0.0)? as u64;
    let background = optional_choice(values, "background", &["black", "white"], "black")?;
    let start_frame = optional_number(values, "start_frame", 0.0)? as u64;
    let end_frame = match values.get("end_frame") {
        Some(value) => Some(number(value, "end_frame")? as u64),
        None => None,
    };

    // Probe the source: one frame carries the geometry, the frame count, the
    // colour metadata, and the frame rate every output frame derives from.
    let probe = read_source_frame(
        &source,
        &FrameSelector {
            frame: Some(start_frame),
            ..Default::default()
        },
        0,
    )?;
    let width = probe.width;
    let height = probe.height;
    let frame_count = probe.media.frame_count.max(1) as u64;
    let start = start_frame.min(frame_count - 1);
    let end = end_frame.unwrap_or(frame_count - 1).min(frame_count - 1);
    if end < start {
        return Err(format!(
            "The frame range is empty: {start_frame} to {}",
            end_frame.unwrap_or(frame_count - 1)
        ));
    }
    let (fps_num, fps_den) = probe.media.fps;
    let source_fps = if fps_den > 0 && fps_num > 0 {
        fps_num as f64 / fps_den as f64
    } else {
        24.0
    };
    let output_fps = match parse_frame_rate(frame_rate)? {
        Some(rate) => rate,
        None => source_fps,
    };
    let covered = (end - start + 1) as f64;
    let frame_total = (((covered / source_fps) * output_fps)
        .round()
        .max(1.0)) as usize;

    let plan = ExportPlan {
        source: source.clone(),
        output_dir: output_dir.clone(),
        rle: compression == "rle",
        exposure,
        top_down: row_order == "top_down",
        name_prefix,
        number_digits,
        number_start,
        background: [
            if background == "white" { 1.0 } else { 0.0 };
            3
        ],
        start,
        end,
        source_fps,
        output_fps,
        width,
        height,
    };

    fs::create_dir_all(&output_dir)
        .map_err(|e| format!("{}: {e}", output_dir.display()))?;

    // Frames export in parallel across the measured core count; each worker
    // takes one contiguous slice of the output range and verifies its own
    // files, so the assembled result stays in output order.
    let workers = host_cpu_cores().min(frame_total);
    let plan = &plan;
    let outcomes = std::thread::scope(|scope| -> Result<Vec<FrameOutcome>, String> {
        let mut handles = Vec::new();
        for worker in 0..workers {
            let begin = worker * frame_total / workers;
            let stop = (worker + 1) * frame_total / workers;
            if begin >= stop {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut slice = Vec::new();
                for k in begin..stop {
                    match export_frame(plan, k) {
                        Ok(outcome) => slice.push(Ok(outcome)),
                        Err(error) => {
                            slice.push(Err(error));
                            break;
                        }
                    }
                }
                slice
            }));
        }
        let mut collected = Vec::new();
        for handle in handles {
            let slice = handle
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            for outcome in slice {
                collected.push(outcome?);
            }
        }
        collected.sort_by_key(|outcome| outcome.k);
        Ok(collected)
    })?;

    let files: Vec<String> = outcomes.iter().map(|outcome| outcome.name.clone()).collect();
    let bytes: u64 = outcomes.iter().map(|outcome| outcome.bytes).sum();
    let max_error = outcomes
        .iter()
        .map(|outcome| outcome.max_error)
        .fold(0.0f64, f64::max);
    let source_frame_rate = if fps_den > 0 {
        let divisor = gcd(fps_num, fps_den);
        format!("{}/{}", fps_num / divisor, fps_den / divisor)
    } else {
        format!("{source_fps}")
    };
    Ok(json!({
        "source": source.display().to_string(),
        "output_dir": output_dir.display().to_string(),
        "frames": frame_total,
        "width": width,
        "height": height,
        "files": files,
        "bytes": bytes,
        "compression": compression,
        "row_order": row_order,
        "exposure": exposure,
        "background": background,
        "source_has_alpha": probe.media.has_alpha,
        "alpha_composited": probe.media.has_alpha,
        "start_frame": start,
        "end_frame": end,
        "frame_rate": frame_rate,
        "source_frame_rate": source_frame_rate,
        "output_frame_rate": format_rate(output_fps),
        "transfer": probe.color.transfer,
        "hdr": probe.color.hdr,
        "content_peak_nits": probe.color.content_peak_nits,
        "verified": true,
        "max_round_trip_error": max_error,
        "duration_ms": started.elapsed().as_millis() as u64,
    }))
}

/// Format a computed rate: whole rates lose the fraction, others keep six
/// decimals without trailing zeros.
fn format_rate(rate: f64) -> String {
    if (rate - rate.round()).abs() < 1e-9 {
        format!("{}", rate.round() as u64)
    } else {
        let text = format!("{rate:.6}");
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// The greatest common divisor of two frame-rate terms, never zero, so a
/// container timebase such as 24000/1000 reports as the rate it carries.
fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let next = a % b;
        a = b;
        b = next;
    }
    a.max(1)
}
