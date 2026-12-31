//! Radiance HDR RGBE export: a high-dynamic-range image sequence written and
//! read by the product's own encoder and decoder, with no third-party engine.
//!
//! The Radiance HDR (`.hdr`) container stores each picture as RGBE pixels —
//! three 8-bit mantissas and an 8-bit shared exponent — behind an ASCII
//! information header (`#?RADIANCE`, `FORMAT=32-bit_rle_rgbe`, `EXPOSURE`,
//! `PRIMARIES`) terminated by an empty line before the resolution string
//! (`-Y <rows> +X <columns>` for top-down rows or `+Y <rows> +X <columns>`
//! for bottom-up rows). A pixel whose channels all sit below `1e-32` is
//! stored as zero; values above `2^127` saturate at the largest representable
//! exponent. Compressed scanlines of width `8..=32767` use standard Radiance
//! adaptive scanline RLE (`[2, 2, width_hi, width_lo]` followed by four
//! separately run-length-encoded channel streams where codes `1..=128` copy
//! literal bytes and codes `129..=255` repeat the next byte `code - 128`
//! times). Uncompressed scanlines and widths outside `8..=32767` store flat
//! 4-byte RGBE pixels; the decoder also handles old-style `[1, 1, 1, count]`
//! RLE scanlines.
//!
//! All per-frame intermediate buffers and decoded pixel planes are reserved
//! against the shared R16 memory ledger (`memory_budget::reserve_host_memory`)
//! with fallible allocations, scaling proportionally to the active resource
//! mode and lifting software budget ceilings in YOLO mode without any fixed
//! pixel-count ceiling.
//!
//! The operation exports the frames of a media timeline or still source as a
//! numbered sequence of `.hdr` pictures. Source pixels are lifted to light
//! values through their transfer curve — PQ signals become absolute nits
//! against the 10000 nit reference, HLG signals against the frame's content
//! peak, and standard signals become relative linear light — then composited
//! over the chosen background when the source carries alpha, exposed by the
//! configured factor, tagged with the source's CIE 1931 `PRIMARIES`, and
//! encoded. Every written file is re-read, decoded, and compared against the
//! light values and primaries that produced it before the export reports
//! success.

use std::fs;
use std::io::{Read, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::hdr_color::{Chromaticity, ColourSpace, Primaries, TransferFunction, QUANTISER_PEAK};
use crate::memory_budget::{
    host_cpu_cores, reserve_host_memory, shared_ledger, HostMemoryLease,
};
use crate::preview_media_io::{read_source_frame, FrameData, FrameSelector};

/// A pixel whose every channel sits below this is stored as a zero pixel.
const ZERO_THRESHOLD: f64 = 1e-32;
/// The largest exponent a stored channel can carry; 2^127 saturates above it.
const MAX_EXPONENT: i32 = 127;
/// Standard Radiance RGBE format identifier.
pub const RADIANCE_FORMAT_RGBE: &str = "32-bit_rle_rgbe";
/// Minimum scanline width for Radiance adaptive (new-style) scanline RLE.
const ADAPTIVE_RLE_MIN_WIDTH: usize = 8;
/// Maximum scanline width for Radiance adaptive (new-style) scanline RLE.
const ADAPTIVE_RLE_MAX_WIDTH: usize = 0x7fff;
/// Minimum identical-byte run length emitted as a Radiance RLE repeat packet.
const MIN_RLE_RUN: usize = 4;

/// Display P3 CIE 1931 chromaticity coordinates (D65 white point).
pub const DISPLAY_P3_PRIMARIES: Primaries = Primaries {
    red: Chromaticity {
        x: 0.6800,
        y: 0.3200,
    },
    green: Chromaticity {
        x: 0.2650,
        y: 0.6900,
    },
    blue: Chromaticity {
        x: 0.1500,
        y: 0.0600,
    },
    white: Chromaticity {
        x: 0.3127,
        y: 0.3290,
    },
};

/// The field names a request, a saved default, or a dotted setting may carry.
const FIELDS: [&str; 13] = [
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
    "overwrite",
];

/// One decoded Radiance HDR picture, paired with its active R16 host memory
/// reservation.
#[derive(Debug)]
pub struct DecodedHdr {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// True when the decoded scanline data carried Radiance run-length encoding.
    pub rle: bool,
    /// True when the resolution line declared top-down row order (`-Y`),
    /// false when bottom-up (`+Y`).
    pub top_down: bool,
    /// The cumulative EXPOSURE the header records; 1.0 when omitted.
    pub exposure: f64,
    /// The GAMMA the header records; 1.0 when the header omits it.
    pub gamma: f64,
    /// The CIE 1931 primaries and white point from the `PRIMARIES` header,
    /// when present.
    pub primaries: Option<Primaries>,
    /// The picture's light values in stored scanline order, row major.
    pub pixels: Vec<[f64; 3]>,
    /// Live R16 memory reservation for `pixels`; declared after `pixels` so
    /// heap storage is released before the ledger reservation drops.
    memory_lease: HostMemoryLease,
}

impl DecodedHdr {
    /// Bytes currently reserved in the shared R16 memory ledger for the
    /// decoded pixel buffer.
    pub fn leased_bytes(&self) -> u64 {
        self.memory_lease.bytes()
    }
}

/// One encoded Radiance HDR picture, paired with its active R16 host memory
/// reservation so the returned bytes remain accounted in the shared memory
/// ledger until released.
#[derive(Debug)]
pub struct EncodedHdr {
    /// The encoded Radiance HDR picture bytes.
    bytes: Vec<u8>,
    /// Live R16 memory reservation for `bytes`; declared after `bytes` so
    /// heap storage is released before the ledger reservation drops.
    memory_lease: HostMemoryLease,
}

impl EncodedHdr {
    /// The encoded Radiance HDR picture bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Bytes currently reserved in the shared R16 memory ledger for the
    /// encoded byte buffer.
    pub fn leased_bytes(&self) -> u64 {
        self.memory_lease.bytes()
    }
}

impl Deref for EncodedHdr {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.bytes
    }
}

impl AsRef<[u8]> for EncodedHdr {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

/// Heap pixel buffer paired with its live R16 ledger reservation.
struct LeasedPixels {
    pixels: Vec<[f64; 3]>,
    _lease: HostMemoryLease,
}

/// Heap byte buffer paired with its live R16 ledger reservation.
struct LeasedBytes {
    bytes: Vec<u8>,
    _lease: HostMemoryLease,
}

// ---------------------------------------------------------------------------
// Primaries header mapping and parsing.
// ---------------------------------------------------------------------------

/// Map a named colour primaries identifier (`bt2020`, `bt709`, `srgb`,
/// `bt601`, `display_p3`) to its CIE 1931 primaries and white point.
pub fn primaries_for_name(name: &str) -> Option<Primaries> {
    match name.trim().to_ascii_lowercase().as_str() {
        "bt2020" | "rec2020" => Some(ColourSpace::WideGamut.primaries()),
        "bt709" | "rec709" | "srgb" => Some(ColourSpace::HighDefinition.primaries()),
        "bt601" | "rec601" | "smpte170m" | "bt470bg" | "bt470m" => {
            Some(ColourSpace::StandardDefinition.primaries())
        }
        "display_p3" | "p3" | "smpte432" => Some(DISPLAY_P3_PRIMARIES),
        _ => None,
    }
}

/// Identify the canonical primaries name matching `primaries` within CIE
/// chromaticity rounding tolerance, or `None` for custom primaries.
pub fn primaries_name(primaries: &Primaries) -> Option<&'static str> {
    const TOL: f64 = 0.005;
    if primaries_close(primaries, &ColourSpace::WideGamut.primaries(), TOL) {
        Some("bt2020")
    } else if primaries_close(primaries, &DISPLAY_P3_PRIMARIES, TOL) {
        Some("display_p3")
    } else if primaries_close(primaries, &ColourSpace::HighDefinition.primaries(), TOL) {
        Some("bt709")
    } else if primaries_close(primaries, &ColourSpace::StandardDefinition.primaries(), TOL) {
        Some("bt601")
    } else {
        None
    }
}

/// True when two CIE 1931 primaries sets agree within `tol` on all 8 values.
pub fn primaries_close(a: &Primaries, b: &Primaries, tol: f64) -> bool {
    (a.red.x - b.red.x).abs() <= tol
        && (a.red.y - b.red.y).abs() <= tol
        && (a.green.x - b.green.x).abs() <= tol
        && (a.green.y - b.green.y).abs() <= tol
        && (a.blue.x - b.blue.x).abs() <= tol
        && (a.blue.y - b.blue.y).abs() <= tol
        && (a.white.x - b.white.x).abs() <= tol
        && (a.white.y - b.white.y).abs() <= tol
}

/// Format a `Primaries` set as the 8-value Radiance `PRIMARIES=` header value.
pub fn format_primaries_header(primaries: &Primaries) -> String {
    format!(
        "{:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4}",
        primaries.red.x,
        primaries.red.y,
        primaries.green.x,
        primaries.green.y,
        primaries.blue.x,
        primaries.blue.y,
        primaries.white.x,
        primaries.white.y,
    )
}

/// Parse a Radiance `PRIMARIES=` header value (`rx ry gx gy bx by wx wy`).
fn parse_primaries_header(value: &str) -> Result<Primaries, String> {
    let mut nums = [0.0f64; 8];
    let mut count = 0usize;
    for token in value.split_whitespace() {
        if count >= 8 {
            return Err(format!(
                "Radiance HDR PRIMARIES must carry 8 chromaticity coordinates, found more: {value:?}"
            ));
        }
        let parsed = token
            .parse::<f64>()
            .map_err(|_| format!("Radiance HDR PRIMARIES value is not numeric: {value:?}"))?;
        if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
            return Err(format!(
                "Radiance HDR PRIMARIES coordinate out of [0, 1]: {value:?}"
            ));
        }
        nums[count] = parsed;
        count += 1;
    }
    if count != 8 {
        return Err(format!(
            "Radiance HDR PRIMARIES must carry 8 chromaticity coordinates, found {count}"
        ));
    }
    if nums[1] == 0.0 || nums[3] == 0.0 || nums[5] == 0.0 || nums[7] == 0.0 {
        return Err(format!(
            "Radiance HDR PRIMARIES y-coordinates must be positive: {value:?}"
        ));
    }
    Ok(Primaries {
        red: Chromaticity::new(nums[0], nums[1]),
        green: Chromaticity::new(nums[2], nums[3]),
        blue: Chromaticity::new(nums[4], nums[5]),
        white: Chromaticity::new(nums[6], nums[7]),
    })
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
        whole_u64(value, "number_start")?;
    }
    if let Some(value) = values.get("background") {
        choice(value, "background", &["black", "white"])?;
    }
    if let Some(value) = values.get("overwrite") {
        boolean(value, "overwrite")?;
    }
    for key in ["start_frame", "end_frame"] {
        if let Some(value) = values.get(key) {
            whole_u64(value, key)?;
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

fn boolean(value: &Value, key: &str) -> Result<bool, String> {
    value
        .as_bool()
        .ok_or_else(|| format!("{key} must be a boolean, found {}", kind(value)))
}

fn whole_u64(value: &Value, key: &str) -> Result<u64, String> {
    if let Some(n) = value.as_u64() {
        return Ok(n);
    }
    if let Some(n) = value.as_i64() {
        return Err(format!(
            "{key} must be a whole number of 0 or more, found {n}"
        ));
    }
    let number = number(value, key)?;
    if !number.is_finite()
        || number.fract() != 0.0
        || number < 0.0
        || number >= 18_446_744_073_709_551_616.0
    {
        return Err(format!(
            "{key} must be a whole number of 0 or more, found {number}"
        ));
    }
    Ok(number as u64)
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
// The standard Radiance RGBE codec.
// ---------------------------------------------------------------------------

/// Split a positive finite value into a mantissa in `[0.5, 1)` and an exponent
/// so that the value equals `mantissa * 2^exponent`.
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
/// channel and saturates at `2^127` above it.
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

/// True when a scanline of width `columns` uses Radiance adaptive scanline RLE
/// under the requested `rle` flag.
fn uses_adaptive_rle(rle: bool, columns: usize) -> bool {
    rle && (ADAPTIVE_RLE_MIN_WIDTH..=ADAPTIVE_RLE_MAX_WIDTH).contains(&columns)
}

/// Upper bound in bytes on the encoded payload for one picture of size
/// `columns x rows` plus its header.
fn encoded_upper_bound(header_len: usize, columns: usize, rows: usize, rle: bool) -> Result<usize, String> {
    let scanline_max = if uses_adaptive_rle(rle, columns) {
        let per_channel = columns
            .checked_add(columns.div_ceil(128))
            .ok_or("Radiance HDR RLE scanline bound overflows")?;
        per_channel
            .checked_mul(4)
            .and_then(|v| v.checked_add(4))
            .ok_or("Radiance HDR RLE scanline bound overflows")?
    } else {
        columns
            .checked_mul(4)
            .ok_or("Radiance HDR scanline bound overflows")?
    };
    let payload_max = scanline_max
        .checked_mul(rows)
        .ok_or("Radiance HDR encoded size overflows")?;
    header_len
        .checked_add(payload_max)
        .ok_or_else(|| "Radiance HDR encoded size overflows".to_owned())
}

/// Run-length encode one channel of a Radiance adaptive RLE scanline.
///
/// Codes `1..=128` introduce that many literal bytes; codes `129..=255` repeat
/// the following byte `code - 128` (`1..=127`) times.
fn encode_channel_rle(channel: &[u8], out: &mut Vec<u8>) {
    let len = channel.len();
    let mut pos = 0;
    while pos < len {
        let mut run = 1;
        while run < 127 && pos + run < len && channel[pos + run] == channel[pos] {
            run += 1;
        }
        if run >= MIN_RLE_RUN {
            out.push((128 + run) as u8);
            out.push(channel[pos]);
            pos += run;
            continue;
        }
        let start = pos;
        let mut literal = 0;
        while literal < 128 && pos + literal < len {
            let at = pos + literal;
            let mut ahead = 1;
            while ahead < MIN_RLE_RUN
                && at + ahead < len
                && channel[at + ahead] == channel[at]
            {
                ahead += 1;
            }
            if ahead >= MIN_RLE_RUN && literal > 0 {
                break;
            }
            literal += 1;
        }
        out.push(literal as u8);
        out.extend_from_slice(&channel[start..start + literal]);
        pos += literal;
    }
}

/// Decode one Radiance RGBE scanline of `width` pixels into `scanline` (which
/// must have length `width * 4`), advancing `cursor` past the consumed bytes.
/// Returns `true` if the scanline used adaptive or old-style RLE.
fn decode_scanline(
    data: &[u8],
    cursor: &mut usize,
    width: usize,
    scanline: &mut [u8],
) -> Result<bool, String> {
    let Some(head) = data.get(*cursor..*cursor + 4) else {
        return Err("Radiance HDR scanline data is truncated".into());
    };
    let is_adaptive = (ADAPTIVE_RLE_MIN_WIDTH..=ADAPTIVE_RLE_MAX_WIDTH).contains(&width)
        && head[0] == 2
        && head[1] == 2
        && (head[2] & 0x80) == 0;
    if is_adaptive {
        let declared = ((head[2] as usize) << 8) | (head[3] as usize);
        if declared != width {
            return Err(format!(
                "Radiance HDR scanline width {declared} does not match header width {width}"
            ));
        }
        *cursor += 4;
        for channel in 0..4 {
            let mut col = 0usize;
            while col < width {
                let Some(&code) = data.get(*cursor) else {
                    return Err(
                        "Radiance HDR adaptive RLE stream ends before scanline completes".into(),
                    );
                };
                *cursor += 1;
                if code > 128 {
                    let count = (code - 128) as usize;
                    if col + count > width {
                        return Err(
                            "Radiance HDR adaptive RLE repeat overflows scanline width".into(),
                        );
                    }
                    let Some(&value) = data.get(*cursor) else {
                        return Err("Radiance HDR adaptive RLE stream ends mid-run".into());
                    };
                    *cursor += 1;
                    for i in col..col + count {
                        scanline[i * 4 + channel] = value;
                    }
                    col += count;
                } else if code > 0 {
                    let count = code as usize;
                    if col + count > width {
                        return Err(
                            "Radiance HDR adaptive RLE literal overflows scanline width".into(),
                        );
                    }
                    let end = *cursor + count;
                    let Some(chunk) = data.get(*cursor..end) else {
                        return Err(
                            "Radiance HDR adaptive RLE literal run is truncated".into(),
                        );
                    };
                    *cursor = end;
                    for (offset, &value) in chunk.iter().enumerate() {
                        scanline[(col + offset) * 4 + channel] = value;
                    }
                    col += count;
                } else {
                    return Err("Radiance HDR adaptive RLE packet has zero count".into());
                }
            }
        }
        return Ok(true);
    }

    // Flat uncompressed or old-style RLE scanline.
    let mut col = 0usize;
    let mut rshift = 0u32;
    let mut used_rle = false;
    while col < width {
        let Some(px) = data.get(*cursor..*cursor + 4) else {
            return Err("Radiance HDR pixel data is truncated before scanline completes".into());
        };
        *cursor += 4;
        if px[0] == 1 && px[1] == 1 && px[2] == 1 {
            if col == 0 {
                return Err("Radiance HDR old-style RLE repeat has no preceding pixel".into());
            }
            if rshift >= usize::BITS {
                return Err("Radiance HDR old-style RLE repeat count overflows".into());
            }
            let repeat = (px[3] as usize).checked_shl(rshift).ok_or_else(|| {
                "Radiance HDR old-style RLE repeat count overflows".to_owned()
            })?;
            rshift = rshift.saturating_add(8);
            if repeat == 0 || col.checked_add(repeat).is_none_or(|end| end > width) {
                return Err(
                    "Radiance HDR old-style RLE repeat overflows scanline width".into(),
                );
            }
            let prev = [
                scanline[(col - 1) * 4],
                scanline[(col - 1) * 4 + 1],
                scanline[(col - 1) * 4 + 2],
                scanline[(col - 1) * 4 + 3],
            ];
            for i in col..col + repeat {
                scanline[i * 4..i * 4 + 4].copy_from_slice(&prev);
            }
            col += repeat;
            used_rle = true;
        } else {
            scanline[col * 4..col * 4 + 4].copy_from_slice(px);
            col += 1;
            rshift = 0;
        }
    }
    Ok(used_rle)
}

/// Encode `pixels` as one standard conforming Radiance HDR picture with
/// optional CIE 1931 `PRIMARIES`, reserving all intermediate and output
/// buffers in the shared R16 memory ledger. Returns the encoded bytes paired
/// with their live memory reservation so the buffer stays accounted in the
/// ledger until released.
pub fn try_encode_frame(
    pixels: &[[f64; 3]],
    width: u32,
    height: u32,
    rle: bool,
    exposure: f64,
    top_down: bool,
    primaries: Option<Primaries>,
) -> Result<EncodedHdr, String> {
    let columns = width as usize;
    let rows = height as usize;
    let expected_pixels = columns
        .checked_mul(rows)
        .ok_or("Radiance HDR dimensions overflow")?;
    if pixels.len() != expected_pixels {
        return Err(format!(
            "Radiance HDR pixel count {} does not match {}x{}",
            pixels.len(),
            width,
            height
        ));
    }
    if width == 0 || height == 0 {
        return Err("Radiance HDR resolution must be positive".into());
    }

    let mut header = String::new();
    header.push_str("#?RADIANCE\n");
    header.push_str(&format!("FORMAT={RADIANCE_FORMAT_RGBE}\n"));
    header.push_str(&format!("EXPOSURE={exposure}\n"));
    if let Some(prim) = primaries {
        header.push_str(&format!("PRIMARIES={}\n", format_primaries_header(&prim)));
    }
    // Empty line terminates the information header before the resolution line.
    header.push('\n');
    let y_axis = if top_down { "-Y" } else { "+Y" };
    header.push_str(&format!("{y_axis} {rows} +X {columns}\n"));

    let adaptive = uses_adaptive_rle(rle, columns);
    let out_upper = encoded_upper_bound(header.len(), columns, rows, rle)?;
    let scanline_scratch = if adaptive {
        columns
            .checked_mul(4)
            .ok_or("Radiance HDR scanline buffer size overflows")?
    } else {
        0
    };
    let total_reserve = out_upper
        .checked_add(scanline_scratch)
        .ok_or("Radiance HDR encoder memory reservation overflows")?;

    let mut lease = reserve_host_memory(total_reserve as u64, 0)?;

    let mut out = Vec::new();
    out.try_reserve_exact(out_upper)
        .map_err(|e| format!("Cannot allocate Radiance HDR output buffer: {e}"))?;
    out.extend_from_slice(header.as_bytes());

    if adaptive {
        let mut planes = Vec::new();
        planes
            .try_reserve_exact(scanline_scratch)
            .map_err(|e| format!("Cannot allocate Radiance HDR scanline scratch: {e}"))?;
        planes.resize(scanline_scratch, 0);
        let mut rgbe = [0u8; 4];
        let width_hi = (columns >> 8) as u8;
        let width_lo = (columns & 0xff) as u8;
        for row in 0..rows {
            let source_row = if top_down { row } else { rows - 1 - row };
            let row_slice = &pixels[source_row * columns..(source_row + 1) * columns];
            for (col, &rgb) in row_slice.iter().enumerate() {
                encode_rgbe_pixel(rgb, &mut rgbe);
                planes[col] = rgbe[0];
                planes[columns + col] = rgbe[1];
                planes[2 * columns + col] = rgbe[2];
                planes[3 * columns + col] = rgbe[3];
            }
            out.extend_from_slice(&[2, 2, width_hi, width_lo]);
            for channel in 0..4 {
                let slice = &planes[channel * columns..(channel + 1) * columns];
                encode_channel_rle(slice, &mut out);
            }
        }
        drop(planes);
    } else {
        let mut rgbe = [0u8; 4];
        for row in 0..rows {
            let source_row = if top_down { row } else { rows - 1 - row };
            let row_slice = &pixels[source_row * columns..(source_row + 1) * columns];
            for &rgb in row_slice {
                encode_rgbe_pixel(rgb, &mut rgbe);
                out.extend_from_slice(&rgbe);
            }
        }
    }

    let retained = out.capacity() as u64;
    if retained < lease.bytes() {
        lease.shrink(retained);
    }
    Ok(EncodedHdr {
        bytes: out,
        memory_lease: lease,
    })
}

/// Encode `pixels` as one Radiance HDR picture, retaining its R16 memory
/// reservation until the returned `EncodedHdr` is dropped. `exposure` is
/// recorded in the header; the caller has already applied it to the light
/// values. `top_down` selects whether the first stored row is the top (`-Y`)
/// or the bottom (`+Y`) row.
pub fn encode_frame(
    pixels: &[[f64; 3]],
    width: u32,
    height: u32,
    rle: bool,
    exposure: f64,
    top_down: bool,
) -> EncodedHdr {
    try_encode_frame(pixels, width, height, rle, exposure, top_down, None)
        .expect("Radiance HDR frame encoding fits in memory")
}

/// Decode a standard Radiance HDR (`32-bit_rle_rgbe`) file into its light
/// values, accounting for all working and output buffers against the shared
/// R16 memory ledger with `unreserved_resident` caller-held bytes.
///
/// The stored scanlines are returned in file order, row major; `top_down`
/// records whether the resolution line carried `-Y` (`true`) or `+Y` (`false`).
pub fn decode_with_resident(data: &[u8], unreserved_resident: usize) -> Result<DecodedHdr, String> {
    let valid_magic = (data.starts_with(b"#?RADIANCE")
        && data
            .get(10)
            .is_none_or(|&b| b == b'\n' || b == b'\r' || b == b' ' || b == b'\t'))
        || (data.starts_with(b"#?RGBE")
            && data
                .get(6)
                .is_none_or(|&b| b == b'\n' || b == b'\r' || b == b' ' || b == b'\t'));
    if !valid_magic {
        return Err("Not a Radiance HDR file: the #?RADIANCE magic is missing".into());
    }

    // Advance past the identification line.
    let mut cursor = data
        .iter()
        .position(|&byte| byte == b'\n')
        .map(|offset| offset + 1)
        .unwrap_or(data.len());

    let mut format_ok = false;
    let mut exposure = 1.0f64;
    let mut gamma = 1.0f64;
    let mut primaries = None;
    let mut saw_blank_line = false;

    while cursor < data.len() {
        let end = data[cursor..]
            .iter()
            .position(|&byte| byte == b'\n')
            .map(|offset| cursor + offset)
            .unwrap_or(data.len());
        let raw_line = &data[cursor..end];
        let trimmed_line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        cursor = (end + 1).min(data.len());

        if trimmed_line.is_empty() {
            saw_blank_line = true;
            break;
        }
        let line = String::from_utf8_lossy(trimmed_line).trim().to_owned();
        if line.is_empty() {
            saw_blank_line = true;
            break;
        }
        if line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            // Standard Radiance information headers may carry command lines
            // without `=`; ignore unrecognized non-assignment lines.
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        match key {
            "FORMAT" => {
                if value == RADIANCE_FORMAT_RGBE {
                    format_ok = true;
                } else {
                    return Err(format!("Radiance HDR FORMAT is unsupported: {value:?}"));
                }
            }
            "EXPOSURE" => {
                let parsed: f64 = value
                    .parse()
                    .map_err(|_| format!("Radiance HDR EXPOSURE is not a number: {value:?}"))?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err(format!(
                        "Radiance HDR EXPOSURE must be finite and non-negative: {value:?}"
                    ));
                }
                exposure *= parsed;
            }
            "GAMMA" => {
                let parsed: f64 = value
                    .parse()
                    .map_err(|_| format!("Radiance HDR GAMMA is not a number: {value:?}"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(format!(
                        "Radiance HDR GAMMA must be finite and positive: {value:?}"
                    ));
                }
                gamma = parsed;
            }
            "PRIMARIES" => {
                primaries = Some(parse_primaries_header(value)?);
            }
            _ => {}
        }
    }

    if !saw_blank_line {
        return Err("Radiance HDR header is missing its terminating blank line".into());
    }
    if !format_ok {
        return Err(format!(
            "Radiance HDR header is missing FORMAT={RADIANCE_FORMAT_RGBE}"
        ));
    }

    // Parse the resolution line immediately following the empty line.
    if cursor >= data.len() {
        return Err("Radiance HDR header carries no resolution line".into());
    }
    let res_end = data[cursor..]
        .iter()
        .position(|&byte| byte == b'\n')
        .map(|offset| cursor + offset)
        .unwrap_or(data.len());
    let res_line = String::from_utf8_lossy(
        data[cursor..res_end]
            .strip_suffix(b"\r")
            .unwrap_or(&data[cursor..res_end]),
    )
    .trim()
    .to_owned();
    cursor = (res_end + 1).min(data.len());

    let mut columns = None;
    let mut rows = None;
    let mut top_down = true;
    let mut left_to_right = true;
    let mut tokens = res_line.split_whitespace();
    while let Some(token) = tokens.next() {
        match token {
            "-Y" | "-y" => {
                top_down = true;
                rows = tokens.next().and_then(|value| value.parse::<u32>().ok());
            }
            "+Y" | "+y" => {
                top_down = false;
                rows = tokens.next().and_then(|value| value.parse::<u32>().ok());
            }
            "+X" | "+x" => {
                left_to_right = true;
                columns = tokens.next().and_then(|value| value.parse::<u32>().ok());
            }
            "-X" | "-x" => {
                left_to_right = false;
                columns = tokens.next().and_then(|value| value.parse::<u32>().ok());
            }
            _ => {}
        }
    }
    let (Some(width), Some(height)) = (columns, rows) else {
        return Err(format!(
            "Radiance HDR resolution line is incomplete: {res_line:?}"
        ));
    };
    if width == 0 || height == 0 {
        return Err(format!(
            "Radiance HDR resolution must be positive: {res_line:?}"
        ));
    }

    let cols = width as usize;
    let row_count = height as usize;
    let pixel_count = cols
        .checked_mul(row_count)
        .ok_or("Radiance HDR dimensions overflow")?;
    let pixel_bytes = pixel_count
        .checked_mul(std::mem::size_of::<[f64; 3]>())
        .ok_or("Radiance HDR pixel buffer size overflows")?;
    let scanline_bytes = cols
        .checked_mul(4)
        .ok_or("Radiance HDR scanline buffer size overflows")?;
    let working_bytes = pixel_bytes
        .checked_add(scanline_bytes)
        .ok_or("Radiance HDR working memory size overflows")?;

    // R16 proportional memory-ledger reservation (uncapped in YOLO mode).
    let mut lease = reserve_host_memory(working_bytes as u64, unreserved_resident as u64)?;

    let mut scanline = Vec::new();
    scanline
        .try_reserve_exact(scanline_bytes)
        .map_err(|e| format!("Cannot allocate Radiance HDR scanline buffer: {e}"))?;
    scanline.resize(scanline_bytes, 0);

    let mut decoded = Vec::new();
    decoded
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("Cannot allocate Radiance HDR pixel buffer: {e}"))?;

    let mut used_rle = false;
    for _row in 0..row_count {
        used_rle |= decode_scanline(data, &mut cursor, cols, &mut scanline)?;
        for col_idx in 0..cols {
            let src_col = if left_to_right {
                col_idx
            } else {
                cols - 1 - col_idx
            };
            let base = src_col * 4;
            let r = scanline[base];
            let g = scanline[base + 1];
            let b = scanline[base + 2];
            let e = scanline[base + 3];
            if e == 0 || (r == 0 && g == 0 && b == 0) {
                decoded.push([0.0; 3]);
            } else {
                let scale = 2f64.powi(i32::from(e) - 136);
                decoded.push([
                    f64::from(r) * scale,
                    f64::from(g) * scale,
                    f64::from(b) * scale,
                ]);
            }
        }
    }

    drop(scanline);
    lease.shrink(pixel_bytes as u64);

    Ok(DecodedHdr {
        width,
        height,
        rle: used_rle,
        top_down,
        exposure,
        gamma,
        primaries,
        pixels: decoded,
        memory_lease: lease,
    })
}

/// Decode a standard Radiance HDR (`32-bit_rle_rgbe`) file into its light
/// values under the active R16 memory budget.
pub fn decode(data: &[u8]) -> Result<DecodedHdr, String> {
    decode_with_resident(data, 0)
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

/// Lift a decoded frame to its light values with an active R16 memory-ledger
/// reservation for the light buffer.
fn try_frame_light_values_leased(
    frame: &FrameData,
    exposure: f64,
    background: [f64; 3],
) -> Result<LeasedPixels, String> {
    let columns = frame.width as usize;
    let rows = frame.height as usize;
    let count = columns
        .checked_mul(rows)
        .ok_or("Radiance HDR frame dimensions overflow")?;
    let bytes = count
        .checked_mul(std::mem::size_of::<[f64; 3]>())
        .ok_or("Radiance HDR light buffer size overflows")?;
    let lease = reserve_host_memory(bytes as u64, 0)?;

    let mut light = Vec::new();
    light
        .try_reserve_exact(count)
        .map_err(|e| format!("Cannot allocate Radiance HDR light buffer: {e}"))?;

    let has_alpha = frame.media.has_alpha;
    let transfer = frame.color.transfer.as_str();
    let peak = frame.color.content_peak_nits;
    for pixel in 0..count {
        let base = pixel * 4;
        let alpha = if has_alpha {
            f64::from(frame.rgba16[base + 3]) / 65_535.0
        } else {
            1.0
        };
        let mut rgb = [0.0f64; 3];
        for channel in 0..3 {
            let signal = f64::from(frame.rgba16[base + channel]) / 65_535.0;
            let composited = if has_alpha {
                signal * alpha + background[channel] * (1.0 - alpha)
            } else {
                signal
            };
            rgb[channel] = signal_to_light(transfer, peak, composited) * exposure;
        }
        light.push(rgb);
    }
    Ok(LeasedPixels {
        pixels: light,
        _lease: lease,
    })
}

/// Lift a decoded frame to its light values, compositing alpha over the
/// background signal in the source's own signal space before the transfer
/// curve, then applying the exposure factor.
pub fn frame_light_values(
    frame: &FrameData,
    exposure: f64,
    background: [f64; 3],
) -> Result<Vec<[f64; 3]>, String> {
    try_frame_light_values_leased(frame, exposure, background).map(|leased| leased.pixels)
}

/// Read an exported file from disk into a memory-ledger-accounted buffer.
fn read_file_leased(path: &Path) -> Result<LeasedBytes, String> {
    let len = fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let cap = usize::try_from(len)
        .map_err(|_| format!("{}: file size overflows address space", path.display()))?;
    let mut lease = reserve_host_memory(len, 0)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(cap)
        .map_err(|e| format!("{}: cannot allocate read buffer: {e}", path.display()))?;
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    file.read_to_end(&mut bytes)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let actual_cap = bytes.capacity() as u64;
    if actual_cap > lease.bytes() {
        lease.expand(actual_cap - lease.bytes(), 0)?;
    } else if actual_cap < lease.bytes() {
        lease.shrink(actual_cap);
    }
    Ok(LeasedBytes {
        bytes,
        _lease: lease,
    })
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
    overwrite: bool,
    start: u64,
    end: u64,
    source_fps: f64,
    output_fps: f64,
    width: u32,
    height: u32,
    default_primaries: Option<Primaries>,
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

    /// Estimate the worst-case simultaneous resident bytes one worker holds
    /// across its decode, light-conversion, encode, and re-read verification
    /// phases.
    fn per_worker_peak_bytes(&self) -> Result<u64, String> {
        let cols = self.width as usize;
        let rows = self.height as usize;
        let pixels = cols
            .checked_mul(rows)
            .ok_or("Radiance HDR dimensions overflow")?;
        let rgba16_bytes = pixels
            .checked_mul(4 * std::mem::size_of::<u16>())
            .ok_or("Radiance HDR source buffer size overflows")?;
        let light_bytes = pixels
            .checked_mul(std::mem::size_of::<[f64; 3]>())
            .ok_or("Radiance HDR light buffer size overflows")?;
        let scanline_bytes = cols
            .checked_mul(4)
            .ok_or("Radiance HDR scanline buffer size overflows")?;
        let encoded_bytes = encoded_upper_bound(512, cols, rows, self.rle)?;

        // Phase 1: FrameData (rgba16) + light
        let phase1 = rgba16_bytes
            .checked_add(light_bytes)
            .ok_or("Radiance HDR worker memory estimate overflows")?;
        // Phase 2: light + encoded + encode scanline scratch
        let phase2 = light_bytes
            .checked_add(encoded_bytes)
            .and_then(|v| v.checked_add(scanline_bytes))
            .ok_or("Radiance HDR worker memory estimate overflows")?;
        // Phase 3: light + written file bytes + decoded pixels + decode scanline scratch
        let phase3 = light_bytes
            .checked_add(encoded_bytes)
            .and_then(|v| v.checked_add(light_bytes))
            .and_then(|v| v.checked_add(scanline_bytes))
            .ok_or("Radiance HDR worker memory estimate overflows")?;
        Ok(phase1.max(phase2).max(phase3) as u64)
    }
}

/// Export one output frame: read its source frame, lift it to light, encode
/// with its CIE 1931 `PRIMARIES`, write, then re-read and verify the written
/// file, keeping every intermediate buffer accounted in the shared R16 ledger.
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
    let primaries = primaries_for_name(&frame.color.primaries).or(plan.default_primaries);
    let light = try_frame_light_values_leased(&frame, plan.exposure, plan.background)?;
    // Release the decoded 16-bit source frame and its ledger lease before
    // allocating the encoded output buffer.
    drop(frame);

    let encoded = try_encode_frame(
        &light.pixels,
        plan.width,
        plan.height,
        plan.rle,
        plan.exposure,
        plan.top_down,
        primaries,
    )?;
    let name = plan.file_name(k)?;
    let path = plan.output_dir.join(&name);
    if plan.overwrite {
        fs::write(&path, encoded.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
    } else {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    format!(
                        "radiance_hdr_export: {} already exists; set overwrite to true to replace existing files",
                        path.display()
                    )
                } else {
                    format!("{}: {e}", path.display())
                }
            })?;
        file.write_all(encoded.as_bytes())
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let bytes = u64::try_from(encoded.len()).unwrap_or(u64::MAX);
    // Release the encoded buffer and its ledger lease before re-reading.
    drop(encoded);

    let written = read_file_leased(&path)?;
    let decoded = decode_with_resident(&written.bytes, 0)?;
    drop(written);

    let expected_rle = uses_adaptive_rle(plan.rle, plan.width as usize);
    let primaries_match = match (primaries, decoded.primaries) {
        (Some(expected), Some(actual)) => primaries_close(&expected, &actual, 1e-3),
        (None, None) => true,
        _ => false,
    };
    if decoded.width != plan.width
        || decoded.height != plan.height
        || decoded.rle != expected_rle
        || decoded.top_down != plan.top_down
        || !primaries_match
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
            let expected = light.pixels[expected_row * columns + column];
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
    let number_start = match values.get("number_start") {
        Some(value) => whole_u64(value, "number_start")?,
        None => 0,
    };
    let background = optional_choice(values, "background", &["black", "white"], "black")?;
    let overwrite = match values.get("overwrite") {
        Some(value) => boolean(value, "overwrite")?,
        None => false,
    };
    let start_frame = match values.get("start_frame") {
        Some(value) => whole_u64(value, "start_frame")?,
        None => 0,
    };
    let end_frame = match values.get("end_frame") {
        Some(value) => Some(whole_u64(value, "end_frame")?),
        None => None,
    };

    // Probe the source: one frame carries the geometry, the frame count, the
    // colour metadata (including primaries and transfer), and the frame rate
    // every output frame derives from.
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
    let probe_fps = probe.media.fps;
    let probe_has_alpha = probe.media.has_alpha;
    let probe_transfer = probe.color.transfer.clone();
    let probe_primaries_name = probe.color.primaries.clone();
    let probe_hdr = probe.color.hdr;
    let probe_peak_nits = probe.color.content_peak_nits;
    let default_primaries = primaries_for_name(&probe_primaries_name);
    // Drop the probe frame before planning worker headroom so its lease does
    // not reduce the budget available for the export workers.
    drop(probe);

    let start = start_frame.min(frame_count - 1);
    let end = end_frame.unwrap_or(frame_count - 1).min(frame_count - 1);
    if end < start {
        return Err(format!(
            "The frame range is empty: {start_frame} to {}",
            end_frame.unwrap_or(frame_count - 1)
        ));
    }
    let (fps_num, fps_den) = probe_fps;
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
        background: [if background == "white" { 1.0 } else { 0.0 }; 3],
        overwrite,
        start,
        end,
        source_fps,
        output_fps,
        width,
        height,
        default_primaries,
    };

    // Validate all output filenames upfront and refuse collisions before
    // creating or modifying any files when overwrite is false.
    for k in 0..frame_total {
        let name = plan.file_name(k)?;
        if !plan.overwrite {
            let path = plan.output_dir.join(&name);
            if fs::symlink_metadata(&path).is_ok() {
                return Err(format!(
                    "radiance_hdr_export: {} already exists; set overwrite to true to replace existing files",
                    path.display()
                ));
            }
        }
    }

    // Scale concurrent worker count against the active R16 memory headroom so
    // multiple workers never oversubscribe the budget in Standard/Performance
    // modes, while YOLO mode lifts software caps and runs all host cores.
    let per_worker_peak = plan.per_worker_peak_bytes()?;
    let host_workers = host_cpu_cores().min(frame_total).max(1);
    let (resource_mode, workers) = {
        let ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
        let mode = ledger.policy().mode;
        if mode.is_yolo() {
            (mode, host_workers)
        } else {
            let headroom = ledger.headroom_system();
            if per_worker_peak > headroom {
                return Err(format!(
                    "Radiance HDR export needs {per_worker_peak} bytes per frame, exceeding the available memory budget ({headroom} bytes in {} mode)",
                    mode.label()
                ));
            }
            let budget_workers = (headroom / per_worker_peak.max(1))
                .min(host_workers as u64)
                .max(1) as usize;
            (mode, budget_workers)
        }
    };

    fs::create_dir_all(&output_dir)
        .map_err(|e| format!("{}: {e}", output_dir.display()))?;

    // Frames export in parallel across the R16-bounded core count; each worker
    // takes one contiguous slice of the output range and verifies its own
    // files, so the assembled result stays in output order.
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
        "overwrite": overwrite,
        "source_has_alpha": probe_has_alpha,
        "alpha_composited": probe_has_alpha,
        "start_frame": start,
        "end_frame": end,
        "frame_rate": frame_rate,
        "source_frame_rate": source_frame_rate,
        "output_frame_rate": format_rate(output_fps),
        "transfer": probe_transfer,
        "primaries": probe_primaries_name,
        "hdr": probe_hdr,
        "content_peak_nits": probe_peak_nits,
        "workers": workers,
        "resource_mode": resource_mode.key(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::MutexGuard;
    use crate::memory_budget::{
        apply_shared_config, shared_config, shared_reserved_host_bytes, BudgetConfig, Ceiling,
        ResourceMode,
    };

    fn lock_budget() -> MutexGuard<'static, ()> {
        crate::memory_budget::shared_budget_test_lock()
    }

    /// Guard that restores the shared R16 memory configuration when dropped.
    struct BudgetGuard {
        previous: BudgetConfig,
        _lock: MutexGuard<'static, ()>,
    }

    impl BudgetGuard {
        fn set(config: BudgetConfig) -> Self {
            let lock = lock_budget();
            let previous = shared_config();
            apply_shared_config(config);
            Self {
                previous,
                _lock: lock,
            }
        }
    }

    impl Drop for BudgetGuard {
        fn drop(&mut self) {
            apply_shared_config(self.previous);
        }
    }

    #[test]
    fn encoder_writes_standard_format_blank_line_adaptive_rle_and_primaries() {
        let _lock = lock_budget();
        let width = 16u32;
        let height = 4u32;
        let mut pixels = vec![[0.0f64; 3]; (width * height) as usize];
        for (i, px) in pixels.iter_mut().enumerate() {
            if i < 16 {
                *px = [100.0, 50.0, 12.5];
            } else {
                *px = [(i as f64) * 0.25, 1.0, 0.5];
            }
        }
        let bt2020 = ColourSpace::WideGamut.primaries();
        let bytes = try_encode_frame(&pixels, width, height, true, 1.5, true, Some(bt2020))
            .expect("encodes standard Radiance RGBE");

        // Verify the header structure: #?RADIANCE, FORMAT=32-bit_rle_rgbe,
        // PRIMARIES, an empty line terminator, then -Y H +X W.
        let marker = b"\n\n-Y 4 +X 16\n";
        let split = bytes
            .windows(marker.len())
            .position(|w| w == marker)
            .expect("header terminates with a blank line before resolution");
        let header = String::from_utf8_lossy(&bytes[..split + marker.len()]);
        assert!(header.starts_with("#?RADIANCE\n"));
        assert!(header.contains("FORMAT=32-bit_rle_rgbe\n"));
        assert!(header.contains("EXPOSURE=1.5\n"));
        assert!(header.contains(
            "PRIMARIES=0.7080 0.2920 0.1700 0.7970 0.1310 0.0460 0.3127 0.3290\n"
        ));

        // Verify adaptive scanline RLE header [2, 2, 0, 16] at payload start.
        let payload = &bytes[split + marker.len()..];
        assert_eq!(&payload[..4], &[2, 2, 0, 16]);

        let decoded = decode(&bytes).expect("decodes standard Radiance RGBE");
        assert!(decoded.rle);
        assert!(decoded.top_down);
        assert!((decoded.exposure - 1.5).abs() < 1e-9);
        assert_eq!(
            decoded.primaries.as_ref().and_then(primaries_name),
            Some("bt2020")
        );
        assert_eq!(decoded.pixels.len(), pixels.len());
    }

    #[test]
    fn decoder_accepts_external_standard_32bit_rle_rgbe_uncompressed_and_old_rle() {
        let _lock = lock_budget();
        // 1x1 standard Radiance picture with uncompressed scanline (the exact
        // form used by external Radiance tools for narrow images).
        let mut raw_1x1 = Vec::new();
        raw_1x1.extend_from_slice(
            b"#?RADIANCE\n\
              pfilt -1\n\
              FORMAT=32-bit_rle_rgbe\n\
              EXPOSURE=2.0\n\
              EXPOSURE=0.5\n\
              PRIMARIES=0.7080 0.2920 0.1700 0.7970 0.1310 0.0460 0.3127 0.3290\n\
              \n\
              -Y 1 +X 1\n",
        );
        // [128, 64, 32, 129] => [1.0, 0.5, 0.25]
        raw_1x1.extend_from_slice(&[128, 64, 32, 129]);
        let decoded = decode(&raw_1x1).expect("decodes standard 1x1 RGBE");
        assert_eq!(decoded.width, 1);
        assert_eq!(decoded.height, 1);
        assert!(!decoded.rle);
        assert!((decoded.exposure - 1.0).abs() < 1e-9);
        assert_eq!(
            decoded.primaries.as_ref().and_then(primaries_name),
            Some("bt2020")
        );
        assert!((decoded.pixels[0][0] - 1.0).abs() < 1e-9);
        assert!((decoded.pixels[0][1] - 0.5).abs() < 1e-9);
        assert!((decoded.pixels[0][2] - 0.25).abs() < 1e-9);

        // Old-style RLE scanline: 1 pixel followed by [1, 1, 1, 3] repeating
        // it 3 more times for a 4x1 picture.
        let mut old_rle = Vec::new();
        old_rle.extend_from_slice(
            b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 4\n",
        );
        old_rle.extend_from_slice(&[128, 128, 128, 130]); // [2.0, 2.0, 2.0]
        old_rle.extend_from_slice(&[1, 1, 1, 3]); // repeat 3 times
        let decoded = decode(&old_rle).expect("decodes old-style RLE RGBE");
        assert!(decoded.rle);
        assert_eq!(decoded.pixels.len(), 4);
        for px in &decoded.pixels {
            assert!((px[0] - 2.0).abs() < 1e-9);
        }

        // Non-standard legacy format identifiers are rejected.
        let bogus = b"#?RADIANCE\nFORMAT=32-bit-rle\n\n-Y 1 +X 1\n\x80\x80\x80\x81";
        let err = decode(bogus).unwrap_err();
        assert!(err.contains("32-bit-rle"), "{err}");
    }

    #[test]
    fn decoder_accounts_memory_in_r16_ledger_and_yolo_lifts_ceiling() {
        // Hold the shared budget lock before allocating any leased HDR buffer
        // so `encoded` cannot occupy shared ledger bytes while another test
        // holds `shared_budget_test_lock()`, and drops before the lock releases.
        let _guard = BudgetGuard::set(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Auto,
            reserve: None,
        });
        let pixels = vec![[1.0, 2.0, 3.0]; 32 * 32];
        let encoded =
            try_encode_frame(&pixels, 32, 32, true, 1.0, true, None).expect("encodes 32x32");

        // Tight Standard ceiling: 32x32 decoded pixels need 24,576 bytes +
        // 128-byte scanline scratch = 24,704 bytes, exceeding an 8 KiB ceiling.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(8 * 1024),
            reserve: None,
        });
        let err = decode(&encoded).unwrap_err();
        assert!(
            err.contains("memory budget"),
            "Standard ceiling refusal must cite memory budget: {err}"
        );

        // Switching to YOLO lifts the software ceiling and decodes cleanly,
        // while still tracking the live reservation truthfully in the ledger.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(8 * 1024),
            reserve: None,
        });
        let before = shared_reserved_host_bytes();
        let decoded = decode(&encoded).expect("YOLO mode lifts software ceiling");
        let expected_bytes = (32 * 32 * std::mem::size_of::<[f64; 3]>()) as u64;
        assert_eq!(decoded.leased_bytes(), expected_bytes);
        assert!(
            shared_reserved_host_bytes() >= before + expected_bytes,
            "live decoded buffer must remain reserved in shared ledger"
        );
        drop(decoded);
        assert!(
            shared_reserved_host_bytes() <= before,
            "dropping DecodedHdr must release its shared-ledger reservation"
        );
    }

    #[test]
    fn public_encoder_retains_r16_memory_lease_until_dropped() {
        let pixels = vec![[2.0, 4.0, 8.0]; 32 * 32];

        // Tight Standard ceiling refuses encoding via the R16 ledger.
        let _guard = BudgetGuard::set(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(1024),
            reserve: None,
        });
        let err = try_encode_frame(&pixels, 32, 32, true, 1.0, true, None).unwrap_err();
        assert!(
            err.contains("memory budget"),
            "tight ceiling refusal must cite memory budget: {err}"
        );

        // Switching to YOLO lifts the ceiling while keeping live accounting.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1024),
            reserve: None,
        });
        let before = shared_reserved_host_bytes();
        let encoded =
            try_encode_frame(&pixels, 32, 32, true, 1.0, true, None).expect("encodes in YOLO");
        assert!(
            encoded.leased_bytes() >= encoded.len() as u64 && encoded.leased_bytes() > 0,
            "EncodedHdr must track its buffer bytes in the ledger"
        );
        assert!(
            shared_reserved_host_bytes() >= before + encoded.leased_bytes(),
            "try_encode_frame result must remain reserved in shared ledger until dropped"
        );
        drop(encoded);
        assert!(
            shared_reserved_host_bytes() <= before,
            "dropping try_encode_frame result must release its ledger reservation"
        );

        let before_sync = shared_reserved_host_bytes();
        let encoded_sync = encode_frame(&pixels, 32, 32, false, 1.0, true);
        assert!(encoded_sync.leased_bytes() >= encoded_sync.len() as u64);
        assert!(
            shared_reserved_host_bytes() >= before_sync + encoded_sync.leased_bytes(),
            "encode_frame result must remain reserved in shared ledger until dropped"
        );
        drop(encoded_sync);
        assert!(
            shared_reserved_host_bytes() <= before_sync,
            "dropping encode_frame result must release its ledger reservation"
        );
    }

    #[test]
    fn validate_defaults_accepts_overwrite_and_large_u64_number_start() {
        let mut valid = Map::new();
        valid.insert("overwrite".into(), json!(false));
        valid.insert("number_start".into(), json!(u64::from(u32::MAX) + 1));
        validate_defaults(&valid).expect("accepts overwrite=false and number_start > u32::MAX");

        valid.insert("overwrite".into(), json!(true));
        valid.insert("number_start".into(), json!(i64::MAX));
        validate_defaults(&valid).expect("accepts overwrite=true and number_start = i64::MAX");

        valid.insert("number_start".into(), json!(u64::MAX));
        validate_defaults(&valid).expect("accepts number_start = u64::MAX");

        let mut bad_overwrite = Map::new();
        bad_overwrite.insert("overwrite".into(), json!("yes"));
        assert!(validate_defaults(&bad_overwrite).is_err());

        let mut bad_start = Map::new();
        bad_start.insert("number_start".into(), json!(-1));
        assert!(validate_defaults(&bad_start).is_err());
    }

    #[test]
    fn export_refuses_existing_output_by_default_and_replaces_when_overwrite_is_true() {
        let _lock = lock_budget();
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("radiance-unit-overwrite-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let source = root.join("src.hdr");
        let pixels = vec![[12.0, 6.0, 3.0]; 16 * 4];
        let encoded = try_encode_frame(
            &pixels,
            16,
            4,
            true,
            1.0,
            true,
            Some(ColourSpace::WideGamut.primaries()),
        )
        .unwrap();
        fs::write(&source, encoded.as_bytes()).unwrap();
        drop(encoded);

        let out_dir = root.join("out");
        fs::create_dir_all(&out_dir).unwrap();
        let existing = out_dir.join("frame0000.hdr");
        let sentinel = b"do-not-clobber-existing-hdr";
        fs::write(&existing, sentinel).unwrap();

        // Default (overwrite omitted) refuses and keeps sentinel intact.
        let err = operation(&json!({
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
        }))
        .unwrap_err();
        assert!(
            err.contains("already exists") && err.contains("overwrite"),
            "unexpected refusal: {err}"
        );
        assert_eq!(fs::read(&existing).unwrap(), sentinel);

        // Explicit overwrite=true replaces the file and verifies it.
        let ok = operation(&json!({
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "overwrite": true,
        }))
        .expect("explicit overwrite=true succeeds");
        assert_eq!(ok["overwrite"], json!(true));
        assert_eq!(ok["verified"], json!(true));
        let replaced = fs::read(&existing).unwrap();
        assert_ne!(replaced, sentinel);
        let decoded = decode(&replaced).expect("replaced file is a valid Radiance HDR");
        assert_eq!((decoded.width, decoded.height), (16, 4));

        let _ = fs::remove_dir_all(&root);
    }
}
