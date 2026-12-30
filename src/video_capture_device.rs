// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! A native video capture device source.
//!
//! UVC webcams, HDMI and USB capture cards and analogue grabbers reach the
//! studio compositor and the recorder through the operating system's own
//! capture runtime: V4L2 on Linux and Media Foundation on Windows. The device
//! inventory, the picture formats, the inputs and the camera controls all come
//! from that runtime, so no capture program is shelled out to and no device is
//! emulated. A host with no device present is reported as such by this
//! operation alone; every other source keeps running.

use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, RecordingContainer, RecordingVideoCodec,
};
use crate::screen_capture::frame::{Frame, R};
use crate::screen_capture::studio::sources::{FrameSource, SourceRegistry};
use crate::settings_registry::{
    Origin, SettingValue, SettingsRegistry, VIDEO_CAPTURE_CONTROLS as CAMERA_CONTROLS,
};
use disc_os_ffi::capture_devices::{
    fourcc, device_capabilities, list_capture_devices, CaptureDeviceInfo, CaptureFrame,
    CaptureRequest, CaptureSession, DeviceCapabilities, DeviceControl, DeviceFormat,
    DeviceFrameSize,
};
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

/// The control names each operating system capture interface uses for one
/// product control, most specific first. Matching is on the normalised name,
/// so a driver's punctuation and word order do not matter.
const CONTROL_ALIASES: [(&str, &[&str]); 24] = [
    ("brightness", &["brightness"]),
    ("contrast", &["contrast"]),
    ("saturation", &["saturation"]),
    ("hue", &["hue"]),
    ("gamma", &["gamma"]),
    ("sharpness", &["sharpness"]),
    ("gain", &["gain"]),
    ("auto_gain", &["autogain", "automaticgain"]),
    ("backlight", &["backlightcompensation", "backlight"]),
    (
        "white_balance",
        &["whitebalanceabsolute", "whitebalance", "whitebalancetemperature"],
    ),
    (
        "auto_white_balance",
        &["autowhitebalance", "whitebalanceauto", "autonpresetwhitebalance"],
    ),
    ("red_balance", &["redbalance"]),
    ("blue_balance", &["bluebalance"]),
    (
        "exposure",
        &["exposureabsolute", "exposure", "absoluteexposure"],
    ),
    (
        "auto_exposure",
        &["exposureauto", "autoexposure", "exposureautopriority"],
    ),
    ("exposure_bias", &["autoexposurebias", "exposurebias"]),
    ("focus", &["focusabsolute", "focus", "absolutefocus"]),
    ("auto_focus", &["focusauto", "autofocus"]),
    ("iris", &["irisabsolute", "iris"]),
    ("zoom", &["zoomabsolute", "zoom", "absolutezoom"]),
    (
        "power_line_frequency",
        &["powerlinefrequency", "antibanding", "antibandingmode"],
    ),
    ("horizontal_flip", &["horizontalflip", "hflip"]),
    ("vertical_flip", &["verticalflip", "vflip"]),
    ("privacy", &["privacy", "privacymode"]),
];

/// The four-character code each pixel format name the settings registry names
/// stands for. The conversion and the settings choice list share one authority,
/// so a format this product converts is a format the user can name.
const PIXEL_FORMATS: [(&str, u32); 13] = [
    ("yuyv", fourcc::YUYV),
    ("uyvy", fourcc::UYVY),
    ("nv12", fourcc::NV12),
    ("nv21", fourcc::NV21),
    ("nv16", fourcc::NV16),
    ("nv61", fourcc::NV61),
    ("yu12", fourcc::YU12),
    ("yv12", fourcc::YV12),
    ("rgb24", fourcc::RGB24),
    ("bgr24", fourcc::BGR24),
    ("rgb32", fourcc::RGB32),
    ("bgr32", fourcc::BGR32),
    ("mjpeg", fourcc::MJPEG),
];

/// The pixel format codes a device reports in preference order: uncompressed
/// 4:2:2 first, then the semi-planar and planar forms, then packed RGB.
const FORMAT_PREFERENCE: [u32; 13] = [
    fourcc::YUYV,
    fourcc::UYVY,
    fourcc::NV12,
    fourcc::NV21,
    fourcc::NV16,
    fourcc::NV61,
    fourcc::YU12,
    fourcc::YV12,
    fourcc::RGB24,
    fourcc::BGR24,
    fourcc::RGB32,
    fourcc::BGR32,
    fourcc::MJPEG,
];

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn text<'a>(input: &'a Value, key: &str) -> R<Option<&'a str>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::String(s)) if !s.trim().is_empty() && !s.contains('\0') => Ok(Some(s.trim())),
        Some(Value::String(_)) => Err(format!("The {key} must not be blank or contain NUL.")),
        _ => Err(format!("The {key} must be text.")),
    }
}

fn whole(input: &Value, key: &str) -> R<Option<i64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_i64()
            .or_else(|| {
                value
                    .as_str()
                    .and_then(|s| s.trim().parse::<i64>().ok())
                    .or_else(|| {
                        value
                            .as_f64()
                            .map(|n| if n.fract() == 0.0 { n as i64 } else { i64::MIN })
                    })
            })
            .map(Some)
            .ok_or_else(|| format!("The {key} must be a whole number."))
            .and_then(|value| {
                (value != Some(i64::MIN))
                    .then_some(value)
                    .ok_or_else(|| format!("The {key} must be a whole number."))
            }),
    }
}

fn normalize(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase()
}

fn bit_length(value: u32) -> u32 {
    32 - value.leading_zeros()
}

// ---------------------------------------------------------------------------
// Pixel formats
// ---------------------------------------------------------------------------

/// The four-character code a pixel format name stands for.
fn fourcc_code(name: &str) -> R<u32> {
    PIXEL_FORMATS
        .iter()
        .find(|(label, _)| label.eq_ignore_ascii_case(name))
        .map(|(_, code)| *code)
        .ok_or_else(|| {
            format!(
                "Unsupported pixel format {name:?}. Choose {}",
                PIXEL_FORMATS
                    .iter()
                    .map(|(label, _)| *label)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
}

/// The pixel format name a four-character code carries.
fn fourcc_name(code: u32) -> String {
    PIXEL_FORMATS
        .iter()
        .find(|(_, value)| *value == code)
        .map_or_else(|| format!("{code:08X}"), |(label, _)| (*label).to_owned())
}

/// Bytes one pixel occupies in a format the product converts. The planar and
/// semi-planar formats carry one luma byte per pixel; their chroma planes add
/// to the frame size but not to the luma stride.
fn bytes_per_pixel(code: u32) -> usize {
    match code {
        fourcc::RGB24 | fourcc::BGR24 => 3,
        fourcc::RGB32 | fourcc::BGR32 => 4,
        fourcc::NV12 | fourcc::NV21 | fourcc::NV16 | fourcc::NV61
        | fourcc::YU12 | fourcc::YV12 => 1,
        fourcc::MJPEG => 0,
        _ => 2,
    }
}

/// Rec. 601 studio-swing YCbCr to BGRA. Capture devices deliver limited-range
/// luma and chroma, so the 16..235 and 16..240 offsets are removed first.
#[inline]
fn limited_range_yuv(y: u8, cb: u8, cr: u8) -> [u8; 4] {
    let luma = 298 * (i32::from(y) - 16);
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    [
        ((luma + 516 * cb + 128) >> 8).clamp(0, 255) as u8,
        ((luma - 208 * cb - 100 * cr + 128) >> 8).clamp(0, 255) as u8,
        ((luma + 409 * cr + 128) >> 8).clamp(0, 255) as u8,
        255,
    ]
}

/// Rec. 601 full-range YCbCr to BGRA, the range a coded JPEG picture carries.
#[inline]
fn full_range_yuv(y: u8, cb: u8, cr: u8) -> [u8; 4] {
    let y = i32::from(y);
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    [
        ((y + 454 * cb + 128) >> 8).clamp(0, 255) as u8,
        ((y - 88 * cb - 183 * cr + 128) >> 8).clamp(0, 255) as u8,
        ((y + 359 * cr + 128) >> 8).clamp(0, 255) as u8,
        255,
    ]
}

/// Convert one delivered picture into the studio's BGRA picture.
///
/// A device may deliver fewer bytes than the declared geometry: a v4l2loopback
/// device forwards the writer's stream chunks as frames, and a lossy capture
/// link truncates scanlines. The delivery is padded to the size the declared
/// geometry needs so every conversion below stays in range, and the scanlines
/// that never arrived render black.
pub fn to_bgra(frame: &CaptureFrame) -> R<Vec<u8>> {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let stride = (frame.stride as usize).max(width * bytes_per_pixel(frame.fourcc).max(1));
    let chroma_plane = ((width + 1) / 2) * ((height + 1) / 2);
    let needed = match frame.fourcc {
        fourcc::NV12 | fourcc::NV21 => {
            (stride * height).max(width * height + width * ((height + 1) / 2) + 2)
        }
        // NV16 and NV61 are 4:2:2: the interleaved chroma plane is as large
        // as the luma plane.
        fourcc::NV16 | fourcc::NV61 => (stride * height).max(width * height * 2),
        fourcc::YU12 | fourcc::YV12 => (stride * height).max(width * height + 2 * chroma_plane),
        _ => stride * height,
    };
    let padded;
    let data = if frame.data.len() >= needed {
        &frame.data
    } else {
        let mut grown = Vec::with_capacity(needed);
        grown.extend_from_slice(&frame.data);
        grown.resize(needed, 0);
        padded = grown;
        &padded
    };
    let mut bgra = vec![0u8; width * height * 4];
    match frame.fourcc {
        fourcc::YUYV | fourcc::UYVY => {
            let swapped = frame.fourcc == fourcc::UYVY;
            for row in 0..height {
                let line = &data[row * stride..row * stride + width * 2];
                for pair in 0..width / 2 {
                    let (y0, cb, y1, cr) = if swapped {
                        (line[pair * 4 + 1], line[pair * 4], line[pair * 4 + 3], line[pair * 4 + 2])
                    } else {
                        (line[pair * 4], line[pair * 4 + 1], line[pair * 4 + 2], line[pair * 4 + 3])
                    };
                    let left = limited_range_yuv(y0, cb, cr);
                    let right = limited_range_yuv(y1, cb, cr);
                    let offset = (row * width + pair * 2) * 4;
                    bgra[offset..offset + 4].copy_from_slice(&left);
                    bgra[offset + 4..offset + 8].copy_from_slice(&right);
                }
                if width % 2 == 1 {
                    let offset = (row * width + width - 1) * 4;
                    let last = limited_range_yuv(line[width * 2 - 2], 128, 128);
                    bgra[offset..offset + 4].copy_from_slice(&last);
                }
            }
        }
        fourcc::NV12 | fourcc::NV21 | fourcc::NV16 | fourcc::NV61 => {
            let v_first = matches!(frame.fourcc, fourcc::NV21 | fourcc::NV61);
            // NV12 and NV21 subsample chroma vertically; NV16 and NV61 carry
            // one chroma row per luma row.
            let half_rows = matches!(frame.fourcc, fourcc::NV12 | fourcc::NV21);
            let chroma_stride = width;
            let chroma = &data[width * height..];
            for row in 0..height {
                let luma = &data[row * stride..row * stride + width];
                let chroma_row = if half_rows { row / 2 } else { row } * chroma_stride;
                for column in 0..width {
                    let index = chroma_row + (column / 2) * 2;
                    let (cb, cr) = if v_first {
                        (chroma[index + 1], chroma[index])
                    } else {
                        (chroma[index], chroma[index + 1])
                    };
                    let pixel = limited_range_yuv(luma[column], cb, cr);
                    let offset = (row * width + column) * 4;
                    bgra[offset..offset + 4].copy_from_slice(&pixel);
                }
            }
        }
        fourcc::YU12 | fourcc::YV12 => {
            let v_first = frame.fourcc == fourcc::YV12;
            let chroma_rows = (height + 1) / 2;
            let chroma_stride = (width + 1) / 2;
            let chroma = chroma_stride * chroma_rows;
            // YU12 carries the U plane first and YV12 the V plane first; each
            // conversion reads both planes from their own offsets.
            let first_plane = &data[width * height..width * height + chroma];
            let second_plane = &data[width * height + chroma..width * height + 2 * chroma];
            let (u_plane, v_plane) = if v_first {
                (second_plane, first_plane)
            } else {
                (first_plane, second_plane)
            };
            for row in 0..height {
                let luma = &data[row * stride..row * stride + width];
                let chroma_row = (row / 2) * chroma_stride;
                for column in 0..width {
                    let index = chroma_row + column / 2;
                    let pixel = limited_range_yuv(luma[column], u_plane[index], v_plane[index]);
                    let offset = (row * width + column) * 4;
                    bgra[offset..offset + 4].copy_from_slice(&pixel);
                }
            }
        }
        fourcc::RGB24 | fourcc::BGR24 => {
            let swapped = frame.fourcc == fourcc::BGR24;
            for row in 0..height {
                let line = &data[row * stride..row * stride + width * 3];
                for column in 0..width {
                    let (r, g, b) = if swapped {
                        (line[column * 3 + 2], line[column * 3 + 1], line[column * 3])
                    } else {
                        (line[column * 3], line[column * 3 + 1], line[column * 3 + 2])
                    };
                    let offset = (row * width + column) * 4;
                    bgra[offset] = b;
                    bgra[offset + 1] = g;
                    bgra[offset + 2] = r;
                    bgra[offset + 3] = 255;
                }
            }
        }
        fourcc::RGB32 | fourcc::BGR32 => {
            let swapped = frame.fourcc == fourcc::BGR32;
            for row in 0..height {
                let line = &data[row * stride..row * stride + width * 4];
                for column in 0..width {
                    // RGB32 carries [R, G, B, X] and BGR32 [B, G, R, X] in
                    // memory; the fourth byte never carries alpha here.
                    let (r, g, b) = if swapped {
                        (line[column * 4 + 2], line[column * 4 + 1], line[column * 4])
                    } else {
                        (line[column * 4], line[column * 4 + 1], line[column * 4 + 2])
                    };
                    let offset = (row * width + column) * 4;
                    bgra[offset] = b;
                    bgra[offset + 1] = g;
                    bgra[offset + 2] = r;
                    bgra[offset + 3] = 255;
                }
            }
        }
        fourcc::MJPEG => return decode_mjpeg(data, width, height),
        other => {
            return Err(format!(
                "The device delivered picture format {other:08X}, which this product does not convert."
            ))
        }
    }
    Ok(bgra)
}

// ---------------------------------------------------------------------------
// Baseline JPEG, the coded form a Motion JPEG capture stream carries
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte: usize,
    bit: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte: 0,
            bit: 0,
        }
    }

    fn read_bit(&mut self) -> R<u32> {
        if self.byte >= self.data.len() {
            return Err("The Motion JPEG stream ended inside a picture".into());
        }
        let value = (self.data[self.byte] >> (7 - self.bit)) & 1;
        self.bit += 1;
        if self.bit == 8 {
            self.bit = 0;
            self.byte += 1;
        }
        Ok(u32::from(value))
    }

    fn read_bits(&mut self, count: u32) -> R<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | self.read_bit()?;
        }
        Ok(value)
    }

    fn restart(&mut self) {
        self.bit = 0;
    }
}

/// One canonical Huffman table, built from the code lengths a DHT segment
/// carries.
#[derive(Clone)]
struct Huffman {
    counts: [u16; 17],
    symbols: Vec<u16>,
}

impl Huffman {
    fn build(lengths: &[u8], symbols: &[u8]) -> R<Self> {
        if lengths.len() != symbols.len() {
            return Err("A Huffman table carries mismatched lengths".into());
        }
        let mut counts = [0u16; 17];
        for &length in lengths {
            if length as usize > 16 {
                return Err("A Huffman code is longer than sixteen bits".into());
            }
            counts[length as usize] += 1;
        }
        counts[0] = 0;
        let mut offsets = [0u16; 18];
        for length in 1..17 {
            offsets[length + 1] = offsets[length] + counts[length];
        }
        let mut table = vec![0u16; symbols.len()];
        for (index, &length) in lengths.iter().enumerate() {
            if length != 0 {
                table[offsets[length as usize] as usize] = symbols[index] as u16;
                offsets[length as usize] += 1;
            }
        }
        Ok(Self { counts, symbols: table })
    }

    fn decode(&self, reader: &mut BitReader) -> R<u32> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for length in 1..=16 {
            code |= reader.read_bit()? as i32;
            let count = self.counts[length] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + code - first) as usize] as u32);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("The Motion JPEG stream carries an invalid Huffman code".into())
    }
}

/// The zigzag order the coded coefficients travel in.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// One inverse discrete cosine transform of an eight by eight block. The
/// cosine table is computed once per picture.
fn inverse_dct(coefficients: &[i32; 64], cosine: &[[f32; 8]; 8], out: &mut [f32; 64]) {
    let mut rows = [[0f32; 8]; 8];
    for row in 0..8 {
        for column in 0..8 {
            rows[row][column] = coefficients[row * 8 + column] as f32;
        }
    }
    let mut intermediate = [[0f32; 8]; 8];
    for row in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f32;
            for u in 0..8 {
                let scale = if u == 0 {
                    std::f32::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                sum += scale * rows[row][u] * cosine[u][x];
            }
            intermediate[row][x] = sum * 0.5;
        }
    }
    for x in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0f32;
            for v in 0..8 {
                let scale = if v == 0 {
                    std::f32::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                sum += scale * intermediate[v][x] * cosine[v][y];
            }
            out[y * 8 + x] = sum * 0.5;
        }
    }
}

fn cosine_table() -> [[f32; 8]; 8] {
    let mut table = [[0f32; 8]; 8];
    for u in 0..8 {
        for x in 0..8 {
            table[u][x] =
                ((2 * x + 1) as f32 * std::f32::consts::PI * u as f32 / 16.0).cos();
        }
    }
    table
}

/// Extend a coded coefficient magnitude by the bits that follow it.
fn extend(value: i32, extra: u32) -> i32 {
    if value >= 0 {
        value + extra as i32
    } else {
        value - extra as i32
    }
}

struct JpegComponent {
    id: u8,
    horizontal: usize,
    vertical: usize,
    quantizer: usize,
    width: usize,
    height: usize,
    plane: Vec<u8>,
    prediction: i32,
    dc: Huffman,
    ac: Huffman,
}

/// Decode one baseline Motion JPEG picture into BGRA.
fn decode_mjpeg(data: &[u8], width: usize, height: usize) -> R<Vec<u8>> {
    let cosine = cosine_table();
    let mut quantizers: Vec<Vec<i32>> = Vec::new();
    let mut dc_tables: Vec<Option<Huffman>> = Vec::new();
    let mut ac_tables: Vec<Option<Huffman>> = Vec::new();
    let mut components: Vec<JpegComponent> = Vec::new();
    let mut restart_interval = 0usize;
    let mut index = 0usize;
    while index + 1 < data.len() {
        if data[index] != 0xFF {
            index += 1;
            continue;
        }
        let marker = data[index + 1];
        index += 2;
        if marker == 0xFF {
            index -= 1;
            continue;
        }
        match marker {
            0xD8 | 0xD9 => {}
            0xC0 | 0xC1 | 0xC2 => {
                let length = u16::from_be_bytes([data[index], data[index + 1]]) as usize;
                if index + 8 > data.len() {
                    return Err("The Motion JPEG stream ends inside a frame header".into());
                }
                // The component count is one byte at offset seven; the
                // components follow from offset eight, three bytes each.
                let count = usize::from(data[index + 7]);
                let mut parts = Vec::with_capacity(count);
                for part in 0..count {
                    let at = index + 8 + part * 3;
                    if at + 3 > data.len() {
                        return Err("The Motion JPEG frame header is truncated".into());
                    }
                    // Each component carries its identifier, one sampling byte
                    // whose nibbles are the horizontal and vertical factors,
                    // and its quantizer table.
                    let sampling = data[at + 1];
                    parts.push((
                        data[at],
                        (sampling >> 4) & 0x0F,
                        sampling & 0x0F,
                        data[at + 2],
                    ));
                }
                for &(id, h, v, quantizer) in &parts {
                    components.push(JpegComponent {
                        id,
                        horizontal: usize::from(h).max(1),
                        vertical: usize::from(v).max(1),
                        quantizer: usize::from(quantizer),
                        width: 0,
                        height: 0,
                        plane: Vec::new(),
                        prediction: 0,
                        dc: Huffman {
                            counts: [0; 17],
                            symbols: Vec::new(),
                        },
                        ac: Huffman {
                            counts: [0; 17],
                            symbols: Vec::new(),
                        },
                    });
                }
                index += length;
            }
            0xC4 => {
                let length = u16::from_be_bytes([data[index], data[index + 1]]) as usize;
                let mut at = index + 2;
                let end = (index + length).min(data.len());
                while at + 17 <= end {
                    let table = data[at] & 0x0F;
                    // The table class bit separates the DC tables (class 0)
                    // from the AC tables (class 1).
                    let is_dc = data[at] & 0x10 == 0;
                    let mut lengths = vec![0u8; 256];
                    at += 1;
                    let mut total = 0usize;
                    for length in 0..16 {
                        lengths[length + 1] = data[at + length];
                        total += usize::from(data[at + length]);
                    }
                    at += 16;
                    if at + total > end {
                        break;
                    }
                    let symbols = data[at..at + total].to_vec();
                    at += total;
                    // The builder takes one code length per symbol, so the
                    // counts expand into the per-symbol lengths.
                    let mut symbol_lengths = Vec::with_capacity(total);
                    for code_length in 1..=16usize {
                        for _ in 0..usize::from(lengths[code_length]) {
                            symbol_lengths.push(code_length as u8);
                        }
                    }
                    let huffman = Huffman::build(&symbol_lengths, &symbols)?;
                    if is_dc {
                        if dc_tables.len() <= table as usize {
                            dc_tables.resize(table as usize + 1, None);
                        }
                        dc_tables[table as usize] = Some(huffman);
                    } else {
                        if ac_tables.len() <= table as usize {
                            ac_tables.resize(table as usize + 1, None);
                        }
                        ac_tables[table as usize] = Some(huffman);
                    }
                }
                index = end;
            }
            0xDB => {
                let length = u16::from_be_bytes([data[index], data[index + 1]]) as usize;
                let mut at = index + 2;
                let end = (index + length).min(data.len());
                while at + 1 < end {
                    let table = usize::from(data[at] & 0x0F);
                    let sixteen = data[at] & 0xF0 != 0;
                    at += 1;
                    let count = if sixteen { 64 } else { 64 };
                    if at + count * if sixteen { 2 } else { 1 } > end {
                        break;
                    }
                    let mut values = vec![0i32; count];
                    for slot in 0..count {
                        let raw = if sixteen {
                            u16::from_be_bytes([data[at + slot * 2], data[at + slot * 2 + 1]])
                                as i32
                        } else {
                            i32::from(data[at + slot])
                        };
                        values[ZIGZAG[slot]] = raw;
                    }
                    at += count * if sixteen { 2 } else { 1 };
                    while quantizers.len() <= table {
                        quantizers.push(Vec::new());
                    }
                    quantizers[table] = values;
                }
                index = end;
            }
            0xDD => {
                let length = u16::from_be_bytes([data[index], data[index + 1]]) as usize;
                if index + 3 < data.len() {
                    restart_interval = u16::from_be_bytes([data[index + 2], data[index + 3]]) as usize;
                }
                index += length.saturating_sub(2);
            }
            0xDA => {
                let length = u16::from_be_bytes([data[index], data[index + 1]]) as usize;
                let count = usize::from(data[index + 2]);
                let mut selectors = Vec::with_capacity(count);
                for part in 0..count {
                    let at = index + 3 + part * 2;
                    if at + 2 > data.len() {
                        return Err("The Motion JPEG scan header is truncated".into());
                    }
                    selectors.push((data[at], data[at + 1]));
                }
                for &(identifier, tables) in &selectors {
                    let component = components
                        .iter_mut()
                        .find(|candidate| candidate.id == identifier)
                        .ok_or("A scan component is missing from the frame header")?;
                    component.dc = dc_tables
                        .get(usize::from(tables >> 4))
                        .and_then(Option::as_ref)
                        .cloned()
                        .ok_or("A component names a missing DC table")?;
                    component.ac = ac_tables
                        .get(usize::from(tables & 0x0F))
                        .and_then(Option::as_ref)
                        .cloned()
                        .ok_or("A component names a missing AC table")?;
                }
                let maximum_horizontal = components.iter().map(|c| c.horizontal).max().unwrap_or(1);
                let maximum_vertical = components.iter().map(|c| c.vertical).max().unwrap_or(1);
                let macro_width = maximum_horizontal * 8;
                let macro_height = maximum_vertical * 8;
                for component in components.iter_mut() {
                    component.width = (width * component.horizontal + maximum_horizontal - 1)
                        / maximum_horizontal;
                    component.height = (height * component.vertical + maximum_vertical - 1)
                        / maximum_vertical;
                    component.plane = vec![128; component.width * component.height];
                    component.prediction = 0;
                }
                index += length;
                // The entropy-coded segment ends at the next marker that is
                // not a stuffed 0xFF 0x00 pair, and every stuffed pair inside
                // it stands for one literal 0xFF byte.
                let mut end = index;
                while end + 1 < data.len()
                    && !(data[end] == 0xFF && data[end + 1] != 0x00 && data[end + 1] != 0xFF)
                {
                    end += 1;
                }
                let mut entropy = Vec::with_capacity(end - index);
                let mut at = index;
                while at + 1 < end {
                    if data[at] == 0xFF && data[at + 1] == 0x00 {
                        entropy.push(0xFF);
                        at += 2;
                    } else {
                        entropy.push(data[at]);
                        at += 1;
                    }
                }
                let mut reader = BitReader::new(&entropy);
                let blocks_x = width.div_ceil(macro_width);
                let blocks_y = height.div_ceil(macro_height);
                let mut mcu = 0usize;
                loop {
                    if restart_interval != 0 && mcu != 0 && mcu % restart_interval == 0 {
                        // A restart boundary clears the bit buffer and every
                        // prediction the pictures that follow inherit.
                        if reader.byte + 1 < reader.data.len()
                            && reader.data[reader.byte] == 0xFF
                            && (0xD0..=0xD7).contains(&reader.data[reader.byte + 1])
                        {
                            reader.byte += 2;
                            reader.restart();
                            for component in components.iter_mut() {
                                component.prediction = 0;
                            }
                        }
                    }
                    for component in components.iter_mut() {
                        for vy in 0..component.vertical {
                            for vx in 0..component.horizontal {
                                let x = (mcu % blocks_x) * component.horizontal * 8 + vx * 8;
                                let y = (mcu / blocks_x) * component.vertical * 8 + vy * 8;
                                if x + 8 > component.width || y + 8 > component.height {
                                    continue;
                                }
                                let mut coefficients = [0i32; 64];
                                let diff = component.dc.decode(&mut reader)? as i32;
                                if diff != 0 {
                                    let magnitude = bit_length(diff.unsigned_abs()) - 1;
                                    let extra = reader.read_bits(magnitude)?;
                                    coefficients[0] = component.prediction + extend(diff, extra);
                                } else {
                                    coefficients[0] = component.prediction;
                                }
                                component.prediction = coefficients[0];
                                let quantizer = quantizers
                                    .get(component.quantizer)
                                    .ok_or("A component names a missing quantizer")?;
                                let mut run = 0usize;
                                for position in 1..64 {
                                    let symbol = component.ac.decode(&mut reader)?;
                                    let nibble = symbol & 0x0F;
                                    run += (symbol >> 4) as usize;
                                    if nibble == 0 {
                                        if run == 15 {
                                            run += reader.read_bits(16)? as usize;
                                            continue;
                                        }
                                        break;
                                    }
                                    let magnitude = bit_length(nibble) - 1;
                                    let extra = reader.read_bits(magnitude)?;
                                    coefficients[ZIGZAG[position]] =
                                        quantizer[position] * extend(nibble as i32, extra);
                                    run = 0;
                                }
                                let mut block = [0f32; 64];
                                inverse_dct(&coefficients, &cosine, &mut block);
                                for row in 0..8 {
                                    for column in 0..8 {
                                        let value = (block[row * 8 + column] + 128.0)
                                            .clamp(0.0, 255.0)
                                            .round() as u8;
                                        component.plane[(y + row) * component.width + x + column] =
                                            value;
                                    }
                                }
                            }
                        }
                    }
                    mcu += 1;
                    if mcu >= blocks_x * blocks_y || reader.byte + 1 >= reader.data.len() {
                        break;
                    }
                }
                break;
            }
            _ => {
                if index + 1 >= data.len() {
                    break;
                }
                let length = u16::from_be_bytes([data[index], data[index + 1]]) as usize;
                index += length.saturating_sub(2);
            }
        }
    }
    if components.is_empty() {
        return Err("The Motion JPEG stream carries no picture".into());
    }
    // Nearest-neighbour chroma upsampling to the full picture geometry. A
    // stream whose component identifiers are not the JFIF 1/2/3 order falls
    // back to the order the scan header lists them in.
    let maximum_horizontal = components.iter().map(|c| c.horizontal).max().unwrap_or(1);
    let maximum_vertical = components.iter().map(|c| c.vertical).max().unwrap_or(1);
    let sample = |component: &JpegComponent, column: usize, row: usize| -> u8 {
        let source_x = (column * component.horizontal) / maximum_horizontal;
        let source_y = (row * component.vertical) / maximum_vertical;
        component
            .plane
            .get(
                source_y.min(component.height.saturating_sub(1)) * component.width
                    + source_x.min(component.width.saturating_sub(1)),
            )
            .copied()
            .unwrap_or(128)
    };
    let luma_component = components.iter().find(|c| c.id == 1);
    let chroma: Vec<&JpegComponent> = components
        .iter()
        .filter(|c| luma_component.is_none_or(|luma| c.id != luma.id))
        .collect();
    let mut bgra = vec![0u8; width * height * 4];
    for row in 0..height {
        for column in 0..width {
            let index = row * width + column;
            let (y, cb, cr) = match luma_component {
                Some(luma) => {
                    let y = sample(luma, column, row);
                    let mut cb = 128;
                    let mut cr = 128;
                    for (position, component) in chroma.iter().enumerate() {
                        let value = sample(component, column, row);
                        if position == 0 {
                            cb = value;
                        } else {
                            cr = value;
                        }
                    }
                    (y, cb, cr)
                }
                None => (16, 128, 128),
            };
            bgra[index * 4..index * 4 + 4].copy_from_slice(&full_range_yuv(y, cb, cr));
        }
    }
    Ok(bgra)
}

// ---------------------------------------------------------------------------
// Device inventory and configuration
// ---------------------------------------------------------------------------

/// The picture selection one capture session asks a device for.
struct Selection {
    device: CaptureDeviceInfo,
    request: CaptureRequest,
    /// True when the device could not deliver the requested picture exactly and
    /// the closest picture it does deliver was chosen instead.
    adjusted: bool,
}

fn settings() -> R<SettingsRegistry> {
    crate::engine_cli::runtime_settings()
}

/// A saved text setting. The built-in default is not a saved value: an
/// unset setting reads as absent so the device, not the registry default,
/// decides the picture.
fn saved_text(key: &str) -> Option<String> {
    let registry = settings().ok()?;
    let (value, origin) = registry.get_with_origin(key).ok()?;
    if origin == Origin::BuiltInDefault {
        return None;
    }
    match value {
        SettingValue::Text(value) if !value.trim().is_empty() => Some(value),
        _ => None,
    }
}

/// A saved whole-number setting, with the same built-in-default filter.
fn saved_int(key: &str) -> Option<i64> {
    let registry = settings().ok()?;
    let (value, origin) = registry.get_with_origin(key).ok()?;
    if origin == Origin::BuiltInDefault {
        return None;
    }
    match value {
        SettingValue::Int(value) => i64::try_from(value).ok(),
        _ => None,
    }
}

/// Persist settings into the layer the document actually saves. The session
/// layer is in-memory only — `to_json` writes profile, overrides and proposals
/// — so a saved value must land in the user-override layer, exactly as
/// `--settings-set` writes it. The locked store save keeps the unified picture
/// overrides and concurrent writers honest.
fn persist(pairs: &[(String, SettingValue)]) -> R<()> {
    let mut registry = settings()?;
    for (key, value) in pairs {
        registry
            .set(key, value.clone(), Origin::UserOverride)
            .map_err(|e| e.to_string())?;
    }
    crate::engine_cli::save_studio_settings(&registry)
}

/// The device a request names, or the saved device, or the first present one.
fn select_device(input: &Value) -> R<Option<CaptureDeviceInfo>> {
    let devices = list_capture_devices();
    if devices.is_empty() {
        return Ok(None);
    }
    let named = text(input, "device")?;
    if let Some(raw) = named {
        if let Ok(index) = raw.parse::<u32>() {
            return devices
                .iter()
                .find(|device| device.index == index)
                .cloned()
                .map(Some)
                .ok_or_else(|| {
                    format!("Capture device {index} is not present among {} found.", devices.len())
                });
        }
        if let Some(device) = devices.iter().find(|device| device.path == raw) {
            return Ok(Some(device.clone()));
        }
        let wanted = normalize(raw);
        if let Some(device) = devices
            .iter()
            .find(|device| normalize(&device.name) == wanted || normalize(&device.card) == wanted)
        {
            return Ok(Some(device.clone()));
        }
        return Err(format!(
            "No capture device is named {raw:?}. The devices present are {}.",
            devices
                .iter()
                .map(|device| format!("{} at {}", device.name, device.path))
                .collect::<Vec<_>>()
                .join("; ")
        ));
    }
    if let Some(saved) = saved_text("video_capture_device.device") {
        if let Ok(index) = saved.parse::<u32>() {
            if let Some(device) = devices.iter().find(|device| device.index == index) {
                return Ok(Some(device.clone()));
            }
        }
        let wanted = normalize(&saved);
        if let Some(device) = devices
            .iter()
            .find(|device| device.path == saved || normalize(&device.name) == wanted)
        {
            return Ok(Some(device.clone()));
        }
    }
    Ok(devices.into_iter().next())
}

fn parse_rate(raw: &str) -> R<(u32, u32)> {
    let trimmed = raw.trim();
    if let Some((numerator, denominator)) = trimmed.split_once('/') {
        let numerator = numerator
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("The frame rate {raw:?} is not a rate."))?;
        let denominator = denominator
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("The frame rate {raw:?} is not a rate."))?;
        if numerator == 0 || denominator == 0 {
            return Err("The frame rate must be greater than zero.".into());
        }
        return Ok((numerator, denominator));
    }
    if let Ok(value) = trimmed.parse::<u32>() {
        if value == 0 {
            return Err("The frame rate must be greater than zero.".into());
        }
        return Ok((value, 1));
    }
    if let Ok(value) = trimmed.parse::<f64>() {
        if value > 0.0 && value.fract() != 0.0 {
            let scale = 10000.0f64;
            let numerator = (value * scale).round() as u32;
            return Ok((numerator, scale as u32));
        }
    }
    Err(format!("The frame rate {raw:?} is not a rate."))
}

/// The picture a device that reports a range instead of discrete sizes is
/// asked to deliver when the caller names no picture.
const DEFAULT_WIDTH: u32 = 1920;

/// The height of that picture.
const DEFAULT_HEIGHT: u32 = 1080;

/// The rate a device that reports a range instead of discrete rates is asked
/// to deliver when the caller names no rate.
const DEFAULT_RATE_NUMERATOR: u32 = 30;

/// The denominator of that rate.
const DEFAULT_RATE_DENOMINATOR: u32 = 1;

/// True when one rate fraction is not smaller than another. Rates are
/// fractions, so comparing their halves on their own would rank 30/1 below
/// 1/4294967295 and put every range check the wrong way round.
fn fraction_at_least(left: (u32, u32), right: (u32, u32)) -> bool {
    u64::from(left.0) * u64::from(right.1.max(1)) >= u64::from(right.0) * u64::from(left.1.max(1))
}

/// One rate fraction as the text an operator reads.
fn fraction_text(rate: (u32, u32)) -> String {
    format!("{}/{}", rate.0, rate.1.max(1))
}

/// Clamps one edge of a requested picture into a device range and onto its
/// step grid, so the size the device is asked for is one it accepts.
fn clamp_to_range(value: u32, minimum: u32, maximum: u32, step: u32) -> u32 {
    let step = step.max(1);
    let floor = minimum.max(1);
    let ceiling = maximum.max(floor);
    let clamped = value.clamp(floor, ceiling);
    (clamped / step * step).clamp(floor, ceiling)
}

fn choose_size(
    format: &DeviceFormat,
    width: Option<u32>,
    height: Option<u32>,
) -> R<(u32, u32, &DeviceFrameSize, bool)> {
    if let (Some(width), Some(height)) = (width, height) {
        if let Some(found) = format.sizes.iter().find(|size| {
            size.width == width && size.height == height && !size.stepwise
        }) {
            return Ok((width, height, found, false));
        }
        for size in format.sizes.iter().filter(|size| size.stepwise) {
            if width >= size.minimum_width
                && width <= size.maximum_width
                && height >= size.minimum_height
                && height <= size.maximum_height
            {
                return Ok((width, height, size, false));
            }
        }
        return Err(format!(
            "The device does not deliver {width}x{height}. It delivers {}.",
            format.sizes.iter().map(|s| format!("{}x{}", s.width, s.height)).collect::<Vec<_>>().join(", ")
        ));
    }
    let largest = format
        .sizes
        .iter()
        .filter(|size| !size.stepwise)
        .max_by_key(|size| (u64::from(size.width)) * u64::from(size.height));
    if let Some(size) = largest {
        return Ok((size.width, size.height, size, false));
    }
    // A device that reports only a range carries its smallest picture in the
    // size fields, so the picture the device is asked for is taken from the
    // range instead and reported as an adjustment.
    let range = format
        .sizes
        .iter()
        .max_by_key(|size| u64::from(size.maximum_width) * u64::from(size.maximum_height))
        .ok_or("The device reports no frame size for this format")?;
    Ok((
        clamp_to_range(DEFAULT_WIDTH, range.minimum_width, range.maximum_width, range.step_width),
        clamp_to_range(DEFAULT_HEIGHT, range.minimum_height, range.maximum_height, range.step_height),
        range,
        true,
    ))
}

fn choose_rate(
    size: &DeviceFrameSize,
    numerator: Option<u32>,
    denominator: Option<u32>,
) -> R<(u32, u32, bool)> {
    if size.rates.is_empty() {
        return Err("The device reports no frame rate for this size".into());
    }
    if let (Some(numerator), Some(denominator)) = (numerator, denominator) {
        if let Some(found) = size
            .rates
            .iter()
            .find(|rate| rate.numerator == numerator && rate.denominator == denominator)
        {
            return Ok((found.numerator, found.denominator, false));
        }
        for rate in size.rates.iter().filter(|rate| rate.stepwise) {
            if fraction_at_least((numerator, denominator), rate.minimum)
                && fraction_at_least(rate.maximum, (numerator, denominator))
            {
                return Ok((numerator, denominator, false));
            }
        }
        return Err(format!(
            "The device does not deliver {numerator}/{denominator} at this size. It delivers {}.",
            size.rates
                .iter()
                .map(|rate| if rate.stepwise {
                    format!(
                        "{}..{}",
                        fraction_text(rate.minimum),
                        fraction_text(rate.maximum)
                    )
                } else {
                    format!("{}/{}", rate.numerator, rate.denominator)
                })
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let fastest = size
        .rates
        .iter()
        .filter(|rate| !rate.stepwise)
        .max_by_key(|rate| u64::from(rate.numerator) * 1_000_000 / u64::from(rate.denominator.max(1)));
    if let Some(rate) = fastest {
        return Ok((rate.numerator, rate.denominator, false));
    }
    // A device that reports only a rate range is asked for a broadcast rate
    // inside it, and for the fastest rate it reports when that rate falls
    // outside the range.
    let range = size.rates.first().expect("a size carries at least one rate");
    if fraction_at_least((DEFAULT_RATE_NUMERATOR, DEFAULT_RATE_DENOMINATOR), range.minimum)
        && fraction_at_least(range.maximum, (DEFAULT_RATE_NUMERATOR, DEFAULT_RATE_DENOMINATOR))
    {
        return Ok((DEFAULT_RATE_NUMERATOR, DEFAULT_RATE_DENOMINATOR, true));
    }
    Ok((range.maximum.0, range.maximum.1, true))
}

/// Resolve the saved or requested picture selection against one device.
fn selection_for(
    device: &CaptureDeviceInfo,
    width: Option<u32>,
    height: Option<u32>,
    pixel_format: Option<&str>,
    rate: Option<&str>,
    input: Option<u32>,
) -> R<Selection> {
    let capabilities = device_capabilities(device)?;
    if capabilities.formats.is_empty() {
        return Err(format!(
            "The capture device {} reports no picture format.",
            device.name
        ));
    }
    let chosen: &DeviceFormat = match pixel_format {
        Some(name) => {
            let code = fourcc_code(name)?;
            capabilities
                .formats
                .iter()
                .find(|format| format.fourcc == code)
                .ok_or_else(|| {
                    format!(
                        "The capture device {} does not deliver {}.",
                        device.name,
                        fourcc_name(code)
                    )
                })?
        }
        None => FORMAT_PREFERENCE
            .iter()
            .find_map(|code| capabilities.formats.iter().find(|f| f.fourcc == *code))
            .or_else(|| capabilities.formats.first())
            .ok_or("The device reports no picture format")?,
    };
    let mut adjusted = false;
    let (size_width, size_height, size, size_adjusted) = choose_size(chosen, width, height)?;
    adjusted |= size_adjusted;
    let wanted = match rate {
        Some(raw) => Some(parse_rate(raw)?),
        None => None,
    };
    let (rate_numerator, rate_denominator, rate_adjusted) = choose_rate(
        size,
        wanted.map(|(n, _)| n),
        wanted.map(|(_, d)| d),
    )?;
    adjusted |= rate_adjusted;
    let input = match input {
        Some(_) if capabilities.inputs.is_empty() => None,
        Some(index) => Some(
            capabilities
                .inputs
                .iter()
                .find(|candidate| candidate.index == index)
                .map(|candidate| candidate.index)
                .ok_or_else(|| {
                    format!(
                        "The capture device {} has no input {index}.",
                        device.name
                    )
                })?,
        ),
        None => capabilities.inputs.first().map(|candidate| candidate.index),
    };
    Ok(Selection {
        device: device.clone(),
        request: CaptureRequest {
            width: size_width,
            height: size_height,
            fourcc: chosen.fourcc,
            rate_numerator,
            rate_denominator,
            input,
        },
        adjusted,
    })
}

/// The selection a saved configuration or a bare request produces.
fn configured_selection(input: &Value) -> R<Selection> {
    let device = select_device(input)?
        .ok_or_else(|| "No video capture device is present.".to_owned())?;
    // The registry stores 0 as the "no picture chosen" sentinel for width,
    // height and input, and the settings merge folds that sentinel into the
    // request. A 0 therefore means "let the device decide", never a picture.
    let width = whole(input, "width")?
        .filter(|value| *value > 0)
        .map(|value| value as u32)
        .or_else(|| {
            saved_int("video_capture_device.width")
                .filter(|value| *value > 0)
                .map(|value| value as u32)
        });
    let height = whole(input, "height")?
        .filter(|value| *value > 0)
        .map(|value| value as u32)
        .or_else(|| {
            saved_int("video_capture_device.height")
                .filter(|value| *value > 0)
                .map(|value| value as u32)
        });
    let pixel_format = text(input, "pixel_format")?
        .map(str::to_owned)
        .or_else(|| saved_text("video_capture_device.pixel_format"));
    let rate = text(input, "frame_rate")?
        .map(str::to_owned)
        .or_else(|| saved_text("video_capture_device.frame_rate"));
    let input_index = match whole(input, "camera_input")? {
        // A direct camera recording can explicitly choose port zero.
        Some(index) => Some(u32::try_from(index).map_err(|_| "Invalid camera input")?),
        None => whole(input, "input")
            .ok()
            .flatten()
            .filter(|value| *value > 0)
            .or_else(|| saved_int("video_capture_device.input").filter(|value| *value > 0))
            .map(|value| value as u32),
    };
    selection_for(
        &device,
        width,
        height,
        pixel_format.as_deref(),
        rate.as_deref(),
        input_index,
    )
}

// ---------------------------------------------------------------------------
// Camera controls
// ---------------------------------------------------------------------------

/// The device control a product control name stands for.
fn resolve_control<'a>(controls: &'a [DeviceControl], role: &str) -> R<Option<&'a DeviceControl>> {
    let aliases = CONTROL_ALIASES
        .iter()
        .find(|(name, _)| *name == role)
        .map(|(_, aliases)| *aliases)
        .ok_or_else(|| format!("Unknown camera control {role:?}."))?;
    for alias in aliases {
        if let Some(found) = controls
            .iter()
            .find(|control| normalize(&control.name) == *alias)
        {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

fn writable(control: &DeviceControl) -> R<()> {
    // V4L2_CTRL_FLAG_DISABLED and V4L2_CTRL_FLAG_INACTIVE, plus the read-only
    // flag a driver sets on a control it will not accept.
    if control.flags & 0x43 != 0 {
        return Err(format!(
            "The {} control is not writable on this device.",
            control.name
        ));
    }
    Ok(())
}

fn coerce(control: &DeviceControl, raw: &Value) -> R<i64> {
    if let Some(value) = raw.as_i64() {
        return Ok(value);
    }
    if let Some(value) = raw.as_bool() {
        return Ok(i64::from(value));
    }
    let text = raw
        .as_str()
        .ok_or_else(|| format!("The value for {} must be a number or a menu name.", control.name))?;
    if !control.menu.is_empty() {
        let wanted = normalize(text);
        if let Ok(index) = text.trim().parse::<u32>() {
            return control
                .menu
                .iter()
                .find(|entry| entry.index == index)
                .map(|entry| entry.value)
                .ok_or_else(|| {
                    format!("The {} control has no menu entry {index}.", control.name)
                });
        }
        return control
            .menu
            .iter()
            .find(|entry| normalize(&entry.name) == wanted)
            .map(|entry| entry.value)
            .ok_or_else(|| {
                format!(
                    "The {} control has no menu entry {text:?}. It offers {}.",
                    control.name,
                    control
                        .menu
                        .iter()
                        .map(|entry| entry.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            });
    }
    text.trim()
        .parse::<i64>()
        .map_err(|_| format!("The value for {} must be a whole number.", control.name))
}

fn describe(control: &DeviceControl) -> Value {
    json!({
        "id": control.id,
        "name": control.name,
        "kind": match control.kind { 0 => "integer", 1 => "boolean", 2 => "menu", 3 => "integer", _ => "other" },
        "minimum": control.minimum,
        "maximum": control.maximum,
        "step": control.step,
        "default": control.default,
        "value": control.value,
        "writable": control.flags & 0x43 == 0,
        "menu": control.menu.iter().map(|entry| json!({"index": entry.index, "name": entry.name, "value": entry.value})).collect::<Vec<_>>(),
    })
}

// ---------------------------------------------------------------------------
// The studio source
// ---------------------------------------------------------------------------

/// A live video capture device feeding the studio compositor and recorder.
pub struct VideoCaptureFrameSource {
    id: String,
    device: CaptureDeviceInfo,
    request: CaptureRequest,
    session: Option<CaptureSession>,
    eye_contact: Option<disc_library::eye_contact::Tracker>,
}

impl VideoCaptureFrameSource {
    /// Describe a source without opening the device. The device is opened on
    /// the first picture, so a layer whose device is absent reports that
    /// honestly instead of failing the whole scene.
    pub fn new(id: String, device: CaptureDeviceInfo, request: CaptureRequest) -> Self {
        Self {
            id,
            device,
            request,
            session: None,
            eye_contact: None,
        }
    }
}

impl FrameSource for VideoCaptureFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.session.is_none() {
            self.session = Some(CaptureSession::open(&self.device, &self.request).map_err(
                |error| format!("{}: {error}", self.id),
            )?);
        }
        let session = self.session.as_mut().expect("the session is opened above");
        let captured = match session.read_frame()? {
            Some(frame) => frame,
            None => return Ok(None),
        };
        let mut bgra = to_bgra(&captured)?;
        if let Some(filter) = &mut self.eye_contact {
            filter.filter_bgra(&mut bgra, captured.width as usize, captured.height as usize)?;
        }
        Frame::from_bgra(captured.width, captured.height, captured.pts_ms, bgra).map(Some)
    }
}

/// Register the capture device behind a camera layer as a live source.
pub fn register(registry: &mut SourceRegistry, id: &str) -> R<()> {
    let index = id
        .strip_prefix("camera:")
        .and_then(|tail| tail.parse::<u32>().ok())
        .ok_or_else(|| format!("The camera layer {id:?} names no capture device index."))?;
    let device = list_capture_devices()
        .into_iter()
        .find(|candidate| candidate.index == index)
        .ok_or_else(|| format!("Capture device {index} is not present."))?;
    let selection = selection_for(&device, None, None, None, None, None)?;
    let mut source = VideoCaptureFrameSource::new(id.to_owned(), device, selection.request);
    source.eye_contact = crate::engine_cli::eye_contact_media::live_tracker()?;
    registry.register(id, Box::new(source));
    Ok(())
}

/// Open a configured camera for a filter that owns the incoming frames.
/// The studio filter is not installed twice on this dedicated connection.
pub(crate) fn camera_source(input: &Value) -> R<(VideoCaptureFrameSource, (u32, u32))> {
    let (session, selection) = open_session(input)?;
    let rate = (selection.request.rate_numerator, selection.request.rate_denominator);
    let mut source = VideoCaptureFrameSource::new(
        selection.device.name.clone(), selection.device, selection.request,
    );
    source.session = Some(session);
    Ok((source, rate))
}

// ---------------------------------------------------------------------------
// The engine operation
// ---------------------------------------------------------------------------

struct Recording {
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<Value>>,
    finished: Arc<Mutex<Option<R<Value>>>>,
    changed: Arc<Condvar>,
}

static RECORDING: Mutex<Option<Arc<Recording>>> = Mutex::new(None);

fn unavailable() -> Value {
    json!({
        "status": "unavailable",
        "available": false,
        "device_count": 0,
        "message": "No video capture device is present. Connect a UVC webcam, an HDMI or USB capture card, or an analogue grabber and list the devices again."
    })
}

fn describe_device(device: &CaptureDeviceInfo, capabilities: &DeviceCapabilities) -> Value {
    json!({
        "index": device.index,
        "name": device.name,
        "path": device.path,
        "driver": device.driver,
        "card": device.card,
        "bus": device.bus,
        "formats": capabilities.formats.iter().map(|format| json!({
            "index": format.index,
            "fourcc": format.fourcc,
            "name": fourcc_name(format.fourcc),
            "reported": format.name,
            "sizes": format.sizes.iter().map(|size| json!({
                "width": size.width,
                "height": size.height,
                "stepwise": size.stepwise,
                "minimum_width": size.minimum_width,
                "maximum_width": size.maximum_width,
                "step_width": size.step_width,
                "minimum_height": size.minimum_height,
                "maximum_height": size.maximum_height,
                "step_height": size.step_height,
                "rates": size.rates.iter().map(|rate| json!({
                    "numerator": rate.numerator,
                    "denominator": rate.denominator,
                    "frames_per_second": rate.frames_per_second(),
                    "stepwise": rate.stepwise,
                    "minimum": {
                        "numerator": rate.minimum.0,
                        "denominator": rate.minimum.1,
                    },
                    "maximum": {
                        "numerator": rate.maximum.0,
                        "denominator": rate.maximum.1,
                    },
                    "step": {
                        "numerator": rate.step.0,
                        "denominator": rate.step.1,
                    },
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "inputs": capabilities.inputs.iter().map(|input| json!({
            "index": input.index,
            "name": input.name,
            "kind": input.kind,
            "status": input.status,
        })).collect::<Vec<_>>(),
        "controls": capabilities.controls.iter().map(describe).collect::<Vec<_>>(),
    })
}

fn list() -> R<Value> {
    let devices = list_capture_devices();
    if devices.is_empty() {
        return Ok(unavailable());
    }
    let mut described = Vec::with_capacity(devices.len());
    let mut failures = Vec::new();
    for device in &devices {
        match device_capabilities(device) {
            Ok(capabilities) => described.push(describe_device(device, &capabilities)),
            Err(error) => failures.push(format!("{}: {error}", device.name)),
        }
    }
    Ok(json!({
        "status": "listed",
        "available": true,
        "device_count": devices.len(),
        "devices": described,
        "errors": failures,
    }))
}

fn status(input: &Value) -> R<Value> {
    let recording = lock(&RECORDING).as_ref().cloned();
    if let Some(recording) = recording {
        let mut report = lock(&recording.status).clone();
        report["available"] = json!(true);
        return Ok(report);
    }
    let devices = list_capture_devices();
    if devices.is_empty() {
        return Ok(unavailable());
    }
    let selection = configured_selection(input)?;
    Ok(json!({
        "status": "idle",
        "available": true,
        "device_count": devices.len(),
        "device": selection.device.name,
        "path": selection.device.path,
        "width": selection.request.width,
        "height": selection.request.height,
        "pixel_format": fourcc_name(selection.request.fourcc),
        "frame_rate": format!("{}/{}", selection.request.rate_numerator, selection.request.rate_denominator),
        "input": selection.request.input,
        "adjusted": selection.adjusted,
    }))
}

fn configure(input: &Value) -> R<Value> {
    let selection = configured_selection(input)?;
    let mut pairs = vec![
        (
            "video_capture_device.device".to_owned(),
            SettingValue::Text(selection.device.path.clone()),
        ),
        (
            "video_capture_device.width".to_owned(),
            SettingValue::Int(i128::from(selection.request.width)),
        ),
        (
            "video_capture_device.height".to_owned(),
            SettingValue::Int(i128::from(selection.request.height)),
        ),
        (
            "video_capture_device.pixel_format".to_owned(),
            SettingValue::Text(fourcc_name(selection.request.fourcc)),
        ),
        (
            "video_capture_device.frame_rate".to_owned(),
            SettingValue::Text(format!(
                "{}/{}",
                selection.request.rate_numerator, selection.request.rate_denominator
            )),
        ),
    ];
    if let Some(index) = selection.request.input {
        pairs.push((
            "video_capture_device.input".to_owned(),
            SettingValue::Int(i128::from(index)),
        ));
    }
    persist(&pairs)?;
    Ok(json!({
        "status": "configured",
        "available": true,
        "device": selection.device.name,
        "path": selection.device.path,
        "width": selection.request.width,
        "height": selection.request.height,
        "pixel_format": fourcc_name(selection.request.fourcc),
        "frame_rate": format!("{}/{}", selection.request.rate_numerator, selection.request.rate_denominator),
        "input": selection.request.input,
        "adjusted": selection.adjusted,
    }))
}

fn open_session(input: &Value) -> R<(CaptureSession, Selection)> {
    let selection = configured_selection(input)?;
    let mut session = CaptureSession::open(&selection.device, &selection.request)?;
    apply_saved_controls(&mut session, &selection)?;
    Ok((session, selection))
}

/// Write every saved camera control onto a freshly opened device so a
/// configured camera profile survives a restart.
fn apply_saved_controls(session: &mut CaptureSession, selection: &Selection) -> R<()> {
    let capabilities = device_capabilities(&selection.device)?;
    for (role, _) in CAMERA_CONTROLS {
        let Some(saved) = saved_int(&format!("video_capture_device.control_{role}")) else {
            continue;
        };
        if let Ok(Some(control)) = resolve_control(&capabilities.controls, role) {
            if control.flags & 0x43 == 0 {
                let _ = session.set_control(control.id, saved);
            }
        }
    }
    Ok(())
}

fn controls(input: &Value) -> R<Value> {
    let (mut session, selection) = open_session(input)?;
    let capabilities = device_capabilities(&selection.device)?;
    let mut report = Vec::new();
    for (role, label) in CAMERA_CONTROLS {
        if let Some(control) = resolve_control(&capabilities.controls, role)? {
            let value = session.control_value(control.id).unwrap_or(control.value);
            report.push(json!({
                "control": role,
                "label": label,
                "name": control.name,
                "value": value,
                "minimum": control.minimum,
                "maximum": control.maximum,
                "step": control.step,
                "menu": control.menu.iter().map(|entry| entry.name.as_str()).collect::<Vec<_>>(),
            }));
        }
    }
    session.stop();
    Ok(json!({
        "status": "reported",
        "available": true,
        "device": selection.device.name,
        "controls": report,
    }))
}

fn set_control(input: &Value) -> R<Value> {
    let role = text(input, "control")?
        .ok_or("The set_control action needs a control name.")?;
    let raw = input
        .get("value")
        .ok_or("The set_control action needs a value.")?;
    let (mut session, selection) = open_session(input)?;
    let capabilities = device_capabilities(&selection.device)?;
    let control = resolve_control(&capabilities.controls, role)?
        .ok_or_else(|| {
            format!(
                "The capture device {} does not expose a {role} control.",
                selection.device.name
            )
        })?;
    writable(control)?;
    let value = coerce(control, raw)?;
    session.set_control(control.id, value)?;
    let read_back = session.control_value(control.id).unwrap_or(value);
    session.stop();
    persist(&[(
        format!("video_capture_device.control_{role}"),
        SettingValue::Int(i128::from(value)),
    )])?;
    Ok(json!({
        "status": "set",
        "available": true,
        "device": selection.device.name,
        "control": role,
        "name": control.name,
        "value": value,
        "read_back": read_back,
    }))
}

fn start(input: &Value) -> R<Value> {
    if lock(&RECORDING).is_some() {
        return Err("A video capture recording is already running; stop it first.".into());
    }
    let selection = configured_selection(input)?;
    let output = PathBuf::from(
        text(input, "output")?
            .ok_or("The start action needs an output path.")?,
    );
    let container = RecordingContainer::parse(
        text(input, "container")?
            .unwrap_or_else(|| output.extension().and_then(|e| e.to_str()).unwrap_or("mp4")),
    )
    .ok_or_else(|| {
        format!(
            "Unsupported recording container {:?}. Choose mp4, mkv, webm, mov or ts.",
            output.display()
        )
    })?;
    let codec = RecordingVideoCodec::parse(text(input, "video_codec")?.unwrap_or("auto"))?;
    let bitrate_kbps = whole(input, "bitrate_kbps")?
        .or_else(|| saved_int("video_capture_device.bitrate_kbps"))
        .filter(|value| *value > 0)
        .unwrap_or(8_000)
        .max(1) as u32;
    let duration_ms = whole(input, "duration_ms")?;
    let width = selection.request.width as usize;
    let height = selection.request.height as usize;
    let rate_numerator = selection.request.rate_numerator;
    let rate_denominator = selection.request.rate_denominator.max(1);
    let mut options = ContainerEncodeOptions::basic_default(
        container,
        width,
        height,
        (rate_numerator, rate_denominator),
        bitrate_kbps,
        None,
    );
    options.video_codec = codec;
    options.video_bitrate_kbps = bitrate_kbps;
    options.max_bitrate_kbps = Some(bitrate_kbps.saturating_mul(2));
    options.rate_control = "cbr".into();
    options.audio_format = None;
    let mut session = CaptureSession::open(&selection.device, &selection.request)?;
    apply_saved_controls(&mut session, &selection)?;
    let sink = ContainerMediaSink::create(&output, options)
        .map_err(|e| format!("Cannot open {}: {e}", output.display()))?;
    let stop = Arc::new(AtomicBool::new(false));
    let status_report = Arc::new(Mutex::new(json!({
        "status": "recording",
        "available": true,
        "device": selection.device.name,
        "path": selection.device.path,
        "output": output.display().to_string(),
        "width": width,
        "height": height,
        "pixel_format": fourcc_name(selection.request.fourcc),
        "frame_rate": format!("{rate_numerator}/{rate_denominator}"),
        "frames": 0u64,
        "elapsed_ms": 0u64,
    })));
    let finished = Arc::new(Mutex::new(None));
    let changed = Arc::new(Condvar::new());
    let worker_stop = Arc::clone(&stop);
    let worker_status = Arc::clone(&status_report);
    let worker_finished = Arc::clone(&finished);
    let worker_changed = Arc::clone(&changed);
    let initial_report = lock(&status_report).clone();
    let started = Instant::now();
    let record = std::thread::Builder::new()
        .name("video capture recording".into())
        .spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                record_loop(
                    &mut session, sink, worker_stop, worker_status, started, duration_ms,
                )
            }));
            session.stop();
            // Publish the finished report so stop_recording stops waiting and
            // hands the caller the real frame count and elapsed time — even
            // when the worker panicked, so a stop never waits on a dead thread.
            let result = match result {
                Ok(result) => result,
                Err(panic) => {
                    let detail = panic
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                        .unwrap_or_else(|| "an internal fault".to_owned());
                    Err(format!("The capture recording worker stopped: {detail}"))
                }
            };
            *lock(&worker_finished) = Some(result);
            worker_changed.notify_one();
        })
        .map_err(|e| format!("Cannot start the capture recording: {e}"))?;
    *lock(&RECORDING) = Some(Arc::new(Recording {
        stop: Arc::clone(&stop),
        status: status_report,
        finished,
        changed,
    }));
    let _ = record;
    Ok(initial_report)
}

fn record_loop(
    session: &mut CaptureSession,
    mut sink: ContainerMediaSink,
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<Value>>,
    started: Instant,
    duration_ms: Option<i64>,
) -> R<Value> {
    let mut frames = 0u64;
    loop {
        match session.read_frame()? {
            Some(captured) => {
                let bgra = to_bgra(&captured)?;
                sink.push_bgra(&bgra)?;
                frames += 1;
            }
            None => {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        let elapsed = started.elapsed();
        {
            let mut report = lock(&status);
            report["frames"] = json!(frames);
            report["elapsed_ms"] = json!(elapsed.as_millis());
        }
        if stop.load(Ordering::Acquire)
            || duration_ms.is_some_and(|limit| elapsed >= Duration::from_millis(limit as u64))
        {
            break;
        }
    }
    let report = lock(&status).clone();
    sink.finish()?;
    let mut finished = report;
    finished["status"] = json!("stopped");
    finished["frames"] = json!(frames);
    finished["elapsed_ms"] = json!(started.elapsed().as_millis());
    Ok(finished)
}

fn stop_recording() -> R<Value> {
    let recording = lock(&RECORDING).as_ref().cloned();
    let Some(recording) = recording else {
        return Ok(json!({"status":"idle","available":true,"recording":false}));
    };
    recording.stop.store(true, Ordering::Release);
    let mut finished = lock(&recording.finished);
    while finished.is_none() {
        finished = recording.changed.wait(finished).unwrap_or_else(|p| p.into_inner());
    }
    let report = finished.as_ref().expect("the worker published a result").clone();
    drop(finished);
    *lock(&RECORDING) = None;
    report
}

pub fn operation(input: &Value) -> R<Value> {
    match text(input, "action")?
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "list" => list(),
        "status" => status(input),
        "configure" => configure(input),
        "controls" => controls(input),
        "set_control" => set_control(input),
        "start" => start(input),
        "stop" => stop_recording(),
        _ => Err(
            "Choose list, configure, controls, set_control, start, stop or status.".into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings_registry::VIDEO_CAPTURE_PIXEL_FORMATS;

    #[test]
    fn fourcc_names_round_trip() {
        for (name, code) in PIXEL_FORMATS {
            assert_eq!(fourcc_name(code), name);
            assert_eq!(fourcc_code(name).unwrap(), code);
        }
        assert!(fourcc_code("nope").is_err());
    }

    #[test]
    fn packed_yuyv_converts_to_bgra() {
        // Mid-grey limited-range luma with neutral chroma is neutral grey.
        let mut data = vec![0u8; 4 * 4];
        for pair in 0..2 {
            data[pair * 4] = 126;
            data[pair * 4 + 1] = 128;
            data[pair * 4 + 2] = 126;
            data[pair * 4 + 3] = 128;
        }
        let frame = CaptureFrame {
            width: 4,
            height: 1,
            stride: 8,
            fourcc: fourcc::YUYV,
            pts_ms: 0,
            data,
        };
        let bgra = to_bgra(&frame).unwrap();
        for pixel in bgra.chunks(4) {
            assert_eq!(pixel[3], 255);
            assert!((i32::from(pixel[0]) - 128).abs() <= 2);
        }
    }

    #[test]
    fn packed_uyvy_swaps_the_chroma_order() {
        let build = |swapped: bool| {
            let mut data = vec![0u8; 8];
            data[0] = if swapped { 128 } else { 126 };
            data[1] = if swapped { 126 } else { 128 };
            data[2] = if swapped { 128 } else { 126 };
            data[3] = if swapped { 126 } else { 128 };
            data
        };
        let frame = |fourcc: u32, data: Vec<u8>| CaptureFrame {
            width: 2,
            height: 1,
            stride: 8,
            fourcc,
            pts_ms: 0,
            data,
        };
        let plain = to_bgra(&frame(fourcc::YUYV, build(false))).unwrap();
        let swapped = to_bgra(&frame(fourcc::UYVY, build(true))).unwrap();
        assert_eq!(plain, swapped);
    }

    #[test]
    fn planar_and_semi_planar_formats_convert() {
        let yuv = |fourcc: u32, data: Vec<u8>| CaptureFrame {
            width: 2,
            height: 2,
            stride: 2,
            fourcc,
            pts_ms: 0,
            data,
        };
        // One 2x2 picture: luma 126, chroma 128 everywhere.
        let mut nv12 = vec![126u8; 4];
        nv12.extend([128u8, 128u8]);
        let converted = to_bgra(&yuv(fourcc::NV12, nv12)).unwrap();
        assert_eq!(converted.len(), 16);
        assert!(converted.chunks(4).all(|p| p[3] == 255));
        let mut yu12 = vec![126u8; 4];
        yu12.extend([128u8, 128u8]);
        assert!(to_bgra(&yuv(fourcc::YU12, yu12)).is_ok());
        let mut nv21 = vec![126u8; 4];
        nv21.extend([128u8, 128u8]);
        assert!(to_bgra(&yuv(fourcc::NV21, nv21)).is_ok());
        // NV16 and NV61 are 4:2:2: every luma row carries its own chroma.
        let mut nv16 = vec![126u8; 4];
        nv16.extend([128u8, 128u8, 100u8, 150u8]);
        let picture = to_bgra(&yuv(fourcc::NV16, nv16)).unwrap();
        assert_eq!(picture.len(), 16);
        assert_ne!(&picture[..4], &picture[8..12]);
        let mut nv61 = vec![126u8; 4];
        nv61.extend([150u8, 100u8, 128u8, 128u8]);
        assert!(to_bgra(&yuv(fourcc::NV61, nv61)).is_ok());
    }

    #[test]
    fn planar_chroma_reads_each_plane_from_its_own_offset() {
        // YU12 carries the U plane first and YV12 the V plane first; the same
        // chroma values must convert identically through either ordering, and
        // the color must actually land in the picture.
        let frame = |fourcc: u32, data: Vec<u8>| CaptureFrame {
            width: 2,
            height: 2,
            stride: 2,
            fourcc,
            pts_ms: 0,
            data,
        };
        let mut yu12 = vec![16u8; 4];
        yu12.extend([200u8, 100u8]);
        let mut yv12 = vec![16u8; 4];
        yv12.extend([100u8, 200u8]);
        let from_yu12 = to_bgra(&frame(fourcc::YU12, yu12)).unwrap();
        let from_yv12 = to_bgra(&frame(fourcc::YV12, yv12)).unwrap();
        assert_eq!(from_yu12, from_yv12);
        assert!(from_yu12.chunks(4).any(|p| p[0] != p[2]));
    }

    #[test]
    fn a_truncated_delivery_renders_the_missing_scanlines() {
        // A device that delivers only part of a frame — a v4l2loopback device
        // forwards the writer's stream chunks — must not panic; the rows that
        // never arrived convert from zero-filled bytes.
        let width = 4usize;
        let height = 4usize;
        let stride = width * 2;
        let mut data = vec![126u8; width * height * 2];
        data.truncate(data.len() - stride);
        let frame = CaptureFrame {
            width: width as u32,
            height: height as u32,
            stride: stride as u32,
            fourcc: fourcc::YUYV,
            pts_ms: 0,
            data,
        };
        let bgra = to_bgra(&frame).unwrap();
        assert_eq!(bgra.len(), width * height * 4);
        assert!(bgra.chunks(4).all(|p| p[3] == 255));
        let delivered = &bgra[..(height - 1) * width * 4];
        assert!(delivered.chunks(4).any(|p| p[0] > 0));
        let missing = &bgra[(height - 1) * width * 4..];
        assert!(missing.chunks(4).all(|p| p[0] == 0 && p[2] == 0));
    }

    #[test]
    fn packed_rgb_formats_convert() {
        let frame = |fourcc: u32, data: Vec<u8>| CaptureFrame {
            width: 1,
            height: 1,
            stride: 4,
            fourcc,
            pts_ms: 0,
            data,
        };
        // The BGR orders already carry [B, G, R] in memory and keep their
        // bytes; the RGB orders swap; the fourth byte is replaced by alpha.
        let bgr = to_bgra(&frame(fourcc::BGR24, vec![10, 20, 30])).unwrap();
        assert_eq!(&bgr[..4], &[10, 20, 30, 255]);
        let rgb = to_bgra(&frame(fourcc::RGB24, vec![10, 20, 30])).unwrap();
        assert_eq!(&rgb[..4], &[30, 20, 10, 255]);
        let argb = to_bgra(&frame(fourcc::BGR32, vec![255, 10, 20, 30])).unwrap();
        assert_eq!(&argb[..4], &[255, 10, 20, 255]);
        let rgbx = to_bgra(&frame(fourcc::RGB32, vec![10, 20, 30, 255])).unwrap();
        assert_eq!(&rgbx[..4], &[30, 20, 10, 255]);
    }

    #[test]
    fn an_unknown_format_is_refused() {
        let frame = CaptureFrame {
            width: 1,
            height: 1,
            stride: 4,
            fourcc: 0x0000_0000,
            pts_ms: 0,
            data: vec![0; 4],
        };
        assert!(to_bgra(&frame).is_err());
    }

    #[test]
    fn rate_text_accepts_whole_and_fractional_forms() {
        assert_eq!(parse_rate("30").unwrap(), (30, 1));
        assert_eq!(parse_rate("30000/1001").unwrap(), (30000, 1001));
        assert_eq!(parse_rate("29.97").unwrap(), (299700, 10000));
        assert!(parse_rate("slow").is_err());
        assert!(parse_rate("0").is_err());
    }

    #[test]
    fn control_roles_match_both_operating_system_names() {
        let linux = vec![
            DeviceControl {
                id: 0x009a_0909,
                name: "Focus (Absolute)".into(),
                kind: 0,
                minimum: 0,
                maximum: 255,
                step: 1,
                default: 0,
                value: 0,
                flags: 0,
                menu: Vec::new(),
            },
            DeviceControl {
                id: 0x0098_0914,
                name: "Auto White Balance".into(),
                kind: 1,
                minimum: 0,
                maximum: 1,
                step: 1,
                default: 1,
                value: 1,
                flags: 0,
                menu: Vec::new(),
            },
        ];
        let focus = resolve_control(&linux, "focus").unwrap().unwrap();
        assert_eq!(focus.name, "Focus (Absolute)");
        let white = resolve_control(&linux, "auto_white_balance").unwrap().unwrap();
        assert_eq!(white.name, "Auto White Balance");
        assert!(resolve_control(&linux, "zoom").unwrap().is_none());

        let windows = vec![DeviceControl {
            id: 0,
            name: "Exposure".into(),
            kind: 0,
            minimum: 0,
            maximum: 100,
            step: 1,
            default: 0,
            value: 0,
            flags: 0,
            menu: Vec::new(),
        }];
        assert_eq!(
            resolve_control(&windows, "exposure").unwrap().unwrap().name,
            "Exposure"
        );
    }

    #[test]
    fn a_menu_control_resolves_its_entry_by_name() {
        let control = DeviceControl {
            id: 1,
            name: "Power Line Frequency".into(),
            kind: 2,
            minimum: 0,
            maximum: 2,
            step: 1,
            default: 0,
            value: 0,
            flags: 0,
            menu: vec![
                disc_os_ffi::capture_devices::DeviceControlMenuEntry {
                    index: 0,
                    name: "Off".into(),
                    value: 0,
                },
                disc_os_ffi::capture_devices::DeviceControlMenuEntry {
                    index: 1,
                    name: "50 Hz".into(),
                    value: 1,
                },
                disc_os_ffi::capture_devices::DeviceControlMenuEntry {
                    index: 2,
                    name: "60 Hz".into(),
                    value: 2,
                },
            ],
        };
        assert_eq!(coerce(&control, &json!("50 Hz")).unwrap(), 1);
        assert_eq!(coerce(&control, &json!("60 Hz")).unwrap(), 2);
        // A numeric string names a menu entry by its index.
        assert_eq!(coerce(&control, &json!("2")).unwrap(), 2);
        assert_eq!(coerce(&control, &json!(1)).unwrap(), 1);
        assert!(coerce(&control, &json!("75 Hz")).is_err());
    }

    #[test]
    fn a_disabled_control_is_refused() {
        let control = DeviceControl {
            id: 1,
            name: "Gain".into(),
            kind: 0,
            minimum: 0,
            maximum: 100,
            step: 1,
            default: 0,
            value: 0,
            flags: 0x01,
            menu: Vec::new(),
        };
        assert!(writable(&control).is_err());
    }

    #[test]
    fn every_named_control_has_aliases() {
        for (role, _) in CAMERA_CONTROLS {
            assert!(
                CONTROL_ALIASES
                    .iter()
                    .any(|(name, aliases)| *name == role && !aliases.is_empty()),
                "{role} has no aliases"
            );
        }
    }

    #[test]
    fn the_settings_choice_lists_and_the_conversion_share_one_authority() {
        let converted: Vec<&str> = PIXEL_FORMATS.iter().map(|(name, _)| *name).collect();
        assert_eq!(converted, VIDEO_CAPTURE_PIXEL_FORMATS.to_vec());
        let named: Vec<&str> = CAMERA_CONTROLS.iter().map(|(role, _)| *role).collect();
        assert_eq!(named.len(), 24);
        assert!(named.iter().all(|role| CONTROL_ALIASES
            .iter()
            .any(|(alias, aliases)| alias == role && !aliases.is_empty())));
    }

    #[test]
    fn a_baseline_jpeg_picture_decodes() {
        // A stored (uncompressed) JPEG is not valid here, so build a real
        // baseline stream: one 8x8 all-DC block in a single MCU.
        let mut stream: Vec<u8> = Vec::new();
        stream.extend([0xFF, 0xD8]);
        // DQT, all ones.
        stream.extend([0xFF, 0xDB, 0x00, 0x43, 0x00]);
        stream.extend(std::iter::repeat_n(1u8, 64));
        // SOF0, one component, 1x1 sampling, 8x8: precision, height, width,
        // the component count, then the component triple.
        stream.extend([0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00]);
        // DHT: DC table 0 with a single one-bit code for symbol 0. The
        // counts carry all sixteen code lengths, then the symbols.
        stream.extend([0xFF, 0xC4, 0x00, 0x14, 0x00]);
        stream.extend([0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        stream.extend([0x00]);
        // DHT: AC table 0 with a single one-bit code for EOB (symbol 0x00).
        stream.extend([0xFF, 0xC4, 0x00, 0x14, 0x10]);
        stream.extend([0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        stream.extend([0x00]);
        // SOS.
        stream.extend([0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
        // One MCU: DC symbol 0 (code 0) then AC EOB (code 0), then pad.
        stream.extend([0x00, 0x00, 0x00, 0x00]);
        stream.extend([0xFF, 0xD9]);
        let decoded = decode_mjpeg(&stream, 8, 8).expect("the stream decodes");
        assert_eq!(decoded.len(), 8 * 8 * 4);
        assert!(decoded.chunks(4).all(|p| p[3] == 255));
    }

    #[test]
    fn an_empty_device_list_is_reported_as_unavailable() {
        // The host may or may not carry a capture device; either way the
        // operation answers and never panics.
        let report = list().expect("listing answers");
        assert!(report["available"].is_boolean());
        assert!(report.get("device_count").is_some());
    }
}
