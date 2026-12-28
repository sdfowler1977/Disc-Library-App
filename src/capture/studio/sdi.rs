//! SDI timecode and key/fill: the vendor-neutral core over every SDI
//! interface the operating system reports.
//!
//! Every driver exposes the same SDI surface - the OS FFI's [`SdiDevice`]
//! describes timecode input/output and key/fill capabilities - so the maths
//! below is vendor-free: SMPTE 12M timecode labels, drop-frame and
//! non-drop-frame frame counts, the LTC word, and the key/fill matte
//! composite. The FFI probes hardware; this module decides what the engine
//! does with it.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

use disc_os_ffi::capture_devices::{
    probe_sdi_devices, probe_sdi_endpoints, SdiDevice, SdiEndpoint,
};
use serde_json::{json, Value};

pub use disc_library::sdi_config::{
    SdiAudioChannelSelection, SdiDropFrameMode, SdiInputFormat, SdiKeyFillMode, SdiTimecodeSource,
};

use super::super::analysis::AudioChunk;
use super::super::config::{EngineSettings, StudioSettings};
use super::super::frame::{luma, Frame, R};
use super::scene::{Layer, SceneSet, SourceSpec};
use super::sources::{ColorSource, FrameSource, SourceKind};
use super::StudioSession;

/// A SMPTE 12M timecode label: hours, minutes, seconds, frames and the
/// drop-frame flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timecode {
    pub hours: u8,
    pub minutes: u8,
    pub seconds: u8,
    pub frames: u8,
    pub drop_frame: bool,
}

impl Timecode {
    /// The zero label of one kind.
    pub fn zero(drop_frame: bool) -> Self {
        Self {
            hours: 0,
            minutes: 0,
            seconds: 0,
            frames: 0,
            drop_frame,
        }
    }

    /// Dropped frame numbers per minute: 2 for the 30 fps family, 4 for 60.
    /// Drop-frame timecode only exists for the 29.97/59.94 family.
    pub fn drops_per_minute(fps: u32) -> R<u32> {
        if fps < 30 || fps > 60 {
            return Err(format!("Drop-frame timecode needs 30 to 60 fps, got {fps}"));
        }
        Ok((fps / 15).max(2))
    }

    /// Refuse labels the encoder cannot carry.
    pub fn validate(&self, fps: u32) -> R<()> {
        if self.minutes > 59 || self.seconds > 59 {
            return Err(format!(
                "The timecode {:02}:{:02}:{:02} holds an impossible field",
                self.hours, self.minutes, self.seconds
            ));
        }
        if u32::from(self.frames) >= fps {
            return Err(format!(
                "The timecode frame count {} exceeds {fps} fps",
                self.frames
            ));
        }
        if self.drop_frame {
            Timecode::drops_per_minute(fps)?;
        }
        Ok(())
    }

    /// The real frame count this label stands on, at `fps`.
    pub fn to_frames(&self, fps: u32) -> R<i64> {
        self.validate(fps)?;
        let fps = fps as i64;
        if !self.drop_frame {
            return Ok((((self.hours as i64 * 60 + self.minutes as i64) * 60 + self.seconds as i64) * fps)
                + self.frames as i64);
        }
        let fpm = 60 * fps;
        // `fps` is now i64; validation above pinned it to the 30..=60 family,
        // so the cast back is lossless.
        let drops = Timecode::drops_per_minute(fps as u32)? as i64;
        let total_minutes = self.hours as i64 * 60 + self.minutes as i64;
        let group = total_minutes / 10;
        let minute_in_group = total_minutes % 10;
        // Every tenth minute carries the full 1800-frame count; the other
        // nine in its group lose `drops` frames to the label skip.
        let group_frames = fpm + 9 * (fpm - drops);
        let mut start = group * group_frames;
        if minute_in_group > 0 {
            start += fpm + (minute_in_group - 1) * (fpm - drops);
        }
        let label_index = fps * self.seconds as i64 + self.frames as i64;
        let skip = if minute_in_group > 0 { drops } else { 0 };
        Ok(start + label_index - skip)
    }

    /// The label `frames` real frames stand on, at `fps`.
    pub fn from_frames(frames: i64, fps: u32, drop_frame: bool) -> R<Self> {
        if frames < 0 {
            return Err(format!("Timecode frames cannot be negative: {frames}"));
        }
        if !(30..=60).contains(&fps) && drop_frame {
            Timecode::drops_per_minute(fps)?;
        }
        let fps = fps as i64;
        if !drop_frame {
            let hour_frames = 3_600 * fps;
            let hours = frames / hour_frames;
            let rest = frames % hour_frames;
            let minutes = rest / (60 * fps);
            let rest = rest % (60 * fps);
            return Ok(Self {
                hours: hours as u8,
                minutes: minutes as u8,
                seconds: (rest / fps) as u8,
                frames: (rest % fps) as u8,
                drop_frame: false,
            });
        }
        let fpm = 60 * fps;
        // `fps` is now i64; validation above pinned it to the 30..=60 family,
        // so the cast back is lossless.
        let drops = Timecode::drops_per_minute(fps as u32)? as i64;
        let group_frames = fpm + 9 * (fpm - drops);
        let group = frames / group_frames;
        let mut rest = frames % group_frames;
        let mut minute_in_group = 0i64;
        if rest >= fpm {
            rest -= fpm;
            minute_in_group = 1 + rest / (fpm - drops);
            rest %= fpm - drops;
        }
        // The first `drops` frame numbers of a skipping minute never appear
        // on the label, so the label index runs ahead of the real count.
        let label_index = if minute_in_group > 0 { rest + drops } else { rest };
        let total_minutes = group * 10 + minute_in_group;
        Ok(Self {
            hours: (total_minutes / 60) as u8,
            minutes: (total_minutes % 60) as u8,
            seconds: (label_index / fps) as u8,
            frames: (label_index % fps) as u8,
            drop_frame: true,
        })
    }

    /// The human-readable label: semicolon for drop-frame, dot for the rest,
    /// exactly as broadcast monitors draw it.
    pub fn format(&self) -> String {
        format!(
            "{:02}:{:02}:{:02}{}{:02}",
            self.hours,
            self.minutes,
            self.seconds,
            if self.drop_frame { ';' } else { '.' },
            self.frames
        )
    }

    /// The LTC word: ten bytes carrying the label. Bytes 0-7 are the BCD
    /// tens/units of frames, seconds, minutes and hours; byte 8 carries the
    /// drop-frame flag in bit 0; byte 9 is an opaque user-data byte that
    /// round-trips untouched.
    pub fn to_ltc(&self) -> R<[u8; 10]> {
        if self.minutes > 59 || self.seconds > 59 {
            return Err(format!(
                "The timecode {:02}:{:02}:{:02} holds an impossible field",
                self.hours, self.minutes, self.seconds
            ));
        }
        let bcd = |value: u8| -> R<u8> {
            let tens = value / 10;
            let units = value % 10;
            if tens > 9 || units > 9 {
                return Err(format!("The timecode field {value} does not fit BCD"));
            }
            Ok(tens * 16 + units)
        };
        let mut word = [0u8; 10];
        word[0] = bcd(self.frames)?;
        word[1] = bcd(self.frames)?;
        word[2] = bcd(self.seconds)?;
        word[3] = bcd(self.seconds)?;
        word[4] = bcd(self.minutes)?;
        word[5] = bcd(self.minutes)?;
        word[6] = bcd(self.hours)?;
        word[7] = bcd(self.hours)?;
        word[8] = u8::from(self.drop_frame);
        Ok(word)
    }

    /// Read an LTC word back. The drop-frame flag comes from the word itself.
    pub fn from_ltc(word: &[u8; 10]) -> R<Self> {
        let bcd = |byte: u8| -> R<u8> {
            let tens = byte >> 4;
            let units = byte & 0x0F;
            if tens > 9 || units > 9 {
                return Err("The LTC word holds a non-BCD digit".into());
            }
            Ok(tens * 10 + units)
        };
        let frames = bcd(word[0])?;
        let seconds = bcd(word[2])?;
        let minutes = bcd(word[4])?;
        let hours = bcd(word[6])?;
        Ok(Self {
            hours,
            minutes,
            seconds,
            frames,
            drop_frame: word[8] & 0x01 != 0,
        })
    }

    /// Parse a broadcast timecode string (`HH:MM:SS;FF` drop-frame or
    /// `HH:MM:SS.FF` / `HH:MM:SS:FF` non-drop-frame).
    pub fn parse(raw: &str) -> R<Self> {
        let trimmed = raw.trim();
        let (drop_frame, head, frame_part) = if let Some((h, f)) = trimmed.rsplit_once(';') {
            (true, h, f)
        } else if let Some((h, f)) = trimmed.rsplit_once('.') {
            (false, h, f)
        } else if let Some((h, f)) = trimmed.rsplit_once(':') {
            (false, h, f)
        } else {
            return Err(format!("Invalid SMPTE timecode '{trimmed}'"));
        };
        let parts: Vec<&str> = head.split(':').collect();
        if parts.len() != 3 {
            return Err(format!("Invalid SMPTE timecode '{trimmed}'"));
        }
        let parse_u8 = |s: &str, field: &str| -> R<u8> {
            s.parse::<u8>()
                .map_err(|_| format!("Invalid timecode {field} '{s}'"))
        };
        let hours = parse_u8(parts[0], "hours")?;
        let minutes = parse_u8(parts[1], "minutes")?;
        let seconds = parse_u8(parts[2], "seconds")?;
        let frames = parse_u8(frame_part, "frames")?;
        if minutes > 59 || seconds > 59 {
            return Err(format!(
                "The timecode {:02}:{:02}:{:02} holds an impossible field",
                hours, minutes, seconds
            ));
        }
        Ok(Self {
            hours,
            minutes,
            seconds,
            frames,
            drop_frame,
        })
    }
}

/// SMPTE RP 188 / ST 12-2 Ancillary Time Code payload type (DBB1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rp188PayloadType {
    Ltc = 0x00,
    Vitc1 = 0x01,
    Vitc2 = 0x02,
}

impl Rp188PayloadType {
    fn from_dbb1(byte: u8) -> R<Self> {
        match byte & 0x7F {
            0x00 => Ok(Self::Ltc),
            0x01 => Ok(Self::Vitc1),
            0x02 => Ok(Self::Vitc2),
            other => Err(format!("Unsupported RP 188 DBB1 payload type 0x{other:02X}")),
        }
    }
}

/// Encode a 16-byte SMPTE RP 188 / ST 12-2 Ancillary Time Code (ATC) packet.
///
/// Layout follows SMPTE ST 12-2 user-data words (`UDW[0..16]`):
/// - `UDW[0..8]` carry the 8 BCD nibbles of frames, seconds, minutes, hours in
///   the high nibble alongside DBB1 distributed across bit 3, plus the
///   drop-frame flag in `UDW[2]` bit 2.
/// - `UDW[8..15]` carry binary user groups / DBB2.
/// - `UDW[15]` holds an XOR checksum over bytes `0..15` for packet integrity.
pub fn encode_rp188_atc(kind: Rp188PayloadType, tc: &Timecode) -> R<[u8; 16]> {
    if tc.minutes > 59 || tc.seconds > 59 || tc.frames > 99 || tc.hours > 99 {
        return Err(format!("Timecode {} cannot be encoded into RP 188 ATC", tc.format()));
    }
    let mut pkt = [0u8; 16];
    let dbb1 = kind as u8;
    let nibbles = [
        tc.frames % 10,
        tc.frames / 10,
        tc.seconds % 10,
        tc.seconds / 10,
        tc.minutes % 10,
        tc.minutes / 10,
        tc.hours % 10,
        tc.hours / 10,
    ];
    for (i, &nib) in nibbles.iter().enumerate() {
        let dbb_bit = ((dbb1 >> i) & 1) << 3;
        pkt[i] = (nib << 4) | dbb_bit;
    }
    if tc.drop_frame {
        pkt[1] |= 0x04;
    }
    pkt[8] = 0x52; // 'R' marker for ATC validity
    pkt[9] = 0x50; // 'P'
    let mut chk = 0u8;
    for &b in &pkt[..15] {
        chk ^= b;
    }
    pkt[15] = chk;
    Ok(pkt)
}

/// Decode a 16-byte SMPTE RP 188 / ST 12-2 Ancillary Time Code (ATC) packet.
pub fn parse_rp188_atc(packet: &[u8]) -> R<(Rp188PayloadType, Timecode)> {
    if packet.len() != 16 {
        return Err(format!(
            "RP 188 ATC packet must be 16 bytes, got {}",
            packet.len()
        ));
    }
    if packet[8] != 0x52 || packet[9] != 0x50 {
        return Err("RP 188 ATC packet header marker missing".into());
    }
    let mut chk = 0u8;
    for &b in &packet[..15] {
        chk ^= b;
    }
    if chk != packet[15] {
        return Err("RP 188 ATC packet checksum mismatch".into());
    }
    let mut dbb1 = 0u8;
    let mut nibs = [0u8; 8];
    for i in 0..8 {
        let n = packet[i] >> 4;
        if n > 9 {
            return Err(format!("RP 188 ATC nibble {i} is not valid BCD ({n})"));
        }
        nibs[i] = n;
        if (packet[i] & 0x08) != 0 {
            dbb1 |= 1 << i;
        }
    }
    let kind = Rp188PayloadType::from_dbb1(dbb1)?;
    let frames = nibs[1] * 10 + nibs[0];
    let seconds = nibs[3] * 10 + nibs[2];
    let minutes = nibs[5] * 10 + nibs[4];
    let hours = nibs[7] * 10 + nibs[6];
    if minutes > 59 || seconds > 59 {
        return Err(format!(
            "RP 188 ATC holds impossible time {:02}:{:02}:{:02}",
            hours, minutes, seconds
        ));
    }
    Ok((
        kind,
        Timecode {
            hours,
            minutes,
            seconds,
            frames,
            drop_frame: (packet[1] & 0x04) != 0,
        },
    ))
}

/// Composite a key/fill pair: the key signal's luma is the matte, the fill
/// signal is the colour. A white key shows the fill, a black key shows
/// black, and the grey band blends linearly - the matte compositing SDI
/// cards use for lower thirds and logos.
pub fn composite_key_fill(key: &Frame, fill: &Frame) -> R<Frame> {
    if key.width != fill.width || key.height != fill.height {
        return Err(format!(
            "The key frame is {}x{} and the fill frame is {}x{}",
            key.width, key.height, fill.width, fill.height
        ));
    }
    let mut out = Frame::new(key.width, key.height, key.pts_ms);
    for y in 0..key.height {
        for x in 0..key.width {
            let matte = u32::from(luma(key.pixel(x, y)));
            let colour = fill.pixel(x, y);
            let blend = |channel: u8| -> u8 {
                if matte >= 255 {
                    channel
                } else {
                    (u32::from(channel) * matte / 255) as u8
                }
            };
            out.set_pixel(x, y, [blend(colour[0]), blend(colour[1]), blend(colour[2]), 255]);
        }
    }
    Ok(out)
}

/// Composite an SDI fill frame (and optional paired key matte frame) according
/// to [`SdiKeyFillMode`], returning a straight-alpha BGRA frame ready for
/// Studio compositor layer blending (`blend_over`).
///
/// Reuses the exact Rec.601 luma matte maths from [`composite_key_fill`] while
/// preserving straight alpha so black-keyed areas reveal lower Studio layers.
pub fn composite_key_fill_with_mode(
    key: Option<&Frame>,
    fill: &Frame,
    mode: SdiKeyFillMode,
) -> R<Frame> {
    match mode {
        SdiKeyFillMode::Off => {
            let mut out = fill.clone();
            for px in out.bgra.chunks_exact_mut(4) {
                px[3] = 255;
            }
            Ok(out)
        }
        SdiKeyFillMode::InternalKey => {
            let has_varied_alpha = fill.bgra.chunks_exact(4).any(|px| px[3] != 255);
            if has_varied_alpha {
                return Ok(fill.clone());
            }
            let mut out = Frame::new(fill.width, fill.height, fill.pts_ms);
            for y in 0..fill.height {
                for x in 0..fill.width {
                    let c = fill.pixel(x, y);
                    let matte = luma(c);
                    out.set_pixel(x, y, [c[0], c[1], c[2], matte]);
                }
            }
            Ok(out)
        }
        SdiKeyFillMode::ExternalKeyFill
        | SdiKeyFillMode::ExternalKeyInverted
        | SdiKeyFillMode::PremultipliedKeyFill => {
            let key = key.ok_or_else(|| {
                format!(
                    "SDI key/fill mode '{}' requires a paired key matte frame",
                    mode.key()
                )
            })?;
            if key.width != fill.width || key.height != fill.height {
                return Err(format!(
                    "The key frame is {}x{} and the fill frame is {}x{}",
                    key.width, key.height, fill.width, fill.height
                ));
            }
            let mut out = Frame::new(fill.width, fill.height, fill.pts_ms);
            for y in 0..fill.height {
                for x in 0..fill.width {
                    let raw_matte = luma(key.pixel(x, y));
                    let matte = if mode == SdiKeyFillMode::ExternalKeyInverted {
                        255u8.saturating_sub(raw_matte)
                    } else {
                        raw_matte
                    };
                    let colour = fill.pixel(x, y);
                    let pixel = if mode == SdiKeyFillMode::PremultipliedKeyFill {
                        if matte == 0 {
                            [0, 0, 0, 0]
                        } else if matte == 255 {
                            [colour[0], colour[1], colour[2], 255]
                        } else {
                            let m = u32::from(matte);
                            let unpre = |ch: u8| -> u8 {
                                ((u32::from(ch) * 255 + m / 2) / m).min(255) as u8
                            };
                            [unpre(colour[0]), unpre(colour[1]), unpre(colour[2]), matte]
                        }
                    } else if matte == 0 {
                        [0, 0, 0, 0]
                    } else {
                        [colour[0], colour[1], colour[2], matte]
                    };
                    out.set_pixel(x, y, pixel);
                }
            }
            Ok(out)
        }
    }
}

// ============================================================================
// Broadcast SDI pixel formats (BGRA8, 8-bit 4:2:2 UYVY, 10-bit 4:2:2 V210)
// ============================================================================

/// Wire pixel format carried by an SDI hardware stream or recorded SDI fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SdiPixelFormat {
    #[default]
    Bgra8 = 0,
    Uyvy8 = 1,
    V210 = 2,
}

impl SdiPixelFormat {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "bgra" | "bgra8" | "rgb32" => Ok(Self::Bgra8),
            "uyvy" | "uyvy8" | "2vuy" | "yuv422_8" => Ok(Self::Uyvy8),
            "v210" | "yuv422_10" | "10bit" => Ok(Self::V210),
            other => Err(format!(
                "Unsupported SDI pixel format '{other}'; expected bgra8, uyvy8 or v210"
            )),
        }
    }

    pub fn from_u8(code: u8) -> R<Self> {
        match code {
            0 => Ok(Self::Bgra8),
            1 => Ok(Self::Uyvy8),
            2 => Ok(Self::V210),
            other => Err(format!("Unknown SDI fixture pixel format code {other}")),
        }
    }

    pub fn key(&self) -> &'static str {
        match self {
            Self::Bgra8 => "bgra8",
            Self::Uyvy8 => "uyvy8",
            Self::V210 => "v210",
        }
    }

    pub fn frame_bytes(&self, width: u32, height: u32) -> usize {
        match self {
            Self::Bgra8 => width as usize * height as usize * 4,
            Self::Uyvy8 => width as usize * height as usize * 2,
            Self::V210 => v210_stride_bytes(width) * height as usize,
        }
    }
}

/// SMPTE 292M / QuickTime `v210` 10-bit 4:2:2 scanline stride in bytes
/// (padded to 128-byte boundaries, 4 32-bit words per 6 pixels).
pub fn v210_stride_bytes(width: u32) -> usize {
    let groups = (width as usize).div_ceil(6);
    let raw = groups * 16;
    raw.div_ceil(128) * 128
}

#[inline]
fn ycbcr_bt709_to_bgra(y_f: f64, cb_f: f64, cr_f: f64) -> [u8; 4] {
    let y = (y_f - 16.0) * (255.0 / 219.0);
    let cb = (cb_f - 128.0) * (255.0 / 224.0);
    let cr = (cr_f - 128.0) * (255.0 / 224.0);
    let r = (y + 1.5748 * cr).round().clamp(0.0, 255.0) as u8;
    let g = (y - 0.187324 * cb - 0.468124 * cr).round().clamp(0.0, 255.0) as u8;
    let b = (y + 1.8556 * cb).round().clamp(0.0, 255.0) as u8;
    [b, g, r, 255]
}

#[inline]
fn bgra_to_ycbcr_bt709_8(px: [u8; 4]) -> (f64, f64, f64) {
    let b = f64::from(px[0]);
    let g = f64::from(px[1]);
    let r = f64::from(px[2]);
    let y = 16.0 + (0.2126 * r + 0.7152 * g + 0.0722 * b) * (219.0 / 255.0);
    let cb = 128.0 + (-0.114572 * r - 0.385428 * g + 0.5 * b) * (224.0 / 255.0);
    let cr = 128.0 + (0.5 * r - 0.454153 * g - 0.045847 * b) * (224.0 / 255.0);
    (y.clamp(16.0, 235.0), cb.clamp(16.0, 240.0), cr.clamp(16.0, 240.0))
}

/// Convert 8-bit 4:2:2 UYVY (`Cb0 Y0 Cr0 Y1`) SDI pixels to top-down BGRA.
pub fn uyvy_to_bgra(src: &[u8], width: u32, height: u32) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!("UYVY requires even width >= 2 and height >= 2, got {width}x{height}"));
    }
    let expected = width as usize * height as usize * 2;
    if src.len() < expected {
        return Err(format!("UYVY buffer truncated: {} bytes, expected {expected}", src.len()));
    }
    let mut out = Vec::with_capacity(width as usize * height as usize * 4);
    for pair in src[..expected].chunks_exact(4) {
        let cb = f64::from(pair[0]);
        let y0 = f64::from(pair[1]);
        let cr = f64::from(pair[2]);
        let y1 = f64::from(pair[3]);
        out.extend_from_slice(&ycbcr_bt709_to_bgra(y0, cb, cr));
        out.extend_from_slice(&ycbcr_bt709_to_bgra(y1, cb, cr));
    }
    Ok(out)
}

/// Pack top-down BGRA pixels into 8-bit 4:2:2 UYVY (`Cb0 Y0 Cr0 Y1`).
pub fn bgra_to_uyvy(bgra: &[u8], width: u32, height: u32) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!("UYVY requires even width >= 2 and height >= 2, got {width}x{height}"));
    }
    let expected = width as usize * height as usize * 4;
    if bgra.len() != expected {
        return Err(format!("BGRA buffer holds {} bytes, expected {expected}", bgra.len()));
    }
    let mut out = Vec::with_capacity(width as usize * height as usize * 2);
    for pair in bgra.chunks_exact(8) {
        let (y0, cb0, cr0) = bgra_to_ycbcr_bt709_8([pair[0], pair[1], pair[2], pair[3]]);
        let (y1, cb1, cr1) = bgra_to_ycbcr_bt709_8([pair[4], pair[5], pair[6], pair[7]]);
        out.push(((cb0 + cb1) * 0.5).round().clamp(16.0, 240.0) as u8);
        out.push(y0.round().clamp(16.0, 235.0) as u8);
        out.push(((cr0 + cr1) * 0.5).round().clamp(16.0, 240.0) as u8);
        out.push(y1.round().clamp(16.0, 235.0) as u8);
    }
    Ok(out)
}

/// Convert 10-bit 4:2:2 SMPTE 292M `v210` SDI raster to top-down BGRA.
pub fn v210_to_bgra(src: &[u8], width: u32, height: u32) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!("v210 requires even width >= 2 and height >= 2, got {width}x{height}"));
    }
    let stride = v210_stride_bytes(width);
    let expected = stride * height as usize;
    if src.len() < expected {
        return Err(format!("v210 buffer truncated: {} bytes, expected {expected}", src.len()));
    }
    let mut out = Vec::with_capacity(width as usize * height as usize * 4);
    let w = width as usize;
    for row in 0..height as usize {
        let line = &src[row * stride..(row + 1) * stride];
        let mut x = 0usize;
        let mut off = 0usize;
        while x < w {
            let w0 = u32::from_le_bytes([line[off], line[off + 1], line[off + 2], line[off + 3]]);
            let w1 = u32::from_le_bytes([line[off + 4], line[off + 5], line[off + 6], line[off + 7]]);
            let w2 = u32::from_le_bytes([line[off + 8], line[off + 9], line[off + 10], line[off + 11]]);
            let w3 = u32::from_le_bytes([line[off + 12], line[off + 13], line[off + 14], line[off + 15]]);
            off += 16;

            let cb0 = (w0 & 0x3FF) as f64 * 0.25;
            let y0 = ((w0 >> 10) & 0x3FF) as f64 * 0.25;
            let cr0 = ((w0 >> 20) & 0x3FF) as f64 * 0.25;

            let y1 = (w1 & 0x3FF) as f64 * 0.25;
            let cb2 = ((w1 >> 10) & 0x3FF) as f64 * 0.25;
            let y2 = ((w1 >> 20) & 0x3FF) as f64 * 0.25;

            let cr2 = (w2 & 0x3FF) as f64 * 0.25;
            let y3 = ((w2 >> 10) & 0x3FF) as f64 * 0.25;
            let cb4 = ((w2 >> 20) & 0x3FF) as f64 * 0.25;

            let y4 = (w3 & 0x3FF) as f64 * 0.25;
            let cr4 = ((w3 >> 10) & 0x3FF) as f64 * 0.25;
            let y5 = ((w3 >> 20) & 0x3FF) as f64 * 0.25;

            let six = [
                ycbcr_bt709_to_bgra(y0, cb0, cr0),
                ycbcr_bt709_to_bgra(y1, cb0, cr0),
                ycbcr_bt709_to_bgra(y2, cb2, cr2),
                ycbcr_bt709_to_bgra(y3, cb2, cr2),
                ycbcr_bt709_to_bgra(y4, cb4, cr4),
                ycbcr_bt709_to_bgra(y5, cb4, cr4),
            ];
            for px in six {
                if x < w {
                    out.extend_from_slice(&px);
                    x += 1;
                }
            }
        }
    }
    Ok(out)
}

/// Pack top-down BGRA pixels into 10-bit 4:2:2 SMPTE 292M `v210` SDI raster.
pub fn bgra_to_v210(bgra: &[u8], width: u32, height: u32) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!("v210 requires even width >= 2 and height >= 2, got {width}x{height}"));
    }
    let expected = width as usize * height as usize * 4;
    if bgra.len() != expected {
        return Err(format!("BGRA buffer holds {} bytes, expected {expected}", bgra.len()));
    }
    let stride = v210_stride_bytes(width);
    let mut out = vec![0u8; stride * height as usize];
    let w = width as usize;
    let to10 = |v: f64| -> u32 { (v * 4.0).round().clamp(64.0, 960.0) as u32 };
    for row in 0..height as usize {
        let line = &mut out[row * stride..(row + 1) * stride];
        let mut x = 0usize;
        let mut off = 0usize;
        while x < w {
            let mut px_ycbcr = [(16.0, 128.0, 128.0); 6];
            for slot in 0..6 {
                let cx = (x + slot).min(w - 1);
                let p = (row * w + cx) * 4;
                px_ycbcr[slot] = bgra_to_ycbcr_bt709_8([bgra[p], bgra[p + 1], bgra[p + 2], bgra[p + 3]]);
            }
            let cb0 = to10((px_ycbcr[0].1 + px_ycbcr[1].1) * 0.5);
            let cr0 = to10((px_ycbcr[0].2 + px_ycbcr[1].2) * 0.5);
            let cb2 = to10((px_ycbcr[2].1 + px_ycbcr[3].1) * 0.5);
            let cr2 = to10((px_ycbcr[2].2 + px_ycbcr[3].2) * 0.5);
            let cb4 = to10((px_ycbcr[4].1 + px_ycbcr[5].1) * 0.5);
            let cr4 = to10((px_ycbcr[4].2 + px_ycbcr[5].2) * 0.5);

            let w0 = cb0 | (to10(px_ycbcr[0].0) << 10) | (cr0 << 20);
            let w1 = to10(px_ycbcr[1].0) | (cb2 << 10) | (to10(px_ycbcr[2].0) << 20);
            let w2 = cr2 | (to10(px_ycbcr[3].0) << 10) | (cb4 << 20);
            let w3 = to10(px_ycbcr[4].0) | (cr4 << 10) | (to10(px_ycbcr[5].0) << 20);

            line[off..off + 4].copy_from_slice(&w0.to_le_bytes());
            line[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
            line[off + 8..off + 12].copy_from_slice(&w2.to_le_bytes());
            line[off + 12..off + 16].copy_from_slice(&w3.to_le_bytes());
            off += 16;
            x += 6;
        }
    }
    Ok(out)
}

fn decode_sdi_plane(
    pixel_format: SdiPixelFormat,
    bytes: &[u8],
    width: u32,
    height: u32,
    pts_ms: u64,
) -> R<Frame> {
    match pixel_format {
        SdiPixelFormat::Bgra8 => Frame::from_bgra(width, height, pts_ms, bytes.to_vec()),
        SdiPixelFormat::Uyvy8 => Frame::from_bgra(width, height, pts_ms, uyvy_to_bgra(bytes, width, height)?),
        SdiPixelFormat::V210 => Frame::from_bgra(width, height, pts_ms, v210_to_bgra(bytes, width, height)?),
    }
}

// ============================================================================
// Embedded SDI multi-channel audio extractor (SMPTE 272M / SMPTE 299M)
// ============================================================================

/// Extract selected embedded SDI audio channels (1..=16) from an interleaved
/// PCM16 SDI audio buffer into a Studio [`AudioChunk`].
pub fn extract_sdi_audio_channels(
    interleaved: &[i16],
    source_channels: u16,
    sample_rate: u32,
    selection: &SdiAudioChannelSelection,
) -> R<Option<AudioChunk>> {
    if !selection.is_enabled() || interleaved.is_empty() || source_channels == 0 {
        return Ok(None);
    }
    let src_ch = usize::from(source_channels);
    if interleaved.len() % src_ch != 0 {
        return Err(format!(
            "SDI embedded audio buffer ({} samples) is not divisible by {source_channels} channels",
            interleaved.len()
        ));
    }
    let frames = interleaved.len() / src_ch;
    let selected_zero_based: Vec<usize> = match selection {
        SdiAudioChannelSelection::Off => return Ok(None),
        SdiAudioChannelSelection::All => (0..src_ch).collect(),
        SdiAudioChannelSelection::Channels(chs) => chs
            .iter()
            .filter_map(|&c| {
                let idx = usize::from(c.saturating_sub(1));
                (idx < src_ch).then_some(idx)
            })
            .collect(),
    };
    if selected_zero_based.is_empty() {
        return Err(format!(
            "Selected SDI audio channels '{}' exceed available {} embedded channel(s)",
            selection.key(),
            source_channels
        ));
    }
    let out_ch = selected_zero_based.len();
    let mut out = Vec::with_capacity(frames * out_ch);
    for frame in interleaved.chunks_exact(src_ch) {
        for &ch_idx in &selected_zero_based {
            out.push(frame[ch_idx]);
        }
    }
    Ok(Some(AudioChunk {
        sample_rate: if sample_rate == 0 { 48_000 } else { sample_rate },
        channels: out_ch as u16,
        samples: out,
    }))
}

// ============================================================================
// Streaming recorded SDI frame & audio fixture format (DLSF)
// ============================================================================

const DLSF_MAGIC: &[u8; 4] = b"DLSF";
const DLSF_HEADER_BYTES: usize = 36;

/// Header for a recorded SDI frame/key/timecode/audio fixture file (`DLSF`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdiFixtureHeader {
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub pixel_format: SdiPixelFormat,
    pub has_key_plane: bool,
    pub audio_sample_rate: u32,
    pub audio_channels: u16,
    pub frame_count: u32,
}

/// One recorded SDI capture frame with optional paired key raster, SMPTE
/// timecode carriers (LTC + RP 188 ATC), and interleaved embedded audio.
#[derive(Clone, Debug)]
pub struct SdiFixtureFrame {
    pub pts_ms: u64,
    pub ltc_word: Option<[u8; 10]>,
    pub rp188_atc: Option<[u8; 16]>,
    pub fill_bytes: Vec<u8>,
    pub key_bytes: Option<Vec<u8>>,
    pub audio_pcm16: Vec<i16>,
}

/// Streaming writer for recorded SDI fixtures (`DLSF`).
pub struct SdiFixtureWriter {
    header: SdiFixtureHeader,
    writer: BufWriter<File>,
    written: u32,
}

impl SdiFixtureWriter {
    pub fn create(path: &Path, header: SdiFixtureHeader) -> R<Self> {
        if header.width < 2 || header.height < 2 || header.width % 2 != 0 || header.height % 2 != 0 {
            return Err(format!(
                "SDI fixture requires even dimensions >= 2x2, got {}x{}",
                header.width, header.height
            ));
        }
        if header.fps_num == 0 || header.fps_den == 0 {
            return Err("SDI fixture frame rate must be positive".into());
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Create SDI fixture directory: {e}"))?;
            }
        }
        let file = File::create(path).map_err(|e| format!("Create SDI fixture: {e}"))?;
        let mut writer = BufWriter::new(file);
        let mut hdr = [0u8; DLSF_HEADER_BYTES];
        hdr[0..4].copy_from_slice(DLSF_MAGIC);
        hdr[4..8].copy_from_slice(&1u32.to_le_bytes()); // container layout rev 1
        hdr[8..12].copy_from_slice(&header.width.to_le_bytes());
        hdr[12..16].copy_from_slice(&header.height.to_le_bytes());
        hdr[16..20].copy_from_slice(&header.fps_num.to_le_bytes());
        hdr[20..24].copy_from_slice(&header.fps_den.to_le_bytes());
        hdr[24] = header.pixel_format as u8;
        hdr[25] = u8::from(header.has_key_plane);
        hdr[26..28].copy_from_slice(&header.audio_channels.to_le_bytes());
        hdr[28..32].copy_from_slice(&header.audio_sample_rate.to_le_bytes());
        hdr[32..36].copy_from_slice(&header.frame_count.to_le_bytes());
        writer
            .write_all(&hdr)
            .map_err(|e| format!("Write SDI fixture header: {e}"))?;
        Ok(Self {
            header,
            writer,
            written: 0,
        })
    }

    pub fn write_frame(&mut self, frame: &SdiFixtureFrame) -> R<()> {
        let expected_plane = self
            .header
            .pixel_format
            .frame_bytes(self.header.width, self.header.height);
        if frame.fill_bytes.len() != expected_plane {
            return Err(format!(
                "SDI fixture fill plane holds {} bytes, expected {expected_plane}",
                frame.fill_bytes.len()
            ));
        }
        if self.header.has_key_plane {
            let key = frame
                .key_bytes
                .as_ref()
                .ok_or("SDI fixture header declares key plane but frame has no key bytes")?;
            if key.len() != expected_plane {
                return Err(format!(
                    "SDI fixture key plane holds {} bytes, expected {expected_plane}",
                    key.len()
                ));
            }
        }
        let mut flags = 0u8;
        if frame.ltc_word.is_some() {
            flags |= 0x01;
        }
        if frame.rp188_atc.is_some() {
            flags |= 0x02;
        }
        if frame.key_bytes.is_some() && self.header.has_key_plane {
            flags |= 0x04;
        }
        self.writer
            .write_all(&frame.pts_ms.to_le_bytes())
            .map_err(|e| format!("Write SDI frame pts: {e}"))?;
        self.writer
            .write_all(&[flags])
            .map_err(|e| format!("Write SDI frame flags: {e}"))?;
        let ltc = frame.ltc_word.unwrap_or([0u8; 10]);
        self.writer
            .write_all(&ltc)
            .map_err(|e| format!("Write SDI frame LTC: {e}"))?;
        let rp188 = frame.rp188_atc.unwrap_or([0u8; 16]);
        self.writer
            .write_all(&rp188)
            .map_err(|e| format!("Write SDI frame RP188: {e}"))?;
        self.writer
            .write_all(&(frame.fill_bytes.len() as u32).to_le_bytes())
            .map_err(|e| format!("Write SDI fill len: {e}"))?;
        self.writer
            .write_all(&frame.fill_bytes)
            .map_err(|e| format!("Write SDI fill bytes: {e}"))?;
        if self.header.has_key_plane {
            let key = frame.key_bytes.as_deref().unwrap_or(&[]);
            self.writer
                .write_all(&(key.len() as u32).to_le_bytes())
                .map_err(|e| format!("Write SDI key len: {e}"))?;
            self.writer
                .write_all(key)
                .map_err(|e| format!("Write SDI key bytes: {e}"))?;
        }
        self.writer
            .write_all(&(frame.audio_pcm16.len() as u32).to_le_bytes())
            .map_err(|e| format!("Write SDI audio count: {e}"))?;
        for &sample in &frame.audio_pcm16 {
            self.writer
                .write_all(&sample.to_le_bytes())
                .map_err(|e| format!("Write SDI audio sample: {e}"))?;
        }
        self.written += 1;
        Ok(())
    }

    pub fn finish(mut self) -> R<u32> {
        self.writer
            .flush()
            .map_err(|e| format!("Flush SDI fixture: {e}"))?;
        Ok(self.written)
    }
}

/// Streaming reader for recorded SDI fixtures (`DLSF`): reads one frame at a
/// time without loading the whole file into memory.
pub struct SdiFixtureReader {
    path: PathBuf,
    header: SdiFixtureHeader,
    reader: BufReader<File>,
    frames_read: u32,
}

impl SdiFixtureReader {
    pub fn open(path: &Path) -> R<Self> {
        let file = File::open(path)
            .map_err(|e| format!("Cannot open SDI fixture '{}': {e}", path.display()))?;
        let mut reader = BufReader::new(file);
        let mut hdr = [0u8; DLSF_HEADER_BYTES];
        reader
            .read_exact(&mut hdr)
            .map_err(|e| format!("Read SDI fixture header '{}': {e}", path.display()))?;
        if &hdr[0..4] != DLSF_MAGIC {
            return Err(format!(
                "File '{}' is not a recorded SDI fixture (missing DLSF header)",
                path.display()
            ));
        }
        let width = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        let height = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        let fps_num = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
        let fps_den = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
        let pixel_format = SdiPixelFormat::from_u8(hdr[24])?;
        let has_key_plane = hdr[25] != 0;
        let audio_channels = u16::from_le_bytes([hdr[26], hdr[27]]);
        let audio_sample_rate = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
        let frame_count = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]);
        if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
            return Err(format!("SDI fixture has invalid geometry {width}x{height}"));
        }
        if fps_num == 0 || fps_den == 0 {
            return Err("SDI fixture has zero frame rate".into());
        }
        Ok(Self {
            path: path.to_path_buf(),
            header: SdiFixtureHeader {
                width,
                height,
                fps_num,
                fps_den,
                pixel_format,
                has_key_plane,
                audio_sample_rate,
                audio_channels,
                frame_count,
            },
            reader,
            frames_read: 0,
        })
    }

    pub fn header(&self) -> &SdiFixtureHeader {
        &self.header
    }

    pub fn rewind(&mut self) -> R<()> {
        let reopened = Self::open(&self.path)?;
        self.reader = reopened.reader;
        self.frames_read = 0;
        Ok(())
    }

    pub fn next_frame(&mut self) -> R<Option<SdiFixtureFrame>> {
        if self.frames_read >= self.header.frame_count {
            return Ok(None);
        }
        let mut pts_buf = [0u8; 8];
        match self.reader.read_exact(&mut pts_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(format!("Read SDI fixture frame pts: {e}")),
        }
        let pts_ms = u64::from_le_bytes(pts_buf);
        let mut flags = [0u8; 1];
        self.reader
            .read_exact(&mut flags)
            .map_err(|e| format!("Read SDI fixture frame flags: {e}"))?;
        let mut ltc = [0u8; 10];
        self.reader
            .read_exact(&mut ltc)
            .map_err(|e| format!("Read SDI fixture LTC: {e}"))?;
        let mut rp188 = [0u8; 16];
        self.reader
            .read_exact(&mut rp188)
            .map_err(|e| format!("Read SDI fixture RP188: {e}"))?;
        let mut len_buf = [0u8; 4];
        self.reader
            .read_exact(&mut len_buf)
            .map_err(|e| format!("Read SDI fixture fill length: {e}"))?;
        let fill_len = u32::from_le_bytes(len_buf) as usize;
        let expected_plane = self
            .header
            .pixel_format
            .frame_bytes(self.header.width, self.header.height);
        if fill_len != expected_plane {
            return Err(format!(
                "SDI fixture fill length mismatch: {fill_len}, expected {expected_plane}"
            ));
        }
        let mut fill_bytes = vec![0u8; fill_len];
        self.reader
            .read_exact(&mut fill_bytes)
            .map_err(|e| format!("Read SDI fixture fill plane: {e}"))?;
        let key_bytes = if self.header.has_key_plane {
            self.reader
                .read_exact(&mut len_buf)
                .map_err(|e| format!("Read SDI fixture key length: {e}"))?;
            let key_len = u32::from_le_bytes(len_buf) as usize;
            if key_len != expected_plane {
                return Err(format!(
                    "SDI fixture key length mismatch: {key_len}, expected {expected_plane}"
                ));
            }
            let mut key = vec![0u8; key_len];
            self.reader
                .read_exact(&mut key)
                .map_err(|e| format!("Read SDI fixture key plane: {e}"))?;
            Some(key)
        } else {
            None
        };
        self.reader
            .read_exact(&mut len_buf)
            .map_err(|e| format!("Read SDI fixture audio sample count: {e}"))?;
        let sample_count = u32::from_le_bytes(len_buf) as usize;
        let mut raw_audio = vec![0u8; sample_count * 2];
        self.reader
            .read_exact(&mut raw_audio)
            .map_err(|e| format!("Read SDI fixture audio samples: {e}"))?;
        let audio_pcm16: Vec<i16> = raw_audio
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        self.frames_read += 1;
        Ok(Some(SdiFixtureFrame {
            pts_ms,
            ltc_word: (flags[0] & 0x01 != 0).then_some(ltc),
            rp188_atc: (flags[0] & 0x02 != 0).then_some(rp188),
            fill_bytes,
            key_bytes,
            audio_pcm16,
        }))
    }
}

// ============================================================================
// Runtime SDI source configuration, telemetry, transport & FrameSource
// ============================================================================

/// Complete runtime-configurable SDI source configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdiSourceConfig {
    pub device: String,
    pub key_device: String,
    pub input_format: SdiInputFormat,
    pub key_fill_mode: SdiKeyFillMode,
    pub audio_channels: SdiAudioChannelSelection,
    pub timecode_source: SdiTimecodeSource,
    pub timecode_drop_frame: SdiDropFrameMode,
    pub start_timecode: Option<Timecode>,
    pub fixture_path: Option<PathBuf>,
    pub key_fixture_path: Option<PathBuf>,
    pub loop_fixture: bool,
}

impl Default for SdiSourceConfig {
    fn default() -> Self {
        Self {
            device: String::new(),
            key_device: String::new(),
            input_format: SdiInputFormat::Auto,
            key_fill_mode: SdiKeyFillMode::ExternalKeyFill,
            audio_channels: SdiAudioChannelSelection::default(),
            timecode_source: SdiTimecodeSource::Auto,
            timecode_drop_frame: SdiDropFrameMode::Auto,
            start_timecode: None,
            fixture_path: None,
            key_fixture_path: None,
            loop_fixture: false,
        }
    }
}

impl SdiSourceConfig {
    /// Resolve runtime SDI settings from [`StudioSettings`] and optional
    /// [`disc_library::settings_registry::SettingsRegistry`].
    pub fn from_settings_and_registry(
        studio: &StudioSettings,
        reg: Option<&disc_library::settings_registry::SettingsRegistry>,
    ) -> R<Self> {
        let mut cfg = Self {
            device: studio.sdi_device.trim().to_owned(),
            key_device: studio.sdi_key_device.trim().to_owned(),
            input_format: SdiInputFormat::parse(&studio.sdi_input_format)?,
            key_fill_mode: if !studio.sdi_key_fill {
                SdiKeyFillMode::Off
            } else {
                SdiKeyFillMode::parse(&studio.sdi_key_fill_mode)?
            },
            audio_channels: SdiAudioChannelSelection::parse(&studio.sdi_audio_channels)?,
            timecode_source: if !studio.sdi_timecode {
                SdiTimecodeSource::Off
            } else {
                SdiTimecodeSource::parse(&studio.sdi_timecode_source)?
            },
            timecode_drop_frame: SdiDropFrameMode::parse(&studio.sdi_timecode_drop_frame)?,
            start_timecode: None,
            fixture_path: (!studio.sdi_fixture_path.trim().is_empty())
                .then(|| PathBuf::from(studio.sdi_fixture_path.trim())),
            key_fixture_path: (!studio.sdi_key_fixture_path.trim().is_empty())
                .then(|| PathBuf::from(studio.sdi_key_fixture_path.trim())),
            loop_fixture: false,
        };
        if let Some(reg) = reg {
            use disc_library::settings_registry::{Origin, SettingValue};
            let is_explicit = |origin: Origin| {
                matches!(origin, Origin::UserOverride | Origin::CliOrServeSession)
            };
            if let Ok((SettingValue::Text(v), origin)) = reg.get_with_origin("cap.pro.sdi_device") {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.device = v.trim().to_owned();
                }
            }
            if let Ok((SettingValue::Text(v), origin)) = reg.get_with_origin("cap.pro.sdi_key_device") {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.key_device = v.trim().to_owned();
                }
            }
            if let Ok((SettingValue::Text(v), origin)) = reg.get_with_origin("cap.pro.sdi_input_format") {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.input_format = SdiInputFormat::parse(&v)?;
                }
            }
            let kf_bool = reg.get_with_origin("cap.pro.sdi_key_fill").ok();
            let kf_mode = reg.get_with_origin("cap.pro.sdi_key_fill_mode").ok();
            match (kf_bool, kf_mode) {
                (Some((SettingValue::Bool(enabled), b_orig)), Some((SettingValue::Text(m), m_orig))) => {
                    if is_explicit(m_orig) && !is_explicit(b_orig) {
                        cfg.key_fill_mode = SdiKeyFillMode::parse(&m)?;
                    } else if !enabled && (is_explicit(b_orig) || !is_explicit(m_orig)) {
                        cfg.key_fill_mode = SdiKeyFillMode::Off;
                    } else if is_explicit(m_orig) || !m.trim().is_empty() {
                        cfg.key_fill_mode = SdiKeyFillMode::parse(&m)?;
                    }
                }
                (Some((SettingValue::Bool(false), b_orig)), None) if is_explicit(b_orig) => {
                    cfg.key_fill_mode = SdiKeyFillMode::Off;
                }
                (_, Some((SettingValue::Text(m), m_orig))) if is_explicit(m_orig) || !m.trim().is_empty() => {
                    cfg.key_fill_mode = SdiKeyFillMode::parse(&m)?;
                }
                _ => {}
            }
            if let Ok((SettingValue::Text(v), origin)) = reg.get_with_origin("cap.pro.sdi_audio_channels") {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.audio_channels = SdiAudioChannelSelection::parse(&v)?;
                }
            }
            let tc_bool = reg.get_with_origin("cap.pro.sdi_timecode").ok();
            let tc_src = reg.get_with_origin("cap.pro.sdi_timecode_source").ok();
            match (tc_bool, tc_src) {
                (Some((SettingValue::Bool(enabled), b_orig)), Some((SettingValue::Text(s), s_orig))) => {
                    if is_explicit(s_orig) && !is_explicit(b_orig) {
                        cfg.timecode_source = SdiTimecodeSource::parse(&s)?;
                    } else if !enabled && (is_explicit(b_orig) || !is_explicit(s_orig)) {
                        cfg.timecode_source = SdiTimecodeSource::Off;
                    } else if is_explicit(s_orig) || !s.trim().is_empty() {
                        cfg.timecode_source = SdiTimecodeSource::parse(&s)?;
                    }
                }
                (Some((SettingValue::Bool(false), b_orig)), None) if is_explicit(b_orig) => {
                    cfg.timecode_source = SdiTimecodeSource::Off;
                }
                (_, Some((SettingValue::Text(s), s_orig))) if is_explicit(s_orig) || !s.trim().is_empty() => {
                    cfg.timecode_source = SdiTimecodeSource::parse(&s)?;
                }
                _ => {}
            }
            if let Ok((SettingValue::Text(v), origin)) = reg.get_with_origin("cap.pro.sdi_timecode_drop_frame") {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.timecode_drop_frame = SdiDropFrameMode::parse(&v)?;
                }
            }
            if let Ok((SettingValue::Text(v), origin)) = reg.get_with_origin("cap.pro.sdi_fixture_path") {
                if is_explicit(origin) {
                    let trimmed = v.trim();
                    cfg.fixture_path = (!trimmed.is_empty()).then(|| PathBuf::from(trimmed));
                } else if !v.trim().is_empty() {
                    cfg.fixture_path = Some(PathBuf::from(v.trim()));
                }
            }
            if let Ok((SettingValue::Text(v), origin)) = reg.get_with_origin("cap.pro.sdi_key_fixture_path") {
                if is_explicit(origin) {
                    let trimmed = v.trim();
                    cfg.key_fixture_path = (!trimmed.is_empty()).then(|| PathBuf::from(trimmed));
                } else if !v.trim().is_empty() {
                    cfg.key_fixture_path = Some(PathBuf::from(v.trim()));
                }
            }
        }
        Ok(cfg)
    }

    /// Resolve a Studio layer `SourceSpec::id` (`"sdi"`, `"sdi:0"`,
    /// `"sdi:DeckLink|key_device=DeckLink (2)|mode=external_key_fill"`, or
    /// `"sdi:fixture:/path/to/fill.sdifix|key=/path/to/key.sdifix"`) onto a
    /// base runtime configuration.
    pub fn apply_source_id(&mut self, id: &str) -> R<()> {
        let trimmed = id.trim();
        let rest = trimmed
            .strip_prefix("sdi:")
            .or_else(|| trimmed.strip_prefix("SDI:"))
            .unwrap_or(trimmed);
        if rest.is_empty() || rest.eq_ignore_ascii_case("sdi") {
            return Ok(());
        }
        let (head, params) = match rest.split_once('|') {
            Some((h, p)) => (h.trim(), Some(p)),
            None => (rest.trim(), None),
        };
        if let Some(main_path) = head.strip_prefix("fixture:") {
            let main_path = main_path.trim();
            if !main_path.is_empty() {
                self.fixture_path = Some(PathBuf::from(main_path));
            }
        } else if !head.is_empty() && !head.eq_ignore_ascii_case("sdi") {
            self.device = head.to_owned();
        }
        if let Some(param_str) = params {
            for param in param_str.split('|') {
                if let Some((k, v)) = param.split_once('=') {
                    let v = v.trim();
                    match k.trim().to_ascii_lowercase().as_str() {
                        "key" | "key_fixture" => {
                            if !v.is_empty() {
                                self.key_fixture_path = Some(PathBuf::from(v));
                            }
                        }
                        "key_device" => {
                            self.key_device = v.to_owned();
                        }
                        "mode" | "key_fill_mode" => {
                            self.key_fill_mode = SdiKeyFillMode::parse(v)?;
                        }
                        "audio" | "audio_channels" => {
                            self.audio_channels = SdiAudioChannelSelection::parse(v)?;
                        }
                        "format" | "input_format" => {
                            self.input_format = SdiInputFormat::parse(v)?;
                        }
                        "tc" | "timecode" | "timecode_source" => {
                            self.timecode_source = SdiTimecodeSource::parse(v)?;
                        }
                        "drop_frame" | "timecode_drop_frame" => {
                            self.timecode_drop_frame = SdiDropFrameMode::parse(v)?;
                        }
                        "loop" | "loop_fixture" => {
                            self.loop_fixture = matches!(v, "1" | "true" | "yes" | "on");
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    }
}

/// Live runtime telemetry reported by an active [`SdiFrameSource`].
#[derive(Clone, Debug, Default)]
pub struct SdiLiveTelemetry {
    pub backend: String,
    pub device_label: String,
    pub key_device_label: Option<String>,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub pixel_format: String,
    pub key_fill_mode: String,
    pub audio_channels: String,
    pub active_audio_channels: u16,
    pub timecode_source: String,
    pub latest_timecode: Option<Timecode>,
    pub latest_timecode_carrier: String,
    pub frames_captured: u64,
    pub audio_samples_captured: u64,
    pub signal_locked: bool,
}

/// One raw sample delivered by an [`SdiTransport`] implementation (either live
/// OS SDI hardware or a streaming recorded SDI fixture).
pub struct SdiCapturedSample {
    pub pts_ms: u64,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub pixel_format: SdiPixelFormat,
    pub key_pixel_format: Option<SdiPixelFormat>,
    pub fill_bytes: Vec<u8>,
    pub key_bytes: Option<Vec<u8>>,
    pub audio_pcm16: Vec<i16>,
    pub audio_channels: u16,
    pub audio_sample_rate: u32,
    pub ltc_word: Option<[u8; 10]>,
    pub rp188_atc: Option<[u8; 16]>,
}

/// Vendor-neutral SDI capture transport seam. Both live OS hardware capture
/// and recorded SDI fixture playback implement this exact trait so
/// [`SdiFrameSource`] runs the identical decode, key/fill matte composite,
/// SMPTE timecode, and embedded audio channel pipeline for both.
pub trait SdiTransport {
    fn backend_kind(&self) -> &'static str;
    fn device_label(&self) -> String;
    fn key_device_label(&self) -> Option<String> {
        None
    }
    fn read_sample(&mut self) -> R<Option<SdiCapturedSample>>;
}

/// Streaming recorded SDI fixture transport (with optional separate paired key
/// fixture for dual-link external key/fill testing).
pub struct FixtureSdiTransport {
    fill_reader: SdiFixtureReader,
    key_reader: Option<SdiFixtureReader>,
    label: String,
    key_label: Option<String>,
    loop_fixture: bool,
    loop_pts_offset_ms: u64,
    last_pts_ms: u64,
}

impl FixtureSdiTransport {
    pub fn open(
        fill_path: &Path,
        key_path: Option<&Path>,
        loop_fixture: bool,
    ) -> R<Self> {
        let fill_reader = SdiFixtureReader::open(fill_path)?;
        let key_reader = match key_path {
            Some(kp) => {
                let kr = SdiFixtureReader::open(kp)?;
                if kr.header().width != fill_reader.header().width
                    || kr.header().height != fill_reader.header().height
                {
                    return Err(format!(
                        "SDI key fixture is {}x{} but fill fixture is {}x{}",
                        kr.header().width,
                        kr.header().height,
                        fill_reader.header().width,
                        fill_reader.header().height
                    ));
                }
                Some(kr)
            }
            None => None,
        };
        Ok(Self {
            label: format!("fixture:{}", fill_path.display()),
            key_label: key_path.map(|p| format!("fixture:{}", p.display())),
            fill_reader,
            key_reader,
            loop_fixture,
            loop_pts_offset_ms: 0,
            last_pts_ms: 0,
        })
    }
}

impl SdiTransport for FixtureSdiTransport {
    fn backend_kind(&self) -> &'static str {
        "fixture"
    }

    fn device_label(&self) -> String {
        self.label.clone()
    }

    fn key_device_label(&self) -> Option<String> {
        self.key_label.clone()
    }

    fn read_sample(&mut self) -> R<Option<SdiCapturedSample>> {
        let next = match self.fill_reader.next_frame()? {
            Some(f) => f,
            None if self.loop_fixture => {
                let hdr = self.fill_reader.header();
                let step_ms = (1_000u64 * u64::from(hdr.fps_den))
                    / u64::from(hdr.fps_num.max(1));
                self.loop_pts_offset_ms = self.last_pts_ms.saturating_add(step_ms.max(1));
                self.fill_reader.rewind()?;
                if let Some(kr) = self.key_reader.as_mut() {
                    kr.rewind()?;
                }
                match self.fill_reader.next_frame()? {
                    Some(f) => f,
                    None => return Ok(None),
                }
            }
            None => return Ok(None),
        };
        let (key_bytes, key_pixel_format) = if let Some(kr) = self.key_reader.as_mut() {
            let kfmt = kr.header().pixel_format;
            match kr.next_frame()? {
                Some(kf) => (Some(kf.fill_bytes), Some(kfmt)),
                None => (None, Some(kfmt)),
            }
        } else {
            (next.key_bytes, None)
        };
        let hdr = self.fill_reader.header().clone();
        let pts_ms = self.loop_pts_offset_ms.saturating_add(next.pts_ms);
        self.last_pts_ms = pts_ms;
        Ok(Some(SdiCapturedSample {
            pts_ms,
            width: hdr.width,
            height: hdr.height,
            fps_num: hdr.fps_num,
            fps_den: hdr.fps_den,
            pixel_format: hdr.pixel_format,
            key_pixel_format,
            fill_bytes: next.fill_bytes,
            key_bytes,
            audio_pcm16: next.audio_pcm16,
            audio_channels: hdr.audio_channels,
            audio_sample_rate: hdr.audio_sample_rate,
            ltc_word: next.ltc_word,
            rp188_atc: next.rp188_atc,
        }))
    }
}

/// Match an [`SdiEndpoint`] from the probed list by preference (empty = first,
/// index number, `sdi:<n>`, exact vendor, substring vendor, or model match).
pub fn select_endpoint<'a>(endpoints: &'a [SdiEndpoint], preferred: &str) -> Option<&'a SdiEndpoint> {
    if endpoints.is_empty() {
        return None;
    }
    let pref = preferred.trim();
    if pref.is_empty() {
        return endpoints.first();
    }
    let stripped = pref.strip_prefix("sdi:").unwrap_or(pref);
    if let Ok(idx) = stripped.parse::<usize>() {
        if let Some(ep) = endpoints.get(idx) {
            return Some(ep);
        }
    }
    let lower = stripped.to_ascii_lowercase();
    endpoints
        .iter()
        .find(|ep| ep.id.eq_ignore_ascii_case(pref) || ep.device.vendor.to_ascii_lowercase() == lower)
        .or_else(|| {
            endpoints.iter().find(|ep| {
                let vendor = ep.device.vendor.to_ascii_lowercase();
                let model = ep.device.model.to_ascii_lowercase();
                vendor.contains(&lower)
                    || lower.contains(&vendor)
                    || model.contains(&lower)
            })
        })
}

/// Live OS hardware SDI transport (Windows Media Foundation SDI video+audio
/// capture / Linux V4L2 SDI capture). Returns a clear scoped error when no SDI
/// hardware is detected on the host.
pub struct OsSdiHardwareTransport {
    label: String,
    key_label: Option<String>,
    #[cfg(windows)]
    fill_video: disc_os_ffi::media_mf::C,
    #[cfg(windows)]
    key_video: Option<disc_os_ffi::media_mf::C>,
    #[cfg(windows)]
    audio: Option<disc_os_ffi::media_mf::C>,
    #[cfg(windows)]
    size: (u32, u32),
    #[cfg(windows)]
    stride: i32,
    #[cfg(windows)]
    key_stride: i32,
    #[cfg(windows)]
    fps: (u32, u32),
    #[cfg(windows)]
    audio_channels: u16,
    #[cfg(windows)]
    frame_index: u64,
}

#[cfg(windows)]
fn unpack_mf_rgb32(pixels: &[u8], (w, h): (u32, u32), stride: i32) -> R<Vec<u8>> {
    let row = w as usize * 4;
    let pitch = if stride == 0 {
        row
    } else {
        stride.unsigned_abs() as usize
    };
    if pitch < row || pixels.len() / pitch < h as usize {
        return Err("Incomplete video frame from SDI hardware".into());
    }
    let mut bytes = Vec::with_capacity(row * h as usize);
    for y in 0..h {
        let start = (if stride <= 0 { h - 1 - y } else { y }) as usize * pitch;
        bytes.extend_from_slice(&pixels[start..start + row]);
    }
    for px in bytes.chunks_exact_mut(4) {
        px[3] = 255;
    }
    Ok(bytes)
}

impl OsSdiHardwareTransport {
    pub fn open(config: &SdiSourceConfig) -> R<Self> {
        let endpoints = probe_sdi_endpoints();
        let wanted_label = if config.device.trim().is_empty() {
            "default".to_owned()
        } else {
            config.device.trim().to_owned()
        };
        if endpoints.is_empty() {
            return Err(format!(
                "SDI source '{}' is unavailable: no SDI capture device detected on this host",
                wanted_label
            ));
        }
        let endpoint = select_endpoint(&endpoints, &config.device).ok_or_else(|| {
            let names: Vec<String> = endpoints
                .iter()
                .map(|ep| format!("{} ({})", ep.id, ep.device.model))
                .collect();
            format!(
                "SDI source '{}' is unavailable: no matching SDI capture device found on this host (available: {})",
                wanted_label,
                names.join(", ")
            )
        })?;

        #[cfg(windows)]
        {
            use disc_os_ffi::capture_devices::open_capture_device;
            use disc_os_ffi::media_mf::{g, kind, A, ALL, AUD, BITS, C, CHANNELS, HZ, RATE, SIZE, V, VID};
            let video_dev = endpoint.video_device.as_ref().ok_or_else(|| {
                format!(
                    "SDI source '{}' ({} {}) is unavailable: driver detected without an active OS video capture endpoint",
                    wanted_label, endpoint.device.vendor, endpoint.device.model
                )
            })?;
            let fill_video = open_capture_device(video_dev)?;
            fill_video.select(ALL, false)?;
            fill_video.select(V, true)?;
            let ty = C::ty(VID, kind(22))?; // MFVideoFormat_RGB32
            if let Some((w, h)) = config.input_format.dimensions() {
                let _ = ty.pair(SIZE, (w, h));
            }
            if let Some((num, den)) = config.input_format.frame_rate_ratio() {
                let _ = ty.pair(RATE, (num, den));
            }
            fill_video.set(V, &ty)?;
            let current = fill_video.current(V)?;
            let size = current.ratio(SIZE);
            let fps_raw = current.ratio(RATE);
            let fps = if fps_raw.0 > 0 && fps_raw.1 > 0 {
                fps_raw
            } else {
                config.input_format.frame_rate_ratio().unwrap_or((30, 1))
            };
            let stride = current.get(g(0x644b4e48_1e02_4516_b0eb_c01ca9d49ac6)) as i32;
            if size.0 < 2 || size.1 < 2 {
                return Err(format!(
                    "SDI source '{}' did not report valid picture dimensions",
                    endpoint.device.model
                ));
            }

            let mut key_video = None;
            let mut key_label = None;
            let mut key_stride = stride;
            if config.key_fill_mode.uses_external_key() {
                let key_ep = if !config.key_device.trim().is_empty() {
                    select_endpoint(&endpoints, &config.key_device).ok_or_else(|| {
                        format!(
                            "SDI key source '{}' is unavailable: no matching key SDI capture device found",
                            config.key_device
                        )
                    })?
                } else {
                    endpoints
                        .iter()
                        .find(|ep| ep.id != endpoint.id && ep.video_device.is_some())
                        .ok_or_else(|| {
                            format!(
                                "SDI key/fill mode '{}' requires a second SDI input for the key channel (only one SDI device '{}' is present)",
                                config.key_fill_mode.key(),
                                endpoint.device.model
                            )
                        })?
                };
                let key_dev = key_ep.video_device.as_ref().ok_or_else(|| {
                    format!(
                        "SDI key source '{}' has no active OS video capture endpoint",
                        key_ep.device.model
                    )
                })?;
                let kv = open_capture_device(key_dev)?;
                kv.select(ALL, false)?;
                kv.select(V, true)?;
                let kty = C::ty(VID, kind(22))?;
                let _ = kty.pair(SIZE, size);
                kv.set(V, &kty)?;
                if let Ok(kcur) = kv.current(V) {
                    key_stride = kcur.get(g(0x644b4e48_1e02_4516_b0eb_c01ca9d49ac6)) as i32;
                }
                key_label = Some(key_ep.device.model.clone());
                key_video = Some(kv);
            }

            let mut audio_channels = 2u16;
            let audio = if config.audio_channels.is_enabled() {
                if let Some(ref aud_dev) = endpoint.audio_device {
                    if let Ok(a) = open_capture_device(aud_dev) {
                        let _ = a.select(ALL, false);
                        let _ = a.select(A, true);
                        let req_ch = match &config.audio_channels {
                            SdiAudioChannelSelection::Channels(chs) => {
                                chs.iter().copied().max().unwrap_or(2).clamp(2, 16)
                            }
                            SdiAudioChannelSelection::All => 8,
                            SdiAudioChannelSelection::Off => 2,
                        };
                        let pcm = C::ty(AUD, kind(1))?;
                        let _ = pcm.u(CHANNELS, u32::from(req_ch));
                        let _ = pcm.u(HZ, 48_000);
                        let _ = pcm.u(BITS, 16);
                        if a.set(A, &pcm).is_ok() {
                            audio_channels = req_ch;
                            Some(a)
                        } else {
                            let stereo = C::ty(AUD, kind(1))?;
                            let _ = stereo.u(CHANNELS, 2);
                            let _ = stereo.u(HZ, 48_000);
                            let _ = stereo.u(BITS, 16);
                            audio_channels = 2;
                            a.set(A, &stereo).ok().map(|()| a)
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            Ok(Self {
                label: endpoint.device.model.clone(),
                key_label,
                fill_video,
                key_video,
                audio,
                size,
                stride,
                key_stride,
                fps,
                audio_channels,
                frame_index: 0,
            })
        }

        #[cfg(not(windows))]
        {
            Err(format!(
                "SDI source '{}' ({} {}) is unavailable: no live OS capture stream active on this host",
                wanted_label, endpoint.device.vendor, endpoint.device.model
            ))
        }
    }
}

impl SdiTransport for OsSdiHardwareTransport {
    fn backend_kind(&self) -> &'static str {
        "hardware"
    }

    fn device_label(&self) -> String {
        self.label.clone()
    }

    fn key_device_label(&self) -> Option<String> {
        self.key_label.clone()
    }

    fn read_sample(&mut self) -> R<Option<SdiCapturedSample>> {
        #[cfg(windows)]
        {
            use disc_os_ffi::media_mf::{A, V};
            let (sample, ts, flags) = self.fill_video.read(V)?;
            if flags & (2 | 32) != 0 {
                return Err("SDI hardware input stopped or changed its signal format".into());
            }
            if sample.is_null() {
                return Ok(None);
            }
            let pts_ms = (ts.max(0) as u64) / 10_000;
            let fill_bytes = sample.pixels(|p| unpack_mf_rgb32(p, self.size, self.stride))?;
            let key_bytes = if let Some(ref kv) = self.key_video {
                let (ks, _, kflags) = kv.read(V)?;
                if kflags & (2 | 32) != 0 {
                    return Err("SDI key input stopped or changed its signal format".into());
                }
                if ks.is_null() {
                    None
                } else {
                    Some(ks.pixels(|p| unpack_mf_rgb32(p, self.size, self.key_stride))?)
                }
            } else {
                None
            };
            let mut audio_pcm16 = Vec::new();
            if let Some(ref aud) = self.audio {
                if let Ok((asamp, _, aflags)) = aud.read(A) {
                    if aflags & (2 | 32) == 0 && !asamp.is_null() {
                        let _ = asamp.pixels(|p| {
                            if p.len() >= 2 {
                                audio_pcm16.extend(
                                    p.chunks_exact(2)
                                        .map(|c| i16::from_le_bytes([c[0], c[1]])),
                                );
                            }
                            Ok(())
                        });
                    }
                }
            }
            self.frame_index = self.frame_index.saturating_add(1);
            Ok(Some(SdiCapturedSample {
                pts_ms,
                width: self.size.0,
                height: self.size.1,
                fps_num: self.fps.0,
                fps_den: self.fps.1,
                pixel_format: SdiPixelFormat::Bgra8,
                key_pixel_format: None,
                fill_bytes,
                key_bytes,
                audio_pcm16,
                audio_channels: self.audio_channels,
                audio_sample_rate: 48_000,
                ltc_word: None,
                rp188_atc: None,
            }))
        }
        #[cfg(not(windows))]
        {
            Err(format!("SDI hardware source '{}' is unavailable on this host", self.label))
        }
    }
}

/// Real in-house broadcast SDI [`FrameSource`] supporting live OS SDI hardware
/// and recorded SDI frame/key/timecode/audio fixtures through one shared pipeline.
pub struct SdiFrameSource {
    transport: Box<dyn SdiTransport>,
    config: SdiSourceConfig,
    audio_queue: VecDeque<(u64, AudioChunk)>,
    telemetry: Arc<Mutex<SdiLiveTelemetry>>,
    record_run_frame: i64,
    last_timecode: Option<Timecode>,
    last_timecode_carrier: String,
    last_frame: Option<Frame>,
}

impl SdiFrameSource {
    /// Open an SDI source from runtime [`SdiSourceConfig`]: uses the recorded
    /// fixture transport when `fixture_path` is set, otherwise opens live OS
    /// SDI hardware via [`OsSdiHardwareTransport`].
    pub fn open(config: &SdiSourceConfig) -> R<Self> {
        let transport: Box<dyn SdiTransport> = if let Some(ref path) = config.fixture_path {
            Box::new(FixtureSdiTransport::open(
                path,
                config.key_fixture_path.as_deref(),
                config.loop_fixture,
            )?)
        } else {
            Box::new(OsSdiHardwareTransport::open(config)?)
        };
        Ok(Self::from_transport(transport, config.clone()))
    }

    /// Construct from any [`SdiTransport`] implementation (hardware or fixture).
    pub fn from_transport(transport: Box<dyn SdiTransport>, config: SdiSourceConfig) -> Self {
        let initial = SdiLiveTelemetry {
            backend: transport.backend_kind().to_owned(),
            device_label: transport.device_label(),
            key_device_label: transport.key_device_label(),
            key_fill_mode: config.key_fill_mode.key().to_owned(),
            audio_channels: config.audio_channels.key(),
            timecode_source: config.timecode_source.key().to_owned(),
            ..SdiLiveTelemetry::default()
        };
        Self {
            transport,
            config,
            audio_queue: VecDeque::new(),
            telemetry: Arc::new(Mutex::new(initial)),
            record_run_frame: 0,
            last_timecode: None,
            last_timecode_carrier: "none".into(),
            last_frame: None,
        }
    }

    pub fn telemetry(&self) -> Arc<Mutex<SdiLiveTelemetry>> {
        self.telemetry.clone()
    }

    pub fn last_timecode(&self) -> Option<Timecode> {
        self.last_timecode
    }

    pub fn last_timecode_carrier(&self) -> &str {
        &self.last_timecode_carrier
    }

    pub fn config(&self) -> &SdiSourceConfig {
        &self.config
    }

    fn resolve_timecode(&mut self, sample: &SdiCapturedSample) -> R<(Option<Timecode>, &'static str)> {
        let nominal_fps = ((u64::from(sample.fps_num) + u64::from(sample.fps_den) / 2)
            / u64::from(sample.fps_den.max(1)))
        .max(1) as u32;
        let is_ntsc_rate = sample.fps_den == 1_001 && (nominal_fps == 30 || nominal_fps == 60);
        let drop_frame = match self.config.timecode_drop_frame {
            SdiDropFrameMode::DropFrame => (30..=60).contains(&nominal_fps),
            SdiDropFrameMode::NonDropFrame => false,
            SdiDropFrameMode::Auto => {
                is_ntsc_rate || self.config.input_format.is_drop_frame_family()
            }
        };

        let decode_rp188 = |want_ltc: Option<bool>| -> Option<(Timecode, &'static str)> {
            let pkt = sample.rp188_atc.as_ref()?;
            let (kind, tc) = parse_rp188_atc(pkt).ok()?;
            match (want_ltc, kind) {
                (Some(true), Rp188PayloadType::Ltc) => Some((tc, "rp188_ltc")),
                (Some(false), Rp188PayloadType::Vitc1 | Rp188PayloadType::Vitc2) => {
                    Some((tc, "rp188_vitc"))
                }
                (None, Rp188PayloadType::Ltc) => Some((tc, "rp188_ltc")),
                (None, Rp188PayloadType::Vitc1 | Rp188PayloadType::Vitc2) => {
                    Some((tc, "rp188_vitc"))
                }
                _ => None,
            }
        };
        let decode_ltc = || -> Option<(Timecode, &'static str)> {
            let word = sample.ltc_word.as_ref()?;
            Timecode::from_ltc(word).ok().map(|tc| (tc, "ltc"))
        };

        let result = match self.config.timecode_source {
            SdiTimecodeSource::Off => (None, "off"),
            SdiTimecodeSource::Rp188Vitc => decode_rp188(Some(false))
                .or_else(|| decode_rp188(None))
                .map(|(tc, c)| (Some(tc), c))
                .unwrap_or((None, "rp188_vitc_absent")),
            SdiTimecodeSource::Rp188Ltc => decode_rp188(Some(true))
                .or_else(decode_ltc)
                .map(|(tc, c)| (Some(tc), c))
                .unwrap_or((None, "rp188_ltc_absent")),
            SdiTimecodeSource::Ltc => decode_ltc()
                .or_else(|| decode_rp188(Some(true)))
                .map(|(tc, c)| (Some(tc), c))
                .unwrap_or((None, "ltc_absent")),
            SdiTimecodeSource::RecordRun => {
                let base = self
                    .config
                    .start_timecode
                    .and_then(|tc| tc.to_frames(nominal_fps).ok())
                    .unwrap_or(0);
                let tc = Timecode::from_frames(base + self.record_run_frame, nominal_fps, drop_frame)?;
                self.record_run_frame += 1;
                (Some(tc), "record_run")
            }
            SdiTimecodeSource::FreeRun => {
                let frame_no = (sample.pts_ms.saturating_mul(u64::from(nominal_fps)) / 1_000) as i64;
                let tc = Timecode::from_frames(frame_no, nominal_fps, drop_frame)?;
                (Some(tc), "free_run")
            }
            SdiTimecodeSource::Auto => {
                if let Some((tc, c)) = decode_rp188(None).or_else(decode_ltc) {
                    (Some(tc), c)
                } else {
                    let frame_no =
                        (sample.pts_ms.saturating_mul(u64::from(nominal_fps)) / 1_000) as i64;
                    let tc = Timecode::from_frames(frame_no, nominal_fps, drop_frame)?;
                    (Some(tc), "free_run")
                }
            }
        };
        Ok(result)
    }
}

impl FrameSource for SdiFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let Some(sample) = self.transport.read_sample()? else {
            return Ok(None);
        };
        if let Some((exp_w, exp_h)) = self.config.input_format.dimensions() {
            if sample.width != exp_w || sample.height != exp_h {
                return Err(format!(
                    "SDI input format '{}' expects {}x{}, but incoming SDI signal is {}x{}",
                    self.config.input_format.key(),
                    exp_w,
                    exp_h,
                    sample.width,
                    sample.height
                ));
            }
        }
        let fill_frame = decode_sdi_plane(
            sample.pixel_format,
            &sample.fill_bytes,
            sample.width,
            sample.height,
            sample.pts_ms,
        )?;
        let key_frame = match &sample.key_bytes {
            Some(kb) => Some(decode_sdi_plane(
                sample.key_pixel_format.unwrap_or(sample.pixel_format),
                kb,
                sample.width,
                sample.height,
                sample.pts_ms,
            )?),
            None => None,
        };
        let composited = composite_key_fill_with_mode(
            key_frame.as_ref(),
            &fill_frame,
            self.config.key_fill_mode,
        )?;

        let (tc, carrier) = self.resolve_timecode(&sample)?;
        self.last_timecode = tc;
        self.last_timecode_carrier = carrier.to_owned();

        let mut active_audio_ch = 0u16;
        let mut added_samples = 0u64;
        if let Some(chunk) = extract_sdi_audio_channels(
            &sample.audio_pcm16,
            sample.audio_channels,
            sample.audio_sample_rate,
            &self.config.audio_channels,
        )? {
            active_audio_ch = chunk.channels;
            added_samples = chunk.samples.len() as u64;
            self.audio_queue.push_back((sample.pts_ms, chunk));
        }

        if let Ok(mut tel) = self.telemetry.lock() {
            tel.width = composited.width;
            tel.height = composited.height;
            tel.fps_num = sample.fps_num;
            tel.fps_den = sample.fps_den;
            tel.pixel_format = sample.pixel_format.key().to_owned();
            tel.active_audio_channels = active_audio_ch;
            tel.latest_timecode = tc;
            tel.latest_timecode_carrier = carrier.to_owned();
            tel.frames_captured = tel.frames_captured.saturating_add(1);
            tel.audio_samples_captured = tel.audio_samples_captured.saturating_add(added_samples);
            tel.signal_locked = true;
        }
        self.last_frame = Some(composited.clone());
        Ok(Some(composited))
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<AudioChunk>> {
        let mut mixed: Option<AudioChunk> = None;
        while self.audio_queue.front().is_some_and(|(p, _)| *p <= pts_ms) {
            let (_, chunk) = self.audio_queue.pop_front().expect("checked audio queue");
            if let Some(existing) = &mut mixed {
                if existing.channels == chunk.channels && existing.sample_rate == chunk.sample_rate {
                    existing.samples.extend(chunk.samples);
                }
            } else {
                mixed = Some(chunk);
            }
        }
        Ok(mixed)
    }
}

// ============================================================================
// Public CLI / RPC / MCP operation (`sdi_input`)
// ============================================================================

pub const SDI_INPUT_ACTIONS: &[&str] = &[
    "probe",
    "status",
    "configure",
    "capture_frame",
    "record",
    "create_fixture",
    "register_scene",
];

fn parse_optional_str<'a>(req: &'a Value, key: &str) -> Option<&'a str> {
    req.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn sdi_config_from_request(req: &Value) -> R<SdiSourceConfig> {
    let settings = EngineSettings::load();
    let reg = crate::engine_cli::runtime_settings().ok();
    let mut cfg = SdiSourceConfig::from_settings_and_registry(&settings.studio, reg.as_ref())?;
    if let Some(v) = req.get("device").and_then(Value::as_str) {
        cfg.device = v.trim().to_owned();
    }
    if let Some(v) = req.get("key_device").and_then(Value::as_str) {
        cfg.key_device = v.trim().to_owned();
    }
    if let Some(v) = parse_optional_str(req, "input_format") {
        cfg.input_format = SdiInputFormat::parse(v)?;
    }
    if let Some(v) = parse_optional_str(req, "key_fill_mode") {
        cfg.key_fill_mode = SdiKeyFillMode::parse(v)?;
    }
    if let Some(v) = parse_optional_str(req, "audio_channels") {
        cfg.audio_channels = SdiAudioChannelSelection::parse(v)?;
    }
    if let Some(v) = parse_optional_str(req, "timecode_source") {
        cfg.timecode_source = SdiTimecodeSource::parse(v)?;
    }
    if let Some(v) = parse_optional_str(req, "timecode_drop_frame") {
        cfg.timecode_drop_frame = SdiDropFrameMode::parse(v)?;
    }
    if let Some(v) = parse_optional_str(req, "start_timecode") {
        cfg.start_timecode = Some(Timecode::parse(v)?);
    }
    if let Some(v) = req.get("fixture_path").and_then(Value::as_str) {
        let trimmed = v.trim();
        cfg.fixture_path = (!trimmed.is_empty()).then(|| PathBuf::from(trimmed));
    }
    if let Some(v) = req.get("key_fixture_path").and_then(Value::as_str) {
        let trimmed = v.trim();
        cfg.key_fixture_path = (!trimmed.is_empty()).then(|| PathBuf::from(trimmed));
    }
    if let Some(loop_f) = req.get("loop_fixture").and_then(Value::as_bool) {
        cfg.loop_fixture = loop_f;
    }
    Ok(cfg)
}

fn config_to_json(cfg: &SdiSourceConfig) -> Value {
    json!({
        "device": cfg.device,
        "key_device": cfg.key_device,
        "input_format": cfg.input_format.key(),
        "key_fill_mode": cfg.key_fill_mode.key(),
        "audio_channels": cfg.audio_channels.key(),
        "timecode_source": cfg.timecode_source.key(),
        "timecode_drop_frame": cfg.timecode_drop_frame.key(),
        "fixture_path": cfg.fixture_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
        "key_fixture_path": cfg.key_fixture_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
    })
}

fn endpoints_to_json(endpoints: &[SdiEndpoint]) -> Vec<Value> {
    endpoints
        .iter()
        .map(|ep| {
            json!({
                "id": ep.id,
                "vendor": ep.device.vendor,
                "model": ep.device.model,
                "timecode_in": ep.device.timecode_in,
                "timecode_out": ep.device.timecode_out,
                "key_fill": ep.device.key_fill,
                "transport": ep.transport_kind,
                "has_live_video": ep.video_device.is_some(),
                "has_embedded_audio": ep.audio_device.is_some(),
                "node_path": ep.node_path,
            })
        })
        .collect()
}

fn save_bgra_png(path: &Path, frame: &Frame) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Create PNG directory: {e}"))?;
        }
    }
    let mut rgb32 = Vec::with_capacity((frame.width * frame.height) as usize);
    for px in frame.bgra.chunks_exact(4) {
        rgb32.push(((u32::from(px[2])) << 16) | ((u32::from(px[1])) << 8) | u32::from(px[0]));
    }
    let bytes = crate::snapshot_png::encode(
        frame.width as usize,
        frame.height as usize,
        &rgb32,
        &[],
    );
    fs::write(path, bytes).map_err(|e| format!("Write PNG snapshot: {e}"))
}

pub(crate) fn parse_backdrop_bgra(raw: Option<&str>) -> R<[u8; 4]> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok([0, 0, 0, 255]);
    };
    let hex = s.trim_start_matches('#');
    if hex.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&hex[0..2], 16),
            u8::from_str_radix(&hex[2..4], 16),
            u8::from_str_radix(&hex[4..6], 16),
        ) {
            return Ok([b, g, r, 255]);
        }
    }
    Err(format!(
        "Invalid SDI backdrop_color '{s}'; expected 6-digit hex RGB such as #FF00FF"
    ))
}

fn write_wav_audio(path: &Path, sample_rate: u32, channels: u16, samples: &[i16]) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Create WAV directory: {e}"))?;
        }
    }
    let float_samples: Vec<f32> = samples
        .iter()
        .map(|&s| f32::from(s) / 32768.0)
        .collect();
    let track = crate::audio_mastering::Soundtrack::new(sample_rate, usize::from(channels), float_samples);
    crate::audio_mastering::write_wave(path, &track, crate::audio_mastering::WaveFormat::Pcm16)
}

/// Dispatch the `sdi_input` operation for CLI, MCP/RPC, and GUI surfaces.
pub fn operation(request: &Value) -> R<Value> {
    let action = request
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("status")
        .to_ascii_lowercase();

    match action.as_str() {
        "probe" => {
            let endpoints = probe_sdi_endpoints();
            let cfg = sdi_config_from_request(request)?;
            let selected = select_endpoint(&endpoints, &cfg.device);
            Ok(json!({
                "action": "probe",
                "status": "ok",
                "hardware_available": !endpoints.is_empty(),
                "device_count": endpoints.len(),
                "devices": endpoints_to_json(&endpoints),
                "selected_device": selected.map(|ep| ep.device.model.clone()),
                "config": config_to_json(&cfg),
            }))
        }
        "status" => {
            let endpoints = probe_sdi_endpoints();
            let cfg = sdi_config_from_request(request)?;
            let selected = select_endpoint(&endpoints, &cfg.device);
            let fixture_ready = cfg
                .fixture_path
                .as_ref()
                .is_some_and(|p| p.is_file());
            Ok(json!({
                "action": "status",
                "status": "ok",
                "hardware_available": !endpoints.is_empty(),
                "fixture_configured": cfg.fixture_path.is_some(),
                "fixture_ready": fixture_ready,
                "device_count": endpoints.len(),
                "devices": endpoints_to_json(&endpoints),
                "selected_device": selected.map(|ep| ep.device.model.clone()),
                "config": config_to_json(&cfg),
            }))
        }
        "configure" => {
            let mut reg = crate::engine_cli::runtime_settings()?;
            use disc_library::settings_registry::{Mode, SettingValue};
            if reg.mode() != Mode::Professional {
                reg.set_mode(Mode::Professional);
            }
            if let Some(v) = request.get("device").and_then(Value::as_str) {
                reg.set_user("cap.pro.sdi_device", SettingValue::Text(v.trim().to_owned()))
                    .map_err(|e| e.to_string())?;
            }
            if let Some(v) = request.get("key_device").and_then(Value::as_str) {
                reg.set_user(
                    "cap.pro.sdi_key_device",
                    SettingValue::Text(v.trim().to_owned()),
                )
                .map_err(|e| e.to_string())?;
            }
            if let Some(v) = parse_optional_str(request, "input_format") {
                let parsed = SdiInputFormat::parse(v)?;
                reg.set_user("cap.pro.sdi_input_format", SettingValue::Text(parsed.key()))
                    .map_err(|e| e.to_string())?;
            }
            if let Some(v) = parse_optional_str(request, "key_fill_mode") {
                let parsed = SdiKeyFillMode::parse(v)?;
                reg.set_user(
                    "cap.pro.sdi_key_fill",
                    SettingValue::Bool(parsed.is_enabled()),
                )
                .map_err(|e| e.to_string())?;
                reg.set_user(
                    "cap.pro.sdi_key_fill_mode",
                    SettingValue::Text(parsed.key().to_owned()),
                )
                .map_err(|e| e.to_string())?;
            }
            if let Some(v) = parse_optional_str(request, "audio_channels") {
                let parsed = SdiAudioChannelSelection::parse(v)?;
                reg.set_user(
                    "cap.pro.sdi_audio_channels",
                    SettingValue::Text(parsed.key()),
                )
                .map_err(|e| e.to_string())?;
            }
            if let Some(v) = parse_optional_str(request, "timecode_source") {
                let parsed = SdiTimecodeSource::parse(v)?;
                reg.set_user(
                    "cap.pro.sdi_timecode",
                    SettingValue::Bool(!matches!(parsed, SdiTimecodeSource::Off)),
                )
                .map_err(|e| e.to_string())?;
                reg.set_user(
                    "cap.pro.sdi_timecode_source",
                    SettingValue::Text(parsed.key().to_owned()),
                )
                .map_err(|e| e.to_string())?;
            }
            if let Some(v) = parse_optional_str(request, "timecode_drop_frame") {
                let parsed = SdiDropFrameMode::parse(v)?;
                reg.set_user(
                    "cap.pro.sdi_timecode_drop_frame",
                    SettingValue::Text(parsed.key().to_owned()),
                )
                .map_err(|e| e.to_string())?;
            }
            if let Some(v) = request.get("fixture_path").and_then(Value::as_str) {
                reg.set_user(
                    "cap.pro.sdi_fixture_path",
                    SettingValue::Text(v.trim().to_owned()),
                )
                .map_err(|e| e.to_string())?;
            }
            if let Some(v) = request.get("key_fixture_path").and_then(Value::as_str) {
                reg.set_user(
                    "cap.pro.sdi_key_fixture_path",
                    SettingValue::Text(v.trim().to_owned()),
                )
                .map_err(|e| e.to_string())?;
            }
            reg.save_file(&crate::queue::home().join("studio.json"))
                .map_err(|e| e.to_string())?;
            let mut settings = EngineSettings::load();
            crate::screen_capture::settings::apply_studio(&mut settings, &reg)?;
            settings.save()?;
            let cfg = SdiSourceConfig::from_settings_and_registry(&settings.studio, Some(&reg))?;
            Ok(json!({
                "action": "configure",
                "status": "ok",
                "config": config_to_json(&cfg),
            }))
        }
        "create_fixture" => {
            let output_str = parse_optional_str(request, "output")
                .ok_or("create_fixture requires 'output' path")?;
            let output = PathBuf::from(output_str);
            let width = request
                .get("width")
                .and_then(Value::as_u64)
                .unwrap_or(160) as u32;
            let height = request
                .get("height")
                .and_then(Value::as_u64)
                .unwrap_or(90) as u32;
            let fps_num = request
                .get("fps_num")
                .and_then(Value::as_u64)
                .unwrap_or(30) as u32;
            let fps_den = request
                .get("fps_den")
                .and_then(Value::as_u64)
                .unwrap_or(1) as u32;
            let frames = request
                .get("frames")
                .and_then(Value::as_u64)
                .unwrap_or(15) as u32;
            if frames == 0 {
                return Err("create_fixture requires frames >= 1".into());
            }
            let pixel_format = SdiPixelFormat::parse(
                parse_optional_str(request, "pixel_format").unwrap_or("uyvy8"),
            )?;
            let include_key = request
                .get("include_key")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let audio_channels = request
                .get("embedded_audio_channels")
                .and_then(Value::as_u64)
                .unwrap_or(8) as u16;
            if audio_channels == 0 || audio_channels > 16 {
                return Err("embedded_audio_channels must be between 1 and 16".into());
            }
            let start_tc = match parse_optional_str(request, "start_timecode") {
                Some(s) => Timecode::parse(s)?,
                None => Timecode {
                    hours: 1,
                    minutes: 0,
                    seconds: 0,
                    frames: 0,
                    drop_frame: fps_den == 1_001 && (fps_num == 30_000 || fps_num == 60_000),
                },
            };
            let nominal_fps = ((u64::from(fps_num) + u64::from(fps_den) / 2)
                / u64::from(fps_den.max(1)))
            .max(1) as u32;
            let base_frame = start_tc.to_frames(nominal_fps)?;

            let header = SdiFixtureHeader {
                width,
                height,
                fps_num,
                fps_den,
                pixel_format,
                has_key_plane: include_key,
                audio_sample_rate: 48_000,
                audio_channels,
                frame_count: frames,
            };
            let mut writer = SdiFixtureWriter::create(&output, header)?;
            let separate_key = parse_optional_str(request, "key_output").map(PathBuf::from);
            let mut key_writer = match separate_key.as_ref() {
                Some(kp) => Some(SdiFixtureWriter::create(
                    kp,
                    SdiFixtureHeader {
                        width,
                        height,
                        fps_num,
                        fps_den,
                        pixel_format,
                        has_key_plane: false,
                        audio_sample_rate: 48_000,
                        audio_channels: 0,
                        frame_count: frames,
                    },
                )?),
                None => None,
            };

            let samples_per_frame =
                ((48_000u64 * u64::from(fps_den)) / u64::from(fps_num.max(1))).max(1) as usize;
            for i in 0..frames {
                let pts_ms = (u64::from(i) * 1_000 * u64::from(fps_den)) / u64::from(fps_num.max(1));
                let tc = Timecode::from_frames(base_frame + i64::from(i), nominal_fps, start_tc.drop_frame)?;
                let ltc_word = tc.to_ltc()?;
                let rp188_atc = encode_rp188_atc(Rp188PayloadType::Vitc1, &tc)?;

                // Build real broadcast color-bar + lower-third fill frame & matte key frame.
                let mut fill_bgra = Frame::new(width, height, pts_ms);
                let mut key_bgra = Frame::new(width, height, pts_ms);
                let shift = (i * 4) % width.max(1);
                for y in 0..height {
                    for x in 0..width {
                        let bx = (x + shift) % width;
                        // Vibrant broadcast graphic fill: orange/gold on left, cyan/blue on right.
                        let fill_px = if bx < width / 2 {
                            [30, 180, 240, 255]
                        } else {
                            [230, 200, 40, 255]
                        };
                        fill_bgra.set_pixel(x, y, fill_px);
                        // Key matte: lower half white (opaque), upper-left half grey (50% blend),
                        // upper-right black (fully keyed out / transparent).
                        let matte = if y >= height / 2 {
                            255u8
                        } else if x < width / 2 {
                            128u8
                        } else {
                            0u8
                        };
                        key_bgra.set_pixel(x, y, [matte, matte, matte, 255]);
                    }
                }
                let encode_plane = |frame: &Frame| -> R<Vec<u8>> {
                    match pixel_format {
                        SdiPixelFormat::Bgra8 => Ok(frame.bgra.clone()),
                        SdiPixelFormat::Uyvy8 => bgra_to_uyvy(&frame.bgra, width, height),
                        SdiPixelFormat::V210 => bgra_to_v210(&frame.bgra, width, height),
                    }
                };
                let fill_bytes = encode_plane(&fill_bgra)?;
                let key_plane_bytes = encode_plane(&key_bgra)?;

                // Generate distinct sine tones per embedded channel pair so channel selection
                // (1+2 vs 3+4 vs 5+6 vs 7+8) produces measurably distinct frequencies!
                let mut audio_pcm16 = Vec::with_capacity(samples_per_frame * usize::from(audio_channels));
                for s in 0..samples_per_frame {
                    let t = ((i as usize) * samples_per_frame + s) as f64 / 48_000.0;
                    for ch in 0..audio_channels {
                        let pair_idx = ch / 2;
                        let freq_hz = 440.0 + f64::from(pair_idx) * 220.0;
                        let amp = 0.25 * 32767.0;
                        let val = (2.0 * std::f64::consts::PI * freq_hz * t).sin() * amp;
                        audio_pcm16.push(val.round().clamp(-32767.0, 32767.0) as i16);
                    }
                }
                writer.write_frame(&SdiFixtureFrame {
                    pts_ms,
                    ltc_word: Some(ltc_word),
                    rp188_atc: Some(rp188_atc),
                    fill_bytes,
                    key_bytes: include_key.then(|| key_plane_bytes.clone()),
                    audio_pcm16,
                })?;
                if let Some(kw) = key_writer.as_mut() {
                    kw.write_frame(&SdiFixtureFrame {
                        pts_ms,
                        ltc_word: Some(ltc_word),
                        rp188_atc: Some(rp188_atc),
                        fill_bytes: key_plane_bytes,
                        key_bytes: None,
                        audio_pcm16: Vec::new(),
                    })?;
                }
            }
            let written = writer.finish()?;
            if let Some(kw) = key_writer {
                kw.finish()?;
            }
            Ok(json!({
                "action": "create_fixture",
                "status": "ok",
                "output": output.display().to_string(),
                "key_output": separate_key.as_ref().map(|p| p.display().to_string()),
                "width": width,
                "height": height,
                "fps_num": fps_num,
                "fps_den": fps_den,
                "pixel_format": pixel_format.key(),
                "include_key": include_key,
                "embedded_audio_channels": audio_channels,
                "frames": written,
                "start_timecode": start_tc.format(),
            }))
        }
        "capture_frame" => {
            let cfg = sdi_config_from_request(request)?;
            let mut source = SdiFrameSource::open(&cfg)?;
            let backdrop_hex = parse_optional_str(request, "backdrop_color");
            let backdrop_bgra = if backdrop_hex.is_some() {
                Some(parse_backdrop_bgra(backdrop_hex)?)
            } else {
                None
            };
            let frame = source
                .read_frame()?
                .ok_or("SDI source returned no video frame")?;
            let audio = source.take_audio(frame.pts_ms)?;
            let composited = if let Some(bg) = backdrop_bgra {
                let mut canvas = Frame::solid(
                    bg,
                    frame.width,
                    frame.height,
                    frame.pts_ms,
                );
                super::super::frame::blend_over(&mut canvas, &frame, 0, 0);
                canvas
            } else {
                frame.clone()
            };
            if let Some(out_str) = parse_optional_str(request, "output") {
                save_bgra_png(Path::new(out_str), &composited)?;
            }
            if let Some(aud_str) = parse_optional_str(request, "audio_output") {
                if let Some(ref chunk) = audio {
                    write_wav_audio(Path::new(aud_str), chunk.sample_rate, chunk.channels, &chunk.samples)?;
                }
            }
            let tel = source.telemetry();
            let tel = tel.lock().map_err(|_| "SDI telemetry lock poisoned")?;
            let ltc_hex = tel.latest_timecode.and_then(|tc| tc.to_ltc().ok()).map(|w| {
                w.iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            });
            Ok(json!({
                "action": "capture_frame",
                "status": "ok",
                "source_backend": tel.backend,
                "device": tel.device_label,
                "key_device": tel.key_device_label,
                "width": composited.width,
                "height": composited.height,
                "pts_ms": composited.pts_ms,
                "pixel_format": tel.pixel_format,
                "key_fill_mode": cfg.key_fill_mode.key(),
                "timecode": tel.latest_timecode.map(|tc| tc.format()),
                "timecode_carrier": tel.latest_timecode_carrier,
                "timecode_ltc_hex": ltc_hex,
                "audio_channels": audio.as_ref().map(|a| a.channels).unwrap_or(0),
                "audio_sample_rate": audio.as_ref().map(|a| a.sample_rate).unwrap_or(0),
                "audio_samples": audio.as_ref().map(|a| a.samples.len()).unwrap_or(0),
                "top_left_bgra": composited.pixel(0, 0),
                "top_right_bgra": composited.pixel(composited.width.saturating_sub(1), 0),
                "bottom_left_bgra": composited.pixel(0, composited.height.saturating_sub(1)),
                "output": parse_optional_str(request, "output"),
                "audio_output": parse_optional_str(request, "audio_output"),
            }))
        }
        "record" => {
            let output_str =
                parse_optional_str(request, "output").ok_or("record requires 'output' path")?;
            let output = PathBuf::from(output_str);
            let max_frames = request
                .get("frames")
                .and_then(Value::as_u64)
                .unwrap_or(15) as usize;
            if max_frames == 0 {
                return Err("record requires frames >= 1".into());
            }
            let bitrate_kbps = request
                .get("bitrate_kbps")
                .and_then(Value::as_u64)
                .unwrap_or(2_000)
                .max(1) as u32;
            let cfg = sdi_config_from_request(request)?;
            let mut sdi_source = SdiFrameSource::open(&cfg)?;
            let tel_handle = sdi_source.telemetry();
            let first_frame = sdi_source
                .read_frame()?
                .ok_or("SDI source produced no frames to record")?;
            let first_audio = sdi_source.take_audio(first_frame.pts_ms)?;
            let (width, height) = (first_frame.width & !1, first_frame.height & !1);
            let (fps_num, fps_den) = {
                let tel = tel_handle.lock().map_err(|_| "SDI telemetry lock poisoned")?;
                (tel.fps_num.max(1), tel.fps_den.max(1))
            };
            let nominal_fps =
                ((u64::from(fps_num) + u64::from(fps_den) / 2) / u64::from(fps_den)).max(1) as u32;

            // Build a real StudioSession with optional backdrop layer + SourceKind::Sdi overlay layer
            // so the full Studio compositor executes key/fill blending end-to-end.
            let mut engine_settings = EngineSettings::load();
            engine_settings.studio.fps = nominal_fps;
            let mut scenes = SceneSet::default_set();
            scenes.scenes[0].name = "SDI Program".into();
            scenes.scenes[0].width = width;
            scenes.scenes[0].height = height;
            let backdrop_hex = parse_optional_str(request, "backdrop_color");
            let backdrop_bgra = if backdrop_hex.is_some() {
                Some(parse_backdrop_bgra(backdrop_hex)?)
            } else {
                None
            };
            if backdrop_bgra.is_some() {
                scenes.scenes[0].layers.push(Layer::full_canvas(
                    "Backdrop",
                    SourceSpec {
                        kind: SourceKind::Color,
                        id: "backdrop".into(),
                    },
                    width,
                    height,
                ));
            }
            scenes.scenes[0].layers.push(Layer::full_canvas(
                "SDI Input",
                SourceSpec {
                    kind: SourceKind::Sdi,
                    id: "sdi:active".into(),
                },
                width,
                height,
            ));

            // Re-inject the already-read first frame in front of the live SdiFrameSource
            // so frame 0 is never dropped while keeping a single SdiFrameSource instance.
            let eof = Arc::new(AtomicBool::new(false));
            struct PrefetchedSdi {
                first_frame: Option<Frame>,
                first_audio: Option<AudioChunk>,
                inner: SdiFrameSource,
                eof: Arc<AtomicBool>,
            }
            impl FrameSource for PrefetchedSdi {
                fn read_frame(&mut self) -> R<Option<Frame>> {
                    if let Some(f) = self.first_frame.take() {
                        return Ok(Some(f));
                    }
                    let next = self.inner.read_frame()?;
                    if next.is_none() {
                        self.eof.store(true, Ordering::SeqCst);
                    }
                    Ok(next)
                }
                fn take_audio(&mut self, pts_ms: u64) -> R<Option<AudioChunk>> {
                    if let Some(a) = self.first_audio.take() {
                        return Ok(Some(a));
                    }
                    self.inner.take_audio(pts_ms)
                }
            }

            let mut session = StudioSession::new(&engine_settings, scenes)?;
            session.track_sdi_telemetry(tel_handle.clone());
            if let Some(bg) = backdrop_bgra {
                session.registry_mut().register(
                    "backdrop",
                    Box::new(ColorSource {
                        color: bg,
                        width,
                        height,
                        pts_ms: 0,
                    }),
                );
            }
            session.registry_mut().register(
                "sdi:active",
                Box::new(PrefetchedSdi {
                    first_frame: Some(first_frame),
                    first_audio,
                    inner: sdi_source,
                    eof: eof.clone(),
                }),
            );

            let mut rgb_frames: Vec<Vec<u8>> = Vec::with_capacity(max_frames);
            let mut audio_samples_f32: Vec<f32> = Vec::new();
            let mut audio_rate = 48_000u32;
            let mut audio_ch = 0usize;
            let mut start_tc: Option<String> = None;
            let mut end_tc: Option<String> = None;
            let mut last_canvas: Option<Frame> = None;

            for idx in 0..max_frames {
                let pts_ms = (idx as u64 * 1_000 * u64::from(fps_den)) / u64::from(fps_num);
                let step_result = session.step(pts_ms, None)?;
                if eof.load(Ordering::SeqCst) {
                    break;
                }
                let canvas = step_result.canvas;
                let mut rgb = Vec::with_capacity((width * height * 3) as usize);
                for px in canvas.bgra.chunks_exact(4) {
                    rgb.extend_from_slice(&[px[2], px[1], px[0]]);
                }
                rgb_frames.push(rgb);
                last_canvas = Some(canvas);

                if let Some(src) = session.registry_mut().get_mut("sdi:active") {
                    if let Some(chunk) = src.take_audio(pts_ms.saturating_add(1_000))? {
                        audio_rate = chunk.sample_rate;
                        audio_ch = usize::from(chunk.channels);
                        audio_samples_f32
                            .extend(chunk.samples.into_iter().map(|s| f32::from(s) / 32768.0));
                    }
                }
                if let Ok(tel) = tel_handle.lock() {
                    if let Some(tc) = tel.latest_timecode {
                        let fmt = tc.format();
                        if start_tc.is_none() {
                            start_tc = Some(fmt.clone());
                        }
                        end_tc = Some(fmt);
                    }
                }
            }
            session.finish()?;

            let mut audio_tracks = Vec::new();
            let is_mkv = output
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("mkv"));
            if audio_ch > 0 && !audio_samples_f32.is_empty() {
                let raw_track = crate::audio_mastering::Soundtrack::new(
                    audio_rate,
                    audio_ch,
                    audio_samples_f32,
                );
                let playable = if is_mkv || matches!(raw_track.channels, 1 | 2 | 6) {
                    raw_track
                } else {
                    crate::audio_mastering::fold_to_channels(
                        &raw_track,
                        2,
                        crate::audio_mastering::LowFrequencyRouting::Drop,
                    )
                };
                if let Some(aud_out) = parse_optional_str(request, "audio_output") {
                    crate::audio_mastering::write_wave(
                        Path::new(aud_out),
                        &playable,
                        crate::audio_mastering::WaveFormat::Pcm16,
                    )?;
                }
                audio_tracks.push(playable);
            }

            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| format!("Create output dir: {e}"))?;
                }
            }
            if output.exists() {
                let _ = fs::remove_file(&output);
            }
            let frames_recorded = rgb_frames.len();
            let recorded_audio_ch = audio_tracks.first().map(|t| t.channels).unwrap_or(0);
            if is_mkv {
                use crate::media_pipeline::{
                    color, h264::RealH264Encoder, mkv::{self, MkvAudioTrack, MkvPacket, MkvVideoTrack},
                };
                let mut enc = RealH264Encoder::new(
                    width as usize,
                    height as usize,
                    nominal_fps,
                    bitrate_kbps,
                );
                let topology = crate::media_pipeline::active_topology(false);
                let mut v_packets = Vec::with_capacity(rgb_frames.len());
                let dur_ms = (1_000u64 * u64::from(fps_den)) / u64::from(fps_num.max(1));
                for (idx, rgb) in rgb_frames.iter().enumerate() {
                    let (y, u, v) = color::rgb24_to_yuv420p(rgb, width as usize, height as usize)?;
                    let ts_ms = (idx as u64 * 1_000 * u64::from(fps_den)) / u64::from(fps_num.max(1));
                    let (encoded, _) = enc.encode_yuv420p(&topology, &y, &u, &v, ts_ms * 1_000, idx == 0);
                    v_packets.push(MkvPacket {
                        timestamp_ms: ts_ms,
                        duration_ms: dur_ms.max(1),
                        keyframe: encoded.keyframe,
                        data: encoded.avcc_sample,
                    });
                }
                let mkv_video = MkvVideoTrack {
                    codec_id: "V_MPEG4/ISO/AVC".to_owned(),
                    codec_private: enc.avcc_record(),
                    width,
                    height,
                    fps: (fps_num, fps_den),
                    packets: v_packets,
                };
                let mut mkv_audio = Vec::new();
                for tr in &audio_tracks {
                    let mut pcm_bytes = Vec::with_capacity(tr.samples.len() * 2);
                    for &s in &tr.samples {
                        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                        pcm_bytes.extend_from_slice(&q.to_le_bytes());
                    }
                    let frame_bytes = tr.channels * 2;
                    let chunk_frames = (tr.sample_rate as usize / 25).max(1);
                    let chunk_bytes = chunk_frames * frame_bytes;
                    let mut a_packets = Vec::new();
                    for (ci, block) in pcm_bytes.chunks(chunk_bytes).enumerate() {
                        let n_frames = block.len() / frame_bytes;
                        let ts_ms = (ci as u64 * chunk_frames as u64 * 1_000) / u64::from(tr.sample_rate.max(1));
                        let a_dur_ms = ((n_frames as u64 * 1_000) / u64::from(tr.sample_rate.max(1))).max(1);
                        a_packets.push(MkvPacket {
                            timestamp_ms: ts_ms,
                            duration_ms: a_dur_ms,
                            keyframe: true,
                            data: block.to_vec(),
                        });
                    }
                    mkv_audio.push(MkvAudioTrack {
                        codec_id: "A_PCM/INT/LIT".to_owned(),
                        codec_private: Vec::new(),
                        sample_rate: tr.sample_rate,
                        channels: tr.channels,
                        bit_depth: 16,
                        language: *b"und",
                        name: String::new(),
                        default_track: true,
                        codec_delay_ns: 0,
                        packets: a_packets,
                    });
                }
                mkv::write_mkv(&output, Some(&mkv_video), &mkv_audio)?;
            } else {
                let clip = crate::footage::Clip {
                    width: width as usize,
                    height: height as usize,
                    fps: (fps_num, fps_den),
                    frames: rgb_frames,
                    audio: audio_tracks,
                };
                // Pure playback-only metadata: no watermarks, geodata, or encoder strings.
                crate::footage::write(&output, &clip, bitrate_kbps)?;
            }
            let audit = crate::output_audit::audit_file(&output)?;
            let tel = tel_handle.lock().map_err(|_| "SDI telemetry lock poisoned")?;
            Ok(json!({
                "action": "record",
                "status": "ok",
                "output": output.display().to_string(),
                "source_backend": tel.backend,
                "device": tel.device_label,
                "key_device": tel.key_device_label,
                "width": width,
                "height": height,
                "fps_num": fps_num,
                "fps_den": fps_den,
                "frames_recorded": frames_recorded,
                "key_fill_mode": cfg.key_fill_mode.key(),
                "audio_channels": recorded_audio_ch,
                "input_audio_channels": audio_ch,
                "start_timecode": start_tc,
                "end_timecode": end_tc,
                "timecode_carrier": tel.latest_timecode_carrier,
                "metadata_clean": audit.clean,
                "top_right_bgra": last_canvas.as_ref().map(|f| f.pixel(width.saturating_sub(1), 0)),
                "bottom_left_bgra": last_canvas.as_ref().map(|f| f.pixel(0, height.saturating_sub(1))),
            }))
        }
        "register_scene" => {
            let cfg = sdi_config_from_request(request)?;
            let scene_name = parse_optional_str(request, "scene");
            let layer_name = parse_optional_str(request, "layer").unwrap_or("SDI Input");
            let source_id = if let Some(explicit) = parse_optional_str(request, "source_id") {
                explicit.to_owned()
            } else {
                let mut id = if let Some(ref fp) = cfg.fixture_path {
                    let mut base = format!("sdi:fixture:{}", fp.display());
                    if let Some(ref kp) = cfg.key_fixture_path {
                        base.push_str(&format!("|key={}", kp.display()));
                    }
                    base
                } else if !cfg.device.is_empty() {
                    format!("sdi:{}", cfg.device)
                } else {
                    "sdi:0".to_owned()
                };
                if !cfg.key_device.is_empty() {
                    id.push_str(&format!("|key_device={}", cfg.key_device));
                }
                id.push_str(&format!(
                    "|mode={}|audio={}|tc={}",
                    cfg.key_fill_mode.key(),
                    cfg.audio_channels.key(),
                    cfg.timecode_source.key()
                ));
                if cfg.input_format != SdiInputFormat::Auto {
                    id.push_str(&format!("|format={}", cfg.input_format.key()));
                }
                if cfg.timecode_drop_frame != SdiDropFrameMode::Auto {
                    id.push_str(&format!("|drop_frame={}", cfg.timecode_drop_frame.key()));
                }
                if cfg.loop_fixture {
                    id.push_str("|loop=1");
                }
                id
            };
            let mut set = SceneSet::load_or_default()?;
            let target_idx = if let Some(name) = scene_name {
                set.scenes
                    .iter()
                    .position(|s| s.name.eq_ignore_ascii_case(name))
                    .ok_or_else(|| format!("Studio scene '{name}' does not exist"))?
            } else {
                set.active
            };
            let scene = &mut set.scenes[target_idx];
            if let Some(existing) = scene
                .layers
                .iter_mut()
                .find(|l| l.name.eq_ignore_ascii_case(layer_name))
            {
                existing.source = SourceSpec {
                    kind: SourceKind::Sdi,
                    id: source_id.clone(),
                };
                existing.visible = true;
            } else {
                scene.layers.push(Layer::full_canvas(
                    layer_name,
                    SourceSpec {
                        kind: SourceKind::Sdi,
                        id: source_id.clone(),
                    },
                    scene.width,
                    scene.height,
                ));
            }
            set.save()?;
            Ok(json!({
                "action": "register_scene",
                "status": "ok",
                "scene": set.scenes[target_idx].name,
                "layer": layer_name,
                "source_kind": "sdi",
                "source_id": source_id,
                "layers": set.scenes[target_idx].layers.len(),
            }))
        }
        other => Err(format!(
            "The SDI input operation has no {other} action: probe, status, configure, capture_frame, record, create_fixture or register_scene."
        )),
    }
}

/// Pick the device the settings name out of the probed list: an exact vendor
/// match first, then a substring match either way, then the model name. An
/// empty preference takes the first device. A named device that is not there
/// is refused rather than silently swapped.
pub fn select_device(devices: &[SdiDevice], preferred: &str) -> Option<usize> {
    if devices.is_empty() {
        return None;
    }
    let preferred = preferred.trim();
    if preferred.is_empty() {
        return Some(0);
    }
    let lower = preferred.to_ascii_lowercase();
    devices
        .iter()
        .position(|device| device.vendor.to_ascii_lowercase() == lower)
        .or_else(|| {
            devices.iter().position(|device| {
                let vendor = device.vendor.to_ascii_lowercase();
                vendor.contains(&lower) || lower.contains(&vendor)
            })
        })
        .or_else(|| {
            devices
                .iter()
                .position(|device| device.model.to_ascii_lowercase().contains(&lower))
        })
}

/// The SDI surface the Studio mode works against: what was probed and
/// what the settings selected.
pub struct SdiSurface {
    pub devices: Vec<SdiDevice>,
    pub selected: Option<usize>,
}

impl SdiSurface {
    /// Probe the platform and apply the user's device preference.
    pub fn probe(preferred: &str) -> Self {
        let devices = probe_sdi_devices();
        let selected = select_device(&devices, preferred);
        Self { devices, selected }
    }

    pub fn selected_device(&self) -> Option<&SdiDevice> {
        self.selected.and_then(|index| self.devices.get(index))
    }

    /// Whether the selected device can carry timecode in either direction.
    pub fn timecode_available(&self) -> bool {
        self.selected_device()
            .map(|device| device.timecode_in || device.timecode_out)
            .unwrap_or(false)
    }

    /// Whether the selected device carries paired key and fill signals.
    pub fn key_fill_available(&self) -> bool {
        self.selected_device()
            .map(|device| device.key_fill)
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(vendor: &str, model: &str, tc_in: bool, tc_out: bool, key_fill: bool) -> SdiDevice {
        SdiDevice {
            vendor: vendor.into(),
            model: model.into(),
            timecode_in: tc_in,
            timecode_out: tc_out,
            key_fill,
        }
    }

    #[test]
    fn non_drop_frame_timecode_counts_plainly() {
        let tc = Timecode {
            hours: 1,
            minutes: 2,
            seconds: 3,
            frames: 4,
            drop_frame: false,
        };
        assert_eq!(tc.to_frames(30).unwrap(), (1 * 3600 + 2 * 60 + 3) * 30 + 4);
        // 01:02:03.04 at 30 fps is frame 111694.
        let back = Timecode::from_frames(111_694, 30, false).unwrap();
        assert_eq!(back, tc);
        // The one-hour anchor: 108000 frames non-drop.
        let hour = Timecode::from_frames(108_000, 30, false).unwrap();
        assert_eq!((hour.hours, hour.minutes, hour.seconds, hour.frames), (1, 0, 0, 0));
        assert!(!hour.drop_frame);
        assert_eq!(hour.format(), "01:00:00.00");
    }

    #[test]
    fn drop_frame_timecode_hits_the_known_anchors() {
        // The first frame of minute 1 is real frame 1800 and labels ;02.
        let tc = Timecode {
            hours: 0,
            minutes: 1,
            seconds: 0,
            frames: 2,
            drop_frame: true,
        };
        assert_eq!(tc.to_frames(30).unwrap(), 1_800);
        // The last frame of minute 0 is 1799.
        let last = Timecode {
            hours: 0,
            minutes: 0,
            seconds: 59,
            frames: 29,
            drop_frame: true,
        };
        assert_eq!(last.to_frames(30).unwrap(), 1_799);
        // One hour of real time is 107892 frames drop-frame.
        let hour = Timecode {
            hours: 1,
            minutes: 0,
            seconds: 0,
            frames: 0,
            drop_frame: true,
        };
        assert_eq!(hour.to_frames(30).unwrap(), 107_892);
        // And back: 107892 frames label 01:00:00;00.
        let back = Timecode::from_frames(107_892, 30, true).unwrap();
        assert_eq!(back, hour);
        assert_eq!(back.format(), "01:00:00;00");
        // The skip inside minute 2: real frame 3598 labels 00:02:00;02.
        let two = Timecode::from_frames(3_598, 30, true).unwrap();
        assert_eq!(two.format(), "00:02:00;02");
        assert_eq!(two.to_frames(30).unwrap(), 3_598);
    }

    #[test]
    fn drop_frame_round_trips_every_frame_of_an_hour() {
        // Every real frame of one hour survives the label round trip at
        // 30 fps, and every label in the hour maps back to its own frame.
        for frames in 0..107_892i64 {
            let tc = Timecode::from_frames(frames, 30, true).unwrap();
            assert_eq!(tc.to_frames(30).unwrap(), frames, "frame {frames}");
        }
        // The 60 fps family drops four per minute; its one-hour anchor is
        // 215784 frames.
        let hour = Timecode {
            hours: 1,
            minutes: 0,
            seconds: 0,
            frames: 0,
            drop_frame: true,
        };
        assert_eq!(hour.to_frames(60).unwrap(), 215_784);
        let back = Timecode::from_frames(215_784, 60, true).unwrap();
        assert_eq!(back, hour);
        // Spot-check the 60 fps round trip across the first minutes.
        for frames in 0..20_000i64 {
            let tc = Timecode::from_frames(frames, 60, true).unwrap();
            assert_eq!(tc.to_frames(60).unwrap(), frames, "60fps frame {frames}");
        }
    }

    #[test]
    fn timecode_validation_refuses_impossible_labels() {
        let mut tc = Timecode::zero(false);
        assert!(tc.validate(30).is_ok());
        tc.minutes = 60;
        assert!(tc.validate(30).is_err());
        tc.minutes = 0;
        tc.seconds = 60;
        assert!(tc.validate(30).is_err());
        tc.seconds = 0;
        tc.frames = 30;
        assert!(tc.validate(30).is_err(), "frame 30 does not exist at 30 fps");
        tc.frames = 29;
        assert!(tc.validate(60).is_ok());
        // Drop frame needs the 29.97/59.94 family.
        tc.drop_frame = true;
        assert!(tc.validate(25).is_err());
        assert!(tc.validate(30).is_ok());
        assert!(Timecode::from_frames(-1, 30, false).is_err());
        assert_eq!(Timecode::drops_per_minute(30).unwrap(), 2);
        assert_eq!(Timecode::drops_per_minute(60).unwrap(), 4);
        assert!(Timecode::drops_per_minute(25).is_err());
    }

    #[test]
    fn ltc_words_round_trip_with_their_flags() {
        let tc = Timecode {
            hours: 12,
            minutes: 34,
            seconds: 56,
            frames: 7,
            drop_frame: true,
        };
        let word = tc.to_ltc().unwrap();
        let back = Timecode::from_ltc(&word).unwrap();
        assert_eq!(back, tc);
        // The BCD layout: each field is tens and units in separate nibbles.
        assert_eq!(word[0], 0x07, "frames 07 packs as 0x07");
        assert_eq!(word[2], 0x56, "seconds 56 packs as tens 5, units 6");
        assert_eq!(word[4], 0x34);
        assert_eq!(word[6], 0x12);
        assert_eq!(word[8] & 0x01, 1, "the drop-frame flag rides in the word");
        // Non-BCD garbage is refused.
        let mut bad = word;
        bad[0] = 0x1A;
        assert!(Timecode::from_ltc(&bad).is_err());
        // A label whose frames field exceeds the BCD carry is refused.
        let wide = Timecode {
            hours: 0,
            minutes: 0,
            seconds: 0,
            frames: 100,
            drop_frame: false,
        };
        assert!(wide.to_ltc().is_err());
    }

    #[test]
    fn key_fill_composites_the_matte() {
        let mut key = Frame::new(4, 4, 42);
        // Left half white key, right half black key.
        for y in 0..4 {
            for x in 0..2 {
                key.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        let fill = Frame::solid([10, 200, 50, 255], 4, 4, 42);
        let out = composite_key_fill(&key, &fill).unwrap();
        assert_eq!(out.pts_ms, 42, "the composite carries the key's timestamp");
        // White key shows the fill untouched.
        assert_eq!(out.pixel(0, 0), [10, 200, 50, 255]);
        // Black key shows black.
        assert_eq!(out.pixel(3, 0), [0, 0, 0, 255]);
        // A grey key blends linearly.
        let half = Frame::solid([128, 128, 128, 255], 4, 4, 0);
        let out = composite_key_fill(&half, &fill).unwrap();
        let blended = out.pixel(0, 0);
        assert!(blended[1] > 80 && blended[1] < 120, "grey matte halved the fill: {blended:?}");
        // Mismatched geometry is refused.
        let small = Frame::solid([0, 0, 0, 255], 2, 2, 0);
        assert!(composite_key_fill(&key, &small).is_err());
    }

    #[test]
    fn device_selection_follows_the_preference() {
        let devices = vec![
            device("Interface A", "SDI interface A", true, true, true),
            device("Interface B", "SDI interface B", true, true, true),
        ];
        // Empty preference: the first device.
        assert_eq!(select_device(&devices, ""), Some(0));
        assert_eq!(select_device(&devices, "   "), Some(0));
        // Exact vendor match.
        assert_eq!(select_device(&devices, "Interface B"), Some(1));
        assert_eq!(select_device(&devices, "interface a"), Some(0));
        // Substring match either way.
        assert_eq!(select_device(&devices, "terface b"), Some(1));
        assert_eq!(select_device(&devices, "no such card"), None);
        // Model name match.
        assert_eq!(select_device(&devices, "sdi interface"), Some(0));
        // A named device that is absent is refused, not swapped.
        assert_eq!(select_device(&devices, "unknown-card"), None);
        // No devices at all: nothing to select.
        assert_eq!(select_device(&[], "anything"), None);
    }

    #[test]
    fn sdi_surface_probes_and_reports_capabilities() {
        // On a machine without SDI hardware the probe comes back empty and
        // nothing is selected; with hardware the first device is the default.
        let surface = SdiSurface::probe("");
        if surface.devices.is_empty() {
            assert_eq!(surface.selected, None);
            assert!(!surface.timecode_available());
            assert!(!surface.key_fill_available());
        } else {
            assert!(surface.selected.is_some());
        }
        // A named-but-absent device selects nothing even with hardware.
        let surface = SdiSurface::probe("nonexistent-vendor-xyz");
        assert_eq!(surface.selected, None);
    }

    #[test]
    fn rp188_atc_packets_round_trip_and_reject_corruption() {
        let tc = Timecode {
            hours: 14,
            minutes: 27,
            seconds: 53,
            frames: 19,
            drop_frame: true,
        };
        for kind in [
            Rp188PayloadType::Ltc,
            Rp188PayloadType::Vitc1,
            Rp188PayloadType::Vitc2,
        ] {
            let pkt = encode_rp188_atc(kind, &tc).unwrap();
            let (decoded_kind, decoded_tc) = parse_rp188_atc(&pkt).unwrap();
            assert_eq!(decoded_kind, kind);
            assert_eq!(decoded_tc, tc);
            let mut bad = pkt;
            bad[3] ^= 0x01;
            assert!(parse_rp188_atc(&bad).is_err(), "corrupted checksum must fail");
        }
        assert_eq!(Timecode::parse("01:02:03;04").unwrap().drop_frame, true);
        assert_eq!(Timecode::parse("01:02:03.04").unwrap().drop_frame, false);
    }

    #[test]
    fn uyvy8_and_v210_10bit_sdi_rasters_round_trip_color() {
        let (w, h) = (12u32, 4u32);
        let mut src = Frame::new(w, h, 0);
        for y in 0..h {
            for x in 0..w {
                let px = if x < 6 {
                    [40, 200, 60, 255]
                } else {
                    [220, 60, 180, 255]
                };
                src.set_pixel(x, y, px);
            }
        }
        let uyvy = bgra_to_uyvy(&src.bgra, w, h).unwrap();
        let back_u = Frame::from_bgra(w, h, 0, uyvy_to_bgra(&uyvy, w, h).unwrap()).unwrap();
        assert!((back_u.pixel(2, 1)[1] as i32 - 200).abs() <= 4);
        assert!((back_u.pixel(9, 1)[0] as i32 - 220).abs() <= 4);

        let v210 = bgra_to_v210(&src.bgra, w, h).unwrap();
        assert_eq!(v210.len(), v210_stride_bytes(w) * h as usize);
        let back_v = Frame::from_bgra(w, h, 0, v210_to_bgra(&v210, w, h).unwrap()).unwrap();
        assert!((back_v.pixel(2, 1)[1] as i32 - 200).abs() <= 4);
        assert!((back_v.pixel(9, 1)[0] as i32 - 220).abs() <= 4);
    }

    #[test]
    fn key_fill_modes_composite_over_studio_backdrop() {
        let mut key = Frame::new(4, 4, 10);
        for y in 0..4 {
            for x in 0..2 {
                key.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        let fill = Frame::solid([10, 200, 50, 255], 4, 4, 10);
        let straight = composite_key_fill_with_mode(
            Some(&key),
            &fill,
            SdiKeyFillMode::ExternalKeyFill,
        )
        .unwrap();
        let mut canvas = Frame::solid([100, 20, 200, 255], 4, 4, 10);
        super::super::super::frame::blend_over(&mut canvas, &straight, 0, 0);
        // White key left side shows fill; black key right side reveals backdrop!
        assert_eq!(canvas.pixel(0, 0), [10, 200, 50, 255]);
        assert_eq!(canvas.pixel(3, 0), [100, 20, 200, 255]);

        // Inverted key reverses which half shows fill vs backdrop.
        let inverted = composite_key_fill_with_mode(
            Some(&key),
            &fill,
            SdiKeyFillMode::ExternalKeyInverted,
        )
        .unwrap();
        let mut canvas2 = Frame::solid([100, 20, 200, 255], 4, 4, 10);
        super::super::super::frame::blend_over(&mut canvas2, &inverted, 0, 0);
        assert_eq!(canvas2.pixel(0, 0), [100, 20, 200, 255]);
        assert_eq!(canvas2.pixel(3, 0), [10, 200, 50, 255]);
    }

    #[test]
    fn embedded_sdi_audio_channel_extraction_selects_requested_pairs() {
        // 4 frames x 8 embedded channels: each channel carries (ch_num * 1000).
        let mut interleaved = Vec::new();
        for _ in 0..4 {
            for ch in 1..=8i16 {
                interleaved.push(ch * 1000);
            }
        }
        let pair2 = extract_sdi_audio_channels(
            &interleaved,
            8,
            48_000,
            &SdiAudioChannelSelection::parse("3+4").unwrap(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(pair2.channels, 2);
        assert_eq!(&pair2.samples[..4], &[3000, 4000, 3000, 4000]);

        let muted = extract_sdi_audio_channels(
            &interleaved,
            8,
            48_000,
            &SdiAudioChannelSelection::Off,
        )
        .unwrap();
        assert!(muted.is_none());
    }

    #[test]
    fn sdi_frame_source_streams_fixture_with_key_fill_timecode_and_audio() {
        let dir = std::env::temp_dir().join(format!(
            "dl-sdi-unit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let fix = dir.join("sample.sdifix");
        let created = operation(&json!({
            "action": "create_fixture",
            "output": fix.display().to_string(),
            "width": 16,
            "height": 8,
            "frames": 4,
            "pixel_format": "v210",
            "include_key": true,
            "embedded_audio_channels": 8,
            "start_timecode": "01:00:00.00"
        }))
        .unwrap();
        assert_eq!(created["frames"], 4);

        let cfg = SdiSourceConfig {
            fixture_path: Some(fix.clone()),
            key_fill_mode: SdiKeyFillMode::ExternalKeyFill,
            audio_channels: SdiAudioChannelSelection::parse("3+4").unwrap(),
            timecode_source: SdiTimecodeSource::Rp188Vitc,
            ..SdiSourceConfig::default()
        };
        let mut src = SdiFrameSource::open(&cfg).unwrap();
        let f0 = src.read_frame().unwrap().unwrap();
        assert_eq!((f0.width, f0.height), (16, 8));
        assert_eq!(f0.pixel(15, 0)[3], 0, "top-right key matte is black -> transparent");
        assert_eq!(f0.pixel(0, 7)[3], 255, "bottom-left key matte is white -> opaque");
        assert_eq!(src.last_timecode().unwrap().format(), "01:00:00.00");
        assert_eq!(src.last_timecode_carrier(), "rp188_vitc");
        let aud = src.take_audio(f0.pts_ms).unwrap().unwrap();
        assert_eq!(aud.channels, 2);
        assert_eq!(aud.sample_rate, 48_000);
        assert!(!aud.samples.is_empty());

        let f1 = src.read_frame().unwrap().unwrap();
        assert_eq!(src.last_timecode().unwrap().format(), "01:00:00.01");
        assert!(f1.pts_ms > f0.pts_ms);

        // Missing hardware with no fixture returns a clear scoped error.
        if probe_sdi_endpoints().is_empty() {
            let err = SdiFrameSource::open(&SdiSourceConfig {
                device: "DeckLink99".into(),
                ..SdiSourceConfig::default()
            })
            .err()
            .expect("must fail truthfully when no SDI hardware exists");
            assert!(err.contains("SDI source") && err.contains("unavailable"), "{err}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mixed_pixel_format_dual_link_key_fill_and_eof_stop_work_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "dl-sdi-mixed-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let fill_v210 = dir.join("fill_v210.sdifix");
        let key_uyvy_dummy_fill = dir.join("dummy_fill_uyvy.sdifix");
        let key_uyvy = dir.join("key_uyvy.sdifix");

        operation(&json!({
            "action": "create_fixture",
            "output": fill_v210.display().to_string(),
            "width": 32,
            "height": 16,
            "frames": 4,
            "pixel_format": "v210",
            "include_key": false,
            "embedded_audio_channels": 8,
            "start_timecode": "01:00:00.00"
        }))
        .unwrap();
        operation(&json!({
            "action": "create_fixture",
            "output": key_uyvy_dummy_fill.display().to_string(),
            "key_output": key_uyvy.display().to_string(),
            "width": 32,
            "height": 16,
            "frames": 4,
            "pixel_format": "uyvy8",
            "include_key": false,
            "embedded_audio_channels": 2,
            "start_timecode": "01:00:00.00"
        }))
        .unwrap();

        // v210 fill paired with uyvy8 key fixture must decode each plane with its own pixel format.
        let cap = operation(&json!({
            "action": "capture_frame",
            "key_fill_mode": "external_key_fill",
            "audio_channels": "1+2",
            "fixture_path": fill_v210.display().to_string(),
            "key_fixture_path": key_uyvy.display().to_string(),
            "backdrop_color": "#00FF00"
        }))
        .unwrap();
        assert_eq!(cap["top_right_bgra"], json!([0, 255, 0, 255]));

        // Non-looping record stops cleanly at stream EOF instead of appending blank frames,
        // and reports truthful folded MP4 audio channels alongside input_audio_channels.
        let mp4_out = dir.join("eof_folded.mp4");
        let rec = operation(&json!({
            "action": "record",
            "output": mp4_out.display().to_string(),
            "frames": 20,
            "bitrate_kbps": 800,
            "key_fill_mode": "external_key_fill",
            "audio_channels": "1-8",
            "fixture_path": fill_v210.display().to_string(),
            "key_fixture_path": key_uyvy.display().to_string(),
            "loop_fixture": false
        }))
        .unwrap();
        assert_eq!(rec["frames_recorded"], 4, "must stop at non-looping fixture EOF");
        assert_eq!(rec["audio_channels"], 2, "MP4 folds 8ch to 2ch truthfully");
        assert_eq!(rec["input_audio_channels"], 8);

        // Invalid backdrop_color is refused cleanly.
        assert!(parse_backdrop_bgra(Some("not-hex")).is_err());

        // Hardware + fixture source_id round-trip preserves format, key_device, drop_frame, loop.
        let mut cfg = SdiSourceConfig::default();
        cfg.apply_source_id(
            "sdi:DeckLink Duo 2|key_device=DeckLink Duo 2 (2)|mode=premultiplied_key_fill|audio=3+4|format=1080p59.94|tc=rp188_vitc|drop_frame=drop_frame|loop=1",
        )
        .unwrap();
        assert_eq!(cfg.device, "DeckLink Duo 2");
        assert_eq!(cfg.key_device, "DeckLink Duo 2 (2)");
        assert_eq!(cfg.key_fill_mode, SdiKeyFillMode::PremultipliedKeyFill);
        assert_eq!(cfg.audio_channels.key(), "3+4");
        assert_eq!(cfg.input_format, SdiInputFormat::Hd1080p5994);
        assert_eq!(cfg.timecode_source, SdiTimecodeSource::Rp188Vitc);
        assert_eq!(cfg.timecode_drop_frame, SdiDropFrameMode::DropFrame);
        assert!(cfg.loop_fixture);

        // Explicit UserOverride empty string in SettingsRegistry clears stale EngineSettings values.
        let mut studio = StudioSettings::default();
        studio.sdi_device = "OldCard".into();
        studio.sdi_fixture_path = "/old/fixture.sdifix".into();
        studio.sdi_key_fill = false;
        let mut reg = disc_library::settings_registry::SettingsRegistry::new();
        reg.set_mode(disc_library::settings_registry::Mode::Professional);
        reg.set_user(
            "cap.pro.sdi_fixture_path",
            disc_library::settings_registry::SettingValue::Text(String::new()),
        )
        .unwrap();
        reg.set_user(
            "cap.pro.sdi_key_fill_mode",
            disc_library::settings_registry::SettingValue::Text("external_key_inverted".into()),
        )
        .unwrap();
        let resolved = SdiSourceConfig::from_settings_and_registry(&studio, Some(&reg)).unwrap();
        assert_eq!(resolved.fixture_path, None, "explicit user clear must override EngineSettings");
        assert_eq!(resolved.key_fill_mode, SdiKeyFillMode::ExternalKeyInverted);

        let _ = fs::remove_dir_all(&dir);
    }
}
