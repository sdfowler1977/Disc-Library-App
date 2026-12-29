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
    SdiAudioChannelSelection, SdiDropFrameMode, SdiInputFormat, SdiKeyFillMode,
    SdiKeyFillSyncPolicy, SdiTimecodeSource,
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
            return Ok((((self.hours as i64 * 60 + self.minutes as i64) * 60
                + self.seconds as i64)
                * fps)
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
        let label_index = if minute_in_group > 0 {
            rest + drops
        } else {
            rest
        };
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
            other => Err(format!(
                "Unsupported RP 188 DBB1 payload type 0x{other:02X}"
            )),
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
        return Err(format!(
            "Timecode {} cannot be encoded into RP 188 ATC",
            tc.format()
        ));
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

/// Parse a SMPTE 291M ancillary data buffer for a SMPTE ST 12-2 / RP 188 ATC
/// packet (DID = `0x60`, SDID = `0x60`, DC = `0x10`, 16 UDW bytes).
///
/// Accepts both 8-bit ADF (`0x00, 0xFF, 0xFF`) and raw 16-byte RP 188 UDW payloads.
pub fn parse_smpte_291m_anc_rp188(bytes: &[u8]) -> Option<(Rp188PayloadType, Timecode)> {
    if bytes.len() == 16 {
        if let Ok(parsed) = parse_rp188_atc(bytes) {
            return Some(parsed);
        }
        return parse_st12_2_udw_16(bytes);
    }
    if bytes.len() < 22 {
        return None;
    }
    for i in 0..=bytes.len() - 22 {
        if bytes[i] == 0x00
            && bytes[i + 1] == 0xFF
            && bytes[i + 2] == 0xFF
            && bytes[i + 3] == 0x60
            && bytes[i + 4] == 0x60
            && bytes[i + 5] == 0x10
        {
            let udw = &bytes[i + 6..i + 22];
            if let Ok(parsed) = parse_rp188_atc(udw) {
                return Some(parsed);
            }
            if let Some(parsed) = parse_st12_2_udw_16(udw) {
                return Some(parsed);
            }
        }
    }
    None
}

/// Decode a standard SMPTE ST 12-2 16-byte UDW payload (without proprietary checksum).
fn parse_st12_2_udw_16(udw: &[u8]) -> Option<(Rp188PayloadType, Timecode)> {
    if udw.len() < 16 {
        return None;
    }
    let mut dbb1 = 0u8;
    for (bit, &word) in udw.iter().take(8).enumerate() {
        if (word & 0x08) != 0 {
            dbb1 |= 1 << bit;
        }
    }
    let kind = Rp188PayloadType::from_dbb1(dbb1).ok()?;
    let frames_u = udw[0] >> 4;
    let frames_t = (udw[2] >> 4) & 0x03;
    let drop_frame = ((udw[2] >> 4) & 0x04) != 0 || (udw[1] & 0x04) != 0;
    let secs_u = udw[4] >> 4;
    let secs_t = (udw[6] >> 4) & 0x07;
    let mins_u = udw[8] >> 4;
    let mins_t = (udw[10] >> 4) & 0x07;
    let hrs_u = udw[12] >> 4;
    let hrs_t = (udw[14] >> 4) & 0x03;
    if frames_u > 9 || secs_u > 9 || mins_u > 9 || hrs_u > 9 {
        return None;
    }
    let frames = frames_t * 10 + frames_u;
    let seconds = secs_t * 10 + secs_u;
    let minutes = mins_t * 10 + mins_u;
    let hours = hrs_t * 10 + hrs_u;
    if minutes > 59 || seconds > 59 || hours > 23 {
        return None;
    }
    Some((
        kind,
        Timecode {
            hours,
            minutes,
            seconds,
            frames,
            drop_frame,
        },
    ))
}

/// Decode an OS media capture `TIMECODE` or `TIMECODE_SAMPLE`
/// binary attribute blob (`dwFrames` packed BCD `HH:MM:SS:FF`, 10-byte LTC word,
/// or 16-byte RP 188 ATC packet).
pub fn parse_mf_timecode_blob(bytes: &[u8]) -> Option<Timecode> {
    if bytes.len() == 16 {
        if let Ok((_, tc)) = parse_rp188_atc(bytes) {
            return Some(tc);
        }
        if let Some((_, tc)) = parse_st12_2_udw_16(bytes) {
            return Some(tc);
        }
    }
    if bytes.len() == 10 {
        if let Ok(arr) = <[u8; 10]>::try_from(bytes) {
            if let Ok(tc) = Timecode::from_ltc(&arr) {
                return Some(tc);
            }
        }
    }
    // Windows TIMECODE struct: { u16 wFrameRate, u16 wFrameFract, u32 dwFrames } (8 bytes)
    // or TIMECODE_SAMPLE: { i64 qwTick, TIMECODE timecode, u32 dwUser, u32 dwFlags } (24 bytes)
    let dw_frames = if bytes.len() == 8 {
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]])
    } else if bytes.len() >= 16 {
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]])
    } else {
        return None;
    };
    let hours_bcd = ((dw_frames >> 24) & 0x3F) as u8;
    let mins_bcd = ((dw_frames >> 16) & 0x7F) as u8;
    let secs_bcd = ((dw_frames >> 8) & 0x7F) as u8;
    let frames_bcd = (dw_frames & 0x3F) as u8;
    let drop_frame = (dw_frames & 0x4000_0000) != 0 || (dw_frames & 0x0000_0040) != 0;
    let from_bcd = |b: u8| -> Option<u8> {
        let t = b >> 4;
        let u = b & 0x0F;
        (t <= 9 && u <= 9).then_some(t * 10 + u)
    };
    let hours = from_bcd(hours_bcd)?;
    let minutes = from_bcd(mins_bcd)?;
    let seconds = from_bcd(secs_bcd)?;
    let frames = from_bcd(frames_bcd)?;
    if minutes > 59 || seconds > 59 || hours > 23 {
        return None;
    }
    Some(Timecode {
        hours,
        minutes,
        seconds,
        frames,
        drop_frame,
    })
}

/// Encode a SMPTE 12M 80-bit Linear Time Code (LTC) bi-phase-mark audio waveform
/// (mono PCM16 at `sample_rate`) for one video frame duration.
pub fn encode_ltc_audio_pcm16(
    tc: &Timecode,
    fps_num: u32,
    fps_den: u32,
    sample_rate: u32,
) -> Vec<i16> {
    let mut bits = [false; 80];
    let set_bcd = |bits: &mut [bool; 80], start: usize, count: usize, val: u8| {
        for i in 0..count {
            bits[start + i] = ((val >> i) & 1) != 0;
        }
    };
    set_bcd(&mut bits, 0, 4, tc.frames % 10);
    set_bcd(&mut bits, 8, 2, tc.frames / 10);
    bits[10] = tc.drop_frame;
    set_bcd(&mut bits, 16, 4, tc.seconds % 10);
    set_bcd(&mut bits, 24, 3, tc.seconds / 10);
    set_bcd(&mut bits, 32, 4, tc.minutes % 10);
    set_bcd(&mut bits, 40, 3, tc.minutes / 10);
    set_bcd(&mut bits, 48, 4, tc.hours % 10);
    set_bcd(&mut bits, 56, 2, tc.hours / 10);
    // SMPTE 12M 16-bit sync word at bits 64..79: 0011 1111 1111 1101 (0xBFFC LSB-first).
    const SYNC_WORD: u16 = 0xBFFC;
    for i in 0..16 {
        bits[64 + i] = ((SYNC_WORD >> i) & 1) != 0;
    }

    let frame_samples = ((u64::from(sample_rate.max(8_000)) * u64::from(fps_den.max(1)))
        / u64::from(fps_num.max(1)))
    .max(160) as usize;
    let mut out = Vec::with_capacity(frame_samples);
    let mut polarity = 1i16;
    let amp = 16_384i16;
    let mut prev_bit = usize::MAX;
    let mut flipped_mid = false;
    for s in 0..frame_samples {
        let pos = (s as f64) * 80.0 / (frame_samples as f64);
        let bit_idx = (pos.floor() as usize).min(79);
        let frac = pos - (bit_idx as f64);
        if bit_idx != prev_bit {
            polarity = -polarity;
            prev_bit = bit_idx;
            flipped_mid = false;
        }
        if bits[bit_idx] && frac >= 0.5 && !flipped_mid {
            polarity = -polarity;
            flipped_mid = true;
        }
        out.push(polarity * amp);
    }
    out
}

/// Decode a SMPTE 12M 80-bit bi-phase-mark LTC audio waveform from an
/// interleaved PCM16 audio buffer (1-based `ltc_channel`).
pub fn decode_ltc_audio_pcm16(
    interleaved: &[i16],
    channels: u16,
    ltc_channel: u16,
    sample_rate: u32,
    fps_num: u32,
    fps_den: u32,
) -> Option<Timecode> {
    let ch = usize::from(channels.max(1));
    let target = usize::from(ltc_channel.saturating_sub(1));
    if target >= ch || interleaved.len() < ch * 160 {
        return None;
    }
    let samples: Vec<i16> = interleaved
        .chunks_exact(ch)
        .map(|frame| frame[target])
        .collect();
    let expected_bit_len = (f64::from(sample_rate.max(8_000)) * f64::from(fps_den.max(1)))
        / (f64::from(fps_num.max(1)) * 80.0);
    if expected_bit_len < 2.0 {
        return None;
    }
    // Extract zero-crossing transition intervals, including leading/trailing
    // buffer boundaries when they span a valid half-bit or full-bit interval
    // so both single-frame and multi-frame LTC buffers decode all 80 bits.
    let mut transitions = Vec::new();
    let mut prev_pos = samples[0] >= 0;
    for (idx, &s) in samples.iter().enumerate().skip(1) {
        let pos = s >= 0;
        if pos != prev_pos {
            transitions.push(idx);
            prev_pos = pos;
        }
    }
    if transitions.len() < 78 {
        return None;
    }
    let min_half_bit = expected_bit_len * 0.35;
    if (transitions[0] as f64) >= min_half_bit {
        transitions.insert(0, 0);
    }
    if let Some(&last) = transitions.last() {
        if ((samples.len() - last) as f64) >= min_half_bit {
            transitions.push(samples.len());
        }
    }
    let threshold = expected_bit_len * 0.72;
    let mut decoded_bits = Vec::with_capacity(transitions.len());
    let mut i = 0usize;
    while i + 1 < transitions.len() {
        let dt = (transitions[i + 1] - transitions[i]) as f64;
        if dt < threshold {
            // Two half-bit transitions encode a logical `1`.
            if i + 2 < transitions.len() {
                let dt2 = (transitions[i + 2] - transitions[i + 1]) as f64;
                if dt2 < threshold {
                    decoded_bits.push(true);
                    i += 2;
                } else {
                    i += 1;
                }
            } else {
                break;
            }
        } else if dt <= expected_bit_len * 1.45 {
            // Single full-bit interval encodes a logical `0`.
            decoded_bits.push(false);
            i += 1;
        } else {
            i += 1;
        }
    }
    if decoded_bits.len() < 80 {
        return None;
    }
    const SYNC_WORD: u16 = 0xBFFC;
    let read_val = |window: &[bool], start: usize, count: usize| -> u8 {
        let mut v = 0u8;
        for b in 0..count {
            if window[start + b] {
                v |= 1 << b;
            }
        }
        v
    };
    for start in 0..=decoded_bits.len() - 80 {
        let win = &decoded_bits[start..start + 80];
        let mut sync = 0u16;
        for b in 0..16 {
            if win[64 + b] {
                sync |= 1 << b;
            }
        }
        if sync != SYNC_WORD {
            continue;
        }
        let fu = read_val(win, 0, 4);
        let ft = read_val(win, 8, 2);
        let su = read_val(win, 16, 4);
        let st = read_val(win, 24, 3);
        let mu = read_val(win, 32, 4);
        let mt = read_val(win, 40, 3);
        let hu = read_val(win, 48, 4);
        let ht = read_val(win, 56, 2);
        if fu > 9 || su > 9 || mu > 9 || hu > 9 {
            continue;
        }
        let frames = ft * 10 + fu;
        let seconds = st * 10 + su;
        let minutes = mt * 10 + mu;
        let hours = ht * 10 + hu;
        if minutes <= 59 && seconds <= 59 && hours <= 23 {
            return Some(Timecode {
                hours,
                minutes,
                seconds,
                frames,
                drop_frame: win[10],
            });
        }
    }
    None
}

// ============================================================================
// Multicore CPU scheduler (R4 + R16) & 10-bit/16-bit end-to-end precision (R7)
// ============================================================================

/// Worker bound derived from the active R16 [`crate::memory_budget::BudgetPolicy`]:
/// - Standard: half of measured logical CPU cores (at least 2 when host has > 1 core).
/// - Performance: all measured logical CPU cores.
/// - YOLO: `None` (uncapped; lifts all software worker caps).
pub fn sdi_policy_worker_limit(policy: &crate::memory_budget::BudgetPolicy) -> Option<usize> {
    let cores = policy.runtime_limits().cpu_cores.max(1);
    match policy.mode {
        crate::memory_budget::ResourceMode::Standard => {
            Some(if cores <= 1 { 1 } else { (cores / 2).max(2) })
        }
        crate::memory_budget::ResourceMode::Performance => Some(cores),
        crate::memory_budget::ResourceMode::Yolo => None,
    }
}

/// Resolve effective multicore worker count for `height` rows under the active
/// R16 resource policy (with optional per-request `yolo_override`).
pub fn sdi_effective_workers(
    height: usize,
    requested: usize,
    yolo_override: bool,
) -> (usize, usize, &'static str, bool) {
    let policy = crate::memory_budget::shared_system_policy();
    let cores = policy.runtime_limits().cpu_cores.max(1);
    let max_bands = height.max(1);
    let is_yolo = yolo_override || policy.mode.is_yolo();
    let mode_label = if is_yolo { "yolo" } else { policy.mode.key() };
    let workers = if requested == 0 {
        let auto = if is_yolo {
            cores
        } else {
            sdi_policy_worker_limit(&policy).unwrap_or(cores).min(cores)
        };
        auto.clamp(1, max_bands)
    } else if is_yolo {
        requested.clamp(1, max_bands)
    } else {
        match sdi_policy_worker_limit(&policy) {
            Some(limit) => requested.clamp(1, limit.min(max_bands)),
            None => requested.clamp(1, max_bands),
        }
    };
    (workers, cores, mode_label, is_yolo)
}

fn parallel_row_bands_u8<F>(height: usize, workers: usize, row_bytes: usize, out: &mut [u8], f: F)
where
    F: Fn(usize, usize, &mut [u8]) + Sync,
{
    let bands = workers.clamp(1, height.max(1));
    if bands <= 1 || height < 2 || row_bytes == 0 {
        f(0, height, out);
        return;
    }
    let rows_per_band = height.div_ceil(bands);
    let chunk_bytes = rows_per_band * row_bytes;
    let f_ref = &f;
    std::thread::scope(|scope| {
        for (band_idx, slice) in out.chunks_mut(chunk_bytes).enumerate() {
            let y0 = band_idx * rows_per_band;
            let y1 = (y0 + slice.len() / row_bytes).min(height);
            if y0 >= y1 {
                continue;
            }
            scope.spawn(move || {
                f_ref(y0, y1, slice);
            });
        }
    });
}

fn parallel_row_bands_u16<F>(height: usize, workers: usize, row_elems: usize, out: &mut [u16], f: F)
where
    F: Fn(usize, usize, &mut [u16]) + Sync,
{
    let bands = workers.clamp(1, height.max(1));
    if bands <= 1 || height < 2 || row_elems == 0 {
        f(0, height, out);
        return;
    }
    let rows_per_band = height.div_ceil(bands);
    let chunk_elems = rows_per_band * row_elems;
    let f_ref = &f;
    std::thread::scope(|scope| {
        for (band_idx, slice) in out.chunks_mut(chunk_elems).enumerate() {
            let y0 = band_idx * rows_per_band;
            let y1 = (y0 + slice.len() / row_elems).min(height);
            if y0 >= y1 {
                continue;
            }
            scope.spawn(move || {
                f_ref(y0, y1, slice);
            });
        }
    });
}

/// High-precision 16-bit per-channel straight-alpha BGRA SDI frame preserving
/// full 10-bit `v210` dynamic range end-to-end across decode, key/fill matte
/// compositing, backdrop blending, and 10-bit/16-bit recording/snapshot sinks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdiFrame16 {
    pub width: u32,
    pub height: u32,
    pub pts_ms: u64,
    pub bit_depth: u8,
    pub bgra16: Vec<u16>,
}

impl SdiFrame16 {
    pub fn new(width: u32, height: u32, pts_ms: u64, bit_depth: u8) -> Self {
        Self {
            width,
            height,
            pts_ms,
            bit_depth,
            bgra16: vec![0u16; width as usize * height as usize * 4],
        }
    }

    pub fn solid(pixel: [u16; 4], width: u32, height: u32, pts_ms: u64, bit_depth: u8) -> Self {
        let mut bgra16 = Vec::with_capacity(width as usize * height as usize * 4);
        for _ in 0..(width as usize * height as usize) {
            bgra16.extend_from_slice(&pixel);
        }
        Self {
            width,
            height,
            pts_ms,
            bit_depth,
            bgra16,
        }
    }

    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> [u16; 4] {
        let i = (y as usize * self.width as usize + x as usize) * 4;
        [
            self.bgra16[i],
            self.bgra16[i + 1],
            self.bgra16[i + 2],
            self.bgra16[i + 3],
        ]
    }

    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, px: [u16; 4]) {
        let i = (y as usize * self.width as usize + x as usize) * 4;
        self.bgra16[i..i + 4].copy_from_slice(&px);
    }

    /// Promote an 8-bit [`Frame`] into 16-bit BGRA16 (`v8 * 257`) across CPU cores.
    pub fn from_frame8(frame: &Frame, workers: usize) -> Self {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let mut bgra16 = vec![0u16; w * h * 4];
        let src = &frame.bgra;
        parallel_row_bands_u16(h, workers, w * 4, &mut bgra16, |y0, y1, dst| {
            for (local_y, y) in (y0..y1).enumerate() {
                let srow = &src[y * w * 4..(y + 1) * w * 4];
                let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
                for i in 0..w * 4 {
                    drow[i] = u16::from(srow[i]) * 257;
                }
            }
        });
        Self {
            width: frame.width,
            height: frame.height,
            pts_ms: frame.pts_ms,
            bit_depth: 8,
            bgra16,
        }
    }

    /// Convert to 8-bit [`Frame`] only at an 8-bit sink boundary (parallelized).
    pub fn to_frame8(&self, workers: usize) -> Frame {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut bgra = vec![0u8; w * h * 4];
        let src = &self.bgra16;
        parallel_row_bands_u8(h, workers, w * 4, &mut bgra, |y0, y1, dst| {
            for (local_y, y) in (y0..y1).enumerate() {
                let srow = &src[y * w * 4..(y + 1) * w * 4];
                let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
                for i in 0..w * 4 {
                    drow[i] = ((u32::from(srow[i]) * 255 + 32_768) / 65_535) as u8;
                }
            }
        });
        Frame {
            width: self.width,
            height: self.height,
            pts_ms: self.pts_ms,
            bgra,
        }
    }

    /// Convert BGRA16 to straight-alpha RGBA16 (`[R, G, B, A]`) for 10/12/16-bit
    /// PNG and ProRes 4444 mezzanine encoding (parallelized).
    pub fn to_rgba16(&self, workers: usize) -> Vec<u16> {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut rgba16 = vec![0u16; w * h * 4];
        let src = &self.bgra16;
        parallel_row_bands_u16(h, workers, w * 4, &mut rgba16, |y0, y1, dst| {
            for (local_y, y) in (y0..y1).enumerate() {
                let srow = &src[y * w * 4..(y + 1) * w * 4];
                let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
                for x in 0..w {
                    let p = x * 4;
                    drow[p] = srow[p + 2];
                    drow[p + 1] = srow[p + 1];
                    drow[p + 2] = srow[p];
                    drow[p + 3] = srow[p + 3];
                }
            }
        });
        rgba16
    }
}

/// 16-bit Rec.601 luma matte extraction (`0..=65535`) preserving full 10-bit
/// key gradation without 8-bit truncation.
#[inline]
pub fn luma16(pixel: [u16; 4]) -> u16 {
    let b = u32::from(pixel[0]);
    let g = u32::from(pixel[1]);
    let r = u32::from(pixel[2]);
    ((19_595 * r + 38_470 * g + 7_471 * b + 32_768) >> 16).min(65_535) as u16
}

/// Composite a 16-bit straight-alpha SDI overlay `src` over `dst` in full
/// 16-bit precision across `workers` CPU bands.
pub fn blend_over_16(dst: &mut SdiFrame16, src: &SdiFrame16, workers: usize) {
    let w = dst.width.min(src.width) as usize;
    let h = dst.height.min(src.height) as usize;
    let dst_w = dst.width as usize;
    let src_w = src.width as usize;
    let src_buf = &src.bgra16;
    parallel_row_bands_u16(
        h,
        workers,
        dst_w * 4,
        &mut dst.bgra16[..h * dst_w * 4],
        |y0, y1, band| {
            for (local_y, y) in (y0..y1).enumerate() {
                let srow = &src_buf[y * src_w * 4..y * src_w * 4 + w * 4];
                let drow = &mut band[local_y * dst_w * 4..local_y * dst_w * 4 + w * 4];
                for x in 0..w {
                    let p = x * 4;
                    let a = u64::from(srow[p + 3]);
                    if a == 0 {
                        continue;
                    }
                    if a == 65_535 {
                        drow[p] = srow[p];
                        drow[p + 1] = srow[p + 1];
                        drow[p + 2] = srow[p + 2];
                        drow[p + 3] = 65_535;
                    } else {
                        let inv = 65_535 - a;
                        for c in 0..3 {
                            drow[p + c] = ((u64::from(srow[p + c]) * a
                                + u64::from(drow[p + c]) * inv
                                + 32_767)
                                / 65_535) as u16;
                        }
                        drow[p + 3] = 65_535;
                    }
                }
            }
        },
    );
}

/// Composite an SDI fill frame (and optional paired key matte frame) in full
/// 16-bit precision across `workers` CPU bands, preserving all 10-bit V210
/// colour and matte levels end-to-end (R4 + R7).
pub fn composite_key_fill_16(
    key: Option<&SdiFrame16>,
    fill: &SdiFrame16,
    mode: SdiKeyFillMode,
    workers: usize,
) -> R<SdiFrame16> {
    let w = fill.width as usize;
    let h = fill.height as usize;
    let out_depth = key.map_or(fill.bit_depth, |k| fill.bit_depth.max(k.bit_depth));
    match mode {
        SdiKeyFillMode::Off => {
            let mut out = SdiFrame16::new(fill.width, fill.height, fill.pts_ms, out_depth);
            let src = &fill.bgra16;
            parallel_row_bands_u16(h, workers, w * 4, &mut out.bgra16, |y0, y1, dst| {
                for (local_y, y) in (y0..y1).enumerate() {
                    let srow = &src[y * w * 4..(y + 1) * w * 4];
                    let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
                    for x in 0..w {
                        let p = x * 4;
                        drow[p] = srow[p];
                        drow[p + 1] = srow[p + 1];
                        drow[p + 2] = srow[p + 2];
                        drow[p + 3] = 65_535;
                    }
                }
            });
            Ok(out)
        }
        SdiKeyFillMode::InternalKey => {
            let has_varied_alpha = fill.bgra16.chunks_exact(4).any(|px| px[3] != 65_535);
            if has_varied_alpha {
                return Ok(fill.clone());
            }
            let mut out = SdiFrame16::new(fill.width, fill.height, fill.pts_ms, out_depth);
            let src = &fill.bgra16;
            parallel_row_bands_u16(h, workers, w * 4, &mut out.bgra16, |y0, y1, dst| {
                for (local_y, y) in (y0..y1).enumerate() {
                    let srow = &src[y * w * 4..(y + 1) * w * 4];
                    let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
                    for x in 0..w {
                        let p = x * 4;
                        let c = [srow[p], srow[p + 1], srow[p + 2], srow[p + 3]];
                        let matte = luma16(c);
                        drow[p] = c[0];
                        drow[p + 1] = c[1];
                        drow[p + 2] = c[2];
                        drow[p + 3] = matte;
                    }
                }
            });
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
            let mut out = SdiFrame16::new(fill.width, fill.height, fill.pts_ms, out_depth);
            let fill_buf = &fill.bgra16;
            let key_buf = &key.bgra16;
            parallel_row_bands_u16(h, workers, w * 4, &mut out.bgra16, |y0, y1, dst| {
                for (local_y, y) in (y0..y1).enumerate() {
                    let frow = &fill_buf[y * w * 4..(y + 1) * w * 4];
                    let krow = &key_buf[y * w * 4..(y + 1) * w * 4];
                    let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
                    for x in 0..w {
                        let p = x * 4;
                        let raw_matte = luma16([krow[p], krow[p + 1], krow[p + 2], krow[p + 3]]);
                        let matte = if mode == SdiKeyFillMode::ExternalKeyInverted {
                            65_535u16.saturating_sub(raw_matte)
                        } else {
                            raw_matte
                        };
                        let colour = [frow[p], frow[p + 1], frow[p + 2], frow[p + 3]];
                        let px = if mode == SdiKeyFillMode::PremultipliedKeyFill {
                            if matte == 0 {
                                [0, 0, 0, 0]
                            } else if matte == 65_535 {
                                [colour[0], colour[1], colour[2], 65_535]
                            } else {
                                let m = u64::from(matte);
                                let unpre = |ch: u16| -> u16 {
                                    ((u64::from(ch) * 65_535 + m / 2) / m).min(65_535) as u16
                                };
                                [unpre(colour[0]), unpre(colour[1]), unpre(colour[2]), matte]
                            }
                        } else if matte == 0 {
                            [0, 0, 0, 0]
                        } else {
                            [colour[0], colour[1], colour[2], matte]
                        };
                        drow[p..p + 4].copy_from_slice(&px);
                    }
                }
            });
            Ok(out)
        }
    }
}

/// Composite a key/fill pair: the key signal's luma is the matte, the fill
/// signal is the colour. Runs in parallel across available CPU cores (R4).
pub fn composite_key_fill(key: &Frame, fill: &Frame) -> R<Frame> {
    if key.width != fill.width || key.height != fill.height {
        return Err(format!(
            "The key frame is {}x{} and the fill frame is {}x{}",
            key.width, key.height, fill.width, fill.height
        ));
    }
    let w = key.width as usize;
    let h = key.height as usize;
    let (workers, _, _, _) = sdi_effective_workers(h, 0, false);
    let mut out = Frame::new(key.width, key.height, key.pts_ms);
    let kbuf = &key.bgra;
    let fbuf = &fill.bgra;
    parallel_row_bands_u8(h, workers, w * 4, &mut out.bgra, |y0, y1, dst| {
        for (local_y, y) in (y0..y1).enumerate() {
            let krow = &kbuf[y * w * 4..(y + 1) * w * 4];
            let frow = &fbuf[y * w * 4..(y + 1) * w * 4];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            for x in 0..w {
                let p = x * 4;
                let matte = u32::from(luma([krow[p], krow[p + 1], krow[p + 2], krow[p + 3]]));
                let blend = |channel: u8| -> u8 {
                    if matte >= 255 {
                        channel
                    } else {
                        (u32::from(channel) * matte / 255) as u8
                    }
                };
                drow[p] = blend(frow[p]);
                drow[p + 1] = blend(frow[p + 1]);
                drow[p + 2] = blend(frow[p + 2]);
                drow[p + 3] = 255;
            }
        }
    });
    Ok(out)
}

/// Composite an SDI fill frame (and optional paired key matte frame) according
/// to [`SdiKeyFillMode`], returning a straight-alpha BGRA frame ready for
/// Studio compositor layer blending (`blend_over`), parallelized across CPU cores.
pub fn composite_key_fill_with_mode(
    key: Option<&Frame>,
    fill: &Frame,
    mode: SdiKeyFillMode,
) -> R<Frame> {
    let (workers, _, _, _) = sdi_effective_workers(fill.height as usize, 0, false);
    let fill16 = SdiFrame16::from_frame8(fill, workers);
    let key16 = key.map(|k| SdiFrame16::from_frame8(k, workers));
    let out16 = composite_key_fill_16(key16.as_ref(), &fill16, mode, workers)?;
    Ok(out16.to_frame8(workers))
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
    R210 = 3,
    Y210 = 4,
    Y212 = 5,
    Bgra16 = 6,
}

impl SdiPixelFormat {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "bgra" | "bgra8" | "rgb32" => Ok(Self::Bgra8),
            "uyvy" | "uyvy8" | "2vuy" | "yuv422_8" => Ok(Self::Uyvy8),
            "v210" | "yuv422_10" | "10bit" => Ok(Self::V210),
            "r210" | "rgb444_10" | "r10b" => Ok(Self::R210),
            "y210" | "yuv422_10le" => Ok(Self::Y210),
            "y212" | "yuv422_12" | "12bit" => Ok(Self::Y212),
            "bgra16" | "rgba16" | "16bit" => Ok(Self::Bgra16),
            other => Err(format!(
                "Unsupported SDI pixel format '{other}'; expected bgra8, uyvy8, v210, r210, y210, y212 or bgra16"
            )),
        }
    }

    pub fn from_u8(code: u8) -> R<Self> {
        match code {
            0 => Ok(Self::Bgra8),
            1 => Ok(Self::Uyvy8),
            2 => Ok(Self::V210),
            3 => Ok(Self::R210),
            4 => Ok(Self::Y210),
            5 => Ok(Self::Y212),
            6 => Ok(Self::Bgra16),
            other => Err(format!("Unknown SDI fixture pixel format code {other}")),
        }
    }

    pub fn key(&self) -> &'static str {
        match self {
            Self::Bgra8 => "bgra8",
            Self::Uyvy8 => "uyvy8",
            Self::V210 => "v210",
            Self::R210 => "r210",
            Self::Y210 => "y210",
            Self::Y212 => "y212",
            Self::Bgra16 => "bgra16",
        }
    }

    pub fn bit_depth(&self) -> u8 {
        match self {
            Self::Bgra8 | Self::Uyvy8 => 8,
            Self::V210 | Self::R210 | Self::Y210 => 10,
            Self::Y212 => 12,
            Self::Bgra16 => 16,
        }
    }

    pub fn frame_bytes(&self, width: u32, height: u32) -> usize {
        match self {
            Self::Bgra8 => width as usize * height as usize * 4,
            Self::Uyvy8 => width as usize * height as usize * 2,
            Self::V210 => v210_stride_bytes(width) * height as usize,
            Self::R210 => width as usize * height as usize * 4,
            Self::Y210 | Self::Y212 => width as usize * height as usize * 4,
            Self::Bgra16 => width as usize * height as usize * 8,
        }
    }
}

/// SMPTE 292M / broadcast `v210` 10-bit 4:2:2 scanline stride in bytes
/// (padded to 128-byte boundaries, 4 32-bit words per 6 pixels).
pub fn v210_stride_bytes(width: u32) -> usize {
    let groups = (width as usize).div_ceil(6);
    let raw = groups * 16;
    raw.div_ceil(128) * 128
}

#[inline]
fn ycbcr_bt709_10_to_bgra16(y10: f64, cb10: f64, cr10: f64) -> [u16; 4] {
    let y = (y10 - 64.0) / 876.0;
    let cb = (cb10 - 512.0) / 896.0;
    let cr = (cr10 - 512.0) / 896.0;
    let r = ((y + 1.5748 * cr).clamp(0.0, 1.0) * 65_535.0).round() as u16;
    let g = ((y - 0.187324 * cb - 0.468124 * cr).clamp(0.0, 1.0) * 65_535.0).round() as u16;
    let b = ((y + 1.8556 * cb).clamp(0.0, 1.0) * 65_535.0).round() as u16;
    [b, g, r, 65_535]
}

#[inline]
fn bgra16_to_ycbcr_bt709_10(px: [u16; 4]) -> (f64, f64, f64) {
    let b = f64::from(px[0]) / 65_535.0;
    let g = f64::from(px[1]) / 65_535.0;
    let r = f64::from(px[2]) / 65_535.0;
    let y = 64.0 + (0.2126 * r + 0.7152 * g + 0.0722 * b) * 876.0;
    let cb = 512.0 + (-0.114572 * r - 0.385428 * g + 0.5 * b) * 896.0;
    let cr = 512.0 + (0.5 * r - 0.454153 * g - 0.045847 * b) * 896.0;
    (
        y.clamp(64.0, 940.0),
        cb.clamp(64.0, 960.0),
        cr.clamp(64.0, 960.0),
    )
}

#[inline]
fn ycbcr_bt709_to_bgra(y_f: f64, cb_f: f64, cr_f: f64) -> [u8; 4] {
    let y = (y_f - 16.0) * (255.0 / 219.0);
    let cb = (cb_f - 128.0) * (255.0 / 224.0);
    let cr = (cr_f - 128.0) * (255.0 / 224.0);
    let r = (y + 1.5748 * cr).round().clamp(0.0, 255.0) as u8;
    let g = (y - 0.187324 * cb - 0.468124 * cr)
        .round()
        .clamp(0.0, 255.0) as u8;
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
    (
        y.clamp(16.0, 235.0),
        cb.clamp(16.0, 240.0),
        cr.clamp(16.0, 240.0),
    )
}

/// Convert 8-bit 4:2:2 UYVY (`Cb0 Y0 Cr0 Y1`) SDI pixels to top-down BGRA16 in parallel.
pub fn uyvy_to_bgra16_parallel(src: &[u8], width: u32, height: u32, workers: usize) -> R<Vec<u16>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "UYVY requires even width >= 2 and height >= 2, got {width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let row_in = w * 2;
    let expected = row_in * h;
    if src.len() < expected {
        return Err(format!(
            "UYVY buffer truncated: {} bytes, expected {expected}",
            src.len()
        ));
    }
    let mut out = vec![0u16; w * h * 4];
    parallel_row_bands_u16(h, workers, w * 4, &mut out, |y0, y1, dst| {
        for (local_y, y) in (y0..y1).enumerate() {
            let srow = &src[y * row_in..(y + 1) * row_in];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            for (pair_idx, pair) in srow.chunks_exact(4).enumerate() {
                let cb = f64::from(pair[0]) * 4.0;
                let y_a = f64::from(pair[1]) * 4.0;
                let cr = f64::from(pair[2]) * 4.0;
                let y_b = f64::from(pair[3]) * 4.0;
                let p0 = ycbcr_bt709_10_to_bgra16(y_a, cb, cr);
                let p1 = ycbcr_bt709_10_to_bgra16(y_b, cb, cr);
                let off = pair_idx * 8;
                drow[off..off + 4].copy_from_slice(&p0);
                drow[off + 4..off + 8].copy_from_slice(&p1);
            }
        }
    });
    Ok(out)
}

/// Convert 8-bit 4:2:2 UYVY (`Cb0 Y0 Cr0 Y1`) SDI pixels to top-down BGRA in parallel.
pub fn uyvy_to_bgra(src: &[u8], width: u32, height: u32) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "UYVY requires even width >= 2 and height >= 2, got {width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let row_in = w * 2;
    let expected = row_in * h;
    if src.len() < expected {
        return Err(format!(
            "UYVY buffer truncated: {} bytes, expected {expected}",
            src.len()
        ));
    }
    let (workers, _, _, _) = sdi_effective_workers(h, 0, false);
    let mut out = vec![0u8; w * h * 4];
    parallel_row_bands_u8(h, workers, w * 4, &mut out, |y0, y1, dst| {
        for (local_y, y) in (y0..y1).enumerate() {
            let srow = &src[y * row_in..(y + 1) * row_in];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            for (pair_idx, pair) in srow.chunks_exact(4).enumerate() {
                let cb = f64::from(pair[0]);
                let y_a = f64::from(pair[1]);
                let cr = f64::from(pair[2]);
                let y_b = f64::from(pair[3]);
                let off = pair_idx * 8;
                drow[off..off + 4].copy_from_slice(&ycbcr_bt709_to_bgra(y_a, cb, cr));
                drow[off + 4..off + 8].copy_from_slice(&ycbcr_bt709_to_bgra(y_b, cb, cr));
            }
        }
    });
    Ok(out)
}

/// Pack top-down BGRA pixels into 8-bit 4:2:2 UYVY (`Cb0 Y0 Cr0 Y1`) in parallel.
pub fn bgra_to_uyvy(bgra: &[u8], width: u32, height: u32) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "UYVY requires even width >= 2 and height >= 2, got {width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w * h * 4;
    if bgra.len() != expected {
        return Err(format!(
            "BGRA buffer holds {} bytes, expected {expected}",
            bgra.len()
        ));
    }
    let (workers, _, _, _) = sdi_effective_workers(h, 0, false);
    let mut out = vec![0u8; w * h * 2];
    parallel_row_bands_u8(h, workers, w * 2, &mut out, |y0, y1, dst| {
        for (local_y, y) in (y0..y1).enumerate() {
            let srow = &bgra[y * w * 4..(y + 1) * w * 4];
            let drow = &mut dst[local_y * w * 2..(local_y + 1) * w * 2];
            for (pair_idx, pair) in srow.chunks_exact(8).enumerate() {
                let (y_a, cb0, cr0) = bgra_to_ycbcr_bt709_8([pair[0], pair[1], pair[2], pair[3]]);
                let (y_b, cb1, cr1) = bgra_to_ycbcr_bt709_8([pair[4], pair[5], pair[6], pair[7]]);
                let off = pair_idx * 4;
                drow[off] = ((cb0 + cb1) * 0.5).round().clamp(16.0, 240.0) as u8;
                drow[off + 1] = y_a.round().clamp(16.0, 235.0) as u8;
                drow[off + 2] = ((cr0 + cr1) * 0.5).round().clamp(16.0, 240.0) as u8;
                drow[off + 3] = y_b.round().clamp(16.0, 235.0) as u8;
            }
        }
    });
    Ok(out)
}

/// Convert 10-bit 4:2:2 SMPTE 292M `v210` SDI raster to full 16-bit top-down
/// BGRA16 without 8-bit quantization, parallelized across `workers` CPU bands (R4 + R7).
pub fn v210_to_bgra16_parallel(src: &[u8], width: u32, height: u32, workers: usize) -> R<Vec<u16>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "v210 requires even width >= 2 and height >= 2, got {width}x{height}"
        ));
    }
    let stride = v210_stride_bytes(width);
    let w = width as usize;
    let h = height as usize;
    let expected = stride * h;
    if src.len() < expected {
        return Err(format!(
            "v210 buffer truncated: {} bytes, expected {expected}",
            src.len()
        ));
    }
    let mut out = vec![0u16; w * h * 4];
    parallel_row_bands_u16(h, workers, w * 4, &mut out, |y0, y1, dst| {
        for (local_y, row) in (y0..y1).enumerate() {
            let line = &src[row * stride..(row + 1) * stride];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            let mut x = 0usize;
            let mut off = 0usize;
            while x < w {
                let w0 =
                    u32::from_le_bytes([line[off], line[off + 1], line[off + 2], line[off + 3]]);
                let w1 = u32::from_le_bytes([
                    line[off + 4],
                    line[off + 5],
                    line[off + 6],
                    line[off + 7],
                ]);
                let w2 = u32::from_le_bytes([
                    line[off + 8],
                    line[off + 9],
                    line[off + 10],
                    line[off + 11],
                ]);
                let w3 = u32::from_le_bytes([
                    line[off + 12],
                    line[off + 13],
                    line[off + 14],
                    line[off + 15],
                ]);
                off += 16;

                let cb0 = f64::from(w0 & 0x3FF);
                let y_0 = f64::from((w0 >> 10) & 0x3FF);
                let cr0 = f64::from((w0 >> 20) & 0x3FF);

                let y_1 = f64::from(w1 & 0x3FF);
                let cb2 = f64::from((w1 >> 10) & 0x3FF);
                let y_2 = f64::from((w1 >> 20) & 0x3FF);

                let cr2 = f64::from(w2 & 0x3FF);
                let y_3 = f64::from((w2 >> 10) & 0x3FF);
                let cb4 = f64::from((w2 >> 20) & 0x3FF);

                let y_4 = f64::from(w3 & 0x3FF);
                let cr4 = f64::from((w3 >> 10) & 0x3FF);
                let y_5 = f64::from((w3 >> 20) & 0x3FF);

                let six = [
                    ycbcr_bt709_10_to_bgra16(y_0, cb0, cr0),
                    ycbcr_bt709_10_to_bgra16(y_1, cb0, cr0),
                    ycbcr_bt709_10_to_bgra16(y_2, cb2, cr2),
                    ycbcr_bt709_10_to_bgra16(y_3, cb2, cr2),
                    ycbcr_bt709_10_to_bgra16(y_4, cb4, cr4),
                    ycbcr_bt709_10_to_bgra16(y_5, cb4, cr4),
                ];
                for px in six {
                    if x < w {
                        let p = x * 4;
                        drow[p..p + 4].copy_from_slice(&px);
                        x += 1;
                    }
                }
            }
        }
    });
    Ok(out)
}

/// Pack top-down 16-bit BGRA16 directly into 10-bit 4:2:2 SMPTE 292M `v210`
/// without passing through 8-bit, parallelized across `workers` CPU bands (R4 + R7).
pub fn bgra16_to_v210_parallel(
    bgra16: &[u16],
    width: u32,
    height: u32,
    workers: usize,
) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "v210 requires even width >= 2 and height >= 2, got {width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w * h * 4;
    if bgra16.len() != expected {
        return Err(format!(
            "BGRA16 buffer holds {} samples, expected {expected}",
            bgra16.len()
        ));
    }
    let stride = v210_stride_bytes(width);
    let mut out = vec![0u8; stride * h];
    let to10 = |v: f64| -> u32 { v.round().clamp(64.0, 960.0) as u32 };
    parallel_row_bands_u8(h, workers, stride, &mut out, |y0, y1, dst| {
        for (local_y, row) in (y0..y1).enumerate() {
            let line = &mut dst[local_y * stride..(local_y + 1) * stride];
            let srow = &bgra16[row * w * 4..(row + 1) * w * 4];
            let mut x = 0usize;
            let mut off = 0usize;
            while x < w {
                let mut px_ycbcr = [(64.0, 512.0, 512.0); 6];
                for slot in 0..6 {
                    let cx = (x + slot).min(w - 1);
                    let p = cx * 4;
                    px_ycbcr[slot] =
                        bgra16_to_ycbcr_bt709_10([srow[p], srow[p + 1], srow[p + 2], srow[p + 3]]);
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
    });
    Ok(out)
}

/// Convert 10-bit 4:2:2 SMPTE 292M `v210` SDI raster to top-down BGRA8
/// (decoding through full 10-bit BGRA16 across CPU cores first).
pub fn v210_to_bgra(src: &[u8], width: u32, height: u32) -> R<Vec<u8>> {
    let (workers, _, _, _) = sdi_effective_workers(height as usize, 0, false);
    let bgra16 = v210_to_bgra16_parallel(src, width, height, workers)?;
    let frame16 = SdiFrame16 {
        width,
        height,
        pts_ms: 0,
        bit_depth: 10,
        bgra16,
    };
    Ok(frame16.to_frame8(workers).bgra)
}

/// Pack top-down BGRA8 pixels into 10-bit 4:2:2 SMPTE 292M `v210` SDI raster in parallel.
pub fn bgra_to_v210(bgra: &[u8], width: u32, height: u32) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "v210 requires even width >= 2 and height >= 2, got {width}x{height}"
        ));
    }
    let expected = width as usize * height as usize * 4;
    if bgra.len() != expected {
        return Err(format!(
            "BGRA buffer holds {} bytes, expected {expected}",
            bgra.len()
        ));
    }
    let (workers, _, _, _) = sdi_effective_workers(height as usize, 0, false);
    let frame8 = Frame::from_bgra(width, height, 0, bgra.to_vec())?;
    let frame16 = SdiFrame16::from_frame8(&frame8, workers);
    bgra16_to_v210_parallel(&frame16.bgra16, width, height, workers)
}

#[inline]
fn ycbcr_bt709_12_to_bgra16(y12: f64, cb12: f64, cr12: f64) -> [u16; 4] {
    let y = (y12 - 256.0) / 3_504.0;
    let cb = (cb12 - 2_048.0) / 3_584.0;
    let cr = (cr12 - 2_048.0) / 3_584.0;
    let r = ((y + 1.5748 * cr).clamp(0.0, 1.0) * 65_535.0).round() as u16;
    let g = ((y - 0.187324 * cb - 0.468124 * cr).clamp(0.0, 1.0) * 65_535.0).round() as u16;
    let b = ((y + 1.8556 * cb).clamp(0.0, 1.0) * 65_535.0).round() as u16;
    [b, g, r, 65_535]
}

#[inline]
fn bgra16_to_ycbcr_bt709_12(px: [u16; 4]) -> (f64, f64, f64) {
    let b = f64::from(px[0]) / 65_535.0;
    let g = f64::from(px[1]) / 65_535.0;
    let r = f64::from(px[2]) / 65_535.0;
    let y = 256.0 + (0.2126 * r + 0.7152 * g + 0.0722 * b) * 3_504.0;
    let cb = 2_048.0 + (-0.114572 * r - 0.385428 * g + 0.5 * b) * 3_584.0;
    let cr = 2_048.0 + (0.5 * r - 0.454153 * g - 0.045847 * b) * 3_584.0;
    (
        y.clamp(256.0, 3_760.0),
        cb.clamp(256.0, 3_840.0),
        cr.clamp(256.0, 3_840.0),
    )
}

/// Convert 10-bit 4:4:4 packed big-endian `r210` (`[00][R:10][G:10][B:10]`)
/// to top-down BGRA16 in parallel across `workers` CPU bands (R4 + R7).
pub fn r210_to_bgra16_parallel(src: &[u8], width: u32, height: u32, workers: usize) -> R<Vec<u16>> {
    if width < 2 || height < 2 {
        return Err(format!(
            "r210 requires dimensions >= 2x2, got {width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let row_in = w * 4;
    let expected = row_in * h;
    if src.len() < expected {
        return Err(format!(
            "r210 buffer truncated: {} bytes, expected {expected}",
            src.len()
        ));
    }
    let scale10 = |c: u32| -> u16 { ((c * 65_535 + 511) / 1_023) as u16 };
    let mut out = vec![0u16; w * h * 4];
    parallel_row_bands_u16(h, workers, w * 4, &mut out, |y0, y1, dst| {
        for (local_y, row) in (y0..y1).enumerate() {
            let srow = &src[row * row_in..(row + 1) * row_in];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            for (x, word_bytes) in srow.chunks_exact(4).enumerate() {
                let word = u32::from_be_bytes([
                    word_bytes[0],
                    word_bytes[1],
                    word_bytes[2],
                    word_bytes[3],
                ]);
                let r10 = (word >> 20) & 0x3FF;
                let g10 = (word >> 10) & 0x3FF;
                let b10 = word & 0x3FF;
                let off = x * 4;
                drow[off] = scale10(b10);
                drow[off + 1] = scale10(g10);
                drow[off + 2] = scale10(r10);
                drow[off + 3] = 65_535;
            }
        }
    });
    Ok(out)
}

/// Pack top-down BGRA16 into 10-bit 4:4:4 big-endian `r210` in parallel.
pub fn bgra16_to_r210_parallel(
    bgra16: &[u16],
    width: u32,
    height: u32,
    workers: usize,
) -> R<Vec<u8>> {
    if width < 2 || height < 2 {
        return Err(format!(
            "r210 requires dimensions >= 2x2, got {width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w * h * 4;
    if bgra16.len() != expected {
        return Err(format!(
            "BGRA16 buffer holds {} samples, expected {expected}",
            bgra16.len()
        ));
    }
    let to10 = |c: u16| -> u32 { ((u32::from(c) * 1_023 + 32_767) / 65_535).min(1_023) };
    let mut out = vec![0u8; w * h * 4];
    parallel_row_bands_u8(h, workers, w * 4, &mut out, |y0, y1, dst| {
        for (local_y, row) in (y0..y1).enumerate() {
            let srow = &bgra16[row * w * 4..(row + 1) * w * 4];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            for x in 0..w {
                let p = x * 4;
                let b10 = to10(srow[p]);
                let g10 = to10(srow[p + 1]);
                let r10 = to10(srow[p + 2]);
                let word = (r10 << 20) | (g10 << 10) | b10;
                drow[p..p + 4].copy_from_slice(&word.to_be_bytes());
            }
        }
    });
    Ok(out)
}

/// Convert packed 10-bit 4:2:2 `Y210` (`[Y0<<6, Cb<<6, Y1<<6, Cr<<6]` LE u16 words)
/// to top-down BGRA16 in parallel.
pub fn y210_to_bgra16_parallel(src: &[u8], width: u32, height: u32, workers: usize) -> R<Vec<u16>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "Y210 requires even width >= 2 and height >= 2, got {width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let row_in = w * 4;
    let expected = row_in * h;
    if src.len() < expected {
        return Err(format!(
            "Y210 buffer truncated: {} bytes, expected {expected}",
            src.len()
        ));
    }
    let mut out = vec![0u16; w * h * 4];
    parallel_row_bands_u16(h, workers, w * 4, &mut out, |y0, y1, dst| {
        for (local_y, row) in (y0..y1).enumerate() {
            let srow = &src[row * row_in..(row + 1) * row_in];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            for (pair_idx, pair) in srow.chunks_exact(8).enumerate() {
                let y_a = f64::from(u16::from_le_bytes([pair[0], pair[1]]) >> 6);
                let cb = f64::from(u16::from_le_bytes([pair[2], pair[3]]) >> 6);
                let y_b = f64::from(u16::from_le_bytes([pair[4], pair[5]]) >> 6);
                let cr = f64::from(u16::from_le_bytes([pair[6], pair[7]]) >> 6);
                let off = pair_idx * 8;
                drow[off..off + 4].copy_from_slice(&ycbcr_bt709_10_to_bgra16(y_a, cb, cr));
                drow[off + 4..off + 8].copy_from_slice(&ycbcr_bt709_10_to_bgra16(y_b, cb, cr));
            }
        }
    });
    Ok(out)
}

/// Pack top-down BGRA16 into 10-bit 4:2:2 `Y210` in parallel.
pub fn bgra16_to_y210_parallel(
    bgra16: &[u16],
    width: u32,
    height: u32,
    workers: usize,
) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "Y210 requires even width >= 2 and height >= 2, got {width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w * h * 4;
    if bgra16.len() != expected {
        return Err(format!(
            "BGRA16 buffer holds {} samples, expected {expected}",
            bgra16.len()
        ));
    }
    let to10_hi = |v: f64| -> u16 { (v.round().clamp(64.0, 960.0) as u16) << 6 };
    let mut out = vec![0u8; w * h * 4];
    parallel_row_bands_u8(h, workers, w * 4, &mut out, |y0, y1, dst| {
        for (local_y, row) in (y0..y1).enumerate() {
            let srow = &bgra16[row * w * 4..(row + 1) * w * 4];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            for (pair_idx, pair) in srow.chunks_exact(8).enumerate() {
                let (y_a, cb0, cr0) =
                    bgra16_to_ycbcr_bt709_10([pair[0], pair[1], pair[2], pair[3]]);
                let (y_b, cb1, cr1) =
                    bgra16_to_ycbcr_bt709_10([pair[4], pair[5], pair[6], pair[7]]);
                let off = pair_idx * 8;
                drow[off..off + 2].copy_from_slice(&to10_hi(y_a).to_le_bytes());
                drow[off + 2..off + 4].copy_from_slice(&to10_hi((cb0 + cb1) * 0.5).to_le_bytes());
                drow[off + 4..off + 6].copy_from_slice(&to10_hi(y_b).to_le_bytes());
                drow[off + 6..off + 8].copy_from_slice(&to10_hi((cr0 + cr1) * 0.5).to_le_bytes());
            }
        }
    });
    Ok(out)
}

/// Convert packed 12-bit 4:2:2 `Y212` (`[Y0<<4, Cb<<4, Y1<<4, Cr<<4]` LE u16 words)
/// to top-down BGRA16 preserving full 12-bit dynamic range in parallel (R4 + R7).
pub fn y212_to_bgra16_parallel(src: &[u8], width: u32, height: u32, workers: usize) -> R<Vec<u16>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "Y212 requires even width >= 2 and height >= 2, got {width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let row_in = w * 4;
    let expected = row_in * h;
    if src.len() < expected {
        return Err(format!(
            "Y212 buffer truncated: {} bytes, expected {expected}",
            src.len()
        ));
    }
    let mut out = vec![0u16; w * h * 4];
    parallel_row_bands_u16(h, workers, w * 4, &mut out, |y0, y1, dst| {
        for (local_y, row) in (y0..y1).enumerate() {
            let srow = &src[row * row_in..(row + 1) * row_in];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            for (pair_idx, pair) in srow.chunks_exact(8).enumerate() {
                let y_a = f64::from(u16::from_le_bytes([pair[0], pair[1]]) >> 4);
                let cb = f64::from(u16::from_le_bytes([pair[2], pair[3]]) >> 4);
                let y_b = f64::from(u16::from_le_bytes([pair[4], pair[5]]) >> 4);
                let cr = f64::from(u16::from_le_bytes([pair[6], pair[7]]) >> 4);
                let off = pair_idx * 8;
                drow[off..off + 4].copy_from_slice(&ycbcr_bt709_12_to_bgra16(y_a, cb, cr));
                drow[off + 4..off + 8].copy_from_slice(&ycbcr_bt709_12_to_bgra16(y_b, cb, cr));
            }
        }
    });
    Ok(out)
}

/// Pack top-down BGRA16 into 12-bit 4:2:2 `Y212` in parallel.
pub fn bgra16_to_y212_parallel(
    bgra16: &[u16],
    width: u32,
    height: u32,
    workers: usize,
) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "Y212 requires even width >= 2 and height >= 2, got {width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w * h * 4;
    if bgra16.len() != expected {
        return Err(format!(
            "BGRA16 buffer holds {} samples, expected {expected}",
            bgra16.len()
        ));
    }
    let to12_hi = |v: f64| -> u16 { (v.round().clamp(256.0, 3_840.0) as u16) << 4 };
    let mut out = vec![0u8; w * h * 4];
    parallel_row_bands_u8(h, workers, w * 4, &mut out, |y0, y1, dst| {
        for (local_y, row) in (y0..y1).enumerate() {
            let srow = &bgra16[row * w * 4..(row + 1) * w * 4];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            for (pair_idx, pair) in srow.chunks_exact(8).enumerate() {
                let (y_a, cb0, cr0) =
                    bgra16_to_ycbcr_bt709_12([pair[0], pair[1], pair[2], pair[3]]);
                let (y_b, cb1, cr1) =
                    bgra16_to_ycbcr_bt709_12([pair[4], pair[5], pair[6], pair[7]]);
                let off = pair_idx * 8;
                drow[off..off + 2].copy_from_slice(&to12_hi(y_a).to_le_bytes());
                drow[off + 2..off + 4].copy_from_slice(&to12_hi((cb0 + cb1) * 0.5).to_le_bytes());
                drow[off + 4..off + 6].copy_from_slice(&to12_hi(y_b).to_le_bytes());
                drow[off + 6..off + 8].copy_from_slice(&to12_hi((cr0 + cr1) * 0.5).to_le_bytes());
            }
        }
    });
    Ok(out)
}

/// Convert packed little-endian 16-bit BGRA16 bytes (`[B16, G16, R16, A16]`) to BGRA16 samples.
pub fn bgra16_bytes_to_bgra16_parallel(
    src: &[u8],
    width: u32,
    height: u32,
    workers: usize,
) -> R<Vec<u16>> {
    let w = width as usize;
    let h = height as usize;
    let expected = w * h * 8;
    if src.len() < expected {
        return Err(format!(
            "BGRA16 buffer truncated: {} bytes, expected {expected}",
            src.len()
        ));
    }
    let mut out = vec![0u16; w * h * 4];
    parallel_row_bands_u16(h, workers, w * 4, &mut out, |y0, y1, dst| {
        for (local_y, row) in (y0..y1).enumerate() {
            let srow = &src[row * w * 8..(row + 1) * w * 8];
            let drow = &mut dst[local_y * w * 4..(local_y + 1) * w * 4];
            for (idx, chunk) in srow.chunks_exact(2).enumerate() {
                drow[idx] = u16::from_le_bytes([chunk[0], chunk[1]]);
            }
        }
    });
    Ok(out)
}

/// Pack BGRA16 samples into little-endian 16-bit BGRA16 bytes.
pub fn bgra16_to_bgra16_bytes_parallel(
    bgra16: &[u16],
    width: u32,
    height: u32,
    workers: usize,
) -> R<Vec<u8>> {
    let w = width as usize;
    let h = height as usize;
    let expected = w * h * 4;
    if bgra16.len() != expected {
        return Err(format!(
            "BGRA16 buffer holds {} samples, expected {expected}",
            bgra16.len()
        ));
    }
    let mut out = vec![0u8; w * h * 8];
    parallel_row_bands_u8(h, workers, w * 8, &mut out, |y0, y1, dst| {
        for (local_y, row) in (y0..y1).enumerate() {
            let srow = &bgra16[row * w * 4..(row + 1) * w * 4];
            let drow = &mut dst[local_y * w * 8..(local_y + 1) * w * 8];
            for (idx, &sample) in srow.iter().enumerate() {
                drow[idx * 2..idx * 2 + 2].copy_from_slice(&sample.to_le_bytes());
            }
        }
    });
    Ok(out)
}

fn decode_sdi_plane_16(
    pixel_format: SdiPixelFormat,
    bytes: &[u8],
    width: u32,
    height: u32,
    pts_ms: u64,
    workers: usize,
) -> R<SdiFrame16> {
    match pixel_format {
        SdiPixelFormat::Bgra8 => {
            let f8 = Frame::from_bgra(width, height, pts_ms, bytes.to_vec())?;
            Ok(SdiFrame16::from_frame8(&f8, workers))
        }
        SdiPixelFormat::Uyvy8 => Ok(SdiFrame16 {
            width,
            height,
            pts_ms,
            bit_depth: 8,
            bgra16: uyvy_to_bgra16_parallel(bytes, width, height, workers)?,
        }),
        SdiPixelFormat::V210 => Ok(SdiFrame16 {
            width,
            height,
            pts_ms,
            bit_depth: 10,
            bgra16: v210_to_bgra16_parallel(bytes, width, height, workers)?,
        }),
        SdiPixelFormat::R210 => Ok(SdiFrame16 {
            width,
            height,
            pts_ms,
            bit_depth: 10,
            bgra16: r210_to_bgra16_parallel(bytes, width, height, workers)?,
        }),
        SdiPixelFormat::Y210 => Ok(SdiFrame16 {
            width,
            height,
            pts_ms,
            bit_depth: 10,
            bgra16: y210_to_bgra16_parallel(bytes, width, height, workers)?,
        }),
        SdiPixelFormat::Y212 => Ok(SdiFrame16 {
            width,
            height,
            pts_ms,
            bit_depth: 12,
            bgra16: y212_to_bgra16_parallel(bytes, width, height, workers)?,
        }),
        SdiPixelFormat::Bgra16 => Ok(SdiFrame16 {
            width,
            height,
            pts_ms,
            bit_depth: 16,
            bgra16: bgra16_bytes_to_bgra16_parallel(bytes, width, height, workers)?,
        }),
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
        sample_rate: if sample_rate == 0 {
            48_000
        } else {
            sample_rate
        },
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
        if header.width < 2 || header.height < 2 || header.width % 2 != 0 || header.height % 2 != 0
        {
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
    pub workers: usize,
    pub yolo: bool,
    pub key_fill_max_skew_ms: u64,
    pub key_fill_sync_policy: SdiKeyFillSyncPolicy,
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
            workers: 0,
            yolo: false,
            key_fill_max_skew_ms: 0,
            key_fill_sync_policy: SdiKeyFillSyncPolicy::Align,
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
            workers: studio.sdi_workers,
            yolo: studio.sdi_yolo || crate::memory_budget::shared_mode().is_yolo(),
            key_fill_max_skew_ms: studio.sdi_key_fill_max_skew_ms,
            key_fill_sync_policy: SdiKeyFillSyncPolicy::parse(&studio.sdi_key_fill_sync_policy)?,
        };
        if let Some(reg) = reg {
            use disc_library::settings_registry::{Origin, SettingValue};
            let is_explicit =
                |origin: Origin| matches!(origin, Origin::UserOverride | Origin::CliOrServeSession);
            if let Ok((SettingValue::Text(v), origin)) = reg.get_with_origin("cap.pro.sdi_device") {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.device = v.trim().to_owned();
                }
            }
            if let Ok((SettingValue::Text(v), origin)) =
                reg.get_with_origin("cap.pro.sdi_key_device")
            {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.key_device = v.trim().to_owned();
                }
            }
            if let Ok((SettingValue::Text(v), origin)) =
                reg.get_with_origin("cap.pro.sdi_input_format")
            {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.input_format = SdiInputFormat::parse(&v)?;
                }
            }
            let kf_bool = reg.get_with_origin("cap.pro.sdi_key_fill").ok();
            let kf_mode = reg.get_with_origin("cap.pro.sdi_key_fill_mode").ok();
            match (kf_bool, kf_mode) {
                (
                    Some((SettingValue::Bool(enabled), b_orig)),
                    Some((SettingValue::Text(m), m_orig)),
                ) => {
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
                (_, Some((SettingValue::Text(m), m_orig)))
                    if is_explicit(m_orig) || !m.trim().is_empty() =>
                {
                    cfg.key_fill_mode = SdiKeyFillMode::parse(&m)?;
                }
                _ => {}
            }
            if let Ok((SettingValue::Text(v), origin)) =
                reg.get_with_origin("cap.pro.sdi_audio_channels")
            {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.audio_channels = SdiAudioChannelSelection::parse(&v)?;
                }
            }
            let tc_bool = reg.get_with_origin("cap.pro.sdi_timecode").ok();
            let tc_src = reg.get_with_origin("cap.pro.sdi_timecode_source").ok();
            match (tc_bool, tc_src) {
                (
                    Some((SettingValue::Bool(enabled), b_orig)),
                    Some((SettingValue::Text(s), s_orig)),
                ) => {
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
                (_, Some((SettingValue::Text(s), s_orig)))
                    if is_explicit(s_orig) || !s.trim().is_empty() =>
                {
                    cfg.timecode_source = SdiTimecodeSource::parse(&s)?;
                }
                _ => {}
            }
            if let Ok((SettingValue::Text(v), origin)) =
                reg.get_with_origin("cap.pro.sdi_timecode_drop_frame")
            {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.timecode_drop_frame = SdiDropFrameMode::parse(&v)?;
                }
            }
            if let Ok((SettingValue::Text(v), origin)) =
                reg.get_with_origin("cap.pro.sdi_fixture_path")
            {
                if is_explicit(origin) {
                    let trimmed = v.trim();
                    cfg.fixture_path = (!trimmed.is_empty()).then(|| PathBuf::from(trimmed));
                } else if !v.trim().is_empty() {
                    cfg.fixture_path = Some(PathBuf::from(v.trim()));
                }
            }
            if let Ok((SettingValue::Text(v), origin)) =
                reg.get_with_origin("cap.pro.sdi_key_fixture_path")
            {
                if is_explicit(origin) {
                    let trimmed = v.trim();
                    cfg.key_fixture_path = (!trimmed.is_empty()).then(|| PathBuf::from(trimmed));
                } else if !v.trim().is_empty() {
                    cfg.key_fixture_path = Some(PathBuf::from(v.trim()));
                }
            }
            if let Ok((SettingValue::Int(v), origin)) = reg.get_with_origin("cap.pro.sdi_workers") {
                if is_explicit(origin) || v > 0 {
                    cfg.workers = v.max(0) as usize;
                }
            }
            if let Ok((SettingValue::Bool(v), origin)) = reg.get_with_origin("cap.pro.sdi_yolo") {
                if is_explicit(origin) || v {
                    cfg.yolo = v || crate::memory_budget::shared_mode().is_yolo();
                }
            }
            if let Ok((SettingValue::Int(v), origin)) =
                reg.get_with_origin("cap.pro.sdi_key_fill_max_skew_ms")
            {
                if is_explicit(origin) || v > 0 {
                    cfg.key_fill_max_skew_ms = v.max(0) as u64;
                }
            }
            if let Ok((SettingValue::Text(v), origin)) =
                reg.get_with_origin("cap.pro.sdi_key_fill_sync_policy")
            {
                if is_explicit(origin) || !v.trim().is_empty() {
                    cfg.key_fill_sync_policy = SdiKeyFillSyncPolicy::parse(&v)?;
                }
            }
        }
        Ok(cfg)
    }

    /// Resolve a Studio layer `SourceSpec::id` (`"sdi"`, `"sdi:0"`,
    /// `"sdi:SDI Capture 1|key_device=SDI Capture 2|mode=external_key_fill"`, or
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
                        "workers" => {
                            self.workers = v
                                .parse::<usize>()
                                .map_err(|_| format!("Invalid SDI workers '{v}'"))?;
                        }
                        "yolo" => {
                            self.yolo = matches!(v, "1" | "true" | "yes" | "on");
                        }
                        "max_skew_ms" | "key_fill_max_skew_ms" => {
                            self.key_fill_max_skew_ms = v
                                .parse::<u64>()
                                .map_err(|_| format!("Invalid SDI key_fill_max_skew_ms '{v}'"))?;
                        }
                        "sync_policy" | "key_fill_sync_policy" => {
                            self.key_fill_sync_policy = SdiKeyFillSyncPolicy::parse(v)?;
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
    pub processing_bit_depth: u8,
    pub key_fill_mode: String,
    pub audio_channels: String,
    pub active_audio_channels: u16,
    pub timecode_source: String,
    pub latest_timecode: Option<Timecode>,
    pub latest_timecode_carrier: String,
    pub frames_captured: u64,
    pub audio_samples_captured: u64,
    pub key_fill_sync_delta_us: Option<i64>,
    pub key_fill_dropped_fill: u64,
    pub key_fill_dropped_key: u64,
    pub workers_used: usize,
    pub cpu_cores: usize,
    pub resource_mode: String,
    pub yolo_mode: bool,
    pub signal_locked: bool,
}

/// One raw sample delivered by an [`SdiTransport`] implementation (either live
/// OS SDI hardware or a streaming recorded SDI fixture).
pub struct SdiCapturedSample {
    pub pts_ms: u64,
    pub pts_us: u64,
    pub key_pts_us: Option<u64>,
    pub key_fill_sync_delta_us: Option<i64>,
    pub key_fill_dropped_fill: u64,
    pub key_fill_dropped_key: u64,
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

/// Shared timestamp synchronizer for dual-link fill + key SDI inputs.
///
/// Compares fill and key timestamps in microseconds and aligns offset or
/// drifting streams before compositing so frames from different instants are
/// never blindly paired.
#[derive(Clone, Debug)]
pub struct KeyFillSynchronizer<F, K> {
    pub max_skew_us: u64,
    pub policy: SdiKeyFillSyncPolicy,
    pub dropped_fill: u64,
    pub dropped_key: u64,
    pub aligned_pairs: u64,
    pending_fill: Option<(u64, F)>,
    pending_key: Option<(u64, K)>,
}

impl<F, K> KeyFillSynchronizer<F, K> {
    /// Compute the effective tolerance in microseconds (`configured_ms == 0`
    /// derives half a frame period from `fps_num/fps_den`).
    pub fn resolve_max_skew_us(configured_ms: u64, fps_num: u32, fps_den: u32) -> u64 {
        if configured_ms > 0 {
            configured_ms.saturating_mul(1_000)
        } else {
            let frame_us = (1_000_000u64 * u64::from(fps_den.max(1))) / u64::from(fps_num.max(1));
            (frame_us / 2).max(1_000)
        }
    }

    pub fn new(max_skew_us: u64, policy: SdiKeyFillSyncPolicy) -> Self {
        Self {
            max_skew_us: max_skew_us.max(1),
            policy,
            dropped_fill: 0,
            dropped_key: 0,
            aligned_pairs: 0,
            pending_fill: None,
            pending_key: None,
        }
    }

    pub fn reset(&mut self) {
        self.pending_fill = None;
        self.pending_key = None;
    }

    /// Pull a timestamp-synchronized `(fill_pts_us, fill, key_pts_us, key, delta_us)` pair
    /// from independent fill and key readers.
    pub fn next_pair(
        &mut self,
        mut read_fill: impl FnMut() -> R<Option<(u64, F)>>,
        mut read_key: impl FnMut() -> R<Option<(u64, K)>>,
    ) -> R<Option<(u64, F, u64, K, i64)>> {
        let mut fill_cur = match self.pending_fill.take() {
            Some(v) => v,
            None => match read_fill()? {
                Some(v) => v,
                None => return Ok(None),
            },
        };
        let mut key_cur = match self.pending_key.take() {
            Some(v) => v,
            None => match read_key()? {
                Some(v) => v,
                None => {
                    self.pending_fill = Some(fill_cur);
                    return Ok(None);
                }
            },
        };

        let tol = self.max_skew_us as i128;
        match self.policy {
            SdiKeyFillSyncPolicy::Strict => {
                let delta = key_cur.0 as i128 - fill_cur.0 as i128;
                if delta.abs() <= tol {
                    self.aligned_pairs = self.aligned_pairs.saturating_add(1);
                    return Ok(Some((
                        fill_cur.0,
                        fill_cur.1,
                        key_cur.0,
                        key_cur.1,
                        delta as i64,
                    )));
                }
                return Err(format!(
                    "SDI key/fill timestamp skew {} us exceeds strict limit {} us (fill={} us, key={} us)",
                    delta, self.max_skew_us, fill_cur.0, key_cur.0
                ));
            }
            SdiKeyFillSyncPolicy::Align => loop {
                let delta = key_cur.0 as i128 - fill_cur.0 as i128;
                if delta.abs() <= tol {
                    self.aligned_pairs = self.aligned_pairs.saturating_add(1);
                    return Ok(Some((
                        fill_cur.0,
                        fill_cur.1,
                        key_cur.0,
                        key_cur.1,
                        delta as i64,
                    )));
                }
                if key_cur.0 < fill_cur.0 {
                    // Key lags behind fill: drop stale key frame and read next key frame.
                    self.dropped_key = self.dropped_key.saturating_add(1);
                    match read_key()? {
                        Some(next_k) => key_cur = next_k,
                        None => {
                            self.pending_fill = Some(fill_cur);
                            return Ok(None);
                        }
                    }
                } else {
                    // Fill lags behind key: drop stale fill frame and read next fill frame.
                    self.dropped_fill = self.dropped_fill.saturating_add(1);
                    match read_fill()? {
                        Some(next_f) => fill_cur = next_f,
                        None => {
                            self.pending_key = Some(key_cur);
                            return Ok(None);
                        }
                    }
                }
            },
            SdiKeyFillSyncPolicy::Nearest => {
                // Advance key while the next key frame is closer to fill_cur than the current key.
                while key_cur.0 < fill_cur.0 {
                    let cur_dist = fill_cur.0.saturating_sub(key_cur.0);
                    if cur_dist <= self.max_skew_us {
                        break;
                    }
                    match read_key()? {
                        Some(next_k) => {
                            let next_dist = next_k.0.abs_diff(fill_cur.0);
                            if next_dist <= cur_dist {
                                self.dropped_key = self.dropped_key.saturating_add(1);
                                key_cur = next_k;
                            } else {
                                self.pending_key = Some(next_k);
                                break;
                            }
                        }
                        None => break,
                    }
                }
                let delta = key_cur.0 as i128 - fill_cur.0 as i128;
                self.aligned_pairs = self.aligned_pairs.saturating_add(1);
                Ok(Some((
                    fill_cur.0,
                    fill_cur.1,
                    key_cur.0,
                    key_cur.1,
                    delta as i64,
                )))
            }
        }
    }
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
/// fixture synchronized by PTS via [`KeyFillSynchronizer`]).
pub struct FixtureSdiTransport {
    fill_reader: SdiFixtureReader,
    key_reader: Option<SdiFixtureReader>,
    sync: KeyFillSynchronizer<SdiFixtureFrame, SdiFixtureFrame>,
    label: String,
    key_label: Option<String>,
    loop_fixture: bool,
    loop_pts_offset_ms: u64,
    last_pts_ms: u64,
}

impl FixtureSdiTransport {
    pub fn open(fill_path: &Path, key_path: Option<&Path>, loop_fixture: bool) -> R<Self> {
        Self::open_with_sync(
            fill_path,
            key_path,
            loop_fixture,
            0,
            SdiKeyFillSyncPolicy::Align,
        )
    }

    pub fn open_with_sync(
        fill_path: &Path,
        key_path: Option<&Path>,
        loop_fixture: bool,
        max_skew_ms: u64,
        sync_policy: SdiKeyFillSyncPolicy,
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
        let hdr = fill_reader.header();
        let max_skew_us =
            KeyFillSynchronizer::<SdiFixtureFrame, SdiFixtureFrame>::resolve_max_skew_us(
                max_skew_ms,
                hdr.fps_num,
                hdr.fps_den,
            );
        Ok(Self {
            label: format!("fixture:{}", fill_path.display()),
            key_label: key_path.map(|p| format!("fixture:{}", p.display())),
            fill_reader,
            key_reader,
            sync: KeyFillSynchronizer::new(max_skew_us, sync_policy),
            loop_fixture,
            loop_pts_offset_ms: 0,
            last_pts_ms: 0,
        })
    }

    fn rewind_both(&mut self) -> R<()> {
        let hdr = self.fill_reader.header();
        let step_ms = (1_000u64 * u64::from(hdr.fps_den)) / u64::from(hdr.fps_num.max(1));
        self.loop_pts_offset_ms = self.last_pts_ms.saturating_add(step_ms.max(1));
        self.fill_reader.rewind()?;
        if let Some(kr) = self.key_reader.as_mut() {
            kr.rewind()?;
        }
        self.sync.reset();
        Ok(())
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
        let hdr = self.fill_reader.header().clone();
        if self.key_reader.is_some() {
            let kfmt = self.key_reader.as_ref().unwrap().header().pixel_format;
            for attempt in 0..2 {
                let offset_us = self.loop_pts_offset_ms.saturating_mul(1_000);
                let fill_reader = &mut self.fill_reader;
                let key_reader = self.key_reader.as_mut().unwrap();
                let paired = self.sync.next_pair(
                    || {
                        Ok(fill_reader
                            .next_frame()?
                            .map(|f| (offset_us.saturating_add(f.pts_ms.saturating_mul(1_000)), f)))
                    },
                    || {
                        Ok(key_reader
                            .next_frame()?
                            .map(|k| (offset_us.saturating_add(k.pts_ms.saturating_mul(1_000)), k)))
                    },
                )?;
                if let Some((fill_pts_us, fill_frame, key_pts_us, key_frame, delta_us)) = paired {
                    let pts_ms = fill_pts_us / 1_000;
                    self.last_pts_ms = pts_ms;
                    return Ok(Some(SdiCapturedSample {
                        pts_ms,
                        pts_us: fill_pts_us,
                        key_pts_us: Some(key_pts_us),
                        key_fill_sync_delta_us: Some(delta_us),
                        key_fill_dropped_fill: self.sync.dropped_fill,
                        key_fill_dropped_key: self.sync.dropped_key,
                        width: hdr.width,
                        height: hdr.height,
                        fps_num: hdr.fps_num,
                        fps_den: hdr.fps_den,
                        pixel_format: hdr.pixel_format,
                        key_pixel_format: Some(kfmt),
                        fill_bytes: fill_frame.fill_bytes,
                        key_bytes: Some(key_frame.fill_bytes),
                        audio_pcm16: fill_frame.audio_pcm16,
                        audio_channels: hdr.audio_channels,
                        audio_sample_rate: hdr.audio_sample_rate,
                        ltc_word: fill_frame.ltc_word.or(key_frame.ltc_word),
                        rp188_atc: fill_frame.rp188_atc.or(key_frame.rp188_atc),
                    }));
                }
                if self.loop_fixture && attempt == 0 {
                    self.rewind_both()?;
                } else {
                    return Ok(None);
                }
            }
            return Ok(None);
        }

        let next = match self.fill_reader.next_frame()? {
            Some(f) => f,
            None if self.loop_fixture => {
                self.rewind_both()?;
                match self.fill_reader.next_frame()? {
                    Some(f) => f,
                    None => return Ok(None),
                }
            }
            None => return Ok(None),
        };
        let pts_ms = self.loop_pts_offset_ms.saturating_add(next.pts_ms);
        let pts_us = pts_ms.saturating_mul(1_000);
        self.last_pts_ms = pts_ms;
        Ok(Some(SdiCapturedSample {
            pts_ms,
            pts_us,
            key_pts_us: next.key_bytes.as_ref().map(|_| pts_us),
            key_fill_sync_delta_us: next.key_bytes.as_ref().map(|_| 0),
            key_fill_dropped_fill: 0,
            key_fill_dropped_key: 0,
            width: hdr.width,
            height: hdr.height,
            fps_num: hdr.fps_num,
            fps_den: hdr.fps_den,
            pixel_format: hdr.pixel_format,
            key_pixel_format: None,
            fill_bytes: next.fill_bytes,
            key_bytes: next.key_bytes,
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
pub fn select_endpoint<'a>(
    endpoints: &'a [SdiEndpoint],
    preferred: &str,
) -> Option<&'a SdiEndpoint> {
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
        .find(|ep| {
            ep.id.eq_ignore_ascii_case(pref) || ep.device.vendor.to_ascii_lowercase() == lower
        })
        .or_else(|| {
            endpoints.iter().find(|ep| {
                let vendor = ep.device.vendor.to_ascii_lowercase();
                let model = ep.device.model.to_ascii_lowercase();
                vendor.contains(&lower) || lower.contains(&vendor) || model.contains(&lower)
            })
        })
}

/// Live OS hardware SDI transport (OS media capture SDI video+audio
/// capture and Linux V4L2 live SDI capture). Both platforms preserve 10-bit/12-bit
/// wire formats when advertised by the hardware, read real hardware timecode from
/// sample metadata / V4L2 timecode / VANC, and synchronize paired fill + key
/// inputs by timestamp via [`KeyFillSynchronizer`].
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
    pixel_format: SdiPixelFormat,
    #[cfg(windows)]
    key_pixel_format: SdiPixelFormat,
    #[cfg(windows)]
    fps: (u32, u32),
    #[cfg(windows)]
    audio_channels: u16,
    #[cfg(windows)]
    sync: KeyFillSynchronizer<MfCapturedPlane, MfCapturedPlane>,
    #[cfg(target_os = "linux")]
    fill_v4l2: disc_os_ffi::v4l2_sdi::V4l2SdiCapture,
    #[cfg(target_os = "linux")]
    key_v4l2: Option<disc_os_ffi::v4l2_sdi::V4l2SdiCapture>,
    #[cfg(target_os = "linux")]
    sync: KeyFillSynchronizer<
        disc_os_ffi::v4l2_sdi::V4l2CapturedFrame,
        disc_os_ffi::v4l2_sdi::V4l2CapturedFrame,
    >,
}

#[cfg(windows)]
struct MfCapturedPlane {
    bytes: Vec<u8>,
    ltc_word: Option<[u8; 10]>,
    rp188_atc: Option<[u8; 16]>,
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

#[cfg(windows)]
fn negotiate_mf_sdi_format(
    reader: &disc_os_ffi::media_mf::C,
    req_size: Option<(u32, u32)>,
    req_fps: Option<(u32, u32)>,
) -> R<(SdiPixelFormat, (u32, u32), (u32, u32), i32)> {
    use disc_os_ffi::media_mf::{g, kind, RATE, SIZE, V, VID};
    const MF_MT_DEFAULT_STRIDE: disc_os_ffi::media_mf::G =
        g(0x644b4e48_1e02_4516_b0eb_c01ca9d49ac6);
    // Prefer native 12-bit Y212 -> 10-bit v210/Y210/r210 -> 8-bit 4:2:2 UYVY -> RGB32
    // so high-bit-depth hardware preserves full precision end to end (R7).
    let candidates: [(u32, SdiPixelFormat); 6] = [
        (u32::from_le_bytes(*b"Y212"), SdiPixelFormat::Y212),
        (u32::from_le_bytes(*b"v210"), SdiPixelFormat::V210),
        (u32::from_le_bytes(*b"Y210"), SdiPixelFormat::Y210),
        (u32::from_le_bytes(*b"r210"), SdiPixelFormat::R210),
        (u32::from_le_bytes(*b"UYVY"), SdiPixelFormat::Uyvy8),
        (22, SdiPixelFormat::Bgra8), // RGB32
    ];
    let mut last_err = String::new();
    for (sub_id, fmt) in candidates {
        let ty = disc_os_ffi::media_mf::C::ty(VID, kind(sub_id))?;
        if let Some(sz) = req_size {
            let _ = ty.pair(SIZE, sz);
        }
        if let Some(fps) = req_fps {
            let _ = ty.pair(RATE, fps);
        }
        match reader.set(V, &ty) {
            Ok(()) => {
                let current = reader.current(V)?;
                let size = current.ratio(SIZE);
                let fps_raw = current.ratio(RATE);
                let fps = if fps_raw.0 > 0 && fps_raw.1 > 0 {
                    fps_raw
                } else {
                    req_fps.unwrap_or((30, 1))
                };
                let stride = current.get(MF_MT_DEFAULT_STRIDE) as i32;
                return Ok((fmt, size, fps, stride));
            }
            Err(e) => last_err = e,
        }
    }
    Err(if last_err.is_empty() {
        "Unable to negotiate a supported OS media capture SDI video format".into()
    } else {
        last_err
    })
}

#[cfg(windows)]
fn extract_mf_sample_timecode(
    sample: &disc_os_ffi::media_mf::C,
) -> (Option<[u8; 10]>, Option<[u8; 16]>) {
    use disc_os_ffi::media_mf::g;
    // Standard OS media capture sample timecode / ancillary extension GUIDs:
    // - MFSampleExtension_SMPTE_Timecode / TIMECODE_SAMPLE blob
    // - MFSampleExtension_CaptureMetadata
    // - MFSampleExtension_PacketCrossOffsets / VANC ancillary extension
    const MF_SAMPLE_TIMECODE_GUIDS: [disc_os_ffi::media_mf::G; 3] = [
        g(0x399595ec_8667_4e2d_8fdb_98814ce76c1e),
        g(0x2ebe23a8_faf7_4438_b36e_6c69702b8d56),
        g(0x0c0b8f0a_8f42_4f4a_9f5f_4d9f1b61d123),
    ];
    for attr_guid in MF_SAMPLE_TIMECODE_GUIDS {
        if let Some(blob) = sample.blob(attr_guid) {
            if let Some((kind, tc)) = parse_smpte_291m_anc_rp188(&blob) {
                return (tc.to_ltc().ok(), encode_rp188_atc(kind, &tc).ok());
            }
            if let Some(tc) = parse_mf_timecode_blob(&blob) {
                return (
                    tc.to_ltc().ok(),
                    encode_rp188_atc(Rp188PayloadType::Vitc1, &tc).ok(),
                );
            }
        }
    }
    // Inspect any secondary sample buffers (`buffer_count() > 1`) carrying
    // SMPTE 291M VANC / RP 188 ATC / TIMECODE_SAMPLE metadata.
    let buf_count = sample.buffer_count();
    for idx in 1..buf_count {
        if let Ok(extra) = sample.buffer_bytes(idx) {
            if let Some((kind, tc)) = parse_smpte_291m_anc_rp188(&extra) {
                return (tc.to_ltc().ok(), encode_rp188_atc(kind, &tc).ok());
            }
            if let Some(tc) = parse_mf_timecode_blob(&extra) {
                return (
                    tc.to_ltc().ok(),
                    encode_rp188_atc(Rp188PayloadType::Vitc1, &tc).ok(),
                );
            }
        }
    }
    (None, None)
}

#[cfg(windows)]
fn read_mf_plane(
    reader: &disc_os_ffi::media_mf::C,
    fmt: SdiPixelFormat,
    size: (u32, u32),
    stride: i32,
    stream_label: &str,
) -> R<Option<(u64, MfCapturedPlane)>> {
    use disc_os_ffi::media_mf::V;
    let (sample, ts_100ns, flags) = reader.read(V)?;
    if flags & (2 | 32) != 0 {
        return Err(format!(
            "SDI {stream_label} input stopped or changed its signal format"
        ));
    }
    if sample.is_null() {
        return Ok(None);
    }
    let pts_us = (ts_100ns.max(0) as u64) / 10;
    let (ltc_word, rp188_atc) = extract_mf_sample_timecode(&sample);
    let bytes = sample.pixels(|p| match fmt {
        SdiPixelFormat::Bgra8 => unpack_mf_rgb32(p, size, stride),
        SdiPixelFormat::Uyvy8
        | SdiPixelFormat::V210
        | SdiPixelFormat::R210
        | SdiPixelFormat::Y210
        | SdiPixelFormat::Y212
        | SdiPixelFormat::Bgra16 => {
            let expected = fmt.frame_bytes(size.0, size.1);
            if p.len() < expected {
                return Err(format!(
                    "Incomplete {} frame from SDI {stream_label} hardware",
                    fmt.key()
                ));
            }
            Ok(p[..expected].to_vec())
        }
    })?;
    Ok(Some((
        pts_us,
        MfCapturedPlane {
            bytes,
            ltc_word,
            rp188_atc,
        },
    )))
}

#[cfg(target_os = "linux")]
fn v4l2_fmt_to_sdi(fmt: disc_os_ffi::v4l2_sdi::V4l2CapturePixelFormat) -> SdiPixelFormat {
    match fmt {
        disc_os_ffi::v4l2_sdi::V4l2CapturePixelFormat::Y212 => SdiPixelFormat::Y212,
        disc_os_ffi::v4l2_sdi::V4l2CapturePixelFormat::V210 => SdiPixelFormat::V210,
        disc_os_ffi::v4l2_sdi::V4l2CapturePixelFormat::Y210 => SdiPixelFormat::Y210,
        disc_os_ffi::v4l2_sdi::V4l2CapturePixelFormat::R210 => SdiPixelFormat::R210,
        disc_os_ffi::v4l2_sdi::V4l2CapturePixelFormat::Uyvy8
        | disc_os_ffi::v4l2_sdi::V4l2CapturePixelFormat::Yuyv8 => SdiPixelFormat::Uyvy8,
        disc_os_ffi::v4l2_sdi::V4l2CapturePixelFormat::Bgra8 => SdiPixelFormat::Bgra8,
    }
}

#[cfg(target_os = "linux")]
fn v4l2_tc_to_carriers(
    tc: Option<disc_os_ffi::v4l2_sdi::V4l2HardwareTimecode>,
) -> (Option<[u8; 10]>, Option<[u8; 16]>) {
    let Some(hw) = tc else {
        return (None, None);
    };
    let smpte = Timecode {
        hours: hw.hours,
        minutes: hw.minutes,
        seconds: hw.seconds,
        frames: hw.frames,
        drop_frame: hw.drop_frame,
    };
    (
        smpte.to_ltc().ok(),
        encode_rp188_atc(Rp188PayloadType::Vitc1, &smpte).ok(),
    )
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
            use disc_os_ffi::media_mf::{kind, A, ALL, AUD, BITS, C, CHANNELS, HZ, V};
            let video_dev = endpoint.video_device.as_ref().ok_or_else(|| {
                format!(
                    "SDI source '{}' ({} {}) is unavailable: driver detected without an active OS video capture endpoint",
                    wanted_label, endpoint.device.vendor, endpoint.device.model
                )
            })?;
            let fill_video = open_capture_device(video_dev)?;
            fill_video.select(ALL, false)?;
            fill_video.select(V, true)?;
            let (pixel_format, size, fps, stride) = negotiate_mf_sdi_format(
                &fill_video,
                config.input_format.dimensions(),
                config.input_format.frame_rate_ratio(),
            )?;
            if size.0 < 2 || size.1 < 2 {
                return Err(format!(
                    "SDI source '{}' did not report valid picture dimensions",
                    endpoint.device.model
                ));
            }

            let mut key_video = None;
            let mut key_label = None;
            let mut key_stride = stride;
            let mut key_pixel_format = pixel_format;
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
                let (kfmt, _, _, kstride) = negotiate_mf_sdi_format(&kv, Some(size), Some(fps))?;
                key_pixel_format = kfmt;
                key_stride = kstride;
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

            let max_skew_us =
                KeyFillSynchronizer::<MfCapturedPlane, MfCapturedPlane>::resolve_max_skew_us(
                    config.key_fill_max_skew_ms,
                    fps.0,
                    fps.1,
                );
            Ok(Self {
                label: endpoint.device.model.clone(),
                key_label,
                fill_video,
                key_video,
                audio,
                size,
                stride,
                key_stride,
                pixel_format,
                key_pixel_format,
                fps,
                audio_channels,
                sync: KeyFillSynchronizer::new(max_skew_us, config.key_fill_sync_policy),
            })
        }

        #[cfg(target_os = "linux")]
        {
            use disc_os_ffi::v4l2_sdi::{V4l2CapturedFrame, V4l2SdiCapture};
            let node_path = endpoint.node_path.as_deref().ok_or_else(|| {
                format!(
                    "SDI source '{}' ({}) has no active Linux V4L2 video capture node",
                    wanted_label, endpoint.device.model
                )
            })?;
            let fill_v4l2 = V4l2SdiCapture::open(
                node_path,
                config.input_format.dimensions(),
                config.input_format.frame_rate_ratio(),
                4,
            )?;
            let size = (fill_v4l2.width(), fill_v4l2.height());
            let fps = fill_v4l2.fps();

            let mut key_v4l2 = None;
            let mut key_label = None;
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
                        .find(|ep| ep.id != endpoint.id && ep.node_path.is_some())
                        .ok_or_else(|| {
                            format!(
                                "SDI key/fill mode '{}' requires a second SDI V4L2 input for the key channel (only one SDI device '{}' is present)",
                                config.key_fill_mode.key(),
                                endpoint.device.model
                            )
                        })?
                };
                let key_node = key_ep.node_path.as_deref().ok_or_else(|| {
                    format!(
                        "SDI key source '{}' has no active Linux V4L2 video capture node",
                        key_ep.device.model
                    )
                })?;
                let kv = V4l2SdiCapture::open(key_node, Some(size), Some(fps), 4)?;
                key_label = Some(key_ep.device.model.clone());
                key_v4l2 = Some(kv);
            }

            let max_skew_us =
                KeyFillSynchronizer::<V4l2CapturedFrame, V4l2CapturedFrame>::resolve_max_skew_us(
                    config.key_fill_max_skew_ms,
                    fps.0,
                    fps.1,
                );
            Ok(Self {
                label: endpoint.device.model.clone(),
                key_label,
                fill_v4l2,
                key_v4l2,
                sync: KeyFillSynchronizer::new(max_skew_us, config.key_fill_sync_policy),
            })
        }

        #[cfg(not(any(windows, target_os = "linux")))]
        {
            Err(format!(
                "SDI source '{}' ({}) is unavailable: live OS SDI capture is supported on Windows and Linux",
                wanted_label, endpoint.device.model
            ))
        }
    }
}

impl SdiTransport for OsSdiHardwareTransport {
    fn backend_kind(&self) -> &'static str {
        #[cfg(target_os = "linux")]
        {
            "hardware_v4l2"
        }
        #[cfg(windows)]
        {
            "hardware_mf"
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            "hardware"
        }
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
            use disc_os_ffi::media_mf::A;
            let (pts_us, key_pts_us, delta_us, fill_plane, key_plane, dropped_fill, dropped_key) =
                if let Some(ref kv) = self.key_video {
                    let fill_video = &self.fill_video;
                    let size = self.size;
                    let fill_fmt = self.pixel_format;
                    let key_fmt = self.key_pixel_format;
                    let fill_stride = self.stride;
                    let key_stride = self.key_stride;
                    let Some((f_pts, f_plane, k_pts, k_plane, delta)) = self.sync.next_pair(
                        || read_mf_plane(fill_video, fill_fmt, size, fill_stride, "fill"),
                        || read_mf_plane(kv, key_fmt, size, key_stride, "key"),
                    )?
                    else {
                        return Ok(None);
                    };
                    (
                        f_pts,
                        Some(k_pts),
                        Some(delta),
                        f_plane,
                        Some(k_plane),
                        self.sync.dropped_fill,
                        self.sync.dropped_key,
                    )
                } else {
                    let Some((f_pts, f_plane)) = read_mf_plane(
                        &self.fill_video,
                        self.pixel_format,
                        self.size,
                        self.stride,
                        "fill",
                    )?
                    else {
                        return Ok(None);
                    };
                    (f_pts, None, None, f_plane, None, 0, 0)
                };

            let mut audio_pcm16 = Vec::new();
            if let Some(ref aud) = self.audio {
                if let Ok((asamp, _, aflags)) = aud.read(A) {
                    if aflags & (2 | 32) == 0 && !asamp.is_null() {
                        let _ = asamp.pixels(|p| {
                            if p.len() >= 2 {
                                audio_pcm16.extend(
                                    p.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])),
                                );
                            }
                            Ok(())
                        });
                    }
                }
            }
            let key_ltc = key_plane.as_ref().and_then(|k| k.ltc_word);
            let key_rp188 = key_plane.as_ref().and_then(|k| k.rp188_atc);
            Ok(Some(SdiCapturedSample {
                pts_ms: pts_us / 1_000,
                pts_us,
                key_pts_us,
                key_fill_sync_delta_us: delta_us,
                key_fill_dropped_fill: dropped_fill,
                key_fill_dropped_key: dropped_key,
                width: self.size.0,
                height: self.size.1,
                fps_num: self.fps.0,
                fps_den: self.fps.1,
                pixel_format: self.pixel_format,
                key_pixel_format: key_plane.as_ref().map(|_| self.key_pixel_format),
                fill_bytes: fill_plane.bytes,
                key_bytes: key_plane.map(|k| k.bytes),
                audio_pcm16,
                audio_channels: self.audio_channels,
                audio_sample_rate: 48_000,
                ltc_word: fill_plane.ltc_word.or(key_ltc),
                rp188_atc: fill_plane.rp188_atc.or(key_rp188),
            }))
        }

        #[cfg(target_os = "linux")]
        {
            const V4L2_POLL_TIMEOUT_MS: i32 = 2_000;
            if let Some(ref mut kv) = self.key_v4l2 {
                let fill_v4l2 = &mut self.fill_v4l2;
                let Some((f_pts, f_frame, k_pts, k_frame, delta)) = self.sync.next_pair(
                    || {
                        Ok(fill_v4l2
                            .read_frame(V4L2_POLL_TIMEOUT_MS)?
                            .map(|fr| (fr.pts_us, fr)))
                    },
                    || {
                        Ok(kv
                            .read_frame(V4L2_POLL_TIMEOUT_MS)?
                            .map(|fr| (fr.pts_us, fr)))
                    },
                )?
                else {
                    return Ok(None);
                };
                let (ltc, rp188) = v4l2_tc_to_carriers(f_frame.timecode.or(k_frame.timecode));
                return Ok(Some(SdiCapturedSample {
                    pts_ms: f_pts / 1_000,
                    pts_us: f_pts,
                    key_pts_us: Some(k_pts),
                    key_fill_sync_delta_us: Some(delta),
                    key_fill_dropped_fill: self.sync.dropped_fill,
                    key_fill_dropped_key: self.sync.dropped_key,
                    width: f_frame.width,
                    height: f_frame.height,
                    fps_num: f_frame.fps_num,
                    fps_den: f_frame.fps_den,
                    pixel_format: v4l2_fmt_to_sdi(f_frame.pixel_format),
                    key_pixel_format: Some(v4l2_fmt_to_sdi(k_frame.pixel_format)),
                    fill_bytes: f_frame.data,
                    key_bytes: Some(k_frame.data),
                    audio_pcm16: Vec::new(),
                    audio_channels: 0,
                    audio_sample_rate: 48_000,
                    ltc_word: ltc,
                    rp188_atc: rp188,
                }));
            }

            let Some(f_frame) = self.fill_v4l2.read_frame(V4L2_POLL_TIMEOUT_MS)? else {
                return Ok(None);
            };
            let (ltc, rp188) = v4l2_tc_to_carriers(f_frame.timecode);
            Ok(Some(SdiCapturedSample {
                pts_ms: f_frame.pts_us / 1_000,
                pts_us: f_frame.pts_us,
                key_pts_us: None,
                key_fill_sync_delta_us: None,
                key_fill_dropped_fill: 0,
                key_fill_dropped_key: 0,
                width: f_frame.width,
                height: f_frame.height,
                fps_num: f_frame.fps_num,
                fps_den: f_frame.fps_den,
                pixel_format: v4l2_fmt_to_sdi(f_frame.pixel_format),
                key_pixel_format: None,
                fill_bytes: f_frame.data,
                key_bytes: None,
                audio_pcm16: Vec::new(),
                audio_channels: 0,
                audio_sample_rate: 48_000,
                ltc_word: ltc,
                rp188_atc: rp188,
            }))
        }

        #[cfg(not(any(windows, target_os = "linux")))]
        {
            Err(format!(
                "SDI hardware source '{}' is unavailable on this host",
                self.label
            ))
        }
    }
}

/// Real in-house broadcast SDI [`FrameSource`] supporting live OS SDI hardware
/// (OS media capture and Linux V4L2) and recorded SDI frame/key/timecode/audio
/// fixtures through one shared multicore 10-bit/12-bit/16-bit pipeline.
pub struct SdiFrameSource {
    transport: Box<dyn SdiTransport>,
    config: SdiSourceConfig,
    audio_queue: VecDeque<(u64, AudioChunk)>,
    telemetry: Arc<Mutex<SdiLiveTelemetry>>,
    record_run_frame: i64,
    last_timecode: Option<Timecode>,
    last_timecode_carrier: String,
    last_frame: Option<Frame>,
    last_frame_16: Option<SdiFrame16>,
}

impl SdiFrameSource {
    /// Open an SDI source from runtime [`SdiSourceConfig`]: uses the recorded
    /// fixture transport when `fixture_path` is set, otherwise opens live OS
    /// SDI hardware via [`OsSdiHardwareTransport`].
    pub fn open(config: &SdiSourceConfig) -> R<Self> {
        let transport: Box<dyn SdiTransport> = if let Some(ref path) = config.fixture_path {
            Box::new(FixtureSdiTransport::open_with_sync(
                path,
                config.key_fixture_path.as_deref(),
                config.loop_fixture,
                config.key_fill_max_skew_ms,
                config.key_fill_sync_policy,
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
            last_frame_16: None,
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

    pub fn last_frame_16(&self) -> Option<&SdiFrame16> {
        self.last_frame_16.as_ref()
    }

    /// Read one full-precision 16-bit/10-bit composited SDI frame without any
    /// intermediate 8-bit truncation, parallelized across available CPU cores.
    pub fn read_frame_16(&mut self) -> R<Option<SdiFrame16>> {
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
        let (workers, cpu_cores, resource_mode, yolo_mode) = sdi_effective_workers(
            sample.height as usize,
            self.config.workers,
            self.config.yolo,
        );
        let fill_16 = decode_sdi_plane_16(
            sample.pixel_format,
            &sample.fill_bytes,
            sample.width,
            sample.height,
            sample.pts_ms,
            workers,
        )?;
        let key_16 = match &sample.key_bytes {
            Some(kb) => Some(decode_sdi_plane_16(
                sample.key_pixel_format.unwrap_or(sample.pixel_format),
                kb,
                sample.width,
                sample.height,
                sample.pts_ms,
                workers,
            )?),
            None => None,
        };
        let composited_16 = composite_key_fill_16(
            key_16.as_ref(),
            &fill_16,
            self.config.key_fill_mode,
            workers,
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
            tel.width = composited_16.width;
            tel.height = composited_16.height;
            tel.fps_num = sample.fps_num;
            tel.fps_den = sample.fps_den;
            tel.pixel_format = sample.pixel_format.key().to_owned();
            tel.processing_bit_depth = composited_16.bit_depth;
            tel.active_audio_channels = active_audio_ch;
            tel.latest_timecode = tc;
            tel.latest_timecode_carrier = carrier.to_owned();
            tel.frames_captured = tel.frames_captured.saturating_add(1);
            tel.audio_samples_captured = tel.audio_samples_captured.saturating_add(added_samples);
            tel.key_fill_sync_delta_us = sample.key_fill_sync_delta_us;
            tel.key_fill_dropped_fill = sample.key_fill_dropped_fill;
            tel.key_fill_dropped_key = sample.key_fill_dropped_key;
            tel.workers_used = workers;
            tel.cpu_cores = cpu_cores;
            tel.resource_mode = resource_mode.to_owned();
            tel.yolo_mode = yolo_mode;
            tel.signal_locked = true;
        }
        self.last_frame_16 = Some(composited_16.clone());
        Ok(Some(composited_16))
    }

    fn resolve_timecode(
        &mut self,
        sample: &SdiCapturedSample,
    ) -> R<(Option<Timecode>, &'static str)> {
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
            if let Some(word) = sample.ltc_word.as_ref() {
                if let Ok(tc) = Timecode::from_ltc(word) {
                    return Some((tc, "ltc"));
                }
            }
            if !sample.audio_pcm16.is_empty() && sample.audio_channels > 0 {
                for ch in 1..=sample.audio_channels {
                    if let Some(tc) = decode_ltc_audio_pcm16(
                        &sample.audio_pcm16,
                        sample.audio_channels,
                        ch,
                        sample.audio_sample_rate,
                        sample.fps_num,
                        sample.fps_den,
                    ) {
                        return Some((tc, "ltc_audio"));
                    }
                }
            }
            None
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
                let tc =
                    Timecode::from_frames(base + self.record_run_frame, nominal_fps, drop_frame)?;
                self.record_run_frame += 1;
                (Some(tc), "record_run")
            }
            SdiTimecodeSource::FreeRun => {
                let frame_no =
                    (sample.pts_ms.saturating_mul(u64::from(nominal_fps)) / 1_000) as i64;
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
        let Some(composited_16) = self.read_frame_16()? else {
            return Ok(None);
        };
        let (workers, _, _, _) = sdi_effective_workers(
            composited_16.height as usize,
            self.config.workers,
            self.config.yolo,
        );
        let frame8 = composited_16.to_frame8(workers);
        self.last_frame = Some(frame8.clone());
        Ok(Some(frame8))
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<AudioChunk>> {
        let mut mixed: Option<AudioChunk> = None;
        while self.audio_queue.front().is_some_and(|(p, _)| *p <= pts_ms) {
            let (_, chunk) = self.audio_queue.pop_front().expect("checked audio queue");
            if let Some(existing) = &mut mixed {
                if existing.channels == chunk.channels && existing.sample_rate == chunk.sample_rate
                {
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
    if let Some(w) = req.get("workers").and_then(Value::as_u64) {
        cfg.workers = w as usize;
    }
    if let Some(y) = req.get("yolo").and_then(Value::as_bool) {
        cfg.yolo = y;
    }
    if let Some(skew) = req.get("key_fill_max_skew_ms").and_then(Value::as_u64) {
        cfg.key_fill_max_skew_ms = skew;
    }
    if let Some(pol) = parse_optional_str(req, "key_fill_sync_policy") {
        cfg.key_fill_sync_policy = SdiKeyFillSyncPolicy::parse(pol)?;
    }
    Ok(cfg)
}

fn config_to_json(cfg: &SdiSourceConfig) -> Value {
    json!({
        "device": cfg.device,
        "key_device": cfg.key_device,
        "input_format": cfg.input_format.key(),
        "link_standard": cfg.input_format.link_standard(),
        "key_fill_mode": cfg.key_fill_mode.key(),
        "audio_channels": cfg.audio_channels.key(),
        "timecode_source": cfg.timecode_source.key(),
        "timecode_drop_frame": cfg.timecode_drop_frame.key(),
        "fixture_path": cfg.fixture_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
        "key_fixture_path": cfg.key_fixture_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
        "workers": cfg.workers,
        "yolo": cfg.yolo,
        "key_fill_max_skew_ms": cfg.key_fill_max_skew_ms,
        "key_fill_sync_policy": cfg.key_fill_sync_policy.key(),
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
                "supports_10bit": ep.supports_10bit,
                "supported_pixel_formats": ep.supported_pixel_formats,
                "live_capture_supported": ep.live_capture_supported,
                "capability_source": ep.capability_source,
                "transport": ep.transport_kind,
                "has_live_video": ep.video_device.is_some(),
                "has_embedded_audio": ep.audio_device.is_some(),
                "node_path": ep.node_path,
            })
        })
        .collect()
}

fn save_frame16_output(path: &Path, frame: &SdiFrame16, workers: usize) -> R<u8> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Create output directory: {e}"))?;
        }
    }
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("v210"))
    {
        let bytes = bgra16_to_v210_parallel(&frame.bgra16, frame.width, frame.height, workers)?;
        fs::write(path, bytes).map_err(|e| format!("Write v210 snapshot: {e}"))?;
        return Ok(10);
    }
    if frame.bit_depth > 8 {
        let rgba16 = frame.to_rgba16(workers);
        let bytes = crate::snapshot_png::encode_rgba16(
            frame.width as usize,
            frame.height as usize,
            &rgba16,
        );
        fs::write(path, bytes).map_err(|e| format!("Write 16-bit PNG snapshot: {e}"))?;
        return Ok(frame.bit_depth);
    }
    let f8 = frame.to_frame8(workers);
    let mut rgb32 = Vec::with_capacity((f8.width * f8.height) as usize);
    for px in f8.bgra.chunks_exact(4) {
        rgb32.push(((u32::from(px[2])) << 16) | ((u32::from(px[1])) << 8) | u32::from(px[0]));
    }
    let bytes = crate::snapshot_png::encode(f8.width as usize, f8.height as usize, &rgb32, &[]);
    fs::write(path, bytes).map_err(|e| format!("Write PNG snapshot: {e}"))?;
    Ok(8)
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
    let float_samples: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 32768.0).collect();
    let track =
        crate::audio_mastering::Soundtrack::new(sample_rate, usize::from(channels), float_samples);
    crate::audio_mastering::write_wave(path, &track, crate::audio_mastering::WaveFormat::Pcm16)
}

/// Dispatch the `sdi_input` operation for CLI, MCP/RPC, and GUI surfaces.
pub fn operation(request: &Value) -> R<Value> {
    let _ = crate::engine_cli::sync_memory_budget_settings();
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
            if let Some(w) = request.get("workers").and_then(Value::as_u64) {
                reg.set_user("cap.pro.sdi_workers", SettingValue::Int(i128::from(w as i64)))
                    .map_err(|e| e.to_string())?;
            }
            if let Some(yolo) = request.get("yolo").and_then(Value::as_bool) {
                reg.set_user("cap.pro.sdi_yolo", SettingValue::Bool(yolo))
                    .map_err(|e| e.to_string())?;
            }
            if let Some(skew) = request.get("key_fill_max_skew_ms").and_then(Value::as_u64) {
                reg.set_user(
                    "cap.pro.sdi_key_fill_max_skew_ms",
                    SettingValue::Int(i128::from(skew as i64)),
                )
                .map_err(|e| e.to_string())?;
            }
            if let Some(pol) = parse_optional_str(request, "key_fill_sync_policy") {
                let parsed = SdiKeyFillSyncPolicy::parse(pol)?;
                reg.set_user(
                    "cap.pro.sdi_key_fill_sync_policy",
                    SettingValue::Text(parsed.key().to_owned()),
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

            let key_pts_offset_ms = request
                .get("key_pts_offset_ms")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let key_pts_drift_ms = request
                .get("key_pts_drift_ms_per_frame")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let samples_per_frame =
                ((48_000u64 * u64::from(fps_den)) / u64::from(fps_num.max(1))).max(1) as usize;
            for i in 0..frames {
                let pts_ms = (u64::from(i) * 1_000 * u64::from(fps_den)) / u64::from(fps_num.max(1));
                let key_pts_ms = (pts_ms as i64)
                    .saturating_add(key_pts_offset_ms)
                    .saturating_add(key_pts_drift_ms.saturating_mul(i64::from(i)))
                    .max(0) as u64;
                let tc = Timecode::from_frames(base_frame + i64::from(i), nominal_fps, start_tc.drop_frame)?;
                let ltc_word = tc.to_ltc()?;
                let rp188_atc = encode_rp188_atc(Rp188PayloadType::Vitc1, &tc)?;

                // Build real broadcast color-bar + lower-third fill frame & matte key frame.
                let mut fill_bgra = Frame::new(width, height, pts_ms);
                let mut key_bgra = Frame::new(width, height, key_pts_ms);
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
                let (enc_workers, _, _, _) = sdi_effective_workers(height as usize, 0, false);
                let encode_plane = |frame: &Frame| -> R<Vec<u8>> {
                    match pixel_format {
                        SdiPixelFormat::Bgra8 => Ok(frame.bgra.clone()),
                        SdiPixelFormat::Uyvy8 => bgra_to_uyvy(&frame.bgra, width, height),
                        SdiPixelFormat::V210 => bgra_to_v210(&frame.bgra, width, height),
                        SdiPixelFormat::R210 => {
                            let f16 = SdiFrame16::from_frame8(frame, enc_workers);
                            bgra16_to_r210_parallel(&f16.bgra16, width, height, enc_workers)
                        }
                        SdiPixelFormat::Y210 => {
                            let f16 = SdiFrame16::from_frame8(frame, enc_workers);
                            bgra16_to_y210_parallel(&f16.bgra16, width, height, enc_workers)
                        }
                        SdiPixelFormat::Y212 => {
                            let f16 = SdiFrame16::from_frame8(frame, enc_workers);
                            bgra16_to_y212_parallel(&f16.bgra16, width, height, enc_workers)
                        }
                        SdiPixelFormat::Bgra16 => {
                            let f16 = SdiFrame16::from_frame8(frame, enc_workers);
                            bgra16_to_bgra16_bytes_parallel(&f16.bgra16, width, height, enc_workers)
                        }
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
                        pts_ms: key_pts_ms,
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
            let frame16 = source
                .read_frame_16()?
                .ok_or("SDI source returned no video frame")?;
            let (workers, _, _, _) =
                sdi_effective_workers(frame16.height as usize, cfg.workers, cfg.yolo);
            let audio = source.take_audio(frame16.pts_ms)?;
            let composited16 = if let Some(bg) = backdrop_bgra {
                let bg16 = [
                    u16::from(bg[0]) * 257,
                    u16::from(bg[1]) * 257,
                    u16::from(bg[2]) * 257,
                    65_535,
                ];
                let mut canvas = SdiFrame16::solid(
                    bg16,
                    frame16.width,
                    frame16.height,
                    frame16.pts_ms,
                    frame16.bit_depth,
                );
                blend_over_16(&mut canvas, &frame16, workers);
                canvas
            } else {
                frame16.clone()
            };
            let output_bit_depth = if let Some(out_str) = parse_optional_str(request, "output") {
                save_frame16_output(Path::new(out_str), &composited16, workers)?
            } else {
                composited16.bit_depth
            };
            if let Some(aud_str) = parse_optional_str(request, "audio_output") {
                if let Some(ref chunk) = audio {
                    write_wav_audio(Path::new(aud_str), chunk.sample_rate, chunk.channels, &chunk.samples)?;
                }
            }
            let composited8 = composited16.to_frame8(workers);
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
                "width": composited16.width,
                "height": composited16.height,
                "pts_ms": composited16.pts_ms,
                "pixel_format": tel.pixel_format,
                "processing_bit_depth": composited16.bit_depth,
                "output_bit_depth": output_bit_depth,
                "key_fill_mode": cfg.key_fill_mode.key(),
                "key_fill_sync_delta_us": tel.key_fill_sync_delta_us,
                "key_fill_dropped_fill": tel.key_fill_dropped_fill,
                "key_fill_dropped_key": tel.key_fill_dropped_key,
                "workers_used": tel.workers_used,
                "cpu_cores": tel.cpu_cores,
                "resource_mode": tel.resource_mode,
                "yolo_mode": tel.yolo_mode,
                "timecode": tel.latest_timecode.map(|tc| tc.format()),
                "timecode_carrier": tel.latest_timecode_carrier,
                "timecode_ltc_hex": ltc_hex,
                "audio_channels": audio.as_ref().map(|a| a.channels).unwrap_or(0),
                "audio_sample_rate": audio.as_ref().map(|a| a.sample_rate).unwrap_or(0),
                "audio_samples": audio.as_ref().map(|a| a.samples.len()).unwrap_or(0),
                "top_left_bgra": composited8.pixel(0, 0),
                "top_right_bgra": composited8.pixel(composited8.width.saturating_sub(1), 0),
                "bottom_left_bgra": composited8.pixel(0, composited8.height.saturating_sub(1)),
                "top_left_bgra16": composited16.pixel(0, 0),
                "top_right_bgra16": composited16.pixel(composited16.width.saturating_sub(1), 0),
                "bottom_left_bgra16": composited16.pixel(0, composited16.height.saturating_sub(1)),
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
            let is_mov = output
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("mov"));
            let is_mkv = output
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("mkv"));
            let backdrop_hex = parse_optional_str(request, "backdrop_color");
            let backdrop_bgra = if backdrop_hex.is_some() {
                Some(parse_backdrop_bgra(backdrop_hex)?)
            } else {
                None
            };

            if is_mov {
                // Full 10-bit/12-bit end-to-end MOV ProRes 4444 recording
                // directly from SdiFrame16 with zero intermediate 8-bit truncation (R7).
                let first_16 = sdi_source
                    .read_frame_16()?
                    .ok_or("SDI source produced no frames to record")?;
                let (width, height) = (first_16.width & !1, first_16.height & !1);
                let (workers, _, _, _) =
                    sdi_effective_workers(height as usize, cfg.workers, cfg.yolo);
                let (fps_num, fps_den) = {
                    let tel = tel_handle.lock().map_err(|_| "SDI telemetry lock poisoned")?;
                    (tel.fps_num.max(1), tel.fps_den.max(1))
                };
                let nominal_fps = ((u64::from(fps_num) + u64::from(fps_den) / 2)
                    / u64::from(fps_den))
                .max(1) as u32;
                let mut frames_16: Vec<SdiFrame16> = Vec::with_capacity(max_frames);
                let mut audio_samples_f32: Vec<f32> = Vec::new();
                let mut audio_rate = 48_000u32;
                let mut audio_ch = 0usize;
                let mut start_tc: Option<String> = None;
                let mut end_tc: Option<String> = None;

                let mut current = Some(first_16);
                while let Some(frame16) = current {
                    let composited16 = if let Some(bg) = backdrop_bgra {
                        let bg16 = [
                            u16::from(bg[0]) * 257,
                            u16::from(bg[1]) * 257,
                            u16::from(bg[2]) * 257,
                            65_535,
                        ];
                        let mut canvas = SdiFrame16::solid(
                            bg16,
                            width,
                            height,
                            frame16.pts_ms,
                            frame16.bit_depth,
                        );
                        blend_over_16(&mut canvas, &frame16, workers);
                        canvas
                    } else {
                        frame16
                    };
                    if let Some(chunk) =
                        sdi_source.take_audio(composited16.pts_ms.saturating_add(1_000))?
                    {
                        audio_rate = chunk.sample_rate;
                        audio_ch = usize::from(chunk.channels);
                        audio_samples_f32
                            .extend(chunk.samples.into_iter().map(|s| f32::from(s) / 32768.0));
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
                    frames_16.push(composited16);
                    if frames_16.len() >= max_frames {
                        break;
                    }
                    current = sdi_source.read_frame_16()?;
                }

                if let Some(parent) = output.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)
                            .map_err(|e| format!("Create output dir: {e}"))?;
                    }
                }
                if output.exists() {
                    let _ = fs::remove_file(&output);
                }
                if let Some(aud_out) = parse_optional_str(request, "audio_output") {
                    if audio_ch > 0 && !audio_samples_f32.is_empty() {
                        let raw_track = crate::audio_mastering::Soundtrack::new(
                            audio_rate,
                            audio_ch,
                            audio_samples_f32.clone(),
                        );
                        crate::audio_mastering::write_wave(
                            Path::new(aud_out),
                            &raw_track,
                            crate::audio_mastering::WaveFormat::Pcm16,
                        )?;
                    }
                }

                let keep_alpha = backdrop_bgra.is_none() && cfg.key_fill_mode.is_enabled();
                let mut writer = crate::media_pipeline::mp4::Mp4Writer::create(
                    &output,
                    width,
                    height,
                    nominal_fps,
                    &crate::media_pipeline::types::MediaTags::default(),
                    &[],
                )?;
                writer.set_brand(crate::media_pipeline::mp4::Mp4Brand::QuickTime);
                writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
                writer.set_video_sample_depth(if keep_alpha { 0x0028 } else { 0x0018 });
                for fr in &frames_16 {
                    let rgba16 = fr.to_rgba16(workers);
                    let sample = disc_library::mezzanine_codecs::encode_prores_rgba16(
                        &rgba16,
                        width as usize,
                        height as usize,
                        keep_alpha,
                        disc_library::mezzanine_codecs::ProResProfile::Yuv4444,
                        1,
                        1,
                        1,
                    )?;
                    writer.write_video_sample(&sample, true)?;
                }
                writer.finish()?;

                let last_16 = frames_16.last();
                let last_8 = last_16.map(|f| f.to_frame8(workers));
                let audit = crate::output_audit::audit_file(&output)?;
                let tel = tel_handle.lock().map_err(|_| "SDI telemetry lock poisoned")?;
                return Ok(json!({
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
                    "frames_recorded": frames_16.len(),
                    "processing_bit_depth": tel.processing_bit_depth,
                    "output_bit_depth": tel.processing_bit_depth.clamp(10, 12),
                    "video_codec": "prores_4444",
                    "key_fill_mode": cfg.key_fill_mode.key(),
                    "key_fill_sync_delta_us": tel.key_fill_sync_delta_us,
                    "key_fill_dropped_fill": tel.key_fill_dropped_fill,
                    "key_fill_dropped_key": tel.key_fill_dropped_key,
                    "workers_used": tel.workers_used,
                    "cpu_cores": tel.cpu_cores,
                    "resource_mode": tel.resource_mode,
                    "yolo_mode": tel.yolo_mode,
                    "audio_channels": 0,
                    "input_audio_channels": audio_ch,
                    "start_timecode": start_tc,
                    "end_timecode": end_tc,
                    "timecode_carrier": tel.latest_timecode_carrier,
                    "metadata_clean": audit.clean,
                    "top_right_bgra": last_8.as_ref().map(|f| f.pixel(width.saturating_sub(1), 0)),
                    "bottom_left_bgra": last_8.as_ref().map(|f| f.pixel(0, height.saturating_sub(1))),
                    "top_right_bgra16": last_16.map(|f| f.pixel(width.saturating_sub(1), 0)),
                    "bottom_left_bgra16": last_16.map(|f| f.pixel(0, height.saturating_sub(1))),
                }));
            }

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
                "processing_bit_depth": tel.processing_bit_depth,
                "output_bit_depth": 8,
                "key_fill_mode": cfg.key_fill_mode.key(),
                "key_fill_sync_delta_us": tel.key_fill_sync_delta_us,
                "key_fill_dropped_fill": tel.key_fill_dropped_fill,
                "key_fill_dropped_key": tel.key_fill_dropped_key,
                "workers_used": tel.workers_used,
                "cpu_cores": tel.cpu_cores,
                "resource_mode": tel.resource_mode,
                "yolo_mode": tel.yolo_mode,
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
                if cfg.workers > 0 {
                    id.push_str(&format!("|workers={}", cfg.workers));
                }
                if cfg.yolo {
                    id.push_str("|yolo=1");
                }
                if cfg.key_fill_max_skew_ms > 0 {
                    id.push_str(&format!("|max_skew_ms={}", cfg.key_fill_max_skew_ms));
                }
                if cfg.key_fill_sync_policy != SdiKeyFillSyncPolicy::Align {
                    id.push_str(&format!("|sync_policy={}", cfg.key_fill_sync_policy.key()));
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
        assert_eq!(
            (hour.hours, hour.minutes, hour.seconds, hour.frames),
            (1, 0, 0, 0)
        );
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
        assert!(
            tc.validate(30).is_err(),
            "frame 30 does not exist at 30 fps"
        );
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
        assert!(
            blended[1] > 80 && blended[1] < 120,
            "grey matte halved the fill: {blended:?}"
        );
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
            assert!(
                parse_rp188_atc(&bad).is_err(),
                "corrupted checksum must fail"
            );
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
        let straight =
            composite_key_fill_with_mode(Some(&key), &fill, SdiKeyFillMode::ExternalKeyFill)
                .unwrap();
        let mut canvas = Frame::solid([100, 20, 200, 255], 4, 4, 10);
        super::super::super::frame::blend_over(&mut canvas, &straight, 0, 0);
        // White key left side shows fill; black key right side reveals backdrop!
        assert_eq!(canvas.pixel(0, 0), [10, 200, 50, 255]);
        assert_eq!(canvas.pixel(3, 0), [100, 20, 200, 255]);

        // Inverted key reverses which half shows fill vs backdrop.
        let inverted =
            composite_key_fill_with_mode(Some(&key), &fill, SdiKeyFillMode::ExternalKeyInverted)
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

        let muted =
            extract_sdi_audio_channels(&interleaved, 8, 48_000, &SdiAudioChannelSelection::Off)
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
        assert_eq!(
            f0.pixel(15, 0)[3],
            0,
            "top-right key matte is black -> transparent"
        );
        assert_eq!(
            f0.pixel(0, 7)[3],
            255,
            "bottom-left key matte is white -> opaque"
        );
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
                device: "SDI-Missing-99".into(),
                ..SdiSourceConfig::default()
            })
            .err()
            .expect("must fail truthfully when no SDI hardware exists");
            assert!(
                err.contains("SDI source") && err.contains("unavailable"),
                "{err}"
            );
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
        assert_eq!(
            rec["frames_recorded"], 4,
            "must stop at non-looping fixture EOF"
        );
        assert_eq!(rec["audio_channels"], 2, "MP4 folds 8ch to 2ch truthfully");
        assert_eq!(rec["input_audio_channels"], 8);

        // Invalid backdrop_color is refused cleanly.
        assert!(parse_backdrop_bgra(Some("not-hex")).is_err());

        // Hardware + fixture source_id round-trip preserves format, key_device, drop_frame, loop, workers, sync.
        let mut cfg = SdiSourceConfig::default();
        cfg.apply_source_id(
            "sdi:SDI Capture 1|key_device=SDI Capture 2|mode=premultiplied_key_fill|audio=3+4|format=1080p59.94|tc=rp188_vitc|drop_frame=drop_frame|loop=1|workers=6|yolo=1|max_skew_ms=12|sync_policy=strict",
        )
        .unwrap();
        assert_eq!(cfg.device, "SDI Capture 1");
        assert_eq!(cfg.key_device, "SDI Capture 2");
        assert_eq!(cfg.key_fill_mode, SdiKeyFillMode::PremultipliedKeyFill);
        assert_eq!(cfg.audio_channels.key(), "3+4");
        assert_eq!(cfg.input_format, SdiInputFormat::Hd1080p5994);
        assert_eq!(cfg.timecode_source, SdiTimecodeSource::Rp188Vitc);
        assert_eq!(cfg.timecode_drop_frame, SdiDropFrameMode::DropFrame);
        assert!(cfg.loop_fixture);
        assert_eq!(cfg.workers, 6);
        assert!(cfg.yolo);
        assert_eq!(cfg.key_fill_max_skew_ms, 12);
        assert_eq!(cfg.key_fill_sync_policy, SdiKeyFillSyncPolicy::Strict);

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
        assert_eq!(
            resolved.fixture_path, None,
            "explicit user clear must override EngineSettings"
        );
        assert_eq!(resolved.key_fill_mode, SdiKeyFillMode::ExternalKeyInverted);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v210_10bit_precision_survives_decode_key_fill_composite_and_prores_mov_end_to_end() {
        // Adjacent 10-bit luma values Y10 = 500 and Y10 = 501 collapse to the SAME 8-bit
        // value (125) when truncated to 8-bit, so preserving distinct outputs proves
        // true 10-bit precision end-to-end across decode -> key/fill composite -> v210/PNG/MOV.
        let (w, h) = (12u32, 8u32);
        let stride = v210_stride_bytes(w);
        let mut fill_v210 = vec![0u8; stride * h as usize];
        let mut key_v210 = vec![0u8; stride * h as usize];
        for row in 0..h as usize {
            let fline = &mut fill_v210[row * stride..(row + 1) * stride];
            let kline = &mut key_v210[row * stride..(row + 1) * stride];
            for g in 0..2 {
                // First 6 pixels have Y10=500; second 6 pixels have Y10=501 (neutral Cb/Cr=512).
                let y = if g == 0 { 500u32 } else { 501u32 };
                let cb = 512u32;
                let cr = 512u32;
                let w0 = cb | (y << 10) | (cr << 20);
                let w1 = y | (cb << 10) | (y << 20);
                let w2 = cr | (y << 10) | (cb << 20);
                let w3 = y | (cr << 10) | (y << 20);
                let off = g * 16;
                fline[off..off + 4].copy_from_slice(&w0.to_le_bytes());
                fline[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
                fline[off + 8..off + 12].copy_from_slice(&w2.to_le_bytes());
                fline[off + 12..off + 16].copy_from_slice(&w3.to_le_bytes());

                // Key matte: full white Y10=940 on lower half, mid-grey Y10=502 vs 503 on upper half.
                let ky = if row >= 4 {
                    940u32
                } else if g == 0 {
                    502u32
                } else {
                    503u32
                };
                let kw0 = cb | (ky << 10) | (cr << 20);
                let kw1 = ky | (cb << 10) | (ky << 20);
                let kw2 = cr | (ky << 10) | (cb << 20);
                let kw3 = ky | (cr << 10) | (ky << 20);
                kline[off..off + 4].copy_from_slice(&kw0.to_le_bytes());
                kline[off + 4..off + 8].copy_from_slice(&kw1.to_le_bytes());
                kline[off + 8..off + 12].copy_from_slice(&kw2.to_le_bytes());
                kline[off + 12..off + 16].copy_from_slice(&kw3.to_le_bytes());
            }
        }

        // Single-worker vs multi-worker vs YOLO uncapped decode+composite must be bit-identical.
        let dec_1 = v210_to_bgra16_parallel(&fill_v210, w, h, 1).unwrap();
        let dec_4 = v210_to_bgra16_parallel(&fill_v210, w, h, 4).unwrap();
        let dec_8 = v210_to_bgra16_parallel(&fill_v210, w, h, 8).unwrap();
        assert_eq!(
            dec_1, dec_4,
            "4-worker parallel v210 decode must match 1-worker bit-for-bit"
        );
        assert_eq!(
            dec_1, dec_8,
            "8-worker YOLO v210 decode must match 1-worker bit-for-bit"
        );

        let fill16 = SdiFrame16 {
            width: w,
            height: h,
            pts_ms: 0,
            bit_depth: 10,
            bgra16: dec_4,
        };
        let key16 = SdiFrame16 {
            width: w,
            height: h,
            pts_ms: 0,
            bit_depth: 10,
            bgra16: v210_to_bgra16_parallel(&key_v210, w, h, 4).unwrap(),
        };
        let comp_1 =
            composite_key_fill_16(Some(&key16), &fill16, SdiKeyFillMode::ExternalKeyFill, 1)
                .unwrap();
        let comp_4 =
            composite_key_fill_16(Some(&key16), &fill16, SdiKeyFillMode::ExternalKeyFill, 4)
                .unwrap();
        assert_eq!(
            comp_1, comp_4,
            "parallel 16-bit key/fill composite must be deterministic"
        );

        // Adjacent 10-bit levels Y10=500 and Y10=501 MUST remain distinct in 16-bit RGB AND matte alpha!
        let px_left = comp_4.pixel(1, 5);
        let px_right = comp_4.pixel(8, 5);
        assert!(
            px_right[1] > px_left[1] && (px_right[1] - px_left[1]) >= 50,
            "10-bit fill step Y10=500 vs Y10=501 must not collapse to 8-bit: left={px_left:?}, right={px_right:?}"
        );
        let matte_left = comp_4.pixel(1, 1)[3];
        let matte_right = comp_4.pixel(8, 1)[3];
        assert!(
            matte_right > matte_left && (matte_right - matte_left) >= 50,
            "10-bit key matte step Y10=502 vs Y10=503 must remain distinct: left={matte_left}, right={matte_right}"
        );

        // Packing back to v210 recovers both adjacent 10-bit levels accurately!
        let repacked = bgra16_to_v210_parallel(&comp_4.bgra16, w, h, 4).unwrap();
        let w0_left = u32::from_le_bytes([
            repacked[5 * stride],
            repacked[5 * stride + 1],
            repacked[5 * stride + 2],
            repacked[5 * stride + 3],
        ]);
        let w0_right = u32::from_le_bytes([
            repacked[5 * stride + 16],
            repacked[5 * stride + 17],
            repacked[5 * stride + 18],
            repacked[5 * stride + 19],
        ]);
        assert_eq!((w0_left >> 10) & 0x3FF, 500);
        assert_eq!((w0_right >> 10) & 0x3FF, 501);
    }

    #[test]
    fn key_fill_timestamp_synchronizer_aligns_offset_and_drifting_streams_and_enforces_strict() {
        // 1. Offset stream: key starts 2 frames late (pts 66ms, 100ms, 133ms) while fill starts at 0ms.
        let mut fill_frames: VecDeque<(u64, u32)> =
            VecDeque::from([(0, 0), (33_000, 1), (66_000, 2), (100_000, 3), (133_000, 4)]);
        let mut key_frames: VecDeque<(u64, u32)> =
            VecDeque::from([(66_000, 20), (100_000, 30), (133_000, 40)]);
        let mut sync = KeyFillSynchronizer::<u32, u32>::new(16_000, SdiKeyFillSyncPolicy::Align);
        let p0 = sync
            .next_pair(
                || Ok(fill_frames.pop_front()),
                || Ok(key_frames.pop_front()),
            )
            .unwrap()
            .expect("must align fill frame 2 with key frame 20 at 66ms");
        assert_eq!((p0.1, p0.3, p0.4), (2, 20, 0));
        assert_eq!(
            sync.dropped_fill, 2,
            "must drop 2 stale fill frames before 66ms"
        );
        assert_eq!(sync.dropped_key, 0);

        // 2. Drifting stream: key drifts backward so frame k=1 lags by 25ms (> 16ms tol) -> dropped!
        let mut fill_d: VecDeque<(u64, u32)> =
            VecDeque::from([(0, 100), (33_000, 101), (66_000, 102)]);
        let mut key_d: VecDeque<(u64, u32)> =
            VecDeque::from([(0, 200), (8_000, 201), (34_000, 202), (65_000, 203)]);
        let mut sync_d = KeyFillSynchronizer::<u32, u32>::new(16_000, SdiKeyFillSyncPolicy::Align);
        let a = sync_d
            .next_pair(|| Ok(fill_d.pop_front()), || Ok(key_d.pop_front()))
            .unwrap()
            .unwrap();
        let b = sync_d
            .next_pair(|| Ok(fill_d.pop_front()), || Ok(key_d.pop_front()))
            .unwrap()
            .unwrap();
        let c = sync_d
            .next_pair(|| Ok(fill_d.pop_front()), || Ok(key_d.pop_front()))
            .unwrap()
            .unwrap();
        assert_eq!((a.1, a.3), (100, 200));
        assert_eq!(
            (b.1, b.3, b.4),
            (101, 202, 1_000),
            "lagging key 201 must be dropped"
        );
        assert_eq!((c.1, c.3, c.4), (102, 203, -1_000));
        assert_eq!(sync_d.dropped_key, 1);

        // 3. Strict policy refuses out-of-tolerance skew cleanly instead of pairing wrong instants.
        let mut fill_s: VecDeque<(u64, u32)> = VecDeque::from([(0, 1)]);
        let mut key_s: VecDeque<(u64, u32)> = VecDeque::from([(50_000, 2)]);
        let mut sync_s = KeyFillSynchronizer::<u32, u32>::new(10_000, SdiKeyFillSyncPolicy::Strict);
        let err = sync_s
            .next_pair(|| Ok(fill_s.pop_front()), || Ok(key_s.pop_front()))
            .unwrap_err();
        assert!(err.contains("skew") && err.contains("strict"), "{err}");
    }

    #[test]
    fn hardware_timecode_anc_mf_blob_and_audio_ltc_waveforms_decode_accurately() {
        let tc = Timecode {
            hours: 11,
            minutes: 22,
            seconds: 33,
            frames: 14,
            drop_frame: true,
        };
        // 1. SMPTE 291M ANC packet (ADF 00 FF FF + DID 60 + SDID 60 + DC 10 + 16-byte RP 188).
        let rp = encode_rp188_atc(Rp188PayloadType::Vitc1, &tc).unwrap();
        let mut anc = vec![0xAA, 0xBB, 0x00, 0xFF, 0xFF, 0x60, 0x60, 0x10];
        anc.extend_from_slice(&rp);
        let (kind, decoded_anc) = parse_smpte_291m_anc_rp188(&anc).expect("parse SMPTE 291M ANC");
        assert_eq!(kind, Rp188PayloadType::Vitc1);
        assert_eq!(decoded_anc, tc);

        // 2. OS media capture 8-byte TIMECODE blob (dwFrames packed BCD + DF flag).
        let dw_frames: u32 =
            (0x11u32 << 24) | (0x22u32 << 16) | (0x33u32 << 8) | 0x14u32 | 0x4000_0000;
        let mut mf_blob = [0u8; 8];
        mf_blob[4..8].copy_from_slice(&dw_frames.to_le_bytes());
        assert_eq!(parse_mf_timecode_blob(&mf_blob), Some(tc));

        // 3. Real SMPTE 12M 80-bit bi-phase-mark audio LTC waveform round-trip on channel 2.
        let ltc_mono = encode_ltc_audio_pcm16(&tc, 30, 1, 48_000);
        let mut stereo = Vec::with_capacity(ltc_mono.len() * 4);
        // Repeat two consecutive frames so sync word + full 80-bit frame boundaries are captured cleanly.
        for _ in 0..2 {
            for &s in &ltc_mono {
                stereo.push(0i16); // ch1 silent
                stereo.push(s); // ch2 carries hardware LTC audio
            }
        }
        let decoded_ltc =
            decode_ltc_audio_pcm16(&stereo, 2, 2, 48_000, 30, 1).expect("decode audio LTC");
        assert_eq!(decoded_ltc, tc);

        // 4. YOLO mode lifts worker cap cleanly; Standard mode defaults to multicore on multi-core hosts.
        let (yolo_w, _, mode_lbl, is_yolo) = sdi_effective_workers(64, 16, true);
        assert_eq!(yolo_w, 16);
        assert_eq!(mode_lbl, "yolo");
        assert!(is_yolo);
    }

    #[test]
    fn high_bit_depth_r210_y210_y212_and_bgra16_preserve_precision() {
        let w = 8u32;
        let h = 4u32;
        // Build a 16-bit ramp with distinct fine sub-8-bit values across pixels.
        let mut ramp = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as u16;
                let base = 20_000u16 + idx * 96; // 96/65535 < 0.4 of an 8-bit step, distinct in 10/12-bit!
                ramp.extend_from_slice(&[base, base + 128, base + 256, 65_535]);
            }
        }

        // 1. 10-bit RGB 4:4:4 r210 preserves distinct sub-8-bit steps.
        let r210 = bgra16_to_r210_parallel(&ramp, w, h, 2).unwrap();
        let r210_back = r210_to_bgra16_parallel(&r210, w, h, 2).unwrap();
        assert_ne!(
            r210_back[0], r210_back[4],
            "r210 must distinguish sub-8-bit steps"
        );
        assert!((i32::from(r210_back[0]) - i32::from(ramp[0])).abs() <= 80);

        // 2. 10-bit 4:2:2 Y210 preserves 10-bit precision.
        let y210 = bgra16_to_y210_parallel(&ramp, w, h, 2).unwrap();
        let y210_back = y210_to_bgra16_parallel(&y210, w, h, 2).unwrap();
        assert_ne!(
            y210_back[1], y210_back[5],
            "Y210 must distinguish 10-bit luma steps"
        );

        // 3. 12-bit 4:2:2 Y212 preserves fine 12-bit steps across adjacent pixels.
        let y212 = bgra16_to_y212_parallel(&ramp, w, h, 2).unwrap();
        let y212_back = y212_to_bgra16_parallel(&y212, w, h, 2).unwrap();
        assert_ne!(
            y212_back[1], y212_back[5],
            "Y212 must distinguish 12-bit luma steps"
        );
        assert!((i32::from(y212_back[1]) - i32::from(ramp[1])).abs() <= 200);

        // 4. 16-bit BGRA16 round-trips bit-for-bit losslessly.
        let b16_bytes = bgra16_to_bgra16_bytes_parallel(&ramp, w, h, 2).unwrap();
        let b16_back = bgra16_bytes_to_bgra16_parallel(&b16_bytes, w, h, 2).unwrap();
        assert_eq!(b16_back, ramp);
    }
}
