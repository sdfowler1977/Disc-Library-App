//! Sony Wave64 (`.w64`) container import.
//!
//! Wave64 is a 64-bit descendant of RIFF WAVE: every chunk carries a 16-byte
//! GUID marker instead of a four-byte tag, chunk sizes are 64-bit little
//! endian and include the chunk header, and every chunk footprint is padded
//! back to an 8-byte boundary. This module parses that layout in house —
//! `riff`, `wave`, `fmt `, `fact` and `data` chunks are recognised by GUID,
//! optional chunks (`levl`, `list`, `junk`, `bext` and friends) are inventoried
//! and skipped by size — and decodes the container's encodings: integer PCM
//! (8/16/24/32-bit), IEEE floating point (32/64-bit), mu-law and A-law,
//! either as bare format tags or wrapped in an EXTENSIBLE header.
//!
//! Decoding is streaming and parallel: the data chunk is split on frame
//! boundaries across worker threads (all cores by default, or an explicit
//! worker count), each worker decodes its own segment, and the segments are
//! reassembled in order. Sample fidelity is preserved on the resulting
//! [`Soundtrack`]: native integer depths keep their exact values, float
//! sources carry `source_pcm_float`, and 64-bit floats are additionally kept
//! as `source_f64_samples`.
//!
//! Malformed, truncated, or unsupported files are reported as scoped errors
//! that name the failing chunk or field rather than panicking.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use serde_json::{json, Value};

use disc_library::audio_codecs::AudioFormat;
use crate::audio_io::{write_media, MediaProgram};
use crate::audio_mastering::Soundtrack;

/// The operation name this module serves.
pub const OPERATION: &str = "wave64_import";

/// The target encodings the `wave64_import.format` field and setting accept.
/// `auto` follows the output path's extension (or falls back to WAV when the
/// output path is derived); every other entry must match that extension.
pub const FORMAT_CHOICES: &[&str] = &[
    "auto", "wav", "wave", "flac", "alac", "m4a", "mp3", "mp2", "aac", "ac3", "aiff", "aifc",
    "ogg", "opus",
];

/// The error a cancelled import reports; callers key on the word "cancelled".
pub const CANCELLED: &str = "The Wave64 import was cancelled";

/// The served-RPC input schema for this operation: the same fields the CLI
/// and the operations panel accept, so every runtime parameter is reachable
/// from the RPC surface too.
pub fn schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["source"],
        "properties": {
            "action": {"type": "string", "enum": ["probe", "convert"]},
            "source": {"type": "string", "minLength": 1},
            "output": {"type": "string", "minLength": 1},
            "format": {"type": "string", "enum": FORMAT_CHOICES},
            "workers": {"type": "integer", "minimum": 0},
            "overwrite": {"type": "boolean"}
        }
    })
}

/// The 16-byte GUID of a Wave64 `riff` chunk, exactly as it appears on disk.
pub const GUID_RIFF: [u8; 16] = [
    0x72, 0x69, 0x66, 0x66, 0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00,
    0x00,
];
const GUID_WAVE: [u8; 16] = [
    0x77, 0x61, 0x76, 0x65, 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
/// The 16-byte GUID of a Wave64 `fmt ` chunk: the format header.
pub const GUID_FMT: [u8; 16] = [
    0x66, 0x6D, 0x74, 0x20, 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
const GUID_FACT: [u8; 16] = [
    0x66, 0x61, 0x63, 0x74, 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
/// The 16-byte GUID of a Wave64 `data` chunk: the sample data itself.
pub const GUID_DATA: [u8; 16] = [
    0x64, 0x61, 0x74, 0x61, 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
const GUID_LEVL: [u8; 16] = [
    0x6C, 0x65, 0x76, 0x6C, 0xF3, 0xAC, 0xD3, 0x11, 0xD1, 0x8C, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
const GUID_LIST: [u8; 16] = [
    0x6C, 0x69, 0x73, 0x74, 0x2F, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00,
    0x00,
];
const GUID_JUNK: [u8; 16] = [
    0x6A, 0x75, 0x6E, 0x6B, 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
const GUID_BEXT: [u8; 16] = [
    0x62, 0x65, 0x78, 0x74, 0xF3, 0xAC, 0xD3, 0xAA, 0xD1, 0x8C, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
const GUID_ACID: [u8; 16] = [
    0x6D, 0x07, 0x1C, 0xEA, 0xA3, 0xEF, 0x78, 0x4C, 0x90, 0x57, 0x7F, 0x79, 0xEE, 0x25, 0x2A,
    0xAE,
];
const GUID_MARKER: [u8; 16] = [
    0x56, 0x62, 0xF7, 0xAB, 0x2D, 0x39, 0xD2, 0x11, 0x86, 0xC7, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
const GUID_SUMLIST: [u8; 16] = [
    0xBC, 0x94, 0x5F, 0x92, 0x5A, 0x52, 0xD2, 0x11, 0x86, 0xDC, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];

/// WAVE format tags.
const FORMAT_PCM: u16 = 0x0001;
const FORMAT_IEEE_FLOAT: u16 = 0x0003;
const FORMAT_ALAW: u16 = 0x0006;
const FORMAT_MULAW: u16 = 0x0007;
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// The trailing 14 bytes every KSDATAFORMAT subformat GUID shares after its
/// two-byte tag, matching the extensible layout already used for WAVE files.
const SUBFORMAT_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// One of the encodings this container defines, resolved from a format tag
/// (bare or inside an EXTENSIBLE header) and the header's bit depth.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Wave64Encoding {
    /// Integer PCM at the given bit depth.
    Pcm { bits: u16 },
    /// IEEE floating point at the given bit depth.
    Float { bits: u16 },
    /// 8-bit mu-law (G.711).
    MuLaw,
    /// 8-bit A-law (G.711).
    Alaw,
}

impl Wave64Encoding {
    /// Resolve a format tag and bit depth to a decodable encoding, refusing
    /// anything the container does not define with a scoped error.
    fn resolve(code: u16, bits: u16) -> Result<Self, String> {
        match (code, bits) {
            (FORMAT_PCM, 8) | (FORMAT_PCM, 16) | (FORMAT_PCM, 24) | (FORMAT_PCM, 32) => {
                Ok(Self::Pcm { bits })
            }
            (FORMAT_IEEE_FLOAT, 32) | (FORMAT_IEEE_FLOAT, 64) => Ok(Self::Float { bits }),
            (FORMAT_ALAW, 8) => Ok(Self::Alaw),
            (FORMAT_MULAW, 8) => Ok(Self::MuLaw),
            _ => Err(format!(
                "Unsupported Wave64 encoding {code:#06x} at {bits} bits"
            )),
        }
    }

    /// The canonical encoding name reported by probes and receipts.
    pub fn name(self) -> &'static str {
        match self {
            Self::Pcm { bits: 8 } => "pcm_u8",
            Self::Pcm { bits: 16 } => "pcm_s16le",
            Self::Pcm { bits: 24 } => "pcm_s24le",
            Self::Pcm { bits: 32 } => "pcm_s32le",
            Self::Pcm { .. } => "pcm",
            Self::Float { bits: 32 } => "pcm_f32le",
            Self::Float { bits: 64 } => "pcm_f64le",
            Self::Float { .. } => "pcm_float",
            Self::MuLaw => "pcm_mulaw",
            Self::Alaw => "pcm_alaw",
        }
    }

    /// Bytes one sample occupies on disk.
    fn word(self) -> usize {
        match self {
            Self::Pcm { bits } => usize::from(bits) / 8,
            Self::Float { bits } => usize::from(bits) / 8,
            Self::MuLaw | Self::Alaw => 1,
        }
    }

    /// The bit depth this encoding decodes to once expanded to linear PCM.
    fn linear_bits(self) -> u16 {
        match self {
            Self::MuLaw | Self::Alaw => 16,
            other => match other {
                Self::Pcm { bits } | Self::Float { bits } => bits,
                _ => 0,
            },
        }
    }

    /// Decode one interleaved sample from its on-disk bytes to a normalised
    /// float, matching the container's reference decoders.
    fn decode_sample(self, bytes: &[u8]) -> f32 {
        match self {
            Self::Pcm { bits: 8 } => (f32::from(bytes[0]) - 128.0) / 128.0,
            Self::Pcm { bits: 16 } => f32::from(i16::from_le_bytes(bytes[..2].try_into().unwrap()))
                / 32768.0,
            Self::Pcm { bits: 24 } => {
                let raw = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]);
                let signed = if bytes[2] & 0x80 != 0 { raw | !0xFFFFFFu32 as i32 } else { raw };
                signed as f32 / 8388608.0
            }
            Self::Pcm { bits: 32 } => {
                i32::from_le_bytes(bytes[..4].try_into().unwrap()) as f32 / 2147483648.0
            }
            Self::Float { bits: 32 } => f32::from_le_bytes(bytes[..4].try_into().unwrap()),
            Self::Float { bits: 64 } => {
                f64::from_le_bytes(bytes[..8].try_into().unwrap()) as f32
            }
            Self::MuLaw => f32::from(ulaw_to_i16(bytes[0])) / 32768.0,
            Self::Alaw => f32::from(alaw_to_i16(bytes[0])) / 32768.0,
            // `resolve` only yields the depths above, so a depth outside them
            // has no reference decoder and decodes to silence.
            Self::Pcm { .. } | Self::Float { .. } => 0.0,
        }
    }

    /// Decode one sample to its exact 64-bit value when the source is a
    /// 64-bit float, for callers that keep the extra precision.
    fn decode_sample_f64(self, bytes: &[u8]) -> Option<f64> {
        match self {
            Self::Float { bits: 64 } => Some(f64::from_le_bytes(bytes[..8].try_into().unwrap())),
            _ => None,
        }
    }
}

/// Expand one mu-law byte to a 16-bit linear sample (G.711, ISDN convention).
fn ulaw_to_i16(u_val: u8) -> i16 {
    const BIAS: i32 = 0x84;
    let u_val = !u_val;
    let mut t = ((i32::from(u_val & 0x0F)) << 3) + BIAS;
    t <<= (u_val & 0x70) >> 4;
    if u_val & 0x80 != 0 {
        (BIAS - t) as i16
    } else {
        (t - BIAS) as i16
    }
}

/// Expand one A-law byte to a 16-bit linear sample (G.711).
fn alaw_to_i16(a_val: u8) -> i16 {
    let a_val = a_val ^ 0x55;
    let quant = (i32::from(a_val & 0x0F)) << 4;
    let seg = (a_val & 0x70) >> 4;
    let t = match seg {
        0 => quant + 8,
        1 => quant + 0x108,
        seg => (quant + 0x108) << (seg - 1),
    };
    if a_val & 0x80 != 0 {
        t as i16
    } else {
        -t as i16
    }
}

/// A parsed `fmt ` chunk: the container's audio geometry and encoding.
#[derive(Clone, Debug)]
pub struct Wave64Format {
    /// The format tag as written (EXTENSIBLE stays EXTENSIBLE).
    pub format_tag: u16,
    /// The resolved encoding the samples decode with.
    pub encoding: Wave64Encoding,
    pub channels: usize,
    pub sample_rate: u32,
    pub byte_rate: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    /// The EXTENSIBLE channel mask, when the header carries one.
    pub channel_mask: Option<u32>,
    /// The EXTENSIBLE valid bits per sample, when the header carries one.
    pub valid_bits: Option<u16>,
}

impl Wave64Format {
    /// Bytes one complete frame occupies on disk.
    pub fn frame_bytes(&self) -> usize {
        self.encoding.word() * self.channels
    }
}

/// The container facts a probe reports, plus the located data chunk.
#[derive(Clone, Debug)]
pub struct Wave64Facts {
    pub format: Wave64Format,
    /// Frame count claimed by the `fact` chunk, when present.
    pub fact_frames: Option<u64>,
    /// Byte offset of the data chunk body.
    pub data_offset: u64,
    /// Bytes of sample data actually present (clipped to the file).
    pub data_bytes: u64,
    /// Complete frames the data chunk holds.
    pub frames: u64,
    /// The `riff` chunk's declared total size.
    pub riff_size: u64,
    /// The file size on disk.
    pub file_size: u64,
    /// Inventory of optional chunks as (name, size) pairs, in file order.
    pub chunks: Vec<(String, u64)>,
}

impl Wave64Facts {
    /// The probe document this container reports.
    pub fn to_json(&self) -> Value {
        let chunks: Vec<Value> = self
            .chunks
            .iter()
            .map(|(name, size)| json!([name, size]))
            .collect();
        json!({
            "container": "wave64",
            "encoding": self.format.encoding.name(),
            "format_tag": self.format.format_tag,
            "channels": self.format.channels,
            "sample_rate": self.format.sample_rate,
            "byte_rate": self.format.byte_rate,
            "block_align": self.format.block_align,
            "bit_depth": self.format.bits_per_sample,
            "channel_mask": self.format.channel_mask,
            "valid_bits": self.format.valid_bits,
            "frames": self.frames,
            "fact_frames": self.fact_frames,
            "data_offset": self.data_offset,
            "data_bytes": self.data_bytes,
            "riff_size": self.riff_size,
            "file_size": self.file_size,
            "chunks": chunks,
        })
    }
}

/// A fully parsed Wave64 file: geometry plus the located data chunk.
#[derive(Clone, Debug)]
pub struct Wave64 {
    pub facts: Wave64Facts,
}

/// True when `data` begins with a Wave64 `riff` GUID. Used to detect the
/// container alongside the other file signatures before any decode.
pub fn is_wave64(data: &[u8]) -> bool {
    data.len() >= GUID_RIFF.len() && data[..GUID_RIFF.len()] == GUID_RIFF
}

fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

fn guid_name(guid: &[u8; 16]) -> String {
    for (known, name) in [
        (&GUID_RIFF, "riff"),
        (&GUID_WAVE, "wave"),
        (&GUID_FMT, "fmt"),
        (&GUID_FACT, "fact"),
        (&GUID_DATA, "data"),
        (&GUID_LEVL, "levl"),
        (&GUID_LIST, "list"),
        (&GUID_JUNK, "junk"),
        (&GUID_BEXT, "bext"),
        (&GUID_ACID, "acid"),
        (&GUID_MARKER, "marker"),
        (&GUID_SUMLIST, "sumlist"),
    ] {
        if known == guid {
            return (*name).to_owned();
        }
    }
    format!("{:02x?}", &guid[..4])
}

/// Parse the `fmt ` chunk body, resolving bare and EXTENSIBLE headers.
fn parse_fmt(body: &[u8]) -> Result<Wave64Format, String> {
    if body.len() < 16 {
        return Err("Truncated Wave64 format chunk".into());
    }
    let format_tag = read_u16(body, 0);
    let mut code = format_tag;
    let mut channel_mask = None;
    let mut valid_bits = None;
    if format_tag == FORMAT_EXTENSIBLE {
        if body.len() < 40 {
            return Err("Truncated Wave64 extensible format chunk".into());
        }
        let cb_size = read_u16(body, 16);
        if cb_size < 22 {
            return Err("Invalid Wave64 extensible format chunk".into());
        }
        let bits = read_u16(body, 14);
        let declared_valid = read_u16(body, 18);
        if declared_valid > bits {
            return Err("Invalid Wave64 valid bits in format chunk".into());
        }
        if body[26..40] != SUBFORMAT_TAIL {
            return Err("Unknown Wave64 extensible subformat".into());
        }
        code = read_u16(body, 24);
        channel_mask = Some(read_u32(body, 20));
        valid_bits = if declared_valid == 0 {
            None
        } else {
            Some(declared_valid)
        }
    }
    let channels = usize::from(read_u16(body, 2));
    let sample_rate = read_u32(body, 4);
    let byte_rate = read_u32(body, 8);
    let block_align = read_u16(body, 12);
    let bits_per_sample = read_u16(body, 14);
    let encoding = Wave64Encoding::resolve(code, bits_per_sample)?;
    if channels == 0 {
        return Err("The Wave64 file carries no channels".into());
    }
    if sample_rate == 0 {
        return Err("The Wave64 file carries no sample clock".into());
    }
    let expected = encoding.word() * channels;
    if block_align != 0 && usize::from(block_align) != expected {
        return Err(format!(
            "Wave64 block align {block_align} does not match the {expected}-byte frame"
        ));
    }
    Ok(Wave64Format {
        format_tag,
        encoding,
        channels,
        sample_rate,
        byte_rate,
        block_align: if block_align == 0 {
            expected as u16
        } else {
            block_align
        },
        bits_per_sample,
        channel_mask,
        valid_bits,
    })
}

/// Walk the GUID chunks of an open Wave64 file, collecting geometry and the
/// located data chunk. Every failure is a scoped error naming the chunk.
fn parse<R: Read + Seek>(mut file: R, file_size: u64) -> Result<Wave64, String> {
    let mut head = [0u8; 24];
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("Failed to seek the Wave64 file: {e}"))?;
    file.read_exact(&mut head)
        .map_err(|_| "Truncated Wave64 header".to_owned())?;
    if !is_wave64(&head) {
        return Err("Not a Wave64 file".into());
    }
    let riff_size = read_u64(&head, 16);
    if riff_size < 40 {
        return Err(format!("Invalid Wave64 riff size {riff_size}"));
    }
    if riff_size > file_size {
        return Err(format!(
            "Wave64 riff size {riff_size} exceeds the {file_size}-byte file"
        ));
    }
    let mut wave = [0u8; 16];
    file.read_exact(&mut wave)
        .map_err(|_| "Truncated Wave64 wave marker".to_owned())?;
    if wave != GUID_WAVE {
        return Err("Missing Wave64 wave marker".into());
    }

    let mut format: Option<Wave64Format> = None;
    let mut fact_frames: Option<u64> = None;
    let mut data: Option<(u64, u64)> = None;
    let mut chunks: Vec<(String, u64)> = Vec::new();
    let mut pos = 40u64;
    while pos < file_size {
        if pos % 8 != 0 {
            let skip = 8 - pos % 8;
            if file_size - pos < skip {
                break;
            }
            file.seek(SeekFrom::Start(pos + skip))
                .map_err(|e| format!("Failed to seek the Wave64 file: {e}"))?;
            pos += skip;
        }
        if file_size - pos < 24 {
            return Err("Truncated Wave64 chunk header".into());
        }
        let mut guid = [0u8; 16];
        let mut size_bytes = [0u8; 8];
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Failed to seek the Wave64 file: {e}"))?;
        file.read_exact(&mut guid)
            .map_err(|_| "Truncated Wave64 chunk header".to_owned())?;
        file.read_exact(&mut size_bytes)
            .map_err(|_| "Truncated Wave64 chunk header".to_owned())?;
        let size = read_u64(&size_bytes, 0);
        if size < 24 {
            return Err(format!("Invalid Wave64 {} chunk size {size}", guid_name(&guid)));
        }
        if pos.checked_add(size).is_none_or(|end| end > file_size) {
            return Err(format!(
                "Truncated Wave64 {} chunk: {size} bytes declared at {pos}",
                guid_name(&guid)
            ));
        }
        let body = size - 24;
        if guid == GUID_FMT {
            if format.is_some() {
                return Err("Duplicate Wave64 format chunk".into());
            }
            let mut body_bytes = vec![0u8; body as usize];
            file.read_exact(&mut body_bytes)
                .map_err(|_| "Truncated Wave64 format chunk".to_owned())?;
            format = Some(parse_fmt(&body_bytes)?);
        } else if guid == GUID_FACT {
            if body < 8 {
                return Err("Truncated Wave64 fact chunk".into());
            }
            let mut body_bytes = [0u8; 8];
            file.read_exact(&mut body_bytes)
                .map_err(|_| "Truncated Wave64 fact chunk".to_owned())?;
            fact_frames = Some(read_u64(&body_bytes, 0));
        } else if guid == GUID_DATA {
            if data.is_some() {
                return Err("Duplicate Wave64 data chunk".into());
            }
            let offset = pos + 24;
            let bytes = body.min(file_size - offset);
            data = Some((offset, bytes));
        } else {
            chunks.push((guid_name(&guid), size));
        }
        pos = pos.saturating_add(size);
        if size % 8 != 0 {
            pos = pos.saturating_add(8 - size % 8);
        }
    }

    let format = format.ok_or("Missing Wave64 format chunk")?;
    let (data_offset, raw_data_bytes) = data.ok_or("Missing Wave64 data chunk")?;
    let frame_bytes = format.frame_bytes() as u64;
    let remainder = raw_data_bytes % frame_bytes;
    let data_bytes = if remainder == 0 {
        raw_data_bytes
    } else if raw_data_bytes % 8 == 0 && remainder < 8 {
        // Wave64 chunks are 8-byte aligned; some writers fold the 1..7 zero
        // alignment bytes into the declared data chunk size. Verify that the
        // trailing bytes past the last complete frame are zero padding before
        // trimming them, so genuinely truncated frames still fail cleanly.
        let pad_len = remainder as usize;
        let aligned_bytes = raw_data_bytes - remainder;
        let mut tail = [0u8; 7];
        file.seek(SeekFrom::Start(data_offset + aligned_bytes))
            .map_err(|e| format!("Failed to seek the Wave64 file: {e}"))?;
        file.read_exact(&mut tail[..pad_len])
            .map_err(|_| "Truncated Wave64 data chunk".to_owned())?;
        if tail[..pad_len].iter().all(|&byte| byte == 0) {
            aligned_bytes
        } else {
            return Err(format!(
                "Incomplete frame in Wave64 data chunk: {raw_data_bytes} bytes at {frame_bytes} per frame"
            ));
        }
    } else {
        return Err(format!(
            "Incomplete frame in Wave64 data chunk: {raw_data_bytes} bytes at {frame_bytes} per frame"
        ));
    };
    let frames = data_bytes / frame_bytes;
    Ok(Wave64 {
        facts: Wave64Facts {
            format,
            fact_frames,
            data_offset,
            data_bytes,
            frames,
            riff_size,
            file_size,
            chunks,
        },
    })
}

fn open_and_parse(path: &Path) -> Result<Wave64, String> {
    let file =
        File::open(path).map_err(|e| format!("Failed to open the Wave64 file: {e}"))?;
    let file_size = file
        .metadata()
        .map_err(|e| format!("Failed to read the Wave64 file: {e}"))?
        .len();
    parse(file, file_size)
}

/// Read a Wave64 file's container facts without decoding its samples.
pub fn probe(path: &Path) -> Result<Wave64Facts, String> {
    Ok(open_and_parse(path)?.facts)
}

/// [`probe`] over bytes already in memory, so content detection and metadata
/// extraction can identify a Wave64 file without opening it a second time.
pub fn probe_bytes(data: &[u8]) -> Result<Wave64Facts, String> {
    Ok(parse(std::io::Cursor::new(data), data.len() as u64)?.facts)
}

/// Resolve the worker count: zero (or absent) means every available core,
/// and an explicit count is honoured, capped by the frame count so every
/// worker decodes at least one frame.
fn resolve_workers(requested: usize, frames: usize) -> usize {
    let automatic = thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let workers = if requested == 0 {
        automatic
    } else {
        requested
    };
    workers.max(1).min(frames.max(1))
}

/// Split `frames` into `workers` contiguous frame ranges, largest first.
fn frame_ranges(frames: usize, workers: usize) -> Vec<(usize, usize)> {
    let per = frames / workers;
    let remainder = frames % workers;
    let mut ranges = Vec::with_capacity(workers);
    let mut start = 0;
    for index in 0..workers {
        let len = per + usize::from(index < remainder);
        ranges.push((start, start + len));
        start += len;
    }
    ranges
}

/// Decode one worker segment of the data chunk into normalised float samples.
fn decode_segment(
    encoding: Wave64Encoding,
    data: &[u8],
    out: &mut [f32],
    mut f64_out: Option<&mut [f64]>,
) -> Result<(), String> {
    let word = encoding.word();
    let count = out.len();
    if data.len() < count * word {
        return Err("Truncated Wave64 segment".into());
    }
    for (index, slot) in out.iter_mut().enumerate() {
        let bytes = &data[index * word..(index + 1) * word];
        *slot = encoding.decode_sample(bytes);
        if let Some(f64_slot) = f64_out.as_deref_mut().map(|slice| &mut slice[index]) {
            *f64_slot = encoding.decode_sample_f64(bytes).unwrap_or(f64::from(*slot));
        }
    }
    Ok(())
}

/// Decode a Wave64 file to a [`Soundtrack`], spreading the sample decoding
/// across `workers` threads (zero selects every available core).
pub fn decode(path: &Path, workers: usize) -> Result<Soundtrack, String> {
    decode_with_cancel(path, workers, None)
}

/// Decode a Wave64 file while watching `cancel`: a set flag stops the import
/// before any segment is decoded and each worker re-checks it before spending
/// time on its own segment.
fn decode_with_cancel(
    path: &Path,
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<Soundtrack, String> {
    let cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));
    if cancelled() {
        return Err(CANCELLED.into());
    }
    let wave = open_and_parse(path)?;
    let facts = &wave.facts;
    let frame_bytes = facts.format.frame_bytes();
    let total_frames = facts.frames as usize;
    if total_frames == 0 {
        return Err("The Wave64 file carries no sound".into());
    }
    let channels = facts.format.channels;
    let encoding = facts.format.encoding;
    let keep_f64 = matches!(encoding, Wave64Encoding::Float { bits: 64 });
    let mut samples = vec![0f32; total_frames * channels];
    let worker_count = resolve_workers(workers, total_frames);
    let ranges = frame_ranges(total_frames, worker_count);

    let mut pieces: Vec<&mut [f32]> = Vec::with_capacity(ranges.len());
    let mut rest = samples.as_mut_slice();
    let mut taken = 0usize;
    for &(start, end) in &ranges {
        let skip = start * channels - taken;
        let (_, tail) = rest.split_at_mut(skip);
        let (piece, next) = tail.split_at_mut((end - start) * channels);
        pieces.push(piece);
        rest = next;
        taken = end * channels;
    }

    let mut f64_segments: Vec<Result<Vec<f64>, String>> = Vec::with_capacity(ranges.len());
    let mut first_error: Option<String> = None;

    // A scoped pool: every worker borrows the shared cancel flag and its own
    // slice of the sample buffer, and the scope joins them before either is
    // moved on.
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ranges.len());
        for (index, &(start, end)) in ranges.iter().enumerate() {
            let path = path.to_path_buf();
            let offset = facts.data_offset + start as u64 * frame_bytes as u64;
            let length = (end - start) * frame_bytes;
            let piece = std::mem::take(&mut pieces[index]);
            handles.push(scope.spawn(move || -> Result<Vec<f64>, String> {
                if cancelled() {
                    return Err(CANCELLED.into());
                }
                let mut file = File::open(&path)
                    .map_err(|e| format!("Failed to open the Wave64 file: {e}"))?;
                file.seek(SeekFrom::Start(offset))
                    .map_err(|e| format!("Failed to seek the Wave64 file: {e}"))?;
                let mut buf = vec![0u8; length];
                file.read_exact(&mut buf)
                    .map_err(|_| "Truncated Wave64 data chunk".to_owned())?;
                let mut f64_out = keep_f64.then(|| vec![0f64; piece.len()]);
                decode_segment(encoding, &buf, piece, f64_out.as_deref_mut())?;
                Ok(f64_out.unwrap_or_default())
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok(segment)) => f64_segments.push(Ok(segment)),
                Ok(Err(error)) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
                Err(_) => {
                    if first_error.is_none() {
                        first_error = Some("A Wave64 decode worker panicked".into());
                    }
                }
            }
        }
    });
    if let Some(error) = first_error {
        return Err(error);
    }

    let mut track = Soundtrack::new(facts.format.sample_rate, channels, samples);
    track.channel_mask = facts.format.channel_mask;
    track.source_pcm_bits = Some(facts.format.encoding.linear_bits());
    if matches!(encoding, Wave64Encoding::Float { .. }) {
        track.source_pcm_float = true;
    }
    if keep_f64 {
        let mut kept = Vec::with_capacity(
            f64_segments
                .iter()
                .map(|segment| segment.as_ref().map_or(0, Vec::len))
                .sum(),
        );
        for segment in f64_segments {
            kept.extend(segment.map_err(|e| e)?);
        }
        track.source_f64_samples = Some(kept);
    }
    Ok(track)
}

fn field_str(x: &Value, key: &str) -> Result<String, String> {
    x.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| value.to_owned())
        .ok_or_else(|| format!("The wave64_import {key} must be text"))
}

/// Read the `workers` operational parameter: the request field (already
/// merged with the persisted `wave64_import` settings by the engine) wins,
/// and zero or absence selects the automatic multicore default. Anything that
/// is not a non-negative integer is a scoped refusal.
fn workers_from(x: &Value) -> Result<usize, String> {
    match x.get("workers") {
        None => Ok(0),
        Some(value) => value
            .as_u64()
            .map(|count| count as usize)
            .ok_or_else(|| "The wave64_import workers must be a non-negative integer".to_owned()),
    }
}

/// Validate one persisted `wave64_import` defaults document. The per-call
/// fields (`source`, `output`, `action`, `overwrite`) travel with each
/// request; only the operational parameters are saved.
pub fn validate_defaults(values: &serde_json::Map<String, Value>) -> Result<(), String> {
    for key in ["source", "output", "action", "overwrite"] {
        if values.contains_key(key) {
            return Err(format!("Supply {key} only with this import"));
        }
    }
    for (key, value) in values {
        match key.as_str() {
            "workers" => {
                if value.as_u64().is_none() {
                    return Err("The wave64_import workers must be a non-negative integer".into());
                }
            }
            "format" => {
                let format = value.as_str().unwrap_or_default();
                if !FORMAT_CHOICES.contains(&format) {
                    return Err(format!(
                        "Unsupported wave64_import format {format:?}; expected one of {}",
                        FORMAT_CHOICES.join(", ")
                    ));
                }
            }
            other => return Err(format!("Unknown wave64_import setting {other:?}")),
        }
    }
    Ok(())
}

/// Derive the output path for an import that names none: the source's file
/// name carrying the selected format's extension, or WAV when the format is
/// `auto` or absent.
fn derived_output_path(source: &Path, format: Option<&str>) -> Result<PathBuf, String> {
    let target = match AudioFormat::parse_option(format.unwrap_or("auto"))? {
        Some(target) => target,
        None => AudioFormat::Wav,
    };
    let stem = source
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .ok_or_else(|| format!("Cannot derive an output name from '{}'", source.display()))?;
    Ok(source.with_file_name(format!("{stem}.{}", target.extension())))
}

/// The `wave64_import` operation: probe a Wave64 container's facts or import
/// (convert) it to an existing output format through the shared media
/// writers. The action defaults to `convert`; an omitted `output` is derived
/// from the source and the selected format; `cancel` stops the import at
/// segment boundaries.
pub fn operation(x: &Value, cancel: &AtomicBool) -> Result<Value, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err(CANCELLED.into());
    }
    let action = match x.get("action").and_then(Value::as_str) {
        Some(action) => {
            let action = action.trim();
            if action.is_empty() {
                return Err("The wave64_import action must be text".into());
            }
            action
        }
        None => "convert",
    };
    match action {
        "probe" => {
            let source = field_str(x, "source")?;
            let facts = probe(Path::new(&source))?;
            let mut out = facts.to_json();
            out.as_object_mut().expect("probe object").insert("action".into(), json!("probe"));
            out.as_object_mut()
                .expect("probe object")
                .insert("source".into(), json!(source));
            Ok(out)
        }
        "convert" => {
            let source = field_str(x, "source")?;
            let source_path = Path::new(&source);
            let format = match x.get("format").and_then(Value::as_str) {
                Some(format) => {
                    let format = format.trim();
                    if format.is_empty() || format == "auto" {
                        None
                    } else {
                        Some(format.to_owned())
                    }
                }
                None => None,
            };
            if let Some(format) = &format {
                if !FORMAT_CHOICES.contains(&format.as_str()) {
                    return Err(format!(
                        "Unsupported wave64_import format {format:?}; expected one of {}",
                        FORMAT_CHOICES.join(", ")
                    ));
                }
            }
            let output_path = match x.get("output").and_then(Value::as_str).map(str::trim) {
                Some(output) if !output.is_empty() => PathBuf::from(output),
                _ => derived_output_path(source_path, format.as_deref())?,
            };
            let output = output_path.to_string_lossy().into_owned();
            if source_path == output_path {
                return Err("The Wave64 output must differ from its source".into());
            }
            let out_fmt = AudioFormat::resolve_output(&output_path, format.as_deref())?;
            let overwrite = x
                .get("overwrite")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if output_path.exists() && !overwrite {
                return Err(format!(
                    "Output '{output}' already exists; set overwrite to replace it"
                ));
            }
            let workers = workers_from(x)?;
            let track = decode_with_cancel(source_path, workers, Some(cancel))?;
            let encoding = probe(source_path).map(|facts| facts.format.encoding.name())?;
            let program = MediaProgram::audio_only(vec![track]);
            // The shared writer refuses any destination that already exists, so
            // an import that is allowed to replace one lands on a sibling
            // temporary file carrying the output's own extension and is moved
            // into place only after its bytes are verified on disk.
            let stage = output_path.with_file_name(format!(
                ".wave64-{}-{}.{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|n| n.subsec_nanos())
                    .unwrap_or(0),
                out_fmt.extension()
            ));
            let receipt = match write_media(&stage, &program, Some(out_fmt.extension()), 0) {
                Ok(receipt) => receipt,
                Err(error) => {
                    let _ = std::fs::remove_file(&stage);
                    return Err(error);
                }
            };
            let moved: Result<(), String> = if overwrite {
                std::fs::rename(&stage, &output_path).map_err(|e| e.to_string())
            } else {
                crate::queue::publish(&stage, &output_path)
            };
            if let Err(error) = moved {
                let _ = std::fs::remove_file(&stage);
                return Err(format!("{}: {error}", output_path.display()));
            }
            Ok(json!({
                "action": "convert",
                "source": source,
                "output": output,
                "format": receipt.format.extension(),
                "container": "wave64",
                "encoding": encoding,
                "frames": program.audio.first().map(|track| track.frames()).unwrap_or(0),
                "channels": program.audio.first().map(|track| track.channels).unwrap_or(0),
                "sample_rate": program.audio.first().map(|track| track.sample_rate).unwrap_or(0),
                "bit_depth": program.audio.first().and_then(|track| track.source_pcm_bits).unwrap_or(0),
                "workers": resolve_workers(workers, program.audio.first().map(|track| track.frames()).unwrap_or(0)),
                "audio_tracks": receipt.audio_tracks,
                "video_preserved": receipt.video_preserved,
            }))
        }
        other => Err(format!(
            "Unsupported wave64_import action {other:?}; expected probe or convert"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("wave64-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Build a minimal Wave64 file around the given format body and data.
    fn build_file(format_body: &[u8], data: &[u8], fact_frames: Option<u64>) -> Vec<u8> {
        let mut out = Vec::new();
        let body = 24 + format_body.len();
        let padded = body + (8 - body % 8) % 8;
        let mut riff_size = 24 + 16 + padded;
        if let Some(_) = fact_frames {
            // A 24-byte header plus the 8-byte frame count is already a whole
            // number of 8-byte chunks, so the fact chunk never needs padding.
            riff_size += 24 + 8;
        }
        let data_chunk = 24 + data.len();
        riff_size += data_chunk + (8 - data_chunk % 8) % 8;
        out.extend_from_slice(&GUID_RIFF);
        out.extend_from_slice(&(riff_size as u64).to_le_bytes());
        out.extend_from_slice(&GUID_WAVE);
        out.extend_from_slice(&GUID_FMT);
        out.extend_from_slice(&((24 + format_body.len()) as u64).to_le_bytes());
        out.extend_from_slice(format_body);
        while out.len() % 8 != 0 {
            out.push(0);
        }
        if let Some(frames) = fact_frames {
            out.extend_from_slice(&GUID_FACT);
            out.extend_from_slice(&32u64.to_le_bytes());
            out.extend_from_slice(&frames.to_le_bytes());
            while out.len() % 8 != 0 {
                out.push(0);
            }
        }
        out.extend_from_slice(&GUID_DATA);
        out.extend_from_slice(&(data_chunk as u64).to_le_bytes());
        out.extend_from_slice(data);
        while out.len() % 8 != 0 {
            out.push(0);
        }
        out
    }

    fn pcm_fmt(code: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let word = (bits / 8) as u16;
        let block = word * channels;
        let mut body = Vec::new();
        body.extend_from_slice(&code.to_le_bytes());
        body.extend_from_slice(&channels.to_le_bytes());
        body.extend_from_slice(&rate.to_le_bytes());
        body.extend_from_slice(&(rate * u32::from(block)).to_le_bytes());
        body.extend_from_slice(&block.to_le_bytes());
        body.extend_from_slice(&bits.to_le_bytes());
        body
    }

    fn extensible_fmt(sub: u16, channels: u16, rate: u32, bits: u16, mask: u32) -> Vec<u8> {
        let mut body = pcm_fmt(FORMAT_EXTENSIBLE, channels, rate, bits);
        body.extend_from_slice(&22u16.to_le_bytes());
        body.extend_from_slice(&bits.to_le_bytes());
        body.extend_from_slice(&mask.to_le_bytes());
        body.extend_from_slice(&sub.to_le_bytes());
        body.extend_from_slice(&SUBFORMAT_TAIL);
        body
    }

    fn write_temp(tag: &str, bytes: &[u8]) -> PathBuf {
        let path = temp_dir(tag).join(format!("sample-{tag}.w64"));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn detects_the_riff_guid() {
        assert!(is_wave64(&GUID_RIFF));
        assert!(!is_wave64(b"RIFF....WAVEfmt "));
        assert!(!is_wave64(&[]));
        assert!(!is_wave64(&GUID_RIFF[..8]));
    }

    #[test]
    fn g711_tables_match_the_published_values() {
        // Published G.711 expansion points (sox/libsndfile tables).
        assert_eq!(ulaw_to_i16(0x00), -32124);
        assert_eq!(ulaw_to_i16(0x7F), 0);
        assert_eq!(ulaw_to_i16(0x80), 32124);
        assert_eq!(ulaw_to_i16(0xFE), 8);
        assert_eq!(ulaw_to_i16(0xFF), 0);
        assert_eq!(alaw_to_i16(0x00), -5504);
        assert_eq!(alaw_to_i16(0xD5), 8);
        assert_eq!(alaw_to_i16(0x55), -8);
    }

    #[test]
    fn probes_and_decodes_sixteen_bit_pcm() {
        let mut data = Vec::new();
        for frame in 0..4i16 {
            data.extend_from_slice(&frame.to_le_bytes());
            data.extend_from_slice(&(-frame).to_le_bytes());
        }
        let path = write_temp("pcm16", &build_file(&pcm_fmt(1, 2, 48000, 16), &data, None));
        let facts = probe(&path).unwrap();
        assert_eq!(facts.format.encoding.name(), "pcm_s16le");
        assert_eq!(facts.format.channels, 2);
        assert_eq!(facts.format.sample_rate, 48000);
        assert_eq!(facts.frames, 4);
        assert!(facts.fact_frames.is_none());
        assert_eq!(facts.chunks.len(), 0);
        let track = decode(&path, 0).unwrap();
        assert_eq!(track.channels, 2);
        assert_eq!(track.frames(), 4);
        assert_eq!(track.source_pcm_bits, Some(16));
        assert!(!track.source_pcm_float);
        // Interleaved stereo: frame n carries +n on the left and -n on the right.
        assert_eq!(track.samples[0], 0.0);
        assert_eq!(track.samples[1], 0.0);
        assert!((track.samples[2] - 1.0 / 32768.0).abs() < 1e-6);
        assert!((track.samples[3] + 1.0 / 32768.0).abs() < 1e-6);
        assert!((track.samples[6] - 3.0 / 32768.0).abs() < 1e-6);
        assert!((track.samples[7] + 3.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn decodes_twentyfour_and_thirtytwo_bit_pcm_exactly() {
        // A 24-bit sample sign-extends from bit 23, so 0x800000 is the most
        // negative level and the exact fractions below are binary powers.
        let mut data24 = Vec::new();
        data24.extend_from_slice(&[0x00, 0x80, 0x00]); // 32768
        data24.extend_from_slice(&[0x00, 0x00, 0x80]); // -8388608
        let path24 = write_temp("pcm24", &build_file(&pcm_fmt(1, 1, 44100, 24), &data24, None));
        let track = decode(&path24, 2).unwrap();
        assert!((track.samples[0] - 32768.0 / 8388608.0).abs() < 1e-6);
        assert!((track.samples[1] + 1.0).abs() < 1e-6);

        let mut data32 = Vec::new();
        data32.extend_from_slice(&i32::MAX.to_le_bytes());
        data32.extend_from_slice(&(-1i32).to_le_bytes());
        let path32 = write_temp("pcm32", &build_file(&pcm_fmt(1, 1, 44100, 32), &data32, None));
        let track = decode(&path32, 1).unwrap();
        assert!(track.samples[0] > 0.999);
        assert!((track.samples[1] + 1.0 / 2147483648.0).abs() < 1e-9);
    }

    #[test]
    fn decodes_eight_bit_unsigned_pcm() {
        let data = [0u8, 128, 255];
        let path = write_temp("pcm8", &build_file(&pcm_fmt(1, 1, 8000, 8), &data, None));
        let track = decode(&path, 0).unwrap();
        assert!((track.samples[0] + 1.0).abs() < 1e-6);
        assert!(track.samples[1].abs() < 1e-6);
        assert!((track.samples[2] - 127.0 / 128.0).abs() < 1e-6);
    }

    #[test]
    fn decodes_float_sources_and_keeps_f64_precision() {
        let mut data = Vec::new();
        for value in [0.5f32, -0.25, 1.0, 0.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let path = write_temp("f32", &build_file(&pcm_fmt(3, 1, 48000, 32), &data, None));
        let track = decode(&path, 3).unwrap();
        assert!(track.source_pcm_float);
        assert_eq!(track.source_pcm_bits, Some(32));
        assert!(track.source_f64_samples.is_none());
        assert!((track.samples[0] - 0.5).abs() < 1e-6);
        assert!((track.samples[1] + 0.25).abs() < 1e-6);

        let mut data64 = Vec::new();
        let exact = 0.1f64;
        data64.extend_from_slice(&exact.to_le_bytes());
        data64.extend_from_slice(&(-exact).to_le_bytes());
        let path64 = write_temp("f64", &build_file(&pcm_fmt(3, 1, 48000, 64), &data64, None));
        let track = decode(&path64, 0).unwrap();
        assert!(track.source_pcm_float);
        assert_eq!(track.source_pcm_bits, Some(64));
        let kept = track.source_f64_samples.as_ref().unwrap();
        assert_eq!(kept[0], exact);
        assert_eq!(kept[1], -exact);
        assert!((f64::from(track.samples[0]) - exact).abs() < 1e-7);
    }

    #[test]
    fn decodes_mu_law_and_a_law() {
        let encoded: Vec<u8> = (0u8..=255).collect();
        let path = write_temp(
            "mulaw",
            &build_file(&pcm_fmt(7, 1, 8000, 8), &encoded, None),
        );
        let track = decode(&path, 4).unwrap();
        assert_eq!(track.source_pcm_bits, Some(16));
        assert!(!track.source_pcm_float);
        for (index, byte) in encoded.iter().enumerate() {
            let expected = f32::from(ulaw_to_i16(*byte)) / 32768.0;
            assert!((track.samples[index] - expected).abs() < 1e-6);
        }
        let path = write_temp("alaw", &build_file(&pcm_fmt(6, 1, 8000, 8), &encoded, None));
        let track = decode(&path, 0).unwrap();
        for (index, byte) in encoded.iter().enumerate() {
            let expected = f32::from(alaw_to_i16(*byte)) / 32768.0;
            assert!((track.samples[index] - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn decodes_extensible_wrapped_encodings() {
        let mut data = Vec::new();
        for frame in 0..2i32 {
            data.extend_from_slice(&frame.to_le_bytes());
        }
        let path = write_temp(
            "ext-pcm",
            &build_file(&extensible_fmt(1, 1, 48000, 32, 4), &data, Some(2)),
        );
        let facts = probe(&path).unwrap();
        assert_eq!(facts.format.encoding.name(), "pcm_s32le");
        assert_eq!(facts.format.channel_mask, Some(4));
        assert_eq!(facts.fact_frames, Some(2));
        assert_eq!(facts.frames, 2);
        let track = decode(&path, 0).unwrap();
        assert_eq!(track.channel_mask, Some(4));
        assert_eq!(track.frames(), 2);

        // 0xFF expands to silence and 0x80 to the largest positive mu-law level.
        let path = write_temp(
            "ext-mulaw",
            &build_file(&extensible_fmt(7, 1, 8000, 8, 4), &[0xFF, 0x80], None),
        );
        let track = decode(&path, 0).unwrap();
        assert_eq!(track.frames(), 2);
        assert!(track.samples[0].abs() < 1e-6);
        assert!((track.samples[1] - 32124.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn inventories_and_skips_optional_chunks() {
        let bytes = build_file(&pcm_fmt(1, 1, 48000, 16), &[0u8; 8], None);
        // Insert a junk chunk between fmt and data by rebuilding around it.
        let fmt_end = 40 + usize::try_from(read_u64(&bytes[56..64], 0)).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&bytes[..24 + 16]); // riff header + wave marker
        out.extend_from_slice(&bytes[40..fmt_end]); // the fmt chunk, padding included
        out.extend_from_slice(&GUID_JUNK);
        // A chunk size counts its own 24-byte header, so 32 body bytes means 56.
        out.extend_from_slice(&56u64.to_le_bytes());
        out.extend_from_slice(&[0xEE; 32]);
        out.extend_from_slice(&bytes[fmt_end..]); // data chunk onward
        let path = write_temp("junk", &out);
        let facts = probe(&path).unwrap();
        assert_eq!(facts.format.encoding.name(), "pcm_s16le");
        assert!(facts
            .chunks
            .iter()
            .any(|(name, _)| name == "junk"));
        let track = decode(&path, 0).unwrap();
        assert_eq!(track.frames(), 4);
    }

    #[test]
    fn saved_controls_carry_every_format_choice_and_refuse_the_rest() {
        // The registry stores an operation's defaults as one text document and
        // carries every choice through, so the refusal lives here at the engine
        // boundary every settings write passes through.
        for choice in FORMAT_CHOICES {
            let mut values = serde_json::Map::new();
            values.insert("format".into(), json!(choice));
            validate_defaults(&values)
                .unwrap_or_else(|e| panic!("wave64_import format {choice} must be saved: {e}"));
        }
        let mut values = serde_json::Map::new();
        values.insert("workers".into(), json!(513));
        validate_defaults(&values).expect("an explicit worker count is honoured");

        for bad in ["w64", "WAV", "", "pcm", "Wave"] {
            let mut values = serde_json::Map::new();
            values.insert("format".into(), json!(bad));
            assert!(
                validate_defaults(&values).is_err(),
                "wave64_import format {bad:?} must be refused"
            );
        }
        // A per-call field and an unknown key are both refused.
        for (key, value) in [
            ("source", json!("x")),
            ("output", json!("y")),
            ("action", json!("probe")),
            ("overwrite", json!(true)),
            ("colour", json!("blue")),
        ] {
            let mut values = serde_json::Map::new();
            values.insert(key.into(), value);
            assert!(
                validate_defaults(&values).is_err(),
                "wave64_import must refuse {key}"
            );
        }
        let mut negative = serde_json::Map::new();
        negative.insert("workers".into(), json!(-1));
        assert!(validate_defaults(&negative).is_err());
    }

    #[test]
    fn worker_counts_agree_and_are_honoured() {
        let mut data = Vec::new();
        for index in 0..1000i16 {
            data.extend_from_slice(&index.to_le_bytes());
        }
        let path = write_temp("workers", &build_file(&pcm_fmt(1, 2, 48000, 16), &data, None));
        let single = decode(&path, 1).unwrap();
        let parallel = decode(&path, 4).unwrap();
        assert_eq!(single.samples, parallel.samples);
        let automatic = decode(&path, 0).unwrap();
        assert_eq!(single.samples, automatic.samples);
        let more_than_frames = decode(&path, 64).unwrap();
        assert_eq!(single.samples, more_than_frames.samples);
    }

    #[test]
    fn reports_scoped_errors() {
        // Not a Wave64 file at all.
        let path = write_temp("bad-guid", b"RIFF....WAVEfmt ............");
        assert!(probe(&path).unwrap_err().contains("Not a Wave64"));

        // Truncated header.
        let path = write_temp("short", &GUID_RIFF[..12]);
        assert!(probe(&path).unwrap_err().contains("Truncated"));

        // Missing wave marker.
        let mut bytes = build_file(&pcm_fmt(1, 1, 48000, 16), &[0u8; 8], None);
        bytes[24..40].copy_from_slice(&[0u8; 16]);
        let path = write_temp("no-wave", &bytes);
        assert!(probe(&path).unwrap_err().contains("wave marker"));

        // Unsupported encoding (MS ADPCM).
        let path = write_temp("adpcm", &build_file(&pcm_fmt(2, 1, 48000, 16), &[0u8; 8], None));
        assert!(probe(&path).unwrap_err().contains("Unsupported Wave64 encoding"));

        // Truncated data chunk. The riff header is corrected to the shortened
        // length so the walker reaches the chunk that runs off the end.
        let mut bytes = build_file(&pcm_fmt(1, 1, 48000, 16), &[0u8; 16], None);
        let short_len = bytes.len() - 6;
        bytes.truncate(short_len);
        bytes[16..24].copy_from_slice(&(short_len as u64).to_le_bytes());
        let path = write_temp("truncated", &bytes);
        assert!(probe(&path).unwrap_err().contains("Truncated"));

        // Incomplete frame.
        let path = write_temp("partial", &build_file(&pcm_fmt(1, 2, 48000, 16), &[0u8; 6], None));
        assert!(probe(&path).unwrap_err().contains("Incomplete frame"));

        // Zero channels.
        let mut fmt = pcm_fmt(1, 0, 48000, 16);
        fmt[2] = 0;
        fmt[3] = 0;
        let path = write_temp("no-channels", &build_file(&fmt, &[0u8; 8], None));
        assert!(probe(&path).unwrap_err().contains("no channels"));

        // Block align mismatch.
        let mut fmt = pcm_fmt(1, 2, 48000, 16);
        fmt[12] = 3;
        let path = write_temp("bad-align", &build_file(&fmt, &[0u8; 8], None));
        assert!(probe(&path).unwrap_err().contains("block align"));

        // Missing data chunk. The riff size follows the shortened length so the
        // walker completes instead of reporting a length overrun first.
        let mut bytes = build_file(&pcm_fmt(1, 1, 48000, 16), &[], None);
        let data_at = bytes.len() - 24;
        bytes.truncate(data_at);
        bytes[16..24].copy_from_slice(&(data_at as u64).to_le_bytes());
        let path = write_temp("no-data", &bytes);
        assert!(probe(&path).unwrap_err().contains("data chunk"));
    }

    #[test]
    fn operation_probes_and_converts() {
        let dir = temp_dir("operation");
        let mut data = Vec::new();
        for frame in 0..8i16 {
            data.extend_from_slice(&((frame * 512) as i16).to_le_bytes());
            data.extend_from_slice(&((frame * 256) as i16).to_le_bytes());
        }
        let source = write_temp("op-source", &build_file(&pcm_fmt(1, 2, 48000, 16), &data, None));
        let output = dir.join("converted.wav");
        let probe_result = operation(&json!({"action": "probe", "source": source}), &Default::default()).unwrap();
        assert_eq!(probe_result["action"], "probe");
        assert_eq!(probe_result["container"], "wave64");
        assert_eq!(probe_result["encoding"], "pcm_s16le");
        assert_eq!(probe_result["frames"], 8);

        let result = operation(&json!({
            "action": "convert",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "format": "wav",
            "workers": 2,
        }), &Default::default())
        .unwrap();
        assert_eq!(result["action"], "convert");
        assert_eq!(result["format"], "wav");
        assert_eq!(result["frames"], 8);
        assert_eq!(result["channels"], 2);
        assert_eq!(result["sample_rate"], 48000);
        assert_eq!(result["bit_depth"], 16);
        assert_eq!(result["audio_tracks"], 1);
        assert_eq!(result["workers"], 2);
        assert!(output.exists());

        // An omitted action imports (converts), and an omitted output is derived
        // from the source's own name and the automatic WAV target, as a sibling.
        let derived = source.with_extension("wav");
        assert!(!derived.exists());
        let derived_result = operation(&json!({"source": source.to_str().unwrap()}), &Default::default()).unwrap();
        assert_eq!(derived_result["action"], "convert");
        assert_eq!(derived_result["output"], derived.to_string_lossy().into_owned());
        assert!(derived.exists());

        // A selected format derives its own extension and must match it.
        let flac_source =
            write_temp("op-flac", &build_file(&pcm_fmt(1, 1, 44100, 16), &data, None));
        let flac = operation(&json!({
            "action": "convert",
            "source": flac_source.to_str().unwrap(),
            "format": "flac",
        }), &Default::default())
        .unwrap();
        assert_eq!(flac["format"], "flac");
        assert_eq!(
            flac["output"],
            flac_source.with_extension("flac").to_string_lossy().into_owned()
        );
        assert!(flac_source.with_extension("flac").exists());
        let mismatched = operation(&json!({
            "action": "convert",
            "source": flac_source.to_str().unwrap(),
            "output": dir.join("op-mismatch.mp3").to_str().unwrap(),
            "format": "flac",
        }), &Default::default());
        assert!(mismatched.unwrap_err().contains("does not match"));
        let unknown_format = operation(&json!({
            "action": "convert",
            "source": flac_source.to_str().unwrap(),
            "format": "wma",
        }), &Default::default());
        assert!(unknown_format.unwrap_err().contains("Unsupported wave64_import format"));

        // Overwrite policy.
        let refused = operation(&json!({
            "action": "convert",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
        }), &Default::default());
        assert!(refused.unwrap_err().contains("already exists"));
        let replaced = operation(&json!({
            "action": "convert",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "overwrite": true,
        }), &Default::default())
        .unwrap();
        assert_eq!(replaced["format"], "wav");

        // A cancelled import reports cancellation and writes nothing.
        let cancel = AtomicBool::new(true);
        let cancelled = operation(&json!({
            "action": "convert",
            "source": source.to_str().unwrap(),
            "output": dir.join("cancelled.wav").to_str().unwrap(),
        }), &cancel);
        assert!(cancelled.unwrap_err().contains("cancelled"));
        assert!(!dir.join("cancelled.wav").exists());

        // Scoped failure for a malformed source. The header must be long enough
        // to read, so this is a real RIFF WAVE lead-in rather than a fragment.
        let mut bad = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();
        bad.extend_from_slice(&[0u8; 8]);
        let bad = write_temp("op-bad", &bad);
        let failed = operation(&json!({"action": "probe", "source": bad}), &Default::default());
        assert!(failed.unwrap_err().contains("Not a Wave64"));

        // Unknown action.
        let unknown = operation(&json!({"action": "remux", "source": source}), &Default::default());
        assert!(unknown.unwrap_err().contains("Unsupported wave64_import action"));

        // Missing source.
        let missing = operation(&json!({"action": "probe"}), &Default::default());
        assert!(missing.unwrap_err().contains("source must be text"));
    }

    #[test]
    fn decoded_tracks_preserve_integer_depths() {
        let mut data = Vec::new();
        for frame in 0..4i32 {
            data.extend_from_slice(&((frame * 4096) as i16).to_le_bytes());
        }
        let path = write_temp(
            "convert-pcm16",
            &build_file(&pcm_fmt(1, 1, 48000, 16), &data, None),
        );
        let track = decode(&path, 0).unwrap();
        assert_eq!(track.source_pcm_bits, Some(16));
        assert!(!track.source_pcm_float);
        // 4096/32768 and 8192/32768 are exact binary fractions.
        assert_eq!(track.samples[1], 0.125);
        assert_eq!(track.samples[2], 0.25);

        let mut data24 = Vec::new();
        data24.extend_from_slice(&[0x00, 0x40, 0x00]); // 16384
        data24.extend_from_slice(&[0x00, 0x80, 0x00]); // 32768
        let path24 = write_temp(
            "convert-pcm24",
            &build_file(&pcm_fmt(1, 1, 48000, 24), &data24, None),
        );
        let track = decode(&path24, 2).unwrap();
        assert_eq!(track.source_pcm_bits, Some(24));
        // 16384/8388608 = 2^-13 and 32768/8388608 = 2^-12 are exact.
        assert_eq!(track.samples[0], 16384.0 / 8388608.0);
        assert_eq!(track.samples[1], 32768.0 / 8388608.0);
    }
}