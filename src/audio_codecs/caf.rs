//! Core Audio Format (CAF) reader and decoder — pure in-house Rust.
//!
//! Implements the subset of Apple's "Core Audio Format Specification" 1.0
//! (developer.apple.com/library/archive/documentation/MusicAudio/Reference/CAFSpec)
//! the product needs to import CAF audio, with the specification's numeric
//! values cited at each point of use:
//!
//! * File header (spec "CAF File Header"): the `'caff'` marker, a 16-bit
//!   `mFileVersion` (1 for CAF version 1) and 16-bit `mFileFlags` (reserved,
//!   zero for CAF version 1).
//! * Chunk header (spec "Chunk Header"): a 4-byte chunk type and a signed
//!   64-bit `mChunkSize` counting only the chunk's data section. The Audio
//!   Data chunk may declare the special size `-1` (all bits set) when it is
//!   the file's last chunk.
//! * `'desc'` chunk (spec "Audio Description Chunk Data Section"): a 32-byte
//!   big-endian `CAFAudioFormat` — Float64 `mSampleRate`, `mFormatID`,
//!   `mFormatFlags`, `mBytesPerPacket`, `mFramesPerPacket`,
//!   `mChannelsPerFrame`, `mBitsPerChannel`. Linear PCM format flags
//!   (spec "Linear PCM"): `kCAFLinearPCMFormatFlagIsFloat = 1 << 0` and
//!   `kCAFLinearPCMFormatFlagIsLittleEndian = 1 << 1`; the specification
//!   states integer PCM is signed when the float flag is zero.
//! * `'data'` chunk (spec "Audio Data Chunk Data Section"): a 4-byte
//!   `mEditCount` followed by the audio.
//! * `'pakt'` chunk (spec "Packet Table Chunk Data Section"): `mNumberPackets`,
//!   `mNumberValidFrames`, `mPrimingFrames`, `mRemainderFrames` and a
//!   variable-length-integer table (spec "Variable-Length Integer Values":
//!   7 bits per byte, high bit set while the number continues, most-significant
//!   7 bits first — the specification encodes 128 as 0x81 0x00).
//! * `'chan'` chunk (spec "Channel Layout Chunk Data Section"): `mChannelLayoutTag`,
//!   `mChannelBitmap`, `mNumberChannelDescriptions` and 24-byte channel
//!   descriptions.
//! * `'info'` chunk (spec "Metadata Info Chunk Data Section"): `mNumEntries`,
//!   12-byte `CAFStringID` records (`mStringID`, `mStringStartByteOffset`
//!   relative to the byte after the last record) and NUL-terminated UTF-8
//!   key/value strings.
//! * `'kuki'` magic-cookie chunk: carries the ALAC specific configuration as
//!   MP4 atoms (`frma` + `alac`) in practice; a raw 24/28-byte cookie is
//!   accepted too. For `'aac '`/`'mp4a'` files it carries the raw 2-byte
//!   ISO/IEC 14496-3 `AudioSpecificConfig`.
//!
//! Decoding covers the linear PCM variations the specification requires every
//! parser to support — 16-, 24- and 32-bit signed integers and 32- and
//! 64-bit floats, both endiannesses, 24-bit packed (3 bytes) and unpacked
//! (4 bytes, high-aligned per the spec's "unpacked case" rule) — plus 8-bit
//! integer PCM and the non-byte-aligned 12/18/20-bit high-aligned packings the
//! spec describes. G.711 mu-law and A-law expand through the product's
//! in-house AU expanders, Apple Lossless through the in-house ALAC decoder,
//! MPEG Layer II/III through the in-house MPEG audio decoder (the packets are
//! joined into one frame stream exactly as the Matroska audio path does), and
//! AAC-LC through the in-house AAC-LC decoder. Every malformed, truncated or
//! unsupported input produces a scoped error naming the chunk or field at
//! fault.

use std::sync::atomic::{AtomicBool, Ordering};

use super::alac::{self, AlacStreamDecoder};
use super::au::{alaw_to_linear16, ulaw_to_linear16};
use super::mpeg_audio;
use super::{i24_to_f32, PcmTrack};
use crate::audio_track_splitter::aac_lc;

/// The four-byte marker every CAF file starts with (spec "CAF File Header").
pub const MAGIC: [u8; 4] = *b"caff";

/// The only CAF file version this decoder reads (spec: version 1).
pub const CAF_VERSION: u16 = 1;

/// `kCAFLinearPCMFormatFlagIsFloat` (spec "Linear PCM" format flags).
pub const FLAG_IS_FLOAT: u32 = 1 << 0;

/// `kCAFLinearPCMFormatFlagIsLittleEndian` (spec "Linear PCM" format flags).
pub const FLAG_IS_LITTLE_ENDIAN: u32 = 1 << 1;

/// The linear PCM format identifier (spec "Compression and Audio Format Codes").
pub const FORMAT_LINEAR_PCM: [u8; 4] = *b"lpcm";

/// Legacy big-endian signed-integer linear PCM identifier. The specification
/// states its format-code list is not exhaustive; `twos` and `sowt` are the
/// legacy SoundManager identifiers for the same PCM data.
pub const FORMAT_TWOS: [u8; 4] = *b"twos";

/// Legacy little-endian signed-integer linear PCM identifier.
pub const FORMAT_SOWT: [u8; 4] = *b"sowt";

/// The G.711 mu-law format identifier (spec format-code list).
pub const FORMAT_ULAW: [u8; 4] = *b"ulaw";

/// The G.711 A-law format identifier (spec format-code list).
pub const FORMAT_ALAW: [u8; 4] = *b"alaw";

/// The Apple Lossless format identifier (spec format-code list).
pub const FORMAT_ALAC: [u8; 4] = *b"alac";

/// The MPEG Layer II format identifier (spec format-code list).
pub const FORMAT_MP2: [u8; 4] = *b".mp2";

/// The MPEG Layer III format identifier (spec format-code list).
pub const FORMAT_MP3: [u8; 4] = *b".mp3";

/// The MPEG-4 AAC format identifier (spec format-code list).
pub const FORMAT_AAC: [u8; 4] = *b"aac ";

/// The MPEG-4 AAC (MP4 container) format identifier (spec format-code list).
pub const FORMAT_MP4A: [u8; 4] = *b"mp4a";

/// The bit depth assumed for ALAC files that carry no `'kuki'` magic cookie.
/// The product's in-house ALAC encoder emits 24-bit audio, so a cookie-less
/// file is assumed to follow the same convention.
const ALAC_DEFAULT_BIT_DEPTH: u8 = 24;

/// The largest channel count this decoder accepts, guarding allocation from
/// a corrupt description chunk.
const MAX_CHANNELS: usize = 1024;

/// Whether `head` is the start of a CAF file (the `'caff'` marker).
pub fn looks_like_caf(head: &[u8]) -> bool {
    head.starts_with(&MAGIC)
}

/// The CAF file header: version and flags of the 8-byte prefix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CafFileHeader {
    /// `mFileVersion`; 1 for CAF version 1.
    pub version: u16,
    /// `mFileFlags`; reserved and zero for CAF version 1.
    pub flags: u16,
}

/// The 32-byte big-endian `CAFAudioFormat` the `'desc'` chunk carries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CafAudioFormat {
    /// `mSampleRate` in hertz.
    pub sample_rate: f64,
    /// `mFormatID`, the four-byte format code.
    pub format_id: [u8; 4],
    /// `mFormatFlags` (linear PCM: float / little-endian bits).
    pub format_flags: u32,
    /// `mBytesPerPacket`; zero for variable-size packets.
    pub bytes_per_packet: u32,
    /// `mFramesPerPacket`; zero for variable-frame packets.
    pub frames_per_packet: u32,
    /// `mChannelsPerFrame`.
    pub channels: u32,
    /// `mBitsPerChannel`; zero for compressed formats.
    pub bits_per_channel: u32,
}

impl CafAudioFormat {
    /// Whether this description names linear PCM in any of its identifiers.
    pub fn is_linear_pcm(self) -> bool {
        matches!(
            self.format_id,
            FORMAT_LINEAR_PCM | FORMAT_TWOS | FORMAT_SOWT
        )
    }

    /// Whether this description names a format this decoder expands.
    pub fn is_supported(self) -> bool {
        self.is_linear_pcm()
            || matches!(
                self.format_id,
                FORMAT_ULAW
                    | FORMAT_ALAW
                    | FORMAT_ALAC
                    | FORMAT_MP2
                    | FORMAT_MP3
                    | FORMAT_AAC
                    | FORMAT_MP4A
            )
    }
}

/// One entry of the `'info'` metadata chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct CafInfoEntry {
    /// The metadata key, e.g. `title` or `artist`.
    pub key: String,
    /// The metadata value.
    pub value: String,
}

/// One 24-byte channel description of the `'chan'` chunk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CafChannelDescription {
    /// `mChannelLabel`.
    pub label: u32,
    /// `mChannelFlags`.
    pub flags: u32,
    /// `mCoordinates`, in the layout's coordinate space.
    pub coordinates: [f32; 3],
}

/// The `'chan'` chunk's channel layout.
#[derive(Debug, Clone, PartialEq)]
pub struct CafChannelLayout {
    /// `mChannelLayoutTag`; values above 0x10000 encode
    /// `(channel ordering << 16) | channel count` (spec "Channel Layout Tag").
    pub layout_tag: u32,
    /// `mChannelBitmap`.
    pub channel_bitmap: u32,
    /// `mNumberChannelDescriptions` entries.
    pub descriptions: Vec<CafChannelDescription>,
}

/// The `'pakt'` packet table.
#[derive(Debug, Clone, PartialEq)]
pub struct CafPacketTable {
    /// `mNumberPackets`.
    pub number_packets: i64,
    /// `mNumberValidFrames`; the frames the file's audio actually holds.
    pub number_valid_frames: i64,
    /// `mPrimingFrames`; leading frames to discard.
    pub priming_frames: i32,
    /// `mRemainderFrames`; unused trailing frames of the last packet.
    pub remainder_frames: i32,
    /// VLQ packet byte sizes, when `mBytesPerPacket` was zero.
    pub packet_sizes: Vec<u64>,
    /// VLQ per-packet frame counts, when `mFramesPerPacket` was zero.
    pub packet_frame_counts: Vec<u64>,
}

/// A parsed CAF file: header, description and the optional chunks.
#[derive(Debug, Clone, PartialEq)]
pub struct CafFile {
    /// The 8-byte file header.
    pub header: CafFileHeader,
    /// The `'desc'` chunk's audio format.
    pub format: CafAudioFormat,
    /// The `'info'` chunk entries, in file order.
    pub info: Vec<CafInfoEntry>,
    /// The `'chan'` chunk layout, when present.
    pub channel_layout: Option<CafChannelLayout>,
    /// The `'pakt'` chunk table, when present.
    pub packet_table: Option<CafPacketTable>,
    /// The `'kuki'` magic-cookie chunk contents, when present.
    pub magic_cookie: Option<Vec<u8>>,
    /// File offset of the first audio byte (past the 4-byte edit count).
    pub data_offset: u64,
    /// Bytes of audio data, excluding the 4-byte edit count.
    pub data_size: u64,
    /// The `'data'` chunk's `mEditCount`.
    pub edit_count: u32,
}

impl CafFile {
    /// The number of whole sample frames the audio data holds.
    pub fn frame_count(&self) -> usize {
        match frame_bytes(&self.format) {
            Ok(bytes) if bytes > 0 => self.data_size as usize / bytes,
            _ => 0,
        }
    }

    /// The sample rate as the integer hertz count the product carries.
    pub fn sample_rate_u32(&self) -> u32 {
        self.format.sample_rate.round() as u32
    }
}

/// Renders a four-byte chunk type or format code for error messages.
fn four_cc(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes)
        .chars()
        .map(|c| if c.is_ascii_graphic() { c } else { '.' })
        .collect::<String>();
    format!("'{text}'")
}

/// Decodes one variable-length integer from `bytes` at `offset`, per the
/// specification's "Variable-Length Integer Values": each byte carries seven
/// value bits and a high continuation bit, with the most significant seven
/// bits first (the specification's example encodes 128 as 0x81 0x00). Returns
/// the value and the number of bytes consumed.
fn read_vlq(bytes: &[u8], offset: usize) -> Result<(u64, usize), String> {
    let mut value: u64 = 0;
    let mut used = 0usize;
    loop {
        let byte = *bytes
            .get(offset + used)
            .ok_or("the Packet Table chunk ends mid variable-length integer")?;
        used += 1;
        value = match value.checked_shl(7) {
            Some(shifted) => shifted | u64::from(byte & 0x7F),
            None => return Err("a Packet Table variable-length integer exceeds 64 bits".into()),
        };
        if byte & 0x80 == 0 {
            return Ok((value, used));
        }
        if used == 10 {
            return Err("a Packet Table variable-length integer exceeds 64 bits".into());
        }
    }
}

/// Reads one big-endian u32.
fn be_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let end = offset.checked_add(4).ok_or("CAF offset overflow")?;
    let slice = bytes
        .get(offset..end)
        .ok_or("CAF file is truncated inside a chunk")?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Reads one big-endian i64.
fn be_i64(bytes: &[u8], offset: usize) -> Result<i64, String> {
    let end = offset.checked_add(8).ok_or("CAF offset overflow")?;
    let slice = bytes
        .get(offset..end)
        .ok_or("CAF file is truncated inside a chunk")?;
    Ok(i64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// Reads one big-endian Float64.
fn be_f64(bytes: &[u8], offset: usize) -> Result<f64, String> {
    Ok(f64::from_bits(be_i64(bytes, offset)? as u64))
}

/// Reads one big-endian i32.
fn be_i32(bytes: &[u8], offset: usize) -> Result<i32, String> {
    let end = offset.checked_add(4).ok_or("CAF offset overflow")?;
    let slice = bytes
        .get(offset..end)
        .ok_or("CAF file is truncated inside a chunk")?;
    Ok(i32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Sign-extends the low `bits` of `value` (up to 32) to `i32`.
fn sign_extend(value: u32, bits: u32) -> i32 {
    if bits >= 32 {
        value as i32
    } else {
        (value << (32 - bits)) as i32 >> (32 - bits)
    }
}

/// The bytes one sample frame occupies, derived from `mBytesPerPacket` and
/// `mFramesPerPacket` (spec: for linear PCM `mFramesPerPacket` equals 1 and
/// `mBytesPerPacket` equals the bytes per frame).
fn frame_bytes(format: &CafAudioFormat) -> Result<usize, String> {
    let bytes = format.bytes_per_packet;
    if bytes == 0 {
        return Err(
            "the Audio Description chunk declares mBytesPerPacket = 0 for linear PCM"
                .into(),
        );
    }
    let frames = format.frames_per_packet;
    if frames == 0 {
        return Ok(bytes as usize);
    }
    let frames = usize::try_from(frames).map_err(|_| "mFramesPerPacket overflows")?;
    if frames == 0 || (bytes as usize) % frames != 0 {
        return Err(format!(
            "the Audio Description chunk declares mBytesPerPacket = {bytes} which does not divide evenly into mFramesPerPacket = {frames}"
        ));
    }
    Ok(bytes as usize / frames)
}

/// Validates the description chunk's required fields (spec: `mSampleRate`
/// must be non-zero, `mFormatID` non-zero, `mChannelsPerFrame` non-zero).
fn validate_format(format: &CafAudioFormat) -> Result<(), String> {
    if format.format_id == [0; 4] {
        return Err("the Audio Description chunk carries the zero mFormatID".into());
    }
    if !(format.sample_rate.is_finite() && format.sample_rate > 0.0) {
        return Err(format!(
            "the Audio Description chunk declares the invalid sample rate {}",
            format.sample_rate
        ));
    }
    if format.channels == 0 {
        return Err(
            "the Audio Description chunk declares mChannelsPerFrame = 0".into(),
        );
    }
    if usize::try_from(format.channels).unwrap_or(usize::MAX) > MAX_CHANNELS {
        return Err(format!(
            "the Audio Description chunk declares {} channels, more than the {} this decoder accepts",
            format.channels, MAX_CHANNELS
        ));
    }
    Ok(())
}

/// Parses the `'pakt'` chunk header; entries are interpreted once the
/// description chunk is known.
fn parse_pakt_header(body: &[u8]) -> Result<CafPacketTable, String> {
    if body.len() < 24 {
        return Err(format!(
            "the Packet Table chunk is truncated: it declares {} bytes, fewer than the 24-byte header",
            body.len()
        ));
    }
    Ok(CafPacketTable {
        number_packets: be_i64(body, 0)?,
        number_valid_frames: be_i64(body, 8)?,
        priming_frames: be_i32(body, 16)?,
        remainder_frames: be_i32(body, 20)?,
        packet_sizes: Vec::new(),
        packet_frame_counts: Vec::new(),
    })
}

/// Reads the VLQ entry table of a packet table, sized by the description
/// chunk's packet-size variability (spec "Packet Table Chunk Data Section").
fn parse_pakt_entries(
    table: &mut CafPacketTable,
    body: &[u8],
    format: &CafAudioFormat,
) -> Result<(), String> {
    let entries = &body[24..];
    if table.number_packets <= 0 || entries.is_empty() {
        return Ok(());
    }
    let count = table.number_packets as usize;
    let variable_bytes = format.bytes_per_packet == 0;
    let variable_frames = format.frames_per_packet == 0;
    if !variable_bytes && !variable_frames {
        // Fixed-size, fixed-frame packets: the table carries no entries.
        return Ok(());
    }
    let mut offset = 0usize;
    let mut sizes = Vec::with_capacity(count.min(entries.len()));
    let mut counts = Vec::with_capacity(count.min(entries.len()));
    for index in 0..count {
        if offset >= entries.len() {
            return Err(format!(
                "the Packet Table chunk declares {count} packets but its entry table ends after {} entries",
                index
            ));
        }
        let (value, used) = read_vlq(entries, offset)?;
        offset += used;
        if variable_bytes && variable_frames {
            sizes.push(value);
            let (count_value, used) = read_vlq(entries, offset)?;
            offset += used;
            counts.push(count_value);
        } else if variable_bytes {
            sizes.push(value);
        } else {
            counts.push(value);
        }
    }
    table.packet_sizes = sizes;
    table.packet_frame_counts = counts;
    Ok(())
}

/// Parses the `'chan'` chunk body.
fn parse_chan(body: &[u8]) -> Result<CafChannelLayout, String> {
    if body.len() < 12 {
        return Err(format!(
            "the Channel Layout chunk is truncated: it declares {} bytes, fewer than the 12-byte header",
            body.len()
        ));
    }
    let count = be_u32(body, 8)?;
    let described = usize::try_from(count).map_err(|_| "mNumberChannelDescriptions overflows")?;
    if body.len() < 12 + described * 24 {
        return Err(format!(
            "the Channel Layout chunk declares {described} channel descriptions but carries only {} bytes of them",
            body.len().saturating_sub(12)
        ));
    }
    let mut descriptions = Vec::with_capacity(described);
    for index in 0..described {
        let at = 12 + index * 24;
        let coordinates = [
            f32::from_bits(be_u32(body, at + 8)?),
            f32::from_bits(be_u32(body, at + 12)?),
            f32::from_bits(be_u32(body, at + 16)?),
        ];
        descriptions.push(CafChannelDescription {
            label: be_u32(body, at)?,
            flags: be_u32(body, at + 4)?,
            coordinates,
        });
    }
    Ok(CafChannelLayout {
        layout_tag: be_u32(body, 0)?,
        channel_bitmap: be_u32(body, 4)?,
        descriptions,
    })
}

/// Parses the `'info'` chunk body into key/value entries.
fn parse_info(body: &[u8]) -> Result<Vec<CafInfoEntry>, String> {
    if body.len() < 4 {
        return Err(format!(
            "the Metadata Info chunk is truncated: it declares {} bytes, fewer than the 4-byte entry count",
            body.len()
        ));
    }
    let count = be_u32(body, 0)?;
    let entries = usize::try_from(count).map_err(|_| "mNumEntries overflows")?;
    if body.len() < 4 + entries * 12 {
        return Err(format!(
            "the Metadata Info chunk declares {entries} string identifiers but carries only {} bytes of them",
            body.len().saturating_sub(4)
        ));
    }
    // The specification: mStringStartByteOffset is relative to the first byte
    // after the last mStringsIDs record.
    let strings = &body[4 + entries * 12..];
    let mut out = Vec::with_capacity(entries);
    for index in 0..entries {
        let at = 4 + index * 12;
        let offset = be_i64(body, at + 4)?;
        if offset < 0 {
            return Err(format!(
                "the Metadata Info chunk entry {index} carries the negative string offset {offset}"
            ));
        }
        let offset = offset as usize;
        let key = read_nul_string(strings, offset).ok_or_else(|| {
            format!(
                "the Metadata Info chunk entry {index} points to string offset {offset} outside the {}-byte string data",
                strings.len()
            )
        })?;
        let after = offset + key.len() + 1;
        let value = read_nul_string(strings, after).ok_or_else(|| {
            format!(
                "the Metadata Info chunk entry {index} carries a value string offset {after} outside the {}-byte string data",
                strings.len()
            )
        })?;
        if !key.is_empty() {
            out.push(CafInfoEntry { key, value });
        }
    }
    Ok(out)
}

/// Reads one NUL-terminated UTF-8 string at `offset`.
fn read_nul_string(bytes: &[u8], offset: usize) -> Option<String> {
    let end = bytes[offset..]
        .iter()
        .position(|byte| *byte == 0)
        .map(|position| offset + position)?;
    let text = String::from_utf8_lossy(&bytes[offset..end])
        .trim_matches('\0')
        .trim()
        .to_owned();
    (!text.is_empty()).then_some(text)
}

/// Parses a whole CAF file: header, chunks and their contents.
pub fn parse(bytes: &[u8]) -> Result<CafFile, String> {
    if bytes.len() < 8 {
        return Err("the CAF file is truncated: the 8-byte file header is incomplete".into());
    }
    if bytes[..4] != MAGIC {
        return Err(format!(
            "the file does not begin with the CAF marker {}: found {}",
            four_cc(&MAGIC),
            four_cc(&bytes[..4.min(bytes.len())])
        ));
    }
    let version = u16::from_be_bytes([bytes[4], bytes[5]]);
    let flags = u16::from_be_bytes([bytes[6], bytes[7]]);
    if version != CAF_VERSION {
        return Err(format!("unsupported CAF version {version}"));
    }

    let mut format: Option<CafAudioFormat> = None;
    let mut data: Option<(u64, u64, u32)> = None;
    let mut info: Vec<CafInfoEntry> = Vec::new();
    let mut layout: Option<CafChannelLayout> = None;
    let mut pakt_header: Option<CafPacketTable> = None;
    let mut pakt_body: Option<Vec<u8>> = None;
    let mut cookie: Option<Vec<u8>> = None;

    let mut offset = 8usize;
    let mut first = true;
    while offset < bytes.len() {
        if offset + 12 > bytes.len() {
            return Err(format!(
                "the chunk header at byte {offset} is truncated: fewer than 12 bytes remain"
            ));
        }
        let chunk_type = [bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]];
        let chunk_size = be_i64(bytes, offset + 4)?;
        let body_start = offset + 12;
        let body_end;
        let unknown_size = chunk_size == -1;
        if unknown_size {
            if chunk_type != *b"data" {
                return Err(format!(
                    "the chunk {} at byte {offset} declares the unknown size -1, which the CAF specification permits only for the Audio Data chunk",
                    four_cc(&chunk_type)
                ));
            }
            body_end = bytes.len();
        } else if chunk_size < -1 {
            return Err(format!(
                "the chunk {} at byte {offset} carries the invalid negative size {chunk_size}",
                four_cc(&chunk_type)
            ));
        } else {
            body_end = body_start
                .checked_add(chunk_size as usize)
                .ok_or_else(|| {
                    format!(
                        "the chunk {} at byte {offset} overflows the file offset space",
                        four_cc(&chunk_type)
                    )
                })?;
            if body_end > bytes.len() {
                return Err(format!(
                    "the chunk {} at byte {offset} is truncated: it declares {chunk_size} bytes but only {} remain",
                    four_cc(&chunk_type),
                    bytes.len() - body_start
                ));
            }
        }
        let body = &bytes[body_start..body_end];

        match &chunk_type[..] {
            b"desc" => {
                if body.len() < 32 {
                    return Err(format!(
                        "the Audio Description chunk is truncated: it declares {} bytes, fewer than the 32-byte CAFAudioFormat",
                        body.len()
                    ));
                }
                let parsed = CafAudioFormat {
                    sample_rate: be_f64(body, 0)?,
                    format_id: [body[8], body[9], body[10], body[11]],
                    format_flags: be_u32(body, 12)?,
                    bytes_per_packet: be_u32(body, 16)?,
                    frames_per_packet: be_u32(body, 20)?,
                    channels: be_u32(body, 24)?,
                    bits_per_channel: be_u32(body, 28)?,
                };
                validate_format(&parsed)?;
                format = Some(parsed);
            }
            b"data" => {
                if data.is_some() {
                    return Err("the CAF file carries a second Audio Data chunk".into());
                }
                if body.len() < 4 {
                    return Err(format!(
                        "the Audio Data chunk is truncated: it declares {} bytes, fewer than the 4-byte mEditCount",
                        body.len()
                    ));
                }
                let edit_count = be_u32(body, 0)?;
                let audio_size = (body.len() as u64).saturating_sub(4);
                data = Some((body_start as u64 + 4, audio_size, edit_count));
            }
            b"pakt" => {
                if pakt_header.is_none() {
                    pakt_header = Some(parse_pakt_header(body)?);
                    pakt_body = Some(body.to_vec());
                }
            }
            b"chan" => {
                if layout.is_none() {
                    layout = Some(parse_chan(body)?);
                }
            }
            b"info" => {
                if info.is_empty() {
                    info = parse_info(body)?;
                }
            }
            b"kuki" => {
                if cookie.is_none() && !body.is_empty() {
                    cookie = Some(body.to_vec());
                }
            }
            _ => {}
        }

        if unknown_size {
            // The specification: a chunk with the unknown size must be the
            // file's last chunk.
            break;
        }
        offset = body_end;
        first = false;
    }

    if first {
        return Err("the CAF file carries no chunks after its file header".into());
    }
    let format = format.ok_or(
        "the CAF file is missing the required Audio Description ('desc') chunk".to_owned(),
    )?;
    let (data_offset, data_size, edit_count) = data.ok_or(
        "the CAF file is missing the required Audio Data ('data') chunk".to_owned(),
    )?;

    let mut packet_table = pakt_header.take();
    if let (Some(table), Some(body)) = (packet_table.as_mut(), pakt_body.as_ref()) {
        parse_pakt_entries(table, body, &format)?;
    }

    if let Some(ref channel_layout) = layout {
        if !channel_layout.descriptions.is_empty()
            && channel_layout.descriptions.len() as u32 != format.channels
        {
            return Err(format!(
                "the Channel Layout chunk describes {} channels but the Audio Description chunk declares {}",
                channel_layout.descriptions.len(),
                format.channels
            ));
        }
    }

    Ok(CafFile {
        header: CafFileHeader { version, flags },
        format,
        info,
        channel_layout: layout,
        packet_table,
        magic_cookie: cookie,
        data_offset,
        data_size,
        edit_count,
    })
}

/// The human-readable name of a CAF format code, used in reports and scoped
/// error messages.
pub fn format_name(format_id: [u8; 4]) -> &'static str {
    match &format_id {
        b"lpcm" => "linear PCM",
        b"twos" => "16/24/32-bit signed big-endian linear PCM",
        b"sowt" => "16/24/32-bit signed little-endian linear PCM",
        b"ulaw" => "8-bit ISDN mu-law",
        b"alaw" => "8-bit A-law",
        b"alac" => "Apple Lossless",
        b"ima4" => "IMA4 ADPCM",
        b"aac " => "MPEG-4 AAC",
        b"mp4a" => "MPEG-4 AAC",
        b"MAC3" => "MACE 3:1",
        b"MAC6" => "MACE 6:1",
        b".mp1" => "MPEG Layer I",
        b".mp2" => "MPEG Layer II",
        b".mp3" => "MPEG Layer III",
        b"QClp" => "QUALCOMM PureVoice",
        _ => "unknown",
    }
}

/// Fidelity provenance for a CAF file's PCM: the significant bit depth the
/// source samples carried and whether they were IEEE floating point. The pair
/// matches the `Soundtrack::source_pcm_bits` / `source_pcm_float` convention
/// the other decoders use. G.711 mu-law and A-law expand to 16-bit linear
/// PCM, so they report 16. Apple Lossless reports the bit depth its magic
/// cookie states.
pub fn encoding_fidelity(file: &CafFile) -> (Option<u16>, bool) {
    let format = &file.format;
    if matches!(format.format_id, FORMAT_ULAW | FORMAT_ALAW) {
        return (Some(16), false);
    }
    if matches!(format.format_id, FORMAT_ALAC) {
        if let Some(cookie) = alac_cookie(file) {
            if cookie.len() >= 24 {
                // The ALACSpecificConfig carries the bit depth at offset 5.
                let depth = cookie[5];
                if (16..=32).contains(&depth) {
                    return (Some(u16::from(depth)), false);
                }
            }
        }
        return (None, false);
    }
    if format.is_linear_pcm() {
        let bits = format.bits_per_channel;
        if bits == 0 || bits > 64 {
            return (None, false);
        }
        let float = format.format_flags & FLAG_IS_FLOAT != 0;
        return (Some(bits as u16), float);
    }
    (None, false)
}

/// Returns the exact 64-bit float samples of a CAF file whose description
/// declares 64-bit floating-point PCM, or `None` for any other encoding.
pub fn decode_f64(bytes: &[u8]) -> Result<Option<Vec<f64>>, String> {
    let file = parse(bytes)?;
    let format = &file.format;
    if !(format.is_linear_pcm()
        && format.format_flags & FLAG_IS_FLOAT != 0
        && format.bits_per_channel == 64)
    {
        return Ok(None);
    }
    let data = audio_data(bytes, &file)?;
    let frame = frame_bytes(format)?;
    let little = format.format_flags & FLAG_IS_LITTLE_ENDIAN != 0;
    let channels = format.channels as usize;
    let mut samples = Vec::with_capacity(data.len() / frame);
    for chunk in data.chunks_exact(frame) {
        for position in 0..channels {
            let at = position * 8;
            let bytes8 = [
                chunk[at], chunk[at + 1], chunk[at + 2], chunk[at + 3], chunk[at + 4],
                chunk[at + 5], chunk[at + 6], chunk[at + 7],
            ];
            samples.push(if little {
                f64::from_le_bytes(bytes8)
            } else {
                f64::from_be_bytes(bytes8)
            });
        }
    }
    Ok(Some(samples))
}

/// Slices the audio bytes of a parsed file (past the 4-byte edit count).
fn audio_data<'a>(bytes: &'a [u8], file: &CafFile) -> Result<&'a [u8], String> {
    let start = file.data_offset as usize;
    let end = start
        .checked_add(file.data_size as usize)
        .ok_or("the CAF Audio Data chunk overflows the file offset space")?;
    bytes
        .get(start..end)
        .ok_or("the CAF Audio Data chunk extends past the end of the file")?;
    Ok(&bytes[start..end])
}

/// Extracts the ALAC specific configuration from the `'kuki'` chunk, or
/// synthesizes one when the file carries no cookie.
fn alac_cookie(file: &CafFile) -> Option<Vec<u8>> {
    let kuki = file.magic_cookie.as_deref()?;
    let mut offset = 0usize;
    while offset + 8 <= kuki.len() {
        let size = u32::from_be_bytes([
            kuki[offset],
            kuki[offset + 1],
            kuki[offset + 2],
            kuki[offset + 3],
        ]) as usize;
        let kind = [kuki[offset + 4], kuki[offset + 5], kuki[offset + 6], kuki[offset + 7]];
        if size < 8 || offset + size > kuki.len() {
            break;
        }
        if kind == *b"alac" {
            if size >= 36 {
                // MP4 'alac' sample entry: an 8-byte atom header, four bytes
                // of version/flags, then the 24-byte ALACSpecificConfig.
                let start = offset + 12;
                let end = (offset + size).min(start + 24);
                return Some(kuki[start..end].to_vec());
            }
            return None;
        }
        offset += size;
    }
    if kuki.len() == 24 || kuki.len() == 28 {
        return Some(kuki.to_vec());
    }
    None
}

/// Decodes the ALAC audio of a CAF file through the product's in-house ALAC
/// decoder, reusing the `'kuki'` magic cookie when the file carries one and
/// synthesizing a documented default otherwise.
fn decode_alac(bytes: &[u8], file: &CafFile) -> Result<PcmTrack, String> {
    let format = &file.format;
    let data = audio_data(bytes, file)?;
    let cookie = alac_cookie(file).unwrap_or_else(|| {
        alac::build_alac_magic_cookie_with_depth(
            file.sample_rate_u32(),
            format.channels as usize,
            ALAC_DEFAULT_BIT_DEPTH,
            0,
            0,
        )
    });
    let packets = packetize(data, file)?;
    let decoder = AlacStreamDecoder::new(&cookie)?;
    let mut samples = Vec::new();
    for packet in &packets {
        // The f64 path preserves the full 16-, 24- and 32-bit precision the
        // in-house decoder states; the product's track model is f32.
        decoder.decode_packet_f64(packet, &mut samples)?;
    }
    if let Some(table) = &file.packet_table {
        let channels = format.channels as usize;
        let trim = table.priming_frames > 0 || table.number_valid_frames > 0;
        if trim {
            let start = (table.priming_frames.max(0) as usize).saturating_mul(channels);
            let end = if table.number_valid_frames > 0 {
                start
                    .saturating_add((table.number_valid_frames as usize).saturating_mul(channels))
            } else {
                samples.len()
            };
            let start = start.min(samples.len());
            let end = end.min(samples.len());
            if end >= start {
                samples = samples[start..end].to_vec();
            }
        }
    }
    let samples: Vec<f32> = samples.iter().map(|&sample| sample as f32).collect();
    Ok(PcmTrack::new(
        decoder.sample_rate(),
        decoder.channels(),
        samples,
    ))
}

/// Splits the Audio Data chunk into compressed packets: by the Packet Table's
/// variable-length-integer sizes when present, else by the fixed
/// `mBytesPerPacket`.
fn packetize(data: &[u8], file: &CafFile) -> Result<Vec<Vec<u8>>, String> {
    if let Some(table) = &file.packet_table {
        if !table.packet_sizes.is_empty() {
            let mut offset = 0usize;
            let mut packets = Vec::with_capacity(table.packet_sizes.len());
            for (index, size) in table.packet_sizes.iter().enumerate() {
                let size = *size as usize;
                if offset + size > data.len() {
                    return Err(format!(
                        "packet {index} declares {size} bytes but only {} remain in the Audio Data chunk",
                        data.len().saturating_sub(offset)
                    ));
                }
                packets.push(data[offset..offset + size].to_vec());
                offset += size;
            }
            if offset != data.len() {
                return Err(format!(
                    "the Audio Data chunk carries {} bytes past the {} the Packet Table accounts for",
                    data.len() - offset,
                    table.packet_sizes.len()
                ));
            }
            return Ok(packets);
        }
    }
    let bytes_per_packet = file.format.bytes_per_packet;
    if bytes_per_packet != 0 {
        let bytes = bytes_per_packet as usize;
        if data.len() % bytes != 0 {
            return Err(format!(
                "the Audio Data chunk ends mid packet: {} bytes remain past {} whole packets of {bytes} bytes",
                data.len() % bytes,
                data.len() / bytes
            ));
        }
        return Ok(data.chunks(bytes).map(|packet| packet.to_vec()).collect());
    }
    Err(
        "the CAF file carries variable-size packets without a Packet Table chunk".into(),
    )
}

/// The validated decode shape of a linear-PCM track: everything the
/// per-frame decoder needs, checked once per file.
struct PcmLayout {
    channels: usize,
    frame: usize,
    cell: usize,
    cell_bits: u32,
    bits: u32,
    float: bool,
    little: bool,
}

/// Validates a linear-PCM Audio Description against the specification and
/// derives the frame layout the decoder works with.
fn pcm_layout(file: &CafFile) -> Result<PcmLayout, String> {
    let format = &file.format;
    let channels = format.channels as usize;
    let frame = frame_bytes(format)?;
    let float = format.format_flags & FLAG_IS_FLOAT != 0;
    let little = match format.format_id {
        FORMAT_TWOS => false,
        FORMAT_SOWT => true,
        _ => format.format_flags & FLAG_IS_LITTLE_ENDIAN != 0,
    };
    let bits = format.bits_per_channel;
    if frame % channels != 0 {
        return Err(format!(
            "the Audio Description chunk declares mBytesPerPacket = {} which is not a whole number of {channels}-channel frames",
            format.bytes_per_packet
        ));
    }
    let cell = frame / channels;
    let cell_bits = (cell * 8) as u32;
    if bits == 0 {
        return Err("the Audio Description chunk declares mBitsPerChannel = 0 for linear PCM".into());
    }
    if bits > cell_bits {
        return Err(format!(
            "the Audio Description chunk declares mBitsPerChannel = {bits} which does not fit the {cell}-byte frames it declares"
        ));
    }
    if float && !matches!(bits, 32 | 64) {
        return Err(format!(
            "floating-point linear PCM with mBitsPerChannel = {bits}; the specification defines 32- and 64-bit floats"
        ));
    }
    if float && cell_bits != bits {
        return Err(format!(
            "floating-point linear PCM with mBitsPerChannel = {bits} but {cell}-byte sample cells"
        ));
    }
    if !float && bits > 32 {
        return Err(format!(
            "integer linear PCM with mBitsPerChannel = {bits}; this decoder expands 8-, 12-, 16-, 18-, 20-, 24- and 32-bit integers"
        ));
    }
    Ok(PcmLayout {
        channels,
        frame,
        cell,
        cell_bits,
        bits,
        float,
        little,
    })
}

/// Decodes one sample cell into full scale. `decode_linear_pcm` documents
/// the packing rules this applies.
fn decode_pcm_value(field: &[u8], layout: &PcmLayout) -> f32 {
    let cell = layout.cell;
    if layout.float {
        // Floating-point PCM fills its cell exactly; the cell is
        // read in the file's byte order.
        let decoded = if cell == 4 {
            let order = if layout.little {
                [field[0], field[1], field[2], field[3]]
            } else {
                [field[3], field[2], field[1], field[0]]
            };
            f64::from(f32::from_le_bytes(order))
        } else {
            let order = if layout.little {
                [
                    field[0], field[1], field[2], field[3], field[4], field[5], field[6],
                    field[7],
                ]
            } else {
                [
                    field[7], field[6], field[5], field[4], field[3], field[2], field[1],
                    field[0],
                ]
            };
            f64::from_le_bytes(order)
        };
        decoded as f32
    } else {
        // Widen the sample cell into a right-aligned 32-bit
        // big-endian container; little-endian files reverse the
        // cell's byte order first. The high-aligned-unpacked and
        // non-byte-aligned packings then sign-extend from the cell
        // and shift down to the declared bit depth.
        let mut order = [0u8; 4];
        order[4 - cell..].copy_from_slice(field);
        if layout.little {
            order[4 - cell..].reverse();
        }
        let raw = u32::from_be_bytes(order);
        let widened = sign_extend(raw, layout.cell_bits);
        let shifted = if layout.cell_bits > layout.bits {
            widened >> (layout.cell_bits - layout.bits)
        } else {
            widened
        };
        let value = sign_extend(shifted as u32, layout.bits);
        (f64::from(value) / (1u32 << (layout.bits - 1)) as f64) as f32
    }
}

/// Decodes whole linear-PCM frames `[frame_start, frame_end)` from `data`
/// into `dest`, which holds exactly `(frame_end - frame_start) * channels`
/// interleaved samples.
fn decode_pcm_range(
    layout: &PcmLayout,
    data: &[u8],
    dest: &mut [f32],
    frame_start: usize,
    frame_end: usize,
) {
    for index in frame_start..frame_end {
        let chunk = &data[index * layout.frame..(index + 1) * layout.frame];
        for position in 0..layout.channels {
            let at = position * layout.cell;
            let field = &chunk[at..at + layout.cell];
            dest[(index - frame_start) * layout.channels + position] =
                decode_pcm_value(field, layout);
        }
    }
}

/// Decodes the file's linear-PCM Audio Data chunk into a `PcmTrack`:
/// 8/16/24/32-bit integers and 32/64-bit floats, both endiannesses, packed
/// and high-aligned-unpacked 24-bit.
fn decode_linear_pcm(file: &CafFile, data: &[u8]) -> Result<PcmTrack, String> {
    let layout = pcm_layout(file)?;
    if data.len() % layout.frame != 0 {
        return Err(format!(
            "the Audio Data chunk ends mid frame: {} bytes remain past {} whole frames of {} bytes",
            data.len() % layout.frame,
            data.len() / layout.frame,
            layout.frame
        ));
    }
    let frames = data.len() / layout.frame;
    let mut samples = vec![0f32; frames * layout.channels];
    decode_pcm_range(&layout, data, &mut samples, 0, frames);
    Ok(PcmTrack::new(file.sample_rate_u32(), layout.channels, samples))
}

/// Decodes G.711 mu-law or A-law audio through the product's in-house AU
/// expanders.
fn decode_g711(file: &CafFile, data: &[u8], ulaw: bool) -> Result<PcmTrack, String> {
    let channels = file.format.channels as usize;
    if data.len() % channels != 0 {
        return Err(format!(
            "the Audio Data chunk ends mid frame: {} bytes remain past {} whole frames of {channels} bytes",
            data.len() % channels,
            data.len() / channels
        ));
    }
    let samples = data
        .iter()
        .map(|&byte| {
            let linear = if ulaw {
                ulaw_to_linear16(byte)
            } else {
                alaw_to_linear16(byte)
            };
            f32::from(linear) / 32768.0
        })
        .collect();
    Ok(PcmTrack::new(file.sample_rate_u32(), channels, samples))
}

/// Decodes a parsed CAF file into a normalized `PcmTrack`.
fn decode_parsed(bytes: &[u8], file: &CafFile) -> Result<PcmTrack, String> {
    let data = audio_data(bytes, file)?;
    let format = &file.format;
    if format.is_linear_pcm() {
        decode_linear_pcm(file, data)
    } else if format.format_id == FORMAT_ULAW {
        decode_g711(file, data, true)
    } else if format.format_id == FORMAT_ALAW {
        decode_g711(file, data, false)
    } else if format.format_id == FORMAT_ALAC {
        decode_alac(bytes, file)
    } else if format.format_id == FORMAT_MP2 || format.format_id == FORMAT_MP3 {
        decode_mpeg_stream(data, file)
    } else if format.format_id == FORMAT_AAC || format.format_id == FORMAT_MP4A {
        decode_aac_stream(data, file)
    } else {
        Err(format!(
            "unsupported CAF format {}: the decoder expands linear PCM, G.711 mu-law, G.711 A-law, Apple Lossless, MPEG Layer II/III and AAC-LC",
            four_cc(&format.format_id)
        ))
    }
}

/// Decodes MPEG Layer II/III audio by joining the file's packets into one
/// frame stream and passing it through the product's in-house MPEG audio
/// decoder — the same join-then-decode path the Matroska audio splitter uses,
/// since MPEG frames carry their own headers and resynchronise freely.
fn decode_mpeg_stream(data: &[u8], file: &CafFile) -> Result<PcmTrack, String> {
    let packets = packetize(data, file)?;
    let total = packets.iter().map(Vec::len).sum::<usize>();
    let mut joined = Vec::with_capacity(total);
    for packet in &packets {
        joined.extend_from_slice(packet);
    }
    mpeg_audio::decode_mpeg_audio(&joined)
}

/// Decodes AAC-LC audio through the product's in-house AAC-LC decoder. The
/// ISO/IEC 14496-3 `AudioSpecificConfig` comes from the file's `'kuki'` chunk;
/// without one the stream's configuration is unknown and the decoder reports a
/// scoped error rather than guessing.
fn decode_aac_stream(data: &[u8], file: &CafFile) -> Result<PcmTrack, String> {
    let config = file.magic_cookie.as_deref().filter(|kuki| !kuki.is_empty()).ok_or(
        "the CAF file carries no AudioSpecificConfig in a Metadata ('kuki') chunk, so its AAC stream cannot be decoded",
    )?;
    let (sample_rate, channels) = aac_lc::validate_aac_lc_config(config)?;
    let packets = packetize(data, file)?;
    let samples = aac_lc::decode_audio_with_rate(&packets, usize::from(channels), sample_rate)?;
    Ok(PcmTrack::new(sample_rate, usize::from(channels), samples))
}

/// Decodes a whole CAF file into a normalized `PcmTrack`.
pub fn decode(bytes: &[u8]) -> Result<PcmTrack, String> {
    let file = parse(bytes)?;
    decode_parsed(bytes, &file)
}

/// Decodes a whole CAF file and returns the track with its parsed header.
pub fn decode_with_header(bytes: &[u8]) -> Result<(PcmTrack, CafFile), String> {
    let file = parse(bytes)?;
    let track = decode_parsed(bytes, &file)?;
    Ok((track, file))
}

/// Decodes a whole CAF file, spreading the linear-PCM frame decode across
/// `workers` threads on the multicore CPU pool. The in-house stream codecs
/// (Apple Lossless, MPEG Layer II/III, AAC-LC) carry sequential bitstreams
/// and decode single-threaded — `workers` then bounds only the reported
/// budget, never the threads. Cancellation is checked between frame ranges
/// and a worker panic surfaces as a scoped error, matching the IRCAM
/// streaming path's contract.
pub fn decode_parallel(
    bytes: &[u8],
    workers: usize,
    cancel: &AtomicBool,
) -> Result<PcmTrack, String> {
    let file = parse(bytes)?;
    if !file.format.is_linear_pcm() {
        return decode_parsed(bytes, &file);
    }
    let data = audio_data(bytes, &file)?;
    let layout = pcm_layout(&file)?;
    if data.len() % layout.frame != 0 {
        return Err(format!(
            "the Audio Data chunk ends mid frame: {} bytes remain past {} whole frames of {} bytes",
            data.len() % layout.frame,
            data.len() / layout.frame,
            layout.frame
        ));
    }
    let total_frames = data.len() / layout.frame;
    if total_frames == 0 {
        return Ok(PcmTrack::new(file.sample_rate_u32(), layout.channels, Vec::new()));
    }
    // Clamp the pool to the frame count, split whole frame ranges, and let
    // each worker own a disjoint slice of the destination — the IRCAM
    // streaming path's exact threading contract.
    let workers = workers.clamp(1, total_frames);
    let chunk = (total_frames + workers - 1) / workers;
    let channels = layout.channels;
    let mut samples = vec![0f32; total_frames * channels];
    let data_ref = data;
    let layout_ref = &layout;
    let scope_result = std::thread::scope(|scope| -> Result<(), String> {
        let mut handles = Vec::new();
        let mut rest: &mut [f32] = &mut samples;
        let mut frame_start = 0usize;
        while frame_start < total_frames {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".to_string());
            }
            let frame_end = (frame_start + chunk).min(total_frames);
            let len = (frame_end - frame_start) * channels;
            let (dest, tail) = rest.split_at_mut(len);
            let handle = scope.spawn(move || {
                decode_pcm_range(layout_ref, data_ref, dest, frame_start, frame_end);
            });
            handles.push(handle);
            rest = tail;
            frame_start = frame_end;
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| "CAF: decoder worker panicked".to_string())?;
        }
        Ok(())
    });
    scope_result?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    Ok(PcmTrack::new(file.sample_rate_u32(), channels, samples))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(chunk_type: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + body.len());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(&(body.len() as i64).to_be_bytes());
        out.extend_from_slice(body);
        out
    }

    fn unknown_sized_chunk(chunk_type: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + body.len());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(&(-1i64).to_be_bytes());
        out.extend_from_slice(body);
        out
    }

    fn desc(
        sample_rate: f64,
        format_id: [u8; 4],
        format_flags: u32,
        bytes_per_packet: u32,
        frames_per_packet: u32,
        channels: u32,
        bits: u32,
    ) -> Vec<u8> {
        let mut body = Vec::with_capacity(32);
        body.extend_from_slice(&sample_rate.to_be_bytes());
        body.extend_from_slice(&format_id);
        body.extend_from_slice(&format_flags.to_be_bytes());
        body.extend_from_slice(&bytes_per_packet.to_be_bytes());
        body.extend_from_slice(&frames_per_packet.to_be_bytes());
        body.extend_from_slice(&channels.to_be_bytes());
        body.extend_from_slice(&bits.to_be_bytes());
        chunk(b"desc", &body)
    }

    fn data_chunk(edit_count: u32, audio: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(4 + audio.len());
        body.extend_from_slice(&edit_count.to_be_bytes());
        body.extend_from_slice(audio);
        chunk(b"data", &body)
    }

    fn caf(desc_body: Vec<u8>, data: Vec<u8>) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&CAF_VERSION.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&desc_body);
        out.extend_from_slice(&data);
        out
    }

    fn pcm16_le(samples: &[i16]) -> Vec<u8> {
        samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect()
    }

    /// Encodes a value as a specification variable-length integer: seven-bit
    /// groups, most significant first, with the high bit set on every group
    /// but the last.
    fn vlq_encode(value: u64) -> Vec<u8> {
        let mut groups = Vec::new();
        let mut remaining = value;
        loop {
            groups.push((remaining & 0x7F) as u8);
            remaining >>= 7;
            if remaining == 0 {
                break;
            }
        }
        let last = groups.len() - 1;
        groups
            .into_iter()
            .rev()
            .enumerate()
            .map(|(index, group)| {
                if index == last {
                    group
                } else {
                    group | 0x80
                }
            })
            .collect()
    }

    #[test]
    fn looks_like_caf_requires_the_marker() {
        assert!(looks_like_caf(b"caff...."));
        assert!(!looks_like_caf(b"RIFF...."));
        assert!(!looks_like_caf(b"caf"));
    }

    #[test]
    fn parses_the_minimal_file_and_reports_it() {
        let file_bytes = caf(
            desc(48_000.0, FORMAT_LINEAR_PCM, FLAG_IS_LITTLE_ENDIAN, 4, 1, 2, 16),
            data_chunk(0, &pcm16_le(&[0, 1024, -1024, 0, 1024, -1024])),
        );
        let file = parse(&file_bytes).expect("the file parses");
        assert_eq!(file.header.version, CAF_VERSION);
        assert_eq!(file.format.sample_rate, 48_000.0);
        assert_eq!(file.format.channels, 2);
        assert_eq!(file.format.bits_per_channel, 16);
        assert_eq!(file.frame_count(), 3);
        assert_eq!(file.edit_count, 0);
    }

    #[test]
    fn rejects_bad_magic_version_and_truncation() {
        let mut good = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, 2, 2, 1, 1, 16),
            data_chunk(0, &[0, 0]),
        );
        let err = parse(&b"RIFFxxxx".to_vec()).unwrap_err();
        assert!(err.contains("caff"), "{err}");
        good[4] = 0;
        good[5] = 2;
        let err = parse(&good).unwrap_err();
        assert!(err.contains("version 2"), "{err}");
        good[5] = 1;
        let truncated = good[..good.len() - 1].to_vec();
        let err = parse(&truncated).unwrap_err();
        assert!(err.contains("truncated"), "{err}");
        assert!(parse(&[]).unwrap_err().contains("truncated"));
    }

    #[test]
    fn rejects_missing_desc_and_data() {
        let mut only_desc = Vec::new();
        only_desc.extend_from_slice(&MAGIC);
        only_desc.extend_from_slice(&CAF_VERSION.to_be_bytes());
        only_desc.extend_from_slice(&0u16.to_be_bytes());
        only_desc.extend_from_slice(&desc(44_100.0, FORMAT_LINEAR_PCM, 2, 2, 1, 1, 16));
        let err = parse(&only_desc).unwrap_err();
        assert!(err.contains("'desc'") || err.contains("Audio Data"), "{err}");

        let mut only_data = Vec::new();
        only_data.extend_from_slice(&MAGIC);
        only_data.extend_from_slice(&CAF_VERSION.to_be_bytes());
        only_data.extend_from_slice(&0u16.to_be_bytes());
        only_data.extend_from_slice(&data_chunk(0, &[0, 0]));
        let err = parse(&only_data).unwrap_err();
        assert!(err.contains("desc"), "{err}");
    }

    #[test]
    fn decodes_signed_integer_pcm_both_endiannesses() {
        let samples = [0i16, 32767, -32768, 16384, -1];
        let audio = samples
            .iter()
            .flat_map(|sample| sample.to_be_bytes())
            .collect::<Vec<u8>>();
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, 0, 2, 1, 1, 16),
            data_chunk(7, &audio),
        );
        let track = decode(&file).expect("decodes");
        assert_eq!(track.sample_rate, 44_100);
        assert_eq!(track.channels, 1);
        let expected = [0.0, 32767.0 / 32768.0, -1.0, 0.5, -1.0 / 32768.0];
        for (actual, want) in track.samples.iter().zip(expected) {
            assert!((actual - want).abs() < 1e-6, "{actual} vs {want}");
        }

        let audio = pcm16_le(&samples);
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, FLAG_IS_LITTLE_ENDIAN, 2, 1, 1, 16),
            data_chunk(0, &audio),
        );
        let track = decode(&file).expect("decodes LE");
        for (actual, want) in track.samples.iter().zip(expected) {
            assert!((actual - want).abs() < 1e-6, "{actual} vs {want}");
        }
    }

    #[test]
    fn decodes_legacy_twos_and_sowt_identifiers() {
        let samples = [1000i16, -1000];
        let be = samples
            .iter()
            .flat_map(|sample| sample.to_be_bytes())
            .collect::<Vec<u8>>();
        let file = caf(
            desc(44_100.0, FORMAT_TWOS, 0, 2, 1, 1, 16),
            data_chunk(0, &be),
        );
        let track = decode(&file).expect("twos decodes");
        assert!((track.samples[0] - 1000.0 / 32768.0).abs() < 1e-6);

        let le = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect::<Vec<u8>>();
        let file = caf(
            desc(44_100.0, FORMAT_SOWT, 0, 2, 1, 1, 16),
            data_chunk(0, &le),
        );
        let track = decode(&file).expect("sowt decodes");
        assert!((track.samples[0] - 1000.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn decodes_24bit_packed_and_unpacked_both_endiannesses() {
        // Packed 24-bit: three bytes per sample, most significant first for
        // big-endian, least significant first for little-endian.
        let packed_be = [0xAAu8, 0xBB, 0xCC];
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, 0, 3, 1, 1, 24),
            data_chunk(0, &packed_be),
        );
        let track = decode(&file).expect("packed BE decodes");
        // 0xAABBCC carries its bit-23 sign set, so the signed 24-bit value
        // the decoder produces is 0xAABBCC - 0x1000000.
        let want = i24_to_f32(-5_588_020);
        assert!((track.samples[0] - want).abs() < 1e-6);

        let packed_le = [0xCCu8, 0xBB, 0xAA];
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, FLAG_IS_LITTLE_ENDIAN, 3, 1, 1, 24),
            data_chunk(0, &packed_le),
        );
        let track = decode(&file).expect("packed LE decodes");
        assert!((track.samples[0] - want).abs() < 1e-6);

        // Unpacked 24-bit: high-aligned within the 4-byte field, so a parser
        // treats it as a 32-bit integer whose lowest 8 bits are zero.
        let unpacked_be = [0xAAu8, 0xBB, 0xCC, 0x00];
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, 0, 4, 1, 1, 24),
            data_chunk(0, &unpacked_be),
        );
        let track = decode(&file).expect("unpacked BE decodes");
        assert!((track.samples[0] - want).abs() < 1e-6);

        let unpacked_le = [0x00u8, 0xCC, 0xBB, 0xAA];
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, FLAG_IS_LITTLE_ENDIAN, 4, 1, 1, 24),
            data_chunk(0, &unpacked_le),
        );
        let track = decode(&file).expect("unpacked LE decodes");
        assert!((track.samples[0] - want).abs() < 1e-6);

        // Negative unpacked 24-bit stays sign-extended.
        let unpacked_be = [0xFFu8, 0xFF, 0xFF, 0x00];
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, 0, 4, 1, 1, 24),
            data_chunk(0, &unpacked_be),
        );
        let track = decode(&file).expect("negative unpacked decodes");
        assert!((track.samples[0] - (-1.0 / 8_388_608.0)).abs() < 1e-9);
    }

    #[test]
    fn decodes_8bit_and_32bit_integer_pcm() {
        // The specification states integer PCM is signed when the float flag
        // is zero, so 8-bit samples are signed two's complement.
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, 0, 1, 1, 1, 8),
            data_chunk(0, &[0, 64, 128, 255]),
        );
        let track = decode(&file).expect("8-bit decodes");
        assert!((track.samples[0] - 0.0).abs() < 1e-6);
        assert!((track.samples[1] - 0.5).abs() < 1e-6);
        assert!((track.samples[2] + 1.0).abs() < 1e-6);
        assert!((track.samples[3] + 1.0 / 128.0).abs() < 1e-6);

        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, 0, 4, 1, 1, 32),
            data_chunk(0, &[0x7f, 0xff, 0xff, 0xff, 0x80, 0x00, 0x00, 0x00]),
        );
        let track = decode(&file).expect("32-bit decodes");
        assert!((track.samples[0] - 1.0).abs() < 1e-6);
        assert!((track.samples[1] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn decodes_float_pcm_both_endiannesses() {
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, FLAG_IS_FLOAT, 4, 1, 1, 32),
            data_chunk(0, &[0x3f, 0x00, 0x00, 0x00]),
        );
        let track = decode(&file).expect("float32 BE decodes");
        assert!((track.samples[0] - 0.5).abs() < 1e-6);

        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, FLAG_IS_FLOAT | FLAG_IS_LITTLE_ENDIAN, 4, 1, 1, 32),
            data_chunk(0, &[0x00, 0x00, 0x00, 0x3f]),
        );
        let track = decode(&file).expect("float32 LE decodes");
        assert!((track.samples[0] - 0.5).abs() < 1e-6);

        let mut body = Vec::new();
        body.extend_from_slice(&1.0f64.to_be_bytes());
        body.extend_from_slice(&(-0.25f64).to_be_bytes());
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, FLAG_IS_FLOAT, 8, 1, 1, 64),
            data_chunk(0, &body),
        );
        let track = decode(&file).expect("float64 BE decodes");
        assert!((track.samples[0] - 1.0).abs() < 1e-9);
        assert!((track.samples[1] + 0.25).abs() < 1e-9);
    }

    #[test]
    fn decodes_stereo_interleaved_pcm() {
        let audio = pcm16_le(&[100, -100, 200, -200]);
        let file = caf(
            desc(48_000.0, FORMAT_LINEAR_PCM, FLAG_IS_LITTLE_ENDIAN, 4, 1, 2, 16),
            data_chunk(0, &audio),
        );
        let track = decode(&file).expect("stereo decodes");
        assert_eq!(track.channels, 2);
        assert_eq!(track.samples.len(), 4);
        assert!((track.samples[0] - 100.0 / 32768.0).abs() < 1e-6);
        assert!((track.samples[2] - 200.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn decodes_g711_and_reports_fidelity() {
        // G.711 known vectors, matching the AU expander's own tests.
        let file = caf(
            desc(8_000.0, FORMAT_ULAW, 0, 1, 1, 1, 8),
            data_chunk(0, &[0xff, 0x00, 0x80, 0x7f]),
        );
        let track = decode(&file).expect("mu-law decodes");
        assert!((track.samples[0] - 0.0).abs() < 1e-6);
        assert!((track.samples[1] - (-32124.0 / 32768.0)).abs() < 1e-6);
        assert!((track.samples[2] - (32124.0 / 32768.0)).abs() < 1e-6);
        let (bits, float) = encoding_fidelity(&parse(&file).unwrap());
        assert_eq!(bits, Some(16));
        assert!(!float);
    }

    #[test]
    fn scoped_errors_for_truncated_frames_and_bad_frames() {
        // One byte of a two-byte frame remains.
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, 0, 2, 1, 1, 16),
            data_chunk(0, &[0, 0, 0]),
        );
        let err = decode(&file).unwrap_err();
        assert!(err.contains("mid frame"), "{err}");

        // A zero sample rate is invalid per the specification.
        let file = caf(
            desc(0.0, FORMAT_LINEAR_PCM, 0, 2, 1, 1, 16),
            data_chunk(0, &[0, 0]),
        );
        let err = decode(&file).unwrap_err();
        assert!(err.contains("sample rate"), "{err}");

        // An unsupported format code is scoped to the format.
        let file = caf(
            desc(44_100.0, *b"ima4", 0, 2, 32, 1, 0),
            data_chunk(0, &[0; 32]),
        );
        let err = decode(&file).unwrap_err();
        assert!(err.contains("'ima4'"), "{err}");

        // A negative chunk size (other than -1) is invalid.
        let mut file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, 0, 2, 1, 1, 16),
            data_chunk(0, &[0, 0]),
        );
        file[12] = 0x80;
        let err = parse(&file).unwrap_err();
        assert!(err.contains("invalid negative size"), "{err}");

        // The unknown size -1 is permitted only for the Audio Data chunk.
        let mut file = Vec::new();
        file.extend_from_slice(&MAGIC);
        file.extend_from_slice(&CAF_VERSION.to_be_bytes());
        file.extend_from_slice(&0u16.to_be_bytes());
        file.extend_from_slice(&desc(
            44_100.0,
            FORMAT_LINEAR_PCM,
            0,
            2,
            1,
            1,
            16,
        ));
        file.extend_from_slice(&unknown_sized_chunk(b"free", &[0; 4]));
        let err = parse(&file).unwrap_err();
        assert!(err.contains("Audio Data"), "{err}");
    }

    #[test]
    fn unknown_size_data_chunk_spans_to_end_of_file() {
        let audio = pcm16_le(&[1, 2, 3, 4]);
        let mut body = Vec::new();
        body.extend_from_slice(&0u32.to_be_bytes());
        body.extend_from_slice(&audio);
        // The specification: a chunk declaring the unknown size -1 carries
        // every remaining byte of the file, so the data chunk ends at EOF.
        let file = {
            let mut out = Vec::new();
            out.extend_from_slice(&MAGIC);
            out.extend_from_slice(&CAF_VERSION.to_be_bytes());
            out.extend_from_slice(&0u16.to_be_bytes());
            out.extend_from_slice(&desc(
                44_100.0,
                FORMAT_LINEAR_PCM,
                FLAG_IS_LITTLE_ENDIAN,
                2,
                1,
                1,
                16,
            ));
            out.extend_from_slice(&unknown_sized_chunk(b"data", &body));
            out
        };
        let parsed = parse(&file).expect("unknown-sized data parses");
        assert_eq!(parsed.data_size, audio.len() as u64);
        let track = decode(&file).expect("unknown-sized data decodes");
        assert_eq!(track.samples.len(), 4);
    }

    #[test]
    fn vlq_decodes_msb_first_seven_bit_groups() {
        // The specification's example: 128 is encoded 0x81 0x00 — the first
        // byte carries the most significant seven-bit group.
        assert_eq!(read_vlq(&[0x81, 0x00], 0).unwrap(), (128, 2));
        assert_eq!(read_vlq(&[0x00], 0).unwrap(), (0, 1));
        assert_eq!(read_vlq(&[0x7f], 0).unwrap(), (127, 1));
        assert_eq!(read_vlq(&[0x81, 0x7f], 0).unwrap(), (255, 2));
        assert_eq!(
            read_vlq(&[0x83, 0xff, 0x7f], 0).unwrap(),
            (u64::from(u16::MAX), 3)
        );
        assert!(read_vlq(&[0x81], 0).is_err());
    }

    #[test]
    fn parses_packet_table_channel_layout_and_info_chunks() {
        let audio = pcm16_le(&[1, 2, 3, 4]);
        // A packet table with two VLQ packet sizes (3 and 4 bytes).
        let mut pakt_body = Vec::new();
        pakt_body.extend_from_slice(&2i64.to_be_bytes());
        pakt_body.extend_from_slice(&2i64.to_be_bytes());
        pakt_body.extend_from_slice(&0i32.to_be_bytes());
        pakt_body.extend_from_slice(&0i32.to_be_bytes());
        pakt_body.extend_from_slice(&[0x03, 0x04]);
        // A channel layout for two channels.
        let mut chan_body = Vec::new();
        chan_body.extend_from_slice(&0x0065_0002u32.to_be_bytes());
        chan_body.extend_from_slice(&0x3u32.to_be_bytes());
        chan_body.extend_from_slice(&2u32.to_be_bytes());
        chan_body.extend_from_slice(&[0u8; 48]);
        // An info chunk with one key/value pair.
        let key = b"title\0";
        let value = b"CAF test\0";
        let mut info_body = Vec::new();
        info_body.extend_from_slice(&1u32.to_be_bytes());
        info_body.extend_from_slice(&1u32.to_be_bytes());
        info_body.extend_from_slice(&0i64.to_be_bytes());
        info_body.extend_from_slice(key);
        info_body.extend_from_slice(value);

        let mut file = Vec::new();
        file.extend_from_slice(&MAGIC);
        file.extend_from_slice(&CAF_VERSION.to_be_bytes());
        file.extend_from_slice(&0u16.to_be_bytes());
        // The packet table carries entries because the description declares
        // variable-size packets (mBytesPerPacket = 0); the channel layout
        // describes the same two channels the description declares.
        file.extend_from_slice(&desc(
            44_100.0,
            FORMAT_LINEAR_PCM,
            FLAG_IS_LITTLE_ENDIAN,
            0,
            1,
            2,
            16,
        ));
        file.extend_from_slice(&chunk(b"pakt", &pakt_body));
        file.extend_from_slice(&chunk(b"chan", &chan_body));
        file.extend_from_slice(&chunk(b"info", &info_body));
        file.extend_from_slice(&data_chunk(0, &audio));

        let file = parse(&file).expect("the full file parses");
        let table = file.packet_table.as_ref().expect("packet table");
        assert_eq!(table.number_packets, 2);
        assert_eq!(table.packet_sizes, vec![3, 4]);
        let layout = file.channel_layout.as_ref().expect("channel layout");
        assert_eq!(layout.layout_tag, 0x0065_0002);
        assert_eq!(layout.descriptions.len(), 2);
        assert_eq!(file.info.len(), 1);
        assert_eq!(file.info[0].key, "title");
        assert_eq!(file.info[0].value, "CAF test");
    }

    #[test]
    fn alac_roundtrips_through_the_in_house_decoder() {
        let rate = 48_000u32;
        let frames = 5000usize;
        let samples: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                0.35f32 * f32::sin(2.0 * std::f32::consts::PI * 440.0 * t as f32)
            })
            .collect();
        let track = PcmTrack::new(rate, 1, samples);
        let (cookie, packets) = alac::encode_alac_packets(&track).expect("encodes");

        // Build the kuki chunk the way writers emit it: frma + alac atoms.
        let mut kuki = Vec::new();
        kuki.extend_from_slice(&(12u32).to_be_bytes());
        kuki.extend_from_slice(b"frma");
        kuki.extend_from_slice(b"alac");
        // The 'alac' atom is an 8-byte header, four bytes of version/flags
        // and the 24-byte magic cookie, exactly as writers emit it.
        kuki.extend_from_slice(&((cookie.len() + 12) as u32).to_be_bytes());
        kuki.extend_from_slice(b"alac");
        kuki.extend_from_slice(&0u32.to_be_bytes());
        kuki.extend_from_slice(&cookie);

        // The packet table lists each packet's size as a VLQ.
        let mut pakt_body = Vec::new();
        pakt_body.extend_from_slice(&(packets.len() as i64).to_be_bytes());
        pakt_body.extend_from_slice(&(frames as i64).to_be_bytes());
        pakt_body.extend_from_slice(&0i32.to_be_bytes());
        pakt_body.extend_from_slice(&0i32.to_be_bytes());
        for (bytes, _) in &packets {
            pakt_body.extend_from_slice(&vlq_encode(bytes.len() as u64));
        }

        let mut audio = Vec::new();
        for (bytes, _) in &packets {
            audio.extend_from_slice(bytes);
        }

        let mut file = Vec::new();
        file.extend_from_slice(&MAGIC);
        file.extend_from_slice(&CAF_VERSION.to_be_bytes());
        file.extend_from_slice(&0u16.to_be_bytes());
        file.extend_from_slice(&desc(
            rate as f64,
            FORMAT_ALAC,
            0,
            0,
            4096,
            1,
            0,
        ));
        file.extend_from_slice(&chunk(b"kuki", &kuki));
        file.extend_from_slice(&chunk(b"pakt", &pakt_body));
        file.extend_from_slice(&data_chunk(0, &audio));

        let (decoded, parsed) = decode_with_header(&file).expect("ALAC decodes");
        assert_eq!(decoded.sample_rate, rate);
        assert_eq!(decoded.channels, 1);
        assert!(
            (decoded.samples.len() as i64 - frames as i64).abs() <= 4096,
            "decoded {} frames for {frames}",
            decoded.samples.len()
        );
        let (bits, float) = encoding_fidelity(&parsed);
        assert_eq!(bits, Some(24));
        assert!(!float);
    }

    #[test]
    fn alac_without_kuki_synthesizes_a_cookie_and_decodes() {
        let track = PcmTrack::new(44_100, 1, vec![0.1f32; 1000]);
        let (cookie, packets) = alac::encode_alac_packets(&track).expect("encodes");
        let mut audio = Vec::new();
        let mut pakt_body = Vec::new();
        pakt_body.extend_from_slice(&(packets.len() as i64).to_be_bytes());
        pakt_body.extend_from_slice(&1000i64.to_be_bytes());
        pakt_body.extend_from_slice(&0i32.to_be_bytes());
        pakt_body.extend_from_slice(&0i32.to_be_bytes());
        for (bytes, _) in &packets {
            pakt_body.extend_from_slice(&vlq_encode(bytes.len() as u64));
            audio.extend_from_slice(bytes);
        }
        let mut file = Vec::new();
        file.extend_from_slice(&MAGIC);
        file.extend_from_slice(&CAF_VERSION.to_be_bytes());
        file.extend_from_slice(&0u16.to_be_bytes());
        file.extend_from_slice(&desc(44_100.0, FORMAT_ALAC, 0, 0, 4096, 1, 0));
        file.extend_from_slice(&chunk(b"pakt", &pakt_body));
        file.extend_from_slice(&data_chunk(0, &audio));
        let decoded = decode(&file).expect("cookie-less ALAC decodes");
        assert_eq!(decoded.channels, 1);
        assert!(decoded.samples.len() >= 1000);
        let _ = cookie;
    }

    #[test]
    fn decode_f64_returns_exact_samples_only_for_float64() {
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, FLAG_IS_FLOAT, 8, 1, 1, 64),
            data_chunk(0, &[0x3f, 0xd0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
        );
        let exact = decode_f64(&file).expect("decodes");
        let exact = exact.expect("float64 carries exact samples");
        assert_eq!(exact.len(), 1);
        assert!((exact[0] - 0.25).abs() < 1e-12);

        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, FLAG_IS_FLOAT, 4, 1, 1, 32),
            data_chunk(0, &[0x3e, 0x80, 0x00, 0x00]),
        );
        assert!(decode_f64(&file).unwrap().is_none());
    }

    #[test]
    fn format_names_cover_the_published_codes() {
        assert_eq!(format_name(FORMAT_LINEAR_PCM), "linear PCM");
        assert_eq!(format_name(FORMAT_ALAC), "Apple Lossless");
        assert_eq!(format_name(FORMAT_MP3), "MPEG Layer III");
        assert_eq!(format_name(FORMAT_MP4A), "MPEG-4 AAC");
        assert_eq!(format_name(*b"ima4"), "IMA4 ADPCM");
        assert_eq!(format_name(*b"zzzz"), "unknown");
    }

    #[test]
    fn mpeg_layer_iii_roundtrips_through_the_in_house_decoder() {
        use crate::audio_codecs::mpeg_audio;

        let rate = 44_100u32;
        let frames = 4_096usize;
        let samples: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                0.5f32 * f32::sin(2.0 * std::f32::consts::PI * 440.0 * t as f32)
            })
            .collect();
        let track = PcmTrack::new(rate, 1, samples);
        let stream = mpeg_audio::encode_mp3(&track, 128).expect("encodes MP3");
        // The whole frame stream travels as one fixed-size packet; joining the
        // packets reconstructs the stream the MPEG decoder reads.
        let file = caf(
            desc(
                f64::from(rate),
                FORMAT_MP3,
                0,
                stream.len() as u32,
                1,
                1,
                16,
            ),
            data_chunk(0, &stream),
        );
        let decoded = decode(&file).expect("MP3 CAF decodes");
        assert_eq!(decoded.sample_rate, rate);
        assert_eq!(decoded.channels, 1);
        assert!(
            decoded.samples.len() + 4_096 >= frames && decoded.samples.len() <= frames + 4_096,
            "decoded {} samples from {frames} encoded frames",
            decoded.samples.len()
        );
    }

    #[test]
    fn aac_lc_roundtrips_through_the_in_house_decoder() {
        use crate::audio_track_splitter::aac::{AacEncoder, AacPcmStream};

        let rate = 44_100u32;
        let frames = 4_096usize;
        let samples: Vec<i16> = (0..frames)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                (0.4 * (std::f64::consts::TAU * 440.0 * t).sin() * 32_767.0) as i16
            })
            .collect();
        let mut encoder = AacPcmStream::new(AacEncoder::new(rate, 1, 128));
        let mut access_units = encoder.push(&samples);
        access_units.extend(encoder.finish());
        assert!(!access_units.is_empty());
        // The AAC-LC AudioSpecificConfig: object type 2, 44.1 kHz, mono.
        let asc = [0x12u8, 0x08];
        assert_eq!(aac_lc::validate_aac_lc_config(&asc).expect("validates"), (rate, 1u16));

        let mut pakt_body = Vec::new();
        pakt_body.extend_from_slice(&(access_units.len() as i64).to_be_bytes());
        pakt_body.extend_from_slice(&(frames as i64).to_be_bytes());
        pakt_body.extend_from_slice(&0i32.to_be_bytes());
        pakt_body.extend_from_slice(&0i32.to_be_bytes());
        let mut audio = Vec::new();
        for unit in &access_units {
            pakt_body.extend_from_slice(&vlq_encode(unit.data.len() as u64));
            audio.extend_from_slice(&unit.data);
        }
        let mut file = Vec::new();
        file.extend_from_slice(&MAGIC);
        file.extend_from_slice(&CAF_VERSION.to_be_bytes());
        file.extend_from_slice(&0u16.to_be_bytes());
        // Each access unit carries one 1024-sample frame, so the description
        // declares a fixed frame count and the packet table carries sizes only.
        file.extend_from_slice(&desc(
            f64::from(rate),
            FORMAT_MP4A,
            0,
            0,
            1024,
            1,
            0,
        ));
        file.extend_from_slice(&chunk(b"kuki", &asc));
        file.extend_from_slice(&chunk(b"pakt", &pakt_body));
        file.extend_from_slice(&data_chunk(0, &audio));

        let decoded = decode(&file).expect("AAC CAF decodes");
        assert_eq!(decoded.sample_rate, rate);
        assert_eq!(decoded.channels, 1);
        assert!(decoded.samples.len() >= frames);
    }

    #[test]
    fn unsupported_format_codes_produce_a_scoped_error() {
        // No IMA4 decoder exists in the product, so the format code reports a
        // scoped error naming the code instead of failing opaquely.
        let file = caf(
            desc(44_100.0, *b"ima4", 0, 0, 1, 1, 4),
            data_chunk(0, &[0u8; 16]),
        );
        let err = decode(&file).unwrap_err();
        assert!(err.contains("unsupported"), "{err}");
        assert!(err.contains("'ima4'"), "{err}");

        // AAC without an AudioSpecificConfig cannot be decoded either.
        let file = caf(
            desc(44_100.0, FORMAT_AAC, 0, 0, 0, 1, 0),
            data_chunk(0, &[0u8; 16]),
        );
        let err = decode(&file).unwrap_err();
        assert!(err.contains("AudioSpecificConfig"), "{err}");
    }

    #[test]
    fn parallel_pcm_decode_matches_the_serial_path() {
        let samples: Vec<i16> = (0..4096i32)
            .map(|i| ((i * 3739) % 60000 - 30000) as i16)
            .collect();
        let file = caf(
            desc(44_100.0, FORMAT_LINEAR_PCM, FLAG_IS_LITTLE_ENDIAN, 2, 1, 1, 16),
            data_chunk(0, &pcm16_le(&samples)),
        );
        let serial = decode(&file).expect("the serial decode succeeds");
        for workers in [1usize, 3, 8, 64] {
            let cancel = AtomicBool::new(false);
            let track =
                decode_parallel(&file, workers, &cancel).expect("the parallel decode succeeds");
            assert_eq!(track.sample_rate, serial.sample_rate);
            assert_eq!(track.channels, serial.channels);
            assert_eq!(track.samples, serial.samples, "{workers} workers");
        }
    }

    #[test]
    fn parallel_pcm_decode_reports_cancellation() {
        let samples: Vec<i16> = (0..512i32)
            .map(|i| ((i * 977) % 60000 - 30000) as i16)
            .collect();
        let file = caf(
            desc(48_000.0, FORMAT_LINEAR_PCM, FLAG_IS_LITTLE_ENDIAN, 4, 1, 2, 16),
            data_chunk(0, &pcm16_le(&samples)),
        );
        let cancel = AtomicBool::new(true);
        let err = decode_parallel(&file, 4, &cancel).unwrap_err();
        assert!(err.contains("Cancelled"), "{err}");
    }

    #[test]
    fn parallel_decode_falls_back_to_the_serial_path_for_stream_codecs() {
        // G.711 decodes through the single-threaded codec path; the worker
        // count must not change the result.
        let file = caf(
            desc(8_000.0, FORMAT_ULAW, 0, 4, 1, 1, 8),
            data_chunk(0, &[0xff, 0x00, 0x80, 0x7f]),
        );
        let serial = decode(&file).expect("the serial decode succeeds");
        let cancel = AtomicBool::new(false);
        let track =
            decode_parallel(&file, 4, &cancel).expect("the parallel decode succeeds");
        assert_eq!(track.samples, serial.samples);
    }
}