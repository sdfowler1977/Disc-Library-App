//! SOL (`.sol`, `.aud`, `.sfx`) game audio: parsing and decoding of standalone
//! SOL files and sequential SOL audio resource containers.
//!
//! # Layout and codings
//!
//! Every constant, flag bit, header layout, and decoding table below traces to
//! the published write-ups listed under [Research references](#research-references).
//!
//! - Each record header carries a version byte at offset 0, a shift byte at
//!   offset 1, the `"SOL\0"` marker at offsets 2..6, a little-endian 16-bit
//!   sample rate at offsets 6..8, flag bits at offset 8, and a payload size at
//!   offset 9. Two layouts are documented:
//!   - Classic 13-byte `AUDHeader`: little-endian 32-bit `dwDataSize` at
//!     offsets 9..13, audio data at `bShift + 2` (at least 13), record end at
//!     `offset + bShift + 2 + dwDataSize`.
//!   - Modern 11-byte header: little-endian 16-bit size at offsets 9..11,
//!     audio data at `offset + 11`, record end at `offset + 11 + size`.
//! - A standalone file contains a single record ending at the exact file
//!   length. Because `classic_start >= 13 > 11` and `classic_size >=
//!   modern_size`, `classic_end >= modern_end + 2`, so at most one layout can
//!   match exact EOF.
//! - Sequential `.aud`/`.sfx` resource files store back-to-back SOL records
//!   where each record begins immediately at the previous record's declared
//!   end and the final record ends at exact EOF. Every record in the sequence
//!   is validated; truncated records or unexplained trailing bytes are refused
//!   with a scoped error.
//! - Flag bits (audio container reference):
//!   - `0x01` (bit 0): DPCM/ADPCM compressed payload (0 = uncompressed PCM).
//!   - `0x04` (bit 2): 16-bit audio (0 = 8-bit).
//!   - `0x08` (bit 3): signed sample coding (0 = unsigned).
//!   - `0x10` (bit 4): stereo audio (0 = mono).
//! - Uncompressed PCM honors both bit depth (`0x04`) and signedness (`0x08`):
//!   unsigned 8-bit (`pcm_u8`), signed 8-bit (`pcm_s8`), unsigned 16-bit
//!   (`pcm_u16_le` / `pcm_u16_be`), and signed 16-bit (`pcm_s16_le` /
//!   `pcm_s16_be`). A PCM payload whose byte length is not an exact multiple
//!   of its sample size and channel frame size is refused with a scoped error.
//! - Compressed DPCM selects 16-bit SOL ADPCM (`dpcm16`) when `0x04` is set,
//!   old-variant 8-bit DPCM (`dpcm8_old`) for version `0x8D`, and new-variant
//!   8-bit DPCM (`dpcm8_new`) for other versions (such as `0x0D`).
//! - The old and new 8-bit DPCM delta tables (the DPCM coding reference) are
//!   algebraically identical to the sign-magnitude `SOLTable3bit` scheme on
//!   the audio container reference: `DPCM_OLD[nib]` equals `+T3[nib]` below 8
//!   and `-T3[0xF - nib]` at 8 and above (the "old" `INDEX4`), and `DPCM_NEW`
//!   equals `-T3[nib & 7]` at 8 and above (the "new" `INDEX4`). The unit
//!   tests verify that equivalence against the reference formulation.
//! - 16-bit SOL ADPCM uses `SOLTable7bit` (128 entries) with the `0x80` sign
//!   bit and index `code & 0x7F`; stereo carries the left channel in the
//!   first byte of each pair and the right in the second, each with its own
//!   state. Stereo 8-bit DPCM carries the left channel in the higher nibble
//!   and the right in the lower one, again with two states.
//! - No public reference defines a big-endian indicator for 16-bit SOL PCM,
//!   so byte order is a runtime parameter ([`PcmEndianness`]); the
//!   little-endian reading is the documented default ("Multi-byte numbers
//!   are stored in little-endian format").
//! - Sample conversions into the repository's signed 16-bit PCM domain are
//!   exact:
//!   - Unsigned 8-bit: `(sample - 128) * 256`
//!   - Signed 8-bit: `(sample as i8) as i16 * 256`
//!   - Unsigned 16-bit: `(sample ^ 0x8000) as i16`
//!   - Signed 16-bit: direct identity
//! - The audio container reference documents a low-pass filter that averages
//!   every sample with the one two positions later, `FilteredSound[i] =
//!   (Sound[i] + Sound[i+2]) / 2`. It is offered as the optional
//!   [`apply_low_pass_filter`] step and is off by default.
//!
//! PCM payloads decode in frame-aligned chunks across worker threads through
//! the repository's own [`ConversionSchedule`], starting only as many workers
//! as there are frame tasks without capping the caller's configured worker
//! count. DPCM payloads are a stateful recurrence and decode on the calling
//! thread with cancellation checks. Nothing outside this crate is required.
//!
//! # Research references
//!
//! - Audio container write-up — <https://wiki.multimedia.cx/index.php/Sierra_Audio>
//! - DPCM coding write-up — <https://wiki.multimedia.cx/index.php/Sierra_DPCM>
//! - AUD/SFX resource layout write-up — <https://www.wiki.sierrahelp.com/index.php/AUD>
//! - Sequential SOL collection notes — <https://old-file-viewer.bobpritchett.com/docs/sierra-audio-format/>

use crate::media_pipeline::compute::ConversionSchedule;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

type R<T> = Result<T, String>;

/// The operation name the SOL import is wired under.
pub const OPERATION: &str = "sol_audio_import";

/// Byte order for 16-bit SOL PCM.
///
/// The format references store multi-byte numbers little-endian and define
/// no big-endian marker, so the reading is a caller choice; the default is
/// the documented little-endian one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PcmEndianness {
    #[default]
    LittleEndian,
    BigEndian,
}

impl PcmEndianness {
    /// The stable name this reading reports in results and settings.
    pub fn label(self) -> &'static str {
        match self {
            Self::LittleEndian => "little_endian",
            Self::BigEndian => "big_endian",
        }
    }

    /// Parse a setting or CLI value.
    pub fn from_option(value: &str) -> R<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "little_endian" | "little" | "le" => Ok(Self::LittleEndian),
            "big_endian" | "big" | "be" => Ok(Self::BigEndian),
            other => Err(format!(
                "Unknown pcm_endianness {other:?}; supported values: little_endian, big_endian"
            )),
        }
    }
}

/// The coding a SOL payload uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolEncoding {
    /// Unsigned 8-bit PCM (`flags & 0x04 == 0`, `flags & 0x08 == 0`).
    PcmU8,
    /// Signed 8-bit PCM (`flags & 0x04 == 0`, `flags & 0x08 != 0`).
    PcmS8,
    /// Unsigned 16-bit little-endian PCM (`flags & 0x04 != 0`, `flags & 0x08 == 0`).
    PcmU16Le,
    /// Unsigned 16-bit big-endian PCM (`flags & 0x04 != 0`, `flags & 0x08 == 0`).
    PcmU16Be,
    /// Signed 16-bit little-endian PCM (`flags & 0x04 != 0`, `flags & 0x08 != 0`).
    PcmS16Le,
    /// Signed 16-bit big-endian PCM (`flags & 0x04 != 0`, `flags & 0x08 != 0`).
    PcmS16Be,
    /// Old-variant 8-bit DPCM (the DPCM reference, "Old DPCM").
    Dpcm8Old,
    /// New-variant 8-bit DPCM (the DPCM reference, "New DPCM").
    Dpcm8New,
    /// 16-bit SOL ADPCM (the audio container reference, `SOLTable7bit`).
    Dpcm16,
}

impl SolEncoding {
    /// The stable name this coding reports in results.
    pub fn label(self) -> &'static str {
        match self {
            Self::PcmU8 => "pcm_u8",
            Self::PcmS8 => "pcm_s8",
            Self::PcmU16Le => "pcm_u16_le",
            Self::PcmU16Be => "pcm_u16_be",
            Self::PcmS16Le => "pcm_s16_le",
            Self::PcmS16Be => "pcm_s16_be",
            Self::Dpcm8Old => "dpcm8_old",
            Self::Dpcm8New => "dpcm8_new",
            Self::Dpcm16 => "dpcm16",
        }
    }

    /// True for the plain PCM codings, which decode chunk-parallel.
    pub fn is_pcm(self) -> bool {
        matches!(
            self,
            Self::PcmU8
                | Self::PcmS8
                | Self::PcmU16Le
                | Self::PcmU16Be
                | Self::PcmS16Le
                | Self::PcmS16Be
        )
    }

    /// True for the compressed codings, which decode as one recurrence.
    pub fn is_dpcm(self) -> bool {
        !self.is_pcm()
    }

    /// Bytes one PCM sample occupies; zero for the DPCM codings.
    fn pcm_sample_bytes(self) -> usize {
        match self {
            Self::PcmU8 | Self::PcmS8 => 1,
            Self::PcmU16Le | Self::PcmU16Be | Self::PcmS16Le | Self::PcmS16Be => 2,
            _ => 0,
        }
    }
}

/// Which of the two documented header layouts a record uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolHeaderVersion {
    /// 13-byte classic `AUDHeader`: 32-bit size at 9, data at `bShift + 2`.
    Classic,
    /// 11-byte modern SOL header: 16-bit size at 9, data at 11.
    Modern,
}

impl SolHeaderVersion {
    /// The stable name this layout reports in results.
    pub fn label(self) -> &'static str {
        match self {
            Self::Classic => "classic",
            Self::Modern => "modern",
        }
    }
}

/// A parsed SOL header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolHeader {
    /// The version byte at offset 0 (`0x8D` for the classic era, `0x0D` for
    /// the later one).
    pub version: u8,
    /// Which header layout the consistency check selected.
    pub header_version: SolHeaderVersion,
    /// The flag byte at offset 8.
    pub flags: u8,
    /// The little-endian sample rate at offsets 6..8.
    pub sample_rate: u32,
    /// Channel count from the stereo flag.
    pub channels: u16,
    /// Absolute byte offset in the file where the payload starts.
    pub data_start: u64,
    /// Declared payload length in bytes.
    pub data_size: u64,
    /// The coding the version byte and flags select.
    pub encoding: SolEncoding,
}

impl SolHeader {
    /// Complete frames the payload holds under its encoding.
    pub fn frames(&self) -> u64 {
        let channels = u64::from(self.channels.max(1));
        match self.encoding {
            SolEncoding::PcmU8 | SolEncoding::PcmS8 => self.data_size / channels,
            SolEncoding::PcmU16Le
            | SolEncoding::PcmU16Be
            | SolEncoding::PcmS16Le
            | SolEncoding::PcmS16Be => self.data_size / (2 * channels),
            SolEncoding::Dpcm8Old | SolEncoding::Dpcm8New => {
                if self.channels == 2 {
                    self.data_size
                } else {
                    self.data_size * 2
                }
            }
            SolEncoding::Dpcm16 => {
                if self.channels == 2 {
                    self.data_size / 2
                } else {
                    self.data_size
                }
            }
        }
    }

    /// Exact number of interleaved `i16` samples the decoder allocates for
    /// this payload.
    pub fn decoded_sample_count(&self) -> u64 {
        match self.encoding {
            SolEncoding::PcmU8 | SolEncoding::PcmS8 => self.data_size,
            SolEncoding::PcmU16Le
            | SolEncoding::PcmU16Be
            | SolEncoding::PcmS16Le
            | SolEncoding::PcmS16Be => self.data_size / 2,
            SolEncoding::Dpcm8Old | SolEncoding::Dpcm8New => self.data_size.saturating_mul(2),
            SolEncoding::Dpcm16 => {
                if self.channels == 2 {
                    self.data_size & !1
                } else {
                    self.data_size
                }
            }
        }
    }

    /// Exact byte size of the decoded `Vec<i16>` sample buffer.
    pub fn decoded_i16_bytes(&self) -> u64 {
        self.decoded_sample_count()
            .saturating_mul(std::mem::size_of::<i16>() as u64)
    }

    /// Playback duration of the declared payload in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        if self.sample_rate == 0 {
            0
        } else {
            self.frames() * 1000 / u64::from(self.sample_rate)
        }
    }
}

/// One validated SOL record inside a standalone file or sequential `.aud`/`.sfx`
/// resource container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolRecord {
    /// Zero-based sequential record index within the container.
    pub index: usize,
    /// Absolute byte offset where this record's header begins.
    pub offset: u64,
    /// Parsed record header (`data_start` is an absolute byte offset).
    pub header: SolHeader,
}

/// Parsed layout of a standalone SOL file or sequential `.aud`/`.sfx`
/// resource container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolContainer {
    /// Validated sequential records covering the file from offset 0 to EOF.
    pub records: Vec<SolRecord>,
}

impl SolContainer {
    /// Total playback duration across all sequential records in milliseconds.
    pub fn total_duration_ms(&self) -> u64 {
        self.records
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.header.duration_ms()))
    }

    /// Select a record by zero-based index, returning a scoped error if out of range.
    pub fn record(&self, index: usize) -> R<&SolRecord> {
        self.records.get(index).ok_or_else(|| {
            format!(
                "SOL record_index {index} is out of range (file contains {} record(s))",
                self.records.len()
            )
        })
    }
}

/// Quick magic check used by the container and stream detectors.
///
/// Requires the `"SOL\0"` marker at offsets 2..6 plus one of the two
/// documented version bytes (`0x0D` or `0x8D`), so unrelated binaries
/// (including non-SOL `.aud` or `.sfx` files) cannot pose as SOL.
pub fn is_sol_head(head: &[u8]) -> bool {
    head.len() >= 6 && &head[2..6] == b"SOL\0" && matches!(head[0], 0x0D | 0x8D)
}

/// Container `bFlags` bit 0 (`0x01`): DPCM/ADPCM compressed payload.
const FLAG_DPCM: u8 = 0x01;
/// Container `bFlags` bit 2 (`0x04`): 16-bit audio (0 = 8-bit).
const FLAG_16BIT: u8 = 0x04;
/// Container `bFlags` bit 3 (`0x08`): signed audio (0 = unsigned).
const FLAG_SIGNED: u8 = 0x08;
/// Container `bFlags` bit 4 (`0x10`): stereo audio (0 = mono).
const FLAG_STEREO: u8 = 0x10;

/// Reject any PCM payload that carries an incomplete trailing sample or stereo frame.
fn validate_pcm_alignment(header: &SolHeader, record_index: Option<usize>) -> R<()> {
    if !header.encoding.is_pcm() {
        return Ok(());
    }
    let sample_bytes = header.encoding.pcm_sample_bytes() as u64;
    let channels = u64::from(header.channels.max(1));
    let frame_bytes = sample_bytes.saturating_mul(channels);
    let prefix = match record_index {
        Some(idx) if idx > 0 => format!("SOL record {idx}: "),
        _ => String::new(),
    };
    if header.data_size % sample_bytes != 0 {
        return Err(format!(
            "{prefix}Incomplete trailing PCM sample: payload declares {} byte(s), which is not a multiple of {} bytes per sample for {}",
            header.data_size,
            sample_bytes,
            header.encoding.label()
        ));
    }
    if header.data_size % frame_bytes != 0 {
        return Err(format!(
            "{prefix}Incomplete trailing PCM frame: payload declares {} byte(s), which is not a multiple of {} bytes per {}-channel frame for {}",
            header.data_size,
            frame_bytes,
            channels,
            header.encoding.label()
        ));
    }
    Ok(())
}

/// Parse and validate a single standalone SOL header from the head of a file.
///
/// `file_len` is the whole file size; it drives the exact classic-versus-modern
/// consistency check (`dwDataSize + bShift + 2` for classic, `11 + size` for
/// modern, per the audio container reference). `endianness` selects the 16-bit
/// PCM reading for files whose flags carry no byte-order marker.
pub fn probe(head: &[u8], file_len: u64, endianness: PcmEndianness) -> R<SolHeader> {
    parse_record_at(0, 0, head, file_len, endianness, |_| Ok(false))
}

/// Parse and validate a standalone SOL file or sequential `.aud`/`.sfx`
/// resource collection from an in-memory buffer.
pub fn probe_container(bytes: &[u8], endianness: PcmEndianness) -> R<SolContainer> {
    let file_len = bytes.len() as u64;
    let mut records = Vec::new();
    let mut offset = 0u64;
    let mut index = 0usize;
    loop {
        let start = usize::try_from(offset)
            .map_err(|_| "SOL record offset overflows this address space".to_string())?;
        let slice = bytes
            .get(start..)
            .ok_or_else(|| format!("SOL record {index} offset {offset} exceeds buffer length"))?;
        let head = &slice[..slice.len().min(13)];
        let header = parse_record_at(index, offset, head, file_len, endianness, |next_pos| {
            Ok(has_sol_marker_in_slice(bytes, next_pos))
        })?;
        let end = header
            .data_start
            .checked_add(header.data_size)
            .ok_or_else(|| "SOL payload end offset overflows".to_string())?;
        records.push(SolRecord {
            index,
            offset,
            header,
        });
        if end == file_len {
            break;
        }
        offset = end;
        index += 1;
    }
    Ok(SolContainer { records })
}

/// Parse and validate a standalone SOL file or sequential `.aud`/`.sfx`
/// resource collection from disk by seeking header-to-header without loading
/// payload bytes into memory.
pub fn probe_container_file(path: &Path, endianness: PcmEndianness) -> R<SolContainer> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?
        .len();
    probe_container_reader(&mut file, file_len, endianness)
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn probe_container_reader<S: Read + Seek>(
    reader: &mut S,
    file_len: u64,
    endianness: PcmEndianness,
) -> R<SolContainer> {
    let mut records = Vec::new();
    let mut offset = 0u64;
    let mut index = 0usize;
    loop {
        let mut head = [0u8; 13];
        let filled = read_at(reader, offset, &mut head)?;
        let header = parse_record_at(
            index,
            offset,
            &head[..filled],
            file_len,
            endianness,
            |next_pos| has_sol_marker_in_reader(reader, file_len, next_pos),
        )?;
        let end = header
            .data_start
            .checked_add(header.data_size)
            .ok_or_else(|| "SOL payload end offset overflows".to_string())?;
        records.push(SolRecord {
            index,
            offset,
            header,
        });
        if end == file_len {
            break;
        }
        offset = end;
        index += 1;
    }
    Ok(SolContainer { records })
}

fn read_at<S: Read + Seek>(reader: &mut S, offset: u64, buf: &mut [u8]) -> R<usize> {
    reader
        .seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Cannot seek to offset {offset}: {e}"))?;
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(format!("Cannot read at offset {offset}: {e}")),
        }
    }
    Ok(filled)
}

fn has_sol_marker_in_slice(bytes: &[u8], pos: u64) -> bool {
    let Ok(start) = usize::try_from(pos) else {
        return false;
    };
    // Any valid subsequent SOL record carries at least an 11-byte modern header.
    bytes
        .get(start..start.saturating_add(11))
        .is_some_and(|next| &next[2..6] == b"SOL\0")
}

fn has_sol_marker_in_reader<S: Read + Seek>(reader: &mut S, file_len: u64, pos: u64) -> R<bool> {
    if pos.saturating_add(11) > file_len {
        return Ok(false);
    }
    let mut probe_buf = [0u8; 6];
    let n = read_at(reader, pos, &mut probe_buf)?;
    Ok(n == 6 && &probe_buf[2..6] == b"SOL\0")
}

/// The header reading the layout consistency check selects for one record.
struct Layout {
    header_version: SolHeaderVersion,
    data_start: u64,
    data_size: u64,
}

fn parse_record_at<F>(
    index: usize,
    offset: u64,
    head: &[u8],
    file_len: u64,
    endianness: PcmEndianness,
    mut has_next_sol: F,
) -> R<SolHeader>
where
    F: FnMut(u64) -> R<bool>,
{
    let loc = if index == 0 {
        String::new()
    } else {
        format!(" (record {index} at offset {offset})")
    };
    if head.len() < 11 {
        return Err(format!("SOL file is too short to carry a header{loc}"));
    }
    if &head[2..6] != b"SOL\0" {
        return Err(format!(
            "Not a SOL audio file: the SOL\\0 marker is missing at offset {}",
            offset + 2
        ));
    }
    let version = head[0];
    let sample_rate = u16::from_le_bytes([head[6], head[7]]) as u32;
    let flags = head[8];
    if sample_rate == 0 {
        return Err(format!("SOL header declares a zero sample rate{loc}"));
    }
    let channels = if flags & FLAG_STEREO != 0 { 2 } else { 1 };
    let layout = select_layout_at(index, offset, head, file_len, &mut has_next_sol)?;
    let header = SolHeader {
        version,
        header_version: layout.header_version,
        flags,
        sample_rate,
        channels,
        data_start: layout.data_start,
        data_size: layout.data_size,
        encoding: encoding_for(version, flags, endianness),
    };
    validate_pcm_alignment(&header, Some(index))?;
    Ok(header)
}

/// Pick the documented header layout for a record starting at `offset` within
/// a file of `file_len` bytes.
///
/// Per the audio container and AUD/SFX references:
/// - Classic 13-byte `AUDHeader`: 32-bit LE `dwDataSize` at offsets 9..13,
///   audio payload at `offset + bShift + 2` (with `bShift >= 11`, so payload
///   starts at or past byte 13), record end at `offset + bShift + 2 + dwDataSize`.
/// - Modern 11-byte header: 16-bit LE size at offsets 9..11, audio payload at
///   `offset + 11`, record end at `offset + 11 + size`.
///
/// Exact end-of-file matches are checked first (mutually exclusive because
/// `classic_end >= modern_end + 2`). If the record ends before `file_len`,
/// classic and then modern boundaries are accepted only when the exact record
/// end begins another valid `SOL\0` record header; the container walker then
/// validates every subsequent record all the way to `file_len`.
fn select_layout_at<F>(
    index: usize,
    offset: u64,
    head: &[u8],
    file_len: u64,
    has_next_sol: &mut F,
) -> R<Layout>
where
    F: FnMut(u64) -> R<bool>,
{
    let shift = head[1] as u64;
    let modern_size = u16::from_le_bytes([head[9], head[10]]) as u64;
    let modern_start = offset
        .checked_add(11)
        .ok_or_else(|| "SOL modern payload offset overflows".to_string())?;
    let modern_end = modern_start
        .checked_add(modern_size)
        .ok_or_else(|| "SOL modern payload end overflows".to_string())?;

    let classic_size = if head.len() >= 13 {
        u32::from_le_bytes([head[9], head[10], head[11], head[12]]) as u64
    } else {
        0
    };
    let classic_rel_start = shift + 2;
    let classic_valid_header = head.len() >= 13 && classic_rel_start >= 13;
    let classic_start = offset
        .checked_add(classic_rel_start)
        .ok_or_else(|| "SOL classic payload offset overflows".to_string())?;
    let classic_end = classic_start
        .checked_add(classic_size)
        .ok_or_else(|| "SOL classic payload end overflows".to_string())?;

    // 1. Exact EOF matches (standalone file or final record of a collection).
    if classic_valid_header && classic_end == file_len {
        return Ok(Layout {
            header_version: SolHeaderVersion::Classic,
            data_start: classic_start,
            data_size: classic_size,
        });
    }
    if modern_end == file_len {
        return Ok(Layout {
            header_version: SolHeaderVersion::Modern,
            data_start: modern_start,
            data_size: modern_size,
        });
    }

    // 2. Sequential collection interior records (next record starts right at end).
    if classic_valid_header && classic_end < file_len && has_next_sol(classic_end)? {
        return Ok(Layout {
            header_version: SolHeaderVersion::Classic,
            data_start: classic_start,
            data_size: classic_size,
        });
    }
    if modern_end < file_len && has_next_sol(modern_end)? {
        return Ok(Layout {
            header_version: SolHeaderVersion::Modern,
            data_start: modern_start,
            data_size: modern_size,
        });
    }

    let loc = if index == 0 {
        String::new()
    } else {
        format!(" (record {index} at offset {offset})")
    };
    let classic_short = classic_valid_header && file_len < classic_end;
    let modern_short = file_len < modern_end;
    if head.len() >= 13 {
        if modern_short && (!classic_valid_header || classic_short) {
            return Err(format!(
                "Truncated SOL file{loc}: the header declares {classic_size} payload bytes at offset {classic_start} (classic layout) or {modern_size} bytes at offset {modern_start} (modern layout), but the file is only {file_len} bytes"
            ));
        }
        if classic_short && index > 0 {
            return Err(format!(
                "Truncated SOL file{loc}: the header declares {classic_size} payload bytes at offset {classic_start} (classic layout), but the file is only {file_len} bytes"
            ));
        }
        return Err(format!(
            "Invalid SOL file length{loc}: expected {classic_end} bytes (classic layout: {classic_size} payload bytes at offset {classic_start}) or {modern_end} bytes (modern layout: {modern_size} bytes at offset {modern_start}), but the file is {file_len} bytes"
        ));
    }
    if modern_short {
        return Err(format!(
            "Truncated SOL file{loc}: the header declares {modern_size} payload bytes at offset {modern_start}, but the file is only {file_len} bytes"
        ));
    }
    Err(format!(
        "Invalid SOL file length{loc}: expected {modern_end} bytes (modern layout: {modern_size} payload bytes at offset {modern_start}), but the file is {file_len} bytes"
    ))
}

/// Read and validate a standalone SOL file or sequential `.aud`/`.sfx`
/// container from disk, returning the first record's header.
pub fn probe_file(path: &Path, endianness: PcmEndianness) -> R<SolHeader> {
    let container = probe_container_file(path, endianness)?;
    Ok(container.records[0].header)
}

/// Route the version byte and flags to the documented coding (audio container
/// and DPCM coding references).
///
/// - Bit 0 (`0x01`): DPCM/ADPCM compressed payload.
/// - Bit 2 (`0x04`): 16-bit audio (0 = 8-bit).
/// - Bit 3 (`0x08`): signed PCM (0 = unsigned PCM).
/// - Version `0x8D` selects the old 8-bit DPCM delta table; other versions
///   (such as `0x0D`) select the new 8-bit DPCM delta table.
fn encoding_for(version: u8, flags: u8, endianness: PcmEndianness) -> SolEncoding {
    let is_16bit = flags & FLAG_16BIT != 0;
    let is_signed = flags & FLAG_SIGNED != 0;
    if flags & FLAG_DPCM != 0 {
        return if is_16bit {
            SolEncoding::Dpcm16
        } else if version == 0x8D {
            SolEncoding::Dpcm8Old
        } else {
            SolEncoding::Dpcm8New
        };
    }
    match (is_16bit, is_signed) {
        (false, false) => SolEncoding::PcmU8,
        (false, true) => SolEncoding::PcmS8,
        (true, true) => match endianness {
            PcmEndianness::LittleEndian => SolEncoding::PcmS16Le,
            PcmEndianness::BigEndian => SolEncoding::PcmS16Be,
        },
        (true, false) => match endianness {
            PcmEndianness::LittleEndian => SolEncoding::PcmU16Le,
            PcmEndianness::BigEndian => SolEncoding::PcmU16Be,
        },
    }
}

/// Old-variant 8-bit DPCM delta table (the DPCM reference, "Old DPCM").
const DPCM_OLD: [i16; 16] = [0, 1, 2, 3, 6, 10, 15, 21, -21, -15, -10, -6, -3, -2, -1, 0];

/// New-variant 8-bit DPCM delta table (the DPCM reference, "New DPCM"): the
/// second half of the old table reversed.
const DPCM_NEW: [i16; 16] = [0, 1, 2, 3, 6, 10, 15, 21, 0, -1, -2, -3, -6, -10, -15, -21];

/// `SOLTable7bit` from the audio container reference, 128 entries.
const SOL_T7: [i32; 128] = [
    0x0, 0x8, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0,
    0xF0, 0x100, 0x110, 0x120, 0x130, 0x140, 0x150, 0x160, 0x170, 0x180, 0x190, 0x1A0, 0x1B0,
    0x1C0, 0x1D0, 0x1E0, 0x1F0, 0x200, 0x208, 0x210, 0x218, 0x220, 0x228, 0x230, 0x238, 0x240,
    0x248, 0x250, 0x258, 0x260, 0x268, 0x270, 0x278, 0x280, 0x288, 0x290, 0x298, 0x2A0, 0x2A8,
    0x2B0, 0x2B8, 0x2C0, 0x2C8, 0x2D0, 0x2D8, 0x2E0, 0x2E8, 0x2F0, 0x2F8, 0x300, 0x308, 0x310,
    0x318, 0x320, 0x328, 0x330, 0x338, 0x340, 0x348, 0x350, 0x358, 0x360, 0x368, 0x370, 0x378,
    0x380, 0x388, 0x390, 0x398, 0x3A0, 0x3A8, 0x3B0, 0x3B8, 0x3C0, 0x3C8, 0x3D0, 0x3D8, 0x3E0,
    0x3E8, 0x3F0, 0x3F8, 0x400, 0x440, 0x480, 0x4C0, 0x500, 0x540, 0x580, 0x5C0, 0x600, 0x640,
    0x680, 0x6C0, 0x700, 0x740, 0x780, 0x7C0, 0x800, 0x900, 0xA00, 0xB00, 0xC00, 0xD00, 0xE00,
    0xF00, 0x1000, 0x1400, 0x1800, 0x1C00, 0x2000, 0x3000, 0x4000,
];

/// A decoded SOL track: the parsed header plus its PCM samples.
#[derive(Clone, Debug)]
pub struct SolTrack {
    /// The header the payload was parsed with.
    pub header: SolHeader,
    /// Interleaved signed 16-bit samples in the repository's PCM domain.
    pub samples: Vec<i16>,
    /// Measured number of worker threads that executed the decode.
    pub workers_used: usize,
}

impl SolTrack {
    pub fn sample_rate(&self) -> u32 {
        self.header.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.header.channels
    }

    /// Complete frames the decoded samples hold.
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.header.channels.max(1))
    }
}

/// Peak live system-memory bytes held when decoding a single SOL record from
/// an in-memory buffer of `raw_bytes` bytes with the given `header` and
/// `workers`.
///
/// Serial decoding (DPCM or single-worker PCM) holds the raw buffer plus the
/// decoded `Vec<i16>`. Parallel PCM decoding (`tasks > 1`) additionally holds
/// per-task chunk buffers while assembling the contiguous output `Vec<i16>`.
pub fn decode_peak_bytes(header: &SolHeader, raw_bytes: u64, workers: usize) -> u64 {
    let i16_bytes = header.decoded_i16_bytes();
    let effective_workers = resolve_worker_count(workers);
    let tasks = header.frames().min(effective_workers as u64).max(1);
    if header.encoding.is_pcm() && tasks > 1 && header.data_size > 0 {
        let chunk_headers = tasks.saturating_mul(std::mem::size_of::<Vec<i16>>() as u64);
        raw_bytes
            .saturating_add(i16_bytes.saturating_mul(2))
            .saturating_add(chunk_headers)
    } else {
        raw_bytes.saturating_add(i16_bytes)
    }
}

/// Peak live system-memory bytes held during `decode_record_file` for one
/// record (only that record's `header.data_size` payload bytes are read from
/// disk, never the surrounding records of a multi-record `.aud`/`.sfx` file).
pub fn decode_record_peak_bytes(header: &SolHeader, workers: usize) -> u64 {
    decode_peak_bytes(header, header.data_size, workers)
}

fn resolve_worker_count(workers: usize) -> usize {
    if workers > 0 {
        workers
    } else if let Some(schedule) = ConversionSchedule::current() {
        schedule.workers.max(1)
    } else {
        crate::memory_budget::shared_system_policy()
            .runtime_limits()
            .cpu_cores
            .max(1)
    }
}

fn resolve_io_bytes(io_bytes: usize) -> usize {
    if io_bytes > 0 {
        io_bytes
    } else if let Some(schedule) = ConversionSchedule::current() {
        schedule.io_bytes.max(1)
    } else {
        crate::memory_budget::shared_system_policy()
            .runtime_limits()
            .io_chunk_bytes
            .max(1)
    }
}

/// Exact number of frame-aligned parallel tasks for a PCM payload.
/// Never starts more tasks than available frames and never caps the caller's
/// worker count.
fn pcm_task_count(total_frames: usize, workers: usize) -> usize {
    total_frames.min(workers.max(1)).max(1)
}

/// Parse and decode record 0 of an already-read SOL or sequential `.aud`/`.sfx`
/// buffer using the default multicore schedule for PCM payloads (DPCM decodes
/// sequentially on the calling thread).
pub fn decode_bytes(bytes: &[u8], endianness: PcmEndianness) -> R<SolTrack> {
    decode_record_bytes_with_workers(bytes, 0, endianness, 0, 0, None)
}

/// Parse and decode record 0 of an already-read SOL or sequential `.aud`/`.sfx`
/// buffer, honoring an explicit `workers` count (`0` selects the active
/// conversion schedule or all available host CPU cores).
pub fn decode_bytes_with_workers(
    bytes: &[u8],
    endianness: PcmEndianness,
    workers: usize,
    io_bytes: usize,
    cancel: Option<&AtomicBool>,
) -> R<SolTrack> {
    decode_record_bytes_with_workers(bytes, 0, endianness, workers, io_bytes, cancel)
}

/// Parse and decode a specific zero-based `record_index` from an already-read
/// SOL or sequential `.aud`/`.sfx` buffer, honoring an explicit `workers`
/// count (`0` selects the active conversion schedule or all available host CPU
/// cores). Only as many worker threads as there are PCM frame tasks are
/// started, without capping the caller's worker setting.
pub fn decode_record_bytes_with_workers(
    bytes: &[u8],
    record_index: usize,
    endianness: PcmEndianness,
    workers: usize,
    io_bytes: usize,
    cancel: Option<&AtomicBool>,
) -> R<SolTrack> {
    if let Some(cancel) = cancel {
        if cancel.load(Ordering::Acquire) {
            return Err("SOL import cancelled".into());
        }
    }
    let container = probe_container(bytes, endianness)?;
    let header = container.record(record_index)?.header;
    let data = payload(&header, bytes)?;
    decode_validated_payload(header, data, workers, io_bytes, cancel)
}

/// Parse and decode record 0 of an already-read SOL or sequential `.aud`/`.sfx`
/// buffer on a caller-supplied [`ConversionSchedule`], recording worker
/// participation on that schedule.
pub fn decode_bytes_with_schedule(
    bytes: &[u8],
    endianness: PcmEndianness,
    schedule: &ConversionSchedule,
    cancel: Option<&AtomicBool>,
) -> R<SolTrack> {
    decode_record_bytes_with_schedule(bytes, 0, endianness, schedule, cancel)
}

/// Parse and decode a specific zero-based `record_index` from an already-read
/// SOL or sequential `.aud`/`.sfx` buffer on a caller-supplied
/// [`ConversionSchedule`], recording worker participation on that schedule.
pub fn decode_record_bytes_with_schedule(
    bytes: &[u8],
    record_index: usize,
    endianness: PcmEndianness,
    schedule: &ConversionSchedule,
    cancel: Option<&AtomicBool>,
) -> R<SolTrack> {
    if let Some(cancel) = cancel {
        if cancel.load(Ordering::Acquire) {
            return Err("SOL import cancelled".into());
        }
    }
    let container = probe_container(bytes, endianness)?;
    let header = container.record(record_index)?.header;
    let data = payload(&header, bytes)?;
    let (samples, workers_used) =
        if header.encoding.is_pcm() && schedule.workers > 1 && !data.is_empty() {
            decode_pcm_parallel_with_schedule(&header, data, schedule, cancel)?
        } else {
            let decoded = decode_payload(&header, data, cancel);
            schedule.record_participants(1);
            (decoded, 1)
        };
    if let Some(cancel) = cancel {
        if cancel.load(Ordering::Acquire) {
            return Err("SOL import cancelled".into());
        }
    }
    Ok(SolTrack {
        header,
        samples,
        workers_used,
    })
}

/// Read, parse, and decode record 0 of a SOL or sequential `.aud`/`.sfx` file
/// from disk.
pub fn decode_file(
    path: &Path,
    endianness: PcmEndianness,
    workers: usize,
    io_bytes: usize,
    cancel: &AtomicBool,
) -> R<SolTrack> {
    decode_record_file(path, 0, endianness, workers, io_bytes, cancel)
}

/// Read, parse, and decode a specific zero-based `record_index` from a
/// standalone SOL file or sequential `.aud`/`.sfx` container on disk.
///
/// Validates all sequential headers first, then seeks directly to the selected
/// record's payload so surrounding records are never loaded into memory.
/// PCM payloads decode in frame-aligned chunks across up to `workers` threads
/// bounded to the frame count; DPCM payloads decode as one cancellation-aware
/// recurrence on the calling thread.
pub fn decode_record_file(
    path: &Path,
    record_index: usize,
    endianness: PcmEndianness,
    workers: usize,
    io_bytes: usize,
    cancel: &AtomicBool,
) -> R<SolTrack> {
    if cancel.load(Ordering::Acquire) {
        return Err("SOL import cancelled".into());
    }
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?
        .len();
    let container = probe_container_reader(&mut file, file_len, endianness)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let header = container
        .record(record_index)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .header;
    if cancel.load(Ordering::Acquire) {
        return Err("SOL import cancelled".into());
    }
    let size = usize::try_from(header.data_size).map_err(|_| {
        format!(
            "{}: SOL payload is too large for this address space",
            path.display()
        )
    })?;
    file.seek(SeekFrom::Start(header.data_start))
        .map_err(|e| format!("Cannot seek {}: {e}", path.display()))?;
    let mut data = vec![0u8; size];
    file.read_exact(&mut data)
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    decode_validated_payload(header, &data, workers, io_bytes, Some(cancel)).map_err(|e| {
        if e == "SOL import cancelled" {
            e
        } else {
            format!("{}: {e}", path.display())
        }
    })
}

fn decode_validated_payload(
    header: SolHeader,
    data: &[u8],
    workers: usize,
    io_bytes: usize,
    cancel: Option<&AtomicBool>,
) -> R<SolTrack> {
    let (samples, workers_used) = if header.encoding.is_pcm() && !data.is_empty() {
        let frame = pcm_frame_bytes(&header);
        let total_frames = data.len() / frame;
        if workers == 0 {
            if let Some(schedule) = ConversionSchedule::current() {
                if schedule.workers > 1 {
                    decode_pcm_parallel_with_schedule(&header, data, &schedule, cancel)?
                } else {
                    let decoded = decode_payload(&header, data, cancel);
                    schedule.record_participants(1);
                    (decoded, 1)
                }
            } else {
                let effective_workers = resolve_worker_count(0);
                let tasks = pcm_task_count(total_frames, effective_workers);
                if tasks > 1 {
                    let schedule = ConversionSchedule::new(tasks, resolve_io_bytes(io_bytes));
                    decode_pcm_parallel_with_schedule(&header, data, &schedule, cancel)?
                } else {
                    (decode_payload(&header, data, cancel), 1)
                }
            }
        } else {
            let tasks = pcm_task_count(total_frames, workers);
            if tasks > 1 {
                let schedule = ConversionSchedule::new(tasks, resolve_io_bytes(io_bytes));
                decode_pcm_parallel_with_schedule(&header, data, &schedule, cancel)?
            } else {
                (decode_payload(&header, data, cancel), 1)
            }
        }
    } else {
        (decode_payload(&header, data, cancel), 1)
    };
    if let Some(cancel) = cancel {
        if cancel.load(Ordering::Acquire) {
            return Err("SOL import cancelled".into());
        }
    }
    Ok(SolTrack {
        header,
        samples,
        workers_used,
    })
}

/// Apply the documented low-pass filter to decoded samples.
///
/// The reference averages every sample with the one two positions later,
/// `FilteredSound[i] = (Sound[i] + Sound[i+2]) / 2`, and leaves the last two
/// output positions undefined. Those two samples pass through unchanged
/// here, so the filtered track keeps the length of the decoded one. The
/// average of two samples always fits the 16-bit domain, so no clipping is
/// needed.
pub fn apply_low_pass_filter(samples: &mut [i16]) {
    if samples.len() < 3 {
        return;
    }
    let last = samples.len() - 2;
    for index in 0..last {
        let sum = i32::from(samples[index]) + i32::from(samples[index + 2]);
        samples[index] = (sum / 2) as i16;
    }
}

/// The declared payload slice, bounds-checked against the buffer.
fn payload<'a>(header: &SolHeader, bytes: &'a [u8]) -> R<&'a [u8]> {
    let start = usize::try_from(header.data_start)
        .map_err(|_| "SOL payload start offset is too large for this address space".to_string())?;
    let size = usize::try_from(header.data_size)
        .map_err(|_| "SOL payload is too large for this address space".to_string())?;
    let end = start
        .checked_add(size)
        .ok_or_else(|| "SOL payload offset overflows".to_string())?;
    bytes
        .get(start..end)
        .ok_or_else(|| "Truncated SOL payload".to_string())
}

fn pcm_frame_bytes(header: &SolHeader) -> usize {
    let channels = usize::from(header.channels.max(1));
    header
        .encoding
        .pcm_sample_bytes()
        .saturating_mul(channels)
        .max(1)
}

/// Decode one whole payload according to the header's coding.
fn decode_payload(header: &SolHeader, data: &[u8], cancel: Option<&AtomicBool>) -> Vec<i16> {
    match header.encoding {
        SolEncoding::PcmU8
        | SolEncoding::PcmS8
        | SolEncoding::PcmU16Le
        | SolEncoding::PcmU16Be
        | SolEncoding::PcmS16Le
        | SolEncoding::PcmS16Be => decode_pcm(&header.encoding, data),
        SolEncoding::Dpcm8Old => dpcm8(data, &DPCM_OLD, header.channels == 2, cancel),
        SolEncoding::Dpcm8New => dpcm8(data, &DPCM_NEW, header.channels == 2, cancel),
        SolEncoding::Dpcm16 => dpcm16(data, header.channels == 2, cancel),
    }
}

/// Stateless PCM decode of one frame-aligned slice.
fn decode_pcm(encoding: &SolEncoding, data: &[u8]) -> Vec<i16> {
    match encoding {
        SolEncoding::PcmU8 => data
            .iter()
            .map(|&b| ((i32::from(b) - 128) * 256) as i16)
            .collect(),
        SolEncoding::PcmS8 => data.iter().map(|&b| i16::from(b as i8) * 256).collect(),
        SolEncoding::PcmU16Le => data
            .chunks_exact(2)
            .map(|c| (u16::from_le_bytes([c[0], c[1]]) ^ 0x8000) as i16)
            .collect(),
        SolEncoding::PcmU16Be => data
            .chunks_exact(2)
            .map(|c| (u16::from_be_bytes([c[0], c[1]]) ^ 0x8000) as i16)
            .collect(),
        SolEncoding::PcmS16Le => data
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect(),
        SolEncoding::PcmS16Be => data
            .chunks_exact(2)
            .map(|c| i16::from_be_bytes([c[0], c[1]]))
            .collect(),
        _ => Vec::new(),
    }
}

/// PCM decode across the conversion schedule, one frame-aligned chunk per
/// task, starting only as many worker threads as there are tasks.
fn decode_pcm_parallel_with_schedule(
    header: &SolHeader,
    data: &[u8],
    schedule: &ConversionSchedule,
    cancel: Option<&AtomicBool>,
) -> R<(Vec<i16>, usize)> {
    let channels = usize::from(header.channels.max(1));
    let frame = pcm_frame_bytes(header);
    let total_frames = data.len() / frame;
    if total_frames == 0 {
        schedule.record_participants(1);
        return Ok((Vec::new(), 1));
    }
    let tasks = pcm_task_count(total_frames, schedule.workers);
    if tasks <= 1 {
        schedule.record_participants(1);
        return Ok((
            decode_pcm(&header.encoding, &data[..total_frames * frame]),
            1,
        ));
    }
    // If an external schedule has more configured workers than frame tasks and
    // has not yet started its pool, run on a task-sized scoped schedule so we
    // never spawn idle OS threads beyond the available work.
    if tasks < schedule.workers && !schedule.has_started_pool() {
        let scoped = ConversionSchedule::new(tasks, schedule.io_bytes);
        let (samples, participated) = dispatch_pcm_tasks(
            header,
            data,
            frame,
            total_frames,
            channels,
            tasks,
            &scoped,
            cancel,
        )?;
        schedule.record_participants(participated);
        return Ok((samples, participated));
    }
    dispatch_pcm_tasks(
        header,
        data,
        frame,
        total_frames,
        channels,
        tasks,
        schedule,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_pcm_tasks(
    header: &SolHeader,
    data: &[u8],
    frame: usize,
    total_frames: usize,
    channels: usize,
    tasks: usize,
    schedule: &ConversionSchedule,
    cancel: Option<&AtomicBool>,
) -> R<(Vec<i16>, usize)> {
    schedule.prepare_workers()?;
    let base = total_frames / tasks;
    let rem = total_frames % tasks;
    let aborted = AtomicBool::new(false);
    let failure = std::sync::Mutex::new(None);
    let (parts, participated) = schedule.ordered_measured(tasks, |index| {
        if aborted.load(Ordering::Acquire) {
            return Vec::new();
        }
        if let Some(cancel) = cancel {
            if cancel.load(Ordering::Acquire) {
                aborted.store(true, Ordering::Release);
                if let Ok(mut slot) = failure.lock() {
                    *slot = Some("SOL import cancelled".to_string());
                }
                return Vec::new();
            }
        }
        let start_frame = index * base + index.min(rem);
        let end_frame = start_frame + base + usize::from(index < rem);
        let from = start_frame.saturating_mul(frame);
        let to = end_frame.saturating_mul(frame).min(data.len());
        if from >= to {
            return Vec::new();
        }
        decode_pcm(&header.encoding, &data[from..to])
    });
    if let Some(error) = failure
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    {
        return Err(error);
    }
    let mut samples = Vec::with_capacity(total_frames * channels);
    for part in parts {
        samples.extend_from_slice(&part);
    }
    Ok((samples, participated.max(1)))
}

/// One 16-bit SOL ADPCM step: sign bit `0x80`, index `code & 0x7F`, clipped
/// to the signed 16-bit PCM domain `i16::MIN..=i16::MAX` (audio container
/// reference).
fn step_t7(cur: i32, byte: u8) -> i32 {
    let next = if byte & 0x80 != 0 {
        cur - i32::from(SOL_T7[usize::from(byte & 0x7F)])
    } else {
        cur + i32::from(SOL_T7[usize::from(byte)])
    };
    next.clamp(i32::from(i16::MIN), i32::from(i16::MAX))
}

/// 8-bit DPCM decode. Mono processes the higher nibble first with one state;
/// stereo carries the left channel in the higher nibble and the right in the
/// lower one, each with its own state (audio container and DPCM coding
/// references). States clip to the unsigned 8-bit PCM domain
/// `u8::MIN..=u8::MAX` and convert exactly into signed 16-bit PCM via
/// `(sample - 128) * 256`.
fn dpcm8(data: &[u8], table: &[i16; 16], stereo: bool, cancel: Option<&AtomicBool>) -> Vec<i16> {
    let mut out = Vec::with_capacity(data.len() * 2);
    if stereo {
        let mut left: i32 = 0x80;
        let mut right: i32 = 0x80;
        for &byte in data {
            if let Some(cancel) = cancel {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
            }
            left = (left + i32::from(table[usize::from(byte >> 4)]))
                .clamp(i32::from(u8::MIN), i32::from(u8::MAX));
            right = (right + i32::from(table[usize::from(byte & 0x0F)]))
                .clamp(i32::from(u8::MIN), i32::from(u8::MAX));
            out.push(((left - 0x80) * 256) as i16);
            out.push(((right - 0x80) * 256) as i16);
        }
        return out;
    }
    let mut cur: i32 = 0x80;
    for &byte in data {
        if let Some(cancel) = cancel {
            if cancel.load(Ordering::Acquire) {
                break;
            }
        }
        cur = (cur + i32::from(table[usize::from(byte >> 4)]))
            .clamp(i32::from(u8::MIN), i32::from(u8::MAX));
        out.push(((cur - 0x80) * 256) as i16);
        cur = (cur + i32::from(table[usize::from(byte & 0x0F)]))
            .clamp(i32::from(u8::MIN), i32::from(u8::MAX));
        out.push(((cur - 0x80) * 256) as i16);
    }
    out
}

/// 16-bit SOL ADPCM decode. Stereo carries the left channel in the first
/// byte of each pair and the right in the second, each with its own state;
/// an odd trailing byte is an incomplete frame and is dropped (audio container
/// reference).
fn dpcm16(data: &[u8], stereo: bool, cancel: Option<&AtomicBool>) -> Vec<i16> {
    if !stereo {
        let mut out = Vec::with_capacity(data.len());
        let mut cur: i32 = 0;
        for &byte in data {
            if let Some(cancel) = cancel {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
            }
            cur = step_t7(cur, byte);
            out.push(cur as i16);
        }
        return out;
    }
    let mut out = Vec::with_capacity(data.len() & !1);
    let mut left: i32 = 0;
    let mut right: i32 = 0;
    for pair in data.chunks_exact(2) {
        if let Some(cancel) = cancel {
            if cancel.load(Ordering::Acquire) {
                break;
            }
        }
        left = step_t7(left, pair[0]);
        right = step_t7(right, pair[1]);
        out.push(left as i16);
        out.push(right as i16);
    }
    out
}
