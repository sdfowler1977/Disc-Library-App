//! SOL (.sol) game audio: parsing and decoding of the SOL audio container.
//!
//! # Layout and codings
//!
//! Every constant, flag bit and algorithm below traces to the published
//! write-ups listed under [Research references](#research-references).
//!
//! - The header carries a version byte, a shift byte, the `"SOL\0"` marker at
//!   offsets 2..6, a little-endian sample rate at 6..8, flag bits at 8 and a
//!   payload size at 9. Two layouts are documented: the 13-byte classic
//!   header (little-endian 32-bit size at 9, audio data at `bShift + 2`,
//!   exact file length `dwDataSize + bShift + 2`) and the 11-byte modern
//!   header (16-bit size at 9, data at 11, exact file length `11 + size`).
//!   Because `classic_start >= 13 > 11` and `classic_size >= modern_size`,
//!   the two exact file-length checks are mutually exclusive; a file whose
//!   length neither layout explains is refused rather than decoded.
//! - Flag bits (Sierra Audio reference): `0x01` DPCM compression, `0x04`
//!   16-bit audio, `0x10` stereo audio.
//! - The audio reference's working scheme routes version byte `0x8D` files
//!   to the old DPCM variant or plain 8-bit unsigned PCM, and routes every
//!   other version byte through the 16-bit DPCM / new DPCM / 16-bit PCM /
//!   8-bit PCM combinations. This module implements exactly that routing;
//!   the classic header's bit meanings (compressed / 16-bit / signed /
//!   stereo) agree with it.
//! - The old and new 8-bit DPCM delta tables (the DPCM reference) are
//!   algebraically identical to the sign-magnitude `SOLTable3bit` scheme on
//!   the audio reference: `DPCM_OLD[nib]` equals `+T3[nib]` below 8 and
//!   `-T3[0xF - nib]` at 8 and above (the "old" `INDEX4`), and `DPCM_NEW`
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
//! - 8-bit unsigned samples convert into the repository's signed 16-bit PCM
//!   domain exactly: `(sample - 128) * 256`.
//! - The audio reference documents a low-pass filter that averages every
//!   sample with the one two positions later, `FilteredSound[i] =
//!   (Sound[i] + Sound[i+2]) / 2`. It is offered as the optional
//!   [`apply_low_pass_filter`] step and is off by default.
//!
//! PCM payloads decode in frame-aligned chunks across worker threads through
//! the repository's own [`ConversionSchedule`]; DPCM payloads are a stateful
//! recurrence and decode on the calling thread with cancellation checks.
//! Nothing outside this crate is required.
//!
//! # Research references
//!
//! - Audio container write-up — <https://wiki.multimedia.cx/index.php/Sierra_Audio>
//! - DPCM coding write-up — <https://wiki.multimedia.cx/index.php/Sierra_DPCM>

use crate::media_pipeline::compute::ConversionSchedule;
use std::fs::{self, File};
use std::io::Read;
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
    /// Unsigned 8-bit PCM.
    PcmU8,
    /// Signed 16-bit little-endian PCM.
    PcmS16Le,
    /// Signed 16-bit big-endian PCM.
    PcmS16Be,
    /// Old-variant 8-bit DPCM (the DPCM reference, "Old DPCM").
    Dpcm8Old,
    /// New-variant 8-bit DPCM (the DPCM reference, "New DPCM").
    Dpcm8New,
    /// 16-bit SOL ADPCM (the audio reference, `SOLTable7bit`).
    Dpcm16,
}

impl SolEncoding {
    /// The stable name this coding reports in results.
    pub fn label(self) -> &'static str {
        match self {
            Self::PcmU8 => "pcm_u8",
            Self::PcmS16Le => "pcm_s16_le",
            Self::PcmS16Be => "pcm_s16_be",
            Self::Dpcm8Old => "dpcm8_old",
            Self::Dpcm8New => "dpcm8_new",
            Self::Dpcm16 => "dpcm16",
        }
    }

    /// True for the plain PCM codings, which decode chunk-parallel.
    pub fn is_pcm(self) -> bool {
        matches!(self, Self::PcmU8 | Self::PcmS16Le | Self::PcmS16Be)
    }

    /// True for the compressed codings, which decode as one recurrence.
    pub fn is_dpcm(self) -> bool {
        !self.is_pcm()
    }

    /// Bytes one PCM sample occupies; zero for the DPCM codings.
    fn pcm_sample_bytes(self) -> usize {
        match self {
            Self::PcmU8 => 1,
            Self::PcmS16Le | Self::PcmS16Be => 2,
            _ => 0,
        }
    }
}

/// Which of the two documented header layouts a file uses.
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
    /// File offset the payload starts at.
    pub data_start: usize,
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
            SolEncoding::PcmU8 => self.data_size / channels,
            SolEncoding::PcmS16Le | SolEncoding::PcmS16Be => self.data_size / (2 * channels),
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
            SolEncoding::PcmU8 => self.data_size,
            SolEncoding::PcmS16Le | SolEncoding::PcmS16Be => self.data_size / 2,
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

/// Quick magic check used by the container and stream detectors.
///
/// Requires the `"SOL\0"` marker at offsets 2..6 plus one of the two
/// documented version bytes, so unrelated binaries cannot pose as SOL.
pub fn is_sol_head(head: &[u8]) -> bool {
    head.len() >= 6 && &head[2..6] == b"SOL\0" && matches!(head[0], 0x0D | 0x8D)
}

/// Sierra Audio `bFlags` bit 0 (`0x01`): DPCM/ADPCM compressed payload.
const FLAG_DPCM: u8 = 0x01;
/// Sierra Audio `bFlags` bit 2 (`0x04`): 16-bit audio (0 = 8-bit).
const FLAG_16BIT: u8 = 0x04;
/// Sierra Audio `bFlags` bit 4 (`0x10`): stereo audio (0 = mono).
const FLAG_STEREO: u8 = 0x10;

/// Parse and validate a SOL header from the head of a file.
///
/// `file_len` is the whole file size; it drives the exact classic-versus-modern
/// consistency check (`dwDataSize + bShift + 2` for classic, `11 + size` for
/// modern, per the Sierra Audio reference). `endianness` selects the 16-bit
/// PCM reading for files whose flags carry no byte-order marker.
pub fn probe(head: &[u8], file_len: u64, endianness: PcmEndianness) -> R<SolHeader> {
    if head.len() < 11 {
        return Err("SOL file is too short to carry a header".into());
    }
    if &head[2..6] != b"SOL\0" {
        return Err("Not a SOL audio file: the SOL\\0 marker is missing at offset 2".into());
    }
    let version = head[0];
    let sample_rate = u16::from_le_bytes([head[6], head[7]]) as u32;
    let flags = head[8];
    if sample_rate == 0 {
        return Err("SOL header declares a zero sample rate".into());
    }
    let channels = if flags & FLAG_STEREO != 0 { 2 } else { 1 };
    let layout = select_layout(head, file_len)?;
    Ok(SolHeader {
        version,
        header_version: layout.header_version,
        flags,
        sample_rate,
        channels,
        data_start: layout.data_start,
        data_size: layout.data_size,
        encoding: encoding_for(version, flags, endianness),
    })
}

/// The header reading the exact file-length check selects.
struct Layout {
    header_version: SolHeaderVersion,
    data_start: usize,
    data_size: u64,
}

/// Pick the documented header layout whose exact file-size relationship
/// matches `file_len`.
///
/// Per the Sierra Audio reference:
/// - Classic 13-byte `AUDHeader`: 32-bit LE `dwDataSize` at offsets 9..13,
///   audio payload at `bShift + 2` (at least 13), exact file length
///   `dwDataSize + bShift + 2`.
/// - Modern 11-byte header: 16-bit LE size at offsets 9..11, audio payload at
///   offset 11, exact file length `11 + size`.
///
/// Because `classic_start >= 13 > 11` and `classic_size >= modern_size`,
/// `classic_end >= modern_end + 2`, so at most one layout can match `file_len`.
/// Files that are shorter or carry unexplained trailing bytes are refused.
fn select_layout(head: &[u8], file_len: u64) -> R<Layout> {
    let shift = head[1] as u64;
    let modern_size = u16::from_le_bytes([head[9], head[10]]) as u64;
    let modern_start = 11u64;
    let modern_end = modern_start + modern_size;
    let modern_exact = modern_end == file_len;

    let classic_size = if head.len() >= 13 {
        u32::from_le_bytes([head[9], head[10], head[11], head[12]]) as u64
    } else {
        0
    };
    // The classic AUDHeader occupies bytes 0..13, so its payload cannot start
    // before the header ends.
    let classic_start = shift + 2;
    let classic_end = classic_start + classic_size;
    let classic_exact = head.len() >= 13 && classic_start >= 13 && classic_end == file_len;

    if classic_exact {
        return Ok(Layout {
            header_version: SolHeaderVersion::Classic,
            data_start: classic_start as usize,
            data_size: classic_size,
        });
    }
    if modern_exact {
        return Ok(Layout {
            header_version: SolHeaderVersion::Modern,
            data_start: modern_start as usize,
            data_size: modern_size,
        });
    }

    let classic_short = head.len() >= 13 && classic_start >= 13 && file_len < classic_end;
    let modern_short = file_len < modern_end;
    if head.len() >= 13 {
        if modern_short && (classic_start < 13 || classic_short) {
            return Err(format!(
                "Truncated SOL file: the header declares {classic_size} payload bytes at offset {classic_start} (classic layout) or {modern_size} bytes at offset {modern_start} (modern layout), but the file is only {file_len} bytes"
            ));
        }
        return Err(format!(
            "Invalid SOL file length: expected {classic_end} bytes (classic layout: {classic_size} payload bytes at offset {classic_start}) or {modern_end} bytes (modern layout: {modern_size} bytes at offset {modern_start}), but the file is {file_len} bytes"
        ));
    }
    if modern_short {
        return Err(format!(
            "Truncated SOL file: the header declares {modern_size} payload bytes at offset {modern_start}, but the file is only {file_len} bytes"
        ));
    }
    Err(format!(
        "Invalid SOL file length: expected {modern_end} bytes (modern layout: {modern_size} payload bytes at offset {modern_start}), but the file is {file_len} bytes"
    ))
}

/// Read the head of a file and parse its SOL header.
pub fn probe_file(path: &Path, endianness: PcmEndianness) -> R<SolHeader> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let len = file
        .metadata()
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?
        .len();
    // Classic AUDHeader is 13 bytes (Sierra Audio reference).
    let mut head = [0u8; 13];
    let mut filled = 0;
    while filled < head.len() {
        match file.read(&mut head[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(format!("Cannot read {}: {e}", path.display())),
        }
    }
    probe(&head[..filled], len, endianness).map_err(|e| format!("{}: {e}", path.display()))
}

/// Route the version byte and flags to the documented coding (Sierra Audio /
/// Sierra DPCM references).
fn encoding_for(version: u8, flags: u8, endianness: PcmEndianness) -> SolEncoding {
    if version == 0x8D {
        return if flags & FLAG_DPCM != 0 {
            SolEncoding::Dpcm8Old
        } else {
            SolEncoding::PcmU8
        };
    }
    if flags & FLAG_DPCM != 0 {
        return if flags & FLAG_16BIT != 0 {
            SolEncoding::Dpcm16
        } else {
            SolEncoding::Dpcm8New
        };
    }
    if flags & FLAG_16BIT != 0 {
        return match endianness {
            PcmEndianness::LittleEndian => SolEncoding::PcmS16Le,
            PcmEndianness::BigEndian => SolEncoding::PcmS16Be,
        };
    }
    SolEncoding::PcmU8
}

/// Old-variant 8-bit DPCM delta table (the DPCM reference, "Old DPCM").
const DPCM_OLD: [i16; 16] = [0, 1, 2, 3, 6, 10, 15, 21, -21, -15, -10, -6, -3, -2, -1, 0];

/// New-variant 8-bit DPCM delta table (the DPCM reference, "New DPCM"): the
/// second half of the old table reversed.
const DPCM_NEW: [i16; 16] = [0, 1, 2, 3, 6, 10, 15, 21, 0, -1, -2, -3, -6, -10, -15, -21];

/// `SOLTable7bit` from the audio reference, 128 entries.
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

/// Peak live system-memory bytes held during `decode_file` / `decode_bytes_*`
/// for a SOL file of `file_len` bytes with the given `header` and `workers`.
///
/// Serial decoding (DPCM or single-worker PCM) holds the raw file buffer plus
/// the decoded `Vec<i16>`. Parallel PCM decoding (`workers > 1`) additionally
/// holds per-worker chunk buffers while assembling the contiguous output
/// `Vec<i16>`.
pub fn decode_peak_bytes(header: &SolHeader, file_len: u64, workers: usize) -> u64 {
    let i16_bytes = header.decoded_i16_bytes();
    let effective_workers = resolve_worker_count(workers);
    if header.encoding.is_pcm() && effective_workers > 1 && header.data_size > 0 {
        let tasks = header.frames().min(effective_workers as u64).max(1);
        let chunk_headers = tasks.saturating_mul(std::mem::size_of::<Vec<i16>>() as u64);
        file_len
            .saturating_add(i16_bytes.saturating_mul(2))
            .saturating_add(chunk_headers)
    } else {
        file_len.saturating_add(i16_bytes)
    }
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

/// Parse and decode an already-read SOL buffer using the default multicore
/// schedule for PCM payloads (DPCM decodes sequentially on the calling thread).
pub fn decode_bytes(bytes: &[u8], endianness: PcmEndianness) -> R<SolTrack> {
    decode_bytes_with_workers(bytes, endianness, 0, 0, None)
}

/// Parse and decode an already-read SOL buffer, honoring an explicit `workers`
/// count (`0` selects the active conversion schedule or all available host CPU
/// cores). PCM payloads decode in frame-aligned parallel chunks; DPCM payloads
/// decode sequentially with cancellation checks.
pub fn decode_bytes_with_workers(
    bytes: &[u8],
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
    let header = probe(bytes, bytes.len() as u64, endianness)?;
    let data = payload(&header, bytes)?;
    let (samples, workers_used) = if header.encoding.is_pcm() && !data.is_empty() {
        if workers == 0 {
            if let Some(schedule) = ConversionSchedule::current() {
                if schedule.workers > 1 {
                    decode_pcm_parallel_with_schedule(&header, data, &schedule, cancel)?
                } else {
                    (decode_payload(&header, data, cancel), 1)
                }
            } else {
                let effective_workers = resolve_worker_count(0);
                if effective_workers > 1 {
                    let schedule =
                        ConversionSchedule::new(effective_workers, resolve_io_bytes(io_bytes));
                    decode_pcm_parallel_with_schedule(&header, data, &schedule, cancel)?
                } else {
                    (decode_payload(&header, data, cancel), 1)
                }
            }
        } else if workers > 1 {
            let schedule = ConversionSchedule::new(workers, resolve_io_bytes(io_bytes));
            decode_pcm_parallel_with_schedule(&header, data, &schedule, cancel)?
        } else {
            (decode_payload(&header, data, cancel), 1)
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

/// Parse and decode an already-read SOL buffer on a caller-supplied
/// [`ConversionSchedule`], recording worker participation on that schedule.
pub fn decode_bytes_with_schedule(
    bytes: &[u8],
    endianness: PcmEndianness,
    schedule: &ConversionSchedule,
    cancel: Option<&AtomicBool>,
) -> R<SolTrack> {
    if let Some(cancel) = cancel {
        if cancel.load(Ordering::Acquire) {
            return Err("SOL import cancelled".into());
        }
    }
    let header = probe(bytes, bytes.len() as u64, endianness)?;
    let data = payload(&header, bytes)?;
    let (samples, workers_used) =
        if header.encoding.is_pcm() && schedule.workers > 1 && !data.is_empty() {
            decode_pcm_parallel_with_schedule(&header, data, schedule, cancel)?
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

/// Read, parse and fully decode a SOL file from disk.
///
/// PCM payloads decode in frame-aligned chunks across `workers` threads via
/// the conversion schedule (`workers == 0` uses the active schedule or all
/// available host CPU cores); DPCM payloads decode as one cancellation-aware
/// recurrence on the calling thread.
pub fn decode_file(
    path: &Path,
    endianness: PcmEndianness,
    workers: usize,
    io_bytes: usize,
    cancel: &AtomicBool,
) -> R<SolTrack> {
    if cancel.load(Ordering::Acquire) {
        return Err("SOL import cancelled".into());
    }
    let bytes = fs::read(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    decode_bytes_with_workers(&bytes, endianness, workers, io_bytes, Some(cancel)).map_err(|e| {
        if e == "SOL import cancelled" {
            e
        } else {
            format!("{}: {e}", path.display())
        }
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
    let size = usize::try_from(header.data_size)
        .map_err(|_| "SOL payload is too large for this address space".to_string())?;
    let end = header
        .data_start
        .checked_add(size)
        .ok_or_else(|| "SOL payload offset overflows".to_string())?;
    bytes
        .get(header.data_start..end)
        .ok_or_else(|| "Truncated SOL payload".to_string())
}

/// Decode one whole payload according to the header's coding.
fn decode_payload(header: &SolHeader, data: &[u8], cancel: Option<&AtomicBool>) -> Vec<i16> {
    match header.encoding {
        SolEncoding::PcmU8 | SolEncoding::PcmS16Le | SolEncoding::PcmS16Be => {
            decode_pcm(&header.encoding, data)
        }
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
/// worker, with cancellation stopping every chunk.
fn decode_pcm_parallel_with_schedule(
    header: &SolHeader,
    data: &[u8],
    schedule: &ConversionSchedule,
    cancel: Option<&AtomicBool>,
) -> R<(Vec<i16>, usize)> {
    let channels = usize::from(header.channels.max(1));
    let frame = header
        .encoding
        .pcm_sample_bytes()
        .saturating_mul(channels)
        .max(1);
    let total_frames = data.len() / frame;
    if total_frames == 0 {
        return Ok((Vec::new(), 1));
    }
    let tasks = total_frames.min(schedule.workers.max(1)).max(1);
    if tasks <= 1 {
        return Ok((
            decode_pcm(&header.encoding, &data[..total_frames * frame]),
            1,
        ));
    }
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
/// to the signed 16-bit PCM domain `i16::MIN..=i16::MAX` (Sierra Audio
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
/// lower one, each with its own state (Sierra Audio / Sierra DPCM references).
/// States clip to the unsigned 8-bit PCM domain `u8::MIN..=u8::MAX` and
/// convert exactly into signed 16-bit PCM via `(sample - 128) * 256`.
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
/// an odd trailing byte is an incomplete frame and is dropped (Sierra Audio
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// A classic-layout file: the 13-byte AUDHeader plus padding up to
    /// `shift + 2`, then the payload.
    fn sol_file(
        version: u8,
        shift: u8,
        rate: u32,
        flags: u8,
        size: u64,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut out = vec![version, shift, b'S', b'O', b'L', 0x00];
        out.extend_from_slice(&(rate as u16).to_le_bytes());
        out.push(flags);
        out.extend_from_slice(&(size as u32).to_le_bytes());
        while out.len() < shift as usize + 2 {
            out.push(0x00);
        }
        out.extend_from_slice(payload);
        out
    }

    /// A modern-layout file: the 11-byte header, then the payload.
    fn modern_file(version: u8, rate: u32, flags: u8, size: u16, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![version, 0x0B, b'S', b'O', b'L', 0x00];
        out.extend_from_slice(&(rate as u16).to_le_bytes());
        out.push(flags);
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn probe_synthetic(version: u8, flags: u8, endianness: PcmEndianness) -> SolHeader {
        let bytes = sol_file(version, 12, 22050, flags, 64, &[0xAA; 64]);
        probe(&bytes, bytes.len() as u64, endianness).expect("synthetic probe")
    }

    #[test]
    fn magic_detection_requires_the_marker_and_a_known_version() {
        assert!(is_sol_head(&[0x8D, 0x0C, b'S', b'O', b'L', 0x00]));
        assert!(is_sol_head(&[0x0D, 0x0B, b'S', b'O', b'L', 0x00, 0x22]));
        assert!(!is_sol_head(&[0x0D, 0x0B, b'S', b'O', b'L', b'!']));
        assert!(!is_sol_head(&[0x0E, 0x0B, b'S', b'O', b'L', 0x00]));
        assert!(!is_sol_head(&[0x8D, 0x0C, b'S', b'O', b'L']));
        assert!(!is_sol_head(&[]));
    }

    #[test]
    fn header_layouts_match_exact_documented_file_lengths() {
        // The classic reading matches exact file length dwDataSize + bShift + 2.
        let bytes = sol_file(0x8D, 12, 22050, 0x01, 64, &[0; 64]);
        let h = probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian).expect("probe");
        assert_eq!(h.header_version, SolHeaderVersion::Classic);
        assert_eq!(h.data_start, 14);
        assert_eq!(h.data_size, 64);
        assert_eq!(h.version, 0x8D);
        assert_eq!(h.flags, 0x01);
        assert_eq!(h.sample_rate, 22050);
        assert_eq!(h.channels, 1);

        // The modern reading matches exact file length 11 + data_size.
        let bytes = modern_file(0x8D, 11025, 0x01, 100, &[0xFF; 100]);
        let h = probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian).expect("probe");
        assert_eq!(h.header_version, SolHeaderVersion::Modern);
        assert_eq!(h.data_start, 11);
        assert_eq!(h.data_size, 100);

        // A file too short for a classic header is modern by construction.
        let bytes = modern_file(0x0D, 22050, 0x00, 1, &[0x80]);
        assert_eq!(bytes.len(), 12);
        let h = probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian).expect("probe");
        assert_eq!(h.header_version, SolHeaderVersion::Modern);
    }

    #[test]
    fn trailing_bytes_past_declared_payload_are_refused_for_both_layouts() {
        // Classic layout with any trailing bytes (1, 2, 3, 4) must be refused
        // rather than silently accepted under an uncited tail tolerance.
        for tail in 1usize..=4 {
            let mut bytes = sol_file(0x8D, 12, 22050, 0x00, 64, &[0x80; 64]);
            bytes.extend(std::iter::repeat_n(0xEEu8, tail));
            let err = probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian)
                .expect_err("classic trailing bytes must be refused");
            assert!(
                err.contains("Invalid SOL file length"),
                "classic tail {tail}: {err}"
            );
        }

        // Classic layout with bShift = 11 and trailing bytes must also be refused.
        for tail in 1usize..=4 {
            let mut bytes = sol_file(0x8D, 11, 22050, 0x00, 64, &[0x80; 64]);
            bytes.extend(std::iter::repeat_n(0xEEu8, tail));
            let err = probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian)
                .expect_err("classic bShift=11 trailing bytes must be refused");
            assert!(
                err.contains("Invalid SOL file length"),
                "classic bShift=11 tail {tail}: {err}"
            );
        }

        // Modern layout with non-zero leading payload bytes and any trailing
        // bytes (1..=4) must be refused.
        for tail in 1usize..=4 {
            let mut bytes = modern_file(0x0D, 22050, 0x00, 64, &[0x80; 64]);
            bytes.extend(std::iter::repeat_n(0xEEu8, tail));
            let err = probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian)
                .expect_err("modern trailing bytes must be refused");
            assert!(
                err.contains("Invalid SOL file length") || err.contains("Truncated"),
                "modern tail {tail}: {err}"
            );
        }

        // A modern-layout file whose payload begins with two zero bytes and
        // has no trailing bytes reads as modern; 1, 3, or 4 trailing bytes
        // are refused.
        let mut payload = vec![0x00u8, 0x00];
        payload.extend_from_slice(&[0x11; 62]);
        let exact = modern_file(0x0D, 22050, 0x00, payload.len() as u16, &payload);
        let h = probe(&exact, exact.len() as u64, PcmEndianness::LittleEndian).expect("modern");
        assert_eq!(h.header_version, SolHeaderVersion::Modern);
        assert_eq!(h.data_start, 11);
        assert_eq!(h.data_size, 64);

        for tail in [1usize, 3, 4] {
            let mut bytes = modern_file(0x0D, 22050, 0x00, payload.len() as u16, &payload);
            bytes.extend(std::iter::repeat_n(0xEE, tail));
            let err = probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian)
                .expect_err("modern zero-lead trailing bytes must be refused");
            assert!(
                err.contains("Invalid SOL file length"),
                "modern zero-lead tail {tail}: {err}"
            );
        }
    }

    #[test]
    fn a_truncated_classic_file_is_refused_instead_of_read_as_modern() {
        // A classic file cut in half no longer fits its 32-bit size, and
        // the modern reading leaves most of the file unexplained, so the
        // header describes no payload the file carries.
        let payload = vec![0x33u8; 4096];
        let bytes = sol_file(0x8D, 11, 22050, 0x01, payload.len() as u64, &payload);
        let mut truncated = bytes[..bytes.len() - 2048].to_vec();
        truncated.truncate(truncated.len() - 16);
        let err = probe(
            &truncated,
            truncated.len() as u64,
            PcmEndianness::LittleEndian,
        )
        .expect_err("truncated");
        assert!(err.contains("Truncated"), "{err}");
        assert!(err.contains("4096"), "{err}");
    }

    #[test]
    fn a_file_neither_layout_explains_is_refused() {
        // The header declares a 16-bit payload the file does not carry.
        let bytes = modern_file(0x0D, 22050, 0x00, 400, &[0x00; 100]);
        let err =
            probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian).expect_err("truncated");
        assert!(err.contains("Truncated"), "{err}");
        assert!(err.contains("400"), "{err}");
    }

    #[test]
    fn the_low_pass_filter_averages_each_sample_with_the_one_two_later() {
        let mut samples: Vec<i16> = (0..8i16).map(|i| i * 1000).collect();
        apply_low_pass_filter(&mut samples);
        // FilteredSound[i] = (Sound[i] + Sound[i+2]) / 2, with the last two
        // positions left as they were.
        assert_eq!(
            samples,
            vec![1000, 2000, 3000, 4000, 5000, 6000, 6000, 7000]
        );

        // A negative sum truncates toward zero, like the reference's
        // integer division.
        let mut samples = vec![-3i16, 0, -4, 0];
        apply_low_pass_filter(&mut samples);
        assert_eq!(samples, vec![-3, 0, -4, 0]);

        // Short tracks pass through untouched.
        let mut samples = vec![7i16, 9];
        apply_low_pass_filter(&mut samples);
        assert_eq!(samples, vec![7, 9]);
    }

    #[test]
    fn version_bytes_and_flags_route_to_the_documented_codings() {
        // Sierra Audio reference flags: 0x01 DPCM, 0x04 16-bit, 0x10 stereo.
        assert_eq!(
            probe_synthetic(0x8D, 0x01, PcmEndianness::LittleEndian).encoding,
            SolEncoding::Dpcm8Old
        );
        assert_eq!(
            probe_synthetic(0x8D, 0x00, PcmEndianness::LittleEndian).encoding,
            SolEncoding::PcmU8
        );
        // The 0x8D routing ignores the 16-bit flag (0x04).
        let h = probe_synthetic(0x8D, 0x04, PcmEndianness::LittleEndian);
        assert_eq!(h.encoding, SolEncoding::PcmU8);
        assert_eq!(h.channels, 1);
        // With the DPCM bit set as well (0x05), the 16-bit flag changes nothing.
        assert_eq!(
            probe_synthetic(0x8D, 0x05, PcmEndianness::LittleEndian).encoding,
            SolEncoding::Dpcm8Old
        );
        // 0x10 alone is stereo 8-bit PCM (not mono 16-bit).
        let stereo_u8 = probe_synthetic(0x0D, 0x10, PcmEndianness::LittleEndian);
        assert_eq!(stereo_u8.encoding, SolEncoding::PcmU8);
        assert_eq!(stereo_u8.channels, 2);
        // 0x04 alone is mono 16-bit PCM (not stereo 8-bit).
        let mono_s16 = probe_synthetic(0x0D, 0x04, PcmEndianness::LittleEndian);
        assert_eq!(mono_s16.encoding, SolEncoding::PcmS16Le);
        assert_eq!(mono_s16.channels, 1);
        assert_eq!(
            probe_synthetic(0x0D, 0x04, PcmEndianness::BigEndian).encoding,
            SolEncoding::PcmS16Be
        );
        // 0x15 = DPCM (0x01) | 16-bit (0x04) | stereo (0x10).
        let stereo_dpcm16 = probe_synthetic(0x0D, 0x15, PcmEndianness::LittleEndian);
        assert_eq!(stereo_dpcm16.encoding, SolEncoding::Dpcm16);
        assert_eq!(stereo_dpcm16.channels, 2);
        // 0x05 = DPCM (0x01) | 16-bit (0x04), mono.
        let mono_dpcm16 = probe_synthetic(0x0D, 0x05, PcmEndianness::LittleEndian);
        assert_eq!(mono_dpcm16.encoding, SolEncoding::Dpcm16);
        assert_eq!(mono_dpcm16.channels, 1);
        // 0x11 = DPCM (0x01) | stereo (0x10), 8-bit new DPCM.
        let stereo_dpcm8 = probe_synthetic(0x0D, 0x11, PcmEndianness::LittleEndian);
        assert_eq!(stereo_dpcm8.encoding, SolEncoding::Dpcm8New);
        assert_eq!(stereo_dpcm8.channels, 2);
        // 0x14 = 16-bit (0x04) | stereo (0x10), signed 16-bit stereo PCM.
        let stereo_s16 = probe_synthetic(0x0D, 0x14, PcmEndianness::LittleEndian);
        assert_eq!(stereo_s16.encoding, SolEncoding::PcmS16Le);
        assert_eq!(stereo_s16.channels, 2);
        assert_eq!(
            probe_synthetic(0x0D, 0x14, PcmEndianness::BigEndian).encoding,
            SolEncoding::PcmS16Be
        );
        assert_eq!(
            probe_synthetic(0x0D, 0x00, PcmEndianness::LittleEndian).encoding,
            SolEncoding::PcmU8
        );
        assert_eq!(
            probe_synthetic(0x8D, 0x01, PcmEndianness::LittleEndian).channels,
            1
        );
    }

    #[test]
    fn frame_counts_and_durations_follow_the_encoding_geometry() {
        // Old DPCM mono (0x01): two samples per payload byte.
        assert_eq!(
            probe_synthetic(0x8D, 0x01, PcmEndianness::LittleEndian).frames(),
            128
        );
        // New DPCM stereo (0x01 | 0x10 = 0x11): one frame per payload byte.
        assert_eq!(
            probe_synthetic(0x0D, 0x11, PcmEndianness::LittleEndian).frames(),
            64
        );
        // 16-bit ADPCM mono (0x01 | 0x04 = 0x05): one sample per payload byte.
        assert_eq!(
            probe_synthetic(0x0D, 0x05, PcmEndianness::LittleEndian).frames(),
            64
        );
        // 16-bit ADPCM stereo (0x01 | 0x04 | 0x10 = 0x15): two bytes per frame.
        assert_eq!(
            probe_synthetic(0x0D, 0x15, PcmEndianness::LittleEndian).frames(),
            32
        );
        // Unsigned 8-bit PCM mono (0x00): one frame per payload byte.
        assert_eq!(
            probe_synthetic(0x8D, 0x00, PcmEndianness::LittleEndian).frames(),
            64
        );
        // Unsigned 8-bit PCM stereo (0x10): two payload bytes per frame.
        assert_eq!(
            probe_synthetic(0x0D, 0x10, PcmEndianness::LittleEndian).frames(),
            32
        );
        // Signed 16-bit PCM mono (0x04): two payload bytes per frame.
        assert_eq!(
            probe_synthetic(0x0D, 0x04, PcmEndianness::LittleEndian).frames(),
            32
        );
        // Signed 16-bit PCM stereo (0x04 | 0x10 = 0x14): four payload bytes per frame.
        assert_eq!(
            probe_synthetic(0x0D, 0x14, PcmEndianness::LittleEndian).frames(),
            16
        );

        let bytes = sol_file(0x0D, 12, 11025, 0x05, 11025, &[0; 11025]);
        let h = probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian).expect("probe");
        assert_eq!(h.frames(), 11025);
        assert_eq!(h.duration_ms(), 1000);
    }

    #[test]
    fn malformed_headers_report_scoped_errors() {
        // A payload shorter than the header declares.
        let bytes = modern_file(0x0D, 22050, 0x01, 200, &[0x00; 50]);
        let err =
            probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian).expect_err("truncated");
        assert!(err.contains("Truncated"), "{err}");
        assert!(err.contains("200"), "{err}");

        // A zero sample rate.
        let bytes = sol_file(0x8D, 12, 0, 0x01, 64, &[0; 64]);
        let err = probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian).expect_err("rate");
        assert!(err.contains("zero sample rate"), "{err}");

        // A missing SOL marker.
        let mut bytes = sol_file(0x8D, 12, 22050, 0x01, 64, &[0; 64]);
        bytes[2] = b'X';
        let err =
            probe(&bytes, bytes.len() as u64, PcmEndianness::LittleEndian).expect_err("marker");
        assert!(err.contains("marker is missing"), "{err}");

        // A buffer too short to carry any header.
        let err = probe(
            &[0x8D, 0x0C, b'S', b'O', b'L', 0x00, 0x22, 0x56, 0x01, 0x80],
            10,
            PcmEndianness::LittleEndian,
        )
        .expect_err("short");
        assert!(err.contains("too short"), "{err}");
    }

    #[test]
    fn pcm_endianness_parses_documented_spellings() {
        assert_eq!(PcmEndianness::default(), PcmEndianness::LittleEndian);
        assert_eq!(
            PcmEndianness::from_option("little_endian").expect("le"),
            PcmEndianness::LittleEndian
        );
        assert_eq!(
            PcmEndianness::from_option("LE").expect("le"),
            PcmEndianness::LittleEndian
        );
        assert_eq!(
            PcmEndianness::from_option(" big ").expect("be"),
            PcmEndianness::BigEndian
        );
        assert_eq!(
            PcmEndianness::from_option("big_endian").expect("be"),
            PcmEndianness::BigEndian
        );
        let err = PcmEndianness::from_option("middle").expect_err("unknown");
        assert!(err.contains("middle"), "{err}");
    }

    #[test]
    fn labels_and_predicates_name_every_coding() {
        assert_eq!(SolEncoding::PcmU8.label(), "pcm_u8");
        assert_eq!(SolEncoding::PcmS16Le.label(), "pcm_s16_le");
        assert_eq!(SolEncoding::PcmS16Be.label(), "pcm_s16_be");
        assert_eq!(SolEncoding::Dpcm8Old.label(), "dpcm8_old");
        assert_eq!(SolEncoding::Dpcm8New.label(), "dpcm8_new");
        assert_eq!(SolEncoding::Dpcm16.label(), "dpcm16");
        assert!(SolEncoding::PcmU8.is_pcm() && !SolEncoding::PcmU8.is_dpcm());
        assert!(SolEncoding::Dpcm16.is_dpcm() && !SolEncoding::Dpcm16.is_pcm());
        assert_eq!(SolHeaderVersion::Classic.label(), "classic");
        assert_eq!(SolHeaderVersion::Modern.label(), "modern");
        assert_eq!(PcmEndianness::LittleEndian.label(), "little_endian");
        assert_eq!(PcmEndianness::BigEndian.label(), "big_endian");
        assert_eq!(super::OPERATION, "sol_audio_import");
    }

    #[test]
    fn unsigned_eight_bit_samples_map_exactly_into_the_sixteen_bit_domain() {
        assert_eq!(
            decode_pcm(&SolEncoding::PcmU8, &[0x80, 0x00, 0xFF]),
            vec![0, -32768, 32512]
        );
    }

    #[test]
    fn sixteen_bit_pcm_honors_the_selected_byte_order() {
        let bytes = [0x00u8, 0x80, 0xFF, 0x7F];
        assert_eq!(
            decode_pcm(&SolEncoding::PcmS16Le, &bytes),
            vec![-32768, 32767]
        );
        assert_eq!(decode_pcm(&SolEncoding::PcmS16Be, &bytes), vec![128, -129]);
    }

    #[test]
    fn old_eight_bit_dpcm_follows_the_documented_recurrence() {
        // Hand-computed against the old delta table: the state walks
        // 128, 129, 108, 108, 129, 150 mapped through (value - 128) * 256.
        assert_eq!(
            dpcm8(&[0x01, 0x8F, 0x77], &DPCM_OLD, false, None),
            vec![0, 256, -5120, -5120, 256, 5632]
        );
    }

    #[test]
    fn old_eight_bit_dpcm_clips_at_both_ends() {
        assert_eq!(
            dpcm8(&[0x77; 4], &DPCM_OLD, false, None),
            vec![5376, 10752, 16128, 21504, 26880, 32256, 32512, 32512]
        );
        assert_eq!(
            dpcm8(&[0x88; 4], &DPCM_OLD, false, None),
            vec![-5376, -10752, -16128, -21504, -26880, -32256, -32768, -32768]
        );
    }

    #[test]
    fn stereo_eight_bit_dpcm_splits_nibbles_across_two_states() {
        // 0x1E: the left channel steps +1 from 128, the right steps -1.
        assert_eq!(dpcm8(&[0x1E], &DPCM_OLD, true, None), vec![256, -256]);
    }

    #[test]
    fn sixteen_bit_adpcm_follows_the_seventy_bit_table() {
        // T7[0x41] is 0x300: the wiki table rows are eight values wide, so
        // index 65 lands on row 8, position 1.
        assert_eq!(
            dpcm16(&[0x00, 0x01, 0x81, 0x41, 0xC1], false, None),
            vec![0, 8, 0, 768, 0]
        );
        assert_eq!(dpcm16(&[0x7F, 0x7F], false, None), vec![16384, 32767]);
        assert_eq!(dpcm16(&[0xFF, 0xFF], false, None), vec![-16384, -32768]);
    }

    #[test]
    fn sixteen_bit_adpcm_stereo_pairs_channels_and_drops_odd_bytes() {
        assert_eq!(dpcm16(&[0x01, 0x81], true, None), vec![8, -8]);
        assert_eq!(dpcm16(&[0x01, 0x81, 0x02], true, None), vec![8, -8]);
    }

    #[test]
    fn delta_tables_match_the_sign_magnitude_reference_formulation() {
        let t3 = [0i32, 1, 2, 3, 6, 10, 15, 21];
        for n in 0u8..16 {
            let i = usize::from(n);
            let old = if n < 8 { t3[i] } else { -t3[15 - i] };
            let new = if n < 8 { t3[i] } else { -t3[i & 7] };
            assert_eq!(i32::from(DPCM_OLD[i]), old, "old table nibble {n}");
            assert_eq!(i32::from(DPCM_NEW[i]), new, "new table nibble {n}");
        }
    }

    #[test]
    fn table_decoders_match_the_reference_recurrence() {
        let t3 = [0i32, 1, 2, 3, 6, 10, 15, 21];
        let reference = |data: &[u8], old: bool, stereo: bool| -> Vec<i16> {
            let delta = |nib: u8| -> i32 {
                let n = usize::from(nib & 0x0F);
                if n < 8 {
                    t3[n]
                } else if old {
                    -t3[15 - n]
                } else {
                    -t3[n & 7]
                }
            };
            let mut out = Vec::new();
            if stereo {
                let (mut l, mut r) = (0x80i32, 0x80i32);
                for &b in data {
                    l = (l + delta(b >> 4)).clamp(0, 255);
                    r = (r + delta(b & 0x0F)).clamp(0, 255);
                    out.push(((l - 0x80) * 256) as i16);
                    out.push(((r - 0x80) * 256) as i16);
                }
            } else {
                let mut cur = 0x80i32;
                for &b in data {
                    cur = (cur + delta(b >> 4)).clamp(0, 255);
                    out.push(((cur - 0x80) * 256) as i16);
                    cur = (cur + delta(b & 0x0F)).clamp(0, 255);
                    out.push(((cur - 0x80) * 256) as i16);
                }
            }
            out
        };
        let mut seed = 0x5EED_u32;
        let data: Vec<u8> = (0..4096)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as u8
            })
            .collect();
        assert_eq!(
            dpcm8(&data, &DPCM_OLD, false, None),
            reference(&data, true, false)
        );
        assert_eq!(
            dpcm8(&data, &DPCM_NEW, false, None),
            reference(&data, false, false)
        );
        assert_eq!(
            dpcm8(&data, &DPCM_OLD, true, None),
            reference(&data, true, true)
        );
        assert_eq!(
            dpcm8(&data, &DPCM_NEW, true, None),
            reference(&data, false, true)
        );
    }

    #[test]
    fn decode_bytes_round_trips_modern_sixteen_bit_pcm() {
        let mut payload = Vec::new();
        for i in 0i16..64 {
            payload.extend_from_slice(&i.to_le_bytes());
        }
        let bytes = modern_file(0x0D, 22050, 0x14, 128, &payload);
        let track = decode_bytes(&bytes, PcmEndianness::LittleEndian).expect("decode");
        assert_eq!(track.header.header_version, SolHeaderVersion::Modern);
        assert_eq!(track.samples, (0i16..64).collect::<Vec<_>>());
        assert_eq!(track.frames(), 32);
        let big = decode_bytes(&bytes, PcmEndianness::BigEndian).expect("decode");
        assert_eq!(big.header.encoding, SolEncoding::PcmS16Be);
        assert_ne!(big.samples, track.samples);
    }

    // Regression fragments taken from real samples: an old-DPCM fragment,
    // an 8-bit PCM fragment, and the opening of a 16-bit stereo ADPCM track.

    #[test]
    fn old_dpcm_fragment_matches_the_reference_decoder() {
        const FRAGMENT: [u8; 128] = [
            0xee, 0xfe, 0xf1, 0xf1, 0xff, 0xff, 0xef, 0xff, 0xff, 0x1f, 0xff, 0xff, 0xf1, 0xff,
            0xff, 0xff, 0xff, 0xff, 0x1f, 0x1f, 0xff, 0xff, 0x1f, 0xff, 0x1f, 0xff, 0xff, 0xff,
            0x1f, 0xfe, 0xff, 0xfe, 0xff, 0x1f, 0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfe, 0xff,
            0xef, 0xfe, 0xef, 0xf1, 0xff, 0xff, 0xfe, 0xef, 0xef, 0xff, 0x1f, 0xff, 0xff, 0xfe,
            0xff, 0xff, 0x1f, 0xff, 0xff, 0xe1, 0xff, 0xff, 0xff, 0xff, 0xfe, 0xff, 0xf1, 0xfe,
            0xff, 0xff, 0xff, 0xff, 0xfe, 0xfe, 0xff, 0xe1, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xf1, 0xff, 0xff, 0x1f, 0x1f, 0x1f, 0x1f, 0xff, 0xf1, 0xff, 0xf1, 0xff, 0xff, 0xf1,
            0xff, 0xff, 0xf1, 0xe1, 0xff, 0xff, 0xf1, 0xff, 0xff, 0xff, 0xff, 0xf1, 0xef, 0xff,
            0xff, 0xff, 0xf1, 0xef, 0xff, 0xfe, 0xff, 0xfe, 0xff, 0xef, 0xff, 0xfe, 0xff, 0xfe,
            0xfe, 0xff,
        ];
        let bytes = sol_file(0x8D, 12, 22050, 0x01, FRAGMENT.len() as u64, &FRAGMENT);
        let track = decode_bytes(&bytes, PcmEndianness::LittleEndian).expect("decode");
        assert_eq!(track.header.header_version, SolHeaderVersion::Classic);
        assert_eq!(track.header.encoding, SolEncoding::Dpcm8Old);
        assert_eq!(track.header.data_start, 14);
        assert_eq!(track.samples.len(), 256);
        assert_eq!(
            &track.samples[..8],
            &[-256, -512, -512, -768, -768, -512, -512, -256]
        );
        let mean = track.samples.iter().map(|&s| f64::from(s)).sum::<f64>() / 256.0;
        assert!((mean - 88.0).abs() < 1.0, "fragment mean {mean}");
    }

    #[test]
    fn eight_bit_pcm_fragment_matches_the_reference_decoder() {
        const FRAGMENT: [u8; 128] = [
            0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x81, 0x82, 0x82, 0x82, 0x82,
            0x82, 0x82, 0x82, 0x81, 0x81, 0x80, 0x80, 0x80, 0x7f, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e,
            0x7d, 0x7c, 0x7b, 0x7a, 0x7a, 0x79, 0x78, 0x77, 0x76, 0x75, 0x74, 0x74, 0x79, 0x84,
            0x85, 0x82, 0x85, 0x85, 0x84, 0x82, 0x81, 0x82, 0x81, 0x7f, 0x7d, 0x7b, 0x77, 0x6c,
            0x64, 0x63, 0x61, 0x5e, 0x5b, 0x5e, 0x69, 0x73, 0x73, 0x6f, 0x6e, 0x75, 0x7b, 0x7a,
            0x7a, 0x79, 0x78, 0x78, 0x79, 0x80, 0x88, 0x89, 0x88, 0x89, 0x8a, 0x8c, 0x94, 0xa0,
            0xa3, 0xa3, 0xa5, 0xa5, 0xa3, 0xa0, 0xa0, 0xa0, 0x9f, 0x9c, 0x99, 0x98, 0x96, 0x95,
            0x92, 0x90, 0x8f, 0x8d, 0x8b, 0x8a, 0x88, 0x86, 0x84, 0x83, 0x86, 0x91, 0x97, 0x95,
            0x96, 0x96, 0x95, 0x92, 0x8e, 0x88, 0x7a, 0x70, 0x6d, 0x6b, 0x68, 0x64, 0x60, 0x61,
            0x5f, 0x5f,
        ];
        let bytes = sol_file(0x8D, 11, 22050, 0x00, FRAGMENT.len() as u64, &FRAGMENT);
        let track = decode_bytes(&bytes, PcmEndianness::LittleEndian).expect("decode");
        assert_eq!(track.header.header_version, SolHeaderVersion::Classic);
        assert_eq!(track.header.encoding, SolEncoding::PcmU8);
        assert_eq!(track.header.data_start, 13);
        assert_eq!(track.samples.len(), 128);
        assert_eq!(
            &track.samples[..16],
            &[0, 0, 0, 0, 0, 0, 0, 0, 0, 256, 512, 512, 512, 512, 512, 512]
        );
        let mean = track.samples.iter().map(|&s| f64::from(s)).sum::<f64>() / 128.0;
        assert!((mean - 262.0).abs() < 1.0, "fragment mean {mean}");
    }

    #[test]
    fn stereo_adpcm_fragment_matches_the_reference_decoder() {
        const FRAGMENT: [u8; 128] = [
            0x02, 0x03, 0x81, 0x82, 0x80, 0x80, 0x82, 0x00, 0x01, 0x80, 0x81, 0x81, 0x00, 0x01,
            0x02, 0x81, 0x82, 0x80, 0x01, 0x01, 0x35, 0x89, 0xe5, 0x84, 0x91, 0x0a, 0x0f, 0x81,
            0x01, 0x03, 0x0a, 0x83, 0x08, 0x82, 0x04, 0x86, 0x07, 0x89, 0x03, 0x83, 0x04, 0x81,
            0x03, 0x82, 0x81, 0x83, 0x06, 0x82, 0x83, 0x03, 0x02, 0x05, 0x83, 0x80, 0x01, 0x05,
            0x01, 0x04, 0x88, 0x81, 0x83, 0x02, 0x86, 0x03, 0x86, 0x04, 0x86, 0x86, 0x86, 0x82,
            0x06, 0x02, 0x0e, 0x83, 0x10, 0x82, 0x06, 0x01, 0x09, 0x02, 0x06, 0x83, 0x81, 0x87,
            0x03, 0x83, 0x05, 0x03, 0x03, 0x06, 0x85, 0x02, 0x85, 0x07, 0x81, 0x07, 0x89, 0x02,
            0x8d, 0x82, 0x82, 0x06, 0x81, 0x06, 0x06, 0x83, 0x06, 0x82, 0x03, 0x82, 0x06, 0x02,
            0x06, 0x87, 0x02, 0x85, 0x00, 0x81, 0x01, 0x03, 0x88, 0x00, 0x85, 0x02, 0x84, 0x03,
            0x88, 0x03,
        ];
        // A classic header carrying the 0x0D version byte: the layout and
        // the version are orthogonal.
        let bytes = sol_file(0x0D, 12, 22050, 0x1D, FRAGMENT.len() as u64, &FRAGMENT);
        let track = decode_bytes(&bytes, PcmEndianness::LittleEndian).expect("decode");
        assert_eq!(track.header.header_version, SolHeaderVersion::Classic);
        assert_eq!(track.header.encoding, SolEncoding::Dpcm16);
        assert_eq!(track.channels(), 2);
        assert_eq!(track.sample_rate(), 22050);
        assert_eq!(track.samples.len(), 128);
        assert_eq!(track.frames(), 64);
        assert_eq!(
            &track.samples[..16],
            &[16, 32, 8, 16, 8, 16, -8, 16, 0, 16, -8, 8, -8, 16, 8, 8]
        );
        let mean = track.samples.iter().map(|&s| f64::from(s)).sum::<f64>() / 128.0;
        assert!((mean + 69.1875).abs() < 1.0, "fragment mean {mean}");
    }

    #[test]
    fn probe_file_reads_headers_from_disk() {
        let path = std::env::temp_dir().join("sol-audio-probe-check.sol");
        fs::write(&path, sol_file(0x8D, 12, 22050, 0x01, 64, &[0xAA; 64])).expect("write");
        let h = probe_file(&path, PcmEndianness::LittleEndian).expect("probe");
        assert_eq!(h.sample_rate, 22050);
        assert_eq!(h.encoding, SolEncoding::Dpcm8Old);
        let err = probe_file(&path.with_extension("missing"), PcmEndianness::LittleEndian)
            .expect_err("missing");
        assert!(err.contains("Cannot open"), "{err}");
        fs::remove_file(&path).ok();
    }

    #[test]
    fn decode_file_parallel_matches_sequential() {
        let path = std::env::temp_dir().join("sol-audio-parallel-check.sol");
        let payload: Vec<u8> = (0u32..8192).map(|i| (i % 251) as u8).collect();
        fs::write(&path, sol_file(0x0D, 12, 22050, 0x14, 8192, &payload)).expect("write");
        let cancel = AtomicBool::new(false);
        let serial =
            decode_file(&path, PcmEndianness::LittleEndian, 1, 0, &cancel).expect("serial");
        let parallel =
            decode_file(&path, PcmEndianness::LittleEndian, 4, 0, &cancel).expect("parallel");
        assert_eq!(serial.samples, parallel.samples);
        assert_eq!(serial.workers_used, 1);
        assert!(
            parallel.workers_used >= 2,
            "parallel PCM decode should use multiple workers, got {}",
            parallel.workers_used
        );
        // 8192 payload bytes of stereo 16-bit PCM hold 4096 samples.
        assert_eq!(serial.samples.len(), 4096);
        fs::remove_file(&path).ok();
    }

    #[test]
    fn decode_bytes_uses_parallel_workers_for_pcm_and_honors_explicit_workers() {
        let payload: Vec<u8> = (0u32..32_768).map(|i| (i % 251) as u8).collect();
        let bytes = sol_file(0x0D, 12, 22050, 0x04, payload.len() as u64, &payload);
        let single = decode_bytes_with_workers(&bytes, PcmEndianness::LittleEndian, 1, 0, None)
            .expect("single");
        let explicit = decode_bytes_with_workers(&bytes, PcmEndianness::LittleEndian, 3, 0, None)
            .expect("explicit");
        let auto = decode_bytes(&bytes, PcmEndianness::LittleEndian).expect("auto");
        assert_eq!(single.samples, explicit.samples);
        assert_eq!(single.samples, auto.samples);
        assert_eq!(single.workers_used, 1);
        assert!(explicit.workers_used >= 2 && explicit.workers_used <= 3);
        if crate::memory_budget::host_cpu_cores() > 1 {
            assert!(
                auto.workers_used >= 2,
                "decode_bytes should decode PCM in parallel when multiple cores exist"
            );
        }
        // DPCM remains sequential regardless of worker request.
        let dpcm_bytes = sol_file(0x0D, 12, 22050, 0x01, 4096, &[0x37; 4096]);
        let dpcm = decode_bytes_with_workers(&dpcm_bytes, PcmEndianness::LittleEndian, 4, 0, None)
            .expect("dpcm");
        assert_eq!(dpcm.workers_used, 1);
    }

    #[test]
    fn decode_file_reports_cancellation() {
        let path = std::env::temp_dir().join("sol-audio-cancel-check.sol");
        fs::write(&path, sol_file(0x0D, 12, 22050, 0x00, 64, &[0x80; 64])).expect("write");
        let cancel = AtomicBool::new(true);
        let err =
            decode_file(&path, PcmEndianness::LittleEndian, 4, 0, &cancel).expect_err("cancelled");
        assert!(err.contains("cancelled"), "{err}");
        fs::remove_file(&path).ok();
    }
}
