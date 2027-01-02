//! Streaming faststart ISO/IEC 14496-12 MP4 writer with playback-only metadata.
//!
//! Samples are written to a scratch file as they are produced, so a feature
//! length rip never has to fit in memory. On finish the writer lays the file
//! out as `ftyp` -> `moov` -> `mdat`, which is the faststart arrangement that
//! lets a player start reading before the whole file has arrived.
//!
//! The writer carries H.264 video in `avc1`/`avcC`, AAC-LC audio in
//! `mp4a`/`esds` and bit-exact AC-3 audio in `ac-3`/`dac3`. It writes no
//! creation date, no tool name and no geodata, and it places chapters in the
//! Nero `chpl` box that players understand.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use super::h264::{strip_non_playback_sei, verify_avcc_sample_clean};
use super::metadata::verify_clean_metadata;
use super::types::{MarkerKind, MarkerSpan, MediaTags};
use disc_library::memory_budget::{AccountedVec, BudgetLease};

type R<T> = Result<T, String>;

#[path = "mp4/timed_text.rs"]
mod timed_text;
pub(crate) use timed_text::append_timed_text;

#[path = "mp4_soundtrack.rs"]
pub mod soundtrack;

/// Container brand written into the leading `ftyp` box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mp4Brand {
    /// Standard ISO Base Media (`isom` / `mp41`).
    Isom,
    /// Apple audio container (`M4A ` / `mp42`).
    M4a,
    /// QuickTime movie container (`qt  `).
    QuickTime,
}

/// The depth of uncompressed PCM sound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
// The test harnesses that compile this module on their own do not write
// uncompressed sound, so the depth is unused in a test build.
#[cfg_attr(test, allow(dead_code))]
pub enum PcmDepth {
    /// Sixteen bit signed integer samples, written as `sowt`.
    Bits16,
    /// Twenty four bit signed integer samples, written as `in24`.
    Bits24,
    /// Thirty two bit signed integer samples, written as `in32`.
    Bits32,
    /// Thirty two bit IEEE 754 floating-point samples, written as `fl32`.
    Float32,
    /// Sixty four bit IEEE 754 floating-point samples, written as `fl64`.
    Float64,
}

impl PcmDepth {
    /// How many bits one sample of this depth holds.
    #[cfg_attr(test, allow(dead_code))]
    pub fn bits(self) -> u16 {
        match self {
            Self::Bits16 => 16,
            Self::Bits24 => 24,
            Self::Bits32 | Self::Float32 => 32,
            Self::Float64 => 64,
        }
    }
}

/// The byte order belongs to the sound sample entry, not to the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcmOrder {
    Little,
    Big,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcmFormat {
    pub entry: &'static [u8; 4],
    pub depth: PcmDepth,
    pub order: PcmOrder,
}

// First entry of each depth is the canonical MOV output format.
const PCM_FORMATS: &[PcmFormat] = &[
    PcmFormat {
        entry: b"sowt",
        depth: PcmDepth::Bits16,
        order: PcmOrder::Little,
    },
    PcmFormat {
        entry: b"twos",
        depth: PcmDepth::Bits16,
        order: PcmOrder::Big,
    },
    PcmFormat {
        entry: b"in24",
        depth: PcmDepth::Bits24,
        order: PcmOrder::Big,
    },
    PcmFormat {
        entry: b"in32",
        depth: PcmDepth::Bits32,
        order: PcmOrder::Big,
    },
    PcmFormat {
        entry: b"fl32",
        depth: PcmDepth::Float32,
        order: PcmOrder::Big,
    },
    PcmFormat {
        entry: b"fl64",
        depth: PcmDepth::Float64,
        order: PcmOrder::Big,
    },
];

impl PcmFormat {
    pub fn output(depth: PcmDepth) -> Self {
        *PCM_FORMATS
            .iter()
            .find(|fmt| fmt.depth == depth)
            .expect("PCM depth")
    }

    fn from_entry(code: &[u8; 4], children: &[u8]) -> Option<Self> {
        let mut fmt = *PCM_FORMATS.iter().find(|fmt| fmt.entry == code)?;
        if matches!(
            fmt.depth,
            PcmDepth::Bits24 | PcmDepth::Bits32 | PcmDepth::Float32 | PcmDepth::Float64
        ) {
            // QuickTime stores enda either directly or under wave.
            let enda = find_box(children, b"enda")
                .or_else(|| find_box(children, b"wave").and_then(|wave| find_box(wave, b"enda")));
            if let Some(flag) = enda {
                fmt.order = match flag {
                    [0, 0] => PcmOrder::Big,
                    [0, 1] => PcmOrder::Little,
                    _ => return None,
                };
            }
        }
        Some(fmt)
    }

    pub fn decode(self, raw: &[u8], channels: usize, samples: &mut Vec<f32>) -> R<()> {
        let width = usize::from(self.depth.bits() / 8);
        if channels == 0 || raw.len() % (channels * width) != 0 {
            return Err("PCM data ends in a partial sample frame".into());
        }
        samples.extend(raw.chunks_exact(width).map(|b| {
            match (self.depth, self.order) {
                (PcmDepth::Bits16, PcmOrder::Little) => {
                    f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0
                }
                (PcmDepth::Bits16, PcmOrder::Big) => {
                    f32::from(i16::from_be_bytes([b[0], b[1]])) / 32768.0
                }
                // Left-align before the arithmetic shift to extend the sign.
                (PcmDepth::Bits24, PcmOrder::Little) => {
                    (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8388608.0
                }
                (PcmDepth::Bits24, PcmOrder::Big) => {
                    (i32::from_be_bytes([b[0], b[1], b[2], 0]) >> 8) as f32 / 8388608.0
                }
                (PcmDepth::Bits32, PcmOrder::Little) => {
                    (f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 2147483648.0) as f32
                }
                (PcmDepth::Bits32, PcmOrder::Big) => {
                    (f64::from(i32::from_be_bytes([b[0], b[1], b[2], b[3]])) / 2147483648.0) as f32
                }
                (PcmDepth::Float32, PcmOrder::Little) => {
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
                }
                (PcmDepth::Float32, PcmOrder::Big) => f32::from_be_bytes([b[0], b[1], b[2], b[3]]),
                (PcmDepth::Float64, PcmOrder::Little) => {
                    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
                }
                (PcmDepth::Float64, PcmOrder::Big) => {
                    f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
                }
            }
        }));
        Ok(())
    }

    pub fn decode_f64(self, raw: &[u8], channels: usize, samples: &mut Vec<f64>) -> R<()> {
        let width = usize::from(self.depth.bits() / 8);
        if channels == 0 || raw.len() % (channels * width) != 0 {
            return Err("PCM data ends in a partial sample frame".into());
        }
        samples.extend(raw.chunks_exact(width).map(|b| {
            match (self.depth, self.order) {
                (PcmDepth::Bits16, PcmOrder::Little) => {
                    f64::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0
                }
                (PcmDepth::Bits16, PcmOrder::Big) => {
                    f64::from(i16::from_be_bytes([b[0], b[1]])) / 32768.0
                }
                (PcmDepth::Bits24, PcmOrder::Little) => {
                    f64::from(i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) / 8388608.0
                }
                (PcmDepth::Bits24, PcmOrder::Big) => {
                    f64::from(i32::from_be_bytes([b[0], b[1], b[2], 0]) >> 8) / 8388608.0
                }
                (PcmDepth::Bits32, PcmOrder::Little) => {
                    f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 2147483648.0
                }
                (PcmDepth::Bits32, PcmOrder::Big) => {
                    f64::from(i32::from_be_bytes([b[0], b[1], b[2], b[3]])) / 2147483648.0
                }
                (PcmDepth::Float32, PcmOrder::Little) => {
                    f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                }
                (PcmDepth::Float32, PcmOrder::Big) => {
                    f64::from(f32::from_be_bytes([b[0], b[1], b[2], b[3]]))
                }
                (PcmDepth::Float64, PcmOrder::Little) => {
                    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                }
                (PcmDepth::Float64, PcmOrder::Big) => {
                    f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                }
            }
        }));
        Ok(())
    }

    fn encode(self, samples: &[f32], bytes: &mut Vec<u8>) {
        for &sample in samples {
            match (self.depth, self.order) {
                (PcmDepth::Float32, PcmOrder::Little) => bytes.extend(sample.to_le_bytes()),
                (PcmDepth::Float32, PcmOrder::Big) => bytes.extend(sample.to_be_bytes()),
                (PcmDepth::Float64, PcmOrder::Little) => {
                    bytes.extend(f64::from(sample).to_le_bytes())
                }
                (PcmDepth::Float64, PcmOrder::Big) => bytes.extend(f64::from(sample).to_be_bytes()),
                _ => {
                    let n = self.depth.quantize(sample);
                    match (self.depth, self.order) {
                        (PcmDepth::Bits16, PcmOrder::Little) => {
                            bytes.extend((n as i16).to_le_bytes())
                        }
                        (PcmDepth::Bits16, PcmOrder::Big) => bytes.extend((n as i16).to_be_bytes()),
                        (PcmDepth::Bits24, PcmOrder::Little) => {
                            bytes.extend_from_slice(&n.to_le_bytes()[..3])
                        }
                        (PcmDepth::Bits24, PcmOrder::Big) => {
                            bytes.extend_from_slice(&n.to_be_bytes()[1..])
                        }
                        (PcmDepth::Bits32, PcmOrder::Little) => {
                            bytes.extend_from_slice(&n.to_le_bytes())
                        }
                        (PcmDepth::Bits32, PcmOrder::Big) => {
                            bytes.extend_from_slice(&n.to_be_bytes())
                        }
                        (PcmDepth::Float32 | PcmDepth::Float64, _) => unreachable!(),
                    }
                }
            }
        }
    }

    pub fn encode_f64(self, samples: &[f64], bytes: &mut Vec<u8>) {
        for &sample in samples {
            match (self.depth, self.order) {
                (PcmDepth::Float64, PcmOrder::Little) => bytes.extend(sample.to_le_bytes()),
                (PcmDepth::Float64, PcmOrder::Big) => bytes.extend(sample.to_be_bytes()),
                (PcmDepth::Float32, PcmOrder::Little) => {
                    bytes.extend((sample as f32).to_le_bytes())
                }
                (PcmDepth::Float32, PcmOrder::Big) => bytes.extend((sample as f32).to_be_bytes()),
                _ => {
                    let n = self.depth.quantize_f64(sample);
                    match (self.depth, self.order) {
                        (PcmDepth::Bits16, PcmOrder::Little) => {
                            bytes.extend((n as i16).to_le_bytes())
                        }
                        (PcmDepth::Bits16, PcmOrder::Big) => bytes.extend((n as i16).to_be_bytes()),
                        (PcmDepth::Bits24, PcmOrder::Little) => {
                            bytes.extend_from_slice(&n.to_le_bytes()[..3])
                        }
                        (PcmDepth::Bits24, PcmOrder::Big) => {
                            bytes.extend_from_slice(&n.to_be_bytes()[1..])
                        }
                        (PcmDepth::Bits32, PcmOrder::Little) => {
                            bytes.extend_from_slice(&n.to_le_bytes())
                        }
                        (PcmDepth::Bits32, PcmOrder::Big) => {
                            bytes.extend_from_slice(&n.to_be_bytes())
                        }
                        (PcmDepth::Float32 | PcmDepth::Float64, _) => unreachable!(),
                    }
                }
            }
        }
    }
}

impl PcmDepth {
    /// Full-scale powers of two make every signed 16/24/32-bit sample round-trip.
    pub fn quantize(self, sample: f32) -> i32 {
        self.quantize_f64(f64::from(sample))
    }

    /// Full-precision quantization directly from `f64` without `f32` downcast.
    /// QuickTime File Format (`sowt`/`twos`/`in24`/`in32`): signed two's-complement
    /// N-bit integer PCM sample range [-2^(N-1), 2^(N-1) - 1].
    pub fn quantize_f64(self, sample: f64) -> i32 {
        if !sample.is_finite() {
            return 0;
        }
        match self {
            Self::Bits16 => ((sample * 32768.0).round() as i64).clamp(-32768, 32767) as i32,
            Self::Bits24 => ((sample * 8388608.0).round() as i64).clamp(-8388608, 8388607) as i32,
            Self::Bits32 | Self::Float32 | Self::Float64 => ((sample * 2147483648.0).round() as i64)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        }
    }
}

impl From<u16> for PcmDepth {
    fn from(bits: u16) -> Self {
        if bits >= 24 {
            Self::Bits24
        } else {
            Self::Bits16
        }
    }
}

/// The audio codec carried by one output track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioCodec {
    /// AAC-LC with the given 2-byte ISO 14496-3 AudioSpecificConfig.
    Aac { audio_specific_config: [u8; 2] },
    /// Raw AC-3 syncframes passed through without re-encoding.
    Ac3,
    /// Apple Lossless (ALAC) with the 24-byte `ALACSpecificConfig` magic cookie.
    Alac { magic_cookie: Vec<u8> },
    /// Uncompressed integer PCM in a QuickTime sound sample entry (`sowt` 16-bit LE or `in24` 24-bit BE).
    ///
    /// The mezzanine formats carry uncompressed sound, so the samples are
    /// written exactly as they are decoded.
    #[cfg_attr(test, allow(dead_code))]
    Pcm { depth: PcmDepth },
}

/// Everything the writer needs to know about one audio track.
#[derive(Debug, Clone)]
pub struct AudioTrackSpec {
    pub name: String,
    pub language_iso639_2: [u8; 3],
    pub sample_rate: u32,
    pub channels: u16,
    pub codec: AudioCodec,
}

impl AudioTrackSpec {
    pub fn aac(
        name: impl Into<String>,
        language_iso639_2: [u8; 3],
        sample_rate: u32,
        channels: u16,
        audio_specific_config: [u8; 2],
    ) -> Self {
        Self {
            name: name.into(),
            language_iso639_2,
            sample_rate,
            channels,
            codec: AudioCodec::Aac {
                audio_specific_config,
            },
        }
    }

    pub fn ac3(
        name: impl Into<String>,
        language_iso639_2: [u8; 3],
        sample_rate: u32,
        channels: u16,
    ) -> Self {
        Self {
            name: name.into(),
            language_iso639_2,
            sample_rate,
            channels,
            codec: AudioCodec::Ac3,
        }
    }

    pub fn alac(
        name: impl Into<String>,
        language_iso639_2: [u8; 3],
        sample_rate: u32,
        channels: u16,
        magic_cookie: Vec<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            language_iso639_2,
            sample_rate,
            channels,
            codec: AudioCodec::Alac { magic_cookie },
        }
    }

    /// Uncompressed integer sound, 16 or 24 bits per sample.
    #[cfg_attr(test, allow(dead_code))]
    pub fn pcm(
        name: impl Into<String>,
        language_iso639_2: [u8; 3],
        sample_rate: u32,
        channels: u16,
        depth: impl Into<PcmDepth>,
    ) -> Self {
        Self {
            name: name.into(),
            language_iso639_2,
            sample_rate,
            channels,
            codec: AudioCodec::Pcm {
                depth: depth.into(),
            },
        }
    }

    fn is_ac3(&self) -> bool {
        matches!(self.codec, AudioCodec::Ac3)
    }
}

/// Subtitle track encoding inside MP4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleFormat {
    /// DVD VobSub (`subp` / `mp4s`).
    VobSub,
    /// 3GPP / QuickTime timed text (`sbtl` / `tx3g`).
    Tx3g,
}

/// Everything the writer needs to know about one selectable subtitle track.
#[derive(Debug, Clone)]
pub struct SubtitleTrackSpec {
    pub name: String,
    pub language_iso639_2: [u8; 3],
    pub width: u32,
    pub height: u32,
    /// 16-color YUV CLUT palette (16 × 4 bytes `00 Y Cr Cb`) from the DVD PGC.
    pub palette_yuv: [u8; 64],
    /// Whether this subtitle track is enabled by default in players.
    pub enabled: bool,
}

struct SubtitleState {
    spec: SubtitleTrackSpec,
    format: SubtitleFormat,
    sizes: AccountedVec<u32>,
    durations: AccountedVec<u32>,
    cursor_ms: u64,
    len_rel: u64,
}

/// A sanitized audio track descriptor extracted from a source MP4 `moov` box
/// so picture-only edits can declare and remux only the soundtracks they keep
/// without retaining the full source `moov` buffer during video encoding.
pub struct SourceAudioTrack {
    name: String,
    language: [u8; 3],
    timescale: u32,
    alternate_group: u16,
    enabled: bool,
    start_delay_ms: u64,
    media_start: u64,
    entry: AccountedVec<u8>,
}

/// Extract sanitized audio sample descriptions from a source MP4 `moov` box.
///
/// Rebuilding them as AAC would lose extended decoder configurations, PCM byte
/// order, and codecs that can be remuxed without an encoder. Callers can hold
/// these compact descriptors across a video pass and declare only the tracks
/// that survive trimming via [`Mp4Writer::add_source_audio_track`].
pub fn extract_source_audio(
    moov: &[u8],
    tracks: &[Mp4Track],
    yolo: bool,
) -> R<Vec<SourceAudioTrack>> {
    let mut audio = tracks.iter().filter(|t| t.is_audio());
    let mut extracted = Vec::new();
    for (code, (start, end)) in iter_boxes(moov) {
        if &code != b"trak" {
            continue;
        }
        let Some(mdia) = find_box(&moov[start..end], b"mdia") else { continue };
        if find_box(mdia, b"hdlr").and_then(|h| h.get(8..12)) != Some(b"soun") {
            continue;
        }
        let track = audio.next().ok_or("Cannot read all source audio tracks")?;
        let stsd = find_box(mdia, b"minf")
            .and_then(|m| find_box(m, b"stbl"))
            .and_then(|s| find_box(s, b"stsd"))
            .ok_or("Missing audio format")?;
        // ISO/IEC 14496-12 §8.4.2 (`mdhd` timescale >= 1) and §8.5.2 (`stsd` entry_count == 1).
        if track.timescale == 0 || stsd.get(4..8) != Some(&1u32.to_be_bytes()) {
            return Err("A sound track needs a valid clock and a single sample description".into());
        }
        // ISO/IEC 14496-12 §8.6.6 (`elst` version 1): `media_time` is signed int(64) (`<= i64::MAX`).
        if track.media_start > i64::MAX as u64 {
            return Err("Audio start exceeds the media clock".into());
        }
        let (kind, (a, b)) = iter_boxes(&stsd[8..]).next().ok_or("Invalid audio format")?;
        let body = &stsd[8 + a..8 + b];
        // ISO/IEC 14496-12 §12.2.3: base AudioSampleEntry header is 28 bytes.
        if body.len() < 28 || &kind == b"enca" {
            return Err("Cannot copy an incomplete or protected audio format".into());
        }
        let mut entry = AccountedVec::try_with_exact_capacity(
            8 + body.len(), "mp4_writer:audio_entry", "audio format", yolo,
        )?;
        let entry_start = begin_box_into(&mut entry, &kind)?;
        // Keep sound fields and playback extensions, omitting the old
        // data reference, vendor ID and any embedded user metadata.
        // ISO/IEC 14496-12 §12.2.3 / Apple QuickTime SoundSampleDescription:
        // v0 header = 28 bytes, v1 = 44 bytes, v2 = 64 bytes.
        let header_len = match u16::from_be_bytes([body[8], body[9]]) {
            1 => 44,
            2 => 64,
            _ => 28,
        };
        let header = body.get(..header_len).ok_or("Incomplete audio description")?;
        entry.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1])?;
        entry.extend_from_slice(&header[8..12])?;
        entry.extend_from_slice(&[0; 4])?;
        entry.extend_from_slice(&header[16..])?;
        let extensions = &body[header_len..];
        let mut offset = 0;
        for (tag, (_, end)) in iter_boxes(extensions) {
            if !super::metadata::FORBIDDEN_MP4_BOXES.contains(&&tag)
                && !matches!(&tag, b"udta" | b"meta")
            {
                entry.extend_from_slice(&extensions[offset..end])?;
            }
            offset = end;
        }
        // Some sound formats include an unboxed decoder configuration.
        entry.extend_from_slice(&extensions[offset..])?;
        end_box_into(&mut entry, entry_start)?;
        let name = if super::metadata::looks_like_provenance(&track.name) {
            String::new()
        } else {
            track.name.clone()
        };
        extracted.push(SourceAudioTrack {
            name,
            language: track.language,
            timescale: track.timescale,
            alternate_group: track.alternate_group,
            enabled: track.enabled,
            start_delay_ms: track.start_delay_ms,
            media_start: track.media_start,
            entry,
        });
    }
    if audio.next().is_some() {
        return Err("Missing audio sample description".into());
    }
    Ok(extracted)
}

enum AudioEntry {
    Encoded { codec: AudioCodec, channels: u16 },
    Copied(AccountedVec<u8>),
}

struct AudioState {
    name: String,
    language: [u8; 3],
    timescale: u32,
    alternate_group: u16,
    entry: AudioEntry,
    extended_aac_config: Option<Vec<u8>>,
    sizes: AccountedVec<u32>,
    durations: AccountedVec<u32>,
    media_start: u64,
    samples_per_channel: u32,
    header: Vec<u8>,
    len_rel: u64,
    /// The silence the track holds before its first sample, in samples of one
    /// channel. A track that starts later than the picture holds this much
    /// silence so the two stay together.
    /// Offset in milliseconds to hold this audio track back via ISO BMFF `edts`/`elst`.
    lead_ms: u64,
    /// Optional explicit default/enabled override (`tkhd` bit 0).
    default_override: Option<bool>,
}

/// Preserve the rational picture rate while making an edit-list start
/// exactly representable on the track clock.
pub fn delayed_rate(numerator: u32, denominator: u32, delay_ms: u64) -> R<(u32, u32)> {
    let mut a = 1000u32;
    let mut b = ((delay_ms % 1000) * u64::from(numerator) % 1000) as u32;
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let factor = 1000 / a;
    Ok((
        numerator
            .checked_mul(factor)
            .ok_or("Delayed picture clock overflow")?,
        denominator
            .checked_mul(factor)
            .ok_or("Delayed picture interval overflow")?,
    ))
}

struct VideoState {
    delay_ms: u32,
    sizes: AccountedVec<u32>,
    keyframes: AccountedVec<u32>,
    /// The time each picture lasts, in the units of the media clock.
    ///
    /// An empty list means every picture lasts the same time, which is the
    /// usual case. A title whose clock changes while it runs carries the
    /// time of every picture here, so the file plays at the speed the disc
    /// was recorded at.
    durations: AccountedVec<u32>,
    /// The composition offset of every sample, in frames, in decode order.
    ///
    /// A negative offset means the picture is shown before the sample that
    /// carries it is decoded, which is what a B picture does.
    composition_offsets: AccountedVec<i32>,
}

/// The length of one video sample in the media timescale.
///
/// The timescale of the video track is the frame rate times a thousand, so
/// every sample lasts exactly this many ticks.
const VIDEO_SAMPLE_DELTA: u32 = 1000;

/// Writes an MP4 file sample by sample.
///
/// Every track collects its samples in a scratch file of its own, so the
/// finished file can place the tracks in a fixed order no matter in which
/// order the samples arrive.
pub struct Mp4Writer {
    target: PathBuf,
    output_file: Option<File>,
    scratches: Vec<PathBuf>,
    video_scratch: PathBuf,
    video_file: Option<BufWriter<File>>,
    audio_scratch: Vec<PathBuf>,
    audio_files: Vec<Option<BufWriter<File>>>,
    subtitle_scratch: Vec<PathBuf>,
    subtitle_files: Vec<Option<BufWriter<File>>>,
    width: u32,
    height: u32,
    fps: u32,
    picture_rate: Option<(u32, u32)>,
    brand: Mp4Brand,
    video_fourcc: [u8; 4],
    video_config_fourcc: [u8; 4],
    video_sample_depth: u16,
    field_order: Option<(u8, u8)>,
    pixel_aspect: Option<(u32, u32)>,
    color_nclx: Option<(u16, u16, u16, bool)>,
    color_icc: Option<Vec<u8>>,
    /// The boxes of the visual sample entry that carry the high dynamic
    /// range signalling of the picture.
    hdr_boxes: Vec<([u8; 4], Vec<u8>)>,
    avcc_record: Vec<u8>,
    /// False when the visual sample entry carries no configuration box.
    ///
    /// The mezzanine codecs (ProRes, DNxHR) describe themselves inside the
    /// frame itself, so their sample entry holds no child box at all.
    video_has_config: bool,
    video: VideoState,
    audio: Vec<AudioState>,
    subtitles: Vec<SubtitleState>,
    tags: MediaTags,
    custom_ilst_body: Option<Vec<u8>>,
    chapters: Vec<MarkerSpan>,
    quicktime_brand: bool,
    exclusive: bool,
    /// The XMP document appended after the last sample payload, described by
    /// an item location in the movie header.
    xmp: Vec<u8>,
    spherical_boxes: Vec<u8>,
    yolo: bool,
}

impl Mp4Writer {
    /// Start a new MP4 or QuickTime `.mov` file. The scratch files beside the
    /// target collect the sample payload until the header is known.
    pub fn create(
        target: &Path,
        width: u32,
        height: u32,
        fps: u32,
        tags: &MediaTags,
        chapters: &[MarkerSpan],
    ) -> R<Self> {
        Self::create_with_policy(target, None, width, height, fps, tags, chapters, false)
    }

    /// Start a new MP4 file using an already exclusively-opened output file
    /// descriptor so finalization writes directly into it without reopening
    /// `target` by path (preventing TOCTOU overwrites and symlink clobbers).
    pub fn create_with_file(
        target: &Path,
        output_file: File,
        width: u32,
        height: u32,
        fps: u32,
        tags: &MediaTags,
        chapters: &[MarkerSpan],
    ) -> R<Self> {
        Self::create_with_policy(
            target,
            Some(output_file),
            width,
            height,
            fps,
            tags,
            chapters,
            true,
        )
    }

    /// Start a new MP4 or QuickTime `.mov` file that refuses any pre-existing
    /// target path or symlink (`create_new`) and preserves exact source audio
    /// track order.
    pub fn create_exclusive(
        target: &Path,
        width: u32,
        height: u32,
        fps: u32,
        tags: &MediaTags,
        chapters: &[MarkerSpan],
    ) -> R<Self> {
        match std::fs::symlink_metadata(target) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "Refusing to write through symbolic link output path: {}",
                        target.display()
                    ));
                }
                return Err(format!(
                    "Refusing to overwrite existing output path: {}",
                    target.display()
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!(
                    "Cannot inspect output path {}: {e}",
                    target.display()
                ))
            }
        }
        Self::create_with_policy(target, None, width, height, fps, tags, chapters, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_with_policy(
        target: &Path,
        mut output_file: Option<File>,
        width: u32,
        height: u32,
        fps: u32,
        tags: &MediaTags,
        chapters: &[MarkerSpan],
        exclusive: bool,
    ) -> R<Self> {
        let quicktime_brand = target
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mov"));
        if let Some(ref mut file) = output_file {
            let initial_brand = if quicktime_brand {
                Mp4Brand::QuickTime
            } else {
                Mp4Brand::Isom
            };
            let ftyp = build_ftyp(initial_brand, b"avc1");
            file.write_all(&ftyp)
                .and_then(|_| file.flush())
                .map_err(|e| format!("Cannot write the initial file header: {e}"))?;
        }
        let (video_scratch, scratch_file) = open_unique_scratch_file(target, "video")?;
        Ok(Self {
            target: target.to_path_buf(),
            output_file,
            scratches: vec![video_scratch.clone()],
            video_scratch,
            video_file: Some(BufWriter::new(scratch_file)),
            audio_scratch: Vec::new(),
            audio_files: Vec::new(),
            subtitle_scratch: Vec::new(),
            subtitle_files: Vec::new(),
            width,
            height,
            fps: fps.max(1),
            picture_rate: None,
            brand: if quicktime_brand {
                Mp4Brand::QuickTime
            } else {
                Mp4Brand::Isom
            },
            video_fourcc: *b"avc1",
            video_config_fourcc: *b"avcC",
            video_sample_depth: 0x0018,
            field_order: None,
            pixel_aspect: None,
            color_nclx: None,
            color_icc: None,
            hdr_boxes: Vec::new(),
            avcc_record: Vec::new(),
            video_has_config: true,
            video: VideoState {
                delay_ms: 0,
                sizes: AccountedVec::new("mp4_writer:video_sizes", false),
                keyframes: AccountedVec::new("mp4_writer:video_keyframes", false),
                durations: AccountedVec::new("mp4_writer:video_durations", false),
                composition_offsets: AccountedVec::new(
                    "mp4_writer:video_composition_offsets",
                    false,
                ),
            },
            audio: Vec::new(),
            subtitles: Vec::new(),
            tags: tags.clone(),
            custom_ilst_body: None,
            chapters: chapters.to_vec(),
            quicktime_brand,
            exclusive,
            xmp: Vec::new(),
            spherical_boxes: Vec::new(),
            yolo: false,
        })
    }

    /// Supply the XMP document stored as one metadata item at the end of the
    /// media payload. The writer describes its location in the movie header.
    pub fn set_xmp(&mut self, xmp: Vec<u8>) {
        self.xmp = xmp;
    }

    /// Stereoscopic and spherical boxes belonging to this visual sample entry.
    pub fn set_spherical_boxes(&mut self, boxes: Vec<u8>) {
        self.spherical_boxes = boxes;
    }

    /// Configure whether this writer lifts software R16 memory budget caps
    /// (YOLO mode) while preserving fallible allocation guards.
    pub fn set_yolo(&mut self, yolo: bool) -> R<()> {
        self.yolo = yolo;
        self.video.sizes.set_yolo(yolo)?;
        self.video.keyframes.set_yolo(yolo)?;
        self.video.durations.set_yolo(yolo)?;
        self.video.composition_offsets.set_yolo(yolo)?;
        for state in &mut self.audio {
            state.sizes.set_yolo(yolo)?;
            state.durations.set_yolo(yolo)?;
        }
        for state in &mut self.subtitles {
            state.sizes.set_yolo(yolo)?;
            state.durations.set_yolo(yolo)?;
        }
        Ok(())
    }

    /// Supply the `avcC` decoder configuration record for the H.264 track.
    pub fn set_video_config(&mut self, avcc_record: Vec<u8>) {
        self.video_has_config = true;
        self.video_fourcc = *b"avc1";
        self.video_config_fourcc = *b"avcC";
        self.avcc_record = avcc_record;
    }

    /// Supply pre-encoded `ilst` item bytes (such as artist, album, lyrics,
    /// and cover art) to be written directly inside `moov/udta/meta/ilst`
    /// during [`Self::finish`] without a second full-file pass.
    pub fn set_custom_ilst_body(&mut self, ilst_body: Vec<u8>) {
        if ilst_body.is_empty() {
            self.custom_ilst_body = None;
        } else {
            self.custom_ilst_body = Some(ilst_body);
        }
    }

    /// Supply a custom visual sample entry fourcc (`avc1` / `hvc1`), its
    /// configuration box fourcc (`avcC` / `hvcC`), and raw configuration bytes.
    ///
    /// An empty configuration record means the sample entry carries no
    /// configuration box, which is how the mezzanine codecs are written.
    pub fn set_video_codec(
        &mut self,
        sample_fourcc: [u8; 4],
        config_fourcc: [u8; 4],
        config_record: Vec<u8>,
    ) {
        self.video_has_config = !config_record.is_empty();
        self.video_fourcc = sample_fourcc;
        self.video_config_fourcc = config_fourcc;
        self.avcc_record = config_record;
    }

    /// Override the visual sample entry bit-depth field (default `0x0018` = 24-bit RGB;
    /// `0x0030` = 48-bit for 16-bit-per-channel PNG frames in QuickTime `.mov`).
    pub fn set_video_sample_depth(&mut self, depth: u16) {
        self.video_sample_depth = depth;
    }

    /// Carry the field count and temporal ordering of a captured picture.
    pub fn set_field_order(&mut self, fields: u8, ordering: u8) {
        self.field_order = Some((fields, ordering));
    }

    /// Supply an ISO BMFF `pasp` pixel aspect ratio box for the video track.
    pub fn set_pixel_aspect(&mut self, h_spacing: u32, v_spacing: u32) {
        if h_spacing > 0 && v_spacing > 0 {
            self.pixel_aspect = Some((h_spacing, v_spacing));
        }
    }

    /// Select the container brand written into the leading `ftyp` box (`isom`, `M4A `, or `qt  `).
    pub fn set_brand(&mut self, brand: Mp4Brand) {
        self.brand = brand;
    }

    /// Supply ISO BMFF `colr` (`nclx`) colourimetry metadata for the video track.
    pub fn set_color_info(&mut self, primaries: u16, transfer: u16, matrix: u16, full_range: bool) {
        self.color_nclx = Some((primaries, transfer, matrix, full_range));
    }

    /// Supply an ISO BMFF `colr` (`rICC`) ICC colour profile for the video track.
    pub fn set_color_icc(&mut self, icc: Vec<u8>) {
        self.color_icc = if icc.is_empty() { None } else { Some(icc) };
    }

    /// Carry the high dynamic range signalling of a picture into the file.
    ///
    /// The boxes are the ones the standard defines for the signalling of a
    /// picture: the colour description, the mastering display colour volume,
    /// the content light level and the HDR configuration records (`dvcC`/`dvvC`).
    /// They are written into the visual sample entry, so a player reads the
    /// light of the picture from the file itself.
    pub fn set_hdr_boxes(&mut self, boxes: Vec<([u8; 4], Vec<u8>)>) {
        self.hdr_boxes = boxes;
    }

    /// Preserve a rational source picture rate in the MP4 media clock.
    pub fn set_picture_rate(&mut self, numerator: u32, denominator: u32) -> R<()> {
        if numerator == 0 || denominator == 0 {
            return Err("The picture rate is invalid".into());
        }
        self.picture_rate = Some((numerator, denominator));
        Ok(())
    }

    /// Declare an audio track. Every track must be declared before the first
    /// sample is written.
    pub fn add_audio(&mut self, spec: AudioTrackSpec) -> usize {
        self.add_audio_entry(
            spec.name, spec.language_iso639_2, spec.sample_rate, 1,
            AudioEntry::Encoded { codec: spec.codec, channels: spec.channels },
        )
    }

    /// Declare one previously extracted source audio track.
    pub fn add_source_audio_track(&mut self, source: SourceAudioTrack) -> R<usize> {
        let index = self.add_audio_entry(
            source.name,
            source.language,
            source.timescale,
            source.alternate_group,
            AudioEntry::Copied(source.entry),
        );
        self.set_audio_default(index, source.enabled);
        self.set_audio_lead_ms(index, source.start_delay_ms);
        self.set_audio_media_start(index, source.media_start)?;
        Ok(index)
    }

    /// Retain the sample descriptions of a picture-only edit. Rebuilding
    /// them as AAC would lose extended decoder configurations, PCM byte
    /// order and codecs that can be remuxed without an encoder.
    pub fn add_source_audio(&mut self, moov: &[u8], tracks: &[Mp4Track]) -> R<Vec<usize>> {
        let extracted = extract_source_audio(moov, tracks, self.yolo)?;
        let mut indices = Vec::with_capacity(extracted.len());
        for source in extracted {
            indices.push(self.add_source_audio_track(source)?);
        }
        Ok(indices)
    }

    fn add_audio_entry(
        &mut self, name: String, language: [u8; 3], timescale: u32,
        alternate_group: u16, entry: AudioEntry,
    ) -> usize {
        let index = self.audio.len();
        match open_unique_scratch_file(&self.target, &format!("audio{index}")) {
            Ok((scratch, file)) => {
                self.audio_files.push(Some(BufWriter::new(file)));
                self.audio_scratch.push(scratch.clone());
                self.scratches.push(scratch);
            }
            Err(_) => {
                // The track cannot be written, so it is left empty and the
                // write of its samples reports the failure.
                self.audio_files.push(None);
                self.audio_scratch.push(PathBuf::new());
            }
        }
        let yolo = self.yolo;
        // An AAC-LC access unit is an entire frame of 1024 PCM samples.
        // Explicit per-packet durations and set_audio_frame_samples still win.
        let samples_per_channel = match &entry {
            AudioEntry::Encoded { codec: AudioCodec::Aac { .. }, .. } => 1024,
            AudioEntry::Encoded { codec: AudioCodec::Ac3, .. } => 1536,
            _ => 0,
        };
        self.audio.push(AudioState {
            name,
            language,
            timescale,
            alternate_group,
            entry,
            extended_aac_config: None,
            sizes: AccountedVec::new("mp4_writer:audio_sizes", yolo),
            durations: AccountedVec::new("mp4_writer:audio_durations", yolo),
            media_start: 0,
            samples_per_channel,
            header: Vec::new(),
            len_rel: 0,
            lead_ms: 0,
            default_override: None,
        });
        index
    }

    /// Keep the complete AudioSpecificConfig when rewrapping encoded packets,
    /// including any explicit frequency or spectral replication extension.
    pub fn set_aac_config(&mut self, track: usize, config: &[u8]) -> R<()> {
        let state = self.audio.get_mut(track).ok_or("Unknown audio track")?;
        let AudioEntry::Encoded {
            codec:
                AudioCodec::Aac {
                    audio_specific_config,
                },
            ..
        } = &state.entry
        else {
            return Err("An AAC configuration requires an AAC track".into());
        };
        if !config.starts_with(audio_specific_config) {
            return Err("AAC configuration disagrees with the track".into());
        }
        // The enclosing ES_Descriptor length uses four seven-bit groups.
        if config.len() + 29 > 0x0fff_ffff {
            return Err("AAC configuration exceeds its descriptor".into());
        }
        state.extended_aac_config = (config.len() > 2).then(|| config.to_vec());
        Ok(())
    }

    /// Explicitly set whether an audio track is marked enabled/default in its
    /// `tkhd` flags (`0x03` vs `0x02`).
    pub fn set_audio_default(&mut self, track: usize, is_default: bool) {
        if let Some(state) = self.audio.get_mut(track) {
            state.default_override = Some(is_default);
        }
    }

    /// Hold the track back by the given number of milliseconds.
    ///
    /// A disc can start with pictures that have no sound, so the sound track
    /// starts later than the picture. An ISO/IEC 14496-12 `edts`/`elst` empty
    /// edit holds the track back cleanly while keeping every sample's `stts`
    /// duration intact.
    pub fn set_audio_lead_ms(&mut self, track: usize, milliseconds: u64) {
        if let Some(state) = self.audio.get_mut(track) {
            state.lead_ms = milliseconds;
        }
    }

    /// Append one encoded video sample.
    ///
    /// The sample is stripped of the metadata a player does not need and is
    /// then held against the playback-only rule, so an encoder signature that
    /// arrived from elsewhere cannot reach the finished file.
    pub fn write_video_sample(&mut self, sample: &[u8], keyframe: bool) -> R<()> {
        self.write_video_sample_at(sample, keyframe, 0)
    }

    /// Append one encoded video sample that is shown a number of frames away
    /// from the moment it is decoded.
    ///
    /// The offset is in frames: a positive value means the picture is shown
    /// later than it is decoded, which is what a picture that waits for a
    /// future reference does. The file records the offsets in the `ctts` box,
    /// so a player shows the pictures in the order they were meant to be seen.
    pub fn write_video_sample_at(
        &mut self,
        sample: &[u8],
        keyframe: bool,
        composition_offset_frames: i32,
    ) -> R<()> {
        let cleaned;
        let payload = if matches!(&self.video_fourcc, b"avc1" | b"avc3") {
            cleaned = strip_non_playback_sei(sample);
            verify_avcc_sample_clean(&cleaned)?;
            cleaned.as_slice()
        } else {
            sample
        };
        let sample_len = u32::try_from(payload.len())
            .map_err(|_| "Video sample size exceeds 32-bit MP4 stsz limit".to_string())?;
        let sample_index = u32::try_from(self.video.sizes.len().saturating_add(1))
            .map_err(|_| "Video sample count exceeds 32-bit MP4 table limit".to_string())?;
        self.video.sizes.push(sample_len)?;
        if let Err(err) = self
            .video
            .composition_offsets
            .push(composition_offset_frames)
        {
            let _ = self.video.sizes.pop();
            return Err(err);
        }
        if keyframe {
            if let Err(err) = self.video.keyframes.push(sample_index) {
                let _ = self.video.composition_offsets.pop();
                let _ = self.video.sizes.pop();
                return Err(err);
            }
        }
        if let Err(err) = self
            .video_file
            .as_mut()
            .ok_or_else(|| "The writer is already closed".to_string())?
            .write_all(payload)
            .map_err(|e| format!("Cannot write the video sample: {e}"))
        {
            if keyframe {
                let _ = self.video.keyframes.pop();
            }
            let _ = self.video.composition_offsets.pop();
            let _ = self.video.sizes.pop();
            return Err(err);
        }
        Ok(())
    }

    pub fn set_video_delay_ms(&mut self, delay: u64) -> R<()> {
        if let Some((n, d)) = self.picture_rate {
            self.picture_rate = Some(delayed_rate(n, d, delay)?);
        }
        self.video.delay_ms =
            u32::try_from(delay).map_err(|_| "Video offset exceeds movie clock")?;
        Ok(())
    }

    pub fn set_audio_media_start(&mut self, track: usize, ticks: u64) -> R<()> {
        let state = self.audio.get_mut(track).ok_or("Unknown audio track")?;
        if ticks > i64::MAX as u64 {
            return Err("Audio start exceeds the media clock".into());
        }
        state.media_start = ticks;
        Ok(())
    }

    /// Flush buffered video and audio scratch files to disk during streaming capture.
    pub fn flush_scratches(&mut self) -> R<()> {
        if let Some(ref mut vf) = self.video_file {
            vf.flush()
                .map_err(|e| format!("Cannot flush the video scratch file: {e}"))?;
        }
        for af in self.audio_files.iter_mut().flatten() {
            af.flush()
                .map_err(|e| format!("Cannot flush the audio scratch file: {e}"))?;
        }
        Ok(())
    }

    /// Write numeric interleaved PCM with the same descriptor used by stsd.
    pub fn write_pcm_samples(&mut self, track: usize, samples: &[f32]) -> R<()> {
        let entry = &self.audio.get(track).ok_or("Unknown audio track")?.entry;
        let AudioEntry::Encoded { codec: AudioCodec::Pcm { depth }, channels } = *entry else {
            return Err("Expected a PCM track".into());
        };
        let channels = usize::from(channels);
        if channels == 0 || samples.len() % channels != 0 {
            return Err("PCM data ends in a partial sample frame".into());
        }
        let format = PcmFormat::output(depth);
        let mut bytes = Vec::new();
        for chunk in samples.chunks(4096 * channels) {
            bytes.clear();
            format.encode(chunk, &mut bytes);
            self.write_audio_sample_with_duration(track, &bytes, (chunk.len() / channels) as u32)?;
        }
        Ok(())
    }

    /// Write 64-bit IEEE floating-point interleaved PCM with the same descriptor used by stsd.
    pub fn write_pcm_samples_f64(&mut self, track: usize, samples: &[f64]) -> R<()> {
        let entry = &self.audio.get(track).ok_or("Unknown audio track")?.entry;
        let AudioEntry::Encoded { codec: AudioCodec::Pcm { depth }, channels } = *entry else {
            return Err("Expected a PCM track".into());
        };
        let channels = usize::from(channels);
        if channels == 0 || samples.len() % channels != 0 {
            return Err("PCM data ends in a partial sample frame".into());
        }
        let format = PcmFormat::output(depth);
        let mut bytes = Vec::new();
        for chunk in samples.chunks(4096 * channels) {
            bytes.clear();
            format.encode_f64(chunk, &mut bytes);
            self.write_audio_sample_with_duration(track, &bytes, (chunk.len() / channels) as u32)?;
        }
        Ok(())
    }

    /// Append one encoded audio sample to the given track.
    pub fn write_audio_sample(&mut self, track: usize, sample: &[u8]) -> R<()> {
        self.append_audio(track, sample, None)
    }

    /// Preserve access-unit timing when a picture edit retains encoded sound.
    pub fn write_audio_sample_with_duration(
        &mut self,
        track: usize,
        sample: &[u8],
        duration: u32,
    ) -> R<()> {
        if duration == 0 {
            return Err("Audio sample has no duration".into());
        }
        self.append_audio(track, sample, Some(duration))
    }

    fn append_audio(&mut self, track: usize, sample: &[u8], duration: Option<u32>) -> R<()> {
        let state = self
            .audio
            .get_mut(track)
            .ok_or_else(|| "Unknown audio track".to_string())?;
        if !state.sizes.is_empty() && duration.is_some() != !state.durations.is_empty() {
            return Err("Inconsistent audio sample timing".into());
        }
        let sample_len = u32::try_from(sample.len())
            .map_err(|_| "Audio sample size exceeds 32-bit MP4 stsz limit".to_string())?;
        if let Some(delta) = duration {
            state.durations.push(delta)?;
        }
        if let Err(err) = state.sizes.push(sample_len) {
            if duration.is_some() {
                let _ = state.durations.pop();
            }
            return Err(err);
        }
        let write_res = self
            .audio_files
            .get_mut(track)
            .and_then(|file| file.as_mut())
            .ok_or_else(|| "The writer is already closed".to_string())
            .and_then(|file| {
                file.write_all(sample)
                    .map_err(|e| format!("Cannot write the audio sample: {e}"))
            });
        if let Err(err) = write_res {
            let _ = state.sizes.pop();
            if duration.is_some() {
                let _ = state.durations.pop();
            }
            return Err(err);
        }
        if state.header.len() < 8 {
            let take = 8.min(sample.len());
            state.header.extend_from_slice(&sample[..take]);
        }
        state.len_rel += sample.len() as u64;
        Ok(())
    }

    /// Declare a selectable DVD VobSub (`subp` / `mp4s`) subtitle track.
    pub fn add_subtitle(&mut self, spec: SubtitleTrackSpec) -> usize {
        self.add_subtitle_with_format(spec, SubtitleFormat::VobSub)
    }

    /// Declare a selectable timed-text (`sbtl` / `tx3g`) subtitle track.
    pub fn add_text_subtitle(&mut self, spec: SubtitleTrackSpec) -> usize {
        self.add_subtitle_with_format(spec, SubtitleFormat::Tx3g)
    }

    fn add_subtitle_with_format(
        &mut self,
        spec: SubtitleTrackSpec,
        format: SubtitleFormat,
    ) -> usize {
        let index = self.subtitles.len();
        match open_unique_scratch_file(&self.target, &format!("sub{index}")) {
            Ok((scratch, file)) => {
                self.subtitle_files.push(Some(BufWriter::new(file)));
                self.subtitle_scratch.push(scratch.clone());
                self.scratches.push(scratch);
            }
            Err(_) => {
                // The track cannot be written, so it is left empty and the
                // write of its samples reports the failure.
                self.subtitle_files.push(None);
                self.subtitle_scratch.push(PathBuf::new());
            }
        }
        let yolo = self.yolo;
        self.subtitles.push(SubtitleState {
            spec,
            format,
            sizes: AccountedVec::new("mp4_writer:subtitle_sizes", yolo),
            durations: AccountedVec::new("mp4_writer:subtitle_durations", yolo),
            cursor_ms: 0,
            len_rel: 0,
        });
        index
    }

    /// Append one timed DVD SPU subtitle packet at `pts_ms` lasting `duration_ms`.
    /// Any leading or inter-cue silence gap is bridged with a 2-byte empty
    /// VobSub clear packet (`[0x00, 0x00]`) so every player shows and clears
    /// cues at the exact millisecond.
    pub fn write_subtitle_sample(
        &mut self,
        track: usize,
        pts_ms: u64,
        duration_ms: u64,
        spu: &[u8],
    ) -> R<()> {
        if spu.is_empty() {
            return Ok(());
        }
        let state = self
            .subtitles
            .get_mut(track)
            .ok_or_else(|| "Unknown subtitle track".to_string())?;
        let file = self
            .subtitle_files
            .get_mut(track)
            .and_then(|f| f.as_mut())
            .ok_or_else(|| "The subtitle writer is already closed".to_string())?;

        if pts_ms > state.cursor_ms {
            let gap = (pts_ms - state.cursor_ms).min(u64::from(u32::MAX)) as u32;
            // A picture track is cleared with an empty VobSub packet; a timed
            // text track is cleared with an empty text sample.
            let empty: &[u8] = match state.format {
                SubtitleFormat::Tx3g => &[],
                SubtitleFormat::VobSub => &[0x00, 0x00],
            };
            state.sizes.push(empty.len() as u32)?;
            if let Err(err) = state.durations.push(gap.max(1)) {
                let _ = state.sizes.pop();
                return Err(err);
            }
            if let Err(err) = file
                .write_all(empty)
                .map_err(|e| format!("Cannot write subtitle gap sample: {e}"))
            {
                let _ = state.durations.pop();
                let _ = state.sizes.pop();
                return Err(err);
            }
            state.len_rel += empty.len() as u64;
            state.cursor_ms = pts_ms;
        }
        let dur = duration_ms.clamp(1, u64::from(u32::MAX)) as u32;
        let spu_len = u32::try_from(spu.len())
            .map_err(|_| "Subtitle sample size exceeds 32-bit MP4 stsz limit".to_string())?;
        state.sizes.push(spu_len)?;
        if let Err(err) = state.durations.push(dur) {
            let _ = state.sizes.pop();
            return Err(err);
        }
        if let Err(err) = file
            .write_all(spu)
            .map_err(|e| format!("Cannot write subtitle sample: {e}"))
        {
            let _ = state.durations.pop();
            let _ = state.sizes.pop();
            return Err(err);
        }
        state.len_rel += spu.len() as u64;
        state.cursor_ms = state.cursor_ms.saturating_add(u64::from(dur));
        Ok(())
    }

    /// Record how many samples of one channel an audio frame carries.
    pub fn set_audio_frame_samples(&mut self, track: usize, samples_per_channel: u32) {
        if let Some(state) = self.audio.get_mut(track) {
            state.samples_per_channel = samples_per_channel;
        }
    }

    /// Set the time each picture lasts.
    ///
    /// The list holds one time for every picture that was written, in the
    /// units of the media clock. A title whose clock changes while it runs
    /// needs this, so the file plays at the speed the disc was recorded at.
    /// The writer's copy is accounted against the active R16 memory budget
    /// (uncapped in YOLO mode) and released when the writer drops.
    pub fn set_video_durations(&mut self, durations: &[u32]) -> R<()> {
        self.set_video_durations_budgeted(durations, self.yolo)
    }

    /// Set per-picture durations with explicit YOLO override for the writer's
    /// internal duration table allocation, accounting for actual live capacity
    /// and releasing the reservation when the writer drops or durations are
    /// replaced.
    pub fn set_video_durations_budgeted(&mut self, durations: &[u32], yolo: bool) -> R<()> {
        if durations.len() != self.video.sizes.len() {
            return Err("The picture times do not match the pictures".into());
        }
        // Release any previous table and its reservation before allocating a replacement.
        self.video.durations.clear_and_release();

        let mut copy = AccountedVec::try_with_exact_capacity(
            durations.len(),
            "mp4_writer:video_durations",
            "writer video duration table",
            yolo,
        )?;
        copy.extend_from_slice(durations)?;
        self.video.durations = copy;
        Ok(())
    }

    /// Transfer ownership of an already-allocated duration vector and its
    /// memory reservation directly into the writer without copying, syncing
    /// the reservation to the vector's actual live capacity.
    #[allow(dead_code)]
    pub fn take_video_durations(
        &mut self,
        durations: Vec<u32>,
        lease: BudgetLease,
        yolo: bool,
    ) -> R<()> {
        if durations.len() != self.video.sizes.len() {
            return Err("The picture times do not match the pictures".into());
        }
        self.video.durations.clear_and_release();
        self.video.durations =
            AccountedVec::from_parts(durations, lease, "mp4_writer:video_durations", yolo)?;
        Ok(())
    }

    /// The length of the picture track, in milliseconds.
    fn picture_duration_ms(&self) -> u32 {
        if let Some((numerator, denominator)) = self.picture_rate {
            let ticks: u128 = if self.video.durations.is_empty() {
                u128::from(self.video.sizes.len() as u64) * u128::from(denominator)
            } else {
                self.video.durations.iter().map(|&d| u128::from(d)).sum()
            };
            return (ticks.saturating_mul(1000) / u128::from(numerator)).min(u128::from(u32::MAX))
                as u32;
        }
        let fps = u128::from(self.fps.max(1));
        if self.video.durations.is_empty() {
            ((u128::from(self.video.sizes.len() as u64) * 1000) / fps).min(u128::from(u32::MAX))
                as u32
        } else {
            let ticks: u128 = self.video.durations.iter().map(|&d| u128::from(d)).sum();
            ((ticks * 1000) / (fps * 1000)).min(u128::from(u32::MAX)) as u32
        }
    }

    /// Finish the file: build the header, lay the file out faststart and prove
    /// the result obeys the playback-only metadata rule.
    pub fn finish(self) -> R<()> {
        self.finish_with_check(&|| Ok(()))
    }

    /// Poll the caller between stages and payload chunks, including large
    /// copies that may take substantially longer than a single video frame.
    pub fn finish_with_check(mut self, check: &dyn Fn() -> R<()>) -> R<()> {
        check()?;
        let mut video_file = self
            .video_file
            .take()
            .ok_or_else(|| "The writer is already closed".to_string())?;
        video_file
            .flush()
            .map_err(|e| format!("Cannot flush the scratch file: {e}"))?;
        let video_file = video_file
            .into_inner()
            .map_err(|e| format!("Cannot close the scratch file: {e}"))?;
        drop(video_file);
        for index in 0..self.audio_files.len() {
            if let Some(mut file) = self.audio_files[index].take() {
                file.flush()
                    .map_err(|e| format!("Cannot flush the scratch file: {e}"))?;
                let file = file
                    .into_inner()
                    .map_err(|e| format!("Cannot close the scratch file: {e}"))?;
                drop(file);
            }
        }
        for index in 0..self.subtitle_files.len() {
            if let Some(mut file) = self.subtitle_files[index].take() {
                file.flush()
                    .map_err(|e| format!("Cannot flush the subtitle scratch file: {e}"))?;
                let file = file
                    .into_inner()
                    .map_err(|e| format!("Cannot close the subtitle scratch file: {e}"))?;
                drop(file);
            }
        }

        // An explicitly selected brand wins; otherwise a `.mov` target keeps
        // the automatic QuickTime branding.
        let brand = match self.brand {
            Mp4Brand::Isom if self.quicktime_brand => Mp4Brand::QuickTime,
            explicit => explicit,
        };
        let ftyp = build_ftyp(brand, &self.video_fourcc);
        let order = self.ordered_audio();

        // Relative layout inside the mdat payload: video first, then each audio
        // track, then each subtitle track.
        let mut cursor: u64 = self.video.sizes.iter().map(|s| u64::from(*s)).sum();
        let mut audio_rel = Vec::with_capacity(self.audio.len());
        for state in &self.audio {
            audio_rel.push(cursor);
            cursor += state.len_rel;
        }
        let mut sub_rel = Vec::with_capacity(self.subtitles.len());
        for state in &self.subtitles {
            sub_rel.push(cursor);
            cursor += state.len_rel;
        }
        // The XMP document, when there is one, is the last thing in the media
        // payload, after every sample of every track.
        let xmp_rel = cursor;
        cursor += self.xmp.len() as u64;
        let payload_len = cursor;

        let large_mdat = payload_len + 16 > u64::from(u32::MAX);
        let mdat_header_len: u64 = if large_mdat { 16 } else { 8 };
        let use_co64 = payload_len + 1_048_576 > u64::from(u32::MAX);

        // Build `moov` directly into a single R16-accounted buffer with
        // relative chunk offsets (video at 0, audio at `audio_rel`, subtitles
        // at `sub_rel`), then shift `stco`/`co64` offsets in-place once
        // `mdat_data_start` is known. This avoids duplicating `moov` and keeps
        // every final sample table (`stts`, `ctts`, `stss`, `stsz`) inside the
        // active memory budget (uncapped in YOLO mode).
        let mut moov = self.build_moov(&order, &audio_rel, &sub_rel, 0, use_co64, 0)?;
        let mut mdat_data_start = ftyp.len() as u64 + moov.len() as u64 + mdat_header_len;
        if !use_co64 && mdat_data_start.saturating_add(payload_len) > u64::from(u32::MAX) {
            drop(moov);
            moov = self.build_moov(&order, &audio_rel, &sub_rel, 0, true, 0)?;
            mdat_data_start = ftyp.len() as u64 + moov.len() as u64 + mdat_header_len;
        }
        // The XMP item's location is the one header field that depends on the
        // media layout. Its offset field is a fixed eight bytes wide, so the
        // header size - and therefore `mdat_data_start` - does not move when
        // the absolute position is written in place.
        if !self.xmp.is_empty() {
            patch_xmp_item_offset(moov.as_mut_slice(), mdat_data_start + xmp_rel)?;
        }
        let shift = i64::try_from(mdat_data_start)
            .map_err(|_| "MP4 mdat start offset exceeds 64-bit range".to_string())?;
        shift_moov_chunk_offsets(moov.as_mut_slice(), shift)?;

        // Release writer per-sample metadata tables immediately now that the
        // serialized `moov` box is complete.
        self.video.sizes.clear_and_release();
        self.video.keyframes.clear_and_release();
        self.video.durations.clear_and_release();
        self.video.composition_offsets.clear_and_release();
        for state in &mut self.audio {
            state.sizes.clear_and_release();
            state.durations.clear_and_release();
        }
        for state in &mut self.subtitles {
            state.sizes.clear_and_release();
            state.durations.clear_and_release();
        }

        // Verify the playback-only metadata rule on `ftyp` and `moov` directly
        // without copying `moov` into a second buffer.
        verify_clean_metadata(&ftyp)?;
        verify_clean_metadata(moov.as_slice())?;

        check()?;
        let final_file = match self.output_file.take() {
            Some(mut file) => {
                file.seek(SeekFrom::Start(0))
                    .and_then(|_| file.set_len(0))
                    .map_err(|e| format!("Cannot rewind the output file: {e}"))?;
                file
            }
            None if self.exclusive => OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&self.target)
                .map_err(|e| format!("Cannot create the output file: {e}"))?,
            None => OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&self.target)
                .map_err(|e| format!("Cannot create the output file: {e}"))?,
        };
        let mut out = BufWriter::new(final_file);
        out.write_all(&ftyp)
            .map_err(|e| format!("Cannot write the file header: {e}"))?;
        out.write_all(moov.as_slice())
            .map_err(|e| format!("Cannot write the movie header: {e}"))?;
        // Release serialized `moov` and its memory-budget lease before copying payload.
        drop(moov);

        if large_mdat {
            out.write_all(&1u32.to_be_bytes())
                .and_then(|_| out.write_all(b"mdat"))
                .and_then(|_| out.write_all(&(payload_len + 16).to_be_bytes()))
        } else {
            out.write_all(&((payload_len + 8) as u32).to_be_bytes())
                .and_then(|_| out.write_all(b"mdat"))
        }
        .map_err(|e| format!("Cannot write the media header: {e}"))?;

        // The picture track first, then the sound tracks in the order they
        // were declared. Each track comes from its own scratch file, so the
        // order the samples arrived in does not matter.
        let schedule = super::compute::ConversionSchedule::current();
        let preferred_chunk = schedule.as_ref().map_or(1 << 20, |s| {
            s.io_bytes
                .min(usize::try_from(payload_len).unwrap_or(usize::MAX).max(1))
                .max(1)
        });
        let fallback_chunk = preferred_chunk.min(64 << 10).max(1);
        let mut buffer = match AccountedVec::try_with_exact_capacity(
            preferred_chunk,
            "mp4_writer:copy_buffer",
            "mdat copy buffer",
            self.yolo,
        ) {
            Ok(mut buf) => {
                buf.resize_filled(preferred_chunk, 0u8, "mdat copy buffer")?;
                buf
            }
            Err(_) => {
                let mut buf = AccountedVec::try_with_exact_capacity(
                    fallback_chunk,
                    "mp4_writer:copy_buffer",
                    "mdat copy buffer",
                    self.yolo,
                )?;
                buf.resize_filled(fallback_chunk, 0u8, "mdat copy buffer")?;
                buf
            }
        };
        let mut copy = |path: &Path, out: &mut BufWriter<File>| -> R<()> {
            let meta = std::fs::symlink_metadata(path)
                .map_err(|e| format!("Cannot inspect the scratch file: {e}"))?;
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err("Refusing non-regular scratch file".into());
            }
            let mut payload =
                File::open(path).map_err(|e| format!("Cannot read the scratch file: {e}"))?;
            loop {
                check()?;
                let read = payload
                    .read(buffer.as_mut_slice())
                    .map_err(|e| format!("Cannot read the scratch file: {e}"))?;
                if read == 0 {
                    break;
                }
                out.write_all(&buffer.as_slice()[..read])
                    .map_err(|e| format!("Cannot write the media payload: {e}"))?;
                if let Some(s) = &schedule {
                    s.record_transfer(read);
                }
            }
            Ok(())
        };
        copy(&self.video_scratch, &mut out)?;
        for scratch in &self.audio_scratch {
            copy(scratch, &mut out)?;
        }
        for scratch in &self.subtitle_scratch {
            copy(scratch, &mut out)?;
        }
        if !self.xmp.is_empty() {
            out.write_all(&self.xmp)
                .map_err(|e| format!("Cannot write the XMP metadata: {e}"))?;
        }
        drop(buffer);
        out.flush()
            .map_err(|e| format!("Cannot flush the output file: {e}"))?;
        drop(out);
        for scratch in &self.scratches {
            let _ = std::fs::remove_file(scratch);
        }
        Ok(())
    }

    /// Keep every sound track in the order it was declared.
    ///
    /// The callers put the selected main track first, followed by the alternate
    /// tracks. Reordering here moved an alternate ahead of the selected track,
    /// changed which language a player opened by default, and made verification
    /// compare the digests in a different order from the one they were built in.
    fn ordered_audio(&self) -> Vec<usize> {
        (0..self.audio.len()).collect()
    }

    fn audio_duration_ms(&self) -> u32 {
        self.audio
            .iter()
            .map(|state| {
                // ISO/IEC 14496-12 §8.4.2 (`mdhd`): media timescale must be non-zero (>= 1).
                let sr = u64::from(state.timescale.max(1));
                let ticks: u64 = if state.durations.is_empty() {
                    (state.sizes.len() as u64) * u64::from(state.samples_per_channel.max(1))
                } else {
                    state.durations.iter().map(|&d| u64::from(d)).sum()
                };
                let play_ticks = ticks.saturating_sub(state.media_start);
                let audio_play_ms = ((play_ticks.saturating_mul(1000) + sr / 2) / sr).max(1);
                state
                    .lead_ms
                    .saturating_add(audio_play_ms)
                    .min(u64::from(u32::MAX)) as u32
            })
            .max()
            .unwrap_or(0)
    }

    fn build_moov(
        &self,
        order: &[usize],
        audio_offsets: &[u64],
        subtitle_offsets: &[u64],
        video_offset: u64,
        use_co64: bool,
        xmp_offset: u64,
    ) -> R<AccountedVec<u8>> {
        let has_video = !self.video.sizes.is_empty() || (self.width > 0 && self.height > 0);
        let movie_dur_ms = if has_video {
            let pic_ms = self
                .picture_duration_ms()
                .saturating_add(self.video.delay_ms);
            if pic_ms > 0 {
                pic_ms
            } else {
                self.audio_duration_ms()
            }
        } else {
            self.audio_duration_ms()
        };
        let first_audio_id: u32 = if has_video { 2 } else { 1 };
        let active_subs = self
            .subtitles
            .iter()
            .filter(|s| !s.sizes.is_empty())
            .count();
        let next_track_id = first_audio_id + (order.len() + active_subs) as u32;

        let mut mvhd_body = Vec::with_capacity(96);
        mvhd_body.extend_from_slice(&0u32.to_be_bytes()); // creation time
        mvhd_body.extend_from_slice(&0u32.to_be_bytes()); // modification time
        mvhd_body.extend_from_slice(&1000u32.to_be_bytes());
        mvhd_body.extend_from_slice(&movie_dur_ms.to_be_bytes());
        mvhd_body.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        mvhd_body.extend_from_slice(&0x0100u16.to_be_bytes());
        mvhd_body.extend_from_slice(&[0u8; 10]);
        mvhd_body.extend_from_slice(&identity_matrix());
        mvhd_body.extend_from_slice(&[0u8; 24]);
        mvhd_body.extend_from_slice(&next_track_id.to_be_bytes());
        let mvhd = full_box(b"mvhd", 0, 0, &mvhd_body);

        let mut out = AccountedVec::new("mp4_writer:moov_tables", self.yolo);
        let moov_pos = begin_box_into(&mut out, b"moov")?;
        out.extend_from_slice(&mvhd)?;
        if has_video {
            self.write_video_trak_into(&mut out, movie_dur_ms, video_offset, use_co64)?;
        }
        for (idx, &track) in order.iter().enumerate() {
            let track_id = first_audio_id + idx as u32;
            let is_default = self.audio[track].default_override.unwrap_or(idx == 0);
            self.write_audio_trak_into(
                &mut out,
                track,
                track_id,
                is_default,
                movie_dur_ms,
                // The offsets are held in the order the tracks were declared,
                // which is not the order they are played in.
                audio_offsets[track],
                use_co64,
            )?;
        }
        let mut sub_track_id = (2 + order.len()) as u32;
        for (idx, state) in self.subtitles.iter().enumerate() {
            if state.sizes.is_empty() {
                continue;
            }
            Self::write_subtitle_trak_into(
                &mut out,
                state,
                sub_track_id,
                movie_dur_ms,
                subtitle_offsets[idx],
                use_co64,
            )?;
            sub_track_id += 1;
        }
        if let Some(udta) = self.build_udta(xmp_offset) {
            out.extend_from_slice(&udta)?;
        }
        end_box_into(&mut out, moov_pos)?;
        Ok(out)
    }

    /// Stream the composition offset box directly into `out` when needed.
    ///
    /// The offsets are stored as they are, except that the whole set is moved
    /// forward until the earliest offset is zero. A box of the unsigned kind
    /// cannot hold a negative offset, and moving every picture by the same
    /// amount keeps the order they are shown in.
    fn write_ctts_into(&self, out: &mut AccountedVec<u8>) -> R<()> {
        let offsets = self.video.composition_offsets.as_slice();
        let delay = self.video_delay_ticks().unwrap_or(0);
        if offsets.is_empty() || (delay == 0 && offsets.iter().all(|o| *o == 0)) {
            return Ok(());
        }
        let earliest = offsets.iter().copied().min().unwrap_or(0);
        let origin = earliest.min(0);
        let delta = self.picture_rate.map_or(VIDEO_SAMPLE_DELTA, |(_, d)| d);
        let ctts_pos = begin_full_box_into(out, b"ctts", 0, 0)?;
        let count_pos = out.len();
        out.extend_from_slice(&0u32.to_be_bytes())?;
        let mut run_count = 0u32;
        let mut cur_ticks: Option<u32> = None;
        let mut cur_len = 0u32;
        for &offset in offsets {
            let ticks = offset
                .abs_diff(origin)
                .checked_mul(delta)
                .and_then(|ticks| ticks.checked_add(delay))
                .ok_or("The picture composition offset exceeds the MP4 time field")?;
            match cur_ticks {
                Some(prev) if prev == ticks => cur_len += 1,
                Some(prev) => {
                    out.extend_from_slice(&cur_len.to_be_bytes())?;
                    out.extend_from_slice(&prev.to_be_bytes())?;
                    run_count += 1;
                    cur_ticks = Some(ticks);
                    cur_len = 1;
                }
                None => {
                    cur_ticks = Some(ticks);
                    cur_len = 1;
                }
            }
        }
        if let Some(prev) = cur_ticks {
            out.extend_from_slice(&cur_len.to_be_bytes())?;
            out.extend_from_slice(&prev.to_be_bytes())?;
            run_count += 1;
        }
        out.as_mut_slice()[count_pos..count_pos + 4].copy_from_slice(&run_count.to_be_bytes());
        end_box_into(out, ctts_pos)
    }

    // Delaying presentation instead of decode keeps the last sample's
    // entire interval on the media clock, even for a sub-frame start.
    fn video_delay_ticks(&self) -> Option<u32> {
        let (scale, delta) = self
            .picture_rate
            .unwrap_or((self.fps.checked_mul(1000)?, VIDEO_SAMPLE_DELTA));
        let delay = u64::from(self.video.delay_ms) * u64::from(scale);
        if delay % 1000 != 0 {
            return None;
        }
        let ticks = u32::try_from(delay / 1000).ok()?;
        let low = self
            .video
            .composition_offsets
            .iter()
            .copied()
            .min()
            .unwrap_or(0)
            .min(0);
        let high = self
            .video
            .composition_offsets
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        high.abs_diff(low).checked_mul(delta)?.checked_add(ticks)?;
        Some(ticks)
    }

    fn write_video_trak_into(
        &self,
        out: &mut AccountedVec<u8>,
        movie_dur_ms: u32,
        chunk_offset: u64,
        use_co64: bool,
    ) -> R<()> {
        let fps = self.fps.max(1);
        let timescale = self
            .picture_rate
            .map_or(fps.saturating_mul(1000), |(n, _)| n);
        let sample_delta = self.picture_rate.map_or(VIDEO_SAMPLE_DELTA, |(_, d)| d);
        let sample_count = self.video.sizes.len() as u32;
        let media_dur: u64 = match self.video.durations.as_slice() {
            [] => u64::from(sample_count) * u64::from(sample_delta),
            durations => durations.iter().map(|&time| u64::from(time)).sum(),
        };

        let mut tkhd_body = Vec::with_capacity(80);
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&1u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&movie_dur_ms.to_be_bytes());
        tkhd_body.extend_from_slice(&[0u8; 8]);
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&identity_matrix());
        tkhd_body.extend_from_slice(&(self.width << 16).to_be_bytes());
        tkhd_body.extend_from_slice(&(self.height << 16).to_be_bytes());
        let tkhd = full_box(b"tkhd", 0, 0x000003, &tkhd_body);

        let wide_duration = media_dur > u64::from(u32::MAX);
        let mut mdhd_body = Vec::with_capacity(if wide_duration { 32 } else { 20 });
        if wide_duration {
            mdhd_body.extend_from_slice(&0u64.to_be_bytes());
            mdhd_body.extend_from_slice(&0u64.to_be_bytes());
        } else {
            mdhd_body.extend_from_slice(&0u32.to_be_bytes());
            mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        }
        mdhd_body.extend_from_slice(&timescale.to_be_bytes());
        if wide_duration {
            mdhd_body.extend_from_slice(&media_dur.to_be_bytes());
        } else {
            mdhd_body.extend_from_slice(&(media_dur as u32).to_be_bytes());
        }
        mdhd_body.extend_from_slice(&pack_iso639_2(b"und").to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        let mdhd = full_box(b"mdhd", u8::from(wide_duration), 0, &mdhd_body);

        let hdlr = write_hdlr(b"vide", "");
        let vmhd = full_box(b"vmhd", 0, 1, &[0u8; 8]);
        let dinf = write_dinf();

        // ProRes, DNxHR, QuickTime PNG, and raw pixel formats with no
        // decoder configuration atom carry their own frame headers.
        let has_cfg = self.video_has_config && self.video_config_fourcc != [0; 4];
        let cfg_box = if has_cfg
            && !matches!(
                &self.video_fourcc,
                b"apch" | b"apcn" | b"apcs" | b"apco" | b"ap4h" | b"ap4x" | b"png "
            ) {
            box_wrap(&self.video_config_fourcc, &self.avcc_record)
        } else {
            Vec::new()
        };
        let visual_depth: u16 =
            if self.video_fourcc == *b"b64a" && self.video_sample_depth == 0x0018 {
                0x0020
            } else {
                self.video_sample_depth
            };
        let mut vis_body = Vec::with_capacity(78 + cfg_box.len());
        vis_body.extend_from_slice(&[0u8; 6]);
        vis_body.extend_from_slice(&1u16.to_be_bytes());
        vis_body.extend_from_slice(&[0u8; 16]);
        vis_body.extend_from_slice(&(self.width as u16).to_be_bytes());
        vis_body.extend_from_slice(&(self.height as u16).to_be_bytes());
        vis_body.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        vis_body.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        vis_body.extend_from_slice(&0u32.to_be_bytes());
        vis_body.extend_from_slice(&1u16.to_be_bytes());
        vis_body.extend_from_slice(&[0u8; 32]);
        vis_body.extend_from_slice(&visual_depth.to_be_bytes());
        vis_body.extend_from_slice(&(-1i16).to_be_bytes());
        vis_body.extend_from_slice(&cfg_box);
        if let Some((count, order)) = self.field_order {
            vis_body.extend_from_slice(&box_wrap(b"fiel", &[count, order]));
        }
        if let Some((h_spacing, v_spacing)) = self.pixel_aspect {
            let mut pasp_body = Vec::with_capacity(8);
            pasp_body.extend_from_slice(&h_spacing.to_be_bytes());
            pasp_body.extend_from_slice(&v_spacing.to_be_bytes());
            vis_body.extend_from_slice(&box_wrap(b"pasp", &pasp_body));
        }
        vis_body.extend_from_slice(&self.spherical_boxes);
        if let Some((primaries, transfer, matrix, full_range)) = self.color_nclx {
            let mut colr_body = Vec::with_capacity(11);
            colr_body.extend_from_slice(b"nclx");
            colr_body.extend_from_slice(&primaries.to_be_bytes());
            colr_body.extend_from_slice(&transfer.to_be_bytes());
            colr_body.extend_from_slice(&matrix.to_be_bytes());
            colr_body.push(if full_range { 0x80 } else { 0x00 });
            vis_body.extend_from_slice(&box_wrap(b"colr", &colr_body));
        }
        if let Some(ref icc) = self.color_icc {
            let mut colr_body = Vec::with_capacity(4 + icc.len());
            colr_body.extend_from_slice(b"rICC");
            colr_body.extend_from_slice(icc);
            vis_body.extend_from_slice(&box_wrap(b"colr", &colr_body));
        }
        // The signalling of a high dynamic range picture travels in the
        // sample entry itself. The colour description is written above from
        // the writer's own reading of the picture, so the copy the signalling
        // carries is left out here.
        for (code, body) in &self.hdr_boxes {
            if *code == *b"colr" && self.color_nclx.is_some() {
                continue;
            }
            vis_body.extend_from_slice(&box_wrap(code, body));
        }
        let avc1 = box_wrap(&self.video_fourcc, &vis_body);

        let mut stsd_body = Vec::with_capacity(4 + avc1.len());
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&avc1);
        let stsd = full_box(b"stsd", 0, 0, &stsd_body);

        let stsc = write_stsc_single_chunk(sample_count);
        let stco = write_stco_or_co64(chunk_offset, use_co64);

        let trak_pos = begin_box_into(out, b"trak")?;
        out.extend_from_slice(&tkhd)?;
        if self.video.delay_ms != 0 && self.video_delay_ticks().is_none() {
            let mut edit = Vec::new();
            edit.extend_from_slice(&2u32.to_be_bytes());
            edit.extend_from_slice(&u64::from(self.video.delay_ms).to_be_bytes());
            edit.extend_from_slice(&(-1i64).to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            edit.extend_from_slice(&u64::from(self.picture_duration_ms()).to_be_bytes());
            edit.extend_from_slice(&0i64.to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            out.extend_from_slice(&box_wrap(b"edts", &full_box(b"elst", 1, 0, &edit)))?;
        }
        let mdia_pos = begin_box_into(out, b"mdia")?;
        out.extend_from_slice(&mdhd)?;
        out.extend_from_slice(&hdlr)?;
        let minf_pos = begin_box_into(out, b"minf")?;
        out.extend_from_slice(&vmhd)?;
        out.extend_from_slice(&dinf)?;
        let stbl_pos = begin_box_into(out, b"stbl")?;
        out.extend_from_slice(&stsd)?;
        write_stts_into(
            out,
            self.video.durations.as_slice(),
            sample_count,
            sample_delta,
        )?;
        self.write_ctts_into(out)?;
        if !self.video.keyframes.is_empty() {
            let stss_pos = begin_full_box_into(out, b"stss", 0, 0)?;
            out.extend_from_slice(&(self.video.keyframes.len() as u32).to_be_bytes())?;
            for &kf in self.video.keyframes.as_slice() {
                out.extend_from_slice(&kf.to_be_bytes())?;
            }
            end_box_into(out, stss_pos)?;
        }
        out.extend_from_slice(&stsc)?;
        write_stsz_into(out, self.video.sizes.as_slice())?;
        out.extend_from_slice(&stco)?;
        end_box_into(out, stbl_pos)?;
        end_box_into(out, minf_pos)?;
        end_box_into(out, mdia_pos)?;
        end_box_into(out, trak_pos)
    }

    fn audio_entry(
        codec: &AudioCodec,
        channels: u16,
        sr: u32,
        avg_bps: u32,
        header: &[u8],
        extended_aac_config: Option<&[u8]>,
    ) -> Vec<u8> {
        let (fourcc, sample_bits, codec_cfg) = match codec {
            AudioCodec::Aac {
                audio_specific_config,
            } => (
                b"mp4a",
                16u16,
                aac_descriptor(
                    extended_aac_config.unwrap_or(audio_specific_config),
                    avg_bps,
                ),
            ),
            AudioCodec::Ac3 => (b"ac-3", 16u16, write_dac3(header)),
            AudioCodec::Alac { magic_cookie } => {
                let bits = magic_cookie.get(5).copied().map(u16::from).unwrap_or(24);
                (b"alac", bits, full_box(b"alac", 0, 0, magic_cookie))
            }
            AudioCodec::Pcm { depth } => {
                let fmt = PcmFormat::output(*depth);
                let cfg = if matches!(
                    fmt.depth,
                    PcmDepth::Bits24 | PcmDepth::Bits32 | PcmDepth::Float32 | PcmDepth::Float64
                ) {
                    let flag = u16::from(fmt.order == PcmOrder::Little);
                    box_wrap(b"enda", &flag.to_be_bytes())
                } else {
                    Vec::new()
                };
                (fmt.entry, fmt.depth.bits(), cfg)
            }
        };

        let mut entry_body = Vec::with_capacity(28 + codec_cfg.len());
        entry_body.extend_from_slice(&[0u8; 6]);
        entry_body.extend_from_slice(&1u16.to_be_bytes());
        entry_body.extend_from_slice(&[0u8; 8]);
        entry_body.extend_from_slice(&channels.to_be_bytes());
        entry_body.extend_from_slice(&sample_bits.to_be_bytes());
        entry_body.extend_from_slice(&0u16.to_be_bytes());
        entry_body.extend_from_slice(&0u16.to_be_bytes());
        // ISO/IEC 14496-12 §12.2.3: AudioSampleEntry.samplerate is 16.16 unsigned
        // fixed-point (max integer part u16::MAX = 65535 Hz); higher rates write 0
        // and use the `mdhd` media clock.
        entry_body.extend_from_slice(&(u32::from(u16::try_from(sr).unwrap_or(0)) << 16).to_be_bytes());
        entry_body.extend_from_slice(&codec_cfg);
        box_wrap(fourcc, &entry_body)
    }

    pub(super) fn audio_sample_description(
        spec: &AudioTrackSpec,
        header: &[u8],
        avg_bps: u32,
        extended_aac_config: Option<&[u8]>,
    ) -> Vec<u8> {
        let sample_entry = Self::audio_entry(
            &spec.codec,
            spec.channels,
            // ISO/IEC 14496-12 §8.4.2 (`mdhd`): media timescale must be non-zero (>= 1).
            spec.sample_rate.max(1),
            avg_bps,
            header,
            extended_aac_config,
        );
        let mut stsd_body = Vec::with_capacity(4 + sample_entry.len());
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&sample_entry);
        full_box(b"stsd", 0, 0, &stsd_body)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_audio_trak_into(
        &self,
        out: &mut AccountedVec<u8>,
        track: usize,
        track_id: u32,
        is_default: bool,
        movie_dur_ms: u32,
        chunk_offset: u64,
        use_co64: bool,
    ) -> R<()> {
        let state = &self.audio[track];
        // ISO/IEC 14496-12 §8.4.2 (`mdhd`): media timescale must be non-zero (>= 1).
        let sr = state.timescale.max(1);
        let sample_count = state.sizes.len() as u32;
        let spf = state.samples_per_channel.max(1);
        let media_dur = if state.durations.is_empty() {
            sample_count.saturating_mul(spf)
        } else {
            state
                .durations
                .iter()
                .copied()
                .fold(0u32, u32::saturating_add)
        };
        let play_ticks = u64::from(media_dur).saturating_sub(state.media_start);
        let audio_play_ms =
            ((u128::from(play_ticks) * 1000 + u128::from(sr) / 2) / u128::from(sr)).max(1) as u64;
        let track_dur_ms = if state.lead_ms > 0 {
            state
                .lead_ms
                .saturating_add(audio_play_ms)
                .min(u64::from(movie_dur_ms.max(1))) as u32
        } else {
            movie_dur_ms
        };

        let tkhd_flags = if is_default { 0x000003 } else { 0x000002 };
        let mut tkhd_body = Vec::with_capacity(80);
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&track_id.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&track_dur_ms.to_be_bytes());
        tkhd_body.extend_from_slice(&[0u8; 8]);
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&state.alternate_group.to_be_bytes());
        tkhd_body.extend_from_slice(&0x0100u16.to_be_bytes());
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&identity_matrix());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        let tkhd = full_box(b"tkhd", 0, tkhd_flags, &tkhd_body);

        let mut mdhd_body = Vec::with_capacity(20);
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&sr.to_be_bytes());
        mdhd_body.extend_from_slice(&media_dur.to_be_bytes());
        mdhd_body.extend_from_slice(&pack_iso639_2(&state.language).to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        let mdhd = full_box(b"mdhd", 0, 0, &mdhd_body);

        let hdlr = write_hdlr(b"soun", &state.name);
        let smhd = full_box(b"smhd", 0, 0, &[0u8; 4]);
        let dinf = write_dinf();

        let generated;
        let sample_entry = match &state.entry {
            AudioEntry::Copied(bytes) => bytes.as_slice(),
            AudioEntry::Encoded { codec, channels } => {
                let bytes: u64 = state.sizes.iter().map(|s| u64::from(*s)).sum();
                // ISO/IEC 14496-1 §7.2.6.6 (`DecoderConfigDescriptor`):
                // `avgBitrate` is unsigned int(32) in bits/s (0..=u32::MAX; 0 = unspecified).
                let bps = if media_dur == 0 {
                    0
                } else {
                    ((bytes as f64 * 8.0 * f64::from(sr)) / f64::from(media_dur))
                        .round()
                        .clamp(0.0, f64::from(u32::MAX)) as u32
                };
                generated = Self::audio_entry(
                    codec,
                    *channels,
                    sr,
                    bps,
                    &state.header,
                    state.extended_aac_config.as_deref(),
                );
                generated.as_slice()
            }
        };

        let stsc = write_stsc_single_chunk(sample_count);
        let stco = write_stco_or_co64(chunk_offset, use_co64);

        let trak_pos = begin_box_into(out, b"trak")?;
        out.extend_from_slice(&tkhd)?;
        if state.lead_ms > 0 {
            // ISO/IEC 14496-12 empty edit followed by normal playback edit so
            // sample 0 is truly delayed by `lead_ms` without corrupting `stts`.
            let mut edit = Vec::new();
            edit.extend_from_slice(&2u32.to_be_bytes());
            edit.extend_from_slice(&state.lead_ms.to_be_bytes());
            edit.extend_from_slice(&(-1i64).to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            edit.extend_from_slice(&audio_play_ms.to_be_bytes());
            edit.extend_from_slice(&(state.media_start as i64).to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            out.extend_from_slice(&box_wrap(b"edts", &full_box(b"elst", 1, 0, &edit)))?;
        } else if state.media_start > 0 {
            let mut edit = Vec::new();
            edit.extend_from_slice(&1u32.to_be_bytes());
            edit.extend_from_slice(&u64::from(movie_dur_ms).to_be_bytes());
            edit.extend_from_slice(&state.media_start.to_be_bytes());
            edit.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            out.extend_from_slice(&box_wrap(b"edts", &full_box(b"elst", 1, 0, &edit)))?;
        }
        let mdia_pos = begin_box_into(out, b"mdia")?;
        out.extend_from_slice(&mdhd)?;
        out.extend_from_slice(&hdlr)?;
        let minf_pos = begin_box_into(out, b"minf")?;
        out.extend_from_slice(&smhd)?;
        out.extend_from_slice(&dinf)?;
        let stbl_pos = begin_box_into(out, b"stbl")?;
        let stsd_pos = begin_box_into(out, b"stsd")?;
        out.extend_from_slice(&0u32.to_be_bytes())?;
        out.extend_from_slice(&1u32.to_be_bytes())?;
        out.extend_from_slice(sample_entry)?;
        end_box_into(out, stsd_pos)?;
        write_stts_into(out, state.durations.as_slice(), sample_count, spf)?;
        out.extend_from_slice(&stsc)?;
        write_stsz_into(out, state.sizes.as_slice())?;
        out.extend_from_slice(&stco)?;
        end_box_into(out, stbl_pos)?;
        end_box_into(out, minf_pos)?;
        end_box_into(out, mdia_pos)?;
        end_box_into(out, trak_pos)
    }

    fn write_subtitle_trak_into(
        out: &mut AccountedVec<u8>,
        state: &SubtitleState,
        track_id: u32,
        movie_dur_ms: u32,
        chunk_offset: u64,
        use_co64: bool,
    ) -> R<()> {
        let spec = &state.spec;
        let sample_count = state.sizes.len() as u32;
        let media_dur = state
            .durations
            .iter()
            .copied()
            .fold(0u32, u32::saturating_add)
            .max(1);

        let tkhd_flags = if spec.enabled { 0x000003 } else { 0x000002 };
        let mut tkhd_body = Vec::with_capacity(80);
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&track_id.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&movie_dur_ms.to_be_bytes());
        tkhd_body.extend_from_slice(&[0u8; 8]);
        tkhd_body.extend_from_slice(&0u16.to_be_bytes()); // layer
        tkhd_body.extend_from_slice(&2u16.to_be_bytes()); // alternate_group = 2 (subtitles)
        tkhd_body.extend_from_slice(&0u16.to_be_bytes()); // volume = 0
        tkhd_body.extend_from_slice(&0u16.to_be_bytes());
        tkhd_body.extend_from_slice(&identity_matrix());
        tkhd_body.extend_from_slice(&(spec.width.max(1) << 16).to_be_bytes());
        tkhd_body.extend_from_slice(&(spec.height.max(1) << 16).to_be_bytes());
        let tkhd = full_box(b"tkhd", 0, tkhd_flags, &tkhd_body);

        let mut mdhd_body = Vec::with_capacity(20);
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&1000u32.to_be_bytes()); // 1000 Hz millisecond clock
        mdhd_body.extend_from_slice(&media_dur.to_be_bytes());
        mdhd_body.extend_from_slice(&pack_iso639_2(&spec.language_iso639_2).to_be_bytes());
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        let mdhd = full_box(b"mdhd", 0, 0, &mdhd_body);

        let (hdlr, sample_entry) = match state.format {
            SubtitleFormat::VobSub => {
                let hdlr = write_hdlr(b"subp", &spec.name);
                let esds = write_esds_vobsub(&spec.palette_yuv);
                let mut entry_body = Vec::with_capacity(8 + esds.len());
                entry_body.extend_from_slice(&[0u8; 6]);
                entry_body.extend_from_slice(&1u16.to_be_bytes());
                entry_body.extend_from_slice(&esds);
                (hdlr, box_wrap(b"mp4s", &entry_body))
            }
            SubtitleFormat::Tx3g => {
                let hdlr = write_hdlr(b"sbtl", &spec.name);
                let mut tx3g = Vec::with_capacity(64);
                tx3g.extend_from_slice(&[0u8; 6]); // reserved
                tx3g.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
                tx3g.extend_from_slice(&0u32.to_be_bytes()); // displayFlags
                tx3g.push(1); // horizontal justification (center)
                tx3g.push(0xFF); // vertical justification (bottom)
                tx3g.extend_from_slice(&[0, 0, 0, 0]); // bg RGBA transparent
                tx3g.extend_from_slice(&0i16.to_be_bytes()); // defaultTextBox top
                tx3g.extend_from_slice(&0i16.to_be_bytes()); // left
                tx3g.extend_from_slice(
                    &(spec.height.min(u32::from(i16::MAX as u16)) as i16).to_be_bytes(),
                ); // bottom
                tx3g.extend_from_slice(
                    &(spec.width.min(u32::from(i16::MAX as u16)) as i16).to_be_bytes(),
                ); // right
                tx3g.extend_from_slice(&0u16.to_be_bytes()); // startChar
                tx3g.extend_from_slice(&0u16.to_be_bytes()); // endChar
                tx3g.extend_from_slice(&1u16.to_be_bytes()); // fontID
                tx3g.push(0); // faceStyleFlags
                tx3g.push(18); // fontSize
                tx3g.extend_from_slice(&[255, 255, 255, 255]); // textColor RGBA white
                let mut ftab = Vec::new();
                ftab.extend_from_slice(&1u16.to_be_bytes());
                ftab.extend_from_slice(&1u16.to_be_bytes());
                let font = b"Sans";
                ftab.push(font.len() as u8);
                ftab.extend_from_slice(font);
                tx3g.extend_from_slice(&box_wrap(b"ftab", &ftab));
                (hdlr, box_wrap(b"tx3g", &tx3g))
            }
        };
        let nmhd = full_box(b"nmhd", 0, 0, &[]);
        let dinf = write_dinf();

        let mut stsd_body = Vec::with_capacity(4 + sample_entry.len());
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&sample_entry);
        let stsd = full_box(b"stsd", 0, 0, &stsd_body);

        let stsc = write_stsc_single_chunk(sample_count);
        let stco = write_stco_or_co64(chunk_offset, use_co64);

        let trak_pos = begin_box_into(out, b"trak")?;
        out.extend_from_slice(&tkhd)?;
        let mdia_pos = begin_box_into(out, b"mdia")?;
        out.extend_from_slice(&mdhd)?;
        out.extend_from_slice(&hdlr)?;
        let minf_pos = begin_box_into(out, b"minf")?;
        out.extend_from_slice(&nmhd)?;
        out.extend_from_slice(&dinf)?;
        let stbl_pos = begin_box_into(out, b"stbl")?;
        out.extend_from_slice(&stsd)?;
        write_stts_into(out, state.durations.as_slice(), sample_count, 1)?;
        out.extend_from_slice(&stsc)?;
        write_stsz_into(out, state.sizes.as_slice())?;
        out.extend_from_slice(&stco)?;
        end_box_into(out, stbl_pos)?;
        end_box_into(out, minf_pos)?;
        end_box_into(out, mdia_pos)?;
        end_box_into(out, trak_pos)
    }

    /// Build the user data box: chapters first, then the playback-only tags
    /// and the XMP metadata item.
    fn build_udta(&self, xmp_offset: u64) -> Option<Vec<u8>> {
        let mut children: Vec<Vec<u8>> = Vec::new();
        if let Some(chpl) = self.build_chapters() {
            children.push(chpl);
        }
        if let Some(ilst) = self.build_item_list(xmp_offset) {
            children.push(ilst);
        }
        if children.is_empty() {
            return None;
        }
        let mut body = Vec::new();
        for child in children {
            body.extend_from_slice(&child);
        }
        Some(box_wrap(b"udta", &body))
    }

    /// Nero chapter list, which players read for chapter navigation.
    fn build_chapters(&self) -> Option<Vec<u8>> {
        let chapters: Vec<&MarkerSpan> = self
            .chapters
            .iter()
            .filter(|m| m.kind == MarkerKind::Chapter)
            .take(255)
            .collect();
        if chapters.is_empty() {
            return None;
        }
        let mut body = Vec::new();
        body.extend_from_slice(&0u32.to_be_bytes());
        body.push(chapters.len() as u8);
        for chapter in chapters {
            let start_100ns = chapter.start_ms.saturating_mul(10_000);
            body.extend_from_slice(&start_100ns.to_be_bytes());
            let label = chapter.label.as_bytes();
            let len = label.len().min(255);
            body.push(len as u8);
            body.extend_from_slice(&label[..len]);
        }
        Some(full_box(b"chpl", 1, 0, &body))
    }

    /// The item list, holding only the tags a player shows, plus the XMP
    /// metadata item when one was supplied.
    fn build_item_list(&self, xmp_offset: u64) -> Option<Vec<u8>> {
        let ilst_body = if let Some(custom) = self.custom_ilst_body.as_ref() {
            if custom.is_empty() {
                None
            } else {
                Some(custom.clone())
            }
        } else {
            let mut items: Vec<Vec<u8>> = Vec::new();
            let title = super::metadata::sanitize_text(&self.tags.title);
            if !title.is_empty() {
                items.push(ilst_text(b"\xa9nam", &title));
            }
            if let Some(show) = self.tags.show.as_deref() {
                let show = super::metadata::sanitize_text(show);
                if !show.is_empty() {
                    items.push(ilst_text(b"\xa9alb", &show));
                }
            }
            if let Some(genre) = self.tags.genre.as_deref() {
                let genre = super::metadata::sanitize_text(genre);
                if !genre.is_empty() {
                    items.push(ilst_text(b"\xa9gen", &genre));
                }
            }
            if items.is_empty() {
                None
            } else {
                let mut body = Vec::new();
                for item in items {
                    body.extend_from_slice(&item);
                }
                Some(body)
            }
        };
        let has_xmp = !self.xmp.is_empty();
        if ilst_body.is_none() && !has_xmp {
            return None;
        }

        let mut hdlr_body = Vec::with_capacity(24);
        hdlr_body.extend_from_slice(&0u32.to_be_bytes());
        hdlr_body.extend_from_slice(b"mdir");
        hdlr_body.extend_from_slice(&[0u8; 12]);
        hdlr_body.push(0);
        let hdlr = full_box(b"hdlr", 0, 0, &hdlr_body);

        let mut meta_body = Vec::new();
        meta_body.extend_from_slice(&hdlr);
        if let Some(body) = ilst_body {
            let ilst = box_wrap(b"ilst", &body);
            meta_body.extend_from_slice(&ilst);
        }
        if has_xmp {
            meta_body.extend_from_slice(&self.build_xmp_item(xmp_offset));
        }
        Some(full_box(b"meta", 0, 0, &meta_body))
    }

    /// The description of the XMP item: one item entry, and its location as
    /// one extent at the absolute offset given. The offset is held in 64 bits
    /// so the item can sit past the 4 GiB boundary of a large media payload.
    fn build_xmp_item(&self, xmp_offset: u64) -> Vec<u8> {
        let mut infe_body = Vec::new();
        infe_body.extend_from_slice(&1u16.to_be_bytes());
        infe_body.extend_from_slice(&0u16.to_be_bytes());
        infe_body.extend_from_slice(b"mime");
        infe_body.extend_from_slice(b"XMP\0application/rdf+xml\0");
        let infe = full_box(b"infe", 2, 0, &infe_body);

        let mut iinf_body = Vec::new();
        iinf_body.extend_from_slice(&1u16.to_be_bytes());
        iinf_body.extend_from_slice(&infe);
        let iinf = full_box(b"iinf", 0, 0, &iinf_body);

        let mut iloc_body = Vec::new();
        // Version zero, 8-byte extent offset and length, no base offset.
        iloc_body.extend_from_slice(&[0x88, 0]);
        iloc_body.extend_from_slice(&1u16.to_be_bytes()); // item count
        iloc_body.extend_from_slice(&1u16.to_be_bytes()); // item ID
        iloc_body.extend_from_slice(&0u16.to_be_bytes()); // same file
        iloc_body.extend_from_slice(&1u16.to_be_bytes()); // extent count
        iloc_body.extend_from_slice(&xmp_offset.to_be_bytes());
        iloc_body.extend_from_slice(&(self.xmp.len() as u64).to_be_bytes());
        let iloc = full_box(b"iloc", 0, 0, &iloc_body);

        let mut body = Vec::new();
        body.extend_from_slice(&iinf);
        body.extend_from_slice(&iloc);
        body
    }
}

impl Drop for Mp4Writer {
    fn drop(&mut self) {
        // Release open handles before unlinking on early return.
        self.video_file.take();
        self.audio_files.clear();
        self.subtitle_files.clear();
        for scratch in &self.scratches {
            let _ = std::fs::remove_file(scratch);
        }
        if let Some(file) = self.output_file.take() {
            drop(file);
            let _ = std::fs::remove_file(&self.target);
        }
    }
}

pub fn open_unique_scratch_file(target: &Path, part: &str) -> R<(PathBuf, File)> {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(1);

    let base = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "output.mp4".to_string());
    let pid = std::process::id();

    for attempt in 0u64..32 {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let mut h1 = RandomState::new().build_hasher();
        h1.write_u32(pid);
        h1.write_u64(seq);
        h1.write_u128(nanos);
        h1.write_u64(attempt);
        let r1 = h1.finish();
        let mut h2 = RandomState::new().build_hasher();
        h2.write_u64(r1 ^ 0x9E37_79B9_7F4A_7C15);
        h2.write(part.as_bytes());
        let r2 = h2.finish();

        let candidate = target.with_file_name(format!(
            ".{base}.tmp-{pid:x}-{seq:x}-{r1:016x}{r2:016x}.{part}"
        ));
        if std::fs::symlink_metadata(&candidate).is_ok() {
            continue;
        }
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("Cannot open the scratch file: {e}")),
        }
    }
    Err("Cannot allocate a unique scratch file".into())
}

/// Encode one standard UTF-8 `ilst` metadata item (e.g. `©nam`, `©gen`, `©ART`, `©alb`, `©grp`, `©day`, `©dir`, `©wrt`).
pub fn encode_ilst_text(fourcc: &[u8; 4], text: &str) -> Vec<u8> {
    ilst_text(fourcc, text)
}

/// Encode one freeform iTunes `----` `ilst` metadata item (`mean` + `name` + UTF-8 `data`).
pub fn encode_ilst_freeform(mean: &str, name: &str, text: &str) -> Vec<u8> {
    let mean_box = full_box(b"mean", 0, 0, mean.as_bytes());
    let name_box = full_box(b"name", 0, 0, name.as_bytes());
    let mut data_body = Vec::with_capacity(4 + text.len());
    data_body.extend_from_slice(&0u32.to_be_bytes());
    data_body.extend_from_slice(text.as_bytes());
    let data_box = full_box(b"data", 0, 1, &data_body);
    let mut body = Vec::with_capacity(mean_box.len() + name_box.len() + data_box.len());
    body.extend_from_slice(&mean_box);
    body.extend_from_slice(&name_box);
    body.extend_from_slice(&data_box);
    box_wrap(b"----", &body)
}

fn ilst_text(fourcc: &[u8; 4], text: &str) -> Vec<u8> {
    let mut data_body = Vec::with_capacity(4 + text.len());
    data_body.extend_from_slice(&0u32.to_be_bytes());
    data_body.extend_from_slice(text.as_bytes());
    let data = full_box(b"data", 0, 1, &data_body);
    box_wrap(fourcc, &data)
}

fn box_wrap(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let total = (8 + body.len()) as u32;
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut fb = Vec::with_capacity(4 + body.len());
    fb.push(version);
    fb.push(((flags >> 16) & 0xFF) as u8);
    fb.push(((flags >> 8) & 0xFF) as u8);
    fb.push((flags & 0xFF) as u8);
    fb.extend_from_slice(body);
    box_wrap(fourcc, &fb)
}

fn soundtrack_audio_description(spec: &AudioTrackSpec, avg_bps: u32, header: &[u8]) -> Vec<u8> {
    Mp4Writer::audio_sample_description(spec, header, avg_bps, None)
}

fn build_ftyp(brand: Mp4Brand, video: &[u8; 4]) -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    match brand {
        Mp4Brand::Isom => {
            body.extend_from_slice(b"isom");
            body.extend_from_slice(&0x0000_0200u32.to_be_bytes());
            body.extend_from_slice(b"isom");
            body.extend_from_slice(b"iso2");
            body.extend_from_slice(if matches!(video, b"hvc1" | b"hev1") { video } else { b"avc1" });
            body.extend_from_slice(b"mp41");
        }
        Mp4Brand::M4a => {
            body.extend_from_slice(b"M4A ");
            body.extend_from_slice(&0u32.to_be_bytes());
            body.extend_from_slice(b"M4A ");
            body.extend_from_slice(b"mp42");
            body.extend_from_slice(b"isom");
            body.extend_from_slice(b"iso2");
        }
        Mp4Brand::QuickTime => {
            body.extend_from_slice(b"qt  ");
            body.extend_from_slice(&0x2005_0300u32.to_be_bytes());
            body.extend_from_slice(b"qt  ");
        }
    }
    box_wrap(b"ftyp", &body)
}

/// Pack a 3-letter lowercase ASCII ISO 639-2 code into the 15-bit MP4 language field.
pub fn pack_iso639_2(code: &[u8; 3]) -> u16 {
    let code = &normalize_iso639_2t(*code);
    let norm = |b: u8| -> u16 {
        let lo = b.to_ascii_lowercase();
        if (b'a'..=b'z').contains(&lo) {
            u16::from(lo - 0x60)
        } else {
            u16::from(b'u' - 0x60)
        }
    };
    ((norm(code[0]) & 0x1F) << 10) | ((norm(code[1]) & 0x1F) << 5) | (norm(code[2]) & 0x1F)
}

/// Unpack the 15-bit ISO/IEC 14496-12 `mdhd` language field into three lowercase ASCII letters.
/// Returns `[0, 0, 0]` when the field is unset or invalid.
fn unpack_iso639_2(packed: u16) -> [u8; 3] {
    let c0 = ((packed >> 10) & 0x1F) as u8;
    let c1 = ((packed >> 5) & 0x1F) as u8;
    let c2 = (packed & 0x1F) as u8;
    if (1..=26).contains(&c0) && (1..=26).contains(&c1) && (1..=26).contains(&c2) {
        [c0 + 0x60, c1 + 0x60, c2 + 0x60]
    } else {
        [0, 0, 0]
    }
}

/// Normalize ISO 639-2/B bibliographic codes to the terminologic codes that
/// ISO/IEC 14496-12 requires in the movie header.
fn normalize_iso639_2t(code: [u8; 3]) -> [u8; 3] {
    let lower = [
        code[0].to_ascii_lowercase(),
        code[1].to_ascii_lowercase(),
        code[2].to_ascii_lowercase(),
    ];
    match &lower {
        b"fre" => *b"fra",
        b"ger" => *b"deu",
        b"dut" => *b"nld",
        b"chi" => *b"zho",
        b"cze" => *b"ces",
        b"gre" => *b"ell",
        b"rum" => *b"ron",
        b"slo" => *b"slk",
        b"per" => *b"fas",
        b"alb" => *b"sqi",
        b"arm" => *b"hye",
        b"baq" => *b"eus",
        b"bur" => *b"mya",
        b"geo" => *b"kat",
        b"ice" => *b"isl",
        b"mac" => *b"mkd",
        b"mao" => *b"mri",
        b"may" => *b"msa",
        b"tib" => *b"bod",
        b"wel" => *b"cym",
        _ => lower,
    }
}

pub fn write_esds_aac(asc: &[u8; 2], bitrate_bps: u32) -> Vec<u8> {
    aac_descriptor(asc, bitrate_bps)
}

fn aac_descriptor(asc: &[u8], bitrate_bps: u32) -> Vec<u8> {
    fn descriptor(to: &mut Vec<u8>, tag: u8, payload: &[u8]) {
        to.push(tag);
        for shift in [21, 14, 7] {
            if payload.len() >> shift != 0 {
                to.push(((payload.len() >> shift) & 0x7f) as u8 | 0x80);
            }
        }
        to.push((payload.len() & 0x7f) as u8);
        to.extend_from_slice(payload);
    }
    let mut decoder = vec![0x40, 0x15, 0, 6, 0];
    decoder.extend_from_slice(&bitrate_bps.to_be_bytes());
    decoder.extend_from_slice(&bitrate_bps.to_be_bytes());
    descriptor(&mut decoder, 0x05, asc);
    let mut stream = vec![0, 1, 0];
    descriptor(&mut stream, 0x04, &decoder);
    descriptor(&mut stream, 0x06, &[2]);
    let mut body = Vec::new();
    descriptor(&mut body, 0x03, &stream);
    full_box(b"esds", 0, 0, &body)
}

/// Build the ISO/IEC 14496-1 `esds` descriptor for a DVD VobSub (`mp4s`)
/// track carrying `objectTypeIndication = 0xE0` and the 64-byte YUV CLUT.
fn write_esds_vobsub(palette_yuv: &[u8; 64]) -> Vec<u8> {
    let dec_specific_len = 2 + palette_yuv.len(); // tag(1) + len(1) + 64 = 66
    let dec_config_body_len = 13 + dec_specific_len; // 79
    let es_desc_body_len = 3 + (2 + dec_config_body_len) + 3; // 3 + 81 + 3 = 87

    let mut body = Vec::with_capacity(2 + es_desc_body_len);
    body.push(0x03); // ES_DescrTag
    body.push(es_desc_body_len as u8);
    body.extend_from_slice(&0u16.to_be_bytes()); // ES_ID
    body.push(0x00); // flags

    body.push(0x04); // DecoderConfigDescrTag
    body.push(dec_config_body_len as u8);
    body.push(0xE0); // objectTypeIndication = DVD Subpicture (VobSub)
    body.push(0xE1); // streamType = 0x38 (private subtitle) << 2 | 1
    body.extend_from_slice(&[0x00, 0x00, 0x00]); // bufferSizeDB
    body.extend_from_slice(&64_000u32.to_be_bytes()); // maxBitrate
    body.extend_from_slice(&0u32.to_be_bytes()); // avgBitrate

    body.push(0x05); // DecSpecificInfoTag
    body.push(palette_yuv.len() as u8);
    body.extend_from_slice(palette_yuv);

    body.push(0x06); // SLConfigDescrTag
    body.push(0x01);
    body.push(0x02);

    full_box(b"esds", 0, 0, &body)
}

/// Build the 3-byte ETSI TS 102 366 `dac3` box from the first AC-3 syncframe header.
fn write_dac3(header: &[u8]) -> Vec<u8> {
    let mut fscod = 0u8;
    let mut bsid = 8u8;
    let mut bsmod = 0u8;
    let mut acmod = 2u8;
    let mut lfeon = 0u8;
    let mut bit_rate_code = 15u8;

    if header.len() >= 7 && header[0] == 0x0B && header[1] == 0x77 {
        fscod = (header[4] >> 6) & 0x03;
        let frmsizecod = header[4] & 0x3F;
        bit_rate_code = (frmsizecod >> 1).min(18);
        bsid = (header[5] >> 3) & 0x1F;
        bsmod = header[5] & 0x07;
        acmod = (header[6] >> 5) & 0x07;
        let mut bit_pos = 3usize;
        if (acmod & 1) != 0 && acmod != 1 {
            bit_pos += 2;
        }
        if (acmod & 4) != 0 {
            bit_pos += 2;
        }
        if acmod == 2 {
            bit_pos += 2;
        }
        let byte_idx = 6 + (bit_pos / 8);
        let bit_in_byte = 7 - (bit_pos % 8);
        if byte_idx < header.len() {
            lfeon = (header[byte_idx] >> bit_in_byte) & 1;
        }
    }

    let word: u32 = (u32::from(fscod & 0x03) << 22)
        | (u32::from(bsid & 0x1F) << 17)
        | (u32::from(bsmod & 0x07) << 14)
        | (u32::from(acmod & 0x07) << 11)
        | (u32::from(lfeon & 0x01) << 10)
        | (u32::from(bit_rate_code & 0x1F) << 5);
    let payload = [
        ((word >> 16) & 0xFF) as u8,
        ((word >> 8) & 0xFF) as u8,
        (word & 0xFF) as u8,
    ];
    box_wrap(b"dac3", &payload)
}

fn write_dinf() -> Vec<u8> {
    let url = full_box(b"url ", 0, 1, &[]);
    let mut dref_body = Vec::with_capacity(4 + url.len());
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url);
    let dref = full_box(b"dref", 0, 0, &dref_body);
    box_wrap(b"dinf", &dref)
}

fn write_hdlr(handler_type: &[u8; 4], name: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(24 + name.len());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(handler_type);
    body.extend_from_slice(&[0u8; 12]);
    body.extend_from_slice(name.as_bytes());
    body.push(0);
    full_box(b"hdlr", 0, 0, &body)
}

fn audio_description_for_spec(spec: &AudioTrackSpec, avg_bps: u32, header: &[u8]) -> Vec<u8> {
    let sr = spec.sample_rate.max(1);
    let (fourcc, sample_bits, codec_cfg) = match &spec.codec {
        AudioCodec::Aac {
            audio_specific_config,
        } => (
            b"mp4a",
            16u16,
            write_esds_aac(audio_specific_config, avg_bps),
        ),
        AudioCodec::Ac3 => (b"ac-3", 16u16, write_dac3(header)),
        AudioCodec::Alac { magic_cookie } => {
            let bits = magic_cookie.get(5).copied().map(u16::from).unwrap_or(24);
            (b"alac", bits, full_box(b"alac", 0, 0, magic_cookie))
        }
        AudioCodec::Pcm { depth } => {
            let fmt = PcmFormat::output(*depth);
            let cfg = if matches!(
                fmt.depth,
                PcmDepth::Bits24 | PcmDepth::Float32 | PcmDepth::Float64
            ) {
                let flag = u16::from(fmt.order == PcmOrder::Little);
                box_wrap(b"enda", &flag.to_be_bytes())
            } else {
                Vec::new()
            };
            (fmt.entry, fmt.depth.bits(), cfg)
        }
    };

    let mut entry_body = Vec::with_capacity(28 + codec_cfg.len());
    entry_body.extend_from_slice(&[0u8; 6]);
    entry_body.extend_from_slice(&1u16.to_be_bytes());
    entry_body.extend_from_slice(&[0u8; 8]);
    entry_body.extend_from_slice(&spec.channels.to_be_bytes());
    entry_body.extend_from_slice(&sample_bits.to_be_bytes());
    entry_body.extend_from_slice(&0u16.to_be_bytes());
    entry_body.extend_from_slice(&0u16.to_be_bytes());
    entry_body.extend_from_slice(&(sr.min(0xFFFF) << 16).to_be_bytes());
    entry_body.extend_from_slice(&codec_cfg);
    let sample_entry = box_wrap(fourcc, &entry_body);

    let mut stsd_body = Vec::with_capacity(4 + sample_entry.len());
    stsd_body.extend_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&sample_entry);
    full_box(b"stsd", 0, 0, &stsd_body)
}

/// Sample table for a replacement sound stream stored in one contiguous chunk.
/// The caller supplies durations in the original media clock, preserving edits.
pub fn audio_sample_table(
    spec: &AudioTrackSpec,
    bitrate: u32,
    offset: u64,
    durations: &[u32],
    sizes: &[u32],
    yolo: bool,
) -> R<Vec<u8>> {
    let count = u32::try_from(sizes.len()).map_err(|_| "Too many audio packets")?;
    if count == 0 || durations.len() != sizes.len() {
        return Err("Incomplete replacement audio table".into());
    }
    let mut out = AccountedVec::new("soundtrack sample table", yolo);
    let start = begin_box_into(&mut out, b"stbl")?;
    out.extend_from_slice(&audio_description_for_spec(spec, bitrate, &[]))?;
    write_stts_into(&mut out, durations, count, 1)?;
    out.extend_from_slice(&write_stsc_single_chunk(count))?;
    write_stsz_into(&mut out, sizes)?;
    out.extend_from_slice(&write_stco_or_co64(offset, false))?;
    end_box_into(&mut out, start)?;
    Ok(out.into_parts().0)
}

fn audio_description(
    fourcc: &[u8; 4],
    channels: u16,
    bits: u16,
    rate: u32,
    config: &[u8],
) -> Vec<u8> {
    let mut entry = Vec::with_capacity(28 + config.len());
    entry.extend_from_slice(&[0u8; 6]);
    entry.extend_from_slice(&1u16.to_be_bytes());
    entry.extend_from_slice(&[0u8; 8]);
    entry.extend_from_slice(&channels.to_be_bytes());
    entry.extend_from_slice(&bits.to_be_bytes());
    entry.extend_from_slice(&[0u8; 4]);
    entry.extend_from_slice(&(rate.min(0xFFFF) << 16).to_be_bytes());
    entry.extend_from_slice(config);
    let mut body = 1u32.to_be_bytes().to_vec();
    body.extend(box_wrap(fourcc, &entry));
    full_box(b"stsd", 0, 0, &body)
}

fn write_stco_or_co64(offset: u64, force_co64: bool) -> Vec<u8> {
    if force_co64 || offset > u64::from(u32::MAX) {
        let mut body = Vec::with_capacity(12);
        body.extend_from_slice(&1u32.to_be_bytes());
        body.extend_from_slice(&offset.to_be_bytes());
        full_box(b"co64", 0, 0, &body)
    } else {
        let mut body = Vec::with_capacity(8);
        body.extend_from_slice(&1u32.to_be_bytes());
        body.extend_from_slice(&(offset as u32).to_be_bytes());
        full_box(b"stco", 0, 0, &body)
    }
}

fn write_stsc_single_chunk(sample_count: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(16);
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&sample_count.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    full_box(b"stsc", 0, 0, &body)
}

fn begin_box_into(out: &mut AccountedVec<u8>, fourcc: &[u8; 4]) -> R<usize> {
    let start = out.len();
    out.extend_from_slice(&0u32.to_be_bytes())?;
    out.extend_from_slice(fourcc)?;
    Ok(start)
}

fn begin_full_box_into(
    out: &mut AccountedVec<u8>,
    fourcc: &[u8; 4],
    version: u8,
    flags: u32,
) -> R<usize> {
    let start = begin_box_into(out, fourcc)?;
    let vf = ((version as u32) << 24) | (flags & 0x00FF_FFFF);
    out.extend_from_slice(&vf.to_be_bytes())?;
    Ok(start)
}

fn end_box_into(out: &mut AccountedVec<u8>, start: usize) -> R<()> {
    let len = u32::try_from(out.len().saturating_sub(start))
        .map_err(|_| "MP4 metadata box exceeds 32-bit size limit".to_string())?;
    out.as_mut_slice()[start..start + 4].copy_from_slice(&len.to_be_bytes());
    Ok(())
}

fn write_stts_into(
    out: &mut AccountedVec<u8>,
    durations: &[u32],
    sample_count: u32,
    default_delta: u32,
) -> R<()> {
    let stts_pos = begin_full_box_into(out, b"stts", 0, 0)?;
    if durations.is_empty() {
        out.extend_from_slice(&1u32.to_be_bytes())?;
        out.extend_from_slice(&sample_count.to_be_bytes())?;
        out.extend_from_slice(&default_delta.to_be_bytes())?;
    } else {
        let count_pos = out.len();
        out.extend_from_slice(&0u32.to_be_bytes())?;
        let mut runs = 0u32;
        for run in durations.chunk_by(|a, b| a == b) {
            runs += 1;
            out.extend_from_slice(&(run.len() as u32).to_be_bytes())?;
            out.extend_from_slice(&run[0].to_be_bytes())?;
        }
        out.as_mut_slice()[count_pos..count_pos + 4].copy_from_slice(&runs.to_be_bytes());
    }
    end_box_into(out, stts_pos)
}

fn write_stsz_into(out: &mut AccountedVec<u8>, sizes: &[u32]) -> R<()> {
    let stsz_pos = begin_full_box_into(out, b"stsz", 0, 0)?;
    out.extend_from_slice(&0u32.to_be_bytes())?;
    out.extend_from_slice(&(sizes.len() as u32).to_be_bytes())?;
    for &sz in sizes {
        out.extend_from_slice(&sz.to_be_bytes())?;
    }
    end_box_into(out, stsz_pos)
}

fn identity_matrix() -> [u8; 36] {
    let mut m = [0u8; 36];
    m[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    m[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    m[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    m
}

/// One track of an existing MP4 file, read back from its sample tables.
#[derive(Debug, Clone)]
pub struct Mp4Track {
    pub handler: [u8; 4],
    pub language: [u8; 3],
    pub name: String,
    pub enabled: bool,
    pub alternate_group: u16,
    pub codec: String,
    pub width: u32,
    pub height: u32,
    /// Pixel aspect ratio (`(h_spacing, v_spacing)`) from the visual sample
    /// entry's `pasp` box, when present and non-zero.
    pub pixel_aspect: Option<(u32, u32)>,
    pub sample_rate: u32,
    pub channels: u16,
    pub avcc_record: Vec<u8>,
    pub field_order: Option<(u8, u8)>,
    pub color_primaries: Option<u8>,
    pub transfer_characteristics: Option<u8>,
    pub matrix_coefficients: Option<u8>,
    pub full_range: Option<bool>,
    pub color_nclx: Option<(u16, u16, u16, bool)>,
    /// Container colour description from a `colr` (`nclx`/`nclc`) box:
    /// `(primaries, transfer, matrix_coefficients, full_range)`.
    pub color_description: Option<(u16, u16, u16, Option<bool>)>,
    /// Container ICC colour profile from a `colr` (`rICC`/`prof`) box.
    pub color_icc: Option<Vec<u8>>,
    /// The boxes of the visual sample entry that carry the high dynamic
    /// range signalling of the picture: the colour description, the
    /// mastering display colour volume, the content light level and the
    /// HDR configuration records (`dvcC`/`dvvC`).
    pub hdr_boxes: Vec<([u8; 4], Vec<u8>)>,
    pub audio_specific_config: [u8; 2],
    pub audio_specific_config_raw: Vec<u8>,
    pub alac_cookie: Vec<u8>,
    pub pcm: Option<PcmFormat>,
    pub is_ac3: bool,
    pub timescale: u32,
    pub pcm_little_endian: bool,
    pub sample_delta: u32,
    /// Decode duration of each sample, expanded from the `stts` runs.
    pub sample_durations: Vec<u32>,
    /// The length of the track in the units of its clock.
    ///
    /// A track whose pictures do not all last the same time is longer than
    /// the sample count alone says, so the whole table is added up here.
    pub duration_ticks: u64,
    /// First presented decode tick after encoder delay.
    pub media_start: u64,
    /// Exact start delay numerator in `start_delay_timescale` ticks.
    pub start_delay_ticks: u64,
    /// Clock (ticks per second) for `start_delay_ticks`.
    pub start_delay_timescale: u32,
    /// Empty-edit delay before first presented sample, in `movie_timescale` ticks.
    pub edit_delay_ticks: u64,
    /// Movie header (`mvhd`) timescale used for `edit_delay_ticks`.
    pub movie_timescale: u32,
    pub start_delay_ms: u64,
    pub sizes: Vec<u32>,
    pub offsets: Vec<u64>,
    pub sync_samples: Vec<u32>,
    /// Media ticks in decode order (unsigned ctts v0 or signed v1).
    pub composition_offsets: Vec<i64>,
}

/// One display interval on the track's clock, relative to the first PTS.
#[derive(Debug, PartialEq, Eq)]
pub struct PresentedSample {
    pub decode_index: usize,
    pub pts: u64,
    pub duration: u64,
}

pub struct PresentationTimeline {
    pub samples: Vec<PresentedSample>,
    pub duration_ticks: u64,
}

impl Mp4Track {
    /// Resolve signed composition times before normalizing the origin.
    /// A ctts offset already uses the same media ticks as stts.
    pub fn presentation_timeline(&self) -> R<PresentationTimeline> {
        let mut ordered = Vec::with_capacity(self.sizes.len());
        let mut dts = 0u64;
        for index in 0..self.sizes.len() {
            let offset = self.composition_offsets.get(index).copied().unwrap_or(0);
            ordered.push((i128::from(dts) + i128::from(offset), index));
            let delta = self
                .sample_durations
                .get(index)
                .copied()
                .unwrap_or(self.sample_delta);
            dts = dts
                .checked_add(u64::from(delta))
                .ok_or("MP4 decode time overflow")?;
        }
        ordered.sort_unstable(); // Break equal PTS ties in decode order.
        let origin = ordered.first().map_or(0, |pair| pair.0);
        let duration_ticks = if self.duration_ticks == 0 {
            dts
        } else {
            self.duration_ticks
        };
        let end = origin + i128::from(duration_ticks);
        let mut samples = Vec::with_capacity(ordered.len());
        for (rank, &(pts, decode_index)) in ordered.iter().enumerate() {
            let until = ordered.get(rank + 1).map_or(end, |next| next.0);
            samples.push(PresentedSample {
                decode_index,
                pts: u64::try_from(pts - origin).map_err(|_| "MP4 presentation time overflow")?,
                duration: u64::try_from(until - pts)
                    .map_err(|_| "MP4 presentation time exceeds the track end")?,
            });
        }
        Ok(PresentationTimeline {
            samples,
            duration_ticks,
        })
    }

    /// Decode complete PCM frames directly from their packets.
    pub fn read_pcm_samples(&self, file: &mut File) -> R<Vec<f32>> {
        let format = self.pcm.ok_or("Missing or invalid PCM descriptor")?;
        let mut samples = Vec::new();
        let mut packet = Vec::new();
        for index in 0..self.sizes.len() {
            read_sample_into(file, self, index, &mut packet)?;
            format.decode(&packet, usize::from(self.channels), &mut samples)?;
        }
        Ok(samples)
    }

    /// Decode complete PCM frames directly from their packets into 64-bit floats.
    pub fn read_pcm_samples_f64(&self, file: &mut File) -> R<Vec<f64>> {
        let format = self.pcm.ok_or("Missing or invalid PCM descriptor")?;
        let mut samples = Vec::new();
        let mut packet = Vec::new();
        for index in 0..self.sizes.len() {
            read_sample_into(file, self, index, &mut packet)?;
            format.decode_f64(&packet, usize::from(self.channels), &mut samples)?;
        }
        Ok(samples)
    }

    /// True when the track holds an H.264 video stream.
    pub fn is_video(&self) -> bool {
        &self.handler == b"vide"
    }

    /// True when the track holds an audio stream.
    pub fn is_audio(&self) -> bool {
        &self.handler == b"soun"
    }

    /// True when the track holds a subtitle / subpicture stream.
    pub fn is_subtitle(&self) -> bool {
        matches!(
            &self.handler,
            b"subp" | b"subt" | b"sbtl" | b"text" | b"clcp"
        )
    }

    /// Raw AudioSpecificConfig bytes from `esds` (preserving any trailing
    /// sync extension such as explicit backward-compatible SBR/PS signaling).
    pub fn aac_config(&self) -> &[u8] {
        if !self.audio_specific_config_raw.is_empty() {
            &self.audio_specific_config_raw
        } else {
            &self.audio_specific_config
        }
    }

    /// The composition offset of one sample in frames.
    ///
    /// The file holds the offset in the ticks of the media timescale, the same
    /// unit as the length of a sample, so the offset in frames is the offset
    /// in ticks over the length of one sample.
    pub fn composition_offset_frames(&self, index: usize) -> i32 {
        let delta = i64::from(self.sample_delta.max(1));
        let frames = self.composition_offsets.get(index).copied().unwrap_or(0) / delta;
        frames.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }
}

/// Zero-allocation iterator over the boxes inside a byte range, yielding
/// each box's four-character code and payload `(start, end)` range.
struct BoxIter<'a> {
    data: &'a [u8],
    pos: usize,
    done: bool,
}

impl<'a> Iterator for BoxIter<'a> {
    type Item = ([u8; 4], (usize, usize));

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.pos + 8 > self.data.len() {
            return None;
        }
        let pos = self.pos;
        let size = u32::from_be_bytes([
            self.data[pos],
            self.data[pos + 1],
            self.data[pos + 2],
            self.data[pos + 3],
        ]) as usize;
        let mut fourcc = [0u8; 4];
        fourcc.copy_from_slice(&self.data[pos + 4..pos + 8]);
        let (start, end) = if size == 1 {
            if pos + 16 > self.data.len() {
                self.done = true;
                return None;
            }
            let large = u64::from_be_bytes([
                self.data[pos + 8],
                self.data[pos + 9],
                self.data[pos + 10],
                self.data[pos + 11],
                self.data[pos + 12],
                self.data[pos + 13],
                self.data[pos + 14],
                self.data[pos + 15],
            ]);
            let Some(end) = usize::try_from(large)
                .ok()
                .and_then(|len| pos.checked_add(len))
            else {
                self.done = true;
                return None;
            };
            (pos + 16, end)
        } else if size == 0 {
            (pos + 8, self.data.len())
        } else {
            let Some(end) = pos.checked_add(size) else {
                self.done = true;
                return None;
            };
            (pos + 8, end)
        };
        // An empty padding box is valid, including between ftyp and mdat.
        if end < start || end > self.data.len() {
            self.done = true;
            return None;
        }
        if size == 0 {
            self.done = true;
        } else {
            self.pos = end;
        }
        Some((fourcc, (start, end)))
    }
}

fn iter_boxes(data: &[u8]) -> BoxIter<'_> {
    BoxIter {
        data,
        pos: 0,
        done: false,
    }
}

/// The boxes inside a byte range, as a four character code and a payload range.
/// Kept for callers added on master after this lane replaced the collector with iter_boxes.
pub fn boxes(data: &[u8]) -> Vec<([u8; 4], (usize, usize))> {
    iter_boxes(data).collect()
}

/// Find one box among the children of another box.
pub fn find_box<'a>(data: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    iter_boxes(data)
        .find(|(code, _)| code == fourcc)
        .map(|(_, (start, end))| &data[start..end])
}

/// Find a box among the children of a sample entry.
///
/// A visual sample entry carries seventy-eight bytes of its own before its
/// children begin and an audio sample entry carries twenty-eight, so the
/// children are read from that point rather than from the start of the
/// entry.
fn find_child_box<'a>(body: &'a [u8], offset: usize, fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    let rest = body.get(offset..)?;
    iter_boxes(rest)
        .find(|(code, _)| code == fourcc)
        .map(|(_, (start, end))| &rest[start..end])
}

/// Copy the high dynamic range signalling boxes of a visual sample entry's
/// child payload (`body[78..]`), reserving R16 memory budget before each
/// allocation.
///
/// The bodies are kept byte for byte, so a record the product does not
/// interpret is still carried into the file it belongs in.
fn copy_hdr_boxes_budgeted(
    children: &[u8],
    yolo: bool,
) -> R<(Vec<([u8; 4], Vec<u8>)>, Vec<BudgetLease>)> {
    let mut hdr_boxes = Vec::new();
    let mut leases = Vec::new();
    for (code, (start, end)) in iter_boxes(children) {
        if !matches!(&code, b"colr" | b"mdcv" | b"clli" | b"dvcC" | b"dvvC") {
            continue;
        }
        if let Some(slice) = children.get(start..end) {
            let (body, lease) = copy_slice_budgeted(
                slice,
                "mp4_reader:track_config",
                "MP4 HDR signalling box",
                yolo,
            )?;
            hdr_boxes.push((code, body));
            leases.push(lease);
        }
    }
    Ok((hdr_boxes, leases))
}

/// Read one top-level box without loading the rest of the file.
///
/// The movie header carries the track tables, so a feature-length payload
/// never has to be read into memory just to inspect what the file holds.
pub fn top_level_box(path: &Path, wanted: &[u8; 4]) -> R<Vec<u8>> {
    let (data, _lease) = top_level_box_budgeted(path, wanted, true)?.into_parts();
    Ok(data)
}

/// Read one top-level box without loading the rest of the file, accounting for
/// its heap allocation against the active R16 memory budget (uncapped in YOLO).
pub fn top_level_box_budgeted(path: &Path, wanted: &[u8; 4], yolo: bool) -> R<AccountedVec<u8>> {
    let mut file = File::open(path).map_err(|e| format!("Cannot read the source: {e}"))?;
    let len = file
        .metadata()
        .map_err(|e| format!("Cannot read the source: {e}"))?
        .len();
    let mut position = 0u64;
    while position.saturating_add(8) <= len {
        file.seek(SeekFrom::Start(position))
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        let mut header = [0u8; 16];
        file.read_exact(&mut header[..8])
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        let mut size = u64::from(u32::from_be_bytes([
            header[0], header[1], header[2], header[3],
        ]));
        let code = [header[4], header[5], header[6], header[7]];
        let mut header_len = 8u64;
        if size == 1 {
            file.read_exact(&mut header[8..16])
                .map_err(|e| format!("Cannot read the source: {e}"))?;
            size = u64::from_be_bytes([
                header[8], header[9], header[10], header[11], header[12], header[13], header[14],
                header[15],
            ]);
            header_len = 16;
        } else if size == 0 {
            size = len - position;
        }
        let Some(end) = position.checked_add(size) else {
            break;
        };
        if size < header_len || end > len {
            break;
        }
        if &code == wanted {
            let body = usize::try_from(size - header_len)
                .map_err(|_| "The MP4 header is too large to read".to_string())?;
            let mut data = AccountedVec::try_with_exact_capacity(
                body,
                "mp4_reader:moov",
                "MP4 movie header box",
                yolo,
            )?;
            data.resize_filled(body, 0u8, "MP4 movie header box")?;
            file.read_exact(data.as_mut_slice())
                .map_err(|e| format!("Cannot read the source: {e}"))?;
            return Ok(data);
        }
        position = end;
    }
    Err("Not an MP4 file".into())
}

/// Read the Nero chapter markers (`moov/udta/chpl`) of an existing MP4 file.
pub fn read_chapters(path: &Path) -> R<Vec<MarkerSpan>> {
    let yolo = disc_library::memory_budget::effective_config()
        .mode
        .is_yolo();
    let moov_data = top_level_box_budgeted(path, b"moov", yolo)?;
    let Some(udta) = find_box(&moov_data, b"udta") else {
        return Ok(Vec::new());
    };
    let Some(chpl) = find_box(udta, b"chpl") else {
        return Ok(Vec::new());
    };
    // Full box: 4 bytes version/flags + 4 bytes reserved + 1 byte count
    if chpl.len() < 9 {
        return Ok(Vec::new());
    }
    let count = usize::from(chpl[8]);
    let mut pos = 9usize;
    let mut chapters = Vec::with_capacity(count);
    for idx in 0..count {
        if pos + 9 > chpl.len() {
            break;
        }
        let start_100ns = u64::from_be_bytes([
            chpl[pos],
            chpl[pos + 1],
            chpl[pos + 2],
            chpl[pos + 3],
            chpl[pos + 4],
            chpl[pos + 5],
            chpl[pos + 6],
            chpl[pos + 7],
        ]);
        let label_len = usize::from(chpl[pos + 8]);
        pos += 9;
        if pos + label_len > chpl.len() {
            break;
        }
        let label = String::from_utf8_lossy(&chpl[pos..pos + label_len])
            .trim()
            .to_owned();
        pos += label_len;
        let start_ms = start_100ns / 10_000;
        chapters.push(MarkerSpan {
            start_ms,
            end_ms: start_ms,
            kind: MarkerKind::Chapter,
            label: if label.is_empty() {
                format!("Chapter {}", idx + 1)
            } else {
                label
            },
        });
    }
    for i in 0..chapters.len().saturating_sub(1) {
        let next_start = chapters[i + 1].start_ms;
        chapters[i].end_ms = next_start.max(chapters[i].start_ms);
    }
    Ok(chapters)
}

/// Read the embedded MP4 title (`moov/udta/meta/ilst/©nam/data`), if present.
pub fn read_mp4_title(path: &Path) -> R<Option<String>> {
    let moov_data = top_level_box(path, b"moov")?;
    let Some(udta) = find_box(&moov_data, b"udta") else {
        return Ok(None);
    };
    let Some(meta) = find_box(udta, b"meta") else {
        return Ok(None);
    };
    if meta.len() < 4 {
        return Ok(None);
    }
    let Some(ilst) = find_box(&meta[4..], b"ilst") else {
        return Ok(None);
    };
    let Some(nam) = find_box(ilst, b"\xa9nam") else {
        return Ok(None);
    };
    let Some(data) = find_box(nam, b"data") else {
        return Ok(None);
    };
    // Apple iTunes `data` full-box payload: 4 bytes type/flags + 4 bytes locale + UTF-8 bytes.
    if data.len() < 8 {
        return Ok(None);
    }
    let text = String::from_utf8_lossy(&data[8..]).trim().to_owned();
    Ok((!text.is_empty()).then_some(text))
}

#[derive(Clone, Copy)]
pub struct TopLevelAtom {
    pub tag: [u8; 4],
    pub pos: u64,
    pub header_len: u64,
    pub size: u64,
}

pub fn scan_top_level_atoms(file: &mut File, file_len: u64) -> R<Vec<TopLevelAtom>> {
    let mut atoms = Vec::new();
    let mut pos = 0u64;
    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Cannot seek MP4: {e}"))?;
        let mut hdr = [0u8; 16];
        let to_read = usize::try_from((file_len - pos).min(16)).unwrap_or(8);
        file.read_exact(&mut hdr[..to_read])
            .map_err(|e| format!("Cannot read MP4 header: {e}"))?;
        let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let tag = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let (header_len, size) = if size32 == 1 {
            if to_read < 16 {
                return Err("Truncated 64-bit MP4 box header".into());
            }
            (
                16u64,
                u64::from_be_bytes([
                    hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
                ]),
            )
        } else if size32 == 0 {
            (8u64, file_len - pos)
        } else {
            (8u64, u64::from(size32))
        };
        if size < header_len || pos.checked_add(size).is_none_or(|end| end > file_len) {
            return Err("Invalid MP4 box size".into());
        }
        atoms.push(TopLevelAtom {
            tag,
            pos,
            header_len,
            size,
        });
        pos += size;
    }
    Ok(atoms)
}

/// Rebuild `udta` replacing `meta/ilst/©nam` with `clean_title` while preserving
/// `chpl` chapters, non-meta `udta` children, and non-provenance `ilst` items
/// (automatically stripping forbidden provenance boxes such as `©too`).
fn rebuild_udta_with_title(
    existing_udta_body: Option<&[u8]>,
    clean_title: &str,
    hdlr_extra_nuls: usize,
    free_pad_bytes: usize,
) -> Vec<u8> {
    let mut other_udta_children: Vec<Vec<u8>> = Vec::new();
    let mut preserved_ilst_items: Vec<Vec<u8>> = Vec::new();
    if let Some(udta_body) = existing_udta_body {
        for (code, (start, end)) in iter_boxes(udta_body) {
            if &code == b"meta" {
                let meta_body = &udta_body[start..end];
                if meta_body.len() >= 4 {
                    if let Some(ilst) = find_box(&meta_body[4..], b"ilst") {
                        for (item_code, (is, ie)) in iter_boxes(ilst) {
                            if &item_code == b"\xa9nam"
                                || super::metadata::FORBIDDEN_MP4_BOXES.contains(&&item_code)
                            {
                                continue;
                            }
                            preserved_ilst_items.push(box_wrap(&item_code, &ilst[is..ie]));
                        }
                    }
                }
            } else if &code == b"free" {
                // Regenerated on demand below when matching exact length.
            } else {
                other_udta_children.push(box_wrap(&code, &udta_body[start..end]));
            }
        }
    }

    let mut ilst_body = Vec::new();
    if !clean_title.is_empty() {
        ilst_body.extend_from_slice(&ilst_text(b"\xa9nam", clean_title));
    }
    for item in preserved_ilst_items {
        ilst_body.extend_from_slice(&item);
    }
    let ilst = box_wrap(b"ilst", &ilst_body);

    let mut hdlr_body = Vec::with_capacity(25 + hdlr_extra_nuls);
    hdlr_body.extend_from_slice(&0u32.to_be_bytes());
    hdlr_body.extend_from_slice(b"mdir");
    hdlr_body.extend_from_slice(&[0u8; 12]);
    hdlr_body.push(0);
    hdlr_body.resize(hdlr_body.len() + hdlr_extra_nuls, 0);
    let hdlr = full_box(b"hdlr", 0, 0, &hdlr_body);

    let mut meta_body = Vec::with_capacity(hdlr.len() + ilst.len());
    meta_body.extend_from_slice(&hdlr);
    meta_body.extend_from_slice(&ilst);
    let meta = full_box(b"meta", 0, 0, &meta_body);

    let mut udta_body = Vec::new();
    for child in other_udta_children {
        udta_body.extend_from_slice(&child);
    }
    udta_body.extend_from_slice(&meta);
    if free_pad_bytes >= 8 {
        let free_payload = vec![0u8; free_pad_bytes - 8];
        udta_body.extend_from_slice(&box_wrap(b"free", &free_payload));
    }
    box_wrap(b"udta", &udta_body)
}

fn replace_moov_udta(moov_body: &[u8], new_udta: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(moov_body.len() + new_udta.len());
    let mut replaced = false;
    for (code, (start, end)) in iter_boxes(moov_body) {
        if &code == b"udta" {
            if !replaced {
                out.extend_from_slice(new_udta);
                replaced = true;
            }
        } else {
            out.extend_from_slice(&box_wrap(&code, &moov_body[start..end]));
        }
    }
    if !replaced {
        out.extend_from_slice(new_udta);
    }
    box_wrap(b"moov", &out)
}

/// Rewrite the XMP item's single extent offset to its absolute file
/// position. The item is built at its position inside the media payload and
/// the movie header is serialized before that position is known; the offset
/// field is a fixed eight bytes wide, so writing it in place leaves the
/// header size, and every other offset, in place.
fn patch_xmp_item_offset(moov_box: &mut [u8], xmp_offset: u64) -> R<()> {
    let mut body = moov_box;
    for code in [b"moov", b"udta", b"meta", b"iloc"] {
        let (_, (start, end)) = iter_boxes(body)
            .find(|(tag, _)| tag == code)
            .ok_or("The movie header carries no XMP item location")?;
        body = &mut body[start..end];
        if code == b"meta" {
            body = body.get_mut(4..).ok_or("Truncated metadata box")?;
        }
    }
    if body.len() != 30 || body[..14] != [0, 0, 0, 0, 0x88, 0, 0, 1, 0, 1, 0, 0, 0, 1] {
        return Err("Invalid XMP item extent".into());
    }
    body[14..22].copy_from_slice(&xmp_offset.to_be_bytes());
    Ok(())
}

/// Shift chunk offsets when a faststart movie header grows.
fn shift_moov_chunk_offsets(moov_box: &mut [u8], delta: i64) -> R<()> {
    fn patch_recursive(buf: &mut [u8], delta: i64) -> R<()> {
        let mut pos = 0usize;
        while pos + 8 <= buf.len() {
            let size32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
            let tag = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
            let (hdr, size) = if size32 == 1 {
                if pos + 16 > buf.len() {
                    break;
                }
                let s = u64::from_be_bytes([
                    buf[pos + 8],
                    buf[pos + 9],
                    buf[pos + 10],
                    buf[pos + 11],
                    buf[pos + 12],
                    buf[pos + 13],
                    buf[pos + 14],
                    buf[pos + 15],
                ]) as usize;
                (16usize, s)
            } else if size32 == 0 {
                (8usize, buf.len() - pos)
            } else {
                (8usize, size32 as usize)
            };
            if size < hdr || pos + size > buf.len() {
                break;
            }
            let body = &mut buf[pos + hdr..pos + size];
            if &tag == b"stco" && body.len() >= 8 {
                let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                for i in 0..count {
                    let off = 8 + i * 4;
                    if off + 4 > body.len() {
                        break;
                    }
                    let old = i64::from(u32::from_be_bytes([
                        body[off],
                        body[off + 1],
                        body[off + 2],
                        body[off + 3],
                    ]));
                    let next = old.checked_add(delta).ok_or("MP4 stco offset overflow")?;
                    let next32 = u32::try_from(next).map_err(|_| {
                        "Faststart MP4 exceeds 32-bit stco offset limit".to_string()
                    })?;
                    body[off..off + 4].copy_from_slice(&next32.to_be_bytes());
                }
            } else if &tag == b"co64" && body.len() >= 8 {
                let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                for i in 0..count {
                    let off = 8 + i * 8;
                    if off + 8 > body.len() {
                        break;
                    }
                    let old = u64::from_be_bytes([
                        body[off],
                        body[off + 1],
                        body[off + 2],
                        body[off + 3],
                        body[off + 4],
                        body[off + 5],
                        body[off + 6],
                        body[off + 7],
                    ]);
                    let next = (old as i128) + i128::from(delta);
                    let next64 = u64::try_from(next).map_err(|_| "MP4 co64 offset underflow")?;
                    body[off..off + 8].copy_from_slice(&next64.to_be_bytes());
                }
            } else if matches!(
                &tag,
                b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts" | b"dinf"
            ) {
                patch_recursive(body, delta)?;
            }
            pos += size;
        }
        Ok(())
    }
    patch_recursive(moov_box, delta)
}

/// Update the embedded MP4 title (`moov/udta/meta/ilst/©nam`) losslessly in
/// pure Rust without re-encoding a single video or audio sample, and strip any
/// forbidden provenance tags (`©too`, etc.) while preserving chapters (`chpl`).
///
/// Uses instant zero-copy in-place writes when `moov` is trailing (at EOF) or
/// when faststart `moov` fits within its existing allocation (padding with a
/// standard ISO BMFF `free` box or `hdlr` NUL bytes so `mdat` never moves);
/// falls back to a streaming atomic rewrite with patched `stco`/`co64` offsets
/// if a faststart `moov` must expand.
pub fn set_mp4_title(path: &Path, new_title: &str) -> R<()> {
    let clean_title = super::metadata::sanitize_text(new_title);
    if clean_title.is_empty() {
        return Err("MP4 title must not be empty".into());
    }
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("Cannot open MP4 for title update: {e}"))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot inspect MP4 metadata: {e}"))?
        .len();
    let atoms = scan_top_level_atoms(&mut file, file_len)?;
    let moov_idx = atoms
        .iter()
        .position(|a| &a.tag == b"moov")
        .ok_or("Not an MP4 file (missing moov box)")?;
    let moov_atom = atoms[moov_idx];
    let moov_body_len = usize::try_from(moov_atom.size - moov_atom.header_len)
        .map_err(|_| "MP4 moov box too large".to_string())?;
    let mut moov_body = vec![0u8; moov_body_len];
    file.seek(SeekFrom::Start(moov_atom.pos + moov_atom.header_len))
        .map_err(|e| format!("Cannot seek to MP4 moov: {e}"))?;
    file.read_exact(&mut moov_body)
        .map_err(|e| format!("Cannot read MP4 moov: {e}"))?;

    let existing_udta = find_box(&moov_body, b"udta");
    let base_udta = rebuild_udta_with_title(existing_udta, &clean_title, 0, 0);
    let base_moov = replace_moov_udta(&moov_body, &base_udta);
    let old_moov_len = usize::try_from(moov_atom.size)
        .map_err(|_| "MP4 moov box exceeds address space".to_string())?;

    // Fast path 1: `moov` is the last top-level atom (after `mdat`) — rewrite in place at EOF.
    let moov_is_last =
        moov_idx + 1 == atoms.len() || atoms[moov_idx + 1..].iter().all(|a| &a.tag == b"free");
    if moov_is_last {
        file.seek(SeekFrom::Start(moov_atom.pos))
            .map_err(|e| format!("Cannot seek to trailing moov: {e}"))?;
        file.write_all(&base_moov)
            .map_err(|e| format!("Cannot write updated moov: {e}"))?;
        file.set_len(moov_atom.pos + base_moov.len() as u64)
            .map_err(|e| format!("Cannot resize MP4 after moov update: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("Cannot flush MP4 metadata update: {e}"))?;
        return Ok(());
    }

    // Fast path 2: faststart `moov` before `mdat`, new `moov` <= existing `moov` (exact-size pad).
    if base_moov.len() <= old_moov_len {
        let delta = old_moov_len - base_moov.len();
        let padded_udta = if delta == 0 {
            base_udta
        } else if delta >= 8 {
            rebuild_udta_with_title(existing_udta, &clean_title, 0, delta)
        } else {
            // 1..=7 byte gap: absorb cleanly in `meta/hdlr`'s NUL-terminated name field.
            rebuild_udta_with_title(existing_udta, &clean_title, delta, 0)
        };
        let padded_moov = replace_moov_udta(&moov_body, &padded_udta);
        if padded_moov.len() != old_moov_len {
            return Err("Internal error: faststart moov size pad mismatch".into());
        }
        file.seek(SeekFrom::Start(moov_atom.pos))
            .map_err(|e| format!("Cannot seek to faststart moov: {e}"))?;
        file.write_all(&padded_moov)
            .map_err(|e| format!("Cannot write faststart moov: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("Cannot flush faststart moov: {e}"))?;
        return Ok(());
    }

    // Fast path 3: adjacent top-level `free` box right after faststart `moov` absorbs expansion.
    let grow = (base_moov.len() - old_moov_len) as u64;
    if let Some(next_atom) = atoms.get(moov_idx + 1).filter(|a| &a.tag == b"free") {
        if next_atom.size >= grow && (next_atom.size == grow || next_atom.size - grow >= 8) {
            let rem = next_atom.size - grow;
            file.seek(SeekFrom::Start(moov_atom.pos))
                .map_err(|e| format!("Cannot seek to faststart moov: {e}"))?;
            file.write_all(&base_moov)
                .map_err(|e| format!("Cannot write expanded faststart moov: {e}"))?;
            if rem >= 8 {
                let free_hdr = box_wrap(b"free", &vec![0u8; (rem - 8) as usize]);
                file.write_all(&free_hdr)
                    .map_err(|e| format!("Cannot write trailing free pad: {e}"))?;
            }
            file.sync_all()
                .map_err(|e| format!("Cannot flush faststart moov: {e}"))?;
            return Ok(());
        }
    }

    // Fallback: faststart `moov` must grow and shift `mdat` -> atomic temp-file rewrite.
    drop(file);
    let mut shifted_moov = base_moov;
    shift_moov_chunk_offsets(&mut shifted_moov, grow as i64)?;
    let tmp_path;
    {
        let mut src = File::open(path).map_err(|e| format!("Cannot reopen MP4: {e}"))?;
        let (candidate, mut dst) = open_unique_scratch_file(path, "title-update")
            .map_err(|e| format!("Cannot create temporary MP4 for title update: {e}"))?;
        tmp_path = candidate;
        let mut buf = vec![0u8; 4 * 1024 * 1024];
        // Copy prefix before `moov` (e.g. `ftyp`).
        let mut rem = moov_atom.pos;
        while rem > 0 {
            let want = usize::try_from(rem.min(buf.len() as u64)).unwrap_or(buf.len());
            src.read_exact(&mut buf[..want])
                .map_err(|e| format!("Cannot copy MP4 prefix: {e}"))?;
            dst.write_all(&buf[..want])
                .map_err(|e| format!("Cannot write MP4 prefix: {e}"))?;
            rem -= want as u64;
        }
        // Write expanded `moov`.
        dst.write_all(&shifted_moov)
            .map_err(|e| format!("Cannot write shifted moov: {e}"))?;
        // Copy remainder after old `moov` (`mdat`, etc.).
        src.seek(SeekFrom::Start(moov_atom.pos + moov_atom.size))
            .map_err(|e| format!("Cannot seek past old moov: {e}"))?;
        loop {
            let n = src
                .read(&mut buf)
                .map_err(|e| format!("Cannot stream MP4 media data: {e}"))?;
            if n == 0 {
                break;
            }
            dst.write_all(&buf[..n])
                .map_err(|e| format!("Cannot write MP4 media data: {e}"))?;
        }
        dst.sync_all()
            .map_err(|e| format!("Cannot flush updated MP4: {e}"))?;
    }
    std::fs::rename(&tmp_path, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("Cannot replace MP4 with updated title: {e}")
    })?;
    Ok(())
}

/// Parsed MP4 tracks paired with R16 [`BudgetLease`] reservations covering
/// the exact live heap capacity of every track's per-sample metadata vectors
/// (`sample_durations`, `sizes`, `offsets`, `sync_samples`,
/// `composition_offsets`) and codec configuration records.
///
/// `tracks` is declared before `_leases` so every heap buffer drops before its
/// ledger reservation is released.
pub struct BudgetedMp4Tracks {
    tracks: Vec<Mp4Track>,
    _leases: Vec<BudgetLease>,
}

impl BudgetedMp4Tracks {
    /// Shared slice of parsed tracks.
    pub fn tracks(&self) -> &[Mp4Track] {
        &self.tracks
    }

    /// Total bytes currently held in the R16 memory ledger for these tracks.
    pub fn reserved_bytes(&self) -> u64 {
        self._leases.iter().fold(0u64, |acc, lease| {
            acc.saturating_add(lease.reserved_bytes())
        })
    }
}

impl std::ops::Deref for BudgetedMp4Tracks {
    type Target = [Mp4Track];

    fn deref(&self) -> &[Mp4Track] {
        &self.tracks
    }
}

/// Constant-memory summary of one MP4 track produced by
/// [`inspect_tracks_streaming`] without expanding per-sample tables in RAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mp4TrackSummary {
    pub handler: [u8; 4],
    pub codec: String,
    pub language: [u8; 3],
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub sample_delta: u32,
    pub first_nonzero_delta: u32,
    pub duration_ticks: u64,
    pub sample_count: u64,
    pub has_zero_sample_size: bool,
}

impl Mp4TrackSummary {
    /// True when the track holds a video stream.
    pub fn is_video(&self) -> bool {
        &self.handler == b"vide"
    }

    /// True when the track holds an audio stream.
    pub fn is_audio(&self) -> bool {
        &self.handler == b"soun"
    }

    /// True when the track holds a subtitle or timed-text stream.
    pub fn is_subtitle(&self) -> bool {
        matches!(&self.handler, b"sbtl" | b"text" | b"subp" | b"subt")
    }
}

/// Container-level descriptive metadata read from an MP4/M4V/M4A/MOV file's
/// `moov/udta/meta/ilst` and `moov/meta` boxes in bounded streaming reads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Mp4Metadata {
    pub title: Option<String>,
    pub genre: Option<String>,
    pub collection: Option<String>,
    pub year: Option<i64>,
    pub people: Vec<String>,
    pub actors: Vec<String>,
    pub directors: Vec<String>,
    pub tags: Vec<(String, String)>,
}

pub const ID3V1_GENRES: &[&str] = &[
    "Blues",
    "Classic Rock",
    "Country",
    "Dance",
    "Disco",
    "Funk",
    "Grunge",
    "Hip-Hop",
    "Jazz",
    "Metal",
    "New Age",
    "Oldies",
    "Other",
    "Pop",
    "R&B",
    "Rap",
    "Reggae",
    "Rock",
    "Techno",
    "Industrial",
    "Alternative",
    "Ska",
    "Death Metal",
    "Pranks",
    "Soundtrack",
    "Euro-Techno",
    "Ambient",
    "Trip-Hop",
    "Vocal",
    "Jazz+Funk",
    "Fusion",
    "Trance",
    "Classical",
    "Instrumental",
    "Acid",
    "House",
    "Game",
    "Sound Clip",
    "Gospel",
    "Noise",
    "AlternRock",
    "Bass",
    "Soul",
    "Punk",
    "Space",
    "Meditative",
    "Instrumental Pop",
    "Instrumental Rock",
    "Ethnic",
    "Gothic",
    "Darkwave",
    "Techno-Industrial",
    "Electronic",
    "Pop-Folk",
    "Eurodance",
    "Dream",
    "Southern Rock",
    "Comedy",
    "Cult",
    "Gangsta",
    "Top 40",
    "Christian Rap",
    "Pop/Funk",
    "Jungle",
    "Native American",
    "Cabaret",
    "New Wave",
    "Psychedelic",
    "Rave",
    "Showtunes",
    "Trailer",
    "Lo-Fi",
    "Tribal",
    "Acid Punk",
    "Acid Jazz",
    "Polka",
    "Retro",
    "Musical",
    "Rock & Roll",
    "Hard Rock",
];

fn decode_ilst_data_text(data: &[u8]) -> Option<String> {
    // Apple/ISO BMFF `data` payload: 4 bytes type/flags + 4 bytes locale + value bytes.
    if data.len() < 8 {
        return None;
    }
    let data_type = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) & 0x00FF_FFFF;
    let payload = &data[8..];
    match data_type {
        // UTF-8 (1) or unspecified text with printable UTF-8 payload
        1 => {
            let text = String::from_utf8_lossy(payload)
                .trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .to_owned();
            (!text.is_empty()).then_some(text)
        }
        // UTF-16BE (2)
        2 => {
            let units: Vec<u16> = payload
                .chunks_exact(2)
                .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
                .collect();
            let text = String::from_utf16_lossy(&units)
                .trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .to_owned();
            (!text.is_empty()).then_some(text)
        }
        _ => None,
    }
}

fn decode_ilst_gnre(data: &[u8]) -> Option<String> {
    if data.len() < 10 {
        return None;
    }
    let index = usize::from(u16::from_be_bytes([data[8], data[9]]));
    index
        .checked_sub(1)
        .and_then(|i| ID3V1_GENRES.get(i))
        .map(|name| (*name).to_owned())
}

fn parse_year_prefix(value: &str) -> Option<i64> {
    let trimmed = value.trim();
    if trimmed.len() >= 4 && trimmed.as_bytes()[..4].iter().all(u8::is_ascii_digit) {
        let year = trimmed[..4].parse::<i64>().ok()?;
        if (1800..=3000).contains(&year) {
            return Some(year);
        }
    }
    None
}

fn extract_plist_people(
    xml: &str,
    people: &mut Vec<String>,
    actors: &mut Vec<String>,
    directors: &mut Vec<String>,
) {
    for section in ["cast", "directors", "screenwriters", "producers"] {
        let needle = format!("<key>{section}</key>");
        let Some(pos) = xml.find(&needle) else {
            continue;
        };
        let rest = &xml[pos + needle.len()..];
        let Some(array_start) = rest.find("<array>") else {
            continue;
        };
        let after_start = &rest[array_start + 7..];
        let Some(array_end) = after_start.find("</array>") else {
            continue;
        };
        let mut slice = &after_start[..array_end];
        while let Some(s) = slice.find("<string>") {
            let after = &slice[s + 8..];
            let Some(e) = after.find("</string>") else {
                break;
            };
            let name = after[..e].trim();
            if !name.is_empty() {
                if !people.iter().any(|existing| existing == name) {
                    people.push(name.to_owned());
                }
                if section == "cast" && !actors.iter().any(|existing| existing == name) {
                    actors.push(name.to_owned());
                }
                if section == "directors" && !directors.iter().any(|existing| existing == name) {
                    directors.push(name.to_owned());
                }
            }
            slice = &after[e + 9..];
        }
    }
}

fn push_unique_person(target: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim();
    if !trimmed.is_empty() && !target.iter().any(|existing| existing == trimmed) {
        target.push(trimmed.to_owned());
    }
}

fn apply_named_mp4_tag(
    meta: &mut Mp4Metadata,
    explicit_collection: &mut bool,
    raw_name: &str,
    value: &str,
) {
    let value = value.trim();
    if value.is_empty() {
        return;
    }
    meta.tags.push((raw_name.to_owned(), value.to_owned()));
    let key = raw_name
        .rsplit('.')
        .next()
        .unwrap_or(raw_name)
        .replace(['_', ' ', '-'], "")
        .to_ascii_uppercase();
    match key.as_str() {
        "TITLE" | "NAME" => {
            if meta.title.is_none() {
                meta.title = Some(value.to_owned());
            }
        }
        "GENRE" => {
            if meta.genre.is_none() {
                meta.genre = Some(value.to_owned());
            }
        }
        "PARTOFSET" | "COLLECTION" | "SET" | "GROUPING" | "SERIES" => {
            meta.collection = Some(value.to_owned());
            *explicit_collection = true;
        }
        "ALBUM" | "SHOW" => {
            if !*explicit_collection && meta.collection.is_none() {
                meta.collection = Some(value.to_owned());
            }
        }
        "DATE" | "YEAR" | "CREATIONDATE" => {
            if meta.year.is_none() {
                meta.year = parse_year_prefix(value);
            }
        }
        "DIRECTOR" | "DIRECTORS" => {
            push_unique_person(&mut meta.people, value);
            push_unique_person(&mut meta.directors, value);
        }
        "ACTOR" | "ACTORS" | "CAST" => {
            push_unique_person(&mut meta.people, value);
            push_unique_person(&mut meta.actors, value);
        }
        "ARTIST" | "ARTISTS"
        | "ALBUMARTIST" | "PERFORMER" | "PERFORMERS" | "WRITER" | "WRITERS" | "SCREENPLAY"
        | "AUTHOR" | "COMPOSER" | "PRODUCER" | "PRODUCERS" | "CONDUCTOR" | "CREATEDBY" => {
            push_unique_person(&mut meta.people, value);
        }
        "ITUNMOVI" => {
            extract_plist_people(value, &mut meta.people, &mut meta.actors, &mut meta.directors);
        }
        _ => {}
    }
}

fn parse_meta_box_into(meta_payload: &[u8], out: &mut Mp4Metadata, explicit_collection: &mut bool) {
    // ISO BMFF `meta` is a FullBox (4-byte version/flags prefix); legacy QuickTime
    // `meta` may omit those 4 bytes. Detect cleanly by checking child box alignment.
    let children_slice = if meta_payload.len() >= 12 {
        let maybe_tag = &meta_payload[4..8];
        if matches!(
            maybe_tag,
            b"hdlr" | b"ilst" | b"keys" | b"free" | b"iloc" | b"iinf"
        ) {
            meta_payload
        } else {
            &meta_payload[4..]
        }
    } else if meta_payload.len() >= 4 {
        &meta_payload[4..]
    } else {
        return;
    };

    // QuickTime `keys` table (1-based index -> key name).
    let mut qt_keys: Vec<String> = Vec::new();
    if let Some(keys_box) = find_box(children_slice, b"keys") {
        if keys_box.len() >= 8 {
            let count =
                u32::from_be_bytes([keys_box[4], keys_box[5], keys_box[6], keys_box[7]]) as usize;
            let mut pos = 8usize;
            for _ in 0..count {
                if pos + 8 > keys_box.len() {
                    break;
                }
                let size = u32::from_be_bytes([
                    keys_box[pos],
                    keys_box[pos + 1],
                    keys_box[pos + 2],
                    keys_box[pos + 3],
                ]) as usize;
                if size < 8 || pos + size > keys_box.len() {
                    break;
                }
                let key_name = String::from_utf8_lossy(&keys_box[pos + 8..pos + size])
                    .trim_matches('\0')
                    .to_owned();
                qt_keys.push(key_name);
                pos += size;
            }
        }
    }

    let Some(ilst) = find_box(children_slice, b"ilst") else {
        return;
    };

    for (item_code, (is, ie)) in boxes(ilst) {
        let item_body = &ilst[is..ie];
        if &item_code == b"----" {
            let mut tag_name = String::new();
            let mut values = Vec::new();
            for (sub_code, (ss, se)) in boxes(item_body) {
                let sub = &item_body[ss..se];
                if &sub_code == b"name" && sub.len() > 4 {
                    tag_name = String::from_utf8_lossy(&sub[4..]).trim().to_owned();
                } else if &sub_code == b"data" {
                    if let Some(text) = decode_ilst_data_text(sub) {
                        values.push(text);
                    }
                }
            }
            if !tag_name.is_empty() {
                for value in values {
                    apply_named_mp4_tag(out, explicit_collection, &tag_name, &value);
                }
            }
            continue;
        }

        // QuickTime indexed key item: fourcc is a 1-based big-endian key index.
        let key_idx = u32::from_be_bytes(item_code) as usize;
        if key_idx >= 1 && key_idx <= qt_keys.len() {
            let key_name = &qt_keys[key_idx - 1];
            for (sub_code, (ss, se)) in boxes(item_body) {
                if &sub_code == b"data" {
                    if let Some(text) = decode_ilst_data_text(&item_body[ss..se]) {
                        apply_named_mp4_tag(out, explicit_collection, key_name, &text);
                    }
                }
            }
            continue;
        }

        if &item_code == b"gnre" {
            for (sub_code, (ss, se)) in boxes(item_body) {
                if &sub_code == b"data" {
                    if let Some(genre) = decode_ilst_gnre(&item_body[ss..se]) {
                        apply_named_mp4_tag(out, explicit_collection, "genre", &genre);
                    }
                }
            }
            continue;
        }

        let mut texts = Vec::new();
        for (sub_code, (ss, se)) in boxes(item_body) {
            if &sub_code == b"data" {
                if let Some(text) = decode_ilst_data_text(&item_body[ss..se]) {
                    texts.push(text);
                }
            }
        }
        if texts.is_empty() {
            continue;
        }
        match &item_code {
            b"\xa9nam" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "title", &text);
                }
            }
            b"\xa9gen" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "genre", &text);
                }
            }
            b"\xa9grp" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "grouping", &text);
                }
            }
            b"\xa9alb" | b"soal" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "album", &text);
                }
            }
            b"tvsh" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "show", &text);
                }
            }
            b"\xa9day" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "date", &text);
                }
            }
            b"\xa9ART" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "artist", &text);
                }
            }
            b"aART" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "album_artist", &text);
                }
            }
            b"\xa9wrt" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "writer", &text);
                }
            }
            b"\xa9dir" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "director", &text);
                }
            }
            b"\xa9prf" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "performer", &text);
                }
            }
            b"\xa9aut" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "author", &text);
                }
            }
            b"\xa9con" => {
                for text in texts {
                    apply_named_mp4_tag(out, explicit_collection, "conductor", &text);
                }
            }
            _ => {}
        }
    }
}

/// Read descriptive metadata (`title`, `genre`, `collection`, `year`, `people`,
/// and raw tags) from an MP4/M4V/M4A/MOV container without expanding sample tables.
pub fn read_mp4_metadata(path: &Path) -> R<Mp4Metadata> {
    let mut file = File::open(path).map_err(|e| format!("Cannot read the source: {e}"))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot read the source: {e}"))?
        .len();
    let Some((moov_start, moov_end)) = find_child_box_range(&mut file, 0, file_len, b"moov")?
    else {
        return Err("Not an MP4 file".into());
    };
    let mut meta_out = Mp4Metadata::default();
    let mut explicit_collection = false;

    // 1. Standard ISO BMFF / iTunes / FFmpeg location: moov -> udta -> meta -> ilst
    if let Some((udta_start, udta_end)) =
        find_child_box_range(&mut file, moov_start, moov_end, b"udta")?
    {
        if let Some((meta_start, meta_end)) =
            find_child_box_range(&mut file, udta_start, udta_end, b"meta")?
        {
            let payload = read_box_payload_vec(&mut file, meta_start, meta_end)?;
            parse_meta_box_into(&payload, &mut meta_out, &mut explicit_collection);
        }
    }

    // 2. QuickTime / ISO BMFF direct movie metadata: moov -> meta -> keys/ilst
    if let Some((meta_start, meta_end)) =
        find_child_box_range(&mut file, moov_start, moov_end, b"meta")?
    {
        let payload = read_box_payload_vec(&mut file, meta_start, meta_end)?;
        parse_meta_box_into(&payload, &mut meta_out, &mut explicit_collection);
    }

    Ok(meta_out)
}

fn read_box_payload_vec(file: &mut File, start: u64, end: u64) -> R<Vec<u8>> {
    let len = usize::try_from(end.saturating_sub(start))
        .map_err(|_| "MP4 metadata box exceeds address space".to_string())?;
    let mut buf = vec![0u8; len];
    file.seek(SeekFrom::Start(start))
        .map_err(|e| format!("Cannot seek MP4 metadata payload: {e}"))?;
    file.read_exact(&mut buf)
        .map_err(|e| format!("Cannot read MP4 metadata payload: {e}"))?;
    Ok(buf)
}

/// Read the header of one ISO BMFF box starting at `pos` within `[pos, limit)`.
/// Returns `(fourcc, body_start, box_end)` or `None` at the end of the range.
fn read_box_header_at(file: &mut File, pos: u64, limit: u64) -> R<Option<([u8; 4], u64, u64)>> {
    if pos.saturating_add(8) > limit {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(pos))
        .map_err(|e| format!("Cannot seek MP4 box header: {e}"))?;
    let mut header = [0u8; 16];
    file.read_exact(&mut header[..8])
        .map_err(|e| format!("Cannot read MP4 box header: {e}"))?;
    let mut size = u64::from(u32::from_be_bytes([
        header[0], header[1], header[2], header[3],
    ]));
    let code = [header[4], header[5], header[6], header[7]];
    let mut header_len = 8u64;
    if size == 1 {
        if pos.saturating_add(16) > limit {
            return Ok(None);
        }
        file.read_exact(&mut header[8..16])
            .map_err(|e| format!("Cannot read extended MP4 box header: {e}"))?;
        size = u64::from_be_bytes([
            header[8], header[9], header[10], header[11], header[12], header[13], header[14],
            header[15],
        ]);
        header_len = 16;
    } else if size == 0 {
        size = limit - pos;
    }
    let Some(end) = pos.checked_add(size) else {
        return Ok(None);
    };
    if size < header_len || end > limit {
        return Ok(None);
    }
    Ok(Some((code, pos + header_len, end)))
}

fn find_child_box_range(
    file: &mut File,
    start: u64,
    end: u64,
    wanted: &[u8; 4],
) -> R<Option<(u64, u64)>> {
    let mut pos = start;
    while let Some((code, body_start, box_end)) = read_box_header_at(file, pos, end)? {
        if &code == wanted {
            return Ok(Some((body_start, box_end)));
        }
        if box_end <= pos {
            break;
        }
        pos = box_end;
    }
    Ok(None)
}

fn read_small_box(file: &mut File, start: u64, end: u64, max_bytes: usize) -> R<Vec<u8>> {
    let len = usize::try_from(end.saturating_sub(start))
        .unwrap_or(max_bytes)
        .min(max_bytes);
    let mut buf = vec![0u8; len];
    file.seek(SeekFrom::Start(start))
        .map_err(|e| format!("Cannot seek MP4 box payload: {e}"))?;
    file.read_exact(&mut buf)
        .map_err(|e| format!("Cannot read MP4 box payload: {e}"))?;
    Ok(buf)
}

/// Inspect the tracks of an MP4/MOV container in O(1) memory directly from
/// disk without loading `moov` or expanding per-sample `stts`/`stsz` tables.
pub fn inspect_tracks_streaming(path: &Path) -> R<Vec<Mp4TrackSummary>> {
    let mut file = File::open(path).map_err(|e| format!("Cannot read the source: {e}"))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot read the source: {e}"))?
        .len();
    let Some((moov_start, moov_end)) = find_child_box_range(&mut file, 0, file_len, b"moov")?
    else {
        return Err("Not an MP4 file".into());
    };

    let mut summaries = Vec::new();
    let mut pos = moov_start;
    while let Some((code, trak_start, trak_end)) = read_box_header_at(&mut file, pos, moov_end)? {
        if &code == b"trak" {
            if let Some(summary) = inspect_single_track_streaming(&mut file, trak_start, trak_end)?
            {
                summaries.push(summary);
            }
        }
        if trak_end <= pos {
            break;
        }
        pos = trak_end;
    }
    if summaries.is_empty() {
        return Err("The MP4 file has no tracks".into());
    }
    Ok(summaries)
}

fn inspect_single_track_streaming(
    file: &mut File,
    trak_start: u64,
    trak_end: u64,
) -> R<Option<Mp4TrackSummary>> {
    let Some((mdia_start, mdia_end)) = find_child_box_range(file, trak_start, trak_end, b"mdia")?
    else {
        return Ok(None);
    };
    let Some((hdlr_start, hdlr_end)) = find_child_box_range(file, mdia_start, mdia_end, b"hdlr")?
    else {
        return Ok(None);
    };
    if hdlr_end.saturating_sub(hdlr_start) < 12 {
        return Ok(None);
    }
    let hdlr_head = read_small_box(file, hdlr_start, hdlr_start + 12, 12)?;
    let mut handler = [0u8; 4];
    handler.copy_from_slice(&hdlr_head[8..12]);

    let Some((mdhd_start, mdhd_end)) = find_child_box_range(file, mdia_start, mdia_end, b"mdhd")?
    else {
        return Ok(None);
    };
    let mdhd = read_small_box(file, mdhd_start, mdhd_end, 64)?;
    let (timescale, mdhd_duration, language) = match mdhd.first().copied() {
        Some(1) if mdhd.len() >= 34 => (
            u32::from_be_bytes([mdhd[20], mdhd[21], mdhd[22], mdhd[23]]),
            u64::from_be_bytes([
                mdhd[24], mdhd[25], mdhd[26], mdhd[27], mdhd[28], mdhd[29], mdhd[30], mdhd[31],
            ]),
            unpack_iso639_2(u16::from_be_bytes([mdhd[32], mdhd[33]])),
        ),
        Some(1) if mdhd.len() >= 24 => (
            u32::from_be_bytes([mdhd[20], mdhd[21], mdhd[22], mdhd[23]]),
            0,
            [0, 0, 0],
        ),
        Some(_) if mdhd.len() >= 22 => (
            u32::from_be_bytes([mdhd[12], mdhd[13], mdhd[14], mdhd[15]]),
            u64::from(u32::from_be_bytes([mdhd[16], mdhd[17], mdhd[18], mdhd[19]])),
            unpack_iso639_2(u16::from_be_bytes([mdhd[20], mdhd[21]])),
        ),
        Some(_) if mdhd.len() >= 16 => (
            u32::from_be_bytes([mdhd[12], mdhd[13], mdhd[14], mdhd[15]]),
            0,
            [0, 0, 0],
        ),
        _ => return Ok(None),
    };

    let Some((minf_start, minf_end)) = find_child_box_range(file, mdia_start, mdia_end, b"minf")?
    else {
        return Ok(None);
    };
    let Some((stbl_start, stbl_end)) = find_child_box_range(file, minf_start, minf_end, b"stbl")?
    else {
        return Ok(None);
    };
    let Some((stsd_start, stsd_end)) = find_child_box_range(file, stbl_start, stbl_end, b"stsd")?
    else {
        return Ok(None);
    };
    // Read the first sample entry header directly from disk (handles arbitrarily
    // large `stsd`/`avcC`/`hvcC` records in O(1) memory).
    let Some((entry_code, entry_body_start, entry_end)) =
        read_box_header_at(file, stsd_start.saturating_add(8), stsd_end)?
    else {
        return Ok(None);
    };
    let codec = String::from_utf8_lossy(&entry_code).into_owned();
    let entry_body_len = entry_end.saturating_sub(entry_body_start);
    let (width, height) = if matches!(
        &entry_code,
        b"avc1"
            | b"avc3"
            | b"hvc1"
            | b"hev1"
            | b"av01"
            | b"apcn"
            | b"apch"
            | b"apcs"
            | b"apco"
            | b"ap4h"
            | b"ap4x"
            | b"jpeg"
            | b"mjpa"
            | b"mjpg"
            | b"png "
            | b"mp4v"
            | b"m2v1"
            | b"mp2v"
    ) && entry_body_len >= 28
    {
        let vis = read_small_box(file, entry_body_start, entry_body_start + 28, 28)?;
        (
            u32::from(u16::from_be_bytes([vis[24], vis[25]])),
            u32::from(u16::from_be_bytes([vis[26], vis[27]])),
        )
    } else {
        (0, 0)
    };

    // Stream `stts` entries in fixed 8 KiB chunks (O(1) RAM).
    let mut sample_delta = 0u32;
    let mut first_nonzero_delta = 0u32;
    let mut duration_ticks = 0u64;
    if let Some((stts_start, stts_end)) = find_child_box_range(file, stbl_start, stbl_end, b"stts")?
    {
        if stts_end.saturating_sub(stts_start) >= 8 {
            let head = read_small_box(file, stts_start, stts_start + 8, 8)?;
            let entry_count = u32::from_be_bytes([head[4], head[5], head[6], head[7]]) as u64;
            let avail_entries = stts_end.saturating_sub(stts_start + 8) / 8;
            let mut remaining = entry_count.min(avail_entries);
            let mut seen = 0u64;
            let mut buf = [0u8; 8192];
            file.seek(SeekFrom::Start(stts_start + 8))
                .map_err(|e| format!("Cannot seek MP4 stts entries: {e}"))?;
            while remaining > 0 {
                let batch = remaining.min((buf.len() / 8) as u64) as usize;
                let byte_len = batch * 8;
                file.read_exact(&mut buf[..byte_len])
                    .map_err(|e| format!("Cannot read MP4 stts entries: {e}"))?;
                for chunk in buf[..byte_len].chunks_exact(8) {
                    let samples = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let delta = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    if seen == 0 {
                        sample_delta = delta;
                    }
                    if first_nonzero_delta == 0 && samples > 0 && delta > 0 {
                        first_nonzero_delta = delta;
                    }
                    duration_ticks =
                        duration_ticks.saturating_add(u64::from(samples) * u64::from(delta));
                    seen += 1;
                }
                remaining -= batch as u64;
            }
        }
    }

    // Stream `stsz` entries in fixed 8 KiB chunks (O(1) RAM).
    let mut sample_count = 0u64;
    let mut has_zero_sample_size = false;
    if let Some((stsz_start, stsz_end)) = find_child_box_range(file, stbl_start, stbl_end, b"stsz")?
    {
        if stsz_end.saturating_sub(stsz_start) >= 12 {
            let head = read_small_box(file, stsz_start, stsz_start + 12, 12)?;
            let uniform = u32::from_be_bytes([head[4], head[5], head[6], head[7]]);
            let count = u32::from_be_bytes([head[8], head[9], head[10], head[11]]) as u64;
            if uniform > 0 {
                sample_count = count;
                has_zero_sample_size = false;
            } else {
                let avail = stsz_end.saturating_sub(stsz_start + 12) / 4;
                let actual = count.min(avail);
                sample_count = actual;
                let mut remaining = actual;
                let mut buf = [0u8; 8192];
                file.seek(SeekFrom::Start(stsz_start + 12))
                    .map_err(|e| format!("Cannot seek MP4 stsz entries: {e}"))?;
                while remaining > 0 {
                    let batch = remaining.min((buf.len() / 4) as u64) as usize;
                    let byte_len = batch * 4;
                    file.read_exact(&mut buf[..byte_len])
                        .map_err(|e| format!("Cannot read MP4 stsz entries: {e}"))?;
                    for chunk in buf[..byte_len].chunks_exact(4) {
                        if u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) == 0 {
                            has_zero_sample_size = true;
                            break;
                        }
                    }
                    if has_zero_sample_size {
                        break;
                    }
                    remaining -= batch as u64;
                }
            }
        }
    }

    let duration_ticks = if duration_ticks > 0 {
        duration_ticks
    } else {
        mdhd_duration
    };

    Ok(Some(Mp4TrackSummary {
        handler,
        codec,
        language,
        width,
        height,
        timescale,
        sample_delta,
        first_nonzero_delta,
        duration_ticks,
        sample_count,
        has_zero_sample_size,
    }))
}

/// Read the track tables of an existing MP4 file, accounting for the raw
/// `moov` buffer during parsing and retaining R16 [`BudgetLease`] reservations
/// for every returned track's per-sample tables until the caller drops the
/// returned [`BudgetedMp4Tracks`].
pub fn read_tracks_budgeted(path: &Path, yolo: bool) -> R<BudgetedMp4Tracks> {
    let moov_data = top_level_box_budgeted(path, b"moov", yolo)?;
    let budgeted = tracks_from_header_budgeted(moov_data.as_slice(), yolo)?;
    drop(moov_data);
    Ok(budgeted)
}

/// Parse the exact `moov` header that a bounded reader has already admitted,
/// preserving R16 budget leases for every parsed per-sample table.
pub fn tracks_from_header_budgeted(moov: &[u8], yolo: bool) -> R<BudgetedMp4Tracks> {
    let movie_clock = find_box(moov, b"mvhd").and_then(|header| {
        let at = if *header.first()? == 1 { 20 } else { 12 };
        Some(u32::from_be_bytes(header.get(at..at + 4)?.try_into().ok()?))
    });
    let mut tracks = Vec::new();
    let mut leases = Vec::new();
    for (code, (start, end)) in iter_boxes(moov) {
        if &code != b"trak" {
            continue;
        }
        let trak = &moov[start..end];
        if let Some((mut track, track_leases)) = read_track_budgeted(trak, yolo)? {
            track.movie_timescale = movie_clock.unwrap_or(0);
            if track.is_video() && track.timescale != 0 && track.media_start == 0 {
                let offset = track.composition_offsets.iter().copied().min().unwrap_or(0);
                if offset > 0 {
                    let scale = u64::from(track.timescale);
                    track.start_delay_ticks = offset as u64;
                    track.start_delay_timescale = track.timescale;
                    track.start_delay_ms = (offset as u64 * 1000 + scale / 2) / scale;
                }
            }
            if let Some(clock) = movie_clock.filter(|n| *n > 0) {
                if let Some((_, delay)) = edit_start(trak) {
                    track.start_delay_ticks = delay;
                    track.start_delay_timescale = clock;
                    track.edit_delay_ticks = delay;
                    track.start_delay_ms = u64::try_from(
                        (u128::from(delay) * 1000 + u128::from(clock / 2)) / u128::from(clock),
                    )
                    .map_err(|_| "Movie start delay overflow")?;
                }
            }
            tracks.push(track);
            leases.extend(track_leases);
        }
    }
    if tracks.is_empty() {
        return Err("The MP4 file has no tracks".into());
    }
    Ok(BudgetedMp4Tracks {
        tracks,
        _leases: leases,
    })
}

/// Parse the exact header that a bounded reader has already admitted. Do
/// not reopen a path whose contents could change after that admission.
pub fn tracks_from_header(moov: &[u8]) -> R<Vec<Mp4Track>> {
    Ok(tracks_from_header_budgeted(moov, true)?.tracks)
}

/// Read the track tables of an existing MP4 file.
pub fn read_tracks(path: &Path) -> R<Vec<Mp4Track>> {
    Ok(read_tracks_budgeted(path, true)?.tracks)
}

/// Read the movie timescale (`mvhd`) and each track's raw `(media_start, delay)`
/// from its `edts`/`elst` box (in track ticks and movie ticks respectively),
/// matching the exact track order returned by [`read_tracks`].
pub fn read_track_edits(path: &Path) -> R<(u64, Vec<(u64, u64)>)> {
    let moov_data = top_level_box(path, b"moov")?;
    let moov = moov_data.as_slice();
    let movie_clock = find_box(moov, b"mvhd")
        .and_then(|header| {
            let at = if *header.first()? == 1 { 20 } else { 12 };
            Some(u64::from(u32::from_be_bytes(
                header.get(at..at + 4)?.try_into().ok()?,
            )))
        })
        .filter(|&n| n > 0)
        .ok_or("Missing movie timescale")?;
    let mut edits = Vec::new();
    for (code, (start, end)) in boxes(moov) {
        if &code != b"trak" {
            continue;
        }
        let trak = &moov[start..end];
        if read_track_budgeted(trak, true)?.is_some() {
            edits.push(edit_start(trak).unwrap_or((0, 0)));
        }
    }
    if edits.is_empty() {
        return Err("The MP4 file has no tracks".into());
    }
    Ok((movie_clock, edits))
}

fn edit_start(trak: &[u8]) -> Option<(u64, u64)> {
    let list = find_box(find_box(trak, b"edts")?, b"elst")?;
    let count = u32::from_be_bytes(list.get(4..8)?.try_into().ok()?) as usize;
    let width = match list[0] {
        0 => 12,
        1 => 20,
        _ => return None,
    };
    let mut delay = 0u64;
    for entry in list[8..].chunks_exact(width).take(count) {
        let start = if width == 12 {
            i64::from(i32::from_be_bytes(entry[4..8].try_into().ok()?))
        } else {
            i64::from_be_bytes(entry[8..16].try_into().ok()?)
        };
        if start >= 0 {
            return Some((start as u64, delay));
        }
        delay = delay.checked_add(if width == 12 {
            u64::from(u32::from_be_bytes(entry[..4].try_into().ok()?))
        } else {
            u64::from_be_bytes(entry[..8].try_into().ok()?)
        })?;
    }
    None
}

pub fn is_generic_mp4_handler_name(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower.ends_with("handler") || lower.ends_with("media audio") || lower.ends_with("media video")
}

fn visit_cleaned_utf8_chars(raw: &[u8], mut visit: impl FnMut(char)) {
    let mut trimmed_nul = raw;
    while let Some((&0, rest)) = trimmed_nul.split_last() {
        trimmed_nul = rest;
    }
    for chunk in trimmed_nul.utf8_chunks() {
        for ch in chunk.valid().chars() {
            if !ch.is_control() {
                visit(ch);
            }
        }
        if !chunk.invalid().is_empty() {
            visit(char::REPLACEMENT_CHARACTER);
        }
    }
}

fn push_tail_char(tail: &mut [char; 11], len: &mut usize, ch: char) {
    if *len < tail.len() {
        tail[*len] = ch;
        *len += 1;
    } else {
        tail.copy_within(1.., 0);
        tail[tail.len() - 1] = ch;
    }
}

fn tail_ends_with_ascii_ci(tail: &[char], suffix: &str) -> bool {
    let suffix_len = suffix.len();
    if tail.len() < suffix_len {
        return false;
    }
    tail[tail.len() - suffix_len..]
        .iter()
        .zip(suffix.bytes())
        .all(|(&ch, b)| ch.is_ascii() && (ch as u8).to_ascii_lowercase() == b)
}

/// Measure and validate a cleaned, trimmed track name slice without heap
/// allocation, then reserve its exact UTF-8 byte length against the R16 budget
/// BEFORE allocating and copying it into an owned `String`.
fn decode_clean_trimmed_slice_budgeted(raw: &[u8], yolo: bool) -> R<Option<(String, BudgetLease)>> {
    let mut started = false;
    let mut total_bytes = 0usize;
    let mut trimmed_bytes = 0usize;
    let mut tail = ['\0'; 11];
    let mut tail_len = 0usize;
    let mut saved_tail = ['\0'; 11];
    let mut saved_tail_len = 0usize;

    visit_cleaned_utf8_chars(raw, |ch| {
        if !started {
            if ch.is_whitespace() {
                return;
            }
            started = true;
        }
        total_bytes = total_bytes.saturating_add(ch.len_utf8());
        push_tail_char(&mut tail, &mut tail_len, ch);
        if !ch.is_whitespace() {
            trimmed_bytes = total_bytes;
            saved_tail = tail;
            saved_tail_len = tail_len;
        }
    });

    if trimmed_bytes == 0 {
        return Ok(None);
    }
    let trimmed_tail = &saved_tail[..saved_tail_len];
    if tail_ends_with_ascii_ci(trimmed_tail, "handler")
        || tail_ends_with_ascii_ci(trimmed_tail, "media audio")
        || tail_ends_with_ascii_ci(trimmed_tail, "media video")
    {
        return Ok(None);
    }

    let mut buf = AccountedVec::try_with_exact_capacity(
        trimmed_bytes,
        "mp4_reader:track_name",
        "MP4 track name",
        yolo,
    )?;
    let mut copy_started = false;
    let mut copy_err: Option<String> = None;
    visit_cleaned_utf8_chars(raw, |ch| {
        if copy_err.is_some() || buf.len() >= trimmed_bytes {
            return;
        }
        if !copy_started {
            if ch.is_whitespace() {
                return;
            }
            copy_started = true;
        }
        let mut utf8 = [0u8; 4];
        let encoded = ch.encode_utf8(&mut utf8);
        if let Err(err) = buf.extend_from_slice(encoded.as_bytes()) {
            copy_err = Some(err);
        }
    });
    if let Some(err) = copy_err {
        return Err(err);
    }
    let (bytes, lease) = buf.into_parts();
    let owned =
        String::from_utf8(bytes).map_err(|_| "MP4 track name is not valid UTF-8".to_owned())?;
    Ok(Some((owned, lease)))
}

fn decode_hdlr_track_name_budgeted(
    trak: &[u8],
    hdlr: &[u8],
    yolo: bool,
) -> R<(String, BudgetLease)> {
    if let Some(raw_udta_name) = find_box(trak, b"udta").and_then(|u| find_box(u, b"name")) {
        if let Some(decoded) = decode_clean_trimmed_slice_budgeted(raw_udta_name, yolo)? {
            return Ok(decoded);
        }
    }
    let raw = hdlr.get(24..).unwrap_or_default();
    if raw.is_empty() {
        return Ok((String::new(), BudgetLease::empty()));
    }
    // QuickTime `.mov` stores `hdlr` component name as a 1-byte length-prefixed
    // Pascal string (optionally followed by a trailing NUL), whereas ISO BMFF
    // stores a NUL-terminated UTF-8 string.
    let slice = if let Some(&plen) = raw.first() {
        let n = usize::from(plen);
        if n > 0 && (n + 1 == raw.len() || (n + 2 == raw.len() && raw.last() == Some(&0))) {
            &raw[1..1 + n]
        } else {
            raw
        }
    } else {
        raw
    };
    Ok(decode_clean_trimmed_slice_budgeted(slice, yolo)?
        .unwrap_or_else(|| (String::new(), BudgetLease::empty())))
}

fn copy_slice_budgeted(
    slice: &[u8],
    scope: &'static str,
    what: &str,
    yolo: bool,
) -> R<(Vec<u8>, BudgetLease)> {
    if slice.is_empty() {
        return Ok((Vec::new(), BudgetLease::empty()));
    }
    let mut buf = AccountedVec::try_with_exact_capacity(slice.len(), scope, what, yolo)?;
    buf.extend_from_slice(slice)?;
    Ok(buf.into_parts())
}

fn copy_codec_string_budgeted(
    code: [u8; 4],
    override_str: Option<&'static str>,
    yolo: bool,
) -> R<(String, BudgetLease)> {
    if let Some(s) = override_str {
        let (bytes, lease) = copy_slice_budgeted(
            s.as_bytes(),
            "mp4_reader:track_codec",
            "MP4 track codec",
            yolo,
        )?;
        let owned = String::from_utf8(bytes)
            .map_err(|_| "MP4 track codec is not valid UTF-8".to_owned())?;
        return Ok((owned, lease));
    }
    let mut exact_len = 0usize;
    for chunk in code.utf8_chunks() {
        exact_len = exact_len.saturating_add(chunk.valid().len());
        if !chunk.invalid().is_empty() {
            exact_len = exact_len.saturating_add(char::REPLACEMENT_CHARACTER.len_utf8());
        }
    }
    let mut buf = AccountedVec::try_with_exact_capacity(
        exact_len,
        "mp4_reader:track_codec",
        "MP4 track codec",
        yolo,
    )?;
    for chunk in code.utf8_chunks() {
        buf.extend_from_slice(chunk.valid().as_bytes())?;
        if !chunk.invalid().is_empty() {
            let mut utf8 = [0u8; 4];
            let encoded = char::REPLACEMENT_CHARACTER.encode_utf8(&mut utf8);
            buf.extend_from_slice(encoded.as_bytes())?;
        }
    }
    let (bytes, lease) = buf.into_parts();
    let owned =
        String::from_utf8(bytes).map_err(|_| "MP4 track codec is not valid UTF-8".to_owned())?;
    Ok((owned, lease))
}

fn unpack_mdhd_language(packed: u16) -> [u8; 3] {
    if packed >= 0x0400 && packed != 0x7FFF {
        let raw = [
            ((packed >> 10) as u8 & 31).saturating_add(0x60),
            ((packed >> 5) as u8 & 31).saturating_add(0x60),
            (packed as u8 & 31).saturating_add(0x60),
        ];
        if raw.iter().all(u8::is_ascii_lowercase) {
            return normalize_iso639_2t(raw);
        }
        return *b"und";
    }
    // QuickTime Macintosh Script Manager language codes (`packed < 0x0400`, QTFF Table 4-3).
    match packed {
        0 => *b"eng",
        1 => *b"fra",
        2 => *b"deu",
        3 => *b"ita",
        4 | 34 => *b"nld",
        5 => *b"swe",
        6 => *b"spa",
        7 => *b"dan",
        8 => *b"por",
        9 => *b"nor",
        10 => *b"heb",
        11 => *b"jpn",
        12 => *b"ara",
        13 => *b"fin",
        14 => *b"ell",
        15 => *b"isl",
        16 => *b"mlt",
        17 => *b"tur",
        18 => *b"hrv",
        19 | 33 => *b"zho",
        20 => *b"urd",
        21 => *b"hin",
        22 => *b"tha",
        23 => *b"kor",
        24 => *b"lit",
        25 => *b"pol",
        26 => *b"hun",
        27 => *b"est",
        28 => *b"lav",
        30 => *b"fao",
        31 => *b"fas",
        32 => *b"rus",
        35 => *b"gle",
        36 => *b"sqi",
        37 | 53 => *b"ron",
        38 => *b"ces",
        39 => *b"slk",
        40 => *b"slv",
        41 => *b"yid",
        42 => *b"srp",
        43 => *b"mkd",
        44 => *b"bul",
        45 => *b"ukr",
        46 => *b"bel",
        51 => *b"hye",
        52 => *b"kat",
        67 => *b"ben",
        74 => *b"tam",
        75 => *b"tel",
        80 => *b"vie",
        81 => *b"ind",
        82 => *b"tgl",
        83 | 84 => *b"msa",
        89 => *b"swa",
        128 => *b"cym",
        129 => *b"eus",
        130 => *b"cat",
        131 => *b"lat",
        _ => *b"und",
    }
}

#[cfg(test)]
fn read_track(trak: &[u8]) -> Option<Mp4Track> {
    read_track_budgeted(trak, true)
        .ok()
        .flatten()
        .map(|(track, _)| track)
}

fn read_track_budgeted(trak: &[u8], yolo: bool) -> R<Option<(Mp4Track, Vec<BudgetLease>)>> {
    let Some(tkhd) = find_box(trak, b"tkhd") else {
        return Ok(None);
    };
    let Some(mdia) = find_box(trak, b"mdia") else {
        return Ok(None);
    };
    let mut handler = [0u8; 4];
    let Some(hdlr) = find_box(mdia, b"hdlr") else {
        return Ok(None);
    };
    let Some(handler_bytes) = hdlr.get(8..12) else {
        return Ok(None);
    };
    handler.copy_from_slice(handler_bytes);
    let Some(mdhd) = find_box(mdia, b"mdhd") else {
        return Ok(None);
    };
    let Some(&mdhd_version) = mdhd.first() else {
        return Ok(None);
    };
    let language_at = if mdhd_version == 1 { 32 } else { 20 };
    let (Some(&lang_hi), Some(&lang_lo)) = (mdhd.get(language_at), mdhd.get(language_at + 1))
    else {
        return Ok(None);
    };
    let packed = u16::from_be_bytes([lang_hi, lang_lo]);
    let mut language = unpack_mdhd_language(packed);
    if language == *b"und" {
        if let Some(elng) = find_box(mdia, b"elng").and_then(|b| b.get(4..)) {
            if let Ok(tag) = std::str::from_utf8(elng) {
                let norm =
                    disc_library::audio_codecs::normalize_language_code(tag.trim_end_matches('\0'));
                if norm != *b"und" {
                    language = norm;
                }
            }
        }
    }
    let (Some(&f1), Some(&f2), Some(&f3)) = (tkhd.get(1), tkhd.get(2), tkhd.get(3)) else {
        return Ok(None);
    };
    let flags = u32::from_be_bytes([0, f1, f2, f3]);
    let alternate_at = if tkhd[0] == 1 { 46 } else { 34 };
    let (Some(&alt_hi), Some(&alt_lo)) = (tkhd.get(alternate_at), tkhd.get(alternate_at + 1))
    else {
        return Ok(None);
    };
    let alternate_group = u16::from_be_bytes([alt_hi, alt_lo]);
    let (timescale, _duration) = if mdhd_version == 1 {
        if mdhd.len() < 32 {
            return Ok(None);
        }
        (
            u32::from_be_bytes([mdhd[20], mdhd[21], mdhd[22], mdhd[23]]),
            u64::from_be_bytes([
                mdhd[24], mdhd[25], mdhd[26], mdhd[27], mdhd[28], mdhd[29], mdhd[30], mdhd[31],
            ]),
        )
    } else {
        if mdhd.len() < 20 {
            return Ok(None);
        }
        (
            u32::from_be_bytes([mdhd[12], mdhd[13], mdhd[14], mdhd[15]]),
            u32::from_be_bytes([mdhd[16], mdhd[17], mdhd[18], mdhd[19]]) as u64,
        )
    };
    let Some(minf) = find_box(mdia, b"minf") else {
        return Ok(None);
    };
    let Some(stbl) = find_box(minf, b"stbl") else {
        return Ok(None);
    };
    let Some(stsd) = find_box(stbl, b"stsd") else {
        return Ok(None);
    };
    let Some(parsed) = parse_stsd(stsd, &handler == b"vide") else {
        return Ok(None);
    };
    // The byte order belongs to the sound sample entry, so it is read from
    // the format description rather than from a second scan of the boxes.
    let pcm_little_endian = parsed.pcm.is_some_and(|fmt| fmt.order == PcmOrder::Little);
    // ISO BMFF / QuickTime stsd AudioSampleEntry v0/v1 stores sample rate as
    // 16.16 fixed-point, which wraps modulo 65536 above 65535 Hz; mdhd.timescale
    // holds the exact 32-bit sample rate in those cases.
    let sample_rate = if &handler == b"soun"
        && timescale > u32::from(u16::MAX)
        && (parsed.sample_rate == 0 || parsed.sample_rate == (timescale & 0xFFFF))
    {
        timescale
    } else {
        parsed.sample_rate
    };
    let width = parsed.width;
    let height = parsed.height;
    let pixel_aspect = parsed.pixel_aspect;
    let field_order = parsed.field_order;
    let color_nclx = parsed.color_nclx;
    let color_description = parsed.color_description;
    let audio_specific_config = parsed.audio_specific_config;
    let pcm_frame_bytes = parsed.pcm_frame_bytes;
    let pcm = parsed.pcm;
    let is_ac3 = parsed.is_ac3;
    let channels = parsed.channels;

    // Reserve R16 memory budget BEFORE allocating/copying any variable-sized
    // MP4 track metadata (track name, codec label, codec configuration boxes,
    // AudioSpecificConfig, and ALAC cookie) while `moov` is still resident.
    let (name, name_lease) = decode_hdlr_track_name_budgeted(trak, hdlr, yolo)?;
    let (codec, codec_lease) =
        copy_codec_string_budgeted(parsed.codec_code, parsed.codec_override, yolo)?;
    let (avcc_record, avcc_lease) = match parsed.avcc {
        AvccSlice::Empty => (Vec::new(), BudgetLease::empty()),
        AvccSlice::Raw(slice) => copy_slice_budgeted(
            slice,
            "mp4_reader:track_config",
            "MP4 track codec config",
            yolo,
        )?,
        AvccSlice::FlacBlocks(blocks) => {
            let total = 4usize
                .checked_add(blocks.len())
                .ok_or("MP4 FLAC metadata size overflows address space")?;
            let mut buf = AccountedVec::try_with_exact_capacity(
                total,
                "mp4_reader:track_config",
                "MP4 FLAC codec config",
                yolo,
            )?;
            buf.extend_from_slice(b"fLaC")?;
            buf.extend_from_slice(blocks)?;
            buf.into_parts()
        }
    };
    let (audio_specific_config_raw, asc_lease) = copy_slice_budgeted(
        parsed.audio_specific_config_raw,
        "mp4_reader:track_config",
        "MP4 audio specific config",
        yolo,
    )?;
    let (alac_cookie, alac_lease) = copy_slice_budgeted(
        parsed.alac_cookie,
        "mp4_reader:track_config",
        "MP4 ALAC cookie",
        yolo,
    )?;
    let (color_icc, icc_lease) = match parsed.color_icc {
        Some(slice) => {
            let (bytes, lease) = copy_slice_budgeted(
                slice,
                "mp4_reader:track_config",
                "MP4 color ICC profile",
                yolo,
            )?;
            (Some(bytes), lease)
        }
        None => (None, BudgetLease::empty()),
    };
    let (hdr_boxes, hdr_leases) = copy_hdr_boxes_budgeted(parsed.hdr_children, yolo)?;

    let mut sample_delta = 0u32;
    let mut duration_ticks = 0u64;
    let mut sample_durations = AccountedVec::new("mp4_reader:sample_durations", yolo);
    if let Some(stts) = find_box(stbl, b"stts") {
        if stts.len() >= 8 {
            let count = u32::from_be_bytes([stts[4], stts[5], stts[6], stts[7]]) as usize;
            let max_entries = (stts.len() - 8) / 8;
            let entries_n = count.min(max_entries);
            let mut total_samples = 0usize;
            for entry in 0..entries_n {
                let at = 8 + entry * 8;
                let samples =
                    u32::from_be_bytes([stts[at], stts[at + 1], stts[at + 2], stts[at + 3]])
                        as usize;
                total_samples = total_samples
                    .checked_add(samples)
                    .ok_or("MP4 stts sample count overflows address space")?;
            }
            sample_durations.try_reserve_exact(total_samples, "MP4 stts sample durations")?;
            for entry in 0..entries_n {
                let at = 8 + entry * 8;
                let samples =
                    u32::from_be_bytes([stts[at], stts[at + 1], stts[at + 2], stts[at + 3]]);
                let delta =
                    u32::from_be_bytes([stts[at + 4], stts[at + 5], stts[at + 6], stts[at + 7]]);
                if entry == 0 {
                    sample_delta = delta;
                }
                duration_ticks =
                    duration_ticks.saturating_add(u64::from(samples) * u64::from(delta));
                sample_durations.extend_repeat_n(
                    delta,
                    samples as usize,
                    "MP4 stts sample durations",
                )?;
            }
        }
    }

    let mut sizes = AccountedVec::new("mp4_reader:sample_sizes", yolo);
    if let Some(stsz) = find_box(stbl, b"stsz") {
        if stsz.len() >= 12 {
            let uniform = u32::from_be_bytes([stsz[4], stsz[5], stsz[6], stsz[7]]);
            let count = u32::from_be_bytes([stsz[8], stsz[9], stsz[10], stsz[11]]) as usize;
            if uniform > 0 {
                let actual_uniform = if uniform == 1 && pcm_frame_bytes > 1 {
                    pcm_frame_bytes
                } else {
                    uniform
                };
                sizes.extend_repeat_n(actual_uniform, count, "MP4 stsz sample sizes")?;
            } else {
                let actual_count = count.min((stsz.len() - 12) / 4);
                sizes.try_reserve_exact(actual_count, "MP4 stsz sample sizes")?;
                for i in 0..actual_count {
                    let at = 12 + i * 4;
                    sizes.push(u32::from_be_bytes([
                        stsz[at],
                        stsz[at + 1],
                        stsz[at + 2],
                        stsz[at + 3],
                    ]))?;
                }
            }
        }
    }

    let mut chunk_offsets = AccountedVec::new("mp4_reader:chunk_offsets", yolo);
    if let Some(stco) = find_box(stbl, b"stco") {
        if stco.len() >= 8 {
            let count = u32::from_be_bytes([stco[4], stco[5], stco[6], stco[7]]) as usize;
            let actual_count = count.min((stco.len() - 8) / 4);
            chunk_offsets.try_reserve_exact(actual_count, "MP4 stco chunk offsets")?;
            for i in 0..actual_count {
                let at = 8 + i * 4;
                chunk_offsets.push(u64::from(u32::from_be_bytes([
                    stco[at],
                    stco[at + 1],
                    stco[at + 2],
                    stco[at + 3],
                ])))?;
            }
        }
    } else if let Some(co64) = find_box(stbl, b"co64") {
        if co64.len() >= 8 {
            let count = u32::from_be_bytes([co64[4], co64[5], co64[6], co64[7]]) as usize;
            let actual_count = count.min((co64.len() - 8) / 8);
            chunk_offsets.try_reserve_exact(actual_count, "MP4 co64 chunk offsets")?;
            for i in 0..actual_count {
                let at = 8 + i * 8;
                chunk_offsets.push(u64::from_be_bytes([
                    co64[at],
                    co64[at + 1],
                    co64[at + 2],
                    co64[at + 3],
                    co64[at + 4],
                    co64[at + 5],
                    co64[at + 6],
                    co64[at + 7],
                ]))?;
            }
        }
    }

    // Sample-to-chunk mapping.
    let mut entries: AccountedVec<(u32, u32)> = AccountedVec::new("mp4_reader:stsc_entries", yolo);
    if let Some(stsc) = find_box(stbl, b"stsc") {
        if stsc.len() >= 8 {
            let count = u32::from_be_bytes([stsc[4], stsc[5], stsc[6], stsc[7]]) as usize;
            let actual_count = count.min((stsc.len() - 8) / 12);
            entries.try_reserve_exact(actual_count, "MP4 stsc entries")?;
            for i in 0..actual_count {
                let at = 8 + i * 12;
                entries.push((
                    u32::from_be_bytes([stsc[at], stsc[at + 1], stsc[at + 2], stsc[at + 3]]),
                    u32::from_be_bytes([stsc[at + 4], stsc[at + 5], stsc[at + 6], stsc[at + 7]]),
                ))?;
            }
        }
    }

    let offsets = sample_offsets_budgeted(
        entries.as_slice(),
        chunk_offsets.as_slice(),
        sizes.as_slice(),
        yolo,
    )?;
    // Release temporary stsc/stco tables immediately once sample offsets exist.
    drop(entries);
    drop(chunk_offsets);

    let mut sync_samples = AccountedVec::new("mp4_reader:sync_samples", yolo);
    if let Some(stss) = find_box(stbl, b"stss") {
        if stss.len() >= 8 {
            let count = u32::from_be_bytes([stss[4], stss[5], stss[6], stss[7]]) as usize;
            let actual_count = count.min((stss.len() - 8) / 4);
            sync_samples.try_reserve_exact(actual_count, "MP4 stss sync samples")?;
            for i in 0..actual_count {
                let at = 8 + i * 4;
                sync_samples.push(u32::from_be_bytes([
                    stss[at],
                    stss[at + 1],
                    stss[at + 2],
                    stss[at + 3],
                ]))?;
            }
        }
    }

    let mut composition_offsets: AccountedVec<i64> =
        AccountedVec::new("mp4_reader:composition_offsets", yolo);
    if let Some(ctts) = find_box(stbl, b"ctts") {
        let Some(&version) = ctts.first() else {
            return Ok(None);
        };
        if version > 1 {
            return Ok(None);
        }
        let Some(count_bytes) = ctts.get(4..8).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
            return Ok(None);
        };
        let count = u32::from_be_bytes(count_bytes) as usize;
        let Some(needed) = count.checked_mul(8).and_then(|n| n.checked_add(8)) else {
            return Ok(None);
        };
        if ctts.len() < needed {
            return Ok(None);
        }
        let mut total_ctts = 0usize;
        for i in 0..count {
            let at = 8 + i * 8;
            let samples =
                u32::from_be_bytes([ctts[at], ctts[at + 1], ctts[at + 2], ctts[at + 3]]) as usize;
            total_ctts = total_ctts
                .checked_add(samples)
                .ok_or("MP4 ctts sample count overflows address space")?;
        }
        if total_ctts != sizes.len() {
            return Ok(None);
        }
        composition_offsets.try_reserve_exact(total_ctts, "MP4 ctts composition offsets")?;
        for i in 0..count {
            let at = 8 + i * 8;
            let samples =
                u32::from_be_bytes([ctts[at], ctts[at + 1], ctts[at + 2], ctts[at + 3]]) as usize;
            let bytes = [ctts[at + 4], ctts[at + 5], ctts[at + 6], ctts[at + 7]];
            let offset = match version {
                0 => i64::from(u32::from_be_bytes(bytes)),
                1 => i64::from(i32::from_be_bytes(bytes)),
                _ => return Ok(None),
            };
            composition_offsets.extend_repeat_n(offset, samples, "MP4 ctts composition offsets")?;
        }
    }

    let (sample_durations, durations_lease) = sample_durations.into_parts();
    let (sizes, sizes_lease) = sizes.into_parts();
    let (offsets, offsets_lease) = offsets.into_parts();
    let (sync_samples, sync_lease) = sync_samples.into_parts();
    let (composition_offsets, ctts_lease) = composition_offsets.into_parts();

    let track = Mp4Track {
        handler,
        language,
        name,
        enabled: flags & 1 != 0,
        alternate_group,
        pcm_little_endian,
        codec,
        width,
        height,
        pixel_aspect,
        sample_rate,
        channels,
        avcc_record,
        field_order,
        color_primaries: color_description.and_then(|(p, _, _, _)| u8::try_from(p).ok()),
        transfer_characteristics: color_description.and_then(|(_, t, _, _)| u8::try_from(t).ok()),
        matrix_coefficients: color_description.and_then(|(_, _, m, _)| u8::try_from(m).ok()),
        full_range: color_description.and_then(|(_, _, _, fr)| fr),
        color_nclx,
        color_description,
        color_icc,
        hdr_boxes,
        audio_specific_config,
        audio_specific_config_raw,
        alac_cookie,
        pcm,
        is_ac3,
        timescale,
        sample_delta,
        sample_durations,
        duration_ticks,
        media_start: edit_start(trak).map_or(0, |edit| edit.0),
        start_delay_ticks: 0,
        start_delay_timescale: 1_000,
        edit_delay_ticks: 0,
        movie_timescale: 0,
        start_delay_ms: 0,
        sizes,
        offsets,
        sync_samples,
        composition_offsets,
    };
    let mut leases = vec![
        name_lease,
        codec_lease,
        avcc_lease,
        asc_lease,
        alac_lease,
        icc_lease,
        durations_lease,
        sizes_lease,
        offsets_lease,
        sync_lease,
        ctts_lease,
    ];
    leases.extend(hdr_leases);
    Ok(Some((track, leases)))
}

/// Work out where each sample starts, following the sample-to-chunk table,
/// with R16-accounted allocation.
fn sample_offsets_budgeted(
    entries: &[(u32, u32)],
    chunk_offsets: &[u64],
    sizes: &[u32],
    yolo: bool,
) -> R<AccountedVec<u64>> {
    if entries.is_empty() || chunk_offsets.is_empty() {
        return Ok(AccountedVec::new("mp4_reader:sample_offsets", yolo));
    }
    let mut offsets = AccountedVec::try_with_exact_capacity(
        sizes.len(),
        "mp4_reader:sample_offsets",
        "MP4 sample offsets",
        yolo,
    )?;
    let mut sample_index = 0usize;
    for (entry_index, (first_chunk, samples_per_chunk)) in entries.iter().enumerate() {
        let last_chunk = entries
            .get(entry_index + 1)
            .map(|(next, _)| next.saturating_sub(1))
            .unwrap_or(chunk_offsets.len() as u32);
        let mut chunk = (*first_chunk).max(1);
        while chunk <= last_chunk && (chunk as usize) <= chunk_offsets.len() {
            let mut offset = chunk_offsets[chunk as usize - 1];
            for _ in 0..*samples_per_chunk {
                if sample_index >= sizes.len() {
                    break;
                }
                offsets.push(offset)?;
                offset = offset
                    .checked_add(u64::from(sizes[sample_index]))
                    .ok_or_else(|| "MP4 sample offset overflow".to_owned())?;
                sample_index += 1;
            }
            chunk += 1;
        }
    }
    Ok(offsets)
}

/// Borrowed codec configuration payload inside an `stsd` sample entry.
enum AvccSlice<'a> {
    Empty,
    Raw(&'a [u8]),
    FlacBlocks(&'a [u8]),
}

/// Zero-allocation parsed view of an `stsd` sample entry, borrowing all
/// variable-sized configuration slices directly from the live `moov` buffer so
/// callers can reserve R16 memory budget BEFORE copying any metadata bytes.
struct ParsedStsd<'a> {
    codec_code: [u8; 4],
    codec_override: Option<&'static str>,
    width: u32,
    height: u32,
    pixel_aspect: Option<(u32, u32)>,
    avcc: AvccSlice<'a>,
    field_order: Option<(u8, u8)>,
    color_nclx: Option<(u16, u16, u16, bool)>,
    color_description: Option<(u16, u16, u16, Option<bool>)>,
    color_icc: Option<&'a [u8]>,
    hdr_children: &'a [u8],
    audio_specific_config: [u8; 2],
    audio_specific_config_raw: &'a [u8],
    alac_cookie: &'a [u8],
    pcm_frame_bytes: u32,
    pcm: Option<PcmFormat>,
    is_ac3: bool,
    channels: u16,
    sample_rate: u32,
}

fn parse_stsd<'a>(stsd: &'a [u8], video: bool) -> Option<ParsedStsd<'a>> {
    let (code, (start, end)) = iter_boxes(stsd.get(8..)?).next()?;
    // The entry sits behind the version, the flags and the entry count, so
    // its own range is offset by those eight bytes.
    let body = stsd.get(8 + start..8 + end)?;
    let mut codec_override: Option<&'static str> = None;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut pixel_aspect = None;
    let mut avcc = AvccSlice::Empty;
    let mut field_order = None;
    let mut color_nclx = None;
    let mut color_description = None;
    let mut color_icc: Option<&'a [u8]> = None;
    let mut hdr_children: &'a [u8] = &[];
    let mut audio_specific_config = [0u8; 2];
    let mut audio_specific_config_raw: &'a [u8] = &[];
    let mut alac_cookie: &'a [u8] = &[];
    let mut pcm = None;
    let mut pcm_frame_bytes = 0u32;
    let mut is_ac3 = false;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    if matches!(
        &code,
        b"avc1"
            | b"avc3"
            | b"hvc1"
            | b"hev1"
            | b"mp4v"
            | b"m2v1"
            | b"mp2v"
            | b"v210"
            | b"b64a"
            | b"P016"
            | b"Y216"
            | b"Y416"
            | b"av01"
            | b"vp08"
            | b"vp09"
            | b"apco"
            | b"apcs"
            | b"apcn"
            | b"apch"
            | b"ap4h"
            | b"ap4x"
            | b"AVdh"
            | b"AVdn"
            | b"FFV1"
            | b"jpeg"
            | b"mjpa"
            | b"mjpg"
            | b"png "
            | b"AVDJ"
            | b"2vuy"
            | b"yuvs"
            | b"r210"
            | b"raw "
    ) {
        body.get(..28)?;
        width = u32::from(u16::from_be_bytes([body[24], body[25]]));
        height = u32::from(u16::from_be_bytes([body[26], body[27]]));
        let config_box = match &code {
            b"avc1" | b"avc3" => Some(b"avcC"),
            b"hvc1" | b"hev1" => Some(b"hvcC"),
            b"av01" => Some(b"av1C"),
            b"vp08" | b"vp09" => Some(b"vpcC"),
            _ => None,
        };
        if let Some(cfg_tag) = config_box {
            if let Some(config) = find_child_box(body, 78, cfg_tag) {
                avcc = AvccSlice::Raw(config);
            }
        }
        if &code == b"FFV1" {
            if let Some(glbl) = find_child_box(body, 78, b"glbl") {
                avcc = AvccSlice::Raw(glbl);
            }
        }
        if let Some(fiel) = find_child_box(body, 78, b"fiel") {
            if fiel.len() >= 2 {
                field_order = Some((fiel[0], fiel[1]));
            }
        }
        if let Some(children) = body.get(78..) {
            for (tag, (cstart, cend)) in iter_boxes(children) {
                if &tag == b"colr" {
                    let colr = &children[cstart..cend];
                    if colr.len() >= 10 && matches!(&colr[0..4], b"nclx" | b"nclc") {
                        let primaries = u16::from_be_bytes([colr[4], colr[5]]);
                        let transfer = u16::from_be_bytes([colr[6], colr[7]]);
                        let matrix = u16::from_be_bytes([colr[8], colr[9]]);
                        let full_range = if &colr[0..4] == b"nclx" && colr.len() >= 11 {
                            Some((colr[10] & 0x80) != 0)
                        } else {
                            None
                        };
                        color_description = Some((primaries, transfer, matrix, full_range));
                        color_nclx =
                            Some((primaries, transfer, matrix, full_range.unwrap_or(false)));
                    } else if colr.len() > 4 && matches!(&colr[0..4], b"rICC" | b"prof") {
                        color_icc = Some(&colr[4..]);
                    }
                } else if &tag == b"pasp" {
                    let pasp = &children[cstart..cend];
                    if pasp.len() >= 8 {
                        let h = u32::from_be_bytes([pasp[0], pasp[1], pasp[2], pasp[3]]);
                        let v = u32::from_be_bytes([pasp[4], pasp[5], pasp[6], pasp[7]]);
                        if h > 0 && v > 0 {
                            pixel_aspect = Some((h, v));
                        }
                    }
                }
            }
        }
        hdr_children = body.get(78..).unwrap_or(&[]);
    } else if matches!(
        &code,
        b"mp4a"
            | b"ac-3"
            | b".mp2"
            | b".mp3"
            | b"alac"
            | b"fLaC"
            | b"lpcm"
            | b"sowt"
            | b"twos"
            | b"fl32"
            | b"fl64"
            | b"in24"
            | b"in32"
    ) {
        body.get(..28)?;
        is_ac3 = &code == b"ac-3";
        let sound_version = u16::from_be_bytes([body[8], body[9]]);
        channels = u16::from_be_bytes([body[16], body[17]]);
        let sample_bits = u16::from_be_bytes([body[18], body[19]]);
        sample_rate = u32::from(u16::from_be_bytes([body[24], body[25]]));
        let child_offset = match sound_version {
            1 if body.len() >= 44 => {
                let bpf = u32::from_be_bytes([body[36], body[37], body[38], body[39]]);
                if bpf > 0 {
                    pcm_frame_bytes = bpf;
                }
                44
            }
            2 if body.len() >= 64 => {
                let rate_f64 = f64::from_be_bytes(body[32..40].try_into().unwrap_or([0; 8]));
                if rate_f64 > 0.0 {
                    sample_rate = rate_f64.round() as u32;
                }
                let ch_u32 = u32::from_be_bytes(body[40..44].try_into().unwrap_or([0; 4]));
                if ch_u32 > 0 && ch_u32 <= u32::from(u16::MAX) {
                    channels = ch_u32 as u16;
                }
                64
            }
            _ => 28,
        };
        pcm = PcmFormat::from_entry(&code, &body[child_offset..]);
        if let Some(fmt) = pcm {
            pcm_frame_bytes = u32::from(fmt.depth.bits() / 8) * u32::from(channels);
        } else if matches!(&code, b"lpcm" | b"fl32" | b"fl64" | b"in32") && pcm_frame_bytes == 0 {
            let bps = match &code {
                b"fl64" => 8,
                b"in32" | b"fl32" => 4,
                _ => u32::from(sample_bits.max(16) / 8),
            };
            pcm_frame_bytes = bps.saturating_mul(u32::from(channels.max(1)));
        }
        if &code == b"fLaC" {
            let found = find_child_box(body, child_offset, b"dfLa")
                .or_else(|| find_child_box(body, 28, b"dfLa"));
            if let Some(raw) = found {
                let blocks = if raw.len() > 4 { &raw[4..] } else { raw };
                avcc = AvccSlice::FlacBlocks(blocks);
                if blocks.len() >= 22 {
                    let sr_ch_bps =
                        u32::from_be_bytes([blocks[14], blocks[15], blocks[16], blocks[17]]);
                    let flac_sr = sr_ch_bps >> 12;
                    let flac_ch = ((sr_ch_bps >> 9) & 0x7) + 1;
                    if flac_sr > 0 {
                        sample_rate = flac_sr;
                    }
                    if flac_ch > 0 {
                        channels = flac_ch as u16;
                    }
                }
            }
        } else if &code == b"alac" {
            let found = find_child_box(body, child_offset, b"alac")
                .or_else(|| {
                    find_child_box(body, child_offset, b"wave")
                        .and_then(|wave| find_box(wave, b"alac"))
                })
                .or_else(|| find_child_box(body, 28, b"alac"));
            if let Some(raw) = found {
                let cookie = if raw.len() >= 28 { &raw[4..28] } else { raw };
                alac_cookie = cookie;
                if cookie.len() >= 24 {
                    channels = u16::from(cookie[9]);
                    let rate = u32::from_be_bytes([cookie[20], cookie[21], cookie[22], cookie[23]]);
                    if rate > 0 {
                        sample_rate = rate;
                    }
                }
            }
        } else {
            let esds = find_child_box(body, child_offset, b"esds")
                .or_else(|| {
                    find_child_box(body, child_offset, b"wave")
                        .and_then(|wave| find_box(wave, b"esds"))
                })
                .or_else(|| find_child_box(body, 28, b"esds"));
            if let Some(esds) = esds {
                if let Some(oti) = find_esds_object_type(esds) {
                    if matches!(oti, 0x69 | 0x6B) {
                        codec_override = Some(".mp2");
                    }
                }
                if let Some((asc, asc_raw, asc_rate, asc_channels)) = parse_esds_audio_config(esds)
                {
                    audio_specific_config = asc;
                    audio_specific_config_raw = asc_raw;
                    if asc_rate > 0 {
                        sample_rate = asc_rate;
                    }
                    if asc_channels > 0 {
                        channels = asc_channels;
                    }
                }
            }
        }
    } else if &code == b"mp4s" {
        if let Some(esds) = find_child_box(body, 8, b"esds") {
            // Preserve the 64-byte VobSub YUV CLUT from DecSpecificInfoTag (0x05).
            if let Some(pos) = esds.windows(2).position(|w| w == [0x05, 64]) {
                if pos + 2 + 64 <= esds.len() {
                    audio_specific_config_raw = &esds[pos + 2..pos + 2 + 64];
                }
            }
        }
    } else if video {
        // Every other visual sample entry, the ProRes and DNxHR entries
        // among them, carries the picture size in the same place the AVC and
        // HEVC entries do.
        body.get(..28)?;
        width = u32::from(u16::from_be_bytes([body[24], body[25]]));
        height = u32::from(u16::from_be_bytes([body[26], body[27]]));
        if let Some(pasp) = find_child_box(body, 78, b"pasp") {
            if pasp.len() >= 8 {
                let h = u32::from_be_bytes([pasp[0], pasp[1], pasp[2], pasp[3]]);
                let v = u32::from_be_bytes([pasp[4], pasp[5], pasp[6], pasp[7]]);
                if h > 0 && v > 0 {
                    pixel_aspect = Some((h, v));
                }
            }
        }
    }
    Some(ParsedStsd {
        codec_code: code,
        codec_override,
        width,
        height,
        pixel_aspect,
        avcc,
        field_order,
        color_nclx,
        color_description,
        color_icc,
        hdr_children,
        audio_specific_config,
        audio_specific_config_raw,
        alac_cookie,
        pcm_frame_bytes,
        pcm,
        is_ac3,
        channels,
        sample_rate,
    })
}

/// Read a descriptor's expandable length within its enclosing descriptor.
fn descriptor(data: &[u8], tag: u8) -> Option<&[u8]> {
    let (&actual, data) = data.split_first()?;
    if actual != tag {
        return None;
    }
    let mut length = 0usize;
    for (i, &byte) in data.iter().take(4).enumerate() {
        length = (length << 7) | usize::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            return data.get(i + 1..i + 1 + length);
        }
    }
    None
}

fn find_esds_decoder_config(esds: &[u8]) -> Option<&[u8]> {
    let body = esds.get(4..)?;
    let decoder = if body.first() == Some(&3) {
        let stream = descriptor(body, 3)?;
        let flags = *stream.get(2)?;
        let mut pos = 3;
        if flags & 0x80 != 0 {
            pos += 2;
        }
        if flags & 0x40 != 0 {
            pos += 1 + usize::from(*stream.get(pos)?);
        }
        if flags & 0x20 != 0 {
            pos += 2;
        }
        stream.get(pos..)?
    } else {
        body
    };
    if decoder.first() == Some(&4) {
        descriptor(decoder, 4)
    } else {
        Some(decoder)
    }
}

fn find_esds_object_type(esds: &[u8]) -> Option<u8> {
    let body = esds.get(4..)?;
    let decoder = if body.first() == Some(&3) {
        let stream = descriptor(body, 3)?;
        let flags = *stream.get(2)?;
        let mut pos = 3;
        if flags & 0x80 != 0 {
            pos += 2;
        }
        if flags & 0x40 != 0 {
            pos += 1 + usize::from(*stream.get(pos)?);
        }
        if flags & 0x20 != 0 {
            pos += 2;
        }
        stream.get(pos..)?
    } else {
        body
    };
    if decoder.first() == Some(&4) {
        descriptor(decoder, 4)?.first().copied()
    } else {
        None
    }
}

#[cfg(test)]
fn find_audio_specific_config(esds: &[u8]) -> Option<[u8; 2]> {
    parse_esds_audio_config(esds).map(|(asc, _, _, _)| asc)
}

fn parse_esds_audio_config(esds: &[u8]) -> Option<([u8; 2], &[u8], u32, u16)> {
    const AAC_RATES: [u32; 13] = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ];
    fn read_bits(bytes: &[u8], bit: &mut usize, count: usize) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..count {
            let b = *bytes.get(*bit >> 3)?;
            v = (v << 1) | u32::from((b >> (7 - (*bit & 7))) & 1);
            *bit += 1;
        }
        Some(v)
    }

    let dec = find_esds_decoder_config(esds)?;
    let specific = if dec.len() >= 13 && dec.get(13).is_some_and(|&t| t == 5) {
        &dec[13..]
    } else {
        dec
    };
    let dsi = descriptor(specific, 5)?;
    let raw_asc: [u8; 2] = dsi.get(..2)?.try_into().ok()?;

    let mut bit = 0usize;
    let mut aot = read_bits(dsi, &mut bit, 5)?;
    if aot == 31 {
        aot = 32 + read_bits(dsi, &mut bit, 6)?;
    }
    let freq_idx = read_bits(dsi, &mut bit, 4)?;
    let rate = if freq_idx == 15 {
        read_bits(dsi, &mut bit, 24)?
    } else {
        AAC_RATES.get(freq_idx as usize).copied().unwrap_or(0)
    };
    let ch_cfg = read_bits(dsi, &mut bit, 4)?;
    let channels = match ch_cfg {
        n @ 1..=6 => n as u16,
        7 => 8,
        _ => 0,
    };
    let asc = if aot == 2 && freq_idx == 15 && rate > 0 {
        if let Some(idx) = AAC_RATES.iter().position(|&r| r == rate) {
            let mapped_idx = idx as u8;
            let ch_nibble = (ch_cfg as u8) & 0x0F;
            [
                (2u8 << 3) | ((mapped_idx >> 1) & 0x07),
                ((mapped_idx & 1) << 7) | (ch_nibble << 3),
            ]
        } else {
            raw_asc
        }
    } else {
        // Preserve the true AudioSpecificConfig object type (never rewrite SBR AOT 5 or PS AOT 29 to AAC-LC).
        raw_asc
    };
    Some((asc, dsi, rate, channels))
}

/// Blank ancillary padding in leading AAC fill elements without shifting any
/// coded audio bits. Other extension types can contain actual signal data.
pub fn clean_aac_sample(sample: &mut [u8]) -> R<()> {
    fn bits(sample: &[u8], at: usize, count: usize) -> R<usize> {
        let mut value = 0;
        for bit in at..at + count {
            let byte = sample.get(bit / 8).ok_or("Truncated AAC fill element")?;
            value = (value << 1) | usize::from((byte >> (7 - bit % 8)) & 1);
        }
        Ok(value)
    }
    let mut at = 0;
    while bits(sample, at, 3)? == 6 {
        let mut count = bits(sample, at + 3, 4)?;
        at += 7;
        if count == 15 {
            count = 14 + bits(sample, at, 8)?;
            at += 8;
        }
        let end = at + count * 8;
        if end > sample.len().saturating_mul(8) {
            return Err("Truncated AAC fill payload".into());
        }
        if count > 0 && bits(sample, at, 4)? == 0 {
            for bit in at..end {
                sample[bit / 8] &= !(1 << (7 - bit % 8));
            }
        }
        at = end;
    }
    Ok(())
}

/// Read consecutive samples, coalescing adjacent byte ranges. PCM has one
/// entry per sample frame, so seeking separately for each entry is costly.
pub fn read_sample_range(
    file: &mut File,
    track: &Mp4Track,
    range: std::ops::Range<usize>,
) -> R<Vec<u8>> {
    let sizes = track
        .sizes
        .get(range.clone())
        .ok_or("Missing sample sizes")?;
    let offsets = track.offsets.get(range).ok_or("Missing sample offsets")?;
    let total = sizes
        .iter()
        .try_fold(0usize, |n, &s| n.checked_add(s as usize))
        .ok_or("Sample data size overflow")?;
    if total as u64 > file.metadata().map_err(|e| e.to_string())?.len() {
        return Err("Sample data exceeds movie size".into());
    }
    let mut out = vec![0; total];
    let (mut dst, mut i) = (0, 0);
    while i < sizes.len() {
        let start = offsets[i];
        let mut len = sizes[i] as usize;
        i += 1;
        while i < sizes.len() && start.checked_add(len as u64) == Some(offsets[i]) {
            len += sizes[i] as usize;
            i += 1;
        }
        file.seek(SeekFrom::Start(start))
            .map_err(|e| e.to_string())?;
        file.read_exact(&mut out[dst..dst + len])
            .map_err(|e| e.to_string())?;
        dst += len;
    }
    Ok(out)
}

/// Read one sample of a track into a caller-owned buffer, so a long
/// verification pass can reuse the same allocation for every picture.
pub fn read_sample_into(
    file: &mut File,
    track: &Mp4Track,
    index: usize,
    buffer: &mut Vec<u8>,
) -> R<()> {
    let size = *track
        .sizes
        .get(index)
        .ok_or_else(|| "Sample index out of range".to_string())?;
    let offset = *track
        .offsets
        .get(index)
        .ok_or_else(|| "Sample offset out of range".to_string())?;
    use std::io::{Read, Seek, SeekFrom};
    let schedule = super::compute::ConversionSchedule::current();
    if let Some(s) = &schedule {
        if u64::from(size) > s.memory_bytes {
            return Err("Media sample exceeds conversion memory budget".into());
        }
        buffer
            .try_reserve_exact((size as usize).saturating_sub(buffer.len()))
            .map_err(|e| format!("Sample buffer: {e}"))?;
    }
    buffer.resize(size as usize, 0);
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Cannot seek to the sample: {e}"))?;
    if let Some(s) = schedule {
        for block in buffer.chunks_mut(s.io_bytes) {
            file.read_exact(block)
                .map_err(|e| format!("Cannot read the sample: {e}"))?;
            s.record_transfer(block.len());
        }
    } else {
        file.read_exact(buffer)
            .map_err(|e| format!("Cannot read the sample: {e}"))?;
    }
    Ok(())
}

#[path = "sample_edits.rs"]
pub mod sample_edits;

/// Read one sample of a track out of an open file.
pub fn read_sample(file: &mut File, track: &Mp4Track, index: usize) -> R<Vec<u8>> {
    let mut buffer = Vec::new();
    read_sample_into(file, track, index, &mut buffer)?;
    Ok(buffer)
}

/// Visit a sequenced sample stream without changing its mux order. Independent
/// file descriptions avoid races between seeks. A window shares its byte
/// allowance across all readers, including the cost of tiny/empty samples.
pub fn visit_samples<'a, T: Sync>(
    source: &Path,
    samples: impl IntoIterator<Item = (&'a Mp4Track, usize, T)>,
    mut consume: impl FnMut(T, Vec<u8>) -> R<()>,
) -> R<()> {
    let mut file = File::open(source).map_err(|e| format!("Open MP4: {e}"))?;
    let Some(schedule) = super::compute::ConversionSchedule::current() else {
        for (track, i, key) in samples {
            consume(key, read_sample(&mut file, track, i)?)?;
        }
        return Ok(());
    };
    let mut readers = vec![std::sync::Mutex::new(file)];
    let mut samples = samples.into_iter().peekable();
    let mut window = Vec::new();
    while samples.peek().is_some() {
        let mut bytes = 0usize;
        while let Some((track, i, _)) = samples.peek() {
            let size = *track.sizes.get(*i).ok_or("Sample index out of range")? as usize;
            let cost = size.saturating_add(
                2 * (std::mem::size_of::<R<Vec<u8>>>() + std::mem::size_of::<T>() + 16),
            );
            if !window.is_empty() && bytes.saturating_add(cost) > schedule.io_bytes {
                break;
            }
            bytes = bytes.saturating_add(cost);
            window.push(samples.next().unwrap());
        }
        while readers.len() < schedule.workers.min(window.len()) {
            let Ok(reader) = File::open(source) else {
                break;
            };
            readers.push(std::sync::Mutex::new(reader));
        }
        let buffers = schedule.ordered(window.len(), |i| {
            let (track, s, _) = &window[i];
            let mut reader = readers[i % readers.len()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            read_sample(&mut reader, track, *s)
        });
        for ((_, _, key), sample) in window.drain(..).zip(buffers) {
            consume(key, sample?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
    use crate::media_pipeline::types::MemoryPolicy;

    #[test]
    fn pcm_descriptors_preserve_signed_samples_and_honor_enda() {
        let cases = [
            (
                b"sowt",
                vec![0x34, 0x12, 0xcc, 0xed, 0x00, 0x80, 0xff, 0x7f],
            ),
            (
                b"twos",
                vec![0x12, 0x34, 0xed, 0xcc, 0x80, 0x00, 0x7f, 0xff],
            ),
        ];
        for (entry, bytes) in cases {
            let format = PcmFormat::from_entry(entry, &[]).unwrap();
            let mut samples = Vec::new();
            format.decode(&bytes, 2, &mut samples).unwrap();
            assert_eq!(
                samples,
                [0x1234, -0x1234, -32768, 32767].map(|n| n as f32 / 32768.0)
            );
            let mut encoded = vec![];
            format.encode(&samples, &mut encoded);
            assert_eq!(encoded, bytes);
            assert!(format.decode(&bytes[..6], 2, &mut samples).is_err());
        }

        let be = [
            0x12, 0x34, 0x56, 0xed, 0xcb, 0xaa, 0x80, 0, 0, 0x7f, 0xff, 0xff,
        ];
        let le = [
            0x56, 0x34, 0x12, 0xaa, 0xcb, 0xed, 0, 0, 0x80, 0xff, 0xff, 0x7f,
        ];
        for (children, bytes) in [
            (Vec::new(), be),
            (box_wrap(b"enda", &[0, 0]), be),
            (box_wrap(b"enda", &[0, 1]), le),
            (box_wrap(b"wave", &box_wrap(b"enda", &[0, 1])), le),
        ] {
            let format = PcmFormat::from_entry(b"in24", &children).unwrap();
            let mut samples = Vec::new();
            format.decode(&bytes, 1, &mut samples).unwrap();
            assert_eq!(
                samples,
                [0x123456, -0x123456, -8388608, 8388607].map(|n| n as f32 / 8388608.0)
            );
            let mut encoded = vec![];
            format.encode(&samples, &mut encoded);
            assert_eq!(encoded, bytes);
        }

        let f64_vals = [
            -0.0f64,
            1.25f64,
            -1.125f64,
            0.12345678901234566f64,
            1.0e-12f64,
        ];
        let f64_be: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_be_bytes()).collect();
        let f64_le: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        for (children, bytes) in [
            (Vec::new(), f64_be.as_slice()),
            (box_wrap(b"enda", &[0, 0]), f64_be.as_slice()),
            (box_wrap(b"enda", &[0, 1]), f64_le.as_slice()),
            (
                box_wrap(b"wave", &box_wrap(b"enda", &[0, 1])),
                f64_le.as_slice(),
            ),
        ] {
            let format = PcmFormat::from_entry(b"fl64", &children).unwrap();
            let mut decoded = Vec::new();
            format.decode_f64(bytes, 1, &mut decoded).unwrap();
            assert_eq!(decoded.len(), f64_vals.len());
            for (got, want) in decoded.iter().zip(&f64_vals) {
                assert_eq!(got.to_bits(), want.to_bits());
            }
            let mut encoded = vec![];
            format.encode_f64(&decoded, &mut encoded);
            assert_eq!(encoded, bytes);
        }
    }

    #[test]
    fn a_partial_frame_start_retains_both_clocks() {
        assert_eq!(delayed_rate(25, 1, 21).unwrap(), (1000, 40));
        assert_eq!(delayed_rate(25, 1, 40).unwrap(), (25, 1));
        assert_eq!(delayed_rate(30_000, 1001, 21).unwrap(), (30_000, 1001));
    }

    #[test]
    fn aac_padding_does_not_change_the_next_element() {
        let mut sample = [0xc4, 0x01, 0x55, 0xe3];
        clean_aac_sample(&mut sample).unwrap();
        assert_eq!(sample, [0xc4, 0, 1, 0xe3]);
        let mut extension = [0xc4, 0xd0, 0x55, 0xe3];
        clean_aac_sample(&mut extension).unwrap();
        assert_eq!(extension, [0xc4, 0xd0, 0x55, 0xe3]);
        assert!(clean_aac_sample(&mut [0xde, 0x02]).is_err());
    }

    #[test]
    fn aac_descriptors_accept_expandable_lengths_and_reject_truncation() {
        let short = write_esds_aac(&[0x11, 0x88], 96000);
        assert_eq!(find_audio_specific_config(&short[8..]), Some([0x11, 0x88]));
        let mut nested = vec![0, 0, 0, 0, 3, 0x80, 0x80, 0x80, 25];
        nested.extend_from_slice(&short[14..]);
        assert_eq!(find_audio_specific_config(&nested), Some([0x11, 0x88]));
        assert_eq!(
            find_audio_specific_config(&nested[..nested.len() - 1]),
            None
        );
    }

    #[test]
    fn private_data_redaction_aac_descriptor_preserves_extended_configuration() {
        for len in [2, 5, 105, 127, 128, 1024] {
            let mut config = vec![0x11, 0x90];
            config.resize(len, 0);
            let encoded = aac_descriptor(&config, 128000);
            let (_, bytes, _, _) = parse_esds_audio_config(&encoded[8..]).unwrap();
            assert_eq!(bytes, config);
        }
    }

    #[test]
    fn parse_esds_preserves_sbr_and_ps_object_types_and_extension_bytes() {
        fn wrap_dsi(dsi: &[u8]) -> Vec<u8> {
            let mut dec = vec![
                0x40,
                0x15,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                5,
                dsi.len() as u8,
            ];
            dec.extend_from_slice(dsi);
            let mut es = vec![0, 1, 0, 4, dec.len() as u8];
            es.extend_from_slice(&dec);
            let mut body = vec![0, 0, 0, 0, 3, es.len() as u8];
            body.extend_from_slice(&es);
            body
        }
        // AOT 5 (SBR) must NOT be rewritten to AOT 2.
        let sbr_esds = wrap_dsi(&[0x2b, 0x92, 0x08, 0x00]);
        let (asc, raw, _, _) = parse_esds_audio_config(&sbr_esds).expect("parse AOT 5");
        assert_eq!(asc[0] >> 3, 5);
        assert_eq!(raw, &[0x2b, 0x92, 0x08, 0x00]);

        // AOT 29 (PS) must NOT be rewritten to AOT 2.
        let ps_esds = wrap_dsi(&[0xeb, 0x8a, 0x08, 0x00]);
        let (asc, raw, _, _) = parse_esds_audio_config(&ps_esds).expect("parse AOT 29");
        assert_eq!(asc[0] >> 3, 29);
        assert_eq!(raw, &[0xeb, 0x8a, 0x08, 0x00]);

        // Explicit backward-compatible SBR extension bytes must be retained verbatim.
        let bc_esds = wrap_dsi(&[0x13, 0x90, 0x56, 0xe5, 0xa0]);
        let (asc, raw, _, _) = parse_esds_audio_config(&bc_esds).expect("parse backcompat");
        assert_eq!(asc, [0x13, 0x90]);
        assert_eq!(raw, &[0x13, 0x90, 0x56, 0xe5, 0xa0]);
    }

    #[test]
    fn empty_padding_and_extended_media_do_not_hide_track_tables() {
        let mut bytes = box_wrap(b"free", &[]);
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(b"mdat");
        bytes.extend_from_slice(&20u64.to_be_bytes());
        bytes.extend_from_slice(&[1, 2, 3, 4]);
        bytes.extend_from_slice(&box_wrap(b"moov", b"tracks"));
        assert_eq!(find_box(&bytes, b"moov"), Some(b"tracks".as_slice()));
        bytes[16..24].copy_from_slice(&u64::MAX.to_be_bytes());
        assert!(find_box(&bytes, b"moov").is_none());
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("disc-mp4-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    #[test]
    fn a_written_file_is_faststart_and_carries_no_provenance() {
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let dir = scratch_dir("faststart");
        let target = dir.join("out.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));

        let mut writer = Mp4Writer::create(
            &target,
            w as u32,
            h as u32,
            25,
            &MediaTags {
                title: "Dune".into(),
                ..MediaTags::default()
            },
            &[MarkerSpan {
                start_ms: 0,
                end_ms: 1000,
                kind: MarkerKind::Chapter,
                label: "Opening".into(),
            }],
        )
        .expect("writer");

        let track = writer.add_audio(AudioTrackSpec::aac(
            "English",
            *b"eng",
            48_000,
            2,
            [0x11, 0x90],
        ));
        writer.set_video_config(encoder.avcc_record());

        for f in 0..4usize {
            let y = vec![100u8; w * h];
            let u = vec![120u8; (w / 2) * (h / 2)];
            let v = vec![140u8; (w / 2) * (h / 2)];
            let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, f as u64 * 40_000, f == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .expect("video");
            writer.set_audio_frame_samples(track, 1024);
            writer.write_audio_sample(track, &[0u8; 32]).expect("audio");
        }
        writer.finish().expect("finish");

        let bytes = std::fs::read(&target).expect("read");
        assert_eq!(&bytes[4..8], b"ftyp");
        let moov = bytes.windows(4).position(|w| w == b"moov").expect("moov");
        let mdat = bytes.windows(4).position(|w| w == b"mdat").expect("mdat");
        assert!(moov < mdat, "moov must come before mdat for faststart");
        assert!(
            bytes.windows(4).any(|w| w == b"chpl"),
            "chapters must be present"
        );
        verify_clean_metadata(&bytes).expect("clean metadata");
        let movie = find_box(&bytes, b"moov").expect("movie");
        let picture = find_box(movie, b"trak").expect("picture track");
        let header = find_box(picture, b"tkhd").expect("picture header");
        assert_eq!(header.len(), 84, "picture header has every fixed field");
        let mut old_header = header.to_vec();
        old_header.drain(38..40);
        let old_header = box_wrap(b"tkhd", &old_header);
        let mut old_picture = old_header;
        old_picture.extend_from_slice(&picture[8 + header.len()..]);
        let old_track =
            read_track(&old_picture).expect("older short picture header remains readable");
        assert!(old_track.is_video());
        assert_eq!((old_track.width, old_track.height), (64, 48));
        let tracks = read_tracks(&target).expect("readback tracks");
        assert_eq!(tracks.len(), 2);
        assert!(tracks[0].enabled);
        assert!(tracks[1].enabled);
        assert_eq!(tracks[1].alternate_group, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_scratch_file_does_not_survive_the_write() {
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let dir = scratch_dir("scratch");
        let target = dir.join("out.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(64, 48, 25, 800));
        let mut writer =
            Mp4Writer::create(&target, 64, 32, 25, &MediaTags::default(), &[]).expect("writer");
        writer.set_video_config(encoder.avcc_record());
        let y = vec![80u8; 64 * 48];
        let u = vec![100u8; 32 * 24];
        let v = vec![120u8; 32 * 24];
        let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, 0, true);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video");
        let recorded_scratches = writer.scratches.clone();
        assert!(
            recorded_scratches.iter().all(|p| p.exists()),
            "the unique scratch file must exist while open"
        );
        writer.finish().expect("finish");
        assert!(
            recorded_scratches.iter().all(|p| !p.exists()),
            "the scratch file must be removed"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_reordered_track_records_when_each_picture_is_shown() {
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let dir = scratch_dir("ctts");
        let target = dir.join("out.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
        let mut writer =
            Mp4Writer::create(&target, w as u32, h as u32, 25, &MediaTags::default(), &[])
                .expect("writer");
        writer.set_video_config(encoder.avcc_record());

        // The pictures are coded in the order 0, 3, 2, 1 and shown in the
        // order 0, 1, 2, 3, which is what a B picture does to a track.
        let coded_order = [0usize, 3, 2, 1];
        let offsets = [0i32, 2, 0, -2];
        for (index, frame) in coded_order.iter().enumerate() {
            let y = vec![100u8 + *frame as u8; w * h];
            let u = vec![120u8; (w / 2) * (h / 2)];
            let v = vec![140u8; (w / 2) * (h / 2)];
            let (sample, _) =
                encoder.encode_yuv420p(&topo, &y, &u, &v, *frame as u64 * 40_000, *frame == 0);
            writer
                .write_video_sample_at(&sample.avcc_sample, sample.keyframe, offsets[index])
                .expect("video");
        }
        writer.finish().expect("finish");

        let bytes = std::fs::read(&target).expect("read");
        assert!(
            bytes.windows(4).any(|w| w == b"ctts"),
            "a reordered track must carry a composition offset box"
        );
        verify_clean_metadata(&bytes).expect("clean metadata");

        let tracks = read_tracks(&target).expect("tracks");
        let video = tracks.iter().find(|t| t.is_video()).expect("a video track");
        assert_eq!(video.composition_offsets.len(), 4);
        // The stored offsets are moved forward so the earliest one is zero.
        assert_eq!(video.composition_offsets, vec![2000, 4000, 2000, 0]);
        assert_eq!(
            (0..4)
                .map(|i| video.composition_offset_frames(i))
                .collect::<Vec<i32>>(),
            vec![2, 4, 2, 0]
        );
        // The picture that is shown two frames after it is decoded is the
        // second one, and the picture that is shown before it is decoded is
        // the last one.
        assert_eq!(video.composition_offset_frames(1), 4);
        assert_eq!(video.composition_offset_frames(3), 0);
        let mut shown: Vec<usize> = (0..4).collect();
        shown.sort_by_key(|i| {
            *i as i64 * video.sample_delta as i64 + video.composition_offsets[*i] as i64
        });
        assert_eq!(shown, vec![0, 3, 2, 1]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_track_that_is_not_reordered_carries_no_composition_offset_box() {
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let dir = scratch_dir("no-ctts");
        let target = dir.join("out.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
        let mut writer =
            Mp4Writer::create(&target, w as u32, h as u32, 25, &MediaTags::default(), &[])
                .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        for frame in 0..3usize {
            let y = vec![100u8; w * h];
            let u = vec![120u8; (w / 2) * (h / 2)];
            let v = vec![140u8; (w / 2) * (h / 2)];
            let (sample, _) =
                encoder.encode_yuv420p(&topo, &y, &u, &v, frame as u64 * 40_000, frame == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .expect("video");
        }
        writer.finish().expect("finish");
        let bytes = std::fs::read(&target).expect("read");
        assert!(
            !bytes.windows(4).any(|w| w == b"ctts"),
            "a track shown in decode order must carry no composition offset box"
        );
        let tracks = read_tracks(&target).expect("tracks");
        let video = tracks.iter().find(|t| t.is_video()).expect("a video track");
        assert!(video.composition_offsets.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn declared_audio_order_is_the_delivered_default_order() {
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let dir = scratch_dir("audio-order");
        let target = dir.join("out.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
        let mut writer =
            Mp4Writer::create(&target, w as u32, h as u32, 25, &MediaTags::default(), &[])
                .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        let y = vec![100u8; w * h];
        let u = vec![120u8; (w / 2) * (h / 2)];
        let v = vec![140u8; (w / 2) * (h / 2)];
        let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, 0, true);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video");
        // The selected main track is declared first; a stereo English alternate
        // and a French alternate follow. The writer must not promote either
        // alternate ahead of the selected track.
        let first = writer.add_audio(AudioTrackSpec::ac3(
            "Original Dolby Digital",
            *b"eng",
            48_000,
            6,
        ));
        let second = writer.add_audio(AudioTrackSpec::ac3("English", *b"eng", 48_000, 2));
        let third = writer.add_audio(AudioTrackSpec::ac3("French", *b"fra", 48_000, 2));
        for (index, fill) in [(first, 0xAAu8), (second, 0xBB), (third, 0xCC)] {
            writer.set_audio_frame_samples(index, 1536);
            writer
                .write_audio_sample(index, &vec![fill; 768])
                .expect("audio");
        }
        writer.finish().expect("finish");
        let tracks = read_tracks(&target).expect("tracks");
        let audio: Vec<_> = tracks.iter().filter(|t| !t.is_video()).collect();
        assert_eq!(audio.len(), 3);
        assert_eq!(audio[0].language, *b"eng");
        assert_eq!(audio[0].channels, 6);
        assert_eq!(audio[1].language, *b"eng");
        assert_eq!(audio[1].channels, 2);
        assert_eq!(audio[2].language, *b"fra");
        let mut file = std::fs::File::open(&target).expect("open");
        for (track, fill) in audio.iter().zip([0xAAu8, 0xBB, 0xCC]) {
            let bytes = read_sample(&mut file, track, 0).expect("sample");
            assert!(bytes.iter().all(|&b| b == fill));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn set_mp4_title_updates_faststart_and_trailing_moov_losslessly_and_strips_provenance() {
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let dir = scratch_dir("set-title");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
        let y = vec![110u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, 0, true);

        let initial_tags = MediaTags {
            title: "INCOMPLETE DVD RECOVERY".into(),
            ..MediaTags::default()
        };
        let chapters = vec![MarkerSpan {
            start_ms: 0,
            end_ms: 40,
            kind: MarkerKind::Chapter,
            label: "Opening".into(),
        }];

        // 1. Faststart MP4 (default Mp4Writer layout: ftyp -> moov -> mdat):
        //    Case A: 8-byte shrink ("INCOMPLETE DVD RECOVERY" -> "Pan's Labyrinth") uses free box pad.
        let fast = dir.join("fast.mp4");
        let mut writer = Mp4Writer::create(&fast, w as u32, h as u32, 25, &initial_tags, &chapters)
            .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video");
        writer.finish().expect("finish");
        let len_before = std::fs::metadata(&fast).unwrap().len();
        assert_eq!(
            read_mp4_title(&fast).unwrap().as_deref(),
            Some("INCOMPLETE DVD RECOVERY")
        );

        set_mp4_title(&fast, "Pan's Labyrinth").expect("faststart 8-byte shrink");
        assert_eq!(
            std::fs::metadata(&fast).unwrap().len(),
            len_before,
            "mdat must not move"
        );
        assert_eq!(
            read_mp4_title(&fast).unwrap().as_deref(),
            Some("Pan's Labyrinth")
        );
        assert_eq!(
            read_chapters(&fast).unwrap().len(),
            1,
            "chapters must survive"
        );
        assert_eq!(
            crate::media_pipeline::analysis::count_decoded_frames(&fast).unwrap(),
            1
        );

        //    Case B: 3-byte shrink ("Pan's Labyrinth" -> "Iron Man 2!!") uses hdlr NUL pad.
        set_mp4_title(&fast, "Iron Man 2!!").expect("faststart 3-byte shrink");
        assert_eq!(
            std::fs::metadata(&fast).unwrap().len(),
            len_before,
            "mdat must not move"
        );
        assert_eq!(
            read_mp4_title(&fast).unwrap().as_deref(),
            Some("Iron Man 2!!")
        );
        assert_eq!(
            crate::media_pipeline::analysis::count_decoded_frames(&fast).unwrap(),
            1
        );

        //    Case C: Expansion beyond initial moov size shifts stco/co64 cleanly.
        let long_title = "Iron Man 2 Extended Director Cut Collector Edition Remaster";
        set_mp4_title(&fast, long_title).expect("faststart expand");
        assert_eq!(read_mp4_title(&fast).unwrap().as_deref(), Some(long_title));
        assert_eq!(read_chapters(&fast).unwrap().len(), 1);
        assert_eq!(
            crate::media_pipeline::analysis::count_decoded_frames(&fast).unwrap(),
            1
        );

        // 2. Trailing-moov MP4 (ftyp -> mdat -> moov, like legacy muxers with ©too provenance):
        let trailing = dir.join("trailing.mp4");
        {
            let mut src = File::open(&fast).unwrap();
            let src_len = src.metadata().unwrap().len();
            let atoms = scan_top_level_atoms(&mut src, src_len).unwrap();
            let ftyp = atoms.iter().find(|a| &a.tag == b"ftyp").unwrap();
            let moov = atoms.iter().find(|a| &a.tag == b"moov").unwrap();
            let mdat = atoms.iter().find(|a| &a.tag == b"mdat").unwrap();
            let read_raw = |f: &mut File, a: TopLevelAtom| -> Vec<u8> {
                let mut b = vec![0u8; a.size as usize];
                f.seek(SeekFrom::Start(a.pos)).unwrap();
                f.read_exact(&mut b).unwrap();
                b
            };
            let ftyp_raw = read_raw(&mut src, *ftyp);
            let mut moov_raw = read_raw(&mut src, *moov);
            let mdat_raw = read_raw(&mut src, *mdat);
            // Move mdat right after ftyp: shift chunk offsets by -(moov.size)
            shift_moov_chunk_offsets(&mut moov_raw, -(moov.size as i64)).unwrap();
            let mut dst = File::create(&trailing).unwrap();
            dst.write_all(&ftyp_raw).unwrap();
            dst.write_all(&mdat_raw).unwrap();
            dst.write_all(&moov_raw).unwrap();
        }
        assert_eq!(
            crate::media_pipeline::analysis::count_decoded_frames(&trailing).unwrap(),
            1
        );
        set_mp4_title(&trailing, "Iron Man 2").expect("trailing moov update");
        assert_eq!(
            read_mp4_title(&trailing).unwrap().as_deref(),
            Some("Iron Man 2")
        );
        assert_eq!(
            crate::media_pipeline::analysis::count_decoded_frames(&trailing).unwrap(),
            1
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mp4_writer_create_with_file_writes_directly_without_reopening_target() {
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let dir = crate::media_pipeline::scratch_dir("mp4-exclusive", "direct");
        let target = dir.join("exclusive.mp4");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&target)
            .unwrap();
        let (w, h) = (32, 32);
        let mut enc = crate::media_pipeline::h264::RealH264Encoder::new(w, h, 25, 400);
        let topo = crate::media_pipeline::compute::ComputeTopology::discover(
            crate::media_pipeline::types::MemoryPolicy::Standard,
            false,
        );
        let (sample, _) = enc.encode_yuv420p(
            &topo,
            &vec![128u8; w * h],
            &vec![128u8; (w / 2) * (h / 2)],
            &vec![128u8; (w / 2) * (h / 2)],
            0,
            true,
        );
        let mut writer = Mp4Writer::create_with_file(
            &target,
            file,
            w as u32,
            h as u32,
            25,
            &MediaTags::default(),
            &[],
        )
        .expect("create_with_file");
        writer.set_video_config(enc.avcc_record());
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
        writer.finish().unwrap();
        assert_eq!(
            crate::media_pipeline::analysis::count_decoded_frames(&target).unwrap(),
            1
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mov_extension_writes_quicktime_qt_major_brand() {
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let dir = scratch_dir("mov-qt-brand");
        let mov_target = dir.join("clip.mov");
        let mp4_target = dir.join("clip.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        for (target, expected_brand) in [(&mov_target, b"ftypqt  "), (&mp4_target, b"ftypisom")] {
            let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
            let mut writer =
                Mp4Writer::create(target, w as u32, h as u32, 25, &MediaTags::default(), &[])
                    .expect("writer");
            writer.set_video_config(encoder.avcc_record());
            let y = vec![100u8; w * h];
            let u = vec![128u8; (w / 2) * (h / 2)];
            let v = vec![128u8; (w / 2) * (h / 2)];
            let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, 0, true);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .expect("video");
            writer.finish().expect("finish");
            let bytes = std::fs::read(target).expect("read");
            assert_eq!(&bytes[4..12], expected_brand);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audio_lead_writes_elst_empty_edit_and_keeps_stts_uniform() {
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let dir = scratch_dir("audio-lead-elst");
        let target = dir.join("lead.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 800));
        let mut writer =
            Mp4Writer::create(&target, w as u32, h as u32, 25, &MediaTags::default(), &[])
                .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        let y = vec![80u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        for f in 0..25u64 {
            let (sample, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, f * 40_000, f == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }
        let track = writer.add_audio(AudioTrackSpec::ac3("English", *b"eng", 48_000, 2));
        let ac3_stream = crate::media_pipeline::ac3::generate_ac3_stream(
            10,
            crate::media_pipeline::ac3::Ac3Role::Main,
        );
        let split = crate::media_pipeline::ac3::split_syncframes(&ac3_stream);
        for frame in &split.frames {
            writer.set_audio_frame_samples(track, 1536);
            writer.write_audio_sample(track, frame).unwrap();
        }
        writer.set_audio_lead_ms(track, 320);
        writer.finish().unwrap();

        let tracks = read_tracks(&target).unwrap();
        let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(
            audio.start_delay_ms, 320,
            "elst empty edit must delay audio by 320 ms"
        );
        assert_eq!(
            audio.sample_delta, 1536,
            "sample 0 stts delta must stay 1536 ticks"
        );
        assert!(
            audio.sample_durations.iter().all(|&d| d == 1536),
            "every AC-3 sample must keep exact 1536-tick duration in stts"
        );
        assert_eq!(audio.duration_ticks, 10 * 1536);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_tracks_budgeted_reserves_codec_config_and_track_name_before_copy_and_retains_leases() {
        use disc_library::memory_budget::{
            enter_local_config, shared_budget_test_lock, shared_ledger, shared_status,
            BudgetConfig, Ceiling, ResourceMode,
        };

        let _budget_lock = shared_budget_test_lock();
        let dir = scratch_dir("mp4-metadata-pre-reserve");
        let target = dir.join("large_metadata.mp4");

        // Build a real MP4 container carrying a 256 KiB avcC codec config and
        // a 128 KiB non-generic audio track name.
        let large_avcc: Vec<u8> = (0..(256 * 1024)).map(|i| (i % 251) as u8).collect();
        let long_name = format!("  Director Commentary {}  ", "A".repeat(128 * 1024));
        let expected_name = long_name.trim().to_owned();

        let mut writer =
            Mp4Writer::create(&target, 64, 48, 25, &MediaTags::default(), &[]).expect("writer");
        writer.set_video_codec(*b"avc1", *b"avcC", large_avcc.clone());
        writer
            .write_video_sample(&[0x00, 0x00, 0x00, 0x02, 0x65, 0x88], true)
            .unwrap();
        let audio_idx = writer.add_audio(AudioTrackSpec::ac3(&long_name, *b"eng", 48_000, 2));
        writer.set_audio_frame_samples(audio_idx, 1536);
        let ac3_stream = crate::media_pipeline::ac3::generate_ac3_stream(
            2,
            crate::media_pipeline::ac3::Ac3Role::Main,
        );
        let split = crate::media_pipeline::ac3::split_syncframes(&ac3_stream);
        for frame in &split.frames {
            writer.write_audio_sample(audio_idx, frame).unwrap();
        }
        writer.finish().unwrap();

        let moov = top_level_box(&target, b"moov").expect("read raw moov");
        let moov_len = moov.len() as u64;
        let avcc_len = large_avcc.len() as u64;
        let name_len = expected_name.len() as u64;

        let mp4_ledger_bytes = |prefix: &str| -> u64 {
            let ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
            ledger
                .resident_modules()
                .into_iter()
                .filter(|m| m.name.starts_with(prefix))
                .map(|m| m.system_bytes)
                .sum()
        };

        let occupied_system_bytes = || {
            let status = shared_status();
            let ceiling = if status.unified {
                status.combined_ceiling
            } else {
                status.system_ceiling
            };
            ceiling.saturating_sub(status.headroom_system)
        };

        // The two refusal probes allow half the actual fixture field, rounded
        // down in bytes (256 KiB avcC and the trimmed commentary name).
        // 1. While `moov` is still resident during `read_tracks_budgeted`, a
        //    Configured ceiling that fits `moov` + half of `avcC` must refuse
        //    BEFORE copying `avcC`, naming `mp4_reader:track_config` and
        //    leaving zero lingering reservations.
        {
            let _tight = enter_local_config(BudgetConfig {
                mode: ResourceMode::Performance,
                ceiling: Ceiling::Bytes(occupied_system_bytes() + moov_len + avcc_len / 2),
                reserve: Some(0),
            });
            let err = read_tracks_budgeted(&target, false)
                .err()
                .expect("tight ceiling while moov is live must refuse before copying avcC");
            assert!(
                err.contains("mp4_reader:track_config"),
                "refusal must occur at track_config pre-reservation: {err}"
            );
            assert_eq!(
                mp4_ledger_bytes("mp4_reader:"),
                0,
                "refused read_tracks_budgeted must leave zero mp4_reader reservations"
            );
        }

        // 2. Direct header parsing (`tracks_from_header_budgeted`) with a
        //    ceiling that fits `avcC` + video tables + half of `name_len` must
        //    refuse BEFORE copying the large audio track name at
        //    `mp4_reader:track_name`, releasing all prior video track leases.
        {
            let _tight_name = enter_local_config(BudgetConfig {
                mode: ResourceMode::Performance,
                ceiling: Ceiling::Bytes(occupied_system_bytes() + avcc_len + name_len / 2),
                reserve: Some(0),
            });
            let err = tracks_from_header_budgeted(&moov, false)
                .err()
                .expect("tight ceiling must refuse before copying large track name");
            assert!(
                err.contains("mp4_reader:track_name"),
                "refusal must occur at track_name pre-reservation: {err}"
            );
            assert_eq!(
                mp4_ledger_bytes("mp4_reader:"),
                0,
                "refused tracks_from_header_budgeted must leave zero mp4_reader reservations"
            );
        }

        // Allow headroom for parsed sample tables and concurrent tests sharing
        // the process residency ledger while verifying lease retention.
        // 3. A ceiling that fits `moov` + track config + track name + tables
        //    succeeds, retains both `track_config` and `track_name` leases for
        //    the lifetime of `BudgetedMp4Tracks`, and releases everything on drop.
        {
            let _fit = enter_local_config(BudgetConfig {
                mode: ResourceMode::Performance,
                ceiling: Ceiling::Bytes(
                    occupied_system_bytes()
                        + moov_len
                        + avcc_len
                        + name_len
                        + moov_len
                        + 32 * 1024 * 1024,
                ),
                reserve: Some(0),
            });
            let budgeted =
                read_tracks_budgeted(&target, false).expect("sufficient ceiling succeeds");
            assert_eq!(budgeted.tracks.len(), 2);
            let video = budgeted.tracks.iter().find(|t| t.is_video()).unwrap();
            let audio = budgeted.tracks.iter().find(|t| t.is_audio()).unwrap();
            assert_eq!(video.avcc_record, large_avcc);
            assert_eq!(audio.name, expected_name);
            assert_eq!(
                mp4_ledger_bytes("mp4_reader:moov:"),
                0,
                "raw moov lease must drop before read_tracks_budgeted returns"
            );
            assert!(
                mp4_ledger_bytes("mp4_reader:track_config:") >= avcc_len,
                "track_config lease must cover live avcc_record bytes"
            );
            assert!(
                mp4_ledger_bytes("mp4_reader:track_name:") >= name_len,
                "track_name lease must cover live decoded track name bytes"
            );
            assert!(
                budgeted.reserved_bytes() >= avcc_len + name_len,
                "BudgetedMp4Tracks::reserved_bytes must include config and track name leases"
            );
            drop(budgeted);
            assert_eq!(
                mp4_ledger_bytes("mp4_reader:"),
                0,
                "dropping BudgetedMp4Tracks must release all track metadata leases"
            );
        }

        // 4. Generic handler names and control characters / whitespace in
        //    `udta/name` preserve exact semantics without charging leases when
        //    discarded.
        {
            let udta_box = box_wrap(b"udta", &box_wrap(b"name", b"  \x01Custom \x07Track\0\0  "));
            let hdlr_generic = full_box(
                b"hdlr",
                0,
                0,
                &[
                    &[0u8; 4],
                    b"soun".as_slice(),
                    &[0u8; 12],
                    b"Sound Media Handler\0",
                ]
                .concat(),
            );
            let (decoded, lease) =
                decode_hdlr_track_name_budgeted(&udta_box, &hdlr_generic[8..], false)
                    .expect("udta/name decodes cleanly");
            assert_eq!(decoded, "Custom Track");
            assert!(lease.reserved_bytes() >= decoded.len() as u64);
            drop(lease);

            let (generic, generic_lease) =
                decode_hdlr_track_name_budgeted(&[], &hdlr_generic[8..], false)
                    .expect("generic handler name returns empty");
            assert!(generic.is_empty());
            assert_eq!(generic_lease.reserved_bytes(), 0);
        }

        // 5. YOLO lifts software caps under the same tiny ceiling.
        {
            let _tiny_yolo = enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(occupied_system_bytes() + avcc_len / 2),
                reserve: Some(0),
            });
            let yolo_tracks =
                read_tracks_budgeted(&target, true).expect("YOLO lifts software ceiling");
            assert_eq!(yolo_tracks.reserved_bytes(), 0);
            assert_eq!(
                yolo_tracks
                    .tracks
                    .iter()
                    .find(|t| t.is_video())
                    .unwrap()
                    .avcc_record,
                large_avcc
            );
            assert_eq!(
                yolo_tracks
                    .tracks
                    .iter()
                    .find(|t| t.is_audio())
                    .unwrap()
                    .name,
                expected_name
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn declared_but_empty_audio_track_is_preserved_in_shared_mp4_writer() {
        let dir = crate::media_pipeline::scratch_dir("mp4-empty-audio", "preserved");
        let path = dir.join("empty-audio.mp4");
        let mut writer =
            Mp4Writer::create(&path, 64, 48, 25, &MediaTags::default(), &[]).expect("writer");
        writer.set_video_config(vec![
            1, 66, 0xC0, 42, 0xFF, 0xE1, 0, 4, 0x67, 0x42, 0xC0, 0x1F, 1, 0, 0, 0xF0,
        ]);
        writer.add_audio(AudioTrackSpec::aac(
            "Stereo",
            *b"eng",
            48_000,
            2,
            [0x11, 0x90],
        ));
        writer.finish().expect("finish");

        let tracks = read_tracks(&path).expect("read_tracks");
        let audio: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
        assert_eq!(audio.len(), 1, "declared-but-empty audio track must remain muxed");
        assert!(audio[0].sizes.is_empty());
        assert_eq!(audio[0].codec, "mp4a");
        assert_eq!(audio[0].name, "Stereo");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
