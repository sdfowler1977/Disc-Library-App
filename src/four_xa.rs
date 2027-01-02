// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Import of RIFF `4XMV` (`.4xa` / `.4xm`) audio streams: walks the `4XMV`
//! container chunk tree and decodes both uncompressed PCM and four-bit
//! adaptive differential pulse-code modulation (IMA ADPCM, `4XMV` variant)
//! segments.
//!
//! Every segment is self-contained (raw PCM samples or per-segment ADPCM
//! predictors and step indices), so segments decode independently across cores.
//!
//! Format and codec references:
//! - *4X Movie Documentation*, Edition du 16/08/00 (Version 4.2):
//!   - pp. 16–17: soundtrack numbering (`/T track number`, default 0) and sound
//!     compression selector (`/C packer.id`: `0 = PCM`, `1 = ADPCM`, PCM default).
//!   - p. 32: soundtrack packer identifiers `XMD_SOUND_4XMOVIE_PCM` and
//!     `XMD_SOUND_4XMOVIE_ADPCM`, and the `XM_TRACK` structure.
//!   - p. 33: `XM_SOUND_TRACK` structure.
//!   - p. 34: sound format constants `XMD_MONO` (1 ch), `XMD_STEREO` (2 ch),
//!     `XMD_8BITS`, `XMD_16BITS`, `XMD_24BITS`.
//! - *Interactive Multimedia Association (IMA)*, "Recommended Practices for
//!   Enhancing Digital Audio Compatibility in Multimedia Systems", Revision 3.00
//!   (October 1992): 89-entry step size table (`STEP_TABLE`, indices `0..=88`)
//!   and 16-entry 4-bit index adjustment table (`INDEX_TABLE`).
//! - *MultimediaWiki "4xm" container and "4X IMA ADPCM" format specifications*
//!   and the reference open-source `4xm` demuxer (`parse_strk`) and `ADPCM_4XM`
//!   decoder (`adpcm_decode_init`, `adpcm_decode_frame`):
//!   - `strk` body (`strk_SIZE = 40` bytes, little-endian `u32` words; offsets
//!     relative to `strk` body start, 8 bytes past chunk FourCC):
//!     `+0` track number (`u32`), `+4` compression selector (`u32`; `0` = PCM,
//!     `1` or `2` = 4-bit ADPCM), `+8..+28` inherited `XM_TRACK` movie-container
//!     timing / `FRAM` count fields (not audio sample count), `+28` channels
//!     (`u32`, `1..=2`), `+32` sample rate in Hz (`u32`, `> 0`), `+36` bits per
//!     sample (`u32`).
//!   - `snd_` body: `+0` track number (`u32`, matching `strk + 0`), `+4` output
//!     packet byte size / reserved (`u32`), `+8..` audio payload.
//!   - `ADPCM_4XM` segment layout: `channels` little-endian `i16` initial
//!     predictors followed by `channels` little-endian `i16` initial step
//!     indices (`0..=88`), followed by `channels` contiguous per-channel nibble
//!     planes (low nibble first, `delta = ((2 * (nibble & 7) + 1) * step) >> 4`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::media_pipeline::{active_topology, compute};

pub type R<T> = Result<T, String>;

/// RIFF form type every `4XMV` movie container carries at bytes `8..12`.
pub const FORM_TYPE: [u8; 4] = *b"4XMV";

/// Minimum channel count accepted by the format and reference decoder
/// (*4X Movie Documentation*, p. 34 `XMD_MONO`; reference `ADPCM_4XM`
/// `min_channels = 1` and `4xm` demuxer `channels > 0`).
pub const MIN_CHANNELS: usize = 1;

/// Maximum channel count accepted by the format and reference decoder
/// (*4X Movie Documentation*, p. 34 `XMD_MONO`/`XMD_STEREO`; reference
/// `ADPCM_4XM` `adpcm_decode_init` default `max_channels = 2` with no
/// override for `ADPCM_4XM`).
pub const MAX_CHANNELS: usize = 2;

/// Minimum `strk` chunk body length (`strk_SIZE = 0x28 = 40` bytes, reference
/// `4xm` demuxer `parse_strk`).
const STRK_HEADER_BYTES: usize = 40;

/// Highest step index in the 89-entry IMA ADPCM step table (`0..=88`,
/// IMA Recommended Practices Rev. 3.00, 1992).
const MAX_STEP_INDEX: usize = 88;

/// Whether `prefix` opens a `4XMV` RIFF container (`RIFF....4XMV`).
pub fn opens(prefix: &[u8]) -> bool {
    prefix.len() >= 12 && &prefix[..4] == b"RIFF" && &prefix[8..12] == &FORM_TYPE
}

/// Sound encoding declared by `strk` body offset `+4` (chunk offset `+12`).
///
/// *4X Movie Documentation* (Edition du 16/08/00, pp. 17, 32) defines `0 = PCM`
/// (`XMD_SOUND_4XMOVIE_PCM`, default) and `1 = ADPCM` (`XMD_SOUND_4XMOVIE_ADPCM`).
/// Real 4.x `.4xa` streams also record `2` for the same 4-bit IMA ADPCM codec
/// (reference `4xm` demuxer treats zero as PCM and non-zero as `ADPCM_4XM`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Pcm,
    Adpcm,
}

impl Encoding {
    /// Short lowercase identifier published in analysis and import reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pcm => "pcm",
            Self::Adpcm => "adpcm",
        }
    }
}

/// 89-entry IMA ADPCM quantizer step sizes indexed by channel step index `0..=88`
/// (IMA Recommended Practices Rev. 3.00, October 1992; matches reference
/// `ff_adpcm_step_table[89]`).
const STEP_TABLE: [i32; MAX_STEP_INDEX + 1] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408,
    449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630,
    9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];

/// 16-entry IMA ADPCM 4-bit nibble step-index deltas
/// (IMA Recommended Practices Rev. 3.00, October 1992; matches reference
/// `ff_adpcm_index_table[16]`).
const INDEX_TABLE: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn fourcc(bytes: &[u8], at: usize) -> [u8; 4] {
    [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
}

/// One audio segment: the payload bytes of a `snd_` chunk past its 8-byte
/// header (`track_id: u32`, `output_bytes: u32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// First byte of the segment payload (past the 8-byte `snd_` header).
    pub start: usize,
    /// One past the last byte of the segment payload.
    pub end: usize,
}

/// One audio stream declared by a `strk` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Track {
    /// Published soundtrack number from `strk` body offset `+0` (chunk `+8`).
    pub id: u32,
    /// Audio encoding selected by `strk` body offset `+4` (chunk `+12`).
    pub encoding: Encoding,
    pub channels: usize,
    pub sample_rate: u32,
    pub bit_depth: u16,
    /// Raw compression selector word from `strk` body offset `+4`.
    pub handler: u32,
    /// Audio segments attached to this stream by matching track number, in file order.
    pub segments: Vec<Segment>,
}

impl Track {
    /// Audio sample frames carried by all segments attached to this stream.
    pub fn frames(&self) -> usize {
        self.segments
            .iter()
            .map(|segment| {
                segment_frames(
                    segment.end - segment.start,
                    self.encoding,
                    self.channels,
                    self.bit_depth,
                )
            })
            .sum()
    }
}

/// A parsed `4XMV` container: its declared audio streams and their segments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Container {
    pub tracks: Vec<Track>,
}

impl Container {
    /// Audio streams carrying at least one segment.
    pub fn populated(&self) -> impl Iterator<Item = &Track> {
        self.tracks.iter().filter(|track| !track.segments.is_empty())
    }

    /// Look up an audio stream by its published soundtrack number (`strk` offset `+0`).
    pub fn track(&self, id: u32) -> Option<&Track> {
        self.tracks.iter().find(|track| track.id == id)
    }
}

/// Frames one segment decodes to for its declared encoding, channel count, and
/// bit depth:
/// - ADPCM: `((body - 4 * channels) / channels) * 2` (matches reference
///   `ADPCM_4XM` `header_size = 4 * ch`, `nb_samples = (buf_size - header_size) * 2 / ch`
///   rounded down to whole byte pairs per channel).
/// - PCM: `body / (channels * (bit_depth / 8))`.
fn segment_frames(body: usize, encoding: Encoding, channels: usize, bit_depth: u16) -> usize {
    if channels == 0 {
        return 0;
    }
    match encoding {
        Encoding::Adpcm => (body.saturating_sub(4 * channels) / channels) * 2,
        Encoding::Pcm => {
            let bytes_per_sample = usize::from(bit_depth) / 8;
            if bytes_per_sample == 0 {
                return 0;
            }
            body / (channels * bytes_per_sample)
        }
    }
}

/// One chunk located inside the container.
struct Chunk {
    id: [u8; 4],
    /// First byte past the 8-byte RIFF chunk header.
    body: usize,
    /// One past the last byte of the chunk body actually present.
    end: usize,
    /// Whether the declared body size runs past the enclosing boundary.
    short: bool,
}

fn scan(bytes: &[u8], start: usize, end: usize, found: &mut Vec<Chunk>) {
    let mut at = start;
    while at + 8 <= end {
        let id = fourcc(bytes, at);
        let body = at + 8;
        let stop = body.saturating_add(read_u32(bytes, at + 4) as usize);
        let trailing = if stop < body { 0 } else { stop & 1 };
        found.push(Chunk {
            id,
            body,
            end: stop.min(end),
            short: stop > end,
        });
        at = stop + trailing;
    }
}

/// Raw fields parsed from one 40-byte `strk` chunk body.
struct RawStream {
    offset: usize,
    id: u32,
    handler: u32,
    channels: u32,
    sample_rate: u32,
    bit_depth: u32,
}

/// Walk the `4XMV` RIFF container, collecting every audio stream and attaching
/// every `snd_` segment to its matching soundtrack by track number.
pub fn parse(bytes: &[u8]) -> R<Container> {
    if !opens(bytes) {
        return Err("Not a 4X movie container: missing RIFF 4XMV header".into());
    }
    let mut streams: Vec<RawStream> = Vec::new();
    let mut segments: Vec<(u32, usize, usize)> = Vec::new();
    let ceiling = bytes.len().min(8 + read_u32(bytes, 4) as usize);
    let mut pending: Vec<(usize, usize)> = vec![(12, ceiling)];
    let mut guard = 0usize;
    while let Some((start, end)) = pending.pop() {
        guard += 1;
        if guard > 1 << 20 {
            return Err("4X movie container nesting is too deep".into());
        }
        let mut chunks = Vec::new();
        scan(bytes, start, end, &mut chunks);
        for chunk in chunks {
            match &chunk.id {
                b"LIST" | b"RIFF" => {
                    if chunk.end > chunk.body + 4 {
                        pending.push((chunk.body + 4, chunk.end));
                    }
                }
                b"strk" => {
                    if chunk.short || chunk.end - chunk.body < STRK_HEADER_BYTES {
                        return Err(format!(
                            "Sound stream header at byte {} is truncated: {} bytes, {STRK_HEADER_BYTES} needed",
                            chunk.body,
                            chunk.end - chunk.body
                        ));
                    }
                    // `strk` body offsets (reference `4xm` demuxer `parse_strk`,
                    // chunk header is 8 bytes earlier):
                    //   +0  track number (matches `snd_` offset +0)
                    //   +4  compression selector (0 = PCM, 1..=2 = 4-bit ADPCM)
                    //   +8..+28 inherited `XM_TRACK` container timing / FRAM count
                    //   +28 channel count
                    //   +32 sample rate (Hz)
                    //   +36 bits per sample
                    streams.push(RawStream {
                        offset: chunk.body,
                        id: read_u32(bytes, chunk.body),
                        handler: read_u32(bytes, chunk.body + 4),
                        channels: read_u32(bytes, chunk.body + 28),
                        sample_rate: read_u32(bytes, chunk.body + 32),
                        bit_depth: read_u32(bytes, chunk.body + 36),
                    });
                }
                b"snd_" => {
                    if chunk.short || chunk.end - chunk.body < 8 {
                        return Err(format!(
                            "Sound segment at byte {} is truncated: {} bytes on hand, {} declared",
                            chunk.body,
                            chunk.end - chunk.body,
                            read_u32(bytes, chunk.body - 4)
                        ));
                    }
                    // `snd_` body offsets: +0 track number, +4 output packet bytes,
                    // +8.. audio payload.
                    segments.push((read_u32(bytes, chunk.body), chunk.body + 8, chunk.end));
                }
                _ => {}
            }
        }
    }
    if streams.is_empty() {
        return Err("4X movie container declares no audio stream".into());
    }
    // Restore container file order after depth-first list traversal so segments
    // stay in chronological playback order.
    streams.sort_unstable_by_key(|stream| stream.offset);
    segments.sort_unstable_by_key(|segment| segment.1);

    let mut tracks: Vec<Track> = Vec::with_capacity(streams.len());
    let mut by_id: HashMap<u32, usize> = HashMap::with_capacity(streams.len());
    for stream in &streams {
        if by_id.contains_key(&stream.id) {
            return Err(format!(
                "4X movie container declares duplicate audio stream {}",
                stream.id
            ));
        }
        let encoding = match stream.handler {
            0 => Encoding::Pcm,
            1 | 2 => Encoding::Adpcm,
            other => {
                return Err(format!(
                    "Audio stream {} declares unsupported compression format {} (expected 0 for PCM or 1..=2 for ADPCM)",
                    stream.id, other
                ));
            }
        };
        let channels = stream.channels as usize;
        if channels < MIN_CHANNELS {
            return Err(format!(
                "Audio stream {} declares 0 channels (expected {MIN_CHANNELS}..={MAX_CHANNELS})",
                stream.id
            ));
        }
        if channels > MAX_CHANNELS {
            return Err(format!(
                "Audio stream {} declares {} channels, at most {MAX_CHANNELS} are supported",
                stream.id, channels
            ));
        }
        if stream.sample_rate == 0 {
            return Err(format!(
                "Audio stream {} declares a sample rate of zero",
                stream.id
            ));
        }
        let bit_depth = match (encoding, stream.bit_depth) {
            (Encoding::Pcm, 8 | 16 | 24) => stream.bit_depth as u16,
            (Encoding::Pcm, other) => {
                return Err(format!(
                    "Audio stream {} declares unsupported PCM bit depth {} (expected 8, 16, or 24)",
                    stream.id, other
                ));
            }
            (Encoding::Adpcm, 16) => 16u16,
            (Encoding::Adpcm, other) => {
                return Err(format!(
                    "Audio stream {} declares unsupported ADPCM bit depth {} (expected 16)",
                    stream.id, other
                ));
            }
        };
        let slot = tracks.len();
        by_id.insert(stream.id, slot);
        tracks.push(Track {
            id: stream.id,
            encoding,
            channels,
            sample_rate: stream.sample_rate,
            bit_depth,
            handler: stream.handler,
            segments: Vec::new(),
        });
    }

    for &(track_id, start, end) in &segments {
        let Some(&slot) = by_id.get(&track_id) else {
            return Err(format!(
                "Sound segment at byte {} references undeclared audio stream {}",
                start, track_id
            ));
        };
        tracks[slot].segments.push(Segment { start, end });
    }

    // Order streams by their published soundtrack number so track 0 leads when
    // present (*4X Movie Documentation*, p. 16: default track is 0).
    tracks.sort_unstable_by_key(|track| track.id);
    Ok(Container { tracks })
}

/// Predictor and adaptive step index carried by one ADPCM channel.
#[derive(Debug, Clone, Copy)]
struct Predictor {
    sample: i32,
    step: usize,
}

/// Advance one ADPCM channel by a single 4-bit nibble (`ADPCM_4XM` shift = 4:
/// `delta = ((2 * (nibble & 7) + 1) * step) >> 4`, sign bit `nibble & 8`).
fn expand(state: &mut Predictor, nibble: u8) -> i16 {
    let step = STEP_TABLE[state.step];
    let index =
        (state.step as i32 + INDEX_TABLE[nibble as usize]).clamp(0, MAX_STEP_INDEX as i32);
    let delta = ((2 * i32::from(nibble & 7) + 1) * step) >> 4;
    let sample = if nibble & 8 != 0 {
        state.sample - delta
    } else {
        state.sample + delta
    };
    state.sample = sample.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    state.step = index as usize;
    state.sample as i16
}

/// Decode one 4-bit IMA ADPCM (`ADPCM_4XM`) segment into interleaved
/// normalized `f32` samples.
fn decode_adpcm_segment(
    bytes: &[u8],
    segment: &Segment,
    channels: usize,
    out: &mut Vec<f32>,
) -> R<()> {
    let body = segment.end - segment.start;
    let header = 4 * channels;
    if body < header {
        return Err(format!(
            "Sound segment at byte {} is truncated: {} bytes, {header} needed for the ADPCM header",
            segment.start, body
        ));
    }
    let mut state: Vec<Predictor> = (0..channels)
        .map(|channel| Predictor {
            sample: i16::from_le_bytes([
                bytes[segment.start + 2 * channel],
                bytes[segment.start + 2 * channel + 1],
            ]) as i32,
            step: 0,
        })
        .collect();
    for channel in 0..channels {
        // Segment header places all `channels` i16 predictors first, then all
        // `channels` i16 step indices (reference `ADPCM_4XM` decoder).
        let step = read_u16(bytes, segment.start + 2 * channels + 2 * channel) as usize;
        if step > MAX_STEP_INDEX {
            return Err(format!(
                "Sound segment at byte {} declares step index {step} for channel {channel}, at most {MAX_STEP_INDEX}",
                segment.start
            ));
        }
        state[channel].step = step;
    }
    let payload = &bytes[segment.start + header..segment.end];
    let per_channel = payload.len() / channels;
    let frames = per_channel * 2;
    out.reserve(frames * channels);
    let mut planes: Vec<Vec<i16>> = (0..channels).map(|_| vec![0i16; frames]).collect();
    for channel in 0..channels {
        let slice = &payload[channel * per_channel..(channel + 1) * per_channel];
        let plane = &mut planes[channel];
        for (frame, byte) in slice.iter().enumerate() {
            plane[frame * 2] = expand(&mut state[channel], byte & 0x0f);
            plane[frame * 2 + 1] = expand(&mut state[channel], byte >> 4);
        }
    }
    for frame in 0..frames {
        for channel in 0..channels {
            out.push(f32::from(planes[channel][frame]) / 32768.0);
        }
    }
    Ok(())
}

/// Decode one uncompressed PCM segment (interleaved unsigned 8-bit, signed
/// 16-bit LE, or signed 24-bit LE per *4X Movie Documentation* p. 34 and
/// reference `4xm` demuxer) into interleaved normalized `f32` samples.
fn decode_pcm_segment(
    bytes: &[u8],
    segment: &Segment,
    channels: usize,
    bit_depth: u16,
    out: &mut Vec<f32>,
) -> R<()> {
    let payload = &bytes[segment.start..segment.end];
    let bytes_per_sample = usize::from(bit_depth) / 8;
    let frame_bytes = channels * bytes_per_sample;
    if frame_bytes == 0 || payload.len() % frame_bytes != 0 {
        return Err(format!(
            "PCM sound segment at byte {} is misaligned: {} bytes is not a whole multiple of frame size {frame_bytes} ({channels} channels x {bit_depth} bits)",
            segment.start,
            payload.len()
        ));
    }
    match bit_depth {
        8 => {
            out.reserve(payload.len());
            for &sample in payload {
                out.push((f32::from(sample) - 128.0) / 128.0);
            }
        }
        16 => {
            out.reserve(payload.len() / 2);
            for pair in payload.chunks_exact(2) {
                let sample = i16::from_le_bytes([pair[0], pair[1]]);
                out.push(f32::from(sample) / 32768.0);
            }
        }
        24 => {
            out.reserve(payload.len() / 3);
            for triple in payload.chunks_exact(3) {
                let sample = i32::from(triple[0])
                    | (i32::from(triple[1]) << 8)
                    | (i32::from(triple[2] as i8) << 16);
                out.push(sample as f32 / 8_388_608.0);
            }
        }
        other => {
            return Err(format!(
                "PCM sound segment at byte {} declares unsupported bit depth {other} (expected 8, 16, or 24)",
                segment.start
            ));
        }
    }
    Ok(())
}

/// Decode one segment according to its stream encoding.
fn decode_segment(
    bytes: &[u8],
    segment: &Segment,
    encoding: Encoding,
    channels: usize,
    bit_depth: u16,
    out: &mut Vec<f32>,
) -> R<()> {
    match encoding {
        Encoding::Adpcm => decode_adpcm_segment(bytes, segment, channels, out),
        Encoding::Pcm => decode_pcm_segment(bytes, segment, channels, bit_depth, out),
    }
}

/// Decoded audio for one stream.
#[derive(Debug, Clone)]
pub struct Decoded {
    /// Interleaved samples scaled so full scale is one.
    pub samples: Vec<f32>,
    pub frames: usize,
    pub channels: usize,
    pub sample_rate: u32,
    pub bit_depth: u16,
    pub encoding: Encoding,
    /// Cores that took part in the decode.
    pub participants: usize,
    /// Decode wall time in microseconds.
    pub elapsed_us: u64,
}

/// Decode one stream of a parsed container, selected by its published
/// soundtrack number (`strk` offset `+0`).
///
/// `workers` zero asks the shared scheduler for its full allocation; a
/// non-zero value is honoured even when it exceeds the detected core count.
pub fn decode(
    bytes: &[u8],
    container: &Container,
    track_id: u32,
    workers: usize,
    stop: Option<&AtomicBool>,
) -> R<Decoded> {
    let track = container
        .track(track_id)
        .ok_or_else(|| format!("No audio stream {track_id} in this container"))?;
    if track.segments.is_empty() {
        return Err(format!("Audio stream {track_id} carries no segments"));
    }
    if stop.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err("cancelled".into());
    }
    let segments: Vec<Segment> = track.segments.clone();
    let encoding = track.encoding;
    let channels = track.channels;
    let bit_depth = track.bit_depth;
    let start = std::time::Instant::now();
    let topology = active_topology(crate::overrides::accelerators_enabled());
    let (parts, receipt) = compute::parallel_map_scheduled(
        &topology,
        "four_xa_audio_import",
        workers,
        &segments,
        |segment| {
            let mut out = Vec::with_capacity(
                segment_frames(segment.end - segment.start, encoding, channels, bit_depth)
                    * channels,
            );
            decode_segment(bytes, segment, encoding, channels, bit_depth, &mut out).map(|_| out)
        },
    );
    let mut samples: Vec<f32> = Vec::new();
    for part in parts {
        let part = part?;
        samples.reserve(part.len());
        samples.extend_from_slice(&part);
    }
    let elapsed_us = start.elapsed().as_micros().min(u64::MAX as u128) as u64;
    if stop.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err("cancelled".into());
    }
    let frames = samples.len() / channels;
    Ok(Decoded {
        samples,
        frames,
        channels,
        sample_rate: track.sample_rate,
        bit_depth,
        encoding,
        participants: receipt.threads,
        elapsed_us,
    })
}
