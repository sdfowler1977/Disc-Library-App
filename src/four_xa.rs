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
//!     `XMD_SOUND_4XMOVIE_ADPCM`, and `XM_TRACK` / `XM_SOUND_TRACK` structures.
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a `strk` chunk with explicit track ID, compression selector,
    /// channels, sample rate, and bit depth.
    fn strk_chunk(id: u32, handler: u32, channels: u32, rate: u32, bits: u32) -> Vec<u8> {
        let mut out = b"strk".to_vec();
        out.extend_from_slice(&40u32.to_le_bytes());
        for word in [id, handler, 65536, 0, 1, 0, 0, channels, rate, bits] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// Build a `snd_` chunk carrying `track_id` and `payload`.
    fn snd_chunk(track_id: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = b"snd_".to_vec();
        out.extend_from_slice(&(8 + payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&track_id.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    /// Wrap `strk` and `snd_` chunks in a `RIFF....4XMV` container.
    fn wrap_container(head_chunks: &[Vec<u8>], movi_chunks: &[Vec<u8>]) -> Vec<u8> {
        let head_body: Vec<u8> = head_chunks.concat();
        let movi_body: Vec<u8> = movi_chunks.concat();
        let mut body = Vec::new();
        body.extend_from_slice(b"LIST");
        body.extend_from_slice(&(4 + head_body.len() as u32).to_le_bytes());
        body.extend_from_slice(b"HEAD");
        body.extend_from_slice(&head_body);
        body.extend_from_slice(b"LIST");
        body.extend_from_slice(&(4 + movi_body.len() as u32).to_le_bytes());
        body.extend_from_slice(b"MOVI");
        body.extend_from_slice(&movi_body);
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(4 + body.len() as u32).to_le_bytes());
        out.extend_from_slice(&FORM_TYPE);
        out.extend_from_slice(&body);
        out
    }

    /// A container holding one ADPCM stream (track 0) and one segment.
    fn container(payload: &[u8], channels: u32) -> Vec<u8> {
        wrap_container(
            &[strk_chunk(0, 2, channels, 8000, 16)],
            &[snd_chunk(0, payload)],
        )
    }

    /// A container holding one mono ADPCM stream and one segment.
    fn mono_container(payload: &[u8]) -> Vec<u8> {
        container(payload, 1)
    }

    #[test]
    fn four_xa_detects_the_container_by_form_type() {
        let bytes = mono_container(&[0x00; 16]);
        assert!(opens(&bytes));
        assert!(!opens(b"RIFF....WAVE"));
        assert!(!opens(b"4XMV"));
        let container = parse(&bytes).expect("parse");
        assert_eq!(container.tracks.len(), 1);
        assert_eq!(container.tracks[0].id, 0);
        assert_eq!(container.tracks[0].encoding, Encoding::Adpcm);
        assert_eq!(container.tracks[0].channels, 1);
        assert_eq!(container.tracks[0].sample_rate, 8000);
        assert_eq!(container.tracks[0].bit_depth, 16);
        assert_eq!(container.tracks[0].handler, 2);
        assert_eq!(container.tracks[0].segments.len(), 1);
        assert_eq!(container.tracks[0].frames(), 24);
    }

    #[test]
    fn four_xa_decodes_default_pcm_streams_across_8_16_and_24_bit() {
        // 16-bit signed LE stereo PCM (compression selector 0 = default PCM).
        let pcm16: [i16; 6] = [-32768, 16384, -1000, 1000, 0, 32767];
        let payload16: Vec<u8> = pcm16.iter().flat_map(|s| s.to_le_bytes()).collect();
        let bytes16 = wrap_container(
            &[strk_chunk(0, 0, 2, 22050, 16)],
            &[snd_chunk(0, &payload16)],
        );
        let parsed16 = parse(&bytes16).expect("parse 16-bit PCM");
        assert_eq!(parsed16.tracks[0].encoding, Encoding::Pcm);
        assert_eq!(parsed16.tracks[0].frames(), 3);
        let decoded16 = decode(&bytes16, &parsed16, 0, 2, None).expect("decode 16-bit PCM");
        assert_eq!(decoded16.encoding, Encoding::Pcm);
        assert_eq!(decoded16.frames, 3);
        assert_eq!(decoded16.channels, 2);
        let recovered16: Vec<i16> = decoded16
            .samples
            .iter()
            .map(|v| (v * 32768.0).round() as i16)
            .collect();
        assert_eq!(recovered16, pcm16);

        // 8-bit unsigned mono PCM (XMD_8BITS / PCM_U8).
        let payload8 = [0u8, 64, 128, 192, 255];
        let bytes8 = wrap_container(&[strk_chunk(0, 0, 1, 11025, 8)], &[snd_chunk(0, &payload8)]);
        let parsed8 = parse(&bytes8).expect("parse 8-bit PCM");
        assert_eq!(parsed8.tracks[0].frames(), 5);
        let decoded8 = decode(&bytes8, &parsed8, 0, 1, None).expect("decode 8-bit PCM");
        assert_eq!(decoded8.bit_depth, 8);
        assert_eq!(decoded8.frames, 5);
        assert!((decoded8.samples[0] - (-1.0)).abs() < 1e-6);
        assert!((decoded8.samples[2] - 0.0).abs() < 1e-6);
        assert!((decoded8.samples[4] - (127.0 / 128.0)).abs() < 1e-6);

        // 24-bit signed LE mono PCM (XMD_24BITS).
        let vals24: [i32; 3] = [-8_388_608, 0, 8_388_607];
        let payload24: Vec<u8> = vals24
            .iter()
            .flat_map(|v| v.to_le_bytes()[..3].to_vec())
            .collect();
        let bytes24 = wrap_container(
            &[strk_chunk(0, 0, 1, 44100, 24)],
            &[snd_chunk(0, &payload24)],
        );
        let parsed24 = parse(&bytes24).expect("parse 24-bit PCM");
        assert_eq!(parsed24.tracks[0].frames(), 3);
        let decoded24 = decode(&bytes24, &parsed24, 0, 1, None).expect("decode 24-bit PCM");
        assert_eq!(decoded24.bit_depth, 24);
        assert_eq!(decoded24.frames, 3);
        assert!((decoded24.samples[0] - (-1.0)).abs() < 1e-7);
        assert!((decoded24.samples[1] - 0.0).abs() < 1e-7);
        assert!((decoded24.samples[2] - (8_388_607.0 / 8_388_608.0)).abs() < 1e-7);
    }

    #[test]
    fn four_xa_attaches_segments_by_published_track_number_and_rejects_undeclared_tracks() {
        // Stream 1 (mono 8000 Hz ADPCM) is declared BEFORE stream 0 (stereo
        // 16000 Hz ADPCM) so positional attachment would swap their segments.
        let mut mono_seg = Vec::new();
        mono_seg.extend_from_slice(&500i16.to_le_bytes());
        mono_seg.extend_from_slice(&10u16.to_le_bytes());
        mono_seg.extend_from_slice(&[0x00, 0x00]);

        let mut stereo_seg = Vec::new();
        stereo_seg.extend_from_slice(&100i16.to_le_bytes());
        stereo_seg.extend_from_slice(&200i16.to_le_bytes());
        stereo_seg.extend_from_slice(&5u16.to_le_bytes());
        stereo_seg.extend_from_slice(&6u16.to_le_bytes());
        stereo_seg.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);

        let bytes = wrap_container(
            &[
                strk_chunk(1, 1, 1, 8000, 16),
                strk_chunk(0, 1, 2, 16000, 16),
            ],
            &[snd_chunk(0, &stereo_seg), snd_chunk(1, &mono_seg)],
        );
        let parsed = parse(&bytes).expect("parse out-of-order numbered streams");
        assert_eq!(parsed.tracks.len(), 2);
        // Tracks are ordered by published track ID (0 then 1).
        assert_eq!(parsed.tracks[0].id, 0);
        assert_eq!(parsed.tracks[0].channels, 2);
        assert_eq!(parsed.tracks[0].sample_rate, 16000);
        assert_eq!(parsed.tracks[1].id, 1);
        assert_eq!(parsed.tracks[1].channels, 1);
        assert_eq!(parsed.tracks[1].sample_rate, 8000);

        let d0 = decode(&bytes, &parsed, 0, 2, None).expect("decode track 0");
        assert_eq!((d0.channels, d0.sample_rate, d0.frames), (2, 16000, 4));
        let d1 = decode(&bytes, &parsed, 1, 2, None).expect("decode track 1");
        assert_eq!((d1.channels, d1.sample_rate, d1.frames), (1, 8000, 4));

        // A segment carrying a track ID no `strk` declared must be rejected.
        let orphan = wrap_container(
            &[strk_chunk(0, 1, 1, 8000, 16)],
            &[snd_chunk(5, &mono_seg)],
        );
        let err = parse(&orphan).expect_err("undeclared track segment must fail");
        assert!(err.contains("undeclared audio stream 5"), "{err}");

        // Duplicate `strk` track IDs must be rejected.
        let dup = wrap_container(
            &[
                strk_chunk(0, 1, 1, 8000, 16),
                strk_chunk(0, 1, 2, 16000, 16),
            ],
            &[snd_chunk(0, &mono_seg)],
        );
        let err = parse(&dup).expect_err("duplicate track ID must fail");
        assert!(err.contains("duplicate audio stream 0"), "{err}");
    }

    #[test]
    fn four_xa_rejects_invalid_channels_compression_and_bit_depths() {
        // Zero channels must be rejected, never silently clamped to 1 (F9).
        let zero_ch = wrap_container(&[strk_chunk(0, 1, 0, 8000, 16)], &[]);
        let err = parse(&zero_ch).expect_err("zero channels must fail");
        assert!(err.contains("0 channels"), "{err}");

        // Channels above MAX_CHANNELS (2) must be rejected (F5).
        let three_ch = wrap_container(&[strk_chunk(0, 1, 3, 8000, 16)], &[]);
        let err = parse(&three_ch).expect_err("three channels must fail");
        assert!(err.contains("3 channels, at most 2"), "{err}");

        // Unsupported compression selector must name the real cause (F1).
        let bad_codec = wrap_container(&[strk_chunk(0, 7, 1, 8000, 16)], &[]);
        let err = parse(&bad_codec).expect_err("unknown compression selector must fail");
        assert!(err.contains("unsupported compression format 7"), "{err}");

        // Unsupported PCM bit depth must be rejected cleanly.
        let bad_pcm_bits = wrap_container(&[strk_chunk(0, 0, 1, 8000, 32)], &[]);
        let err = parse(&bad_pcm_bits).expect_err("32-bit PCM must fail");
        assert!(err.contains("unsupported PCM bit depth 32"), "{err}");

        // Misaligned PCM segment must be rejected cleanly.
        let misaligned = wrap_container(
            &[strk_chunk(0, 0, 2, 22050, 16)],
            &[snd_chunk(0, &[0u8; 6])],
        );
        let parsed = parse(&misaligned).expect("parse misaligned PCM container");
        let err = decode(&misaligned, &parsed, 0, 1, None).expect_err("misaligned PCM must fail");
        assert!(err.contains("misaligned"), "{err}");
    }

    #[test]
    fn four_xa_rejects_foreign_truncated_and_header_only_containers() {
        let err = parse(b"RIFF....WAVE........").expect_err("wave form must be rejected");
        assert!(err.contains("RIFF 4XMV"), "{err}");
        let mut truncated = mono_container(&[0x00; 16]);
        truncated.truncate(truncated.len() - 4);
        let err = parse(&truncated).expect_err("a short segment must be reported");
        assert!(err.contains("truncated"), "{err}");
        let header_only = mono_container(&[]);
        let container = parse(&header_only).expect("parse");
        let err = decode(&header_only, &container, 0, 0, None).expect_err("decode must complain");
        assert!(err.contains("truncated"), "{err}");
    }

    #[test]
    fn four_xa_expands_nibbles_against_the_shared_step_and_index_tables() {
        // Nibble fifteen is the largest magnitude at step index zero: the
        // index table adds eight and the sign bit subtracts one step of seven.
        let mut loud = Predictor { sample: 0, step: 0 };
        assert_eq!(expand(&mut loud, 0x0f), -6);
        assert_eq!(loud.step, 8);
        // The same magnitude at step index eight moves sixteen and keeps sign.
        let mut signed = Predictor { sample: 0, step: 8 };
        assert_eq!(expand(&mut signed, 0x07), 15);
        assert_eq!(signed.step, 16);
        // A zero nibble never moves the predictor and walks the index down.
        let mut quiet = Predictor {
            sample: 1000,
            step: 0,
        };
        assert_eq!(expand(&mut quiet, 0x00), 1000);
        assert_eq!(quiet.step, 0);
    }

    #[test]
    fn four_xa_segment_headers_supply_predictor_and_step_per_channel() {
        // Predictor 1024 at step index twenty, then four all-zero bytes: each
        // nibble adds one positive step and walks the shared index down.
        let mut payload = Vec::new();
        payload.extend_from_slice(&1024i16.to_le_bytes());
        payload.extend_from_slice(&20u16.to_le_bytes());
        payload.extend_from_slice(&[0x00; 4]);
        let segment = Segment {
            start: 0,
            end: payload.len(),
        };
        let mut out = Vec::new();
        decode_adpcm_segment(&payload, &segment, 1, &mut out).expect("decode");
        let recovered: Vec<i16> = out.iter().map(|v| (v * 32768.0).round() as i16).collect();
        assert_eq!(
            recovered,
            vec![1027, 1029, 1031, 1033, 1035, 1036, 1037, 1038]
        );
    }

    #[test]
    fn four_xa_rejects_a_step_index_beyond_the_shared_table() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&0i16.to_le_bytes());
        payload.extend_from_slice(&89u16.to_le_bytes());
        payload.extend_from_slice(&[0x00; 4]);
        let segment = Segment {
            start: 0,
            end: payload.len(),
        };
        let mut out = Vec::new();
        let err =
            decode_adpcm_segment(&payload, &segment, 1, &mut out).expect_err("step 89 must fail");
        assert!(err.contains("step index 89"), "{err}");
    }

    #[test]
    fn four_xa_decodes_segments_independently_and_interleaves_channels() {
        // Two channels. Channel zero starts at the negative rail with the
        // largest step index, channel one at zero, so state shared between
        // channels would show up immediately.
        let mut payload = Vec::new();
        payload.extend_from_slice(&(-32768i16).to_le_bytes());
        payload.extend_from_slice(&0i16.to_le_bytes());
        payload.extend_from_slice(&88u16.to_le_bytes());
        payload.extend_from_slice(&0u16.to_le_bytes());
        payload.extend_from_slice(&[0x00, 0x00, 0x0f, 0xf0]);
        let bytes = container(&payload, 2);
        let container = parse(&bytes).expect("parse");
        let decoded = decode(&bytes, &container, 0, 2, None).expect("decode");
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.sample_rate, 8000);
        assert_eq!(decoded.bit_depth, 16);
        // Two bytes per channel carry four frames, interleaved across channels.
        assert_eq!(decoded.frames, 4);
        assert_eq!(decoded.samples.len(), 8);
        // Channel one decodes from a predictor that started at zero.
        let second = [-6.0f32, -5.0, -5.0, -17.0];
        for (index, want) in second.iter().enumerate() {
            let got = decoded.samples[index * 2 + 1];
            assert!(
                (got - want / 32768.0).abs() < 1e-6,
                "channel one frame {index}"
            );
        }
        // Channel zero climbs out of the negative rail one step at a time.
        let first = decoded.samples[0] * 32768.0;
        assert!(
            first > -32768.0 && first < 0.0,
            "channel zero first sample {first}"
        );
        assert!(
            decoded.samples[2] * 32768.0 > first,
            "channel zero must rise"
        );
    }

    #[test]
    fn four_xa_reports_missing_streams_and_cancellation() {
        let bytes = mono_container(&[0x00; 16]);
        let container = parse(&bytes).expect("parse");
        let err = decode(&bytes, &container, 4, 0, None).expect_err("stream four must be absent");
        assert!(err.contains("No audio stream 4"), "{err}");
        let stop = AtomicBool::new(true);
        let err = decode(&bytes, &container, 0, 0, Some(&stop)).expect_err("cancelled");
        assert_eq!(err, "cancelled");
    }

    #[test]
    fn four_xa_segment_frame_counts_track_encoding_and_channel_count() {
        assert_eq!(segment_frames(320, Encoding::Adpcm, 1, 16), 632);
        assert_eq!(segment_frames(320, Encoding::Adpcm, 2, 16), 312);
        assert_eq!(segment_frames(4, Encoding::Adpcm, 1, 16), 0);
        assert_eq!(segment_frames(2, Encoding::Adpcm, 1, 16), 0);
        assert_eq!(segment_frames(5880, Encoding::Pcm, 2, 16), 1470);
        assert_eq!(segment_frames(5880, Encoding::Pcm, 2, 8), 2940);
        assert_eq!(segment_frames(600, Encoding::Pcm, 2, 24), 100);
    }

    /// A container nested the way a packed movie nests it: the stream header
    /// under `HEAD`/`TRK_` and one segment per `MOVI`/`FRAM` list.
    fn nested_container(segments: &[&[u8]]) -> Vec<u8> {
        fn list(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
            let mut out = b"LIST".to_vec();
            out.extend_from_slice(&(4 + body.len() as u32).to_le_bytes());
            out.extend_from_slice(kind);
            out.extend_from_slice(body);
            out
        }
        let mut frames = Vec::new();
        for body in segments {
            frames.extend(list(b"FRAM", &snd_chunk(0, body)));
        }
        let header = strk_chunk(0, 2, 1, 8000, 16);
        let mut body = list(b"HEAD", &list(b"TRK_", &header));
        body.extend(list(b"MOVI", &frames));
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(4 + body.len() as u32).to_le_bytes());
        out.extend_from_slice(&FORM_TYPE);
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn four_xa_restores_file_order_across_nested_frame_lists() {
        // The first segment climbs from 1000 and the second falls from 2000,
        // so a segment list left in descent order would play back reversed.
        let mut first = Vec::new();
        first.extend_from_slice(&1000i16.to_le_bytes());
        first.extend_from_slice(&20u16.to_le_bytes());
        first.extend_from_slice(&[0x00; 4]);
        let mut second = Vec::new();
        second.extend_from_slice(&2000i16.to_le_bytes());
        second.extend_from_slice(&20u16.to_le_bytes());
        second.extend_from_slice(&[0xff; 4]);
        let bytes = nested_container(&[&first, &second]);
        let container = parse(&bytes).expect("parse");
        assert_eq!(container.tracks.len(), 1);
        let track = &container.tracks[0];
        assert_eq!(track.sample_rate, 8000);
        assert_eq!(track.segments.len(), 2);
        assert!(
            track.segments[0].start < track.segments[1].start,
            "segments must stay in file order"
        );
        let decoded = decode(&bytes, &container, 0, 4, None).expect("decode");
        assert_eq!(decoded.frames, 16);
        assert_eq!(decoded.samples[0] * 32768.0, 1003.0);
        assert_eq!(decoded.samples[8] * 32768.0, 1954.0);
    }
}
