// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Import of 4X Technologies 4XA and 4XM audio: a walk of the RIFF "4XMV"
//! container plus the four-bit adaptive differential pulse-code modulation
//! decoder those files carry.
//!
//! Every encoded segment holds its own predictor and step index, so segments
//! decode independently and can be spread across cores.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::media_pipeline::{active_topology, compute};

pub type R<T> = Result<T, String>;

/// Form type every `.4xa` and `.4xm` file carries after the RIFF header.
pub const FORM_TYPE: [u8; 4] = *b"4XMV";

/// File extensions this importer claims.
pub const EXTENSIONS: [&str; 2] = ["4xa", "4xm"];

/// Largest channel count the container's stream header can describe.
pub const MAX_CHANNELS: usize = 16;

/// Highest step index the shared step table describes.
const MAX_STEP_INDEX: usize = 88;

/// Whether `prefix` opens a 4X movie container.
pub fn opens(prefix: &[u8]) -> bool {
    prefix.len() >= 12 && &prefix[..4] == b"RIFF" && &prefix[8..12] == &FORM_TYPE
}

/// Step sizes indexed by the adaptive step index of one channel.
const STEP_TABLE: [i32; MAX_STEP_INDEX + 1] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408,
    449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630,
    9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];

/// Step index movement carried by each nibble value.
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

/// One encoded audio segment: the bytes of a `snd_` chunk past its own header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// First byte past the segment header.
    pub start: usize,
    /// One past the last byte of the segment.
    pub end: usize,
}

/// One audio stream declared by a `strk` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Track {
    /// Position of this stream among the container's audio streams.
    pub index: usize,
    pub channels: usize,
    pub sample_rate: u32,
    pub bit_depth: u16,
    /// Handler code recorded by the packing application.
    pub handler: u32,
    /// Frame count the stream header claims.
    pub declared_frames: u32,
    /// Encoded segments belonging to this stream, in file order.
    pub segments: Vec<Segment>,
}

impl Track {
    /// Frames the declared segments actually carry.
    pub fn frames(&self) -> usize {
        self.segments
            .iter()
            .map(|segment| segment_frames(segment.end - segment.start, self.channels))
            .sum()
    }
}

/// A parsed 4X movie container: its audio streams and where their data lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Container {
    pub tracks: Vec<Track>,
}

impl Container {
    /// Audio streams carrying at least one segment.
    pub fn populated(&self) -> impl Iterator<Item = &Track> {
        self.tracks.iter().filter(|track| !track.segments.is_empty())
    }
}

/// Frames one segment of `channels` channels decodes to: every byte past the
/// header carries two nibbles, and the channels share the segment evenly.
fn segment_frames(body: usize, channels: usize) -> usize {
    body.saturating_sub(4 * channels) * 2 / channels
}

/// One chunk located inside the container.
struct Chunk {
    id: [u8; 4],
    /// First byte past the chunk header.
    body: usize,
    /// One past the last byte of the chunk body that is actually present.
    end: usize,
    /// Whether the declared body size runs past the bytes on hand.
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

/// Walk the container, collecting every audio stream and its segments.
pub fn parse(bytes: &[u8]) -> R<Container> {
    if !opens(bytes) {
        return Err("Not a 4X movie container: missing RIFF 4XMV header".into());
    }
    let mut streams: Vec<(usize, u32, u32, u32, u32, u32)> = Vec::new();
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
                    if chunk.end - chunk.body < 40 {
                        return Err(format!(
                            "Sound stream header at byte {} is truncated: {} bytes, 40 needed",
                            chunk.body,
                            chunk.end - chunk.body
                        ));
                    }
                    // The stream reference the header opens with is implied by
                    // the order the streams are stored in, so only the words
                    // that describe the stream are kept.
                    streams.push((
                        chunk.body,
                        read_u32(bytes, chunk.body + 4),
                        read_u32(bytes, chunk.body + 16),
                        read_u32(bytes, chunk.body + 28),
                        read_u32(bytes, chunk.body + 32),
                        read_u32(bytes, chunk.body + 36),
                    ));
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
                    segments.push((read_u32(bytes, chunk.body), chunk.body + 8, chunk.end));
                }
                _ => {}
            }
        }
    }
    if streams.is_empty() {
        return Err("4X movie container declares no audio stream".into());
    }
    // The descent visits the innermost list of a branch before its siblings,
    // so both collections are put back into the order the container stores
    // them; a reversed segment list would play the movie backwards.
    streams.sort_unstable_by_key(|stream| stream.0);
    segments.sort_unstable_by_key(|segment| segment.1);
    let mut tracks: Vec<Track> = streams
        .iter()
        .enumerate()
        .map(|(index, stream)| Track {
            index,
            channels: 0,
            sample_rate: 0,
            bit_depth: 0,
            handler: stream.1,
            declared_frames: stream.2,
            segments: Vec::new(),
        })
        .collect();
    for (reference, start, end) in &segments {
        let owner = if tracks.len() == 1 {
            0
        } else {
            (*reference as usize).min(tracks.len() - 1)
        };
        tracks[owner].segments.push(Segment {
            start: *start,
            end: *end,
        });
    }
    for (track, stream) in tracks.iter_mut().zip(streams.iter()) {
        track.channels = stream.3.max(1) as usize;
        track.sample_rate = stream.4;
        track.bit_depth = stream.5 as u16;
        if track.channels > MAX_CHANNELS {
            return Err(format!(
                "Audio stream {} declares {} channels, at most {MAX_CHANNELS} are supported",
                track.index, track.channels
            ));
        }
        if track.sample_rate == 0 {
            return Err(format!(
                "Audio stream {} declares a sample rate of zero",
                track.index
            ));
        }
    }
    Ok(Container { tracks })
}

/// Predictor and adaptive step index carried by one encoded channel.
#[derive(Debug, Clone, Copy)]
struct Predictor {
    sample: i32,
    step: usize,
}

/// Advance one channel by a single nibble and return the decoded sample.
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

/// Decode one encoded segment into interleaved samples.
fn decode_segment(bytes: &[u8], segment: &Segment, channels: usize, out: &mut Vec<i16>) -> R<()> {
    let body = segment.end - segment.start;
    let header = 4 * channels;
    if body < header {
        return Err(format!(
            "Sound segment at byte {} is truncated: {} bytes, {header} needed for the header",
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
        // Every predictor comes first, then every step index, so the step of
        // one channel sits behind the whole predictor run.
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
    let base = out.len();
    out.reserve(base + frames * channels);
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
            out.push(planes[channel][frame]);
        }
    }
    Ok(())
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
    /// Cores that took part in the decode.
    pub participants: usize,
    /// Decode wall time in microseconds.
    pub elapsed_us: u64,
}

/// Decode one stream of a parsed container.
///
/// `workers` zero asks the shared scheduler for its full allocation; a
/// non-zero value is honoured even when it exceeds the detected core count.
pub fn decode(
    bytes: &[u8],
    container: &Container,
    index: usize,
    workers: usize,
    stop: Option<&AtomicBool>,
) -> R<Decoded> {
    let track = container
        .tracks
        .get(index)
        .ok_or_else(|| format!("No audio stream {index} in this container"))?;
    if track.segments.is_empty() {
        return Err(format!("Audio stream {index} carries no segments"));
    }
    if stop.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err("cancelled".into());
    }
    let segments: Vec<Segment> = track.segments.clone();
    let start = std::time::Instant::now();
    let topology = active_topology(crate::overrides::accelerators_enabled());
    let (parts, receipt) = compute::parallel_map_scheduled(
        &topology,
        "four_xa_audio_import",
        workers,
        &segments,
        |segment| {
            let mut out = Vec::with_capacity(
                segment_frames(segment.end - segment.start, track.channels) * track.channels,
            );
            decode_segment(bytes, segment, track.channels, &mut out).map(|_| out)
        },
    );
    let mut samples: Vec<i16> = Vec::new();
    for part in parts {
        let part = part?;
        samples.reserve(part.len());
        samples.extend_from_slice(&part);
    }
    let elapsed_us = start.elapsed().as_micros().min(u64::MAX as u128) as u64;
    if stop.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err("cancelled".into());
    }
    let frames = samples.len() / track.channels.max(1);
    let samples = samples
        .iter()
        .map(|sample| *sample as f32 / 32768.0)
        .collect::<Vec<f32>>();
    Ok(Decoded {
        samples,
        frames,
        channels: track.channels,
        sample_rate: track.sample_rate,
        bit_depth: track.bit_depth,
        participants: receipt.threads,
        elapsed_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A container holding one stream and one segment. The stream header
    /// declares `channels`, so the payload must carry that many predictor and
    /// step pairs ahead of the nibble data.
    fn container(payload: &[u8], channels: u32) -> Vec<u8> {
        const LIST_CHUNK: u32 = 8 + 4 + 8 + 40;
        let segment_chunk: u32 = 8 + 8 + payload.len() as u32;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        // The RIFF size counts the form type plus every chunk that follows.
        out.extend_from_slice(&(4 + LIST_CHUNK + segment_chunk).to_le_bytes());
        out.extend_from_slice(&FORM_TYPE);
        out.extend_from_slice(b"LIST");
        // The list size counts the form type plus the whole stream header.
        out.extend_from_slice(&52u32.to_le_bytes());
        out.extend_from_slice(b"HEAD");
        out.extend_from_slice(b"strk");
        out.extend_from_slice(&40u32.to_le_bytes());
        for word in [0u32, 2, 0, 0, 1, 0, 1, channels, 8000, 16] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(b"snd_");
        out.extend_from_slice(&(8 + payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    /// A container holding one mono stream and one segment.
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
        assert_eq!(container.tracks[0].channels, 1);
        assert_eq!(container.tracks[0].sample_rate, 8000);
        assert_eq!(container.tracks[0].bit_depth, 16);
        // The handler and the declared frame count sit behind the stream
        // reference, so each must be read from its own word of the header.
        assert_eq!(container.tracks[0].handler, 2);
        assert_eq!(container.tracks[0].declared_frames, 1);
        assert_eq!(container.tracks[0].segments.len(), 1);
        assert_eq!(container.tracks[0].frames(), 24);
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
        decode_segment(&payload, &segment, 1, &mut out).expect("decode");
        assert_eq!(out, vec![1027, 1029, 1031, 1033, 1035, 1036, 1037, 1038]);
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
        let err = decode_segment(&payload, &segment, 1, &mut out).expect_err("step 89 must fail");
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
    fn four_xa_segment_frame_counts_track_the_channel_count() {
        assert_eq!(segment_frames(320, 1), 632);
        assert_eq!(segment_frames(320, 2), 312);
        assert_eq!(segment_frames(4, 1), 0);
        assert_eq!(segment_frames(2, 1), 0);
    }

    /// A container nested the way a packed movie nests it: the stream header
    /// under `HEAD`/`TRK_` and one segment per `MOVI`/`FRAM` list.
    fn nested_container(segments: &[&[u8]]) -> Vec<u8> {
        fn list(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
            let mut out = b"LIST".to_vec();
            // The declared size covers the list type and the body, not the
            // chunk header, or the scanner reads past the next chunk.
            out.extend_from_slice(&(4 + body.len() as u32).to_le_bytes());
            out.extend_from_slice(kind);
            out.extend_from_slice(body);
            out
        }
        let mut frames = Vec::new();
        for body in segments {
            let mut segment = b"snd_".to_vec();
            segment.extend_from_slice(&(8 + body.len() as u32).to_le_bytes());
            segment.extend_from_slice(&0u32.to_le_bytes());
            segment.extend_from_slice(&0u32.to_le_bytes());
            segment.extend_from_slice(body);
            frames.extend(list(b"FRAM", &segment));
        }
        let mut header = b"strk".to_vec();
        header.extend_from_slice(&40u32.to_le_bytes());
        for word in [0u32, 2, 0, 0, 0, 0, 0, 1, 8000, 16] {
            header.extend_from_slice(&word.to_le_bytes());
        }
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