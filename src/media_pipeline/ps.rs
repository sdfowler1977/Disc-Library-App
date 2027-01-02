//! MPEG-2 program stream demuxer for DVD and VOB sources.
//!
//! A program stream interleaves an MPEG-2 video elementary stream and one or
//! more audio elementary streams inside MPEG-2 pack and PES packets. The
//! demuxer routes complete PES payloads by stream identifier. Payload bytes
//! are never interpreted as program-stream packet boundaries.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

type R<T> = Result<T, String>;

/// What the demuxer found in a program stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PsStreamInfo {
    /// True when an MPEG-2 video elementary stream is present.
    pub has_video: bool,
    /// True when an AC-3 elementary stream is present.
    pub has_ac3: bool,
    /// True when an MPEG-1/2 Audio Layer I/II elementary stream is present.
    pub has_mp2: bool,
    /// Picture size in pixels, when the video sequence header was seen.
    pub width: u32,
    pub height: u32,
    /// Pixel aspect ratio numerator and denominator from the sequence header.
    pub par: (u32, u32),
    /// Frame rate numerator and denominator.
    pub fps: (u32, u32),
    /// Detected audio sample rate in hertz.
    pub sample_rate: u32,
    /// Detected audio channel count.
    pub channels: u16,
}

/// Which elementary stream a chunk of bytes belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EsKind {
    Video,
    Audio,
}

/// One elementary-stream chunk pulled out of the program stream.
#[derive(Debug, Clone)]
pub struct EsChunk {
    pub kind: EsKind,
    pub data: Vec<u8>,
    pub stream_id: u8,
    pub substream_id: Option<u8>,
    /// Presentation time in 90 kHz clock ticks, when supplied by this PES.
    pub pts: Option<u64>,
    /// Decode time in 90 kHz clock ticks, when supplied by this PES.
    pub dts: Option<u64>,
}

enum AudioSync {
    Searching,
    Prefix,
    Aligned,
}

/// Reads video and one audio elementary stream. The first audio ID wins
/// unless the caller explicitly selects a track with only_audio.
pub struct PsDemuxer {
    reader: BufReader<File>,
    file_offset: u64,
    eof: bool,
    saw_video: bool,
    saw_ac3: bool,
    saw_mp2: bool,
    width: u32,
    height: u32,
    par: (u32, u32),
    fps: (u32, u32),
    sample_rate: u32,
    channels: u16,
    audio_filter: Option<u8>,
    all_audio: bool,
    ac3_sync: AudioSync,
    probe_audio: Vec<u8>,
    sequence_tail: Vec<u8>,
    last_clock: Option<u64>,
    elapsed_clock: u64,
    discard_before: u64,
    probing: bool,
}

/// Maximum source prefix inspected for stream metadata.
const PROBE_LIMIT: u64 = 4 << 20;

impl PsDemuxer {
    /// Open a program stream from its beginning.
    pub fn open(path: &Path) -> R<Self> {
        Self::open_at(path, 0)
    }

    /// Open near a byte offset, resynchronizing at a DVD sector pack when present.
    pub fn open_at(path: &Path, offset: u64) -> R<Self> {
        use std::io::{Seek, SeekFrom};
        let mut file = File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
        let mut start = offset;
        if offset > 0 {
            let sector = offset / 2048 * 2048;
            file.seek(SeekFrom::Start(sector))
                .map_err(|e| format!("Cannot seek in the source: {e}"))?;
            let mut prefix = [0u8; 4];
            if file.read_exact(&mut prefix).is_ok() && prefix == [0, 0, 1, 0xBA] {
                start = sector;
            }
            file.seek(SeekFrom::Start(start))
                .map_err(|e| format!("Cannot seek in the source: {e}"))?;
        }
        Ok(Self {
            reader: BufReader::with_capacity(1 << 20, file),
            file_offset: start,
            eof: false,
            saw_video: false,
            saw_ac3: false,
            saw_mp2: false,
            width: 0,
            height: 0,
            par: (1, 1),
            fps: (25, 1),
            sample_rate: 48_000,
            channels: 0,
            audio_filter: None,
            all_audio: false,
            ac3_sync: AudioSync::Searching,
            probe_audio: Vec::new(),
            sequence_tail: Vec::new(),
            last_clock: None,
            elapsed_clock: 0,
            discard_before: offset,
            probing: false,
        })
    }

    /// Select an MPEG audio packet ID or DVD private substream ID.
    /// Video packets continue to be returned.
    pub fn only_audio(mut self, stream_id: u8) -> Self {
        self.audio_filter = Some(stream_id);
        self.ac3_sync = AudioSync::Searching;
        self.probe_audio.clear();
        self
    }

    /// Return every audio stream with its stream identifier intact.
    pub fn all_audio(mut self) -> Self {
        self.all_audio = true;
        self
    }

    pub fn probe(path: &Path) -> R<PsStreamInfo> {
        let mut demuxer = Self::open(path)?;
        demuxer.probing = true;
        while demuxer.file_offset < PROBE_LIMIT && demuxer.next_chunk()?.is_some() {}
        Ok(PsStreamInfo {
            has_video: demuxer.saw_video,
            has_ac3: demuxer.saw_ac3,
            has_mp2: demuxer.saw_mp2,
            width: demuxer.width,
            height: demuxer.height,
            par: demuxer.par,
            fps: demuxer.fps,
            sample_rate: demuxer.sample_rate,
            channels: demuxer.channels,
        })
    }

    /// Probe only one audio stream, so its sample rate and channel count are
    /// reported even when other soundtracks appear earlier in the program.
    pub fn probe_audio(path: &Path, stream_id: u8) -> R<PsStreamInfo> {
        let mut demuxer = Self::open(path)?.only_audio(stream_id);
        demuxer.probing = true;
        while demuxer.file_offset < PROBE_LIMIT && demuxer.next_chunk()?.is_some() {
            if demuxer.saw_ac3 || demuxer.saw_mp2 {
                break;
            }
        }
        Ok(PsStreamInfo {
            has_video: demuxer.saw_video,
            has_ac3: demuxer.saw_ac3,
            has_mp2: demuxer.saw_mp2,
            width: demuxer.width,
            height: demuxer.height,
            par: demuxer.par,
            fps: demuxer.fps,
            sample_rate: demuxer.sample_rate,
            channels: demuxer.channels,
        })
    }
    pub fn bytes_read(&self) -> u64 {
        self.file_offset
    }

    fn record_clock(&mut self, clock: u64) {
        if let Some(previous) = self.last_clock {
            let modulus = (1u64 << 33) * 300;
            let delta = if clock >= previous {
                clock - previous
            } else if previous - clock > modulus / 2 {
                modulus - previous + clock
            } else {
                0
            };
            self.elapsed_clock = self.elapsed_clock.saturating_add(delta);
        }
        self.last_clock = Some(clock);
    }

    fn read_exact(&mut self, data: &mut [u8]) -> R<()> {
        self.reader
            .read_exact(data)
            .map_err(|e| format!("Truncated program stream at byte {}: {e}", self.file_offset))?;
        self.file_offset += data.len() as u64;
        Ok(())
    }

    fn prefix(&mut self) -> R<Option<u8>> {
        if self.eof {
            return Ok(None);
        }
        // Offset reads may begin inside a packet. Limit resynchronization and
        // never use a payload signature after a valid packet length is known.
        let mut window = [0u8; 4];
        let mut filled = 0usize;
        let mut searched = 0usize;
        loop {
            let mut byte = [0u8; 1];
            match self.reader.read(&mut byte) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(None);
                }
                Ok(_) => {
                    self.file_offset += 1;
                }
                Err(e) => return Err(format!("Cannot read the source: {e}")),
            }
            if filled < 4 {
                window[filled] = byte[0];
                filled += 1;
            } else {
                window.copy_within(1..4, 0);
                window[3] = byte[0];
            }
            if filled == 4 && window[..3] == [0, 0, 1] {
                let id = window[3];
                if matches!(id, 0xB9..=0xBF | 0xC0..=0xEF | 0xF0..=0xFF) {
                    return Ok(Some(id));
                }
            }
            searched += 1;
            if searched > (1 << 20) {
                return Err(format!(
                    "Program stream sync not found near byte {}",
                    self.file_offset
                ));
            }
        }
    }

    fn packet(&mut self) -> R<Option<EsChunk>> {
        loop {
            if self.probing && self.file_offset >= PROBE_LIMIT {
                return Ok(None);
            }
            let Some(id) = self.prefix()? else {
                return Ok(None);
            };
            let packet_start = self.file_offset - 4;
            if id == 0xB9 {
                self.eof = true;
                return Ok(None);
            }
            if id == 0xBA {
                let mut first = [0u8; 1];
                self.read_exact(&mut first)?;
                if first[0] & 0xC0 == 0x40 {
                    let mut head = [0u8; 10];
                    head[0] = first[0];
                    self.read_exact(&mut head[1..])?;
                    let mut clock = pack_clock(&head);
                    if clock.is_none()
                        && head[8] & 3 != 3
                        && (head[7] >> 4) & 3 >= 2
                        && head[9] & 0x10 != 0
                        && head[9] & 7 == 0
                    {
                        // A legacy mux places six clock bytes in an unframed
                        // gap. Accept only when a packet prefix follows it.
                        let peek = self
                            .reader
                            .fill_buf()
                            .map_err(|e| format!("Cannot read the source: {e}"))?;
                        if peek.len() >= 10 && peek[..3] != [0, 0, 1] && peek[6..9] == [0, 0, 1] {
                            let extra = &peek[..6];
                            clock = Some(
                                (u64::from(extra[0]) << 25)
                                    | (u64::from(extra[1]) << 15)
                                    | (u64::from(extra[2] >> 1) << 8)
                                    | u64::from(extra[3]),
                            );
                        }
                    }
                    if let Some(clock) = clock {
                        self.record_clock(clock);
                    }
                    let mut stuffing = [0u8; 7];
                    self.read_exact(&mut stuffing[..(head[9] & 7) as usize])?;
                } else if first[0] & 0xF0 == 0x20 {
                    let mut rest = [0u8; 7];
                    self.read_exact(&mut rest)?;
                    let mut head = [0u8; 8];
                    head[0] = first[0];
                    head[1..].copy_from_slice(&rest);
                    if let Some(clock) = pack_clock(&head) {
                        self.record_clock(clock);
                    }
                } else {
                    return Err(format!(
                        "Invalid pack header near byte {}",
                        self.file_offset - 1
                    ));
                }
                continue;
            }
            let mut length = [0u8; 2];
            self.read_exact(&mut length)?;
            let length = u16::from_be_bytes(length) as usize;
            if length == 0 && !matches!(id, 0xBB | 0xBC | 0xBE | 0xBF | 0xF0..=0xFF) {
                return Err(format!(
                    "Unbounded PES packet at byte {}",
                    self.file_offset - 6
                ));
            }
            let mut packet = vec![0u8; length];
            self.read_exact(&mut packet)?;
            if matches!(id, 0xBB | 0xBC | 0xBE | 0xBF | 0xF0..=0xFF) {
                continue;
            }
            let (start, pts, dts) = pes_header(&packet)?;
            let payload = &packet[start..];
            let (kind, substream, skip) = match id {
                0xE0..=0xEF => (EsKind::Video, None, 0),
                0xC0..=0xDF => (EsKind::Audio, None, 0),
                0xBD => {
                    let Some(&sub) = payload.first() else {
                        continue;
                    };
                    if !matches!(sub, 0x80..=0x8F | 0xA0..=0xA7) {
                        continue;
                    }
                    if self.audio_filter.is_some_and(|wanted| wanted != sub) {
                        continue;
                    }
                    let skip = if (0xA0..=0xA7).contains(&sub) { 7 } else { 4 };
                    if payload.len() < skip {
                        return Err(format!(
                            "Truncated DVD audio subheader at byte {}",
                            packet_start
                        ));
                    }
                    (EsKind::Audio, Some(sub), skip)
                }
                _ => continue,
            };
            let audio_id = substream.unwrap_or(id);
            if kind == EsKind::Audio && self.audio_filter.is_some_and(|wanted| wanted != audio_id) {
                continue;
            }
            if packet_start < self.discard_before {
                continue;
            }
            let mut data = payload[skip..].to_vec();
            if data.is_empty() {
                continue;
            }
            if kind == EsKind::Audio && !self.all_audio {
                self.audio_filter.get_or_insert(audio_id);
            }
            if !self.all_audio && matches!(substream, Some(0x80..=0x87))
                && !matches!(self.ac3_sync, AudioSync::Aligned)
            {
                // Only the initial PES needs alignment. Once started, preserve
                // every continuation byte, even before later access units.
                if matches!(self.ac3_sync, AudioSync::Prefix) && data[0] == 0x77 {
                    data.insert(0, 0x0b);
                } else {
                    self.ac3_sync = AudioSync::Searching;
                    let pointer = usize::from(u16::from_be_bytes([payload[2], payload[3]]));
                    // One-based from the end of the subheader. A zero pointer
                    // normally means continuation, but some muxes use zero
                    // for a syncword at the very start of the payload.
                    let offset = pointer.saturating_sub(1);
                    let Some(tail) = data.get(offset..) else {
                        continue;
                    };
                    let candidate = if pointer == 0 {
                        &tail[..tail.len().min(2)]
                    } else {
                        tail
                    };
                    let Some(index) = candidate.windows(2).position(|w| w == [0x0b, 0x77]) else {
                        if tail.ends_with(&[0x0b]) && (pointer != 0 || tail.len() == 1) {
                            self.ac3_sync = AudioSync::Prefix;
                        }
                        continue;
                    };
                    data.drain(..offset + index);
                }
                self.ac3_sync = AudioSync::Aligned;
            }
            if kind == EsKind::Video {
                self.saw_video = true;
                if self.probing && self.width == 0 {
                    let mut joined = self.sequence_tail.clone();
                    joined.extend_from_slice(&data);
                    if let Some(info) = super::mpeg2::find_sequence_header(&joined) {
                        self.width = info.width as u32;
                        self.height = info.height as u32;
                        self.par = info.pixel_aspect();
                        self.fps = (info.frame_rate_num, info.frame_rate_den);
                    }
                    self.sequence_tail = joined[joined.len().saturating_sub(256)..].to_vec();
                }
            } else if self.probing
                && (matches!(substream, Some(0x80..=0x87)) || (0xC0..=0xDF).contains(&id))
                && !self.saw_ac3
                && !self.saw_mp2
            {
                // Assemble across PES boundaries; report AC-3 only after a
                // complete, CRC-valid frame from the selected audio stream,
                // or MPEG Layer I/II after a validated syncframe.
                if self.probe_audio.len() < 8192 {
                    self.probe_audio.extend_from_slice(&data);
                }
                if let Some(info) = super::ac3::parse_frame_header(&self.probe_audio) {
                    if self.probe_audio.len() >= info.frame_bytes {
                        let frame = &self.probe_audio[..info.frame_bytes];
                        let (crc1, crc2) = super::ac3::frame_crc(frame);
                        if crc1 && crc2 {
                            self.saw_ac3 = true;
                            self.sample_rate = info.sample_rate;
                            self.channels = info.channels;
                        }
                    }
                } else if (0xC0..=0xDF).contains(&id) {
                    let split = super::mp2::split_syncframes(&self.probe_audio);
                    if let Some(first) = split.frames.first() {
                        if let Some(info) = super::mp2::parse_frame_header(first) {
                            self.saw_mp2 = true;
                            self.sample_rate = info.sample_rate;
                            self.channels = info.channels;
                        }
                    }
                }
            }
            return Ok(Some(EsChunk {
                kind,
                data,
                stream_id: id,
                substream_id: substream,
                pts,
                dts,
            }));
        }
    }

    /// Return the next complete elementary payload and its PES metadata.
    pub fn next_chunk(&mut self) -> R<Option<EsChunk>> {
        self.packet()
    }
}

fn timestamp(data: &[u8], marker: u8) -> Option<u64> {
    if data.len() < 5
        || data[0] >> 4 != marker
        || data[0] & 1 == 0
        || data[2] & 1 == 0
        || data[4] & 1 == 0
    {
        return None;
    }
    Some(
        (u64::from((data[0] >> 1) & 7) << 30)
            | (u64::from(u16::from_be_bytes([data[1], data[2]]) >> 1) << 15)
            | u64::from(u16::from_be_bytes([data[3], data[4]]) >> 1),
    )
}

fn pes_header(packet: &[u8]) -> R<(usize, Option<u64>, Option<u64>)> {
    if packet.is_empty() {
        return Err("Empty PES packet".into());
    }
    if packet[0] & 0xC0 == 0x80 {
        if packet.len() < 3 {
            return Err("Truncated MPEG-2 PES header".into());
        }
        if packet[0] & 0x30 != 0 {
            return Err("Scrambled PES packet cannot be demultiplexed".into());
        }
        let end = 3 + packet[2] as usize;
        if end > packet.len() {
            return Err("PES header exceeds packet length".into());
        }
        let flags = (packet[1] >> 6) & 3;
        let header = &packet[..end];
        if flags == 1 {
            return Err("Invalid PES timestamp flags".into());
        }
        if flags == 2 && packet[2] == 0 {
            // Some existing sources set PTS-only but omit the optional field.
            // Its payload is never interpreted as a timestamp.
            return Ok((end, None, None));
        }
        let pts = match flags {
            2 | 3 => timestamp(
                header.get(3..8).unwrap_or(&[]),
                if flags == 2 { 2 } else { 3 },
            ),
            _ => None,
        };
        let dts = if flags == 3 {
            timestamp(header.get(8..13).unwrap_or(&[]), 1)
        } else {
            None
        };
        if (flags == 2 || flags == 3) && pts.is_none() || flags == 3 && dts.is_none() {
            return Err("Invalid or truncated PES timestamp".into());
        }
        Ok((end, pts, dts))
    } else {
        let mut i = 0;
        while i < packet.len() && packet[i] == 0xFF {
            i += 1;
        }
        if i + 2 <= packet.len() && packet[i] & 0xC0 == 0x40 {
            i += 2;
        }
        let Some(&tag) = packet.get(i) else {
            return Err("Truncated MPEG-1 PES header".into());
        };
        match tag >> 4 {
            2 => {
                let pts = timestamp(&packet[i..], 2).ok_or("Invalid MPEG-1 PTS")?;
                Ok((i + 5, Some(pts), None))
            }
            3 => {
                let pts = timestamp(&packet[i..], 3).ok_or("Invalid MPEG-1 PTS")?;
                let dts =
                    timestamp(packet.get(i + 5..).unwrap_or(&[]), 1).ok_or("Invalid MPEG-1 DTS")?;
                Ok((i + 10, Some(pts), Some(dts)))
            }
            _ if tag == 0x0F => Ok((i + 1, None, None)),
            _ => Err("Invalid MPEG-1 PES header".into()),
        }
    }
}

/// Read the audio elementary stream of one track out of a program stream.
///
/// The track is identified by its packet identifier, the way a disc index
/// names it. The bytes are the sound as it sits on the disc, so the track can
/// be carried into a delivery file without a second generation of loss.
pub fn extract_audio_stream(source: &Path, stream_id: u8) -> R<Vec<u8>> {
    let mut demuxer = PsDemuxer::open(source)?.only_audio(stream_id);
    let mut audio = Vec::new();
    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind == EsKind::Audio {
            audio.extend_from_slice(&chunk.data);
        }
    }
    if audio.is_empty() {
        return Err("The source has no audio track with that identifier".into());
    }
    Ok(audio)
}

/// Read the video elementary stream of a program stream into one buffer.
///
/// The reading starts at the given byte of the source, so a part of a film
/// can be looked at on its own. The bytes are the picture as it sits on the
/// disc, so the pictures can be measured or checked without a second
/// generation of loss.
pub fn extract_video_stream(source: &Path, offset: u64) -> R<Vec<u8>> {
    let mut demuxer = PsDemuxer::open_at(source, offset)?;
    let mut video = Vec::new();
    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind == EsKind::Video {
            video.extend_from_slice(&chunk.data);
        }
    }
    if video.is_empty() {
        return Err("The source has no picture stream".into());
    }
    Ok(video)
}

/// Copy the picture elementary stream of a program stream into a file.
///
/// The stream is written as it is read, so a long film does not have to be
/// held in memory to be taken out of its container.
pub fn write_video_stream(source: &Path, offset: u64, target: &Path) -> R<u64> {
    use std::io::Write;
    let mut demuxer = PsDemuxer::open_at(source, offset)?;
    let mut file = std::fs::File::create(target)
        .map_err(|e| format!("Cannot write the picture stream: {e}"))?;
    let mut total = 0u64;
    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind == EsKind::Video {
            file.write_all(&chunk.data)
                .map_err(|e| format!("Cannot write the picture stream: {e}"))?;
            total += chunk.data.len() as u64;
        }
    }
    if total == 0 {
        return Err("The source has no picture stream".into());
    }
    Ok(total)
}

/// Copy the sound elementary stream of a program stream into a file.
///
/// The stream is written as it is read, so a long film does not have to be
/// held in memory to be taken out of its container.
pub fn write_audio_stream(source: &Path, stream_id: u8, target: &Path) -> R<u64> {
    use std::io::Write;
    let mut demuxer = PsDemuxer::open(source)?.only_audio(stream_id);
    let mut file =
        std::fs::File::create(target).map_err(|e| format!("Cannot write the sound track: {e}"))?;
    let mut total = 0u64;
    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind == EsKind::Audio {
            file.write_all(&chunk.data)
                .map_err(|e| format!("Cannot write the sound track: {e}"))?;
            total += chunk.data.len() as u64;
        }
    }
    if total == 0 {
        return Err("The source has no audio track with that identifier".into());
    }
    Ok(total)
}

/// The digest of an audio stream, in the form a proof file carries.
pub fn audio_digest(audio: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("SHA256={:x}", Sha256::digest(audio))
}

const PTS_MOD_90K: i64 = 1i64 << 33;
const PTS_HALF_90K: i64 = 1i64 << 32;

/// Signed 33-bit 90 kHz PTS difference `a - b` handling wrap-around cleanly.
fn pts_diff_90k(a: u64, b: u64) -> i64 {
    let mut d = (a as i64) - (b as i64);
    if d > PTS_HALF_90K {
        d -= PTS_MOD_90K;
    } else if d < -PTS_HALF_90K {
        d += PTS_MOD_90K;
    }
    d
}

fn fields_to_90k(fields: u64, pal: bool) -> u64 {
    if pal {
        fields.saturating_mul(1800)
    } else {
        ((u128::from(fields) * 3003 + 1) / 2) as u64
    }
}

fn ac3_frames_to_90k(frames: u64, sample_rate: u32) -> i64 {
    let sr = u128::from(sample_rate.max(1));
    ((u128::from(frames) * 1536 * 90_000 + sr / 2) / sr) as i64
}

fn ac3_one_frame_90k(sample_rate: u32) -> i64 {
    ac3_frames_to_90k(1, sample_rate).max(1)
}

fn ticks_90k_to_ms_signed(ticks: i64) -> i64 {
    if ticks >= 0 {
        (ticks + 45) / 90
    } else {
        (ticks - 45) / 90
    }
}

/// Summary of 90 kHz MPEG-2 Program Stream A/V PTS alignment across all
/// continuous VOBID/cell segments in a DVD program stream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AvSyncReport {
    /// Number of continuous video PTS segments (VOBIDs) seen.
    pub video_segments: usize,
    /// Total video duration measured from MPEG-2 picture field headers (ms).
    pub video_duration_ms: u64,
    /// Total raw AC-3 audio duration before any sync repair (ms).
    pub raw_audio_ms: u64,
    /// Signed initial A/V offset at title start: `first_audio_pts - first_video_pts` (ms).
    /// Positive means audio starts after picture; negative means audio pre-roll.
    pub initial_offset_ms: i64,
    /// Silent AC-3 duration prepended for a positive initial A/V offset (ms).
    pub leading_padded_ms: u64,
    /// Leading audio pre-roll frames trimmed for a negative initial A/V offset (ms).
    pub leading_trimmed_ms: u64,
    /// Mid-movie silent AC-3 duration inserted across verified PTS / VOBID gaps (ms).
    pub mid_gaps_bridged_ms: u64,
    /// Number of distinct mid-movie gaps bridged.
    pub mid_gaps_count: usize,
    /// Overlapping duplicate AC-3 frames dropped at cell splices (ms).
    pub overlaps_dropped_ms: u64,
    /// Trailing silent AC-3 duration appended to match final video duration (ms).
    pub trailing_padded_ms: u64,
    /// Trailing quiet AC-3 frames trimmed beyond final video duration (ms).
    pub trailing_trimmed_ms: u64,
    /// Final synced AC-3 duration (ms).
    pub synced_audio_ms: u64,
    /// Sample rate (Hz) of the AC-3 stream.
    pub sample_rate: u32,
    /// True if any AC-3 frame was inserted, dropped, or trimmed relative to raw stream.
    pub modified: bool,
}

/// PTS-synchronized AC-3 elementary stream and alignment diagnostics.
#[derive(Debug, Clone)]
pub struct SyncedAc3 {
    pub bytes: Vec<u8>,
    pub report: AvSyncReport,
}

#[derive(Debug, Clone)]
struct VideoPtsSeg {
    v0_pts: u64,
    pts_samples: u32,
    max_pts: u64,
    start_fields: u64,
    end_fields: u64,
    start_pos: u64,
    end_pos: u64,
    cum_start_ticks: i64,
}

#[derive(Debug, Clone, Copy)]
struct AudioFrameMeta {
    offset: usize,
    len: u16,
    pts: Option<u64>,
    file_pos: u64,
    sample_rate: u32,
}

#[derive(Debug, Clone)]
struct AudioPtsSeg {
    first_idx: usize,
    end_idx: usize,
    start_pos: u64,
    end_pos: u64,
    a0_pts: Option<u64>,
    video_seg_idx: usize,
}

/// Extract an AC-3 elementary stream from an MPEG-2 Program Stream while
/// synchronizing it against the 90 kHz MPEG-2 video PTS and field timeline.
///
/// - Preserves every original disc AC-3 frame bit-for-bit when the stream is
///   already locked (`report.modified == false`).
/// - Automatically prepends matching silent AC-3 frames for positive initial
///   A/V PTS lead (`>= 1` AC-3 frame), trims negative audio pre-roll, bridges
///   verified mid-movie cell/VOBID silent audio gaps (`>= 48 ms`), and drops
///   duplicate cell-splice overlapping audio frames.
/// - Optionally aligns the trailing end against `target_video_ms` via
///   [`align_synced_ac3_tail`] when `align_trailing` is true.
pub fn extract_synced_ac3_stream(
    source: &Path,
    stream_id: u8,
    target_video_ms: Option<u64>,
    align_trailing: bool,
) -> R<SyncedAc3> {
    extract_synced_ac3_stream_opt(source, Some(stream_id), target_video_ms, align_trailing)
}

/// Same as [`extract_synced_ac3_stream`] but allows auto-selecting the first
/// AC-3 track when `stream_id` is `None`.
pub fn extract_synced_ac3_stream_opt(
    source: &Path,
    stream_id: Option<u8>,
    target_video_ms: Option<u64>,
    align_trailing: bool,
) -> R<SyncedAc3> {
    let mut demuxer = PsDemuxer::open(source)?;
    if let Some(id) = stream_id {
        demuxer = demuxer.only_audio(id);
    }
    let mut es_scanner = disc_library::media_pipeline::picture_clock::EsScanner::default();
    let mut seq_tail: Vec<u8> = Vec::new();
    let mut detected_pal: Option<bool> = None;
    let mut video_segs: Vec<VideoPtsSeg> = Vec::new();
    let mut raw_audio: Vec<u8> = Vec::new();
    let mut audio_metas: Vec<AudioFrameMeta> = Vec::new();
    let mut audio_pending: Vec<u8> = Vec::new();

    while let Some(chunk) = demuxer.next_chunk()? {
        let pos = demuxer.bytes_read();
        match chunk.kind {
            EsKind::Video => {
                if let Some(vpts) = chunk.pts {
                    let cur_fields = es_scanner.fields();
                    let start_new = match video_segs.last() {
                        None => true,
                        Some(last) => {
                            let diff = pts_diff_90k(vpts, last.max_pts);
                            diff < -27_000 || diff > 270_000
                        }
                    };
                    if start_new {
                        if let Some(prev) = video_segs.last_mut() {
                            prev.end_fields = cur_fields;
                            prev.end_pos = pos;
                        }
                        video_segs.push(VideoPtsSeg {
                            v0_pts: vpts,
                            pts_samples: 1,
                            max_pts: vpts,
                            start_fields: cur_fields,
                            end_fields: cur_fields,
                            start_pos: pos,
                            end_pos: pos,
                            cum_start_ticks: 0,
                        });
                    } else if let Some(last) = video_segs.last_mut() {
                        if last.pts_samples < 12 && pts_diff_90k(vpts, last.v0_pts) < 0 {
                            last.v0_pts = vpts;
                        }
                        last.pts_samples = last.pts_samples.saturating_add(1);
                        if pts_diff_90k(vpts, last.max_pts) > 0 {
                            last.max_pts = vpts;
                        }
                        last.end_pos = pos;
                    }
                }
                if detected_pal.is_none() {
                    seq_tail.extend_from_slice(&chunk.data);
                    for w in seq_tail.windows(8) {
                        if w[..4] == [0, 0, 1, 0xB3] {
                            let frc = w[7] & 0x0F;
                            if (1..=8).contains(&frc) {
                                detected_pal = Some(frc == 3 || frc == 6);
                                break;
                            }
                        }
                    }
                    if seq_tail.len() > 7 {
                        let keep = seq_tail.len() - 7;
                        seq_tail.drain(..keep);
                    }
                }
                es_scanner.push(&chunk.data);
                if let Some(last) = video_segs.last_mut() {
                    last.end_fields = es_scanner.fields();
                    last.end_pos = pos;
                }
            }
            EsKind::Audio => {
                let base_len = audio_pending.len();
                audio_pending.extend_from_slice(&chunk.data);
                let mut scan_pos = 0usize;
                let mut chunk_pts_used = false;
                while scan_pos + 7 <= audio_pending.len() {
                    if audio_pending[scan_pos] != 0x0B || audio_pending[scan_pos + 1] != 0x77 {
                        scan_pos += 1;
                        continue;
                    }
                    let Some(info) = super::ac3::parse_frame_header(&audio_pending[scan_pos..])
                    else {
                        scan_pos += 1;
                        continue;
                    };
                    if scan_pos + info.frame_bytes > audio_pending.len() {
                        break;
                    }
                    let frame_pts = if !chunk_pts_used && scan_pos >= base_len && chunk.pts.is_some()
                    {
                        chunk_pts_used = true;
                        chunk.pts
                    } else {
                        None
                    };
                    let offset = raw_audio.len();
                    raw_audio.extend_from_slice(&audio_pending[scan_pos..scan_pos + info.frame_bytes]);
                    audio_metas.push(AudioFrameMeta {
                        offset,
                        len: info.frame_bytes as u16,
                        pts: frame_pts,
                        file_pos: pos,
                        sample_rate: info.sample_rate,
                    });
                    scan_pos += info.frame_bytes;
                }
                if scan_pos > 0 {
                    audio_pending.drain(..scan_pos);
                }
            }
        }
    }

    let timeline = es_scanner.finish();
    if audio_metas.is_empty() {
        return Err("The source has no audio track with that identifier".into());
    }

    let pal = detected_pal.unwrap_or(false);
    for seg in &mut video_segs {
        seg.cum_start_ticks = fields_to_90k(seg.start_fields, pal) as i64;
    }
    let measured_video_ms = (fields_to_90k(timeline.fields, pal) + 45) / 90;
    let sr = audio_metas[0].sample_rate.max(1);
    let frame_ticks = ac3_one_frame_90k(sr);
    let raw_audio_ms = (ac3_frames_to_90k(audio_metas.len() as u64, sr) + 45) / 90;
    let raw_audio_ms = raw_audio_ms.max(0) as u64;

    let has_audio_pts = audio_metas.iter().any(|m| m.pts.is_some());
    if video_segs.is_empty() || !has_audio_pts {
        let mut synced = SyncedAc3 {
            bytes: raw_audio,
            report: AvSyncReport {
                video_segments: video_segs.len(),
                video_duration_ms: measured_video_ms,
                raw_audio_ms,
                synced_audio_ms: raw_audio_ms,
                sample_rate: sr,
                ..AvSyncReport::default()
            },
        };
        if align_trailing {
            if let Some(v_ms) = target_video_ms {
                align_synced_ac3_tail(&mut synced, v_ms);
            }
        }
        return Ok(synced);
    }

    // Group audio frames into continuous audio PTS segments.
    let mut audio_segs: Vec<AudioPtsSeg> = Vec::new();
    let mut seg_start_idx = 0usize;
    let mut seg_a0_pts: Option<u64> = None;
    let mut last_a_pts: Option<u64> = None;
    for (idx, meta) in audio_metas.iter().enumerate() {
        if let Some(apts) = meta.pts {
            let split_here = if let Some(prev) = last_a_pts {
                let d = pts_diff_90k(apts, prev);
                d < -9_000 || d > 270_000
            } else {
                false
            };
            if split_here && idx > seg_start_idx {
                audio_segs.push(AudioPtsSeg {
                    first_idx: seg_start_idx,
                    end_idx: idx,
                    start_pos: audio_metas[seg_start_idx].file_pos,
                    end_pos: audio_metas[idx - 1].file_pos,
                    a0_pts: seg_a0_pts,
                    video_seg_idx: 0,
                });
                seg_start_idx = idx;
                seg_a0_pts = Some(apts);
            } else if seg_a0_pts.is_none() {
                seg_a0_pts = Some(apts);
            }
            last_a_pts = Some(apts);
        }
    }
    audio_segs.push(AudioPtsSeg {
        first_idx: seg_start_idx,
        end_idx: audio_metas.len(),
        start_pos: audio_metas[seg_start_idx].file_pos,
        end_pos: audio_metas[audio_metas.len() - 1].file_pos,
        a0_pts: seg_a0_pts,
        video_seg_idx: 0,
    });

    // Match each audio segment to its owning VideoPtsSeg by file-byte overlap
    // and PTS range compatibility.
    let mut prev_vseg = 0usize;
    for aseg in &mut audio_segs {
        let mut best_idx = prev_vseg;
        let mut best_score: (bool, u64, u64) = (false, 0, 0);
        for (vi, vseg) in video_segs.iter().enumerate().skip(prev_vseg) {
            let lo = aseg.start_pos.max(vseg.start_pos);
            let hi = aseg.end_pos.min(vseg.end_pos);
            let overlap = if hi >= lo { hi - lo + 1 } else { 0 };
            let pts_compatible = aseg.a0_pts.is_some_and(|a0| {
                pts_diff_90k(a0, vseg.v0_pts) >= -450_000
                    && pts_diff_90k(a0, vseg.max_pts) <= 450_000
            });
            let dist = if aseg.start_pos >= vseg.start_pos {
                aseg.start_pos - vseg.start_pos
            } else {
                vseg.start_pos - aseg.start_pos
            };
            let inv_dist = u64::MAX - dist;
            let score = (overlap > 0 && pts_compatible, overlap, inv_dist);
            if score > best_score {
                best_score = score;
                best_idx = vi;
            }
        }
        aseg.video_seg_idx = best_idx;
        prev_vseg = best_idx;
    }

    // Measure initial signed A/V offset at the very first stamped audio frame.
    let mut initial_offset_ms = 0i64;
    if let Some(first_seg) = audio_segs.first() {
        let vseg = &video_segs[first_seg.video_seg_idx];
        if let Some((rel_idx, meta)) = audio_metas[first_seg.first_idx..first_seg.end_idx]
            .iter()
            .enumerate()
            .find(|(_, m)| m.pts.is_some())
        {
            let a_pts = meta.pts.unwrap();
            let frame0_ticks = vseg.cum_start_ticks
                + pts_diff_90k(a_pts, vseg.v0_pts)
                - ac3_frames_to_90k(rel_idx as u64, sr);
            initial_offset_ms = ticks_90k_to_ms_signed(frame0_ticks);
        }
    }

    // Build synchronized AC-3 byte stream with cached silent frames matching
    // each encountered AC-3 header (handles 2.0 logo + 5.1 feature transitions).
    const MAX_INITIAL_PAD_MS: u64 = 10_000;
    const MAX_MID_GAPS_TOTAL_MS: u64 = 15_000;
    let mut out_bytes = Vec::with_capacity(raw_audio.len());
    let mut silent_cache: Option<([u8; 3], usize, Vec<u8>)> = None;
    let mut emitted_frames = 0u64;
    let mut leading_padded_ms = 0u64;
    let mut leading_trimmed_ms = 0u64;
    let mut mid_gaps_bridged_ms = 0u64;
    let mut mid_gaps_count = 0usize;
    let mut overlaps_dropped_ms = 0u64;

    let mut get_silent = |template: &[u8]| -> Option<Vec<u8>> {
        if template.len() < 7 {
            return None;
        }
        let key = [template[4], template[5], template[6]];
        if let Some((k, l, ref frame)) = silent_cache {
            if k == key && l == template.len() {
                return Some(frame.clone());
            }
        }
        let built = super::ac3::build_silent_frame_like(template)?;
        silent_cache = Some((key, template.len(), built.clone()));
        Some(built)
    };

    for aseg in &audio_segs {
        let vseg = &video_segs[aseg.video_seg_idx];
        let seg_slice = &audio_metas[aseg.first_idx..aseg.end_idx];
        for (rel_i, meta) in seg_slice.iter().enumerate() {
            let frame = &raw_audio[meta.offset..meta.offset + usize::from(meta.len)];
            if let Some(a_pts) = meta.pts {
                let target_ticks = vseg.cum_start_ticks + pts_diff_90k(a_pts, vseg.v0_pts);
                let cur_ticks = ac3_frames_to_90k(emitted_frames, sr);
                let drift = target_ticks - cur_ticks;
                let threshold = if emitted_frames == 0 {
                    frame_ticks
                } else {
                    frame_ticks + frame_ticks / 2
                };
                if drift.abs() >= threshold && drift.abs() <= 60 * 90_000 {
                    // Require confirmation from the next stamped packet within
                    // 32 frames for intra-segment jumps so a single garbled PES
                    // timestamp cannot inject false silence.
                    let confirmed = if rel_i == 0 {
                        true
                    } else {
                        seg_slice[rel_i + 1..]
                            .iter()
                            .enumerate()
                            .take(32)
                            .find_map(|(step, m)| m.pts.map(|p| (step + 1, p)))
                            .is_some_and(|(delta_frames, next_pts)| {
                                let expected_next =
                                    target_ticks + ac3_frames_to_90k(delta_frames as u64, sr);
                                let actual_next =
                                    vseg.cum_start_ticks + pts_diff_90k(next_pts, vseg.v0_pts);
                                actual_next.abs_diff(expected_next) <= (frame_ticks as u64) * 2
                            })
                    };
                    if confirmed {
                        if drift > 0 {
                            let pad_frames = ((drift + frame_ticks / 2) / frame_ticks) as u64;
                            let pad_ms =
                                ((ac3_frames_to_90k(pad_frames, sr) + 45) / 90).max(0) as u64;
                            let allowed = if emitted_frames == 0 {
                                leading_padded_ms.saturating_add(pad_ms) <= MAX_INITIAL_PAD_MS
                            } else {
                                mid_gaps_bridged_ms.saturating_add(pad_ms) <= MAX_MID_GAPS_TOTAL_MS
                            };
                            if pad_frames > 0 && allowed {
                                if let Some(silent) = get_silent(frame) {
                                    for _ in 0..pad_frames {
                                        out_bytes.extend_from_slice(&silent);
                                    }
                                    if emitted_frames == 0 {
                                        leading_padded_ms += pad_ms;
                                    } else {
                                        mid_gaps_bridged_ms += pad_ms;
                                        mid_gaps_count += 1;
                                    }
                                    emitted_frames += pad_frames;
                                }
                            }
                        } else {
                            // Negative drift: drop overlapping pre-roll or
                            // cell-splice duplicate frame.
                            let drop_ms = ((frame_ticks + 45) / 90).max(0) as u64;
                            if emitted_frames == 0 {
                                leading_trimmed_ms += drop_ms;
                            } else {
                                overlaps_dropped_ms += drop_ms;
                            }
                            continue;
                        }
                    }
                }
            }
            out_bytes.extend_from_slice(frame);
            emitted_frames += 1;
        }
    }

    let synced_audio_ms = (ac3_frames_to_90k(emitted_frames, sr) + 45).max(0) as u64 / 90;
    let modified = leading_padded_ms > 0
        || leading_trimmed_ms > 0
        || mid_gaps_bridged_ms > 0
        || overlaps_dropped_ms > 0;
    let mut synced = SyncedAc3 {
        bytes: if modified { out_bytes } else { raw_audio },
        report: AvSyncReport {
            video_segments: video_segs.len(),
            video_duration_ms: measured_video_ms,
            raw_audio_ms,
            initial_offset_ms,
            leading_padded_ms,
            leading_trimmed_ms,
            mid_gaps_bridged_ms,
            mid_gaps_count,
            overlaps_dropped_ms,
            trailing_padded_ms: 0,
            trailing_trimmed_ms: 0,
            synced_audio_ms,
            sample_rate: sr,
            modified,
        },
    };
    if align_trailing {
        if let Some(v_ms) = target_video_ms {
            align_synced_ac3_tail(&mut synced, v_ms);
        }
    }
    Ok(synced)
}

/// Align the trailing end of an already-extracted [`SyncedAc3`] stream in
/// memory against `target_video_ms` (without re-reading the source `.mpg`).
///
/// - If video outlasts audio by `101..=3000 ms`, appends matching silent AC-3
///   frames so audio and video finish cleanly together.
/// - If audio outlasts video by `101..=1500 ms`, trims trailing frames beyond
///   `target_video_ms` while each removed frame decodes as quiet silence.
pub fn align_synced_ac3_tail(synced: &mut SyncedAc3, target_video_ms: u64) {
    let split = super::ac3::split_syncframes(&synced.bytes);
    let Some(last_frame) = split.frames.last() else {
        return;
    };
    let sr = synced.report.sample_rate.max(1);
    let frame_ticks = ac3_one_frame_90k(sr);
    let cur_ms = synced.report.synced_audio_ms;
    if target_video_ms > cur_ms {
        let shortfall_ms = target_video_ms - cur_ms;
        if (101..=3000).contains(&shortfall_ms) {
            if let Some(silent) = super::ac3::build_silent_frame_like(last_frame) {
                let pad_frames =
                    ((shortfall_ms as i64 * 90 + frame_ticks / 2) / frame_ticks).max(0) as u64;
                if pad_frames > 0 {
                    for _ in 0..pad_frames {
                        synced.bytes.extend_from_slice(&silent);
                    }
                    let new_total_frames = split.frames.len() as u64 + pad_frames;
                    let new_ms =
                        ((ac3_frames_to_90k(new_total_frames, sr) + 45) / 90).max(0) as u64;
                    synced.report.trailing_padded_ms += new_ms.saturating_sub(cur_ms);
                    synced.report.synced_audio_ms = new_ms;
                    synced.report.modified = true;
                }
            }
        }
    } else if cur_ms > target_video_ms {
        let overhang_ms = cur_ms - target_video_ms;
        if (101..=1500).contains(&overhang_ms) {
            let max_trim = ((overhang_ms as i64 * 90) / frame_ticks).max(0) as usize;
            let mut keep_frames = split.frames.len();
            let mut trimmed = 0usize;
            while trimmed < max_trim && keep_frames > 1 {
                let candidate = &split.frames[keep_frames - 1];
                if super::ac3::frame_is_quiet(candidate) {
                    keep_frames -= 1;
                    trimmed += 1;
                } else {
                    break;
                }
            }
            if trimmed > 0 {
                let new_len: usize = split.frames[..keep_frames].iter().map(Vec::len).sum();
                synced.bytes.truncate(new_len);
                let new_ms =
                    ((ac3_frames_to_90k(keep_frames as u64, sr) + 45) / 90).max(0) as u64;
                synced.report.trailing_trimmed_ms += cur_ms.saturating_sub(new_ms);
                synced.report.synced_audio_ms = new_ms;
                synced.report.modified = true;
            }
        }
    }
}

/// Measure 90 kHz A/V PTS alignment for one AC-3 track without keeping the
/// extracted audio buffer.
pub fn measure_av_sync(source: &Path, stream_id: u8) -> R<AvSyncReport> {
    extract_synced_ac3_stream(source, stream_id, None, false).map(|s| s.report)
}

/// Return the system clock reference in 27 MHz ticks.
fn pack_clock(head: &[u8]) -> Option<u64> {
    let first = *head.first()?;
    if first & 0xC0 == 0x40 {
        if head.len() < 10
            || head[0] & 4 == 0
            || head[2] & 4 == 0
            || head[4] & 4 == 0
            || head[5] & 1 == 0
            || head[8] & 3 != 3
        {
            return None;
        }
        let base = (u64::from((head[0] >> 3) & 7) << 30)
            | (u64::from(head[0] & 3) << 28)
            | (u64::from(head[1]) << 20)
            | (u64::from(head[2] >> 3) << 15)
            | (u64::from(head[2] & 3) << 13)
            | (u64::from(head[3]) << 5)
            | u64::from(head[4] >> 3);
        let ext = (u64::from(head[4] & 3) << 7) | u64::from(head[5] >> 1);
        if ext > 299 {
            return None;
        }
        Some(base * 300 + ext)
    } else if first & 0xF0 == 0x20 {
        if head.len() < 8 || head[0] & 1 == 0 || head[2] & 1 == 0 || head[4] & 1 == 0 {
            return None;
        }
        let base = (u64::from((head[0] >> 1) & 7) << 30)
            | (u64::from(head[1]) << 22)
            | (u64::from(head[2] >> 1) << 15)
            | (u64::from(head[3]) << 7)
            | u64::from(head[4] >> 1);
        Some(base * 300)
    } else {
        None
    }
}

/// The distance between first and last valid pack clocks, in 100 ns ticks.
pub fn duration_ticks(path: &Path) -> R<u64> {
    let mut demuxer = PsDemuxer::open(path)?;
    while demuxer.packet()?.is_some() {}
    let Some(_) = demuxer.last_clock else {
        return Ok(0);
    };
    Ok(demuxer.elapsed_clock.saturating_mul(10) / 27)
}
