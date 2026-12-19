//! MPEG-2 program stream demuxer for DVD and VOB sources.
//!
//! A program stream interleaves an MPEG-2 video elementary stream and one or
//! more audio elementary streams inside MPEG-2 pack and PES packets. The
//! demuxer pulls the two elementary streams apart and classifies them by their
//! contents rather than by their packet identifiers, because a disc can put
//! AC-3 in a private stream or in a dedicated audio stream.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

type R<T> = Result<T, String>;

const PACK_START: u32 = 0x0000_01BA;
const SYSTEM_HEADER_START: u32 = 0x0000_01BB;
const PROGRAM_MAP_START: u32 = 0x0000_01BC;
const PRIVATE_STREAM_1: u32 = 0x0000_01BD;
const PADDING_STREAM: u32 = 0x0000_01BE;

/// What the demuxer found in a program stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PsStreamInfo {
    /// True when an MPEG-2 video elementary stream is present.
    pub has_video: bool,
    /// True when an AC-3 elementary stream is present.
    pub has_ac3: bool,
    /// Picture size in pixels, when the video sequence header was seen.
    pub width: u32,
    pub height: u32,
    /// Frame rate numerator and denominator.
    pub fps: (u32, u32),
    /// AC-3 sample rate in hertz.
    pub sample_rate: u32,
    /// AC-3 channel count.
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
}

/// Reads a program stream and hands back the video and audio elementary
/// streams in chunks.
pub struct PsDemuxer {
    reader: BufReader<File>,
    buffer: Vec<u8>,
    file_offset: u64,
    video: Vec<u8>,
    audio: Vec<u8>,
    eof: bool,
    saw_video: bool,
    saw_ac3: bool,
    width: u32,
    height: u32,
    fps: (u32, u32),
    sample_rate: u32,
    channels: u16,
    pending: Vec<EsChunk>,
    audio_filter: Option<u8>,
}

/// The size of one elementary-stream chunk handed back to the caller.
const CHUNK_TARGET: usize = 1 << 20;

impl PsDemuxer {
    /// Open a program stream for reading.
    pub fn open(path: &Path) -> R<Self> {
        Self::open_at(path, 0)
    }

    /// Open a program stream for reading, starting at the given byte.
    ///
    /// The reading starts in the middle of the source, so a part of a film
    /// can be looked at on its own. The packets are found by their start
    /// codes, so the place the reading starts at does not have to be the
    /// start of a packet.
    pub fn open_at(path: &Path, offset: u64) -> R<Self> {
        let mut file = File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
        if offset > 0 {
            use std::io::Seek;
            file.seek(std::io::SeekFrom::Start(offset))
                .map_err(|e| format!("Cannot seek in the source: {e}"))?;
        }
        Ok(Self {
            reader: BufReader::with_capacity(1 << 20, file),
            buffer: Vec::with_capacity(4 << 20),
            file_offset: offset,
            video: Vec::new(),
            audio: Vec::new(),
            eof: false,
            saw_video: false,
            saw_ac3: false,
            width: 0,
            height: 0,
            fps: (25, 1),
            sample_rate: 48_000,
            channels: 2,
            pending: Vec::new(),
            audio_filter: None,
        })
    }

    /// Keep only the audio stream with the given packet identifier.
    ///
    /// A DVD title carries several Dolby Digital tracks, each in a stream of
    /// its own. Selecting one keeps the other tracks out of the result.
    pub fn only_audio(mut self, stream_id: u8) -> Self {
        self.audio_filter = Some(stream_id);
        self
    }

    /// Read the head of the stream and report what it contains.
    pub fn probe(path: &Path) -> R<PsStreamInfo> {
        let mut demuxer = Self::open(path)?;
        // The headers sit at the front, so a bounded read is enough to see them.
        demuxer.fill(4 << 20)?;
        demuxer.parse()?;
        Ok(PsStreamInfo {
            has_video: demuxer.saw_video,
            has_ac3: demuxer.saw_ac3,
            width: demuxer.width,
            height: demuxer.height,
            fps: demuxer.fps,
            sample_rate: demuxer.sample_rate,
            channels: demuxer.channels,
        })
    }

    /// Pull the next elementary-stream chunk.
    pub fn next_chunk(&mut self) -> R<Option<EsChunk>> {
        if let Some(chunk) = self.pending.pop() {
            return Ok(Some(chunk));
        }
        loop {
            let before = self.buffer.len();
            self.parse()?;
            if self.video.len() >= CHUNK_TARGET {
                let data = std::mem::take(&mut self.video);
                return Ok(Some(EsChunk {
                    kind: EsKind::Video,
                    data,
                }));
            }
            if self.audio.len() >= CHUNK_TARGET {
                let data = std::mem::take(&mut self.audio);
                return Ok(Some(EsChunk {
                    kind: EsKind::Audio,
                    data,
                }));
            }
            if self.eof {
                if !self.video.is_empty() {
                    let data = std::mem::take(&mut self.video);
                    return Ok(Some(EsChunk {
                        kind: EsKind::Video,
                        data,
                    }));
                }
                if !self.audio.is_empty() {
                    let data = std::mem::take(&mut self.audio);
                    return Ok(Some(EsChunk {
                        kind: EsKind::Audio,
                        data,
                    }));
                }
                return Ok(None);
            }
            if self.buffer.len() == before {
                // No packet could be completed from what is buffered, so read
                // more of the source and try again.
                self.fill(self.buffer.len() + (1 << 20))?;
            }
        }
    }

    /// The number of bytes taken from the source so far.
    pub fn bytes_read(&self) -> u64 {
        self.file_offset
    }

    /// Read more bytes into the parse buffer.
    fn fill(&mut self, want: usize) -> R<()> {
        while self.buffer.len() < want && !self.eof {
            let mut block = vec![0u8; 1 << 20];
            let read = self
                .reader
                .read(&mut block)
                .map_err(|e| format!("Cannot read the source: {e}"))?;
            if read == 0 {
                self.eof = true;
                break;
            }
            block.truncate(read);
            self.buffer.extend_from_slice(&block);
            self.file_offset += read as u64;
        }
        Ok(())
    }

    /// Parse as many complete packets as the buffer holds.
    fn parse(&mut self) -> R<()> {
        loop {
            let Some(start) = find_start_code(&self.buffer) else {
                if self.eof {
                    self.buffer.clear();
                }
                return Ok(());
            };
            if start > 0 {
                self.buffer.drain(..start);
            }
            if self.buffer.len() < 4 {
                if !self.eof {
                    self.fill(self.buffer.len() + (1 << 20))?;
                    continue;
                }
                return Ok(());
            }
            let code = u32::from_be_bytes([
                self.buffer[0],
                self.buffer[1],
                self.buffer[2],
                self.buffer[3],
            ]) & 0x00FF_FFFF;
            match code {
                PACK_START => {
                    // An MPEG-2 pack header is 14 bytes and its last byte says
                    // how many stuffing bytes follow.
                    if self.buffer.len() < 14 {
                        if self.eof {
                            return Ok(());
                        }
                        self.fill(self.buffer.len() + (1 << 20))?;
                        continue;
                    }
                    let stuffing = (self.buffer[13] & 0x07) as usize;
                    let total = 14 + stuffing;
                    if self.buffer.len() < total {
                        if self.eof {
                            return Ok(());
                        }
                        self.fill(self.buffer.len() + (1 << 20))?;
                        continue;
                    }
                    self.buffer.drain(..total);
                }
                SYSTEM_HEADER_START | PROGRAM_MAP_START => {
                    if self.buffer.len() < 6 {
                        if self.eof {
                            return Ok(());
                        }
                        self.fill(self.buffer.len() + (1 << 20))?;
                        continue;
                    }
                    let len = u16::from_be_bytes([self.buffer[4], self.buffer[5]]) as usize;
                    let total = 6 + len;
                    if self.buffer.len() < total {
                        if self.eof {
                            return Ok(());
                        }
                        self.fill(self.buffer.len() + (1 << 20))?;
                        continue;
                    }
                    self.buffer.drain(..total);
                }
                PADDING_STREAM => {
                    if self.buffer.len() < 6 {
                        if self.eof {
                            return Ok(());
                        }
                        self.fill(self.buffer.len() + (1 << 20))?;
                        continue;
                    }
                    let len = u16::from_be_bytes([self.buffer[4], self.buffer[5]]) as usize;
                    let total = 6 + len;
                    if self.buffer.len() < total {
                        if self.eof {
                            return Ok(());
                        }
                        self.fill(self.buffer.len() + (1 << 20))?;
                        continue;
                    }
                    self.buffer.drain(..total);
                }
                _ => {
                    if !(0x0000_01C0..=0x0000_01EF).contains(&code)
                        && code != PRIVATE_STREAM_1
                        && !(0x0000_01F0..=0x0000_01FF).contains(&code)
                    {
                        // A start code we do not handle: step over it.
                        self.buffer.drain(..4);
                        continue;
                    }
                    if self.buffer.len() < 6 {
                        if self.eof {
                            return Ok(());
                        }
                        self.fill(self.buffer.len() + (1 << 20))?;
                        continue;
                    }
                    let len = u16::from_be_bytes([self.buffer[4], self.buffer[5]]) as usize;
                    let total = 6 + len;
                    if self.buffer.len() < total {
                        if self.eof {
                            return Ok(());
                        }
                        self.fill(self.buffer.len() + (1 << 20))?;
                        continue;
                    }
                    let header_len = if len >= 3 {
                        self.buffer[8] as usize
                    } else {
                        0
                    };
                    let payload_start = (9 + header_len).min(total);
                    if total > payload_start {
                        let payload = self.buffer[payload_start..total].to_vec();
                        self.classify(code, &payload);
                    }
                    self.buffer.drain(..total);
                }
            }
        }
    }

    /// Decide which elementary stream a payload belongs to and keep it.
    fn classify(&mut self, code: u32, payload: &[u8]) {
        if payload.is_empty() {
            return;
        }
        // A DVD title keeps each of its Dolby Digital tracks in a stream of
        // its own, so a selected track leaves the others behind.
        if let Some(wanted) = self.audio_filter {
            if (0x0000_0180..=0x0000_0187).contains(&code) && (code as u8) != wanted {
                return;
            }
        }
        let looks_video = payload.len() >= 4
            && payload[0] == 0 && payload[1] == 0 && payload[2] == 1 && payload[3] == 0xB3;
        let looks_ac3 = payload.len() >= 2 && payload[0] == 0x0B && payload[1] == 0x77;
        let id_range = 0x0000_01E0..=0x0000_01EF;
        let is_audio_id = (0x0000_01C0..=0x0000_01DF).contains(&code);

        let kind = if looks_video {
            EsKind::Video
        } else if looks_ac3 {
            EsKind::Audio
        } else if id_range.contains(&code) {
            EsKind::Video
        } else if is_audio_id {
            EsKind::Audio
        } else {
            EsKind::Audio
        };

        match kind {
            EsKind::Video => {
                self.saw_video = true;
                if self.width == 0 {
                    if let Some(info) = super::mpeg2::find_sequence_header(payload) {
                        self.width = info.width as u32;
                        self.height = info.height as u32;
                        self.fps = (info.frame_rate_num, info.frame_rate_den);
                    }
                }
                self.video.extend_from_slice(payload);
            }
            EsKind::Audio => {
                self.saw_ac3 = true;
                if self.channels == 0 {
                    if let Some(info) = super::ac3::parse_frame_header(payload) {
                        self.sample_rate = info.sample_rate;
                        self.channels = info.channels;
                    }
                }
                self.audio.extend_from_slice(payload);
            }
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
    let mut file = std::fs::File::create(target)
        .map_err(|e| format!("Cannot write the sound track: {e}"))?;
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

/// Find the next start code prefix in the buffer.
fn find_start_code(buffer: &[u8]) -> Option<usize> {
    if buffer.len() < 3 {
        return None;
    }
    (0..=buffer.len() - 3).find(|&i| buffer[i] == 0 && buffer[i + 1] == 0 && buffer[i + 2] == 1)
}

/// The clock reference of a pack header, in units of 27 megahertz.
///
/// The reference sits in the adaptation field that follows the pack header.
fn pack_clock(pack: &[u8]) -> Option<u64> {
    if pack.len() < 14 {
        return None;
    }
    // The twelfth byte holds the control bits and the length of the
    // adaptation field.
    let control = (pack[11] >> 4) & 0x03;
    if control != 2 && control != 3 {
        return None;
    }
    // The adaptation field starts with its own length and then its flags.
    let flags = *pack.get(13)?;
    if flags & 0x10 == 0 {
        return None;
    }
    let clock = pack.get(14..20)?;
    Some(
        (u64::from(clock[0]) << 25)
            | (u64::from(clock[1]) << 15)
            | (u64::from(clock[2] >> 1) << 8)
            | u64::from(clock[3]),
    )
}

/// The length of a program stream in 100-nanosecond ticks.
///
/// The clock reference in the pack headers says what time each pack is at,
/// so the length of the stream is the distance between the first reference
/// and the last one.
pub fn duration_ticks(path: &Path) -> R<u64> {
    let mut file = BufReader::with_capacity(
        1 << 20,
        File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?,
    );
    let mut block = vec![0u8; 4 << 20];
    let mut carry: Vec<u8> = Vec::with_capacity(16);
    let mut first: Option<u64> = None;
    let mut last = 0u64;
    loop {
        let read = file
            .read(&mut block)
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        if read == 0 {
            break;
        }
        let mut data = std::mem::take(&mut carry);
        data.extend_from_slice(&block[..read]);
        let mut index = 0usize;
        while index + 4 <= data.len() {
            if data[index] == 0
                && data[index + 1] == 0
                && data[index + 2] == 1
                && data[index + 3] == 0xBA
            {
                if let Some(clock) = pack_clock(&data[index..]) {
                    if first.is_none() {
                        first = Some(clock);
                    }
                    last = clock;
                }
            }
            index += 1;
        }
        // A pack header can straddle the end of the block, so the last bytes
        // are carried into the next one.
        let keep = data.len().saturating_sub(19);
        carry = data[keep..].to_vec();
    }
    let first = first.unwrap_or(0);
    Ok(last.saturating_sub(first) * 10 / 27)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::ac3::{generate_ac3_stream, Ac3Role};
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

    /// Build a small program stream that carries one MPEG-2 video stream and
    /// one AC-3 audio stream.
    fn build_program_stream() -> Vec<u8> {
        let video = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 3,
            aspect: VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 16,
        });
        let audio = generate_ac3_stream(3, Ac3Role::Main);
        let mut out = Vec::new();
        for payload in [video, audio] {
            let body_len = payload.len() + 3;
            out.extend_from_slice(&[0, 0, 1, 0xE0]);
            out.extend_from_slice(&(body_len as u16).to_be_bytes());
            out.extend_from_slice(&[0x80, 0x80, 0x00]);
            out.extend_from_slice(&payload);
        }
        out
    }

    #[test]
    fn a_program_stream_yields_video_and_audio_streams() {
        let dir = crate::media_pipeline::scratch_dir("disc-ps", "test");
        let path = dir.join("feature.mpg");
        std::fs::write(&path, build_program_stream()).expect("write");

        let info = PsDemuxer::probe(&path).expect("probe");
        assert!(info.has_video, "the video stream must be found");
        assert!(info.has_ac3, "the audio stream must be found");

        let mut demuxer = PsDemuxer::open(&path).expect("open");
        let mut video = Vec::new();
        let mut audio = Vec::new();
        while let Some(chunk) = demuxer.next_chunk().expect("chunk") {
            match chunk.kind {
                EsKind::Video => video.extend_from_slice(&chunk.data),
                EsKind::Audio => audio.extend_from_slice(&chunk.data),
            }
        }
        assert!(!video.is_empty(), "the video stream must not be empty");
        assert!(!audio.is_empty(), "the audio stream must not be empty");
        assert_eq!(&audio[0..2], &[0x0B, 0x77], "the audio stream must be AC-3");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
