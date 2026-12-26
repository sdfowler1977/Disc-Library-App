//! Native MP4 video and audio extractor wired onto `crate::media_pipeline`.
//!
//! Uses the product's native H.264 (Baseline/Main/High, CAVLC/CABAC, B-frames,
//! MBAFF/PAFF), HEVC, AAC-LC (with strict HE-AAC SBR/PS rejection), AC-3, and
//! MPEG Layer I/II decoders to extract presentation-ordered YUV420p frames and
//! decoded audio with zero frame drops and bounded O(DPB) streaming memory.

use super::cdda::DecodedPcm;
use crate::media_pipeline::{aac_lc, ac3, h264, hevc, mp2, mp4};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::path::Path;

/// One decoded YUV420p video frame in presentation order with exact timing.
#[derive(Debug, Clone)]
pub struct DecodedMp4VideoFrame {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub pts_ms: u64,
    pub duration_ms: u64,
}

/// Complete decoded video + audio extracted natively from an MP4 container.
#[derive(Debug, Clone)]
pub struct DecodedMp4Media {
    pub width: u16,
    pub height: u16,
    pub fps_num: u32,
    pub fps_den: u32,
    pub duration_ms: u64,
    pub frames: Vec<DecodedMp4VideoFrame>,
    pub audio: Option<DecodedMp4Audio>,
}

/// Audio extracted from an MP4 container (lossless AC-3 passthrough when 48 kHz AC-3,
/// or decoded floating-point PCM for AAC-LC / MP2 / MP3 / non-48k AC-3).
#[derive(Debug, Clone)]
pub enum DecodedMp4Audio {
    Ac3Frames48k {
        raw_bytes: Vec<u8>,
        channels: u8,
    },
    Pcm(DecodedPcm),
}

/// Decode raw AAC-LC access units into interleaved floating-point PCM (`[-1.0, 1.0]`).
pub fn decode_aac_lc_track(
    access_units: &[Vec<u8>],
    sample_rate: u32,
    channels: usize,
) -> Result<Vec<f32>, String> {
    aac_lc::decode_audio_with_rate(access_units, channels, sample_rate)
}

enum Mp4VideoDecoderState {
    H264 {
        decoder: h264::BaselineH264Decoder,
        decode_to_rank: Vec<usize>,
        reorder_buf: BTreeMap<usize, (usize, usize, Vec<u8>, Vec<u8>, Vec<u8>)>,
    },
    Hevc {
        decoder: hevc::dec::HvccStreamDecoder,
        ready: VecDeque<hevc::dec::DecodedHevcFrame>,
        flushed: bool,
    },
}

/// Bounded O(DPB) streaming MP4 video decoder delivering display-ordered YUV420p frames
/// without buffering an entire decoded movie in RAM.
pub struct Mp4MediaStream {
    file: File,
    video: mp4::Mp4Track,
    decoder: Mp4VideoDecoderState,
    width: u16,
    height: u16,
    fps_num: u32,
    fps_den: u32,
    duration_ms: u64,
    /// Precomputed `(pts_ms, duration_ms)` in display order for every sample.
    display_timings: Vec<(u64, u64)>,
    next_decode_idx: usize,
    next_display_rank: usize,
    prefetched_first: Option<DecodedMp4VideoFrame>,
    audio: Option<DecodedMp4Audio>,
}

impl Mp4MediaStream {
    pub fn width(&self) -> u16 {
        self.width
    }

    pub fn height(&self) -> u16 {
        self.height
    }

    pub fn fps_num(&self) -> u32 {
        self.fps_num
    }

    pub fn fps_den(&self) -> u32 {
        self.fps_den
    }

    pub fn duration_ms(&self) -> u64 {
        self.duration_ms
    }

    pub fn total_frames(&self) -> usize {
        self.display_timings.len()
    }

    pub fn display_timings(&self) -> &[(u64, u64)] {
        &self.display_timings
    }

    pub fn take_audio(&mut self) -> Option<DecodedMp4Audio> {
        self.audio.take()
    }

    fn pull_next_raw(&mut self) -> Result<Option<(usize, usize, Vec<u8>, Vec<u8>, Vec<u8>)>, String> {
        let total = self.video.sizes.len();
        if self.next_display_rank >= total {
            return Ok(None);
        }
        match &mut self.decoder {
            Mp4VideoDecoderState::H264 {
                decoder,
                decode_to_rank,
                reorder_buf,
            } => {
                while !reorder_buf.contains_key(&self.next_display_rank) {
                    if self.next_decode_idx >= total {
                        return Err(
                            "MP4 video decoder returned fewer frames than sample table".to_owned(),
                        );
                    }
                    let idx = self.next_decode_idx;
                    self.next_decode_idx += 1;
                    let sample = mp4::read_sample(&mut self.file, &self.video, idx)?;
                    let f = decoder.decode_avcc_sample(&sample)?;
                    let rank = decode_to_rank[idx];
                    reorder_buf.insert(rank, (f.width, f.height, f.y, f.u, f.v));
                }
                Ok(reorder_buf.remove(&self.next_display_rank))
            }
            Mp4VideoDecoderState::Hevc {
                decoder,
                ready,
                flushed,
            } => {
                while ready.is_empty() {
                    if self.next_decode_idx < total {
                        let idx = self.next_decode_idx;
                        self.next_decode_idx += 1;
                        let sample = mp4::read_sample(&mut self.file, &self.video, idx)?;
                        for frame in decoder.push_sample(&sample)? {
                            ready.push_back(frame);
                        }
                    } else if !*flushed {
                        *flushed = true;
                        for frame in decoder.flush() {
                            ready.push_back(frame);
                        }
                        if ready.is_empty() {
                            return Ok(None);
                        }
                    } else {
                        return Ok(None);
                    }
                }
                Ok(ready
                    .pop_front()
                    .map(|f| (f.width, f.height, f.y, f.u, f.v)))
            }
        }
    }

    /// Decode and return the next presentation-ordered YUV420p frame.
    pub fn next_frame(&mut self) -> Result<Option<DecodedMp4VideoFrame>, String> {
        if let Some(first) = self.prefetched_first.take() {
            return Ok(Some(first));
        }
        let Some((_w, _h, y, u, v)) = self.pull_next_raw()? else {
            return Ok(None);
        };
        let rank = self.next_display_rank;
        self.next_display_rank += 1;
        let (pts_ms, duration_ms) = self
            .display_timings
            .get(rank)
            .copied()
            .unwrap_or((rank as u64 * 33, 33));
        Ok(Some(DecodedMp4VideoFrame {
            y,
            u,
            v,
            pts_ms,
            duration_ms,
        }))
    }

    /// Decode up to `max_frames` presentation-ordered YUV420p frames into a bounded batch.
    pub fn next_batch(&mut self, max_frames: usize) -> Result<Vec<DecodedMp4VideoFrame>, String> {
        let cap = max_frames.max(1);
        let mut batch = Vec::with_capacity(cap.min(64));
        while batch.len() < cap {
            match self.next_frame()? {
                Some(f) => batch.push(f),
                None => break,
            }
        }
        Ok(batch)
    }
}

fn extract_mp4_audio(
    file: &mut File,
    tracks: &[mp4::Mp4Track],
    path: &Path,
) -> Result<Option<DecodedMp4Audio>, String> {
    let mut sound_tracks: Vec<_> = tracks.iter().filter(|t| &t.handler == b"soun").collect();
    sound_tracks.sort_by_key(|t| {
        let eng = t.language.eq_ignore_ascii_case(b"eng");
        match (eng, t.enabled) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });

    let Some(atrack) = sound_tracks.first() else {
        return Ok(None);
    };
    if atrack.sizes.is_empty() {
        return Err(format!(
            "MP4 audio track in {} contains zero audio samples",
            path.display()
        ));
    }
    if atrack.is_ac3 {
        let mut raw = Vec::new();
        for idx in 0..atrack.sizes.len() {
            raw.extend(mp4::read_sample(file, atrack, idx)?);
        }
        let decoded = ac3::decode_pcm(&raw)?;
        if decoded.sample_rate == 48_000 {
            Ok(Some(DecodedMp4Audio::Ac3Frames48k {
                raw_bytes: raw,
                channels: decoded.channels.min(8) as u8,
            }))
        } else {
            let n = decoded.planes.first().map_or(0, Vec::len);
            let mut interleaved = Vec::with_capacity(n * decoded.channels);
            for i in 0..n {
                for plane in &decoded.planes {
                    interleaved.push(f32::from(plane[i]) / 32768.0);
                }
            }
            Ok(Some(DecodedMp4Audio::Pcm(DecodedPcm {
                sample_rate: decoded.sample_rate,
                channels: decoded.channels,
                samples: interleaved,
            })))
        }
    } else if matches!(atrack.codec.as_str(), "sowt" | "twos" | "in24") {
        let mut raw = Vec::new();
        for idx in 0..atrack.sizes.len() {
            raw.extend_from_slice(&mp4::read_sample(file, atrack, idx)?);
        }
        let channels = usize::from(atrack.channels.max(1));
        Ok(Some(DecodedMp4Audio::Pcm(decode_pcm_samples(
            &raw,
            atrack.codec.as_str(),
            channels,
            atrack.sample_rate.max(1),
        )?)))
    } else if atrack.codec == "mp4a" {
        let asc = atrack.aac_config();
        let (sr, ch) = if asc == [0, 0] {
            let sr = if atrack.sample_rate == 0 {
                48_000
            } else {
                atrack.sample_rate
            };
            (sr, atrack.channels.max(1))
        } else {
            aac_lc::validate_aac_lc_config(asc)?
        };
        let mut access_units = Vec::with_capacity(atrack.sizes.len());
        for idx in 0..atrack.sizes.len() {
            access_units.push(mp4::read_sample(file, atrack, idx)?);
        }
        let samples = decode_aac_lc_track(&access_units, sr, usize::from(ch))?;
        Ok(Some(DecodedMp4Audio::Pcm(DecodedPcm {
            sample_rate: sr,
            channels: usize::from(ch),
            samples,
        })))
    } else if matches!(atrack.codec.as_str(), ".mp2" | ".mp3") {
        let mut raw = Vec::new();
        for idx in 0..atrack.sizes.len() {
            raw.extend(mp4::read_sample(file, atrack, idx)?);
        }
        if atrack.codec == ".mp3" {
            let (_, _, _, _, clean_frames) = super::mp3_cd::verify_mp3_bytes(&raw)
                .map_err(|e| format!("Invalid MP3 audio track in {}: {e}", path.display()))?;
            Ok(Some(DecodedMp4Audio::Pcm(super::mp3_dec::decode_mp3_bytes(
                clean_frames,
                path,
            )?)))
        } else if let Ok((_, _, _, _, clean_frames)) = super::mp3_cd::verify_mp3_bytes(&raw) {
            Ok(Some(DecodedMp4Audio::Pcm(super::mp3_dec::decode_mp3_bytes(
                clean_frames,
                path,
            )?)))
        } else {
            let decoded = mp2::decode_pcm(&raw)?;
            Ok(Some(DecodedMp4Audio::Pcm(DecodedPcm {
                sample_rate: decoded.sample_rate,
                channels: decoded.channels,
                samples: decoded.samples,
            })))
        }
    } else {
        Err(format!(
            "Unsupported MP4 audio codec {:?} in {} (refusing to silently drop audio)",
            atrack.codec,
            path.display()
        ))
    }
}

/// Decode uncompressed sound samples into interleaved floating-point PCM.
///
/// The container names the width and the byte order: `sowt` is sixteen bit
/// big endian, `twos` is sixteen bit little endian and `in24` is twenty four
/// bit big endian.
fn decode_pcm_samples(
    raw: &[u8],
    codec: &str,
    channels: usize,
    sample_rate: u32,
) -> Result<DecodedPcm, String> {
    let channels = channels.max(1);
    let bytes_per_sample = match codec {
        "in24" => 3usize,
        _ => 2usize,
    };
    if raw.len() % (bytes_per_sample * channels) != 0 {
        return Err(format!(
            "Uncompressed sound holds {} bytes, which is not a whole number of {bytes_per_sample} byte frames",
            raw.len()
        ));
    }
    let mut samples = Vec::with_capacity(raw.len() / bytes_per_sample);
    let mut offset = 0usize;
    while offset + bytes_per_sample <= raw.len() {
        let value = match bytes_per_sample {
            2 => {
                let pair = [raw[offset], raw[offset + 1]];
                let bits = if codec == "twos" {
                    u16::from_le_bytes(pair)
                } else {
                    u16::from_be_bytes(pair)
                };
                f32::from(i16::from_le_bytes(bits.to_le_bytes())) / 32_768.0
            }
            _ => {
                let raw_value = i32::from_be_bytes([0, raw[offset], raw[offset + 1], raw[offset + 2]]);
                (raw_value as f32) / 8_388_608.0
            }
        };
        samples.push(value);
        offset += bytes_per_sample;
    }
    Ok(DecodedPcm {
        sample_rate: sample_rate.max(1),
        channels,
        samples,
    })
}

/// Open an MP4 container as an O(DPB) streaming presentation-ordered YUV420p decoder
/// plus decoded/passthrough audio.
pub fn open_mp4_media_stream(path: &Path) -> Result<Mp4MediaStream, String> {
    open_mp4_stream(path, true)
}

/// Open an MP4 container as an O(DPB) streaming picture-only decoder.
///
/// The sound track is not read at all, so a caller that takes the sound
/// another way does not pay for a second decode of the whole sound track.
pub fn open_mp4_video_stream(path: &Path) -> Result<Mp4MediaStream, String> {
    open_mp4_stream(path, false)
}

/// Open an MP4 container as a streaming decoder, with or without the sound.
fn open_mp4_stream(path: &Path, with_audio: bool) -> Result<Mp4MediaStream, String> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .cloned()
        .ok_or_else(|| format!("MP4 input {} contains no video track", path.display()))?;

    if video.sizes.is_empty() || video.timescale == 0 {
        return Err(format!(
            "MP4 input {} video track contains zero decodable pictures",
            path.display()
        ));
    }

    let mut file = File::open(path)
        .map_err(|e| format!("Cannot open MP4 input {}: {e}", path.display()))?;

    // Build exact presentation timestamps from `stts` + `ctts` (lightweight integer table only).
    let ts = u128::from(video.timescale.max(1));
    let mut decode_tick = 0i128;
    let mut sample_pts = Vec::with_capacity(video.sizes.len());
    for idx in 0..video.sizes.len() {
        let dur_ticks = video
            .sample_durations
            .get(idx)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        let ctts = i128::from(video.composition_offsets.get(idx).copied().unwrap_or(0));
        let pts_tick = decode_tick + ctts;
        sample_pts.push((pts_tick, idx, dur_ticks));
        decode_tick += i128::from(dur_ticks.max(1));
    }
    sample_pts.sort_by_key(|&(tick, idx, _)| (tick, idx));
    let min_tick = sample_pts.first().map_or(0, |t| t.0);
    let mut decode_to_rank = vec![0usize; video.sizes.len()];
    let mut display_timings = Vec::with_capacity(sample_pts.len());
    for (rank, &(pts_tick, decode_idx, dur_ticks)) in sample_pts.iter().enumerate() {
        decode_to_rank[decode_idx] = rank;
        let rel_ticks = (pts_tick - min_tick).max(0) as u128;
        let pts_ms = ((rel_ticks * 1000 + ts / 2) / ts) as u64;
        let duration_ms = ((u128::from(dur_ticks.max(1)) * 1000 + ts / 2) / ts).max(1) as u64;
        display_timings.push((pts_ms, duration_ms));
    }

    let total_ticks = if video.duration_ticks > 0 {
        u128::from(video.duration_ticks)
    } else {
        u128::from(video.sample_delta.max(1)) * (display_timings.len() as u128)
    };
    let last_end = display_timings
        .last()
        .map_or(0, |&(p, d)| p.saturating_add(d));
    let duration_ms = (((total_ticks * 1000 + ts / 2) / ts).max(1) as u64).max(last_end);

    let fps_num = video.timescale.max(1);
    let fps_den = if video.sample_delta > 0 {
        video.sample_delta
    } else {
        (total_ticks / (display_timings.len().max(1) as u128)).max(1) as u32
    };

    let decoder = match video.codec.as_str() {
        "avc1" | "avc3" => Mp4VideoDecoderState::H264 {
            decoder: h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?,
            decode_to_rank,
            reorder_buf: BTreeMap::new(),
        },
        "hvc1" | "hev1" => Mp4VideoDecoderState::Hevc {
            decoder: hevc::dec::HvccStreamDecoder::from_hvcc(&video.avcc_record)?,
            ready: VecDeque::new(),
            flushed: false,
        },
        other => {
            return Err(format!(
                "Unsupported MP4 video codec {:?} in {} (expected avc1/avc3/hvc1/hev1)",
                other,
                path.display()
            ));
        }
    };

    let audio = if with_audio {
        extract_mp4_audio(&mut file, &tracks, path)?
    } else {
        None
    };

    let mut stream = Mp4MediaStream {
        file,
        video,
        decoder,
        width: 0,
        height: 0,
        fps_num,
        fps_den,
        duration_ms,
        display_timings,
        next_decode_idx: 0,
        next_display_rank: 0,
        prefetched_first: None,
        audio,
    };

    let first_raw = stream
        .pull_next_raw()?
        .ok_or_else(|| "MP4 video decoder returned zero frames".to_owned())?;
    stream.width = first_raw.0 as u16;
    stream.height = first_raw.1 as u16;
    stream.next_display_rank = 1;
    let (pts0, dur0) = stream.display_timings.first().copied().unwrap_or((0, 33));
    stream.prefetched_first = Some(DecodedMp4VideoFrame {
        y: first_raw.2,
        u: first_raw.3,
        v: first_raw.4,
        pts_ms: pts0,
        duration_ms: dur0,
    });

    Ok(stream)
}

/// Decode ALL real video frames (in exact presentation order, zero frame drops)
/// AND real audio from an MP4 file using the native Rust media pipeline.
pub fn decode_mp4_media(path: &Path) -> Result<DecodedMp4Media, String> {
    let mut stream = open_mp4_media_stream(path)?;
    let width = stream.width();
    let height = stream.height();
    let fps_num = stream.fps_num();
    let fps_den = stream.fps_den();
    let duration_ms = stream.duration_ms();
    let audio = stream.take_audio();
    let mut frames = Vec::with_capacity(stream.total_frames());
    while let Some(frame) = stream.next_frame()? {
        frames.push(frame);
    }
    if frames.is_empty() {
        return Err("MP4 video decoder returned zero frames".to_owned());
    }
    Ok(DecodedMp4Media {
        width,
        height,
        fps_num,
        fps_den,
        duration_ms,
        frames,
        audio,
    })
}
