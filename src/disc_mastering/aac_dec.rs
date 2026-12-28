//! Native MP4 video and audio extractor wired onto `crate::media_pipeline`.
//!
//! Uses the product's native H.264 (Baseline/Main/High, CAVLC/CABAC, B-frames,
//! MBAFF/PAFF), HEVC, AAC-LC (with strict HE-AAC SBR/PS rejection), AC-3, and
//! MPEG Layer I/II decoders to extract presentation-ordered YUV420p frames and
//! decoded audio with zero frame drops and bounded O(DPB) streaming memory.

use super::cdda::DecodedPcm;
use crate::hevc_root::hevc;
use crate::media_pipeline::{aac_lc, ac3, h264, mp2, mp4};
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
    ProRes {
        rank_to_decode: Vec<usize>,
    },
    Dnxhr {
        rank_to_decode: Vec<usize>,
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

    /// Continue reading other tracks on the same source handle.
    pub(crate) fn into_file(self) -> File {
        self.file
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
            Mp4VideoDecoderState::ProRes { rank_to_decode } => {
                let idx = *rank_to_decode
                    .get(self.next_display_rank)
                    .ok_or_else(|| "MP4 ProRes display index out of range".to_owned())?;
                let sample = mp4::read_sample(&mut self.file, &self.video, idx)?;
                let decoded = crate::media_pipeline::prores::decode_prores_frame(&sample)?;
                let (y, u, v) = decoded.to_yuv420p_8bit();
                Ok(Some((decoded.width, decoded.height, y, u, v)))
            }
            Mp4VideoDecoderState::Dnxhr { rank_to_decode } => {
                let idx = *rank_to_decode
                    .get(self.next_display_rank)
                    .ok_or_else(|| "MP4 DNxHR display index out of range".to_owned())?;
                let sample = mp4::read_sample(&mut self.file, &self.video, idx)?;
                let decoded = crate::premiere_ingest::dnxhr::decode_dnxhr_frame(&sample)?;
                let (y, u, v) = decoded.to_yuv420p_8bit();
                Ok(Some((decoded.width, decoded.height, y, u, v)))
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
    } else if atrack.pcm.is_some() {
        Ok(Some(DecodedMp4Audio::Pcm(DecodedPcm {
            sample_rate: atrack.sample_rate.max(1),
            channels: usize::from(atrack.channels),
            samples: atrack.read_pcm_samples(file)?,
        })))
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

    let timeline = video.presentation_timeline()?;
    let mut file = File::open(path)
        .map_err(|e| format!("Cannot open MP4 input {}: {e}", path.display()))?;
    let audio = if with_audio {
        extract_mp4_audio(&mut file, &tracks, path)?
    } else {
        None
    };
    video_stream(path, file, video, timeline, audio)
}

/// Use the very same presentation intervals as the ingest frame plan.
pub(crate) fn video_stream(
    path: &Path,
    file: File,
    video: mp4::Mp4Track,
    timeline: mp4::PresentationTimeline,
    audio: Option<DecodedMp4Audio>,
) -> Result<Mp4MediaStream, String> {
    if video.sizes.is_empty() || video.timescale == 0 {
        return Err(format!(
            "MP4 input {} video track contains zero decodable pictures",
            path.display()
        ));
    }

    let ts = u128::from(video.timescale);
    let millis = |ticks: u64| ((u128::from(ticks) * 1000 + ts / 2) / ts) as u64;
    let mut decode_to_rank = vec![0usize; video.sizes.len()];
    let mut rank_to_decode = Vec::with_capacity(timeline.samples.len());
    let mut display_timings = Vec::with_capacity(timeline.samples.len());
    for (rank, sample) in timeline.samples.into_iter().enumerate() {
        decode_to_rank[sample.decode_index] = rank;
        rank_to_decode.push(sample.decode_index);
        display_timings.push((millis(sample.pts), millis(sample.duration)));
    }
    let total_ticks = u128::from(timeline.duration_ticks);
    let duration_ms = millis(timeline.duration_ticks).max(1);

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
        "apch" | "apcn" | "apcs" | "apco" | "ap4h" | "ap4x" => {
            Mp4VideoDecoderState::ProRes { rank_to_decode }
        }
        "AVdh" | "AVdn" | "AVds" => Mp4VideoDecoderState::Dnxhr { rank_to_decode },
        other => {
            return Err(format!(
                "Unsupported MP4 video codec {:?} in {} (expected avc1/avc3/hvc1/hev1/apch/apcn/apcs/apco/AVdh/AVdn/AVds)",
                other,
                path.display()
            ));
        }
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
