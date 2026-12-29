//! Native MP4 video and audio extractor wired onto `crate::media_pipeline`.
//!
//! Uses the product's native H.264 (Baseline/Main/High, CAVLC/CABAC, B-frames,
//! MBAFF/PAFF), HEVC, AAC-LC (with strict HE-AAC SBR/PS rejection), AC-3, and
//! MPEG Layer I/II decoders to extract presentation-ordered YUV420p frames and
//! decoded audio with zero frame drops.

use super::cdda::DecodedPcm;
use crate::media_pipeline::{aac_lc, ac3, h264, hevc, mp2, mp4};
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

/// Decode ALL real video frames (in exact presentation order, zero frame drops)
/// AND real audio from an MP4 file using the native Rust media pipeline.
pub fn decode_mp4_media(path: &Path) -> Result<DecodedMp4Media, String> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| format!("MP4 input {} contains no video track", path.display()))?;

    if video.sizes.is_empty() || video.timescale == 0 {
        return Err(format!(
            "MP4 input {} video track contains zero decodable pictures",
            path.display()
        ));
    }

    let mut file = File::open(path)
        .map_err(|e| format!("Cannot open MP4 input {}: {e}", path.display()))?;

    let (raw_frames, already_display_ordered): (Vec<(usize, usize, Vec<u8>, Vec<u8>, Vec<u8>)>, bool) =
        match video.codec.as_str() {
            "avc1" | "avc3" => {
                let mut decoder = h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?;
                let mut out = Vec::with_capacity(video.sizes.len());
                for idx in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, idx)?;
                    let f = decoder.decode_avcc_sample(&sample)?;
                    out.push((f.width, f.height, f.y, f.u, f.v));
                }
                (out, false)
            }
            "hvc1" | "hev1" => {
                let mut samples = Vec::with_capacity(video.sizes.len());
                for idx in 0..video.sizes.len() {
                    samples.push(mp4::read_sample(&mut file, video, idx)?);
                }
                let (w, h, yuv_frames) =
                    hevc::decode_hvcc_samples_yuv420p(&video.avcc_record, &samples)?;
                let out = yuv_frames
                    .into_iter()
                    .map(|f| (w, h, f.y, f.u, f.v))
                    .collect();
                (out, true)
            }
            other => {
                return Err(format!(
                    "Unsupported MP4 video codec {:?} in {} (expected avc1/avc3/hvc1/hev1)",
                    other,
                    path.display()
                ));
            }
        };

    if raw_frames.is_empty() {
        return Err("MP4 video decoder returned zero frames".to_owned());
    }
    if !already_display_ordered && raw_frames.len() != video.sizes.len() {
        return Err("MP4 video decoder returned fewer frames than sample table".to_owned());
    }

    let width = raw_frames[0].0 as u16;
    let height = raw_frames[0].1 as u16;
    let ts = u128::from(video.timescale.max(1));

    // Build exact presentation timestamps from `stts` + `ctts`.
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

    let mut frames = Vec::with_capacity(raw_frames.len());
    if already_display_ordered {
        sample_pts.sort_by_key(|(tick, idx, _)| (*tick, *idx));
        let min_tick = sample_pts.first().map_or(0, |t| t.0);
        for (i, (_w, _h, y, u, v)) in raw_frames.into_iter().enumerate() {
            let (pts_tick, dur_ticks) = sample_pts
                .get(i)
                .map(|&(p, _, d)| (p, d))
                .unwrap_or_else(|| {
                    let d = video.sample_delta.max(1);
                    (min_tick + i128::from(d) * (i as i128), d)
                });
            let rel_ticks = (pts_tick - min_tick).max(0) as u128;
            let pts_ms = ((rel_ticks * 1000 + ts / 2) / ts) as u64;
            let duration_ms = ((u128::from(dur_ticks.max(1)) * 1000 + ts / 2) / ts).max(1) as u64;
            frames.push(DecodedMp4VideoFrame {
                y,
                u,
                v,
                pts_ms,
                duration_ms,
            });
        }
    } else {
        let mut timed: Vec<_> = raw_frames
            .into_iter()
            .enumerate()
            .map(|(idx, (_w, _h, y, u, v))| {
                let (pts_tick, _, dur_ticks) = sample_pts[idx];
                (pts_tick, idx, dur_ticks, y, u, v)
            })
            .collect();
        timed.sort_by_key(|(tick, idx, _, _, _, _)| (*tick, *idx));
        let min_tick = timed.first().map_or(0, |t| t.0);
        for (pts_tick, _idx, dur_ticks, y, u, v) in timed {
            let rel_ticks = (pts_tick - min_tick).max(0) as u128;
            let pts_ms = ((rel_ticks * 1000 + ts / 2) / ts) as u64;
            let duration_ms = ((u128::from(dur_ticks.max(1)) * 1000 + ts / 2) / ts).max(1) as u64;
            frames.push(DecodedMp4VideoFrame {
                y,
                u,
                v,
                pts_ms,
                duration_ms,
            });
        }
    }

    let total_ticks = if video.duration_ticks > 0 {
        u128::from(video.duration_ticks)
    } else {
        u128::from(video.sample_delta.max(1)) * (frames.len() as u128)
    };
    let duration_ms = ((total_ticks * 1000 + ts / 2) / ts).max(1) as u64;

    let fps_num = video.timescale.max(1);
    let fps_den = if video.sample_delta > 0 {
        video.sample_delta
    } else {
        (total_ticks / (frames.len().max(1) as u128)).max(1) as u32
    };

    // Extract & decode real audio track when present — NEVER silently drop audio.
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

    let audio = if let Some(atrack) = sound_tracks.first() {
        if atrack.sizes.is_empty() {
            return Err(format!(
                "MP4 audio track in {} contains zero audio samples",
                path.display()
            ));
        }
        if atrack.is_ac3 {
            let mut raw = Vec::new();
            for idx in 0..atrack.sizes.len() {
                raw.extend(mp4::read_sample(&mut file, atrack, idx)?);
            }
            let decoded = ac3::decode_pcm(&raw)?;
            if decoded.sample_rate == 48_000 {
                Some(DecodedMp4Audio::Ac3Frames48k {
                    raw_bytes: raw,
                    channels: decoded.channels.min(8) as u8,
                })
            } else {
                let n = decoded.planes.first().map_or(0, Vec::len);
                let mut interleaved = Vec::with_capacity(n * decoded.channels);
                for i in 0..n {
                    for plane in &decoded.planes {
                        interleaved.push(f32::from(plane[i]) / 32768.0);
                    }
                }
                Some(DecodedMp4Audio::Pcm(DecodedPcm {
                    sample_rate: decoded.sample_rate,
                    channels: decoded.channels,
                    samples: interleaved,
                }))
            }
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
                access_units.push(mp4::read_sample(&mut file, atrack, idx)?);
            }
            let samples = decode_aac_lc_track(&access_units, sr, usize::from(ch))?;
            Some(DecodedMp4Audio::Pcm(DecodedPcm {
                sample_rate: sr,
                channels: usize::from(ch),
                samples,
            }))
        } else if matches!(atrack.codec.as_str(), ".mp2" | ".mp3") {
            let mut raw = Vec::new();
            for idx in 0..atrack.sizes.len() {
                raw.extend(mp4::read_sample(&mut file, atrack, idx)?);
            }
            if atrack.codec == ".mp3" {
                let (_, _, _, _, clean_frames) = super::mp3_cd::verify_mp3_bytes(&raw)
                    .map_err(|e| format!("Invalid MP3 audio track in {}: {e}", path.display()))?;
                Some(DecodedMp4Audio::Pcm(super::mp3_dec::decode_mp3_bytes(
                    clean_frames,
                    path,
                )?))
            } else if let Ok((_, _, _, _, clean_frames)) = super::mp3_cd::verify_mp3_bytes(&raw) {
                Some(DecodedMp4Audio::Pcm(super::mp3_dec::decode_mp3_bytes(
                    clean_frames,
                    path,
                )?))
            } else {
                let decoded = mp2::decode_pcm(&raw)?;
                Some(DecodedMp4Audio::Pcm(DecodedPcm {
                    sample_rate: decoded.sample_rate,
                    channels: decoded.channels,
                    samples: decoded.samples,
                }))
            }
        } else {
            return Err(format!(
                "Unsupported MP4 audio codec {:?} in {} (refusing to silently drop audio)",
                atrack.codec,
                path.display()
            ));
        }
    } else {
        None
    };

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
