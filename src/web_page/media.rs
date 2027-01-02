//! Pure in-house Rust media picture-frame and audio decoder for `<video>`,
//! `<audio>`, and `<source>` elements inside the web-page renderer.
//!
//! Decodes real video keyframes (MP4 H.264/HEVC, MKV H.264/HEVC, MPEG-2) into
//! RGBA `Picture` frames and extracts audio (WAV, FLAC, MP4 AAC/MP2/AC-3/PCM,
//! MPEG-2 PS MP2/AC-3) without external binaries or third-party browser engines.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{PageAudio, Picture, Rgba, R};

/// Decoded media payload for a `<video>` or `<audio>` element.
pub struct DecodedMedia {
    pub picture: Option<Picture>,
    pub audio: Option<PageAudio>,
}

fn write_temp_media(ext: &str, bytes: &[u8]) -> R<PathBuf> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "dl-web-page-media-{}-{}.{ext}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, bytes).map_err(|e| format!("staging media bytes: {e}"))?;
    Ok(path)
}

fn rgb24_to_picture(rgb: &[u8], width: usize, height: usize, available: usize) -> R<Picture> {
    if width == 0 || height == 0 || rgb.len() < width * height * 3 {
        return Err("decoded video frame is empty".into());
    }
    let count = width
        .checked_mul(height)
        .ok_or("video frame dimensions overflow")?;
    let bytes = count
        .checked_mul(std::mem::size_of::<Rgba>())
        .ok_or("video frame byte size overflow")?;
    if bytes > available {
        return Err("decoded video frame exceeds available memory budget".into());
    }
    let _lease = crate::memory_budget::reserve_dispatch(
        &crate::memory_budget::shared_system_policy(),
        bytes as u64,
        None,
    )?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(count)
        .map_err(|e| format!("video frame allocation failed: {e}"))?;
    for chunk in rgb[..count * 3].chunks_exact(3) {
        pixels.push(Rgba::new(chunk[0], chunk[1], chunk[2], 255));
    }
    Ok(Picture {
        width: width as u32,
        height: height as u32,
        pixels,
    })
}

fn looks_like_mp4(bytes: &[u8]) -> bool {
    bytes.len() >= 12
        && matches!(
            &bytes[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide"
        )
}

fn looks_like_mkv(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[..4] == [0x1A, 0x45, 0xDF, 0xA3]
}

fn looks_like_mpeg(bytes: &[u8]) -> bool {
    (bytes.len() >= 4 && bytes[..4] == [0x00, 0x00, 0x01, 0xBA])
        || bytes
            .windows(4)
            .take(4096)
            .any(|w| w == [0x00, 0x00, 0x01, 0xB3])
}

fn looks_like_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

fn looks_like_flac(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[0..4] == b"fLaC"
}

fn decode_mp4_audio_track(
    source: &str,
    file: &mut std::fs::File,
    track: &crate::media_pipeline::mp4::Mp4Track,
) -> Option<PageAudio> {
    use crate::media_pipeline::{aac_lc, ac3, mp2, mp4};
    if track.sizes.is_empty() {
        return None;
    }
    let sample_rate = if track.sample_rate > 0 {
        track.sample_rate
    } else if track.timescale > 0 {
        track.timescale
    } else {
        48_000
    };
    let channels = (track.channels as usize).max(1);
    let mut samples = Vec::with_capacity(track.sizes.len());
    for i in 0..track.sizes.len() {
        samples.push(mp4::read_sample(file, track, i).ok()?);
    }
    match track.codec.as_str() {
        "mp4a" => {
            let pcm = aac_lc::decode_audio(&samples, channels).ok()?;
            Some(PageAudio {
                source: source.to_string(),
                sample_rate,
                channels,
                samples: pcm,
            })
        }
        "ac-3" => {
            let mut flat = Vec::new();
            for s in samples {
                flat.extend_from_slice(&s);
            }
            let decoded = ac3::decode_pcm(&flat).ok()?;
            let frames = decoded.planes.first().map_or(0, Vec::len);
            let mut interleaved = Vec::with_capacity(frames * decoded.channels);
            for idx in 0..frames {
                for plane in &decoded.planes {
                    interleaved.push(f32::from(plane[idx]) / 32768.0);
                }
            }
            Some(PageAudio {
                source: source.to_string(),
                sample_rate: decoded.sample_rate,
                channels: decoded.channels,
                samples: interleaved,
            })
        }
        ".mp2" | ".mp3" => {
            let mut flat = Vec::new();
            for s in samples {
                flat.extend_from_slice(&s);
            }
            let decoded = mp2::decode_pcm(&flat).ok()?;
            Some(PageAudio {
                source: source.to_string(),
                sample_rate: decoded.sample_rate,
                channels: decoded.channels,
                samples: decoded.samples,
            })
        }
        _ => None,
    }
}

fn decode_mp4_first_frame_and_audio(
    source: &str,
    bytes: &[u8],
    available: usize,
) -> R<DecodedMedia> {
    use crate::media_pipeline::{color, h264::BaselineH264Decoder, hevc, mp4};
    let tmp = write_temp_media("mp4", bytes)?;
    let result = (|| -> R<DecodedMedia> {
        let tracks = mp4::read_tracks(&tmp)?;
        let mut file = std::fs::File::open(&tmp).map_err(|e| e.to_string())?;
        let mut picture = None;
        if let Some(video) = tracks.iter().find(|t| t.is_video()) {
            if !video.sizes.is_empty() {
                if matches!(video.codec.as_str(), "avc1" | "avc3") {
                    let mut dec = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
                    let sample = mp4::read_sample(&mut file, video, 0)?;
                    let frame = dec.decode_avcc_sample(&sample)?;
                    let rgb = color::yuv420p_to_rgb24(
                        &frame.y,
                        &frame.u,
                        &frame.v,
                        frame.width,
                        frame.height,
                    )?;
                    picture = Some(rgb24_to_picture(&rgb, frame.width, frame.height, available)?);
                } else if matches!(video.codec.as_str(), "hvc1" | "hev1") {
                    let sample = mp4::read_sample(&mut file, video, 0)?;
                    let (w, h, frames) = hevc::decode_hvcc_samples(&video.avcc_record, &[sample])?;
                    if let Some(rgb) = frames.into_iter().next() {
                        picture = Some(rgb24_to_picture(&rgb, w, h, available)?);
                    }
                }
            }
        }
        let audio = tracks
            .iter()
            .find(|t| &t.handler == b"soun")
            .and_then(|sound| decode_mp4_audio_track(source, &mut file, sound));
        if picture.is_none() && audio.is_none() {
            return Err("MP4 media contains no decodable picture or sound track".into());
        }
        Ok(DecodedMedia { picture, audio })
    })();
    let _ = std::fs::remove_file(&tmp);
    result
}

fn decode_mkv_first_frame(bytes: &[u8], available: usize) -> R<DecodedMedia> {
    use crate::media_pipeline::{color, h264::BaselineH264Decoder, hevc, mkv};
    let tmp = write_temp_media("mkv", bytes)?;
    let result = (|| -> R<DecodedMedia> {
        let Some(video) = mkv::extract_mkv_video_any(&tmp)? else {
            return Err("Matroska media contains no decodable video track".into());
        };
        let first = video
            .packets
            .into_iter()
            .next()
            .ok_or("Matroska video track contains no frames")?;
        let picture = match video.codec_id.as_str() {
            "V_MPEGH/ISO/HEVC" => {
                let (w, h, frames) = hevc::decode_hvcc_samples(&video.codec_private, &[first.data])?;
                let rgb = frames
                    .into_iter()
                    .next()
                    .ok_or("HEVC frame decode yielded no pixels")?;
                rgb24_to_picture(&rgb, w, h, available)?
            }
            "V_VP8" => {
                let (w, h, y, u, v) = crate::media_pipeline::vp8::decode_vp8_keyframe(&first.data)?;
                let rgb = color::yuv420p_to_rgb24(&y, &u, &v, w, h)?;
                rgb24_to_picture(&rgb, w, h, available)?
            }
            "V_MPEG4/ISO/AVC" => {
                let mut dec = BaselineH264Decoder::from_avcc(&video.codec_private)?;
                let frame = dec.decode_avcc_sample(&first.data)?;
                let rgb = color::yuv420p_to_rgb24(
                    &frame.y,
                    &frame.u,
                    &frame.v,
                    frame.width,
                    frame.height,
                )?;
                rgb24_to_picture(&rgb, frame.width, frame.height, available)?
            }
            other => {
                return Err(format!("Unsupported Matroska video codec {other}"));
            }
        };
        Ok(DecodedMedia {
            picture: Some(picture),
            audio: None,
        })
    })();
    let _ = std::fs::remove_file(&tmp);
    result
}

fn decode_mpeg_first_frame_and_audio(
    source: &str,
    bytes: &[u8],
    available: usize,
) -> R<DecodedMedia> {
    use crate::media_pipeline::{
        ac3, color, mp2,
        mpeg2::Mpeg2Reader,
        ps::{EsKind, PsDemuxer},
    };
    let is_ps = bytes.len() >= 4 && bytes[..4] == [0x00, 0x00, 0x01, 0xBA];
    let (video_es, audio_es) = if is_ps {
        let tmp = write_temp_media("mpg", bytes)?;
        let res = (|| -> R<(Vec<u8>, Option<(u8, Vec<u8>)>)> {
            let mut demux = PsDemuxer::open(&tmp)?.all_audio();
            let mut video = Vec::new();
            let mut audio_out: Option<(u8, Vec<u8>)> = None;
            while let Some(chunk) = demux.next_chunk()? {
                match chunk.kind {
                    EsKind::Video => video.extend_from_slice(&chunk.data),
                    EsKind::Audio => {
                        let id = chunk.substream_id.unwrap_or(chunk.stream_id);
                        if matches!(id, 0x80..=0x87 | 0xC0..=0xDF) {
                            match &mut audio_out {
                                Some((held_id, buf)) if *held_id == id => {
                                    buf.extend_from_slice(&chunk.data)
                                }
                                None => audio_out = Some((id, chunk.data)),
                                _ => {}
                            }
                        }
                    }
                }
            }
            Ok((video, audio_out))
        })();
        let _ = std::fs::remove_file(&tmp);
        res?
    } else {
        (bytes.to_vec(), None)
    };

    let mut picture = None;
    if !video_es.is_empty() {
        let mut reader = Mpeg2Reader::new();
        reader.push(&video_es);
        reader.finish();
        if let Ok(pics) = reader.next_pictures() {
            if let Some(first) = pics.into_iter().next() {
                let rgb = color::yuv420p_to_rgb24(
                    &first.y,
                    &first.cb,
                    &first.cr,
                    first.width,
                    first.height,
                )?;
                picture = Some(rgb24_to_picture(&rgb, first.width, first.height, available)?);
            }
        }
    }

    let audio = audio_es.and_then(|(id, data)| {
        if (0xC0..=0xDF).contains(&id) {
            let decoded = mp2::decode_pcm(&data).ok()?;
            Some(PageAudio {
                source: source.to_string(),
                sample_rate: decoded.sample_rate,
                channels: decoded.channels,
                samples: decoded.samples,
            })
        } else {
            let decoded = ac3::decode_pcm(&data).ok()?;
            let frames = decoded.planes.first().map_or(0, Vec::len);
            let mut interleaved = Vec::with_capacity(frames * decoded.channels);
            for idx in 0..frames {
                for plane in &decoded.planes {
                    interleaved.push(f32::from(plane[idx]) / 32768.0);
                }
            }
            Some(PageAudio {
                source: source.to_string(),
                sample_rate: decoded.sample_rate,
                channels: decoded.channels,
                samples: interleaved,
            })
        }
    });

    if picture.is_none() && audio.is_none() {
        return Err("MPEG media contains no decodable picture or sound".into());
    }
    Ok(DecodedMedia { picture, audio })
}

/// Decode a media resource referenced by `<video>`, `<audio>`, or `<source>`:
/// extracts a real picture frame (when video is present) and/or PCM audio.
pub fn decode_media_resource(
    source: &str,
    bytes: Vec<u8>,
    available: usize,
) -> R<DecodedMedia> {
    let trimmed = source.trim();
    let lowered = trimmed.to_ascii_lowercase();
    if looks_like_flac(&bytes) || lowered.ends_with(".flac") {
        let path = PathBuf::from(trimmed);
        let decoded = crate::disc_mastering::flac::decode_flac_bytes(&bytes, &path)?;
        let audio = PageAudio {
            source: trimmed.to_string(),
            sample_rate: decoded.sample_rate,
            channels: decoded.channels,
            samples: decoded.samples,
        };
        return Ok(DecodedMedia {
            picture: None,
            audio: Some(audio),
        });
    }
    if looks_like_wav(&bytes) || lowered.ends_with(".wav") {
        let path = PathBuf::from(trimmed);
        let decoded = crate::disc_mastering::cdda::decode_wav_bytes(&bytes, &path)?;
        let audio = PageAudio {
            source: trimmed.to_string(),
            sample_rate: decoded.sample_rate,
            channels: decoded.channels,
            samples: decoded.samples,
        };
        return Ok(DecodedMedia {
            picture: None,
            audio: Some(audio),
        });
    }
    if looks_like_mp4(&bytes)
        || lowered.ends_with(".mp4")
        || lowered.ends_with(".m4v")
        || lowered.ends_with(".mov")
    {
        return decode_mp4_first_frame_and_audio(trimmed, &bytes, available);
    }
    if looks_like_mkv(&bytes) || lowered.ends_with(".mkv") || lowered.ends_with(".webm") {
        return decode_mkv_first_frame(&bytes, available);
    }
    if looks_like_mpeg(&bytes) || lowered.ends_with(".mpg") || lowered.ends_with(".mpeg") {
        return decode_mpeg_first_frame_and_audio(trimmed, &bytes, available);
    }
    // Fallback: try WAV decode so raw audio paths without extensions keep working
    let path = PathBuf::from(trimmed);
    let decoded = crate::disc_mastering::cdda::decode_wav_bytes(&bytes, &path)?;
    Ok(DecodedMedia {
        picture: None,
        audio: Some(PageAudio {
            source: trimmed.to_string(),
            sample_rate: decoded.sample_rate,
            channels: decoded.channels,
            samples: decoded.samples,
        }),
    })
}

/// Render a clean audio-player visual frame showing a live amplitude waveform
/// for `<audio controls>` (or visible `<audio>` with decoded PCM sound).
pub fn render_audio_waveform_picture(audio: &PageAudio, width: u32, height: u32) -> Picture {
    let w = width.clamp(16, 4096);
    let h = height.clamp(12, 1024);
    let mut pixels = vec![Rgba::new(24, 30, 42, 255); w as usize * h as usize];
    let mid = h as f64 * 0.5;
    let total_frames = if audio.channels > 0 {
        audio.samples.len() / audio.channels
    } else {
        0
    };
    let cy = (h / 2) as usize;
    for x in 0..w as usize {
        pixels[cy * w as usize + x] = Rgba::new(56, 74, 96, 255);
    }
    if total_frames > 0 {
        for x in 0..w as usize {
            let start = x * total_frames / w as usize;
            let end = ((x + 1) * total_frames / w as usize)
                .max(start + 1)
                .min(total_frames);
            let mut peak = 0.0f32;
            for f in start..end {
                for ch in 0..audio.channels {
                    let s = audio.samples[f * audio.channels + ch].abs();
                    if s > peak {
                        peak = s;
                    }
                }
            }
            let half_bar = (f64::from(peak.clamp(0.0, 1.0)) * (mid - 2.0)).round() as i32;
            let y0 = ((h as i32 / 2) - half_bar).max(1) as usize;
            let y1 = ((h as i32 / 2) + half_bar).min(h as i32 - 2) as usize;
            for y in y0..=y1 {
                pixels[y * w as usize + x] = Rgba::new(64, 210, 232, 255);
            }
        }
    }
    Picture {
        width: w,
        height: h,
        pixels,
    }
}
