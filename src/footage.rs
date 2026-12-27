//! Shared decoded picture and sound boundary for studio media operations.
use crate::audio_mastering::{Soundtrack, WaveFormat};
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    ac3, color,
    compute::ComputeTopology,
    h264::RealH264Encoder,
    mp4::{self, AudioTrackSpec, Mp4Writer},
    mpeg2::Mpeg2Reader,
    ps::{EsKind, PsDemuxer},
    source::{self, SourceKind},
    types::MediaTags,
};
use std::path::Path;
use crate::media_pipeline::transport;

fn active_topology() -> ComputeTopology {
    crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled())
}

#[derive(Debug, Clone)]
pub struct Clip {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub frames: Vec<Vec<u8>>,
    pub audio: Vec<Soundtrack>,
}

/// Decoded video clip carrying straight-alpha RGBA8 frames (`width * height * 4`
/// bytes per frame) alongside its soundtrack tracks.
#[derive(Debug, Clone)]
pub(crate) struct RgbaClip {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub frames: Vec<Vec<u8>>,
    pub audio: Vec<Soundtrack>,
}

pub(crate) fn pcm_from_ac3(bytes: &[u8]) -> Result<Soundtrack, String> {
    let pcm = ac3::decode_pcm(bytes)?;
    let frames = pcm.planes.first().map_or(0, Vec::len);
    let mut samples = Vec::with_capacity(frames * pcm.channels);
    for index in 0..frames {
        for plane in &pcm.planes {
            samples.push(f32::from(plane[index]) / 32768.0);
        }
    }
    Ok(Soundtrack::new(pcm.sample_rate, pcm.channels, samples))
}

pub(crate) fn pcm_from_mp2(bytes: &[u8]) -> Result<Soundtrack, String> {
    let offset = skip_id3v2_prefix(bytes);
    if let Ok(pcm) = crate::media_pipeline::mp2::decode_pcm(&bytes[offset..]) {
        return Ok(Soundtrack::new(pcm.sample_rate, pcm.channels, pcm.samples));
    }
    let tr = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(bytes)?;
    Ok(Soundtrack::new(tr.sample_rate, tr.channels, tr.samples))
}

pub(crate) fn read_mp4_track_contiguous(
    file: &mut std::fs::File,
    track: &mp4::Mp4Track,
) -> Result<Vec<u8>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let total: usize = track.sizes.iter().map(|&s| s as usize).sum();
    let mut out = vec![0u8; total];
    let mut dst = 0usize;
    let mut i = 0usize;
    let n = track.sizes.len().min(track.offsets.len());
    while i < n {
        let start_off = track.offsets[i];
        let mut span_len = track.sizes[i] as usize;
        let mut j = i + 1;
        while j < n && track.offsets[j] == start_off + span_len as u64 {
            span_len += track.sizes[j] as usize;
            j += 1;
        }
        file.seek(SeekFrom::Start(start_off))
            .map_err(|e| format!("Cannot seek media track: {e}"))?;
        file.read_exact(&mut out[dst..dst + span_len])
            .map_err(|e| format!("Cannot read media track: {e}"))?;
        dst += span_len;
        i = j;
    }
    out.truncate(dst);
    Ok(out)
}

fn read_mpeg(path: &Path, program: bool) -> Result<Clip, String> {
    let info = source::probe(path)?;
    let (video, audio) = if program {
        let mut demux = PsDemuxer::open(path)?.all_audio();
        let (mut video, mut audio) = (Vec::new(), Vec::<(u8, Vec<u8>)>::new());
        while let Some(chunk) = demux.next_chunk()? {
            match chunk.kind {
                EsKind::Video => video.extend_from_slice(&chunk.data),
                EsKind::Audio => {
                    let id = chunk.substream_id.unwrap_or(chunk.stream_id);
                    if !matches!(id, 0x80..=0x87 | 0xC0..=0xDF) {
                        continue;
                    }
                    if let Some((_, bytes)) = audio.iter_mut().find(|(track, _)| *track == id) {
                        bytes.extend_from_slice(&chunk.data);
                    } else {
                        audio.push((id, chunk.data));
                    }
                }
            }
        }
        (video, audio)
    } else {
        (std::fs::read(path).map_err(|e| e.to_string())?, Vec::new())
    };
    let mut soundtracks = audio.into_iter().map(|(id, bytes)| {
        let (mut track, number) = if (0xC0..=0xDF).contains(&id) {
            (pcm_from_mp2(&bytes)?, id - 0xC0 + 1)
        } else {
            (pcm_from_ac3(&bytes)?, id - 0x80 + 1)
        };
        track.name = format!("Sound {number}");
        track.language = dvd_language(path, id).unwrap_or(*b"und");
        Ok(track)
    }).collect::<Result<Vec<_>, String>>()?;
    soundtracks.sort_by_key(|track| if track.language == *b"eng" { 0 } else { 1 });
    decode_mpeg_video(&video, info.fps, soundtracks)
}

fn decode_mpeg_video(video: &[u8], fps: (u32, u32), soundtracks: Vec<Soundtrack>) -> Result<Clip, String> {
    if video.is_empty() && !soundtracks.is_empty() {
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: soundtracks,
        });
    }
    let mut decoder = Mpeg2Reader::new();
    decoder.push(video);
    decoder.finish();
    let mut frames = Vec::new();
    let (mut width, mut height) = (0, 0);
    loop {
        let pictures = decoder.next_pictures()?;
        if pictures.is_empty() {
            break;
        }
        for picture in pictures {
            if width != 0 && (picture.width, picture.height) != (width, height) {
                return Err("Picture dimensions change within the source".into());
            }
            width = picture.width;
            height = picture.height;
            frames.push(color::yuv420p_to_rgb24(
                &picture.y,
                &picture.cb,
                &picture.cr,
                width,
                height,
            )?);
        }
    }
    if frames.is_empty() {
        return Err("The source contains no decodable pictures".into());
    }
    Ok(Clip {
        width,
        height,
        fps,
        frames,
        audio: soundtracks,
    })
}

fn read_mp4(path: &Path) -> Result<Clip, String> {
    read_mp4_with_sound(path, true)
}

fn read_mp4_with_sound(path: &Path, decode_sound: bool) -> Result<Clip, String> {
    let (clip, _) = read_mp4_inner(path, decode_sound, false)?;
    Ok(clip)
}

pub(crate) fn read_rgba(path: &Path, decode_sound: bool) -> Result<RgbaClip, String> {
    if path.extension().is_some_and(|ext| {
        ["mov", "m4v", "mp4", "3gp", "3g2"]
            .iter()
            .any(|alias| ext.eq_ignore_ascii_case(alias))
    }) && mp4::read_tracks(path).is_ok()
    {
        let (clip, rgba_frames) = read_mp4_inner(path, decode_sound, true)?;
        let frames = rgba_frames.unwrap_or_else(|| {
            clip.frames
                .into_iter()
                .map(|rgb| {
                    rgb.chunks_exact(3)
                        .flat_map(|p| [p[0], p[1], p[2], 255])
                        .collect()
                })
                .collect()
        });
        return Ok(RgbaClip {
            width: clip.width,
            height: clip.height,
            fps: clip.fps,
            frames,
            audio: clip.audio,
        });
    }
    match source::detect(path) {
        Ok(SourceKind::Mp4) => {
            let (clip, rgba_frames) = read_mp4_inner(path, decode_sound, true)?;
            let frames = rgba_frames.unwrap_or_else(|| {
                clip.frames
                    .into_iter()
                    .map(|rgb| {
                        rgb.chunks_exact(3)
                            .flat_map(|p| [p[0], p[1], p[2], 255])
                            .collect()
                    })
                    .collect()
            });
            Ok(RgbaClip {
                width: clip.width,
                height: clip.height,
                fps: clip.fps,
                frames,
                audio: clip.audio,
            })
        }
        Ok(SourceKind::Matroska) => crate::legacy_footage::read_matroska_rgba(path, decode_sound),
        _ => {
            let clip = if decode_sound {
                read(path)?
            } else {
                read_picture_only(path)?
            };
            let frames = clip
                .frames
                .into_iter()
                .map(|rgb| {
                    rgb.chunks_exact(3)
                        .flat_map(|p| [p[0], p[1], p[2], 255])
                        .collect()
                })
                .collect();
            Ok(RgbaClip {
                width: clip.width,
                height: clip.height,
                fps: clip.fps,
                frames,
                audio: clip.audio,
            })
        }
    }
}

fn read_mp4_inner(
    path: &Path,
    decode_sound: bool,
    keep_rgba: bool,
) -> Result<(Clip, Option<Vec<Vec<u8>>>), String> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks.iter().find(|t| t.is_video());
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let (width, height, fps, frames, rgba_frames) = if let Some(video) = video {
        if !matches!(
            video.codec.as_str(),
            "avc1" | "avc3" | "hvc1" | "hev1" | "png "
        ) {
            return Err(format!("Video codec {} is not decodable", video.codec));
        }
        if video.timescale == 0
            || video.sample_durations.len() != video.sizes.len()
            || video.sample_durations.iter().any(|duration| *duration == 0)
        {
            return Err("The movie has an invalid picture clock".into());
        }
        let mut decode_tick = 0i128;
        let (pictures, alpha_pictures): (Vec<Vec<u8>>, Option<Vec<Vec<u8>>>) =
            if video.codec == "png " {
                let mut rgb_out = Vec::with_capacity(video.sizes.len());
                let mut rgba_out = if keep_rgba {
                    Some(Vec::with_capacity(video.sizes.len()))
                } else {
                    None
                };
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let (decoded, _) =
                        crate::color_scopes::decode_still_picture(path, &sample, true)?;
                    if decoded.width != video.width as usize
                        || decoded.height != video.height as usize
                    {
                        return Err("PNG picture dimensions differ from the track".into());
                    }
                    let count = decoded.width * decoded.height;
                    let mut rgb = Vec::with_capacity(count * 3);
                    let mut rgba = if keep_rgba {
                        Vec::with_capacity(count * 4)
                    } else {
                        Vec::new()
                    };
                    for i in 0..count {
                        let r = ((u32::from(decoded.red[i]) + 128) / 257) as u8;
                        let g = ((u32::from(decoded.green[i]) + 128) / 257) as u8;
                        let b = ((u32::from(decoded.blue[i]) + 128) / 257) as u8;
                        let a = decoded
                            .alpha
                            .as_ref()
                            .map_or(255, |plane| ((u32::from(plane[i]) + 128) / 257) as u8);
                        rgb.extend_from_slice(&[r, g, b]);
                        if keep_rgba {
                            rgba.extend_from_slice(&[r, g, b, a]);
                        }
                    }
                    rgb_out.push(rgb);
                    if let Some(ref mut out) = rgba_out {
                        out.push(rgba);
                    }
                }
                (rgb_out, rgba_out)
            } else if matches!(video.codec.as_str(), "hvc1" | "hev1") {
                let mut samples = Vec::with_capacity(video.sizes.len());
                for index in 0..video.sizes.len() {
                    samples.push(mp4::read_sample(&mut file, video, index)?);
                }
                let (width, height, pictures) =
                    crate::legacy_footage::hevc::decode_hvcc_samples(&video.avcc_record, &samples)?;
                if width != video.width as usize || height != video.height as usize {
                    return Err("HEVC picture dimensions differ from the track".into());
                }
                (pictures, None)
            } else {
                let mut decoder =
                    crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?;
                let mut pictures = Vec::with_capacity(video.sizes.len());
                for index in 0..video.sizes.len() {
                    let sample = mp4::read_sample(&mut file, video, index)?;
                    let frame = decoder.decode_avcc_sample(&sample)?;
                    pictures.push(color::yuv420p_to_rgb24(
                        &frame.y,
                        &frame.u,
                        &frame.v,
                        frame.width,
                        frame.height,
                    )?);
                }
                (pictures, None)
            };
        if pictures.len() != video.sizes.len() {
            return Err("Video decoder returned an incomplete picture sequence".into());
        }
        let mut timed = Vec::with_capacity(video.sizes.len());
        let mut alpha_iter = alpha_pictures.map(Vec::into_iter);
        for (index, picture) in pictures.into_iter().enumerate() {
            let display_tick = decode_tick
                + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
            let rgba = alpha_iter.as_mut().and_then(Iterator::next);
            timed.push((display_tick, index, picture, rgba));
            decode_tick += i128::from(video.sample_durations[index]);
        }
        if timed.is_empty() {
            return Err("The movie contains no decodable pictures".into());
        }
        timed.sort_by_key(|(tick, index, _, _)| (*tick, *index));
        let has_rgba = timed.first().is_some_and(|(_, _, _, rgba)| rgba.is_some());
        let mut frames = Vec::with_capacity(timed.len());
        let mut rgba_frames = if has_rgba {
            Some(Vec::with_capacity(timed.len()))
        } else {
            None
        };
        for (_, _, picture, rgba) in timed {
            frames.push(picture);
            if let (Some(ref mut out), Some(rgba)) = (&mut rgba_frames, rgba) {
                out.push(rgba);
            }
        }
        let uniform = video
            .sample_durations
            .iter()
            .all(|duration| *duration == video.sample_delta);
        let fps = if uniform {
            (video.timescale, video.sample_delta)
        } else {
            let mut numerator = u128::from(video.timescale) * video.sizes.len() as u128;
            let mut denominator = u128::from(video.duration_ticks);
            if denominator == 0 {
                return Err("The movie has an invalid picture duration".into());
            }
            let (mut left, mut right) = (numerator, denominator);
            while right != 0 {
                (left, right) = (right, left % right);
            }
            numerator /= left;
            denominator /= left;
            (
                u32::try_from(numerator).map_err(|_| "Picture rate exceeds clip precision")?,
                u32::try_from(denominator)
                    .map_err(|_| "Picture duration exceeds clip precision")?,
            )
        };
        (
            video.width as usize,
            video.height as usize,
            fps,
            frames,
            rgba_frames,
        )
    } else {
        (0, 0, (0, 1), Vec::new(), None)
    };
    let mut audio = Vec::new();
    if decode_sound {
    let mut sound_tracks: Vec<_> = tracks.iter().filter(|t| &t.handler == b"soun").collect();
    sound_tracks.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.enabled) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    for track in sound_tracks {
        let mut sound = if track.is_ac3 {
            let mut bytes = Vec::new();
            for index in 0..track.sizes.len() {
                bytes.extend(mp4::read_sample(&mut file, track, index)?);
            }
            pcm_from_ac3(&bytes)?
        } else if matches!(track.codec.as_str(), ".mp2" | ".mp3") {
            let mut bytes = Vec::new();
            for index in 0..track.sizes.len() {
                bytes.extend(mp4::read_sample(&mut file, track, index)?);
            }
            pcm_from_mp2(&bytes)?
        } else if track.codec == "mp4a" {
            let (rate, channels) =
                crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
            let mut samples = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                samples.push(mp4::read_sample(&mut file, track, index)?);
            }
            let pcm = if rate == 48_000 {
                crate::media_pipeline::aac_lc::decode_audio(&samples, usize::from(channels))?
            } else {
                crate::media_pipeline::aac_lc::decode_audio_with_rate(
                    &samples,
                    usize::from(channels),
                    rate,
                )?
            };
            Soundtrack::new(
                rate,
                usize::from(channels),
                pcm,
            )
        } else if track.codec == "alac" {
            let mut samples = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                samples.push(mp4::read_sample(&mut file, track, index)?);
            }
            let decoded = disc_library::audio_codecs::alac::decode_alac_packets(
                &track.alac_cookie,
                &samples,
            )?;
            Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
        } else if matches!(
            track.codec.as_str(),
            "sowt" | "twos" | "fl32" | "in24" | "in32" | "lpcm"
        ) {
            let raw = read_mp4_track_contiguous(&mut file, track)?;
            let ch = usize::from(track.channels.max(1));
            let rate = track.sample_rate.max(1);
            let pcm: Vec<f32> = match track.codec.as_str() {
                "sowt" => raw
                    .chunks_exact(2)
                    .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                    .collect(),
                "twos" | "lpcm" => raw
                    .chunks_exact(2)
                    .map(|c| f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0)
                    .collect(),
                "in24" => raw
                    .chunks_exact(3)
                    .map(|c| {
                        let v = ((i32::from(c[0]) << 24)
                            | (i32::from(c[1]) << 16)
                            | (i32::from(c[2]) << 8))
                            >> 8;
                        (f64::from(v) / 8_388_608.0) as f32
                    })
                    .collect(),
                "in32" => raw
                    .chunks_exact(4)
                    .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
                    .collect(),
                _ => raw
                    .chunks_exact(4)
                    .map(|c| f32::from_be_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            };
            Soundtrack::new(rate, ch, pcm)
        } else {
            return Err(format!(
                "Audio codec {} is not decodable; sound cannot be preserved",
                track.codec
            ));
        };
        sound.language = track.language;
        sound.name = track.name.clone();
        audio.push(sound);
    }
    }
    if frames.is_empty() && audio.is_empty() {
        return Err("The file has no decodable picture or sound track".into());
    }
    Ok((
        Clip {
            width,
            height,
            fps,
            frames,
            audio,
        },
        rgba_frames,
    ))
}

pub(crate) fn read_picture_only(path: &Path) -> Result<Clip, String> {
    match source::detect(path) {
        Ok(SourceKind::Mp4) => read_mp4_with_sound(path, false),
        Ok(SourceKind::Matroska) => crate::legacy_footage::read_matroska_picture_only(path),
        _ => read(path),
    }
}

pub(crate) struct CompressedAudioTrack {
    pub spec: AudioTrackSpec,
    pub samples: Vec<Vec<u8>>,
    pub durations: Vec<u32>,
    pub media_start: u64,
    pub video_delay_ms: u64,
}

pub(crate) fn mp4_compressed_audio(path: &Path) -> Result<Option<Vec<CompressedAudioTrack>>, String> {
    let tracks = mp4::read_tracks(path)?;
    let mut sounds: Vec<_> = tracks.iter().filter(|track| track.handler == *b"soun").collect();
    sounds.sort_by_key(|track| match (track.language == *b"eng", track.enabled) {
        (true, true) => 0, (true, false) => 1, (false, true) => 2, (false, false) => 3,
    });
    let mut file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let mut result = Vec::new();
    for track in sounds {
        if track.codec != "mp4a" { return Ok(None); }
        let (rate, channels) =
            crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
        if !matches!(channels, 1 | 2 | 6) { return Ok(None); }
        if track.timescale != rate || track.sample_durations.is_empty() { return Ok(None); }
        if track.sample_durations.iter().any(|duration| *duration == 0)
            || track.sizes.len() != track.sample_durations.len() { return Ok(None); }
        let mut samples = Vec::with_capacity(track.sizes.len());
        for index in 0..track.sizes.len() { samples.push(mp4::read_sample(&mut file, track, index)?); }
        result.push(CompressedAudioTrack { spec: AudioTrackSpec::aac(
            &track.name, track.language, rate, channels, track.audio_specific_config),
            samples, durations: track.sample_durations.clone(), media_start: track.media_start,
            video_delay_ms: tracks.iter().find(|track| track.is_video()).map_or(0, |t| t.start_delay_ms) });
    }
    Ok(Some(result))
}

pub(crate) fn skip_id3v2_prefix(data: &[u8]) -> usize {
    if data.len() >= 10
        && &data[..3] == b"ID3"
        && data[6] < 0x80
        && data[7] < 0x80
        && data[8] < 0x80
        && data[9] < 0x80
    {
        let size = ((usize::from(data[6]) << 21)
            | (usize::from(data[7]) << 14)
            | (usize::from(data[8]) << 7)
            | usize::from(data[9]))
            + 10
            + if data[5] & 0x10 != 0 { 10 } else { 0 };
        size.min(data.len())
    } else {
        0
    }
}

pub(crate) fn decode_adts(data: &[u8]) -> Result<Soundtrack, String> {
    let mut offset = skip_id3v2_prefix(data);
    let mut samples = Vec::new();
    let mut format = None;
    while offset < data.len() {
        if data[offset..].iter().all(|&b| b == 0) {
            break;
        }
        if data[offset..].starts_with(b"TAG") && data.len() - offset == 128 {
            break;
        }
        let header = data
            .get(offset..offset + 7)
            .ok_or("Truncated AAC frame header")?;
        if header[0] != 0xff || header[1] & 0xf0 != 0xf0 || header[1] & 0x06 != 0 {
            return Err("Invalid AAC frame sync".into());
        }
        let profile = (header[2] >> 6) & 0x03;
        if profile != 1 {
            return Err("Only AAC-LC audio is decodable".into());
        }
        let rate = match (header[2] >> 2) & 0x0f {
            0 => 96_000,
            1 => 88_200,
            2 => 64_000,
            3 => 48_000,
            4 => 44_100,
            5 => 32_000,
            6 => 24_000,
            7 => 22_050,
            8 => 16_000,
            9 => 12_000,
            10 => 11_025,
            11 => 8_000,
            12 => 7_350,
            _ => return Err("Unsupported AAC sample rate".into()),
        };
        let raw_ch = ((header[2] & 1) << 2) | (header[3] >> 6);
        let channels = match raw_ch {
            0 => 2usize,
            n @ 1..=6 => usize::from(n),
            7 => 8usize,
            _ => return Err("Unsupported AAC channel layout".into()),
        };
        if format.is_some_and(|old| old != (rate, channels)) {
            return Err("AAC format changes within the file".into());
        }
        format = Some((rate, channels));
        let raw_blocks = usize::from(header[6] & 0x03) + 1;
        let length = (usize::from(header[3] & 0x03) << 11)
            | (usize::from(header[4]) << 3)
            | usize::from(header[5] >> 5);
        let no_crc = header[1] & 1 != 0;
        let header_len = if no_crc {
            7
        } else if raw_blocks == 1 {
            9
        } else {
            7 + 2 * raw_blocks
        };
        if length < header_len {
            return Err("Invalid AAC frame length".into());
        }
        let frame = data
            .get(offset + header_len..offset + length)
            .ok_or("Truncated AAC frame")?;
        if raw_blocks == 1 {
            samples.push(frame.to_vec());
        } else if !no_crc && header_len <= length {
            // Multiple raw data blocks with per-block 16-bit offsets in ADTS CRC header.
            let hdr_full = data
                .get(offset..offset + header_len)
                .ok_or("Truncated AAC frame header")?;
            let mut starts = vec![0usize];
            for blk in 0..(raw_blocks - 1) {
                let pos_off = 7 + blk * 2;
                let rel = usize::from(u16::from_be_bytes([hdr_full[pos_off], hdr_full[pos_off + 1]]));
                starts.push(rel.saturating_sub(header_len).min(frame.len()));
            }
            starts.push(frame.len().saturating_sub(2));
            for w in starts.windows(2) {
                if w[1] > w[0] {
                    samples.push(frame[w[0]..w[1]].to_vec());
                }
            }
        } else {
            samples.push(frame.to_vec());
        }
        offset = offset
            .checked_add(length)
            .ok_or("AAC file offset overflow")?;
    }
    let (rate, channels) = format.ok_or("The AAC file has no frames")?;
    let pcm = crate::media_pipeline::aac_lc::decode_audio_with_rate(&samples, channels, rate)?;
    Ok(Soundtrack::new(rate, channels, pcm))
}

fn read_adts(path: &Path) -> Result<Clip, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    Ok(Clip {
        width: 0,
        height: 0,
        fps: (0, 1),
        frames: Vec::new(),
        audio: vec![decode_adts(&data)?],
    })
}

fn read_transport(path: &Path) -> Result<Clip, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let tracks = transport::demux(&bytes)?;
    let mut video: Option<(transport::Codec, Vec<u8>)> = None;
    let mut audio = Vec::new();
    for track in tracks {
        match track.codec {
            transport::Codec::Video | transport::Codec::H264 => {
                if video.is_none() {
                    video = Some((track.codec, track.bytes));
                }
            }
            transport::Codec::Pgs => {}
            transport::Codec::Hevc | transport::Codec::Vc1 => {
                return Err("This transport video codec is only supported in lossless preservation mode".into());
            }
            codec => {
                let mut sound = match codec {
                    transport::Codec::Ac3 => pcm_from_ac3(&track.bytes)?,
                    transport::Codec::MpegAudio => pcm_from_mp2(&track.bytes)?,
                    transport::Codec::Aac => decode_adts(&track.bytes)?,
                    transport::Codec::Eac3
                    | transport::Codec::Dts
                    | transport::Codec::TrueHd
                    | transport::Codec::Lpcm => {
                        return Err(format!(
                            "Unsupported transport audio codec {codec:?} on PID {}",
                            track.pid
                        ));
                    }
                    transport::Codec::Video
                    | transport::Codec::H264
                    | transport::Codec::Hevc
                    | transport::Codec::Vc1
                    | transport::Codec::Pgs => unreachable!(),
                };
                sound.language = track.language;
                sound.name = format!("Sound {}", track.pid);
                audio.push(sound);
            }
        }
    }
    audio.sort_by_key(|track| if track.language.eq_ignore_ascii_case(b"eng") { 0 } else { 1 });
    match video {
        Some((transport::Codec::Video, video_bytes)) => {
            let sequence = crate::media_pipeline::mpeg2::find_sequence_header(&video_bytes)
                .ok_or("Transport stream has no MPEG-2 sequence header")?;
            decode_mpeg_video(&video_bytes, (sequence.frame_rate_num, sequence.frame_rate_den), audio)
        }
        Some((transport::Codec::H264, video_bytes)) => {
            let mut decoder =
                crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(&video_bytes)?;
            let yuv_frames = decoder.decode_annexb_stream(&video_bytes)?;
            if yuv_frames.is_empty() {
                return Err("Transport stream contains no decodable H.264 pictures".into());
            }
            let width = yuv_frames[0].width;
            let height = yuv_frames[0].height;
            let mut frames = Vec::with_capacity(yuv_frames.len());
            for picture in yuv_frames {
                if (picture.width, picture.height) != (width, height) {
                    return Err("Picture dimensions change within the source".into());
                }
                frames.push(color::yuv420p_to_rgb24(
                    &picture.y,
                    &picture.u,
                    &picture.v,
                    width,
                    height,
                )?);
            }
            Ok(Clip {
                width,
                height,
                fps: (25, 1),
                frames,
                audio,
            })
        }
        None if !audio.is_empty() => Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio,
        }),
        _ => Err("Transport stream has no media tracks".into()),
    }
}

pub(crate) fn dvd_language(path: &Path, id: u8) -> Option<[u8; 3]> {
    let stem = path.file_stem()?.to_str()?.to_ascii_uppercase();
    let parts: Vec<_> = stem.split('_').collect();
    if parts.len() != 3 || parts[0] != "VTS" || parts[2] == "0" { return None; }
    let ifo = path.with_file_name(format!("VTS_{}_0.IFO", parts[1]));
    let bytes = std::fs::read(&ifo).or_else(|_| {
        std::fs::read(path.with_file_name(format!("vts_{}_0.ifo", parts[1])))
    }).ok()?;
    let tracks = crate::disc_optical::ifo::parse_vts_audio_map(&bytes).ok()?;
    let language = tracks.into_iter().find(|track| track.substream_id == id)?.track.language;
    let code = u16::from_be_bytes(language.as_bytes().try_into().ok()?);
    crate::playback::iso639_2(u64::from(code)).as_bytes().try_into().ok()
}

pub fn read(path: &Path) -> Result<Clip, String> {
    let mut header = [0u8; 12];
    let length = std::io::Read::read(
        &mut std::fs::File::open(path).map_err(|e| e.to_string())?,
        &mut header,
    )
    .map_err(|e| e.to_string())?;
    if length >= 12 && &header[..4] == b"RIFF" && &header[8..12] == b"WAVE" {
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![crate::audio_mastering::read_wave(path)?],
        });
    }
    if length >= 12
        && &header[..4] == b"FORM"
        && (&header[8..12] == b"AIFF" || &header[8..12] == b"AIFC")
    {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let tr = disc_library::audio_codecs::aiff::decode_aiff(&raw)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![s],
        });
    }
    if length >= 4 && &header[..4] == b"fLaC" {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let tr = disc_library::audio_codecs::flac::decode_flac(&raw)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![s],
        });
    }
    if length >= 4 && &header[..4] == b"OggS" {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let decoded = disc_library::audio_codecs::ogg::decode_ogg(&raw)?;
        let audio = decoded
            .into_iter()
            .map(|tr| {
                let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
                s.language = tr.language;
                s.name = tr.name;
                s
            })
            .collect();
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio,
        });
    }
    if length >= 7 && header[0] == 0xff && header[1] & 0xf0 == 0xf0 && header[1] & 0x06 == 0 {
        return read_adts(path);
    }
    if length >= 10 && &header[..3] == b"ID3" {
        let data = std::fs::read(path).map_err(|e| e.to_string())?;
        let off = skip_id3v2_prefix(&data);
        if data.len() >= off + 7
            && data[off] == 0xff
            && data[off + 1] & 0xf0 == 0xf0
            && data[off + 1] & 0x06 == 0
        {
            return Ok(Clip {
                width: 0,
                height: 0,
                fps: (0, 1),
                frames: Vec::new(),
                audio: vec![decode_adts(&data)?],
            });
        }
        if crate::media_pipeline::mp2::looks_like_mpeg_audio(&data[off..]) {
            return Ok(Clip {
                width: 0,
                height: 0,
                fps: (0, 1),
                frames: Vec::new(),
                audio: vec![pcm_from_mp2(&data)?],
            });
        }
        let tr = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&data)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![s],
        });
    }
    if length >= 4
        && header[0] == 0xff
        && (header[1] & 0xe0) == 0xe0
        && (header[1] & 0x06) == 0x02
    {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let tr = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&raw)?;
        let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
        s.language = tr.language;
        s.name = tr.name;
        return Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![s],
        });
    }
    if path.extension().is_some_and(|ext| {
        ["mov", "m4v", "m4a", "m4b", "alac", "3gp", "3g2"]
            .iter()
            .any(|alias| ext.eq_ignore_ascii_case(alias))
    }) && mp4::read_tracks(path).is_ok()
    {
        return read_mp4(path);
    }
    let detected = match source::detect(path) {
        Ok(kind) => kind,
        Err(error) => {
            if looks_like_hevc_annexb(path)? {
                return crate::legacy_footage::read_hevc_annexb(path);
            }
            let data = std::fs::read(path).map_err(|e| e.to_string())?;
            let off = skip_id3v2_prefix(&data);
            if crate::media_pipeline::mp2::looks_like_mpeg_audio(&data[off..]) {
                return Ok(Clip {
                    width: 0,
                    height: 0,
                    fps: (0, 1),
                    frames: Vec::new(),
                    audio: vec![pcm_from_mp2(&data)?],
                });
            }
            return Err(error);
        }
    };
    match detected {
        SourceKind::Mp4 => read_mp4(path),
        SourceKind::ProgramStream => read_mpeg(path, true),
        SourceKind::TransportStream => read_transport(path),
        SourceKind::Mpeg2Elementary => read_mpeg(path, false),
        SourceKind::Ac3Elementary => Ok(Clip {
            width: 0,
            height: 0,
            fps: (0, 1),
            frames: Vec::new(),
            audio: vec![pcm_from_ac3(
                &std::fs::read(path).map_err(|e| e.to_string())?,
            )?],
        }),
        kind => crate::legacy_footage::read(path).map_err(|error| {
            format!(
                "The detected {:?} source could not be decoded: {error}",
                kind
            )
        }),
    }
}

/// Recognize a raw HEVC parameter-set sequence from its NAL headers. A lone
/// MPEG start code is insufficient: the stream must begin with a VPS, then
/// carry SPS and PPS headers in that order.
fn looks_like_hevc_annexb(path: &Path) -> Result<bool, String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut buffer = Vec::with_capacity(8198);
    let mut chunk = [0u8; 8192];
    let mut first = true;
    let mut stage = 0u8;
    let mut base = 0usize;
    loop {
        let count = file.read(&mut chunk).map_err(|e| e.to_string())?;
        if count == 0 { return Ok(false); }
        buffer.extend_from_slice(&chunk[..count]);
        let mut at = 0usize;
        while at + 5 <= buffer.len() {
        let marker = if buffer[at..].starts_with(&[0, 0, 0, 1]) { 4 }
            else if buffer[at..].starts_with(&[0, 0, 1]) { 3 }
            else { at += 1; continue };
        if first && base + at > 4 {
            return Ok(false);
        }
        let nal = at + marker;
        if nal + 2 > buffer.len() {
            break;
        }
        let lead = buffer[nal];
        let follow = buffer[nal + 1];
        let valid = lead & 0x80 == 0 && (lead & 1) == 0 && follow & 0xf8 == 0 && follow & 7 != 0;
        if !valid {
            return Ok(false);
        }
        let kind = (lead >> 1) & 0x3f;
        if first {
            if kind != 32 { return Ok(false); }
            first = false;
            stage = 1;
        } else if stage == 1 && kind == 33 {
            stage = 2;
        } else if stage == 2 && kind == 34 {
            return Ok(true);
        }
        at = nal + 2;
        }
        let consumed = at.min(buffer.len().saturating_sub(5));
        buffer.drain(..consumed);
        base += consumed;
    }
}

pub fn write(path: &Path, clip: &Clip, bitrate_kbps: u32) -> Result<(), String> {
    write_with_tags(path, clip, bitrate_kbps, &MediaTags::default())
}

pub fn write_with_tags(
    path: &Path,
    clip: &Clip,
    bitrate_kbps: u32,
    tags: &MediaTags,
) -> Result<(), String> {
    write_with_audio(path, clip, bitrate_kbps, tags, None)
}

pub(crate) fn write_with_audio(
    path: &Path, clip: &Clip, bitrate_kbps: u32, tags: &MediaTags,
    compressed: Option<&[CompressedAudioTrack]>,
) -> Result<(), String> {
    if path.exists() {
        return Err("The output already exists".into());
    }
    if clip.frames.is_empty() {
        if clip.width != 0 || clip.height != 0 {
            return Err("Video has no pictures".into());
        }
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
        {
            return Err("Audio-only output must be WAV".into());
        }
        let audio = clip.audio.first().ok_or("The clip has no sound")?;
        if clip.audio.len() != 1 {
            return Err("WAV output supports one soundtrack".into());
        }
        return crate::audio_mastering::write_wave(path, audio, WaveFormat::Float32);
    }
    if clip.width < 16
        || clip.height < 16
        || clip.width % 2 != 0
        || clip.height % 2 != 0
        || clip.width > u32::MAX as usize
        || clip.height > u32::MAX as usize
    {
        return Err("H.264 requires even picture dimensions of at least 16 pixels".into());
    }
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("The picture rate is invalid".into());
    }
    let expected = clip
        .width
        .checked_mul(clip.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Picture dimensions overflow")?;
    if clip.frames.iter().any(|frame| frame.len() != expected) {
        return Err("A picture has invalid RGB24 length".into());
    }
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        return Err("Video output must be MP4".into());
    }
    for sound in if compressed.is_some() { &[][..] } else { &clip.audio[..] } {
        if !matches!(sound.channels, 1 | 2 | 6)
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
        {
            return Err("The soundtrack format is unsupported by the AAC encoder".into());
        }
        if sound.samples.iter().any(|sample| !sample.is_finite()) {
            return Err("The soundtrack contains a nonfinite sample".into());
        }
    }
    let fps = (u64::from(clip.fps.0) + u64::from(clip.fps.1) / 2) / u64::from(clip.fps.1);
    let fps = u32::try_from(fps.max(1)).map_err(|_| "Picture rate exceeds encoder range")?;
    let mut encoder = RealH264Encoder::new(clip.width, clip.height, fps, bitrate_kbps);
    let topology = active_topology();
    let mut writer =
        Mp4Writer::create(path, clip.width as u32, clip.height as u32, fps, tags, &[])?;
    writer.set_picture_rate(clip.fps.0, clip.fps.1)?;
    writer.set_video_config(encoder.avcc_record());
    let mut audio_encoders = Vec::new();
    for track in if compressed.is_some() { &[][..] } else { &clip.audio[..] } {
        let rate = if matches!(
            track.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            track.sample_rate
        } else {
            48_000
        };
        let enc = AacEncoder::new(rate, track.channels as u16, bitrate_kbps / 8);
        let index = writer.add_audio(AudioTrackSpec::aac(
            &track.name,
            track.language,
            enc.sample_rate,
            enc.channels,
            enc.audio_specific_config(),
        ));
        audio_encoders.push((index, enc));
    }
    if let Some(tracks) = compressed {
        if let Some(first) = tracks.first() {
            writer.set_video_delay_ms(first.video_delay_ms)?;
        }
        for track in tracks {
            let index = writer.add_audio(track.spec.clone());
            writer.set_audio_media_start(index, track.media_start)?;
        }
    }
    for (index, rgb) in clip.frames.iter().enumerate() {
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, clip.width, clip.height)?;
        let pts =
            (index as u128 * 1_000_000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts, index == 0);
        writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
    }
    for ((track, enc), sound) in audio_encoders.iter().zip(&clip.audio) {
        let mut pcm: Vec<i16> = sound
            .samples
            .iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        if enc.sample_rate != sound.sample_rate {
            pcm = crate::media_pipeline::aac::resample_pcm_i16(
                &pcm,
                sound.channels,
                sound.sample_rate,
                enc.sample_rate,
            );
        }
        let frame_len = 1024 * sound.channels;
        if pcm.len() % frame_len != 0 {
            pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
        }
        for sample in enc.encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
            writer.write_audio_sample(*track, &sample.data)?;
        }
    }
    if let Some(tracks) = compressed {
        for (index, track) in tracks.iter().enumerate() {
            for (sample, duration) in track.samples.iter().zip(&track.durations) {
                let mut sample = sample.clone();
                mp4::clean_aac_sample(&mut sample)?;
                writer.write_audio_sample_with_duration(index, &sample, *duration)?;
            }
        }
    }
    writer.finish()
}

/// Write a QuickTime `.mov` carrying lossless straight-alpha 32-bit RGBA PNG
/// video frames (`png ` sample entry, depth 32) and preserved audio tracks.
pub(crate) fn write_rgba_mov_with_audio(
    path: &Path,
    clip: &RgbaClip,
    bitrate_kbps: u32,
    tags: &MediaTags,
    compressed: Option<&[CompressedAudioTrack]>,
) -> Result<(), String> {
    if std::fs::symlink_metadata(path).is_ok() {
        return Err("The output already exists".into());
    }
    if clip.frames.is_empty() || clip.width == 0 || clip.height == 0 {
        return Err("Video has no pictures".into());
    }
    if clip.width > u16::MAX as usize || clip.height > u16::MAX as usize {
        return Err("Video dimensions exceed QuickTime sample entry range".into());
    }
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("The picture rate is invalid".into());
    }
    let expected = clip
        .width
        .checked_mul(clip.height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Picture dimensions overflow")?;
    if clip.frames.iter().any(|frame| frame.len() != expected) {
        return Err("A picture has invalid RGBA8 length".into());
    }
    for sound in if compressed.is_some() { &[][..] } else { &clip.audio[..] } {
        if !matches!(sound.channels, 1 | 2 | 6)
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
        {
            return Err("The soundtrack format is unsupported by the AAC encoder".into());
        }
        if sound.samples.iter().any(|sample| !sample.is_finite()) {
            return Err("The soundtrack contains a nonfinite sample".into());
        }
    }
    let fps = (u64::from(clip.fps.0) + u64::from(clip.fps.1) / 2) / u64::from(clip.fps.1);
    let fps = u32::try_from(fps.max(1)).map_err(|_| "Picture rate exceeds encoder range")?;
    let mut writer = Mp4Writer::create_exclusive(
        path,
        clip.width as u32,
        clip.height as u32,
        fps,
        tags,
        &[],
    )?;
    writer.set_brand(mp4::Mp4Brand::QuickTime);
    writer.set_picture_rate(clip.fps.0, clip.fps.1)?;
    writer.set_video_codec(*b"png ", *b"glbl", Vec::new());

    let mut audio_encoders = Vec::new();
    for track in if compressed.is_some() { &[][..] } else { &clip.audio[..] } {
        let rate = if matches!(
            track.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            track.sample_rate
        } else {
            48_000
        };
        let enc = AacEncoder::new(rate, track.channels as u16, bitrate_kbps / 8);
        let index = writer.add_audio(AudioTrackSpec::aac(
            &track.name,
            track.language,
            enc.sample_rate,
            enc.channels,
            enc.audio_specific_config(),
        ));
        audio_encoders.push((index, enc));
    }
    if let Some(tracks) = compressed {
        if let Some(first) = tracks.first() {
            writer.set_video_delay_ms(first.video_delay_ms)?;
        }
        for track in tracks {
            let index = writer.add_audio(track.spec.clone());
            writer.set_audio_media_start(index, track.media_start)?;
        }
    }
    for rgba in &clip.frames {
        let png = crate::color_scopes::encode_rgba8_png(
            clip.width as u32,
            clip.height as u32,
            rgba,
        )?;
        writer.write_video_sample(&png, true)?;
    }
    for ((track, enc), sound) in audio_encoders.iter().zip(&clip.audio) {
        let mut pcm: Vec<i16> = sound
            .samples
            .iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        if enc.sample_rate != sound.sample_rate {
            pcm = crate::media_pipeline::aac::resample_pcm_i16(
                &pcm,
                sound.channels,
                sound.sample_rate,
                enc.sample_rate,
            );
        }
        let frame_len = 1024 * sound.channels;
        if pcm.len() % frame_len != 0 {
            pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
        }
        for sample in enc.encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
            writer.write_audio_sample(*track, &sample.data)?;
        }
    }
    if let Some(tracks) = compressed {
        for (index, track) in tracks.iter().enumerate() {
            for (sample, duration) in track.samples.iter().zip(&track.durations) {
                let mut sample = sample.clone();
                mp4::clean_aac_sample(&mut sample)?;
                writer.write_audio_sample_with_duration(index, &sample, *duration)?;
            }
        }
    }
    writer.finish()
}

/// Write a Matroska `.mkv` carrying lossless RFC 9043 FFV1 Version 3 YUVA444p
/// video frames (`V_FFV1`, `alpha_plane = 1`, `AlphaMode = 1`) and preserved
/// audio tracks.
pub(crate) fn write_rgba_mkv_with_audio(
    path: &Path,
    clip: &RgbaClip,
    bitrate_kbps: u32,
    compressed: Option<&[CompressedAudioTrack]>,
) -> Result<(), String> {
    use crate::media_pipeline::{
        ffv1::Ffv1Encoder,
        mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter},
        profile::Colour,
    };
    if std::fs::symlink_metadata(path).is_ok() {
        return Err("The output already exists".into());
    }
    if clip.frames.is_empty() || clip.width == 0 || clip.height == 0 {
        return Err("Video has no pictures".into());
    }
    if clip.width > u32::MAX as usize || clip.height > u32::MAX as usize {
        return Err("Video dimensions exceed Matroska range".into());
    }
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("The picture rate is invalid".into());
    }
    let expected = clip
        .width
        .checked_mul(clip.height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Picture dimensions overflow")?;
    if clip.frames.iter().any(|frame| frame.len() != expected) {
        return Err("A picture has invalid RGBA8 length".into());
    }
    for sound in if compressed.is_some() { &[][..] } else { &clip.audio[..] } {
        if !matches!(sound.channels, 1 | 2 | 6)
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
        {
            return Err("The soundtrack format is unsupported by the AAC encoder".into());
        }
        if sound.samples.iter().any(|sample| !sample.is_finite()) {
            return Err("The soundtrack contains a nonfinite sample".into());
        }
    }

    let mut encoder = Ffv1Encoder::new_yuva444p(clip.width, clip.height);
    let default_duration_ns =
        (u128::from(clip.fps.1) * 1_000_000_000 / u128::from(clip.fps.0)) as u64;
    let colour = Colour {
        primaries: Some("bt709".into()),
        transfer: Some("bt709".into()),
        space: Some("bt709".into()),
        range: Some("pc".into()),
    };
    let mut specs = vec![MkvTrackSpec {
        track_number: 1,
        codec_id: "V_FFV1".into(),
        codec_private: encoder.codec_private.clone(),
        language: *b"und",
        name: String::new(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: clip.width as u32,
            height: clip.height as u32,
            default_duration_ns,
            colour,
            bits_per_channel: 8,
        },
    }];

    let mut audio_encoders = Vec::new();
    if let Some(tracks) = compressed {
        for (idx, track) in tracks.iter().enumerate() {
            let codec_private = match &track.spec.codec {
                mp4::AudioCodec::Aac {
                    audio_specific_config,
                } => audio_specific_config.to_vec(),
                mp4::AudioCodec::Alac { magic_cookie } => magic_cookie.clone(),
                mp4::AudioCodec::Ac3 => Vec::new(),
            };
            specs.push(MkvTrackSpec {
                track_number: 2 + idx as u64,
                codec_id: "A_AAC".into(),
                codec_private,
                language: track.spec.language_iso639_2,
                name: track.spec.name.clone(),
                default_track: idx == 0,
                kind: MkvTrackKind::Audio {
                    sample_rate: track.spec.sample_rate,
                    channels: track.spec.channels,
                },
            });
        }
    } else {
        for (idx, track) in clip.audio.iter().enumerate() {
            let rate = if matches!(
                track.sample_rate,
                32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
            ) {
                track.sample_rate
            } else {
                48_000
            };
            let enc = AacEncoder::new(rate, track.channels as u16, bitrate_kbps / 8);
            specs.push(MkvTrackSpec {
                track_number: 2 + idx as u64,
                codec_id: "A_AAC".into(),
                codec_private: enc.audio_specific_config().to_vec(),
                language: track.language,
                name: track.name.clone(),
                default_track: idx == 0,
                kind: MkvTrackKind::Audio {
                    sample_rate: enc.sample_rate,
                    channels: enc.channels,
                },
            });
            audio_encoders.push((2 + idx as u64, enc));
        }
    }

    let mut mkv = MkvWriter::create(path, "", &specs)?;
    let pixel_count = clip.width * clip.height;
    let mut y_plane = vec![0u8; pixel_count];
    let mut u_plane = vec![0u8; pixel_count];
    let mut v_plane = vec![0u8; pixel_count];
    let mut a_plane = vec![0u8; pixel_count];
    for (index, rgba) in clip.frames.iter().enumerate() {
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            let r = f64::from(px[0]) / 255.0;
            let g = f64::from(px[1]) / 255.0;
            let b = f64::from(px[2]) / 255.0;
            let y = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
            let cb = ((b - y) / 1.8556 + 0.5).clamp(0.0, 1.0);
            let cr = ((r - y) / 1.5748 + 0.5).clamp(0.0, 1.0);
            y_plane[i] = (y * 255.0).round().clamp(0.0, 255.0) as u8;
            u_plane[i] = (cb * 255.0).round().clamp(0.0, 255.0) as u8;
            v_plane[i] = (cr * 255.0).round().clamp(0.0, 255.0) as u8;
            a_plane[i] = px[3];
        }
        let packet = encoder.encode_yuva444p(&y_plane, &u_plane, &v_plane, &a_plane);
        let pts_ms =
            (index as u128 * 1000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
        mkv.write_block(1, pts_ms, true, &packet)?;
    }

    if let Some(tracks) = compressed {
        for (idx, track) in tracks.iter().enumerate() {
            let track_num = 2 + idx as u64;
            let rate = u128::from(track.spec.sample_rate.max(1));
            let mut ticks = 0u128;
            for (sample, duration) in track.samples.iter().zip(&track.durations) {
                let mut sample = sample.clone();
                mp4::clean_aac_sample(&mut sample)?;
                let pts_ms = (ticks * 1000 / rate) as u64;
                mkv.write_block(track_num, pts_ms, true, &sample)?;
                ticks += u128::from(*duration);
            }
        }
    } else {
        for ((track_num, enc), sound) in audio_encoders.iter().zip(&clip.audio) {
            let mut pcm: Vec<i16> = sound
                .samples
                .iter()
                .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                .collect();
            if enc.sample_rate != sound.sample_rate {
                pcm = crate::media_pipeline::aac::resample_pcm_i16(
                    &pcm,
                    sound.channels,
                    sound.sample_rate,
                    enc.sample_rate,
                );
            }
            let frame_len = 1024 * sound.channels;
            if pcm.len() % frame_len != 0 {
                pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
            }
            let rate = u128::from(enc.sample_rate.max(1));
            let mut ticks = 0u128;
            for sample in enc.encode_pcm(&pcm, 0) {
                let pts_ms = (ticks * 1000 / rate) as u64;
                mkv.write_block(*track_num, pts_ms, true, &sample.data)?;
                ticks += sample.samples_per_channel as u128;
            }
        }
    }

    let total_duration_ms =
        (clip.frames.len() as u128 * 1000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
    mkv.finish(Some(total_duration_ms))
}

/// Incremental in-process MP4 writer for capture and replay operations.
/// Pictures are encoded on arrival; only an incomplete AAC audio frame is retained.
pub struct MovieSink {
    writer: Mp4Writer,
    encoder: RealH264Encoder,
    topology: ComputeTopology,
    width: usize,
    height: usize,
    fps: (u32, u32),
    frame_index: u64,
    audio_stream: Option<AacPcmStream>,
    audio_track: Option<usize>,
    audio_channels: usize,
    input_rate: u32,
    output_rate: u32,
    last_input: Vec<f32>,
    input_frames: u64,
    output_frames: u64,
    audio_samples_pushed: u64,
}

impl MovieSink {
    pub fn create(
        path: &Path,
        width: usize,
        height: usize,
        fps: (u32, u32),
        bitrate_kbps: u32,
        audio_format: Option<(u32, usize)>,
    ) -> Result<Self, String> {
        if path.exists() {
            return Err("The output already exists".into());
        }
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
        {
            return Err("Movie output must be MP4".into());
        }
        if width < 16
            || height < 16
            || width % 2 != 0
            || height % 2 != 0
            || width > u32::MAX as usize
            || height > u32::MAX as usize
        {
            return Err("H.264 requires even picture dimensions of at least 16 pixels".into());
        }
        if fps.0 == 0 || fps.1 == 0 || bitrate_kbps == 0 {
            return Err("Invalid picture rate or bitrate".into());
        }
        if let Some((rate, channels)) = audio_format {
            if !matches!(channels, 1 | 2 | 6) || rate == 0 {
                return Err("The audio format is unsupported by the AAC encoder".into());
            }
        }
        let rounded = (u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1);
        let rounded =
            u32::try_from(rounded.max(1)).map_err(|_| "Picture rate exceeds encoder range")?;
        let encoder = RealH264Encoder::new(width, height, rounded, bitrate_kbps);
        let mut writer = Mp4Writer::create(
            path,
            width as u32,
            height as u32,
            rounded,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_picture_rate(fps.0, fps.1)?;
        writer.set_video_config(encoder.avcc_record());
        let audio_encoder = audio_format.map(|(rate, channels)| {
            let output_rate = if matches!(rate, 32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000)
            {
                rate
            } else {
                48_000
            };
            AacEncoder::new(output_rate, channels as u16, bitrate_kbps / 8)
        });
        let output_rate = audio_encoder
            .as_ref()
            .map_or(0, |encoder| encoder.sample_rate);
        let audio_track = audio_encoder.as_ref().map(|enc| {
            writer.add_audio(AudioTrackSpec::aac(
                "Sound",
                *b"und",
                enc.sample_rate,
                enc.channels,
                enc.audio_specific_config(),
            ))
        });
        Ok(Self {
            writer,
            encoder,
            topology: active_topology(),
            width,
            height,
            fps,
            frame_index: 0,
            audio_stream: audio_encoder.map(AacPcmStream::new),
            audio_track,
            audio_channels: audio_format.map_or(0, |(_, channels)| channels),
            input_rate: audio_format.map_or(0, |(rate, _)| rate),
            output_rate,
            last_input: Vec::new(),
            input_frames: 0,
            output_frames: 0,
            audio_samples_pushed: 0,
        })
    }

    pub fn push_bgra(&mut self, frame: &[u8]) -> Result<(), String> {
        let pixels = self
            .width
            .checked_mul(self.height)
            .ok_or("Picture dimensions overflow")?;
        if frame.len() != pixels.checked_mul(4).ok_or("Picture dimensions overflow")? {
            return Err("A picture has invalid BGRA length".into());
        }
        let mut rgb = Vec::with_capacity(pixels * 3);
        for pixel in frame.chunks_exact(4) {
            rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
        }
        let (y, u, v) = color::rgb24_to_yuv420p(&rgb, self.width, self.height)?;
        let pts = (u128::from(self.frame_index) * 1_000_000 * u128::from(self.fps.1)
            / u128::from(self.fps.0)) as u64;
        let (sample, _) =
            self.encoder
                .encode_yuv420p(&self.topology, &y, &u, &v, pts, self.frame_index == 0);
        self.writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)?;
        self.frame_index += 1;
        Ok(())
    }

    pub fn push_audio(&mut self, samples: &[f32]) -> Result<(), String> {
        let stream = self
            .audio_stream
            .as_mut()
            .ok_or("No audio track was declared")?;
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err("The soundtrack contains a nonfinite sample".into());
        }
        if samples.len() % self.audio_channels != 0 {
            return Err("Audio samples are not channel-aligned".into());
        }
        let pcm: Vec<i16> = if self.input_rate == self.output_rate {
            samples
                .iter()
                .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                .collect()
        } else {
            let mut converted = Vec::new();
            for frame in samples.chunks_exact(self.audio_channels) {
                let index = u128::from(self.input_frames);
                while u128::from(self.output_frames) * u128::from(self.input_rate)
                    <= index * u128::from(self.output_rate)
                {
                    let phase = u128::from(self.output_frames) * u128::from(self.input_rate);
                    let fraction = if self.input_frames == 0 {
                        1.0
                    } else {
                        (phase - (index - 1) * u128::from(self.output_rate)) as f64
                            / f64::from(self.output_rate)
                    };
                    for channel in 0..self.audio_channels {
                        let previous = self
                            .last_input
                            .get(channel)
                            .copied()
                            .unwrap_or(frame[channel]);
                        let value = f64::from(previous) * (1.0 - fraction)
                            + f64::from(frame[channel]) * fraction;
                        converted.push((value.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                    }
                    self.output_frames += 1;
                }
                self.last_input.clear();
                self.last_input.extend_from_slice(frame);
                self.input_frames += 1;
            }
            converted
        };
        for sample in stream.push(&pcm) {
            let track = self.audio_track.ok_or("No audio track was declared")?;
            self.writer
                .set_audio_frame_samples(track, sample.samples_per_channel as u32);
            self.writer.write_audio_sample(track, &sample.data)?;
        }
        self.audio_samples_pushed += (pcm.len() / self.audio_channels.max(1)) as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), String> {
        if self.frame_index == 0 {
            return Err("The movie contains no pictures".into());
        }
        if self.audio_stream.is_some() && self.audio_samples_pushed == 0 && self.audio_channels > 0 {
            let rate = u128::from(self.input_rate.max(48_000));
            let silent_frames = ((u128::from(self.frame_index)
                * rate
                * u128::from(self.fps.1.max(1)))
                / u128::from(self.fps.0.max(1)))
            .max(1024) as usize;
            let silence = vec![0.0f32; silent_frames * self.audio_channels];
            self.push_audio(&silence)?;
        }
        if let Some(stream) = self.audio_stream.as_mut() {
            for sample in stream.finish() {
                let track = self.audio_track.ok_or("No audio track was declared")?;
                self.writer
                    .set_audio_frame_samples(track, sample.samples_per_channel as u32);
                self.writer.write_audio_sample(track, &sample.data)?;
            }
        }
        self.writer.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::types::MemoryPolicy;

    #[test]
    fn raw_hevc_signature_requires_ordered_parameter_sets() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(format!("hevc-signature-{}.bin", std::process::id()));
        let mut parameter_sets = vec![0, 0, 0, 1, 0x40, 1, 0x11];
        parameter_sets.extend(std::iter::repeat_n(0x55, (1 << 20) + 16));
        parameter_sets.extend([0, 0, 1, 0x42, 1, 0x22]);
        parameter_sets.extend(std::iter::repeat_n(0x55, 9000));
        parameter_sets.extend([0, 0, 1, 0x44, 1, 0x33]);
        std::fs::write(&path, parameter_sets).unwrap();
        assert!(looks_like_hevc_annexb(&path).unwrap());
        std::fs::write(&path, [0, 0, 1, 0xb3, 0x20, 0x18, 0x13, 0, 0, 1, 0xb8]).unwrap();
        assert!(!looks_like_hevc_annexb(&path).unwrap());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn movie_preserves_all_audio_tracks_and_order() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = dir.join(format!("multitrack-{stamp}.mp4"));
        let mut french = Soundtrack::new(48_000, 2, vec![0.1; 4096 * 2]);
        french.language = *b"fra";
        french.name = "French".into();
        let mut english = Soundtrack::new(48_000, 2, vec![0.2; 4096 * 2]);
        english.language = *b"eng";
        english.name = "English".into();
        let mut commentary = Soundtrack::new(48_000, 2, vec![0.3; 4096 * 2]);
        commentary.language = *b"eng";
        commentary.name = "English commentary".into();
        let mut spanish = Soundtrack::new(48_000, 2, vec![0.4; 4096 * 2]);
        spanish.language = *b"spa";
        spanish.name = "Spanish".into();
        let clip = Clip {
            width: 16,
            height: 16,
            fps: (25, 1),
            frames: vec![vec![90; 16 * 16 * 3]],
            audio: vec![french, commentary, spanish, english],
        };
        write(&path, &clip, 500).unwrap();
        let tracks = mp4::read_tracks(&path).unwrap();
        let sound: Vec<_> = tracks.iter().filter(|track| &track.handler == b"soun").collect();
        assert_eq!(sound.len(), 4);
        assert_eq!(sound[0].language, *b"eng");
        assert_eq!(sound[0].name, "English");
        assert!(sound[0].enabled);
        assert!(!sound[1].enabled);
        assert_eq!(sound.iter().map(|track| track.name.as_str()).collect::<Vec<_>>(),
            ["English", "English commentary", "French", "Spanish"]);
        assert!(sound.iter().all(|track| track.alternate_group == 1));
        assert!(sound.iter().skip(1).all(|track| !track.enabled));
        let reopened = read(&path).unwrap();
        assert_eq!(reopened.audio.len(), 4);
        assert_eq!(reopened.audio[2].language, *b"fra");
        assert_eq!(reopened.audio[2].name, "French");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn avc_ac3_clip_decodes_with_sound() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("footage-avc-ac3.mp4");
        let mut encoder = RealH264Encoder::new(16, 16, 25, 400);
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut writer = Mp4Writer::create(&path, 16, 16, 25, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(encoder.avcc_record());
        let audio_track = writer.add_audio(AudioTrackSpec::ac3("Sound", *b"und", 48_000, 2));
        for index in 0..4 {
            let y = vec![64 + index * 24; 16 * 16];
            let u = vec![128; 8 * 8];
            let v = vec![128; 8 * 8];
            let (picture, _) =
                encoder.encode_yuv420p(&topology, &y, &u, &v, index as u64 * 40_000, index == 0);
            writer
                .write_video_sample(&picture.avcc_sample, picture.keyframe)
                .unwrap();
        }
        let ac3 = ac3::generate_ac3_stream(4, ac3::Ac3Role::Main);
        for frame in ac3::split_syncframes(&ac3).frames {
            writer.set_audio_frame_samples(audio_track, 1536);
            writer.write_audio_sample(audio_track, &frame).unwrap();
        }
        writer.finish().unwrap();
        let clip = read(&path).unwrap();
        assert_eq!((clip.width, clip.height, clip.frames.len()), (16, 16, 4));
        assert_eq!(
            clip.audio.first().map(|a| (a.sample_rate, a.channels)),
            Some((48_000, 2))
        );
        assert!(clip
            .audio.first().unwrap()
            .samples
            .iter()
            .any(|sample| sample.abs() > 0.0001));
    }

    #[test]
    fn encoded_movie_reopens_with_sound_and_fractional_rate() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = dir.join(format!("footage-roundtrip-{stamp}.mp4"));
        let audio = Soundtrack::new(
            48_000,
            2,
            (0..4096 * 2)
                .map(|index| ((index / 2) as f32 * 0.06).sin() * 0.3)
                .collect(),
        );
        let clip = Clip {
            width: 16,
            height: 16,
            fps: (30_000, 1001),
            frames: (0..4)
                .map(|index| vec![index * 48 + 20; 16 * 16 * 3])
                .collect(),
            audio: vec![audio],
        };
        write(&path, &clip, 500).unwrap();
        let reopened = read(&path).unwrap();
        assert_eq!(
            (reopened.width, reopened.height, reopened.frames.len()),
            (16, 16, 4)
        );
        assert_eq!(reopened.fps, (30_000, 1001));
        assert_eq!(
            reopened.audio.first().map(|a| (a.sample_rate, a.channels)),
            Some((48_000, 2))
        );
        assert!(reopened
            .audio.first().unwrap()
            .samples
            .iter()
            .any(|sample| sample.abs() > 0.001));
    }

    #[test]
    fn streaming_movie_keeps_audio_across_chunk_boundaries() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = dir.join(format!("footage-stream-{stamp}.mp4"));
        let mut sink = MovieSink::create(&path, 16, 16, (25, 1), 500, Some((48_000, 2))).unwrap();
        for _ in 0..3 {
            sink.push_bgra(&vec![60; 16 * 16 * 4]).unwrap();
        }
        let audio: Vec<f32> = (0..4096 * 2)
            .map(|index| ((index / 2) as f32 * 0.03).sin() * 0.25)
            .collect();
        for chunk in audio.chunks(300) {
            sink.push_audio(chunk).unwrap();
        }
        sink.finish().unwrap();
        let clip = read(&path).unwrap();
        assert_eq!(clip.frames.len(), 3);
        assert!(clip
            .audio.first().unwrap()
            .samples
            .iter()
            .any(|sample| sample.abs() > 0.001));
    }

    #[test]
    fn audio_only_iso_track_decodes() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let movie = dir.join(format!("footage-audio-source-{stamp}.mp4"));
        let sound = Soundtrack::new(
            48_000,
            2,
            (0..4096 * 2)
                .map(|index| ((index / 2) as f32 * 0.05).sin() * 0.25)
                .collect(),
        );
        let clip = Clip {
            width: 16,
            height: 16,
            fps: (25, 1),
            frames: vec![vec![90; 16 * 16 * 3]],
            audio: vec![sound],
        };
        write(&movie, &clip, 500).unwrap();
        let mut bytes = std::fs::read(&movie).unwrap();
        let handler = bytes
            .windows(4)
            .position(|window| window == b"vide")
            .unwrap();
        bytes[handler..handler + 4].copy_from_slice(b"hint");
        let audio_only = dir.join(format!("footage-audio-only-{stamp}.m4a"));
        std::fs::write(&audio_only, bytes).unwrap();
        let decoded = read(&audio_only).unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.frames.len()),
            (0, 0, 0)
        );
        assert!(decoded
            .audio.first().unwrap()
            .samples
            .iter()
            .any(|sample| sample.abs() > 0.001));
    }

    #[test]
    fn aac_transport_frames_decode() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = dir.join(format!("footage-aac-{stamp}.aac"));
        let pcm: Vec<i16> = (0..4096 * 2)
            .map(|index| ((index / 2) as f32 * 0.04).sin().mul_add(9000.0, 0.0) as i16)
            .collect();
        let encoded = AacEncoder::new(48_000, 2, 128).encode_pcm(&pcm, 0);
        let mut bytes = Vec::new();
        for sample in encoded {
            let length = sample.data.len() + 7;
            assert!(length < 8192);
            bytes.extend_from_slice(&[
                0xff,
                0xf1,
                (1 << 6) | (3 << 2),
                (2 << 6) | ((length >> 11) as u8 & 3),
                (length >> 3) as u8,
                ((length as u8 & 7) << 5) | 0x1f,
                0xfc,
            ]);
            bytes.extend_from_slice(&sample.data);
        }
        std::fs::write(&path, bytes).unwrap();
        let decoded = read(&path).unwrap();
        assert_eq!(
            decoded
                .audio
                .first()
                .map(|track| (track.sample_rate, track.channels)),
            Some((48_000, 2))
        );
        assert!(decoded
            .audio.first().unwrap()
            .samples
            .iter()
            .any(|sample| sample.abs() > 0.001));
    }

    #[test]
    fn movie_reads_sample_durations_and_display_order() {
        let dir = Path::new("bloat/tmp");
        std::fs::create_dir_all(dir).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = dir.join(format!("footage-timing-{stamp}.mp4"));
        let mut encoder = RealH264Encoder::new(16, 16, 25, 800);
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut writer = Mp4Writer::create(&path, 16, 16, 25, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(encoder.avcc_record());
        for (index, level) in [40u8, 90, 140, 200].into_iter().enumerate() {
            let (sample, _) = encoder.encode_yuv420p(
                &topology,
                &vec![level; 256],
                &vec![128; 64],
                &vec![128; 64],
                index as u64 * 40_000,
                index == 0,
            );
            writer
                .write_video_sample_at(&sample.avcc_sample, sample.keyframe, [0, 4, -2, -1][index])
                .unwrap();
        }
        writer
            .set_video_durations(&[1000, 2000, 3000, 4000])
            .unwrap();
        writer.finish().unwrap();
        let clip = read(&path).unwrap();
        assert_eq!(clip.fps, (10, 1));
        assert_eq!(clip.frames.len(), 4);
        let mean = |frame: &[u8]| {
            frame
                .iter()
                .step_by(3)
                .map(|value| u64::from(*value))
                .sum::<u64>()
        };
        assert!(mean(&clip.frames[1]) > mean(&clip.frames[2]));
    }
}
