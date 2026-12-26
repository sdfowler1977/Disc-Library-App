//! In-process Matroska muxing for encoded pictures and lossless sound.
use crate::{
    footage::Clip,
    media_pipeline::{color, compute::ComputeTopology, h264::RealH264Encoder, types::MemoryPolicy},
};
use std::{
    fs::OpenOptions,
    io::{Seek, SeekFrom, Write},
    path::Path,
};

fn size(mut n: u64) -> Result<Vec<u8>, String> {
    for width in 1..=8 {
        if n < ((1u64 << (7 * width)) - 1) {
            let mut out = vec![0; width];
            for byte in out.iter_mut().rev() {
                *byte = n as u8;
                n >>= 8;
            }
            out[0] |= 1 << (8 - width);
            return Ok(out);
        }
    }
    Err("Matroska element exceeds format size".into())
}

fn element(id: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(id.len() + 8 + data.len());
    out.extend_from_slice(id);
    out.extend_from_slice(&size(data.len() as u64)?);
    out.extend_from_slice(data);
    Ok(out)
}

fn uint(id: &[u8], number: u64) -> Result<Vec<u8>, String> {
    let bytes = number.to_be_bytes();
    let start = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    element(id, &bytes[start..])
}

fn child(parent: &mut Vec<u8>, id: &[u8], data: &[u8]) -> Result<(), String> {
    parent.extend(element(id, data)?);
    Ok(())
}

fn block(track: u8, relative_ms: i16, keyframe: bool, data: &[u8]) -> Result<Vec<u8>, String> {
    let mut body = Vec::with_capacity(data.len() + 4);
    body.push(0x80 | track);
    body.extend_from_slice(&relative_ms.to_be_bytes());
    body.push(if keyframe { 0x80 } else { 0 });
    body.extend_from_slice(data);
    element(&[0xA3], &body)
}

/// Write H.264 pictures and IEEE float PCM sound without external codecs.
pub fn write(
    path: &Path,
    clip: &Clip,
    bitrate_kbps: u32,
    tags: &crate::media_pipeline::types::MediaTags,
) -> Result<(), String> {
    if clip.frames.is_empty() {
        return Err("Matroska needs video pictures".into());
    }
    if clip.width < 16 || clip.height < 16 || clip.width % 2 != 0 || clip.height % 2 != 0 {
        return Err("H.264 requires even picture dimensions of at least 16 pixels".into());
    }
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("Invalid picture rate".into());
    }
    let frame_bytes = clip
        .width
        .checked_mul(clip.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Picture size overflow")?;
    if clip.frames.iter().any(|frame| frame.len() != frame_bytes) {
        return Err("Picture size mismatch".into());
    }
    for sound in &clip.audio {
        if sound.sample_rate == 0
            || sound.channels == 0
            || sound.samples.len() % sound.channels != 0
            || sound.samples.iter().any(|s| !s.is_finite())
        {
            return Err("Invalid PCM soundtrack".into());
        }
    }
    let fps = ((u64::from(clip.fps.0) + u64::from(clip.fps.1) / 2) / u64::from(clip.fps.1)).max(1);
    let fps = u32::try_from(fps).map_err(|_| "Picture rate exceeds encoder range")?;
    let mut encoder = RealH264Encoder::new(clip.width, clip.height, fps, bitrate_kbps);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);

    let mut ebml = Vec::new();
    ebml.extend(uint(&[0x42, 0x86], 1)?); // EBMLVersion.
    ebml.extend(uint(&[0x42, 0xF7], 1)?); // EBMLReadVersion.
    ebml.extend(uint(&[0x42, 0xF2], 4)?); // EBMLMaxIDLength.
    ebml.extend(uint(&[0x42, 0xF3], 8)?); // EBMLMaxSizeLength.
    child(&mut ebml, &[0x42, 0x82], b"matroska")?;
    ebml.extend(uint(&[0x42, 0x87], 4)?);
    ebml.extend(uint(&[0x42, 0x85], 2)?);

    let mut info = uint(&[0x2A, 0xD7, 0xB1], 1_000_000)?; // Millisecond timecodes.
    if !tags.title.is_empty() {
        child(&mut info, &[0x7B, 0xA9], tags.title.as_bytes())?;
    }
    child(&mut info, &[0x4D, 0x80], b"media")?;
    child(&mut info, &[0x57, 0x41], b"media")?;
    let duration_ms =
        clip.frames.len() as f64 * 1000.0 * f64::from(clip.fps.1) / f64::from(clip.fps.0);
    child(&mut info, &[0x44, 0x89], &duration_ms.to_be_bytes())?;
    let mut video = Vec::new();
    video.extend(uint(&[0xB0], clip.width as u64)?);
    video.extend(uint(&[0xBA], clip.height as u64)?);
    let mut video_track = Vec::new();
    video_track.extend(uint(&[0xD7], 1)?);
    video_track.extend(uint(&[0x73, 0xC5], 1)?);
    video_track.extend(uint(&[0x83], 1)?);
    child(&mut video_track, &[0x86], b"V_MPEG4/ISO/AVC")?;
    child(&mut video_track, &[0x63, 0xA2], &encoder.avcc_record())?;
    child(&mut video_track, &[0xE0], &video)?;
    let mut tracks = element(&[0xAE], &video_track)?;
    for (index, sound) in clip.audio.iter().enumerate() {
        let number = 2 + index;
        let mut audio = Vec::new();
        child(
            &mut audio,
            &[0xB5],
            &(sound.sample_rate as f64).to_be_bytes(),
        )?;
        audio.extend(uint(&[0x9F], sound.channels as u64)?);
        audio.extend(uint(&[0x62, 0x64], 32)?);
        let mut track = Vec::new();
        track.extend(uint(&[0xD7], number as u64)?);
        track.extend(uint(&[0x73, 0xC5], number as u64)?);
        track.extend(uint(&[0x83], 2)?);
        child(&mut track, &[0x22, 0xB5, 0x9C], &sound.language)?;
        if !sound.name.is_empty() {
            child(&mut track, &[0x53, 0x6E], sound.name.as_bytes())?;
        }
        child(&mut track, &[0x86], b"A_PCM/FLOAT/IEEE")?;
        child(&mut track, &[0xE1], &audio)?;
        tracks.extend(element(&[0xAE], &track)?);
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    file.write_all(&element(&[0x1A, 0x45, 0xDF, 0xA3], &ebml)?)
        .map_err(|e| e.to_string())?;
    let segment_size_at = file.stream_position().map_err(|e| e.to_string())? + 4;
    file.write_all(&[0x18, 0x53, 0x80, 0x67, 0x01, 0, 0, 0, 0, 0, 0, 0])
        .map_err(|e| e.to_string())?;
    file.write_all(&element(&[0x15, 0x49, 0xA9, 0x66], &info)?)
        .map_err(|e| e.to_string())?;
    file.write_all(&element(&[0x16, 0x54, 0xAE, 0x6B], &tracks)?)
        .map_err(|e| e.to_string())?;

    let mut tag = element(&[0x63, 0xC0], &[])?;
    for (field, value) in [
        ("TITLE", Some(tags.title.clone()).filter(|v| !v.is_empty())),
        ("DATE_RELEASED", tags.year.map(|v| v.to_string())),
        ("SEASON", tags.season.map(|v| v.to_string())),
        ("EPISODE", tags.episode.map(|v| v.to_string())),
    ] {
        if let Some(value) = value {
            let mut simple = element(&[0x45, 0xA3], field.as_bytes())?;
            child(&mut simple, &[0x44, 0x87], value.as_bytes())?;
            child(&mut tag, &[0x67, 0xC8], &simple)?;
        }
    }
    if !tags.title.is_empty()
        || tags.year.is_some()
        || tags.season.is_some()
        || tags.episode.is_some()
    {
        let catalog = element(&[0x73, 0x73], &tag)?;
        file.write_all(&element(&[0x12, 0x54, 0xC3, 0x67], &catalog)?)
            .map_err(|e| e.to_string())?;
    }
    let mut audio_offsets = vec![0usize; clip.audio.len()];
    for (index, rgb) in clip.frames.iter().enumerate() {
        let time_ms =
            (index as u128 * 1000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
        let mut cluster = uint(&[0xE7], time_ms)?;
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, clip.width, clip.height)?;
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, time_ms * 1000, index == 0);
        cluster.extend(block(1, 0, sample.keyframe, &sample.avcc_sample)?);
        let end_ms = ((index + 1) as u128 * 1000 * u128::from(clip.fps.1)
            / u128::from(clip.fps.0)) as u64;
        for (track, sound) in clip.audio.iter().enumerate() {
            let end = ((end_ms as u128 * u128::from(sound.sample_rate) / 1000) as usize)
                .saturating_mul(sound.channels)
                .min(sound.samples.len());
            if end > audio_offsets[track] {
                let mut pcm = Vec::with_capacity((end - audio_offsets[track]) * 4);
                for sample in &sound.samples[audio_offsets[track]..end] {
                    pcm.extend_from_slice(&sample.to_le_bytes());
                }
                cluster.extend(block((2 + track) as u8, 0, true, &pcm)?);
                audio_offsets[track] = end;
            }
        }
        file.write_all(&element(&[0x1F, 0x43, 0xB6, 0x75], &cluster)?)
            .map_err(|e| e.to_string())?;
    }
    let mut tail = Vec::new();
    for (track, sound) in clip.audio.iter().enumerate() {
        if audio_offsets[track] < sound.samples.len() {
            let mut pcm = Vec::with_capacity((sound.samples.len() - audio_offsets[track]) * 4);
            for sample in &sound.samples[audio_offsets[track]..] {
                pcm.extend_from_slice(&sample.to_le_bytes());
            }
            tail.extend(block((2 + track) as u8, 0, true, &pcm)?);
        }
    }
    if !tail.is_empty() {
        let time_ms = (clip.frames.len() as u128 * 1000 * u128::from(clip.fps.1)
            / u128::from(clip.fps.0)) as u64;
        let mut cluster = uint(&[0xE7], time_ms)?;
        cluster.extend(tail);
        file.write_all(&element(&[0x1F, 0x43, 0xB6, 0x75], &cluster)?)
            .map_err(|e| e.to_string())?;
    }
    let end = file.stream_position().map_err(|e| e.to_string())?;
    let bytes = end
        .checked_sub(segment_size_at + 8)
        .ok_or("Matroska segment length overflow")?;
    if bytes >= 0x00FF_FFFF_FFFF_FFFF {
        return Err("Matroska segment exceeds format size".into());
    }
    let mut size_bytes = bytes.to_be_bytes();
    size_bytes[0] |= 1;
    file.seek(SeekFrom::Start(segment_size_at))
        .map_err(|e| e.to_string())?;
    file.write_all(&size_bytes).map_err(|e| e.to_string())?;
    file.flush().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_mastering::Soundtrack;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn video_and_pcm_roundtrip() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join(format!(
            "matroska-{}-{}.mkv",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let frames = vec![vec![80u8; 16 * 16 * 3], vec![120u8; 16 * 16 * 3]];
        let samples = (0..640)
            .map(|i| (i as f32 / 640.0) - 0.5)
            .collect::<Vec<_>>();
        let clip = Clip {
            width: 16,
            height: 16,
            fps: (25, 1),
            frames,
            audio: vec![Soundtrack::new(8_000, 1, samples.clone())],
        };
        write(&path, &clip, 400, &crate::media_pipeline::types::MediaTags::default()).unwrap();
        assert!(std::fs::metadata(&path).unwrap().len() > 100);
        let decoded = crate::legacy_footage::read(&path).unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.frames.len()),
            (16, 16, 2)
        );
        assert_eq!(decoded.audio[0].samples, samples);
        let imported = crate::footage::read(&path).unwrap();
        assert_eq!(imported.audio.len(), 1);
        assert_eq!(imported.audio[0].samples, samples);
        let rejected = path.with_extension("out.mkv");
        assert!(!rejected.exists());
        assert!(crate::footage::write(&rejected, &clip, 400).is_err());
        assert!(!rejected.exists());
        let mp4 = path.with_extension("mp4");
        crate::footage::write(&mp4, &clip, 400).unwrap();
        let reopened = crate::footage::read(&mp4).unwrap();
        assert_eq!(reopened.frames.len(), clip.frames.len());
        assert_eq!(reopened.audio.len(), 1);
    }
}
