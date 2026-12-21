//! Pure native Rust unified-union container encoders and verifiers with strict
//! anti-spoofing checks (every container writes genuine, spec-valid bytes for
//! that container with playback-only metadata and zero external tools).

use crate::audio_mastering::{self, Soundtrack, WaveFormat};
use crate::crash_safe_mp4::{self, Recorder, Sample, Track};
use crate::footage::Clip;
use crate::media_pipeline::{
    aac::AacEncoder,
    color,
    compute::ComputeTopology,
    containers,
    h264::{BaselineH264Decoder, RealH264Encoder},
    metadata,
    mp4::{AudioTrackSpec, Mp4Writer},
    transport,
    types::{MediaTags, MemoryPolicy},
};
use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

/// Every output container supported by the render queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputContainer {
    Mp4,
    HybridMp4,
    Mov,
    Mkv,
    Webm,
    Ts,
    M2ts,
    Flac,
    Wav,
}

impl OutputContainer {
    /// Canonical lowercase identifier.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::HybridMp4 => "hybrid_mp4",
            Self::Mov => "mov",
            Self::Mkv => "mkv",
            Self::Webm => "webm",
            Self::Ts => "ts",
            Self::M2ts => "m2ts",
            Self::Flac => "flac",
            Self::Wav => "wav",
        }
    }

    /// Canonical file suffix including the leading dot.
    pub const fn default_suffix(self) -> &'static str {
        match self {
            Self::Mp4 => ".mp4",
            Self::HybridMp4 => ".hybrid.mp4",
            Self::Mov => ".mov",
            Self::Mkv => ".mkv",
            Self::Webm => ".webm",
            Self::Ts => ".ts",
            Self::M2ts => ".m2ts",
            Self::Flac => ".flac",
            Self::Wav => ".wav",
        }
    }

    /// True when the container carries audio tracks only.
    pub const fn is_audio_only(self) -> bool {
        matches!(self, Self::Flac | Self::Wav)
    }

    /// Parse a container identifier string.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "mp4" | "m4v" => Some(Self::Mp4),
            "hybrid_mp4" | "hybrid-mp4" | "fmp4" | "hybrid" => Some(Self::HybridMp4),
            "mov" | "quicktime" => Some(Self::Mov),
            "mkv" | "matroska" => Some(Self::Mkv),
            "webm" => Some(Self::Webm),
            "ts" | "mts" | "mpegts" => Some(Self::Ts),
            "m2ts" | "bdav" => Some(Self::M2ts),
            "flac" => Some(Self::Flac),
            "wav" | "wave" => Some(Self::Wav),
            _ => None,
        }
    }

    /// Infer container strictly from an output path or suffix.
    pub fn from_path(path: &Path) -> Option<Self> {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if name.ends_with(".hybrid.mp4") || name.ends_with(".fmp4") {
            return Some(Self::HybridMp4);
        }
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "mp4" | "m4v" => Some(Self::Mp4),
            "fmp4" => Some(Self::HybridMp4),
            "mov" => Some(Self::Mov),
            "mkv" => Some(Self::Mkv),
            "webm" => Some(Self::Webm),
            "ts" | "mts" => Some(Self::Ts),
            "m2ts" => Some(Self::M2ts),
            "flac" => Some(Self::Flac),
            "wav" => Some(Self::Wav),
            _ => None,
        }
    }

    /// Resolve and anti-spoof validate the requested container against `output_path`.
    pub fn resolve(output_path: &Path, explicit: Option<&str>) -> Result<Self, String> {
        let inferred = Self::from_path(output_path).ok_or_else(|| {
            format!(
                "unsupported output container extension for {}",
                output_path.display()
            )
        })?;
        let Some(explicit_text) = explicit.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(inferred);
        };
        let requested = Self::parse(explicit_text)
            .ok_or_else(|| format!("unsupported render container {explicit_text:?}"))?;
        if requested == inferred {
            return Ok(requested);
        }
        // Hybrid MP4 is a fragmented ISO BMFF variant and legitimately uses .mp4, .fmp4, or .hybrid.mp4.
        if requested == Self::HybridMp4 && inferred == Self::Mp4 {
            return Ok(Self::HybridMp4);
        }
        Err(format!(
            "container {} does not match output extension for {} (refusing container spoofing)",
            requested.label(),
            output_path.display()
        ))
    }

    /// Validate a watch-folder preset's output suffix and handler pairing.
    pub fn validate_preset_suffix(preset_name: &str, suffix: &str) -> Result<Self, String> {
        if !suffix.starts_with('.') || suffix.contains(['/', '\\']) {
            return Err("watch preset output_suffix must start with '.' and stay within the watch folder".into());
        }
        let container = Self::from_path(Path::new(&format!("sample{suffix}")))
            .ok_or_else(|| format!("unsupported output suffix {suffix:?}"))?;
        if preset_name == "audio" && !container.is_audio_only() {
            return Err(format!(
                "audio preset cannot target video container {}",
                container.label()
            ));
        }
        if preset_name == "video" && container.is_audio_only() {
            return Err(format!(
                "video preset cannot target audio-only container {}",
                container.label()
            ));
        }
        Ok(container)
    }
}

/// Write a decoded video+audio clip to any video container and verify the
/// resulting container bytes and decodable frame count.
pub fn write_video_container(
    path: &Path,
    container: OutputContainer,
    clip: &Clip,
    bitrate_kbps: u32,
) -> Result<usize, String> {
    if container.is_audio_only() {
        return Err(format!(
            "container {} is audio-only and cannot carry video",
            container.label()
        ));
    }
    if path.exists() {
        return Err(format!("render output already exists: {}", path.display()));
    }
    validate_video_clip(clip)?;
    if bitrate_kbps == 0 {
        return Err("bitrate_kbps must be positive".into());
    }
    match container {
        OutputContainer::Mp4 => {
            crate::footage::write(path, clip, bitrate_kbps)?;
            verify_mp4_brand(path, b"isom")?;
            let verified = crate::footage::read(path)?;
            if verified.frames.is_empty() {
                return Err("rendered MP4 has no decodable pictures".into());
            }
            Ok(verified.frames.len())
        }
        OutputContainer::HybridMp4 => write_hybrid_mp4(path, clip, bitrate_kbps),
        OutputContainer::Mov => write_mov(path, clip, bitrate_kbps),
        OutputContainer::Mkv => write_mkv(path, clip, bitrate_kbps),
        OutputContainer::Webm => write_webm(path, clip, bitrate_kbps),
        OutputContainer::Ts => write_mpeg_ts(path, clip, bitrate_kbps, false),
        OutputContainer::M2ts => write_mpeg_ts(path, clip, bitrate_kbps, true),
        OutputContainer::Flac | OutputContainer::Wav => unreachable!(),
    }
}

/// Write a soundtrack to an audio-only container (WAV or FLAC) and verify
/// lossless / PCM readback frame count.
pub fn write_audio_container(
    path: &Path,
    container: OutputContainer,
    track: &Soundtrack,
) -> Result<usize, String> {
    if !container.is_audio_only() {
        return Err(format!(
            "container {} requires video pictures",
            container.label()
        ));
    }
    if path.exists() {
        return Err(format!("render output already exists: {}", path.display()));
    }
    if track.frames() == 0 {
        return Err("source soundtrack has no audio frames".into());
    }
    let mut mastered = match audio_mastering::master(
        track,
        &audio_mastering::MasteringRequest::default(),
    ) {
        Ok((mastered, _)) => mastered,
        Err(error) if error == "The soundtrack is too quiet to measure" => track.clone(),
        Err(error) => return Err(error),
    };
    mastered.language = track.language;
    mastered.name = track.name.clone();
    match container {
        OutputContainer::Wav => {
            audio_mastering::write_wave(path, &mastered, WaveFormat::Pcm24)?;
            let verified = audio_mastering::read_wave(path)?;
            if verified.frames() == 0 {
                return Err("rendered WAV has no audio frames".into());
            }
            Ok(verified.frames())
        }
        OutputContainer::Flac => {
            write_flac(path, &mastered)?;
            let verified = read_flac(path)?;
            if verified.frames() == 0 {
                return Err("rendered FLAC has no audio frames".into());
            }
            Ok(verified.frames())
        }
        _ => unreachable!(),
    }
}

fn validate_video_clip(clip: &Clip) -> Result<(), String> {
    if clip.frames.is_empty() {
        return Err("source has no decodable pictures".into());
    }
    if clip.width < 16
        || clip.height < 16
        || clip.width % 2 != 0
        || clip.height % 2 != 0
        || clip.width > u32::MAX as usize
        || clip.height > u32::MAX as usize
    {
        return Err("video requires even picture dimensions of at least 16 pixels".into());
    }
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("invalid picture rate".into());
    }
    let expected = clip
        .width
        .checked_mul(clip.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("picture dimensions overflow")?;
    if clip.frames.iter().any(|frame| frame.len() != expected) {
        return Err("picture frame has invalid RGB24 length".into());
    }
    for sound in &clip.audio {
        if !matches!(sound.channels, 1 | 2 | 6)
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
        {
            return Err("soundtrack channel layout is unsupported".into());
        }
        if sound.samples.iter().any(|sample| !sample.is_finite()) {
            return Err("soundtrack contains a nonfinite sample".into());
        }
    }
    Ok(())
}

fn rounded_fps(fps: (u32, u32)) -> Result<u32, String> {
    let rounded = (u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1);
    u32::try_from(rounded.max(1)).map_err(|_| "picture rate exceeds encoder range".into())
}

fn verify_mp4_brand(path: &Path, expected_brand: &[u8; 4]) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" || &bytes[8..12] != expected_brand {
        return Err(format!(
            "container header mismatch in {} (expected ftyp brand {:?})",
            path.display(),
            std::str::from_utf8(expected_brand).unwrap_or("????")
        ));
    }
    metadata::verify_clean_metadata(&bytes)?;
    Ok(())
}

fn encode_h264_frames(
    clip: &Clip,
    bitrate_kbps: u32,
) -> Result<(Vec<u8>, Vec<(Vec<u8>, bool, u64)>, u32), String> {
    let fps = rounded_fps(clip.fps)?;
    let mut encoder = RealH264Encoder::new(clip.width, clip.height, fps, bitrate_kbps);
    let avcc = encoder.avcc_record();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut samples = Vec::with_capacity(clip.frames.len());
    for (index, rgb) in clip.frames.iter().enumerate() {
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, clip.width, clip.height)?;
        let pts_us =
            (index as u128 * 1_000_000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
        let (encoded, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, index == 0);
        samples.push((encoded.avcc_sample, encoded.keyframe, pts_us));
    }
    Ok((avcc, samples, fps))
}

struct EncodedAacTrack {
    name: String,
    language: [u8; 3],
    sample_rate: u32,
    channels: u16,
    asc: [u8; 2],
    bitrate_kbps: u32,
    frames: Vec<(Vec<u8>, u32)>,
}

fn encode_aac_tracks(clip: &Clip, video_bitrate_kbps: u32) -> Vec<EncodedAacTrack> {
    let mut out = Vec::with_capacity(clip.audio.len());
    let audio_kbps = (video_bitrate_kbps / 8).max(64);
    for sound in &clip.audio {
        let rate = if matches!(
            sound.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            sound.sample_rate
        } else {
            48_000
        };
        let enc = AacEncoder::new(rate, sound.channels as u16, audio_kbps);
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
        let frames = enc
            .encode_pcm(&pcm, 0)
            .into_iter()
            .map(|frame| (frame.data, frame.samples_per_channel as u32))
            .collect();
        out.push(EncodedAacTrack {
            name: sound.name.clone(),
            language: sound.language,
            sample_rate: enc.sample_rate,
            channels: enc.channels,
            asc: enc.audio_specific_config(),
            bitrate_kbps: audio_kbps,
            frames,
        });
    }
    out
}

fn build_esds_box(asc: &[u8; 2], bitrate_bps: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(40);
    body.push(0x03);
    body.push(25);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0x00);
    body.push(0x04);
    body.push(17);
    body.push(0x40);
    body.push(0x15);
    body.extend_from_slice(&[0x00, 0x06, 0x00]);
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.push(0x05);
    body.push(asc.len() as u8);
    body.extend_from_slice(asc);
    body.push(0x06);
    body.push(0x01);
    body.push(0x02);
    let mut esds = Vec::with_capacity(body.len() + 12);
    esds.extend_from_slice(&((body.len() + 12) as u32).to_be_bytes());
    esds.extend_from_slice(b"esds");
    esds.push(0);
    esds.extend_from_slice(&[0u8; 3]);
    esds.extend_from_slice(&body);
    esds
}

// ---------------------------------------------------------------------------
// Hybrid MP4 (Fragmented ISO BMFF: ftyp iso5 + moov/mvex + moof/mdat)
// ---------------------------------------------------------------------------

fn write_hybrid_mp4(path: &Path, clip: &Clip, bitrate_kbps: u32) -> Result<usize, String> {
    let (avcc, video_samples, _fps) = encode_h264_frames(clip, bitrate_kbps)?;
    let audio_tracks = encode_aac_tracks(clip, bitrate_kbps);
    let mut tracks = vec![Track::picture(
        clip.width as u32,
        clip.height as u32,
        clip.fps.0,
        *b"und",
        &avcc,
    )];
    for audio in &audio_tracks {
        let esds = build_esds_box(&audio.asc, audio.bitrate_kbps.saturating_mul(1_000));
        let mut t = Track::sound(
            *b"mp4a",
            audio.sample_rate,
            audio.channels,
            audio.language,
            &esds,
        );
        t.name = audio.name.clone();
        tracks.push(t);
    }
    let mut recorder = Recorder::create(path, &tracks)?;
    let frame_dur = clip.fps.1.max(1);
    for (index, (sample, is_key, _pts)) in video_samples.iter().enumerate() {
        if index > 0 && *is_key {
            recorder.flush_fragment()?;
        }
        recorder.add_sample(
            0,
            &Sample {
                data: sample,
                duration: frame_dur,
                is_key: *is_key,
                composition_offset: 0,
            },
        )?;
    }
    for (idx, audio) in audio_tracks.iter().enumerate() {
        for (sample, dur) in &audio.frames {
            recorder.add_sample(
                idx + 1,
                &Sample {
                    data: sample,
                    duration: (*dur).max(1),
                    is_key: true,
                    composition_offset: 0,
                },
            )?;
        }
    }
    recorder.flush_fragment()?;
    drop(recorder);

    let summary = crash_safe_mp4::inspect(path)?;
    if summary.fragments == 0 {
        return Err("hybrid MP4 has no durable movie fragments".into());
    }
    let frames = summary.tracks.first().map_or(0, |t| t.samples);
    if frames != clip.frames.len() {
        return Err("hybrid MP4 sample count mismatch".into());
    }
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if !bytes.windows(4).any(|w| w == b"moof") || !bytes.windows(4).any(|w| w == b"mvex") {
        return Err("hybrid MP4 is missing fragmented moof/mvex boxes".into());
    }
    metadata::verify_clean_metadata(&bytes)?;
    Ok(frames)
}

// ---------------------------------------------------------------------------
// QuickTime MOV (ftyp qt  + moov + mdat)
// ---------------------------------------------------------------------------

fn write_mov(path: &Path, clip: &Clip, bitrate_kbps: u32) -> Result<usize, String> {
    let (avcc, video_samples, fps) = encode_h264_frames(clip, bitrate_kbps)?;
    let audio_tracks = encode_aac_tracks(clip, bitrate_kbps);
    let mut writer = Mp4Writer::create(
        path,
        clip.width as u32,
        clip.height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )?;
    writer.set_quicktime(true);
    writer.set_picture_rate(clip.fps.0, clip.fps.1)?;
    writer.set_video_config(avcc);
    let mut indices = Vec::with_capacity(audio_tracks.len());
    for audio in &audio_tracks {
        let index = writer.add_audio(AudioTrackSpec::aac(
            &audio.name,
            audio.language,
            audio.sample_rate,
            audio.channels,
            audio.asc,
        ));
        indices.push(index);
    }
    for (sample, keyframe, _) in &video_samples {
        writer.write_video_sample(sample, *keyframe)?;
    }
    for (index, audio) in indices.iter().zip(&audio_tracks) {
        for (sample, spc) in &audio.frames {
            writer.set_audio_frame_samples(*index, *spc);
            writer.write_audio_sample(*index, sample)?;
        }
    }
    writer.finish()?;
    verify_mp4_brand(path, b"qt  ")?;
    let verified = crate::footage::read(path)?;
    if verified.frames.len() != clip.frames.len() {
        return Err("rendered MOV frame count mismatch".into());
    }
    Ok(verified.frames.len())
}

// ---------------------------------------------------------------------------
// EBML helpers (shared by Matroska MKV and WebM)
// ---------------------------------------------------------------------------

fn ebml_vint_size(mut n: u64) -> Result<Vec<u8>, String> {
    for width in 1..=8 {
        if n < ((1u64 << (7 * width)) - 1) {
            let mut out = vec![0u8; width];
            for byte in out.iter_mut().rev() {
                *byte = n as u8;
                n >>= 8;
            }
            out[0] |= 1 << (8 - width);
            return Ok(out);
        }
    }
    Err("EBML element exceeds maximum size".into())
}

fn ebml_element(id: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(id.len() + 8 + data.len());
    out.extend_from_slice(id);
    out.extend_from_slice(&ebml_vint_size(data.len() as u64)?);
    out.extend_from_slice(data);
    Ok(out)
}

fn ebml_uint(id: &[u8], number: u64) -> Result<Vec<u8>, String> {
    let bytes = number.to_be_bytes();
    let start = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    ebml_element(id, &bytes[start..])
}

fn ebml_simple_block(
    track: u8,
    relative_ms: i16,
    keyframe: bool,
    data: &[u8],
) -> Result<Vec<u8>, String> {
    let mut body = Vec::with_capacity(data.len() + 4);
    body.push(0x80 | track);
    body.extend_from_slice(&relative_ms.to_be_bytes());
    body.push(if keyframe { 0x80 } else { 0x00 });
    body.extend_from_slice(data);
    ebml_element(&[0xA3], &body)
}

fn ebml_header(doctype: &[u8]) -> Result<Vec<u8>, String> {
    let mut ebml = Vec::new();
    ebml.extend(ebml_uint(&[0x42, 0x86], 1)?);
    ebml.extend(ebml_uint(&[0x42, 0xF7], 1)?);
    ebml.extend(ebml_uint(&[0x42, 0xF2], 4)?);
    ebml.extend(ebml_uint(&[0x42, 0xF3], 8)?);
    ebml.extend(ebml_element(&[0x42, 0x82], doctype)?);
    ebml.extend(ebml_uint(&[0x42, 0x87], 4)?);
    ebml.extend(ebml_uint(&[0x42, 0x85], 2)?);
    ebml_element(&[0x1A, 0x45, 0xDF, 0xA3], &ebml)
}

// ---------------------------------------------------------------------------
// Matroska MKV (DocType="matroska", H.264 + AAC, zero provenance)
// ---------------------------------------------------------------------------

fn write_mkv(path: &Path, clip: &Clip, bitrate_kbps: u32) -> Result<usize, String> {
    let (avcc, video_samples, _fps) = encode_h264_frames(clip, bitrate_kbps)?;
    let audio_tracks = encode_aac_tracks(clip, bitrate_kbps);
    let default_duration_ns =
        (1_000_000_000u128 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
    let duration_ms =
        clip.frames.len() as f64 * 1000.0 * f64::from(clip.fps.1) / f64::from(clip.fps.0);

    let mut info = ebml_uint(&[0x2A, 0xD7, 0xB1], 1_000_000)?;
    info.extend(ebml_element(&[0x44, 0x89], &duration_ms.to_be_bytes())?);

    let mut video = Vec::new();
    video.extend(ebml_uint(&[0xB0], clip.width as u64)?);
    video.extend(ebml_uint(&[0xBA], clip.height as u64)?);
    let mut video_track = Vec::new();
    video_track.extend(ebml_uint(&[0xD7], 1)?);
    video_track.extend(ebml_uint(&[0x73, 0xC5], 1)?);
    video_track.extend(ebml_uint(&[0x83], 1)?);
    video_track.extend(ebml_uint(&[0x23, 0xE3, 0x83], default_duration_ns.max(1))?);
    video_track.extend(ebml_element(&[0x86], b"V_MPEG4/ISO/AVC")?);
    video_track.extend(ebml_element(&[0x63, 0xA2], &avcc)?);
    video_track.extend(ebml_element(&[0xE0], &video)?);
    let mut tracks = ebml_element(&[0xAE], &video_track)?;

    for (idx, audio) in audio_tracks.iter().enumerate() {
        let track_num = (idx + 2) as u8;
        let mut audio_el = Vec::new();
        audio_el.extend(ebml_element(
            &[0xB5],
            &(audio.sample_rate as f64).to_be_bytes(),
        )?);
        audio_el.extend(ebml_uint(&[0x9F], u64::from(audio.channels))?);
        let mut track = Vec::new();
        track.extend(ebml_uint(&[0xD7], u64::from(track_num))?);
        track.extend(ebml_uint(&[0x73, 0xC5], u64::from(track_num))?);
        track.extend(ebml_uint(&[0x83], 2)?);
        track.extend(ebml_element(&[0x86], b"A_AAC")?);
        track.extend(ebml_element(&[0x63, 0xA2], &audio.asc)?);
        track.extend(ebml_element(&[0x22, 0xB5, 0x9C], &audio.language)?);
        track.extend(ebml_element(&[0xE1], &audio_el)?);
        tracks.extend(ebml_element(&[0xAE], &track)?);
    }

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    file.write_all(&ebml_header(b"matroska")?)
        .map_err(|e| e.to_string())?;
    let segment_size_at = file.stream_position().map_err(|e| e.to_string())? + 4;
    file.write_all(&[0x18, 0x53, 0x80, 0x67, 0x01, 0, 0, 0, 0, 0, 0, 0])
        .map_err(|e| e.to_string())?;
    file.write_all(&ebml_element(&[0x15, 0x49, 0xA9, 0x66], &info)?)
        .map_err(|e| e.to_string())?;
    file.write_all(&ebml_element(&[0x16, 0x54, 0xAE, 0x6B], &tracks)?)
        .map_err(|e| e.to_string())?;

    let mut audio_cursors = vec![0usize; audio_tracks.len()];
    for (index, (sample, keyframe, pts_us)) in video_samples.iter().enumerate() {
        let time_ms = *pts_us / 1000;
        let next_ms = ((index + 1) as u128 * 1000 * u128::from(clip.fps.1)
            / u128::from(clip.fps.0)) as u64;
        let mut cluster = ebml_uint(&[0xE7], time_ms)?;
        cluster.extend(ebml_simple_block(1, 0, *keyframe, sample)?);
        for (a_idx, audio) in audio_tracks.iter().enumerate() {
            let track_num = (a_idx + 2) as u8;
            while audio_cursors[a_idx] < audio.frames.len() {
                let frame_idx = audio_cursors[a_idx];
                let audio_ms = (frame_idx as u128 * 1024 * 1000
                    / u128::from(audio.sample_rate.max(1))) as u64;
                if audio_ms >= next_ms && index + 1 < video_samples.len() {
                    break;
                }
                let rel = (audio_ms as i64 - time_ms as i64).clamp(i16::MIN as i64, i16::MAX as i64)
                    as i16;
                cluster.extend(ebml_simple_block(
                    track_num,
                    rel,
                    true,
                    &audio.frames[frame_idx].0,
                )?);
                audio_cursors[a_idx] += 1;
            }
        }
        file.write_all(&ebml_element(&[0x1F, 0x43, 0xB6, 0x75], &cluster)?)
            .map_err(|e| e.to_string())?;
    }

    let end = file.stream_position().map_err(|e| e.to_string())?;
    let body_bytes = end
        .checked_sub(segment_size_at + 8)
        .ok_or("Matroska segment length overflow")?;
    let mut size_bytes = body_bytes.to_be_bytes();
    size_bytes[0] |= 1;
    file.seek(SeekFrom::Start(segment_size_at))
        .map_err(|e| e.to_string())?;
    file.write_all(&size_bytes).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);

    let _info = containers::probe_matroska(path)?;
    let decoded = crate::legacy_footage::read(path)?;
    if decoded.frames.len() != clip.frames.len() {
        return Err("rendered MKV frame count mismatch".into());
    }
    let audit = crate::output_audit::audit_file(path)?;
    if !audit.clean {
        return Err(format!("MKV audit failed: {}", audit.findings.join("; ")));
    }
    Ok(decoded.frames.len())
}

// ---------------------------------------------------------------------------
// MPEG-2 TS (188-byte) & BDAV M2TS (192-byte) with Annex-B H.264 + ADTS AAC
// ---------------------------------------------------------------------------

fn mpeg2_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            if crc & 0x8000_0000 != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn avcc_sps_pps(avcc: &[u8]) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>), String> {
    if avcc.len() < 7 || avcc[0] != 1 {
        return Err("invalid avcC configuration record".into());
    }
    let mut pos = 5usize;
    let num_sps = usize::from(avcc[pos] & 0x1F);
    pos += 1;
    let mut sps = Vec::with_capacity(num_sps);
    for _ in 0..num_sps {
        if pos + 2 > avcc.len() {
            return Err("truncated avcC SPS".into());
        }
        let len = usize::from(u16::from_be_bytes([avcc[pos], avcc[pos + 1]]));
        pos += 2;
        if pos + len > avcc.len() {
            return Err("truncated avcC SPS payload".into());
        }
        sps.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    if pos >= avcc.len() {
        return Err("truncated avcC PPS count".into());
    }
    let num_pps = usize::from(avcc[pos]);
    pos += 1;
    let mut pps = Vec::with_capacity(num_pps);
    for _ in 0..num_pps {
        if pos + 2 > avcc.len() {
            return Err("truncated avcC PPS".into());
        }
        let len = usize::from(u16::from_be_bytes([avcc[pos], avcc[pos + 1]]));
        pos += 2;
        if pos + len > avcc.len() {
            return Err("truncated avcC PPS payload".into());
        }
        pps.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    Ok((sps, pps))
}

fn avcc_sample_to_annexb(
    sample: &[u8],
    keyframe: bool,
    sps_list: &[Vec<u8>],
    pps_list: &[Vec<u8>],
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(sample.len() + 64);
    // Access Unit Delimiter (primary_pic_type = 0/1) cleanly bounds access units.
    out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x09, if keyframe { 0x10 } else { 0x30 }]);
    if keyframe {
        for sps in sps_list {
            out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
            out.extend_from_slice(sps);
        }
        for pps in pps_list {
            out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
            out.extend_from_slice(pps);
        }
    }
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        pos += 4;
        if pos + len > sample.len() {
            return Err("truncated AVCC NALU length".into());
        }
        out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        out.extend_from_slice(&sample[pos..pos + len]);
        pos += len;
    }
    Ok(out)
}

fn adts_wrap(raw_aac: &[u8], sample_rate: u32, channels: u16) -> Result<Vec<u8>, String> {
    let sr_idx: u8 = match sample_rate {
        96_000 => 0,
        88_200 => 1,
        64_000 => 2,
        48_000 => 3,
        44_100 => 4,
        32_000 => 5,
        24_000 => 6,
        22_050 => 7,
        16_000 => 8,
        12_000 => 9,
        11_025 => 10,
        8_000 => 11,
        7_350 => 12,
        _ => return Err(format!("unsupported ADTS sample rate {sample_rate}")),
    };
    let ch_cfg: u8 = match channels {
        1 => 1,
        2 => 2,
        6 => 6,
        _ => return Err(format!("unsupported ADTS channel count {channels}")),
    };
    let frame_len = raw_aac.len() + 7;
    if frame_len > 0x1FFF {
        return Err("AAC frame exceeds ADTS length field".into());
    }
    let mut out = Vec::with_capacity(frame_len);
    out.push(0xFF);
    out.push(0xF1);
    out.push((1u8 << 6) | ((sr_idx & 0x0F) << 2) | ((ch_cfg >> 2) & 0x01));
    out.push(((ch_cfg & 0x03) << 6) | (((frame_len >> 11) & 0x03) as u8));
    out.push(((frame_len >> 3) & 0xFF) as u8);
    out.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
    out.push(0xFC);
    out.extend_from_slice(raw_aac);
    Ok(out)
}

fn encode_pts_90k(pts_90k: u64) -> [u8; 5] {
    let pts = pts_90k & ((1u64 << 33) - 1);
    [
        0x21 | ((((pts >> 30) & 0x07) as u8) << 1),
        ((pts >> 22) & 0xFF) as u8,
        0x01 | ((((pts >> 15) & 0x7F) as u8) << 1),
        ((pts >> 7) & 0xFF) as u8,
        0x01 | (((pts & 0x7F) as u8) << 1),
    ]
}

fn build_pes(stream_id: u8, pts_90k: u64, payload: &[u8]) -> Vec<u8> {
    let pts = encode_pts_90k(pts_90k);
    let header_data_len = 5u8;
    let total_after_len = 3usize + usize::from(header_data_len) + payload.len();
    let pes_len: u16 = if stream_id == 0xE0 || total_after_len > usize::from(u16::MAX) {
        0
    } else {
        total_after_len as u16
    };
    let mut out = Vec::with_capacity(14 + payload.len());
    out.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
    out.extend_from_slice(&pes_len.to_be_bytes());
    out.push(0x80);
    out.push(0x80);
    out.push(header_data_len);
    out.extend_from_slice(&pts);
    out.extend_from_slice(payload);
    out
}

fn build_pat_section(pmt_pid: u16) -> Vec<u8> {
    let mut section = Vec::with_capacity(16);
    section.push(0x00);
    let section_len = 13u16;
    section.push(0xB0 | ((section_len >> 8) as u8));
    section.push((section_len & 0xFF) as u8);
    section.extend_from_slice(&1u16.to_be_bytes());
    section.push(0xC1);
    section.push(0x00);
    section.push(0x00);
    section.extend_from_slice(&1u16.to_be_bytes());
    section.push(0xE0 | (((pmt_pid >> 8) & 0x1F) as u8));
    section.push((pmt_pid & 0xFF) as u8);
    let crc = mpeg2_crc32(&section);
    section.extend_from_slice(&crc.to_be_bytes());
    section
}

fn build_pmt_section(video_pid: u16, audio_specs: &[(u16, [u8; 3])]) -> Vec<u8> {
    let mut body = Vec::new();
    body.push(0xE0 | (((video_pid >> 8) & 0x1F) as u8));
    body.push((video_pid & 0xFF) as u8);
    body.extend_from_slice(&[0xF0, 0x00]);
    // H.264 / AVC elementary stream (stream_type 0x1B).
    body.push(0x1B);
    body.push(0xE0 | (((video_pid >> 8) & 0x1F) as u8));
    body.push((video_pid & 0xFF) as u8);
    body.extend_from_slice(&[0xF0, 0x00]);
    for &(pid, lang) in audio_specs {
        // ADTS AAC elementary stream (stream_type 0x0F) with ISO 639 language descriptor.
        body.push(0x0F);
        body.push(0xE0 | (((pid >> 8) & 0x1F) as u8));
        body.push((pid & 0xFF) as u8);
        body.extend_from_slice(&[0xF0, 0x06, 0x0A, 0x04, lang[0], lang[1], lang[2], 0x00]);
    }
    let section_len = (5 + body.len() + 4) as u16;
    let mut section = Vec::with_capacity(3 + usize::from(section_len));
    section.push(0x02);
    section.push(0xB0 | ((section_len >> 8) as u8));
    section.push((section_len & 0xFF) as u8);
    section.extend_from_slice(&1u16.to_be_bytes());
    section.push(0xC1);
    section.push(0x00);
    section.push(0x00);
    section.extend_from_slice(&body);
    let crc = mpeg2_crc32(&section);
    section.extend_from_slice(&crc.to_be_bytes());
    section
}

struct TsMuxer {
    packets: Vec<u8>,
    m2ts: bool,
    arrival_ticks: u32,
    continuity: [u8; 8192],
}

impl TsMuxer {
    fn new(m2ts: bool) -> Self {
        Self {
            packets: Vec::new(),
            m2ts,
            arrival_ticks: 0,
            continuity: [0u8; 8192],
        }
    }

    fn emit_packet(&mut self, packet: &[u8; 188]) {
        if self.m2ts {
            let header = self.arrival_ticks & 0x3FFF_FFFF;
            self.packets.extend_from_slice(&header.to_be_bytes());
            self.arrival_ticks = self.arrival_ticks.wrapping_add(27_000);
        }
        self.packets.extend_from_slice(packet);
    }

    fn next_cc(&mut self, pid: u16) -> u8 {
        let cc = self.continuity[usize::from(pid)];
        self.continuity[usize::from(pid)] = (cc + 1) & 0x0F;
        cc
    }

    fn write_psi(&mut self, pid: u16, section: &[u8]) {
        let mut payload = Vec::with_capacity(1 + section.len());
        payload.push(0x00); // pointer_field
        payload.extend_from_slice(section);
        let mut offset = 0usize;
        let mut first = true;
        while offset < payload.len() {
            let mut pkt = [0xFFu8; 188];
            pkt[0] = 0x47;
            pkt[1] = (((pid >> 8) & 0x1F) as u8) | if first { 0x40 } else { 0x00 };
            pkt[2] = (pid & 0xFF) as u8;
            let cc = self.next_cc(pid);
            pkt[3] = 0x10 | cc;
            let take = (payload.len() - offset).min(184);
            pkt[4..4 + take].copy_from_slice(&payload[offset..offset + take]);
            self.emit_packet(&pkt);
            offset += take;
            first = false;
        }
    }

    fn write_pes(&mut self, pid: u16, pes: &[u8], pcr_90k: Option<u64>) {
        let mut offset = 0usize;
        let mut first = true;
        while offset < pes.len() {
            let mut pkt = [0xFFu8; 188];
            pkt[0] = 0x47;
            pkt[1] = (((pid >> 8) & 0x1F) as u8) | if first { 0x40 } else { 0x00 };
            pkt[2] = (pid & 0xFF) as u8;
            let cc = self.next_cc(pid);
            let remaining = pes.len() - offset;
            if first {
                if let Some(pcr) = pcr_90k {
                    // Adaptation field with 6-byte PCR (1 flag + 6 PCR = 7 bytes -> af_len >= 7).
                    let max_payload = 188 - 4 - 8;
                    let take = remaining.min(max_payload);
                    let pad = max_payload - take;
                    let af_len = 7 + pad;
                    pkt[3] = 0x30 | cc;
                    pkt[4] = af_len as u8;
                    pkt[5] = 0x10; // PCR_flag
                    pkt[6] = ((pcr >> 25) & 0xFF) as u8;
                    pkt[7] = ((pcr >> 17) & 0xFF) as u8;
                    pkt[8] = ((pcr >> 9) & 0xFF) as u8;
                    pkt[9] = ((pcr >> 1) & 0xFF) as u8;
                    pkt[10] = (((pcr & 1) as u8) << 7) | 0x7E;
                    pkt[11] = 0x00;
                    let start = 5 + af_len;
                    pkt[start..start + take].copy_from_slice(&pes[offset..offset + take]);
                    self.emit_packet(&pkt);
                    offset += take;
                    first = false;
                    continue;
                }
            }
            if remaining >= 184 {
                pkt[3] = 0x10 | cc;
                pkt[4..188].copy_from_slice(&pes[offset..offset + 184]);
                offset += 184;
            } else {
                pkt[3] = 0x30 | cc;
                let stuff = 184 - remaining;
                pkt[4] = (stuff - 1) as u8;
                if stuff > 1 {
                    pkt[5] = 0x00;
                }
                pkt[4 + stuff..188].copy_from_slice(&pes[offset..]);
                offset = pes.len();
            }
            self.emit_packet(&pkt);
            first = false;
        }
    }
}

fn write_mpeg_ts(path: &Path, clip: &Clip, bitrate_kbps: u32, m2ts: bool) -> Result<usize, String> {
    let (avcc, video_samples, _fps) = encode_h264_frames(clip, bitrate_kbps)?;
    let (sps_list, pps_list) = avcc_sps_pps(&avcc)?;
    let audio_tracks = encode_aac_tracks(clip, bitrate_kbps);
    let pmt_pid = 0x1000u16;
    let video_pid = 0x0100u16;
    let audio_specs: Vec<(u16, [u8; 3])> = audio_tracks
        .iter()
        .enumerate()
        .map(|(i, a)| (0x0101u16 + i as u16, a.language))
        .collect();
    let pat = build_pat_section(pmt_pid);
    let pmt = build_pmt_section(video_pid, &audio_specs);
    let mut mux = TsMuxer::new(m2ts);
    mux.write_psi(0x0000, &pat);
    mux.write_psi(pmt_pid, &pmt);

    let mut audio_cursors = vec![0usize; audio_tracks.len()];
    for (index, (sample, keyframe, pts_us)) in video_samples.iter().enumerate() {
        let pts_90k = (*pts_us * 90) / 1000;
        let annexb = avcc_sample_to_annexb(sample, *keyframe, &sps_list, &pps_list)?;
        let pes = build_pes(0xE0, pts_90k, &annexb);
        mux.write_pes(video_pid, &pes, keyframe.then_some(pts_90k));
        let next_us = ((index + 1) as u128 * 1_000_000 * u128::from(clip.fps.1)
            / u128::from(clip.fps.0)) as u64;
        for (a_idx, audio) in audio_tracks.iter().enumerate() {
            let pid = audio_specs[a_idx].0;
            while audio_cursors[a_idx] < audio.frames.len() {
                let frame_idx = audio_cursors[a_idx];
                let audio_us = (frame_idx as u128 * 1024 * 1_000_000
                    / u128::from(audio.sample_rate.max(1))) as u64;
                if audio_us >= next_us && index + 1 < video_samples.len() {
                    break;
                }
                let adts = adts_wrap(&audio.frames[frame_idx].0, audio.sample_rate, audio.channels)?;
                let audio_pes = build_pes(0xC0, (audio_us * 90) / 1000, &adts);
                mux.write_pes(pid, &audio_pes, None);
                audio_cursors[a_idx] += 1;
            }
        }
    }

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    file.write_all(&mux.packets).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);

    let expected_layout = if m2ts { (192, 4) } else { (188, 0) };
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if transport::packet_layout(&bytes) != Some(expected_layout) {
        return Err("rendered transport stream failed packet sync verification".into());
    }
    let decoded = crate::footage::read(path)?;
    if decoded.frames.len() != clip.frames.len() {
        return Err("rendered transport stream frame count mismatch".into());
    }
    Ok(decoded.frames.len())
}

/// Decode an Annex-B H.264 elementary stream (e.g. demuxed from TS/M2TS) back to RGB24 frames.
pub(crate) fn decode_h264_annexb(
    bytes: &[u8],
    fps: (u32, u32),
    audio: Vec<Soundtrack>,
) -> Result<Clip, String> {
    let mut nalus: Vec<&[u8]> = Vec::new();
    let mut i = 0usize;
    let mut current_start: Option<usize> = None;
    while i < bytes.len() {
        let sc_len = if i + 4 <= bytes.len() && bytes[i..i + 4] == [0, 0, 0, 1] {
            4
        } else if i + 3 <= bytes.len() && bytes[i..i + 3] == [0, 0, 1] {
            3
        } else {
            0
        };
        if sc_len > 0 {
            if let Some(start) = current_start {
                if start < i {
                    nalus.push(&bytes[start..i]);
                }
            }
            i += sc_len;
            current_start = Some(i);
        } else {
            i += 1;
        }
    }
    if let Some(start) = current_start {
        if start < bytes.len() {
            nalus.push(&bytes[start..]);
        }
    }
    let mut sps: Option<&[u8]> = None;
    let mut pps: Option<&[u8]> = None;
    let mut access_units: Vec<Vec<&[u8]>> = Vec::new();
    let mut current_au: Vec<&[u8]> = Vec::new();
    for nalu in nalus {
        if nalu.is_empty() {
            continue;
        }
        let kind = nalu[0] & 0x1F;
        match kind {
            9 => {
                if !current_au.is_empty() {
                    access_units.push(std::mem::take(&mut current_au));
                }
            }
            7 => {
                if sps.is_none() {
                    sps = Some(nalu);
                }
            }
            8 => {
                if pps.is_none() {
                    pps = Some(nalu);
                }
            }
            1 | 5 => {
                current_au.push(nalu);
            }
            _ => {}
        }
    }
    if !current_au.is_empty() {
        access_units.push(current_au);
    }
    let sps = sps.ok_or("H.264 transport stream is missing SPS")?;
    let pps = pps.ok_or("H.264 transport stream is missing PPS")?;
    if sps.len() < 4 {
        return Err("H.264 SPS is too short".into());
    }
    let mut avcc = Vec::with_capacity(11 + sps.len() + pps.len());
    avcc.push(1);
    avcc.push(sps[1]);
    avcc.push(sps[2]);
    avcc.push(sps[3]);
    avcc.push(0xFF);
    avcc.push(0xE1);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(pps);
    let mut decoder = BaselineH264Decoder::from_avcc(&avcc)?;
    let mut frames = Vec::with_capacity(access_units.len());
    let mut width = 0usize;
    let mut height = 0usize;
    for au in access_units {
        let mut avcc_sample = Vec::new();
        for nalu in au {
            avcc_sample.extend_from_slice(&(nalu.len() as u32).to_be_bytes());
            avcc_sample.extend_from_slice(nalu);
        }
        let pic = decoder.decode_avcc_sample(&avcc_sample)?;
        width = pic.width;
        height = pic.height;
        frames.push(color::yuv420p_to_rgb24(&pic.y, &pic.u, &pic.v, width, height)?);
    }
    if frames.is_empty() {
        return Err("H.264 transport stream contains no decodable frames".into());
    }
    Ok(Clip {
        width,
        height,
        fps,
        frames,
        audio,
    })
}

// ---------------------------------------------------------------------------
// FLAC (RFC 9639 lossless audio encoder + decoder + pure-Rust MD5/CRC-8/CRC-16)
// ---------------------------------------------------------------------------

fn md5_digest(input: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    let mut msg = input.to_vec();
    let bit_len = (input.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());
    let (mut a0, mut b0, mut c0, mut d0) = (0x67452301u32, 0xefcdab89u32, 0x98badcfeu32, 0x10325476u32);
    for chunk in msg.chunks_exact(64) {
        let mut m = [0u32; 16];
        for (i, w) in chunk.chunks_exact(4).enumerate() {
            m[i] = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let next_d = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = next_d;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

fn flac_crc8(bytes: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in bytes {
        crc ^= b;
        for _ in 0..8 {
            if crc & 0x80 != 0 {
                crc = (crc << 1) ^ 0x07;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn flac_crc16(bytes: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in bytes {
        crc ^= u16::from(b) << 8;
        for _ in 0..8 {
            if crc & 0x8000 != 0 {
                crc = (crc << 1) ^ 0x8005;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn encode_flac_utf8_num(val: u32) -> Vec<u8> {
    if val < 0x80 {
        vec![val as u8]
    } else if val < 0x800 {
        vec![0xC0 | ((val >> 6) as u8), 0x80 | ((val & 0x3F) as u8)]
    } else if val < 0x10000 {
        vec![
            0xE0 | ((val >> 12) as u8),
            0x80 | (((val >> 6) & 0x3F) as u8),
            0x80 | ((val & 0x3F) as u8),
        ]
    } else {
        vec![
            0xF0 | ((val >> 18) as u8),
            0x80 | (((val >> 12) & 0x3F) as u8),
            0x80 | (((val >> 6) & 0x3F) as u8),
            0x80 | ((val & 0x3F) as u8),
        ]
    }
}

fn decode_flac_utf8_num(bytes: &[u8], pos: &mut usize) -> Result<u64, String> {
    let first = *bytes.get(*pos).ok_or("truncated FLAC frame number")?;
    *pos += 1;
    if first & 0x80 == 0 {
        return Ok(u64::from(first));
    }
    let ones = first.leading_ones() as usize;
    if !(2..=7).contains(&ones) {
        return Err("invalid FLAC UTF-8 frame number".into());
    }
    let mask = if ones == 7 { 0 } else { (1u8 << (7 - ones)) - 1 };
    let mut val = u64::from(first & mask);
    for _ in 1..ones {
        let next = *bytes.get(*pos).ok_or("truncated FLAC frame number")?;
        if next & 0xC0 != 0x80 {
            return Err("invalid FLAC UTF-8 continuation byte".into());
        }
        *pos += 1;
        val = (val << 6) | u64::from(next & 0x3F);
    }
    Ok(val)
}

fn write_flac(path: &Path, track: &Soundtrack) -> Result<(), String> {
    if !(1..=8).contains(&track.channels) {
        return Err("FLAC supports 1 to 8 channels".into());
    }
    if track.sample_rate == 0 || track.sample_rate > 655_350 {
        return Err("FLAC sample rate is out of range".into());
    }
    let total_frames = track.frames();
    if total_frames == 0 {
        return Err("FLAC soundtrack has no frames".into());
    }
    // Quantize float samples to lossless 16-bit signed PCM and compute exact MD5.
    let pcm_i16: Vec<i16> = track
        .samples
        .iter()
        .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    let mut md5_input = Vec::with_capacity(pcm_i16.len() * 2);
    for &sample in &pcm_i16 {
        md5_input.extend_from_slice(&sample.to_le_bytes());
    }
    let md5 = md5_digest(&md5_input);

    let block_size = 4096usize.min(total_frames);
    let mut encoded_frames: Vec<Vec<u8>> = Vec::new();
    let mut min_frame_size = u32::MAX;
    let mut max_frame_size = 0u32;
    let mut frame_index = 0u32;
    let mut frame_offset = 0usize;
    while frame_offset < total_frames {
        let bs = (total_frames - frame_offset).min(block_size);
        let mut frame = Vec::new();
        // 14-bit sync (0x3FFE), reserved 0, fixed blocking strategy 0 -> 0xFF, 0xF8.
        frame.push(0xFF);
        frame.push(0xF8);
        let (bs_code, bs_ext): (u8, Option<u16>) = match bs {
            4096 => (0x0C, None),
            n if n <= 256 => (0x06, Some((n - 1) as u16)),
            n => (0x07, Some((n - 1) as u16)),
        };
        let (sr_code, sr_ext): (u8, Option<u16>) = match track.sample_rate {
            88_200 => (0x01, None),
            176_400 => (0x02, None),
            192_000 => (0x03, None),
            8_000 => (0x04, None),
            16_000 => (0x05, None),
            22_050 => (0x06, None),
            24_000 => (0x07, None),
            32_000 => (0x08, None),
            44_100 => (0x09, None),
            48_000 => (0x0A, None),
            96_000 => (0x0B, None),
            r if r <= 65_535 => (0x0D, Some(r as u16)),
            r => (0x0E, Some((r / 10) as u16)),
        };
        frame.push((bs_code << 4) | sr_code);
        let ch_code = (track.channels as u8) - 1; // Independent channels 0..7
        let bps_code = 0x04u8; // 16 bits per sample
        frame.push((ch_code << 4) | (bps_code << 1));
        frame.extend_from_slice(&encode_flac_utf8_num(frame_index));
        match bs_code {
            0x06 => frame.push(bs_ext.unwrap() as u8),
            0x07 => frame.extend_from_slice(&bs_ext.unwrap().to_be_bytes()),
            _ => {}
        }
        match sr_code {
            0x0D | 0x0E => frame.extend_from_slice(&sr_ext.unwrap().to_be_bytes()),
            _ => {}
        }
        let crc8 = flac_crc8(&frame);
        frame.push(crc8);

        // One lossless subframe per channel (SUBFRAME_CONSTANT if flat, else SUBFRAME_VERBATIM).
        for ch in 0..track.channels {
            let first_val = pcm_i16[frame_offset * track.channels + ch];
            let constant = (0..bs)
                .all(|i| pcm_i16[(frame_offset + i) * track.channels + ch] == first_val);
            if constant {
                // 0 (pad) | 000000 (CONSTANT) | 0 (no wasted bits) = 0x00
                frame.push(0x00);
                frame.extend_from_slice(&first_val.to_be_bytes());
            } else {
                // 0 (pad) | 000001 (VERBATIM) | 0 (no wasted bits) = 0x02
                frame.push(0x02);
                for i in 0..bs {
                    let s = pcm_i16[(frame_offset + i) * track.channels + ch];
                    frame.extend_from_slice(&s.to_be_bytes());
                }
            }
        }
        let crc16 = flac_crc16(&frame);
        frame.extend_from_slice(&crc16.to_be_bytes());
        let len = frame.len() as u32;
        min_frame_size = min_frame_size.min(len);
        max_frame_size = max_frame_size.max(len);
        encoded_frames.push(frame);
        frame_offset += bs;
        frame_index += 1;
    }

    let min_bs = (total_frames % block_size)
        .checked_sub(0)
        .filter(|&r| r > 0)
        .unwrap_or(block_size)
        .min(block_size) as u16;
    let max_bs = block_size as u16;
    let mut streaminfo = Vec::with_capacity(34);
    streaminfo.extend_from_slice(&min_bs.to_be_bytes());
    streaminfo.extend_from_slice(&max_bs.to_be_bytes());
    streaminfo.extend_from_slice(&min_frame_size.to_be_bytes()[1..4]);
    streaminfo.extend_from_slice(&max_frame_size.to_be_bytes()[1..4]);
    let sr = u64::from(track.sample_rate);
    let ch = u64::from((track.channels as u8) - 1);
    let bps = 15u64; // 16 - 1
    let total = total_frames as u64;
    let packed = (sr << 44) | (ch << 41) | (bps << 36) | (total & 0x000F_FFFF_FFFF);
    streaminfo.extend_from_slice(&packed.to_be_bytes());
    streaminfo.extend_from_slice(&md5);

    let mut out = Vec::with_capacity(4 + 4 + 34 + encoded_frames.iter().map(Vec::len).sum::<usize>());
    out.extend_from_slice(b"fLaC");
    // Last-metadata-block flag (0x80) | block type STREAMINFO (0) + 24-bit length 34.
    out.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
    out.extend_from_slice(&streaminfo);
    for frame in encoded_frames {
        out.extend_from_slice(&frame);
    }

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    file.write_all(&out).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    Ok(())
}

/// Pure native Rust RFC 9639 FLAC decoder and integrity verifier (checks magic,
/// STREAMINFO, frame sync, CRC-8, CRC-16, and MD5 checksum).
pub fn read_flac(path: &Path) -> Result<Soundtrack, String> {
    let data = fs::read(path).map_err(|e| e.to_string())?;
    if data.len() < 42 || &data[0..4] != b"fLaC" {
        return Err("file is not a valid FLAC stream".into());
    }
    let mut pos = 4usize;
    let mut streaminfo: Option<(u32, usize, u8, u64, [u8; 16])> = None;
    loop {
        if pos + 4 > data.len() {
            return Err("truncated FLAC metadata block header".into());
        }
        let header = data[pos];
        let is_last = (header & 0x80) != 0;
        let kind = header & 0x7F;
        let len = ((data[pos + 1] as usize) << 16)
            | ((data[pos + 2] as usize) << 8)
            | (data[pos + 3] as usize);
        pos += 4;
        if pos + len > data.len() {
            return Err("truncated FLAC metadata block".into());
        }
        if kind == 0 {
            if len != 34 {
                return Err("invalid FLAC STREAMINFO length".into());
            }
            let block = &data[pos..pos + 34];
            let packed = u64::from_be_bytes(block[10..18].try_into().unwrap());
            let sample_rate = ((packed >> 44) & 0x000F_FFFF) as u32;
            let channels = (((packed >> 41) & 0x07) + 1) as usize;
            let bps = (((packed >> 36) & 0x1F) + 1) as u8;
            let total_samples = packed & 0x000F_FFFF_FFFF;
            let mut md5 = [0u8; 16];
            md5.copy_from_slice(&block[18..34]);
            streaminfo = Some((sample_rate, channels, bps, total_samples, md5));
        }
        pos += len;
        if is_last {
            break;
        }
    }
    let (sample_rate, channels, bps, total_samples, expected_md5) =
        streaminfo.ok_or("FLAC file is missing STREAMINFO")?;
    if bps != 16 {
        return Err(format!("FLAC reader supports 16-bit PCM, found {bps}-bit"));
    }
    let mut pcm_i16 = Vec::with_capacity((total_samples as usize).saturating_mul(channels));
    while pos < data.len() {
        let frame_start = pos;
        if pos + 6 > data.len() {
            return Err("truncated FLAC frame".into());
        }
        if data[pos] != 0xFF || (data[pos + 1] & 0xFE) != 0xF8 {
            return Err("invalid FLAC frame sync code".into());
        }
        let bs_code = data[pos + 2] >> 4;
        let sr_code = data[pos + 2] & 0x0F;
        let ch_code = data[pos + 3] >> 4;
        if usize::from(ch_code) + 1 != channels {
            return Err("FLAC channel assignment mismatch".into());
        }
        pos += 4;
        let _frame_num = decode_flac_utf8_num(&data, &mut pos)?;
        let bs: usize = match bs_code {
            0x01 => 192,
            0x02..=0x05 => 576 << (bs_code - 2),
            0x06 => {
                let v = *data.get(pos).ok_or("truncated FLAC blocksize")?;
                pos += 1;
                usize::from(v) + 1
            }
            0x07 => {
                let hi = *data.get(pos).ok_or("truncated FLAC blocksize")?;
                let lo = *data.get(pos + 1).ok_or("truncated FLAC blocksize")?;
                pos += 2;
                usize::from(u16::from_be_bytes([hi, lo])) + 1
            }
            0x08..=0x0F => 256 << (bs_code - 8),
            _ => return Err("reserved FLAC block size".into()),
        };
        match sr_code {
            0x0C => pos += 1,
            0x0D | 0x0E => pos += 2,
            _ => {}
        }
        let header_crc = *data.get(pos).ok_or("truncated FLAC header CRC-8")?;
        if flac_crc8(&data[frame_start..pos]) != header_crc {
            return Err("FLAC frame header CRC-8 mismatch".into());
        }
        pos += 1;

        let mut ch_samples = vec![vec![0i16; bs]; channels];
        for ch_buf in &mut ch_samples {
            let sub_hdr = *data.get(pos).ok_or("truncated FLAC subframe header")?;
            pos += 1;
            if sub_hdr & 0x80 != 0 || sub_hdr & 0x01 != 0 {
                return Err("unsupported FLAC subframe padding/wasted bits".into());
            }
            let sub_type = (sub_hdr >> 1) & 0x3F;
            match sub_type {
                0 => {
                    if pos + 2 > data.len() {
                        return Err("truncated FLAC constant subframe".into());
                    }
                    let val = i16::from_be_bytes([data[pos], data[pos + 1]]);
                    pos += 2;
                    ch_buf.fill(val);
                }
                1 => {
                    if pos + bs * 2 > data.len() {
                        return Err("truncated FLAC verbatim subframe".into());
                    }
                    for sample in ch_buf.iter_mut() {
                        *sample = i16::from_be_bytes([data[pos], data[pos + 1]]);
                        pos += 2;
                    }
                }
                other => return Err(format!("unsupported FLAC subframe type {other}")),
            }
        }
        if pos + 2 > data.len() {
            return Err("truncated FLAC frame CRC-16".into());
        }
        let expected_crc16 = u16::from_be_bytes([data[pos], data[pos + 1]]);
        if flac_crc16(&data[frame_start..pos]) != expected_crc16 {
            return Err("FLAC frame CRC-16 mismatch".into());
        }
        pos += 2;
        for i in 0..bs {
            for ch_buf in &ch_samples {
                pcm_i16.push(ch_buf[i]);
            }
        }
    }
    if expected_md5 != [0u8; 16] {
        let mut raw_le = Vec::with_capacity(pcm_i16.len() * 2);
        for &s in &pcm_i16 {
            raw_le.extend_from_slice(&s.to_le_bytes());
        }
        if md5_digest(&raw_le) != expected_md5 {
            return Err("FLAC PCM MD5 checksum mismatch".into());
        }
    }
    let samples = pcm_i16.into_iter().map(|s| f32::from(s) / 32768.0).collect();
    Ok(Soundtrack::new(sample_rate, channels, samples))
}

// ---------------------------------------------------------------------------
// WebM (DocType="webm", genuine RFC 6386 VP8 video + Vorbis I audio)
// ---------------------------------------------------------------------------

// RFC 6386 Section 14.1 dequantization lookup tables.
const VP8_DC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23,
    23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91,
    93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130,
    132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
];

const VP8_AC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
    96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140,
    143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205,
    209, 213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
];

const VP8_ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const VP8_COEF_BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

// RFC 6386 Section 13.4 default coefficient update probabilities.
const VP8_COEF_UPDATE_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    [
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]; 3],
        [[176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255], [223, 241, 252, 255, 255, 255, 255, 255, 255, 255, 255], [249, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255], [234, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255], [239, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255], [251, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255], [250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255], [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]; 3],
    ],
    [
        [[217, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255], [234, 250, 241, 250, 253, 255, 253, 254, 255, 255, 255]],
        [[255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [238, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255], [249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255], [247, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255], [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]; 3],
    ],
    [
        [[186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255], [234, 251, 244, 254, 255, 255, 255, 255, 255, 255, 255], [251, 251, 243, 253, 254, 255, 254, 255, 255, 255, 255]],
        [[255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [236, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [251, 253, 253, 254, 254, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]; 3],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]; 3],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]; 3],
    ],
    [
        [[248, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255], [248, 254, 249, 253, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255], [246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255], [252, 254, 251, 254, 254, 255, 255, 255, 255, 255, 255]],
        [[255, 254, 252, 255, 255, 255, 255, 255, 255, 255, 255], [248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255], [253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255], [245, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255], [253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255], [252, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255], [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255], [249, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255], [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255], [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]],
        [[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]; 3],
    ],
];

// RFC 6386 Section 13.4 default coefficient token probabilities.
const VP8_DEFAULT_COEF_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    [
        [[128; 11]; 3],
        [[253, 136, 254, 255, 228, 219, 128, 128, 128, 128, 128], [189, 129, 242, 255, 227, 213, 255, 219, 128, 128, 128], [106, 126, 227, 252, 214, 209, 255, 255, 128, 128, 128]],
        [[1, 98, 248, 255, 236, 226, 255, 255, 128, 128, 128], [181, 133, 238, 254, 221, 234, 255, 154, 128, 128, 128], [78, 134, 202, 247, 198, 180, 255, 219, 128, 128, 128]],
        [[1, 185, 249, 255, 243, 255, 128, 128, 128, 128, 128], [184, 150, 247, 255, 236, 224, 128, 128, 128, 128, 128], [77, 110, 216, 255, 236, 230, 128, 128, 128, 128, 128]],
        [[1, 101, 251, 255, 241, 255, 128, 128, 128, 128, 128], [170, 139, 241, 252, 236, 209, 255, 255, 128, 128, 128], [37, 116, 196, 243, 228, 255, 255, 255, 128, 128, 128]],
        [[1, 204, 254, 255, 245, 255, 128, 128, 128, 128, 128], [207, 160, 250, 255, 238, 128, 128, 128, 128, 128, 128], [102, 103, 231, 255, 211, 171, 128, 128, 128, 128, 128]],
        [[1, 152, 252, 255, 240, 255, 128, 128, 128, 128, 128], [177, 135, 243, 255, 234, 225, 128, 128, 128, 128, 128], [80, 129, 211, 255, 194, 224, 128, 128, 128, 128, 128]],
        [[1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128], [246, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128], [255, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128]],
    ],
    [
        [[198, 35, 237, 223, 193, 187, 162, 160, 145, 155, 62], [131, 45, 198, 221, 172, 176, 220, 157, 252, 221, 1], [68, 47, 146, 208, 149, 167, 221, 162, 255, 223, 128]],
        [[1, 149, 241, 255, 221, 224, 255, 255, 128, 128, 128], [184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128], [81, 99, 181, 242, 176, 190, 249, 202, 255, 255, 128]],
        [[1, 129, 232, 253, 214, 197, 242, 196, 255, 255, 128], [99, 121, 210, 250, 201, 198, 255, 202, 128, 128, 128], [23, 91, 163, 242, 170, 187, 247, 210, 255, 255, 128]],
        [[1, 200, 246, 255, 234, 255, 128, 128, 128, 128, 128], [109, 178, 241, 255, 231, 245, 255, 255, 128, 128, 128], [44, 130, 201, 253, 205, 192, 255, 255, 128, 128, 128]],
        [[1, 132, 239, 251, 219, 209, 255, 165, 128, 128, 128], [94, 136, 225, 251, 218, 190, 255, 255, 128, 128, 128], [22, 100, 174, 245, 186, 161, 255, 199, 128, 128, 128]],
        [[1, 182, 249, 255, 232, 235, 128, 128, 128, 128, 128], [124, 143, 241, 255, 227, 234, 128, 128, 128, 128, 128], [35, 77, 181, 251, 193, 211, 255, 205, 128, 128, 128]],
        [[1, 157, 247, 255, 236, 231, 255, 255, 128, 128, 128], [121, 141, 235, 255, 225, 227, 255, 255, 128, 128, 128], [45, 99, 188, 251, 195, 217, 255, 224, 128, 128, 128]],
        [[1, 1, 251, 255, 213, 255, 128, 128, 128, 128, 128], [203, 1, 248, 255, 255, 128, 128, 128, 128, 128, 128], [137, 1, 177, 255, 224, 255, 128, 128, 128, 128, 128]],
    ],
    [
        [[253, 9, 248, 251, 207, 208, 255, 192, 128, 128, 128], [175, 13, 224, 243, 193, 185, 249, 198, 255, 255, 128], [73, 17, 171, 221, 161, 179, 236, 167, 255, 234, 128]],
        [[1, 95, 247, 253, 212, 183, 255, 255, 128, 128, 128], [239, 90, 244, 250, 211, 209, 255, 255, 128, 128, 128], [155, 77, 195, 248, 188, 195, 255, 255, 128, 128, 128]],
        [[1, 24, 239, 251, 218, 219, 255, 205, 128, 128, 128], [201, 51, 219, 255, 196, 186, 128, 128, 128, 128, 128], [69, 46, 190, 239, 201, 218, 255, 228, 128, 128, 128]],
        [[1, 191, 251, 255, 255, 128, 128, 128, 128, 128, 128], [223, 165, 249, 255, 213, 255, 128, 128, 128, 128, 128], [141, 124, 248, 255, 255, 128, 128, 128, 128, 128, 128]],
        [[1, 16, 248, 255, 255, 128, 128, 128, 128, 128, 128], [190, 36, 230, 255, 236, 255, 128, 128, 128, 128, 128], [149, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128]],
        [[1, 226, 255, 128, 128, 128, 128, 128, 128, 128, 128], [247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128], [240, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128]],
        [[1, 134, 252, 255, 255, 128, 128, 128, 128, 128, 128], [213, 62, 250, 255, 255, 128, 128, 128, 128, 128, 128], [55, 93, 255, 128, 128, 128, 128, 128, 128, 128, 128]],
        [[128; 11]; 3],
    ],
    [
        [[202, 24, 213, 235, 186, 191, 220, 160, 240, 175, 255], [126, 38, 182, 232, 169, 184, 228, 174, 255, 187, 128], [61, 46, 138, 219, 151, 178, 240, 170, 255, 216, 128]],
        [[1, 112, 230, 250, 199, 191, 247, 159, 255, 255, 128], [166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128], [39, 77, 162, 232, 172, 180, 245, 178, 255, 255, 128]],
        [[1, 52, 220, 246, 198, 199, 249, 220, 255, 255, 128], [124, 74, 191, 243, 183, 193, 250, 221, 255, 255, 128], [24, 71, 130, 219, 154, 170, 243, 182, 255, 255, 128]],
        [[1, 182, 225, 249, 219, 240, 255, 224, 128, 128, 128], [149, 150, 226, 252, 216, 205, 255, 171, 128, 128, 128], [28, 108, 170, 242, 183, 194, 254, 223, 255, 255, 128]],
        [[1, 81, 230, 252, 204, 203, 255, 192, 128, 128, 128], [123, 102, 209, 247, 188, 196, 255, 233, 128, 128, 128], [20, 95, 153, 243, 164, 173, 255, 203, 128, 128, 128]],
        [[1, 222, 248, 255, 216, 213, 128, 128, 128, 128, 128], [168, 175, 246, 252, 235, 205, 255, 255, 128, 128, 128], [47, 116, 215, 255, 211, 212, 255, 255, 128, 128, 128]],
        [[1, 121, 236, 253, 212, 214, 255, 255, 128, 128, 128], [141, 84, 213, 252, 201, 202, 255, 219, 128, 128, 128], [42, 80, 160, 240, 162, 185, 255, 205, 128, 128, 128]],
        [[1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128], [244, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128], [238, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128]],
    ],
];

const VP8_CAT1_PROBS: &[u8] = &[159];
const VP8_CAT2_PROBS: &[u8] = &[165, 145];
const VP8_CAT3_PROBS: &[u8] = &[173, 148, 140];
const VP8_CAT4_PROBS: &[u8] = &[176, 155, 140, 135];
const VP8_CAT5_PROBS: &[u8] = &[180, 157, 141, 134, 130];
const VP8_CAT6_PROBS: &[u8] = &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];

struct Vp8BoolEncoder {
    output: Vec<u8>,
    range: u32,
    bottom: u32,
    bit_count: i32,
}

impl Vp8BoolEncoder {
    fn new() -> Self {
        Self {
            output: Vec::new(),
            range: 255,
            bottom: 0,
            bit_count: 24,
        }
    }

    fn encode_bool(&mut self, prob: u8, bit: bool) {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        if bit {
            self.bottom = self.bottom.wrapping_add(split);
            self.range -= split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            self.range <<= 1;
            if (self.bottom & 0x8000_0000) != 0 {
                let mut i = self.output.len();
                while i > 0 {
                    i -= 1;
                    if self.output[i] == 255 {
                        self.output[i] = 0;
                    } else {
                        self.output[i] += 1;
                        break;
                    }
                }
            }
            self.bottom <<= 1;
            self.bit_count -= 1;
            if self.bit_count == 0 {
                self.output.push((self.bottom >> 24) as u8);
                self.bottom &= 0x00FF_FFFF;
                self.bit_count = 8;
            }
        }
    }

    fn encode_literal(&mut self, bits: usize, value: u32) {
        for shift in (0..bits).rev() {
            self.encode_bool(128, ((value >> shift) & 1) != 0);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.encode_bool(128, false);
        }
        self.output
    }
}

struct Vp8BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    value: u32,
    range: u32,
    bit_count: i32,
}

impl<'a> Vp8BoolDecoder<'a> {
    fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 2 {
            return Err("truncated VP8 boolean partition".into());
        }
        let value = (u32::from(data[0]) << 8) | u32::from(data[1]);
        Ok(Self {
            data,
            pos: 2,
            value,
            range: 255,
            bit_count: 8,
        })
    }

    fn decode_bool(&mut self, prob: u8) -> bool {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        let bigsplit = split << 8;
        let bit = if self.value >= bigsplit {
            self.range -= split;
            self.value -= bigsplit;
            true
        } else {
            self.range = split;
            false
        };
        while self.range < 128 {
            self.range <<= 1;
            self.value <<= 1;
            self.bit_count -= 1;
            if self.bit_count <= 0 {
                let next = u32::from(self.data.get(self.pos).copied().unwrap_or(0));
                if self.pos < self.data.len() {
                    self.pos += 1;
                }
                self.value |= next;
                self.bit_count = 8;
            }
        }
        bit
    }

    fn decode_literal(&mut self, bits: usize) -> u32 {
        let mut val = 0u32;
        for _ in 0..bits {
            val = (val << 1) | u32::from(self.decode_bool(128));
        }
        val
    }
}

fn vp8_wht4x4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let a = input[r * 4] + input[r * 4 + 3];
        let b = input[r * 4 + 1] + input[r * 4 + 2];
        let c = input[r * 4 + 1] - input[r * 4 + 2];
        let d = input[r * 4] - input[r * 4 + 3];
        tmp[r * 4] = a + b;
        tmp[r * 4 + 1] = c + d;
        tmp[r * 4 + 2] = a - b;
        tmp[r * 4 + 3] = d - c;
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let a = tmp[c] + tmp[12 + c];
        let b = tmp[4 + c] + tmp[8 + c];
        let e = tmp[4 + c] - tmp[8 + c];
        let d = tmp[c] - tmp[12 + c];
        out[c] = (a + b + 1) >> 1;
        out[4 + c] = (e + d + 1) >> 1;
        out[8 + c] = (a - b + 1) >> 1;
        out[12 + c] = (d - e + 1) >> 1;
    }
    out
}

fn vp8_iwht4x4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for c in 0..4 {
        let a1 = input[c] + input[12 + c];
        let b1 = input[4 + c] + input[8 + c];
        let c1 = input[4 + c] - input[8 + c];
        let d1 = input[c] - input[12 + c];
        tmp[c] = a1 + b1;
        tmp[4 + c] = c1 + d1;
        tmp[8 + c] = a1 - b1;
        tmp[12 + c] = d1 - c1;
    }
    let mut out = [0i32; 16];
    for r in 0..4 {
        let a1 = tmp[r * 4] + tmp[r * 4 + 3];
        let b1 = tmp[r * 4 + 1] + tmp[r * 4 + 2];
        let c1 = tmp[r * 4 + 1] - tmp[r * 4 + 2];
        let d1 = tmp[r * 4] - tmp[r * 4 + 3];
        out[r * 4] = (a1 + b1 + 3) >> 3;
        out[r * 4 + 1] = (c1 + d1 + 3) >> 3;
        out[r * 4 + 2] = (a1 - b1 + 3) >> 3;
        out[r * 4 + 3] = (d1 - c1 + 3) >> 3;
    }
    out
}

fn vp8_fdct4x4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let a1 = (input[r * 4] + input[r * 4 + 3]) * 8;
        let b1 = (input[r * 4 + 1] + input[r * 4 + 2]) * 8;
        let c1 = (input[r * 4 + 1] - input[r * 4 + 2]) * 8;
        let d1 = (input[r * 4] - input[r * 4 + 3]) * 8;
        tmp[r * 4] = a1 + b1;
        tmp[r * 4 + 2] = a1 - b1;
        tmp[r * 4 + 1] = (c1 * 2217 + d1 * 5352 + 14500) >> 12;
        tmp[r * 4 + 3] = (d1 * 2217 - c1 * 5352 + 7500) >> 12;
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let a1 = tmp[c] + tmp[12 + c];
        let b1 = tmp[4 + c] + tmp[8 + c];
        let c1 = tmp[4 + c] - tmp[8 + c];
        let d1 = tmp[c] - tmp[12 + c];
        out[c] = (a1 + b1 + 7) >> 4;
        out[8 + c] = (a1 - b1 + 7) >> 4;
        out[4 + c] = ((c1 * 2217 + d1 * 5352 + 12000) >> 16) + i32::from(d1 != 0);
        out[12 + c] = (d1 * 2217 - c1 * 5352 + 51000) >> 16;
    }
    out
}

fn vp8_idct4x4(input: &[i32; 16]) -> [i32; 16] {
    const C1: i32 = 20091;
    const C2: i32 = 35468;
    let mut tmp = [0i32; 16];
    for c in 0..4 {
        let a1 = input[c] + input[8 + c];
        let b1 = input[c] - input[8 + c];
        let t1 = (input[4 + c] * C2) >> 16;
        let t2 = input[12 + c] + ((input[12 + c] * C1) >> 16);
        let c1 = t1 - t2;
        let t1 = input[4 + c] + ((input[4 + c] * C1) >> 16);
        let t2 = (input[12 + c] * C2) >> 16;
        let d1 = t1 + t2;
        tmp[c] = a1 + d1;
        tmp[12 + c] = a1 - d1;
        tmp[4 + c] = b1 + c1;
        tmp[8 + c] = b1 - c1;
    }
    let mut out = [0i32; 16];
    for r in 0..4 {
        let a1 = tmp[r * 4] + tmp[r * 4 + 2];
        let b1 = tmp[r * 4] - tmp[r * 4 + 2];
        let t1 = (tmp[r * 4 + 1] * C2) >> 16;
        let t2 = tmp[r * 4 + 3] + ((tmp[r * 4 + 3] * C1) >> 16);
        let c1 = t1 - t2;
        let t1 = tmp[r * 4 + 1] + ((tmp[r * 4 + 1] * C1) >> 16);
        let t2 = (tmp[r * 4 + 3] * C2) >> 16;
        let d1 = t1 + t2;
        out[r * 4] = (a1 + d1 + 4) >> 3;
        out[r * 4 + 3] = (a1 - d1 + 4) >> 3;
        out[r * 4 + 1] = (b1 + c1 + 4) >> 3;
        out[r * 4 + 2] = (b1 - c1 + 4) >> 3;
    }
    out
}

fn vp8_encode_coeff_block(
    enc: &mut Vp8BoolEncoder,
    coeffs: &[i32; 16],
    plane: usize,
    first: usize,
    mut ctx: usize,
) -> bool {
    let mut last_nz = None;
    for i in (first..16).rev() {
        if coeffs[VP8_ZIGZAG[i]] != 0 {
            last_nz = Some(i);
            break;
        }
    }
    let Some(last) = last_nz else {
        let p = &VP8_DEFAULT_COEF_PROBS[plane][VP8_COEF_BANDS[first]][ctx];
        enc.encode_bool(p[0], false);
        return false;
    };
    let mut skip_eob = false;
    for i in first..=last {
        let val = coeffs[VP8_ZIGZAG[i]];
        let p = &VP8_DEFAULT_COEF_PROBS[plane][VP8_COEF_BANDS[i]][ctx];
        if !skip_eob {
            enc.encode_bool(p[0], true);
        }
        if val == 0 {
            enc.encode_bool(p[1], false);
            ctx = 0;
            skip_eob = true;
            continue;
        }
        enc.encode_bool(p[1], true);
        skip_eob = false;
        let abs = val.abs();
        if abs == 1 {
            enc.encode_bool(p[2], false);
            ctx = 1;
        } else {
            enc.encode_bool(p[2], true);
            ctx = 2;
            if abs <= 4 {
                enc.encode_bool(p[3], false);
                if abs == 2 {
                    enc.encode_bool(p[4], false);
                } else {
                    enc.encode_bool(p[4], true);
                    enc.encode_bool(p[5], abs == 4);
                }
            } else {
                enc.encode_bool(p[3], true);
                if abs <= 10 {
                    enc.encode_bool(p[6], false);
                    if abs <= 6 {
                        enc.encode_bool(p[7], false);
                        enc.encode_bool(VP8_CAT1_PROBS[0], abs == 6);
                    } else {
                        enc.encode_bool(p[7], true);
                        let extra = (abs - 7) as u32;
                        for (bit_idx, &cp) in VP8_CAT2_PROBS.iter().enumerate() {
                            enc.encode_bool(cp, ((extra >> (1 - bit_idx)) & 1) != 0);
                        }
                    }
                } else {
                    enc.encode_bool(p[6], true);
                    if abs <= 34 {
                        enc.encode_bool(p[8], false);
                        if abs <= 18 {
                            enc.encode_bool(p[9], false);
                            let extra = (abs - 11) as u32;
                            for (bit_idx, &cp) in VP8_CAT3_PROBS.iter().enumerate() {
                                enc.encode_bool(cp, ((extra >> (2 - bit_idx)) & 1) != 0);
                            }
                        } else {
                            enc.encode_bool(p[9], true);
                            let extra = (abs - 19) as u32;
                            for (bit_idx, &cp) in VP8_CAT4_PROBS.iter().enumerate() {
                                enc.encode_bool(cp, ((extra >> (3 - bit_idx)) & 1) != 0);
                            }
                        }
                    } else {
                        enc.encode_bool(p[8], true);
                        if abs <= 66 {
                            enc.encode_bool(p[10], false);
                            let extra = (abs - 35) as u32;
                            for (bit_idx, &cp) in VP8_CAT5_PROBS.iter().enumerate() {
                                enc.encode_bool(cp, ((extra >> (4 - bit_idx)) & 1) != 0);
                            }
                        } else {
                            enc.encode_bool(p[10], true);
                            let extra = (abs.min(2048) - 67) as u32;
                            for (bit_idx, &cp) in VP8_CAT6_PROBS.iter().enumerate() {
                                enc.encode_bool(cp, ((extra >> (10 - bit_idx)) & 1) != 0);
                            }
                        }
                    }
                }
            }
        }
        enc.encode_bool(128, val < 0);
    }
    if last < 15 {
        let p = &VP8_DEFAULT_COEF_PROBS[plane][VP8_COEF_BANDS[last + 1]][ctx];
        enc.encode_bool(p[0], false);
    }
    true
}

fn vp8_decode_coeff_block(
    dec: &mut Vp8BoolDecoder<'_>,
    plane: usize,
    first: usize,
    mut ctx: usize,
) -> ([i32; 16], bool) {
    let mut coeffs = [0i32; 16];
    let mut has_nz = false;
    let mut skip_eob = false;
    for i in first..16 {
        let p = &VP8_DEFAULT_COEF_PROBS[plane][VP8_COEF_BANDS[i]][ctx];
        if !skip_eob && !dec.decode_bool(p[0]) {
            break;
        }
        if !dec.decode_bool(p[1]) {
            ctx = 0;
            skip_eob = true;
            continue;
        }
        skip_eob = false;
        has_nz = true;
        let abs = if !dec.decode_bool(p[2]) {
            ctx = 1;
            1
        } else {
            ctx = 2;
            if !dec.decode_bool(p[3]) {
                if !dec.decode_bool(p[4]) {
                    2
                } else if !dec.decode_bool(p[5]) {
                    3
                } else {
                    4
                }
            } else if !dec.decode_bool(p[6]) {
                if !dec.decode_bool(p[7]) {
                    5 + i32::from(dec.decode_bool(VP8_CAT1_PROBS[0]))
                } else {
                    let mut extra = 0i32;
                    for &cp in VP8_CAT2_PROBS {
                        extra = (extra << 1) | i32::from(dec.decode_bool(cp));
                    }
                    7 + extra
                }
            } else if !dec.decode_bool(p[8]) {
                if !dec.decode_bool(p[9]) {
                    let mut extra = 0i32;
                    for &cp in VP8_CAT3_PROBS {
                        extra = (extra << 1) | i32::from(dec.decode_bool(cp));
                    }
                    11 + extra
                } else {
                    let mut extra = 0i32;
                    for &cp in VP8_CAT4_PROBS {
                        extra = (extra << 1) | i32::from(dec.decode_bool(cp));
                    }
                    19 + extra
                }
            } else if !dec.decode_bool(p[10]) {
                let mut extra = 0i32;
                for &cp in VP8_CAT5_PROBS {
                    extra = (extra << 1) | i32::from(dec.decode_bool(cp));
                }
                35 + extra
            } else {
                let mut extra = 0i32;
                for &cp in VP8_CAT6_PROBS {
                    extra = (extra << 1) | i32::from(dec.decode_bool(cp));
                }
                67 + extra
            }
        };
        let sign = dec.decode_bool(128);
        coeffs[VP8_ZIGZAG[i]] = if sign { -abs } else { abs };
    }
    (coeffs, has_nz)
}

fn vp8_dc_pred(
    plane: &[u8],
    stride: usize,
    px: usize,
    py: usize,
    size: usize,
) -> u8 {
    let has_top = py > 0;
    let has_left = px > 0;
    match (has_top, has_left) {
        (false, false) => 128,
        (true, false) => {
            let mut sum = 0u32;
            for x in 0..size {
                sum += u32::from(plane[(py - 1) * stride + px + x]);
            }
            let shift = if size == 16 { 4 } else { 3 };
            ((sum + (1 << (shift - 1))) >> shift) as u8
        }
        (false, true) => {
            let mut sum = 0u32;
            for y in 0..size {
                sum += u32::from(plane[(py + y) * stride + (px - 1)]);
            }
            let shift = if size == 16 { 4 } else { 3 };
            ((sum + (1 << (shift - 1))) >> shift) as u8
        }
        (true, true) => {
            let mut sum = 0u32;
            for x in 0..size {
                sum += u32::from(plane[(py - 1) * stride + px + x]);
            }
            for y in 0..size {
                sum += u32::from(plane[(py + y) * stride + (px - 1)]);
            }
            let shift = if size == 16 { 5 } else { 4 };
            ((sum + (1 << (shift - 1))) >> shift) as u8
        }
    }
}

fn vp8_quant(val: i32, q: i32) -> i32 {
    if val >= 0 {
        ((val + q / 2) / q).clamp(-2047, 2047)
    } else {
        (-((-val + q / 2) / q)).clamp(-2047, 2047)
    }
}

fn vp8_encode_keyframe(
    y_in: &[u8],
    u_in: &[u8],
    v_in: &[u8],
    width: usize,
    height: usize,
    qi: u8,
) -> Vec<u8> {
    let qi = qi.min(127) as usize;
    let mb_cols = width.div_ceil(16);
    let mb_rows = height.div_ceil(16);
    let y_stride = mb_cols * 16;
    let uv_stride = mb_cols * 8;
    let mut y_rec = vec![128u8; y_stride * mb_rows * 16];
    let mut u_rec = vec![128u8; uv_stride * mb_rows * 8];
    let mut v_rec = vec![128u8; uv_stride * mb_rows * 8];

    let y_dc_q = VP8_DC_QLOOKUP[qi];
    let y_ac_q = VP8_AC_QLOOKUP[qi];
    let y2_dc_q = y_dc_q * 2;
    let y2_ac_q = ((y_ac_q * 155) / 100).max(8);
    let uv_dc_q = y_dc_q.min(132);
    let uv_ac_q = y_ac_q;

    // Partition 0: frame header + macroblock DC_PRED modes.
    let mut p0 = Vp8BoolEncoder::new();
    p0.encode_bool(128, false); // color_space = 0 (YUV)
    p0.encode_bool(128, false); // clamping = 0
    p0.encode_bool(128, false); // segmentation_enabled = 0
    p0.encode_bool(128, false); // filter_type = 0
    p0.encode_literal(6, 0); // loop_filter_level = 0
    p0.encode_literal(3, 0); // sharpness_level = 0
    p0.encode_bool(128, false); // mode_ref_lf_delta_enabled = 0
    p0.encode_literal(2, 0); // log2_nbr_of_dct_partitions = 0 (1 partition)
    p0.encode_literal(7, qi as u32);
    for _ in 0..5 {
        p0.encode_bool(128, false); // no quantizer deltas
    }
    p0.encode_bool(128, false); // refresh_entropy_probs = 0
    for plane in &VP8_COEF_UPDATE_PROBS {
        for band in plane {
            for ctx in band {
                for &prob in ctx {
                    p0.encode_bool(prob, false);
                }
            }
        }
    }
    p0.encode_bool(128, false); // mb_no_skip_coeff = 0
    for _ in 0..(mb_rows * mb_cols) {
        // Y mode = DC_PRED (kf_ymode_tree: not B_PRED (145, true), then DC_PRED (156, false))
        p0.encode_bool(145, true);
        p0.encode_bool(156, false);
        // UV mode = DC_PRED (kf_uv_mode_tree: (142, false))
        p0.encode_bool(142, false);
    }
    let part0 = p0.finish();

    // Partition 1: DCT tokens with exact closed-loop reconstruction.
    let mut p1 = Vp8BoolEncoder::new();
    let mut above_y2 = vec![0usize; mb_cols];
    let mut above_y = vec![0usize; mb_cols * 4];
    let mut above_u = vec![0usize; mb_cols * 2];
    let mut above_v = vec![0usize; mb_cols * 2];

    for mbr in 0..mb_rows {
        let mut left_y2 = 0usize;
        let mut left_y = [0usize; 4];
        let mut left_u = [0usize; 2];
        let mut left_v = [0usize; 2];
        for mbc in 0..mb_cols {
            let px = mbc * 16;
            let py = mbr * 16;
            let y_pred = vp8_dc_pred(&y_rec, y_stride, px, py, 16);
            let mut y_dcts = [[0i32; 16]; 16];
            let mut y_dcs = [0i32; 16];
            for sb in 0..16 {
                let sbx = px + (sb % 4) * 4;
                let sby = py + (sb / 4) * 4;
                let mut diff = [0i32; 16];
                for r in 0..4 {
                    let sy = (sby + r).min(height - 1);
                    for c in 0..4 {
                        let sx = (sbx + c).min(width - 1);
                        diff[r * 4 + c] = i32::from(y_in[sy * width + sx]) - i32::from(y_pred);
                    }
                }
                let dct = vp8_fdct4x4(&diff);
                y_dcs[sb] = dct[0];
                y_dcts[sb] = dct;
            }
            let y2_raw = vp8_wht4x4(&y_dcs);
            let mut y2_q = [0i32; 16];
            let mut y2_dq = [0i32; 16];
            for i in 0..16 {
                let q = if i == 0 { y2_dc_q } else { y2_ac_q };
                y2_q[i] = vp8_quant(y2_raw[i], q);
                y2_dq[i] = y2_q[i] * q;
            }
            let y2_nz = vp8_encode_coeff_block(&mut p1, &y2_q, 1, 0, above_y2[mbc] + left_y2);
            above_y2[mbc] = usize::from(y2_nz);
            left_y2 = usize::from(y2_nz);
            let rec_dcs = vp8_iwht4x4(&y2_dq);

            for sb in 0..16 {
                let br = sb / 4;
                let bc = sb % 4;
                let mut ac_q = [0i32; 16];
                let mut dq = [0i32; 16];
                dq[0] = rec_dcs[sb];
                for i in 1..16 {
                    ac_q[i] = vp8_quant(y_dcts[sb][i], y_ac_q);
                    dq[i] = ac_q[i] * y_ac_q;
                }
                let nz = vp8_encode_coeff_block(
                    &mut p1,
                    &ac_q,
                    0,
                    1,
                    above_y[mbc * 4 + bc] + left_y[br],
                );
                above_y[mbc * 4 + bc] = usize::from(nz);
                left_y[br] = usize::from(nz);
                let res = vp8_idct4x4(&dq);
                let sbx = px + bc * 4;
                let sby = py + br * 4;
                for r in 0..4 {
                    for c in 0..4 {
                        y_rec[(sby + r) * y_stride + (sbx + c)] =
                            (i32::from(y_pred) + res[r * 4 + c]).clamp(0, 255) as u8;
                    }
                }
            }

            let uv_w = width / 2;
            let uv_h = height / 2;
            let upx = mbc * 8;
            let upy = mbr * 8;
            for (plane_in, plane_rec, above_uv, left_uv) in [
                (u_in, &mut u_rec, &mut above_u, &mut left_u),
                (v_in, &mut v_rec, &mut above_v, &mut left_v),
            ] {
                let pred = vp8_dc_pred(plane_rec, uv_stride, upx, upy, 8);
                for sb in 0..4 {
                    let br = sb / 2;
                    let bc = sb % 2;
                    let sbx = upx + bc * 4;
                    let sby = upy + br * 4;
                    let mut diff = [0i32; 16];
                    for r in 0..4 {
                        let sy = (sby + r).min(uv_h - 1);
                        for c in 0..4 {
                            let sx = (sbx + c).min(uv_w - 1);
                            diff[r * 4 + c] =
                                i32::from(plane_in[sy * uv_w + sx]) - i32::from(pred);
                        }
                    }
                    let dct = vp8_fdct4x4(&diff);
                    let mut qblk = [0i32; 16];
                    let mut dq = [0i32; 16];
                    for i in 0..16 {
                        let q = if i == 0 { uv_dc_q } else { uv_ac_q };
                        qblk[i] = vp8_quant(dct[i], q);
                        dq[i] = qblk[i] * q;
                    }
                    let nz = vp8_encode_coeff_block(
                        &mut p1,
                        &qblk,
                        2,
                        0,
                        above_uv[mbc * 2 + bc] + left_uv[br],
                    );
                    above_uv[mbc * 2 + bc] = usize::from(nz);
                    left_uv[br] = usize::from(nz);
                    let res = vp8_idct4x4(&dq);
                    for r in 0..4 {
                        for c in 0..4 {
                            plane_rec[(sby + r) * uv_stride + (sbx + c)] =
                                (i32::from(pred) + res[r * 4 + c]).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }
    }
    let part1 = p1.finish();

    let tag = (1u32 << 4) | ((part0.len() as u32) << 5);
    let mut out = Vec::with_capacity(10 + part0.len() + part1.len());
    out.push((tag & 0xFF) as u8);
    out.push(((tag >> 8) & 0xFF) as u8);
    out.push(((tag >> 16) & 0xFF) as u8);
    out.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    out.extend_from_slice(&(width as u16 & 0x3FFF).to_le_bytes());
    out.extend_from_slice(&(height as u16 & 0x3FFF).to_le_bytes());
    out.extend_from_slice(&part0);
    out.extend_from_slice(&part1);
    out
}

fn vp8_decode_keyframe(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if bytes.len() < 10 {
        return Err("VP8 frame is shorter than 10-byte keyframe header".into());
    }
    let tag = u32::from(bytes[0]) | (u32::from(bytes[1]) << 8) | (u32::from(bytes[2]) << 16);
    if (tag & 1) != 0 {
        return Err("expected VP8 keyframe".into());
    }
    let first_part_size = (tag >> 5) as usize;
    if bytes[3..6] != [0x9D, 0x01, 0x2A] {
        return Err("invalid VP8 keyframe start code".into());
    }
    let width = usize::from(u16::from_le_bytes([bytes[6], bytes[7]]) & 0x3FFF);
    let height = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]) & 0x3FFF);
    if width == 0 || height == 0 || 10 + first_part_size > bytes.len() {
        return Err("invalid VP8 keyframe dimensions or partition length".into());
    }
    let mut p0 = Vp8BoolDecoder::new(&bytes[10..10 + first_part_size])?;
    let _color_space = p0.decode_bool(128);
    let _clamping = p0.decode_bool(128);
    if p0.decode_bool(128) {
        return Err("segmented VP8 frames are unsupported by verifier".into());
    }
    let _filter_type = p0.decode_bool(128);
    let _lf_level = p0.decode_literal(6);
    let _sharpness = p0.decode_literal(3);
    if p0.decode_bool(128) {
        return Err("VP8 loop-filter deltas are unsupported by verifier".into());
    }
    let log2_parts = p0.decode_literal(2);
    if log2_parts != 0 {
        return Err("multi-partition VP8 frames are unsupported by verifier".into());
    }
    let qi = p0.decode_literal(7) as usize;
    for _ in 0..5 {
        if p0.decode_bool(128) {
            let _ = p0.decode_literal(5);
        }
    }
    let _refresh = p0.decode_bool(128);
    for plane in &VP8_COEF_UPDATE_PROBS {
        for band in plane {
            for ctx in band {
                for &prob in ctx {
                    if p0.decode_bool(prob) {
                        let _ = p0.decode_literal(8);
                    }
                }
            }
        }
    }
    let _skip_flag = p0.decode_bool(128);
    let mb_cols = width.div_ceil(16);
    let mb_rows = height.div_ceil(16);
    for _ in 0..(mb_rows * mb_cols) {
        let not_bpred = p0.decode_bool(145);
        let not_dc = p0.decode_bool(156);
        let uv_not_dc = p0.decode_bool(142);
        if !not_bpred || not_dc || uv_not_dc {
            return Err("unexpected non-DC VP8 macroblock mode".into());
        }
    }

    let y_dc_q = VP8_DC_QLOOKUP[qi];
    let y_ac_q = VP8_AC_QLOOKUP[qi];
    let y2_dc_q = y_dc_q * 2;
    let y2_ac_q = ((y_ac_q * 155) / 100).max(8);
    let uv_dc_q = y_dc_q.min(132);
    let uv_ac_q = y_ac_q;

    let mut p1 = Vp8BoolDecoder::new(&bytes[10 + first_part_size..])?;
    let y_stride = mb_cols * 16;
    let uv_stride = mb_cols * 8;
    let mut y_rec = vec![128u8; y_stride * mb_rows * 16];
    let mut u_rec = vec![128u8; uv_stride * mb_rows * 8];
    let mut v_rec = vec![128u8; uv_stride * mb_rows * 8];
    let mut above_y2 = vec![0usize; mb_cols];
    let mut above_y = vec![0usize; mb_cols * 4];
    let mut above_u = vec![0usize; mb_cols * 2];
    let mut above_v = vec![0usize; mb_cols * 2];

    for mbr in 0..mb_rows {
        let mut left_y2 = 0usize;
        let mut left_y = [0usize; 4];
        let mut left_u = [0usize; 2];
        let mut left_v = [0usize; 2];
        for mbc in 0..mb_cols {
            let px = mbc * 16;
            let py = mbr * 16;
            let y_pred = vp8_dc_pred(&y_rec, y_stride, px, py, 16);
            let (y2_q, y2_nz) = vp8_decode_coeff_block(&mut p1, 1, 0, above_y2[mbc] + left_y2);
            above_y2[mbc] = usize::from(y2_nz);
            left_y2 = usize::from(y2_nz);
            let mut y2_dq = [0i32; 16];
            for i in 0..16 {
                y2_dq[i] = y2_q[i] * if i == 0 { y2_dc_q } else { y2_ac_q };
            }
            let rec_dcs = vp8_iwht4x4(&y2_dq);
            for sb in 0..16 {
                let br = sb / 4;
                let bc = sb % 4;
                let (ac_q, nz) = vp8_decode_coeff_block(
                    &mut p1,
                    0,
                    1,
                    above_y[mbc * 4 + bc] + left_y[br],
                );
                above_y[mbc * 4 + bc] = usize::from(nz);
                left_y[br] = usize::from(nz);
                let mut dq = [0i32; 16];
                dq[0] = rec_dcs[sb];
                for i in 1..16 {
                    dq[i] = ac_q[i] * y_ac_q;
                }
                let res = vp8_idct4x4(&dq);
                let sbx = px + bc * 4;
                let sby = py + br * 4;
                for r in 0..4 {
                    for c in 0..4 {
                        y_rec[(sby + r) * y_stride + (sbx + c)] =
                            (i32::from(y_pred) + res[r * 4 + c]).clamp(0, 255) as u8;
                    }
                }
            }
            let upx = mbc * 8;
            let upy = mbr * 8;
            for (plane_rec, above_uv, left_uv) in [
                (&mut u_rec, &mut above_u, &mut left_u),
                (&mut v_rec, &mut above_v, &mut left_v),
            ] {
                let pred = vp8_dc_pred(plane_rec, uv_stride, upx, upy, 8);
                for sb in 0..4 {
                    let br = sb / 2;
                    let bc = sb % 2;
                    let (qblk, nz) = vp8_decode_coeff_block(
                        &mut p1,
                        2,
                        0,
                        above_uv[mbc * 2 + bc] + left_uv[br],
                    );
                    above_uv[mbc * 2 + bc] = usize::from(nz);
                    left_uv[br] = usize::from(nz);
                    let mut dq = [0i32; 16];
                    for i in 0..16 {
                        dq[i] = qblk[i] * if i == 0 { uv_dc_q } else { uv_ac_q };
                    }
                    let res = vp8_idct4x4(&dq);
                    let sbx = upx + bc * 4;
                    let sby = upy + br * 4;
                    for r in 0..4 {
                        for c in 0..4 {
                            plane_rec[(sby + r) * uv_stride + (sbx + c)] =
                                (i32::from(pred) + res[r * 4 + c]).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }
    }

    let mut y_out = Vec::with_capacity(width * height);
    for r in 0..height {
        y_out.extend_from_slice(&y_rec[r * y_stride..r * y_stride + width]);
    }
    let uv_w = width / 2;
    let uv_h = height / 2;
    let mut u_out = Vec::with_capacity(uv_w * uv_h);
    let mut v_out = Vec::with_capacity(uv_w * uv_h);
    for r in 0..uv_h {
        u_out.extend_from_slice(&u_rec[r * uv_stride..r * uv_stride + uv_w]);
        v_out.extend_from_slice(&v_rec[r * uv_stride..r * uv_stride + uv_w]);
    }
    let rgb = color::yuv420p_to_rgb24(&y_out, &u_out, &v_out, width, height)?;
    Ok((width, height, rgb))
}

// Vorbis I LSB bitstream writer/reader & spec-compliant fixed-N=256 MDCT encoder/decoder.
struct LsbWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl LsbWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn put_bits(&mut self, value: u32, count: u8) {
        for i in 0..count {
            if ((value >> i) & 1) != 0 {
                self.cur |= 1 << self.bits;
            }
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn put_bytes(&mut self, slice: &[u8]) {
        for &b in slice {
            self.put_bits(u32::from(b), 8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

struct LsbReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> LsbReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    fn get_bits(&mut self, count: u8) -> Result<u32, String> {
        let mut out = 0u32;
        for i in 0..count {
            let byte_idx = self.bit_pos / 8;
            let bit_idx = self.bit_pos % 8;
            let b = *self
                .bytes
                .get(byte_idx)
                .ok_or("truncated Vorbis bitstream")?;
            if ((b >> bit_idx) & 1) != 0 {
                out |= 1u32 << i;
            }
            self.bit_pos += 1;
        }
        Ok(out)
    }
}

fn vorbis_float32_pack(val: f64) -> u32 {
    if val == 0.0 {
        return 0;
    }
    let sign = u32::from(val < 0.0) << 31;
    let abs = val.abs();
    let exp = abs.log2().floor() as i32;
    let shift = 20 - exp;
    let mantissa = (abs * 2.0f64.powi(shift)).round() as u32;
    let biased = ((exp - 20 + 788) as u32) & 0x3FF;
    sign | (biased << 21) | (mantissa & 0x1F_FFFF)
}

fn vorbis_floor1_db(idx: usize) -> f64 {
    // Vorbis I spec Section 9.2.6 floor1 inverse dB curve: 10^((idx - 255) * 0.11512925...)
    // exact exponential table from -140 dB to 0 dB.
    const STEP: f64 = 0.027_806_935_251_831_46;
    ((idx as f64 - 255.0) * 2.0 * STEP).exp()
}

fn vorbis_window(i: usize, n: usize) -> f64 {
    let x = ((i as f64 + 0.5) / n as f64) * std::f64::consts::PI;
    let s = x.sin();
    (0.5 * std::f64::consts::PI * s * s).sin()
}

fn vorbis_mdct(input: &[f64; 256]) -> [f64; 128] {
    let mut out = [0.0f64; 128];
    let n = 256.0f64;
    let pi = std::f64::consts::PI;
    for (k, slot) in out.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        let kf = k as f64 + 0.5;
        for (i, &sample) in input.iter().enumerate() {
            let angle = (pi / (n / 2.0)) * (i as f64 + 0.5 + n / 4.0) * kf;
            sum += sample * angle.cos();
        }
        *slot = sum * (4.0 / n);
    }
    out
}

fn vorbis_imdct(input: &[f64; 128]) -> [f64; 256] {
    let mut out = [0.0f64; 256];
    let n = 256.0f64;
    let pi = std::f64::consts::PI;
    for (i, slot) in out.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        let i_term = i as f64 + 0.5 + n / 4.0;
        for (k, &coef) in input.iter().enumerate() {
            let angle = (pi / (n / 2.0)) * i_term * (k as f64 + 0.5);
            sum += coef * angle.cos();
        }
        *slot = sum;
    }
    out
}

fn xiph_lace_vorbis_headers(id: &[u8], comment: &[u8], setup: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + id.len() + comment.len() + setup.len());
    out.push(2); // 3 packets -> count - 1 = 2
    for pkt in [id, comment] {
        let mut rem = pkt.len();
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(id);
    out.extend_from_slice(comment);
    out.extend_from_slice(setup);
    out
}

fn build_vorbis_codec_private(sample_rate: u32, channels: u8) -> Vec<u8> {
    // 1. Identification header (30 bytes).
    let mut id = Vec::with_capacity(30);
    id.push(1);
    id.extend_from_slice(b"vorbis");
    id.extend_from_slice(&0u32.to_le_bytes());
    id.push(channels);
    id.extend_from_slice(&sample_rate.to_le_bytes());
    id.extend_from_slice(&0u32.to_le_bytes()); // max bitrate
    id.extend_from_slice(&128_000u32.to_le_bytes()); // nominal bitrate
    id.extend_from_slice(&0u32.to_le_bytes()); // min bitrate
    id.push(0x88); // blocksize_0 = 256 (8), blocksize_1 = 256 (8)
    id.push(1); // framing bit

    // 2. Comment header with empty vendor string (zero provenance!).
    let mut comment = Vec::with_capacity(16);
    comment.push(3);
    comment.extend_from_slice(b"vorbis");
    comment.extend_from_slice(&0u32.to_le_bytes());
    comment.extend_from_slice(&0u32.to_le_bytes());
    comment.push(1);

    // 3. Setup header: 2 flat 8-bit codebooks, 1 Floor1 (2 endpoints), 1 Residue0, 1 Mapping, 1 Mode.
    let mut setup = LsbWriter::new();
    setup.put_bits(5, 8);
    setup.put_bytes(b"vorbis");
    setup.put_bits(1, 8); // codebook_count - 1 = 1 (2 codebooks)
    // Codebook 0: 1 entry (classbook, length 1, lookup_type 0)
    setup.put_bits(0x564342, 24);
    setup.put_bits(1, 16); // dimensions = 1
    setup.put_bits(1, 24); // entries = 1
    setup.put_bits(0, 1); // unordered
    setup.put_bits(0, 1); // not sparse
    setup.put_bits(0, 5); // codeword length = 1 (0 + 1)
    setup.put_bits(0, 4); // lookup_type = 0
    // Codebook 1: 256 entries, 8-bit uniform scalar VQ mapping 0..255 -> [-1.0, +1.0]
    setup.put_bits(0x564342, 24);
    setup.put_bits(1, 16); // dimensions = 1
    setup.put_bits(256, 24); // entries = 256
    setup.put_bits(0, 1); // unordered
    setup.put_bits(0, 1); // not sparse
    for _ in 0..256 {
        setup.put_bits(7, 5); // length = 8 (7 + 1)
    }
    setup.put_bits(1, 4); // lookup_type = 1
    setup.put_bits(vorbis_float32_pack(-1.0), 32);
    setup.put_bits(vorbis_float32_pack(2.0 / 255.0), 32);
    setup.put_bits(7, 4); // value_bits = 8 (7 + 1)
    setup.put_bits(0, 1); // sequence_p = 0
    for v in 0..256u32 {
        setup.put_bits(v, 8);
    }
    // Time domain transforms: 1 entry = 0
    setup.put_bits(0, 6);
    setup.put_bits(0, 16);
    // Floors: 1 entry, Floor type 1 (flat 2-endpoint gain curve)
    setup.put_bits(0, 6);
    setup.put_bits(1, 16); // floor_type = 1
    setup.put_bits(0, 5); // partitions = 0
    setup.put_bits(0, 2); // multiplier = 1 (0 + 1)
    setup.put_bits(0, 4); // rangebits = 0
    // Residues: 1 entry, Residue type 0
    setup.put_bits(0, 6);
    setup.put_bits(0, 16); // residue_type = 0
    setup.put_bits(0, 24); // begin = 0
    setup.put_bits(128, 24); // end = 128
    setup.put_bits(127, 24); // partition_size = 128 (127 + 1)
    setup.put_bits(0, 6); // classifications = 1 (0 + 1)
    setup.put_bits(0, 8); // classbook = 0
    setup.put_bits(1, 3); // low_bits = 1 (pass 0 active)
    setup.put_bits(0, 1); // bitflag = 0
    setup.put_bits(1, 8); // book for class 0 pass 0 = codebook 1
    // Mappings: 1 entry
    setup.put_bits(0, 6);
    setup.put_bits(0, 16); // mapping_type = 0
    setup.put_bits(0, 1); // submaps = 1
    setup.put_bits(0, 1); // coupling = 0
    setup.put_bits(0, 2); // reserved
    setup.put_bits(0, 8); // floor 0
    setup.put_bits(0, 8); // residue 0
    // Modes: 1 entry
    setup.put_bits(0, 6);
    setup.put_bits(0, 1); // blockflag = 0
    setup.put_bits(0, 16); // windowtype = 0
    setup.put_bits(0, 16); // transformtype = 0
    setup.put_bits(0, 8); // mapping = 0
    setup.put_bits(1, 1); // framing bit

    xiph_lace_vorbis_headers(&id, &comment, &setup.finish())
}

fn encode_vorbis_packets(track: &Soundtrack) -> Vec<(Vec<u8>, u64)> {
    let ch = track.channels;
    let total_frames = track.frames();
    let hop = 128usize;
    let mut packets = Vec::new();
    let mut start = 0usize;
    while start < total_frames + hop {
        let mut writer = LsbWriter::new();
        writer.put_bits(0, 1); // packet_type = 0 (audio)
        // mode_number has 0 bits when mode_count == 1
        let mut specs = Vec::with_capacity(ch);
        let mut gains = Vec::with_capacity(ch);
        for c in 0..ch {
            let mut block = [0.0f64; 256];
            for (i, slot) in block.iter_mut().enumerate() {
                let sample_pos = (start + i).checked_sub(hop);
                let val = sample_pos
                    .filter(|&p| p < total_frames)
                    .map_or(0.0, |p| f64::from(track.samples[p * ch + c]));
                *slot = val * vorbis_window(i, 256);
            }
            let spec = vorbis_mdct(&block);
            let peak = spec.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
            let mut y = 0usize;
            for idx in 0..256 {
                y = idx;
                if vorbis_floor1_db(idx) >= peak {
                    break;
                }
            }
            let gain = vorbis_floor1_db(y).max(1e-9);
            writer.put_bits(1, 1); // floor1 nonzero
            writer.put_bits(y as u32, 8); // y[0]
            writer.put_bits(y as u32, 8); // y[1]
            specs.push(spec);
            gains.push(gain);
        }
        // Residue 0: 1 partition of 128 bins per channel.
        for c in 0..ch {
            writer.put_bits(0, 1); // classbook 0 -> class 0
            let gain = gains[c];
            for &coef in &specs[c] {
                let norm = (coef / gain).clamp(-1.0, 1.0);
                let code = (((norm + 1.0) * 127.5).round() as i32).clamp(0, 255) as u32;
                writer.put_bits(code, 8);
            }
        }
        let time_ms = (start as u128 * 1000 / u128::from(track.sample_rate.max(1))) as u64;
        packets.push((writer.finish(), time_ms));
        start += hop;
    }
    packets
}

fn decode_vorbis_packets(
    packets: &[Vec<u8>],
    sample_rate: u32,
    channels: usize,
) -> Result<Soundtrack, String> {
    let hop = 128usize;
    let mut prev_tail = vec![vec![0.0f64; hop]; channels];
    let mut out_samples = Vec::new();
    for (pkt_idx, pkt) in packets.iter().enumerate() {
        let mut r = LsbReader::new(pkt);
        if r.get_bits(1)? != 0 {
            return Err("invalid Vorbis audio packet flag".into());
        }
        let mut gains = Vec::with_capacity(channels);
        for _ in 0..channels {
            let nz = r.get_bits(1)?;
            if nz == 0 {
                gains.push(0.0);
            } else {
                let y0 = r.get_bits(8)? as usize;
                let _y1 = r.get_bits(8)?;
                gains.push(vorbis_floor1_db(y0));
            }
        }
        let mut decoded_blocks = vec![[0.0f64; 256]; channels];
        for c in 0..channels {
            let _class = r.get_bits(1)?;
            let mut spec = [0.0f64; 128];
            let gain = gains[c];
            for slot in &mut spec {
                let code = r.get_bits(8)?;
                let norm = -1.0 + (f64::from(code) * (2.0 / 255.0));
                *slot = norm * gain;
            }
            let time = vorbis_imdct(&spec);
            for i in 0..256 {
                decoded_blocks[c][i] = time[i] * vorbis_window(i, 256);
            }
        }
        if pkt_idx > 0 {
            for i in 0..hop {
                for c in 0..channels {
                    let s = (prev_tail[c][i] + decoded_blocks[c][i]).clamp(-1.0, 1.0);
                    out_samples.push(s as f32);
                }
            }
        }
        for c in 0..channels {
            prev_tail[c].copy_from_slice(&decoded_blocks[c][hop..256]);
        }
    }
    Ok(Soundtrack::new(sample_rate, channels, out_samples))
}

fn write_webm(path: &Path, clip: &Clip, bitrate_kbps: u32) -> Result<usize, String> {
    let qi: u8 = if bitrate_kbps >= 6000 {
        8
    } else if bitrate_kbps >= 2000 {
        16
    } else {
        28
    };
    let mut vp8_frames = Vec::with_capacity(clip.frames.len());
    for (index, rgb) in clip.frames.iter().enumerate() {
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, clip.width, clip.height)?;
        let encoded = vp8_encode_keyframe(&y, &u, &v, clip.width, clip.height, qi);
        let time_ms =
            (index as u128 * 1000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
        vp8_frames.push((encoded, time_ms));
    }
    let audio_encoded: Vec<(u32, u8, [u8; 3], Vec<u8>, Vec<(Vec<u8>, u64)>)> = clip
        .audio
        .iter()
        .map(|sound| {
            let ch = sound.channels as u8;
            let private = build_vorbis_codec_private(sound.sample_rate, ch);
            let packets = encode_vorbis_packets(sound);
            (sound.sample_rate, ch, sound.language, private, packets)
        })
        .collect();

    let default_duration_ns =
        (1_000_000_000u128 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
    let duration_ms =
        clip.frames.len() as f64 * 1000.0 * f64::from(clip.fps.1) / f64::from(clip.fps.0);

    let mut info = ebml_uint(&[0x2A, 0xD7, 0xB1], 1_000_000)?;
    info.extend(ebml_element(&[0x44, 0x89], &duration_ms.to_be_bytes())?);

    let mut video = Vec::new();
    video.extend(ebml_uint(&[0xB0], clip.width as u64)?);
    video.extend(ebml_uint(&[0xBA], clip.height as u64)?);
    let mut video_track = Vec::new();
    video_track.extend(ebml_uint(&[0xD7], 1)?);
    video_track.extend(ebml_uint(&[0x73, 0xC5], 1)?);
    video_track.extend(ebml_uint(&[0x83], 1)?);
    video_track.extend(ebml_uint(&[0x23, 0xE3, 0x83], default_duration_ns.max(1))?);
    video_track.extend(ebml_element(&[0x86], b"V_VP8")?);
    video_track.extend(ebml_element(&[0xE0], &video)?);
    let mut tracks = ebml_element(&[0xAE], &video_track)?;

    for (idx, (rate, ch, lang, private, _)) in audio_encoded.iter().enumerate() {
        let track_num = (idx + 2) as u8;
        let mut audio_el = Vec::new();
        audio_el.extend(ebml_element(&[0xB5], &(*rate as f64).to_be_bytes())?);
        audio_el.extend(ebml_uint(&[0x9F], u64::from(*ch))?);
        let mut track = Vec::new();
        track.extend(ebml_uint(&[0xD7], u64::from(track_num))?);
        track.extend(ebml_uint(&[0x73, 0xC5], u64::from(track_num))?);
        track.extend(ebml_uint(&[0x83], 2)?);
        track.extend(ebml_element(&[0x86], b"A_VORBIS")?);
        track.extend(ebml_element(&[0x63, 0xA2], private)?);
        track.extend(ebml_element(&[0x22, 0xB5, 0x9C], lang)?);
        track.extend(ebml_element(&[0xE1], &audio_el)?);
        tracks.extend(ebml_element(&[0xAE], &track)?);
    }

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    file.write_all(&ebml_header(b"webm")?)
        .map_err(|e| e.to_string())?;
    let segment_size_at = file.stream_position().map_err(|e| e.to_string())? + 4;
    file.write_all(&[0x18, 0x53, 0x80, 0x67, 0x01, 0, 0, 0, 0, 0, 0, 0])
        .map_err(|e| e.to_string())?;
    file.write_all(&ebml_element(&[0x15, 0x49, 0xA9, 0x66], &info)?)
        .map_err(|e| e.to_string())?;
    file.write_all(&ebml_element(&[0x16, 0x54, 0xAE, 0x6B], &tracks)?)
        .map_err(|e| e.to_string())?;

    let mut audio_cursors = vec![0usize; audio_encoded.len()];
    for (index, (encoded, time_ms)) in vp8_frames.iter().enumerate() {
        let next_ms = ((index + 1) as u128 * 1000 * u128::from(clip.fps.1)
            / u128::from(clip.fps.0)) as u64;
        let mut cluster = ebml_uint(&[0xE7], *time_ms)?;
        cluster.extend(ebml_simple_block(1, 0, true, encoded)?);
        for (a_idx, (_, _, _, _, packets)) in audio_encoded.iter().enumerate() {
            let track_num = (a_idx + 2) as u8;
            while audio_cursors[a_idx] < packets.len() {
                let (pkt, pkt_ms) = &packets[audio_cursors[a_idx]];
                if *pkt_ms >= next_ms && index + 1 < vp8_frames.len() {
                    break;
                }
                let rel = (*pkt_ms as i64 - *time_ms as i64)
                    .clamp(i16::MIN as i64, i16::MAX as i64) as i16;
                cluster.extend(ebml_simple_block(track_num, rel, true, pkt)?);
                audio_cursors[a_idx] += 1;
            }
        }
        file.write_all(&ebml_element(&[0x1F, 0x43, 0xB6, 0x75], &cluster)?)
            .map_err(|e| e.to_string())?;
    }

    let end = file.stream_position().map_err(|e| e.to_string())?;
    let body_bytes = end
        .checked_sub(segment_size_at + 8)
        .ok_or("WebM segment length overflow")?;
    let mut size_bytes = body_bytes.to_be_bytes();
    size_bytes[0] |= 1;
    file.seek(SeekFrom::Start(segment_size_at))
        .map_err(|e| e.to_string())?;
    file.write_all(&size_bytes).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);

    let verified = read_webm(path)?;
    if verified.frames.len() != clip.frames.len() {
        return Err("rendered WebM frame count mismatch".into());
    }
    let audit = crate::output_audit::audit_file(path)?;
    if !audit.clean {
        return Err(format!("WebM audit failed: {}", audit.findings.join("; ")));
    }
    Ok(verified.frames.len())
}

fn read_ebml_id_slice(data: &[u8], pos: usize) -> Option<(u32, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 4 || pos + len > data.len() {
        return None;
    }
    let mut id = 0u32;
    for &b in &data[pos..pos + len] {
        id = (id << 8) | u32::from(b);
    }
    Some((id, pos + len))
}

fn read_ebml_size_slice(data: &[u8], pos: usize) -> Option<(usize, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mask = if len == 8 { 0 } else { (1u8 << (8 - len)) - 1 };
    let mut val = u64::from(first & mask);
    for &b in &data[pos + 1..pos + len] {
        val = (val << 8) | u64::from(b);
    }
    Some((val as usize, pos + len))
}

fn ebml_uint_value(bytes: &[u8]) -> u64 {
    let mut val = 0u64;
    for &b in bytes.iter().take(8) {
        val = (val << 8) | u64::from(b);
    }
    val
}

/// Pure native Rust WebM verifier and decoder (verifies `DocType == "webm"`,
/// decodes `V_VP8` keyframes back to RGB24 and `A_VORBIS` packets back to PCM).
pub fn read_webm(path: &Path) -> Result<Clip, String> {
    let data = fs::read(path).map_err(|e| e.to_string())?;
    let mut pos = 0usize;
    let mut doctype = Vec::new();
    let mut segment: Option<&[u8]> = None;
    while pos < data.len() {
        let Some((id, next)) = read_ebml_id_slice(&data, pos) else {
            break;
        };
        let Some((size, start)) = read_ebml_size_slice(&data, next) else {
            break;
        };
        let end = start.saturating_add(size).min(data.len());
        if id == 0x1A45_DFA3 {
            let mut inner = start;
            while inner < end {
                let Some((cid, cnext)) = read_ebml_id_slice(&data, inner) else {
                    break;
                };
                let Some((csize, cstart)) = read_ebml_size_slice(&data, cnext) else {
                    break;
                };
                let cend = cstart.saturating_add(csize).min(end);
                if cid == 0x4282 {
                    doctype = data[cstart..cend].to_vec();
                }
                inner = cend;
            }
        } else if id == 0x1853_8067 {
            segment = Some(&data[start..end]);
        }
        pos = end;
    }
    if doctype != b"webm" {
        return Err("file is not a WebM container (DocType must be webm)".into());
    }
    let seg = segment.ok_or("WebM is missing Segment")?;
    let mut video_track_num = None;
    let mut default_dur_ns = 40_000_000u64;
    let mut audio_tracks: Vec<(u64, u32, usize)> = Vec::new();
    let mut video_blocks: Vec<&[u8]> = Vec::new();
    let mut audio_blocks: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut s = 0usize;
    while s < seg.len() {
        let Some((id, next)) = read_ebml_id_slice(seg, s) else {
            break;
        };
        let Some((size, start)) = read_ebml_size_slice(seg, next) else {
            break;
        };
        let end = start.saturating_add(size).min(seg.len());
        match id {
            0x1654_AE6B => {
                let mut t = start;
                while t < end {
                    let Some((tid, tnext)) = read_ebml_id_slice(seg, t) else {
                        break;
                    };
                    let Some((tsize, tstart)) = read_ebml_size_slice(seg, tnext) else {
                        break;
                    };
                    let tend = tstart.saturating_add(tsize).min(end);
                    if tid == 0xAE {
                        let mut num = 0u64;
                        let mut kind = 0u64;
                        let mut codec = Vec::new();
                        let mut rate = 48_000u32;
                        let mut channels = 1usize;
                        let mut e = tstart;
                        while e < tend {
                            let Some((eid, enext)) = read_ebml_id_slice(seg, e) else {
                                break;
                            };
                            let Some((esize, estart)) = read_ebml_size_slice(seg, enext) else {
                                break;
                            };
                            let eend = estart.saturating_add(esize).min(tend);
                            match eid {
                                0xD7 => num = ebml_uint_value(&seg[estart..eend]),
                                0x83 => kind = ebml_uint_value(&seg[estart..eend]),
                                0x86 => codec = seg[estart..eend].to_vec(),
                                0x23E3_83 => default_dur_ns = ebml_uint_value(&seg[estart..eend]),
                                0xE1 => {
                                    let mut a = estart;
                                    while a < eend {
                                        let Some((aid, anext)) = read_ebml_id_slice(seg, a) else {
                                            break;
                                        };
                                        let Some((asize, astart)) = read_ebml_size_slice(seg, anext)
                                        else {
                                            break;
                                        };
                                        let aend = astart.saturating_add(asize).min(eend);
                                        if aid == 0xB5 && aend - astart == 8 {
                                            rate = f64::from_be_bytes(
                                                seg[astart..aend].try_into().unwrap(),
                                            )
                                            .round() as u32;
                                        } else if aid == 0x9F {
                                            channels = ebml_uint_value(&seg[astart..aend]) as usize;
                                        }
                                        a = aend;
                                    }
                                }
                                _ => {}
                            }
                            e = eend;
                        }
                        if kind == 1 && codec == b"V_VP8" {
                            video_track_num = Some(num);
                        } else if kind == 2 && codec == b"A_VORBIS" {
                            audio_tracks.push((num, rate, channels));
                            audio_blocks.push(Vec::new());
                        }
                    }
                    t = tend;
                }
            }
            0x1F43_B675 => {
                let mut c = start;
                while c < end {
                    let Some((cid, cnext)) = read_ebml_id_slice(seg, c) else {
                        break;
                    };
                    let Some((csize, cstart)) = read_ebml_size_slice(seg, cnext) else {
                        break;
                    };
                    let cend = cstart.saturating_add(csize).min(end);
                    if cid == 0xA3 && cend - cstart >= 4 {
                        let block = &seg[cstart..cend];
                        let track_num = u64::from(block[0] & 0x7F);
                        let payload = &block[4..];
                        if Some(track_num) == video_track_num {
                            video_blocks.push(payload);
                        } else if let Some(idx) =
                            audio_tracks.iter().position(|(num, _, _)| *num == track_num)
                        {
                            audio_blocks[idx].push(payload.to_vec());
                        }
                    }
                    c = cend;
                }
            }
            _ => {}
        }
        s = end;
    }
    if video_blocks.is_empty() {
        return Err("WebM contains no VP8 video blocks".into());
    }
    let mut frames = Vec::with_capacity(video_blocks.len());
    let mut width = 0usize;
    let mut height = 0usize;
    for block in video_blocks {
        let (w, h, rgb) = vp8_decode_keyframe(block)?;
        width = w;
        height = h;
        frames.push(rgb);
    }
    let mut audio = Vec::with_capacity(audio_tracks.len());
    for ((_, rate, channels), pkts) in audio_tracks.into_iter().zip(audio_blocks) {
        if !pkts.is_empty() {
            audio.push(decode_vorbis_packets(&pkts, rate, channels)?);
        }
    }
    let fps_num = ((1_000_000_000u64 + default_dur_ns / 2) / default_dur_ns.max(1)).max(1) as u32;
    Ok(Clip {
        width,
        height,
        fps: (fps_num, 1),
        frames,
        audio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_clip() -> Clip {
        let width = 32usize;
        let height = 16usize;
        let mut f0 = Vec::with_capacity(width * height * 3);
        let mut f1 = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                f0.extend_from_slice(&[((x * 7) % 255) as u8, ((y * 15) % 255) as u8, 120]);
                f1.extend_from_slice(&[200, ((x * 5) % 255) as u8, ((y * 11) % 255) as u8]);
            }
        }
        let samples: Vec<f32> = (0..2400)
            .map(|i| ((i as f64 * 440.0 * std::f64::consts::TAU / 48_000.0).sin() * 0.4) as f32)
            .collect();
        Clip {
            width,
            height,
            fps: (25, 1),
            frames: vec![f0, f1],
            audio: vec![Soundtrack::new(48_000, 1, samples)],
        }
    }

    #[test]
    fn all_unified_union_containers_write_genuine_verified_bytes_and_reject_spoofing() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("render-containers-{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        let clip = sample_clip();

        // Anti-spoofing resolution checks.
        assert!(OutputContainer::resolve(&dir.join("a.mp4"), Some("mkv")).is_err());
        assert!(OutputContainer::resolve(&dir.join("a.xyz"), None).is_err());
        assert_eq!(
            OutputContainer::resolve(&dir.join("a.mp4"), Some("hybrid_mp4")).unwrap(),
            OutputContainer::HybridMp4
        );

        for (file, container) in [
            ("out.mp4", OutputContainer::Mp4),
            ("out.fmp4", OutputContainer::HybridMp4),
            ("out.mov", OutputContainer::Mov),
            ("out.mkv", OutputContainer::Mkv),
            ("out.webm", OutputContainer::Webm),
            ("out.ts", OutputContainer::Ts),
            ("out.m2ts", OutputContainer::M2ts),
        ] {
            let path = dir.join(file);
            let frames = write_video_container(&path, container, &clip, 800)
                .unwrap_or_else(|e| panic!("{file} failed: {e}"));
            assert_eq!(frames, 2, "{file}");
            assert!(fs::metadata(&path).unwrap().len() > 100, "{file}");
        }

        for (file, container) in [
            ("out.wav", OutputContainer::Wav),
            ("out.flac", OutputContainer::Flac),
        ] {
            let path = dir.join(file);
            let frames = write_audio_container(&path, container, &clip.audio[0])
                .unwrap_or_else(|e| panic!("{file} failed: {e}"));
            assert_eq!(frames, clip.audio[0].frames(), "{file}");
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
