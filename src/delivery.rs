//! Real container and audio file delivery for the unified batch converter.
//!
//! Every writer in this module emits the bytes of the container it names:
//! ISO base media for MP4 and MOV, EBML Matroska/WebM, MPEG transport stream,
//! Flash video, RIFF AVI and ASF, plus FLAC, ALAC (`.m4a`), MP3, ADTS AAC and
//! WAV sound files. No container is imitated with another container's bytes.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use disc_library::media_batch_converter::{
    AudioCodec as TargetAudioCodec, MediaFormat, VideoCodec as TargetVideoCodec,
};

use crate::audio_mastering::Soundtrack;
use crate::footage::Clip;
use crate::media_pipeline::audio_codecs::{self, StreamFormat};
use crate::media_pipeline::color;
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::RealH264Encoder;
use crate::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer};
use crate::media_pipeline::types::{MediaTags, MemoryPolicy};

pub const DEFAULT_VIDEO_BITRATE_KBPS: u32 = 8_000;
pub const DEFAULT_AUDIO_BITRATE_KBPS: u32 = 192;

#[derive(Clone, Debug)]
pub struct PkgVideoSample {
    pub data: Vec<u8>,
    pub pts_us: u64,
    pub dts_us: u64,
    pub keyframe: bool,
}

#[derive(Clone, Debug)]
pub enum PkgVideoCodec {
    H264 { avcc: Vec<u8> },
    Mpeg2,
    Hevc { hvcc: Vec<u8> },
    Vp9,
    Av1,
}

impl PkgVideoCodec {
    pub fn codec(&self) -> TargetVideoCodec {
        match self {
            Self::H264 { .. } => TargetVideoCodec::H264,
            Self::Mpeg2 => TargetVideoCodec::Mpeg2,
            Self::Hevc { .. } => TargetVideoCodec::Hevc,
            Self::Vp9 => TargetVideoCodec::Vp9,
            Self::Av1 => TargetVideoCodec::Av1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PkgVideo {
    pub codec: PkgVideoCodec,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub samples: Vec<PkgVideoSample>,
}

#[derive(Clone, Debug)]
pub enum PkgAudioCodec {
    Aac { config: [u8; 2] },
    Ac3,
    Mp3,
    Flac { streaminfo: Vec<u8> },
    Alac { cookie: Vec<u8> },
    Pcm16,
}

impl PkgAudioCodec {
    pub fn codec(&self) -> TargetAudioCodec {
        match self {
            Self::Aac { .. } => TargetAudioCodec::Aac,
            Self::Ac3 => TargetAudioCodec::Ac3,
            Self::Mp3 => TargetAudioCodec::Mp3,
            Self::Flac { .. } => TargetAudioCodec::Flac,
            Self::Alac { .. } => TargetAudioCodec::Alac,
            Self::Pcm16 => TargetAudioCodec::Pcm,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PkgAudioSample {
    pub data: Vec<u8>,
    pub pts_us: u64,
    pub duration_samples: u32,
}

#[derive(Clone, Debug)]
pub struct PkgAudio {
    pub codec: PkgAudioCodec,
    pub sample_rate: u32,
    pub channels: u16,
    pub language: [u8; 3],
    pub name: String,
    pub samples: Vec<PkgAudioSample>,
}

impl PkgAudio {
    pub fn frame_samples(&self) -> u32 {
        self.samples
            .iter()
            .map(|sample| sample.duration_samples)
            .find(|&d| d > 0)
            .unwrap_or(1024)
    }

    pub fn duration_us(&self) -> u64 {
        if self.sample_rate == 0 {
            return 0;
        }
        let last = self.samples.last();
        let end_samples: u64 = self
            .samples
            .iter()
            .map(|s| u64::from(s.duration_samples))
            .sum();
        if end_samples > 0 {
            end_samples.saturating_mul(1_000_000) / u64::from(self.sample_rate)
        } else {
            last.map_or(0, |s| s.pts_us)
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Package {
    pub video: Option<PkgVideo>,
    pub audio: Vec<PkgAudio>,
}

impl Package {
    pub fn duration_us(&self) -> u64 {
        let video_end = self.video.as_ref().and_then(|video| {
            let fps = u64::from(video.fps_num.max(1));
            let den = u64::from(video.fps_den.max(1));
            let frame_us = den.saturating_mul(1_000_000) / fps;
            video
                .samples
                .iter()
                .map(|s| s.pts_us.saturating_add(frame_us))
                .max()
        });
        let audio_end = self.audio.iter().map(PkgAudio::duration_us).max();
        video_end.unwrap_or(0).max(audio_end.unwrap_or(0))
    }
}

/// Orders sound tracks English first while preserving source order inside each
/// language group.
pub fn order_audio_english_first<'a>(tracks: Vec<&'a Soundtrack>) -> Vec<&'a Soundtrack> {
    let mut english = Vec::new();
    let mut rest = Vec::new();
    for track in tracks {
        if track.language.eq_ignore_ascii_case(b"eng") {
            english.push(track);
        } else {
            rest.push(track);
        }
    }
    english.extend(rest);
    english
}

// ---------------------------------------------------------------------------
// Content sniffing (R5 anti-spoofing)
// ---------------------------------------------------------------------------

fn ebml_doctype(data: &[u8]) -> Option<String> {
    if data.get(..4) != Some(&[0x1a, 0x45, 0xdf, 0xa3]) {
        return None;
    }
    let end = data.len();
    let mut at = 4usize;
    while at + 2 <= end {
        // Element id and size in the EBML header are small; parse generally.
        let first = data[at];
        let id_width = (!first).leading_zeros() as usize + 1;
        if id_width > 4 || at + id_width > end {
            return None;
        }
        let id = data.get(at..at + id_width)?;
        at += id_width;
        let size_first = *data.get(at)?;
        let size_width = (!size_first).leading_zeros() as usize + 1;
        if size_width > 8 || at + size_width > end {
            return None;
        }
        let mut size = u64::from(size_first) & (0xffu64 >> size_width);
        for &b in data.get(at + 1..at + size_width)? {
            size = (size << 8) | u64::from(b);
        }
        at += size_width;
        let size = usize::try_from(size).ok()?;
        let body = data.get(at..at + size)?;
        if id == [0x42, 0x82] {
            return std::str::from_utf8(body).ok().map(|s| s.trim_end_matches('\0').to_string());
        }
        at += size;
        if id == [0x1a, 0x45, 0xdf, 0xa3] {
            continue;
        }
    }
    None
}

/// Identifies a media file by its content bytes.
pub fn format_from_magic(data: &[u8]) -> Option<MediaFormat> {
    if data.len() >= 12 && &data[..4] == b"RIFF" {
        if &data[8..12] == b"WAVE" {
            return Some(MediaFormat::Wav);
        }
        if &data[8..12] == b"AVI " {
            return Some(MediaFormat::Avi);
        }
    }
    if data.len() >= 4 && &data[..4] == b"fLaC" {
        return Some(MediaFormat::Flac);
    }
    if data.len() >= 3 && &data[..3] == b"ID3" {
        return Some(MediaFormat::Mp3);
    }
    if data.len() >= 12 && &data[4..8] == b"ftyp" {
        let major = &data[8..12];
        if major == b"qt  " {
            return Some(MediaFormat::Mov);
        }
        return Some(MediaFormat::Mp4);
    }
    if data.len() >= 16 && data[..16] == [
        0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0x00, 0xaa, 0x00, 0x62, 0xce,
        0x6c,
    ] {
        return Some(MediaFormat::Wmv);
    }
    if data.len() >= 4 && data[..4] == [0x1a, 0x45, 0xdf, 0xa3] {
        return match ebml_doctype(data).as_deref() {
            Some("webm") => Some(MediaFormat::WebM),
            Some("matroska") | None => Some(MediaFormat::Mkv),
            _ => Some(MediaFormat::Mkv),
        };
    }
    if data.len() >= 3 && &data[..3] == b"FLV" {
        return Some(MediaFormat::Flv);
    }
    if data.len() >= 3 && data[0] == 0x47 && data[1] == 0x40 {
        return Some(MediaFormat::TransportStream);
    }
    if data.len() >= 189 && data[0] == 0x47 && data[188] == 0x47 {
        return Some(MediaFormat::TransportStream);
    }
    if data.len() >= 4 && data[..4] == [0x00, 0x00, 0x01, 0xba] {
        return Some(MediaFormat::ProgramStream);
    }
    if data.len() >= 4 && data[..4] == [0x00, 0x00, 0x01, 0xb3] {
        return Some(MediaFormat::Mpeg2Elementary);
    }
    if data.len() >= 4 && &data[..4] == b"OggS" {
        if data.windows(8).any(|w| w == b"OpusHead") {
            return Some(MediaFormat::Opus);
        }
    }
    // MPEG audio frame sync: layer III (bits 01) or ADTS (layer bits 00).
    if data.len() >= 4 && data[0] == 0xff && data[1] & 0xe0 == 0xe0 {
        let layer_bits = (data[1] >> 1) & 3;
        if layer_bits == 0 {
            if data.len() >= 7 && data[1] & 0x06 == 0x00 {
                return Some(MediaFormat::Aac);
            }
        } else if layer_bits == 1 && audio_codecs::parse_mp3_frame_header(data).is_ok() {
            return Some(MediaFormat::Mp3);
        }
    }
    if data.len() >= 2 {
        let header = audio_codecs::parse_mp3_frame_header(data).ok()?;
        if header.layer == 3 && header.bitrate > 0 {
            return Some(MediaFormat::Mp3);
        }
    }
    None
}

/// Reads a prefix of the file and returns the real content format.
pub fn sniff_format(path: &Path) -> Result<MediaFormat, String> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
    let mut head = vec![0u8; 8192];
    use std::io::Read;
    let read = file
        .read(&mut head)
        .map_err(|e| format!("Cannot read the source: {e}"))?;
    head.truncate(read);
    format_from_magic(&head).ok_or_else(|| "The file is not a recognised media format".to_string())
}

// ---------------------------------------------------------------------------
// PCM helpers
// ---------------------------------------------------------------------------

/// Converts a soundtrack into interleaved signed PCM at the requested shape.
pub fn pcm_i32_from_sound(
    sound: &Soundtrack,
    sample_rate: u32,
    channels: u16,
) -> Result<(StreamFormat, Vec<i32>), String> {
    let src_channels = sound.channels.max(1);
    let dst_channels = usize::from(channels.max(1));
    let rate = if sample_rate == 0 { sound.sample_rate } else { sample_rate };
    let mut converted: Vec<i32> = Vec::with_capacity(sound.samples.len());
    let frames = sound.samples.len() / src_channels;
    if src_channels == dst_channels {
        converted.extend(
            sound
                .samples
                .iter()
                .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i32),
        );
    } else if src_channels == 1 && dst_channels == 2 {
        for frame in 0..frames {
            let value = (sound.samples[frame].clamp(-1.0, 1.0) * 32767.0).round() as i32;
            converted.push(value);
            converted.push(value);
        }
    } else if src_channels == 2 && dst_channels == 1 {
        for frame in 0..frames {
            let left = sound.samples[frame * 2];
            let right = sound.samples[frame * 2 + 1];
            converted.push(((left + right) * 0.5).clamp(-1.0, 1.0).pipe_round());
        }
    } else if dst_channels > src_channels {
        for frame in 0..frames {
            for channel in 0..dst_channels {
                let src = channel.min(src_channels - 1);
                converted.push(
                    (sound.samples[frame * src_channels + src].clamp(-1.0, 1.0) * 32767.0)
                        .round() as i32,
                );
            }
        }
    } else {
        for frame in 0..frames {
            for channel in 0..dst_channels {
                converted.push(
                    (sound.samples[frame * src_channels + channel].clamp(-1.0, 1.0) * 32767.0)
                        .round() as i32,
                );
            }
        }
    }
    let format = StreamFormat::new(rate, channels.max(1), 16);
    if rate != sound.sample_rate && !converted.is_empty() {
        // The samples still carry the rate they were recorded at, so the
        // resampler reads that rate and writes the requested one.
        let source = StreamFormat::new(sound.sample_rate, channels.max(1), 16);
        converted = resample_i32(&source, &converted, rate);
    }
    Ok((format, converted))
}

trait PipeRound {
    fn pipe_round(self) -> i32;
}

impl PipeRound for f32 {
    fn pipe_round(self) -> i32 {
        (self * 32767.0).round() as i32
    }
}

fn resample_i32(format: &StreamFormat, samples: &[i32], target: u32) -> Vec<i32> {
    if target == 0 || target == format.sample_rate {
        return samples.to_vec();
    }
    audio_codecs::resample(format, samples, target)
}

// ---------------------------------------------------------------------------
// Package construction
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct EncodeOptions {
    pub video_codec: TargetVideoCodec,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub video_bitrate_kbps: u32,
    pub audio_codec: TargetAudioCodec,
    pub audio_bitrate_kbps: u32,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            video_codec: TargetVideoCodec::H264,
            width: None,
            height: None,
            video_bitrate_kbps: DEFAULT_VIDEO_BITRATE_KBPS,
            audio_codec: TargetAudioCodec::Aac,
            audio_bitrate_kbps: DEFAULT_AUDIO_BITRATE_KBPS,
            sample_rate: None,
            channels: None,
        }
    }
}

fn scale_rgb24(frame: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return frame.to_vec();
    }
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy = ((y as f64 + 0.5) * sh as f64 / dh as f64 - 0.5)
            .clamp(0.0, (sh - 1) as f64);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f64;
        for x in 0..dw {
            let sx = ((x as f64 + 0.5) * sw as f64 / dw as f64 - 0.5)
                .clamp(0.0, (sw - 1) as f64);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f64;
            for c in 0..3 {
                let p = |xx: usize, yy: usize| f64::from(frame[(yy * sw + xx) * 3 + c]);
                let top = p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx;
                let bottom = p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx;
                let value = top * (1.0 - fy) + bottom * fy;
                out[(y * dw + x) * 3 + c] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Encodes one decoded soundtrack into a packed audio stream for a container.
pub fn encode_audio_package(sound: &Soundtrack, opts: &EncodeOptions) -> Result<PkgAudio, String> {
    encode_audio_track(sound, opts)
}

fn encode_audio_track(sound: &Soundtrack, opts: &EncodeOptions) -> Result<PkgAudio, String> {
    let channels = opts
        .channels
        .map(|c| u16::try_from(c.clamp(1, 8)).unwrap_or(2))
        .unwrap_or_else(|| u16::try_from(sound.channels.max(1)).unwrap_or(2));
    let rate = opts.sample_rate.unwrap_or(sound.sample_rate).max(1);
    let (format, samples) = pcm_i32_from_sound(sound, rate, channels)?;
    let language = if sound.language.iter().any(|b| b.is_ascii_alphabetic()) {
        sound.language
    } else {
        *b"und"
    };
    let name = if sound.name.is_empty() {
        "Sound".to_string()
    } else {
        sound.name.clone()
    };
    let bitrate = if opts.audio_bitrate_kbps == 0 {
        DEFAULT_AUDIO_BITRATE_KBPS
    } else {
        opts.audio_bitrate_kbps
    };
    match opts.audio_codec {
        TargetAudioCodec::Pcm => {
            let format = StreamFormat::new(rate, channels, 16);
            let pcm = audio_codecs::pack_samples(16, &samples);
            let frame_bytes = usize::from(format.channels) * 2;
            let chunk_samples = 1024usize;
            let chunk_bytes = chunk_samples * frame_bytes;
            let mut out = Vec::new();
            let mut pts_samples = 0u64;
            for chunk in pcm.chunks(chunk_bytes.max(1)) {
                let frames = (chunk.len() / frame_bytes.max(1)).max(1);
                out.push(PkgAudioSample {
                    data: chunk.to_vec(),
                    pts_us: pts_samples.saturating_mul(1_000_000) / u64::from(rate),
                    duration_samples: frames as u32,
                });
                pts_samples += frames as u64;
            }
            Ok(PkgAudio {
                codec: PkgAudioCodec::Pcm16,
                sample_rate: rate,
                channels,
                language,
                name,
                samples: out,
            })
        }
        TargetAudioCodec::Aac => {
            let (packets, config, _frame_samples) =
                audio_codecs::encode_aac_packets(&format, &samples, bitrate)?;
            let mut out = Vec::new();
            let mut pts_samples = 0u64;
            for packet in packets {
                out.push(PkgAudioSample {
                    data: packet,
                    pts_us: pts_samples.saturating_mul(1_000_000) / u64::from(rate),
                    duration_samples: 1024,
                });
                pts_samples += 1024;
            }
            Ok(PkgAudio {
                codec: PkgAudioCodec::Aac { config },
                sample_rate: rate,
                channels,
                language,
                name,
                samples: out,
            })
        }
        TargetAudioCodec::Flac => {
            let total_samples = (samples.len() / usize::from(channels)) as u32;
            let (streaminfo, frames) = audio_codecs::encode_flac_frames(&format, &samples)?;
            let count = frames.len();
            let mut out = Vec::new();
            let mut pts_samples = 0u64;
            for (index, frame) in frames.into_iter().enumerate() {
                let frames_in_block = if index + 1 == count {
                    total_samples.saturating_sub(pts_samples as u32).max(1)
                } else {
                    4096
                };
                out.push(PkgAudioSample {
                    data: frame,
                    pts_us: pts_samples.saturating_mul(1_000_000) / u64::from(rate),
                    duration_samples: frames_in_block,
                });
                pts_samples += u64::from(frames_in_block);
            }
            Ok(PkgAudio {
                codec: PkgAudioCodec::Flac { streaminfo },
                sample_rate: rate,
                channels,
                language,
                name,
                samples: out,
            })
        }
        TargetAudioCodec::Alac => {
            let total_samples = samples.len() / usize::from(channels);
            let (cookie, frames, _total) = audio_codecs::encode_alac(&format, &samples)?;
            let mut out = Vec::new();
            let mut pts_samples = 0u64;
            let count = frames.len();
            for (index, frame) in frames.into_iter().enumerate() {
                let frames_in_block = if index + 1 == count {
                    (total_samples as u32).saturating_sub(pts_samples as u32).max(1)
                } else {
                    4096
                };
                out.push(PkgAudioSample {
                    data: frame,
                    pts_us: pts_samples.saturating_mul(1_000_000) / u64::from(rate),
                    duration_samples: frames_in_block,
                });
                pts_samples += u64::from(frames_in_block);
            }
            Ok(PkgAudio {
                codec: PkgAudioCodec::Alac { cookie },
                sample_rate: rate,
                channels,
                language,
                name,
                samples: out,
            })
        }
        TargetAudioCodec::Mp3 => {
            let (frames, frame_samples) = audio_codecs::encode_mp3_frames(&format, &samples)?;
            let mut header_rate = rate;
            let mut header_channels = channels;
            if let Some(first) = frames.first() {
                if let Ok(header) = audio_codecs::parse_mp3_frame_header(first) {
                    header_rate = header.sample_rate;
                    header_channels = header.channels;
                }
            }
            let mut out = Vec::new();
            let mut pts_samples = 0u64;
            for frame in frames {
                out.push(PkgAudioSample {
                    data: frame,
                    pts_us: pts_samples.saturating_mul(1_000_000) / u64::from(header_rate.max(1)),
                    duration_samples: frame_samples as u32,
                });
                pts_samples += frame_samples as u64;
            }
            Ok(PkgAudio {
                codec: PkgAudioCodec::Mp3,
                sample_rate: header_rate,
                channels: header_channels,
                language,
                name,
                samples: out,
            })
        }
        TargetAudioCodec::Ac3 => Err(
            "AC-3 cannot be encoded from decoded sound; only an existing AC-3 track can be copied"
                .into(),
        ),
        TargetAudioCodec::Opus => Err("Opus encoding is not available".into()),
    }
}

/// Encodes a decoded clip into the packed streams requested by the target.
pub fn encode_clip_package(clip: &Clip, opts: &EncodeOptions) -> Result<Package, String> {
    if opts.video_codec != TargetVideoCodec::H264 {
        return Err(format!(
            "no owned {} video encoder is available for this container",
            opts.video_codec.id()
        ));
    }
    let width = opts.width.unwrap_or(clip.width as u32) as usize;
    let height = opts.height.unwrap_or(clip.height as u32) as usize;
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("video picture dimensions must be positive and even".into());
    }
    let fps_num = clip.fps.0.max(1);
    let fps_den = clip.fps.1.max(1);
    let fps_rounded = ((u64::from(fps_num) + u64::from(fps_den) / 2) / u64::from(fps_den)).max(1);
    let fps_rounded = u32::try_from(fps_rounded).map_err(|_| "Picture rate exceeds range")?;
    let bitrate = if opts.video_bitrate_kbps == 0 {
        DEFAULT_VIDEO_BITRATE_KBPS
    } else {
        opts.video_bitrate_kbps
    };
    let mut encoder = RealH264Encoder::new(width, height, fps_rounded, bitrate);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut samples = Vec::with_capacity(clip.frames.len());
    for (index, frame) in clip.frames.iter().enumerate() {
        let scaled;
        let rgb = if width != clip.width || height != clip.height {
            scaled = scale_rgb24(frame, clip.width, clip.height, width, height);
            &scaled[..]
        } else {
            &frame[..]
        };
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, width, height)?;
        let pts = (index as u128 * 1_000_000 * u128::from(fps_den) / u128::from(fps_num)) as u64;
        let (encoded, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts, index == 0);
        let offset_us = (i128::from(encoded.composition_offset_frames)
            * i128::from(fps_den)
            * 1_000_000
            / i128::from(fps_num)) as i64;
        let display = (i64::try_from(pts).unwrap_or(i64::MAX) + offset_us).max(0) as u64;
        samples.push(PkgVideoSample {
            data: encoded.avcc_sample,
            pts_us: display,
            dts_us: pts,
            keyframe: encoded.keyframe,
        });
    }
    let video = PkgVideo {
        codec: PkgVideoCodec::H264 {
            avcc: encoder.avcc_record(),
        },
        width: width as u32,
        height: height as u32,
        fps_num,
        fps_den,
        samples,
    };
    let audio = {
        let ordered = order_audio_english_first(clip.audio.iter().collect());
        let mut tracks = Vec::with_capacity(ordered.len());
        for sound in ordered {
            tracks.push(encode_audio_track(sound, opts)?);
        }
        tracks
    };
    Ok(Package {
        video: Some(video),
        audio,
    })
}

/// Reads every track of an ISO base media file as a packed set of streams.
pub fn package_from_mp4(path: &Path) -> Result<Package, String> {
    let tracks = mp4::read_tracks(path)?;
    let mut file = File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
    let mut video = None;
    let mut audio: Vec<(u32, PkgAudio)> = Vec::new();
    for (ordinal, track) in tracks.iter().enumerate() {
        let timescale = track.timescale.max(1) as u64;
        let mut pts_ticks = 0u64;
        if track.is_video() {
            if video.is_some() {
                continue;
            }
            let codec = match track.codec.as_str() {
                "avc1" | "avc3" => PkgVideoCodec::H264 {
                    avcc: track.avcc_record.clone(),
                },
                "hvc1" | "hev1" => PkgVideoCodec::Hevc {
                    hvcc: track.avcc_record.clone(),
                },
                "mp4v" => PkgVideoCodec::Mpeg2,
                "vp09" | "vp9" => PkgVideoCodec::Vp9,
                "av01" => PkgVideoCodec::Av1,
                other => {
                    return Err(format!(
                        "the source video codec {other} cannot be delivered into a new container"
                    ))
                }
            };
            let mut samples = Vec::with_capacity(track.sizes.len());
            let earliest = track
                .composition_offsets
                .iter()
                .take(track.sizes.len())
                .map(|&offset| i64::from(offset))
                .min()
                .unwrap_or(0);
            let shift = (-earliest).max(0) as u64;
            let mut decode_ticks = 0u64;
            for index in 0..track.sizes.len() {
                let data = mp4::read_sample(&mut file, track, index)?;
                let duration = track
                    .sample_durations
                    .get(index)
                    .copied()
                    .unwrap_or(track.sample_delta.max(1));
                let composition = i64::from(
                    track.composition_offsets.get(index).copied().unwrap_or(0),
                );
                let dts_ticks = decode_ticks.saturating_add(shift);
                let pts_ticks = (dts_ticks as i64 + composition).max(0) as u64;
                let pts_us = pts_ticks.saturating_mul(1_000_000) / timescale;
                let dts_us = dts_ticks.saturating_mul(1_000_000) / timescale;
                let keyframe = track.sync_samples.is_empty()
                    || track.sync_samples.binary_search(&(index as u32 + 1)).is_ok()
                    || track.sync_samples.contains(&(index as u32));
                samples.push(PkgVideoSample {
                    data,
                    pts_us,
                    dts_us,
                    keyframe,
                });
                decode_ticks += u64::from(duration);
            }
            let fps_from_delta = if track.sample_delta > 0 {
                (track.timescale, track.sample_delta)
            } else {
                (25, 1)
            };
            video = Some(PkgVideo {
                codec,
                width: track.width,
                height: track.height,
                fps_num: fps_from_delta.0,
                fps_den: fps_from_delta.1,
                samples,
            });
        } else {
            let codec = if track.is_ac3 {
                PkgAudioCodec::Ac3
            } else {
                match track.codec.as_str() {
                    "mp4a" => PkgAudioCodec::Aac {
                        config: track.audio_specific_config,
                    },
                    "ac-3" => PkgAudioCodec::Ac3,
                    "fLaC" => PkgAudioCodec::Flac {
                        streaminfo: track.audio_config.clone(),
                    },
                    "alac" => PkgAudioCodec::Alac {
                        cookie: track.audio_config.clone(),
                    },
                    ".mp3" => PkgAudioCodec::Mp3,
                    other => {
                        return Err(format!(
                            "the source audio codec {other} cannot be delivered into a new container"
                        ))
                    }
                }
            };
            let mut samples = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                let mut data = mp4::read_sample(&mut file, track, index)?;
                if matches!(codec, PkgAudioCodec::Aac { .. }) {
                    mp4::clean_aac_sample(&mut data)?;
                }
                let duration = track
                    .sample_durations
                    .get(index)
                    .copied()
                    .unwrap_or(track.sample_delta.max(1));
                let pts_us = pts_ticks.saturating_mul(1_000_000) / timescale;
                samples.push(PkgAudioSample {
                    data,
                    pts_us,
                    duration_samples: duration,
                });
                pts_ticks += u64::from(duration);
            }
            let language = if track.language.iter().any(|b| b.is_ascii_alphabetic()) {
                track.language
            } else {
                *b"und"
            };
            audio.push((
                ordinal as u32,
                PkgAudio {
                    codec,
                    sample_rate: track.sample_rate,
                    channels: track.channels,
                    language,
                    name: if track.name.is_empty() {
                        "Sound".to_string()
                    } else {
                        track.name.clone()
                    },
                    samples,
                },
            ));
        }
    }
    let mut english = Vec::new();
    let mut rest = Vec::new();
    for (_, track) in audio {
        if track.language.eq_ignore_ascii_case(b"eng") {
            english.push(track);
        } else {
            rest.push(track);
        }
    }
    english.extend(rest);
    Ok(Package {
        video,
        audio: english,
    })
}

// ---------------------------------------------------------------------------
// ISO base media (MP4 / MOV)
// ---------------------------------------------------------------------------

fn write_mp4(
    path: &Path,
    package: &Package,
    tags: &MediaTags,
    brand: [u8; 4],
) -> Result<(), String> {
    let video = package
        .video
        .as_ref()
        .ok_or("the target container requires a video stream")?;
    let PkgVideoCodec::H264 { avcc } = &video.codec else {
        return Err(format!(
            "ISO base media delivery needs an H.264 video stream, not {}",
            video.codec.codec().id()
        ));
    };
    let fps_rounded = ((u64::from(video.fps_num.max(1)) + u64::from(video.fps_den.max(1)) / 2)
        / u64::from(video.fps_den.max(1)))
    .max(1);
    let fps_rounded = u32::try_from(fps_rounded).map_err(|_| "Picture rate exceeds range")?;
    let mut writer = Mp4Writer::create_with_brand(
        path,
        video.width,
        video.height,
        fps_rounded,
        tags,
        &[],
        brand,
    )?;
    writer.set_picture_rate(video.fps_num.max(1), video.fps_den.max(1))?;
    writer.set_video_config(avcc.clone());
    let mut handles = Vec::new();
    for track in &package.audio {
        let spec = match &track.codec {
            PkgAudioCodec::Aac { config } => AudioTrackSpec::aac(
                track.name.clone(),
                track.language,
                track.sample_rate,
                track.channels,
                *config,
            ),
            PkgAudioCodec::Ac3 => AudioTrackSpec::ac3(
                track.name.clone(),
                track.language,
                track.sample_rate,
                track.channels,
            ),
            PkgAudioCodec::Flac { streaminfo } => AudioTrackSpec::flac(
                track.name.clone(),
                track.language,
                track.sample_rate,
                track.channels,
                streaminfo.clone(),
            ),
            PkgAudioCodec::Alac { cookie } => AudioTrackSpec::alac(
                track.name.clone(),
                track.language,
                track.sample_rate,
                track.channels,
                cookie.clone(),
            ),
            PkgAudioCodec::Mp3 => AudioTrackSpec::mp3(
                track.name.clone(),
                track.language,
                track.sample_rate,
                track.channels,
            ),
            PkgAudioCodec::Pcm16 => {
                return Err(
                    "ISO base media delivery cannot carry linear PCM; choose AAC, AC-3, FLAC, ALAC or MP3"
                        .into(),
                )
            }
        };
        let index = writer.add_audio(spec);
        writer.set_audio_frame_samples(index, track.frame_samples());
        handles.push(index);
    }
    let fps_num = i128::from(video.fps_num.max(1));
    let fps_den = i128::from(video.fps_den.max(1));
    let frame_den = fps_den * 1_000_000;
    for sample in &video.samples {
        let delta = sample.pts_us as i128 - sample.dts_us as i128;
        let offset_frames = ((delta * fps_num + frame_den / 2) / frame_den) as i32;
        writer.write_video_sample_at(&sample.data, sample.keyframe, offset_frames)?;
    }
    for (track, &handle) in package.audio.iter().zip(&handles) {
        for sample in &track.samples {
            writer.write_audio_sample_with_duration(
                handle,
                &sample.data,
                sample.duration_samples.max(1),
            )?;
        }
    }
    writer.finish()
}

// ---------------------------------------------------------------------------
// Matroska / WebM
// ---------------------------------------------------------------------------

fn ebml_size(len: usize) -> Vec<u8> {
    let value = len as u64;
    let mut out = vec![0u8; 8];
    out[0] = 0x01;
    for (offset, slot) in out.iter_mut().enumerate().skip(1) {
        let shift = (7 - offset) * 8;
        *slot = ((value >> shift) & 0xff) as u8;
    }
    out
}

fn ebml_id(id: u32) -> Vec<u8> {
    let bytes = id.to_be_bytes();
    let start = bytes.iter().position(|&b| b != 0).unwrap_or(3);
    bytes[start..].to_vec()
}

fn el(id: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = ebml_id(id);
    out.extend_from_slice(&ebml_size(payload.len()));
    out.extend_from_slice(payload);
    out
}

fn el_uint(id: u32, value: u64) -> Vec<u8> {
    let bytes = value.to_be_bytes();
    let start = bytes
        .iter()
        .position(|&b| b != 0)
        .unwrap_or(bytes.len() - 1);
    el(id, &bytes[start..])
}

fn el_float(id: u32, value: f64) -> Vec<u8> {
    el(id, &value.to_be_bytes())
}

fn el_str(id: u32, value: &str) -> Vec<u8> {
    el(id, value.as_bytes())
}

fn mkv_vint_track(number: u64) -> Vec<u8> {
    if number < 0x7f {
        vec![0x80 | number as u8]
    } else {
        vec![0x40 | ((number >> 8) & 0x3f) as u8, (number & 0xff) as u8]
    }
}

fn write_matroska(
    path: &Path,
    package: &Package,
    tags: &MediaTags,
    doctype: &str,
) -> Result<(), String> {
    let video = package
        .video
        .as_ref()
        .ok_or("Matroska delivery requires a video stream")?;
    let webm = doctype == "webm";
    let video_codec_id = match &video.codec {
        PkgVideoCodec::H264 { .. } if !webm => "V_MPEG4/ISO/AVC",
        PkgVideoCodec::Mpeg2 if !webm => "V_MPEG2",
        PkgVideoCodec::Hevc { .. } if !webm => "V_MPEGH/ISO/HEVC",
        PkgVideoCodec::Vp9 if webm => "V_VP9",
        PkgVideoCodec::Av1 if webm => "V_AV1",
        PkgVideoCodec::H264 { .. } | PkgVideoCodec::Mpeg2 | PkgVideoCodec::Hevc { .. } => {
            return Err(
                "real WebM delivery requires a VP9 or AV1 video stream; this source holds another codec"
                    .into(),
            )
        }
        PkgVideoCodec::Vp9 | PkgVideoCodec::Av1 => {
            return Err(
                "VP9 and AV1 video belongs in WebM; Matroska delivery expects H.264, HEVC or MPEG-2"
                    .into(),
            )
        }
    };
    if webm && !package.audio.is_empty() {
        return Err("real WebM delivery requires Opus or Vorbis sound".into());
    }
    let mut info = Vec::new();
    info.extend(el_uint(0x2AD7B1, 1_000_000));
    info.extend(el_str(0x4D80, "disc-library"));
    info.extend(el_str(0x5741, "disc-library"));
    info.extend(el_float(0x4489, package.duration_us() as f64 / 1000.0));
    if !tags.title.is_empty() {
        info.extend(el_str(0x7BA9, &tags.title));
    }

    let mut tracks = Vec::new();
    let video_number = 1u64;
    let mut entry = Vec::new();
    entry.extend(el_uint(0xD7, video_number));
    entry.extend(el_uint(0x73C5, 1));
    entry.extend(el_uint(0x83, 1));
    entry.extend(el_uint(0x9C, 0));
    entry.extend(el_str(0x86, video_codec_id));
    match &video.codec {
        PkgVideoCodec::H264 { avcc } | PkgVideoCodec::Hevc { hvcc: avcc } => {
            entry.extend(el(0x63A2, avcc));
        }
        _ => {}
    }
    entry.extend(el_str(0x22B59C, "und"));
    let default_duration =
        u64::from(video.fps_den.max(1)) * 1_000_000_000 / u64::from(video.fps_num.max(1));
    if default_duration > 0 {
        entry.extend(el_uint(0x23E383, default_duration));
    }
    let mut video_el = Vec::new();
    video_el.extend(el_uint(0xB0, u64::from(video.width)));
    video_el.extend(el_uint(0xBA, u64::from(video.height)));
    entry.extend(el(0xE0, &video_el));
    tracks.extend(el(0xAE, &entry));

    let audio_base = 2u64;
    for (index, track) in package.audio.iter().enumerate() {
        let number = audio_base + index as u64;
        let codec_id = match track.codec.codec() {
            TargetAudioCodec::Aac => "A_AAC",
            TargetAudioCodec::Ac3 => "A_AC3",
            TargetAudioCodec::Mp3 => "A_MPEG/L3",
            TargetAudioCodec::Flac => "A_FLAC",
            TargetAudioCodec::Alac => "A_ALAC",
            TargetAudioCodec::Pcm => "A_PCM/INT/LIT",
            TargetAudioCodec::Opus => "A_OPUS",
        };
        let mut entry = Vec::new();
        entry.extend(el_uint(0xD7, number));
        entry.extend(el_uint(0x73C5, number));
        entry.extend(el_uint(0x83, 2));
        entry.extend(el_uint(0x9C, 0));
        entry.extend(el_str(0x86, codec_id));
        match &track.codec {
            PkgAudioCodec::Aac { config } => entry.extend(el(0x63A2, config)),
            PkgAudioCodec::Flac { streaminfo } => {
                let start = if streaminfo.len() == 42 && &streaminfo[..4] == b"fLaC" {
                    4
                } else {
                    0
                };
                entry.extend(el(0x63A2, &streaminfo[start..]));
            }
            PkgAudioCodec::Alac { cookie } => entry.extend(el(0x63A2, cookie)),
            _ => {}
        }
        entry.extend(el_str(0x22B59C, std::str::from_utf8(&track.language).unwrap_or("und")));
        if !track.name.is_empty() {
            entry.extend(el_str(0x536E, &track.name));
        }
        let mut audio_el = Vec::new();
        audio_el.extend(el_float(0xB5, f64::from(track.sample_rate)));
        audio_el.extend(el_uint(0x9F, u64::from(track.channels)));
        if matches!(track.codec, PkgAudioCodec::Pcm16) {
            audio_el.extend(el_uint(0x6264, 16));
        }
        entry.extend(el(0xE1, &audio_el));
        tracks.extend(el(0xAE, &entry));
    }

    #[derive(Clone)]
    enum Event<'a> {
        Video(&'a PkgVideoSample),
        Audio(&'a PkgAudioSample, u64),
    }
    let mut events: Vec<(u64, Event)> = Vec::new();
    for sample in &video.samples {
        events.push((sample.dts_us, Event::Video(sample)));
    }
    for (index, track) in package.audio.iter().enumerate() {
        let number = audio_base + index as u64;
        for sample in &track.samples {
            events.push((sample.pts_us, Event::Audio(sample, number)));
        }
    }
    events.sort_by_key(|(order, _)| *order);

    let mut segment = Vec::new();
    segment.extend(el(0x1549A966, &info));
    segment.extend(el(0x1654AE6B, &tracks));

    let mut cluster = Vec::new();
    let mut cluster_tc: u64 = 0;
    let mut has_cluster = false;
    let flush_cluster = |cluster: &mut Vec<u8>, tc: u64, segment: &mut Vec<u8>| {
        if !cluster.is_empty() {
            let mut body = Vec::new();
            body.extend(el_uint(0xE7, tc));
            body.append(cluster);
            segment.extend(el(0x1F43B675, &body));
        }
    };
    for (order, event) in events {
        let order_ms = (order + 500) / 1000;
        let (track_number, data, keyframe, is_keyframe_boundary, display_ms) = match event {
            Event::Video(sample) => (
                video_number,
                &sample.data[..],
                sample.keyframe,
                sample.keyframe,
                (sample.pts_us + 500) / 1000,
            ),
            Event::Audio(sample, number) => (
                number,
                &sample.data[..],
                true,
                false,
                (sample.pts_us + 500) / 1000,
            ),
        };
        let needs_new = !has_cluster
            || order_ms.saturating_sub(cluster_tc) > 30_000
            || (is_keyframe_boundary && order_ms.saturating_sub(cluster_tc) > 1000);
        if needs_new {
            if has_cluster {
                flush_cluster(&mut cluster, cluster_tc, &mut segment);
                cluster.clear();
            }
            cluster_tc = order_ms;
            has_cluster = true;
        }
        let relative = (display_ms as i64 - cluster_tc as i64).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        let mut block = Vec::with_capacity(4 + data.len());
        block.extend(mkv_vint_track(track_number));
        block.extend_from_slice(&relative.to_be_bytes());
        block.push(if keyframe { 0x80 } else { 0x00 });
        block.extend_from_slice(data);
        cluster.extend(el(0xA3, &block));
    }
    if has_cluster {
        flush_cluster(&mut cluster, cluster_tc, &mut segment);
    }

    let mut ebml = Vec::new();
    let mut ebml_body = Vec::new();
    ebml_body.extend(el_uint(0x4286, 1));
    ebml_body.extend(el_uint(0x42F7, 1));
    ebml_body.extend(el_uint(0x42F2, 4));
    ebml_body.extend(el_uint(0x42F3, 8));
    ebml_body.extend(el_str(0x4282, doctype));
    ebml_body.extend(el_uint(0x4287, 4));
    ebml_body.extend(el_uint(0x4285, 2));
    ebml.extend(el(0x1A45DFA3, &ebml_body));
    ebml.extend(el(0x18538067, &segment));
    let mut file = File::create(path).map_err(|e| format!("Cannot create the output file: {e}"))?;
    file.write_all(&ebml)
        .map_err(|e| format!("Cannot write the output file: {e}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// MPEG transport stream
// ---------------------------------------------------------------------------

fn crc32_mpeg2(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            if crc & 0x8000_0000 != 0 {
                crc = (crc << 1) ^ 0x04c1_1db7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn ts_packet(pid: u16, start: bool, counter: &mut u8, payload: &[u8]) -> Vec<u8> {
    let mut packet = vec![0xffu8; 188];
    packet[0] = 0x47;
    packet[1] = ((pid >> 8) as u8 & 0x1f) | if start { 0x40 } else { 0 };
    packet[2] = pid as u8;
    let need_adaptation = payload.len() < 184;
    let control = if need_adaptation { 0x30 } else { 0x10 };
    packet[3] = control | (*counter & 15);
    *counter = counter.wrapping_add(1);
    if need_adaptation {
        let adaptation_len = 184 - payload.len() - 1;
        packet[4] = adaptation_len as u8;
        if adaptation_len > 0 {
            packet[5] = 0;
        }
    }
    let offset = if need_adaptation { 5 + usize::from(packet[4]) } else { 4 };
    packet[offset..offset + payload.len()].copy_from_slice(payload);
    packet
}

fn write_ts_pes(
    pid: u16,
    stream_id: u8,
    pts_us: u64,
    dts_us: Option<u64>,
    data: &[u8],
    counter: &mut u8,
) -> Vec<u8> {
    let to_90k = |us: u64| ((us as u128 * 90 / 1_000) as u64) & 0x1_ffff_ffff;
    let pts = to_90k(pts_us);
    let dts = dts_us.map(to_90k);
    let header_len = if dts.is_some() { 10 } else { 5 };
    let mut pes = Vec::with_capacity(9 + header_len + data.len());
    pes.extend_from_slice(&[0, 0, 1, stream_id]);
    let pes_len = 3 + header_len + data.len();
    if pes_len > u16::MAX as usize {
        pes.extend_from_slice(&[0, 0]);
    } else {
        pes.extend_from_slice(&(pes_len as u16).to_be_bytes());
    }
    pes.push(0x80);
    pes.push(if dts.is_some() { 0xc0 } else { 0x80 });
    pes.push(header_len as u8);
    let push_time = |out: &mut Vec<u8>, prefix: u8, value: u64| {
        out.push(prefix | ((((value >> 30) & 7) as u8) << 1) | 1);
        out.push(((value >> 22) & 0xff) as u8);
        out.push((((value >> 15) & 0x7f) as u8) << 1 | 1);
        out.push(((value >> 7) & 0xff) as u8);
        out.push(((value & 0x7f) as u8) << 1 | 1);
    };
    push_time(&mut pes, if dts.is_some() { 0x30 } else { 0x20 }, pts);
    if let Some(dts) = dts {
        push_time(&mut pes, 0x10, dts);
    }
    pes.extend_from_slice(data);
    let mut out = Vec::new();
    let mut first = true;
    let mut at = 0usize;
    while at < pes.len() {
        let chunk_len = (pes.len() - at).min(184);
        let piece = &pes[at..at + chunk_len];
        out.extend(ts_packet(pid, first, counter, piece));
        first = false;
        at += chunk_len;
    }
    out
}

fn avcc_to_annexb(avcc: &[u8], sample: &[u8], keyframe: bool) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    if keyframe {
        if avcc.len() < 7 || avcc[0] != 1 {
            return Err("H.264 configuration is invalid".into());
        }
        let length_size = (avcc[4] & 3) as usize + 1;
        let mut at = 5usize;
        let sps_count = usize::from(avcc[at] & 31);
        at += 1;
        for _ in 0..sps_count {
            let len = usize::from(u16::from_be_bytes([*avcc.get(at).ok_or("truncated avcC")?, *avcc.get(at + 1).ok_or("truncated avcC")?]));
            at += 2;
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(avcc.get(at..at + len).ok_or("truncated SPS")?);
            at += len;
        }
        let pps_count = usize::from(*avcc.get(at).ok_or("truncated avcC")?);
        at += 1;
        for _ in 0..pps_count {
            let len = usize::from(u16::from_be_bytes([*avcc.get(at).ok_or("truncated avcC")?, *avcc.get(at + 1).ok_or("truncated avcC")?]));
            at += 2;
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(avcc.get(at..at + len).ok_or("truncated PPS")?);
            at += len;
        }
        // Start from a clean NAL boundary for the picture.
        let mut cursor = 0usize;
        while cursor + length_size <= sample.len() {
            let mut len = 0usize;
            for b in &sample[cursor..cursor + length_size] {
                len = (len << 8) | usize::from(*b);
            }
            cursor += length_size;
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(sample.get(cursor..cursor + len).ok_or("truncated NAL")?);
            cursor += len;
        }
    } else {
        let length_size = if avcc.len() >= 5 {
            (avcc[4] & 3) as usize + 1
        } else {
            4
        };
        let mut cursor = 0usize;
        while cursor + length_size <= sample.len() {
            let mut len = 0usize;
            for b in &sample[cursor..cursor + length_size] {
                len = (len << 8) | usize::from(*b);
            }
            cursor += length_size;
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(sample.get(cursor..cursor + len).ok_or("truncated NAL")?);
            cursor += len;
        }
    }
    Ok(out)
}

fn adts_wrap(config: [u8; 2], payload: &[u8]) -> Vec<u8> {
    let profile = config[0] >> 3;
    let rate_index = ((config[0] & 7) << 1) | (config[1] >> 7);
    let channels = (config[1] >> 3) & 15;
    let frame_len = payload.len() + 7;
    let mut header = [0u8; 7];
    header[0] = 0xff;
    header[1] = 0xf1;
    header[2] = ((profile & 3) << 6) | ((rate_index & 15) << 2) | ((channels >> 2) & 1);
    header[3] = ((channels & 3) << 6) | (((frame_len >> 11) & 3) as u8);
    header[4] = ((frame_len >> 3) & 0xff) as u8;
    header[5] = (((frame_len & 7) as u8) << 5) | 0x1f;
    header[6] = 0xfc;
    let mut out = Vec::with_capacity(frame_len);
    out.extend_from_slice(&header);
    out.extend_from_slice(payload);
    out
}

fn write_ts(path: &Path, package: &Package) -> Result<(), String> {
    let video = package
        .video
        .as_ref()
        .ok_or("transport stream delivery requires a video stream")?;
    let (video_stream_type, video_kind) = match &video.codec {
        PkgVideoCodec::H264 { .. } => (0x1b, 0u8),
        PkgVideoCodec::Mpeg2 => (0x02, 1u8),
        _ => {
            return Err(
                "transport stream delivery supports H.264 or MPEG-2 video".into(),
            )
        }
    };
    for track in &package.audio {
        match track.codec {
            PkgAudioCodec::Aac { .. } | PkgAudioCodec::Ac3 | PkgAudioCodec::Mp3 => {}
            _ => {
                return Err(
                    "transport stream delivery supports AAC, AC-3 or MP3 sound".into(),
                )
            }
        }
    }
    let pmt_pid = 0x1000u16;
    let video_pid = 0x1001u16;
    let mut next_audio_pid = 0x1002u16;
    let audio_pids: Vec<u16> = package
        .audio
        .iter()
        .map(|_| {
            let pid = next_audio_pid;
            next_audio_pid += 1;
            pid
        })
        .collect();

    let mut pat_body = Vec::new();
    pat_body.extend_from_slice(&[0x00, 0xb0, 13, 0x00, 0x01, 0xc1, 0x00, 0x00, 0x00, 0x01]);
    pat_body.extend_from_slice(&(0xe000 | pmt_pid).to_be_bytes());
    let crc = crc32_mpeg2(&pat_body);
    pat_body.extend_from_slice(&crc.to_be_bytes());

    let mut pmt_body = Vec::new();
    let section_len = 13 + 10 * (1 + package.audio.len());
    pmt_body.push(0x02);
    pmt_body.extend_from_slice(&(0xb000 | section_len as u16).to_be_bytes());
    pmt_body.extend_from_slice(&[0x00, 0x01, 0xc1, 0x00, 0x00]);
    pmt_body.extend_from_slice(&(0xe000 | video_pid).to_be_bytes());
    pmt_body.extend_from_slice(&[0xf0, 0x00]);
    let push_stream = |body: &mut Vec<u8>, kind: u8, pid: u16, lang: [u8; 3]| {
        body.push(kind);
        body.extend_from_slice(&(0xe000 | pid).to_be_bytes());
        body.extend_from_slice(&[0xf0, 0x05]);
        body.push(0x0a);
        body.push(3);
        for b in lang {
            body.push(b.to_ascii_lowercase());
        }
    };
    push_stream(&mut pmt_body, video_stream_type, video_pid, *b"und");
    for (track, &pid) in package.audio.iter().zip(&audio_pids) {
        let kind = match track.codec {
            PkgAudioCodec::Aac { .. } => 0x0f,
            PkgAudioCodec::Ac3 => 0x81,
            PkgAudioCodec::Mp3 => 0x03,
            _ => 0x0f,
        };
        push_stream(&mut pmt_body, kind, pid, track.language);
    }
    let crc = crc32_mpeg2(&pmt_body);
    pmt_body.extend_from_slice(&crc.to_be_bytes());

    use std::collections::BTreeMap;
    let mut counters: BTreeMap<u16, u8> = BTreeMap::new();
    let mut out = Vec::new();
    let mut pat_payload = vec![0u8];
    pat_payload.extend_from_slice(&pat_body);
    let mut c0 = 0u8;
    out.extend(ts_packet(0, true, &mut c0, &pat_payload));
    let mut pmt_payload = vec![0u8];
    pmt_payload.extend_from_slice(&pmt_body);
    let mut c1 = 0u8;
    out.extend(ts_packet(pmt_pid, true, &mut c1, &pmt_payload));

    #[derive(Clone)]
    enum TsEvent<'a> {
        Video(&'a PkgVideoSample),
        Audio(&'a PkgAudioSample, usize),
    }
    let mut events = Vec::new();
    for sample in &video.samples {
        events.push((sample.dts_us, TsEvent::Video(sample)));
    }
    for (index, track) in package.audio.iter().enumerate() {
        for sample in &track.samples {
            events.push((sample.pts_us, TsEvent::Audio(sample, index)));
        }
    }
    events.sort_by_key(|(order, _)| *order);
    for (_, event) in events {
        match event {
            TsEvent::Video(sample) => {
                let payload = if video_kind == 0 {
                    let PkgVideoCodec::H264 { avcc } = &video.codec else {
                        unreachable!()
                    };
                    avcc_to_annexb(avcc, &sample.data, sample.keyframe)?
                } else {
                    sample.data.clone()
                };
                let counter = counters.entry(video_pid).or_insert(0);
                let dts = if sample.dts_us != sample.pts_us {
                    Some(sample.dts_us)
                } else {
                    None
                };
                out.extend(write_ts_pes(
                    video_pid,
                    0xe0,
                    sample.pts_us,
                    dts,
                    &payload,
                    counter,
                ));
            }
            TsEvent::Audio(sample, index) => {
                let track = &package.audio[index];
                let payload = match &track.codec {
                    PkgAudioCodec::Aac { config } => adts_wrap(*config, &sample.data),
                    _ => sample.data.clone(),
                };
                let stream_id = 0xc0 + index as u8;
                let counter = counters.entry(audio_pids[index]).or_insert(0);
                out.extend(write_ts_pes(
                    audio_pids[index],
                    stream_id,
                    sample.pts_us,
                    None,
                    &payload,
                    counter,
                ));
            }
        }
    }
    let mut file = File::create(path).map_err(|e| format!("Cannot create the output file: {e}"))?;
    file.write_all(&out)
        .map_err(|e| format!("Cannot write the output file: {e}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Flash video
// ---------------------------------------------------------------------------

fn flv_tag(kind: u8, timestamp_ms: u32, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(11 + data.len() + 4);
    out.push(kind);
    out.push(((data.len() >> 16) & 0xff) as u8);
    out.push(((data.len() >> 8) & 0xff) as u8);
    out.push((data.len() & 0xff) as u8);
    out.push(((timestamp_ms >> 16) & 0xff) as u8);
    out.push(((timestamp_ms >> 8) & 0xff) as u8);
    out.push((timestamp_ms & 0xff) as u8);
    out.push(((timestamp_ms >> 24) & 0xff) as u8);
    out.extend_from_slice(&[0, 0, 0]);
    out.extend_from_slice(data);
    out.extend_from_slice(&((11 + data.len()) as u32).to_be_bytes());
    out
}

fn flv_audio_flags(format: u8, rate: u32, channels: u16) -> u8 {
    let rate_index = if format == 10 {
        match rate {
            0..=8_000 => 0,
            8_001..=16_000 => 1,
            16_001..=32_000 => 2,
            _ => 3,
        }
    } else {
        match rate {
            0..=6_000 => 0,
            6_001..=12_000 => 1,
            12_001..=24_000 => 2,
            _ => 3,
        }
    };
    let shape: u8 = if channels > 1 { 0x03 } else { 0x00 };
    (format << 4) | (rate_index << 2) | shape
}

fn write_flv(path: &Path, package: &Package, tags: &MediaTags) -> Result<(), String> {
    let video = package
        .video
        .as_ref()
        .ok_or("FLV delivery requires a video stream")?;
    let PkgVideoCodec::H264 { avcc } = &video.codec else {
        return Err("FLV delivery carries H.264 video".into());
    };
    for track in &package.audio {
        if !matches!(track.codec, PkgAudioCodec::Aac { .. } | PkgAudioCodec::Mp3) {
            return Err("FLV delivery supports AAC or MP3 sound".into());
        }
    }
    let has_audio = !package.audio.is_empty();
    let mut file = File::create(path).map_err(|e| format!("Cannot create the output file: {e}"))?;
    let flags = 0x01 | if has_audio { 0x04 } else { 0x00 };
    let header = [b'F', b'L', b'V', 0x01, flags, 0, 0, 0, 9, 0, 0, 0, 0];
    file.write_all(&header)
        .map_err(|e| format!("Cannot write the output file: {e}"))?;
    if let Some(meta) = flv_metadata(tags, video.width, video.height) {
        file.write_all(&flv_tag(18, 0, &meta))
            .map_err(|e| format!("Cannot write the output file: {e}"))?;
    }
    // Sequence headers go first.
    let mut video_header = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    video_header.extend_from_slice(avcc);
    file.write_all(&flv_tag(9, 0, &video_header))
        .map_err(|e| format!("Cannot write the output file: {e}"))?;
    for track in &package.audio {
        match &track.codec {
            PkgAudioCodec::Aac { config } => {
                let flags = flv_audio_flags(10, track.sample_rate, track.channels);
                let mut data = vec![flags, 0x00];
                data.extend_from_slice(config);
                file.write_all(&flv_tag(8, 0, &data))
                    .map_err(|e| format!("Cannot write the output file: {e}"))?;
            }
            PkgAudioCodec::Mp3 => {
                let flags = flv_audio_flags(2, track.sample_rate, track.channels);
                let data = vec![flags];
                file.write_all(&flv_tag(8, 0, &data))
                    .map_err(|e| format!("Cannot write the output file: {e}"))?;
            }
            _ => {}
        }
    }

    #[derive(Clone)]
    enum FlvEvent<'a> {
        Video(&'a PkgVideoSample),
        Audio(&'a PkgAudioSample, usize),
    }
    let mut events = Vec::new();
    for sample in &video.samples {
        events.push((sample.dts_us, FlvEvent::Video(sample)));
    }
    for (index, track) in package.audio.iter().enumerate() {
        for sample in &track.samples {
            events.push((sample.pts_us, FlvEvent::Audio(sample, index)));
        }
    }
    events.sort_by_key(|(order, _)| *order);
    for (order, event) in events {
        let ms = (order / 1000) as u32;
        match event {
            FlvEvent::Video(sample) => {
                let composition_ms = ((sample.pts_us as i128 - sample.dts_us as i128) / 1000)
                    .clamp(-8_388_608, 8_388_607) as i32;
                let composition = composition_ms.to_be_bytes();
                let mut data = Vec::new();
                data.push(if sample.keyframe { 0x17 } else { 0x27 });
                data.push(0x01);
                data.extend_from_slice(&composition[1..4]);
                data.extend_from_slice(&sample.data);
                file.write_all(&flv_tag(9, ms, &data))
                    .map_err(|e| format!("Cannot write the output file: {e}"))?;
            }
            FlvEvent::Audio(sample, index) => {
                let track = &package.audio[index];
                match &track.codec {
                    PkgAudioCodec::Aac { .. } => {
                        let flags = flv_audio_flags(10, track.sample_rate, track.channels);
                        let mut data = Vec::with_capacity(2 + sample.data.len());
                        data.push(flags);
                        data.push(0x01);
                        data.extend_from_slice(&sample.data);
                        file.write_all(&flv_tag(8, ms, &data))
                            .map_err(|e| format!("Cannot write the output file: {e}"))?;
                    }
                    PkgAudioCodec::Mp3 => {
                        let flags = flv_audio_flags(2, track.sample_rate, track.channels);
                        let mut data = Vec::with_capacity(1 + sample.data.len());
                        data.push(flags);
                        data.extend_from_slice(&sample.data);
                        file.write_all(&flv_tag(8, ms, &data))
                            .map_err(|e| format!("Cannot write the output file: {e}"))?;
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn flv_metadata(tags: &MediaTags, width: u32, height: u32) -> Option<Vec<u8>> {
    if tags.title.is_empty() && tags.show.is_none() {
        return None;
    }
    let mut body = Vec::new();
    body.push(2);
    body.extend_from_slice(&(10u16).to_be_bytes());
    body.extend_from_slice(b"onMetaData");
    body.push(8);
    let count: u32 = if tags.title.is_empty() { 2 } else { 3 };
    body.extend_from_slice(&count.to_le_bytes());
    if !tags.title.is_empty() {
        body.extend_from_slice(&amf_string("title", &tags.title));
    }
    body.extend_from_slice(&amf_double("width", f64::from(width)));
    body.extend_from_slice(&amf_double("height", f64::from(height)));
    body.extend_from_slice(&[0, 0, 9]);
    Some(body)
}

fn amf_string(key: &str, value: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(key.len() as u16).to_be_bytes());
    out.extend_from_slice(key.as_bytes());
    out.push(2);
    out.extend_from_slice(&(value.len() as u16).to_be_bytes());
    out.extend_from_slice(value.as_bytes());
    out
}

fn amf_double(key: &str, value: f64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(key.len() as u16).to_be_bytes());
    out.extend_from_slice(key.as_bytes());
    out.push(0);
    out.extend_from_slice(&value.to_be_bytes());
    out
}

// ---------------------------------------------------------------------------
// RIFF AVI
// ---------------------------------------------------------------------------

fn avi_chunk(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len() + 1);
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn avi_list(list_type: &[u8; 4], children: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + children.len());
    body.extend_from_slice(list_type);
    body.extend_from_slice(children);
    avi_chunk(b"LIST", &body)
}

fn write_avi(path: &Path, package: &Package) -> Result<(), String> {
    let video = package
        .video
        .as_ref()
        .ok_or("AVI delivery requires a video stream")?;
    let (handler, avcc) = match &video.codec {
        PkgVideoCodec::H264 { avcc } => (*b"H264", Some(avcc.clone())),
        PkgVideoCodec::Mpeg2 => (*b"mpg2", None),
        _ => return Err("AVI delivery supports H.264 or MPEG-2 video".into()),
    };
    for track in &package.audio {
        match track.codec {
            PkgAudioCodec::Pcm16 | PkgAudioCodec::Mp3 | PkgAudioCodec::Ac3 | PkgAudioCodec::Aac { .. } => {}
            _ => return Err("AVI delivery supports PCM, MP3, AAC or AC-3 sound".into()),
        }
    }
    let streams = 1 + package.audio.len();
    let total_frames = video.samples.len();
    let max_video_bytes = video.samples.iter().map(|s| s.data.len()).max().unwrap_or(0);
    let fps_num = video.fps_num.max(1);
    let fps_den = video.fps_den.max(1);
    let micro_per_frame = (u64::from(fps_den) * 1_000_000 / u64::from(fps_num)).max(1) as u32;
    let total_bytes: usize = video.samples.iter().map(|s| s.data.len()).sum::<usize>()
        + package
            .audio
            .iter()
            .flat_map(|t| t.samples.iter())
            .map(|s| s.data.len())
            .sum::<usize>();
    let duration_sec = package.duration_us() as f64 / 1_000_000.0;
    let max_bytes_per_sec = if duration_sec > 0.0 {
        (total_bytes as f64 / duration_sec) as u32
    } else {
        0
    };

    let mut avih = Vec::with_capacity(56);
    avih.extend_from_slice(&micro_per_frame.to_le_bytes());
    avih.extend_from_slice(&max_bytes_per_sec.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&0x10u32.to_le_bytes()); // has index
    avih.extend_from_slice(&(total_frames as u32).to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&(streams as u32).to_le_bytes());
    avih.extend_from_slice(&(max_video_bytes as u32).to_le_bytes());
    avih.extend_from_slice(&video.width.to_le_bytes());
    avih.extend_from_slice(&video.height.to_le_bytes());
    avih.extend_from_slice(&[0u8; 16]);

    let mut hdrl = Vec::new();
    hdrl.extend(avi_list(b"hdrl", &{
        let mut inner = avi_chunk(b"avih", &avih);
        // Video stream header and format.
        let mut strh_video = Vec::with_capacity(56);
        strh_video.extend_from_slice(b"vids");
        strh_video.extend_from_slice(&handler);
        strh_video.extend_from_slice(&0u32.to_le_bytes()); // flags
        strh_video.extend_from_slice(&0u16.to_le_bytes()); // priority
        strh_video.extend_from_slice(&0u16.to_le_bytes()); // language
        strh_video.extend_from_slice(&0u32.to_le_bytes()); // initial frames
        strh_video.extend_from_slice(&fps_den.to_le_bytes()); // scale
        strh_video.extend_from_slice(&fps_num.to_le_bytes()); // rate
        strh_video.extend_from_slice(&0u32.to_le_bytes()); // start
        strh_video.extend_from_slice(&(total_frames as u32).to_le_bytes()); // length
        strh_video.extend_from_slice(&(max_video_bytes as u32).to_le_bytes());
        strh_video.extend_from_slice(&0xffff_ffffu32.to_le_bytes()); // quality
        strh_video.extend_from_slice(&0u32.to_le_bytes()); // sample size
        strh_video.extend_from_slice(&0i16.to_le_bytes());
        strh_video.extend_from_slice(&0i16.to_le_bytes());
        strh_video.extend_from_slice(&0i16.to_le_bytes());
        strh_video.extend_from_slice(&0i16.to_le_bytes());
        let mut strf_video = Vec::with_capacity(40 + avcc.as_ref().map_or(0, Vec::len));
        strf_video.extend_from_slice(&40u32.to_le_bytes());
        strf_video.extend_from_slice(&video.width.to_le_bytes());
        strf_video.extend_from_slice(&video.height.to_le_bytes());
        strf_video.extend_from_slice(&1u16.to_le_bytes());
        strf_video.extend_from_slice(&24u16.to_le_bytes());
        strf_video.extend_from_slice(&handler);
        strf_video.extend_from_slice(&0u32.to_le_bytes()); // size image
        strf_video.extend_from_slice(&0u32.to_le_bytes());
        strf_video.extend_from_slice(&0u32.to_le_bytes());
        strf_video.extend_from_slice(&0u32.to_le_bytes());
        strf_video.extend_from_slice(&0u32.to_le_bytes());
        if let Some(config) = &avcc {
            strf_video.extend_from_slice(config);
        }
        let mut strl = avi_chunk(b"strh", &strh_video);
        strl.extend(avi_chunk(b"strf", &strf_video));
        inner.extend(avi_list(b"strl", &strl));
        for track in &package.audio {
            let (codec_tag, bits, block_align, extra) = match &track.codec {
                PkgAudioCodec::Pcm16 => (1u16, 16u16, track.channels * 2, None),
                PkgAudioCodec::Mp3 => (0x0055u16, 0u16, 0u16, None),
                PkgAudioCodec::Ac3 => (0x2000u16, 0u16, 0u16, None),
                PkgAudioCodec::Aac { config } => (0x00ffu16, 16u16, 0u16, Some(&config[..])),
                _ => (1, 16, track.channels * 2, None),
            };
            let mut strh = Vec::with_capacity(56);
            strh.extend_from_slice(b"auds");
            strh.extend_from_slice(match track.codec {
                PkgAudioCodec::Pcm16 => b"PCM ",
                PkgAudioCodec::Mp3 => b"MP3 ",
                PkgAudioCodec::Ac3 => b"AC-3",
                PkgAudioCodec::Aac { .. } => b"AAC ",
                _ => b"\0\0\0\0",
            });
            strh.extend_from_slice(&0u32.to_le_bytes());
            strh.extend_from_slice(&0u16.to_le_bytes());
            strh.extend_from_slice(&0u16.to_le_bytes());
            strh.extend_from_slice(&0u32.to_le_bytes());
            strh.extend_from_slice(&track.frame_samples().to_le_bytes());
            strh.extend_from_slice(&track.sample_rate.to_le_bytes());
            strh.extend_from_slice(&0u32.to_le_bytes());
            strh.extend_from_slice(&(track.samples.len() as u32).to_le_bytes());
            strh.extend_from_slice(&0u32.to_le_bytes());
            strh.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
            strh.extend_from_slice(&0u32.to_le_bytes());
            strh.extend_from_slice(&0i16.to_le_bytes());
            strh.extend_from_slice(&0i16.to_le_bytes());
            strh.extend_from_slice(&0i16.to_le_bytes());
            strh.extend_from_slice(&0i16.to_le_bytes());
            let mut strf = Vec::with_capacity(20);
            strf.extend_from_slice(&codec_tag.to_le_bytes());
            strf.extend_from_slice(&track.channels.to_le_bytes());
            strf.extend_from_slice(&track.sample_rate.to_le_bytes());
            strf.extend_from_slice(&asf_average_bytes_per_second(track).to_le_bytes());
            strf.extend_from_slice(&block_align.to_le_bytes());
            strf.extend_from_slice(&bits.to_le_bytes());
            if let Some(extra) = extra {
                strf.extend_from_slice(&(extra.len() as u16).to_le_bytes());
                strf.extend_from_slice(extra);
            }
            let mut strl = avi_chunk(b"strh", &strh);
            strl.extend(avi_chunk(b"strf", &strf));
            inner.extend(avi_list(b"strl", &strl));
        }
        inner
    }));

    #[derive(Clone)]
    enum AviEvent<'a> {
        Video(&'a PkgVideoSample),
        Audio(&'a PkgAudioSample, usize),
    }
    let mut events = Vec::new();
    for sample in &video.samples {
        events.push((sample.dts_us, AviEvent::Video(sample)));
    }
    for (index, track) in package.audio.iter().enumerate() {
        for sample in &track.samples {
            events.push((sample.pts_us, AviEvent::Audio(sample, index)));
        }
    }
    events.sort_by_key(|(order, _)| *order);
    let mut movi_children = Vec::new();
    let mut idx_entries = Vec::new();
    let mut movi_offset = 4usize; // offset counted from the 'movi' fourcc
    for (_, event) in events {
        let (tag, data, keyframe) = match event {
            AviEvent::Video(sample) => (*b"00dc", &sample.data[..], sample.keyframe),
            AviEvent::Audio(sample, index) => {
                let stream = (index + 1) as u8;
                let tag = [
                    b'0' + stream / 10,
                    b'0' + stream % 10,
                    b'w',
                    b'b',
                ];
                (tag, &sample.data[..], true)
            }
        };
        let chunk = avi_chunk(&tag, data);
        let mut entry = Vec::with_capacity(16);
        entry.extend_from_slice(&tag);
        entry.extend_from_slice(&(if keyframe { 0x10u32 } else { 0u32 }).to_le_bytes());
        entry.extend_from_slice(&(movi_offset as u32).to_le_bytes());
        entry.extend_from_slice(&(data.len() as u32).to_le_bytes());
        idx_entries.extend(entry);
        movi_offset += chunk.len();
        movi_children.extend(chunk);
    }
    let movi = avi_list(b"movi", &movi_children);

    let mut body = Vec::new();
    body.extend_from_slice(b"AVI ");
    body.extend_from_slice(&hdrl);
    body.extend_from_slice(&movi);
    if !idx_entries.is_empty() {
        body.extend_from_slice(&avi_chunk(b"idx1", &idx_entries));
    }
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    let mut file = File::create(path).map_err(|e| format!("Cannot create the output file: {e}"))?;
    file.write_all(&out)
        .map_err(|e| format!("Cannot write the output file: {e}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// ASF / WMV
// ---------------------------------------------------------------------------

const ASF_HEADER: [u8; 16] = [
    0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0x00, 0xaa, 0x00, 0x62, 0xce, 0x6c,
];
const ASF_DATA: [u8; 16] = [
    0x36, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0x00, 0xaa, 0x00, 0x62, 0xce, 0x6c,
];
const ASF_FILE_PROPERTIES: [u8; 16] = [
    0xa1, 0xdc, 0xab, 0x8c, 0x47, 0xa9, 0xcf, 0x11, 0x8e, 0xe4, 0x00, 0xc0, 0x0c, 0x20, 0x53, 0x65,
];
const ASF_STREAM_PROPERTIES: [u8; 16] = [
    0x91, 0x07, 0xdc, 0xb7, 0xb7, 0xa9, 0xcf, 0x11, 0x8e, 0xe6, 0x00, 0xc0, 0x0c, 0x20, 0x53, 0x65,
];
const ASF_VIDEO_MEDIA: [u8; 16] = [
    0xc0, 0xef, 0x19, 0xbc, 0x4d, 0x5b, 0xcf, 0x11, 0xa8, 0xfd, 0x00, 0x80, 0x5f, 0x5c, 0x44, 0x2b,
];
const ASF_AUDIO_MEDIA: [u8; 16] = [
    0x40, 0x9e, 0x69, 0xf8, 0x4d, 0x5b, 0xcf, 0x11, 0xa8, 0xfd, 0x00, 0x80, 0x5f, 0x5c, 0x44, 0x2b,
];
const ASF_NO_ERROR_CORRECTION: [u8; 16] = [
    0x00, 0x57, 0xfb, 0x20, 0x55, 0x5b, 0xcf, 0x11, 0xa8, 0xfd, 0x00, 0x80, 0x5f, 0x5c, 0x44, 0x2b,
];

const ASF_PACKET_SIZE: usize = 1024;
const ASF_PACKET_HEADER_BYTES: usize = 13;
const ASF_PAYLOAD_HEADER_BYTES: usize = 15;
const ASF_MAX_CHUNK: usize =
    ASF_PACKET_SIZE - ASF_PACKET_HEADER_BYTES - ASF_PAYLOAD_HEADER_BYTES;

fn asf_object(id: &[u8; 16], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + body.len());
    out.extend_from_slice(id);
    out.extend_from_slice(&((24 + body.len()) as u64).to_le_bytes());
    out.extend_from_slice(body);
    out
}

fn asf_average_bytes_per_second(track: &PkgAudio) -> u32 {
    let duration_us = track.duration_us();
    let total_bytes: u64 = track.samples.iter().map(|s| s.data.len() as u64).sum();
    if duration_us > 0 && total_bytes > 0 {
        ((total_bytes.saturating_mul(1_000_000)) / duration_us).min(u64::from(u32::MAX)) as u32
    } else {
        track
            .sample_rate
            .saturating_mul(u32::from(track.channels) * 2)
    }
}

fn write_asf(path: &Path, package: &Package) -> Result<(), String> {
    let video = package
        .video
        .as_ref()
        .ok_or("ASF delivery requires a video stream")?;
    let (fourcc, private) = match &video.codec {
        PkgVideoCodec::H264 { avcc } => (*b"avc1", avcc.clone()),
        PkgVideoCodec::Mpeg2 => (*b"mpg2", Vec::new()),
        _ => return Err("ASF delivery supports H.264 or MPEG-2 video".into()),
    };
    for track in &package.audio {
        match track.codec {
            PkgAudioCodec::Pcm16 | PkgAudioCodec::Aac { .. } | PkgAudioCodec::Ac3 => {}
            _ => return Err("ASF delivery supports PCM, AAC or AC-3 sound".into()),
        }
    }
    fn stream_props(number: u16, kind: &[u8; 16], format: &[u8]) -> Vec<u8> {
        let mut sp = Vec::with_capacity(54 + format.len());
        sp.extend_from_slice(kind);
        sp.extend_from_slice(&ASF_NO_ERROR_CORRECTION);
        sp.extend_from_slice(&0u64.to_le_bytes());
        sp.extend_from_slice(&(format.len() as u32).to_le_bytes());
        sp.extend_from_slice(&0u32.to_le_bytes());
        sp.extend_from_slice(&number.to_le_bytes());
        sp.extend_from_slice(&0u32.to_le_bytes());
        sp.extend_from_slice(format);
        asf_object(&ASF_STREAM_PROPERTIES, &sp)
    }
    let mut streams: Vec<Vec<u8>> = Vec::new();
    let format_size = 40 + private.len();
    let mut vformat = Vec::new();
    vformat.extend_from_slice(&video.width.to_le_bytes());
    vformat.extend_from_slice(&video.height.to_le_bytes());
    vformat.push(2);
    vformat.extend_from_slice(&(format_size as u16).to_le_bytes());
    vformat.extend_from_slice(&(format_size as u32).to_le_bytes());
    vformat.extend_from_slice(&video.width.to_le_bytes());
    vformat.extend_from_slice(&video.height.to_le_bytes());
    vformat.extend_from_slice(&1u16.to_le_bytes());
    vformat.extend_from_slice(&24u16.to_le_bytes());
    vformat.extend_from_slice(&fourcc);
    vformat.extend_from_slice(&video.width.saturating_mul(video.height).saturating_mul(3).to_le_bytes());
    vformat.extend_from_slice(&[0u8; 16]);
    vformat.extend_from_slice(&private);
    streams.push(stream_props(1, &ASF_VIDEO_MEDIA, &vformat));
    for (index, track) in package.audio.iter().enumerate() {
        let avg_bytes = asf_average_bytes_per_second(track);
        let (tag, block_align, bits, codec_extra) = match &track.codec {
            PkgAudioCodec::Pcm16 => (1u16, track.channels * 2, 16u16, None),
            PkgAudioCodec::Aac { config } => (0x00ffu16, 0u16, 16u16, Some(config.as_slice())),
            PkgAudioCodec::Ac3 => (0x2000u16, 0u16, 0u16, None),
            _ => (1, 16, 16, None),
        };
        let mut aformat = Vec::new();
        aformat.extend_from_slice(&tag.to_le_bytes());
        aformat.extend_from_slice(&track.channels.to_le_bytes());
        aformat.extend_from_slice(&track.sample_rate.to_le_bytes());
        aformat.extend_from_slice(&avg_bytes.to_le_bytes());
        aformat.extend_from_slice(&block_align.to_le_bytes());
        aformat.extend_from_slice(&bits.to_le_bytes());
        let extra_len = codec_extra.map_or(0usize, <[u8]>::len) as u16;
        aformat.extend_from_slice(&extra_len.to_le_bytes());
        if let Some(extra) = codec_extra {
            aformat.extend_from_slice(extra);
        }
        streams.push(stream_props(
            (index + 2) as u16,
            &ASF_AUDIO_MEDIA,
            &aformat,
        ));
    }

    #[derive(Clone)]
    enum AsfEvent<'a> {
        Video(&'a PkgVideoSample),
        Audio(&'a PkgAudioSample, usize),
    }
    let mut events = Vec::new();
    for sample in &video.samples {
        events.push((sample.dts_us, AsfEvent::Video(sample)));
    }
    for (index, track) in package.audio.iter().enumerate() {
        for sample in &track.samples {
            events.push((sample.pts_us, AsfEvent::Audio(sample, index)));
        }
    }
    events.sort_by_key(|(order, _)| *order);
    let frame_us = u64::from(video.fps_den.max(1))
        .saturating_mul(1_000_000)
        / u64::from(video.fps_num.max(1));
    let video_duration_ms = (frame_us / 1000) as u16;
    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut object_numbers: Vec<u8> = vec![1; 1 + package.audio.len()];
    for (pts, event) in events {
        let (stream_index, stream_number, data, pts_ms, duration_ms, keyframe) = match event {
            AsfEvent::Video(sample) => (
                0usize,
                1u8,
                sample.data.as_slice(),
                (pts / 1000) as u32,
                video_duration_ms,
                sample.keyframe,
            ),
            AsfEvent::Audio(sample, index) => {
                let track = &package.audio[index];
                let duration_ms = if track.sample_rate > 0 {
                    (u64::from(sample.duration_samples) * 1000 / u64::from(track.sample_rate))
                        as u16
                } else {
                    0
                };
                (
                    index + 1,
                    (index + 2) as u8,
                    sample.data.as_slice(),
                    (pts / 1000) as u32,
                    duration_ms,
                    false,
                )
            }
        };
        let object_number = object_numbers[stream_index];
        object_numbers[stream_index] = if object_number == 255 {
            1
        } else {
            object_number + 1
        };
        let stream_byte = stream_number | if keyframe { 0x80 } else { 0x00 };
        if data.is_empty() {
            continue;
        }
        let mut offset = 0usize;
        while offset < data.len() {
            let end = (offset + ASF_MAX_CHUNK).min(data.len());
            let chunk = &data[offset..end];
            let pad = ASF_PACKET_SIZE
                - ASF_PACKET_HEADER_BYTES
                - ASF_PAYLOAD_HEADER_BYTES
                - chunk.len();
            let mut packet = Vec::with_capacity(ASF_PACKET_SIZE);
            packet.extend_from_slice(&[0x82, 0x00, 0x00, 0x10, 0x5d]);
            packet.extend_from_slice(&(pad as u16).to_le_bytes());
            packet.extend_from_slice(&pts_ms.to_le_bytes());
            packet.extend_from_slice(&duration_ms.to_le_bytes());
            packet.push(stream_byte);
            packet.push(object_number);
            packet.extend_from_slice(&(offset as u32).to_le_bytes());
            packet.push(8);
            packet.extend_from_slice(&(data.len() as u32).to_le_bytes());
            packet.extend_from_slice(&pts_ms.to_le_bytes());
            packet.extend_from_slice(chunk);
            packet.resize(ASF_PACKET_SIZE, 0);
            packets.push(packet);
            offset = end;
        }
    }
    let packet_count = packets.len() as u64;
    let duration_us = package.duration_us();
    let duration_100ns = duration_us.saturating_mul(10);
    let media_bytes: u64 = video.samples.iter().map(|s| s.data.len() as u64).sum::<u64>()
        + package
            .audio
            .iter()
            .flat_map(|track| track.samples.iter())
            .map(|sample| sample.data.len() as u64)
            .sum::<u64>();
    let max_bitrate = if duration_us > 0 {
        ((media_bytes.saturating_mul(8_000_000)) / duration_us).min(u64::from(u32::MAX)) as u32
    } else {
        0
    };

    let mut props = vec![0u8; 80];
    props[24..32].copy_from_slice(&116_444_736_000_000_000u64.to_le_bytes());
    props[32..40].copy_from_slice(&packet_count.to_le_bytes());
    props[40..48].copy_from_slice(&duration_100ns.to_le_bytes());
    props[48..56].copy_from_slice(&duration_100ns.to_le_bytes());
    props[64..68].copy_from_slice(&2u32.to_le_bytes());
    props[68..72].copy_from_slice(&(ASF_PACKET_SIZE as u32).to_le_bytes());
    props[72..76].copy_from_slice(&(ASF_PACKET_SIZE as u32).to_le_bytes());
    props[76..80].copy_from_slice(&max_bitrate.to_le_bytes());

    let declared = 1 + streams.len();
    let mut header_children = asf_object(&ASF_FILE_PROPERTIES, &props);
    for stream in &streams {
        header_children.extend_from_slice(stream);
    }
    let mut header_body = Vec::with_capacity(6 + header_children.len());
    header_body.extend_from_slice(&(declared as u32).to_le_bytes());
    header_body.extend_from_slice(&[1, 2]);
    header_body.extend_from_slice(&header_children);
    let mut header = asf_object(&ASF_HEADER, &header_body);
    let packet_bytes = packets.len().saturating_mul(ASF_PACKET_SIZE);
    let total_size = header.len() + 50 + packet_bytes;
    let file_size_offset = 30 + 24 + 16;
    header[file_size_offset..file_size_offset + 8]
        .copy_from_slice(&(total_size as u64).to_le_bytes());

    let mut data_body = Vec::with_capacity(26 + packet_bytes);
    data_body.extend_from_slice(&[0u8; 16]);
    data_body.extend_from_slice(&packet_count.to_le_bytes());
    data_body.extend_from_slice(&[1, 1]);
    for packet in &packets {
        data_body.extend_from_slice(packet);
    }
    let data = asf_object(&ASF_DATA, &data_body);
    let mut out = Vec::with_capacity(header.len() + data.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(&data);
    let mut file = File::create(path).map_err(|e| format!("Cannot create the output file: {e}"))?;
    file.write_all(&out)
        .map_err(|e| format!("Cannot write the output file: {e}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Dispatch and audio-only files
// ---------------------------------------------------------------------------

/// Writes an encoded package into a real container of the requested format.
pub fn write_package(
    path: &Path,
    format: MediaFormat,
    package: &Package,
    tags: &MediaTags,
) -> Result<(), String> {
    match format {
        MediaFormat::Mp4 => write_mp4(path, package, tags, *b"isom"),
        MediaFormat::Mov => write_mp4(path, package, tags, *b"qt  "),
        MediaFormat::Mkv => write_matroska(path, package, tags, "matroska"),
        MediaFormat::WebM => write_matroska(path, package, tags, "webm"),
        MediaFormat::TransportStream => write_ts(path, package),
        MediaFormat::Flv => write_flv(path, package, tags),
        MediaFormat::Avi => write_avi(path, package),
        MediaFormat::Wmv => write_asf(path, package),
        other => Err(format!(
            "{} is not a movie container format",
            other.id()
        )),
    }
}

/// Writes one audio stream as a real file of the requested audio format.
pub fn write_audio_file(
    path: &Path,
    format: MediaFormat,
    sound: &Soundtrack,
    target_codec: TargetAudioCodec,
    bitrate_kbps: u32,
    sample_rate: Option<u32>,
    channels: Option<u32>,
    tags: &MediaTags,
    artwork: Option<&audio_codecs::Artwork>,
) -> Result<(), String> {
    let channels = channels
        .map(|c| u16::try_from(c.clamp(1, 8)).unwrap_or(2))
        .unwrap_or_else(|| u16::try_from(sound.channels.max(1)).unwrap_or(2));
    let rate = sample_rate.unwrap_or(sound.sample_rate).max(1);
    let (format_stream, samples) = pcm_i32_from_sound(sound, rate, channels)?;
    let bitrate = if bitrate_kbps == 0 {
        DEFAULT_AUDIO_BITRATE_KBPS
    } else {
        bitrate_kbps
    };
    let bytes = match format {
        MediaFormat::Wav => write_wav_bytes(&format_stream, &samples)?,
        MediaFormat::Flac => {
            let song = audio_codecs::SongMetadata {
                title: tags.title.clone(),
                artist: String::new(),
                album: String::new(),
                lyrics: None,
                artwork: artwork.cloned(),
            };
            // A FLAC that carries neither a title nor a cover is written without
            // the metadata blocks.
            if song.title.is_empty() && song.artwork.is_none() {
                audio_codecs::encode_flac(&format_stream, &samples)?
            } else {
                audio_codecs::encode_flac_with_metadata(&format_stream, &samples, &song)?
            }
        }
        MediaFormat::Mp3 => audio_codecs::encode_mp3(&format_stream, &samples)?,
        MediaFormat::Aac => audio_codecs::encode_aac_adts(&format_stream, &samples, bitrate)?,
        MediaFormat::Alac => {
            let _ = target_codec;
            return write_m4a_alac(path, &format_stream, &samples, tags);
        }
        other => {
            return Err(format!(
                "{} cannot be written as a sound-only file",
                other.id()
            ))
        }
    };
    let mut file = File::create(path).map_err(|e| format!("Cannot create the output file: {e}"))?;
    file.write_all(&bytes)
        .map_err(|e| format!("Cannot write the output file: {e}"))?;
    Ok(())
}

fn write_m4a_alac(
    path: &Path,
    format: &StreamFormat,
    samples: &[i32],
    tags: &MediaTags,
) -> Result<(), String> {
    let total_samples = samples.len() / usize::from(format.channels.max(1));
    let (cookie, frames, _total) = audio_codecs::encode_alac(format, samples)?;
    let mut writer = Mp4Writer::create_audio_only(path, tags, *b"M4A ")?;
    let spec = AudioTrackSpec::alac(
        "Sound",
        *b"und",
        format.sample_rate,
        format.channels,
        cookie,
    );
    let index = writer.add_audio(spec);
    writer.set_audio_frame_samples(index, 4096);
    let count = frames.len();
    let mut consumed = 0usize;
    for (frame_index, frame) in frames.into_iter().enumerate() {
        let duration = if frame_index + 1 == count {
            total_samples.saturating_sub(consumed).max(1)
        } else {
            4096
        } as u32;
        consumed += duration as usize;
        writer.write_audio_sample_with_duration(index, &frame, duration)?;
    }
    writer.finish()
}

/// Writes raw decoded audio samples into a WAV file at the given shape.
pub fn write_wav_bytes(format: &StreamFormat, samples: &[i32]) -> Result<Vec<u8>, String> {
    audio_codecs::encode_wav(format, samples)
}
