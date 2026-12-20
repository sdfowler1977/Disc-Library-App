//! Recognising a source and reading what the pipeline needs to know about it.
//!
//! The probe reads the container and the elementary stream headers directly.
//! Nothing is asked of an external program, so a source can be inspected on a
//! machine that has no media tools installed at all.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use super::types::Rect;

type R<T> = Result<T, String>;

/// The kind of source the pipeline was handed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    /// An ISO base media file with a faststart or plain movie header.
    Mp4,
    /// A Matroska file.
    Matroska,
    /// An AVI file.
    Avi,
    /// An advanced systems format file, which is what a WMV file is.
    Asf,
    /// An MPEG-2 program stream, the shape a DVD video is stored in.
    ProgramStream,
    TransportStream,
    /// A bare MPEG-2 video elementary stream.
    Mpeg2Elementary,
    /// A bare AC-3 audio elementary stream.
    Ac3Elementary,
    /// One of the older containers and codecs the library still holds.
    Legacy(super::legacy::Legacy),
}

/// Everything the pipeline needs to know about a source before encoding.
#[derive(Debug, Clone, PartialEq)]
pub struct Info {
    /// Coded picture size in pixels.
    pub size: (u32, u32),
    /// Pixel aspect ratio numerator and denominator.
    pub par: (u32, u32),
    /// Frame rate numerator and denominator.
    pub fps: (u32, u32),
    /// Total media duration in 100-nanosecond ticks.
    pub ticks: u64,
    /// Video codec four character code.
    pub video: u32,
    /// Audio codec four character code.
    pub audio: u32,
}

impl Default for Info {
    fn default() -> Self {
        Self {
            size: (0, 0),
            par: (1, 1),
            fps: (25, 1),
            ticks: 0,
            video: 0,
            audio: 0,
        }
    }
}

/// The four character code of a video codec.
pub const VIDEO_MPEG2: u32 = 0x0000_3231; // '12M2' reversed for the file order
pub const VIDEO_H264: u32 = 0x3436_3248; // 'H264'
pub const VIDEO_HEVC: u32 = 0x3536_3248; // 'H265'
pub const VIDEO_VP9: u32 = 0x3930_5056; // 'VP09'
pub const VIDEO_AV1: u32 = 0x3130_5641; // 'AV01'
pub const AUDIO_AAC: u32 = 0x0000_1610;
pub const AUDIO_AC3: u32 = 0x0000_0AC3;
pub const AUDIO_MP3: u32 = 0x2033_504D; // 'MP3 '
pub const AUDIO_PCM: u32 = 0x004D_4350; // 'PCM'
pub const AUDIO_FLAC: u32 = 0x4341_4C46; // 'FLAC'
pub const AUDIO_ALAC: u32 = 0x4341_4C41; // 'ALAC'
pub const AUDIO_OPUS: u32 = 0x5355_504F; // 'OPUS'

// The codes of the older codecs the library still holds. Each one is written
// the same way as the codes above, so the little-endian bytes of the number
// spell the four character code the container uses.
pub const VIDEO_BINK: u32 = 0x4B4E_4942; // 'BINK'
pub const VIDEO_SMACKER: u32 = 0x524B_4D53; // 'SMKR'
pub const VIDEO_DV: u32 = 0x2056_4420; // 'DV  '
pub const VIDEO_MPEG1: u32 = 0x504D_4547; // 'MPEG'
pub const VIDEO_H263: u32 = 0x3336_3248; // 'H263'
pub const VIDEO_VP6: u32 = 0x3650_5646; // 'VP6 '
pub const VIDEO_FLV: u32 = 0x2056_4C46; // 'FLV '
pub const VIDEO_MJPEG: u32 = 0x4750_4A4D; // 'MJPG'
pub const VIDEO_MPEG4: u32 = 0x3456_504D; // 'MP4V'
pub const VIDEO_VC1: u32 = 0x3156_4357; // 'WVC1'
pub const VIDEO_CINEPAK: u32 = 0x6469_7663; // 'cvid'
pub const VIDEO_INDEO: u32 = 0x3233_5649; // 'IV32'

/// The name a codec is known by.
///
/// A codec the pipeline does not know has no name, so a source is never
/// described by a name that was guessed.
pub fn codec_name(code: u32) -> &'static str {
    match code {
        VIDEO_H264 => "h264",
        VIDEO_HEVC => "hevc",
        VIDEO_VP9 => "vp9",
        VIDEO_AV1 => "av1",
        VIDEO_MPEG2 => "mpeg2video",
        VIDEO_MPEG1 => "mpeg1video",
        VIDEO_BINK => "bink",
        VIDEO_SMACKER => "smacker",
        VIDEO_DV => "dv",
        VIDEO_FLV => "flv",
        VIDEO_H263 => "h263",
        VIDEO_VP6 => "vp6",
        VIDEO_MJPEG => "mjpeg",
        VIDEO_MPEG4 => "mpeg4",
        VIDEO_VC1 => "vc1",
        VIDEO_CINEPAK => "cvid",
        VIDEO_INDEO => "iv32",
        AUDIO_AAC => "aac",
        AUDIO_AC3 => "ac3",
        AUDIO_MP3 => "mp3",
        AUDIO_PCM => "pcm",
        AUDIO_FLAC => "flac",
        AUDIO_ALAC => "alac",
        AUDIO_OPUS => "opus",
        _ => "",
    }
}

/// Read the first bytes of a file so the container can be recognised.
fn head(path: &Path, count: usize) -> R<Vec<u8>> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
    let mut buffer = vec![0u8; count];
    let mut filled = 0usize;
    while filled < count {
        let read = file
            .read(&mut buffer[filled..])
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    buffer.truncate(filled);
    Ok(buffer)
}

/// Work out what kind of source this is by looking at its bytes.
pub fn detect(path: &Path) -> R<SourceKind> {
    let bytes = head(path, 576)?;
    if super::transport::packet_layout(&bytes).is_some() {
        return Ok(SourceKind::TransportStream);
    }
    if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        return Ok(SourceKind::Mp4);
    }
    if bytes.len() >= 4 && bytes[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return Ok(SourceKind::Matroska);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"AVI " {
        return Ok(SourceKind::Avi);
    }
    if bytes.len() >= 16
        && bytes[..16]
            == [
                0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62,
                0xCE, 0x6C,
            ]
    {
        return Ok(SourceKind::Asf);
    }
    if bytes.len() >= 4 && &bytes[0..4] == &[0x00, 0x00, 0x01, 0xBA] {
        return Ok(SourceKind::ProgramStream);
    }
    if bytes.len() >= 2 && bytes[0] == 0x0B && bytes[1] == 0x77 {
        return Ok(SourceKind::Ac3Elementary);
    }
    // The older containers the library still holds are recognised by their
    // own bytes. None of them is refused by name.
    if let Some(kind) = super::legacy::detect(&bytes) {
        return Ok(SourceKind::Legacy(kind));
    }
    // A bare MPEG-2 elementary stream starts with a sequence header.
    let window = head(path, 64 * 1024)?;
    if window.windows(4).any(|w| w == [0x00, 0x00, 0x01, 0xB3]) {
        return Ok(SourceKind::Mpeg2Elementary);
    }
    Err("Unsupported source format".into())
}

pub(super) fn probe_transport(path: &Path) -> R<(Info, u64)> {
    let (info, shapes) = probe_transport_streams(path)?;
    Ok((info, shapes.len() as u64))
}

/// One audio track as the container's own headers state it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioShape {
    pub codec: u32,
    pub sample_rate: u32,
    pub channels: u16,
}

fn probe_transport_streams(path: &Path) -> R<(Info, Vec<AudioShape>)> {
    use super::transport::{demux, Codec};
    let tracks = demux(&std::fs::read(path).map_err(|e| e.to_string())?)?;
    let video = tracks
        .iter()
        .find(|track| matches!(track.codec, Codec::Video | Codec::H264))
        .ok_or("Transport stream has no picture track")?;
    let (size, fps, video_code) = match video.codec {
        Codec::H264 => {
            let (size, fps) = h264_transport_shape(&video.bytes)
                .ok_or("Transport stream has no H.264 sequence parameter set")?;
            (size, fps, VIDEO_H264)
        }
        _ => {
            let sequence = super::mpeg2::find_sequence_header(&video.bytes)
                .ok_or("Transport stream has no MPEG-2 sequence header")?;
            (
                (sequence.width as u32, sequence.height as u32),
                (sequence.frame_rate_num, sequence.frame_rate_den),
                VIDEO_MPEG2,
            )
        }
    };
    let mut shapes = Vec::new();
    let mut ordered: Vec<_> = tracks
        .iter()
        .filter(|track| !matches!(track.codec, Codec::Video | Codec::H264))
        .collect();
    ordered.sort_by_key(|track| (!track.language.eq_ignore_ascii_case(b"eng"), track.pid));
    for track in ordered {
        if let Some(shape) = transport_audio_shape(track.codec, &track.bytes) {
            shapes.push(shape);
        }
    }
    let info = Info {
        size,
        fps,
        video: video_code,
        audio: shapes.first().map_or(0, |shape| shape.codec),
        ..Info::default()
    };
    Ok((info, shapes))
}

fn find_start_codes(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        if bytes[i] == 0 && bytes[i + 1] == 0 {
            if bytes[i + 2] == 1 {
                let start = i + 3;
                let mut end = start;
                while end + 3 <= bytes.len()
                    && !(bytes[end] == 0 && bytes[end + 1] == 0 && bytes[end + 2] == 1)
                {
                    end += 1;
                }
                while end > start && bytes[end - 1] == 0 {
                    end -= 1;
                }
                if end > start {
                    out.push((start, end));
                }
                i = end.max(start);
                continue;
            }
            if i + 4 <= bytes.len() && bytes[i + 2] == 0 && bytes[i + 3] == 1 {
                let start = i + 4;
                let mut end = start;
                while end + 3 <= bytes.len()
                    && !(bytes[end] == 0 && bytes[end + 1] == 0 && bytes[end + 2] == 1)
                {
                    end += 1;
                }
                while end > start && bytes[end - 1] == 0 {
                    end -= 1;
                }
                if end > start {
                    out.push((start, end));
                }
                i = end.max(start);
                continue;
            }
        }
        i += 1;
    }
    out
}

fn h264_transport_shape(bytes: &[u8]) -> Option<((u32, u32), (u32, u32))> {
    for (start, end) in find_start_codes(bytes) {
        let nal = &bytes[start..end];
        if nal[0] & 0x1f == 7 {
            if let Ok((width, height, rate)) = super::h264::sps_dimensions_and_rate(nal) {
                return Some(((width, height), rate.unwrap_or((25, 1))));
            }
        }
    }
    None
}

fn transport_audio_shape(codec: super::transport::Codec, bytes: &[u8]) -> Option<AudioShape> {
    use super::transport::Codec;
    match codec {
        Codec::Ac3 => {
            let info = super::ac3::parse_frame_header(bytes)?;
            Some(AudioShape {
                codec: AUDIO_AC3,
                sample_rate: info.sample_rate,
                channels: info.channels,
            })
        }
        Codec::Aac => {
            let (sample_rate, channels) = adts_shape(bytes)?;
            Some(AudioShape {
                codec: AUDIO_AAC,
                sample_rate,
                channels,
            })
        }
        Codec::Mp3 => {
            let (sample_rate, channels) = mp3_frame_shape(bytes)?;
            Some(AudioShape {
                codec: AUDIO_MP3,
                sample_rate,
                channels,
            })
        }
        _ => None,
    }
}

fn adts_shape(bytes: &[u8]) -> Option<(u32, u16)> {
    let mut pos = 0usize;
    while pos + 7 <= bytes.len() {
        if bytes[pos] == 0xFF && bytes[pos + 1] & 0xF0 == 0xF0 {
            let rate_index = usize::from((bytes[pos + 2] >> 2) & 0x0F);
            if rate_index < 13 {
                let rates = [
                    96_000u32, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000,
                    12_000, 11_025, 8_000, 7_350,
                ];
                let channels = (((bytes[pos + 2] & 0x01) << 2) | (bytes[pos + 3] >> 6)) as u16;
                return Some((rates[rate_index], channels.max(1)));
            }
        }
        pos += 1;
    }
    None
}

fn mp3_frame_shape(bytes: &[u8]) -> Option<(u32, u16)> {
    let mut pos = 0usize;
    if bytes.starts_with(b"ID3") && bytes.len() >= 10 {
        let size = (usize::from(bytes[6] & 0x7f) << 21)
            | (usize::from(bytes[7] & 0x7f) << 14)
            | (usize::from(bytes[8] & 0x7f) << 7)
            | usize::from(bytes[9] & 0x7f);
        pos = 10 + size;
    }
    while pos + 4 <= bytes.len() {
        let header = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        if header & 0xFFE0_0000 == 0xFFE0_0000 {
            let version = (header >> 19) & 0x03;
            let layer = (header >> 17) & 0x03;
            let rate_index = ((header >> 10) & 0x03) as usize;
            if version != 1 && layer == 1 && rate_index < 3 {
                let base = [44_100u32, 48_000, 32_000][rate_index];
                let rate = match version {
                    3 => base,
                    2 => base / 2,
                    0 => base / 4,
                    _ => base,
                };
                let channels = if (header >> 6) & 0x03 == 3 { 1 } else { 2 };
                return Some((rate, channels));
            }
        }
        pos += 1;
    }
    None
}

/// Read what the pipeline needs to know about a source.
pub fn probe(path: &Path) -> R<Info> {
    probe_streams(path).map(|(info, _)| info)
}

/// Read what the pipeline needs to know about a source and the shape of every
/// sound track its own headers state.
pub fn probe_streams(path: &Path) -> R<(Info, Vec<AudioShape>)> {
    match detect(path)? {
        SourceKind::Mp4 => probe_mp4_streams(path),
        SourceKind::Matroska => super::containers::probe_matroska_streams(path),
        SourceKind::Avi => super::containers::probe_avi_streams(path),
        SourceKind::Asf => super::containers::probe_asf_streams(path),
        SourceKind::ProgramStream => probe_program_stream(path).map(|info| (info, Vec::new())),
        SourceKind::TransportStream => probe_transport_streams(path),
        SourceKind::Mpeg2Elementary => probe_mpeg2_elementary(path).map(|info| (info, Vec::new())),
        SourceKind::Ac3Elementary => probe_ac3_elementary(path).map(|info| (info, Vec::new())),
        SourceKind::Legacy(kind) => match kind {
            super::legacy::Legacy::Bink1 | super::legacy::Legacy::Bink2 => {
                super::legacy::probe_bink(path).map(|info| (info, Vec::new()))
            }
            super::legacy::Legacy::Smacker => {
                super::legacy::probe_smacker(path).map(|info| (info, Vec::new()))
            }
            super::legacy::Legacy::Flv => {
                let info = super::legacy::probe_flv(path)?;
                let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
                let shapes = flv_audio_shape(&bytes).into_iter().collect();
                Ok((info, shapes))
            }
            super::legacy::Legacy::Dv => {
                super::legacy::probe_dv(path).map(|info| (info, Vec::new()))
            }
        },
    }
}

fn mp4_video_code(track: &super::mp4::Mp4Track) -> u32 {
    match track.codec.as_str() {
        "avc1" | "avc3" | "H264" => VIDEO_H264,
        "hvc1" | "hev1" | "H265" => VIDEO_HEVC,
        "vp09" | "VP09" => VIDEO_VP9,
        "av01" | "AV01" => VIDEO_AV1,
        "mp4v" => VIDEO_MPEG4,
        "m2v1" => VIDEO_MPEG2,
        _ if track.codec.to_ascii_lowercase().contains("mpeg2") => VIDEO_MPEG2,
        _ => 0,
    }
}

fn mp4_audio_code(track: &super::mp4::Mp4Track) -> u32 {
    match track.codec.as_str() {
        "mp4a" => {
            // MP3 in an MPEG-4 container uses the same sample entry; its
            // object type is 0x6b or 0x69 in the audio specific config.
            if track.audio_specific_config[0] >> 3 == 6 {
                AUDIO_MP3
            } else {
                AUDIO_AAC
            }
        }
        "ac-3" | "ac3 " => AUDIO_AC3,
        "alac" => AUDIO_ALAC,
        "fLaC" => AUDIO_FLAC,
        ".mp3" => AUDIO_MP3,
        "Opus" => AUDIO_OPUS,
        "sowt" | "twos" | "lpcm" | "ipcm" => AUDIO_PCM,
        _ if track.is_ac3 => AUDIO_AC3,
        _ => 0,
    }
}

/// Read the track tables of an MP4 source.
fn probe_mp4_streams(path: &Path) -> R<(Info, Vec<AudioShape>)> {
    let tracks = super::mp4::read_tracks(path)?;
    let video = tracks.iter().find(|t| t.is_video());
    let (width, height) = video.map(|t| (t.width, t.height)).unwrap_or((0, 0));
    let fps = video
        .map(|t| {
            if t.sample_delta == 0 {
                (25u32, 1u32)
            } else {
                (t.timescale / t.sample_delta.max(1), 1)
            }
        })
        .unwrap_or((25, 1));
    let ticks = tracks
        .iter()
        .map(|t| {
            let seconds = t.duration_ticks as f64 / f64::from(t.timescale.max(1));
            (seconds * 10_000_000.0) as u64
        })
        .max()
        .unwrap_or(0);
    let mut shapes = Vec::new();
    for track in tracks.iter().filter(|t| !t.is_video()) {
        shapes.push(AudioShape {
            codec: mp4_audio_code(track),
            sample_rate: track.sample_rate,
            channels: track.channels,
        });
    }
    let info = Info {
        size: (width, height),
        par: (1, 1),
        fps,
        ticks,
        video: video.map(mp4_video_code).unwrap_or(0),
        audio: shapes.first().map_or(0, |shape| shape.codec),
    };
    Ok((info, shapes))
}

/// Read the first sound tag of a Flash video file.
fn flv_audio_shape(bytes: &[u8]) -> Option<AudioShape> {
    if bytes.len() < 13 || &bytes[..3] != b"FLV" {
        return None;
    }
    let mut pos = 13usize;
    while pos + 11 <= bytes.len() {
        let tag_type = bytes[pos];
        let size = (usize::from(bytes[pos + 1]) << 16)
            | (usize::from(bytes[pos + 2]) << 8)
            | usize::from(bytes[pos + 3]);
        let data = pos + 11;
        if data + size > bytes.len() {
            break;
        }
        if tag_type == 8 && size >= 2 {
            let flags = bytes[data];
            let rate_index = usize::from((flags >> 2) & 0x03);
            let rates = [5_500u32, 11_000, 22_000, 44_000];
            let sample_rate = *rates.get(rate_index)?;
            let channels = if flags & 0x01 != 0 { 2 } else { 1 };
            let codec = match flags >> 4 {
                2 => AUDIO_MP3,
                10 => AUDIO_AAC,
                3 | 0 | 1 => AUDIO_PCM,
                _ => return None,
            };
            let is_aac = flags >> 4 == 10;
            if is_aac && size >= 4 {
                // AAC sequence header: object type and rate index follow the
                // five bit audio object type and four bit frequency index.
                let cfg = &bytes[data + 2..data + 4];
                let rate_index = usize::from(((cfg[0] & 0x07) << 1) | (cfg[1] >> 7));
                let table = [
                    96_000u32, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000,
                    12_000, 11_025, 8_000, 7_350,
                ];
                let rate = table.get(rate_index).copied().unwrap_or(sample_rate);
                let channel_bits = ((cfg[1] >> 3) & 0x0F) as u16;
                return Some(AudioShape {
                    codec,
                    sample_rate: rate,
                    channels: channel_bits.max(1),
                });
            }
            return Some(AudioShape {
                codec,
                sample_rate,
                channels,
            });
        }
        pos = data + size + 4;
    }
    None
}

/// Read the geometry and frame rate of a program stream.
fn probe_program_stream(path: &Path) -> R<Info> {
    let info = super::ps::PsDemuxer::probe(path)?;
    if !info.has_video {
        return Err("The program stream has no video".into());
    }
    let fps = if info.fps.0 == 0 {
        (25u32, 1u32)
    } else {
        info.fps
    };
    let ticks = super::ps::duration_ticks(path)?;
    Ok(Info {
        size: (info.width, info.height),
        par: (1, 1),
        fps,
        ticks,
        video: VIDEO_MPEG2,
        audio: if info.has_ac3 { AUDIO_AC3 } else { 0 },
    })
}

/// Read the geometry and frame rate of a bare MPEG-2 elementary stream.
fn probe_mpeg2_elementary(path: &Path) -> R<Info> {
    let window = head(path, 256 * 1024)?;
    let sequence = super::mpeg2::find_sequence_header(&window)
        .ok_or_else(|| "The MPEG-2 stream has no sequence header".to_string())?;
    let rect = Rect::new(0, 0, sequence.width as u32, sequence.height as u32);
    // The first generation of the format has no sequence extension. Both are
    // read the same way, but the codec is named for what the file holds.
    let video = if super::legacy::has_sequence_extension(&window) {
        VIDEO_MPEG2
    } else {
        VIDEO_MPEG1
    };
    Ok(Info {
        size: (rect.width, rect.height),
        par: (1, 1),
        fps: (sequence.frame_rate_num, sequence.frame_rate_den),
        ticks: 0,
        video,
        audio: 0,
    })
}

/// Read the parameters of a bare AC-3 elementary stream.
fn probe_ac3_elementary(path: &Path) -> R<Info> {
    let window = head(path, 64 * 1024)?;
    super::ac3::parse_frame_header(&window)
        .ok_or_else(|| "The AC-3 stream has no syncframe".to_string())?;
    Ok(Info {
        size: (0, 0),
        par: (1, 1),
        fps: (25, 1),
        ticks: 0,
        video: 0,
        audio: AUDIO_AC3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::ac3::{generate_ac3_stream, Ac3Role};
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

    fn scratch(tag: &str) -> std::path::PathBuf {
        crate::media_pipeline::scratch_dir("disc-source", tag)
    }

    #[test]
    fn an_mpeg2_elementary_stream_is_recognised_and_measured() {
        let dir = scratch("mpeg2");
        let path = dir.join("clip.m2v");
        let es = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 2,
            aspect: VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 16,
        });
        std::fs::write(&path, &es).expect("write");

        assert_eq!(detect(&path).expect("detect"), SourceKind::Mpeg2Elementary);
        let info = probe(&path).expect("probe");
        assert_eq!(info.size, (64, 48));
        assert_eq!(info.video, VIDEO_MPEG2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_ac3_stream_is_recognised() {
        let dir = scratch("ac3");
        let path = dir.join("track.ac3");
        std::fs::write(&path, generate_ac3_stream(2, Ac3Role::Main)).expect("write");
        assert_eq!(detect(&path).expect("detect"), SourceKind::Ac3Elementary);
        let info = probe(&path).expect("probe");
        assert_eq!(info.audio, AUDIO_AC3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_that_is_not_media_is_rejected() {
        let dir = scratch("junk");
        let path = dir.join("notes.txt");
        std::fs::write(&path, b"just some text, nothing to decode").expect("write");
        assert!(detect(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
