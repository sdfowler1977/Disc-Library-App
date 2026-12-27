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
    /// An MXF OP1a container (SMPTE ST 377-1 / ST 378).
    Mxf,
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
pub const VIDEO_HEVC: u32 = 0x4356_4548; // 'HEVC'
pub const VIDEO_VP8: u32 = 0x3038_5056; // 'VP80'
pub const VIDEO_VP9: u32 = 0x3039_5056; // 'VP90'
pub const VIDEO_AV1: u32 = 0x3130_5641; // 'AV01'
pub const VIDEO_PRORES: u32 = 0x6E63_7061; // 'apcn'
pub const VIDEO_FFV1: u32 = 0x3156_4646; // 'FFV1'
pub const VIDEO_UNCOMPRESSED: u32 = 0x5956_5955; // 'UYVY'
pub const AUDIO_MP2: u32 = 0x0000_0050;
pub const AUDIO_MP3: u32 = 0x0000_0055;
pub const AUDIO_AAC: u32 = 0x0000_1610;
pub const AUDIO_AC3: u32 = 0x0000_0AC3;
pub const AUDIO_EAC3: u32 = 0x3343_4145; // 'EAC3'
pub const AUDIO_DTS: u32 = 0x2053_5444; // 'DTS '
pub const AUDIO_TRUEHD: u32 = 0x4448_5254; // 'TRHD'
pub const AUDIO_VORBIS: u32 = 0x4252_4F56; // 'VORB'
pub const AUDIO_OPUS: u32 = 0x5355_504F; // 'OPUS'
pub const AUDIO_FLAC: u32 = 0x4341_4C46; // 'FLAC'
pub const AUDIO_PCM: u32 = 0x4D43_504C; // 'LPCM'
pub const AUDIO_ALAC: u32 = 0x4341_4C41; // 'ALAC'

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
        VIDEO_VP8 => "vp8",
        VIDEO_VP9 => "vp9",
        VIDEO_AV1 => "av1",
        VIDEO_PRORES => "prores",
        VIDEO_FFV1 => "ffv1",
        VIDEO_UNCOMPRESSED => "rawvideo",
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
        AUDIO_MP2 => "mp2",
        AUDIO_MP3 => "mp3",
        AUDIO_AAC => "aac",
        AUDIO_AC3 => "ac3",
        AUDIO_EAC3 => "eac3",
        AUDIO_DTS => "dts",
        AUDIO_TRUEHD => "truehd",
        AUDIO_VORBIS => "vorbis",
        AUDIO_OPUS => "opus",
        AUDIO_FLAC => "flac",
        AUDIO_PCM => "pcm_bluray",
        AUDIO_ALAC => "alac",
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
    if bytes.len() >= 8
        && matches!(
            &bytes[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide" | b"pnot"
        )
    {
        let first_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if first_size == 1 || first_size >= 8 || (&bytes[4..8] == b"mdat" && first_size == 0) {
            return Ok(SourceKind::Mp4);
        }
    }
    if bytes.len() >= 4 && bytes[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return Ok(SourceKind::Matroska);
    }
    if super::mxf::is_mxf_bytes(&bytes) {
        return Ok(SourceKind::Mxf);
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
    if super::mxf::is_mxf_bytes(&window) {
        return Ok(SourceKind::Mxf);
    }
    if window.windows(4).any(|w| w == [0x00, 0x00, 0x01, 0xB3]) {
        return Ok(SourceKind::Mpeg2Elementary);
    }
    Err("Unsupported source format".into())
}

pub(super) fn probe_transport(path: &Path) -> R<(Info, u64)> {
    let (info, audio_count, _) = probe_transport_detail(path)?;
    Ok((info, audio_count))
}

/// Probes a bounded window of a transport stream (`.m2ts`/`.ts`) without
/// loading multi-gigabyte Blu-ray streams into RAM, returning `(Info, audio_tracks, subtitle_tracks)`.
pub(super) fn probe_transport_detail(path: &Path) -> R<(Info, u64, u64)> {
    use super::transport::{demux_prefix, Codec};
    let meta_len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    let probe_bytes = if meta_len <= 16 * 1024 * 1024 {
        std::fs::read(path).map_err(|e| e.to_string())?
    } else {
        head(path, 16 * 1024 * 1024)?
    };
    let tracks = demux_prefix(&probe_bytes)?;
    let is_video = |codec: Codec| matches!(codec, Codec::Video | Codec::H264 | Codec::Hevc | Codec::Vc1);
    let is_sub = |codec: Codec| matches!(codec, Codec::Pgs);
    let audio_count = tracks
        .iter()
        .filter(|t| !is_video(t.codec) && !is_sub(t.codec))
        .count();
    let sub_count = tracks.iter().filter(|t| is_sub(t.codec)).count();
    let audio = tracks
        .iter()
        .filter(|t| !is_video(t.codec) && !is_sub(t.codec))
        .min_by_key(|t| !t.language.eq_ignore_ascii_case(b"eng"));
    let audio_code = match audio.map(|track| track.codec) {
        Some(Codec::Ac3) => AUDIO_AC3,
        Some(Codec::Eac3) => AUDIO_EAC3,
        Some(Codec::Dts) => AUDIO_DTS,
        Some(Codec::TrueHd) => AUDIO_TRUEHD,
        Some(Codec::Lpcm) => AUDIO_PCM,
        Some(Codec::Aac) => AUDIO_AAC,
        Some(Codec::MpegAudio) => AUDIO_MP2,
        _ => 0,
    };
    let ticks = probe_transport_duration_ticks(path, &probe_bytes);
    if let Some(video) = tracks.iter().find(|track| track.codec == Codec::Video) {
        let sequence = super::mpeg2::find_sequence_header(&video.bytes)
            .ok_or("Transport stream has no MPEG-2 sequence header")?;
        let video_code = if super::legacy::has_sequence_extension(&video.bytes) {
            VIDEO_MPEG2
        } else {
            VIDEO_MPEG1
        };
        let info = Info {
            size: (sequence.width as u32, sequence.height as u32),
            fps: (sequence.frame_rate_num, sequence.frame_rate_den),
            ticks,
            video: video_code,
            audio: audio_code,
            ..Info::default()
        };
        Ok((info, audio_count as u64, sub_count as u64))
    } else if let Some(video) = tracks.iter().find(|track| track.codec == Codec::H264) {
        let (width, height) = probe_annexb_h264_size(&video.bytes).unwrap_or((1920, 1080));
        let info = Info {
            size: (width, height),
            fps: (24000, 1001),
            ticks,
            video: VIDEO_H264,
            audio: audio_code,
            ..Info::default()
        };
        Ok((info, audio_count as u64, sub_count as u64))
    } else if tracks.iter().any(|track| track.codec == Codec::Hevc) {
        let info = Info {
            size: (3840, 2160),
            fps: (24000, 1001),
            ticks,
            video: VIDEO_HEVC,
            audio: audio_code,
            ..Info::default()
        };
        Ok((info, audio_count as u64, sub_count as u64))
    } else if tracks.iter().any(|track| track.codec == Codec::Vc1) {
        let info = Info {
            size: (1920, 1080),
            fps: (24000, 1001),
            ticks,
            video: VIDEO_VC1,
            audio: audio_code,
            ..Info::default()
        };
        Ok((info, audio_count as u64, sub_count as u64))
    } else if audio_count > 0 {
        let info = Info {
            size: (0, 0),
            fps: (25, 1),
            ticks,
            video: 0,
            audio: audio_code,
            ..Info::default()
        };
        Ok((info, audio_count as u64, sub_count as u64))
    } else {
        Err("Transport stream has no media tracks".into())
    }
}

fn scan_ts_pts_range(buf: &[u8], pkt_size: usize, pkt_prefix: usize) -> Option<(u64, u64)> {
    let mut min_pts: Option<u64> = None;
    let mut max_pts: Option<u64> = None;
    for pkt in buf.chunks_exact(pkt_size) {
        let p = &pkt[pkt_prefix..pkt_prefix + 188];
        if p[0] != 0x47 || (p[1] & 0x40) == 0 {
            continue;
        }
        let ctrl = (p[3] >> 4) & 3;
        if (ctrl & 1) == 0 {
            continue;
        }
        let off = if (ctrl & 2) != 0 {
            5 + usize::from(p[4])
        } else {
            4
        };
        let Some(pes) = p.get(off..) else {
            continue;
        };
        if pes.len() >= 14 && pes[..3] == [0, 0, 1] && (pes[7] & 0x80) != 0 && pes[8] >= 5 {
            let pts = ((u64::from(pes[9] & 0x0E)) << 29)
                | (u64::from(pes[10]) << 22)
                | ((u64::from(pes[11] & 0xFE)) << 14)
                | (u64::from(pes[12]) << 7)
                | (u64::from(pes[13]) >> 1);
            min_pts = Some(min_pts.map_or(pts, |cur| cur.min(pts)));
            max_pts = Some(max_pts.map_or(pts, |cur| cur.max(pts)));
        }
    }
    min_pts.zip(max_pts)
}

fn probe_transport_duration_ticks(path: &Path, head_buf: &[u8]) -> u64 {
    let Some((pkt_size, pkt_prefix)) = super::transport::packet_layout(head_buf) else {
        return 0;
    };
    let Some((first_pts, head_max)) = scan_ts_pts_range(head_buf, pkt_size, pkt_prefix) else {
        return 0;
    };
    let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let last_pts = if file_len > head_buf.len() as u64 {
        use std::io::{Seek, SeekFrom};
        let tail_want = (file_len as usize).min(2 * 1024 * 1024);
        let tail_aligned = (tail_want / pkt_size) * pkt_size;
        let tail_start = ((file_len - tail_aligned as u64) / pkt_size as u64) * pkt_size as u64;
        if let Ok(mut f) = File::open(path) {
            if f.seek(SeekFrom::Start(tail_start)).is_ok() {
                let mut tbuf = vec![0u8; tail_aligned];
                if let Ok(n) = f.read(&mut tbuf) {
                    let n_aligned = (n / pkt_size) * pkt_size;
                    scan_ts_pts_range(&tbuf[..n_aligned], pkt_size, pkt_prefix)
                        .map(|(_, hi)| hi)
                        .unwrap_or(head_max)
                } else {
                    head_max
                }
            } else {
                head_max
            }
        } else {
            head_max
        }
    } else {
        head_max
    };
    let delta_90k = last_pts.saturating_sub(first_pts);
    // Convert 90 kHz ticks to 100-ns ticks (10,000,000 / 90,000 = 1000 / 9).
    (delta_90k * 1000) / 9
}

fn probe_annexb_h264_size(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut i = 0usize;
    while i + 4 < bytes.len() {
        let start_len = if bytes[i..].starts_with(&[0, 0, 0, 1]) {
            4
        } else if bytes[i..].starts_with(&[0, 0, 1]) {
            3
        } else {
            i += 1;
            continue;
        };
        let nal_start = i + start_len;
        let mut nal_end = bytes.len();
        let mut j = nal_start;
        while j + 3 < bytes.len() {
            if bytes[j..].starts_with(&[0, 0, 0, 1]) || bytes[j..].starts_with(&[0, 0, 1]) {
                nal_end = j;
                break;
            }
            j += 1;
        }
        let nal = &bytes[nal_start..nal_end];
        if !nal.is_empty() && (nal[0] & 0x1F) == 7 && nal.len() >= 4 {
            let mut avcc = vec![1, nal[1], nal[2], nal[3], 0xFF, 0xE1];
            avcc.extend_from_slice(&(nal.len() as u16).to_be_bytes());
            avcc.extend_from_slice(nal);
            avcc.push(0);
            if let Ok(dec) = super::h264::BaselineH264Decoder::from_avcc(&avcc) {
                return Some((dec.width() as u32, dec.height() as u32));
            }
        }
        i = nal_end;
    }
    None
}

/// Read what the pipeline needs to know about a source.
pub fn probe(path: &Path) -> R<Info> {
    match detect(path)? {
        SourceKind::Mp4 => probe_mp4(path),
        SourceKind::Matroska => super::containers::probe_matroska(path),
        SourceKind::Mxf => probe_mxf(path),
        SourceKind::Avi => super::containers::probe_avi(path),
        SourceKind::Asf => super::containers::probe_asf(path),
        SourceKind::ProgramStream => probe_program_stream(path),
        SourceKind::TransportStream => probe_transport(path).map(|(info, _)| info),
        SourceKind::Mpeg2Elementary => probe_mpeg2_elementary(path),
        SourceKind::Ac3Elementary => probe_ac3_elementary(path),
        SourceKind::Legacy(kind) => match kind {
            super::legacy::Legacy::Bink1 | super::legacy::Legacy::Bink2 => {
                super::legacy::probe_bink(path)
            }
            super::legacy::Legacy::Smacker => super::legacy::probe_smacker(path),
            super::legacy::Legacy::Flv => super::legacy::probe_flv(path),
            super::legacy::Legacy::Dv => super::legacy::probe_dv(path),
        },
    }
}

/// Read the track tables of an MXF OP1a source.
fn probe_mxf(path: &Path) -> R<Info> {
    let reader = super::mxf::MxfReader::open(path)?;
    let meta = reader.metadata();
    let (width, height, par, video_code) = if let Some(v) = &meta.video {
        let code = match v.codec {
            Some(super::mxf::MxfVideoCodec::H264 | super::mxf::MxfVideoCodec::AvcIntra) => VIDEO_H264,
            Some(super::mxf::MxfVideoCodec::Mpeg2) => VIDEO_MPEG2,
            Some(
                super::mxf::MxfVideoCodec::ProResProxy
                | super::mxf::MxfVideoCodec::ProResLt
                | super::mxf::MxfVideoCodec::ProRes422
                | super::mxf::MxfVideoCodec::ProRes422Hq,
            ) => VIDEO_PRORES,
            Some(super::mxf::MxfVideoCodec::Hevc) => VIDEO_HEVC,
            Some(super::mxf::MxfVideoCodec::Ffv1) => VIDEO_FFV1,
            Some(super::mxf::MxfVideoCodec::Dv) => VIDEO_DV,
            Some(super::mxf::MxfVideoCodec::UncompressedYuv422) => VIDEO_UNCOMPRESSED,
            None => 0,
        };
        (v.width, v.height, (1, 1), code)
    } else {
        (0, 0, (1, 1), 0)
    };
    let audio_code = meta
        .audio_tracks
        .first()
        .map(|a| match a.codec {
            super::mxf::MxfAudioCodec::Ac3 => AUDIO_AC3,
            super::mxf::MxfAudioCodec::Aac => AUDIO_AAC,
            super::mxf::MxfAudioCodec::Mp2 => AUDIO_MP2,
            super::mxf::MxfAudioCodec::Flac => AUDIO_FLAC,
            _ => AUDIO_PCM,
        })
        .unwrap_or(0);
    let fps = reader.edit_rate().to_u32_pair();
    let ticks = (reader.duration_seconds() * 10_000_000.0).round() as u64;
    Ok(Info {
        size: (width, height),
        par,
        fps,
        ticks,
        video: video_code,
        audio: audio_code,
    })
}

/// Read the track tables of an MP4 source.
fn probe_mp4(path: &Path) -> R<Info> {
    let tracks = super::mp4::read_tracks(path)?;
    let video = tracks.iter().find(|t| t.is_video());
    let audio = tracks.iter().find(|t| t.is_audio());
    let (width, height) = video
        .map(|t| (t.width, t.height))
        .unwrap_or((0, 0));
    let fps = video
        .map(|t| {
            if t.sample_delta == 0 || t.timescale == 0 {
                (25u32, 1u32)
            } else {
                let mut a = t.timescale;
                let mut b = t.sample_delta;
                while b != 0 {
                    let rest = a % b;
                    a = b;
                    b = rest;
                }
                (t.timescale / a, t.sample_delta / a)
            }
        })
        .unwrap_or((25, 1));
    let ticks = if let Some(t) = video {
        let seconds = if t.duration_ticks > 0 && t.timescale > 0 {
            t.duration_ticks as f64 / f64::from(t.timescale)
        } else {
            let frames = t.sizes.len() as u64;
            frames as f64 * f64::from(t.sample_delta.max(1)) / f64::from(t.timescale.max(1))
        };
        (seconds * 10_000_000.0) as u64
    } else if let Some(t) = audio {
        let seconds = if t.duration_ticks > 0 && t.timescale > 0 {
            t.duration_ticks as f64 / f64::from(t.timescale)
        } else {
            let frames = t.sizes.len() as u64;
            frames as f64 * f64::from(t.sample_delta.max(1)) / f64::from(t.timescale.max(1))
        };
        (seconds * 10_000_000.0) as u64
    } else {
        0
    };
    Ok(Info {
        size: (width, height),
        par: (1, 1),
        fps,
        ticks,
        video: video
            .map(|t| match t.codec.as_str() {
                "hvc1" | "hev1" => VIDEO_HEVC,
                "avc1" | "avc3" => VIDEO_H264,
                "mp4v" => VIDEO_MPEG4,
                _ => 0,
            })
            .unwrap_or(0),
        audio: audio
            .map(|t| {
                if t.is_ac3 {
                    AUDIO_AC3
                } else if t.codec == ".mp2" {
                    AUDIO_MP2
                } else if t.codec == "mp4a" {
                    AUDIO_AAC
                } else if t.codec == ".mp3" {
                    AUDIO_MP3
                } else if t.codec == "alac" {
                    AUDIO_ALAC
                } else if matches!(
                    t.codec.as_str(),
                    "lpcm" | "sowt" | "twos" | "fl32" | "in24" | "in32"
                ) {
                    AUDIO_PCM
                } else {
                    AUDIO_AAC
                }
            })
            .unwrap_or(0),
    })
}

/// Read the geometry and frame rate of a program stream.
fn probe_program_stream(path: &Path) -> R<Info> {
    let info = super::ps::PsDemuxer::probe(path)?;
    if !info.has_video && !info.has_ac3 && !info.has_mp2 {
        return Err("The program stream has no video".into());
    }
    let fps = if info.fps.0 == 0 {
        (25u32, 1u32)
    } else {
        info.fps
    };
    let ticks = super::ps::duration_ticks(path)?;
    let audio = if info.has_ac3 {
        AUDIO_AC3
    } else if info.has_mp2 {
        AUDIO_MP2
    } else {
        0
    };
    Ok(Info {
        size: if info.has_video {
            (info.width, info.height)
        } else {
            (0, 0)
        },
        par: (1, 1),
        fps,
        ticks,
        video: if info.has_video { VIDEO_MPEG2 } else { 0 },
        audio,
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
