//! Owned intake of local media files, folders and tape captures.
//!
//! The intake queue reads what a container's own headers state. It starts no
//! external program, decodes no picture and writes nothing to the source
//! tree, so a folder of tapes can be surveyed on a machine that has no
//! media tooling at all.
//!
//! The legacy formats the product has always accepted are still accepted
//! here: the MPEG program stream and its video object form, the transport
//! stream, the AVI container, the ASF container, the Flash container, the
//! Ogg container, the Matroska container, the base media container, the
//! elementary video and audio streams, and the digital tape format.
//!
//! A survey states what the container proves and names what still needs a
//! decoded picture to confirm. Artifacts that live in the picture - dropouts,
//! head noise, tape hiss - are never claimed at intake; they are confirmed
//! during restoration.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

/// The result the intake reports with.
pub type R<T> = Result<T, String>;

/// Bytes read from the head of a file for container survey.
const HEAD: usize = 8 * 1024 * 1024;
/// Bytes hashed at each end of a file for its content fingerprint.
const FINGERPRINT_WINDOW: usize = 1024 * 1024;

/// The container a file is stored in.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Container {
    /// Base media container: the moving picture, the audio and the metadata
    /// boxes of the ISO base media family.
    IsoBaseMedia,
    /// The QuickTime form of the base media container.
    QuickTime,
    /// Matroska family, including the web media subset.
    Matroska,
    /// Audio video interleaved container.
    Avi,
    /// MPEG program stream, including the video object form.
    ProgramStream,
    /// MPEG transport stream.
    TransportStream,
    /// Advanced systems format container.
    Asf,
    /// Flash media container.
    Flv,
    /// Ogg container.
    Ogg,
    /// Resource interchange file format: the wave form audio file.
    RiffWave,
    /// The free lossless audio codec's own stream.
    Flac,
    /// A raw elementary video or audio stream.
    Elementary,
    /// Not a container this survey recognizes.
    #[default]
    Unknown,
}

impl Container {
    pub fn name(self) -> &'static str {
        match self {
            Self::IsoBaseMedia => "iso-base-media",
            Self::QuickTime => "quicktime",
            Self::Matroska => "matroska",
            Self::Avi => "avi",
            Self::ProgramStream => "program-stream",
            Self::TransportStream => "transport-stream",
            Self::Asf => "asf",
            Self::Flv => "flv",
            Self::Ogg => "ogg",
            Self::RiffWave => "riff-wave",
            Self::Flac => "flac",
            Self::Elementary => "elementary",
            Self::Unknown => "unknown",
        }
    }
}

/// The video coding of a file.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum VideoCodec {
    Mpeg1,
    Mpeg2,
    Mpeg4Asp,
    H263,
    H264,
    Hevc,
    Vp8,
    Vp9,
    Av1,
    Mjpeg,
    Dv,
    Wmv,
    Vc1,
    Theora,
    #[default]
    Unknown,
}

impl VideoCodec {
    pub fn name(self) -> &'static str {
        match self {
            Self::Mpeg1 => "mpeg-1",
            Self::Mpeg2 => "mpeg-2",
            Self::Mpeg4Asp => "mpeg-4-asp",
            Self::H263 => "h263",
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Vp8 => "vp8",
            Self::Vp9 => "vp9",
            Self::Av1 => "av1",
            Self::Mjpeg => "mjpeg",
            Self::Dv => "dv",
            Self::Wmv => "wmv",
            Self::Vc1 => "vc1",
            Self::Theora => "theora",
            Self::Unknown => "unknown",
        }
    }

    fn from_label(label: &str) -> Self {
        match label {
            "V_MPEG4/ISO/AVC" | "avc1" | "avc3" | "H264" | "h264" | "AVC1" => Self::H264,
            "V_MPEGH/ISO/HEVC" | "hvc1" | "hev1" | "HVC1" => Self::Hevc,
            "V_VP8" | "vp08" => Self::Vp8,
            "V_VP9" | "vp09" => Self::Vp9,
            "V_AV1" | "av01" => Self::Av1,
            "V_MPEG4/ISO/ASP" | "V_MPEG4/ISO/SP" | "V_MPEG4/ISO/AP" | "mp4v" | "MP4V"
            | "MP43" | "MP42" | "DIVX" | "XVID" => Self::Mpeg4Asp,
            "V_MPEG2" | "mpg2" | "MPG2" => Self::Mpeg2,
            "V_MPEG1" | "mpg1" | "MPG1" => Self::Mpeg1,
            "V_MJPEG" | "MJPG" | "mjpg" => Self::Mjpeg,
            "V_DV" | "dvhd" | "DVS " | "DVSD" => Self::Dv,
            "V_WMV1" | "V_WMV2" | "V_WMV3" | "WMV2" | "WMV3" => Self::Wmv,
            "V_VC1" | "VC-1" | "WVC1" => Self::Vc1,
            "V_THEORA" => Self::Theora,
            "FLV1" | "Sorenson" => Self::H263,
            _ => Self::Unknown,
        }
    }
}

/// The audio coding of a file.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AudioCodec {
    Mp2,
    Mp3,
    Aac,
    Ac3,
    Eac3,
    Vorbis,
    Opus,
    Pcm,
    Dts,
    Flac,
    Alac,
    Wma,
    #[default]
    Unknown,
}

impl AudioCodec {
    pub fn name(self) -> &'static str {
        match self {
            Self::Mp2 => "mp2",
            Self::Mp3 => "mp3",
            Self::Aac => "aac",
            Self::Ac3 => "ac3",
            Self::Eac3 => "eac3",
            Self::Vorbis => "vorbis",
            Self::Opus => "opus",
            Self::Pcm => "pcm",
            Self::Dts => "dts",
            Self::Flac => "flac",
            Self::Alac => "alac",
            Self::Wma => "wma",
            Self::Unknown => "unknown",
        }
    }

    fn from_label(label: &str) -> Self {
        match label {
            "A_AAC" | "mp4a" | "MP4A" | "AAC " => Self::Aac,
            "A_VORBIS" | "vorbis" => Self::Vorbis,
            "A_OPUS" | "Opus" => Self::Opus,
            "A_AC3" | "ac-3" => Self::Ac3,
            "A_EAC3" | "ec-3" => Self::Eac3,
            "A_MPEG/L3" | "mp3 " | "MP3 " => Self::Mp3,
            "A_MPEG/L2" | "mp2 " | "MP2 " => Self::Mp2,
            "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "sowt" | "twos" | "lpcm" => Self::Pcm,
            "A_DTS" => Self::Dts,
            "A_FLAC" | "fLaC" => Self::Flac,
            "alac" | "ALAC" => Self::Alac,
            "A_WMA" | "WMA2" => Self::Wma,
            _ => Self::Unknown,
        }
    }
}

/// The picture track of a file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoTrack {
    pub codec: VideoCodec,
    pub width: u32,
    pub height: u32,
    /// Picture cadence as a fraction.
    pub fps: Option<(u32, u32)>,
    /// True when the picture is built from fields rather than frames.
    pub interlaced: Option<bool>,
}

/// The sound track of a file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioTrack {
    pub codec: AudioCodec,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
}

/// What the container states about a file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MediaInfo {
    pub container: Container,
    pub video: Option<VideoTrack>,
    pub audio: Option<AudioTrack>,
    pub duration_ms: Option<u64>,
    pub size_bytes: u64,
}

impl MediaInfo {
    /// The frame rate as a plain number.
    pub fn fps(&self) -> Option<f64> {
        let (n, d) = self.video.as_ref()?.fps?;
        if d == 0 {
            return None;
        }
        Some(f64::from(n) / f64::from(d))
    }

    /// The picture as a display rectangle.
    pub fn display_size(&self) -> Option<(u32, u32)> {
        let track = self.video.as_ref()?;
        if track.width == 0 || track.height == 0 {
            return None;
        }
        Some((track.width, track.height))
    }
}

/// File extensions the survey accepts, including the legacy ones.
pub const EXTENSIONS: [&str; 39] = [
    "mkv", "mp4", "m4v", "mov", "qt", "avi", "mpg", "mpeg", "mpe", "m2v", "mpv", "vob", "ts",
    "m2ts", "mts", "asf", "wmv", "flv", "f4v", "ogv", "ogg", "webm", "rm", "rmvb", "3gp", "3g2",
    "divx", "xvid", "dv", "h264", "264", "h265", "265", "aac", "wav", "flac", "mp3", "alac",
    "m4a",
];

fn extension(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

/// Whether the survey accepts this file name.
pub fn accepts(path: &Path) -> bool {
    EXTENSIONS.contains(&extension(path).as_str())
}

fn be16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*b.get(at)?, *b.get(at + 1)?]))
}

fn be24(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes([
        0,
        *b.get(at)?,
        *b.get(at + 1)?,
        *b.get(at + 2)?,
    ]))
}

fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes([
        *b.get(at)?,
        *b.get(at + 1)?,
        *b.get(at + 2)?,
        *b.get(at + 3)?,
    ]))
}

/// A little-endian sixteen bit value, as the resource interchange file
/// format writes its numbers.
fn le16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*b.get(at)?, *b.get(at + 1)?]))
}

/// A little-endian thirty-two bit value, as the resource interchange file
/// format writes its numbers.
fn le32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes([
        *b.get(at)?,
        *b.get(at + 1)?,
        *b.get(at + 2)?,
        *b.get(at + 3)?,
    ]))
}

fn le64(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes([
        *b.get(at)?,
        *b.get(at + 1)?,
        *b.get(at + 2)?,
        *b.get(at + 3)?,
        *b.get(at + 4)?,
        *b.get(at + 5)?,
        *b.get(at + 6)?,
        *b.get(at + 7)?,
    ]))
}

fn be64(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes([
        *b.get(at)?,
        *b.get(at + 1)?,
        *b.get(at + 2)?,
        *b.get(at + 3)?,
        *b.get(at + 4)?,
        *b.get(at + 5)?,
        *b.get(at + 6)?,
        *b.get(at + 7)?,
    ]))
}

/// Recognize a container from the head of a file.
pub fn detect_container(head: &[u8]) -> Container {
    if head.len() >= 8
        && matches!(
            &head[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide" | b"pnot"
        )
    {
        let first_size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        if first_size == 1 || first_size >= 8 || (&head[4..8] == b"mdat" && first_size == 0) {
            return match iso_brand(head).as_deref() {
                Some("qt  ") | Some("qt") => Container::QuickTime,
                _ => Container::IsoBaseMedia,
            };
        }
    }
    if head.len() >= 4 && head[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return Container::Matroska;
    }
    if head.len() >= 12 && &head[..4] == b"RIFF" {
        return match &head[8..12] {
            b"AVI " => Container::Avi,
            b"WAVE" => Container::RiffWave,
            _ => Container::Unknown,
        };
    }
    if head.len() >= 4 && &head[..4] == b"fLaC" {
        return Container::Flac;
    }
    if head.len() >= 4 && head[..4] == [0x00, 0x00, 0x01, 0xBA] {
        return Container::ProgramStream;
    }
    if head.len() > 4 + 2 * 192
        && head[4] == 0x47
        && head[4 + 192] == 0x47
        && head[4 + 384] == 0x47
    {
        return Container::TransportStream;
    }
    if head.len() >= 376 && head[0] == 0x47 && head[188] == 0x47 {
        return Container::TransportStream;
    }
    if head.len() >= 16
        && head[..16]
            == [
                0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00,
                0x62, 0xCE, 0x6C,
            ]
    {
        return Container::Asf;
    }
    if head.len() >= 4 && &head[..3] == b"FLV" {
        return Container::Flv;
    }
    if head.len() >= 4 && &head[..4] == b"OggS" {
        return Container::Ogg;
    }
    if head.len() >= 4 && &head[..4] == [0x00, 0x00, 0x01, 0xB3] {
        return Container::Elementary;
    }
    Container::Unknown
}

/// The brand a base media file's type box states.
///
/// The type box is the first box of the file that names the brand; a file
/// whose first box is the movie box carries no brand at all.
fn iso_brand(head: &[u8]) -> Option<String> {
    let mut at = 0usize;
    while at + 8 <= head.len() {
        let kind = &head[at + 4..at + 8];
        if kind == b"ftyp" {
            let brand = head.get(at + 8..at + 12)?;
            return Some(String::from_utf8_lossy(brand).trim_end().to_owned());
        }
        if kind == b"moov" || kind == b"mdat" {
            return None;
        }
        let size = be32(head, at).unwrap_or(0) as usize;
        if size < 8 {
            return None;
        }
        at += size;
    }
    None
}

/// Read the head of a file.
fn read_head(path: &Path, limit: usize) -> R<Vec<u8>> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
    let mut buffer = vec![0u8; limit];
    let mut filled = 0;
    while filled < limit {
        match file.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(format!("Cannot read the file: {e}")),
        }
    }
    buffer.truncate(filled);
    Ok(buffer)
}

/// Survey a file and report what its container states.
pub fn probe(path: &Path) -> R<MediaInfo> {
    let size = fs::metadata(path)
        .map_err(|e| format!("Cannot read the file: {e}"))?
        .len();
    let head = read_head(path, HEAD)?;
    let mut info = match detect_container(&head) {
        container @ (Container::IsoBaseMedia | Container::QuickTime) => {
            let mut found = probe_iso(path, size);
            found.container = container;
            found
        }
        Container::Matroska => probe_matroska(&head),
        Container::Avi => probe_avi(&head),
        Container::ProgramStream => probe_program_stream(&head),
        Container::TransportStream => probe_transport_stream(&head),
        Container::Asf => probe_asf(&head),
        Container::Flv => probe_flv(&head),
        Container::Ogg => probe_ogg(&head),
        Container::RiffWave => probe_riff_wave(&head),
        Container::Flac => probe_flac(&head),
        Container::Elementary => probe_elementary(path, &head, size),
        Container::Unknown => {
            let mut found = probe_elementary(path, &head, size);
            if found.video.is_none() && found.audio.is_none() {
                found.container = Container::Unknown;
            }
            found
        }
    };
    info.size_bytes = size;
    Ok(info)
}

/// A box of the base media container.
struct BoxNode {
    kind: String,
    offset: u64,
    length: u64,
    children: Vec<BoxNode>,
}

fn read_box_tree(file: &mut File, start: u64, end: u64, depth: usize) -> R<Vec<BoxNode>> {
    let mut nodes = Vec::new();
    if depth > 8 {
        return Ok(nodes);
    }
    let mut position = start;
    while position + 8 <= end {
        file.seek(SeekFrom::Start(position)).map_err(|e| e.to_string())?;
        let mut header = [0u8; 16];
        let read = read_up_to(file, &mut header)?;
        if read < 8 {
            break;
        }
        let size = be32(&header, 0).unwrap_or(0) as u64;
        let kind = String::from_utf8_lossy(&header[4..8]).trim_end().to_owned();
        let (mut size, mut header_len) = (size, 8u64);
        if size == 1 {
            size = be64(&header, 8).unwrap_or(0);
            header_len = 16;
        } else if size == 0 {
            size = end - position;
        }
        if size < header_len || position + size > end {
            break;
        }
        let payload = position + header_len;
        let mut node = BoxNode {
            kind,
            offset: payload,
            length: size - header_len,
            children: Vec::new(),
        };
        if matches!(
            node.kind.as_str(),
            "moov" | "trak" | "mdia" | "minf" | "stbl" | "edts" | "udta"
        ) {
            node.children = read_box_tree(file, payload, payload + node.length, depth + 1)?;
        }
        nodes.push(node);
        position += size;
    }
    Ok(nodes)
}

fn read_up_to(file: &mut File, buffer: &mut [u8]) -> R<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match file.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(filled)
}

fn find_box<'a>(nodes: &'a [BoxNode], kind: &str) -> Option<&'a BoxNode> {
    nodes.iter().find(|n| n.kind == kind)
}

fn find_box_path<'a>(nodes: &'a [BoxNode], path: &[&str]) -> Option<&'a BoxNode> {
    let (first, rest) = path.split_first()?;
    let node = find_box(nodes, first)?;
    if rest.is_empty() {
        return Some(node);
    }
    find_box_path(&node.children, rest)
}

fn payload(file: &mut File, node: &BoxNode) -> R<Vec<u8>> {
    file.seek(SeekFrom::Start(node.offset)).map_err(|e| e.to_string())?;
    let mut buffer = vec![0u8; node.length.min(16 * 1024 * 1024) as usize];
    let read = read_up_to(file, &mut buffer)?;
    buffer.truncate(read);
    Ok(buffer)
}

fn probe_iso(path: &Path, size: u64) -> MediaInfo {
    let mut info = MediaInfo {
        size_bytes: size,
        ..MediaInfo::default()
    };
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(_) => return info,
    };
    let boxes = match read_box_tree(&mut file, 0, size, 0) {
        Ok(boxes) => boxes,
        Err(_) => return info,
    };
    let moov = match find_box(&boxes, "moov") {
        Some(moov) => moov,
        None => return info,
    };
    info.container = Container::IsoBaseMedia;
    if let Some(mvhd) = find_box(&moov.children, "mvhd") {
        if let Ok(data) = payload(&mut file, mvhd) {
            let version = data.first().copied().unwrap_or(0);
            let (timescale, duration) = if version == 1 {
                (be32(&data, 20), be64(&data, 24))
            } else {
                (be32(&data, 12), be32(&data, 16).map(u64::from))
            };
            if let (Some(scale), Some(total)) = (timescale, duration) {
                if scale > 0 {
                    info.duration_ms = Some(total * 1000 / u64::from(scale));
                }
            }
        }
    }
    for track in moov.children.iter().filter(|n| n.kind == "trak") {
        let handler = find_box_path(&track.children, &["mdia", "hdlr"])
            .and_then(|node| payload(&mut file, node).ok())
            .and_then(|data| {
                if data.len() >= 12 {
                    Some(String::from_utf8_lossy(&data[8..12]).trim_end().to_owned())
                } else {
                    None
                }
            })
            .unwrap_or_default();
        let format = find_box_path(&track.children, &["mdia", "minf", "stbl", "stsd"])
            .and_then(|node| payload(&mut file, node).ok())
            .and_then(|data| {
                if data.len() >= 16 {
                    Some(String::from_utf8_lossy(&data[12..16]).trim_end().to_owned())
                } else {
                    None
                }
            })
            .unwrap_or_default();
        let mdhd = find_box_path(&track.children, &["mdia", "mdhd"])
            .and_then(|node| payload(&mut file, node).ok());
        let (timescale, media_duration) = mdhd
            .as_ref()
            .and_then(|data| {
                let version = data.first().copied().unwrap_or(0);
                if version == 1 {
                    Some((be32(data, 20)?, be64(data, 24)?))
                } else {
                    Some((be32(data, 12)?, u64::from(be32(data, 16)?)))
                }
            })
            .unwrap_or((0, 0));
        if handler == "vide" {
            let mut video = VideoTrack {
                codec: VideoCodec::from_label(&format),
                ..VideoTrack::default()
            };
            if let Some(tkhd) = find_box_path(&track.children, &["tkhd"]) {
                if let Ok(data) = payload(&mut file, tkhd) {
                    let version = data.first().copied().unwrap_or(0);
                    // The picture size sits after the layer, group, volume
                    // and matrix fields, which start at a different offset
                    // in each version of the box.
                    let tail = if version == 1 { 36 } else { 24 };
                    if data.len() >= tail + 60 {
                        video.width = be32(&data, tail + 52).unwrap_or(0) >> 16;
                        video.height = be32(&data, tail + 56).unwrap_or(0) >> 16;
                    }
                }
            }
            video.fps = frame_rate(&mut file, &track.children, timescale);
            if info.duration_ms.is_none() && timescale > 0 && media_duration > 0 {
                info.duration_ms = Some(media_duration * 1000 / u64::from(timescale));
            }
            if info.video.is_none() {
                info.video = Some(video);
            }
        } else if handler == "soun" && info.audio.is_none() {
            let mut audio = AudioTrack {
                codec: AudioCodec::from_label(&format),
                ..AudioTrack::default()
            };
            if let Some(entry) = find_box_path(&track.children, &["mdia", "minf", "stbl", "stsd"]) {
                if let Ok(data) = payload(&mut file, entry) {
                    // The sound sample entry follows the full box header
                    // and the entry count: its type is at twelve, the
                    // channel count at thirty-two and the fixed point
                    // sample rate at forty.
                    if data.len() >= 44 {
                        let channels = be16(&data, 32).unwrap_or(0);
                        if channels > 0 {
                            audio.channels = Some(u32::from(channels));
                        }
                        let rate = be32(&data, 40).unwrap_or(0) >> 16;
                        if rate > 0 {
                            audio.sample_rate = Some(rate);
                        }
                    }
                }
            }
            info.audio = Some(audio);
        }
    }
    info
}

fn frame_rate(file: &mut File, track: &[BoxNode], timescale: u32) -> Option<(u32, u32)> {
    let stts = find_box_path(track, &["mdia", "minf", "stbl", "stts"])?;
    let data = payload(file, stts).ok()?;
    let count = be32(&data, 4)? as usize;
    let mut samples: u64 = 0;
    let mut total: u64 = 0;
    for index in 0..count {
        let at = 8 + index * 8;
        let sample_count = be32(&data, at)? as u64;
        let delta = be32(&data, at + 4)? as u64;
        samples += sample_count;
        total += sample_count * delta;
    }
    if samples == 0 || total == 0 || timescale == 0 {
        return None;
    }
    let numerator = samples * u64::from(timescale);
    let denominator = total;
    let factor = greatest_common_divisor(numerator, denominator);
    let top = numerator / factor;
    let bottom = denominator / factor;
    if top > u64::from(u32::MAX) {
        return None;
    }
    Some((top as u32, bottom as u32))
}

fn greatest_common_divisor(a: u64, b: u64) -> u64 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    if a == 0 {
        1
    } else {
        a
    }
}

fn ebml_id(data: &[u8], at: usize) -> Option<(u64, usize)> {
    let first = *data.get(at)?;
    let length = if first & 0x80 != 0 {
        1
    } else if first & 0x40 != 0 {
        2
    } else if first & 0x20 != 0 {
        3
    } else if first & 0x10 != 0 {
        4
    } else {
        return None;
    };
    if at + length > data.len() {
        return None;
    }
    let mut id = 0u64;
    for byte in &data[at..at + length] {
        id = (id << 8) | u64::from(*byte);
    }
    Some((id, length))
}

fn ebml_size(data: &[u8], at: usize) -> Option<(Option<u64>, usize)> {
    let first = *data.get(at)?;
    if first == 0 {
        return None;
    }
    let length = first.leading_zeros() as usize + 1;
    if length > 8 || at + length > data.len() {
        return None;
    }
    let mask = if length == 8 { 0u8 } else { 0xFFu8 >> length };
    let mut value = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for byte in &data[at + 1..at + length] {
        value = (value << 8) | u64::from(*byte);
        if *byte != 0xFF {
            all_ones = false;
        }
    }
    Some((if all_ones { None } else { Some(value) }, length))
}

fn ebml_children(data: &[u8], start: usize, end: usize) -> Vec<(u64, usize, usize)> {
    let mut out = Vec::new();
    let mut at = start;
    while at < end {
        let (id, id_len) = match ebml_id(data, at) {
            Some(value) => value,
            None => break,
        };
        let (size, size_len) = match ebml_size(data, at + id_len) {
            Some(value) => value,
            None => break,
        };
        let payload = at + id_len + size_len;
        if payload > end {
            break;
        }
        let stop = match size {
            Some(bytes) => payload
                .saturating_add(usize::try_from(bytes).unwrap_or(usize::MAX))
                .min(end),
            None => end,
        };
        out.push((id, payload, stop));
        if stop <= at {
            break;
        }
        at = stop;
    }
    out
}

fn ebml_uint(data: &[u8], start: usize, end: usize) -> Option<u64> {
    if start >= end {
        return None;
    }
    let mut value = 0u64;
    for byte in &data[start..end] {
        value = (value << 8) | u64::from(*byte);
    }
    Some(value)
}

fn ebml_float(data: &[u8], start: usize, end: usize) -> Option<f64> {
    let length = end - start;
    match length {
        4 => Some(f64::from(f32::from_be_bytes([
            *data.get(start)?,
            *data.get(start + 1)?,
            *data.get(start + 2)?,
            *data.get(start + 3)?,
        ]))),
        8 => Some(f64::from_be_bytes([
            *data.get(start)?,
            *data.get(start + 1)?,
            *data.get(start + 2)?,
            *data.get(start + 3)?,
            *data.get(start + 4)?,
            *data.get(start + 5)?,
            *data.get(start + 6)?,
            *data.get(start + 7)?,
        ])),
        _ => None,
    }
}

fn ebml_string(data: &[u8], start: usize, end: usize) -> String {
    String::from_utf8_lossy(&data[start..end])
        .trim_end_matches('\0')
        .to_owned()
}

fn probe_matroska(head: &[u8]) -> MediaInfo {
    let mut info = MediaInfo {
        container: Container::Matroska,
        ..MediaInfo::default()
    };
    let limit = head.len();
    let root = ebml_children(head, 0, limit);
    let mut segment: Option<(usize, usize)> = None;
    for (id, start, end) in &root {
        if *id == 0x1853_8067 {
            segment = Some((*start, *end));
        }
    }
    let Some((start, end)) = segment else {
        return info;
    };
    let children = ebml_children(head, start, end);
    let mut scale: u64 = 1_000_000;
    let mut duration: Option<f64> = None;
    let mut video: Option<VideoTrack> = None;
    let mut audio: Option<AudioTrack> = None;
    for (id, from, to) in children {
        match id {
            0x1549_A966 => {
                for (field, a, b) in ebml_children(head, from, to) {
                    match field {
                        0x2AD7_B1 => scale = ebml_uint(head, a, b).unwrap_or(1_000_000),
                        0x4489 => duration = ebml_float(head, a, b),
                        _ => {}
                    }
                }
            }
            0x1654_AE6B => {
                for (entry, a, b) in ebml_children(head, from, to) {
                    if entry != 0xAE {
                        continue;
                    }
                    let mut track_type = 0u64;
                    let mut codec = String::new();
                    let mut track = VideoTrack::default();
                    let mut sound = AudioTrack::default();
                    for (field, c, d) in ebml_children(head, a, b) {
                        match field {
                            0x83 => track_type = ebml_uint(head, c, d).unwrap_or(0),
                            0x86 => codec = ebml_string(head, c, d),
                            0x23E3_83 => {
                                let nanos = ebml_uint(head, c, d).unwrap_or(0);
                                if nanos > 0 {
                                    track.fps = Some((1_000_000_000, nanos as u32));
                                }
                            }
                            0xE0 => {
                                for (item, e, f) in ebml_children(head, c, d) {
                                    match item {
                                        0xB0 => {
                                            track.width = ebml_uint(head, e, f).unwrap_or(0) as u32
                                        }
                                        0xBA => {
                                            track.height = ebml_uint(head, e, f).unwrap_or(0) as u32
                                        }
                                        0x23E3_83 => {
                                            let nanos = ebml_uint(head, e, f).unwrap_or(0);
                                            if nanos > 0 {
                                                track.fps = Some((1_000_000_000, nanos as u32));
                                            }
                                        }
                                        0x9A => {
                                            let flag = ebml_uint(head, e, f).unwrap_or(0);
                                            if flag == 1 {
                                                track.interlaced = Some(true);
                                            } else if flag == 2 {
                                                track.interlaced = Some(false);
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            0xE1 => {
                                for (item, e, f) in ebml_children(head, c, d) {
                                    match item {
                                        0xB5 => {
                                            sound.sample_rate =
                                                ebml_float(head, e, f).map(|v| v as u32)
                                        }
                                        0x9F => {
                                            sound.channels =
                                                Some(ebml_uint(head, e, f).unwrap_or(0) as u32)
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    if track_type == 1 {
                        track.codec = VideoCodec::from_label(&codec);
                        if video.is_none() {
                            video = Some(track);
                        }
                    } else if track_type == 2 {
                        sound.codec = AudioCodec::from_label(&codec);
                        if audio.is_none() {
                            audio = Some(sound);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(ticks) = duration {
        if ticks.is_finite() && ticks > 0.0 {
            info.duration_ms = Some(((ticks * scale as f64) / 1_000_000.0).round() as u64);
        }
    }
    info.video = video;
    info.audio = audio;
    info
}

fn riff_chunks(data: &[u8], start: usize, end: usize) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut at = start;
    while at + 8 <= end {
        let kind = String::from_utf8_lossy(&data[at..at + 4]).trim_end().to_owned();
        let size = be32(data, at + 4).unwrap_or(0) as usize;
        let body = at + 8;
        if body > end {
            break;
        }
        let stop = (body + size).min(end);
        out.push((kind, body, stop));
        at = body + size + (size & 1);
    }
    out
}

fn probe_avi(head: &[u8]) -> MediaInfo {
    let mut info = MediaInfo {
        container: Container::Avi,
        ..MediaInfo::default()
    };
    let limit = head.len();
    let mut video = VideoTrack::default();
    let mut audio = AudioTrack::default();
    let mut microseconds = 0u32;
    let mut total_frames = 0u32;
    for (kind, start, end) in riff_chunks(head, 12, limit) {
        if kind != "LIST" {
            continue;
        }
        let list_type = String::from_utf8_lossy(&head[start..(start + 4).min(end)])
            .trim_end()
            .to_owned();
        if list_type != "hdrl" {
            continue;
        }
        for (item, a, b) in riff_chunks(head, start + 4, end) {
            match item.as_str() {
                "avih" => {
                    microseconds = be32(head, a).unwrap_or(0);
                    total_frames = be32(head, a + 16).unwrap_or(0);
                    video.width = be32(head, a + 32).unwrap_or(0);
                    video.height = be32(head, a + 36).unwrap_or(0);
                }
                "LIST" => {
                    let stream_type = String::from_utf8_lossy(&head[a..(a + 4).min(b)])
                        .trim_end()
                        .to_owned();
                    if stream_type != "strl" {
                        continue;
                    }
                    for (part, c, d) in riff_chunks(head, a + 4, b) {
                        match part.as_str() {
                            "strh" => {
                                let handler =
                                    String::from_utf8_lossy(&head[c..(c + 4).min(d)]).to_owned();
                                let scale = be32(head, c + 20).unwrap_or(1).max(1);
                                let rate = be32(head, c + 24).unwrap_or(0);
                                if handler == "vids" && rate > 0 {
                                    video.fps = Some((rate, scale));
                                }
                            }
                            "strf" => {
                                if video.codec == VideoCodec::Unknown && d > c + 20 {
                                    let label = String::from_utf8_lossy(&head[c + 16..c + 20])
                                        .trim_end()
                                        .to_owned();
                                    video.codec = VideoCodec::from_label(&label);
                                }
                                if d > c + 24 && video.codec != VideoCodec::Unknown {
                                    let format = be16(head, c + 24).unwrap_or(0);
                                    audio.codec = audio_codec_tag(format);
                                    audio.channels = Some(u32::from(be16(head, c + 22).unwrap_or(0)));
                                    audio.sample_rate = Some(be32(head, c + 26).unwrap_or(0));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if video.codec == VideoCodec::Unknown && video.width == 0 {
        return info;
    }
    if video.fps.is_none() && microseconds > 0 {
        video.fps = Some((1_000_000, microseconds));
    }
    if total_frames > 0 && microseconds > 0 {
        info.duration_ms = Some(u64::from(total_frames) * u64::from(microseconds) / 1000);
    }
    if video.codec != VideoCodec::Unknown || video.width > 0 {
        info.video = Some(video);
    }
    if audio.codec != AudioCodec::Unknown {
        info.audio = Some(audio);
    }
    info
}

fn audio_codec_tag(tag: u16) -> AudioCodec {
    match tag {
        0x0055 => AudioCodec::Mp3,
        0x00FF => AudioCodec::Aac,
        0x2000 => AudioCodec::Ac3,
        0x2001 => AudioCodec::Dts,
        0x0001 => AudioCodec::Pcm,
        0x0161 => AudioCodec::Wma,
        0x0163 => AudioCodec::Mp2,
        _ => AudioCodec::Unknown,
    }
}

fn probe_asf(head: &[u8]) -> MediaInfo {
    let mut info = MediaInfo {
        container: Container::Asf,
        ..MediaInfo::default()
    };
    let limit = head.len();
    let mut at = 0usize;
    let mut duration_ms = 0u64;
    let mut preroll = 0u64;
    let mut video = VideoTrack::default();
    let mut audio = AudioTrack::default();
    while at + 24 <= limit {
        let guid = &head[at..at + 16];
        let size = le64(head, at + 16).unwrap_or(0) as usize;
        if size < 24 || at + size > limit {
            break;
        }
        let end = at + size;
        if guid[0..4] == [0x30, 0x26, 0xB2, 0x75] {
            // A header object holds its child objects after its thirty byte
            // own header.
            let mut child = at + 30;
            while child + 24 <= end {
                let child_size = le64(head, child + 16).unwrap_or(0) as usize;
                if child_size < 24 || child + child_size > end {
                    break;
                }
                asf_object(
                    head,
                    child,
                    child + child_size,
                    &mut video,
                    &mut audio,
                    &mut duration_ms,
                    &mut preroll,
                );
                child += child_size;
            }
        } else {
            asf_object(
                head,
                at,
                end,
                &mut video,
                &mut audio,
                &mut duration_ms,
                &mut preroll,
            );
        }
        at = end;
    }
    if duration_ms > 0 {
        info.duration_ms = Some(duration_ms.saturating_sub(preroll));
    }
    if video.codec != VideoCodec::Unknown || video.width > 0 {
        info.video = Some(video);
    }
    if audio.codec != AudioCodec::Unknown {
        info.audio = Some(audio);
    }
    info
}

/// Note the length and streams an advanced systems format object states.
fn asf_object(
    head: &[u8],
    at: usize,
    end: usize,
    video: &mut VideoTrack,
    audio: &mut AudioTrack,
    duration_ms: &mut u64,
    preroll: &mut u64,
) {
    let guid = &head[at..at + 16];
    let body = at + 24;
    if body > end {
        return;
    }
    if guid[0..4] == [0x8C, 0xAB, 0xDC, 0xA1] && body + 64 <= end {
        *duration_ms = le64(head, body + 40).unwrap_or(0) / 10_000;
        *preroll = le64(head, body + 56).unwrap_or(0);
    } else if guid[0..4] == [0x91, 0x07, 0xDC, 0xB7] && body + 54 <= end {
        let stream_type = &head[body..body + 16];
        if stream_type[0..4] == [0xC0, 0xEF, 0x19, 0xBC] {
            if body + 85 <= end {
                video.width = le32(head, body + 54).unwrap_or(0);
                video.height = le32(head, body + 58).unwrap_or(0);
                let label = String::from_utf8_lossy(&head[body + 81..body + 85]);
                video.codec = VideoCodec::from_label(label.trim_end());
            }
        } else if stream_type[0..4] == [0x40, 0x9E, 0x69, 0xF8] {
            if body + 72 <= end {
                let tag = le16(head, body + 54).unwrap_or(0);
                audio.codec = match tag {
                    0x0001 | 0x0003 => AudioCodec::Pcm,
                    0x000A | 0x0160 | 0x0161 | 0x0162 | 0x0163 => AudioCodec::Wma,
                    0x0055 => AudioCodec::Mp3,
                    0x00FF | 0x1610 => AudioCodec::Aac,
                    0x2000 => AudioCodec::Ac3,
                    0x2001 => AudioCodec::Dts,
                    0xF1AC => AudioCodec::Flac,
                    _ => AudioCodec::Unknown,
                };
                audio.channels = Some(u32::from(le16(head, body + 56).unwrap_or(0)));
                audio.sample_rate = Some(le32(head, body + 58).unwrap_or(0));
            }
        }
    }
}

fn probe_flv(head: &[u8]) -> MediaInfo {
    let mut info = MediaInfo {
        container: Container::Flv,
        ..MediaInfo::default()
    };
    let limit = head.len();
    if limit < 9 {
        return info;
    }
    let data_offset = be32(head, 5).unwrap_or(9) as usize;
    let mut video = VideoTrack::default();
    let mut audio = AudioTrack::default();
    // The header is followed by the size of the previous tag, which is zero
    // before the first tag. The first tag starts after it.
    let mut at = data_offset.max(9) + 4;
    while at + 15 <= limit {
        let kind = head[at];
        let size = be24(head, at + 1).unwrap_or(0) as usize;
        // A tag holds its type, its size, a timestamp, a stream number and
        // then the payload.
        let body = at + 11;
        if body + size > limit {
            break;
        }
        match kind {
            9 => {
                if size >= 1 {
                    let frame = head[body];
                    let codec = frame & 0x0F;
                    video.codec = match codec {
                        2 | 4 => VideoCodec::H263,
                        7 | 12 => VideoCodec::H264,
                        _ => VideoCodec::Unknown,
                    };
                    // Only the older codecs carry their picture size in the
                    // tag header; the newer ones hide it in the stream setup.
                    if (codec == 2 || codec == 4) && size >= 5 {
                        video.width = u32::from(be16(head, body + 1).unwrap_or(0)) & 0x3FFF;
                        video.height = u32::from(be16(head, body + 3).unwrap_or(0)) & 0x3FFF;
                    }
                }
            }
            8 => {
                if size >= 1 {
                    let sound = head[body];
                    audio.codec = match sound >> 4 {
                        0 | 1 => AudioCodec::Pcm,
                        2 => AudioCodec::Mp3,
                        7 => AudioCodec::Pcm,
                        10 => AudioCodec::Aac,
                        _ => AudioCodec::Unknown,
                    };
                    audio.sample_rate = match (sound >> 2) & 0x03 {
                        0 => Some(5500),
                        1 => Some(11025),
                        2 => Some(22050),
                        _ => Some(44100),
                    };
                    audio.channels = Some(u32::from((sound & 0x01) + 1));
                }
            }
            _ => {}
        }
        at = body + size + 4;
    }
    if video.codec != VideoCodec::Unknown {
        info.video = Some(video);
    }
    if audio.codec != AudioCodec::Unknown {
        info.audio = Some(audio);
    }
    info
}

fn probe_ogg(head: &[u8]) -> MediaInfo {
    let mut info = MediaInfo {
        container: Container::Ogg,
        ..MediaInfo::default()
    };
    let limit = head.len();
    if limit < 27 {
        return info;
    }
    let segments = head[26] as usize;
    let body = 27 + segments;
    if body + 8 > limit {
        return info;
    }
    let payload = &head[body..limit];
    // The Opus identification header begins with its own magic, while the
    // Vorbis and Theora headers carry a one byte packet type ahead of it.
    if payload.len() >= 8 && &payload[..8] == b"OpusHead" {
        if payload.len() >= 16 {
            let rate = le32(payload, 12).unwrap_or(0);
            info.audio = Some(AudioTrack {
                codec: AudioCodec::Opus,
                channels: Some(u32::from(payload[9])),
                sample_rate: Some(if rate == 0 { 48_000 } else { rate }),
            });
        }
    } else if payload.len() >= 7 && payload[0] == 0x80 && &payload[1..7] == b"theora" {
        if payload.len() >= 20 {
            let width = be24(payload, 14).unwrap_or(0);
            let height = be24(payload, 17).unwrap_or(0);
            let fps = match (be32(payload, 22), be32(payload, 26)) {
                (Some(numerator), Some(denominator))
                    if numerator > 0 && denominator > 0 =>
                {
                    Some((numerator, denominator))
                }
                _ => None,
            };
            info.video = Some(VideoTrack {
                codec: VideoCodec::Theora,
                width,
                height,
                fps,
                ..VideoTrack::default()
            });
        }
    } else if payload.len() >= 7
        && payload[0] == 0x01
        && &payload[1..7] == b"vorbis"
    {
        if payload.len() >= 16 {
            info.audio = Some(AudioTrack {
                codec: AudioCodec::Vorbis,
                channels: Some(u32::from(payload[11])),
                sample_rate: Some(le32(payload, 12).unwrap_or(0)),
            });
        }
    }
    info
}

/// Survey a wave form audio file: what its format and data chunks state.
fn probe_riff_wave(head: &[u8]) -> MediaInfo {
    let mut info = MediaInfo {
        container: Container::RiffWave,
        ..MediaInfo::default()
    };
    let mut sample_rate = 0u32;
    let mut block_align = 0u32;
    let mut at = 12usize;
    while at + 8 <= head.len() {
        let kind = &head[at..at + 4];
        let size = le32(head, at + 4).unwrap_or(0) as usize;
        let body = at + 8;
        if kind == b"fmt " && body + 16 <= head.len() {
            let data = &head[body..body + 16];
            let format = le16(data, 0).unwrap_or(0);
            let channels = u32::from(le16(data, 2).unwrap_or(0));
            sample_rate = u32::from(le32(data, 4).unwrap_or(0));
            block_align = u32::from(le16(data, 12).unwrap_or(0));
            info.audio = Some(AudioTrack {
                codec: match format {
                    1 | 3 => AudioCodec::Pcm,
                    0x0055 => AudioCodec::Mp3,
                    0x00FF => AudioCodec::Aac,
                    _ => AudioCodec::Unknown,
                },
                sample_rate: Some(sample_rate),
                channels: Some(channels),
            });
        } else if kind == b"data" {
            if sample_rate > 0 && block_align > 0 {
                let frames = size / block_align as usize;
                info.duration_ms = Some(frames as u64 * 1000 / u64::from(sample_rate));
            }
            break;
        }
        at = body + size + (size & 1);
    }
    info
}

/// Survey a free lossless audio stream: what its stream information block
/// states.
fn probe_flac(head: &[u8]) -> MediaInfo {
    let mut info = MediaInfo {
        container: Container::Flac,
        ..MediaInfo::default()
    };
    let Some(data) = head.get(8..8 + 34) else {
        return info;
    };
    let sample_rate = (u32::from(data[10]) << 12) | (u32::from(data[11]) << 4) | (u32::from(data[12]) >> 4);
    let channels = u32::from((data[12] >> 1) & 0x07) + 1;
    let total = (u64::from(data[13] & 0x0F) << 32)
        | (u64::from(data[14]) << 24)
        | (u64::from(data[15]) << 16)
        | (u64::from(data[16]) << 8)
        | u64::from(data[17]);
    info.audio = Some(AudioTrack {
        codec: AudioCodec::Flac,
        sample_rate: Some(sample_rate),
        channels: Some(channels),
    });
    if sample_rate > 0 && total > 0 {
        info.duration_ms = Some(total * 1000 / u64::from(sample_rate));
    }
    info
}

/// Frame rates named by the MPEG sequence header.
fn mpeg_frame_rate(code: u8) -> Option<(u32, u32)> {
    Some(match code {
        1 => (24000, 1001),
        2 => (24, 1),
        3 => (25, 1),
        4 => (30000, 1001),
        5 => (30, 1),
        6 => (50, 1),
        7 => (60000, 1001),
        8 => (60, 1),
        _ => return None,
    })
}

/// Read the sequence header of an MPEG picture stream.
fn mpeg_sequence(data: &[u8]) -> Option<VideoTrack> {
    let mut at = 0usize;
    while at + 12 <= data.len() {
        if data[at..at + 3] == [0x00, 0x00, 0x01] && data[at + 3] == 0xB3 {
            let header = &data[at + 4..];
            // The first thirty-two bits are laid out the same way for both
            // generations: twelve bits of width, twelve of height, four of
            // aspect and four of frame rate.
            let horizontal = (u16::from(header[0]) << 4) | (u16::from(header[1]) >> 4);
            let vertical =
                ((u16::from(header[1]) & 0x0F) << 8) | (u16::from(header[2]) << 4) | (u16::from(header[3]) >> 4);
            let rate_code = header[4] >> 4;
            // The second generation repeats a marker bit at bit sixty-four;
            // the first generation has quantiser matrix data there instead.
            let is_mpeg2 = header[8] & 0x01 != 0;
            return Some(VideoTrack {
                codec: if is_mpeg2 {
                    VideoCodec::Mpeg2
                } else {
                    VideoCodec::Mpeg1
                },
                width: u32::from(horizontal & 0x0FFF),
                height: u32::from(vertical & 0x0FFF),
                fps: mpeg_frame_rate(rate_code),
                interlaced: None,
            });
        }
        at += 1;
    }
    None
}

/// Count field pictures in an MPEG picture stream. A picture built from two
/// fields is real evidence of an interlaced source.
fn mpeg_field_pictures(data: &[u8]) -> (u32, u32) {
    let mut fields = 0u32;
    let mut frames = 0u32;
    let mut at = 0usize;
    while at + 9 <= data.len() {
        if data[at..at + 3] == [0x00, 0x00, 0x01] && data[at + 3] == 0x00 {
            // The picture structure sits in the top two bits of the fifth
            // header byte: one and two are fields, three is a frame.
            let structure = (data[at + 8] >> 6) & 0x03;
            match structure {
                1 | 2 => fields += 1,
                3 => frames += 1,
                _ => {}
            }
            at += 9;
        } else {
            at += 1;
        }
    }
    (fields, frames)
}

fn probe_program_stream(head: &[u8]) -> MediaInfo {
    let mut info = MediaInfo {
        container: Container::ProgramStream,
        ..MediaInfo::default()
    };
    let mut video: Option<VideoTrack> = None;
    let mut audio: Option<AudioTrack> = None;
    let mut first_pts: Option<u64> = None;
    let mut last_pts: Option<u64> = None;
    let mut at = 0usize;
    let limit = head.len();
    while at + 6 <= limit {
        if head[at..at + 3] != [0x00, 0x00, 0x01] {
            at += 1;
            continue;
        }
        let code = head[at + 3];
        if code == 0xBA {
            // A pack header is a fixed fourteen bytes in the second
            // generation with stuffing bytes after it, and twelve bytes in
            // the first. The stuffing count rides in the last header byte.
            let marker = head.get(at + 4).copied().unwrap_or(0);
            let skip = if marker & 0xC0 == 0x40 {
                14 + head.get(at + 13).copied().unwrap_or(0) as usize & 0x07
            } else {
                12
            };
            at += skip;
            continue;
        }
        if code == 0xB9 {
            break;
        }
        if !(0xE0..=0xEF).contains(&code) && code != 0xBD && code != 0xC0 && code != 0xC1 {
            at += 1;
            continue;
        }
        let length = be16(head, at + 4).unwrap_or(0) as usize;
        // The first flag byte carries the marker bits that separate a second
        // generation header from a first generation one.
        let flags = head.get(at + 6).copied().unwrap_or(0);
        let payload_start;
        let payload_end;
        if flags & 0xC0 == 0x80 {
            let header_length = head.get(at + 8).copied().unwrap_or(0) as usize;
            payload_start = at + 9 + header_length;
            payload_end = (at + 6 + length).min(limit);
        } else {
            payload_start = at + 6;
            payload_end = (at + 6 + length).min(limit);
        }
        if payload_start > payload_end || payload_end > limit {
            at += 1;
            continue;
        }
        let payload = &head[payload_start..payload_end];
        if (0xE0..=0xEF).contains(&code) {
            if video.is_none() {
                if let Some(track) = mpeg_sequence(payload) {
                    video = Some(track);
                }
            }
            if let Some(track) = video.as_mut() {
                let (fields, frames) = mpeg_field_pictures(payload);
                if fields + frames > 0 {
                    track.interlaced = Some(fields > frames);
                }
            }
        } else if (code == 0xC0 || code == 0xC1) && audio.is_none() {
            if let Some(track) = mpeg_audio(payload) {
                audio = Some(track);
            }
        }
        if let Some(pts) = pes_timestamp(payload) {
            if first_pts.is_none() {
                first_pts = Some(pts);
            }
            last_pts = Some(pts);
        }
        at = (at + 6 + length).max(at + 6);
    }
    if let (Some(first), Some(last)) = (first_pts, last_pts) {
        if last > first {
            info.duration_ms = Some((last - first) / 90);
        }
    }
    info.video = video;
    info.audio = audio;
    info
}

/// Read the presentation stamp of a packet.
fn pes_timestamp(payload: &[u8]) -> Option<u64> {
    if payload.len() < 14 {
        return None;
    }
    if be16(payload, 0)? != 0x0001 {
        return None;
    }
    let flags = payload[3];
    if flags & 0x80 == 0 {
        return None;
    }
    let header_length = payload[4] as usize;
    if payload.len() < 9 + header_length {
        return None;
    }
    let base = 9 + header_length;
    if payload[base] & 0xF0 != 0x20 {
        return None;
    }
    let value = (u64::from(payload[base + 1] & 0x0E) << 29)
        | (u64::from(payload[base + 2]) << 22)
        | (u64::from(payload[base + 3] & 0xFE) << 14)
        | (u64::from(payload[base + 4]) << 7)
        | (u64::from(payload[base + 5]) >> 1);
    Some(value)
}

/// Read the header of an MPEG audio frame.
fn mpeg_audio(payload: &[u8]) -> Option<AudioTrack> {
    if payload.len() < 4 {
        return None;
    }
    if payload[0] != 0xFF || payload[1] & 0xE0 != 0xE0 {
        return None;
    }
    let identification = (payload[1] >> 3) & 0x03;
    let layer = (payload[1] >> 1) & 0x03;
    let index = (payload[2] >> 2) & 0x03;
    let base = [44100u32, 48000, 32000];
    let rate = match identification {
        0 => base[index as usize],
        2 => base[index as usize] / 2,
        3 => base[index as usize] / 4,
        _ => 0,
    };
    let codec = match (identification, layer) {
        (_, 1) => AudioCodec::Mp3,
        (_, 2) => AudioCodec::Mp2,
        (2 | 3, 3) => AudioCodec::Mp2,
        _ => AudioCodec::Unknown,
    };
    let channels = match (payload[3] >> 6) & 0x03 {
        3 => 1,
        _ => 2,
    };
    Some(AudioTrack {
        codec,
        sample_rate: if rate > 0 { Some(rate) } else { None },
        channels: Some(channels),
    })
}

/// The offset of the first packet and the stride between packets of a
/// transport stream: four lead bytes and one hundred ninety-two between
/// syncs for the broadcast transport container, none and one hundred
/// eighty-eight for the plain stream.
fn transport_packet_layout(head: &[u8]) -> (usize, usize) {
    if head.len() > 4 + 2 * 192
        && head[4] == 0x47
        && head[4 + 192] == 0x47
        && head[4 + 384] == 0x47
    {
        (4, 192)
    } else {
        (0, 188)
    }
}

fn probe_transport_stream(head: &[u8]) -> MediaInfo {
    let mut info = MediaInfo {
        container: Container::TransportStream,
        ..MediaInfo::default()
    };
    let limit = head.len();
    let (origin, stride) = transport_packet_layout(head);
    let mut program_map_pid = 0u16;
    let mut video_pid = 0u16;
    let mut audio_pid = 0u16;
    let mut video_type = 0u8;
    let mut audio_type = 0u8;
    let mut at = origin;
    while at + 188 <= limit {
        if head[at] != 0x47 {
            at += 1;
            continue;
        }
        let pid = (u16::from(head[at + 1] & 0x1F) << 8) | u16::from(head[at + 2]);
        let adaptation = (head[at + 3] >> 4) & 0x03;
        let payload_start = if adaptation == 2 {
            at + 188
        } else if adaptation == 3 {
            at + 5 + head[at + 4] as usize
        } else {
            at + 4
        };
        if pid == 0 && payload_start < limit {
            let pointer = head[payload_start] as usize;
            let start = payload_start + 1 + pointer;
            if start + 8 <= limit {
                let section = &head[start..(payload_start + 188).min(limit)];
                if section.len() > 8 && section[0] == 0x00 {
                    let length = usize::from(be16(section, 1).unwrap_or(0) & 0x0FFF);
                    let end = (3 + length).min(section.len());
                    let mut cursor = 8;
                    while cursor + 4 <= end.saturating_sub(4) {
                        let program = be16(section, cursor).unwrap_or(0);
                        let map = be16(section, cursor + 2).unwrap_or(0) & 0x1FFF;
                        if program != 0 {
                            program_map_pid = map;
                        }
                        cursor += 4;
                    }
                }
            }
        } else if program_map_pid != 0 && pid == program_map_pid && payload_start < limit {
            let pointer = head[payload_start] as usize;
            let start = payload_start + 1 + pointer;
            if start + 12 <= limit {
                let section = &head[start..(payload_start + 188).min(limit)];
                if section.len() > 12 && section[0] == 0x02 {
                    let length = usize::from(be16(section, 1).unwrap_or(0) & 0x0FFF);
                    let end = (3 + length).min(section.len());
                    let info_length =
                        (usize::from(section[10] & 0x0F) << 8) | usize::from(section[11]);
                    let mut cursor = 12 + info_length;
                    while cursor + 5 <= end {
                        let stream_type = section[cursor];
                        let elementary = be16(section, cursor + 1).unwrap_or(0) & 0x1FFF;
                        let descriptors =
                            (usize::from(section[cursor + 3] & 0x0F) << 8) | usize::from(section[cursor + 4]);
                        match stream_type {
                            0x01 | 0x02 | 0x10 | 0x1B | 0x24 | 0x51 | 0x06 => {
                                if video_pid == 0 {
                                    video_pid = elementary;
                                    video_type = stream_type;
                                }
                            }
                            0x03 | 0x04 | 0x0F | 0x11 | 0x81 | 0x87 => {
                                if audio_pid == 0 {
                                    audio_pid = elementary;
                                    audio_type = stream_type;
                                }
                            }
                            _ => {}
                        }
                        cursor += 5 + descriptors;
                    }
                }
            }
        }
        at += stride;
    }
    if video_pid != 0 {
        let mut track = VideoTrack::default();
        track.codec = match video_type {
            0x01 => VideoCodec::Mpeg1,
            0x02 => VideoCodec::Mpeg2,
            0x10 => VideoCodec::Mpeg4Asp,
            0x1B => VideoCodec::H264,
            0x24 => VideoCodec::Hevc,
            0x51 => VideoCodec::Vp8,
            0x06 => VideoCodec::Unknown,
            _ => VideoCodec::Unknown,
        };
        if let Some(found) = transport_video(head, video_pid) {
            track.width = found.width;
            track.height = found.height;
            track.fps = found.fps;
            track.interlaced = found.interlaced;
        }
        info.video = Some(track);
    }
    if audio_pid != 0 {
        let codec = match audio_type {
            0x03 | 0x04 => AudioCodec::Mp3,
            0x0F => AudioCodec::Aac,
            0x11 => AudioCodec::Pcm,
            0x81 => AudioCodec::Ac3,
            0x87 => AudioCodec::Eac3,
            _ => AudioCodec::Unknown,
        };
        info.audio = Some(AudioTrack {
            codec,
            ..AudioTrack::default()
        });
    }
    info
}

/// Collect the payload of one elementary stream out of a transport stream.
fn transport_video(head: &[u8], pid: u16) -> Option<VideoTrack> {
    let limit = head.len();
    let (origin, stride) = transport_packet_layout(head);
    let mut payload = Vec::new();
    let mut at = origin;
    while at + 188 <= limit {
        if head[at] != 0x47 {
            at += 1;
            continue;
        }
        let current = (u16::from(head[at + 1] & 0x1F) << 8) | u16::from(head[at + 2]);
        if current == pid {
            let adaptation = (head[at + 3] >> 4) & 0x03;
            if adaptation != 2 {
                let mut start = at + 4;
                if adaptation == 3 {
                    let skip = head[at + 4] as usize;
                    start = at + 5 + skip;
                }
                let end = (at + 188).min(limit);
                if start < end {
                    payload.extend_from_slice(&head[start..end]);
                }
                if payload.len() > 512 * 1024 {
                    break;
                }
            }
        }
        at += stride;
    }
    let track = mpeg_sequence(&payload)?;
    let (fields, frames) = mpeg_field_pictures(&payload);
    let mut track = track;
    if fields + frames > 0 {
        track.interlaced = Some(fields > frames);
    }
    Some(track)
}

fn probe_elementary(path: &Path, head: &[u8], size: u64) -> MediaInfo {
    let mut info = MediaInfo {
        container: Container::Elementary,
        size_bytes: size,
        ..MediaInfo::default()
    };
    let ext = extension(path);
    if ext == "aac" {
        if let Some(track) = adts_audio(head) {
            info.audio = Some(track);
            return info;
        }
    }
    if ext == "dv" {
        info.video = Some(VideoTrack {
            codec: VideoCodec::Dv,
            width: 720,
            height: 480,
            fps: Some((30000, 1001)),
            interlaced: Some(true),
        });
        return info;
    }
    if let Some(track) = mpeg_sequence(head) {
        info.video = Some(track);
        return info;
    }
    if let Some(track) = h264_sps(head) {
        info.video = Some(track);
        return info;
    }
    if let Some(track) = adts_audio(head) {
        info.audio = Some(track);
        return info;
    }
    if let Some(track) = mp3_audio(head) {
        info.audio = Some(track);
        return info;
    }
    info
}

/// Read the header of an MPEG audio frame.
fn mp3_audio(head: &[u8]) -> Option<AudioTrack> {
    let mut at = 0usize;
    if head.len() >= 10 && &head[..3] == b"ID3" {
        let size = ((head[6] as usize & 0x7f) << 21)
            | ((head[7] as usize & 0x7f) << 14)
            | ((head[8] as usize & 0x7f) << 7)
            | (head[9] as usize & 0x7f);
        at = 10 + size;
    }
    let data = head.get(at..)?;
    if data.len() < 4 || data[0] != 0xFF || data[1] & 0xE0 != 0xE0 {
        return None;
    }
    let version = (data[1] >> 3) & 0x03;
    let layer = (data[1] >> 1) & 0x03;
    if layer != 1 {
        return None;
    }
    let rate_index = (data[2] >> 2) & 0x03;
    let sample_rate = *match version {
        3 => [44_100u32, 48_000, 32_000].get(rate_index as usize)?,
        2 => [22_050u32, 24_000, 16_000].get(rate_index as usize)?,
        0 => [11_025u32, 12_000, 8_000].get(rate_index as usize)?,
        _ => return None,
    };
    let channels = if (data[3] >> 6) & 0x03 == 3 { 1 } else { 2 };
    Some(AudioTrack {
        codec: AudioCodec::Mp3,
        sample_rate: Some(sample_rate),
        channels: Some(channels),
    })
}

/// Read the header of an ADTS audio frame.
fn adts_audio(data: &[u8]) -> Option<AudioTrack> {
    // The transport stream's own header also begins with a sync word; the
    // layer field separates the two, and an ADTS frame leaves it empty.
    if data.len() < 7 || data[0] != 0xFF || data[1] & 0xF0 != 0xF0 || data[1] & 0x06 != 0 {
        return None;
    }
    let index = (data[2] >> 2) & 0x0F;
    let rates = [
        96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
    ];
    let rate = *rates.get(index as usize)?;
    let channels = ((data[2] & 0x01) << 2) | (data[3] >> 6);
    Some(AudioTrack {
        codec: AudioCodec::Aac,
        sample_rate: Some(rate),
        channels: Some(u32::from(channels)),
    })
}

/// Read the sequence parameter set of an H.264 stream.
fn h264_sps(data: &[u8]) -> Option<VideoTrack> {
    let mut at = 0usize;
    while at + 4 < data.len() {
        if data[at..at + 3] == [0x00, 0x00, 0x01] && data[at + 3] == 0x67 {
            let mut reader = BitReader::new(&data[at + 4..]);
            let _profile = reader.bits(8)?;
            reader.bits(8)?;
            reader.bits(8)?;
            let idc = reader.bits(8)?;
            let (width, height) = if idc == 100 {
                reader.bits(8)?;
                reader.bits(8)?;
                reader.bits(8)?;
                let scaling = reader.bits(8)?;
                (
                    (reader.bits(16)? + 1) * 2 - scaling,
                    (reader.bits(16)? + 1) * 2 - scaling,
                )
            } else {
                (reader.bits(16)? + 1, (reader.bits(16)? + 1) * 2)
            };
            return Some(VideoTrack {
                codec: VideoCodec::H264,
                width,
                height,
                fps: None,
                interlaced: None,
            });
        }
        at += 1;
    }
    None
}

/// A reader for the bit packed fields of a video header.
struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    fn bits(&mut self, count: usize) -> Option<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            let byte = *self.data.get(self.position / 8)?;
            let bit = (byte >> (7 - (self.position % 8))) & 1;
            value = (value << 1) | u32::from(bit);
            self.position += 1;
        }
        Some(value)
    }
}

/// Where a source came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SourceEra {
    /// Recorded from an analogue tape.
    AnalogTape,
    /// Recorded from an analogue broadcast or disc.
    AnalogBroadcast,
    /// Produced on a personal computer with a codec of that era.
    PersonalComputer,
    /// A modern digital master.
    Modern,
    /// The container states too little to place the source.
    Unclassified,
}

impl SourceEra {
    pub fn name(self) -> &'static str {
        match self {
            Self::AnalogTape => "analog-tape",
            Self::AnalogBroadcast => "analog-broadcast",
            Self::PersonalComputer => "personal-computer",
            Self::Modern => "modern",
            Self::Unclassified => "unclassified",
        }
    }
}

/// A condition the survey found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SignalIssue {
    /// The picture is built from fields rather than whole frames.
    Interlaced,
    /// The picture carries the field structure of a tape recording.
    TapeFields,
    /// A digital tape recording.
    TapeFormat,
    /// The picture is at a low line count.
    LowResolution,
    /// The data rate is low for the picture size.
    LowBitrate,
    /// The sound is in one channel.
    MonoAudio,
    /// The picture was compressed again after it was made.
    CompressedGeneration,
    /// The picture is stored with a square pixel assumption.
    Anamorphic,
}

impl SignalIssue {
    pub fn name(self) -> &'static str {
        match self {
            Self::Interlaced => "interlaced",
            Self::TapeFields => "tape-fields",
            Self::TapeFormat => "tape-format",
            Self::LowResolution => "low-resolution",
            Self::LowBitrate => "low-bitrate",
            Self::MonoAudio => "mono-audio",
            Self::CompressedGeneration => "compressed-generation",
            Self::Anamorphic => "anamorphic",
        }
    }
}

/// A repair step the survey recommends.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RestorationStep {
    /// Build whole frames from the two fields.
    Deinterlace,
    /// Remove the band a tape head leaves at the foot of the picture.
    RemoveHeadBand,
    /// Smooth the noise a tape carries.
    Denoise,
    /// Repair the colour separation a tape loses.
    ChromaRestore,
    /// Bring the picture to the delivery size.
    Resize,
    /// Repair the sound.
    AudioRepair,
}

impl RestorationStep {
    pub fn name(self) -> &'static str {
        match self {
            Self::Deinterlace => "deinterlace",
            Self::RemoveHeadBand => "remove-head-band",
            Self::Denoise => "denoise",
            Self::ChromaRestore => "chroma-restore",
            Self::Resize => "resize",
            Self::AudioRepair => "audio-repair",
        }
    }
}

/// What the survey concludes about a source.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Restoration {
    pub era: Option<SourceEra>,
    pub issues: Vec<SignalIssue>,
    pub steps: Vec<RestorationStep>,
}

impl Restoration {
    /// Whether the source needs a repair pass.
    pub fn needed(&self) -> bool {
        !self.steps.is_empty()
    }
}

/// The line counts a tape recording uses.
fn tape_line_count(height: u32) -> bool {
    matches!(height, 240 | 288 | 480 | 576)
}

/// Classify a source from what the container states.
pub fn classify(info: &MediaInfo) -> Restoration {
    let mut restoration = Restoration::default();
    let video = match &info.video {
        Some(video) => *video,
        None => return restoration,
    };
    let audio = info.audio;
    let era = if video.codec == VideoCodec::Dv {
        SourceEra::AnalogTape
    } else if matches!(video.codec, VideoCodec::Mpeg1 | VideoCodec::Mpeg2) {
        // The same two generations were captured onto broadcast and tape
        // feeds and onto home computers.
        if matches!(info.container, Container::Avi | Container::Flv) {
            SourceEra::PersonalComputer
        } else {
            SourceEra::AnalogBroadcast
        }
    } else if matches!(
        video.codec,
        VideoCodec::Mpeg4Asp | VideoCodec::H263 | VideoCodec::Mjpeg
    ) && matches!(info.container, Container::Avi | Container::Flv) {
        SourceEra::PersonalComputer
    } else if matches!(video.codec, VideoCodec::H264 | VideoCodec::Hevc) {
        if info.container == Container::Avi {
            SourceEra::PersonalComputer
        } else {
            SourceEra::Modern
        }
    } else if matches!(
        video.codec,
        VideoCodec::Vp8 | VideoCodec::Vp9 | VideoCodec::Av1 | VideoCodec::Theora
    ) {
        SourceEra::Modern
    } else if matches!(video.codec, VideoCodec::Wmv | VideoCodec::Vc1) {
        SourceEra::PersonalComputer
    } else {
        SourceEra::Unclassified
    };
    restoration.era = Some(era);

    let interlaced = video.interlaced == Some(true);
    if interlaced {
        restoration.issues.push(SignalIssue::Interlaced);
    }
    let tape_fields = interlaced
        && (video.codec == VideoCodec::Dv
            || video.height <= 288
            || (tape_line_count(video.height)
                && audio.map(|a| a.codec) == Some(AudioCodec::Mp2)));
    if tape_fields {
        restoration.issues.push(SignalIssue::TapeFields);
    }
    if video.codec == VideoCodec::Dv {
        restoration.issues.push(SignalIssue::TapeFormat);
    }
    if video.height > 0 && video.height <= 576 {
        restoration.issues.push(SignalIssue::LowResolution);
    }
    // The average bit rate is a real measure of the file, so it is taken
    // from the byte count and the running time rather than guessed from the
    // picture size.
    if let Some(duration) = info.duration_ms {
        let size = info.size_bytes;
        if duration > 0 && size > 0 {
            let bitrate = size.saturating_mul(8).saturating_mul(1000) / duration;
            if bitrate < 6_000_000 {
                restoration.issues.push(SignalIssue::LowBitrate);
            }
        }
    }
    if audio.map(|a| a.channels) == Some(Some(1)) {
        restoration.issues.push(SignalIssue::MonoAudio);
    }
    if matches!(
        video.codec,
        VideoCodec::H264 | VideoCodec::Mpeg4Asp | VideoCodec::Mjpeg
    ) && matches!(info.container, Container::Avi | Container::Flv)
    {
        restoration.issues.push(SignalIssue::CompressedGeneration);
    }
    if let Some((width, height)) = info.display_size() {
        // A picture that does not match the shape it claims was squeezed
        // into the frame by the time it was recorded.
        let display = u64::from(width) * 9 / 16;
        if u64::from(height) * 100 / display.max(1) > 130 {
            restoration.issues.push(SignalIssue::Anamorphic);
        }
    }
    let mut steps = Vec::new();
    if interlaced {
        steps.push(RestorationStep::Deinterlace);
    }
    if tape_fields {
        steps.push(RestorationStep::RemoveHeadBand);
        steps.push(RestorationStep::ChromaRestore);
        steps.push(RestorationStep::Denoise);
    }
    if restoration.issues.contains(&SignalIssue::LowBitrate) {
        steps.push(RestorationStep::Denoise);
    }
    if restoration.issues.contains(&SignalIssue::LowResolution) {
        steps.push(RestorationStep::Resize);
    }
    if restoration.issues.contains(&SignalIssue::MonoAudio) {
        steps.push(RestorationStep::AudioRepair);
    }
    steps.dedup();
    restoration.steps = steps;
    restoration
}

/// The state of a file in the queue.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntryState {
    /// Read and ready for work.
    Ready,
    /// The same content is already in the queue.
    Duplicate,
    /// The file cannot be read as media.
    Rejected,
}

impl EntryState {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Duplicate => "duplicate",
            Self::Rejected => "rejected",
        }
    }
}

/// One file in the queue.
#[derive(Clone, Debug)]
pub struct Entry {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub state: EntryState,
    pub info: Option<MediaInfo>,
    pub restoration: Option<Restoration>,
    pub fingerprint: Option<String>,
    pub note: String,
}

impl Entry {
    pub fn needs_restoration(&self) -> bool {
        self.restoration.as_ref().is_some_and(|r| r.needed())
    }
}

/// A group of files that arrived together.
#[derive(Clone, Debug)]
pub struct Batch {
    pub root: PathBuf,
    pub entries: Vec<usize>,
}

/// The survey of a folder.
#[derive(Clone, Debug, Default)]
pub struct Intake {
    pub root: PathBuf,
    pub entries: Vec<Entry>,
    pub batches: Vec<Batch>,
    pub scanned: usize,
    pub skipped: usize,
}

/// How a folder is surveyed.
#[derive(Clone, Debug)]
pub struct ScanOptions {
    pub recursive: bool,
    pub max_depth: usize,
    /// Extensions to accept. Empty accepts every supported extension.
    pub include: Vec<String>,
    /// Extensions to refuse.
    pub exclude: Vec<String>,
    pub follow_links: bool,
    pub hidden: bool,
    pub limit: usize,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            recursive: true,
            max_depth: 8,
            include: Vec::new(),
            exclude: Vec::new(),
            follow_links: false,
            hidden: false,
            limit: 0,
        }
    }
}

fn wanted(path: &Path, options: &ScanOptions) -> bool {
    let ext = extension(path);
    if options.exclude.iter().any(|e| e.eq_ignore_ascii_case(&ext)) {
        return false;
    }
    if options.include.is_empty() {
        return accepts(path);
    }
    options
        .include
        .iter()
        .any(|e| e.trim_start_matches('.').eq_ignore_ascii_case(&ext))
}

/// Collect the accepted files under a root.
fn collect(root: &Path, options: &ScanOptions) -> R<(Vec<PathBuf>, usize, usize)> {
    let mut found = Vec::new();
    let mut skipped = 0usize;
    let mut scanned = 0usize;
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((folder, depth)) = stack.pop() {
        let entries = match fs::read_dir(&folder) {
            Ok(entries) => entries,
            Err(_) => continue,
        };
        let mut items: Vec<_> = entries.flatten().collect();
        items.sort_by_key(|item| item.file_name());
        for item in items {
            let path = item.path();
            let raw_name = item.file_name();
            let name = raw_name.to_string_lossy().into_owned();
            let kind = match item.file_type() {
                Ok(kind) => kind,
                Err(_) => continue,
            };
            if kind.is_symlink() && !options.follow_links {
                skipped += 1;
                continue;
            }
            if name.starts_with('.') && !options.hidden {
                skipped += 1;
                continue;
            }
            if kind.is_dir() {
                if options.recursive && depth < options.max_depth {
                    stack.push((path, depth + 1));
                } else {
                    skipped += 1;
                }
                continue;
            }
            if !kind.is_file() {
                skipped += 1;
                continue;
            }
            scanned += 1;
            if wanted(&path, options) {
                found.push(path);
                if options.limit > 0 && found.len() >= options.limit {
                    found.sort();
                    return Ok((found, scanned, skipped));
                }
            }
        }
    }
    found.sort();
    Ok((found, scanned, skipped))
}

/// Survey a folder and build the intake queue.
pub fn scan(root: &Path, options: &ScanOptions) -> R<Intake> {
    if !root.exists() {
        return Err(format!("The folder {} does not exist", root.display()));
    }
    if !root.is_dir() {
        return Err(format!("{} is a file, not a folder", root.display()));
    }
    let (files, scanned, skipped) = collect(root, options)?;
    let mut intake = Intake {
        root: root.to_path_buf(),
        entries: Vec::new(),
        batches: Vec::new(),
        scanned,
        skipped,
    };
    let mut groups: BTreeMap<PathBuf, Vec<usize>> = BTreeMap::new();
    let mut fingerprints: BTreeMap<String, usize> = BTreeMap::new();
    for path in files {
        let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let mut entry = Entry {
            path: path.clone(),
            size_bytes: size,
            state: EntryState::Ready,
            info: None,
            restoration: None,
            fingerprint: None,
            note: String::new(),
        };
        match probe(&path) {
            Ok(info) => {
                let empty = info.video.is_none() && info.audio.is_none();
                if empty {
                    entry.state = EntryState::Rejected;
                    entry.note = "The file holds no picture or sound track".to_owned();
                } else {
                    entry.restoration = Some(classify(&info));
                    entry.info = Some(info);
                    match fingerprint(&path) {
                        Ok(print) => {
                            if let Some(first) = fingerprints.get(&print) {
                                entry.state = EntryState::Duplicate;
                                entry.note = format!("The same content is already in the queue at entry {first}");
                                entry.fingerprint = Some(print);
                            } else {
                                fingerprints.insert(print.clone(), intake.entries.len());
                                entry.fingerprint = Some(print);
                            }
                        }
                        Err(error) => entry.note = error,
                    }
                }
            }
            Err(error) => {
                entry.state = EntryState::Rejected;
                entry.note = error;
            }
        }
        let index = intake.entries.len();
        let folder = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| root.to_path_buf());
        groups.entry(folder).or_default().push(index);
        intake.entries.push(entry);
    }
    for (folder, entries) in groups {
        intake.batches.push(Batch { root: folder, entries });
    }
    Ok(intake)
}

/// A content fingerprint: the size, the first window and the last window.
pub fn fingerprint(path: &Path) -> R<String> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open the file: {e}"))?;
    let size = file
        .metadata()
        .map_err(|e| format!("Cannot read the file: {e}"))?
        .len();
    let mut hasher = Sha256::new();
    hasher.update(size.to_le_bytes());
    let mut buffer = vec![0u8; FINGERPRINT_WINDOW];
    let read = read_up_to(&mut file, &mut buffer)?;
    hasher.update(&buffer[..read]);
    if size > FINGERPRINT_WINDOW as u64 {
        file.seek(SeekFrom::Start(size - FINGERPRINT_WINDOW as u64))
            .map_err(|e| e.to_string())?;
        let read = read_up_to(&mut file, &mut buffer)?;
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{size:x}-{:x}", hasher.finalize()))
}

/// The survey as a report document.
pub fn report(intake: &Intake) -> Value {
    let entries: Vec<Value> = intake
        .entries
        .iter()
        .map(|entry| {
            let info = entry.info.as_ref();
            json!({
                "path": entry.path.display().to_string(),
                "size": entry.size_bytes,
                "state": entry.state.name(),
                "note": entry.note,
                "container": info.map(|i| i.container.name()),
                "video": info.and_then(|i| i.video).map(|v| json!({
                    "codec": v.codec.name(),
                    "width": v.width,
                    "height": v.height,
                    "fps": v.fps.map(|(n, d)| format!("{n}/{d}")),
                    "frame_rate": info.and_then(|i| i.fps()),
                    "interlaced": v.interlaced,
                })),
                "audio": info.and_then(|i| i.audio).map(|a| json!({
                    "codec": a.codec.name(),
                    "sample_rate": a.sample_rate,
                    "channels": a.channels,
                })),
                "duration_ms": info.and_then(|i| i.duration_ms),
                "restoration": entry.restoration.as_ref().map(|r| json!({
                    "era": r.era.map(|e| e.name()),
                    "issues": r.issues.iter().map(|i| i.name()).collect::<Vec<_>>(),
                    "steps": r.steps.iter().map(|s| s.name()).collect::<Vec<_>>(),
                })),
            })
        })
        .collect();
    let ready = intake
        .entries
        .iter()
        .filter(|e| e.state == EntryState::Ready)
        .count();
    let duplicates = intake
        .entries
        .iter()
        .filter(|e| e.state == EntryState::Duplicate)
        .count();
    let rejected = intake
        .entries
        .iter()
        .filter(|e| e.state == EntryState::Rejected)
        .count();
    let restoration = intake.entries.iter().filter(|e| e.needs_restoration()).count();
    json!({
        "root": intake.root.display().to_string(),
        "scanned": intake.scanned,
        "skipped": intake.skipped,
        "files": intake.entries.len(),
        "ready": ready,
        "duplicates": duplicates,
        "rejected": rejected,
        "needing_restoration": restoration,
        "batches": intake
            .batches
            .iter()
            .map(|batch| {
                json!({
                    "folder": batch.root.display().to_string(),
                    "files": batch.entries.len(),
                })
            })
            .collect::<Vec<_>>(),
        "entries": entries,
    })
}

/// The JSON fields a file intake request or default object may carry.
const ALLOWED_FIELDS: [&str; 7] = [
    "action",
    "source",
    "output",
    "recursive",
    "hidden",
    "include",
    "exclude",
];

/// The file intake survey the request names: read one file's header, survey
/// a folder, read a file's fingerprint, or write the survey to a file.
pub fn operation(x: &Value) -> R<Value> {
    let options = validate_options(x)?;
    let action = crate::intake_cli::action_of(x, crate::intake_cli::default_action("file_intake"))?;
    match action.as_str() {
        "probe" => {
            let path = crate::intake_cli::one_source(x)?;
            let info = probe(&path)?;
            let restoration = classify(&info);
            Ok(json!({
                "action": "probe",
                "path": path.display().to_string(),
                "container": info.container.name(),
                "video": info.video.map(|video| json!({
                    "codec": video.codec.name(),
                    "width": video.width,
                    "height": video.height,
                    "fps": video.fps.map(|(n, d)| format!("{n}/{d}")),
                    "frame_rate": info.fps(),
                    "interlaced": video.interlaced,
                })),
                "audio": info.audio.map(|audio| json!({
                    "codec": audio.codec.name(),
                    "sample_rate": audio.sample_rate,
                    "channels": audio.channels,
                })),
                "duration_ms": info.duration_ms,
                "size_bytes": info.size_bytes,
                "restoration": json!({
                    "era": restoration.era.map(|era| era.name()),
                    "issues": restoration.issues.iter().map(|issue| issue.name()).collect::<Vec<_>>(),
                    "steps": restoration.steps.iter().map(|step| step.name()).collect::<Vec<_>>(),
                }),
            }))
        }
        "scan" => {
            let root = crate::intake_cli::one_source(x)?;
            let intake = scan(&root, &options)?;
            Ok(crate::intake_cli::with_action(report(&intake), "scan"))
        }
        "fingerprint" => {
            let path = crate::intake_cli::one_source(x)?;
            Ok(json!({
                "action": "fingerprint",
                "path": path.display().to_string(),
                "fingerprint": fingerprint(&path)?,
            }))
        }
        "report" => {
            let root = crate::intake_cli::one_source(x)?;
            let intake = scan(&root, &options)?;
            let report = report(&intake);
            let output = crate::intake_cli::output_path(x)?;
            write_json(&output, &report)?;
            Ok(json!({
                "action": "report",
                "output": output.display().to_string(),
                "root": root.display().to_string(),
                "files": intake.entries.len(),
                "scanned": intake.scanned,
                "skipped": intake.skipped,
            }))
        }
        other => Err(format!("The file intake survey runs no action named {other}.")),
    }
}

/// Validate a file intake JSON request or saved defaults object and return its
/// folder survey options.
pub fn validate_options(x: &Value) -> R<ScanOptions> {
    crate::intake_cli::reject_unknown_fields(x, "file_intake", &ALLOWED_FIELDS)?;
    let mut options = ScanOptions::default();
    match x.get("recursive") {
        None => {}
        Some(Value::Bool(recursive)) => options.recursive = *recursive,
        Some(_) => return Err("file_intake: recursive must be a boolean.".into()),
    }
    match x.get("hidden") {
        None => {}
        Some(Value::Bool(hidden)) => options.hidden = *hidden,
        Some(_) => return Err("file_intake: hidden must be a boolean.".into()),
    }
    match x.get("include") {
        None => {}
        Some(Value::Array(items)) => {
            let mut list = Vec::with_capacity(items.len());
            for item in items {
                let Some(text) = item.as_str() else {
                    return Err("file_intake: every include entry must be a string.".into());
                };
                list.push(text.to_owned());
            }
            options.include = list;
        }
        Some(_) => return Err("file_intake: include must be an array of strings.".into()),
    }
    match x.get("exclude") {
        None => {}
        Some(Value::Array(items)) => {
            let mut list = Vec::with_capacity(items.len());
            for item in items {
                let Some(text) = item.as_str() else {
                    return Err("file_intake: every exclude entry must be a string.".into());
                };
                list.push(text.to_owned());
            }
            options.exclude = list;
        }
        Some(_) => return Err("file_intake: exclude must be an array of strings.".into()),
    }
    if let Some(output) = x.get("output") {
        match output {
            Value::String(path) if !path.trim().is_empty() => {}
            Value::String(_) => return Err("The output path must not be empty.".into()),
            _ => return Err("The output must be named by a path.".into()),
        }
    }
    Ok(options)
}

/// Write a report to a file, as the document the product publishes.
fn write_json(output: &Path, document: &Value) -> R<()> {
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Cannot write the file: {e}"))?;
        }
    }
    let text = serde_json::to_string_pretty(document)
        .map_err(|e| format!("Cannot write the report: {e}"))?;
    fs::write(output, text).map_err(|e| format!("Cannot write the file: {e}"))
}

/// The command line the intake survey is published with: the request its
/// arguments carry, which the survey answers.
///
/// The survey was published as `--intake <folder>`; the operation is named
/// as `--file-intake <action> <paths>`. Both build the same request, so both
/// read the same files and report the same survey.
pub fn request(a: &[String]) -> R<Option<String>> {
    let flag = a.get(1).map(String::as_str);
    if flag != Some("--intake") && flag != Some("--file-intake") {
        return Ok(None);
    }
    crate::intake_cli::build("file_intake", &a[2..]).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("intake-{}-{name}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write(dir: &Path, name: &str, data: &[u8]) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, data).unwrap();
        path
    }

    #[test]
    fn a_container_is_recognized_from_its_own_magic() {
        assert_eq!(detect_container(b"\x00\x00\x00\x18ftypmp42"), Container::IsoBaseMedia);
        assert_eq!(
            detect_container(&[0x1A, 0x45, 0xDF, 0xA3, 0, 0, 0, 0]),
            Container::Matroska
        );
        assert_eq!(detect_container(b"RIFF\x10\x00\x00\x00AVI "), Container::Avi);
        assert_eq!(
            detect_container(&[0x00, 0x00, 0x01, 0xBA, 0x21]),
            Container::ProgramStream
        );
        assert_eq!(detect_container(b"FLV\x01\x05"), Container::Flv);
        assert_eq!(detect_container(b"OggS\x00\x02"), Container::Ogg);
        assert_eq!(detect_container(b"nothing here"), Container::Unknown);
    }

    #[test]
    fn a_transport_stream_is_recognized_by_its_packets() {
        let mut head = vec![0u8; 376];
        head[0] = 0x47;
        head[188] = 0x47;
        assert_eq!(detect_container(&head), Container::TransportStream);
    }

    #[test]
    fn the_legacy_extensions_are_accepted() {
        for name in [
            "movie.mpg", "movie.mpeg", "clip.vob", "movie.m2v", "tape.dv", "capture.m2ts",
            "movie.asf", "movie.wmv", "movie.flv", "movie.ogv", "movie.avi", "movie.mkv",
            "movie.mp4", "movie.mov", "movie.webm", "movie.rmvb", "movie.divx", "movie.3gp",
        ] {
            assert!(accepts(Path::new(name)), "{name} must be accepted");
        }
        assert!(!accepts(Path::new("notes.txt")));
        assert!(!accepts(Path::new("cover.jpg")));
    }

    #[test]
    fn a_base_media_file_states_its_picture_and_sound() {
        let dir = scratch("iso");
        let path = write(&dir, "movie.mp4", &build_iso());
        let info = probe(&path).unwrap();
        assert_eq!(info.container, Container::IsoBaseMedia);
        let video = info.video.expect("the picture track");
        assert_eq!(video.codec, VideoCodec::H264);
        assert_eq!((video.width, video.height), (640, 480));
        assert_eq!(video.fps, Some((30, 1)));
        assert!(info.duration_ms.unwrap() >= 1000);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_matroska_file_states_its_picture_and_sound() {
        let dir = scratch("mkv");
        let path = write(&dir, "movie.mkv", &build_matroska(5000.0));
        let info = probe(&path).unwrap();
        assert_eq!(info.container, Container::Matroska);
        let video = info.video.expect("the picture track");
        assert_eq!(video.codec, VideoCodec::H264);
        assert_eq!((video.width, video.height), (1280, 720));
        assert_eq!(video.interlaced, Some(false));
        let audio = info.audio.expect("the sound track");
        assert_eq!(audio.codec, AudioCodec::Aac);
        assert_eq!(audio.channels, Some(2));
        assert_eq!(info.duration_ms, Some(5000));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_matroska_file_with_eight_byte_ebml_vint_parses_without_panicking() {
        let dir = scratch("mkv-vint8");
        let mut ebml_body = ebml_uint_value(&[0x42, 0x86], 1);
        ebml_body.extend_from_slice(&ebml_element(&[0x42, 0x82], b"matroska"));
        let ebml_hdr = ebml_element(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_body);

        let mut video = ebml_uint_value(&[0xB0], 1920);
        video.extend_from_slice(&ebml_uint_value(&[0xBA], 1080));
        video.extend_from_slice(&ebml_uint_value(&[0x9A], 2));
        let mut video_track = ebml_uint_value(&[0xD7], 1);
        video_track.extend_from_slice(&ebml_uint_value(&[0x83], 1));
        video_track.extend_from_slice(&ebml_uint_value(&[0x23, 0xE3, 0x83], 40_000_000));
        video_track.extend_from_slice(&ebml_element(&[0x86], b"V_MPEG4/ISO/AVC"));
        video_track.extend_from_slice(&ebml_element(&[0xE0], &video));

        let mut sound = ebml_uint_value(&[0x9F], 2);
        sound.extend_from_slice(&ebml_float_value(&[0xB5], 48_000.0));
        let mut audio_track = ebml_uint_value(&[0xD7], 2);
        audio_track.extend_from_slice(&ebml_uint_value(&[0x83], 2));
        audio_track.extend_from_slice(&ebml_element(&[0x86], b"A_AAC"));
        audio_track.extend_from_slice(&ebml_element(&[0xE1], &sound));

        let mut tracks_body = ebml_element(&[0xAE], &video_track);
        tracks_body.extend_from_slice(&ebml_element(&[0xAE], &audio_track));
        let tracks = ebml_element(&[0x16, 0x54, 0xAE, 0x6B], &tracks_body);

        let mut info_body = ebml_uint_value(&[0x2A, 0xD7, 0xB1], 1_000_000);
        // Empty MuxingApp / WritingApp elements precede Duration in Matroska v4.
        info_body.extend_from_slice(&ebml_element(&[0x4D, 0x80], b""));
        info_body.extend_from_slice(&ebml_element(&[0x57, 0x41], b""));
        info_body.extend_from_slice(&ebml_float_value(&[0x44, 0x89], 12_500.0));
        let info_elem = ebml_element(&[0x15, 0x49, 0xA9, 0x66], &info_body);

        let mut segment_payload = Vec::new();
        segment_payload.extend_from_slice(&info_elem);
        segment_payload.extend_from_slice(&tracks);

        // 1. Standard 8-byte finite EBML VINT (first == 0x01) for Segment size.
        let mut finite_vint8 = ebml_hdr.clone();
        finite_vint8.extend_from_slice(&[0x18, 0x53, 0x80, 0x67]);
        let seg_len = segment_payload.len() as u64;
        let mut size_bytes = seg_len.to_be_bytes();
        size_bytes[0] = 0x01;
        finite_vint8.extend_from_slice(&size_bytes);
        finite_vint8.extend_from_slice(&segment_payload);

        let finite_path = write(&dir, "finite-vint8.mkv", &finite_vint8);
        let finite_info = probe(&finite_path).unwrap();
        assert_eq!(finite_info.container, Container::Matroska);
        let v = finite_info.video.expect("video track");
        assert_eq!(v.codec, VideoCodec::H264);
        assert_eq!((v.width, v.height), (1920, 1080));
        assert_eq!(v.fps, Some((1_000_000_000, 40_000_000)));
        let a = finite_info.audio.expect("audio track");
        assert_eq!(a.codec, AudioCodec::Aac);
        assert_eq!(a.channels, Some(2));
        assert_eq!(a.sample_rate, Some(48_000));
        assert_eq!(finite_info.duration_ms, Some(12_500));

        // 2. Standard 8-byte unknown-size EBML VINT (0x01 FF..FF) for Segment size.
        let mut unknown_vint8 = ebml_hdr;
        unknown_vint8.extend_from_slice(&[0x18, 0x53, 0x80, 0x67]);
        unknown_vint8.extend_from_slice(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        unknown_vint8.extend_from_slice(&segment_payload);

        let unknown_path = write(&dir, "unknown-vint8.mkv", &unknown_vint8);
        let unknown_info = probe(&unknown_path).unwrap();
        assert_eq!(unknown_info.container, Container::Matroska);
        let v2 = unknown_info.video.expect("video track for unknown-size segment");
        assert_eq!(v2.codec, VideoCodec::H264);
        assert_eq!((v2.width, v2.height), (1920, 1080));
        let a2 = unknown_info.audio.expect("audio track for unknown-size segment");
        assert_eq!(a2.codec, AudioCodec::Aac);
        assert_eq!(a2.channels, Some(2));
        assert_eq!(unknown_info.duration_ms, Some(12_500));

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_avi_file_states_its_picture_and_sound() {
        let dir = scratch("avi");
        let path = write(&dir, "movie.avi", &build_avi());
        let info = probe(&path).unwrap();
        assert_eq!(info.container, Container::Avi);
        let video = info.video.expect("the picture track");
        assert_eq!(video.codec, VideoCodec::Mjpeg);
        assert_eq!((video.width, video.height), (320, 240));
        assert_eq!(video.fps, Some((25, 1)));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_program_stream_states_its_picture() {
        let dir = scratch("ps");
        let path = write(&dir, "movie.mpg", &build_program_stream());
        let info = probe(&path).unwrap();
        assert_eq!(info.container, Container::ProgramStream);
        let video = info.video.expect("the picture track");
        assert_eq!(video.codec, VideoCodec::Mpeg2);
        assert_eq!((video.width, video.height), (720, 576));
        assert_eq!(video.fps, Some((25, 1)));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_field_picture_stream_is_reported_as_interlaced() {
        let dir = scratch("fields");
        let path = write(&dir, "tape.mpg", &build_field_program_stream());
        let info = probe(&path).unwrap();
        let video = info.video.expect("the picture track");
        assert_eq!(video.interlaced, Some(true));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_flash_file_states_its_picture_and_sound() {
        let dir = scratch("flv");
        let path = write(&dir, "movie.flv", &build_flv());
        let info = probe(&path).unwrap();
        assert_eq!(info.container, Container::Flv);
        assert_eq!(info.video.expect("the picture track").codec, VideoCodec::H264);
        assert_eq!(info.audio.expect("the sound track").codec, AudioCodec::Aac);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tape_capture_is_classified_for_restoration() {
        let dir = scratch("vhs");
        let path = write(&dir, "tape.mpg", &build_field_program_stream());
        let info = probe(&path).unwrap();
        let restoration = classify(&info);
        assert_eq!(restoration.era, Some(SourceEra::AnalogBroadcast));
        assert!(restoration.issues.contains(&SignalIssue::Interlaced));
        assert!(restoration.issues.contains(&SignalIssue::TapeFields));
        assert!(restoration.issues.contains(&SignalIssue::LowResolution));
        assert!(restoration.steps.contains(&RestorationStep::Deinterlace));
        assert!(restoration.steps.contains(&RestorationStep::RemoveHeadBand));
        assert!(restoration.steps.contains(&RestorationStep::Resize));
        assert!(restoration.needed());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_digital_tape_capture_is_classified_as_a_tape() {
        let info = MediaInfo {
            container: Container::Avi,
            video: Some(VideoTrack {
                codec: VideoCodec::Dv,
                width: 720,
                height: 480,
                fps: Some((30000, 1001)),
                interlaced: Some(true),
            }),
            audio: Some(AudioTrack {
                codec: AudioCodec::Pcm,
                sample_rate: Some(48000),
                channels: Some(2),
            }),
            duration_ms: Some(60_000),
            size_bytes: 0,
        };
        let restoration = classify(&info);
        assert_eq!(restoration.era, Some(SourceEra::AnalogTape));
        assert!(restoration.issues.contains(&SignalIssue::TapeFormat));
        assert!(restoration.steps.contains(&RestorationStep::RemoveHeadBand));
    }

    #[test]
    fn a_modern_file_needs_no_repair() {
        let info = MediaInfo {
            container: Container::IsoBaseMedia,
            video: Some(VideoTrack {
                codec: VideoCodec::Hevc,
                width: 3840,
                height: 2160,
                fps: Some((24000, 1001)),
                interlaced: Some(false),
            }),
            audio: Some(AudioTrack {
                codec: AudioCodec::Aac,
                sample_rate: Some(48000),
                channels: Some(6),
            }),
            duration_ms: Some(120_000),
            size_bytes: 4_000_000_000,
        };
        let restoration = classify(&info);
        assert_eq!(restoration.era, Some(SourceEra::Modern));
        assert!(!restoration.needed());
    }

    #[test]
    fn a_survey_reads_a_folder_and_groups_it_into_batches() {
        let dir = scratch("scan");
        let sub = dir.join("tapes");
        fs::create_dir_all(&sub).unwrap();
        write(&dir, "one.mkv", &build_matroska(5000.0));
        write(&sub, "two.mkv", &build_matroska(9000.0));
        write(&dir, "notes.txt", b"not media");
        let intake = scan(&dir, &ScanOptions::default()).unwrap();
        assert_eq!(intake.entries.len(), 2);
        assert_eq!(intake.batches.len(), 2);
        assert_eq!(intake.scanned, 3);
        assert!(intake.entries.iter().all(|e| e.state == EntryState::Ready));
        let paths: Vec<String> = intake
            .entries
            .iter()
            .map(|e| e.path.display().to_string())
            .collect();
        assert_eq!(paths[0], dir.join("one.mkv").display().to_string());
        assert_eq!(paths[1], sub.join("two.mkv").display().to_string());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_survey_finds_the_same_content_twice() {
        let dir = scratch("dupe");
        let data = build_matroska(5000.0);
        write(&dir, "one.mkv", &data);
        write(&dir, "copy.mkv", &data);
        let intake = scan(&dir, &ScanOptions::default()).unwrap();
        assert_eq!(intake.entries.len(), 2);
        assert_eq!(intake.entries[0].state, EntryState::Ready);
        assert_eq!(intake.entries[1].state, EntryState::Duplicate);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_folder_that_is_not_there_is_reported() {
        let dir = scratch("gone");
        let missing = dir.join("nowhere");
        assert!(scan(&missing, &ScanOptions::default()).is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_file_that_is_not_media_is_rejected_with_a_reason() {
        let dir = scratch("junk");
        write(&dir, "broken.mkv", b"this is not a media file at all");
        let intake = scan(&dir, &ScanOptions::default()).unwrap();
        assert_eq!(intake.entries.len(), 1);
        assert_eq!(intake.entries[0].state, EntryState::Rejected);
        assert!(!intake.entries[0].note.is_empty());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_survey_can_stay_inside_the_folder_it_was_given() {
        let dir = scratch("depth");
        let deep = dir.join("a").join("b");
        fs::create_dir_all(&deep).unwrap();
        write(&dir, "one.mkv", &build_matroska(5000.0));
        write(&deep, "two.mkv", &build_matroska(5000.0));
        let mut options = ScanOptions::default();
        options.recursive = false;
        let intake = scan(&dir, &options).unwrap();
        assert_eq!(intake.entries.len(), 1);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_survey_can_refuse_an_extension() {
        let dir = scratch("filter");
        write(&dir, "one.mkv", &build_matroska(5000.0));
        write(&dir, "two.avi", &build_avi());
        let mut options = ScanOptions::default();
        options.include = vec!["avi".to_owned()];
        let intake = scan(&dir, &options).unwrap();
        assert_eq!(intake.entries.len(), 1);
        assert!(intake.entries[0].path.ends_with("two.avi"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_fingerprint_separates_different_content() {
        let dir = scratch("print");
        let one = write(&dir, "one.bin", b"first content");
        let two = write(&dir, "two.bin", b"other content");
        assert_ne!(fingerprint(&one).unwrap(), fingerprint(&two).unwrap());
        assert_eq!(fingerprint(&one).unwrap(), fingerprint(&one).unwrap());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_report_names_the_queue_and_the_restoration_work() {
        let dir = scratch("report");
        write(&dir, "one.mkv", &build_matroska(5000.0));
        let intake = scan(&dir, &ScanOptions::default()).unwrap();
        let report = report(&intake);
        assert_eq!(report["files"], 1);
        assert_eq!(report["ready"], 1);
        assert_eq!(report["rejected"], 0);
        assert_eq!(report["entries"][0]["container"], "matroska");
        assert!(report["entries"][0]["video"]["codec"].is_string());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_command_line_surveys_a_folder() {
        let dir = scratch("cli");
        write(&dir, "one.mkv", &build_matroska(5000.0));
        let args = vec![
            "disc-library".to_owned(),
            "--intake".to_owned(),
            dir.display().to_string(),
        ];
        let text = request(&args).unwrap().unwrap();
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["action"], "scan");
        assert_eq!(value["source"][0], dir.display().to_string());
        let survey = operation(&value).unwrap();
        assert_eq!(survey["files"], 1);
        assert!(request(&["disc-library".to_owned()]).unwrap().is_none());
        fs::remove_dir_all(&dir).ok();
    }

    // --- fixtures -------------------------------------------------------

    fn box_header(kind: &str, size: usize) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(size as u32).to_be_bytes());
        out.extend_from_slice(kind.as_bytes());
        out
    }

    /// Build a box whose declared size matches its payload.
    fn box_of(kind: &str, payload: &[u8]) -> Vec<u8> {
        let mut out = box_header(kind, payload.len() + 8);
        out.extend_from_slice(payload);
        out
    }

    fn build_iso() -> Vec<u8> {
        let mut ftyp_body = Vec::new();
        ftyp_body.extend_from_slice(b"isom");
        ftyp_body.extend_from_slice(&[0, 0, 2, 0]);
        ftyp_body.extend_from_slice(b"isomiso2avc1mp41");

        let mut mvhd_body = Vec::new();
        mvhd_body.push(0);
        mvhd_body.extend_from_slice(&[0, 0, 0]);
        mvhd_body.extend_from_slice(&0u32.to_be_bytes());
        mvhd_body.extend_from_slice(&0u32.to_be_bytes());
        mvhd_body.extend_from_slice(&1000u32.to_be_bytes());
        mvhd_body.extend_from_slice(&2000u32.to_be_bytes());

        let mut tkhd_body = Vec::new();
        tkhd_body.push(0);
        tkhd_body.extend_from_slice(&[0, 0, 0]);
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&1u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        tkhd_body.extend_from_slice(&2000u32.to_be_bytes());
        tkhd_body.extend_from_slice(&[0u8; 16]);
        tkhd_body.extend_from_slice(&[0u8; 36]);
        tkhd_body.extend_from_slice(&(640u32 << 16).to_be_bytes());
        tkhd_body.extend_from_slice(&(480u32 << 16).to_be_bytes());

        let mut mdhd_body = Vec::new();
        mdhd_body.push(0);
        mdhd_body.extend_from_slice(&[0, 0, 0]);
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        mdhd_body.extend_from_slice(&30000u32.to_be_bytes());
        mdhd_body.extend_from_slice(&60000u32.to_be_bytes());
        mdhd_body.extend_from_slice(&[0, 0]);

        let mut hdlr_body = Vec::new();
        hdlr_body.push(0);
        hdlr_body.extend_from_slice(&[0, 0, 0]);
        hdlr_body.extend_from_slice(&0u32.to_be_bytes());
        hdlr_body.extend_from_slice(b"vide");
        hdlr_body.extend_from_slice(&[0u8; 12]);

        let mut stsd_body = Vec::new();
        stsd_body.push(0);
        stsd_body.extend_from_slice(&[0, 0, 0]);
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&16u32.to_be_bytes());
        stsd_body.extend_from_slice(b"avc1");
        stsd_body.extend_from_slice(&[0u8; 8]);

        let mut stts_body = Vec::new();
        stts_body.push(0);
        stts_body.extend_from_slice(&[0, 0, 0]);
        stts_body.extend_from_slice(&1u32.to_be_bytes());
        stts_body.extend_from_slice(&60u32.to_be_bytes());
        stts_body.extend_from_slice(&1000u32.to_be_bytes());

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&box_of("stsd", &stsd_body));
        stbl_body.extend_from_slice(&box_of("stts", &stts_body));

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&box_of("stbl", &stbl_body));

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&box_of("mdhd", &mdhd_body));
        mdia_body.extend_from_slice(&box_of("hdlr", &hdlr_body));
        mdia_body.extend_from_slice(&box_of("minf", &minf_body));

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&box_of("tkhd", &tkhd_body));
        trak_body.extend_from_slice(&box_of("mdia", &mdia_body));

        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&box_of("mvhd", &mvhd_body));
        moov_body.extend_from_slice(&box_of("trak", &trak_body));

        let mut out = Vec::new();
        out.extend_from_slice(&box_of("ftyp", &ftyp_body));
        out.extend_from_slice(&box_of("moov", &moov_body));
        out
    }

    fn ebml_element(id: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(id);
        let size = payload.len();
        if size < 0x7F {
            out.push(0x80 | size as u8);
        } else if size < 0x3FFF {
            out.push(0x40 | (size >> 8) as u8);
            out.push(size as u8);
        } else {
            out.push(0x20 | (size >> 16) as u8);
            out.push((size >> 8) as u8);
            out.push(size as u8);
        }
        out.extend_from_slice(payload);
        out
    }

    fn ebml_uint_value(id: &[u8], value: u64) -> Vec<u8> {
        let bytes = value.to_be_bytes();
        let first = bytes
            .iter()
            .position(|b| *b != 0)
            .unwrap_or(7);
        ebml_element(id, &bytes[first..])
    }

    fn ebml_float_value(id: &[u8], value: f64) -> Vec<u8> {
        ebml_element(id, &value.to_be_bytes())
    }

    fn build_matroska(duration: f64) -> Vec<u8> {
        let mut header = ebml_element(&[0x1A, 0x45, 0xDF, 0xA3], &[0u8; 8]);
        header.extend_from_slice(&ebml_element(&[0x42, 0x82], b"matroska"));

        let mut video = ebml_uint_value(&[0xB0], 1280);
        video.extend_from_slice(&ebml_uint_value(&[0xBA], 720));
        video.extend_from_slice(&ebml_uint_value(&[0x9A], 2));
        video.extend_from_slice(&ebml_uint_value(&[0x23, 0xE3, 0x83], 41_666_667));
        let video_entry = ebml_element(&[0xE0], &video);

        let mut sound = ebml_uint_value(&[0x9F], 2);
        sound.extend_from_slice(&ebml_float_value(&[0xB5], 48000.0));
        let sound_entry = ebml_element(&[0xE1], &sound);

        let mut track = ebml_uint_value(&[0xD7], 1);
        track.extend_from_slice(&ebml_uint_value(&[0x73, 0xC5], 1));
        track.extend_from_slice(&ebml_uint_value(&[0x83], 1));
        track.extend_from_slice(&ebml_element(&[0x86], b"V_MPEG4/ISO/AVC"));
        track.extend_from_slice(&video_entry);
        let video_track = ebml_element(&[0xAE], &track);

        let mut sound_track = ebml_uint_value(&[0xD7], 2);
        sound_track.extend_from_slice(&ebml_uint_value(&[0x73, 0xC5], 2));
        sound_track.extend_from_slice(&ebml_uint_value(&[0x83], 2));
        sound_track.extend_from_slice(&ebml_element(&[0x86], b"A_AAC"));
        sound_track.extend_from_slice(&sound_entry);
        let audio_track = ebml_element(&[0xAE], &sound_track);

        let mut tracks = Vec::new();
        tracks.extend_from_slice(&video_track);
        tracks.extend_from_slice(&audio_track);
        let tracks = ebml_element(&[0x16, 0x54, 0xAE, 0x6B], &tracks);

        let mut info = ebml_uint_value(&[0x2A, 0xD7, 0xB1], 1_000_000);
        info.extend_from_slice(&ebml_float_value(&[0x44, 0x89], duration));
        let info = ebml_element(&[0x15, 0x49, 0xA9, 0x66], &info);

        let mut segment = Vec::new();
        segment.extend_from_slice(&info);
        segment.extend_from_slice(&tracks);
        let segment = ebml_element(&[0x18, 0x53, 0x80, 0x67], &segment);

        let mut out = header;
        out.extend_from_slice(&segment);
        out
    }

    fn riff_chunk(kind: &str, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(kind.as_bytes());
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    fn build_avi() -> Vec<u8> {
        let mut avih = Vec::new();
        avih.extend_from_slice(&40_000u32.to_be_bytes());
        avih.extend_from_slice(&1000u32.to_be_bytes());
        avih.extend_from_slice(&0u32.to_be_bytes());
        avih.extend_from_slice(&0u32.to_be_bytes());
        avih.extend_from_slice(&100u32.to_be_bytes());
        avih.extend_from_slice(&0u32.to_be_bytes());
        avih.extend_from_slice(&2u32.to_be_bytes());
        avih.extend_from_slice(&0u32.to_be_bytes());
        avih.extend_from_slice(&320u32.to_be_bytes());
        avih.extend_from_slice(&240u32.to_be_bytes());
        avih.extend_from_slice(&[0u8; 16]);

        let mut strh = Vec::new();
        strh.extend_from_slice(b"vids");
        strh.extend_from_slice(b"MJPG");
        strh.extend_from_slice(&0u32.to_be_bytes());
        strh.extend_from_slice(&0u16.to_be_bytes());
        strh.extend_from_slice(&0u16.to_be_bytes());
        strh.extend_from_slice(&0u32.to_be_bytes());
        strh.extend_from_slice(&1u32.to_be_bytes());
        strh.extend_from_slice(&25u32.to_be_bytes());
        strh.extend_from_slice(&0u32.to_be_bytes());
        strh.extend_from_slice(&100u32.to_be_bytes());
        strh.extend_from_slice(&[0u8; 24]);

        let mut strf = Vec::new();
        strf.extend_from_slice(&40u32.to_be_bytes());
        strf.extend_from_slice(&320i32.to_be_bytes());
        strf.extend_from_slice(&240i32.to_be_bytes());
        strf.extend_from_slice(&1u16.to_be_bytes());
        strf.extend_from_slice(&24u16.to_be_bytes());
        strf.extend_from_slice(b"MJPG");
        strf.extend_from_slice(&[0u8; 16]);

        let mut strl = riff_chunk("strh", &strh);
        strl.extend_from_slice(&riff_chunk("strf", &strf));
        let strl = riff_chunk("LIST", &{
            let mut body = b"strl".to_vec();
            body.extend_from_slice(&strl);
            body
        });
        let mut hdrl_body = b"hdrl".to_vec();
        hdrl_body.extend_from_slice(&riff_chunk("avih", &avih));
        hdrl_body.extend_from_slice(&strl);
        let hdrl = riff_chunk("LIST", &hdrl_body);

        let mut body = b"AVI ".to_vec();
        body.extend_from_slice(&hdrl);
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// A second generation sequence header: twelve bits of width, twelve of
    /// height, four of aspect, four of frame rate, then the rate and buffer
    /// fields with their marker bits.
    fn mpeg2_sequence_header(width: u16, height: u16, rate_code: u8) -> Vec<u8> {
        let mut out = vec![0x00, 0x00, 0x01, 0xB3];
        out.push((width >> 4) as u8);
        out.push((((width & 0x0F) << 4) | (height >> 8)) as u8);
        out.push((height >> 4) as u8);
        out.push((((height & 0x0F) << 4) | 0x01) as u8);
        out.push(rate_code << 4);
        out.push(0x00);
        out.push(0x04);
        out.push(0x00);
        out.push(0x01);
        out.push(0x00);
        out
    }

    /// A pack header of the second generation: ten bytes after the start
    /// code, with no stuffing bytes.
    fn program_pack() -> Vec<u8> {
        let mut out = vec![0x00, 0x00, 0x01, 0xBA];
        out.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00, 0x00, 0x03, 0xF8]);
        out
    }

    fn program_video_packet(payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x00, 0x00, 0x01, 0xE0];
        out.extend_from_slice(&((payload.len() + 3) as u16).to_be_bytes());
        out.extend_from_slice(&[0x80, 0x00, 0x00]);
        out.extend_from_slice(payload);
        out
    }

    fn program_audio_packet(payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x00, 0x00, 0x01, 0xC0];
        out.extend_from_slice(&((payload.len() + 3) as u16).to_be_bytes());
        out.extend_from_slice(&[0x80, 0x00, 0x00]);
        out.extend_from_slice(payload);
        out
    }

    /// A layer two audio frame header at forty-eight kilohertz in one
    /// channel, which is what a tape transfer carries.
    fn mpeg2_audio_frame() -> Vec<u8> {
        vec![0xFF, 0xFC, 0x84, 0xC0]
    }

    fn build_program_stream() -> Vec<u8> {
        let mut out = program_pack();
        let mut payload = mpeg2_sequence_header(720, 576, 3);
        // One frame picture.
        payload.extend_from_slice(&[0x00, 0x00, 0x01, 0x00]);
        payload.extend_from_slice(&[0x08, 0x00, 0x00, 0x00, 0xC0]);
        out.extend_from_slice(&program_video_packet(&payload));
        out
    }

    fn build_field_program_stream() -> Vec<u8> {
        let mut out = program_pack();
        let mut payload = mpeg2_sequence_header(720, 576, 3);
        // Eight field pictures.
        for _ in 0..8 {
            payload.extend_from_slice(&[0x00, 0x00, 0x01, 0x00]);
            payload.extend_from_slice(&[0x08, 0x00, 0x00, 0x00, 0x80]);
        }
        out.extend_from_slice(&program_video_packet(&payload));
        out.extend_from_slice(&program_audio_packet(&mpeg2_audio_frame()));
        out
    }

    fn build_flv() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"FLV\x01\x05");
        out.extend_from_slice(&9u32.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        let video = vec![0x17, 0x01, 0x00, 0x02, 0x00, 0x02, 0x00];
        out.push(9);
        out.extend_from_slice(&(video.len() as u32).to_be_bytes()[1..]);
        // Timestamp, its extension and the stream number.
        out.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0]);
        out.extend_from_slice(&video);
        let audio = vec![0xAF, 0x00, 0x12, 0x10];
        out.extend_from_slice(&0u32.to_be_bytes());
        out.push(8);
        out.extend_from_slice(&(audio.len() as u32).to_be_bytes()[1..]);
        out.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0]);
        out.extend_from_slice(&audio);
        out
    }
}

