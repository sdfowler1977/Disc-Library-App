//! Owned reading of the older containers and codecs the library still holds.
//!
//! The library carries VHS captures, Bink videos, Flash files, DV footage and
//! the DivX-era movies that came on discs. None of them is refused by name.
//! Each one is recognised from its own bytes and its header is read, so the
//! pipeline knows the geometry, the frame rate and the codec before it
//! decides what it can do with the file.
//!
//! The header layouts are the ones the formats publish. A header that does
//! not hold what the layout says is reported as it was found rather than
//! guessed at, so a file that is not the format it was taken for is never
//! described as though it were.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use super::source::Info;

type R<T> = Result<T, String>;

/// The older containers and codecs this module can recognise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Legacy {
    /// A Bink video, first generation.
    Bink1,
    /// A Bink video, second generation.
    Bink2,
    /// A Smacker video.
    Smacker,
    /// A Flash video file.
    Flv,
    /// A DV frame stream.
    Dv,
    /// An Amiga CDXL interleaved video stream.
    Cdxl,
}

/// Read the first bytes of a file.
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

/// A whole number held in four little-endian bytes.
fn le32(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Recognise an older container from its first bytes.
pub fn detect(head: &[u8]) -> Option<Legacy> {
    if head.len() >= 4 && &head[..3] == b"BIK" {
        return Some(Legacy::Bink1);
    }
    if head.len() >= 4 && &head[..3] == b"KB2" {
        return Some(Legacy::Bink2);
    }
    if head.len() >= 4 && (&head[..3] == b"SMK") {
        return Some(Legacy::Smacker);
    }
    if head.len() >= 3 && &head[..3] == b"FLV" {
        return Some(Legacy::Flv);
    }
    if head.len() >= 3 && head[0] == 0x1F && head[1] == 0x07 {
        return Some(Legacy::Dv);
    }
    None
}

/// True when the elementary stream carries a sequence extension.
///
/// The second generation of the MPEG format adds an extension to the
/// sequence header. The first generation does not, so the presence of the
/// extension is what tells the two apart.
pub fn has_sequence_extension(window: &[u8]) -> bool {
    let Some(at) = window
        .windows(4)
        .position(|w| w == [0x00, 0x00, 0x01, 0xB3])
    else {
        return false;
    };
    // The sequence header is twelve bytes long, so the next start code
    // begins right after it.
    let rest = &window[(at + 12).min(window.len())..];
    rest.windows(4)
        .find(|w| w[0] == 0 && w[1] == 0 && w[2] == 1)
        .is_some_and(|w| w[3] == 0xB5)
}

/// The frame rate a header holds.
///
/// The older containers hold the frame rate either as frames in a second or
/// as tenths of a frame in a second. A number that is too large to be a
/// frame rate in frames is read as tenths.
fn frame_rate(raw: u32) -> (u32, u32) {
    if raw == 0 {
        return (25, 1);
    }
    if raw >= 100 && raw % 10 == 0 {
        return (raw / 10, 1);
    }
    (raw, 1)
}

/// Read what a Bink video holds.
///
/// The header names the file, gives its length, the number of pictures it
/// holds, the size of the pictures and the rate they were made at.
pub fn probe_bink(path: &Path) -> R<Info> {
    let bytes = head(path, 64)?;
    if bytes.len() < 28 {
        return Err("The Bink file has no header".into());
    }
    let second_generation = &bytes[..3] == b"KB2";
    let (width, height, frames, fps) = if second_generation {
        (
            le32(&bytes, 8).unwrap_or(0),
            le32(&bytes, 12).unwrap_or(0),
            le32(&bytes, 16).unwrap_or(0),
            le32(&bytes, 20).unwrap_or(0),
        )
    } else {
        (
            le32(&bytes, 12).unwrap_or(0),
            le32(&bytes, 16).unwrap_or(0),
            le32(&bytes, 8).unwrap_or(0),
            le32(&bytes, 20).unwrap_or(0),
        )
    };
    let fps = frame_rate(fps);
    let ticks = if fps.0 > 0 {
        (u64::from(frames) * 10_000_000) / u64::from(fps.0)
    } else {
        0
    };
    Ok(Info {
        size: (width, height),
        par: (1, 1),
        fps,
        ticks,
        video: super::source::VIDEO_BINK,
        audio: 0,
    })
}

/// Read what a Smacker video holds.
///
/// The header gives the size of the pictures, how many there are and the
/// rate they were made at.
pub fn probe_smacker(path: &Path) -> R<Info> {
    let bytes = head(path, 64)?;
    if bytes.len() < 20 {
        return Err("The Smacker file has no header".into());
    }
    let width = le32(&bytes, 4).unwrap_or(0);
    let height = le32(&bytes, 8).unwrap_or(0);
    let frames = le32(&bytes, 12).unwrap_or(0);
    let fps = frame_rate(le32(&bytes, 16).unwrap_or(0));
    let ticks = if fps.0 > 0 {
        (u64::from(frames) * 10_000_000) / u64::from(fps.0)
    } else {
        0
    };
    Ok(Info {
        size: (width, height),
        par: (1, 1),
        fps,
        ticks,
        video: super::source::VIDEO_SMACKER,
        audio: 0,
    })
}

/// A whole number held in four big-endian bytes.
fn be32(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at + 4)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// The video tag of a Flash file.
///
/// A Flash file holds a series of tags. The first video tag says which
/// codec the pictures are in and carries the start of the picture data.
fn first_video_tag(bytes: &[u8]) -> Option<(u8, &[u8])> {
    if bytes.len() < 9 || &bytes[..3] != b"FLV" {
        return None;
    }
    let header_size = be32(bytes, 5)? as usize;
    // The header is followed by the size of the tag before it, and then the
    // first tag.
    let mut at = header_size.max(9) + 4;
    while at + 11 <= bytes.len() {
        let tag_type = bytes[at];
        let size = (usize::from(bytes[at + 1]) << 16)
            | (usize::from(bytes[at + 2]) << 8)
            | usize::from(bytes[at + 3]);
        let data = at + 11;
        if data + size > bytes.len() {
            return None;
        }
        if tag_type == 9 {
            let payload = &bytes[data..data + size];
            let codec = *payload.first()? & 0x0F;
            return Some((codec, payload));
        }
        at = data + size;
        if at + 4 <= bytes.len()
            && be32(bytes, at).map(|n| n as usize) == Some(11usize.saturating_add(size))
        {
            at += 4;
        }
    }
    None
}

/// Read what a Flash file holds.
///
/// The header gives the size of the pictures when the pictures are in the
/// format that carries its size, and the tag that follows says which codec
/// the pictures are in.
pub fn probe_flv(path: &Path) -> R<Info> {
    let bytes = head(path, 1024 * 1024)?;
    let Some((codec, payload)) = first_video_tag(&bytes) else {
        return Err("The Flash file holds no video".into());
    };
    let (width, height) = if codec == 7 {
        // The pictures are in the format that carries its own size in the
        // configuration record that comes first.
        avc_size(payload).unwrap_or((0, 0))
    } else {
        (0, 0)
    };
    let video = match codec {
        2 => super::source::VIDEO_H263,
        4 | 5 | 6 => super::source::VIDEO_VP6,
        7 => super::source::VIDEO_H264,
        _ => super::source::VIDEO_FLV,
    };
    Ok(Info {
        size: (width, height),
        par: (1, 1),
        fps: (25, 1),
        ticks: 0,
        video,
        audio: 0,
    })
}

/// The size of the pictures in an advanced video coding configuration record.
fn avc_size(payload: &[u8]) -> Option<(u32, u32)> {
    // Standard FLV AVC sequence header: [frame|7, 0, cto(3), avcC...]
    if payload.len() >= 15 && (payload[0] & 0x0F) == 7 && payload[1] == 0 {
        let record = &payload[5..];
        if record.len() >= 10 && record[0] == 1 && (record[5] & 0x1F) > 0 {
            let len = usize::from(u16::from_be_bytes([record[6], record[7]]));
            if let Some(sps) = record.get(8..8 + len) {
                if let Ok(dec) = super::h264::BaselineH264Decoder::from_avcc(record) {
                    if dec.width() > 0 && dec.height() > 0 {
                        return Some((dec.width() as u32, dec.height() as u32));
                    }
                }
                let _ = sps;
            }
        }
    }
    if payload.len() < 6 {
        return None;
    }
    let length = usize::from(u16::from_be_bytes([payload[4], payload[5]]));
    let sps = payload.get(6..6 + length)?;
    // The size of the pictures is in the sequence parameter set, in the two
    // fields that follow the identifier.
    if sps.len() < 4 {
        return None;
    }
    let width = ((u32::from(sps[1]) & 0x0F) << 8) | u32::from(sps[2]);
    let height = ((u32::from(sps[3]) & 0x0F) << 8) | u32::from(sps[4.min(sps.len() - 1)]);
    Some((width, height))
}

/// Read what a DV frame stream holds.
///
/// The frame header says whether the stream was made for the television
/// system of one country or the other, which sets the frame rate and the
/// size of the pictures.
pub fn probe_dv(path: &Path) -> R<Info> {
    let bytes = head(path, 4)?;
    if bytes.len() < 3 {
        return Err("The DV file has no frame header".into());
    }
    let id = bytes[2];
    // The top two bits of the header say which television system the stream
    // was made for.
    let pal = id & 0xC0 == 0x40;
    let (width, height, fps) = if pal {
        (720, 576, 25)
    } else {
        (720, 480, 30)
    };
    Ok(Info {
        size: (width, height),
        par: (1, 1),
        fps: (fps, 1),
        ticks: 0,
        video: super::source::VIDEO_DV,
        audio: 0,
    })
}

/// Read what a bare MPEG-1 video elementary stream holds.
///
/// The sequence header gives the size of the pictures and the rate they were
/// made at, exactly as it does for the second generation of the format.
pub fn probe_mpeg1(path: &Path) -> R<Info> {
    let window = head(path, 256 * 1024)?;
    let Some(sequence) = super::mpeg2::find_sequence_header(&window) else {
        return Err("The MPEG-1 stream has no sequence header".into());
    };
    Ok(Info {
        size: (sequence.width as u32, sequence.height as u32),
        par: (1, 1),
        fps: (sequence.frame_rate_num, sequence.frame_rate_den),
        ticks: 0,
        video: super::source::VIDEO_MPEG1,
        audio: 0,
    })
}

/// Read what an Amiga CDXL video stream holds.
pub fn probe_cdxl(path: &Path) -> R<Info> {
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
    let container = crate::cdxl::parse(&bytes)?;
    let timing = crate::cdxl::resolve_timing(&container, None, None)?;
    let ticks = u64::from(timing.duration_ms).saturating_mul(10_000);
    Ok(Info {
        size: (u32::from(container.width), u32::from(container.height)),
        par: (1, 1),
        fps: timing.fps,
        ticks,
        video: super::source::VIDEO_CDXL,
        audio: if container.has_audio {
            super::source::AUDIO_PCM
        } else {
            0
        },
    })
}

/// Detect an Amiga CDXL file by verifying its PAN chunk chain on disk.
pub fn detect_cdxl_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let file_len = meta.len();
    if file_len < crate::cdxl::HEADER_SIZE as u64 {
        return false;
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut first_hdr = [0u8; crate::cdxl::HEADER_SIZE];
    if file.read_exact(&mut first_hdr).is_err() {
        return false;
    }
    let file_type = first_hdr[0];
    if file_type > 2 {
        return false;
    }
    let info = first_hdr[1];
    let encoding = info & 0x07;
    if encoding > 2 {
        return false;
    }
    let pixel_format = info & 0xE0;
    if !matches!(pixel_format, 0x00 | 0x20 | 0x40 | 0x80 | 0xC0) {
        return false;
    }
    let current_size = u32::from_be_bytes([first_hdr[2], first_hdr[3], first_hdr[4], first_hdr[5]]);
    let prev_size = u32::from_be_bytes([first_hdr[6], first_hdr[7], first_hdr[8], first_hdr[9]]);
    let width = u16::from_be_bytes([first_hdr[14], first_hdr[15]]);
    let height = u16::from_be_bytes([first_hdr[16], first_hdr[17]]);
    let bpp = first_hdr[19];
    let palette_size = u16::from_be_bytes([first_hdr[20], first_hdr[21]]);
    let audio_size = u16::from_be_bytes([first_hdr[22], first_hdr[23]]);
    if prev_size != 0 || current_size < 32 || u64::from(current_size) > file_len || width == 0 || height == 0 {
        return false;
    }
    let channels = if (info & 0x10) != 0 { 2u64 } else { 1u64 };
    let video_bytes = match pixel_format {
        0x00 | 0x80 => {
            if bpp > 8 {
                return false;
            }
            let row = (u64::from(width) + 15) / 16 * 2;
            row.saturating_mul(u64::from(height)).saturating_mul(u64::from(bpp))
        }
        0x20 | 0x40 | 0xC0 => {
            if !matches!(bpp, 0 | 8 | 24) {
                return false;
            }
            u64::from(width)
                .saturating_mul(u64::from(height))
                .saturating_mul(u64::from(bpp / 8))
        }
        _ => return false,
    };
    let min_chunk = 32u64
        .saturating_add(u64::from(palette_size))
        .saturating_add(video_bytes)
        .saturating_add(u64::from(audio_size).saturating_mul(channels));
    if min_chunk > u64::from(current_size) {
        return false;
    }
    if u64::from(current_size) == file_len {
        if file_type == 1 && (first_hdr[18] != 0 || first_hdr[24..32].iter().any(|&b| b != 0)) {
            return false;
        }
        return bpp > 0 || audio_size > 0;
    }
    // Multi-frame stream: verify second chunk header links back to chunk 0.
    use std::io::{Seek, SeekFrom};
    if file.seek(SeekFrom::Start(u64::from(current_size))).is_err() {
        return false;
    }
    let mut second_hdr = [0u8; crate::cdxl::HEADER_SIZE];
    if file.read_exact(&mut second_hdr).is_err() {
        return false;
    }
    let s_type = second_hdr[0];
    let s_cur = u32::from_be_bytes([second_hdr[2], second_hdr[3], second_hdr[4], second_hdr[5]]);
    let s_prev = u32::from_be_bytes([second_hdr[6], second_hdr[7], second_hdr[8], second_hdr[9]]);
    let s_w = u16::from_be_bytes([second_hdr[14], second_hdr[15]]);
    let s_h = u16::from_be_bytes([second_hdr[16], second_hdr[17]]);
    s_type <= 2
        && s_prev == current_size
        && s_cur >= 32
        && u64::from(current_size).saturating_add(u64::from(s_cur)) <= file_len
        && s_w == width
        && s_h == height
}

/// Read what an older source holds.
pub fn probe(path: &Path) -> R<Info> {
    let bytes = head(path, 64)?;
    match detect(&bytes) {
        Some(Legacy::Bink1) | Some(Legacy::Bink2) => probe_bink(path),
        Some(Legacy::Smacker) => probe_smacker(path),
        Some(Legacy::Flv) => probe_flv(path),
        Some(Legacy::Dv) => probe_dv(path),
        Some(Legacy::Cdxl) => probe_cdxl(path),
        None if detect_cdxl_file(path) => probe_cdxl(path),
        None => Err("The source is not one of the older formats".into()),
    }
}
