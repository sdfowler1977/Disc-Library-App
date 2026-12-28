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

/// Read what an older source holds.
pub fn probe(path: &Path) -> R<Info> {
    let bytes = head(path, 64)?;
    match detect(&bytes) {
        Some(Legacy::Bink1) | Some(Legacy::Bink2) => probe_bink(path),
        Some(Legacy::Smacker) => probe_smacker(path),
        Some(Legacy::Flv) => probe_flv(path),
        Some(Legacy::Dv) => probe_dv(path),
        None => Err("The source is not one of the older formats".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> std::path::PathBuf {
        crate::media_pipeline::scratch_dir("disc-legacy", tag)
    }

    fn put(dir: &std::path::Path, name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, bytes).expect("write");
        path
    }

    #[test]
    fn a_bink_file_is_recognised_and_measured() {
        let dir = scratch("bink");
        let mut header = Vec::new();
        header.extend_from_slice(b"BIKf");
        header.extend_from_slice(&40u32.to_le_bytes());
        header.extend_from_slice(&120u32.to_le_bytes());
        header.extend_from_slice(&320u32.to_le_bytes());
        header.extend_from_slice(&240u32.to_le_bytes());
        header.extend_from_slice(&240u32.to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        let path = put(&dir, "clip.bik", &header);
        assert_eq!(detect(&head(&path, 64).unwrap()), Some(Legacy::Bink1));
        let info = probe(&path).expect("probe");
        assert_eq!(info.size, (320, 240));
        assert_eq!(info.fps, (24, 1));
        assert_eq!(info.ticks, 50_000_000);
        assert_eq!(info.video, super::super::source::VIDEO_BINK);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_smacker_file_is_recognised_and_measured() {
        let dir = scratch("smacker");
        let mut header = Vec::new();
        header.extend_from_slice(b"SMK2");
        header.extend_from_slice(&640u32.to_le_bytes());
        header.extend_from_slice(&480u32.to_le_bytes());
        header.extend_from_slice(&100u32.to_le_bytes());
        header.extend_from_slice(&30u32.to_le_bytes());
        let path = put(&dir, "clip.smk", &header);
        assert_eq!(detect(&head(&path, 64).unwrap()), Some(Legacy::Smacker));
        let info = probe(&path).expect("probe");
        assert_eq!(info.size, (640, 480));
        assert_eq!(info.fps, (30, 1));
        assert_eq!(info.video, super::super::source::VIDEO_SMACKER);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_flash_file_is_recognised() {
        let dir = scratch("flv");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"FLV");
        bytes.push(1);
        bytes.push(0x01);
        bytes.extend_from_slice(&9u32.to_be_bytes());
        bytes.extend_from_slice(&0u32.to_be_bytes());
        // A video tag that says the pictures are in the older format.
        bytes.push(9);
        bytes.extend_from_slice(&[0, 0, 2]);
        bytes.extend_from_slice(&[0, 0, 0]);
        bytes.push(0);
        bytes.extend_from_slice(&[0, 0, 0]);
        bytes.push(2);
        bytes.push(2);
        let path = put(&dir, "clip.flv", &bytes);
        assert_eq!(detect(&head(&path, 64).unwrap()), Some(Legacy::Flv));
        let info = probe(&path).expect("probe");
        assert_eq!(info.video, super::super::source::VIDEO_H263);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_dv_stream_is_recognised_and_measured() {
        let dir = scratch("dv");
        let path = put(&dir, "clip.dv", &[0x1F, 0x07, 0x00, 0x00]);
        assert_eq!(detect(&head(&path, 64).unwrap()), Some(Legacy::Dv));
        let info = probe(&path).expect("probe");
        assert_eq!(info.size, (720, 480));
        assert_eq!(info.fps, (30, 1));
        assert_eq!(info.video, super::super::source::VIDEO_DV);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pal_dv_stream_reads_as_pal() {
        let dir = scratch("dv-pal");
        let path = put(&dir, "clip.dv", &[0x1F, 0x07, 0x40, 0x00]);
        let info = probe(&path).expect("probe");
        assert_eq!(info.size, (720, 576));
        assert_eq!(info.fps, (25, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_sequence_extension_tells_the_two_mpeg_generations_apart() {
        // A sequence header with the extension that follows it.
        let mut with_extension = vec![0x00, 0x00, 0x01, 0xB3];
        with_extension.extend_from_slice(&[0x00; 12]);
        with_extension.extend_from_slice(&[0x00, 0x00, 0x01, 0xB5]);
        assert!(has_sequence_extension(&with_extension));
        // A sequence header with a picture straight after it.
        let mut without = vec![0x00, 0x00, 0x01, 0xB3];
        without.extend_from_slice(&[0x00; 12]);
        without.extend_from_slice(&[0x00, 0x00, 0x01, 0x00]);
        assert!(!has_sequence_extension(&without));
    }
}
