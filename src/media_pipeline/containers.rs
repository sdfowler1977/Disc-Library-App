//! Reading the header of the older containers the library still holds.
//!
//! The library accepts Matroska, AVI and WMV files alongside the MP4 files
//! the ripper writes, so the pipeline has to be able to look inside them.
//! Only the header is read: the file is opened once and the few structures
//! that carry the geometry and the length are read where they sit, so a
//! large movie never has to be held in memory.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use super::profile::Colour;
use super::source::{
    AUDIO_AAC, AUDIO_AC3, AUDIO_ALAC, AUDIO_DTS, AUDIO_EAC3, AUDIO_FLAC, AUDIO_MP2, AUDIO_MP3,
    AUDIO_OPUS, AUDIO_PCM, AUDIO_TRUEHD, AUDIO_VORBIS, Info, VIDEO_AV1, VIDEO_H264, VIDEO_HEVC,
    VIDEO_MPEG2, VIDEO_VP8, VIDEO_VP9, VIDEO_VC1,
};

type R<T> = Result<T, String>;

/// The Matroska/WebM file names of the video codecs of a track.
const MKV_VIDEO_H264: &[u8] = b"V_MPEG4/ISO/AVC";
const MKV_VIDEO_HEVC: &[u8] = b"V_MPEGH/ISO/HEVC";
const MKV_VIDEO_MPEG2: &[u8] = b"V_MPEG2";
const MKV_VIDEO_VC1: &[u8] = b"V_MS/VFW/FOURCC";
const MKV_VIDEO_VP8: &[u8] = b"V_VP8";
const MKV_VIDEO_VP9: &[u8] = b"V_VP9";
const MKV_VIDEO_AV1: &[u8] = b"V_AV1";

/// A file that is read a piece at a time.
struct Reader {
    file: File,
    length: u64,
}

impl Reader {
    fn open(path: &Path) -> R<Self> {
        let file = File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
        let length = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self { file, length })
    }

    /// Read a run of bytes from a place in the file.
    fn read_at(&mut self, position: u64, count: usize) -> R<Vec<u8>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let end = position.saturating_add(count as u64).min(self.length);
        if end <= position {
            return Ok(Vec::new());
        }
        let mut buffer = vec![0u8; (end - position) as usize];
        self.file
            .seek(SeekFrom::Start(position))
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        self.file
            .read_exact(&mut buffer)
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        Ok(buffer)
    }
}

/// Read the identifier of an EBML element and where its size follows.
fn read_ebml_id(reader: &mut Reader, position: u64) -> R<Option<(u32, u64)>> {
    let buffer = reader.read_at(position, 4)?;
    let Some(&first) = buffer.first() else {
        return Ok(None);
    };
    if first == 0 {
        return Ok(None);
    }
    let length = first.leading_zeros() as usize + 1;
    if length > 4 || buffer.len() < length {
        return Ok(None);
    }
    let mut id = 0u32;
    for byte in &buffer[..length] {
        id = (id << 8) | u32::from(*byte);
    }
    Ok(Some((id, position + length as u64)))
}

/// Read the size of an EBML element and where its payload starts.
///
/// A size of all ones means the element runs to the end of the file.
fn read_ebml_size(reader: &mut Reader, position: u64) -> R<Option<(Option<u64>, u64)>> {
    let buffer = reader.read_at(position, 8)?;
    let Some(&first) = buffer.first() else {
        return Ok(None);
    };
    if first == 0 {
        return Ok(None);
    }
    let length = first.leading_zeros() as usize + 1;
    if length > 8 || buffer.len() < length {
        return Ok(None);
    }
    let mask = if length == 8 { 0u8 } else { (1u8 << (8 - length)) - 1 };
    let mut value = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for byte in &buffer[1..length] {
        value = (value << 8) | u64::from(*byte);
        if *byte != 0xFF {
            all_ones = false;
        }
    }
    Ok(Some((
        if all_ones { None } else { Some(value) },
        position + length as u64,
    )))
}

/// Read the identifier of an EBML element inside a buffer.
fn ebml_id(bytes: &[u8], position: usize) -> Option<(u32, usize)> {
    let first = *bytes.get(position)?;
    if first == 0 {
        return None;
    }
    let length = first.leading_zeros() as usize + 1;
    if length > 4 || position + length > bytes.len() {
        return None;
    }
    let mut id = 0u32;
    for byte in &bytes[position..position + length] {
        id = (id << 8) | u32::from(*byte);
    }
    Some((id, position + length))
}

/// Read the size of an EBML element inside a buffer.
fn ebml_size(bytes: &[u8], position: usize) -> Option<(Option<u64>, usize)> {
    let first = *bytes.get(position)?;
    if first == 0 {
        return None;
    }
    let length = first.leading_zeros() as usize + 1;
    if length > 8 || position + length > bytes.len() {
        return None;
    }
    let mask = if length == 8 { 0u8 } else { (1u8 << (8 - length)) - 1 };
    let mut value = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for byte in &bytes[position + 1..position + length] {
        value = (value << 8) | u64::from(*byte);
        if *byte != 0xFF {
            all_ones = false;
        }
    }
    Some((
        if all_ones { None } else { Some(value) },
        position + length,
    ))
}

/// The whole number inside an EBML element.
fn ebml_uint(bytes: &[u8]) -> u64 {
    let mut value = 0u64;
    for byte in bytes.iter().take(8) {
        value = (value << 8) | u64::from(*byte);
    }
    value
}

/// The number inside an EBML element that may be a whole number or a
/// floating point one.
fn ebml_float(bytes: &[u8]) -> f64 {
    match bytes.len() {
        8 => f64::from_be_bytes(bytes.try_into().unwrap_or([0; 8])),
        4 => f64::from(f32::from_be_bytes(bytes.try_into().unwrap_or([0; 4]))),
        _ => 0.0,
    }
}

/// What the tracks of a Matroska file say.
#[derive(Default)]
struct MatroskaTracks {
    width: u32,
    height: u32,
    par: (u32, u32),
    fps: u32,
    video: u32,
    audio: u32,
    audio_tracks: u64,
    subtitles: u64,
    bits_per_channel: u8,
    colour: Colour,
    sample_rate: u32,
    channels: u16,
}

/// Detailed Matroska metadata returned to the profiler.
pub struct MatroskaDetail {
    pub info: Info,
    pub audio_tracks: u64,
    pub subtitles: u64,
    pub bits_per_channel: u8,
    pub colour: Colour,
    pub duration_secs: Option<f64>,
}

/// Read what a Matroska file holds.
pub fn probe_matroska(path: &Path) -> R<Info> {
    Ok(probe_matroska_detail(path)?.info)
}

/// Read detailed track, subtitle, colour, bit-depth, and duration metadata of a Matroska file.
pub fn probe_matroska_detail(path: &Path) -> R<MatroskaDetail> {
    let mut reader = Reader::open(path)?;
    let mut timestamp_scale = 1_000_000u64;
    let mut duration = 0f64;
    let mut tracks = MatroskaTracks::default();
    let mut default_duration = 0u64;

    let mut position = 0u64;
    let mut saw_header = false;
    let mut saw_segment = false;
    while position < reader.length {
        let Some((id, after_id)) = read_ebml_id(&mut reader, position)? else {
            break;
        };
        let Some((size, data_start)) = read_ebml_size(&mut reader, after_id)? else {
            break;
        };
        if id == 0x1A45_DFA3 {
            // The EBML header must carry a finite size within the file.
            let Some(size) = size else {
                return Err("Matroska EBML header has an invalid unknown length".into());
            };
            let Some(next_pos) = data_start.checked_add(size) else {
                return Err("Matroska EBML header size overflows".into());
            };
            if next_pos > reader.length {
                return Err("Matroska EBML header extends past end of file".into());
            }
            saw_header = true;
            position = next_pos;
            continue;
        }
        if id != 0x1853_8067 {
            position = match size {
                Some(size) => match data_start.checked_add(size) {
                    Some(next_pos) if next_pos <= reader.length => next_pos,
                    _ => break,
                },
                None => break,
            };
            continue;
        }
        saw_segment = true;
        // The segment holds the information and the tracks.
        let segment_end = match size {
            Some(size) => data_start.saturating_add(size).min(reader.length),
            None => reader.length,
        };
        let mut child = data_start;
        while child < segment_end {
            let Some((child_id, after_child)) = read_ebml_id(&mut reader, child)? else {
                break;
            };
            let Some((child_size, child_data)) = read_ebml_size(&mut reader, after_child)? else {
                break;
            };
            let count = child_size.unwrap_or(0);
            if matches!(child_id, 0x1549_A966 | 0x1654_AE6B)
                && child_data
                    .checked_add(count)
                    .is_none_or(|end_pos| end_pos > reader.length)
            {
                return Err("Matroska metadata element extends past end of file".into());
            }
            match child_id {
                0x1549_A966 => {
                    let payload = reader.read_at(child_data, count as usize)?;
                    read_matroska_info(&payload, &mut timestamp_scale, &mut duration);
                }
                0x1654_AE6B => {
                    let payload = reader.read_at(child_data, count as usize)?;
                    read_matroska_tracks(&payload, &mut tracks, &mut default_duration);
                }
                _ => {}
            }
            child = match child_size {
                Some(size) => match child_data.checked_add(size) {
                    Some(next_pos) => next_pos,
                    None => break,
                },
                None => break,
            };
        }
        break;
    }

    if !saw_header || !saw_segment {
        return Err("The file is not a valid Matroska container".into());
    }
    if (tracks.width == 0 || tracks.height == 0) && tracks.audio == 0 {
        return Err("Matroska container carries no decodable video or audio tracks".into());
    }
    if tracks.fps == 0 && default_duration > 0 {
        tracks.fps = ((1_000_000_000u64 + default_duration / 2) / default_duration) as u32;
    }
    let ticks = if duration > 0.0 {
        (duration * timestamp_scale as f64 / 100.0).round() as u64
    } else {
        0
    };
    let duration_secs = if duration > 0.0 {
        Some(duration * timestamp_scale as f64 / 1_000_000_000.0)
    } else {
        None
    };
    let info = Info {
        size: (tracks.width, tracks.height),
        par: if tracks.par.0 > 0 && tracks.par.1 > 0 {
            tracks.par
        } else {
            (1, 1)
        },
        fps: (tracks.fps.max(1), 1),
        ticks,
        video: tracks.video,
        audio: tracks.audio,
    };
    Ok(MatroskaDetail {
        info,
        audio_tracks: tracks.audio_tracks,
        subtitles: tracks.subtitles,
        bits_per_channel: tracks.bits_per_channel.max(8),
        colour: tracks.colour,
        duration_secs,
    })
}

/// Count video frames carried inside Matroska Clusters (`SimpleBlock` / `Block` on video track).
pub fn count_matroska_video_frames(path: &Path) -> R<u64> {
    let mut reader = Reader::open(path)?;
    let mut video_track_num = 1u64;
    let mut frames = 0u64;
    let mut position = 0u64;
    while position < reader.length {
        let Some((id, after_id)) = read_ebml_id(&mut reader, position)? else {
            break;
        };
        let Some((size, data_start)) = read_ebml_size(&mut reader, after_id)? else {
            break;
        };
        if id != 0x1853_8067 {
            position = match size {
                Some(s) => data_start + s,
                None => break,
            };
            continue;
        }
        let segment_end = match size {
            Some(s) => (data_start + s).min(reader.length),
            None => reader.length,
        };
        let mut child = data_start;
        while child < segment_end {
            let Some((cid, after_cid)) = read_ebml_id(&mut reader, child)? else {
                break;
            };
            let Some((csize, cdata)) = read_ebml_size(&mut reader, after_cid)? else {
                break;
            };
            let cend = match csize {
                Some(s) => (cdata + s).min(segment_end),
                None => segment_end,
            };
            if cid == 0x1654_AE6B {
                let payload = reader.read_at(cdata, (cend - cdata) as usize)?;
                if let Some(num) = first_video_track_number(&payload) {
                    video_track_num = num;
                }
            } else if cid == 0x1F43_B675 {
                let mut bpos = cdata;
                while bpos < cend {
                    let Some((bid, after_bid)) = read_ebml_id(&mut reader, bpos)? else {
                        break;
                    };
                    let Some((bsize, bdata)) = read_ebml_size(&mut reader, after_bid)? else {
                        break;
                    };
                    let bend = match bsize {
                        Some(s) => (bdata + s).min(cend),
                        None => cend,
                    };
                    if bid == 0xA3 || bid == 0xA1 {
                        if let Some((Some(tnum), _)) = read_ebml_size(&mut reader, bdata)? {
                            if tnum == video_track_num {
                                frames += 1;
                            }
                        }
                    } else if bid == 0xA0 {
                        // BlockGroup: scan inside for Block (0xA1)
                        let mut gpos = bdata;
                        while gpos < bend {
                            let Some((gid, after_gid)) = read_ebml_id(&mut reader, gpos)? else {
                                break;
                            };
                            let Some((gsize, gdata)) = read_ebml_size(&mut reader, after_gid)? else {
                                break;
                            };
                            let gend = match gsize {
                                Some(s) => (gdata + s).min(bend),
                                None => bend,
                            };
                            if gid == 0xA1 {
                                if let Some((Some(tnum), _)) = read_ebml_size(&mut reader, gdata)? {
                                    if tnum == video_track_num {
                                        frames += 1;
                                    }
                                }
                            }
                            gpos = gend;
                        }
                    }
                    bpos = bend;
                }
            }
            child = cend;
        }
        break;
    }
    Ok(frames)
}

fn first_video_track_number(tracks: &[u8]) -> Option<u64> {
    let mut pos = 0usize;
    while let Some((id, after_id)) = ebml_id(tracks, pos) {
        let Some((size, data_start)) = ebml_size(tracks, after_id) else {
            break;
        };
        let end = size
            .map(|s| data_start.saturating_add(s as usize).min(tracks.len()))
            .unwrap_or(tracks.len());
        if id == 0xAE {
            let entry = &tracks[data_start..end];
            let mut ep = 0usize;
            let mut tnum = None;
            let mut ttype = 0u64;
            while let Some((eid, after_eid)) = ebml_id(entry, ep) {
                let Some((esize, edata)) = ebml_size(entry, after_eid) else {
                    break;
                };
                let eend = esize
                    .map(|s| edata.saturating_add(s as usize).min(entry.len()))
                    .unwrap_or(entry.len());
                match eid {
                    0xD7 => tnum = Some(ebml_uint(&entry[edata..eend])),
                    0x83 => ttype = ebml_uint(&entry[edata..eend]),
                    _ => {}
                }
                ep = eend;
            }
            if ttype == 1 {
                return tnum;
            }
        }
        pos = end;
    }
    None
}

/// Read chapter markers from a Matroska / WebM `Chapters` (`0x1043A770`) element.
pub fn read_matroska_chapters(path: &Path) -> R<Vec<super::types::MarkerSpan>> {
    let mut reader = Reader::open(path)?;
    let mut position = 0u64;
    while position < reader.length {
        let Some((id, after_id)) = read_ebml_id(&mut reader, position)? else {
            break;
        };
        let Some((size, data_start)) = read_ebml_size(&mut reader, after_id)? else {
            break;
        };
        if id != 0x1853_8067 {
            position = match size {
                Some(size) => match data_start.checked_add(size) {
                    Some(next) if next <= reader.length => next,
                    _ => break,
                },
                None => break,
            };
            continue;
        }
        let segment_end = match size {
            Some(size) => data_start.saturating_add(size).min(reader.length),
            None => reader.length,
        };
        let mut child = data_start;
        while child < segment_end {
            let Some((child_id, after_child)) = read_ebml_id(&mut reader, child)? else {
                break;
            };
            let Some((child_size, child_data)) = read_ebml_size(&mut reader, after_child)? else {
                break;
            };
            if child_id == 0x1043_A770 {
                let count = child_size.unwrap_or(0) as usize;
                if child_data.saturating_add(count as u64) <= reader.length && count <= 4 * 1024 * 1024 {
                    let payload = reader.read_at(child_data, count)?;
                    return Ok(parse_matroska_chapters_element(&payload));
                }
            }
            child = match child_size {
                Some(size) => match child_data.checked_add(size) {
                    Some(next) if next <= segment_end => next,
                    _ => break,
                },
                None => break,
            };
        }
        break;
    }
    Ok(Vec::new())
}

fn parse_matroska_chapters_element(data: &[u8]) -> Vec<super::types::MarkerSpan> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some((id, after_id)) = ebml_id(data, pos) {
        let Some((Some(size), body_start)) = ebml_size(data, after_id) else {
            break;
        };
        let Some(body_end) = body_start.checked_add(size as usize).filter(|&e| e <= data.len()) else {
            break;
        };
        if id == 0x45B9 {
            // EditionEntry
            let edition = &data[body_start..body_end];
            let mut epos = 0usize;
            while let Some((eid, eafter)) = ebml_id(edition, epos) {
                let Some((Some(esize), ebody_start)) = ebml_size(edition, eafter) else {
                    break;
                };
                let Some(ebody_end) = ebody_start.checked_add(esize as usize).filter(|&e| e <= edition.len()) else {
                    break;
                };
                if eid == 0xB6 {
                    // ChapterAtom
                    let atom = &edition[ebody_start..ebody_end];
                    let mut start_ns = 0u64;
                    let mut end_ns = 0u64;
                    let mut label = String::new();
                    let mut apos = 0usize;
                    while let Some((aid, aafter)) = ebml_id(atom, apos) {
                        let Some((Some(asize), abody_start)) = ebml_size(atom, aafter) else {
                            break;
                        };
                        let Some(abody_end) = abody_start.checked_add(asize as usize).filter(|&e| e <= atom.len()) else {
                            break;
                        };
                        let slice = &atom[abody_start..abody_end];
                        match aid {
                            0x91 => start_ns = ebml_uint(slice),
                            0x92 => end_ns = ebml_uint(slice),
                            0x80 => {
                                // ChapterDisplay
                                let mut dpos = 0usize;
                                while let Some((did, dafter)) = ebml_id(slice, dpos) {
                                    let Some((Some(dsize), dbody_start)) = ebml_size(slice, dafter) else {
                                        break;
                                    };
                                    let Some(dbody_end) = dbody_start.checked_add(dsize as usize).filter(|&e| e <= slice.len()) else {
                                        break;
                                    };
                                    if did == 0x85 && label.is_empty() {
                                        label = String::from_utf8_lossy(&slice[dbody_start..dbody_end])
                                            .trim()
                                            .to_owned();
                                    }
                                    dpos = dbody_end;
                                }
                            }
                            _ => {}
                        }
                        apos = abody_end;
                    }
                    let start_ms = start_ns / 1_000_000;
                    let end_ms = if end_ns > start_ns { end_ns / 1_000_000 } else { start_ms };
                    let idx = out.len() + 1;
                    out.push(super::types::MarkerSpan {
                        start_ms,
                        end_ms,
                        kind: super::types::MarkerKind::Chapter,
                        label: if label.is_empty() {
                            format!("Chapter {idx}")
                        } else {
                            label
                        },
                    });
                }
                epos = ebody_end;
            }
        }
        pos = body_end;
    }
    for i in 0..out.len().saturating_sub(1) {
        if out[i].end_ms <= out[i].start_ms {
            out[i].end_ms = out[i + 1].start_ms.max(out[i].start_ms);
        }
    }
    out
}

/// Read the colour description of a Matroska file.
///
/// The colour element sits in the picture track of the file, so it is found
/// by walking the tracks and reading the element of the first picture
/// track that carries one.
pub fn matroska_colour(path: &Path) -> R<Colour> {
    let mut reader = Reader::open(path)?;
    let mut position = 0u64;
    while position < reader.length {
        let Some((id, after_id)) = read_ebml_id(&mut reader, position)? else {
            break;
        };
        let Some((size, data_start)) = read_ebml_size(&mut reader, after_id)? else {
            break;
        };
        if id != 0x1853_8067 {
            position = match size {
                Some(size) => data_start + size,
                None => break,
            };
            continue;
        }
        let segment_end = match size {
            Some(size) => data_start + size,
            None => reader.length,
        };
        let mut child = data_start;
        while child < segment_end {
            let Some((child_id, after_child)) = read_ebml_id(&mut reader, child)? else {
                break;
            };
            let Some((child_size, child_data)) = read_ebml_size(&mut reader, after_child)? else {
                break;
            };
            if child_id == 0x1654_AE6B {
                let payload = reader.read_at(child_data, child_size.unwrap_or(0) as usize)?;
                if let Some(colour) = matroska_track_colour(&payload) {
                    return Ok(colour);
                }
            }
            child = match child_size {
                Some(size) => child_data + size,
                None => break,
            };
        }
        break;
    }
    Ok(Colour::default())
}

/// Read the colour element of the first picture track of a Matroska file.
fn matroska_track_colour(tracks: &[u8]) -> Option<Colour> {
    let mut position = 0usize;
    while let Some((id, after_id)) = ebml_id(tracks, position) {
        let Some((size, data_start)) = ebml_size(tracks, after_id) else {
            return None;
        };
        if id == 0xAE {
            let entry = tracks.get(data_start..data_start + size.unwrap_or(0) as usize)?;
            if let Some(colour) = matroska_entry_colour(entry) {
                return Some(colour);
            }
        }
        position = match size {
            Some(size) => data_start + size as usize,
            None => return None,
        };
    }
    None
}

/// Read the colour element of one track entry of a Matroska file.
fn matroska_entry_colour(entry: &[u8]) -> Option<Colour> {
    let mut position = 0usize;
    while let Some((id, after_id)) = ebml_id(entry, position) {
        let Some((size, data_start)) = ebml_size(entry, after_id) else {
            return None;
        };
        if id == 0xE0 {
            let video = entry.get(data_start..data_start + size.unwrap_or(0) as usize)?;
            return matroska_video_colour(video);
        }
        position = match size {
            Some(size) => data_start + size as usize,
            None => return None,
        };
    }
    None
}

/// Read the colour element of the picture part of a track entry.
fn matroska_video_colour(video: &[u8]) -> Option<Colour> {
    let mut position = 0usize;
    while let Some((id, after_id)) = ebml_id(video, position) {
        let Some((size, data_start)) = ebml_size(video, after_id) else {
            return None;
        };
        if id == 0x55B0 || id == 0x55B_524 {
            let body = video.get(data_start..data_start + size.unwrap_or(0) as usize)?;
            return Some(read_matroska_colour(body).0);
        }
        position = match size {
            Some(size) => data_start + size as usize,
            None => return None,
        };
    }
    None
}

/// Read the numbers of a Matroska colour element, returning `(Colour, bits_per_channel)`.
fn read_matroska_colour(body: &[u8]) -> (Colour, u8) {
    let mut matrix = 2u32;
    let mut transfer = 2u32;
    let mut primaries = 2u32;
    let mut range = 0u32;
    let mut bits = 8u8;
    let mut position = 0usize;
    while let Some((id, after_id)) = ebml_id(body, position) {
        let Some((size, data_start)) = ebml_size(body, after_id) else {
            break;
        };
        let value = body
            .get(data_start..data_start + size.unwrap_or(0) as usize)
            .map(ebml_uint)
            .unwrap_or(0) as u32;
        match id {
            0x55B1 | 0x55B_521 => matrix = value,
            0x55B2 => bits = (value as u8).max(8),
            0x55B9 | 0x55B_523 => range = value,
            0x55BA | 0x55B_524 => transfer = value,
            0x55BB | 0x55B_525 => primaries = value,
            _ => (),
        }
        position = match size {
            Some(size) => data_start + size as usize,
            None => break,
        };
    }
    let colour = Colour {
        transfer: transfer_name(transfer),
        primaries: primaries_name(primaries),
        space: matrix_name(matrix),
        range: match range {
            2 => Some("pc".into()),
            1 => Some("tv".into()),
            _ => None,
        },
    };
    (colour, bits)
}

/// The name of a transfer function.
fn transfer_name(code: u32) -> Option<String> {
    Some(
        match code {
            1 => "bt709",
            4 => "bt470m",
            5 => "bt470bg",
            6 => "smpte170m",
            7 => "smpte240m",
            8 => "linear",
            13 => "iec61966-2-4",
            16 => "smpte2084",
            18 => "arib-std-b67",
            _ => return None,
        }
        .into(),
    )
}

/// The name of a set of primaries.
fn primaries_name(code: u32) -> Option<String> {
    Some(
        match code {
            1 => "bt709",
            4 => "film",
            5 => "bt470bg",
            6 => "smpte170m",
            9 => "bt2020",
            _ => return None,
        }
        .into(),
    )
}

/// The name of a matrix.
fn matrix_name(code: u32) -> Option<String> {
    Some(
        match code {
            0 => "gbr",
            1 => "bt709",
            5 => "bt470bg",
            6 => "smpte170m",
            9 => "bt2020nc",
            _ => return None,
        }
        .into(),
    )
}

/// Read the time scale and the length from the information element.
fn read_matroska_info(bytes: &[u8], timestamp_scale: &mut u64, duration: &mut f64) {
    let mut position = 0usize;
    while let Some((id, after_id)) = ebml_id(bytes, position) {
        let Some((size, data_start)) = ebml_size(bytes, after_id) else {
            break;
        };
        let end = match size {
            Some(size) => data_start.saturating_add(size as usize).min(bytes.len()),
            None => bytes.len(),
        };
        let payload = &bytes[data_start..end];
        match id {
            0x2AD7_B1 => *timestamp_scale = ebml_uint(payload).max(1),
            0x4489 => *duration = ebml_float(payload),
            _ => {}
        }
        position = end;
    }
}

/// Read the geometry and the codecs from the tracks element.
fn read_matroska_tracks(bytes: &[u8], tracks: &mut MatroskaTracks, default_duration: &mut u64) {
    let mut position = 0usize;
    while let Some((id, after_id)) = ebml_id(bytes, position) {
        let Some((size, data_start)) = ebml_size(bytes, after_id) else {
            break;
        };
        let end = match size {
            Some(size) => data_start.saturating_add(size as usize).min(bytes.len()),
            None => bytes.len(),
        };
        if id == 0xAE {
            read_matroska_track(&bytes[data_start..end], tracks, default_duration);
        }
        position = end;
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Derive a reduced pixel aspect ratio `(h, v)` from Matroska coded and display
/// dimensions. Only pixel (`DisplayUnit = 0`) and display aspect ratio
/// (`DisplayUnit = 3`) units express aspect geometry directly; physical units
/// or missing dimensions fall back to square pixels `(1, 1)`.
pub(super) fn par_from_display_size(
    pixel_w: u32,
    pixel_h: u32,
    display_w: u32,
    display_h: u32,
    display_unit: u64,
) -> (u32, u32) {
    if pixel_w == 0
        || pixel_h == 0
        || display_w == 0
        || display_h == 0
        || !matches!(display_unit, 0 | 3)
    {
        return (1, 1);
    }
    let num = u64::from(display_w).saturating_mul(u64::from(pixel_h));
    let den = u64::from(display_h).saturating_mul(u64::from(pixel_w));
    if num == 0 || den == 0 {
        return (1, 1);
    }
    let g = gcd_u64(num, den);
    let n = num / g;
    let d = den / g;
    match (u32::try_from(n), u32::try_from(d)) {
        (Ok(n), Ok(d)) if n > 0 && d > 0 => (n, d),
        _ => (1, 1),
    }
}

/// Read one track from the tracks element.
fn read_matroska_track(
    bytes: &[u8],
    tracks: &mut MatroskaTracks,
    default_duration: &mut u64,
) {
    let mut track_type = 0u64;
    let mut codec: Vec<u8> = Vec::new();
    let mut duration = 0u64;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut display_width = 0u32;
    let mut display_height = 0u32;
    let mut display_unit = 0u64;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut position = 0usize;
    while let Some((id, after_id)) = ebml_id(bytes, position) {
        let Some((size, data_start)) = ebml_size(bytes, after_id) else {
            break;
        };
        let end = match size {
            Some(size) => data_start.saturating_add(size as usize).min(bytes.len()),
            None => bytes.len(),
        };
        let payload = &bytes[data_start..end];
        match id {
            0x83 => track_type = ebml_uint(payload),
            0x86 => codec = payload.to_vec(),
            0x23E3_83 => duration = ebml_uint(payload),
            0xE0 => {
                let mut inner = 0usize;
                while let Some((vid, after_vid)) = ebml_id(payload, inner) {
                    let Some((vsize, vdata)) = ebml_size(payload, after_vid) else {
                        break;
                    };
                    let vend = match vsize {
                        Some(size) => vdata.saturating_add(size as usize).min(payload.len()),
                        None => payload.len(),
                    };
                    match vid {
                        0xB0 => width = ebml_uint(&payload[vdata..vend]) as u32,
                        0xBA => height = ebml_uint(&payload[vdata..vend]) as u32,
                        0x54B0 => display_width = ebml_uint(&payload[vdata..vend]) as u32,
                        0x54BA => display_height = ebml_uint(&payload[vdata..vend]) as u32,
                        0x54B2 => display_unit = ebml_uint(&payload[vdata..vend]),
                        0x55B0 | 0x55B_524 => {
                            let (c, b) = read_matroska_colour(&payload[vdata..vend]);
                            tracks.colour = c;
                            tracks.bits_per_channel = b;
                        }
                        _ => {}
                    }
                    inner = vend;
                }
            }
            0xE1 => {
                let mut inner = 0usize;
                while let Some((aid, after_aid)) = ebml_id(payload, inner) {
                    let Some((asize, adata)) = ebml_size(payload, after_aid) else {
                        break;
                    };
                    let aend = match asize {
                        Some(size) => adata.saturating_add(size as usize).min(payload.len()),
                        None => payload.len(),
                    };
                    match aid {
                        0xB5 => sample_rate = ebml_float(&payload[adata..aend]).round() as u32,
                        0x9F => channels = ebml_uint(&payload[adata..aend]) as u16,
                        _ => {}
                    }
                    inner = aend;
                }
            }
            _ => {}
        }
        position = end;
    }
    if duration > 0 {
        *default_duration = duration;
    }
    match track_type {
        1 => {
            tracks.width = width;
            tracks.height = height;
            tracks.par =
                par_from_display_size(width, height, display_width, display_height, display_unit);
            tracks.video = if codec.starts_with(MKV_VIDEO_H264) {
                VIDEO_H264
            } else if codec.starts_with(MKV_VIDEO_HEVC) {
                VIDEO_HEVC
            } else if codec.starts_with(MKV_VIDEO_VP8) {
                VIDEO_VP8
            } else if codec.starts_with(MKV_VIDEO_VP9) {
                VIDEO_VP9
            } else if codec.starts_with(MKV_VIDEO_AV1) {
                VIDEO_AV1
            } else if codec.starts_with(MKV_VIDEO_MPEG2) {
                VIDEO_MPEG2
            } else if codec.starts_with(MKV_VIDEO_VC1) {
                VIDEO_VC1
            } else {
                0
            };
        }
        2 => {
            tracks.audio_tracks += 1;
            let trimmed = codec.strip_suffix(b"\0").unwrap_or(codec.as_slice());
            let ac = if trimmed == b"A_AC3" {
                AUDIO_AC3
            } else if trimmed == b"A_EAC3" {
                AUDIO_EAC3
            } else if trimmed == b"A_DTS" || trimmed.starts_with(b"A_DTS/") {
                AUDIO_DTS
            } else if trimmed == b"A_TRUEHD" {
                AUDIO_TRUEHD
            } else if trimmed.starts_with(b"A_PCM/") {
                AUDIO_PCM
            } else if trimmed == b"A_AAC" || trimmed.starts_with(b"A_AAC/") {
                AUDIO_AAC
            } else if trimmed == b"A_FLAC" {
                AUDIO_FLAC
            } else if trimmed == b"A_OPUS" {
                AUDIO_OPUS
            } else if trimmed == b"A_VORBIS" {
                AUDIO_VORBIS
            } else if trimmed == b"A_ALAC" {
                AUDIO_ALAC
            } else if trimmed == b"A_MPEG/L3" {
                AUDIO_MP3
            } else if trimmed == b"A_MPEG/L2" || trimmed == b"A_MPEG/L1" {
                AUDIO_MP2
            } else {
                0
            };
            if tracks.audio == 0 && ac != 0 {
                tracks.audio = ac;
            }
            if tracks.sample_rate == 0 {
                tracks.sample_rate = sample_rate;
            }
            if tracks.channels == 0 {
                tracks.channels = channels;
            }
        }
        17 => {
            tracks.subtitles += 1;
        }
        _ => {}
    }
}

/// One piece of a RIFF file.
struct Chunk {
    name: [u8; 4],
    data: u64,
    size: u64,
}

/// List the pieces of a RIFF file between two places.
fn riff_chunks(reader: &mut Reader, start: u64, end: u64) -> R<Vec<Chunk>> {
    let mut chunks = Vec::new();
    let mut position = start;
    while position + 8 <= end {
        let header = reader.read_at(position, 8)?;
        if header.len() < 8 {
            break;
        }
        let name = [header[0], header[1], header[2], header[3]];
        let size = u64::from(u32::from_le_bytes([
            header[4],
            header[5],
            header[6],
            header[7],
        ]));
        chunks.push(Chunk {
            name,
            data: position + 8,
            size,
        });
        position += 8 + size + (size & 1);
    }
    Ok(chunks)
}

fn reduced_par(num: u64, den: u64) -> (u32, u32) {
    if num == 0 || den == 0 {
        return (1, 1);
    }
    let g = gcd_u64(num, den);
    match (u32::try_from(num / g), u32::try_from(den / g)) {
        (Ok(n), Ok(d)) if n > 0 && d > 0 => (n, d),
        _ => (1, 1),
    }
}

fn par_from_pels_per_meter(x_ppm: i32, y_ppm: i32) -> Option<(u32, u32)> {
    if x_ppm > 0 && y_ppm > 0 {
        Some(reduced_par(y_ppm as u64, x_ppm as u64))
    } else {
        None
    }
}

/// Read what an AVI file holds.
pub fn probe_avi(path: &Path) -> R<Info> {
    let mut reader = Reader::open(path)?;
    let header = reader.read_at(0, 12)?;
    if header.len() < 12 || &header[0..4] != b"RIFF" || &header[8..12] != b"AVI " {
        return Err("The file is not an AVI file".into());
    }
    let riff_size = u64::from(u32::from_le_bytes([
        header[4],
        header[5],
        header[6],
        header[7],
    ]));
    let end = (8 + riff_size).min(reader.length);
    let mut width = 0u32;
    let mut height = 0u32;
    let mut fps = 0u32;
    let mut frames = 0u32;
    let mut audio = 0u32;
    let mut vprp_dar: Option<(u32, u32)> = None;
    let mut bih_par: Option<(u32, u32)> = None;

    for chunk in riff_chunks(&mut reader, 12, end)? {
        if &chunk.name != b"LIST" {
            continue;
        }
        let list_type = reader.read_at(chunk.data, 4)?;
        if list_type.len() < 4 || &list_type[0..4] != b"hdrl" {
            continue;
        }
        let list_end = chunk.data + chunk.size;
        for piece in riff_chunks(&mut reader, chunk.data + 4, list_end)? {
            if &piece.name == b"avih" {
                let avih = reader.read_at(piece.data, 40)?;
                if avih.len() >= 40 {
                    let per_frame = u32::from_le_bytes([avih[0], avih[1], avih[2], avih[3]]);
                    if per_frame > 0 {
                        fps = 1_000_000 / per_frame;
                    }
                    frames = u32::from_le_bytes([
                        avih[16],
                        avih[17],
                        avih[18],
                        avih[19],
                    ]);
                    width = u32::from_le_bytes([avih[32], avih[33], avih[34], avih[35]]);
                    height = u32::from_le_bytes([avih[36], avih[37], avih[38], avih[39]]);
                }
            } else if &piece.name == b"LIST" {
                let kind = reader.read_at(piece.data, 4)?;
                if kind.len() < 4 || &kind[0..4] != b"strl" {
                    continue;
                }
                let stream_end = piece.data + piece.size;
                let mut kind_of_stream: Vec<u8> = Vec::new();
                for stream in riff_chunks(&mut reader, piece.data + 4, stream_end)? {
                    if &stream.name == b"strh" {
                        let head = reader.read_at(stream.data, 32)?;
                        if head.len() >= 32 {
                            kind_of_stream = head[..4].to_vec();
                            let scale = u32::from_le_bytes([
                                head[20],
                                head[21],
                                head[22],
                                head[23],
                            ]);
                            let rate =
                                u32::from_le_bytes([head[24], head[25], head[26], head[27]]);
                            if scale > 0 && kind_of_stream == b"vids" {
                                fps = (rate / scale).max(1);
                            }
                        }
                    } else if &stream.name == b"strf" && kind_of_stream == b"vids" {
                        let format = reader.read_at(stream.data, 40)?;
                        if format.len() >= 40 {
                            if width == 0 {
                                let bw = i32::from_le_bytes([
                                    format[4], format[5], format[6], format[7],
                                ]);
                                if bw > 0 {
                                    width = bw as u32;
                                }
                            }
                            if height == 0 {
                                let bh = i32::from_le_bytes([
                                    format[8], format[9], format[10], format[11],
                                ]);
                                if bh != 0 {
                                    height = bh.unsigned_abs();
                                }
                            }
                            let x_ppm = i32::from_le_bytes([
                                format[24], format[25], format[26], format[27],
                            ]);
                            let y_ppm = i32::from_le_bytes([
                                format[28], format[29], format[30], format[31],
                            ]);
                            if bih_par.is_none() {
                                bih_par = par_from_pels_per_meter(x_ppm, y_ppm);
                            }
                        }
                    } else if &stream.name == b"vprp" && kind_of_stream == b"vids" {
                        let vprp = reader.read_at(stream.data, 24)?;
                        if vprp.len() >= 24 {
                            let dar =
                                u32::from_le_bytes([vprp[20], vprp[21], vprp[22], vprp[23]]);
                            let dar_x = dar >> 16;
                            let dar_y = dar & 0xFFFF;
                            if dar_x > 0 && dar_y > 0 {
                                vprp_dar = Some((dar_x, dar_y));
                            }
                        }
                    } else if &stream.name == b"strf" && kind_of_stream == b"auds" {
                        let format = reader.read_at(stream.data, 16)?;
                        if format.len() >= 16 {
                            let tag = u16::from_le_bytes([format[0], format[1]]);
                            audio = match tag {
                                0x0050 => AUDIO_MP2,
                                0x2000 => AUDIO_AC3,
                                _ => AUDIO_AAC,
                            };
                        }
                    }
                }
            }
        }
    }

    let par = if let Some((dar_x, dar_y)) = vprp_dar {
        par_from_display_size(width, height, dar_x, dar_y, 3)
    } else {
        bih_par.unwrap_or((1, 1))
    };
    let ticks = if fps > 0 {
        (u64::from(frames) * 10_000_000) / u64::from(fps)
    } else {
        0
    };
    Ok(Info {
        size: (width, height),
        par,
        fps: (fps.max(1), 1),
        ticks,
        video: if width > 0 { VIDEO_H264 } else { 0 },
        audio,
    })
}

/// The object identifiers of an advanced systems format file.
const ASF_HEADER: [u8; 16] = [
    0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE, 0x6C,
];
const ASF_FILE_PROPERTIES: [u8; 16] = [
    0xA1, 0xDC, 0xAB, 0x8C, 0x47, 0xA9, 0xCF, 0x11, 0x8E, 0xE4, 0x00, 0xC0, 0x0C, 0x20, 0x53, 0x65,
];
const ASF_STREAM_PROPERTIES: [u8; 16] = [
    0x91, 0x07, 0xDC, 0xB7, 0xB7, 0xA9, 0xCF, 0x11, 0x8E, 0xE6, 0x00, 0xC0, 0x0C, 0x20, 0x53, 0x65,
];
const ASF_HEADER_EXTENSION: [u8; 16] = [
    0xB5, 0x03, 0xBF, 0x5F, 0x2E, 0xA9, 0xCF, 0x11, 0x8E, 0xE3, 0x00, 0xC0, 0x0C, 0x20, 0x53, 0x65,
];
const ASF_METADATA: [u8; 16] = [
    0xEA, 0xCB, 0xF8, 0xC5, 0xAF, 0x5B, 0x77, 0x48, 0x84, 0x67, 0xAA, 0x8C, 0x44, 0xFA, 0x4C, 0xCA,
];
const ASF_METADATA_LIBRARY: [u8; 16] = [
    0x94, 0x1C, 0x23, 0x44, 0x98, 0x94, 0xD1, 0x49, 0xA1, 0x41, 0x1D, 0x13, 0x4E, 0x45, 0x70, 0x54,
];
const ASF_EXTENDED_CONTENT_DESCRIPTION: [u8; 16] = [
    0x40, 0xA4, 0xD0, 0xD2, 0x07, 0xE3, 0xD2, 0x11, 0x97, 0xF0, 0x00, 0xA0, 0xC9, 0x5E, 0xA8, 0x50,
];
const ASF_VIDEO_MEDIA: [u8; 16] = [
    0xC0, 0xEF, 0x19, 0xBC, 0x4D, 0x5B, 0x11, 0xCF, 0xA8, 0xFD, 0x00, 0x80, 0x5F, 0x5C, 0x44, 0x2B,
];
const ASF_AUDIO_MEDIA: [u8; 16] = [
    0x40, 0x9E, 0x69, 0xF8, 0x4D, 0x5B, 0x11, 0xCF, 0xA8, 0xFD, 0x00, 0x80, 0x5F, 0x5C, 0x44, 0x2B,
];

fn asf_utf16le_name(bytes: &[u8]) -> String {
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let trimmed = match units.iter().rposition(|&u| u != 0) {
        Some(last) => &units[..=last],
        None => &[],
    };
    String::from_utf16_lossy(trimmed)
}

fn asf_parse_u32_value(data_type: u16, data: &[u8]) -> Option<u32> {
    match data_type {
        3 if data.len() >= 4 => Some(u32::from_le_bytes([data[0], data[1], data[2], data[3]])),
        5 if data.len() >= 2 => Some(u32::from(u16::from_le_bytes([data[0], data[1]]))),
        4 if data.len() >= 8 => {
            u32::try_from(u64::from_le_bytes(data[..8].try_into().ok()?)).ok()
        }
        0 => asf_utf16le_name(data).trim().parse::<u32>().ok(),
        _ => None,
    }
}

fn asf_collect_metadata_records(payload: &[u8], out: &mut Vec<(u16, String, u32)>) {
    if payload.len() < 2 {
        return;
    }
    let count = u16::from_le_bytes([payload[0], payload[1]]) as usize;
    let mut pos = 2usize;
    for _ in 0..count {
        if pos + 12 > payload.len() {
            break;
        }
        let stream_num = u16::from_le_bytes([payload[pos + 2], payload[pos + 3]]);
        let name_len = u16::from_le_bytes([payload[pos + 4], payload[pos + 5]]) as usize;
        let data_type = u16::from_le_bytes([payload[pos + 6], payload[pos + 7]]);
        let data_len = u32::from_le_bytes([
            payload[pos + 8],
            payload[pos + 9],
            payload[pos + 10],
            payload[pos + 11],
        ]) as usize;
        let name_start = pos + 12;
        let Some(data_start) = name_start.checked_add(name_len) else {
            break;
        };
        let Some(next) = data_start.checked_add(data_len) else {
            break;
        };
        if next > payload.len() {
            break;
        }
        let name = asf_utf16le_name(&payload[name_start..data_start]);
        if matches!(name.as_str(), "AspectRatioX" | "AspectRatioY") {
            if let Some(val) = asf_parse_u32_value(data_type, &payload[data_start..next]) {
                if val > 0 {
                    out.push((stream_num, name, val));
                }
            }
        }
        pos = next;
    }
}

fn asf_collect_extended_content(payload: &[u8], out: &mut Vec<(u16, String, u32)>) {
    if payload.len() < 2 {
        return;
    }
    let count = u16::from_le_bytes([payload[0], payload[1]]) as usize;
    let mut pos = 2usize;
    for _ in 0..count {
        if pos + 2 > payload.len() {
            break;
        }
        let name_len = u16::from_le_bytes([payload[pos], payload[pos + 1]]) as usize;
        let name_start = pos + 2;
        let Some(meta_start) = name_start.checked_add(name_len) else {
            break;
        };
        if meta_start + 4 > payload.len() {
            break;
        }
        let data_type = u16::from_le_bytes([payload[meta_start], payload[meta_start + 1]]);
        let data_len =
            u16::from_le_bytes([payload[meta_start + 2], payload[meta_start + 3]]) as usize;
        let data_start = meta_start + 4;
        let Some(next) = data_start.checked_add(data_len) else {
            break;
        };
        if next > payload.len() {
            break;
        }
        let name = asf_utf16le_name(&payload[name_start..meta_start]);
        if matches!(name.as_str(), "AspectRatioX" | "AspectRatioY") {
            if let Some(val) = asf_parse_u32_value(data_type, &payload[data_start..next]) {
                if val > 0 {
                    out.push((0, name, val));
                }
            }
        }
        pos = next;
    }
}

/// Read what an advanced systems format file holds.
pub fn probe_asf(path: &Path) -> R<Info> {
    let mut reader = Reader::open(path)?;
    let header = reader.read_at(0, 30)?;
    if header.len() < 30 || header[..16] != ASF_HEADER {
        return Err("The file is not a WMV file".into());
    }
    let object_size = u64::from_le_bytes(header[16..24].try_into().unwrap_or([0; 8]));
    if object_size < 30 || object_size > reader.length {
        return Err("The ASF header object is truncated or corrupt".into());
    }
    let end = object_size;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut duration = 0u64;
    let mut preroll = 0u64;
    let mut audio = 0u32;
    let mut video_stream_number: Option<u16> = None;
    let mut bih_par: Option<(u32, u32)> = None;
    let mut aspect_records: Vec<(u16, String, u32)> = Vec::new();
    const MAX_ASF_META_READ: usize = 256 * 1024;

    let mut position = 30u64;
    while position + 24 <= end {
        let object = reader.read_at(position, 24)?;
        if object.len() < 24 {
            break;
        }
        let size = u64::from_le_bytes(object[16..24].try_into().unwrap_or([0; 8]));
        if size < 24 {
            return Err("The ASF header contains an invalid child object size".into());
        }
        let Some(payload_end) = position.checked_add(size) else {
            return Err("The ASF child object size overflows".into());
        };
        if payload_end > end {
            return Err("The ASF child object extends past the header boundary".into());
        }
        let payload_start = position + 24;
        if &object[..16] == ASF_FILE_PROPERTIES {
            let payload = reader.read_at(payload_start, 56)?;
            if payload.len() >= 56 {
                duration = u64::from_le_bytes(payload[40..48].try_into().unwrap_or([0; 8]));
                preroll = u64::from_le_bytes(
                    payload[56..64.min(payload.len())].try_into().unwrap_or([0; 8]),
                );
            }
        } else if &object[..16] == ASF_STREAM_PROPERTIES {
            let payload = reader.read_at(payload_start, 54)?;
            if payload.len() >= 54 {
                if payload[..16] == ASF_VIDEO_MEDIA {
                    let stream_num = u16::from_le_bytes([payload[48], payload[49]]) & 0x7F;
                    if video_stream_number.is_none() && stream_num > 0 {
                        video_stream_number = Some(stream_num);
                    }
                    let tsd_len = payload_end.saturating_sub(payload_start + 54).min(512) as usize;
                    let tsd = reader.read_at(payload_start + 54, tsd_len)?;
                    // Standard ASF Video Media Type: 4B width, 4B height, 1B flags,
                    // 2B format data size, followed by a 40-byte BITMAPINFOHEADER.
                    let is_standard_asf_video = tsd.len() >= 51 && {
                        let fmt_size = usize::from(u16::from_le_bytes([tsd[9], tsd[10]]));
                        let bi_size =
                            u32::from_le_bytes([tsd[11], tsd[12], tsd[13], tsd[14]]) as usize;
                        fmt_size >= 40 && bi_size >= 40 && bi_size <= fmt_size
                    };
                    if is_standard_asf_video {
                        width = u32::from_le_bytes([tsd[0], tsd[1], tsd[2], tsd[3]]);
                        height = u32::from_le_bytes([tsd[4], tsd[5], tsd[6], tsd[7]]);
                        let x_ppm = i32::from_le_bytes([tsd[35], tsd[36], tsd[37], tsd[38]]);
                        let y_ppm = i32::from_le_bytes([tsd[39], tsd[40], tsd[41], tsd[42]]);
                        if bih_par.is_none() {
                            bih_par = par_from_pels_per_meter(x_ppm, y_ppm);
                        }
                    } else if tsd.len() >= 40 {
                        width = u32::from_le_bytes([tsd[4], tsd[5], tsd[6], tsd[7]]);
                        height = u32::from_le_bytes([tsd[8], tsd[9], tsd[10], tsd[11]]);
                        let x_ppm = i32::from_le_bytes([tsd[24], tsd[25], tsd[26], tsd[27]]);
                        let y_ppm = i32::from_le_bytes([tsd[28], tsd[29], tsd[30], tsd[31]]);
                        if bih_par.is_none() {
                            bih_par = par_from_pels_per_meter(x_ppm, y_ppm);
                        }
                    }
                } else if payload[..16] == ASF_AUDIO_MEDIA {
                    audio = AUDIO_AAC;
                }
            }
        } else if &object[..16] == ASF_HEADER_EXTENSION {
            let preamble = reader.read_at(payload_start, 22)?;
            if preamble.len() >= 22 {
                let ext_size = u64::from(u32::from_le_bytes([
                    preamble[18],
                    preamble[19],
                    preamble[20],
                    preamble[21],
                ]));
                let ext_start = payload_start + 22;
                let ext_end = ext_start.saturating_add(ext_size).min(payload_end);
                let mut sub = ext_start;
                while sub + 24 <= ext_end {
                    let sub_hdr = reader.read_at(sub, 24)?;
                    if sub_hdr.len() < 24 {
                        break;
                    }
                    let sub_size =
                        u64::from_le_bytes(sub_hdr[16..24].try_into().unwrap_or([0; 8]));
                    if sub_size < 24 {
                        break;
                    }
                    let Some(sub_end) = sub.checked_add(sub_size) else {
                        break;
                    };
                    if sub_end > ext_end {
                        break;
                    }
                    let sub_payload_len = (sub_size - 24).min(MAX_ASF_META_READ as u64) as usize;
                    if &sub_hdr[..16] == ASF_METADATA || &sub_hdr[..16] == ASF_METADATA_LIBRARY {
                        let sub_payload = reader.read_at(sub + 24, sub_payload_len)?;
                        asf_collect_metadata_records(&sub_payload, &mut aspect_records);
                    } else if &sub_hdr[..16] == ASF_EXTENDED_CONTENT_DESCRIPTION {
                        let sub_payload = reader.read_at(sub + 24, sub_payload_len)?;
                        asf_collect_extended_content(&sub_payload, &mut aspect_records);
                    }
                    sub = sub_end;
                }
            }
        } else if &object[..16] == ASF_METADATA || &object[..16] == ASF_METADATA_LIBRARY {
            let meta_len = (size - 24).min(MAX_ASF_META_READ as u64) as usize;
            let meta_payload = reader.read_at(payload_start, meta_len)?;
            asf_collect_metadata_records(&meta_payload, &mut aspect_records);
        } else if &object[..16] == ASF_EXTENDED_CONTENT_DESCRIPTION {
            let meta_len = (size - 24).min(MAX_ASF_META_READ as u64) as usize;
            let meta_payload = reader.read_at(payload_start, meta_len)?;
            asf_collect_extended_content(&meta_payload, &mut aspect_records);
        }
        position = payload_end;
    }

    if (width == 0 || height == 0) && audio == 0 {
        return Err("ASF container carries no valid video or audio streams".into());
    }

    let find_aspect_pair = |target_stream: Option<u16>| -> Option<(u32, u32)> {
        let mut ax = None;
        let mut ay = None;
        for (sn, name, val) in &aspect_records {
            let matches_stream = match target_stream {
                Some(want) => *sn == want,
                None => true,
            };
            if !matches_stream {
                continue;
            }
            if name == "AspectRatioX" && ax.is_none() {
                ax = Some(*val);
            } else if name == "AspectRatioY" && ay.is_none() {
                ay = Some(*val);
            }
        }
        ax.zip(ay)
    };
    let par = video_stream_number
        .and_then(|sn| find_aspect_pair(Some(sn)))
        .or_else(|| find_aspect_pair(Some(0)))
        .or_else(|| find_aspect_pair(None))
        .map(|(ax, ay)| reduced_par(u64::from(ax), u64::from(ay)))
        .or(bih_par)
        .unwrap_or((1, 1));

    let ticks = duration.saturating_sub(preroll.saturating_mul(10_000)).max(0);
    Ok(Info {
        size: (width, height),
        par,
        fps: (25, 1),
        ticks,
        video: if width > 0 { VIDEO_H264 } else { 0 },
        audio,
    })
}
/// PCM layout parsed from a RIFF WAVE or EBU Tech 3306 RF64 WAVE header.
pub struct WavLayout {
    pub fmt_off: usize,
    pub fmt_size: usize,
    pub data_off: usize,
    pub frame_bytes: usize,
    pub total_frames: usize,
    pub rate: u32,
    pub channels: u16,
    pub code: u16,
    pub bits: u16,
}

impl WavLayout {
    /// Duration in whole milliseconds (`1000 ms / s`).
    pub fn duration_ms(&self) -> u64 {
        (u128::from(self.total_frames as u64) * 1000 / u128::from(self.rate)) as u64
    }
}

/// Read the PCM frame layout of a RIFF WAVE or RF64 WAVE file without loading
/// the sample payload into memory.
pub fn read_wav_layout(mut source: impl Read + Seek) -> R<WavLayout> {
    let len = source.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    let mut read_at = |pos: u64, buf: &mut [u8]| {
        source
            .seek(SeekFrom::Start(pos))
            .and_then(|_| source.read_exact(buf))
            .map_err(|e| e.to_string())
    };
    // RIFF/RF64 WAVE container header is 12 bytes: 4-byte ID, 4-byte size,
    // and 4-byte "WAVE" form type (Microsoft RIFF / EBU Tech 3306).
    let mut header = [0u8; 12];
    read_at(0, &mut header).map_err(|_| "The WAV file is truncated")?;
    let is_rf64 = &header[0..4] == b"RF64";
    if (!is_rf64 && &header[0..4] != b"RIFF") || &header[8..12] != b"WAVE" {
        return Err("The source is not a WAV file".into());
    }
    let mut pos = 12u64;
    let mut fmt: Option<(u64, u64)> = None;
    let mut data: Option<(u64, u64)> = None;
    let mut ds64_data_size: Option<u64> = None;
    // Each RIFF chunk starts with an 8-byte header (4-byte FourCC + 4-byte LE size).
    while pos.saturating_add(8) <= len {
        let mut chunk = [0u8; 8];
        read_at(pos, &mut chunk)?;
        let id = &chunk[..4];
        let raw_size = u32::from_le_bytes(chunk[4..].try_into().expect("four bytes"));
        let size = if is_rf64 && id == b"data" && raw_size == u32::MAX {
            ds64_data_size.ok_or("The RF64 WAV file carries no ds64 data size")?
        } else {
            u64::from(raw_size)
        };
        let body = pos.checked_add(8).ok_or("The WAV file is truncated")?;
        let end = body.checked_add(size).ok_or("The WAV file is truncated")?;
        if end > len {
            return Err("The WAV file is truncated".into());
        }
        if id == b"ds64" {
            // EBU Tech 3306 ds64 chunk payload is at least 28 bytes:
            // riffSize (8) + dataSize (8) + sampleCount (8) + tableLength (4).
            if size < 28 {
                return Err("The RF64 ds64 chunk is too short".into());
            }
            let mut ds64 = [0u8; 28];
            read_at(body, &mut ds64)?;
            ds64_data_size = Some(u64::from_le_bytes(
                ds64[8..16].try_into().expect("eight bytes"),
            ));
        } else if id == b"fmt " {
            fmt = Some((body, size));
        } else if id == b"data" {
            data = Some((body, size));
        }
        pos = end
            .checked_add(size & 1)
            .ok_or("The WAV file is truncated")?;
    }
    let (fmt_off, fmt_size) = fmt.ok_or("The WAV file carries no format chunk")?;
    let (data_off, data_size) = data.ok_or("The WAV file carries no data chunk")?;
    // Microsoft WAVEFORMATEX base structure is 16 bytes (mmreg.h).
    if fmt_size < 16 {
        return Err("The WAV format chunk is too short".into());
    }
    // Microsoft WAVEFORMATEXTENSIBLE fixed header is 40 bytes:
    // 18-byte WAVEFORMATEX + 22-byte extension (mmreg.h).
    const WAVEFORMATEXTENSIBLE_BYTES: usize = 40;
    let read_len = if fmt_size >= WAVEFORMATEXTENSIBLE_BYTES as u64 {
        WAVEFORMATEXTENSIBLE_BYTES
    } else {
        fmt_size as usize
    };
    let mut format = [0u8; WAVEFORMATEXTENSIBLE_BYTES];
    read_at(fmt_off, &mut format[..read_len])?;
    let word = |at: usize| u16::from_le_bytes(format[at..at + 2].try_into().expect("two bytes"));
    let raw_code = word(0);
    // Microsoft mmreg.h: WAVE_FORMAT_PCM = 0x0001, WAVE_FORMAT_IEEE_FLOAT = 0x0003,
    // WAVE_FORMAT_EXTENSIBLE = 0xFFFE.
    let code = if raw_code == 0xFFFE {
        if fmt_size < WAVEFORMATEXTENSIBLE_BYTES as u64 {
            return Err("The WAVEFORMATEXTENSIBLE format chunk is too short".into());
        }
        let cb_size = word(16);
        // Microsoft mmreg.h: WAVEFORMATEXTENSIBLE requires cbSize >= 22 within fmt_size.
        if cb_size < 22 || 18u64 + u64::from(cb_size) > fmt_size {
            return Err("The WAVEFORMATEXTENSIBLE extension size is invalid".into());
        }
        let valid_bits = word(18);
        let container_bits = word(14);
        if valid_bits > container_bits {
            return Err("The WAVEFORMATEXTENSIBLE valid bit depth exceeds container bits".into());
        }
        word(24)
    } else {
        raw_code
    };
    let channels = u32::from(word(2));
    let rate = u32::from_le_bytes(format[4..8].try_into().expect("four bytes"));
    let bits = word(14);
    // Microsoft RIFF WAVE / IEEE 754: integer PCM supports 8/16/24/32-bit;
    // IEEE float supports 32/64-bit.
    if !matches!((code, bits), (1, 8 | 16 | 24 | 32) | (3, 32 | 64)) {
        return Err(format!(
            "Unsupported WAV audio encoding: format tag {code}, {bits}-bit"
        ));
    }
    if channels == 0 || rate == 0 {
        return Err("The WAV format chunk is empty".into());
    }
    let frame_bytes = channels
        .checked_mul(u32::from(bits / 8))
        .ok_or("The WAV frame size overflows")?;
    if frame_bytes != u32::from(word(12)) || data_size % u64::from(frame_bytes) != 0 {
        return Err("The WAV samples are not aligned to whole frames".into());
    }
    let total_frames = data_size / u64::from(frame_bytes);
    Ok(WavLayout {
        fmt_off: usize::try_from(fmt_off)
            .map_err(|_| "The WAV format offset exceeds addressable memory")?,
        fmt_size: usize::try_from(fmt_size)
            .map_err(|_| "The WAV format size exceeds addressable memory")?,
        data_off: usize::try_from(data_off)
            .map_err(|_| "The WAV data offset exceeds addressable memory")?,
        frame_bytes: frame_bytes as usize,
        total_frames: usize::try_from(total_frames)
            .map_err(|_| "The WAV frame count exceeds addressable memory")?,
        rate,
        channels: word(2),
        code,
        bits,
    })
}
