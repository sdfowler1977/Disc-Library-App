//! Reading the picture back out of a tagged file.
//!
//! The pipeline writes pictures into four containers in four different
//! forms. Reading one back is how the pipeline knows what a file already
//! carries, so an enrichment that leaves the tags alone never drops the
//! picture the file already had, and so a test can prove the picture that
//! was written is the picture that is read.

use crate::audio_track_splitter::stream::InputFormat;
use crate::audio_track_splitter::tags::first_stream_packets;
use crate::cover_art::{base64_decode, parse_flac_picture_block, CoverArt, JPEG_MIME, PNG_MIME};

/// The picture one file carries, when it carries one.
pub fn read_cover(format: InputFormat, bytes: &[u8]) -> Option<CoverArt> {
    match format {
        InputFormat::Mp3 => read_mp3_cover(bytes),
        InputFormat::Flac => read_flac_cover(bytes),
        InputFormat::Ogg => read_ogg_cover(bytes),
        InputFormat::Mp4 => read_mp4_cover(bytes),
        _ => None,
    }
}

/// The picture an MP3 carries in its `APIC` frame.
fn read_mp3_cover(bytes: &[u8]) -> Option<CoverArt> {
    for (id, payload) in id3_frames(bytes)? {
        if id == "APIC" {
            return parse_apic(&payload);
        }
    }
    None
}

/// The frames one ID3v2 tag carries, with their payloads.
fn id3_frames(bytes: &[u8]) -> Option<Vec<(String, Vec<u8>)>> {
    if bytes.len() < 10 || &bytes[..3] != b"ID3" {
        return None;
    }
    let version = bytes[3];
    let flags = bytes[5];
    let size = synchsafe(&bytes[6..10])? as usize;
    let end = 10usize.checked_add(size)?;
    if end > bytes.len() {
        return None;
    }
    let body = &bytes[10..end];
    // The tag body is unsynchronised when the header says so, and the
    // frames are then read from the de-escaped body.
    let body = if flags & 0x80 != 0 {
        unsynchronise_decode(body)
    } else {
        body.to_vec()
    };
    let mut frames = Vec::new();
    let mut pos = 0usize;
    while pos + 10 <= body.len() {
        let id = String::from_utf8_lossy(&body[pos..pos + 4]).into_owned();
        if !id.bytes().all(|byte| byte.is_ascii_alphanumeric()) {
            break;
        }
        let frame_size = if version >= 4 {
            synchsafe(&body[pos + 4..pos + 8])? as usize
        } else {
            u32::from_be_bytes([
                body[pos + 4],
                body[pos + 5],
                body[pos + 6],
                body[pos + 7],
            ]) as usize
        };
        let start = pos + 10;
        let frame_end = start.checked_add(frame_size)?;
        if frame_end > body.len() {
            break;
        }
        frames.push((id, body[start..frame_end].to_vec()));
        pos = frame_end;
    }
    Some(frames)
}

/// Read one synchsafe integer.
fn synchsafe(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 4 {
        return None;
    }
    Some(((u32::from(bytes[0]) & 0x7F) << 21)
        | ((u32::from(bytes[1]) & 0x7F) << 14)
        | ((u32::from(bytes[2]) & 0x7F) << 7)
        | (u32::from(bytes[3]) & 0x7F))
}

/// Undo the unsynchronisation the specification names: a zero byte that
/// follows a full-one byte is dropped.
fn unsynchronise_decode(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut previous_was_ff = false;
    for &byte in bytes {
        if previous_was_ff && byte == 0x00 {
            previous_was_ff = false;
            continue;
        }
        previous_was_ff = byte == 0xFF;
        out.push(byte);
    }
    out
}

/// Read the picture out of one `APIC` payload.
fn parse_apic(payload: &[u8]) -> Option<CoverArt> {
    if payload.len() < 3 {
        return None;
    }
    let encoding = payload[0];
    let mut pos = 1usize;
    let mime_end = payload[pos..]
        .iter()
        .position(|&byte| byte == 0x00)?
        + pos;
    let mime = String::from_utf8_lossy(&payload[pos..mime_end]).into_owned();
    pos = mime_end + 1;
    // The picture kind follows the MIME name.
    pos += 1;
    // The description is a null-terminated string in the text encoding the
    // frame names.
    let description_end = if encoding == 0x01 || encoding == 0x02 {
        payload[pos..]
            .iter()
            .position(|&byte| byte == 0x00)
            .map(|offset| offset + pos)?
    } else {
        payload[pos..]
            .iter()
            .position(|&byte| byte == 0x00)
            .map(|offset| offset + pos)?
    };
    pos = description_end + 1;
    let data = payload.get(pos..)?.to_vec();
    let mime = if mime.is_empty() {
        guess_mime(&data).unwrap_or(JPEG_MIME).to_owned()
    } else {
        mime
    };
    Some(CoverArt { data, mime })
}

/// The picture an FLAC file carries in its `PICTURE` metadata block.
fn read_flac_cover(bytes: &[u8]) -> Option<CoverArt> {
    if bytes.len() < 4 || &bytes[..4] != b"fLaC" {
        return None;
    }
    let mut pos = 4usize;
    while pos + 4 <= bytes.len() {
        let header = bytes[pos];
        let last = header & 0x80 != 0;
        let kind = header & 0x7F;
        let length = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | (bytes[pos + 3] as usize);
        pos += 4;
        let end = pos + length;
        if end > bytes.len() {
            return None;
        }
        if kind == 6 {
            let (mime, data) = parse_flac_picture_block(&bytes[pos..end]).ok()?;
            return Some(CoverArt { data, mime });
        }
        if last {
            break;
        }
        pos = end;
    }
    None
}

/// The picture an Ogg file carries in its `METADATA_BLOCK_PICTURE` comment.
fn read_ogg_cover(bytes: &[u8]) -> Option<CoverArt> {
    let packets = first_stream_packets(bytes, 2)?;
    let comment = packets.get(1)?;
    let body = if comment.len() >= 7 && comment[0] == 0x03 && &comment[1..7] == b"vorbis" {
        &comment[7..]
    } else if comment.len() >= 8 && &comment[0..8] == b"OpusTags" {
        &comment[8..]
    } else {
        comment.as_slice()
    };
    for (key, value) in vorbis_comment_pairs(body)? {
        if key.eq_ignore_ascii_case("METADATA_BLOCK_PICTURE") {
            let raw = base64_decode(&value).ok()?;
            let (mime, data) = parse_flac_picture_block(&raw).ok()?;
            return Some(CoverArt { data, mime });
        }
    }
    None
}

/// The comment fields one Vorbis comment block carries.
fn vorbis_comment_pairs(body: &[u8]) -> Option<Vec<(String, String)>> {
    if body.len() < 4 {
        return None;
    }
    let mut pos = 0usize;
    let vendor_len = u32::from_le_bytes([
        body[pos],
        body[pos + 1],
        body[pos + 2],
        body[pos + 3],
    ]) as usize;
    pos += 4 + vendor_len;
    if pos + 4 > body.len() {
        return None;
    }
    let count = u32::from_le_bytes([
        body[pos],
        body[pos + 1],
        body[pos + 2],
        body[pos + 3],
    ]) as usize;
    pos += 4;
    let mut pairs = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 4 > body.len() {
            return None;
        }
        let len = u32::from_le_bytes([
            body[pos],
            body[pos + 1],
            body[pos + 2],
            body[pos + 3],
        ]) as usize;
        pos += 4;
        let end = pos + len;
        if end > body.len() {
            return None;
        }
        let field = String::from_utf8_lossy(&body[pos..end]).into_owned();
        pos = end;
        match field.split_once('=') {
            Some((key, value)) => pairs.push((key.to_owned(), value.to_owned())),
            None => pairs.push((field, String::new())),
        }
    }
    Some(pairs)
}

/// The picture an MP4 file carries in its `covr` item.
fn read_mp4_cover(bytes: &[u8]) -> Option<CoverArt> {
    let moov = find_box(bytes, b"moov")?;
    let udta = find_box(moov, b"udta")?;
    let meta = find_box(udta, b"meta")?;
    // The metadata box is a full box: four bytes of version and flags come
    // before the boxes it holds.
    let ilst = find_box(meta.get(4..)?, b"ilst")?;
    let covr = find_box(ilst, b"covr")?;
    let data = find_box(covr, b"data")?;
    // The data box is a full box too: four bytes of version and flags, of
    // which the flags name the type of the picture, then four bytes of
    // locale.
    if data.len() < 8 {
        return None;
    }
    let well_known = u32::from_be_bytes([0, data[0], data[1], data[2]]);
    let picture = data[8..].to_vec();
    let mime = match well_known {
        13 => JPEG_MIME,
        14 => PNG_MIME,
        _ => guess_mime(&picture)?,
    };
    Some(CoverArt {
        data: picture,
        mime: mime.to_owned(),
    })
}

/// Find one box in a run of boxes and return its body.
fn find_box<'a>(body: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    let mut pos = 0usize;
    while pos + 8 <= body.len() {
        let raw = u32::from_be_bytes([
            body[pos],
            body[pos + 1],
            body[pos + 2],
            body[pos + 3],
        ]) as usize;
        let kind = &body[pos + 4..pos + 8];
        let (size, header) = if raw == 1 {
            if pos + 16 > body.len() {
                return None;
            }
            let large = u64::from_be_bytes([
                body[pos + 8],
                body[pos + 9],
                body[pos + 10],
                body[pos + 11],
                body[pos + 12],
                body[pos + 13],
                body[pos + 14],
                body[pos + 15],
            ]) as usize;
            (large, 16)
        } else if raw == 0 {
            (body.len() - pos, 8)
        } else {
            (raw, 8)
        };
        if size < header {
            return None;
        }
        let end = pos.checked_add(size)?;
        if end > body.len() {
            return None;
        }
        if kind == fourcc {
            return Some(&body[pos + header..end]);
        }
        pos = end;
    }
    None
}

/// The type of a picture, named from its own bytes.
fn guess_mime(data: &[u8]) -> Option<&'static str> {
    if data.len() >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF {
        return Some(JPEG_MIME);
    }
    if data.len() >= 8 && data[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Some(PNG_MIME);
    }
    None
}
