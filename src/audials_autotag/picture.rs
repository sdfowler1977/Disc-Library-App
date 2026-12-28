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
        InputFormat::Aiff => read_aiff_cover(bytes),
        _ => None,
    }
}

/// The picture an AIFF/AIFC file carries in its `ID3 ` chunk.
fn read_aiff_cover(bytes: &[u8]) -> Option<CoverArt> {
    if bytes.len() < 12 || &bytes[0..4] != b"FORM" {
        return None;
    }
    let form_size = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let limit = 8usize.saturating_add(form_size).min(bytes.len());
    let mut pos = 12usize;
    while pos + 8 <= limit {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_be_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.checked_add(size)?;
        if end > bytes.len() {
            break;
        }
        if id == b"ID3 " {
            return read_mp3_cover(&bytes[pos..end]);
        }
        pos = end.checked_add(size & 1)?;
    }
    None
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
    let mut body = &bytes[10..end];
    if flags & 0x40 != 0 {
        if version == 2 {
            body = body.get(4..)?;
        } else if version >= 4 {
            let ext = synchsafe(body.get(0..4)?)? as usize;
            if ext < 4 {
                return None;
            }
            body = body.get(ext..)?;
        } else {
            let ext_bytes = body.get(0..4)?;
            let ext = u32::from_be_bytes([
                ext_bytes[0],
                ext_bytes[1],
                ext_bytes[2],
                ext_bytes[3],
            ]) as usize;
            let skip = 4usize.checked_add(ext)?;
            body = body.get(skip..)?;
        }
    }
    // ID3v2.2/2.3 unsynchronises the whole tag body before frame framing;
    // ID3v2.4 applies unsynchronisation per frame after slicing by stored size.
    let decoded_whole;
    let body = if version < 4 && (flags & 0x80 != 0) {
        decoded_whole = unsynchronise_decode(body);
        &decoded_whole[..]
    } else {
        body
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
        let frame_flags_b = if version >= 4 { body[pos + 9] } else { 0 };
        let start = pos + 10;
        let frame_end = start.checked_add(frame_size)?;
        if frame_end > body.len() {
            break;
        }
        let mut payload = if version >= 4 && ((flags & 0x80 != 0) || (frame_flags_b & 0x02 != 0)) {
            unsynchronise_decode(&body[start..frame_end])
        } else {
            body[start..frame_end].to_vec()
        };
        if version >= 4 && (frame_flags_b & 0x01 != 0) {
            if payload.len() < 4 {
                pos = frame_end;
                continue;
            }
            payload.drain(..4);
        }
        frames.push((id, payload));
        pos = frame_end;
    }
    Some(frames)
}

/// Read one synchsafe integer.
fn synchsafe(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 4 {
        return None;
    }
    if (bytes[0] | bytes[1] | bytes[2] | bytes[3]) & 0x80 != 0 {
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
    if payload.len() < 4 {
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
    if pos >= payload.len() {
        return None;
    }
    pos += 1;
    // The description is a null-terminated string in the text encoding the
    // frame names: two zero bytes aligned to UTF-16 code units for encodings
    // 0x01 and 0x02, and a single zero byte for ISO-8859-1 / UTF-8.
    if encoding == 0x01 || encoding == 0x02 {
        let mut cursor = pos;
        let mut found = None;
        while cursor + 2 <= payload.len() {
            if payload[cursor] == 0x00 && payload[cursor + 1] == 0x00 {
                found = Some(cursor + 2);
                break;
            }
            cursor += 2;
        }
        pos = found?;
    } else {
        let description_end = payload
            .get(pos..)?
            .iter()
            .position(|&byte| byte == 0x00)
            .map(|offset| offset + pos)?;
        pos = description_end + 1;
    }
    let data = payload.get(pos..)?.to_vec();
    if data.is_empty() {
        return None;
    }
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
        let end = pos.checked_add(length)?;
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
    let vendor_len = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
    let mut pos = 4usize.checked_add(vendor_len)?;
    if pos.checked_add(4)? > body.len() {
        return None;
    }
    let count = u32::from_le_bytes([
        body[pos],
        body[pos + 1],
        body[pos + 2],
        body[pos + 3],
    ]) as usize;
    pos += 4;
    let mut pairs = Vec::with_capacity(count.min((body.len() - pos) / 4));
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
        let end = pos.checked_add(len)?;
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
    // The data box is a full box too: byte 0 is the type-set version, bytes
    // 1..4 are the 24-bit well-known type (13 = JPEG, 14 = PNG), and bytes
    // 4..8 are the locale.
    if data.len() < 8 {
        return None;
    }
    let well_known = u32::from_be_bytes([0, data[1], data[2], data[3]]);
    let picture = data[8..].to_vec();
    if picture.is_empty() {
        return None;
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_track_splitter::audio_codecs::{aiff, PcmTrack};
    use crate::audio_track_splitter::mp4_audio::{write_m4a_with_cover, M4aCodec};
    use crate::audio_track_splitter::tags::{build_id3v2_with_cover, parse_id3v2, TrackTags};

    fn jpeg_with_sync_and_ff00() -> Vec<u8> {
        // Contains 0xFF 0xE0 (APP0 / MPEG sync pattern), 0xFF 0x00 (JPEG byte
        // stuffing), and 0xFF 0xD9 (EOI) so ID3v2.4 unsynchronisation MUST
        // trigger and round-trip losslessly.
        vec![
            0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00,
            0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x04, 0x00,
            0x04, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F,
            0x00, 0xFF, 0x00, 0x55, 0xFF, 0x00, 0xAA, 0xFF, 0xD9,
        ]
    }

    #[test]
    fn id3v24_unsynchronised_jpeg_cover_and_tags_round_trip() {
        let art = CoverArt::from_bytes(jpeg_with_sync_and_ff00()).unwrap();
        let tags = TrackTags {
            title: Some("Sync Song".into()),
            artist: Some("Sync Artist".into()),
            album: Some("Sync Album".into()),
            ..Default::default()
        };
        let id3 = build_id3v2_with_cover(&tags, Some(&art)).unwrap();
        // Header unsync flag (0x80) must be set because JPEG contains 0xFF 0xE0 and 0xFF 0x00.
        assert_ne!(id3[5] & 0x80, 0, "ID3v2.4 header unsync flag should be set");
        // No raw MPEG frame sync pattern (0xFF 0xE0..0xFF) should survive inside the ID3 body.
        assert!(
            !id3[10..]
                .windows(2)
                .any(|w| w[0] == 0xFF && (w[1] & 0xE0) == 0xE0),
            "unsynchronised ID3 body must contain no 0xFF 0xE0..0xFF sync pattern"
        );
        let parsed_tags = parse_id3v2(&id3).expect("tags parse after per-frame unsync");
        assert_eq!(parsed_tags.title.as_deref(), Some("Sync Song"));
        assert_eq!(parsed_tags.artist.as_deref(), Some("Sync Artist"));
        assert_eq!(parsed_tags.album.as_deref(), Some("Sync Album"));

        let parsed_cover = read_cover(InputFormat::Mp3, &id3).expect("JPEG cover reads back");
        assert_eq!(parsed_cover.mime, JPEG_MIME);
        assert_eq!(parsed_cover.data, art.data);
    }

    #[test]
    fn aiff_cover_round_trips_through_id3_chunk() {
        let art = CoverArt::from_bytes(jpeg_with_sync_and_ff00()).unwrap();
        let tags = TrackTags {
            title: Some("Aiff Track".into()),
            ..Default::default()
        };
        let mut pcm = PcmTrack::new(44_100, 1, vec![0.1, -0.1, 0.2, -0.2]);
        pcm.bit_depth = 16;
        let encoded = aiff::encode_aiff(&pcm, false).unwrap();
        let id3 = build_id3v2_with_cover(&tags, Some(&art)).unwrap();
        let with_cover = aiff::append_id3_chunk(encoded, &id3).unwrap();

        let read = read_cover(InputFormat::Aiff, &with_cover).expect("AIFF cover reads back");
        assert_eq!(read.mime, JPEG_MIME);
        assert_eq!(read.data, art.data);
    }

    #[test]
    fn mp4_cover_reads_well_known_type_from_bytes_1_to_3() {
        let art = CoverArt::from_bytes(jpeg_with_sync_and_ff00()).unwrap();
        let mut pcm = PcmTrack::new(44_100, 1, vec![0.0; 2048]);
        pcm.bit_depth = 16;
        let bytes = write_m4a_with_cover(&pcm, &TrackTags::default(), M4aCodec::Alac, 0, Some(&art))
            .unwrap();
        let read = read_cover(InputFormat::Mp4, &bytes).expect("MP4 cover reads back");
        assert_eq!(read.mime, JPEG_MIME);
        assert_eq!(read.data, art.data);
    }

    #[test]
    fn parse_apic_handles_utf16_description_and_truncated_input_without_panicking() {
        let img = jpeg_with_sync_and_ff00();
        let mut payload = vec![0x01]; // UTF-16 with BOM
        payload.extend_from_slice(b"image/jpeg\0");
        payload.push(0x03); // front cover
        // UTF-16BE "Hi" with BOM + 2-byte null terminator (note 0x00 bytes inside UTF-16!)
        payload.extend_from_slice(&[0xFE, 0xFF, 0x00, b'H', 0x00, b'i', 0x00, 0x00]);
        payload.extend_from_slice(&img);
        let parsed = parse_apic(&payload).expect("UTF-16 APIC parses");
        assert_eq!(parsed.mime, JPEG_MIME);
        assert_eq!(parsed.data, img);

        // Truncated right after MIME null terminator must return None, never panic.
        assert!(parse_apic(b"\x00image/jpeg\x00").is_none());
        assert!(parse_apic(b"\x00image/jpeg\x00\x03").is_none());
    }
}
