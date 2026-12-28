//! The playback tags and every tag form this operation writes.
//!
//! One [`TrackTags`] record feeds all three writers: an ID3v2.4 tag for MP3,
//! a Vorbis comment block for FLAC and Ogg, and the MP4 item list for M4A.
//! An absent tag writes nothing in any container, so an untagged output is
//! byte-identical to the same audio written without tags. The parse side
//! reads the tags back out of an input file so a split can carry them over.

use base64::Engine;
use serde::{Deserialize, Serialize};

use crate::cover_art::CoverArt;

/// A picture that belongs with a track: the cover art a player shows.
///
/// The picture is held as the bytes of the file it came from, with the
/// name that file carries, so the writer can offer it to a player that
/// needs to know what kind of picture it is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverImage {
    /// The kind of the picture, such as `image/jpeg` or `image/png`.
    pub mime: String,
    /// The bytes of the picture.
    #[serde(with = "base64_bytes")]
    pub data: Vec<u8>,
}

/// Read and write bytes as text, so a tag record can be carried in JSON.
mod base64_bytes {
    use base64::{engine::general_purpose::STANDARD as B64, Engine};

    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&B64.encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(deserializer)?;
        B64.decode(text.as_bytes()).map_err(serde::de::Error::custom)
    }
}

/// The playback metadata of one track. These are the only facts the tag
/// writers carry: nothing here records how a file was made, so an output can
/// be handed to someone else as it is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackTags {
    /// The title of the track.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The artist of the track.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artist: Option<String>,
    /// The artist credited on the album.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub album_artist: Option<String>,
    /// The album the track belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub album: Option<String>,
    /// The position of the track on its album.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_number: Option<u16>,
    /// How many tracks the album holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_total: Option<u16>,
    /// The disc the track sits on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disc_number: Option<u16>,
    /// How many discs the album holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disc_total: Option<u16>,
    /// The year the track was released.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub year: Option<u16>,
    /// The genre of the track.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub genre: Option<String>,
    /// A short comment about the track.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comment: Option<String>,
    /// The words of the track, when the track carries any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lyrics: Option<String>,
    /// The cover art of the track, when the track carries any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cover: Option<CoverImage>,
}

impl TrackTags {
    /// True when no field carries a value; the writers then write no tag at
    /// all and the audio bytes are untouched.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The Vorbis comment fields this record carries, in the order the FLAC
    /// and Ogg writers emit them. An absent or empty tag writes no field.
    pub fn vorbis_comments(&self) -> Vec<(String, String)> {
        let mut fields: Vec<(String, String)> = Vec::new();
        let push = |fields: &mut Vec<(String, String)>, key: &str, value: Option<&str>| {
            if let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) {
                fields.push((key.to_owned(), value.to_owned()));
            }
        };
        push(&mut fields, "TITLE", self.title.as_deref());
        push(&mut fields, "ARTIST", self.artist.as_deref());
        push(&mut fields, "ALBUMARTIST", self.album_artist.as_deref());
        push(&mut fields, "ALBUM", self.album.as_deref());
        if let Some(number) = self.track_number {
            fields.push(("TRACKNUMBER".to_owned(), number.to_string()));
        }
        if let Some(total) = self.track_total {
            fields.push(("TRACKTOTAL".to_owned(), total.to_string()));
        }
        if let Some(number) = self.disc_number {
            fields.push(("DISCNUMBER".to_owned(), number.to_string()));
        }
        if let Some(total) = self.disc_total {
            fields.push(("DISCTOTAL".to_owned(), total.to_string()));
        }
        if let Some(year) = self.year {
            fields.push(("DATE".to_owned(), format!("{year:04}")));
        }
        push(&mut fields, "GENRE", self.genre.as_deref());
        push(&mut fields, "COMMENT", self.comment.as_deref());
        push(&mut fields, "LYRICS", self.lyrics.as_deref());
        if let Some(cover) = &self.cover {
            if !cover.data.is_empty() {
                fields.push((
                    "METADATA_BLOCK_PICTURE".to_owned(),
                    crate::audio_track_splitter::tags::picture_block(cover),
                ));
            }
        }
        fields
    }

    /// Fold the tags read from an input file into this record; a field the
    /// record already carries keeps its value, so an explicit request wins.
    pub fn overlay(&mut self, source: &TrackTags) {
        let take = |slot: &mut Option<String>, value: &Option<String>| {
            if slot.is_none() {
                *slot = value.clone();
            }
        };
        take(&mut self.title, &source.title);
        take(&mut self.artist, &source.artist);
        take(&mut self.album_artist, &source.album_artist);
        take(&mut self.album, &source.album);
        take(&mut self.genre, &source.genre);
        take(&mut self.comment, &source.comment);
        take(&mut self.lyrics, &source.lyrics);
        if self.cover.is_none() {
            self.cover = source.cover.clone();
        }
        let take_u16 = |slot: &mut Option<u16>, value: &Option<u16>| {
            if slot.is_none() {
                *slot = *value;
            }
        };
        take_u16(&mut self.track_number, &source.track_number);
        take_u16(&mut self.track_total, &source.track_total);
        take_u16(&mut self.disc_number, &source.disc_number);
        take_u16(&mut self.disc_total, &source.disc_total);
        take_u16(&mut self.year, &source.year);
    }
}

/// Write a synchsafe integer, the four-byte size encoding ID3 uses.
fn synchsafe(value: u32) -> [u8; 4] {
    [
        ((value >> 21) & 0x7f) as u8,
        ((value >> 14) & 0x7f) as u8,
        ((value >> 7) & 0x7f) as u8,
        (value & 0x7f) as u8,
    ]
}

/// Read a synchsafe integer.
fn read_synchsafe(bytes: &[u8]) -> u32 {
    (((bytes[0] as u32) & 0x7f) << 21)
        | (((bytes[1] as u32) & 0x7f) << 14)
        | (((bytes[2] as u32) & 0x7f) << 7)
        | ((bytes[3] as u32) & 0x7f)
}

/// Apply the ID3v2 unsynchronisation scheme: every `0xFF` followed by `0x00`
/// or `0xE0..=0xFF`, or at the very end of the buffer, gains an inserted
/// `0x00` byte so the payload cannot be mistaken for an MPEG sync pattern.
fn unsynchronise_encode(frames: &[u8]) -> (Vec<u8>, bool) {
    let mut out = Vec::with_capacity(frames.len() + 1);
    let mut changed = false;
    let mut index = 0usize;
    while index < frames.len() {
        let byte = frames[index];
        out.push(byte);
        if byte == 0xff {
            let next = frames.get(index + 1).copied();
            let needs_escape = match next {
                None => true,
                Some(b) => b == 0x00 || (b & 0xe0) == 0xe0,
            };
            if needs_escape {
                out.push(0x00);
                changed = true;
            }
        }
        index += 1;
    }
    (out, changed)
}

/// Undo the unsynchronisation scheme: every escaped null after a full byte is
/// dropped again.
fn unsynchronise_decode(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] == 0xff && index + 1 < bytes.len() && bytes[index + 1] == 0x00 {
            out.push(0xff);
            index += 2;
        } else {
            out.push(bytes[index]);
            index += 1;
        }
    }
    out
}

/// Append one ID3v2.4 frame: the identifier, the synchsafe payload size, the
/// two-byte flags and the payload.
fn push_frame(out: &mut Vec<u8>, id: &[u8; 4], flags: [u8; 2], payload: &[u8]) {
    out.extend_from_slice(id);
    out.extend_from_slice(&synchsafe(payload.len() as u32));
    out.extend_from_slice(&flags);
    out.extend_from_slice(payload);
}

/// The text payload of one frame, or `None` when the value is absent or empty.
fn text_payload(text: Option<&str>) -> Option<Vec<u8>> {
    let text = text.map(str::trim).filter(|t| !t.is_empty())?;
    let mut payload = Vec::with_capacity(1 + text.len());
    payload.push(0x03);
    payload.extend_from_slice(text.as_bytes());
    Some(payload)
}

/// Append one unsynchronised lyrics frame in UTF-8.
fn push_lyrics_frame(out: &mut Vec<([u8; 4], Vec<u8>)>, lyrics: Option<&str>) {
    let Some(lyrics) = lyrics.map(str::trim).filter(|text| !text.is_empty()) else {
        return;
    };
    let mut payload = Vec::with_capacity(5 + lyrics.len());
    payload.push(0x03);
    payload.extend_from_slice(b"eng");
    payload.push(0x00);
    payload.extend_from_slice(lyrics.as_bytes());
    out.push((*b"USLT", payload));
}

/// Append one attached-picture frame.
///
/// The frame names the kind of picture, marks it as the front cover and
/// carries the bytes of the picture itself.
fn push_picture_frame(out: &mut Vec<([u8; 4], Vec<u8>)>, cover: Option<&CoverImage>) {
    let Some(cover) = cover else { return };
    if cover.data.is_empty() {
        return;
    }
    let mime = if cover.mime.trim().is_empty() {
        "image/jpeg"
    } else {
        cover.mime.trim()
    };
    let mut payload = Vec::with_capacity(16 + cover.data.len());
    payload.push(0x03);
    payload.extend_from_slice(mime.as_bytes());
    payload.push(0x00);
    payload.push(0x03);
    payload.push(0x00);
    payload.extend_from_slice(&cover.data);
    out.push((*b"APIC", payload));
}

/// The picture block a Vorbis comment carries, as the text of the field.
///
/// The block is the one the FLAC picture block uses: the kind of the
/// picture, the kind of file it is in, a description, the size of the
/// picture and then the picture itself.
fn picture_block(cover: &CoverImage) -> String {
    let mime = if cover.mime.trim().is_empty() {
        "image/jpeg"
    } else {
        cover.mime.trim()
    };
    let mut block = Vec::with_capacity(32 + cover.data.len());
    block.extend_from_slice(&3u32.to_be_bytes());
    block.extend_from_slice(&(mime.len() as u32).to_be_bytes());
    block.extend_from_slice(mime.as_bytes());
    block.extend_from_slice(&0u32.to_be_bytes());
    block.extend_from_slice(&0u32.to_be_bytes());
    block.extend_from_slice(&0u32.to_be_bytes());
    block.extend_from_slice(&0u32.to_be_bytes());
    block.extend_from_slice(&0u32.to_be_bytes());
    block.extend_from_slice(&(cover.data.len() as u32).to_be_bytes());
    block.extend_from_slice(&cover.data);
    base64::engine::general_purpose::STANDARD.encode(&block)
}

/// Build an ID3v2.4 tag block carrying the record's fields, or `None` when
/// every field is unset.
pub fn build_id3v2(tags: &TrackTags) -> Option<Vec<u8>> {
    build_id3v2_with_cover(tags, None)
}

/// Build an ID3v2.4 tag block carrying the record's fields and, when one is
/// given, the picture the record carries in an `APIC` frame.
///
/// Each frame is unsynchronised on its own and its size is the size of the
/// frame as it is stored, which is the size the specification names. A tag
/// with no field and no picture is `None`.
pub fn build_id3v2_with_cover(tags: &TrackTags, cover: Option<&CoverArt>) -> Option<Vec<u8>> {
    build_id3v2_with_cover_and_extra(tags, cover, &[])
}

/// Build an ID3v2.4 tag block carrying the record's fields, an optional cover
/// picture, and every extra user-defined `TXXX` field, or `None` when none
/// carries anything.
fn build_id3v2_with_cover_and_extra(
    tags: &TrackTags,
    cover: Option<&CoverArt>,
    extra: &[(String, String)],
) -> Option<Vec<u8>> {
    let mut frames: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    {
        let mut push = |id: [u8; 4], payload: Option<Vec<u8>>| {
            if let Some(payload) = payload {
                frames.push((id, payload));
            }
        };
        push(*b"TIT2", text_payload(tags.title.as_deref()));
        push(*b"TPE1", text_payload(tags.artist.as_deref()));
        push(*b"TPE2", text_payload(tags.album_artist.as_deref()));
        push(*b"TALB", text_payload(tags.album.as_deref()));
        if let Some(number) = tags.track_number {
            let mut value = number.to_string();
            if let Some(total) = tags.track_total {
                value.push('/');
                value.push_str(&total.to_string());
            }
            push(*b"TRCK", text_payload(Some(&value)));
        }
        if let Some(number) = tags.disc_number {
            let mut value = number.to_string();
            if let Some(total) = tags.disc_total {
                value.push('/');
                value.push_str(&total.to_string());
            }
            push(*b"TPOS", text_payload(Some(&value)));
        }
        if let Some(year) = tags.year {
            push(*b"TDRC", text_payload(Some(&format!("{year:04}"))));
        }
        push(*b"TCON", text_payload(tags.genre.as_deref()));
        if let Some(comment) = tags.comment.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
            let mut payload = Vec::with_capacity(5 + comment.len());
            payload.push(0x03);
            payload.extend_from_slice(b"eng");
            payload.push(0x00);
            payload.extend_from_slice(comment.as_bytes());
            frames.push((*b"COMM", payload));
        }
    }
    push_lyrics_frame(&mut frames, tags.lyrics.as_deref());
    if let Some(art) = cover {
        frames.push((*b"APIC", crate::cover_art::id3_apic_payload(art)));
    } else {
        push_picture_frame(&mut frames, tags.cover.as_ref());
    }
    for (key, value) in extra {
        let description = key.trim();
        let value = value.trim();
        if description.is_empty() || value.is_empty() {
            continue;
        }
        let mut payload = Vec::with_capacity(2 + description.len() + value.len());
        payload.push(0x03);
        payload.extend_from_slice(description.as_bytes());
        payload.push(0x00);
        payload.extend_from_slice(value.as_bytes());
        frames.push((*b"TXXX", payload));
    }
    if frames.is_empty() {
        return None;
    }
    let mut encoded_frames: Vec<([u8; 4], Vec<u8>)> = Vec::with_capacity(frames.len());
    let mut unsynchronised = false;
    for (id, payload) in frames {
        let (escaped, changed) = unsynchronise_encode(&payload);
        unsynchronised |= changed;
        encoded_frames.push((id, escaped));
    }
    let frame_flags = if unsynchronised {
        [0x00, 0x02]
    } else {
        [0x00, 0x00]
    };
    let mut body = Vec::new();
    for (id, escaped) in encoded_frames {
        push_frame(&mut body, &id, frame_flags, &escaped);
    }
    let mut out = Vec::with_capacity(10 + body.len());
    out.extend_from_slice(b"ID3");
    out.push(0x04);
    out.push(0x00);
    out.push(if unsynchronised { 0x80 } else { 0x00 });
    out.extend_from_slice(&synchsafe(body.len() as u32));
    out.extend_from_slice(&body);
    Some(out)
}

/// Prepend an ID3v2.4 tag to the MPEG frames of one MP3 output.
///
/// When the record carries no tag the frames are returned untouched, so a
/// tags-off split is byte-identical to the untagged encode.
pub fn prepend_id3v2(mpeg: Vec<u8>, tags: &TrackTags) -> Vec<u8> {
    prepend_id3v2_with_cover(mpeg, tags, None)
}

/// Prepend an ID3v2.4 tag and, when one is given, the picture the record
/// carries to the MPEG frames of one MP3 output.
pub fn prepend_id3v2_with_cover(
    mpeg: Vec<u8>,
    tags: &TrackTags,
    cover: Option<&CoverArt>,
) -> Vec<u8> {
    let Some(tag) = build_id3v2_with_cover(tags, cover) else {
        return mpeg;
    };
    let mut out = Vec::with_capacity(tag.len() + mpeg.len());
    out.extend_from_slice(&tag);
    out.extend_from_slice(&mpeg);
    out
}

/// Build an ID3v2.4 tag block carrying the record's fields and every extra
/// user-defined field, or `None` when neither carries anything.
pub fn build_id3v2_with_extra(
    tags: &TrackTags,
    extra: &[(String, String)],
) -> Option<Vec<u8>> {
    build_id3v2_with_cover_and_extra(tags, None, extra)
}

/// Prepend an ID3v2.4 tag carrying the record's fields and every extra
/// user-defined field to the MPEG frames of one MP3.
///
/// The frames are returned untouched when neither the record nor the extra
/// fields carry anything.
pub fn prepend_id3v2_with_extra(
    mpeg: Vec<u8>,
    tags: &TrackTags,
    extra: &[(String, String)],
) -> Vec<u8> {
    let Some(tag) = build_id3v2_with_extra(tags, extra) else {
        return mpeg;
    };
    let mut out = Vec::with_capacity(tag.len() + mpeg.len());
    out.extend_from_slice(&tag);
    out.extend_from_slice(&mpeg);
    out
}

// ---------------------------------------------------------------------------
// Reading tags back out of an input file
// ---------------------------------------------------------------------------

/// Read the ID3 tag at the head of an MP3 input, if one is there.
pub fn parse_id3v2(bytes: &[u8]) -> Option<TrackTags> {
    if bytes.len() < 10 || &bytes[0..3] != b"ID3" {
        return None;
    }
    if (bytes[6] | bytes[7] | bytes[8] | bytes[9]) & 0x80 != 0 {
        return None;
    }
    let major = bytes[3];
    let flags = bytes[5];
    let size = read_synchsafe(&bytes[6..10]) as usize;
    let end = 10usize.checked_add(size)?;
    if bytes.len() < end {
        return None;
    }
    let mut body = &bytes[10..end];
    if flags & 0x40 != 0 {
        // An extended header follows the tag header; its declared size
        // includes its own size field from v2.4 on and excludes it in v2.3.
        if major == 2 {
            body = body.get(4..)?;
        } else if major == 4 {
            let ext_bytes = body.get(0..4)?;
            if (ext_bytes[0] | ext_bytes[1] | ext_bytes[2] | ext_bytes[3]) & 0x80 != 0 {
                return None;
            }
            let ext = read_synchsafe(ext_bytes) as usize;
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
    let unsynchronised;
    let body = if major < 4 && (flags & 0x80 != 0) {
        unsynchronised = unsynchronise_decode(body);
        &unsynchronised[..]
    } else {
        body
    };
    let mut tags = TrackTags::default();
    let mut pos = 0usize;
    let header_len = if major == 2 { 6 } else { 10 };
    while pos + header_len <= body.len() {
        let (id_len, size_len) = if major == 2 { (3, 3) } else { (4, 4) };
        let id = String::from_utf8_lossy(&body[pos..pos + id_len]).into_owned();
        if id.bytes().all(|b| b == 0) {
            break;
        }
        let frame_size = if major >= 4 {
            if (body[pos + 4] | body[pos + 5] | body[pos + 6] | body[pos + 7]) & 0x80 != 0 {
                break;
            }
            read_synchsafe(&body[pos + 4..pos + 8]) as usize
        } else {
            let mut value = 0usize;
            for i in 0..size_len {
                value = (value << 8) | usize::from(body[pos + id_len + i]);
            }
            value
        };
        let frame_flags_b = if major >= 4 { body[pos + 9] } else { 0 };
        let payload_start = pos + header_len;
        let Some(payload_end) = payload_start.checked_add(frame_size) else {
            break;
        };
        if payload_end > body.len() {
            break;
        }
        let raw_payload = &body[payload_start..payload_end];
        let decoded_payload;
        let mut payload = if major >= 4 && ((flags & 0x80 != 0) || (frame_flags_b & 0x02 != 0)) {
            decoded_payload = unsynchronise_decode(raw_payload);
            &decoded_payload[..]
        } else {
            raw_payload
        };
        if major >= 4 && (frame_flags_b & 0x01 != 0) {
            if payload.len() < 4 {
                pos = payload_end;
                continue;
            }
            payload = &payload[4..];
        }
        let mapped = map_text_id(major, &id);
        if let Some(key) = mapped {
            if let Some(text) = decode_text_frame(&key, payload) {
                apply_text_field(&mut tags, &key, &text);
            }
        }
        pos = payload_end;
    }
    Some(tags)
}

/// Map a frame identifier from any revision onto the identifier this module
/// reads, or refuse an identifier it does not carry.
fn map_text_id(major: u8, id: &str) -> Option<String> {
    let normalized = if major == 2 {
        match id {
            "TT2" => "TIT2",
            "TP1" => "TPE1",
            "TP2" => "TPE2",
            "TAL" => "TALB",
            "TRK" => "TRCK",
            "TPA" => "TPOS",
            "TYE" => "TDRC",
            "TCO" => "TCON",
            "COM" => "COMM",
            _ => return None,
        }
    } else {
        id
    };
    match normalized {
        "TIT2" | "TPE1" | "TPE2" | "TALB" | "TRCK" | "TPOS" | "TDRC" | "TYER" | "TCON"
        | "COMM" | "USLT" => Some(normalized.to_owned()),
        _ => None,
    }
}

/// Decode one text frame payload under its declared encoding.
fn decode_text_frame(id: &str, payload: &[u8]) -> Option<String> {
    if payload.is_empty() {
        return None;
    }
    let encoding = payload[0];
    let mut body = &payload[1..];
    let decoded = if (id == "COMM" || id == "USLT") && body.len() >= 4 {
        body = &body[3..];
        let wide = encoding == 0x01 || encoding == 0x02;
        if wide {
            let mut little_endian = encoding == 0x01;
            if body.len() >= 2
                && ((body[0] == 0xff && body[1] == 0xfe)
                    || (body[0] == 0xfe && body[1] == 0xff))
            {
                little_endian = body[0] == 0xff;
                body = &body[2..];
            }
            let mut end = 0usize;
            while end + 2 <= body.len() {
                if body[end] == 0 && body[end + 1] == 0 {
                    break;
                }
                end += 2;
            }
            if end + 2 <= body.len() {
                body = &body[end + 2..];
            } else {
                return None;
            }
            decode_utf16(body, little_endian)
        } else {
            if let Some(end) = body.iter().position(|&byte| byte == 0) {
                body = &body[end + 1..];
            } else {
                return None;
            }
            decode_encoding(encoding, body)?
        }
    } else {
        decode_encoding(encoding, body)?
    };
    let first = decoded.split('\0').next().unwrap_or("").trim();
    if first.is_empty() {
        None
    } else {
        Some(first.to_owned())
    }
}

/// Decode UTF-16 units with an optional byte-order mark overriding the
/// declared byte order.
fn decode_utf16(bytes: &[u8], default_little_endian: bool) -> String {
    let (body, little_endian) = if bytes.len() >= 2 && bytes[0] == 0xff && bytes[1] == 0xfe {
        (&bytes[2..], true)
    } else if bytes.len() >= 2 && bytes[0] == 0xfe && bytes[1] == 0xff {
        (&bytes[2..], false)
    } else {
        (bytes, default_little_endian)
    };
    let units: Vec<u16> = body
        .chunks_exact(2)
        .map(|pair| {
            if little_endian {
                u16::from_le_bytes([pair[0], pair[1]])
            } else {
                u16::from_be_bytes([pair[0], pair[1]])
            }
        })
        .collect();
    String::from_utf16_lossy(&units)
}

/// Decode bytes under one of the four text encodings ID3 defines.
fn decode_encoding(encoding: u8, bytes: &[u8]) -> Option<String> {
    match encoding {
        0x00 => {
            let mut out = String::with_capacity(bytes.len());
            for &byte in bytes {
                out.push(byte as char);
            }
            Some(out)
        }
        0x01 => Some(decode_utf16(bytes, false)),
        0x02 => Some(decode_utf16(bytes, false)),
        0x03 => Some(String::from_utf8_lossy(bytes).into_owned()),
        _ => None,
    }
}

/// Store one decoded ID3 text field into the playback tags.
fn apply_text_field(tags: &mut TrackTags, key: &str, value: &str) {
    let value = value.trim();
    if value.is_empty() {
        return;
    }
    match key {
        "TIT2" => tags.title = Some(value.to_owned()),
        "TPE1" => tags.artist = Some(value.to_owned()),
        "TPE2" => tags.album_artist = Some(value.to_owned()),
        "TALB" => tags.album = Some(value.to_owned()),
        "TRCK" => apply_position(tags, true, value),
        "TPOS" => apply_position(tags, false, value),
        "TDRC" | "TYER" => {
            if let Some(year) = extract_year(value) {
                tags.year = Some(year);
            }
        }
        "TCON" => tags.genre = Some(value.to_owned()),
        "COMM" => tags.comment = Some(value.to_owned()),
        "USLT" => tags.lyrics = Some(value.to_owned()),
        _ => {}
    }
}

/// Read a position field written as `number` or `number/total` into the track
/// or the disc slot without clobbering an existing total when `value` carries
/// only a number (or an existing number when `value` carries only a total).
fn apply_position(tags: &mut TrackTags, track: bool, value: &str) {
    let (number, total) = match value.split_once('/') {
        Some((n, t)) => (n.trim(), t.trim()),
        None => (value.trim(), ""),
    };
    let number = number.parse::<u16>().ok();
    let total = if total.is_empty() {
        None
    } else {
        total.parse::<u16>().ok()
    };
    if track {
        if let Some(number) = number {
            tags.track_number = Some(number);
        }
        if let Some(total) = total {
            tags.track_total = Some(total);
        }
    } else {
        if let Some(number) = number {
            tags.disc_number = Some(number);
        }
        if let Some(total) = total {
            tags.disc_total = Some(total);
        }
    }
}

/// The first four-digit year a text carries, if any.
pub fn extract_year(text: &str) -> Option<u16> {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while start + 4 <= bytes.len() {
        if bytes[start..start + 4].iter().all(u8::is_ascii_digit) {
            if let Ok(year) = text[start..start + 4].parse() {
                return Some(year);
            }
        }
        start += 1;
    }
    None
}

/// Read the Vorbis comment block of a FLAC input.
pub fn parse_flac_tags(bytes: &[u8]) -> Option<TrackTags> {
    if bytes.len() < 4 || &bytes[0..4] != b"fLaC" {
        return None;
    }
    let mut pos = 4usize;
    while pos + 4 <= bytes.len() {
        let block_type = bytes[pos];
        let last = block_type & 0x80 != 0;
        let kind = block_type & 0x7f;
        let length = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | bytes[pos + 3] as usize;
        pos += 4;
        if pos + length > bytes.len() {
            return None;
        }
        if kind == 4 {
            return parse_vorbis_comment(&bytes[pos..pos + length]);
        }
        if last {
            break;
        }
        pos += length;
    }
    None
}

/// Read the Vorbis comment packet of an Ogg input (Vorbis, Opus, or Ogg FLAC)
/// by walking the pages of the first stream: packet one is the identification
/// header, packet two the comment header.
pub fn parse_ogg_tags(bytes: &[u8]) -> Option<TrackTags> {
    let packets = first_stream_packets(bytes, 2)?;
    if packets.len() < 2 {
        return None;
    }
    ogg_comment_tags(&packets[1], packets[0].starts_with(b"\x7fFLAC"))
}

pub(crate) fn ogg_comment_tags(comment_pkt: &[u8], flac: bool) -> Option<TrackTags> {
    if comment_pkt.len() >= 7 && comment_pkt[0] == 0x03 && &comment_pkt[1..7] == b"vorbis" {
        return parse_vorbis_comment(&comment_pkt[7..]);
    }
    if comment_pkt.len() >= 8 && &comment_pkt[0..8] == b"OpusTags" {
        return parse_vorbis_comment(&comment_pkt[8..]);
    }
    if flac && comment_pkt.len() >= 4 {
        let kind = comment_pkt[0] & 0x7f;
        if kind == 4 {
            return parse_vorbis_comment(&comment_pkt[4..]);
        }
    }
    parse_vorbis_comment(comment_pkt)
}

/// Collect the first `count` complete packets of the first Ogg logical stream,
/// properly assembling multi-segment packets spanning lacing runs and pages.
pub(crate) fn first_stream_packets(bytes: &[u8], count: usize) -> Option<Vec<Vec<u8>>> {
    let mut pos = 0usize;
    let mut serial: Option<u32> = None;
    let mut payload: Vec<u8> = Vec::new();
    let mut packets: Vec<Vec<u8>> = Vec::new();
    while pos + 27 <= bytes.len() && packets.len() < count {
        if &bytes[pos..pos + 4] != b"OggS" {
            break;
        }
        let page_serial = u32::from_le_bytes([
            bytes[pos + 14],
            bytes[pos + 15],
            bytes[pos + 16],
            bytes[pos + 17],
        ]);
        let segment_count = usize::from(bytes[pos + 26]);
        if pos + 27 + segment_count > bytes.len() {
            break;
        }
        let table = &bytes[pos + 27..pos + 27 + segment_count];
        let body_len: usize = table.iter().map(|&s| usize::from(s)).sum();
        let body_start = pos + 27 + segment_count;
        if body_start + body_len > bytes.len() {
            break;
        }
        match serial {
            None => serial = Some(page_serial),
            Some(value) if value != page_serial => {
                pos = body_start + body_len;
                continue;
            }
            Some(_) => {}
        }
        let mut cursor = body_start;
        for &segment in table {
            let take = usize::from(segment);
            payload.extend_from_slice(&bytes[cursor..cursor + take]);
            cursor += take;
            if segment < 255 {
                packets.push(std::mem::take(&mut payload));
                if packets.len() >= count {
                    break;
                }
            }
        }
        pos = body_start + body_len;
    }
    Some(packets)
}

/// Decode a Vorbis comment block into the playback tags.
pub fn parse_vorbis_comment(bytes: &[u8]) -> Option<TrackTags> {
    if bytes.len() < 8 {
        return None;
    }
    let vendor_len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let mut pos = 4usize.checked_add(vendor_len)?;
    let count_end = pos.checked_add(4)?;
    if count_end > bytes.len() {
        return None;
    }
    let field_count = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
    pos = count_end;
    let mut tags = TrackTags::default();
    for _ in 0..field_count {
        if pos + 4 > bytes.len() {
            break;
        }
        let field_len = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        pos += 4;
        let Some(field_end) = pos.checked_add(field_len) else {
            break;
        };
        if field_end > bytes.len() {
            break;
        }
        let field = String::from_utf8_lossy(&bytes[pos..field_end]).into_owned();
        pos = field_end;
        let Some((key, value)) = field.split_once('=') else {
            continue;
        };
        let key = key.trim().to_ascii_uppercase();
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        apply_vorbis_field(&mut tags, &key, value);
    }
    Some(tags)
}

/// Store one Vorbis comment field into the playback tags. A position written
/// as `number/total` is read as both.
fn apply_vorbis_field(tags: &mut TrackTags, key: &str, value: &str) {
    match key {
        "TITLE" => tags.title = Some(value.to_owned()),
        "ARTIST" => tags.artist = Some(value.to_owned()),
        "ALBUMARTIST" | "ALBUM ARTIST" => tags.album_artist = Some(value.to_owned()),
        "ALBUM" => tags.album = Some(value.to_owned()),
        "TRACKNUMBER" => apply_position(tags, true, value),
        "TRACKTOTAL" | "TOTALTRACKS" => {
            if let Ok(total) = value.parse::<u16>() {
                tags.track_total = Some(total);
            }
        }
        "DISCNUMBER" => apply_position(tags, false, value),
        "DISCTOTAL" | "TOTALDISCS" => {
            if let Ok(total) = value.parse::<u16>() {
                tags.disc_total = Some(total);
            }
        }
        "DATE" | "YEAR" => {
            if let Some(year) = extract_year(value) {
                tags.year = Some(year);
            }
        }
        "GENRE" => tags.genre = Some(value.to_owned()),
        "COMMENT" => tags.comment = Some(value.to_owned()),
        "DESCRIPTION" => {
            if tags.comment.is_none() {
                tags.comment = Some(value.to_owned());
            }
        }
        "LYRICS" | "UNSYNCEDLYRICS" => tags.lyrics = Some(value.to_owned()),
        "METADATA_BLOCK_PICTURE" => {
            if tags.cover.is_none() {
                tags.cover = read_picture_block(value);
            }
        }
        _ => {}
    }
}

/// Read the picture a Vorbis comment carries back into a picture record.
fn read_picture_block(value: &str) -> Option<CoverImage> {
    use base64::{engine::general_purpose::STANDARD as B64, Engine};
    let block = B64.decode(value.trim().as_bytes()).ok()?;
    if block.len() < 32 {
        return None;
    }
    let mime_len = u32::from_be_bytes([block[4], block[5], block[6], block[7]]) as usize;
    let mime_end = 8 + mime_len;
    if mime_end + 4 > block.len() {
        return None;
    }
    let mime = String::from_utf8_lossy(&block[8..mime_end]).into_owned();
    let mut cursor = mime_end + 4;
    // The description, then the size of the picture, then the picture.
    let description_len = u32::from_be_bytes([
        block[cursor],
        block[cursor + 1],
        block[cursor + 2],
        block[cursor + 3],
    ]) as usize;
    cursor += 4 + description_len;
    cursor += 16; // width, height, depth and colours
    if cursor + 4 > block.len() {
        return None;
    }
    let data_len = u32::from_be_bytes([
        block[cursor],
        block[cursor + 1],
        block[cursor + 2],
        block[cursor + 3],
    ]) as usize;
    cursor += 4;
    if cursor + data_len > block.len() {
        return None;
    }
    Some(CoverImage {
        mime,
        data: block[cursor..cursor + data_len].to_vec(),
    })
}

/// Read the tags one input file carries, in the container's own tag form.
///
/// An input with no tag block reads as an empty record; nothing here fails a
/// split.
pub fn read_input_tags(format: super::stream::InputFormat, bytes: &[u8]) -> TrackTags {
    match format {
        super::stream::InputFormat::Mp3 => parse_id3v2(bytes).unwrap_or_default(),
        super::stream::InputFormat::Flac => parse_flac_tags(bytes).unwrap_or_default(),
        super::stream::InputFormat::Ogg => parse_ogg_tags(bytes).unwrap_or_default(),
        super::stream::InputFormat::Mp4 => {
            super::mp4_audio::read_mp4_tags(bytes).unwrap_or_default()
        }
        super::stream::InputFormat::Aiff => parse_aiff_tags(bytes).unwrap_or_default(),
        _ => TrackTags::default(),
    }
}

/// Read the ID3 chunk an AIFF/AIFC container carries, if one is there.
pub fn parse_aiff_tags(bytes: &[u8]) -> Option<TrackTags> {
    if bytes.len() < 12 || &bytes[0..4] != b"FORM" {
        return None;
    }
    let form_size =
        u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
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
            return parse_id3v2(&bytes[pos..end]);
        }
        pos = end + (size & 1);
    }
    None
}

/// Report the tag form of an output format, for the status surface.
pub fn tag_form(format: super::stream::OutputFormat) -> &'static str {
    match format {
        super::stream::OutputFormat::Mp3 | super::stream::OutputFormat::Mp2 => "ID3v2.4",
        super::stream::OutputFormat::Flac
        | super::stream::OutputFormat::Ogg
        | super::stream::OutputFormat::Opus => "Vorbis comment",
        super::stream::OutputFormat::M4a
        | super::stream::OutputFormat::M4b
        | super::stream::OutputFormat::Alac => "MP4 item list",
        super::stream::OutputFormat::Aiff => "ID3 chunk",
        super::stream::OutputFormat::Wav => "none (container has no tag block)",
        super::stream::OutputFormat::Source => "the source container's own tag form",
    }
}
