use super::{length, take, Fields, Format, R, Slot};

fn sync_size(bytes: &[u8]) -> R<usize> {
    bytes.iter().try_fold(0, |n, &b| {
        if b >= 128 {
            Err("Invalid ID3 sync-safe size".into())
        } else {
            Ok((n << 7) | usize::from(b))
        }
    })
}

fn size(n: usize, sync: bool) -> R<[u8; 4]> {
    if !sync {
        return Ok(length(n)?.to_be_bytes());
    }
    if n > 0x0fff_ffff {
        return Err("ID3 tag size overflow".into());
    }
    Ok([21, 14, 7, 0].map(|shift| ((n >> shift) & 127) as u8))
}

/// Decode one ID3 text frame payload into its text. The encoding byte names
/// the text encoding; `None` marks an encoding this reader refuses.
fn decode_text(data: &[u8]) -> R<Option<String>> {
    let (&encoding, text) = data.split_first().ok_or("Empty ID3 text frame")?;
    Ok(Some(match encoding {
        0 | 3 => String::from_utf8_lossy(text).into_owned(),
        1 | 2 => {
            let little = text.starts_with(&[0xff, 0xfe]);
            let units = text.chunks_exact(2).map(|p| {
                if little {
                    u16::from_le_bytes([p[0], p[1]])
                } else {
                    u16::from_be_bytes([p[0], p[1]])
                }
            });
            char::decode_utf16(units)
                .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
                .collect()
        }
        _ => return Ok(None),
    }))
}

/// The payload of one ID3 text frame: the encoding byte and the text.
/// ID3v2.4 carries UTF-8; ID3v2.3 carries UTF-16 with a byte order mark.
fn text_payload(text: &str, v4: bool) -> Vec<u8> {
    let mut payload = Vec::with_capacity(3 + text.len() * 2);
    if v4 {
        payload.push(0x03);
        payload.extend_from_slice(text.as_bytes());
    } else {
        payload.push(0x01);
        payload.extend_from_slice(&[0xff, 0xfe]);
        for unit in text.encode_utf16() {
            payload.extend_from_slice(&unit.to_le_bytes());
        }
    }
    payload
}

fn gain_frame(data: &[u8], fields: &mut Fields) -> R<bool> {
    let decoded = decode_text(data)?.ok_or("Unsupported ID3 user text encoding")?;
    if let Some((key, value)) = decoded.split_once('\0') {
        return fields.consume(
            key.trim_start_matches('\u{feff}'),
            value.trim_start_matches('\u{feff}'),
        );
    }
    Ok(false)
}

fn tag(data: &[u8], fields: &mut Fields) -> R<(usize, Vec<u8>)> {
    let mut header = *b"ID3\x04\0\0\0\0\0\0";
    let mut used = 0;
    let mut frames = &[][..];
    if data.starts_with(b"ID3") {
        header.copy_from_slice(data.get(..10).ok_or("Truncated ID3 header")?);
        if !matches!(header[3], 3 | 4) || header[5] & !0x20 != 0 {
            return Err("Expected plain ID3v2.3 or ID3v2.4 frames".into());
        }
        used = 10 + sync_size(&header[6..])?;
        frames = data.get(10..used).ok_or("Truncated ID3 tag")?;
    }
    let v4 = header[3] == 4;
    let mut body = Vec::new();
    while !frames.is_empty() && frames[0] != 0 {
        let frame = take(&mut frames, 10)?;
        if !frame[..4]
            .iter()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        {
            return Err("Invalid ID3 frame name".into());
        }
        let n = if v4 {
            sync_size(&frame[4..8])?
        } else {
            u32::from_be_bytes(frame[4..8].try_into().unwrap()) as usize
        };
        let text = take(&mut frames, n)?;
        if &frame[..4] == b"TXXX" {
            if frame[9] != 0 {
                return Err("Unsupported ID3 user text frame flags".into());
            }
            if gain_frame(text, fields)? {
                continue;
            }
        } else if matches!(&frame[..4], b"TALB" | b"TPE2") {
            // The album identity arrives as a text frame of its own.
            let name = if &frame[..4] == b"TALB" { "TALB" } else { "TPE2" };
            let decoded = decode_text(text)?;
            if fields.consume(name, decoded.as_deref().unwrap_or(""))? {
                continue;
            }
        }
        body.extend_from_slice(frame);
        body.extend_from_slice(text);
    }
    if frames.iter().any(|b| *b != 0) {
        return Err("Invalid ID3 padding".into());
    }
    if fields.replacement.is_none() {
        return Ok((used, Vec::new()));
    }
    for (key, value) in fields.additions() {
        let payload = format!("\0{key}\0{value}");
        body.extend_from_slice(b"TXXX");
        body.extend_from_slice(&size(payload.len(), v4)?);
        body.extend_from_slice(&[if v4 { 0x20 } else { 0x40 }, 0]);
        body.extend_from_slice(payload.as_bytes());
    }
    for (slot, id) in [(Slot::Title, *b"TALB"), (Slot::Artist, *b"TPE2")] {
        let Some(value) = fields.album_value(slot) else {
            continue;
        };
        let payload = text_payload(value, v4);
        body.extend_from_slice(&id);
        body.extend_from_slice(&size(payload.len(), v4)?);
        body.extend_from_slice(&[if v4 { 0x20 } else { 0x40 }, 0]);
        body.extend_from_slice(&payload);
    }
    if body.is_empty() {
        return Ok((used, Vec::new()));
    }
    body.extend_from_slice(frames);
    header[6..].copy_from_slice(&size(body.len(), true)?);
    let mut out = header.to_vec();
    out.extend_from_slice(&body);
    Ok((used, out))
}

pub(super) fn embedded(data: &[u8], fields: &mut Fields) -> R<Vec<u8>> {
    let (n, mut bytes) = tag(data, fields)?;
    if n == 0 || data[n..].iter().any(|b| *b != 0) {
        return Err("Invalid embedded ID3 chunk".into());
    }
    if !bytes.is_empty() {
        bytes.extend_from_slice(&data[n..]);
    }
    Ok(bytes)
}

pub(super) fn new_tag(fields: &mut Fields) -> R<Vec<u8>> {
    tag(&[], fields).map(|(_, bytes)| bytes)
}

/// Separate trailing APEv2 and ID3v1 metadata so the decoder cannot
/// mistake a sync pattern in embedded cover art for an audio frame.
fn split_tail(data: &[u8]) -> R<(&[u8], &[u8], &[u8])> {
    let end = if data.len() >= 128 && data[data.len() - 128..].starts_with(b"TAG") {
        data.len() - 128
    } else {
        data.len()
    };
    let (body, tail) = data.split_at(end);
    if end < 32 || !body[end - 32..].starts_with(b"APETAGEX") {
        return Ok((body, &[], tail));
    }
    let footer = &body[end - 32..];
    let size = u32::from_le_bytes(footer[12..16].try_into().unwrap()) as usize;
    let header = if footer[23] & 0x80 != 0 { 32 } else { 0 };
    if size < 32 || size > end - header || footer[8..12] != 2000u32.to_le_bytes() {
        return Err("Invalid APEv2 footer".into());
    }
    let (body, ape) = body.split_at(end - size - header);
    if header > 0 && ape[..20] != footer[..20] {
        return Err("Inconsistent APEv2 header".into());
    }
    Ok((body, ape, tail))
}

/// Input for the MPEG or ADTS decoder, excluding trailing tags.
pub fn elementary_body(data: &[u8]) -> R<&[u8]> {
    split_tail(data).map(|(body, _, _)| body)
}

/// Read legacy fields as well as TXXX. Consolidate writes into ID3 so that
/// readers never see a second, stale gain in a trailing tag.
fn ape_items(ape: &[u8], fields: &mut Fields) -> R<Vec<u8>> {
    if ape.is_empty() {
        return Ok(Vec::new());
    }
    let footer = &ape[ape.len() - 32..];
    let count = u32::from_le_bytes(footer[16..20].try_into().unwrap());
    let header = if footer[23] & 0x80 != 0 { 32 } else { 0 };
    let mut input = &ape[header..ape.len() - 32];
    let mut out = ape[..header].to_vec();
    let mut kept = 0u32;
    for _ in 0..count {
        let start = input;
        let len = super::word(&mut input)?;
        let flags = super::word(&mut input)?;
        let end = input
            .iter()
            .position(|b| *b == 0)
            .ok_or("Missing APEv2 item name")?;
        let name = std::str::from_utf8(&take(&mut input, end + 1)?[..end])
            .map_err(|_| "Invalid APEv2 key")?;
        let value = take(&mut input, len)?;
        if flags & 6 == 0 && fields.consume(name, std::str::from_utf8(value).unwrap_or(""))? {
            continue;
        }
        out.extend_from_slice(&start[..start.len() - input.len()]);
        kept += 1;
    }
    if !input.is_empty() {
        return Err("Unexpected bytes in APEv2 tag".into());
    }
    let end = out.len();
    out.extend_from_slice(footer);
    let size = length(out.len() - header)?;
    for at in [Some(end), (header > 0).then_some(0)].into_iter().flatten() {
        out[at + 12..at + 16].copy_from_slice(&size.to_le_bytes());
        out[at + 16..at + 20].copy_from_slice(&kept.to_le_bytes());
    }
    Ok(out)
}

pub(super) fn elementary(data: &[u8], fields: &mut Fields) -> R<(Format, Vec<u8>)> {
    let (n, mut bytes) = tag(data, fields)?;
    let (stream, ape, tail) = split_tail(&data[n..])?;
    let ape = ape_items(ape, fields)?;
    if stream.len() < 4 || stream[0] != 0xff || stream[1] & 0xe0 != 0xe0 {
        return Err("Expected FLAC, WAVE, AIFF, MPEG audio, ADTS, MP4 or Ogg Vorbis audio".into());
    }
    let format = match (stream[1] >> 1) & 3 {
        0 => Format::Adts,
        1 | 2 => {
            crate::audio_codecs::mpeg_audio::verify_frame_boundaries(
                stream,
                4 - ((stream[1] >> 1) & 3),
            )?;
            Format::Mpeg
        }
        _ => return Err("Unsupported MPEG audio layer".into()),
    };
    if fields.replacement.is_some() {
        bytes.extend_from_slice(stream);
        bytes.extend(ape);
        bytes.extend_from_slice(tail);
    }
    Ok((format, bytes))
}
