use super::{take, Fields, Format, R};
use crate::audio_codecs::ogg::{build_ogg_page, ogg_crc32, write_packet_pages};

fn stream_format(packet: &[u8]) -> R<Format> {
    if packet.starts_with(b"\x01vorbis") {
        return Ok(Format::Vorbis);
    }
    if packet.starts_with(b"OpusHead") && packet.len() >= 19 {
        return Ok(Format::OggOpus);
    }
    if packet.starts_with(b"\x7fFLAC") {
        if packet.len() < 51
            || packet.get(9..13) != Some(b"fLaC")
            || packet[13] & 0x7f != 0
            || u32::from_be_bytes([0, packet[14], packet[15], packet[16]]) != 34
            || u16::from_be_bytes([packet[7], packet[8]]) == 0
        {
            return Err("Invalid Ogg FLAC mapping header".into());
        }
        return Ok(Format::OggFlac);
    }
    Err("Expected one Ogg Vorbis, Opus, or FLAC audio stream".into())
}

fn comment_body<'a>(packet: &'a [u8], format: Format) -> R<&'a [u8]> {
    match format {
        Format::Vorbis => packet
            .strip_prefix(b"\x03vorbis")
            .ok_or_else(|| "Missing Vorbis comments".into()),
        Format::OggOpus => packet
            .strip_prefix(b"OpusTags")
            .ok_or_else(|| "Missing Opus comments".into()),
        Format::OggFlac => {
            if packet.len() < 4 || packet[0] & 0x7f != 4 {
                return Err("Missing Ogg FLAC comments".into());
            }
            let len = (usize::from(packet[1]) << 16)
                | (usize::from(packet[2]) << 8)
                | usize::from(packet[3]);
            if len != packet.len() - 4 {
                return Err("Invalid Ogg FLAC comment block length".into());
            }
            Ok(&packet[4..])
        }
        _ => Err("Unsupported Ogg comment format".into()),
    }
}

fn comment_packet(format: Format, old: &[u8], body: Vec<u8>) -> R<Vec<u8>> {
    let mut packet = match format {
        Format::Vorbis => b"\x03vorbis".to_vec(),
        Format::OggOpus => b"OpusTags".to_vec(),
        Format::OggFlac => {
            if body.len() > 0xff_ffff {
                return Err("Ogg FLAC comments exceed the 24-bit block length".into());
            }
            let mut header = vec![old[0] & 0x80 | 4];
            let size = body.len() as u32;
            header.extend_from_slice(&size.to_be_bytes()[1..]);
            header
        }
        _ => return Err("Unsupported Ogg comment format".into()),
    };
    packet.extend_from_slice(&body);
    Ok(packet)
}

/// Replace the comment header of a single logical Ogg stream. Vorbis and Opus
/// keep their identification packet followed by comments; Ogg FLAC carries a
/// Vorbis comment metadata block after its mapping and STREAMINFO packet.
/// Compressed audio packets remain byte-for-byte intact.
pub(super) fn comments(mut data: &[u8], fields: &mut Fields) -> R<(Format, Vec<u8>)> {
    let mut serial = None;
    let mut seq = 0;
    let mut written = 0;
    let mut out = Vec::new();
    let mut packet = Vec::new();
    let mut format = None;
    let mut complete = false;
    let mut eos = false;
    while !data.is_empty() {
        let start = data;
        let head = take(&mut data, 27)?;
        if &head[..5] != b"OggS\0" || eos {
            return Err("Invalid or chained Ogg stream".into());
        }
        let flags = head[5];
        let granule = u64::from_le_bytes(head[6..14].try_into().unwrap());
        let id = u32::from_le_bytes(head[14..18].try_into().unwrap());
        if id != *serial.get_or_insert(id)
            || u32::from_le_bytes(head[18..22].try_into().unwrap()) != seq
        {
            return Err("Expected one continuous Ogg stream".into());
        }
        let lacing = take(&mut data, usize::from(head[26]))?;
        let mut parts = Vec::new();
        for &n in lacing {
            parts.push(take(&mut data, n.into())?);
        }
        let mut page = start[..start.len() - data.len()].to_vec();
        page[22..26].fill(0);
        if ogg_crc32(&page).to_le_bytes() != head[22..26] {
            return Err("Ogg page checksum mismatch".into());
        }
        eos = flags & 4 != 0;
        if seq == 0 {
            if flags != 2 || parts.len() != 1 || parts[0].len() == 255 {
                return Err("Expected one complete Ogg audio identification packet".into());
            }
            format = Some(stream_format(parts[0])?);
            if fields.replacement.is_some() {
                out.extend_from_slice(&start[..page.len()]);
                written = 1;
            }
        } else if !complete {
            if (flags & 1 != 0) != !packet.is_empty() {
                return Err("Invalid continued Vorbis comments".into());
            }
            for (index, part) in parts.iter().enumerate() {
                packet.extend_from_slice(part);
                if part.len() == 255 {
                    continue;
                }
                let kind = format.ok_or("Missing Ogg identification packet")?;
                let body = comment_body(&packet, kind)?;
                let edited = super::comments(body, fields)?;
                if fields.replacement.is_some() {
                    let new = comment_packet(kind, &packet, edited)?;
                    write_packet_pages(&mut out, id, &mut written, &new, 0, false, false);
                    if index + 1 < parts.len() {
                        out.extend(build_ogg_page(
                            flags & !1,
                            granule,
                            id,
                            written,
                            &parts[index + 1..],
                        ));
                        written += 1;
                    }
                }
                complete = true;
                break;
            }
        } else if fields.replacement.is_some() {
            page[18..22].copy_from_slice(&written.to_le_bytes());
            let crc = ogg_crc32(&page);
            page[22..26].copy_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&page);
            written += 1;
        }
        seq += 1;
    }
    if !complete || !eos {
        return Err("Incomplete Ogg stream".into());
    }
    Ok((format.ok_or("Missing Ogg identification packet")?, out))
}
