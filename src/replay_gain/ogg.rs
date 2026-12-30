use super::{take, Fields, R};
use crate::audio_codecs::ogg::{build_ogg_page, ogg_crc32, write_packet_pages};

/// Vorbis identification ends on the BOS page. Replace only the second
/// packet. Preserve lacing and granule positions of every following packet,
/// including a setup header sharing the last comment page.
pub(super) fn comments(mut data: &[u8], fields: &mut Fields) -> R<Vec<u8>> {
    let mut serial = None;
    let mut seq = 0;
    let mut written = 0;
    let mut out = Vec::new();
    let mut packet = Vec::new();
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
            if flags != 2
                || !parts.first().is_some_and(|p| p.starts_with(b"\x01vorbis"))
                || parts.len() != 1
            {
                return Err("Expected one Ogg Vorbis audio stream".into());
            }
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
                let body = packet
                    .strip_prefix(b"\x03vorbis")
                    .ok_or("Missing Vorbis comments")?;
                let edited = super::comments(body, fields)?;
                if fields.replacement.is_some() {
                    let mut new = b"\x03vorbis".to_vec();
                    new.extend_from_slice(&edited);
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
    Ok(out)
}
