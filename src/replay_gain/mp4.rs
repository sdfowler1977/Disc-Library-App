use super::{Fields, R, Slot};
use crate::library_export::{mp4_body, mp4_box_end, mp4_child, mp4_items};
use crate::media_pipeline::mp4::{encode_ilst_freeform, encode_ilst_text};

// The namespace is part of the freeform item wire format.
const DOMAIN: &str = "com.apple.iTunes";

/// The text of one MP4 item, when the item carries UTF-8 text.
fn item_text(item: &[u8]) -> R<Option<&str>> {
    let Some(body) = mp4_child(item, b"data")? else {
        return Ok(None);
    };
    let Some(head) = body.get(..4) else {
        return Ok(None);
    };
    // The data box names its kind in the low 24 bits of its flags: 1 is UTF-8 text.
    if u32::from_be_bytes([0, head[1], head[2], head[3]]) != 1 {
        return Ok(None);
    }
    Ok(body.get(8..).and_then(|b| std::str::from_utf8(b).ok()))
}

fn items(list: &[u8], fields: &mut Fields) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < list.len() {
        let end = mp4_box_end(list, at).ok_or("Invalid MP4 item length")?;
        let mut removed = false;
        let kind = &list[at + 4..at + 8];
        if kind == b"----" {
            let item = &list[mp4_body(list, at)..end];
            let text = |id, skip| -> R<Option<&str>> {
                Ok(mp4_child(item, id)?
                    .and_then(|b| b.get(skip..))
                    .and_then(|b| std::str::from_utf8(b).ok()))
            };
            if text(b"mean", 4)? == Some(DOMAIN) {
                if let Some(name) = text(b"name", 4)? {
                    removed = fields.consume(name, text(b"data", 8)?.unwrap_or(""))?;
                }
            }
        } else if matches!(kind, b"\xa9alb" | b"aART") {
            // The album identity arrives as an item of its own. The title
            // fourcc carries a raw copyright byte that is not valid UTF-8.
            let item = &list[mp4_body(list, at)..end];
            let name = match kind {
                b"\xa9alb" => "album",
                _ => "albumartist",
            };
            removed = fields.consume(name, item_text(item)?.unwrap_or(""))?;
        }
        if !removed && fields.replacement.is_some() {
            out.extend_from_slice(&list[at..end]);
        }
        at = end;
    }
    for (name, value) in fields.additions() {
        out.extend(encode_ilst_freeform(DOMAIN, name, &value));
    }
    for (slot, fourcc) in [(Slot::Title, b"\xa9alb"), (Slot::Artist, b"aART")] {
        if let Some(value) = fields.album_value(slot) {
            out.extend(encode_ilst_text(fourcc, value));
        }
    }
    Ok(out)
}

pub(super) fn metadata(data: &[u8], fields: &mut Fields) -> R<Vec<u8>> {
    let movie = mp4_child(data, b"moov")?.ok_or("Missing MP4 movie header")?;
    if mp4_child(movie, b"mvex")?.is_some() {
        return Err("Fragmented MP4 requires fragment offset updates".into());
    }
    let mut list = None;
    for parent in mp4_child(movie, b"udta")?.into_iter().chain([movie]) {
        if let Some(meta) = mp4_child(parent, b"meta")? {
            if let Some(values) = mp4_child(meta, b"ilst")? {
                if list.replace(values).is_some() {
                    return Err("Ambiguous MP4 item lists".into());
                }
            }
        }
    }
    if fields.replacement.is_none() {
        return items(list.unwrap_or_default(), fields);
    }
    let updated = items(list.unwrap_or_default(), fields)?;
    if updated == list.unwrap_or_default() {
        return Ok(data.to_vec());
    }
    mp4_items(data, &updated)
}
