// ---------------------------------------------------------------------------
// MP4 family (moov/udta/meta/ilst and QuickTime udta)
// ---------------------------------------------------------------------------

const MP4_ATOMS: [([u8; 4], &str); 22] = [
    (*b"\xa9nam", "title"),
    (*b"\xa9ART", "artist"),
    (*b"\xa9alb", "album"),
    (*b"\xa9day", "date"),
    (*b"\xa9gen", "genre"),
    (*b"\xa9cmt", "comment"),
    (*b"trkn", "track"),
    (*b"tvsh", "show"),
    (*b"tvsn", "season"),
    (*b"tven", "episode"),
    (*b"cprt", "copyright"),
    (*b"aART", "album_artist"),
    (*b"\xa9wrt", "composer"),
    (*b"disk", "disc"),
    (*b"\xa9grp", "grouping"),
    (*b"tmpo", "bpm"),
    (*b"\xa9lyr", "lyrics"),
    (*b"tvnn", "network"),
    (*b"ldes", "synopsis"),
    (*b"sonm", "sort_title"),
    (*b"soar", "sort_artist"),
    (*b"soal", "sort_album"),
];

const MP4_FREEFORM_MEAN: &str = "com.apple.iTunes";

fn mp4_freeform_name(tag: &str) -> Option<&'static str> {
    Some(match tag {
        "conductor" => "CONDUCTOR",
        "subtitle" => "SUBTITLE",
        "publisher" => "PUBLISHER",
        "isrc" => "ISRC",
        "catalog_number" => "CATALOGNUMBER",
        _ => return None,
    })
}

fn mp4_freeform_canonical(name: &str) -> Option<&'static str> {
    match name.trim().to_ascii_uppercase().as_str() {
        "CONDUCTOR" => Some("conductor"),
        "SUBTITLE" => Some("subtitle"),
        "PUBLISHER" | "LABEL" => Some("publisher"),
        "ISRC" => Some("isrc"),
        "CATALOGNUMBER" | "CATALOG_NUMBER" => Some("catalog_number"),
        _ => None,
    }
}

fn mp4_parse_freeform(raw: &[u8]) -> Option<(String, String, String)> {
    let header = if raw.starts_with(&1u32.to_be_bytes()) {
        16
    } else {
        8
    };
    let parts = parse_mp4_boxes(raw, header, raw.len()).ok()?;
    let mut mean = String::new();
    let mut name = String::new();
    let mut value = None;
    for part in parts {
        let payload = &raw[part.start + part.header..part.end];
        if part.ty == *b"mean" {
            let text = payload.strip_prefix(&[0, 0, 0, 0]).unwrap_or(payload);
            mean = String::from_utf8_lossy(text).trim_end_matches('\0').to_owned();
        } else if part.ty == *b"name" {
            let text = payload.strip_prefix(&[0, 0, 0, 0]).unwrap_or(payload);
            name = String::from_utf8_lossy(text).trim_end_matches('\0').to_owned();
        } else if part.ty == *b"data" && value.is_none() {
            let (_, val_bytes) = mp4_data_value(payload);
            value = Some(
                String::from_utf8_lossy(val_bytes)
                    .trim_end_matches('\0')
                    .to_owned(),
            );
        }
    }
    if name.is_empty() {
        return None;
    }
    Some((mean, name, value.unwrap_or_default()))
}

fn mp4_freeform_item(mean: &str, name: &str, value: &str) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&full_box(b"mean", 0, 0, mean.as_bytes()));
    body.extend_from_slice(&full_box(b"name", 0, 0, name.as_bytes()));
    let mut data_body = Vec::with_capacity(4 + value.len());
    data_body.extend_from_slice(&[0, 0, 0, 0]);
    data_body.extend_from_slice(value.as_bytes());
    body.extend_from_slice(&full_box(b"data", 0, 1, &data_body));
    box_wrap(b"----", &body)
}

fn mp4_item_tag(ty: &[u8; 4], raw: &[u8]) -> Option<&'static str> {
    if let Some(tag) = mp4_tag(ty) {
        return Some(tag);
    }
    if ty == b"----" {
        if let Some((_, name, _)) = mp4_parse_freeform(raw) {
            return mp4_freeform_canonical(&name);
        }
    }
    None
}

fn mp4_atom(tag: &str) -> Option<[u8; 4]> {
    MP4_ATOMS
        .iter()
        .find(|(_, name)| *name == tag)
        .map(|(atom, _)| *atom)
}

fn mp4_tag(ty: &[u8; 4]) -> Option<&'static str> {
    MP4_ATOMS
        .iter()
        .find(|(atom, _)| atom == ty)
        .map(|(_, name)| *name)
}

fn mp4_private_item(ty: &[u8; 4], raw: &[u8]) -> bool {
    if matches!(ty, b"\xa9too" | b"\xa9enc") {
        return true;
    }
    if ty == b"----" {
        let header = if raw.starts_with(&1u32.to_be_bytes()) {
            16
        } else {
            8
        };
        if let Ok(parts) = parse_mp4_boxes(raw, header, raw.len()) {
            return parts.iter().any(|part| {
                if part.ty != *b"name" {
                    return false;
                }
                // Some writers emit a plain text atom, others a versioned
                // full box. Never blindly discard the first four key bytes.
                let payload = &raw[part.start + part.header..part.end];
                let name = payload.strip_prefix(&[0, 0, 0, 0]).unwrap_or(payload);
                identity_field(&String::from_utf8_lossy(name))
            });
        }
        // Opaque free-form content remains byte-identical when its key cannot
        // be classified.
        return false;
    }
    if let Ok(name) = std::str::from_utf8(ty) {
        return identity_field(name);
    }
    false
}

struct Mp4FileSpan {
    ty: [u8; 4],
    start: u64,
    end: u64,
    header: u64,
}

fn scan_mp4_boxes_file(file: &mut File, lo: u64, hi: u64) -> R<Vec<Mp4FileSpan>> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos + 8 <= hi {
        let hdr = read_at_exact::<8>(file, pos)?;
        let raw = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let ty = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let (header, total) = if raw == 1 {
            if pos + 16 > hi {
                return Err("A 64-bit box size does not fit".into());
            }
            let wide = read_at_exact::<8>(file, pos + 8)?;
            (16u64, u64::from_be_bytes(wide))
        } else if raw == 0 {
            (8u64, hi - pos)
        } else {
            (8u64, raw)
        };
        if total < header || pos.checked_add(total).is_none_or(|end| end > hi) {
            return Err(format!(
                "The {} box at byte {pos} does not fit its container",
                fourcc(&ty)
            ));
        }
        reserve_entry(&mut out, "MP4 box spans")?;
        out.push(Mp4FileSpan {
            ty,
            start: pos,
            end: pos + total,
            header,
        });
        pos += total;
    }
    if pos != hi {
        return Err(format!(
            "The container has {} trailing bytes after its last box",
            hi - pos
        ));
    }
    Ok(out)
}

struct Mp4Span {
    ty: [u8; 4],
    start: usize,
    end: usize,
    header: usize,
}

fn parse_mp4_boxes(buf: &[u8], lo: usize, hi: usize) -> R<Vec<Mp4Span>> {
    if lo > hi || hi > buf.len() {
        return Err("Invalid MP4 child box bounds".into());
    }
    let mut out = Vec::new();
    let mut pos = lo;
    while pos + 8 <= hi {
        let raw = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        let ty = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
        let (header, total) = if raw == 1 {
            if pos + 16 > hi {
                return Err("A 64-bit box size does not fit".into());
            }
            let big = u64::from_be_bytes([
                buf[pos + 8],
                buf[pos + 9],
                buf[pos + 10],
                buf[pos + 11],
                buf[pos + 12],
                buf[pos + 13],
                buf[pos + 14],
                buf[pos + 15],
            ]) as usize;
            (16usize, big)
        } else if raw == 0 {
            (8usize, hi - pos)
        } else {
            (8usize, raw)
        };
        if total < header || total > hi - pos {
            return Err(format!(
                "The {} box at byte {pos} does not fit its container",
                fourcc(&ty)
            ));
        }
        reserve_entry(&mut out, "MP4 box spans")?;
        out.push(Mp4Span {
            ty,
            start: pos,
            end: pos + total,
            header,
        });
        pos += total;
    }
    if pos != hi {
        return Err(format!(
            "The container has {} trailing bytes after its last box",
            hi - pos
        ));
    }
    Ok(out)
}

fn box_wrap(ty: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let total = 8u64 + payload.len() as u64;
    if let Ok(len32) = u32::try_from(total) {
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&len32.to_be_bytes());
        out.extend_from_slice(ty);
        out.extend_from_slice(payload);
        out
    } else {
        let wide = 16u64 + payload.len() as u64;
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(ty);
        out.extend_from_slice(&wide.to_be_bytes());
        out.extend_from_slice(payload);
        out
    }
}

fn full_box(ty: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + payload.len());
    body.push(version);
    body.extend_from_slice(&flags.to_be_bytes()[1..]);
    body.extend_from_slice(payload);
    box_wrap(ty, &body)
}

fn mp4_text_item(ty: &[u8; 4], text: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + text.len());
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(text.as_bytes());
    box_wrap(ty, &full_box(b"data", 0, 1, &body))
}

/// A number item carries a big-endian integer of the type 21.
fn mp4_number_item(ty: &[u8; 4], value: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(8);
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(&value.to_be_bytes());
    box_wrap(ty, &full_box(b"data", 0, 21, &body))
}

/// A trkn item carries a four-byte locale, two reserved bytes, the track
/// number, the total and two more reserved bytes.
fn mp4_trkn_item(track: u16, total: u16) -> Vec<u8> {
    let mut body = Vec::with_capacity(12);
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(&[0, 0]);
    body.extend_from_slice(&track.to_be_bytes());
    body.extend_from_slice(&total.to_be_bytes());
    body.extend_from_slice(&[0, 0]);
    box_wrap(b"trkn", &full_box(b"data", 0, 0, &body))
}

/// A disk item carries a four-byte locale, two reserved bytes, the disc
/// number and total disc count.
fn mp4_disk_item(disc: u16, total: u16) -> Vec<u8> {
    let mut body = Vec::with_capacity(10);
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(&[0, 0]);
    body.extend_from_slice(&disc.to_be_bytes());
    body.extend_from_slice(&total.to_be_bytes());
    box_wrap(b"disk", &full_box(b"data", 0, 0, &body))
}

/// A tmpo item carries a two-byte big-endian unsigned tempo integer (type 21).
fn mp4_tmpo_item(bpm: u16) -> Vec<u8> {
    let mut body = Vec::with_capacity(6);
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(&bpm.to_be_bytes());
    box_wrap(b"tmpo", &full_box(b"data", 0, 21, &body))
}

fn mp4_covr_item(mime: &str, data: &[u8]) -> R<Vec<u8>> {
    let data_type = match mime {
        "image/jpeg" | "image/jpg" => 13u32,
        "image/png" => 14u32,
        _ => return Err(format!("MP4 cover artwork requires image/jpeg or image/png, got {mime:?}")),
    };
    let mut body = Vec::with_capacity(4 + data.len());
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(data);
    Ok(box_wrap(b"covr", &full_box(b"data", 0, data_type, &body)))
}

fn mp4_covr_pictures(item: &[u8], budget: &IoBudget) -> R<Vec<Value>> {
    let outer_spans = parse_mp4_boxes(item, 0, item.len())?;
    let Some(outer) = outer_spans.first() else {
        return Ok(Vec::new());
    };
    let mut pictures = Vec::new();
    for data in parse_mp4_boxes(item, outer.start + outer.header, outer.end)? {
        if data.ty != *b"data" {
            continue;
        }
        let payload = &item[data.start + data.header..data.end];
        let (kind, bytes) = mp4_data_value(payload);
        let mime = match kind {
            13 => "image/jpeg",
            14 => "image/png",
            _ => continue,
        };
        if bytes.is_empty() {
            continue;
        }
        budget.check_allocation(bytes.len() as u64, "MP4 cover picture")?;
        reserve_entry(&mut pictures, "MP4 cover pictures")?;
        pictures.push(json!({"mime": mime, "data_hex": flac_hex(bytes)?}));
    }
    Ok(pictures)
}

/// QuickTime international text atom: `[u16 byte_len][u16 iso_lang][utf8 bytes]`.
fn mp4_quicktime_item(ty: &[u8; 4], text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut body = Vec::with_capacity(4 + bytes.len());
    body.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
    body.extend_from_slice(&[0x55, 0xC4]);
    body.extend_from_slice(bytes);
    box_wrap(ty, &body)
}

/// Decode a QuickTime `udta` international text atom record:
/// `[u16 byte_len][u16 lang_code][byte_len bytes of text]`, supporting any
/// Macintosh or ISO 639-2/T language code, multi-language records, UTF-8,
/// Latin-1, and BOM-marked UTF-16BE / UTF-16LE.
fn mp4_quicktime_value(payload: &[u8]) -> Option<String> {
    if payload.len() < 4 {
        return None;
    }
    let byte_len = u16::from_be_bytes([payload[0], payload[1]]) as usize;
    let text_bytes = if 4 + byte_len <= payload.len() {
        &payload[4..4 + byte_len]
    } else if payload.starts_with(&[0x55, 0xC4]) {
        // Legacy layout where language code precedes length.
        let len = u16::from_be_bytes([payload[2], payload[3]]) as usize;
        let rest = payload.get(4..)?;
        &rest[..len.min(rest.len())]
    } else {
        payload
    };
    if text_bytes.is_empty() {
        return None;
    }
    let text = if text_bytes.starts_with(&[0xFE, 0xFF]) {
        decode_utf16_be(&text_bytes[2..])
    } else if text_bytes.starts_with(&[0xFF, 0xFE]) {
        decode_utf16_le(&text_bytes[2..])
    } else {
        match std::str::from_utf8(text_bytes) {
            Ok(s) => s.to_owned(),
            Err(_) => decode_latin1(text_bytes),
        }
    };
    let cleaned = text.trim_start_matches('\u{feff}').trim_end_matches('\0');
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_owned())
    }
}

/// The data type of an ilst data box and the bytes of its value.
fn mp4_data_value(payload: &[u8]) -> (u32, &[u8]) {
    let word = |index: usize| -> u32 {
        match payload.get(index..index + 4) {
            Some(slice) => u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]),
            None => 0,
        }
    };
    let known = |value: u32| {
        matches!(
            value,
            0 | 1 | 2 | 13 | 14 | 21 | 22 | 65 | 66 | 67 | 74 | 75 | 76 | 77
        )
    };
    let first = word(0);
    let second = word(4);
    if first == 0 && second != 0 && known(second) {
        return (second, payload.get(12..).unwrap_or(&[]));
    }
    if known(first) {
        return (first, payload.get(8..).unwrap_or(&[]));
    }
    (first, payload.get(8..).unwrap_or(&[]))
}

fn mp4_trkn_fields(payload: &[u8]) -> Option<(u16, u16)> {
    for offset in [8usize, 12] {
        let Some(value) = payload.get(offset..) else {
            continue;
        };
        if value.len() < 6 {
            continue;
        }
        let track = u16::from_be_bytes([value[2], value[3]]);
        let total = u16::from_be_bytes([value[4], value[5]]);
        if track != 0 || total != 0 {
            return Some((track, total));
        }
    }
    None
}

fn mp4_integer_value(value: &[u8]) -> Option<String> {
    if value.is_empty() || value.len() > 4 {
        return None;
    }
    let mut number = 0i64;
    for byte in value {
        number = (number << 8) | i64::from(*byte);
    }
    let bits = 8 * value.len();
    let sign = 1i64 << (bits - 1);
    if number & sign != 0 {
        number -= 1i64 << bits;
    }
    Some(number.to_string())
}

fn mp4_unsigned_value(value: &[u8]) -> Option<String> {
    if value.is_empty() || value.len() > 4 {
        return None;
    }
    let mut number = 0u64;
    for byte in value {
        number = (number << 8) | u64::from(*byte);
    }
    Some(number.to_string())
}

fn mp4_item_value(ty: &[u8; 4], item: &[u8]) -> Option<String> {
    if ty == b"----" {
        let (_, _, value) = mp4_parse_freeform(item)?;
        return if value.is_empty() { None } else { Some(value) };
    }
    let Ok(outer_spans) = parse_mp4_boxes(item, 0, item.len()) else {
        return None;
    };
    let Some(outer) = outer_spans.first() else {
        return None;
    };
    let Ok(spans) = parse_mp4_boxes(item, outer.start + outer.header, outer.end) else {
        return None;
    };
    let Some(data) = spans.first() else {
        return None;
    };
    if data.ty != *b"data" {
        return None;
    }
    let payload = &item[data.start + data.header..data.end];
    if ty == b"trkn" || ty == b"disk" {
        let (track, total) = mp4_trkn_fields(payload)?;
        return Some(if total > 0 {
            format!("{track}/{total}")
        } else {
            track.to_string()
        });
    }
    let (kind, value) = mp4_data_value(payload);
    if ty == b"tmpo" && (kind == 21 || kind == 22 || kind == 0) {
        return mp4_unsigned_value(value);
    }
    if kind == 21 {
        return mp4_integer_value(value);
    }
    if value.is_empty() {
        return None;
    }
    Some(
        String::from_utf8_lossy(value)
            .trim_end_matches('\0')
            .to_owned(),
    )
}

fn mp4_trkn_total(item: &[u8]) -> u16 {
    let Ok(outer_spans) = parse_mp4_boxes(item, 0, item.len()) else {
        return 0;
    };
    let Some(outer) = outer_spans.first() else {
        return 0;
    };
    let Ok(spans) = parse_mp4_boxes(item, outer.start + outer.header, outer.end) else {
        return 0;
    };
    let Some(data) = spans.first() else {
        return 0;
    };
    if data.ty != *b"data" {
        return 0;
    }
    let payload = &item[data.start + data.header..data.end];
    mp4_trkn_fields(payload).map_or(0, |(_, total)| total)
}

fn read_mp4_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let spans = scan_mp4_boxes_file(file, 0, file_len)?;
    let moov_file = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let moov_bytes = budget.read_exact_at(
        file,
        moov_file.start,
        moov_file.end - moov_file.start,
        "MP4 moov box",
    )?;
    let moov = Mp4Span {
        ty: *b"moov",
        start: 0,
        end: moov_bytes.len(),
        header: moov_file.header as usize,
    };
    let mut tags = TagMap::new();
    if let Some(ilst) = find_ilst(&moov_bytes, &moov)? {
        for item in parse_mp4_boxes(&moov_bytes, ilst.start + ilst.header, ilst.end)? {
            let raw = &moov_bytes[item.start..item.end];
            if let Some(tag) = mp4_item_tag(&item.ty, raw) {
                if !tags.contains_key(tag) {
                    if let Some(value) = mp4_item_value(&item.ty, raw) {
                        if !value.is_empty() {
                            tags.insert(tag.to_owned(), value);
                        }
                    }
                }
            }
        }
    }
    for (tag, value) in mp4_quicktime_tags(&moov_bytes, &moov) {
        tags.entry(tag.to_owned()).or_insert(value);
    }
    Ok(tags)
}

fn mp4_quicktime_spans(bytes: &[u8], moov: &Mp4Span) -> Vec<Mp4Span> {
    let mut out = Vec::new();
    let Ok(moov_children) = parse_mp4_boxes(bytes, moov.start + moov.header, moov.end) else {
        return out;
    };
    let Some(udta) = moov_children.iter().find(|span| span.ty == *b"udta") else {
        return out;
    };
    let Ok(udta_children) = parse_mp4_boxes(bytes, udta.start + udta.header, udta.end) else {
        return out;
    };
    for span in &udta_children {
        if mp4_tag(&span.ty).is_some() {
            out.push(Mp4Span {
                ty: span.ty,
                start: span.start,
                end: span.end,
                header: span.header,
            });
        }
    }
    out
}

fn mp4_quicktime_tags(bytes: &[u8], moov: &Mp4Span) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    for span in mp4_quicktime_spans(bytes, moov) {
        let Some(tag) = mp4_tag(&span.ty) else {
            continue;
        };
        let payload = &bytes[span.start + span.header..span.end];
        if let Some(value) = mp4_quicktime_value(payload) {
            if !value.is_empty() {
                out.push((tag, value));
            }
        }
    }
    out
}

fn parse_mp4_track(value: &str) -> R<(u16, Option<u16>)> {
    let mut parts = value.split('/');
    let count = parts.next().unwrap_or(value).trim();
    let count = count
        .parse::<u32>()
        .map_err(|_| format!("The track tag {value:?} must be a whole number"))?;
    if count > u16::MAX as u32 {
        return Err(format!(
            "The track tag {count} exceeds the MP4 track range of 65535"
        ));
    }
    let total = match parts.next() {
        None => None,
        Some(text) => {
            let text = text.trim();
            let total = text.parse::<u32>().map_err(|_| {
                format!("The track tag {value:?} must name a whole number and a whole total")
            })?;
            if total > u16::MAX as u32 {
                return Err(format!(
                    "The track tag {total} exceeds the MP4 track range of 65535"
                ));
            }
            Some(total as u16)
        }
    };
    Ok((count as u16, total))
}

fn build_mp4_item(tag: &str, value: &str, trkn_total: u16, disk_total: u16) -> R<Vec<u8>> {
    if let Some(name) = mp4_freeform_name(tag) {
        return Ok(mp4_freeform_item(MP4_FREEFORM_MEAN, name, value));
    }
    let atom =
        mp4_atom(tag).ok_or_else(|| format!("The MP4 container has no atom for the {tag} tag"))?;
    if tag == "track" {
        let (track, total) = parse_mp4_track(value)?;
        return Ok(mp4_trkn_item(track, total.unwrap_or(trkn_total)));
    }
    if tag == "disc" {
        let (disc, total) = parse_mp4_track(value)?;
        return Ok(mp4_disk_item(disc, total.unwrap_or(disk_total)));
    }
    if tag == "bpm" {
        let bpm = value
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("The bpm tag {value:?} must be a whole number"))?;
        if bpm > u16::MAX as u32 {
            return Err(format!("The bpm tag {bpm} exceeds the MP4 tempo range of 65535"));
        }
        return Ok(mp4_tmpo_item(bpm as u16));
    }
    if matches!(tag, "season" | "episode") {
        let number = tag_number(value)
            .parse::<u32>()
            .map_err(|_| format!("The {tag} tag {value:?} must be a whole number"))?;
        if number > i32::MAX as u32 {
            return Err(format!(
                "The {tag} tag {number} exceeds the MP4 number range of 2147483647"
            ));
        }
        return Ok(mp4_number_item(&atom, number));
    }
    Ok(mp4_text_item(&atom, value))
}

fn mp4_atom_label(ty: &[u8; 4]) -> String {
    ty.iter().map(|&b| char::from(b)).collect()
}

fn mp4_atom_from_label(label: &str) -> R<[u8; 4]> {
    let mut bytes = [0u8; 4];
    let mut count = 0usize;
    for ch in label.chars() {
        if count >= 4 {
            return Err(format!("MP4 atom {label:?} must be 4 Latin-1 characters"));
        }
        let code = u8::try_from(ch as u32)
            .map_err(|_| format!("MP4 atom {label:?} must be 4 Latin-1 characters"))?;
        if code < 0x20 || code == 0x7F {
            return Err(format!("MP4 atom {label:?} contains a control byte"));
        }
        bytes[count] = code;
        count += 1;
    }
    if count != 4 {
        return Err(format!("MP4 atom {label:?} must be 4 Latin-1 characters"));
    }
    Ok(bytes)
}

fn mp4_fields(path: &Path, budget: &IoBudget) -> R<Value> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let spans = scan_mp4_boxes_file(&mut file, 0, file_len)?;
    let moov_file = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let moov_bytes = budget.read_exact_at(
        &mut file,
        moov_file.start,
        moov_file.end - moov_file.start,
        "MP4 moov box",
    )?;
    let moov = Mp4Span {
        ty: *b"moov",
        start: 0,
        end: moov_bytes.len(),
        header: moov_file.header as usize,
    };
    let mut items = Vec::new();
    let mut freeform = Vec::new();
    let mut pictures = Vec::new();
    if let Some(ilst) = find_ilst(&moov_bytes, &moov)? {
        for item in parse_mp4_boxes(&moov_bytes, ilst.start + ilst.header, ilst.end)? {
            check_cancelled()?;
            let raw = &moov_bytes[item.start..item.end];
            if mp4_private_item(&item.ty, raw) {
                continue;
            }
            if item.ty == *b"covr" {
                pictures.extend(mp4_covr_pictures(raw, budget)?);
            } else if item.ty == *b"----" {
                if let Some((mean, name, value)) = mp4_parse_freeform(raw) {
                    if !identity_field(&name) {
                        reserve_entry(&mut freeform, "MP4 freeform items")?;
                        freeform.push(json!({"mean": mean, "name": name, "value": value}));
                    }
                }
            } else if let Some(value) = mp4_item_value(&item.ty, raw) {
                reserve_entry(&mut items, "MP4 items")?;
                items.push(json!({"atom": mp4_atom_label(&item.ty), "value": value}));
            }
        }
    } else {
        for span in mp4_quicktime_spans(&moov_bytes, &moov) {
            check_cancelled()?;
            let raw = &moov_bytes[span.start..span.end];
            if mp4_private_item(&span.ty, raw) {
                continue;
            }
            let payload = &moov_bytes[span.start + span.header..span.end];
            if let Some(value) = mp4_quicktime_value(payload) {
                reserve_entry(&mut items, "MP4 items")?;
                items.push(json!({"atom": mp4_atom_label(&span.ty), "value": value}));
            }
        }
    }
    Ok(json!({
        "container": "mp4",
        "items": items,
        "freeform": freeform,
        "pictures": pictures,
    }))
}

fn parse_mp4_extended_fields(
    fields: &Value,
    budget: &IoBudget,
) -> R<Vec<(Vec<u8>, Option<String>)>> {
    let obj = fields.as_object().ok_or("MP4 fields must be an object")?;
    for key in obj.keys() {
        if !matches!(key.as_str(), "container" | "items" | "freeform" | "pictures") {
            return Err(format!("Unknown MP4 fields key {key:?}"));
        }
    }
    if obj.get("container").and_then(Value::as_str) != Some("mp4") {
        return Err("MP4 fields require container mp4".into());
    }
    let raw_items = obj
        .get("items")
        .and_then(Value::as_array)
        .ok_or("MP4 items must be an array")?;
    let raw_freeform = match obj.get("freeform") {
        Some(Value::Array(v)) => v.as_slice(),
        None => &[],
        Some(_) => return Err("MP4 freeform must be an array".into()),
    };
    let raw_pictures = match obj.get("pictures") {
        Some(Value::Array(v)) => v.as_slice(),
        None => &[],
        Some(_) => return Err("MP4 pictures must be an array".into()),
    };
    let mut out = Vec::new();
    for entry in raw_items {
        check_cancelled()?;
        let item = entry.as_object().ok_or("MP4 item must be an object")?;
        if item.len() != 2 || !item.contains_key("atom") || !item.contains_key("value") {
            return Err("MP4 item requires atom and value only".into());
        }
        let atom_str = item["atom"].as_str().ok_or("MP4 item atom must be text")?;
        let value = item["value"]
            .as_str()
            .ok_or("MP4 item value must be text")?;
        let ty = mp4_atom_from_label(atom_str)?;
        if ty == *b"----" || ty == *b"covr" || mp4_private_item(&ty, &[]) {
            return Err(format!("MP4 atom {atom_str:?} is not allowed in items"));
        }
        let encoded = if let Some(tag) = mp4_tag(&ty) {
            build_mp4_item(tag, value, 0, 0)?
        } else {
            mp4_text_item(&ty, value)
        };
        reserve_entry(&mut out, "MP4 items")?;
        out.push((encoded, mp4_tag(&ty).map(str::to_owned)));
    }
    for entry in raw_freeform {
        check_cancelled()?;
        let item = entry
            .as_object()
            .ok_or("MP4 freeform entry must be an object")?;
        for k in item.keys() {
            if !matches!(k.as_str(), "mean" | "name" | "value") {
                return Err(format!("Unknown MP4 freeform field {k:?}"));
            }
        }
        let mean = item
            .get("mean")
            .and_then(Value::as_str)
            .unwrap_or(MP4_FREEFORM_MEAN);
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .ok_or("MP4 freeform name must be text")?;
        let value = item
            .get("value")
            .and_then(Value::as_str)
            .ok_or("MP4 freeform value must be text")?;
        if mean.is_empty()
            || name.is_empty()
            || identity_field(name)
            || mean.contains('\0')
            || name.contains('\0')
            || value.contains('\0')
        {
            return Err("Invalid or private MP4 freeform entry".into());
        }
        let encoded = mp4_freeform_item(mean, name, value);
        let canonical = mp4_freeform_canonical(name).map(str::to_owned);
        reserve_entry(&mut out, "MP4 freeform items")?;
        out.push((encoded, canonical));
    }
    for picture in raw_pictures {
        check_cancelled()?;
        let item = picture
            .as_object()
            .ok_or("MP4 picture must be an object")?;
        for k in item.keys() {
            if !matches!(k.as_str(), "mime" | "data_hex") {
                return Err(format!("Unknown MP4 picture field {k:?}"));
            }
        }
        let mime = item
            .get("mime")
            .and_then(Value::as_str)
            .ok_or("MP4 picture mime must be text")?;
        let data = flac_unhex(
            item.get("data_hex")
                .and_then(Value::as_str)
                .ok_or("MP4 picture data_hex must be text")?,
            budget,
        )?;
        if data.is_empty() {
            return Err("MP4 picture data is empty".into());
        }
        reserve_entry(&mut out, "MP4 cover pictures")?;
        out.push((mp4_covr_item(mime, &data)?, None));
    }
    Ok(out)
}

fn concat_items(items: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for item in items {
        out.extend_from_slice(item);
    }
    out
}

fn hdlr_box() -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(b"mdir");
    body.extend_from_slice(&[0u8; 12]);
    body.push(0);
    full_box(b"hdlr", 0, 0, &body)
}

fn build_meta_box(items: &[Vec<u8>]) -> Vec<u8> {
    let hdlr = hdlr_box();
    let ilst = box_wrap(b"ilst", &concat_items(items));
    let mut body = Vec::with_capacity(hdlr.len() + ilst.len() + 4);
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(&hdlr);
    body.extend_from_slice(&ilst);
    box_wrap(b"meta", &body)
}

fn rebuild_meta_payload(bytes: &[u8], meta: &Mp4Span, items: &[Vec<u8>]) -> R<Option<Vec<u8>>> {
    let payload_start = meta.start + meta.header;
    let children = parse_mp4_boxes(bytes, payload_start + 4, meta.end)?;
    let ver_flags = &bytes[payload_start..payload_start + 4];
    if children.iter().filter(|span| span.ty == *b"ilst").count() > 1 {
        return Err("Ambiguous MP4 item lists".into());
    }
    let ilst = children.iter().find(|span| span.ty == *b"ilst");
    let mut body = Vec::new();
    body.extend_from_slice(ver_flags);
    let mut replaced = false;
    for span in &children {
        if let Some(ilst) = ilst {
            if span.start == ilst.start {
                if !items.is_empty() {
                    body.extend_from_slice(&box_wrap(b"ilst", &concat_items(items)));
                }
                replaced = true;
                continue;
            }
        }
        if !mp4_private_item(&span.ty, &bytes[span.start..span.end]) {
            body.extend_from_slice(&bytes[span.start..span.end]);
        }
    }
    if !replaced && !items.is_empty() {
        body.extend_from_slice(&box_wrap(b"ilst", &concat_items(items)));
    }
    Ok((body.len() != 4).then(|| box_wrap(b"meta", &body)))
}

struct Mp4Carriers {
    ilst: Vec<Vec<u8>>,
    quicktime: Vec<Vec<u8>>,
}

fn rebuild_udta_payload(
    bytes: &[u8],
    udta_children: &[Mp4Span],
    carriers: &Mp4Carriers,
) -> R<Vec<u8>> {
    let mut body = Vec::new();
    let mut found_carrier = false;
    for span in udta_children {
        if found_carrier && matches!(&span.ty, b"meta" | b"ilst") {
            return Err("Ambiguous MP4 metadata carriers".into());
        }
        if span.ty == *b"meta" {
            if let Some(meta_box) = rebuild_meta_payload(bytes, span, &carriers.ilst)? {
                body.extend_from_slice(&meta_box);
            }
            found_carrier = true;
            continue;
        }
        if span.ty == *b"ilst" {
            if !carriers.ilst.is_empty() {
                body.extend_from_slice(&box_wrap(b"ilst", &concat_items(&carriers.ilst)));
            }
            found_carrier = true;
            continue;
        }
        if mp4_tag(&span.ty).is_some() {
            continue;
        }
        if !mp4_private_item(&span.ty, &bytes[span.start..span.end]) {
            body.extend_from_slice(&bytes[span.start..span.end]);
        }
    }
    if !found_carrier && !carriers.ilst.is_empty() {
        body.extend_from_slice(&build_meta_box(&carriers.ilst));
    }
    if !carriers.quicktime.is_empty() {
        body.extend_from_slice(&concat_items(&carriers.quicktime));
    }
    Ok(body)
}

fn rebuild_moov(bytes: &[u8], moov: &Mp4Span, carriers: &Mp4Carriers) -> R<Vec<u8>> {
    let moov_children = parse_mp4_boxes(bytes, moov.start + moov.header, moov.end)?;
    if moov_children
        .iter()
        .filter(|span| span.ty == *b"udta")
        .count()
        > 1
    {
        return Err("Ambiguous MP4 user data containers".into());
    }
    let udta_index = moov_children.iter().position(|span| span.ty == *b"udta");
    let new_udta: Option<Vec<u8>> = match udta_index {
        None => {
            if carriers.ilst.is_empty() && carriers.quicktime.is_empty() {
                None
            } else {
                let mut body = Vec::new();
                if !carriers.ilst.is_empty() {
                    body.extend_from_slice(&build_meta_box(&carriers.ilst));
                }
                body.extend_from_slice(&concat_items(&carriers.quicktime));
                Some(body)
            }
        }
        Some(index) => {
            let udta = &moov_children[index];
            let udta_children = parse_mp4_boxes(bytes, udta.start + udta.header, udta.end)?;
            Some(rebuild_udta_payload(bytes, &udta_children, carriers)?)
        }
    };
    let mut out = Vec::new();
    for (index, span) in moov_children.iter().enumerate() {
        if Some(index) == udta_index {
            if let Some(payload) = &new_udta {
                if !payload.is_empty() {
                    out.extend_from_slice(&box_wrap(b"udta", payload));
                }
            }
            continue;
        }
        out.extend_from_slice(&bytes[span.start..span.end]);
    }
    if udta_index.is_none() {
        if let Some(payload) = &new_udta {
            if !payload.is_empty() {
                out.extend_from_slice(&box_wrap(b"udta", payload));
            }
        }
    }
    Ok(box_wrap(b"moov", &out))
}

fn write_mp4_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    let spans = scan_mp4_boxes_file(src, 0, file_len)?;
    let moov_file = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let moov_bytes = budget.read_exact_at(
        src,
        moov_file.start,
        moov_file.end - moov_file.start,
        "MP4 moov box",
    )?;
    let moov = Mp4Span {
        ty: *b"moov",
        start: 0,
        end: moov_bytes.len(),
        header: moov_file.header as usize,
    };
    let mut existing: Vec<(Vec<u8>, Option<String>)> = Vec::new();
    let mut trkn_total: u16 = 0;
    let mut disk_total: u16 = 0;
    let has_ilst = if let Some(fields) = fields {
        existing = parse_mp4_extended_fields(fields, budget)?;
        true
    } else {
        let inventory = find_ilst(&moov_bytes, &moov)?;
        let present = inventory.is_some();
        if let Some(ilst) = inventory {
            let items = parse_mp4_boxes(&moov_bytes, ilst.start + ilst.header, ilst.end)?;
            for item in items {
                let raw = &moov_bytes[item.start..item.end];
                if mp4_private_item(&item.ty, raw) {
                    continue;
                }
                if item.ty == *b"trkn" {
                    trkn_total = mp4_trkn_total(raw);
                } else if item.ty == *b"disk" {
                    disk_total = mp4_trkn_total(raw);
                }
                reserve_entry(&mut existing, "MP4 tag items")?;
                existing.push((raw.to_vec(), mp4_item_tag(&item.ty, raw).map(str::to_owned)));
            }
        }
        present
    };
    let mut merged: Vec<Vec<u8>> = Vec::new();
    let mut emitted: Vec<&str> = Vec::new();
    for (raw, tag) in &existing {
        match tag {
            Some(tag) => match changes.get(tag.as_str()) {
                Some(TagChange::Set(value)) => {
                    merged.push(build_mp4_item(tag, value, trkn_total, disk_total)?);
                    emitted.push(tag);
                }
                Some(TagChange::Remove) => {}
                None => merged.push(raw.clone()),
            },
            None => merged.push(raw.clone()),
        }
    }
    let mut quicktime: Vec<Vec<u8>> = Vec::new();
    if fields.is_none() {
        for span in mp4_quicktime_spans(&moov_bytes, &moov) {
            let tag = mp4_tag(&span.ty).unwrap_or_default();
            let raw = &moov_bytes[span.start..span.end];
            if mp4_private_item(&span.ty, raw) {
                continue;
            }
            if has_ilst {
                if !changes.contains_key(tag) {
                    quicktime.push(raw.to_vec());
                }
                continue;
            }
            match changes.get(tag) {
                Some(TagChange::Set(value)) => {
                    quicktime.push(mp4_quicktime_item(&span.ty, value));
                    emitted.push(tag);
                }
                Some(TagChange::Remove) => {}
                None => quicktime.push(raw.to_vec()),
            }
        }
    }
    for tag in TAGS {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.contains(&tag) {
                merged.push(build_mp4_item(tag, value, trkn_total, disk_total)?);
            }
        }
    }
    let carriers = Mp4Carriers {
        ilst: merged,
        quicktime,
    };
    let output = rebuild_moov(&moov_bytes, &moov, &carriers)?;
    emit_mp4_stream(src, dst, budget, &spans, moov_file, output)
}

fn find_ilst(bytes: &[u8], moov: &Mp4Span) -> R<Option<Mp4Span>> {
    let moov_children = parse_mp4_boxes(bytes, moov.start + moov.header, moov.end)?;
    let Some(udta) = moov_children.iter().find(|span| span.ty == *b"udta") else {
        return Ok(None);
    };
    let children = parse_mp4_boxes(bytes, udta.start + udta.header, udta.end)?;
    if let Some(meta) = children.iter().find(|span| span.ty == *b"meta") {
        let meta_children = parse_mp4_boxes(bytes, meta.start + meta.header + 4, meta.end)?;
        Ok(meta_children.into_iter().find(|span| span.ty == *b"ilst"))
    } else {
        Ok(children.into_iter().find(|span| span.ty == *b"ilst"))
    }
}

fn strip_mp4_stream(src: &mut File, file_len: u64, dst: &mut File, budget: &IoBudget) -> R<u64> {
    let spans = scan_mp4_boxes_file(src, 0, file_len)?;
    let moov_file = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let moov_bytes = budget.read_exact_at(
        src,
        moov_file.start,
        moov_file.end - moov_file.start,
        "MP4 moov box",
    )?;
    let moov = Mp4Span {
        ty: *b"moov",
        start: 0,
        end: moov_bytes.len(),
        header: moov_file.header as usize,
    };
    let carriers = Mp4Carriers {
        ilst: Vec::new(),
        quicktime: Vec::new(),
    };
    let output = rebuild_moov(&moov_bytes, &moov, &carriers)?;
    emit_mp4_stream(src, dst, budget, &spans, moov_file, output)
}

fn emit_mp4_stream(
    src: &mut File,
    dst: &mut File,
    budget: &IoBudget,
    spans: &[Mp4FileSpan],
    moov_file: &Mp4FileSpan,
    mut moov_out: Vec<u8>,
) -> R<u64> {
    if spans.iter().filter(|span| span.ty == *b"moov").count() != 1 {
        return Err("The file must have exactly one movie box".into());
    }
    let delta = moov_out.len() as i64 - (moov_file.end - moov_file.start) as i64;
    fix_mp4_offsets(&mut moov_out, moov_file.end, delta)?;
    let mut written = 0u64;
    for span in spans {
        if span.start == moov_file.start {
            dst.write_all(&moov_out)
                .map_err(|e| format!("Failed to write MP4 moov box: {e}"))?;
            written += moov_out.len() as u64;
        } else if delta != 0 && matches!(&span.ty, b"moof" | b"mfra" | b"sidx") {
            let mut data =
                budget.read_exact_at(src, span.start, span.end - span.start, "MP4 address box")?;
            patch_mp4_address_box(&mut data, span, moov_file.end, delta)?;
            dst.write_all(&data)
                .map_err(|e| format!("Failed to write MP4 address box: {e}"))?;
            written += data.len() as u64;
        } else {
            written += budget.copy_range(src, dst, span.start, span.end - span.start)?;
        }
    }
    Ok(written)
}

fn fix_mp4_offsets(moov: &mut Vec<u8>, moov_end_old: u64, delta: i64) -> R<()> {
    if delta == 0 {
        return Ok(());
    }
    let moov_header = if moov.len() >= 16
        && moov[4..8] == *b"moov"
        && u32::from_be_bytes([moov[0], moov[1], moov[2], moov[3]]) == 1
    {
        16
    } else {
        8
    };
    let children = parse_mp4_boxes(moov, moov_header, moov.len())?;
    for span in &children {
        if span.ty == *b"trak" {
            fix_trak(moov, span, moov_end_old, delta)?;
        }
        reject_mp4_unsupported_offsets(moov, span, 0)?;
    }
    Ok(())
}

fn reject_mp4_unsupported_offsets(bytes: &[u8], span: &Mp4Span, depth: u8) -> R<()> {
    if depth > 32 {
        return Err("Invalid MP4 metadata nesting".into());
    }
    if span.ty == *b"iloc" {
        return Err("MP4 item location offsets need a supported rebasing layout".into());
    }
    if !matches!(
        &span.ty,
        b"trak" | b"mdia" | b"minf" | b"stbl" | b"udta" | b"meta" | b"iprp" | b"ipco"
    ) {
        return Ok(());
    }
    let mut start = span.start + span.header;
    if span.ty == *b"meta" {
        start += 4;
    }
    for child in parse_mp4_boxes(bytes, start, span.end)? {
        reject_mp4_unsupported_offsets(bytes, &child, depth + 1)?;
    }
    Ok(())
}

fn fix_trak(moov: &mut Vec<u8>, span: &Mp4Span, moov_end_old: u64, delta: i64) -> R<()> {
    let children = parse_mp4_boxes(moov, span.start + span.header, span.end)?;
    for child in &children {
        if child.ty != *b"mdia" {
            continue;
        }
        let grandchildren = parse_mp4_boxes(moov, child.start + child.header, child.end)?;
        for grandchild in &grandchildren {
            if grandchild.ty != *b"minf" {
                continue;
            }
            let deeper =
                parse_mp4_boxes(moov, grandchild.start + grandchild.header, grandchild.end)?;
            for leaf in &deeper {
                if leaf.ty != *b"stbl" {
                    continue;
                }
                let innermost = parse_mp4_boxes(moov, leaf.start + leaf.header, leaf.end)?;
                for entry in &innermost {
                    if entry.ty == *b"stco" || entry.ty == *b"co64" {
                        patch_offset_box(moov, entry, moov_end_old, delta)?;
                    } else if entry.ty == *b"saio" {
                        patch_mp4_saio(moov, entry, moov_end_old, delta)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn patch_mp4_saio(bytes: &mut [u8], span: &Mp4Span, boundary: u64, delta: i64) -> R<()> {
    let p = span.start + span.header;
    let version = *bytes.get(p).ok_or("Truncated saio")?;
    let width = if version == 0 {
        4
    } else if version == 1 {
        8
    } else {
        return Err("Unsupported saio version".into());
    };
    let flags = mp4_num(bytes, p, 4)? as u32 & 0x00ff_ffff;
    let count_at = p + 4 + if flags & 1 != 0 { 8 } else { 0 };
    let count = mp4_num(bytes, count_at, 4)? as usize;
    let entries = count_at + 4;
    if count
        .checked_mul(width)
        .and_then(|n| entries.checked_add(n))
        != Some(span.end)
    {
        return Err("Invalid saio entry table".into());
    }
    for i in 0..count {
        let at = entries + i * width;
        let old = mp4_num(bytes, at, width)?;
        mp4_put(bytes, at, width, mp4_shift(old, boundary, delta)?)?;
    }
    Ok(())
}

fn patch_offset_box(moov: &mut Vec<u8>, span: &Mp4Span, moov_end_old: u64, delta: i64) -> R<()> {
    let entry_size = if span.ty == *b"stco" { 4 } else { 8 };
    let start = span.start + span.header;
    let len = span.end - start;
    let mut count_pos = None;
    if len >= 8 {
        let count = u32::from_be_bytes([
            moov[start + 4],
            moov[start + 5],
            moov[start + 6],
            moov[start + 7],
        ]) as usize;
        if 8 + count * entry_size == len {
            count_pos = Some(start + 4);
        }
    }
    if count_pos.is_none() && len >= 4 {
        let count = u32::from_be_bytes([
            moov[start],
            moov[start + 1],
            moov[start + 2],
            moov[start + 3],
        ]) as usize;
        if 4 + count * entry_size == len {
            count_pos = Some(start);
        }
    }
    let Some(count_pos) = count_pos else {
        return Err("Invalid MP4 chunk offset table".into());
    };
    let count = u32::from_be_bytes([
        moov[count_pos],
        moov[count_pos + 1],
        moov[count_pos + 2],
        moov[count_pos + 3],
    ]) as usize;
    let entries = count_pos + 4;
    for index in 0..count {
        let at = entries + index * entry_size;
        if entry_size == 4 {
            let value =
                u32::from_be_bytes([moov[at], moov[at + 1], moov[at + 2], moov[at + 3]]) as u64;
            if value >= moov_end_old {
                let shifted = i128::from(value) + i128::from(delta);
                if shifted < 0 {
                    return Err("A chunk offset would move before the start of the file".into());
                }
                let updated = u32::try_from(shifted).map_err(|_| {
                    "A 32-bit MP4 stco chunk offset would exceed the 4 GiB limit".to_owned()
                })?;
                moov[at..at + 4].copy_from_slice(&updated.to_be_bytes());
            }
        } else {
            let mut buffer = [0u8; 8];
            buffer.copy_from_slice(&moov[at..at + 8]);
            let value = u64::from_be_bytes(buffer);
            if value >= moov_end_old {
                let shifted = i128::from(value) + i128::from(delta);
                if shifted < 0 {
                    return Err("A chunk offset would move before the start of the file".into());
                }
                let updated = u64::try_from(shifted)
                    .map_err(|_| "A 64-bit MP4 co64 chunk offset overflowed".to_owned())?;
                moov[at..at + 8].copy_from_slice(&updated.to_be_bytes());
            }
        }
    }
    Ok(())
}

fn mp4_num(bytes: &[u8], at: usize, width: usize) -> R<u64> {
    let end = at.checked_add(width).ok_or("MP4 address overflow")?;
    let slice = bytes.get(at..end).ok_or("Truncated MP4 address")?;
    Ok(slice.iter().fold(0u64, |n, b| (n << 8) | u64::from(*b)))
}

fn mp4_put(bytes: &mut [u8], at: usize, width: usize, value: u64) -> R<()> {
    let end = at.checked_add(width).ok_or("MP4 address overflow")?;
    let slice = bytes.get_mut(at..end).ok_or("Truncated MP4 address")?;
    if width == 4 && value > u32::MAX as u64 {
        return Err("MP4 address exceeds 32 bits".into());
    }
    for (i, byte) in slice.iter_mut().enumerate() {
        *byte = (value >> (8 * (width - i - 1))) as u8;
    }
    Ok(())
}

fn mp4_shift(value: u64, boundary: u64, delta: i64) -> R<u64> {
    if value < boundary {
        return Ok(value);
    }
    u64::try_from(i128::from(value) + i128::from(delta))
        .map_err(|_| "MP4 address moved outside the file".into())
}

fn patch_mp4_address_box(
    bytes: &mut [u8],
    file_span: &Mp4FileSpan,
    boundary: u64,
    delta: i64,
) -> R<()> {
    let root = Mp4Span {
        ty: file_span.ty,
        start: 0,
        end: bytes.len(),
        header: file_span.header as usize,
    };
    if root.ty == *b"sidx" {
        let p = root.header;
        let version = *bytes.get(p).ok_or("Truncated sidx")?;
        let width = if version == 0 {
            4
        } else if version == 1 {
            8
        } else {
            return Err("Unsupported sidx version".into());
        };
        let at = p + 12 + width;
        let first = mp4_num(bytes, at, width)?;
        let old_target = file_span
            .end
            .checked_add(first)
            .ok_or("sidx target overflow")?;
        let new_target = mp4_shift(old_target, boundary, delta)?;
        let new_end = mp4_shift(file_span.end, boundary, delta)?;
        let new_first = new_target
            .checked_sub(new_end)
            .ok_or("sidx target moved before index")?;
        return mp4_put(bytes, at, width, new_first);
    }
    for child in parse_mp4_boxes(bytes, root.header, root.end)? {
        check_cancelled()?;
        if root.ty == *b"moof" && child.ty == *b"traf" {
            let fields = parse_mp4_boxes(bytes, child.start + child.header, child.end)?;
            let mut explicit_base = None;
            for item in fields {
                if item.ty == *b"tfhd" {
                    let p = item.start + item.header;
                    let flags = mp4_num(&bytes[..item.end], p, 4)? as u32 & 0x00ff_ffff;
                    if flags & 1 != 0 {
                        let at = p + 8;
                        let old = mp4_num(&bytes[..item.end], at, 8)?;
                        explicit_base = Some(old);
                        mp4_put(bytes, at, 8, mp4_shift(old, boundary, delta)?)?;
                    }
                } else if item.ty == *b"trun" {
                    let p = item.start + item.header;
                    let flags = mp4_num(&bytes[..item.end], p, 4)?;
                    if let Some(base) = explicit_base.filter(|_| flags & 1 != 0) {
                        // An explicit base may be zero, or before moov even
                        // though the referenced samples move with mdat.
                        let signed = mp4_num(&bytes[..item.end], p + 8, 4)? as i32;
                        let target = base
                            .checked_add_signed(i64::from(signed))
                            .ok_or("Invalid trun base")?;
                        let distance = i128::from(mp4_shift(target, boundary, delta)?)
                            - i128::from(mp4_shift(base, boundary, delta)?);
                        let value = i32::try_from(distance)
                            .map_err(|_| "The new trun offset cannot be represented")?;
                        bytes[p + 8..p + 12].copy_from_slice(&value.to_be_bytes());
                    }
                } else if item.ty == *b"saio" {
                    // Fragment auxiliary offsets are relative to the fragment base.
                    // They move together with the fragment and need no adjustment.
                    let p = item.start + item.header;
                    let version = *bytes.get(p).ok_or("Truncated saio")?;
                    if version > 1 {
                        return Err("Unsupported saio version".into());
                    }
                }
            }
        } else if root.ty == *b"mfra" && child.ty == *b"tfra" {
            let p = child.start + child.header;
            let version = *bytes.get(p).ok_or("Truncated tfra")?;
            let width = if version == 0 {
                4
            } else if version == 1 {
                8
            } else {
                return Err("Unsupported tfra version".into());
            };
            let lengths = mp4_num(bytes, p + 8, 4)? as u32;
            let count = mp4_num(bytes, p + 12, 4)? as usize;
            let extra = ((lengths >> 4 & 3) + (lengths >> 2 & 3) + (lengths & 3) + 3) as usize;
            let stride = width * 2 + extra;
            let entries = p + 16;
            if count
                .checked_mul(stride)
                .and_then(|n| entries.checked_add(n))
                != Some(child.end)
            {
                return Err("Invalid tfra entry table".into());
            }
            for i in 0..count {
                let at = entries + i * stride + width;
                let old = mp4_num(bytes, at, width)?;
                mp4_put(bytes, at, width, mp4_shift(old, boundary, delta)?)?;
            }
        }
    }
    Ok(())
}

// Compare media-relative run coordinates, independently of the writer's
// address arithmetic. An unchanged mdat with stale offsets is not lossless.
#[derive(PartialEq)]
struct SampleRun {
    track: u32,
    count: u32,
    payload_index: usize,
    offset: u64,
    bytes: u64,
}

fn fragment_runs(path: &Path, budget: &IoBudget) -> R<Vec<SampleRun>> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let length = file.metadata().map_err(|e| e.to_string())?.len();
    let spans = scan_mp4_boxes_file(&mut file, 0, length)?;
    let mut runs = Vec::new();
    if !spans.iter().any(|span| span.ty == *b"moof") {
        return Ok(runs);
    }
    let mut defaults = BTreeMap::new();
    let movie = spans
        .iter()
        .find(|s| s.ty == *b"moov")
        .ok_or("Missing movie")?;
    for child in scan_mp4_boxes_file(&mut file, movie.start + movie.header, movie.end)? {
        if child.ty != *b"mvex" {
            continue;
        }
        for entry in scan_mp4_boxes_file(&mut file, child.start + child.header, child.end)? {
            if entry.ty != *b"trex" {
                continue;
            }
            if entry.end - entry.start < entry.header + 24 {
                return Err("Truncated trex".into());
            }
            let p = entry.start + entry.header;
            let track = u32::from_be_bytes(read_at_exact(&mut file, p + 4)?);
            defaults.insert(track, u32::from_be_bytes(read_at_exact(&mut file, p + 16)?));
        }
    }
    for fragment in spans.iter().filter(|s| s.ty == *b"moof") {
        let mut implicit = fragment.start;
        let data = budget.read_exact_at(
            &mut file,
            fragment.start,
            fragment.end - fragment.start,
            "fragment layout",
        )?;
        for traf in parse_mp4_boxes(&data, fragment.header as usize, data.len())?
            .into_iter()
            .filter(|s| s.ty == *b"traf")
        {
            let children = parse_mp4_boxes(&data, traf.start + traf.header, traf.end)?;
            let header = children
                .iter()
                .find(|s| s.ty == *b"tfhd")
                .ok_or("Missing fragment track header")?;
            let h = &data[header.start + header.header..header.end];
            let flags = mp4_num(h, 0, 4)? as u32;
            let track = mp4_num(h, 4, 4)? as u32;
            let base = if flags & 1 != 0 {
                mp4_num(h, 8, 8)?
            } else if flags & 0x020000 != 0 {
                fragment.start
            } else {
                implicit
            };
            let default_size = if flags & 16 != 0 {
                let at =
                    8 + 8 * usize::from(flags & 1 != 0) + 4 * (flags & 10).count_ones() as usize;
                mp4_num(h, at, 4)? as u32
            } else {
                defaults.get(&track).copied().unwrap_or(0)
            };
            let mut next = base;
            for trun in children.iter().filter(|s| s.ty == *b"trun") {
                check_cancelled()?;
                let run = &data[trun.start + trun.header..trun.end];
                let flags = mp4_num(run, 0, 4)? as u32;
                let count = mp4_num(run, 4, 4)? as u32;
                let mut at = 8;
                if flags & 1 != 0 {
                    let distance = mp4_num(run, at, 4)? as i32;
                    next = base
                        .checked_add_signed(i64::from(distance))
                        .ok_or("Invalid trun offset")?;
                    at += 4;
                }
                if flags & 4 != 0 {
                    at += 4;
                }
                let stride = 4 * (flags & 0xf00).count_ones() as usize;
                if (count as usize)
                    .checked_mul(stride)
                    .and_then(|size| at.checked_add(size))
                    != Some(run.len())
                {
                    return Err("Invalid fragment sample table".into());
                }
                if count == 0 {
                    continue;
                }
                let bytes = if flags & 0x200 == 0 {
                    u64::from(default_size) * u64::from(count)
                } else {
                    let size_at = at + 4 * usize::from(flags & 0x100 != 0);
                    let mut total = 0;
                    for i in 0..count as usize {
                        if i % 4096 == 0 {
                            check_cancelled()?;
                        }
                        total += mp4_num(run, size_at + i * stride, 4)?;
                    }
                    total
                };
                let end = next.checked_add(bytes).ok_or("Fragment size overflow")?;
                let index = spans.partition_point(|s| s.end <= next);
                let payload = spans
                    .get(index)
                    .filter(|s| s.ty == *b"mdat" && next >= s.start + s.header && end <= s.end)
                    .ok_or("Fragment samples point outside media data")?;
                reserve_entry(&mut runs, "fragment sample coordinates")?;
                runs.push(SampleRun {
                    track,
                    count,
                    payload_index: index,
                    offset: next - payload.start - payload.header,
                    bytes,
                });
                next = end;
            }
            implicit = next;
        }
    }
    Ok(runs)
}
