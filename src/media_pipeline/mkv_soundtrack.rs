//! Replace sound in a finalized Matroska segment. Keep the source clock,
//! cluster order, picture blocks, subtitle groups, attachments, chapters,
//! track flags and video descriptors. Recompute cluster positions for seeking.

use super::*;

pub struct Track {
    pub rate: u32,
    pub channels: usize,
    pub private: Vec<u8>,
    pub packets: Vec<(Vec<u8>, u32)>,
}

#[derive(Default)]
struct Cursor {
    first_tick: Option<i128>,
    last_block: usize,
    blocks: usize,
    laced: bool,
    frames: u64,
    packet: usize,
}

fn elements(data: &[u8]) -> R<Vec<(u32, &[u8])>> {
    let mut result = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let (id, after_id) = read_vint_id(data, pos).ok_or("Invalid Matroska element")?;
        let (size, start) =
            read_vint_size(data, after_id).ok_or("Missing Matroska element length")?;
        let end = match size {
            Some(n) => usize::try_from(n)
                .ok()
                .and_then(|size| start.checked_add(size))
                .ok_or("Matroska size overflow")?,
            None => find_unknown_ebml_end(id, data, start, data.len()),
        };
        result.push((
            id,
            data.get(start..end).ok_or("Truncated Matroska element")?,
        ));
        pos = end;
    }
    Ok(result)
}

fn tracks(data: &[u8], edits: &BTreeMap<u64, Track>) -> R<Vec<u8>> {
    let mut header = Vec::new();
    for (id, entry) in elements(data)? {
        if id == 0xbf {
            continue;
        } // CRC of the old table
        if id != 0xae {
            header.extend(elem_bytes(id, entry));
            continue;
        }
        let fields = elements(entry)?;
        let number = fields
            .iter()
            .find(|(key, _)| *key == 0xd7)
            .map(|(_, n)| read_be_uint(n))
            .ok_or("Track number missing")?;
        let Some(track) = edits.get(&number) else {
            header.extend(elem_bytes(id, entry));
            continue;
        };
        let mut next = Vec::new();
        for (key, body) in fields {
            match key {
                // Old codec description, preroll, content encodings and packet cadence.
                0xbf | 0x86 | 0x63a2 | 0xe1 | 0x56bb | 0x6d80 | 0x23e383 | 0x258688 => (),
                _ => next.extend(elem_bytes(key, body)),
            }
        }
        next.extend(elem_str(0x86, "A_FLAC"));
        next.extend(elem_bytes(0x63a2, &track.private));
        let mut audio = elem_f64(0xb5, f64::from(track.rate));
        audio.extend(elem_uint(0x9f, track.channels as u64));
        audio.extend(elem_uint(0x6264, 24));
        next.extend(elem_bytes(0xe1, &audio));
        header.extend(elem_bytes(id, &next));
    }
    Ok(header)
}

fn block_body(id: u32, payload: &[u8]) -> R<Option<&[u8]>> {
    Ok(Some(match id {
        0xa3 => payload,
        0xa0 => {
            elements(payload)?
                .into_iter()
                .find(|(k, _)| *k == 0xa1)
                .ok_or("Empty block group")?
                .1
        }
        _ => return Ok(None),
    }))
}

/// The payload of each lace is a separate PCM packet. Preserve the block
/// header, time, lacing, duration, discard padding and frame representation.
pub fn pcm_spans(
    bytes: &[u8],
    track: u64,
    check: impl Fn() -> R<()>,
) -> R<Vec<std::ops::Range<usize>>> {
    let mut spans = Vec::new();
    let segment = elements(bytes)?
        .into_iter()
        .find(|(id, _)| *id == 0x18538067)
        .ok_or("Missing Matroska segment")?
        .1;
    for (id, data) in elements(segment)? {
        check()?;
        if id == 0x1654ae6b {
            for (_, entry) in elements(data)?.into_iter().filter(|(key, _)| *key == 0xae) {
                let fields = elements(entry)?;
                if fields
                    .iter()
                    .any(|(key, value)| *key == 0xd7 && read_be_uint(value) == track)
                    && fields.iter().any(|(key, _)| *key == 0x6d80)
                {
                    return Err("Matroska PCM content encoding is unsupported".into());
                }
            }
        } else if id == 0x1f43b675 {
            for (key, payload) in elements(data)? {
                let Some(body) = block_body(key, payload)? else {
                    continue;
                };
                if read_vint_raw(body, 0).map(|v| v.0) != Some(track) {
                    continue;
                }
                let (_, _, _, packets) = parse_block_frames(body).ok_or("Invalid PCM lacing")?;
                for packet in packets {
                    let at = packet.as_ptr() as usize - bytes.as_ptr() as usize;
                    spans.push(at..at + packet.len());
                }
            }
        }
    }
    Ok(spans)
}

fn block(id: u32, payload: &[u8]) -> R<Option<(u64, i16, bool)>> {
    let Some(body) = block_body(id, payload)? else {
        return Ok(None);
    };
    let (number, at, _) = read_vint_raw(body, 0).ok_or("Missing block track number")?;
    let fields = body.get(at..at + 3).ok_or("Truncated block timestamp")?;
    Ok(Some((
        number,
        i16::from_be_bytes([fields[0], fields[1]]),
        fields[2] & 0x80 != 0,
    )))
}

// When the packet cadence is unchanged, retain the source time of every
// block, including deliberate gaps and sub-millisecond clock rounding.
fn timed_block(id: u32, payload: &[u8], packet: &[u8]) -> R<Vec<u8>> {
    let body = block_body(id, payload)?.ok_or("Missing audio block")?;
    let (_, at, _) = read_vint_raw(body, 0).ok_or("Missing track number")?;
    let mut data = body
        .get(..at + 3)
        .ok_or("Missing audio timestamp")?
        .to_vec();
    data.extend(packet);
    if id == 0xa3 {
        return Ok(elem_bytes(id, &data));
    }
    let mut group = Vec::new();
    for (key, value) in elements(payload)? {
        match key {
            0xbf => (),
            0xa1 => group.extend(elem_bytes(key, &data)),
            _ => group.extend(elem_bytes(key, value)),
        }
    }
    Ok(elem_bytes(id, &group))
}

pub fn replace(
    bytes: &[u8],
    file: File,
    scale: u64,
    edits: BTreeMap<u64, Track>,
    check: impl Fn() -> R<()>,
) -> R<()> {
    let top = elements(bytes)?;
    if top.iter().filter(|(id, _)| *id == 0x18538067).count() != 1 {
        return Err("Expected one finalized Matroska segment".into());
    }
    let ebml = top
        .iter()
        .find(|(k, _)| *k == 0x1a45dfa3)
        .ok_or("Missing Matroska header")?
        .1;
    let segment = top
        .iter()
        .find(|(k, _)| *k == 0x18538067)
        .ok_or("Missing Matroska segment")?
        .1;
    if scale == 0 {
        return Err("Invalid Matroska timestamp scale".into());
    }
    let parts = elements(segment)?;
    let mut cursors: BTreeMap<u64, Cursor> =
        edits.keys().map(|&k| (k, Cursor::default())).collect();
    let mut video = Vec::new();
    let mut position = 0;
    for &(id, data) in &parts {
        check()?;
        if id == 0x1654ae6b {
            video.extend(
                parse_mkv_track_entries(data)
                    .into_iter()
                    .filter(|t| t.track_type == 1)
                    .map(|t| t.track_number),
            );
        } else if id == 0x1f43b675 {
            for (key, payload) in elements(data)? {
                position += 1;
                if let Some((number, _, _)) = block(key, payload)? {
                    if let Some(cursor) = cursors.get_mut(&number) {
                        cursor.last_block = position;
                        cursor.blocks += 1;
                        let body = block_body(key, payload)?.ok_or("Missing audio block")?;
                        let (_, at, _) = read_vint_raw(body, 0).ok_or("Missing track number")?;
                        cursor.laced |= body[at + 2] & 6 != 0;
                    }
                }
            }
        }
    }
    let mut output = BufWriter::new(file);
    output
        .write_all(&elem_bytes(0x1a45dfa3, ebml))
        .map_err(|e| e.to_string())?;
    output
        .write_all(&[0x18, 0x53, 0x80, 0x67, 1, 0, 0, 0, 0, 0, 0, 0])
        .map_err(|e| e.to_string())?;
    let start = output.stream_position().map_err(|e| e.to_string())?;
    let mut cues = Vec::new();
    position = 0;
    for (id, data) in parts {
        check()?;
        let body = match id {
            0x114d9b74 | 0x1c53bb6b | 0xbf => continue, // stale index and CRC
            0x1654ae6b => tracks(data, &edits)?,
            0x1f43b675 => {
                let fields = elements(data)?;
                let base = fields
                    .iter()
                    .find(|(k, _)| *k == 0xe7)
                    .map(|(_, b)| read_be_uint(b))
                    .ok_or("Missing cluster clock")?;
                let mut cluster = Vec::new();
                for (key, payload) in fields {
                    position += 1;
                    if matches!(key, 0xbf | 0xa7 | 0xab) {
                        continue;
                    }
                    if let Some((number, relative, sync)) = block(key, payload)? {
                        let tick = i128::from(base) + i128::from(relative);
                        if let Some(cursor) = cursors.get_mut(&number) {
                            let track = &edits[&number];
                            if !cursor.laced && cursor.blocks == track.packets.len() {
                                cluster.extend(timed_block(
                                    key,
                                    payload,
                                    &track.packets[cursor.packet].0,
                                )?);
                                cursor.packet += 1;
                                continue;
                            }
                            let first = *cursor.first_tick.get_or_insert(tick);
                            while let Some((packet, count)) = track.packets.get(cursor.packet) {
                                let time = first
                                    + i128::from(cursor.frames) * 1_000_000_000
                                        / (i128::from(track.rate) * i128::from(scale));
                                if time > tick && position != cursor.last_block {
                                    break;
                                }
                                let rel = i16::try_from(time - i128::from(base)).map_err(|_| {
                                    "Soundtrack discontinuity exceeds cluster range"
                                })?;
                                let mut simple = Vec::new();
                                write_vint_track_num(&mut simple, number);
                                simple.extend(rel.to_be_bytes());
                                simple.push(0x80);
                                simple.extend(packet);
                                cluster.extend(elem_bytes(0xa3, &simple));
                                cursor.frames += u64::from(*count);
                                cursor.packet += 1;
                            }
                            continue;
                        }
                        if sync && video.contains(&number) && tick >= 0 {
                            let offset =
                                output.stream_position().map_err(|e| e.to_string())? - start;
                            let mut track = elem_uint(0xf7, number);
                            track.extend(elem_uint(0xf1, offset));
                            let mut point = elem_uint(0xb3, tick as u64);
                            point.extend(elem_bytes(0xb7, &track));
                            cues.extend(elem_bytes(0xbb, &point));
                        }
                    }
                    if key == 0xa0 {
                        let mut group = Vec::new();
                        for (tag, body) in elements(payload)? {
                            if tag != 0xbf {
                                group.extend(elem_bytes(tag, body));
                            }
                        }
                        cluster.extend(elem_bytes(key, &group));
                    } else {
                        cluster.extend(elem_bytes(key, payload));
                    }
                }
                cluster
            }
            0x1549a966 => {
                let mut info = Vec::new();
                for (tag, body) in elements(data)? {
                    if !matches!(tag, 0xbf | 0x4d80 | 0x5741 | 0x4461 | 0x73a4) {
                        info.extend(elem_bytes(tag, body));
                    }
                }
                info
            }
            _ => data.to_vec(),
        };
        output
            .write_all(&elem_bytes(id, &body))
            .map_err(|e| e.to_string())?;
    }
    for (number, cursor) in cursors {
        if cursor.packet != edits[&number].packets.len() {
            return Err("Incomplete Matroska soundtrack".into());
        }
    }
    if !cues.is_empty() {
        output
            .write_all(&elem_bytes(0x1c53bb6b, &cues))
            .map_err(|e| e.to_string())?;
    }
    let size = output.stream_position().map_err(|e| e.to_string())? - start;
    output
        .seek(SeekFrom::Start(start - 8))
        .map_err(|e| e.to_string())?;
    output
        .write_all(&(size | 1 << 56).to_be_bytes())
        .and_then(|_| output.flush())
        .map_err(|e| e.to_string())
}
