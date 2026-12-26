// ---------------------------------------------------------------------------
// WAV (LIST/INFO)
// ---------------------------------------------------------------------------

fn wav_atom(tag: &str) -> Option<[u8; 4]> {
    let id = match tag {
        "title" => *b"INAM",
        "artist" => *b"IART",
        "album" => *b"IPRD",
        "date" => *b"ICRD",
        "genre" => *b"IGNR",
        "comment" => *b"ICMT",
        "copyright" => *b"ICOP",
        "album_artist" => *b"IAAR",
        "composer" => *b"ICMP",
        "subtitle" => *b"ISBJ",
        "grouping" => *b"IGRP",
        "publisher" => *b"IPUB",
        "isrc" => *b"ISRC",
        "synopsis" => *b"ISYN",
        _ => return None,
    };
    Some(id)
}

fn wav_tag(id: &[u8; 4]) -> Option<&'static str> {
    Some(match id {
        b"INAM" => "title",
        b"IART" => "artist",
        b"IPRD" => "album",
        b"ICRD" => "date",
        b"IGNR" => "genre",
        b"ICMT" => "comment",
        b"ICOP" => "copyright",
        b"IAAR" => "album_artist",
        b"ICMP" => "composer",
        b"ISBJ" => "subtitle",
        b"IGRP" => "grouping",
        b"IPUB" => "publisher",
        b"ISRC" => "isrc",
        b"ISYN" => "synopsis",
        _ => return None,
    })
}

fn private_wave_chunk(id: &[u8; 4]) -> bool {
    matches!(
        id,
        b"bext" | b"iXML" | b"axml" | b"XMP " | b"ID3 " | b"id3 " | b"cart"
    )
}

fn private_info_atom(id: &[u8; 4]) -> bool {
    matches!(
        id,
        b"IENG" | b"ISFT" | b"ITCH" | b"ICMS" | b"IMED" | b"IURL" | b"IWEB" | b"IENC"
    ) || identity_field(&String::from_utf8_lossy(id))
}

struct WaveChunk {
    id: [u8; 4],
    start: u64,
    payload: u64,
    size: u64,
    span: u64,
    is_info: bool,
}

fn scan_wave_chunks_file(file: &mut File, file_len: u64) -> R<Vec<WaveChunk>> {
    if file_len < 12 {
        return Err("The RIFF file is truncated".into());
    }
    let riff = read_at_exact::<12>(file, 0)?;
    if &riff[..4] != b"RIFF"
        || &riff[8..12] != b"WAVE"
        || u32::from_le_bytes(riff[4..8].try_into().unwrap()) as u64 + 8 != file_len
    {
        return Err("The WAV RIFF header or declared size is invalid".into());
    }
    let mut out = Vec::new();
    let mut fmt_seen = false;
    let mut data_seen = false;
    let mut pos = 12u64;
    while pos + 8 <= file_len {
        let header = read_at_exact::<8>(file, pos)?;
        let id = [header[0], header[1], header[2], header[3]];
        let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as u64;
        let pad = size % 2;
        let span = 8u64
            .checked_add(size)
            .and_then(|v| v.checked_add(pad))
            .ok_or_else(|| "The RIFF chunk size overflows".to_owned())?;
        if pos + span > file_len {
            return Err(format!(
                "The {} chunk does not fit the RIFF file",
                String::from_utf8_lossy(&id)
            ));
        }
        let is_info = if id == *b"LIST" && size >= 4 {
            let list_type = read_at_exact::<4>(file, pos + 8)?;
            list_type == *b"INFO"
        } else {
            false
        };
        if id == *b"fmt " {
            if fmt_seen || size < 16 {
                return Err("The WAV format chunk is invalid".into());
            }
            let fmt = read_at_exact::<16>(file, pos + 8)?;
            let encoding = u16::from_le_bytes([fmt[0], fmt[1]]);
            let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
            let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
            let byte_rate = u32::from_le_bytes(fmt[8..12].try_into().unwrap());
            let align = u16::from_le_bytes(fmt[12..14].try_into().unwrap());
            if encoding == 0 || channels == 0 || rate == 0 || byte_rate == 0 || align == 0 {
                return Err("The WAV format parameters are invalid".into());
            }
            fmt_seen = true;
        }
        if id == *b"data" {
            data_seen = true;
        }
        reserve_entry(&mut out, "WAV chunk spans")?;
        out.push(WaveChunk {
            id,
            start: pos,
            payload: pos + 8,
            size,
            span,
            is_info,
        });
        pos += span;
    }
    if pos != file_len {
        return Err("The RIFF file has trailing bytes after its last chunk".into());
    }
    if !fmt_seen || !data_seen {
        return Err("The WAV file requires format and data chunks".into());
    }
    Ok(out)
}

struct InfoSub {
    id: [u8; 4],
    payload: usize,
    size: usize,
}

fn parse_info_subs(bytes: &[u8], lo: usize, hi: usize) -> R<Vec<InfoSub>> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos + 8 <= hi {
        let id = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let pad = size % 2;
        if pos + 8 + size + pad > hi {
            return Err("The INFO list does not fit its chunks".into());
        }
        reserve_entry(&mut out, "WAV INFO fields")?;
        out.push(InfoSub {
            id,
            payload: pos + 8,
            size,
        });
        pos += 8 + size + pad;
    }
    if pos != hi {
        return Err("The INFO list has trailing bytes".into());
    }
    Ok(out)
}

fn decode_info_value(data: &[u8]) -> String {
    let end = data
        .iter()
        .rposition(|byte| *byte != 0)
        .map_or(0, |last| last + 1);
    let trimmed = &data[..end];
    match String::from_utf8(trimmed.to_vec()) {
        Ok(text) => text,
        Err(_) => trimmed.iter().map(|byte| char::from(*byte)).collect(),
    }
}

fn encode_info_value(value: &str) -> Vec<u8> {
    let mut out = value.as_bytes().to_vec();
    out.push(0);
    if out.len() % 2 != 0 {
        out.push(0);
    }
    out
}

fn info_chunk(subs: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"LIST");
    // A RIFF sub-chunk of an odd size is followed by a pad byte, and the pad
    // byte counts towards the size of the list that holds it.
    let inner: usize = 4 + subs
        .iter()
        .map(|(_, payload)| 8 + payload.len() + payload.len() % 2)
        .sum::<usize>();
    out.extend_from_slice(&(inner as u32).to_le_bytes());
    out.extend_from_slice(b"INFO");
    for (id, payload) in subs {
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        if payload.len() % 2 != 0 {
            out.push(0);
        }
    }
    out
}

fn read_wav_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let chunks = scan_wave_chunks_file(file, file_len)?;
    let mut tags = TagMap::new();
    for chunk in &chunks {
        if chunk.is_info {
            let info_body =
                budget.read_exact_at(file, chunk.payload + 4, chunk.size - 4, "WAV INFO list")?;
            let subs = parse_info_subs(&info_body, 0, info_body.len())?;
            for sub in subs {
                if let Some(tag) = wav_tag(&sub.id) {
                    if !tags.contains_key(tag) {
                        tags.insert(
                            tag.to_owned(),
                            decode_info_value(&info_body[sub.payload..sub.payload + sub.size]),
                        );
                    }
                }
            }
        }
    }
    Ok(tags)
}

fn wav_fields(path: &Path, budget: &IoBudget) -> R<Value> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let chunks = scan_wave_chunks_file(&mut file, file_len)?;
    let mut info = Vec::new();
    for chunk in &chunks {
        check_cancelled()?;
        if chunk.is_info {
            let info_body =
                budget.read_exact_at(&mut file, chunk.payload + 4, chunk.size - 4, "WAV INFO list")?;
            let subs = parse_info_subs(&info_body, 0, info_body.len())?;
            for sub in subs {
                if private_info_atom(&sub.id) {
                    continue;
                }
                let id = std::str::from_utf8(&sub.id)
                    .map_err(|_| "WAV INFO atom id is not ASCII")?;
                let value = decode_info_value(&info_body[sub.payload..sub.payload + sub.size]);
                reserve_entry(&mut info, "WAV INFO fields")?;
                info.push(json!({"id": id, "value": value}));
            }
        }
    }
    Ok(json!({"container": "wav", "info": info}))
}

fn write_wav_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    let chunks = scan_wave_chunks_file(src, file_len)?;
    let info_index = chunks.iter().position(|chunk| chunk.is_info);
    let mut subs: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let mut emitted: Vec<&str> = Vec::new();
    if let Some(fields) = fields {
        let object = fields.as_object().ok_or("WAV fields must be an object")?;
        for key in object.keys() {
            if !matches!(key.as_str(), "container" | "info") {
                return Err(format!("Unknown WAV fields key {key:?}"));
            }
        }
        if object.get("container").and_then(Value::as_str) != Some("wav") {
            return Err("WAV fields require container wav".into());
        }
        let entries = object
            .get("info")
            .and_then(Value::as_array)
            .ok_or("WAV info must be an array")?;
        for entry in entries {
            check_cancelled()?;
            let item = entry
                .as_object()
                .ok_or("WAV info entry must be an object")?;
            if item.len() != 2 || !item.contains_key("id") || !item.contains_key("value") {
                return Err("WAV info entry requires id and value only".into());
            }
            let id_str = item["id"].as_str().ok_or("WAV info id must be text")?;
            let value = item["value"]
                .as_str()
                .ok_or("WAV info value must be text")?;
            let id_bytes = id_str.as_bytes();
            if id_bytes.len() != 4
                || !id_bytes.iter().all(|b| (0x20..=0x7e).contains(b))
                || value.contains('\0')
            {
                return Err(format!("Invalid WAV INFO atom {id_str:?}"));
            }
            let id: [u8; 4] = id_bytes.try_into().unwrap();
            if private_info_atom(&id) {
                return Err(format!("Private or identity WAV INFO atom {id_str:?} is not allowed"));
            }
            match wav_tag(&id) {
                Some(tag) => match changes.get(tag) {
                    Some(TagChange::Set(updated)) => {
                        if !emitted.contains(&tag) {
                            reserve_entry(&mut subs, "WAV INFO fields")?;
                            subs.push((id, encode_info_value(updated)));
                            emitted.push(tag);
                        }
                    }
                    Some(TagChange::Remove) => {}
                    None => {
                        reserve_entry(&mut subs, "WAV INFO fields")?;
                        subs.push((id, encode_info_value(value)));
                    }
                },
                None => {
                    reserve_entry(&mut subs, "WAV INFO fields")?;
                    subs.push((id, encode_info_value(value)));
                }
            }
        }
    } else {
        for chunk in chunks.iter().filter(|chunk| chunk.is_info) {
            let info_body =
                budget.read_exact_at(src, chunk.payload + 4, chunk.size - 4, "WAV INFO list")?;
            let parsed = parse_info_subs(&info_body, 0, info_body.len())?;
            for sub in parsed {
                if private_info_atom(&sub.id) {
                    continue;
                }
                match wav_tag(&sub.id) {
                    Some(tag) => match changes.get(tag) {
                        Some(TagChange::Set(value)) => {
                            if emitted.contains(&tag) {
                                continue;
                            }
                            subs.push((sub.id, encode_info_value(value)));
                            emitted.push(tag);
                        }
                        Some(TagChange::Remove) => {}
                        None => subs.push((
                            sub.id,
                            info_body[sub.payload..sub.payload + sub.size].to_vec(),
                        )),
                    },
                    None => subs.push((
                        sub.id,
                        info_body[sub.payload..sub.payload + sub.size].to_vec(),
                    )),
                }
            }
        }
    }
    for tag in TAGS {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.contains(&tag) {
                if let Some(id) = wav_atom(tag) {
                    subs.push((id, encode_info_value(value)));
                }
            }
        }
    }
    let new_info = if subs.is_empty() && (fields.is_some() || info_index.is_none()) {
        None
    } else {
        Some(info_chunk(&subs))
    };
    let insert_after = if info_index.is_none() && new_info.is_some() {
        chunks
            .iter()
            .position(|chunk| chunk.id == *b"fmt ")
            .map_or(0, |index| index + 1)
    } else {
        usize::MAX
    };
    let mut body_len = 4u64; // "WAVE"
    if info_index.is_none() && insert_after == 0 {
        if let Some(info) = &new_info {
            body_len = body_len
                .checked_add(info.len() as u64)
                .ok_or_else(|| "WAV RIFF body size overflow".to_owned())?;
        }
    }
    for (index, chunk) in chunks.iter().enumerate() {
        if chunk.is_info {
            if Some(index) != info_index {
                continue;
            }
            if let Some(info) = &new_info {
                body_len = body_len
                    .checked_add(info.len() as u64)
                    .ok_or_else(|| "WAV RIFF body size overflow".to_owned())?;
            }
        } else if chunk.id == *b"bext" && chunk.size >= 602 {
            // Retain the fixed description, sample time reference, version and
            // loudness measurements. Coding history can contain identifiers.
            body_len = body_len
                .checked_add(610)
                .ok_or("WAV broadcast header size overflow")?;
        } else if !private_wave_chunk(&chunk.id) {
            body_len = body_len
                .checked_add(chunk.span)
                .ok_or_else(|| "WAV RIFF body size overflow".to_owned())?;
            if info_index.is_none() && insert_after != usize::MAX && index + 1 == insert_after {
                if let Some(info) = &new_info {
                    body_len = body_len
                        .checked_add(info.len() as u64)
                        .ok_or_else(|| "WAV RIFF body size overflow".to_owned())?;
                }
            }
        }
    }
    let riff_size = u32::try_from(body_len)
        .map_err(|_| "The rewritten WAV exceeds the 4 GiB RIFF container limit".to_owned())?;
    let mut header = [0u8; 12];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    dst.write_all(&header)
        .map_err(|e| format!("Failed to write WAV header: {e}"))?;
    if info_index.is_none() && insert_after == 0 {
        if let Some(info) = &new_info {
            dst.write_all(info)
                .map_err(|e| format!("Failed to write WAV INFO list: {e}"))?;
        }
    }
    for (index, chunk) in chunks.iter().enumerate() {
        if chunk.is_info {
            if Some(index) != info_index {
                continue;
            }
            if let Some(info) = &new_info {
                dst.write_all(info)
                    .map_err(|e| format!("Failed to write WAV INFO list: {e}"))?;
            }
        } else if chunk.id == *b"bext" && chunk.size >= 602 {
            let mut body = read_at_exact::<602>(src, chunk.payload)?;
            body[256..338].fill(0); // originator, reference, creation date/time
            body[348..412].fill(0); // source material identifier
            body[422..].fill(0); // reserved for future use
            dst.write_all(b"bext")
                .and_then(|_| dst.write_all(&602u32.to_le_bytes()))
                .and_then(|_| dst.write_all(&body))
                .map_err(|e| e.to_string())?;
        } else if !private_wave_chunk(&chunk.id) {
            budget.copy_range(src, dst, chunk.start, chunk.span)?;
            if info_index.is_none() && insert_after != usize::MAX && index + 1 == insert_after {
                if let Some(info) = &new_info {
                    dst.write_all(info)
                        .map_err(|e| format!("Failed to write WAV INFO list: {e}"))?;
                }
            }
        }
    }
    Ok(8 + body_len)
}

fn strip_wav_stream(src: &mut File, file_len: u64, dst: &mut File, budget: &IoBudget) -> R<u64> {
    let chunks = scan_wave_chunks_file(src, file_len)?;
    if !chunks
        .iter()
        .any(|chunk| chunk.is_info || private_wave_chunk(&chunk.id))
    {
        return budget.copy_range(src, dst, 0, file_len);
    }
    let mut body_len = 4u64;
    for chunk in &chunks {
        if !chunk.is_info && !private_wave_chunk(&chunk.id) {
            body_len = body_len
                .checked_add(chunk.span)
                .ok_or_else(|| "WAV RIFF body size overflow".to_owned())?;
        }
    }
    let riff_size = u32::try_from(body_len)
        .map_err(|_| "The stripped WAV exceeds the 4 GiB RIFF container limit".to_owned())?;
    let mut header = [0u8; 12];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    dst.write_all(&header)
        .map_err(|e| format!("Failed to write WAV header: {e}"))?;
    for chunk in &chunks {
        if !chunk.is_info && !private_wave_chunk(&chunk.id) {
            budget.copy_range(src, dst, chunk.start, chunk.span)?;
        }
    }
    Ok(8 + body_len)
}

// ---------------------------------------------------------------------------
// FLAC (VORBIS_COMMENT)
// ---------------------------------------------------------------------------

fn flac_atom(tag: &str) -> &'static str {
    match tag {
        "title" => "TITLE",
        "artist" => "ARTIST",
        "album" => "ALBUM",
        "date" => "DATE",
        "genre" => "GENRE",
        "comment" => "COMMENT",
        "track" => "TRACKNUMBER",
        "language" => "LANGUAGE",
        "copyright" => "COPYRIGHT",
        "album_artist" => "ALBUMARTIST",
        "composer" => "COMPOSER",
        "conductor" => "CONDUCTOR",
        "disc" => "DISCNUMBER",
        "subtitle" => "SUBTITLE",
        "grouping" => "GROUPING",
        "publisher" => "PUBLISHER",
        "bpm" => "BPM",
        "isrc" => "ISRC",
        "catalog_number" => "CATALOGNUMBER",
        "lyrics" => "LYRICS",
        "network" => "NETWORK",
        "synopsis" => "SYNOPSIS",
        "sort_title" => "TITLESORT",
        "sort_artist" => "ARTISTSORT",
        "sort_album" => "ALBUMSORT",
        _ => "",
    }
}

/// The canonical tag a FLAC VORBIS_COMMENT atom carries, or None for keys this
/// editor does not map.
fn flac_canonical(atom: &str) -> Option<&'static str> {
    let upper = atom.to_ascii_uppercase();
    match upper.as_str() {
        "DESCRIPTION" => return Some("comment"),
        "ALBUM_ARTIST" => return Some("album_artist"),
        "LABEL" | "ORGANIZATION" => return Some("publisher"),
        "CATALOG_NUMBER" => return Some("catalog_number"),
        "UNSYNCEDLYRICS" => return Some("lyrics"),
        "SUMMARY" => return Some("synopsis"),
        _ => {}
    }
    TAGS.iter()
        .find(|tag| {
            let mapped = flac_atom(tag);
            !mapped.is_empty() && mapped == upper
        })
        .copied()
}

struct FlacBlock {
    ty: u8,
    last: bool,
    header: u64,
    payload: u64,
    size: u64,
}

fn scan_flac_blocks_file(file: &mut File, file_len: u64) -> R<(Vec<FlacBlock>, u64)> {
    if file_len < 8 {
        return Err("The file does not start with the fLaC marker".into());
    }
    let magic = read_at_exact::<4>(file, 0)?;
    if &magic != b"fLaC" {
        return Err("The file does not start with the fLaC marker".into());
    }
    let mut out = Vec::new();
    let mut pos = 4u64;
    let mut first_block = true;
    loop {
        if pos + 4 > file_len {
            return Err("The FLAC metadata is truncated".into());
        }
        let hdr = read_at_exact::<4>(file, pos)?;
        let first = hdr[0];
        let last = first & 0x80 != 0;
        let ty = first & 0x7F;
        let size = ((hdr[1] as u64) << 16) | ((hdr[2] as u64) << 8) | hdr[3] as u64;
        if first_block && (ty != 0 || size != 34) {
            return Err("The FLAC file requires a 34-byte first STREAMINFO block".into());
        }
        if !first_block && ty == 0 {
            return Err("The FLAC file has duplicate STREAMINFO".into());
        }
        first_block = false;
        if pos + 4 + size > file_len {
            return Err("The FLAC metadata does not fit the file".into());
        }
        reserve_entry(&mut out, "FLAC metadata block spans")?;
        out.push(FlacBlock {
            ty,
            last,
            header: pos,
            payload: pos + 4,
            size,
        });
        pos += 4 + size;
        if last {
            break;
        }
    }
    if pos == file_len {
        return Err("The FLAC file has no audio frames".into());
    }
    Ok((out, pos))
}

fn parse_vc(payload: &[u8]) -> R<Vec<(String, String)>> {
    if payload.len() < 8 {
        return Err("The VORBIS_COMMENT block is truncated".into());
    }
    let vlen = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    let after_vendor = 4usize
        .checked_add(vlen)
        .and_then(|n| n.checked_add(4))
        .ok_or("The VORBIS_COMMENT vendor length overflows")?;
    if after_vendor > payload.len() {
        return Err("The VORBIS_COMMENT vendor string does not fit".into());
    }
    let mut pos = after_vendor - 4;
    let count = u32::from_le_bytes([
        payload[pos],
        payload[pos + 1],
        payload[pos + 2],
        payload[pos + 3],
    ]) as usize;
    pos += 4;
    let mut entries = Vec::new();
    for _ in 0..count {
        if pos + 4 > payload.len() {
            return Err("The VORBIS_COMMENT comment count does not fit".into());
        }
        let len = u32::from_le_bytes([
            payload[pos],
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
        ]) as usize;
        pos += 4;
        if pos + len > payload.len() {
            return Err("A VORBIS_COMMENT entry does not fit".into());
        }
        let text = &payload[pos..pos + len];
        pos += len;
        let eq = text
            .iter()
            .position(|byte| *byte == b'=')
            .ok_or("A FLAC comment lacks '='")?;
        let key = std::str::from_utf8(&text[..eq]).map_err(|_| "Invalid FLAC comment key")?;
        let value =
            std::str::from_utf8(&text[eq + 1..]).map_err(|_| "Invalid FLAC comment value")?;
        reserve_entry(&mut entries, "FLAC comment entries")?;
        entries.push((key.to_owned(), value.to_owned()));
    }
    if pos != payload.len() {
        return Err("The FLAC comment block has trailing bytes".into());
    }
    Ok(entries)
}

fn flac_hex(bytes: &[u8]) -> R<String> {
    let capacity = bytes
        .len()
        .checked_mul(2)
        .ok_or("FLAC picture is too large")?;
    let mut out = String::new();
    out.try_reserve(capacity)
        .map_err(|_| "FLAC picture exceeds available memory")?;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for (index, byte) in bytes.iter().enumerate() {
        if index % 4096 == 0 {
            check_cancelled()?;
        }
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 15) as usize] as char);
    }
    Ok(out)
}

fn flac_unhex(text: &str, budget: &IoBudget) -> R<Vec<u8>> {
    if text.len() % 2 != 0 {
        return Err("FLAC picture hex has odd length".into());
    }
    let len = budget.check_allocation((text.len() / 2) as u64, "FLAC picture")?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| "FLAC picture exceeds available memory")?;
    for (index, pair) in text.as_bytes().chunks_exact(2).enumerate() {
        if index % 4096 == 0 {
            check_cancelled()?;
        }
        let digit = |byte: u8| -> Option<u8> {
            match byte {
                b'0'..=b'9' => Some(byte - b'0'),
                b'a'..=b'f' => Some(byte - b'a' + 10),
                b'A'..=b'F' => Some(byte - b'A' + 10),
                _ => None,
            }
        };
        out.push(
            (digit(pair[0]).ok_or("Invalid FLAC picture hex")? << 4)
                | digit(pair[1]).ok_or("Invalid FLAC picture hex")?,
        );
    }
    Ok(out)
}

fn flac_picture_number(payload: &[u8], pos: &mut usize) -> R<u32> {
    let end = pos.checked_add(4).ok_or("FLAC picture length overflow")?;
    let bytes: [u8; 4] = payload
        .get(*pos..end)
        .ok_or("Truncated FLAC picture")?
        .try_into()
        .unwrap();
    *pos = end;
    Ok(u32::from_be_bytes(bytes))
}

fn flac_picture(payload: &[u8], budget: &IoBudget) -> R<Value> {
    let mut pos = 0usize;
    let kind = flac_picture_number(payload, &mut pos)?;
    let mime_len = flac_picture_number(payload, &mut pos)? as usize;
    let mime_end = pos
        .checked_add(mime_len)
        .ok_or("FLAC picture length overflow")?;
    let mime = std::str::from_utf8(
        payload
            .get(pos..mime_end)
            .ok_or("Truncated FLAC picture MIME")?,
    )
    .map_err(|_| "Invalid FLAC picture MIME")?;
    if mime == "-->" || mime.contains("://") || !mime.contains('/') {
        return Err("FLAC picture must embed image data, not a URL".into());
    }
    pos = mime_end;
    let desc_len = flac_picture_number(payload, &mut pos)? as usize;
    let desc_end = pos
        .checked_add(desc_len)
        .ok_or("FLAC picture length overflow")?;
    let description = std::str::from_utf8(
        payload
            .get(pos..desc_end)
            .ok_or("Truncated FLAC picture description")?,
    )
    .map_err(|_| "Invalid FLAC picture description")?;
    pos = desc_end;
    let width = flac_picture_number(payload, &mut pos)?;
    let height = flac_picture_number(payload, &mut pos)?;
    let depth = flac_picture_number(payload, &mut pos)?;
    let colors = flac_picture_number(payload, &mut pos)?;
    let data_len = flac_picture_number(payload, &mut pos)? as usize;
    let data_end = pos
        .checked_add(data_len)
        .ok_or("FLAC picture length overflow")?;
    let data = payload
        .get(pos..data_end)
        .ok_or("Truncated FLAC picture data")?;
    if data_end != payload.len() {
        return Err("FLAC picture has trailing bytes".into());
    }
    budget.check_allocation(data_len as u64, "FLAC picture")?;
    Ok(
        json!({"type":kind,"mime":mime,"description":description,"width":width,"height":height,"depth":depth,"colors":colors,"data_hex":flac_hex(data)?}),
    )
}

fn flac_picture_bytes(value: &Value, budget: &IoBudget) -> R<Vec<u8>> {
    let object = value.as_object().ok_or("FLAC picture must be an object")?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "type" | "mime" | "description" | "width" | "height" | "depth" | "colors" | "data_hex"
        ) {
            return Err(format!("Unknown FLAC picture field {key:?}"));
        }
    }
    let number = |key: &str| -> R<u32> {
        u32::try_from(
            object
                .get(key)
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("FLAC picture {key} must be an unsigned integer"))?,
        )
        .map_err(|_| format!("FLAC picture {key} exceeds u32"))
    };
    let kind = number("type")?;
    let width = number("width")?;
    let height = number("height")?;
    let depth = number("depth")?;
    let colors = number("colors")?;
    let mime = object
        .get("mime")
        .and_then(Value::as_str)
        .ok_or("FLAC picture mime must be text")?;
    let description = object
        .get("description")
        .and_then(Value::as_str)
        .ok_or("FLAC picture description must be text")?;
    if mime.is_empty()
        || mime.contains('/') == false
        || mime.chars().any(|c| c.is_control())
        || mime.contains("://")
        || description.chars().any(|c| c.is_control())
    {
        return Err("Invalid FLAC picture descriptor".into());
    }
    let data = flac_unhex(
        object
            .get("data_hex")
            .and_then(Value::as_str)
            .ok_or("FLAC picture data_hex must be text")?,
        budget,
    )?;
    if data.is_empty() {
        return Err("FLAC picture data is empty".into());
    }
    let total = 32usize
        .checked_add(mime.len())
        .and_then(|n| n.checked_add(description.len()))
        .and_then(|n| n.checked_add(data.len()))
        .ok_or("FLAC picture length overflow")?;
    if total > 0x00ff_ffff {
        return Err("FLAC picture exceeds the FLAC block limit".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| "FLAC picture exceeds available memory")?;
    out.extend_from_slice(&kind.to_be_bytes());
    out.extend_from_slice(&(mime.len() as u32).to_be_bytes());
    out.extend_from_slice(mime.as_bytes());
    out.extend_from_slice(&(description.len() as u32).to_be_bytes());
    out.extend_from_slice(description.as_bytes());
    for n in [width, height, depth, colors, data.len() as u32] {
        out.extend_from_slice(&n.to_be_bytes());
    }
    out.extend_from_slice(&data);
    Ok(out)
}

fn flac_fields(path: &Path, budget: &IoBudget) -> R<Value> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let (blocks, _) = scan_flac_blocks_file(&mut file, len)?;
    if blocks.iter().filter(|b| b.ty == 4).count() > 1 {
        return Err("Duplicate FLAC comment blocks".into());
    }
    let mut comments = Vec::new();
    let mut pictures = Vec::new();
    for block in blocks {
        check_cancelled()?;
        if block.ty == 4 {
            let payload =
                budget.read_exact_at(&mut file, block.payload, block.size, "FLAC comments")?;
            let entries = parse_vc(&payload)?;
            for (key, value) in entries {
                if !identity_field(&key) {
                    reserve_entry(&mut comments, "FLAC comments")?;
                    comments.push(json!({"key":key,"value":value}));
                }
            }
        } else if block.ty == 6 {
            let payload =
                budget.read_exact_at(&mut file, block.payload, block.size, "FLAC picture")?;
            reserve_entry(&mut pictures, "FLAC pictures")?;
            pictures.push(flac_picture(&payload, budget)?);
        }
    }
    Ok(json!({"container":"flac","comments":comments,"pictures":pictures}))
}

fn build_vc(vendor: &[u8], entries: &[(String, String)], budget: &IoBudget) -> R<Vec<u8>> {
    let mut size = 8usize
        .checked_add(vendor.len())
        .ok_or("FLAC comments are too large")?;
    for (key, value) in entries {
        check_cancelled()?;
        let entry = key
            .len()
            .checked_add(value.len())
            .and_then(|n| n.checked_add(1))
            .ok_or("FLAC comment is too large")?;
        u32::try_from(entry).map_err(|_| "FLAC comment is too large")?;
        size = size
            .checked_add(4)
            .and_then(|n| n.checked_add(entry))
            .ok_or("FLAC comments are too large")?;
    }
    if size > 0x00ff_ffff {
        return Err("FLAC comments exceed the 16 MiB block limit".into());
    }
    budget.check_allocation(size as u64, "FLAC comments")?;
    let mut out = Vec::new();
    out.try_reserve_exact(size)
        .map_err(|_| "FLAC comments exceed available memory")?;
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (key, value) in entries {
        out.extend_from_slice(&((key.len() + value.len() + 1) as u32).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.push(b'=');
        out.extend_from_slice(value.as_bytes());
    }
    Ok(out)
}

fn with_last_flag(payload: &[u8], last: bool) -> R<Vec<u8>> {
    if payload.len() > 0x00FF_FFFF {
        return Err("The FLAC VORBIS_COMMENT block exceeds the 16 MiB FLAC block limit".into());
    }
    let mut out = Vec::with_capacity(4 + payload.len());
    out.push(4u8 | if last { 0x80 } else { 0 });
    out.push((payload.len() >> 16) as u8);
    out.push((payload.len() >> 8) as u8);
    out.push(payload.len() as u8);
    out.extend_from_slice(payload);
    Ok(out)
}

fn read_flac_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let (blocks, _) = scan_flac_blocks_file(file, file_len)?;
    if blocks.iter().filter(|block| block.ty == 4).count() > 1 {
        return Err("Duplicate FLAC comment blocks".into());
    }
    let Some(block) = blocks.iter().find(|block| block.ty == 4) else {
        return Ok(TagMap::new());
    };
    let payload = budget.read_exact_at(file, block.payload, block.size, "FLAC VORBIS_COMMENT")?;
    let entries = parse_vc(&payload)?;
    let mut tags = TagMap::new();
    for (key, value) in entries {
        if let Some(canonical) = flac_canonical(&key) {
            if !tags.contains_key(canonical) && !value.is_empty() {
                tags.insert(canonical.to_owned(), value);
            }
        }
    }
    Ok(tags)
}

fn write_flac_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    let (blocks, audio) = scan_flac_blocks_file(src, file_len)?;
    if blocks.iter().filter(|block| block.ty == 4).count() > 1 {
        return Err("Duplicate FLAC comment blocks".into());
    }
    if !blocks.iter().any(|block| block.ty == 0) {
        return Err("The FLAC file carries no STREAMINFO block".into());
    }
    let vc_block = blocks.iter().find(|block| block.ty == 4);
    let entries = match vc_block {
        Some(block) => {
            let payload =
                budget.read_exact_at(src, block.payload, block.size, "FLAC VORBIS_COMMENT")?;
            let entries = parse_vc(&payload)?;
            entries
        }
        None => Vec::new(),
    };
    let mut pictures: Option<Vec<Vec<u8>>> = None;
    let entries = if let Some(fields) = fields {
        let object = fields.as_object().ok_or("FLAC fields must be an object")?;
        for key in object.keys() {
            if !matches!(key.as_str(), "container" | "comments" | "pictures") {
                return Err(format!("Unknown FLAC fields key {key:?}"));
            }
        }
        if object.get("container").and_then(Value::as_str) != Some("flac") {
            return Err("FLAC fields require container flac".into());
        }
        let comments = object
            .get("comments")
            .and_then(Value::as_array)
            .ok_or("FLAC comments must be an array")?;
        let picture_values = object
            .get("pictures")
            .and_then(Value::as_array)
            .ok_or("FLAC pictures must be an array")?;
        let mut parsed = Vec::new();
        parsed
            .try_reserve(comments.len())
            .map_err(|_| "FLAC comments exceed available memory")?;
        for comment in comments {
            check_cancelled()?;
            let item = comment
                .as_object()
                .ok_or("FLAC comment must be an object")?;
            if item.len() != 2 || !item.contains_key("key") || !item.contains_key("value") {
                return Err("FLAC comment requires key and value only".into());
            }
            let key = item["key"]
                .as_str()
                .ok_or("FLAC comment key must be text")?;
            let value = item["value"]
                .as_str()
                .ok_or("FLAC comment value must be text")?;
            if key.is_empty()
                || !key.bytes().all(|b| (0x20..=0x7d).contains(&b) && b != b'=')
                || identity_field(key)
                || value.contains('\0')
            {
                return Err("Invalid or private FLAC comment".into());
            }
            parsed.push((key.to_owned(), value.to_owned()));
        }
        let mut parsed_pictures = Vec::new();
        parsed_pictures
            .try_reserve(picture_values.len())
            .map_err(|_| "FLAC pictures exceed available memory")?;
        for picture in picture_values {
            check_cancelled()?;
            parsed_pictures.push(flac_picture_bytes(picture, budget)?);
        }
        pictures = Some(parsed_pictures);
        parsed
    } else {
        entries
    };
    let mut merged: Vec<(String, String)> = Vec::new();
    let mut emitted: Vec<String> = Vec::new();
    for (key, value) in &entries {
        if identity_field(key) {
            continue;
        }
        if let Some(canonical) = flac_canonical(key) {
            match changes.get(canonical) {
                Some(TagChange::Set(value)) => {
                    let stored = if canonical == "language" {
                        normalize_language(value)?
                    } else {
                        value.clone()
                    };
                    if !emitted.iter().any(|item| item == canonical) {
                        merged.push((flac_atom(canonical).to_owned(), stored));
                        emitted.push(canonical.to_owned());
                    }
                }
                Some(TagChange::Remove) => {}
                None => merged.push((key.clone(), value.clone())),
            }
        } else {
            merged.push((key.clone(), value.clone()));
        }
    }
    for tag in TAGS {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.iter().any(|item| item.as_str() == tag) {
                let stored = if tag == "language" {
                    normalize_language(value)?
                } else {
                    value.clone()
                };
                merged.push((flac_atom(tag).to_owned(), stored));
            }
        }
    }
    let vc_payload = build_vc(&[], &merged, budget)?;
    if let Some(pictures) = pictures {
        let mut output_blocks: Vec<(u8, Option<&[u8]>, Option<&FlacBlock>)> = Vec::new();
        for block in &blocks {
            check_cancelled()?;
            if block.ty == 4 || block.ty == 6 {
                continue;
            }
            reserve_entry(&mut output_blocks, "FLAC output blocks")?;
            output_blocks.push((block.ty, None, Some(block)));
            if block.ty == 0 {
                reserve_entry(&mut output_blocks, "FLAC output blocks")?;
                output_blocks.push((4, Some(vc_payload.as_slice()), None));
                for picture in &pictures {
                    reserve_entry(&mut output_blocks, "FLAC output blocks")?;
                    output_blocks.push((6, Some(picture.as_slice()), None));
                }
            }
        }
        dst.write_all(b"fLaC")
            .map_err(|e| format!("Failed to write FLAC marker: {e}"))?;
        let mut written = 4u64;
        for (index, (ty, payload, original)) in output_blocks.iter().enumerate() {
            check_cancelled()?;
            let size = payload
                .as_ref()
                .map_or_else(|| original.unwrap().size, |p| p.len() as u64);
            if size > 0x00ff_ffff {
                return Err("FLAC metadata block exceeds 16 MiB".into());
            }
            let hdr = [
                *ty | if index + 1 == output_blocks.len() {
                    0x80
                } else {
                    0
                },
                (size >> 16) as u8,
                (size >> 8) as u8,
                size as u8,
            ];
            dst.write_all(&hdr)
                .map_err(|e| format!("Failed to write FLAC block: {e}"))?;
            written += 4;
            if let Some(payload) = payload {
                dst.write_all(payload)
                    .map_err(|e| format!("Failed to write FLAC block: {e}"))?;
                written += payload.len() as u64;
            } else {
                let block = original.unwrap();
                written += budget.copy_range(src, dst, block.payload, block.size)?;
            }
        }
        written += budget.copy_range(src, dst, audio, file_len - audio)?;
        return Ok(written);
    }
    let need_insert = vc_block.is_none() && !merged.is_empty();
    let mut inserted = false;
    let mut written = 4u64;
    dst.write_all(b"fLaC")
        .map_err(|e| format!("Failed to write FLAC marker: {e}"))?;
    for block in &blocks {
        if block.ty == 4 {
            let encoded = with_last_flag(&vc_payload, block.last)?;
            dst.write_all(&encoded)
                .map_err(|e| format!("Failed to write FLAC VORBIS_COMMENT: {e}"))?;
            written += encoded.len() as u64;
            inserted = true;
            continue;
        }
        if need_insert && !inserted && block.ty == 0 {
            let mut hdr = read_at_exact::<4>(src, block.header)?;
            if block.last {
                hdr[0] &= 0x7F;
            }
            dst.write_all(&hdr)
                .map_err(|e| format!("Failed to write FLAC block header: {e}"))?;
            written += 4;
            written += budget.copy_range(src, dst, block.payload, block.size)?;
            let encoded = with_last_flag(&vc_payload, block.last)?;
            dst.write_all(&encoded)
                .map_err(|e| format!("Failed to write FLAC VORBIS_COMMENT: {e}"))?;
            written += encoded.len() as u64;
            inserted = true;
        } else {
            written += budget.copy_range(src, dst, block.header, 4 + block.size)?;
        }
    }
    written += budget.copy_range(src, dst, audio, file_len - audio)?;
    Ok(written)
}

fn strip_flac_stream(src: &mut File, file_len: u64, dst: &mut File, budget: &IoBudget) -> R<u64> {
    let (blocks, audio) = scan_flac_blocks_file(src, file_len)?;
    let Some(vc) = blocks.iter().find(|block| block.ty == 4) else {
        return budget.copy_range(src, dst, 0, file_len);
    };
    let vc_was_last = vc.last;
    let kept: Vec<&FlacBlock> = blocks.iter().filter(|block| block.ty != 4).collect();
    let mut written = 4u64;
    dst.write_all(b"fLaC")
        .map_err(|e| format!("Failed to write FLAC marker: {e}"))?;
    for (idx, block) in kept.iter().enumerate() {
        let is_new_last = vc_was_last && idx + 1 == kept.len();
        if is_new_last {
            let mut hdr = read_at_exact::<4>(src, block.header)?;
            hdr[0] |= 0x80;
            dst.write_all(&hdr)
                .map_err(|e| format!("Failed to write FLAC block header: {e}"))?;
            written += 4;
            written += budget.copy_range(src, dst, block.payload, block.size)?;
        } else {
            written += budget.copy_range(src, dst, block.header, 4 + block.size)?;
        }
    }
    written += budget.copy_range(src, dst, audio, file_len - audio)?;
    Ok(written)
}
