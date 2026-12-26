// AIFF and AIFC FORM chunks. All media chunks are streamed without decoding or rewriting.
struct AiffChunk {
    id: [u8; 4],
    start: u64,
    size: u64,
    end: u64,
}

fn aiff_chunks(file: &mut File, file_len: u64) -> R<Vec<AiffChunk>> {
    if file_len < 12 {
        return Err("AIFF FORM header is truncated".into());
    }
    let head = read_at_exact::<12>(file, 0)?;
    if &head[..4] != b"FORM" || !matches!(&head[8..12], b"AIFF" | b"AIFC") {
        return Err("The file is not AIFF or AIFC".into());
    }
    let total = u32::from_be_bytes(head[4..8].try_into().unwrap()) as u64 + 8;
    if total != file_len {
        return Err("AIFF FORM size does not match the file".into());
    }
    let mut out = Vec::new();
    let mut at = 12u64;
    let mut comm = false;
    let mut ssnd = false;
    while at < file_len {
        check_cancelled()?;
        if file_len - at < 8 {
            return Err("AIFF chunk header is truncated".into());
        }
        let h = read_at_exact::<8>(file, at)?;
        let size = u32::from_be_bytes(h[4..8].try_into().unwrap()) as u64;
        let end = at
            .checked_add(8)
            .and_then(|n| n.checked_add(size))
            .and_then(|n| n.checked_add(size & 1))
            .ok_or("AIFF chunk size overflow")?;
        if end > file_len {
            return Err("AIFF chunk exceeds FORM".into());
        }
        let id: [u8; 4] = h[..4].try_into().unwrap();
        if &id == b"COMM" {
            if size < if &head[8..12] == b"AIFC" { 22 } else { 18 } {
                return Err("AIFF common chunk is truncated".into());
            }
            comm = true;
        }
        if &id == b"SSND" {
            if size < 8 {
                return Err("AIFF sound chunk is truncated".into());
            }
            ssnd = true;
        }
        reserve_entry(&mut out, "AIFF chunks")?;
        out.push(AiffChunk {
            id,
            start: at,
            size,
            end,
        });
        at = end;
    }
    if !comm || !ssnd {
        return Err("AIFF requires common and sound chunks".into());
    }
    Ok(out)
}

fn aiff_key(id: &[u8; 4]) -> Option<&'static str> {
    match id {
        b"NAME" => Some("title"),
        b"AUTH" => Some("artist"),
        b"ANNO" => Some("comment"),
        b"(c) " => Some("copyright"),
        _ => None,
    }
}
fn aiff_identity(file: &mut File, chunk: &AiffChunk) -> R<bool> {
    if &chunk.id == b"APPL" && chunk.size >= 4 {
        let signature = read_at_exact::<4>(file, chunk.start + 8)?;
        return Ok(std::str::from_utf8(&signature)
            .ok()
            .is_some_and(identity_field));
    }
    Ok(false)
}
fn aiff_id3(file: &mut File, chunk: &AiffChunk, budget: &IoBudget) -> R<(u8, Vec<Id3Frame>)> {
    let data = budget.read_exact_at(file, chunk.start + 8, chunk.size, "AIFF ID3 metadata")?;
    if data.len() < 10 || &data[..3] != b"ID3" || !(3..=4).contains(&data[3]) || data[5] != 0 {
        return Err("Unsupported AIFF ID3 header".into());
    }
    let len = synchsafe_size(&data[6..10]);
    if len.checked_add(10) != Some(data.len()) {
        return Err("AIFF ID3 size does not match chunk".into());
    }
    Ok((data[3], parse_id3_frames(&data[10..], data[3])?))
}
fn aiff_text(data: &[u8]) -> String {
    decode_latin1(data).trim_end_matches('\0').to_owned()
}
fn aiff_bytes(value: &str) -> R<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(value.len())
        .map_err(|_| "AIFF text allocation failed")?;
    for c in value.chars() {
        out.push(
            u8::try_from(c as u32)
                .map_err(|_| "AIFF text requires Latin-1; use a Unicode ID3 field".to_owned())?,
        );
    }
    Ok(out)
}
fn read_aiff_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let mut tags = TagMap::new();
    for chunk in aiff_chunks(file, file_len)? {
        if let Some(key) = aiff_key(&chunk.id) {
            let data = budget.read_exact_at(file, chunk.start + 8, chunk.size, "AIFF text")?;
            tags.entry(key.to_owned())
                .or_insert_with(|| aiff_text(&data));
        } else if &chunk.id == b"ID3 " {
            let (version, frames) = aiff_id3(file, &chunk, budget)?;
            for frame in frames {
                if let Some(key) = id3_frame_tag(&frame, version) {
                    if let Some(value) = decode_id3_frame_text(&frame, key, version) {
                        tags.entry(key.to_owned()).or_insert(value);
                    }
                }
            }
        }
    }
    Ok(tags)
}
fn aiff_write_chunk(dst: &mut File, id: &[u8; 4], data: &[u8]) -> R<u64> {
    let size = u32::try_from(data.len()).map_err(|_| "AIFF metadata chunk exceeds 4 GiB")?;
    dst.write_all(id)
        .and_then(|_| dst.write_all(&size.to_be_bytes()))
        .and_then(|_| dst.write_all(data))
        .map_err(|e| format!("AIFF metadata write failed: {e}"))?;
    if size & 1 != 0 {
        dst.write_all(&[0])
            .map_err(|e| format!("AIFF metadata pad write failed: {e}"))?;
    }
    Ok(8 + size as u64 + u64::from(size & 1))
}
fn aiff_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: Option<&TagChanges>,
    budget: &IoBudget,
) -> R<u64> {
    let chunks = aiff_chunks(src, file_len)?;
    if let Some(changes) = changes {
        for key in changes.keys() {
            if !ID3_ORDER.contains(&key.as_str()) {
                return Err(format!("AIFF cannot represent the {key} field"));
            }
        }
    }
    let mut legacy = Vec::new();
    let mut version = 4u8;
    let mut has_id3 = false;
    for chunk in &chunks {
        if &chunk.id == b"ID3 " {
            if has_id3 {
                return Err("Multiple AIFF ID3 chunks need explicit reconciliation".into());
            }
            has_id3 = true;
            let (v, frames) = aiff_id3(src, chunk, budget)?;
            version = v;
            legacy = frames;
        }
    }
    let mut id3 = Vec::new();
    for frame in &legacy {
        check_cancelled()?;
        if id3_identity_frame(frame, version) {
            continue;
        }
        let tag = id3_frame_tag(frame, version);
        if let Some(key) = tag {
            if changes.is_none() || changes.is_some_and(|c| c.contains_key(key)) {
                continue;
            }
        }
        reserve_entry(&mut id3, "AIFF ID3 frames")?;
        id3.push(if version == 3 {
            rebuild_v23_frame(&frame.id, &frame.flags, &frame.payload)?
        } else {
            rebuild_frame(&frame.id, &frame.flags, &frame.payload)
        });
    }
    if let Some(changes) = changes {
        let language = match changes.get("language") {
            Some(TagChange::Set(v)) => normalize_language(v)?,
            _ => "eng".to_owned(),
        };
        for key in ID3_ORDER {
            if let Some(TagChange::Set(value)) = changes.get(key) {
                let value = id3_frame_value(key, value, &language);
                reserve_entry(&mut id3, "AIFF ID3 frames")?;
                id3.push(if version == 3 {
                    build_v23_frame(key, &value, &language)?
                } else {
                    build_frame(key, &value, &language)
                });
            }
        }
    }
    let mut id3_data = Vec::new();
    if !id3.is_empty() {
        let len = id3
            .iter()
            .try_fold(0usize, |n, v| n.checked_add(v.len()))
            .ok_or("AIFF ID3 size overflow")?;
        if len > 0x0fff_ffff {
            return Err("AIFF ID3 metadata exceeds format size".into());
        }
        budget.check_allocation((10 + len) as u64, "AIFF ID3 metadata")?;
        id3_data
            .try_reserve_exact(10 + len)
            .map_err(|_| "AIFF ID3 allocation failed")?;
        id3_data.extend_from_slice(b"ID3");
        id3_data.extend_from_slice(&[version, 0, 0]);
        id3_data.extend_from_slice(&write_synchsafe(len));
        for frame in id3 {
            id3_data.extend_from_slice(&frame);
        }
    }
    let mut total = 12u64;
    let mut canonical = Vec::new();
    if let Some(changes) = changes {
        for (key, id) in [
            ("title", *b"NAME"),
            ("artist", *b"AUTH"),
            ("comment", *b"ANNO"),
            ("copyright", *b"(c) "),
        ] {
            if let Some(TagChange::Set(value)) = changes.get(key) {
                reserve_entry(&mut canonical, "AIFF text fields")?;
                canonical.push((id, aiff_bytes(value)?));
            }
        }
    }
    for chunk in &chunks {
        let omit = aiff_identity(src, chunk)?
            || &chunk.id == b"ID3 "
            || aiff_key(&chunk.id).is_some_and(|key| {
                changes.is_some_and(|c| c.contains_key(key)) || changes.is_none()
            });
        if !omit {
            total = total
                .checked_add(chunk.end - chunk.start)
                .ok_or("AIFF FORM size overflow")?;
        }
    }
    for (_, v) in &canonical {
        total = total
            .checked_add(8 + v.len() as u64 + (v.len() as u64 & 1))
            .ok_or("AIFF FORM size overflow")?;
    }
    if !id3_data.is_empty() {
        total = total
            .checked_add(8 + id3_data.len() as u64 + (id3_data.len() as u64 & 1))
            .ok_or("AIFF FORM size overflow")?;
    }
    let form_size = u32::try_from(total - 8).map_err(|_| "AIFF FORM exceeds 4 GiB")?;
    let head = read_at_exact::<12>(src, 0)?;
    dst.write_all(b"FORM")
        .and_then(|_| dst.write_all(&form_size.to_be_bytes()))
        .and_then(|_| dst.write_all(&head[8..12]))
        .map_err(|e| format!("AIFF header write failed: {e}"))?;
    for chunk in &chunks {
        check_cancelled()?;
        let omit = aiff_identity(src, chunk)?
            || &chunk.id == b"ID3 "
            || aiff_key(&chunk.id).is_some_and(|key| {
                changes.is_some_and(|c| c.contains_key(key)) || changes.is_none()
            });
        if !omit {
            budget.copy_range(src, dst, chunk.start, chunk.end - chunk.start)?;
        }
    }
    for (id, v) in canonical {
        aiff_write_chunk(dst, &id, &v)?;
    }
    if !id3_data.is_empty() {
        aiff_write_chunk(dst, b"ID3 ", &id3_data)?;
    }
    Ok(total)
}
fn write_aiff_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
) -> R<u64> {
    aiff_stream(src, file_len, dst, Some(changes), budget)
}
fn strip_aiff_stream(src: &mut File, file_len: u64, dst: &mut File, budget: &IoBudget) -> R<u64> {
    aiff_stream(src, file_len, dst, None, budget)
}
