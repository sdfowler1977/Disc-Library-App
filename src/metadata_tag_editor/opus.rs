// Ogg Opus packet and page handling. Rewrites only the two header packets;
// audio pages keep their payload, flags and granule positions.
struct OpusHeaders {
    head: Vec<u8>,
    tags: Vec<u8>,
    audio_at: u64,
    serial: [u8; 4],
    next_sequence: u32,
}

fn ogg_crc(bytes: &[u8]) -> u32 {
    if let Some(crc) = active_ogg_crc32(bytes) {
        return crc;
    }
    let mut crc = 0u32;
    for &byte in bytes {
        crc ^= (byte as u32) << 24;
        for _ in 0..8 {
            crc = (crc << 1)
                ^ if crc & 0x8000_0000 != 0 {
                    0x04c1_1db7
                } else {
                    0
                };
        }
    }
    crc
}

fn opus_page(
    src: &mut File,
    at: u64,
    file_len: u64,
    budget: &IoBudget,
) -> R<(Vec<u8>, u64, Reservation)> {
    if at.checked_add(27).is_none_or(|end| end > file_len) {
        return Err("The Ogg page is truncated".into());
    }
    let fixed = read_at_exact::<27>(src, at)?;
    if &fixed[..4] != b"OggS" || fixed[4] != 0 || fixed[5] & !7 != 0 {
        return Err("The Ogg page header is invalid".into());
    }
    let count = fixed[26] as u64;
    let mut lacing = [0u8; 255];
    let lace = &mut lacing[..count as usize];
    src.read_exact(lace)
        .map_err(|e| format!("Ogg segment lengths: {e}"))?;
    let payload: u64 = lace.iter().map(|n| *n as u64).sum();
    let len = 27 + count + payload;
    if at.checked_add(len).is_none_or(|end| end > file_len) {
        return Err("The Ogg page payload is truncated".into());
    }
    let window = Reservation::new(len, "Ogg page")?;
    let mut page = Vec::new();
    page.try_reserve_exact(budget.check_allocation(len, "Ogg page")?)
        .map_err(|_| "Cannot allocate Ogg page")?;
    page.extend_from_slice(&fixed);
    page.extend_from_slice(lace);
    page.resize(len as usize, 0);
    src.read_exact(&mut page[27 + count as usize..])
        .map_err(|e| format!("Ogg payload: {e}"))?;
    let expected = u32::from_le_bytes(page[22..26].try_into().unwrap());
    page[22..26].fill(0);
    if ogg_crc(&page) != expected {
        return Err("The Ogg page checksum is invalid".into());
    }
    Ok((page, at + len, window))
}

fn opus_headers(src: &mut File, file_len: u64, budget: &IoBudget) -> R<OpusHeaders> {
    let mut at = 0u64;
    let mut serial = [0; 4];
    let mut expected_seq = 0u32;
    let mut head = Vec::new();
    let mut tags = Vec::new();
    let mut packet = 0u8;
    let mut continued = false;
    loop {
        check_cancelled()?;
        let page_at = at;
        let (page, next, _window) = opus_page(src, at, file_len, budget)?;
        retain(
            (page.len() as u64).saturating_mul(8),
            "Opus metadata and copies",
        )?;
        at = next;
        if expected_seq == 0 {
            serial.copy_from_slice(&page[14..18]);
        }
        if page[14..18] != serial
            || u32::from_le_bytes(page[18..22].try_into().unwrap()) != expected_seq
        {
            return Err("Multiplexed or discontinuous Ogg streams are unsupported".into());
        }
        if (expected_seq == 0) != (page[5] & 2 != 0) || (page[5] & 4 != 0) {
            return Err("The Ogg header page flags are invalid".into());
        }
        if (page[5] & 1 != 0) != continued {
            return Err("The Ogg packet continuation flag is invalid".into());
        }
        expected_seq = expected_seq
            .checked_add(1)
            .ok_or("The Ogg page sequence overflows")?;
        let count = page[26] as usize;
        if count == 0 {
            return Err("An Opus header page has no packet segments".into());
        }
        let mut cursor = 27 + count;
        for (i, &lace) in page[27..27 + count].iter().enumerate() {
            let target = if packet == 0 { &mut head } else { &mut tags };
            budget.check_allocation((target.len() + lace as usize) as u64, "Opus header packet")?;
            target
                .try_reserve(lace as usize)
                .map_err(|_| "Failed to allocate Opus header packet")?;
            target.extend_from_slice(&page[cursor..cursor + lace as usize]);
            cursor += lace as usize;
            if lace < 255 {
                continued = false;
                packet += 1;
                if packet == 2 {
                    if i + 1 != count {
                        return Err("Opus audio shares a metadata page".into());
                    }
                    if head.len() < 19
                        || &head[..8] != b"OpusHead"
                        || head[8] != 1
                        || head[9] == 0
                        || &tags[..tags.len().min(8)] != b"OpusTags"
                    {
                        return Err("The Ogg stream is not valid Opus".into());
                    }
                    if at == file_len {
                        return Err("The Opus file has no audio pages".into());
                    }
                    return Ok(OpusHeaders {
                        head,
                        tags,
                        audio_at: at,
                        serial,
                        next_sequence: expected_seq,
                    });
                }
                if i + 1 != count {
                    return Err("Opus header packets must occupy separate pages".into());
                }
            } else {
                continued = true;
            }
        }
        if at == file_len {
            return Err(format!("The Opus headers end at page {page_at}"));
        }
    }
}

fn opus_comments(bytes: &[u8]) -> R<Vec<(String, String)>> {
    if bytes.len() < 16 || &bytes[..8] != b"OpusTags" {
        return Err("The OpusTags packet is invalid".into());
    }
    let mut pos = 8usize;
    let vendor_len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if vendor_len > bytes.len().saturating_sub(pos + 4) {
        return Err("The Opus vendor is truncated".into());
    }
    pos += vendor_len;
    let count = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let mut out = Vec::new();
    for _ in 0..count {
        if pos + 4 > bytes.len() {
            return Err("The Opus comment length is truncated".into());
        }
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if len > bytes.len() - pos {
            return Err("The Opus comment is truncated".into());
        }
        let text = &bytes[pos..pos + len];
        pos += len;
        let eq = text
            .iter()
            .position(|c| *c == b'=')
            .ok_or("The Opus comment has no key")?;
        let key = std::str::from_utf8(&text[..eq])
            .map_err(|_| "The Opus comment key is invalid UTF-8")?;
        let value = std::str::from_utf8(&text[eq + 1..])
            .map_err(|_| "The Opus comment value is invalid UTF-8")?;
        reserve_entry(&mut out, "Opus comments")?;
        out.push((key.to_owned(), value.to_owned()));
    }
    Ok(out)
}

fn opus_tags(entries: &[(String, String)], budget: &IoBudget) -> R<Vec<u8>> {
    let mut out = b"OpusTags".to_vec();
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(
        &u32::try_from(entries.len())
            .map_err(|_| "Too many Opus comments")?
            .to_le_bytes(),
    );
    for (key, value) in entries {
        let len = key
            .len()
            .checked_add(1)
            .and_then(|n| n.checked_add(value.len()))
            .ok_or("Opus comment size overflow")?;
        budget.check_allocation((out.len() + 4 + len) as u64, "OpusTags packet")?;
        out.try_reserve(4 + len)
            .map_err(|_| "Failed to allocate OpusTags packet")?;
        out.extend_from_slice(
            &u32::try_from(len)
                .map_err(|_| "Opus comment exceeds format length")?
                .to_le_bytes(),
        );
        out.extend_from_slice(key.as_bytes());
        out.push(b'=');
        out.extend_from_slice(value.as_bytes());
    }
    Ok(out)
}

fn emit_packet(dst: &mut File, packet: &[u8], serial: [u8; 4], seq: &mut u32, bos: bool) -> R<u64> {
    let mut laces = Vec::new();
    let segments = packet.len() / 255 + 1;
    let _lengths = Reservation::new(segments as u64, "Ogg segment lengths")?;
    laces
        .try_reserve_exact(segments)
        .map_err(|_| "Cannot allocate Ogg segment lengths")?;
    let mut remaining = packet.len();
    while remaining >= 255 {
        laces.push(255u8);
        remaining -= 255;
    }
    laces.push(remaining as u8);
    let mut written = 0u64;
    let mut offset = 0usize;
    for (part, segment_group) in laces.chunks(255).enumerate() {
        check_cancelled()?;
        let payload_len: usize = segment_group.iter().map(|n| *n as usize).sum();
        let _window = Reservation::new(
            (27 + segment_group.len() + payload_len) as u64,
            "Ogg output page",
        )?;
        let mut page = Vec::new();
        page.try_reserve_exact(27 + segment_group.len() + payload_len)
            .map_err(|_| "Failed to allocate Ogg page")?;
        page.extend_from_slice(b"OggS");
        page.push(0);
        page.push((if bos && part == 0 { 2 } else { 0 }) | if part > 0 { 1 } else { 0 });
        page.extend_from_slice(
            &(if part + 1 == laces.chunks(255).len() {
                0u64
            } else {
                u64::MAX
            })
            .to_le_bytes(),
        );
        page.extend_from_slice(&serial);
        page.extend_from_slice(&seq.to_le_bytes());
        page.extend_from_slice(&[0; 4]);
        page.push(segment_group.len() as u8);
        page.extend_from_slice(segment_group);
        page.extend_from_slice(&packet[offset..offset + payload_len]);
        let checksum = ogg_crc(&page);
        page[22..26].copy_from_slice(&checksum.to_le_bytes());
        dst.write_all(&page)
            .map_err(|e| format!("Failed to write Ogg page: {e}"))?;
        written += page.len() as u64;
        offset += payload_len;
        *seq = seq
            .checked_add(1)
            .ok_or("The Ogg page sequence overflows")?;
    }
    Ok(written)
}

fn opus_fields(path: &Path, budget: &IoBudget) -> R<Value> {
    use base64::Engine as _;
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let headers = opus_headers(&mut file, file_len, budget)?;
    let mut comments = Vec::new();
    let mut pictures = Vec::new();
    for (key, value) in opus_comments(&headers.tags)? {
        check_cancelled()?;
        if identity_field(&key) {
            continue;
        }
        if key.eq_ignore_ascii_case("METADATA_BLOCK_PICTURE") {
            let raw = base64::engine::general_purpose::STANDARD
                .decode(value.trim())
                .map_err(|_| "Invalid Opus METADATA_BLOCK_PICTURE base64")?;
            reserve_entry(&mut pictures, "Opus pictures")?;
            pictures.push(flac_picture(&raw, budget)?);
        } else {
            reserve_entry(&mut comments, "Opus comments")?;
            comments.push(json!({"key": key, "value": value}));
        }
    }
    Ok(json!({"container": "opus", "comments": comments, "pictures": pictures}))
}

fn transform_opus(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: Option<&TagChanges>,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    use base64::Engine as _;
    let headers = opus_headers(src, file_len, budget)?;
    let mut entries = if let Some(fields) = fields {
        let object = fields.as_object().ok_or("Opus fields must be an object")?;
        for key in object.keys() {
            if !matches!(key.as_str(), "container" | "comments" | "pictures") {
                return Err(format!("Unknown Opus fields key {key:?}"));
            }
        }
        if object.get("container").and_then(Value::as_str) != Some("opus") {
            return Err("Opus fields require container opus".into());
        }
        let comments = object
            .get("comments")
            .and_then(Value::as_array)
            .ok_or("Opus comments must be an array")?;
        let picture_values = match object.get("pictures") {
            Some(Value::Array(items)) => items.as_slice(),
            None => &[],
            Some(_) => return Err("Opus pictures must be an array".into()),
        };
        let mut parsed = Vec::new();
        for comment in comments {
            check_cancelled()?;
            let item = comment
                .as_object()
                .ok_or("Opus comment must be an object")?;
            if item.len() != 2 || !item.contains_key("key") || !item.contains_key("value") {
                return Err("Opus comment requires key and value only".into());
            }
            let key = item["key"]
                .as_str()
                .ok_or("Opus comment key must be text")?;
            let value = item["value"]
                .as_str()
                .ok_or("Opus comment value must be text")?;
            if key.is_empty()
                || !key.bytes().all(|b| (0x20..=0x7d).contains(&b) && b != b'=')
                || identity_field(key)
                || key.eq_ignore_ascii_case("METADATA_BLOCK_PICTURE")
                || value.contains('\0')
            {
                return Err("Invalid or private Opus comment".into());
            }
            reserve_entry(&mut parsed, "Opus comments")?;
            parsed.push((key.to_owned(), value.to_owned()));
        }
        for picture in picture_values {
            check_cancelled()?;
            let raw = flac_picture_bytes(picture, budget)?;
            let encoded = base64::engine::general_purpose::STANDARD.encode(&raw);
            reserve_entry(&mut parsed, "Opus pictures")?;
            parsed.push(("METADATA_BLOCK_PICTURE".to_owned(), encoded));
        }
        parsed
    } else if changes.is_some() {
        opus_comments(&headers.tags)?
    } else {
        Vec::new()
    };
    let mut merged = Vec::new();
    let mut emitted = std::collections::BTreeSet::new();
    if let Some(changes) = changes {
        for (key, value) in entries.drain(..) {
            if identity_field(&key) {
                continue;
            }
            if let Some(tag) = flac_canonical(&key) {
                match changes.get(tag) {
                    Some(TagChange::Set(value)) if emitted.insert(tag) => {
                        let stored = if tag == "language" {
                            normalize_language(value)?
                        } else {
                            value.clone()
                        };
                        merged.push((flac_atom(tag).to_owned(), stored))
                    }
                    Some(_) => {}
                    None => merged.push((key, value)),
                }
            } else {
                merged.push((key, value));
            }
        }
        for tag in TAGS {
            if let Some(TagChange::Set(value)) = changes.get(tag) {
                if emitted.insert(tag) {
                    let stored = if tag == "language" {
                        normalize_language(value)?
                    } else {
                        value.clone()
                    };
                    merged.push((flac_atom(tag).to_owned(), stored));
                }
            }
        }
    }
    let tags = opus_tags(&merged, budget)?;
    let mut seq = 0u32;
    let mut written = emit_packet(dst, &headers.head, headers.serial, &mut seq, true)?;
    written += emit_packet(dst, &tags, headers.serial, &mut seq, false)?;
    let mut at = headers.audio_at;
    let mut source_seq = headers.next_sequence;
    let mut eos = false;
    while at < file_len {
        check_cancelled()?;
        let (mut page, next, _window) = opus_page(src, at, file_len, budget)?;
        if page[14..18] != headers.serial
            || u32::from_le_bytes(page[18..22].try_into().unwrap()) != source_seq
        {
            return Err("Multiplexed or discontinuous Ogg streams are unsupported".into());
        }
        if page[5] & 2 != 0 || eos {
            return Err("The Opus audio page flags are invalid".into());
        }
        eos = page[5] & 4 != 0;
        page[18..22].copy_from_slice(&seq.to_le_bytes());
        page[22..26].fill(0);
        let checksum = ogg_crc(&page);
        page[22..26].copy_from_slice(&checksum.to_le_bytes());
        dst.write_all(&page)
            .map_err(|e| format!("Failed to write Opus audio page: {e}"))?;
        written += page.len() as u64;
        seq = seq
            .checked_add(1)
            .ok_or("The Ogg page sequence overflows")?;
        source_seq = source_seq
            .checked_add(1)
            .ok_or("The Ogg page sequence overflows")?;
        at = next;
    }
    if !eos {
        return Err("The Opus stream has no final audio page".into());
    }
    Ok(written)
}

fn read_opus_tags_file(src: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let headers = opus_headers(src, file_len, budget)?;
    let mut tags = TagMap::new();
    for (key, value) in opus_comments(&headers.tags)? {
        if let Some(tag) = flac_canonical(&key) {
            if !value.is_empty() {
                tags.entry(tag.to_owned()).or_insert(value);
            }
        }
    }
    Ok(tags)
}
fn write_opus_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    transform_opus(src, file_len, dst, Some(changes), budget, fields)
}
fn strip_opus_stream(src: &mut File, file_len: u64, dst: &mut File, budget: &IoBudget) -> R<u64> {
    transform_opus(src, file_len, dst, None, budget, None)
}
