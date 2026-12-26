// WavPack blocks with optional terminal APEv2 metadata.
struct PackedTag {
    audio_end: u64,
    items: Vec<PackedItem>,
    header: Option<[u8; 32]>,
    footer: Option<[u8; 32]>,
    _reservation: Option<Reservation>,
}
struct PackedItem {
    key: String,
    flags: u32,
    value: Vec<u8>,
}
fn packed_image(file: &mut File, file_len: u64, budget: &IoBudget) -> R<PackedTag> {
    if file_len < 32 || &read_at_exact::<4>(file, 0)? != b"wvpk" {
        return Err("The file has no WavPack block header".into());
    }
    let mut audio_end = file_len;
    let mut header = None;
    let mut footer = None;
    let mut items = Vec::new();
    let mut reservation = None;
    if file_len >= 128 && &read_at_exact::<3>(file, file_len - 128)? == b"TAG" {
        return Err("WavPack ID3v1 trailers require explicit migration".into());
    }
    if file_len >= 32 && &read_at_exact::<8>(file, file_len - 32)? == b"APETAGEX" {
        let foot = read_at_exact::<32>(file, file_len - 32)?;
        let version = u32::from_le_bytes(foot[8..12].try_into().unwrap());
        let size = u32::from_le_bytes(foot[12..16].try_into().unwrap()) as u64;
        let count = u32::from_le_bytes(foot[16..20].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(foot[20..24].try_into().unwrap());
        if version != 2000 || size < 32 || size > file_len || count > size as usize / 9 {
            return Err("The WavPack APE footer is invalid".into());
        }
        let items_start = file_len - size;
        audio_end = items_start;
        if flags & 0x8000_0000 != 0 {
            audio_end = audio_end
                .checked_sub(32)
                .ok_or("The WavPack APE header is missing")?;
            let head = read_at_exact::<32>(file, audio_end)?;
            if &head[..8] != b"APETAGEX" || head[8..20] != foot[8..20] {
                return Err("The WavPack APE header is invalid".into());
            }
            header = Some(head);
        }
        let payload_len = size - 32;
        reservation = Some(Reservation::new(
            payload_len.saturating_mul(3),
            "WavPack APE items",
        )?);
        let payload = budget.read_exact_at(file, items_start, payload_len, "WavPack APE items")?;
        let mut pos = 0usize;
        for _ in 0..count {
            check_cancelled()?;
            if payload.len() - pos < 8 {
                return Err("A WavPack APE item header is truncated".into());
            }
            let value_len = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
            let item_flags = u32::from_le_bytes(payload[pos + 4..pos + 8].try_into().unwrap());
            pos += 8;
            let key_end = payload[pos..]
                .iter()
                .position(|b| *b == 0)
                .map(|n| pos + n)
                .ok_or("A WavPack APE item key is unterminated")?;
            let key_bytes = &payload[pos..key_end];
            if !(2..=255).contains(&key_bytes.len())
                || !key_bytes.iter().all(|b| (0x20..=0x7e).contains(b))
            {
                return Err("A WavPack APE item key is invalid".into());
            }
            let key = String::from_utf8(key_bytes.to_vec())
                .map_err(|_| "A WavPack APE item key is invalid")?;
            pos = key_end + 1;
            let end = pos
                .checked_add(value_len)
                .ok_or("A WavPack APE item length overflows")?;
            if end > payload.len() {
                return Err("A WavPack APE item exceeds the tag".into());
            }
            let mut value = Vec::new();
            value
                .try_reserve_exact(value_len)
                .map_err(|_| "Failed to allocate WavPack APE item")?;
            value.extend_from_slice(&payload[pos..end]);
            reserve_entry(&mut items, "WavPack APE items")?;
            items.push(PackedItem {
                key,
                flags: item_flags,
                value,
            });
            pos = end;
        }
        if pos != payload.len() {
            return Err("The WavPack APE tag has unaccounted bytes".into());
        }
        footer = Some(foot);
    }
    let mut pos = 0u64;
    while pos < audio_end {
        check_cancelled()?;
        if audio_end - pos < 32 {
            return Err("A WavPack block header is truncated".into());
        }
        let block = read_at_exact::<32>(file, pos)?;
        if &block[..4] != b"wvpk" {
            return Err("A WavPack block marker is invalid".into());
        }
        let size = u32::from_le_bytes(block[4..8].try_into().unwrap()) as u64;
        if size < 24 || size + 8 > audio_end - pos {
            return Err("A WavPack block size is invalid".into());
        }
        pos += size + 8;
    }
    Ok(PackedTag {
        audio_end,
        items,
        header,
        footer,
        _reservation: reservation,
    })
}
fn packed_tag(key: &str) -> Option<&'static str> {
    flac_canonical(key)
}
fn read_packed_tags_file(file: &mut File, len: u64, budget: &IoBudget) -> R<TagMap> {
    let image = packed_image(file, len, budget)?;
    let mut tags = TagMap::new();
    for item in image.items {
        if item.flags & 6 != 0 {
            continue;
        }
        if let Some(tag) = packed_tag(&item.key) {
            let text =
                std::str::from_utf8(&item.value).map_err(|_| "A WavPack text item is not UTF-8")?;
            if !text.is_empty() {
                tags.entry(tag.to_owned())
                    .or_insert_with(|| text.to_owned());
            }
        }
    }
    Ok(tags)
}
fn packed_write_item(dst: &mut File, item: &PackedItem) -> R<u64> {
    let len = u32::try_from(item.value.len()).map_err(|_| "A WavPack APE item is too large")?;
    dst.write_all(&len.to_le_bytes())
        .map_err(|e| format!("Failed to write WavPack item: {e}"))?;
    dst.write_all(&item.flags.to_le_bytes())
        .map_err(|e| format!("Failed to write WavPack item: {e}"))?;
    dst.write_all(item.key.as_bytes())
        .map_err(|e| format!("Failed to write WavPack item: {e}"))?;
    dst.write_all(&[0])
        .map_err(|e| format!("Failed to write WavPack item: {e}"))?;
    dst.write_all(&item.value)
        .map_err(|e| format!("Failed to write WavPack item: {e}"))?;
    Ok(9 + item.key.len() as u64 + item.value.len() as u64)
}
fn packed_fields(path: &Path, budget: &IoBudget) -> R<Value> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let image = packed_image(&mut file, len, budget)?;
    let mut items = Vec::new();
    for item in image.items {
        check_cancelled()?;
        if identity_field(&item.key) {
            continue;
        }
        reserve_entry(&mut items, "WavPack APE items")?;
        if item.flags & 6 == 0 {
            let text =
                std::str::from_utf8(&item.value).map_err(|_| "A WavPack text item is not UTF-8")?;
            items.push(json!({"key": item.key, "value": text}));
        } else {
            items.push(json!({
                "key": item.key,
                "flags": item.flags,
                "data_hex": flac_hex(&item.value)?
            }));
        }
    }
    Ok(json!({"container": "wv", "items": items}))
}

fn parse_packed_fields(fields: &Value, budget: &IoBudget) -> R<Vec<PackedItem>> {
    let object = fields
        .as_object()
        .ok_or("WavPack fields must be an object")?;
    for key in object.keys() {
        if !matches!(key.as_str(), "container" | "items") {
            return Err(format!("Unknown WavPack fields key {key:?}"));
        }
    }
    if object.get("container").and_then(Value::as_str) != Some("wv") {
        return Err("WavPack fields require container wv".into());
    }
    let raw_items = object
        .get("items")
        .and_then(Value::as_array)
        .ok_or("WavPack items must be an array")?;
    let mut out = Vec::new();
    for entry in raw_items {
        check_cancelled()?;
        let item = entry
            .as_object()
            .ok_or("WavPack APE item must be an object")?;
        for k in item.keys() {
            if !matches!(k.as_str(), "key" | "value" | "flags" | "data_hex") {
                return Err(format!("Unknown WavPack APE item key {k:?}"));
            }
        }
        let key = item
            .get("key")
            .and_then(Value::as_str)
            .ok_or("WavPack APE item key must be text")?;
        if !(2..=255).contains(&key.len())
            || !key.bytes().all(|b| (0x20..=0x7e).contains(&b))
            || identity_field(key)
        {
            return Err("Invalid or private WavPack APE item key".into());
        }
        let (flags, value) = match (item.get("value"), item.get("data_hex")) {
            (Some(Value::String(text)), None) => {
                if item.contains_key("flags") {
                    return Err("Text WavPack APE item must not set binary flags".into());
                }
                (0u32, text.as_bytes().to_vec())
            }
            (None, Some(Value::String(hex))) => {
                let flags = u32::try_from(
                    item.get("flags")
                        .and_then(Value::as_u64)
                        .unwrap_or(2),
                )
                .map_err(|_| "WavPack APE item flags exceed u32")?;
                if flags & 6 == 0 {
                    return Err("Binary WavPack APE item requires non-text flags".into());
                }
                let data = flac_unhex(hex, budget)?;
                (flags, data)
            }
            _ => {
                return Err(
                    "WavPack APE item must carry either text value or binary data_hex".into(),
                );
            }
        };
        reserve_entry(&mut out, "WavPack output items")?;
        out.push(PackedItem {
            key: key.to_owned(),
            flags,
            value,
        });
    }
    Ok(out)
}

fn write_packed_stream(
    src: &mut File,
    len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    let image = packed_image(src, len, budget)?;
    let source_items = match fields {
        Some(fields) => parse_packed_fields(fields, budget)?,
        None => image.items,
    };
    let mut output = Vec::new();
    let mut emitted = Vec::new();
    for item in source_items {
        check_cancelled()?;
        if identity_field(&item.key) {
            continue;
        }
        if item.flags & 6 == 0 {
            if let Some(tag) = packed_tag(&item.key) {
                if let Some(change) = changes.get(tag) {
                    if let TagChange::Set(value) = change {
                        if !emitted.contains(&tag) {
                            let value = if tag == "language" {
                                normalize_language(value)?
                            } else {
                                value.clone()
                            };
                            reserve_entry(&mut output, "WavPack output items")?;
                            output.push(PackedItem {
                                key: flac_atom(tag).to_owned(),
                                flags: 0,
                                value: value.into_bytes(),
                            });
                            emitted.push(tag);
                        }
                    }
                    continue;
                }
            }
        }
        reserve_entry(&mut output, "WavPack output items")?;
        output.push(item);
    }
    for tag in TAGS {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.contains(&tag) {
                let value = if tag == "language" {
                    normalize_language(value)?
                } else {
                    value.clone()
                };
                reserve_entry(&mut output, "WavPack output items")?;
                output.push(PackedItem {
                    key: flac_atom(tag).to_owned(),
                    flags: 0,
                    value: value.into_bytes(),
                });
                emitted.push(tag);
            }
        }
    }
    let mut written = budget.copy_range(src, dst, 0, image.audio_end)?;
    if output.is_empty() {
        return Ok(written);
    }
    let items_len = output
        .iter()
        .try_fold(0u64, |sum, item| {
            sum.checked_add(9 + item.key.len() as u64 + item.value.len() as u64)
        })
        .ok_or("The WavPack tag size overflows")?;
    let size = u32::try_from(items_len + 32).map_err(|_| "The WavPack tag is too large")?;
    let count = u32::try_from(output.len()).map_err(|_| "The WavPack tag has too many items")?;
    if let Some(mut header) = image.header {
        header[12..16].copy_from_slice(&size.to_le_bytes());
        header[16..20].copy_from_slice(&count.to_le_bytes());
        dst.write_all(&header)
            .map_err(|e| format!("Failed to write WavPack header: {e}"))?;
        written += 32;
    }
    for item in &output {
        check_cancelled()?;
        written += packed_write_item(dst, item)?;
    }
    let mut footer = image.footer.unwrap_or_else(|| {
        let mut bytes = [0u8; 32];
        bytes[..8].copy_from_slice(b"APETAGEX");
        bytes[8..12].copy_from_slice(&2000u32.to_le_bytes());
        bytes
    });
    footer[12..16].copy_from_slice(&size.to_le_bytes());
    footer[16..20].copy_from_slice(&count.to_le_bytes());
    dst.write_all(&footer)
        .map_err(|e| format!("Failed to write WavPack footer: {e}"))?;
    Ok(written + 32)
}
fn strip_packed_stream(src: &mut File, len: u64, dst: &mut File, budget: &IoBudget) -> R<u64> {
    let image = packed_image(src, len, budget)?;
    budget.copy_range(src, dst, 0, image.audio_end)
}
