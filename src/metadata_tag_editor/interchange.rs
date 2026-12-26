fn xml_char(ch: char) -> bool {
    matches!(ch as u32, 0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
}

fn xml_escape(value: &str) -> R<String> {
    let mut out = String::new();
    let capacity = value
        .len()
        .checked_mul(6)
        .ok_or("Sidecar XML is too large")?;
    out.try_reserve(capacity)
        .map_err(|_| "Sidecar XML exceeds available memory")?;
    for (index, ch) in value.chars().enumerate() {
        if index % 4096 == 0 {
            check_cancelled()?;
        }
        if !xml_char(ch) {
            return Err("The sidecar contains a character forbidden by XML".into());
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    Ok(out)
}

fn xml_decode(value: &str) -> R<String> {
    let mut out = String::new();
    out.try_reserve(value.len())
        .map_err(|_| "Sidecar XML exceeds available memory")?;
    let mut rest = value;
    while let Some(at) = rest.find('&') {
        check_cancelled()?;
        let prefix = &rest[..at];
        if !prefix.chars().all(xml_char) {
            return Err("Invalid XML character".into());
        }
        out.push_str(prefix);
        let after = &rest[at + 1..];
        let end = after.find(';').ok_or("Unterminated XML entity")?;
        let entity = &after[..end];
        let decoded = match entity {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let (radix, digits) = if let Some(hex) = entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X"))
                    .or_else(|| entity.strip_prefix('x'))
                {
                    (16, hex)
                } else if let Some(decimal) = entity.strip_prefix('#') {
                    (10, decimal)
                } else {
                    return Err(format!("Unknown XML entity &{entity};"));
                };
                if digits.is_empty() {
                    return Err("Empty numeric XML entity".into());
                }
                let number =
                    u32::from_str_radix(digits, radix).map_err(|_| "Invalid numeric XML entity")?;
                char::from_u32(number)
                    .filter(|ch| xml_char(*ch))
                    .ok_or("Invalid XML codepoint")?
            }
        };
        out.push(decoded);
        rest = &after[end + 1..];
    }
    if !rest.chars().all(xml_char) {
        return Err("Invalid XML character".into());
    }
    out.push_str(rest);
    Ok(out)
}

fn nfo_profile(tags: &TagMap, container: Container) -> &'static str {
    if tags.contains_key("episode") || tags.contains_key("season") || tags.contains_key("show") {
        "episodedetails"
    } else if matches!(
        container,
        Container::Wav
            | Container::Flac
            | Container::Mp3
            | Container::M4a
            | Container::Aiff
            | Container::Opus
            | Container::Packed
    ) {
        "album"
    } else {
        "movie"
    }
}

fn nfo_field<'a>(root: &str, key: &'a str) -> &'a str {
    match (root, key) {
        ("movie", "date") => "year",
        ("movie", "comment") => "plot",
        ("movie", "artist") => "director",
        ("movie", "subtitle") => "tagline",
        ("movie", "publisher") => "studio",
        ("movie", "synopsis") => "outline",
        ("episodedetails", "show") => "showtitle",
        ("episodedetails", "date") => "aired",
        ("episodedetails", "comment") => "plot",
        ("episodedetails", "subtitle") => "tagline",
        ("episodedetails", "publisher") => "studio",
        ("episodedetails", "synopsis") => "outline",
        ("album", "date") => "year",
        ("album", "comment") => "review",
        ("album", "publisher") => "label",
        (_, "album_artist") => "albumartist",
        (_, "sort_title") => "sorttitle",
        (_, "sort_artist") => "sortartist",
        (_, "sort_album") => "sortalbum",
        _ => key,
    }
}

fn nfo_key(root: &str, field: &str) -> Option<&'static str> {
    match (root, field) {
        ("movie", "year") | ("album", "year") | ("episodedetails", "aired") => Some("date"),
        ("movie", "plot") | ("episodedetails", "plot") | ("album", "review") => Some("comment"),
        ("movie", "director") => Some("artist"),
        ("episodedetails", "showtitle") => Some("show"),
        ("movie", "tagline") | ("episodedetails", "tagline") => Some("subtitle"),
        ("movie", "studio") | ("episodedetails", "studio") | ("album", "label") => {
            Some("publisher")
        }
        ("movie", "outline") | ("episodedetails", "outline") => Some("synopsis"),
        (_, "albumartist") => Some("album_artist"),
        (_, "sorttitle") => Some("sort_title"),
        (_, "sortartist") => Some("sort_artist"),
        (_, "sortalbum") => Some("sort_album"),
        _ => TAGS.iter().copied().find(|key| *key == field),
    }
}

fn export_nfo(tags: &TagMap, container: Container) -> R<String> {
    let root = nfo_profile(tags, container);
    let mut out = String::new();
    out.try_reserve(64)
        .map_err(|_| "Sidecar XML exceeds available memory")?;
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<");
    out.push_str(root);
    out.push_str(">\n");
    for (key, value) in tags {
        check_cancelled()?;
        if !TAGS.contains(&key.as_str()) {
            return Err(format!("Unknown sidecar tag {key:?}"));
        }
        let field = nfo_field(root, key);
        let value = xml_escape(value)?;
        let extra = field
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(value.len()))
            .and_then(|n| n.checked_add(10))
            .ok_or("Sidecar XML is too large")?;
        out.try_reserve(extra)
            .map_err(|_| "Sidecar XML exceeds available memory")?;
        out.push_str("  <");
        out.push_str(field);
        out.push('>');
        out.push_str(&value);
        out.push_str("</");
        out.push_str(field);
        out.push_str(">\n");
    }
    out.try_reserve(root.len() + 4)
        .map_err(|_| "Sidecar XML exceeds available memory")?;
    out.push_str("</");
    out.push_str(root);
    out.push_str(">\n");
    Ok(out)
}

fn xml_space(rest: &mut &str) -> R<()> {
    loop {
        *rest = rest.trim_start_matches(char::is_whitespace);
        if let Some(after) = rest.strip_prefix("<!--") {
            let end = after.find("-->").ok_or("Unterminated XML comment")?;
            if after[..end].contains("--") {
                return Err("Invalid XML comment".into());
            }
            *rest = &after[end + 3..];
        } else {
            return Ok(());
        }
    }
}

fn import_nfo(text: &str) -> R<TagMap> {
    let mut rest = text.strip_prefix('\u{feff}').unwrap_or(text);
    xml_space(&mut rest)?;
    if let Some(after) = rest.strip_prefix("<?xml") {
        let end = after.find("?>").ok_or("Unterminated XML declaration")?;
        rest = &after[end + 2..];
    }
    xml_space(&mut rest)?;
    let end = rest.find('>').ok_or("Missing sidecar root")?;
    let root = rest
        .strip_prefix('<')
        .and_then(|s| s.get(..end - 1))
        .ok_or("Invalid sidecar root")?;
    if !matches!(root, "movie" | "episodedetails" | "album" | "metadata") {
        return Err("The sidecar is not a recognized metadata sidecar".into());
    }
    rest = &rest[end + 1..];
    let mut tags = TagMap::new();
    loop {
        check_cancelled()?;
        xml_space(&mut rest)?;
        let root_close = format!("</{root}>");
        if let Some(after) = rest.strip_prefix(&root_close) {
            rest = after;
            break;
        }
        if !rest.starts_with('<') {
            return Err("The sidecar carries stray text between its elements".into());
        }
        let head_end = rest.find('>').ok_or("Unterminated sidecar element")?;
        let field = rest
            .strip_prefix('<')
            .and_then(|s| s.get(..head_end - 1))
            .ok_or("Invalid sidecar element")?;
        if field.is_empty()
            || !field
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err("Invalid sidecar element".into());
        }
        let key = nfo_key(root, field).ok_or_else(|| format!("Unknown sidecar tag {field:?}"))?;
        rest = &rest[head_end + 1..];
        let close = format!("</{field}>");
        let value_end = rest.find('<').ok_or("Unterminated sidecar value")?;
        if !rest[value_end..].starts_with(&close) {
            return Err("Nested or mismatched sidecar element".into());
        }
        let value = xml_decode(&rest[..value_end])?.trim().to_owned();
        rest = &rest[value_end + close.len()..];
        if !value.is_empty() {
            if let Some(prior) = tags.get(key) {
                if prior != &value {
                    return Err(format!(
                        "Repeated sidecar field {field:?} has distinct values"
                    ));
                }
            } else {
                tags.insert(key.to_owned(), value);
            }
        }
    }
    xml_space(&mut rest)?;
    if !rest.is_empty() {
        return Err("Trailing material after sidecar root".into());
    }
    Ok(tags)
}
