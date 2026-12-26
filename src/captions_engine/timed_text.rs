//! Timed text interchange.
use super::{Cue, R};

const TT: &str = "http://www.w3.org/ns/ttml";
const PARAM: &str = "http://www.w3.org/ns/ttml#parameter";
const XML: &str = "http://www.w3.org/XML/1998/namespace";

fn xml_char(n: u32) -> Option<char> {
    if n == 9
        || n == 10
        || n == 13
        || (0x20..=0xD7FF).contains(&n)
        || (0xE000..=0xFFFD).contains(&n)
        || (0x10000..=0x10FFFF).contains(&n)
    {
        char::from_u32(n)
    } else {
        None
    }
}

fn decode(value: &str) -> R<String> {
    let mut out = String::new();
    let mut rest = value;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let tail = &rest[pos + 1..];
        let end = tail.find(';').ok_or("unterminated XML entity")?;
        let entity = &tail[..end];
        let decoded = match entity {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                let n = u32::from_str_radix(&entity[2..], 16).map_err(|_| "invalid XML entity")?;
                xml_char(n).ok_or("invalid XML character")?
            }
            _ if entity.starts_with('#') => {
                let n = entity[1..]
                    .parse::<u32>()
                    .map_err(|_| "invalid XML entity")?;
                xml_char(n).ok_or("invalid XML character")?
            }
            _ => return Err(format!("unknown XML entity: {entity}")),
        };
        out.push(decoded);
        rest = &tail[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn escape(value: &str) -> String {
    let mut out = String::new();
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            ch if xml_char(ch as u32).is_some() => out.push(ch),
            _ => out.push('\u{fffd}'),
        }
    }
    out
}

fn name_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b':' | b'_' | b'-' | b'.')
}

fn parse_tag(raw: &str) -> R<(String, Vec<(String, String)>)> {
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    while i < bytes.len() && name_char(bytes[i]) {
        i += 1;
    }
    if start == i {
        return Err("missing XML element name".into());
    }
    let name = raw[start..i].to_string();
    let mut attrs = Vec::new();
    while i < bytes.len() {
        if !bytes[i].is_ascii_whitespace() {
            return Err("invalid XML attribute separator".into());
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i == bytes.len() {
            break;
        }
        let start = i;
        while i < bytes.len() && name_char(bytes[i]) {
            i += 1;
        }
        if start == i {
            return Err("invalid XML attribute".into());
        }
        let key = &raw[start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) != Some(&b'=') {
            return Err("XML attribute missing equals".into());
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let quote = *bytes.get(i).ok_or("XML attribute missing value")?;
        if quote != b'\'' && quote != b'"' {
            return Err("XML attribute must be quoted".into());
        }
        i += 1;
        let start = i;
        while i < bytes.len() && bytes[i] != quote {
            i += 1;
        }
        if i == bytes.len() {
            return Err("unterminated XML attribute".into());
        }
        let value = decode(&raw[start..i])?;
        i += 1;
        if attrs.iter().any(|(k, _)| k == key) {
            return Err("duplicate XML attribute".into());
        }
        attrs.push((key.to_string(), value));
    }
    Ok((name, attrs))
}

fn resolve<'a>(
    name: &'a str,
    ns: &'a [(String, String)],
    attribute: bool,
) -> R<(&'a str, &'a str)> {
    let (prefix, local) = name.split_once(':').unwrap_or(("", name));
    let uri = if prefix == "xml" {
        XML
    } else if prefix.is_empty() && attribute {
        ""
    } else if prefix.is_empty() && ns.iter().all(|(p, _)| !p.is_empty()) {
        ""
    } else {
        ns.iter()
            .rev()
            .find(|(p, _)| p == prefix)
            .map(|(_, u)| u.as_str())
            .ok_or("undeclared XML namespace")?
    };
    Ok((uri, local))
}

#[derive(Clone, Copy)]
struct Clock {
    frame: f64,
    subframe: f64,
    tick: f64,
}

fn decimal_millis(value: &str, scale: u128) -> R<u64> {
    let (whole, fraction) = value.split_once('.').unwrap_or((value, ""));
    if whole.is_empty()
        || !whole.bytes().all(|b| b.is_ascii_digit())
        || (value.contains('.') && fraction.is_empty())
        || !fraction.bytes().all(|b| b.is_ascii_digit())
    {
        return Err("invalid TTML offset".into());
    }
    let whole: u128 = whole.parse().map_err(|_| "TTML time overflow")?;
    let divisor = 10u128
        .checked_pow(
            fraction
                .len()
                .try_into()
                .map_err(|_| "TTML time overflow")?,
        )
        .ok_or("TTML time overflow")?;
    let fractional: u128 = if fraction.is_empty() {
        0
    } else {
        fraction.parse().map_err(|_| "TTML time overflow")?
    };
    let numerator = whole
        .checked_mul(divisor)
        .and_then(|n| n.checked_add(fractional))
        .and_then(|n| n.checked_mul(scale))
        .and_then(|n| n.checked_add(divisor / 2))
        .ok_or("TTML time overflow")?;
    u64::try_from(numerator / divisor).map_err(|_| "TTML time overflow".into())
}

fn time(value: &str, clock: Clock) -> R<u64> {
    let value = value.trim();
    for (suffix, scale) in [("ms", 1), ("h", 3_600_000), ("m", 60_000), ("s", 1000)] {
        if let Some(number) = value.strip_suffix(suffix) {
            return decimal_millis(number, scale);
        }
    }
    let amount = if let Some(number) = value.strip_suffix('f') {
        number
            .parse::<f64>()
            .map_err(|_| "invalid TTML frame offset")?
            * (1000.0 / clock.frame)
    } else if let Some(number) = value.strip_suffix('t') {
        number
            .parse::<f64>()
            .map_err(|_| "invalid TTML tick offset")?
            * (1000.0 / clock.tick)
    } else {
        let parts: Vec<&str> = value.split(':').collect();
        if parts.len() < 3 || parts.len() > 4 {
            return Err("invalid TTML clock".into());
        }
        let h = parts[0].parse::<u64>().map_err(|_| "invalid TTML hour")?;
        let m = parts[1].parse::<u64>().map_err(|_| "invalid TTML minute")?;
        let sec = parts[2].parse::<f64>().map_err(|_| "invalid TTML second")?;
        if m >= 60 || !sec.is_finite() || !(0.0..60.0).contains(&sec) {
            return Err("invalid TTML clock".into());
        }
        let frames = if parts.len() == 4 {
            let (f, sub) = parts[3].split_once('.').unwrap_or((parts[3], "0"));
            let f = f.parse::<f64>().map_err(|_| "invalid TTML frame")?;
            let sub = sub.parse::<f64>().map_err(|_| "invalid TTML subframe")?;
            if f >= clock.frame.ceil() || sub >= clock.subframe {
                return Err("invalid TTML frame".into());
            }
            (f + sub / clock.subframe) / clock.frame
        } else {
            0.0
        };
        let base = (h as u128)
            .checked_mul(3_600_000)
            .and_then(|n| n.checked_add(m as u128 * 60_000))
            .ok_or("TTML time overflow")?;
        let remainder = ((sec + frames) * 1000.0).round();
        if !remainder.is_finite() || remainder < 0.0 {
            return Err("invalid TTML clock".into());
        }
        return u64::try_from(
            base.checked_add(remainder as u128)
                .ok_or("TTML time overflow")?,
        )
        .map_err(|_| "TTML time overflow".into());
    };
    if !amount.is_finite() || amount < 0.0 || amount.round() >= (u64::MAX as u128 + 1) as f64 {
        return Err("invalid TTML time".into());
    }
    Ok(amount.round() as u64)
}

fn timing(
    attrs: &[(String, String)],
    ns: &[(String, String)],
    parent_begin: u64,
    parent_end: Option<u64>,
    clock: Clock,
) -> R<(u64, Option<u64>)> {
    let mut begin = None;
    let mut end = None;
    let mut dur = None;
    for (key, value) in attrs {
        if key == "xmlns" || key.starts_with("xmlns:") {
            continue;
        }
        let (uri, local) = resolve(key, ns, true)?;
        if !uri.is_empty() {
            continue;
        }
        match local {
            "begin" => begin = Some(time(value, clock)?),
            "end" => end = Some(time(value, clock)?),
            "dur" => dur = Some(time(value, clock)?),
            _ => {}
        }
    }
    let start = parent_begin
        .checked_add(begin.unwrap_or(0))
        .ok_or("TTML begin overflow")?;
    let explicit = end
        .map(|t| parent_begin.checked_add(t).ok_or("TTML end overflow"))
        .transpose()?;
    let duration = dur
        .map(|t| start.checked_add(t).ok_or("TTML duration overflow"))
        .transpose()?;
    let finish = [explicit, duration, parent_end].into_iter().flatten().min();
    if finish.is_some_and(|e| e < start) {
        return Err("TTML end precedes begin".into());
    }
    Ok((start, finish))
}

struct Element {
    name: String,
    ns: Vec<(String, String)>,
    begin: u64,
    end: Option<u64>,
    paragraph: Option<Cue>,
    is_p: bool,
}

fn close(stack: &mut Vec<Element>, cues: &mut Vec<Cue>) -> R<()> {
    let element = stack.pop().ok_or("unexpected TTML closing tag")?;
    if let Some(mut cue) = element.paragraph {
        cue.end_ms = element.end.ok_or("TTML paragraph missing end or dur")?;
        cues.push(cue);
    }
    Ok(())
}

/// Parse timed paragraphs with XML namespaces, inherited timing, and inline text.
pub fn parse_ttml(input: &str) -> R<Vec<Cue>> {
    let mut clock = Clock {
        frame: 30.0,
        subframe: 1.0,
        tick: 1.0,
    };
    let mut stack: Vec<Element> = Vec::new();
    let mut cues = Vec::new();
    let mut i = 0;
    let mut root_seen = false;
    while i < input.len() {
        let next = input[i..].find('<').map(|n| i + n).unwrap_or(input.len());
        if next > i {
            let text = decode(&input[i..next])?;
            if let Some(p) = stack.iter_mut().rev().find_map(|e| e.paragraph.as_mut()) {
                p.text.push_str(&text);
            } else if stack.is_empty() && !text.trim().is_empty() {
                return Err("text outside TTML root".into());
            }
            i = next;
            if i == input.len() {
                break;
            }
        }
        if input[i..].starts_with("<!--") {
            let end = input[i + 4..]
                .find("-->")
                .ok_or("unterminated XML comment")?;
            i += 4 + end + 3;
            continue;
        }
        if input[i..].starts_with("<![CDATA[") {
            let end = input[i + 9..].find("]]>").ok_or("unterminated XML CDATA")?;
            let content = &input[i + 9..i + 9 + end];
            if let Some(p) = stack.iter_mut().rev().find_map(|e| e.paragraph.as_mut()) {
                p.text.push_str(content);
            }
            i += 9 + end + 3;
            continue;
        }
        if input[i..].starts_with("<?") {
            let end = input[i + 2..]
                .find("?>")
                .ok_or("unterminated XML instruction")?;
            i += 2 + end + 2;
            continue;
        }
        if input[i..].starts_with("<!") {
            return Err("XML declarations are unsupported".into());
        }
        let mut j = i + 1;
        let mut quote = None;
        while j < input.len() {
            let ch = input.as_bytes()[j];
            if Some(ch) == quote {
                quote = None;
            } else if quote.is_none() && (ch == b'\'' || ch == b'"') {
                quote = Some(ch);
            } else if quote.is_none() && ch == b'>' {
                break;
            }
            j += 1;
        }
        if j == input.len() {
            return Err("unterminated XML tag".into());
        }
        let mut raw = input[i + 1..j].trim();
        i = j + 1;
        if let Some(name) = raw.strip_prefix('/') {
            if stack.last().is_none_or(|e| e.name != name.trim()) {
                return Err("mismatched XML closing tag".into());
            }
            close(&mut stack, &mut cues)?;
            continue;
        }
        let empty = raw.ends_with('/');
        if empty {
            raw = raw[..raw.len() - 1].trim_end();
        }
        let (name, attrs) = parse_tag(raw)?;
        let mut ns = stack.last().map(|e| e.ns.clone()).unwrap_or_default();
        for (k, v) in &attrs {
            if k == "xmlns" {
                ns.push((String::new(), v.clone()));
            } else if let Some(prefix) = k.strip_prefix("xmlns:") {
                ns.push((prefix.to_string(), v.clone()));
            }
        }
        let (uri, local) = resolve(&name, &ns, false)?;
        if stack.is_empty() {
            if root_seen || local != "tt" || (!uri.is_empty() && uri != TT) {
                return Err("missing TTML root".into());
            }
            root_seen = true;
            let mut multiplier = 1.0;
            let mut frame_specified = false;
            let mut tick_specified = false;
            for (key, value) in &attrs {
                if key == "xmlns" || key.starts_with("xmlns:") {
                    continue;
                }
                let (a_uri, a_local) = resolve(key, &ns, true)?;
                if a_uri != PARAM && !(a_uri.is_empty() && key.starts_with("ttp:")) && a_uri != "" {
                    continue;
                }
                match a_local {
                    "frameRate" => {
                        clock.frame = value.parse().map_err(|_| "invalid frame rate")?;
                        frame_specified = true;
                    }
                    "subFrameRate" => {
                        clock.subframe = value.parse().map_err(|_| "invalid subframe rate")?
                    }
                    "tickRate" => {
                        clock.tick = value.parse().map_err(|_| "invalid tick rate")?;
                        tick_specified = true;
                    }
                    "frameRateMultiplier" => {
                        let mut parts = value.split_whitespace();
                        let a: f64 = parts
                            .next()
                            .ok_or("invalid frame multiplier")?
                            .parse()
                            .map_err(|_| "invalid frame multiplier")?;
                        let b: f64 = parts
                            .next()
                            .ok_or("invalid frame multiplier")?
                            .parse()
                            .map_err(|_| "invalid frame multiplier")?;
                        if parts.next().is_some() || b == 0.0 {
                            return Err("invalid frame multiplier".into());
                        }
                        multiplier = a / b;
                    }
                    _ => {}
                }
            }
            clock.frame *= multiplier;
            if !tick_specified && frame_specified {
                clock.tick = clock.frame * clock.subframe;
            }
            if ![clock.frame, clock.subframe, clock.tick]
                .iter()
                .all(|n| n.is_finite() && *n > 0.0)
            {
                return Err("invalid TTML timing parameters".into());
            }
        }
        let parent_begin = stack.last().map(|e| e.begin).unwrap_or(0);
        let parent_end = stack.last().and_then(|e| e.end);
        let (begin, end) = timing(&attrs, &ns, parent_begin, parent_end, clock)?;
        let is_tt = uri == TT || uri.is_empty();
        let is_p = is_tt && local == "p";
        if is_tt && local == "br" {
            if let Some(p) = stack.iter_mut().rev().find_map(|e| e.paragraph.as_mut()) {
                p.text.push('\n');
            }
        }
        let paragraph = if is_p {
            if stack.iter().any(|e| e.is_p) {
                return Err("nested TTML paragraph".into());
            }
            let mut cue = Cue::new(begin, 0, "");
            cue.identifier = attrs.iter().find_map(|(k, v)| {
                resolve(k, &ns, true)
                    .ok()
                    .filter(|(u, l)| *u == XML && *l == "id")
                    .map(|_| v.clone())
            });
            Some(cue)
        } else {
            None
        };
        stack.push(Element {
            name,
            ns,
            begin,
            end,
            paragraph,
            is_p,
        });
        if empty {
            close(&mut stack, &mut cues)?;
        }
    }
    if !root_seen || !stack.is_empty() {
        return Err("incomplete TTML document".into());
    }
    Ok(cues)
}

/// Write text cues as TTML with valid, unique XML identifiers.
pub fn write_ttml(cues: &[Cue]) -> String {
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<tt xmlns=\"http://www.w3.org/ns/ttml\"><body><div>\n");
    let mut used = std::collections::HashSet::new();
    for (index, cue) in cues.iter().enumerate() {
        let mut id = cue
            .identifier
            .as_deref()
            .filter(|s| valid_id(s) && !used.contains(*s))
            .map(str::to_string)
            .unwrap_or_else(|| format!("cue{}", index + 1));
        if used.contains(&id) {
            let mut n = 1;
            while used.contains(&format!("cue{}_{n}", index + 1)) {
                n += 1;
            }
            id = format!("cue{}_{n}", index + 1);
        }
        used.insert(id.clone());
        out.push_str(&format!(
            "<p xml:id=\"{}\" begin=\"{}\" end=\"{}\">",
            escape(&id),
            super::format_vtt_time(cue.start_ms),
            super::format_vtt_time(cue.end_ms)
        ));
        out.push_str(&escape(&cue.plain_text()).replace('\n', "<br/>"));
        out.push_str("</p>\n");
    }
    out.push_str("</div></body></tt>\n");
    out
}

fn valid_id(value: &str) -> bool {
    let mut chars = value.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.'))
}
