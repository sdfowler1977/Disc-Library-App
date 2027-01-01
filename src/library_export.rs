//! Media library NFO, cover art and media server export.
//!
//! A pure-Rust XML NFO reader and writer for movie, episode and disc metadata,
//! embedded cover-art extraction and embedding for MP4, Matroska and FLAC,
//! configurable folder and file naming templates, and a dry-run, collision-safe
//! export for Kodi, Jellyfin and Plex libraries. Every parameter is supplied by
//! the caller or the settings registry; nothing is pinned to a built-in limit.
//! No third-party engine, no subprocess and no unsafe code.

use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

pub type R<T> = Result<T, String>;

/// Actions the operation accepts.
pub const ACTIONS: [&str; 5] = ["scan", "read", "export", "extract_art", "embed_art"];
/// Media server layouts the export can target.
pub const TARGETS: [&str; 3] = ["kodi", "jellyfin", "plex"];
/// What to do when an export path already holds a file.
pub const COLLISIONS: [&str; 4] = ["rename", "skip", "overwrite", "fail"];
/// Media kinds the library scan classifies.
pub const KINDS: [&str; 3] = ["movie", "episode", "disc"];

const VIDEO_EXTENSIONS: &[&str] = &[
    "mkv", "mp4", "mov", "m4v", "avi", "webm", "ts", "m2ts", "mts", "wmv", "flv", "mpg", "mpeg",
];
const DISC_EXTENSIONS: &[&str] = &["iso", "img", "mdf", "udf", "disc"];
const DISC_STRUCTURE_DIRS: &[&str] = &["BDMV", "VIDEO_TS", "SDVD", "HVDVD_TS"];
const NFO_EXTENSION: &str = "nfo";

const SCAN_FIELDS: &[&str] = &["action", "root", "source", "kinds", "workers"];
const READ_FIELDS: &[&str] = &["action", "root", "source", "workers"];
const EXTRACT_FIELDS: &[&str] = &["action", "root", "source", "output", "workers", "collision"];
const EMBED_FIELDS: &[&str] = &["action", "source", "art", "output"];
const EXPORT_FIELDS: &[&str] = &[
    "action",
    "root",
    "source",
    "output",
    "target",
    "kinds",
    "dry_run",
    "collision",
    "workers",
    "embed",
    "xml_indent",
    "title",
    "year",
    "plot",
    "genre",
    "studio",
    "director",
    "actors",
    "rating",
    "showtitle",
    "season",
    "episode",
    "movie_folder_template",
    "show_folder_template",
    "season_folder_template",
    "movie_nfo_template",
    "show_nfo_template",
    "episode_nfo_template",
    "poster_name",
    "fanart_name",
    "banner_name",
];

/// Quality, codec and release tokens stripped from a derived title so the
/// exported NFO carries playback metadata only.
const TITLE_NOISE_TOKENS: &[&str] = &[
    "1080p",
    "2160p",
    "1440p",
    "720p",
    "576p",
    "480p",
    "360p",
    "x264",
    "x265",
    "h264",
    "h265",
    "hevc",
    "avc",
    "mvc",
    "vp9",
    "av1",
    "webrip",
    "web-dl",
    "webdl",
    "web",
    "bluray",
    "blu-ray",
    "brrip",
    "dvdrip",
    "remux",
    "hdrip",
    "hd-rip",
    "dvdr",
    "hdtv",
    "satrip",
    "r5",
    "tc",
    "ws",
    "dvdscr",
    "bdscr",
    "pros",
    "line",
    "aac2",
    "aac",
    "ac3",
    "eac3",
    "dts",
    "dts-hd",
    "truehd",
    "atmos",
    "flac",
    "opus",
    "ogg",
    "mp3",
    "pcm",
    "5.1",
    "7.1",
    "2.0",
    "xvid",
    "divx",
    "hdr",
    "hdr10",
    "hdr10plus",
    "dv",
    "dolby",
    "vision",
    "multi",
    "dual",
    "audio",
    "proper",
    "repack",
    "extended",
    "ultimate",
    "cut",
    "internal",
    "german",
    "english",
    "readnfo",
    "unrated",
];

// ---------------------------------------------------------------------------
// Request validation
// ---------------------------------------------------------------------------

/// The fields one action accepts. The operations panel filters its declared
/// field list through this so a panel payload always validates.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "scan" => Ok(SCAN_FIELDS),
        "read" => Ok(READ_FIELDS),
        "export" => Ok(EXPORT_FIELDS),
        "extract_art" => Ok(EXTRACT_FIELDS),
        "embed_art" => Ok(EMBED_FIELDS),
        other => Err(format!("Unknown library export action {other:?}")),
    }
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "text",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn text(fields: &Map<String, Value>, key: &str) -> R<Option<String>> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(other) => Err(format!(
            "The library export {key:?} field must be text, got {}",
            type_name(other)
        )),
    }
}

fn boolean(fields: &Map<String, Value>, key: &str) -> R<Option<bool>> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(other) => Err(format!(
            "The library export {key:?} field must be a boolean, got {}",
            type_name(other)
        )),
    }
}

fn integer(fields: &Map<String, Value>, key: &str) -> R<Option<i64>> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_i64()
            .map(Some)
            .ok_or_else(|| format!("The library export {key:?} field must be a whole number")),
        Some(other) => Err(format!(
            "The library export {key:?} field must be a whole number, got {}",
            type_name(other)
        )),
    }
}

fn number(fields: &Map<String, Value>, key: &str) -> R<Option<f64>> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(value)) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("The library export {key:?} field must be a number")),
        Some(other) => Err(format!(
            "The library export {key:?} field must be a number, got {}",
            type_name(other)
        )),
    }
}

fn choice(fields: &Map<String, Value>, key: &str, allowed: &[&str], fallback: &str) -> R<String> {
    let value = text(fields, key)?.unwrap_or_else(|| fallback.to_string());
    if allowed.contains(&value.as_str()) {
        Ok(value)
    } else {
        Err(format!(
            "The library export {key:?} must be one of {}",
            allowed.join(", ")
        ))
    }
}

fn kinds(fields: &Map<String, Value>) -> R<Vec<String>> {
    // The served schema admits a kind list as an array or as one
    // comma-separated string; both shapes carry the same meaning.
    let supplied = match fields.get("kinds") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.clone()),
        Some(Value::Array(values)) => {
            let mut parts = Vec::with_capacity(values.len());
            for value in values {
                match value.as_str() {
                    Some(part) => parts.push(part.to_string()),
                    None => {
                        return Err(format!(
                            "The library export kinds must be listed from {}, got {}",
                            KINDS.join(", "),
                            type_name(value)
                        ))
                    }
                }
            }
            Some(parts.join(","))
        }
        Some(other) => {
            return Err(format!(
                "The library export kinds must be listed from {}, got {}",
                KINDS.join(", "),
                type_name(other)
            ))
        }
    };
    let Some(supplied) = supplied else {
        return Ok(KINDS.iter().map(|kind| (*kind).to_string()).collect());
    };
    let mut selected = Vec::new();
    for part in supplied.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if !KINDS.contains(&part) {
            return Err(format!(
                "The library export kinds must be listed from {}, got {part:?}",
                KINDS.join(", ")
            ));
        }
        if !selected.iter().any(|existing: &String| existing == part) {
            selected.push(part.to_string());
        }
    }
    if selected.is_empty() {
        return Err("The library export kinds listed no media kind".into());
    }
    Ok(selected)
}

/// Validates a caller-named request object strictly before defaults merge.
pub fn validate_request_fields(fields: &Map<String, Value>) -> R<()> {
    let action = match fields.get("action") {
        None | Some(Value::Null) => "scan",
        Some(Value::String(value)) => value.as_str(),
        Some(other) => {
            return Err(format!(
                "The library export action must be text, got {}",
                type_name(other)
            ))
        }
    };
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "Unknown library export action {action:?}; expected one of {}",
            ACTIONS.join(", ")
        ));
    }
    let allowed = allowed_fields_for_action(action)?;
    for key in fields.keys() {
        if !allowed.iter().any(|name| name == key) {
            return Err(format!(
                "Unknown library export field {key:?} for action {action:?}"
            ));
        }
    }
    for (key, value) in fields {
        if value.is_null() {
            return Err(format!("The library export {key:?} field cannot be null"));
        }
        if let Some(raw) = value.as_str() {
            if !raw.chars().all(xml_character) {
                return Err(format!("The {key} field contains an invalid XML character"));
            }
            if matches!(key.as_str(), "root" | "source" | "output" | "art") && raw.trim().is_empty()
            {
                return Err(format!("Provide a nonempty {key} path"));
            }
        }
    }
    for key in ["root", "source", "output", "art"] {
        text(fields, key)?;
    }
    if integer(fields, "workers")?.is_some_and(|v| v < 0) {
        return Err("The worker count cannot be negative".into());
    }
    for key in ["year", "season", "episode"] {
        if integer(fields, key)?.is_some_and(|v| u32::try_from(v).is_err()) {
            return Err(format!("The {key} must be an unsigned 32-bit integer"));
        }
    }
    match action {
        "export" => {
            choice(fields, "target", &TARGETS, "kodi")?;
            choice(fields, "collision", &COLLISIONS, "rename")?;
            kinds(fields)?;
            boolean(fields, "dry_run")?;
            boolean(fields, "embed")?;
            boolean(fields, "xml_indent")?;
            integer(fields, "workers")?;
            integer(fields, "year")?;
            integer(fields, "season")?;
            integer(fields, "episode")?;
            number(fields, "rating")?;
            for key in [
                "title",
                "plot",
                "genre",
                "studio",
                "director",
                "actors",
                "showtitle",
                "movie_folder_template",
                "show_folder_template",
                "season_folder_template",
                "movie_nfo_template",
                "show_nfo_template",
                "episode_nfo_template",
                "poster_name",
                "fanart_name",
                "banner_name",
            ] {
                text(fields, key)?;
            }
        }
        "scan" => {
            kinds(fields)?;
            integer(fields, "workers")?;
            text(fields, "root")?;
            text(fields, "source")?;
        }
        "read" => {
            text(fields, "root")?;
            text(fields, "source")?;
        }
        "extract_art" => {
            choice(fields, "collision", &COLLISIONS, "rename")?;
            integer(fields, "workers")?;
            text(fields, "root")?;
            text(fields, "source")?;
            text(fields, "output")?;
        }
        "embed_art" => {
            text(fields, "source")?;
            text(fields, "art")?;
            text(fields, "output")?;
        }
        _ => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// XML tree, reader and writer
// ---------------------------------------------------------------------------

pub fn validate_defaults(fields: &Map<String, Value>) -> R<()> {
    for key in ["action", "source", "root", "art", "output"] {
        if fields.contains_key(key) {
            return Err(format!("Provide {key} with the operation"));
        }
    }
    let mut config = fields.clone();
    config.insert("action".into(), json!("export"));
    validate_request_fields(&config)
}

fn xml_character(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..='\u{10ffff}')
}

/// One XML element: a name, attributes, child elements and character data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XmlNode {
    pub name: String,
    pub attributes: Vec<(String, String)>,
    pub children: Vec<XmlNode>,
    pub text: String,
}

impl XmlNode {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            attributes: Vec::new(),
            children: Vec::new(),
            text: String::new(),
        }
    }

    fn attr(&mut self, key: &str, value: &str) -> &mut Self {
        self.attributes.push((key.to_string(), value.to_string()));
        self
    }

    fn child(&mut self, name: &str) -> &mut Self {
        self.children.push(XmlNode::new(name));
        self.children.last_mut().expect("a pushed child")
    }

    fn set_text(&mut self, value: &str) -> &mut Self {
        self.text = value.to_string();
        self
    }

    fn find(&self, name: &str) -> Option<&XmlNode> {
        self.children.iter().find(|child| child.name == name)
    }

    fn find_all(&self, name: &str) -> Vec<&XmlNode> {
        self.children
            .iter()
            .filter(|child| child.name == name)
            .collect()
    }

    fn text_of(&self, name: &str) -> Option<String> {
        self.find(name).map(|node| node.text.trim().to_string())
    }
}

fn escape_text(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
    out
}

fn escape_attribute(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            other => out.push(other),
        }
    }
    out
}

fn write_node(out: &mut String, node: &XmlNode, depth: usize, indent: bool) {
    let pad = if indent {
        "  ".repeat(depth)
    } else {
        String::new()
    };
    out.push_str(&pad);
    out.push('<');
    out.push_str(&node.name);
    for (key, value) in &node.attributes {
        out.push(' ');
        out.push_str(key);
        out.push_str("=\"");
        out.push_str(&escape_attribute(value));
        out.push('"');
    }
    if node.children.is_empty() && node.text.is_empty() {
        out.push_str("/>\n");
        return;
    }
    out.push('>');
    if !node.children.is_empty() {
        out.push('\n');
        for child in &node.children {
            write_node(out, child, depth + 1, indent);
        }
        out.push_str(&pad);
        out.push_str("</");
        out.push_str(&node.name);
        out.push('>');
        out.push('\n');
        return;
    }
    out.push_str(&escape_text(&node.text));
    out.push_str("</");
    out.push_str(&node.name);
    out.push('>');
    out.push('\n');
}

/// Serializes an element tree. The XML declaration is emitted unless the
/// caller asks for a bare fragment; indentation is configurable.
pub fn write_xml(node: &XmlNode, indent: bool, declaration: bool) -> String {
    let mut out = String::new();
    if declaration {
        out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    }
    write_node(&mut out, node, 0, indent);
    out
}

fn decode_entity(raw: &str) -> R<String> {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'&' {
            let start = index;
            while index < bytes.len() && bytes[index] != b'&' {
                index += 1;
            }
            out.push_str(&raw[start..index]);
            continue;
        }
        let end = raw[index..]
            .find(';')
            .ok_or_else(|| format!("Unterminated character reference in {raw:?}"))?
            + index;
        let body = &raw[index + 1..end];
        let decoded = if let Some(number) = body.strip_prefix('#') {
            let code = if let Some(hex) = number.strip_prefix(['x', 'X']) {
                u32::from_str_radix(hex, 16)
                    .map_err(|_| format!("Malformed numeric character reference &#x{number}"))?
            } else {
                number
                    .parse::<u32>()
                    .map_err(|_| format!("Malformed numeric character reference &#{number}"))?
            };
            char::from_u32(code)
                .filter(|c| xml_character(*c))
                .ok_or_else(|| {
                    format!("Numeric character reference &#{number} is not a character")
                })?
                .to_string()
        } else {
            match body {
                "amp" => "&".to_string(),
                "lt" => "<".to_string(),
                "gt" => ">".to_string(),
                "quot" => "\"".to_string(),
                "apos" => "'".to_string(),
                other => return Err(format!("Unknown character reference &{other};")),
            }
        };
        out.push_str(&decoded);
        index = end + 1;
    }
    Ok(out)
}

struct XmlReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> XmlReader<'a> {
    fn skip_whitespace(&mut self) {
        while self.pos < self.data.len()
            && matches!(self.data[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn read_name(&mut self) -> R<String> {
        let start = self.pos;
        if !self
            .data
            .get(start)
            .is_some_and(|b| b.is_ascii_alphabetic() || matches!(b, b'_' | b':') || *b >= 128)
        {
            return Err("Invalid XML name".into());
        }
        while self.pos < self.data.len() {
            let byte = self.data[self.pos];
            if byte.is_ascii_alphanumeric()
                || byte >= 128
                || matches!(byte, b'_' | b'-' | b'.' | b':')
            {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err("Expected an element name".into());
        }
        String::from_utf8(self.data[start..self.pos].to_vec())
            .map_err(|_| "An element name is not valid UTF-8".to_string())
    }

    fn read_quoted(&mut self) -> R<String> {
        if self.pos >= self.data.len() {
            return Err("Unterminated attribute value".into());
        }
        let quote = self.data[self.pos];
        if quote != b'"' && quote != b'\'' {
            return Err("An attribute value is not quoted".into());
        }
        self.pos += 1;
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != quote {
            if self.data[self.pos] == b'<' {
                return Err("Invalid XML attribute".into());
            }
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err("Unterminated attribute value".into());
        }
        let raw = String::from_utf8(self.data[start..self.pos].to_vec())
            .map_err(|_| "An attribute value is not valid UTF-8".to_string())?;
        self.pos += 1;
        decode_entity(&raw)
    }

    fn expect(&mut self, byte: u8) -> R<()> {
        if self.pos < self.data.len() && self.data[self.pos] == byte {
            self.pos += 1;
            Ok(())
        } else {
            Err("Malformed markup".into())
        }
    }

    fn skip_until(&mut self, terminator: &[u8]) -> R<()> {
        while self.pos + terminator.len() <= self.data.len() {
            if &self.data[self.pos..self.pos + terminator.len()] == terminator {
                self.pos += terminator.len();
                return Ok(());
            }
            self.pos += 1;
        }
        Err("Unterminated markup section".into())
    }

    fn parse_element(&mut self, depth: usize) -> R<XmlNode> {
        // The served JSON reader supports 128 nested arrays/objects. Each
        // element adds its object and a children array below the RPC wrapper.
        if depth * 2 + 8 >= 128 {
            return Err("NFO nesting exceeds the JSON transport depth".into());
        }
        self.expect(b'<')?;
        let name = self.read_name()?;
        let mut node = XmlNode::new(&name);
        loop {
            self.skip_whitespace();
            if self.pos >= self.data.len() {
                return Err(format!("The <{name}> element is not closed"));
            }
            if self.data[self.pos] == b'>' {
                self.pos += 1;
                break;
            }
            if self.data[self.pos] == b'/' {
                self.pos += 1;
                self.expect(b'>')?;
                return Ok(node);
            }
            let key = self.read_name()?;
            self.skip_whitespace();
            self.expect(b'=')?;
            self.skip_whitespace();
            let value = self.read_quoted()?;
            if node.attributes.iter().any(|(k, _)| k == &key) {
                return Err(format!("Duplicate attribute {key}"));
            }
            node.attributes.push((key, value));
        }
        let mut text = String::new();
        loop {
            if self.pos >= self.data.len() {
                return Err(format!("The <{name}> element is not closed"));
            }
            if self.data[self.pos] == b'<' {
                if self.data[self.pos + 1..].starts_with(b"/") {
                    self.pos += 2;
                    let closing = self.read_name()?;
                    if closing != name {
                        return Err(format!(
                            "The </{closing}> element does not close the <{name}> element"
                        ));
                    }
                    self.skip_whitespace();
                    self.expect(b'>')?;
                    // Character data was decoded as it was read and CDATA
                    // content was kept raw, so the accumulated text is final.
                    node.text = text;
                    return Ok(node);
                }
                if self.data[self.pos + 1..].starts_with(b"!--") {
                    self.pos += 4;
                    self.skip_until(b"-->")?;
                    continue;
                }
                if self.data[self.pos + 1..].starts_with(b"![CDATA[") {
                    // "<![CDATA[" is nine bytes; the content runs to the
                    // three-byte "]]>" terminator and is character data that
                    // must not be entity-decoded.
                    self.pos += 9;
                    let start = self.pos;
                    self.skip_until(b"]]>")?;
                    text.push_str(
                        &String::from_utf8(self.data[start..self.pos - 3].to_vec())
                            .map_err(|_| "A CDATA section is not valid UTF-8".to_string())?,
                    );
                    continue;
                }
                if self.data[self.pos..].starts_with(b"<?") {
                    self.pos += 2;
                    self.skip_until(b"?>")?;
                    continue;
                }
                let child = self.parse_element(depth + 1)?;
                node.children.push(child);
                continue;
            }
            let start = self.pos;
            while self.pos < self.data.len() && self.data[self.pos] != b'<' {
                self.pos += 1;
            }
            // Character data is entity-decoded as it is read so that a bare
            // ampersand inside an adjacent CDATA section survives untouched;
            // an entity reference can never span a tag, so per-run decoding is
            // equivalent to decoding the whole element text at once.
            let raw = String::from_utf8(self.data[start..self.pos].to_vec())
                .map_err(|_| "Character data is not valid UTF-8".to_string())?;
            text.push_str(&decode_entity(&raw)?);
        }
    }
}

/// Parses an XML document and returns its root element. Comments, processing
/// instructions, a document type declaration and a byte order mark are
/// accepted and discarded.
pub fn parse_xml(bytes: &[u8]) -> R<XmlNode> {
    if bytes.starts_with(&[0xff, 0xfe]) || bytes.starts_with(&[0xfe, 0xff]) {
        if bytes.len() % 2 != 0 {
            return Err("Truncated UTF-16 in XML".into());
        }
        let decode = if bytes[0] == 0xff {
            u16::from_le_bytes
        } else {
            u16::from_be_bytes
        };
        let units = bytes[2..]
            .chunks_exact(2)
            .map(|pair| decode([pair[0], pair[1]]));
        let text = char::decode_utf16(units)
            .collect::<Result<String, _>>()
            .map_err(|_| "Invalid UTF-16 in XML")?;
        return parse_xml(text.as_bytes());
    }
    if !std::str::from_utf8(bytes)
        .map_err(|_| "Invalid UTF-8 in XML")?
        .chars()
        .all(xml_character)
    {
        return Err("Invalid XML character".into());
    }
    let mut data = bytes;
    if data.starts_with(&[0xEF, 0xBB, 0xBF]) {
        data = &data[3..];
    }
    let mut reader = XmlReader { data, pos: 0 };
    let mut root: Option<XmlNode> = None;
    loop {
        reader.skip_whitespace();
        if reader.pos >= reader.data.len() {
            break;
        }
        if reader.data[reader.pos] != b'<' {
            return Err("Character data outside the document element".into());
        }
        if reader.pos + 1 < reader.data.len() && reader.data[reader.pos + 1] == b'?' {
            reader.pos += 2;
            reader.skip_until(b"?>")?;
            continue;
        }
        if reader.pos + 1 < reader.data.len() && reader.data[reader.pos + 1] == b'!' {
            reader.pos += 2;
            if reader.pos + 2 < reader.data.len()
                && reader.data[reader.pos] == b'-'
                && reader.data[reader.pos + 1] == b'-'
            {
                reader.pos += 2;
                reader.skip_until(b"-->")?;
            } else {
                reader.skip_until(b">")?;
            }
            continue;
        }
        let node = reader.parse_element(0)?;
        if root.is_some() {
            return Err(format!(
                "The document holds more than one element root at <{}>",
                node.name
            ));
        }
        root = Some(node);
    }
    root.ok_or_else(|| "The document holds no element".into())
}

// ---------------------------------------------------------------------------
// Container cover art: MP4, Matroska and FLAC
// ---------------------------------------------------------------------------

/// One embedded cover picture and where it was found.
#[derive(Clone, Debug)]
pub struct Cover {
    pub mime: String,
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl Cover {
    fn extension(&self) -> &'static str {
        match self.mime.as_str() {
            "image/png" => "png",
            "image/gif" => "gif",
            "image/bmp" => "bmp",
            "image/webp" => "webp",
            _ => "jpg",
        }
    }

    fn picture(bytes: Vec<u8>) -> R<Self> {
        let mime = image_mime(&bytes).ok_or("The file is not a picture")?;
        match mime {
            "image/png" => validate_png(&bytes)?,
            "image/jpeg" => {
                let mut markers = bytes.windows(2);
                if !markers.any(|w| w == [0xff, 0xda]) || !markers.any(|w| w == [0xff, 0xd9]) {
                    return Err("Missing JPEG scan or end marker".into());
                }
            }
            "image/gif" if !bytes[4..].contains(&0x3b) => return Err("Missing GIF trailer".into()),
            "image/bmp"
                if bytes.len() < 26
                    || u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize
                        >= bytes.len() =>
            {
                return Err("Missing bitmap pixels".into());
            }
            "image/webp"
                if u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize
                    > bytes.len() - 8 =>
            {
                return Err("Truncated picture container".into());
            }
            _ => {}
        }
        let cover = build_cover(mime.into(), bytes);
        if cover.width == 0 || cover.height == 0 {
            return Err("The cover is not a picture with valid dimensions".into());
        }
        Ok(cover)
    }

    fn summary(&self) -> Value {
        json!({
            "format": self.mime,
            "bytes": self.bytes.len(),
            "width": self.width,
            "height": self.height,
        })
    }
}

fn validate_png(bytes: &[u8]) -> R<()> {
    let mut at = 8;
    let mut pixels = false;
    while at < bytes.len() {
        let len = read_u32_be(bytes, at).ok_or("Missing PNG length")? as usize;
        let end = at + 8 + len;
        let chunk = bytes.get(at + 4..end).ok_or("Truncated PNG data")?;
        if read_u32_be(bytes, end) != Some(crate::snapshot_png::crc32(chunk)) {
            return Err("Invalid PNG checksum".into());
        }
        match &chunk[..4] {
            b"IHDR" if at == 8 && len == 13 => {}
            _ if at == 8 => return Err("Invalid PNG header".into()),
            b"IDAT" => pixels |= len > 0,
            b"IEND" if len == 0 && pixels => return Ok(()),
            _ => {}
        }
        at = end + 4;
    }
    Err("Missing PNG pixels or end marker".into())
}

fn image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("image/jpeg");
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some("image/png");
    }
    if bytes.starts_with(b"GIF8") {
        return Some("image/gif");
    }
    if bytes.starts_with(b"BM") {
        return Some("image/bmp");
    }
    if bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    None
}

fn read_u32_be(bytes: &[u8], at: usize) -> Option<u32> {
    bytes
        .get(at..at + 4)
        .map(|slice| u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Read the encoded dimensions without expanding the raster.
fn image_dimensions(bytes: &[u8]) -> (u32, u32) {
    if bytes.len() >= 13 && bytes.starts_with(b"GIF8") {
        return (
            u16::from_le_bytes([bytes[6], bytes[7]]) as u32,
            u16::from_le_bytes([bytes[8], bytes[9]]) as u32,
        );
    }
    if bytes.len() >= 26 && bytes.starts_with(b"BM") {
        return (
            u32::from_le_bytes(bytes[18..22].try_into().unwrap()),
            i32::from_le_bytes(bytes[22..26].try_into().unwrap()).unsigned_abs(),
        );
    }
    if bytes.len() >= 25 && bytes.starts_with(b"RIFF") {
        let le = |p| u16::from_le_bytes([bytes[p], bytes[p + 1]]) as u32;
        match &bytes[12..16] {
            b"VP8X" if bytes.len() >= 30 => {
                return (
                    1 + le(24) + ((bytes[26] as u32) << 16),
                    1 + le(27) + ((bytes[29] as u32) << 16),
                )
            }
            b"VP8 " if bytes.len() >= 30 => return (le(26) & 0x3fff, le(28) & 0x3fff),
            b"VP8L" => {
                return (
                    1 + (le(21) & 0x3fff),
                    1 + ((le(22) >> 6) | (((bytes[24] & 15) as u32) << 10)),
                )
            }
            _ => {}
        }
    }
    if bytes.len() > 24 && &bytes[1..4] == b"PNG" && &bytes[12..16] == b"IHDR" {
        if let (Some(width), Some(height)) = (read_u32_be(bytes, 16), read_u32_be(bytes, 20)) {
            return (width, height);
        }
    }
    if bytes.len() > 4 && &bytes[0..2] == &[0xFF, 0xD8] {
        let mut index = 2;
        while index + 9 < bytes.len() {
            if bytes[index] != 0xFF {
                index += 1;
                continue;
            }
            let marker = bytes[index + 1];
            if marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
                index += 2;
                continue;
            }
            let length = match bytes.get(index + 2..index + 4) {
                Some(slice) => u16::from_be_bytes([slice[0], slice[1]]) as usize,
                None => break,
            };
            let start_segment =
                matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF);
            if start_segment && length >= 8 && index + 2 + length <= bytes.len() {
                // A start-of-frame segment carries the sample precision and
                // then the picture height and width, two bytes each after the
                // segment length field.
                let height = u16::from_be_bytes([bytes[index + 5], bytes[index + 6]]) as u32;
                let width = u16::from_be_bytes([bytes[index + 7], bytes[index + 8]]) as u32;
                return (width, height);
            }
            index += 2 + length.max(2);
        }
    }
    (0, 0)
}

fn build_cover(mime: String, bytes: Vec<u8>) -> Cover {
    let (width, height) = image_dimensions(&bytes);
    Cover {
        mime,
        bytes,
        width,
        height,
    }
}

// -- MP4 --------------------------------------------------------------------

pub(crate) fn mp4_box_end(data: &[u8], start: usize) -> Option<usize> {
    let size = read_u32_be(data, start)? as usize;
    let header = if size == 1 {
        let mut large = [0u8; 8];
        large.copy_from_slice(data.get(start + 8..start + 16)?);
        usize::try_from(u64::from_be_bytes(large)).ok()?
    } else if size == 0 {
        data.len() - start
    } else {
        size
    };
    if header < (if size == 1 { 16 } else { 8 }) || start.checked_add(header)? > data.len() {
        return None;
    }
    Some(start + header)
}

pub(crate) fn mp4_body(data: &[u8], start: usize) -> usize {
    start
        + if read_u32_be(data, start) == Some(1) {
            16
        } else {
            8
        }
}

fn mp4_box_type(data: &[u8], start: usize) -> Option<[u8; 4]> {
    let mut kind = [0u8; 4];
    kind.copy_from_slice(data.get(start + 4..start + 8)?);
    Some(kind)
}

pub(crate) fn mp4_child<'a>(data: &'a [u8], kind: &[u8; 4]) -> R<Option<&'a [u8]>> {
    let mut cursor = 0;
    while cursor < data.len() {
        let end = mp4_box_end(data, cursor).ok_or("Truncated MP4 metadata box")?;
        if mp4_box_type(data, cursor) == Some(*kind) {
            let start = mp4_body(data, cursor) + if kind == b"meta" { 4 } else { 0 };
            return data
                .get(start..end)
                .map(Some)
                .ok_or_else(|| "Truncated MP4 metadata header".into());
        }
        cursor = end;
    }
    Ok(None)
}

/// A missing optional atom means no artwork. A broken atom is a read error.
pub fn mp4_cover(data: &[u8]) -> R<Option<Cover>> {
    let Some(movie) = mp4_child(data, b"moov")? else {
        return Ok(None);
    };
    let user_data = mp4_child(movie, b"udta")?;
    for parent in user_data.into_iter().chain([movie]) {
        let Some(meta) = mp4_child(parent, b"meta")? else {
            continue;
        };
        let Some(list) = mp4_child(meta, b"ilst")? else {
            continue;
        };
        let Some(cover) = mp4_child(list, b"covr")? else {
            continue;
        };
        let payload = mp4_child(cover, b"data")?.ok_or("Missing MP4 picture data")?;
        let bytes = payload.get(8..).ok_or("Truncated MP4 cover")?;
        return Cover::picture(bytes.to_vec()).map(Some);
    }
    Ok(None)
}

fn iso_box(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if let Ok(size) = u32::try_from(body.len() + 8) {
        out.reserve(body.len() + 8);
        out.extend_from_slice(&size.to_be_bytes());
        out.extend_from_slice(kind);
    } else {
        out.reserve(body.len() + 16);
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(&(body.len() as u64 + 16).to_be_bytes());
    }
    out.extend_from_slice(body);
    out
}

fn iso_full_box(kind: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(body.len() + 4);
    payload.push(version);
    payload.extend_from_slice(&flags.to_be_bytes()[1..]);
    payload.extend_from_slice(body);
    iso_box(kind, &payload)
}

/// The `data` box type indicator for an image format.
fn mp4_data_indicator(mime: &str) -> u32 {
    match mime {
        "image/jpeg" => 13,
        "image/png" => 14,
        "image/gif" => 12,
        "image/bmp" => 27,
        _ => 0,
    }
}

fn mp4_covr_atom(cover: &Cover, original: &[u8]) -> R<Vec<u8>> {
    // Type in the low 24 bits of the first word, followed by a zero locale.
    let mut body = vec![0; 4];
    body.extend_from_slice(&cover.bytes);
    let mut data = iso_full_box(b"data", 0, mp4_data_indicator(&cover.mime), &body);
    // The first picture is the displayed cover. Additional pictures and
    // auxiliary fields in this atom must survive replacement.
    let mut replaced = false;
    let mut at = 0;
    while at < original.len() {
        let end = mp4_box_end(original, at).ok_or("Truncated MP4 artwork")?;
        if !replaced && mp4_box_type(original, at) == Some(*b"data") {
            replaced = true;
        } else {
            data.extend_from_slice(&original[at..end]);
        }
        at = end;
    }
    Ok(iso_box(b"covr", &data))
}

/// Shifts every sample chunk offset in a `moov` body by `delta` bytes so a
/// rewritten file keeps pointing at the right samples. The offset tables sit
/// inside `trak > mdia > minf > stbl`, so the walk descends through the
/// container boxes.
fn mp4_shift_chunk_offsets(body: &[u8], boundary: u64, delta: i64, level: usize) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut cursor = 0;
    while cursor < body.len() {
        let end = mp4_box_end(body, cursor).ok_or("Truncated MP4 container")?;
        let kind = mp4_box_type(body, cursor).ok_or("Missing MP4 box type")?;
        let start = mp4_body(body, cursor);
        let payload = &body[start..end];
        if matches!(&kind, b"stco" | b"co64") {
            let count = read_u32_be(payload, 4).ok_or("Truncated chunk table")? as usize;
            let width = if &kind == b"stco" { 4 } else { 8 };
            let table = payload
                .get(8..8 + count * width)
                .ok_or("Truncated chunk offsets")?;
            let shifted = |slot: &[u8]| -> R<u64> {
                let mut bytes = [0; 8];
                bytes[8 - width..].copy_from_slice(slot);
                let old = u64::from_be_bytes(bytes);
                if old >= boundary {
                    old.checked_add_signed(delta)
                        .ok_or_else(|| "MP4 chunk offset overflow".into())
                } else {
                    Ok(old)
                }
            };
            let mut new_width = width;
            if width == 4 {
                for slot in table.chunks_exact(width) {
                    if shifted(slot)? > u32::MAX as u64 {
                        new_width = 8;
                        break;
                    }
                }
            }
            let mut updated = payload[..8].to_vec();
            updated
                .try_reserve_exact(count * new_width)
                .map_err(|e| e.to_string())?;
            for slot in table.chunks_exact(width) {
                updated.extend_from_slice(&shifted(slot)?.to_be_bytes()[8 - new_width..]);
            }
            updated.extend_from_slice(&payload[8 + table.len()..]);
            out.extend(iso_box(
                if new_width == 8 { b"co64" } else { b"stco" },
                &updated,
            ));
        } else if [*b"trak", *b"mdia", *b"minf", *b"stbl"].get(level) == Some(&kind) {
            out.extend(iso_box(
                &kind,
                &mp4_shift_chunk_offsets(payload, boundary, delta, level + 1)?,
            ));
        } else {
            out.extend_from_slice(&body[cursor..end]);
        }
        cursor = end;
    }
    Ok(out)
}

// Replace only the metadata path. Refuse malformed child spans before the
// staged file can replace the original, preserving all unrelated bytes.
fn mp4_metadata(body: &[u8], chain: &[[u8; 4]], replace: &mut impl FnMut(&[u8]) -> R<Vec<u8>>) -> R<Vec<u8>> {
    let Some((next, rest)) = chain.split_first() else {
        return replace(body);
    };
    let mut cursor = 0;
    let mut result = Vec::new();
    let mut found = false;
    while cursor < body.len() {
        let end = mp4_box_end(body, cursor).ok_or("Truncated MP4 metadata")?;
        let kind = mp4_box_type(body, cursor).ok_or("Missing MP4 metadata type")?;
        if &kind == next && !found {
            let start = mp4_body(body, cursor);
            let skip = if next == b"meta" { 4 } else { 0 };
            let children = body
                .get(start + skip..end)
                .ok_or("Truncated MP4 metadata header")?;
            let mut updated = mp4_metadata(children, rest, replace)?;
            if rest.is_empty() {
                result.extend(updated);
            } else {
                if skip > 0 {
                    updated.splice(0..0, body[start..start + skip].iter().copied());
                }
                result.extend(iso_box(next, &updated));
            }
            found = true;
        } else {
            result.extend_from_slice(&body[cursor..end]);
        }
        cursor = end;
    }
    if !found {
        let updated = mp4_metadata(&[], rest, replace)?;
        if rest.is_empty() {
            result.extend(updated);
        } else if next == b"meta" {
            let mut meta = iso_full_box(b"hdlr", 0, 0, b"\0\0\0\0mdirappl\0\0\0\0\0\0\0\0\0");
            meta.extend(updated);
            result.extend(iso_full_box(next, 0, 0, &meta));
        } else {
            result.extend(iso_box(next, &updated));
        }
    }
    Ok(result)
}

fn mp4_movie(movie: &[u8], boundary: u64, cover: &Cover) -> R<Vec<u8>> {
    mp4_revision(movie, boundary, &[*b"udta", *b"meta", *b"ilst", *b"covr"],
        |original| mp4_covr_atom(cover, original))
}

/// Keep the same metadata path and sample offset corrections for text and art.
pub(crate) fn mp4_items(data: &[u8], items: &[u8]) -> R<Vec<u8>> {
    let mut input = std::io::Cursor::new(data);
    let (start, end) = movie_span(&mut input, data.len())?;
    let movie = mp4_revision(&data[start..end], end as u64, &[*b"udta", *b"meta", *b"ilst"],
        |_| Ok(iso_box(b"ilst", items)))?;
    let mut output = Vec::new();
    copy_edits(&mut input, &mut output, data.len(), &[(start, end, movie)])?;
    Ok(output)
}

fn mp4_revision(
    movie: &[u8],
    boundary: u64,
    hierarchy: &[[u8; 4]],
    mut replace: impl FnMut(&[u8]) -> R<Vec<u8>>,
) -> R<Vec<u8>> {
    let original = &movie[mp4_body(movie, 0)..];
    let has_path = |mut data: &[u8]| -> R<bool> {
        for kind in &hierarchy[1..] {
            let Some(child) = mp4_child(data, kind)? else {
                return Ok(false);
            };
            data = child;
        }
        Ok(true)
    };
    let direct = !mp4_child(original, b"udta")?
        .map(has_path)
        .transpose()?
        .unwrap_or(false)
        && has_path(original)?;
    let body = mp4_metadata(original, &hierarchy[usize::from(direct)..], &mut replace)?;
    // Each promoted table can move another track across the 32-bit boundary.
    // Start with compact tables and always shift from the original offsets.
    // Once headers are normalized, subsequent passes only widen tables.
    let mut delta = 0;
    loop {
        let updated = iso_box(
            b"moov",
            &mp4_shift_chunk_offsets(&body, boundary, delta, 0)?,
        );
        let actual = updated.len() as i64 - movie.len() as i64;
        if actual == delta {
            return Ok(updated);
        }
        delta = actual;
    }
}

// -- Matroska ---------------------------------------------------------------

const SEGMENT_ID: u64 = 0x1853_8067;
const ATTACHMENTS_ID: u64 = 0x1941_A469;
const ATTACHED_FILE_ID: u64 = 0x61A7;
const FILE_NAME_ID: u64 = 0x466E;
const FILE_MIME_ID: u64 = 0x4660;
const FILE_DATA_ID: u64 = 0x465C;
const SEEK_HEAD_ID: u64 = 0x114D_9B74;
const SEEK_ID: u64 = 0x4D_BB;
const SEEK_POSITION_ID: u64 = 0x53_AC;
const CUES_ID: u64 = 0x1C53_BB6B;
const CUE_POINT_ID: u64 = 0xBB;
const CUE_TRACK_POSITIONS_ID: u64 = 0xB7;
const CUE_CLUSTER_POSITION_ID: u64 = 0xF1;

fn ebml_vint(data: &[u8], at: usize, keep_marker: bool) -> Option<(u64, usize)> {
    let first = *data.get(at)?;
    let length = if first & 0x80 != 0 {
        1
    } else if first & 0x40 != 0 {
        2
    } else if first & 0x20 != 0 {
        3
    } else if first & 0x10 != 0 {
        4
    } else if first & 0x08 != 0 {
        5
    } else if first & 0x04 != 0 {
        6
    } else if first & 0x02 != 0 {
        7
    } else if first & 0x01 != 0 {
        8
    } else {
        return None;
    };
    if at + length > data.len() {
        return None;
    }
    let mut value: u64 = if keep_marker {
        first as u64
    } else {
        (first as u64) & !(1u64 << (8 - length))
    };
    for index in 1..length {
        value = (value << 8) | data[at + index] as u64;
    }
    Some((value, at + length))
}

fn ebml_element_end(data: &[u8], at: usize) -> Option<(usize, usize, bool)> {
    let (_, id_end) = ebml_vint(data, at, true)?;
    let (size, size_end, unknown) = ebml_size(data, id_end)?;
    // An unknown-size element runs to the end of the data.
    let end = if unknown { data.len() } else { size_end + size };
    Some((size_end, end, unknown))
}

fn ebml_size(data: &[u8], at: usize) -> Option<(usize, usize, bool)> {
    let (raw, end) = ebml_vint(data, at, true)?;
    let first = *data.get(at)?;
    let length = if first & 0x80 != 0 {
        1
    } else if first & 0x40 != 0 {
        2
    } else if first & 0x20 != 0 {
        3
    } else if first & 0x10 != 0 {
        4
    } else if first & 0x08 != 0 {
        5
    } else if first & 0x04 != 0 {
        6
    } else if first & 0x02 != 0 {
        7
    } else {
        8
    };
    // A length-N VINT carries 7N value bits; the marker bit is above them.
    let value = raw & ((1u64 << (7 * length)) - 1);
    let unknown = value == (1u64 << (7 * length)) - 1;
    Some((value as usize, end, unknown))
}

struct EbmlNode {
    id: u64,
    start: usize,
    end: usize,
}

fn ebml_children(data: &[u8], start: usize, end: usize) -> R<Vec<EbmlNode>> {
    let mut out = Vec::new();
    let mut cursor = start;
    if end > data.len() {
        return Err("Truncated Matroska element".into());
    }
    while cursor < end {
        let (id, _) = ebml_vint(data, cursor, true).ok_or("Invalid Matroska element id")?;
        let (payload, next, unknown) =
            ebml_element_end(data, cursor).ok_or("Invalid Matroska size")?;
        if unknown {
            // Segment and cluster boundaries are handled by the streaming reader.
            return Err("Open-ended Matroska metadata element".into());
        }
        if next > end || next <= cursor || payload > next {
            return Err("Truncated Matroska element".into());
        }
        out.push(EbmlNode {
            id,
            start: cursor,
            end: next,
        });
        cursor = next;
    }
    Ok(out)
}

/// The child elements of `node`. The children begin just past the node's own
/// id and size header, so passing `node.start` to `ebml_children` directly
/// would hand it the node's own id as the first child.
fn ebml_children_of(data: &[u8], node: &EbmlNode) -> R<Vec<EbmlNode>> {
    let Some((children_start, _, _)) = ebml_element_end(data, node.start) else {
        return Ok(Vec::new());
    };
    ebml_children(data, children_start, node.end)
}

fn ebml_payload<'a>(data: &'a [u8], node: &EbmlNode) -> &'a [u8] {
    // The body begins just past the element's id and size header; stopping at
    // the id would prepend the size VINT to every payload.
    let Some((body_start, _, _)) = ebml_element_end(data, node.start) else {
        return &data[0..0];
    };
    let body_end = node.end.min(data.len());
    if body_start > body_end {
        return &data[0..0];
    }
    &data[body_start..body_end]
}

/// Writes an element id. Ids carry their length marker in the high bit of
/// the first byte; the marker is re-applied here so a bare value also
/// encodes correctly.
fn ebml_write_vint(out: &mut Vec<u8>, id: u64) {
    let mut length = 1;
    while length < 8 && (id >> (7 * length + 1)) != 0 {
        length += 1;
    }
    let marker = 1u64 << (8 * (length - 1) + (8 - length));
    let value = id | marker;
    for index in 0..length {
        let shift = 8 * (length - 1 - index);
        out.push(((value >> shift) & 0xFF) as u8);
    }
}

fn ebml_write_size(out: &mut Vec<u8>, size: usize) {
    let size = size as u64;
    let mut length = 1;
    while length < 8 && size >= (1u64 << (7 * length)) - 1 {
        length += 1;
    }
    let marker = 1u64 << (8 * (length - 1) + (8 - length));
    let value = size | marker;
    for index in 0..length {
        let shift = 8 * (length - 1 - index);
        out.push(((value >> shift) & 0xFF) as u8);
    }
}

fn ebml_write_master(out: &mut Vec<u8>, id: u64, body: &[u8]) {
    ebml_write_vint(out, id);
    ebml_write_size(out, body.len());
    out.extend_from_slice(body);
}

fn ebml_write_string(out: &mut Vec<u8>, id: u64, value: &str) {
    let mut body = Vec::with_capacity(value.len());
    body.extend_from_slice(value.as_bytes());
    ebml_write_master(out, id, &body);
}

fn ebml_write_binary(out: &mut Vec<u8>, id: u64, value: &[u8]) {
    ebml_write_master(out, id, value);
}

/// Reads the value of an EBML unsigned integer element body.
fn ebml_uint_payload(payload: &[u8]) -> R<u64> {
    if payload.is_empty() || payload.len() > 8 {
        return Err("A Matroska position does not fit a 64-bit unsigned integer".into());
    }
    let mut value: u64 = 0;
    for byte in payload {
        value = (value << 8) | u64::from(*byte);
    }
    Ok(value)
}

/// Appends an unsigned integer element with the narrowest size encoding.
fn ebml_write_uint(out: &mut Vec<u8>, id: u64, value: u64) {
    let raw = value.to_be_bytes();
    let first = raw
        .iter()
        .position(|byte| *byte != 0)
        .unwrap_or(raw.len() - 1);
    ebml_write_binary(out, id, &raw[first..]);
}

/// Encodes `value` into a fixed-width EBML size field (`1..=8` bytes).
fn ebml_encode_size_fixed(value: u64, width: usize) -> R<Vec<u8>> {
    if !(1..=8).contains(&width) {
        return Err(format!("Unsupported EBML size width {width}"));
    }
    let capacity = (1u64 << (7 * width)) - 2;
    if value > capacity {
        return Err(format!(
            "The Matroska segment size {value} exceeds {capacity} for a {width}-byte VINT"
        ));
    }
    let mut raw = value.to_be_bytes();
    raw[8 - width] |= 0x80u8 >> (width - 1);
    Ok(raw[8 - width..8].to_vec())
}

// CRC-32, when present, is the first child and covers its following siblings.
// Refresh from the inside out so a parent's checksum includes its edited children.
fn refresh_ebml_crc(body: &mut [u8]) -> R<()> {
    if body.first() == Some(&0xbf) {
        let (start, end, unknown) = ebml_element_end(body, 0).ok_or("Invalid Matroska CRC")?;
        if unknown || end > body.len() || end - start != 4 {
            return Err("Invalid Matroska CRC length".into());
        }
        let crc = crate::snapshot_png::crc32(&body[end..]);
        body[start..end].copy_from_slice(&crc.to_le_bytes());
    }
    Ok(())
}

// Walk only the defined index hierarchy. Preserve unknown siblings verbatim
// and refuse broken spans instead of silently truncating the index.
fn mkv_index(id: u64, body: &[u8], shift_for: &dyn Fn(u64) -> R<i64>) -> R<Vec<u8>> {
    let mut updated = Vec::with_capacity(body.len());
    for child in ebml_children(body, 0, body.len())? {
        let payload = ebml_payload(body, &child);
        match (id, child.id) {
            (SEEK_HEAD_ID, SEEK_ID)
            | (CUES_ID, CUE_POINT_ID)
            | (CUE_POINT_ID, CUE_TRACK_POSITIONS_ID)
            | (CUE_TRACK_POSITIONS_ID, 0xdb) => {
                updated.extend(mkv_index(child.id, payload, shift_for)?);
            }
            (SEEK_ID, SEEK_POSITION_ID)
            | (CUE_TRACK_POSITIONS_ID, CUE_CLUSTER_POSITION_ID)
            | (CUE_TRACK_POSITIONS_ID, 0xea)
            | (0xdb, 0x97 | 0xeb) => {
                let old = ebml_uint_payload(payload)?;
                let moved = old
                    .checked_add_signed(shift_for(old)?)
                    .ok_or("A shifted Matroska index position is out of range")?;
                ebml_write_uint(&mut updated, child.id, moved);
            }
            _ => updated.extend_from_slice(&body[child.start..child.end]),
        }
    }
    refresh_ebml_crc(&mut updated)?;
    let mut out = Vec::new();
    ebml_write_master(&mut out, id, &updated);
    Ok(out)
}

// Container edits are disjoint byte ranges. Read metadata with seeks and
// stream untouched sample ranges to the staged file, including large titles.
type Edit = (usize, usize, Vec<u8>);

fn range(reader: &mut (impl Read + Seek), start: usize, end: usize) -> R<Vec<u8>> {
    let len = end.checked_sub(start).ok_or("Invalid metadata range")?;
    if len > 16 {
        crate::parse_budget::ParseBudget::system().check(len)?;
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate metadata: {e}"))?;
    reader
        .seek(SeekFrom::Start(start as u64))
        .map_err(|e| e.to_string())?;
    reader
        .take(len as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() != len {
        return Err("Truncated media metadata".into());
    }
    Ok(bytes)
}

fn copy_edits(
    reader: &mut (impl Read + Seek),
    writer: &mut impl Write,
    len: usize,
    edits: &[Edit],
) -> R<()> {
    let mut at = 0;
    let mut copy = |start: usize, end: usize, bytes: &[u8]| -> R<()> {
        if start < at || end < start || end > len {
            return Err("Overlapping media edits".into());
        }
        reader
            .seek(SeekFrom::Start(at as u64))
            .map_err(|e| e.to_string())?;
        let count = (start - at) as u64;
        if std::io::copy(&mut reader.take(count), writer).map_err(|e| e.to_string())? != count {
            return Err("The source was truncated during embedding".into());
        }
        writer.write_all(bytes).map_err(|e| e.to_string())?;
        at = end;
        Ok(())
    };
    for (start, end, bytes) in edits {
        copy(*start, *end, bytes)?;
    }
    copy(len, len, &[])
}

fn movie_span(reader: &mut (impl Read + Seek), len: usize) -> R<(usize, usize)> {
    let mut at = 0;
    while at < len {
        let h = range(reader, at, (at + 16).min(len))?;
        let size = match read_u32_be(&h, 0).ok_or("Truncated MP4 box")? {
            0 => len - at,
            1 => usize::try_from(u64::from_be_bytes(
                h.get(8..16).ok_or("Truncated MP4 box")?.try_into().unwrap(),
            ))
            .map_err(|_| "MP4 size overflow")?,
            n => n as usize,
        };
        if size < mp4_body(&h, 0) || size > len - at {
            return Err("Invalid MP4 box size".into());
        }
        if &h[4..8] == b"moov" {
            return Ok((at, at + size));
        }
        at += size;
    }
    Err("The MP4 holds no moov box".into())
}

fn flac_header(reader: &mut (impl Read + Seek), len: usize) -> R<Vec<u8>> {
    if range(reader, 0, 4)? != b"fLaC" {
        return Err("Invalid FLAC signature".into());
    }
    let mut at = 4;
    loop {
        let h = range(reader, at, at + 4)?;
        at += 4 + (read_u32_be(&h, 0).unwrap() & 0xff_ffff) as usize;
        if at > len {
            return Err("Truncated FLAC metadata".into());
        }
        if h[0] & 128 != 0 {
            return range(reader, 0, at);
        }
    }
}

struct Segment {
    id_end: usize,
    body: usize,
    end: usize,
    unknown: bool,
    attachments: Option<Edit>,
    seeks: Vec<Edit>,
    cues: Vec<Edit>,
}

fn element(
    reader: &mut (impl Read + Seek),
    at: usize,
    end: usize,
) -> R<(u64, usize, usize, usize, bool)> {
    let header = range(reader, at, (at + 16).min(end))?;
    let (id, id_end) = ebml_vint(&header, 0, true).ok_or("Invalid Matroska element id")?;
    let (size, body, unknown) = ebml_size(&header, id_end).ok_or("Invalid Matroska size")?;
    let body = at + body;
    let next = if unknown {
        end
    } else {
        body.checked_add(size).ok_or("Matroska size overflow")?
    };
    if next > end {
        return Err("Truncated Matroska element".into());
    }
    Ok((id, at + id_end, body, next, unknown))
}

fn segment(reader: &mut (impl Read + Seek), len: usize, indices: bool) -> R<Segment> {
    let mut at = 0;
    while at < len {
        let (id, id_end, body, end, unknown) = element(reader, at, len)?;
        if id != SEGMENT_ID {
            at = end;
            continue;
        }
        let mut seg = Segment {
            id_end,
            body,
            end,
            unknown,
            attachments: None,
            seeks: vec![],
            cues: vec![],
        };
        at = body;
        while at < end {
            let (id, _, start, mut next, open) = element(reader, at, end)?;
            if open && id == 0x1f43_b675 {
                // A streaming cluster ends at the next segment-level element.
                next = start;
                while next < end {
                    let (id, _, _, after, unknown) = element(reader, next, end)?;
                    if matches!(
                        id,
                        0x1f43_b675
                            | SEEK_HEAD_ID
                            | CUES_ID
                            | ATTACHMENTS_ID
                            | 0x1549_a966
                            | 0x1654_ae6b
                            | 0x1043_a770
                            | 0x1254_c367
                    ) {
                        break;
                    }
                    if unknown {
                        return Err("Invalid open cluster child".into());
                    }
                    next = after;
                }
            } else if open {
                return Err("Invalid open segment child".into());
            }
            match id {
                ATTACHMENTS_ID => {
                    if seg.attachments.is_some() {
                        return Err("Multiple Matroska attachment lists".into());
                    }
                    seg.attachments = Some((at, next, range(reader, start, next)?));
                    if !indices {
                        break;
                    }
                }
                SEEK_HEAD_ID if indices => seg.seeks.push((at, next, range(reader, start, next)?)),
                CUES_ID if indices => seg.cues.push((at, next, range(reader, start, next)?)),
                _ => {}
            }
            at = next;
        }
        return Ok(seg);
    }
    Err("The Matroska file holds no Segment element".into())
}

pub fn mkv_cover(data: &[u8]) -> R<Option<Cover>> {
    match segment(&mut std::io::Cursor::new(data), data.len(), false)?.attachments {
        Some((_, _, body)) => attachment_cover(&body),
        None => Ok(None),
    }
}

pub fn mkv_embed(data: &[u8], cover: &Cover, file_name: &str) -> R<Vec<u8>> {
    let mut input = std::io::Cursor::new(data);
    let edits = mkv_edits(segment(&mut input, data.len(), true)?, cover, file_name)?;
    let mut output = Vec::new();
    copy_edits(&mut input, &mut output, data.len(), &edits)?;
    Ok(output)
}

pub fn mp4_embed(data: &[u8], cover: &Cover) -> R<Vec<u8>> {
    let mut input = std::io::Cursor::new(data);
    let (start, end) = movie_span(&mut input, data.len())?;
    let movie = mp4_movie(&data[start..end], end as u64, cover)?;
    let mut output = Vec::new();
    copy_edits(&mut input, &mut output, data.len(), &[(start, end, movie)])?;
    Ok(output)
}

fn attachment_cover(body: &[u8]) -> R<Option<Cover>> {
    let mut fallback = None;
    for attached in ebml_children(body, 0, body.len())? {
        if attached.id != ATTACHED_FILE_ID {
            continue;
        }
        let children = ebml_children_of(body, &attached)?;
        let field = |id| {
            children
                .iter()
                .find(|c| c.id == id)
                .map(|c| ebml_payload(body, c))
        };
        let Some(bytes) = field(FILE_DATA_ID) else {
            continue;
        };
        if image_mime(bytes).is_none() {
            continue;
        }
        let name = String::from_utf8_lossy(field(FILE_NAME_ID).unwrap_or_default());
        let cover = Cover::picture(bytes.to_vec())?;
        if front_attachment(&name) {
            return Ok(Some(cover));
        }
        fallback.get_or_insert(cover);
    }
    Ok(fallback)
}

fn front_attachment(name: &str) -> bool {
    matches!(
        strip_extension(name).to_ascii_lowercase().as_str(),
        "cover" | "front" | "poster" | "folder"
    )
}

/// Writes a cover into a Matroska file as an attached file, replacing any
/// attachment that already holds the same file name. Seek and cue positions
/// are counted from the first byte of the segment data, so the rewrite
/// converges every `SeekHead` and `Cues` position against each edit it makes.
fn mkv_edits(seg: Segment, cover: &Cover, file_name: &str) -> R<Vec<Edit>> {
    let Segment {
        id_end,
        body: size_end,
        end: segment_end,
        unknown: segment_unknown,
        attachments,
        seeks: seek_bodies,
        cues: cues_bodies,
    } = seg;
    let segment_size = segment_end - size_end;
    // Rebuild the Attachments element without any attachment that already
    // carries this file name, then append the new cover to it. A file with no
    // Attachments element gains one at the end of the segment data.
    let mut new_attached_file = Vec::new();
    let mut uids = BTreeSet::new();
    let mut replaced_uid = None;
    ebml_write_string(&mut new_attached_file, FILE_NAME_ID, file_name);
    ebml_write_string(&mut new_attached_file, FILE_MIME_ID, &cover.mime);
    ebml_write_binary(&mut new_attached_file, FILE_DATA_ID, &cover.bytes);
    let mut attachments_body = Vec::new();
    let primary_span = match attachments {
        Some((start, end, body)) => {
            let data = &body[..];
            for attached in ebml_children(data, 0, data.len())? {
                if attached.id != ATTACHED_FILE_ID {
                    attachments_body.extend_from_slice(&data[attached.start..attached.end]);
                    continue;
                }
                let names = ebml_children_of(data, &attached)?
                    .iter()
                    .filter(|child| child.id == FILE_NAME_ID)
                    .map(|child| String::from_utf8_lossy(ebml_payload(data, child)).to_string())
                    .collect::<Vec<_>>();
                let fields = ebml_children_of(data, &attached)?;
                let uid = fields
                    .iter()
                    .find(|c| c.id == 0x46ae)
                    .and_then(|c| ebml_uint_payload(ebml_payload(data, c)).ok());
                let image = fields
                    .iter()
                    .any(|c| c.id == FILE_DATA_ID && image_mime(ebml_payload(data, c)).is_some());
                if image
                    && names
                        .iter()
                        .any(|name| name == file_name || front_attachment(name))
                {
                    replaced_uid = uid;
                    continue;
                }
                if let Some(uid) = uid {
                    uids.insert(uid);
                }
                attachments_body.extend_from_slice(&data[attached.start..attached.end]);
            }
            (start, end)
        }
        None => (segment_end, segment_end),
    };
    let uid = replaced_uid
        .filter(|id| *id != 0 && !uids.contains(id))
        .or_else(|| (1..=u64::MAX).find(|id| !uids.contains(id)))
        .ok_or("No free attachment identifier")?;
    ebml_write_uint(&mut new_attached_file, 0x46ae, uid);
    ebml_write_master(&mut attachments_body, ATTACHED_FILE_ID, &new_attached_file);
    refresh_ebml_crc(&mut attachments_body)?;
    let mut primary_element = Vec::with_capacity(attachments_body.len() + 8);
    ebml_write_vint(&mut primary_element, ATTACHMENTS_ID);
    ebml_write_size(&mut primary_element, attachments_body.len());
    primary_element.extend_from_slice(&attachments_body);
    let primary = (primary_span.0, primary_span.1, primary_element);

    // Converge the SeekHead and Cues positions against the primary edit and
    // against each other, because each index element's own length depends on
    // the values it carries.
    let data_start = size_end;
    let mut seek_deltas = vec![0i64; seek_bodies.len()];
    let mut cues_deltas = vec![0i64; cues_bodies.len()];
    let mut visited = BTreeSet::new();
    let (seek_edits, cues_edits) = loop {
        if !visited.insert((seek_deltas.clone(), cues_deltas.clone())) {
            return Err("Matroska index positions form a cycle".into());
        }
        // Universal offset shift rule: a position originally at old_rel shifts
        // by the delta of an edit iff old_rel >= edit_end_rel. An element that
        // grows keeps its own place; only the elements behind it move.
        let shift_for = |old_rel: u64| -> R<i64> {
            let mut total: i128 = 0;
            if old_rel >= (primary.1 - data_start) as u64 {
                total += i128::from(primary.2.len() as i64 - (primary.1 - primary.0) as i64);
            }
            for ((_, end, _), &delta) in seek_bodies.iter().zip(seek_deltas.iter()) {
                if old_rel >= (*end - data_start) as u64 {
                    total += i128::from(delta);
                }
            }
            for ((_, end, _), &delta) in cues_bodies.iter().zip(cues_deltas.iter()) {
                if old_rel >= (*end - data_start) as u64 {
                    total += i128::from(delta);
                }
            }
            i64::try_from(total).map_err(|_| "Matroska offset shift overflows 64 bits".into())
        };
        let mut next_seek_deltas = Vec::with_capacity(seek_bodies.len());
        let mut next_seek_edits = Vec::with_capacity(seek_bodies.len());
        for (start, end, body) in &seek_bodies {
            let updated = mkv_index(SEEK_HEAD_ID, body, &shift_for)?;
            next_seek_deltas.push(updated.len() as i64 - (end - start) as i64);
            next_seek_edits.push((*start, *end, updated));
        }
        let mut next_cues_deltas = Vec::with_capacity(cues_bodies.len());
        let mut next_cues_edits = Vec::with_capacity(cues_bodies.len());
        for (start, end, body) in &cues_bodies {
            let updated = mkv_index(CUES_ID, body, &shift_for)?;
            next_cues_deltas.push(updated.len() as i64 - (end - start) as i64);
            next_cues_edits.push((*start, *end, updated));
        }
        if next_seek_deltas == seek_deltas && next_cues_deltas == cues_deltas {
            break (next_seek_edits, next_cues_edits);
        }
        seek_deltas = next_seek_deltas;
        cues_deltas = next_cues_deltas;
    };

    let mut edits: Vec<(usize, usize, Vec<u8>)> =
        Vec::with_capacity(1 + seek_edits.len() + cues_edits.len());
    edits.push(primary);
    edits.extend(seek_edits);
    edits.extend(cues_edits);
    edits.sort_by_key(|(start, _, _)| *start);
    let mut total_delta: i64 = 0;
    for (start, end, bytes) in &edits {
        total_delta += bytes.len() as i64 - (end - start) as i64;
    }
    if !segment_unknown {
        let new_size = segment_size as i64 + total_delta;
        if new_size < 0 {
            return Err("The Matroska rewrite shrinks the Segment below zero".into());
        }
        let width = size_end - id_end;
        let encoded = match ebml_encode_size_fixed(new_size as u64, width) {
            Ok(bytes) => bytes,
            Err(_) => {
                let mut bytes = Vec::new();
                ebml_write_size(&mut bytes, new_size as usize);
                bytes
            }
        };
        edits.insert(0, (id_end, size_end, encoded));
    }
    Ok(edits)
}

// -- FLAC -------------------------------------------------------------------

const FLAC_PICTURE_BLOCK: u8 = 6;

struct FlacBlock {
    kind: u8,
    start: usize,
    end: usize,
}

fn flac_blocks(data: &[u8]) -> R<(Vec<FlacBlock>, usize)> {
    if data.len() < 4 || &data[..4] != b"fLaC" {
        return Err("The file is not a FLAC stream".into());
    }
    let mut cursor = 4;
    let mut blocks = Vec::new();
    loop {
        if cursor + 4 > data.len() {
            return Err("The FLAC metadata is truncated".into());
        }
        let header = data[cursor];
        let last = header & 0x80 != 0;
        let kind = header & 0x7F;
        let length = ((data[cursor + 1] as usize) << 16)
            | ((data[cursor + 2] as usize) << 8)
            | data[cursor + 3] as usize;
        let end = cursor + 4 + length;
        if end > data.len() {
            return Err("The FLAC metadata is truncated".into());
        }
        blocks.push(FlacBlock {
            kind,
            start: cursor,
            end,
        });
        cursor = end;
        if last {
            break;
        }
    }
    Ok((blocks, cursor))
}

fn flac_picture_payload(data: &[u8], block: &FlacBlock) -> Option<Cover> {
    let body = &data[block.start + 4..block.end];
    read_u32_be(body, 0)?;
    let mime_length = read_u32_be(body, 4)? as usize;
    if body.len() < 8 + mime_length + 4 {
        return None;
    }
    let description_at = 8 + mime_length;
    let description_length = read_u32_be(body, description_at)? as usize;
    if body.len() < description_at + 4 + description_length + 20 {
        return None;
    }
    let data_at = description_at + 4 + description_length + 16;
    let data_length = read_u32_be(body, data_at)? as usize;
    if body.len() < data_at + 4 + data_length {
        return None;
    }
    let bytes = body[data_at + 4..data_at + 4 + data_length].to_vec();
    Cover::picture(bytes).ok()
}

fn front_block(data: &[u8], block: &FlacBlock) -> bool {
    block.kind == FLAC_PICTURE_BLOCK && read_u32_be(&data[block.start + 4..block.end], 0) == Some(3)
}

/// Finds the embedded cover in a FLAC file.
pub fn flac_cover(data: &[u8]) -> R<Option<Cover>> {
    let (blocks, _) = flac_blocks(data)?;
    let mut invalid = false;
    for block in blocks.iter().filter(|b| front_block(data, b)).chain(
        blocks
            .iter()
            .filter(|b| b.kind == FLAC_PICTURE_BLOCK && !front_block(data, b)),
    ) {
        let body = &data[block.start + 4..block.end];
        if read_u32_be(body, 4) == Some(3) && body.get(8..11) == Some(b"-->") {
            // A URL reference isn't embedded art. Never resolve it over the network.
            continue;
        }
        if let Some(cover) = flac_picture_payload(data, block) {
            return Ok(Some(cover));
        }
        invalid = true;
    }
    if invalid {
        return Err("Invalid or unsupported FLAC picture data".into());
    }
    Ok(None)
}

fn flac_picture_block(cover: &Cover, last: bool) -> Vec<u8> {
    let (width, height) = (cover.width, cover.height);
    let mut body = Vec::with_capacity(cover.bytes.len() + 64);
    // Picture type 3 is the front cover.
    body.extend_from_slice(&3u32.to_be_bytes());
    body.extend_from_slice(&(cover.mime.len() as u32).to_be_bytes());
    body.extend_from_slice(cover.mime.as_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&width.to_be_bytes());
    body.extend_from_slice(&height.to_be_bytes());
    let depth = match cover.mime.as_str() {
        "image/png" if cover.bytes.len() >= 26 => {
            let channels = match cover.bytes[25] {
                0 | 3 => 1,
                2 => 3,
                4 => 2,
                6 => 4,
                _ => 0,
            };
            u32::from(cover.bytes[24]) * channels
        }
        "image/bmp" if cover.bytes.len() >= 30 => {
            u16::from_le_bytes([cover.bytes[28], cover.bytes[29]]) as u32
        }
        "image/gif" if cover.bytes.len() > 10 => u32::from((cover.bytes[10] & 7) + 1),
        "image/jpeg" => cover
            .bytes
            .windows(10)
            .find(|w| {
                w[0] == 0xff && matches!(w[1],0xc0..=0xc3|0xc5..=0xc7|0xc9..=0xcb|0xcd..=0xcf)
            })
            .map_or(0, |w| u32::from(w[4]) * u32::from(w[9])),
        _ => 0,
    };
    body.extend_from_slice(&depth.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&(cover.bytes.len() as u32).to_be_bytes());
    body.extend_from_slice(&cover.bytes);
    let mut out = Vec::with_capacity(body.len() + 4);
    out.push(if last {
        0x80 | FLAC_PICTURE_BLOCK
    } else {
        FLAC_PICTURE_BLOCK
    });
    out.extend_from_slice(&((body.len() as u32).to_be_bytes()[1..]));
    out.extend_from_slice(&body);
    out
}

/// Writes a cover into a FLAC file, replacing front cover blocks and
/// keeping every other metadata block and the whole audio stream.
pub fn flac_embed(data: &[u8], cover: &Cover) -> R<Vec<u8>> {
    let (blocks, audio_start) = flac_blocks(data)?;
    if cover.bytes.len() + cover.mime.len() + 32 > 0xff_ffff {
        return Err("Cover exceeds the FLAC 24-bit metadata length".into());
    }
    if blocks
        .first()
        .is_none_or(|b| b.kind != 0 || b.end - b.start != 38)
    {
        return Err("Invalid FLAC stream information".into());
    }
    let mut out = Vec::with_capacity(data.len() + cover.bytes.len() + 16);
    out.extend_from_slice(b"fLaC");
    let kept: Vec<&FlacBlock> = blocks
        .iter()
        .filter(|block| !front_block(data, block))
        .collect();
    for block in kept {
        out.push(data[block.start] & 0x7f);
        out.extend_from_slice(&data[block.start + 1..block.start + 4]);
        out.extend_from_slice(&data[block.start + 4..block.end]);
    }
    out.extend_from_slice(&flac_picture_block(cover, true));
    out.extend_from_slice(&data[audio_start..]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Media scanning and metadata derivation
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Derived {
    title: String,
    year: Option<u32>,
    showtitle: Option<String>,
    season: Option<u32>,
    episode: Option<u32>,
}

fn strip_extension(name: &str) -> &str {
    match name.rfind('.') {
        Some(index) if index + 1 < name.len() => &name[..index],
        _ => name,
    }
}

fn clean_title(raw: &str) -> String {
    let mut out = String::new();
    let mut previous_space = true;
    for character in raw.chars() {
        if character == '.' || character == '_' {
            if !previous_space {
                out.push(' ');
                previous_space = true;
            }
            continue;
        }
        if character.is_whitespace() {
            if !previous_space {
                out.push(' ');
            }
            previous_space = true;
            continue;
        }
        out.push(character);
        previous_space = false;
    }
    out.trim().to_string()
}

fn is_noise_token(token: &str) -> bool {
    let lowered = token.to_lowercase();
    TITLE_NOISE_TOKENS.contains(&lowered.as_str())
}

/// Derives title, year and episode numbering from a file or folder name and
/// strips the quality, codec and release tokens that are not playback data.
fn derive_metadata(stem: &str) -> Derived {
    let mut season = None;
    let mut episode = None;
    let mut showtitle = None;
    let mut title_source = stem.to_string();

    for (index, ch) in stem.char_indices() {
        if index > 0
            && stem[..index]
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric)
        {
            continue;
        }
        let prefixed = ch.eq_ignore_ascii_case(&'s');
        if !prefixed && !ch.is_ascii_digit() {
            continue;
        }
        if let Some((s, e, consumed)) = episode_pattern(&stem[index..], usize::from(prefixed)) {
            season = Some(s);
            episode = Some(e);
            let show = clean_title(&stem[..index])
                .trim_end_matches([' ', '-'])
                .to_owned();
            if !show.is_empty() {
                showtitle = Some(show);
            }
            let suffix =
                clean_title(stem[index + consumed..].trim_start_matches([' ', '-', '.', '_']));
            title_source = if suffix.is_empty() {
                format!("{} - S{s:02}E{e:02}", showtitle.as_deref().unwrap_or(""))
            } else {
                suffix
            };
            break;
        }
    }

    let mut year = None;
    let mut title_parts: Vec<String> = Vec::new();
    for token in title_source.split([' ', '.', '_', '-', '(', ')', '[', ']']) {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let digits = token;
        if digits.len() == 4 {
            let parsed: u32 = digits.parse().unwrap_or(0);
            if parsed >= 1000 && year.is_none() && !title_parts.is_empty() {
                year = Some(parsed);
                continue;
            }
        }
        if is_noise_token(token) {
            continue;
        }
        title_parts.push(token.to_string());
    }
    let title = clean_title(&title_parts.join(" "));
    Derived {
        title: if title.is_empty() {
            clean_title(stem)
        } else {
            title
        },
        year,
        showtitle,
        season,
        episode,
    }
}

/// Matches `S01E02` or `1x02` at the start of a candidate string.
fn episode_pattern(candidate: &str, offset: usize) -> Option<(u32, u32, usize)> {
    let bytes = candidate.as_bytes();
    let mut cursor = offset;
    let season_start = cursor;
    while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
        cursor += 1;
    }
    if cursor == season_start {
        return None;
    }
    let season: u32 = candidate[season_start..cursor].parse().ok()?;
    if cursor >= bytes.len() {
        return None;
    }
    let separator = bytes[cursor];
    if !(matches!(separator, b'x' | b'X')
        || (offset == 1 && matches!(separator, b'e' | b'E' | b'.' | b'_' | b' ' | b'-')))
    {
        return None;
    }
    cursor += 1;
    let episode_start = cursor;
    while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
        cursor += 1;
    }
    if cursor == episode_start {
        return None;
    }
    let episode: u32 = candidate[episode_start..cursor].parse().ok()?;
    if season == 0 && episode == 0 {
        return None;
    }
    Some((season, episode, cursor))
}

fn extension_of(path: &Path) -> String {
    path.extension()
        .map(|extension| extension.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

fn classify(path: &Path) -> Option<&'static str> {
    if path.is_dir() {
        // Only a folder that carries a disc structure is a disc itself; a
        // plain folder is descended into by the walk. The structure name is
        // recomputed by the caller, so this reports the disc category.
        return disc_structure(path).map(|_| "disc");
    }
    let extension = extension_of(path);
    if VIDEO_EXTENSIONS.contains(&extension.as_str()) {
        return Some("video");
    }
    if DISC_EXTENSIONS.contains(&extension.as_str()) {
        return Some("disc");
    }
    None
}

fn disc_structure(path: &Path) -> Option<&'static str> {
    for name in DISC_STRUCTURE_DIRS {
        if path.join(name).is_dir() {
            return Some(name);
        }
    }
    None
}

fn read_file(path: &Path) -> R<Vec<u8>> {
    let mut file = std::fs::File::open(path)
        .map_err(|error| format!("{} could not be read: {error}", path.display()))?;
    let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
    range(&mut file, 0, len).map_err(|e| format!("{}: {e}", path.display()))
}

fn cover_of(path: &Path) -> R<Option<Cover>> {
    if !path.is_file() {
        return Ok(None);
    }
    let extension = extension_of(path);
    if !matches!(
        extension.as_str(),
        "mkv"
            | "mka"
            | "webm"
            | "flac"
            | "m4a"
            | "m4b"
            | "alac"
            | "mp4"
            | "mov"
            | "m4v"
            | "mp4v"
            | "qt"
    ) {
        return Ok(None);
    }
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
    match extension.as_str() {
        "mkv" | "mka" | "webm" => match segment(&mut file, len, false)?.attachments {
            Some((_, _, body)) => attachment_cover(&body),
            None => Ok(None),
        },
        "flac" => flac_cover(&flac_header(&mut file, len)?),
        _ => {
            let (start, end) = movie_span(&mut file, len)?;
            mp4_cover(&range(&mut file, start, end)?)
        }
    }
}

#[derive(Clone, Debug)]
struct ScanItem {
    path: PathBuf,
    kind: String,
    structure: Option<&'static str>,
    derived: Derived,
    nfo: Option<PathBuf>,
    art: BTreeMap<String, PathBuf>,
}

fn art_role_for(name: &str) -> Option<&'static str> {
    let stem = strip_extension(name).to_lowercase();
    if stem == "poster" || stem == "folder" || stem.ends_with("-poster") {
        return Some("poster");
    }
    if stem == "fanart" || stem.ends_with("-fanart") {
        return Some("fanart");
    }
    if stem == "banner" || stem.ends_with("-banner") {
        return Some("banner");
    }
    None
}

fn children(folder: &Path) -> R<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in
        std::fs::read_dir(folder).map_err(|e| format!("Cannot list {}: {e}", folder.display()))?
    {
        let path = entry.map_err(|e| e.to_string())?.path();
        let meta = std::fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
        if !link(&meta) && (meta.is_dir() || meta.is_file()) {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

fn folder_art(paths: &[PathBuf], stem: &str) -> BTreeMap<String, PathBuf> {
    let mut found = BTreeMap::new();
    for path in paths {
        if !matches!(
            extension_of(path).as_str(),
            "jpg" | "jpeg" | "png" | "gif" | "bmp" | "webp"
        ) || !path.is_file()
        {
            continue;
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let Some(role) = art_role_for(&name) else {
            continue;
        };
        let base = strip_extension(&name);
        if base.eq_ignore_ascii_case(&format!("{stem}-{role}")) {
            found.insert(role.to_string(), path.clone());
        } else if base.eq_ignore_ascii_case(role) || base.eq_ignore_ascii_case("folder") {
            found
                .entry(role.to_string())
                .or_insert_with(|| path.clone());
        }
    }
    found
}

fn find_nfo(path: &Path) -> Option<PathBuf> {
    let folder = path.parent()?;
    let stem = path.file_stem()?.to_string_lossy().to_string();
    for name in [
        format!("{stem}.{NFO_EXTENSION}"),
        format!("movie.{NFO_EXTENSION}"),
        format!("tvshow.{NFO_EXTENSION}"),
    ] {
        let candidate = folder.join(name);
        if candidate.is_file() && candidate.symlink_metadata().is_ok_and(|m| !link(&m)) {
            return Some(candidate);
        }
    }
    None
}

/// The NFO a disc folder carries next to its disc structure: a disc folder
/// is itself the library item, so its metadata lives inside the folder.
fn find_folder_nfo(folder: &Path) -> Option<PathBuf> {
    let stem = folder.file_stem()?.to_string_lossy().to_string();
    for name in [
        format!("movie.{NFO_EXTENSION}"),
        format!("tvshow.{NFO_EXTENSION}"),
        format!("{stem}.{NFO_EXTENSION}"),
    ] {
        let candidate = folder.join(name);
        if candidate.is_file() && candidate.symlink_metadata().is_ok_and(|m| !link(&m)) {
            return Some(candidate);
        }
    }
    None
}

fn walk_library(root: &Path, wanted: &[String], audio: bool) -> R<Vec<ScanItem>> {
    let meta =
        std::fs::metadata(root).map_err(|e| format!("Cannot read {}: {e}", root.display()))?;
    let mut queue = vec![root.to_owned()];
    let mut items = Vec::new();
    while let Some(folder) = queue.pop() {
        let single = folder == root && (meta.is_file() || disc_structure(root).is_some());
        let listing = if single {
            if audio {
                Vec::new()
            } else {
                children(
                    root.parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or(Path::new(".")),
                )?
            }
        } else {
            children(&folder)?
        };
        let paths = if single {
            std::slice::from_ref(&folder)
        } else {
            &listing[..]
        };
        for path in paths {
            if !single
                && path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with('.'))
            {
                continue;
            }
            let is_dir = path.is_dir();
            let kind = match classify(path) {
                Some(kind) => kind,
                None if is_dir => {
                    queue.push(path.clone());
                    continue;
                }
                None if audio
                    && matches!(
                        extension_of(path).as_str(),
                        "flac" | "mka" | "m4a" | "m4b" | "alac" | "qt" | "mp4v"
                    ) =>
                {
                    "music"
                }
                None => continue,
            };
            let stem = if is_dir {
                path.file_name()
            } else {
                path.file_stem()
            }
            .unwrap_or_default()
            .to_string_lossy();
            let derived = derive_metadata(&stem);
            let kind = match kind {
                "video" if derived.episode.is_some() => "episode",
                "video" => "movie",
                kind => kind,
            };
            if !audio && !wanted.iter().any(|k| k == kind) {
                continue;
            }
            let (nfo, art) = if audio {
                (None, BTreeMap::new())
            } else if is_dir {
                (find_folder_nfo(path), folder_art(&children(path)?, &stem))
            } else {
                (find_nfo(path), folder_art(&listing, &stem))
            };
            items.push(ScanItem {
                path: path.clone(),
                kind: kind.into(),
                structure: is_dir.then(|| disc_structure(path)).flatten(),
                derived,
                nfo,
                art,
            });
        }
    }
    items.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(items)
}

// ---------------------------------------------------------------------------
// Metadata resolution
// ---------------------------------------------------------------------------

/// Playback metadata for one library item. Encoder, quality and release
/// strings never reach this structure; only playback data does.
#[derive(Clone, Debug, Default)]
struct Metadata {
    title: String,
    original_title: Option<String>,
    year: Option<u32>,
    plot: Option<String>,
    tagline: Option<String>,
    genre: Vec<String>,
    studio: Option<String>,
    director: Vec<String>,
    actors: Vec<(String, Option<String>)>,
    rating: Option<f64>,
    premiered: Option<String>,
    mpaa: Option<String>,
    showtitle: Option<String>,
    season: Option<u32>,
    episode: Option<u32>,
}

fn split_list(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(|part| part.trim().to_string())
        .filter(|part| !part.is_empty())
        .collect()
}

fn metadata_from_nfo(node: &XmlNode) -> Metadata {
    let mut meta = Metadata::default();
    if let Some(title) = node.text_of("title") {
        meta.title = title;
    }
    if let Some(title) = node
        .text_of("originaltitle")
        .or_else(|| node.text_of("originalTitle"))
    {
        meta.original_title = Some(title);
    }
    if let Some(year) = node
        .text_of("year")
        .and_then(|value| value.parse::<u32>().ok())
    {
        meta.year = Some(year);
    }
    if let Some(plot) = node.text_of("plot").or_else(|| node.text_of("summary")) {
        meta.plot = Some(plot);
    }
    if let Some(tagline) = node.text_of("tagline") {
        meta.tagline = Some(tagline);
    }
    for genre in node.find_all("genre") {
        let value = genre.text.trim();
        if !value.is_empty() && !meta.genre.iter().any(|existing| existing == value) {
            meta.genre.push(value.to_string());
        }
    }
    if let Some(studio) = node.text_of("studio") {
        meta.studio = Some(studio);
    }
    for director in node.find_all("director") {
        let value = director.text.trim();
        if !value.is_empty() && !meta.director.iter().any(|existing| existing == value) {
            meta.director.push(value.to_string());
        }
    }
    for actor in node
        .find_all("actor")
        .into_iter()
        .chain(node.find_all("Role"))
    {
        let name = actor
            .find("name")
            .map(|node| node.text.trim().to_string())
            .unwrap_or_default();
        if name.is_empty() {
            continue;
        }
        let role = actor
            .find("role")
            .map(|node| node.text.trim().to_string())
            .filter(|role| !role.is_empty());
        meta.actors.push((name, role));
    }
    let nested_rating = node.find("ratings").and_then(|ratings| {
        let ratings = ratings.find_all("rating");
        ratings
            .iter()
            .copied()
            .find(|rating| {
                rating.attributes.iter().any(|(key, value)| {
                    key == "default" && (value == "1" || value.eq_ignore_ascii_case("true"))
                })
            })
            .or_else(|| ratings.first().copied())
            .and_then(|rating| rating.text_of("value"))
    });
    if let Some(rating) = node
        .text_of("rating")
        .or(nested_rating)
        .or_else(|| node.text_of("value"))
        .and_then(|value| value.parse::<f64>().ok())
    {
        meta.rating = rating.is_finite().then_some(rating);
    }
    if let Some(premiered) = node
        .text_of("premiered")
        .or_else(|| node.text_of("firstaired"))
        .or_else(|| node.text_of("originally_available_at"))
    {
        meta.premiered = Some(premiered);
    }
    if let Some(mpaa) = node
        .text_of("mpaa")
        .or_else(|| node.text_of("content_rating"))
    {
        meta.mpaa = Some(mpaa);
    }
    if let Some(showtitle) = node.text_of("showtitle").or_else(|| node.text_of("show")) {
        meta.showtitle = Some(showtitle);
    }
    if let Some(season) = node
        .text_of("season")
        .and_then(|value| value.parse::<u32>().ok())
    {
        meta.season = Some(season);
    }
    if let Some(episode) = node
        .text_of("episode")
        .and_then(|value| value.parse::<u32>().ok())
    {
        meta.episode = Some(episode);
    }
    meta
}

fn apply_overrides(meta: &mut Metadata, overrides: &Metadata) {
    if !overrides.title.is_empty() {
        meta.title = overrides.title.clone();
    }
    if overrides.original_title.is_some() {
        meta.original_title = overrides.original_title.clone();
    }
    if overrides.year.is_some() {
        meta.year = overrides.year;
    }
    if overrides.plot.is_some() {
        meta.plot = overrides.plot.clone();
    }
    if overrides.tagline.is_some() {
        meta.tagline = overrides.tagline.clone();
    }
    if !overrides.genre.is_empty() {
        meta.genre = overrides.genre.clone();
    }
    if overrides.studio.is_some() {
        meta.studio = overrides.studio.clone();
    }
    if !overrides.director.is_empty() {
        meta.director = overrides.director.clone();
    }
    if !overrides.actors.is_empty() {
        meta.actors = overrides.actors.clone();
    }
    if overrides.rating.is_some() {
        meta.rating = overrides.rating;
    }
    if overrides.premiered.is_some() {
        meta.premiered = overrides.premiered.clone();
    }
    if overrides.mpaa.is_some() {
        meta.mpaa = overrides.mpaa.clone();
    }
    if overrides.showtitle.is_some() {
        meta.showtitle = overrides.showtitle.clone();
    }
    if overrides.season.is_some() {
        meta.season = overrides.season;
    }
    if overrides.episode.is_some() {
        meta.episode = overrides.episode;
    }
}

fn overrides_from_fields(fields: &Map<String, Value>) -> R<Metadata> {
    let mut meta = Metadata::default();
    if let Some(title) = text(fields, "title")? {
        meta.title = title;
    }
    if let Some(year) = integer(fields, "year")? {
        meta.year = Some(year as u32);
    }
    if let Some(plot) = text(fields, "plot")? {
        meta.plot = Some(plot);
    }
    if let Some(genre) = text(fields, "genre")? {
        meta.genre = split_list(&genre);
    }
    if let Some(studio) = text(fields, "studio")? {
        meta.studio = Some(studio);
    }
    if let Some(director) = text(fields, "director")? {
        meta.director = split_list(&director);
    }
    if let Some(actors) = text(fields, "actors")? {
        meta.actors = split_list(&actors)
            .into_iter()
            .map(|name| (name, None))
            .collect();
    }
    if let Some(rating) = number(fields, "rating")? {
        meta.rating = Some(rating);
    }
    if let Some(showtitle) = text(fields, "showtitle")? {
        meta.showtitle = Some(showtitle);
    }
    if let Some(season) = integer(fields, "season")? {
        meta.season = Some(season as u32);
    }
    if let Some(episode) = integer(fields, "episode")? {
        meta.episode = Some(episode as u32);
    }
    Ok(meta)
}

fn resolve_metadata(item: &ScanItem, overrides: &Metadata) -> R<Metadata> {
    let mut meta = Metadata {
        title: item.derived.title.clone(),
        year: item.derived.year,
        showtitle: item.derived.showtitle.clone(),
        season: item.derived.season,
        episode: item.derived.episode,
        ..Metadata::default()
    };
    if let Some(path) = &item.nfo {
        let document =
            parse_xml(&read_file(path)?).map_err(|e| format!("{}: {e}", path.display()))?;
        let from_nfo = metadata_from_nfo(&document);
        apply_overrides(&mut meta, &from_nfo);
    }
    apply_overrides(&mut meta, overrides);
    if meta.title.is_empty() {
        meta.title = item
            .path
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_default();
    }
    Ok(meta)
}

// ---------------------------------------------------------------------------
// Naming templates
// ---------------------------------------------------------------------------

fn template_values(meta: &Metadata, kind: &str, target: &str) -> BTreeMap<String, String> {
    let mut values = BTreeMap::new();
    values.insert("title".into(), meta.title.clone());
    values.insert(
        "year".into(),
        meta.year.map(|year| year.to_string()).unwrap_or_default(),
    );
    values.insert(
        "showtitle".into(),
        meta.showtitle.clone().unwrap_or_else(|| meta.title.clone()),
    );
    values.insert(
        "season".into(),
        meta.season
            .map(|season| season.to_string())
            .unwrap_or_default(),
    );
    values.insert(
        "episode".into(),
        meta.episode
            .map(|episode| episode.to_string())
            .unwrap_or_default(),
    );
    values.insert("kind".into(), kind.to_string());
    values.insert("target".into(), target.to_string());
    values
}

fn tidy_name(rendered: &str) -> String {
    let mut out = String::with_capacity(rendered.len());
    let mut previous_space = true;
    for character in rendered.chars() {
        if character.is_whitespace() {
            if !previous_space {
                out.push(' ');
            }
            previous_space = true;
            continue;
        }
        out.push(character);
        previous_space = false;
    }
    let trimmed = out.trim().to_string();
    trimmed
        .replace(" ()", "")
        .replace("[]", "")
        .replace(" (-)", "")
        .trim()
        .to_string()
}

/// Expands `{name}` and `{name:width}` placeholders. A key the renderer does
/// not know is an error, so a mistyped template fails loudly instead of
/// exporting a silently wrong name.
fn render_template(template: &str, values: &BTreeMap<String, String>) -> R<String> {
    let mut out = String::with_capacity(template.len());
    let mut cursor = 0;
    let bytes = template.as_bytes();
    while cursor < bytes.len() {
        if bytes[cursor] != b'{' {
            out.push(template[cursor..].chars().next().expect("a character"));
            cursor += template[cursor..]
                .chars()
                .next()
                .expect("a character")
                .len_utf8();
            continue;
        }
        let close = template[cursor..]
            .find('}')
            .ok_or_else(|| format!("The template {template:?} has an unclosed placeholder"))?
            + cursor;
        let body = &template[cursor + 1..close];
        let (key, width) = match body.split_once(':') {
            Some((key, width)) => (key, Some(width)),
            None => (body, None),
        };
        let value = values
            .get(key)
            .ok_or_else(|| format!("The template {template:?} names the unknown key {key:?}"))?;
        // Only literal template separators may create subdirectories.
        let mut rendered = value.replace(['\\', '/', ':', '*', '?', '"', '<', '>', '|'], "_");
        if let Some(width) = width {
            let width: usize = width
                .parse()
                .map_err(|_| format!("The template {template:?} has a malformed width"))?;
            // A placeholder is always one component. A path cannot contain
            // more UTF-16 units than the platform path representation.
            #[cfg(windows)]
            if width > u16::MAX as usize / 2 {
                return Err("Template exceeds the system path representation".into());
            }
            crate::parse_budget::ParseBudget::system().check(width)?;
            if rendered.len() < width {
                rendered = format!("{}{rendered}", "0".repeat(width - rendered.len()));
            }
        }
        out.push_str(&rendered);
        cursor = close + 1;
    }
    Ok(tidy_name(&out))
}

fn default_templates(target: &str) -> BTreeMap<String, String> {
    let mut values = BTreeMap::new();
    let (movie_nfo, show_nfo) = match target {
        "kodi" => ("movie.nfo", "tvshow.nfo"),
        _ => ("{title}.nfo", "tvshow.nfo"),
    };
    values.insert("movie_folder_template".into(), "{title} ({year})".into());
    values.insert("show_folder_template".into(), "{showtitle}".into());
    values.insert("season_folder_template".into(), "Season {season:02}".into());
    values.insert("movie_nfo_template".into(), movie_nfo.into());
    values.insert("show_nfo_template".into(), show_nfo.into());
    values.insert(
        "episode_nfo_template".into(),
        "{showtitle} - S{season:02}E{episode:02}.nfo".into(),
    );
    values.insert("poster_name".into(), "poster".into());
    values.insert("fanart_name".into(), "fanart".into());
    values.insert("banner_name".into(), "banner".into());
    values
}

fn template_field(
    fields: &Map<String, Value>,
    key: &str,
    defaults: &BTreeMap<String, String>,
) -> R<String> {
    Ok(text(fields, key)?
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| {
            defaults
                .get(key)
                .cloned()
                .unwrap_or_else(|| key.to_string())
        }))
}

// ---------------------------------------------------------------------------
// NFO documents
// ---------------------------------------------------------------------------

fn repeated(node: &mut XmlNode, name: &str, values: &[String]) {
    for value in values {
        node.child(name).set_text(value);
    }
}

fn build_movie_document(target: &str, meta: &Metadata, art: &BTreeMap<String, String>) -> XmlNode {
    let plex = target == "plex";
    let mut root = XmlNode::new(if plex { "Movie" } else { "movie" });
    root.child("title").set_text(&meta.title);
    if let Some(original) = &meta.original_title {
        root.child(if plex {
            "originalTitle"
        } else {
            "originaltitle"
        })
        .set_text(original);
    }
    if let Some(year) = meta.year {
        root.child("year").set_text(&year.to_string());
    }
    let plot = meta.plot.clone().or_else(|| meta.tagline.clone());
    if let Some(plot) = &plot {
        root.child(if plex { "summary" } else { "plot" })
            .set_text(plot);
    }
    if let Some(tagline) = &meta.tagline {
        root.child("tagline").set_text(tagline);
    }
    if let Some(studio) = &meta.studio {
        root.child("studio").set_text(studio);
    }
    repeated(&mut root, "genre", &meta.genre);
    repeated(&mut root, "director", &meta.director);
    for (name, role) in &meta.actors {
        let actor = root.child(if plex { "Role" } else { "actor" });
        actor.child("name").set_text(name);
        if let Some(role) = role {
            actor.child("role").set_text(role);
        }
    }
    if let Some(rating) = meta.rating {
        root.child("rating").set_text(&format_rating(rating));
    }
    if let Some(premiered) = &meta.premiered {
        root.child(if plex {
            "originally_available_at"
        } else {
            "premiered"
        })
        .set_text(premiered);
    }
    if let Some(mpaa) = &meta.mpaa {
        root.child(if plex { "content_rating" } else { "mpaa" })
            .set_text(mpaa);
    }
    if !plex {
        for (role, path) in art {
            let name = path;
            match role.as_str() {
                "poster" => {
                    root.child("thumb").attr("aspect", "poster").set_text(&name);
                }
                "fanart" => {
                    root.child("fanart").set_text(&name);
                }
                "banner" => {
                    root.child("banner").set_text(&name);
                }
                _ => {}
            }
        }
    }
    root
}

fn build_episode_document(target: &str, meta: &Metadata) -> XmlNode {
    let plex = target == "plex";
    let mut root = XmlNode::new(if plex { "Episode" } else { "episodedetails" });
    root.child("title").set_text(&meta.title);
    let show = meta.showtitle.clone().unwrap_or_else(|| meta.title.clone());
    root.child(if plex { "show" } else { "showtitle" })
        .set_text(&show);
    if let Some(season) = meta.season {
        root.child("season").set_text(&season.to_string());
    }
    if let Some(episode) = meta.episode {
        root.child("episode").set_text(&episode.to_string());
    }
    if let Some(year) = meta.year {
        root.child("year").set_text(&year.to_string());
    }
    if let Some(plot) = &meta.plot {
        root.child(if plex { "summary" } else { "plot" })
            .set_text(plot);
    }
    repeated(&mut root, "genre", &meta.genre);
    repeated(&mut root, "director", &meta.director);
    if let Some(rating) = meta.rating {
        root.child("rating").set_text(&format_rating(rating));
    }
    if let Some(premiered) = &meta.premiered {
        root.child(if plex {
            "originally_available_at"
        } else {
            "firstaired"
        })
        .set_text(premiered);
    }
    root
}

fn build_show_document(target: &str, meta: &Metadata, art: &BTreeMap<String, String>) -> XmlNode {
    let plex = target == "plex";
    let mut root = XmlNode::new(if plex { "TVShow" } else { "tvshow" });
    // A show document always describes the show, never the episode that
    // carried it here, so the show title wins over the derived episode title.
    let show_title = meta.showtitle.clone().unwrap_or_else(|| meta.title.clone());
    root.child("title").set_text(&show_title);
    if let Some(plot) = &meta.plot {
        root.child(if plex { "summary" } else { "plot" })
            .set_text(plot);
    }
    if let Some(studio) = &meta.studio {
        root.child("studio").set_text(studio);
    }
    repeated(&mut root, "genre", &meta.genre);
    if let Some(rating) = meta.rating {
        root.child("rating").set_text(&format_rating(rating));
    }
    if let Some(premiered) = &meta.premiered {
        root.child(if plex {
            "originally_available_at"
        } else {
            "premiered"
        })
        .set_text(premiered);
    }
    if let Some(mpaa) = &meta.mpaa {
        root.child(if plex { "content_rating" } else { "mpaa" })
            .set_text(mpaa);
    }
    if !plex {
        for (role, path) in art {
            let name = path;
            match role.as_str() {
                "poster" => {
                    root.child("thumb").attr("aspect", "poster").set_text(&name);
                }
                "fanart" => {
                    root.child("fanart").set_text(&name);
                }
                "banner" => {
                    root.child("banner").set_text(&name);
                }
                _ => {}
            }
        }
    }
    root
}

fn format_rating(rating: f64) -> String {
    rating.to_string()
}

fn node_to_json(node: &XmlNode) -> Value {
    json!({
        "name": node.name,
        "attributes": node.attributes.iter().map(|(key, value)| json!({"key": key, "value": value})).collect::<Vec<_>>(),
        "text": node.text,
        "children": node.children.iter().map(node_to_json).collect::<Vec<_>>(),
    })
}

// ---------------------------------------------------------------------------
// Path safety, collisions and writing
// ---------------------------------------------------------------------------

fn canonical_of(path: &Path) -> R<PathBuf> {
    std::fs::canonicalize(path)
        .map_err(|error| format!("{} could not be resolved: {error}", path.display()))
}

fn link(meta: &std::fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Directory junctions are reparse points too.
        meta.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    meta.is_symlink()
}

fn inspect(path: &Path) -> R<Option<std::fs::Metadata>> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if link(&meta) => Err(format!("The library path {} is a link", path.display())),
        Ok(meta) => Ok(Some(meta)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("Cannot inspect {}: {e}", path.display())),
    }
}

// Check even the last component, including dangling links. No directories
// need to exist for a dry run. Treat template syntax consistently on all hosts.
pub fn safe_child(root: &Path, relative: &Path) -> R<PathBuf> {
    if relative.as_os_str().is_empty() {
        return Err("Empty library path".into());
    }
    let mut joined = root.to_path_buf();
    for component in relative.components() {
        match component {
            Component::Normal(part) => {
                let name = part.to_string_lossy();
                let base = name
                    .split('.')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_uppercase();
                if name.contains([':', '\\', '*', '?', '"', '<', '>', '|'])
                    || name.ends_with(['.', ' '])
                    || matches!(
                        base.as_str(),
                        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
                    )
                    || (base.len() == 4
                        && (base.starts_with("COM") || base.starts_with("LPT"))
                        && base.as_bytes()[3].is_ascii_digit())
                {
                    return Err(format!("Invalid library path component {name:?}"));
                }
                joined.push(part);
                inspect(&joined)?;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(format!(
                    "The library path {} escapes the root",
                    relative.display()
                ))
            }
            _ => {
                return Err(format!(
                    "The library path {} is absolute",
                    relative.display()
                ))
            }
        }
    }
    if joined == root {
        return Err("Empty library path".into());
    }
    Ok(joined)
}

fn path_key(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        PathBuf::from(path.to_string_lossy().to_lowercase())
    }
    #[cfg(not(windows))]
    {
        path.to_owned()
    }
}

type Claims = BTreeSet<PathBuf>;

fn resolve_destination(
    destination: &Path,
    policy: &str,
    claimed: &mut Claims,
) -> R<(PathBuf, &'static str)> {
    let key = path_key(destination);
    if key
        .ancestors()
        .skip(1)
        .any(|parent| claimed.contains(parent))
    {
        return Err(format!(
            "A planned file blocks the directory for {}",
            destination.display()
        ));
    }
    let planned_dir = |path: &Path, claims: &Claims| {
        use std::ops::Bound::{Excluded, Unbounded};
        claims
            .range::<Path, _>((Excluded(path), Unbounded))
            .next()
            .is_some_and(|file| file.starts_with(path))
    };
    let existing = inspect(destination)?;
    let directory = planned_dir(&key, claimed);
    if existing.is_none() && !directory && claimed.insert(key.clone()) {
        return Ok((destination.to_owned(), "write"));
    }
    match policy {
        "skip" if !directory && !existing.is_some_and(|m| !m.is_file()) => {
            return Ok((destination.to_owned(), "skip"))
        }
        "overwrite" if !claimed.contains(&key) && destination.is_file() => {
            claimed.insert(key);
            return Ok((destination.to_owned(), "overwrite"));
        }
        "rename" => {}
        "fail" => {
            return Err(format!(
                "{} already exists and the collision policy is fail",
                destination.display()
            ))
        }
        _ => {
            return Err(format!(
                "Cannot replace a directory or a second planned output at {}",
                destination.display()
            ))
        }
    }
    let stem = destination
        .file_stem()
        .ok_or("Missing output name")?
        .to_string_lossy();
    let extension = destination
        .extension()
        .map(|s| format!(".{}", s.to_string_lossy()))
        .unwrap_or_default();
    let mut counter = 1u64;
    loop {
        let candidate = destination.with_file_name(format!("{stem} ({counter}){extension}"));
        let candidate_key = path_key(&candidate);
        if inspect(&candidate)?.is_none()
            && !planned_dir(&candidate_key, claimed)
            && claimed.insert(candidate_key)
        {
            return Ok((candidate, "rename"));
        }
        counter = counter
            .checked_add(1)
            .ok_or("Exhausted file name counter")?;
    }
}

fn publish(path: &Path, replace: bool, build: impl FnOnce(&mut std::fs::File) -> R<()>) -> R<()> {
    let parent = path.parent().ok_or("Missing output directory")?;
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
    let (tmp, mut file) = loop {
        let nonce = getrandom::u64().map_err(|e| e.to_string())?;
        let tmp = parent.join(format!(".library-{nonce:016x}.tmp"));
        match std::fs::File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("Cannot stage {}: {e}", path.display())),
        }
    };
    let result = build(&mut file).and_then(|_| file.sync_all().map_err(|e| e.to_string()));
    drop(file);
    let result = result.and_then(|_| {
        // Never replace a file that appeared after planning a new destination.
        if replace {
            std::fs::rename(&tmp, path)
        } else {
            match std::fs::hard_link(&tmp, path) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(e),
                Err(_) => {
                    // Removable volumes need not implement hard links.
                    let mut dst = std::fs::File::create_new(path).map_err(|e| e.to_string())?;
                    let result = std::fs::File::open(&tmp)
                        .and_then(|mut src| std::io::copy(&mut src, &mut dst))
                        .and_then(|_| dst.sync_all());
                    if result.is_err() {
                        drop(dst);
                        let _ = std::fs::remove_file(path);
                    }
                    result
                }
            }
        }
        .map_err(|e| format!("Cannot publish {}: {e}", path.display()))
    });
    if !replace || result.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    result
}

fn write_file(path: &Path, bytes: &[u8], replace: bool) -> R<()> {
    publish(path, replace, |file| {
        file.write_all(bytes).map_err(|e| e.to_string())
    })
}

/// Work in source order in batches sized to the usable CPU topology. The
/// consumer publishes a batch before retaining more pictures from the next.
fn parallel_map<'a, T: Sync, O: Send + 'a, F>(
    items: &'a [T],
    workers: i64,
    work: F,
) -> impl Iterator<Item = R<O>> + 'a
where
    F: Fn(usize, &T) -> R<O> + Sync + 'a,
{
    let cores = crate::memory_budget::host_cpu_cores();
    let width = if workers == 0 {
        cores
    } else {
        (workers as usize).clamp(1, cores)
    };
    items
        .chunks(width)
        .enumerate()
        .flat_map(move |(batch, chunk)| {
            if chunk.len() == 1 {
                return vec![work(batch * width, &chunk[0])];
            }
            let work = &work;
            std::thread::scope(|scope| {
                let mut tasks = Vec::with_capacity(chunk.len());
                for (offset, item) in chunk.iter().enumerate().skip(1) {
                    let run = move || work(batch * width + offset, item);
                    // If the OS cannot start another thread, run just that item here.
                    tasks.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, run)
                            .map_err(|_| run()),
                    );
                }
                let mut results = vec![work(batch * width, &chunk[0])];
                for task in tasks {
                    results.push(match task {
                        Ok(handle) => handle
                            .join()
                            .unwrap_or_else(|_| Err("Library worker failed".into())),
                        Err(result) => result,
                    });
                }
                results
            })
        })
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

fn scan_item_json(item: &ScanItem) -> Value {
    let mut entry = json!({
        "path": item.path.display().to_string(),
        "kind": item.kind,
        "title": item.derived.title,
    });
    if let Some(year) = item.derived.year {
        entry["year"] = json!(year);
    }
    if let Some(showtitle) = &item.derived.showtitle {
        entry["showtitle"] = json!(showtitle);
    }
    if let Some(season) = item.derived.season {
        entry["season"] = json!(season);
    }
    if let Some(episode) = item.derived.episode {
        entry["episode"] = json!(episode);
    }
    if let Some(structure) = item.structure {
        entry["disc_structure"] = json!(structure);
    }
    if let Some(path) = &item.nfo {
        entry["nfo"] = json!(path.display().to_string());
    }
    if !item.art.is_empty() {
        entry["art"] = json!(item
            .art
            .iter()
            .map(|(role, path)| json!({"role": role, "path": path.display().to_string()}))
            .collect::<Vec<_>>());
    }
    entry
}

fn require_path(fields: &Map<String, Value>, key: &str) -> R<PathBuf> {
    text(fields, key)?
        .map(PathBuf::from)
        .ok_or_else(|| format!("The library export {key:?} field is required"))
}

fn run_scan(fields: &Map<String, Value>) -> R<Value> {
    let root = text(fields, "root")?
        .or(text(fields, "source")?)
        .map(PathBuf::from)
        .ok_or("The library export root or source field is required")?;
    let wanted = kinds(fields)?;
    let workers = integer(fields, "workers")?.unwrap_or(0);
    let base = text(fields, "source")?
        .map(PathBuf::from)
        .unwrap_or_else(|| root.clone());
    let items = walk_library(&base, &wanted, false)?;
    let reported = parallel_map(&items, workers, |_index, item| {
        let cover = cover_of(&item.path).map_err(|e| format!("{}: {e}", item.path.display()))?;
        let mut entry = scan_item_json(item);
        if let Some(cover) = &cover {
            entry["cover"] = cover.summary();
        }
        Ok(entry)
    });
    let mut entries = Vec::new();
    let mut failures = Vec::new();
    for result in reported {
        match result {
            Ok(entry) => entries.push(entry),
            Err(error) => failures.push(error),
        }
    }
    Ok(json!({
        "operation": "library_export",
        "action": "scan",
        "root": root.display().to_string(),
        "kinds": wanted,
        "items": entries,
        "count": entries.len(),
        "success": failures.is_empty(),
        "errors": failures,
    }))
}

fn run_read(fields: &Map<String, Value>) -> R<Value> {
    let source = text(fields, "source")?
        .or(text(fields, "root")?)
        .map(PathBuf::from)
        .ok_or("The library export read needs a source or a root")?;
    let workers = integer(fields, "workers")?.unwrap_or(0);
    let folder = source.is_dir();
    let mut paths: Vec<PathBuf> = Vec::new();
    if folder {
        collect_nfo_files(&source, &mut paths)?;
    } else {
        paths.push(source);
    }
    paths.sort();
    let mut documents = Vec::new();
    let mut errors = Vec::new();
    for result in parallel_map(&paths, workers, |_, path| {
        let bytes = read_file(path)?;
        let document = parse_xml(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(json!({"path":path, "bytes":bytes.len(), "document":node_to_json(&document)}))
    }) {
        match result {
            Ok(document) => documents.push(document),
            Err(error) if folder => errors.push(error),
            Err(error) => return Err(error),
        }
    }
    Ok(json!({
        "operation": "library_export",
        "action": "read",
        "documents": documents,
        "count": documents.len(),
        "success": errors.is_empty(),
        "errors": errors,
    }))
}

fn collect_nfo_files(folder: &Path, out: &mut Vec<PathBuf>) -> R<()> {
    let metadata = std::fs::metadata(folder)
        .map_err(|error| format!("{} could not be read: {error}", folder.display()))?;
    if !metadata.is_dir() {
        out.push(folder.to_path_buf());
        return Ok(());
    }
    let mut queue = vec![folder.to_path_buf()];
    while let Some(current) = queue.pop() {
        for path in children(&current)? {
            if path.is_dir() {
                queue.push(path);
            } else if extension_of(&path) == NFO_EXTENSION {
                out.push(path);
            }
        }
    }
    Ok(())
}

fn run_extract_art(fields: &Map<String, Value>) -> R<Value> {
    let root = text(fields, "root")?;
    let source = text(fields, "source")?;
    let output = text(fields, "output")?;
    let policy = choice(fields, "collision", &COLLISIONS, "rename")?;
    let workers = integer(fields, "workers")?.unwrap_or(0);
    let base = if let Some(source) = source {
        PathBuf::from(source)
    } else if let Some(root) = root {
        PathBuf::from(root)
    } else {
        return Err("The library export extract needs a source or a root".into());
    };
    let items = walk_library(&base, &[], true)?;
    if items.is_empty() && base.is_file() {
        return Err(format!("{} is not a supported media file", base.display()));
    }
    let destination = output.map(PathBuf::from);
    let mut claimed = Claims::new();
    let mut written = Vec::new();
    let mut skipped = 0;
    let mut errors = Vec::new();
    // Read independently, but allocate output names in source order.
    let covers = parallel_map(&items, workers, |_, item| cover_of(&item.path));
    for (item, result) in items.iter().zip(covers) {
        let extract = || -> R<Option<Value>> {
            let Some(cover) = result? else {
                return Ok(None);
            };
            let stem = item
                .path
                .file_stem()
                .ok_or("Missing media name")?
                .to_string_lossy();
            let folder = destination
                .as_deref()
                .unwrap_or_else(|| item.path.parent().unwrap_or(Path::new(".")));
            let target = safe_child(
                folder,
                Path::new(&format!("{stem}-poster.{}", cover.extension())),
            )?;
            let (target, action) = resolve_destination(&target, &policy, &mut claimed)?;
            if action == "skip" {
                return Ok(None);
            }
            if let Err(error) = write_file(&target, &cover.bytes, action == "overwrite") {
                claimed.remove(&path_key(&target));
                return Err(error);
            }
            Ok(Some(
                json!({"path":item.path, "written":target, "bytes":cover.bytes.len(),
                "format":cover.mime, "action":action}),
            ))
        };
        match extract() {
            Ok(Some(entry)) => written.push(entry),
            Ok(None) => skipped += 1,
            Err(e) => errors.push(format!("{}: {e}", item.path.display())),
        }
    }
    Ok(json!({
        "operation":"library_export", "action":"extract_art", "written":written.len(),
        "skipped":skipped, "files":written, "success":errors.is_empty(), "errors":errors,
    }))
}

fn run_embed_art(fields: &Map<String, Value>) -> R<Value> {
    let source = require_path(fields, "source")?;
    let art = text(fields, "art")?;
    let output = text(fields, "output")?;
    let metadata = std::fs::metadata(&source)
        .map_err(|error| format!("{} could not be read: {error}", source.display()))?;
    if !metadata.is_file() {
        return Err(format!("{} is not a file", source.display()));
    }
    let cover = if let Some(ref art) = art {
        Cover::picture(read_file(Path::new(&art))?)?
    } else {
        cover_of(&source)?.ok_or_else(|| {
            format!(
                "{} holds no embedded cover and no art file was named",
                source.display()
            )
        })?
    };
    let target = match output {
        Some(output) => PathBuf::from(output),
        None => source.clone(),
    };
    let replace = inspect(&target)?.is_some();
    if replace {
        if let Some(art) = art {
            if canonical_of(Path::new(&art))? == canonical_of(&target)? {
                return Err("The output cannot replace the artwork file".into());
            }
        }
    }
    plan_embedding(&source, &cover)?.publish(&target, replace)?;
    Ok(json!({
        "operation": "library_export",
        "action": "embed_art",
        "source": source.display().to_string(),
        "target": target.display().to_string(),
        "format": cover.mime,
        "bytes": cover.bytes.len(),
        "width": cover.width,
        "height": cover.height,
    }))
}

struct MediaEdit {
    file: std::fs::File,
    len: usize,
    edits: Vec<Edit>,
    size: usize,
}

impl MediaEdit {
    fn publish(mut self, target: &Path, replace: bool) -> R<()> {
        publish(target, replace, |out| {
            copy_edits(&mut self.file, out, self.len, &self.edits)?;
            if out.stream_position().map_err(|e| e.to_string())? != self.size as u64 {
                return Err("The staged output length differs from the edit plan".into());
            }
            Ok(())
        })
    }
}

fn plan_embedding(source: &Path, cover: &Cover) -> R<MediaEdit> {
    let mut file = std::fs::File::open(source).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
    let edits = match extension_of(source).as_str() {
        "mkv" | "mka" | "webm" => mkv_edits(
            segment(&mut file, len, true)?,
            cover,
            &format!("cover.{}", cover.extension()),
        )?,
        "flac" => {
            let header = flac_header(&mut file, len)?;
            vec![(0, header.len(), flac_embed(&header, cover)?)]
        }
        "mp4" | "mov" | "m4v" | "m4a" | "m4b" | "qt" | "alac" | "mp4v" => {
            let (start, end) = movie_span(&mut file, len)?;
            let movie = range(&mut file, start, end)?;
            vec![(start, end, mp4_movie(&movie, end as u64, cover)?)]
        }
        other => {
            return Err(format!(
                "The file extension {other:?} carries no cover art slot"
            ))
        }
    };
    let mut size = len;
    for (start, end, new) in &edits {
        size = size - (end - start) + new.len();
    }
    Ok(MediaEdit {
        file,
        len,
        edits,
        size,
    })
}

fn run_export(fields: &Map<String, Value>) -> R<Value> {
    let root = require_path(fields, "root")?;
    let target = choice(fields, "target", &TARGETS, "kodi")?;
    let policy = choice(fields, "collision", &COLLISIONS, "rename")?;
    let dry_run = boolean(fields, "dry_run")?.unwrap_or(false);
    let embed = boolean(fields, "embed")?.unwrap_or(false);
    let xml_indent = boolean(fields, "xml_indent")?.unwrap_or(true);
    let workers = integer(fields, "workers")?.unwrap_or(0);
    let wanted = kinds(fields)?;
    let overrides = overrides_from_fields(fields)?;
    let source = text(fields, "source")?;
    let output = text(fields, "output")?.map(PathBuf::from);

    let defaults = default_templates(&target);
    let template = |key| template_field(fields, key, &defaults);
    let movie_folder = template("movie_folder_template")?;
    let show_folder = template("show_folder_template")?;
    let season_folder = template("season_folder_template")?;
    let movie_nfo = template("movie_nfo_template")?;
    let show_nfo = template("show_nfo_template")?;
    let episode_nfo = template("episode_nfo_template")?;
    let art_names = [
        ("poster", template("poster_name")?),
        ("fanart", template("fanart_name")?),
        ("banner", template("banner_name")?),
    ];
    let base = source.as_deref().map(Path::new).unwrap_or(&root);
    if source.is_some()
        && (!base.exists() || !canonical_of(base)?.starts_with(canonical_of(&root)?))
    {
        return Err(format!(
            "{} holds no media of the selected kinds under the root",
            base.display()
        ));
    }
    let items = walk_library(base, &wanted, false)?;
    if source.is_some() && items.is_empty() {
        return Err(format!(
            "{} holds no media of the selected kinds",
            base.display()
        ));
    }
    let export_root = output.unwrap_or_else(|| root.clone());
    if inspect(&export_root)?.is_some_and(|m| !m.is_dir()) {
        return Err(format!("{} is not a directory", export_root.display()));
    }
    let prepared = parallel_map(&items, workers, |_, item| {
        let meta = resolve_metadata(item, &overrides)?;
        let mut art = BTreeMap::new();
        for (role, path) in &item.art {
            art.insert(role.clone(), Cover::picture(read_file(path)?)?);
        }
        if !art.contains_key("poster") {
            if let Some(cover) = cover_of(&item.path)? {
                art.insert("poster".into(), cover);
            }
        }
        Ok((meta, art))
    });

    let mut claimed = Claims::new();
    let mut shows = BTreeSet::new();
    let mut reports = Vec::new();
    let mut all_errors = Vec::new();
    let (mut written, mut skipped, mut planned) = (0usize, 0usize, 0usize);
    for (item, result) in items.iter().zip(prepared) {
        let mut writes = Vec::new();
        let mut errors = Vec::new();
        let mut title = item.derived.title.clone();
        // Only published (or successfully previewed) paths survive a failed item.
        let mut reservations = BTreeSet::new();
        let operation = (|| -> R<()> {
            let (meta, art) = result?;
            title.clone_from(&meta.title);
            let values = template_values(&meta, &item.kind, &target);
            let render = |pattern: &str| render_template(pattern, &values);
            let episode = item.kind == "episode";
            let folder = PathBuf::from(render(if episode { &show_folder } else { &movie_folder })?);
            let nfo = folder.join(render(if episode { &show_nfo } else { &movie_nfo })?);
            safe_child(&export_root, &nfo)?;
            let show_key = (path_key(&nfo), values["showtitle"].clone());
            let shared = episode && shows.contains(&show_key);
            let mut pending = Vec::new();
            let mut reserve =
                |relative: &Path, kind: &'static str, bytes: Vec<u8>, note: String| -> R<PathBuf> {
                    if kind == "nfo" && extension_of(relative) != NFO_EXTENSION {
                        return Err("A metadata template must produce an .nfo file".into());
                    }
                    let path = safe_child(&export_root, relative)?;
                    let (path, action) = resolve_destination(&path, &policy, &mut claimed)?;
                    if action != "skip" {
                        reservations.insert(path_key(&path));
                    }
                    pending.push((path.clone(), action, kind, bytes, note));
                    Ok(path)
                };
            if !shared {
                let mut names = BTreeMap::new();
                for (role, pattern) in &art_names {
                    let Some(picture) = art.get(*role) else {
                        continue;
                    };
                    let relative =
                        folder.join(format!("{}.{}", render(pattern)?, picture.extension()));
                    let path = reserve(
                        &relative,
                        "art",
                        picture.bytes.clone(),
                        format!("{role} art"),
                    )?;
                    let parent = export_root.join(nfo.parent().unwrap_or(Path::new("")));
                    let relative = path
                        .strip_prefix(parent)
                        .map_err(|_| "The NFO must be able to reference its artwork")?;
                    names.insert(
                        role.to_string(),
                        relative.to_string_lossy().replace('\\', "/"),
                    );
                }
                let document = if episode {
                    build_show_document(&target, &meta, &names)
                } else {
                    build_movie_document(&target, &meta, &names)
                };
                let note = if episode { "show" } else { &item.kind };
                reserve(
                    &nfo,
                    "nfo",
                    write_xml(&document, xml_indent, true).into_bytes(),
                    format!("{note} metadata"),
                )?;
            }
            if episode {
                let path = folder
                    .join(render(&season_folder)?)
                    .join(render(&episode_nfo)?);
                let document = build_episode_document(&target, &meta);
                reserve(
                    &path,
                    "nfo",
                    write_xml(&document, xml_indent, true).into_bytes(),
                    "episode metadata".into(),
                )?;
            }
            // Validate the container too, before publishing any of its sidecars.
            let media_edit = if embed && item.path.is_file() {
                art.get("poster")
                    .map(|cover| plan_embedding(&item.path, cover))
                    .transpose()?
            } else {
                None
            };
            for (path, action, kind, bytes, note) in pending {
                if action == "skip" {
                    skipped += 1;
                } else {
                    planned += 1;
                    if !dry_run {
                        write_file(&path, &bytes, action == "overwrite")?;
                        written += 1;
                    }
                    reservations.remove(&path_key(&path));
                }
                writes.push(json!({"path":path,"kind":kind,"action":action,"bytes":bytes.len(),"note":note}));
            }
            if episode {
                shows.insert(show_key);
            }
            if let Some(edit) = media_edit {
                let size = edit.size;
                planned += 1;
                if !dry_run {
                    edit.publish(&item.path, true)?;
                    written += 1;
                }
                writes.push(json!({"path":item.path, "kind":"embed", "action":if dry_run {"plan"} else {"write"},
                    "bytes":size, "note":"embedded cover"}));
            }
            Ok(())
        })();
        if let Err(error) = operation {
            for key in reservations {
                claimed.remove(&key);
            }
            all_errors.push(format!("{}: {error}", item.path.display()));
            errors.push(error);
        }
        reports.push(json!({"path":item.path, "kind":item.kind, "title":title, "writes":writes, "errors":errors}));
    }
    Ok(json!({
        "operation":"library_export", "action":"export", "target":target,
        "dry_run":dry_run, "root":root, "output":export_root, "items":reports.len(),
        "planned":planned, "written":written, "skipped":skipped, "plans":reports,
        "success":all_errors.is_empty(), "errors":all_errors,
    }))
}

/// Runs one library export operation.
pub fn operation(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or("The library export request must be an object")?;
    validate_request_fields(fields)?;
    let action = text(fields, "action")?.unwrap_or_else(|| "scan".to_string());
    match action.as_str() {
        "scan" => run_scan(fields),
        "read" => run_read(fields),
        "export" => run_export(fields),
        "extract_art" => run_extract_art(fields),
        "embed_art" => run_embed_art(fields),
        other => Err(format!("Unknown library export action {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picture_in_movie_metadata_stays_in_its_original_location() {
        let image =
            |pixel| Cover::picture(crate::snapshot_png::encode(3, 2, &[pixel; 6], &[])).unwrap();
        let original = image(0x557799);
        let replacement = image(0x557788);
        let list = iso_box(b"ilst", &mp4_covr_atom(&original, &[]).unwrap());
        let movie = iso_box(b"moov", &iso_full_box(b"meta", 0, 0, &list));
        assert_eq!(mp4_cover(&movie).unwrap().unwrap().bytes, original.bytes);
        let output = mp4_embed(&movie, &replacement).unwrap();
        assert_eq!(
            mp4_cover(&output).unwrap().unwrap().bytes,
            replacement.bytes
        );
        assert!(
            mp4_child(mp4_child(&output, b"moov").unwrap().unwrap(), b"udta")
                .unwrap()
                .is_none()
        );
        assert_eq!(mp4_embed(&output, &replacement).unwrap(), output);
    }

    #[test]
    fn metadata_paths_reject_traversal_and_keep_unicode_and_precision() {
        let text = "<movie><title>Fête / Nuit</title><rating>8.123456789123</rating></movie>";
        let mut bytes = vec![0xfe, 0xff];
        bytes.extend(text.encode_utf16().flat_map(u16::to_be_bytes));
        let metadata = metadata_from_nfo(&parse_xml(&bytes).unwrap());
        let values = template_values(&metadata, "movie", "kodi");
        assert_eq!(render_template("{title}", &values).unwrap(), "Fête _ Nuit");
        assert_eq!(format_rating(metadata.rating.unwrap()), "8.123456789123");
        assert!(safe_child(Path::new("."), Path::new("../outside.nfo")).is_err());
        assert!(render_template("{missing}", &values).is_err());
        bytes.pop();
        assert!(parse_xml(&bytes).is_err());
    }

    #[test]
    fn library_defaults_cannot_supply_a_destination_or_trigger_an_action() {
        for key in ["source", "art", "root", "output", "action"] {
            let mut fields = Map::new();
            fields.insert(key.into(), json!("export"));
            assert!(validate_defaults(&fields).is_err(), "{key}");
        }
        let defaults = json!({"workers":0,"dry_run":true,"kinds":["movie","disc"]});
        validate_defaults(defaults.as_object().unwrap()).unwrap();
        assert!(operation(&json!({"action":"scan","dry_run":true})).is_err());
    }
}
