//! Media library NFO, cover art and media server export.
//!
//! A pure-Rust XML NFO reader and writer for movie, episode and disc metadata,
//! embedded cover-art extraction and embedding for MP4, Matroska and FLAC,
//! configurable folder and file naming templates, and a dry-run, collision-safe
//! export for Kodi, Jellyfin and Plex libraries. Every parameter is supplied by
//! the caller or the settings registry; nothing is pinned to a built-in limit.
//! No third-party engine, no subprocess and no unsafe code.

use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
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
const READ_FIELDS: &[&str] = &["action", "root", "source"];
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
    "1080p", "2160p", "1440p", "720p", "576p", "480p", "360p", "x264", "x265", "h264", "h265",
    "hevc", "avc", "mvc", "vp9", "av1", "webrip", "web-dl", "webdl", "web", "bluray", "blu-ray",
    "brrip", "dvdrip", "remux", "hdrip", "hd-rip", "dvdr", "hdtv", "satrip", "r5", "tc", "ws",
    "dvdscr", "bdscr", "pros", "line", "aac2", "aac", "ac3", "eac3", "dts", "dts-hd", "truehd",
    "atmos", "flac", "opus", "ogg", "mp3", "pcm", "5.1", "7.1", "2.0", "xvid", "divx", "hdr",
    "hdr10", "hdr10plus", "dv", "dolby", "vision", "multi", "dual", "audio", "proper", "repack",
    "extended", "ultimate", "cut", "internal", "german", "english", "readnfo", "UNRATED",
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

fn choice(
    fields: &Map<String, Value>,
    key: &str,
    allowed: &[&str],
    fallback: &str,
) -> R<String> {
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
    let pad = if indent { "  ".repeat(depth) } else { String::new() };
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
            char::from_u32(code).ok_or_else(|| {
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
        while self.pos < self.data.len() && matches!(self.data[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn read_name(&mut self) -> R<String> {
        let start = self.pos;
        while self.pos < self.data.len() {
            let byte = self.data[self.pos];
            if byte.is_ascii_alphanumeric()
                || matches!(byte, b'_' | b'-' | b'.' | b':' | b'[' | b']')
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

    fn parse_element(&mut self) -> R<XmlNode> {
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
                let child = self.parse_element()?;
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
        let node = reader.parse_element()?;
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
    fn summary(&self) -> Value {
        json!({
            "format": self.mime,
            "bytes": self.bytes.len(),
            "width": self.width,
            "height": self.height,
        })
    }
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

/// Reads picture dimensions from a PNG or JPEG header. Other formats report
/// zero, which the formats treat as "unknown" rather than as an error.
fn image_dimensions(bytes: &[u8]) -> (u32, u32) {
    if bytes.len() > 24 && &bytes[1..4] == b"PNG" {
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
            let start_segment = matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF);
            if start_segment {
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

fn mp4_box_end(data: &[u8], start: usize) -> Option<usize> {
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
    if header < 8 || start + header > data.len() {
        return None;
    }
    Some(start + header)
}

fn mp4_box_type(data: &[u8], start: usize) -> Option<[u8; 4]> {
    let mut kind = [0u8; 4];
    kind.copy_from_slice(data.get(start + 4..start + 8)?);
    Some(kind)
}

fn mp4_child_range(data: &[u8], start: usize, end: usize, kind: &[u8; 4]) -> Option<(usize, usize)> {
    let mut cursor = start;
    while cursor + 8 <= end {
        let box_end = mp4_box_end(data, cursor)?;
        if box_end > end {
            return None;
        }
        if mp4_box_type(data, cursor)? == *kind {
            // A `meta` box carries version and flags before its children.
            let body = if &data[cursor + 4..cursor + 8] == b"meta" {
                cursor + 12
            } else {
                cursor + 8
            };
            return Some((body, box_end));
        }
        cursor = box_end;
    }
    None
}

/// Finds the embedded cover in an MP4: `moov > udta > meta > ilst > covr`.
pub fn mp4_cover(data: &[u8]) -> R<Option<Cover>> {
    let mut cursor = 0;
    let mut moov = None;
    while cursor + 8 <= data.len() {
        let Some(end) = mp4_box_end(data, cursor) else {
            break;
        };
        if mp4_box_type(data, cursor) == Some(*b"moov") {
            moov = Some((cursor + 8, end));
            break;
        }
        cursor = end;
    }
    let Some((moov_start, moov_end)) = moov else {
        return Ok(None);
    };
    let Some((udta_start, udta_end)) = mp4_child_range(data, moov_start, moov_end, b"udta") else {
        return Ok(None);
    };
    let Some((meta_start, meta_end)) = mp4_child_range(data, udta_start, udta_end, b"meta") else {
        return Ok(None);
    };
    let Some((ilst_start, ilst_end)) = mp4_child_range(data, meta_start, meta_end, b"ilst") else {
        return Ok(None);
    };
    let Some((covr_start, covr_end)) = mp4_child_range(data, ilst_start, ilst_end, b"covr") else {
        return Ok(None);
    };
    // The covr element holds one data fullbox: version and flags, a type
    // indicator, then the picture bytes.
    let mut item = covr_start;
    let mut picture = None;
    while item + 8 <= covr_end {
        let Some(item_end) = mp4_box_end(data, item) else {
            break;
        };
        if mp4_box_type(data, item) == Some(*b"data") && item_end >= item + 16 {
            picture = Some((item + 16, item_end));
            break;
        }
        item = item_end;
    }
    let Some((data_start, data_end)) = picture else {
        return Ok(None);
    };
    let bytes = data[data_start..data_end].to_vec();
    let mime = image_mime(&bytes)
        .map(|mime| mime.to_string())
        .unwrap_or_else(|| "application/octet-stream".to_string());
    Ok(Some(build_cover(mime, bytes)))
}

fn iso_box(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(kind);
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
        "image/gif" => 15,
        _ => 0,
    }
}

fn mp4_covr_atom(cover: &Cover) -> Vec<u8> {
    // The data fullbox carries version and flags, then a separate four-byte
    // type indicator, then the picture bytes. The reader skips all sixteen
    // header bytes, so the indicator must not be folded into the flags.
    let mut body = Vec::with_capacity(cover.bytes.len() + 4);
    body.extend_from_slice(&mp4_data_indicator(&cover.mime).to_be_bytes());
    body.extend_from_slice(&cover.bytes);
    let data = iso_full_box(b"data", 0, 0, &body);
    iso_box(b"covr", &data)
}

/// Shifts every sample chunk offset in a `moov` body by `delta` bytes so a
/// rewritten file keeps pointing at the right samples. The offset tables sit
/// inside `trak > mdia > minf > stbl`, so the walk descends through the
/// container boxes.
fn mp4_shift_chunk_offsets(body: &mut [u8], delta: i64) -> R<()> {
    let mut cursor = 0;
    while cursor + 8 <= body.len() {
        let size = read_u32_be(body, cursor).ok_or("A moov box is truncated")? as usize;
        if size < 8 || cursor + size > body.len() {
            return Err("A moov box is truncated".into());
        }
        let kind = mp4_box_type(body, cursor).expect("a box type");
        if kind == *b"stco" || kind == *b"co64" {
            // A fullbox: version and flags, then the entry count.
            let count = read_u32_be(body, cursor + 12).ok_or("A chunk offset table is truncated")?;
            let entry = if kind == *b"stco" { 4 } else { 8 };
            for index in 0..count {
                let at = cursor + 16 + (index as usize) * entry;
                if at + entry > cursor + size {
                    return Err("A chunk offset table is truncated".into());
                }
                let current = if kind == *b"stco" {
                    read_u32_be(body, at).ok_or("A chunk offset is truncated")? as i64
                } else {
                    let mut wide = [0u8; 8];
                    wide.copy_from_slice(body.get(at..at + 8).ok_or("A chunk offset is truncated")?);
                    u64::from_be_bytes(wide) as i64
                };
                let shifted = current + delta;
                if kind == *b"stco" {
                    body[at..at + 4].copy_from_slice(&(shifted.max(0) as u32).to_be_bytes());
                } else {
                    body[at..at + 8].copy_from_slice(&(shifted.max(0) as u64).to_be_bytes());
                }
            }
        } else if kind == *b"trak"
            || kind == *b"mdia"
            || kind == *b"minf"
            || kind == *b"stbl"
            || kind == *b"moof"
            || kind == *b"traf"
        {
            mp4_shift_chunk_offsets(&mut body[cursor + 8..cursor + size], delta)?;
        }
        cursor += size;
    }
    Ok(())
}

/// Writes a cover into an MP4, replacing any existing `covr` atom. Boxes that
/// do not change keep their bytes, and chunk offsets shift only when the
/// rewritten `moov` moves the sample data.
pub fn mp4_embed(data: &[u8], cover: &Cover) -> R<Vec<u8>> {
    let mut cursor = 0;
    let mut moov_span = None;
    while cursor + 8 <= data.len() {
        let Some(end) = mp4_box_end(data, cursor) else {
            break;
        };
        if mp4_box_type(data, cursor) == Some(*b"moov") {
            moov_span = Some((cursor, end));
            break;
        }
        cursor = end;
    }
    let Some((moov_start, moov_end)) = moov_span else {
        return Err("The MP4 holds no moov box".into());
    };

    // Locate the metadata chain moov > udta > meta > ilst once.
    let udta = mp4_child_range(data, moov_start + 8, moov_end, b"udta");
    let meta = match udta {
        Some((start, end)) => mp4_child_range(data, start, end, b"meta"),
        None => None,
    };
    let ilst = match meta {
        Some((start, end)) => mp4_child_range(data, start, end, b"ilst"),
        None => None,
    };

    // The rebuilt ilst keeps every entry except the old covr, then the new one.
    let mut ilst_children: Vec<u8> = Vec::new();
    if let Some((ilst_start, ilst_end)) = ilst {
        let mut item = ilst_start;
        while item + 8 <= ilst_end {
            let Some(item_end) = mp4_box_end(data, item) else {
                break;
            };
            if mp4_box_type(data, item) != Some(*b"covr") {
                ilst_children.extend_from_slice(&data[item..item_end]);
            }
            item = item_end;
        }
    }
    ilst_children.extend_from_slice(&mp4_covr_atom(cover));

    // The rebuilt meta keeps its version and flags and every entry except the
    // old ilst, then the rebuilt ilst.
    let mut version_flags = [0u8; 4];
    let mut meta_children: Vec<u8> = Vec::new();
    if let Some((meta_start, meta_end)) = meta {
        version_flags.copy_from_slice(
            data
                .get(meta_start - 4..meta_start)
                .ok_or("The meta box is truncated")?,
        );
        let mut item = meta_start;
        while item + 8 <= meta_end {
            let Some(item_end) = mp4_box_end(data, item) else {
                break;
            };
            let is_ilst = ilst.is_some_and(|(children, _)| item + 8 == children);
            if !is_ilst {
                meta_children.extend_from_slice(&data[item..item_end]);
            }
            item = item_end;
        }
    }
    meta_children.extend_from_slice(&iso_box(b"ilst", &ilst_children));
    let mut meta_box = Vec::with_capacity(meta_children.len() + 12);
    meta_box.extend_from_slice(&((meta_children.len() + 12) as u32).to_be_bytes());
    meta_box.extend_from_slice(b"meta");
    meta_box.extend_from_slice(&version_flags);
    meta_box.extend_from_slice(&meta_children);

    // The rebuilt udta keeps every entry except the old meta, then the
    // rebuilt meta.
    let mut udta_children: Vec<u8> = Vec::new();
    if let Some((udta_start, udta_end)) = udta {
        let mut item = udta_start;
        while item + 8 <= udta_end {
            let Some(item_end) = mp4_box_end(data, item) else {
                break;
            };
            let is_meta = meta.is_some_and(|(children, _)| item + 12 == children);
            if !is_meta {
                udta_children.extend_from_slice(&data[item..item_end]);
            }
            item = item_end;
        }
    }
    udta_children.extend_from_slice(&meta_box);

    // The rebuilt moov keeps every entry except the old udta, then the
    // rebuilt udta.
    let mut moov_body: Vec<u8> = Vec::new();
    let mut item = moov_start + 8;
    while item + 8 <= moov_end {
        let Some(end) = mp4_box_end(data, item) else {
            break;
        };
        if mp4_box_type(data, item) != Some(*b"udta") {
            moov_body.extend_from_slice(&data[item..end]);
        }
        item = end;
    }
    moov_body.extend_from_slice(&iso_box(b"udta", &udta_children));

    // Chunk offsets point at absolute sample positions. They shift only when
    // the sample data sits after the rewritten moov.
    let mut mdat_start = None;
    let mut cursor = 0;
    while cursor + 8 <= data.len() {
        let Some(end) = mp4_box_end(data, cursor) else {
            break;
        };
        if mp4_box_type(data, cursor) == Some(*b"mdat") {
            mdat_start = Some(cursor);
            break;
        }
        cursor = end;
    }
    let delta = match mdat_start {
        Some(at) if at > moov_start => {
            (moov_body.len() + 8) as i64 - (moov_end - moov_start) as i64
        }
        _ => 0,
    };
    mp4_shift_chunk_offsets(&mut moov_body, delta)?;
    let mut moov = Vec::with_capacity(moov_body.len() + 8);
    moov.extend_from_slice(&((moov_body.len() + 8) as u32).to_be_bytes());
    moov.extend_from_slice(b"moov");
    moov.extend_from_slice(&moov_body);

    let mut out = Vec::with_capacity(data.len() + moov.len());
    out.extend_from_slice(&data[..moov_start]);
    out.extend_from_slice(&moov);
    out.extend_from_slice(&data[moov_end..]);
    Ok(out)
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
    let unknown = length == 8 && value == (1u64 << 56) - 1;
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
    while cursor + 1 < end {
        let Some((id, _)) = ebml_vint(data, cursor, true) else {
            break;
        };
        let Some((_, body_end, _)) = ebml_element_end(data, cursor) else {
            break;
        };
        let node_end = body_end.min(end);
        if node_end <= cursor {
            break;
        }
        out.push(EbmlNode {
            id,
            start: cursor,
            end: node_end,
        });
        cursor = node_end;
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
    while length < 8 && size >= (1u64 << (7 * length)) {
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
    let first = raw.iter().position(|byte| *byte != 0).unwrap_or(raw.len() - 1);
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

/// Rewrites a Matroska `SeekHead` body so every `Seek` (`0x4DBB`) ->
/// `SeekPosition` (`0x53AC`) shifts according to `shift_for`, then returns
/// the whole `SeekHead` element.
fn mkv_rewrite_seek_head(body: &[u8], shift_for: &dyn Fn(u64) -> R<i64>) -> R<Vec<u8>> {
    let mut out_body = Vec::with_capacity(body.len() + 16);
    let mut cursor = 0;
    while cursor < body.len() {
        let Some((id, id_end)) = ebml_vint(body, cursor, true) else {
            break;
        };
        let Some((size, body_start, unknown)) = ebml_size(body, id_end) else {
            break;
        };
        let elem_end = if unknown { body.len() } else { body_start + size };
        if elem_end > body.len() {
            return Err("A Matroska SeekHead child is truncated".into());
        }
        if id == SEEK_ID {
            let mut seek_out = Vec::with_capacity(elem_end - body_start + 8);
            let mut scur = body_start;
            while scur < elem_end {
                let Some((sid, sid_end)) = ebml_vint(body, scur, true) else {
                    break;
                };
                let Some((ssz, sbody, sunknown)) = ebml_size(body, sid_end) else {
                    break;
                };
                let send = if sunknown { elem_end } else { sbody + ssz };
                if send > elem_end {
                    return Err("A Matroska Seek entry is truncated".into());
                }
                if sid == SEEK_POSITION_ID {
                    let old_pos = ebml_uint_payload(&body[sbody..send])?;
                    let delta = shift_for(old_pos)?;
                    let moved = i128::from(old_pos) + i128::from(delta);
                    if moved < 0 || moved > i128::from(u64::MAX) {
                        return Err("A shifted Matroska SeekPosition moved out of range".into());
                    }
                    ebml_write_uint(&mut seek_out, SEEK_POSITION_ID, moved as u64);
                } else {
                    seek_out.extend_from_slice(&body[scur..send]);
                }
                if sunknown {
                    break;
                }
                scur = send;
            }
            ebml_write_master(&mut out_body, SEEK_ID, &seek_out);
        } else {
            out_body.extend_from_slice(&body[cursor..elem_end]);
        }
        if unknown {
            break;
        }
        cursor = elem_end;
    }
    let mut out = Vec::with_capacity(out_body.len() + 8);
    ebml_write_master(&mut out, SEEK_HEAD_ID, &out_body);
    Ok(out)
}

/// Rewrites a Matroska `Cues` body so every `CuePoint` (`0xBB`) ->
/// `CueTrackPositions` (`0xB7`) -> `CueClusterPosition` (`0xF1`) shifts
/// according to `shift_for`, then returns the whole `Cues` element.
fn mkv_rewrite_cues(body: &[u8], shift_for: &dyn Fn(u64) -> R<i64>) -> R<Vec<u8>> {
    let mut out_body = Vec::with_capacity(body.len() + 32);
    let mut cursor = 0;
    while cursor < body.len() {
        let Some((id, id_end)) = ebml_vint(body, cursor, true) else {
            break;
        };
        let Some((size, body_start, unknown)) = ebml_size(body, id_end) else {
            break;
        };
        let elem_end = if unknown { body.len() } else { body_start + size };
        if elem_end > body.len() {
            return Err("A Matroska Cues child is truncated".into());
        }
        if id == CUE_POINT_ID {
            let mut point_out = Vec::with_capacity(elem_end - body_start + 8);
            let mut pcur = body_start;
            while pcur < elem_end {
                let Some((pid, pid_end)) = ebml_vint(body, pcur, true) else {
                    break;
                };
                let Some((psz, pbody, punknown)) = ebml_size(body, pid_end) else {
                    break;
                };
                let pend = if punknown { elem_end } else { pbody + psz };
                if pend > elem_end {
                    return Err("A Matroska CuePoint is truncated".into());
                }
                if pid == CUE_TRACK_POSITIONS_ID {
                    let mut track_out = Vec::with_capacity(pend - pbody + 8);
                    let mut tcur = pbody;
                    while tcur < pend {
                        let Some((tid, tid_end)) = ebml_vint(body, tcur, true) else {
                            break;
                        };
                        let Some((tsz, tbody, tunknown)) = ebml_size(body, tid_end) else {
                            break;
                        };
                        let tend = if tunknown { pend } else { tbody + tsz };
                        if tend > pend {
                            return Err("A Matroska CueTrackPositions is truncated".into());
                        }
                        if tid == CUE_CLUSTER_POSITION_ID {
                            let old_pos = ebml_uint_payload(&body[tbody..tend])?;
                            let delta = shift_for(old_pos)?;
                            let moved = i128::from(old_pos) + i128::from(delta);
                            if moved < 0 || moved > i128::from(u64::MAX) {
                                return Err(
                                    "A shifted Matroska CueClusterPosition moved out of range"
                                        .into(),
                                );
                            }
                            ebml_write_uint(&mut track_out, CUE_CLUSTER_POSITION_ID, moved as u64);
                        } else {
                            track_out.extend_from_slice(&body[tcur..tend]);
                        }
                        if tunknown {
                            break;
                        }
                        tcur = tend;
                    }
                    ebml_write_master(&mut point_out, CUE_TRACK_POSITIONS_ID, &track_out);
                } else {
                    point_out.extend_from_slice(&body[pcur..pend]);
                }
                if punknown {
                    break;
                }
                pcur = pend;
            }
            ebml_write_master(&mut out_body, CUE_POINT_ID, &point_out);
        } else {
            out_body.extend_from_slice(&body[cursor..elem_end]);
        }
        if unknown {
            break;
        }
        cursor = elem_end;
    }
    let mut out = Vec::with_capacity(out_body.len() + 8);
    ebml_write_master(&mut out, CUES_ID, &out_body);
    Ok(out)
}

/// Finds the embedded cover attached to a Matroska file.
pub fn mkv_cover(data: &[u8]) -> R<Option<Cover>> {
    let mut nodes = Vec::new();
    let mut cursor = 0;
    while cursor + 1 < data.len() {
        let Some((id, _)) = ebml_vint(data, cursor, true) else {
            break;
        };
        let Some((_, end, _)) = ebml_element_end(data, cursor) else {
            break;
        };
        if end <= cursor {
            break;
        }
        nodes.push(EbmlNode { id, start: cursor, end });
        cursor = end;
    }
    let Some(segment) = nodes.iter().find(|node| node.id == SEGMENT_ID) else {
        return Ok(None);
    };
    let segment_children = ebml_children_of(data, segment)?;
    let attachments = segment_children
        .iter()
        .find(|node| node.id == ATTACHMENTS_ID);
    let Some(attachments) = attachments else {
        return Ok(None);
    };
    for attached in ebml_children_of(data, attachments)? {
        if attached.id != ATTACHED_FILE_ID {
            continue;
        }
        let children = ebml_children_of(data, &attached)?;
        let file_data = children.iter().find(|node| node.id == FILE_DATA_ID);
        let Some(file_data) = file_data else {
            continue;
        };
        let bytes = ebml_payload(data, file_data).to_vec();
        if bytes.is_empty() {
            continue;
        }
        let mime = children
            .iter()
            .find(|node| node.id == FILE_MIME_ID)
            .map(|node| String::from_utf8_lossy(ebml_payload(data, node)).trim().to_string())
            .filter(|mime| !mime.is_empty())
            .or_else(|| image_mime(&bytes).map(|mime| mime.to_string()))
            .unwrap_or_else(|| "application/octet-stream".to_string());
        return Ok(Some(build_cover(mime, bytes)));
    }
    Ok(None)
}

/// Writes a cover into a Matroska file as an attached file, replacing any
/// attachment that already holds the same file name. Seek and cue positions
/// are counted from the first byte of the segment data, so the rewrite
/// converges every `SeekHead` and `Cues` position against each edit it makes.
pub fn mkv_embed(data: &[u8], cover: &Cover, file_name: &str) -> R<Vec<u8>> {
    let mut top = Vec::new();
    let mut cursor = 0;
    while cursor + 1 < data.len() {
        let Some((id, _)) = ebml_vint(data, cursor, true) else {
            break;
        };
        let Some((_, end, _)) = ebml_element_end(data, cursor) else {
            break;
        };
        if end <= cursor {
            break;
        }
        top.push((id, cursor, end));
        cursor = end;
    }
    let Some((_, segment_start, segment_end)) =
        top.iter().find(|(id, _, _)| *id == SEGMENT_ID).copied()
    else {
        return Err("The Matroska file holds no Segment element".into());
    };
    let (_, id_end) = ebml_vint(data, segment_start, true).expect("a segment id");
    let (segment_size, size_end, segment_unknown) =
        ebml_size(data, id_end).expect("a segment size");
    let children = ebml_children(data, size_end, segment_end)?;

    // Rebuild the Attachments element without any attachment that already
    // carries this file name, then append the new cover to it. A file with no
    // Attachments element gains one at the end of the segment data.
    let mut new_attached_file = Vec::new();
    ebml_write_string(&mut new_attached_file, FILE_NAME_ID, file_name);
    ebml_write_string(&mut new_attached_file, FILE_MIME_ID, &cover.mime);
    ebml_write_binary(&mut new_attached_file, FILE_DATA_ID, &cover.bytes);
    let mut attachments_body = Vec::new();
    let primary_span = match children.iter().find(|node| node.id == ATTACHMENTS_ID) {
        Some(node) => {
            for attached in ebml_children_of(data, node)? {
                if attached.id != ATTACHED_FILE_ID {
                    attachments_body.extend_from_slice(&data[attached.start..attached.end]);
                    continue;
                }
                let names = ebml_children_of(data, &attached)?
                    .iter()
                    .filter(|child| child.id == FILE_NAME_ID)
                    .map(|child| String::from_utf8_lossy(ebml_payload(data, child)).to_string())
                    .collect::<Vec<_>>();
                if names.iter().any(|name| name == file_name) {
                    continue;
                }
                attachments_body.extend_from_slice(&data[attached.start..attached.end]);
            }
            (node.start, node.end)
        }
        None => (segment_end, segment_end),
    };
    ebml_write_master(&mut attachments_body, ATTACHED_FILE_ID, &new_attached_file);
    let mut primary_element = Vec::with_capacity(attachments_body.len() + 8);
    ebml_write_vint(&mut primary_element, ATTACHMENTS_ID);
    ebml_write_size(&mut primary_element, attachments_body.len());
    primary_element.extend_from_slice(&attachments_body);
    let primary = (primary_span.0, primary_span.1, primary_element);

    // Converge the SeekHead and Cues positions against the primary edit and
    // against each other, because each index element's own length depends on
    // the values it carries.
    let data_start = size_end;
    let mut seek_bodies: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    let mut cues_bodies: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    for child in &children {
        if child.id == SEEK_HEAD_ID {
            seek_bodies.push((child.start, child.end, ebml_payload(data, child).to_vec()));
        } else if child.id == CUES_ID {
            cues_bodies.push((child.start, child.end, ebml_payload(data, child).to_vec()));
        }
    }
    let mut seek_deltas = vec![0i64; seek_bodies.len()];
    let mut cues_deltas = vec![0i64; cues_bodies.len()];
    let mut seek_edits: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    let mut cues_edits: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    let mut converged = false;
    for _pass in 0..8 {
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
            let updated = mkv_rewrite_seek_head(body, &shift_for)?;
            next_seek_deltas.push(updated.len() as i64 - (end - start) as i64);
            next_seek_edits.push((*start, *end, updated));
        }
        let mut next_cues_deltas = Vec::with_capacity(cues_bodies.len());
        let mut next_cues_edits = Vec::with_capacity(cues_bodies.len());
        for (start, end, body) in &cues_bodies {
            let updated = mkv_rewrite_cues(body, &shift_for)?;
            next_cues_deltas.push(updated.len() as i64 - (end - start) as i64);
            next_cues_edits.push((*start, *end, updated));
        }
        if next_seek_deltas == seek_deltas && next_cues_deltas == cues_deltas {
            seek_edits = next_seek_edits;
            cues_edits = next_cues_edits;
            converged = true;
            break;
        }
        seek_deltas = next_seek_deltas;
        cues_deltas = next_cues_deltas;
        seek_edits = next_seek_edits;
        cues_edits = next_cues_edits;
    }
    if !converged {
        return Err("Matroska SeekHead/Cues offset convergence did not stabilize".into());
    }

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
    let mut out = Vec::with_capacity(data.len().saturating_add(total_delta.max(0) as usize) + 16);
    let mut cursor = 0;
    for (start, end, bytes) in &edits {
        out.extend_from_slice(&data[cursor..*start]);
        out.extend_from_slice(bytes);
        cursor = *end;
    }
    out.extend_from_slice(&data[cursor..]);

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
        if encoded.len() == width {
            out[id_end..size_end].copy_from_slice(&encoded);
        } else {
            let mut new_header = Vec::with_capacity(encoded.len() + (id_end - segment_start));
            new_header.extend_from_slice(&data[segment_start..id_end]);
            new_header.extend_from_slice(&encoded);
            let old_len = size_end - segment_start;
            let new_len = new_header.len();
            let mut new_out =
                Vec::with_capacity(out.len().saturating_add(new_len).saturating_sub(old_len));
            new_out.extend_from_slice(&out[..segment_start]);
            new_out.extend_from_slice(&new_header);
            new_out.extend_from_slice(&out[size_end..]);
            out = new_out;
        }
    }
    Ok(out)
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
    let picture_type = read_u32_be(body, 0)? as u32;
    if picture_type > 17 {
        return None;
    }
    let mime_length = read_u32_be(body, 4)? as usize;
    if body.len() < 8 + mime_length + 4 {
        return None;
    }
    let mime = String::from_utf8_lossy(&body[8..8 + mime_length]).trim().to_string();
    let description_at = 8 + mime_length;
    let description_length = read_u32_be(body, description_at)? as usize;
    if body.len() < description_at + 4 + description_length + 20 {
        return None;
    }
    let description =
        String::from_utf8_lossy(&body[description_at + 4..description_at + 4 + description_length])
            .trim()
            .to_string();
    let data_at = description_at + 4 + description_length + 16;
    let data_length = read_u32_be(body, data_at)? as usize;
    if body.len() < data_at + 4 + data_length {
        return None;
    }
    let bytes = body[data_at + 4..data_at + 4 + data_length].to_vec();
    let mime = if mime.is_empty() {
        image_mime(&bytes)
            .unwrap_or("application/octet-stream")
            .to_string()
    } else {
        mime
    };
    let _ = description;
    Some(build_cover(mime, bytes))
}

/// Finds the embedded cover in a FLAC file.
pub fn flac_cover(data: &[u8]) -> R<Option<Cover>> {
    let (blocks, _) = flac_blocks(data)?;
    for block in blocks.iter().filter(|block| block.kind == FLAC_PICTURE_BLOCK) {
        if let Some(cover) = flac_picture_payload(data, block) {
            return Ok(Some(cover));
        }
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
    body.extend_from_slice(&24u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&(cover.bytes.len() as u32).to_be_bytes());
    body.extend_from_slice(&cover.bytes);
    let mut out = Vec::with_capacity(body.len() + 4);
    out.push(if last { 0x80 | FLAC_PICTURE_BLOCK } else { FLAC_PICTURE_BLOCK });
    out.extend_from_slice(&((body.len() as u32).to_be_bytes()[1..]));
    out.extend_from_slice(&body);
    out
}

/// Writes a cover into a FLAC file, replacing existing picture blocks and
/// keeping every other metadata block and the whole audio stream.
pub fn flac_embed(data: &[u8], cover: &Cover) -> R<Vec<u8>> {
    let (blocks, audio_start) = flac_blocks(data)?;
    let mut out = Vec::with_capacity(data.len() + cover.bytes.len() + 16);
    out.extend_from_slice(b"fLaC");
    let kept: Vec<&FlacBlock> = blocks
        .iter()
        .filter(|block| block.kind != FLAC_PICTURE_BLOCK)
        .collect();
    let total = kept.len() + 1;
    for (index, block) in kept.iter().enumerate() {
        let last = index + 1 == total;
        let header = data[block.start];
        out.push(if last { header | 0x80 } else { header & 0x7F });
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
        || lowered.chars().all(|character| character.is_ascii_digit())
}

/// Derives title, year and episode numbering from a file or folder name and
/// strips the quality, codec and release tokens that are not playback data.
fn derive_metadata(stem: &str) -> Derived {
    let mut season = None;
    let mut episode = None;
    let mut showtitle = None;
    let mut title_source = stem.to_string();

    let bytes = stem.as_bytes();
    let mut index = 0;
    while index + 3 < bytes.len() {
        let candidate = &stem[index..];
        let matched = if bytes[index].eq_ignore_ascii_case(&b's') {
            episode_pattern(candidate, 1)
        } else {
            episode_pattern(candidate, 0)
        };
        if let Some((season_value, episode_value, consumed)) = matched {
            season = Some(season_value);
            episode = Some(episode_value);
            showtitle = Some(clean_title(&stem[..index]));
            title_source = format!(
                "{} - S{:02}E{:02}",
                showtitle.as_deref().unwrap_or(""),
                season_value,
                episode_value
            );
            index += consumed;
            continue;
        }
        index += 1;
    }

    let mut year = None;
    let mut title_parts: Vec<String> = Vec::new();
    for token in title_source.split([' ', '.', '_', '-', '(', ')', '[', ']']) {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let digits: String = token.chars().filter(|c| c.is_ascii_digit()).collect();
        if digits.len() == 4 {
            let parsed: u32 = digits.parse().unwrap_or(0);
            if (1900..=2099).contains(&parsed) && year.is_none() {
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
    if cursor < bytes.len() && bytes[cursor].eq_ignore_ascii_case(&b's') {
        cursor += 1;
    }
    let season_start = cursor;
    while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
        cursor += 1;
    }
    if cursor == season_start || cursor - season_start > 3 {
        return None;
    }
    let season: u32 = candidate[season_start..cursor].parse().ok()?;
    if cursor >= bytes.len() {
        return None;
    }
    let separator = bytes[cursor];
    if !matches!(separator, b'e' | b'E' | b'x' | b'X' | b'.' | b'_' | b' ' | b'-') {
        return None;
    }
    cursor += 1;
    let episode_start = cursor;
    while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
        cursor += 1;
    }
    if cursor == episode_start || cursor - episode_start > 3 {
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
    std::fs::read(path).map_err(|error| format!("{} could not be read: {error}", path.display()))
}

fn cover_of(path: &Path) -> R<Option<Cover>> {
    let data = read_file(path)?;
    match extension_of(path).as_str() {
        "mkv" | "mka" | "webm" => mkv_cover(&data),
        "flac" | "m4a" | "m4b" | "alac" => {
            if data.len() > 4 && &data[..4] == b"fLaC" {
                flac_cover(&data)
            } else {
                mp4_cover(&data)
            }
        }
        "mp4" | "mov" | "m4v" | "mp4v" | "qt" => mp4_cover(&data),
        _ => Ok(None),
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
    cover: Option<Cover>,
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

fn list_folder_art(folder: &Path) -> BTreeMap<String, PathBuf> {
    let mut found = BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(folder) else {
        return found;
    };
    let mut names: Vec<PathBuf> = entries.filter_map(|entry| entry.ok().map(|entry| entry.path())).collect();
    names.sort();
    for path in names {
        if !path.is_file() {
            continue;
        }
        let Some(role) = art_role_for(&path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default())
        else {
            continue;
        };
        found.entry(role.to_string()).or_insert(path);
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
        if candidate.is_file() {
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
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn walk_library(root: &Path, wanted: &[String]) -> R<Vec<ScanItem>> {
    let metadata = std::fs::metadata(root)
        .map_err(|error| format!("{} could not be read: {error}", root.display()))?;
    if !metadata.is_dir() {
        return Err(format!("{} is not a directory", root.display()));
    }
    let mut queue = vec![root.to_path_buf()];
    let mut items = Vec::new();
    while let Some(folder) = queue.pop() {
        let entries = std::fs::read_dir(&folder)
            .map_err(|error| format!("{} could not be listed: {error}", folder.display()))?;
        let mut children: Vec<PathBuf> =
            entries.filter_map(|entry| entry.ok().map(|entry| entry.path())).collect();
        children.sort();
        for path in children {
            if path
                .file_name()
                .map(|name| name.to_string_lossy().starts_with('.'))
                .unwrap_or(false)
            {
                continue;
            }
            let kind = classify(&path);
            let Some(kind) = kind else {
                if path.is_dir() && disc_structure(&path).is_none() {
                    queue.push(path);
                }
                continue;
            };
            let is_disc = kind == "disc";
            let resolved = if is_disc {
                "disc".to_string()
            } else {
                let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                let derived = derive_metadata(&stem);
                if derived.episode.is_some() {
                    "episode".to_string()
                } else {
                    "movie".to_string()
                }
            };
            if !wanted.iter().any(|name| name == &resolved) {
                continue;
            }
            let derived = if is_disc {
                let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                derive_metadata(&stem)
            } else {
                let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                derive_metadata(&stem)
            };
            let structure = if is_disc && path.is_dir() {
                disc_structure(&path)
            } else {
                None
            };
            let nfo = if path.is_file() {
                find_nfo(&path)
            } else {
                find_folder_nfo(&path)
            };
            let art = if path.is_file() {
                list_folder_art(path.parent().unwrap_or(root))
            } else {
                list_folder_art(&path)
            };
            let cover = if path.is_file() { cover_of(&path)? } else { None };
            items.push(ScanItem {
                path,
                kind: resolved,
                structure,
                derived,
                nfo,
                art,
                cover,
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
    if let Some(title) = node.text_of("originaltitle") {
        meta.original_title = Some(title);
    }
    if let Some(year) = node.text_of("year").and_then(|value| value.parse::<u32>().ok()) {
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
    for actor in node.find_all("actor") {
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
    if let Some(rating) = node
        .text_of("rating")
        .or_else(|| node.text_of("value"))
        .and_then(|value| value.parse::<f64>().ok())
    {
        meta.rating = Some(rating);
    }
    if let Some(premiered) = node
        .text_of("premiered")
        .or_else(|| node.text_of("firstaired"))
        .or_else(|| node.text_of("originally_available_at"))
    {
        meta.premiered = Some(premiered);
    }
    if let Some(mpaa) = node.text_of("mpaa").or_else(|| node.text_of("content_rating")) {
        meta.mpaa = Some(mpaa);
    }
    if let Some(showtitle) = node.text_of("showtitle").or_else(|| node.text_of("show")) {
        meta.showtitle = Some(showtitle);
    }
    if let Some(season) = node.text_of("season").and_then(|value| value.parse::<u32>().ok()) {
        meta.season = Some(season);
    }
    if let Some(episode) = node.text_of("episode").and_then(|value| value.parse::<u32>().ok()) {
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
        meta.year = Some(year.max(0) as u32);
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
        meta.season = Some(season.max(0) as u32);
    }
    if let Some(episode) = integer(fields, "episode")? {
        meta.episode = Some(episode.max(0) as u32);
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
        let document = parse_xml(&read_file(path)?)?;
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
    values.insert("year".into(), meta.year.map(|year| year.to_string()).unwrap_or_default());
    values.insert(
        "showtitle".into(),
        meta.showtitle.clone().unwrap_or_else(|| meta.title.clone()),
    );
    values.insert(
        "season".into(),
        meta.season.map(|season| season.to_string()).unwrap_or_default(),
    );
    values.insert(
        "episode".into(),
        meta.episode.map(|episode| episode.to_string()).unwrap_or_default(),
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
            cursor += template[cursor..].chars().next().expect("a character").len_utf8();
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
        let mut rendered = value.clone();
        if let Some(width) = width {
            let width: usize = width
                .parse()
                .map_err(|_| format!("The template {template:?} has a malformed width"))?;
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
        .unwrap_or_else(|| defaults.get(key).cloned().unwrap_or_else(|| key.to_string())))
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
        root.child(if plex { "originalTitle" } else { "originaltitle" }).set_text(original);
    }
    if let Some(year) = meta.year {
        root.child("year").set_text(&year.to_string());
    }
    let plot = meta.plot.clone().or_else(|| meta.tagline.clone());
    if let Some(plot) = &plot {
        root.child(if plex { "summary" } else { "plot" }).set_text(plot);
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
        actor
            .child(if plex { "name" } else { "name" })
            .set_text(name);
        if let Some(role) = role {
            actor.child("role").set_text(role);
        }
    }
    if let Some(rating) = meta.rating {
        root.child("rating").set_text(&format_rating(rating));
    }
    if let Some(premiered) = &meta.premiered {
        root.child(if plex { "originally_available_at" } else { "premiered" })
            .set_text(premiered);
    }
    if let Some(mpaa) = &meta.mpaa {
        root.child(if plex { "content_rating" } else { "mpaa" }).set_text(mpaa);
    }
    if !plex {
        for (role, path) in art {
            let name = Path::new(path)
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| path.to_string());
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
    let show = meta
        .showtitle
        .clone()
        .unwrap_or_else(|| meta.title.clone());
    root.child(if plex { "show" } else { "showtitle" }).set_text(&show);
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
        root.child(if plex { "summary" } else { "plot" }).set_text(plot);
    }
    repeated(&mut root, "genre", &meta.genre);
    repeated(&mut root, "director", &meta.director);
    if let Some(rating) = meta.rating {
        root.child("rating").set_text(&format_rating(rating));
    }
    if let Some(premiered) = &meta.premiered {
        root.child(if plex { "originally_available_at" } else { "firstaired" })
            .set_text(premiered);
    }
    root
}

fn build_show_document(target: &str, meta: &Metadata, art: &BTreeMap<String, String>) -> XmlNode {
    let plex = target == "plex";
    let mut root = XmlNode::new(if plex { "TVShow" } else { "tvshow" });
    // A show document always describes the show, never the episode that
    // carried it here, so the show title wins over the derived episode title.
    let show_title = meta
        .showtitle
        .clone()
        .unwrap_or_else(|| meta.title.clone());
    root.child("title").set_text(&show_title);
    if let Some(plot) = &meta.plot {
        root.child(if plex { "summary" } else { "plot" }).set_text(plot);
    }
    if let Some(studio) = &meta.studio {
        root.child("studio").set_text(studio);
    }
    repeated(&mut root, "genre", &meta.genre);
    if let Some(rating) = meta.rating {
        root.child("rating").set_text(&format_rating(rating));
    }
    if let Some(premiered) = &meta.premiered {
        root.child(if plex { "originally_available_at" } else { "premiered" })
            .set_text(premiered);
    }
    if let Some(mpaa) = &meta.mpaa {
        root.child(if plex { "content_rating" } else { "mpaa" }).set_text(mpaa);
    }
    if !plex {
        for (role, path) in art {
            let name = Path::new(path)
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| path.to_string());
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
    if (rating - rating.round()).abs() < f64::EPSILON {
        format!("{}", rating as i64)
    } else {
        format!("{rating}")
    }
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

fn is_under(child: &Path, parent: &Path) -> bool {
    child.starts_with(parent)
}

/// The longest existing ancestor of `path`, so a planned write can be checked
/// against the resolved root before it exists.
fn existing_prefix(path: &Path) -> PathBuf {
    let mut current = path.to_path_buf();
    loop {
        if current.exists() {
            return current;
        }
        if !current.pop() {
            return PathBuf::new();
        }
    }
}

/// Joins a relative library path onto a root, refusing any `..` that escapes
/// the root and any symlink that would carry the write outside it.
fn safe_child(root: &Path, relative: &Path) -> R<PathBuf> {
    let mut joined = root.to_path_buf();
    for component in relative.components() {
        match component {
            Component::ParentDir => {
                if !joined.pop() {
                    return Err(format!(
                        "The library path {:?} escapes the root {}",
                        relative.display(),
                        root.display()
                    ));
                }
            }
            Component::Normal(part) => joined.push(part),
            Component::CurDir => {}
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "The library path {:?} is absolute",
                    relative.display()
                ))
            }
        }
    }
    let prefix = existing_prefix(&joined);
    if let Ok(resolved) = canonical_of(&prefix) {
        let resolved_root = canonical_of(root)?;
        if !is_under(&resolved, &resolved_root) && resolved != resolved_root {
            return Err(format!(
                "The library path {:?} resolves through a link outside {}",
                relative.display(),
                root.display()
            ));
        }
    }
    Ok(joined)
}

fn relative_to(root: &Path, path: &Path) -> PathBuf {
    path.strip_prefix(root).unwrap_or(path).to_path_buf()
}

/// Resolves a destination against the collision policy. `claimed` tracks the
/// paths this run has already taken so two items cannot collide with each other.
fn resolve_destination(
    destination: &Path,
    policy: &str,
    claimed: &mut Vec<PathBuf>,
) -> R<(PathBuf, &'static str)> {
    if claimed.iter().any(|path| path == destination) {
        return Err(format!(
            "{} is planned twice in this export",
            destination.display()
        ));
    }
    if !destination.exists() {
        claimed.push(destination.to_path_buf());
        return Ok((destination.to_path_buf(), "write"));
    }
    let action = match policy {
        "overwrite" => {
            claimed.push(destination.to_path_buf());
            return Ok((destination.to_path_buf(), "overwrite"));
        }
        "skip" => {
            claimed.push(destination.to_path_buf());
            return Ok((destination.to_path_buf(), "skip"));
        }
        "fail" => {
            return Err(format!(
                "{} already exists and the collision policy is fail",
                destination.display()
            ))
        }
        _ => "rename",
    };
    let stem = destination
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".to_string());
    let extension = destination
        .extension()
        .map(|extension| format!(".{}", extension.to_string_lossy()))
        .unwrap_or_default();
    let parent = destination.parent().unwrap_or(Path::new("."));
    for counter in 1..=1000u32 {
        let candidate = parent.join(format!("{stem} ({counter}){extension}"));
        if !candidate.exists() && !claimed.iter().any(|path| path == &candidate) {
            claimed.push(candidate.clone());
            return Ok((candidate, action));
        }
    }
    Err(format!(
        "{} could not be given a free name",
        destination.display()
    ))
}

fn write_file(path: &Path, bytes: &[u8]) -> R<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("{} could not be created: {error}", parent.display()))?;
    }
    let temporary = path.with_extension(format!(
        "{}.tmp",
        path.extension()
            .map(|extension| extension.to_string_lossy().to_string())
            .unwrap_or_else(|| "out".to_string())
    ));
    std::fs::write(&temporary, bytes)
        .map_err(|error| format!("{} could not be written: {error}", temporary.display()))?;
    std::fs::rename(&temporary, path).map_err(|error| {
        let _ = std::fs::remove_file(&temporary);
        format!("{} could not be placed: {error}", path.display())
    })
}

/// Runs `work` over every index across `workers` threads. Zero workers means
/// every logical core; the result order follows the input order.
fn parallel_map<T, O, F>(items: &[T], workers: i64, work: F) -> Vec<R<O>>
where
    T: Sync,
    O: Send,
    F: Fn(usize, &T) -> R<O> + Sync,
{
    use std::sync::Mutex;
    let total = items.len();
    if total == 0 {
        return Vec::new();
    }
    let threads = if workers <= 0 {
        std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            .min(total)
            .max(1)
    } else {
        (workers as usize).clamp(1, total)
    };
    let slots: Vec<Mutex<Option<R<O>>>> = (0..total).map(|_| Mutex::new(None)).collect();
    if threads == 1 {
        for index in 0..total {
            let value = work(index, &items[index]);
            *slots[index].lock().expect("a slot") = Some(value);
        }
    } else {
        std::thread::scope(|scope| {
            let work = &work;
            let slots = &slots;
            for worker in 0..threads {
                scope.spawn(move || {
                    let mut index = worker;
                    while index < total {
                        let value = work(index, &items[index]);
                        *slots[index].lock().expect("a slot") = Some(value);
                        index += threads;
                    }
                });
            }
        });
    }
    slots
        .into_iter()
        .map(|slot| slot.into_inner().expect("a slot").expect("a filled slot"))
        .collect()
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
        entry["art"] = json!(
            item.art
                .iter()
                .map(|(role, path)| json!({"role": role, "path": path.display().to_string()}))
                .collect::<Vec<_>>()
        );
    }
    if let Some(cover) = &item.cover {
        entry["cover"] = cover.summary();
    }
    entry
}

fn require_path(fields: &Map<String, Value>, key: &str) -> R<PathBuf> {
    text(fields, key)?
        .map(PathBuf::from)
        .ok_or_else(|| format!("The library export {key:?} field is required"))
}

fn run_scan(fields: &Map<String, Value>) -> R<Value> {
    let root = require_path(fields, "root")?;
    let wanted = kinds(fields)?;
    let workers = integer(fields, "workers")?.unwrap_or(0);
    let source = text(fields, "source")?;
    let items = if let Some(source) = source {
        let path = PathBuf::from(&source);
        let metadata = std::fs::metadata(&path)
            .map_err(|error| format!("{} could not be read: {error}", path.display()))?;
        if metadata.is_dir() {
            walk_library(&path, &wanted)?
        } else {
            let mut single = walk_library(
                path.parent().unwrap_or(Path::new(".")),
                &wanted,
            )?;
            single.retain(|item| item.path == path);
            single
        }
    } else {
        walk_library(&root, &wanted)?
    };
    let reported = parallel_map(&items, workers, |_index, item| {
        let mut cover = item.cover.clone();
        if cover.is_none() && item.path.is_file() {
            cover = cover_of(&item.path)?;
        }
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
        "errors": failures,
    }))
}

fn run_read(fields: &Map<String, Value>) -> R<Value> {
    let source = text(fields, "source")?;
    let root = text(fields, "root")?;
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Some(source) = source {
        let path = PathBuf::from(source);
        if path.is_dir() {
            collect_nfo_files(&path, &mut paths)?;
        } else {
            paths.push(path);
        }
    } else if let Some(root) = root {
        collect_nfo_files(&PathBuf::from(root), &mut paths)?;
    } else {
        return Err("The library export read needs a source or a root".into());
    }
    paths.sort();
    let mut documents = Vec::new();
    for path in paths {
        let bytes = read_file(&path)?;
        let document = parse_xml(&bytes)?;
        documents.push(json!({
            "path": path.display().to_string(),
            "bytes": bytes.len(),
            "document": node_to_json(&document),
        }));
    }
    Ok(json!({
        "operation": "library_export",
        "action": "read",
        "documents": documents,
        "count": documents.len(),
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
        let entries = std::fs::read_dir(&current)
            .map_err(|error| format!("{} could not be listed: {error}", current.display()))?;
        let mut children: Vec<PathBuf> =
            entries.filter_map(|entry| entry.ok().map(|entry| entry.path())).collect();
        children.sort();
        for path in children {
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
    let metadata = std::fs::metadata(&base)
        .map_err(|error| format!("{} could not be read: {error}", base.display()))?;
    let wanted: Vec<String> = KINDS.iter().map(|kind| (*kind).to_string()).collect();
    let items = if metadata.is_dir() {
        walk_library(&base, &wanted)?
    } else {
        let mut single = walk_library(base.parent().unwrap_or(Path::new(".")), &wanted)?;
        single.retain(|item| item.path == base);
        if single.is_empty() {
            // A cover-carrying file the library scan does not classify - a
            // FLAC or MPEG-4 audio track - still extracts its embedded art.
            if let Some(cover) = cover_of(&base)? {
                let extension = extension_of(&base);
                let stem = base
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().to_string())
                    .unwrap_or_default();
                single.push(ScanItem {
                    kind: if matches!(extension.as_str(), "flac" | "m4a" | "m4b" | "alac") {
                        "music".to_string()
                    } else {
                        "video".to_string()
                    },
                    path: base.clone(),
                    structure: None,
                    derived: derive_metadata(&stem),
                    nfo: find_nfo(&base),
                    art: list_folder_art(&base),
                    cover: Some(cover),
                });
            }
        }
        single
    };
    let destination = output.map(PathBuf::from);
    let claimed = std::sync::Mutex::new(Vec::new());
    let results = parallel_map(&items, workers, |_index, item| {
        let Some(cover) = &item.cover else {
            return Ok(json!({
                "path": item.path.display().to_string(),
                "written": Value::Null,
            }));
        };
        let stem = item
            .path
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_else(|| "cover".to_string());
        let name = format!("{stem}-poster");
        let extension = match cover.mime.as_str() {
            "image/png" => "png",
            "image/gif" => "gif",
            "image/bmp" => "bmp",
            "image/webp" => "webp",
            _ => "jpg",
        };
        let folder = destination
            .clone()
            .unwrap_or_else(|| item.path.parent().unwrap_or(Path::new(".")).to_path_buf());
        let target = safe_child(&folder, Path::new(&format!("{name}.{extension}")))?;
        let mut guard = claimed.lock().expect("the claimed list");
        let (target, action) = resolve_destination(&target, &policy, &mut guard)?;
        drop(guard);
        if action == "skip" {
            return Ok(json!({
                "path": item.path.display().to_string(),
                "written": Value::Null,
                "skipped": target.display().to_string(),
            }));
        }
        write_file(&target, &cover.bytes)?;
        Ok(json!({
            "path": item.path.display().to_string(),
            "written": target.display().to_string(),
            "bytes": cover.bytes.len(),
            "format": cover.mime,
            "action": action,
        }))
    });
    let mut written = Vec::new();
    let mut skipped = 0;
    let mut errors = Vec::new();
    for result in results {
        match result {
            Ok(entry) => {
                if entry["written"].is_null() {
                    skipped += 1;
                } else {
                    written.push(entry);
                }
            }
            Err(error) => errors.push(error),
        }
    }
    Ok(json!({
        "operation": "library_export",
        "action": "extract_art",
        "written": written.len(),
        "skipped": skipped,
        "files": written,
        "errors": errors,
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
    let cover = if let Some(art) = art {
        let bytes = read_file(&PathBuf::from(&art))?;
        let mime = image_mime(&bytes)
            .ok_or_else(|| format!("{} is not a picture", art))?
            .to_string();
        build_cover(mime, bytes)
    } else {
        cover_of(&source)?.ok_or_else(|| {
            format!("{} holds no embedded cover and no art file was named", source.display())
        })?
    };
    let target = match output {
        Some(output) => PathBuf::from(output),
        None => source.clone(),
    };
    let bytes = embed_into(&source, &cover, &target)?;
    write_file(&target, &bytes)?;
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

fn embed_into(source: &Path, cover: &Cover, target: &Path) -> R<Vec<u8>> {
    let data = read_file(source)?;
    match extension_of(source).as_str() {
        "mkv" | "mka" | "webm" => {
            let name = target
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "cover.jpg".to_string());
            mkv_embed(&data, cover, &name)
        }
        "flac" => flac_embed(&data, cover),
        "mp4" | "mov" | "m4v" | "m4a" | "m4b" | "qt" => mp4_embed(&data, cover),
        other => Err(format!(
            "The file extension {other:?} carries no cover art slot"
        )),
    }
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

    let mut defaults = default_templates(&target);
    defaults.insert(
        "season_folder_template".into(),
        template_field(fields, "season_folder_template", &defaults)?,
    );
    let movie_folder = template_field(fields, "movie_folder_template", &defaults)?;
    let show_folder = template_field(fields, "show_folder_template", &defaults)?;
    let season_folder = defaults
        .get("season_folder_template")
        .cloned()
        .unwrap_or_else(|| "Season {season:02}".into());
    let movie_nfo = template_field(fields, "movie_nfo_template", &defaults)?;
    let show_nfo = template_field(fields, "show_nfo_template", &defaults)?;
    let episode_nfo = template_field(fields, "episode_nfo_template", &defaults)?;
    let poster_name = template_field(fields, "poster_name", &defaults)?;
    let fanart_name = template_field(fields, "fanart_name", &defaults)?;
    let banner_name = template_field(fields, "banner_name", &defaults)?;

    let metadata = std::fs::metadata(&root)
        .map_err(|error| format!("{} could not be read: {error}", root.display()))?;
    if !metadata.is_dir() {
        return Err(format!("{} is not a directory", root.display()));
    }
    let mut items = walk_library(&root, &wanted)?;
    if let Some(source) = source {
        let path = PathBuf::from(source);
        items.retain(|item| item.path == path);
        if items.is_empty() {
            return Err(format!(
                "{} holds no media of the selected kinds",
                path.display()
            ));
        }
    }
    if items.is_empty() {
        return Ok(json!({
            "operation": "library_export",
            "action": "export",
            "target": target,
            "dry_run": dry_run,
            "root": root.display().to_string(),
            "plans": [],
            "written": 0,
            "skipped": 0,
            "errors": [],
        }));
    }

    let export_root = output.unwrap_or_else(|| root.clone());
    // The export root may not exist yet, so create it before resolving it;
    // canonicalize requires the path to be present.
    std::fs::create_dir_all(&export_root)
        .map_err(|error| format!("{} could not be created: {error}", export_root.display()))?;
    let export_root = canonical_of(&export_root)?;

    let claimed = std::sync::Mutex::new(Vec::new());
    let plans = parallel_map(&items, workers, |_index, item| {
        let meta = resolve_metadata(item, &overrides)?;
        let values = template_values(&meta, &item.kind, &target);
        let mut writes: Vec<Value> = Vec::new();
        let mut errors: Vec<String> = Vec::new();

        let mut plan = |path: PathBuf, kind: &str, bytes: Vec<u8>, note: String| -> R<()> {
            // Every caller resolves `path` against the export root before
            // planning; re-resolving it through the library root would hand
            // safe_child an absolute path whenever the export writes elsewhere
            // than the library tree.
            let target_path = if path.starts_with(&export_root) {
                path
            } else {
                safe_child(&export_root, &relative_to(&root, &path))?
            };
            let mut guard = claimed.lock().expect("the claimed list");
            let (target_path, action) = resolve_destination(&target_path, &policy, &mut guard)?;
            drop(guard);
            if action == "skip" {
                writes.push(json!({
                    "path": target_path.display().to_string(),
                    "kind": kind,
                    "action": action,
                    "bytes": bytes.len(),
                    "note": note,
                }));
                return Ok(());
            }
            if !dry_run {
                write_file(&target_path, &bytes)?;
            }
            writes.push(json!({
                "path": target_path.display().to_string(),
                "kind": kind,
                "action": action,
                "bytes": bytes.len(),
                "note": note,
            }));
            Ok(())
        };

        let art: BTreeMap<String, String> = item
            .art
            .iter()
            .map(|(role, path)| {
                (
                    role.clone(),
                    path.file_name()
                        .map(|name| name.to_string_lossy().to_string())
                        .unwrap_or_else(|| path.to_string_lossy().to_string()),
                )
            })
            .collect();

        match item.kind.as_str() {
            "episode" => {
                let show_name = render_template(&show_folder, &values)?;
                let show_root = PathBuf::from(&show_name);
                let show_document = build_show_document(&target, &meta, &art);
                let show_path = safe_child(&export_root, &show_root.join(render_template(&show_nfo, &values)?))?;
                if let Err(error) = plan(show_path, "nfo", write_xml(&show_document, xml_indent, true).into_bytes(), "show metadata".into()) {
                    errors.push(error);
                }
                for (role, path) in &item.art {
                    let name = match role.as_str() {
                        "poster" => poster_name.clone(),
                        "fanart" => fanart_name.clone(),
                        "banner" => banner_name.clone(),
                        _ => continue,
                    };
                    let extension = path
                        .extension()
                        .map(|extension| extension.to_string_lossy().to_string())
                        .unwrap_or_else(|| "jpg".to_string());
                    let bytes = read_file(path)?;
                    let relative = show_root.join(format!("{name}.{extension}"));
                    if let Err(error) = plan(safe_child(&export_root, &relative)?, "art", bytes, format!("{role} art")) {
                        errors.push(error);
                    }
                }
                let season_name = render_template(&season_folder, &values)?;
                let episode_relative = PathBuf::from(&show_name)
                    .join(season_name)
                    .join(render_template(&episode_nfo, &values)?);
                let document = build_episode_document(&target, &meta);
                if let Err(error) = plan(
                    safe_child(&export_root, &episode_relative)?,
                    "nfo",
                    write_xml(&document, xml_indent, true).into_bytes(),
                    "episode metadata".into(),
                ) {
                    errors.push(error);
                }
            }
            _ => {
                let folder = render_template(&movie_folder, &values)?;
                let folder_path = PathBuf::from(&folder);
                for (role, path) in &item.art {
                    let name = match role.as_str() {
                        "poster" => poster_name.clone(),
                        "fanart" => fanart_name.clone(),
                        "banner" => banner_name.clone(),
                        _ => continue,
                    };
                    let extension = path
                        .extension()
                        .map(|extension| extension.to_string_lossy().to_string())
                        .unwrap_or_else(|| "jpg".to_string());
                    let bytes = read_file(path)?;
                    let relative = folder_path.join(format!("{name}.{extension}"));
                    if let Err(error) = plan(safe_child(&export_root, &relative)?, "art", bytes, format!("{role} art")) {
                        errors.push(error);
                    }
                }
                let cover = item.cover.clone().or_else(|| {
                    item.art
                        .get("poster")
                        .and_then(|path| read_file(path).ok())
                        .map(|bytes| {
                            build_cover(
                                image_mime(&bytes)
                                    .unwrap_or("application/octet-stream")
                                    .to_string(),
                                bytes,
                            )
                        })
                });
                let mut document_art = art.clone();
                if let Some(cover) = &cover {
                    let extension = match cover.mime.as_str() {
                        "image/png" => "png",
                        "image/gif" => "gif",
                        "image/bmp" => "bmp",
                        "image/webp" => "webp",
                        _ => "jpg",
                    };
                    document_art
                        .entry("poster".into())
                        .or_insert_with(|| format!("{poster_name}.{extension}"));
                }
                let document = build_movie_document(&target, &meta, &document_art);
                let relative = folder_path.join(render_template(&movie_nfo, &values)?);
                if let Err(error) = plan(
                    safe_child(&export_root, &relative)?,
                    "nfo",
                    write_xml(&document, xml_indent, true).into_bytes(),
                    if item.kind == "disc" {
                        "disc metadata".into()
                    } else {
                        "movie metadata".into()
                    },
                ) {
                    errors.push(error);
                }
                if embed {
                    if let (Some(cover), true) = (cover.clone(), item.path.is_file()) {
                        let container = extension_of(&item.path);
                        if matches!(
                            container.as_str(),
                            "mkv" | "mka" | "webm" | "flac" | "mp4" | "mov" | "m4v" | "m4a" | "m4b" | "qt"
                        ) {
                            match embed_into(&item.path, &cover, &item.path) {
                                Ok(bytes) => {
                                    if !dry_run {
                                        write_file(&item.path, &bytes)?;
                                    }
                                    writes.push(json!({
                                        "path": item.path.display().to_string(),
                                        "kind": "embed",
                                        "action": if dry_run { "plan" } else { "write" },
                                        "bytes": bytes.len(),
                                        "note": "embedded cover",
                                    }));
                                }
                                Err(error) => errors.push(error),
                            }
                        }
                    }
                }
            }
        }
        Ok(json!({
            "path": item.path.display().to_string(),
            "kind": item.kind,
            "title": meta.title,
            "writes": writes,
            "errors": errors,
        }))
    });

    let mut written = 0;
    let mut skipped = 0;
    let mut all_errors: Vec<String> = Vec::new();
    let mut reports = Vec::new();
    for result in plans {
        match result {
            Ok(report) => {
                let errors = report["errors"]
                    .as_array()
                    .map(|values| {
                        values
                            .iter()
                            .filter_map(|value| value.as_str())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                for error in errors {
                    all_errors.push(format!("{}: {error}", report["path"].as_str().unwrap_or("")));
                }
                if let Some(writes) = report["writes"].as_array() {
                    for write in writes {
                        match write["action"].as_str() {
                            Some("skip") => skipped += 1,
                            _ => written += 1,
                        }
                    }
                }
                reports.push(report);
            }
            Err(error) => all_errors.push(error),
        }
    }
    Ok(json!({
        "operation": "library_export",
        "action": "export",
        "target": target,
        "dry_run": dry_run,
        "root": root.display().to_string(),
        "output": export_root.display().to_string(),
        "items": reports.len(),
        "written": written,
        "skipped": skipped,
        "plans": reports,
        "errors": all_errors,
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
