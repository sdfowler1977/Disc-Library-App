//! RFC 8259 JSON parser, serializer, duplicate-key validator, and value
//! conversion helpers built in-house for shared CLI, bridge, and RPC adapters.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

/// Maximum JSON container nesting depth accepted by the parser.
pub const MAX_DEPTH: usize = 128;

/// Ordered JSON object map (lexicographic key order, matching canonical digests
/// and deterministic serialization).
pub type JsonObject = BTreeMap<String, JsonValue>;

/// Exact RFC 8259 JSON number preserving arbitrary integer and decimal
/// precision as its validated source lexeme.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonNumber {
    raw: String,
}

impl JsonNumber {
    /// Construct a JSON number from an unsigned 64-bit integer.
    pub fn from_u64(value: u64) -> Self {
        Self {
            raw: value.to_string(),
        }
    }

    /// Construct a JSON number from a signed 64-bit integer.
    pub fn from_i64(value: i64) -> Self {
        Self {
            raw: value.to_string(),
        }
    }

    /// Construct a JSON number from an unsigned 128-bit integer.
    pub fn from_u128(value: u128) -> Self {
        Self {
            raw: value.to_string(),
        }
    }

    /// Construct a JSON number from a signed 128-bit integer.
    pub fn from_i128(value: i128) -> Self {
        Self {
            raw: value.to_string(),
        }
    }

    /// Construct a JSON number from a finite IEEE 754 `f64` using shortest
    /// exact round-trip decimal formatting. Returns `None` for NaN or infinity.
    pub fn from_f64(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        let mut raw = value.to_string();
        if !raw.contains('.') && !raw.contains('e') && !raw.contains('E') {
            raw.push_str(".0");
        }
        Some(Self { raw })
    }

    /// Validate and construct a JSON number from a raw RFC 8259 numeric token.
    pub fn parse_raw(raw: &str) -> Result<Self, String> {
        let mut parser = JsonParser::new(raw, false);
        let value = parser.parse_number()?;
        if parser.pos != parser.bytes.len() {
            return Err(format!("invalid JSON number {raw:?}"));
        }
        match value {
            JsonValue::Number(num) => Ok(num),
            _ => Err(format!("invalid JSON number {raw:?}")),
        }
    }

    /// Return the exact raw RFC 8259 numeric token string.
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// True if the number has no fractional part or exponent.
    pub fn is_integer(&self) -> bool {
        !self.raw.contains('.') && !self.raw.contains('e') && !self.raw.contains('E')
    }

    /// Parse as an exact unsigned 64-bit integer when representable.
    pub fn as_u64(&self) -> Option<u64> {
        self.raw.parse::<u64>().ok()
    }

    /// Parse as an exact signed 64-bit integer when representable.
    pub fn as_i64(&self) -> Option<i64> {
        self.raw.parse::<i64>().ok()
    }

    /// Parse as an exact unsigned 128-bit integer when representable.
    pub fn as_u128(&self) -> Option<u128> {
        self.raw.parse::<u128>().ok()
    }

    /// Parse as an exact signed 128-bit integer when representable.
    pub fn as_i128(&self) -> Option<i128> {
        self.raw.parse::<i128>().ok()
    }

    /// Parse as a finite IEEE 754 `f64` using exact decimal-to-binary64 rounding.
    pub fn as_f64(&self) -> Option<f64> {
        self.raw.parse::<f64>().ok().filter(|v| v.is_finite())
    }

    /// Convert to a `serde_json::Number` without losing integer or decimal precision.
    pub fn to_serde_number(&self) -> Result<serde_json::Number, String> {
        if self.is_integer() && self.raw != "-0" {
            if let Some(u) = self.as_u64() {
                return Ok(serde_json::Number::from(u));
            }
            if let Some(i) = self.as_i64() {
                return Ok(serde_json::Number::from(i));
            }
            if let Some(u) = self.as_u128() {
                if let Some(num) = serde_json::Number::from_u128(u) {
                    return Ok(num);
                }
            }
            if let Some(i) = self.as_i128() {
                if let Some(num) = serde_json::Number::from_i128(i) {
                    return Ok(num);
                }
            }
        } else if self.raw != "-0" {
            if let Some(f) = self.as_f64() {
                if let Some(num) = serde_json::Number::from_f64(f) {
                    if num.as_str() == self.raw {
                        return Ok(num);
                    }
                }
            }
        }
        self.raw
            .parse::<serde_json::Number>()
            .map_err(|e| format!("invalid JSON number {:?}: {e}", self.raw))
    }

    /// Construct losslessly from a `serde_json::Number`.
    pub fn from_serde_number(number: &serde_json::Number) -> Self {
        Self {
            raw: number.as_str().to_owned(),
        }
    }
}

impl fmt::Display for JsonNumber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.raw)
    }
}

/// One JSON value as specified by RFC 8259.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(JsonNumber),
    String(String),
    Array(Vec<JsonValue>),
    Object(JsonObject),
}

impl JsonValue {
    /// Construct a JSON integer from `u64`.
    pub fn uint(value: u64) -> Self {
        Self::Number(JsonNumber::from_u64(value))
    }

    /// Construct a JSON integer from `i64`.
    pub fn int(value: i64) -> Self {
        Self::Number(JsonNumber::from_i64(value))
    }

    /// Construct a JSON float from `f64` (`Null` if non-finite).
    pub fn float(value: f64) -> Self {
        JsonNumber::from_f64(value).map_or(Self::Null, Self::Number)
    }

    /// Construct a JSON object from `(key, value)` pairs.
    pub fn object<K, I>(entries: I) -> Self
    where
        K: Into<String>,
        I: IntoIterator<Item = (K, JsonValue)>,
    {
        let mut map = BTreeMap::new();
        for (key, value) in entries {
            map.insert(key.into(), value);
        }
        Self::Object(map)
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    pub fn is_bool(&self) -> bool {
        matches!(self, Self::Bool(_))
    }

    pub fn is_number(&self) -> bool {
        matches!(self, Self::Number(_))
    }

    pub fn is_string(&self) -> bool {
        matches!(self, Self::String(_))
    }

    pub fn is_array(&self) -> bool {
        matches!(self, Self::Array(_))
    }

    pub fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_number(&self) -> Option<&JsonNumber> {
        match self {
            Self::Number(n) => Some(n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        self.as_number()?.as_u64()
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_number()?.as_i64()
    }

    pub fn as_u128(&self) -> Option<u128> {
        self.as_number()?.as_u128()
    }

    pub fn as_i128(&self) -> Option<i128> {
        self.as_number()?.as_i128()
    }

    pub fn as_f64(&self) -> Option<f64> {
        self.as_number()?.as_f64()
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_array_mut(&mut self) -> Option<&mut Vec<JsonValue>> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&JsonObject> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn as_object_mut(&mut self) -> Option<&mut JsonObject> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut JsonValue> {
        self.as_object_mut()?.get_mut(key)
    }

    pub fn set(&mut self, key: impl Into<String>, value: JsonValue) {
        if let Self::Object(map) = self {
            map.insert(key.into(), value);
        }
    }

    /// Serialize to compact RFC 8259 JSON with deterministic sorted object keys.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        write_value(self, &mut out, None, 0);
        out
    }

    /// Serialize to pretty-printed (2-space indented) RFC 8259 JSON with
    /// deterministic sorted object keys.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        write_value(self, &mut out, Some(2), 0);
        out
    }

    /// Serialize to compact UTF-8 JSON bytes.
    pub fn to_json_vec(&self) -> Vec<u8> {
        self.to_json_string().into_bytes()
    }

    /// Convert to `serde_json::Value` preserving exact numeric precision and
    /// object key ordering.
    pub fn to_serde_value(&self) -> Result<serde_json::Value, String> {
        Ok(match self {
            Self::Null => serde_json::Value::Null,
            Self::Bool(flag) => serde_json::Value::Bool(*flag),
            Self::Number(num) => serde_json::Value::Number(num.to_serde_number()?),
            Self::String(text) => serde_json::Value::String(text.clone()),
            Self::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.to_serde_value()?);
                }
                serde_json::Value::Array(out)
            }
            Self::Object(map) => {
                let mut out = serde_json::Map::new();
                for (key, value) in map {
                    out.insert(key.clone(), value.to_serde_value()?);
                }
                serde_json::Value::Object(out)
            }
        })
    }

    /// Construct losslessly from `serde_json::Value`.
    pub fn from_serde_value(value: &serde_json::Value) -> Self {
        match value {
            serde_json::Value::Null => Self::Null,
            serde_json::Value::Bool(flag) => Self::Bool(*flag),
            serde_json::Value::Number(num) => Self::Number(JsonNumber::from_serde_number(num)),
            serde_json::Value::String(text) => Self::String(text.clone()),
            serde_json::Value::Array(items) => {
                Self::Array(items.iter().map(Self::from_serde_value).collect())
            }
            serde_json::Value::Object(map) => {
                let mut out = BTreeMap::new();
                for (key, val) in map {
                    out.insert(key.clone(), Self::from_serde_value(val));
                }
                Self::Object(out)
            }
        }
    }
}

impl fmt::Display for JsonValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_json_string())
    }
}

// ---------------------------------------------------------------------------
// RFC 8259 Parser
// ---------------------------------------------------------------------------

struct JsonParser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
    reject_duplicates: bool,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str, reject_duplicates: bool) -> Self {
        Self {
            text,
            bytes: text.as_bytes(),
            pos: 0,
            depth: 0,
            reject_duplicates,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.peek() {
            self.pos += 1;
        }
    }

    fn parse_root(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let value = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!(
                "trailing characters after JSON value at byte offset {}",
                self.pos
            ));
        }
        Ok(value)
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let byte = self
            .peek()
            .ok_or_else(|| "unexpected end of JSON input".to_owned())?;
        match byte {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "unexpected JSON byte 0x{other:02x} at byte offset {}",
                self.pos
            )),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], value: JsonValue) -> Result<JsonValue, String> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(value)
        } else {
            Err(format!("invalid JSON literal at byte offset {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!(
                "expected '\"' to start JSON string at byte offset {}",
                self.pos
            ));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                out.push_str(&self.text[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                out.push_str(&self.text[chunk_start..self.pos]);
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "truncated JSON string escape".to_owned())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(
                                    "unpaired high UTF-16 surrogate in JSON string".to_owned()
                                );
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(
                                    "invalid low UTF-16 surrogate in JSON string".to_owned()
                                );
                            }
                            let combined = 0x10000
                                + (((u32::from(code) - 0xD800) << 10)
                                    | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(combined).ok_or_else(|| {
                                "invalid Unicode scalar from UTF-16 surrogate pair".to_owned()
                            })?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("unpaired low UTF-16 surrogate in JSON string".to_owned());
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                "invalid Unicode scalar in JSON string".to_owned()
                            })?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!(
                            "invalid JSON escape '\\{}' at byte offset {}",
                            other as char,
                            self.pos.saturating_sub(1)
                        ));
                    }
                }
                chunk_start = self.pos;
            } else if b < 0x20 {
                return Err(format!(
                    "unescaped control character 0x{b:02x} in JSON string at byte offset {}",
                    self.pos
                ));
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated JSON string".to_owned())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape in JSON string".to_owned());
        }
        let mut value = 0u16;
        for i in 0..4 {
            let digit = match self.bytes[self.pos + i] {
                b @ b'0'..=b'9' => u16::from(b - b'0'),
                b @ b'a'..=b'f' => u16::from(b - b'a' + 10),
                b @ b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(format!(
                        "invalid hex digit in \\uXXXX escape at byte offset {}",
                        self.pos + i
                    ));
                }
            };
            value = (value << 4) | digit;
        }
        self.pos += 4;
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("leading zero in JSON number at byte offset {start}"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at byte offset {start}")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!(
                    "expected digit after decimal point at byte offset {}",
                    self.pos
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!(
                    "expected digit in JSON exponent at byte offset {}",
                    self.pos
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = self.text[start..self.pos].to_owned();
        Ok(JsonValue::Number(JsonNumber { raw }))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(format!("JSON nesting depth exceeds {MAX_DEPTH}"));
        }
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or ']' in JSON array at byte offset {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(format!("JSON nesting depth exceeds {MAX_DEPTH}"));
        }
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!(
                    "expected string key in JSON object at byte offset {}",
                    self.pos
                ));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!(
                    "expected ':' after JSON object key at byte offset {}",
                    self.pos
                ));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            if self.reject_duplicates && map.contains_key(&key) {
                return Err(format!("Duplicate JSON key {key:?}"));
            }
            map.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in JSON object at byte offset {}",
                        self.pos
                    ));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public parsing and duplicate-key validation entrypoints
// ---------------------------------------------------------------------------

/// Parse an RFC 8259 JSON string into a [`JsonValue`].
pub fn parse_str(text: &str) -> Result<JsonValue, String> {
    JsonParser::new(text, false).parse_root()
}

/// Parse an RFC 8259 JSON UTF-8 byte slice into a [`JsonValue`].
pub fn parse_slice(bytes: &[u8]) -> Result<JsonValue, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 JSON input: {e}"))?;
    parse_str(text)
}

/// Parse an RFC 8259 JSON string, rejecting duplicate keys in any object.
pub fn parse_str_no_duplicates(text: &str) -> Result<JsonValue, String> {
    JsonParser::new(text, true).parse_root()
}

/// Parse an RFC 8259 JSON UTF-8 byte slice, rejecting duplicate keys in any object.
pub fn parse_slice_no_duplicates(bytes: &[u8]) -> Result<JsonValue, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 JSON input: {e}"))?;
    parse_str_no_duplicates(text)
}

/// Scan raw JSON bytes for duplicate keys in any object using the in-house
/// RFC 8259 string decoder (handling Unicode escapes and surrogate pairs).
/// Non-UTF-8 or syntactically invalid inputs return `Ok(())` so the subsequent
/// JSON parse reports the syntax error with the appropriate protocol error code.
pub fn check_no_duplicate_keys(raw: &[u8]) -> Result<(), String> {
    let Ok(text) = std::str::from_utf8(raw) else {
        return Ok(());
    };
    let bytes = text.as_bytes();
    let mut stack: Vec<Option<(BTreeSet<String>, bool)>> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'{' => {
                if let Some(Some((_, exp))) = stack.last_mut() {
                    *exp = false;
                }
                stack.push(Some((BTreeSet::new(), true)));
                i += 1;
            }
            b'}' => {
                let _ = stack.pop();
                i += 1;
            }
            b'[' => {
                if let Some(Some((_, exp))) = stack.last_mut() {
                    *exp = false;
                }
                stack.push(None);
                i += 1;
            }
            b']' => {
                let _ = stack.pop();
                i += 1;
            }
            b',' => {
                if let Some(Some((_, exp))) = stack.last_mut() {
                    *exp = true;
                }
                i += 1;
            }
            b'"' => {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    match bytes[i] {
                        b'\\' => i = (i + 2).min(bytes.len()),
                        b'"' => {
                            i += 1;
                            break;
                        }
                        _ => i += 1,
                    }
                }
                if let Some(Some((seen, exp))) = stack.last_mut() {
                    if *exp {
                        *exp = false;
                        if let Ok(decoded) = parse_string_literal(&text[start..i]) {
                            if !seen.insert(decoded.clone()) {
                                return Err(format!("Duplicate JSON key {decoded:?}"));
                            }
                        }
                    }
                }
            }
            _ => i += 1,
        }
    }
    Ok(())
}

fn parse_string_literal(literal: &str) -> Result<String, String> {
    let mut parser = JsonParser::new(literal, false);
    let value = parser.parse_string()?;
    if parser.pos != parser.bytes.len() {
        return Err("trailing bytes after JSON string literal".to_owned());
    }
    Ok(value)
}

// ---------------------------------------------------------------------------
// RFC 8259 Serializer
// ---------------------------------------------------------------------------

fn push_spaces(out: &mut String, count: usize) {
    for _ in 0..count {
        out.push(' ');
    }
}

/// Write a JSON-escaped quoted string into `out` per RFC 8259.
pub fn write_json_string(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_value(value: &JsonValue, out: &mut String, indent: Option<usize>, depth: usize) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Number(num) => out.push_str(num.as_str()),
        JsonValue::String(s) => write_json_string(out, s),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Some(step) = indent {
                    out.push('\n');
                    push_spaces(out, (depth + 1) * step);
                }
                write_value(item, out, indent, depth + 1);
            }
            if let Some(step) = indent {
                out.push('\n');
                push_spaces(out, depth * step);
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (idx, (key, val)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Some(step) = indent {
                    out.push('\n');
                    push_spaces(out, (depth + 1) * step);
                }
                write_json_string(out, key);
                out.push(':');
                if indent.is_some() {
                    out.push(' ');
                }
                write_value(val, out, indent, depth + 1);
            }
            if let Some(step) = indent {
                out.push('\n');
                push_spaces(out, depth * step);
            }
            out.push('}');
        }
    }
}

fn write_serde_value(
    value: &serde_json::Value,
    out: &mut String,
    indent: Option<usize>,
    depth: usize,
) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(true) => out.push_str("true"),
        serde_json::Value::Bool(false) => out.push_str("false"),
        serde_json::Value::Number(num) => out.push_str(num.as_str()),
        serde_json::Value::String(s) => write_json_string(out, s),
        serde_json::Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Some(step) = indent {
                    out.push('\n');
                    push_spaces(out, (depth + 1) * step);
                }
                write_serde_value(item, out, indent, depth + 1);
            }
            if let Some(step) = indent {
                out.push('\n');
                push_spaces(out, depth * step);
            }
            out.push(']');
        }
        serde_json::Value::Object(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (idx, (key, val)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Some(step) = indent {
                    out.push('\n');
                    push_spaces(out, (depth + 1) * step);
                }
                write_json_string(out, key);
                out.push(':');
                if indent.is_some() {
                    out.push(' ');
                }
                write_serde_value(val, out, indent, depth + 1);
            }
            if let Some(step) = indent {
                out.push('\n');
                push_spaces(out, depth * step);
            }
            out.push('}');
        }
    }
}

// ---------------------------------------------------------------------------
// Shared CLI / Bridge / RPC Adapter Helpers
// ---------------------------------------------------------------------------

/// Parse an RFC 8259 JSON string using the in-house parser and convert to a
/// `serde_json::Value` for downstream engines that still accept it.
pub fn parse_str_to_serde(text: &str) -> Result<serde_json::Value, String> {
    parse_str(text)?.to_serde_value()
}

/// Parse an RFC 8259 JSON UTF-8 byte slice using the in-house parser and
/// convert to a `serde_json::Value`.
pub fn parse_slice_to_serde(bytes: &[u8]) -> Result<serde_json::Value, String> {
    parse_slice(bytes)?.to_serde_value()
}

/// Parse an RFC 8259 JSON string into a `serde_json::Map<String, Value>`,
/// rejecting non-object root values.
pub fn parse_str_to_serde_map(
    text: &str,
) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    match parse_str_to_serde(text)? {
        serde_json::Value::Object(map) => Ok(map),
        _ => Err("expected a JSON object".to_owned()),
    }
}

/// Parse a JSON object of `String -> String` pairs from UTF-8 bytes using the
/// in-house parser.
pub fn parse_string_map_slice(bytes: &[u8]) -> Result<BTreeMap<String, String>, String> {
    let parsed = parse_slice(bytes)?;
    let obj = parsed
        .as_object()
        .ok_or_else(|| "expected a JSON object".to_owned())?;
    let mut out = BTreeMap::new();
    for (key, val) in obj {
        let text = val
            .as_str()
            .ok_or_else(|| format!("expected string value for key {key:?}"))?;
        out.insert(key.clone(), text.to_owned());
    }
    Ok(out)
}

/// Serialize a `BTreeMap<String, String>` to compact UTF-8 JSON bytes using
/// the in-house serializer.
pub fn serialize_string_map_vec(map: &BTreeMap<String, String>) -> Vec<u8> {
    let mut out = String::new();
    out.push('{');
    for (idx, (key, val)) in map.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_string(&mut out, key);
        out.push(':');
        write_json_string(&mut out, val);
    }
    out.push('}');
    out.into_bytes()
}

/// Serialize a `serde_json::Value` to compact RFC 8259 JSON using the in-house
/// serializer (sorted keys, exact numeric tokens, RFC 8259 string escaping).
pub fn to_string_from_serde(value: &serde_json::Value) -> String {
    let mut out = String::new();
    write_serde_value(value, &mut out, None, 0);
    out
}

/// Serialize a `serde_json::Value` to pretty-printed (2-space indented) RFC 8259
/// JSON using the in-house serializer.
pub fn to_string_pretty_from_serde(value: &serde_json::Value) -> String {
    let mut out = String::new();
    write_serde_value(value, &mut out, Some(2), 0);
    out
}
