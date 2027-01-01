//! Posterize effect: reduce every colour channel to a number of levels.
//!
//! The engine puts the red, green and blue channel of every pixel onto a
//! fixed ladder of levels, so a photograph reads as flat bands of colour
//! instead of a continuous tone. Alpha is never touched, so a picture that
//! carries alpha keeps it.
//!
//! A dither breaks the banding up. A strength blends the ladder back towards
//! the original picture, so the effect can be dialled in. Keyframes carry the
//! ladder and the strength over time, and an active time range bounds the
//! part of a clip the effect runs in.
//!
//! Execution uses runtime-dispatched CPU SIMD kernels (x86 AVX-512F, AVX2,
//! SSE4.1; Arm64 NEON; deterministic scalar fallback) across multicore worker
//! bands, with optional GPU/NPU negotiation for eligible linear-affine
//! single-level work and truthful per-operation fallback receipts (R4/R16/R20).
//! This module has zero third-party crate dependencies (R1).

use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Index;
use std::time::Instant;

type R<T> = Result<T, String>;

/// The name the operation surface uses.
pub const OPERATION: &str = "posterize_effect";

/// The dithers the posterizer can carry.
pub const DITHER_MODES: &[&str] = &["none", "ordered", "floyd_steinberg"];

/// The compute accelerator preferences the posterizer can carry.
pub const ACCELERATOR_MODES: &[&str] = &["auto", "gpu", "npu", "simd", "cpu"];

/// The curves a keyframe can ease along.
pub const EASING_MODES: &[&str] = &["ease_in_out", "linear", "ease_in", "ease_out", "hold"];

/// Default video output bitrate in kilobits per second (matches sibling picture
/// operations' `chroma_key::DEFAULT_BITRATE_KBPS`).
pub const DEFAULT_BITRATE_KBPS: u32 = 8000;

/// The fewest levels a channel may be reduced to.
///
/// Published reference: the GIMP Posterize filter defines a control range of
/// `2..=256` levels per channel. `MIN_LEVELS = 1` is a product-defined
/// extension below that 2-level published floor (`0` levels cannot represent
/// any colour value). At `levels == 1` every RGB channel quantizes to the
/// single tone midpoint `(maximum * 0.5).round()` (`128` for 8-bit `[0, 255]`,
/// `32768` for 16-bit `[0, 65535]`). For `levels >= 2`, the uniform
/// quantization ladder spans `[0, maximum]` with step
/// `maximum / (levels - 1)`. No upper ceiling is enforced beyond the `u32`
/// integer width (`u32::MAX = 4_294_967_295`), so levels above `256` (such as
/// `65536` for 16-bit sources) are also accepted.
pub const MIN_LEVELS: u32 = 1;

/// The fields one posterize request carries.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "levels",
    "dither",
    "strength",
    "keyframes",
    "start_seconds",
    "end_seconds",
    "workers",
    "accelerator",
    "bitrate_kbps",
];

// ---------------------------------------------------------------------------
// Product-owned RFC 8259 JSON representation, parser, and serializer (R1)
// ---------------------------------------------------------------------------

/// Self-owned JSON value used by the posterize engine and its tests without
/// any third-party crate dependency.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

static NULL_JSON: JsonValue = JsonValue::Null;

impl JsonValue {
    /// Construct a JSON object from key/value pairs.
    pub fn object<I, K>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (K, JsonValue)>,
        K: Into<String>,
    {
        let mut map = BTreeMap::new();
        for (k, v) in pairs {
            map.insert(k.into(), v);
        }
        Self::Object(map)
    }

    /// Construct a JSON array from items.
    pub fn array<I>(items: I) -> Self
    where
        I: IntoIterator<Item = JsonValue>,
    {
        Self::Array(items.into_iter().collect())
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[allow(dead_code)]
    pub fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }

    #[allow(dead_code)]
    pub fn is_array(&self) -> bool {
        matches!(self, Self::Array(_))
    }

    #[allow(dead_code)]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(n) => Some(*n),
            Self::Int(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            Self::Uint(n) => i64::try_from(*n).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(n) => Some(*n),
            Self::Int(n) => Some(*n as f64),
            Self::Uint(n) => Some(*n as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(list) => Some(list.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn as_object_mut(&mut self) -> Option<&mut BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Serialize this value into canonical RFC 8259 JSON text.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Int(n) => {
                use fmt::Write as _;
                let _ = write!(out, "{n}");
            }
            Self::Uint(n) => {
                use fmt::Write as _;
                let _ = write!(out, "{n}");
            }
            Self::Float(n) => {
                if !n.is_finite() {
                    out.push_str("null");
                } else {
                    let s = n.to_string();
                    out.push_str(&s);
                    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                        out.push_str(".0");
                    }
                }
            }
            Self::Str(s) => write_json_str(s, out),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (key, value)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(key, out);
                    out.push(':');
                    value.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_str(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

impl fmt::Display for JsonValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_json_string())
    }
}

impl Index<&str> for JsonValue {
    type Output = JsonValue;
    fn index(&self, key: &str) -> &Self::Output {
        self.get(key).unwrap_or(&NULL_JSON)
    }
}

impl Index<usize> for JsonValue {
    type Output = JsonValue;
    fn index(&self, index: usize) -> &Self::Output {
        match self {
            Self::Array(list) => list.get(index).unwrap_or(&NULL_JSON),
            _ => &NULL_JSON,
        }
    }
}

impl From<bool> for JsonValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<i32> for JsonValue {
    fn from(v: i32) -> Self {
        if v >= 0 {
            Self::Uint(v as u64)
        } else {
            Self::Int(i64::from(v))
        }
    }
}
impl From<i64> for JsonValue {
    fn from(v: i64) -> Self {
        if v >= 0 {
            Self::Uint(v as u64)
        } else {
            Self::Int(v)
        }
    }
}
impl From<u32> for JsonValue {
    fn from(v: u32) -> Self {
        Self::Uint(u64::from(v))
    }
}
impl From<u64> for JsonValue {
    fn from(v: u64) -> Self {
        Self::Uint(v)
    }
}
impl From<usize> for JsonValue {
    fn from(v: usize) -> Self {
        Self::Uint(v as u64)
    }
}
impl From<f64> for JsonValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}
impl From<&str> for JsonValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_owned())
    }
}
impl From<String> for JsonValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}
impl From<&std::path::Path> for JsonValue {
    fn from(v: &std::path::Path) -> Self {
        Self::Str(v.to_string_lossy().into_owned())
    }
}
impl From<&std::path::PathBuf> for JsonValue {
    fn from(v: &std::path::PathBuf) -> Self {
        Self::Str(v.to_string_lossy().into_owned())
    }
}
impl<T: Into<JsonValue>> From<Option<T>> for JsonValue {
    fn from(v: Option<T>) -> Self {
        match v {
            Some(inner) => inner.into(),
            None => Self::Null,
        }
    }
}
impl<T: Into<JsonValue>> From<Vec<T>> for JsonValue {
    fn from(v: Vec<T>) -> Self {
        Self::Array(v.into_iter().map(Into::into).collect())
    }
}

/// Parse one RFC 8259 JSON document into `JsonValue` using only the Rust
/// standard library.
pub fn parse_json(text: &str) -> R<JsonValue> {
    let mut parser = JsonParser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err("JSON document contains trailing characters".into());
    }
    Ok(value)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, expected: u8) -> R<()> {
        match self.next() {
            Some(b) if b == expected => Ok(()),
            found => Err(format!(
                "JSON expected '{}', found {:?}",
                expected as char,
                found.map(|b| b as char)
            )),
        }
    }

    fn parse_value(&mut self) -> R<JsonValue> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(format!("Unexpected JSON byte '{}'", b as char)),
            None => Err("Unexpected end of JSON input".into()),
        }
    }

    fn parse_literal(&mut self, word: &[u8], value: JsonValue) -> R<JsonValue> {
        for &wanted in word {
            self.expect(wanted)?;
        }
        Ok(value)
    }

    fn parse_object(&mut self) -> R<JsonValue> {
        self.expect(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err("JSON object key must be a string".into());
            }
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect(b':')?;
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err("JSON object expected ',' or '}'".into()),
            }
        }
    }

    fn parse_array(&mut self) -> R<JsonValue> {
        self.expect(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err("JSON array expected ',' or ']'".into()),
            }
        }
    }

    fn parse_hex4(&mut self) -> R<u16> {
        let mut value = 0u16;
        for _ in 0..4 {
            let b = self.next().ok_or("Truncated \\u escape in JSON string")?;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err("Invalid hex digit in JSON \\u escape".into()),
            };
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn parse_string(&mut self) -> R<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.next().ok_or("Truncated escape in JSON string")?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                return Err("Expected low surrogate after high surrogate".into());
                            }
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("Invalid UTF-16 low surrogate in JSON string".into());
                            }
                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or("Invalid Unicode scalar from JSON surrogate pair")?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or("Invalid Unicode scalar in JSON \\u escape")?;
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("Unsupported JSON escape '\\{}'", other as char)),
                }
                continue;
            }
            if b < 0x20 {
                return Err("Unescaped control byte in JSON string".into());
            }
            let rest = std::str::from_utf8(&self.bytes[self.pos..])
                .map_err(|_| "Invalid UTF-8 in JSON string")?;
            let ch = rest.chars().next().ok_or("Unexpected end of JSON string")?;
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err("Unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> R<JsonValue> {
        let start = self.pos;
        let negative = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("Invalid JSON number".into()),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("Invalid fractional JSON number".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("Invalid exponent in JSON number".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "Invalid UTF-8 in JSON number")?;
        if !is_float {
            if negative {
                if let Ok(n) = slice.parse::<i64>() {
                    return Ok(JsonValue::Int(n));
                }
            } else if let Ok(n) = slice.parse::<u64>() {
                return Ok(JsonValue::Uint(n));
            }
        }
        let f = slice
            .parse::<f64>()
            .map_err(|_| format!("Invalid JSON float '{slice}'"))?;
        if !f.is_finite() {
            return Err(format!("JSON number '{slice}' is not finite"));
        }
        Ok(JsonValue::Float(f))
    }
}

/// Parse the positive 32-bit unsigned `bitrate_kbps` field (`1..=u32::MAX`,
/// default `DEFAULT_BITRATE_KBPS = 8000`).
pub fn parse_bitrate_kbps(request: &JsonValue) -> R<u32> {
    match request.get("bitrate_kbps") {
        None => Ok(DEFAULT_BITRATE_KBPS),
        Some(value) => value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                format!("bitrate_kbps carries {value}, which must be a positive whole number")
            }),
    }
}

// ---------------------------------------------------------------------------
// Domain enums, keyframes, settings, and validation
// ---------------------------------------------------------------------------

/// The dither a posterizer can carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitherMode {
    /// No dither. The ladder shows as flat bands.
    None,
    /// A fixed Bayer threshold before every sample is quantized.
    Ordered,
    /// The quantization residual is diffused into the neighbouring pixels.
    FloydSteinberg,
}

impl DitherMode {
    /// The name the surfaces carry.
    pub fn key(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Ordered => "ordered",
            Self::FloydSteinberg => "floyd_steinberg",
        }
    }

    /// Read a dither by name, ignoring case and surrounding space.
    pub fn parse(text: &str) -> Option<Self> {
        let name = text.trim();
        if name.eq_ignore_ascii_case("none") {
            Some(Self::None)
        } else if name.eq_ignore_ascii_case("ordered") {
            Some(Self::Ordered)
        } else if name.eq_ignore_ascii_case("floyd_steinberg")
            || name.eq_ignore_ascii_case("error_diffusion")
        {
            Some(Self::FloydSteinberg)
        } else {
            None
        }
    }
}

/// The compute accelerator preference a posterize request carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcceleratorMode {
    /// Use an eligible verified GPU/NPU when available within policy, else
    /// runtime-dispatched multicore CPU SIMD with deterministic scalar fallback.
    #[default]
    Auto,
    /// Prefer an eligible verified GPU with deterministic multicore CPU SIMD fallback.
    Gpu,
    /// Prefer an eligible verified NPU with deterministic multicore CPU SIMD fallback.
    Npu,
    /// Execute on runtime-dispatched multicore CPU SIMD vector kernels.
    Simd,
    /// Execute on deterministic scalar multicore CPU kernels (disable SIMD/GPU/NPU).
    Cpu,
}

impl AcceleratorMode {
    /// The name the surfaces carry.
    pub fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Npu => "npu",
            Self::Simd => "simd",
            Self::Cpu => "cpu",
        }
    }

    /// Read an accelerator preference from text, ignoring case and surrounding space.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "npu" => Ok(Self::Npu),
            "simd" => Ok(Self::Simd),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "accelerator is one of {}, got {other}",
                ACCELERATOR_MODES.join(", ")
            )),
        }
    }
}

/// The curve a keyframe eases along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Easing {
    /// The value eases in and out of the run.
    EaseInOut,
    /// The value runs in a straight line.
    Linear,
    /// The value eases into the run.
    EaseIn,
    /// The value eases out of the run.
    EaseOut,
    /// The value holds until the run ends.
    Hold,
}

impl Easing {
    /// The name the surfaces carry.
    pub fn key(self) -> &'static str {
        match self {
            Self::EaseInOut => "ease_in_out",
            Self::Linear => "linear",
            Self::EaseIn => "ease_in",
            Self::EaseOut => "ease_out",
            Self::Hold => "hold",
        }
    }

    /// Read a curve by name, ignoring case and surrounding space.
    pub fn parse(text: &str) -> Option<Self> {
        let name = text.trim();
        if name.eq_ignore_ascii_case("ease_in_out") || name.eq_ignore_ascii_case("auto") {
            Some(Self::EaseInOut)
        } else if name.eq_ignore_ascii_case("linear") {
            Some(Self::Linear)
        } else if name.eq_ignore_ascii_case("ease_in") {
            Some(Self::EaseIn)
        } else if name.eq_ignore_ascii_case("ease_out") {
            Some(Self::EaseOut)
        } else if name.eq_ignore_ascii_case("hold") || name.eq_ignore_ascii_case("step") {
            Some(Self::Hold)
        } else {
            None
        }
    }

    /// The share of the run the value has travelled at `progress`.
    fn travel(self, progress: f64) -> f64 {
        match self {
            Self::Linear => progress,
            Self::EaseIn => progress * progress,
            Self::EaseOut => 1.0 - (1.0 - progress) * (1.0 - progress),
            Self::EaseInOut => progress * progress * (3.0 - 2.0 * progress),
            Self::Hold => 0.0,
        }
    }
}

/// One moment of the source timeline the effect changes at.
#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    /// The moment on the source timeline, in milliseconds.
    pub time_ms: u64,
    /// The levels the channel is reduced to from this moment, or none to hold.
    pub levels: Option<u32>,
    /// The blend from this moment, or none to hold.
    pub strength: Option<f64>,
    /// The dither from this moment, or none to hold.
    pub dither: Option<DitherMode>,
    /// The curve the run that ends on this keyframe eases along.
    pub easing: Easing,
}

impl Keyframe {
    /// Read a keyframe from the plain form the surfaces carry.
    pub fn from_json(value: &JsonValue) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("A posterize keyframe must be a JSON object")?;
        let time_ms = object
            .get("time_ms")
            .and_then(JsonValue::as_u64)
            .ok_or("A posterize keyframe needs time_ms in whole milliseconds")?;
        let levels = match object.get("levels") {
            None | Some(JsonValue::Null) => None,
            Some(value) => {
                let levels = value
                    .as_u64()
                    .ok_or_else(|| format!("levels must be a whole number, got {value}"))?;
                let levels = u32::try_from(levels)
                    .map_err(|_| format!("levels carries {levels}, which is out of range"))?;
                if levels < MIN_LEVELS {
                    return Err(format!(
                        "levels must be at least {MIN_LEVELS}, got {levels}"
                    ));
                }
                Some(levels)
            }
        };
        let strength = match object.get("strength") {
            None | Some(JsonValue::Null) => None,
            Some(value) => {
                let strength = value
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| format!("strength must be a number, got {value}"))?;
                // Closed unit interval [0.0, 1.0]: standard linear dry/wet blend
                // factor (0 = original, 1 = quantized).
                if !(0.0..=1.0).contains(&strength) {
                    return Err(format!("strength stays between 0 and 1, got {strength}"));
                }
                Some(strength)
            }
        };
        let dither = match object.get("dither") {
            None | Some(JsonValue::Null) => None,
            Some(value) => {
                let name = value
                    .as_str()
                    .ok_or_else(|| format!("dither must be a name, got {value}"))?;
                Some(DitherMode::parse(name).ok_or_else(|| {
                    format!("dither is one of {}, got {name}", DITHER_MODES.join(", "))
                })?)
            }
        };
        let easing = match object.get("easing") {
            None | Some(JsonValue::Null) => Easing::EaseInOut,
            Some(value) => {
                let name = value
                    .as_str()
                    .ok_or_else(|| format!("easing must be a name, got {value}"))?;
                Easing::parse(name).ok_or_else(|| {
                    format!("easing is one of {}, got {name}", EASING_MODES.join(", "))
                })?
            }
        };
        Ok(Keyframe {
            time_ms,
            levels,
            strength,
            dither,
            easing,
        })
    }

    /// The keyframe as the plain form the surfaces carry.
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("time_ms", JsonValue::from(self.time_ms)),
            ("levels", JsonValue::from(self.levels)),
            ("strength", JsonValue::from(self.strength)),
            ("dither", JsonValue::from(self.dither.map(DitherMode::key))),
            ("easing", JsonValue::from(self.easing.key())),
        ])
    }
}

/// The ladder and blend in force at one moment of the source timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSettings {
    /// The levels each colour channel is reduced to.
    pub levels: u32,
    /// The dither the reduction carries.
    pub dither: DitherMode,
    /// The blend from the original picture towards the ladder.
    pub strength: f64,
}

/// Every bound the posterizer runs on.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The levels each colour channel is reduced to.
    pub levels: u32,
    /// The dither the reduction carries.
    pub dither: DitherMode,
    /// The blend from the original picture towards the ladder.
    pub strength: f64,
    /// The moments the ladder and the blend change at, in time order.
    pub keyframes: Vec<Keyframe>,
    /// The moment the effect starts being active at, in seconds.
    pub start_seconds: f64,
    /// The moment the effect stops being active at, in seconds, or none for
    /// the whole clip.
    pub end_seconds: Option<f64>,
    /// The workers the posterizer runs on. Zero lets the active resource
    /// policy choose.
    pub workers: usize,
    /// The compute accelerator preference (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub accelerator: AcceleratorMode,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            levels: 6,
            dither: DitherMode::None,
            strength: 1.0,
            keyframes: Vec::new(),
            start_seconds: 0.0,
            end_seconds: None,
            workers: 0,
            accelerator: AcceleratorMode::Auto,
        }
    }
}

impl Settings {
    /// Read settings from a JSON text string.
    pub fn from_json_str(text: &str) -> R<Self> {
        let value = parse_json(text)?;
        Self::from_json(&value)
    }

    /// Read the settings a request carries.
    pub fn from_json(request: &JsonValue) -> R<Self> {
        let mut settings = Settings::default();
        if let Some(value) = request.get("levels") {
            let levels = value
                .as_u64()
                .ok_or_else(|| format!("levels must be a whole number, got {value}"))?;
            let levels = u32::try_from(levels)
                .map_err(|_| format!("levels carries {levels}, which is out of range"))?;
            if levels < MIN_LEVELS {
                return Err(format!(
                    "levels must be at least {MIN_LEVELS}, got {levels}"
                ));
            }
            settings.levels = levels;
        }
        if let Some(value) = request.get("dither") {
            let name = value
                .as_str()
                .ok_or_else(|| format!("dither must be a name, got {value}"))?;
            settings.dither = DitherMode::parse(name).ok_or_else(|| {
                format!("dither is one of {}, got {name}", DITHER_MODES.join(", "))
            })?;
        }
        if let Some(value) = request.get("strength") {
            let strength = value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| format!("strength must be a number, got {value}"))?;
            // Closed unit interval [0.0, 1.0]: standard linear dry/wet blend
            // factor (0 = original, 1 = quantized).
            if !(0.0..=1.0).contains(&strength) {
                return Err(format!("strength stays between 0 and 1, got {strength}"));
            }
            settings.strength = strength;
        }
        if let Some(value) = request.get("keyframes") {
            if value.is_null() {
                settings.keyframes = Vec::new();
            } else {
                let list = value
                    .as_array()
                    .ok_or("The posterize keyframes must be a list")?;
                let mut keyframes = Vec::with_capacity(list.len());
                for item in list {
                    keyframes.push(Keyframe::from_json(item)?);
                }
                keyframes.sort_by_key(|key| key.time_ms);
                settings.keyframes = keyframes;
            }
        }
        if let Some(value) = request.get("start_seconds") {
            let seconds = value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| format!("start_seconds must be a number, got {value}"))?;
            // Timeline origin is 0.0 s (frame 0); negative timestamps are outside the clip.
            if seconds < 0.0 {
                return Err(format!(
                    "start_seconds stays at or after zero, got {seconds}"
                ));
            }
            settings.start_seconds = seconds;
        }
        if let Some(value) = request.get("end_seconds") {
            if value.is_null() {
                settings.end_seconds = None;
            } else {
                let seconds = value
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| format!("end_seconds must be a number, got {value}"))?;
                // Timeline origin is 0.0 s (frame 0); negative timestamps are outside the clip.
                if seconds < 0.0 {
                    return Err(format!("end_seconds stays at or after zero, got {seconds}"));
                }
                settings.end_seconds = Some(seconds);
            }
        }
        if let Some(value) = request.get("workers") {
            let workers = value
                .as_u64()
                .ok_or_else(|| format!("workers must be a whole number, got {value}"))?;
            // Native usize width bound; 0 selects automatic resource-policy scheduling.
            settings.workers = usize::try_from(workers)
                .map_err(|_| format!("workers carries {workers}, which is out of range"))?;
        }
        if let Some(value) = request.get("accelerator") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("accelerator must be a name, got {value}"))?;
            settings.accelerator = AcceleratorMode::parse(text)?;
        }
        settings.validate()?;
        Ok(settings)
    }

    /// Refuse settings the posterizer cannot run with.
    pub fn validate(&self) -> R<()> {
        if self.levels < MIN_LEVELS {
            return Err(format!(
                "levels must be at least {MIN_LEVELS}, got {}",
                self.levels
            ));
        }
        if !self.strength.is_finite() || !(0.0..=1.0).contains(&self.strength) {
            return Err(format!(
                "strength stays between 0 and 1, got {}",
                self.strength
            ));
        }
        for key in &self.keyframes {
            if let Some(levels) = key.levels {
                if levels < MIN_LEVELS {
                    return Err(format!(
                        "levels must be at least {MIN_LEVELS}, got {levels}"
                    ));
                }
            }
            if let Some(strength) = key.strength {
                if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
                    return Err(format!("strength stays between 0 and 1, got {strength}"));
                }
            }
        }
        if !self.start_seconds.is_finite() || self.start_seconds < 0.0 {
            return Err("start_seconds stays at or after zero".into());
        }
        if let Some(end) = self.end_seconds {
            if !end.is_finite() || end < self.start_seconds {
                return Err(format!(
                    "end_seconds ({end}) stays at or after start_seconds ({})",
                    self.start_seconds
                ));
            }
        }
        Ok(())
    }

    /// The ladder and blend in force at a moment of the source timeline.
    ///
    /// A keyframe that leaves a property out holds the value it had before
    /// it. The first keyframe that names a property holds from the start of
    /// the clip, and the run between two keyframes eases along the curve of
    /// the keyframe the run ends on.
    pub fn at(&self, time_ms: u64) -> FrameSettings {
        if self.keyframes.is_empty() {
            return FrameSettings {
                levels: self.levels,
                dither: self.dither,
                strength: self.strength,
            };
        }
        FrameSettings {
            // Preserve the engine floor (`MIN_LEVELS = 1`, product-defined
            // single-level extension below GIMP's 2-level published floor)
            // after floating-point interpolation and rounding.
            levels: self
                .interpolate(time_ms, f64::from(self.levels), |key| {
                    key.levels.map(f64::from)
                })
                .round()
                .max(f64::from(MIN_LEVELS)) as u32,
            dither: self.step(time_ms, |key| key.dither),
            strength: self.interpolate(time_ms, self.strength, |key| key.strength),
        }
    }

    /// Whether the effect is active at a moment of the source timeline.
    pub fn active_at(&self, time_ms: u64) -> bool {
        let seconds = time_ms as f64 / 1000.0;
        if seconds < self.start_seconds {
            return false;
        }
        match self.end_seconds {
            Some(end) => seconds <= end,
            None => true,
        }
    }

    /// The value a property holds at a moment of the source timeline.
    fn interpolate(&self, time_ms: u64, base: f64, read: impl Fn(&Keyframe) -> Option<f64>) -> f64 {
        let keys: Vec<(&Keyframe, f64)> = self
            .keyframes
            .iter()
            .filter_map(|key| read(key).map(|value| (key, value)))
            .collect();
        if keys.is_empty() {
            return base;
        }
        if time_ms <= keys[0].0.time_ms {
            return keys[0].1;
        }
        let last = keys.len() - 1;
        if time_ms >= keys[last].0.time_ms {
            return keys[last].1;
        }
        let next = keys
            .iter()
            .position(|(key, _)| key.time_ms >= time_ms)
            .unwrap_or(last);
        let (first, from) = keys[next - 1];
        let (second, to) = keys[next];
        let span = second.time_ms.saturating_sub(first.time_ms);
        if span == 0 {
            return to;
        }
        let raw = (time_ms.saturating_sub(first.time_ms)) as f64 / span as f64;
        from + (to - from) * second.easing.travel(raw)
    }

    /// The discrete value a property holds at a moment of the source timeline.
    fn step(&self, time_ms: u64, read: impl Fn(&Keyframe) -> Option<DitherMode>) -> DitherMode {
        let mut value = self.dither;
        for key in &self.keyframes {
            if key.time_ms > time_ms {
                break;
            }
            if let Some(mode) = read(key) {
                value = mode;
            }
        }
        value
    }
}

/// Refuse a request that carries a field the posterizer does not read.
pub fn validate_request_fields<'a>(keys: impl IntoIterator<Item = &'a str>) -> R<()> {
    for key in keys {
        if !REQUEST_FIELDS.contains(&key) {
            return Err(format!("Unknown {OPERATION} field '{key}'"));
        }
    }
    Ok(())
}

/// Validate persisted `{OPERATION}` saved defaults from a JSON text string.
pub fn validate_defaults_str(text: &str) -> R<()> {
    let value = parse_json(text)?;
    validate_defaults_json(&value)
}

/// Validate persisted `{OPERATION}` saved defaults before writing to or
/// reading from `studio.json`. Every control is checked so turning the effect
/// back on never uncovers invalid saved defaults.
pub fn validate_defaults_json(input: &JsonValue) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The posterize defaults must be a JSON object")?;
    for field in ["source", "output"] {
        if fields.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    validate_request_fields(fields.keys().map(String::as_str))?;
    parse_bitrate_kbps(input)?;
    let settings = Settings::from_json(input)?;
    settings.validate()
}

// ---------------------------------------------------------------------------
// R20 Compute Discovery, Execution Receipt, and Accelerator Dispatch
// ---------------------------------------------------------------------------

/// Measured compute execution receipt for R4/R16/R20 transparency.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExecutionReceipt {
    /// Requested accelerator policy (`auto`, `gpu`, `npu`, `simd`, `cpu`).
    pub requested: String,
    /// Actual compute backend executed (e.g. `gpu`, `npu`, `cpu_avx512f`, `cpu_avx2`,
    /// `cpu_sse42`, `cpu_neon`, `cpu_scalar`).
    pub selected: String,
    /// Human-readable device identity that executed the kernel.
    pub device_name: String,
    /// Device class (`gpu`, `npu`, `cpu_vector`, or `cpu`).
    pub device_class: String,
    /// CPU vector/matrix ISA features detected on the host.
    pub cpu_isa: Vec<String>,
    /// Number of CPU worker threads used for execution.
    pub workers: usize,
    /// Whether physical memory backing is coherent/unified.
    pub unified_memory: bool,
    /// Measured resident working bytes for the execution.
    pub resident_bytes: u64,
    /// Measured host-to-device and device-to-host transfer bytes (`0` on CPU/unified zero-copy).
    pub transfer_bytes: u64,
    /// Active R16 resource mode (`standard`, `performance`, or `yolo`).
    pub memory_mode: String,
    /// Sample precision executed (`rgba8_f64` or `rgba16_f64`).
    pub precision: String,
    /// Measured execution duration in microseconds.
    pub elapsed_us: u64,
    /// Truthful fallback detail when a requested or higher tier could not execute.
    pub fallback: Option<(String, String)>,
    /// Discovered hardware accelerators on this host.
    pub discovered_accelerators: Vec<JsonValue>,
}

impl ExecutionReceipt {
    /// Merge frame-level receipts across a video clip.
    pub fn merge(&mut self, other: &ExecutionReceipt) {
        if self.selected.is_empty() {
            *self = other.clone();
            return;
        }
        self.workers = self.workers.max(other.workers);
        self.resident_bytes = self.resident_bytes.max(other.resident_bytes);
        self.transfer_bytes = self.transfer_bytes.saturating_add(other.transfer_bytes);
        self.elapsed_us = self.elapsed_us.saturating_add(other.elapsed_us);
        if self.fallback.is_none() && other.fallback.is_some() {
            self.fallback = other.fallback.clone();
        }
    }

    /// Serialize the measured execution receipt for CLI/RPC/GUI surfaces.
    pub fn to_json(&self) -> JsonValue {
        let fallback = match &self.fallback {
            Some((from, reason)) => JsonValue::object([
                ("from", JsonValue::from(from.as_str())),
                ("reason", JsonValue::from(reason.as_str())),
            ]),
            None => JsonValue::Null,
        };
        JsonValue::object([
            ("requested", JsonValue::from(self.requested.as_str())),
            ("selected", JsonValue::from(self.selected.as_str())),
            ("device_name", JsonValue::from(self.device_name.as_str())),
            ("device_class", JsonValue::from(self.device_class.as_str())),
            (
                "cpu_isa",
                JsonValue::array(self.cpu_isa.iter().map(|s| JsonValue::from(s.as_str()))),
            ),
            ("workers", JsonValue::from(self.workers)),
            ("unified_memory", JsonValue::from(self.unified_memory)),
            ("resident_bytes", JsonValue::from(self.resident_bytes)),
            ("transfer_bytes", JsonValue::from(self.transfer_bytes)),
            ("memory_mode", JsonValue::from(self.memory_mode.as_str())),
            ("precision", JsonValue::from(self.precision.as_str())),
            ("elapsed_us", JsonValue::from(self.elapsed_us)),
            ("fallback", fallback),
            (
                "discovered_accelerators",
                JsonValue::Array(self.discovered_accelerators.clone()),
            ),
        ])
    }
}

/// True when the environment explicitly masks GPU devices (`CUDA_VISIBLE_DEVICES=""` or `"-1"`).
fn gpu_masked_by_env() -> bool {
    std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|value| value.is_empty() || value == "-1")
}

/// Snapshot of discovered non-CPU accelerators without probing masked GPUs.
fn discover_accelerators_snapshot() -> (Vec<disc_os_ffi::accel::Accelerator>, Vec<JsonValue>) {
    if gpu_masked_by_env() {
        return (Vec::new(), Vec::new());
    }
    let mut found = disc_os_ffi::accel::accelerators();
    found.sort_by(|a, b| {
        (a.device.kind.label(), &a.device.name, &a.device.path).cmp(&(
            b.device.kind.label(),
            &b.device.name,
            &b.device.path,
        ))
    });
    let json_list = found
        .iter()
        .map(|a| {
            JsonValue::object([
                (
                    "kind",
                    JsonValue::from(a.device.kind.label().to_ascii_lowercase()),
                ),
                ("name", JsonValue::from(a.device.name.as_str())),
                ("path", JsonValue::from(a.device.path.as_str())),
                ("unified", JsonValue::from(a.unified)),
                ("compute", JsonValue::from(a.compute)),
                ("device_bytes", JsonValue::from(a.device_bytes)),
                ("shared_bytes", JsonValue::from(a.shared_bytes)),
            ])
        })
        .collect();
    (found, json_list)
}

fn memory_mode_label(policy: &BudgetPolicy) -> String {
    match policy.mode {
        crate::memory_budget::ResourceMode::Yolo => "yolo".to_owned(),
        crate::memory_budget::ResourceMode::Performance => "performance".to_owned(),
        crate::memory_budget::ResourceMode::Standard => "standard".to_owned(),
    }
}

/// Build a truthful CPU or CPU-vector SIMD execution receipt.
#[allow(clippy::too_many_arguments)]
fn build_cpu_receipt(
    accelerator: AcceleratorMode,
    workers: usize,
    resident_bytes: u64,
    precision: &str,
    elapsed_us: u64,
    selected: &str,
    fallback: Option<(String, String)>,
    policy: &BudgetPolicy,
) -> ExecutionReceipt {
    let (accels, discovered) = discover_accelerators_snapshot();
    let device_class = if selected == "cpu_scalar" {
        "cpu"
    } else {
        "cpu_vector"
    };
    let unified = policy.capacity.unified
        || cfg!(target_arch = "aarch64")
        || accels.iter().any(|a| a.unified);
    ExecutionReceipt {
        requested: accelerator.key().to_owned(),
        selected: selected.to_owned(),
        device_name: format!("Host CPU ({workers} threads, {selected})"),
        device_class: device_class.to_owned(),
        cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
            .into_iter()
            .map(str::to_owned)
            .collect(),
        workers,
        unified_memory: unified,
        resident_bytes,
        transfer_bytes: 0,
        memory_mode: memory_mode_label(policy),
        precision: precision.to_owned(),
        elapsed_us,
        fallback,
        discovered_accelerators: discovered,
    }
}

/// Result of attempting optional GPU/NPU affine blend for single-level (`levels == 1`)
/// posterization.
struct DeviceSingleLevelResult {
    /// Planar 3-channel RGB output (`3 * width * height` `f32` values).
    planar_rgb: Vec<f32>,
    backend: String,
    device_name: String,
    unified: bool,
    resident_bytes: u64,
    transfer_bytes: u64,
}

/// Attempt optional GPU/NPU 1×1 affine blend (`out_c = (1 - strength) * orig_c +
/// strength * midpoint`) for eligible `levels == 1` work via
/// `disc_os_ffi::compute::convolve`. Validates every output pixel against the
/// exact rounded integer reference sample before accepting; returns `Err(reason)`
/// for truthful multicore CPU SIMD fallback whenever hardware is disabled,
/// masked, absent, over R16 memory budget, or numerically mismatched.
#[allow(clippy::too_many_arguments)]
fn try_gpu_npu_single_level(
    accelerator: AcceleratorMode,
    frame: FrameSettings,
    width: usize,
    height: usize,
    maximum: f64,
    policy: &BudgetPolicy,
    fill_planar_rgba1: impl FnOnce(&mut [f32]),
    verify_pixel: impl Fn(usize, f32, f32, f32) -> bool,
) -> Result<DeviceSingleLevelResult, (String, String)> {
    let tier = match accelerator {
        AcceleratorMode::Gpu => "gpu",
        AcceleratorMode::Npu => "npu",
        AcceleratorMode::Auto => "gpu/npu",
        AcceleratorMode::Simd | AcceleratorMode::Cpu => {
            return Err(("cpu".into(), "CPU/SIMD accelerator selected".into()));
        }
    };
    if gpu_masked_by_env() {
        return Err((
            tier.into(),
            "GPU/NPU dispatch disabled by CUDA_VISIBLE_DEVICES".into(),
        ));
    }
    if frame.dither == DitherMode::FloydSteinberg && frame.levels > 1 {
        return Err((
            tier.into(),
            "Floyd-Steinberg spatial error diffusion requires sequential CPU execution".into(),
        ));
    }
    if frame.levels > 1 {
        return Err((
            tier.into(),
            "nonlinear uniform ladder quantization runs on multicore CPU SIMD".into(),
        ));
    }
    let plane = width
        .checked_mul(height)
        .ok_or_else(|| (tier.into(), "picture dimensions overflow".into()))?;
    // 4-channel planar input [R, G, B, 1.0] -> 3-channel planar output [R', G', B'].
    let input_len = plane
        .checked_mul(4)
        .ok_or_else(|| (tier.into(), "accelerator input tensor overflows".into()))?;
    let output_len = plane
        .checked_mul(3)
        .ok_or_else(|| (tier.into(), "accelerator output tensor overflows".into()))?;
    let transfer_bytes =
        (input_len.saturating_add(output_len)).saturating_mul(std::mem::size_of::<f32>()) as u64;
    // 3 output channels * 4 input channels * 9 spatial taps (3x3 kernel) * 4 bytes per f32.
    let weights_bytes = (3 * 4 * 9 * std::mem::size_of::<f32>()) as u64;
    let resident_bytes = transfer_bytes.saturating_add(weights_bytes);

    let report = match accelerator {
        AcceleratorMode::Gpu => disc_os_ffi::compute::probe_gpu_only(),
        AcceleratorMode::Npu | AcceleratorMode::Auto => disc_os_ffi::compute::probe(),
        AcceleratorMode::Simd | AcceleratorMode::Cpu => unreachable!(),
    };
    let want_backend = match accelerator {
        AcceleratorMode::Gpu => Some("gpu"),
        AcceleratorMode::Npu => Some("npu"),
        _ => None,
    };
    let Some(device) = report.devices.iter().find(|d| {
        let ok = match d.backend.as_str() {
            "gpu" => report.gpu.is_ok(),
            "npu" => report.npu.is_ok(),
            _ => false,
        };
        if !ok || want_backend.is_some_and(|w| w != d.backend) {
            return false;
        }
        let mut dev_policy = policy.clone();
        dev_policy.capacity.accelerator_total = d
            .dedicated_bytes
            .filter(|v| *v != 0)
            .or(d.shared_bytes)
            .unwrap_or(0);
        dev_policy.mode.is_yolo() || dev_policy.accelerator_ceiling() >= resident_bytes
    }) else {
        return Err((
            tier.into(),
            "no verified compatible GPU/NPU device within memory budget".into(),
        ));
    };

    let input_bytes = (input_len.saturating_mul(std::mem::size_of::<f32>())) as u64;
    let _in_lease = reserve_dispatch(policy, input_bytes, None).map_err(|err| {
        (
            device.backend.clone(),
            format!("accelerator input ({input_bytes} bytes): {err}"),
        )
    })?;
    let mut input = Vec::new();
    input.try_reserve_exact(input_len).map_err(|_| {
        (
            device.backend.clone(),
            "accelerator input allocation failed".into(),
        )
    })?;
    input.resize(input_len, 0.0f32);
    fill_planar_rgba1(&mut input);

    // Exact 1x1 affine blend kernel embedded in 3x3 center tap [4]:
    // out_c = (1 - strength) * in_c + strength * midpoint * 1.0
    let target = single_level(maximum);
    let keep = (1.0 - frame.strength) as f32;
    let bias = (frame.strength * target) as f32;
    let mut weights = [0.0f32; 3 * 4 * 9];
    for c in 0..3 {
        // Channel c self-weight at tap 4.
        weights[(c * 4 + c) * 9 + 4] = keep;
        // Channel 3 (constant 1.0 plane) bias weight at tap 4.
        weights[(c * 4 + 3) * 9 + 4] = bias;
    }

    let id = format!("{}:{}", device.backend, device.id);
    let output = disc_os_ffi::compute::with_job_device(&id, || {
        disc_os_ffi::compute::convolve(
            device.backend == "npu",
            &input,
            width,
            height,
            4,
            3,
            &weights,
        )
    })
    .map_err(|err| (device.backend.clone(), err))?;
    drop(input);
    drop(_in_lease);

    if output.len() != output_len || output.iter().any(|v| !v.is_finite()) {
        return Err((
            device.backend.clone(),
            "accelerator returned non-finite or short readback".into(),
        ));
    }
    for idx in 0..plane {
        if !verify_pixel(
            idx,
            output[idx],
            output[plane + idx],
            output[2 * plane + idx],
        ) {
            return Err((
                device.backend.clone(),
                "accelerator readback diverged from exact integer reference".into(),
            ));
        }
    }
    let unified = device.dedicated_bytes.unwrap_or(0) == 0;
    Ok(DeviceSingleLevelResult {
        planar_rgb: output,
        backend: device.backend.clone(),
        device_name: format!("{} ({})", device.name, id),
        unified,
        resident_bytes,
        transfer_bytes: if unified { 0 } else { transfer_bytes },
    })
}

// ---------------------------------------------------------------------------
// Pixel planes and scalar / diffused quantization
// ---------------------------------------------------------------------------

/// A band of a picture the posterizer reads and writes in place.
///
/// The rows of a band are the rows of the whole picture from `top` on, so a
/// band can be read on a worker of its own.
pub trait PosterizePlane {
    /// The width of the picture, in pixels.
    fn width(&self) -> usize;
    /// The number of rows in the band.
    fn height(&self) -> usize;
    /// The row of the whole picture the band starts at.
    fn top(&self) -> usize;
    /// The largest value a colour channel can hold.
    fn maximum(&self) -> f64;
    /// Read the colour channels of a pixel, each from zero to the maximum.
    fn read(&self, row: usize, column: usize) -> [f64; 4];
    /// Write the colour channels of a pixel, each rounded and clamped to the
    /// exact integer sample domain. Returns `true` if and only if at least one
    /// written integer channel differs from the stored sample (R7).
    fn write(&mut self, row: usize, column: usize, channels: [f64; 4]) -> bool;
}

/// A picture of eight bit red, green, blue and alpha bytes.
struct Bytes<'a> {
    /// The rows of the band.
    rows: Vec<&'a mut [u8]>,
    /// The width of the picture, in pixels.
    width: usize,
    /// The row of the whole picture the band starts at.
    top: usize,
}

impl PosterizePlane for Bytes<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.rows.len()
    }

    fn top(&self) -> usize {
        self.top
    }

    fn maximum(&self) -> f64 {
        // Exact 8-bit unsigned sample ceiling (`u8::MAX = 255`; ISO/IEC 15948 PNG & Netpbm P6).
        255.0
    }

    fn read(&self, row: usize, column: usize) -> [f64; 4] {
        let pixel = &self.rows[row][column * 4..column * 4 + 4];
        [
            f64::from(pixel[0]),
            f64::from(pixel[1]),
            f64::from(pixel[2]),
            f64::from(pixel[3]),
        ]
    }

    fn write(&mut self, row: usize, column: usize, channels: [f64; 4]) -> bool {
        let pixel = &mut self.rows[row][column * 4..column * 4 + 4];
        // Clamp to the exact 8-bit channel domain [0, 255] (`u8::MIN..=u8::MAX`).
        let r = channels[0].round().clamp(0.0, 255.0) as u8;
        let g = channels[1].round().clamp(0.0, 255.0) as u8;
        let b = channels[2].round().clamp(0.0, 255.0) as u8;
        let a = channels[3].round().clamp(0.0, 255.0) as u8;
        let changed = pixel[0] != r || pixel[1] != g || pixel[2] != b || pixel[3] != a;
        pixel[0] = r;
        pixel[1] = g;
        pixel[2] = b;
        pixel[3] = a;
        changed
    }
}

/// A picture of sixteen bit red, green, blue and alpha samples.
struct Samples<'a> {
    /// The rows of the band.
    rows: Vec<&'a mut [crate::video_filters::Sample16]>,
    /// The width of the picture, in pixels.
    width: usize,
    /// The row of the whole picture the band starts at.
    top: usize,
}

impl PosterizePlane for Samples<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.rows.len()
    }

    fn top(&self) -> usize {
        self.top
    }

    fn maximum(&self) -> f64 {
        // Exact 16-bit unsigned sample ceiling (`u16::MAX = 65535`; ISO/IEC 15948 PNG & Netpbm P6).
        65535.0
    }

    fn read(&self, row: usize, column: usize) -> [f64; 4] {
        let pixel = &self.rows[row][column];
        [
            f64::from(pixel.r),
            f64::from(pixel.g),
            f64::from(pixel.b),
            f64::from(pixel.a),
        ]
    }

    fn write(&mut self, row: usize, column: usize, channels: [f64; 4]) -> bool {
        let pixel = &mut self.rows[row][column];
        // Clamp to the exact 16-bit channel domain [0, 65535] (`u16::MIN..=u16::MAX`).
        let r = channels[0].round().clamp(0.0, 65535.0) as u16;
        let g = channels[1].round().clamp(0.0, 65535.0) as u16;
        let b = channels[2].round().clamp(0.0, 65535.0) as u16;
        let a = channels[3].round().clamp(0.0, 65535.0) as u16;
        let changed = pixel.r != r || pixel.g != g || pixel.b != b || pixel.a != a;
        pixel.r = r;
        pixel.g = g;
        pixel.b = b;
        pixel.a = a;
        changed
    }
}

/// The single quantization level for `levels == 1`: the tone midpoint of the
/// channel sample domain `[0, maximum]`, rounded to the nearest integer sample
/// (`128` for 8-bit `maximum = 255`, `32768` for 16-bit `maximum = 65535`,
/// matching 16-to-8-bit narrowing `narrow(32768) == 128`).
fn single_level(maximum: f64) -> f64 {
    (maximum * 0.5).round()
}

/// The ladder a channel value falls on, clamped to the channel sample domain
/// `[0, maximum]` (`[0, 255]` for 8-bit, `[0, 65535]` for 16-bit).
fn quantize(value: f64, step: f64, maximum: f64) -> f64 {
    if step <= 0.0 {
        return value.clamp(0.0, maximum);
    }
    ((value / step).round() * step).clamp(0.0, maximum)
}

/// The blend from the original value towards the ladder.
fn blend(original: f64, quantized: f64, strength: f64) -> f64 {
    original + strength * (quantized - original)
}

/// Reduce a picture in place, diffusing the quantization residual using the
/// published Floyd-Steinberg weights (`7/16`, `3/16`, `5/16`, `1/16`; sum `1.0`,
/// Floyd & Steinberg 1976).
///
/// The residual of one pixel reaches the next pixel in the row and the row
/// below, so the whole picture is read in one sequential pass.
fn posterize_diffused<P: PosterizePlane>(
    plane: &mut P,
    frame: FrameSettings,
    policy: &BudgetPolicy,
) -> R<(u64, u64)> {
    let width = plane.width();
    let height = plane.height();
    let maximum = plane.maximum();
    let step = maximum / f64::from(frame.levels - 1);
    let lease_bytes = u64::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(3))
        .and_then(|w| w.checked_mul(std::mem::size_of::<[f64; 4]>() as u64))
        .ok_or("Posterize error buffer byte count overflows")?;
    let mut lease = reserve_dispatch(policy, lease_bytes, None)
        .map_err(|err| format!("Posterize error buffer ({lease_bytes} bytes): {err}"))?;
    let mut vertical = vec![[0.0f64; 4]; width];
    let mut right = vec![[0.0f64; 4]; width];
    let mut below = vec![[0.0f64; 4]; width];
    let mut changed = 0u64;
    for row in 0..height {
        for column in 0..width {
            let channels = plane.read(row, column);
            let mut out = channels;
            for channel in 0..3 {
                // Keep error-accumulated samples within the channel domain [0, maximum].
                let source =
                    (channels[channel] + vertical[column][channel] + right[column][channel])
                        .clamp(0.0, maximum);
                let quantized = quantize(source, step, maximum);
                out[channel] = blend(channels[channel], quantized, frame.strength);
                let residual = source - out[channel];
                // Floyd-Steinberg diffusion kernel: 7/16 right, 3/16 bottom-left,
                // 5/16 bottom, 1/16 bottom-right (sum = 16/16 = 1.0).
                if column + 1 < width {
                    right[column + 1][channel] += residual * (7.0 / 16.0);
                }
                if row + 1 < height {
                    if column > 0 {
                        below[column - 1][channel] += residual * (3.0 / 16.0);
                    }
                    below[column][channel] += residual * (5.0 / 16.0);
                    if column + 1 < width {
                        below[column + 1][channel] += residual * (1.0 / 16.0);
                    }
                }
            }
            if plane.write(row, column, out) {
                changed += 1;
            }
        }
        std::mem::swap(&mut vertical, &mut below);
        for slot in below.iter_mut() {
            *slot = [0.0; 4];
        }
        for slot in right.iter_mut() {
            *slot = [0.0; 4];
        }
    }
    lease
        .resize(policy, 0)
        .map_err(|err| format!("Posterize error buffer: {err}"))?;
    Ok((changed, lease_bytes))
}

/// How many workers a posterizer run may use (at least `1` execution worker;
/// `0` delegates to the active resource policy with no artificial cap).
pub fn effective_workers(requested: usize, policy: &BudgetPolicy) -> usize {
    let workers = if requested == 0 {
        crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
    } else {
        requested
    };
    workers.max(1)
}

/// The rows of every band a picture is read in: at least `1` band and at most
/// `height` bands (minimum 1 row per band so no empty worker band is created).
fn band_plan(height: usize, workers: usize) -> Vec<usize> {
    if height == 0 {
        return Vec::new();
    }
    let bands = workers.max(1).min(height);
    let base = height / bands;
    let extra = height % bands;
    (0..bands)
        .map(|index| base + usize::from(index < extra))
        .collect()
}

/// What the posterizer measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The frames the posterizer ran on.
    pub frames: u64,
    /// The frames the effect was active in.
    pub active_frames: u64,
    /// The pixels the posterizer read.
    pub pixels: u64,
    /// The pixels whose actual written output samples changed.
    pub changed_pixels: u64,
    /// The workers the posterizer ran on.
    pub workers: usize,
    /// The time the posterizer took, in milliseconds.
    pub elapsed_ms: u64,
    /// Measured compute backend, ISA, residency, transfers, and fallback receipt.
    pub execution: ExecutionReceipt,
}

impl Report {
    /// Merge the measurements of one frame into the run.
    pub fn merge(&mut self, other: &Report) {
        self.frames += other.frames;
        self.active_frames += other.active_frames;
        self.pixels += other.pixels;
        self.changed_pixels += other.changed_pixels;
        self.workers = self.workers.max(other.workers);
        self.elapsed_ms = self.elapsed_ms.max(other.elapsed_ms);
        self.execution.merge(&other.execution);
    }

    /// The measurements as the plain form the surfaces carry.
    pub fn to_json(&self, settings: &Settings) -> JsonValue {
        JsonValue::object([
            ("levels", JsonValue::from(settings.levels)),
            ("dither", JsonValue::from(settings.dither.key())),
            ("strength", JsonValue::from(settings.strength)),
            ("accelerator", JsonValue::from(settings.accelerator.key())),
            (
                "keyframes",
                JsonValue::array(settings.keyframes.iter().map(Keyframe::to_json)),
            ),
            ("frames", JsonValue::from(self.frames)),
            ("active_frames", JsonValue::from(self.active_frames)),
            ("pixels", JsonValue::from(self.pixels)),
            ("changed_pixels", JsonValue::from(self.changed_pixels)),
            ("workers", JsonValue::from(self.workers)),
            ("elapsed_ms", JsonValue::from(self.elapsed_ms)),
            ("execution", self.execution.to_json()),
        ])
    }
}

/// Saturate `u128` elapsed milliseconds at `u64::MAX` to avoid silent cast wraparound.
fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Saturate `u128` elapsed microseconds at `u64::MAX` to avoid silent cast wraparound.
fn elapsed_us(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn kernel_params(frame: FrameSettings) -> disc_os_ffi::simd_kernels::PosterizeKernelParams {
    disc_os_ffi::simd_kernels::PosterizeKernelParams {
        levels: frame.levels,
        ordered_dither: frame.dither == DitherMode::Ordered,
        strength: frame.strength,
    }
}

/// Reduce a picture of eight bit pixels in place.
///
/// Eligible single-level work negotiates optional GPU/NPU execution first when
/// enabled; non-diffusion work dispatches runtime-selected CPU SIMD kernels
/// across multicore bands; Floyd-Steinberg error diffusion (`levels >= 2`) runs
/// sequentially on one CPU worker with exact post-rounding change counting.
pub fn posterize_bytes(
    data: &mut [u8],
    width: usize,
    height: usize,
    frame: FrameSettings,
    workers: usize,
    accelerator: AcceleratorMode,
    policy: &BudgetPolicy,
) -> R<Report> {
    if frame.levels < MIN_LEVELS {
        return Err(format!(
            "levels must be at least {MIN_LEVELS}, got {}",
            frame.levels
        ));
    }
    let started = Instant::now();
    let mut report = Report::default();
    if width == 0 || height == 0 {
        report.elapsed_ms = elapsed_ms(started);
        report.execution = build_cpu_receipt(
            accelerator,
            1,
            0,
            "rgba8_f64",
            elapsed_us(started),
            disc_os_ffi::simd_kernels::posterize_vector_backend(
                accelerator != AcceleratorMode::Cpu,
            ),
            None,
            policy,
        );
        return Ok(report);
    }
    let pixels = u64::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(height as u64))
        .ok_or("Picture pixel count overflows")?;
    let frame_bytes = pixels
        .checked_mul(4)
        .ok_or("Picture byte count overflows")?;
    report.pixels = pixels;
    report.frames = 1;
    report.active_frames = 1;

    // Negotiate optional GPU/NPU execution when Auto/Gpu/Npu is requested.
    let mut fallback: Option<(String, String)> = None;
    if matches!(
        accelerator,
        AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu
    ) {
        let target = single_level(255.0);
        let plane_len = (width as usize) * (height as usize);
        match try_gpu_npu_single_level(
            accelerator,
            frame,
            width,
            height,
            255.0,
            policy,
            |buf| {
                for idx in 0..plane_len {
                    let off = idx * 4;
                    buf[idx] = f32::from(data[off]);
                    buf[plane_len + idx] = f32::from(data[off + 1]);
                    buf[2 * plane_len + idx] = f32::from(data[off + 2]);
                    buf[3 * plane_len + idx] = 1.0;
                }
            },
            |idx, r_out, g_out, b_out| {
                let off = idx * 4;
                let ref_r = blend(f64::from(data[off]), target, frame.strength)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let ref_g = blend(f64::from(data[off + 1]), target, frame.strength)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let ref_b = blend(f64::from(data[off + 2]), target, frame.strength)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let got_r = f64::from(r_out).round().clamp(0.0, 255.0) as u8;
                let got_g = f64::from(g_out).round().clamp(0.0, 255.0) as u8;
                let got_b = f64::from(b_out).round().clamp(0.0, 255.0) as u8;
                got_r == ref_r && got_g == ref_g && got_b == ref_b
            },
        ) {
            Ok(dev) => {
                let mut changed = 0u64;
                for idx in 0..plane_len {
                    let off = idx * 4;
                    let nr = f64::from(dev.planar_rgb[idx]).round().clamp(0.0, 255.0) as u8;
                    let ng = f64::from(dev.planar_rgb[plane_len + idx])
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let nb = f64::from(dev.planar_rgb[2 * plane_len + idx])
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    if nr != data[off] || ng != data[off + 1] || nb != data[off + 2] {
                        changed += 1;
                    }
                    data[off] = nr;
                    data[off + 1] = ng;
                    data[off + 2] = nb;
                }
                let (_, discovered) = discover_accelerators_snapshot();
                report.changed_pixels = changed;
                report.workers = 1;
                report.elapsed_ms = elapsed_ms(started);
                report.execution = ExecutionReceipt {
                    requested: accelerator.key().to_owned(),
                    selected: dev.backend.clone(),
                    device_name: dev.device_name,
                    device_class: dev.backend,
                    cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                    workers: 1,
                    unified_memory: dev.unified,
                    resident_bytes: frame_bytes.saturating_add(dev.resident_bytes),
                    transfer_bytes: dev.transfer_bytes,
                    memory_mode: memory_mode_label(policy),
                    precision: "rgba8_f64".to_owned(),
                    elapsed_us: elapsed_us(started),
                    fallback: None,
                    discovered_accelerators: discovered,
                };
                return Ok(report);
            }
            Err(reason) => {
                fallback = Some(reason);
            }
        }
    }

    if frame.dither == DitherMode::FloydSteinberg && frame.levels > 1 {
        let row_bytes = width
            .checked_mul(4)
            .ok_or("Picture row byte count overflows")?;
        let rows: Vec<&mut [u8]> = data.chunks_mut(row_bytes).collect();
        let mut plane = Bytes {
            rows,
            width,
            top: 0,
        };
        let (changed, err_bytes) = posterize_diffused(&mut plane, frame, policy)?;
        if accelerator == AcceleratorMode::Simd && fallback.is_none() {
            fallback = Some((
                "simd".to_owned(),
                "Floyd-Steinberg spatial error diffusion requires sequential scalar CPU execution"
                    .to_owned(),
            ));
        }
        report.changed_pixels = changed;
        report.workers = 1;
        report.elapsed_ms = elapsed_ms(started);
        report.execution = build_cpu_receipt(
            accelerator,
            1,
            frame_bytes.saturating_add(err_bytes),
            "rgba8_f64",
            elapsed_us(started),
            "cpu_scalar",
            fallback,
            policy,
        );
        return Ok(report);
    }

    let allow_simd = accelerator != AcceleratorMode::Cpu;
    let params = kernel_params(frame);
    let row_bytes = width
        .checked_mul(4)
        .ok_or("Picture row byte count overflows")?;
    let plan = band_plan(height, workers);
    let mut bands: Vec<(&mut [u8], usize, usize)> = Vec::with_capacity(plan.len());
    let mut rest = data;
    let mut top = 0usize;
    for &band_rows in &plan {
        let split_at = band_rows
            .checked_mul(row_bytes)
            .ok_or("Posterize band byte count overflows")?;
        let (head, tail) = rest.split_at_mut(split_at);
        bands.push((head, top, band_rows));
        rest = tail;
        top += band_rows;
    }

    let mut changed = 0u64;
    let mut backend = disc_os_ffi::simd_kernels::posterize_vector_backend(allow_simd);
    let mut worker_error: Option<String> = None;
    let mut spawned = 0usize;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands.len());
        for (index, (band, band_top, band_rows)) in bands.into_iter().enumerate() {
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                disc_os_ffi::simd_kernels::posterize_band_rgba8(
                    band, width, band_rows, band_top, &params, allow_simd,
                )
            }) {
                Ok(handle) => {
                    spawned += 1;
                    handles.push((index, handle));
                }
                Err(err) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Posterize worker band {} could not start: {err}",
                            index + 1
                        ));
                    }
                    break;
                }
            }
        }
        for (index, handle) in handles {
            match handle.join() {
                Ok((band_changed, band_backend)) => {
                    changed += band_changed;
                    backend = band_backend;
                }
                Err(payload) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Posterize worker band {} panicked: {}",
                            index + 1,
                            panic_message(payload.as_ref())
                        ));
                    }
                }
            }
        }
    });
    if let Some(error) = worker_error {
        return Err(error);
    }
    let used_workers = spawned.max(1);
    report.changed_pixels = changed;
    report.workers = used_workers;
    report.elapsed_ms = elapsed_ms(started);
    report.execution = build_cpu_receipt(
        accelerator,
        used_workers,
        frame_bytes,
        "rgba8_f64",
        elapsed_us(started),
        backend,
        fallback,
        policy,
    );
    Ok(report)
}

/// Posterize a horizontal band of `Sample16` pixels using runtime-dispatched
/// SIMD kernels in stack-local tiles, preserving 16-bit alpha verbatim.
fn posterize_samples_band_simd(
    band: &mut [crate::video_filters::Sample16],
    width: usize,
    band_rows: usize,
    band_top: usize,
    params: &disc_os_ffi::simd_kernels::PosterizeKernelParams,
    allow_simd: bool,
) -> (u64, &'static str) {
    // Stack-local 64-pixel tile matching the SIMD kernel chunk width; outer
    // loop streams arbitrary row widths with zero heap allocation.
    const TILE: usize = 64;
    let mut tile = [[0u16; 4]; TILE];
    let mut changed = 0u64;
    let mut backend = disc_os_ffi::simd_kernels::posterize_vector_backend(allow_simd);
    for y in 0..band_rows {
        let row = band_top + y;
        let row_slice = &mut band[y * width..(y + 1) * width];
        let mut x = 0usize;
        while x < width {
            let len = (width - x).min(TILE);
            for i in 0..len {
                let s = row_slice[x + i];
                tile[i] = [s.r, s.g, s.b, s.a];
            }
            let (span_changed, span_backend) = disc_os_ffi::simd_kernels::posterize_span_rgba16(
                &mut tile[..len],
                x,
                row,
                params,
                allow_simd,
            );
            changed += span_changed;
            backend = span_backend;
            for i in 0..len {
                let s = &mut row_slice[x + i];
                s.r = tile[i][0];
                s.g = tile[i][1];
                s.b = tile[i][2];
            }
            x += len;
        }
    }
    (changed, backend)
}

/// Reduce a picture of sixteen bit samples in place.
pub fn posterize_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    frame: FrameSettings,
    workers: usize,
    accelerator: AcceleratorMode,
    policy: &BudgetPolicy,
) -> R<Report> {
    if frame.levels < MIN_LEVELS {
        return Err(format!(
            "levels must be at least {MIN_LEVELS}, got {}",
            frame.levels
        ));
    }
    let started = Instant::now();
    let mut report = Report::default();
    if width == 0 || height == 0 {
        report.elapsed_ms = elapsed_ms(started);
        report.execution = build_cpu_receipt(
            accelerator,
            1,
            0,
            "rgba16_f64",
            elapsed_us(started),
            disc_os_ffi::simd_kernels::posterize_vector_backend(
                accelerator != AcceleratorMode::Cpu,
            ),
            None,
            policy,
        );
        return Ok(report);
    }
    let pixels = u64::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(height as u64))
        .ok_or("Picture pixel count overflows")?;
    let frame_bytes = pixels
        .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>() as u64)
        .ok_or("16-bit picture byte count overflows")?;
    report.pixels = pixels;
    report.frames = 1;
    report.active_frames = 1;

    let mut fallback: Option<(String, String)> = None;
    if matches!(
        accelerator,
        AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu
    ) {
        let target = single_level(65535.0);
        let plane_len = width * height;
        match try_gpu_npu_single_level(
            accelerator,
            frame,
            width,
            height,
            65535.0,
            policy,
            |buf| {
                for (idx, s) in samples.iter().take(plane_len).enumerate() {
                    buf[idx] = f32::from(s.r);
                    buf[plane_len + idx] = f32::from(s.g);
                    buf[2 * plane_len + idx] = f32::from(s.b);
                    buf[3 * plane_len + idx] = 1.0;
                }
            },
            |idx, r_out, g_out, b_out| {
                let s = samples[idx];
                let ref_r = blend(f64::from(s.r), target, frame.strength)
                    .round()
                    .clamp(0.0, 65535.0) as u16;
                let ref_g = blend(f64::from(s.g), target, frame.strength)
                    .round()
                    .clamp(0.0, 65535.0) as u16;
                let ref_b = blend(f64::from(s.b), target, frame.strength)
                    .round()
                    .clamp(0.0, 65535.0) as u16;
                let got_r = f64::from(r_out).round().clamp(0.0, 65535.0) as u16;
                let got_g = f64::from(g_out).round().clamp(0.0, 65535.0) as u16;
                let got_b = f64::from(b_out).round().clamp(0.0, 65535.0) as u16;
                got_r == ref_r && got_g == ref_g && got_b == ref_b
            },
        ) {
            Ok(dev) => {
                let mut changed = 0u64;
                for (idx, s) in samples.iter_mut().take(plane_len).enumerate() {
                    let nr = f64::from(dev.planar_rgb[idx]).round().clamp(0.0, 65535.0) as u16;
                    let ng = f64::from(dev.planar_rgb[plane_len + idx])
                        .round()
                        .clamp(0.0, 65535.0) as u16;
                    let nb = f64::from(dev.planar_rgb[2 * plane_len + idx])
                        .round()
                        .clamp(0.0, 65535.0) as u16;
                    if nr != s.r || ng != s.g || nb != s.b {
                        changed += 1;
                    }
                    s.r = nr;
                    s.g = ng;
                    s.b = nb;
                }
                let (_, discovered) = discover_accelerators_snapshot();
                report.changed_pixels = changed;
                report.workers = 1;
                report.elapsed_ms = elapsed_ms(started);
                report.execution = ExecutionReceipt {
                    requested: accelerator.key().to_owned(),
                    selected: dev.backend.clone(),
                    device_name: dev.device_name,
                    device_class: dev.backend,
                    cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa()
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                    workers: 1,
                    unified_memory: dev.unified,
                    resident_bytes: frame_bytes.saturating_add(dev.resident_bytes),
                    transfer_bytes: dev.transfer_bytes,
                    memory_mode: memory_mode_label(policy),
                    precision: "rgba16_f64".to_owned(),
                    elapsed_us: elapsed_us(started),
                    fallback: None,
                    discovered_accelerators: discovered,
                };
                return Ok(report);
            }
            Err(reason) => {
                fallback = Some(reason);
            }
        }
    }

    if frame.dither == DitherMode::FloydSteinberg && frame.levels > 1 {
        let rows: Vec<&mut [crate::video_filters::Sample16]> = samples.chunks_mut(width).collect();
        let mut plane = Samples {
            rows,
            width,
            top: 0,
        };
        let (changed, err_bytes) = posterize_diffused(&mut plane, frame, policy)?;
        if accelerator == AcceleratorMode::Simd && fallback.is_none() {
            fallback = Some((
                "simd".to_owned(),
                "Floyd-Steinberg spatial error diffusion requires sequential scalar CPU execution"
                    .to_owned(),
            ));
        }
        report.changed_pixels = changed;
        report.workers = 1;
        report.elapsed_ms = elapsed_ms(started);
        report.execution = build_cpu_receipt(
            accelerator,
            1,
            frame_bytes.saturating_add(err_bytes),
            "rgba16_f64",
            elapsed_us(started),
            "cpu_scalar",
            fallback,
            policy,
        );
        return Ok(report);
    }

    let allow_simd = accelerator != AcceleratorMode::Cpu;
    let params = kernel_params(frame);
    let plan = band_plan(height, workers);
    let mut bands: Vec<(&mut [crate::video_filters::Sample16], usize, usize)> =
        Vec::with_capacity(plan.len());
    let mut rest = samples;
    let mut top = 0usize;
    for &band_rows in &plan {
        let split_at = band_rows
            .checked_mul(width)
            .ok_or("Posterize 16-bit band pixel count overflows")?;
        let (head, tail) = rest.split_at_mut(split_at);
        bands.push((head, top, band_rows));
        rest = tail;
        top += band_rows;
    }

    let mut changed = 0u64;
    let mut backend = disc_os_ffi::simd_kernels::posterize_vector_backend(allow_simd);
    let mut worker_error: Option<String> = None;
    let mut spawned = 0usize;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands.len());
        for (index, (band, band_top, band_rows)) in bands.into_iter().enumerate() {
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                posterize_samples_band_simd(band, width, band_rows, band_top, &params, allow_simd)
            }) {
                Ok(handle) => {
                    spawned += 1;
                    handles.push((index, handle));
                }
                Err(err) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Posterize worker band {} could not start: {err}",
                            index + 1
                        ));
                    }
                    break;
                }
            }
        }
        for (index, handle) in handles {
            match handle.join() {
                Ok((band_changed, band_backend)) => {
                    changed += band_changed;
                    backend = band_backend;
                }
                Err(payload) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Posterize worker band {} panicked: {}",
                            index + 1,
                            panic_message(payload.as_ref())
                        ));
                    }
                }
            }
        }
    });
    if let Some(error) = worker_error {
        return Err(error);
    }
    let used_workers = spawned.max(1);
    report.changed_pixels = changed;
    report.workers = used_workers;
    report.elapsed_ms = elapsed_ms(started);
    report.execution = build_cpu_receipt(
        accelerator,
        used_workers,
        frame_bytes,
        "rgba16_f64",
        elapsed_us(started),
        backend,
        fallback,
        policy,
    );
    Ok(report)
}

/// Convert a zero-based frame index and rational frame rate
/// `(numerator, denominator)` to the nearest whole millisecond (half-up
/// rounding), saturating at `u64::MAX` (`18_446_744_073_709_551_615`) when
/// narrowing from `u128` so extreme frame counts cannot silently wrap around.
///
/// Both the 8-bit clip path and the high-depth clip path call this function so
/// keyframe timestamps and `start_seconds`/`end_seconds` boundaries agree
/// identically across bit depths.
pub fn frame_time_ms(frame: u64, fps: (u32, u32)) -> u64 {
    let (numerator, denominator) = fps;
    if numerator == 0 || denominator == 0 {
        return 0;
    }
    let num = u128::from(frame) * 1000 * u128::from(denominator);
    let den = u128::from(numerator);
    // Exact rational half-up rounding: floor((num + den / 2) / den).
    let millis = num.saturating_add(den / 2) / den;
    u64::try_from(millis).unwrap_or(u64::MAX)
}

/// Reduce a clip of eight bit frames in place.
///
/// The frames of a clip stand on their own, so they are reduced on several
/// workers at once, with each frame executing on the selected accelerator /
/// runtime-dispatched CPU SIMD backend.
pub fn posterize_clip(
    frames: &mut [Vec<u8>],
    width: usize,
    height: usize,
    fps: (u32, u32),
    settings: &Settings,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<Report> {
    let started = Instant::now();
    let mut report = Report::default();
    if frames.is_empty() || width == 0 || height == 0 {
        report.elapsed_ms = elapsed_ms(started);
        report.execution = build_cpu_receipt(
            settings.accelerator,
            1,
            0,
            "rgba8_f64",
            elapsed_us(started),
            disc_os_ffi::simd_kernels::posterize_vector_backend(
                settings.accelerator != AcceleratorMode::Cpu,
            ),
            None,
            policy,
        );
        return Ok(report);
    }
    // Cap worker count at frames.len() (minimum 1 frame per batch) so no empty worker spawns.
    let workers = effective_workers(workers, policy).min(frames.len()).max(1);
    let chunk = frames.len().div_ceil(workers).max(1);
    let mut worker_error: Option<String> = None;
    let mut spawned = 0usize;
    let mut totals: Vec<Report> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (index, batch) in frames.chunks_mut(chunk).enumerate() {
            let start = index * chunk;
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                let mut batch_report = Report::default();
                for (offset, frame) in batch.iter_mut().enumerate() {
                    let number = (start + offset) as u64;
                    let time_ms = frame_time_ms(number, fps);
                    let frame_settings = settings.at(time_ms);
                    if !settings.active_at(time_ms) {
                        batch_report.frames += 1;
                        continue;
                    }
                    let measured = posterize_bytes(
                        frame,
                        width,
                        height,
                        frame_settings,
                        1,
                        settings.accelerator,
                        policy,
                    )?;
                    batch_report.merge(&measured);
                }
                Ok::<_, String>(batch_report)
            }) {
                Ok(handle) => {
                    spawned += 1;
                    handles.push(handle);
                }
                Err(err) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Posterize clip worker {} could not start: {err}",
                            index + 1
                        ));
                    }
                    break;
                }
            }
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok(batch_report)) => totals.push(batch_report),
                Ok(Err(err)) => {
                    worker_error.get_or_insert(err);
                }
                Err(payload) => {
                    if worker_error.is_none() {
                        worker_error = Some(format!(
                            "Posterize clip worker panicked: {}",
                            panic_message(payload.as_ref())
                        ));
                    }
                }
            }
        }
    });
    if let Some(error) = worker_error {
        return Err(error);
    }
    for batch_report in totals {
        report.merge(&batch_report);
    }
    let used_workers = spawned.max(1);
    report.workers = used_workers;
    report.elapsed_ms = elapsed_ms(started);
    if report.execution.selected.is_empty() {
        report.execution = build_cpu_receipt(
            settings.accelerator,
            used_workers,
            0,
            "rgba8_f64",
            elapsed_us(started),
            disc_os_ffi::simd_kernels::posterize_vector_backend(
                settings.accelerator != AcceleratorMode::Cpu,
            ),
            None,
            policy,
        );
    } else {
        report.execution.workers = used_workers;
        if report.execution.device_class.starts_with("cpu") {
            report.execution.device_name = format!(
                "Host CPU ({used_workers} threads, {})",
                report.execution.selected
            );
        }
    }
    Ok(report)
}

/// Extract a readable message from a panicked worker payload.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        (*msg).to_owned()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "worker thread aborted unexpectedly".to_owned()
    }
}

/// The picture the live preview carries: the source as it was and the source
/// as the effect leaves it.
pub struct Preview {
    /// The width of the picture, in pixels.
    pub width: usize,
    /// The height of the picture, in pixels.
    pub height: usize,
    /// The source pixels, red, green, blue and alpha each.
    pub before: Vec<u8>,
    /// The reduced pixels, red, green, blue and alpha each.
    pub after: Vec<u8>,
    /// Moves to the canvas along with the pixels.
    pub(crate) _lease: DispatchLease,
}

/// Read the first frame of a source and reduce it, for the live preview of the
/// operation panel, parsing JSON text with zero third-party dependencies.
pub fn preview_str(request_json: &str) -> R<Preview> {
    let request = parse_json(request_json)?;
    preview_json(&request)
}

/// Read the first frame of a source and reduce it, for the live preview of the
/// operation panel.
pub fn preview_json(request: &JsonValue) -> R<Preview> {
    let settings = Settings::from_json(request)?;
    let source = request
        .get("source")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The posterize preview needs a source picture")?;
    let policy = crate::memory_budget::shared_system_policy();
    let decoded = crate::color_scopes::read_source(
        std::path::Path::new(source),
        crate::color_scopes::VideoSelection::Default,
        false,
    )?;
    let (width, height) = (decoded.frame.width, decoded.frame.height);
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let rgba_bytes = count
        .checked_mul(4)
        .ok_or("Posterize preview byte count overflows")?;
    let plane_bytes = crate::color_scopes::frame_resident_bytes(&decoded.frame);
    let lease = reserve_dispatch(&policy, plane_bytes, None)
        .map_err(|err| format!("Posterize preview source planes: {err}"))?;
    let frame = decoded.frame;
    let mut before = Vec::new();
    before
        .try_reserve_exact(rgba_bytes)
        .map_err(|_| "Posterize preview could not allocate the picture")?;
    let (red, green, blue) = frame.display_rgb();
    for index in 0..count {
        // Exact 16-bit (0..=65535) to 8-bit (0..=255) rounding scale: 65535 / 255 = 257,
        // half-up rounding bias 128 = 257 / 2; opaque default = 255 (u8::MAX).
        let alpha = frame
            .alpha
            .as_ref()
            .map_or(255, |plane| ((u32::from(plane[index]) + 128) / 257) as u8);
        before.extend_from_slice(&[red[index], green[index], blue[index], alpha]);
    }
    let mut after = before.clone();
    // The preview shows the first frame of the source. A clip whose range
    // starts after that frame leaves the frame untouched when it runs, so
    // the preview leaves it untouched as well. A still carries no timeline,
    // so the effect is always applied to it.
    if crate::color_scopes::is_still_source(std::path::Path::new(source)) || settings.active_at(0) {
        let frame_settings = settings.at(0);
        posterize_bytes(
            &mut after,
            width,
            height,
            frame_settings,
            effective_workers(settings.workers, &policy),
            settings.accelerator,
            &policy,
        )?;
    }
    Ok(Preview {
        width,
        height,
        before,
        after,
        _lease: lease,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat picture of one colour.
    fn flat(width: usize, height: usize, colour: [u8; 4]) -> Vec<u8> {
        let mut data = Vec::with_capacity(width * height * 4);
        for _ in 0..width * height {
            data.extend_from_slice(&colour);
        }
        data
    }

    #[test]
    fn a_two_level_ladder_puts_a_picture_on_its_two_steps() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 2,
            dither: DitherMode::None,
            strength: 1.0,
        };
        let mut data = flat(2, 1, [200, 100, 50, 255]);
        posterize_bytes(&mut data, 2, 1, frame, 1, AcceleratorMode::Auto, &policy).unwrap();
        assert_eq!(data[0], 255, "a tone above half falls on the top step");
        assert_eq!(data[1], 0, "a tone below half falls on the bottom step");
        assert_eq!(data[2], 0, "a tone below half falls on the bottom step");
        assert_eq!(data[3], 255, "alpha is never touched");
        assert_eq!(data[7], 255, "alpha is never touched");
    }

    #[test]
    fn a_strength_blends_the_picture_back_towards_the_original() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 2,
            dither: DitherMode::None,
            strength: 0.5,
        };
        let mut data = flat(1, 1, [100, 100, 100, 255]);
        posterize_bytes(&mut data, 1, 1, frame, 1, AcceleratorMode::Auto, &policy).unwrap();
        let value = f64::from(data[0]);
        assert!(
            (value - 50.0).abs() < 1.5,
            "half strength halves the move, got {value}"
        );
    }

    #[test]
    fn a_zero_strength_picture_is_untouched() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 2,
            dither: DitherMode::None,
            strength: 0.0,
        };
        let mut data = flat(2, 2, [17, 200, 99, 128]);
        let before = data.clone();
        let report =
            posterize_bytes(&mut data, 2, 2, frame, 1, AcceleratorMode::Auto, &policy).unwrap();
        assert_eq!(data, before, "a strength of zero leaves the picture alone");
        assert_eq!(report.changed_pixels, 0);
    }

    #[test]
    fn changed_pixels_counts_only_actual_written_sample_changes() {
        let policy = crate::memory_budget::shared_system_policy();
        // Low strength where floating-point blend differs from input, yet rounds
        // back to the exact same 8-bit integer sample: changed_pixels MUST be 0.
        for dither in [
            DitherMode::None,
            DitherMode::Ordered,
            DitherMode::FloydSteinberg,
        ] {
            for accelerator in [
                AcceleratorMode::Auto,
                AcceleratorMode::Simd,
                AcceleratorMode::Cpu,
            ] {
                let frame = FrameSettings {
                    levels: 4,
                    dither,
                    strength: 0.001,
                };
                let orig = vec![
                    40, 120, 200, 255, // step=85, deltas <= 45, 0.001*45 = 0.045 < 0.5
                    100, 150, 210, 128,
                ];
                let mut data = orig.clone();
                let report =
                    posterize_bytes(&mut data, 2, 1, frame, 2, accelerator, &policy).unwrap();
                assert_eq!(
                    data, orig,
                    "output bytes must be identical for tiny strength ({dither:?}, {accelerator:?})"
                );
                assert_eq!(
                    report.changed_pixels, 0,
                    "changed_pixels must be 0 when written bytes equal input ({dither:?}, {accelerator:?})"
                );

                // Also test levels=1 at tiny strength where 0.001 * 128 = 0.128 < 0.5.
                let one_frame = FrameSettings {
                    levels: 1,
                    dither,
                    strength: 0.001,
                };
                let mut one_data = orig.clone();
                let one_report =
                    posterize_bytes(&mut one_data, 2, 1, one_frame, 2, accelerator, &policy)
                        .unwrap();
                assert_eq!(one_data, orig);
                assert_eq!(one_report.changed_pixels, 0);
            }
        }

        // 16-bit tiny strength where 0.00001 * 32768 = 0.32768 < 0.5 rounds back identically.
        for dither in [
            DitherMode::None,
            DitherMode::Ordered,
            DitherMode::FloydSteinberg,
        ] {
            let orig16 = vec![
                crate::video_filters::Sample16 {
                    r: 10_000,
                    g: 30_000,
                    b: 50_000,
                    a: 65_535,
                },
                crate::video_filters::Sample16 {
                    r: 20_000,
                    g: 40_000,
                    b: 60_000,
                    a: 12_345,
                },
            ];
            let mut s16 = orig16.clone();
            let report = posterize_samples(
                &mut s16,
                2,
                1,
                FrameSettings {
                    levels: 4,
                    dither,
                    strength: 0.00001,
                },
                2,
                AcceleratorMode::Auto,
                &policy,
            )
            .unwrap();
            assert_eq!(s16, orig16);
            assert_eq!(report.changed_pixels, 0);
        }

        // Mixed picture where exactly 1 of 3 pixels changes after rounding.
        let orig_mixed = vec![
            0, 0, 0, 255, // already on rung 0 -> unchanged
            255, 255, 255, 255, // already on rung 255 -> unchanged
            128, 0, 0, 255, // moves to 255 -> changed
        ];
        let mut mixed = orig_mixed.clone();
        let report = posterize_bytes(
            &mut mixed,
            3,
            1,
            FrameSettings {
                levels: 2,
                dither: DitherMode::None,
                strength: 1.0,
            },
            1,
            AcceleratorMode::Auto,
            &policy,
        )
        .unwrap();
        assert_eq!(report.changed_pixels, 1);
    }

    #[test]
    fn r20_execution_receipt_dispatches_simd_and_reports_truthful_fallback() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 5,
            dither: DitherMode::Ordered,
            strength: 0.8,
        };
        let mut src = Vec::with_capacity(64 * 8 * 4);
        for i in 0..(64 * 8) {
            src.extend_from_slice(&[
                ((i * 37 + 11) % 256) as u8,
                ((i * 73 + 29) % 256) as u8,
                ((i * 113 + 7) % 256) as u8,
                255,
            ]);
        }

        let mut auto_buf = src.clone();
        let auto_rep = posterize_bytes(
            &mut auto_buf,
            64,
            8,
            frame,
            2,
            AcceleratorMode::Auto,
            &policy,
        )
        .unwrap();

        let mut simd_buf = src.clone();
        let simd_rep = posterize_bytes(
            &mut simd_buf,
            64,
            8,
            frame,
            2,
            AcceleratorMode::Simd,
            &policy,
        )
        .unwrap();

        let mut cpu_buf = src.clone();
        let cpu_rep =
            posterize_bytes(&mut cpu_buf, 64, 8, frame, 2, AcceleratorMode::Cpu, &policy).unwrap();

        let mut gpu_buf = src.clone();
        let gpu_rep =
            posterize_bytes(&mut gpu_buf, 64, 8, frame, 2, AcceleratorMode::Gpu, &policy).unwrap();

        assert_eq!(
            auto_buf, cpu_buf,
            "auto SIMD must be bit-exact with scalar CPU"
        );
        assert_eq!(simd_buf, cpu_buf, "SIMD must be bit-exact with scalar CPU");
        assert_eq!(
            gpu_buf, cpu_buf,
            "GPU fallback must be bit-exact with scalar CPU"
        );

        let expected_simd = disc_os_ffi::simd_kernels::posterize_vector_backend(true);
        assert_eq!(simd_rep.execution.requested, "simd");
        assert_eq!(simd_rep.execution.selected, expected_simd);
        assert!(!simd_rep.execution.cpu_isa.is_empty());
        assert_eq!(simd_rep.execution.precision, "rgba8_f64");
        assert_eq!(simd_rep.execution.resident_bytes, (64 * 8 * 4) as u64);
        assert_eq!(simd_rep.execution.transfer_bytes, 0);
        assert!(simd_rep.execution.fallback.is_none());

        assert_eq!(cpu_rep.execution.requested, "cpu");
        assert_eq!(cpu_rep.execution.selected, "cpu_scalar");
        assert_eq!(cpu_rep.execution.device_class, "cpu");
        assert!(cpu_rep.execution.fallback.is_none());

        assert_eq!(gpu_rep.execution.requested, "gpu");
        assert_eq!(gpu_rep.execution.selected, expected_simd);
        assert!(
            gpu_rep.execution.fallback.is_some(),
            "GPU request on CPU-only / nonlinear ladder must record truthful fallback"
        );

        // Floyd-Steinberg with explicit simd records truthful fallback to cpu_scalar.
        let mut fs_buf = src;
        let fs_rep = posterize_bytes(
            &mut fs_buf,
            64,
            8,
            FrameSettings {
                levels: 4,
                dither: DitherMode::FloydSteinberg,
                strength: 1.0,
            },
            2,
            AcceleratorMode::Simd,
            &policy,
        )
        .unwrap();
        assert_eq!(fs_rep.execution.selected, "cpu_scalar");
        assert!(fs_rep.execution.fallback.is_some());
        assert!(fs_rep.execution.resident_bytes > (64 * 8 * 4) as u64);
    }

    #[test]
    fn product_owned_json_roundtrips_and_rejects_malformed_input() {
        let doc = JsonValue::object([
            ("str", JsonValue::from("hello \"world\"\nline\\2")),
            ("u64_max", JsonValue::from(u64::MAX)),
            ("neg", JsonValue::from(-42i64)),
            ("float", JsonValue::from(0.75f64)),
            ("flag", JsonValue::from(true)),
            ("empty", JsonValue::Null),
            (
                "list",
                JsonValue::array([JsonValue::from(1u32), JsonValue::from(2u32)]),
            ),
        ]);
        let encoded = doc.to_json_string();
        let parsed = parse_json(&encoded).unwrap();
        assert_eq!(parsed, doc);
        assert_eq!(parsed["u64_max"].as_u64(), Some(u64::MAX));
        assert_eq!(parsed["neg"].as_i64(), Some(-42));
        assert_eq!(parsed["str"].as_str(), Some("hello \"world\"\nline\\2"));
        assert!(parse_json("{bad}").is_err());
        assert!(parse_json("123 trailing").is_err());
    }

    #[test]
    fn an_ordered_dither_spreads_a_flat_picture_over_two_steps() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 2,
            dither: DitherMode::Ordered,
            strength: 1.0,
        };
        let mut data = flat(8, 8, [128, 128, 128, 255]);
        posterize_bytes(&mut data, 8, 8, frame, 1, AcceleratorMode::Auto, &policy).unwrap();
        let steps: Vec<u8> = data.chunks_exact(4).map(|pixel| pixel[0]).collect();
        assert!(
            steps.contains(&0) && steps.contains(&255),
            "the ordered dither spreads the flat picture over both steps"
        );
    }

    #[test]
    fn the_floyd_steinberg_dither_keeps_the_mean_of_the_picture() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 4,
            dither: DitherMode::FloydSteinberg,
            strength: 1.0,
        };
        let mut data = Vec::new();
        for index in 0..(64 * 64) {
            data.extend_from_slice(&[(index % 251) as u8, (index % 253) as u8, 90, 255]);
        }
        let before: u64 = data.chunks_exact(4).map(|pixel| u64::from(pixel[0])).sum();
        posterize_bytes(&mut data, 64, 64, frame, 1, AcceleratorMode::Auto, &policy).unwrap();
        let after: u64 = data.chunks_exact(4).map(|pixel| u64::from(pixel[0])).sum();
        let drift = (after as f64 - before as f64).abs() / before as f64;
        assert!(
            drift < 0.02,
            "the diffused picture keeps its mean, drifted {drift}"
        );
    }

    #[test]
    fn a_band_split_gives_the_same_picture_as_one_worker() {
        let policy = crate::memory_budget::shared_system_policy();
        let frame = FrameSettings {
            levels: 5,
            dither: DitherMode::Ordered,
            strength: 1.0,
        };
        let mut data = Vec::new();
        for index in 0..(32 * 32) {
            data.extend_from_slice(&[(index % 256) as u8, 128, 64, 255]);
        }
        let mut one = data.clone();
        posterize_bytes(&mut one, 32, 32, frame, 1, AcceleratorMode::Auto, &policy).unwrap();
        let mut many = data;
        posterize_bytes(&mut many, 32, 32, frame, 4, AcceleratorMode::Auto, &policy).unwrap();
        assert_eq!(one, many, "the bands of a picture agree on every pixel");
    }

    #[test]
    fn a_keyframe_carries_the_ladder_over_time() {
        let settings = Settings {
            levels: 6,
            dither: DitherMode::None,
            strength: 1.0,
            keyframes: vec![
                Keyframe {
                    time_ms: 0,
                    levels: Some(2),
                    strength: None,
                    dither: None,
                    easing: Easing::Linear,
                },
                Keyframe {
                    time_ms: 1000,
                    levels: Some(8),
                    strength: None,
                    dither: None,
                    easing: Easing::Linear,
                },
            ],
            ..Settings::default()
        };
        assert_eq!(settings.at(0).levels, 2);
        assert_eq!(
            settings.at(500).levels,
            5,
            "the ladder runs between the keyframes"
        );
        assert_eq!(settings.at(1000).levels, 8);
        assert_eq!(settings.at(5000).levels, 8, "the last keyframe holds");
    }

    #[test]
    fn a_keyframe_that_leaves_a_property_out_holds_it() {
        let settings = Settings {
            strength: 0.25,
            keyframes: vec![Keyframe {
                time_ms: 1000,
                levels: Some(4),
                strength: None,
                dither: None,
                easing: Easing::Linear,
            }],
            ..Settings::default()
        };
        assert_eq!(settings.at(5000).strength, 0.25, "the strength holds");
        assert_eq!(settings.at(5000).levels, 4, "the ladder changed");
    }

    #[test]
    fn a_keyframe_steps_the_dither_at_its_moment() {
        let settings = Settings {
            keyframes: vec![Keyframe {
                time_ms: 1000,
                levels: None,
                strength: None,
                dither: Some(DitherMode::Ordered),
                easing: Easing::Linear,
            }],
            ..Settings::default()
        };
        assert_eq!(settings.at(999).dither, DitherMode::None);
        assert_eq!(settings.at(1000).dither, DitherMode::Ordered);
    }

    #[test]
    fn the_active_range_bounds_the_effect() {
        let settings = Settings {
            start_seconds: 1.0,
            end_seconds: Some(2.0),
            ..Settings::default()
        };
        assert!(!settings.active_at(999));
        assert!(settings.active_at(1000));
        assert!(settings.active_at(2000));
        assert!(!settings.active_at(2001));
    }

    #[test]
    fn a_request_carries_only_the_fields_the_posterizer_reads() {
        validate_request_fields(["levels", "accelerator"]).unwrap();
        assert!(validate_request_fields(["cell_size"]).is_err());
    }

    #[test]
    fn the_defaults_refuse_a_source_and_an_output() {
        assert!(validate_defaults_str(r#"{"source":"a.png"}"#).is_err());
        assert!(validate_defaults_str(r#"{"output":"b.png"}"#).is_err());
        assert!(validate_defaults_str(r#"{"levels":1}"#).is_ok());
        assert!(validate_defaults_str(r#"{"levels":8,"accelerator":"simd"}"#).is_ok());
        assert!(validate_defaults_str(r#"{"accelerator":"invalid"}"#).is_err());
        assert!(validate_defaults_str(r#"{"levels":0}"#).is_err());
        assert!(validate_defaults_str(r#"{"bitrate_kbps":4000}"#).is_ok());
        assert!(validate_defaults_str(r#"{"bitrate_kbps":0}"#).is_err());
    }

    #[test]
    fn the_dither_names_are_read_by_the_surfaces() {
        for name in DITHER_MODES {
            let mode = DitherMode::parse(name).expect("every published dither parses");
            assert_eq!(mode.key(), *name);
        }
        assert_eq!(
            DitherMode::parse("FLOYD_STEINBERG"),
            Some(DitherMode::FloydSteinberg)
        );
        assert_eq!(DitherMode::parse("nonsense"), None);
    }

    #[test]
    fn the_preview_shows_the_picture_before_and_after_the_effect() {
        let dir = std::env::temp_dir().join(format!(
            "posterize-effect-preview-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|span| span.as_nanos())
                .unwrap_or_default()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("picture.png");
        let tones = [0u8, 64, 128, 192, 255, 32, 96, 160];
        let mut rgba = Vec::with_capacity(tones.len() * 4);
        for tone in tones {
            rgba.extend_from_slice(&[tone, tone, tone, 255]);
        }
        let png = crate::color_scopes::encode_rgba8_png(4, 2, &rgba).unwrap();
        std::fs::write(&source, &png).unwrap();

        let request = JsonValue::object([
            ("source", JsonValue::from(&source)),
            ("levels", JsonValue::from(2u32)),
            ("dither", JsonValue::from("none")),
        ]);
        let preview = preview_json(&request).unwrap();
        assert_eq!(preview.width, 4);
        assert_eq!(preview.height, 2);
        assert_eq!(preview.before.len(), 4 * 2 * 4);
        assert_eq!(preview.after.len(), 4 * 2 * 4);
        assert_eq!(
            &preview.before[..4],
            &[0, 0, 0, 255],
            "the picture before is the picture as it was read"
        );
        assert_ne!(
            preview.before, preview.after,
            "the preview shows the effect on the picture"
        );
        for index in (0..preview.after.len()).step_by(4) {
            assert!(
                preview.after[index] == 0 || preview.after[index] == 255,
                "the picture after is on the two step ladder"
            );
            assert_eq!(preview.after[index + 3], 255, "alpha is never touched");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn levels_above_256_are_accepted_in_settings_keyframes_and_defaults() {
        let parsed = Settings::from_json_str(r#"{"levels":257}"#).unwrap();
        assert_eq!(parsed.levels, 257);

        let keyframed = Settings::from_json_str(
            r#"{"levels":1024,"keyframes":[{"time_ms":0,"levels":512,"easing":"linear"},{"time_ms":1000,"levels":4096,"easing":"linear"}]}"#,
        )
        .unwrap();
        assert_eq!(keyframed.at(0).levels, 512);
        assert_eq!(keyframed.at(500).levels, 2304);
        assert_eq!(keyframed.at(1000).levels, 4096);

        let max_u32 =
            Settings::from_json(&JsonValue::object([("levels", JsonValue::from(u32::MAX))]))
                .unwrap();
        assert_eq!(max_u32.levels, u32::MAX);

        validate_defaults_str(r#"{"levels":1}"#).unwrap();
        validate_defaults_str(r#"{"levels":1024}"#).unwrap();
        assert_eq!(
            Settings::from_json_str(r#"{"levels":1}"#).unwrap().levels,
            1
        );
        let one_key =
            Settings::from_json_str(r#"{"keyframes":[{"time_ms":0,"levels":1}]}"#).unwrap();
        assert_eq!(one_key.at(0).levels, 1);
        assert!(Settings::from_json_str(r#"{"levels":0}"#).is_err());
        assert!(Settings::from_json_str(r#"{"keyframes":[{"time_ms":0,"levels":0}]}"#).is_err());
    }

    #[test]
    fn one_level_quantizes_to_midpoint_across_depths_dithers_and_keyframes() {
        let policy = crate::memory_budget::shared_system_policy();
        for dither in [
            DitherMode::None,
            DitherMode::Ordered,
            DitherMode::FloydSteinberg,
        ] {
            let frame = FrameSettings {
                levels: 1,
                dither,
                strength: 1.0,
            };
            let mut single_worker = vec![
                0, 64, 255, 200, 128, 128, 128, 42, 10, 200, 240, 255, 255, 0, 127, 0,
            ];
            let mut multi_worker = single_worker.clone();
            let report = posterize_bytes(
                &mut single_worker,
                2,
                2,
                frame,
                1,
                AcceleratorMode::Auto,
                &policy,
            )
            .unwrap();
            let multi_report = posterize_bytes(
                &mut multi_worker,
                2,
                2,
                frame,
                4,
                AcceleratorMode::Auto,
                &policy,
            )
            .unwrap();
            assert_eq!(
                single_worker, multi_worker,
                "band split agrees for levels=1 ({dither:?})"
            );
            assert_eq!(report.frames, 1);
            assert_eq!(report.pixels, 4);
            assert_eq!(
                report.changed_pixels, 3,
                "the pixel already at [128,128,128] is unchanged"
            );
            assert_eq!(multi_report.changed_pixels, 3);
            let expected_alphas = [200u8, 42, 255, 0];
            for (pixel, expected_alpha) in single_worker.chunks_exact(4).zip(expected_alphas) {
                assert_eq!(
                    &pixel[..3],
                    &[128, 128, 128],
                    "levels=1 collapses RGB to midpoint"
                );
                assert_eq!(pixel[3], expected_alpha, "alpha is never touched");
            }
            // Idempotence: a second pass on the already-collapsed image changes zero pixels.
            let second = posterize_bytes(
                &mut single_worker,
                2,
                2,
                frame,
                1,
                AcceleratorMode::Auto,
                &policy,
            )
            .unwrap();
            assert_eq!(second.changed_pixels, 0);

            // 16-bit depth: collapses RGB to 32768 (which narrows to 128 in 8-bit) and keeps alpha.
            let mut samples = vec![
                crate::video_filters::Sample16 {
                    r: 0,
                    g: 32768,
                    b: 65535,
                    a: 12345,
                },
                crate::video_filters::Sample16 {
                    r: 32768,
                    g: 32768,
                    b: 32768,
                    a: 54321,
                },
            ];
            let sample_report =
                posterize_samples(&mut samples, 2, 1, frame, 2, AcceleratorMode::Auto, &policy)
                    .unwrap();
            assert_eq!(sample_report.changed_pixels, 1);
            for sample in &samples {
                assert_eq!((sample.r, sample.g, sample.b), (32768, 32768, 32768));
                assert_eq!(&sample.to_rgba8()[..3], &[128, 128, 128]);
            }
            assert_eq!(samples[0].a, 12345);
            assert_eq!(samples[1].a, 54321);
        }

        // Strength blending works cleanly at levels=1.
        let mut blended = vec![0u8, 128, 254, 99];
        posterize_bytes(
            &mut blended,
            1,
            1,
            FrameSettings {
                levels: 1,
                dither: DitherMode::None,
                strength: 0.5,
            },
            1,
            AcceleratorMode::Auto,
            &policy,
        )
        .unwrap();
        assert_eq!(blended, vec![64, 128, 191, 99]);

        let mut untouched = vec![17u8, 200, 99, 128];
        let before = untouched.clone();
        posterize_bytes(
            &mut untouched,
            1,
            1,
            FrameSettings {
                levels: 1,
                dither: DitherMode::None,
                strength: 0.0,
            },
            1,
            AcceleratorMode::Auto,
            &policy,
        )
        .unwrap();
        assert_eq!(untouched, before);

        // Keyframes interpolate smoothly starting from levels=1.
        let keyframed = Settings::from_json_str(
            r#"{"levels":1,"keyframes":[{"time_ms":0,"levels":1,"easing":"linear"},{"time_ms":1000,"levels":5,"easing":"linear"}]}"#,
        )
        .unwrap();
        assert_eq!(keyframed.at(0).levels, 1);
        assert_eq!(keyframed.at(500).levels, 3);
        assert_eq!(keyframed.at(1000).levels, 5);
    }

    #[test]
    fn high_depth_samples_posterize_above_256_levels() {
        let policy = crate::memory_budget::shared_system_policy();
        let mut samples = vec![
            crate::video_filters::Sample16 {
                r: 0,
                g: 64,
                b: 32768,
                a: 12345,
            },
            crate::video_filters::Sample16 {
                r: 65535,
                g: 1000,
                b: 50000,
                a: 54321,
            },
        ];
        let frame = FrameSettings {
            levels: 512,
            dither: DitherMode::None,
            strength: 1.0,
        };
        let report =
            posterize_samples(&mut samples, 2, 1, frame, 1, AcceleratorMode::Auto, &policy)
                .unwrap();
        assert_eq!(report.frames, 1);
        assert_eq!(report.pixels, 2);
        assert_eq!(samples[0].a, 12345, "alpha is never touched");
        assert_eq!(samples[1].a, 54321, "alpha is never touched");
        assert_eq!(samples[0].r, 0);
        assert_eq!(samples[1].r, 65535);
        let step: f64 = 65535.0 / 511.0;
        let expected_g0 = ((64.0_f64 / step).round() * step).round() as u16;
        let expected_b0 = ((32768.0_f64 / step).round() * step).round() as u16;
        assert_eq!(samples[0].g, expected_g0);
        assert_eq!(samples[0].b, expected_b0);

        let mut identity = vec![crate::video_filters::Sample16 {
            r: 123,
            g: 4567,
            b: 65000,
            a: 40000,
        }];
        let full = FrameSettings {
            levels: 65536,
            dither: DitherMode::None,
            strength: 1.0,
        };
        let full_report =
            posterize_samples(&mut identity, 1, 1, full, 1, AcceleratorMode::Auto, &policy)
                .unwrap();
        assert_eq!(full_report.changed_pixels, 0);
        assert_eq!(identity[0].r, 123);
        assert_eq!(identity[0].g, 4567);
        assert_eq!(identity[0].b, 65000);
        assert_eq!(identity[0].a, 40000);
    }

    #[test]
    fn eight_bit_bytes_accept_levels_above_256_across_dither_modes() {
        let policy = crate::memory_budget::shared_system_policy();
        for dither in [
            DitherMode::None,
            DitherMode::Ordered,
            DitherMode::FloydSteinberg,
        ] {
            for levels in [257u32, 1024, 65536] {
                let mut data = flat(4, 2, [73, 149, 211, 200]);
                let frame = FrameSettings {
                    levels,
                    dither,
                    strength: 1.0,
                };
                posterize_bytes(&mut data, 4, 2, frame, 2, AcceleratorMode::Auto, &policy).unwrap();
                for pixel in data.chunks_exact(4) {
                    assert_eq!(pixel[3], 200, "alpha is never touched");
                }
            }
        }
    }

    /// A gradient picture whose tones a two-level ladder cannot leave whole.
    fn gradient_still(path: &std::path::Path) {
        let mut data = b"P6\n64 16\n255\n".to_vec();
        for y in 0..16u8 {
            for x in 0..64u8 {
                data.extend_from_slice(&[x * 4, y * 16, 128]);
            }
        }
        std::fs::write(path, data).unwrap();
    }

    #[test]
    fn the_preview_reduces_a_still_in_full_even_with_a_range() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("posterize-preview-still");
        let still = data.path.join("still.ppm");
        gradient_still(&still);
        let preview = preview_json(&JsonValue::object([
            ("source", JsonValue::from(&still)),
            ("levels", JsonValue::from(2u32)),
            ("dither", JsonValue::from("none")),
            ("start_seconds", JsonValue::from(1.0f64)),
            ("end_seconds", JsonValue::from(2.0f64)),
        ]))
        .expect("the preview reads the still");
        assert_ne!(
            preview.before, preview.after,
            "a still is reduced in full regardless of any range"
        );
    }

    #[test]
    fn frame_time_ms_uses_rational_half_up_rounding_and_saturates() {
        assert_eq!(frame_time_ms(0, (24, 1)), 0);
        assert_eq!(frame_time_ms(1, (24, 1)), 42);
        assert_eq!(frame_time_ms(2, (24, 1)), 83);
        assert_eq!(frame_time_ms(3, (24, 1)), 125);
        assert_eq!(frame_time_ms(1, (24000, 1001)), 42);
        assert_eq!(frame_time_ms(1, (30, 1)), 33);
        assert_eq!(frame_time_ms(2, (30, 1)), 67);
        assert_eq!(frame_time_ms(1, (25, 1)), 40);
        assert_eq!(frame_time_ms(2, (25, 1)), 80);
        assert_eq!(frame_time_ms(5, (0, 1)), 0);
        assert_eq!(frame_time_ms(5, (24, 0)), 0);
        assert_eq!(frame_time_ms(u64::MAX, (1, 1)), u64::MAX);
    }

    #[test]
    fn posterize_clip_matches_frame_time_ms_at_twenty_four_fps_boundary() {
        let policy = crate::memory_budget::shared_system_policy();
        let make_frames = || {
            vec![
                flat(2, 2, [100, 140, 200, 255]),
                flat(2, 2, [100, 140, 200, 255]),
                flat(2, 2, [100, 140, 200, 255]),
            ]
        };

        let mut frames = make_frames();
        let settings = Settings {
            levels: 2,
            start_seconds: 0.042,
            ..Settings::default()
        };
        let report = posterize_clip(&mut frames, 2, 2, (24, 1), &settings, 2, &policy).unwrap();
        assert_eq!(report.frames, 3);
        assert_eq!(report.active_frames, 2);
        assert_eq!(frames[0], flat(2, 2, [100, 140, 200, 255]));
        assert_ne!(frames[1], flat(2, 2, [100, 140, 200, 255]));
        assert_ne!(frames[2], flat(2, 2, [100, 140, 200, 255]));

        let mut frames = make_frames();
        let settings = Settings {
            levels: 2,
            end_seconds: Some(0.041),
            ..Settings::default()
        };
        let report = posterize_clip(&mut frames, 2, 2, (24, 1), &settings, 2, &policy).unwrap();
        assert_eq!(report.frames, 3);
        assert_eq!(report.active_frames, 1);
        assert_ne!(frames[0], flat(2, 2, [100, 140, 200, 255]));
        assert_eq!(frames[1], flat(2, 2, [100, 140, 200, 255]));
        assert_eq!(frames[2], flat(2, 2, [100, 140, 200, 255]));
    }

    #[test]
    fn the_preview_reads_a_sixteen_bit_ppm_still() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("posterize-preview-ppm16");
        let still = data.path.join("still16.ppm");
        let mut bytes = b"P6\n4 2\n65535\n".to_vec();
        for idx in 0..8u16 {
            let r = idx * 8000 + 123;
            let g = 65535 - idx * 7000;
            let b: u16 = 32768;
            bytes.extend_from_slice(&r.to_be_bytes());
            bytes.extend_from_slice(&g.to_be_bytes());
            bytes.extend_from_slice(&b.to_be_bytes());
        }
        std::fs::write(&still, bytes).unwrap();
        let preview = preview_json(&JsonValue::object([
            ("source", JsonValue::from(&still)),
            ("levels", JsonValue::from(2u32)),
            ("dither", JsonValue::from("none")),
        ]))
        .expect("the preview reads a 16-bit P6 PPM still");
        assert_eq!((preview.width, preview.height), (4, 2));
        assert_ne!(preview.before, preview.after);
    }
}
