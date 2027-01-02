//! Playback preview thumbnails: the chapter and scrub previews a player shows
//! while the user moves along a video's timeline.
//!
//! One preview set is a folder that holds a thumbnail for every chapter, a
//! timestamped image at every configured interval, and an index naming each
//! image and the time it stands for. The set is generated on the active
//! compute topology with hardware/SIMD accelerators enabled by default (and
//! truthful deterministic multicore CPU fallback when disabled), every image
//! is written through the product's own encoders, and the set can be
//! regenerated when the source changes, cancelled while it runs, exported as a
//! timestamped sheet with its own index, and looked up by time so a player
//! shows the matching preview.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::contact_sheet::{
    chapter_at, draw_label, encode_canvas, fit_picture, format_timestamp, frame_at_time,
    frame_duration_ms, frame_time_ms, pack, precision_picture, to8, Fit, Format, ScaleFilter,
};
use crate::footage::{probe_precision_header, PrecisionFrame, PrecisionHeader, PrecisionVideoReader};
use disc_library::interchange_atoms::Chapter;
use disc_library::live_chapter_markers::read_chapters;
use disc_library::media_pipeline::{active_topology, compute, mp4::Mp4Track};
use disc_library::memory_budget::{reserve_host_chunk, reserve_host_memory, HostMemoryLease};
use disc_library::time_remap::{Colour, Picture};
use disc_os_ffi::simd_kernels::{
    active_vector_backend, resample_horizontal_rgba_f32, resample_vertical_rgba_f32,
};

type R<T> = Result<T, String>;

/// Exact IEEE 754 binary64 representation of 2^64 (`u64::MAX + 1`), used to
/// check whether a floating-point value lies strictly within `0..=u64::MAX`.
const U64_EXCLUSIVE_UPPER_F64: f64 = 18_446_744_073_709_551_616.0;

/// Maximum JSON nesting depth accepted by the in-house parser.
const MAX_JSON_DEPTH: usize = 128;

/// Maximum retries when allocating a collision-free staging file or folder.
const MAX_STAGING_ATTEMPTS: usize = 64;

/// The operation name the registry, CLI, RPC, and GUI all carry.
pub const OPERATION: &str = "playback_preview_thumbnails";

/// The index file a preview set carries by default.
pub const DEFAULT_INDEX_NAME: &str = "preview_index.json";

/// The sheet index file an exported preview sheet carries by default.
pub const DEFAULT_SHEET_INDEX_NAME: &str = "preview_sheet_index.json";

/// The file a running generation announces itself with. A cancellation
/// request from another process is told by this file that a generation is
/// running, and the request itself is written beside it.
pub const STATE_FILE_NAME: &str = "generation.state";

/// The file a cancellation request is written to. A generation reads it
/// between the images it writes and stops when it finds it.
pub const CANCEL_FILE_NAME: &str = "cancel.request";

// ---------------------------------------------------------------------------
// In-house RFC 8259 JSON parser and serializer (R1: zero third-party JSON crate)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    UInt(u64),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub(crate) fn object(entries: Vec<(&str, JsonValue)>) -> Self {
        JsonValue::Object(
            entries
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect(),
        )
    }

    pub(crate) fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => entries
                .iter()
                .rev()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v),
            _ => None,
        }
    }

    pub(crate) fn set(&mut self, key: &str, value: JsonValue) {
        if let JsonValue::Object(entries) = self {
            if let Some((_, slot)) = entries.iter_mut().rev().find(|(k, _)| k == key) {
                *slot = value;
            } else {
                entries.push((key.to_owned(), value));
            }
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub(crate) fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::UInt(v) => Some(*v),
            JsonValue::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::UInt(v) => Some(*v as f64),
            JsonValue::Int(v) => Some(*v as f64),
            JsonValue::Float(v) => Some(*v),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub(crate) fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, None, 0);
        out
    }

    pub(crate) fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, Some(2), 0);
        out
    }

    fn write_json(&self, out: &mut String, indent: Option<usize>, depth: usize) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(true) => out.push_str("true"),
            JsonValue::Bool(false) => out.push_str("false"),
            JsonValue::UInt(v) => out.push_str(&v.to_string()),
            JsonValue::Int(v) => out.push_str(&v.to_string()),
            JsonValue::Float(v) => {
                if v.is_finite() {
                    let s = v.to_string();
                    out.push_str(&s);
                    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                        out.push_str(".0");
                    }
                } else {
                    out.push_str("null");
                }
            }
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
                    item.write_json(out, indent, depth + 1);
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
                for (idx, (key, value)) in entries.iter().enumerate() {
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
                    value.write_json(out, indent, depth + 1);
                }
                if let Some(step) = indent {
                    out.push('\n');
                    push_spaces(out, depth * step);
                }
                out.push('}');
            }
        }
    }
}

fn push_spaces(out: &mut String, count: usize) {
    for _ in 0..count {
        out.push(' ');
    }
}

fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> R<JsonValue> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| format!("{OPERATION}: unexpected end of JSON input"))?;
        match b {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "{OPERATION}: unexpected JSON byte 0x{other:02x} at offset {}",
                self.pos
            )),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], value: JsonValue) -> R<JsonValue> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(value)
        } else {
            Err(format!(
                "{OPERATION}: invalid JSON literal at offset {}",
                self.pos
            ))
        }
    }

    fn parse_string(&mut self) -> R<String> {
        if self.peek() != Some(b'"') {
            return Err(format!("{OPERATION}: expected JSON string"));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| format!("{OPERATION}: truncated JSON escape"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(format!(
                                    "{OPERATION}: unpaired high UTF-16 surrogate in JSON string"
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(format!(
                                    "{OPERATION}: invalid low UTF-16 surrogate in JSON string"
                                ));
                            }
                            let combined =
                                0x10000 + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(combined).ok_or_else(|| {
                                format!("{OPERATION}: invalid Unicode scalar in JSON string")
                            })?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(format!(
                                "{OPERATION}: unpaired low UTF-16 surrogate in JSON string"
                            ));
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                format!("{OPERATION}: invalid Unicode scalar in JSON string")
                            })?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!(
                            "{OPERATION}: invalid JSON escape '\\{}'",
                            other as char
                        ));
                    }
                }
            } else if b < 0x20 {
                return Err(format!(
                    "{OPERATION}: unescaped control character in JSON string"
                ));
            } else {
                let slice = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|e| format!("{OPERATION}: invalid UTF-8 in JSON string: {e}"))?;
                let ch = slice.chars().next().ok_or_else(|| {
                    format!("{OPERATION}: unexpected end of JSON string")
                })?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(format!("{OPERATION}: unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> R<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(format!("{OPERATION}: truncated \\u escape in JSON string"));
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| format!("{OPERATION}: invalid hex in JSON \\u escape"))?;
        let value = u16::from_str_radix(hex, 16)
            .map_err(|_| format!("{OPERATION}: invalid hex in JSON \\u escape"))?;
        self.pos += 4;
        Ok(value)
    }

    fn parse_number(&mut self) -> R<JsonValue> {
        let start = self.pos;
        let negative = self.peek() == Some(b'-');
        if negative {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("{OPERATION}: leading zero in JSON number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("{OPERATION}: invalid JSON number at offset {start}")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("{OPERATION}: invalid JSON fractional number"));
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
                return Err(format!("{OPERATION}: invalid JSON exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let token = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| format!("{OPERATION}: invalid JSON number"))?;
        if !is_float {
            if negative {
                if let Ok(signed) = token.parse::<i64>() {
                    return Ok(JsonValue::Int(signed));
                }
            } else if let Ok(unsigned) = token.parse::<u64>() {
                return Ok(JsonValue::UInt(unsigned));
            }
        }
        let float = token
            .parse::<f64>()
            .map_err(|_| format!("{OPERATION}: invalid JSON number '{token}'"))?;
        if !float.is_finite() {
            return Err(format!("{OPERATION}: non-finite JSON number '{token}'"));
        }
        Ok(JsonValue::Float(float))
    }

    fn parse_array(&mut self) -> R<JsonValue> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!("{OPERATION}: JSON nesting exceeds {MAX_JSON_DEPTH}"));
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
                _ => return Err(format!("{OPERATION}: expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_object(&mut self) -> R<JsonValue> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!("{OPERATION}: JSON nesting exceeds {MAX_JSON_DEPTH}"));
        }
        self.pos += 1;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("{OPERATION}: expected ':' in JSON object"));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            entries.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(format!("{OPERATION}: expected ',' or '}}' in JSON object")),
            }
        }
    }
}

pub(crate) fn parse_json(text: &str) -> R<JsonValue> {
    let mut parser = JsonParser::new(text);
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "{OPERATION}: trailing characters after JSON value at offset {}",
            parser.pos
        ));
    }
    Ok(value)
}

fn parse_json_slice(bytes: &[u8]) -> R<JsonValue> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| format!("{OPERATION}: invalid UTF-8 JSON document: {e}"))?;
    parse_json(text)
}

// ---------------------------------------------------------------------------
// In-house FIPS 180-4 SHA-256 media content hash (R1: zero external hash crate)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256State {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256State {
    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = need.min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.h, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.h, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.h, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.h, &block);
        let mut hex = String::with_capacity(64);
        for word in self.h {
            use std::fmt::Write as _;
            let _ = write!(hex, "{word:08x}");
        }
        hex
    }
}

/// Computes a non-identifying SHA-256 content hash of the raw media file bytes
/// in fixed 16 KiB stack chunks (zero heap allocation, zero path/timestamp/user
/// data) to bind a local preview cache to its exact source media.
fn media_content_hash(
    source: &Path,
    cancel_dir: Option<&Path>,
    cancel: Option<&AtomicBool>,
) -> R<String> {
    let mut file = fs::File::open(source)
        .map_err(|e| format!("{OPERATION}: cannot read {}: {e}", source.display()))?;
    let mut hasher = Sha256State::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        if let Some(dir) = cancel_dir {
            if cancel_requested(dir, cancel) {
                return Err(format!("{OPERATION}: cancelled"));
            }
        } else if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(format!("{OPERATION}: cancelled"));
        }
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => hasher.update(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(format!(
                    "{OPERATION}: cannot read {}: {e}",
                    source.display()
                ));
            }
        }
    }
    Ok(hasher.finalize_hex())
}

fn is_valid_sha256_hex(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

// ---------------------------------------------------------------------------
// In-house collision-free staging nonce generator (R1: zero getrandom crate)
// ---------------------------------------------------------------------------

static STAGING_COUNTER: AtomicU64 = AtomicU64::new(1);

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn os_entropy_u64() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut buf = [0u8; 8];
        if let Ok(mut f) = fs::File::open("/dev/urandom") {
            if f.read_exact(&mut buf).is_ok() {
                return Some(u64::from_le_bytes(buf));
            }
        }
    }
    None
}

fn next_staging_nonce() -> u64 {
    let seq = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = u64::from(std::process::id());
    let stack_addr = (&seq as *const u64) as usize as u64;
    let entropy = os_entropy_u64().unwrap_or(0);
    let seed = entropy
        ^ splitmix64(seq)
        ^ splitmix64(nanos.wrapping_mul(0x517c_c1b7_2722_0a95))
        ^ splitmix64((pid << 32) ^ stack_addr);
    splitmix64(seed)
}

// ---------------------------------------------------------------------------
// Accelerator policy and SIMD resampling (R20)
// ---------------------------------------------------------------------------

/// Whether hardware / CPU-cluster vector accelerators are enabled under the
/// active R20 scheduling policy. Enabled by default unless the user explicitly
/// disables accelerators (`--accelerator cpu`, `--cpu`, `DISC_SOFTWARE=1`,
/// `DISC_LIBRARY_DISABLE_ACCELERATORS=1`, persisted `adv.accelerator=cpu`,
/// `adv.force_software`, or `studio.json` `enc.force_software=true` /
/// `enc.device=cpu`).
fn accelerators_enabled_by_policy() -> bool {
    let extra = crate::overrides::load_extra_settings();
    if crate::overrides::resolve_force_software(&extra).value {
        return false;
    }
    if std::env::var("DISC_LIBRARY_DISABLE_ACCELERATORS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    {
        return false;
    }
    if let Some((_, value)) = crate::overrides::get_cli_override("accelerator") {
        return !value.trim().eq_ignore_ascii_case("cpu");
    }
    if !crate::overrides::accelerators_enabled() {
        return false;
    }
    if let Ok(settings) = crate::engine_cli::runtime_settings() {
        if settings.get_bool("enc.force_software").unwrap_or(false) {
            return false;
        }
        if let Ok((val, origin)) = settings.get_with_origin("enc.device") {
            if origin != disc_library::settings_registry::Origin::BuiltInDefault {
                return !val
                    .as_text()
                    .is_some_and(|dev| dev.trim().eq_ignore_ascii_case("cpu"));
            }
        }
    }
    true
}

struct TapPlan {
    count: usize,
    indices: Vec<u32>,
    weights: Vec<f32>,
}

fn build_bilinear_tap_plan(src: usize, dst: usize) -> R<TapPlan> {
    let count = 2usize;
    let total = dst
        .checked_mul(count)
        .ok_or_else(|| format!("{OPERATION}: tap plan size overflows"))?;
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(total)
        .map_err(|e| format!("{OPERATION}: cannot allocate resample tap indices: {e}"))?;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(total)
        .map_err(|e| format!("{OPERATION}: cannot allocate resample tap weights: {e}"))?;
    for d in 0..dst {
        let f = ((f64::from(d as u32) + 0.5) * f64::from(src as u32) / f64::from(dst as u32) - 0.5)
            .clamp(0.0, (src - 1) as f64);
        let i0 = f.floor() as usize;
        let i1 = (i0 + 1).min(src - 1);
        let w1 = (f - i0 as f64) as f32;
        let w0 = 1.0 - w1;
        indices.push(i0 as u32);
        indices.push(i1 as u32);
        weights.push(w0);
        weights.push(w1);
    }
    Ok(TapPlan {
        count,
        indices,
        weights,
    })
}

fn build_box_tap_plan(src: usize, dst: usize) -> R<TapPlan> {
    let mut max_taps = 1usize;
    for d in 0..dst {
        let p0 = f64::from(d as u32) * f64::from(src as u32) / f64::from(dst as u32);
        let p1 = f64::from(d as u32 + 1) * f64::from(src as u32) / f64::from(dst as u32);
        let s0 = (p0.floor() as usize).min(src - 1);
        let s1 = (p1.ceil() as usize).min(src);
        max_taps = max_taps.max(s1.saturating_sub(s0).max(1));
    }
    let total = dst
        .checked_mul(max_taps)
        .ok_or_else(|| format!("{OPERATION}: box tap plan size overflows"))?;
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(total)
        .map_err(|e| format!("{OPERATION}: cannot allocate box tap indices: {e}"))?;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(total)
        .map_err(|e| format!("{OPERATION}: cannot allocate box tap weights: {e}"))?;
    for d in 0..dst {
        let p0 = f64::from(d as u32) * f64::from(src as u32) / f64::from(dst as u32);
        let p1 = f64::from(d as u32 + 1) * f64::from(src as u32) / f64::from(dst as u32);
        let s0 = (p0.floor() as usize).min(src - 1);
        let s1 = (p1.ceil() as usize).min(src);
        let base_idx = indices.len();
        let mut weight_sum = 0.0f64;
        for s in s0..s1 {
            let cov = (p1.min((s + 1) as f64) - p0.max(s as f64)).max(0.0);
            if cov > 0.0 {
                indices.push(s as u32);
                weights.push(cov as f32);
                weight_sum += cov;
            }
        }
        let emitted = indices.len() - base_idx;
        if emitted == 0 || weight_sum <= 0.0 {
            indices.truncate(base_idx);
            weights.truncate(base_idx);
            indices.push(s0 as u32);
            weights.push(1.0);
        } else {
            let inv = (1.0 / weight_sum) as f32;
            for w in &mut weights[base_idx..] {
                *w *= inv;
            }
        }
        while indices.len() - base_idx < max_taps {
            indices.push(s0 as u32);
            weights.push(0.0);
        }
    }
    Ok(TapPlan {
        count: max_taps,
        indices,
        weights,
    })
}

/// Resamples a picture using runtime-dispatched CPU SIMD kernels
/// (`AVX-512` / `AVX2+FMA` / `AVX2` / `SSE4.2` / `NEON` / `SVE` / `SVE2`) for
/// separable Bilinear and Box filters when `allow_simd` is true, falling back
/// cleanly to scalar CPU when accelerators are disabled or for Nearest.
fn resample_accelerated(
    picture: &Picture,
    dw: usize,
    dh: usize,
    filter: ScaleFilter,
    allow_simd: bool,
) -> R<Vec<u32>> {
    if !allow_simd || matches!(filter, ScaleFilter::Nearest) {
        return crate::contact_sheet::resample(picture, dw, dh, filter);
    }
    let sw = picture.width() as usize;
    let sh = picture.height() as usize;
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Err("a thumbnail carries no pixels".to_owned());
    }
    let h_plan = match filter {
        ScaleFilter::Bilinear => build_bilinear_tap_plan(sw, dw)?,
        ScaleFilter::Box => build_box_tap_plan(sw, dw)?,
        ScaleFilter::Nearest => unreachable!(),
    };
    let v_plan = match filter {
        ScaleFilter::Bilinear => build_bilinear_tap_plan(sh, dh)?,
        ScaleFilter::Box => build_box_tap_plan(sh, dh)?,
        ScaleFilter::Nearest => unreachable!(),
    };
    let horiz_len = sh
        .checked_mul(dw)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| format!("{OPERATION}: resample intermediate buffer overflows"))?;
    let src_row_len = sw
        .checked_mul(4)
        .ok_or_else(|| format!("{OPERATION}: resample source row overflows"))?;
    let dst_row_len = dw
        .checked_mul(4)
        .ok_or_else(|| format!("{OPERATION}: resample destination row overflows"))?;
    let out_len = dw
        .checked_mul(dh)
        .ok_or_else(|| format!("{OPERATION}: thumbnail buffer overflows"))?;

    let mut horiz = Vec::new();
    horiz
        .try_reserve_exact(horiz_len)
        .map_err(|e| format!("{OPERATION}: cannot allocate resample buffer ({dw}x{sh}): {e}"))?;
    horiz.resize(horiz_len, 0.0f32);

    let mut src_f = Vec::new();
    src_f
        .try_reserve_exact(src_row_len)
        .map_err(|e| format!("{OPERATION}: cannot allocate source row buffer: {e}"))?;
    src_f.resize(src_row_len, 0.0f32);

    let pixels = picture.pixels();
    for sy in 0..sh {
        let src_row = &pixels[sy * sw..(sy + 1) * sw];
        for (col, colour) in src_row.iter().enumerate() {
            let base = col * 4;
            src_f[base] = f32::from(colour.r);
            src_f[base + 1] = f32::from(colour.g);
            src_f[base + 2] = f32::from(colour.b);
            src_f[base + 3] = 65_535.0;
        }
        let dst_row = &mut horiz[sy * dw * 4..(sy + 1) * dw * 4];
        resample_horizontal_rgba_f32(
            &src_f,
            sw,
            dst_row,
            h_plan.count,
            &h_plan.indices,
            &h_plan.weights,
            allow_simd,
        );
    }

    let mut dst_f = Vec::new();
    dst_f
        .try_reserve_exact(dst_row_len)
        .map_err(|e| format!("{OPERATION}: cannot allocate destination row buffer: {e}"))?;
    dst_f.resize(dst_row_len, 0.0f32);

    let mut row_slices: Vec<&[f32]> = Vec::new();
    row_slices
        .try_reserve_exact(v_plan.count)
        .map_err(|e| format!("{OPERATION}: cannot allocate vertical tap slice list: {e}"))?;

    let mut out = Vec::new();
    out.try_reserve_exact(out_len)
        .map_err(|e| format!("{OPERATION}: cannot allocate thumbnail buffer ({dw}x{dh}): {e}"))?;
    for dy in 0..dh {
        let tap_base = dy * v_plan.count;
        row_slices.clear();
        for t in 0..v_plan.count {
            let sy = (v_plan.indices[tap_base + t] as usize).min(sh - 1);
            row_slices.push(&horiz[sy * dw * 4..(sy + 1) * dw * 4]);
        }
        let weights = &v_plan.weights[tap_base..tap_base + v_plan.count];
        resample_vertical_rgba_f32(&row_slices, weights, &mut dst_f, allow_simd);
        for col in 0..dw {
            let base = col * 4;
            out.push(pack(
                to8(f64::from(dst_f[base])),
                to8(f64::from(dst_f[base + 1])),
                to8(f64::from(dst_f[base + 2])),
            ));
        }
    }
    Ok(out)
}

/// Fitted dimensions `(dw, dh)` produced by `fit_picture_accelerated` before
/// letterboxing or cropping into `(cell_w, cell_h)`.
fn fitted_resample_dims(sw: usize, sh: usize, cell_w: usize, cell_h: usize, fit: Fit) -> (usize, usize) {
    let sw = sw.max(1);
    let sh = sh.max(1);
    match fit {
        Fit::Stretch => (cell_w, cell_h),
        Fit::Contain => {
            let scale = (f64::from(cell_w as u32) / f64::from(sw as u32))
                .min(f64::from(cell_h as u32) / f64::from(sh as u32));
            let dw = ((f64::from(sw as u32) * scale).round() as usize).clamp(1, cell_w);
            let dh = ((f64::from(sh as u32) * scale).round() as usize).clamp(1, cell_h);
            (dw, dh)
        }
        Fit::Crop => {
            let scale = (f64::from(cell_w as u32) / f64::from(sw as u32))
                .max(f64::from(cell_h as u32) / f64::from(sh as u32));
            let dw = ((f64::from(sw as u32) * scale).ceil() as usize).max(cell_w);
            let dh = ((f64::from(sh as u32) * scale).ceil() as usize).max(cell_h);
            (dw, dh)
        }
    }
}

/// Places a frame into one thumbnail cell using SIMD-accelerated resampling
/// when `allow_simd` is true, falling back cleanly to scalar `fit_picture`.
fn fit_picture_accelerated(
    picture: &Picture,
    cell_w: usize,
    cell_h: usize,
    fit: Fit,
    filter: ScaleFilter,
    background: u32,
    allow_simd: bool,
) -> R<Vec<u32>> {
    if !allow_simd || matches!(filter, ScaleFilter::Nearest) {
        return fit_picture(picture, cell_w, cell_h, fit, filter, background);
    }
    let sw = picture.width() as usize;
    let sh = picture.height() as usize;
    if sw == 0 || sh == 0 {
        return Err("a decoded frame carries no pixels".to_owned());
    }
    let (dw, dh) = fitted_resample_dims(sw, sh, cell_w, cell_h, fit);
    match fit {
        Fit::Stretch => resample_accelerated(picture, dw, dh, filter, allow_simd),
        Fit::Contain => {
            let small = resample_accelerated(picture, dw, dh, filter, allow_simd)?;
            let count = cell_w
                .checked_mul(cell_h)
                .ok_or_else(|| "a thumbnail cell exceeds address space".to_owned())?;
            let mut canvas = Vec::new();
            canvas
                .try_reserve_exact(count)
                .map_err(|e| format!("cannot allocate thumbnail cell ({cell_w}x{cell_h}): {e}"))?;
            canvas.resize(count, background);
            let offset_x = (cell_w - dw) / 2;
            let offset_y = (cell_h - dh) / 2;
            for row in 0..dh {
                let start = (offset_y + row) * cell_w + offset_x;
                canvas[start..start + dw].copy_from_slice(&small[row * dw..(row + 1) * dw]);
            }
            Ok(canvas)
        }
        Fit::Crop => {
            let large = resample_accelerated(picture, dw, dh, filter, allow_simd)?;
            let offset_x = (dw - cell_w) / 2;
            let offset_y = (dh - cell_h) / 2;
            let count = cell_w
                .checked_mul(cell_h)
                .ok_or_else(|| "a thumbnail cell exceeds address space".to_owned())?;
            let mut canvas = Vec::new();
            canvas
                .try_reserve_exact(count)
                .map_err(|e| format!("cannot allocate thumbnail cell ({cell_w}x{cell_h}): {e}"))?;
            canvas.resize(count, background);
            for row in 0..cell_h {
                let start = row * cell_w;
                let from = (offset_y + row) * dw + offset_x;
                canvas[start..start + cell_w].copy_from_slice(&large[from..from + cell_w]);
            }
            Ok(canvas)
        }
    }
}

// ---------------------------------------------------------------------------
// Domain types and request option parsing
// ---------------------------------------------------------------------------

/// What one preview in a set stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewKind {
    /// The image marks the start of a chapter.
    Chapter,
    /// The image marks a fixed interval along the timeline.
    Interval,
}

impl PreviewKind {
    fn name(self) -> &'static str {
        match self {
            PreviewKind::Chapter => "chapter",
            PreviewKind::Interval => "interval",
        }
    }

    fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "chapter" => Ok(PreviewKind::Chapter),
            "interval" => Ok(PreviewKind::Interval),
            other => Err(format!(
                "The preview kind must be one of chapter, interval, got {other}"
            )),
        }
    }
}

/// What one run of the operation does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Build the preview set from the source.
    Generate,
    /// Build the preview set again when the source changed.
    Regenerate,
    /// Ask a running generation to stop.
    Cancel,
    /// Compose the preview set into a timestamped sheet and an index.
    Export,
    /// Find the preview and the chapter a time falls on.
    Lookup,
    /// Report the state of the preview set without changing it.
    Status,
}

impl Action {
    fn name(self) -> &'static str {
        match self {
            Action::Generate => "generate",
            Action::Regenerate => "regenerate",
            Action::Cancel => "cancel",
            Action::Export => "export",
            Action::Lookup => "lookup",
            Action::Status => "status",
        }
    }

    fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "generate" => Ok(Action::Generate),
            "regenerate" => Ok(Action::Regenerate),
            "cancel" => Ok(Action::Cancel),
            "export" => Ok(Action::Export),
            "lookup" => Ok(Action::Lookup),
            "status" => Ok(Action::Status),
            other => Err(format!(
                "{OPERATION}: unknown action '{other}' (expected generate, regenerate, cancel, export, lookup or status)"
            )),
        }
    }
}

/// One preview image a set holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreviewEntry {
    /// Where in the source the image stands, in milliseconds.
    pub timestamp_ms: u64,
    /// Whether the image marks a chapter or an interval.
    pub kind: PreviewKind,
    /// The chapter the image marks, when it marks one.
    pub chapter: Option<usize>,
    /// The chapter title the image marks, when it marks one.
    pub title: Option<String>,
    /// The image file name inside the preview set folder.
    pub file: String,
}

impl PreviewEntry {
    fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("timestamp_ms", JsonValue::UInt(self.timestamp_ms)),
            ("kind", JsonValue::String(self.kind.name().to_owned())),
            (
                "chapter",
                match self.chapter {
                    Some(n) => JsonValue::UInt(n as u64),
                    None => JsonValue::Null,
                },
            ),
            (
                "title",
                match &self.title {
                    Some(t) => JsonValue::String(t.clone()),
                    None => JsonValue::Null,
                },
            ),
            ("file", JsonValue::String(self.file.clone())),
        ])
    }

    fn from_json(value: &JsonValue) -> R<Self> {
        let timestamp_ms = value
            .get("timestamp_ms")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| format!("{OPERATION}: a preview entry carries no timestamp"))?;
        let kind = PreviewKind::parse(
            value
                .get("kind")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| format!("{OPERATION}: a preview entry carries no kind"))?,
        )?;
        let file = value
            .get("file")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("{OPERATION}: a preview entry carries no file name"))?;
        let file = validate_plain_file_name("preview entry file", file)?;
        let chapter = match value.get("chapter").and_then(JsonValue::as_u64) {
            Some(number) => Some(usize::try_from(number).map_err(|_| {
                format!("{OPERATION}: a preview entry chapter index is out of range")
            })?),
            None => None,
        };
        Ok(Self {
            timestamp_ms,
            kind,
            chapter,
            title: value
                .get("title")
                .and_then(JsonValue::as_str)
                .map(str::to_owned),
            file,
        })
    }
}

/// Everything one run of the operation reads from its request.
#[derive(Debug)]
struct Options {
    source: PathBuf,
    output_dir: PathBuf,
    action: Action,
    interval_ms: u64,
    chapter_thumbnails: bool,
    thumbnail_width: u32,
    thumbnail_height: u32,
    scale_filter: ScaleFilter,
    fit: Fit,
    format: Format,
    background: u32,
    label_timestamp: bool,
    label_chapter: bool,
    label_px: u32,
    label_color: u32,
    sheet_rows: u32,
    sheet_columns: u32,
    sheet_spacing: u32,
    sheet_margin: u32,
    sheet_cell_width: u32,
    sheet_cell_height: u32,
    sheet_name_pattern: String,
    index_name: String,
    sheet_index_name: String,
    start_ms: u64,
    end_ms: u64,
    workers: u32,
    force: bool,
    position_ms: u64,
}

fn field_text(input: &JsonValue, key: &str, default: &str) -> String {
    match input.get(key) {
        Some(JsonValue::String(value)) => value.clone(),
        Some(JsonValue::UInt(v)) => v.to_string(),
        Some(JsonValue::Int(v)) => v.to_string(),
        Some(JsonValue::Float(v)) => v.to_string(),
        _ => default.to_owned(),
    }
}

fn field_uint(input: &JsonValue, key: &str, default: u32) -> R<u32> {
    match input.get(key) {
        Some(JsonValue::UInt(v)) => {
            u32::try_from(*v).map_err(|_| format!("The {key} is out of range"))
        }
        Some(JsonValue::Int(v)) => {
            if *v < 0 {
                Err(format!("The {key} must not be negative"))
            } else {
                u32::try_from(*v).map_err(|_| format!("The {key} is out of range"))
            }
        }
        Some(JsonValue::Float(number)) => {
            if !number.is_finite() || number.fract() != 0.0 {
                Err(format!("The {key} must be a whole number"))
            } else if *number < 0.0 {
                Err(format!("The {key} must not be negative"))
            } else if *number > f64::from(u32::MAX) {
                Err(format!("The {key} is out of range"))
            } else {
                Ok(*number as u32)
            }
        }
        Some(JsonValue::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a whole number")),
    }
}

fn field_u64(input: &JsonValue, key: &str, default: u64) -> R<u64> {
    match input.get(key) {
        Some(JsonValue::UInt(v)) => Ok(*v),
        Some(JsonValue::Int(v)) => {
            u64::try_from(*v).map_err(|_| format!("The {key} must not be negative"))
        }
        Some(JsonValue::Float(number)) => {
            if !number.is_finite() {
                Err(format!("The {key} must be a whole number"))
            } else if *number < 0.0 {
                Err(format!("The {key} must not be negative"))
            } else if number.fract() != 0.0 {
                Err(format!("The {key} must be a whole number"))
            } else if *number >= U64_EXCLUSIVE_UPPER_F64 {
                Err(format!("The {key} is out of range"))
            } else {
                Ok(*number as u64)
            }
        }
        Some(JsonValue::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a whole number")),
    }
}

fn field_float(input: &JsonValue, key: &str, default: f64) -> R<f64> {
    match input.get(key) {
        Some(v @ (JsonValue::UInt(_) | JsonValue::Int(_) | JsonValue::Float(_))) => v
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| format!("The {key} must be a number")),
        Some(JsonValue::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a number")),
    }
}

fn field_bool(input: &JsonValue, key: &str, default: bool) -> R<bool> {
    match input.get(key) {
        Some(JsonValue::Bool(flag)) => Ok(*flag),
        Some(JsonValue::UInt(v)) => Ok(*v != 0),
        Some(JsonValue::Int(v)) => Ok(*v != 0),
        Some(JsonValue::String(text)) => match text.trim() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" => Ok(false),
            _ => Err(format!("The {key} must be a switch")),
        },
        Some(JsonValue::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a switch")),
    }
}

fn field_choice(input: &JsonValue, key: &str, names: &[&str], default: &str) -> R<String> {
    let value = match input.get(key) {
        Some(JsonValue::String(text)) => text.trim().to_string(),
        Some(JsonValue::UInt(v)) => v.to_string(),
        Some(JsonValue::Int(v)) => v.to_string(),
        Some(JsonValue::Float(v)) => v.to_string(),
        Some(JsonValue::Null) | None => return Ok(default.to_string()),
        Some(_) => return Err(format!("The {key} must be one of {}", names.join(", "))),
    };
    if names.iter().any(|name| *name == value) {
        return Ok(value);
    }
    Err(format!("The {key} must be one of {}", names.join(", ")))
}

fn field_color(input: &JsonValue, key: &str, default: u32) -> R<u32> {
    let text = field_text(input, key, "");
    if text.trim().is_empty() {
        return Ok(default);
    }
    let trimmed = text.trim().trim_start_matches('#');
    if trimmed.len() != 6 {
        return Err(format!("The {key} must be a #RRGGBB colour, got {trimmed}"));
    }
    u32::from_str_radix(trimmed, 16)
        .map_err(|_| format!("The {key} must be a #RRGGBB colour, got {trimmed}"))
}

/// Validates an optional output directory path (empty or free of NUL bytes and
/// `..` parent-directory traversal).
fn validate_output_dir(raw: &str) -> R<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(PathBuf::new());
    }
    if raw.contains('\0') {
        return Err(format!(
            "{OPERATION}: the output_dir must not contain NUL bytes"
        ));
    }
    if Path::new(trimmed)
        .components()
        .any(|component| matches!(component, Component::ParentDir))
        || trimmed.split(['/', '\\']).any(|segment| segment == "..")
    {
        return Err(format!(
            "{OPERATION}: the output_dir must not contain '..' parent-directory traversal"
        ));
    }
    Ok(PathBuf::from(trimmed))
}

/// Validates a single-component plain file name staying strictly inside the
/// preview output directory.
fn validate_plain_file_name(field: &str, raw: &str) -> R<String> {
    disc_library::settings_registry::validate_plain_file_name(raw)
        .map_err(|reason| format!("{OPERATION}: invalid {field} '{raw}': {reason}"))?;
    Ok(raw.trim().to_string())
}

/// Validates a preview or sheet index file name (`index_name` /
/// `sheet_index_name`), rejecting path traversal, separators, drive prefixes,
/// and reserved control/staging/image names.
pub fn validate_index_name(field: &str, raw: &str) -> R<String> {
    disc_library::settings_registry::validate_preview_index_name(raw)
        .map_err(|reason| format!("{OPERATION}: invalid {field} '{raw}': {reason}"))?;
    Ok(raw.trim().to_string())
}

fn parse_options(request: &JsonValue) -> R<Options> {
    let action = Action::parse(&field_text(request, "action", "generate"))?;
    let source = field_text(request, "source", "");
    if source.trim().is_empty() {
        return Err(format!("{OPERATION}: the source is required"));
    }
    let source = PathBuf::from(source.trim());
    if !source.is_file() {
        return Err(format!("{OPERATION}: {} is not a file", source.display()));
    }
    let interval_seconds = field_float(request, "interval_seconds", 5.0)?;
    if !(interval_seconds > 0.0) {
        return Err(format!(
            "{OPERATION}: the interval_seconds must be greater than zero"
        ));
    }
    let scaled_ms = interval_seconds * 1000.0;
    if !scaled_ms.is_finite() || scaled_ms >= U64_EXCLUSIVE_UPPER_F64 {
        return Err(format!(
            "{OPERATION}: the interval_seconds exceeds the u64 millisecond range (max {} ms)",
            u64::MAX
        ));
    }
    let interval_ms = scaled_ms.round() as u64;
    if interval_ms == 0 {
        return Err(format!(
            "{OPERATION}: the interval_seconds must round to at least 1 ms"
        ));
    }
    let output_dir = validate_output_dir(&field_text(request, "output_dir", ""))?;
    let format = Format::parse(&field_choice(
        request,
        "format",
        &["png", "jpeg", "webp"],
        "png",
    )?)?;
    let index_name = {
        let name = field_text(request, "index_name", "");
        if name.trim().is_empty() {
            DEFAULT_INDEX_NAME.to_string()
        } else {
            validate_index_name("index_name", &name)?
        }
    };
    let explicit_sheet_index = request
        .get("sheet_index_name")
        .and_then(JsonValue::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    let sheet_index_name = {
        let name = field_text(request, "sheet_index_name", "");
        if name.trim().is_empty() {
            DEFAULT_SHEET_INDEX_NAME.to_string()
        } else {
            validate_index_name("sheet_index_name", &name)?
        }
    };
    if (action == Action::Export || explicit_sheet_index)
        && index_name.eq_ignore_ascii_case(&sheet_index_name)
    {
        return Err(format!(
            "{OPERATION}: sheet_index_name ('{sheet_index_name}') must differ from index_name ('{index_name}') so exporting does not overwrite the preview index"
        ));
    }
    let sheet_name_pattern = {
        let pattern = field_text(request, "sheet_name_pattern", "");
        if pattern.trim().is_empty() {
            "{name}_preview_sheet_{page}".to_string()
        } else {
            validate_plain_file_name("sheet_name_pattern", &pattern)?
        }
    };
    let thumbnail_width = field_uint(request, "thumbnail_width", 160)?;
    if thumbnail_width == 0 {
        return Err(format!(
            "{OPERATION}: the thumbnail_width must be greater than zero"
        ));
    }
    let label_px = field_uint(request, "label_px", 14)?;
    if label_px == 0 {
        return Err(format!(
            "{OPERATION}: the label_px must be greater than zero"
        ));
    }
    let sheet_rows = field_uint(request, "sheet_rows", 4)?;
    if sheet_rows == 0 {
        return Err(format!(
            "{OPERATION}: the sheet_rows must be greater than zero"
        ));
    }
    let sheet_columns = field_uint(request, "sheet_columns", 5)?;
    if sheet_columns == 0 {
        return Err(format!(
            "{OPERATION}: the sheet_columns must be greater than zero"
        ));
    }
    Ok(Options {
        source,
        output_dir,
        action,
        interval_ms,
        chapter_thumbnails: field_bool(request, "chapter_thumbnails", true)?,
        thumbnail_width,
        thumbnail_height: field_uint(request, "thumbnail_height", 0)?,
        scale_filter: ScaleFilter::parse(&field_choice(
            request,
            "scale_filter",
            &["nearest", "bilinear", "box"],
            "bilinear",
        )?)?,
        fit: Fit::parse(&field_choice(
            request,
            "fit",
            &["contain", "stretch", "crop"],
            "contain",
        )?)?,
        format,
        background: field_color(request, "background", 0x00_00_00)?,
        label_timestamp: field_bool(request, "label_timestamp", false)?,
        label_chapter: field_bool(request, "label_chapter", false)?,
        label_px,
        label_color: field_color(request, "label_color", 0xff_ff_ff)?,
        sheet_rows,
        sheet_columns,
        sheet_spacing: field_uint(request, "sheet_spacing", 8)?,
        sheet_margin: field_uint(request, "sheet_margin", 8)?,
        sheet_cell_width: field_uint(request, "sheet_cell_width", 0)?,
        sheet_cell_height: field_uint(request, "sheet_cell_height", 0)?,
        sheet_name_pattern,
        index_name,
        sheet_index_name,
        start_ms: field_u64(request, "start_ms", 0)?,
        end_ms: field_u64(request, "end_ms", 0)?,
        workers: field_uint(request, "workers", 0)?,
        force: field_bool(request, "force", false)?,
        position_ms: field_u64(request, "position_ms", 0)?,
    })
}

/// The folder a preview set lives in: the one the request names, or one
/// beside the source named after it.
pub fn preview_directory(source: &Path, output_dir: &Path) -> PathBuf {
    if output_dir.as_os_str().is_empty() {
        let stem = source
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_else(|| "source".to_string());
        source
            .parent()
            .map(|parent| parent.join(format!("{stem}_previews")))
            .unwrap_or_else(|| PathBuf::from(format!("{stem}_previews")))
    } else {
        output_dir.to_path_buf()
    }
}

/// The file the set's index is written to, validated to stay strictly inside
/// `directory`.
pub fn checked_index_path(directory: &Path, index_name: &str) -> R<PathBuf> {
    let clean = validate_index_name("index_name", index_name)?;
    Ok(directory.join(clean))
}

/// The file the set's index is written to.
#[allow(dead_code)]
pub fn index_path(directory: &Path, index_name: &str) -> PathBuf {
    checked_index_path(directory, index_name).unwrap_or_else(|_| directory.join(DEFAULT_INDEX_NAME))
}

/// The name a generation announces itself with while it runs.
fn state_path(directory: &Path) -> PathBuf {
    directory.join(STATE_FILE_NAME)
}

/// The file a cancellation request is written to.
fn cancel_path(directory: &Path) -> PathBuf {
    directory.join(CANCEL_FILE_NAME)
}

// ---------------------------------------------------------------------------
// Local cache preview index (no paths, timestamps, or tracking)
// ---------------------------------------------------------------------------

/// The index a preview set carries on disk. Persists preview-set geometry,
/// completion state, entry metadata, and a non-identifying SHA-256 media
/// content hash so a cached preview set cannot be accepted for a different
/// source media file — never source paths, output paths, generation timestamps,
/// or user/creator metadata.
struct Index {
    media_hash: String,
    duration_ms: u64,
    interval_ms: u64,
    format: String,
    width: u32,
    height: u32,
    complete: bool,
    cancelled: bool,
    planned_previews: usize,
    entries: Vec<PreviewEntry>,
}

impl Index {
    /// Whether the index records a complete, uncanceled build covering every
    /// planned preview.
    fn is_complete(&self) -> bool {
        self.complete
            && !self.cancelled
            && self.planned_previews > 0
            && self.entries.len() == self.planned_previews
    }

    fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("operation", JsonValue::String(OPERATION.to_owned())),
            ("media_hash", JsonValue::String(self.media_hash.clone())),
            ("duration_ms", JsonValue::UInt(self.duration_ms)),
            ("interval_ms", JsonValue::UInt(self.interval_ms)),
            ("format", JsonValue::String(self.format.clone())),
            ("width", JsonValue::UInt(u64::from(self.width))),
            ("height", JsonValue::UInt(u64::from(self.height))),
            ("complete", JsonValue::Bool(self.complete)),
            ("cancelled", JsonValue::Bool(self.cancelled)),
            ("planned_previews", JsonValue::UInt(self.planned_previews as u64)),
            (
                "previews",
                JsonValue::Array(self.entries.iter().map(PreviewEntry::to_json).collect()),
            ),
        ])
    }

    fn from_json(value: &JsonValue) -> R<Self> {
        let entries = value
            .get("previews")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| format!("{OPERATION}: the preview index carries no previews"))?
            .iter()
            .map(PreviewEntry::from_json)
            .collect::<R<Vec<_>>>()?;
        let cancelled = value
            .get("cancelled")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let planned_previews = match value.get("planned_previews").and_then(JsonValue::as_u64) {
            Some(count) => usize::try_from(count).map_err(|_| {
                format!("{OPERATION}: the preview index planned_previews is out of range")
            })?,
            None => entries.len(),
        };
        let width = u32::try_from(value.get("width").and_then(JsonValue::as_u64).unwrap_or(0))
            .map_err(|_| format!("{OPERATION}: the preview index width exceeds u32::MAX"))?;
        let height = u32::try_from(value.get("height").and_then(JsonValue::as_u64).unwrap_or(0))
            .map_err(|_| format!("{OPERATION}: the preview index height exceeds u32::MAX"))?;
        let complete = value
            .get("complete")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false)
            && !cancelled
            && planned_previews > 0
            && entries.len() == planned_previews;
        let media_hash = value
            .get("media_hash")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        Ok(Self {
            media_hash,
            duration_ms: value
                .get("duration_ms")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            interval_ms: value
                .get("interval_ms")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            format: value
                .get("format")
                .and_then(JsonValue::as_str)
                .unwrap_or("png")
                .to_owned(),
            width,
            height,
            complete,
            cancelled,
            planned_previews,
            entries,
        })
    }
}

/// Reads the index a preview set carries. Refuses invalid index names that
/// attempt to escape `directory`.
fn read_index(directory: &Path, index_name: &str) -> Option<Index> {
    let path = checked_index_path(directory, index_name).ok()?;
    let bytes = fs::read(path).ok()?;
    let value = parse_json_slice(&bytes).ok()?;
    Index::from_json(&value).ok()
}

/// The preview set a player shows for a source: the folder it lives in and
/// every preview it holds, in time order.
pub struct PreviewSet {
    /// The folder the set lives in.
    pub directory: PathBuf,
    /// The format the images are written in.
    pub format: Format,
    /// Nominal thumbnail width recorded in the index.
    pub width: u32,
    /// Nominal thumbnail height recorded in the index.
    pub height: u32,
    /// Every preview the set holds, in time order.
    pub entries: Vec<PreviewEntry>,
}

// ---------------------------------------------------------------------------
// Output integrity and live-source validation (R5 + R15)
// ---------------------------------------------------------------------------

/// Validates that the format recorded by `index` is decodable and that every
/// referenced preview image file exists inside `directory`, is a non-empty
/// regular file, starts with the expected format header, and **fully decodes**
/// through the product's image decoder into non-zero RGB pixels.
fn validate_preview_files(index: &Index, directory: &Path) -> R<()> {
    let format = Format::parse(&index.format).map_err(|_| {
        format!(
            "{OPERATION}: the preview set in {} carries unsupported format '{}'",
            directory.display(),
            index.format
        )
    })?;
    if !matches!(format, Format::Png | Format::Jpeg | Format::Webp) {
        return Err(format!(
            "{OPERATION}: the preview set in {} carries unsupported format '{}'",
            directory.display(),
            format.extension()
        ));
    }
    for entry in &index.entries {
        let clean = validate_plain_file_name("preview entry file", &entry.file)?;
        let path = directory.join(&clean);
        let mut file = fs::File::open(&path).map_err(|e| {
            format!(
                "{OPERATION}: preview image {} is missing or unreadable ({e}); run regenerate",
                path.display()
            )
        })?;
        let meta = file.metadata().map_err(|e| {
            format!(
                "{OPERATION}: cannot inspect preview image {} ({e}); run regenerate",
                path.display()
            )
        })?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(format!(
                "{OPERATION}: preview image {} is missing or empty; run regenerate",
                path.display()
            ));
        }
        let mut header = [0u8; 12];
        let required = match format {
            Format::Png => 8,
            Format::Jpeg => 3,
            Format::Webp => 12,
            _ => unreachable!(),
        };
        let mut filled = 0usize;
        while filled < required {
            match file.read(&mut header[filled..required]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(format!(
                        "{OPERATION}: preview image {} is unreadable ({e}); run regenerate",
                        path.display()
                    ));
                }
            }
        }
        drop(file);
        let valid_signature = match format {
            Format::Png => filled >= 8 && &header[..8] == b"\x89PNG\r\n\x1a\n",
            Format::Jpeg => filled >= 3 && header[..3] == [0xff, 0xd8, 0xff],
            Format::Webp => filled >= 12 && &header[..4] == b"RIFF" && &header[8..12] == b"WEBP",
            _ => false,
        };
        if !valid_signature {
            return Err(format!(
                "{OPERATION}: preview image {} is truncated or corrupt; run regenerate",
                path.display()
            ));
        }
        let frame = read_preview_frame(directory, entry, format).map_err(|e| {
            format!(
                "{OPERATION}: preview image {} is truncated or corrupt ({e}); run regenerate",
                path.display()
            )
        })?;
        if frame.width == 0 || frame.height == 0 {
            return Err(format!(
                "{OPERATION}: preview image {} decoded with zero dimensions; run regenerate",
                path.display()
            ));
        }
        let expected_rgb = (frame.width as usize)
            .checked_mul(frame.height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| {
                format!(
                    "{OPERATION}: preview image {} dimensions overflow; run regenerate",
                    path.display()
                )
            })?;
        if frame.rgb.len() < expected_rgb {
            return Err(format!(
                "{OPERATION}: preview image {} has truncated pixel data; run regenerate",
                path.display()
            ));
        }
    }
    Ok(())
}

/// Whether an index is complete both in its metadata and on disk (every
/// referenced preview file exists and decodes cleanly).
fn index_is_complete_on_disk(index: &Index, directory: &Path) -> bool {
    index.is_complete() && validate_preview_files(index, directory).is_ok()
}

/// Validates that a preview index matches the live source media (duration,
/// chapter structure, timestamp bounds, and exact SHA-256 media content hash)
/// so a cached preview set from one source can never be accepted for another.
fn validate_index_for_source(index: &Index, source: &Path, directory: &Path) -> R<()> {
    if !is_valid_sha256_hex(&index.media_hash) {
        return Err(format!(
            "{OPERATION}: the preview set in {} carries no valid media content hash; run regenerate",
            directory.display(),
        ));
    }
    let header = probe_precision_header(source).map_err(|e| {
        format!(
            "{OPERATION}: cannot inspect {}: {e}",
            source.display()
        )
    })?;
    if header.frame_count == 0 {
        return Err(format!(
            "{OPERATION}: {} carries no frames",
            source.display()
        ));
    }
    let live_duration_ms =
        frame_time_ms(&header, (header.frame_count - 1) as u64) + frame_duration_ms(&header);
    if index.duration_ms != live_duration_ms {
        return Err(format!(
            "{OPERATION}: the preview set in {} does not match {} (duration {} ms vs {} ms); run regenerate",
            directory.display(),
            source.display(),
            index.duration_ms,
            live_duration_ms,
        ));
    }
    for entry in &index.entries {
        if entry.timestamp_ms > live_duration_ms {
            return Err(format!(
                "{OPERATION}: the preview set in {} references timestamp {} ms past {} ms; run regenerate",
                directory.display(),
                entry.timestamp_ms,
                live_duration_ms,
            ));
        }
    }
    let live_chapters = read_chapters(source).unwrap_or_default();
    for entry in &index.entries {
        if entry.kind == PreviewKind::Chapter {
            let Some(chapter_idx) = entry.chapter else {
                return Err(format!(
                    "{OPERATION}: the preview set in {} carries a chapter entry without an index; run regenerate",
                    directory.display()
                ));
            };
            let Some(live_chapter) = live_chapters.get(chapter_idx) else {
                return Err(format!(
                    "{OPERATION}: the preview set in {} does not match the chapters of {}; run regenerate",
                    directory.display(),
                    source.display()
                ));
            };
            if live_chapter.start_ms != entry.timestamp_ms
                || entry.title.as_deref().unwrap_or("") != live_chapter.label
            {
                return Err(format!(
                    "{OPERATION}: the preview set in {} does not match the chapters of {}; run regenerate",
                    directory.display(),
                    source.display()
                ));
            }
        }
    }
    let live_hash = media_content_hash(source, None, None)?;
    if index.media_hash != live_hash {
        return Err(format!(
            "{OPERATION}: the preview set in {} does not match the media content of {}; run regenerate",
            directory.display(),
            source.display()
        ));
    }
    Ok(())
}

/// Whether an index is complete on disk and matches the live source media.
fn index_is_current(index: &Index, directory: &Path, source: &Path) -> bool {
    index_is_complete_on_disk(index, directory)
        && validate_index_for_source(index, source, directory).is_ok()
}

/// Validates that a preview index matches `source`, is complete, and every
/// referenced preview image exists and decodes cleanly on disk.
fn validate_usable_index(index: &Index, source: &Path, directory: &Path) -> R<()> {
    validate_index_for_source(index, source, directory)?;
    if !index.is_complete() {
        return Err(format!(
            "{OPERATION}: the preview set in {} is incomplete; run regenerate",
            directory.display(),
        ));
    }
    validate_preview_files(index, directory)
}

/// Finds the preview set a source has, when it has one matching the live
/// source with every referenced preview image present and decodable on disk.
pub fn preview_set(source: &Path, output_dir: &Path, index_name: &str) -> Option<PreviewSet> {
    if !output_dir.as_os_str().is_empty()
        && validate_output_dir(&output_dir.to_string_lossy()).is_err()
    {
        return None;
    }
    let directory = preview_directory(source, output_dir);
    let _index_file = checked_index_path(&directory, index_name).ok()?;
    let index = read_index(&directory, index_name)?;
    validate_usable_index(&index, source, &directory).ok()?;
    let format = Format::parse(&index.format).ok()?;
    Some(PreviewSet {
        directory,
        format,
        width: index.width,
        height: index.height,
        entries: index.entries,
    })
}

/// One decoded preview image paired with its live R16 host memory reservation.
///
/// `pixels` is declared before `lease` so the pixel buffer is always freed
/// before its reservation is returned to the shared ledger.
pub struct LeasedPreviewImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u32>,
    lease: HostMemoryLease,
}

impl LeasedPreviewImage {
    /// Construct a leased preview image from an owned packed pixel buffer,
    /// reserving its full allocated capacity (including any spare `Vec`
    /// capacity or padding) in the shared R16 ledger.
    #[allow(dead_code)]
    pub fn from_pixels(width: u32, height: u32, pixels: Vec<u32>) -> R<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| {
                format!("{OPERATION}: preview image dimensions overflow pixel count")
            })?;
        if pixels.len() != expected {
            return Err(format!(
                "{OPERATION}: preview pixel buffer length ({}) does not match {width}x{height}",
                pixels.len()
            ));
        }
        let capacity_bytes = u64::try_from(pixels.capacity())
            .ok()
            .and_then(|c| c.checked_mul(std::mem::size_of::<u32>() as u64))
            .ok_or_else(|| {
                format!("{OPERATION}: preview image capacity overflows byte accounting")
            })?;
        let lease =
            reserve_host_memory(capacity_bytes, 0).map_err(|e| format!("{OPERATION}: {e}"))?;
        Ok(Self {
            width,
            height,
            pixels,
            lease,
        })
    }

    /// Actual allocated packed pixel buffer capacity in bytes, including any
    /// spare `Vec` capacity or padding. Uses saturating arithmetic so overflow
    /// cannot undercount memory.
    pub fn retained_bytes(&self) -> usize {
        self.pixels
            .capacity()
            .saturating_mul(std::mem::size_of::<u32>())
    }

    /// Host bytes currently reserved in the shared R16 ledger for this image.
    pub fn leased_bytes(&self) -> usize {
        usize::try_from(self.lease.bytes()).unwrap_or(usize::MAX)
    }

    /// Allocated capacity bytes not covered by the live R16 lease (`0` when
    /// fully covered).
    #[allow(dead_code)]
    pub fn unreserved_bytes(&self) -> usize {
        self.retained_bytes().saturating_sub(self.leased_bytes())
    }
}

#[derive(Clone)]
struct CachedThumbnailSlot {
    image: Arc<LeasedPreviewImage>,
    last_used: u64,
}

/// Budgeted LRU cache of shared, R16-leased preview thumbnails.
///
/// Multiple cache keys (for example, overlapping chapter and interval entries
/// referencing the same thumbnail image or external renderers holding a shared
/// handle) may share one `Arc<LeasedPreviewImage>`. Memory accounting counts
/// actual allocated plane capacity with saturating arithmetic and deduplicates
/// shared `Arc` allocations by pointer identity so shared pictures are never
/// double-counted and leases release automatically when the last owner drops.
#[derive(Default)]
pub struct PreviewThumbnailCache {
    entries: BTreeMap<usize, CachedThumbnailSlot>,
    transient: Option<(usize, Arc<LeasedPreviewImage>)>,
    access_tick: u64,
}

#[allow(dead_code)]
impl PreviewThumbnailCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn next_tick(&mut self) -> u64 {
        self.access_tick = self.access_tick.wrapping_add(1);
        self.access_tick
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains_key(&self, index: usize) -> bool {
        self.entries.contains_key(&index)
    }

    pub fn has_transient(&self, index: usize) -> bool {
        self.transient
            .as_ref()
            .is_some_and(|(idx, _)| *idx == index)
    }

    pub fn get(&self, index: usize) -> Option<&LeasedPreviewImage> {
        self.entries.get(&index).map(|slot| slot.image.as_ref())
    }

    pub fn get_transient(&self, index: usize) -> Option<&LeasedPreviewImage> {
        self.transient
            .as_ref()
            .filter(|(idx, _)| *idx == index)
            .map(|(_, image)| image.as_ref())
    }

    pub fn touch(&mut self, index: usize) -> bool {
        if self.entries.contains_key(&index) {
            let tick = self.next_tick();
            if let Some(slot) = self.entries.get_mut(&index) {
                slot.last_used = tick;
            }
            true
        } else {
            false
        }
    }

    pub fn get_shared(&mut self, index: usize) -> Option<Arc<LeasedPreviewImage>> {
        if self.entries.contains_key(&index) {
            let tick = self.next_tick();
            if let Some(slot) = self.entries.get_mut(&index) {
                slot.last_used = tick;
                return Some(Arc::clone(&slot.image));
            }
        }
        self.transient
            .as_ref()
            .filter(|(idx, _)| *idx == index)
            .map(|(_, image)| Arc::clone(image))
    }

    /// Deduplicated allocated capacity bytes across cached LRU entries only.
    pub fn retained_bytes(&self) -> usize {
        let mut seen = HashSet::new();
        let mut total = 0usize;
        for slot in self.entries.values() {
            if seen.insert(Arc::as_ptr(&slot.image) as usize) {
                total = total.saturating_add(slot.image.retained_bytes());
            }
        }
        total
    }

    /// Deduplicated allocated capacity bytes across cached LRU entries excluding
    /// `exclude_index` (used when replacing an existing key).
    fn retained_bytes_excluding(&self, exclude_index: usize) -> usize {
        let mut seen = HashSet::new();
        let mut total = 0usize;
        for (&idx, slot) in &self.entries {
            if idx == exclude_index {
                continue;
            }
            if seen.insert(Arc::as_ptr(&slot.image) as usize) {
                total = total.saturating_add(slot.image.retained_bytes());
            }
        }
        total
    }

    /// Deduplicated allocated capacity bytes across cached LRU entries plus
    /// any transient image.
    pub fn total_retained_bytes(&self) -> usize {
        let mut seen = HashSet::new();
        let mut total = 0usize;
        for slot in self.entries.values() {
            if seen.insert(Arc::as_ptr(&slot.image) as usize) {
                total = total.saturating_add(slot.image.retained_bytes());
            }
        }
        if let Some((_, ref image)) = self.transient {
            if seen.insert(Arc::as_ptr(image) as usize) {
                total = total.saturating_add(image.retained_bytes());
            }
        }
        total
    }

    /// Deduplicated host bytes currently reserved in the shared R16 ledger
    /// across cached LRU entries and any transient image.
    pub fn leased_bytes(&self) -> usize {
        let mut seen = HashSet::new();
        let mut total = 0usize;
        for slot in self.entries.values() {
            if seen.insert(Arc::as_ptr(&slot.image) as usize) {
                total = total.saturating_add(slot.image.leased_bytes());
            }
        }
        if let Some((_, ref image)) = self.transient {
            if seen.insert(Arc::as_ptr(image) as usize) {
                total = total.saturating_add(image.leased_bytes());
            }
        }
        total
    }

    /// Distinct underlying shared images currently retained by this cache.
    pub fn unique_images(&self) -> usize {
        let mut seen = HashSet::new();
        for slot in self.entries.values() {
            seen.insert(Arc::as_ptr(&slot.image) as usize);
        }
        if let Some((_, ref image)) = self.transient {
            seen.insert(Arc::as_ptr(image) as usize);
        }
        seen.len()
    }

    /// Additional retained bytes inserting `image` at `index` would add to the
    /// LRU cache (`0` if another cached key already holds the same `Arc`).
    pub fn additional_bytes_for(&self, index: usize, image: &Arc<LeasedPreviewImage>) -> u64 {
        let ptr = Arc::as_ptr(image) as usize;
        if self
            .entries
            .iter()
            .any(|(&k, slot)| k != index && Arc::as_ptr(&slot.image) as usize == ptr)
        {
            0
        } else {
            image.retained_bytes() as u64
        }
    }

    /// Insert or replace a cached entry directly without budget eviction.
    pub fn insert(&mut self, index: usize, image: Arc<LeasedPreviewImage>) -> Option<Arc<LeasedPreviewImage>> {
        let tick = self.next_tick();
        self.entries
            .insert(index, CachedThumbnailSlot { image, last_used: tick })
            .map(|old| old.image)
    }

    /// Remove a cached entry by index.
    pub fn remove(&mut self, index: usize) -> Option<Arc<LeasedPreviewImage>> {
        self.entries.remove(&index).map(|old| old.image)
    }

    /// Clear all cached and transient thumbnails, dropping their `Arc` handles.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.transient = None;
    }

    pub fn clear_transient(&mut self) {
        self.transient = None;
    }

    /// Evicts the least-recently-used cached thumbnail slot. If another slot
    /// still shares the same `Arc`, its lease remains alive until the final
    /// owner drops.
    pub fn pop_lru(&mut self) -> Option<(usize, Arc<LeasedPreviewImage>)> {
        let victim = self
            .entries
            .iter()
            .min_by_key(|(idx, slot)| (slot.last_used, **idx))
            .map(|(idx, _)| *idx)?;
        let removed = self.entries.remove(&victim)?;
        Some((victim, removed.image))
    }

    /// Evicts least-recently-used cached thumbnails until `retained_bytes + incoming_bytes`
    /// fits within `max_bytes`.
    pub fn evict_to_fit(&mut self, max_bytes: Option<u64>, incoming_bytes: u64) {
        let Some(limit) = max_bytes else {
            return;
        };
        while !self.entries.is_empty()
            && (self.retained_bytes() as u64).saturating_add(incoming_bytes) > limit
        {
            if self.pop_lru().is_none() {
                break;
            }
        }
    }

    /// Trims cached and transient thumbnails to satisfy `limit` and `headroom`.
    pub fn enforce_budget(&mut self, limit: Option<u64>, headroom: u64, unbounded_headroom: bool) {
        self.evict_to_fit(limit, 0);
        if !unbounded_headroom && (self.total_retained_bytes() as u64) > headroom {
            self.transient = None;
        }
    }

    /// Insert `image` at `index` under `(limit, headroom)`, falling back to the
    /// single transient slot when `image` exceeds a small custom cache cap but
    /// still fits R16 headroom.
    pub fn insert_with_budget(
        &mut self,
        index: usize,
        image: Arc<LeasedPreviewImage>,
        limit: Option<u64>,
        headroom: u64,
        unbounded_headroom: bool,
    ) -> Option<&LeasedPreviewImage> {
        if let Some(cap) = limit {
            while !self.entries.is_empty() {
                let incoming = self.additional_bytes_for(index, &image);
                let projected =
                    (self.retained_bytes_excluding(index) as u64).saturating_add(incoming);
                if projected <= cap {
                    break;
                }
                if self.pop_lru().is_none() {
                    break;
                }
            }
        }
        let incoming = self.additional_bytes_for(index, &image);
        let projected = (self.retained_bytes_excluding(index) as u64).saturating_add(incoming);
        if limit.is_none_or(|cap| projected <= cap) {
            let tick = self.next_tick();
            self.entries
                .insert(index, CachedThumbnailSlot { image, last_used: tick });
            self.entries.get(&index).map(|slot| slot.image.as_ref())
        } else if unbounded_headroom || projected <= headroom {
            self.transient = Some((index, image));
            self.transient.as_ref().map(|(_, img)| img.as_ref())
        } else {
            None
        }
    }
}

/// Reads one preview image back as a packed, R16-leased picture the player can
/// draw without aborting on allocation failure or bypassing memory budgets.
pub fn read_preview_image_leased(
    directory: &Path,
    entry: &PreviewEntry,
    format: Format,
) -> R<LeasedPreviewImage> {
    let frame = read_preview_frame(directory, entry, format)?;
    let width = frame.width;
    let height = frame.height;
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!("{OPERATION}: preview image dimensions overflow pixel count"))?;
    let expected_rgb = pixel_count
        .checked_mul(3)
        .ok_or_else(|| format!("{OPERATION}: preview RGB buffer overflows"))?;
    if frame.rgb.len() < expected_rgb {
        return Err(format!(
            "{OPERATION}: cannot decode the preview image: truncated RGB samples"
        ));
    }
    let canvas_bytes = (pixel_count as u64)
        .checked_mul(std::mem::size_of::<u32>() as u64)
        .ok_or_else(|| format!("{OPERATION}: preview image size overflows byte accounting"))?;
    let mut lease = reserve_host_memory(canvas_bytes, frame.unreserved_resident_bytes() as u64)
        .map_err(|e| format!("{OPERATION}: {e}"))?;
    let mut canvas = Vec::new();
    canvas.try_reserve_exact(pixel_count).map_err(|e| {
        format!("{OPERATION}: cannot allocate preview image ({width}x{height}): {e}")
    })?;
    for sample in frame.rgb[..expected_rgb].chunks_exact(3) {
        canvas.push(pack(
            u32::from(sample[0]),
            u32::from(sample[1]),
            u32::from(sample[2]),
        ));
    }
    drop(frame);
    let actual_bytes = u64::try_from(canvas.capacity())
        .ok()
        .and_then(|c| c.checked_mul(std::mem::size_of::<u32>() as u64))
        .ok_or_else(|| {
            format!("{OPERATION}: preview image capacity overflows byte accounting")
        })?;
    if actual_bytes > lease.bytes() {
        lease
            .expand(actual_bytes - lease.bytes(), 0)
            .map_err(|e| format!("{OPERATION}: {e}"))?;
    }
    Ok(LeasedPreviewImage {
        width,
        height,
        pixels: canvas,
        lease,
    })
}

/// Reads one preview image back as a packed picture the player can draw.
#[allow(dead_code)]
pub fn read_preview_image(
    directory: &Path,
    entry: &PreviewEntry,
    format: Format,
) -> R<(u32, u32, Vec<u32>)> {
    let leased = read_preview_image_leased(directory, entry, format)?;
    Ok((leased.width, leased.height, leased.pixels))
}

/// Decodes one preview image file through the R16-leased `preview_media_io`
/// decoder after validating that `entry.file` stays strictly inside `directory`.
fn read_preview_frame(
    directory: &Path,
    entry: &PreviewEntry,
    format: Format,
) -> R<disc_library::preview_media_io::FrameData> {
    if !matches!(format, Format::Png | Format::Jpeg | Format::Webp) {
        return Err(format!(
            "{OPERATION}: the preview format {} has no decoder",
            format.extension()
        ));
    }
    let clean = validate_plain_file_name("preview entry file", &entry.file)?;
    let path = directory.join(clean);
    if !path.is_file() {
        return Err(format!(
            "{OPERATION}: cannot read {}: not a file",
            path.display()
        ));
    }
    disc_library::preview_media_io::read_source_frame(
        &path,
        &disc_library::preview_media_io::FrameSelector::default(),
        0,
    )
    .map_err(|e| format!("{OPERATION}: cannot decode the preview image: {e}"))
}

/// Reads one preview image back as a picture the sheet composer uses.
fn read_preview_picture(directory: &Path, entry: &PreviewEntry, format: Format) -> R<Picture> {
    let frame = read_preview_frame(directory, entry, format)?;
    picture_from_rgb24(
        frame.width as usize,
        frame.height as usize,
        &frame.rgb,
        frame.unreserved_resident_bytes() as u64,
    )
}

/// Widens one eight bit sample into the sixteen bit value the product's own
/// rounding reads back as the same eight bit sample.
fn widen(sample: u8) -> u16 {
    (u32::from(sample) * 257).saturating_sub(128) as u16
}

/// Builds a picture from eight bit samples, keeping every sample exact and
/// accounting for host memory with fallible allocation.
fn picture_from_rgb24(
    width: usize,
    height: usize,
    rgb: &[u8],
    unreserved_resident: u64,
) -> R<Picture> {
    let pixel_count = width
        .checked_mul(height)
        .ok_or_else(|| format!("{OPERATION}: preview image dimensions overflow"))?;
    let expected_rgb = pixel_count
        .checked_mul(3)
        .ok_or_else(|| format!("{OPERATION}: preview RGB buffer overflows"))?;
    if rgb.len() < expected_rgb {
        return Err(format!(
            "{OPERATION}: cannot decode the preview image: truncated RGB samples"
        ));
    }
    let colour_bytes = (pixel_count as u64)
        .checked_mul(std::mem::size_of::<Colour>() as u64)
        .ok_or_else(|| format!("{OPERATION}: preview picture size overflows"))?;
    let mut _lease = reserve_host_memory(colour_bytes, unreserved_resident)
        .map_err(|e| format!("{OPERATION}: {e}"))?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(pixel_count).map_err(|e| {
        format!("{OPERATION}: cannot allocate preview picture ({width}x{height}): {e}")
    })?;
    for sample in rgb[..expected_rgb].chunks_exact(3) {
        pixels.push(Colour::new(
            widen(sample[0]),
            widen(sample[1]),
            widen(sample[2]),
        ));
    }
    let actual_colour_bytes = u64::try_from(pixels.capacity())
        .ok()
        .and_then(|c| c.checked_mul(std::mem::size_of::<Colour>() as u64))
        .ok_or_else(|| format!("{OPERATION}: preview picture capacity overflows"))?;
    if actual_colour_bytes > _lease.bytes() {
        _lease
            .expand(actual_colour_bytes - _lease.bytes(), unreserved_resident)
            .map_err(|e| format!("{OPERATION}: {e}"))?;
    }
    let width_u32 = u32::try_from(width)
        .map_err(|_| format!("{OPERATION}: preview image width exceeds u32::MAX"))?;
    let height_u32 = u32::try_from(height)
        .map_err(|_| format!("{OPERATION}: preview image height exceeds u32::MAX"))?;
    Picture::with_alpha(width_u32, height_u32, pixels, None)
        .map_err(|e| format!("{OPERATION}: cannot decode the preview image: {e}"))
}

// ---------------------------------------------------------------------------
// Atomic staging and transactional swap
// ---------------------------------------------------------------------------

/// Writes one file atomically through a staging sibling so partial bytes are
/// never exposed at the destination path.
fn publish(path: &Path, bytes: &[u8]) -> R<()> {
    for _ in 0..MAX_STAGING_ATTEMPTS {
        let nonce = next_staging_nonce();
        let staging = path.with_file_name(format!(".preview-{nonce:016x}.tmp"));
        match fs::File::create_new(&staging) {
            Ok(mut file) => {
                let write_result = file.write_all(bytes);
                drop(file);
                let result = write_result.and_then(|()| fs::rename(&staging, path));
                if let Err(error) = result {
                    let _ = fs::remove_file(&staging);
                    return Err(format!("cannot write {}: {error}", path.display()));
                }
                return Ok(());
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "cannot create staging file {}: {e}",
                    staging.display()
                ));
            }
        }
    }
    Err(format!(
        "cannot allocate unique staging file beside {}",
        path.display()
    ))
}

fn create_unique_dir(directory: &Path, prefix: &str) -> R<PathBuf> {
    for _ in 0..MAX_STAGING_ATTEMPTS {
        let nonce = next_staging_nonce();
        let candidate = directory.join(format!("{prefix}{nonce:016x}"));
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "{OPERATION}: cannot create staging directory {}: {e}",
                    candidate.display()
                ));
            }
        }
    }
    Err(format!(
        "{OPERATION}: cannot allocate unique directory in {}",
        directory.display()
    ))
}

fn create_staging_dir(directory: &Path) -> R<PathBuf> {
    create_unique_dir(directory, ".preview-staging-")
}

/// Restores any backed-up prior images after a failed swap, removing any newly
/// installed files first so the directory never holds a mixed set.
fn rollback_swap(directory: &Path, backup: &Path, installed: &[String], backed_up: &[String]) {
    for name in installed {
        let _ = fs::remove_file(directory.join(name));
    }
    for name in backed_up {
        let _ = fs::rename(backup.join(name), directory.join(name));
    }
    let _ = fs::remove_dir_all(backup);
}

/// Replaces the preview image set and index transactionally from `staging`.
fn swap_staged_set(
    directory: &Path,
    staging: &Path,
    existing_files: &[String],
    new_files: &[String],
    index_file: &Path,
    index_bytes: &[u8],
) -> R<()> {
    let backup = create_unique_dir(directory, ".preview-backup-")?;

    let mut old_files = BTreeSet::new();
    if let Ok(read) = fs::read_dir(directory) {
        for entry in read.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if is_preview_image_name(&name) && entry.path().is_file() {
                old_files.insert(name);
            }
        }
    }
    for name in existing_files.iter().chain(new_files.iter()) {
        if is_plain_file_name(name) && directory.join(name).is_file() {
            old_files.insert(name.clone());
        }
    }

    let mut backed_up = Vec::with_capacity(old_files.len());
    for name in &old_files {
        if let Err(error) = fs::rename(directory.join(name), backup.join(name)) {
            rollback_swap(directory, &backup, &[], &backed_up);
            return Err(format!(
                "{OPERATION}: cannot preserve previous preview {}: {error}",
                directory.join(name).display()
            ));
        }
        backed_up.push(name.clone());
    }

    let mut installed = Vec::with_capacity(new_files.len());
    for name in new_files {
        if !is_plain_file_name(name) {
            rollback_swap(directory, &backup, &installed, &backed_up);
            return Err(format!("{OPERATION}: invalid preview file name '{name}'"));
        }
        if let Err(error) = fs::rename(staging.join(name), directory.join(name)) {
            rollback_swap(directory, &backup, &installed, &backed_up);
            return Err(format!(
                "{OPERATION}: cannot publish preview {}: {error}",
                directory.join(name).display()
            ));
        }
        installed.push(name.clone());
    }

    if let Err(error) = publish(index_file, index_bytes) {
        rollback_swap(directory, &backup, &installed, &backed_up);
        return Err(error);
    }

    let _ = fs::remove_dir_all(&backup);
    let _ = fs::remove_dir_all(staging);
    Ok(())
}

// ---------------------------------------------------------------------------
// Frame planning and R16 working-set memory accounting
// ---------------------------------------------------------------------------

/// The frames the requested range holds, as an inclusive first and last index
/// plus the resolved end time.
fn resolve_range(options: &Options, header: &PrecisionHeader) -> R<(usize, usize, u64, u64)> {
    let last_frame = header.frame_count - 1;
    let duration_ms = frame_time_ms(header, last_frame as u64) + frame_duration_ms(header);
    if options.start_ms > 0 && options.start_ms >= duration_ms {
        return Err(format!(
            "{OPERATION}: the start_ms {} lies beyond the end of the source ({duration_ms} ms)",
            options.start_ms
        ));
    }
    let end_ms = if options.end_ms == 0 {
        duration_ms
    } else {
        options.end_ms
    };
    if end_ms < options.start_ms {
        return Err(format!(
            "{OPERATION}: the end_ms {end_ms} lies before the start_ms {}",
            options.start_ms
        ));
    }
    let first = frame_at_time(header, options.start_ms).min(last_frame);
    let last = frame_at_time(header, end_ms.min(duration_ms)).min(last_frame);
    if first > last {
        return Err(format!(
            "{OPERATION}: the range {}..{end_ms} ms holds no frames",
            options.start_ms
        ));
    }
    Ok((first, last, options.start_ms, end_ms))
}

/// Reserves R16 host memory for the frame list, job list, and output entry
/// metadata vectors BEFORE materializing them.
fn reserve_plan_memory(
    options: &Options,
    chapters: &[Chapter],
    first: usize,
    last: usize,
    start_ms: u64,
    end_ms: u64,
) -> R<(HostMemoryLease, usize)> {
    let frame_span = (last - first + 1) as u64;
    let step = options.interval_ms.max(1);
    let max_intervals = end_ms
        .saturating_sub(start_ms)
        .checked_div(step)
        .unwrap_or(0)
        .saturating_add(1)
        .min(frame_span);
    let max_chapters = if options.chapter_thumbnails {
        chapters.len() as u64
    } else {
        0
    };
    let max_previews_u64 = max_intervals
        .saturating_add(max_chapters)
        .min(frame_span)
        .max(1);
    let max_previews = usize::try_from(max_previews_u64)
        .map_err(|_| format!("{OPERATION}: planned preview count exceeds addressable memory"))?;

    // Exact per-preview metadata footprint across frames, jobs, worker entries,
    // and index entries using `std::mem::size_of` plus filename/title storage.
    let per_item = (std::mem::size_of::<(u64, u64, Option<usize>)>() as u64)
        .saturating_add(std::mem::size_of::<PreviewJob>() as u64)
        .saturating_add((std::mem::size_of::<PreviewEntry>() as u64).saturating_mul(2))
        // Max filename length: "preview_" (8) + 20 u64 digits + ".webp" (5) = 33 bytes,
        // kept in PreviewEntry + new_files list.
        .saturating_add(66);
    let chapter_title_bytes: u64 = chapters
        .iter()
        .map(|c| c.label.len() as u64)
        .fold(0u64, u64::saturating_add)
        .saturating_mul(3);
    let total_bytes = max_previews_u64
        .checked_mul(per_item)
        .and_then(|v| v.checked_add(chapter_title_bytes))
        .ok_or_else(|| format!("{OPERATION}: preview plan memory size overflows"))?
        .max(1);
    let lease = reserve_host_memory(total_bytes, 0).map_err(|e| format!("{OPERATION}: {e}"))?;
    Ok((lease, max_previews))
}

/// The frames the interval sampler picks: the first frame at or after each
/// sample time across the range.
fn interval_frames(
    header: &PrecisionHeader,
    first: usize,
    last: usize,
    start_ms: u64,
    end_ms: u64,
    step_ms: u64,
) -> R<Vec<u64>> {
    debug_assert!(step_ms >= 1);
    let step = step_ms.max(1);
    let mut next_sample = start_ms;
    let mut picked = Vec::new();
    for index in first..=last {
        let time = frame_time_ms(header, index as u64);
        if time >= next_sample {
            picked
                .try_reserve(1)
                .map_err(|e| format!("{OPERATION}: cannot allocate interval frame list: {e}"))?;
            picked.push(index as u64);
            match time.checked_add(step) {
                Some(next) if next <= end_ms => next_sample = next,
                _ => break,
            }
        }
    }
    Ok(picked)
}

/// The frames the previews stand on: one for every chapter start inside the
/// range and one for every interval, merged and ordered by time.
fn preview_frames(
    options: &Options,
    header: &PrecisionHeader,
    chapters: &[Chapter],
    first: usize,
    last: usize,
    start_ms: u64,
    end_ms: u64,
    expected_cap: usize,
) -> R<Vec<(u64, u64, Option<usize>)>> {
    let mut frames: Vec<(u64, u64, Option<usize>)> = Vec::new();
    frames
        .try_reserve(expected_cap)
        .map_err(|e| format!("{OPERATION}: cannot allocate preview frame plan: {e}"))?;
    if options.chapter_thumbnails {
        for (position, chapter) in chapters.iter().enumerate() {
            let index = frame_at_time(header, chapter.start_ms);
            if first <= index && index <= last && chapter.start_ms >= start_ms {
                frames
                    .try_reserve(1)
                    .map_err(|e| format!("{OPERATION}: cannot allocate chapter frame plan: {e}"))?;
                frames.push((index as u64, chapter.start_ms, Some(position)));
            }
        }
    }
    for frame in interval_frames(header, first, last, start_ms, end_ms, options.interval_ms)? {
        let time = frame_time_ms(header, frame);
        frames
            .try_reserve(1)
            .map_err(|e| format!("{OPERATION}: cannot allocate interval frame plan: {e}"))?;
        frames.push((frame, time, None));
    }
    frames.sort_by_key(|(frame, time, _)| (*time, *frame));
    frames.dedup_by_key(|(frame, _, _)| *frame);
    Ok(frames)
}

/// The name one preview image carries.
fn preview_file(timestamp_ms: u64, chapter: Option<usize>, extension: &str) -> String {
    match chapter {
        Some(position) => format!("chapter_{position:03}.{extension}"),
        None => format!("preview_{timestamp_ms:012}.{extension}"),
    }
}

/// One frame a preview image stands on, with the chapter it marks.
#[derive(Clone)]
struct PreviewJob {
    frame: u64,
    timestamp_ms: u64,
    chapter: Option<usize>,
    title: Option<String>,
}

/// What one worker writes: the previews it produced and the bytes they hold.
struct ChunkOut {
    entries: Vec<PreviewEntry>,
    bytes: u64,
    peak_picture_plane_bytes: u64,
    cancelled: bool,
    error: Option<String>,
}

/// Exact format encoder working + output multiplier in bytes per pixel.
fn encode_multiplier_bytes_per_px(format: Format) -> u64 {
    match format {
        // PNG: 3 B/px RGB scanlines + 3 B/px stored deflate + 1 B/px framing = 7
        Format::Png => 7,
        // JPEG: 4 B/px BGRA + 1 B/px output = 5
        Format::Jpeg => 5,
        // WebP: 3 B/px RGB + 4 B/px ARGB + 1 B/px VP8L output = 8
        Format::Webp => 8,
        // BMP/QOI: 3 B/px RGB + 3 B/px output = 6
        Format::Bmp | Format::Qoi => 6,
    }
}

/// Exact per-frame container timing/mapping table bytes allocated by
/// `PrecisionVideoReader::open` (`Mp4Track` sample tables + `timed` sort vec +
/// `display_to_decode` + `decode_to_display`), computed strictly from
/// `std::mem::size_of` with zero arbitrary constants.
fn streaming_reader_index_bytes(frame_count: usize) -> R<u64> {
    let per_frame = (std::mem::size_of::<u32>() * 3
        + std::mem::size_of::<u64>()
        + std::mem::size_of::<i64>()
        + std::mem::size_of::<(i128, usize)>()
        + std::mem::size_of::<usize>() * 2) as u64;
    let fixed_structs = (std::mem::size_of::<PrecisionVideoReader>()
        + std::mem::size_of::<Mp4Track>()) as u64;
    (frame_count as u64)
        .checked_mul(per_frame)
        .and_then(|v| v.checked_add(fixed_structs))
        .ok_or_else(|| format!("{OPERATION}: streaming reader index size overflows"))
}

/// Exact host memory working set for a non-streaming legacy clip loaded once
/// into memory by `PrecisionVideoReader::open`.
fn legacy_reader_peak_bytes(header: &PrecisionHeader, source_len: u64) -> R<u64> {
    let pixels = (header.width.max(1) as u128) * (header.height.max(1) as u128);
    let count = header.frame_count as u128;
    let frame = pixels * 8 + std::mem::size_of::<PrecisionFrame>() as u128;
    let total = 4 * frame
        + 2 * u128::from(source_len)
        + 2 * u128::from(header.estimated_audio_bytes)
        + count * (frame + pixels * 3 + std::mem::size_of::<(i128, usize)>() as u128);
    u64::try_from(total)
        .map_err(|_| format!("{OPERATION}: non-streaming source working set overflows"))
}

/// Conservative upper bound on host bytes retained by `count` decoded
/// `(usize, PrecisionFrame)` items held in `loaded`.
fn loaded_frames_upper_bound_bytes(header: &PrecisionHeader, count: usize) -> R<u64> {
    let pixels = (header.width.max(1) as u64)
        .checked_mul(header.height.max(1) as u64)
        .ok_or_else(|| format!("{OPERATION}: decoded frame pixel count overflows"))?;
    let per_frame = pixels
        .checked_mul(8)
        .and_then(|v| v.checked_add(std::mem::size_of::<(usize, PrecisionFrame)>() as u64))
        .ok_or_else(|| format!("{OPERATION}: decoded frame byte size overflows"))?;
    (count as u64)
        .checked_mul(per_frame)
        .ok_or_else(|| format!("{OPERATION}: retained decoded frame working set overflows"))
}

/// Exact allocated heap capacity bytes owned by one decoded `PrecisionFrame`,
/// including every plane's padding and unused allocated capacity.
pub(crate) fn precision_frame_heap_bytes(frame: &PrecisionFrame) -> R<u64> {
    frame
        .checked_plane_capacity_bytes()
        .ok_or_else(|| format!("{OPERATION}: decoded frame plane capacity overflows"))
}

/// Exact retained host bytes held by the `loaded` decoded frame vector,
/// counting the full allocated capacity of the vector and every picture plane.
pub(crate) fn loaded_frames_retained_bytes(
    loaded: &[(usize, PrecisionFrame)],
    capacity: usize,
) -> R<u64> {
    let vec_bytes = u64::try_from(capacity)
        .ok()
        .and_then(|c| c.checked_mul(std::mem::size_of::<(usize, PrecisionFrame)>() as u64))
        .ok_or_else(|| format!("{OPERATION}: loaded frame vector size overflows"))?;
    let mut total = vec_bytes;
    for (_, frame) in loaded {
        total = total
            .checked_add(precision_frame_heap_bytes(frame)?)
            .ok_or_else(|| format!("{OPERATION}: loaded frame heap bytes overflow"))?;
    }
    Ok(total)
}

/// Exact peak host memory one preview worker holds for R16 budget reservation,
/// derived solely from `std::mem::size_of`, source dimensions, frame count,
/// fitted thumbnail dimensions, and output format — with zero unreferenced
/// constant allowances.
fn worker_slot_bytes(
    header: &PrecisionHeader,
    cell_w: usize,
    cell_h: usize,
    fit: Fit,
    format: Format,
    allow_simd: bool,
    streaming_reader_per_worker: bool,
) -> R<u64> {
    let src_w = header.width.max(1) as u64;
    let src_h = header.height.max(1) as u64;
    let src_pixels = src_w
        .checked_mul(src_h)
        .ok_or_else(|| format!("{OPERATION}: source frame pixel count overflows"))?;
    let precision_frame = src_pixels
        .checked_mul(8)
        .and_then(|v| v.checked_add(std::mem::size_of::<PrecisionFrame>() as u64))
        .ok_or_else(|| format!("{OPERATION}: source frame byte size overflows"))?;

    // Per-worker reader/frame state: for streaming inputs, each worker opens
    // its own streaming `PrecisionVideoReader(source, 2)` (index vectors + 2
    // cached frames + 3 decoder working frames). For non-streaming inputs,
    // frames remain leased in `loaded` outside the pool and each worker clones
    // one `PrecisionFrame` at a time while rendering its current job.
    let reader_bytes = if streaming_reader_per_worker {
        let index_bytes = streaming_reader_index_bytes(header.frame_count)?;
        precision_frame
            .checked_mul(5)
            .and_then(|v| v.checked_add(index_bytes))
            .ok_or_else(|| format!("{OPERATION}: worker reader working set overflows"))?
    } else {
        precision_frame
    };

    let picture_bytes = src_pixels
        .checked_mul(std::mem::size_of::<Colour>() as u64)
        .ok_or_else(|| format!("{OPERATION}: decoded picture size overflows"))?;

    let (fit_w, fit_h) = fitted_resample_dims(
        header.width.max(1),
        header.height.max(1),
        cell_w,
        cell_h,
        fit,
    );
    let fit_pixels = (fit_w as u64)
        .checked_mul(fit_h as u64)
        .ok_or_else(|| format!("{OPERATION}: fitted thumbnail pixel count overflows"))?;
    let cell_pixels = (cell_w as u64)
        .checked_mul(cell_h as u64)
        .ok_or_else(|| format!("{OPERATION}: thumbnail cell pixel count overflows"))?;

    // Separable SIMD resample scratch: horizontal intermediate (`src_h * fit_w * 4 * f32`)
    // plus source and destination `f32` row buffers.
    let resample_scratch = if allow_simd {
        let f32_rgba = (std::mem::size_of::<f32>() * 4) as u64;
        src_h
            .checked_mul(fit_w as u64)
            .and_then(|v| v.checked_add(src_w))
            .and_then(|v| v.checked_add(fit_w as u64))
            .and_then(|v| v.checked_mul(f32_rgba))
            .ok_or_else(|| format!("{OPERATION}: SIMD resample buffer size overflows"))?
    } else {
        0
    };

    let fit_canvas_bytes = fit_pixels
        .checked_mul(std::mem::size_of::<u32>() as u64)
        .ok_or_else(|| format!("{OPERATION}: fitted canvas size overflows"))?;
    let cell_canvas_bytes = cell_pixels
        .checked_mul(std::mem::size_of::<u32>() as u64)
        .ok_or_else(|| format!("{OPERATION}: cell canvas size overflows"))?;
    let encode_bytes = cell_pixels
        .checked_mul(encode_multiplier_bytes_per_px(format))
        .ok_or_else(|| format!("{OPERATION}: encoder buffer size overflows"))?;

    reader_bytes
        .checked_add(picture_bytes)
        .and_then(|v| v.checked_add(resample_scratch))
        .and_then(|v| v.checked_add(fit_canvas_bytes))
        .and_then(|v| v.checked_add(cell_canvas_bytes))
        .and_then(|v| v.checked_add(encode_bytes))
        .map(|v| v.max(1))
        .ok_or_else(|| format!("{OPERATION}: worker memory requirement overflows"))
}

/// The worker budget one run resolves against: the caller's worker count and
/// the active host memory budget together decide how many run at once.
struct WorkerPlan {
    _lease: HostMemoryLease,
    workers: usize,
    scheduled_workers: usize,
}

fn plan_workers(
    topology: &compute::ComputeTopology,
    requested_workers: u32,
    jobs: usize,
    slot: u64,
) -> R<WorkerPlan> {
    let jobs = jobs.max(1);
    let slot = slot.max(1);
    let desired = topology
        .resolve_workers(requested_workers as usize, jobs)
        .max(1);
    let preferred = slot.saturating_mul(desired as u64);
    let (lease, granted) =
        reserve_host_chunk(preferred, slot, slot, 0).map_err(|e| format!("{OPERATION}: {e}"))?;
    let workers = ((granted / slot) as usize).clamp(1, desired).min(jobs);
    let scheduled_workers = if requested_workers == 0 && workers == desired {
        0
    } else {
        workers
    };
    Ok(WorkerPlan {
        _lease: lease,
        workers,
        scheduled_workers,
    })
}

// ---------------------------------------------------------------------------
// Control files (provenance-free) and filename checks
// ---------------------------------------------------------------------------

/// Whether a generation has been asked to stop.
fn cancel_requested(directory: &Path, cancel: Option<&AtomicBool>) -> bool {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return true;
    }
    cancel_path(directory).is_file()
}

/// Writes the file a running generation announces itself with (no source path
/// or wall-clock timestamp).
fn write_state(directory: &Path) -> R<()> {
    let document = JsonValue::object(vec![
        ("operation", JsonValue::String(OPERATION.to_owned())),
        ("state", JsonValue::String("running".to_owned())),
        ("pid", JsonValue::UInt(u64::from(std::process::id()))),
    ]);
    let body = document.to_json_pretty();
    publish(&state_path(directory), body.as_bytes())
}

/// Reads the file a running generation announces itself with.
fn read_state(directory: &Path) -> Option<JsonValue> {
    let bytes = fs::read(state_path(directory)).ok()?;
    parse_json_slice(&bytes).ok()
}

/// Removes the file a running generation announces itself with.
fn clear_state(directory: &Path) {
    let _ = fs::remove_file(state_path(directory));
}

/// Whether `name` is a single plain filename with no directory traversal.
fn is_plain_file_name(name: &str) -> bool {
    let mut components = Path::new(name).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

/// Whether `name` matches a generated preview image file name
/// (`chapter_<digits>.<ext>` or `preview_<digits>.<ext>`).
fn is_preview_image_name(name: &str) -> bool {
    let Some((stem, ext)) = name.rsplit_once('.') else {
        return false;
    };
    if !matches!(ext, "png" | "jpg" | "jpeg" | "webp") {
        return false;
    }
    let digits = stem
        .strip_prefix("chapter_")
        .or_else(|| stem.strip_prefix("preview_"));
    digits.is_some_and(|text| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()))
}

// ---------------------------------------------------------------------------
// Parallel preview rendering
// ---------------------------------------------------------------------------

/// The picture settings one worker renders a preview with.
#[derive(Clone, Copy)]
struct RenderSettings {
    format: Format,
    cell_w: usize,
    cell_h: usize,
    fit: Fit,
    filter: ScaleFilter,
    background: u32,
    label_timestamp: bool,
    label_chapter: bool,
    label_px: u32,
    label_color: u32,
    allow_simd: bool,
}

fn render_and_publish_job(
    job: &PreviewJob,
    frame: PrecisionFrame,
    write_dir: &Path,
    settings: RenderSettings,
    extension: &str,
) -> R<(PreviewEntry, u64, u64)> {
    let RenderSettings {
        format,
        cell_w,
        cell_h,
        fit,
        filter,
        background,
        label_timestamp,
        label_chapter,
        label_px,
        label_color,
        allow_simd,
    } = settings;
    let frame_plane_bytes = precision_frame_heap_bytes(&frame)?;
    let picture = precision_picture(frame);
    let picture_plane_bytes = picture.plane_capacity_bytes();
    let mut cell = fit_picture_accelerated(
        &picture,
        cell_w,
        cell_h,
        fit,
        filter,
        background,
        allow_simd,
    )
    .map_err(|e| format!("{OPERATION}: frame {}: {e}", job.frame))?;
    let cell_plane_bytes = u64::try_from(cell.capacity())
        .unwrap_or(u64::MAX)
        .saturating_mul(std::mem::size_of::<u32>() as u64);
    let peak_plane_bytes = frame_plane_bytes
        .max(picture_plane_bytes)
        .max(cell_plane_bytes);
    let label_px_i32 = i32::try_from(label_px).unwrap_or(i32::MAX);
    let label_w = i32::try_from(cell_w.saturating_sub(8)).unwrap_or(i32::MAX);
    let label_h = label_px_i32.saturating_add(8);
    if label_timestamp {
        let text = format_timestamp(job.timestamp_ms);
        let cell_h_i32 = i32::try_from(cell_h).unwrap_or(i32::MAX);
        let y = cell_h_i32.saturating_sub(label_h).max(0);
        draw_label(
            &mut cell,
            cell_w,
            cell_h,
            4,
            y,
            label_w,
            label_h,
            &text,
            label_px_i32,
            label_color,
        );
    }
    if label_chapter {
        if let Some(title) = job.title.as_deref() {
            if !title.trim().is_empty() {
                draw_label(
                    &mut cell,
                    cell_w,
                    cell_h,
                    4,
                    4,
                    label_w,
                    label_h,
                    title,
                    label_px_i32,
                    label_color,
                );
            }
        }
    }
    let encoded = encode_canvas(format, cell_w, cell_h, &cell)
        .map_err(|e| format!("{OPERATION}: frame {}: {e}", job.frame))?;
    let file = preview_file(job.timestamp_ms, job.chapter, extension);
    publish(&write_dir.join(&file), &encoded)
        .map_err(|e| format!("{OPERATION}: frame {}: {e}", job.frame))?;
    let written = encoded.len() as u64;
    Ok((
        PreviewEntry {
            timestamp_ms: job.timestamp_ms,
            kind: if job.chapter.is_some() {
                PreviewKind::Chapter
            } else {
                PreviewKind::Interval
            },
            chapter: job.chapter,
            title: job.title.clone(),
            file,
        },
        written,
        peak_plane_bytes,
    ))
}

/// Renders one worker's slice of preview images using a dedicated streaming
/// reader.
fn build_streaming_chunk(
    chunk: &[PreviewJob],
    source: &Path,
    write_dir: &Path,
    cancel_dir: &Path,
    cancel: Option<&AtomicBool>,
    settings: RenderSettings,
    extension: &str,
) -> R<ChunkOut> {
    let mut reader =
        PrecisionVideoReader::open(source, 2).map_err(|e| format!("{OPERATION}: reader: {e}"))?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(chunk.len())
        .map_err(|e| format!("{OPERATION}: cannot allocate worker entry list: {e}"))?;
    let mut bytes = 0u64;
    let mut peak_picture_plane_bytes = 0u64;
    let mut cancelled = false;
    for job in chunk {
        if cancel_requested(cancel_dir, cancel) {
            cancelled = true;
            break;
        }
        let frame = reader
            .load_frame(job.frame as usize)
            .map_err(|e| format!("{OPERATION}: frame {}: {e}", job.frame))?;
        let reader_cache_bytes = reader.cache_resident_bytes();
        let (entry, written, job_peak_bytes) =
            render_and_publish_job(job, frame, write_dir, settings, extension)?;
        bytes = bytes.saturating_add(written);
        peak_picture_plane_bytes = peak_picture_plane_bytes
            .max(job_peak_bytes)
            .max(reader_cache_bytes);
        entries.push(entry);
    }
    Ok(ChunkOut {
        entries,
        bytes,
        peak_picture_plane_bytes,
        cancelled,
        error: None,
    })
}

/// Renders one worker's slice from pre-loaded legacy (non-streaming) frames.
fn build_preloaded_chunk(
    chunk: &[(usize, PrecisionFrame)],
    jobs: &[PreviewJob],
    write_dir: &Path,
    cancel_dir: &Path,
    cancel: Option<&AtomicBool>,
    settings: RenderSettings,
    extension: &str,
) -> R<ChunkOut> {
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(chunk.len())
        .map_err(|e| format!("{OPERATION}: cannot allocate worker entry list: {e}"))?;
    let mut bytes = 0u64;
    let mut peak_picture_plane_bytes = 0u64;
    let mut cancelled = false;
    for (job_idx, frame) in chunk {
        if cancel_requested(cancel_dir, cancel) {
            cancelled = true;
            break;
        }
        let job = &jobs[*job_idx];
        let (entry, written, job_peak_bytes) =
            render_and_publish_job(job, frame.clone(), write_dir, settings, extension)?;
        bytes = bytes.saturating_add(written);
        peak_picture_plane_bytes = peak_picture_plane_bytes.max(job_peak_bytes);
        entries.push(entry);
    }
    Ok(ChunkOut {
        entries,
        bytes,
        peak_picture_plane_bytes,
        cancelled,
        error: None,
    })
}

/// Splits `total` items into contiguous `(start, end)` index ranges without
/// cloning job payloads.
fn split_job_ranges(total: usize, workers: usize) -> Vec<(usize, usize)> {
    if total == 0 {
        return Vec::new();
    }
    let workers = workers.max(1).min(total);
    let mut ranges = Vec::with_capacity(workers);
    let mut start = 0usize;
    let mut left = workers;
    while left > 0 {
        let count = (total - start).div_ceil(left);
        let end = start + count;
        ranges.push((start, end));
        start = end;
        left -= 1;
    }
    ranges
}

struct BuildOutput {
    entries: Vec<PreviewEntry>,
    bytes: u64,
    peak_picture_plane_bytes: u64,
    cancelled: bool,
    threads: usize,
    accelerators_enabled: bool,
    compute_device: String,
    compute_engine: String,
    fallback_used: bool,
    fallback_reason: Option<String>,
}

struct PreparedWork {
    topology: compute::ComputeTopology,
    vector_backend: &'static str,
    allow_simd: bool,
    worker_plan: WorkerPlan,
}

struct PreparedLegacyWork {
    topology: compute::ComputeTopology,
    vector_backend: &'static str,
    allow_simd: bool,
    slot: u64,
    legacy_lease: HostMemoryLease,
}

enum PreparedBuild {
    Streaming(PreparedWork),
    Legacy(PreparedLegacyWork),
}

fn prepare_streaming_work(
    options: &Options,
    header: &PrecisionHeader,
    job_count: usize,
    cell_w: usize,
    cell_h: usize,
) -> R<PreparedWork> {
    let accelerators_enabled = accelerators_enabled_by_policy();
    let topology = active_topology(accelerators_enabled);
    let vector_backend = active_vector_backend(topology.accelerators_enabled);
    let allow_simd = topology.accelerators_enabled && vector_backend != "cpu_scalar";
    let slot = worker_slot_bytes(
        header,
        cell_w,
        cell_h,
        options.fit,
        options.format,
        allow_simd,
        true,
    )?;
    let worker_plan = plan_workers(&topology, options.workers, job_count, slot)?;
    Ok(PreparedWork {
        topology,
        vector_backend,
        allow_simd,
        worker_plan,
    })
}

fn prepare_legacy_work(
    options: &Options,
    header: &PrecisionHeader,
    job_count: usize,
    cell_w: usize,
    cell_h: usize,
) -> R<PreparedLegacyWork> {
    let accelerators_enabled = accelerators_enabled_by_policy();
    let topology = active_topology(accelerators_enabled);
    let vector_backend = active_vector_backend(topology.accelerators_enabled);
    let allow_simd = topology.accelerators_enabled && vector_backend != "cpu_scalar";
    let source_len = fs::metadata(&options.source)
        .map_err(|e| format!("{OPERATION}: cannot read {}: {e}", options.source.display()))?
        .len();
    let retained_upper = loaded_frames_upper_bound_bytes(header, job_count)?;
    let preload_peak = legacy_reader_peak_bytes(header, source_len)?
        .checked_add(retained_upper)
        .ok_or_else(|| format!("{OPERATION}: non-streaming preload working set overflows"))?;
    let slot = worker_slot_bytes(
        header,
        cell_w,
        cell_h,
        options.fit,
        options.format,
        allow_simd,
        false,
    )?;
    let worker_phase_min = retained_upper
        .checked_add(slot)
        .ok_or_else(|| format!("{OPERATION}: non-streaming worker working set overflows"))?;
    let legacy_lease = reserve_host_memory(preload_peak.max(worker_phase_min), 0)
        .map_err(|e| format!("{OPERATION}: {e}"))?;
    Ok(PreparedLegacyWork {
        topology,
        vector_backend,
        allow_simd,
        slot,
        legacy_lease,
    })
}

/// Builds every preview image of the set into `write_dir` while watching
/// `cancel_dir` for cancellation requests.
fn build_set(
    options: &Options,
    header: &PrecisionHeader,
    jobs: &[PreviewJob],
    cell_w: usize,
    cell_h: usize,
    write_dir: &Path,
    cancel_dir: &Path,
    cancel: Option<&AtomicBool>,
    prepared: Option<PreparedBuild>,
) -> R<BuildOutput> {
    let extension = options.format.extension();
    let (results, receipt, topology, vector_backend, allow_simd, preloaded_peak_bytes) = if header.supports_streaming {
        let prepared = match prepared {
            Some(PreparedBuild::Streaming(p)) => p,
            _ => prepare_streaming_work(options, header, jobs.len(), cell_w, cell_h)?,
        };
        let settings = RenderSettings {
            format: options.format,
            cell_w,
            cell_h,
            fit: options.fit,
            filter: options.scale_filter,
            background: options.background,
            label_timestamp: options.label_timestamp,
            label_chapter: options.label_chapter,
            label_px: options.label_px,
            label_color: options.label_color,
            allow_simd: prepared.allow_simd,
        };
        let ranges = split_job_ranges(jobs.len(), prepared.worker_plan.workers);
        let source = options.source.clone();
        let (results, receipt) = compute::parallel_map_scheduled(
            &prepared.topology,
            OPERATION,
            prepared.worker_plan.scheduled_workers,
            &ranges,
            |&(start, end)| match build_streaming_chunk(
                &jobs[start..end],
                &source,
                write_dir,
                cancel_dir,
                cancel,
                settings,
                extension,
            ) {
                Ok(out) => out,
                Err(error) => ChunkOut {
                    entries: Vec::new(),
                    bytes: 0,
                    peak_picture_plane_bytes: 0,
                    cancelled: false,
                    error: Some(error),
                },
            },
        );
        (
            results,
            receipt,
            prepared.topology,
            prepared.vector_backend,
            prepared.allow_simd,
            0u64,
        )
    } else {
        let PreparedLegacyWork {
            topology,
            vector_backend,
            allow_simd,
            slot,
            mut legacy_lease,
        } = match prepared {
            Some(PreparedBuild::Legacy(p)) => p,
            _ => prepare_legacy_work(options, header, jobs.len(), cell_w, cell_h)?,
        };
        let settings = RenderSettings {
            format: options.format,
            cell_w,
            cell_h,
            fit: options.fit,
            filter: options.scale_filter,
            background: options.background,
            label_timestamp: options.label_timestamp,
            label_chapter: options.label_chapter,
            label_px: options.label_px,
            label_color: options.label_color,
            allow_simd,
        };
        // Non-streaming legacy container: hold `legacy_lease` across preload,
        // reconcile it to the exact retained `loaded` vector + plane capacity
        // bytes once `reader` drops (shrinking or expanding as needed), keep
        // it alive through worker planning and parallel processing, and drop
        // `legacy_lease` only after `loaded` is freed.
        let mut reader = PrecisionVideoReader::open(&options.source, 2)
            .map_err(|e| format!("{OPERATION}: reader: {e}"))?;
        let mut loaded = Vec::new();
        loaded
            .try_reserve_exact(jobs.len())
            .map_err(|e| format!("{OPERATION}: cannot allocate decoded frame list: {e}"))?;
        let mut pre_cancelled = false;
        for (idx, job) in jobs.iter().enumerate() {
            if cancel_requested(cancel_dir, cancel) {
                pre_cancelled = true;
                break;
            }
            let frame = reader
                .load_frame(job.frame as usize)
                .map_err(|e| format!("{OPERATION}: frame {}: {e}", job.frame))?;
            loaded.push((idx, frame));
        }
        drop(reader);

        let (mut results, receipt, preloaded_peak_bytes) = if loaded.is_empty() {
            drop(loaded);
            drop(legacy_lease);
            let (empty, receipt) = compute::parallel_map_scheduled::<(usize, usize), ChunkOut, _>(
                &topology,
                OPERATION,
                1,
                &[],
                |_| unreachable!(),
            );
            (empty, receipt, 0u64)
        } else {
            let retained_bytes = loaded_frames_retained_bytes(&loaded, loaded.capacity())?;
            if retained_bytes <= legacy_lease.bytes() {
                legacy_lease.shrink(retained_bytes);
            } else if let Err(error) =
                legacy_lease.expand(retained_bytes - legacy_lease.bytes(), 0)
            {
                drop(loaded);
                drop(legacy_lease);
                return Err(format!("{OPERATION}: {error}"));
            }
            let plan = plan_workers(&topology, options.workers, loaded.len(), slot)?;
            let ranges = split_job_ranges(loaded.len(), plan.workers);
            let (results, receipt) = compute::parallel_map_scheduled(
                &topology,
                OPERATION,
                plan.scheduled_workers,
                &ranges,
                |&(start, end)| match build_preloaded_chunk(
                    &loaded[start..end],
                    jobs,
                    write_dir,
                    cancel_dir,
                    cancel,
                    settings,
                    extension,
                ) {
                    Ok(out) => out,
                    Err(error) => ChunkOut {
                        entries: Vec::new(),
                        bytes: 0,
                        peak_picture_plane_bytes: 0,
                        cancelled: false,
                        error: Some(error),
                    },
                },
            );
            drop(plan);
            drop(loaded);
            drop(legacy_lease);
            (results, receipt, retained_bytes)
        };
        if pre_cancelled {
            results.push(ChunkOut {
                entries: Vec::new(),
                bytes: 0,
                peak_picture_plane_bytes: 0,
                cancelled: true,
                error: None,
            });
        }
        (
            results,
            receipt,
            topology,
            vector_backend,
            allow_simd,
            preloaded_peak_bytes,
        )
    };

    let mut entries: Vec<PreviewEntry> = Vec::new();
    entries
        .try_reserve_exact(jobs.len())
        .map_err(|e| format!("{OPERATION}: cannot allocate preview entry list: {e}"))?;
    let mut bytes = 0u64;
    let mut peak_picture_plane_bytes = preloaded_peak_bytes;
    let mut cancelled = false;
    for result in results {
        if let Some(error) = result.error {
            return Err(error);
        }
        bytes = bytes.saturating_add(result.bytes);
        peak_picture_plane_bytes = peak_picture_plane_bytes.max(result.peak_picture_plane_bytes);
        cancelled |= result.cancelled;
        entries.extend(result.entries);
    }
    entries.sort_by_key(|entry| (entry.timestamp_ms, entry.file.clone()));

    let fallback_used = receipt.fallback_used || !allow_simd;
    let fallback_reason = if !topology.accelerators_enabled {
        receipt
            .fallback_reason
            .or_else(|| Some("accelerators disabled by policy".to_owned()))
    } else if !allow_simd {
        Some("no supported CPU vector ISA detected".to_owned())
    } else {
        None
    };

    Ok(BuildOutput {
        entries,
        bytes,
        peak_picture_plane_bytes,
        cancelled,
        threads: receipt.threads,
        accelerators_enabled: topology.accelerators_enabled,
        compute_device: receipt.device_id,
        compute_engine: vector_backend.to_owned(),
        fallback_used,
        fallback_reason,
    })
}

/// Reads the header and the chapters of the source, refusing a source that
/// cannot carry a preview set.
fn read_source(options: &Options) -> R<(PrecisionHeader, Vec<Chapter>)> {
    let header =
        probe_precision_header(&options.source).map_err(|e| format!("{OPERATION}: {e}"))?;
    if header.frame_count == 0 {
        return Err(format!(
            "{OPERATION}: {} carries no frames",
            options.source.display()
        ));
    }
    let chapters = match read_chapters(&options.source) {
        Ok(chapters) => chapters,
        Err(_) => Vec::new(),
    };
    if options.chapter_thumbnails && chapters.is_empty() {
        return Err(format!("{OPERATION}: the source carries no chapters"));
    }
    Ok((header, chapters))
}

/// The thumbnail height a request asks for, or the source aspect when the
/// request leaves it open. Minimum 1 px per ISO/IEC 15948 Section 11.2.2.
fn resolve_thumbnail_height(options: &Options, header: &PrecisionHeader) -> R<u32> {
    if options.thumbnail_height > 0 {
        return Ok(options.thumbnail_height);
    }
    let width = header.width.max(1) as u64;
    let height = header.height.max(1) as u64;
    let computed = ((u64::from(options.thumbnail_width) * height) / width).max(1);
    u32::try_from(computed).map_err(|_| {
        format!("{OPERATION}: resolved thumbnail height ({computed}) exceeds u32::MAX")
    })
}

// ---------------------------------------------------------------------------
// Operation actions: generate, regenerate, cancel, export, lookup, status
// ---------------------------------------------------------------------------

/// Generates the preview set in a staging folder beside any existing files and
/// swaps the images and index into place atomically.
fn generate(
    options: &Options,
    header: &PrecisionHeader,
    chapters: &[Chapter],
    directory: &Path,
    cancel: Option<&AtomicBool>,
) -> R<JsonValue> {
    let (first, last, start_ms, end_ms) = resolve_range(options, header)?;
    let (_plan_lease, max_previews) =
        reserve_plan_memory(options, chapters, first, last, start_ms, end_ms)?;
    let frames = preview_frames(
        options,
        header,
        chapters,
        first,
        last,
        start_ms,
        end_ms,
        max_previews,
    )?;
    if frames.is_empty() {
        return Err(format!(
            "{OPERATION}: the selected range holds no preview frames"
        ));
    }
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(frames.len())
        .map_err(|e| format!("{OPERATION}: cannot allocate preview job list: {e}"))?;
    for (frame, timestamp_ms, chapter) in frames {
        jobs.push(PreviewJob {
            frame,
            timestamp_ms,
            chapter,
            title: chapter.map(|position| {
                chapters
                    .get(position)
                    .map(|chapter| chapter.label.clone())
                    .unwrap_or_default()
            }),
        });
    }
    let planned_previews = jobs.len();
    let cell_h = resolve_thumbnail_height(options, header)?;
    let cell_w = options.thumbnail_width as usize;
    let duration_ms =
        frame_time_ms(header, (header.frame_count - 1) as u64) + frame_duration_ms(header);
    let index_file = checked_index_path(directory, &options.index_name)?;

    // Reserve worker/reader memory BEFORE creating output directory or staging
    // folder on disk so a memory-budget refusal leaves nothing behind.
    let prepared = if header.supports_streaming {
        PreparedBuild::Streaming(prepare_streaming_work(
            options,
            header,
            jobs.len(),
            cell_w,
            cell_h as usize,
        )?)
    } else {
        PreparedBuild::Legacy(prepare_legacy_work(
            options,
            header,
            jobs.len(),
            cell_w,
            cell_h as usize,
        )?)
    };

    let media_hash = media_content_hash(&options.source, None, cancel)?;

    fs::create_dir_all(directory)
        .map_err(|e| format!("{OPERATION}: cannot create {}: {e}", directory.display()))?;
    write_state(directory)?;
    let staging = match create_staging_dir(directory) {
        Ok(dir) => dir,
        Err(error) => {
            let _ = fs::remove_file(cancel_path(directory));
            clear_state(directory);
            return Err(error);
        }
    };
    let built = build_set(
        options,
        header,
        &jobs,
        cell_w,
        cell_h as usize,
        &staging,
        directory,
        cancel,
        Some(prepared),
    );
    let _ = fs::remove_file(cancel_path(directory));
    clear_state(directory);
    let output = match built {
        Ok(output) => output,
        Err(error) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(error);
        }
    };
    let complete = !output.cancelled && output.entries.len() == planned_previews;

    // A cancelled or partial regeneration leaves the previous working set intact.
    if options.action == Action::Regenerate && !complete {
        let _ = fs::remove_dir_all(&staging);
        return Ok(JsonValue::object(vec![
            ("operation", JsonValue::String(OPERATION.to_owned())),
            ("action", JsonValue::String(options.action.name().to_owned())),
            ("output_dir", JsonValue::String(directory.display().to_string())),
            ("index", JsonValue::String(index_file.display().to_string())),
            ("duration_ms", JsonValue::UInt(duration_ms)),
            ("interval_ms", JsonValue::UInt(options.interval_ms)),
            (
                "format",
                JsonValue::String(options.format.extension().to_owned()),
            ),
            ("thumbnail_width", JsonValue::UInt(u64::from(options.thumbnail_width))),
            ("thumbnail_height", JsonValue::UInt(u64::from(cell_h))),
            ("chapters", JsonValue::UInt(chapters.len() as u64)),
            ("previews", JsonValue::UInt(0)),
            ("planned_previews", JsonValue::UInt(planned_previews as u64)),
            ("chapter_previews", JsonValue::UInt(0)),
            ("interval_previews", JsonValue::UInt(0)),
            ("bytes", JsonValue::UInt(0)),
            (
                "peak_picture_plane_bytes",
                JsonValue::UInt(output.peak_picture_plane_bytes),
            ),
            ("threads", JsonValue::UInt(output.threads as u64)),
            ("accelerators_enabled", JsonValue::Bool(output.accelerators_enabled)),
            ("compute_device", JsonValue::String(output.compute_device)),
            ("compute_engine", JsonValue::String(output.compute_engine)),
            ("fallback_used", JsonValue::Bool(output.fallback_used)),
            (
                "fallback_reason",
                match output.fallback_reason {
                    Some(reason) => JsonValue::String(reason),
                    None => JsonValue::Null,
                },
            ),
            ("complete", JsonValue::Bool(false)),
            ("cancelled", JsonValue::Bool(output.cancelled)),
            ("files", JsonValue::Array(Vec::new())),
            ("entries", JsonValue::Array(Vec::new())),
        ]));
    }

    let index = Index {
        media_hash,
        duration_ms,
        interval_ms: options.interval_ms,
        format: options.format.extension().to_string(),
        width: options.thumbnail_width,
        height: cell_h,
        complete,
        cancelled: output.cancelled,
        planned_previews,
        entries: output.entries.clone(),
    };
    let body = index.to_json().to_json_pretty();
    let existing_files: Vec<String> = read_index(directory, &options.index_name)
        .map(|old| old.entries.into_iter().map(|entry| entry.file).collect())
        .unwrap_or_default();
    let new_files: Vec<String> = output
        .entries
        .iter()
        .map(|entry| entry.file.clone())
        .collect();
    if let Err(error) = swap_staged_set(
        directory,
        &staging,
        &existing_files,
        &new_files,
        &index_file,
        body.as_bytes(),
    ) {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }

    let chapter_previews = output
        .entries
        .iter()
        .filter(|entry| entry.kind == PreviewKind::Chapter)
        .count();
    let interval_previews = output
        .entries
        .iter()
        .filter(|entry| entry.kind == PreviewKind::Interval)
        .count();
    Ok(JsonValue::object(vec![
        ("operation", JsonValue::String(OPERATION.to_owned())),
        ("action", JsonValue::String(options.action.name().to_owned())),
        ("output_dir", JsonValue::String(directory.display().to_string())),
        ("index", JsonValue::String(index_file.display().to_string())),
        ("duration_ms", JsonValue::UInt(index.duration_ms)),
        ("interval_ms", JsonValue::UInt(options.interval_ms)),
        (
            "format",
            JsonValue::String(options.format.extension().to_owned()),
        ),
        ("thumbnail_width", JsonValue::UInt(u64::from(options.thumbnail_width))),
        ("thumbnail_height", JsonValue::UInt(u64::from(cell_h))),
        ("chapters", JsonValue::UInt(chapters.len() as u64)),
        ("previews", JsonValue::UInt(output.entries.len() as u64)),
        ("planned_previews", JsonValue::UInt(planned_previews as u64)),
        ("chapter_previews", JsonValue::UInt(chapter_previews as u64)),
        ("interval_previews", JsonValue::UInt(interval_previews as u64)),
        ("bytes", JsonValue::UInt(output.bytes)),
        (
            "peak_picture_plane_bytes",
            JsonValue::UInt(output.peak_picture_plane_bytes),
        ),
        ("threads", JsonValue::UInt(output.threads as u64)),
        ("accelerators_enabled", JsonValue::Bool(output.accelerators_enabled)),
        ("compute_device", JsonValue::String(output.compute_device)),
        ("compute_engine", JsonValue::String(output.compute_engine)),
        ("fallback_used", JsonValue::Bool(output.fallback_used)),
        (
            "fallback_reason",
            match output.fallback_reason {
                Some(reason) => JsonValue::String(reason),
                None => JsonValue::Null,
            },
        ),
        ("complete", JsonValue::Bool(complete)),
        ("cancelled", JsonValue::Bool(output.cancelled)),
        (
            "files",
            JsonValue::Array(
                output
                    .entries
                    .iter()
                    .map(|entry| JsonValue::String(entry.file.clone()))
                    .collect(),
            ),
        ),
        (
            "entries",
            JsonValue::Array(output.entries.iter().map(PreviewEntry::to_json).collect()),
        ),
    ]))
}

/// Builds the preview set again when the source changed, the existing set is
/// incomplete or corrupt, or `force` is set.
fn regenerate(options: &Options, directory: &Path, cancel: Option<&AtomicBool>) -> R<JsonValue> {
    let _index_file = checked_index_path(directory, &options.index_name)?;
    let existing = read_index(directory, &options.index_name);
    let up_to_date = existing
        .as_ref()
        .is_some_and(|index| index_is_current(index, directory, &options.source));
    if up_to_date && !options.force {
        let index = existing.expect("the index was read");
        let chapter_count = index
            .entries
            .iter()
            .filter(|entry| entry.kind == PreviewKind::Chapter)
            .count();
        return Ok(JsonValue::object(vec![
            ("operation", JsonValue::String(OPERATION.to_owned())),
            ("action", JsonValue::String("regenerate".to_owned())),
            ("output_dir", JsonValue::String(directory.display().to_string())),
            ("regenerated", JsonValue::Bool(false)),
            ("up_to_date", JsonValue::Bool(true)),
            ("complete", JsonValue::Bool(true)),
            ("cancelled", JsonValue::Bool(false)),
            (
                "reason",
                JsonValue::String("the source has not changed".to_owned()),
            ),
            ("previews", JsonValue::UInt(index.entries.len() as u64)),
            (
                "planned_previews",
                JsonValue::UInt(index.planned_previews as u64),
            ),
            ("chapters", JsonValue::UInt(chapter_count as u64)),
        ]));
    }
    let incomplete_existing = existing
        .as_ref()
        .is_some_and(|index| !index_is_complete_on_disk(index, directory));
    let (header, chapters) = read_source(options)?;
    let mut answer = generate(options, &header, &chapters, directory, cancel)?;
    let committed = answer.get("complete").and_then(JsonValue::as_bool).unwrap_or(false)
        && !answer
            .get("cancelled")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
    answer.set("action", JsonValue::String("regenerate".to_owned()));
    answer.set("regenerated", JsonValue::Bool(committed));
    answer.set("up_to_date", JsonValue::Bool(false));
    let reason = if !committed {
        "regeneration was cancelled"
    } else if incomplete_existing {
        "the previous preview set was incomplete or corrupt"
    } else if existing.is_none() {
        "no existing preview set was present"
    } else if options.force {
        "forced regeneration"
    } else {
        "the source changed"
    };
    answer.set("reason", JsonValue::String(reason.to_owned()));
    Ok(answer)
}

/// Asks a running generation to stop (no wall-clock timestamp persisted).
fn cancel_generation(_options: &Options, directory: &Path) -> R<JsonValue> {
    let state = read_state(directory);
    let running = state
        .as_ref()
        .and_then(|state| state.get("state"))
        .and_then(JsonValue::as_str)
        == Some("running");
    if running {
        let body = JsonValue::object(vec![
            ("operation", JsonValue::String(OPERATION.to_owned())),
            ("cancel", JsonValue::Bool(true)),
        ])
        .to_json_string();
        publish(&cancel_path(directory), body.as_bytes())?;
    }
    Ok(JsonValue::object(vec![
        ("operation", JsonValue::String(OPERATION.to_owned())),
        ("action", JsonValue::String("cancel".to_owned())),
        ("output_dir", JsonValue::String(directory.display().to_string())),
        ("cancel_requested", JsonValue::Bool(running)),
        (
            "state",
            JsonValue::String(if running { "running" } else { "idle" }.to_owned()),
        ),
    ]))
}

/// Peak host memory required to compose and encode one preview sheet page for
/// R16 budget reservation.
fn export_sheet_peak_bytes(
    format: Format,
    sheet_pixels: u64,
    cell_pixels: u64,
    source_thumb_pixels: u64,
) -> R<u64> {
    let canvas_bytes = sheet_pixels
        .checked_mul(std::mem::size_of::<u32>() as u64)
        .ok_or_else(|| format!("{OPERATION}: the preview sheet canvas size overflows"))?;
    let encode_bytes = sheet_pixels
        .checked_mul(encode_multiplier_bytes_per_px(format))
        .ok_or_else(|| format!("{OPERATION}: the preview sheet encode buffer overflows"))?;
    let cell_bytes = cell_pixels
        .checked_mul((std::mem::size_of::<u32>() * 2) as u64)
        .ok_or_else(|| format!("{OPERATION}: the preview sheet cell size overflows"))?;
    // Decoded thumbnail RGB24 (3 B/px) + RGBA16 FrameData (8 B/px) + Picture (6 B/px) = 17 B/px.
    let decode_bytes = source_thumb_pixels.saturating_mul(17);
    canvas_bytes
        .checked_add(encode_bytes)
        .and_then(|v| v.checked_add(cell_bytes))
        .and_then(|v| v.checked_add(decode_bytes))
        .ok_or_else(|| format!("{OPERATION}: the preview sheet memory requirement overflows"))
}

/// Composes the preview set into a timestamped sheet and writes a
/// provenance-free index that names every cell.
fn export(options: &Options, directory: &Path) -> R<JsonValue> {
    if options
        .sheet_index_name
        .eq_ignore_ascii_case(&options.index_name)
    {
        return Err(format!(
            "{OPERATION}: sheet_index_name ('{}') must differ from index_name ('{}') so exporting does not overwrite the preview index",
            options.sheet_index_name, options.index_name
        ));
    }
    let _index_file = checked_index_path(directory, &options.index_name)?;
    let sheet_index_file = checked_index_path(directory, &options.sheet_index_name)?;
    let index = read_index(directory, &options.index_name).ok_or_else(|| {
        format!(
            "{OPERATION}: no preview set has been generated for {}; run generate first",
            options.source.display()
        )
    })?;
    validate_usable_index(&index, &options.source, directory)?;
    if index.entries.is_empty() {
        return Err(format!(
            "{OPERATION}: the preview set for {} holds no images",
            options.source.display()
        ));
    }
    let format = Format::parse(&index.format).unwrap_or(options.format);
    let cell_w_u64 = if options.sheet_cell_width > 0 {
        u64::from(options.sheet_cell_width)
    } else {
        u64::from(index.width.max(1))
    };
    let cell_h_u64 = if options.sheet_cell_height > 0 {
        u64::from(options.sheet_cell_height)
    } else {
        u64::from(index.height.max(1))
    };
    let cell_w = usize::try_from(cell_w_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet cell width is out of range"))?;
    let cell_h = usize::try_from(cell_h_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet cell height is out of range"))?;
    let per_page_u64 = u64::from(options.sheet_rows)
        .checked_mul(u64::from(options.sheet_columns))
        .ok_or_else(|| format!("{OPERATION}: the preview sheet cell grid overflows"))?;
    let per_page = usize::try_from(per_page_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet cell grid is out of range"))?;
    let pages = index.entries.len().div_ceil(per_page);
    let sheet_w_u64 = u64::from(options.sheet_margin)
        .checked_mul(2)
        .and_then(|v| {
            u64::from(options.sheet_columns)
                .checked_mul(cell_w_u64)
                .and_then(|cells| v.checked_add(cells))
        })
        .and_then(|v| {
            u64::from(options.sheet_columns - 1)
                .checked_mul(u64::from(options.sheet_spacing))
                .and_then(|gaps| v.checked_add(gaps))
        })
        .ok_or_else(|| format!("{OPERATION}: the preview sheet width overflows"))?;
    let sheet_h_u64 = u64::from(options.sheet_margin)
        .checked_mul(2)
        .and_then(|v| {
            u64::from(options.sheet_rows)
                .checked_mul(cell_h_u64)
                .and_then(|cells| v.checked_add(cells))
        })
        .and_then(|v| {
            u64::from(options.sheet_rows - 1)
                .checked_mul(u64::from(options.sheet_spacing))
                .and_then(|gaps| v.checked_add(gaps))
        })
        .ok_or_else(|| format!("{OPERATION}: the preview sheet height overflows"))?;
    if sheet_w_u64 > u64::from(u32::MAX) || sheet_h_u64 > u64::from(u32::MAX) {
        return Err(format!(
            "{OPERATION}: the preview sheet is too large to encode"
        ));
    }
    let sheet_w = usize::try_from(sheet_w_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet is too large to encode"))?;
    let sheet_h = usize::try_from(sheet_h_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet is too large to encode"))?;
    let sheet_pixels_u64 = sheet_w_u64
        .checked_mul(sheet_h_u64)
        .ok_or_else(|| format!("{OPERATION}: the preview sheet pixel count overflows"))?;
    let canvas_pixels = usize::try_from(sheet_pixels_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet exceeds addressable memory"))?;
    let cell_pixels_u64 = cell_w_u64
        .checked_mul(cell_h_u64)
        .ok_or_else(|| format!("{OPERATION}: the preview sheet cell pixel count overflows"))?;
    let source_thumb_pixels =
        u64::from(index.width.max(1)).saturating_mul(u64::from(index.height.max(1)));

    let stem = options
        .source
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "source".to_string());
    let extension = format.extension();
    let mut page_names = Vec::new();
    page_names
        .try_reserve_exact(pages)
        .map_err(|e| format!("{OPERATION}: cannot allocate sheet file list: {e}"))?;
    let mut reserved_lower: BTreeSet<String> = BTreeSet::new();
    reserved_lower.insert(options.index_name.to_ascii_lowercase());
    reserved_lower.insert(options.sheet_index_name.to_ascii_lowercase());
    reserved_lower.insert(STATE_FILE_NAME.to_ascii_lowercase());
    reserved_lower.insert(CANCEL_FILE_NAME.to_ascii_lowercase());
    for entry in &index.entries {
        reserved_lower.insert(entry.file.to_ascii_lowercase());
    }
    for page in 0..pages {
        let name = sheet_name(
            &options.sheet_name_pattern,
            &stem,
            page + 1,
            pages,
            extension,
        )?;
        let clean = validate_plain_file_name("sheet_name_pattern", &name)?;
        let lower = clean.to_ascii_lowercase();
        if lower.starts_with(".preview-") || !reserved_lower.insert(lower) {
            return Err(format!(
                "{OPERATION}: exported sheet file name '{clean}' collides with an existing index, preview, control, or sheet file"
            ));
        }
        page_names.push(clean);
    }

    let page_peak_bytes = export_sheet_peak_bytes(
        format,
        sheet_pixels_u64,
        cell_pixels_u64,
        source_thumb_pixels,
    )?;
    let _page_lease =
        reserve_host_memory(page_peak_bytes, 0).map_err(|e| format!("{OPERATION}: {e}"))?;
    let mut canvas = Vec::new();
    canvas.try_reserve_exact(canvas_pixels).map_err(|e| {
        format!("{OPERATION}: cannot allocate preview sheet canvas ({sheet_w}x{sheet_h}): {e}")
    })?;
    canvas.resize(canvas_pixels, options.background);

    let mut files = Vec::new();
    files
        .try_reserve_exact(pages)
        .map_err(|e| format!("{OPERATION}: cannot allocate sheet output list: {e}"))?;
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(index.entries.len())
        .map_err(|e| format!("{OPERATION}: cannot allocate sheet cell index: {e}"))?;

    let allow_simd =
        accelerators_enabled_by_policy() && active_vector_backend(true) != "cpu_scalar";
    fs::create_dir_all(directory)
        .map_err(|e| format!("{OPERATION}: cannot create {}: {e}", directory.display()))?;
    let mut bytes = 0u64;
    let mut peak_picture_plane_bytes = u64::try_from(canvas.capacity())
        .unwrap_or(u64::MAX)
        .saturating_mul(std::mem::size_of::<u32>() as u64);
    for (page, name) in page_names.into_iter().enumerate() {
        if page > 0 {
            canvas.fill(options.background);
        }
        for slot in 0..per_page {
            let position = page * per_page + slot;
            let Some(entry) = index.entries.get(position) else {
                break;
            };
            let picture = read_preview_picture(directory, entry, format)?;
            let picture_plane_bytes = picture.plane_capacity_bytes();
            let mut cell = fit_picture_accelerated(
                &picture,
                cell_w,
                cell_h,
                options.fit,
                options.scale_filter,
                options.background,
                allow_simd,
            )?;
            let cell_plane_bytes = u64::try_from(cell.capacity())
                .unwrap_or(u64::MAX)
                .saturating_mul(std::mem::size_of::<u32>() as u64);
            peak_picture_plane_bytes = peak_picture_plane_bytes
                .max(picture_plane_bytes)
                .max(cell_plane_bytes);
            let text = format_timestamp(entry.timestamp_ms);
            let label_px_i32 = i32::try_from(options.label_px).unwrap_or(i32::MAX);
            let label_h = label_px_i32.saturating_add(8);
            let label_w = i32::try_from(cell_w.saturating_sub(8)).unwrap_or(i32::MAX);
            let cell_h_i32 = i32::try_from(cell_h).unwrap_or(i32::MAX);
            let label_y = cell_h_i32.saturating_sub(label_h).max(0);
            draw_label(
                &mut cell,
                cell_w,
                cell_h,
                4,
                label_y,
                label_w,
                label_h,
                &text,
                label_px_i32,
                options.label_color,
            );
            let row = slot / options.sheet_columns as usize;
            let column = slot % options.sheet_columns as usize;
            let step_x = cell_w as u64 + u64::from(options.sheet_spacing);
            let step_y = cell_h as u64 + u64::from(options.sheet_spacing);
            let x = (u64::from(options.sheet_margin) + column as u64 * step_x) as usize;
            let y = (u64::from(options.sheet_margin) + row as u64 * step_y) as usize;
            for cell_row in 0..cell_h {
                let start = (y + cell_row) * sheet_w + x;
                canvas[start..start + cell_w]
                    .copy_from_slice(&cell[cell_row * cell_w..(cell_row + 1) * cell_w]);
            }
            cells.push(JsonValue::object(vec![
                ("page", JsonValue::UInt(page as u64)),
                ("row", JsonValue::UInt(row as u64)),
                ("column", JsonValue::UInt(column as u64)),
                ("timestamp_ms", JsonValue::UInt(entry.timestamp_ms)),
                ("kind", JsonValue::String(entry.kind.name().to_owned())),
                (
                    "chapter",
                    match entry.chapter {
                        Some(n) => JsonValue::UInt(n as u64),
                        None => JsonValue::Null,
                    },
                ),
                (
                    "title",
                    match &entry.title {
                        Some(t) => JsonValue::String(t.clone()),
                        None => JsonValue::Null,
                    },
                ),
                ("file", JsonValue::String(entry.file.clone())),
            ]));
        }
        let encoded = encode_canvas(format, sheet_w, sheet_h, &canvas)?;
        publish(&directory.join(&name), &encoded)?;
        bytes += encoded.len() as u64;
        files.push(name);
    }

    // Provenance-free sheet index (no source path, output_dir, or wall-clock timestamp).
    let sheet_index = JsonValue::object(vec![
        ("operation", JsonValue::String(OPERATION.to_owned())),
        ("action", JsonValue::String("export".to_owned())),
        ("sheet_width", JsonValue::UInt(sheet_w as u64)),
        ("sheet_height", JsonValue::UInt(sheet_h as u64)),
        ("rows", JsonValue::UInt(u64::from(options.sheet_rows))),
        ("columns", JsonValue::UInt(u64::from(options.sheet_columns))),
        ("format", JsonValue::String(extension.to_owned())),
        ("cells", JsonValue::Array(cells)),
    ]);
    let body = sheet_index.to_json_pretty();
    publish(&sheet_index_file, body.as_bytes())?;
    Ok(JsonValue::object(vec![
        ("operation", JsonValue::String(OPERATION.to_owned())),
        ("action", JsonValue::String("export".to_owned())),
        ("output_dir", JsonValue::String(directory.display().to_string())),
        (
            "index",
            JsonValue::String(sheet_index_file.display().to_string()),
        ),
        ("sheets", JsonValue::UInt(pages as u64)),
        ("sheet_width", JsonValue::UInt(sheet_w as u64)),
        ("sheet_height", JsonValue::UInt(sheet_h as u64)),
        ("rows", JsonValue::UInt(u64::from(options.sheet_rows))),
        ("columns", JsonValue::UInt(u64::from(options.sheet_columns))),
        ("format", JsonValue::String(extension.to_owned())),
        ("cells", JsonValue::UInt(index.entries.len() as u64)),
        ("bytes", JsonValue::UInt(bytes)),
        (
            "peak_picture_plane_bytes",
            JsonValue::UInt(peak_picture_plane_bytes),
        ),
        (
            "files",
            JsonValue::Array(files.into_iter().map(JsonValue::String).collect()),
        ),
    ]))
}

/// The file name one sheet carries, from the pattern with `{name}`, `{page}`,
/// `{pages}`, and `{format}` filled in.
fn sheet_name(
    pattern: &str,
    source_stem: &str,
    page: usize,
    pages: usize,
    extension: &str,
) -> R<String> {
    let digits = pages.to_string().len().max(2);
    let name = pattern
        .replace("{name}", source_stem)
        .replace("{page}", &format!("{page:0digits$}"))
        .replace("{pages}", &pages.to_string())
        .replace("{format}", extension)
        .replace(['/', '\\'], "_");
    let name = name.trim().to_string();
    if name.is_empty() {
        return Err(format!(
            "{OPERATION}: the sheet name pattern produces an empty name"
        ));
    }
    if Path::new(&name)
        .extension()
        .is_some_and(|extension| !extension.is_empty())
    {
        Ok(name)
    } else {
        Ok(format!("{name}.{extension}"))
    }
}

/// Finds the preview and the chapter a time falls on.
fn lookup(options: &Options, directory: &Path) -> R<JsonValue> {
    let _index_file = checked_index_path(directory, &options.index_name)?;
    let index = read_index(directory, &options.index_name).ok_or_else(|| {
        format!(
            "{OPERATION}: no preview set has been generated for {}; run generate first",
            options.source.display()
        )
    })?;
    validate_usable_index(&index, &options.source, directory)?;
    if index.entries.is_empty() {
        return Err(format!(
            "{OPERATION}: the preview set for {} holds no images",
            options.source.display()
        ));
    }
    let position_ms = options.position_ms;
    let mut chosen: Option<&PreviewEntry> = None;
    for entry in &index.entries {
        if entry.timestamp_ms <= position_ms {
            chosen = Some(entry);
        } else {
            break;
        }
    }
    let chosen = chosen.or_else(|| index.entries.first());
    let preview = match chosen {
        Some(entry) => JsonValue::object(vec![
            ("timestamp_ms", JsonValue::UInt(entry.timestamp_ms)),
            ("kind", JsonValue::String(entry.kind.name().to_owned())),
            (
                "chapter",
                match entry.chapter {
                    Some(n) => JsonValue::UInt(n as u64),
                    None => JsonValue::Null,
                },
            ),
            (
                "title",
                match &entry.title {
                    Some(t) => JsonValue::String(t.clone()),
                    None => JsonValue::Null,
                },
            ),
            ("file", JsonValue::String(entry.file.clone())),
            (
                "path",
                JsonValue::String(directory.join(&entry.file).display().to_string()),
            ),
        ]),
        None => JsonValue::Null,
    };
    let chapters: Vec<Chapter> = read_chapters(&options.source).unwrap_or_default();
    let chapter = match chapter_at(&chapters, position_ms) {
        Some((position, chapter)) => JsonValue::object(vec![
            ("index", JsonValue::UInt(position as u64)),
            ("title", JsonValue::String(chapter.label.clone())),
            ("start_ms", JsonValue::UInt(chapter.start_ms)),
        ]),
        None => JsonValue::Null,
    };
    Ok(JsonValue::object(vec![
        ("operation", JsonValue::String(OPERATION.to_owned())),
        ("action", JsonValue::String("lookup".to_owned())),
        ("output_dir", JsonValue::String(directory.display().to_string())),
        ("position_ms", JsonValue::UInt(position_ms)),
        ("previews", JsonValue::UInt(index.entries.len() as u64)),
        ("preview", preview),
        ("chapter", chapter),
    ]))
}

/// Reports the state of the preview set without changing it.
fn status(options: &Options, directory: &Path) -> R<JsonValue> {
    let _index_file = checked_index_path(directory, &options.index_name)?;
    let index = read_index(directory, &options.index_name);
    let running = read_state(directory)
        .and_then(|state| state.get("state").and_then(JsonValue::as_str).map(str::to_owned))
        .as_deref()
        == Some("running");
    let complete = index
        .as_ref()
        .is_some_and(|index| index_is_complete_on_disk(index, directory));
    let cancelled = index.as_ref().is_some_and(|index| index.cancelled);
    let up_to_date = index
        .as_ref()
        .is_some_and(|index| index_is_current(index, directory, &options.source));
    let previews = index
        .as_ref()
        .map(|index| index.entries.len() as u64)
        .unwrap_or(0);
    let planned_previews = index
        .as_ref()
        .map(|index| index.planned_previews as u64)
        .unwrap_or(0);
    let chapters = index
        .as_ref()
        .map(|index| {
            index
                .entries
                .iter()
                .filter(|entry| entry.kind == PreviewKind::Chapter)
                .count() as u64
        })
        .unwrap_or(0);
    Ok(JsonValue::object(vec![
        ("operation", JsonValue::String(OPERATION.to_owned())),
        ("action", JsonValue::String("status".to_owned())),
        ("output_dir", JsonValue::String(directory.display().to_string())),
        ("exists", JsonValue::Bool(index.is_some())),
        ("running", JsonValue::Bool(running)),
        ("complete", JsonValue::Bool(complete)),
        ("cancelled", JsonValue::Bool(cancelled)),
        ("up_to_date", JsonValue::Bool(up_to_date)),
        ("previews", JsonValue::UInt(previews)),
        ("planned_previews", JsonValue::UInt(planned_previews)),
        ("chapters", JsonValue::UInt(chapters)),
    ]))
}

/// Runs one action of the operation.
fn run(options: &Options, cancel: Option<&AtomicBool>) -> R<JsonValue> {
    let started = Instant::now();
    let directory = preview_directory(&options.source, &options.output_dir);
    let mut answer = match options.action {
        Action::Generate => {
            let (header, chapters) = read_source(options)?;
            generate(options, &header, &chapters, &directory, cancel)?
        }
        Action::Regenerate => regenerate(options, &directory, cancel)?,
        Action::Cancel => cancel_generation(options, &directory)?,
        Action::Export => export(options, &directory)?,
        Action::Lookup => lookup(options, &directory)?,
        Action::Status => status(options, &directory)?,
    };
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    answer.set("elapsed_ms", JsonValue::UInt(elapsed_ms));
    Ok(answer)
}

/// The in-house `JsonValue` operation entry used by internal adapters without
/// round-tripping through any third-party JSON parser or serializer.
pub(crate) fn operation_value(
    request: &JsonValue,
    cancel: Option<&AtomicBool>,
) -> R<JsonValue> {
    let options = parse_options(request)?;
    run(&options, cancel)
}

/// The JSON-text operation entry the CLI, RPC, and GUI all dispatch through
/// (in-house JSON parser and serializer, zero third-party JSON dependency).
pub fn operation_json(request_json: &str) -> R<String> {
    operation_json_with_cancel(request_json, None)
}

/// The JSON-text operation entry that also answers a cancellation the caller
/// raised.
pub fn operation_json_with_cancel(request_json: &str, cancel: Option<&AtomicBool>) -> R<String> {
    let request = parse_json(request_json)?;
    let response = operation_value(&request, cancel)?;
    Ok(response.to_json_string())
}
