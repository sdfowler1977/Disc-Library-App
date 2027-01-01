//! Portable device transfer.
//!
//! The operation selects library media — individual items, playlists, or
//! collections — and publishes verified copies onto a portable or removable
//! destination such as a USB drive, an SD card, a phone with file storage, or
//! a mounted network share. A transfer profile carries the configurable
//! format, resolution, folder and file name rules, subtitle and artwork
//! inclusion, and the destination. The built-in encoders and remuxers do the
//! conversion work; the source media is never modified, publication is
//! atomic, every published file is verified, and an interrupted transfer
//! resumes from a persistent state file.
//!
//! JSON parsing/serialization (RFC 8259) and SHA-256 hashing (NIST FIPS 180-4)
//! are implemented in-house using only the Rust standard library.

use crate::{
    delivery_profiles, engine_cli, file_convert, library, library_catalog, library_playlists,
    media_pipeline, memory_budget, queue,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Mutex,
    },
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

type R<T> = Result<T, String>;

/// The operation name as it appears on the command line, in the served RPC,
/// and in the settings registry.
pub const NAME: &str = "portable_device_transfer";

/// The actions the operation reads.
pub const ACTIONS: [&str; 7] = [
    "scan",
    "plan",
    "transfer",
    "status",
    "profile_save",
    "profile_list",
    "profile_delete",
];

/// The target formats a transfer can publish. `source` copies the file
/// unchanged; the remaining formats convert through the built-in conversion
/// engine (`src/file_convert.rs`).
pub const FORMATS: [&str; 8] = ["source", "mp4", "mov", "mkv", "wav", "flac", "m4a", "ac3"];

/// What a transfer does when its published name already exists on the
/// destination.
pub const COLLISIONS: [&str; 4] = ["rename", "skip", "overwrite", "fail"];

/// The fields a saved operation default or a saved profile may hold. The
/// selection, the action, the profile name, and the restart switch are
/// request fields and are never saved.
const OPTIONS: [&str; 11] = [
    "destination",
    "format",
    "height",
    "folder_template",
    "file_template",
    "include_subtitles",
    "include_artwork",
    "collision",
    "verify",
    "workers",
    "reserve_bytes",
];

/// The tokens name templates may reference. Unknown tokens are refused so a
/// rule never silently publishes a literal brace.
const TOKENS: [&str; 6] = ["title", "show", "season", "episode", "year", "artist"];

/// Subtitle sidecar extensions a transfer copies with a medium when subtitles
/// are included (SubRip, SubStation Alpha / ASS, VobSub SUB/IDX).
const SUBTITLE_EXTENSIONS: [&str; 5] = ["srt", "ass", "ssa", "sub", "idx"];

/// Standard folder artwork base names a transfer copies with a medium when
/// artwork is included.
const ARTWORK_NAMES: [&str; 7] = [
    "poster", "fanart", "cover", "folder", "movie", "thumb", "banner",
];

/// Image extensions an artwork sidecar file may carry.
const ARTWORK_EXTENSIONS: [&str; 4] = ["jpg", "jpeg", "png", "webp"];

/// Default streaming I/O buffer size (64 KiB = 65,536 bytes), matching the
/// `Standard` mode I/O chunk size in `src/conversion_resources.rs` and
/// `src/file_convert/pcm.rs` when no explicit `memory_budget` override is set.
const DEFAULT_IO_CHUNK_BYTES: usize = 64 * 1024;

/// Standard RIFF WAVE PCM header size in bytes (12-byte RIFF header + 24-byte
/// `fmt ` chunk + 8-byte `data` chunk header; Microsoft Multimedia Programming
/// Interface and Data Specifications 1.0).
const WAV_PCM_HEADER_BYTES: u64 = 44;

/// Standard FLAC stream marker (`fLaC`, 4 bytes) plus the mandatory 38-byte
/// `STREAMINFO` metadata block header and payload (RFC 9639 section 8.2).
const FLAC_STREAMINFO_PREFIX_BYTES: u64 = 42;

/// Standard FLAC encoder block size in samples per channel used by
/// `src/file_convert.rs` and `src/audio_codecs/flac.rs` (RFC 9639 section 9.1).
const FLAC_DEFAULT_BLOCK_SAMPLES: u64 = 4096;

/// Maximum FLAC frame header length in bytes per RFC 9639 section 9.1
/// (4 fixed bytes + up to 7 bytes UTF-8 frame/sample number + up to 2 bytes
/// uncommon block size + up to 2 bytes uncommon sample rate + 1 byte CRC-8).
const FLAC_FRAME_HEADER_MAX_BYTES: u64 = 16;

/// FLAC frame footer CRC-16 length in bytes (RFC 9639 section 9.3).
const FLAC_FRAME_FOOTER_BYTES: u64 = 2;

/// Broadcast fallback PCM sample rate in Hz when an input container reports
/// duration without an explicit audio sample header (AES3 / ITU-R BS.646).
const BROADCAST_PCM_FALLBACK_RATE_HZ: f64 = 48_000.0;

/// Samples per AAC-LC access unit (ISO/IEC 14496-3 section 4.5.1.1).
const AAC_LC_FRAME_SAMPLES: u64 = 1024;

/// Lowercase non-digit alphabet used for collision and temporary-part
/// disambiguators. Excludes digits and `a` so generated file names never carry
/// sequence numbers, version labels, or `A`+digit tokens.
const TAG_ALPHABET: &[u8; 25] = b"bcdefghijklmnopqrstuvwxyz";

const PLAN_FIELDS: [&str; 17] = [
    "action",
    "root",
    "items",
    "playlist",
    "collection",
    "profile",
    "destination",
    "format",
    "height",
    "folder_template",
    "file_template",
    "include_subtitles",
    "include_artwork",
    "collision",
    "verify",
    "workers",
    "reserve_bytes",
];

const TRANSFER_FIELDS: [&str; 18] = [
    "action",
    "root",
    "items",
    "playlist",
    "collection",
    "profile",
    "destination",
    "format",
    "height",
    "folder_template",
    "file_template",
    "include_subtitles",
    "include_artwork",
    "collision",
    "verify",
    "workers",
    "reserve_bytes",
    "restart",
];

const PROFILE_FIELDS: [&str; 13] = [
    "action",
    "name",
    "destination",
    "format",
    "height",
    "folder_template",
    "file_template",
    "include_subtitles",
    "include_artwork",
    "collision",
    "verify",
    "workers",
    "reserve_bytes",
];

// ---------------------------------------------------------------------------
// In-house RFC 8259 JSON parser and serializer (standard library only)
// ---------------------------------------------------------------------------

/// One JSON value as specified by RFC 8259.
#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    UInt(u64),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    fn object(entries: Vec<(&str, Json)>) -> Self {
        let mut map = BTreeMap::new();
        for (key, value) in entries {
            map.insert(key.to_owned(), value);
        }
        Self::Object(map)
    }

    fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(value) => Some(*value),
            Self::Int(value) if *value >= 0 => Some(*value as u64),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(value) => Some(value.as_str()),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&Vec<Json>> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&BTreeMap<String, Json>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&Json> {
        self.as_object()?.get(key)
    }

    fn to_compact_string(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out, None, 0);
        out
    }

    fn to_pretty_string(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out, Some(2), 0);
        out
    }
}

fn write_json_str(text: &str, out: &mut String) {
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
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(value: &Json, out: &mut String, indent: Option<usize>, depth: usize) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::UInt(n) => out.push_str(&n.to_string()),
        Json::Int(n) => out.push_str(&n.to_string()),
        Json::Float(n) => {
            if n.is_finite() {
                let text = n.to_string();
                out.push_str(&text);
                if !text.contains('.') && !text.contains('e') && !text.contains('E') {
                    out.push_str(".0");
                }
            } else {
                out.push_str("null");
            }
        }
        Json::Str(text) => write_json_str(text, out),
        Json::Array(items) => {
            out.push('[');
            if !items.is_empty() {
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if let Some(step) = indent {
                        out.push('\n');
                        for _ in 0..((depth + 1) * step) {
                            out.push(' ');
                        }
                    }
                    write_json(item, out, indent, depth + 1);
                }
                if let Some(step) = indent {
                    out.push('\n');
                    for _ in 0..(depth * step) {
                        out.push(' ');
                    }
                }
            }
            out.push(']');
        }
        Json::Object(map) => {
            out.push('{');
            if !map.is_empty() {
                for (idx, (key, item)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if let Some(step) = indent {
                        out.push('\n');
                        for _ in 0..((depth + 1) * step) {
                            out.push(' ');
                        }
                    }
                    write_json_str(key, out);
                    out.push(':');
                    if indent.is_some() {
                        out.push(' ');
                    }
                    write_json(item, out, indent, depth + 1);
                }
                if let Some(step) = indent {
                    out.push('\n');
                    for _ in 0..(depth * step) {
                        out.push(' ');
                    }
                }
            }
            out.push('}');
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(text: &'a str) -> R<Json> {
        let mut parser = Self {
            bytes: text.as_bytes(),
            pos: 0,
        };
        parser.skip_ws();
        let value = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err("JSON document has trailing characters".into());
        }
        Ok(value)
    }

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

    fn parse_value(&mut self) -> R<Json> {
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => Ok(Json::Str(self.parse_string()?)),
            Some(b't') => self.parse_literal(b"true", Json::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", Json::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(format!("Unexpected JSON byte 0x{other:02x}")),
            None => Err("Unexpected end of JSON input".into()),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], value: Json) -> R<Json> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(value)
        } else {
            Err("Invalid JSON literal".into())
        }
    }

    fn parse_object(&mut self) -> R<Json> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err("JSON object key must be a string".into());
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next() != Some(b':') {
                return Err("JSON object expected ':'".into());
            }
            self.skip_ws();
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err("JSON object expected ',' or '}'".into()),
            }
        }
        Ok(Json::Object(map))
    }

    fn parse_array(&mut self) -> R<Json> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            self.skip_ws();
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err("JSON array expected ',' or ']'".into()),
            }
        }
        Ok(Json::Array(items))
    }

    fn parse_hex4(&mut self) -> R<u16> {
        let mut val = 0u16;
        for _ in 0..4 {
            let digit = match self.next() {
                Some(b @ b'0'..=b'9') => u16::from(b - b'0'),
                Some(b @ b'a'..=b'f') => u16::from(b - b'a' + 10),
                Some(b @ b'A'..=b'F') => u16::from(b - b'A' + 10),
                _ => return Err("Invalid \\uXXXX escape in JSON string".into()),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> R<String> {
        if self.next() != Some(b'"') {
            return Err("Expected '\"' to start JSON string".into());
        }
        let mut out = String::new();
        while let Some(byte) = self.next() {
            match byte {
                b'"' => return Ok(out),
                b'\\' => match self.next() {
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'/') => out.push('/'),
                    Some(b'b') => out.push('\u{08}'),
                    Some(b'f') => out.push('\u{0C}'),
                    Some(b'n') => out.push('\n'),
                    Some(b'r') => out.push('\r'),
                    Some(b't') => out.push('\t'),
                    Some(b'u') => {
                        let first = self.parse_hex4()?;
                        // RFC 8259 section 7: decode UTF-16 surrogate pairs (0xD800..=0xDBFF + 0xDC00..=0xDFFF).
                        if (0xD800..=0xDBFF).contains(&first) {
                            if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                return Err("Unpaired UTF-16 high surrogate in JSON string".into());
                            }
                            let second = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&second) {
                                return Err("Invalid UTF-16 low surrogate in JSON string".into());
                            }
                            let scalar = 0x10000
                                + (((u32::from(first) - 0xD800) << 10)
                                    | (u32::from(second) - 0xDC00));
                            let ch = char::from_u32(scalar)
                                .ok_or("Invalid Unicode scalar from surrogate pair")?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(first))
                                .ok_or("Invalid Unicode scalar in JSON escape")?;
                            out.push(ch);
                        }
                    }
                    _ => return Err("Invalid escape in JSON string".into()),
                },
                b if b < 0x20 => return Err("Unescaped control character in JSON string".into()),
                b if b < 0x80 => out.push(b as char),
                first => {
                    // Valid UTF-8 multi-byte sequence from `&str` input.
                    let start = self.pos - 1;
                    let width = if first & 0xE0 == 0xC0 {
                        2
                    } else if first & 0xF0 == 0xE0 {
                        3
                    } else if first & 0xF8 == 0xF0 {
                        4
                    } else {
                        return Err("Invalid UTF-8 byte in JSON string".into());
                    };
                    let end = start + width;
                    let slice = self
                        .bytes
                        .get(start..end)
                        .ok_or("Truncated UTF-8 sequence in JSON string")?;
                    let text = std::str::from_utf8(slice)
                        .map_err(|_| "Invalid UTF-8 sequence in JSON string")?;
                    out.push_str(text);
                    self.pos = end;
                }
            }
        }
        Err("Unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> R<Json> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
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
                return Err("Invalid fractional part in JSON number".into());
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
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "Invalid UTF-8 in JSON number")?;
        if !is_float {
            if !raw.starts_with('-') {
                if let Ok(u) = raw.parse::<u64>() {
                    return Ok(Json::UInt(u));
                }
            } else if let Ok(i) = raw.parse::<i64>() {
                return Ok(Json::Int(i));
            }
        }
        let f = raw
            .parse::<f64>()
            .map_err(|_| format!("Invalid JSON number {raw:?}"))?;
        if !f.is_finite() {
            return Err(format!("Non-finite JSON number {raw:?}"));
        }
        Ok(Json::Float(f))
    }
}

// ---------------------------------------------------------------------------
// In-house NIST FIPS 180-4 SHA-256 (standard library only)
// ---------------------------------------------------------------------------

/// SHA-256 round constants K_0..K_63 (NIST FIPS 180-4 section 4.2.2).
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

/// Streaming SHA-256 hasher implementing NIST FIPS 180-4 section 6.2
/// (512-bit / 64-byte message blocks, 256-bit / 32-byte digest).
struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            // NIST FIPS 180-4 section 5.3.3 initial hash values H^(0).
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let delta = [a, b, c, d, e, f, g, h];
        for i in 0..8 {
            self.state[i] = self.state[i].wrapping_add(delta[i]);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let space = 64 - self.block_len;
            let take = if data.len() < space {
                data.len()
            } else {
                space
            };
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let block = self.block;
                self.compress(&block);
                self.block_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        // NIST FIPS 180-4 section 5.1.1: append 0x80, zero-pad to 56 mod 64,
        // then append 64-bit big-endian message bit length.
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        if self.block_len > 56 {
            let zeros = [0u8; 64];
            let rem = 64 - self.block_len;
            self.update(&zeros[..rem]);
        }
        let zeros_needed = 56 - self.block_len;
        if zeros_needed > 0 {
            let zeros = [0u8; 56];
            self.update(&zeros[..zeros_needed]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn finalize_hex(self) -> String {
        bytes_to_hex(&self.finalize())
    }
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize()
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0F)] as char);
    }
    out
}

/// Encodes all 32 bytes of a NIST FIPS 180-4 SHA-256 digest into lowercase
/// letters from [`TAG_ALPHABET`] (no truncation, no digits, and no `a`, so the
/// output never forms version labels, sequence numbers, or `A`+digit tokens).
fn digest_tag(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(digest.len());
    for &byte in digest {
        let idx = usize::from(byte) % TAG_ALPHABET.len();
        out.push(TAG_ALPHABET[idx] as char);
    }
    out
}

// ---------------------------------------------------------------------------
// Validation and public entry points
// ---------------------------------------------------------------------------

/// The fields one action reads. A field the action does not read is refused
/// on the request and left out of a saved default, so a standing preference
/// never redirects an action that never consults it.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    Ok(match action {
        "scan" => &["action", "destination"],
        "plan" => &PLAN_FIELDS,
        "transfer" => &TRANSFER_FIELDS,
        "status" => &["action"],
        "profile_save" => &PROFILE_FIELDS,
        "profile_list" => &["action"],
        "profile_delete" => &["action", "name"],
        other => {
            return Err(format!(
                "portable_device_transfer: unknown action {other:?}; use {}",
                ACTIONS.join(", ")
            ))
        }
    })
}

fn action_of(fields: &BTreeMap<String, Json>) -> String {
    fields
        .get("action")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("scan")
        .to_ascii_lowercase()
}

fn check_choice(key: &str, value: &Json, allowed: &[&str]) -> R<String> {
    let text = value
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("The portable transfer {key} must be text"))?
        .to_ascii_lowercase();
    if !allowed.contains(&text.as_str()) {
        return Err(format!(
            "portable_device_transfer: unknown {key} {text:?}; use {}",
            allowed.join(", ")
        ));
    }
    Ok(text)
}

fn check_template(key: &str, value: &Json) -> R<String> {
    let text = value
        .as_str()
        .ok_or_else(|| format!("The portable transfer {key} must be text"))?;
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open..].find('}') else {
            return Err(format!(
                "portable_device_transfer: the {key} carries an unterminated brace"
            ));
        };
        let token = rest[open + 1..open + close].trim();
        let lowered = token.to_ascii_lowercase();
        if !TOKENS.contains(&lowered.as_str()) {
            return Err(format!(
                "portable_device_transfer: the {key} carries an unknown token {{{token}}}; use {}",
                TOKENS.join(", ")
            ));
        }
        rest = &rest[open + close + 1..];
    }
    Ok(text.to_owned())
}

fn check_u64(key: &str, value: &Json) -> R<u64> {
    value
        .as_u64()
        .ok_or_else(|| format!("The portable transfer {key} must be a non-negative whole number"))
}

fn check_bool(key: &str, value: &Json) -> R<bool> {
    value
        .as_bool()
        .ok_or_else(|| format!("The portable transfer {key} must be true or false"))
}

fn validate_map(fields: &BTreeMap<String, Json>, defaults: bool) -> R<()> {
    let action = action_of(fields);
    let allowed = allowed_fields_for_action(&action)?;
    for key in fields.keys() {
        let key = key.as_str();
        let known = if defaults {
            OPTIONS.contains(&key)
        } else {
            allowed.contains(&key)
        };
        if !known {
            return Err(format!(
                "Unexpected portable transfer field {key} for {}",
                if defaults {
                    "defaults"
                } else {
                    action.as_str()
                }
            ));
        }
    }
    if let Some(value) = fields.get("format") {
        check_choice("format", value, &FORMATS)?;
    }
    if let Some(value) = fields.get("collision") {
        check_choice("collision", value, &COLLISIONS)?;
    }
    if let Some(value) = fields.get("height") {
        let height = check_u64("height", value)?;
        // `file_convert::ConvertRequest::height` is a 32-bit unsigned integer
        // (`u32`), matching ISO/IEC 14496-12 / Matroska 32-bit picture height.
        if u32::try_from(height).is_err() {
            return Err(
                "portable_device_transfer: the height exceeds the 32-bit unsigned picture height range"
                    .into(),
            );
        }
    }
    if let Some(value) = fields.get("workers") {
        // Any non-negative integer is accepted without an artificial ceiling.
        check_u64("workers", value)?;
    }
    if let Some(value) = fields.get("reserve_bytes") {
        check_u64("reserve_bytes", value)?;
    }
    if let Some(value) = fields.get("folder_template") {
        check_template("folder_template", value)?;
    }
    if let Some(value) = fields.get("file_template") {
        check_template("file_template", value)?;
    }
    for key in ["include_subtitles", "include_artwork", "verify", "restart"] {
        if let Some(value) = fields.get(key) {
            check_bool(key, value)?;
        }
    }
    for key in [
        "destination",
        "playlist",
        "collection",
        "profile",
        "name",
        "root",
    ] {
        if let Some(value) = fields.get(key) {
            if !value.is_null() && !value.as_str().is_some_and(|text| !text.trim().is_empty()) {
                return Err(format!(
                    "The portable transfer {key} must be a non-empty path or name"
                ));
            }
        }
    }
    if let Some(value) = fields.get("items") {
        let items = value
            .as_array()
            .ok_or("The portable transfer items must be an array of paths or titles")?;
        if items.is_empty() {
            return Err("portable_device_transfer: the items carry no selection".into());
        }
        for item in items {
            if !item.as_str().is_some_and(|text| !text.trim().is_empty()) {
                return Err("The portable transfer items must be paths or titles".into());
            }
        }
    }
    Ok(())
}

/// Validates one JSON-encoded request or saved default document.
pub fn validate_json(text: &str, defaults: bool) -> R<()> {
    let parsed = JsonParser::parse(text)?;
    let object = parsed
        .as_object()
        .ok_or("portable_device_transfer: the request must be an object")?;
    validate_map(object, defaults)
}

fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) || disc_os_ffi::fs::shutdown_requested()
}

fn check(cancel: Option<&AtomicBool>) -> R<()> {
    if cancelled(cancel) {
        Err("portable_device_transfer: cancelled".into())
    } else {
        Ok(())
    }
}

/// The library root a request reads: the named root, or the configured movie
/// folder.
fn resolve_root(input: &Json) -> R<PathBuf> {
    let named = input
        .get("root")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let root = match named {
        Some(root) => PathBuf::from(root),
        None => {
            let configured = engine_cli::runtime_settings()
                .ok()
                .and_then(|settings| settings.get_text("disc.movie_folder").ok())
                .map(|text| text.trim().to_owned())
                .filter(|text| !text.is_empty());
            match configured {
                Some(folder) => PathBuf::from(folder),
                None => {
                    return Err(
                        "portable_device_transfer: name the library root or configure disc.movie_folder".into()
                    )
                }
            }
        }
    };
    if !root.is_dir() {
        return Err(format!(
            "portable_device_transfer: the library root {} is not a folder",
            root.display()
        ));
    }
    Ok(root)
}

/// The free bytes the platform query reports for an existing path.
fn probe_free_bytes(path: &Path) -> Option<R<u64>> {
    #[cfg(windows)]
    {
        disc_os_ffi::fs::available_disk_bytes(path).map(Ok)
    }
    #[cfg(not(windows))]
    {
        Some(disc_os_ffi::fs::available_disk_bytes(path))
    }
}

/// The free bytes of the volume that holds `path`, walking up to the nearest
/// ancestor the platform can report so a destination that does not exist yet
/// still reads.
fn free_bytes(path: &Path) -> R<u64> {
    let mut current = path.to_path_buf();
    let mut last: Option<String> = None;
    loop {
        match probe_free_bytes(&current) {
            Some(Ok(free)) => return Ok(free),
            Some(Err(error)) => last = Some(error),
            None => {}
        }
        if !current.pop() {
            return Err(last.unwrap_or_else(|| {
                format!(
                    "portable_device_transfer: the volume holding {} could not be read",
                    path.display()
                )
            }));
        }
    }
}

/// The free bytes a destination report carries, or null when the volume
/// cannot be read.
fn free_option(path: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        disc_os_ffi::fs::available_disk_bytes(path)
    }
    #[cfg(not(windows))]
    {
        disc_os_ffi::fs::available_disk_bytes(path).ok()
    }
}

/// Resolves the streaming I/O buffer size from the active memory budget policy.
fn io_buffer_bytes() -> usize {
    let policy = memory_budget::shared_policy();
    let bytes = memory_budget::shared_io_chunk_bytes()
        .unwrap_or_else(|| memory_budget::delivery_chunk_bytes(&policy, DEFAULT_IO_CHUNK_BYTES));
    if bytes == 0 {
        DEFAULT_IO_CHUNK_BYTES
    } else {
        bytes
    }
}

// ---------------------------------------------------------------------------
// Destination scan
// ---------------------------------------------------------------------------

/// One connected or mounted portable, removable, or network destination.
struct Destination {
    path: PathBuf,
    kind: String,
    filesystem: String,
    device: String,
}

#[cfg(target_os = "linux")]
fn is_pseudo_filesystem(kind: &str) -> bool {
    matches!(
        kind,
        "proc"
            | "sysfs"
            | "devpts"
            | "devtmpfs"
            | "tmpfs"
            | "cgroup"
            | "cgroup2"
            | "pstore"
            | "bpf"
            | "tracefs"
            | "debugfs"
            | "securityfs"
            | "configfs"
            | "fusectl"
            | "hugetlbfs"
            | "mqueue"
            | "binfmt_misc"
            | "autofs"
            | "efivarfs"
            | "ramfs"
            | "squashfs"
            | "overlay"
            | "nsfs"
            | "rpc_pipefs"
            | "fuse.portal"
            | "fuse.lxcfs"
    )
}

/// Network filesystems recognized as mounted network shares.
#[cfg(target_os = "linux")]
fn network_filesystem(kind: &str) -> bool {
    matches!(
        kind,
        "nfs"
            | "nfs4"
            | "cifs"
            | "smb3"
            | "smb2"
            | "9p"
            | "sshfs"
            | "fuse.sshfs"
            | "webdav"
            | "davfs2"
            | "afc"
            | "afpfsfs"
    )
}

/// Phone and media-transfer (MTP/PTP/GVFS/iOS) filesystems.
#[cfg(target_os = "linux")]
fn phone_filesystem(kind: &str) -> bool {
    matches!(
        kind,
        "fuse.gvfsd-fuse"
            | "gvfsd-fuse"
            | "fuse.jmtpfs"
            | "fuse.simple-mtpfs"
            | "fuse.mtpfs"
            | "fuse.android-file-transfer"
            | "fuse.ifuse"
    )
}

/// Filesystems commonly formatted on removable storage media (FAT, exFAT,
/// NTFS, UDF, HFS+, APFS). Generic Linux root filesystems (`ext4`, `xfs`,
/// `btrfs`, `f2fs`) are only included when backed by a removable/USB/MMC
/// device or mounted under a removable-media mount hierarchy.
#[cfg(target_os = "linux")]
fn removable_media_filesystem(kind: &str) -> bool {
    matches!(
        kind,
        "vfat"
            | "msdos"
            | "exfat"
            | "ntfs"
            | "ntfs3"
            | "fuseblk"
            | "udf"
            | "hfs"
            | "hfsplus"
            | "apfs"
    )
}

#[cfg(target_os = "linux")]
fn under_mount(point: &Path, roots: &[&str]) -> bool {
    roots
        .iter()
        .any(|root| point.strip_prefix(Path::new(root)).is_ok() && point != Path::new(root))
}

/// Returns true for fixed operating-system mount points (such as `/` and
/// `/boot/efi`) that must never be classified as portable transfer devices.
#[cfg(target_os = "linux")]
fn is_fixed_system_mount(point: &Path) -> bool {
    let text = point.to_string_lossy();
    if matches!(
        text.as_ref(),
        "/" | "/boot"
            | "/boot/efi"
            | "/efi"
            | "/home"
            | "/var"
            | "/usr"
            | "/tmp"
            | "/etc"
            | "/opt"
            | "/srv"
            | "/root"
            | "/nix"
            | "/snap"
            | "/var/snap"
            | "/proc"
            | "/sys"
            | "/dev"
            | "/run"
    ) {
        return true;
    }
    if under_mount(
        point,
        &[
            "/boot",
            "/efi",
            "/proc",
            "/sys",
            "/dev",
            "/snap",
            "/var/snap",
            "/var/lib",
            "/usr",
            "/etc",
            "/nix",
        ],
    ) {
        return true;
    }
    // Under /run, only /run/media/... and /run/user/<uid>/gvfs/... hold
    // connected removable or portable devices.
    if under_mount(point, &["/run"])
        && !under_mount(point, &["/run/media"])
        && !is_gvfs_mount(point)
    {
        return true;
    }
    false
}

#[cfg(target_os = "linux")]
fn is_gvfs_mount(point: &Path) -> bool {
    let mut parts = point.components().map(|c| c.as_os_str().to_string_lossy());
    matches!(
        (
            parts.next().as_deref(),
            parts.next().as_deref(),
            parts.next().as_deref(),
            parts.next(),
            parts.next().as_deref(),
        ),
        (Some("/"), Some("run"), Some("user"), Some(_), Some("gvfs"))
    )
}

/// Decodes octal escape sequences from Linux `/proc/mounts` (per `proc(5)` /
/// `getmntent(3)`, e.g. `\040` for space).
#[cfg(target_os = "linux")]
fn unescape_proc_mount_field(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\'
            && i + 3 < bytes.len()
            && (b'0'..=b'7').contains(&bytes[i + 1])
            && (b'0'..=b'7').contains(&bytes[i + 2])
            && (b'0'..=b'7').contains(&bytes[i + 3])
        {
            let val =
                ((bytes[i + 1] - b'0') << 6) | ((bytes[i + 2] - b'0') << 3) | (bytes[i + 3] - b'0');
            out.push(val);
            i += 4;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Pure Linux mount classifier used by `scan_destinations` and unit tests.
/// Excludes pseudo filesystems and fixed system mounts (`/`, `/boot/efi`,
/// `/home`, etc.), classifying only connected network shares, phone/MTP
/// mounts, removable/USB/MMC block devices, and removable media mounted under
/// `/media`, `/run/media`, or `/mnt`.
#[cfg(target_os = "linux")]
fn classify_linux_mount(
    point: &Path,
    kind: &str,
    on_removable_device: bool,
) -> Option<&'static str> {
    if is_pseudo_filesystem(kind) || is_fixed_system_mount(point) {
        return None;
    }
    if network_filesystem(kind) {
        return Some("network");
    }
    if phone_filesystem(kind) || is_gvfs_mount(point) {
        return Some("portable");
    }
    if on_removable_device {
        return Some("removable");
    }
    if under_mount(point, &["/media", "/run/media", "/mnt"]) && removable_media_filesystem(kind) {
        return Some("removable");
    }
    None
}

/// Checks Linux sysfs (`/sys/class/block/<dev>`) per Linux kernel
/// `Documentation/ABI/testing/sysfs-block` to determine whether `device` (or
/// its parent disk for partitions such as `/dev/sdb1` or `/dev/mmcblk0p1`) is
/// marked `removable == 1` or attached via a USB or MMC/SD bus.
#[cfg(target_os = "linux")]
fn is_linux_removable_block_device(device: &str) -> bool {
    if !device.starts_with("/dev/") {
        return false;
    }
    let resolved = fs::canonicalize(device).unwrap_or_else(|_| PathBuf::from(device));
    let Some(leaf) = resolved.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let sys_entry = PathBuf::from("/sys/class/block").join(leaf);
    let check_removable_flag = |dir: &Path| {
        fs::read_to_string(dir.join("removable"))
            .map(|text| text.trim() == "1")
            .unwrap_or(false)
    };
    if check_removable_flag(&sys_entry) {
        return true;
    }
    if let Ok(canon) = fs::canonicalize(&sys_entry) {
        let canon_text = canon.to_string_lossy();
        if canon_text.contains("/usb") || canon_text.contains("/mmc") {
            return true;
        }
        // For partition nodes (e.g. .../sdb/sdb1), check the parent disk's removable flag.
        if sys_entry.join("partition").exists() {
            if let Some(parent) = canon.parent() {
                if check_removable_flag(parent) {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn scan_destinations() -> Vec<Destination> {
    let mut found: Vec<Destination> = Vec::new();
    let Ok(mounts) = fs::read_to_string("/proc/mounts") else {
        return found;
    };
    for line in mounts.lines() {
        let mut parts = line.split_whitespace();
        let (Some(raw_device), Some(raw_point), Some(kind)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let device = unescape_proc_mount_field(raw_device);
        let point = PathBuf::from(unescape_proc_mount_field(raw_point));
        let on_removable = is_linux_removable_block_device(&device);
        let Some(kind_name) = classify_linux_mount(&point, kind, on_removable) else {
            continue;
        };
        found.push(Destination {
            path: point,
            kind: kind_name.to_owned(),
            filesystem: kind.to_owned(),
            device,
        });
    }
    found.sort_by(|left, right| left.path.cmp(&right.path));
    found
}

#[cfg(target_os = "macos")]
fn scan_destinations() -> Vec<Destination> {
    let mut found = Vec::new();
    if let Ok(volumes) = fs::read_dir("/Volumes") {
        for entry in volumes.filter_map(Result::ok) {
            let path = entry.path();
            // Skip the macOS root-volume symlink (e.g. `/Volumes/Macintosh HD -> /`).
            if fs::read_link(&path).is_ok_and(|target| target == Path::new("/")) {
                continue;
            }
            if path.is_dir() {
                found.push(Destination {
                    path,
                    kind: "removable".to_owned(),
                    filesystem: String::new(),
                    device: String::new(),
                });
            }
        }
    }
    found.sort_by(|left, right| left.path.cmp(&right.path));
    found
}

#[cfg(windows)]
fn scan_destinations() -> Vec<Destination> {
    // Uses Win32 Volume Management (FindFirstVolumeW / GetVolumePathNamesForVolumeNameW
    // + IOCTL_STORAGE_QUERY_PROPERTY), GetLogicalDrives + GetDriveTypeW, and WNet
    // (WNetOpenEnumW / WNetEnumResourceW RESOURCE_CONNECTED) to discover drive-letter
    // removable drives, folder-mounted removable/portable volumes, mapped network
    // drives, and unmapped connected UNC shares while excluding fixed OS volumes.
    let mut found: Vec<Destination> = disc_os_ffi::drives::enumerate_transfer_drives()
        .into_iter()
        .map(|drive| Destination {
            path: drive.root,
            kind: drive.kind.to_owned(),
            filesystem: drive.filesystem,
            device: drive.device,
        })
        .collect();
    found.sort_by(|left, right| left.path.cmp(&right.path));
    found
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn scan_destinations() -> Vec<Destination> {
    Vec::new()
}

fn destination_json(destination: &Destination) -> Json {
    Json::object(vec![
        ("path", Json::Str(destination.path.display().to_string())),
        ("kind", Json::Str(destination.kind.clone())),
        ("filesystem", Json::Str(destination.filesystem.clone())),
        ("device", Json::Str(destination.device.clone())),
        (
            "free_bytes",
            free_option(&destination.path).map_or(Json::Null, Json::UInt),
        ),
    ])
}

fn scan(input: &Json) -> R<Json> {
    let focused = input
        .get("destination")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    if let Some(focus) = focused {
        let path = PathBuf::from(focus);
        if !path.is_dir() {
            return Err(format!(
                "portable_device_transfer: the destination {} is not a folder",
                path.display()
            ));
        }
        let destination = Destination {
            path,
            kind: "portable".to_owned(),
            filesystem: String::new(),
            device: String::new(),
        };
        return Ok(Json::object(vec![
            ("action", Json::Str("scan".into())),
            (
                "destinations",
                Json::Array(vec![destination_json(&destination)]),
            ),
        ]));
    }
    let destinations = scan_destinations()
        .iter()
        .map(destination_json)
        .collect::<Vec<_>>();
    Ok(Json::object(vec![
        ("action", Json::Str("scan".into())),
        ("destinations", Json::Array(destinations)),
    ]))
}

// ---------------------------------------------------------------------------
// Transfer profiles
// ---------------------------------------------------------------------------

fn profile_store_path() -> PathBuf {
    queue::home().join("transfer-profiles.json")
}

fn read_profiles() -> R<Vec<BTreeMap<String, Json>>> {
    let path = profile_store_path();
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(&path)
        .map_err(|error| format!("portable_device_transfer: the profile store reads: {error}"))?;
    let document = JsonParser::parse(&raw)
        .map_err(|error| format!("portable_device_transfer: the profile store reads: {error}"))?;
    let profiles = document
        .get("profiles")
        .and_then(Json::as_array)
        .cloned()
        .unwrap_or_default();
    let mut out = Vec::new();
    for profile in profiles {
        if let Some(map) = profile.as_object() {
            out.push(map.clone());
        }
    }
    Ok(out)
}

fn write_atomic_json_file(path: &Path, document: &Json, label: &str) -> R<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("portable_device_transfer: {label} writes: {error}"))?;
    }
    let text = document.to_pretty_string();
    let part = unique_part_path(path, path);
    fs::write(&part, text.as_bytes())
        .map_err(|error| format!("portable_device_transfer: {label} writes: {error}"))?;
    if let Err(error) = fs::rename(&part, path) {
        let _ = fs::remove_file(&part);
        return Err(format!("portable_device_transfer: {label} writes: {error}"));
    }
    Ok(())
}

fn write_profiles(profiles: &[BTreeMap<String, Json>]) -> R<()> {
    let path = profile_store_path();
    let document = Json::object(vec![
        (
            "format",
            Json::Str("portable-device-transfer-profiles".into()),
        ),
        (
            "profiles",
            Json::Array(profiles.iter().cloned().map(Json::Object).collect()),
        ),
    ]);
    write_atomic_json_file(&path, &document, "the profile store")
}

fn valid_profile_name(name: &str) -> R<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("portable_device_transfer: the profile name must not be empty".into());
    }
    if trimmed.chars().any(char::is_control) || trimmed.contains('/') || trimmed.contains('\\') {
        return Err(format!(
            "portable_device_transfer: the profile name {trimmed:?} is not usable"
        ));
    }
    Ok(trimmed.to_owned())
}

fn profile_save(input: &Json) -> R<Json> {
    let name = valid_profile_name(
        input
            .get("name")
            .and_then(Json::as_str)
            .ok_or("portable_device_transfer: name the profile")?,
    )?;
    let mut profiles = read_profiles()?;
    let index = profiles.iter().position(|profile| {
        profile
            .get("name")
            .and_then(Json::as_str)
            .is_some_and(|other| other.eq_ignore_ascii_case(&name))
    });
    let mut profile = match index {
        Some(index) => profiles.remove(index),
        None => BTreeMap::new(),
    };
    profile.remove("name");
    for (key, value) in input.as_object().into_iter().flatten() {
        if matches!(
            key.as_str(),
            "action"
                | "name"
                | "items"
                | "playlist"
                | "collection"
                | "profile"
                | "root"
                | "restart"
        ) {
            continue;
        }
        profile.insert(key.clone(), value.clone());
    }
    validate_map(&profile, true)?;
    profile.insert("name".into(), Json::Str(name.clone()));
    profiles.push(profile);
    profiles.sort_by(|left, right| {
        left.get("name")
            .and_then(Json::as_str)
            .unwrap_or_default()
            .cmp(right.get("name").and_then(Json::as_str).unwrap_or_default())
    });
    write_profiles(&profiles)?;
    let saved = profiles
        .iter()
        .find(|profile| {
            profile
                .get("name")
                .and_then(Json::as_str)
                .is_some_and(|other| other.eq_ignore_ascii_case(&name))
        })
        .cloned()
        .unwrap_or_default();
    Ok(Json::object(vec![
        ("action", Json::Str("profile_save".into())),
        ("name", Json::Str(name)),
        ("profile", Json::Object(saved)),
    ]))
}

fn profile_list() -> R<Json> {
    let profiles: Vec<Json> = read_profiles()?.into_iter().map(Json::Object).collect();
    let count = profiles.len() as u64;
    Ok(Json::object(vec![
        ("action", Json::Str("profile_list".into())),
        ("count", Json::UInt(count)),
        ("profiles", Json::Array(profiles)),
    ]))
}

fn profile_delete(input: &Json) -> R<Json> {
    let name = valid_profile_name(
        input
            .get("name")
            .and_then(Json::as_str)
            .ok_or("portable_device_transfer: name the profile")?,
    )?;
    let mut profiles = read_profiles()?;
    let before = profiles.len();
    profiles.retain(|profile| {
        profile
            .get("name")
            .and_then(Json::as_str)
            .is_none_or(|other| !other.eq_ignore_ascii_case(&name))
    });
    if profiles.len() == before {
        return Err(format!(
            "portable_device_transfer: no transfer profile is named {name:?}"
        ));
    }
    write_profiles(&profiles)?;
    Ok(Json::object(vec![
        ("action", Json::Str("profile_delete".into())),
        ("name", Json::Str(name)),
        ("deleted", Json::Bool(true)),
    ]))
}

/// Loads the named profile and reports its fields.
fn load_profile(input: &Json) -> R<Option<BTreeMap<String, Json>>> {
    let named = input
        .get("profile")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let Some(name) = named else {
        return Ok(None);
    };
    let profiles = read_profiles()?;
    profiles
        .into_iter()
        .find(|profile| {
            profile
                .get("name")
                .and_then(Json::as_str)
                .is_some_and(|other| other.eq_ignore_ascii_case(name))
        })
        .map(Some)
        .ok_or_else(|| format!("portable_device_transfer: no transfer profile is named {name:?}"))
}

/// The built-in default document for this operation. The merge layer fills
/// every option with its built-in default before the request reaches here,
/// so a field that still carries its default counts as unset and a named
/// profile may fill it; a field the request changes wins over the profile.
fn built_in_defaults() -> BTreeMap<String, Json> {
    crate::settings_registry::OPERATIONS
        .iter()
        .find(|(name, _, _)| *name == NAME)
        .and_then(|(_, _, defaults)| JsonParser::parse(defaults).ok())
        .and_then(|value| match value {
            Json::Object(map) => Some(map),
            _ => None,
        })
        .unwrap_or_default()
}

/// The profile fills the fields the request leaves unset: a field the request
/// names or changes keeps its own value, a field the request omits, blanks,
/// or leaves at its built-in default takes the saved one.
fn apply_profile(request: &mut BTreeMap<String, Json>, profile: Option<&BTreeMap<String, Json>>) {
    let Some(profile) = profile else {
        return;
    };
    let defaults = built_in_defaults();
    for (key, value) in profile {
        if key == "name" {
            continue;
        }
        let unset = match request.get(key) {
            None | Some(Json::Null) => true,
            Some(existing) => {
                existing.as_str().is_some_and(|text| text.trim().is_empty())
                    || Some(existing) == defaults.get(key)
            }
        };
        if unset {
            request.insert(key.clone(), value.clone());
        }
    }
}

// ---------------------------------------------------------------------------
// Naming, sidecars, and selection
// ---------------------------------------------------------------------------

/// Sanitizes one rendered path component: ASCII control characters and the
/// characters prohibited by Microsoft FAT32/exFAT/NTFS and POSIX pathnames
/// (`< > : " | ? * / \`) are replaced with whitespace, runs of whitespace
/// collapse, trailing dots are stripped, and an empty/dot component falls back
/// to `fallback`. No arbitrary character truncation is applied.
fn sanitize_component(text: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for ch in text.chars() {
        if ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '|' | '?' | '*' | '/' | '\\') {
            space = true;
            continue;
        }
        if ch.is_whitespace() {
            space = true;
            continue;
        }
        if space && !out.is_empty() {
            out.push(' ');
        }
        space = false;
        out.push(ch);
    }
    let out = out.trim().trim_end_matches('.').to_owned();
    if out.is_empty() || out == "." || out == ".." {
        fallback.to_owned()
    } else {
        out
    }
}

/// Extracts a standalone four-digit ISO 8601-1:2019 calendar year (`YYYY`)
/// delimited by non-alphanumeric boundaries (so resolution tags such as
/// `1080p` or `2160p` are ignored).
fn find_year(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while start + 4 <= bytes.len() {
        if bytes[start].is_ascii_digit()
            && bytes[start + 1].is_ascii_digit()
            && bytes[start + 2].is_ascii_digit()
            && bytes[start + 3].is_ascii_digit()
        {
            let before = if start > 0 { bytes[start - 1] } else { b' ' };
            let after = if start + 4 < bytes.len() {
                bytes[start + 4]
            } else {
                b' '
            };
            if !before.is_ascii_alphanumeric() && !after.is_ascii_alphanumeric() {
                let year = &text[start..start + 4];
                if year != "0000" {
                    return year.to_owned();
                }
            }
        }
        start += 1;
    }
    String::new()
}

/// The metadata one source file carries, read from the library catalog when
/// the catalog holds the file and from the file name otherwise.
struct FileMetadata {
    title: String,
    show: String,
    season: String,
    episode: String,
    year: String,
    artist: String,
}

fn catalog_by_path() -> BTreeMap<PathBuf, library_catalog::CatalogEntry> {
    let mut by_path = BTreeMap::new();
    let config = engine_cli::library_catalog_config();
    let Ok(catalog) = library_catalog::Catalog::open(&config.catalog_dir) else {
        return by_path;
    };
    for entry in catalog.entries().values() {
        let path = PathBuf::from(&entry.path);
        if let Ok(canon) = fs::canonicalize(&path) {
            by_path.insert(canon, entry.clone());
        }
        by_path.insert(path, entry.clone());
    }
    by_path
}

fn metadata_for(
    path: &Path,
    catalog: &BTreeMap<PathBuf, library_catalog::CatalogEntry>,
) -> FileMetadata {
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "media".to_owned());
    let mut metadata = FileMetadata {
        title: stem.clone(),
        show: String::new(),
        season: String::new(),
        episode: String::new(),
        year: find_year(&stem),
        artist: String::new(),
    };
    if let Some(entry) = catalog.get(path) {
        match &entry.title {
            library_catalog::Title::Movie { name, .. } => metadata.title = name.clone(),
            library_catalog::Title::Episode {
                show,
                season,
                episode,
                ..
            } => {
                metadata.title = show.clone();
                metadata.show = show.clone();
                metadata.season = format!("{season:02}");
                metadata.episode = format!("{episode:02}");
            }
        }
    }
    if metadata.show.is_empty() {
        metadata.show = metadata.title.clone();
    }
    if let Some((artist, _)) = stem.split_once(" - ") {
        let artist = artist.trim();
        if !artist.is_empty() {
            metadata.artist = artist.to_owned();
        }
    }
    metadata
}

fn render_template(template: &str, metadata: &FileMetadata) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let Some(close) = rest[open..].find('}') else {
            out.push_str(&rest[open..]);
            rest = "";
            break;
        };
        let token = rest[open + 1..open + close].trim().to_ascii_lowercase();
        let value = match token.as_str() {
            "title" => metadata.title.clone(),
            "show" => metadata.show.clone(),
            "season" => metadata.season.clone(),
            "episode" => metadata.episode.clone(),
            "year" => metadata.year.clone(),
            "artist" => metadata.artist.clone(),
            _ => String::new(),
        };
        out.push_str(&value);
        rest = &rest[open + close + 1..];
    }
    out.push_str(rest);
    out
}

/// One file a transfer publishes.
#[derive(Clone)]
struct PlannedFile {
    source: PathBuf,
    directory: PathBuf,
    name: String,
    target_format: String,
    convert: bool,
    height: u32,
    /// Target PCM bit depth (`16` or `24`) when converting to `.wav` or `.flac`,
    /// preserving source precision; `0` when not applicable.
    bit_depth: u16,
    size: u64,
    sidecar: bool,
}

fn extension_of(path: &Path) -> String {
    path.extension()
        .map(|extension| format!(".{}", extension.to_string_lossy().to_lowercase()))
        .unwrap_or_default()
}

/// Matches a candidate file in the source directory as a subtitle or artwork
/// sidecar for one media file (`source_stem`), returning the destination file
/// name aligned with the rendered media `target_stem`.
fn match_sidecar_name(
    candidate: &Path,
    source_stem_lower: &str,
    target_stem: &str,
    include_subtitles: bool,
    include_artwork: bool,
) -> Option<String> {
    if !candidate.is_file() {
        return None;
    }
    let ext = candidate
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())?;
    let stem = candidate
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())?;
    let stem_lower = stem.to_lowercase();
    if include_subtitles && SUBTITLE_EXTENSIONS.contains(&ext.as_str()) {
        if stem_lower == source_stem_lower {
            return Some(format!("{target_stem}.{ext}"));
        }
        // Language- or flag-qualified sidecars such as `Track.en.srt` keep
        // their qualifier while adopting the renamed media stem.
        let prefix = format!("{source_stem_lower}.");
        if stem_lower.starts_with(&prefix) {
            let qualifier = &stem[source_stem_lower.len()..];
            return Some(format!("{target_stem}{qualifier}.{ext}"));
        }
    }
    if include_artwork && ARTWORK_EXTENSIONS.contains(&ext.as_str()) {
        if stem_lower == source_stem_lower {
            return Some(format!("{target_stem}.{ext}"));
        }
        if ARTWORK_NAMES.contains(&stem_lower.as_str()) {
            return Some(format!("{stem}.{ext}"));
        }
    }
    None
}

/// Ensures `candidate` exists as a regular file and resolves strictly inside
/// `canonical_root`, rejecting absolute or `..`/symlink escapes outside the
/// library root.
fn ensure_file_inside_root(candidate: &Path, canonical_root: &Path, root: &Path) -> R<PathBuf> {
    if !candidate.is_file() {
        return Err(format!(
            "portable_device_transfer: the selected file {} is not a file",
            candidate.display()
        ));
    }
    let canonical = fs::canonicalize(candidate).map_err(|error| {
        format!(
            "portable_device_transfer: {} resolves: {error}",
            candidate.display()
        )
    })?;
    if !canonical.starts_with(canonical_root) {
        return Err(format!(
            "portable_device_transfer: {} is outside the library root {}",
            candidate.display(),
            root.display()
        ));
    }
    Ok(canonical)
}

/// Resolves the selection into canonical source files inside `root`. `items`
/// names paths (relative to `root` or absolute inside it) or catalog titles,
/// `playlist` names a library playlist, and `collection` names a library
/// collection; exactly one of the three is required.
fn resolve_selection(input: &Json, root: &Path) -> R<Vec<PathBuf>> {
    let canonical_root = fs::canonicalize(root).map_err(|error| {
        format!(
            "portable_device_transfer: the library root {} resolves: {error}",
            root.display()
        )
    })?;
    let named_items = input.get("items").and_then(Json::as_array);
    let playlist = input
        .get("playlist")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let collection = input
        .get("collection")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let chosen = [
        named_items.is_some(),
        playlist.is_some(),
        collection.is_some(),
    ]
    .iter()
    .filter(|chosen| **chosen)
    .count();
    if chosen != 1 {
        return Err(
            "portable_device_transfer: name exactly one selection of items, playlist, or collection"
                .into(),
        );
    }
    let catalog = catalog_by_path();
    let mut selected: Vec<PathBuf> = Vec::new();
    if let Some(items) = named_items {
        for item in items {
            let text = item
                .as_str()
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .ok_or("The portable transfer items must be paths or titles")?;
            let direct = PathBuf::from(text);
            if direct.is_absolute() {
                selected.push(ensure_file_inside_root(&direct, &canonical_root, root)?);
                continue;
            }
            let rooted = root.join(text);
            if rooted.is_file() {
                selected.push(ensure_file_inside_root(&rooted, &canonical_root, root)?);
                continue;
            }
            let matched = catalog
                .values()
                .find(|entry| {
                    let title = match &entry.title {
                        library_catalog::Title::Movie { name, .. } => name.clone(),
                        library_catalog::Title::Episode { show, .. } => show.clone(),
                    };
                    title.eq_ignore_ascii_case(text)
                })
                .map(|entry| PathBuf::from(&entry.path));
            match matched {
                Some(path) if path.is_file() => {
                    selected.push(ensure_file_inside_root(&path, &canonical_root, root)?);
                }
                _ => {
                    return Err(format!(
                        "portable_device_transfer: the item {text:?} is neither a file inside the library root nor a catalog title"
                    ))
                }
            }
        }
    } else if let Some(name) = playlist {
        let store = library_playlists::load_store()?;
        let playlist = store
            .playlists
            .iter()
            .find(|playlist| playlist.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| {
                format!("portable_device_transfer: no library playlist is named {name:?}")
            })?;
        for item in &playlist.items {
            let direct = PathBuf::from(item);
            let path = if direct.is_absolute() {
                direct
            } else {
                root.join(item)
            };
            selected.push(ensure_file_inside_root(&path, &canonical_root, root)?);
        }
    } else if let Some(name) = collection {
        let paths = library::collection_item_paths(root, name)?;
        for path in paths {
            selected.push(ensure_file_inside_root(&path, &canonical_root, root)?);
        }
    }
    if selected.is_empty() {
        return Err("portable_device_transfer: the selection carries no media".into());
    }
    let mut seen = BTreeSet::new();
    selected.retain(|path| seen.insert(path.clone()));
    Ok(selected)
}

// ---------------------------------------------------------------------------
// Output size estimation for capacity planning
// ---------------------------------------------------------------------------

struct AudioHeaderSummary {
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    frames: u64,
}

/// Reads sample rate, channel count, effective bit depth, and exact sample
/// frame count from a RIFF WAVE header using the built-in `WAVEFORMATEX` /
/// full `WAVEFORMATEXTENSIBLE` parser (`src/file_convert/pcm.rs`).
fn probe_wav_header(path: &Path) -> Option<AudioHeaderSummary> {
    let info = file_convert::probe_wav_info(path).ok()?;
    Some(AudioHeaderSummary {
        sample_rate: info.sample_rate,
        channels: info.channels,
        bits_per_sample: info.valid_bits,
        frames: info.frames,
    })
}

/// Reads sample rate, channel count, bits per sample, and total interchannel
/// sample frames from a FLAC `STREAMINFO` block (RFC 9639 section 8.2).
fn probe_flac_header(path: &Path) -> Option<AudioHeaderSummary> {
    let mut file = fs::File::open(path).ok()?;
    let mut head = [0u8; 42];
    file.read_exact(&mut head).ok()?;
    if &head[0..4] != b"fLaC" {
        return None;
    }
    let block_type = head[4] & 0x7F;
    let block_len = ((usize::from(head[5]) << 16)
        | (usize::from(head[6]) << 8)
        | usize::from(head[7])) as usize;
    if block_type != 0 || block_len < 34 {
        return None;
    }
    let si = &head[8..42];
    let sample_rate = (u32::from(si[10]) << 12) | (u32::from(si[11]) << 4) | u32::from(si[12] >> 4);
    let channels = u16::from(((si[12] >> 1) & 0x07) + 1);
    let bits_per_sample = u16::from((((si[12] & 1) << 4) | (si[13] >> 4)) + 1);
    let frames = (u64::from(si[13] & 0x0F) << 32)
        | u64::from(u32::from_be_bytes([si[14], si[15], si[16], si[17]]));
    if sample_rate == 0 || channels == 0 || frames == 0 {
        return None;
    }
    Some(AudioHeaderSummary {
        sample_rate,
        channels,
        bits_per_sample,
        frames,
    })
}

/// Resolves the lossless PCM output bit depth (`16` or `24`) for a conversion
/// to `.wav` or `.flac`, preserving source bit depth (R7) within the 16/24-bit
/// signed PCM pipeline (`RFC 9639` frame header sample-size codes `0x04`/`0x06`).
fn resolve_output_bit_depth(source: &Path, target_format: &str, convert: bool) -> u16 {
    if !convert || !matches!(target_format, "wav" | "flac") {
        return 0;
    }
    if let Some(audio) = probe_wav_header(source).or_else(|| probe_flac_header(source)) {
        return if audio.bits_per_sample > 16 { 24 } else { 16 };
    }
    if let Ok(profile) = media_pipeline::profile::profile(source) {
        let codec = profile.audio.to_ascii_lowercase();
        if matches!(
            codec.as_str(),
            "pcm_s24le" | "pcm_s32le" | "pcm_f32le" | "flac" | "aac" | "mp2"
        ) {
            return 24;
        }
    }
    16
}

/// Estimates the published output byte size of one file before transfer so
/// capacity planning reflects the converted target format and preserved bit
/// depth rather than raw input bytes.
fn estimate_output_bytes(
    source: &Path,
    target_format: &str,
    height: u32,
    bit_depth: u16,
    convert: bool,
) -> u64 {
    let source_bytes = fs::metadata(source).map(|m| m.len()).unwrap_or(0);
    if !convert {
        return source_bytes;
    }
    let defaults = file_convert::ConvertRequest::new(source.to_path_buf(), PathBuf::new());
    let effective_bits = if bit_depth > 0 {
        bit_depth
    } else {
        defaults.bit_depth
    };
    let output_bytes_per_sample = u64::from(effective_bits / 8);
    let audio_header = probe_wav_header(source).or_else(|| probe_flac_header(source));
    let container_profile = if audio_header.is_none() {
        media_pipeline::profile::profile(source).ok()
    } else {
        None
    };

    match target_format {
        "wav" => {
            if let Some(audio) = audio_header {
                let pcm_bytes = audio
                    .frames
                    .saturating_mul(u64::from(audio.channels))
                    .saturating_mul(output_bytes_per_sample);
                return WAV_PCM_HEADER_BYTES.saturating_add(pcm_bytes);
            }
            if let Some(profile) = container_profile {
                if let Some(duration) = profile.duration.filter(|d| d.is_finite() && *d > 0.0) {
                    // AES3 / ITU-R BS.646 48 kHz stereo PCM fallback when a
                    // container reports duration without an explicit audio header.
                    let frames = (duration * BROADCAST_PCM_FALLBACK_RATE_HZ).ceil() as u64;
                    let pcm_bytes = frames
                        .saturating_mul(2)
                        .saturating_mul(output_bytes_per_sample);
                    return WAV_PCM_HEADER_BYTES.saturating_add(pcm_bytes);
                }
            }
            source_bytes
        }
        "flac" => {
            if let Some(audio) = audio_header {
                // Worst-case lossless upper bound (incompressible signal with
                // VERBATIM subframes) guarantees capacity planning never
                // under-provisions a lossless FLAC export.
                let pcm_bytes = audio
                    .frames
                    .saturating_mul(u64::from(audio.channels))
                    .saturating_mul(output_bytes_per_sample);
                let blocks = audio.frames.div_ceil(FLAC_DEFAULT_BLOCK_SAMPLES);
                let per_frame_overhead = FLAC_FRAME_HEADER_MAX_BYTES
                    + FLAC_FRAME_FOOTER_BYTES
                    + u64::from(audio.channels);
                return FLAC_STREAMINFO_PREFIX_BYTES
                    .saturating_add(pcm_bytes)
                    .saturating_add(blocks.saturating_mul(per_frame_overhead));
            }
            if let Some(profile) = container_profile {
                if let Some(duration) = profile.duration.filter(|d| d.is_finite() && *d > 0.0) {
                    let frames = (duration * BROADCAST_PCM_FALLBACK_RATE_HZ).ceil() as u64;
                    let pcm_bytes = frames
                        .saturating_mul(2)
                        .saturating_mul(output_bytes_per_sample);
                    let blocks = frames.div_ceil(FLAC_DEFAULT_BLOCK_SAMPLES);
                    let per_frame_overhead =
                        FLAC_FRAME_HEADER_MAX_BYTES + FLAC_FRAME_FOOTER_BYTES + 2;
                    return FLAC_STREAMINFO_PREFIX_BYTES
                        .saturating_add(pcm_bytes)
                        .saturating_add(blocks.saturating_mul(per_frame_overhead));
                }
            }
            source_bytes
        }
        "m4a" => {
            let duration_and_frames = audio_header
                .as_ref()
                .map(|a| (a.frames as f64 / f64::from(a.sample_rate), a.frames))
                .or_else(|| {
                    container_profile.as_ref().and_then(|p| {
                        p.duration
                            .filter(|d| d.is_finite() && *d > 0.0)
                            .map(|d| (d, (d * BROADCAST_PCM_FALLBACK_RATE_HZ).ceil() as u64))
                    })
                });
            if let Some((duration, samples)) = duration_and_frames {
                let payload = (duration * f64::from(defaults.audio_bitrate_kbps) * 1000.0 / 8.0)
                    .ceil() as u64;
                let aac_frames = samples.div_ceil(AAC_LC_FRAME_SAMPLES);
                // ISO/IEC 14496-12 sections 8.7.3.2 (`stsz`, 4 bytes/sample) and
                // 8.7.5 (`stco`, 4 bytes/chunk) = 8 bytes per AAC access unit.
                return payload.saturating_add(aac_frames.saturating_mul(8));
            }
            source_bytes
        }
        "ac3" => {
            let duration_and_ch = audio_header
                .as_ref()
                .map(|a| (a.frames as f64 / f64::from(a.sample_rate), a.channels))
                .or_else(|| {
                    container_profile.as_ref().and_then(|p| {
                        p.duration
                            .filter(|d| d.is_finite() && *d > 0.0)
                            .map(|d| (d, 2u16))
                    })
                });
            if let Some((duration, channels)) = duration_and_ch {
                let kbps = media_pipeline::ac3::resolve_bitrate_kbps(
                    usize::from(channels),
                    defaults.audio_bitrate_kbps,
                );
                return (duration * f64::from(kbps) * 1000.0 / 8.0).ceil() as u64;
            }
            source_bytes
        }
        "mp4" | "mov" | "mkv" => {
            if let Some(profile) = container_profile {
                if let Some(duration) = profile.duration.filter(|d| d.is_finite() && *d > 0.0) {
                    if profile.width > 0 && profile.height > 0 {
                        // Match `delivery_profiles::PlaybackProfile::target_height`
                        // tiers (ITU-R BT.709 / SMPTE ST 296 720p Portable,
                        // ITU-R BT.709 / SMPTE ST 274 1080p Living Room,
                        // ITU-R BT.2020 / SMPTE ST 2036-1 2160p Home Theater,
                        // and source height Archival Master).
                        let delivery = if height > 0 && height <= 720 {
                            delivery_profiles::PlaybackProfile::Portable
                        } else if height > 0 && height <= 1080 {
                            delivery_profiles::PlaybackProfile::LivingRoom1080p
                        } else if height > 0 && height <= 2160 {
                            delivery_profiles::PlaybackProfile::HomeTheater4kHdr
                        } else {
                            delivery_profiles::PlaybackProfile::ArchivalMaster
                        };
                        if let Ok(plan) = delivery.select(&profile, profile.audio_tracks as u32) {
                            if let Ok(est) = plan.estimate(duration) {
                                if est.total_bytes > 0 {
                                    return est.total_bytes;
                                }
                            }
                        }
                    }
                }
            }
            source_bytes
        }
        _ => source_bytes,
    }
}

/// The resolved settings one transfer run reads, with the named profile
/// already applied.
struct ResolvedTransfer {
    root: PathBuf,
    destination: PathBuf,
    files: Vec<PlannedFile>,
    warnings: Vec<String>,
    format: String,
    collision: String,
    verify: bool,
    reserve_bytes: u64,
    workers: u64,
    restart: bool,
}

fn merged_field<'a>(merged: &'a BTreeMap<String, Json>, key: &str) -> Option<&'a Json> {
    merged
        .get(key)
        .filter(|value| !value.is_null())
        .filter(|value| !matches!(value, Json::Str(text) if text.trim().is_empty()))
}

/// Builds the plan: the resolved destination, the layout, the conversions,
/// output size estimates, and the sidecars for one selection.
fn build_plan(input: &Json) -> R<ResolvedTransfer> {
    let root = resolve_root(input)?;
    let selection = resolve_selection(input, &root)?;
    let profile = load_profile(input)?;
    let mut merged = input.as_object().cloned().unwrap_or_default();
    apply_profile(&mut merged, profile.as_ref());
    let destination = merged_field(&merged, "destination")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("portable_device_transfer: name the transfer destination")?;
    let destination = PathBuf::from(destination);
    let format = merged_field(&merged, "format")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("source")
        .to_ascii_lowercase();
    if !FORMATS.contains(&format.as_str()) {
        return Err(format!(
            "portable_device_transfer: unknown format {format:?}; use {}",
            FORMATS.join(", ")
        ));
    }
    let height_raw = merged_field(&merged, "height")
        .and_then(Json::as_u64)
        .unwrap_or(0);
    let height = u32::try_from(height_raw).map_err(|_| {
        "portable_device_transfer: the height exceeds the 32-bit unsigned picture height range"
            .to_owned()
    })?;
    let folder_template = merged_field(&merged, "folder_template")
        .and_then(Json::as_str)
        .unwrap_or("{title}")
        .to_owned();
    let file_template = merged_field(&merged, "file_template")
        .and_then(Json::as_str)
        .unwrap_or("{title}")
        .to_owned();
    let include_subtitles = merged_field(&merged, "include_subtitles")
        .and_then(Json::as_bool)
        .unwrap_or(true);
    let include_artwork = merged_field(&merged, "include_artwork")
        .and_then(Json::as_bool)
        .unwrap_or(true);
    let collision = merged_field(&merged, "collision")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("rename")
        .to_ascii_lowercase();
    if !COLLISIONS.contains(&collision.as_str()) {
        return Err(format!(
            "portable_device_transfer: unknown collision {collision:?}; use {}",
            COLLISIONS.join(", ")
        ));
    }
    let verify = merged_field(&merged, "verify")
        .and_then(Json::as_bool)
        .unwrap_or(true);
    let reserve_bytes = merged_field(&merged, "reserve_bytes")
        .and_then(Json::as_u64)
        .unwrap_or(0);
    let workers = merged_field(&merged, "workers")
        .and_then(Json::as_u64)
        .unwrap_or(0);
    let restart = merged_field(&merged, "restart")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let catalog = catalog_by_path();
    let mut files: Vec<PlannedFile> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut seen_sidecars: BTreeSet<(PathBuf, PathBuf)> = BTreeSet::new();

    for source in &selection {
        let metadata = metadata_for(source, &catalog);
        let directory = {
            let rendered = render_template(&folder_template, &metadata);
            let mut dir = destination.clone();
            for segment in rendered.split(['/', '\\']) {
                let trimmed = segment.trim();
                if trimmed.is_empty() {
                    continue;
                }
                dir.push(sanitize_component(trimmed, "media"));
            }
            dir
        };
        let source_extension = source
            .extension()
            .map(|extension| extension.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let convert = format != "source" && source_extension != format;
        let stem = sanitize_component(&render_template(&file_template, &metadata), "media");
        let name = format!(
            "{stem}{}",
            if format == "source" {
                extension_of(source)
            } else {
                format!(".{format}")
            }
        );
        let bit_depth = resolve_output_bit_depth(source, &format, convert);
        let size = estimate_output_bytes(source, &format, height, bit_depth, convert);
        files.push(PlannedFile {
            source: source.clone(),
            directory: directory.clone(),
            name,
            target_format: format.clone(),
            convert,
            height,
            bit_depth,
            size,
            sidecar: false,
        });
        let source_stem_lower = source
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if let Some(parent) = source.parent() {
            if let Ok(entries) = fs::read_dir(parent) {
                let mut candidates: Vec<PathBuf> =
                    entries.filter_map(Result::ok).map(|e| e.path()).collect();
                candidates.sort();
                for path in candidates {
                    let Some(sidecar_name) = match_sidecar_name(
                        &path,
                        &source_stem_lower,
                        &stem,
                        include_subtitles,
                        include_artwork,
                    ) else {
                        continue;
                    };
                    let key = (directory.join(&sidecar_name), path.clone());
                    if !seen_sidecars.insert(key) {
                        continue;
                    }
                    let sidecar_size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                    files.push(PlannedFile {
                        source: path,
                        directory: directory.clone(),
                        name: sidecar_name,
                        target_format: "source".into(),
                        convert: false,
                        height: 0,
                        bit_depth: 0,
                        size: sidecar_size,
                        sidecar: true,
                    });
                }
            }
        }
    }
    if files.is_empty() {
        warnings.push("portable_device_transfer: the selection carries no media to publish".into());
    }
    Ok(ResolvedTransfer {
        root,
        destination,
        files,
        warnings,
        format,
        collision,
        verify,
        reserve_bytes,
        workers,
        restart,
    })
}

// ---------------------------------------------------------------------------
// Unbounded, sequence-free collision and part-file naming
// ---------------------------------------------------------------------------

/// Formats Unix epoch seconds as a portable UTC date-time stamp
/// (`YYYY-MM-DD_HH-MM-SSZ`, ISO 8601 date/time with portable hyphens for
/// FAT32/exFAT/NTFS compatibility) using Howard Hinnant's Euclidean civil-date
/// algorithm.
fn utc_timestamp_label(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!("{year:04}-{month:02}-{day:02}_{hour:02}-{minute:02}-{second:02}Z")
}

/// Generates an unbounded, sequence-free sibling path when `path` is already
/// occupied on disk or in `taken`.
///
/// The primary candidate carries the UTC date-time stamp
/// (`{stem} - YYYY-MM-DD_HH-MM-SSZ{ext}`). If that name is also occupied,
/// subsequent candidates append a non-digit alphabetic tag derived from an
/// unbounded SHA-256 chain so there is no fixed suffix ceiling and no
/// sequence or version numbers in the resulting file name.
fn unique_path(path: &Path, taken: &BTreeSet<PathBuf>, source: &Path) -> PathBuf {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "media".to_owned());
    let extension = path
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy()))
        .unwrap_or_default();
    let stamp = utc_timestamp_label(now_unix());
    let first = path.with_file_name(format!("{stem} - {stamp}{extension}"));
    if !first.exists() && !taken.contains(&first) {
        return first;
    }
    let mut seed = Sha256::new();
    seed.update(path.to_string_lossy().as_bytes());
    seed.update(b"\0");
    seed.update(source.to_string_lossy().as_bytes());
    seed.update(b"\0");
    seed.update(&now_unix_nanos().to_le_bytes());
    let mut digest = seed.finalize();
    loop {
        let tag = digest_tag(&digest);
        let candidate = path.with_file_name(format!("{stem} - {stamp}-{tag}{extension}"));
        if !candidate.exists() && !taken.contains(&candidate) {
            return candidate;
        }
        digest = sha256_bytes(&digest);
    }
}

/// Generates a hidden temporary part path in the same directory as `final_path`
/// carrying the real target extension so the converter detects the target
/// codec. Uses a non-digit SHA-256 tag (no sequence numbers) and checks for
/// occupancy in an unbounded loop.
fn unique_part_path(final_path: &Path, source: &Path) -> PathBuf {
    let stem = final_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "media".to_owned());
    let extension = final_path
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy()))
        .unwrap_or_default();
    let mut seed = Sha256::new();
    seed.update(&std::process::id().to_le_bytes());
    seed.update(&now_unix_nanos().to_le_bytes());
    seed.update(final_path.to_string_lossy().as_bytes());
    seed.update(b"\0");
    seed.update(source.to_string_lossy().as_bytes());
    let mut digest = seed.finalize();
    loop {
        let tag = digest_tag(&digest);
        let candidate = final_path.with_file_name(format!(".{stem}.part-{tag}{extension}"));
        if !candidate.exists() {
            return candidate;
        }
        digest = sha256_bytes(&digest);
    }
}

fn plan(input: &Json) -> R<Json> {
    let ResolvedTransfer {
        root,
        destination,
        files,
        mut warnings,
        format,
        collision,
        verify,
        reserve_bytes,
        ..
    } = build_plan(input)?;
    let mut taken: BTreeSet<PathBuf> = BTreeSet::new();
    let mut entries: Vec<Json> = Vec::new();
    let mut required = 0u64;
    let mut skipped = 0u64;
    let mut planned = 0u64;
    for entry in &files {
        let mut final_path = entry.directory.join(&entry.name);
        let state_collision = collision.as_str();
        let mut skip = false;
        match collision.as_str() {
            "skip" => {
                if final_path.exists() || taken.contains(&final_path) {
                    skip = true;
                }
            }
            "fail" => {}
            "overwrite" => {}
            "rename" | _ => {
                if taken.contains(&final_path) || final_path.exists() {
                    final_path = unique_path(&final_path, &taken, &entry.source);
                }
            }
        }
        taken.insert(final_path.clone());
        if skip {
            skipped += 1;
        } else {
            planned += 1;
            required = required.saturating_add(entry.size);
        }
        entries.push(Json::object(vec![
            ("source", Json::Str(entry.source.display().to_string())),
            ("destination", Json::Str(final_path.display().to_string())),
            (
                "action",
                Json::Str(if entry.convert { "convert" } else { "copy" }.into()),
            ),
            ("sidecar", Json::Bool(entry.sidecar)),
            ("size_bytes", Json::UInt(entry.size)),
            ("collision", Json::Str(state_collision.into())),
            (
                "status",
                Json::Str(if skip { "skipped" } else { "planned" }.into()),
            ),
        ]));
    }
    let free = free_bytes(&destination)?;
    let verdict = delivery_profiles::space_check(required, free, reserve_bytes)?;
    if !verdict.fits {
        warnings.push(format!(
            "portable_device_transfer: the destination is short by {} bytes",
            verdict.shortfall_bytes
        ));
    }
    if let Err(issue) = check_destination_available(&destination, None) {
        warnings.push(issue);
    }
    Ok(Json::object(vec![
        ("action", Json::Str("plan".into())),
        ("root", Json::Str(root.display().to_string())),
        ("destination", Json::Str(destination.display().to_string())),
        ("format", Json::Str(format)),
        ("verify", Json::Bool(verify)),
        ("collision", Json::Str(collision)),
        ("files", Json::Array(entries)),
        (
            "totals",
            Json::object(vec![
                ("files", Json::UInt(files.len() as u64)),
                ("planned", Json::UInt(planned)),
                ("skipped", Json::UInt(skipped)),
                ("required_bytes", Json::UInt(required)),
            ]),
        ),
        (
            "capacity",
            Json::object(vec![
                ("required_bytes", Json::UInt(verdict.required_bytes)),
                ("free_bytes", Json::UInt(verdict.free_bytes)),
                ("reserve_bytes", Json::UInt(verdict.reserve_bytes)),
                ("fits", Json::Bool(verdict.fits)),
                ("shortfall_bytes", Json::UInt(verdict.shortfall_bytes)),
            ]),
        ),
        (
            "warnings",
            Json::Array(warnings.into_iter().map(Json::Str).collect()),
        ),
    ]))
}

// ---------------------------------------------------------------------------
// Transfer state
// ---------------------------------------------------------------------------

fn state_path() -> PathBuf {
    queue::home().join("transfer-state.json")
}

fn read_state() -> Option<Json> {
    let path = state_path();
    let text = fs::read_to_string(&path).ok()?;
    JsonParser::parse(&text).ok()
}

fn write_state(state: &Json) -> R<()> {
    let path = state_path();
    write_atomic_json_file(&path, state, "the transfer state")
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or_default()
}

fn now_unix_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or_default()
}

fn source_fingerprint(path: &Path) -> (u64, u64) {
    let Ok(meta) = fs::metadata(path) else {
        return (0, 0);
    };
    let size = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| {
            d.as_secs()
                .saturating_mul(1_000_000_000)
                .saturating_add(u64::from(d.subsec_nanos()))
        })
        .unwrap_or(0);
    (size, mtime_ns)
}

fn status() -> R<Json> {
    let state = read_state();
    Ok(Json::object(vec![
        ("action", Json::Str("status".into())),
        ("state", state.unwrap_or(Json::Null)),
    ]))
}

// ---------------------------------------------------------------------------
// Copy, convert, verify, publish
// ---------------------------------------------------------------------------

fn digest_of(path: &Path) -> R<String> {
    let mut file = fs::File::open(path).map_err(|error| {
        format!(
            "portable_device_transfer: {} opens: {error}",
            path.display()
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; io_buffer_bytes()];
    loop {
        let read = file.read(&mut buffer).map_err(|error| {
            format!(
                "portable_device_transfer: {} reads: {error}",
                path.display()
            )
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher.finalize_hex())
}

/// Validates that a converted media file parses and decodes cleanly through
/// the product's built-in format readers and codecs before publication, and
/// preserves the expected PCM bit depth when converting to WAV or FLAC.
fn verify_converted_media(path: &Path, target_format: &str, expected_bit_depth: u16) -> R<()> {
    let len = fs::metadata(path)
        .map_err(|error| {
            format!(
                "portable_device_transfer: {} metadata reads: {error}",
                path.display()
            )
        })?
        .len();
    if len == 0 {
        return Err(format!(
            "portable_device_transfer: converted output {} is empty",
            path.display()
        ));
    }
    match target_format {
        "wav" => {
            let (rate, channels, bits, samples) =
                file_convert::read_wav(path).map_err(|error| {
                    format!(
                        "portable_device_transfer: converted WAV {} fails verification: {error}",
                        path.display()
                    )
                })?;
            if rate == 0 || channels == 0 || samples.is_empty() {
                return Err(format!(
                    "portable_device_transfer: converted WAV {} carries no audio samples",
                    path.display()
                ));
            }
            if expected_bit_depth > 0 && bits != expected_bit_depth {
                return Err(format!(
                    "portable_device_transfer: converted WAV {} has {bits}-bit PCM instead of expected {expected_bit_depth}-bit",
                    path.display()
                ));
            }
        }
        "flac" => {
            let bytes = fs::read(path).map_err(|error| {
                format!(
                    "portable_device_transfer: converted FLAC {} reads: {error}",
                    path.display()
                )
            })?;
            let (rate, channels, bits, samples) =
                file_convert::decode_flac(&bytes).map_err(|error| {
                    format!(
                        "portable_device_transfer: converted FLAC {} fails verification: {error}",
                        path.display()
                    )
                })?;
            if rate == 0 || channels == 0 || samples.is_empty() {
                return Err(format!(
                    "portable_device_transfer: converted FLAC {} carries no audio samples",
                    path.display()
                ));
            }
            if expected_bit_depth > 0 && bits != expected_bit_depth {
                return Err(format!(
                    "portable_device_transfer: converted FLAC {} has {bits}-bit PCM instead of expected {expected_bit_depth}-bit",
                    path.display()
                ));
            }
        }
        "ac3" => {
            let bytes = fs::read(path).map_err(|error| {
                format!(
                    "portable_device_transfer: converted AC-3 {} reads: {error}",
                    path.display()
                )
            })?;
            if bytes.len() < 2 || bytes[0] != 0x0B || bytes[1] != 0x77 {
                return Err(format!(
                    "portable_device_transfer: converted AC-3 {} lacks ATSC A/52 syncword",
                    path.display()
                ));
            }
            let decoded = media_pipeline::ac3::decode_pcm(&bytes).map_err(|error| {
                format!(
                    "portable_device_transfer: converted AC-3 {} fails verification: {error}",
                    path.display()
                )
            })?;
            let wave = decoded.into_wave();
            if wave.sample_rate == 0 || wave.channels == 0 || wave.planes.is_empty() {
                return Err(format!(
                    "portable_device_transfer: converted AC-3 {} carries no audio frames",
                    path.display()
                ));
            }
        }
        "m4a" | "mp4" | "mov" | "mkv" => {
            let profile = media_pipeline::profile::profile(path).map_err(|error| {
                format!(
                    "portable_device_transfer: converted {} {} fails container verification: {error}",
                    target_format,
                    path.display()
                )
            })?;
            let has_video = profile.width > 0 && profile.height > 0;
            let has_audio = profile.audio_tracks > 0 || !profile.audio.is_empty();
            if !has_video && !has_audio {
                return Err(format!(
                    "portable_device_transfer: converted {} {} carries no playable stream",
                    target_format,
                    path.display()
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(unix)]
fn destination_device_id(path: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(path).ok().map(|meta| meta.dev())
}

#[cfg(not(unix))]
fn destination_device_id(_path: &Path) -> Option<u64> {
    None
}

/// Checks whether the transfer destination is currently connected and usable as
/// a directory on the expected volume.
fn check_destination_available(destination: &Path, expected_device: Option<u64>) -> R<()> {
    let meta = fs::metadata(destination).map_err(|error| {
        format!(
            "portable_device_transfer: destination {} is disconnected or unavailable ({error})",
            destination.display()
        )
    })?;
    if !meta.is_dir() {
        return Err(format!(
            "portable_device_transfer: destination {} is unavailable because it is not a folder",
            destination.display()
        ));
    }
    #[cfg(unix)]
    if let Some(expected) = expected_device {
        use std::os::unix::fs::MetadataExt;
        if meta.dev() != expected {
            return Err(format!(
                "portable_device_transfer: destination {} was disconnected or remounted on a different volume during the transfer",
                destination.display()
            ));
        }
    }
    #[cfg(not(unix))]
    let _ = expected_device;
    if free_option(destination).is_none() {
        return Err(format!(
            "portable_device_transfer: destination {} is disconnected or unavailable (volume cannot be read)",
            destination.display()
        ));
    }
    Ok(())
}

fn is_destination_unavailable_io_error(error: &std::io::Error) -> bool {
    if matches!(
        error.kind(),
        std::io::ErrorKind::NotFound
            | std::io::ErrorKind::PermissionDenied
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::NotConnected
            | std::io::ErrorKind::TimedOut
    ) {
        return true;
    }
    match error.raw_os_error() {
        #[cfg(unix)]
        Some(
            2   // ENOENT
            | 5   // EIO
            | 6   // ENXIO
            | 13  // EACCES
            | 19  // ENODEV
            | 20  // ENOTDIR
            | 30  // EROFS
            | 100 // ENETDOWN
            | 101 // ENETUNREACH
            | 107 // ENOTCONN
            | 108 // ESHUTDOWN
            | 110 // ETIMEDOUT
            | 112 // EHOSTDOWN
            | 113 // EHOSTUNREACH
            | 116 // ESTALE
            | 123 // ENOMEDIUM
            | 124 // EMEDIUMTYPE
        ) => true,
        #[cfg(windows)]
        Some(
            3      // ERROR_PATH_NOT_FOUND
            | 5    // ERROR_ACCESS_DENIED
            | 15   // ERROR_INVALID_DRIVE
            | 19   // ERROR_WRITE_PROTECT
            | 21   // ERROR_NOT_READY
            | 53   // ERROR_BAD_NETPATH
            | 64   // ERROR_NETNAME_DELETED
            | 67   // ERROR_BAD_NET_NAME
            | 1112 // ERROR_NO_MEDIA_IN_DRIVE
            | 1617 // ERROR_DEVICE_REMOVED
        ) => true,
        _ => false,
    }
}

enum TransferFailure {
    DestinationUnavailable(String),
    Other(String),
}

impl TransferFailure {
    fn into_message(self) -> String {
        match self {
            Self::DestinationUnavailable(msg) | Self::Other(msg) => msg,
        }
    }
}

fn destination_io_failure(
    destination: &Path,
    expected_device: Option<u64>,
    action: String,
    error: &std::io::Error,
) -> TransferFailure {
    if let Err(issue) = check_destination_available(destination, expected_device) {
        return TransferFailure::DestinationUnavailable(issue);
    }
    if is_destination_unavailable_io_error(error) {
        return TransferFailure::DestinationUnavailable(format!(
            "portable_device_transfer: destination {} became disconnected or unavailable while {action}: {error}",
            destination.display()
        ));
    }
    TransferFailure::Other(format!("portable_device_transfer: {action}: {error}"))
}

fn destination_error_failure(
    destination: &Path,
    expected_device: Option<u64>,
    message: String,
) -> TransferFailure {
    if let Err(issue) = check_destination_available(destination, expected_device) {
        return TransferFailure::DestinationUnavailable(issue);
    }
    let lower = message.to_ascii_lowercase();
    if lower.contains("read-only")
        || lower.contains("permission denied")
        || lower.contains("no such device")
        || lower.contains("input/output error")
        || lower.contains("stale file handle")
        || lower.contains("not connected")
        || lower.contains("network is unreachable")
        || lower.contains("host is down")
    {
        return TransferFailure::DestinationUnavailable(format!(
            "portable_device_transfer: destination {} became disconnected or unavailable ({message})",
            destination.display()
        ));
    }
    TransferFailure::Other(message)
}

/// Copies one source to one part file while digesting the source stream, syncs
/// to storage, and verifies the written part file against the source digest
/// when verification is enabled.
fn copy_verified(
    source: &Path,
    part: &Path,
    destination: &Path,
    expected_device: Option<u64>,
    verify: bool,
    cancel: Option<&AtomicBool>,
    progress: &AtomicU64,
) -> Result<String, TransferFailure> {
    let mut input = fs::File::open(source).map_err(|error| {
        TransferFailure::Other(format!(
            "portable_device_transfer: {} opens: {error}",
            source.display()
        ))
    })?;
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(part)
        .map_err(|error| {
            destination_io_failure(
                destination,
                expected_device,
                format!("opening {}", part.display()),
                &error,
            )
        })?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; io_buffer_bytes()];
    loop {
        check(cancel).map_err(TransferFailure::Other)?;
        let read = input.read(&mut buffer).map_err(|error| {
            TransferFailure::Other(format!(
                "portable_device_transfer: {} reads: {error}",
                source.display()
            ))
        })?;
        if read == 0 {
            break;
        }
        output.write_all(&buffer[..read]).map_err(|error| {
            destination_io_failure(
                destination,
                expected_device,
                format!("writing {}", part.display()),
                &error,
            )
        })?;
        hasher.update(&buffer[..read]);
        progress.fetch_add(read as u64, Ordering::Relaxed);
    }
    output.sync_all().map_err(|error| {
        destination_io_failure(
            destination,
            expected_device,
            format!("syncing {}", part.display()),
            &error,
        )
    })?;
    drop(output);
    let source_digest = hasher.finalize_hex();
    if verify {
        let written = digest_of(part).map_err(|error| {
            destination_error_failure(destination, expected_device, error)
        })?;
        if written != source_digest {
            return Err(TransferFailure::Other(format!(
                "portable_device_transfer: the copy of {} does not verify",
                source.display()
            )));
        }
    }
    Ok(source_digest)
}

/// Publishes one transferred file: copies are verified against the source
/// SHA-256 digest, conversions are decoded/parsed through the built-in format
/// readers before publication, and the final published file is verified after
/// the atomic move so a reader never sees a partial file and an existing file
/// is never lost unless `overwrite` was requested.
fn transfer_one(
    entry: &PlannedFile,
    destination: &Path,
    expected_device: Option<u64>,
    final_path: &Path,
    collision: &str,
    verify: bool,
    cancel: Option<&AtomicBool>,
    progress: &AtomicU64,
) -> Result<Json, TransferFailure> {
    check_destination_available(destination, expected_device)
        .map_err(TransferFailure::DestinationUnavailable)?;
    if collision == "skip" && final_path.exists() {
        return Ok(Json::object(vec![
            ("status", Json::Str("skipped".into())),
            ("reason", Json::Str("exists".into())),
            ("destination", Json::Str(final_path.display().to_string())),
        ]));
    }
    if collision == "fail" && final_path.exists() {
        return Err(TransferFailure::Other(format!(
            "portable_device_transfer: {} already exists on the destination",
            final_path.display()
        )));
    }
    fs::create_dir_all(&entry.directory).map_err(|error| {
        destination_io_failure(
            destination,
            expected_device,
            format!("creating destination folder {}", entry.directory.display()),
            &error,
        )
    })?;
    let part = unique_part_path(final_path, &entry.source);
    let result = (|| -> Result<Json, TransferFailure> {
        check(cancel).map_err(TransferFailure::Other)?;
        let expected_digest = if entry.convert {
            let mut request = file_convert::ConvertRequest::new(entry.source.clone(), part.clone());
            request.height = entry.height;
            if entry.bit_depth > 0 {
                request.bit_depth = entry.bit_depth;
            }
            file_convert::convert_file(&request, |_| {
                progress.fetch_add(1, Ordering::Relaxed);
                if cancelled(cancel) {
                    Err("portable_device_transfer: cancelled".into())
                } else {
                    Ok(())
                }
            })
            .map_err(|error| {
                if cancelled(cancel) {
                    TransferFailure::Other(error)
                } else {
                    destination_error_failure(destination, expected_device, error)
                }
            })?;
            if verify {
                verify_converted_media(&part, &entry.target_format, entry.bit_depth).map_err(
                    |error| destination_error_failure(destination, expected_device, error),
                )?;
            }
            digest_of(&part)
                .map_err(|error| destination_error_failure(destination, expected_device, error))?
        } else {
            copy_verified(
                &entry.source,
                &part,
                destination,
                expected_device,
                verify,
                cancel,
                progress,
            )?
        };
        let size = fs::metadata(&part)
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        match collision {
            "overwrite" => fs::rename(&part, final_path).map_err(|error| {
                destination_io_failure(
                    destination,
                    expected_device,
                    format!("publishing {}", final_path.display()),
                    &error,
                )
            })?,
            "skip" if final_path.exists() => {
                let _ = fs::remove_file(&part);
                return Ok(Json::object(vec![
                    ("status", Json::Str("skipped".into())),
                    ("reason", Json::Str("exists".into())),
                    ("destination", Json::Str(final_path.display().to_string())),
                ]));
            }
            "fail" if final_path.exists() => {
                let _ = fs::remove_file(&part);
                return Err(TransferFailure::Other(format!(
                    "portable_device_transfer: {} already exists on the destination",
                    final_path.display()
                )));
            }
            _ => disc_os_ffi::fs::atomic_move_no_replace(&part, final_path).map_err(|error| {
                destination_error_failure(
                    destination,
                    expected_device,
                    format!(
                        "portable_device_transfer: {} publishes: {error}",
                        final_path.display()
                    ),
                )
            })?,
        }
        if verify {
            let published_digest = digest_of(final_path)
                .map_err(|error| destination_error_failure(destination, expected_device, error))?;
            if published_digest != expected_digest {
                return Err(TransferFailure::Other(format!(
                    "portable_device_transfer: published {} failed post-publish SHA-256 verification",
                    final_path.display()
                )));
            }
        }
        Ok(Json::object(vec![
            ("status", Json::Str("transferred".into())),
            ("destination", Json::Str(final_path.display().to_string())),
            ("size_bytes", Json::UInt(size)),
            ("digest", Json::Str(expected_digest)),
        ]))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

/// Composite key distinguishing persisted transfer state by source, expected
/// target path, target format, height, and PCM bit depth so a changed request
/// never resumes an incompatible earlier output.
fn state_entry_key(
    source: &str,
    expected_destination: &str,
    target_format: &str,
    height: u32,
    bit_depth: u16,
) -> String {
    format!("{source}\0{expected_destination}\0{target_format}\0{height}\0{bit_depth}")
}

/// The previous state entry for one planned file when the run may resume it:
/// the destination, target path, target format, height, bit depth, conversion
/// flag, and source file metadata all match, and the published file still
/// exists and verifies.
fn resume_candidate(
    state_map: &BTreeMap<String, Json>,
    entry: &PlannedFile,
    expected_destination: &Path,
    verify: bool,
) -> Option<Json> {
    let source_str = entry.source.display().to_string();
    let expected_str = expected_destination.display().to_string();
    let key = state_entry_key(
        &source_str,
        &expected_str,
        &entry.target_format,
        entry.height,
        entry.bit_depth,
    );
    let record = state_map.get(&key)?;
    if record.get("status").and_then(Json::as_str) != Some("transferred") {
        return None;
    }
    if record.get("expected_destination").and_then(Json::as_str) != Some(expected_str.as_str()) {
        return None;
    }
    if record.get("format").and_then(Json::as_str) != Some(entry.target_format.as_str()) {
        return None;
    }
    if record.get("height").and_then(Json::as_u64) != Some(u64::from(entry.height)) {
        return None;
    }
    if record.get("bit_depth").and_then(Json::as_u64).unwrap_or(0) != u64::from(entry.bit_depth) {
        return None;
    }
    if record.get("convert").and_then(Json::as_bool) != Some(entry.convert) {
        return None;
    }
    let (src_size, src_mtime_ns) = source_fingerprint(&entry.source);
    if record.get("source_size").and_then(Json::as_u64) != Some(src_size)
        || record.get("source_mtime_ns").and_then(Json::as_u64) != Some(src_mtime_ns)
    {
        return None;
    }
    let destination = record.get("destination").and_then(Json::as_str)?;
    let published = PathBuf::from(destination);
    if !published.is_file() {
        return None;
    }
    if verify {
        let digest = record.get("digest").and_then(Json::as_str)?;
        if digest_of(&published).ok().as_deref() != Some(digest) {
            return None;
        }
    } else {
        let size = record.get("size_bytes").and_then(Json::as_u64)?;
        if fs::metadata(&published).map(|m| m.len()).unwrap_or(0) != size {
            return None;
        }
    }
    Some(record.clone())
}

fn transfer(input: &Json, cancel: Option<&AtomicBool>) -> R<Json> {
    transfer_with_progress(input, cancel, &|_| {})
}

fn transfer_with_progress(
    input: &Json,
    cancel: Option<&AtomicBool>,
    on_file_done: &(dyn Fn(u64) + Sync),
) -> R<Json> {
    let ResolvedTransfer {
        root,
        destination,
        files,
        mut warnings,
        format: _,
        collision,
        verify,
        reserve_bytes,
        workers,
        restart,
    } = build_plan(input)?;

    let initial_issue = check_destination_available(&destination, None).err();
    let initial_device = if initial_issue.is_none() {
        destination_device_id(&destination)
    } else {
        None
    };

    // The persisted state is trusted only when the destination matches, so a
    // transfer to a new destination never resumes an old run.
    let previous = if restart { None } else { read_state() };
    let mut state_map: BTreeMap<String, Json> = BTreeMap::new();
    if let Some(state) = previous.as_ref() {
        let same_destination = state.get("destination").and_then(Json::as_str)
            == Some(destination.display().to_string().as_str());
        if same_destination {
            if let Some(entries) = state.get("entries").and_then(Json::as_array) {
                for entry in entries {
                    let (Some(source), Some(expected), Some(fmt), Some(h)) = (
                        entry.get("source").and_then(Json::as_str),
                        entry.get("expected_destination").and_then(Json::as_str),
                        entry.get("format").and_then(Json::as_str),
                        entry.get("height").and_then(Json::as_u64),
                    ) else {
                        continue;
                    };
                    let bd = entry
                        .get("bit_depth")
                        .and_then(Json::as_u64)
                        .and_then(|v| u16::try_from(v).ok())
                        .unwrap_or(0);
                    if let Ok(h32) = u32::try_from(h) {
                        let key = state_entry_key(source, expected, fmt, h32, bd);
                        state_map.insert(key, entry.clone());
                    }
                }
            }
        }
    }

    // The layout: a resumed file keeps the name an earlier run published; a
    // collision renames the copy, overwrites it in place, skips it, or fails it.
    let mut taken: BTreeSet<PathBuf> = BTreeSet::new();
    let mut laid_out: Vec<(PlannedFile, PathBuf, PathBuf, Option<Json>)> = Vec::new();
    for entry in files {
        let expected_path = entry.directory.join(&entry.name);
        if let Some(done) = resume_candidate(&state_map, &entry, &expected_path, verify) {
            let published = PathBuf::from(
                done.get("destination")
                    .and_then(Json::as_str)
                    .unwrap_or_default(),
            );
            taken.insert(published.clone());
            laid_out.push((entry, expected_path, published, Some(done)));
            continue;
        }
        let mut final_path = expected_path.clone();
        match collision.as_str() {
            "skip" | "fail" | "overwrite" => {}
            "rename" | _ => {
                if taken.contains(&final_path) || final_path.exists() {
                    final_path = unique_path(&final_path, &taken, &entry.source);
                }
            }
        }
        taken.insert(final_path.clone());
        laid_out.push((entry, expected_path, final_path, None));
    }

    let work: Vec<(PlannedFile, PathBuf)> = laid_out
        .iter()
        .filter(|(_, _, _, done)| done.is_none())
        .filter(|(_, _, final_path, _)| !(collision == "skip" && final_path.exists()))
        .map(|(entry, _, final_path, _)| (entry.clone(), final_path.clone()))
        .collect();
    if !work.is_empty() && initial_issue.is_none() {
        let required: u64 = work
            .iter()
            .fold(0u64, |acc, (entry, _)| acc.saturating_add(entry.size));
        let free = free_bytes(&destination)?;
        let verdict = delivery_profiles::space_check(required, free, reserve_bytes)?;
        if !verdict.fits {
            return Err(format!(
                "portable_device_transfer: the destination {} is short by {} bytes; {} bytes are free and {} are required",
                destination.display(),
                verdict.shortfall_bytes,
                verdict.free_bytes,
                verdict.required_bytes
            ));
        }
    }

    // No artificial worker ceiling: `workers == 0` uses all usable CPU cores
    // (R4 multicore CPU baseline), and any positive value honors the request
    // up to the number of files in the work queue (R16).
    let worker_count = if work.is_empty() {
        0
    } else {
        let requested = if workers == 0 {
            thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(1)
        } else {
            usize::try_from(workers).unwrap_or(usize::MAX)
        };
        if requested > work.len() {
            work.len()
        } else if requested == 0 {
            1
        } else {
            requested
        }
    };

    let progress = AtomicU64::new(0);
    let completed = AtomicU64::new(0);
    let destination_issue: Mutex<Option<String>> = Mutex::new(initial_issue);
    let results: Mutex<Vec<Json>> = Mutex::new(Vec::new());
    if worker_count > 0 {
        let (sender, receiver) = mpsc::channel::<(PlannedFile, PathBuf)>();
        let work_queue = Mutex::new(receiver);
        for (entry, final_path) in &work {
            sender
                .send((entry.clone(), final_path.clone()))
                .map_err(|_| "portable_device_transfer: the work queue closes".to_owned())?;
        }
        drop(sender);
        let collision_ref = collision.as_str();
        let destination_ref = destination.as_path();
        thread::scope(|scope| {
            for _ in 0..worker_count {
                let work_queue = &work_queue;
                let results = &results;
                let progress = &progress;
                let completed = &completed;
                let destination_issue = &destination_issue;
                scope.spawn(move || loop {
                    let next = work_queue
                        .lock()
                        .unwrap_or_else(|error| error.into_inner())
                        .recv();
                    let Ok((entry, final_path)) = next else {
                        break;
                    };
                    if cancelled(cancel) {
                        results
                            .lock()
                            .unwrap_or_else(|error| error.into_inner())
                            .push(Json::object(vec![
                                ("source", Json::Str(entry.source.display().to_string())),
                                ("destination", Json::Str(final_path.display().to_string())),
                                ("sidecar", Json::Bool(entry.sidecar)),
                                ("convert", Json::Bool(entry.convert)),
                                ("status", Json::Str("cancelled".into())),
                            ]));
                        continue;
                    }
                    let outcome = transfer_one(
                        &entry,
                        destination_ref,
                        initial_device,
                        &final_path,
                        collision_ref,
                        verify,
                        cancel,
                        progress,
                    );
                    let mut report = BTreeMap::new();
                    report.insert(
                        "source".into(),
                        Json::Str(entry.source.display().to_string()),
                    );
                    report.insert(
                        "destination".into(),
                        Json::Str(final_path.display().to_string()),
                    );
                    report.insert("sidecar".into(), Json::Bool(entry.sidecar));
                    report.insert("convert".into(), Json::Bool(entry.convert));
                    match outcome {
                        Ok(value) => {
                            if let Some(fields) = value.as_object() {
                                for (k, v) in fields {
                                    report.insert(k.clone(), v.clone());
                                }
                            }
                        }
                        Err(failure) => {
                            if let TransferFailure::DestinationUnavailable(ref issue) = failure {
                                let mut slot = destination_issue
                                    .lock()
                                    .unwrap_or_else(|error| error.into_inner());
                                if slot.is_none() {
                                    *slot = Some(issue.clone());
                                }
                            }
                            report.insert("status".into(), Json::Str("failed".into()));
                            report.insert("error".into(), Json::Str(failure.into_message()));
                        }
                    }
                    results
                        .lock()
                        .unwrap_or_else(|error| error.into_inner())
                        .push(Json::Object(report));
                    let done_count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                    on_file_done(done_count);
                });
            }
        });
    }
    let mut destination_warning = destination_issue
        .into_inner()
        .unwrap_or_else(|error| error.into_inner());
    if destination_warning.is_none() {
        if let Err(issue) = check_destination_available(&destination, initial_device) {
            destination_warning = Some(issue);
        }
    }
    if let Some(issue) = destination_warning {
        warnings.push(issue);
    }
    let reports = results
        .into_inner()
        .unwrap_or_else(|error| error.into_inner());

    let mut files_report: Vec<Json> = Vec::new();
    for (entry, expected_path, final_path, done) in &laid_out {
        let source_str = entry.source.display().to_string();
        let expected_str = expected_path.display().to_string();
        let final_str = final_path.display().to_string();
        let report = reports.iter().find(|report| {
            report.get("source").and_then(Json::as_str) == Some(source_str.as_str())
                && report.get("destination").and_then(Json::as_str) == Some(final_str.as_str())
        });
        let (status, error) = match report {
            Some(report) => (
                report
                    .get("status")
                    .and_then(Json::as_str)
                    .unwrap_or("failed")
                    .to_owned(),
                report
                    .get("error")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
            ),
            None => match done {
                Some(done) => (
                    done.get("status")
                        .and_then(Json::as_str)
                        .unwrap_or("transferred")
                        .to_owned(),
                    None,
                ),
                None => ("skipped".to_owned(), None),
            },
        };
        let status = match done {
            Some(_) if status == "transferred" => "resumed".to_owned(),
            _ => status,
        };
        let digest = report
            .and_then(|report| report.get("digest").and_then(Json::as_str))
            .or_else(|| {
                done.as_ref()
                    .and_then(|done| done.get("digest").and_then(Json::as_str))
            })
            .map(str::to_owned);
        let size = report
            .and_then(|report| report.get("size_bytes").and_then(Json::as_u64))
            .or_else(|| {
                done.as_ref()
                    .and_then(|done| done.get("size_bytes").and_then(Json::as_u64))
            })
            .unwrap_or(entry.size);
        let mut published = BTreeMap::new();
        published.insert("source".into(), Json::Str(source_str.clone()));
        published.insert("destination".into(), Json::Str(final_str.clone()));
        published.insert("sidecar".into(), Json::Bool(entry.sidecar));
        published.insert("convert".into(), Json::Bool(entry.convert));
        published.insert("status".into(), Json::Str(status.clone()));
        published.insert("size_bytes".into(), Json::UInt(size));
        if let Some(text) = digest.as_deref() {
            published.insert("digest".into(), Json::Str(text.to_owned()));
        }
        if let Some(text) = error.as_deref() {
            published.insert("error".into(), Json::Str(text.to_owned()));
        }
        let (src_size, src_mtime_ns) = source_fingerprint(&entry.source);
        let persisted_status = if status == "resumed" {
            "transferred"
        } else {
            status.as_str()
        };
        let key = state_entry_key(
            &source_str,
            &expected_str,
            &entry.target_format,
            entry.height,
            entry.bit_depth,
        );
        state_map.insert(
            key,
            Json::object(vec![
                ("source", Json::Str(source_str)),
                ("source_size", Json::UInt(src_size)),
                ("source_mtime_ns", Json::UInt(src_mtime_ns)),
                ("expected_destination", Json::Str(expected_str)),
                ("destination", Json::Str(final_str)),
                ("format", Json::Str(entry.target_format.clone())),
                ("height", Json::UInt(u64::from(entry.height))),
                ("bit_depth", Json::UInt(u64::from(entry.bit_depth))),
                ("convert", Json::Bool(entry.convert)),
                ("size_bytes", Json::UInt(size)),
                ("digest", digest.map_or(Json::Null, Json::Str)),
                ("status", Json::Str(persisted_status.into())),
                ("error", error.map_or(Json::Null, Json::Str)),
            ]),
        );
        files_report.push(Json::Object(published));
    }

    let count = |wanted: &str| -> u64 {
        files_report
            .iter()
            .filter(|report| report.get("status").and_then(Json::as_str) == Some(wanted))
            .count() as u64
    };
    let transferred = count("transferred");
    let resumed_done = count("resumed");
    let skipped = count("skipped");
    let failed = count("failed");
    let cancelled_files = count("cancelled");
    let bytes: u64 = files_report
        .iter()
        .filter(|report| report.get("status").and_then(Json::as_str) == Some("transferred"))
        .filter_map(|report| report.get("size_bytes").and_then(Json::as_u64))
        .fold(0u64, u64::saturating_add);
    let is_cancelled = cancelled(cancel) || cancelled_files > 0;
    let state = Json::object(vec![
        ("format", Json::Str("portable-device-transfer-state".into())),
        ("destination", Json::Str(destination.display().to_string())),
        (
            "started_unix",
            Json::UInt(
                previous
                    .as_ref()
                    .and_then(|state| state.get("started_unix").and_then(Json::as_u64))
                    .unwrap_or_else(now_unix),
            ),
        ),
        ("updated_unix", Json::UInt(now_unix())),
        ("cancelled", Json::Bool(is_cancelled)),
        (
            "entries",
            Json::Array(state_map.values().cloned().collect()),
        ),
    ]);
    // Bookkeeping state persistence must never turn a completed transfer into
    // a top-level failure or overwrite the truthful per-file transfer report.
    let state_persisted = match write_state(&state) {
        Ok(()) => true,
        Err(error) => {
            warnings.push(error);
            false
        }
    };
    if is_cancelled {
        warnings.push("portable_device_transfer: the run stopped; a later run resumes it".into());
    }
    Ok(Json::object(vec![
        ("action", Json::Str("transfer".into())),
        ("root", Json::Str(root.display().to_string())),
        ("destination", Json::Str(destination.display().to_string())),
        ("workers_used", Json::UInt(worker_count as u64)),
        ("resumed", Json::UInt(resumed_done)),
        ("cancelled", Json::Bool(is_cancelled)),
        ("state_persisted", Json::Bool(state_persisted)),
        ("files", Json::Array(files_report)),
        (
            "totals",
            Json::object(vec![
                ("files", Json::UInt(laid_out.len() as u64)),
                ("transferred", Json::UInt(transferred)),
                ("resumed", Json::UInt(resumed_done)),
                ("skipped", Json::UInt(skipped)),
                ("failed", Json::UInt(failed)),
                ("cancelled", Json::UInt(cancelled_files)),
                ("bytes", Json::UInt(bytes)),
            ]),
        ),
        (
            "warnings",
            Json::Array(warnings.into_iter().map(Json::Str).collect()),
        ),
    ]))
}

// ---------------------------------------------------------------------------
// Operation entry
// ---------------------------------------------------------------------------

fn operation_inner(input: &Json, cancel: Option<&AtomicBool>) -> R<Json> {
    let object = input
        .as_object()
        .ok_or("portable_device_transfer: the request must be an object")?;
    validate_map(object, false)?;
    check(cancel)?;
    let action = action_of(object);
    match action.as_str() {
        "scan" => scan(input),
        "plan" => plan(input),
        "transfer" => transfer(input, cancel),
        "status" => status(),
        "profile_save" => profile_save(input),
        "profile_list" => profile_list(),
        "profile_delete" => profile_delete(input),
        _ => Err(format!(
            "portable_device_transfer: unknown action {action:?}; use {}",
            ACTIONS.join(", ")
        )),
    }
}

/// Runs one portable device transfer action from a JSON request string and
/// returns the JSON response string.
pub fn operation_json(text: &str, cancel: Option<&AtomicBool>) -> R<String> {
    let input = JsonParser::parse(text)?;
    let output = operation_inner(&input, cancel)?;
    Ok(output.to_compact_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overrides::{test_env_lock, TestDataDir};

    fn audio_fixture(dir: &Path, name: &str, frequency: f32, seconds: u32) -> PathBuf {
        let path = dir.join(name);
        let sample_rate = 8_000u32;
        let frames = sample_rate * seconds;
        let mut samples = Vec::with_capacity(frames as usize);
        for index in 0..frames {
            let value = (index as f32 * frequency / sample_rate as f32 * std::f32::consts::TAU)
                .sin()
                * 0.25;
            samples.push(value);
        }
        let track =
            crate::audio_track_splitter::audio_codecs::PcmTrack::new(sample_rate, 1, samples);
        let bytes =
            crate::audio_track_splitter::stream::write_wav(&track).expect("the fixture writes");
        fs::write(&path, bytes).expect("the fixture writes");
        path
    }

    /// Writes a valid Microsoft WAVE_FORMAT_PCM (tag 1), mono, 8 kHz, 8-bit
    /// unsigned PCM WAV file without any external tool.
    fn wav_8bit_fixture(dir: &Path, name: &str, sample_rate: u32, seconds: u32) -> PathBuf {
        let path = dir.join(name);
        let frames = (sample_rate * seconds) as usize;
        let mut data = Vec::with_capacity(44 + frames);
        let data_len = frames as u32;
        let riff_len = 36 + data_len;
        data.extend_from_slice(b"RIFF");
        data.extend_from_slice(&riff_len.to_le_bytes());
        data.extend_from_slice(b"WAVE");
        data.extend_from_slice(b"fmt ");
        data.extend_from_slice(&16u32.to_le_bytes());
        data.extend_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
        data.extend_from_slice(&1u16.to_le_bytes()); // mono
        data.extend_from_slice(&sample_rate.to_le_bytes());
        data.extend_from_slice(&sample_rate.to_le_bytes()); // byte rate = rate * 1 * 1
        data.extend_from_slice(&1u16.to_le_bytes()); // block align
        data.extend_from_slice(&8u16.to_le_bytes()); // 8 bits per sample
        data.extend_from_slice(b"data");
        data.extend_from_slice(&data_len.to_le_bytes());
        for i in 0..frames {
            let sine = (i as f32 * 440.0 / sample_rate as f32 * std::f32::consts::TAU).sin();
            let sample = (128.0 + sine * 64.0).round() as u8;
            data.push(sample);
        }
        fs::write(&path, data).expect("8-bit WAV fixture writes");
        path
    }

    fn run_op(req: Json, cancel: Option<&AtomicBool>) -> R<Json> {
        let raw = operation_json(&req.to_compact_string(), cancel)?;
        JsonParser::parse(&raw)
    }

    #[test]
    fn in_house_sha256_matches_nist_fips_180_4_vectors() {
        let empty = Sha256::new().finalize_hex();
        assert_eq!(
            empty,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            h.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut h2 = Sha256::new();
        h2.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            h2.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn in_house_json_round_trips_objects_escapes_and_u64() {
        let doc = Json::object(vec![
            ("text", Json::Str("a\"b\\c\n\t\u{1F3B5}".into())),
            ("big", Json::UInt(u64::MAX / 2)),
            ("neg", Json::Int(-42)),
            ("flag", Json::Bool(true)),
            ("none", Json::Null),
            (
                "list",
                Json::Array(vec![Json::UInt(1), Json::Str("two".into())]),
            ),
        ]);
        let parsed = JsonParser::parse(&doc.to_pretty_string()).expect("parses");
        assert_eq!(parsed, doc);
        let surrogate = JsonParser::parse(r#""\uD83C\uDFB5""#).expect("surrogate parses");
        assert_eq!(surrogate, Json::Str("\u{1F3B5}".into()));
    }

    #[test]
    fn validate_refuses_unknown_fields_and_allows_unbounded_workers() {
        let mut fields = BTreeMap::new();
        fields.insert("action".into(), Json::Str("scan".into()));
        assert!(validate_map(&fields, false).is_ok());
        fields.insert("destination".into(), Json::Str("/media/usb".into()));
        fields.insert("workers".into(), Json::UInt(4));
        assert!(
            validate_map(&fields, false).is_err(),
            "scan reads no workers"
        );
        fields.remove("workers");
        fields.insert("format".into(), Json::Str("flac".into()));
        assert!(
            validate_map(&fields, false).is_err(),
            "scan reads no format"
        );

        fields.insert("action".into(), Json::Str("plan".into()));
        assert!(validate_map(&fields, false).is_ok());
        fields.insert("format".into(), Json::Str("avi".into()));
        assert!(validate_map(&fields, false).is_err(), "avi is not a format");
        fields.insert("format".into(), Json::Str("flac".into()));
        // Workers have no fixed 4096 cap (R16).
        fields.insert("workers".into(), Json::UInt(8192));
        assert!(validate_map(&fields, false).is_ok());

        let mut defaults = BTreeMap::new();
        defaults.insert("workers".into(), Json::UInt(8192));
        assert!(validate_map(&defaults, true).is_ok());
        defaults.insert("items".into(), Json::Array(vec![Json::Str("a".into())]));
        assert!(
            validate_map(&defaults, true).is_err(),
            "defaults carry no items"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_mount_classifier_excludes_fixed_system_volumes() {
        assert_eq!(classify_linux_mount(Path::new("/"), "ext4", false), None);
        assert_eq!(
            classify_linux_mount(Path::new("/boot/efi"), "vfat", false),
            None
        );
        assert_eq!(
            classify_linux_mount(Path::new("/home"), "btrfs", false),
            None
        );
        assert_eq!(
            classify_linux_mount(Path::new("/media/user/USB"), "exfat", true),
            Some("removable")
        );
        assert_eq!(
            classify_linux_mount(Path::new("/run/media/user/SD"), "vfat", false),
            Some("removable")
        );
        assert_eq!(
            classify_linux_mount(Path::new("/mnt/nas"), "cifs", false),
            Some("network")
        );
        assert_eq!(
            classify_linux_mount(
                Path::new("/run/user/1000/gvfs/mtp:host=Phone"),
                "fuse.gvfsd-fuse",
                false
            ),
            Some("portable")
        );
    }

    #[test]
    fn sanitize_and_render_follow_the_documented_rules() {
        let metadata = FileMetadata {
            title: "Example Title".into(),
            show: "Example Show".into(),
            season: "02".into(),
            episode: "03".into(),
            year: "2019".into(),
            artist: "Example Artist".into(),
        };
        assert_eq!(
            render_template("{show} - S{season}E{episode} [{year}]", &metadata),
            "Example Show - S02E03 [2019]"
        );
        assert_eq!(sanitize_component("  a<b>c:d  ", "media"), "a b c d");
        assert_eq!(sanitize_component("", "media"), "media");
        // No arbitrary 180-character truncation.
        let long_name = "x".repeat(220);
        assert_eq!(sanitize_component(&long_name, "media").len(), 220);
        assert_eq!(find_year("Movie (2019) [1080p]"), "2019");
        assert_eq!(find_year("Movie"), "");
    }

    #[test]
    fn transfer_copies_sidecars_renames_with_custom_template_and_resumes() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-copy");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        let first = audio_fixture(&library, "first.wav", 440.0, 1);
        let second = audio_fixture(&library, "second.wav", 880.0, 1);
        fs::write(
            library.join("first.srt"),
            b"1\n00:00:01,000 --> 00:00:02,000\nHello\n",
        )
        .unwrap();
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();

        let request = Json::object(vec![
            ("action", Json::Str("transfer".into())),
            ("root", Json::Str(library.display().to_string())),
            (
                "items",
                Json::Array(vec![
                    Json::Str(first.display().to_string()),
                    Json::Str(second.display().to_string()),
                ]),
            ),
            ("destination", Json::Str(destination.display().to_string())),
            ("collision", Json::Str("rename".into())),
            ("workers", Json::UInt(2)),
        ]);
        let report = run_op(request.clone(), None).expect("the transfer runs");
        assert_eq!(
            report.get("action").and_then(Json::as_str),
            Some("transfer")
        );
        assert_eq!(
            report
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(3)
        );
        assert_eq!(
            report
                .get("totals")
                .and_then(|t| t.get("failed"))
                .and_then(Json::as_u64),
            Some(0)
        );
        let published = destination.join("first").join("first.wav");
        assert!(published.is_file());
        assert_eq!(digest_of(&published).unwrap(), digest_of(&first).unwrap());
        assert!(destination.join("first").join("first.srt").is_file());

        // Second identical run resumes all 3 files.
        let again = run_op(request, None).expect("the resumed transfer runs");
        assert_eq!(again.get("resumed").and_then(Json::as_u64), Some(3));
        assert_eq!(
            again
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(0)
        );

        // Custom file_template renames the subtitle sidecar to share the media basename (Finding 10).
        let custom_dest = data.path.join("usb-custom");
        fs::create_dir_all(&custom_dest).unwrap();
        let renamed_req = Json::object(vec![
            ("action", Json::Str("transfer".into())),
            ("root", Json::Str(library.display().to_string())),
            ("items", Json::Array(vec![Json::Str("first.wav".into())])),
            ("destination", Json::Str(custom_dest.display().to_string())),
            ("file_template", Json::Str("Renamed".into())),
            ("restart", Json::Bool(true)),
        ]);
        let renamed_report = run_op(renamed_req, None).expect("renamed transfer runs");
        assert_eq!(
            renamed_report
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(2)
        );
        assert!(custom_dest.join("first").join("Renamed.wav").is_file());
        assert!(custom_dest.join("first").join("Renamed.srt").is_file());
        assert!(!custom_dest.join("first").join("first.srt").exists());
    }

    #[test]
    fn collision_overwrite_replaces_existing_file_in_place() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-overwrite");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        let source = audio_fixture(&library, "Track.wav", 440.0, 1);
        let destination = data.path.join("usb");
        fs::create_dir_all(destination.join("Track")).unwrap();
        let existing = destination.join("Track").join("Track.wav");
        fs::write(&existing, b"stale content").unwrap();

        let planned = run_op(
            Json::object(vec![
                ("action", Json::Str("plan".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("Track.wav".into())])),
                ("destination", Json::Str(destination.display().to_string())),
                ("collision", Json::Str("overwrite".into())),
            ]),
            None,
        )
        .expect("plan runs");
        let planned_dest = planned.get("files").and_then(Json::as_array).unwrap()[0]
            .get("destination")
            .and_then(Json::as_str)
            .unwrap();
        assert_eq!(planned_dest, existing.display().to_string());

        let report = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("Track.wav".into())])),
                ("destination", Json::Str(destination.display().to_string())),
                ("collision", Json::Str("overwrite".into())),
            ]),
            None,
        )
        .expect("overwrite runs");
        assert_eq!(
            report
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        assert_eq!(digest_of(&existing).unwrap(), digest_of(&source).unwrap());
        let siblings: Vec<_> = fs::read_dir(destination.join("Track"))
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert_eq!(siblings.len(), 1, "no renamed sibling should be created");
    }

    #[test]
    fn resume_does_not_reuse_old_output_when_format_changes() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-resume-format");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        audio_fixture(&library, "Track.wav", 440.0, 1);
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();

        let first = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("Track.wav".into())])),
                ("destination", Json::Str(destination.display().to_string())),
                ("format", Json::Str("flac".into())),
            ]),
            None,
        )
        .expect("flac transfer runs");
        assert_eq!(
            first
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        assert!(destination.join("Track").join("Track.flac").is_file());

        // Switching to format:"source" must publish Track.wav instead of resuming Track.flac.
        let second = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("Track.wav".into())])),
                ("destination", Json::Str(destination.display().to_string())),
                ("format", Json::Str("source".into())),
            ]),
            None,
        )
        .expect("source transfer runs");
        assert_eq!(second.get("resumed").and_then(Json::as_u64), Some(0));
        assert_eq!(
            second
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        assert!(destination.join("Track").join("Track.wav").is_file());
    }

    #[test]
    fn state_persistence_failure_preserves_truthful_transfer_result() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-state-dir");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        audio_fixture(&library, "Track.wav", 440.0, 1);
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();
        // Occupy transfer-state.json with a directory so state persistence fails.
        fs::create_dir_all(data.path.join("transfer-state.json")).unwrap();

        let report = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("Track.wav".into())])),
                ("destination", Json::Str(destination.display().to_string())),
            ]),
            None,
        )
        .expect("transfer succeeds even when state persistence fails");
        assert_eq!(
            report
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        assert_eq!(
            report.get("state_persisted").and_then(Json::as_bool),
            Some(false)
        );
        assert!(
            !report
                .get("warnings")
                .and_then(Json::as_array)
                .unwrap()
                .is_empty(),
            "state persistence failure is surfaced as a warning"
        );
        assert!(destination.join("Track").join("Track.wav").is_file());
    }

    #[test]
    fn absolute_selection_outside_library_root_is_refused() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-escape");
        let library = data.path.join("library");
        let outside = data.path.join("outside");
        fs::create_dir_all(&library).unwrap();
        fs::create_dir_all(&outside).unwrap();
        let secret = audio_fixture(&outside, "Outside.wav", 440.0, 1);
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();

        let err = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                (
                    "items",
                    Json::Array(vec![Json::Str(secret.display().to_string())]),
                ),
                ("destination", Json::Str(destination.display().to_string())),
            ]),
            None,
        )
        .expect_err("absolute path outside root must fail");
        assert!(err.contains("outside the library root"), "{err}");

        let rel_err = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                (
                    "items",
                    Json::Array(vec![Json::Str("../outside/Outside.wav".into())]),
                ),
                ("destination", Json::Str(destination.display().to_string())),
            ]),
            None,
        )
        .expect_err("relative traversal outside root must fail");
        assert!(rel_err.contains("outside the library root"), "{rel_err}");
    }

    #[test]
    fn eight_bit_pcm_wav_converts_to_flac_and_plan_estimates_converted_wav_size() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-8bit-capacity");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        wav_8bit_fixture(&library, "EightBit.wav", 8_000, 1);
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();

        // Finding 7: 8-bit tag-1 PCM WAV converts cleanly to FLAC and verifies.
        let to_flac = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("EightBit.wav".into())])),
                ("destination", Json::Str(destination.display().to_string())),
                ("format", Json::Str("flac".into())),
                ("verify", Json::Bool(true)),
            ]),
            None,
        )
        .expect("8-bit WAV to FLAC runs");
        assert_eq!(
            to_flac
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        let flac_path = destination.join("EightBit").join("EightBit.flac");
        assert!(flac_path.is_file());

        // Copy that FLAC into library and plan FLAC -> WAV conversion (Finding 6).
        let lib_flac = library.join("EightBit.flac");
        fs::copy(&flac_path, &lib_flac).unwrap();
        let wav_dest = data.path.join("usb-wav");
        fs::create_dir_all(&wav_dest).unwrap();
        let planned = run_op(
            Json::object(vec![
                ("action", Json::Str("plan".into())),
                ("root", Json::Str(library.display().to_string())),
                (
                    "items",
                    Json::Array(vec![Json::Str("EightBit.flac".into())]),
                ),
                ("destination", Json::Str(wav_dest.display().to_string())),
                ("format", Json::Str("wav".into())),
            ]),
            None,
        )
        .expect("FLAC to WAV plan runs");
        // 8000 samples * 1 ch * 2 bytes + 44 byte RIFF WAVE header = 16044 bytes.
        assert_eq!(
            planned
                .get("capacity")
                .and_then(|c| c.get("required_bytes"))
                .and_then(Json::as_u64),
            Some(16_044)
        );
    }

    #[test]
    fn collision_rename_has_no_999_ceiling_and_no_sequence_numbers() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-unbounded-rename");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        audio_fixture(&library, "song.wav", 440.0, 1);
        let destination = data.path.join("usb");
        let song_dir = destination.join("song");
        fs::create_dir_all(&song_dir).unwrap();
        fs::write(song_dir.join("song.wav"), b"keep me").unwrap();
        // Occupy 1,000 numbered sibling names (2..=1001) to prove no 999 cap.
        for n in 2..=1001u32 {
            fs::write(song_dir.join(format!("song ({n}).wav")), b"occupied").unwrap();
        }

        let report = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("song.wav".into())])),
                ("destination", Json::Str(destination.display().to_string())),
                ("collision", Json::Str("rename".into())),
            ]),
            None,
        )
        .expect("rename succeeds beyond 999 occupied files");
        assert_eq!(
            report
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        let published = report.get("files").and_then(Json::as_array).unwrap()[0]
            .get("destination")
            .and_then(Json::as_str)
            .unwrap();
        assert!(Path::new(published).is_file());
        assert_ne!(published, song_dir.join("song.wav").display().to_string());
        assert_eq!(
            fs::read_to_string(song_dir.join("song.wav")).unwrap(),
            "keep me"
        );
    }

    #[test]
    fn verify_converted_media_rejects_corrupt_output() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-verify-corrupt");
        let bogus_flac = data.path.join("corrupt.flac");
        fs::write(&bogus_flac, b"not a flac stream at all").unwrap();
        assert!(verify_converted_media(&bogus_flac, "flac", 16).is_err());

        let bogus_wav = data.path.join("corrupt.wav");
        fs::write(&bogus_wav, b"not a wav stream").unwrap();
        assert!(verify_converted_media(&bogus_wav, "wav", 16).is_err());
    }

    #[test]
    fn cancellation_stops_the_run_and_persists_the_state() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-cancel");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        let first = audio_fixture(&library, "first.wav", 440.0, 1);
        let second = audio_fixture(&library, "second.wav", 880.0, 1);
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();

        let request = Json::object(vec![
            ("action", Json::Str("transfer".into())),
            ("root", Json::Str(library.display().to_string())),
            (
                "items",
                Json::Array(vec![
                    Json::Str(first.display().to_string()),
                    Json::Str(second.display().to_string()),
                ]),
            ),
            ("destination", Json::Str(destination.display().to_string())),
        ]);
        let cancel = AtomicBool::new(true);
        let error = run_op(request.clone(), Some(&cancel)).expect_err("reports cancellation");
        assert!(error.contains("cancelled"), "{error}");

        let report = transfer(&request, Some(&cancel)).expect("cancelled transfer completes");
        assert_eq!(report.get("cancelled").and_then(Json::as_bool), Some(true));
        assert_eq!(
            report
                .get("totals")
                .and_then(|t| t.get("cancelled"))
                .and_then(Json::as_u64),
            Some(2)
        );
        let state = read_state().expect("cancelled run keeps its state");
        assert_eq!(state.get("cancelled").and_then(Json::as_bool), Some(true));

        let resumed = run_op(request, None).expect("resumed transfer runs");
        assert_eq!(
            resumed
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(2)
        );
    }

    #[test]
    fn scan_reports_a_named_destination() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-scan");
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();
        let report = run_op(
            Json::object(vec![
                ("action", Json::Str("scan".into())),
                ("destination", Json::Str(destination.display().to_string())),
            ]),
            None,
        )
        .expect("scan reads");
        assert_eq!(report.get("action").and_then(Json::as_str), Some("scan"));
        let destinations = report.get("destinations").and_then(Json::as_array).unwrap();
        assert_eq!(destinations.len(), 1);
        assert_eq!(
            destinations[0].get("path").and_then(Json::as_str),
            Some(destination.display().to_string().as_str())
        );
        assert!(destinations[0]
            .get("free_bytes")
            .and_then(Json::as_u64)
            .is_some());
    }

    /// Writes a 24-bit `WAVE_FORMAT_PCM` (tag 1) WAV file with exact 24-bit
    /// sample values containing nonzero low bytes (which 16-bit truncation
    /// would destroy).
    fn wav_24bit_pcm_fixture(dir: &Path, name: &str, rate: u32, samples: &[i32]) -> PathBuf {
        let path = dir.join(name);
        let data_len = (samples.len() * 3) as u32;
        let riff_len = 36 + data_len;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_len.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 3).to_le_bytes());
        out.extend_from_slice(&3u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes()[..3]);
        }
        fs::write(&path, out).expect("24-bit WAV fixture writes");
        path
    }

    /// Writes a 40-byte `WAVEFORMATEXTENSIBLE` (tag `0xFFFE`) WAV file with
    /// caller-controlled `cbSize`, `wValidBitsPerSample`, `dwChannelMask`,
    /// `SubFormat` GUID, and raw sample payload bytes.
    #[allow(clippy::too_many_arguments)]
    fn wav_extensible_fixture(
        dir: &Path,
        name: &str,
        rate: u32,
        channels: u16,
        container_bits: u16,
        cb_size: u16,
        valid_bits: u16,
        channel_mask: u32,
        subformat: [u8; 16],
        payload: &[u8],
    ) -> PathBuf {
        let path = dir.join(name);
        let fmt_len = 40u32;
        let data_len = payload.len() as u32;
        let block_align = channels * (container_bits / 8);
        let byte_rate = rate * u32::from(block_align);
        let riff_len = 4 + (8 + fmt_len) + (8 + data_len);
        let mut out = Vec::with_capacity((8 + riff_len) as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_len.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&fmt_len.to_le_bytes());
        out.extend_from_slice(&0xFFFEu16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&container_bits.to_le_bytes());
        out.extend_from_slice(&cb_size.to_le_bytes());
        out.extend_from_slice(&valid_bits.to_le_bytes());
        out.extend_from_slice(&channel_mask.to_le_bytes());
        out.extend_from_slice(&subformat);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(payload);
        fs::write(&path, out).expect("extensible WAV fixture writes");
        path
    }

    #[test]
    fn twenty_four_bit_wav_to_flac_and_back_preserves_precision_and_plan_size() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-24bit");
        let library = data.path.join("library");
        let destination = data.path.join("usb");
        fs::create_dir_all(&library).unwrap();
        fs::create_dir_all(&destination).unwrap();

        let rate = 8_000u32;
        let samples: Vec<i32> = (0..rate as i32)
            .map(|i| {
                // Nonzero lower 8 bits so 16-bit truncation would alter every sample.
                let s = ((i as f64 * 440.0 / f64::from(rate) * std::f64::consts::TAU).sin()
                    * 4_000_000.0)
                    .round() as i32;
                (s & !0xFF) | ((i & 0x7F) + 1)
            })
            .collect();
        wav_24bit_pcm_fixture(&library, "HiRes24.wav", rate, &samples);

        let report = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("HiRes24.wav".into())])),
                ("destination", Json::Str(destination.display().to_string())),
                ("format", Json::Str("flac".into())),
                ("verify", Json::Bool(true)),
            ]),
            None,
        )
        .expect("24-bit WAV to FLAC runs");
        assert_eq!(
            report
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        let flac_path = destination.join("HiRes24").join("HiRes24.flac");
        let flac_bytes = fs::read(&flac_path).unwrap();
        let (sr, ch, bps, decoded) = file_convert::decode_flac(&flac_bytes).unwrap();
        assert_eq!((sr, ch, bps), (rate, 1, 24));
        assert_eq!(decoded, samples);

        // Copy 24-bit FLAC back to library and verify plan & transfer to 24-bit WAV.
        fs::copy(&flac_path, library.join("HiRes24.flac")).unwrap();
        let wav_dest = data.path.join("usb-wav");
        fs::create_dir_all(&wav_dest).unwrap();
        let planned = run_op(
            Json::object(vec![
                ("action", Json::Str("plan".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("HiRes24.flac".into())])),
                ("destination", Json::Str(wav_dest.display().to_string())),
                ("format", Json::Str("wav".into())),
            ]),
            None,
        )
        .expect("24-bit FLAC to WAV plan runs");
        // 8000 samples * 1 ch * 3 bytes + 44 byte RIFF WAVE header = 24,044 bytes.
        assert_eq!(
            planned
                .get("capacity")
                .and_then(|c| c.get("required_bytes"))
                .and_then(Json::as_u64),
            Some(44 + u64::from(rate) * 3)
        );

        let to_wav = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("HiRes24.flac".into())])),
                ("destination", Json::Str(wav_dest.display().to_string())),
                ("format", Json::Str("wav".into())),
                ("verify", Json::Bool(true)),
            ]),
            None,
        )
        .expect("24-bit FLAC to WAV runs");
        assert_eq!(
            to_wav
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        let wav_out = wav_dest.join("HiRes24").join("HiRes24.wav");
        let (wsr, wch, wbps, wpcm) = file_convert::read_wav(&wav_out).unwrap();
        assert_eq!((wsr, wch, wbps), (rate, 1, 24));
        assert_eq!(wpcm, samples);
    }

    #[test]
    fn waveformatextensible_parses_full_header_and_rejects_malformed_fields() {
        const SUBTYPE_PCM: [u8; 16] = [
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ];
        const SUBTYPE_FLOAT: [u8; 16] = [
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ];

        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-extensible");
        let library = data.path.join("library");
        let destination = data.path.join("usb");
        fs::create_dir_all(&library).unwrap();
        fs::create_dir_all(&destination).unwrap();

        // 1. Valid stereo 24-bit-in-32-bit WAVEFORMATEXTENSIBLE PCM (cbSize=22, valid=24, mask=FL|FR).
        let samples_24: Vec<i32> = vec![
            0x123456, -0x234567, 0x000105, -0x000207, 0x7F0001, -0x7F0003,
        ];
        let mut payload_32 = Vec::with_capacity(samples_24.len() * 4);
        for &s in &samples_24 {
            // Left-justified 24-bit sample in 32-bit container with non-zero pad byte 0xA5.
            payload_32.extend_from_slice(&((s << 8) | 0xA5).to_le_bytes());
        }
        let valid_ext = wav_extensible_fixture(
            &library,
            "Ext24In32.wav",
            48_000,
            2,
            32,
            22,
            24,
            0x0000_0003,
            SUBTYPE_PCM,
            &payload_32,
        );
        let info = file_convert::probe_wav_info(&valid_ext).expect("valid extensible probes");
        assert_eq!(info.container_bits, 32);
        assert_eq!(info.valid_bits, 24);
        assert_eq!(info.channel_mask, 0x0000_0003);
        let (_, ch, bps, decoded_wav) = file_convert::read_wav(&valid_ext).unwrap();
        assert_eq!((ch, bps), (2, 24));
        assert_eq!(decoded_wav, samples_24);

        // 2. Valid 20-bit-in-24-bit PCM clears undefined bottom 4 bits.
        let mut payload_20 = Vec::new();
        // Top 20 bits = 0x12345, bottom 4 undefined pad bits = 0xF -> should read as 0x123450.
        payload_20.extend_from_slice(&0x12_345Fi32.to_le_bytes()[..3]);
        let valid_20 = wav_extensible_fixture(
            &library,
            "Ext20In24.wav",
            48_000,
            1,
            24,
            22,
            20,
            0x0000_0004,
            SUBTYPE_PCM,
            &payload_20,
        );
        let (_, _, bps20, pcm20) = file_convert::read_wav(&valid_20).unwrap();
        assert_eq!(bps20, 24);
        assert_eq!(pcm20, vec![0x12_3450]);

        // 3. Valid 32-bit IEEE float WAVEFORMATEXTENSIBLE transfers to 24-bit FLAC.
        let mut payload_f32 = Vec::new();
        for f in [0.0f32, 0.5, -0.5, 0.25] {
            payload_f32.extend_from_slice(&f.to_le_bytes());
        }
        wav_extensible_fixture(
            &library,
            "ExtFloat32.wav",
            48_000,
            2,
            32,
            22,
            32,
            0x0000_0003,
            SUBTYPE_FLOAT,
            &payload_f32,
        );
        let flac_rep = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                (
                    "items",
                    Json::Array(vec![Json::Str("ExtFloat32.wav".into())]),
                ),
                ("destination", Json::Str(destination.display().to_string())),
                ("format", Json::Str("flac".into())),
                ("verify", Json::Bool(true)),
            ]),
            None,
        )
        .expect("extensible float32 transfers");
        assert_eq!(
            flac_rep
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        let (_, fch, fbps, _) = file_convert::decode_flac(
            &fs::read(destination.join("ExtFloat32").join("ExtFloat32.flac")).unwrap(),
        )
        .unwrap();
        assert_eq!((fch, fbps), (2, 24));

        // 4. Reject invalid cbSize (< 22).
        let bad_cb = wav_extensible_fixture(
            &library,
            "BadCbSize.wav",
            48_000,
            2,
            24,
            8,
            24,
            0x0000_0003,
            SUBTYPE_PCM,
            &[0u8; 6],
        );
        assert!(file_convert::probe_wav_info(&bad_cb).is_err());

        // 5. Reject wValidBitsPerSample > wBitsPerSample.
        let bad_valid = wav_extensible_fixture(
            &library,
            "BadValidBits.wav",
            48_000,
            2,
            24,
            22,
            32,
            0x0000_0003,
            SUBTYPE_PCM,
            &[0u8; 6],
        );
        assert!(file_convert::probe_wav_info(&bad_valid).is_err());

        // 6. Reject dwChannelMask with reserved bits or more speakers than channels.
        let bad_mask_reserved = wav_extensible_fixture(
            &library,
            "BadMaskReserved.wav",
            48_000,
            2,
            24,
            22,
            24,
            0x0004_0000,
            SUBTYPE_PCM,
            &[0u8; 6],
        );
        assert!(file_convert::probe_wav_info(&bad_mask_reserved).is_err());

        let bad_mask_count = wav_extensible_fixture(
            &library,
            "BadMaskCount.wav",
            48_000,
            2,
            24,
            22,
            24,
            0x0000_0007, // 3 speaker bits for 2 channels
            SUBTYPE_PCM,
            &[0u8; 6],
        );
        assert!(file_convert::probe_wav_info(&bad_mask_count).is_err());

        // 7. Reject bogus SubFormat GUID that only matches the first two bytes (0x0001).
        let mut bogus_guid = SUBTYPE_PCM;
        bogus_guid[15] ^= 0xFF;
        let bad_guid = wav_extensible_fixture(
            &library,
            "BadGuidTail.wav",
            48_000,
            2,
            24,
            22,
            24,
            0x0000_0003,
            bogus_guid,
            &[0u8; 6],
        );
        assert!(file_convert::probe_wav_info(&bad_guid).is_err());

        // 8. Reject truncated 26-byte WAVEFORMATEXTENSIBLE fmt chunk.
        let mut trunc = Vec::new();
        trunc.extend_from_slice(b"RIFF");
        trunc.extend_from_slice(&52u32.to_le_bytes());
        trunc.extend_from_slice(b"WAVE");
        trunc.extend_from_slice(b"fmt ");
        trunc.extend_from_slice(&26u32.to_le_bytes());
        trunc.extend_from_slice(&0xFFFEu16.to_le_bytes());
        trunc.extend_from_slice(&2u16.to_le_bytes());
        trunc.extend_from_slice(&48_000u32.to_le_bytes());
        trunc.extend_from_slice(&288_000u32.to_le_bytes());
        trunc.extend_from_slice(&6u16.to_le_bytes());
        trunc.extend_from_slice(&24u16.to_le_bytes());
        trunc.extend_from_slice(&22u16.to_le_bytes());
        trunc.extend_from_slice(&24u16.to_le_bytes());
        trunc.extend_from_slice(&3u32.to_le_bytes());
        trunc.extend_from_slice(&1u16.to_le_bytes());
        trunc.extend_from_slice(b"data");
        trunc.extend_from_slice(&6u32.to_le_bytes());
        trunc.extend_from_slice(&[0u8; 6]);
        let trunc_path = library.join("TruncExt.wav");
        fs::write(&trunc_path, trunc).unwrap();
        assert!(file_convert::probe_wav_info(&trunc_path).is_err());
    }

    #[test]
    fn disconnected_or_unavailable_destination_emits_real_warning_and_recovers() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-disconnect-warning");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        audio_fixture(&library, "First.wav", 440.0, 1);
        audio_fixture(&library, "Second.wav", 880.0, 1);

        // 1. Mid-transfer disconnect: destination disappears right after First.wav finishes.
        let usb = data.path.join("usb");
        fs::create_dir_all(&usb).unwrap();
        let disconnected_backup = data.path.join("usb-unplugged");
        let request = Json::object(vec![
            ("action", Json::Str("transfer".into())),
            ("root", Json::Str(library.display().to_string())),
            (
                "items",
                Json::Array(vec![
                    Json::Str("First.wav".into()),
                    Json::Str("Second.wav".into()),
                ]),
            ),
            ("destination", Json::Str(usb.display().to_string())),
            ("workers", Json::UInt(1)),
            ("verify", Json::Bool(true)),
        ]);
        let mid_disconnect = transfer_with_progress(&request, None, &|done| {
            if done == 1 {
                fs::rename(&usb, &disconnected_backup).unwrap();
            }
        })
        .expect("mid-transfer disconnect returns a truthful report instead of crashing");
        assert!(
            !usb.exists(),
            "disconnected mount path must not be silently recreated"
        );
        assert_eq!(
            mid_disconnect
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        assert_eq!(
            mid_disconnect
                .get("totals")
                .and_then(|t| t.get("failed"))
                .and_then(Json::as_u64),
            Some(1)
        );
        let warnings = mid_disconnect
            .get("warnings")
            .and_then(Json::as_array)
            .expect("warnings array");
        assert!(
            warnings.iter().any(|w| {
                w.as_str()
                    .is_some_and(|text| text.contains("disconnected") || text.contains("unavailable"))
            }),
            "mid-transfer disconnect must emit a warning: {warnings:?}"
        );

        // Reconnect destination and verify resumption finishes Second.wav without re-copying First.wav.
        fs::rename(&disconnected_backup, &usb).unwrap();
        let resumed = run_op(request.clone(), None).expect("reconnected transfer resumes");
        assert_eq!(
            resumed
                .get("totals")
                .and_then(|t| t.get("resumed"))
                .and_then(Json::as_u64),
            Some(1)
        );
        assert_eq!(
            resumed
                .get("totals")
                .and_then(|t| t.get("transferred"))
                .and_then(Json::as_u64),
            Some(1)
        );
        assert_eq!(
            resumed
                .get("totals")
                .and_then(|t| t.get("failed"))
                .and_then(Json::as_u64),
            Some(0)
        );

        // 2. Destination unavailable before transfer (missing path and non-folder path).
        let missing_usb = data.path.join("unplugged-drive");
        let missing_report = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("First.wav".into())])),
                ("destination", Json::Str(missing_usb.display().to_string())),
                ("workers", Json::UInt(1)),
            ]),
            None,
        )
        .expect("missing destination reports failure and warning");
        assert!(!missing_usb.exists());
        assert_eq!(
            missing_report
                .get("totals")
                .and_then(|t| t.get("failed"))
                .and_then(Json::as_u64),
            Some(1)
        );
        let missing_warnings = missing_report
            .get("warnings")
            .and_then(Json::as_array)
            .unwrap();
        assert!(
            missing_warnings.iter().any(|w| {
                w.as_str()
                    .is_some_and(|text| text.contains("disconnected") || text.contains("unavailable"))
            }),
            "missing destination must emit a warning: {missing_warnings:?}"
        );

        let blocking_file = data.path.join("not-a-folder");
        fs::write(&blocking_file, b"occupied").unwrap();
        let file_report = run_op(
            Json::object(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("First.wav".into())])),
                (
                    "destination",
                    Json::Str(blocking_file.display().to_string()),
                ),
                ("workers", Json::UInt(1)),
            ]),
            None,
        )
        .expect("non-folder destination reports failure and warning");
        assert_eq!(
            file_report
                .get("totals")
                .and_then(|t| t.get("failed"))
                .and_then(Json::as_u64),
            Some(1)
        );
        let file_warnings = file_report
            .get("warnings")
            .and_then(Json::as_array)
            .unwrap();
        assert!(
            file_warnings.iter().any(|w| {
                w.as_str()
                    .is_some_and(|text| text.contains("unavailable") && text.contains("not a folder"))
            }),
            "non-folder destination must emit a warning: {file_warnings:?}"
        );

        // 3. Plan also warns when destination is currently disconnected.
        let missing_plan = run_op(
            Json::object(vec![
                ("action", Json::Str("plan".into())),
                ("root", Json::Str(library.display().to_string())),
                ("items", Json::Array(vec![Json::Str("First.wav".into())])),
                ("destination", Json::Str(missing_usb.display().to_string())),
            ]),
            None,
        )
        .expect("plan warns about disconnected destination");
        let plan_warnings = missing_plan
            .get("warnings")
            .and_then(Json::as_array)
            .unwrap();
        assert!(
            plan_warnings.iter().any(|w| {
                w.as_str()
                    .is_some_and(|text| text.contains("disconnected") || text.contains("unavailable"))
            }),
            "plan must warn when destination is disconnected: {plan_warnings:?}"
        );

        // 4. Device ID mismatch (volume unmounted/remounted mid-transfer) is detected on Unix.
        #[cfg(unix)]
        {
            let actual_dev = destination_device_id(&usb).expect("dev id");
            let mismatch = check_destination_available(&usb, Some(actual_dev.wrapping_add(1)))
                .expect_err("volume device change must be reported");
            assert!(
                mismatch.contains("disconnected") && mismatch.contains("different volume"),
                "{mismatch}"
            );
        }
    }
}
