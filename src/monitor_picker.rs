//! The binding of the capture monitor picker widget.
//!
//! The widget picks the monitors a capture focuses on, draws the crop the
//! capture writes in physical pixels, and lets an optional adviser tighten
//! the measured crop. The measurement is the authority and always complete:
//! with no adviser configured the measured crop stands and the answer says
//! the AI door is closed.
//!
//! The module carries its own reading of the declaration format so it binds
//! the widget on its own: the document is parsed, checked slot by slot and
//! node by node. Design validation also checks its declared digest.

use std::collections::BTreeMap;
use std::fmt;

/// The declaration of the capture monitor picker, embedded from the design
/// tree so the binding and the widget can never drift apart.
pub const DECLARATION: &str =
    include_str!("../design/widgets/widget.disc-library.capture-monitor-picker.dzv3");

/// The relative path of the shipped declaration inside `design/widgets`.
pub const DOCUMENT_PATH: &str = concat!(
    "design",
    "/widgets/widget.disc-library.capture-monitor-picker.dzv3"
);

/// The identifier of the widget this module binds.
pub const WIDGET_ID: &str = "widget.disc-library.capture-monitor-picker";

/// The source format every declaration in the design tree carries.
const SOURCE_FORMAT: &str = "dazzle.source.v3";

/// The host contract format the universal host carries.
const HOST_FORMAT: &str = "dazzle.universal-host.v1";

/// The universal host identifier every declaration names.
const HOST_ID: &str = "host.dazzle.universal";

/// The name of the widget slot catalog.
const CATALOG_NAME: &str = "slot_catalog.widget";

/// The schema version of the widget slot catalog.
const CATALOG_SCHEMA_VERSION: i64 = 2;

/// The data contracts this binding consumes from the capture engine.
pub const DATA_CONTRACTS: [&str; 2] = ["capture.monitor.focus", "capture.crop.bounds"];

/// The actions the widget declares, in the order the catalog carries them.
pub const ACTIONS: [&str; 5] = [
    "apply_crop",
    "reset_crop",
    "detect_crop",
    "accept_crop",
    "refresh_sources",
];

/// What can stop the declaration from binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindingError {
    /// The document is not the JSON the format carries.
    Parse(String),
    /// A field is missing or carries the wrong shape.
    Field(String),
    /// The content digest does not match the document.
    Digest(String),
    /// A slot departs from the catalog.
    Slot(String),
    /// User-facing text departs from the product rules.
    Text(String),
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BindingError::Parse(message) => write!(f, "the declaration cannot be read: {message}"),
            BindingError::Field(message) => {
                write!(f, "the declaration departs from the contract: {message}")
            }
            BindingError::Digest(message) => {
                write!(f, "the declaration digest does not bind: {message}")
            }
            BindingError::Slot(message) => write!(
                f,
                "the declaration departs from the slot catalog: {message}"
            ),
            BindingError::Text(message) => {
                write!(
                    f,
                    "the declaration carries user-facing text that is not neutral: {message}"
                )
            }
        }
    }
}

impl std::error::Error for BindingError {}

// ---------------------------------------------------------------------------
// The document reading the binding carries
// ---------------------------------------------------------------------------

/// The values the declaration format carries.
#[derive(Clone, Debug, PartialEq)]
enum Value {
    /// The null value.
    Null,
    /// A boolean.
    Bool(bool),
    /// A whole number.
    Number(i64),
    /// A number with a fractional part.
    Float(f64),
    /// Text.
    Text(String),
    /// An ordered list.
    Array(Vec<Value>),
    /// A map with sorted keys, where a repeated key keeps its last value.
    Object(BTreeMap<String, Value>),
}

impl Value {
    fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Value::Object(map) => Some(map),
            _ => None,
        }
    }

    fn as_object_mut(&mut self) -> Option<&mut BTreeMap<String, Value>> {
        match self {
            Value::Object(map) => Some(map),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&Vec<Value>> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Value::Text(text) => Some(text),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Number(number) => Some(*number),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }
}

/// The cursor of the document reader.
struct Parser {
    chars: Vec<char>,
    position: usize,
}

impl Parser {
    fn new(text: &str) -> Parser {
        Parser {
            chars: text.chars().collect(),
            position: 0,
        }
    }

    fn skip_space(&mut self) {
        while self.position < self.chars.len() {
            match self.chars[self.position] {
                ' ' | '\t' | '\n' | '\r' => self.position += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.position).copied()
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_space();
        match self.peek() {
            None => Err("the document ends in the middle of a value".to_owned()),
            Some('{') => self.parse_object(),
            Some('[') => self.parse_array(),
            Some('"') => Ok(Value::Text(self.parse_string()?)),
            Some('t') => {
                self.expect_word("true")?;
                Ok(Value::Bool(true))
            }
            Some('f') => {
                self.expect_word("false")?;
                Ok(Value::Bool(false))
            }
            Some('n') => {
                self.expect_word("null")?;
                Ok(Value::Null)
            }
            Some(character) if character == '-' || character.is_ascii_digit() => {
                self.parse_number()
            }
            Some(character) => Err(format!(
                "the document carries the character {character} at byte {}",
                self.position
            )),
        }
    }

    fn expect_word(&mut self, word: &str) -> Result<(), String> {
        for expected in word.chars() {
            match self.peek() {
                Some(found) if found == expected => self.position += 1,
                _ => return Err(format!("the document does not carry {word}")),
            }
        }
        Ok(())
    }

    fn parse_object(&mut self) -> Result<Value, String> {
        self.position += 1;
        let mut map = BTreeMap::new();
        self.skip_space();
        if self.peek() == Some('}') {
            self.position += 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_space();
            if self.peek() != Some('"') {
                return Err("an object key is not text".to_owned());
            }
            let key = self.parse_string()?;
            self.skip_space();
            if self.peek() != Some(':') {
                return Err(format!("the object key {key} carries no value"));
            }
            self.position += 1;
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_space();
            match self.peek() {
                Some(',') => self.position += 1,
                Some('}') => {
                    self.position += 1;
                    return Ok(Value::Object(map));
                }
                _ => return Err("an object does not close".to_owned()),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Value, String> {
        self.position += 1;
        let mut items = Vec::new();
        self.skip_space();
        if self.peek() == Some(']') {
            self.position += 1;
            return Ok(Value::Array(items));
        }
        loop {
            let value = self.parse_value()?;
            items.push(value);
            self.skip_space();
            match self.peek() {
                Some(',') => self.position += 1,
                Some(']') => {
                    self.position += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err("an array does not close".to_owned()),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.position += 1;
        let mut out = String::new();
        loop {
            let character = self
                .peek()
                .ok_or_else(|| "a string does not close".to_owned())?;
            self.position += 1;
            match character {
                '"' => return Ok(out),
                '\\' => {
                    let escape = self
                        .peek()
                        .ok_or_else(|| "a string does not close".to_owned())?;
                    self.position += 1;
                    match escape {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{8}'),
                        'f' => out.push('\u{c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let first = self.read_hex4()?;
                            let character = if (0xD800..0xDC00).contains(&first) {
                                self.read_low_surrogate(first)?
                            } else if (0xDC00..0xE000).contains(&first) {
                                return Err("a lone low surrogate is not a character".to_owned());
                            } else {
                                first
                            };
                            match char::from_u32(character) {
                                Some(decoded) => out.push(decoded),
                                None => return Err("a string escape is not a character".to_owned()),
                            }
                        }
                        _ => return Err("a string escape is not known".to_owned()),
                    }
                }
                _ => out.push(character),
            }
        }
    }

    fn read_low_surrogate(&mut self, high: u32) -> Result<u32, String> {
        if self.peek() != Some('\\') {
            return Err("a surrogate pair does not close".to_owned());
        }
        self.position += 1;
        if self.peek() != Some('u') {
            return Err("a surrogate pair does not close".to_owned());
        }
        self.position += 1;
        let low = self.read_hex4()?;
        if !(0xDC00..0xE000).contains(&low) {
            return Err("a surrogate pair does not close".to_owned());
        }
        Ok(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00))
    }

    fn read_hex4(&mut self) -> Result<u32, String> {
        let mut value = 0u32;
        for _ in 0..4 {
            let character = self
                .peek()
                .ok_or_else(|| "a string escape ends early".to_owned())?;
            self.position += 1;
            let digit = character.to_digit(16);
            match digit {
                Some(digit) => value = value * 16 + digit,
                None => return Err("a string escape is not hexadecimal".to_owned()),
            }
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Value, String> {
        let start = self.position;
        if self.peek() == Some('-') {
            self.position += 1;
        }
        let mut digits = 0;
        while self
            .peek()
            .map(|character| character.is_ascii_digit())
            .unwrap_or(false)
        {
            self.position += 1;
            digits += 1;
        }
        if digits == 0 {
            return Err("the document carries a number without digits".to_owned());
        }
        let mut fractional = false;
        if self.peek() == Some('.') {
            fractional = true;
            self.position += 1;
            while self
                .peek()
                .map(|character| character.is_ascii_digit())
                .unwrap_or(false)
            {
                self.position += 1;
            }
        }
        let mut exponent = false;
        if matches!(self.peek(), Some('e') | Some('E')) {
            exponent = true;
            self.position += 1;
            if matches!(self.peek(), Some('+') | Some('-')) {
                self.position += 1;
            }
            while self
                .peek()
                .map(|character| character.is_ascii_digit())
                .unwrap_or(false)
            {
                self.position += 1;
            }
        }
        let text: String = self.chars[start..self.position].iter().collect();
        if fractional || exponent {
            text.parse::<f64>().map(Value::Float).map_err(|error| {
                format!("the document carries a number that is not finite: {error}")
            })
        } else {
            text.parse::<i64>().map(Value::Number).map_err(|error| {
                format!("the document carries a number that is too large: {error}")
            })
        }
    }
}

/// Read one JSON document.
fn parse_json(text: &str) -> Result<Value, String> {
    let mut parser = Parser::new(text);
    let value = parser.parse_value()?;
    parser.skip_space();
    if parser.position != parser.chars.len() {
        return Err("the document carries text after the value".to_owned());
    }
    Ok(value)
}

/// Write one value the canonical way: sorted object keys, no spacing, and
/// the escapes the digest is computed over.
fn canonical(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::Float(number) => out.push_str(&number.to_string()),
        Value::Text(text) => write_escaped(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_escaped(key, out);
                out.push(':');
                write_canonical(item, out);
            }
            out.push('}');
        }
    }
}

fn write_escaped(text: &str, out: &mut String) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            character if (character as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => out.push(character),
        }
    }
    out.push('"');
}

/// The first JSON object an answer carries.
///
/// Models sometimes wrap the object in prose or code fences. The first
/// balanced span from the first brace is taken; a truncated object is never
/// guessed.
fn json_object(answer: &str) -> Result<BTreeMap<String, Value>, String> {
    let start = answer
        .find('{')
        .ok_or_else(|| "Expected a JSON object".to_owned())?;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    let mut end = None;
    for (offset, &byte) in answer.as_bytes().iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(offset + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    match end {
        Some(end) => {
            let value = parse_json(&answer[start..end])?;
            value
                .as_object()
                .cloned()
                .ok_or_else(|| "The answer carries no JSON object".to_owned())
        }
        None => Err("The answer carries no complete JSON object".to_owned()),
    }
}

// ---------------------------------------------------------------------------
// The digest the declaration binds
// ---------------------------------------------------------------------------

/// The SHA-256 round constants.
const SHA256_KEYS: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// The SHA-256 digest of the bytes, as lower hex.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut state = [
        0x6a09e667u32,
        0xbb67ae85,
        0x3c6ef372,
        0xa54ff53a,
        0x510e527f,
        0x9b05688c,
        0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut data = bytes.to_vec();
    let bits = (bytes.len() as u64).wrapping_mul(8);
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bits.to_be_bytes());
    for block in data.chunks(64) {
        let mut words = [0u32; 64];
        for index in 0..16 {
            words[index] = u32::from_be_bytes([
                block[index * 4],
                block[index * 4 + 1],
                block[index * 4 + 2],
                block[index * 4 + 3],
            ]);
        }
        for index in 16..64 {
            let west = words[index - 15];
            let s0 = west.rotate_right(7) ^ west.rotate_right(18) ^ (west >> 3);
            let east = words[index - 2];
            let s1 = east.rotate_right(17) ^ east.rotate_right(19) ^ (east >> 10);
            words[index] = words[index - 16]
                .wrapping_add(s0)
                .wrapping_add(words[index - 7])
                .wrapping_add(s1);
        }
        let mut working = state;
        for index in 0..64 {
            let s1 = working[4].rotate_right(6)
                ^ working[4].rotate_right(11)
                ^ working[4].rotate_right(25);
            let choose = (working[4] & working[5]) ^ ((!working[4]) & working[6]);
            let first = working[7]
                .wrapping_add(s1)
                .wrapping_add(choose)
                .wrapping_add(SHA256_KEYS[index])
                .wrapping_add(words[index]);
            let s0 = working[0].rotate_right(2)
                ^ working[0].rotate_right(13)
                ^ working[0].rotate_right(22);
            let majority =
                (working[0] & working[1]) ^ (working[0] & working[2]) ^ (working[1] & working[2]);
            let second = s0.wrapping_add(majority);
            working[7] = working[6];
            working[6] = working[5];
            working[5] = working[4];
            working[4] = working[3].wrapping_add(first);
            working[3] = working[2];
            working[2] = working[1];
            working[1] = working[0];
            working[0] = first.wrapping_add(second);
        }
        for index in 0..8 {
            state[index] = state[index].wrapping_add(working[index]);
        }
    }
    let mut out = String::with_capacity(64);
    for word in state {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

/// The digest of one document: the SHA-256 of its canonical form with the
/// `content_digest` field removed, behind the `sha256:` prefix.
fn content_digest(document: &Value) -> String {
    let mut body = document.clone();
    if let Some(map) = body.as_object_mut() {
        map.remove("content_digest");
    }
    format!("sha256:{}", sha256_hex(canonical(&body).as_bytes()))
}

// ---------------------------------------------------------------------------
// The slot catalog and the declaration contract
// ---------------------------------------------------------------------------

/// One slot of the widget catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogSlot {
    /// The name the declaration binds its children to.
    pub id: &'static str,
    /// The type the catalog gives the slot.
    pub kind: &'static str,
    /// The position of the slot in catalog order.
    pub order: i32,
    /// Fewest children the slot holds.
    pub minimum: i32,
    /// Most children the slot holds.
    pub maximum: i32,
    /// Whether the slot is marked optional.
    pub optional: bool,
    /// Surface classes that may nest into the slot.
    pub nesting: &'static [&'static str],
}

/// The slots `slot_catalog.widget` declares, in catalog order.
pub const WIDGET_CATALOG: [CatalogSlot; 5] = [
    CatalogSlot {
        id: "content",
        kind: "widget_content",
        order: 0,
        minimum: 0,
        maximum: 64,
        optional: true,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "decoration",
        kind: "widget_decoration",
        order: 1,
        minimum: 0,
        maximum: 32,
        optional: true,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "status",
        kind: "widget_status",
        order: 2,
        minimum: 0,
        maximum: 1,
        optional: true,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "actions",
        kind: "widget_actions",
        order: 3,
        minimum: 0,
        maximum: 32,
        optional: true,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "future_extensions",
        kind: "future_extension_family",
        order: 4,
        minimum: 0,
        maximum: 16,
        optional: true,
        nesting: &["widget", "resource"],
    },
];

/// The product label rule: a neutral domain label names no vendor, no model,
/// no product generation and no internal vocabulary.
const FORBIDDEN_LABELS: [&str; 16] = [
    "dazzle",
    "advanced",
    "native",
    "sota",
    "queen",
    "gpt",
    "claude",
    "gemini",
    "llama",
    "openai",
    "anthropic",
    "google",
    "mistral",
    "deepseek",
    "grok",
    "obs",
];

/// The product rule on user-facing text: the words no piece of it may carry
/// as a substring, so a label naming something else is never drawn.
const FORBIDDEN_USER_TOKENS: [&str; 24] = [
    "dazzle",
    "advanced",
    "native",
    "sota",
    "queen",
    "obs",
    "gpt",
    "grok",
    "qwen",
    "claude",
    "minimax",
    "openai",
    "anthropic",
    "google",
    "mistral",
    "cursor",
    "codex",
    "alibaba",
    "deepseek",
    "llama",
    "gemini",
    "copilot",
    "chatgpt",
    "cuda",
];

/// The keys a piece of user-facing text sits under, wherever they appear.
const USER_TEXT_KEYS: [&str; 13] = [
    "title",
    "description",
    "name",
    "label",
    "summary",
    "empty_state",
    "error_state",
    "unsupported_state",
    "offline_state",
    "over_budget_state",
    "unmeasured_state",
    "overflow_state",
    "summary_format",
];

/// One validated node from the widget declaration's object tree, carrying
/// its slot, component kind, widget class, layout order, action command,
/// child indices, and typed text/number/boolean properties so the live UI
/// renders directly from the widget declaration without hardcoded drift.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredNode {
    pub id: String,
    pub stable_id: String,
    pub slot: String,
    pub kind: String,
    pub widget_class: String,
    pub order: i32,
    pub command: Option<String>,
    pub children: Vec<usize>,
    pub text_props: BTreeMap<String, String>,
    pub number_props: BTreeMap<String, i64>,
    pub bool_props: BTreeMap<String, bool>,
}

impl DeclaredNode {
    /// Read a string property declared on this node.
    pub fn text(&self, key: &str) -> Option<&str> {
        self.text_props.get(key).map(String::as_str)
    }

    /// Read a whole-number property declared on this node.
    pub fn number(&self, key: &str) -> Option<i64> {
        self.number_props.get(key).copied()
    }

    /// Read a boolean property declared on this node.
    pub fn flag(&self, key: &str) -> Option<bool> {
        self.bool_props.get(key).copied()
    }
}

/// The binding's view of the validated declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declaration {
    /// The stable identity of the widget.
    pub id: String,
    /// The title the surface shows.
    pub title: String,
    /// The description the surface shows.
    pub description: String,
    /// The actions the widget declares, in catalog order.
    pub actions: Vec<String>,
    /// The data contracts the widget consumes.
    pub data_contracts: Vec<String>,
    /// Every node of the validated widget object tree in walk order.
    pub nodes: Vec<DeclaredNode>,
    /// Every `_dip` and `_percent` layout token declared in the widget.
    pub tokens: BTreeMap<String, i64>,
}

impl Declaration {
    /// Look up one declared node by its stable widget node identifier.
    pub fn node(&self, id: &str) -> Option<&DeclaredNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Direct children of the root node bound to `slot`, sorted by declared order.
    pub fn slot_children(&self, slot: &str) -> Vec<&DeclaredNode> {
        let Some(root) = self.nodes.first() else {
            return Vec::new();
        };
        let mut items: Vec<&DeclaredNode> = root
            .children
            .iter()
            .filter_map(|&idx| self.nodes.get(idx))
            .filter(|n| n.slot == slot)
            .collect();
        items.sort_by_key(|n| n.order);
        items
    }

    /// Direct children of `parent`, sorted by declared order.
    pub fn children_of<'a>(&'a self, parent: &DeclaredNode) -> Vec<&'a DeclaredNode> {
        let mut items: Vec<&DeclaredNode> = parent
            .children
            .iter()
            .filter_map(|&idx| self.nodes.get(idx))
            .collect();
        items.sort_by_key(|n| n.order);
        items
    }

    /// Look up the action button node carrying `command` in the `actions` slot.
    pub fn action_node(&self, command: &str) -> Option<&DeclaredNode> {
        self.nodes
            .iter()
            .find(|n| n.slot == "actions" && n.command.as_deref() == Some(command))
    }

    /// Look up a numeric `_dip` / `_percent` layout token for `owner` and `key`.
    pub fn token(&self, owner: &str, key: &str, fallback: i64) -> i64 {
        let path = format!("{owner}/{key}");
        self.tokens
            .get(&path)
            .copied()
            .or_else(|| self.node(owner).and_then(|n| n.number(key)))
            .unwrap_or(fallback)
    }
}

/// Validate the embedded declaration of the capture monitor picker.
pub fn validate() -> Result<Declaration, BindingError> {
    validate_source(DECLARATION)
}

/// Validate the shipped declaration on disk when found beside the executable,
/// current working directory, or repository root, falling back to the embedded
/// declaration when running as a standalone relocated binary.
pub fn diagnose_shipped_declaration() -> Result<Declaration, BindingError> {
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());
            if let Some(parent) = dir.parent() {
                roots.push(parent.to_path_buf());
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    roots.push(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    for root in roots {
        let candidate = root.join(DOCUMENT_PATH);
        if candidate.is_file() {
            let text = std::fs::read_to_string(&candidate).map_err(|error| {
                BindingError::Parse(format!(
                    "{} could not be read: {error}",
                    candidate.display()
                ))
            })?;
            return validate_source(&text);
        }
    }
    validate()
}

/// Bind the production widget to its compiled declaration. Nearby design files
/// are editable source material and do not control a running application.
pub fn validate_shipped_declaration() -> Result<Declaration, BindingError> {
    runtime_declaration()
}

/// Load the embedded capture monitor picker declaration for live runtime UI
/// construction without gating on a non-safety `content_digest` hash or
/// working-directory files.
pub fn load_runtime_declaration() -> Result<Declaration, BindingError> {
    validate_source_runtime(DECLARATION)
}

pub fn runtime_declaration() -> Result<Declaration, BindingError> {
    load_runtime_declaration()
}

/// Validate one declaration document structurally for live runtime surface
/// construction without gating on a non-safety `content_digest` hash.
pub fn validate_source_runtime(source: &str) -> Result<Declaration, BindingError> {
    read_source(source, false)
}

/// Validate one declaration document against the product contract, including
/// its authoring `content_digest` bookkeeping hash.
pub fn validate_source(source: &str) -> Result<Declaration, BindingError> {
    read_source(source, true)
}

/// Runtime uses the embedded control tree. The file digest belongs to the
/// declaration audit and cannot prevent unrelated pages from opening.
pub fn embedded_controls() -> Result<Declaration, BindingError> {
    read_source(DECLARATION, false)
}

#[cfg(test)]
fn validate_source_inner(source: &str, verify_digest: bool) -> Result<Declaration, BindingError> {
    read_source(source, verify_digest)
}

fn read_source(source: &str, authoring: bool) -> Result<Declaration, BindingError> {
    let value = parse_json(source).map_err(BindingError::Parse)?;
    let object = value
        .as_object()
        .ok_or_else(|| BindingError::Parse("the declaration is not an object".to_owned()))?;
    let id = required_text(object, "id", "the declaration")?;
    let format = object.get("format").and_then(Value::as_str);
    check(
        format == Some(SOURCE_FORMAT),
        BindingError::Field(format!(
            "{id} declares a format that is not {SOURCE_FORMAT}"
        )),
    )?;
    check(
        object.get("declaration_kind").and_then(Value::as_str) == Some("widget"),
        BindingError::Field(format!("{id} is not declared as a widget")),
    )?;
    check(
        object.get("surface_class").and_then(Value::as_str) == Some("widget"),
        BindingError::Field(format!("{id} does not declare the widget surface class")),
    )?;
    let title = required_text(object, "title", "the declaration")?;
    let description = required_text(object, "description", "the declaration")?;
    check_host_contract(object, &id)?;
    let slots = check_slots(object)?;
    let identity = match object.get("stable_id").and_then(Value::as_str) {
        Some(stable_id) => {
            check_stable_id(&id, stable_id)?;
            stable_id
        }
        None => {
            return Err(BindingError::Field(format!(
                "{id} declares no stable identifier"
            )));
        }
    };
    let mut walk = TreeWalk::default();
    let root = build(
        object
            .get("object_tree")
            .ok_or_else(|| BindingError::Field(format!("{id} declares no object tree")))?,
        &mut walk,
    )?;
    check_root(walk.nodes.first().expect("the root is built first"), &id)?;
    check(
        identity == walk.nodes[0].stable_id.as_str(),
        BindingError::Field(format!("{id} and its root disagree on the stable identity")),
    )?;
    collect_tokens(&value, &id, &mut walk.tokens)?;
    let actions = check_commands(&walk, &id)?;
    let declared_actions = object
        .get("actions")
        .and_then(Value::as_array)
        .ok_or_else(|| BindingError::Field(format!("{id} declares no actions")))?;
    check(
        declared_actions.is_empty(),
        BindingError::Field(format!(
            "{id} declares actions beside the buttons that carry them"
        )),
    )?;
    check_bounds(&walk, &slots, &id, root)?;
    check_data_contracts(object, &id)?;
    if authoring {
        let labels = collect_labels(&mut walk, object)?;
        check_user_rules(&value, &id)?;
        check_state_matrix(object, &id)?;
        check_target_contract(object, &id)?;
        for label in &labels {
            if let Some(token) = forbidden_label(label) {
                return Err(BindingError::Text(format!(
                    "{id} carries the label {label:?}, which names {token:?}"
                )));
            }
            if let Some(version) = version_number(label) {
                return Err(BindingError::Text(format!(
                    "{id} carries the version {version:?} in user-facing text"
                )));
            }
        }
        let declared = object
            .get("content_digest")
            .and_then(Value::as_str)
            .ok_or_else(|| BindingError::Field(format!("{id} declares no content digest")))?;
        let computed = content_digest(&value);
        check(
            computed == declared,
            BindingError::Digest(format!(
                "{id} declares {declared}, the document digests to {computed}"
            )),
        )?;
    }
    let nodes = walk
        .nodes
        .into_iter()
        .map(|node| DeclaredNode {
            id: node.id,
            stable_id: node.stable_id,
            slot: node.slot,
            kind: node.kind,
            widget_class: node.widget_class,
            order: node.order,
            command: node.command,
            children: node.children,
            text_props: node.text_props,
            number_props: node.number_props,
            bool_props: node.bool_props,
        })
        .collect();
    Ok(Declaration {
        id,
        title,
        description,
        actions,
        data_contracts: DATA_CONTRACTS
            .iter()
            .map(|contract| (*contract).to_owned())
            .collect(),
        nodes,
        tokens: walk.tokens,
    })
}

/// One node of the object tree as the walk records it.
#[derive(Clone, Debug)]
struct WalkedNode {
    id: String,
    stable_id: String,
    slot: String,
    kind: String,
    widget_class: String,
    order: i32,
    command: Option<String>,
    children: Vec<usize>,
    text_props: BTreeMap<String, String>,
    number_props: BTreeMap<String, i64>,
    bool_props: BTreeMap<String, bool>,
}

/// The running state of the tree walk.
#[derive(Default)]
struct TreeWalk {
    nodes: Vec<WalkedNode>,
    labels: Vec<String>,
    tokens: BTreeMap<String, i64>,
}

/// Read one required string field.
fn required_text(
    object: &BTreeMap<String, Value>,
    key: &str,
    context: &str,
) -> Result<String, BindingError> {
    match object.get(key) {
        Some(Value::Text(text)) if !text.is_empty() => Ok(text.clone()),
        Some(Value::Text(_)) => Err(BindingError::Field(format!(
            "{context} carries an empty {key}"
        ))),
        Some(_) => Err(BindingError::Field(format!(
            "{context} carries a {key} that is not text"
        ))),
        None => Err(BindingError::Field(format!("{context} declares no {key}"))),
    }
}

fn check(condition: bool, error: BindingError) -> Result<(), BindingError> {
    if condition {
        Ok(())
    } else {
        Err(error)
    }
}

/// Check that a stable identifier is the identifier form the catalog requires.
fn check_stable_id(id: &str, stable_id: &str) -> Result<(), BindingError> {
    let characters: Vec<char> = stable_id.chars().collect();
    check(
        characters.len() == 36
            && [8, 13, 18, 23]
                .iter()
                .all(|index| characters[*index] == '-')
            && characters.iter().enumerate().all(|(index, character)| {
                matches!(index, 8 | 13 | 18 | 23) || character.is_ascii_hexdigit()
            }),
        BindingError::Field(format!(
            "{id} carries the stable identifier {stable_id}, which is not an identifier"
        )),
    )
}

/// The forbidden label a piece of user-facing text carries, if any.
fn forbidden_label(text: &str) -> Option<&'static str> {
    FORBIDDEN_LABELS
        .iter()
        .copied()
        .find(|token| carries_word(text, token))
}

/// Whether a piece of text carries a whole word, so that a label naming
/// something else is not caught by a substring of it.
fn carries_word(text: &str, word: &str) -> bool {
    text.to_ascii_lowercase()
        .split(|character: char| !character.is_ascii_alphanumeric())
        .any(|found| found == word)
}

/// The version a piece of user-facing text carries, if any.
fn version_number(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let mut start = None;
    for (index, byte) in bytes.iter().enumerate() {
        if byte.is_ascii_digit() || *byte == b'.' {
            start.get_or_insert(index);
        } else if let Some(begin) = start.take() {
            if let Some(found) = version_in(&text[begin..index]) {
                return Some(found);
            }
        }
    }
    if let Some(begin) = start {
        return version_in(&text[begin..]);
    }
    None
}

fn version_in(token: &str) -> Option<&str> {
    let parts: Vec<&str> = token.split('.').collect();
    let numbered = parts.len() >= 2
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()));
    numbered.then_some(token)
}

/// Check the host contract the declaration carries.
fn check_host_contract(object: &BTreeMap<String, Value>, id: &str) -> Result<(), BindingError> {
    let host = object
        .get("host_contract")
        .and_then(Value::as_object)
        .ok_or_else(|| BindingError::Field(format!("{id} declares no host contract")))?;
    check(
        host.get("surface_identity").and_then(Value::as_str) == Some(id),
        BindingError::Field(format!(
            "{id} and its host contract disagree on the surface identity"
        )),
    )?;
    let host_format = host.get("format").and_then(Value::as_str);
    check(
        host_format == Some(HOST_FORMAT),
        BindingError::Field(format!(
            "{id} carries a host format that is not {HOST_FORMAT}"
        )),
    )?;
    let host_id = host.get("host_id").and_then(Value::as_str);
    check(
        host_id == Some(HOST_ID),
        BindingError::Field(format!("{id} names a host that is not {HOST_ID}")),
    )?;
    let catalog = host
        .get("slot_catalog")
        .and_then(Value::as_object)
        .ok_or_else(|| BindingError::Field(format!("{id} declares no slot catalog")))?;
    check(
        catalog.get("catalog").and_then(Value::as_str) == Some(CATALOG_NAME),
        BindingError::Field(format!(
            "{id} claims a slot catalog that is not {CATALOG_NAME}"
        )),
    )?;
    check(
        catalog.get("schema_version").and_then(Value::as_i64) == Some(CATALOG_SCHEMA_VERSION),
        BindingError::Field(format!(
            "{id} claims a slot catalog schema that is not {CATALOG_SCHEMA_VERSION}"
        )),
    )?;
    Ok(())
}

/// Check the slots the declaration declares against the catalog, position by
/// position, and return the declared slots.
fn check_slots(object: &BTreeMap<String, Value>) -> Result<Vec<CatalogSlot>, BindingError> {
    let declared = object
        .get("slots")
        .and_then(Value::as_array)
        .ok_or_else(|| BindingError::Slot("the declaration declares no slots".to_owned()))?;
    check(
        declared.len() == WIDGET_CATALOG.len(),
        BindingError::Slot(format!(
            "the declaration declares {} slots, the catalog declares {}",
            declared.len(),
            WIDGET_CATALOG.len()
        )),
    )?;
    let mut slots = Vec::with_capacity(WIDGET_CATALOG.len());
    for (index, entry) in declared.iter().enumerate() {
        let expected = WIDGET_CATALOG[index];
        let entry = entry
            .as_object()
            .ok_or_else(|| BindingError::Slot(format!("slot {index} is not an object")))?;
        let slot_id = required_text(entry, "id", &format!("slot {index}"))?;
        check(
            slot_id == expected.id,
            BindingError::Slot(format!(
                "slot {index} is {slot_id}, the catalog declares {}",
                expected.id
            )),
        )?;
        let kind = required_text(entry, "type", &format!("slot {slot_id}"))?;
        check(
            kind == expected.kind,
            BindingError::Slot(format!(
                "slot {slot_id} is typed {kind}, not {}",
                expected.kind
            )),
        )?;
        let order = number(entry, "order", &format!("slot {slot_id}"))?;
        check(
            order as i32 == expected.order,
            BindingError::Slot(format!(
                "slot {slot_id} is ordered {order}, not {}",
                expected.order
            )),
        )?;
        let minimum = number(entry, "min_count", &format!("slot {slot_id}"))?;
        check(
            minimum as i32 == expected.minimum,
            BindingError::Slot(format!(
                "slot {slot_id} holds at least {minimum}, the catalog says {}",
                expected.minimum
            )),
        )?;
        let maximum = number(entry, "max_count", &format!("slot {slot_id}"))?;
        check(
            maximum as i32 == expected.maximum,
            BindingError::Slot(format!(
                "slot {slot_id} holds at most {maximum}, the catalog says {}",
                expected.maximum
            )),
        )?;
        let optional = entry
            .get("optional")
            .and_then(Value::as_bool)
            .ok_or_else(|| {
                BindingError::Slot(format!("slot {slot_id} declares no optional flag"))
            })?;
        check(
            optional == expected.optional,
            BindingError::Slot(format!("slot {slot_id} has the wrong optional flag")),
        )?;
        let nesting = entry
            .get("allowed_nesting")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                BindingError::Slot(format!("slot {slot_id} declares no allowed nesting"))
            })?;
        let nesting: Vec<&str> = nesting
            .iter()
            .map(|item| {
                item.as_str().ok_or_else(|| {
                    BindingError::Slot(format!(
                        "slot {slot_id} declares a nesting class that is not text"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        check(
            nesting.as_slice() == expected.nesting,
            BindingError::Slot(format!(
                "slot {slot_id} nests {nesting:?}, the catalog says {:?}",
                expected.nesting
            )),
        )?;
        slots.push(CatalogSlot {
            id: expected.id,
            kind: expected.kind,
            order: expected.order,
            minimum: expected.minimum,
            maximum: expected.maximum,
            optional: expected.optional,
            nesting: expected.nesting,
        });
    }
    Ok(slots)
}

/// Read one required whole number field.
fn number(object: &BTreeMap<String, Value>, key: &str, context: &str) -> Result<i64, BindingError> {
    match object.get(key).and_then(Value::as_i64) {
        Some(value) => Ok(value),
        None => Err(BindingError::Field(format!(
            "{context} carries a {key} that is not a whole number"
        ))),
    }
}

/// Read one object tree node and its children.
fn build(tree: &Value, walk: &mut TreeWalk) -> Result<usize, BindingError> {
    let node = tree
        .as_object()
        .ok_or_else(|| BindingError::Field("an object tree node is not an object".to_owned()))?;
    let id = required_text(node, "id", "an object tree node")?;
    let stable_id = required_text(node, "stable_id", &id)?;
    check_stable_id(&id, &stable_id)?;
    let slot = required_text(node, "slot", &id)?;
    let kind = required_text(node, "type", &id)?;
    check(
        kind.starts_with("component.") || kind.starts_with("resource."),
        BindingError::Field(format!(
            "{id} is typed {kind}, which is not a product component or resource"
        )),
    )?;
    let widget_class = required_text(node, "widget_class", &id)?;
    let layout = node
        .get("layout")
        .and_then(Value::as_object)
        .ok_or_else(|| BindingError::Field(format!("{id} declares no layout")))?;
    let order = number(layout, "order", &id)?;
    for key in ["minimum_width_dip", "minimum_height_dip"] {
        if let Some(value) = layout.get(key) {
            if !value.as_i64().is_some() {
                return Err(BindingError::Field(format!(
                    "{id} declares a {key} that is not a whole number"
                )));
            }
        }
    }
    let semantics = node.get("semantics").and_then(Value::as_object);
    for key in ["name", "description"] {
        if let Some(text) = semantics
            .and_then(|item| item.get(key))
            .and_then(Value::as_str)
        {
            walk.labels.push(text.to_owned());
        }
    }
    let command = match node.get("properties").and_then(Value::as_object) {
        Some(properties) => match properties.get("command") {
            None => None,
            Some(value) => Some(
                value
                    .as_str()
                    .ok_or_else(|| {
                        BindingError::Field(format!("{id} carries a command that is not text"))
                    })?
                    .to_owned(),
            ),
        },
        None => None,
    };
    let mut text_props = BTreeMap::new();
    let mut number_props = BTreeMap::new();
    let mut bool_props = BTreeMap::new();
    if let Some(properties) = node.get("properties").and_then(Value::as_object) {
        for (key, value) in properties {
            if let Some(text) = value.as_str() {
                text_props.insert(key.clone(), text.to_owned());
                if key.ends_with("_label") || matches!(key.as_str(), "title" | "label" | "summary")
                {
                    walk.labels.push(text.to_owned());
                }
            } else if let Some(num) = value.as_i64() {
                number_props.insert(key.clone(), num);
            } else if let Some(flag) = value.as_bool() {
                bool_props.insert(key.clone(), flag);
            }
        }
    }
    let index = walk.nodes.len();
    let stable_id_check = stable_id.clone();
    walk.nodes.push(WalkedNode {
        id: id.clone(),
        stable_id,
        slot,
        kind,
        widget_class,
        order: order as i32,
        command,
        children: Vec::new(),
        text_props,
        number_props,
        bool_props,
    });
    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for child in children {
            let child_index = build(child, walk)?;
            walk.nodes[index].children.push(child_index);
        }
    }
    let children = walk.nodes[index].children.clone();
    let mut orders: Vec<i32> = children
        .iter()
        .map(|&child| walk.nodes[child].order)
        .collect();
    orders.sort();
    check(
        orders.windows(2).all(|pair| pair[0] < pair[1]),
        BindingError::Field(format!("{id} declares child orders that repeat")),
    )?;
    check(
        walk.nodes
            .iter()
            .filter(|node| node.stable_id == stable_id_check)
            .count()
            <= 1,
        BindingError::Field(format!(
            "{id} carries the stable identifier {stable_id_check} more than once"
        )),
    )?;
    let id_seen = walk.nodes.iter().filter(|node| node.id == id).count();
    check(
        id_seen == 1,
        BindingError::Field(format!("{id} declares the node {id} twice")),
    )?;
    Ok(index)
}

/// Record every geometry token a declaration declares.
///
/// A token is any whole number under a key that ends in `_dip` or `_percent`,
/// attributed to the nearest node that declares an identifier.
fn collect_tokens(
    value: &Value,
    owner: &str,
    tokens: &mut BTreeMap<String, i64>,
) -> Result<(), BindingError> {
    match value {
        Value::Object(map) => {
            let owner = map.get("id").and_then(Value::as_str).unwrap_or(owner);
            for (key, item) in map {
                if key == "acceptance_scenarios" {
                    continue;
                }
                if key.ends_with("_dip") || key.ends_with("_percent") {
                    if let Some(value) = item.as_i64() {
                        let path = format!("{owner}/{key}");
                        match tokens.get(&path) {
                            Some(existing) if *existing != value => {
                                return Err(BindingError::Field(format!(
                                    "the declaration declares {path} twice"
                                )));
                            }
                            _ => {
                                tokens.insert(path, value);
                            }
                        }
                    }
                }
                collect_tokens(item, owner, tokens)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                collect_tokens(item, owner, tokens)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Collect the labels the acceptance scenarios carry, next to the labels the
/// tree walk already gathered.
fn collect_labels(
    walk: &mut TreeWalk,
    object: &BTreeMap<String, Value>,
) -> Result<Vec<String>, BindingError> {
    let scenarios = object
        .get("acceptance_scenarios")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            BindingError::Field("the declaration declares no acceptance scenarios".to_owned())
        })?;
    check(
        !scenarios.is_empty(),
        BindingError::Field("the declaration declares no acceptance scenarios".to_owned()),
    )?;
    for scenario in scenarios {
        let scenario = scenario.as_object().ok_or_else(|| {
            BindingError::Field("an acceptance scenario is not an object".to_owned())
        })?;
        for key in ["id", "statement"] {
            let text = required_text(scenario, key, "an acceptance scenario")?;
            walk.labels.push(text);
        }
        let expected = scenario
            .get("expected")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                BindingError::Field("an acceptance scenario declares no expectations".to_owned())
            })?;
        check(
            !expected.is_empty(),
            BindingError::Field("an acceptance scenario declares no expectations".to_owned()),
        )?;
        for item in expected {
            let text = item
                .as_str()
                .ok_or_else(|| {
                    BindingError::Field("an acceptance expectation is not text".to_owned())
                })?
                .to_owned();
            walk.labels.push(text);
        }
    }
    Ok(walk.labels.clone())
}

/// Check the user-facing text of the whole document: no digit and no
/// forbidden word, wherever the text sits.
fn check_user_rules(value: &Value, id: &str) -> Result<(), BindingError> {
    let mut faults = Vec::new();
    scan_user_text(value, &mut faults);
    check(
        faults.is_empty(),
        BindingError::Text(format!("{id} carries {}", faults.join("; "))),
    )
}

fn scan_user_text(value: &Value, faults: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, item) in map {
                if USER_TEXT_KEYS.contains(&key.as_str()) {
                    if let Some(text) = item.as_str() {
                        check_user_rule_text(key, text, faults);
                    }
                }
                scan_user_text(item, faults);
            }
        }
        Value::Array(items) => {
            for item in items {
                scan_user_text(item, faults);
            }
        }
        _ => {}
    }
}

fn check_user_rule_text(key: &str, text: &str, faults: &mut Vec<String>) {
    if text.chars().any(|character| character.is_ascii_digit()) {
        faults.push(format!("the {key} {text:?} carries a digit"));
        return;
    }
    let lower = text.to_ascii_lowercase();
    for token in FORBIDDEN_USER_TOKENS {
        if lower.contains(token) {
            faults.push(format!("the {key} {text:?} carries {token:?}"));
        }
    }
}

/// Check that every node carrying a command is a button in the actions
/// slot, and that the buttons carry the declared actions exactly.
fn check_commands(walk: &TreeWalk, id: &str) -> Result<Vec<String>, BindingError> {
    let mut found: Vec<String> = Vec::new();
    for node in &walk.nodes {
        let Some(command) = node.command.as_deref() else {
            continue;
        };
        check(
            node.kind == "component.control.button" || node.kind == "component.v3.control.button",
            BindingError::Field(format!(
                "{id} carries the command {command} on the node {}, which is not a button",
                node.id
            )),
        )?;
        check(
            node.slot == "actions",
            BindingError::Field(format!(
                "{id} carries the command {command} on the node {}, outside the actions slot",
                node.id
            )),
        )?;
        found.push(command.to_owned());
    }
    for action in ACTIONS {
        check(
            found.iter().any(|item| item == action),
            BindingError::Field(format!(
                "{id} declares the action {action} but carries no button that runs it"
            )),
        )?;
    }
    for command in &found {
        check(
            ACTIONS.contains(&command.as_str()),
            BindingError::Field(format!(
                "{id} carries the command {command}, which is not a declared action"
            )),
        )?;
    }
    Ok(found)
}

/// Check that every slot holds what the catalog allows and that every node is
/// bound to a slot the declaration declares.
fn check_bounds(
    walk: &TreeWalk,
    slots: &[CatalogSlot],
    id: &str,
    root: usize,
) -> Result<(), BindingError> {
    for (index, node) in walk.nodes.iter().enumerate() {
        if index == root {
            continue;
        }
        check(
            slots.iter().any(|slot| slot.id == node.slot),
            BindingError::Field(format!(
                "{} binds the node {} to the undeclared slot {}",
                id, node.id, node.slot
            )),
        )?;
    }
    let root_node = &walk.nodes[root];
    for slot in slots {
        let count = root_node
            .children
            .iter()
            .filter(|&&child| walk.nodes[child].slot == slot.id)
            .count() as i32;
        check(
            count >= slot.minimum && count <= slot.maximum,
            BindingError::Field(format!(
                "{} holds {count} {} children, the catalog allows between {} and {}",
                id, slot.id, slot.minimum, slot.maximum
            )),
        )?;
    }
    Ok(())
}

/// Check the root node of the object tree.
fn check_root(node: &WalkedNode, id: &str) -> Result<(), BindingError> {
    check(
        node.id == id,
        BindingError::Field(format!(
            "the object tree is rooted at {}, not at {id}",
            node.id
        )),
    )?;
    check(
        node.kind == "component.layout.group" || node.kind == "component.v3.layout.group",
        BindingError::Field(format!(
            "the root of {id} is typed {}, not a layout group",
            node.kind
        )),
    )?;
    check(
        node.widget_class == "widget",
        BindingError::Field(format!(
            "the root of {id} carries the widget class {}",
            node.widget_class
        )),
    )?;
    check(
        node.slot == "root",
        BindingError::Field(format!(
            "the root of {id} is bound to the slot {}",
            node.slot
        )),
    )?;
    Ok(())
}

/// Check the data contracts the declaration consumes.
fn check_data_contracts(object: &BTreeMap<String, Value>, id: &str) -> Result<(), BindingError> {
    let contracts = object
        .get("data_contracts")
        .and_then(Value::as_array)
        .ok_or_else(|| BindingError::Field(format!("{id} declares no data contracts")))?;
    let mut declared: Vec<String> = Vec::new();
    for item in contracts {
        let text = item.as_str().ok_or_else(|| {
            BindingError::Field(format!("{id} declares a data contract that is not text"))
        })?;
        check(
            !text.is_empty(),
            BindingError::Field(format!("{id} declares an empty data contract")),
        )?;
        declared.push(text.to_owned());
    }
    for contract in DATA_CONTRACTS {
        check(
            declared.iter().any(|item| item == contract),
            BindingError::Field(format!(
                "{id} does not consume the data contract {contract}"
            )),
        )?;
    }
    Ok(())
}

/// Check the state matrix the declaration carries.
fn check_state_matrix(object: &BTreeMap<String, Value>, id: &str) -> Result<(), BindingError> {
    let states = object
        .get("state_matrix")
        .and_then(Value::as_array)
        .ok_or_else(|| BindingError::Field(format!("{id} declares no state matrix")))?;
    check(
        !states.is_empty(),
        BindingError::Field(format!("{id} declares an empty state matrix")),
    )?;
    Ok(())
}

/// Check the target contract when the declaration carries one.
fn check_target_contract(object: &BTreeMap<String, Value>, id: &str) -> Result<(), BindingError> {
    let Some(target) = object.get("target_contract").and_then(Value::as_object) else {
        return Ok(());
    };
    let Some(dpi) = target.get("dpi_percent").and_then(Value::as_object) else {
        return Err(BindingError::Field(format!(
            "{id} declares a target contract with no display scale range"
        )));
    };
    let minimum = number(dpi, "min", &format!("{id} target contract"))?;
    let maximum = number(dpi, "max", &format!("{id} target contract"))?;
    // The layout scaling clamps the display scale between one half and four
    // times the baseline; the target range stays inside that clamp.
    check(
        minimum >= 50 && maximum <= 400 && minimum <= maximum,
        BindingError::Field(format!(
            "{id} targets a display scale range of {minimum} to {maximum}, outside the layout clamp"
        )),
    )?;
    let references = dpi
        .get("reference_values")
        .and_then(Value::as_array)
        .ok_or_else(|| BindingError::Field(format!("{id} declares no reference display scales")))?;
    check(
        !references.is_empty(),
        BindingError::Field(format!("{id} declares no reference display scales")),
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The focus the capture carries
// ---------------------------------------------------------------------------

/// A rectangle in pixels, even on every edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    /// The left edge.
    pub x: i32,
    /// The top edge.
    pub y: i32,
    /// The width.
    pub width: u32,
    /// The height.
    pub height: u32,
}

impl Bounds {
    /// The area in pixels.
    pub fn area(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// Whether a point lies inside the rectangle.
    pub fn holds(&self, point: (i32, i32)) -> bool {
        let (x, y) = point;
        x >= self.x
            && y >= self.y
            && (x - self.x) < self.width as i32
            && (y - self.y) < self.height as i32
    }
}

/// One display of the layout, as the system reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Display {
    /// The left edge in logical desktop coordinates.
    pub x: i32,
    /// The top edge in logical desktop coordinates.
    pub y: i32,
    /// The width in logical pixels.
    pub width: u32,
    /// The height in logical pixels.
    pub height: u32,
    /// The density scale as a percentage; 100 carries no scaling.
    pub scale_percent: u32,
}

impl Display {
    /// The display's rectangle as the desktop reports it, aligned to even
    /// pixels.
    ///
    /// A desktop that reports the pixels of each display needs no scaling:
    /// measuring it a second time would move it away from where it stands
    /// and open a hole between two displays of different densities. The
    /// near edge rounds down and the far edge rounds down as well, so the
    /// rectangle stays inside the display it measures.
    pub fn reported(&self) -> Bounds {
        let left = i64::from(self.x) & !1;
        let top = i64::from(self.y) & !1;
        let width = (i64::from(self.width) & !1).max(0) as u32;
        let height = (i64::from(self.height) & !1).max(0) as u32;
        Bounds {
            x: left as i32,
            y: top as i32,
            width,
            height,
        }
    }

    /// The display's rectangle in physical pixels.
    ///
    /// On a mixed-DPI virtual desktop, each display's origin `(x, y)` sits in
    /// virtual-desktop space determined by neighboring displays (which may carry
    /// different densities), while its extent `(width, height)` scales by its
    /// own density. The near edges round up to even pixels and the far edges
    /// round down to even pixels so adjacent displays of different densities
    /// meet without a phantom gap and every edge stays on the even grid. A
    /// display whose scaled size collapses, or whose density is zero, carries
    /// no rectangle.
    pub fn physical(&self) -> Option<Bounds> {
        let scale = i64::from(self.scale_percent);
        if scale == 0 || self.width == 0 || self.height == 0 {
            return None;
        }
        let left = (i64::from(self.x) + 1) & !1;
        let top = (i64::from(self.y) + 1) & !1;
        let raw_right = i64::from(self.x) + div_floor(i64::from(self.width) * scale, 100);
        let raw_bottom = i64::from(self.y) + div_floor(i64::from(self.height) * scale, 100);
        let right = raw_right & !1;
        let bottom = raw_bottom & !1;
        if right <= left || bottom <= top {
            return None;
        }
        let width = right - left;
        let height = bottom - top;
        if width > u32::MAX as i64 || height > u32::MAX as i64 {
            return None;
        }
        Some(Bounds {
            x: left as i32,
            y: top as i32,
            width: width as u32,
            height: height as u32,
        })
    }
}

/// Division rounded down, for any sign.
fn div_floor(value: i64, divisor: i64) -> i64 {
    value.div_euclid(divisor)
}

/// The monitors the capture focuses on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
    /// One display of the layout carries the focus.
    Single(usize),
    /// Every display that carries a picture shares the focus.
    Both,
}

/// One display of the layout, measured.
#[derive(Clone, Copy, Debug)]
struct LayoutDisplay {
    display: Display,
    physical: Option<Bounds>,
}

/// The desktop layout the picker focuses on, measured in physical pixels.
#[derive(Clone, Debug)]
pub struct MonitorLayout {
    displays: Vec<LayoutDisplay>,
}

impl MonitorLayout {
    /// Measure a desktop layout: every display is measured by its own
    /// density, and a display whose density carries no picture stands
    /// unmeasured.
    pub fn measure(displays: &[Display]) -> MonitorLayout {
        MonitorLayout {
            displays: displays
                .iter()
                .map(|display| LayoutDisplay {
                    physical: display.physical(),
                    display: *display,
                })
                .collect(),
        }
    }

    /// The number of displays the layout carries.
    pub fn display_count(&self) -> usize {
        self.displays.len()
    }

    /// The display that carries a point in logical desktop coordinates —
    /// the focus selector of the layout.
    ///
    /// The first display in the layout carries the point when displays
    /// overlap. A point outside every display carries nothing.
    pub fn display_at(&self, x: i32, y: i32) -> Option<usize> {
        self.displays.iter().position(|entry| {
            let display = entry.display;
            let dx = i64::from(x) - i64::from(display.x);
            let dy = i64::from(y) - i64::from(display.y);
            dx >= 0 && dy >= 0 && dx < i64::from(display.width) && dy < i64::from(display.height)
        })
    }

    /// The physical rectangles the focus carries.
    pub fn focus_bounds(&self, focus: Focus) -> Result<Vec<Bounds>, String> {
        match focus {
            Focus::Single(index) => {
                let entry = self
                    .displays
                    .get(index)
                    .ok_or_else(|| format!("The layout carries no display {index}"))?;
                entry
                    .physical
                    .ok_or_else(|| "The focused display carries no picture".to_owned())
                    .map(|bounds| vec![bounds])
            }
            Focus::Both => {
                let bounds: Vec<Bounds> = self
                    .displays
                    .iter()
                    .filter_map(|entry| entry.physical)
                    .collect();
                if bounds.is_empty() {
                    return Err("No display carries a picture".to_owned());
                }
                Ok(bounds)
            }
        }
    }

    /// The one rectangle the focus covers: the union of the rectangles the
    /// focus carries, measured in physical pixels.
    pub fn focus_scope(&self, focus: Focus) -> Result<Bounds, String> {
        let bounds = self.focus_bounds(focus)?;
        Ok(union_bounds(&bounds))
    }
}

/// The smallest rectangle that covers every rectangle it is given.
fn union_bounds(bounds: &[Bounds]) -> Bounds {
    let left = bounds
        .iter()
        .map(|item| i64::from(item.x))
        .min()
        .expect("the union carries a rectangle");
    let top = bounds
        .iter()
        .map(|item| i64::from(item.y))
        .min()
        .expect("the union carries a rectangle");
    let right = bounds
        .iter()
        .map(|item| i64::from(item.x) + i64::from(item.width))
        .max()
        .expect("the union carries a rectangle");
    let bottom = bounds
        .iter()
        .map(|item| i64::from(item.y) + i64::from(item.height))
        .max()
        .expect("the union carries a rectangle");
    Bounds {
        x: left as i32,
        y: top as i32,
        width: (right - left) as u32,
        height: (bottom - top) as u32,
    }
}

// ---------------------------------------------------------------------------
// The crop overlay
// ---------------------------------------------------------------------------

/// The area of the picture a capture keeps, in the pixels of the focused
/// scope. Every edge sits on the even grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crop {
    /// The left edge.
    pub left: i32,
    /// The top edge.
    pub top: i32,
    /// The right edge.
    pub right: i32,
    /// The bottom edge.
    pub bottom: i32,
}

impl Crop {
    /// The width of the crop in pixels.
    pub fn width(&self) -> u32 {
        (i64::from(self.right) - i64::from(self.left)).max(0) as u32
    }

    /// The height of the crop in pixels.
    pub fn height(&self) -> u32 {
        (i64::from(self.bottom) - i64::from(self.top)).max(0) as u32
    }

    /// Whether every edge of the crop sits on the even pixel grid.
    pub fn even(&self) -> bool {
        self.left % 2 == 0 && self.top % 2 == 0 && self.right % 2 == 0 && self.bottom % 2 == 0
    }
}

/// Place one crop into the focused scope: the crop the operator draws is
/// clamped into the scope and every edge lands on the even grid.
///
/// The near edges round up and the far edges round down, so the clamped
/// rectangle never reaches past the scope and never starts before it. A
/// crop the focus cannot carry at all is refused.
pub fn crop_overlay(layout: &MonitorLayout, focus: Focus, crop: &Crop) -> Result<Crop, String> {
    let scope = layout.focus_scope(focus)?;
    let width = i64::from(scope.width);
    let height = i64::from(scope.height);
    let left = clamp_edge(i64::from(crop.left), 0, width, true);
    let top = clamp_edge(i64::from(crop.top), 0, height, true);
    let right = clamp_edge(i64::from(crop.right), 0, width, false);
    let bottom = clamp_edge(i64::from(crop.bottom), 0, height, false);
    if right <= left || bottom <= top {
        return Err("The crop leaves the focused scope".to_owned());
    }
    Ok(Crop {
        left: left as i32,
        top: top as i32,
        right: right as i32,
        bottom: bottom as i32,
    })
}

/// One clamped crop edge: inside the scope and on the even grid.
fn clamp_edge(value: i64, low: i64, high: i64, near: bool) -> i64 {
    let value = value.clamp(low, high);
    if near {
        (value + 1) & !1
    } else {
        value & !1
    }
}

// ---------------------------------------------------------------------------
// The measurement
// ---------------------------------------------------------------------------

/// A borrowed picture the measurement reads: one luma plane.
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    luma: &'a [u8],
    width: u32,
    height: u32,
}

impl<'a> Frame<'a> {
    /// A frame view over a luma plane, checked against its claimed size.
    pub fn new(width: u32, height: u32, luma: &'a [u8]) -> Result<Frame<'a>, String> {
        if width == 0 || height == 0 {
            return Err("The picture has no size".to_owned());
        }
        if luma.len() != width as usize * height as usize {
            return Err("The picture does not carry the pixels it declares".to_owned());
        }
        Ok(Frame {
            width,
            height,
            luma,
        })
    }

    /// The width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The sum and luma spread of one row.
    fn row_stats(&self, y: u32) -> (u64, u16) {
        let start = y as usize * self.width as usize;
        sum_spread(&self.luma[start..start + self.width as usize])
    }

    /// The sum and luma spread of one column.
    fn column_stats(&self, x: u32) -> (u64, u16) {
        let mut sum = 0u64;
        let mut min = u8::MAX;
        let mut max = 0u8;
        let step = self.width as usize;
        let mut index = x as usize;
        for _ in 0..self.height {
            let value = self.luma[index];
            sum += u64::from(value);
            if value < min {
                min = value;
            }
            if value > max {
                max = value;
            }
            index += step;
        }
        (sum, u16::from(max) - u16::from(min))
    }
}

/// The sum and luma spread of one luma line.
fn sum_spread(line: &[u8]) -> (u64, u16) {
    let mut sum = 0u64;
    let mut min = u8::MAX;
    let mut max = 0u8;
    for &value in line {
        sum += u64::from(value);
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
    }
    (sum, u16::from(max) - u16::from(min))
}

/// The measured knobs of the measurement pass. Every value is a limit the
/// measurement applies; none of them is a guess about the content.
#[derive(Clone, Copy, Debug)]
pub struct MeasureSettings {
    /// The mean luma at or below which a line counts as black.
    pub black_luma: u8,
    /// The widest luma spread a black line may carry.
    pub black_spread: u8,
    /// The shortest bar that counts, in pixels.
    pub min_bar: u32,
    /// The largest share of one side a bar may take, in percent.
    pub max_bar_percent: u32,
    /// The largest total share of one dimension an adviser may give up, in
    /// percent.
    pub peer_max_shrink_percent: u32,
}

impl Default for MeasureSettings {
    fn default() -> Self {
        Self {
            black_luma: 24,
            black_spread: 12,
            min_bar: 2,
            max_bar_percent: 45,
            peer_max_shrink_percent: 50,
        }
    }
}

/// The measured crop of one picture: the largest rectangle that carries no
/// black edge, in the pixels of the picture.
///
/// A line counts as a bar line when its mean luma is at or below the
/// setting and its luma spread is no wider than the setting allows. The
/// bars are the runs of bar lines that reach the edges. A bar shorter than
/// the minimum does not count, and a bar wider than the largest share is
/// cut down to that share. Every bar is aligned down to an even count, so
/// every cropped side stays on the even grid. The same picture always
/// measures the same.
pub fn measure(frame: &Frame<'_>, settings: &MeasureSettings) -> Result<Crop, String> {
    let width = frame.width();
    let height = frame.height();
    let row_black = |y: u32| -> bool {
        let (sum, spread) = frame.row_stats(y);
        sum <= u64::from(settings.black_luma) * u64::from(width)
            && u64::from(spread) <= u64::from(settings.black_spread)
    };
    let column_black = |x: u32| -> bool {
        let (sum, spread) = frame.column_stats(x);
        sum <= u64::from(settings.black_luma) * u64::from(height)
            && u64::from(spread) <= u64::from(settings.black_spread)
    };
    let mut top = 0;
    while top < height && row_black(top) {
        top += 1;
    }
    let mut bottom = 0;
    while bottom < height && row_black(height - 1 - bottom) {
        bottom += 1;
    }
    let mut left = 0;
    while left < width && column_black(left) {
        left += 1;
    }
    let mut right = 0;
    while right < width && column_black(width - 1 - right) {
        right += 1;
    }
    let row_cap = u64::from(height) * u64::from(settings.max_bar_percent) / 100;
    let column_cap = u64::from(width) * u64::from(settings.max_bar_percent) / 100;
    let bar = |count: u32, cap: u64| -> u32 {
        if count < settings.min_bar {
            return 0;
        }
        (u64::from(count).min(cap) as u32) & !1
    };
    let border_left = bar(left, column_cap);
    let border_top = bar(top, row_cap);
    let border_right = bar(right, column_cap);
    let border_bottom = bar(bottom, row_cap);
    let content_width = width.saturating_sub(border_left + border_right) & !1;
    let content_height = height.saturating_sub(border_top + border_bottom) & !1;
    if content_width == 0 || content_height == 0 {
        return Err("The bars leave no picture".to_owned());
    }
    Ok(Crop {
        left: border_left as i32,
        top: border_top as i32,
        right: (border_left + content_width) as i32,
        bottom: (border_top + content_height) as i32,
    })
}

// ---------------------------------------------------------------------------
// The adviser door
// ---------------------------------------------------------------------------

/// The largest share of one dimension an adviser may give up on one side.
pub const ADVISER_SIDE_MAX_PERCENT: u32 = 25;

/// One tightened crop proposal from an adviser.
///
/// Every share is the share of the measured crop that side gives up, from
/// 0 to 25. A share the adviser leaves out gives up nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Suggestion {
    /// The share the top edge gives up.
    pub top: u32,
    /// The share the bottom edge gives up.
    pub bottom: u32,
    /// The share the left edge gives up.
    pub left: u32,
    /// The share the right edge gives up.
    pub right: u32,
}

impl Suggestion {
    /// Read one adviser answer: a JSON object of whole shares from 0 to 25,
    /// wrapped in whatever prose the adviser carries.
    pub fn from_answer(answer: &str) -> Result<Suggestion, String> {
        let object = json_object(answer)?;
        let share = |key: &str| -> Result<u32, String> {
            match object.get(key) {
                None => Ok(0),
                Some(Value::Number(number)) => {
                    if (0..=i64::from(ADVISER_SIDE_MAX_PERCENT)).contains(number) {
                        Ok(*number as u32)
                    } else {
                        Err(format!(
                            "The {key} share is outside 0 to {ADVISER_SIDE_MAX_PERCENT}"
                        ))
                    }
                }
                Some(Value::Float(number)) => {
                    if number.is_finite()
                        && *number >= 0.0
                        && *number <= f64::from(ADVISER_SIDE_MAX_PERCENT)
                        && number.fract() == 0.0
                    {
                        Ok(*number as u32)
                    } else {
                        Err(format!(
                            "The {key} share is outside 0 to {ADVISER_SIDE_MAX_PERCENT}"
                        ))
                    }
                }
                Some(_) => Err(format!("The {key} share is not a number")),
            }
        };
        Ok(Suggestion {
            top: share("top")?,
            bottom: share("bottom")?,
            left: share("left")?,
            right: share("right")?,
        })
    }
}

/// The measured facts an adviser may refine.
#[derive(Clone, Copy, Debug)]
pub struct CropFacts {
    /// The picture's width in pixels.
    pub width: u32,
    /// The picture's height in pixels.
    pub height: u32,
    /// The measured crop the adviser may only tighten.
    pub baseline: Crop,
    /// The largest total share of one dimension an adviser may give up, in
    /// percent.
    pub max_shrink_percent: u32,
}

/// The adviser the crop may consult.
///
/// The measured crop is the baseline and stands complete on its own; an
/// adviser may only tighten it, inside the bounds the engine sets, and the
/// engine executes what it measures.
pub trait Advisor {
    /// Propose one tightening of the measured crop, or refuse.
    fn advise(&self, facts: &CropFacts) -> Result<Suggestion, String>;
}

/// Where a bound came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionSource {
    /// The measurement decided; no adviser moved the crop.
    Deterministic,
    /// An adviser tightened the measured crop inside the engine bounds.
    Refined,
}

/// The bound the product executes.
#[derive(Clone, Debug)]
pub struct VerifiedBounds {
    /// The crop the capture writes.
    pub bounds: Crop,
    /// Where the bound came from.
    pub source: DecisionSource,
    /// Why the measured crop stands when the adviser did not improve it.
    pub fallback: Option<String>,
}

impl VerifiedBounds {
    /// The line the status surface reports for this bound.
    pub fn report(&self) -> String {
        match self.source {
            DecisionSource::Deterministic => match &self.fallback {
                Some(reason) => format!("Measured crop, {reason}"),
                None => "Measured crop".to_owned(),
            },
            DecisionSource::Refined => "Measured crop, tightened by the adviser".to_owned(),
        }
    }
}

/// The measured crop in force when the adviser could not improve it.
fn keep(baseline: Crop, reason: String) -> VerifiedBounds {
    VerifiedBounds {
        bounds: baseline,
        source: DecisionSource::Deterministic,
        fallback: Some(reason),
    }
}

/// The tightened crop the engine computes from an adviser's shares.
///
/// The engine holds the bound: the total a dimension gives up never exceeds
/// the configured share, and every resulting edge stays on the even grid.
fn tighten(
    baseline: &Crop,
    suggestion: &Suggestion,
    max_shrink_percent: u32,
) -> Result<Crop, String> {
    for (key, share) in [
        ("top", suggestion.top),
        ("bottom", suggestion.bottom),
        ("left", suggestion.left),
        ("right", suggestion.right),
    ] {
        if share > ADVISER_SIDE_MAX_PERCENT {
            return Err(format!(
                "The {key} share is outside 0 to {ADVISER_SIDE_MAX_PERCENT}"
            ));
        }
    }
    let width = baseline.width();
    let height = baseline.height();
    let (top_shrink, bottom_shrink) = shrink(
        height,
        suggestion.top,
        suggestion.bottom,
        max_shrink_percent,
    );
    let (left_shrink, right_shrink) =
        shrink(width, suggestion.left, suggestion.right, max_shrink_percent);
    let bounds = Crop {
        left: baseline.left + left_shrink as i32,
        top: baseline.top + top_shrink as i32,
        right: baseline.right - right_shrink as i32,
        bottom: baseline.bottom - bottom_shrink as i32,
    };
    if bounds.right <= bounds.left || bounds.bottom <= bounds.top {
        return Err("The proposal leaves no picture".to_owned());
    }
    Ok(bounds)
}

/// The shares one dimension gives up on its two sides, inside the budget
/// the engine sets. The measured bars are never touched and every edge
/// stays on the even grid.
fn shrink(extent: u32, first: u32, second: u32, max_shrink_percent: u32) -> (u32, u32) {
    let budget = (u64::from(extent) * u64::from(max_shrink_percent) / 100).min(u64::from(extent));
    let extra = |percent: u32| -> u64 { (u64::from(extent) * u64::from(percent) / 100) & !1 };
    let first_extra = extra(first);
    let second_extra = extra(second);
    let total = first_extra + second_extra;
    if total == 0 || total <= budget {
        return (first_extra as u32, second_extra as u32);
    }
    let scaled = |value: u64| -> u32 { (((value * budget) / total) as u32) & !1 };
    (scaled(first_extra), scaled(second_extra))
}

/// The bound the product executes: the measured crop, tightened by the
/// adviser when one is configured and answers.
///
/// The measurement is the baseline and always complete. With no adviser,
/// the measured crop stands and the answer says the AI door is closed;
/// with an adviser that refuses, the measured crop stands and the answer
/// carries the refusal.
pub fn resolve(facts: &CropFacts, advisor: Option<&dyn Advisor>) -> Result<VerifiedBounds, String> {
    let baseline = facts.baseline;
    if baseline.width() == 0 || baseline.height() == 0 {
        return Err("The measured crop does not carry a picture".to_owned());
    }
    if baseline.left < 0
        || baseline.top < 0
        || baseline.right > facts.width as i32
        || baseline.bottom > facts.height as i32
    {
        return Err("The measured crop leaves the picture".to_owned());
    }
    if !baseline.even() {
        return Err("The measured crop leaves the even grid".to_owned());
    }
    let Some(advisor) = advisor else {
        return Ok(keep(
            baseline,
            "AI unavailable: no adviser is configured".to_owned(),
        ));
    };
    match advisor.advise(facts) {
        Err(note) => Ok(keep(baseline, note)),
        Ok(suggestion) => match tighten(&baseline, &suggestion, facts.max_shrink_percent) {
            Ok(bounds) => Ok(VerifiedBounds {
                bounds,
                source: DecisionSource::Refined,
                fallback: None,
            }),
            Err(fault) => Ok(keep(baseline, fault)),
        },
    }
}

// ---------------------------------------------------------------------------
// The state the widget carries
// ---------------------------------------------------------------------------

/// The state the picker carries between its controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickerState {
    /// The monitors the capture focuses on.
    pub focus: Focus,
    /// The crop the operator drew, when one stands.
    pub crop: Option<Crop>,
    /// Whether a configured adviser may tighten the measured crop.
    pub assist: bool,
    /// The largest total share of one dimension an adviser may give up.
    pub max_shrink_percent: u32,
}

impl Default for PickerState {
    fn default() -> Self {
        Self {
            focus: Focus::Both,
            crop: None,
            assist: false,
            max_shrink_percent: 50,
        }
    }
}

/// Move the focus to one of the monitors the layout carries.
pub fn select_focus(
    state: &PickerState,
    layout: &MonitorLayout,
    focus: Focus,
) -> Result<PickerState, String> {
    layout.focus_bounds(focus)?;
    let mut next = *state;
    next.focus = focus;
    Ok(next)
}

/// Set the crop the operator drew, clamped into the focused scope.
pub fn set_crop(
    state: &PickerState,
    layout: &MonitorLayout,
    crop: &Crop,
) -> Result<PickerState, String> {
    let placed = crop_overlay(layout, state.focus, crop)?;
    let mut next = *state;
    next.crop = Some(placed);
    Ok(next)
}

/// Set whether a configured adviser may tighten the measured crop.
pub fn set_assist(
    state: &PickerState,
    assist: bool,
    max_shrink_percent: u32,
) -> Result<PickerState, String> {
    if max_shrink_percent > 100 {
        return Err("The share limit leaves the hundred percent range".to_owned());
    }
    let mut next = *state;
    next.assist = assist;
    next.max_shrink_percent = max_shrink_percent;
    Ok(next)
}

/// Drop the crop the operator drew; the measured crop stands again.
pub fn reset_crop(state: &PickerState) -> PickerState {
    let mut next = *state;
    next.crop = None;
    next
}

/// The bound the capture writes for one picture.
///
/// The measurement is the baseline and always complete. The operator's crop
/// stands when one is set. A configured adviser may tighten the bound only
/// while assisted bounds are on; when they are off, or when no adviser is
/// configured, the measured crop stands and the answer says so.
pub fn apply_crop(
    state: &PickerState,
    luma: &[u8],
    width: u32,
    height: u32,
    advisor: Option<&dyn Advisor>,
) -> Result<VerifiedBounds, String> {
    let frame = Frame::new(width, height, luma)?;
    let settings = MeasureSettings {
        peer_max_shrink_percent: state.max_shrink_percent,
        ..MeasureSettings::default()
    };
    let measured = measure(&frame, &settings)?;
    let baseline = state.crop.unwrap_or(measured);
    let facts = CropFacts {
        width,
        height,
        baseline,
        max_shrink_percent: state.max_shrink_percent,
    };
    let adviser = if state.assist { advisor } else { None };
    resolve(&facts, adviser)
}

const CONTENT_DELTA: i32 = 32;
const CONTENT_MIN_PIXELS: usize = 2;

/// Content-region adviser that tightens a measured crop onto the non-background
/// picture band within the widget's per-side shrink budget.
pub struct ContentAdvisor<'a> {
    luma: &'a [u8],
    width: usize,
}

impl<'a> ContentAdvisor<'a> {
    pub fn new(luma: &'a [u8], width: usize) -> Self {
        Self { luma, width }
    }
}

impl Advisor for ContentAdvisor<'_> {
    fn advise(&self, facts: &CropFacts) -> Result<Suggestion, String> {
        let baseline = facts.baseline;
        let left = baseline.left.max(0) as usize;
        let top = baseline.top.max(0) as usize;
        let right = (baseline.right as usize).min(self.width);
        let bottom = (baseline.bottom as usize).min(facts.height as usize);
        let width = right.saturating_sub(left);
        let height = bottom.saturating_sub(top);
        if width == 0 || height == 0 {
            return Err("The measured crop carries no picture".to_owned());
        }
        let background = border_mode(self.luma, self.width, left, top, right, bottom);
        let min_row = ((width / 64).max(CONTENT_MIN_PIXELS)) as u32;
        let min_column = ((height / 64).max(CONTENT_MIN_PIXELS)) as u32;
        let mut row_hits = vec![0u32; height];
        let mut column_hits = vec![0u32; width];
        for y in top..bottom {
            for x in left..right {
                let value = i32::from(self.luma[y * self.width + x]);
                if (value - background).abs() > CONTENT_DELTA {
                    row_hits[y - top] += 1;
                    column_hits[x - left] += 1;
                }
            }
        }
        let band = |hits: &[u32], minimum: u32| -> (usize, usize) {
            let first = hits.iter().position(|count| *count >= minimum);
            let last = hits.iter().rposition(|count| *count >= minimum);
            match (first, last) {
                (Some(first), Some(last)) => (first, last),
                _ => (0, hits.len().saturating_sub(1)),
            }
        };
        let (first_row, last_row) = band(&row_hits, min_row);
        let (first_column, last_column) = band(&column_hits, min_column);
        let share = |offset: usize, extent: usize| -> u32 {
            if extent == 0 {
                return 0;
            }
            ((100 * offset) / extent).min(ADVISER_SIDE_MAX_PERCENT as usize) as u32
        };
        Ok(Suggestion {
            top: share(first_row, height),
            bottom: share(height - 1 - last_row, height),
            left: share(first_column, width),
            right: share(width - 1 - last_column, width),
        })
    }
}

fn border_mode(
    luma: &[u8],
    width: usize,
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
) -> i32 {
    let mut counts = [0u32; 256];
    let mut count = |value: usize| {
        if value < luma.len() {
            counts[luma[value] as usize] += 1;
        }
    };
    for x in left..right {
        count(top * width + x);
        if bottom > top {
            count((bottom - 1) * width + x);
        }
    }
    for y in top..bottom {
        count(y * width + left);
        if right > left {
            count(y * width + right - 1);
        }
    }
    let mut best = 0usize;
    for value in 1..256 {
        if counts[value] > counts[best] {
            best = value;
        }
    }
    best as i32
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Read the embedded declaration.
    fn parse_declaration() -> Value {
        parse_json(DECLARATION).expect("the declaration reads")
    }

    #[test]
    fn picker_controls_bind_without_a_development_digest() {
        let mut document = parse_declaration();
        document.as_object_mut().unwrap().remove("content_digest");
        let text = canonical(&document);
        assert!(validate_source(&text).is_err());
        let controls = validate_source_inner(&text, false).unwrap();
        assert_eq!(controls.actions, embedded_controls().unwrap().actions);
    }

    /// Re-seal a mutated document so the intended check fires, not the
    /// digest.
    fn reseal(document: &mut Value) {
        let mut body = document.clone();
        body.as_object_mut()
            .expect("the declaration is an object")
            .remove("content_digest");
        let digest = format!("sha256:{}", sha256_hex(canonical(&body).as_bytes()));
        document
            .as_object_mut()
            .expect("the declaration is an object")
            .insert("content_digest".to_owned(), Value::Text(digest));
    }

    /// The mutable list a document holds under one key.
    fn array_mut<'a>(document: &'a mut Value, key: &str) -> &'a mut Vec<Value> {
        match document
            .as_object_mut()
            .expect("the declaration is an object")
            .get_mut(key)
            .expect("the key is held")
        {
            Value::Array(items) => items,
            _ => panic!("{} is not a list", key),
        }
    }

    /// Find one node of the object tree by its identifier.
    fn find_node_mut<'a>(document: &'a mut Value, id: &str) -> Option<&'a mut Value> {
        let tree = document.as_object_mut()?.get_mut("object_tree")?;
        find_in_node(tree, id)
    }

    fn find_in_node<'a>(node: &'a mut Value, id: &str) -> Option<&'a mut Value> {
        let found = node
            .as_object()
            .and_then(|object| object.get("id"))
            .and_then(Value::as_str)
            == Some(id);
        if found {
            return Some(node);
        }
        let children = match node.as_object_mut()?.get_mut("children")? {
            Value::Array(items) => items,
            _ => return None,
        };
        for child in children {
            if let Some(found) = find_in_node(child, id) {
                return Some(found);
            }
        }
        None
    }

    /// Two displays of different densities, side by side.
    fn two_monitor_layout() -> MonitorLayout {
        MonitorLayout::measure(&[
            Display {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 100,
            },
            Display {
                x: 1920,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 200,
            },
        ])
    }

    /// A frame of `width` by `height` with black bars on all four edges.
    fn framed(width: u32, height: u32, top: u32, bottom: u32, left: u32, right: u32) -> Vec<u8> {
        let mut luma = vec![128u8; width as usize * height as usize];
        for y in 0..top {
            for x in 0..width {
                luma[y as usize * width as usize + x as usize] = 0;
            }
        }
        for y in (height - bottom)..height {
            for x in 0..width {
                luma[y as usize * width as usize + x as usize] = 0;
            }
        }
        for x in 0..left {
            for y in 0..height {
                luma[y as usize * width as usize + x as usize] = 0;
            }
        }
        for x in (width - right)..width {
            for y in 0..height {
                luma[y as usize * width as usize + x as usize] = 0;
            }
        }
        luma
    }

    /// An adviser that always carries the same shares.
    struct FixedAdvisor(Suggestion);

    impl Advisor for FixedAdvisor {
        fn advise(&self, _facts: &CropFacts) -> Result<Suggestion, String> {
            Ok(self.0)
        }
    }

    /// An adviser that always refuses.
    struct RefusingAdvisor(&'static str);

    impl Advisor for RefusingAdvisor {
        fn advise(&self, _facts: &CropFacts) -> Result<Suggestion, String> {
            Err(self.0.to_owned())
        }
    }

    #[test]
    fn the_declaration_binds() {
        let declaration = validate().expect("the declaration binds");
        assert_eq!(declaration.id, WIDGET_ID);
        assert_eq!(declaration.title, "Capture monitor picker");
        assert_eq!(
            declaration.actions,
            vec![
                "apply_crop".to_owned(),
                "reset_crop".to_owned(),
                "detect_crop".to_owned(),
                "accept_crop".to_owned(),
                "refresh_sources".to_owned(),
            ]
        );
        assert_eq!(
            declaration.data_contracts,
            vec![
                "capture.monitor.focus".to_owned(),
                "capture.crop.bounds".to_owned()
            ]
        );
        // Every shipped picker control, overlay, status surface, and action button
        // is declared in the widget object tree with its live runtime binding.
        for (node_id, expected_binding) in [
            (
                "control.disc-library.capture-monitor-picker.display-list",
                "cap_mon",
            ),
            (
                "control.disc-library.capture-monitor-picker.source-list",
                "cap_src",
            ),
            (
                "control.disc-library.capture-monitor-picker.window-selector",
                "cap_win_toggle",
            ),
            (
                "control.disc-library.capture-monitor-picker.region-input",
                "capedit:region",
            ),
            (
                "control.disc-library.capture-monitor-picker.dpi-framing",
                "cap_dpi_framing",
            ),
            (
                "control.disc-library.capture-monitor-picker.mode-manual",
                "cap_region_mode:manual",
            ),
            (
                "control.disc-library.capture-monitor-picker.mode-ai",
                "cap_region_mode:ai",
            ),
            (
                "control.disc-library.capture-monitor-picker.window-method",
                "cap_window_method",
            ),
            (
                "control.disc-library.capture-monitor-picker.capture-cursor",
                "cap_capture_cursor",
            ),
            (
                "overlays.disc-library.capture-monitor-picker.crop",
                "cap_overlay_preview",
            ),
            (
                "action.disc-library.capture-monitor-picker.apply",
                "cap_crop_apply",
            ),
            (
                "action.disc-library.capture-monitor-picker.reset",
                "cap_region_clear",
            ),
            (
                "action.disc-library.capture-monitor-picker.detect",
                "cap_ai_detect",
            ),
            (
                "action.disc-library.capture-monitor-picker.accept",
                "cap_ai_accept",
            ),
            (
                "action.disc-library.capture-monitor-picker.refresh",
                "capture_refresh",
            ),
        ] {
            let node = declaration
                .node(node_id)
                .unwrap_or_else(|| panic!("missing declared node {node_id}"));
            assert_eq!(
                node.text("binding"),
                Some(expected_binding),
                "node {node_id} binding mismatch"
            );
        }
        let overlay = declaration
            .node("overlays.disc-library.capture-monitor-picker.crop")
            .unwrap();
        assert_eq!(overlay.number("drag_handles"), Some(8));
        assert_eq!(overlay.flag("snap_to_even_pixels"), Some(true));
    }

    #[test]
    fn a_changed_text_breaks_the_digest() {
        let mut document = parse_declaration();
        document.as_object_mut().unwrap().insert(
            "title".to_owned(),
            Value::Text("Capture monitor picker surface".to_owned()),
        );
        let error = validate_source(&canonical(&document)).expect_err("the digest breaks");
        assert!(matches!(error, BindingError::Digest(_)));
        assert_eq!(
            read_source(&canonical(&document), false).unwrap().title,
            "Capture monitor picker surface"
        );
        document.as_object_mut().unwrap().remove("content_digest");
        assert!(validate_source(&canonical(&document)).is_err());
        assert_eq!(
            read_source(&canonical(&document), false).unwrap().id,
            WIDGET_ID
        );
    }

    #[test]
    fn a_slot_outside_the_catalog_is_refused() {
        let mut document = parse_declaration();
        let slots = array_mut(&mut document, "slots");
        slots[0]
            .as_object_mut()
            .unwrap()
            .insert("min_count".to_owned(), Value::Number(1));
        reseal(&mut document);
        let error = validate_source(&canonical(&document)).expect_err("the slot is refused");
        assert!(matches!(error, BindingError::Slot(_)));
    }

    #[test]
    fn a_repeated_stable_id_is_refused() {
        let mut document = parse_declaration();
        let stable = {
            let first = find_node_mut(
                &mut document,
                "control.disc-library.capture-monitor-picker.focus-first",
            )
            .expect("the first focus toggle is found");
            first.as_object().unwrap().get("stable_id").unwrap().clone()
        };
        let second = find_node_mut(
            &mut document,
            "control.disc-library.capture-monitor-picker.focus-second",
        )
        .expect("the second focus toggle is found");
        second
            .as_object_mut()
            .unwrap()
            .insert("stable_id".to_owned(), stable);
        reseal(&mut document);
        let error = validate_source(&canonical(&document)).expect_err("the repeat is refused");
        assert!(matches!(error, BindingError::Field(_)));
    }

    #[test]
    fn a_forbidden_word_in_a_scenario_is_refused() {
        let mut document = parse_declaration();
        let scenarios = array_mut(&mut document, "acceptance_scenarios");
        scenarios[2].as_object_mut().unwrap().insert(
            "statement".to_owned(),
            Value::Text("The advanced crop stands.".to_owned()),
        );
        reseal(&mut document);
        let error = validate_source(&canonical(&document)).expect_err("the word is refused");
        assert!(matches!(error, BindingError::Text(_)));
    }

    #[test]
    fn a_digit_in_a_title_is_refused() {
        let mut document = parse_declaration();
        document.as_object_mut().unwrap().insert(
            "title".to_owned(),
            Value::Text("Capture 2 monitors".to_owned()),
        );
        reseal(&mut document);
        let error = validate_source(&canonical(&document)).expect_err("the digit is refused");
        assert!(matches!(error, BindingError::Text(_)));
    }

    #[test]
    fn a_version_in_a_scenario_is_refused() {
        let mut document = parse_declaration();
        let scenarios = array_mut(&mut document, "acceptance_scenarios");
        scenarios[0].as_object_mut().unwrap().insert(
            "statement".to_owned(),
            Value::Text("The crop at 1.0 scale stands.".to_owned()),
        );
        reseal(&mut document);
        let error = validate_source(&canonical(&document)).expect_err("the version is refused");
        assert!(matches!(error, BindingError::Text(_)));
    }

    #[test]
    fn an_undeclared_command_is_refused() {
        let mut document = parse_declaration();
        let apply = find_node_mut(
            &mut document,
            "action.disc-library.capture-monitor-picker.apply",
        )
        .expect("the apply button is found");
        apply
            .as_object_mut()
            .unwrap()
            .get_mut("properties")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("command".to_owned(), Value::Text("apply_area".to_owned()));
        reseal(&mut document);
        let error = validate_source(&canonical(&document)).expect_err("the command is refused");
        assert!(matches!(error, BindingError::Field(_)));
    }

    #[test]
    fn a_root_that_is_not_a_group_is_refused() {
        let mut document = parse_declaration();
        document
            .as_object_mut()
            .unwrap()
            .get_mut("object_tree")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(
                "type".to_owned(),
                Value::Text("component.control.button".to_owned()),
            );
        reseal(&mut document);
        let error = validate_source(&canonical(&document)).expect_err("the root is refused");
        assert!(matches!(error, BindingError::Field(_)));
    }

    #[test]
    fn a_point_selects_the_display_that_carries_it() {
        let layout = two_monitor_layout();
        assert_eq!(layout.display_at(100, 100), Some(0));
        assert_eq!(layout.display_at(2000, 100), Some(1));
        let bounds = Display {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            scale_percent: 100,
        }
        .reported();
        assert!(bounds.holds((100, 100)));
        assert!(!bounds.holds((1920, 100)));
    }

    #[test]
    fn the_first_display_wins_an_overlap() {
        let layout = MonitorLayout::measure(&[
            Display {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 100,
            },
            Display {
                x: 1800,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 100,
            },
        ]);
        assert_eq!(layout.display_at(1850, 100), Some(0));
    }

    #[test]
    fn a_point_outside_every_display_carries_nothing() {
        let layout = two_monitor_layout();
        assert_eq!(layout.display_at(-5, 100), None);
        assert_eq!(layout.display_at(5000, 5000), None);
    }

    #[test]
    fn a_focus_outside_the_layout_is_refused() {
        let layout = two_monitor_layout();
        let state = PickerState::default();
        assert!(select_focus(&state, &layout, Focus::Single(5)).is_err());
        let empty = MonitorLayout::measure(&[]);
        assert!(select_focus(&state, &empty, Focus::Both).is_err());
    }

    #[test]
    fn selecting_a_focus_moves_it() {
        let layout = two_monitor_layout();
        let state = select_focus(&PickerState::default(), &layout, Focus::Single(1)).unwrap();
        assert_eq!(state.focus, Focus::Single(1));
    }

    #[test]
    fn a_density_scales_the_display() {
        let display = Display {
            x: 0,
            y: 0,
            width: 100,
            height: 100,
            scale_percent: 200,
        };
        assert_eq!(
            display.physical(),
            Some(Bounds {
                x: 0,
                y: 0,
                width: 200,
                height: 200
            })
        );
    }

    #[test]
    fn odd_edges_land_on_the_even_grid() {
        let display = Display {
            x: 1,
            y: 1,
            width: 101,
            height: 101,
            scale_percent: 100,
        };
        assert_eq!(
            display.physical(),
            Some(Bounds {
                x: 2,
                y: 2,
                width: 100,
                height: 100
            })
        );
    }

    #[test]
    fn a_display_with_no_density_carries_no_picture() {
        let display = Display {
            x: 0,
            y: 0,
            width: 100,
            height: 100,
            scale_percent: 0,
        };
        assert_eq!(display.physical(), None);
    }

    #[test]
    fn reported_aligns_the_display_it_describes() {
        let display = Display {
            x: 1,
            y: 3,
            width: 101,
            height: 103,
            scale_percent: 100,
        };
        assert_eq!(
            display.reported(),
            Bounds {
                x: 0,
                y: 2,
                width: 100,
                height: 102
            }
        );
    }

    #[test]
    fn the_crop_overlay_clamps_into_the_focus() {
        let layout = two_monitor_layout();
        let placed = crop_overlay(
            &layout,
            Focus::Single(0),
            &Crop {
                left: -10,
                top: 5,
                right: 2000,
                bottom: 1300,
            },
        )
        .unwrap();
        assert_eq!(
            placed,
            Crop {
                left: 0,
                top: 6,
                right: 1920,
                bottom: 1080
            }
        );
    }

    #[test]
    fn a_crop_outside_the_scope_is_refused() {
        let layout = two_monitor_layout();
        let error = crop_overlay(
            &layout,
            Focus::Single(0),
            &Crop {
                left: 2000,
                top: 0,
                right: 2100,
                bottom: 100,
            },
        )
        .expect_err("the crop is refused");
        assert_eq!(error, "The crop leaves the focused scope");
    }

    #[test]
    fn the_overlay_follows_the_focus() {
        let layout = two_monitor_layout();
        let single = crop_overlay(
            &layout,
            Focus::Single(0),
            &Crop {
                left: 100,
                top: 100,
                right: 7000,
                bottom: 2000,
            },
        )
        .unwrap();
        assert_eq!(
            single,
            Crop {
                left: 100,
                top: 100,
                right: 1920,
                bottom: 1080
            }
        );
        let both = crop_overlay(
            &layout,
            Focus::Both,
            &Crop {
                left: 100,
                top: 100,
                right: 7000,
                bottom: 2000,
            },
        )
        .unwrap();
        assert_eq!(
            both,
            Crop {
                left: 100,
                top: 100,
                right: 5760,
                bottom: 2000
            }
        );
        let one = layout.focus_scope(Focus::Single(0)).unwrap();
        let whole = layout.focus_scope(Focus::Both).unwrap();
        assert!(whole.area() > one.area());
        assert_eq!(
            whole,
            Bounds {
                x: 0,
                y: 0,
                width: 5760,
                height: 2160
            }
        );
    }

    #[test]
    fn mixed_dpi_virtual_desktop_origin_does_not_scale_into_a_gap() {
        let primary = Display {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            scale_percent: 100,
        };
        let secondary = Display {
            x: 1920,
            y: 0,
            width: 1280,
            height: 720,
            scale_percent: 150,
        };
        let left_negative = Display {
            x: -2560,
            y: 0,
            width: 1280,
            height: 720,
            scale_percent: 200,
        };
        assert_eq!(
            primary.physical(),
            Some(Bounds {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080
            })
        );
        // Secondary sits at virtual-desktop x=1920 (right edge of primary), NOT 1920*1.5=2880.
        assert_eq!(
            secondary.physical(),
            Some(Bounds {
                x: 1920,
                y: 0,
                width: 1920,
                height: 1080
            })
        );
        // Negative-origin monitor keeps its virtual-desktop origin and meets x=0 cleanly.
        assert_eq!(
            left_negative.physical(),
            Some(Bounds {
                x: -2560,
                y: 0,
                width: 2560,
                height: 1440
            })
        );
        let layout = MonitorLayout::measure(&[left_negative, primary, secondary]);
        assert_eq!(
            layout.focus_scope(Focus::Both).unwrap(),
            Bounds {
                x: -2560,
                y: 0,
                width: 2560 + 1920 + 1920,
                height: 1440
            }
        );
    }

    #[test]
    fn the_bars_are_found_between_the_black_edges() {
        let luma = framed(720, 480, 40, 40, 60, 60);
        let frame = Frame::new(720, 480, &luma).unwrap();
        let crop = measure(&frame, &MeasureSettings::default()).unwrap();
        assert_eq!(
            crop,
            Crop {
                left: 60,
                top: 40,
                right: 660,
                bottom: 440
            }
        );
    }

    #[test]
    fn a_picture_without_bars_keeps_its_whole_area() {
        let luma = framed(720, 480, 0, 0, 0, 0);
        let frame = Frame::new(720, 480, &luma).unwrap();
        let crop = measure(&frame, &MeasureSettings::default()).unwrap();
        assert_eq!(
            crop,
            Crop {
                left: 0,
                top: 0,
                right: 720,
                bottom: 480
            }
        );
    }

    #[test]
    fn a_picture_that_declares_no_pixels_is_refused() {
        assert!(Frame::new(0, 0, &[]).is_err());
        assert!(Frame::new(2, 2, &[0u8; 3]).is_err());
    }

    #[test]
    fn with_no_adviser_the_measured_crop_stands() {
        let facts = CropFacts {
            width: 720,
            height: 480,
            baseline: Crop {
                left: 60,
                top: 40,
                right: 660,
                bottom: 440,
            },
            max_shrink_percent: 50,
        };
        let result = resolve(&facts, None).unwrap();
        assert_eq!(result.bounds, facts.baseline);
        assert_eq!(result.source, DecisionSource::Deterministic);
        assert_eq!(
            result.fallback.as_deref(),
            Some("AI unavailable: no adviser is configured")
        );
        assert_eq!(
            result.report(),
            "Measured crop, AI unavailable: no adviser is configured"
        );
    }

    #[test]
    fn the_adviser_tightens_inside_the_budget() {
        let facts = CropFacts {
            width: 720,
            height: 480,
            baseline: Crop {
                left: 60,
                top: 40,
                right: 660,
                bottom: 440,
            },
            max_shrink_percent: 50,
        };
        let advisor = FixedAdvisor(Suggestion {
            top: 25,
            bottom: 25,
            left: 25,
            right: 25,
        });
        let result = resolve(&facts, Some(&advisor)).unwrap();
        assert_eq!(
            result.bounds,
            Crop {
                left: 210,
                top: 140,
                right: 510,
                bottom: 340
            }
        );
        assert_eq!(result.source, DecisionSource::Refined);
        assert_eq!(result.fallback, None);
        assert_eq!(result.report(), "Measured crop, tightened by the adviser");
    }

    #[test]
    fn a_refusing_adviser_keeps_the_baseline() {
        let facts = CropFacts {
            width: 720,
            height: 480,
            baseline: Crop {
                left: 60,
                top: 40,
                right: 660,
                bottom: 440,
            },
            max_shrink_percent: 50,
        };
        let advisor = RefusingAdvisor("The peer gave no answer");
        let result = resolve(&facts, Some(&advisor)).unwrap();
        assert_eq!(result.bounds, facts.baseline);
        assert_eq!(result.source, DecisionSource::Deterministic);
        assert_eq!(result.fallback.as_deref(), Some("The peer gave no answer"));
    }

    #[test]
    fn a_share_outside_the_range_keeps_the_baseline() {
        let facts = CropFacts {
            width: 720,
            height: 480,
            baseline: Crop {
                left: 60,
                top: 40,
                right: 660,
                bottom: 440,
            },
            max_shrink_percent: 50,
        };
        let advisor = FixedAdvisor(Suggestion {
            top: 26,
            bottom: 0,
            left: 0,
            right: 0,
        });
        let result = resolve(&facts, Some(&advisor)).unwrap();
        assert_eq!(result.bounds, facts.baseline);
        assert_eq!(
            result.fallback.as_deref(),
            Some("The top share is outside 0 to 25")
        );
    }

    #[test]
    fn over_budget_shares_are_scaled_down() {
        let facts = CropFacts {
            width: 720,
            height: 480,
            baseline: Crop {
                left: 60,
                top: 40,
                right: 660,
                bottom: 440,
            },
            max_shrink_percent: 10,
        };
        let advisor = FixedAdvisor(Suggestion {
            top: 25,
            bottom: 25,
            left: 25,
            right: 25,
        });
        let result = resolve(&facts, Some(&advisor)).unwrap();
        assert_eq!(
            result.bounds,
            Crop {
                left: 90,
                top: 60,
                right: 630,
                bottom: 420
            }
        );
        assert_eq!(result.source, DecisionSource::Refined);
        let width_shrink = (result.bounds.left - facts.baseline.left).max(0)
            + (facts.baseline.right - result.bounds.right).max(0);
        assert!(width_shrink as u64 <= 600 * 10 / 100);
        assert!(result.bounds.even());
    }

    #[test]
    fn assist_off_ignores_the_adviser() {
        let state = PickerState::default();
        let luma = framed(720, 480, 40, 40, 60, 60);
        let advisor = FixedAdvisor(Suggestion {
            top: 25,
            bottom: 25,
            left: 25,
            right: 25,
        });
        let result = apply_crop(&state, &luma, 720, 480, Some(&advisor)).unwrap();
        assert_eq!(
            result.bounds,
            Crop {
                left: 60,
                top: 40,
                right: 660,
                bottom: 440
            }
        );
        assert_eq!(result.source, DecisionSource::Deterministic);
    }

    #[test]
    fn assist_on_uses_the_adviser() {
        let state = set_assist(&PickerState::default(), true, 50).unwrap();
        let luma = framed(720, 480, 40, 40, 60, 60);
        let advisor = FixedAdvisor(Suggestion {
            top: 25,
            bottom: 25,
            left: 25,
            right: 25,
        });
        let result = apply_crop(&state, &luma, 720, 480, Some(&advisor)).unwrap();
        assert_eq!(
            result.bounds,
            Crop {
                left: 210,
                top: 140,
                right: 510,
                bottom: 340
            }
        );
        assert_eq!(result.source, DecisionSource::Refined);
    }

    #[test]
    fn the_operator_crop_is_the_baseline_when_set() {
        let layout = two_monitor_layout();
        let state = select_focus(&PickerState::default(), &layout, Focus::Single(0)).unwrap();
        let state = set_crop(
            &state,
            &layout,
            &Crop {
                left: 100,
                top: 100,
                right: 1900,
                bottom: 1000,
            },
        )
        .unwrap();
        assert_eq!(
            state.crop,
            Some(Crop {
                left: 100,
                top: 100,
                right: 1900,
                bottom: 1000
            })
        );
        let luma = vec![128u8; 1920 * 1080];
        let result = apply_crop(&state, &luma, 1920, 1080, None).unwrap();
        assert_eq!(
            result.bounds,
            Crop {
                left: 100,
                top: 100,
                right: 1900,
                bottom: 1000
            }
        );
        assert_eq!(result.source, DecisionSource::Deterministic);
    }

    #[test]
    fn an_answer_wrapped_in_prose_still_reads() {
        let suggestion = Suggestion::from_answer(
            "Sure. {\"top\": 5, \"bottom\": 0, \"left\": 10, \"right\": 2} done",
        )
        .unwrap();
        assert_eq!(
            suggestion,
            Suggestion {
                top: 5,
                bottom: 0,
                left: 10,
                right: 2
            }
        );
    }

    #[test]
    fn an_answer_with_no_object_is_refused() {
        assert!(Suggestion::from_answer("no object here").is_err());
    }

    #[test]
    fn a_fractional_share_is_refused() {
        let error = Suggestion::from_answer("{\"top\": 1.5}").expect_err("the share is refused");
        assert_eq!(error, "The top share is outside 0 to 25");
    }

    #[test]
    fn a_text_share_is_refused() {
        let error =
            Suggestion::from_answer("{\"top\": \"five\"}").expect_err("the share is refused");
        assert_eq!(error, "The top share is not a number");
    }

    #[test]
    fn the_share_limit_leaves_the_hundred_percent_range() {
        assert!(set_assist(&PickerState::default(), true, 101).is_err());
        assert!(set_assist(&PickerState::default(), true, 100).is_ok());
    }

    #[test]
    fn reset_crop_clears_the_operator_crop() {
        let layout = two_monitor_layout();
        let state = set_crop(
            &PickerState::default(),
            &layout,
            &Crop {
                left: 100,
                top: 100,
                right: 900,
                bottom: 800,
            },
        )
        .unwrap();
        let cleared = reset_crop(&state);
        assert_eq!(cleared.crop, None);
        assert_eq!(cleared.focus, state.focus);
    }
}
