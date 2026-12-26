//! The mode widgets binding: the Basic/Professional mode selector and the
//! attachable mini control panel.
//!
//! The two declarations in `design/widgets/` make the product's mode
//! vocabulary concrete. The mode selector chooses between Basic Mode - the
//! simple disc and DVD path with hands-free automatic capture - and
//! Professional Mode - the streaming and studio capture workspace whose disc
//! tools are optional and tuckable, with upscaling, restoration and media
//! processing available in both modes. The mini control panel is the
//! lightweight tray popup at the bottom right: the live capture status, the
//! save replay action, quick mute and level, the overload and bitrate
//! readouts and the button that attaches the full GUI.
//!
//! This binding checks both declarations against the strict widget contract
//! the shipped validator enforces - the format and identity, the slot
//! catalog, the content digest, the action nodes, the data contracts, the
//! R15 and R22 user-text rules and the target range - and it verifies the
//! mode migration that carries a saved `advanced` configuration value to
//! Professional against the product's own mode vocabulary.
//!
//! The binding is standalone: it carries its own document reading, slot
//! checks and digest recomputation, and it is verified with
//! `rustc --test --edition 2021 src/mode_widgets.rs` with no
//! external crates. The declarations are embedded, so a changed file fails
//! the checks here rather than drifting apart from the binding.

// The declarations are embedded so the binding and the files cannot drift
// apart.
const MODE_SELECTOR_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.mode-selector.decl.json");
const MINI_CONTROL_PANEL_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.mini-control-panel.decl.json");

// The product's own mode vocabulary and its saved-value migration, included
// so the migration tests verify the shipped code rather than a copy of it.
#[path = "replay_buffer.rs"]
mod replay_buffer;

use replay_buffer::{CaptureMode, ReplayBuffer, ReplayConfig};
use std::collections::BTreeMap;
use std::fmt;

// ---------------------------------------------------------------------------
// The JSON document reader
// ---------------------------------------------------------------------------

/// One value of the declaration document.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// The null value.
    Null,
    /// A boolean.
    Bool(bool),
    /// A whole number.
    Number(i64),
    /// A number with a fractional part or an exponent.
    Float(f64),
    /// Text.
    Text(String),
    /// An array.
    Array(Vec<Value>),
    /// An object with sorted keys, matching the canonical digest form.
    Object(BTreeMap<String, Value>),
}

impl Value {
    /// The object this value carries, when it is one.
    pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Value::Object(map) => Some(map),
            _ => None,
        }
    }

    /// The object this value carries mutably, when it is one.
    pub fn as_object_mut(&mut self) -> Option<&mut BTreeMap<String, Value>> {
        match self {
            Value::Object(map) => Some(map),
            _ => None,
        }
    }

    /// The array this value carries, when it is one.
    pub fn as_array(&self) -> Option<&Vec<Value>> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    /// The text this value carries, when it is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Text(text) => Some(text),
            _ => None,
        }
    }

    /// The whole number this value carries, when it is one.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Number(number) => Some(*number),
            _ => None,
        }
    }

    /// The boolean this value carries, when it is one.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// The array this value carries mutably, when it is one.
    pub fn as_array_mut(&mut self) -> Option<&mut Vec<Value>> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    /// One field of an object value, when the value is an object.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_object().and_then(|object| object.get(key))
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
                                None => {
                                    return Err("a string escape is not a character".to_owned())
                                }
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
            text
                .parse::<f64>()
                .map(Value::Float)
                .map_err(|error| format!("the document carries a number that is not finite: {error}"))
        } else {
            text
                .parse::<i64>()
                .map(Value::Number)
                .map_err(|error| format!("the document carries a number that is too large: {error}"))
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
        0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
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
            let majority = (working[0] & working[1]) ^ (working[0] & working[2])
                ^ (working[1] & working[2]);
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

// ---------------------------------------------------------------------------
// The contract the declarations carry
// ---------------------------------------------------------------------------

/// One slot of the widget catalog. The declarations match it positionally,
/// so the array is in catalog order.
struct CatalogSlot {
    id: &'static str,
    min_count: i64,
    max_count: i64,
    order: i64,
    slot_type: &'static str,
    allowed_nesting: &'static [&'static str],
}

/// The slot catalog every widget declaration carries.
const WIDGET_CATALOG: [CatalogSlot; 5] = [
    CatalogSlot {
        id: "content",
        min_count: 0,
        max_count: 64,
        order: 0,
        slot_type: "widget_content",
        allowed_nesting: &["widget"],
    },
    CatalogSlot {
        id: "decoration",
        min_count: 0,
        max_count: 32,
        order: 1,
        slot_type: "widget_decoration",
        allowed_nesting: &["widget"],
    },
    CatalogSlot {
        id: "status",
        min_count: 0,
        max_count: 1,
        order: 2,
        slot_type: "widget_status",
        allowed_nesting: &["widget"],
    },
    CatalogSlot {
        id: "actions",
        min_count: 0,
        max_count: 32,
        order: 3,
        slot_type: "widget_actions",
        allowed_nesting: &["widget"],
    },
    CatalogSlot {
        id: "future_extensions",
        min_count: 0,
        max_count: 16,
        order: 4,
        slot_type: "future_extension_family",
        allowed_nesting: &["widget", "resource"],
    },
];

/// The format and identity identifiers the contract fixes.
const WIDGET_FORMAT: &str = "disc-library.declaration";
const DECLARATION_KIND: &str = "widget";
const SURFACE_CLASS: &str = "widget";
const SLOT_CATALOG_ID: &str = "slot_catalog.widget";
const SLOT_CATALOG_SCHEMA_VERSION: i64 = 2;
const HOST_FORMAT: &str = "disc-library.host-contract";
const HOST_ID: &str = "host.disc-library.universal";
const ROOT_NODE_TYPE: &str = "component.v3.layout.group";
const ACTION_NODE_TYPE: &str = "component.v3.control.button";

/// The mode selector: identity, actions and data contract.
const MODE_SELECTOR_ID: &str = "widget.disc-library.mode-selector";
const MODE_SELECTOR_ACTIONS: [&str; 2] = ["capmode:standard", "capmode:professional"];
const MODE_SELECTOR_DATA_CONTRACT: &str = "product.mode";

/// The mini control panel: identity, actions and data contract.
const MINI_CONTROL_PANEL_ID: &str = "widget.disc-library.mini-control-panel";
const MINI_CONTROL_PANEL_ACTIONS: [&str; 2] = ["save_replay", "attach_full_gui"];
const MINI_CONTROL_PANEL_DATA_CONTRACT: &str = "capture.panel.status";

/// The display scale the target contract must span, in percent.
const MIN_DPI_PERCENT: i64 = 50;
const MAX_DPI_PERCENT: i64 = 400;

/// The user-text keys the R15 and R22 rules apply to.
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

/// The tokens user-facing text must not carry.
const FORBIDDEN_LABELS: [&str; 24] = [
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

/// Why a declaration failed the contract.
#[derive(Debug, PartialEq, Eq)]
pub enum BindingError {
    /// A required field is missing, malformed or disagrees with the binding.
    Field(String),
    /// A slot declaration disagrees with the slot catalog.
    Slot(String),
    /// The stored content digest disagrees with the recomputed one.
    Digest {
        /// The digest the declaration stores.
        declared: String,
        /// The digest recomputed from the declaration.
        recomputed: String,
    },
    /// User-facing text breaks an R15 or R22 rule.
    UserText {
        /// The field that carries the text.
        field: String,
        /// The rule the text breaks.
        violation: String,
    },
    /// The action nodes disagree with the declared actions.
    Actions(String),
    /// The target contract does not span the required range.
    Target(String),
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BindingError::Field(message) => write!(f, "field: {message}"),
            BindingError::Slot(message) => write!(f, "slot: {message}"),
            BindingError::Digest {
                declared,
                recomputed,
            } => write!(f, "digest: stored {declared}, recomputed {recomputed}"),
            BindingError::UserText { field, violation } => {
                write!(f, "user text {field}: {violation}")
            }
            BindingError::Actions(message) => write!(f, "actions: {message}"),
            BindingError::Target(message) => write!(f, "target: {message}"),
        }
    }
}

impl std::error::Error for BindingError {}

/// Fail or continue on a condition.
fn check(condition: bool, error: BindingError) -> Result<(), BindingError> {
    if condition {
        Ok(())
    } else {
        Err(error)
    }
}

/// Read one required text field.
fn required_text(
    object: &BTreeMap<String, Value>,
    key: &str,
    context: &str,
) -> Result<String, BindingError> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            BindingError::Field(format!("{context} carries no {key} text"))
        })
}

/// Read one required whole number field.
fn number(object: &BTreeMap<String, Value>, key: &str, context: &str) -> Result<i64, BindingError> {
    object.get(key).and_then(Value::as_i64).ok_or_else(|| {
        BindingError::Field(format!("{context} carries a {key} that is not a whole number"))
    })
}

/// Check that a stable identifier has the identifier shape.
fn check_stable_id(id: &str, stable_id: &str) -> Result<(), BindingError> {
    let characters: Vec<char> = stable_id.chars().collect();
    check(
        characters.len() == 36
            && [8, 13, 18, 23].iter().all(|index| characters[*index] == '-')
            && characters
                .iter()
                .enumerate()
                .all(|(index, character)| {
                    matches!(index, 8 | 13 | 18 | 23) || character.is_ascii_hexdigit()
                }),
        BindingError::Field(format!(
            "{id} carries the stable identifier {stable_id}, which is not an identifier"
        )),
    )
}

// ---------------------------------------------------------------------------
// The contract checks
// ---------------------------------------------------------------------------

/// Collect every action node: its command, whether it sits in the actions
/// slot and whether it is a button.
fn collect_action_nodes(node: &Value, out: &mut Vec<(String, bool, bool)>) {
    if let Some(command) = node
        .get("properties")
        .and_then(|properties| properties.get("command"))
        .and_then(Value::as_str)
    {
        let in_actions_slot = node
            .get("layout")
            .and_then(|layout| layout.get("slot"))
            .and_then(Value::as_str)
            == Some("actions");
        let is_button = node.get("type").and_then(Value::as_str) == Some(ACTION_NODE_TYPE);
        out.push((command.to_owned(), in_actions_slot, is_button));
    }
    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for child in children {
            collect_action_nodes(child, out);
        }
    }
}

/// Collect every piece of user-facing text the declaration carries.
fn collect_user_text(value: &Value, out: &mut Vec<(String, String)>) {
    match value {
        Value::Object(map) => {
            for (key, item) in map {
                if USER_TEXT_KEYS.contains(&key.as_str()) {
                    if let Some(text) = item.as_str() {
                        out.push((key.clone(), text.to_owned()));
                    }
                }
                collect_user_text(item, out);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_user_text(item, out);
            }
        }
        _ => {}
    }
}

/// Check one node of the object tree and its children: identity, stable
/// identifier, slot, type, widget class, child ordering and stable
/// identifier uniqueness.
fn check_node(node: &Value, seen_ids: &mut Vec<String>, seen_stable_ids: &mut Vec<String>) -> Result<(), BindingError> {
    let object = node
        .as_object()
        .ok_or_else(|| BindingError::Field("an object tree node is not an object".to_owned()))?;
    let id = required_text(object, "id", "an object tree node")?;
    let stable_id = required_text(object, "stable_id", &id)?;
    check_stable_id(&id, &stable_id)?;
    let slot = required_text(object, "slot", &id)?;
    let kind = required_text(object, "type", &id)?;
    let widget_class = required_text(object, "widget_class", &id)?;
    check(
        !widget_class.is_empty(),
        BindingError::Field(format!("{id} carries an empty widget class")),
    )?;
    check(
        kind.starts_with("component.v3.") || kind.starts_with("resource."),
        BindingError::Field(format!(
            "{id} is typed {kind}, which is not a product component or resource"
        )),
    )?;
    check(
        slot == "root" || WIDGET_CATALOG.iter().any(|rule| rule.id == slot),
        BindingError::Field(format!("{id} sits in the slot {slot}, which the catalog does not declare")),
    )?;
    let layout = object
        .get("layout")
        .and_then(Value::as_object)
        .ok_or_else(|| BindingError::Field(format!("{id} declares no layout")))?;
    number(layout, "order", &id)?;
    for key in ["minimum_width_dip", "minimum_height_dip"] {
        if let Some(value) = layout.get(key) {
            check(
                value.as_i64().is_some(),
                BindingError::Field(format!("{id} declares a {key} that is not a whole number")),
            )?;
        }
    }
    check(
        !seen_ids.iter().any(|found| found == &id),
        BindingError::Field(format!("{id} declares the node {id} twice")),
    )?;
    seen_ids.push(id.clone());
    check(
        !seen_stable_ids.iter().any(|found| found == &stable_id),
        BindingError::Field(format!(
            "{id} carries the stable identifier {stable_id} more than once"
        )),
    )?;
    seen_stable_ids.push(stable_id);
    if let Some(children) = object.get("children").and_then(Value::as_array) {
        let mut orders: Vec<i64> = Vec::with_capacity(children.len());
        for child in children {
            check_node(child, seen_ids, seen_stable_ids)?;
            if let Some(child_layout) = child.as_object().and_then(|child| child.get("layout")).and_then(Value::as_object) {
                orders.push(number(child_layout, "order", &id)?);
            } else {
                return Err(BindingError::Field(format!(
                    "{id} carries a child that declares no layout"
                )));
            }
        }
        orders.sort();
        check(
            orders.windows(2).all(|pair| pair[0] < pair[1]),
            BindingError::Field(format!("{id} declares child orders that repeat")),
        )?;
    }
    Ok(())
}

/// Validate one declaration against the strict widget contract.
pub fn validate_declaration(
    source: &str,
    id: &str,
    actions: &[&str],
    data_contract: &str,
) -> Result<(), BindingError> {
    let document = parse_json(source).map_err(BindingError::Field)?;
    let object = document
        .as_object()
        .ok_or_else(|| BindingError::Field("the declaration is not an object".to_owned()))?;

    // The format and the identity.
    check(
        object.get("format").and_then(Value::as_str) == Some(WIDGET_FORMAT),
        BindingError::Field(format!("the declaration is not formatted {WIDGET_FORMAT}")),
    )?;
    check(
        object.get("declaration_kind").and_then(Value::as_str) == Some(DECLARATION_KIND),
        BindingError::Field("the declaration is not a widget declaration".to_owned()),
    )?;
    check(
        object.get("surface_class").and_then(Value::as_str) == Some(SURFACE_CLASS),
        BindingError::Field("the declaration is not a widget surface".to_owned()),
    )?;
    check(
        object.get("id").and_then(Value::as_str) == Some(id),
        BindingError::Field(format!(
            "the declaration carries the identity {}, not {id}",
            object.get("id").and_then(Value::as_str).unwrap_or("?")
        )),
    )?;
    for key in ["title", "description"] {
        let text = object
            .get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| BindingError::Field(format!("the declaration carries no {key}")))?;
        check(
            !text.is_empty(),
            BindingError::Field(format!("the declaration carries an empty {key}")),
        )?;
    }

    // The host contract and the slot catalog.
    let host = object
        .get("host_contract")
        .and_then(Value::as_object)
        .ok_or_else(|| BindingError::Field("the declaration carries no host contract".to_owned()))?;
    let catalog = host
        .get("slot_catalog")
        .and_then(Value::as_object)
        .ok_or_else(|| BindingError::Field("the host contract carries no slot catalog".to_owned()))?;
    check(
        catalog.get("catalog").and_then(Value::as_str) == Some(SLOT_CATALOG_ID),
        BindingError::Field(format!("the slot catalog is not {SLOT_CATALOG_ID}")),
    )?;
    check(
        number(catalog, "schema_version", "the slot catalog")? == SLOT_CATALOG_SCHEMA_VERSION,
        BindingError::Field(format!(
            "the slot catalog is not schema version {SLOT_CATALOG_SCHEMA_VERSION}"
        )),
    )?;
    check(
        catalog.get("ownership").and_then(Value::as_str) == Some("widget_owned"),
        BindingError::Field("the slot catalog is not widget owned".to_owned()),
    )?;
    check(
        catalog.get("stable_identity_required").and_then(Value::as_bool) == Some(true),
        BindingError::Field("the slot catalog does not require stable identity".to_owned()),
    )?;
    check_slots(object)?;
    check(
        host.get("surface_identity").and_then(Value::as_str) == Some(id),
        BindingError::Field(format!(
            "the host surface identity is {}, not {id}",
            host.get("surface_identity").and_then(Value::as_str).unwrap_or("?")
        )),
    )?;
    check(
        host.get("format").and_then(Value::as_str) == Some(HOST_FORMAT),
        BindingError::Field(format!("the host is not formatted {HOST_FORMAT}")),
    )?;
    check(
        host.get("host_id").and_then(Value::as_str) == Some(HOST_ID),
        BindingError::Field(format!("the host is not {HOST_ID}")),
    )?;

    // The content digest.
    let mut body = object.clone();
    let declared_digest = body
        .remove("content_digest")
        .and_then(|value| value.as_str().map(str::to_owned))
        .ok_or_else(|| BindingError::Field("the declaration carries no content digest".to_owned()))?;
    let recomputed = format!("sha256:{}", sha256_hex(canonical(&Value::Object(body)).as_bytes()));
    check(
        declared_digest == recomputed,
        BindingError::Digest {
            declared: declared_digest,
            recomputed,
        },
    )?;

    // The declared actions and the action nodes.
    let declared = object
        .get("actions")
        .and_then(Value::as_array)
        .ok_or_else(|| BindingError::Field("the declaration declares no actions array".to_owned()))?;
    check(
        declared.is_empty(),
        BindingError::Actions(format!(
            "the declaration lists {} actions at the top level; the action nodes carry them",
            declared.len()
        )),
    )?;
    let tree = object
        .get("object_tree")
        .ok_or_else(|| BindingError::Field("the declaration carries no object tree".to_owned()))?;
    let mut found: Vec<(String, bool, bool)> = Vec::new();
    collect_action_nodes(tree, &mut found);
    let mut found_ids: Vec<String> = found.iter().map(|(command, _, _)| command.clone()).collect();
    found_ids.sort();
    let mut expected: Vec<String> = actions.iter().map(|action| action.to_string()).collect();
    expected.sort();
    check(
        found_ids == expected,
        BindingError::Actions(format!(
            "the action nodes {found_ids:?} disagree with the declared actions {expected:?}"
        )),
    )?;
    for (command, in_actions_slot, is_button) in &found {
        check(
            *in_actions_slot,
            BindingError::Actions(format!(
                "the action node {command} is not placed in the actions slot"
            )),
        )?;
        check(
            *is_button,
            BindingError::Actions(format!(
                "the action node {command} is not a {ACTION_NODE_TYPE}"
            )),
        )?;
    }

    // The data contracts, the states and the scenarios.
    let contracts = object
        .get("data_contracts")
        .and_then(Value::as_array)
        .ok_or_else(|| BindingError::Field("the declaration declares no data contracts".to_owned()))?;
    check(
        contracts
            .iter()
            .any(|contract| contract.as_str() == Some(data_contract)),
        BindingError::Field(format!(
            "the declaration does not carry the data contract {data_contract}"
        )),
    )?;
    for key in ["state_matrix", "acceptance_scenarios"] {
        let items = object
            .get(key)
            .and_then(Value::as_array)
            .ok_or_else(|| BindingError::Field(format!("the declaration declares no {key}")))?;
        check(
            !items.is_empty(),
            BindingError::Field(format!("the declaration carries an empty {key}")),
        )?;
    }

    // The object tree root, the node structure and the stable identities.
    let root = object
        .get("object_tree")
        .and_then(Value::as_object)
        .ok_or_else(|| BindingError::Field("the object tree is not an object".to_owned()))?;
    check(
        root.get("id").and_then(Value::as_str) == Some(id),
        BindingError::Field(format!("the object tree root is not {id}")),
    )?;
    check(
        root.get("type").and_then(Value::as_str) == Some(ROOT_NODE_TYPE),
        BindingError::Field(format!("the object tree root is not a {ROOT_NODE_TYPE}")),
    )?;
    check(
        root.get("widget_class").and_then(Value::as_str) == Some("widget"),
        BindingError::Field("the object tree root is not the widget surface".to_owned()),
    )?;
    check(
        root.get("slot").and_then(Value::as_str) == Some("root"),
        BindingError::Field("the object tree root does not sit in the root slot".to_owned()),
    )?;
    let root_stable_id = required_text(root, "stable_id", "the object tree root")?;
    check_stable_id(id, &root_stable_id)?;
    let mut seen_ids = Vec::new();
    let mut seen_stable_ids = Vec::new();
    check_node(tree, &mut seen_ids, &mut seen_stable_ids)?;

    // The R15 and R22 user-text rules.
    let mut texts: Vec<(String, String)> = Vec::new();
    for key in ["title", "description"] {
        if let Some(text) = object.get(key).and_then(Value::as_str) {
            texts.push((key.to_owned(), text.to_owned()));
        }
    }
    collect_user_text(tree, &mut texts);
    for (field, text) in &texts {
        let lowered = text.to_lowercase();
        for token in FORBIDDEN_LABELS {
            check(
                !lowered.contains(token),
                BindingError::UserText {
                    field: field.clone(),
                    violation: format!("the text carries the forbidden token {token:?}"),
                },
            )?;
        }
        check(
            !text.chars().any(|character| character.is_ascii_digit()),
            BindingError::UserText {
                field: field.clone(),
                violation: format!("the text {text:?} carries a version digit"),
            },
        )?;
    }

    // The target range.
    let target = object
        .get("target_contract")
        .and_then(Value::as_object)
        .ok_or_else(|| BindingError::Field("the declaration carries no target contract".to_owned()))?;
    let dpi = target
        .get("dpi_percent")
        .and_then(Value::as_object)
        .ok_or_else(|| BindingError::Field("the target contract carries no display scale".to_owned()))?;
    check(
        number(dpi, "min", "the display scale")? == MIN_DPI_PERCENT,
        BindingError::Target(format!(
            "the display scale starts at {}, not {MIN_DPI_PERCENT}",
            number(dpi, "min", "the display scale")?
        )),
    )?;
    check(
        number(dpi, "max", "the display scale")? == MAX_DPI_PERCENT,
        BindingError::Target(format!(
            "the display scale ends at {}, not {MAX_DPI_PERCENT}",
            number(dpi, "max", "the display scale")?
        )),
    )?;
    let reference = dpi
        .get("reference_values")
        .and_then(Value::as_array)
        .ok_or_else(|| BindingError::Field("the display scale declares no reference values".to_owned()))?;
    let reference: Vec<i64> = reference
        .iter()
        .map(|value| value.as_i64().ok_or_else(|| BindingError::Field("a reference value is not a whole number".to_owned())))
        .collect::<Result<Vec<_>, _>>()?;
    check(
        reference.contains(&MIN_DPI_PERCENT) && reference.contains(&MAX_DPI_PERCENT),
        BindingError::Target(format!(
            "the reference values {reference:?} do not include both ends of the range"
        )),
    )?;
    Ok(())
}

/// Check the slots array against the catalog, positionally.
fn check_slots(object: &BTreeMap<String, Value>) -> Result<(), BindingError> {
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
    for (index, entry) in declared.iter().enumerate() {
        let expected = &WIDGET_CATALOG[index];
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
            kind == expected.slot_type,
            BindingError::Slot(format!(
                "the slot {slot_id} is typed {kind}, not {}",
                expected.slot_type
            )),
        )?;
        let order = number(entry, "order", &format!("slot {slot_id}"))?;
        check(
            order == expected.order,
            BindingError::Slot(format!(
                "the slot {slot_id} is ordered {order}, not {}",
                expected.order
            )),
        )?;
        let minimum = number(entry, "min_count", &format!("slot {slot_id}"))?;
        check(
            minimum == expected.min_count,
            BindingError::Slot(format!(
                "the slot {slot_id} holds at least {minimum}, the catalog says {}",
                expected.min_count
            )),
        )?;
        let maximum = number(entry, "max_count", &format!("slot {slot_id}"))?;
        check(
            maximum == expected.max_count,
            BindingError::Slot(format!(
                "the slot {slot_id} holds at most {maximum}, the catalog says {}",
                expected.max_count
            )),
        )?;
        let nesting = entry
            .get("allowed_nesting")
            .and_then(Value::as_array)
            .ok_or_else(|| BindingError::Slot(format!("the slot {slot_id} declares no allowed nesting")))?;
        let mut nesting: Vec<&str> = nesting
            .iter()
            .map(|item| {
                item.as_str()
                    .ok_or_else(|| BindingError::Slot(format!("the slot {slot_id} declares a nesting class that is not text")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut expected_nesting: Vec<&str> = expected.allowed_nesting.to_vec();
        nesting.sort_unstable();
        expected_nesting.sort_unstable();
        check(
            nesting == expected_nesting,
            BindingError::Slot(format!(
                "the slot {slot_id} nests {nesting:?}, the catalog says {expected_nesting:?}"
            )),
        )?;
    }
    Ok(())
}

/// Validate both declarations the binding carries.
pub fn validate() -> Result<(), BindingError> {
    validate_declaration(
        MODE_SELECTOR_SOURCE,
        MODE_SELECTOR_ID,
        &MODE_SELECTOR_ACTIONS,
        MODE_SELECTOR_DATA_CONTRACT,
    )?;
    validate_declaration(
        MINI_CONTROL_PANEL_SOURCE,
        MINI_CONTROL_PANEL_ID,
        &MINI_CONTROL_PANEL_ACTIONS,
        MINI_CONTROL_PANEL_DATA_CONTRACT,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Read one embedded declaration.
    fn parse_declaration(source: &str) -> Value {
        parse_json(source).expect("the declaration reads")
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

    /// Set one property of one node, keeping the node's other properties.
    fn set_property(document: &mut Value, node_id: &str, key: &str, value: Value) {
        find_node_mut(document, node_id)
            .expect("the node")
            .as_object_mut()
            .expect("the node")
            .get_mut("properties")
            .and_then(Value::as_object_mut)
            .expect("the node properties")
            .insert(key.to_owned(), value);
    }

    /// Find one node of an object tree by its identifier.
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
        let children = node.as_object_mut()?.get_mut("children")?.as_array_mut()?;
        for child in children {
            if let Some(found) = find_in_node(child, id) {
                return Some(found);
            }
        }
        None
    }

    #[test]
    fn the_mode_selector_declaration_binds() {
        validate_declaration(
            MODE_SELECTOR_SOURCE,
            MODE_SELECTOR_ID,
            &MODE_SELECTOR_ACTIONS,
            MODE_SELECTOR_DATA_CONTRACT,
        )
        .expect("the mode selector declaration");
    }

    #[test]
    fn the_mini_control_panel_declaration_binds() {
        validate_declaration(
            MINI_CONTROL_PANEL_SOURCE,
            MINI_CONTROL_PANEL_ID,
            &MINI_CONTROL_PANEL_ACTIONS,
            MINI_CONTROL_PANEL_DATA_CONTRACT,
        )
        .expect("the mini control panel declaration");
    }

    #[test]
    fn validate_carries_both_declarations() {
        validate().expect("both declarations");
    }

    #[test]
    fn the_declaration_files_carry_no_trailing_newline() {
        assert!(!MODE_SELECTOR_SOURCE.ends_with('\n'));
        assert!(!MINI_CONTROL_PANEL_SOURCE.ends_with('\n'));
    }

    #[test]
    fn a_stale_digest_is_refused() {
        let mut document = parse_declaration(MODE_SELECTOR_SOURCE);
        document
            .as_object_mut()
            .expect("the declaration is an object")
            .insert("title".to_owned(), Value::Text("The Operating Mode".to_owned()));
        // The title edit changed the body but not the stored digest.
        let error = validate_declaration(
            &serde_free_text(&document),
            MODE_SELECTOR_ID,
            &MODE_SELECTOR_ACTIONS,
            MODE_SELECTOR_DATA_CONTRACT,
        )
        .expect_err("the stale digest is refused");
        assert!(matches!(error, BindingError::Digest { .. }), "{error}");
    }

    /// Render a value the way the declaration files store it, so a mutated
    /// document can go back through the reader.
    fn serde_free_text(value: &Value) -> String {
        canonical(value)
    }

    #[test]
    fn the_slot_catalog_is_enforced_positionally() {
        let mut document = parse_declaration(MODE_SELECTOR_SOURCE);
        let slots = document
            .as_object_mut()
            .expect("the declaration is an object")
            .get_mut("slots")
            .and_then(Value::as_array_mut)
            .expect("the slots array");
        // Swap the first two slots: the catalog declares content at index 0.
        slots.swap(0, 1);
        reseal(&mut document);
        let error = validate_declaration(
            &serde_free_text(&document),
            MODE_SELECTOR_ID,
            &MODE_SELECTOR_ACTIONS,
            MODE_SELECTOR_DATA_CONTRACT,
        )
        .expect_err("the swapped slots are refused");
        assert!(matches!(error, BindingError::Slot(_)), "{error}");
    }

    #[test]
    fn the_future_extensions_nesting_is_enforced() {
        let mut document = parse_declaration(MINI_CONTROL_PANEL_SOURCE);
        let slots = document
            .as_object_mut()
            .expect("the declaration is an object")
            .get_mut("slots")
            .and_then(Value::as_array_mut)
            .expect("the slots array");
        let extensions = slots[4]
            .as_object_mut()
            .expect("the future extensions slot");
        extensions.insert(
            "allowed_nesting".to_owned(),
            Value::Array(vec![Value::Text("widget".to_owned())]),
        );
        reseal(&mut document);
        let error = validate_declaration(
            &serde_free_text(&document),
            MINI_CONTROL_PANEL_ID,
            &MINI_CONTROL_PANEL_ACTIONS,
            MINI_CONTROL_PANEL_DATA_CONTRACT,
        )
        .expect_err("the narrowed nesting is refused");
        assert!(matches!(error, BindingError::Slot(_)), "{error}");
    }

    #[test]
    fn the_user_text_rules_are_enforced() {
        // A forbidden token in a node label is refused.
        let mut document = parse_declaration(MODE_SELECTOR_SOURCE);
        set_property(
            &mut document,
            "widget.disc-library.mode-selector.actions.standard",
            "label",
            Value::Text("Advanced Mode".to_owned()),
        );
        reseal(&mut document);
        let error = validate_declaration(
            &serde_free_text(&document),
            MODE_SELECTOR_ID,
            &MODE_SELECTOR_ACTIONS,
            MODE_SELECTOR_DATA_CONTRACT,
        )
        .expect_err("the forbidden token is refused");
        assert!(matches!(error, BindingError::UserText { .. }), "{error}");

        // A digit in a user-facing label is refused.
        let mut document = parse_declaration(MINI_CONTROL_PANEL_SOURCE);
        set_property(
            &mut document,
            "widget.disc-library.mini-control-panel.content.audio.mute",
            "label",
            Value::Text("Mute 2".to_owned()),
        );
        reseal(&mut document);
        let error = validate_declaration(
            &serde_free_text(&document),
            MINI_CONTROL_PANEL_ID,
            &MINI_CONTROL_PANEL_ACTIONS,
            MINI_CONTROL_PANEL_DATA_CONTRACT,
        )
        .expect_err("the digit is refused");
        assert!(matches!(error, BindingError::UserText { .. }), "{error}");
    }

    #[test]
    fn the_action_nodes_bind_to_the_declared_actions() {
        // A command node outside the actions slot is refused.
        let mut document = parse_declaration(MINI_CONTROL_PANEL_SOURCE);
        let node = find_node_mut(
            &mut document,
            "widget.disc-library.mini-control-panel.actions.save_replay",
        )
        .expect("the save replay node");
        node.as_object_mut()
            .expect("the save replay node")
            .insert("slot".to_owned(), Value::Text("content".to_owned()));
        node.as_object_mut()
            .expect("the save replay node")
            .get_mut("layout")
            .and_then(Value::as_object_mut)
            .expect("the layout")
            .insert("slot".to_owned(), Value::Text("content".to_owned()));
        reseal(&mut document);
        let error = validate_declaration(
            &serde_free_text(&document),
            MINI_CONTROL_PANEL_ID,
            &MINI_CONTROL_PANEL_ACTIONS,
            MINI_CONTROL_PANEL_DATA_CONTRACT,
        )
        .expect_err("the misplaced action is refused");
        assert!(matches!(error, BindingError::Actions(_)), "{error}");

        // An undeclared command is refused.
        let mut document = parse_declaration(MODE_SELECTOR_SOURCE);
        find_node_mut(&mut document, "widget.disc-library.mode-selector.actions.standard")
            .expect("the basic action node")
            .as_object_mut()
            .expect("the basic action node")
            .insert(
                "properties".to_owned(),
                Value::Object(
                    [
                        ("command".to_owned(), Value::Text("capmode:studio".to_owned())),
                    ]
                    .into_iter()
                    .collect(),
                ),
            );
        reseal(&mut document);
        let error = validate_declaration(
            &serde_free_text(&document),
            MODE_SELECTOR_ID,
            &MODE_SELECTOR_ACTIONS,
            MODE_SELECTOR_DATA_CONTRACT,
        )
        .expect_err("the undeclared command is refused");
        assert!(matches!(error, BindingError::Actions(_)), "{error}");
    }

    #[test]
    fn the_target_range_is_enforced() {
        let mut document = parse_declaration(MODE_SELECTOR_SOURCE);
        document
            .as_object_mut()
            .expect("the declaration is an object")
            .get_mut("target_contract")
            .and_then(Value::as_object_mut)
            .expect("the target contract")
            .get_mut("dpi_percent")
            .and_then(Value::as_object_mut)
            .expect("the display scale")
            .insert("max".to_owned(), Value::Number(300));
        reseal(&mut document);
        let error = validate_declaration(
            &serde_free_text(&document),
            MODE_SELECTOR_ID,
            &MODE_SELECTOR_ACTIONS,
            MODE_SELECTOR_DATA_CONTRACT,
        )
        .expect_err("the narrowed range is refused");
        assert!(matches!(error, BindingError::Target(_)), "{error}");
    }

    #[test]
    fn the_node_structure_is_enforced() {
        // A node without a stable identifier is refused.
        let mut document = parse_declaration(MODE_SELECTOR_SOURCE);
        let node = find_node_mut(
            &mut document,
            "widget.disc-library.mode-selector.actions.standard",
        )
        .expect("the basic action node");
        node.as_object_mut()
            .expect("the basic action node")
            .remove("stable_id");
        reseal(&mut document);
        let error = validate_declaration(
            &serde_free_text(&document),
            MODE_SELECTOR_ID,
            &MODE_SELECTOR_ACTIONS,
            MODE_SELECTOR_DATA_CONTRACT,
        )
        .expect_err("the node without a stable identifier is refused");
        assert!(matches!(error, BindingError::Field(_)), "{error}");

        // A repeated node identifier is refused.
        let mut document = parse_declaration(MODE_SELECTOR_SOURCE);
        let node = find_node_mut(
            &mut document,
            "widget.disc-library.mode-selector.status",
        )
        .expect("the status node");
        node.as_object_mut()
            .expect("the status node")
            .insert("id".to_owned(), Value::Text("widget.disc-library.mode-selector.content".to_owned()));
        reseal(&mut document);
        let error = validate_declaration(
            &serde_free_text(&document),
            MODE_SELECTOR_ID,
            &MODE_SELECTOR_ACTIONS,
            MODE_SELECTOR_DATA_CONTRACT,
        )
        .expect_err("the repeated identifier is refused");
        assert!(matches!(error, BindingError::Field(_)), "{error}");
    }

    // -------------------------------------------------------------------------
    // The mode migration
    // -------------------------------------------------------------------------

    #[test]
    fn a_saved_advanced_value_migrates_to_professional() {
        // The retired value migrates to Professional, whatever its case or
        // the whitespace around it.
        assert_eq!(
            CaptureMode::from_saved_value("advanced"),
            Some(CaptureMode::Professional)
        );
        assert_eq!(
            CaptureMode::from_saved_value("Advanced"),
            Some(CaptureMode::Professional)
        );
        assert_eq!(
            CaptureMode::from_saved_value("  advanced  "),
            Some(CaptureMode::Professional)
        );
        // The current value selects Professional directly.
        assert_eq!(
            CaptureMode::from_saved_value("professional"),
            Some(CaptureMode::Professional)
        );
    }

    #[test]
    fn a_saved_value_round_trips_for_every_mode() {
        for mode in CaptureMode::all() {
            assert_eq!(
                CaptureMode::from_saved_value(mode.saved_value()),
                Some(mode),
                "the mode {} does not resolve from its saved value",
                mode.label()
            );
        }
        assert_eq!(CaptureMode::Standard.saved_value(), "standard");
        assert_eq!(CaptureMode::Professional.saved_value(), "professional");
        assert_eq!(
            CaptureMode::from_saved_value("basic"),
            Some(CaptureMode::Standard)
        );
    }

    #[test]
    fn an_unknown_saved_value_selects_no_mode() {
        assert_eq!(CaptureMode::from_saved_value(""), None);
        assert_eq!(CaptureMode::from_saved_value("studio"), None);
        assert_eq!(CaptureMode::from_saved_value("basic professional"), None);
    }

    #[test]
    fn the_labels_carry_the_migrated_vocabulary() {
        assert_eq!(CaptureMode::Standard.label(), "Standard Mode");
        assert_eq!(CaptureMode::Professional.label(), "Professional Mode");
        for mode in CaptureMode::all() {
            assert_ne!(mode.label(), "Advanced");
        }
    }

    #[test]
    fn the_migrated_mode_carries_its_defaults() {
        // A ring built from a migrated saved value serves Professional.
        let mode = CaptureMode::from_saved_value("advanced").expect("the migrated mode");
        let config = ReplayConfig::default_for(mode);
        assert_eq!(config.mode(), CaptureMode::Professional);
        let ring = ReplayBuffer::new(config);
        assert_eq!(ring.config().mode(), CaptureMode::Professional);
        assert_eq!(ring.config().retention_ms(), replay_buffer::DEFAULT_RETENTION_MS);
        assert_eq!(ring.config().budget_bytes(), replay_buffer::DEFAULT_BUDGET_BYTES);
    }

    #[test]
    fn the_mode_selector_carries_the_migrated_command_vocabulary() {
        // The selector's commands carry the Standard / Professional vocabulary.
        assert_eq!(MODE_SELECTOR_ACTIONS, ["capmode:standard", "capmode:professional"]);
        assert!(!MODE_SELECTOR_SOURCE.contains("capmode:advanced"));
        // The retired token appears nowhere in either declaration.
        assert!(!MODE_SELECTOR_SOURCE.to_lowercase().contains("advanced"));
        assert!(!MINI_CONTROL_PANEL_SOURCE.to_lowercase().contains("advanced"));
    }

    #[test]
    fn the_mini_control_panel_carries_its_actions() {
        assert_eq!(
            MINI_CONTROL_PANEL_ACTIONS,
            ["save_replay", "attach_full_gui"]
        );
        assert!(MINI_CONTROL_PANEL_SOURCE.contains("\"command\": \"save_replay\""));
        assert!(MINI_CONTROL_PANEL_SOURCE.contains("\"command\": \"attach_full_gui\""));
    }
}
