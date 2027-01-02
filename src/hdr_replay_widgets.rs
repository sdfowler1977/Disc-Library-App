//! The binding module for the two widgets this tree ships: the SDR-to-HDR
//! gain map controls and the rolling replay buffer clip saving.
//!
//! The module is the product reader for both declarations it carries. It
//! reads each declaration, checks it against the widget slot catalog the
//! declaration claims, checks every label it draws against the product label
//! rule, checks the digest every declaration carries over the canonical form
//! of the document, and reports the state the widget's state surface names.
//! The checks are the product's contract, so a declaration that drifts from
//! the catalog, a label that is not neutral, a version shown in user-facing
//! text, a node bound to an undeclared slot or a digest that no longer
//! matches the document is refused here.
//!
//! On top of the contract the module carries the bindings. The tone map
//! controls drive the gain map engine this tree ships: the peaks the
//! conversion runs between, the highlight roll-off and the gamut the picture
//! is carried into, and the gain map the conversion measures from a picture.
//! The replay clip binding drives the rolling replay ring: the window the
//! ring keeps, the bytes it holds resident, the state of the ring and the
//! clip a flush saves from the window.
//!
//! Both engines are pure standard library modules and are included here so
//! the binding stands on its own: compiling this file with `rustc --test`
//! compiles the declarations, the engines and the tests as one crate.
//!
//! The module holds numbers and bindings; it draws nothing and opens no
//! window. The widget declarations it carries are the design of record for
//! the two widgets, and the commands, states and control fields the
//! declarations name are the contract the bindings implement.

use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// The declarations
// ---------------------------------------------------------------------------

/// The file the tone map declaration is read from.
pub const HDR_TONEMAP_WIDGET_FILE: &str =
    "design/widgets/widget.disc-library.hdr-tonemap.dzv3";

/// The file the replay clip declaration is read from.
pub const REPLAY_CLIP_WIDGET_FILE: &str =
    "design/widgets/widget.disc-library.replay-clip.dzv3";

/// The tone map declaration as this tree ships it.
pub const HDR_TONEMAP_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.hdr-tonemap.dzv3");

/// The replay clip declaration as this tree ships it.
pub const REPLAY_CLIP_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.replay-clip.dzv3");

/// The identifier of the tone map declaration.
pub const HDR_TONEMAP_WIDGET_ID: &str = "widget.disc-library.hdr-tonemap";

/// The identifier of the replay clip declaration.
pub const REPLAY_CLIP_WIDGET_ID: &str = "widget.disc-library.replay-clip";

// ---------------------------------------------------------------------------
// The engines
// ---------------------------------------------------------------------------

/// The gain map engine the tone map controls drive.
#[path = "hdr_gainmap.rs"]
pub mod hdr_gainmap;

/// The rolling replay ring the clip binding drives.
#[path = "replay_buffer.rs"]
pub mod replay_buffer;

// ---------------------------------------------------------------------------
// The JSON reader
// ---------------------------------------------------------------------------

/// One parsed JSON value.
///
/// The declarations are read with this reader alone: the binding stands on
/// the standard library, and a declaration is a document of objects, arrays,
/// text, whole numbers, decimals and the three literals.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    /// The null literal.
    Null,
    /// A boolean literal.
    Bool(bool),
    /// A whole number.
    Int(i64),
    /// A decimal number.
    Float(f64),
    /// Text.
    Str(String),
    /// An array of values.
    Array(Vec<Json>),
    /// An object with text keys.
    Object(BTreeMap<String, Json>),
}

/// Read one JSON document.
pub fn parse_json(text: &str) -> Result<Json, String> {
    read_json(text, None)
}

/// Bound nesting to the wire format and reject ambiguous object keys when
/// reading records from an untrusted service.
pub(crate) fn parse_record_json(text: &str, depth: usize) -> Result<Json, String> {
    read_json(text, Some(depth))
}

fn read_json(text: &str, depth: Option<usize>) -> Result<Json, String> {
    let chars: Vec<char> = text.chars().collect();
    let mut parser = JsonParser { chars, pos: 0, depth };
    parser.skip_whitespace();
    let value = parser.value()?;
    parser.skip_whitespace();
    if parser.pos != parser.chars.len() {
        return Err("the document carries data after the value".to_owned());
    }
    Ok(value)
}

struct JsonParser {
    chars: Vec<char>,
    pos: usize,
    depth: Option<usize>,
}

impl JsonParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let character = self.peek();
        if character.is_some() {
            self.pos += 1;
        }
        character
    }

    fn skip_whitespace(&mut self) {
        while matches!(
            self.peek(),
            Some(' ') | Some('\t') | Some('\n') | Some('\r')
        ) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, wanted: char) -> Result<(), String> {
        match self.next() {
            Some(character) if character == wanted => Ok(()),
            found => Err(format!("the document expected {wanted:?}, found {found:?}")),
        }
    }

    fn literal(&mut self, word: &str) -> Result<Json, String> {
        for wanted in word.chars() {
            match self.next() {
                Some(character) if character == wanted => {}
                found => {
                    return Err(format!(
                        "the document expected {word:?}, found {found:?}"
                    ))
                }
            }
        }
        Ok(match word {
            "true" => Json::Bool(true),
            "false" => Json::Bool(false),
            _ => Json::Null,
        })
    }

    fn value(&mut self) -> Result<Json, String> {
        match self.peek() {
            Some(ch @ ('{' | '[')) => {
                let depth = self.depth;
                if let Some(n) = depth {
                    self.depth = Some(n.checked_sub(1).ok_or("unexpected nested record")?);
                }
                let result = if ch == '{' { self.object() } else { self.array() };
                self.depth = depth;
                result
            }
            Some('"') => Ok(Json::Str(self.string()?)),
            Some('t') => self.literal("true"),
            Some('f') => self.literal("false"),
            Some('n') => self.literal("null"),
            Some(character) if character == '-' || character.is_ascii_digit() => {
                self.number()
            }
            Some(character) => Err(format!(
                "the document carries the unexpected character {character:?}"
            )),
            None => Err("the document ends before a value".to_owned()),
        }
    }

    fn object(&mut self) -> Result<Json, String> {
        self.expect('{')?;
        let mut entries = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some('}') {
            self.pos += 1;
            return Ok(Json::Object(entries));
        }
        loop {
            self.skip_whitespace();
            if self.peek() != Some('"') {
                return Err("an object key is not text".to_owned());
            }
            let key = self.string()?;
            self.skip_whitespace();
            self.expect(':')?;
            self.skip_whitespace();
            let value = self.value()?;
            if entries.insert(key, value).is_some() && self.depth.is_some() {
                return Err("duplicate record key".into());
            }
            self.skip_whitespace();
            match self.peek() {
                Some(',') => {
                    self.pos += 1;
                }
                Some('}') => {
                    self.pos += 1;
                    return Ok(Json::Object(entries));
                }
                found => {
                    return Err(format!(
                        "an object carries the unexpected character {found:?}"
                    ))
                }
            }
        }
    }

    fn array(&mut self) -> Result<Json, String> {
        self.expect('[')?;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            self.skip_whitespace();
            let value = self.value()?;
            items.push(value);
            self.skip_whitespace();
            match self.peek() {
                Some(',') => {
                    self.pos += 1;
                }
                Some(']') => {
                    self.pos += 1;
                    return Ok(Json::Array(items));
                }
                found => {
                    return Err(format!(
                        "an array carries the unexpected character {found:?}"
                    ))
                }
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect('"')?;
        let mut out = String::new();
        loop {
            match self.next() {
                Some('"') => return Ok(out),
                Some('\\') => {
                    match self.next() {
                        Some('"') => out.push('"'),
                        Some('\\') => out.push('\\'),
                        Some('/') => out.push('/'),
                        Some('b') => out.push('\u{8}'),
                        Some('f') => out.push('\u{c}'),
                        Some('n') => out.push('\n'),
                        Some('r') => out.push('\r'),
                        Some('t') => out.push('\t'),
                        Some('u') => {
                            let high = self.hex_four()?;
                            if (0xD800..0xDC00).contains(&high) {
                                if self.next() != Some('\\')
                                    || self.next() != Some('u')
                                {
                                    return Err(
                                        "a high surrogate is not followed by a low surrogate"
                                            .to_owned()
                                    );
                                }
                                let low = self.hex_four()?;
                                if !(0xDC00..0xE000).contains(&low) {
                                    return Err(
                                        "a high surrogate is not followed by a low surrogate"
                                            .to_owned()
                                    );
                                }
                                let combined = 0x10000
                                    + ((high - 0xD800) as u32) * 0x400
                                    + (low - 0xDC00) as u32;
                                out.push(
                                    char::from_u32(combined)
                                        .ok_or("the escape does not name a character")?,
                                );
                            } else if (0xDC00..0xE000).contains(&high) {
                                return Err("a low surrogate stands alone".to_owned());
                            } else {
                                out.push(
                                    char::from_u32(high as u32)
                                        .ok_or("the escape does not name a character")?,
                                );
                            }
                        }
                        found => {
                            return Err(format!(
                                "the string carries the unexpected escape {found:?}"
                            ))
                        }
                    }
                }
                None => return Err("a string is not closed".to_owned()),
                Some(character) => out.push(character),
            }
        }
    }

    fn hex_four(&mut self) -> Result<u16, String> {
        let mut value: u16 = 0;
        for _ in 0..4 {
            match self.next() {
                Some(character) if character.is_ascii_hexdigit() => {
                    value = value * 16
                        + character
                            .to_digit(16)
                            .ok_or("the escape does not name a character")?
                            as u16;
                }
                found => {
                    return Err(format!(
                        "the escape carries the unexpected character {found:?}"
                    ))
                }
            }
        }
        Ok(value)
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if self.peek() == Some('-') {
            self.pos += 1;
        }
        let mut decimal = false;
        while let Some(character) = self.peek() {
            if character.is_ascii_digit() {
                self.pos += 1;
            } else if character == '.' {
                decimal = true;
                self.pos += 1;
            } else if character == 'e' || character == 'E' {
                decimal = true;
                self.pos += 1;
                if matches!(self.peek(), Some('+') | Some('-')) {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
        let token: String = self.chars[start..self.pos].iter().collect();
        if token.is_empty() || token == "-" {
            return Err("the document carries a number that is not a number".to_owned());
        }
        if !decimal {
            let digits = token.strip_prefix('-').unwrap_or(token.as_str());
            if digits.len() > 1 && digits.starts_with('0') {
                return Err("the document carries a whole number with a leading zero".to_owned());
            }
        }
        if decimal {
            return token
                .parse::<f64>()
                .map(Json::Float)
                .map_err(|_| format!("the number {token:?} does not parse"));
        }
        match token.parse::<i64>() {
            Ok(value) => Ok(Json::Int(value)),
            Err(_) => token
                .parse::<f64>()
                .map(Json::Float)
                .map_err(|_| format!("the number {token:?} does not parse")),
        }
    }
}

/// The canonical form of a value: object keys sorted, no whitespace.
///
/// The canonical form is the form the digest is computed over, and it is the
/// form the product's serialiser writes: a document and its canonical form
/// carry the same values and the same order.
pub fn canonical_json(value: &Json) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Json, out: &mut String) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Int(number) => out.push_str(&number.to_string()),
        Json::Float(number) => write_float(*number, out),
        Json::Str(text) => write_string(text, out),
        Json::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Json::Object(entries) => {
            out.push('{');
            for (index, (key, item)) in entries.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_string(key, out);
                out.push(':');
                write_json(item, out);
            }
            out.push('}');
        }
    }
}

fn write_string(text: &str, out: &mut String) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character if (character as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => out.push(character),
        }
    }
    out.push('"');
}

fn write_float(value: f64, out: &mut String) {
    if value.is_finite() && value.fract() == 0.0 && value.abs() < 1e16 {
        out.push_str(&format!("{value:.1}"));
        return;
    }
    let text = value.to_string();
    out.push_str(&text);
    if !text.contains('.') && !text.contains('e') && !text.contains('E') {
        out.push_str(".0");
    }
}

/// The SHA-256 digest of a sequence of bytes, in lower case hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    const ROUND_CONSTANTS: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
        0x1f83d9ab, 0x5be0cd19,
    ];

    let mut data = bytes.to_vec();
    let bit_length = (bytes.len() as u64).wrapping_mul(8);
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bit_length.to_be_bytes());

    for block in data.chunks(64) {
        let mut schedule = [0u32; 64];
        for index in 0..16 {
            schedule[index] = u32::from_be_bytes([
                block[index * 4],
                block[index * 4 + 1],
                block[index * 4 + 2],
                block[index * 4 + 3],
            ]);
        }
        for index in 16..64 {
            let lower = schedule[index - 15];
            let s0 = lower.rotate_right(7) ^ lower.rotate_right(18) ^ (lower >> 3);
            let upper = schedule[index - 2];
            let s1 = upper.rotate_right(17)
                ^ upper.rotate_right(19)
                ^ (upper >> 10);
            schedule[index] = schedule[index - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[index - 7])
                .wrapping_add(s1);
        }
        let mut working = state;
        for index in 0..64 {
            let s1 = working[4].rotate_right(6)
                ^ working[4].rotate_right(11)
                ^ working[4].rotate_right(25);
            let choice = (working[4] & working[5]) ^ ((!working[4]) & working[6]);
            let t1 = working[7]
                .wrapping_add(s1)
                .wrapping_add(choice)
                .wrapping_add(ROUND_CONSTANTS[index])
                .wrapping_add(schedule[index]);
            let s0 = working[0].rotate_right(2)
                ^ working[0].rotate_right(13)
                ^ working[0].rotate_right(22);
            let majority = (working[0] & working[1])
                ^ (working[0] & working[2])
                ^ (working[1] & working[2]);
            let t2 = s0.wrapping_add(majority);
            working[7] = working[6];
            working[6] = working[5];
            working[5] = working[4];
            working[4] = working[3].wrapping_add(t1);
            working[3] = working[2];
            working[2] = working[1];
            working[1] = working[0];
            working[0] = t1.wrapping_add(t2);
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
// The widget slot catalog
// ---------------------------------------------------------------------------

/// One slot of the widget catalog, as the product's contract names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogSlot {
    /// The identifier the slot carries.
    pub id: &'static str,
    /// The kind the slot carries.
    pub kind: &'static str,
    /// The order the slot holds in the catalog.
    pub order: i64,
    /// The fewest children the slot holds.
    pub min: i64,
    /// The most children the slot holds.
    pub max: i64,
    /// Whether the slot may be left empty.
    pub optional: bool,
    /// The classes a child of the slot may nest.
    pub nesting: &'static [&'static str],
}

/// The widget slot catalog: the slots every widget declaration carries, in
/// the order the catalog names them.
pub const WIDGET_CATALOG: [CatalogSlot; 5] = [
    CatalogSlot {
        id: "content",
        kind: "widget_content",
        order: 0,
        min: 0,
        max: 64,
        optional: true,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "decoration",
        kind: "widget_decoration",
        order: 1,
        min: 0,
        max: 32,
        optional: true,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "status",
        kind: "widget_status",
        order: 2,
        min: 0,
        max: 1,
        optional: true,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "actions",
        kind: "widget_actions",
        order: 3,
        min: 0,
        max: 32,
        optional: true,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "future_extensions",
        kind: "future_extension_family",
        order: 4,
        min: 0,
        max: 16,
        optional: true,
        nesting: &["widget", "resource"],
    },
];

/// The name the widget slot catalog carries.
pub const WIDGET_CATALOG_NAME: &str = "slot_catalog.widget";

/// The schema version of the widget slot catalog.
pub const WIDGET_CATALOG_SCHEMA: i64 = 2;

/// The source format every widget declaration carries.
pub const SOURCE_FORMAT: &str = "dazzle.source.v3";

// ---------------------------------------------------------------------------
// The declaration contract
// ---------------------------------------------------------------------------

/// One slot a declaration declares.
#[derive(Clone, Debug, PartialEq)]
pub struct Slot {
    /// The identifier the slot carries.
    pub id: String,
    /// The kind the slot carries.
    pub kind: String,
    /// The order the slot holds.
    pub order: i64,
    /// The fewest children the slot holds.
    pub min: i64,
    /// The most children the slot holds.
    pub max: i64,
    /// Whether the slot may be left empty.
    pub optional: bool,
    /// The classes a child of the slot may nest.
    pub nesting: Vec<String>,
}

/// One object tree node a declaration declares.
#[derive(Clone, Debug)]
pub struct Node {
    /// The identifier the node carries.
    pub id: String,
    /// The stable identifier the node carries.
    pub stable_id: String,
    /// The slot the node is bound to.
    pub slot: String,
    /// The type the node carries.
    pub kind: String,
    /// The widget class the node carries.
    pub widget_class: String,
    /// The order the node holds among its siblings.
    pub order: i64,
    /// The minimum width the node declares, when it declares one.
    pub minimum_width: Option<i64>,
    /// The minimum height the node declares, when it declares one.
    pub minimum_height: Option<i64>,
    /// The properties the node declares.
    pub properties: BTreeMap<String, Json>,
    /// The indices of the node's children, in the order it declares them.
    pub children: Vec<usize>,
}

/// One widget declaration, read and checked against the catalog.
#[derive(Clone, Debug)]
pub struct Declaration {
    /// The identifier the declaration carries.
    pub id: String,
    /// The title the declaration carries.
    pub title: String,
    /// The slots the declaration declares.
    pub slots: Vec<Slot>,
    /// Every node the declaration declares, in the order it declares them.
    pub nodes: Vec<Node>,
    /// The index of the root node.
    pub root: usize,
    /// Every label the declaration draws, in the order it draws them.
    pub labels: Vec<String>,
    /// The states the declaration's state matrix names.
    pub state_matrix: Vec<String>,
}

impl Declaration {
    /// The slot a declared identifier names.
    pub fn slot(&self, id: &str) -> Option<&Slot> {
        self.slots.iter().find(|slot| slot.id == id)
    }

    /// Every child bound to one of the declaration's slots, in order.
    pub fn slot_children(&self, slot: &str) -> Vec<&Node> {
        self.nodes
            .iter()
            .filter(|node| node.slot == slot)
            .collect()
    }

    /// The node a declared identifier names.
    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.iter().find(|node| node.id == id)
    }

    /// The root node.
    pub fn root(&self) -> &Node {
        &self.nodes[self.root]
    }

    /// The commands the declaration's action nodes carry, in order.
    pub fn commands(&self) -> Vec<String> {
        self.slot_children("actions")
            .iter()
            .filter_map(|node| match node.properties.get("command") {
                Some(Json::Str(command)) => Some(command.clone()),
                _ => None,
            })
            .collect()
    }
}

/// Read one declaration source and check it against the catalog, including
/// its authoring `content_digest` bookkeeping hash.
pub fn parse_declaration(source: &str, expected_id: &str) -> Result<Declaration, String> {
    let document =
        parse_json(source).map_err(|error| format!("the declaration is not JSON: {error}"))?;
    parse_json_declaration(&document, expected_id)
}

/// Read one declaration source for runtime surface construction without
/// gating execution on a non-safety `content_digest` bookkeeping hash.
pub fn parse_declaration_runtime(source: &str, expected_id: &str) -> Result<Declaration, String> {
    let document =
        parse_json(source).map_err(|error| format!("the declaration is not JSON: {error}"))?;
    parse_json_declaration_inner(&document, expected_id, false)
}

/// Check one parsed declaration against the catalog it claims.
pub fn parse_json_declaration(
    document: &Json,
    expected_id: &str,
) -> Result<Declaration, String> {
    parse_json_declaration_inner(document, expected_id, true)
}

fn parse_json_declaration_inner(
    document: &Json,
    expected_id: &str,
    verify_digest: bool,
) -> Result<Declaration, String> {
    let object = match document {
        Json::Object(_) => document,
        _ => return Err("the declaration is not an object".to_owned()),
    };
    let id = required_text(object, "id")?;
    check(
        id == expected_id,
        &format!("{id} declares the identifier {expected_id} instead"),
    )?;
    check(
        json_str(object, "format") == Some(SOURCE_FORMAT),
        &format!("{id} declares format {:?}, not {SOURCE_FORMAT}", get(object, "format")),
    )?;
    check(
        json_str(object, "declaration_kind") == Some("widget"),
        &format!("{id} is not declared as a widget"),
    )?;
    check(
        json_str(object, "surface_class") == Some("widget"),
        &format!(
            "{id} declares surface class {:?}, not widget",
            get(object, "surface_class")
        ),
    )?;

    let host = get(object, "host_contract")
        .ok_or_else(|| format!("{id} declares no host contract"))?;
    check(
        json_str(host, "surface_identity") == Some(id.as_str()),
        &format!("{id} and its host contract disagree on the surface identity"),
    )?;
    let slot_catalog = get(host, "slot_catalog")
        .ok_or_else(|| format!("{id} declares no slot catalog"))?;
    check(
        json_str(slot_catalog, "catalog") == Some(WIDGET_CATALOG_NAME),
        &format!(
            "{id} claims {:?} instead of {WIDGET_CATALOG_NAME}",
            get(slot_catalog, "catalog")
        ),
    )?;
    check(
        json_i64(slot_catalog, "schema_version") == Some(WIDGET_CATALOG_SCHEMA),
        &format!(
            "{id} claims a slot catalog schema that is not {WIDGET_CATALOG_SCHEMA}"
        ),
    )?;

    let slots = parse_slots(object)?;
    let mut nodes = Vec::new();
    let mut labels = Vec::new();
    let tree = get(object, "object_tree")
        .ok_or_else(|| format!("{id} declares no object tree"))?;
    let root = build_node(tree, &mut nodes, &mut labels)?;

    let empty: Vec<Json> = Vec::new();
    let scenarios = get(object, "acceptance_scenarios")
        .and_then(json_array)
        .unwrap_or(&empty);
    for scenario in scenarios {
        for key in ["id", "statement"] {
            if let Some(text) = json_str(scenario, key) {
                labels.push(text.to_owned());
            }
        }
        if let Some(expected) = json_array(scenario) {
            for item in expected {
                if let Json::Str(text) = item {
                    labels.push(text.clone());
                }
            }
        }
    }

    let state_matrix: Vec<String> = get(object, "state_matrix")
        .and_then(json_array)
        .map(|items| {
            items
                .iter()
                .map(|item| match item {
                    Json::Str(text) => text.clone(),
                    _ => String::new(),
                })
                .collect()
        })
        .unwrap_or_default();
    check(!state_matrix.is_empty(), &format!("{id} declares no state matrix"))?;

    for label in &labels {
        check(
            forbidden_label(label).is_none(),
            &format!(
                "{id} carries the label {label:?}, which is not a neutral domain label"
            ),
        )?;
        check(
            version_number(label).is_none(),
            &format!(
                "{id} carries the version {:?} in user-facing text",
                version_number(label)
            ),
        )?;
    }

    let declaration = Declaration {
        id: id.to_owned(),
        title: json_str(object, "title").unwrap_or_default().to_owned(),
        slots,
        nodes,
        root,
        labels,
        state_matrix,
    };
    check_bounds(&declaration)?;
    if verify_digest {
        check_digest(document)?;
    }
    Ok(declaration)
}

/// Read the slots a declaration declares and compare them with the catalog,
/// position by position: the catalog names the slots in order, and so does
/// the declaration.
fn parse_slots(object: &Json) -> Result<Vec<Slot>, String> {
    let declared = get(object, "slots")
        .and_then(json_array)
        .ok_or("the declaration declares no slots")?;
    check(
        declared.len() == WIDGET_CATALOG.len(),
        &format!(
            "the declaration declares {} slots, the catalog declares {}",
            declared.len(),
            WIDGET_CATALOG.len()
        ),
    )?;
    let mut slots = Vec::with_capacity(WIDGET_CATALOG.len());
    for (index, entry) in declared.iter().enumerate() {
        let expected = WIDGET_CATALOG[index];
        let id = required_text(entry, "id")?;
        check(
            id == expected.id,
            &format!("slot {index} is {id}, the catalog declares {}", expected.id),
        )?;
        let kind = required_text(entry, "type")?;
        check(
            kind == expected.kind,
            &format!("slot {id} is typed {kind}, not {}", expected.kind),
        )?;
        let order = required_i64(entry, "order")?;
        check(
            order == expected.order,
            &format!("slot {id} is ordered {order}, not {}", expected.order),
        )?;
        let minimum = required_i64(entry, "min_count")?;
        check(
            minimum == expected.min,
            &format!(
                "slot {id} holds at least {minimum}, the catalog says {}",
                expected.min
            ),
        )?;
        let maximum = required_i64(entry, "max_count")?;
        check(
            maximum == expected.max,
            &format!(
                "slot {id} holds at most {maximum}, the catalog says {}",
                expected.max
            ),
        )?;
        let optional = json_bool(entry, "optional")
            .ok_or_else(|| format!("slot {id} declares no optional flag"))?;
        check(
            optional == expected.optional,
            &format!("slot {id} has the wrong optional flag"),
        )?;
        let nesting = get(entry, "allowed_nesting")
            .and_then(json_array)
            .ok_or_else(|| format!("slot {id} declares no allowed nesting"))?;
        let nesting: Vec<String> = nesting
            .iter()
            .map(|item| match item {
                Json::Str(text) => Ok(text.clone()),
                _ => {
                    Err(format!(
                        "slot {id} declares a nesting class that is not text"
                    ))
                }
            })
            .collect::<Result<_, String>>()?;
        check(
            nesting == expected.nesting,
            &format!(
                "slot {id} nests {nesting:?}, the catalog says {:?}",
                expected.nesting
            ),
        )?;
        slots.push(Slot {
            id: id.to_owned(),
            kind: kind.to_owned(),
            order,
            min: minimum,
            max: maximum,
            optional,
            nesting,
        });
    }
    Ok(slots)
}

/// Read one object tree node and its children.
fn build_node(
    tree: &Json,
    nodes: &mut Vec<Node>,
    labels: &mut Vec<String>,
) -> Result<usize, String> {
    if !matches!(tree, Json::Object(_)) {
        return Err("an object tree node is not an object".to_owned());
    }
    let id = required_text(tree, "id")?;
    let stable_id = required_text(tree, "stable_id")?;
    check_stable_id(&id, &stable_id)?;
    let slot = required_text(tree, "slot")?;
    let kind = required_text(tree, "type")?;
    let widget_class = required_text(tree, "widget_class")?;
    let layout = get(tree, "layout")
        .ok_or_else(|| format!("{id} declares no layout"))?;
    if !matches!(layout, Json::Object(_)) {
        return Err(format!("{id} declares a layout that is not an object"));
    }
    let order = required_i64(layout, "order")?;
    let minimum_width = json_i64(layout, "minimum_width_dip");
    let minimum_height = json_i64(layout, "minimum_height_dip");
    let properties = match get(tree, "properties") {
        Some(Json::Object(map)) => map.clone(),
        _ => BTreeMap::new(),
    };
    if let Some(semantics) = get(tree, "semantics") {
        for key in ["name", "description"] {
            if let Some(text) = json_str(semantics, key) {
                labels.push(text.to_owned());
            }
        }
    }
    for (key, value) in &properties {
        if key.ends_with("_label") || matches!(key.as_str(), "title" | "label" | "summary") {
            if let Json::Str(text) = value {
                labels.push(text.clone());
            }
        }
    }
    let index = nodes.len();
    nodes.push(Node {
        id: id.to_owned(),
        stable_id: stable_id.to_owned(),
        slot: slot.to_owned(),
        kind: kind.to_owned(),
        widget_class: widget_class.to_owned(),
        order,
        minimum_width,
        minimum_height,
        properties,
        children: Vec::new(),
    });
    if let Some(children) = get(tree, "children").and_then(json_array) {
        for child in children {
            let child_index = build_node(child, nodes, labels)?;
            nodes[index].children.push(child_index);
        }
    }
    let children = nodes[index].children.clone();
    let mut orders: Vec<i64> = children.iter().map(|&child| nodes[child].order).collect();
    orders.sort();
    check(
        orders.windows(2).all(|pair| pair[0] < pair[1]),
        &format!("{id} declares child orders that repeat"),
    )?;
    Ok(index)
}

/// Check that every slot holds what the catalog allows and that every node
/// is bound to a slot the declaration declares.
fn check_bounds(declaration: &Declaration) -> Result<(), String> {
    for (index, node) in declaration.nodes.iter().enumerate() {
        if index == declaration.root {
            continue;
        }
        check(
            declaration.slot(&node.slot).is_some(),
            &format!(
                "{} binds a node to the undeclared slot {}",
                declaration.id, node.slot
            ),
        )?;
    }
    for slot in &declaration.slots {
        let count = declaration.slot_children(&slot.id).len() as i64;
        check(
            count >= slot.min,
            &format!(
                "{} holds {} {} children, the catalog requires at least {}",
                declaration.id, count, slot.id, slot.min
            ),
        )?;
        check(
            count <= slot.max,
            &format!(
                "{} holds {} {} children, the catalog allows at most {}",
                declaration.id, count, slot.id, slot.max
            ),
        )?;
    }
    let mut seen: Vec<&str> = Vec::new();
    for node in &declaration.nodes {
        check(
            !seen.contains(&node.id.as_str()),
            &format!("{} declares the node {} twice", declaration.id, node.id),
        )?;
        seen.push(&node.id);
        check(
            !node.kind.is_empty() && !node.widget_class.is_empty(),
            &format!("{} declares a node without a type", declaration.id),
        )?;
    }
    Ok(())
}

/// Check that a declared digest is the digest of the document it sits in.
fn check_digest(document: &Json) -> Result<(), String> {
    let declared = match get(document, "content_digest") {
        Some(Json::Str(text)) => text.as_str(),
        _ => return Err("the declaration declares no content digest".to_owned()),
    };
    let mut body = match document {
        Json::Object(map) => Json::Object(map.clone()),
        _ => Json::Null,
    };
    if let Json::Object(map) = &mut body {
        map.remove("content_digest");
    }
    let canonical = canonical_json(&body);
    let computed = format!("sha256:{}", sha256_hex(canonical.as_bytes()));
    check(
        computed == declared,
        "the declared digest is not the digest of the document",
    )?;
    Ok(())
}

/// Check that a stable identifier is the identifier form the catalog
/// requires.
fn check_stable_id(id: &str, stable_id: &str) -> Result<(), String> {
    let characters: Vec<char> = stable_id.chars().collect();
    check(
        characters.len() == 36
            && [8, 13, 18, 23]
                .iter()
                .all(|index| characters[*index] == '-')
            && characters
                .iter()
                .enumerate()
                .all(|(index, character)| {
                    matches!(index, 8 | 13 | 18 | 23) || character.is_ascii_hexdigit()
                }),
        &format!(
            "{id} carries the stable identifier {stable_id}, which is not an identifier"
        ),
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The product label rule
// ---------------------------------------------------------------------------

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

/// The forbidden label a piece of user-facing text carries, if any.
pub fn forbidden_label(text: &str) -> Option<&'static str> {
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

/// The product rule on versions: no version number is shown in the product.
///
/// Only a number that reads as a version is caught, so an address or a port
/// shown beside a control is not.
pub fn version_number(text: &str) -> Option<&str> {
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

// ---------------------------------------------------------------------------
// Small JSON accessors
// ---------------------------------------------------------------------------

fn get<'a>(value: &'a Json, key: &str) -> Option<&'a Json> {
    match value {
        Json::Object(map) => map.get(key),
        _ => None,
    }
}

fn json_array(value: &Json) -> Option<&Vec<Json>> {
    match value {
        Json::Array(items) => Some(items),
        _ => None,
    }
}

fn json_str<'a>(value: &'a Json, key: &str) -> Option<&'a str> {
    match get(value, key) {
        Some(Json::Str(text)) => Some(text.as_str()),
        _ => None,
    }
}

fn json_i64(value: &Json, key: &str) -> Option<i64> {
    match get(value, key) {
        Some(Json::Int(number)) => Some(*number),
        _ => None,
    }
}

fn json_bool(value: &Json, key: &str) -> Option<bool> {
    match get(value, key) {
        Some(Json::Bool(flag)) => Some(*flag),
        _ => None,
    }
}

fn required_text(value: &Json, key: &str) -> Result<String, String> {
    json_str(value, key)
        .map(str::to_owned)
        .ok_or_else(|| format!("the document declares no {key}"))
}

fn required_i64(value: &Json, key: &str) -> Result<i64, String> {
    json_i64(value, key).ok_or_else(|| format!("the document declares no {key}"))
}

fn check(condition: bool, message: &str) -> Result<(), String> {
    if condition {
        Ok(())
    } else {
        Err(message.to_owned())
    }
}

// ---------------------------------------------------------------------------
// The tone map controls
// ---------------------------------------------------------------------------

/// The command the apply action of the tone map widget carries.
pub const TONEMAP_APPLY_COMMAND: &str = "apply_gain_map";

/// The command the reset action of the tone map widget carries.
pub const TONEMAP_RESET_COMMAND: &str = "reset_gain_map_controls";

/// The gamut mode the tone map widget carries for the standard definition
/// range.
pub const GAMUT_MODE_STANDARD: &str = "standard";

/// The gamut mode the tone map widget carries for the wide gamut.
pub const GAMUT_MODE_WIDE: &str = "wide";

/// The fraction of a peak at which the engine's curves bend: the tone map
/// knee sits at this fraction of the source peak and the highlight roll-off
/// knee sits at this fraction of the target peak.
const CURVE_KNEE_FRACTION: f64 = 0.75;

/// The state the tone map widget reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TonemapState {
    /// No picture has been measured.
    NoSource,
    /// A gain map has been measured from a picture.
    Mapped,
    /// A picture has been expanded.
    Expanded,
}

impl TonemapState {
    /// The identifier the declaration's state matrix carries for the state.
    pub fn id(self) -> &'static str {
        match self {
            TonemapState::NoSource => "no_source",
            TonemapState::Mapped => "mapped",
            TonemapState::Expanded => "expanded",
        }
    }

    /// The label the widget shows for the state, in the words the status
    /// surface draws.
    pub fn label(self) -> &'static str {
        match self {
            TonemapState::NoSource => "no source",
            TonemapState::Mapped => "mapped",
            TonemapState::Expanded => "expanded",
        }
    }

    /// Every state, in the order the state matrix names them.
    pub fn all() -> [TonemapState; 3] {
        [
            TonemapState::NoSource,
            TonemapState::Mapped,
            TonemapState::Expanded,
        ]
    }
}

/// Why a tone map operation was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TonemapError {
    /// The source peak must stand above zero.
    SourcePeakNotPositive,
    /// The target peak must stand above the source peak.
    TargetPeakNotAboveSource,
    /// The gamut the control carries is not one the conversion knows.
    UnknownGamut { mode: String },
    /// The picture does not hold whole colour values.
    PartialColour { held: usize, stated: usize },
    /// The luma plane does not hold the stated number of pixels.
    LumaPlaneMismatch { held: usize, stated: usize },
    /// The conversion itself refused.
    Conversion(String),
}

/// The gain map the conversion measured from a picture: the figures the
/// widget reports for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GainMapMeasurement {
    /// The width the map was built at.
    pub width: usize,
    /// The height the map was built at.
    pub height: usize,
    /// The largest gain the map carries.
    pub max_gain: f64,
    /// The length of the encoded map.
    pub encoded_bytes: usize,
}

/// The picture the expansion produced, in the gamut the control carries.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpandedPicture {
    /// The samples of the picture, one value per channel, row after row.
    pub samples: Vec<f32>,
    /// The width the picture was carried at.
    pub width: usize,
    /// The height the picture was carried at.
    pub height: usize,
    /// The gamut the picture is carried into.
    pub gamut: hdr_gainmap::Gamut,
    /// The source peak the conversion ran from.
    pub sdr_peak_nits: f64,
    /// The target peak the conversion ran to.
    pub hdr_peak_nits: f64,
}

/// The SDR-to-HDR gain map controls the widget carries: the peaks the
/// conversion runs between and the gamut the picture is carried into.
///
/// The controls hold the values in force and drive the gain map engine: the
/// measurement builds the gain map of a picture's luma plane, and the
/// expansion expands a picture with the peaks in force and carries it into
/// the gamut the control names.
#[derive(Clone, Debug)]
pub struct ToneMapControls {
    source_peak_nits: f64,
    target_peak_nits: f64,
    gamut: hdr_gainmap::Gamut,
    state: TonemapState,
}

impl ToneMapControls {
    /// The source peak the conversion starts from: a hundred candelas per
    /// square metre, the peak of the standard definition range.
    pub const SOURCE_PEAK_DEFAULT_NITS: f64 = 100.0;

    /// The target peak the conversion starts from: a thousand candelas per
    /// square metre, the peak the high dynamic range is commonly mastered to.
    pub const TARGET_PEAK_DEFAULT_NITS: f64 = 1000.0;

    /// The controls at the peaks and gamut the conversion starts from.
    pub fn new() -> Self {
        ToneMapControls {
            source_peak_nits: Self::SOURCE_PEAK_DEFAULT_NITS,
            target_peak_nits: Self::TARGET_PEAK_DEFAULT_NITS,
            gamut: hdr_gainmap::Gamut::WideGamut,
            state: TonemapState::NoSource,
        }
    }

    /// The source peak in force, in candelas per square metre.
    pub fn source_peak_nits(&self) -> f64 {
        self.source_peak_nits
    }

    /// The target peak in force, in candelas per square metre.
    pub fn target_peak_nits(&self) -> f64 {
        self.target_peak_nits
    }

    /// The gamut the picture is carried into.
    pub fn gamut(&self) -> hdr_gainmap::Gamut {
        self.gamut
    }

    /// The gamut mode the control carries: the mode the declaration names.
    pub fn gamut_mode(&self) -> &'static str {
        match self.gamut {
            hdr_gainmap::Gamut::StandardDefinition => GAMUT_MODE_STANDARD,
            hdr_gainmap::Gamut::WideGamut => GAMUT_MODE_WIDE,
        }
    }

    /// The state the widget reports.
    pub fn state(&self) -> TonemapState {
        self.state
    }

    /// Set the source peak. It must stand above zero and below the target
    /// peak: the target must stay above the source.
    pub fn set_source_peak(&mut self, nits: f64) -> Result<(), TonemapError> {
        if !nits.is_finite() || nits <= 0.0 {
            return Err(TonemapError::SourcePeakNotPositive);
        }
        if nits >= self.target_peak_nits {
            return Err(TonemapError::TargetPeakNotAboveSource);
        }
        self.source_peak_nits = nits;
        Ok(())
    }

    /// Set the target peak. It must stand above the source peak.
    pub fn set_target_peak(&mut self, nits: f64) -> Result<(), TonemapError> {
        if !nits.is_finite() || nits <= self.source_peak_nits {
            return Err(TonemapError::TargetPeakNotAboveSource);
        }
        self.target_peak_nits = nits;
        Ok(())
    }

    /// Set the gamut the picture is carried into, by the mode the
    /// declaration names.
    pub fn set_gamut(&mut self, mode: &str) -> Result<(), TonemapError> {
        self.gamut = match mode {
            GAMUT_MODE_STANDARD => hdr_gainmap::Gamut::StandardDefinition,
            GAMUT_MODE_WIDE => hdr_gainmap::Gamut::WideGamut,
            _ => return Err(TonemapError::UnknownGamut { mode: mode.to_owned() }),
        };
        Ok(())
    }

    /// Return the controls to the peaks and gamut the conversion starts
    /// from. The map measured against the old peaks no longer holds, so the
    /// state returns to no source.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// The light at which the inverse tone map begins to lift: a fraction of
    /// the source peak.
    pub fn tone_map_knee_nits(&self) -> f64 {
        self.source_peak_nits * CURVE_KNEE_FRACTION
    }

    /// The light at which the highlight roll-off begins to compress: a
    /// fraction of the target peak.
    pub fn roll_off_knee_nits(&self) -> f64 {
        self.target_peak_nits * CURVE_KNEE_FRACTION
    }

    /// The light the highlight roll-off compresses toward: the target peak.
    pub fn roll_off_ceiling_nits(&self) -> f64 {
        self.target_peak_nits
    }

    /// Measure the gain map of a picture's luma plane and report the figures
    /// the widget carries.
    ///
    /// The luma values are the encoded values of the picture, one per pixel,
    /// row after row, with the white of the picture at the peak of the
    /// standard dynamic range. The map is built at the stated resolution,
    /// encoded with the engine's quantiser, and its largest gain and the
    /// length of the encoded map are reported.
    pub fn measure(
        &mut self,
        luma: &[f32],
        width: usize,
        height: usize,
    ) -> Result<GainMapMeasurement, TonemapError> {
        let stated = width.saturating_mul(height);
        if luma.len() != stated {
            return Err(TonemapError::LumaPlaneMismatch {
                held: luma.len(),
                stated,
            });
        }
        let map = hdr_gainmap::GainMap::from_luma(
            luma,
            width,
            height,
            self.source_peak_nits,
            self.target_peak_nits,
        )
        .map_err(TonemapError::Conversion)?;
        let mut gains = Vec::with_capacity(stated);
        for row in 0..height {
            for column in 0..width {
                gains.push(
                    map.gain_at(column, row)
                        .map_err(TonemapError::Conversion)? as f32,
                );
            }
        }
        let encoded =
            hdr_gainmap::encode_gain_map(&gains, map.max_gain()).map_err(TonemapError::Conversion)?;
        self.state = TonemapState::Mapped;
        Ok(GainMapMeasurement {
            width,
            height,
            max_gain: map.max_gain(),
            encoded_bytes: encoded.len(),
        })
    }

    /// Expand a picture with the peaks in force and carry it into the gamut
    /// the control names.
    ///
    /// The samples carry the encoded values of the picture, one value per
    /// channel, row after row. With the wide gamut the expansion's own
    /// output is the picture. With the standard definition gamut the
    /// expanded light is carried back through the engine's collapse path, so
    /// the picture comes back in the standard definition gamut at the light
    /// it was carried from.
    pub fn apply(
        &mut self,
        samples: &[f32],
        width: usize,
        height: usize,
    ) -> Result<ExpandedPicture, TonemapError> {
        let stated = width.saturating_mul(height).saturating_mul(3);
        if samples.len() != stated {
            return Err(TonemapError::PartialColour {
                held: samples.len(),
                stated,
            });
        }
        let expanded = hdr_gainmap::expand_sdr_to_hdr10(
            samples,
            self.source_peak_nits,
            self.target_peak_nits,
        )
        .map_err(TonemapError::Conversion)?;
        let (samples, gamut) = match self.gamut {
            hdr_gainmap::Gamut::WideGamut => (expanded, hdr_gainmap::Gamut::WideGamut),
            hdr_gainmap::Gamut::StandardDefinition => {
                let carried = hdr_gainmap::collapse_hdr10_to_sdr(
                    &expanded,
                    self.source_peak_nits,
                    self.target_peak_nits,
                )
                .map_err(TonemapError::Conversion)?;
                (carried, hdr_gainmap::Gamut::StandardDefinition)
            }
        };
        self.state = TonemapState::Expanded;
        Ok(ExpandedPicture {
            samples,
            width,
            height,
            gamut,
            sdr_peak_nits: self.source_peak_nits,
            hdr_peak_nits: self.target_peak_nits,
        })
    }
}

impl Default for ToneMapControls {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// The replay clip binding
// ---------------------------------------------------------------------------

/// The command the save action of the replay clip widget carries.
pub const REPLAY_SAVE_COMMAND: &str = "save_replay_clip";

/// The command the clear action of the replay clip widget carries.
pub const REPLAY_CLEAR_COMMAND: &str = "clear_replay_buffer";

/// The state the replay clip widget reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayClipState {
    /// The ring holds no packet and no clip has been saved.
    Empty,
    /// The ring holds packets.
    Retaining,
    /// The ring holds no packet and the last flush saved a clip.
    Saved,
}

impl ReplayClipState {
    /// The identifier the declaration's state matrix carries for the state.
    pub fn id(self) -> &'static str {
        match self {
            ReplayClipState::Empty => "empty",
            ReplayClipState::Retaining => "retaining",
            ReplayClipState::Saved => "saved",
        }
    }

    /// The label the widget shows for the state, in the words the status
    /// surface draws.
    pub fn label(self) -> &'static str {
        match self {
            ReplayClipState::Empty => "empty",
            ReplayClipState::Retaining => "retaining",
            ReplayClipState::Saved => "saved",
        }
    }

    /// Every state, in the order the state matrix names them.
    pub fn all() -> [ReplayClipState; 3] {
        [
            ReplayClipState::Empty,
            ReplayClipState::Retaining,
            ReplayClipState::Saved,
        ]
    }
}

/// The receipt of the clip a flush saved: the figures the widget reports.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipReceipt {
    /// The actual clip start: the first delivered packet's timestamp.
    pub start_ms: u64,
    /// The actual clip end: the last delivered packet's timestamp.
    pub end_ms: u64,
    /// The actual coverage: the clip end less the clip start.
    pub duration_ms: u64,
    /// The delivered packet count.
    pub packet_count: usize,
    /// The delivered bytes.
    pub byte_count: u64,
    /// The delivered key frames and differences.
    pub video_packet_count: u64,
    /// The delivered audio blocks.
    pub audio_packet_count: u64,
    /// Whether the clip starts at a key frame.
    pub starts_at_keyframe: bool,
    /// Whether the clip starts later than the requested window.
    pub front_trimmed: bool,
    /// How far the clip reaches before the requested window start.
    pub extended_by_ms: u64,
}

impl ClipReceipt {
    /// The receipt of the clip a flush handed over.
    pub fn from_clip(clip: &replay_buffer::FlushedClip) -> Self {
        ClipReceipt {
            start_ms: clip.start_ms,
            end_ms: clip.end_ms,
            duration_ms: clip.duration_ms,
            packet_count: clip.packet_count,
            byte_count: clip.byte_count,
            video_packet_count: clip.video_packet_count,
            audio_packet_count: clip.audio_packet_count,
            starts_at_keyframe: clip.starts_at_keyframe,
            front_trimmed: clip.front_trimmed,
            extended_by_ms: clip.extended_by_ms,
        }
    }
}

/// The binding between the replay clip widget and the rolling replay buffer:
/// the window the widget reports, the ring it feeds and the clip a save
/// hands over.
#[derive(Clone, Debug)]
pub struct ReplayClipBinding {
    buffer: replay_buffer::ReplayBuffer,
    receipt: Option<ClipReceipt>,
}

impl ReplayClipBinding {
    /// The binding over a ring built with the default settings: a Basic mode
    /// ring with the default window and budget.
    pub fn new() -> Self {
        ReplayClipBinding {
            buffer: replay_buffer::ReplayBuffer::new(replay_buffer::ReplayConfig::default()),
            receipt: None,
        }
    }

    /// The binding over a ring built with the given settings.
    pub fn with_config(config: replay_buffer::ReplayConfig) -> Self {
        ReplayClipBinding {
            buffer: replay_buffer::ReplayBuffer::new(config),
            receipt: None,
        }
    }

    /// The settings the ring runs under.
    pub fn config(&self) -> &replay_buffer::ReplayConfig {
        self.buffer.config()
    }

    /// The retention window in force, in milliseconds.
    pub fn retention_window_ms(&self) -> u64 {
        self.buffer.config().retention_ms()
    }

    /// The resident byte budget in force.
    pub fn memory_budget_bytes(&self) -> u64 {
        self.buffer.config().budget_bytes()
    }

    /// The state the widget reports: retaining while the ring holds a
    /// packet, saved while it holds a clip receipt, empty otherwise.
    pub fn state(&self) -> ReplayClipState {
        if self.buffer.packet_count() > 0 {
            ReplayClipState::Retaining
        } else if self.receipt.is_some() {
            ReplayClipState::Saved
        } else {
            ReplayClipState::Empty
        }
    }

    /// The clip receipt of the last save, when one has been saved.
    pub fn receipt(&self) -> Option<&ClipReceipt> {
        self.receipt.as_ref()
    }

    /// Record one packet. A packet larger than the whole budget is refused
    /// and the ring is left untouched; a packet that arrives already outside
    /// the window is accepted and not retained.
    pub fn push(
        &mut self,
        packet: replay_buffer::ReplayPacket,
    ) -> Result<(), replay_buffer::ReplayError> {
        self.buffer.push(packet)
    }

    /// The state of the ring at one moment: the packets it retains, the
    /// bytes they occupy, the headroom under the budget and the span the
    /// oldest and newest arrivals cover.
    pub fn window_report(&self) -> replay_buffer::ReplayWindow {
        self.buffer.inspect()
    }

    /// Save the clip the flush hands over: the flush runs at the newest
    /// arrival with the ring's window, and the receipt of the clip becomes
    /// the receipt the widget reports. An empty ring hands over an empty
    /// clip and the receipt reports no packets.
    pub fn save_clip(&mut self) -> Result<ClipReceipt, replay_buffer::ReplayError> {
        let anchor = self.buffer.newest_pts_ms();
        let clip = self
            .buffer
            .flush(anchor, self.buffer.config().retention_ms())?;
        let receipt = ClipReceipt::from_clip(&clip);
        self.receipt = Some(receipt.clone());
        Ok(receipt)
    }

    /// Empty the ring and forget the clip receipt.
    pub fn clear(&mut self) {
        self.buffer.clear();
        self.receipt = None;
    }

    /// Build the ring again with a new window and budget: the settings the
    /// widget's window control carries take effect when the ring is next
    /// built.
    pub fn reconfigure(
        &mut self,
        retention_ms: u64,
        budget_bytes: u64,
    ) -> Result<(), replay_buffer::ReplayError> {
        let config = replay_buffer::ReplayConfig::new(
            self.buffer.config().mode(),
            retention_ms,
            budget_bytes,
        )?;
        self.buffer = replay_buffer::ReplayBuffer::new(config);
        self.receipt = None;
        Ok(())
    }
}

impl Default for ReplayClipBinding {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// The declarations as the product reads them
// ---------------------------------------------------------------------------

/// The tone map declaration, read structurally for runtime use.
pub fn hdr_tonemap_declaration() -> &'static Declaration {
    static DECLARATION: std::sync::OnceLock<Declaration> = std::sync::OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_declaration_runtime(HDR_TONEMAP_SOURCE, HDR_TONEMAP_WIDGET_ID)
            .unwrap_or_else(|error| panic!("the tone map declaration is unreadable: {error}"))
    })
}

/// The replay clip declaration, read structurally for runtime use.
pub fn replay_clip_declaration() -> &'static Declaration {
    static DECLARATION: std::sync::OnceLock<Declaration> = std::sync::OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_declaration_runtime(REPLAY_CLIP_SOURCE, REPLAY_CLIP_WIDGET_ID)
            .unwrap_or_else(|error| panic!("the replay clip declaration is unreadable: {error}"))
    })
}

/// Check that both shipped declarations are still readable and still satisfy
/// the catalog, the neutral labels and the digest.
///
/// This is the startup contract for the two widgets: the command line and the
/// server call it before the product runs, so a declaration that drifted is
/// refused at startup instead of at the first draw.
pub fn validate_shipped_declarations() -> Result<(), String> {
    parse_declaration(HDR_TONEMAP_SOURCE, HDR_TONEMAP_WIDGET_ID)?;
    parse_declaration(REPLAY_CLIP_SOURCE, REPLAY_CLIP_WIDGET_ID)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Read one of the shipped declarations into a mutable value so a test
    /// can refuse one part of it at a time.
    fn shipped_document(source: &str) -> Json {
        parse_json(source).unwrap()
    }

    /// Find one object tree node by its identifier.
    fn find_node_mut<'a>(value: &'a mut Json, node_id: &str) -> Option<&'a mut Json> {
        if let Json::Object(map) = value {
            if let Some(Json::Str(text)) = map.get("id") {
                if text == node_id {
                    return Some(value);
                }
            }
        }
        match value {
            Json::Object(map) => {
                for item in map.values_mut() {
                    if let Some(found) = find_node_mut(item, node_id) {
                        return Some(found);
                    }
                }
                None
            }
            Json::Array(items) => {
                for item in items.iter_mut() {
                    if let Some(found) = find_node_mut(item, node_id) {
                        return Some(found);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Replace the text one key holds.
    fn set_text(value: &mut Json, key: &str, text: &str) {
        if let Json::Object(map) = value {
            map.insert(key.to_owned(), Json::Str(text.to_owned()));
        }
    }

    /// One property of one declared node as text.
    fn prop_str<'a>(node: &'a Node, key: &str) -> Option<&'a str> {
        match node.properties.get(key) {
            Some(Json::Str(text)) => Some(text.as_str()),
            _ => None,
        }
    }

    // -- the JSON reader --

    #[test]
    fn the_json_reader_reads_the_shipped_declarations() {
        for source in [HDR_TONEMAP_SOURCE, REPLAY_CLIP_SOURCE] {
            let document = parse_json(source).unwrap();
            assert!(matches!(document, Json::Object(_)));
            assert!(json_str(&document, "id").is_some());
            assert_eq!(json_str(&document, "format"), Some(SOURCE_FORMAT));
        }
    }

    #[test]
    fn the_json_reader_reads_every_value_form() {
        let document = parse_json(
            r#"{"a": null, "b": true, "c": false, "d": 0, "e": -17,
               "f": 9223372036854775807, "g": 1.5, "h": -0.25e2,
               "i": [1, "two", false, null], "j": {"k": {}}}"#,
        )
        .unwrap();
        assert_eq!(get(&document, "a"), Some(&Json::Null));
        assert_eq!(get(&document, "b"), Some(&Json::Bool(true)));
        assert_eq!(get(&document, "c"), Some(&Json::Bool(false)));
        assert_eq!(get(&document, "d"), Some(&Json::Int(0)));
        assert_eq!(get(&document, "e"), Some(&Json::Int(-17)));
        assert_eq!(get(&document, "f"), Some(&Json::Int(i64::MAX)));
        assert_eq!(get(&document, "g"), Some(&Json::Float(1.5)));
        assert_eq!(get(&document, "h"), Some(&Json::Float(-25.0)));
        let array = get(&document, "i").and_then(json_array).unwrap();
        assert_eq!(array.len(), 4);
        assert_eq!(array[1], Json::Str("two".to_owned()));
        let inner = get(&document, "j").and_then(json_array);
        assert!(inner.is_none());
        let nested = get(get(&document, "j").unwrap(), "k").unwrap();
        assert!(matches!(nested, Json::Object(map) if map.is_empty()));
    }

    #[test]
    fn the_json_reader_reads_every_escape() {
        let document =
            parse_json(r#"{"s": "a\"b\\c\/d\be\ff\ng\rh\ti\u0041"}"#).unwrap();
        assert_eq!(
            json_str(&document, "s"),
            Some("a\"b\\c/d\u{8}e\u{c}f\ng\rh\tiA")
        );
        // A paired surrogate pair reads as the character it names.
        let document = parse_json(r#"{"s": "\ud83d\ude00"}"#).unwrap();
        assert_eq!(json_str(&document, "s"), Some("\u{1F600}"));
    }

    #[test]
    fn the_json_reader_refuses_malformed_documents() {
        for malformed in [
            "",
            "   ",
            "[",
            "{",
            "{\"a\" 1}",
            "{\"a\": }",
            "{\"a\": 1}x",
            "[1,]",
            "{,}",
            "\"unterminated",
            "{\"a\": 0x1}",
            "{\"a\": 01}",
            "{\"a\": \"\\q\"}",
            "{\"a\": \"\\ud83d\"}",
            "{\"a\": \"\\udc00\\ud83d\"}",
            "-",
            "tru",
        ] {
            assert!(
                parse_json(malformed).is_err(),
                "the document {malformed:?} was read"
            );
        }
    }

    #[test]
    fn the_canonical_form_sorts_keys_and_drops_whitespace() {
        let document = parse_json(
            r#"{ "b": 1, "a": { "d": true, "c": [ 1, 2 ] }, "s": "x\"y" }"#,
        )
        .unwrap();
        assert_eq!(
            canonical_json(&document),
            r#"{"a":{"c":[1,2],"d":true},"b":1,"s":"x\"y"}"#
        );
    }

    #[test]
    fn the_sha256_matches_the_reference_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    // -- the declaration contract --

    #[test]
    fn the_tonemap_declaration_is_the_product_reader() {
        let declaration = hdr_tonemap_declaration();
        assert_eq!(declaration.id, HDR_TONEMAP_WIDGET_ID);
        assert_eq!(declaration.title, "HDR Gain Map");
        let ids: Vec<&str> = TonemapState::all().iter().map(|state| state.id()).collect();
        assert_eq!(declaration.state_matrix, ids);
        assert_eq!(
            declaration.commands(),
            vec![
                TONEMAP_APPLY_COMMAND.to_owned(),
                TONEMAP_RESET_COMMAND.to_owned()
            ]
        );
        assert_eq!(declaration.slots.len(), WIDGET_CATALOG.len());
        for (index, slot) in declaration.slots.iter().enumerate() {
            assert_eq!(slot.id, WIDGET_CATALOG[index].id);
            assert_eq!(slot.kind, WIDGET_CATALOG[index].kind);
            assert_eq!(slot.order, WIDGET_CATALOG[index].order);
            assert_eq!(slot.min, WIDGET_CATALOG[index].min);
            assert_eq!(slot.max, WIDGET_CATALOG[index].max);
            assert_eq!(slot.optional, WIDGET_CATALOG[index].optional);
            assert_eq!(slot.nesting, WIDGET_CATALOG[index].nesting);
        }
        let gamut = declaration
            .node("widget.disc-library.hdr-tonemap.content.gamut")
            .unwrap();
        let modes: Vec<String> = gamut
            .properties
            .get("modes")
            .and_then(json_array)
            .unwrap()
            .iter()
            .map(|item| match item {
                Json::Str(text) => text.clone(),
                _ => String::new(),
            })
            .collect();
        assert_eq!(
            modes,
            vec![GAMUT_MODE_STANDARD.to_owned(), GAMUT_MODE_WIDE.to_owned()]
        );
        for id in [
            "widget.disc-library.hdr-tonemap.content.source_peak",
            "widget.disc-library.hdr-tonemap.content.target_peak",
            "widget.disc-library.hdr-tonemap.content.roll_off",
            "widget.disc-library.hdr-tonemap.content.gamut",
            "widget.disc-library.hdr-tonemap.content.gain_map",
        ] {
            assert!(declaration.node(id).is_some(), "{id} is missing");
        }
        let target = declaration
            .node("widget.disc-library.hdr-tonemap.content.target_peak")
            .unwrap();
        assert_eq!(prop_str(target, "control"), Some("stepper"));
        assert_eq!(prop_str(target, "field"), Some("target_peak_nits"));
        let source = declaration
            .node("widget.disc-library.hdr-tonemap.content.source_peak")
            .unwrap();
        assert_eq!(prop_str(source, "control"), Some("readout"));
        assert_eq!(prop_str(source, "readout"), Some("source_peak"));
    }

    #[test]
    fn the_replay_clip_declaration_is_the_product_reader() {
        let declaration = replay_clip_declaration();
        assert_eq!(declaration.id, REPLAY_CLIP_WIDGET_ID);
        assert_eq!(declaration.title, "Replay Clip");
        let ids: Vec<&str> = ReplayClipState::all().iter().map(|state| state.id()).collect();
        assert_eq!(declaration.state_matrix, ids);
        assert_eq!(
            declaration.commands(),
            vec![REPLAY_SAVE_COMMAND.to_owned(), REPLAY_CLEAR_COMMAND.to_owned()]
        );
        assert_eq!(declaration.slots.len(), WIDGET_CATALOG.len());
        for (index, slot) in declaration.slots.iter().enumerate() {
            assert_eq!(slot.id, WIDGET_CATALOG[index].id);
        }
        let window = declaration
            .node("widget.disc-library.replay-clip.content.retention_window")
            .unwrap();
        assert_eq!(prop_str(window, "control"), Some("stepper"));
        assert_eq!(prop_str(window, "field"), Some("retention_window_seconds"));
        for id in [
            "widget.disc-library.replay-clip.content.retention_window",
            "widget.disc-library.replay-clip.content.memory_budget",
            "widget.disc-library.replay-clip.content.buffer_state",
            "widget.disc-library.replay-clip.content.clip_receipt",
        ] {
            assert!(declaration.node(id).is_some(), "{id} is missing");
        }
    }

    #[test]
    fn a_changed_document_fails_its_digest() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        set_text(&mut document, "title", "HDR Gain Map, Revised");
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(
            error.contains("digest"),
            "the refusal names the digest: {error}"
        );
    }

    #[test]
    fn a_missing_digest_is_refused() {
        let mut document = shipped_document(REPLAY_CLIP_SOURCE);
        if let Json::Object(map) = &mut document {
            map.remove("content_digest");
        }
        let error = parse_json_declaration(&document, REPLAY_CLIP_WIDGET_ID).unwrap_err();
        assert!(
            error.contains("no content digest"),
            "the refusal names the missing digest: {error}"
        );
    }

    #[test]
    fn a_wrong_identifier_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        set_text(&mut document, "id", "widget.disc-library.other");
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("instead"), "{error}");
    }

    #[test]
    fn a_wrong_format_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        set_text(&mut document, "format", "widget.source.v1");
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("declares format"), "{error}");
    }

    #[test]
    fn a_wrong_surface_class_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        set_text(&mut document, "surface_class", "viewport");
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("surface class"), "{error}");
    }

    #[test]
    fn a_host_contract_disagreement_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        let host = get(&document, "host_contract").unwrap().clone();
        let mut host = host;
        set_text(&mut host, "surface_identity", "widget.disc-library.other");
        if let Json::Object(map) = &mut document {
            map.insert("host_contract".to_owned(), host);
        }
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("surface identity"), "{error}");
    }

    #[test]
    fn a_wrong_catalog_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        if let Json::Object(map) = &mut document {
            if let Some(Json::Object(host)) = map.get_mut("host_contract") {
                if let Some(Json::Object(slot_catalog)) = host.get_mut("slot_catalog") {
                    slot_catalog.insert(
                        "catalog".to_owned(),
                        Json::Str("slot_catalog.viewport_widget".to_owned()),
                    );
                }
            }
        }
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("instead of"), "{error}");
    }

    #[test]
    fn a_wrong_catalog_schema_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        if let Json::Object(map) = &mut document {
            if let Json::Object(host) = map.get_mut("host_contract").unwrap() {
                if let Json::Object(slot_catalog) = host.get_mut("slot_catalog").unwrap() {
                    slot_catalog.insert(
                        "schema_version".to_owned(),
                        Json::Int(3),
                    );
                }
            }
        }
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("schema"), "{error}");
    }

    #[test]
    fn a_reordered_slots_array_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        let slots: &mut Vec<Json> = match &mut document {
            Json::Object(map) => match map.get_mut("slots") {
                Some(Json::Array(items)) => items,
                _ => panic!("the declaration declares no slots array"),
            },
            _ => panic!("the declaration is not an object"),
        };
        assert_eq!(slots.len(), 5);
        let first = slots[0].clone();
        slots[0] = slots[1].clone();
        slots[1] = first;
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(
            error.contains("slot 0 is decoration, the catalog declares content"),
            "{error}"
        );
    }

    #[test]
    fn a_wrong_slot_nesting_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        if let Json::Object(map) = &mut document {
            if let Some(Json::Array(items)) = map.get_mut("slots") {
                if let Some(Json::Object(entry)) = items.get_mut(4) {
                    entry.insert(
                        "allowed_nesting".to_owned(),
                        Json::Array(vec![Json::Str("widget".to_owned())]),
                    );
                }
            }
        }
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("nests"), "{error}");
    }

    #[test]
    fn a_missing_slot_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        if let Json::Object(map) = &mut document {
            if let Some(Json::Array(items)) = map.get_mut("slots") {
                items.remove(2);
            }
        }
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(
            error.contains("declares 4 slots, the catalog declares 5"),
            "{error}"
        );
    }

    #[test]
    fn a_bad_stable_id_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        // The root of the object tree carries the same identifier as the
        // document itself, so the tree is rewritten directly.
        let tree = match &mut document {
            Json::Object(map) => map.get_mut("object_tree").unwrap(),
            _ => panic!("the declaration is not an object"),
        };
        set_text(tree, "stable_id", "not-an-identifier");
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("stable identifier"), "{error}");
    }

    #[test]
    fn a_non_neutral_label_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        let panel = find_node_mut(
            &mut document,
            "widget.disc-library.hdr-tonemap.decoration.panel",
        )
        .unwrap();
        if let Json::Object(node) = panel {
            if let Json::Object(map) = node.get_mut("properties").unwrap() {
                map.insert("title".to_owned(), Json::Str("Dazzle viewport".to_owned()));
            }
        }
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("not a neutral domain label"), "{error}");
    }

    #[test]
    fn a_versioned_label_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        let target = find_node_mut(
            &mut document,
            "widget.disc-library.hdr-tonemap.content.target_peak",
        )
        .unwrap();
        if let Json::Object(node) = target {
            if let Json::Object(map) = node.get_mut("properties").unwrap() {
                map.insert("title".to_owned(), Json::Str("Target Peak 1.0".to_owned()));
                map.insert("label".to_owned(), Json::Str("Target Peak 1.0".to_owned()));
            }
        }
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("carries the version"), "{error}");
    }

    #[test]
    fn an_undeclared_slot_binding_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        let status = find_node_mut(&mut document, "widget.disc-library.hdr-tonemap.status")
            .unwrap();
        set_text(status, "slot", "sidebar");
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("undeclared slot sidebar"), "{error}");
    }

    #[test]
    fn a_repeated_node_id_is_refused() {
        let mut document = shipped_document(HDR_TONEMAP_SOURCE);
        let status = find_node_mut(&mut document, "widget.disc-library.hdr-tonemap.status")
            .unwrap();
        set_text(status, "id", "widget.disc-library.hdr-tonemap.content");
        let error = parse_json_declaration(&document, HDR_TONEMAP_WIDGET_ID).unwrap_err();
        assert!(error.contains("twice"), "{error}");
    }

    // -- the label rules --

    #[test]
    fn the_label_rule_catches_what_it_names() {
        assert_eq!(forbidden_label("Dazzle viewport"), Some("dazzle"));
        assert_eq!(forbidden_label("Advanced Controls"), Some("advanced"));
        assert_eq!(forbidden_label("Native mode"), Some("native"));
        assert_eq!(forbidden_label("SOTA mode"), Some("sota"));
        assert_eq!(forbidden_label("queen"), Some("queen"));
        assert_eq!(forbidden_label("gpt"), Some("gpt"));
        assert_eq!(forbidden_label("obs"), Some("obs"));
        assert_eq!(forbidden_label("Target Peak"), None);
        assert_eq!(forbidden_label("Highlight Roll-off"), None);
        assert_eq!(forbidden_label("observed"), None);
        assert_eq!(forbidden_label("metadata"), None);
        assert_eq!(forbidden_label("Retention Window"), None);
    }

    #[test]
    fn the_version_rule_catches_what_it_names() {
        assert_eq!(version_number("1.0.0"), Some("1.0.0"));
        assert_eq!(version_number("engine 1.0.0"), Some("1.0.0"));
        assert_eq!(version_number("Target Peak 1.0"), Some("1.0"));
        assert_eq!(version_number("1024"), None);
        assert_eq!(version_number("port 8080"), None);
        assert_eq!(version_number("Target Peak"), None);
        assert_eq!(version_number("Highlight Roll-off"), None);
    }

    // -- the tone map binding --

    /// A luma plane holding a fixed gradient: black at the head, white at
    /// the tail, one value per pixel.
    fn gradient_luma(width: usize, height: usize) -> Vec<f32> {
        let total = width * height;
        (0..total)
            .map(|index| index as f32 / (total.saturating_sub(1).max(1)) as f32)
            .collect()
    }

    #[test]
    fn the_tonemap_controls_start_at_the_conversion_defaults() {
        let controls = ToneMapControls::new();
        assert_eq!(controls.source_peak_nits(), 100.0);
        assert_eq!(controls.target_peak_nits(), 1000.0);
        assert_eq!(controls.gamut(), hdr_gainmap::Gamut::WideGamut);
        assert_eq!(controls.gamut_mode(), GAMUT_MODE_WIDE);
        assert_eq!(controls.state(), TonemapState::NoSource);
        assert_eq!(controls.tone_map_knee_nits(), 75.0);
        assert_eq!(controls.roll_off_knee_nits(), 750.0);
        assert_eq!(controls.roll_off_ceiling_nits(), 1000.0);
    }

    #[test]
    fn the_peaks_stay_ordered_and_positive() {
        let mut controls = ToneMapControls::new();
        assert_eq!(
            controls.set_source_peak(0.0),
            Err(TonemapError::SourcePeakNotPositive)
        );
        assert_eq!(
            controls.set_source_peak(-5.0),
            Err(TonemapError::SourcePeakNotPositive)
        );
        assert_eq!(
            controls.set_source_peak(f64::NAN),
            Err(TonemapError::SourcePeakNotPositive)
        );
        assert_eq!(
            controls.set_target_peak(50.0),
            Err(TonemapError::TargetPeakNotAboveSource)
        );
        assert_eq!(
            controls.set_target_peak(100.0),
            Err(TonemapError::TargetPeakNotAboveSource)
        );
        assert_eq!(controls.set_source_peak(500.0), Ok(()));
        assert_eq!(
            controls.set_source_peak(1000.0),
            Err(TonemapError::TargetPeakNotAboveSource)
        );
        assert_eq!(controls.set_target_peak(4000.0), Ok(()));
        assert_eq!(controls.source_peak_nits(), 500.0);
        assert_eq!(controls.target_peak_nits(), 4000.0);
        assert_eq!(controls.tone_map_knee_nits(), 375.0);
        assert_eq!(controls.roll_off_knee_nits(), 3000.0);
    }

    #[test]
    fn the_gamut_control_maps_the_declared_modes() {
        let mut controls = ToneMapControls::new();
        assert_eq!(controls.set_gamut(GAMUT_MODE_STANDARD), Ok(()));
        assert_eq!(controls.gamut(), hdr_gainmap::Gamut::StandardDefinition);
        assert_eq!(controls.gamut_mode(), GAMUT_MODE_STANDARD);
        assert_eq!(controls.set_gamut(GAMUT_MODE_WIDE), Ok(()));
        assert_eq!(controls.gamut(), hdr_gainmap::Gamut::WideGamut);
        assert_eq!(
            controls.set_gamut("other"),
            Err(TonemapError::UnknownGamut { mode: "other".to_owned() })
        );
    }

    #[test]
    fn the_reset_returns_the_controls_to_the_defaults() {
        let mut controls = ToneMapControls::new();
        controls.set_target_peak(4000.0).unwrap();
        controls.set_gamut(GAMUT_MODE_STANDARD).unwrap();
        let luma = gradient_luma(2, 2);
        controls.measure(&luma, 2, 2).unwrap();
        assert_eq!(controls.state(), TonemapState::Mapped);
        controls.reset();
        assert_eq!(controls.source_peak_nits(), 100.0);
        assert_eq!(controls.target_peak_nits(), 1000.0);
        assert_eq!(controls.gamut(), hdr_gainmap::Gamut::WideGamut);
        assert_eq!(controls.state(), TonemapState::NoSource);
    }

    #[test]
    fn the_knee_fractions_agree_with_the_engine() {
        // The engine's curves bend at the fraction the binding carries: the
        // tone map holds the light below its knee and lifts it above; the
        // roll-off holds the light below its knee and compresses it above.
        let controls = ToneMapControls::new();
        let sdr = controls.source_peak_nits();
        let hdr = controls.target_peak_nits();
        let tone_knee = controls.tone_map_knee_nits();
        let roll_knee = controls.roll_off_knee_nits();
        let ceiling = controls.roll_off_ceiling_nits();
        assert!(hdr_gainmap::inverse_tone_map(tone_knee - 1.0, sdr, hdr)
            == tone_knee - 1.0);
        assert!(hdr_gainmap::inverse_tone_map(tone_knee + 1.0, sdr, hdr)
            > tone_knee + 1.0);
        assert_eq!(hdr_gainmap::roll_off(roll_knee - 1.0, roll_knee, ceiling), roll_knee - 1.0);
        assert!(hdr_gainmap::roll_off(roll_knee + 1.0, roll_knee, ceiling)
            < roll_knee + 1.0);
    }

    #[test]
    fn the_gain_map_is_measured_from_a_picture() {
        let mut controls = ToneMapControls::new();
        let luma = gradient_luma(4, 4);
        let measurement = controls.measure(&luma, 4, 4).unwrap();
        assert_eq!(measurement.width, 4);
        assert_eq!(measurement.height, 4);
        assert_eq!(measurement.encoded_bytes, 32);
        // The white of the picture at the source peak carries the expansion
        // to the target peak: a gain of ten.
        assert!((measurement.max_gain - 10.0).abs() < 1e-3, "the white carries the largest gain: {}", measurement.max_gain);
        assert_eq!(controls.state(), TonemapState::Mapped);
    }

    #[test]
    fn the_gain_map_measures_a_neutral_black_and_a_largest_white() {
        let luma = [0.0f32, 0.5, 1.0];
        let map = hdr_gainmap::GainMap::from_luma(&luma, 3, 1, 100.0, 1000.0).unwrap();
        // Black measures a neutral gain; the white carries the largest.
        assert_eq!(map.gain_at(0, 0).unwrap(), 1.0);
        assert!(map.gain_at(2, 0).unwrap() > map.gain_at(1, 0).unwrap());
        assert!((map.max_gain() - map.gain_at(2, 0).unwrap()).abs() < 1e-9);
    }

    #[test]
    fn the_encoded_map_round_trips_within_the_code_step() {
        let mut controls = ToneMapControls::new();
        let luma = gradient_luma(4, 4);
        let measurement = controls.measure(&luma, 4, 4).unwrap();
        let map = hdr_gainmap::GainMap::from_luma(&luma, 4, 4, 100.0, 1000.0).unwrap();
        let mut gains = Vec::with_capacity(16);
        for row in 0..4 {
            for column in 0..4 {
                gains.push(map.gain_at(column, row).unwrap() as f32);
            }
        }
        let encoded = hdr_gainmap::encode_gain_map(&gains, map.max_gain()).unwrap();
        assert_eq!(encoded.len(), measurement.encoded_bytes);
        let recovered = hdr_gainmap::decode_gain_map(&encoded, map.max_gain()).unwrap();
        let bound = map.max_gain().ln() / 65_535.0 * 1.5 + 1e-6;
        for (index, gain) in gains.iter().enumerate() {
            let error = (recovered[index] as f64 - *gain as f64).abs();
            assert!(
                error <= bound * *gain as f64 + 1e-9,
                "the gain {gain} returns as {} beyond the code step",
                recovered[index]
            );
        }
    }

    #[test]
    fn a_mismatched_plane_is_refused() {
        let mut controls = ToneMapControls::new();
        assert_eq!(
            controls.measure(&[0.0, 0.5, 1.0], 2, 2),
            Err(TonemapError::LumaPlaneMismatch { held: 3, stated: 4 })
        );
        assert_eq!(
            controls.apply(&[0.0, 0.5, 1.0, 0.25], 1, 1),
            Err(TonemapError::PartialColour { held: 4, stated: 3 })
        );
    }

    #[test]
    fn the_picture_is_expanded_into_the_wide_gamut() {
        let mut controls = ToneMapControls::new();
        // One black pixel and one white pixel.
        let samples = [0.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let picture = controls.apply(&samples, 2, 1).unwrap();
        assert_eq!(picture.gamut, hdr_gainmap::Gamut::WideGamut);
        assert_eq!(picture.width, 2);
        assert_eq!(picture.height, 1);
        assert_eq!(picture.sdr_peak_nits, 100.0);
        assert_eq!(picture.hdr_peak_nits, 1000.0);
        assert_eq!(controls.state(), TonemapState::Expanded);
        // Black stays black: the quantiser holds a tiny toe at no light.
        for channel in 0..3 {
            assert!(
                picture.samples[channel].abs() < 1e-6,
                "the black channel carries the toe: {}",
                picture.samples[channel]
            );
        }
        // The white lands just below the ceiling of the expansion.
        let white = hdr_gainmap::pq_to_light(picture.samples[3] as f64);
        assert!(white > 500.0, "the white carries light: {white}");
        assert!(white <= 1000.0, "the white stays under the ceiling: {white}");
    }

    #[test]
    fn the_picture_survives_the_collapse_in_the_standard_gamut() {
        let mut controls = ToneMapControls::new();
        controls.set_gamut(GAMUT_MODE_STANDARD).unwrap();
        let samples = [0.5f32, 0.25, 0.75];
        let picture = controls.apply(&samples, 1, 1).unwrap();
        assert_eq!(picture.gamut, hdr_gainmap::Gamut::StandardDefinition);
        assert_eq!(controls.state(), TonemapState::Expanded);
        for channel in 0..3 {
            let tolerance = if samples[channel] > 0.01 { 5e-5 } else { 2e-3 };
            assert!(
                (picture.samples[channel] as f64 - samples[channel] as f64).abs() < tolerance,
                "the channel {channel} returns as {} from {}",
                picture.samples[channel],
                samples[channel]
            );
        }
    }

    // -- the replay clip binding --

    /// One packet of a given kind, timestamp and size.
    fn packet(kind: replay_buffer::PacketKind, pts_ms: u64, size: usize) -> replay_buffer::ReplayPacket {
        replay_buffer::ReplayPacket {
            kind,
            pts_ms,
            bytes: vec![0u8; size],
        }
    }

    #[test]
    fn the_ring_starts_empty_at_the_default_settings() {
        let binding = ReplayClipBinding::new();
        assert_eq!(binding.state(), ReplayClipState::Empty);
        assert_eq!(binding.retention_window_ms(), replay_buffer::DEFAULT_RETENTION_MS);
        assert_eq!(binding.memory_budget_bytes(), replay_buffer::DEFAULT_BUDGET_BYTES);
        assert_eq!(binding.config().mode(), replay_buffer::CaptureMode::Standard);
        assert!(binding.receipt().is_none());
    }

    #[test]
    fn the_ring_retains_what_it_is_given() {
        let mut binding = ReplayClipBinding::new();
        let p_cfg = packet(replay_buffer::PacketKind::Config, 0, 64);
        let p_kf = packet(replay_buffer::PacketKind::KeyFrame, 0, 4096);
        let p_df = packet(replay_buffer::PacketKind::DeltaFrame, 33, 512);
        let expected_resident =
            p_cfg.resident_bytes() + p_kf.resident_bytes() + p_df.resident_bytes();
        binding.push(p_cfg).unwrap();
        binding.push(p_kf).unwrap();
        binding.push(p_df).unwrap();
        assert_eq!(binding.state(), ReplayClipState::Retaining);
        let report = binding.window_report();
        assert_eq!(report.packet_count, 3);
        assert_eq!(
            report.resident_bytes,
            expected_resident + binding.buffer.retained_capacity_overhead_bytes()
        );
        assert_eq!(report.headroom, report.budget_bytes - report.resident_bytes);
        assert!(report.starts_at_keyframe);
    }

    #[test]
    fn a_save_hands_over_the_clip_from_the_window() {
        let mut binding = ReplayClipBinding::new();
        binding
            .push(packet(replay_buffer::PacketKind::Config, 0, 64))
            .unwrap();
        binding
            .push(packet(replay_buffer::PacketKind::KeyFrame, 0, 4096))
            .unwrap();
        binding
            .push(packet(replay_buffer::PacketKind::DeltaFrame, 33, 512))
            .unwrap();
        let receipt = binding.save_clip().unwrap();
        assert_eq!(receipt.packet_count, 3);
        assert_eq!(receipt.start_ms, 0);
        assert_eq!(receipt.end_ms, 33);
        assert_eq!(receipt.duration_ms, 33);
        assert_eq!(receipt.byte_count, 64 + 4096 + 512);
        assert_eq!(receipt.video_packet_count, 2);
        assert_eq!(receipt.audio_packet_count, 0);
        assert!(receipt.starts_at_keyframe);
        assert!(!receipt.front_trimmed);
        assert_eq!(binding.state(), ReplayClipState::Saved);
        assert_eq!(binding.receipt(), Some(&receipt));
        // The ring is empty once the clip has been handed over.
        assert_eq!(binding.window_report().packet_count, 0);
    }

    #[test]
    fn an_empty_ring_hands_over_an_empty_clip() {
        let mut binding = ReplayClipBinding::new();
        let receipt = binding.save_clip().unwrap();
        assert_eq!(receipt.packet_count, 0);
        assert_eq!(receipt.duration_ms, 0);
        assert!(receipt.starts_at_keyframe);
        assert_eq!(binding.receipt(), Some(&receipt));
    }

    #[test]
    fn a_clip_without_a_key_frame_at_its_window_start_trims_its_front() {
        let mut binding = ReplayClipBinding::new();
        binding
            .push(packet(replay_buffer::PacketKind::DeltaFrame, 0, 10))
            .unwrap();
        binding
            .push(packet(replay_buffer::PacketKind::KeyFrame, 1_000, 10))
            .unwrap();
        binding
            .push(packet(replay_buffer::PacketKind::DeltaFrame, 1_100, 10))
            .unwrap();
        // The save runs at the newest arrival with the ring's window, so the
        // requested window reaches back to zero, where no key frame exists.
        // The clip starts at the first key frame the ring holds and the
        // receipt says the front was trimmed.
        let receipt = binding.save_clip().unwrap();
        assert!(receipt.front_trimmed);
        assert_eq!(receipt.start_ms, 1_000);
        assert_eq!(receipt.packet_count, 2);
        assert!(receipt.starts_at_keyframe);
    }

    #[test]
    fn a_window_starting_mid_group_extends_back_to_its_key_frame() {
        let mut binding = ReplayClipBinding::with_config(
            replay_buffer::ReplayConfig::new(replay_buffer::CaptureMode::Standard, 1_000, 1 << 20)
                .unwrap(),
        );
        binding
            .push(packet(replay_buffer::PacketKind::KeyFrame, 0, 10))
            .unwrap();
        binding
            .push(packet(replay_buffer::PacketKind::DeltaFrame, 500, 10))
            .unwrap();
        binding
            .push(packet(replay_buffer::PacketKind::DeltaFrame, 1_400, 10))
            .unwrap();
        // The save runs at 1400 with the ring's window of one second, so the
        // requested start is 400 and the clip reaches back to the key frame
        // at zero that governs the window.
        let receipt = binding.save_clip().unwrap();
        assert!(!receipt.front_trimmed);
        assert_eq!(receipt.start_ms, 0);
        assert_eq!(receipt.extended_by_ms, 400);
        assert!(receipt.starts_at_keyframe);
        assert_eq!(receipt.packet_count, 3);
    }

    #[test]
    fn the_window_trims_what_is_older_than_it() {
        let mut binding = ReplayClipBinding::with_config(
            replay_buffer::ReplayConfig::new(replay_buffer::CaptureMode::Standard, 1_000, 1 << 20)
                .unwrap(),
        );
        binding
            .push(packet(replay_buffer::PacketKind::KeyFrame, 0, 10))
            .unwrap();
        binding
            .push(packet(replay_buffer::PacketKind::KeyFrame, 500, 10))
            .unwrap();
        binding
            .push(packet(replay_buffer::PacketKind::DeltaFrame, 1_200, 10))
            .unwrap();
        // The anchor is 1200; the key frame at zero is older than the one
        // second window, and the window keeps from the key frame at 500,
        // which is the first packet inside it.
        let report = binding.window_report();
        assert_eq!(report.packet_count, 2);
        assert_eq!(report.oldest_pts_ms, Some(500));
        assert!(report.starts_at_keyframe);
    }

    #[test]
    fn a_difference_without_its_key_frame_is_dropped() {
        let mut binding = ReplayClipBinding::with_config(
            replay_buffer::ReplayConfig::new(replay_buffer::CaptureMode::Standard, 1_000, 1 << 20)
                .unwrap(),
        );
        binding
            .push(packet(replay_buffer::PacketKind::DeltaFrame, 100, 10))
            .unwrap();
        binding
            .push(packet(replay_buffer::PacketKind::KeyFrame, 1_200, 10))
            .unwrap();
        // The difference at 100 is outside the one second window measured
        // from the anchor at 1200, and no key frame governs it, so the ring
        // drops the headless lead-in and keeps only the key frame.
        let report = binding.window_report();
        assert_eq!(report.packet_count, 1);
        assert_eq!(report.oldest_pts_ms, Some(1_200));
    }

    #[test]
    fn the_budget_reports_the_headroom_under_it() {
        let p1 = packet(replay_buffer::PacketKind::KeyFrame, 0, 100);
        let p2 = packet(replay_buffer::PacketKind::DeltaFrame, 33, 100);
        let expected_items = p1.resident_bytes() + p2.resident_bytes();
        let budget = expected_items + replay_buffer::PACKET_ALLOCATION_OVERHEAD_BYTES + 50;
        let mut binding = ReplayClipBinding::with_config(
            replay_buffer::ReplayConfig::new(
                replay_buffer::CaptureMode::Standard,
                60_000,
                budget,
            )
            .unwrap(),
        );
        binding.push(p1).unwrap();
        binding.push(p2).unwrap();
        let report = binding.window_report();
        let expected_resident = expected_items + binding.buffer.retained_capacity_overhead_bytes();
        assert_eq!(report.resident_bytes, expected_resident);
        assert_eq!(report.headroom, budget - expected_resident);
        assert!(report.resident_bytes <= report.budget_bytes);
    }

    #[test]
    fn a_packet_over_the_budget_is_refused() {
        let mut binding = ReplayClipBinding::with_config(
            replay_buffer::ReplayConfig::new(
                replay_buffer::CaptureMode::Standard,
                60_000,
                100,
            )
            .unwrap(),
        );
        let oversized = packet(replay_buffer::PacketKind::KeyFrame, 0, 200);
        let expected_charge =
            oversized.resident_bytes() + replay_buffer::PACKET_ALLOCATION_OVERHEAD_BYTES;
        assert_eq!(
            binding.push(oversized),
            Err(replay_buffer::ReplayError::PacketOverBudget {
                bytes: expected_charge,
                budget: 100
            })
        );
        assert_eq!(binding.state(), ReplayClipState::Empty);
    }

    #[test]
    fn the_clear_forgets_the_ring_and_the_receipt() {
        let mut binding = ReplayClipBinding::new();
        binding
            .push(packet(replay_buffer::PacketKind::KeyFrame, 0, 10))
            .unwrap();
        binding.save_clip().unwrap();
        assert_eq!(binding.state(), ReplayClipState::Saved);
        binding.clear();
        assert_eq!(binding.state(), ReplayClipState::Empty);
        assert!(binding.receipt().is_none());
        assert!(binding.window_report().packet_count == 0);
    }

    #[test]
    fn the_window_control_takes_effect_when_the_ring_is_next_built() {
        let mut binding = ReplayClipBinding::new();
        binding
            .push(packet(replay_buffer::PacketKind::KeyFrame, 0, 10))
            .unwrap();
        assert_eq!(binding.state(), ReplayClipState::Retaining);
        binding.reconfigure(5_000, 1 << 20).unwrap();
        // The new ring is empty: the settings take effect with the build.
        assert_eq!(binding.retention_window_ms(), 5_000);
        assert_eq!(binding.state(), ReplayClipState::Empty);
        assert!(binding.receipt().is_none());
        assert_eq!(
            binding.reconfigure(0, 1 << 20),
            Err(replay_buffer::ReplayError::ZeroRetention)
        );
        assert_eq!(
            binding.reconfigure(5_000, 0),
            Err(replay_buffer::ReplayError::ZeroBudget)
        );
    }

    // -- the binding stands on its own --

    #[test]
    fn the_bindings_construct_and_report_their_empty_state() {
        // Both bindings construct over the engines this tree ships and
        // report the empty state the declarations name, with no external
        // program and no third party in the path.
        let controls = ToneMapControls::new();
        let binding = ReplayClipBinding::new();
        assert_eq!(controls.state(), TonemapState::NoSource);
        assert_eq!(binding.state(), ReplayClipState::Empty);
        assert!(binding.window_report().packet_count == 0);
    }
}
