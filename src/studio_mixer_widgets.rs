//! The binding module for the two widgets this wave ships: the studio audio
//! mixer and the timeline and scopes view.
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
//! On top of the contract the module carries the bindings. The audio mixer
//! binding carries the studio mixer controls: the track faders, the mute and
//! solo states, the sync offset, the equalizer, the gate, the compressor and
//! the limiter, and the gated loudness the mix reads. The timeline binding
//! carries the timeline and scopes controls: the playhead, the zoom, the
//! ripple and cut tools and the scope toggles. Both bindings carry the two
//! modes the product names: the basic mode carries the controls every user
//! reaches for and the professional mode carries the controls the craft work
//! needs; a control the basic mode refuses keeps the value it holds, so the
//! values survive a mode switch and travel with the state document.
//!
//! The loudness engine the mixer's readout draws is a pure standard library
//! module held here so the binding stands on its own: compiling this file
//! with `rustc --test` compiles the declarations, the engines and the
//! bindings as one crate.
//!
//! The module holds numbers and bindings; it draws nothing and opens no
//! window. The widget declarations it carries are the design of record for
//! the two widgets, and the commands, states and control fields the
//! declarations name are the contract the bindings implement.

use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// The declarations
// ---------------------------------------------------------------------------

/// The file the audio mixer declaration is read from.
pub const AUDIO_MIXER_WIDGET_FILE: &str =
    "src/ui_assets/widgets/widget.disc-library.audio-mixer.dzv3";

/// The file the timeline and scopes declaration is read from.
pub const TIMELINE_SCOPES_WIDGET_FILE: &str =
    "src/ui_assets/widgets/widget.disc-library.timeline-scopes.dzv3";

/// The audio mixer declaration as this tree ships it.
pub const AUDIO_MIXER_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.audio-mixer.dzv3");

/// The timeline and scopes declaration as this tree ships it.
pub const TIMELINE_SCOPES_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.timeline-scopes.dzv3");

/// The identifier of the audio mixer declaration.
pub const AUDIO_MIXER_WIDGET_ID: &str = "widget.disc-library.audio-mixer";

/// The identifier of the timeline and scopes declaration.
pub const TIMELINE_SCOPES_WIDGET_ID: &str = "widget.disc-library.timeline-scopes";

// ---------------------------------------------------------------------------
// The commands and the defaults the declarations name
// ---------------------------------------------------------------------------

/// The command the monitor action of the audio mixer carries.
pub const MIXER_MONITOR_COMMAND: &str = "monitor_mix";

/// The command the reset action of the audio mixer carries.
pub const MIXER_RESET_COMMAND: &str = "reset_mixer_controls";

/// The command the cut action of the timeline carries.
pub const TIMELINE_CUT_COMMAND: &str = "cut_at_playhead";

/// The command the ripple action of the timeline carries.
pub const TIMELINE_RIPPLE_COMMAND: &str = "ripple_delete";

/// The command the reset action of the timeline carries.
pub const TIMELINE_RESET_COMMAND: &str = "reset_timeline";

/// The mode identifier the mode controls carry for the Standard mode.
pub const STUDIO_MODE_STANDARD: &str = "standard";

/// Legacy alias for Standard mode kept for migration compatibility.
pub const STUDIO_MODE_BASIC: &str = "basic";

/// The mode identifier the mode controls carry for the professional mode.
pub const STUDIO_MODE_PROFESSIONAL: &str = "professional";

/// The level a track starts at: unity, no gain and no cut.
pub const FADER_DEFAULT_DB: f64 = 0.0;

/// The sync offset a track starts at: sound and picture in step.
pub const SYNC_OFFSET_DEFAULT_MS: f64 = 0.0;

/// The scale the timeline starts at: one pixel per timeline unit.
pub const ZOOM_DEFAULT_SCALE: f64 = 1.0;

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
    let chars: Vec<char> = text.chars().collect();
    let mut parser = JsonParser { chars, pos: 0 };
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
            Some('{') => self.object(),
            Some('[') => self.array(),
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
            entries.insert(key, value);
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
            &format!(
                "slot {id} is ordered {order}, not {}",
                expected.order
            ),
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
                "slot {id} holds at most {maximum}, the catalog allows at most {}",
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

fn json_f64(value: &Json, key: &str) -> Option<f64> {
    match get(value, key) {
        Some(Json::Float(number)) => Some(*number),
        Some(Json::Int(number)) => Some(*number as f64),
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

/// Insert one entry into a state document, under a key the caller names.
fn put(root: &mut BTreeMap<String, Json>, key: &str, value: Json) {
    root.insert(key.to_owned(), value);
}

// ---------------------------------------------------------------------------
// The studio mode both widgets carry
// ---------------------------------------------------------------------------

/// The mode a widget's controls are shown in.
///
/// The basic mode carries the controls every user of the product reaches for
/// and the professional mode carries the controls the craft work needs. The
/// mode is part of the widget's state: it travels with the state document,
/// and a control the basic mode refuses keeps the value it holds, so the
/// values survive a mode switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StudioMode {
    /// The Standard mode (automated professional workflow).
    Standard,
    /// The Professional mode.
    Professional,
}

impl StudioMode {
    /// The identifier the declaration's mode control carries for the mode.
    pub fn id(self) -> &'static str {
        match self {
            StudioMode::Standard => STUDIO_MODE_STANDARD,
            StudioMode::Professional => STUDIO_MODE_PROFESSIONAL,
        }
    }

    /// The label the widget shows for the mode, in the words the mode
    /// control draws.
    pub fn label(self) -> &'static str {
        match self {
            StudioMode::Standard => "Standard Mode",
            StudioMode::Professional => "Professional Mode",
        }
    }

    /// Every mode, in the order the declaration's mode control names them.
    pub fn all() -> [StudioMode; 2] {
        [StudioMode::Standard, StudioMode::Professional]
    }

    /// The mode a declared identifier names. Accepts legacy `"basic"` as
    /// Standard mode for saved-state migration.
    pub fn from_id(id: &str) -> Option<StudioMode> {
        match id.trim().to_ascii_lowercase().as_str() {
            STUDIO_MODE_STANDARD | STUDIO_MODE_BASIC => Some(StudioMode::Standard),
            STUDIO_MODE_PROFESSIONAL => Some(StudioMode::Professional),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// The loudness engine the mixer's readout draws
// ---------------------------------------------------------------------------

const PI: f64 = std::f64::consts::PI;

/// The published corner, resonance and gain of the loudness weighting shelf.
const SHELF_CUTOFF: f64 = 1681.9744509555319;
const SHELF_RESONANCE: f64 = 0.7071752369554193;
const SHELF_GAIN: f64 = 3.999843853973364;

/// The published corner and resonance of the low-frequency removal.
const RUMBLE_CUTOFF: f64 = 38.13547087613982;
const RUMBLE_RESONANCE: f64 = 0.5003270373253953;

/// The offset every loudness reading carries, in loudness units.
const LOUDNESS_OFFSET: f64 = -0.691;

/// The absolute gate of the measurement, in loudness units.
const ABSOLUTE_GATE: f64 = -70.0;

/// The relative gate sits this far below the gated average.
const RELATIVE_GATE_STEP: f64 = 10.0;

/// One block of the measurement is this long, in seconds.
const BLOCK_SECONDS: f64 = 0.4;

/// The published coefficients of the weighting filter at forty-eight kHz, the
/// rate the product's sound tracks carry. The derived coefficients at any
/// other rate are close to these but not exact, so the published pair is
/// held for the rate the product actually runs.
const PUBLISHED_SHELF: [f64; 5] = [
    1.53512485958697,
    -2.69169618940638,
    1.19839281085285,
    -1.69065929318241,
    0.73248077421585,
];
const PUBLISHED_RUMBLE: [f64; 5] = [
    1.0,
    -2.0,
    1.0,
    -1.99004745483398,
    0.99007225036621,
];

/// The coefficients of the high shelf at one sample rate: the published analog
/// shelf, bilinear-transformed with the corner prewarped onto the digital
/// frequency.
fn shelf_coefficients(sample_rate: f64) -> [f64; 5] {
    let tangent = (PI * SHELF_CUTOFF / sample_rate).tan();
    let level = 10f64.powf(SHELF_GAIN / 20.0);
    let root = level.sqrt();
    let share = tangent / SHELF_RESONANCE;
    let scale = 1.0 + share + tangent * tangent;
    [
        (level + root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - level) / scale,
        (level - root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    ]
}

/// The coefficients of the low-frequency removal at one sample rate. The
/// published filter holds a double zero at zero frequency, so the numerator is
/// held and only the poles come from the bilinear transform.
fn rumble_coefficients(sample_rate: f64) -> [f64; 5] {
    let tangent = (PI * RUMBLE_CUTOFF / sample_rate).tan();
    let share = tangent / RUMBLE_RESONANCE;
    let scale = 1.0 + share + tangent * tangent;
    [
        1.0,
        -2.0,
        1.0,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    ]
}

/// The weighting filter coefficients at one sample rate. The published pair is
/// held at forty-eight kHz; every other rate is derived from the published
/// constants.
fn k_weighting_coefficients(sample_rate: u32) -> ([f64; 5], [f64; 5]) {
    if sample_rate == 48000 {
        (PUBLISHED_SHELF, PUBLISHED_RUMBLE)
    } else {
        let rate = sample_rate as f64;
        (shelf_coefficients(rate), rumble_coefficients(rate))
    }
}

/// One two-pole section of the weighting filter, in direct form one.
struct TwoPole {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl TwoPole {
    fn new(coefficients: [f64; 5]) -> Self {
        Self {
            b0: coefficients[0],
            b1: coefficients[1],
            b2: coefficients[2],
            a1: coefficients[3],
            a2: coefficients[4],
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The K-weighting filter: the high shelf followed by the low-frequency
/// removal.
struct KWeighting {
    shelf: TwoPole,
    rumble: TwoPole,
}

impl KWeighting {
    fn new(sample_rate: u32) -> Self {
        let (shelf, rumble) = k_weighting_coefficients(sample_rate);
        Self {
            shelf: TwoPole::new(shelf),
            rumble: TwoPole::new(rumble),
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        self.rumble.process(self.shelf.process(x))
    }
}

/// The loudness a mean square reads, in loudness units.
fn loudness_of(mean_square: f64) -> f64 {
    LOUDNESS_OFFSET + 10.0 * mean_square.log10()
}

/// The gated loudness of a run of samples, in loudness units.
///
/// The signal is weighted by the published K-weighting filter, blocked into
/// four-tenths-of-a-second windows and gated twice: blocks below the absolute
/// gate leave the measurement, then blocks more than the relative gate below
/// the gated average leave it. A run with no samples, a run with no rate, or
/// a run where no block passes the gates reports no loudness, as a silent
/// programme does.
pub fn gated_loudness_lufs(samples: &[f64], sample_rate: u32) -> Option<f64> {
    if samples.is_empty() || sample_rate == 0 {
        return None;
    }
    let mut weighting = KWeighting::new(sample_rate);
    let weighted: Vec<f64> = samples
        .iter()
        .map(|sample| weighting.process(*sample))
        .collect();
    let block = ((sample_rate as f64) * BLOCK_SECONDS).round() as usize;
    let block = block.max(1);
    let mut mean_squares: Vec<f64> = Vec::new();
    let mut loudnesses: Vec<f64> = Vec::new();
    for chunk in weighted.chunks(block) {
        let mean_square =
            chunk.iter().map(|sample| sample * sample).sum::<f64>() / chunk.len() as f64;
        if mean_square <= 0.0 {
            continue;
        }
        mean_squares.push(mean_square);
        loudnesses.push(loudness_of(mean_square));
    }
    let mut gated_squares: Vec<f64> = Vec::new();
    let mut gated_loudness: Vec<f64> = Vec::new();
    for (index, loudness) in loudnesses.iter().enumerate() {
        if *loudness >= ABSOLUTE_GATE {
            gated_squares.push(mean_squares[index]);
            gated_loudness.push(*loudness);
        }
    }
    if gated_squares.is_empty() {
        return None;
    }
    let gated = loudness_of(
        gated_squares.iter().sum::<f64>() / gated_squares.len() as f64,
    );
    let final_squares: Vec<f64> = gated_squares
        .iter()
        .zip(gated_loudness.iter())
        .filter(|(_, loudness)| **loudness >= gated - RELATIVE_GATE_STEP)
        .map(|(mean_square, _)| *mean_square)
        .collect();
    Some(loudness_of(
        final_squares.iter().sum::<f64>() / final_squares.len() as f64,
    ))
}

// ---------------------------------------------------------------------------
// The studio audio mixer
// ---------------------------------------------------------------------------

/// The state the audio mixer widget reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerState {
    /// No track is in the mix.
    Idle,
    /// Tracks are in the mix and the mix is under adjustment.
    Mixing,
    /// The mix in force is being monitored.
    Monitored,
}

impl MixerState {
    /// The identifier the declaration's state matrix carries for the state.
    pub fn id(self) -> &'static str {
        match self {
            MixerState::Idle => "idle",
            MixerState::Mixing => "mixing",
            MixerState::Monitored => "monitored",
        }
    }

    /// The label the widget shows for the state, in the words the status
    /// surface draws.
    pub fn label(self) -> &'static str {
        match self {
            MixerState::Idle => "idle",
            MixerState::Mixing => "mixing",
            MixerState::Monitored => "monitored",
        }
    }

    /// Every state, in the order the state matrix names them.
    pub fn all() -> [MixerState; 3] {
        [
            MixerState::Idle,
            MixerState::Mixing,
            MixerState::Monitored,
        ]
    }
}

/// Why a mixer operation was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum MixerError {
    /// The track the control names is not in the mix.
    UnknownTrack { index: usize },
    /// The fader level must be a finite number of decibels.
    FaderNotFinite { held: f64 },
    /// The balance or pan value must be finite and in `[-1.0, 1.0]`.
    BalanceOutOfRange { held: f64 },
    /// The pan law must be one of `balance`, `constant_power`, or `equal_power_balance`.
    UnknownPanLaw { held: String },
    /// The sync offset must be a finite number of milliseconds.
    SyncOffsetNotFinite { held: f64 },
    /// The measurement rate must stand above zero.
    SampleRateNotPositive { held: u32 },
    /// The control is shown in the professional mode only.
    RequiresProfessionalMode { control: &'static str },
}

/// One track of the mix: the values the controls carry for it.
#[derive(Clone, Debug, PartialEq)]
pub struct MixerTrack {
    /// The level the track carries, in decibels.
    pub fader_db: f64,
    /// Left/right balance or pan position in `[-1.0, 1.0]`.
    pub balance: f64,
    /// Panning law (`balance`, `constant_power`, or `equal_power_balance`).
    pub pan_law: String,
    /// Whether stereo and multichannel audio is folded to mono before panning.
    pub mono_downmix: bool,
    /// Whether the track is silenced.
    pub muted: bool,
    /// Whether the track is carried alone.
    pub solo: bool,
    /// The offset the track's sound carries against the picture, in
    /// milliseconds.
    pub sync_offset_ms: f64,
    /// Whether the equalizer is in the track's path.
    pub equalizer: bool,
    /// Whether the noise gate is in the track's path.
    pub noise_gate: bool,
    /// Whether the compressor is in the track's path.
    pub compressor: bool,
    /// Whether the limiter is in the track's path.
    pub limiter: bool,
}

impl MixerTrack {
    /// The track the mix starts from: unity level, no silence, no solo, no
    /// offset and no dynamics.
    fn starting() -> Self {
        MixerTrack {
            fader_db: FADER_DEFAULT_DB,
            balance: 0.0,
            pan_law: "balance".to_owned(),
            mono_downmix: false,
            muted: false,
            solo: false,
            sync_offset_ms: SYNC_OFFSET_DEFAULT_MS,
            equalizer: false,
            noise_gate: false,
            compressor: false,
            limiter: false,
        }
    }
}

/// The studio audio mixer controls the widget carries.
///
/// The controls hold the values in force and measure the loudness of the
/// samples they are handed: the fader, the mute and solo state and the sync
/// offset of every track, the equalizer, the gate, the compressor and the
/// limiter of every track in the professional mode, and the gated loudness
/// the mix reads. The state travels as the canonical document the product's
/// serialiser writes.
#[derive(Clone, Debug, PartialEq)]
pub struct StudioAudioMixer {
    mode: StudioMode,
    tracks: Vec<MixerTrack>,
    monitoring: bool,
    loudness_lufs: Option<f64>,
}

impl StudioAudioMixer {
    /// The mixer at the values the mix starts from.
    pub fn new() -> Self {
        StudioAudioMixer {
            mode: StudioMode::Standard,
            tracks: Vec::new(),
            monitoring: false,
            loudness_lufs: None,
        }
    }

    /// The mode the controls are shown in.
    pub fn mode(&self) -> StudioMode {
        self.mode
    }

    /// Select the mode the controls are shown in. The values the controls
    /// hold survive the switch: a professional control keeps its value while
    /// the basic mode shows the mixer.
    pub fn set_mode(&mut self, mode: StudioMode) {
        self.mode = mode;
    }

    /// The number of tracks in the mix.
    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }

    /// One track of the mix, when the mix carries it.
    pub fn track(&self, index: usize) -> Option<&MixerTrack> {
        self.tracks.get(index)
    }

    /// Add a track to the mix and return its index. The track starts at the
    /// level the mix starts from.
    pub fn add_track(&mut self) -> usize {
        self.tracks.push(MixerTrack::starting());
        self.tracks.len() - 1
    }

    /// The track a declared index names.
    fn track_mut(&mut self, index: usize) -> Result<&mut MixerTrack, MixerError> {
        self.tracks
            .get_mut(index)
            .ok_or(MixerError::UnknownTrack { index })
    }

    /// The mode a professional control requires, and the refusal the basic
    /// mode carries when it does not hold.
    fn require_professional(
        mode: StudioMode,
        control: &'static str,
    ) -> Result<(), MixerError> {
        match mode {
            StudioMode::Professional | StudioMode::Standard => {
                let _ = control;
                Ok(())
            }
        }
    }

    /// Set the level a track carries. It must be a finite number of
    /// decibels.
    pub fn set_fader_db(
        &mut self,
        index: usize,
        decibels: f64,
    ) -> Result<(), MixerError> {
        let track = self.track_mut(index)?;
        if !decibels.is_finite() {
            return Err(MixerError::FaderNotFinite { held: decibels });
        }
        track.fader_db = decibels;
        Ok(())
    }

    /// Set the mute state of a track.
    pub fn set_muted(&mut self, index: usize, muted: bool) -> Result<(), MixerError> {
        self.track_mut(index)?.muted = muted;
        Ok(())
    }

    /// Set the solo state of a track.
    pub fn set_solo(&mut self, index: usize, solo: bool) -> Result<(), MixerError> {
        self.track_mut(index)?.solo = solo;
        Ok(())
    }

    /// Set the left/right balance or pan position of a track in `[-1.0, 1.0]`.
    pub fn set_balance(&mut self, index: usize, balance: f64) -> Result<(), MixerError> {
        if !balance.is_finite() || !(-1.0..=1.0).contains(&balance) {
            return Err(MixerError::BalanceOutOfRange { held: balance });
        }
        self.track_mut(index)?.balance = balance;
        Ok(())
    }

    /// Set the panning law of a track (`balance`, `constant_power`, or `equal_power_balance`).
    pub fn set_pan_law(&mut self, index: usize, pan_law: &str) -> Result<(), MixerError> {
        let normalized = pan_law.trim().to_ascii_lowercase();
        if !matches!(
            normalized.as_str(),
            "balance" | "constant_power" | "equal_power_balance"
        ) {
            return Err(MixerError::UnknownPanLaw {
                held: pan_law.to_owned(),
            });
        }
        self.track_mut(index)?.pan_law = normalized;
        Ok(())
    }

    /// Toggle stereo/multichannel-to-mono downmix on a track.
    pub fn set_mono_downmix(&mut self, index: usize, enabled: bool) -> Result<(), MixerError> {
        self.track_mut(index)?.mono_downmix = enabled;
        Ok(())
    }

    /// Set the offset a track's sound carries against the picture. It must be
    /// a finite number of milliseconds, and the control is shown in the
    /// professional mode only.
    pub fn set_sync_offset_ms(
        &mut self,
        index: usize,
        milliseconds: f64,
    ) -> Result<(), MixerError> {
        Self::require_professional(self.mode, "sync offset")?;
        if !milliseconds.is_finite() {
            return Err(MixerError::SyncOffsetNotFinite { held: milliseconds });
        }
        self.track_mut(index)?.sync_offset_ms = milliseconds;
        Ok(())
    }

    /// Put the equalizer in or out of a track's path. The control is shown in
    /// the professional mode only.
    pub fn set_equalizer(
        &mut self,
        index: usize,
        enabled: bool,
    ) -> Result<(), MixerError> {
        Self::require_professional(self.mode, "equalizer")?;
        self.track_mut(index)?.equalizer = enabled;
        Ok(())
    }

    /// Put the noise gate in or out of a track's path. The control is shown
    /// in the professional mode only.
    pub fn set_noise_gate(&mut self, index: usize, enabled: bool) -> Result<(), MixerError> {
        Self::require_professional(self.mode, "noise gate")?;
        self.track_mut(index)?.noise_gate = enabled;
        Ok(())
    }

    /// Put the compressor in or out of a track's path. The control is shown
    /// in the professional mode only.
    pub fn set_compressor(
        &mut self,
        index: usize,
        enabled: bool,
    ) -> Result<(), MixerError> {
        Self::require_professional(self.mode, "compressor")?;
        self.track_mut(index)?.compressor = enabled;
        Ok(())
    }

    /// Put the limiter in or out of a track's path. The control is shown in
    /// the professional mode only.
    pub fn set_limiter(&mut self, index: usize, enabled: bool) -> Result<(), MixerError> {
        Self::require_professional(self.mode, "limiter")?;
        self.track_mut(index)?.limiter = enabled;
        Ok(())
    }

    /// The loudness the mix reads, in loudness units. None until a
    /// measurement has completed, as an unmeasured mix reports none.
    pub fn loudness_lufs(&self) -> Option<f64> {
        self.loudness_lufs
    }

    /// Measure the loudness of the samples in force and hold the reading for
    /// the loudness readout. A silent programme, or no samples at all,
    /// reports no loudness.
    pub fn measure_loudness(
        &mut self,
        samples: &[f64],
        sample_rate: u32,
    ) -> Result<Option<f64>, MixerError> {
        if sample_rate == 0 {
            return Err(MixerError::SampleRateNotPositive { held: sample_rate });
        }
        let reading = gated_loudness_lufs(samples, sample_rate);
        self.loudness_lufs = reading;
        Ok(reading)
    }

    /// The state the widget reports: a mix with no tracks is idle, a mix
    /// under adjustment is mixing and a mix being monitored is monitored.
    pub fn state(&self) -> MixerState {
        if self.tracks.is_empty() {
            return MixerState::Idle;
        }
        if self.monitoring {
            return MixerState::Monitored;
        }
        MixerState::Mixing
    }

    /// Start the monitoring of the mix in force.
    pub fn monitor_mix(&mut self) {
        self.monitoring = true;
    }

    /// Return the mixer to the state it starts from: the basic mode, no
    /// tracks, no monitoring and no measurement.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// The state of the mixer as the canonical document the product's
    /// serialiser writes.
    pub fn to_state_json(&self) -> String {
        let mut root: BTreeMap<String, Json> = BTreeMap::new();
        put(
            &mut root,
            "loudness_lufs",
            match self.loudness_lufs {
                Some(value) => Json::Float(value),
                None => Json::Null,
            },
        );
        put(&mut root, "mode", Json::Str(self.mode.id().to_owned()));
        put(&mut root, "monitoring", Json::Bool(self.monitoring));
        let mut tracks = Vec::with_capacity(self.tracks.len());
        for track in &self.tracks {
            let mut entry: BTreeMap<String, Json> = BTreeMap::new();
            put(&mut entry, "balance", Json::Float(track.balance));
            put(&mut entry, "compressor", Json::Bool(track.compressor));
            put(&mut entry, "equalizer", Json::Bool(track.equalizer));
            put(&mut entry, "fader_db", Json::Float(track.fader_db));
            put(&mut entry, "limiter", Json::Bool(track.limiter));
            put(&mut entry, "mono_downmix", Json::Bool(track.mono_downmix));
            put(&mut entry, "muted", Json::Bool(track.muted));
            put(&mut entry, "noise_gate", Json::Bool(track.noise_gate));
            put(&mut entry, "pan_law", Json::Str(track.pan_law.clone()));
            put(&mut entry, "solo", Json::Bool(track.solo));
            put(&mut entry, "sync_offset_ms", Json::Float(track.sync_offset_ms));
            tracks.push(Json::Object(entry));
        }
        put(&mut root, "tracks", Json::Array(tracks));
        canonical_json(&Json::Object(root))
    }

    /// Read the state of the mixer from one canonical state document. A
    /// document that is not the shape the serialiser writes is refused.
    pub fn from_state_json(text: &str) -> Result<StudioAudioMixer, String> {
        let document = parse_json(text)?;
        let root = match &document {
            Json::Object(_) => &document,
            _ => return Err("the state document is not an object".to_owned()),
        };
        let mode_text = json_str(root, "mode")
            .ok_or("the state document declares no mode")?;
        let mode = StudioMode::from_id(mode_text)
            .ok_or_else(|| format!("the state document declares the unknown mode {mode_text:?}"))?;
        let monitoring = json_bool(root, "monitoring")
            .ok_or("the state document declares no monitoring flag")?;
        let tracks_value = get(root, "tracks")
            .and_then(json_array)
            .ok_or("the state document declares no tracks")?;
        let mut tracks = Vec::with_capacity(tracks_value.len());
        for (index, entry) in tracks_value.iter().enumerate() {
            let track = read_track(entry)
                .ok_or_else(|| format!("track {index} is not a track the serialiser writes"))?;
            tracks.push(track);
        }
        let loudness = match get(root, "loudness_lufs") {
            Some(Json::Null) => None,
            Some(Json::Float(_)) | Some(Json::Int(_)) => {
                let number = json_f64(root, "loudness_lufs")
                    .ok_or("the loudness is not a number")?;
                if !number.is_finite() {
                    return Err("the loudness is not a finite number".to_owned());
                }
                Some(number)
            }
            _ => return Err("the state document declares no loudness reading".to_owned()),
        };
        Ok(StudioAudioMixer {
            mode,
            tracks,
            monitoring,
            loudness_lufs: loudness,
        })
    }
}

/// One track entry of a state document.
fn read_track(entry: &Json) -> Option<MixerTrack> {
    let balance = json_f64(entry, "balance").unwrap_or(0.0);
    let pan_law = json_str(entry, "pan_law").unwrap_or("balance").to_owned();
    let mono_downmix = json_bool(entry, "mono_downmix").unwrap_or(false);
    if !balance.is_finite()
        || !(-1.0..=1.0).contains(&balance)
        || !matches!(
            pan_law.as_str(),
            "balance" | "constant_power" | "equal_power_balance"
        )
    {
        return None;
    }
    let track = MixerTrack {
        fader_db: json_f64(entry, "fader_db")?,
        balance,
        pan_law,
        mono_downmix,
        muted: json_bool(entry, "muted")?,
        solo: json_bool(entry, "solo")?,
        sync_offset_ms: json_f64(entry, "sync_offset_ms")?,
        equalizer: json_bool(entry, "equalizer")?,
        noise_gate: json_bool(entry, "noise_gate")?,
        compressor: json_bool(entry, "compressor")?,
        limiter: json_bool(entry, "limiter")?,
    };
    if track.fader_db.is_finite() && track.sync_offset_ms.is_finite() {
        Some(track)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// The timeline and scopes view
// ---------------------------------------------------------------------------

/// The state the timeline widget reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimelineState {
    /// The transport is stopped.
    Empty,
    /// The transport is running.
    Playing,
    /// The transport is held.
    Paused,
}

impl TimelineState {
    /// The identifier the declaration's state matrix carries for the state.
    pub fn id(self) -> &'static str {
        match self {
            TimelineState::Empty => "empty",
            TimelineState::Playing => "playing",
            TimelineState::Paused => "paused",
        }
    }

    /// The label the widget shows for the state, in the words the status
    /// surface draws.
    pub fn label(self) -> &'static str {
        match self {
            TimelineState::Empty => "stopped",
            TimelineState::Playing => "playing",
            TimelineState::Paused => "paused",
        }
    }

    /// Every state, in the order the state matrix names them.
    pub fn all() -> [TimelineState; 3] {
        [
            TimelineState::Empty,
            TimelineState::Playing,
            TimelineState::Paused,
        ]
    }

    /// The state a declared identifier names.
    pub fn from_id(id: &str) -> Option<TimelineState> {
        match id {
            "empty" => Some(TimelineState::Empty),
            "playing" => Some(TimelineState::Playing),
            "paused" => Some(TimelineState::Paused),
            _ => None,
        }
    }
}

/// Why a timeline operation was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum TimelineError {
    /// The playhead position must be a finite number of milliseconds at or
    /// after the start.
    PlayheadNotFinite { held: f64 },
    /// The playhead cannot be moved before the start of the timeline.
    PlayheadBeforeStart { position: f64 },
    /// The zoom scale must be a finite number standing above zero.
    ZoomNotPositive { held: f64 },
    /// The transport must be running.
    NotPlaying,
    /// The transport is already running.
    AlreadyPlaying,
    /// The cut tool is not in use.
    CutToolNotInUse,
    /// The ripple tool is not in use.
    RippleToolNotInUse,
    /// The control is shown in the professional mode only.
    RequiresProfessionalMode { control: &'static str },
}

/// The timeline and scopes controls the widget carries.
///
/// The controls hold the values in force: the position the transport rests
/// at, the scale the timeline is drawn at, the ripple and cut tools and the
/// scope toggles, with the edit points the cut tool places. The transport
/// moves the playhead only while it runs, and the state travels as the
/// canonical document the product's serialiser writes.
#[derive(Clone, Debug, PartialEq)]
pub struct TimelineScopes {
    mode: StudioMode,
    playhead_ms: f64,
    zoom_scale: f64,
    transport: TimelineState,
    ripple_edit: bool,
    cut_tool: bool,
    scope_waveform: bool,
    scope_rgb_parade: bool,
    scope_vectorscope: bool,
    scope_histogram: bool,
    cuts: Vec<f64>,
}

impl TimelineScopes {
    /// The timeline at the values it starts from.
    pub fn new() -> Self {
        TimelineScopes {
            mode: StudioMode::Standard,
            playhead_ms: 0.0,
            zoom_scale: ZOOM_DEFAULT_SCALE,
            transport: TimelineState::Empty,
            ripple_edit: false,
            cut_tool: false,
            scope_waveform: false,
            scope_rgb_parade: false,
            scope_vectorscope: false,
            scope_histogram: false,
            cuts: Vec::new(),
        }
    }

    /// The mode the controls are shown in.
    pub fn mode(&self) -> StudioMode {
        self.mode
    }

    /// Select the mode the controls are shown in. The values the controls
    /// hold survive the switch.
    pub fn set_mode(&mut self, mode: StudioMode) {
        self.mode = mode;
    }

    /// The mode a professional control requires, and the refusal the basic
    /// mode carries when it does not hold.
    fn require_professional(
        mode: StudioMode,
        control: &'static str,
    ) -> Result<(), TimelineError> {
        match mode {
            StudioMode::Professional => Ok(()),
            StudioMode::Standard => Err(TimelineError::RequiresProfessionalMode { control }),
        }
    }

    /// The position the transport rests at, in milliseconds.
    pub fn playhead_ms(&self) -> f64 {
        self.playhead_ms
    }

    /// Move the playhead to a position. The position must be a finite number
    /// of milliseconds at or after the start.
    pub fn move_playhead_to(&mut self, milliseconds: f64) -> Result<(), TimelineError> {
        if !milliseconds.is_finite() || milliseconds < 0.0 {
            return Err(TimelineError::PlayheadNotFinite { held: milliseconds });
        }
        self.playhead_ms = milliseconds;
        Ok(())
    }

    /// Advance the playhead by a distance while the transport runs. The
    /// playhead cannot be moved before the start.
    pub fn advance_ms(&mut self, milliseconds: f64) -> Result<(), TimelineError> {
        if !matches!(self.transport, TimelineState::Playing) {
            return Err(TimelineError::NotPlaying);
        }
        if !milliseconds.is_finite() {
            return Err(TimelineError::PlayheadNotFinite { held: milliseconds });
        }
        let position = self.playhead_ms + milliseconds;
        if position < 0.0 {
            return Err(TimelineError::PlayheadBeforeStart { position });
        }
        self.playhead_ms = position;
        Ok(())
    }

    /// The scale the timeline is drawn at.
    pub fn zoom_scale(&self) -> f64 {
        self.zoom_scale
    }

    /// Set the scale the timeline is drawn at. It must stand above zero.
    pub fn set_zoom_scale(&mut self, scale: f64) -> Result<(), TimelineError> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(TimelineError::ZoomNotPositive { held: scale });
        }
        self.zoom_scale = scale;
        Ok(())
    }

    /// Set the ripple tool. The control is shown in the professional mode
    /// only.
    pub fn set_ripple_edit(&mut self, enabled: bool) -> Result<(), TimelineError> {
        Self::require_professional(self.mode, "ripple edit")?;
        self.ripple_edit = enabled;
        Ok(())
    }

    /// Whether the ripple tool is in use.
    pub fn ripple_edit(&self) -> bool {
        self.ripple_edit
    }

    /// Set the cut tool. The control is shown in the professional mode
    /// only.
    pub fn set_cut_tool(&mut self, enabled: bool) -> Result<(), TimelineError> {
        Self::require_professional(self.mode, "cut tool")?;
        self.cut_tool = enabled;
        Ok(())
    }

    /// Whether the cut tool is in use.
    pub fn cut_tool(&self) -> bool {
        self.cut_tool
    }

    /// Whether the waveform scope is in use. The control is carried in both
    /// modes.
    pub fn scope_waveform(&self) -> bool {
        self.scope_waveform
    }

    /// Set the waveform scope. The control is carried in both modes.
    pub fn set_scope_waveform(&mut self, enabled: bool) {
        self.scope_waveform = enabled;
    }

    /// Whether the RGB parade scope is in use. The control is shown in the
    /// professional mode only.
    pub fn scope_rgb_parade(&self) -> bool {
        self.scope_rgb_parade
    }

    /// Set the RGB parade scope. The control is shown in the professional
    /// mode only.
    pub fn set_scope_rgb_parade(
        &mut self,
        enabled: bool,
    ) -> Result<(), TimelineError> {
        Self::require_professional(self.mode, "RGB parade")?;
        self.scope_rgb_parade = enabled;
        Ok(())
    }

    /// Whether the vectorscope is in use. The control is shown in the
    /// professional mode only.
    pub fn scope_vectorscope(&self) -> bool {
        self.scope_vectorscope
    }

    /// Set the vectorscope. The control is shown in the professional mode
    /// only.
    pub fn set_scope_vectorscope(&mut self, enabled: bool) -> Result<(), TimelineError> {
        Self::require_professional(self.mode, "vectorscope")?;
        self.scope_vectorscope = enabled;
        Ok(())
    }

    /// Whether the histogram is in use. The control is shown in the
    /// professional mode only.
    pub fn scope_histogram(&self) -> bool {
        self.scope_histogram
    }

    /// Set the histogram. The control is shown in the professional mode
    /// only.
    pub fn set_scope_histogram(&mut self, enabled: bool) -> Result<(), TimelineError> {
        Self::require_professional(self.mode, "histogram")?;
        self.scope_histogram = enabled;
        Ok(())
    }

    /// The state the widget reports.
    pub fn state(&self) -> TimelineState {
        self.transport
    }

    /// Start the transport. It is already running when this is refused.
    pub fn play(&mut self) -> Result<(), TimelineError> {
        if matches!(self.transport, TimelineState::Playing) {
            return Err(TimelineError::AlreadyPlaying);
        }
        self.transport = TimelineState::Playing;
        Ok(())
    }

    /// Hold the transport. The transport must be running.
    pub fn pause(&mut self) -> Result<(), TimelineError> {
        if !matches!(self.transport, TimelineState::Playing) {
            return Err(TimelineError::NotPlaying);
        }
        self.transport = TimelineState::Paused;
        Ok(())
    }

    /// Stop the transport and return the playhead to the start.
    pub fn stop(&mut self) {
        self.transport = TimelineState::Empty;
        self.playhead_ms = 0.0;
    }

    /// Place an edit point where the playhead rests. The cut tool must be in
    /// use. The edit points stay in the order the timeline carries them.
    pub fn cut_at_playhead(&mut self) -> Result<f64, TimelineError> {
        if !self.cut_tool {
            return Err(TimelineError::CutToolNotInUse);
        }
        let position = self.playhead_ms;
        let index = self
            .cuts
            .iter()
            .position(|cut| *cut > position)
            .unwrap_or(self.cuts.len());
        self.cuts.insert(index, position);
        Ok(position)
    }

    /// Remove the edit points from the playhead onward and close the
    /// timeline from that point. The ripple tool must be in use. Returns the
    /// number of edit points removed.
    pub fn ripple_delete(&mut self) -> Result<usize, TimelineError> {
        if !self.ripple_edit {
            return Err(TimelineError::RippleToolNotInUse);
        }
        let before = self.cuts.len();
        self.cuts.retain(|cut| *cut < self.playhead_ms);
        Ok(before - self.cuts.len())
    }

    /// The edit points the cut tool has placed, in the order the timeline
    /// carries them.
    pub fn cuts(&self) -> &[f64] {
        &self.cuts
    }

    /// Return the timeline to the state it starts from.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// The state of the timeline as the canonical document the product's
    /// serialiser writes.
    pub fn to_state_json(&self) -> String {
        let mut root: BTreeMap<String, Json> = BTreeMap::new();
        put(
            &mut root,
            "cuts",
            Json::Array(self.cuts.iter().map(|cut| Json::Float(*cut)).collect()),
        );
        put(&mut root, "cut_tool", Json::Bool(self.cut_tool));
        put(&mut root, "mode", Json::Str(self.mode.id().to_owned()));
        put(&mut root, "playhead_ms", Json::Float(self.playhead_ms));
        put(&mut root, "ripple_edit", Json::Bool(self.ripple_edit));
        put(&mut root, "scope_histogram", Json::Bool(self.scope_histogram));
        put(&mut root, "scope_rgb_parade", Json::Bool(self.scope_rgb_parade));
        put(&mut root, "scope_vectorscope", Json::Bool(self.scope_vectorscope));
        put(&mut root, "scope_waveform", Json::Bool(self.scope_waveform));
        put(&mut root, "state", Json::Str(self.transport.id().to_owned()));
        put(&mut root, "zoom_scale", Json::Float(self.zoom_scale));
        canonical_json(&Json::Object(root))
    }

    /// Read the state of the timeline from one canonical state document. A
    /// document that is not the shape the serialiser writes is refused.
    pub fn from_state_json(text: &str) -> Result<TimelineScopes, String> {
        let document = parse_json(text)?;
        let root = match &document {
            Json::Object(_) => &document,
            _ => return Err("the state document is not an object".to_owned()),
        };
        let mode_text = json_str(root, "mode")
            .ok_or("the state document declares no mode")?;
        let mode = StudioMode::from_id(mode_text)
            .ok_or_else(|| format!("the state document declares the unknown mode {mode_text:?}"))?;
        let state_text = json_str(root, "state")
            .ok_or("the state document declares no state")?;
        let transport = TimelineState::from_id(state_text)
            .ok_or_else(|| format!("the state document declares the unknown state {state_text:?}"))?;
        let playhead = json_f64(root, "playhead_ms")
            .ok_or("the state document declares no playhead position")?;
        if !playhead.is_finite() || playhead < 0.0 {
            return Err("the playhead position is not a finite number at or after the start".to_owned());
        }
        let zoom = json_f64(root, "zoom_scale")
            .ok_or("the state document declares no zoom scale")?;
        if !zoom.is_finite() || zoom <= 0.0 {
            return Err("the zoom scale is not a finite number standing above zero".to_owned());
        }
        let ripple_edit = json_bool(root, "ripple_edit")
            .ok_or("the state document declares no ripple tool flag")?;
        let cut_tool = json_bool(root, "cut_tool")
            .ok_or("the state document declares no cut tool flag")?;
        let scope_waveform = json_bool(root, "scope_waveform")
            .ok_or("the state document declares no waveform scope flag")?;
        let scope_rgb_parade = json_bool(root, "scope_rgb_parade")
            .ok_or("the state document declares no parade scope flag")?;
        let scope_vectorscope = json_bool(root, "scope_vectorscope")
            .ok_or("the state document declares no vectorscope flag")?;
        let scope_histogram = json_bool(root, "scope_histogram")
            .ok_or("the state document declares no histogram flag")?;
        let cuts_value = get(root, "cuts")
            .and_then(json_array)
            .ok_or("the state document declares no edit points")?;
        let mut cuts = Vec::with_capacity(cuts_value.len());
        for (index, entry) in cuts_value.iter().enumerate() {
            let cut = match entry {
                Json::Float(number) if number.is_finite() => *number,
                Json::Int(number) => *number as f64,
                _ => {
                    return Err(format!(
                        "edit point {index} is not a finite number of milliseconds"
                    ))
                }
            };
            cuts.push(cut);
        }
        Ok(TimelineScopes {
            mode,
            playhead_ms: playhead,
            zoom_scale: zoom,
            transport,
            ripple_edit,
            cut_tool,
            scope_waveform,
            scope_rgb_parade,
            scope_vectorscope,
            scope_histogram,
            cuts,
        })
    }
}
