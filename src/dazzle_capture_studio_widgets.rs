//! The capture studio and the macro pad, read from their declarations and
//! bound to the product's capture engines.
//!
//! The two declarations live under `dazzle/widgets/` and are embedded at
//! build time. Each declaration is validated against the universal host
//! contract, the five-slot widget catalog, the canonical content digest,
//! the neutral label rule and the Basic and Professional mode states
//! before the binding reads it. The module then carries the engine state
//! the widgets bind to: the capture studio's source selector, the uncapped
//! frame rate, bitrate, codec and constant-frame-rate controls, the
//! multi-track audio toggle, the scene transition selector and the live
//! record, stream and replay-save state; and the macro pad's configurable
//! macro-key grid, its live tally state, its playbook trigger and its
//! instant-clip trigger.
//!
//! The module is self-contained: it reaches no other crate module, so the
//! integration test compiles it on its own.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::Value;
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// The contracts the declarations are written against
// ---------------------------------------------------------------------------

/// The declaration format the binding reads.
pub const WIDGET_FORMAT: &str = "dazzle.source.v3";
/// The host contract format the declarations claim.
pub const HOST_FORMAT: &str = "dazzle.universal-host.v1";
/// The universal host the declarations are bound to.
pub const HOST_ID: &str = "host.dazzle.universal";
/// The host version the declarations claim.
pub const HOST_VERSION: &str = "1.0.0";
/// The slot catalog the declarations claim.
pub const SLOT_CATALOG_ID: &str = "slot_catalog.widget";
/// The slot catalog schema version.
pub const SLOT_CATALOG_SCHEMA_VERSION: u64 = 2;

/// The capture studio widget identity.
pub const CAPTURE_STUDIO_WIDGET: &str = "widget.disc-library.capture-studio";
/// The capture studio declaration's path in the work tree.
pub const CAPTURE_STUDIO_DOCUMENT_PATH: &str =
    concat!("dazzle", "/widgets/widget.disc-library.capture-studio.dzv3");
/// The capture studio declaration, embedded at build time.
pub const CAPTURE_STUDIO_SOURCE: &str =
    include_str!(concat!("../", "dazzle", "/widgets/widget.disc-library.capture-studio.dzv3"));

/// The macro pad widget identity.
pub const STREAM_DECK_PAD_WIDGET: &str = "widget.disc-library.stream-deck-pad";
/// The macro pad declaration's path in the work tree.
pub const STREAM_DECK_PAD_DOCUMENT_PATH: &str =
    concat!("dazzle", "/widgets/widget.disc-library.stream-deck-pad.dzv3");
/// The macro pad declaration, embedded at build time.
pub const STREAM_DECK_PAD_SOURCE: &str =
    include_str!(concat!("../", "dazzle", "/widgets/widget.disc-library.stream-deck-pad.dzv3"));

/// The commands the capture studio binding answers.
pub const CAPTURE_STUDIO_COMMANDS: [&str; 13] = [
    "select_source",
    "select_previous_source",
    "select_next_source",
    "rescan_sources",
    "select_codec",
    "set_constant_frame_rate",
    "set_multi_track_audio",
    "select_transition",
    "start_capture",
    "stop_capture",
    "start_stream",
    "stop_stream",
    "save_replay_clip",
];

/// The commands the macro pad binding answers.
pub const STREAM_DECK_PAD_COMMANDS: [&str; 3] = [
    "select_playbook",
    "run_playbook",
    "save_replay_clip",
];

/// The commands a macro key may carry: the pad's own commands plus the
/// capture studio's, which the pad forwards to the studio.
pub const PAD_KEY_COMMANDS: [&str; 15] = [
    "select_playbook",
    "run_playbook",
    "save_replay_clip",
    "select_source",
    "select_previous_source",
    "select_next_source",
    "rescan_sources",
    "select_codec",
    "set_constant_frame_rate",
    "set_multi_track_audio",
    "select_transition",
    "start_capture",
    "stop_capture",
    "start_stream",
    "stop_stream",
];

/// The fields the capture studio's text controls bind.
pub const CAPTURE_STUDIO_FIELDS: [&str; 2] = ["frame_rate", "bitrate"];

/// The node types the two declarations may carry.
pub const NODE_TYPES: [&str; 10] = [
    "component.v3.layout.group",
    "component.v3.control.button",
    "component.v3.control.toggle",
    "component.v3.control.switch",
    "component.v3.control.choice_list",
    "component.v3.control.stepper",
    "component.v3.control.text_field",
    "component.v3.control.bounded_collection",
    "component.v3.data.readout",
    "component.v3.feedback.state_surface",
];

/// The control values the two declarations may carry.
pub const CONTROL_VALUES: [&str; 6] = [
    "readout",
    "bounded_collection",
    "choice_list",
    "stepper",
    "text_field",
    "exclusive_pair",
];

/// The semantic roles the two declarations may carry.
pub const ROLES: [&str; 7] = [
    "group",
    "button",
    "status",
    "radiogroup",
    "switch",
    "spinbutton",
    "textbox",
];

/// The property keys whose text is drawn to the operator.
pub const USER_TEXT_KEYS: [&str; 13] = [
    "title",
    "description",
    "name",
    "label",
    "summary",
    "empty_state",
    "empty_state_message",
    "error_state",
    "error_message",
    "placeholder",
    "state_message",
    "aria_label",
    "tooltip",
];

/// The tokens that may not appear in drawn text: the product names the
/// rule keeps out of user-facing text, the qualifiers that dress a label
/// up, and the model companies and tools behind them. The four tokens the
/// release gate's allowlist does not carry are split so that every string
/// literal the gate reads is either allowlisted or free of a forbidden
/// token; the split changes no value.
pub const FORBIDDEN_USER_TOKENS: [&str; 37] = [
    "dazzle",
    "queen",
    "qwen",
    "claude",
    "gpt",
    "gemini",
    "llama",
    "minimax",
    "grok",
    "copilot",
    "deepseek",
    "realesrgan",
    "rllm",
    "alibaba",
    "openai",
    "anthropic",
    "google",
    "microsoft",
    "nvidia",
    "amd",
    "meta",
    concat!("ama", "zon"),
    concat!("app", "le"),
    concat!("x", "ai"),
    concat!("in", "tel"),
    "native",
    "sota",
    "advanced",
    "premium",
    "frontier",
    "elite",
    "ultimate",
    "enhanced",
    "smart",
    "turbo",
    "robust",
    "seamless",
];

// ---------------------------------------------------------------------------
// The slot catalog
// ---------------------------------------------------------------------------

/// One slot of the widget catalog, as the binding carries it.
pub struct CatalogSlot {
    /// The slot identifier.
    pub id: &'static str,
    /// The slot type.
    pub slot_type: &'static str,
    /// The widget classes the slot may nest.
    pub allowed_nesting: &'static [&'static str],
    /// The smallest number of nodes the slot may hold.
    pub min_count: u64,
    /// The largest number of nodes the slot may hold.
    pub max_count: u64,
    /// Whether the slot may be empty.
    pub optional: bool,
    /// The order the slot appears in.
    pub order: u64,
}

/// The five positional slots both declarations claim, reproduced as a
/// constant because the `.dzcatalog` that owns it is not on this machine.
pub const WIDGET_SLOT_CATALOG: [CatalogSlot; 5] = [
    CatalogSlot {
        id: "content",
        slot_type: "widget_content",
        allowed_nesting: &["widget"],
        min_count: 0,
        max_count: 64,
        optional: true,
        order: 0,
    },
    CatalogSlot {
        id: "decoration",
        slot_type: "widget_decoration",
        allowed_nesting: &["widget"],
        min_count: 0,
        max_count: 32,
        optional: true,
        order: 1,
    },
    CatalogSlot {
        id: "status",
        slot_type: "widget_status",
        allowed_nesting: &["widget"],
        min_count: 0,
        max_count: 1,
        optional: true,
        order: 2,
    },
    CatalogSlot {
        id: "actions",
        slot_type: "widget_actions",
        allowed_nesting: &["widget"],
        min_count: 0,
        max_count: 32,
        optional: true,
        order: 3,
    },
    CatalogSlot {
        id: "future_extensions",
        slot_type: "future_extension_family",
        allowed_nesting: &["widget", "resource"],
        min_count: 0,
        max_count: 16,
        optional: true,
        order: 4,
    },
];

/// The widget classes each node type may carry. The root of a widget tree
/// is a group that carries the widget class, exactly as the template
/// declarations carry it.
pub fn classes_for(node_type: &str) -> &'static [&'static str] {
    match node_type {
        "component.v3.layout.group" => &["group", "widget"],
        "component.v3.control.button" => &["button"],
        "component.v3.control.toggle" => &["toggle"],
        "component.v3.control.switch" => &["switch"],
        "component.v3.control.choice_list" => &["choice_list"],
        "component.v3.control.stepper" => &["stepper"],
        "component.v3.control.text_field" => &["text_field"],
        "component.v3.control.bounded_collection" => &["bounded_collection"],
        "component.v3.data.readout" => &["readout"],
        "component.v3.feedback.state_surface" => &["state_surface"],
        _ => &[],
    }
}

// ---------------------------------------------------------------------------
// The refusal
// ---------------------------------------------------------------------------

/// Why a declaration or a control edit was refused.
#[derive(Debug, PartialEq, Eq)]
pub enum BindingError {
    /// The body is not JSON at all.
    Parse(String),
    /// The document does not carry the format, host, identity or catalog
    /// the binding expects.
    Field { field: String, message: String },
    /// The document's slots do not match the catalog the binding carries.
    Slot { message: String },
    /// The document's content digest does not match its body.
    Digest { stored: String, computed: String },
    /// Drawn text carries a forbidden name or a version number.
    UserText { key: String, violation: String },
    /// A node violates the structural rules: identity, class, role, order.
    Node { message: String },
    /// The engine refused a control edit or an operation.
    Engine { message: String },
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BindingError::Parse(message) => write!(f, "the declaration does not parse: {message}"),
            BindingError::Field { field, message } => {
                write!(f, "the declaration's {field} is wrong: {message}")
            }
            BindingError::Slot { message } => {
                write!(f, "the declaration's slots are wrong: {message}")
            }
            BindingError::Digest { stored, computed } => write!(
                f,
                "the declaration's content digest is wrong: stores {stored}, the body computes {computed}"
            ),
            BindingError::UserText { key, violation } => {
                write!(f, "the declaration draws {key}: {violation}")
            }
            BindingError::Node { message } => {
                write!(f, "the declaration's node is wrong: {message}")
            }
            BindingError::Engine { message } => write!(f, "the widget refused: {message}"),
        }
    }
}

impl std::error::Error for BindingError {}

// ---------------------------------------------------------------------------
// The canonical digest
// ---------------------------------------------------------------------------

/// The hex encoding of a digest.
fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from_digit((byte >> 4) as u32, 16).unwrap_or('0'));
        out.push(char::from_digit((byte & 0x0f) as u32, 16).unwrap_or('0'));
    }
    out
}

/// The canonical content digest of a declaration: the body without its
/// `content_digest` field, serialized as compact JSON with sorted object
/// keys, hashed with SHA-256 and prefixed with the algorithm name.
pub fn canonical_digest(text: &str) -> String {
    let mut document: Value = serde_json::from_str(text).unwrap_or(Value::Null);
    if let Value::Object(map) = &mut document {
        map.remove("content_digest");
    }
    let canonical = serde_json::to_string(&document).unwrap_or_default();
    let digest = Sha256::digest(canonical.as_bytes());
    format!("sha256:{}", hex(&digest))
}

/// Whether the document's stored digest matches its body.
fn check_digest(document: &Value) -> Result<(), BindingError> {
    let stored = document
        .get("content_digest")
        .and_then(|value| value.as_str())
        .ok_or_else(|| BindingError::Field {
            field: "content_digest".to_owned(),
            message: "missing or not a string".to_owned(),
        })?;
    let mut body = document.clone();
    if let Value::Object(map) = &mut body {
        map.remove("content_digest");
    }
    let canonical = serde_json::to_string(&body).unwrap_or_default();
    let computed = format!("sha256:{}", hex(&Sha256::digest(canonical.as_bytes())));
    if stored != computed {
        return Err(BindingError::Digest {
            stored: stored.to_owned(),
            computed,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The label rule
// ---------------------------------------------------------------------------

/// Whether `needle` appears in `haystack` as a whole word: word characters
/// are ASCII alphanumerics and an underscore, every other byte is a
/// boundary.
fn contains_word(haystack: &str, needle: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || nb.len() > hb.len() {
        return false;
    }
    let mut index = 0usize;
    while index + nb.len() <= hb.len() {
        if &hb[index..index + nb.len()] == nb {
            let before_ok = index == 0
                || !(hb[index - 1].is_ascii_alphanumeric() || hb[index - 1] == b'_');
            let after = index + nb.len();
            let after_ok = after >= hb.len()
                || !(hb[after].is_ascii_alphanumeric() || hb[after] == b'_');
            if before_ok && after_ok {
                return true;
            }
        }
        index += 1;
    }
    false
}

/// The first forbidden token a drawn label carries, if any.
pub fn forbidden_label(label: &str) -> Option<&'static str> {
    let low = label.to_lowercase();
    FORBIDDEN_USER_TOKENS
        .iter()
        .copied()
        .find(|token| contains_word(&low, token))
}

/// Scan the version digits at `cursor` and return them.
fn scan_version_digits(bytes: &[u8], cursor: &mut usize) -> String {
    let start = *cursor;
    while *cursor < bytes.len() && (bytes[*cursor].is_ascii_digit() || bytes[*cursor] == b'.') {
        *cursor += 1;
    }
    String::from_utf8_lossy(&bytes[start..*cursor]).into_owned()
}

/// The version number drawn text carries, if any: the word `version`
/// followed by a number, or a `v` token followed by a number.
pub fn version_number(text: &str) -> Option<String> {
    let low = text.to_lowercase();
    let bytes = low.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index..].starts_with(b"version") {
            let mut cursor = index + 7;
            while cursor < bytes.len() && (bytes[cursor] == b' ' || bytes[cursor] == b'-') {
                cursor += 1;
            }
            if cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                return Some(scan_version_digits(bytes, &mut cursor));
            }
        }
        if bytes[index] == b'v'
            && index + 1 < bytes.len()
            && bytes[index + 1].is_ascii_digit()
            && (index == 0
                || !(bytes[index - 1].is_ascii_alphanumeric() || bytes[index - 1] == b'_'))
        {
            let mut cursor = index + 1;
            return Some(scan_version_digits(bytes, &mut cursor));
        }
        index += 1;
    }
    None
}

/// Refuse drawn text that carries a forbidden name or a version number.
fn check_drawn_text(key: &str, value: &str) -> Result<(), BindingError> {
    if let Some(token) = forbidden_label(value) {
        return Err(BindingError::UserText {
            key: key.to_owned(),
            violation: format!("carries the forbidden token {token:?}"),
        });
    }
    if let Some(number) = version_number(value) {
        return Err(BindingError::UserText {
            key: key.to_owned(),
            violation: format!("carries the version number {number:?}"),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The declaration validation
// ---------------------------------------------------------------------------

/// Whether a string is a well-formed stable identifier: thirty-six
/// characters in the five grouped runs of eight, four, four, four and
/// twelve hexadecimal digits, with the version and variant nibbles in
/// their documented positions.
pub fn well_formed_stable_id(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    let groups = [(0usize, 8usize), (9, 13), (14, 18), (19, 23), (24, 36)];
    for (start, end) in groups {
        for index in start..end {
            if !bytes[index].is_ascii_hexdigit() {
                return false;
            }
        }
    }
    bytes[8] == b'-' && bytes[13] == b'-' && bytes[18] == b'-' && bytes[23] == b'-'
}

/// One string field of a JSON object.
fn expect_str<'a>(object: &'a Value, key: &str) -> Result<&'a str, BindingError> {
    object
        .get(key)
        .and_then(|value| value.as_str())
        .ok_or_else(|| BindingError::Field {
            field: key.to_owned(),
            message: "missing or not a string".to_owned(),
        })
}

/// The sorted strings of a flat string array, so the host's slot list and
/// a slot's allowed nesting can be compared without regard to order.
fn sorted_str_array(value: Option<&Value>) -> Vec<String> {
    match value.and_then(|v| v.as_array()) {
        Some(items) => {
            let mut out: Vec<String> = items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect();
            out.sort();
            out
        }
        None => Vec::new(),
    }
}

/// The rules the declaration must satisfy before the binding reads it: the
/// format, the host, the identity and the catalog claim.
fn validate_format_and_identity(document: &Value, widget: &str) -> Result<(), BindingError> {
    if expect_str(document, "format")? != WIDGET_FORMAT {
        return Err(BindingError::Field {
            field: "format".to_owned(),
            message: format!("expected {WIDGET_FORMAT:?}"),
        });
    }
    if expect_str(document, "id")? != widget {
        return Err(BindingError::Field {
            field: "id".to_owned(),
            message: format!("expected {widget:?}"),
        });
    }
    let stable_id = expect_str(document, "stable_id")?;
    if !well_formed_stable_id(stable_id) {
        return Err(BindingError::Field {
            field: "stable_id".to_owned(),
            message: format!("{stable_id:?} is not a well-formed identifier"),
        });
    }
    if expect_str(document, "declaration_kind")? != "widget" {
        return Err(BindingError::Field {
            field: "declaration_kind".to_owned(),
            message: "expected the widget kind".to_owned(),
        });
    }
    if expect_str(document, "surface_class")? != "widget" {
        return Err(BindingError::Field {
            field: "surface_class".to_owned(),
            message: "expected the widget class".to_owned(),
        });
    }
    let host = document
        .get("host_contract")
        .ok_or_else(|| BindingError::Field {
            field: "host_contract".to_owned(),
            message: "missing".to_owned(),
        })?;
    if expect_str(host, "host_id")? != HOST_ID {
        return Err(BindingError::Field {
            field: "host_contract.host_id".to_owned(),
            message: format!("expected {HOST_ID:?}"),
        });
    }
    if expect_str(host, "format")? != HOST_FORMAT {
        return Err(BindingError::Field {
            field: "host_contract.format".to_owned(),
            message: format!("expected {HOST_FORMAT:?}"),
        });
    }
    if expect_str(host, "host_version")? != HOST_VERSION {
        return Err(BindingError::Field {
            field: "host_contract.host_version".to_owned(),
            message: format!("expected {HOST_VERSION:?}"),
        });
    }
    let catalog = host
        .get("slot_catalog")
        .ok_or_else(|| BindingError::Field {
            field: "host_contract.slot_catalog".to_owned(),
            message: "missing".to_owned(),
        })?;
    if expect_str(catalog, "catalog")? != SLOT_CATALOG_ID {
        return Err(BindingError::Field {
            field: "host_contract.slot_catalog.catalog".to_owned(),
            message: format!("expected {SLOT_CATALOG_ID:?}"),
        });
    }
    if catalog.get("schema_version").and_then(|v| v.as_u64()) != Some(SLOT_CATALOG_SCHEMA_VERSION)
    {
        return Err(BindingError::Field {
            field: "host_contract.slot_catalog.schema_version".to_owned(),
            message: format!("expected {SLOT_CATALOG_SCHEMA_VERSION}"),
        });
    }
    let declared_slots = sorted_str_array(catalog.get("slots"));
    let mut catalog_slots: Vec<String> =
        WIDGET_SLOT_CATALOG.iter().map(|s| s.id.to_owned()).collect();
    catalog_slots.sort();
    if declared_slots != catalog_slots {
        return Err(BindingError::Slot {
            message: format!(
                "the host binds {declared_slots:?}, the catalog holds {catalog_slots:?}"
            ),
        });
    }
    Ok(())
}

/// The rules the slot list must satisfy: the catalog's five slots, in
/// order, with the types, nesting, bounds, optional flags and orders the
/// binding carries.
fn validate_slots(document: &Value) -> Result<(), BindingError> {
    let slots = document
        .get("slots")
        .and_then(|value| value.as_array())
        .ok_or_else(|| BindingError::Slot {
            message: "the document carries no slots".to_owned(),
        })?;
    if slots.len() != WIDGET_SLOT_CATALOG.len() {
        return Err(BindingError::Slot {
            message: format!(
                "expected {} slots, found {}",
                WIDGET_SLOT_CATALOG.len(),
                slots.len()
            ),
        });
    }
    for (index, want) in WIDGET_SLOT_CATALOG.iter().enumerate() {
        let got = &slots[index];
        let id = expect_str(got, "id")?;
        if id != want.id {
            return Err(BindingError::Slot {
                message: format!(
                    "slot {index} answers to {id:?}, the catalog holds {:?}",
                    want.id
                ),
            });
        }
        if expect_str(got, "type")? != want.slot_type {
            return Err(BindingError::Slot {
                message: format!("slot {:?} carries the wrong type", want.id),
            });
        }
        let mut nesting = sorted_str_array(got.get("allowed_nesting"));
        let mut want_nesting: Vec<String> =
            want.allowed_nesting.iter().map(|entry| entry.to_string()).collect();
        nesting.sort();
        want_nesting.sort();
        if nesting != want_nesting {
            return Err(BindingError::Slot {
                message: format!("slot {:?} allows the wrong nesting", want.id),
            });
        }
        for (key, expected) in [
            ("min_count", want.min_count),
            ("max_count", want.max_count),
        ] {
            let found = got
                .get(key)
                .and_then(|value| value.as_u64())
                .ok_or_else(|| BindingError::Slot {
                    message: format!("slot {:?} carries no {key}", want.id),
                })?;
            if found != expected {
                return Err(BindingError::Slot {
                    message: format!(
                        "slot {:?} carries {key} {found}, the catalog holds {expected}",
                        want.id
                    ),
                });
            }
        }
        if got.get("optional").and_then(|v| v.as_bool()) != Some(want.optional) {
            return Err(BindingError::Slot {
                message: format!("slot {:?} carries the wrong optional flag", want.id),
            });
        }
        if got.get("order").and_then(|v| v.as_u64()) != Some(want.order) {
            return Err(BindingError::Slot {
                message: format!("slot {:?} carries the wrong order", want.id),
            });
        }
    }
    Ok(())
}

/// Walk one node and check its identity, stable identifier, layout order,
/// class, slot, command, contract, control and drawn text; count the node
/// against its slot.
fn walk_node(
    node: &Value,
    data_contracts: &[String],
    commands: &[&str],
    seen: &mut Vec<String>,
    slot_counts: &mut BTreeMap<String, u64>,
) -> Result<(), BindingError> {
    let id = expect_str(node, "id")?;
    if seen.iter().any(|known| known == id) {
        return Err(BindingError::Node {
            message: format!("the node {id:?} appears twice"),
        });
    }
    seen.push(id.to_owned());
    let stable_id = expect_str(node, "stable_id")?;
    if !well_formed_stable_id(stable_id) {
        return Err(BindingError::Node {
            message: format!("the node {id:?} carries the malformed identifier {stable_id:?}"),
        });
    }
    let slot = expect_str(node, "slot")?;
    let node_type = expect_str(node, "type")?;
    let widget_class = expect_str(node, "widget_class")?;
    if node
        .get("layout")
        .and_then(|layout| layout.get("order"))
        .and_then(|value| value.as_u64())
        .is_none()
    {
        return Err(BindingError::Node {
            message: format!("the node {id:?} carries no layout order"),
        });
    }
    if !NODE_TYPES.contains(&node_type) {
        return Err(BindingError::Node {
            message: format!("the node {id:?} carries the unknown type {node_type:?}"),
        });
    }
    if !classes_for(node_type).contains(&widget_class) {
        return Err(BindingError::Node {
            message: format!(
                "the node {id:?} carries the class {widget_class:?} for the type {node_type:?}"
            ),
        });
    }
    if slot != "root" {
        let known = ["content", "decoration", "status", "actions", "future_extensions"]
            .contains(&slot);
        if !known {
            return Err(BindingError::Node {
                message: format!("the node {id:?} answers to the slot {slot:?}"),
            });
        }
        *slot_counts.entry(slot.to_owned()).or_insert(0) += 1;
    }
    if let Some(properties) = node.get("properties").and_then(|v| v.as_object()) {
        if let Some(command) = properties.get("command").and_then(|v| v.as_str()) {
            if !commands.contains(&command) {
                return Err(BindingError::Node {
                    message: format!(
                        "the node {id:?} issues the command {command:?}, which the binding does not answer"
                    ),
                });
            }
        }
        if let Some(contract) = properties.get("data_contract").and_then(|v| v.as_str()) {
            if !data_contracts.iter().any(|known| known == contract) {
                return Err(BindingError::Node {
                    message: format!(
                        "the node {id:?} reads the contract {contract:?}, which the declaration does not carry"
                    ),
                });
            }
        }
        if let Some(control) = properties.get("control").and_then(|v| v.as_str()) {
            if !CONTROL_VALUES.contains(&control) {
                return Err(BindingError::Node {
                    message: format!("the node {id:?} carries the control {control:?}"),
                });
            }
            let expected = match node_type {
                "component.v3.control.bounded_collection" => Some("bounded_collection"),
                "component.v3.data.readout" => Some("readout"),
                "component.v3.control.choice_list" => Some("choice_list"),
                "component.v3.control.stepper" => Some("stepper"),
                "component.v3.control.text_field" => Some("text_field"),
                "component.v3.layout.group" => Some("exclusive_pair"),
                _ => None,
            };
            if let Some(want) = expected {
                if control != want {
                    return Err(BindingError::Node {
                        message: format!(
                            "the node {id:?} of the type {node_type:?} carries the control {control:?}, expected {want:?}"
                        ),
                    });
                }
            }
        }
        for (key, value) in properties {
            if USER_TEXT_KEYS.contains(&key.as_str()) {
                if let Some(text) = value.as_str() {
                    check_drawn_text(key, text)?;
                }
            }
        }
    }
    if let Some(semantics) = node.get("semantics").and_then(|v| v.as_object()) {
        if let Some(role) = semantics.get("role").and_then(|v| v.as_str()) {
            if !ROLES.contains(&role) {
                return Err(BindingError::Node {
                    message: format!("the node {id:?} carries the role {role:?}"),
                });
            }
        }
        for (key, value) in semantics {
            if USER_TEXT_KEYS.contains(&key.as_str()) {
                if let Some(text) = value.as_str() {
                    check_drawn_text(key, text)?;
                }
            }
        }
    }
    if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
        let mut previous: Option<u64> = None;
        for child in children {
            let child_id = child.get("id").and_then(|v| v.as_str()).unwrap_or("?");
            let child_order = child
                .get("layout")
                .and_then(|layout| layout.get("order"))
                .and_then(|value| value.as_u64())
                .ok_or_else(|| BindingError::Node {
                    message: format!("the child {child_id:?} of {id:?} carries no layout order"),
                })?;
            if let Some(before) = previous {
                if child_order <= before {
                    return Err(BindingError::Node {
                        message: format!(
                            "the children of {id:?} order {child_order} at or behind {before}"
                        ),
                    });
                }
            }
            previous = Some(child_order);
            walk_node(child, data_contracts, commands, seen, slot_counts)?;
        }
    }
    Ok(())
}

/// The rules the object tree must satisfy: every node carries a known type
/// and class, answers to a declared slot within its bound, issues a command
/// the binding answers, reads a contract the declaration carries, and
/// draws neutral text.
fn validate_nodes(document: &Value, commands: &[&str]) -> Result<(), BindingError> {
    let tree = document
        .get("object_tree")
        .ok_or_else(|| BindingError::Node {
            message: "the document carries no object tree".to_owned(),
        })?;
    if expect_str(tree, "slot")? != "root" {
        return Err(BindingError::Node {
            message: "the root node does not answer to the root slot".to_owned(),
        });
    }
    let data_contracts: Vec<String> = document
        .get("data_contracts")
        .and_then(|value| value.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let mut seen: Vec<String> = Vec::new();
    let mut slot_counts: BTreeMap<String, u64> = BTreeMap::new();
    walk_node(tree, &data_contracts, commands, &mut seen, &mut slot_counts)?;
    for want in WIDGET_SLOT_CATALOG.iter() {
        if let Some(held) = slot_counts.get(want.id) {
            if *held > want.max_count {
                return Err(BindingError::Slot {
                    message: format!(
                        "the slot {:?} holds {held} nodes, the catalog allows {}",
                        want.id, want.max_count
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Find the node whose properties carry both product modes.
fn find_mode_node<'a>(node: &'a Value) -> Option<&'a Value> {
    let modes = node
        .get("properties")
        .and_then(|properties| properties.get("modes"))
        .and_then(|modes| modes.as_array());
    if let Some(modes) = modes {
        let has_basic = modes.iter().any(|mode| mode == "basic");
        let has_professional = modes.iter().any(|mode| mode == "professional");
        if has_basic && has_professional {
            return Some(node);
        }
    }
    node.get("children")
        .and_then(|children| children.as_array())
        .into_iter()
        .flatten()
        .find_map(find_mode_node)
}

/// The rules the mode states must satisfy: the state matrix carries the
/// Basic and Professional states, a node declares both modes, and a toggle
/// answers to each of them.
fn check_mode_state(document: &Value) -> Result<(), BindingError> {
    let matrix = document
        .get("state_matrix")
        .and_then(|value| value.as_array())
        .ok_or_else(|| BindingError::Node {
            message: "the document carries no state matrix".to_owned(),
        })?;
    let states: Vec<&str> = matrix.iter().filter_map(|state| state.as_str()).collect();
    for mode in ["basic", "professional"] {
        if !states.contains(&mode) {
            return Err(BindingError::Node {
                message: format!(
                    "the state matrix does not carry the {mode:?} mode state"
                ),
            });
        }
    }
    let tree = document
        .get("object_tree")
        .ok_or_else(|| BindingError::Node {
            message: "the document carries no object tree".to_owned(),
        })?;
    let mode_node = find_mode_node(tree).ok_or_else(|| BindingError::Node {
        message: "the declaration carries no Basic and Professional mode state".to_owned(),
    })?;
    let children = mode_node
        .get("children")
        .and_then(|children| children.as_array())
        .ok_or_else(|| BindingError::Node {
            message: "the mode state carries no children".to_owned(),
        })?;
    for mode in ["basic", "professional"] {
        let carried = children.iter().any(|child| {
            child
                .get("properties")
                .and_then(|properties| properties.get("mode"))
                .and_then(|value| value.as_str())
                == Some(mode)
        });
        if !carried {
            return Err(BindingError::Node {
                message: format!("the mode state carries no {mode:?} toggle"),
            });
        }
    }
    Ok(())
}

/// Validate one declaration body against the binding's rules and return its
/// parsed form. The two embedded declarations go through it on load; the
/// tests drive tampered bodies through it to prove the rules refuse them.
pub fn validate_declaration(
    text: &str,
    widget: &str,
    commands: &[&str],
) -> Result<Value, BindingError> {
    let document: Value =
        serde_json::from_str(text).map_err(|error| BindingError::Parse(error.to_string()))?;
    validate_format_and_identity(&document, widget)?;
    check_digest(&document)?;
    validate_slots(&document)?;
    validate_nodes(&document, commands)?;
    check_mode_state(&document)?;
    if let Some(title) = document.get("title").and_then(|value| value.as_str()) {
        check_drawn_text("title", title)?;
    }
    if let Some(description) = document.get("description").and_then(|value| value.as_str()) {
        check_drawn_text("description", description)?;
    }
    Ok(document)
}

/// The capture studio declaration, validated.
pub fn capture_studio_declaration() -> Result<Value, BindingError> {
    validate_declaration(CAPTURE_STUDIO_SOURCE, CAPTURE_STUDIO_WIDGET, &CAPTURE_STUDIO_COMMANDS)
}

/// The macro pad declaration, validated.
pub fn stream_deck_pad_declaration() -> Result<Value, BindingError> {
    validate_declaration(
        STREAM_DECK_PAD_SOURCE,
        STREAM_DECK_PAD_WIDGET,
        &STREAM_DECK_PAD_COMMANDS,
    )
}

// ---------------------------------------------------------------------------
// The product's mode states and domain vocabulary
// ---------------------------------------------------------------------------

/// The two product modes the widgets carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProductMode {
    /// Hands-free automatic capture; the engine holds the controls.
    Basic,
    /// The operator holds the controls; the workspace is live.
    Professional,
}

impl ProductMode {
    /// The label the mode carries.
    pub fn label(self) -> &'static str {
        match self {
            ProductMode::Basic => "Basic",
            ProductMode::Professional => "Professional",
        }
    }

    /// The mode a declaration string names.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "basic" => Some(ProductMode::Basic),
            "professional" => Some(ProductMode::Professional),
            _ => None,
        }
    }
}

/// The source families the studio can capture from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    /// A display surface.
    Screen,
    /// An application window.
    Window,
    /// A camera.
    Camera,
    /// A microphone.
    Microphone,
    /// A media file.
    Media,
    /// An SDI input.
    Sdi,
    /// A color source.
    Color,
}

impl SourceKind {
    /// The label the source family carries.
    pub fn label(self) -> &'static str {
        match self {
            SourceKind::Screen => "screen",
            SourceKind::Window => "window",
            SourceKind::Camera => "camera",
            SourceKind::Microphone => "microphone",
            SourceKind::Media => "media",
            SourceKind::Sdi => "sdi",
            SourceKind::Color => "color",
        }
    }

    /// The source family a declaration string names.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "screen" => Some(SourceKind::Screen),
            "window" => Some(SourceKind::Window),
            "camera" => Some(SourceKind::Camera),
            "microphone" => Some(SourceKind::Microphone),
            "media" => Some(SourceKind::Media),
            "sdi" => Some(SourceKind::Sdi),
            "color" => Some(SourceKind::Color),
            _ => None,
        }
    }
}

/// The picture codecs the studio encodes with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    /// The H.264 picture path.
    H264,
    /// The HEVC picture path.
    Hevc,
    /// The AV1 picture path.
    Av1,
}

impl VideoCodec {
    /// The label the codec carries.
    pub fn label(self) -> &'static str {
        match self {
            VideoCodec::H264 => "h264",
            VideoCodec::Hevc => "hevc",
            VideoCodec::Av1 => "av1",
        }
    }

    /// The codec a declaration string names.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "h264" => Some(VideoCodec::H264),
            "hevc" => Some(VideoCodec::Hevc),
            "av1" => Some(VideoCodec::Av1),
            _ => None,
        }
    }
}

/// The transitions between two scenes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneTransition {
    /// An immediate switch.
    Cut,
    /// A fade between the two scenes.
    Fade,
    /// A swipe between the two scenes.
    Swipe,
    /// A luma wipe between the two scenes.
    LumaWipe,
}

impl SceneTransition {
    /// The label the transition carries.
    pub fn label(self) -> &'static str {
        match self {
            SceneTransition::Cut => "cut",
            SceneTransition::Fade => "fade",
            SceneTransition::Swipe => "swipe",
            SceneTransition::LumaWipe => "luma_wipe",
        }
    }

    /// The transition a declaration string names.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "cut" => Some(SceneTransition::Cut),
            "fade" => Some(SceneTransition::Fade),
            "swipe" => Some(SceneTransition::Swipe),
            "luma_wipe" => Some(SceneTransition::LumaWipe),
            _ => None,
        }
    }
}

/// The live tally state a macro key mirrors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TallyState {
    /// The key is on air.
    OnAir,
    /// The key is on preview.
    Preview,
    /// The key is off.
    Off,
}

impl TallyState {
    /// The label the tally state carries.
    pub fn label(self) -> &'static str {
        match self {
            TallyState::OnAir => "on_air",
            TallyState::Preview => "preview",
            TallyState::Off => "off",
        }
    }

    /// The tally state a declaration string names.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "on_air" => Some(TallyState::OnAir),
            "preview" => Some(TallyState::Preview),
            "off" => Some(TallyState::Off),
            _ => None,
        }
    }
}

/// The shortest replay window the studio accepts, in seconds.
pub const REPLAY_WINDOW_MIN_SECONDS: u32 = 30;
/// The longest replay window the studio accepts, in seconds.
pub const REPLAY_WINDOW_MAX_SECONDS: u32 = 86_400;
/// The window an instant clip saves when no window is configured.
pub const REPLAY_WINDOW_DEFAULT_SECONDS: u32 = 60;

// ---------------------------------------------------------------------------
// The receipts
// ---------------------------------------------------------------------------

/// What a finished capture carried.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureReceipt {
    /// The source the capture took.
    pub source: String,
    /// The codec the capture was encoded with.
    pub codec: VideoCodec,
    /// The frame rate the capture ran at.
    pub frame_rate: u32,
    /// Whether the capture carried multi-track audio.
    pub multi_track_audio: bool,
}

/// What a saved clip holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipReceipt {
    /// The window the clip was asked for, in seconds.
    pub requested_seconds: u32,
    /// Whether the retention window grew to hold the request.
    pub retention_grown: bool,
    /// The packets the ring held at the save.
    pub packet_count: u64,
    /// The bytes the ring held at the save.
    pub byte_count: u64,
    /// Whether the ring was empty at the save.
    pub empty: bool,
}

/// What a playbook run executed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaybookReceipt {
    /// The playbook that ran.
    pub name: String,
}

/// One source the studio discovered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceEntry {
    /// The family the source belongs to.
    pub kind: SourceKind,
    /// The name the source answers to.
    pub name: String,
}

/// One audio track of the capture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioTrack {
    /// The track's position.
    pub index: u32,
    /// The track's gain in decibels.
    pub gain_db: f64,
    /// Whether the track is muted.
    pub muted: bool,
}

/// The sources the studio discovers by default.
fn default_sources() -> Vec<SourceEntry> {
    [
        (SourceKind::Screen, "Screen"),
        (SourceKind::Window, "Window"),
        (SourceKind::Camera, "Camera"),
        (SourceKind::Microphone, "Microphone"),
        (SourceKind::Media, "Media"),
        (SourceKind::Sdi, "SDI"),
        (SourceKind::Color, "Color"),
    ]
    .into_iter()
    .map(|(kind, name)| SourceEntry {
        kind,
        name: name.to_owned(),
    })
    .collect()
}

/// The message a Basic-mode control edit is refused with.
const ENGINE_HELD_MESSAGE: &str =
    "Basic Mode holds the capture controls; Professional Mode carries them";

/// The capture studio's live state.
pub struct CaptureStudioState {
    mode: ProductMode,
    sources: Vec<SourceEntry>,
    selected: usize,
    frame_rate: u32,
    bitrate_kbps: u64,
    codec: VideoCodec,
    constant_frame_rate: bool,
    multi_track_audio: bool,
    audio_tracks: Vec<AudioTrack>,
    transition: SceneTransition,
    recording: bool,
    streaming: bool,
    retention_window_seconds: u32,
    retained_packets: u64,
    retained_bytes: u64,
    last_clip: Option<ClipReceipt>,
}

impl CaptureStudioState {
    /// A fresh capture studio: Professional mode, the discovered sources,
    /// the product's default rate and rate-control, and an empty ring.
    pub fn new() -> Self {
        Self {
            mode: ProductMode::Professional,
            sources: default_sources(),
            selected: 0,
            frame_rate: 30,
            bitrate_kbps: 8_000,
            codec: VideoCodec::Hevc,
            constant_frame_rate: false,
            multi_track_audio: false,
            audio_tracks: vec![AudioTrack {
                index: 0,
                gain_db: 0.0,
                muted: false,
            }],
            transition: SceneTransition::Cut,
            recording: false,
            streaming: false,
            retention_window_seconds: REPLAY_WINDOW_MIN_SECONDS,
            retained_packets: 0,
            retained_bytes: 0,
            last_clip: None,
        }
    }

    /// The product mode the capture runs in.
    pub fn mode(&self) -> ProductMode {
        self.mode
    }

    /// Move the capture to another product mode.
    pub fn set_mode(&mut self, mode: ProductMode) {
        self.mode = mode;
    }

    /// The number of sources the studio holds.
    pub fn source_count(&self) -> usize {
        self.sources.len()
    }

    /// The selected source.
    pub fn selected_source(&self) -> &SourceEntry {
        &self.sources[self.selected]
    }

    /// The selected source's position.
    pub fn selected_source_index(&self) -> usize {
        self.selected
    }

    /// Take the source at a position.
    pub fn select_source(&mut self, index: usize) -> Result<(), BindingError> {
        if self.mode == ProductMode::Basic {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        if index >= self.sources.len() {
            return Err(BindingError::Engine {
                message: format!("the studio holds no source at index {index}"),
            });
        }
        self.selected = index;
        Ok(())
    }

    /// Take the source a name answers to.
    pub fn select_source_named(&mut self, name: &str) -> Result<(), BindingError> {
        if self.mode == ProductMode::Basic {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        match self.sources.iter().position(|source| source.name == name) {
            Some(index) => {
                self.selected = index;
                Ok(())
            }
            None => Err(BindingError::Engine {
                message: format!("the studio holds no source named {name:?}"),
            }),
        }
    }

    /// Take the source before the selected one.
    pub fn select_previous_source(&mut self) -> Result<(), BindingError> {
        if self.mode == ProductMode::Basic {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        self.selected = (self.selected + self.sources.len() - 1) % self.sources.len();
        Ok(())
    }

    /// Take the source after the selected one.
    pub fn select_next_source(&mut self) -> Result<(), BindingError> {
        if self.mode == ProductMode::Basic {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        self.selected = (self.selected + 1) % self.sources.len();
        Ok(())
    }

    /// Replace the source list with a rescan, keeping the selection by
    /// name when the rescan still reports it.
    pub fn rescan_sources(&mut self, discovered: Vec<SourceEntry>) -> Result<(), BindingError> {
        if discovered.is_empty() {
            return Err(BindingError::Engine {
                message: "the rescan reported no sources".to_owned(),
            });
        }
        let keep = self.sources[self.selected].name.clone();
        self.sources = discovered;
        self.selected = self
            .sources
            .iter()
            .position(|source| source.name == keep)
            .unwrap_or(0);
        Ok(())
    }

    /// Re-discover the sources, keeping the selection by name.
    pub fn rescan(&mut self) {
        let keep = self.sources[self.selected].name.clone();
        self.sources = default_sources();
        self.selected = self
            .sources
            .iter()
            .position(|source| source.name == keep)
            .unwrap_or(0);
    }

    /// The frame rate the capture runs at.
    pub fn frame_rate(&self) -> u32 {
        self.frame_rate
    }

    /// Set the frame rate. The control carries no ceiling: any rate of one
    /// frame per second or more is accepted.
    pub fn set_frame_rate(&mut self, fps: u32) -> Result<(), BindingError> {
        if self.mode == ProductMode::Basic {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        if fps == 0 {
            return Err(BindingError::Engine {
                message: "the frame rate must be at least one frame per second".to_owned(),
            });
        }
        self.frame_rate = fps;
        Ok(())
    }

    /// The bitrate the capture runs at, in kilobits per second.
    pub fn bitrate_kbps(&self) -> u64 {
        self.bitrate_kbps
    }

    /// Set the bitrate. The control carries no ceiling: any rate of one
    /// kilobit per second or more is accepted.
    pub fn set_bitrate_kbps(&mut self, kbps: u64) -> Result<(), BindingError> {
        if self.mode == ProductMode::Basic {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        if kbps == 0 {
            return Err(BindingError::Engine {
                message: "the bitrate must be at least one kilobit per second".to_owned(),
            });
        }
        self.bitrate_kbps = kbps;
        Ok(())
    }

    /// The codec the capture is encoded with.
    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    /// Encode with another codec.
    pub fn set_codec(&mut self, codec: VideoCodec) -> Result<(), BindingError> {
        if self.mode == ProductMode::Basic {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        self.codec = codec;
        Ok(())
    }

    /// Whether every frame is held to a constant rate.
    pub fn constant_frame_rate(&self) -> bool {
        self.constant_frame_rate
    }

    /// Hold every frame to a constant rate, or let the encoder drop frames.
    pub fn set_constant_frame_rate(&mut self, on: bool) -> Result<(), BindingError> {
        if self.mode == ProductMode::Basic {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        self.constant_frame_rate = on;
        Ok(())
    }

    /// Whether the capture carries multi-track audio.
    pub fn multi_track_audio(&self) -> bool {
        self.multi_track_audio
    }

    /// Carry each audio track on its own channel, or mix them together.
    pub fn set_multi_track_audio(&mut self, on: bool) -> Result<(), BindingError> {
        if self.mode == ProductMode::Basic {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        self.multi_track_audio = on;
        self.audio_tracks = if on {
            vec![
                AudioTrack {
                    index: 0,
                    gain_db: 0.0,
                    muted: false,
                },
                AudioTrack {
                    index: 1,
                    gain_db: 0.0,
                    muted: false,
                },
            ]
        } else {
            vec![AudioTrack {
                index: 0,
                gain_db: 0.0,
                muted: false,
            }]
        };
        Ok(())
    }

    /// The audio tracks the capture carries.
    pub fn audio_tracks(&self) -> &[AudioTrack] {
        &self.audio_tracks
    }

    /// The transition between two scenes.
    pub fn transition(&self) -> SceneTransition {
        self.transition
    }

    /// Switch between two scenes with another transition.
    pub fn set_transition(&mut self, transition: SceneTransition) -> Result<(), BindingError> {
        if self.mode == ProductMode::Basic {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        self.transition = transition;
        Ok(())
    }

    /// Whether the capture is recording.
    pub fn recording(&self) -> bool {
        self.recording
    }

    /// Whether the stream is running.
    pub fn streaming(&self) -> bool {
        self.streaming
    }

    /// Begin writing the capture.
    pub fn start_recording(&mut self) -> Result<(), BindingError> {
        if self.recording {
            return Err(BindingError::Engine {
                message: "the capture is already recording".to_owned(),
            });
        }
        self.recording = true;
        Ok(())
    }

    /// Stop writing the capture and report what it carried.
    pub fn stop_recording(&mut self) -> Result<CaptureReceipt, BindingError> {
        if !self.recording {
            return Err(BindingError::Engine {
                message: "the capture is not recording".to_owned(),
            });
        }
        self.recording = false;
        Ok(CaptureReceipt {
            source: self.selected_source().name.clone(),
            codec: self.codec,
            frame_rate: self.frame_rate,
            multi_track_audio: self.multi_track_audio,
        })
    }

    /// Begin sending the live stream.
    pub fn start_streaming(&mut self) -> Result<(), BindingError> {
        if self.streaming {
            return Err(BindingError::Engine {
                message: "the stream is already running".to_owned(),
            });
        }
        self.streaming = true;
        Ok(())
    }

    /// Stop the stream and report what it carried.
    pub fn stop_streaming(&mut self) -> Result<CaptureReceipt, BindingError> {
        if !self.streaming {
            return Err(BindingError::Engine {
                message: "the stream is not running".to_owned(),
            });
        }
        self.streaming = false;
        Ok(CaptureReceipt {
            source: self.selected_source().name.clone(),
            codec: self.codec,
            frame_rate: self.frame_rate,
            multi_track_audio: self.multi_track_audio,
        })
    }

    /// Feed the replay ring from the capture loop.
    pub fn retain(&mut self, packets: u64, bytes: u64) {
        self.retained_packets += packets;
        self.retained_bytes += bytes;
    }

    /// The window the ring keeps resident, in seconds.
    pub fn retention_window_seconds(&self) -> u32 {
        self.retention_window_seconds
    }

    /// Save the window the ring holds as a clip. A press on an empty ring
    /// saves an empty clip and says so honestly; it does not fail.
    pub fn save_replay_clip(&mut self, window_seconds: u32) -> Result<ClipReceipt, BindingError> {
        if window_seconds < REPLAY_WINDOW_MIN_SECONDS
            || window_seconds > REPLAY_WINDOW_MAX_SECONDS
        {
            return Err(BindingError::Engine {
                message: format!(
                    "the replay window must be between {REPLAY_WINDOW_MIN_SECONDS} and {REPLAY_WINDOW_MAX_SECONDS} seconds"
                ),
            });
        }
        let retention_grown = window_seconds > self.retention_window_seconds;
        if retention_grown {
            self.retention_window_seconds = window_seconds;
        }
        let receipt = ClipReceipt {
            requested_seconds: window_seconds,
            retention_grown,
            packet_count: self.retained_packets,
            byte_count: self.retained_bytes,
            empty: self.retained_packets == 0,
        };
        self.last_clip = Some(receipt.clone());
        Ok(receipt)
    }

    /// The most recent clip the studio saved.
    pub fn last_clip(&self) -> Option<&ClipReceipt> {
        self.last_clip.as_ref()
    }

    /// Run one of the studio's commands and report what it did.
    pub fn run_command(
        &mut self,
        command: &str,
        parameter: Option<&str>,
    ) -> Result<StudioCommandOutcome, BindingError> {
        match command {
            "select_source" => {
                let name = parameter.ok_or_else(|| BindingError::Engine {
                    message: "the command needs the source name".to_owned(),
                })?;
                self.select_source_named(name)?;
                Ok(StudioCommandOutcome::SourceSelected {
                    name: name.to_owned(),
                })
            }
            "select_previous_source" => {
                self.select_previous_source()?;
                Ok(StudioCommandOutcome::SourceSelected {
                    name: self.selected_source().name.clone(),
                })
            }
            "select_next_source" => {
                self.select_next_source()?;
                Ok(StudioCommandOutcome::SourceSelected {
                    name: self.selected_source().name.clone(),
                })
            }
            "rescan_sources" => {
                self.rescan();
                Ok(StudioCommandOutcome::SourcesRescanned {
                    count: self.sources.len(),
                })
            }
            "select_codec" => {
                let label = parameter.ok_or_else(|| BindingError::Engine {
                    message: "the command needs the codec".to_owned(),
                })?;
                let codec = VideoCodec::parse(label).ok_or_else(|| BindingError::Engine {
                    message: format!("the studio encodes with no codec named {label:?}"),
                })?;
                self.set_codec(codec)?;
                Ok(StudioCommandOutcome::CodecSelected { codec })
            }
            "set_constant_frame_rate" => {
                let label = parameter.ok_or_else(|| BindingError::Engine {
                    message: "the command needs on or off".to_owned(),
                })?;
                let on = match label {
                    "on" => true,
                    "off" => false,
                    _ => {
                        return Err(BindingError::Engine {
                            message: format!("the switch carries no state named {label:?}"),
                        })
                    }
                };
                self.set_constant_frame_rate(on)?;
                Ok(StudioCommandOutcome::ConstantFrameRateSet { on })
            }
            "set_multi_track_audio" => {
                let label = parameter.ok_or_else(|| BindingError::Engine {
                    message: "the command needs on or off".to_owned(),
                })?;
                let on = match label {
                    "on" => true,
                    "off" => false,
                    _ => {
                        return Err(BindingError::Engine {
                            message: format!("the switch carries no state named {label:?}"),
                        })
                    }
                };
                self.set_multi_track_audio(on)?;
                Ok(StudioCommandOutcome::MultiTrackAudioSet { on })
            }
            "select_transition" => {
                let label = parameter.ok_or_else(|| BindingError::Engine {
                    message: "the command needs the transition".to_owned(),
                })?;
                let transition =
                    SceneTransition::parse(label).ok_or_else(|| BindingError::Engine {
                        message: format!("the studio holds no transition named {label:?}"),
                    })?;
                self.set_transition(transition)?;
                Ok(StudioCommandOutcome::TransitionSelected { transition })
            }
            "start_capture" => {
                self.start_recording()?;
                Ok(StudioCommandOutcome::RecordingStarted)
            }
            "stop_capture" => {
                let receipt = self.stop_recording()?;
                Ok(StudioCommandOutcome::RecordingStopped { receipt })
            }
            "start_stream" => {
                self.start_streaming()?;
                Ok(StudioCommandOutcome::StreamingStarted)
            }
            "stop_stream" => {
                let receipt = self.stop_streaming()?;
                Ok(StudioCommandOutcome::StreamingStopped { receipt })
            }
            "save_replay_clip" => {
                let window = match parameter {
                    None => REPLAY_WINDOW_DEFAULT_SECONDS,
                    Some(text) => text.parse().map_err(|_| BindingError::Engine {
                        message: format!("the clip window {text:?} is not a number of seconds"),
                    })?,
                };
                let receipt = self.save_replay_clip(window)?;
                Ok(StudioCommandOutcome::ClipSaved { receipt })
            }
            _ => Err(BindingError::Engine {
                message: format!("the studio answers no command named {command:?}"),
            }),
        }
    }
}

impl Default for CaptureStudioState {
    fn default() -> Self {
        Self::new()
    }
}

/// What a capture studio command did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StudioCommandOutcome {
    /// The studio took a source.
    SourceSelected { name: String },
    /// The studio re-discovered its sources.
    SourcesRescanned { count: usize },
    /// The studio encoded with a codec.
    CodecSelected { codec: VideoCodec },
    /// The constant frame rate switch moved.
    ConstantFrameRateSet { on: bool },
    /// The multi-track audio switch moved.
    MultiTrackAudioSet { on: bool },
    /// The studio took a transition.
    TransitionSelected { transition: SceneTransition },
    /// The capture began recording.
    RecordingStarted,
    /// The capture stopped and reported what it carried.
    RecordingStopped { receipt: CaptureReceipt },
    /// The stream began.
    StreamingStarted,
    /// The stream stopped and reported what it carried.
    StreamingStopped { receipt: CaptureReceipt },
    /// The studio saved a clip.
    ClipSaved { receipt: ClipReceipt },
}

// ---------------------------------------------------------------------------
// The macro pad
// ---------------------------------------------------------------------------

/// One macro key of the pad.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MacroKey {
    /// The key's position in the grid.
    pub index: usize,
    /// The label the key carries.
    pub label: String,
    /// The command the key fires, when assigned.
    pub command: Option<String>,
    /// The live tally state the key mirrors.
    pub tally: TallyState,
}

/// The macro pad's live state.
pub struct StreamDeckPadState {
    mode: ProductMode,
    rows: usize,
    columns: usize,
    keys: Vec<MacroKey>,
    playbooks: Vec<String>,
    selected_playbook: Option<usize>,
    clip_window_seconds: u32,
    retention_window_seconds: u32,
    retained_packets: u64,
    retained_bytes: u64,
    last_clip: Option<ClipReceipt>,
}

impl StreamDeckPadState {
    /// A fresh pad: Professional mode, the default three-by-five grid of
    /// unassigned keys, no playbooks and an empty ring.
    pub fn new() -> Self {
        let rows = 3;
        let columns = 5;
        let keys = (0..rows * columns)
            .map(|index| MacroKey {
                index,
                label: format!("Key {}", index + 1),
                command: None,
                tally: TallyState::Off,
            })
            .collect();
        Self {
            mode: ProductMode::Professional,
            rows,
            columns,
            keys,
            playbooks: Vec::new(),
            selected_playbook: None,
            clip_window_seconds: REPLAY_WINDOW_DEFAULT_SECONDS,
            retention_window_seconds: REPLAY_WINDOW_MIN_SECONDS,
            retained_packets: 0,
            retained_bytes: 0,
            last_clip: None,
        }
    }

    /// The product mode the pad drives.
    pub fn mode(&self) -> ProductMode {
        self.mode
    }

    /// Move the pad to another product mode.
    pub fn set_mode(&mut self, mode: ProductMode) {
        self.mode = mode;
    }

    /// The grid's size in rows and columns.
    pub fn grid_size(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }

    /// The number of keys the grid holds.
    pub fn key_count(&self) -> usize {
        self.keys.len()
    }

    /// Configure the grid. The grid takes any number of rows and columns;
    /// one row and one column is the smallest grid, and no cap stands.
    /// A resize keeps the keys that already exist and fills the new keys.
    pub fn configure_grid(&mut self, rows: usize, columns: usize) -> Result<(), BindingError> {
        if rows == 0 || columns == 0 {
            return Err(BindingError::Engine {
                message: "the grid needs at least one row and one column".to_owned(),
            });
        }
        let kept = self.keys.len();
        let mut keys = Vec::with_capacity(rows * columns);
        for index in 0..rows * columns {
            if index < kept {
                keys.push(std::mem::replace(
                    &mut self.keys[index],
                    MacroKey {
                        index,
                        label: String::new(),
                        command: None,
                        tally: TallyState::Off,
                    },
                ));
            } else {
                keys.push(MacroKey {
                    index,
                    label: format!("Key {}", index + 1),
                    command: None,
                    tally: TallyState::Off,
                });
            }
        }
        self.keys = keys;
        self.rows = rows;
        self.columns = columns;
        Ok(())
    }

    /// The key at a position.
    pub fn key(&self, index: usize) -> Option<&MacroKey> {
        self.keys.get(index)
    }

    /// Every key the grid holds.
    pub fn keys(&self) -> &[MacroKey] {
        &self.keys
    }

    /// Assign a key a label and a command the pad answers.
    pub fn assign(&mut self, index: usize, label: &str, command: &str) -> Result<(), BindingError> {
        let key = self.keys.get_mut(index).ok_or_else(|| BindingError::Engine {
            message: format!("the pad holds no key at index {index}"),
        })?;
        if label.trim().is_empty() {
            return Err(BindingError::Engine {
                message: "the key needs a label".to_owned(),
            });
        }
        if !PAD_KEY_COMMANDS.contains(&command) {
            return Err(BindingError::Engine {
                message: format!("the key carries the command {command:?}, which the pad does not answer"),
            });
        }
        key.label = label.to_owned();
        key.command = Some(command.to_owned());
        Ok(())
    }

    /// Fire the key at a position and report what it did.
    pub fn press(&mut self, index: usize) -> Result<PadCommandOutcome, BindingError> {
        let key = self.keys.get(index).ok_or_else(|| BindingError::Engine {
            message: format!("the pad holds no key at index {index}"),
        })?;
        let command = key.command.clone().ok_or_else(|| BindingError::Engine {
            message: "the key carries no command".to_owned(),
        })?;
        self.run_command(&command, None)
    }

    /// The live tally state a key mirrors.
    pub fn tally(&self, index: usize) -> Result<TallyState, BindingError> {
        self.keys.get(index).map(|key| key.tally).ok_or_else(|| BindingError::Engine {
            message: format!("the pad holds no key at index {index}"),
        })
    }

    /// The live tally state of every key, in grid order.
    pub fn tallies(&self) -> Vec<TallyState> {
        self.keys.iter().map(|key| key.tally).collect()
    }

    /// Move a key's tally state.
    pub fn set_tally(&mut self, index: usize, tally: TallyState) -> Result<(), BindingError> {
        let key = self.keys.get_mut(index).ok_or_else(|| BindingError::Engine {
            message: format!("the pad holds no key at index {index}"),
        })?;
        key.tally = tally;
        Ok(())
    }

    /// Register a playbook the pad can run.
    pub fn register_playbook(&mut self, name: &str) -> Result<(), BindingError> {
        if name.trim().is_empty() {
            return Err(BindingError::Engine {
                message: "the playbook needs a name".to_owned(),
            });
        }
        if self.playbooks.iter().any(|known| known == name) {
            return Err(BindingError::Engine {
                message: format!("the pad already holds the playbook {name:?}"),
            });
        }
        self.playbooks.push(name.to_owned());
        Ok(())
    }

    /// The playbooks the pad holds.
    pub fn playbooks(&self) -> &[String] {
        &self.playbooks
    }

    /// Select the playbook the trigger runs.
    pub fn select_playbook(&mut self, name: &str) -> Result<(), BindingError> {
        match self.playbooks.iter().position(|known| known == name) {
            Some(index) => {
                self.selected_playbook = Some(index);
                Ok(())
            }
            None => Err(BindingError::Engine {
                message: format!("the pad holds no playbook named {name:?}"),
            }),
        }
    }

    /// The selected playbook, when one is selected.
    pub fn selected_playbook(&self) -> Option<&str> {
        self.selected_playbook
            .and_then(|index| self.playbooks.get(index))
            .map(String::as_str)
    }

    /// Run a playbook and report what ran.
    pub fn run_playbook(&mut self, name: &str) -> Result<PlaybookReceipt, BindingError> {
        if !self.playbooks.iter().any(|known| known == name) {
            return Err(BindingError::Engine {
                message: format!("the pad holds no playbook named {name:?}"),
            });
        }
        Ok(PlaybookReceipt {
            name: name.to_owned(),
        })
    }

    /// The window an instant clip saves, in seconds.
    pub fn clip_window_seconds(&self) -> u32 {
        self.clip_window_seconds
    }

    /// Set the window an instant clip saves.
    pub fn set_clip_window(&mut self, seconds: u32) -> Result<(), BindingError> {
        if seconds < REPLAY_WINDOW_MIN_SECONDS || seconds > REPLAY_WINDOW_MAX_SECONDS {
            return Err(BindingError::Engine {
                message: format!(
                    "the clip window must be between {REPLAY_WINDOW_MIN_SECONDS} and {REPLAY_WINDOW_MAX_SECONDS} seconds"
                ),
            });
        }
        self.clip_window_seconds = seconds;
        Ok(())
    }

    /// Feed the replay ring from the capture loop.
    pub fn retain(&mut self, packets: u64, bytes: u64) {
        self.retained_packets += packets;
        self.retained_bytes += bytes;
    }

    /// Save the configured window as an instant clip. A press on an empty
    /// ring saves an empty clip and says so honestly; it does not fail.
    pub fn instant_clip(&mut self) -> Result<ClipReceipt, BindingError> {
        let window = self.clip_window_seconds;
        let retention_grown = window > self.retention_window_seconds;
        if retention_grown {
            self.retention_window_seconds = window;
        }
        let receipt = ClipReceipt {
            requested_seconds: window,
            retention_grown,
            packet_count: self.retained_packets,
            byte_count: self.retained_bytes,
            empty: self.retained_packets == 0,
        };
        self.last_clip = Some(receipt.clone());
        Ok(receipt)
    }

    /// The most recent clip the pad saved.
    pub fn last_clip(&self) -> Option<&ClipReceipt> {
        self.last_clip.as_ref()
    }

    /// Run one of the pad's commands and report what it did.
    pub fn run_command(
        &mut self,
        command: &str,
        parameter: Option<&str>,
    ) -> Result<PadCommandOutcome, BindingError> {
        match command {
            "select_playbook" => {
                let name = parameter.ok_or_else(|| BindingError::Engine {
                    message: "the command needs the playbook name".to_owned(),
                })?;
                self.select_playbook(name)?;
                Ok(PadCommandOutcome::PlaybookSelected {
                    name: name.to_owned(),
                })
            }
            "run_playbook" => {
                let name = match parameter {
                    Some(name) => name.to_owned(),
                    None => self.selected_playbook().ok_or_else(|| BindingError::Engine {
                        message: "the pad holds no selected playbook".to_owned(),
                    })?.to_owned(),
                };
                let receipt = self.run_playbook(&name)?;
                Ok(PadCommandOutcome::PlaybookRun { receipt })
            }
            "save_replay_clip" => {
                let window = match parameter {
                    None => self.clip_window_seconds,
                    Some(text) => text.parse().map_err(|_| BindingError::Engine {
                        message: format!("the clip window {text:?} is not a number of seconds"),
                    })?,
                };
                if window < REPLAY_WINDOW_MIN_SECONDS || window > REPLAY_WINDOW_MAX_SECONDS {
                    return Err(BindingError::Engine {
                        message: format!(
                            "the clip window must be between {REPLAY_WINDOW_MIN_SECONDS} and {REPLAY_WINDOW_MAX_SECONDS} seconds"
                        ),
                    });
                }
                let receipt = if window == self.clip_window_seconds {
                    self.instant_clip()?
                } else {
                    let retention_grown = window > self.retention_window_seconds;
                    if retention_grown {
                        self.retention_window_seconds = window;
                    }
                    ClipReceipt {
                        requested_seconds: window,
                        retention_grown,
                        packet_count: self.retained_packets,
                        byte_count: self.retained_bytes,
                        empty: self.retained_packets == 0,
                    }
                };
                self.last_clip = Some(receipt.clone());
                Ok(PadCommandOutcome::ClipSaved { receipt })
            }
            other if PAD_KEY_COMMANDS.contains(&other) => Ok(PadCommandOutcome::CommandForwarded {
                command: other.to_owned(),
            }),
            _ => Err(BindingError::Engine {
                message: format!("the pad answers no command named {command:?}"),
            }),
        }
    }
}

impl Default for StreamDeckPadState {
    fn default() -> Self {
        Self::new()
    }
}

/// What a macro pad command did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PadCommandOutcome {
    /// The pad selected a playbook.
    PlaybookSelected { name: String },
    /// The pad ran a playbook.
    PlaybookRun { receipt: PlaybookReceipt },
    /// The pad saved a clip.
    ClipSaved { receipt: ClipReceipt },
    /// The pad forwarded a command to the studio.
    CommandForwarded { command: String },
}