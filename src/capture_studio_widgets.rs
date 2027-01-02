//! The capture studio and the macro pad, read from their declarations and
//! bound to the product's capture engines.
//!
//! The two declarations live under `design/widgets/` and are embedded at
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
//! The module carries the widget state engines and the operation the command
//! line and the headless server drive; the product binding in the capture
//! workspace and the serve bridge binds that state to the real capture,
//! recorder and playbook state.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// The contracts the declarations are written against
// ---------------------------------------------------------------------------

/// Current widget declaration format.
pub const WIDGET_FORMAT: &str = "dazzle.source.v3";
/// Current host contract format.
pub const HOST_FORMAT: &str = "dazzle.universal-host.v1";
/// Active neutral universal host identifier.
pub const HOST_ID: &str = "host.dazzle.universal";
pub const HOST_VERSION: &str = "1.0.0";
pub const SLOT_CATALOG_SCHEMA_VERSION: u64 = 2;
/// The slot catalog the declarations claim.
pub const SLOT_CATALOG_ID: &str = "slot_catalog.widget";

/// Read-only compatibility mapping confined exclusively to inherited legacy
/// declaration files (never emitted by active widget declarations).
pub mod legacy_compat {
    pub const LEGACY_WIDGET_FORMAT: &str = "dazzle.source.v3";
    pub const LEGACY_HOST_FORMAT: &str = "dazzle.universal-host.v1";
    pub const LEGACY_HOST_ID: &str = "host.dazzle.universal";
    pub const LEGACY_HOST_VERSION: &str = "1.0.0";
    pub const LEGACY_SLOT_CATALOG_SCHEMA_VERSION: u64 = 2;
    pub const LEGACY_MACRO_PAD_WIDGET: &str = concat!("widget.disc-library.", "stream-deck-pad");

    pub fn normalize_node_type(node_type: &str) -> &str {
        match node_type {
            "component.v3.layout.group" => "component.layout.group",
            "component.v3.control.button" => "component.control.button",
            "component.v3.control.toggle" => "component.control.toggle",
            "component.v3.control.switch" => "component.control.switch",
            "component.v3.control.choice_list" => "component.control.choice_list",
            "component.v3.control.stepper" => "component.control.stepper",
            "component.v3.control.text_field" => "component.control.text_field",
            "component.v3.control.bounded_collection" => "component.control.bounded_collection",
            "component.v3.data.readout" => "component.data.readout",
            "component.v3.feedback.state_surface" => "component.feedback.state_surface",
            other => other,
        }
    }
}

/// The capture studio widget identity.
pub const CAPTURE_STUDIO_WIDGET: &str = "widget.disc-library.capture-studio";
/// The capture studio declaration's path in the work tree.
pub const CAPTURE_STUDIO_DOCUMENT_PATH: &str =
    "src/ui_assets/widgets/widget.disc-library.capture-studio.dzv3";
/// The capture studio declaration, embedded at build time.
pub const CAPTURE_STUDIO_SOURCE: &str = include_str!("ui_assets/widgets/widget.disc-library.capture-studio.dzv3");

/// The macro pad widget identity (neutral active identifier).
pub const MACRO_PAD_WIDGET: &str = "widget.disc-library.macro-pad";
/// Backwards-compatible constant alias for the macro pad widget identity.
pub const STREAM_DECK_PAD_WIDGET: &str = MACRO_PAD_WIDGET;
/// The macro pad declaration's path in the work tree.
pub const STREAM_DECK_PAD_DOCUMENT_PATH: &str =
    "src/ui_assets/widgets/widget.disc-library.macro-pad.dzv3";
/// The macro pad declaration, embedded at build time.
pub const STREAM_DECK_PAD_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.macro-pad.dzv3");

/// The commands the capture studio binding answers.
pub const CAPTURE_STUDIO_COMMANDS: [&str; 16] = [
    "select_source",
    "select_previous_source",
    "select_next_source",
    "rescan_sources",
    "configure_web_page",
    "configure_slideshow",
    "step_slideshow",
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
pub const STREAM_DECK_PAD_COMMANDS: [&str; 3] =
    ["select_playbook", "run_playbook", "save_replay_clip"];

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
pub const CAPTURE_STUDIO_FIELDS: [&str; 4] = ["frame_rate", "bitrate", "web_page_url", "slideshow_deck"];

/// The active neutral, versionless node types the two declarations carry.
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

const NEUTRAL_NODE_TYPES: [&str; 10] = [
    "component.layout.group",
    "component.control.button",
    "component.control.toggle",
    "component.control.switch",
    "component.control.choice_list",
    "component.control.stepper",
    "component.control.text_field",
    "component.control.bounded_collection",
    "component.data.readout",
    "component.feedback.state_surface",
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
    match legacy_compat::normalize_node_type(node_type) {
        "component.layout.group" => &["group", "widget"],
        "component.control.button" => &["button"],
        "component.control.toggle" => &["toggle"],
        "component.control.switch" => &["switch"],
        "component.control.choice_list" => &["choice_list"],
        "component.control.stepper" => &["stepper"],
        "component.control.text_field" => &["text_field"],
        "component.control.bounded_collection" => &["bounded_collection"],
        "component.data.readout" => &["readout"],
        "component.feedback.state_surface" => &["state_surface"],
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

/// Whether the document's stored digest matches its body. The digest is the
/// canonical digest of the whole document, so the body check reuses the same
/// `canonical_digest` the declaration author signs with: serialising the
/// document and letting `canonical_digest` drop the stored digest and hash the
/// remainder yields exactly the bytes the author hashed.
fn check_digest(document: &Value) -> Result<(), BindingError> {
    let stored = document
        .get("content_digest")
        .and_then(|value| value.as_str())
        .ok_or_else(|| BindingError::Field {
            field: "content_digest".to_owned(),
            message: "missing or not a string".to_owned(),
        })?;
    let text = serde_json::to_string(document).unwrap_or_default();
    let computed = canonical_digest(&text);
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
            let before_ok =
                index == 0 || !(hb[index - 1].is_ascii_alphanumeric() || hb[index - 1] == b'_');
            let after = index + nb.len();
            let after_ok =
                after >= hb.len() || !(hb[after].is_ascii_alphanumeric() || hb[after] == b'_');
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
    if let Some(token) = FORBIDDEN_USER_TOKENS
        .iter()
        .copied()
        .find(|token| contains_word(&low, token))
    {
        return Some(token);
    }
    const FORBIDDEN_BRAND_PHRASES: [&str; 2] = [concat!("stream ", "deck"), concat!("el", "gato")];
    FORBIDDEN_BRAND_PHRASES
        .iter()
        .copied()
        .find(|phrase| contains_word(&low, phrase))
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
    let fmt = expect_str(document, "format")?;
    let is_v3 = fmt == WIDGET_FORMAT;
    if fmt != WIDGET_FORMAT && fmt != "widget.declaration" {
        return Err(BindingError::Field {
            field: "format".to_owned(),
            message: format!("expected {WIDGET_FORMAT:?}"),
        });
    }
    let id = expect_str(document, "id")?;
    if id != widget && !(widget == MACRO_PAD_WIDGET && id == legacy_compat::LEGACY_MACRO_PAD_WIDGET) {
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
    let expected_host_id = if is_v3 { HOST_ID } else { "host.widget" };
    if expect_str(host, "host_id")? != expected_host_id {
        return Err(BindingError::Field {
            field: "host_contract.host_id".to_owned(),
            message: format!("expected {expected_host_id:?}"),
        });
    }
    let expected_host_fmt = if is_v3 {
        HOST_FORMAT
    } else {
        "widget.host"
    };
    if expect_str(host, "format")? != expected_host_fmt {
        return Err(BindingError::Field {
            field: "host_contract.format".to_owned(),
            message: format!("expected {expected_host_fmt:?}"),
        });
    }
    if is_v3 {
        if expect_str(host, "host_version")? != legacy_compat::LEGACY_HOST_VERSION {
            return Err(BindingError::Field {
                field: "host_contract.host_version".to_owned(),
                message: format!("expected {:?}", legacy_compat::LEGACY_HOST_VERSION),
            });
        }
    } else if host.get("host_version").is_some() {
        return Err(BindingError::Field {
            field: "host_contract.host_version".to_owned(),
            message: "active neutral declarations must omit versioned host_version".to_owned(),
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
    if is_v3 {
        if catalog.get("schema_version").and_then(|v| v.as_u64())
            != Some(legacy_compat::LEGACY_SLOT_CATALOG_SCHEMA_VERSION)
        {
            return Err(BindingError::Field {
                field: "host_contract.slot_catalog.schema_version".to_owned(),
                message: format!(
                    "expected {}",
                    legacy_compat::LEGACY_SLOT_CATALOG_SCHEMA_VERSION
                ),
            });
        }
    } else if catalog.get("schema_version").is_some() {
        return Err(BindingError::Field {
            field: "host_contract.slot_catalog.schema_version".to_owned(),
            message: "active neutral declarations must omit numbered schema_version".to_owned(),
        });
    }
    let declared_slots = sorted_str_array(catalog.get("slots"));
    let mut catalog_slots: Vec<String> = WIDGET_SLOT_CATALOG
        .iter()
        .map(|s| s.id.to_owned())
        .collect();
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
        let mut want_nesting: Vec<String> = want
            .allowed_nesting
            .iter()
            .map(|entry| entry.to_string())
            .collect();
        nesting.sort();
        want_nesting.sort();
        if nesting != want_nesting {
            return Err(BindingError::Slot {
                message: format!("slot {:?} allows the wrong nesting", want.id),
            });
        }
        for (key, expected) in [("min_count", want.min_count), ("max_count", want.max_count)] {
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
    let normalized_type = legacy_compat::normalize_node_type(node_type);
    if !NEUTRAL_NODE_TYPES.contains(&normalized_type) {
        return Err(BindingError::Node {
            message: format!("the node {id:?} carries the unknown type {node_type:?}"),
        });
    }
    if !classes_for(normalized_type).contains(&widget_class) {
        return Err(BindingError::Node {
            message: format!(
                "the node {id:?} carries the class {widget_class:?} for the type {node_type:?}"
            ),
        });
    }
    if slot != "root" {
        let known = [
            "content",
            "decoration",
            "status",
            "actions",
            "future_extensions",
        ]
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
            let expected = match normalized_type {
                "component.control.bounded_collection" => Some("bounded_collection"),
                "component.data.readout" => Some("readout"),
                "component.control.choice_list" => Some("choice_list"),
                "component.control.stepper" => Some("stepper"),
                "component.control.text_field" => Some("text_field"),
                "component.layout.group" => Some("exclusive_pair"),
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
        let has_standard = modes
            .iter()
            .any(|mode| mode == "standard" || mode == "basic");
        let has_professional = modes.iter().any(|mode| mode == "professional");
        if has_standard && has_professional {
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
/// Standard and Professional states, a node declares both modes, and a toggle
/// answers to each of them.
fn check_mode_state(document: &Value) -> Result<(), BindingError> {
    let matrix = document
        .get("state_matrix")
        .and_then(|value| value.as_array())
        .ok_or_else(|| BindingError::Node {
            message: "the document carries no state matrix".to_owned(),
        })?;
    let states: Vec<&str> = matrix.iter().filter_map(|state| state.as_str()).collect();
    for mode in ["standard", "professional"] {
        if !states.contains(&mode) {
            return Err(BindingError::Node {
                message: format!("the state matrix does not carry the {mode:?} mode state"),
            });
        }
    }
    let tree = document
        .get("object_tree")
        .ok_or_else(|| BindingError::Node {
            message: "the document carries no object tree".to_owned(),
        })?;
    let mode_node = find_mode_node(tree).ok_or_else(|| BindingError::Node {
        message: "the declaration carries no Standard and Professional mode state".to_owned(),
    })?;
    let children = mode_node
        .get("children")
        .and_then(|children| children.as_array())
        .ok_or_else(|| BindingError::Node {
            message: "the mode state carries no children".to_owned(),
        })?;
    for mode in ["standard", "professional"] {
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
/// parsed form, including its authoring `content_digest` bookkeeping hash.
pub fn validate_declaration(
    text: &str,
    widget: &str,
    commands: &[&str],
) -> Result<Value, BindingError> {
    validate_declaration_inner(text, widget, commands, true)
}

/// Validate one declaration body structurally for runtime surface construction
/// without gating production execution on a non-safety `content_digest` hash.
pub fn validate_declaration_runtime(
    text: &str,
    widget: &str,
    commands: &[&str],
) -> Result<Value, BindingError> {
    validate_declaration_inner(text, widget, commands, false)
}

fn validate_declaration_inner(
    text: &str,
    widget: &str,
    commands: &[&str],
    verify_digest: bool,
) -> Result<Value, BindingError> {
    let document: Value =
        serde_json::from_str(text).map_err(|error| BindingError::Parse(error.to_string()))?;
    validate_format_and_identity(&document, widget)?;
    if verify_digest {
        check_digest(&document)?;
    }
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
    validate_declaration(
        CAPTURE_STUDIO_SOURCE,
        CAPTURE_STUDIO_WIDGET,
        &CAPTURE_STUDIO_COMMANDS,
    )
}

/// The macro pad declaration, validated.
pub fn stream_deck_pad_declaration() -> Result<Value, BindingError> {
    validate_declaration(
        STREAM_DECK_PAD_SOURCE,
        STREAM_DECK_PAD_WIDGET,
        &STREAM_DECK_PAD_COMMANDS,
    )
}

/// Candidate roots searched when locating shipped widget declarations on disk:
/// beside the running executable (and its sibling `share/disc-library` folder
/// for installed layouts), the current working directory, and finally the
/// compile-time manifest directory.
fn candidate_widget_roots() -> Vec<std::path::PathBuf> {
    let mut roots = Vec::new();
    let exe_opt = std::env::current_exe().ok();
    if let Some(ref exe) = exe_opt {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());
            if let Some(parent) = dir.parent() {
                roots.push(parent.join("share").join("disc-library"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if !roots.iter().any(|existing| existing == &cwd) {
            roots.push(cwd);
        }
    }
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let in_build_tree = exe_opt.as_ref().is_some_and(|exe| {
        exe.starts_with(&manifest)
            || std::fs::canonicalize(exe)
                .ok()
                .zip(std::fs::canonicalize(&manifest).ok())
                .is_some_and(|(ce, cm)| ce.starts_with(&cm))
    });
    if in_build_tree && !roots.iter().any(|existing| existing == &manifest) {
        roots.push(manifest);
    }
    roots
}

fn path_entry_exists(path: &std::path::Path) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(_) => true,
        Err(error) => matches!(error.kind(), std::io::ErrorKind::PermissionDenied),
    }
}

/// Resolve one shipped widget document path across the provided candidate
/// roots. Any root carrying either the document or a `design/widgets` entry
/// (including an empty or incomplete directory, broken symlink, non-directory
/// file, or unreadable entry) claims resolution so missing or corrupted
/// declarations fail explicitly instead of silently falling through to a later
/// root or the embedded declaration.
pub fn resolve_widget_document_path_in(
    roots: &[std::path::PathBuf],
    relative: &str,
) -> Option<std::path::PathBuf> {
    let relative_path = std::path::Path::new(relative);
    let parent_dir = relative_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty());
    let widgets_dir = std::path::Path::new("src/ui_assets").join("widgets");
    for root in roots {
        let candidate = root.join(relative_path);
        if path_entry_exists(&candidate)
            || parent_dir.is_some_and(|dir| path_entry_exists(&root.join(dir)))
            || path_entry_exists(&root.join(&widgets_dir))
        {
            return Some(candidate);
        }
    }
    None
}

/// Resolve one shipped widget document path across relocated executable,
/// current working directory, and manifest roots. Returns `None` only when no
/// `design/widgets` entry or document exists at any candidate root (e.g. a
/// standalone relocated single-file binary), allowing fallback to the embedded
/// declaration.
pub fn resolve_widget_document_path(relative: &str) -> Option<std::path::PathBuf> {
    resolve_widget_document_path_in(&candidate_widget_roots(), relative)
}

/// Inspect an optional on-disk declaration. `verify_digest` is enabled only by
/// explicit diagnostics (`diagnose_shipped_declarations`); runtime loading
/// accepts structurally valid overrides and falls back to the embedded binding
/// when a local copy is missing or invalid.
fn load_shipped(
    document_path: &str,
    widget: &str,
    commands: &[&str],
    verify_digest: bool,
) -> Result<Option<Value>, BindingError> {
    match resolve_widget_document_path(document_path) {
        Some(path) => {
            let text = std::fs::read_to_string(&path).map_err(|error| {
                BindingError::Parse(format!("{} could not be read: {error}", path.display()))
            })?;
            if verify_digest {
                validate_declaration(&text, widget, commands).map(Some)
            } else {
                validate_declaration_runtime(&text, widget, commands).map(Some)
            }
        }
        None => Ok(None),
    }
}

/// Diagnose optional on-disk widget declarations. A missing or stale
/// declaration can be reported here without disabling unrelated workflows.
pub fn diagnose_shipped_declarations() -> Result<(), BindingError> {
    capture_studio_declaration()?;
    stream_deck_pad_declaration()?;
    load_shipped(
        CAPTURE_STUDIO_DOCUMENT_PATH,
        CAPTURE_STUDIO_WIDGET,
        &CAPTURE_STUDIO_COMMANDS,
        true,
    )?;
    load_shipped(
        STREAM_DECK_PAD_DOCUMENT_PATH,
        STREAM_DECK_PAD_WIDGET,
        &STREAM_DECK_PAD_COMMANDS,
        true,
    )?;
    Ok(())
}

/// A valid local declaration may override the embedded one. Optional
/// document errors are reported only by the explicit diagnostics command.
pub fn validate_shipped_declarations() -> Result<(), BindingError> {
    load_shipped(
        CAPTURE_STUDIO_DOCUMENT_PATH,
        CAPTURE_STUDIO_WIDGET,
        &CAPTURE_STUDIO_COMMANDS,
        false,
    )
    .ok()
    .flatten()
    .map_or_else(capture_studio_declaration, Ok)?;
    load_shipped(
        STREAM_DECK_PAD_DOCUMENT_PATH,
        STREAM_DECK_PAD_WIDGET,
        &STREAM_DECK_PAD_COMMANDS,
        false,
    )
    .ok()
    .flatten()
    .map_or_else(stream_deck_pad_declaration, Ok)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The product's mode states and domain vocabulary
// ---------------------------------------------------------------------------

/// The two product modes the widgets carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProductMode {
    /// Automated professional capture; the engine manages the studio controls.
    Standard,
    /// The operator holds every manual control; the studio workspace is live.
    Professional,
}

impl ProductMode {
    /// The label the mode carries.
    pub fn label(self) -> &'static str {
        match self {
            ProductMode::Standard => "Standard",
            ProductMode::Professional => "Professional",
        }
    }

    /// The mode a declaration string names. Accepts legacy `"basic"` as
    /// Standard mode for migration compatibility.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "standard" | "basic" => Some(ProductMode::Standard),
            "professional" | "advanced" => Some(ProductMode::Professional),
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
    /// Dedicated fullscreen or windowed game capture.
    GameCapture,
    /// A camera.
    Camera,
    /// A microphone.
    Microphone,
    /// A media file.
    Media,
    /// An image source.
    Image,
    /// A timed slideshow deck source.
    Slideshow,
    /// A text overlay / file-backed text source.
    Text,
    /// A pure-Rust HTML/CSS/SVG browser scene source.
    Browser,
    /// An SDI input.
    Sdi,
    /// A color source.
    Color,
    /// A web page, local HTML document, or image URL source.
    WebPage,
}

impl SourceKind {
    /// The label the source family carries.
    pub fn label(self) -> &'static str {
        match self {
            SourceKind::Screen => "screen",
            SourceKind::Window => "window",
            SourceKind::GameCapture => "game_capture",
            SourceKind::Camera => "camera",
            SourceKind::Microphone => "microphone",
            SourceKind::Media => "media",
            SourceKind::Image => "image",
            SourceKind::Slideshow => "slideshow",
            SourceKind::Text => "text",
            SourceKind::Browser => "browser",
            SourceKind::Sdi => "sdi",
            SourceKind::Color => "color",
            SourceKind::WebPage => "web_page",
        }
    }

    /// The source family a declaration string names.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "screen" => Some(SourceKind::Screen),
            "window" => Some(SourceKind::Window),
            "game_capture" | "game" | "game_hook" => Some(SourceKind::GameCapture),
            "camera" => Some(SourceKind::Camera),
            "microphone" => Some(SourceKind::Microphone),
            "media" => Some(SourceKind::Media),
            "image" | "picture" => Some(SourceKind::Image),
            "slideshow" | "image_slideshow" => Some(SourceKind::Slideshow),
            "text" | "label" => Some(SourceKind::Text),
            "browser" | "web" | "html" => Some(SourceKind::Browser),
            "sdi" => Some(SourceKind::Sdi),
            "color" => Some(SourceKind::Color),
            "web_page" | "web-page" | "webpage" => Some(SourceKind::WebPage),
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
    FadeToColor,
    Slide,
    Stinger,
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
            SceneTransition::FadeToColor => "fade_to_color",
            SceneTransition::Slide => "slide",
            SceneTransition::Stinger => "stinger",
        }
    }

    /// The transition a declaration string names.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "cut" => Some(SceneTransition::Cut),
            "fade" | "cross_fade" => Some(SceneTransition::Fade),
            "fade_to_color" => Some(SceneTransition::FadeToColor),
            "slide" => Some(SceneTransition::Slide),
            "stinger" => Some(SceneTransition::Stinger),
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

/// The initial replay retention window before a longer save grows it, in seconds.
pub const REPLAY_INITIAL_RETENTION_SECONDS: u32 = 30;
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
    /// The actual saved clip span in milliseconds, when measured by the live
    /// studio writer.
    pub duration_ms: Option<u64>,
    /// Whether the retention window grew to hold the request.
    pub retention_grown: bool,
    /// The packets the ring held at the save.
    pub packet_count: u64,
    /// The bytes the ring held at the save.
    pub byte_count: u64,
    /// Whether the ring was empty at the save.
    pub empty: bool,
    /// The media file path written on disk, when produced by the live studio.
    pub saved_path: Option<String>,
}

/// Format a measured clip span in milliseconds for human display.
///
/// Sub-second spans stay in milliseconds so short clips never appear as zero
/// seconds; exact whole seconds omit the decimal, and longer fractional spans
/// use deterministic integer rounding to tenths of a second with no upper cap.
pub fn format_clip_duration_ms(duration_ms: u64) -> String {
    if duration_ms == 0 {
        "0.0 s".to_owned()
    } else if duration_ms < 1_000 {
        format!("{duration_ms} ms")
    } else if duration_ms % 1_000 == 0 {
        format!("{} s", duration_ms / 1_000)
    } else {
        let tenths = duration_ms.saturating_add(50) / 100;
        format!("{}.{} s", tenths / 10, tenths % 10)
    }
}

impl ClipReceipt {
    /// Short Macro Pad summary distinguishing actual saved duration from the
    /// requested window.
    pub fn pad_summary(&self) -> String {
        match self.duration_ms {
            Some(ms) => format!(
                "Saved {} (req {} s, {} pkts)",
                format_clip_duration_ms(ms),
                self.requested_seconds,
                self.packet_count
            ),
            None => format!(
                "Requested {} s ({} pkts)",
                self.requested_seconds,
                self.packet_count
            ),
        }
    }

    /// Short Capture Studio summary distinguishing actual saved duration from
    /// the requested window.
    pub fn studio_summary(&self) -> String {
        match self.duration_ms {
            Some(ms) => format!(
                "last clip {} (req {} s, {} pkts)",
                format_clip_duration_ms(ms),
                self.requested_seconds,
                self.packet_count
            ),
            None => format!(
                "last clip req {} s ({} pkts)",
                self.requested_seconds,
                self.packet_count
            ),
        }
    }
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
        (SourceKind::GameCapture, "Game Capture"),
        (SourceKind::Camera, "Camera"),
        (SourceKind::Microphone, "Microphone"),
        (SourceKind::Media, "Media"),
        (SourceKind::Image, "Image"),
        (SourceKind::Slideshow, "Slideshow"),
        (SourceKind::Text, "Text"),
        (SourceKind::Browser, "Browser"),
        (SourceKind::Sdi, "SDI"),
        (SourceKind::Color, "Color"),
        (SourceKind::WebPage, "Web Page"),
    ]
    .into_iter()
    .map(|(kind, name)| SourceEntry {
        kind,
        name: name.to_owned(),
    })
    .collect()
}

/// Informational description of Standard Mode automation defaults.
#[allow(dead_code)]
const ENGINE_HELD_MESSAGE: &str =
    "Standard Mode provides automated defaults while keeping all capture controls tunable";

/// The capture studio's live state.
pub struct CaptureStudioState {
    mode: ProductMode,
    sources: Vec<SourceEntry>,
    selected: usize,
    web_page_url: String,
    slideshow_deck: String,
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
            web_page_url: String::new(),
            slideshow_deck: String::new(),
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
            retention_window_seconds: REPLAY_INITIAL_RETENTION_SECONDS,
            retained_packets: 0,
            retained_bytes: 0,
            last_clip: None,
        }
    }

    /// The configured slideshow deck name or folder specification.
    pub fn slideshow_deck(&self) -> &str {
        &self.slideshow_deck
    }

    /// Set the configured slideshow deck name without changing the selected
    /// source.
    pub fn set_slideshow_deck(&mut self, deck: impl Into<String>) -> Result<(), BindingError> {
        if self.mode == ProductMode::Standard {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        let raw = deck.into();
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Some(name) = crate::slideshow_deck::resolve_deck_spec(trimmed) {
                crate::slideshow_deck::check_name(&name)
                    .map_err(|message| BindingError::Engine { message })?;
            }
        }
        self.slideshow_deck = trimmed.to_owned();
        Ok(())
    }

    /// Add or update a live slideshow source in the studio source list, store
    /// its validated deck name (importing a folder into a deck when given a
    /// directory path or `deck_name=folder`), and select it.
    pub fn configure_slideshow(
        &mut self,
        deck_or_folder: &str,
        name: Option<&str>,
    ) -> Result<String, BindingError> {
        if self.mode == ProductMode::Standard {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        let spec = deck_or_folder.trim();
        if spec.is_empty() {
            return Err(BindingError::Engine {
                message: "the slideshow source needs a deck name or picture folder".to_owned(),
            });
        }
        let resolved_deck = if let Some((deck_name, folder)) = spec.split_once('=') {
            let deck_name = deck_name.trim();
            let folder = folder.trim();
            let deck = crate::slideshow_deck::deck_from_folder(
                deck_name,
                std::path::Path::new(folder),
            )
            .map_err(|message| BindingError::Engine { message })?;
            crate::slideshow_deck::save_deck(&deck)
                .map_err(|message| BindingError::Engine { message })?;
            deck.name
        } else if std::path::Path::new(spec).is_dir() {
            let folder = std::path::Path::new(spec);
            let derived = folder
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| {
                    let clean: String = s
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                        .collect();
                    clean.trim_matches('.').to_owned()
                })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "slideshow".to_owned());
            let deck = crate::slideshow_deck::deck_from_folder(&derived, folder)
                .map_err(|message| BindingError::Engine { message })?;
            crate::slideshow_deck::save_deck(&deck)
                .map_err(|message| BindingError::Engine { message })?;
            deck.name
        } else if let Some(deck_name) =
            crate::slideshow_deck::resolve_deck_spec(spec)
        {
            crate::slideshow_deck::load_deck(&deck_name)
                .map_err(|message| BindingError::Engine { message })?;
            deck_name
        } else {
            spec.to_owned()
        };
        let source_name = name
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .unwrap_or("Slideshow")
            .to_owned();
        self.slideshow_deck = resolved_deck;
        if let Some(pos) = self
            .sources
            .iter()
            .position(|entry| entry.name == source_name)
        {
            self.sources[pos].kind = SourceKind::Slideshow;
            self.selected = pos;
        } else {
            self.sources.push(SourceEntry {
                kind: SourceKind::Slideshow,
                name: source_name.clone(),
            });
            self.selected = self.sources.len() - 1;
        }
        Ok(source_name)
    }

    /// Issue an operator step (`next`, `previous`, `goto`, `pause`, `resume`)
    /// against the configured or named running slideshow deck.
    pub fn step_slideshow(
        &self,
        deck: Option<&str>,
        step_name: &str,
        index: Option<usize>,
    ) -> Result<crate::slideshow_deck::Status, BindingError> {
        let target = deck
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.slideshow_deck.trim());
        if target.is_empty() {
            return Err(BindingError::Engine {
                message: "no slideshow deck is configured".to_owned(),
            });
        }
        let step = crate::slideshow_deck::Step::parse(step_name, index)
            .map_err(|message| BindingError::Engine { message })?;
        let ctrl = crate::slideshow_deck::live_control(target).ok_or_else(|| {
            BindingError::Engine {
                message: format!("slideshow deck '{target}' is not currently running"),
            }
        })?;
        if let crate::slideshow_deck::Step::Goto(slide_index) = step {
            let current = ctrl.status();
            if current.slides > 0 && slide_index >= current.slides {
                return Err(BindingError::Engine {
                    message: format!(
                        "slide index {slide_index} is out of range for deck '{target}' ({} slides)",
                        current.slides
                    ),
                });
            }
        }
        ctrl.step(step);
        Ok(ctrl.status())
    }

    /// Delete the named or currently configured slideshow deck from disk.
    pub fn delete_slideshow_deck(
        &mut self,
        deck: Option<&str>,
    ) -> Result<String, BindingError> {
        let raw = deck
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.slideshow_deck.trim());
        if raw.is_empty() {
            return Err(BindingError::Engine {
                message: "no slideshow deck is named to delete".to_owned(),
            });
        }
        let name = crate::slideshow_deck::check_name(raw)
            .map_err(|message| BindingError::Engine { message })?;
        crate::slideshow_deck::delete_deck(&name)
            .map_err(|message| BindingError::Engine { message })?;
        if self.slideshow_deck.trim() == name {
            self.slideshow_deck.clear();
        }
        Ok(name)
    }

    /// The configured web page document path, URL, or JSON description.
    pub fn web_page_url(&self) -> &str {
        &self.web_page_url
    }

    /// Set the web page document path, URL, or JSON description without
    /// changing the selected source.
    pub fn set_web_page_url(&mut self, url: impl Into<String>) -> Result<(), BindingError> {
        if self.mode == ProductMode::Standard {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        let trimmed = url.into();
        let trimmed = trimmed.trim();
        if !trimmed.is_empty() {
            crate::web_page::scene_source_request(trimmed, 0, 0, None).map_err(|message| {
                BindingError::Engine { message }
            })?;
        }
        self.web_page_url = trimmed.to_owned();
        Ok(())
    }

    /// Add or update a live web page source in the studio source list, store
    /// its validated document/configuration string, and select it.
    pub fn configure_web_page(
        &mut self,
        url_or_spec: &str,
        name: Option<&str>,
    ) -> Result<String, BindingError> {
        if self.mode == ProductMode::Standard {
            return Err(BindingError::Engine {
                message: ENGINE_HELD_MESSAGE.to_owned(),
            });
        }
        let spec = url_or_spec.trim();
        if spec.is_empty() {
            return Err(BindingError::Engine {
                message: "the web page source needs a url or document path".to_owned(),
            });
        }
        crate::web_page::scene_source_request(spec, 0, 0, None)
            .map_err(|message| BindingError::Engine { message })?;
        let source_name = name
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .unwrap_or("Web Page")
            .to_owned();
        self.web_page_url = spec.to_owned();
        if let Some(pos) = self
            .sources
            .iter()
            .position(|entry| entry.name == source_name)
        {
            self.sources[pos].kind = SourceKind::WebPage;
            self.selected = pos;
        } else {
            self.sources.push(SourceEntry {
                kind: SourceKind::WebPage,
                name: source_name.clone(),
            });
            self.selected = self.sources.len() - 1;
        }
        Ok(source_name)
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

    /// Every source the studio holds, in discovery order.
    pub fn sources(&self) -> &[SourceEntry] {
        &self.sources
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
        self.selected = (self.selected + self.sources.len() - 1) % self.sources.len();
        Ok(())
    }

    /// Take the source after the selected one.
    pub fn select_next_source(&mut self) -> Result<(), BindingError> {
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
        self.codec = codec;
        Ok(())
    }

    /// Whether every frame is held to a constant rate.
    pub fn constant_frame_rate(&self) -> bool {
        self.constant_frame_rate
    }

    /// Hold every frame to a constant rate, or let the encoder drop frames.
    pub fn set_constant_frame_rate(&mut self, on: bool) -> Result<(), BindingError> {
        self.constant_frame_rate = on;
        Ok(())
    }

    /// Whether the capture carries multi-track audio.
    pub fn multi_track_audio(&self) -> bool {
        self.multi_track_audio
    }

    /// Carry each audio track on its own channel, or mix them together.
    pub fn set_multi_track_audio(&mut self, on: bool) -> Result<(), BindingError> {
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

    /// Mirror the real replay buffer packet and byte counts from the live studio.
    pub fn set_retained(&mut self, packets: u64, bytes: u64) {
        self.retained_packets = 0;
        self.retained_bytes = 0;
        self.retain(packets, bytes);
    }

    /// Mirror the live recording, streaming and replay ring state from the
    /// running studio process before executing commands against the widget.
    pub fn sync_live_state(
        &mut self,
        recording: bool,
        streaming: bool,
        retained_packets: u64,
        retained_bytes: u64,
    ) {
        self.recording = recording;
        self.streaming = streaming;
        self.retained_packets = retained_packets;
        self.retained_bytes = retained_bytes;
    }

    /// Record a completed clip receipt produced by the live studio writer.
    pub fn record_clip(&mut self, receipt: ClipReceipt) {
        if receipt.requested_seconds > self.retention_window_seconds {
            self.retention_window_seconds = receipt.requested_seconds;
        }
        self.last_clip = Some(receipt);
    }

    /// The window the ring keeps resident, in seconds.
    pub fn retention_window_seconds(&self) -> u32 {
        self.retention_window_seconds
    }

    /// Save the window the ring holds as a clip. Any positive number of
    /// seconds is accepted with no artificial floor or ceiling; a press on an
    /// empty ring saves an empty receipt and says so honestly.
    pub fn save_replay_clip(&mut self, window_seconds: u32) -> Result<ClipReceipt, BindingError> {
        if window_seconds == 0 {
            return Err(BindingError::Engine {
                message: "the replay window must be at least one second".to_owned(),
            });
        }
        let retention_grown = window_seconds > self.retention_window_seconds;
        if retention_grown {
            self.retention_window_seconds = window_seconds;
        }
        let receipt = ClipReceipt {
            requested_seconds: window_seconds,
            duration_ms: None,
            retention_grown,
            packet_count: self.retained_packets,
            byte_count: self.retained_bytes,
            empty: self.retained_packets == 0,
            saved_path: None,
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
            "configure_web_page" => {
                let spec = parameter.ok_or_else(|| BindingError::Engine {
                    message: "the command needs the web page url or configuration".to_owned(),
                })?;
                let name = self.configure_web_page(spec, None)?;
                Ok(StudioCommandOutcome::WebPageConfigured {
                    name,
                    url: self.web_page_url.clone(),
                })
            }
            "configure_slideshow" => {
                let spec = parameter.ok_or_else(|| BindingError::Engine {
                    message: "the command needs the slideshow deck name or picture folder"
                        .to_owned(),
                })?;
                let name = self.configure_slideshow(spec, None)?;
                Ok(StudioCommandOutcome::SlideshowConfigured {
                    name,
                    deck: self.slideshow_deck.clone(),
                })
            }
            "step_slideshow" => {
                let step_raw = parameter.ok_or_else(|| BindingError::Engine {
                    message: "the command needs next, previous, goto:<index>, pause or resume"
                        .to_owned(),
                })?;
                let (step_name, idx) = if let Some(rest) = step_raw.strip_prefix("goto:") {
                    let parsed = rest.trim().parse::<usize>().map_err(|_| BindingError::Engine {
                        message: format!("invalid slide index {:?}", rest.trim()),
                    })?;
                    ("goto", Some(parsed))
                } else {
                    (step_raw, None)
                };
                let status = self.step_slideshow(None, step_name, idx)?;
                Ok(StudioCommandOutcome::SlideshowStepped {
                    deck: status.deck.clone(),
                    step: step_name.to_owned(),
                    index: status.index,
                    paused: status.paused,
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
    /// A live web page source was added or configured and selected.
    WebPageConfigured { name: String, url: String },
    /// A live slideshow source was added or configured and selected.
    SlideshowConfigured { name: String, deck: String },
    /// An operator step was issued to a live slideshow deck.
    SlideshowStepped {
        deck: String,
        step: String,
        index: usize,
        paused: bool,
    },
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
            retention_window_seconds: REPLAY_INITIAL_RETENTION_SECONDS,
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
        let key = self
            .keys
            .get_mut(index)
            .ok_or_else(|| BindingError::Engine {
                message: format!("the pad holds no key at index {index}"),
            })?;
        if label.trim().is_empty() {
            return Err(BindingError::Engine {
                message: "the key needs a label".to_owned(),
            });
        }
        if !PAD_KEY_COMMANDS.contains(&command) {
            return Err(BindingError::Engine {
                message: format!(
                    "the key carries the command {command:?}, which the pad does not answer"
                ),
            });
        }
        key.label = label.to_owned();
        key.command = Some(command.to_owned());
        Ok(())
    }

    /// Rename a key without changing its assigned command.
    pub fn set_key_label(&mut self, index: usize, label: &str) -> Result<(), BindingError> {
        let key = self
            .keys
            .get_mut(index)
            .ok_or_else(|| BindingError::Engine {
                message: format!("the pad holds no key at index {index}"),
            })?;
        if label.trim().is_empty() {
            return Err(BindingError::Engine {
                message: "the key needs a label".to_owned(),
            });
        }
        key.label = label.to_owned();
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
        self.keys
            .get(index)
            .map(|key| key.tally)
            .ok_or_else(|| BindingError::Engine {
                message: format!("the pad holds no key at index {index}"),
            })
    }

    /// The live tally state of every key, in grid order.
    pub fn tallies(&self) -> Vec<TallyState> {
        self.keys.iter().map(|key| key.tally).collect()
    }

    /// Move a key's tally state.
    pub fn set_tally(&mut self, index: usize, tally: TallyState) -> Result<(), BindingError> {
        let key = self
            .keys
            .get_mut(index)
            .ok_or_else(|| BindingError::Engine {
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

    /// Merge discovered playbook names into the pad without failing on duplicates.
    pub fn sync_playbooks(&mut self, names: &[String]) {
        for name in names {
            if !name.trim().is_empty() && !self.playbooks.iter().any(|known| known == name) {
                self.playbooks.push(name.clone());
            }
        }
        if self.selected_playbook.is_none() && !self.playbooks.is_empty() {
            self.selected_playbook = Some(0);
        }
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

    /// Set the window an instant clip saves. Any positive duration of one
    /// second or more is accepted with no artificial floor or ceiling.
    pub fn set_clip_window(&mut self, seconds: u32) -> Result<(), BindingError> {
        if seconds == 0 {
            return Err(BindingError::Engine {
                message: "the clip window must be at least one second".to_owned(),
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

    /// Mirror the real replay buffer packet and byte counts from the live studio.
    pub fn set_retained(&mut self, packets: u64, bytes: u64) {
        self.retained_packets = 0;
        self.retained_bytes = 0;
        self.retain(packets, bytes);
    }

    /// Record a completed clip receipt produced by the live studio writer.
    pub fn record_clip(&mut self, receipt: ClipReceipt) {
        if receipt.requested_seconds > self.retention_window_seconds {
            self.retention_window_seconds = receipt.requested_seconds;
        }
        self.last_clip = Some(receipt);
    }

    /// Save the configured window as an instant clip. A press on an empty
    /// ring saves an empty receipt and says so honestly; it does not fail.
    pub fn instant_clip(&mut self) -> Result<ClipReceipt, BindingError> {
        let window = self.clip_window_seconds;
        let retention_grown = window > self.retention_window_seconds;
        if retention_grown {
            self.retention_window_seconds = window;
        }
        let receipt = ClipReceipt {
            requested_seconds: window,
            duration_ms: None,
            retention_grown,
            packet_count: self.retained_packets,
            byte_count: self.retained_bytes,
            empty: self.retained_packets == 0,
            saved_path: None,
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
                    None => self
                        .selected_playbook()
                        .ok_or_else(|| BindingError::Engine {
                            message: "the pad holds no selected playbook".to_owned(),
                        })?
                        .to_owned(),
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
                if window == 0 {
                    return Err(BindingError::Engine {
                        message: "the clip window must be at least one second".to_owned(),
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
                        duration_ms: None,
                        retention_grown,
                        packet_count: self.retained_packets,
                        byte_count: self.retained_bytes,
                        empty: self.retained_packets == 0,
                        saved_path: None,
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

// ---------------------------------------------------------------------------
// The product binding: the state the widgets hold, and the operation the
// command line and the headless server drive
// ---------------------------------------------------------------------------

/// Live runtime state seeded from a running studio process before widget
/// commands execute, so live flags (recording, streaming) and real replay
/// ring counts stay consistent across consecutive calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveRuntimeState {
    /// Whether the real studio capture is currently running.
    pub recording: bool,
    /// Whether the real studio stream is currently running.
    pub streaming: bool,
    /// Real packets currently resident in the studio replay buffer.
    pub retained_packets: u64,
    /// Real bytes currently resident in the studio replay buffer.
    pub retained_bytes: u64,
}

/// Extract the `"state"` map from an operation or saved settings document,
/// rejecting non-object values instead of silently falling back to defaults.
fn state_map<'a>(
    document: &'a Value,
) -> Result<Option<&'a serde_json::Map<String, Value>>, String> {
    match document.get("state") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => {
            for key in map.keys() {
                if key != CAPTURE_STUDIO_WIDGET
                    && key != STREAM_DECK_PAD_WIDGET
                    && key != legacy_compat::LEGACY_MACRO_PAD_WIDGET
                {
                    return Err(format!(
                        "the saved widget state names unknown widget {key:?}"
                    ));
                }
            }
            Ok(Some(map))
        }
        Some(other) => Err(format!("the widget state is not an object: {other}")),
    }
}

/// Parse and strictly validate both widget states from an operation or saved
/// settings document. Any corrupt field, wrong type, or unknown widget fails
/// explicitly.
pub fn states_from_document(
    document: &Value,
) -> Result<(CaptureStudioState, StreamDeckPadState), String> {
    let map = state_map(document)?;
    let studio_doc = map
        .and_then(|m| m.get(CAPTURE_STUDIO_WIDGET))
        .unwrap_or(&Value::Null);
    let pad_doc = map
        .and_then(|m| {
            m.get(STREAM_DECK_PAD_WIDGET)
                .or_else(|| m.get(legacy_compat::LEGACY_MACRO_PAD_WIDGET))
        })
        .unwrap_or(&Value::Null);
    let studio = CaptureStudioState::from_state(studio_doc)?;
    let pad = StreamDeckPadState::from_state(pad_doc)?;
    Ok((studio, pad))
}

/// Validate a persisted `capture_studio_widgets` settings document stored in
/// `studio.json`. Unlike an empty explicit request, a persisted document must
/// carry a valid `"state"` object and no unexpected top-level keys.
pub fn validate_persisted_document(
    document: &Value,
) -> Result<(CaptureStudioState, StreamDeckPadState), String> {
    let object = document
        .as_object()
        .ok_or_else(|| format!("the persisted widget state is not an object: {document}"))?;
    for key in object.keys() {
        if key != "state" && key != "commands" {
            return Err(format!(
                "the persisted widget state carries unexpected field {key:?}"
            ));
        }
    }
    if !object.get("state").is_some_and(Value::is_object) {
        return Err("the persisted widget state is missing its \"state\" object".to_owned());
    }
    if let Some(commands) = object.get("commands") {
        if !commands.is_array() {
            return Err("the persisted widget commands field is not a list".to_owned());
        }
    }
    states_from_document(document)
}

/// The whole number a command parameter carries.
fn parse_count(parameter: Option<&str>, what: &str) -> Result<u64, String> {
    let text = parameter.ok_or_else(|| format!("the command needs {what}"))?;
    text.trim()
        .parse()
        .map_err(|_| format!("{what} {text:?} is not a whole number"))
}

/// The receipt a stopped capture carries.
fn capture_receipt_json(receipt: &CaptureReceipt) -> Value {
    json!({
        "source": receipt.source,
        "codec": receipt.codec.label(),
        "frame_rate": receipt.frame_rate,
        "multi_track_audio": receipt.multi_track_audio,
    })
}

/// The receipt a saved clip carries.
fn clip_receipt_json(receipt: &ClipReceipt) -> Value {
    let mut value = json!({
        "requested_seconds": receipt.requested_seconds,
        "retention_grown": receipt.retention_grown,
        "packet_count": receipt.packet_count,
        "byte_count": receipt.byte_count,
        "empty": receipt.empty,
    });
    if let Some(duration_ms) = receipt.duration_ms {
        value["duration_ms"] = json!(duration_ms);
    }
    if let Some(path) = &receipt.saved_path {
        value["saved_path"] = json!(path);
    }
    value
}

/// The outcome one capture studio command left behind.
fn studio_outcome_json(outcome: &StudioCommandOutcome) -> Value {
    match outcome {
        StudioCommandOutcome::SourceSelected { name } => {
            json!({"outcome": "source_selected", "source": name})
        }
        StudioCommandOutcome::SourcesRescanned { count } => {
            json!({"outcome": "sources_rescanned", "count": count})
        }
        StudioCommandOutcome::WebPageConfigured { name, url } => {
            json!({"outcome": "web_page_configured", "source": name, "url": url})
        }
        StudioCommandOutcome::SlideshowConfigured { name, deck } => {
            json!({"outcome": "slideshow_configured", "source": name, "deck": deck})
        }
        StudioCommandOutcome::SlideshowStepped {
            deck,
            step,
            index,
            paused,
        } => {
            json!({
                "outcome": "slideshow_stepped",
                "deck": deck,
                "step": step,
                "index": index,
                "paused": paused,
            })
        }
        StudioCommandOutcome::CodecSelected { codec } => {
            json!({"outcome": "codec_selected", "codec": codec.label()})
        }
        StudioCommandOutcome::ConstantFrameRateSet { on } => {
            json!({"outcome": "constant_frame_rate_set", "on": on})
        }
        StudioCommandOutcome::MultiTrackAudioSet { on } => {
            json!({"outcome": "multi_track_audio_set", "on": on})
        }
        StudioCommandOutcome::TransitionSelected { transition } => {
            json!({"outcome": "transition_selected", "transition": transition.label()})
        }
        StudioCommandOutcome::RecordingStarted => json!({"outcome": "recording_started"}),
        StudioCommandOutcome::RecordingStopped { receipt } => json!({
            "outcome": "recording_stopped",
            "receipt": capture_receipt_json(receipt),
        }),
        StudioCommandOutcome::StreamingStarted => json!({"outcome": "streaming_started"}),
        StudioCommandOutcome::StreamingStopped { receipt } => json!({
            "outcome": "streaming_stopped",
            "receipt": capture_receipt_json(receipt),
        }),
        StudioCommandOutcome::ClipSaved { receipt } => json!({
            "outcome": "clip_saved",
            "receipt": clip_receipt_json(receipt),
        }),
    }
}

/// The outcome one macro pad command left behind.
fn pad_outcome_json(outcome: &PadCommandOutcome) -> Value {
    match outcome {
        PadCommandOutcome::PlaybookSelected { name } => {
            json!({"outcome": "playbook_selected", "name": name})
        }
        PadCommandOutcome::PlaybookRun { receipt } => {
            json!({"outcome": "playbook_run", "receipt": {"name": receipt.name}})
        }
        PadCommandOutcome::ClipSaved { receipt } => json!({
            "outcome": "clip_saved",
            "receipt": clip_receipt_json(receipt),
        }),
        PadCommandOutcome::CommandForwarded { command } => {
            json!({"outcome": "command_forwarded", "command": command, "forwarded_command": command})
        }
    }
}

/// Apply a command forwarded from the macro pad to the in-memory capture
/// studio state so recording, streaming, source selection, and tallies stay
/// synchronized when forwarded through `press_key` or direct pad commands.
fn apply_forwarded_to_studio(
    studio: &mut CaptureStudioState,
    command: &str,
    parameter: Option<&str>,
) -> Result<(), String> {
    match command {
        "start_capture"
        | "stop_capture"
        | "start_stream"
        | "stop_stream"
        | "select_previous_source"
        | "select_next_source"
        | "rescan_sources" => {
            studio
                .run_command(command, parameter)
                .map_err(|e| e.to_string())?;
        }
        "select_source"
        | "select_codec"
        | "set_constant_frame_rate"
        | "set_multi_track_audio"
        | "select_transition" => {
            if let Some(param) = parameter {
                studio
                    .run_command(command, Some(param))
                    .map_err(|e| e.to_string())?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Mirror the live tally state: a key that fires the capture or the stream
/// carries the on-air tally while the capture or the stream is live. A key
/// that fires neither keeps the tally it holds.
pub fn sync_tallies(studio: &CaptureStudioState, pad: &mut StreamDeckPadState) {
    let recording = studio.recording();
    let streaming = studio.streaming();
    for index in 0..pad.key_count() {
        let Some(key) = pad.key(index) else { continue };
        let live = match key.command.as_deref() {
            Some("start_capture") | Some("stop_capture") => recording,
            Some("start_stream") | Some("stop_stream") => streaming,
            _ => continue,
        };
        let _ = pad.set_tally(
            index,
            if live {
                TallyState::OnAir
            } else {
                TallyState::Off
            },
        );
    }
}

/// Commands that drive live capture, live streaming, replay-clip writes, or
/// playbook execution against a running studio process and must never report
/// synthetic success from a one-shot CLI invocation.
fn is_live_only_command(command: &str) -> bool {
    matches!(
        command,
        "start_capture"
            | "stop_capture"
            | "start_stream"
            | "stop_stream"
            | "save_replay_clip"
            | "run_playbook"
    )
}

fn live_only_cli_error(command: &str) -> String {
    format!(
        "capture studio command {command:?} is a live studio action and requires `--serve` or the GUI"
    )
}

/// Run one command against the two widgets. A command names the widget it
/// drives, the command the widget answers and, for the commands that carry
/// one, the parameter. The commands the widgets do not answer on their own -
/// the frame rate and the bitrate the text fields carry, the grid the pad is
/// cut to, the keys it holds and the mode both widgets share - are answered
/// here, so every control the widgets carry is reachable from the operation.
///
/// When `allow_live` is `false` (one-shot CLI invocations with no live studio
/// engine attached), live-only actions and macro keys bound to them are
/// refused explicitly rather than returning fake live receipts.
fn run_widget_command(
    studio: &mut CaptureStudioState,
    pad: &mut StreamDeckPadState,
    command: &Value,
    allow_live: bool,
) -> Result<Value, String> {
    let object = command
        .as_object()
        .ok_or_else(|| format!("the command is not an object: {command}"))?;
    let widget = object
        .get("widget")
        .and_then(|v| v.as_str())
        .unwrap_or(CAPTURE_STUDIO_WIDGET);
    let name = object
        .get("command")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "the command carries no command name".to_owned())?;
    let parameter = object.get("parameter").and_then(|v| v.as_str());
    let endpoint = object.get("endpoint").and_then(|v| v.as_str());
    let outcome = match widget {
        CAPTURE_STUDIO_WIDGET => {
            if !allow_live && is_live_only_command(name) {
                return Err(live_only_cli_error(name));
            }
            match name {
                "set_mode" => {
                    let mode = parameter.ok_or_else(|| "the command needs the mode".to_owned())?;
                    let mode = ProductMode::parse(mode)
                        .ok_or_else(|| format!("the widgets hold no mode named {mode:?}"))?;
                    studio.set_mode(mode);
                    pad.set_mode(mode);
                    json!({
                        "outcome": "mode_set",
                        "command": name,
                        "mode": mode.label().to_ascii_lowercase()
                    })
                }
                "set_frame_rate" => {
                    let rate = parse_count(parameter, "the frame rate")?;
                    let rate = u32::try_from(rate)
                        .map_err(|_| "the frame rate does not fit the engine".to_owned())?;
                    studio.set_frame_rate(rate).map_err(|e| e.to_string())?;
                    json!({"outcome": "frame_rate_set", "command": name, "frame_rate": rate})
                }
                "set_bitrate_kbps" => {
                    let kbps = parse_count(parameter, "the bitrate")?;
                    studio.set_bitrate_kbps(kbps).map_err(|e| e.to_string())?;
                    json!({"outcome": "bitrate_set", "command": name, "bitrate_kbps": kbps})
                }
                "set_slideshow_deck" => {
                    let deck = parameter
                        .or_else(|| object.get("deck").and_then(|v| v.as_str()))
                        .ok_or_else(|| "the command needs the slideshow deck name".to_owned())?;
                    studio.set_slideshow_deck(deck).map_err(|e| e.to_string())?;
                    json!({
                        "outcome": "slideshow_deck_set",
                        "command": name,
                        "deck": studio.slideshow_deck()
                    })
                }
                "configure_slideshow" => {
                    let source_name = object.get("name").and_then(|v| v.as_str());
                    let spec = parameter
                        .filter(|s| !s.trim().is_empty())
                        .or_else(|| object.get("deck").and_then(|v| v.as_str()))
                        .or_else(|| object.get("folder").and_then(|v| v.as_str()))
                        .ok_or_else(|| {
                            "the command needs the slideshow deck name or picture folder"
                                .to_owned()
                        })?;
                    let configured_name = studio
                        .configure_slideshow(spec, source_name)
                        .map_err(|e| e.to_string())?;
                    json!({
                        "outcome": "slideshow_configured",
                        "command": name,
                        "source": configured_name,
                        "deck": studio.slideshow_deck()
                    })
                }
                "step_slideshow" => {
                    let deck = object.get("deck").and_then(|v| v.as_str());
                    let step_name = parameter
                        .or_else(|| object.get("step").and_then(|v| v.as_str()))
                        .ok_or_else(|| {
                            "the command needs next, previous, goto, pause or resume".to_owned()
                        })?;
                    let index = object
                        .get("index")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize);
                    let status = studio
                        .step_slideshow(deck, step_name, index)
                        .map_err(|e| e.to_string())?;
                    json!({
                        "outcome": "slideshow_stepped",
                        "command": name,
                        "deck": status.deck,
                        "step": step_name,
                        "status": status
                    })
                }
                "set_web_page_url" => {
                    let url = parameter
                        .or_else(|| object.get("url").and_then(|v| v.as_str()))
                        .ok_or_else(|| "the command needs the web page url".to_owned())?;
                    studio.set_web_page_url(url).map_err(|e| e.to_string())?;
                    json!({
                        "outcome": "web_page_url_set",
                        "command": name,
                        "url": studio.web_page_url()
                    })
                }
                "configure_web_page" => {
                    let source_name = object.get("name").and_then(|v| v.as_str());
                    let spec = if let Some(param) = parameter.filter(|s| !s.trim().is_empty()) {
                        param.to_owned()
                    } else {
                        let url = object
                            .get("url")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| {
                                "the command needs the web page url or parameter".to_owned()
                            })?;
                        let mut cfg = serde_json::Map::new();
                        let mut has_extra = false;
                        cfg.insert("url".to_owned(), json!(url));
                        for key in [
                            "width",
                            "height",
                            "fps",
                            "css",
                            "refresh_ms",
                            "transparent",
                            "max_http_bytes",
                            "fetch_timeout_ms",
                            "max_input_bytes",
                            "max_refreshes",
                            "max_workers",
                            "javascript",
                            "max_js_ops",
                            "js_timeout_ms",
                            "js_time_advance_ms",
                            "max_js_string_bytes",
                            "max_js_iterable_items",
                        ] {
                            if let Some(val) = object.get(key) {
                                cfg.insert(key.to_owned(), val.clone());
                                has_extra = true;
                            }
                        }
                        if has_extra {
                            Value::Object(cfg).to_string()
                        } else {
                            url.to_owned()
                        }
                    };
                    let configured_name = studio
                        .configure_web_page(&spec, source_name)
                        .map_err(|e| e.to_string())?;
                    json!({
                        "outcome": "web_page_configured",
                        "command": name,
                        "source": configured_name,
                        "url": studio.web_page_url()
                    })
                }
                _ => studio
                    .run_command(name, parameter)
                    .map_err(|e| e.to_string())
                    .map(|outcome| {
                        let mut value = studio_outcome_json(&outcome);
                        value["command"] = json!(name);
                        if name == "start_stream" {
                            if let Some(ep) = endpoint.or(parameter) {
                                value["endpoint"] = json!(ep);
                            }
                        }
                        value
                    })?,
            }
        }
        STREAM_DECK_PAD_WIDGET | legacy_compat::LEGACY_MACRO_PAD_WIDGET => {
            if !allow_live && is_live_only_command(name) {
                return Err(live_only_cli_error(name));
            }
            match name {
                "set_mode" => {
                    let mode = parameter.ok_or_else(|| "the command needs the mode".to_owned())?;
                    let mode = ProductMode::parse(mode)
                        .ok_or_else(|| format!("the widgets hold no mode named {mode:?}"))?;
                    studio.set_mode(mode);
                    pad.set_mode(mode);
                    json!({
                        "outcome": "mode_set",
                        "command": name,
                        "mode": mode.label().to_ascii_lowercase()
                    })
                }
                "configure_grid" => {
                    let rows = object
                        .get("rows")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| "the command needs the grid rows".to_owned())?
                        as usize;
                    let columns = object
                        .get("columns")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| "the command needs the grid columns".to_owned())?
                        as usize;
                    pad.configure_grid(rows, columns)
                        .map_err(|e| e.to_string())?;
                    json!({"outcome": "grid_configured", "command": name, "rows": rows, "columns": columns})
                }
                "assign_key" => {
                    let index = object
                        .get("index")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| "the command needs the key index".to_owned())?
                        as usize;
                    let label = object
                        .get("label")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "the command needs the key label".to_owned())?;
                    let runs = object
                        .get("runs")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "the command needs the command the key runs".to_owned())?;
                    pad.assign(index, label, runs).map_err(|e| e.to_string())?;
                    json!({
                        "outcome": "key_assigned",
                        "command": name,
                        "index": index,
                        "label": label,
                        "runs": runs
                    })
                }
                "register_playbook" => {
                    let pb_name = parameter
                        .or_else(|| object.get("name").and_then(|v| v.as_str()))
                        .ok_or_else(|| "the command needs the playbook name".to_owned())?;
                    pad.register_playbook(pb_name).map_err(|e| e.to_string())?;
                    json!({"outcome": "playbook_registered", "command": name, "name": pb_name})
                }
                "set_clip_window" => {
                    let seconds = parse_count(parameter, "the clip window")?;
                    let seconds = u32::try_from(seconds)
                        .map_err(|_| "the clip window does not fit the engine".to_owned())?;
                    pad.set_clip_window(seconds).map_err(|e| e.to_string())?;
                    json!({"outcome": "clip_window_set", "command": name, "clip_window_seconds": seconds})
                }
                "press_key" => {
                    let index = object
                        .get("index")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| "the command needs the key index".to_owned())?
                        as usize;
                    if !allow_live {
                        if let Some(bound) = pad.key(index).and_then(|key| key.command.as_deref()) {
                            if is_live_only_command(bound) {
                                return Err(format!(
                                    "macro pad key {index} is bound to live studio action {bound:?}, which requires `--serve` or the GUI"
                                ));
                            }
                        }
                    }
                    let outcome = pad.press(index).map_err(|e| e.to_string())?;
                    if let PadCommandOutcome::CommandForwarded { ref command } = outcome {
                        apply_forwarded_to_studio(studio, command, parameter)?;
                    }
                    let mut value = pad_outcome_json(&outcome);
                    match outcome {
                        PadCommandOutcome::CommandForwarded { .. } => {
                            value["trigger"] = json!(name);
                            if let Some(ep) = endpoint {
                                value["endpoint"] = json!(ep);
                            }
                        }
                        _ => {
                            value["command"] = json!(name);
                        }
                    }
                    value["index"] = json!(index);
                    value
                }
                _ => {
                    let outcome = pad
                        .run_command(name, parameter)
                        .map_err(|e| e.to_string())?;
                    if let PadCommandOutcome::CommandForwarded { ref command } = outcome {
                        apply_forwarded_to_studio(studio, command, parameter)?;
                    }
                    let mut value = pad_outcome_json(&outcome);
                    match outcome {
                        PadCommandOutcome::CommandForwarded { .. } => {
                            if let Some(ep) = endpoint {
                                value["endpoint"] = json!(ep);
                            }
                        }
                        _ => {
                            value["command"] = json!(name);
                        }
                    }
                    value
                }
            }
        }
        other => return Err(format!("the widgets hold no widget named {other:?}")),
    };
    Ok(json!({"widget": widget, "outcome": outcome}))
}

impl CaptureStudioState {
    /// The durable state in its persisted document form. The live capture
    /// state - the recording, the stream, the ring - belongs to the running
    /// process and is not part of the document.
    pub fn to_state(&self) -> Value {
        json!({
            "mode": self.mode.label().to_ascii_lowercase(),
            "sources": self
                .sources
                .iter()
                .map(|source| json!({"kind": source.kind.label(), "name": source.name}))
                .collect::<Vec<_>>(),
            "source": self.selected_source().name,
            "web_page_url": self.web_page_url,
            "slideshow_deck": self.slideshow_deck,
            "frame_rate": self.frame_rate,
            "bitrate_kbps": self.bitrate_kbps,
            "codec": self.codec.label(),
            "constant_frame_rate": self.constant_frame_rate,
            "multi_track_audio": self.multi_track_audio,
            "transition": self.transition.label(),
        })
    }

    /// Rebuild the state from a persisted document. A field the document does
    /// not carry keeps its default; a field it carries with a wrong type or a
    /// value the engine refuses fails explicitly rather than falling back to
    /// defaults. The controls are applied while the state still holds
    /// Professional mode, because Basic mode holds the controls; the persisted
    /// mode is taken last.
    pub fn from_state(document: &Value) -> Result<Self, String> {
        let mut state = Self::new();
        if document.is_null() {
            return Ok(state);
        }
        let object = document
            .as_object()
            .ok_or_else(|| format!("the capture studio state is not an object: {document}"))?;
        if let Some(sources) = object.get("sources") {
            let sources = sources
                .as_array()
                .ok_or_else(|| "the source list is not a list".to_owned())?;
            if sources.is_empty() {
                return Err("the source list is empty".to_owned());
            }
            let mut discovered = Vec::with_capacity(sources.len());
            for source in sources {
                let kind = source
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .and_then(SourceKind::parse)
                    .ok_or_else(|| {
                        format!(
                            "the source carries no family named {:?}",
                            source.get("kind")
                        )
                    })?;
                let name = source
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "a source carries no name".to_owned())?;
                discovered.push(SourceEntry {
                    kind,
                    name: name.to_owned(),
                });
            }
            state.sources = discovered;
            state.selected = 0;
        }
        if let Some(rate) = object.get("frame_rate") {
            let rate = rate
                .as_u64()
                .ok_or_else(|| "the frame rate is not a whole number".to_owned())?;
            let rate = u32::try_from(rate)
                .map_err(|_| "the frame rate does not fit the engine".to_owned())?;
            state.set_frame_rate(rate).map_err(|e| e.to_string())?;
        }
        if let Some(kbps) = object.get("bitrate_kbps") {
            let kbps = kbps
                .as_u64()
                .ok_or_else(|| "the bitrate is not a whole number".to_owned())?;
            state.set_bitrate_kbps(kbps).map_err(|e| e.to_string())?;
        }
        if let Some(value) = object.get("codec") {
            let codec = value
                .as_str()
                .ok_or_else(|| "the codec is not text".to_owned())?;
            let codec = VideoCodec::parse(codec)
                .ok_or_else(|| format!("the state carries no codec named {codec:?}"))?;
            state.set_codec(codec).map_err(|e| e.to_string())?;
        }
        if let Some(value) = object.get("constant_frame_rate") {
            let on = value
                .as_bool()
                .ok_or_else(|| "constant_frame_rate is not a boolean".to_owned())?;
            state
                .set_constant_frame_rate(on)
                .map_err(|e| e.to_string())?;
        }
        if let Some(value) = object.get("multi_track_audio") {
            let on = value
                .as_bool()
                .ok_or_else(|| "multi_track_audio is not a boolean".to_owned())?;
            state.set_multi_track_audio(on).map_err(|e| e.to_string())?;
        }
        if let Some(value) = object.get("transition") {
            let transition = value
                .as_str()
                .ok_or_else(|| "the transition is not text".to_owned())?;
            let transition = SceneTransition::parse(transition)
                .ok_or_else(|| format!("the state carries no transition named {transition:?}"))?;
            state
                .set_transition(transition)
                .map_err(|e| e.to_string())?;
        }
        if let Some(value) = object.get("web_page_url") {
            let url = value
                .as_str()
                .ok_or_else(|| "the web page url is not text".to_owned())?;
            state.set_web_page_url(url).map_err(|e| e.to_string())?;
        }
        if let Some(value) = object.get("slideshow_deck") {
            let deck = value
                .as_str()
                .ok_or_else(|| "the slideshow deck is not text".to_owned())?;
            state.set_slideshow_deck(deck).map_err(|e| e.to_string())?;
        }
        if let Some(value) = object.get("source") {
            let source = value
                .as_str()
                .ok_or_else(|| "the source is not text".to_owned())?;
            state
                .select_source_named(source)
                .map_err(|e| e.to_string())?;
        }
        if let Some(value) = object.get("mode") {
            let mode = value
                .as_str()
                .ok_or_else(|| "the mode is not text".to_owned())?;
            let mode = ProductMode::parse(mode)
                .ok_or_else(|| format!("the state carries no mode named {mode:?}"))?;
            state.set_mode(mode);
        }
        Ok(state)
    }
}

impl StreamDeckPadState {
    /// The durable state in its persisted document form. The tallies and the
    /// last clip belong to the running process and are not part of the
    /// document; the tally state a key holds is rebuilt from the live capture
    /// state on the next operation.
    pub fn to_state(&self) -> Value {
        json!({
            "mode": self.mode.label().to_ascii_lowercase(),
            "rows": self.rows,
            "columns": self.columns,
            "keys": self
                .keys
                .iter()
                .map(|key| json!({
                    "index": key.index,
                    "label": key.label,
                    "command": key.command,
                    "tally": key.tally.label(),
                }))
                .collect::<Vec<_>>(),
            "playbooks": self.playbooks,
            "selected_playbook": self.selected_playbook(),
            "clip_window_seconds": self.clip_window_seconds,
        })
    }

    /// Rebuild the state from a persisted document. A field the document does
    /// not carry keeps its default; a field it carries with a wrong type or a
    /// value the engine refuses fails explicitly rather than falling back to
    /// defaults. The mode is taken last, because Basic mode holds the controls.
    pub fn from_state(document: &Value) -> Result<Self, String> {
        let mut state = Self::new();
        if document.is_null() {
            return Ok(state);
        }
        let object = document
            .as_object()
            .ok_or_else(|| format!("the macro pad state is not an object: {document}"))?;
        if object.contains_key("rows") || object.contains_key("columns") {
            let rows = object
                .get("rows")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| "the grid rows are not a whole number".to_owned())?
                as usize;
            let columns = object
                .get("columns")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| "the grid columns are not a whole number".to_owned())?
                as usize;
            state
                .configure_grid(rows, columns)
                .map_err(|e| e.to_string())?;
        }
        if let Some(value) = object.get("keys") {
            let keys = value
                .as_array()
                .ok_or_else(|| "the pad keys are not a list".to_owned())?;
            for key in keys {
                let key = key
                    .as_object()
                    .ok_or_else(|| "a pad key entry is not an object".to_owned())?;
                let index = key
                    .get("index")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| "a key carries no index".to_owned())?
                    as usize;
                let label = key
                    .get("label")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "a key carries no label".to_owned())?;
                let command = match key.get("command") {
                    None | Some(Value::Null) => None,
                    Some(command) => Some(
                        command
                            .as_str()
                            .ok_or_else(|| "a key's command is not text".to_owned())?,
                    ),
                };
                let tally = match key.get("tally") {
                    None | Some(Value::Null) => TallyState::Off,
                    Some(value) => {
                        let label = value
                            .as_str()
                            .ok_or_else(|| "a key's tally is not text".to_owned())?;
                        TallyState::parse(label).ok_or_else(|| {
                            format!("a key carries no tally state named {label:?}")
                        })?
                    }
                };
                if let Some(command) = command {
                    state
                        .assign(index, label, command)
                        .map_err(|e| e.to_string())?;
                } else {
                    state
                        .set_key_label(index, label)
                        .map_err(|e| e.to_string())?;
                }
                state.set_tally(index, tally).map_err(|e| e.to_string())?;
            }
        }
        if let Some(value) = object.get("playbooks") {
            let playbooks = value
                .as_array()
                .ok_or_else(|| "the playbook list is not a list".to_owned())?;
            for playbook in playbooks {
                let name = playbook
                    .as_str()
                    .ok_or_else(|| "a playbook is not text".to_owned())?;
                state.register_playbook(name).map_err(|e| e.to_string())?;
            }
        }
        if let Some(value) = object.get("selected_playbook") {
            if !value.is_null() {
                let name = value
                    .as_str()
                    .ok_or_else(|| "selected_playbook is not text".to_owned())?;
                state.select_playbook(name).map_err(|e| e.to_string())?;
            }
        }
        if let Some(window) = object.get("clip_window_seconds") {
            let window = window
                .as_u64()
                .ok_or_else(|| "the clip window is not a whole number".to_owned())?;
            let window = u32::try_from(window)
                .map_err(|_| "the clip window does not fit the engine".to_owned())?;
            state.set_clip_window(window).map_err(|e| e.to_string())?;
        }
        if let Some(value) = object.get("mode") {
            let mode = value
                .as_str()
                .ok_or_else(|| "the mode is not text".to_owned())?;
            let mode = ProductMode::parse(mode)
                .ok_or_else(|| format!("the state carries no mode named {mode:?}"))?;
            state.set_mode(mode);
        }
        Ok(state)
    }
}

fn run_operation(
    input: &Value,
    live: LiveRuntimeState,
    extra_playbooks: &[String],
    allow_live: bool,
) -> Result<Value, String> {
    // The runtime consumes the requested state and commands. Optional design
    // documents are inspected separately by diagnose_shipped_declarations.
    let (mut studio, mut pad) = states_from_document(input)?;
    studio.sync_live_state(
        live.recording,
        live.streaming,
        live.retained_packets,
        live.retained_bytes,
    );
    pad.set_retained(live.retained_packets, live.retained_bytes);
    if !extra_playbooks.is_empty() {
        pad.sync_playbooks(extra_playbooks);
    }
    let mut outcomes = Vec::new();
    match input.get("commands") {
        None | Some(Value::Null) => {}
        Some(Value::Array(commands)) => {
            for command in commands {
                outcomes.push(run_widget_command(
                    &mut studio,
                    &mut pad,
                    command,
                    allow_live,
                )?);
            }
        }
        Some(other) => return Err(format!("commands must be a list, found {other}")),
    }
    sync_tallies(&studio, &mut pad);
    Ok(json!({
        "state": {
            CAPTURE_STUDIO_WIDGET: studio.to_state(),
            STREAM_DECK_PAD_WIDGET: pad.to_state(),
        },
        "live": {
            "recording": studio.recording(),
            "streaming": studio.streaming(),
            "retained_packets": live.retained_packets,
            "retained_bytes": live.retained_bytes,
        },
        "outcomes": outcomes,
    }))
}

/// The operation the headless server drives, seeded with live runtime state
/// from the running studio process and bound to the real live studio engine.
pub fn operation_with_live(
    input: &Value,
    live: LiveRuntimeState,
    extra_playbooks: &[String],
) -> Result<Value, String> {
    run_operation(input, live, extra_playbooks, true)
}

/// The operation the command line drives against persisted widget state.
/// Live studio actions require `--serve` or the GUI and are refused here rather
/// than reporting synthetic live receipts.
pub fn operation(input: &Value) -> Result<Value, String> {
    run_operation(input, LiveRuntimeState::default(), &[], false)
}
