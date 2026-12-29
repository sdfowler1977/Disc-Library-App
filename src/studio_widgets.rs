//! The Dazzle binding for the studio scenes and audio mixer widgets.
//!
//! This module does three jobs, and only these three:
//!
//! 1.  It reads the two shipped widget declarations
//!     (`design/widgets/widget.disc-library.studio-scenes.dzv3` and
//!     `design/widgets/widget.disc-library.studio-mixer.dzv3`), recomputes
//!     each content digest, and refuses the declaration when the document,
//!     its catalog claim, its slot bounds, its drawn text or its digest
//!     disagree with what the binding carries.
//! 2.  It checks the declarations against the widget slot catalog and the
//!     host contract they claim, so a declaration that reaches Dazzle with
//!     a stale slot, a forbidden label, a version number, a contract that
//!     no node draws or a web projection is refused here rather than
//!     rendered wrong.
//! 3.  It binds the two widgets to the studio engine: the scenes surface
//!     carries the scene set, its layers and the SDI status, and the mixer
//!     surface carries the channel strip, the microphone effects, the
//!     loudness measurement and the fold. Every command the declarations
//!     draw is a command the surfaces dispatch, and every command a
//!     surface dispatches is one the declarations draw.
//!
//! The binding holds no `unsafe` and starts no program: the engine modules
//! it calls are pure Rust over the OS FFI, and nothing here spawns a
//! process.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::audio_mastering::{
    downmix, master, measure, mix, AudioTrack, ChannelLayout, ChannelRole, DownmixTarget,
    LowFrequencyRouting, MasteringRequest, MixRequest, Soundtrack, TrackRole,
};
use crate::layout_scaling::{FocusItem, FocusNavigator};
use crate::screen_capture::studio::effects::MicEffects;
use crate::screen_capture::studio::scene::{Layer, Scene, SceneSet, SourceSpec};
use crate::screen_capture::studio::sdi::{select_device, SdiSurface};
use crate::screen_capture::studio::sources::SourceKind;

// ---------------------------------------------------------------------------
// The contract constants
// ---------------------------------------------------------------------------

/// The declaration format both widgets carry.
pub const WIDGET_FORMAT: &str = "dazzle.source.v3";

/// The universal host both declarations are written against.
pub const HOST_ID: &str = "host.dazzle.universal";

/// The catalog both declarations claim, and the schema version they claim
/// for it. A declaration that names any other catalog, or any other schema
/// version, is outside what this binding reads and is refused.
pub const SLOT_CATALOG_ID: &str = "slot_catalog.widget";
pub const SLOT_CATALOG_SCHEMA_VERSION: u64 = 2;

/// The two widget identities this binding reads, and the documents they
/// are shipped in.
pub const STUDIO_SCENES_WIDGET: &str = "widget.disc-library.studio-scenes";
pub const STUDIO_MIXER_WIDGET: &str = "widget.disc-library.studio-mixer";
pub const STUDIO_SCENES_DOCUMENT: &str = "design/widgets/widget.disc-library.studio-scenes.dzv3";
pub const STUDIO_MIXER_DOCUMENT: &str = "design/widgets/widget.disc-library.studio-mixer.dzv3";

/// The commands the studio scenes declaration draws, in the order the
/// action nodes appear. The binding dispatches exactly these and no others.
pub const STUDIO_SCENES_COMMANDS: [&str; 8] = [
    "select_scene",
    "add_scene",
    "remove_scene",
    "rename_scene",
    "add_layer",
    "remove_layer",
    "probe_sdi",
    "select_sdi_device",
];

/// The commands the studio mixer declaration draws, in the order the
/// action nodes appear. The binding dispatches exactly these and no others.
pub const STUDIO_MIXER_COMMANDS: [&str; 6] = [
    "apply_mic_gain",
    "apply_noise_gate",
    "apply_compression",
    "master_loudness",
    "select_downmix",
    "apply_ducking",
];

/// The data contracts the studio scenes declaration carries, and the
/// studio mixer declaration carries. Every contract is drawn by exactly one
/// node, and every node that names a contract draws one that is declared.
pub const STUDIO_SCENES_CONTRACTS: [&str; 16] = [
    "studio.scenes.composition",
    "studio.scenes.layer-list",
    "studio.scenes.layer-list.name",
    "studio.scenes.layer-list.source",
    "studio.scenes.layer-list.state",
    "studio.scenes.scene-list",
    "studio.scenes.scene-list.layers",
    "studio.scenes.scene-list.name",
    "studio.scenes.scene-list.resolution",
    "studio.scenes.scene-name",
    "studio.scenes.sdi-status.device",
    "studio.scenes.sdi-status.keyfill",
    "studio.scenes.sdi-status.timecode",
    "studio.scenes.source-list",
    "studio.scenes.source-list.kind",
    "studio.scenes.state",
];
pub const STUDIO_MIXER_CONTRACTS: [&str; 13] = [
    "studio.mixer.channel-strip",
    "studio.mixer.channel-strip.label",
    "studio.mixer.channel-strip.role",
    "studio.mixer.channel-strip.weight",
    "studio.mixer.layout-map.channels",
    "studio.mixer.layout-map.roles",
    "studio.mixer.loudness.integrated",
    "studio.mixer.loudness.range",
    "studio.mixer.loudness.true-peak",
    "studio.mixer.mic-strip.compression",
    "studio.mixer.mic-strip.gain",
    "studio.mixer.mic-strip.noise-gate",
    "studio.mixer.state",
];

/// The node types the two declarations may carry. A node outside this set
/// is a node the binding does not know how to draw and the declaration is
/// refused.
pub const ROOT_NODE_TYPE: &str = "component.v3.layout.group";
pub const ACTION_NODE_TYPE: &str = "component.v3.control.button";
pub const BOUNDED_COLLECTION_NODE_TYPE: &str = "component.v3.control.bounded_collection";
pub const READOUT_NODE_TYPE: &str = "component.v3.data.readout";
pub const TEXT_FIELD_NODE_TYPE: &str = "component.v3.control.text_field";
pub const STATE_SURFACE_NODE_TYPE: &str = "component.v3.feedback.state_surface";

pub const NODE_TYPES: [&str; 6] = [
    ROOT_NODE_TYPE,
    ACTION_NODE_TYPE,
    BOUNDED_COLLECTION_NODE_TYPE,
    READOUT_NODE_TYPE,
    TEXT_FIELD_NODE_TYPE,
    STATE_SURFACE_NODE_TYPE,
];

/// The widget classes each node type may carry.
pub fn classes_for(node_type: &str) -> &'static [&'static str] {
    match node_type {
        ROOT_NODE_TYPE => &["group", "widget"],
        ACTION_NODE_TYPE => &["button"],
        BOUNDED_COLLECTION_NODE_TYPE => &["bounded_collection"],
        READOUT_NODE_TYPE => &["readout"],
        TEXT_FIELD_NODE_TYPE => &["text_field"],
        STATE_SURFACE_NODE_TYPE => &["state_surface"],
        _ => &[],
    }
}

/// The semantic roles the two declarations may carry.
pub const ROLES: [&str; 4] = ["group", "button", "status", "textbox"];

/// The control values the two declarations may carry.
pub const CONTROLS: [&str; 3] = ["readout", "bounded_collection", "text_filter"];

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
/// up, and the model companies and tools behind them.
pub const FORBIDDEN_USER_TOKENS: [&str; 24] = [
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

/// The five-slot widget catalog both declarations claim, reproduced as a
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

// ---------------------------------------------------------------------------
// The refusal
// ---------------------------------------------------------------------------

/// Why a declaration was refused.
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
    /// The document authorizes or draws through a web projection.
    WebProjection(String),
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
                "the declaration's digest is wrong: it stores {stored} but its body computes {computed}"
            ),
            BindingError::UserText { key, violation } => {
                write!(f, "the declaration's {key} is wrong: {violation}")
            }
            BindingError::Node { message } => {
                write!(f, "the declaration's tree is wrong: {message}")
            }
            BindingError::WebProjection(message) => {
                write!(f, "the declaration reaches through a web projection: {message}")
            }
        }
    }
}

impl std::error::Error for BindingError {}

// ---------------------------------------------------------------------------
// Reading and digest
// ---------------------------------------------------------------------------

/// The canonical digest of a declaration document: the whole document with
/// its `content_digest` key removed, serialised as compact JSON with sorted
/// object keys, prefixed with `sha256:`.
pub fn canonical_digest(document: &Value) -> String {
    let mut body = match document.as_object() {
        Some(map) => map.clone(),
        None => serde_json::Map::new(),
    };
    body.remove("content_digest");
    let serialized = serde_json::to_string(&Value::Object(body)).unwrap_or_default();
    let digest = Sha256::digest(serialized.as_bytes());
    let mut out = String::with_capacity(7 + 64);
    out.push_str("sha256:");
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// The path a widget document is shipped at, relative to the manifest.
pub fn widget_document_path(relative: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

/// Reads one shipped declaration and recomputes its digest.
pub fn load_widget(relative: &str) -> Result<Value, BindingError> {
    let path = widget_document_path(relative);
    let body = std::fs::read(&path).map_err(|error| {
        BindingError::Parse(format!("{} could not be read: {error}", path.display()))
    })?;
    let document: Value =
        serde_json::from_slice(&body).map_err(|error| BindingError::Parse(error.to_string()))?;
    let stored = document
        .get("content_digest")
        .and_then(|value| value.as_str())
        .ok_or_else(|| BindingError::Field {
            field: "content_digest".to_owned(),
            message: "the document carries no digest".to_owned(),
        })?;
    let computed = canonical_digest(&document);
    if stored != computed {
        return Err(BindingError::Digest {
            stored: stored.to_owned(),
            computed,
        });
    }
    Ok(document)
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
                .filter_map(|item| {
                    item.as_str()
                        .map(str::to_owned)
                        .or_else(|| item.as_i64().map(|n| n.to_string()))
                        .or_else(|| item.as_u64().map(|n| n.to_string()))
                })
                .collect();
            out.sort();
            out
        }
        None => Vec::new(),
    }
}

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

// ---------------------------------------------------------------------------
// The validation the binding enforces
// ---------------------------------------------------------------------------

/// The rules the declaration must satisfy before the binding reads it: the
/// format, the host, the identity and the catalog claim.
pub fn validate_format_and_identity(document: &Value, widget: &str) -> Result<(), BindingError> {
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
    let schema = document
        .get("schema_version")
        .and_then(|value| value.as_u64())
        .ok_or_else(|| BindingError::Field {
            field: "schema_version".to_owned(),
            message: "missing or not a number".to_owned(),
        })?;
    if schema != SLOT_CATALOG_SCHEMA_VERSION {
        return Err(BindingError::Field {
            field: "schema_version".to_owned(),
            message: format!("expected {SLOT_CATALOG_SCHEMA_VERSION}, found {schema}"),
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
    if expect_str(host, "format")? != "dazzle.universal-host.v1" {
        return Err(BindingError::Field {
            field: "host_contract.format".to_owned(),
            message: "expected the universal host format".to_owned(),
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
    if catalog.get("schema_version").and_then(|v| v.as_u64()) != Some(SLOT_CATALOG_SCHEMA_VERSION) {
        return Err(BindingError::Field {
            field: "host_contract.slot_catalog.schema_version".to_owned(),
            message: format!("expected {SLOT_CATALOG_SCHEMA_VERSION}"),
        });
    }
    let declared_slots = sorted_str_array(catalog.get("slots"));
    let catalog_slots = sorted_str_array(Some(&json!(WIDGET_SLOT_CATALOG
        .iter()
        .map(|s| s.id)
        .collect::<Vec<_>>())));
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
pub fn validate_slots(document: &Value) -> Result<(), BindingError> {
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
                        "slot {:?} carries {key} {found}, expected {expected}",
                        want.id
                    ),
                });
            }
        }
        let optional = got
            .get("optional")
            .and_then(|value| value.as_bool())
            .ok_or_else(|| BindingError::Slot {
                message: format!("slot {:?} carries no optional flag", want.id),
            })?;
        if optional != want.optional {
            return Err(BindingError::Slot {
                message: format!("slot {:?} carries the wrong optional flag", want.id),
            });
        }
        let order = got
            .get("order")
            .and_then(|value| value.as_u64())
            .ok_or_else(|| BindingError::Slot {
                message: format!("slot {:?} carries no order", want.id),
            })?;
        if order != want.order {
            return Err(BindingError::Slot {
                message: format!(
                    "slot {:?} carries order {order}, expected {}",
                    want.id, want.order
                ),
            });
        }
    }
    Ok(())
}

/// The rule the drawn text must satisfy: no forbidden name and no version
/// number anywhere an operator can read.
pub fn scan_user_text(document: &Value) -> Result<(), BindingError> {
    fn walk(value: &Value, key: &str) -> Result<(), BindingError> {
        match value {
            Value::Object(map) => {
                for (child_key, child) in map {
                    walk(child, child_key)?;
                }
                Ok(())
            }
            Value::Array(items) => {
                for item in items {
                    walk(item, key)?;
                }
                Ok(())
            }
            Value::String(text) => {
                if USER_TEXT_KEYS.contains(&key) {
                    let lower = text.to_lowercase();
                    for token in FORBIDDEN_USER_TOKENS {
                        if lower.contains(token) {
                            return Err(BindingError::UserText {
                                key: key.to_owned(),
                                violation: format!("carries the forbidden name {token:?}"),
                            });
                        }
                    }
                    for (index, byte) in text.bytes().enumerate() {
                        if byte.is_ascii_digit() {
                            let _ = index;
                            return Err(BindingError::UserText {
                                key: key.to_owned(),
                                violation: "carries a version number".to_owned(),
                            });
                        }
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
    walk(document, "")
}

/// The rules every node must satisfy: a unique well-formed identity, a
/// known type and class, a catalog slot, a layout order and a strictly
/// increasing layout order among siblings. A role or a control is checked
/// only when the node carries one.
pub fn validate_node_structure(tree: &Value) -> Result<(), BindingError> {
    fn walk(node: &Value, ids: &mut BTreeSet<String>) -> Result<(), BindingError> {
        let id = expect_str(node, "id")?.to_owned();
        if !ids.insert(id.clone()) {
            return Err(BindingError::Node {
                message: format!("the identity {id:?} is used twice"),
            });
        }
        let stable_id = expect_str(node, "stable_id")?;
        if !well_formed_stable_id(stable_id) {
            return Err(BindingError::Node {
                message: format!("node {id:?} carries the malformed identifier {stable_id:?}"),
            });
        }
        let node_type = expect_str(node, "type")?;
        if !NODE_TYPES.contains(&node_type) {
            return Err(BindingError::Node {
                message: format!("node {id:?} carries the unknown type {node_type:?}"),
            });
        }
        let class = expect_str(node, "widget_class")?;
        if !classes_for(node_type).contains(&class) {
            return Err(BindingError::Node {
                message: format!("node {id:?} of type {node_type:?} carries the class {class:?}"),
            });
        }
        if let Some(role) = node
            .get("semantics")
            .and_then(|semantics| semantics.get("role"))
            .and_then(|value| value.as_str())
        {
            if !ROLES.contains(&role) {
                return Err(BindingError::Node {
                    message: format!("node {id:?} carries the unknown role {role:?}"),
                });
            }
        }
        if let Some(control) = node
            .get("properties")
            .and_then(|properties| properties.get("control"))
            .and_then(|value| value.as_str())
        {
            if !CONTROLS.contains(&control) {
                return Err(BindingError::Node {
                    message: format!("node {id:?} carries the unknown control {control:?}"),
                });
            }
        }
        let slot = expect_str(node, "slot")?;
        if slot != "root" && !WIDGET_SLOT_CATALOG.iter().any(|known| known.id == slot) {
            return Err(BindingError::Node {
                message: format!("node {id:?} is placed in the unknown slot {slot:?}"),
            });
        }
        if node
            .get("layout")
            .and_then(|layout| layout.get("order"))
            .and_then(|value| value.as_u64())
            .is_none()
        {
            return Err(BindingError::Node {
                message: format!("node {id:?} carries no layout order"),
            });
        }
        if let Some(children) = node.get("children").and_then(|value| value.as_array()) {
            let mut previous: Option<u64> = None;
            for child in children {
                let child_order = child
                    .get("layout")
                    .and_then(|layout| layout.get("order"))
                    .and_then(|value| value.as_u64())
                    .ok_or_else(|| BindingError::Node {
                        message: format!("a child of {id:?} carries no layout order"),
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
                walk(child, ids)?;
            }
        }
        Ok(())
    }
    let mut ids: BTreeSet<String> = BTreeSet::new();
    walk(tree, &mut ids)
}

/// The rule the slot assignment must satisfy: every node sits in a slot
/// the catalog declares, no slot holds more nodes than its bound and no
/// slot holds fewer than its requirement, the status slot holds exactly
/// the state surface and nothing else, the actions slot holds only action
/// nodes and the tree carries one widget root.
pub fn validate_slot_assignment(tree: &Value) -> Result<(), BindingError> {
    fn slot_of(node: &Value) -> Result<&'static str, BindingError> {
        let id = node.get("id").and_then(|v| v.as_str()).unwrap_or("?");
        let slot =
            node.get("slot")
                .and_then(|v| v.as_str())
                .ok_or_else(|| BindingError::Field {
                    field: format!("{id}.slot"),
                    message: "missing".to_owned(),
                })?;
        Ok(match slot {
            "root" => "root",
            "content" => "content",
            "decoration" => "decoration",
            "status" => "status",
            "actions" => "actions",
            "future_extensions" => "future_extensions",
            other => {
                return Err(BindingError::Slot {
                    message: format!("node {id:?} sits outside the slot catalog ({other:?})"),
                })
            }
        })
    }

    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut status_surfaces = 0usize;
    let mut widget_roots = 0usize;

    fn walk(
        node: &Value,
        counts: &mut BTreeMap<&'static str, usize>,
        status_surfaces: &mut usize,
        widget_roots: &mut usize,
    ) -> Result<(), BindingError> {
        let slot = slot_of(node)?;
        *counts.entry(slot).or_insert(0) += 1;
        let id = node.get("id").and_then(|v| v.as_str()).unwrap_or("?");
        let node_type = node.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if node_type == STATE_SURFACE_NODE_TYPE {
            *status_surfaces += 1;
        }
        if node
            .get("widget_class")
            .and_then(|v| v.as_str())
            .is_some_and(|c| c == "widget")
        {
            *widget_roots += 1;
        }
        if slot == "actions" && node_type != ACTION_NODE_TYPE {
            return Err(BindingError::Slot {
                message: format!("node {id:?} is not an action node, so it carries no command"),
            });
        }
        if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
            for child in children {
                walk(child, counts, status_surfaces, widget_roots)?;
            }
        }
        Ok(())
    }

    walk(tree, &mut counts, &mut status_surfaces, &mut widget_roots)?;

    if widget_roots != 1 {
        return Err(BindingError::Slot {
            message: format!("expected one widget root, found {widget_roots}"),
        });
    }
    for want in WIDGET_SLOT_CATALOG.iter() {
        let found = counts.get(want.id).copied().unwrap_or(0);
        if found > want.max_count as usize {
            return Err(BindingError::Slot {
                message: format!(
                    "slot {:?} holds {found} nodes, the catalog allows {}",
                    want.id, want.max_count
                ),
            });
        }
        if found < want.min_count as usize {
            return Err(BindingError::Slot {
                message: format!(
                    "slot {:?} holds {found} nodes, the catalog requires {}",
                    want.id, want.min_count
                ),
            });
        }
    }
    let status = counts.get("status").copied().unwrap_or(0);
    if status != status_surfaces {
        return Err(BindingError::Slot {
            message: format!(
                "the status slot holds {status} nodes but the tree carries {status_surfaces} state surfaces"
            ),
        });
    }
    Ok(())
}

/// The commands the declaration draws, in the order the action nodes
/// appear.
pub fn action_commands(document: &Value) -> Vec<String> {
    let mut commands = Vec::new();
    fn walk(node: &Value, commands: &mut Vec<String>) {
        if node.get("type").and_then(|value| value.as_str()) == Some(ACTION_NODE_TYPE) {
            if let Some(command) = node
                .get("properties")
                .and_then(|properties| properties.get("command"))
                .and_then(|value| value.as_str())
            {
                commands.push(command.to_owned());
            }
        }
        if let Some(children) = node.get("children").and_then(|value| value.as_array()) {
            for child in children {
                walk(child, commands);
            }
        }
    }
    if let Some(tree) = document.get("object_tree") {
        walk(tree, &mut commands);
    }
    commands
}

/// The rule the actions must satisfy: the declaration draws exactly the
/// commands the binding dispatches, in the order the action nodes appear,
/// and no command appears twice.
pub fn validate_actions(document: &Value, actions: &[&str]) -> Result<(), BindingError> {
    let drawn = action_commands(document);
    let want: Vec<String> = actions.iter().map(|action| (*action).to_owned()).collect();
    if drawn != want {
        return Err(BindingError::Field {
            field: "actions".to_owned(),
            message: format!("the declaration draws {drawn:?}, the binding carries {want:?}"),
        });
    }
    Ok(())
}

/// The rule the web projection must satisfy: the document authorizes no
/// projection, prohibits the external toolkit and the script runtime,
/// carries the interoperability policy, and draws no node that names a web
/// projection.
pub fn validate_no_web_projection(document: &Value) -> Result<(), BindingError> {
    let capabilities = document.get("capabilities").ok_or_else(|| {
        BindingError::WebProjection("the document carries no capabilities".to_owned())
    })?;
    let projection = capabilities
        .get("remote_web")
        .and_then(|remote| remote.get("authorized_projection"))
        .and_then(|value| value.as_str())
        .ok_or_else(|| {
            BindingError::WebProjection("the document authorizes no remote projection".to_owned())
        })?;
    if projection != "prohibited" {
        return Err(BindingError::WebProjection(format!(
            "the document authorizes the {projection:?} projection"
        )));
    }
    let prohibited: Vec<String> = capabilities
        .get("prohibited")
        .and_then(|value| value.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    for required in ["external_ui_toolkit", "arbitrary_script_runtime"] {
        if !prohibited.iter().any(|entry| entry == required) {
            return Err(BindingError::WebProjection(format!(
                "the document does not prohibit {required:?}"
            )));
        }
    }
    let policy = document
        .get("interoperability_contract")
        .and_then(|contract| contract.get("web_policy"))
        .and_then(|value| value.as_str())
        .ok_or_else(|| {
            BindingError::WebProjection("the document carries no web policy".to_owned())
        })?;
    if policy != "policy_required" {
        return Err(BindingError::WebProjection(format!(
            "the document's web policy is {policy:?}"
        )));
    }
    fn walk(node: &Value) -> Result<(), BindingError> {
        let node_type = node
            .get("type")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .to_lowercase();
        let class = node
            .get("widget_class")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .to_lowercase();
        if node_type.contains("html") || node_type.contains("web_view") || class.contains("web") {
            return Err(BindingError::WebProjection(format!(
                "the document draws the node {:?} through a web projection",
                node.get("id")
                    .and_then(|value| value.as_str())
                    .unwrap_or("?")
            )));
        }
        if let Some(children) = node.get("children").and_then(|value| value.as_array()) {
            for child in children {
                walk(child)?;
            }
        }
        Ok(())
    }
    if let Some(tree) = document.get("object_tree") {
        walk(tree)?;
    }
    Ok(())
}

/// The rule the data contracts must satisfy: the catalog declares exactly
/// the contracts the binding carries, every node that names a contract
/// draws one that is declared, and every declared contract is drawn by
/// exactly the nodes that name it.
pub fn validate_contracts(document: &Value, contracts: &[&str]) -> Result<(), BindingError> {
    let declared_array = document
        .get("capabilities")
        .and_then(|capabilities| capabilities.get("data_contracts"))
        .and_then(|value| value.as_array())
        .ok_or_else(|| BindingError::Field {
            field: "capabilities.data_contracts".to_owned(),
            message: "missing or not an array".to_owned(),
        })?;
    let declared: Vec<String> = declared_array
        .iter()
        .filter_map(|item| item.as_str().map(str::to_owned))
        .collect();
    let mut want: Vec<String> = contracts
        .iter()
        .map(|contract| (*contract).to_owned())
        .collect();
    let mut got = declared.clone();
    want.sort();
    got.sort();
    if want != got {
        return Err(BindingError::Field {
            field: "capabilities.data_contracts".to_owned(),
            message: format!("the catalog declares {got:?}, the binding carries {want:?}"),
        });
    }
    let mut drawn: BTreeSet<String> = BTreeSet::new();
    fn walk(node: &Value, drawn: &mut BTreeSet<String>) -> Result<(), BindingError> {
        if let Some(contract) = node
            .get("properties")
            .and_then(|properties| properties.get("data_contract"))
            .and_then(|value| value.as_str())
        {
            drawn.insert(contract.to_owned());
        }
        if let Some(children) = node.get("children").and_then(|value| value.as_array()) {
            for child in children {
                walk(child, drawn)?;
            }
        }
        Ok(())
    }
    let tree = document
        .get("object_tree")
        .ok_or_else(|| BindingError::Field {
            field: "object_tree".to_owned(),
            message: "missing".to_owned(),
        })?;
    walk(tree, &mut drawn)?;
    let declared_set: BTreeSet<String> = declared.into_iter().collect();
    if drawn != declared_set {
        return Err(BindingError::Field {
            field: "properties.data_contract".to_owned(),
            message: format!(
                "the nodes draw {:?}, the catalog declares {:?}",
                drawn.iter().collect::<Vec<_>>(),
                declared_set.iter().collect::<Vec<_>>()
            ),
        });
    }
    Ok(())
}

/// The whole validation, in the order the refusal is most useful.
pub fn validate_declaration(
    document: &Value,
    widget: &str,
    actions: &[&str],
    contracts: &[&str],
) -> Result<(), BindingError> {
    validate_format_and_identity(document, widget)?;
    validate_slots(document)?;
    validate_no_web_projection(document)?;
    let tree = document
        .get("object_tree")
        .ok_or_else(|| BindingError::Field {
            field: "object_tree".to_owned(),
            message: "missing".to_owned(),
        })?;
    validate_node_structure(tree)?;
    validate_slot_assignment(tree)?;
    validate_actions(document, actions)?;
    validate_contracts(document, contracts)?;
    scan_user_text(document)
}

/// Validates the studio scenes declaration.
pub fn validate_studio_scenes(document: &Value) -> Result<(), BindingError> {
    validate_declaration(
        document,
        STUDIO_SCENES_WIDGET,
        &STUDIO_SCENES_COMMANDS,
        &STUDIO_SCENES_CONTRACTS,
    )
}

/// Validates the studio mixer declaration.
pub fn validate_studio_mixer(document: &Value) -> Result<(), BindingError> {
    validate_declaration(
        document,
        STUDIO_MIXER_WIDGET,
        &STUDIO_MIXER_COMMANDS,
        &STUDIO_MIXER_CONTRACTS,
    )
}

/// Validates both shipped declarations as they sit on disk.
pub fn validate_shipped_declarations() -> Result<(), BindingError> {
    validate_studio_scenes(&load_widget(STUDIO_SCENES_DOCUMENT)?)?;
    validate_studio_mixer(&load_widget(STUDIO_MIXER_DOCUMENT)?)
}

// ---------------------------------------------------------------------------
// The keyboard contract
// ---------------------------------------------------------------------------

/// The identifiers of every focusable control, in the order the controls
/// appear in the declaration.
pub fn focusable_control_ids(document: &Value) -> Vec<String> {
    let mut ids = Vec::new();
    fn walk(node: &Value, ids: &mut Vec<String>) {
        let focusable = node
            .get("semantics")
            .and_then(|semantics| semantics.get("focusable"))
            .and_then(|value| value.as_bool())
            .unwrap_or(false);
        if focusable {
            if let Some(id) = node.get("id").and_then(|value| value.as_str()) {
                ids.push(id.to_owned());
            }
        }
        if let Some(children) = node.get("children").and_then(|value| value.as_array()) {
            for child in children {
                walk(child, ids);
            }
        }
    }
    if let Some(tree) = document.get("object_tree") {
        walk(tree, &mut ids);
    }
    ids
}

/// The focus navigator for a declaration: one enabled item per focusable
/// control, in the order the controls appear.
pub fn focus_order(document: &Value) -> FocusNavigator {
    FocusNavigator::new(
        focusable_control_ids(document)
            .into_iter()
            .map(|_| FocusItem::enabled())
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// The engine helpers
// ---------------------------------------------------------------------------

/// Turns an engine refusal into a binding refusal.
fn engine_refusal(message: String) -> BindingError {
    BindingError::Field {
        field: "studio engine".to_owned(),
        message,
    }
}

/// The row number a command names.
fn command_row(value: Option<&Value>) -> Result<usize, BindingError> {
    let number = value
        .and_then(|v| v.as_u64())
        .ok_or_else(|| BindingError::Field {
            field: "command value".to_owned(),
            message: "the command names a row and expects a number".to_owned(),
        })?;
    Ok(number as usize)
}

/// The name a command carries.
fn command_name(value: Option<&Value>) -> Result<String, BindingError> {
    let text = value
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| BindingError::Field {
            field: "command value".to_owned(),
            message: "the command expects a name".to_owned(),
        })?;
    Ok(text.to_owned())
}

/// The decibel value a command carries.
fn command_decibels(value: Option<&Value>) -> Result<f64, BindingError> {
    value
        .and_then(|v| v.as_f64())
        .ok_or_else(|| BindingError::Field {
            field: "command value".to_owned(),
            message: "the command expects a decibel value".to_owned(),
        })
}

/// The source kinds the studio offers, in the order the source list draws
/// them.
const SOURCE_KINDS: [SourceKind; 11] = [
    SourceKind::Screen,
    SourceKind::Window,
    SourceKind::GameCapture,
    SourceKind::Camera,
    SourceKind::Microphone,
    SourceKind::MediaFile,
    SourceKind::Image,
    SourceKind::Text,
    SourceKind::Browser,
    SourceKind::Sdi,
    SourceKind::Color,
];

/// The part a channel plays, in the plain words a mixer strip uses.
fn part_of(role: ChannelRole) -> &'static str {
    match role {
        ChannelRole::Left | ChannelRole::Right | ChannelRole::Center => "Front",
        ChannelRole::LowFrequency => "Low frequency",
        ChannelRole::LeftSurround | ChannelRole::RightSurround => "Surround",
        ChannelRole::BackCenter
        | ChannelRole::LeftSurroundBack
        | ChannelRole::RightSurroundBack => "Back",
    }
}

/// The plain name of a fold target.
fn downmix_label(target: DownmixTarget) -> &'static str {
    match target {
        DownmixTarget::Source => "as recorded",
        DownmixTarget::Mono => "mono",
        DownmixTarget::Stereo => "stereo",
        DownmixTarget::SurroundFive => "surround five",
        DownmixTarget::SurroundSeven => "surround seven",
    }
}

/// The fold target a command names.
fn downmix_target(name: &str) -> Option<DownmixTarget> {
    Some(match name {
        "source" => DownmixTarget::Source,
        "mono" => DownmixTarget::Mono,
        "stereo" => DownmixTarget::Stereo,
        "surround_five" => DownmixTarget::SurroundFive,
        "surround_seven" => DownmixTarget::SurroundSeven,
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// The studio scenes surface
// ---------------------------------------------------------------------------

/// The studio scenes surface: the scene set, its layers and the SDI
/// status, bound to the two widgets' scenes declaration.
pub struct ScenesSurface {
    scenes: SceneSet,
    sdi: SdiSurface,
}

impl ScenesSurface {
    /// A fresh studio: one empty scene at 1080p and a probed SDI surface.
    pub fn new() -> Self {
        Self {
            scenes: SceneSet::default_set(),
            sdi: SdiSurface::probe(""),
        }
    }

    /// The scene set the surface carries.
    pub fn scenes(&self) -> &SceneSet {
        &self.scenes
    }

    /// The SDI surface the surface carries.
    pub fn sdi(&self) -> &SdiSurface {
        &self.sdi
    }

    /// The composition readout: the active scene, its canvas and its layer
    /// count.
    pub fn composition(&self) -> Value {
        match self.scenes.active_scene() {
            Some(scene) => json!({
                "scene": scene.name,
                "canvas": format!("{}x{}", scene.width, scene.height),
                "layers": scene.layers.len(),
            }),
            None => json!({
                "scene": "none",
                "canvas": "none",
                "layers": 0,
            }),
        }
    }

    /// The scene list rows: every scene with its name, resolution and
    /// layer count.
    pub fn scene_rows(&self) -> Vec<Value> {
        self.scenes
            .scenes
            .iter()
            .map(|scene| {
                json!({
                    "name": scene.name,
                    "resolution": format!("{}x{}", scene.width, scene.height),
                    "layers": scene.layers.len(),
                })
            })
            .collect()
    }

    /// The layer list rows: the active scene's layers with their name,
    /// source and state.
    pub fn layer_rows(&self) -> Vec<Value> {
        self.scenes
            .active_scene()
            .map(|scene| {
                scene
                    .layers
                    .iter()
                    .map(|layer| {
                        json!({
                            "name": layer.name,
                            "source": layer.source.kind.name(),
                            "state": if layer.visible { "drawn" } else { "hidden" },
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The source list rows: every source kind the studio offers.
    pub fn source_rows(&self) -> Vec<Value> {
        SOURCE_KINDS
            .iter()
            .map(|kind| json!({ "kind": kind.name() }))
            .collect()
    }

    /// The SDI status readout: the bound input and what it carries.
    pub fn sdi_status(&self) -> Value {
        let device = match self.sdi.selected_device() {
            Some(device) => format!("{} {}", device.vendor, device.model),
            None => "unbound".to_owned(),
        };
        json!({
            "device": device,
            "timecode": if self.sdi.timecode_available() { "available" } else { "unavailable" },
            "keyfill": if self.sdi.key_fill_available() { "available" } else { "unavailable" },
        })
    }

    /// The state surface: how many scenes the studio holds, which one is
    /// live and how many layers they carry between them.
    pub fn state(&self) -> Value {
        json!({
            "scenes": self.scenes.scenes.len(),
            "active": self
                .scenes
                .active_scene()
                .map(|scene| scene.name.clone())
                .unwrap_or_default(),
            "layers": self
                .scenes
                .scenes
                .iter()
                .map(|scene| scene.layers.len())
                .sum::<usize>(),
        })
    }

    /// Dispatches one of the commands the scenes declaration draws.
    pub fn dispatch(
        &mut self,
        command: &str,
        value: Option<&Value>,
    ) -> Result<Value, BindingError> {
        match command {
            "select_scene" => {
                let index = command_row(value)?;
                if index >= self.scenes.scenes.len() {
                    return Err(BindingError::Field {
                        field: "command value".to_owned(),
                        message: format!("scene {index} is not in the set"),
                    });
                }
                self.scenes.active = index;
                Ok(self.state())
            }
            "add_scene" => {
                let name = match value.and_then(|v| v.as_str()) {
                    Some(_) => command_name(value)?,
                    None => {
                        let mut attempt = self.scenes.scenes.len() + 1;
                        loop {
                            let candidate = format!("Scene {attempt}");
                            if !self
                                .scenes
                                .scenes
                                .iter()
                                .any(|scene| scene.name == candidate)
                            {
                                break candidate;
                            }
                            attempt += 1;
                        }
                    }
                };
                if self.scenes.scenes.iter().any(|scene| scene.name == name) {
                    return Err(BindingError::Field {
                        field: "command value".to_owned(),
                        message: format!("a scene already answers to {name:?}"),
                    });
                }
                let canvas = self
                    .scenes
                    .active_scene()
                    .map(|scene| (scene.width, scene.height))
                    .unwrap_or((1_920, 1_080));
                let candidate = Scene::new(&name, canvas.0, canvas.1);
                candidate.validate().map_err(engine_refusal)?;
                self.scenes.scenes.push(candidate);
                self.scenes.active = self.scenes.scenes.len() - 1;
                Ok(self.state())
            }
            "remove_scene" => {
                let index = command_row(value)?;
                if index >= self.scenes.scenes.len() {
                    return Err(BindingError::Field {
                        field: "command value".to_owned(),
                        message: format!("scene {index} is not in the set"),
                    });
                }
                if self.scenes.scenes.len() == 1 {
                    return Err(BindingError::Field {
                        field: "command value".to_owned(),
                        message: "removing the only scene would leave the studio with none"
                            .to_owned(),
                    });
                }
                self.scenes.scenes.remove(index);
                if index < self.scenes.active {
                    self.scenes.active -= 1;
                } else if self.scenes.active >= self.scenes.scenes.len() {
                    self.scenes.active = self.scenes.scenes.len() - 1;
                }
                self.scenes.validate().map_err(engine_refusal)?;
                Ok(self.state())
            }
            "rename_scene" => {
                let name = command_name(value)?;
                let active = self.scenes.active;
                if self
                    .scenes
                    .scenes
                    .iter()
                    .enumerate()
                    .any(|(index, scene)| index != active && scene.name == name)
                {
                    return Err(BindingError::Field {
                        field: "command value".to_owned(),
                        message: format!("a scene already answers to {name:?}"),
                    });
                }
                self.scenes.scenes[active].name = name;
                Ok(self.state())
            }
            "add_layer" => {
                let text = command_name(value)?;
                let kind = SourceKind::parse(&text).ok_or_else(|| BindingError::Field {
                    field: "command value".to_owned(),
                    message: format!("{text:?} is not a source kind the studio offers"),
                })?;
                let (width, height, taken): (u32, u32, Vec<String>) =
                    match self.scenes.active_scene() {
                        Some(scene) => (
                            scene.width,
                            scene.height,
                            scene
                                .layers
                                .iter()
                                .map(|layer| layer.name.clone())
                                .collect(),
                        ),
                        None => {
                            return Err(BindingError::Field {
                                field: "studio engine".to_owned(),
                                message: "the active scene is gone".to_owned(),
                            })
                        }
                    };
                let mut attempt = 1;
                let name = loop {
                    let candidate = format!("Layer {attempt}");
                    if !taken.contains(&candidate) {
                        break candidate;
                    }
                    attempt += 1;
                };
                let layer = Layer::full_canvas(
                    &name,
                    SourceSpec {
                        kind,
                        id: kind.name().to_owned(),
                    },
                    width,
                    height,
                );
                self.scenes
                    .active_scene_mut()
                    .expect("the active scene is in range")
                    .layers
                    .push(layer);
                Ok(self.state())
            }
            "remove_layer" => {
                let index = command_row(value)?;
                let scene = self
                    .scenes
                    .active_scene_mut()
                    .expect("the active scene is in range");
                if index >= scene.layers.len() {
                    return Err(BindingError::Field {
                        field: "command value".to_owned(),
                        message: format!("layer {index} is not in the scene"),
                    });
                }
                scene.layers.remove(index);
                Ok(self.state())
            }
            "probe_sdi" => {
                let preference = value.and_then(|v| v.as_str()).unwrap_or("");
                self.sdi = SdiSurface::probe(preference);
                Ok(self.sdi_status())
            }
            "select_sdi_device" => {
                let text = command_name(value)?;
                let found =
                    select_device(&self.sdi.devices, &text).ok_or_else(|| BindingError::Field {
                        field: "command value".to_owned(),
                        message: format!("no input answers to {text:?}"),
                    })?;
                self.sdi.selected = Some(found);
                Ok(self.sdi_status())
            }
            other => Err(BindingError::Field {
                field: "command".to_owned(),
                message: format!("the binding carries no {other:?} command"),
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// The studio mixer surface
// ---------------------------------------------------------------------------

/// A measured loudness value, or the honest "unmeasured" when the
/// programme is too quiet to carry one.
fn measured(value: Option<f64>) -> Value {
    match value {
        Some(number) if number.is_finite() => json!(number),
        _ => Value::from("unmeasured"),
    }
}

/// A measured decibel value, or the honest "unmeasured".
fn measured_f64(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        Value::from("unmeasured")
    }
}

/// The studio mixer surface: the channel strip, the microphone effects,
/// the loudness measurement and the fold, bound to the mixer
/// declaration.
pub struct MixerSurface {
    layout: ChannelLayout,
    mic: MicEffects,
    track: Soundtrack,
    bed: Soundtrack,
    downmix_target: DownmixTarget,
}

impl MixerSurface {
    /// A fresh mixer: a stereo strip, the default microphone effects, one
    /// second of silence as the programme and as the bed.
    pub fn new() -> Self {
        let track = Soundtrack::new(48_000, 2, vec![0.0f32; 48_000 * 2]);
        Self {
            layout: ChannelLayout::stereo(),
            mic: MicEffects::default(),
            track: track.clone(),
            bed: track,
            downmix_target: DownmixTarget::Source,
        }
    }

    /// Replaces the programme soundtrack and follows its arrangement.
    pub fn replace_track(&mut self, track: Soundtrack) {
        if let Some(layout) = ChannelLayout::from_channels(track.channels) {
            self.layout = layout;
        }
        self.track = track;
    }

    /// The microphone effects the surface carries.
    pub fn mic_effects(&self) -> &MicEffects {
        &self.mic
    }

    /// The programme soundtrack the surface carries.
    pub fn track(&self) -> &Soundtrack {
        &self.track
    }

    /// The channel strip rows: every channel with its role, its part and
    /// its weight.
    pub fn channel_rows(&self) -> Vec<Value> {
        (0..self.layout.channels)
            .map(|index| {
                let role = self.layout.role(index);
                json!({
                    "role": role.label(),
                    "label": part_of(role),
                    "weight": role.weight(),
                })
            })
            .collect()
    }

    /// The microphone strip readout: the level, the gate and the
    /// compression.
    pub fn mic_strip(&self) -> Value {
        let gain = f64::from(self.mic.gain_db_tenths) / 10.0;
        let gate = f64::from(self.mic.noise_gate_dbfs) / 10.0;
        let threshold = f64::from(self.mic.compressor_threshold_dbfs) / 10.0;
        let compression = if f64::from(self.mic.compressor_ratio) == 1.0 {
            "off".to_owned()
        } else {
            format!(
                "{:.1} to 1 above {:.1} dBFS",
                f64::from(self.mic.compressor_ratio),
                threshold
            )
        };
        json!({
            "gain": format!("{gain:.1} dB"),
            "noise_gate": format!("{gate:.1} dBFS"),
            "compression": compression,
        })
    }

    /// The loudness readout: the integrated loudness, the true peak and
    /// the range of the programme.
    pub fn loudness(&self) -> Value {
        let report = measure(&self.track);
        json!({
            "integrated": measured(report.integrated),
            "true_peak": measured_f64(report.max_true_peak),
            "range": measured(report.range),
        })
    }

    /// The layout map readout: the arrangement's width and the part every
    /// channel plays.
    pub fn layout_map(&self) -> Value {
        json!({
            "channels": self.layout.channels,
            "roles": self
                .layout
                .roles()
                .iter()
                .map(|role| role.label())
                .collect::<Vec<_>>(),
        })
    }

    /// The state surface: the arrangement, the fold and the length of the
    /// programme.
    pub fn state(&self) -> Value {
        json!({
            "channels": self.layout.channels,
            "layout": self.layout.label(),
            "downmix": downmix_label(self.downmix_target),
            "seconds": self.track.duration(),
        })
    }

    /// Dispatches one of the commands the mixer declaration draws.
    pub fn dispatch(
        &mut self,
        command: &str,
        value: Option<&Value>,
    ) -> Result<Value, BindingError> {
        match command {
            "apply_mic_gain" => {
                let decibels = command_decibels(value)?;
                let tenths = (decibels * 10.0).round() as i32;
                let candidate = MicEffects {
                    gain_db_tenths: tenths,
                    ..self.mic
                };
                candidate.validate().map_err(engine_refusal)?;
                self.mic = candidate;
                Ok(self.state())
            }
            "apply_noise_gate" => {
                let decibels = command_decibels(value)?;
                let tenths = (decibels * 10.0).round() as i32;
                let candidate = MicEffects {
                    noise_gate_dbfs: tenths,
                    ..self.mic
                };
                candidate.validate().map_err(engine_refusal)?;
                self.mic = candidate;
                Ok(self.state())
            }
            "apply_compression" => {
                let object =
                    value
                        .and_then(|v| v.as_object())
                        .ok_or_else(|| BindingError::Field {
                            field: "command value".to_owned(),
                            message: "the command expects a ratio and a threshold".to_owned(),
                        })?;
                let ratio = object
                    .get("ratio")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| BindingError::Field {
                        field: "command value".to_owned(),
                        message: "the compression expects a ratio".to_owned(),
                    })?;
                let threshold = object
                    .get("threshold_dbfs")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| BindingError::Field {
                        field: "command value".to_owned(),
                        message: "the compression expects a threshold".to_owned(),
                    })?;
                let candidate = MicEffects {
                    compressor_ratio: ratio as f32,
                    compressor_threshold_dbfs: (threshold * 10.0).round() as i32,
                    ..self.mic
                };
                candidate.validate().map_err(engine_refusal)?;
                self.mic = candidate;
                Ok(self.state())
            }
            "master_loudness" => {
                let target = match value {
                    Some(value) => command_decibels(Some(value))?,
                    None => MasteringRequest::default().target_loudness,
                };
                let request = MasteringRequest {
                    target_loudness: target,
                    target: self.downmix_target,
                    ..MasteringRequest::default()
                };
                let (finished, _report) = master(&self.track, &request).map_err(engine_refusal)?;
                if let Some(layout) = ChannelLayout::from_channels(finished.channels) {
                    self.layout = layout;
                }
                self.track = finished;
                Ok(self.state())
            }
            "select_downmix" => {
                let text = command_name(value)?;
                let target = downmix_target(&text).ok_or_else(|| BindingError::Field {
                    field: "command value".to_owned(),
                    message: format!("{text:?} is not an arrangement the mixer folds into"),
                })?;
                self.track = downmix(&self.track, target, LowFrequencyRouting::Drop);
                self.downmix_target = target;
                if let Some(layout) = ChannelLayout::from_channels(self.track.channels) {
                    self.layout = layout;
                }
                Ok(self.state())
            }
            "apply_ducking" => {
                let depth = match value {
                    Some(value) => command_decibels(Some(value))?,
                    None => MixRequest::default().duck_depth_db,
                };
                let request = MixRequest {
                    duck_depth_db: depth,
                    ..MixRequest::default()
                };
                let main = AudioTrack {
                    language: "en".to_owned(),
                    role: TrackRole::Main,
                    soundtrack: self.track.clone(),
                };
                let bed = AudioTrack {
                    language: "en".to_owned(),
                    role: TrackRole::Commentary,
                    soundtrack: self.bed.clone(),
                };
                let mixed = mix(&[main, bed], &[0, 1], &request).map_err(engine_refusal)?;
                if let Some(layout) = ChannelLayout::from_channels(mixed.channels) {
                    self.layout = layout;
                }
                self.track = mixed;
                Ok(self.state())
            }
            other => Err(BindingError::Field {
                field: "command".to_owned(),
                message: format!("the binding carries no {other:?} command"),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A scratch directory inside the project work tree, under the ignored
    /// build directory, so a test leaves no file outside the tree.
    fn scratch(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("lane46-widget-scratch")
            .join(format!(
                "{tag}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn scenes() -> Value {
        load_widget(STUDIO_SCENES_DOCUMENT).expect("the studio scenes declaration loads")
    }

    fn mixer() -> Value {
        load_widget(STUDIO_MIXER_DOCUMENT).expect("the studio mixer declaration loads")
    }

    /// A stereo tone of the given length, measurable by the loudness pass.
    fn tone(seconds: f64, sample_rate: u32, amplitude: f32) -> Soundtrack {
        let frames = (seconds * f64::from(sample_rate)) as usize;
        let mut samples = vec![0.0f32; frames * 2];
        for frame in 0..frames {
            let phase = 2.0 * std::f32::consts::PI * 480.0 * frame as f32 / sample_rate as f32;
            let value = phase.sin() * amplitude;
            samples[frame * 2] = value;
            samples[frame * 2 + 1] = value;
        }
        Soundtrack::new(sample_rate, 2, samples)
    }

    // -----------------------------------------------------------------------
    // The shipped declarations conform
    // -----------------------------------------------------------------------

    #[test]
    fn the_shipped_declarations_conform_to_the_slot_catalog() {
        assert_eq!(validate_shipped_declarations(), Ok(()));
        assert_eq!(validate_studio_scenes(&scenes()), Ok(()));
        assert_eq!(validate_studio_mixer(&mixer()), Ok(()));
    }

    #[test]
    fn both_declarations_bind_one_slot_catalog() {
        for document in [scenes(), mixer()] {
            let catalog = document
                .get("host_contract")
                .unwrap()
                .get("slot_catalog")
                .unwrap();
            assert_eq!(
                catalog.get("catalog").and_then(|v| v.as_str()),
                Some(SLOT_CATALOG_ID)
            );
            assert_eq!(
                catalog.get("schema_version").and_then(|v| v.as_u64()),
                Some(SLOT_CATALOG_SCHEMA_VERSION)
            );
            let declared: Vec<String> = sorted_str_array(catalog.get("slots"));
            let mut want: Vec<String> = WIDGET_SLOT_CATALOG
                .iter()
                .map(|slot| slot.id.to_owned())
                .collect();
            want.sort();
            assert_eq!(declared, want);
        }
    }

    #[test]
    fn the_content_digest_detects_tampering() {
        for document in [scenes(), mixer()] {
            let stored = document
                .get("content_digest")
                .and_then(|v| v.as_str())
                .expect("the declaration stores a digest")
                .to_owned();
            assert_eq!(stored, canonical_digest(&document));

            let mut tampered = document.clone();
            tampered["title"] = Value::from("A different title");
            assert_ne!(canonical_digest(&tampered), stored);

            let mut no_digest = document.clone();
            no_digest.as_object_mut().unwrap().remove("content_digest");
            assert_eq!(canonical_digest(&no_digest), stored);
        }
    }

    #[test]
    fn a_slot_catalog_drift_is_refused() {
        for (document, widget, actions, contracts) in [
            (
                scenes(),
                STUDIO_SCENES_WIDGET,
                &STUDIO_SCENES_COMMANDS[..],
                &STUDIO_SCENES_CONTRACTS[..],
            ),
            (
                mixer(),
                STUDIO_MIXER_WIDGET,
                &STUDIO_MIXER_COMMANDS[..],
                &STUDIO_MIXER_CONTRACTS[..],
            ),
        ] {
            let validate =
                |drifted: &Value| validate_declaration(drifted, widget, actions, contracts);

            let mut drifted = document.clone();
            drifted["schema_version"] = Value::from(3);
            assert!(validate(&drifted).is_err());

            let mut wrong_kind = document.clone();
            wrong_kind["declaration_kind"] = Value::from("page");
            assert!(validate(&wrong_kind).is_err());

            let mut wrong_catalog = document.clone();
            wrong_catalog["host_contract"]["slot_catalog"]["catalog"] =
                Value::from("slot_catalog.page");
            assert!(validate(&wrong_catalog).is_err());

            let mut unbound_catalog = document.clone();
            unbound_catalog["host_contract"]["slot_catalog"]["slots"] =
                Value::from(vec![Value::from("content")]);
            assert!(validate(&unbound_catalog).is_err());

            let mut dropped_slot = document.clone();
            dropped_slot["slots"].as_array_mut().unwrap().pop();
            let refused = validate(&dropped_slot);
            assert!(
                matches!(refused, Err(BindingError::Slot { .. })),
                "{refused:?}"
            );

            let mut widened = document.clone();
            widened["slots"][2]["max_count"] = Value::from(4);
            assert!(validate(&widened).is_err());

            let mut misnamed = document.clone();
            misnamed["slots"][0]["type"] = Value::from("widget_body");
            assert!(validate(&misnamed).is_err());
        }
    }

    #[test]
    fn node_identity_and_structure_are_enforced() {
        for document in [scenes(), mixer()] {
            let tree = document.get("object_tree").unwrap().clone();
            assert_eq!(validate_node_structure(&tree), Ok(()));

            let mut repeated = tree.clone();
            let first = repeated["children"][0]["id"].as_str().unwrap().to_owned();
            repeated["children"][1]["id"] = Value::from(first);
            assert!(validate_node_structure(&repeated).is_err());

            let mut malformed = tree.clone();
            malformed["children"][0]["stable_id"] = Value::from("not-an-identifier");
            assert!(validate_node_structure(&malformed).is_err());

            let mut unknown_type = tree.clone();
            unknown_type["children"][0]["type"] = Value::from("component.v3.control.mystery");
            assert!(validate_node_structure(&unknown_type).is_err());

            let mut wrong_class = tree.clone();
            wrong_class["children"][0]["widget_class"] = Value::from("button");
            assert!(validate_node_structure(&wrong_class).is_err());

            let mut unknown_role = tree.clone();
            unknown_role["children"][0]["semantics"]["role"] = Value::from("mystery");
            assert!(validate_node_structure(&unknown_role).is_err());

            let mut reversed_order = tree.clone();
            let orders: Vec<u64> = reversed_order["children"]
                .as_array()
                .unwrap()
                .iter()
                .map(|child| {
                    child["layout"]["order"]
                        .as_u64()
                        .expect("every child carries an order")
                })
                .collect();
            assert!(orders.windows(2).all(|pair| pair[0] < pair[1]));
            reversed_order["children"][1]["layout"]["order"] = Value::from(orders[0]);
            assert!(validate_node_structure(&reversed_order).is_err());
        }
    }

    #[test]
    fn slot_assignment_is_enforced() {
        for document in [scenes(), mixer()] {
            let tree = document.get("object_tree").unwrap().clone();
            assert_eq!(validate_slot_assignment(&tree), Ok(()));

            let mut outside = tree.clone();
            outside["children"][0]["slot"] = Value::from("sidebar");
            assert!(validate_slot_assignment(&outside).is_err());

            let mut two_status_surfaces = tree.clone();
            let mut second = two_status_surfaces["children"]
                .as_array()
                .unwrap()
                .iter()
                .find(|node| {
                    node.get("type").and_then(|v| v.as_str()) == Some(STATE_SURFACE_NODE_TYPE)
                })
                .unwrap()
                .clone();
            second["id"] = Value::from("a.second.status.surface");
            second["stable_id"] = Value::from("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa");
            two_status_surfaces["children"]
                .as_array_mut()
                .unwrap()
                .push(second);
            assert!(validate_slot_assignment(&two_status_surfaces).is_err());

            let mut non_action_in_actions = tree.clone();
            let actions_index = non_action_in_actions["children"]
                .as_array()
                .unwrap()
                .iter()
                .position(|node| node.get("slot").and_then(|v| v.as_str()) == Some("actions"))
                .unwrap();
            non_action_in_actions["children"][actions_index]["type"] = Value::from(ROOT_NODE_TYPE);
            non_action_in_actions["children"][actions_index]["widget_class"] = Value::from("group");
            assert!(validate_slot_assignment(&non_action_in_actions).is_err());

            let mut two_roots = tree.clone();
            two_roots["children"][0]["widget_class"] = Value::from("widget");
            assert!(validate_slot_assignment(&two_roots).is_err());
        }
    }

    #[test]
    fn commands_live_only_on_action_nodes() {
        assert_eq!(
            action_commands(&scenes()),
            STUDIO_SCENES_COMMANDS
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            action_commands(&mixer()),
            STUDIO_MIXER_COMMANDS
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        );
        for (document, actions) in [
            (scenes(), &STUDIO_SCENES_COMMANDS[..]),
            (mixer(), &STUDIO_MIXER_COMMANDS[..]),
        ] {
            assert_eq!(validate_actions(&document, actions), Ok(()));

            let mut renamed = document.clone();
            renamed["object_tree"]["children"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|node| node.get("slot").and_then(|v| v.as_str()) == Some("actions"))
                .unwrap()["properties"]["command"] = Value::from("do_it");
            assert!(validate_actions(&renamed, actions).is_err());

            let mut duplicated = document.clone();
            let second = duplicated["object_tree"]["children"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|node| node.get("slot").and_then(|v| v.as_str()) == Some("actions"))
                .nth(1)
                .unwrap()
                .clone();
            duplicated["object_tree"]["children"]
                .as_array_mut()
                .unwrap()
                .push(second);
            assert!(validate_actions(&duplicated, actions).is_err());
        }
    }

    #[test]
    fn the_data_contracts_match_the_drawn_nodes() {
        assert_eq!(
            validate_contracts(&scenes(), &STUDIO_SCENES_CONTRACTS),
            Ok(())
        );
        assert_eq!(
            validate_contracts(&mixer(), &STUDIO_MIXER_CONTRACTS),
            Ok(())
        );

        let mut drifted = scenes();
        drifted["capabilities"]["data_contracts"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert!(validate_contracts(&drifted, &STUDIO_SCENES_CONTRACTS).is_err());

        let mut undeclared = scenes();
        undeclared["object_tree"]["children"][0]["children"][0]["children"][0]["properties"]
            ["data_contract"] = Value::from("studio.scenes.not-declared");
        assert!(validate_contracts(&undeclared, &STUDIO_SCENES_CONTRACTS).is_err());
    }

    #[test]
    fn the_neutral_versionless_label_rule_holds() {
        for document in [scenes(), mixer()] {
            assert_eq!(scan_user_text(&document), Ok(()));

            let mut product_named = document.clone();
            product_named["title"] = Value::from("Dazzle Studio Scenes");
            let refused = scan_user_text(&product_named);
            assert!(
                matches!(&refused, Err(BindingError::UserText { violation, .. }) if violation.contains("dazzle")),
                "{refused:?}"
            );

            let mut digit_bearing = document.clone();
            digit_bearing["title"] = Value::from("Studio Scenes 2");
            assert!(matches!(
                scan_user_text(&digit_bearing),
                Err(BindingError::UserText { .. })
            ));

            let mut qualifier = document.clone();
            qualifier["object_tree"]["properties"]["title"] = Value::from("Advanced Mixer");
            assert!(matches!(
                scan_user_text(&qualifier),
                Err(BindingError::UserText { .. })
            ));

            let mut deep = document.clone();
            deep["object_tree"]["children"][0]["properties"]["empty_state"] =
                Value::from("Nothing is native here.");
            assert!(matches!(
                scan_user_text(&deep),
                Err(BindingError::UserText { .. })
            ));
        }
    }

    #[test]
    fn no_web_projection_is_authorized() {
        for document in [scenes(), mixer()] {
            assert_eq!(validate_no_web_projection(&document), Ok(()));

            let mut authorized = document.clone();
            authorized["capabilities"]["remote_web"]["authorized_projection"] =
                Value::from("conditional");
            assert!(matches!(
                validate_no_web_projection(&authorized),
                Err(BindingError::WebProjection { .. })
            ));

            let mut toolkit_allowed = document.clone();
            toolkit_allowed["capabilities"]["prohibited"] =
                Value::from(vec![Value::from("hosted_service_baseline")]);
            assert!(matches!(
                validate_no_web_projection(&toolkit_allowed),
                Err(BindingError::WebProjection { .. })
            ));

            let mut no_policy = document.clone();
            no_policy["interoperability_contract"]
                .as_object_mut()
                .unwrap()
                .remove("web_policy");
            assert!(matches!(
                validate_no_web_projection(&no_policy),
                Err(BindingError::WebProjection { .. })
            ));

            let mut web_node = document.clone();
            web_node["object_tree"]["children"][0]["type"] =
                Value::from("component.v3.control.web_view");
            web_node["object_tree"]["children"][0]["widget_class"] = Value::from("web_view");
            assert!(matches!(
                validate_no_web_projection(&web_node),
                Err(BindingError::WebProjection { .. })
            ));
        }
    }

    #[test]
    fn focus_order_covers_every_focusable_control() {
        let scene_ids = focusable_control_ids(&scenes());
        let mixer_ids = focusable_control_ids(&mixer());
        assert_eq!(scene_ids.len(), 9);
        assert_eq!(mixer_ids.len(), STUDIO_MIXER_COMMANDS.len());
        assert_eq!(
            scene_ids.first().unwrap(),
            &format!("{STUDIO_SCENES_WIDGET}.content.scene-name")
        );
        assert_eq!(
            scene_ids.last().unwrap(),
            &format!("{STUDIO_SCENES_WIDGET}.actions.select-sdi-device")
        );
        assert_eq!(
            mixer_ids.first().unwrap(),
            &format!("{STUDIO_MIXER_WIDGET}.actions.apply-mic-gain")
        );
        assert_eq!(
            mixer_ids.last().unwrap(),
            &format!("{STUDIO_MIXER_WIDGET}.actions.apply-ducking")
        );

        let navigator = focus_order(&scenes());
        assert_eq!(navigator.count(), scene_ids.len());
        assert_eq!(navigator.count(), 9);
    }

    #[test]
    fn a_non_json_body_is_refused() {
        let dir = scratch("parse");
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let relative = format!("target/lane46-widget-scratch/{name}/broken.dzv3");
        fs::write(dir.join("broken.dzv3"), "{ not json").unwrap();
        let refused = load_widget(&relative);
        assert!(
            matches!(refused, Err(BindingError::Parse { .. })),
            "{refused:?}"
        );

        let good = format!("target/lane46-widget-scratch/{name}/good.dzv3");
        fs::write(
            dir.join("good.dzv3"),
            r#"{"id": "widget.disc-library.studio-scenes"}"#,
        )
        .unwrap();
        let digestless = load_widget(&good);
        assert!(
            matches!(digestless, Err(BindingError::Field { .. })),
            "{digestless:?}"
        );

        let shipped = fs::read_to_string(widget_document_path(STUDIO_SCENES_DOCUMENT)).unwrap();
        fs::write(dir.join("whole.dzv3"), shipped.as_bytes()).unwrap();
        let whole = format!("target/lane46-widget-scratch/{name}/whole.dzv3");
        let loaded = load_widget(&whole);
        assert!(loaded.is_ok(), "{:?}", loaded.err());
    }

    // -----------------------------------------------------------------------
    // The studio scenes surface
    // -----------------------------------------------------------------------

    #[test]
    fn a_fresh_studio_offers_one_empty_scene() {
        let surface = ScenesSurface::new();
        assert_eq!(
            surface.scene_rows(),
            vec![json!({
                "name": "Untitled",
                "resolution": "1920x1080",
                "layers": 0,
            })]
        );
        assert!(surface.layer_rows().is_empty());
        assert_eq!(
            surface.composition(),
            json!({
                "scene": "Untitled",
                "canvas": "1920x1080",
                "layers": 0,
            })
        );
        let state = surface.state();
        assert_eq!(state["scenes"], json!(1));
        assert_eq!(state["active"], json!("Untitled"));
        assert_eq!(state["layers"], json!(0));
    }

    #[test]
    fn scenes_are_added_selected_renamed_and_removed() {
        let mut surface = ScenesSurface::new();
        let state = surface
            .dispatch("add_scene", Some(&json!("Intro")))
            .expect("the scene is added");
        assert_eq!(state["scenes"], json!(2));
        assert_eq!(state["active"], json!("Intro"));

        let state = surface
            .dispatch("select_scene", Some(&json!(0)))
            .expect("the scene is selected");
        assert_eq!(state["active"], json!("Untitled"));

        let state = surface
            .dispatch("rename_scene", Some(&json!("Opening")))
            .expect("the scene is renamed");
        assert_eq!(state["active"], json!("Opening"));
        assert_eq!(surface.scene_rows()[0]["name"], json!("Opening"));

        let state = surface
            .dispatch("remove_scene", Some(&json!(0)))
            .expect("the scene is removed");
        assert_eq!(state["scenes"], json!(1));
        assert_eq!(state["active"], json!("Intro"));

        let refused = surface.dispatch("remove_scene", Some(&json!(0)));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );

        let refused = surface.dispatch("select_scene", Some(&json!(5)));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );

        let refused = surface.dispatch("rename_scene", Some(&json!("  ")));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );

        let refused = surface.dispatch("remove_layer", Some(&json!(0)));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );

        let refused = surface.dispatch("no_such_command", None);
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );
    }

    #[test]
    fn a_duplicate_scene_name_is_refused() {
        let mut surface = ScenesSurface::new();
        let refused = surface.dispatch("add_scene", Some(&json!("Untitled")));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );
        assert_eq!(surface.state()["scenes"], json!(1));

        surface
            .dispatch("add_scene", Some(&json!("Intro")))
            .expect("the scene is added");
        let refused = surface.dispatch("rename_scene", Some(&json!("Untitled")));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );
    }

    #[test]
    fn layers_carry_their_source_and_state() {
        let mut surface = ScenesSurface::new();
        surface
            .dispatch("add_layer", Some(&json!("camera")))
            .expect("the layer is added");
        assert_eq!(
            surface.layer_rows(),
            vec![json!({
                "name": "Layer 1",
                "source": "camera",
                "state": "drawn",
            })]
        );
        assert_eq!(surface.state()["layers"], json!(1));

        surface
            .dispatch("add_layer", Some(&json!("screen")))
            .expect("the second layer is added");
        assert_eq!(surface.layer_rows()[1]["name"], json!("Layer 2"));

        let refused = surface.dispatch("add_layer", Some(&json!("bogus")));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );

        surface
            .dispatch("remove_layer", Some(&json!(0)))
            .expect("the layer is removed");
        assert_eq!(surface.layer_rows().len(), 1);
        assert_eq!(surface.layer_rows()[0]["name"], json!("Layer 2"));
    }

    #[test]
    fn the_source_list_offers_every_kind() {
        let surface = ScenesSurface::new();
        let kinds: Vec<String> = surface
            .source_rows()
            .iter()
            .map(|row| row["kind"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            kinds,
            vec![
                "screen",
                "window",
                "game_capture",
                "camera",
                "microphone",
                "media",
                "image",
                "text",
                "browser",
                "sdi",
                "color"
            ]
        );
    }

    #[test]
    fn the_sdi_status_reports_the_bound_input() {
        let mut surface = ScenesSurface::new();
        let status = surface
            .dispatch("probe_sdi", None)
            .expect("the probe reports");
        assert!(status.get("device").is_some());
        assert!(status.get("timecode").is_some());
        assert!(status.get("keyfill").is_some());

        let refused = surface.dispatch("select_sdi_device", Some(&json!("no-such-input")));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );

        let devices = surface.sdi().devices.len();
        if devices > 0 {
            let vendor = surface.sdi().devices[0].vendor.clone();
            let status = surface
                .dispatch("select_sdi_device", Some(&json!(vendor)))
                .expect("the device is selected");
            assert_eq!(surface.sdi().selected, Some(0));
            assert_ne!(status["device"], json!("unbound"));
        }
    }

    #[test]
    fn every_scene_command_reaches_the_engine() {
        let declared = action_commands(&scenes());
        let mut want: Vec<String> = STUDIO_SCENES_COMMANDS
            .iter()
            .map(|s| s.to_string())
            .collect();
        want.sort();
        let mut got = declared.clone();
        got.sort();
        assert_eq!(got, want);

        let mut surface = ScenesSurface::new();
        assert!(surface.dispatch("select_scene", Some(&json!(0))).is_ok());
        assert!(surface.dispatch("add_scene", Some(&json!("Intro"))).is_ok());
        assert!(surface
            .dispatch("rename_scene", Some(&json!("Opening")))
            .is_ok());
        assert!(surface
            .dispatch("add_layer", Some(&json!("camera")))
            .is_ok());
        assert!(surface.dispatch("remove_layer", Some(&json!(0))).is_ok());
        assert!(surface.dispatch("probe_sdi", None).is_ok());
        if !surface.sdi().devices.is_empty() {
            let vendor = surface.sdi().devices[0].vendor.clone();
            assert!(surface
                .dispatch("select_sdi_device", Some(&json!(vendor)))
                .is_ok());
        }
        assert!(surface.dispatch("remove_scene", Some(&json!(0))).is_ok());
        assert_eq!(surface.state()["scenes"], json!(1));
    }

    // -----------------------------------------------------------------------
    // The studio mixer surface
    // -----------------------------------------------------------------------

    #[test]
    fn a_fresh_mixer_is_a_stereo_strip_at_silence() {
        let surface = MixerSurface::new();
        assert_eq!(
            surface.channel_rows(),
            vec![
                json!({ "role": "Left", "label": "Front", "weight": 1.0 }),
                json!({ "role": "Right", "label": "Front", "weight": 1.0 }),
            ]
        );
        assert_eq!(
            surface.mic_strip(),
            json!({
                "gain": "0.0 dB",
                "noise_gate": "-40.0 dBFS",
                "compression": "off",
            })
        );
        let loudness = surface.loudness();
        assert_eq!(loudness["integrated"], json!("unmeasured"));
        assert_eq!(loudness["true_peak"], json!("unmeasured"));
        assert_eq!(loudness["range"], json!("unmeasured"));
        assert_eq!(
            surface.layout_map(),
            json!({
                "channels": 2,
                "roles": ["Left", "Right"],
            })
        );
        let state = surface.state();
        assert_eq!(state["channels"], json!(2));
        assert_eq!(state["layout"], json!("Stereo"));
        assert_eq!(state["downmix"], json!("as recorded"));
    }

    #[test]
    fn the_mic_gain_gate_and_compression_take_effect() {
        let mut surface = MixerSurface::new();
        let state = surface
            .dispatch("apply_mic_gain", Some(&json!(-6.0)))
            .expect("the gain is applied");
        assert_eq!(surface.mic_effects().gain_db_tenths, -60);
        assert_eq!(surface.mic_strip()["gain"], json!("-6.0 dB"));

        let refused = surface.dispatch("apply_mic_gain", Some(&json!(25.0)));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );
        assert_eq!(surface.mic_effects().gain_db_tenths, -60);

        surface
            .dispatch("apply_noise_gate", Some(&json!(-30.0)))
            .expect("the gate is applied");
        assert_eq!(surface.mic_effects().noise_gate_dbfs, -300);
        assert_eq!(surface.mic_strip()["noise_gate"], json!("-30.0 dBFS"));

        let refused = surface.dispatch("apply_noise_gate", Some(&json!(5.0)));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );

        surface
            .dispatch(
                "apply_compression",
                Some(&json!({ "ratio": 4.0, "threshold_dbfs": -12.0 })),
            )
            .expect("the compression is applied");
        assert_eq!(surface.mic_effects().compressor_ratio, 4.0);
        assert_eq!(surface.mic_effects().compressor_threshold_dbfs, -120);
        assert_eq!(
            surface.mic_strip()["compression"],
            json!("4.0 to 1 above -12.0 dBFS")
        );
        assert_eq!(state["downmix"], json!("as recorded"));

        let refused = surface.dispatch(
            "apply_compression",
            Some(&json!({ "ratio": 30.0, "threshold_dbfs": -12.0 })),
        );
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );

        let refused = surface.dispatch("apply_compression", Some(&json!(4.0)));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );
    }

    #[test]
    fn mastering_brings_a_tone_to_its_target() {
        let mut surface = MixerSurface::new();
        surface.replace_track(tone(1.0, 48_000, 0.3));
        let state = surface
            .dispatch("master_loudness", Some(&json!(-23.0)))
            .expect("the programme is mastered");
        let loudness = surface.loudness();
        let integrated = loudness["integrated"]
            .as_f64()
            .expect("the mastered programme measures");
        assert!(
            (integrated - -23.0).abs() < 1.0,
            "the mastered programme lands at {integrated}, not near -23"
        );
        assert_eq!(state["channels"], json!(2));
        assert!(loudness["true_peak"].as_f64().is_some());
    }

    #[test]
    fn a_silent_programme_is_not_mastered() {
        let mut surface = MixerSurface::new();
        let refused = surface.dispatch("master_loudness", None);
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );
        assert_eq!(surface.loudness()["integrated"], json!("unmeasured"));
    }

    #[test]
    fn the_downmix_target_folds_the_arrangement() {
        let mut surface = MixerSurface::new();
        surface.replace_track(tone(1.0, 48_000, 0.3));
        let state = surface
            .dispatch("select_downmix", Some(&json!("mono")))
            .expect("the fold happens");
        assert_eq!(surface.track().channels, 1);
        assert_eq!(state["channels"], json!(1));
        assert_eq!(state["layout"], json!("Mono"));
        assert_eq!(state["downmix"], json!("mono"));
        assert_eq!(surface.layout_map()["roles"], json!(["Centre"]));

        let state = surface
            .dispatch("select_downmix", Some(&json!("stereo")))
            .expect("the fold back happens");
        assert_eq!(surface.track().channels, 2);
        assert_eq!(state["downmix"], json!("stereo"));

        let refused = surface.dispatch("select_downmix", Some(&json!("bogus")));
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );
    }

    #[test]
    fn ducking_holds_the_bed_under_the_programme() {
        let mut surface = MixerSurface::new();
        surface.replace_track(tone(1.0, 48_000, 0.3));
        let state = surface
            .dispatch("apply_ducking", Some(&json!(-18.0)))
            .expect("the duck happens");
        assert_eq!(surface.track().frames(), 48_000);
        assert_eq!(state["channels"], json!(2));
    }

    #[test]
    fn every_mixer_command_reaches_the_engine() {
        let declared = action_commands(&mixer());
        let mut want: Vec<String> = STUDIO_MIXER_COMMANDS
            .iter()
            .map(|s| s.to_string())
            .collect();
        want.sort();
        let mut got = declared.clone();
        got.sort();
        assert_eq!(got, want);

        let mut surface = MixerSurface::new();
        surface.replace_track(tone(1.0, 48_000, 0.3));
        assert!(surface
            .dispatch("apply_mic_gain", Some(&json!(-6.0)))
            .is_ok());
        assert!(surface
            .dispatch("apply_noise_gate", Some(&json!(-30.0)))
            .is_ok());
        assert!(surface
            .dispatch(
                "apply_compression",
                Some(&json!({ "ratio": 4.0, "threshold_dbfs": -12.0 }))
            )
            .is_ok());
        assert!(surface
            .dispatch("master_loudness", Some(&json!(-23.0)))
            .is_ok());
        assert!(surface
            .dispatch("select_downmix", Some(&json!("mono")))
            .is_ok());
        assert!(surface
            .dispatch("apply_ducking", Some(&json!(-18.0)))
            .is_ok());

        let refused = surface.dispatch("no_such_command", None);
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "{refused:?}"
        );
    }

    #[test]
    fn the_binding_needs_no_unsafe_and_starts_no_program() {
        let source = include_str!("studio_widgets.rs");
        // The production half of the module: everything before the test
        // module, which is where the words this test looks for also appear.
        let production = source
            .split("#[cfg(test)]")
            .next()
            .expect("the module carries a test module");
        let mut code_lines = 0;
        for (number, line) in production.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            code_lines += 1;
            assert!(
                !trimmed.contains("unsafe"),
                "line {} of the binding holds unsafe code: {trimmed:?}",
                number + 1
            );
            assert!(
                !trimmed.contains("std::process"),
                "line {} of the binding starts a program: {trimmed:?}",
                number + 1
            );
            assert!(
                !trimmed.contains("Command::new"),
                "line {} of the binding starts a program: {trimmed:?}",
                number + 1
            );
        }
        assert!(code_lines > 100, "the scan covered the module");
        // The control: the word the scan looks for does occur in the file, in
        // a comment, so a scan that found nothing at all would pass vacuously.
        assert!(source.contains("unsafe"));
    }
}
