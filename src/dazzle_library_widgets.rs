//! The Dazzle binding for the disc library browser widgets.
//!
//! This module is the whole binding for the two widgets the library browser
//! page hosts: the library grid, which searches the held titles and reports
//! what the catalog proved about each of them, and the disc detail card, which
//! reports one held title, its chapters, its audio and subtitle tracks, the
//! verdict of the playback-only metadata check and the proof of its save
//! destination.
//!
//! Three jobs, and every one of them is checkable here:
//!
//! 1. Read the shipped declaration and prove it conforms. The declaration is
//!    bound to `slot_catalog.widget` schema version 2, carries a stable
//!    identity on every node, keeps one status surface and puts every command
//!    on an action node. `validate_shipped_declarations` runs that proof over
//!    the files as they ship, so a declaration that drifts from the binding is
//!    refused by the test suite rather than by a reader.
//!
//! 2. Enforce the product rules the declaration has to obey. User-facing text
//!    carries no product name, no model or company name, no qualifier that
//!    claims a capability and no digit, so a label never states a version and
//!    never names its own tooling. No web projection is authorized: the
//!    declaration prohibits an external UI toolkit and an arbitrary script
//!    runtime, so the grid and the card are drawn by the product's own native
//!    renderer and nothing else.
//!
//! 3. Derive the view the widget draws from the product's own data. The grid
//!    rows come from the catalog's own entries, its duplicate report and its
//!    series report; the card's chapters, streams and metadata verdict come
//!    from the navigation model and from the metadata check itself. Nothing
//!    here invents a value the product does not hold.
//!
//! The binding holds no `unsafe` and starts no program: the catalog, the
//! navigation model and the metadata check are pure Rust in this process.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::dvd_nav::{NavStream, NavTitle};
use crate::layout_scaling::{FocusItem, FocusNavigator};
use crate::library_catalog::{Catalog, CatalogEntry, DuplicateReport, SaveReceipt, Title};
use crate::media_pipeline::metadata::verify_clean_metadata;
use crate::vhs_restore::CONTAINER_MAGIC;

/// The declaration format every shipped `.dzv3` file carries.
pub const WIDGET_FORMAT: &str = "dazzle.source.v3";

/// The universal host the widget binds to.
pub const HOST_ID: &str = "host.dazzle.universal";

/// The slot catalog every widget in the product tree binds to.
pub const SLOT_CATALOG_ID: &str = "slot_catalog.widget";

/// The schema version of that slot catalog.
pub const SLOT_CATALOG_SCHEMA_VERSION: u64 = 2;

/// The node type a widget root carries.
pub const ROOT_NODE_TYPE: &str = "component.v3.layout.group";

/// The node type a widget action carries.
pub const ACTION_NODE_TYPE: &str = "component.v3.control.button";

/// The node type the library grid's search control carries.
pub const TEXT_FIELD_NODE_TYPE: &str = "component.v3.control.text_field";

/// The node type a widget's status surface carries.
pub const STATE_SURFACE_NODE_TYPE: &str = "component.v3.feedback.state_surface";

/// The node type the choice groups carry.
pub const CHOICE_LIST_NODE_TYPE: &str = "component.v3.control.choice_list";

/// The library grid widget's identity.
pub const LIBRARY_GRID_WIDGET: &str = "widget.disc-library.library-grid";

/// The disc detail widget's identity.
pub const DISC_DETAIL_WIDGET: &str = "widget.disc-library.disc-detail";

/// The library grid declaration, relative to the package root.
pub const LIBRARY_GRID_DOCUMENT: &str = "design/widgets/widget.disc-library.library-grid.dzv3";

/// The disc detail declaration, relative to the package root.
pub const DISC_DETAIL_DOCUMENT: &str = "design/widgets/widget.disc-library.disc-detail.dzv3";

/// The commands the library grid's action nodes carry, in focus order.
pub const LIBRARY_GRID_ACTIONS: [&str; 3] = ["play_selected", "upscale_selected", "open_detail"];

/// The commands the disc detail's action nodes carry, in focus order.
pub const DISC_DETAIL_ACTIONS: [&str; 3] = ["play_chapter", "save_copy", "upscale_chapter"];

/// The node types a widget declaration may use. A type outside this table is
/// a type the product's own renderer does not draw, and the declaration is
/// refused rather than silently ignored.
const NODE_TYPES: [&str; 5] = [
    ROOT_NODE_TYPE,
    ACTION_NODE_TYPE,
    CHOICE_LIST_NODE_TYPE,
    TEXT_FIELD_NODE_TYPE,
    STATE_SURFACE_NODE_TYPE,
];

/// The `widget_class` each node type draws as. The root is the one node whose
/// class is `widget`; every other node of the same type draws as its own
/// class, so a class that names neither is a declaration defect.
fn classes_for(node_type: &str) -> &'static [&'static str] {
    match node_type {
        ROOT_NODE_TYPE => &["group", "widget"],
        ACTION_NODE_TYPE => &["button"],
        CHOICE_LIST_NODE_TYPE => &["choice_list"],
        TEXT_FIELD_NODE_TYPE => &["text_field"],
        STATE_SURFACE_NODE_TYPE => &["state_surface"],
        _ => &[],
    }
}

/// The accessibility roles a widget declaration may use.
const ROLES: [&str; 6] = ["group", "button", "status", "radiogroup", "textbox", "switch"];

/// The `properties.control` values a widget declaration may use.
const CONTROLS: [&str; 6] = [
    "readout",
    "segmented_selector",
    "segmented_option",
    "bounded_collection",
    "text_filter",
    "choice_list",
];

/// The keys whose string values are drawn to the operator.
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

/// Tokens a drawn label must not carry. A product name, a model or company
/// name, or a qualifier that claims a capability the label cannot prove. The
/// product rule is that the label names the domain and nothing else, so a
/// label never says which engine drew it and never says it is advanced.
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

/// The five slots of `slot_catalog.widget` schema version 2. Every widget in
/// the product tree binds to this one table, so a widget's slots are the
/// catalog's slots and nothing else.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogSlot {
    /// The slot identity.
    pub id: &'static str,
    /// The slot's purpose.
    pub slot_type: &'static str,
    /// The nested widget classes the slot admits.
    pub allowed_nesting: &'static [&'static str],
    /// Fewest nodes the slot may hold.
    pub min_count: usize,
    /// Most nodes the slot may hold.
    pub max_count: usize,
    /// Whether the slot may be absent.
    pub optional: bool,
    /// The slot's position in the widget.
    pub order: usize,
}

/// The slot catalog table, in slot order.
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

/// Why a declaration was refused.
#[derive(Debug, PartialEq, Eq)]
pub enum BindingError {
    /// The declaration file could not be read.
    Io(String),
    /// The declaration is not valid JSON.
    Parse(String),
    /// A required field is missing or holds the wrong value.
    Field {
        /// The field that failed.
        field: String,
        /// Why it failed.
        message: String,
    },
    /// A slot of the slot catalog failed its bound.
    Slot {
        /// The slot that failed.
        slot: String,
        /// Why it failed.
        message: String,
    },
    /// The stored content digest does not match the declaration's content.
    Digest {
        /// The digest the declaration stores.
        declared: String,
        /// The digest the declaration's content produces.
        recomputed: String,
    },
    /// Drawn user-facing text broke the neutral, versionless label rule.
    UserText {
        /// The field the text was found in.
        field: String,
        /// Why the text broke the rule.
        violation: String,
    },
    /// The declaration authorized a web projection, or drew through one.
    WebProjection {
        /// What authorized or drew the web projection.
        message: String,
    },
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(message) => write!(f, "declaration file: {message}"),
            Self::Parse(message) => write!(f, "declaration parse: {message}"),
            Self::Field { field, message } => write!(f, "field {field:?}: {message}"),
            Self::Slot { slot, message } => write!(f, "slot {slot:?}: {message}"),
            Self::Digest {
                declared,
                recomputed,
            } => write!(f, "content digest: declared {declared}, recomputed {recomputed}"),
            Self::UserText { field, violation } => {
                write!(f, "user text {field:?}: {violation}")
            }
            Self::WebProjection { message } => write!(f, "web projection: {message}"),
        }
    }
}

impl std::error::Error for BindingError {}

/// The canonical digest of a declaration: sha256 over the compact JSON with
/// sorted object keys and the `content_digest` field removed, prefixed
/// `sha256:`. This is the recipe the shipped declarations carry; recomputing
/// it detects any tampering with a declaration.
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

/// Resolve a design-document path. The compile-time manifest directory wins
/// so tests and the product both find the repository's own files; a relative
/// path against the working directory is the fallback.
pub fn widget_document_path(relative: &str) -> std::path::PathBuf {
    let from_manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    if from_manifest.exists() {
        return from_manifest;
    }
    std::path::PathBuf::from(relative)
}

/// Read and parse a design declaration.
pub fn load_widget(relative: &str) -> Result<Value, BindingError> {
    let path = widget_document_path(relative);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| BindingError::Io(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| BindingError::Parse(format!("{}: {e}", path.display())))
}

fn expect_str(container: &Value, field: &str, want: &str) -> Result<(), BindingError> {
    let got = container
        .get(field)
        .and_then(|v| v.as_str())
        .ok_or_else(|| BindingError::Field {
            field: field.to_owned(),
            message: "missing or not a string".to_owned(),
        })?;
    if got != want {
        return Err(BindingError::Field {
            field: field.to_owned(),
            message: format!("expected {want:?}, found {got:?}"),
        });
    }
    Ok(())
}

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

/// A stable identity: lower-case hexadecimal in the eight-four-four-four-
/// twelve grouping, with the separator positions fixed. The declaration's
/// every node carries one, and the identity survives a re-order of the tree.
fn well_formed_stable_id(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (index, &byte) in bytes.iter().enumerate() {
        let hexadecimal = byte.is_ascii_hexdigit();
        let separator = byte == b'-';
        let want_separator = matches!(index, 8 | 13 | 18 | 23);
        if hexadecimal != !want_separator || separator != want_separator {
            return false;
        }
    }
    true
}

/// Validate the declaration format, the widget identity and the host binding.
pub fn validate_format_and_identity(document: &Value, widget_id: &str) -> Result<(), BindingError> {
    expect_str(document, "format", WIDGET_FORMAT)?;
    expect_str(document, "id", widget_id)?;
    let stable = document
        .get("stable_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| BindingError::Field {
            field: "stable_id".to_owned(),
            message: "missing".to_owned(),
        })?;
    if !well_formed_stable_id(stable) {
        return Err(BindingError::Field {
            field: "stable_id".to_owned(),
            message: format!("not a stable identity: {stable:?}"),
        });
    }
    expect_str(document, "declaration_kind", "widget")?;
    expect_str(document, "surface_class", "widget")?;
    let schema = document
        .get("schema_version")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| BindingError::Field {
            field: "schema_version".to_owned(),
            message: "missing or not a number".to_owned(),
        })?;
    if schema != SLOT_CATALOG_SCHEMA_VERSION {
        return Err(BindingError::Field {
            field: "schema_version".to_owned(),
            message: format!(
                "expected {SLOT_CATALOG_SCHEMA_VERSION}, found {schema}"
            ),
        });
    }
    let host = document
        .get("host_contract")
        .ok_or_else(|| BindingError::Field {
            field: "host_contract".to_owned(),
            message: "missing".to_owned(),
        })?;
    expect_str(host, "host_id", HOST_ID)?;
    expect_str(host, "format", "dazzle.universal-host.v1")?;
    let catalog = host
        .get("slot_catalog")
        .ok_or_else(|| BindingError::Field {
            field: "host_contract.slot_catalog".to_owned(),
            message: "missing".to_owned(),
        })?;
    expect_str(catalog, "catalog", SLOT_CATALOG_ID)?;
    let catalog_version = catalog
        .get("schema_version")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| BindingError::Field {
            field: "host_contract.slot_catalog.schema_version".to_owned(),
            message: "missing or not a number".to_owned(),
        })?;
    if catalog_version != SLOT_CATALOG_SCHEMA_VERSION {
        return Err(BindingError::Field {
            field: "host_contract.slot_catalog.schema_version".to_owned(),
            message: format!("expected {SLOT_CATALOG_SCHEMA_VERSION}, found {catalog_version}"),
        });
    }
    let declared_slots = sorted_str_array(catalog.get("slots"));
    let catalog_slots = sorted_str_array(Some(&json!(
        WIDGET_SLOT_CATALOG.iter().map(|s| s.id).collect::<Vec<_>>()
    )));
    if declared_slots != catalog_slots {
        return Err(BindingError::Slot {
            slot: SLOT_CATALOG_ID.to_owned(),
            message: format!(
                "host binds {:?}, the catalog holds {:?}",
                declared_slots, catalog_slots
            ),
        });
    }
    Ok(())
}

/// Validate that the declaration's `slots` array is exactly the slot catalog
/// table, slot for slot and bound for bound.
pub fn validate_slots(document: &Value) -> Result<(), BindingError> {
    let slots = document
        .get("slots")
        .and_then(|v| v.as_array())
        .ok_or_else(|| BindingError::Field {
            field: "slots".to_owned(),
            message: "missing or not an array".to_owned(),
        })?;
    if slots.len() != WIDGET_SLOT_CATALOG.len() {
        return Err(BindingError::Slot {
            slot: "catalog".to_owned(),
            message: format!(
                "expected {} slots, found {}",
                WIDGET_SLOT_CATALOG.len(),
                slots.len()
            ),
        });
    }
    for (index, want) in WIDGET_SLOT_CATALOG.iter().enumerate() {
        let got = &slots[index];
        expect_str(got, "id", want.id)?;
        expect_str(got, "type", want.slot_type).map_err(|e| match e {
            BindingError::Field { message, .. } => BindingError::Slot {
                slot: want.id.to_owned(),
                message,
            },
            other => other,
        })?;
        let mut nesting = sorted_str_array(got.get("allowed_nesting"));
        let mut want_nesting: Vec<String> =
            want.allowed_nesting.iter().map(|s| s.to_string()).collect();
        nesting.sort();
        want_nesting.sort();
        if nesting != want_nesting {
            return Err(BindingError::Slot {
                slot: want.id.to_owned(),
                message: format!("allowed nesting {:?}, expected {:?}", nesting, want_nesting),
            });
        }
        for (key, expected) in [
            ("min_count", want.min_count as u64),
            ("max_count", want.max_count as u64),
        ] {
            let found = got
                .get(key)
                .and_then(|v| v.as_u64())
                .ok_or_else(|| BindingError::Slot {
                    slot: want.id.to_owned(),
                    message: format!("{key} missing or not a number"),
                })?;
            if found != expected {
                return Err(BindingError::Slot {
                    slot: want.id.to_owned(),
                    message: format!("{key} is {found}, expected {expected}"),
                });
            }
        }
        let optional = got
            .get("optional")
            .and_then(|v| v.as_bool())
            .ok_or_else(|| BindingError::Slot {
                slot: want.id.to_owned(),
                message: "optional missing or not a boolean".to_owned(),
            })?;
        if optional != want.optional {
            return Err(BindingError::Slot {
                slot: want.id.to_owned(),
                message: format!("optional is {optional}, expected {}", want.optional),
            });
        }
        let order = got
            .get("order")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| BindingError::Slot {
                slot: want.id.to_owned(),
                message: "order missing or not a number".to_owned(),
            })?;
        if order as usize != want.order {
            return Err(BindingError::Slot {
                slot: want.id.to_owned(),
                message: format!("order is {order}, expected {}", want.order),
            });
        }
    }
    Ok(())
}

/// Collect every user-facing string in the declaration and check each against
/// the neutral, versionless label rule. The scan covers the document's own
/// title and description and every `title`, `description`, `name`, `label`,
/// `summary` and state text of every node.
pub fn scan_user_text(document: &Value) -> Result<(), BindingError> {
    fn check(field: &str, text: &str) -> Result<(), BindingError> {
        let lower = text.to_lowercase();
        for token in FORBIDDEN_USER_TOKENS {
            if lower.contains(token) {
                return Err(BindingError::UserText {
                    field: field.to_owned(),
                    violation: format!("carries {token:?}"),
                });
            }
        }
        for character in text.chars() {
            if character.is_ascii_digit() {
                return Err(BindingError::UserText {
                    field: field.to_owned(),
                    violation: format!("carries the digit {character:?}"),
                });
            }
        }
        Ok(())
    }

    for key in ["title", "description"] {
        if let Some(text) = document.get(key).and_then(|v| v.as_str()) {
            check(key, text)?;
        }
    }

    fn walk(node: &Value, path: &mut String) -> Result<(), BindingError> {
        for section in ["properties", "semantics"] {
            if let Some(map) = node.get(section).and_then(|v| v.as_object()) {
                for key in USER_TEXT_KEYS {
                    if let Some(text) = map.get(key).and_then(|v| v.as_str()) {
                        let field = format!("{path}.{section}.{key}");
                        check(&field, text)?;
                    }
                }
            }
        }
        if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
            for (index, child) in children.iter().enumerate() {
                let id = child.get("id").and_then(|v| v.as_str()).unwrap_or("?");
                let saved = path.clone();
                *path = format!("{path}/{index}:{id}");
                walk(child, path)?;
                *path = saved;
            }
        }
        Ok(())
    }

    let root = document
        .get("object_tree")
        .ok_or_else(|| BindingError::Field {
            field: "object_tree".to_owned(),
            message: "missing".to_owned(),
        })?;
    let mut path = root
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("root")
        .to_owned();
    walk(root, &mut path)
}

/// Validate the node structure: every node carries an identity, a stable
/// identity, a type, a slot and a widget class, identities are unique, and
/// every sibling group's layout order is strictly increasing so the drawn
/// order is the declared order.
pub fn validate_node_structure(tree: &Value) -> Result<(), BindingError> {
    fn walk(node: &Value, ids: &mut BTreeSet<String>) -> Result<(), BindingError> {
        let id = node
            .get("id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| BindingError::Field {
                field: "node.id".to_owned(),
                message: "missing".to_owned(),
            })?;
        if !ids.insert(id.to_owned()) {
            return Err(BindingError::Field {
                field: "node.id".to_owned(),
                message: format!("repeated identity {id:?}"),
            });
        }
        let stable = node
            .get("stable_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| BindingError::Field {
                field: format!("{id}.stable_id"),
                message: "missing".to_owned(),
            })?;
        if !well_formed_stable_id(stable) {
            return Err(BindingError::Field {
                field: format!("{id}.stable_id"),
                message: format!("not a stable identity: {stable:?}"),
            });
        }
        let node_type = node
            .get("type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| BindingError::Field {
                field: format!("{id}.type"),
                message: "missing".to_owned(),
            })?;
        if !NODE_TYPES.contains(&node_type) {
            return Err(BindingError::Field {
                field: format!("{id}.type"),
                message: format!("{node_type:?} is not a node type the renderer draws"),
            });
        }
        let widget_class = node
            .get("widget_class")
            .and_then(|v| v.as_str())
            .ok_or_else(|| BindingError::Field {
                field: format!("{id}.widget_class"),
                message: "missing".to_owned(),
            })?;
        if !classes_for(node_type).contains(&widget_class) {
            return Err(BindingError::Field {
                field: format!("{id}.widget_class"),
                message: format!(
                    "{widget_class:?} is not a class {node_type:?} draws as",
                ),
            });
        }
        if let Some(role) = node
            .get("semantics")
            .and_then(|s| s.get("role"))
            .and_then(|v| v.as_str())
        {
            if !ROLES.contains(&role) {
                return Err(BindingError::Field {
                    field: format!("{id}.semantics.role"),
                    message: format!("{role:?} is not a role the accessibility contract names"),
                });
            }
        }
        if let Some(control) = node
            .get("properties")
            .and_then(|p| p.get("control"))
            .and_then(|v| v.as_str())
        {
            if !CONTROLS.contains(&control) {
                return Err(BindingError::Field {
                    field: format!("{id}.properties.control"),
                    message: format!("{control:?} is not a control the renderer draws"),
                });
            }
        }
        node.get("slot")
            .and_then(|v| v.as_str())
            .ok_or_else(|| BindingError::Field {
                field: format!("{id}.slot"),
                message: "missing".to_owned(),
            })?;
        if let Some(children) = node.get("children") {
            if !children.is_array() {
                return Err(BindingError::Field {
                    field: format!("{id}.children"),
                    message: "present but not an array".to_owned(),
                });
            }
        }
        if node
            .get("layout")
            .and_then(|l| l.get("order"))
            .and_then(|v| v.as_u64())
            .is_none()
        {
            return Err(BindingError::Field {
                field: format!("{id}.layout.order"),
                message: "missing or not a number".to_owned(),
            });
        }
        if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
            let mut previous: Option<u64> = None;
            for child in children {
                let order = child
                    .get("layout")
                    .and_then(|l| l.get("order"))
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| BindingError::Field {
                        field: "child.layout.order".to_owned(),
                        message: "missing or not a number".to_owned(),
                    })?;
                if let Some(before) = previous {
                    if order <= before {
                        return Err(BindingError::Field {
                            field: "children.layout.order".to_owned(),
                            message: format!(
                                "child order {order} does not follow {before}"
                            ),
                        });
                    }
                }
                previous = Some(order);
                walk(child, ids)?;
            }
        }
        Ok(())
    }

    let mut ids = BTreeSet::new();
    walk(tree, &mut ids)
}

/// Validate that every node sits in a slot the slot catalog declares, that no
/// slot holds more nodes than its bound, that the status slot holds the one
/// status surface and nothing else, and that the actions slot holds only
/// action nodes.
pub fn validate_slot_assignment(tree: &Value) -> Result<(), BindingError> {
    fn slot_of(node: &Value) -> Result<&'static str, BindingError> {
        let id = node.get("id").and_then(|v| v.as_str()).unwrap_or("?");
        let slot = node
            .get("slot")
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
                    slot: other.to_owned(),
                    message: format!("node {id:?} sits outside the slot catalog"),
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
            let id = node.get("id").and_then(|v| v.as_str()).unwrap_or("?");
            return Err(BindingError::Slot {
                slot: "actions".to_owned(),
                message: format!(
                    "node {id:?} is not an action node, so it carries no command"
                ),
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
        return Err(BindingError::Field {
            field: "object_tree.widget_class".to_owned(),
            message: format!("expected one widget root, found {widget_roots}"),
        });
    }
    for want in WIDGET_SLOT_CATALOG.iter() {
        let found = counts.get(want.id).copied().unwrap_or(0);
        if found > want.max_count {
            return Err(BindingError::Slot {
                slot: want.id.to_owned(),
                message: format!("holds {found} nodes, the catalog allows {}", want.max_count),
            });
        }
        if found < want.min_count {
            return Err(BindingError::Slot {
                slot: want.id.to_owned(),
                message: format!("holds {found} nodes, the catalog requires {}", want.min_count),
            });
        }
    }
    let status = counts.get("status").copied().unwrap_or(0);
    if status != status_surfaces {
        return Err(BindingError::Slot {
            slot: "status".to_owned(),
            message: format!(
                "the status slot holds {status} nodes and {status_surfaces} of them are status surfaces"
            ),
        });
    }
    Ok(())
}

/// Validate that every action node's command is one the binding declares, and
/// that every declared command is carried by exactly one action node.
pub fn validate_actions(document: &Value, actions: &[&str]) -> Result<(), BindingError> {
    let found = action_commands(document);
    let mut want: Vec<String> = actions.iter().map(|s| s.to_string()).collect();
    want.sort();
    let mut got = found.clone();
    got.sort();
    if want != got {
        return Err(BindingError::Slot {
            slot: "actions".to_owned(),
            message: format!("declared {want:?}, action nodes carry {got:?}"),
        });
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for command in &found {
        if !seen.insert(command.clone()) {
            return Err(BindingError::Slot {
                slot: "actions".to_owned(),
                message: format!("command {command:?} is carried by more than one action node"),
            });
        }
    }
    Ok(())
}

/// The commands the declaration's action nodes carry, in tree order.
pub fn action_commands(document: &Value) -> Vec<String> {
    fn walk(node: &Value, out: &mut Vec<String>) {
        if node
            .get("type")
            .and_then(|v| v.as_str())
            .is_some_and(|t| t == ACTION_NODE_TYPE)
        {
            if let Some(command) = node
                .get("properties")
                .and_then(|p| p.get("command"))
                .and_then(|v| v.as_str())
            {
                out.push(command.to_owned());
            }
        }
        if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
            for child in children {
                walk(child, out);
            }
        }
    }
    let mut out = Vec::new();
    if let Some(tree) = document.get("object_tree") {
        walk(tree, &mut out);
    }
    out
}

/// Prove the declaration authorizes no web projection and draws through none.
/// The product's rule is that the interface is drawn by the product's own
/// native renderer: no browser, no web view, no HTML shell and no foreign
/// toolkit. A declaration that authorizes a web projection, or that drops the
/// prohibitions that keep one out, is refused.
pub fn validate_no_web_projection(document: &Value) -> Result<(), BindingError> {
    let capabilities = document
        .get("capabilities")
        .ok_or_else(|| BindingError::WebProjection {
            message: "the declaration carries no capability block".to_owned(),
        })?;
    let remote_web = capabilities
        .get("remote_web")
        .ok_or_else(|| BindingError::WebProjection {
            message: "the capability block authorizes no remote web projection".to_owned(),
        })?;
    let projection = remote_web
        .get("authorized_projection")
        .and_then(|v| v.as_str())
        .ok_or_else(|| BindingError::WebProjection {
            message: "the remote web projection is not stated".to_owned(),
        })?;
    if projection != "prohibited" {
        return Err(BindingError::WebProjection {
            message: format!("authorized projection is {projection:?}, expected \"prohibited\""),
        });
    }
    let prohibited = sorted_str_array(capabilities.get("prohibited"));
    for requirement in ["external_ui_toolkit", "arbitrary_script_runtime"] {
        if !prohibited.iter().any(|entry| entry == requirement) {
            return Err(BindingError::WebProjection {
                message: format!("{requirement:?} is not prohibited"),
            });
        }
    }
    let web_policy = document
        .get("interoperability_contract")
        .and_then(|c| c.get("web_policy"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| BindingError::WebProjection {
            message: "the interoperability contract states no web policy".to_owned(),
        })?;
    if web_policy != "policy_required" {
        return Err(BindingError::WebProjection {
            message: format!("web policy is {web_policy:?}, expected \"policy_required\""),
        });
    }
    // No node draws through a web technology: a node type, widget class or
    // control that names one is a web surface inside a native widget.
    fn walk(node: &Value) -> Result<(), BindingError> {
        let id = node.get("id").and_then(|v| v.as_str()).unwrap_or("?");
        for (field, value) in [
            ("type", node.get("type")),
            ("widget_class", node.get("widget_class")),
            ("properties.control", node.get("properties").and_then(|p| p.get("control"))),
        ] {
            if let Some(text) = value.and_then(|v| v.as_str()) {
                let lower = text.to_lowercase();
                for token in ["html", "web_view", "webview", "javascript", "iframe", "script"] {
                    if lower.contains(token) {
                        return Err(BindingError::WebProjection {
                            message: format!(
                                "node {id:?} draws through {field} {text:?}, which names {token:?}"
                            ),
                        });
                    }
                }
            }
        }
        if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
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

/// Validate a whole declaration: format and identity, slot catalog, stored
/// digest, node structure, slot assignment, actions, the neutral versionless
/// label rule and the absence of a web projection.
pub fn validate_declaration(
    document: &Value,
    widget_id: &str,
    actions: &[&str],
) -> Result<(), BindingError> {
    validate_format_and_identity(document, widget_id)?;
    validate_slots(document)?;
    let declared = document
        .get("content_digest")
        .and_then(|v| v.as_str())
        .ok_or_else(|| BindingError::Digest {
            declared: "missing".to_owned(),
            recomputed: canonical_digest(document),
        })?;
    let recomputed = canonical_digest(document);
    if declared != recomputed {
        return Err(BindingError::Digest {
            declared: declared.to_owned(),
            recomputed,
        });
    }
    let tree = document
        .get("object_tree")
        .ok_or_else(|| BindingError::Field {
            field: "object_tree".to_owned(),
            message: "missing".to_owned(),
        })?;
    validate_node_structure(tree)?;
    validate_slot_assignment(tree)?;
    validate_actions(document, actions)?;
    scan_user_text(document)?;
    validate_no_web_projection(document)
}

/// Validate the shipped library grid declaration.
pub fn validate_library_grid(document: &Value) -> Result<(), BindingError> {
    validate_declaration(document, LIBRARY_GRID_WIDGET, &LIBRARY_GRID_ACTIONS)
}

/// Validate the shipped disc detail declaration.
pub fn validate_disc_detail(document: &Value) -> Result<(), BindingError> {
    validate_declaration(document, DISC_DETAIL_WIDGET, &DISC_DETAIL_ACTIONS)
}

/// Validate both shipped declarations as they sit on disk. This is the wiring
/// proof: the binding and the files it binds agree, and the test suite runs
/// this over the shipped tree.
pub fn validate_shipped_declarations() -> Result<(), BindingError> {
    validate_library_grid(&load_widget(LIBRARY_GRID_DOCUMENT)?)?;
    validate_disc_detail(&load_widget(DISC_DETAIL_DOCUMENT)?)
}

/// The identities of the focusable controls a declaration marks, in tree
/// order. The keyboard contract of the widget is the focus order these
/// identities produce.
pub fn focusable_control_ids(document: &Value) -> Vec<String> {
    fn walk(node: &Value, out: &mut Vec<String>) {
        if node
            .get("semantics")
            .and_then(|s| s.get("focusable"))
            .and_then(|v| v.as_bool())
            == Some(true)
        {
            if let Some(id) = node.get("id").and_then(|v| v.as_str()) {
                out.push(id.to_owned());
            }
        }
        if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
            for child in children {
                walk(child, out);
            }
        }
    }
    let mut out = Vec::new();
    if let Some(tree) = document.get("object_tree") {
        walk(tree, &mut out);
    }
    out
}

/// Build the keyboard focus navigator over a declaration's focusable controls.
/// Every control starts enabled; traversal semantics (wrapping, disabled
/// skips, total outcome) are the navigator's own.
pub fn focus_order(document: &Value) -> FocusNavigator {
    FocusNavigator::new(
        focusable_control_ids(document)
            .into_iter()
            .map(|_| FocusItem::enabled())
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// The library grid view
// ---------------------------------------------------------------------------

/// The kind of held title a library row reports. The three kinds are the
/// format pills of the library grid: a movie, one episode of a show, or a
/// capture taken from a tape. A tape capture is reported as a tape whatever
/// the file name states, because the capture is the fact the operator needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MediaFormat {
    /// A held title that states one movie.
    Movie,
    /// A held title that states one episode of a show.
    Episode,
    /// A held title captured from a tape.
    Tape,
}

impl MediaFormat {
    /// The format pill the grid draws for this kind.
    pub fn pill(self) -> &'static str {
        match self {
            Self::Movie => "Movie",
            Self::Episode => "Episode",
            Self::Tape => "Tape",
        }
    }

    /// The value the declaration's format option carries for this kind.
    pub fn filter_value(self) -> &'static str {
        match self {
            Self::Movie => "movie",
            Self::Episode => "episode",
            Self::Tape => "tape",
        }
    }

    /// Every format kind, in pill order.
    pub const ALL: [Self; 3] = [Self::Movie, Self::Episode, Self::Tape];
}

/// The kind of held title a file name states, and whether the capture is a
/// tape. The kind comes from the catalog's own title parse, never from a
/// choice the operator makes.
pub fn media_format(title: &Title, tape_capture: bool) -> MediaFormat {
    if tape_capture {
        return MediaFormat::Tape;
    }
    match title {
        Title::Movie { .. } => MediaFormat::Movie,
        Title::Episode { .. } => MediaFormat::Episode,
    }
}

/// True when a capture's leading bytes are the tape container the product
/// writes. The container marker is the product's own, so a tape is recognised
/// by the product rather than by a file extension.
pub fn is_tape_capture(bytes: &[u8]) -> bool {
    bytes.starts_with(&CONTAINER_MAGIC)
}

/// A state the catalog proved about a held title. Every badge the grid draws
/// is one of these, and a badge is drawn only when the catalog holds the proof
/// behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LibraryStatus {
    /// The catalog took the file's content digest.
    Catalogued,
    /// The catalog has not taken the file's content digest.
    Unmeasured,
    /// Another held file proves identical to this one.
    Duplicate,
    /// The show this episode belongs to leaves a gap in its held episodes.
    Incomplete,
}

impl LibraryStatus {
    /// The status badge the grid draws for this state.
    pub fn badge(self) -> &'static str {
        match self {
            Self::Catalogued => "Catalogued",
            Self::Unmeasured => "Unmeasured",
            Self::Duplicate => "Duplicate",
            Self::Incomplete => "Incomplete",
        }
    }

    /// The value the declaration's status option carries for this state.
    pub fn filter_value(self) -> &'static str {
        match self {
            Self::Catalogued => "catalogued",
            Self::Unmeasured => "unmeasured",
            Self::Duplicate => "duplicate",
            Self::Incomplete => "incomplete",
        }
    }

    /// Every status state, in badge order.
    pub const ALL: [Self; 4] = [
        Self::Catalogued,
        Self::Unmeasured,
        Self::Duplicate,
        Self::Incomplete,
    ];
}

/// One held title as the library grid draws it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryRow {
    /// The path of the held file.
    pub path: String,
    /// The title the file name states, as the grid draws it.
    pub name: String,
    /// The kind of held title.
    pub format: MediaFormat,
    /// The states the catalog proved for this held title.
    pub statuses: Vec<LibraryStatus>,
    /// The size of the held file in bytes.
    pub size: u64,
    /// The content digest, once the catalog has taken it.
    pub digest: Option<String>,
}

/// The proof the library grid's badges rest on: the duplicate sweep, the shows
/// whose held episodes leave a gap, and the held files whose capture is a tape.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LibraryEvidence {
    /// The result of the duplicate sweep over the catalog.
    pub duplicates: DuplicateReport,
    /// The shows whose held episodes leave a gap.
    pub incomplete_shows: BTreeSet<String>,
    /// The held files whose capture is a tape.
    pub tape_paths: BTreeSet<String>,
}

/// The shows whose held episodes leave a gap, read from the catalog's own
/// series report.
pub fn incomplete_shows(catalog: &Catalog) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for series in catalog.series_report() {
        for season in series.seasons.values() {
            if !season.missing.is_empty() {
                out.insert(series.show.clone());
            }
        }
    }
    out
}

/// Build one library row from a catalog entry and the evidence behind its
/// badges. The row carries no state the evidence does not hold.
pub fn library_row(entry: &CatalogEntry, evidence: &LibraryEvidence) -> LibraryRow {
    let tape = evidence.tape_paths.contains(&entry.path);
    let format = media_format(&entry.title, tape);
    let name = match &entry.title {
        Title::Movie { name } => name.clone(),
        Title::Episode {
            show,
            season,
            episode,
        } => format!("{show} S{season:02}E{episode:02}"),
    };
    let mut statuses = Vec::new();
    let exact = evidence
        .duplicates
        .exact
        .iter()
        .any(|group| group.members.iter().any(|m| m == &entry.path));
    if exact {
        statuses.push(LibraryStatus::Duplicate);
    }
    if let Title::Episode { show, .. } = &entry.title {
        if evidence.incomplete_shows.contains(show) {
            statuses.push(LibraryStatus::Incomplete);
        }
    }
    match &entry.digest {
        Some(_) => statuses.push(LibraryStatus::Catalogued),
        None => statuses.push(LibraryStatus::Unmeasured),
    }
    LibraryRow {
        path: entry.path.clone(),
        name,
        format,
        statuses,
        size: entry.size,
        digest: entry.digest.clone(),
    }
}

/// Build the library grid's rows from a catalog and the evidence behind its
/// badges. The rows come out in catalog order, which is the order the catalog
/// stores its entries, so the grid's order is the catalog's order and not a
/// second ordering the binding invents.
pub fn library_rows(catalog: &Catalog, evidence: &LibraryEvidence) -> Vec<LibraryRow> {
    catalog
        .entries()
        .values()
        .map(|entry| library_row(entry, evidence))
        .collect()
}

/// The filter the library grid's search and its two choice groups drive. An
/// empty format or status set admits every kind and every state; a non-empty
/// set admits only what it names.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LibraryGridFilter {
    /// The search text. Every whitespace-separated term must appear in the
    /// held title's name or path.
    pub query: String,
    /// The format kinds admitted.
    pub formats: BTreeSet<MediaFormat>,
    /// The catalog states admitted.
    pub statuses: BTreeSet<LibraryStatus>,
}

impl LibraryGridFilter {
    /// A filter that admits everything the catalog holds.
    pub fn all() -> Self {
        Self::default()
    }

    /// A filter holding one search text.
    pub fn query(text: impl Into<String>) -> Self {
        Self {
            query: text.into(),
            ..Self::default()
        }
    }

    /// Admit one more format kind.
    pub fn with_format(mut self, format: MediaFormat) -> Self {
        self.formats.insert(format);
        self
    }

    /// Admit one more catalog state.
    pub fn with_status(mut self, status: LibraryStatus) -> Self {
        self.statuses.insert(status);
        self
    }

    /// Whether the search text admits a held title. A blank query admits
    /// every title; otherwise every term must appear in the title or the path.
    pub fn query_admits(&self, row: &LibraryRow) -> bool {
        let terms: Vec<String> = self
            .query
            .split_whitespace()
            .map(|term| term.to_lowercase())
            .collect();
        if terms.is_empty() {
            return true;
        }
        let haystack = format!("{} {}", row.name, row.path).to_lowercase();
        terms.iter().all(|term| haystack.contains(term.as_str()))
    }

    /// Whether a held title passes this filter.
    pub fn admits(&self, row: &LibraryRow) -> bool {
        let format_ok = self.formats.is_empty() || self.formats.contains(&row.format);
        let status_ok = self.statuses.is_empty()
            || row
                .statuses
                .iter()
                .any(|status| self.statuses.contains(status));
        format_ok && status_ok && self.query_admits(row)
    }
}

/// The steady state of the library grid. Priority: an unreachable library
/// folder outranks everything, because the grid cannot say what it holds; a
/// catalog that holds nothing is empty; a catalog that holds titles the filter
/// refuses is filtered out; otherwise the grid shows what it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibraryGridState {
    /// No held title is in the catalog.
    Empty,
    /// The grid shows the held titles the filter admits.
    Matched,
    /// The catalog holds titles and the filter admits none of them.
    FilteredOut,
    /// The library folder could not be reached.
    Unreachable,
}

impl LibraryGridState {
    /// The value the declaration's state matrix carries for this state.
    pub fn state_value(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Matched => "matched",
            Self::FilteredOut => "filtered_out",
            Self::Unreachable => "unreachable",
        }
    }
}

/// Derive the library grid's steady state. `held` is the number of rows the
/// catalog produced and `shown` the number the filter admitted.
pub fn library_grid_state(held: usize, shown: usize, reachable: bool) -> LibraryGridState {
    if !reachable {
        LibraryGridState::Unreachable
    } else if shown > 0 {
        LibraryGridState::Matched
    } else if held == 0 {
        LibraryGridState::Empty
    } else {
        LibraryGridState::FilteredOut
    }
}

/// The library grid view: the rows the widget draws, the counts beside them
/// and the state the status surface reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryGridView {
    /// The held titles the filter admits, in catalog order.
    pub rows: Vec<LibraryRow>,
    /// How many held titles the catalog holds.
    pub held: usize,
    /// How many the filter admitted.
    pub shown: usize,
    /// The grid's steady state.
    pub state: LibraryGridState,
}

/// Build the library grid view from the rows the catalog produced, the filter
/// the controls drive and whether the library folder was reached.
pub fn library_grid_view(
    rows: &[LibraryRow],
    filter: &LibraryGridFilter,
    reachable: bool,
) -> LibraryGridView {
    let admitted: Vec<LibraryRow> = rows
        .iter()
        .filter(|row| filter.admits(row))
        .cloned()
        .collect();
    // The count beside the grid is the number of rows the grid draws, so an
    // unreachable folder reports nothing drawn rather than a row it cannot
    // show.
    let drawn: Vec<LibraryRow> = if reachable { admitted } else { Vec::new() };
    let state = library_grid_state(rows.len(), drawn.len(), reachable);
    LibraryGridView {
        held: rows.len(),
        shown: drawn.len(),
        rows: drawn,
        state,
    }
}

// ---------------------------------------------------------------------------
// The disc detail view
// ---------------------------------------------------------------------------

/// The verdict of the playback-only metadata check on a held file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetadataVerdict {
    /// The check has not run.
    Unmeasured,
    /// The held file carries playback-only metadata.
    Clean,
    /// The held file carries metadata the check refuses.
    Unclean,
}

/// The steady state of the disc detail card. Priority: a card with no title
/// bound is empty; a failed metadata check outranks everything the card could
/// otherwise report, because it is the one state that says the held file is
/// not what it claims; an unrun check outranks a missing save proof; a save
/// with no receipt is unproved; and a clean file with a receipt is proved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetailState {
    /// No held title is bound to the card.
    Empty,
    /// The metadata check refused the held file.
    Unclean,
    /// The metadata check has not run.
    Unmeasured,
    /// The file is clean and no save receipt proves a destination.
    Unproved,
    /// The file is clean and a save receipt proves the destination.
    Proved,
}

impl DetailState {
    /// The value the declaration's state matrix carries for this state.
    pub fn state_value(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Unclean => "unclean",
            Self::Unmeasured => "unmeasured",
            Self::Unproved => "unproved",
            Self::Proved => "proved",
        }
    }
}

/// Derive the card's steady state from the title, the metadata verdict and the
/// save receipt.
pub fn detail_state(
    title_bound: bool,
    verdict: MetadataVerdict,
    save: Option<&SaveReceipt>,
) -> DetailState {
    if !title_bound {
        return DetailState::Empty;
    }
    match verdict {
        MetadataVerdict::Unclean => DetailState::Unclean,
        MetadataVerdict::Unmeasured => DetailState::Unmeasured,
        MetadataVerdict::Clean => match save {
            Some(_) => DetailState::Proved,
            None => DetailState::Unproved,
        },
    }
}

/// The start of every chapter of a title, in milliseconds from the start of
/// the title. Uses the unified `dvd_nav` seamless-branching chapter map when
/// available, otherwise reads `chapter_cells` or falls back to one cell per
/// chapter.
pub fn chapter_starts(nav: &NavTitle) -> Vec<u64> {
    let durations: Vec<u64> = nav.cells.iter().map(|cell| cell.duration_ms).collect();
    let boundaries: Vec<usize> = if !nav.chapter_map.is_empty() {
        nav.chapter_map.iter().map(|ch| ch.start_cell).collect()
    } else if nav.chapter_cells.is_empty() {
        (0..durations.len()).collect()
    } else {
        nav.chapter_cells.clone()
    };
    boundaries
        .iter()
        .filter_map(|start| {
            durations.get(*start)?;
            Some(durations[..*start].iter().sum())
        })
        .collect()
}

/// What the disc detail card reports, and the evidence it was built from.
pub struct DiscDetailEvidence<'a> {
    /// The title the held disc or file states.
    pub title: Option<&'a str>,
    /// The navigation model of the held title, once it has been read.
    pub navigation: Option<&'a NavTitle>,
    /// The bytes of the held file, once they have been read.
    pub bytes: Option<&'a [u8]>,
    /// The receipt of a finished save, once there is one.
    pub save: Option<&'a SaveReceipt>,
}

/// The disc detail card: the title, its chapters, its audio and subtitle
/// tracks, the verdict of the metadata check and the proof of its save.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscDetailCard {
    /// The title the held disc or file states.
    pub title: Option<String>,
    /// The start of every chapter, in milliseconds from the start of the title.
    pub chapters: Vec<u64>,
    /// The audio tracks the title carries.
    pub audio: Vec<NavStream>,
    /// The subtitle tracks the title carries.
    pub subtitles: Vec<NavStream>,
    /// The verdict of the playback-only metadata check.
    pub metadata: MetadataVerdict,
    /// What the metadata check found when it refused the file.
    pub metadata_reason: Option<String>,
    /// The receipt of a finished save.
    pub save: Option<SaveReceipt>,
    /// The card's steady state.
    pub state: DetailState,
}

/// Build the disc detail card from the evidence the product holds. Every field
/// is the product's own data: the title as the disc or file states it, the
/// chapters and streams as the navigation model reads them, the metadata
/// verdict as the check returns it, and the save proof as the save wrote it.
pub fn disc_detail_card(evidence: &DiscDetailEvidence) -> DiscDetailCard {
    let (metadata, metadata_reason) = match evidence.bytes {
        None => (MetadataVerdict::Unmeasured, None),
        Some(bytes) => match verify_clean_metadata(bytes) {
            Ok(()) => (MetadataVerdict::Clean, None),
            Err(found) => (MetadataVerdict::Unclean, Some(found)),
        },
    };
    let (chapters, audio, subtitles) = match evidence.navigation {
        None => (Vec::new(), Vec::new(), Vec::new()),
        Some(nav) => (
            chapter_starts(nav),
            nav.audio_streams.clone(),
            nav.subtitle_streams.clone(),
        ),
    };
    let state = detail_state(evidence.title.is_some(), metadata, evidence.save);
    DiscDetailCard {
        title: evidence.title.map(str::to_owned),
        chapters,
        audio,
        subtitles,
        metadata,
        metadata_reason,
        save: evidence.save.cloned(),
        state,
    }
}

/// The JSON form of a library row, for the binding's data contract. The row
/// carries the format pill, the badge text and the proof behind each badge, so
/// a consumer reads the same values the widget draws.
pub fn library_row_json(row: &LibraryRow) -> Value {
    json!({
        "path": row.path,
        "name": row.name,
        "format": row.format.filter_value(),
        "format_pill": row.format.pill(),
        "statuses": row.statuses.iter().map(|s| s.filter_value()).collect::<Vec<_>>(),
        "badges": row.statuses.iter().map(|s| s.badge()).collect::<Vec<_>>(),
        "size": row.size,
        "digest": row.digest,
    })
}

/// The JSON form of a disc detail card, for the binding's data contract.
pub fn disc_detail_card_json(card: &DiscDetailCard) -> Value {
    json!({
        "title": card.title,
        "chapters": card.chapters,
        "audio_streams": card.audio.iter().map(stream_json).collect::<Vec<_>>(),
        "subtitle_streams": card.subtitles.iter().map(stream_json).collect::<Vec<_>>(),
        "clean_metadata": match card.metadata {
            MetadataVerdict::Clean => "clean",
            MetadataVerdict::Unclean => "unclean",
            MetadataVerdict::Unmeasured => "unmeasured",
        },
        "save": card.save.as_ref().map(|receipt| json!({
            "source": receipt.source,
            "destination": receipt.destination,
            "size": receipt.size,
            "digest": receipt.digest,
        })),
        "state": card.state.state_value(),
    })
}

fn stream_json(stream: &NavStream) -> Value {
    json!({
        "number": stream.number,
        "language": stream.language,
        "channels": stream.channels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dvd_nav::{NavAngle, NavCell};
    use crate::library_catalog::DuplicateGroup;
    use crate::layout_scaling::{NavKey, NavOutcome};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A scratch directory inside the project work tree, under the ignored
    /// build directory, so a test leaves no file outside the tree.
    fn scratch(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("lane32-widget-scratch")
            .join(format!(
                "{tag}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn grid() -> Value {
        load_widget(LIBRARY_GRID_DOCUMENT).expect("the library grid declaration loads")
    }

    fn detail() -> Value {
        load_widget(DISC_DETAIL_DOCUMENT).expect("the disc detail declaration loads")
    }

    fn entry(path: &str, title: Title, digest: Option<&str>) -> CatalogEntry {
        CatalogEntry {
            path: path.to_owned(),
            size: 1024,
            modified_ns: 0,
            title,
            fingerprint: None,
            digest: digest.map(str::to_owned),
        }
    }

    fn movie(name: &str) -> Title {
        Title::Movie {
            name: name.to_owned(),
        }
    }

    fn episode(show: &str, season: u32, number: u32) -> Title {
        Title::Episode {
            show: show.to_owned(),
            season,
            episode: number,
        }
    }

    fn nav_title(chapter_cells: Vec<usize>) -> NavTitle {
        NavTitle {
            title: 1,
            title_set: 1,
            cells: vec![
                NavCell {
                    vob_id: 2,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 100,
                    duration_ms: 1000,
                },
                NavCell {
                    vob_id: 2,
                    cell_id: 2,
                    first_sector: 101,
                    last_sector: 200,
                    duration_ms: 2000,
                },
                NavCell {
                    vob_id: 2,
                    cell_id: 3,
                    first_sector: 201,
                    last_sector: 300,
                    duration_ms: 4000,
                },
            ],
            chapter_cells,
            angles: Vec::<NavAngle>::new(),
            angle_blocks: Vec::new(),
            branch_cells: Vec::new(),
            chapter_map: Vec::new(),
            clut: None,
            audio_streams: vec![
                NavStream {
                    number: 1,
                    language: "eng".to_owned(),
                    channels: 6,
                },
                NavStream {
                    number: 2,
                    language: "jpn".to_owned(),
                    channels: 2,
                },
            ],
            subtitle_streams: vec![NavStream {
                number: 1,
                language: "eng".to_owned(),
                channels: 0,
            }],
        }
    }

    fn receipt() -> SaveReceipt {
        SaveReceipt {
            source: "/library/Apollo 13.mp4".to_owned(),
            destination: "/drive/Apollo 13.mp4".to_owned(),
            size: 2048,
            digest: "a".repeat(64),
        }
    }

    /// The `value` and `title` of every option of one choice group.
    fn options(document: &Value, node_id: &str) -> (Vec<String>, Vec<String>) {
        fn find(node: &Value, id: &str) -> Option<Value> {
            if node.get("id").and_then(|v| v.as_str()) == Some(id) {
                return Some(node.clone());
            }
            for child in node.get("children").and_then(|c| c.as_array())? {
                if let Some(found) = find(child, id) {
                    return Some(found);
                }
            }
            None
        }
        let group = find(document.get("object_tree").unwrap(), node_id).expect("the node exists");
        let mut values = Vec::new();
        let mut titles = Vec::new();
        for child in group.get("children").and_then(|c| c.as_array()).unwrap() {
            let properties = child.get("properties").unwrap();
            values.push(
                properties
                    .get("value")
                    .and_then(|v| v.as_str())
                    .expect("every option carries a value")
                    .to_owned(),
            );
            titles.push(
                properties
                    .get("title")
                    .and_then(|v| v.as_str())
                    .expect("every option carries a title")
                    .to_owned(),
            );
        }
        (values, titles)
    }

    fn state_matrix(document: &Value) -> Vec<String> {
        document
            .get("state_matrix")
            .and_then(|v| v.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    }

    // -----------------------------------------------------------------------
    // The shipped declarations conform
    // -----------------------------------------------------------------------

    #[test]
    fn the_shipped_declarations_conform_to_the_slot_catalog() {
        assert_eq!(validate_shipped_declarations(), Ok(()));
        assert_eq!(validate_library_grid(&grid()), Ok(()));
        assert_eq!(validate_disc_detail(&detail()), Ok(()));
    }

    #[test]
    fn both_declarations_bind_one_slot_catalog() {
        for document in [grid(), detail()] {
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
            assert_eq!(
                sorted_str_array(catalog.get("slots")),
                {
                    let mut ids: Vec<String> =
                        WIDGET_SLOT_CATALOG.iter().map(|slot| slot.id.to_owned()).collect();
                    ids.sort();
                    ids
                }
            );
            assert_eq!(validate_slots(&document), Ok(()));
        }
    }

    #[test]
    fn the_content_digest_detects_tampering() {
        for document in [grid(), detail()] {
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
        for (document, widget, actions) in [
            (grid(), LIBRARY_GRID_WIDGET, &LIBRARY_GRID_ACTIONS[..]),
            (detail(), DISC_DETAIL_WIDGET, &DISC_DETAIL_ACTIONS[..]),
        ] {
            let mut drifted = document.clone();
            drifted["schema_version"] = Value::from(3);
            assert!(validate_declaration(&drifted, widget, actions).is_err());

            let mut wrong_catalog = document.clone();
            wrong_catalog["host_contract"]["slot_catalog"]["catalog"] =
                Value::from("slot_catalog.page");
            assert!(validate_declaration(&wrong_catalog, widget, actions).is_err());

            let mut dropped_slot = document.clone();
            dropped_slot["slots"].as_array_mut().unwrap().pop();
            let refused = validate_declaration(&dropped_slot, widget, actions);
            assert!(matches!(refused, Err(BindingError::Slot { .. })), "{refused:?}");

            let mut widened = document.clone();
            widened["slots"][2]["max_count"] = Value::from(4);
            assert!(validate_declaration(&widened, widget, actions).is_err());

            let mut misnamed = document.clone();
            misnamed["slots"][0]["type"] = Value::from("widget_body");
            assert!(validate_declaration(&misnamed, widget, actions).is_err());
        }
    }

    #[test]
    fn node_identity_and_structure_are_enforced() {
        for document in [grid(), detail()] {
            let tree = document.get("object_tree").unwrap().clone();
            assert_eq!(validate_node_structure(&tree), Ok(()));

            let mut repeated = tree.clone();
            let first = repeated["children"][0]["id"]
                .as_str()
                .unwrap()
                .to_owned();
            repeated["children"][1]["id"] = Value::from(first);
            assert!(validate_node_structure(&repeated).is_err());

            let mut no_stable = tree.clone();
            no_stable["children"][0]
                .as_object_mut()
                .unwrap()
                .remove("stable_id");
            assert!(validate_node_structure(&no_stable).is_err());

            let mut malformed_stable = tree.clone();
            malformed_stable["children"][0]["stable_id"] = Value::from("not-an-identity");
            assert!(validate_node_structure(&malformed_stable).is_err());

            let mut unknown_type = tree.clone();
            unknown_type["children"][0]["type"] = Value::from("component.v3.control.spin_knob");
            assert!(validate_node_structure(&unknown_type).is_err());

            let mut mismatched_class = tree.clone();
            mismatched_class["children"][0]["widget_class"] = Value::from("button");
            assert!(validate_node_structure(&mismatched_class).is_err());

            let mut unknown_role = tree.clone();
            unknown_role["children"][0]["semantics"]["role"] = Value::from("link");
            assert!(validate_node_structure(&unknown_role).is_err());

            let mut unknown_control = tree.clone();
            unknown_control["children"][0]["properties"]["control"] = Value::from("dial");
            assert!(validate_node_structure(&unknown_control).is_err());

            let mut reversed_order = tree.clone();
            let orders = reversed_order["children"][0]["layout"]["order"].clone();
            reversed_order["children"][0]["layout"]["order"] =
                reversed_order["children"][1]["layout"]["order"].clone();
            reversed_order["children"][1]["layout"]["order"] = orders;
            assert!(validate_node_structure(&reversed_order).is_err());

            let mut no_order = tree.clone();
            no_order["children"][0]["layout"]
                .as_object_mut()
                .unwrap()
                .remove("order");
            assert!(validate_node_structure(&no_order).is_err());
        }
    }

    #[test]
    fn slot_assignment_is_enforced() {
        for document in [grid(), detail()] {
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
                    node.get("type").and_then(|v| v.as_str())
                        == Some(STATE_SURFACE_NODE_TYPE)
                })
                .unwrap()
                .clone();
            second["id"] = Value::from("a.second.status.surface");
            second["stable_id"] =
                Value::from("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa");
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
            non_action_in_actions["children"][actions_index]["type"] =
                Value::from(ROOT_NODE_TYPE);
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
            action_commands(&grid()),
            LIBRARY_GRID_ACTIONS
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            action_commands(&detail()),
            DISC_DETAIL_ACTIONS
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        );
        for (document, actions) in [
            (grid(), &LIBRARY_GRID_ACTIONS[..]),
            (detail(), &DISC_DETAIL_ACTIONS[..]),
        ] {
            assert_eq!(validate_actions(&document, actions), Ok(()));

            let mut renamed = document.clone();
            renamed["object_tree"]["children"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|node| {
                    node.get("slot").and_then(|v| v.as_str()) == Some("actions")
                })
                .unwrap()["properties"]["command"] = Value::from("play_it");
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
    fn the_neutral_versionless_label_rule_holds() {
        for document in [grid(), detail()] {
            assert_eq!(scan_user_text(&document), Ok(()));

            let mut product_named = document.clone();
            product_named["title"] = Value::from("Dazzle Library Grid");
            let refused = scan_user_text(&product_named);
            assert!(
                matches!(&refused, Err(BindingError::UserText { violation, .. }) if violation.contains("dazzle")),
                "{refused:?}"
            );

            let mut digit_bearing = document.clone();
            digit_bearing["title"] = Value::from("Library Grid 2");
            assert!(matches!(
                scan_user_text(&digit_bearing),
                Err(BindingError::UserText { .. })
            ));

            let mut qualifier = document.clone();
            qualifier["object_tree"]["properties"]["title"] = Value::from("Advanced Grid");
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
        for document in [grid(), detail()] {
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
        let grid_ids = focusable_control_ids(&grid());
        let detail_ids = focusable_control_ids(&detail());
        assert_eq!(grid_ids.len(), 14);
        assert_eq!(detail_ids.len(), 3);
        assert_eq!(grid_ids[0], format!("{LIBRARY_GRID_WIDGET}.content.search"));
        assert_eq!(
            grid_ids.last().unwrap(),
            &format!("{LIBRARY_GRID_WIDGET}.actions.detail")
        );
        assert_eq!(
            detail_ids.first().unwrap(),
            &format!("{DISC_DETAIL_WIDGET}.actions.play_chapter")
        );
        assert_eq!(
            detail_ids.last().unwrap(),
            &format!("{DISC_DETAIL_WIDGET}.actions.upscale")
        );

        let last = grid_ids.len() - 1;
        let mut navigator = focus_order(&grid());
        assert_eq!(navigator.count(), grid_ids.len());
        assert_eq!(navigator.focused(), Some(0));
        assert!(matches!(navigator.press(NavKey::Tab), NavOutcome::Focused(1)));
        assert!(matches!(
            navigator.press(NavKey::End),
            NavOutcome::Focused(index) if index == last
        ));
        assert!(matches!(
            navigator.press(NavKey::Enter),
            NavOutcome::Activated(index) if index == last
        ));
        assert_eq!(navigator.focus_index(0), Some(0));
        navigator.set_enabled(0, false);
        assert_ne!(
            navigator.focused(),
            Some(0),
            "disabling the focused control releases focus to a live one"
        );
        assert!(navigator.has_focusable());
    }

    #[test]
    fn format_pills_and_status_badges_bind_to_the_declaration() {
        let document = grid();
        let (values, titles) = options(
            &document,
            &format!("{LIBRARY_GRID_WIDGET}.content.format"),
        );
        let pills: Vec<String> = MediaFormat::ALL
            .iter()
            .map(|format| format.pill().to_owned())
            .collect();
        let filters: Vec<String> = MediaFormat::ALL
            .iter()
            .map(|format| format.filter_value().to_owned())
            .collect();
        assert_eq!(titles, pills);
        assert_eq!(values, filters);

        let (status_values, status_titles) = options(
            &document,
            &format!("{LIBRARY_GRID_WIDGET}.content.status"),
        );
        let badges: Vec<String> = LibraryStatus::ALL
            .iter()
            .map(|status| status.badge().to_owned())
            .collect();
        let status_filters: Vec<String> = LibraryStatus::ALL
            .iter()
            .map(|status| status.filter_value().to_owned())
            .collect();
        assert_eq!(status_titles, badges);
        assert_eq!(status_values, status_filters);
    }

    #[test]
    fn the_state_matrices_bind_to_the_binding() {
        let grid_matrix = state_matrix(&grid());
        let binding_grid: Vec<String> = [
            LibraryGridState::Empty,
            LibraryGridState::Matched,
            LibraryGridState::FilteredOut,
            LibraryGridState::Unreachable,
        ]
        .iter()
        .map(|state| state.state_value().to_owned())
        .collect();
        assert_eq!(grid_matrix, binding_grid);

        let detail_matrix = state_matrix(&detail());
        let binding_detail: Vec<String> = [
            DetailState::Empty,
            DetailState::Unclean,
            DetailState::Unmeasured,
            DetailState::Unproved,
            DetailState::Proved,
        ]
        .iter()
        .map(|state| state.state_value().to_owned())
        .collect();
        assert_eq!(detail_matrix, binding_detail);
    }

    // -----------------------------------------------------------------------
    // The library grid view
    // -----------------------------------------------------------------------

    #[test]
    fn a_movie_and_an_episode_are_told_apart() {
        assert_eq!(media_format(&movie("Apollo 13"), false), MediaFormat::Movie);
        assert_eq!(
            media_format(&episode("South Park", 1, 2), false),
            MediaFormat::Episode
        );
        assert_eq!(MediaFormat::Movie.pill(), "Movie");
        assert_eq!(MediaFormat::Episode.pill(), "Episode");
        assert_eq!(MediaFormat::Tape.pill(), "Tape");
    }

    #[test]
    fn a_tape_capture_is_reported_as_a_tape() {
        assert_eq!(
            media_format(&movie("Apollo 13"), true),
            MediaFormat::Tape,
            "the capture outranks the file name"
        );
        assert_eq!(
            media_format(&episode("South Park", 1, 2), true),
            MediaFormat::Tape
        );
    }

    #[test]
    fn the_tape_container_is_recognised_by_the_product_marker() {
        let mut capture = CONTAINER_MAGIC.to_vec();
        capture.extend_from_slice(&[0u8; 32]);
        assert!(is_tape_capture(&capture));
        assert!(!is_tape_capture(b"not a tape capture at all"));
        assert!(!is_tape_capture(&[]));
        let mut short = CONTAINER_MAGIC.to_vec();
        short.pop();
        assert!(!is_tape_capture(&short));
    }

    #[test]
    fn an_unmeasured_file_carries_the_unmeasured_badge() {
        let row = library_row(
            &entry("/library/Apollo 13.mp4", movie("Apollo 13"), None),
            &LibraryEvidence::default(),
        );
        assert_eq!(row.statuses, vec![LibraryStatus::Unmeasured]);
        assert_eq!(row.format, MediaFormat::Movie);
        assert_eq!(row.name, "Apollo 13");
        assert!(row.digest.is_none());
    }

    #[test]
    fn a_measured_file_carries_the_catalogued_badge() {
        let row = library_row(
            &entry("/library/Apollo 13.mp4", movie("Apollo 13"), Some("abc")),
            &LibraryEvidence::default(),
        );
        assert_eq!(row.statuses, vec![LibraryStatus::Catalogued]);
        assert_eq!(row.digest.as_deref(), Some("abc"));
    }

    #[test]
    fn a_duplicate_file_carries_the_duplicate_badge() {
        let report = DuplicateReport {
            exact: vec![DuplicateGroup {
                basis: "digest",
                value: "abc".to_owned(),
                keeper: "/library/Apollo 13.mp4".to_owned(),
                members: vec![
                    "/library/Apollo 13.mp4".to_owned(),
                    "/library/Apollo XIII.mp4".to_owned(),
                ],
            }],
            probable: Vec::new(),
        };
        let evidence = LibraryEvidence {
            duplicates: report,
            ..LibraryEvidence::default()
        };
        for path in ["/library/Apollo 13.mp4", "/library/Apollo XIII.mp4"] {
            let row = library_row(&entry(path, movie("Apollo 13"), Some("abc")), &evidence);
            assert_eq!(
                row.statuses,
                vec![LibraryStatus::Duplicate, LibraryStatus::Catalogued],
                "{path} is both catalogued and proven identical to another file"
            );
        }
    }

    #[test]
    fn an_episode_of_an_incomplete_show_carries_the_incomplete_badge() {
        let evidence = LibraryEvidence {
            incomplete_shows: ["South Park".to_owned()].into_iter().collect(),
            ..LibraryEvidence::default()
        };
        let gapped = library_row(
            &entry(
                "/library/South Park - S01E03.mp4",
                episode("South Park", 1, 3),
                Some("abc"),
            ),
            &evidence,
        );
        assert_eq!(
            gapped.statuses,
            vec![LibraryStatus::Incomplete, LibraryStatus::Catalogued]
        );
        assert_eq!(gapped.format, MediaFormat::Episode);
        assert_eq!(gapped.name, "South Park S01E03");

        let complete = library_row(
            &entry("/library/Apollo 13.mp4", movie("Apollo 13"), Some("abc")),
            &evidence,
        );
        assert_eq!(complete.statuses, vec![LibraryStatus::Catalogued]);
    }

    #[test]
    fn library_rows_are_built_from_the_catalog() {
        let dir = scratch("catalog");
        let root = dir.join("library");
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("Apollo 13.mp4"), b"identical bytes").unwrap();
        fs::write(root.join("Apollo XIII.mp4"), b"identical bytes").unwrap();
        fs::write(root.join("South Park - S01E01.mp4"), b"first").unwrap();
        fs::write(root.join("South Park - S01E03.mp4"), b"third").unwrap();

        let mut catalog = Catalog::open(&dir.join("catalog")).unwrap();
        let report = catalog.scan(&root).unwrap();
        assert_eq!(report.added, 4);
        assert_eq!(catalog.digest_missing().unwrap(), 4);

        let evidence = LibraryEvidence {
            duplicates: catalog.find_duplicates(),
            incomplete_shows: incomplete_shows(&catalog),
            tape_paths: BTreeSet::new(),
        };
        let rows = library_rows(&catalog, &evidence);
        assert_eq!(rows.len(), 4);

        let paths: Vec<&str> = rows.iter().map(|row| row.path.as_str()).collect();
        let mut sorted = paths.clone();
        sorted.sort();
        assert_eq!(paths, sorted, "the rows come out in catalog order");

        let apollo: Vec<&LibraryRow> = rows
            .iter()
            .filter(|row| row.name.starts_with("Apollo"))
            .collect();
        assert_eq!(apollo.len(), 2);
        for row in &apollo {
            assert_eq!(row.format, MediaFormat::Movie);
            assert!(row.statuses.contains(&LibraryStatus::Duplicate));
            assert!(row.statuses.contains(&LibraryStatus::Catalogued));
        }

        let episodes: Vec<&LibraryRow> = rows
            .iter()
            .filter(|row| row.format == MediaFormat::Episode)
            .collect();
        assert_eq!(episodes.len(), 2);
        for row in &episodes {
            assert!(row.statuses.contains(&LibraryStatus::Incomplete));
        }
        assert!(incomplete_shows(&catalog).contains("South Park"));
    }

    #[test]
    fn a_blank_query_admits_everything() {
        let rows = vec![
            library_row(
                &entry("/library/Apollo 13.mp4", movie("Apollo 13"), Some("a")),
                &LibraryEvidence::default(),
            ),
            library_row(
                &entry(
                    "/library/South Park - S01E01.mp4",
                    episode("South Park", 1, 1),
                    None,
                ),
                &LibraryEvidence::default(),
            ),
        ];
        assert!(LibraryGridFilter::all().admits(&rows[0]));
        assert!(LibraryGridFilter::all().admits(&rows[1]));
        assert!(LibraryGridFilter::query("   ").admits(&rows[0]));
        assert!(LibraryGridFilter::query("").admits(&rows[0]));
    }

    #[test]
    fn every_search_term_has_to_match() {
        let row = library_row(
            &entry(
                "/library/South Park - S01E01.mp4",
                episode("South Park", 1, 1),
                Some("a"),
            ),
            &LibraryEvidence::default(),
        );
        assert!(LibraryGridFilter::query("south").admits(&row));
        assert!(LibraryGridFilter::query("S01E01").admits(&row));
        assert!(LibraryGridFilter::query("south s01e01").admits(&row));
        assert!(!LibraryGridFilter::query("south apollo").admits(&row));
        assert!(!LibraryGridFilter::query("apollo").admits(&row));
    }

    #[test]
    fn a_format_filter_admits_only_its_kind() {
        let rows = vec![
            library_row(
                &entry("/library/Apollo 13.mp4", movie("Apollo 13"), Some("a")),
                &LibraryEvidence::default(),
            ),
            library_row(
                &entry(
                    "/library/South Park - S01E01.mp4",
                    episode("South Park", 1, 1),
                    Some("b"),
                ),
                &LibraryEvidence::default(),
            ),
        ];
        let movies = LibraryGridFilter::all().with_format(MediaFormat::Movie);
        assert!(movies.admits(&rows[0]));
        assert!(!movies.admits(&rows[1]));

        let episodes = LibraryGridFilter::all().with_format(MediaFormat::Episode);
        assert!(!episodes.admits(&rows[0]));
        assert!(episodes.admits(&rows[1]));

        let both = LibraryGridFilter::all()
            .with_format(MediaFormat::Movie)
            .with_format(MediaFormat::Episode);
        assert!(both.admits(&rows[0]) && both.admits(&rows[1]));

        let tapes = LibraryGridFilter::all().with_format(MediaFormat::Tape);
        assert!(!tapes.admits(&rows[0]) && !tapes.admits(&rows[1]));
    }

    #[test]
    fn a_status_filter_admits_only_its_state() {
        let rows = vec![
            library_row(
                &entry("/library/Apollo 13.mp4", movie("Apollo 13"), Some("a")),
                &LibraryEvidence::default(),
            ),
            library_row(
                &entry(
                    "/library/South Park - S01E01.mp4",
                    episode("South Park", 1, 1),
                    None,
                ),
                &LibraryEvidence::default(),
            ),
        ];
        let measured = LibraryGridFilter::all().with_status(LibraryStatus::Catalogued);
        assert!(measured.admits(&rows[0]));
        assert!(!measured.admits(&rows[1]));

        let unmeasured = LibraryGridFilter::all().with_status(LibraryStatus::Unmeasured);
        assert!(!unmeasured.admits(&rows[0]));
        assert!(unmeasured.admits(&rows[1]));
    }

    #[test]
    fn an_empty_catalog_is_empty_and_a_refused_filter_is_filtered_out() {
        let empty = library_grid_view(&[], &LibraryGridFilter::all(), true);
        assert_eq!(empty.state, LibraryGridState::Empty);
        assert_eq!(empty.held, 0);
        assert_eq!(empty.shown, 0);
        assert!(empty.rows.is_empty());

        let held = vec![library_row(
            &entry("/library/Apollo 13.mp4", movie("Apollo 13"), Some("a")),
            &LibraryEvidence::default(),
        )];
        let refused = library_grid_view(&held, &LibraryGridFilter::query("apollo"), true);
        assert_eq!(refused.state, LibraryGridState::Matched);
        assert_eq!(refused.shown, 1);

        let filtered = library_grid_view(&held, &LibraryGridFilter::query("nothing"), true);
        assert_eq!(filtered.state, LibraryGridState::FilteredOut);
        assert_eq!(filtered.held, 1);
        assert_eq!(filtered.shown, 0);
        assert!(filtered.rows.is_empty());
    }

    #[test]
    fn an_unreachable_folder_outranks_every_state() {
        let held = vec![library_row(
            &entry("/library/Apollo 13.mp4", movie("Apollo 13"), Some("a")),
            &LibraryEvidence::default(),
        )];
        let unreachable = library_grid_view(&held, &LibraryGridFilter::all(), false);
        assert_eq!(unreachable.state, LibraryGridState::Unreachable);
        assert_eq!(unreachable.held, 1);
        assert_eq!(unreachable.shown, 0);
        assert!(
            unreachable.rows.is_empty(),
            "an unreachable folder reports nothing rather than a stale row"
        );

        let unreachable_empty = library_grid_view(&[], &LibraryGridFilter::all(), false);
        assert_eq!(unreachable_empty.state, LibraryGridState::Unreachable);

        assert_eq!(
            library_grid_state(0, 0, false),
            LibraryGridState::Unreachable
        );
        assert_eq!(library_grid_state(0, 0, true), LibraryGridState::Empty);
        assert_eq!(
            library_grid_state(3, 0, true),
            LibraryGridState::FilteredOut
        );
        assert_eq!(library_grid_state(3, 3, true), LibraryGridState::Matched);
    }

    // -----------------------------------------------------------------------
    // The disc detail view
    // -----------------------------------------------------------------------

    #[test]
    fn chapter_starts_read_the_navigation_model() {
        let nav = nav_title(vec![0, 1]);
        assert_eq!(chapter_starts(&nav), vec![0, 1000]);

        let last = nav_title(vec![2]);
        assert_eq!(
            chapter_starts(&last),
            vec![3000],
            "the last chapter starts after the cells before it"
        );

        let beyond = nav_title(vec![7]);
        assert!(
            chapter_starts(&beyond).is_empty(),
            "a chapter boundary past the last cell states no chapter"
        );
    }

    #[test]
    fn chapter_starts_reads_one_cell_per_chapter_when_none_are_stated() {
        let nav = nav_title(Vec::new());
        assert_eq!(chapter_starts(&nav), vec![0, 1000, 3000]);
        assert_eq!(nav.chapter_count(), 3);
    }

    #[test]
    fn a_title_with_no_cells_states_no_chapter() {
        let mut nav = nav_title(Vec::new());
        nav.cells.clear();
        assert!(chapter_starts(&nav).is_empty());
    }

    #[test]
    fn the_metadata_verdict_comes_from_the_check() {
        let clean = disc_detail_card(&DiscDetailEvidence {
            title: Some("Apollo 13"),
            navigation: None,
            bytes: Some(b"a held file with no provenance"),
            save: None,
        });
        assert_eq!(clean.metadata, MetadataVerdict::Clean);
        assert_eq!(clean.metadata_reason, None);
        assert_eq!(clean.state, DetailState::Unproved);

        let unclean = disc_detail_card(&DiscDetailEvidence {
            title: Some("Apollo 13"),
            navigation: None,
            bytes: Some(b"written with FFmpeg and nothing else"),
            save: None,
        });
        assert_eq!(unclean.metadata, MetadataVerdict::Unclean);
        assert!(unclean.metadata_reason.is_some());
        assert_eq!(unclean.state, DetailState::Unclean);

        let unmeasured = disc_detail_card(&DiscDetailEvidence {
            title: Some("Apollo 13"),
            navigation: None,
            bytes: None,
            save: None,
        });
        assert_eq!(unmeasured.metadata, MetadataVerdict::Unmeasured);
        assert_eq!(unmeasured.state, DetailState::Unmeasured);
    }

    #[test]
    fn the_card_state_ladder_is_ordered() {
        let receipt = receipt();
        assert_eq!(
            detail_state(false, MetadataVerdict::Clean, Some(&receipt)),
            DetailState::Empty,
            "a card with no title bound is empty whatever else holds"
        );
        assert_eq!(
            detail_state(false, MetadataVerdict::Unclean, None),
            DetailState::Empty
        );
        assert_eq!(
            detail_state(true, MetadataVerdict::Unclean, Some(&receipt)),
            DetailState::Unclean,
            "a refused file outranks a finished save"
        );
        assert_eq!(
            detail_state(true, MetadataVerdict::Unmeasured, Some(&receipt)),
            DetailState::Unmeasured
        );
        assert_eq!(
            detail_state(true, MetadataVerdict::Clean, None),
            DetailState::Unproved
        );
        assert_eq!(
            detail_state(true, MetadataVerdict::Clean, Some(&receipt)),
            DetailState::Proved
        );
    }

    #[test]
    fn the_card_carries_the_title_chapters_and_tracks() {
        let nav = nav_title(vec![0, 1]);
        let receipt = receipt();
        let card = disc_detail_card(&DiscDetailEvidence {
            title: Some("Apollo 13"),
            navigation: Some(&nav),
            bytes: Some(b"a held file with no provenance"),
            save: Some(&receipt),
        });
        assert_eq!(card.title.as_deref(), Some("Apollo 13"));
        assert_eq!(card.chapters, vec![0, 1000]);
        assert_eq!(card.audio.len(), 2);
        assert_eq!(card.audio[0].language, "eng");
        assert_eq!(card.audio[0].channels, 6u8);
        assert_eq!(card.audio[1].language, "jpn");
        assert_eq!(card.subtitles.len(), 1);
        assert_eq!(card.subtitles[0].language, "eng");
        assert_eq!(card.metadata, MetadataVerdict::Clean);
        assert_eq!(card.save.as_ref().unwrap().destination, "/drive/Apollo 13.mp4");
        assert_eq!(card.state, DetailState::Proved);
    }

    #[test]
    fn an_unbound_card_reports_nothing() {
        let card = disc_detail_card(&DiscDetailEvidence {
            title: None,
            navigation: None,
            bytes: None,
            save: None,
        });
        assert_eq!(card.title, None);
        assert!(card.chapters.is_empty());
        assert!(card.audio.is_empty());
        assert!(card.subtitles.is_empty());
        assert_eq!(card.metadata, MetadataVerdict::Unmeasured);
        assert_eq!(card.save, None);
        assert_eq!(card.state, DetailState::Empty);
    }

    #[test]
    fn the_row_and_card_json_carry_the_drawn_values() {
        let row = library_row(
            &entry("/library/Apollo 13.mp4", movie("Apollo 13"), Some("abc")),
            &LibraryEvidence::default(),
        );
        let row_json = library_row_json(&row);
        assert_eq!(row_json["path"], Value::from("/library/Apollo 13.mp4"));
        assert_eq!(row_json["name"], Value::from("Apollo 13"));
        assert_eq!(row_json["format"], Value::from("movie"));
        assert_eq!(row_json["format_pill"], Value::from("Movie"));
        assert_eq!(row_json["badges"][0], Value::from("Catalogued"));
        assert_eq!(row_json["size"], Value::from(1024u64));

        let nav = nav_title(vec![0, 1]);
        let receipt = receipt();
        let card = disc_detail_card(&DiscDetailEvidence {
            title: Some("Apollo 13"),
            navigation: Some(&nav),
            bytes: Some(b"a held file with no provenance"),
            save: Some(&receipt),
        });
        let card_json = disc_detail_card_json(&card);
        assert_eq!(card_json["title"], Value::from("Apollo 13"));
        assert_eq!(card_json["chapters"], json!([0, 1000]));
        assert_eq!(card_json["audio_streams"][0]["language"], Value::from("eng"));
        assert_eq!(card_json["subtitle_streams"][0]["channels"], Value::from(0u8));
        assert_eq!(card_json["clean_metadata"], Value::from("clean"));
        assert_eq!(
            card_json["save"]["destination"],
            Value::from("/drive/Apollo 13.mp4")
        );
        assert_eq!(card_json["state"], Value::from("proved"));
    }

    #[test]
    fn the_binding_needs_no_unsafe_and_starts_no_program() {
        let source = include_str!("dazzle_library_widgets.rs");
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
