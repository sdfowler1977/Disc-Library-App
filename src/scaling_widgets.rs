//! Binds the Dazzle widget declarations under `design/widgets/` to the layout
//! scaling and memory budget modules.
//!
//! Two widget contracts live under `design/widgets/`: the memory-budget widget
//! (the R16 mode selector plus the live budget gauges) and the display-scale
//! widget (the DPI-aware responsive layout container and metrics contract).
//! Both conform to the Dazzle widget slot catalog `slot_catalog.widget`,
//! schema version 2: `content` 0..64, `decoration` 0..32, `status` 0..1,
//! `actions` 0..32, `future_extensions` 0..16.
//!
//! This module is the binding layer between those declarations and the
//! authoritative Rust state:
//!
//! - [`load_widget`] plus [`validate_widget`] load a `.dzv3` declaration and
//!   check it against the slot catalog, its canonical content digest, the
//!   declared actions and data contracts, and the R15/R22 user-text rules;
//! - [`capture_memory_budget`] derives the memory-budget widget view from the
//!   residency ledger, and [`select_memory_mode`], [`load_module`] and
//!   [`release_module`] expose the declared widget actions over it;
//! - [`capture_display_scale`] derives the display-scale widget view from a
//!   layout scaling profile, and [`restore_default_scale`] and the
//!   `fit_window_to_screen` action expose the declared widget actions over it;
//! - [`focus_order`] builds the keyboard focus navigator from the focusable
//!   controls the declaration marks.
//!
//! Pure computation over the two bound modules: no platform calls, no
//! rendering, no unsafe.

use crate::layout_scaling::{
    fit_window, fits, focus_ring, overflow, shrink_to_fit, DisplayScale, FocusItem, FocusNavigator,
    GuiLayoutTarget, LayoutMetrics, LayoutScaling, NavKey, NavOutcome, Region, ResolutionClass,
    TypeScale, DESIGN_HEIGHT, DESIGN_WIDTH, DPI_BASELINE, MAX_DISPLAY_DPI, MAX_DISPLAY_SCALE,
    MAX_LAYOUT_MARGIN, MAX_LAYOUT_SCALE, MAX_WINDOW_DIM, MIN_DISPLAY_DPI, MIN_DISPLAY_SCALE,
    MIN_FITTED_HEIGHT, MIN_FITTED_WIDTH, MIN_LAYOUT_MARGIN, MIN_LAYOUT_SCALE, MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH,
};
use crate::memory_budget::{BudgetBinding, ResidencyLedger, ResourceMode, UNBOUNDED_CEILING};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fmt;

/// The source format every declaration in this repository carries.
pub const WIDGET_FORMAT: &str = "dazzle.source.v3";
/// The widget slot catalog both declarations conform to.
pub const SLOT_CATALOG_ID: &str = "slot_catalog.widget";
/// The schema version of that catalog.
pub const SLOT_CATALOG_SCHEMA_VERSION: u64 = 2;

/// The memory-budget widget identity and its declaration path.
pub const MEMORY_BUDGET_WIDGET_ID: &str = "widget.disc-library.memory-budget";
pub const MEMORY_BUDGET_WIDGET_PATH: &str = "design/widgets/widget.disc-library.memory-budget.dzv3";
/// Compile-time embedded memory-budget widget declaration so relocated binaries
/// work without an on-disk `design/` tree.
pub const MEMORY_BUDGET_WIDGET_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.memory-budget.dzv3");
/// The display-scale widget identity and its declaration path.
pub const DISPLAY_SCALE_WIDGET_ID: &str = "widget.disc-library.display-scale";
pub const DISPLAY_SCALE_WIDGET_PATH: &str = "design/widgets/widget.disc-library.display-scale.dzv3";
/// Compile-time embedded display-scale widget declaration so relocated binaries
/// work without an on-disk `design/` tree.
pub const DISPLAY_SCALE_WIDGET_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.display-scale.dzv3");

/// The data contracts the two widgets bind, shared with the host.
pub const MEMORY_BUDGET_DATA_CONTRACT: &str = "memory.budget.residency";
pub const DISPLAY_SCALE_DATA_CONTRACT: &str = "display.layout.metrics";

/// The actions the memory-budget widget declares. Each one binds to a ledger
/// operation: [`select_memory_mode`], [`load_module`] and [`release_module`].
pub const MEMORY_BUDGET_ACTIONS: [&str; 3] =
    ["select_memory_mode", "load_module", "release_module"];
/// The actions the display-scale widget declares. Each one binds to a layout
/// operation: [`restore_default_scale`] and the `fit_window_to_screen` action.
pub const DISPLAY_SCALE_ACTIONS: [&str; 2] = ["restore_default_scale", "fit_to_screen"];

/// The summary line the display-scale widget declares. Rendering it with a
/// [`DisplayScaleView`] reproduces the profile's own summary string.
pub const SCALE_SUMMARY_FORMAT: &str =
    "{width}x{height} {class} at {percent}% -> layout scale {scale}";

/// One slot of `slot_catalog.widget`, schema version 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogSlot {
    /// The slot identity.
    pub id: &'static str,
    /// Fewest instances the slot may hold.
    pub min_count: u64,
    /// Most instances the slot may hold.
    pub max_count: u64,
    /// The slot's position in the catalog.
    pub order: u64,
    /// The slot's content type.
    pub slot_type: &'static str,
    /// The node types the slot accepts, in catalog order.
    pub allowed_nesting: &'static [&'static str],
}

/// The `slot_catalog.widget` schema version 2 table. The unit tests pin these
/// cardinalities, types, orders and nesting rules; a declaration that drifts
/// from the catalog fails validation. The vocabulary is the one the sibling
/// widget declarations in `design/widgets/` carry, so every widget in the
/// folder speaks the same catalog language.
pub const WIDGET_SLOT_CATALOG: [CatalogSlot; 5] = [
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

/// A contract violation found while validating a declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContractError {
    /// The declaration could not be read.
    Io(String),
    /// The declaration could not be parsed as JSON.
    Parse(String),
    /// A required field is missing, malformed or disagrees with the binding.
    Field { field: String, message: String },
    /// A slot declaration disagrees with the slot catalog.
    Slot { slot: String, message: String },
    /// The stored content digest disagrees with the recomputed one.
    Digest {
        declared: String,
        recomputed: String,
    },
    /// User-facing text breaks an R15 or R22 rule.
    UserText { field: String, violation: String },
}

impl fmt::Display for ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContractError::Io(message) => write!(f, "io: {message}"),
            ContractError::Parse(message) => write!(f, "parse: {message}"),
            ContractError::Field { field, message } => {
                write!(f, "field {field:?}: {message}")
            }
            ContractError::Slot { slot, message } => {
                write!(f, "slot {slot:?}: {message}")
            }
            ContractError::Digest {
                declared,
                recomputed,
            } => write!(
                f,
                "content digest: declared {declared}, recomputed {recomputed}"
            ),
            ContractError::UserText { field, violation } => {
                write!(f, "user text {field:?}: {violation}")
            }
        }
    }
}

/// The canonical digest of a declaration: sha256 over the compact JSON with
/// sorted object keys and the `content_digest` field removed, prefixed
/// `sha256:`. This is the recipe the shipped `design/pages/*.dzv3` files
/// carry; recomputing it detects any tampering with a declaration.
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

/// Embedded compile-time source for the scaling widget declarations shipped
/// with this module.
pub fn embedded_widget_source(relative: &str) -> Option<&'static str> {
    match relative {
        MEMORY_BUDGET_WIDGET_PATH => Some(MEMORY_BUDGET_WIDGET_SOURCE),
        DISPLAY_SCALE_WIDGET_PATH => Some(DISPLAY_SCALE_WIDGET_SOURCE),
        _ => None,
    }
}

/// Resolve a design-document path for non-embedded declarations (used by tests
/// that cross-check on-disk `.dzv3` files against embedded constants).
pub fn widget_document_path(relative: &str) -> std::path::PathBuf {
    let from_manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    if from_manifest.exists() {
        return from_manifest;
    }
    std::path::PathBuf::from(relative)
}

/// Read and parse a design declaration. Shipped scaling widgets load directly
/// from their compile-time `include_str!` sources so relocated binaries never
/// depend on `design/` existing on disk.
pub fn load_widget(relative: &str) -> Result<Value, ContractError> {
    if let Some(embedded) = embedded_widget_source(relative) {
        return serde_json::from_str(embedded)
            .map_err(|e| ContractError::Parse(format!("{relative}: {e}")));
    }
    let path = widget_document_path(relative);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| ContractError::Io(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text)
        .map_err(|e| ContractError::Parse(format!("{}: {e}", path.display())))
}

/// Validate both embedded scaling widget declarations and their host contract.
pub fn validate_shipped_scaling_declarations() -> Result<(), ContractError> {
    let memory = load_widget(MEMORY_BUDGET_WIDGET_PATH)?;
    validate_widget(
        &memory,
        MEMORY_BUDGET_WIDGET_ID,
        &MEMORY_BUDGET_ACTIONS,
        MEMORY_BUDGET_DATA_CONTRACT,
    )?;
    validate_memory_budget_host_contract(&memory)?;
    let display = load_widget(DISPLAY_SCALE_WIDGET_PATH)?;
    validate_widget(
        &display,
        DISPLAY_SCALE_WIDGET_ID,
        &DISPLAY_SCALE_ACTIONS,
        DISPLAY_SCALE_DATA_CONTRACT,
    )?;
    validate_display_scale_host_contract(&display)?;
    Ok(())
}

fn expect_str(container: &Value, field: &str, want: &str) -> Result<(), ContractError> {
    let got = container
        .get(field)
        .and_then(|v| v.as_str())
        .ok_or_else(|| ContractError::Field {
            field: field.to_owned(),
            message: "missing or not a string".to_owned(),
        })?;
    if got != want {
        return Err(ContractError::Field {
            field: field.to_owned(),
            message: format!("expected {want:?}, found {got:?}"),
        });
    }
    Ok(())
}

/// The sorted string form of a JSON array of strings or integers, for
/// comparison. The shipped declarations write integer reference values.
fn sorted_str_array(value: Option<&Value>) -> Vec<String> {
    match value.and_then(|v| v.as_array()) {
        Some(items) => {
            let mut out: Vec<String> = items
                .iter()
                .filter_map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .or_else(|| v.as_i64().map(|number| number.to_string()))
                })
                .collect();
            out.sort();
            out
        }
        None => Vec::new(),
    }
}

/// Check the declaration's `slots` array against the `slot_catalog.widget`
/// table: the same slot identities, the same cardinalities, the same types
/// and the same allowed nesting, and nothing extra.
pub fn validate_slots(document: &Value) -> Result<(), ContractError> {
    let slots = document
        .get("slots")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ContractError::Field {
            field: "slots".to_owned(),
            message: "missing or not an array".to_owned(),
        })?;
    if slots.len() != WIDGET_SLOT_CATALOG.len() {
        return Err(ContractError::Slot {
            slot: "catalog".to_owned(),
            message: format!(
                "expected {} catalog slots, found {}",
                WIDGET_SLOT_CATALOG.len(),
                slots.len()
            ),
        });
    }
    for catalog in WIDGET_SLOT_CATALOG {
        let entry = slots
            .iter()
            .find(|s| s.get("id").and_then(|i| i.as_str()) == Some(catalog.id))
            .ok_or_else(|| ContractError::Slot {
                slot: catalog.id.to_owned(),
                message: "not declared".to_owned(),
            })?;
        let min = entry.get("min_count").and_then(|v| v.as_u64());
        if min != Some(catalog.min_count) {
            return Err(ContractError::Slot {
                slot: catalog.id.to_owned(),
                message: format!("min_count: expected {}, found {min:?}", catalog.min_count),
            });
        }
        let max = entry.get("max_count").and_then(|v| v.as_u64());
        if max != Some(catalog.max_count) {
            return Err(ContractError::Slot {
                slot: catalog.id.to_owned(),
                message: format!("max_count: expected {}, found {max:?}", catalog.max_count),
            });
        }
        let order = entry.get("order").and_then(|v| v.as_u64());
        if order != Some(catalog.order) {
            return Err(ContractError::Slot {
                slot: catalog.id.to_owned(),
                message: format!("order: expected {}, found {order:?}", catalog.order),
            });
        }
        let optional = entry.get("optional").and_then(|v| v.as_bool());
        if optional != Some(catalog.min_count == 0) {
            return Err(ContractError::Slot {
                slot: catalog.id.to_owned(),
                message: format!("optional: expected {}", catalog.min_count == 0),
            });
        }
        let slot_type = entry.get("type").and_then(|v| v.as_str());
        if slot_type != Some(catalog.slot_type) {
            return Err(ContractError::Slot {
                slot: catalog.id.to_owned(),
                message: format!(
                    "type: expected {:?}, found {slot_type:?}",
                    catalog.slot_type
                ),
            });
        }
        let declared_nesting = sorted_str_array(entry.get("allowed_nesting"));
        let mut catalog_nesting: Vec<String> = catalog
            .allowed_nesting
            .iter()
            .map(|s| s.to_string())
            .collect();
        catalog_nesting.sort();
        if declared_nesting != catalog_nesting {
            return Err(ContractError::Slot {
                slot: catalog.id.to_owned(),
                message: format!(
                    "allowed_nesting: expected {catalog_nesting:?}, found {declared_nesting:?}"
                ),
            });
        }
    }
    Ok(())
}

/// The user-facing text fields the R15 and R22 rules govern. The scan covers
/// the declaration's own title and description and every user-facing string
/// inside the object tree; contract metadata (capability group identities,
/// the host identity, the standard reference) is not user-facing text.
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

/// Tokens R15 keeps out of user-facing text: the product's own name, the
/// forbidden qualifiers, and model or company names. The list carries every
/// token the shipped conformance layer forbids.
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

fn collect_user_text(value: &Value, path: &str, out: &mut Vec<(String, String)>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let child_path = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                if USER_TEXT_KEYS.contains(&key.as_str()) {
                    if let Some(text) = child.as_str() {
                        out.push((child_path.clone(), text.to_owned()));
                    }
                }
                collect_user_text(child, &child_path, out);
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                collect_user_text(child, &format!("{path}[{index}]"), out);
            }
        }
        _ => {}
    }
}

/// Scan every user-facing string of a declaration. R15: no product name, no
/// forbidden qualifier, no model or company name. R22: no digit at all in
/// user-facing text, so no version or sequence label can hide there.
pub fn scan_user_text(document: &Value) -> Result<(), ContractError> {
    let mut texts: Vec<(String, String)> = Vec::new();
    for key in ["title", "description"] {
        if let Some(text) = document.get(key).and_then(|v| v.as_str()) {
            texts.push((key.to_owned(), text.to_owned()));
        }
    }
    if let Some(tree) = document.get("object_tree") {
        collect_user_text(tree, "object_tree", &mut texts);
    }
    for (field, text) in &texts {
        let lower = text.to_ascii_lowercase();
        for token in FORBIDDEN_USER_TOKENS {
            if lower.contains(token) {
                return Err(ContractError::UserText {
                    field: field.clone(),
                    violation: format!("forbidden token {token:?} in {text:?}"),
                });
            }
        }
        for ch in text.chars() {
            if ch.is_ascii_digit() {
                return Err(ContractError::UserText {
                    field: field.clone(),
                    violation: format!("digit {ch:?} in user-facing text {text:?}"),
                });
            }
        }
    }
    Ok(())
}

/// Check the declared target contract's display-scale range against the
/// layout scaling clamp: both widgets render through the same profile, so
/// both must declare the range [`MIN_DISPLAY_SCALE`, `MAX_DISPLAY_SCALE`]
/// allows, and the reference values must include both ends.
pub fn validate_target_range(document: &Value) -> Result<(), ContractError> {
    let dpi = document
        .get("target_contract")
        .and_then(|t| t.get("dpi_percent"))
        .ok_or_else(|| ContractError::Field {
            field: "target_contract.dpi_percent".to_owned(),
            message: "missing".to_owned(),
        })?;
    let want_min = (MIN_DISPLAY_SCALE * 100.0) as i64;
    let want_max = (MAX_DISPLAY_SCALE * 100.0) as i64;
    if dpi.get("min").and_then(|v| v.as_i64()) != Some(want_min) {
        return Err(ContractError::Field {
            field: "target_contract.dpi_percent.min".to_owned(),
            message: format!("expected {want_min}, the display-scale clamp floor"),
        });
    }
    if dpi.get("max").and_then(|v| v.as_i64()) != Some(want_max) {
        return Err(ContractError::Field {
            field: "target_contract.dpi_percent.max".to_owned(),
            message: format!("expected {want_max}, the display-scale clamp ceiling"),
        });
    }
    let references = sorted_str_array(dpi.get("reference_values"));
    let want_min_string = want_min.to_string();
    let want_max_string = want_max.to_string();
    if !references.contains(&want_min_string) || !references.contains(&want_max_string) {
        return Err(ContractError::Field {
            field: "target_contract.dpi_percent.reference_values".to_owned(),
            message: format!("must include both ends {want_min} and {want_max}"),
        });
    }
    Ok(())
}

/// The component type every action node carries. The sibling widget
/// declarations instantiate actions the same way: a `component.v3.control.button`
/// whose `properties.command` names the action.
pub const ACTION_NODE_TYPE: &str = "component.v3.control.button";

fn collect_action_nodes(node: &Value, out: &mut Vec<(String, bool, bool)>) {
    if let Some(command) = node
        .get("properties")
        .and_then(|p| p.get("command"))
        .and_then(|v| v.as_str())
    {
        let in_actions_slot = node
            .get("layout")
            .and_then(|l| l.get("slot"))
            .and_then(|v| v.as_str())
            == Some("actions");
        let is_button = node.get("type").and_then(|v| v.as_str()) == Some(ACTION_NODE_TYPE);
        out.push((command.to_owned(), in_actions_slot, is_button));
    }
    if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
        for child in children {
            collect_action_nodes(child, out);
        }
    }
}

/// Check that every declared action is instantiated as a button node in the
/// actions slot, and that the actions slot holds nothing else.
fn validate_action_nodes(document: &Value, actions: &[&str]) -> Result<(), ContractError> {
    let tree = document
        .get("object_tree")
        .ok_or_else(|| ContractError::Field {
            field: "object_tree".to_owned(),
            message: "missing".to_owned(),
        })?;
    let mut found: Vec<(String, bool, bool)> = Vec::new();
    collect_action_nodes(tree, &mut found);
    let mut found_ids: Vec<String> = found.iter().map(|(id, _, _)| id.clone()).collect();
    found_ids.sort();
    let mut expected: Vec<String> = actions.iter().map(|s| s.to_string()).collect();
    expected.sort();
    if found_ids != expected {
        return Err(ContractError::Field {
            field: "actions".to_owned(),
            message: format!(
                "action nodes {found_ids:?} disagree with the declared actions {expected:?}"
            ),
        });
    }
    for (id, in_actions_slot, is_button) in &found {
        if !in_actions_slot {
            return Err(ContractError::Field {
                field: format!("object_tree.actions.{id}"),
                message: "the action node is not placed in the actions slot".to_owned(),
            });
        }
        if !is_button {
            return Err(ContractError::Field {
                field: format!("object_tree.actions.{id}"),
                message: format!("the action node is not a {ACTION_NODE_TYPE}"),
            });
        }
    }
    Ok(())
}

/// Validate a widget declaration against everything this binding checks:
/// the format and identity, the slot catalog conformance, the canonical
/// content digest, the declared actions and data contracts, the object-tree
/// root, the R15/R22 user-text rules and the target-contract range. The
/// widget-specific host subcontracts are checked by the two dedicated
/// validators.
pub fn validate_widget(
    document: &Value,
    id: &str,
    actions: &[&str],
    data_contract: &str,
) -> Result<(), ContractError> {
    validate_widget_inner(document, id, actions, data_contract, true)
}

/// Validate a widget declaration structurally for runtime operations without
/// gating execution on a non-safety `content_digest` bookkeeping hash.
pub fn validate_widget_runtime(
    document: &Value,
    id: &str,
    actions: &[&str],
    data_contract: &str,
) -> Result<(), ContractError> {
    validate_widget_inner(document, id, actions, data_contract, false)
}

fn validate_widget_inner(
    document: &Value,
    id: &str,
    actions: &[&str],
    data_contract: &str,
    verify_digest: bool,
) -> Result<(), ContractError> {
    if !document.is_object() {
        return Err(ContractError::Parse(
            "the widget document is not a JSON object".to_owned(),
        ));
    }
    expect_str(document, "format", WIDGET_FORMAT)?;
    expect_str(document, "declaration_kind", "widget")?;
    expect_str(document, "surface_class", "widget")?;
    expect_str(document, "id", id)?;
    for key in ["title", "description"] {
        let text =
            document
                .get(key)
                .and_then(|v| v.as_str())
                .ok_or_else(|| ContractError::Field {
                    field: key.to_owned(),
                    message: "missing or not a string".to_owned(),
                })?;
        if text.trim().is_empty() {
            return Err(ContractError::Field {
                field: key.to_owned(),
                message: "empty user-facing text".to_owned(),
            });
        }
    }
    let catalog = document
        .get("host_contract")
        .and_then(|h| h.get("slot_catalog"))
        .ok_or_else(|| ContractError::Field {
            field: "host_contract.slot_catalog".to_owned(),
            message: "missing".to_owned(),
        })?;
    expect_str(catalog, "catalog", SLOT_CATALOG_ID)?;
    if catalog.get("schema_version").and_then(|v| v.as_u64()) != Some(SLOT_CATALOG_SCHEMA_VERSION) {
        return Err(ContractError::Field {
            field: "host_contract.slot_catalog.schema_version".to_owned(),
            message: format!(
                "expected {}, found {:?}",
                SLOT_CATALOG_SCHEMA_VERSION,
                catalog.get("schema_version")
            ),
        });
    }
    expect_str(catalog, "ownership", "widget_owned")?;
    if catalog
        .get("stable_identity_required")
        .and_then(|v| v.as_bool())
        != Some(true)
    {
        return Err(ContractError::Field {
            field: "host_contract.slot_catalog.stable_identity_required".to_owned(),
            message: "the catalog requires stable identities".to_owned(),
        });
    }
    validate_slots(document)?;
    if verify_digest {
        let declared = document
            .get("content_digest")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ContractError::Field {
                field: "content_digest".to_owned(),
                message: "missing".to_owned(),
            })?;
        let recomputed = canonical_digest(document);
        if declared != recomputed {
            return Err(ContractError::Digest {
                declared: declared.to_owned(),
                recomputed,
            });
        }
    }
    // The declaration convention every shipped widget declaration carries:
    // actions are instantiated as button nodes in the actions slot, and the
    // top-level actions array stays empty.
    let doc_actions = document
        .get("actions")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ContractError::Field {
            field: "actions".to_owned(),
            message: "missing or not an array".to_owned(),
        })?;
    if !doc_actions.is_empty() {
        return Err(ContractError::Field {
            field: "actions".to_owned(),
            message: format!(
                "expected an empty array, the action nodes carry the actions, found {doc_actions:?}"
            ),
        });
    }
    validate_action_nodes(document, actions)?;
    let contracts = document
        .get("data_contracts")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ContractError::Field {
            field: "data_contracts".to_owned(),
            message: "missing or not an array".to_owned(),
        })?;
    if !contracts.iter().any(|v| v.as_str() == Some(data_contract)) {
        return Err(ContractError::Field {
            field: "data_contracts".to_owned(),
            message: format!("does not declare {data_contract:?}"),
        });
    }
    for key in ["state_matrix", "acceptance_scenarios"] {
        let list = document
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| ContractError::Field {
                field: key.to_owned(),
                message: "missing or not an array".to_owned(),
            })?;
        if list.is_empty() {
            return Err(ContractError::Field {
                field: key.to_owned(),
                message: "empty".to_owned(),
            });
        }
    }
    let host = document
        .get("host_contract")
        .ok_or_else(|| ContractError::Field {
            field: "host_contract".to_owned(),
            message: "missing".to_owned(),
        })?;
    expect_str(host, "surface_identity", id)?;
    let host_slots = sorted_str_array(host.get("slot_catalog").and_then(|c| c.get("slots")));
    let mut catalog_ids: Vec<String> = WIDGET_SLOT_CATALOG
        .iter()
        .map(|s| s.id.to_owned())
        .collect();
    catalog_ids.sort();
    if host_slots != catalog_ids {
        return Err(ContractError::Field {
            field: "host_contract.slot_catalog.slots".to_owned(),
            message: format!("expected {catalog_ids:?}, found {host_slots:?}"),
        });
    }
    let tree = document
        .get("object_tree")
        .ok_or_else(|| ContractError::Field {
            field: "object_tree".to_owned(),
            message: "missing".to_owned(),
        })?;
    expect_str(tree, "id", id)?;
    expect_str(tree, "type", ROOT_NODE_TYPE)?;
    expect_str(tree, "widget_class", "widget")?;
    expect_str(tree, "slot", "root")?;
    check_stable_id(
        document.get("stable_id").and_then(|v| v.as_str()),
        "the declaration",
    )?;
    validate_node_structure(tree)?;
    scan_user_text(document)?;
    validate_target_range(document)?;
    Ok(())
}

/// The component type the widget root carries. The sibling widget
/// declarations root their trees the same way.
pub const ROOT_NODE_TYPE: &str = "component.v3.layout.group";

/// Check that a stable identity has the identifier form the catalog
/// requires: a 36-character UUID with hyphens at positions 8, 13, 18 and 23
/// and hexadecimal digits elsewhere.
fn check_stable_id(stable_id: Option<&str>, owner: &str) -> Result<(), ContractError> {
    let stable_id = stable_id.unwrap_or("");
    let characters: Vec<char> = stable_id.chars().collect();
    let well_formed = characters.len() == 36
        && [8usize, 13, 18, 23]
            .iter()
            .all(|index| characters[*index] == '-')
        && characters.iter().enumerate().all(|(index, character)| {
            matches!(index, 8 | 13 | 18 | 23) || character.is_ascii_hexdigit()
        });
    if !well_formed {
        return Err(ContractError::Field {
            field: "stable_id".to_owned(),
            message: format!(
                "{owner} carries the stable identity {stable_id:?}, which is not an identifier"
            ),
        });
    }
    Ok(())
}

/// Check the object tree's structural rules: every node declares an identity,
/// a stable identifier, a slot, a type and a widget class; node identities are
/// unique; and the child orders of every node repeat nothing, so the render
/// order of each family is total.
fn validate_node_structure(tree: &Value) -> Result<(), ContractError> {
    let mut ids: Vec<String> = Vec::new();
    fn walk(node: &Value, ids: &mut Vec<String>) -> Result<(), ContractError> {
        if !node.is_object() {
            return Err(ContractError::Field {
                field: "object_tree".to_owned(),
                message: "a node is not an object".to_owned(),
            });
        }
        let id = node
            .get("id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ContractError::Field {
                field: "object_tree.id".to_owned(),
                message: "a node declares no identity".to_owned(),
            })?;
        if ids.contains(&id.to_owned()) {
            return Err(ContractError::Field {
                field: format!("object_tree.{id}"),
                message: "the declaration carries this node identity twice".to_owned(),
            });
        }
        ids.push(id.to_owned());
        check_stable_id(node.get("stable_id").and_then(|v| v.as_str()), id)?;
        for key in ["slot", "type", "widget_class"] {
            let text =
                node.get(key)
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| ContractError::Field {
                        field: format!("object_tree.{id}.{key}"),
                        message: "missing or not a string".to_owned(),
                    })?;
            if text.is_empty() {
                return Err(ContractError::Field {
                    field: format!("object_tree.{id}.{key}"),
                    message: "empty".to_owned(),
                });
            }
        }
        let mut orders: Vec<i64> = Vec::new();
        if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
            for child in children {
                let order = child
                    .get("layout")
                    .and_then(|l| l.get("order"))
                    .and_then(|v| v.as_i64())
                    .ok_or_else(|| ContractError::Field {
                        field: format!("object_tree.{id}.layout.order"),
                        message: "a child declares no layout order".to_owned(),
                    })?;
                orders.push(order);
                walk(child, ids)?;
            }
        }
        orders.sort();
        if !orders.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(ContractError::Field {
                field: format!("object_tree.{id}.layout.order"),
                message: format!("the child orders {orders:?} repeat"),
            });
        }
        Ok(())
    }
    walk(tree, &mut ids)
}

fn find_node_by_control(document: &Value, control: &str) -> Option<Value> {
    fn walk(node: &Value, control: &str) -> Option<Value> {
        if node
            .get("properties")
            .and_then(|p| p.get("control"))
            .and_then(|v| v.as_str())
            == Some(control)
        {
            return Some(node.clone());
        }
        for child in node.get("children").and_then(|c| c.as_array())? {
            if let Some(found) = walk(child, control) {
                return Some(found);
            }
        }
        None
    }
    walk(document.get("object_tree")?, control)
}

/// Validate the memory-budget widget's host contract against R16: the
/// default budget share is one half of each measured capacity, the unified
/// backing is counted once, the display reserve is preserved and spill
/// eviction is reported. The mode selector must default to the Rust default
/// mode, and the option marked default must be that mode.
pub fn validate_memory_budget_host_contract(document: &Value) -> Result<(), ContractError> {
    let budget = document
        .get("host_contract")
        .and_then(|h| h.get("memory_budget"))
        .ok_or_else(|| ContractError::Field {
            field: "host_contract.memory_budget".to_owned(),
            message: "missing".to_owned(),
        })?;
    for field in ["device_local_default_fraction", "host_default_fraction"] {
        if budget.get(field).and_then(|v| v.as_f64()) != Some(0.5) {
            return Err(ContractError::Field {
                field: format!("host_contract.memory_budget.{field}"),
                message: "the R16 default share is one half".to_owned(),
            });
        }
    }
    if budget
        .get("unified_backing_counted_once")
        .and_then(|v| v.as_bool())
        != Some(true)
    {
        return Err(ContractError::Field {
            field: "host_contract.memory_budget.unified_backing_counted_once".to_owned(),
            message: "must be true".to_owned(),
        });
    }
    expect_str(budget, "operating_system_display_reserve", "preserved")?;
    expect_str(budget, "spill_eviction", "reported")?;
    let default_mode = ResourceMode::default().label().to_ascii_lowercase();
    let selector = find_node_by_control(document, "segmented_selector").ok_or_else(|| {
        ContractError::Field {
            field: "object_tree segmented_selector".to_owned(),
            message: "no mode selector declared".to_owned(),
        }
    })?;
    if selector
        .get("properties")
        .and_then(|p| p.get("default_selected"))
        .and_then(|v| v.as_str())
        != Some(default_mode.as_str())
    {
        return Err(ContractError::Field {
            field: "object_tree segmented_selector.default_selected".to_owned(),
            message: format!("must default to {default_mode:?}"),
        });
    }
    fn walk_options(node: &Value, default_mode: &str, saw: &mut bool, mismatch: &mut bool) {
        if node
            .get("properties")
            .and_then(|p| p.get("control"))
            .and_then(|v| v.as_str())
            == Some("segmented_option")
            && node
                .get("properties")
                .and_then(|p| p.get("default"))
                .and_then(|v| v.as_bool())
                == Some(true)
        {
            *saw = true;
            if node
                .get("properties")
                .and_then(|p| p.get("option"))
                .and_then(|v| v.as_str())
                != Some(default_mode)
            {
                *mismatch = true;
            }
        }
        if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
            for child in children {
                walk_options(child, default_mode, saw, mismatch);
            }
        }
    }
    let mut saw_default_option = false;
    let mut default_mismatch = false;
    walk_options(
        document.get("object_tree").unwrap_or(&Value::Null),
        &default_mode,
        &mut saw_default_option,
        &mut default_mismatch,
    );
    if !saw_default_option {
        return Err(ContractError::Field {
            field: "object_tree segmented_option.default".to_owned(),
            message: "no option is marked default".to_owned(),
        });
    }
    if default_mismatch {
        return Err(ContractError::Field {
            field: "object_tree segmented_option.option".to_owned(),
            message: format!("the default option is not {default_mode:?}"),
        });
    }
    Ok(())
}

/// Validate the display-scale widget's host contract against the layout
/// scaling module: the design basis, the DPI baseline, the clamped
/// display-scale and layout-scale ranges, and the equal-read guarantee.
pub fn validate_display_scale_host_contract(document: &Value) -> Result<(), ContractError> {
    let scaling = document
        .get("host_contract")
        .and_then(|h| h.get("layout_scaling"))
        .ok_or_else(|| ContractError::Field {
            field: "host_contract.layout_scaling".to_owned(),
            message: "missing".to_owned(),
        })?;
    let basis = scaling
        .get("design_basis_dip")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ContractError::Field {
            field: "host_contract.layout_scaling.design_basis_dip".to_owned(),
            message: "missing or not an array".to_owned(),
        })?;
    if basis.len() != 2
        || basis[0].as_i64() != Some(DESIGN_WIDTH as i64)
        || basis[1].as_i64() != Some(DESIGN_HEIGHT as i64)
    {
        return Err(ContractError::Field {
            field: "host_contract.layout_scaling.design_basis_dip".to_owned(),
            message: format!("must be [{DESIGN_WIDTH}, {DESIGN_HEIGHT}]"),
        });
    }
    if scaling.get("dpi_baseline").and_then(|v| v.as_i64()) != Some(DPI_BASELINE as i64) {
        return Err(ContractError::Field {
            field: "host_contract.layout_scaling.dpi_baseline".to_owned(),
            message: format!("must be {DPI_BASELINE}"),
        });
    }
    let display_range = scaling
        .get("display_scale_percent_range")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ContractError::Field {
            field: "host_contract.layout_scaling.display_scale_percent_range".to_owned(),
            message: "missing or not an array".to_owned(),
        })?;
    if display_range.len() != 2
        || display_range[0].as_i64() != Some((MIN_DISPLAY_SCALE * 100.0) as i64)
        || display_range[1].as_i64() != Some((MAX_DISPLAY_SCALE * 100.0) as i64)
    {
        return Err(ContractError::Field {
            field: "host_contract.layout_scaling.display_scale_percent_range".to_owned(),
            message: format!(
                "must be [{}, {}], the display-scale clamp",
                (MIN_DISPLAY_SCALE * 100.0) as i64,
                (MAX_DISPLAY_SCALE * 100.0) as i64
            ),
        });
    }
    let scale_range = scaling
        .get("layout_scale_range")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ContractError::Field {
            field: "host_contract.layout_scaling.layout_scale_range".to_owned(),
            message: "missing or not an array".to_owned(),
        })?;
    if scale_range.len() != 2
        || scale_range[0].as_f64() != Some(MIN_LAYOUT_SCALE as f64)
        || scale_range[1].as_f64() != Some(MAX_LAYOUT_SCALE as f64)
    {
        return Err(ContractError::Field {
            field: "host_contract.layout_scaling.layout_scale_range".to_owned(),
            message: format!(
                "must be [{MIN_LAYOUT_SCALE}, {MAX_LAYOUT_SCALE}], the layout-scale clamp"
            ),
        });
    }
    if scaling
        .get("same_logical_window_reads_same_on_every_monitor")
        .and_then(|v| v.as_bool())
        != Some(true)
    {
        return Err(ContractError::Field {
            field: "host_contract.layout_scaling.same_logical_window_reads_same_on_every_monitor"
                .to_owned(),
            message: "must be true".to_owned(),
        });
    }
    Ok(())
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

/// Build the keyboard focus navigator over a declaration's focusable
/// controls. Every control starts enabled; traversal semantics (wrapping,
/// disabled skips, total outcome) are the navigator's own.
pub fn focus_order(document: &Value) -> FocusNavigator {
    FocusNavigator::new(
        focusable_control_ids(document)
            .into_iter()
            .map(|_| FocusItem::enabled())
            .collect(),
    )
}

/// The gauge fill for one budget axis: the resident share of the ceiling in
/// percent. A zero or unbounded ceiling means the axis carries no finite
/// bound, and the gauge reports no fill rather than a false zero.
pub fn gauge_percent(resident: u64, ceiling: u64) -> Option<f64> {
    if ceiling == 0 || ceiling == UNBOUNDED_CEILING {
        None
    } else {
        Some((resident as f64 / ceiling as f64) * 100.0)
    }
}

/// The steady state of the memory-budget widget. Priority: a ceiling the
/// residency exceeds outranks an unmeasured capacity, which outranks a
/// pending eviction report, which outranks the empty residency list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetState {
    /// No module is resident.
    Empty,
    /// Measured capacities and residency within every ceiling.
    Ready,
    /// The platform did not report capacity; no invented ceiling is in force.
    Unmeasured,
    /// A ceiling is exceeded right now. Ledger enforcement keeps this false;
    /// the view reports the ledger's truth either way.
    OverBudget,
    /// The operation that produced this view evicted modules to hold the
    /// budget.
    Evicted,
}

fn budget_state(
    over_budget: bool,
    measured: bool,
    evicted: bool,
    residency_empty: bool,
) -> BudgetState {
    if over_budget {
        BudgetState::OverBudget
    } else if !measured {
        BudgetState::Unmeasured
    } else if evicted {
        BudgetState::Evicted
    } else if residency_empty {
        BudgetState::Empty
    } else {
        BudgetState::Ready
    }
}

/// One resident module as the widget's residency list sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleGauge {
    /// The module name.
    pub name: String,
    /// Its resident system memory.
    pub system_bytes: u64,
    /// Its resident accelerator memory.
    pub accelerator_bytes: u64,
    /// Its share of the system ceiling, or no fill when the ceiling is zero.
    pub system_percent: Option<f64>,
    /// Its share of the accelerator ceiling, or no fill when the ceiling is
    /// zero.
    pub accelerator_percent: Option<f64>,
}

/// The memory-budget widget view: the authoritative ledger state rendered
/// for the widget's gauges, residency list and status surface.
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryBudgetView {
    /// The active resource mode.
    pub mode: ResourceMode,
    /// The user-facing mode label.
    pub mode_label: &'static str,
    /// Whether the platform measured any capacity.
    pub measured: bool,
    /// Whether system and accelerator memory are one coherent pool.
    pub unified: bool,
    /// The system budget ceiling.
    pub system_ceiling: u64,
    /// The accelerator budget ceiling.
    pub accelerator_ceiling: u64,
    /// The ceiling covering both resources.
    pub combined_ceiling: u64,
    /// Resident system memory.
    pub resident_system: u64,
    /// Resident accelerator memory.
    pub resident_accelerator: u64,
    /// Resident memory across both resources.
    pub resident_total: u64,
    /// System headroom under its ceiling.
    pub headroom_system: u64,
    /// Accelerator headroom under its ceiling.
    pub headroom_accelerator: u64,
    /// The system gauge fill, or no fill when the ceiling is zero.
    pub system_percent: Option<f64>,
    /// The accelerator gauge fill, or no fill when the ceiling is zero.
    pub accelerator_percent: Option<f64>,
    /// The combined-pool gauge fill, or no fill when the ceiling is zero.
    pub combined_percent: Option<f64>,
    /// The residency list entries.
    pub modules: Vec<ModuleGauge>,
    /// The modules the operation that produced this view evicted. A bare
    /// capture carries no report memory and holds an empty list.
    pub evicted: Vec<String>,
    /// Whether a ceiling is exceeded right now.
    pub over_budget: bool,
    /// The widget's steady state.
    pub state: BudgetState,
}

/// Derive the memory-budget widget view from the residency ledger. The view
/// carries no eviction report memory: a bare capture reports the ledger's
/// steady state only.
pub fn capture_memory_budget(ledger: &ResidencyLedger) -> MemoryBudgetView {
    let policy = ledger.policy();
    let capacity = ledger.capacity();
    let system_ceiling = policy.system_ceiling();
    let accelerator_ceiling = policy.accelerator_ceiling();
    let combined_ceiling = policy.combined_ceiling();
    let resident_system = ledger.resident_system();
    let resident_accelerator = ledger.resident_accelerator();
    let resident_total = ledger.resident_total();
    let over_budget = if capacity.unified {
        resident_total > combined_ceiling
    } else {
        resident_system > system_ceiling || resident_accelerator > accelerator_ceiling
    };
    let measured = capacity.system_total > 0 || capacity.accelerator_total > 0;
    let modules: Vec<ModuleGauge> = ledger
        .resident_modules()
        .into_iter()
        .map(|residency| ModuleGauge {
            name: residency.name,
            system_bytes: residency.system_bytes,
            accelerator_bytes: residency.accelerator_bytes,
            system_percent: gauge_percent(residency.system_bytes, system_ceiling),
            accelerator_percent: gauge_percent(residency.accelerator_bytes, accelerator_ceiling),
        })
        .collect();
    let modules_empty = modules.is_empty();
    MemoryBudgetView {
        mode: policy.mode,
        mode_label: policy.mode.label(),
        measured,
        unified: capacity.unified,
        system_ceiling,
        accelerator_ceiling,
        combined_ceiling,
        resident_system,
        resident_accelerator,
        resident_total,
        headroom_system: ledger.headroom_system(),
        headroom_accelerator: ledger.headroom_accelerator(),
        system_percent: gauge_percent(resident_system, system_ceiling),
        accelerator_percent: gauge_percent(resident_accelerator, accelerator_ceiling),
        combined_percent: gauge_percent(resident_total, combined_ceiling),
        modules,
        evicted: Vec::new(),
        over_budget,
        state: budget_state(over_budget, measured, false, modules_empty),
    }
}

fn apply_report(view: &mut MemoryBudgetView, evicted: Vec<String>) {
    view.evicted = evicted;
    if !view.evicted.is_empty() && matches!(view.state, BudgetState::Empty | BudgetState::Ready) {
        view.state = BudgetState::Evicted;
    }
}

/// The widget's `select_memory_mode` action: switch the mode, enforce the
/// new ceilings, and return the resulting view carrying any eviction report.
pub fn select_memory_mode(ledger: &mut ResidencyLedger, mode: ResourceMode) -> MemoryBudgetView {
    let report = ledger.set_mode(mode);
    let mut view = capture_memory_budget(ledger);
    apply_report(&mut view, report.evicted);
    view
}

/// The binding budget's user-facing label.
pub fn binding_label(binding: BudgetBinding) -> &'static str {
    match binding {
        BudgetBinding::System => "System",
        BudgetBinding::Accelerator => "Accelerator",
        BudgetBinding::Unified => "Unified",
    }
}

/// A load that did not fit, as the widget's status surface reports it: the
/// binding budget, its ceiling, the residency that stayed, and the modules
/// the attempt would have released.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadFailureView {
    /// The module that failed to load.
    pub name: String,
    /// System memory the module asked for.
    pub system_bytes: u64,
    /// Accelerator memory the module asked for.
    pub accelerator_bytes: u64,
    /// The budget that bound the load.
    pub binding: BudgetBinding,
    /// The binding budget's user-facing label.
    pub binding_label: &'static str,
    /// The binding budget's ceiling.
    pub ceiling: u64,
    /// Residency on the binding resource after the failed attempt.
    pub resident: u64,
    /// Modules the attempt would have released had it succeeded.
    pub evicted: Vec<String>,
}

/// The outcome of the widget's `load_module` action.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadAttempt {
    /// Whether the module loaded.
    pub ok: bool,
    /// The resulting view, carrying any eviction report.
    pub view: MemoryBudgetView,
    /// The failure report when the load did not fit.
    pub failure: Option<LoadFailureView>,
}

/// The widget's `load_module` action: load a module under the budget and
/// return the outcome as the widget reports it.
pub fn load_module(
    ledger: &mut ResidencyLedger,
    name: &str,
    system_bytes: u64,
    accelerator_bytes: u64,
) -> LoadAttempt {
    let outcome = ledger.load(name, system_bytes, accelerator_bytes);
    let ok = outcome.is_ok();
    let (evicted, failure) = match outcome {
        Ok(report) => (report.evicted.clone(), None),
        Err(failure) => (
            failure.evicted.clone(),
            Some(LoadFailureView {
                name: failure.name,
                system_bytes: failure.system_bytes,
                accelerator_bytes: failure.accelerator_bytes,
                binding: failure.binding,
                binding_label: binding_label(failure.binding),
                ceiling: failure.ceiling,
                resident: failure.resident,
                evicted: failure.evicted,
            }),
        ),
    };
    let mut view = capture_memory_budget(ledger);
    apply_report(&mut view, evicted);
    LoadAttempt { ok, view, failure }
}

/// The widget's `release_module` action: release a resident module and
/// return whether it was resident together with the resulting view.
pub fn release_module(ledger: &mut ResidencyLedger, name: &str) -> (bool, MemoryBudgetView) {
    let released = ledger.unload(name);
    (released, capture_memory_budget(ledger))
}

/// Whether content fits the container, and how far it overflows per axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FitState {
    /// The content fits on both axes.
    Fits,
    /// The content overflows by the named pixel amounts.
    Overflow { x: f32, y: f32 },
}

/// The display-scale widget view: the display profile and the layout metrics,
/// typography ladder and fit contract derived from it.
#[derive(Clone, Debug, PartialEq)]
pub struct DisplayScaleView {
    /// Physical client width in pixels.
    pub physical_width: u32,
    /// Physical client height in pixels.
    pub physical_height: u32,
    /// The pixel-class label of the profile.
    pub resolution_label: &'static str,
    /// The display scale in percent.
    pub display_percent: f32,
    /// The layout scale every metric derives from.
    pub layout_scale: f32,
    /// The one-line summary the status surface renders.
    pub summary: String,
    /// The spacing, control and focus metrics.
    pub metrics: LayoutMetrics,
    /// The typography ladder, largest tier first.
    pub type_tiers: [i32; 5],
    /// Whether the display report was unusable and defaulted to one hundred
    /// percent.
    pub defaulted: bool,
    /// Whether the display report fell outside the supported range and was
    /// clamped.
    pub clamped: bool,
}

/// Derive the display-scale widget view from a layout scaling profile.
pub fn capture_display_scale(scaling: &LayoutScaling) -> DisplayScaleView {
    DisplayScaleView {
        physical_width: scaling.physical_width,
        physical_height: scaling.physical_height,
        resolution_label: scaling.resolution.label(),
        display_percent: scaling.display.factor() * 100.0,
        layout_scale: scaling.scale,
        summary: scaling.summary(),
        metrics: scaling.metrics(),
        type_tiers: scaling.type_scale().tiers(),
        defaulted: false,
        clamped: false,
    }
}

/// Derive the display-scale widget view from a layout scaling profile and
/// the display report it was built from. The view refuses a profile whose
/// display scale disagrees with the report or whose layout scale disagrees
/// with the design basis its own physical size implies, and reports honestly
/// whether
/// the report defaulted (unusable) or clamped (out of range).
pub fn display_scale_from_report(
    scaling: &LayoutScaling,
    reported_dpi: f32,
) -> Result<DisplayScaleView, ContractError> {
    let expected = DisplayScale::from_dpi(reported_dpi);
    if (scaling.display.factor() - expected.factor()).abs() > 1e-6 {
        return Err(ContractError::Field {
            field: "display".to_owned(),
            message: format!(
                "the profile display scale {} disagrees with the report-derived {}",
                scaling.display.factor(),
                expected.factor()
            ),
        });
    }
    // The layout scale has to be the scale the profile's own physical size
    // implies over the design basis, bounded, or the view would draw metrics
    // the window cannot carry.
    let implied = (scaling.physical_width as f32 / DESIGN_WIDTH)
        .min(scaling.physical_height as f32 / DESIGN_HEIGHT)
        .clamp(MIN_LAYOUT_SCALE, MAX_LAYOUT_SCALE);
    if (implied - scaling.scale).abs() > 1e-6 {
        return Err(ContractError::Field {
            field: "display".to_owned(),
            message: format!(
                "the profile layout scale {:.4} disagrees with the {:.4} its {}x{} size implies",
                scaling.scale, implied, scaling.physical_width, scaling.physical_height
            ),
        });
    }
    let defaulted = !reported_dpi.is_finite() || reported_dpi <= 0.0;
    let lower = DPI_BASELINE * MIN_DISPLAY_SCALE;
    let upper = DPI_BASELINE * MAX_DISPLAY_SCALE;
    let clamped = !defaulted && (reported_dpi < lower || reported_dpi > upper);
    let mut view = capture_display_scale(scaling);
    view.defaulted = defaulted;
    view.clamped = clamped;
    Ok(view)
}

/// Render the declared summary format with a view's values. The rendering
/// reproduces the profile's own summary string.
pub fn render_summary_format(template: &str, view: &DisplayScaleView) -> String {
    template
        .replace("{width}", &view.physical_width.to_string())
        .replace("{height}", &view.physical_height.to_string())
        .replace("{class}", view.resolution_label)
        .replace("{percent}", &format!("{:.0}", view.display_percent))
        .replace("{scale}", &format!("{:.2}", view.layout_scale))
}

/// The widget's container contract: whether content fits the available
/// region, and the per-axis overflow when it does not.
pub fn container_fit(content_w: f32, content_h: f32, available: Region) -> FitState {
    let available_w = available.width.max(0) as f32;
    let available_h = available.height.max(0) as f32;
    if fits(content_w, content_h, available_w, available_h) {
        FitState::Fits
    } else {
        let (x, y) = overflow(content_w, content_h, available_w, available_h);
        FitState::Overflow { x, y }
    }
}

/// The bounded shrink factor at which content first fits the available
/// region. Content that already fits returns one; no usable extent returns
/// zero.
pub fn container_shrink(content_w: f32, content_h: f32, available: Region) -> f32 {
    shrink_to_fit(
        content_w,
        content_h,
        available.width.max(0) as f32,
        available.height.max(0) as f32,
    )
}

/// The widget's `restore_default_scale` action: the design basis at the
/// default display scale.
pub fn restore_default_scale() -> LayoutScaling {
    LayoutScaling::for_window(
        DESIGN_WIDTH as u32,
        DESIGN_HEIGHT as u32,
        DisplayScale::default(),
    )
}

// ---------------------------------------------------------------------------
// The layout scaling operation
// ---------------------------------------------------------------------------

/// The actions the layout scaling operation understands. `profile` is the
/// default and reports the display profile, the layout metrics and the
/// typography ladder derived from it, and the keyboard focus order.
///
/// [`restore_default_scale`] and the `fit_window_to_screen` action are the two
/// actions the display-scale widget declares; [`focus_order`] walks the
/// declaration's focusable controls instead of deriving one profile.
pub const LAYOUT_ACTIONS: [&str; 4] = [
    "profile",
    "restore_default_scale",
    "fit_window_to_screen",
    "focus_order",
];

/// The margin a fit leaves around the window when the request names none.
const FIT_MARGIN: u32 = 24;

/// One display report: the logical size the window occupies on a monitor and
/// the DPI the desktop reports for that monitor.
type DisplayReport = (u32, u32, f32);

/// The top-level fields accepted by the `layout_scaling` operation.
pub const LAYOUT_SCALING_FIELDS: [&str; 9] = [
    "action",
    "scale_preference",
    "display_dpi",
    "window_width",
    "window_height",
    "screen_width",
    "screen_height",
    "margin",
    "displays",
];

/// One live desktop monitor enumerated by the platform layer: its exact
/// physical framebuffer dimensions and its reported OS display DPI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveMonitor {
    /// Physical framebuffer width in pixels.
    pub physical_width: u32,
    /// Physical framebuffer height in pixels.
    pub physical_height: u32,
    /// Reported monitor/desktop DPI.
    pub dpi: f32,
}

/// The fields accepted inside each entry of `displays`.
pub const LAYOUT_DISPLAY_FIELDS: [&str; 3] = ["width", "height", "dpi"];

/// Read one whole-pixel count within `min..=max` from a request, or take the default.
fn pixels_in_range(
    input: &Value,
    field: &str,
    fallback: u32,
    min: u32,
    max: u32,
) -> Result<u32, String> {
    match input.get(field) {
        None => Ok(fallback),
        Some(value) => value
            .as_u64()
            .filter(|n| *n >= u64::from(min) && *n <= u64::from(max))
            .map(|n| n as u32)
            .ok_or_else(|| {
                format!("{field} must be a whole number of pixels between {min} and {max}")
            }),
    }
}

/// Read one required whole-pixel count within `min..=max` from a display entry.
fn required_pixels_in_range(input: &Value, field: &str, min: u32, max: u32) -> Result<u32, String> {
    let value = input
        .get(field)
        .ok_or_else(|| format!("display entry requires {field}"))?;
    value
        .as_u64()
        .filter(|n| *n >= u64::from(min) && *n <= u64::from(max))
        .map(|n| n as u32)
        .ok_or_else(|| format!("{field} must be a whole number of pixels between {min} and {max}"))
}

/// Read one optional DPI value strictly: rejects `null`, non-numbers,
/// non-finite values, and values outside the supported 50%..400% range
/// (`48..=384` DPI).
fn strict_dpi(container: &Value, field: &str, fallback: f32) -> Result<f32, String> {
    match container.get(field) {
        None => Ok(fallback),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("{field} must be a number between 48 and 384"))?;
            if !number.is_finite()
                || number < f64::from(MIN_DISPLAY_DPI)
                || number > f64::from(MAX_DISPLAY_DPI)
            {
                return Err(format!(
                    "{field} must be a finite number between {} and {}",
                    MIN_DISPLAY_DPI as u32, MAX_DISPLAY_DPI as u32
                ));
            }
            Ok(number as f32)
        }
    }
}

/// The layout scale the request pins, or `None` when it asks for `"auto"`.
/// Rejects `null`, empty/blank strings, non-strings, non-numbers, and values
/// outside the supported layout scale range (`0.5..=8.0`).
fn pinned_scale(input: &Value) -> Result<Option<(f32, bool)>, String> {
    let Some(requested) = input.get("scale_preference") else {
        return Ok(None);
    };
    let text = requested.as_str().ok_or_else(|| {
        "scale_preference must be \"auto\" or a number between 0.5 and 8.0".to_owned()
    })?;
    if text.is_empty() || text.trim() != text {
        return Err("scale_preference must not be empty or blank".to_owned());
    }
    if text.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let scale: f64 = text
        .parse()
        .map_err(|_| format!("scale_preference {text:?} is neither auto nor a number"))?;
    if !scale.is_finite()
        || scale < f64::from(MIN_LAYOUT_SCALE)
        || scale > f64::from(MAX_LAYOUT_SCALE)
    {
        return Err(format!(
            "scale_preference {text:?} must be between {MIN_LAYOUT_SCALE} and {MAX_LAYOUT_SCALE}"
        ));
    }
    Ok(Some((scale as f32, false)))
}

/// Validate a `layout_scaling` JSON payload strictly across CLI, MCP,
/// Operations GUI, and persisted `studio.json` defaults.
pub fn validate_layout_scaling_input(input: &Value, allow_action: bool) -> Result<(), String> {
    let map = input
        .as_object()
        .ok_or_else(|| "layout_scaling: expected a JSON object".to_owned())?;
    for key in map.keys() {
        if !LAYOUT_SCALING_FIELDS.contains(&key.as_str()) {
            return Err(format!("layout_scaling: unknown field {key:?}"));
        }
        if !allow_action && key == "action" {
            return Err("Provide action with the operation, not as a saved default".to_owned());
        }
    }
    if let Some(raw_action) = map.get("action") {
        let name = raw_action
            .as_str()
            .ok_or_else(|| format!("action must be one of {}", LAYOUT_ACTIONS.join(", ")))?;
        if name.is_empty() || name.trim() != name || !LAYOUT_ACTIONS.contains(&name) {
            return Err(format!(
                "Unknown layout action {name:?}; expected one of {}",
                LAYOUT_ACTIONS.join(", ")
            ));
        }
    }
    let _ = pinned_scale(input)?;
    let _ = strict_dpi(input, "display_dpi", DPI_BASELINE)?;
    let _ = pixels_in_range(
        input,
        "window_width",
        DESIGN_WIDTH as u32,
        MIN_WINDOW_WIDTH,
        MAX_WINDOW_DIM,
    )?;
    let _ = pixels_in_range(
        input,
        "window_height",
        DESIGN_HEIGHT as u32,
        MIN_WINDOW_HEIGHT,
        MAX_WINDOW_DIM,
    )?;
    let _ = pixels_in_range(
        input,
        "screen_width",
        DESIGN_WIDTH as u32,
        MIN_WINDOW_WIDTH,
        MAX_WINDOW_DIM,
    )?;
    let _ = pixels_in_range(
        input,
        "screen_height",
        DESIGN_HEIGHT as u32,
        MIN_WINDOW_HEIGHT,
        MAX_WINDOW_DIM,
    )?;
    let _ = pixels_in_range(
        input,
        "margin",
        FIT_MARGIN,
        MIN_LAYOUT_MARGIN,
        MAX_LAYOUT_MARGIN,
    )?;
    if let Some(raw_displays) = map.get("displays") {
        let entries = raw_displays.as_array().ok_or_else(|| {
            format!(
                "displays must be a non-empty array of monitor reports, found {}",
                match raw_displays {
                    Value::Null => "null",
                    Value::Bool(_) => "a switch",
                    Value::Number(_) => "a number",
                    Value::String(_) => "a string",
                    Value::Array(_) => "an array",
                    Value::Object(_) => "an object",
                }
            )
        })?;
        if entries.is_empty() {
            return Err("displays must not be empty".to_owned());
        }
        for entry in entries {
            let _ = reported_display(entry)?;
        }
    }
    Ok(())
}

/// Validate an explicit `layout_scaling` caller request before merging saved
/// settings: enforces `validate_layout_scaling_input` and refuses ambiguous
/// requests that combine `displays` with single-window `display_dpi`,
/// `window_width`, or `window_height`.
pub fn validate_explicit_layout_request(input: &Value) -> Result<(), String> {
    validate_layout_scaling_input(input, true)?;
    if let Some(map) = input.as_object() {
        if map.contains_key("displays") {
            for conflict in ["display_dpi", "window_width", "window_height"] {
                if map.contains_key(conflict) {
                    return Err(format!(
                        "layout_scaling: provide either displays or {conflict}, not both in the same request"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Read one monitor report strictly from a request entry.
fn reported_display(entry: &Value) -> Result<DisplayReport, String> {
    let map = entry
        .as_object()
        .ok_or_else(|| "each entry in displays must be a JSON object".to_owned())?;
    for key in map.keys() {
        if !LAYOUT_DISPLAY_FIELDS.contains(&key.as_str()) {
            return Err(format!("displays entry: unknown field {key:?}"));
        }
    }
    if entry.get("dpi").is_none() {
        return Err("display entry requires dpi".to_owned());
    }
    Ok((
        required_pixels_in_range(entry, "width", MIN_WINDOW_WIDTH, MAX_WINDOW_DIM)?,
        required_pixels_in_range(entry, "height", MIN_WINDOW_HEIGHT, MAX_WINDOW_DIM)?,
        strict_dpi(entry, "dpi", DPI_BASELINE)?,
    ))
}

/// The display reports the request describes. Absent, the request describes
/// the shipped window on a monitor at the persisted DPI.
fn displays_of(input: &Value) -> Result<Vec<DisplayReport>, String> {
    let width = pixels_in_range(
        input,
        "window_width",
        DESIGN_WIDTH as u32,
        MIN_WINDOW_WIDTH,
        MAX_WINDOW_DIM,
    )?;
    let height = pixels_in_range(
        input,
        "window_height",
        DESIGN_HEIGHT as u32,
        MIN_WINDOW_HEIGHT,
        MAX_WINDOW_DIM,
    )?;
    let dpi = strict_dpi(input, "display_dpi", DPI_BASELINE)?;
    match input.get("displays") {
        None => Ok(vec![(width, height, dpi)]),
        Some(Value::Array(entries)) => {
            if entries.is_empty() {
                return Err("displays must not be empty".to_owned());
            }
            entries.iter().map(reported_display).collect()
        }
        Some(other) => Err(format!(
            "displays must be a non-empty array of monitor reports, found {}",
            match other {
                Value::Null => "null",
                Value::Bool(_) => "a switch",
                Value::Number(_) => "a number",
                Value::String(_) => "a string",
                Value::Array(_) => "an array",
                Value::Object(_) => "an object",
            }
        )),
    }
}

/// The spacing, control and focus metrics as a JSON object.
fn metrics_json(metrics: &LayoutMetrics) -> Value {
    json!({
        "margin": metrics.margin,
        "gutter": metrics.gutter,
        "padding": metrics.padding,
        "row_height": metrics.row_height,
        "control_height": metrics.control_height,
        "control_height_large": metrics.control_height_large,
        "control_min_width": metrics.control_min_width,
        "icon": metrics.icon,
        "focus_ring": metrics.focus_ring,
        "min_target": metrics.min_target,
    })
}

/// The typography ladder as a JSON object, largest tier first.
fn type_json(tiers: &[i32; 5]) -> Value {
    json!({
        "page_title": tiers[0],
        "section": tiers[1],
        "body": tiers[2],
        "caption": tiers[3],
        "badge": tiers[4],
    })
}

/// One display report rendered as the widget's status surface shows it. The
/// physical window geometry, resolution class, summary, metrics, and typography
/// ladder all derive from the effective scale (accounting for pinned scale and,
/// on live monitors, screen-fitting) so the report, `fit_window_to_screen`, and
/// the live GUI agree completely.
fn display_report(
    index: usize,
    width: u32,
    height: u32,
    dpi: f32,
    pinned: Option<(f32, bool)>,
    screen_bounds: Option<(u32, u32, u32)>,
) -> Result<Value, String> {
    let profile = LayoutScaling::for_dpi(dpi, width, height);
    let mut view = display_scale_from_report(&profile, dpi).map_err(|e| e.to_string())?;
    let implied = (profile.physical_width as f32 / DESIGN_WIDTH)
        .min(profile.physical_height as f32 / DESIGN_HEIGHT);
    let pin_clamped = pinned.map_or(false, |(_, c)| c);

    let (effective_w, effective_h, scale, screen_clamped) =
        if let Some((screen_w, screen_h, logical_margin)) = screen_bounds {
            let target = GuiLayoutTarget::resolve(
                width,
                height,
                dpi,
                pinned.map(|(s, _)| s),
                logical_margin,
            );
            let (fitted_w, fitted_h) = target.fitted_window_size(screen_w, screen_h);
            let effective_scale = target.effective_scale_for_client(fitted_w, fitted_h);
            let fitted_clamped = fitted_w != target.physical_width
                || fitted_h != target.physical_height
                || (effective_scale - target.scale).abs() > 1e-4;
            (fitted_w, fitted_h, effective_scale, fitted_clamped)
        } else if let Some((pin_scale, _)) = pinned {
            let pw = ((width as f64) * (pin_scale as f64))
                .round()
                .clamp(1.0, u32::MAX as f64) as u32;
            let ph = ((height as f64) * (pin_scale as f64))
                .round()
                .clamp(1.0, u32::MAX as f64) as u32;
            (pw, ph, pin_scale, false)
        } else {
            (
                profile.physical_width,
                profile.physical_height,
                profile.scale,
                false,
            )
        };

    let effective_res = ResolutionClass::classify(effective_w, effective_h);
    let nominal = effective_res.nominal_size();
    let effective_metrics = LayoutMetrics::at(scale);
    let effective_type = TypeScale::at(scale);
    view.physical_width = effective_w;
    view.physical_height = effective_h;
    view.resolution_label = effective_res.label();
    view.layout_scale = scale;
    view.metrics = effective_metrics;
    view.type_tiers = effective_type.tiers();
    view.summary = format!(
        "{}x{} {} at {:.0}% -> layout scale {:.2}",
        view.physical_width,
        view.physical_height,
        view.resolution_label,
        view.display_percent,
        scale
    );
    let declared_summary = render_summary_format(SCALE_SUMMARY_FORMAT, &view);
    let mut obj = serde_json::Map::new();
    obj.insert("index".into(), json!(index));
    obj.insert("logical_width".into(), json!(width));
    obj.insert("logical_height".into(), json!(height));
    if let Some((screen_w, screen_h, _)) = screen_bounds {
        obj.insert("screen_width".into(), json!(screen_w));
        obj.insert("screen_height".into(), json!(screen_h));
    }
    obj.insert("dpi".into(), json!(dpi));
    obj.insert("display_percent".into(), json!(view.display_percent));
    obj.insert("physical_width".into(), json!(view.physical_width));
    obj.insert("physical_height".into(), json!(view.physical_height));
    obj.insert("resolution".into(), json!(view.resolution_label));
    obj.insert("nominal_width".into(), json!(nominal.0));
    obj.insert("nominal_height".into(), json!(nominal.1));
    obj.insert("derived_scale".into(), json!(profile.scale));
    obj.insert("layout_scale".into(), json!(scale));
    obj.insert("pinned".into(), json!(pinned.is_some()));
    obj.insert(
        "clamped".into(),
        json!(
            view.clamped || (implied - profile.scale).abs() > 1e-6 || pin_clamped || screen_clamped
        ),
    );
    obj.insert("defaulted".into(), json!(view.defaulted));
    obj.insert("summary".into(), json!(view.summary));
    obj.insert("declared_summary".into(), json!(declared_summary));
    obj.insert("metrics".into(), metrics_json(&effective_metrics));
    obj.insert("type_scale".into(), type_json(&effective_type.tiers()));
    Ok(Value::Object(obj))
}

/// The keyboard focus report the declaration describes: the order, the
/// control that opens with focus, a traversal that reaches every one of them,
/// and the outcome of every key the navigator accepts. A control disabled at
/// construction never opens with focus, and a control disabled while the panel
/// is open releases focus and is skipped by traversal, which is what keeps a
/// disabled control recoverable.
fn focus_report(document: &Value) -> Value {
    let order = focusable_control_ids(document);
    let mut navigator = focus_order(document);
    let opened_with = navigator.focused();
    let mut traversal = Vec::with_capacity(navigator.count());
    for _ in 0..navigator.count() {
        if let NavOutcome::Focused(index) = navigator.press(NavKey::Tab) {
            traversal.push(index);
        }
    }
    // A control disabled at construction stays in the order but never opens
    // with focus: the navigator lands on the first enabled control instead.
    let disabled = 0;
    let constructed = FocusNavigator::new(
        order
            .iter()
            .enumerate()
            .map(|(index, _)| {
                if index == disabled {
                    FocusItem::disabled()
                } else {
                    FocusItem::enabled()
                }
            })
            .collect(),
    );
    // A control disabled while the panel is open releases focus to the next
    // enabled control, and traversal never lands on it.
    let mut skipping = focus_order(document);
    skipping.set_enabled(disabled, false);
    let mut walked = Vec::with_capacity(skipping.count());
    for _ in 0..skipping.count() {
        if let NavOutcome::Focused(index) = skipping.press(NavKey::Tab) {
            walked.push(index);
        }
    }
    // The order is total: every key the navigator accepts has a defined
    // outcome. Each press runs on a fresh navigator from the opening focus.
    let mut key_outcomes = Vec::new();
    for (name, key) in [
        ("tab", NavKey::Tab),
        ("shift_tab", NavKey::ShiftTab),
        ("left", NavKey::Left),
        ("right", NavKey::Right),
        ("up", NavKey::Up),
        ("down", NavKey::Down),
        ("home", NavKey::Home),
        ("end", NavKey::End),
        ("enter", NavKey::Enter),
        ("space", NavKey::Space),
        ("escape", NavKey::Escape),
    ] {
        let mut scratch = focus_order(document);
        key_outcomes.push(json!({
            "key": name,
            "outcome": nav_outcome_json(&scratch.press(key)),
        }));
    }
    json!({
        "order": order,
        "count": navigator.count(),
        "opened_with": opened_with,
        "has_focusable": navigator.has_focusable(),
        "traversal": traversal,
        "traversal_complete": traversal.len() == navigator.count(),
        "disabled_index": disabled,
        "disabled_stays_in_order": constructed.count() == navigator.count(),
        "disabled_opens_with_first_enabled": constructed.focused(),
        "disabled_focus_refused": skipping.focus_index(disabled).is_none(),
        "disabled_skipped": !walked.contains(&disabled),
        "key_outcomes": key_outcomes,
    })
}

/// One key press outcome as the report renders it.
fn nav_outcome_json(outcome: &NavOutcome) -> Value {
    match outcome {
        NavOutcome::Focused(index) => json!({"name": "focused", "index": index}),
        NavOutcome::Activated(index) => json!({"name": "activated", "index": index}),
        NavOutcome::Dismissed => json!({"name": "dismissed"}),
        NavOutcome::Ignored => json!({"name": "ignored"}),
    }
}

/// The fit state as the widget's fit-state readout reports it.
fn fit_state_json(state: &FitState) -> Value {
    match state {
        FitState::Fits => json!({"state": "fits", "overflow_x": 0, "overflow_y": 0}),
        FitState::Overflow { x, y } => {
            json!({"state": "overflow", "overflow_x": x, "overflow_y": y})
        }
    }
}

/// The layout scaling operation: the command surface the CLI, the settings
/// registry and the RPC bridge all drive.
///
/// Every display is a monitor report - the logical size the window occupies
/// on it and the DPI the desktop reports - so one call describes a 1080p
/// workstation, a 1440p desk, a 4K color suite, an 8K wall and a mixed-DPI
/// desktop alike. The persisted scale preference pins the layout scale every
/// metric derives from; `auto`, the default, lets the display report decide.
///
/// The declaration is loaded and checked on every call, so the reported focus
/// order and host contract are the shipped widget's, never a copy of them.
/// This is the headless entry point: with no live monitors it profiles and
/// fits against the explicit request alone.
pub fn operation(input: &Value) -> Result<Value, String> {
    validate_explicit_layout_request(input)?;
    operation_with_monitors(input, &[])
}

/// Execute `layout_scaling` against optional live desktop monitor geometry so
/// `profile` and `fit_window_to_screen` report the exact window size, effective
/// layout scale, and physical metrics the live GUI renders on each monitor.
pub fn operation_with_monitors(input: &Value, monitors: &[LiveMonitor]) -> Result<Value, String> {
    validate_layout_scaling_input(input, true)?;
    let action = match input.get("action").and_then(Value::as_str) {
        None => LAYOUT_ACTIONS[0],
        Some(name) => name,
    };
    let document = load_widget(DISPLAY_SCALE_WIDGET_PATH).map_err(|e| e.to_string())?;
    validate_widget_runtime(
        &document,
        DISPLAY_SCALE_WIDGET_ID,
        &DISPLAY_SCALE_ACTIONS,
        DISPLAY_SCALE_DATA_CONTRACT,
    )
    .map_err(|e| e.to_string())?;
    validate_display_scale_host_contract(&document).map_err(|e| e.to_string())?;

    let pinned = pinned_scale(input)?;
    let focus = focus_report(&document);
    let margin = pixels_in_range(
        input,
        "margin",
        FIT_MARGIN,
        MIN_LAYOUT_MARGIN,
        MAX_LAYOUT_MARGIN,
    )?;

    let result = match action {
        "focus_order" => json!({"focus": focus}),
        "restore_default_scale" => {
            let profile = restore_default_scale();
            let view = capture_display_scale(&profile);
            json!({
                "restored": display_report(
                    0,
                    DESIGN_WIDTH as u32,
                    DESIGN_HEIGHT as u32,
                    DPI_BASELINE,
                    Some((profile.scale, false)),
                    None,
                )?,
                "summary": view.summary,
            })
        }
        "fit_window_to_screen" => {
            let (width, height, dpi, live_screen) =
                if input.get("displays").is_none() && !monitors.is_empty() {
                    let w = pixels_in_range(
                        input,
                        "window_width",
                        DESIGN_WIDTH as u32,
                        MIN_WINDOW_WIDTH,
                        MAX_WINDOW_DIM,
                    )?;
                    let h = pixels_in_range(
                        input,
                        "window_height",
                        DESIGN_HEIGHT as u32,
                        MIN_WINDOW_HEIGHT,
                        MAX_WINDOW_DIM,
                    )?;
                    let m0 = monitors[0];
                    let d = strict_dpi(input, "display_dpi", m0.dpi)?;
                    (w, h, d, Some((m0.physical_width, m0.physical_height)))
                } else {
                    let reports = displays_of(input)?;
                    let (w, h, d) = reports[0];
                    (w, h, d, None)
                };
            let profile = LayoutScaling::for_dpi(dpi, width, height);
            let (effective_scale, effective_w, effective_h) = match pinned {
                Some((scale, _)) => (
                    scale,
                    ((width as f64) * (scale as f64))
                        .round()
                        .clamp(1.0, i32::MAX as f64) as u32,
                    ((height as f64) * (scale as f64))
                        .round()
                        .clamp(1.0, i32::MAX as f64) as u32,
                ),
                None => (
                    profile.scale,
                    profile.physical_width,
                    profile.physical_height,
                ),
            };
            let effective_metrics = LayoutMetrics::at(effective_scale);
            // The persisted margin is authored in logical pixels, so the fit
            // spends physical pixels on it at the effective layout scale.
            let physical_margin_f = (margin as f64 * effective_scale as f64).round();
            if !physical_margin_f.is_finite()
                || physical_margin_f < 0.0
                || physical_margin_f > i32::MAX as f64
            {
                return Err("margin exceeds supported physical pixel range".to_owned());
            }
            let physical_margin = physical_margin_f as u32;
            let (default_sw, default_sh) = live_screen.unwrap_or((effective_w, effective_h));
            let screen = (
                pixels_in_range(
                    input,
                    "screen_width",
                    default_sw,
                    MIN_WINDOW_WIDTH,
                    MAX_WINDOW_DIM,
                )?,
                pixels_in_range(
                    input,
                    "screen_height",
                    default_sh,
                    MIN_WINDOW_HEIGHT,
                    MAX_WINDOW_DIM,
                )?,
            );
            if physical_margin > screen.0 / 4 || physical_margin > screen.1 / 4 {
                return Err(format!(
                    "margin ({physical_margin} physical px at scale {effective_scale:.2}) exceeds one quarter of the {}x{} screen",
                    screen.0, screen.1
                ));
            }
            let fitted = fit_window(
                effective_w,
                effective_h,
                screen.0,
                screen.1,
                physical_margin,
            );
            if fitted.0 < MIN_FITTED_WIDTH || fitted.1 < MIN_FITTED_HEIGHT {
                return Err(format!(
                    "fitted window ({}x{} px) is smaller than the minimum usable surface ({MIN_FITTED_WIDTH}x{MIN_FITTED_HEIGHT} px) inside {}x{}",
                    fitted.0, fitted.1, screen.0, screen.1
                ));
            }
            let two_margin = physical_margin
                .checked_mul(2)
                .ok_or_else(|| "margin exceeds supported pixel range".to_owned())?;
            let avail_w = i32::try_from(screen.0.saturating_sub(two_margin))
                .map_err(|_| "screen_width exceeds coordinate range".to_owned())?;
            let avail_h = i32::try_from(screen.1.saturating_sub(two_margin))
                .map_err(|_| "screen_height exceeds coordinate range".to_owned())?;
            let available = Region {
                x: 0,
                y: 0,
                width: avail_w,
                height: avail_h,
            };
            let ring_x = i32::try_from(physical_margin)
                .map_err(|_| "margin exceeds coordinate range".to_owned())?;
            let ring_w = i32::try_from(fitted.0)
                .map_err(|_| "fitted width exceeds coordinate range".to_owned())?;
            let ring_h = i32::try_from(fitted.1)
                .map_err(|_| "fitted height exceeds coordinate range".to_owned())?;
            let ring = focus_ring(
                Region {
                    x: ring_x,
                    y: ring_x,
                    width: ring_w,
                    height: ring_h,
                },
                &effective_metrics,
            );
            let screen_w_i32 = i32::try_from(screen.0)
                .map_err(|_| "screen_width exceeds coordinate range".to_owned())?;
            let screen_h_i32 = i32::try_from(screen.1)
                .map_err(|_| "screen_height exceeds coordinate range".to_owned())?;
            let screen_region = Region {
                x: 0,
                y: 0,
                width: screen_w_i32,
                height: screen_h_i32,
            };
            let ring_inside = ring.width > 0
                && ring.height > 0
                && ring
                    .x
                    .checked_add(ring.width)
                    .and_then(|v| v.checked_sub(1))
                    .is_some_and(|rx1| {
                        ring.y
                            .checked_add(ring.height)
                            .and_then(|v| v.checked_sub(1))
                            .is_some_and(|ry1| {
                                screen_region.contains(ring.x, ring.y)
                                    && screen_region.contains(rx1, ry1)
                            })
                    });
            json!({
                "fitted": {
                    "logical_width": width,
                    "logical_height": height,
                    "physical_width": effective_w,
                    "physical_height": effective_h,
                    "derived_scale": profile.scale,
                    "layout_scale": effective_scale,
                    "pinned": pinned.is_some(),
                    "screen_width": screen.0,
                    "screen_height": screen.1,
                    "margin": physical_margin,
                    "width": fitted.0,
                    "height": fitted.1,
                    "shrink": container_shrink(
                        effective_w as f32,
                        effective_h as f32,
                        available,
                    ),
                    "container": fit_state_json(&container_fit(
                        effective_w as f32,
                        effective_h as f32,
                        available,
                    )),
                    "focus_ring": {
                        "x": ring.x,
                        "y": ring.y,
                        "width": ring.width,
                        "height": ring.height,
                    },
                    "focus_ring_inside_screen": ring_inside,
                },
            })
        }
        _ => {
            let explicit_screen =
                if input.get("screen_width").is_some() || input.get("screen_height").is_some() {
                    let sw = pixels_in_range(
                        input,
                        "screen_width",
                        DESIGN_WIDTH as u32,
                        MIN_WINDOW_WIDTH,
                        MAX_WINDOW_DIM,
                    )?;
                    let sh = pixels_in_range(
                        input,
                        "screen_height",
                        DESIGN_HEIGHT as u32,
                        MIN_WINDOW_HEIGHT,
                        MAX_WINDOW_DIM,
                    )?;
                    Some((sw, sh, margin))
                } else {
                    None
                };
            let displays = if input.get("displays").is_none() && !monitors.is_empty() {
                let width = pixels_in_range(
                    input,
                    "window_width",
                    DESIGN_WIDTH as u32,
                    MIN_WINDOW_WIDTH,
                    MAX_WINDOW_DIM,
                )?;
                let height = pixels_in_range(
                    input,
                    "window_height",
                    DESIGN_HEIGHT as u32,
                    MIN_WINDOW_HEIGHT,
                    MAX_WINDOW_DIM,
                )?;
                let mut out = Vec::with_capacity(monitors.len());
                for (index, mon) in monitors.iter().copied().enumerate() {
                    let bounds = explicit_screen.unwrap_or((
                        mon.physical_width,
                        mon.physical_height,
                        margin,
                    ));
                    out.push(display_report(
                        index,
                        width,
                        height,
                        mon.dpi,
                        pinned,
                        Some(bounds),
                    )?);
                }
                out
            } else {
                let reports = displays_of(input)?;
                let mut out = Vec::with_capacity(reports.len());
                for (index, (width, height, dpi)) in reports.iter().copied().enumerate() {
                    out.push(display_report(
                        index,
                        width,
                        height,
                        dpi,
                        pinned,
                        explicit_screen,
                    )?);
                }
                out
            };
            json!({
                "displays": displays,
                "scale_preference": {
                    "requested": input
                        .get("scale_preference")
                        .and_then(Value::as_str)
                        .unwrap_or("auto"),
                    "automatic": pinned.is_none(),
                },
            })
        }
    };

    let mut report = serde_json::Map::new();
    report.insert("operation".to_owned(), json!("layout_scaling"));
    report.insert("action".to_owned(), json!(action));
    report.insert("widget".to_owned(), json!(DISPLAY_SCALE_WIDGET_ID));
    report.insert(
        "data_contract".to_owned(),
        json!(DISPLAY_SCALE_DATA_CONTRACT),
    );
    report.insert("focus".to_owned(), focus);
    if let Value::Object(action_result) = result {
        report.extend(action_result);
    }
    Ok(Value::Object(report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout_scaling::{LayoutScaling, NavKey, NavOutcome, Region, MIN_LAYOUT_SCALE};
    use crate::memory_budget::{
        measure, BudgetPolicy, MemoryCapacity, ResidencyLedger, ResourceMode,
    };

    const GIB: u64 = 1 << 30;

    fn test_capacity() -> MemoryCapacity {
        MemoryCapacity::new(32 * GIB, 16 * GIB, 8 * GIB, 4 * GIB, false)
    }

    fn test_ledger() -> ResidencyLedger {
        ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, test_capacity()))
    }

    fn memory_widget() -> Value {
        load_widget(MEMORY_BUDGET_WIDGET_PATH).expect("memory-budget declaration reads")
    }

    fn display_widget() -> Value {
        load_widget(DISPLAY_SCALE_WIDGET_PATH).expect("display-scale declaration reads")
    }

    // ----- declaration contracts -----

    #[test]
    fn memory_budget_declaration_conforms_to_slot_catalog_version_2() {
        let document = memory_widget();
        validate_widget(
            &document,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect("the memory-budget declaration conforms");
        validate_memory_budget_host_contract(&document)
            .expect("the memory-budget host contract pins the R16 default");
        let catalog = &document["host_contract"]["slot_catalog"];
        assert_eq!(catalog["catalog"].as_str(), Some(SLOT_CATALOG_ID));
        assert_eq!(catalog["schema_version"].as_u64(), Some(2));
        assert_eq!(catalog["ownership"].as_str(), Some("widget_owned"));
        assert_eq!(catalog["stable_identity_required"].as_bool(), Some(true));
        let slots = document["slots"].as_array().unwrap();
        assert_eq!(slots.len(), 5);
        for slot in slots {
            let id = slot["id"].as_str().unwrap();
            let entry = WIDGET_SLOT_CATALOG
                .iter()
                .find(|c| c.id == id)
                .unwrap_or_else(|| panic!("catalog knows {id}"));
            assert_eq!(slot["min_count"].as_u64(), Some(entry.min_count));
            assert_eq!(slot["max_count"].as_u64(), Some(entry.max_count));
            assert_eq!(slot["order"].as_u64(), Some(entry.order));
            assert_eq!(slot["type"].as_str(), Some(entry.slot_type));
        }
    }

    #[test]
    fn display_scale_declaration_conforms_to_slot_catalog_version_2() {
        let document = display_widget();
        validate_widget(
            &document,
            DISPLAY_SCALE_WIDGET_ID,
            &DISPLAY_SCALE_ACTIONS,
            DISPLAY_SCALE_DATA_CONTRACT,
        )
        .expect("the display-scale declaration conforms");
        validate_display_scale_host_contract(&document)
            .expect("the display-scale host contract pins the layout constants");
    }

    #[test]
    fn slot_catalog_table_pins_the_rule_cardinalities() {
        let by_id: Vec<&str> = WIDGET_SLOT_CATALOG.iter().map(|s| s.id).collect();
        assert_eq!(
            by_id,
            [
                "content",
                "decoration",
                "status",
                "actions",
                "future_extensions"
            ]
        );
        let find = |id: &str| WIDGET_SLOT_CATALOG.iter().find(|s| s.id == id).unwrap();
        assert_eq!(find("content").max_count, 64);
        assert_eq!(find("decoration").max_count, 32);
        assert_eq!(find("status").max_count, 1);
        assert_eq!(find("actions").max_count, 32);
        assert_eq!(find("future_extensions").max_count, 16);
        for slot in WIDGET_SLOT_CATALOG {
            assert_eq!(slot.min_count, 0);
        }
        assert_eq!(find("content").order, 0);
        assert_eq!(find("decoration").order, 1);
        assert_eq!(find("status").order, 2);
        assert_eq!(find("actions").order, 3);
        assert_eq!(find("future_extensions").order, 4);
        assert_eq!(find("content").slot_type, "widget_content");
        assert_eq!(find("content").allowed_nesting, ["widget"]);
        assert_eq!(find("decoration").slot_type, "widget_decoration");
        assert_eq!(find("decoration").allowed_nesting, ["widget"]);
        assert_eq!(find("status").slot_type, "widget_status");
        assert_eq!(find("status").allowed_nesting, ["widget"]);
        assert_eq!(find("actions").slot_type, "widget_actions");
        assert_eq!(find("actions").allowed_nesting, ["widget"]);
        assert_eq!(
            find("future_extensions").slot_type,
            "future_extension_family"
        );
        assert_eq!(
            find("future_extensions").allowed_nesting,
            ["widget", "resource"]
        );
    }

    #[test]
    fn both_declarations_share_one_slot_catalog() {
        let memory = memory_widget();
        let display = display_widget();
        assert_eq!(memory["slots"], display["slots"]);
        assert_eq!(
            memory["host_contract"]["slot_catalog"],
            display["host_contract"]["slot_catalog"]
        );
    }

    #[test]
    fn content_digest_detects_tampering() {
        let document = memory_widget();
        let stored = document["content_digest"].as_str().unwrap().to_owned();
        assert_eq!(stored, canonical_digest(&document));
        let mut tampered = document.clone();
        tampered["title"] = Value::from("Memory Budgets");
        assert_ne!(canonical_digest(&tampered), stored);
        let error = validate_widget(
            &tampered,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("a tampered title fails the digest check");
        assert!(matches!(error, ContractError::Digest { .. }), "{error}");
        // A tampered slot cardinality is caught too, not just the title.
        let mut slot_tampered = document.clone();
        slot_tampered["slots"][2]["max_count"] = Value::from(2);
        let error = validate_widget(
            &slot_tampered,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("a tampered slot cardinality fails");
        assert!(matches!(error, ContractError::Slot { .. }), "{error}");
    }

    #[test]
    fn slot_cardinality_and_type_violations_are_refused() {
        let document = memory_widget();
        // status may hold at most one instance.
        let mut too_many = document.clone();
        too_many["slots"][2]["max_count"] = Value::from(2);
        let error = validate_widget(
            &too_many,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("status max_count 2 is refused");
        assert!(matches!(error, ContractError::Slot { .. }), "{error}");
        // content may hold at most 64 instances.
        let mut over = document.clone();
        over["slots"][0]["max_count"] = Value::from(65);
        let error = validate_widget(
            &over,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("content max_count 65 is refused");
        assert!(matches!(error, ContractError::Slot { .. }), "{error}");
        // A wrong slot type is refused.
        let mut wrong_type = document.clone();
        wrong_type["slots"][0]["type"] = Value::from("widget_status");
        let error = validate_widget(
            &wrong_type,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("a wrong slot type is refused");
        assert!(matches!(error, ContractError::Slot { .. }), "{error}");
        // A missing catalog slot is refused.
        let mut missing = document.clone();
        missing["slots"].as_array_mut().unwrap().remove(4);
        let error = validate_widget(
            &missing,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("a missing slot is refused");
        assert!(matches!(error, ContractError::Slot { .. }), "{error}");
        // A wrong catalog schema version is refused.
        let mut wrong_version = document.clone();
        wrong_version["host_contract"]["slot_catalog"]["schema_version"] = Value::from(3);
        let error = validate_widget(
            &wrong_version,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("schema version 3 is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
    }

    #[test]
    fn user_text_rules_hold_and_violations_are_caught() {
        scan_user_text(&memory_widget()).expect("memory-budget text passes");
        scan_user_text(&display_widget()).expect("display-scale text passes");
        let mut violated = memory_widget();
        violated["title"] = Value::from("Dazzle Advanced v2");
        let error = scan_user_text(&violated).expect_err("brand, qualifier and version are caught");
        assert!(matches!(error, ContractError::UserText { .. }), "{error}");
        let mut digit = memory_widget();
        digit["description"] = Value::from("Budget 2.0 for every display");
        let error = scan_user_text(&digit).expect_err("a version digit is caught");
        assert!(matches!(error, ContractError::UserText { .. }), "{error}");
        let mut native = memory_widget();
        native["object_tree"]["properties"]["title"] = Value::from("Native Memory");
        let error = scan_user_text(&native).expect_err("native is caught");
        assert!(matches!(error, ContractError::UserText { .. }), "{error}");
    }

    #[test]
    fn declared_actions_bind_to_constants_and_action_nodes() {
        let memory = memory_widget();
        let display = display_widget();
        validate_widget(
            &memory,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect("memory actions agree");
        validate_widget(
            &display,
            DISPLAY_SCALE_WIDGET_ID,
            &DISPLAY_SCALE_ACTIONS,
            DISPLAY_SCALE_DATA_CONTRACT,
        )
        .expect("display actions agree");
        // The top-level actions array is empty in the shipped convention:
        // every action is a button node in the actions slot.
        for document in [&memory, &display] {
            assert_eq!(document["actions"].as_array().unwrap().len(), 0);
        }
        // The action nodes instantiate exactly the names the binding
        // functions implement, each in the actions slot as a button.
        let memory_actions = action_command_nodes(&memory);
        assert_eq!(memory_actions, MEMORY_BUDGET_ACTIONS.to_vec());
        let display_actions = action_command_nodes(&display);
        assert_eq!(display_actions, DISPLAY_SCALE_ACTIONS.to_vec());
        // A declaration whose action nodes drift from the declared actions
        // is refused.
        let mut drifted = memory.clone();
        assert!(rename_action_command(
            &mut drifted["object_tree"],
            "load_module",
            "unload_module"
        ));
        drifted["content_digest"] = Value::from(canonical_digest(&drifted));
        let error = validate_widget(
            &drifted,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("renaming an action command is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
        // Dropping an action node is refused too.
        let mut dropped = memory.clone();
        assert!(remove_action_node(
            &mut dropped["object_tree"],
            "release_module"
        ));
        dropped["content_digest"] = Value::from(canonical_digest(&dropped));
        let error = validate_widget(
            &dropped,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("dropping an action is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
    }

    /// Every command the declaration instantiates, in document order.
    fn action_command_nodes(document: &Value) -> Vec<String> {
        let mut found: Vec<(String, bool, bool)> = Vec::new();
        collect_action_nodes(document.get("object_tree").unwrap(), &mut found);
        found.into_iter().map(|(command, _, _)| command).collect()
    }

    /// Rename one action command in the tree; false when no node carries it.
    fn rename_action_command(node: &mut Value, from: &str, to: &str) -> bool {
        if node["properties"]["command"].as_str() == Some(from) {
            node["properties"]["command"] = Value::from(to);
            return true;
        }
        if let Some(children) = node.get_mut("children").and_then(|c| c.as_array_mut()) {
            for child in children {
                if rename_action_command(child, from, to) {
                    return true;
                }
            }
        }
        false
    }

    /// Remove the one action node whose command is `command`.
    fn remove_action_node(node: &mut Value, command: &str) -> bool {
        if let Some(children) = node.get_mut("children").and_then(|c| c.as_array_mut()) {
            if let Some(index) = children
                .iter()
                .position(|child| child["properties"]["command"].as_str() == Some(command))
            {
                children.remove(index);
                return true;
            }
            for child in children {
                if remove_action_node(child, command) {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn root_node_conforms_to_the_widget_surface_contract() {
        for (document, widget_id) in [
            (memory_widget(), MEMORY_BUDGET_WIDGET_ID),
            (display_widget(), DISPLAY_SCALE_WIDGET_ID),
        ] {
            let root = &document["object_tree"];
            assert_eq!(root["id"].as_str(), Some(widget_id));
            assert_eq!(root["type"].as_str(), Some(ROOT_NODE_TYPE));
            assert_eq!(root["widget_class"].as_str(), Some("widget"));
            assert_eq!(root["slot"].as_str(), Some("root"));
            assert_eq!(root["layout"]["slot"].as_str(), Some("root"));
            assert_eq!(root["layout"]["order"].as_u64(), Some(0));
        }
        // A drifted root type, widget class or slot is refused.
        for (field, wrong) in [
            ("type", "surface_root"),
            ("widget_class", "memory_budget"),
            ("slot", "content"),
        ] {
            let mut drifted = memory_widget();
            drifted["object_tree"][field] = Value::from(wrong);
            drifted["content_digest"] = Value::from(canonical_digest(&drifted));
            let error = validate_widget(
                &drifted,
                MEMORY_BUDGET_WIDGET_ID,
                &MEMORY_BUDGET_ACTIONS,
                MEMORY_BUDGET_DATA_CONTRACT,
            )
            .expect_err(&format!("a drifted root {field} is refused"));
            assert!(matches!(error, ContractError::Field { .. }), "{error}");
        }
    }

    #[test]
    fn node_structure_and_stable_identity_are_enforced() {
        // The document itself carries a stable identity.
        let mut no_document_identity = memory_widget();
        no_document_identity
            .as_object_mut()
            .unwrap()
            .remove("stable_id");
        no_document_identity["content_digest"] =
            Value::from(canonical_digest(&no_document_identity));
        let error = validate_widget(
            &no_document_identity,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("a document without a stable identity is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
        // A malformed identity on the root or on a node is refused.
        for path in ["root", "node"] {
            let mut malformed = memory_widget();
            let target = if path == "root" {
                malformed["object_tree"].as_object_mut().unwrap()
            } else {
                malformed["object_tree"]["children"][0]
                    .as_object_mut()
                    .unwrap()
            };
            target.remove("stable_id");
            target.insert("stable_id".to_owned(), Value::from("not-an-identifier"));
            malformed["content_digest"] = Value::from(canonical_digest(&malformed));
            let error = validate_widget(
                &malformed,
                MEMORY_BUDGET_WIDGET_ID,
                &MEMORY_BUDGET_ACTIONS,
                MEMORY_BUDGET_DATA_CONTRACT,
            )
            .expect_err("a malformed stable identity is refused");
            assert!(matches!(error, ContractError::Field { .. }), "{error}");
        }
        // Sibling orders never repeat under one parent.
        let mut repeated = memory_widget();
        repeated["object_tree"]["children"][0]["layout"]["order"] = Value::from(1);
        repeated["content_digest"] = Value::from(canonical_digest(&repeated));
        let error = validate_widget(
            &repeated,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("repeated sibling orders are refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
        // Every node carries its identity fields.
        let mut no_id = memory_widget();
        no_id["object_tree"]["children"][0]["id"] = Value::from(7);
        no_id["content_digest"] = Value::from(canonical_digest(&no_id));
        let error = validate_widget(
            &no_id,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("a node without an id is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
        let mut no_slot = memory_widget();
        no_slot["object_tree"]["children"][0]
            .as_object_mut()
            .unwrap()
            .remove("slot");
        no_slot["content_digest"] = Value::from(canonical_digest(&no_slot));
        let error = validate_widget(
            &no_slot,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("a node without a slot is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
    }

    #[test]
    fn commands_live_only_on_action_nodes() {
        // A command on a node outside the actions slot is refused: the found
        // set no longer matches the declared actions.
        let mut extra = memory_widget();
        extra["object_tree"]["children"][0]["properties"]["command"] = Value::from("extra_command");
        extra["content_digest"] = Value::from(canonical_digest(&extra));
        let error = validate_widget(
            &extra,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("a command outside the actions slot is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
        // An action node that is not a button is refused.
        let mut not_a_button = memory_widget();
        let actions_slot = not_a_button["object_tree"]["children"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|node| node["slot"].as_str() == Some("actions"))
            .unwrap();
        actions_slot["type"] = Value::from("component.v3.layout.group");
        not_a_button["content_digest"] = Value::from(canonical_digest(&not_a_button));
        let error = validate_widget(
            &not_a_button,
            MEMORY_BUDGET_WIDGET_ID,
            &MEMORY_BUDGET_ACTIONS,
            MEMORY_BUDGET_DATA_CONTRACT,
        )
        .expect_err("a non-button action node is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
    }

    #[test]
    fn host_slot_catalog_drift_is_refused() {
        for (field, wrong) in [
            ("ownership", Value::from("catalog_owned")),
            ("stable_identity_required", Value::from(false)),
            ("catalog", Value::from("slot_catalog.viewport_widget")),
        ] {
            let mut drifted = memory_widget();
            drifted["host_contract"]["slot_catalog"][field] = wrong;
            let error = validate_widget(
                &drifted,
                MEMORY_BUDGET_WIDGET_ID,
                &MEMORY_BUDGET_ACTIONS,
                MEMORY_BUDGET_DATA_CONTRACT,
            )
            .expect_err(&format!("a drifted {field} is refused"));
            assert!(matches!(error, ContractError::Field { .. }), "{error}");
        }
    }

    #[test]
    fn data_contracts_bind_to_constants() {
        let memory = memory_widget();
        let display = display_widget();
        assert!(memory["data_contracts"]
            .as_array()
            .unwrap()
            .contains(&Value::from(MEMORY_BUDGET_DATA_CONTRACT)));
        assert!(display["data_contracts"]
            .as_array()
            .unwrap()
            .contains(&Value::from(DISPLAY_SCALE_DATA_CONTRACT)));
        // The bound nodes carry the same contract identity.
        let memory_contract = find_node_by_control(&memory, "bounded_collection").map(|node| {
            node["properties"]["data_contract"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        });
        assert_eq!(
            memory_contract.as_deref(),
            Some(MEMORY_BUDGET_DATA_CONTRACT)
        );
    }

    #[test]
    fn target_contract_range_pins_the_display_scale_clamp() {
        for document in [memory_widget(), display_widget()] {
            validate_target_range(&document).expect("the range pins the clamp");
            let dpi = &document["target_contract"]["dpi_percent"];
            assert_eq!(
                dpi["min"].as_i64(),
                Some((MIN_DISPLAY_SCALE * 100.0) as i64)
            );
            assert_eq!(
                dpi["max"].as_i64(),
                Some((MAX_DISPLAY_SCALE * 100.0) as i64)
            );
        }
        let mut wrong = display_widget();
        wrong["target_contract"]["dpi_percent"]["max"] = Value::from(300);
        let error = validate_target_range(&wrong).expect_err("a drifted max is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
    }

    #[test]
    fn memory_budget_host_contract_pins_the_r16_default_share() {
        let document = memory_widget();
        validate_memory_budget_host_contract(&document).expect("R16 default share");
        let budget = &document["host_contract"]["memory_budget"];
        assert_eq!(budget["device_local_default_fraction"].as_f64(), Some(0.5));
        assert_eq!(budget["host_default_fraction"].as_f64(), Some(0.5));
        assert_eq!(budget["unified_backing_counted_once"].as_bool(), Some(true));
        assert_eq!(
            budget["operating_system_display_reserve"].as_str(),
            Some("preserved")
        );
        assert_eq!(budget["spill_eviction"].as_str(), Some("reported"));
        // The Rust default mode is the declared default selection.
        assert_eq!(ResourceMode::default(), ResourceMode::Standard);
        assert_eq!(
            ResourceMode::parse(ResourceMode::default().label()).unwrap(),
            ResourceMode::Standard
        );
        // A selector defaulting to performance is refused.
        let mut drifted = document.clone();
        fn set_default_selected(node: &mut Value, value: &str) -> bool {
            if node
                .get("properties")
                .and_then(|p| p.get("control"))
                .and_then(|v| v.as_str())
                == Some("segmented_selector")
            {
                node["properties"]["default_selected"] = Value::from(value);
                return true;
            }
            if let Some(children) = node.get_mut("children").and_then(|c| c.as_array_mut()) {
                for child in children {
                    if set_default_selected(child, value) {
                        return true;
                    }
                }
            }
            false
        }
        assert!(set_default_selected(
            &mut drifted["object_tree"],
            "performance"
        ));
        let error = validate_memory_budget_host_contract(&drifted)
            .expect_err("a performance default is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
    }

    #[test]
    fn display_scale_host_contract_pins_the_layout_constants() {
        let document = display_widget();
        validate_display_scale_host_contract(&document).expect("layout constants");
        let scaling = &document["host_contract"]["layout_scaling"];
        assert_eq!(scaling["design_basis_dip"][0].as_i64(), Some(1200));
        assert_eq!(scaling["design_basis_dip"][1].as_i64(), Some(750));
        assert_eq!(scaling["dpi_baseline"].as_i64(), Some(96));
        assert_eq!(
            scaling["display_scale_percent_range"][0].as_i64(),
            Some((MIN_DISPLAY_SCALE * 100.0) as i64)
        );
        assert_eq!(
            scaling["display_scale_percent_range"][1].as_i64(),
            Some((MAX_DISPLAY_SCALE * 100.0) as i64)
        );
        assert_eq!(
            scaling["layout_scale_range"][0].as_f64(),
            Some(MIN_LAYOUT_SCALE as f64)
        );
        assert_eq!(
            scaling["layout_scale_range"][1].as_f64(),
            Some(MAX_LAYOUT_SCALE as f64)
        );
        // A drifted design basis is refused.
        let mut drifted = document.clone();
        drifted["host_contract"]["layout_scaling"]["design_basis_dip"] =
            Value::from(vec![1280, 720]);
        let error = validate_display_scale_host_contract(&drifted)
            .expect_err("a drifted design basis is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
    }

    #[test]
    fn focus_order_covers_every_focusable_control() {
        let memory = memory_widget();
        let ids = focusable_control_ids(&memory);
        assert_eq!(ids.len(), 7, "{ids:?}");
        assert!(ids.iter().any(|id| id.ends_with("memory_mode")));
        assert!(ids.iter().any(|id| id.ends_with("standard")));
        assert!(ids.iter().any(|id| id.ends_with("performance")));
        assert!(ids.iter().any(|id| id.ends_with("yolo")));
        assert!(ids.iter().any(|id| id.ends_with("select_memory_mode")));
        assert!(ids.iter().any(|id| id.ends_with("load_module")));
        assert!(ids.iter().any(|id| id.ends_with("release_module")));
        let display = display_widget();
        let display_ids = focusable_control_ids(&display);
        assert_eq!(display_ids.len(), 2, "{display_ids:?}");

        // Traversal is total: every press has a defined outcome, focus wraps,
        // Home and End jump, and a disabled control is never landed on.
        let mut navigator = focus_order(&memory);
        assert_eq!(navigator.count(), 7);
        assert!(navigator.has_focusable());
        assert_eq!(navigator.focused(), Some(0));
        assert!(matches!(
            navigator.press(NavKey::Tab),
            NavOutcome::Focused(1)
        ));
        for _ in 0..5 {
            assert!(matches!(
                navigator.press(NavKey::Tab),
                NavOutcome::Focused(_)
            ));
        }
        // Six presses have landed on the last control; one more wraps to the first.
        assert!(matches!(navigator.focused(), Some(6)));
        assert!(matches!(
            navigator.press(NavKey::Tab),
            NavOutcome::Focused(0)
        ));
        assert!(matches!(
            navigator.press(NavKey::ShiftTab),
            NavOutcome::Focused(6)
        ));
        assert!(matches!(
            navigator.press(NavKey::Home),
            NavOutcome::Focused(0)
        ));
        assert!(matches!(
            navigator.press(NavKey::End),
            NavOutcome::Focused(6)
        ));
        assert!(matches!(
            navigator.press(NavKey::Enter),
            NavOutcome::Activated(6)
        ));
        assert!(matches!(
            navigator.press(NavKey::Escape),
            NavOutcome::Dismissed
        ));
        // Disabling the focused control moves focus to a live control.
        navigator.set_enabled(6, false);
        assert_ne!(navigator.focused(), Some(6));
        assert!(navigator.has_focusable());
        // An all-disabled order defines every outcome.
        let mut none = focus_order(&memory);
        for index in 0..none.count() {
            none.set_enabled(index, false);
        }
        assert!(!none.has_focusable());
        assert!(matches!(none.press(NavKey::Tab), NavOutcome::Ignored));
        assert!(matches!(none.press(NavKey::Home), NavOutcome::Ignored));
    }

    // ----- memory budget bindings -----

    #[test]
    fn standard_mode_is_the_default_and_holds_half() {
        let mut ledger = test_ledger();
        let view = capture_memory_budget(&ledger);
        assert_eq!(view.mode, ResourceMode::Standard);
        assert_eq!(view.mode_label, "Standard");
        assert!(view.measured);
        // R16: the Standard ceiling is half of each measured capacity.
        assert_eq!(view.system_ceiling, 16 * GIB);
        assert_eq!(view.accelerator_ceiling, 4 * GIB);
        assert_eq!(view.combined_ceiling, 20 * GIB);
        // The declaration defaults to the Rust default mode.
        let document = memory_widget();
        let selector = find_node_by_control(&document, "segmented_selector").unwrap();
        assert_eq!(
            selector["properties"]["default_selected"].as_str(),
            Some(
                ResourceMode::default()
                    .label()
                    .to_ascii_lowercase()
                    .as_str()
            )
        );
        // The mode action parses exactly the declared option names.
        assert_eq!(
            ResourceMode::parse("standard"),
            Some(ResourceMode::Standard)
        );
        assert_eq!(
            ResourceMode::parse("Performance"),
            Some(ResourceMode::Performance)
        );
        assert_eq!(
            ResourceMode::parse(" performance "),
            Some(ResourceMode::Performance)
        );
        assert_eq!(ResourceMode::parse("yolo"), Some(ResourceMode::Yolo));
        assert_eq!(ResourceMode::parse(" YOLO "), Some(ResourceMode::Yolo));
        assert_eq!(ResourceMode::parse("turbo"), None);
        let _ = ledger.set_mode(ResourceMode::Standard);
    }

    #[test]
    fn yolo_selection_lifts_all_ceilings_and_standard_restores_half() {
        let mut ledger = test_ledger();
        let view = select_memory_mode(&mut ledger, ResourceMode::Yolo);
        assert_eq!(view.mode, ResourceMode::Yolo);
        assert_eq!(view.mode_label, "YOLO");
        assert_eq!(view.system_ceiling, UNBOUNDED_CEILING);
        assert_eq!(view.accelerator_ceiling, UNBOUNDED_CEILING);
        assert_eq!(view.combined_ceiling, UNBOUNDED_CEILING);
        assert_eq!(view.system_percent, None);
        assert_eq!(view.accelerator_percent, None);
        assert!(view.evicted.is_empty());
        // Oversized module loads cleanly in YOLO without eviction or budget refusal.
        let attempt = load_module(&mut ledger, "max-work", 28 * GIB, 12 * GIB);
        assert!(attempt.ok);
        assert!(attempt.failure.is_none());
        assert_eq!(attempt.view.resident_system, 28 * GIB);
        assert_eq!(attempt.view.resident_accelerator, 12 * GIB);
        // Switching back to Standard immediately enforces the 50% ceiling and evicts.
        let back = select_memory_mode(&mut ledger, ResourceMode::Standard);
        assert_eq!(back.mode, ResourceMode::Standard);
        assert_eq!(back.system_ceiling, 16 * GIB);
        assert_eq!(back.accelerator_ceiling, 4 * GIB);
        assert_eq!(back.evicted, vec!["max-work".to_owned()]);
        assert_eq!(back.resident_total, 0);
    }

    #[test]
    fn performance_selection_raises_the_ceiling() {
        let mut ledger = test_ledger();
        let view = select_memory_mode(&mut ledger, ResourceMode::Performance);
        assert_eq!(view.mode, ResourceMode::Performance);
        assert_eq!(view.mode_label, "Performance");
        // Performance raises the ceiling toward the usable maximum while the
        // reservation stays intact: 32 GiB minus the 2 GiB default reserve.
        assert_eq!(view.system_ceiling, 30 * GIB);
        assert_eq!(view.accelerator_ceiling, 6 * GIB);
        assert!(view.evicted.is_empty());
        // Back to Standard the ceiling halves again.
        let view = select_memory_mode(&mut ledger, ResourceMode::Standard);
        assert_eq!(view.system_ceiling, 16 * GIB);
    }

    #[test]
    fn gauges_track_residency_and_headroom() {
        let mut ledger = test_ledger();
        let attempt = load_module(&mut ledger, "title", 4 * GIB, 2 * GIB);
        assert!(attempt.ok);
        let view = &attempt.view;
        assert_eq!(view.state, BudgetState::Ready);
        assert_eq!(view.resident_system, 4 * GIB);
        assert_eq!(view.resident_accelerator, 2 * GIB);
        assert_eq!(view.resident_total, 6 * GIB);
        // 4 GiB of a 16 GiB ceiling is 25 percent; 2 GiB of 4 GiB is 50.
        assert_eq!(view.system_percent, Some(25.0));
        assert_eq!(view.accelerator_percent, Some(50.0));
        assert_eq!(view.headroom_system, 12 * GIB);
        assert_eq!(view.headroom_accelerator, 2 * GIB);
        assert_eq!(view.modules.len(), 1);
        assert_eq!(view.modules[0].name, "title");
        assert_eq!(view.modules[0].system_percent, Some(25.0));
        assert_eq!(view.modules[0].accelerator_percent, Some(50.0));
    }

    #[test]
    fn unmeasured_capacity_is_honest() {
        let ledger = ResidencyLedger::new(BudgetPolicy::new(
            ResourceMode::Standard,
            MemoryCapacity::unmeasured(),
        ));
        let view = capture_memory_budget(&ledger);
        assert!(!view.measured);
        assert_eq!(view.state, BudgetState::Unmeasured);
        // An unmeasured host carries no invented ceiling and reports no
        // gauge fill rather than fabricating a limit or a false zero.
        assert_eq!(view.system_ceiling, UNBOUNDED_CEILING);
        assert!(!ledger.policy().bounded());
        assert_eq!(view.system_percent, None);
        assert_eq!(view.combined_percent, None);
        // An unmeasured accelerator carries no budget: the gauge reports no
        // fill rather than a false zero.
        assert_eq!(view.accelerator_ceiling, 0);
        assert_eq!(view.accelerator_percent, None);
    }

    #[test]
    fn over_budget_load_reports_binding_ceiling_and_resident() {
        let mut ledger = test_ledger();
        let attempt = load_module(&mut ledger, "small", 4 * GIB, 0);
        assert!(attempt.ok);
        // A module larger than the whole system budget fails.
        let attempt = load_module(&mut ledger, "huge", 20 * GIB, 0);
        assert!(!attempt.ok);
        let failure = attempt
            .failure
            .expect("the failure report names the binding");
        assert_eq!(failure.name, "huge");
        assert_eq!(failure.binding, BudgetBinding::System);
        assert_eq!(failure.binding_label, "System");
        assert_eq!(failure.ceiling, 16 * GIB);
        assert_eq!(failure.resident, 4 * GIB);
        assert_eq!(failure.system_bytes, 20 * GIB);
        // The ledger is undisturbed: the failed load changed nothing.
        let view = capture_memory_budget(&ledger);
        assert_eq!(view.resident_system, 4 * GIB);
        assert_eq!(view.state, BudgetState::Ready);
        assert!(!view.over_budget);
        // An accelerator-only overrun names the accelerator budget.
        let attempt = load_module(&mut ledger, "gpu_heavy", 0, 8 * GIB);
        assert!(!attempt.ok);
        let failure = attempt.failure.unwrap();
        assert_eq!(failure.binding, BudgetBinding::Accelerator);
        assert_eq!(failure.binding_label, "Accelerator");
        assert_eq!(failure.ceiling, 4 * GIB);
    }

    #[test]
    fn unified_pool_is_counted_once() {
        let capacity = MemoryCapacity::new(32 * GIB, 16 * GIB, 0, 0, true);
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, capacity));
        let view = capture_memory_budget(&ledger);
        assert!(view.unified);
        // The combined ceiling is the single system-pool ceiling, counted
        // once, not the sum of two independent ceilings.
        assert_eq!(view.combined_ceiling, view.system_ceiling);
        assert_eq!(view.combined_ceiling, 16 * GIB);
        // A load whose system and accelerator shares together exceed the one
        // pool fails with the unified binding.
        let attempt = load_module(&mut ledger, "split", 12 * GIB, 6 * GIB);
        assert!(!attempt.ok);
        let failure = attempt.failure.unwrap();
        assert_eq!(failure.binding, BudgetBinding::Unified);
        assert_eq!(failure.binding_label, "Unified");
        assert_eq!(failure.ceiling, 16 * GIB);
        // A load within the one pool succeeds and is counted once.
        let attempt = load_module(&mut ledger, "fits", 10 * GIB, 4 * GIB);
        assert!(attempt.ok);
        let view = &attempt.view;
        assert_eq!(view.resident_total, 14 * GIB);
        assert_eq!(view.combined_percent, Some(87.5));
        assert_eq!(view.headroom_system, 2 * GIB);
        assert_eq!(view.headroom_accelerator, 2 * GIB);
    }

    #[test]
    fn mode_drop_evicts_least_recently_used() {
        let mut ledger = test_ledger();
        assert!(load_module(&mut ledger, "oldest", 4 * GIB, 0).ok);
        assert!(load_module(&mut ledger, "middle", 4 * GIB, 0).ok);
        assert!(load_module(&mut ledger, "newest", 4 * GIB, 0).ok);
        // Touching the middle module makes it the most recently used of the
        // three, so the oldest is first out and the touched module survives.
        assert!(ledger.touch("middle"));
        select_memory_mode(&mut ledger, ResourceMode::Performance);
        let view = select_memory_mode(&mut ledger, ResourceMode::Standard);
        // 12 GiB resident against a 16 GiB ceiling fits, so nothing is
        // evicted by the mode drop alone.
        assert!(view.evicted.is_empty());
        // A capacity drop to an 8 GiB system halves the ceiling to 4 GiB and
        // evicts least recently used until the budget holds: the oldest goes
        // first, then the newest, leaving the touched module resident.
        let report = ledger.set_capacity(MemoryCapacity::new(8 * GIB, 4 * GIB, 0, 0, false));
        assert_eq!(
            report.evicted,
            vec!["oldest".to_owned(), "newest".to_owned()]
        );
        assert_eq!(report.resident_system, 4 * GIB);
        let view = capture_memory_budget(&ledger);
        assert_eq!(view.resident_system, 4 * GIB);
        assert!(!view.over_budget);
        assert_eq!(view.modules.len(), 1);
        assert_eq!(view.modules[0].name, "middle");
        assert_eq!(view.state, BudgetState::Ready);
    }

    #[test]
    fn eviction_report_rides_the_operation_view() {
        let mut ledger = test_ledger();
        assert!(load_module(&mut ledger, "a", 8 * GIB, 0).ok);
        assert!(load_module(&mut ledger, "b", 8 * GIB, 0).ok);
        // Switching to a capacity that no longer holds both evicts the
        // least recently used module and the view reports it.
        let report = ledger.set_capacity(MemoryCapacity::new(24 * GIB, 12 * GIB, 0, 0, false));
        assert_eq!(report.evicted, vec!["a".to_owned()]);
        // A load that must evict to fit reports the eviction through the
        // attempt view.
        let mut ledger2 = test_ledger();
        assert!(load_module(&mut ledger2, "keep", 4 * GIB, 0).ok);
        assert!(ledger2.touch("keep"));
        let attempt = load_module(&mut ledger2, "big", 14 * GIB, 0);
        assert!(attempt.ok);
        assert_eq!(attempt.view.evicted, vec!["keep".to_owned()]);
        assert_eq!(attempt.view.state, BudgetState::Evicted);
        assert_eq!(attempt.view.resident_system, 14 * GIB);
    }

    #[test]
    fn release_reclaims_residency() {
        let mut ledger = test_ledger();
        assert!(load_module(&mut ledger, "title", 4 * GIB, 2 * GIB).ok);
        let (released, view) = release_module(&mut ledger, "title");
        assert!(released);
        assert_eq!(view.resident_system, 0);
        assert_eq!(view.resident_total, 0);
        assert_eq!(view.state, BudgetState::Empty);
        assert_eq!(view.system_percent, Some(0.0));
        assert!(view.modules.is_empty());
        // Releasing a module that was not resident reports nothing reclaimed.
        let (released, _) = release_module(&mut ledger, "absent");
        assert!(!released);
    }

    #[test]
    fn empty_state_reports_no_residency() {
        let ledger = test_ledger();
        let view = capture_memory_budget(&ledger);
        assert_eq!(view.state, BudgetState::Empty);
        assert!(view.modules.is_empty());
        assert_eq!(view.resident_total, 0);
        assert_eq!(view.system_percent, Some(0.0));
        assert_eq!(view.headroom_system, 16 * GIB);
        assert_eq!(view.combined_percent, Some(0.0));
    }

    #[test]
    fn enforcement_keeps_the_ledger_within_every_ceiling() {
        // The R16 invariant through the view: after every operation the
        // ledger is within its ceilings, so the over-budget state stays
        // false while the budget is enforced.
        let mut ledger = test_ledger();
        for (name, sys, acc) in [
            ("a", 4 * GIB, 1 * GIB),
            ("b", 4 * GIB, 1 * GIB),
            ("c", 4 * GIB, 1 * GIB),
            ("d", 4 * GIB, 1 * GIB),
        ] {
            let attempt = load_module(&mut ledger, name, sys, acc);
            assert!(attempt.ok, "{name}");
            assert!(!attempt.view.over_budget, "{name}");
        }
        let view = select_memory_mode(&mut ledger, ResourceMode::Performance);
        assert!(!view.over_budget);
        let view = select_memory_mode(&mut ledger, ResourceMode::Standard);
        assert!(!view.over_budget);
        let _ = ledger.set_capacity(MemoryCapacity::new(
            8 * GIB,
            4 * GIB,
            2 * GIB,
            1 * GIB,
            false,
        ));
        let view = capture_memory_budget(&ledger);
        assert!(!view.over_budget);
        assert_eq!(view.state, BudgetState::Ready);
        // The platform measurement feeds the same binding.
        let measured = measure();
        let ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, measured));
        let view = capture_memory_budget(&ledger);
        assert!(view.system_ceiling > 0);
        let _ = ledger.capacity();
    }

    // ----- display scale bindings -----

    #[test]
    fn view_matches_the_scaling_profile_at_every_resolution() {
        for (width, height, label) in [
            (1920u32, 1080u32, "1920x1080"),
            (2560, 1440, "2560x1440"),
            (3840, 2160, "3840x2160"),
            (7680, 4320, "7680x4320"),
        ] {
            let scaling = LayoutScaling::from_client(width, height);
            let view = capture_display_scale(&scaling);
            assert_eq!(view.physical_width, width);
            assert_eq!(view.physical_height, height);
            assert_eq!(view.resolution_label, label);
            assert!((view.layout_scale - scaling.scale).abs() < f32::EPSILON);
            assert_eq!(view.summary, scaling.summary());
            assert_eq!(view.metrics, scaling.metrics());
            assert_eq!(view.type_tiers, scaling.type_scale().tiers());
            assert!((view.display_percent - 100.0).abs() < f32::EPSILON);
            // The declared summary format renders the view's own summary.
            let rendered = render_summary_format(SCALE_SUMMARY_FORMAT, &view);
            assert_eq!(rendered, view.summary, "{width}x{height}");
        }
        // The declaration carries the same summary format.
        let document = display_widget();
        let status = document["object_tree"]["children"][1].clone();
        let format = status["properties"]["summary_format"].as_str().unwrap();
        assert_eq!(format, SCALE_SUMMARY_FORMAT);
    }

    #[test]
    fn same_logical_window_reads_the_same_scale_on_every_monitor() {
        for display in [0.75f32, 1.0, 1.25, 1.5, 2.0, 3.0] {
            let scaling = LayoutScaling::for_window(1200, 750, DisplayScale(display));
            let view = capture_display_scale(&scaling);
            assert!(
                (view.layout_scale - display).abs() < 1e-4,
                "at {display}: {}",
                view.layout_scale
            );
            assert!(
                (view.display_percent - display * 100.0).abs() < 1e-3,
                "at {display}: {}",
                view.display_percent
            );
        }
        // A reported DPI derives the same profile.
        let scaling = LayoutScaling::for_dpi(144.0, 1200, 750);
        let view = display_scale_from_report(&scaling, 144.0).unwrap();
        assert!((view.layout_scale - 1.5).abs() < 1e-4);
        assert!((view.display_percent - 150.0).abs() < 1e-3);
        assert!(!view.defaulted);
        assert!(!view.clamped);
    }

    #[test]
    fn metrics_and_type_floors_hold_at_the_minimum_scale() {
        let scaling = LayoutScaling::from_client(300, 200);
        let view = capture_display_scale(&scaling);
        assert!((view.layout_scale - MIN_LAYOUT_SCALE).abs() < 1e-6);
        // Every metric holds its readability floor at the smallest scale.
        assert!(view.metrics.margin >= 12);
        assert!(view.metrics.gutter >= 8);
        assert!(view.metrics.padding >= 4);
        assert!(view.metrics.row_height >= 24);
        assert!(view.metrics.control_height >= 18);
        assert!(view.metrics.control_height_large >= 24);
        assert!(view.metrics.control_min_width >= 56);
        assert!(view.metrics.icon >= 12);
        assert!(view.metrics.focus_ring >= 2);
        assert!(view.metrics.min_target >= 16);
        // The type ladder keeps its floors and its strict order.
        let tiers = view.type_tiers;
        assert!(
            tiers[0] >= 18 && tiers[1] >= 14 && tiers[2] >= 11 && tiers[3] >= 10 && tiers[4] >= 9
        );
        assert!(
            tiers[0] > tiers[1]
                && tiers[1] > tiers[2]
                && tiers[2] > tiers[3]
                && tiers[3] > tiers[4]
        );
    }

    #[test]
    fn type_ladder_stays_strictly_ordered_at_every_scale() {
        for scale in [0.5f32, 0.75, 1.0, 1.5, 2.0, 2.88, 4.0, 5.76, 8.0] {
            let tiers = crate::layout_scaling::TypeScale::at(scale).tiers();
            assert!(
                tiers[0] > tiers[1]
                    && tiers[1] > tiers[2]
                    && tiers[2] > tiers[3]
                    && tiers[3] > tiers[4],
                "at {scale}: {tiers:?}"
            );
        }
    }

    #[test]
    fn unusable_report_defaults_to_one_hundred_percent() {
        for reported in [0.0f32, -96.0, f32::NAN, f32::INFINITY] {
            let scaling = LayoutScaling::for_dpi(reported, 1200, 750);
            let view = display_scale_from_report(&scaling, reported).unwrap();
            assert!(view.defaulted, "{reported}");
            assert!(!view.clamped);
            assert!((view.display_percent - 100.0).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn out_of_range_report_clamps_and_boundaries_do_not() {
        // Below the floor: 24 DPI is a quarter of the baseline, under the
        // 50 percent clamp.
        let scaling = LayoutScaling::for_dpi(24.0, 1200, 750);
        let view = display_scale_from_report(&scaling, 24.0).unwrap();
        assert!(view.clamped);
        assert!(!view.defaulted);
        assert!((view.display_percent - 50.0).abs() < f32::EPSILON);
        // Above the ceiling: 960 DPI is ten times the baseline, over the
        // 400 percent clamp.
        let scaling = LayoutScaling::for_dpi(960.0, 1200, 750);
        let view = display_scale_from_report(&scaling, 960.0).unwrap();
        assert!(view.clamped);
        assert!((view.display_percent - 400.0).abs() < f32::EPSILON);
        // The boundaries themselves are not clamped.
        let scaling = LayoutScaling::for_dpi(48.0, 1200, 750);
        let view = display_scale_from_report(&scaling, 48.0).unwrap();
        assert!(!view.clamped);
        let scaling = LayoutScaling::for_dpi(384.0, 1200, 750);
        let view = display_scale_from_report(&scaling, 384.0).unwrap();
        assert!(!view.clamped);
        // A profile that disagrees with its report is refused.
        let scaling = LayoutScaling::for_window(1200, 750, DisplayScale(2.0));
        let error = display_scale_from_report(&scaling, 144.0)
            .expect_err("a 150 percent report against a 200 percent profile is refused");
        assert!(matches!(error, ContractError::Field { .. }), "{error}");
    }

    #[test]
    fn overflow_reports_per_axis_pixels_and_shrink_is_bounded() {
        let region = Region {
            x: 0,
            y: 0,
            width: 1000,
            height: 600,
        };
        assert_eq!(container_fit(800.0, 400.0, region), FitState::Fits);
        assert_eq!(
            container_fit(1200.0, 750.0, region),
            FitState::Overflow { x: 200.0, y: 150.0 }
        );
        // The shrink factor is the more binding of the two axes.
        assert_eq!(container_shrink(1200.0, 750.0, region), 600.0 / 750.0);
        assert!(container_shrink(1200.0, 750.0, region) < 1.0);
        // Content that fits reports a bounded shrink of one.
        assert_eq!(container_shrink(800.0, 400.0, region), 1.0);
        // No usable extent shrinks to zero rather than dividing by zero.
        let empty = Region {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
        assert_eq!(container_shrink(800.0, 400.0, empty), 0.0);
        assert_eq!(
            container_fit(800.0, 400.0, empty),
            FitState::Overflow { x: 800.0, y: 400.0 }
        );
    }

    #[test]
    fn focus_ring_scales_with_the_profile() {
        let small = capture_display_scale(&LayoutScaling::from_client(1200, 750));
        let large = capture_display_scale(&LayoutScaling::from_client(7680, 4320));
        assert!(large.metrics.focus_ring >= small.metrics.focus_ring);
        let region = Region {
            x: 10,
            y: 10,
            width: 100,
            height: 40,
        };
        let small_ring = crate::layout_scaling::focus_ring(region, &small.metrics);
        let large_ring = crate::layout_scaling::focus_ring(region, &large.metrics);
        assert!(large_ring.width >= small_ring.width);
        assert!(large_ring.height >= small_ring.height);
        assert_eq!(
            small_ring,
            Region {
                x: 10 - small.metrics.focus_ring,
                y: 10 - small.metrics.focus_ring,
                width: 100 + 2 * small.metrics.focus_ring,
                height: 40 + 2 * small.metrics.focus_ring
            }
        );
    }

    #[test]
    fn restore_default_scale_action() {
        let scaling = restore_default_scale();
        let view = capture_display_scale(&scaling);
        assert_eq!(view.physical_width, 1200);
        assert_eq!(view.physical_height, 750);
        assert!((view.layout_scale - 1.0).abs() < f32::EPSILON);
        assert!((view.display_percent - 100.0).abs() < f32::EPSILON);
        assert_eq!(view.resolution_label, "1920x1080");
        assert!(view.summary.contains("1200x750"));
    }

    #[test]
    fn fit_to_screen_action() {
        let large = LayoutScaling::from_client(7680, 4320);
        // An 8K window on a 4K screen shrinks proportionally with a margin.
        let (w, h) = fit_window(large.physical_width, large.physical_height, 3840, 2160, 40);
        assert!(w <= 3840 - 80);
        assert!(h <= 2160 - 80);
        let aspect = (w as f64) / (h as f64);
        assert!((aspect - (7680.0 / 4320.0)).abs() < 0.02, "{w}x{h}");
        // A window that already fits passes through unchanged.
        let small = LayoutScaling::from_client(1200, 750);
        let (w, h) = fit_window(small.physical_width, small.physical_height, 3840, 2160, 40);
        assert_eq!((w, h), (1200, 750));
    }

    #[test]
    fn shipped_scaling_widgets_embed_exact_disk_sources_and_validate() {
        validate_shipped_scaling_declarations().expect("embedded widgets validate");
        for (rel, embedded) in [
            (MEMORY_BUDGET_WIDGET_PATH, MEMORY_BUDGET_WIDGET_SOURCE),
            (DISPLAY_SCALE_WIDGET_PATH, DISPLAY_SCALE_WIDGET_SOURCE),
        ] {
            let disk = std::fs::read_to_string(widget_document_path(rel))
                .expect("on-disk .dzv3 present in repository");
            assert_eq!(embedded, disk, "{rel} embedded source drifted from disk");
        }
    }

    #[test]
    fn pinned_scale_updates_full_effective_metrics_summary_and_fit() {
        let profile = operation(&json!({
            "action": "profile",
            "display_dpi": 96.0,
            "window_width": 1200,
            "window_height": 750,
            "scale_preference": "2"
        }))
        .expect("pinned profile succeeds");
        let d = &profile["displays"][0];
        assert_eq!(d["pinned"], true);
        assert_eq!(d["derived_scale"], 1.0);
        assert_eq!(d["layout_scale"], 2.0);
        assert_eq!(d["metrics"]["control_height"], 56);
        assert_eq!(d["metrics"]["focus_ring"], 4);
        assert_eq!(d["type_scale"]["body"], 28);
        assert_eq!(d["type_scale"]["page_title"], 48);
        assert!(d["summary"].as_str().unwrap().contains("2.00"), "{d}");
        assert!(
            d["declared_summary"].as_str().unwrap().contains("2.00"),
            "{d}"
        );

        let fit = operation(&json!({
            "action": "fit_window_to_screen",
            "display_dpi": 96.0,
            "window_width": 1200,
            "window_height": 750,
            "screen_width": 1920,
            "screen_height": 1080,
            "margin": 24,
            "scale_preference": "2"
        }))
        .expect("pinned fit succeeds");
        let fitted = &fit["fitted"];
        assert_eq!(fitted["pinned"], true);
        assert_eq!(fitted["layout_scale"], 2.0);
        assert_eq!(fitted["derived_scale"], 1.0);
        assert_eq!(fitted["physical_width"], 2400);
        assert_eq!(fitted["physical_height"], 1500);
        assert_eq!(fitted["margin"], 48);
        assert!(fitted["width"].as_u64().unwrap() <= 1920 - 96);
        assert!(fitted["height"].as_u64().unwrap() <= 1080 - 96);
    }

    #[test]
    fn strict_validation_rejects_unknown_null_blank_wrong_type_and_out_of_range() {
        let bad_cases = [
            json!({"bogus_field": 1}),
            json!({"action": null}),
            json!({"action": ""}),
            json!({"action": "   "}),
            json!({"action": "bogus"}),
            json!({"display_dpi": null}),
            json!({"display_dpi": "144"}),
            json!({"display_dpi": 0}),
            json!({"display_dpi": -96}),
            json!({"display_dpi": 24}),
            json!({"display_dpi": 47.9}),
            json!({"display_dpi": 384.1}),
            json!({"display_dpi": 600}),
            json!({"scale_preference": null}),
            json!({"scale_preference": ""}),
            json!({"scale_preference": "   "}),
            json!({"scale_preference": true}),
            json!({"scale_preference": "0"}),
            json!({"scale_preference": "-1"}),
            json!({"scale_preference": "0.25"}),
            json!({"scale_preference": "9"}),
            json!({"scale_preference": "fast"}),
            json!({"window_width": null}),
            json!({"window_width": 0}),
            json!({"window_width": "1200"}),
            json!({"window_height": 0}),
            json!({"screen_width": 0}),
            json!({"screen_height": null}),
            json!({"margin": "24"}),
            json!({"displays": null}),
            json!({"displays": []}),
            json!({"displays": "1920x1080"}),
            json!({"displays": [{"width": 1920, "height": 1080}]}),
            json!({"displays": [{"width": 1920, "height": 1080, "dpi": 96, "extra": 1}]}),
            json!({"displays": [{"width": 1920, "height": 1080, "dpi": 24}]}),
            json!({"displays": [{"width": 1920, "height": 1080, "dpi": 600}]}),
            json!({"window_width": 639}),
            json!({"window_width": 16385}),
            json!({"window_width": 4294967295u64}),
            json!({"window_height": 479}),
            json!({"window_height": 16385}),
            json!({"screen_width": 1}),
            json!({"screen_height": 1}),
            json!({"margin": 0}),
            json!({"margin": 513}),
            json!({"margin": 4294967295u64}),
            json!({"displays": [{"width": 320, "height": 600, "dpi": 96}]}),
            json!({"displays": [{"width": 1920, "height": 200, "dpi": 96}]}),
            json!({"displays": [{"width": 1920, "height": 1080, "dpi": 96}], "display_dpi": 144}),
            json!({"displays": [{"width": 1920, "height": 1080, "dpi": 96}], "window_width": 1200}),
            json!({"displays": [{"width": 1920, "height": 1080, "dpi": 96}], "window_height": 750}),
            json!({"action": "fit_window_to_screen", "screen_width": 1200, "screen_height": 750, "margin": 350}),
            json!({"action": "fit_window_to_screen", "window_width": 16384, "window_height": 480, "screen_width": 640, "screen_height": 480, "margin": 24}),
        ];
        for case in &bad_cases {
            assert!(
                operation(case).is_err(),
                "expected strict rejection for {case}"
            );
        }
    }

    #[test]
    fn pinned_and_live_monitor_profile_matches_fit_and_gui_without_rounding_drift() {
        // P2-4: Pinned scale updates physical_width, physical_height, resolution,
        // summary, and declared_summary identically to fit_window_to_screen and GuiLayoutTarget.
        let prof = operation(&json!({
            "action": "profile",
            "display_dpi": 144.0,
            "window_width": 1600,
            "window_height": 750,
            "scale_preference": "2.5"
        }))
        .expect("pinned 2.5x profile");
        let fit = operation(&json!({
            "action": "fit_window_to_screen",
            "display_dpi": 144.0,
            "window_width": 1600,
            "window_height": 750,
            "scale_preference": "2.5"
        }))
        .expect("pinned 2.5x fit");
        let gui = GuiLayoutTarget::resolve(1600, 750, 144.0, Some(2.5), 24);
        let entry = &prof["displays"][0];
        let fitted = &fit["fitted"];
        assert_eq!(entry["physical_width"], 4000);
        assert_eq!(entry["physical_height"], 1875);
        assert_eq!(fitted["physical_width"], 4000);
        assert_eq!(fitted["physical_height"], 1875);
        assert_eq!((gui.physical_width, gui.physical_height), (4000, 1875));
        assert_eq!(entry["resolution"], "3840x2160");
        assert_eq!(
            entry["summary"],
            "4000x1875 3840x2160 at 150% -> layout scale 2.50"
        );
        assert_eq!(entry["summary"], entry["declared_summary"]);

        // P2-5 & P3-7: Live 2560x1440 monitor reports exact monitor bounds (2560x1440, never 2561x1440)
        // and the exact physical window, effective scale, and metrics the live GUI draws.
        for (dpi, pin_str, pin_opt, want_w, want_h, want_scale) in [
            (96.0f32, "auto", None, 1200u32, 750u32, 1.0f32),
            (144.0, "auto", None, 1800, 1125, 1.5),
            (192.0, "auto", None, 2150, 1344, 2150.0 / 1200.0),
            (144.0, "2", Some(2.0f32), 2150, 1344, 2150.0 / 1200.0),
        ] {
            let monitors = [LiveMonitor {
                physical_width: 2560,
                physical_height: 1440,
                dpi,
            }];
            let live_prof = operation_with_monitors(
                &json!({"action": "profile", "scale_preference": pin_str}),
                &monitors,
            )
            .expect("live monitor profile");
            let d = &live_prof["displays"][0];
            assert_eq!(d["screen_width"], 2560);
            assert_eq!(d["screen_height"], 1440);
            assert_eq!(d["physical_width"], want_w);
            assert_eq!(d["physical_height"], want_h);
            let reported_scale = d["layout_scale"].as_f64().unwrap() as f32;
            assert!(
                (reported_scale - want_scale).abs() < 1e-3,
                "dpi={dpi} pin={pin_str}: got {reported_scale}, expected {want_scale}"
            );
            let gui_target = GuiLayoutTarget::resolve(1200, 750, dpi, pin_opt, 24);
            let (gw, gh) = gui_target.fitted_window_size(2560, 1440);
            let gscale = gui_target.effective_scale_for_client(gw, gh);
            assert_eq!((gw, gh), (want_w, want_h));
            assert!((reported_scale - gscale).abs() < 1e-5);
            let want_metrics = LayoutMetrics::at(gscale);
            assert_eq!(d["metrics"]["margin"], want_metrics.margin);
            assert_eq!(d["metrics"]["row_height"], want_metrics.row_height);
        }
    }
}
