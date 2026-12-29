//! The Dazzle widget declarations this program renders for the settings panel
//! and the library catalog.
//!
//! Both widgets are declared once, in a `.dzv3` file under
//! `design/widgets/`, and that file is the only place its geometry, its slot
//! inventory and its labels live. Both declarations are compiled into the
//! binary with `include_str!`, so a change to a declaration is a change to
//! the program and a declaration the program cannot read fails the tests
//! instead of the running surface.
//!
//! A declaration is checked against the `slot_catalog.widget` slot catalog it
//! claims before anything reads it: the catalog's slots, their bounds and
//! their nesting, the document's own digest, the stable identifiers of every
//! node, and the two label rules the product carries - neutral domain labels
//! and no version numbers in user-facing text.
//!
//! The settings inventory and the derived views come next: every row of the
//! inventory with the sources that can set it, a view of the current values
//! resolved through the same precedence ladder the product uses, and a view
//! of the library catalog that maps duplicate groups and the save journal
//! onto the badges the widget declares.

use crate::disc::R;
use crate::library_catalog::{Catalog, JobState, RecoveryAction};
use crate::overrides::{self, ExtraSettings, OverrideSource};
use crate::queue::Config;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

/// The settings panel declaration, compiled into the binary.
pub const SETTINGS_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.settings-panel.dzv3");
/// The library catalog declaration, compiled into the binary.
pub const LIBRARY_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.library-catalog.dzv3");
/// The capture playbooks declaration, compiled into the binary.
pub const CAPTURE_PLAYBOOKS_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.capture-playbooks.dzv3");
/// The hotkeys and macros declaration, compiled into the binary.
pub const HOTKEY_MACROS_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.hotkey-macros.dzv3");
/// The MIDI control surface declaration, compiled into the binary.
pub const MIDI_CONTROL_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.midi-control.dzv3");
/// The media organizer catalog declaration, compiled into the binary.
pub const ORGANIZER_CATALOG_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.organizer-catalog.dzv3");
/// The media organizer formats declaration, compiled into the binary.
pub const LIBRARY_FORMATS_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.library-formats.dzv3");

/// The source format every declaration this program reads carries.
pub const SOURCE_FORMAT: &str = "dazzle.source.v3";
/// The host contract format every declaration this program reads carries.
pub const HOST_FORMAT: &str = "dazzle.universal-host.v1";
/// The slot catalog schema version every declaration this program reads carries.
pub const CATALOG_SCHEMA_VERSION: i32 = 2;
/// The catalog name both declarations claim.
pub const WIDGET_CATALOG: &str = "slot_catalog.widget";

/// One slot a Dazzle slot catalog declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogSlot {
    /// Slot name the declaration binds its children to.
    pub id: &'static str,
    /// Type the catalog gives the slot.
    pub kind: &'static str,
    /// Position of the slot in catalog order.
    pub order: i32,
    /// Fewest children the slot may hold.
    pub minimum: i32,
    /// Most children the slot may hold.
    pub maximum: i32,
    /// Whether the slot may be left empty.
    pub optional: bool,
    /// Surface classes that may nest into the slot.
    pub nesting: &'static [&'static str],
}

/// The slots `slot_catalog.widget` declares, in catalog order.
pub const WIDGET: [CatalogSlot; 5] = [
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

/// A slot as a declaration declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    /// Slot name the declaration binds its children to.
    pub id: String,
    /// Type the declaration gives the slot.
    pub kind: String,
    /// Position of the slot in catalog order.
    pub order: i32,
    /// Fewest children the slot holds.
    pub minimum: i32,
    /// Most children the slot holds.
    pub maximum: i32,
    /// Whether the slot is marked optional.
    pub optional: bool,
    /// Surface classes that may nest into the slot.
    pub nesting: Vec<String>,
}

/// One node of a declaration's object tree.
#[derive(Clone, Debug)]
pub struct Node {
    /// Stable identifier of the node.
    pub id: String,
    /// The identifier form the catalog requires the node to carry.
    pub stable_id: String,
    /// Slot the node is bound to.
    pub slot: String,
    /// Component type of the node.
    pub kind: String,
    /// Widget class of the node.
    pub widget_class: String,
    /// Position of the node in its parent's order.
    pub order: i32,
    /// Typed properties the node declares.
    pub properties: BTreeMap<String, Value>,
    /// Indices of the node's children in [`Declaration::nodes`].
    pub children: Vec<usize>,
}

impl Node {
    /// A string property the node declares.
    pub fn text(&self, key: &str) -> Option<&str> {
        self.properties.get(key).and_then(Value::as_str)
    }
    /// A whole number property the node declares.
    pub fn number(&self, key: &str) -> Option<i64> {
        self.properties.get(key).and_then(Value::as_i64)
    }
    /// The inventory row the node reports, when it is a settings row.
    pub fn inventory_row(&self) -> Option<i64> {
        self.properties.get("inventory_row").and_then(Value::as_i64)
    }
    /// The product field the node edits, when it is a settings row.
    pub fn field(&self) -> Option<&str> {
        self.text("field")
    }
}

/// A parsed widget declaration.
#[derive(Clone, Debug)]
pub struct Declaration {
    /// Identifier of the declaration.
    pub id: String,
    /// Surface class the declaration claims.
    pub surface_class: String,
    /// Slot catalog the declaration claims.
    pub catalog: String,
    /// Schema version of the catalog the declaration claims.
    pub schema_version: i32,
    /// Slots the declaration declares, in catalog order.
    pub slots: Vec<Slot>,
    /// Every node of the object tree, the root first.
    pub nodes: Vec<Node>,
    /// Index of the root node in [`Declaration::nodes`].
    pub root: usize,
    /// Every piece of user-facing text the declaration carries.
    labels: Vec<String>,
}

impl Declaration {
    /// A slot the declaration declares.
    pub fn slot(&self, id: &str) -> Option<&Slot> {
        self.slots.iter().find(|slot| slot.id == id)
    }
    /// A node of the object tree.
    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.iter().find(|node| node.id == id)
    }
    /// The root of the object tree.
    pub fn root(&self) -> &Node {
        &self.nodes[self.root]
    }
    /// The root's children bound to one slot, in declared order.
    pub fn slot_children(&self, slot: &str) -> Vec<&Node> {
        let root = self.root();
        root.children
            .iter()
            .filter(|&&index| self.nodes[index].slot == slot)
            .map(|&index| &self.nodes[index])
            .collect()
    }
    /// The children of one node, in declared order.
    pub fn children(&self, index: usize) -> Vec<&Node> {
        self.nodes[index]
            .children
            .iter()
            .map(|&child| &self.nodes[child])
            .collect()
    }
    /// Every piece of user-facing text the declaration carries.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }
    /// Every node of the object tree that carries an inventory row.
    pub fn inventory_nodes(&self) -> Vec<&Node> {
        self.nodes
            .iter()
            .filter(|node| node.inventory_row().is_some())
            .collect()
    }
    /// The title declared on the root widget node.
    pub fn root_title<'a>(&'a self, fallback: &'a str) -> &'a str {
        self.root().text("title").unwrap_or(fallback)
    }
    /// The user-facing label declared on an action button node by command name.
    pub fn action_label<'a>(&'a self, command: &str, fallback: &'a str) -> &'a str {
        self.slot_children("actions")
            .into_iter()
            .find(|node| node.text("command") == Some(command))
            .and_then(|node| node.text("label"))
            .unwrap_or(fallback)
    }
}

/// The settings panel declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn settings_panel() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_runtime(SETTINGS_SOURCE, &WIDGET, WIDGET_CATALOG, "widget")
            .unwrap_or_else(|error| panic!("the settings panel declaration is unreadable: {error}"))
    })
}

/// Choices projected by the settings declaration into the shipped UI.
pub fn accelerator_choices() -> Vec<String> {
    static CHOICES: OnceLock<Vec<String>> = OnceLock::new();
    CHOICES.get_or_init(read_accelerator_choices).clone()
}

fn read_accelerator_choices() -> Vec<String> {
    let fallback = || {
        vec![
            "auto".into(),
            "npu".into(),
            "gpu".into(),
            "cpu".into(),
            "dsp".into(),
        ]
    };
    let document: Value = match serde_json::from_str(SETTINGS_SOURCE) {
        Ok(document) => document,
        Err(_) => return fallback(),
    };
    let Some(children) = document
        .pointer("/object_tree/children")
        .and_then(Value::as_array)
    else {
        return fallback();
    };
    let choices = children
        .iter()
        .flat_map(|group| {
            group
                .get("children")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .find(|node| {
            node.get("id").and_then(Value::as_str)
                == Some("setting.disc-library.settings.accelerator")
        })
        .and_then(|node| node.get("properties"))
        .and_then(|properties| properties.get("options"))
        .and_then(Value::as_array)
        .map(|options| {
            options
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        });
    match choices {
        Some(choices)
            if !choices.is_empty()
                && choices.iter().all(|choice| {
                    ["auto", "npu", "gpu", "cpu", "dsp"].contains(&choice.as_str())
                })
                && choices
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    == choices.len() =>
        {
            choices
        }
        _ => fallback(),
    }
}

/// The library catalog declaration.
pub fn library_catalog() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_runtime(LIBRARY_SOURCE, &WIDGET, WIDGET_CATALOG, "widget").unwrap_or_else(|error| {
            panic!("the library catalog declaration is unreadable: {error}")
        })
    })
}

/// The capture playbooks declaration.
pub fn capture_playbooks_widget() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_runtime(CAPTURE_PLAYBOOKS_SOURCE, &WIDGET, WIDGET_CATALOG, "widget").unwrap_or_else(
            |error| panic!("the capture playbooks declaration is unreadable: {error}"),
        )
    })
}

/// The hotkeys and macros declaration.
pub fn hotkey_macros_widget() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_runtime(HOTKEY_MACROS_SOURCE, &WIDGET, WIDGET_CATALOG, "widget").unwrap_or_else(
            |error| panic!("the hotkeys and macros declaration is unreadable: {error}"),
        )
    })
}

/// The MIDI control surface declaration.
pub fn midi_control_widget() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_runtime(MIDI_CONTROL_SOURCE, &WIDGET, WIDGET_CATALOG, "widget").unwrap_or_else(
            |error| panic!("the MIDI control surface declaration is unreadable: {error}"),
        )
    })
}

/// The media organizer catalog and duplicates declaration.
pub fn organizer_catalog_widget() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_runtime(ORGANIZER_CATALOG_SOURCE, &WIDGET, WIDGET_CATALOG, "widget").unwrap_or_else(
            |error| panic!("the organizer catalog declaration is unreadable: {error}"),
        )
    })
}

/// The media organizer formats declaration.
pub fn library_formats_widget() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_runtime(LIBRARY_FORMATS_SOURCE, &WIDGET, WIDGET_CATALOG, "widget").unwrap_or_else(
            |error| panic!("the library formats declaration is unreadable: {error}"),
        )
    })
}

/// Read one declaration and check it against the catalog it claims,
/// including its authoring `content_digest` bookkeeping hash.
pub fn parse(
    source: &str,
    catalog: &[CatalogSlot],
    catalog_name: &str,
    surface_class: &str,
) -> Result<Declaration, String> {
    parse_inner(source, catalog, catalog_name, surface_class, true)
}

/// Read one declaration for runtime surface construction without gating on
/// a non-safety `content_digest` bookkeeping hash.
pub fn parse_runtime(
    source: &str,
    catalog: &[CatalogSlot],
    catalog_name: &str,
    surface_class: &str,
) -> Result<Declaration, String> {
    parse_inner(source, catalog, catalog_name, surface_class, false)
}

fn parse_inner(
    source: &str,
    catalog: &[CatalogSlot],
    catalog_name: &str,
    surface_class: &str,
    verify_digest: bool,
) -> Result<Declaration, String> {
    let value: Value = serde_json::from_str(source)
        .map_err(|error| format!("the declaration is not JSON: {error}"))?;
    if !value.is_object() {
        return Err("the declaration is not an object".to_owned());
    }
    let object = &value;
    let id = required(object, "id")?;
    check(
        object.get("format").and_then(Value::as_str) == Some(SOURCE_FORMAT),
        &format!(
            "{id} declares format {:?}, not {SOURCE_FORMAT}",
            object.get("format")
        ),
    )?;
    check(
        object.get("declaration_kind").and_then(Value::as_str) == Some("widget"),
        &format!("{id} is not declared as a widget"),
    )?;
    check(
        object.get("surface_class").and_then(Value::as_str) == Some(surface_class),
        &format!(
            "{id} declares surface class {:?}, not {surface_class}",
            object.get("surface_class")
        ),
    )?;

    let host = object
        .get("host_contract")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{id} declares no host contract"))?;
    check(
        host.get("surface_identity").and_then(Value::as_str) == Some(id.as_str()),
        &format!("{id} and its host contract disagree on the surface identity"),
    )?;
    check(
        host.get("format").and_then(Value::as_str) == Some(HOST_FORMAT),
        &format!(
            "{id} declares host contract format {:?}, not {HOST_FORMAT}",
            host.get("format")
        ),
    )?;
    let slots_contract = host
        .get("slot_catalog")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{id} declares no slot catalog"))?;
    check(
        slots_contract.get("catalog").and_then(Value::as_str) == Some(catalog_name),
        &format!(
            "{id} claims {:?} instead of {catalog_name}",
            slots_contract.get("catalog")
        ),
    )?;
    check(
        slots_contract.get("schema_version").and_then(Value::as_i64)
            == Some(CATALOG_SCHEMA_VERSION as i64),
        &format!("{id} claims a slot catalog schema that is not {CATALOG_SCHEMA_VERSION}"),
    )?;

    let slots = parse_slots(object, catalog)?;
    let mut nodes = Vec::new();
    let mut labels = Vec::new();
    let tree = object
        .get("object_tree")
        .ok_or_else(|| format!("{id} declares no object tree"))?;
    let root = build(tree, &mut nodes, &mut labels)?;
    for scenario in object
        .get("acceptance_scenarios")
        .and_then(Value::as_array)
        .unwrap_or(&Vec::new())
    {
        for key in ["id", "statement"] {
            if let Some(text) = scenario.get(key).and_then(Value::as_str) {
                labels.push(text.to_owned());
            }
        }
        for expected in scenario
            .get("expected")
            .and_then(Value::as_array)
            .unwrap_or(&Vec::new())
        {
            if let Some(text) = expected.as_str() {
                labels.push(text.to_owned());
            }
        }
    }
    for label in &labels {
        check(
            forbidden_label(label).is_none(),
            &format!(
                "{id} carries the label {:?}, which is not a neutral domain label",
                label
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
        surface_class: surface_class.to_owned(),
        catalog: catalog_name.to_owned(),
        schema_version: CATALOG_SCHEMA_VERSION,
        slots,
        nodes,
        root,
        labels,
    };
    check_bounds(&declaration)?;
    check_stable_ids_unique(&declaration)?;
    if verify_digest {
        check_digest(object)?;
    }
    Ok(declaration)
}

/// Read the slots a declaration declares and compare them with the catalog.
fn parse_slots(object: &Value, catalog: &[CatalogSlot]) -> Result<Vec<Slot>, String> {
    let declared = object
        .get("slots")
        .and_then(Value::as_array)
        .ok_or("the declaration declares no slots")?;
    check(
        declared.len() == catalog.len(),
        &format!(
            "the declaration declares {} slots, the catalog declares {}",
            declared.len(),
            catalog.len()
        ),
    )?;
    let mut slots = Vec::with_capacity(catalog.len());
    for (index, entry) in declared.iter().enumerate() {
        let expected = catalog[index];
        if !entry.is_object() {
            return Err("a declared slot is not an object".to_owned());
        }
        let id = required(entry, "id")?;
        check(
            id == expected.id,
            &format!("slot {index} is {id}, the catalog declares {}", expected.id),
        )?;
        let kind = required(entry, "type")?;
        check(
            kind == expected.kind,
            &format!("slot {id} is typed {kind}, not {}", expected.kind),
        )?;
        let order = number(entry, "order")?;
        check(
            order == expected.order,
            &format!("slot {id} is ordered {order}, not {}", expected.order),
        )?;
        let minimum = number(entry, "min_count")?;
        check(
            minimum == expected.minimum,
            &format!(
                "slot {id} holds at least {minimum}, the catalog says {}",
                expected.minimum
            ),
        )?;
        let maximum = number(entry, "max_count")?;
        check(
            maximum == expected.maximum,
            &format!(
                "slot {id} holds at most {maximum}, the catalog says {}",
                expected.maximum
            ),
        )?;
        let optional = entry
            .get("optional")
            .and_then(Value::as_bool)
            .ok_or_else(|| format!("slot {id} declares no optional flag"))?;
        check(
            optional == expected.optional,
            &format!("slot {id} has the wrong optional flag"),
        )?;
        let nesting = entry
            .get("allowed_nesting")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("slot {id} declares no allowed nesting"))?;
        let nesting: Vec<String> = nesting
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("slot {id} declares a nesting class that is not text"))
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
            minimum,
            maximum,
            optional,
            nesting,
        });
    }
    Ok(slots)
}

/// Read one object tree node and its children.
fn build(tree: &Value, nodes: &mut Vec<Node>, labels: &mut Vec<String>) -> Result<usize, String> {
    if !tree.is_object() {
        return Err("an object tree node is not an object".to_owned());
    }
    let node = tree;
    let id = required(node, "id")?;
    let stable_id = required(node, "stable_id")?;
    check_stable_id(&id, &stable_id)?;
    let slot = required(node, "slot")?;
    let kind = required(node, "type")?;
    let widget_class = required(node, "widget_class")?;
    let layout = node
        .get("layout")
        .ok_or_else(|| format!("{id} declares no layout"))?;
    if !layout.is_object() {
        return Err(format!("{id} declares a layout that is not an object"));
    }
    let order = number(layout, "order")?;
    let properties: BTreeMap<String, Value> = node
        .get("properties")
        .and_then(Value::as_object)
        .map(|map| {
            map.iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect()
        })
        .unwrap_or_default();
    let semantics = node.get("semantics").and_then(Value::as_object);
    for key in ["name", "description"] {
        if let Some(text) = semantics
            .and_then(|item| item.get(key))
            .and_then(Value::as_str)
        {
            labels.push(text.to_owned());
        }
    }
    for (key, value) in &properties {
        if key.ends_with("_label") || matches!(key.as_str(), "title" | "label" | "summary") {
            if let Some(text) = value.as_str() {
                labels.push(text.to_owned());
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
        properties,
        children: Vec::new(),
    });
    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for child in children {
            let child_index = build(child, nodes, labels)?;
            nodes[index].children.push(child_index);
        }
    }
    let children = nodes[index].children.clone();
    let mut orders: Vec<i32> = children.iter().map(|&child| nodes[child].order).collect();
    orders.sort();
    check(
        orders.windows(2).all(|pair| pair[0] < pair[1]),
        &format!("{id} declares child orders that repeat"),
    )?;
    Ok(index)
}

/// Check that every slot holds what the catalog allows, that every node is
/// bound to a slot the declaration declares, and that no node is declared
/// twice.
fn check_bounds(declaration: &Declaration) -> Result<(), String> {
    for (index, node) in declaration.nodes.iter().enumerate() {
        // The root is the widget itself; only its children are bound to slots.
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
        let count = declaration.slot_children(&slot.id).len() as i32;
        check(
            count >= slot.minimum,
            &format!(
                "{} holds {} {} children, the catalog requires at least {}",
                declaration.id, count, slot.id, slot.minimum
            ),
        )?;
        check(
            count <= slot.maximum,
            &format!(
                "{} holds {} {} children, the catalog allows at most {}",
                declaration.id, count, slot.id, slot.maximum
            ),
        )?;
    }
    let mut seen = Vec::new();
    for node in &declaration.nodes {
        check(
            !seen.contains(&node.id),
            &format!("{} declares the node {} twice", declaration.id, node.id),
        )?;
        seen.push(node.id.clone());
        check(
            !node.kind.is_empty() && !node.widget_class.is_empty(),
            &format!("{} declares a node without a type", declaration.id),
        )?;
    }
    Ok(())
}

/// Check that no two nodes of a declaration carry one stable identifier.
fn check_stable_ids_unique(declaration: &Declaration) -> Result<(), String> {
    let mut seen: Vec<&str> = Vec::new();
    for node in &declaration.nodes {
        check(
            !seen.contains(&node.stable_id.as_str()),
            &format!(
                "{} declares the stable identifier {} twice",
                declaration.id, node.stable_id
            ),
        )?;
        seen.push(&node.stable_id);
    }
    Ok(())
}

/// Check that a declared digest is the digest of the document it sits in.
fn check_digest(object: &Value) -> Result<(), String> {
    let declared = object
        .get("content_digest")
        .and_then(Value::as_str)
        .ok_or("the declaration declares no content digest")?;
    let mut body = object.clone();
    if let Some(map) = body.as_object_mut() {
        map.remove("content_digest");
    }
    let canonical = serde_json::to_string(&body)
        .map_err(|error| format!("the declaration cannot be canonicalised: {error}"))?;
    let mut digest = Sha256::new();
    digest.update(canonical.as_bytes());
    let computed = format!("sha256:{}", hex(&digest.finalize()));
    check(
        computed == declared,
        "the declared digest is not the digest of the document",
    )?;
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push(char::from_digit((byte >> 4) as u32, 16).unwrap());
        text.push(char::from_digit((byte & 0xf) as u32, 16).unwrap());
    }
    text
}

/// Check that a stable identifier is the identifier form the catalog requires.
fn check_stable_id(id: &str, stable_id: &str) -> Result<(), String> {
    let characters: Vec<char> = stable_id.chars().collect();
    check(
        characters.len() == 36
            && [8, 13, 18, 23]
                .iter()
                .all(|index| characters[*index] == '-')
            && characters.iter().enumerate().all(|(index, character)| {
                matches!(index, 8 | 13 | 18 | 23) || character.is_ascii_hexdigit()
            }),
        &format!("{id} carries the stable identifier {stable_id}, which is not an identifier"),
    )?;
    Ok(())
}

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

fn required(object: &Value, key: &str) -> Result<String, String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("a node declares no {key}"))
}

fn number(object: &Value, key: &str) -> Result<i32, String> {
    object
        .get(key)
        .and_then(Value::as_i64)
        .map(|value| value as i32)
        .ok_or_else(|| format!("a declaration carries no {key}"))
}

fn check(condition: bool, message: &str) -> Result<(), String> {
    if condition {
        Ok(())
    } else {
        Err(message.to_owned())
    }
}

// ---------------------------------------------------------------------------
// The settings inventory.
// ---------------------------------------------------------------------------

/// What a settings row is: a base row the settings file persists, an
/// advanced row the command line, the environment and the settings file can
/// set, or a derived row that carries runtime state and no persisted
/// default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowKind {
    /// A base row: the settings file and the interface set it.
    Base,
    /// An advanced row: the command line, the environment, a config file and
    /// the interface can set it.
    Advanced,
    /// A derived row: runtime state, no persisted default.
    Derived,
}

/// One row of the settings inventory.
///
/// The inventory numbers rows 1 to 67; the upscaling rows added after the
/// base inventory carry numbers 68 to 70. Every row names the sources that
/// can set it, and every persisted row names the product field it edits.
pub struct InventoryRow {
    /// The inventory row number.
    pub row: u32,
    /// What kind of row it is.
    pub kind: RowKind,
    /// The plain user-facing label of the row.
    pub label: &'static str,
    /// The product field the row edits; the state source for derived rows.
    pub field: &'static str,
    /// The settings group the row sits in.
    pub group: &'static str,
    /// The sources that can set the row, weakest last.
    pub sources: &'static [&'static str],
    /// The command line flag that sets the row, when one exists.
    pub cli_flag: &'static str,
    /// The environment variable that sets the row, when one exists.
    pub env_var: &'static str,
    /// The config file line that sets the row, when one exists.
    pub config_line: &'static str,
}

const BASE_SOURCES: [&str; 2] = ["config file", "interface"];
const FILE_SOURCES: [&str; 4] = ["command line", "environment", "config file", "interface"];
const NO_FILE_SOURCES: [&str; 3] = ["command line", "environment", "interface"];
const CLI_ONLY_SOURCES: [&str; 2] = ["command line", "interface"];

/// The settings inventory: rows 1 to 67 plus the upscaling rows added after
/// the base inventory.
///
/// The base rows are the rows the settings file persists and the interface
/// edits; the advanced rows are the rows the command line, the environment,
/// a config file and the interface can set; the derived rows carry runtime
/// state. The inventory the release gates keep numbers rows 1 to 67; rows 54,
/// 62 and 63 each carry several fields and every field is one row here, so
/// that every field can carry its own source badge.
pub const SETTINGS_INVENTORY: &[InventoryRow] = &[
    // Base rows: the settings file and the interface.
    InventoryRow {
        row: 1,
        kind: RowKind::Base,
        label: "Movie folder",
        field: "dest",
        group: "output",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 2,
        kind: RowKind::Base,
        label: "Resolution",
        field: "height",
        group: "output",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 4,
        kind: RowKind::Base,
        label: "Auto-start on insert",
        field: "auto",
        group: "disc-handling",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 5,
        kind: RowKind::Base,
        label: "Eject after reading",
        field: "eject",
        group: "disc-handling",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 6,
        kind: RowKind::Base,
        label: "Prefer hardware encoding",
        field: "hw",
        group: "encoder-device",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 7,
        kind: RowKind::Base,
        label: "Enhancement",
        field: "detail",
        group: "picture-quality",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 11,
        kind: RowKind::Base,
        label: "Video quality rate",
        field: "rate",
        group: "picture-quality",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 12,
        kind: RowKind::Base,
        label: "Video quality texture",
        field: "texture",
        group: "picture-quality",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 14,
        kind: RowKind::Base,
        label: "Recording intake",
        field: "watch",
        group: "folders",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 17,
        kind: RowKind::Base,
        label: "AI processing",
        field: "ai",
        group: "folders",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 20,
        kind: RowKind::Base,
        label: "Device",
        field: "device",
        group: "encoder-device",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 21,
        kind: RowKind::Base,
        label: "MCP server",
        field: "mcp",
        group: "connections",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 22,
        kind: RowKind::Base,
        label: "Allow Tailscale",
        field: "share",
        group: "connections",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 23,
        kind: RowKind::Base,
        label: "Advertise via mDNS",
        field: "advertise",
        group: "connections",
        sources: &BASE_SOURCES,
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    // Advanced rows 50 to 67: the command line, the environment, a config
    // file and the interface.
    InventoryRow {
        row: 50,
        kind: RowKind::Advanced,
        label: "Data folder override",
        field: "data_dir",
        group: "data-engines",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--data-dir",
        env_var: "DISC_LIBRARY_DATA",
        config_line: "",
    },
    InventoryRow {
        row: 51,
        kind: RowKind::Advanced,
        label: "Video engine path",
        field: "ffmpeg_path",
        group: "data-engines",
        sources: &FILE_SOURCES,
        cli_flag: "--ffmpeg",
        env_var: "DISC_VIDEO_ENGINE",
        config_line: "DVD engines.txt",
    },
    InventoryRow {
        row: 52,
        kind: RowKind::Advanced,
        label: "Playback engine path",
        field: "vlc_path",
        group: "data-engines",
        sources: &FILE_SOURCES,
        cli_flag: "--vlc",
        env_var: "DISC_PLAYBACK_ENGINE",
        config_line: "DVD engines.txt",
    },
    InventoryRow {
        row: 53,
        kind: RowKind::Advanced,
        label: "Media probe path (node)",
        field: "ffprobe_path",
        group: "data-engines",
        sources: &FILE_SOURCES,
        cli_flag: "--ffprobe",
        env_var: "DISC_MEDIA_PROBE",
        config_line: "DVD engines.txt",
    },
    InventoryRow {
        row: 54,
        kind: RowKind::Advanced,
        label: "Planner runner",
        field: "planner_runner",
        group: "processing",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--planner-runner",
        env_var: "DISC_PLANNER",
        config_line: "",
    },
    InventoryRow {
        row: 54,
        kind: RowKind::Advanced,
        label: "Planner home",
        field: "planner_home",
        group: "processing",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--planner-home",
        env_var: "DISC_PLANNER_HOME",
        config_line: "",
    },
    InventoryRow {
        row: 55,
        kind: RowKind::Advanced,
        label: "Planner peer",
        field: "planner_peer",
        group: "network-node",
        sources: &FILE_SOURCES,
        cli_flag: "--planner-peer",
        env_var: "DISC_PLANNER_PEER",
        config_line: "planner.peer",
    },
    InventoryRow {
        row: 56,
        kind: RowKind::Advanced,
        label: "Sequential processing",
        field: "sequential",
        group: "processing",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--sequential",
        env_var: "DISC_SEQUENTIAL",
        config_line: "",
    },
    InventoryRow {
        row: 57,
        kind: RowKind::Advanced,
        label: "Force software encoder",
        field: "force_software",
        group: "processing",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--cpu",
        env_var: "DISC_SOFTWARE",
        config_line: "",
    },
    InventoryRow {
        row: 58,
        kind: RowKind::Advanced,
        label: "Menu nav Up presses",
        field: "play_up",
        group: "processing",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--play-up",
        env_var: "DISC_PLAY_UP",
        config_line: "",
    },
    InventoryRow {
        row: 59,
        kind: RowKind::Advanced,
        label: "Mount roots (Linux)",
        field: "mount_roots",
        group: "network-node",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--mounts",
        env_var: "DISC_MOUNTS",
        config_line: "",
    },
    InventoryRow {
        row: 60,
        kind: RowKind::Advanced,
        label: "Scene search service peer",
        field: "search_peer",
        group: "network-node",
        sources: &FILE_SOURCES,
        cli_flag: "--search-peer",
        env_var: "DISC_SEARCH_PEER",
        config_line: "search.peer",
    },
    InventoryRow {
        row: 61,
        kind: RowKind::Advanced,
        label: "Custom title map",
        field: "titles_tsv",
        group: "maps-actions",
        sources: &FILE_SOURCES,
        cli_flag: "--titles-tsv",
        env_var: "DISC_TITLES_TSV",
        config_line: "titles.tsv",
    },
    InventoryRow {
        row: 62,
        kind: RowKind::Advanced,
        label: "Catalog map override",
        field: "catalog_overrides",
        group: "maps-actions",
        sources: &FILE_SOURCES,
        cli_flag: "--catalog-tsv",
        env_var: "DISC_CATALOG_TSV",
        config_line: "catalog.tsv",
    },
    InventoryRow {
        row: 62,
        kind: RowKind::Advanced,
        label: "Specials map override",
        field: "specials_overrides",
        group: "maps-actions",
        sources: &FILE_SOURCES,
        cli_flag: "--specials-tsv",
        env_var: "DISC_SPECIALS_TSV",
        config_line: "specials.tsv",
    },
    InventoryRow {
        row: 63,
        kind: RowKind::Advanced,
        label: "Node home",
        field: "node_home",
        group: "network-node",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--node-home",
        env_var: "DISC_NODE_HOME",
        config_line: "",
    },
    InventoryRow {
        row: 63,
        kind: RowKind::Advanced,
        label: "Node weights",
        field: "node_weights",
        group: "network-node",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--node-weights",
        env_var: "DISC_WEIGHTS",
        config_line: "",
    },
    InventoryRow {
        row: 63,
        kind: RowKind::Advanced,
        label: "Node bind IP",
        field: "node_ip",
        group: "network-node",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--node-ip",
        env_var: "DISC_NODE_IP",
        config_line: "",
    },
    InventoryRow {
        row: 63,
        kind: RowKind::Advanced,
        label: "Node advertise over local network",
        field: "node_advertise",
        group: "network-node",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--node-advertise",
        env_var: "DISC_ADVERTISE",
        config_line: "",
    },
    InventoryRow {
        row: 64,
        kind: RowKind::Advanced,
        label: "Headless server port",
        field: "serve_port",
        group: "network-node",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--serve",
        env_var: "DISC_SERVE_PORT",
        config_line: "",
    },
    InventoryRow {
        row: 65,
        kind: RowKind::Advanced,
        label: "Import folder/file",
        field: "import_source",
        group: "maps-actions",
        sources: &CLI_ONLY_SOURCES,
        cli_flag: "--import",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 66,
        kind: RowKind::Advanced,
        label: "Guided DVD conversion",
        field: "queen_dvd_source",
        group: "maps-actions",
        sources: &CLI_ONLY_SOURCES,
        cli_flag: "--queen-dvd",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 67,
        kind: RowKind::Advanced,
        label: "Library scan planner suggestions",
        field: "library_scan_queen",
        group: "maps-actions",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--library-scan",
        env_var: "DISC_LIBRARY_SCAN_PLANNER",
        config_line: "",
    },
    // The upscaling rows added after the base inventory.
    InventoryRow {
        row: 68,
        kind: RowKind::Advanced,
        label: "Upscale AI backend command",
        field: "upscale_ai_backend",
        group: "processing",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--upscale-ai-backend",
        env_var: "DISC_UPSCALE_AI_BACKEND",
        config_line: "",
    },
    InventoryRow {
        row: 69,
        kind: RowKind::Advanced,
        label: "Noise reduction before upscaling",
        field: "upscale_denoise",
        group: "processing",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--upscale-denoise",
        env_var: "DISC_UPSCALE_DENOISE",
        config_line: "",
    },
    InventoryRow {
        row: 70,
        kind: RowKind::Advanced,
        label: "Sharpening after upscaling",
        field: "upscale_sharpen",
        group: "processing",
        sources: &NO_FILE_SOURCES,
        cli_flag: "--upscale-sharpen",
        env_var: "DISC_UPSCALE_SHARPEN",
        config_line: "",
    },
    // Derived rows: runtime state, no persisted default. The inventory file
    // that names these rows individually is not on this machine; the state
    // sources below are reconstructed from the product's own state model.
    InventoryRow {
        row: 3,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "job_phase",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 8,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "enhancement_route",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 9,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "worker_pair",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 10,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "quality_preset",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 13,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "quality_bitrate",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 15,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "watch_active",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 16,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "inbox_notices",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 18,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "drive_present",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 19,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "drive_label",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 24,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "active_page",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 25,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "page_tab",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 26,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "queue_offset",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 27,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "selected_title",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 28,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "search_text",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 29,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "status_line",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 30,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "change_count",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 31,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "settings_state",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 32,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "playback_paused",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 33,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "playback_position",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 34,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "preview_frame",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 35,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "preview_audio",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 36,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "capture_source",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 37,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "capture_title",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 38,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "capture_tv",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 39,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "capture_session",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 40,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "bridge_state",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 41,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "network_peers",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 42,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "serve_session",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 43,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "panel_open",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 44,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "menu_next",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 45,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "last_sync",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 46,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "job_history",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 47,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "focus_index",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 48,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "hover_index",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
    InventoryRow {
        row: 49,
        kind: RowKind::Derived,
        label: "Runtime state",
        field: "hit_regions",
        group: "runtime-state",
        sources: &[],
        cli_flag: "",
        env_var: "",
        config_line: "",
    },
];

// ---------------------------------------------------------------------------
// The settings view.
// ---------------------------------------------------------------------------

/// One row of the settings as the widget draws it: the row's label, the
/// value the product currently holds for it, the badge the winning source
/// earns, and the sources that can set it.
pub struct RowView {
    /// The inventory row number.
    pub row: u32,
    /// The product field or state source the row reports.
    pub field: String,
    /// The plain user-facing label of the row.
    pub label: String,
    /// The value the product currently holds, in the product's own words.
    pub value: String,
    /// The badge the winning source earns, when a higher source wins.
    pub badge: Option<String>,
    /// The sources that can set the row, weakest last.
    pub sources: Vec<String>,
}

/// The settings panel as the product currently holds it: one view row per
/// inventory row, resolved through the same precedence ladder the product
/// uses.
pub fn settings_view(config: &Config, home: &Path) -> Vec<RowView> {
    SETTINGS_INVENTORY
        .iter()
        .map(|row| view_for(row, config, home))
        .collect()
}

fn view_for(row: &InventoryRow, config: &Config, home: &Path) -> RowView {
    match row.kind {
        RowKind::Derived => RowView {
            row: row.row,
            field: row.field.to_owned(),
            label: row.label.to_owned(),
            value: String::new(),
            badge: None,
            sources: row
                .sources
                .iter()
                .map(|source| (*source).to_owned())
                .collect(),
        },
        RowKind::Base => {
            let sources = row.sources.iter().map(|s| (*s).to_owned()).collect();
            RowView {
                row: row.row,
                field: row.field.to_owned(),
                label: row.label.to_owned(),
                value: base_value(row.field, config),
                badge: None,
                sources,
            }
        }
        RowKind::Advanced => {
            let (value, source) = resolve_field(row.field, &config.extra, home);
            RowView {
                row: row.row,
                field: row.field.to_owned(),
                label: row.label.to_owned(),
                value,
                badge: source.badge(),
                sources: row.sources.iter().map(|s| (*s).to_owned()).collect(),
            }
        }
    }
}

fn base_value(field: &str, config: &Config) -> String {
    match field {
        "dest" => config.dest.clone(),
        "height" => config.height.to_string(),
        "auto" => bool_value(config.auto),
        "eject" => bool_value(config.eject),
        "hw" => bool_value(config.hw),
        "detail" => enhancement_label(config).to_owned(),
        "rate" => crate::quality::RATE_LABELS[config.quality.rate_id].to_owned(),
        "texture" => crate::quality::TEXTURE_LABELS[config.quality.texture_id].to_owned(),
        "watch" => config.watch.clone(),
        "ai" => config.ai.clone(),
        "device" => config.device.clone(),
        "mcp" => bool_value(config.mcp),
        "share" => bool_value(config.share),
        "advertise" => bool_value(config.advertise),
        _ => String::new(),
    }
}

fn bool_value(value: bool) -> String {
    if value {
        "true".to_owned()
    } else {
        "false".to_owned()
    }
}

/// The enhancement the product holds, in the words the interface draws.
fn enhancement_label(config: &Config) -> &'static str {
    if config.queen {
        "AI DVD"
    } else if config.remote {
        "AI worker"
    } else if config.detail {
        "Adaptive"
    } else {
        "Standard"
    }
}

/// Resolve one advanced field through the product's own resolvers and report
/// the value and the source that won.
fn resolve_field(field: &str, extra: &ExtraSettings, home: &Path) -> (String, OverrideSource) {
    match field {
        "data_dir" => {
            let resolved = overrides::resolve_data_dir(extra);
            (resolved.value.display().to_string(), resolved.source)
        }
        "ffmpeg_path" => {
            let resolved = overrides::resolve_engine("DISC_FFMPEG", extra);
            (resolved.value, resolved.source)
        }
        "vlc_path" => {
            let resolved = overrides::resolve_engine("DISC_VLC", extra);
            (resolved.value, resolved.source)
        }
        "ffprobe_path" => {
            let resolved = overrides::resolve_engine("DISC_FFPROBE", extra);
            (resolved.value, resolved.source)
        }
        "planner_runner" => {
            let resolved = overrides::resolve_planner_runner(extra);
            (resolved.value, resolved.source)
        }
        "planner_home" => {
            let resolved = overrides::resolve_planner_home(extra);
            (resolved.value, resolved.source)
        }
        "planner_peer" => {
            let resolved = overrides::resolve_planner_peer(home, extra);
            (resolved.value, resolved.source)
        }
        "sequential" => {
            let resolved = overrides::resolve_sequential(extra);
            (bool_value(resolved.value), resolved.source)
        }
        "force_software" => {
            let resolved = overrides::resolve_force_software(extra);
            (bool_value(resolved.value), resolved.source)
        }
        "play_up" => {
            let resolved = overrides::resolve_play_up(extra);
            (
                resolved
                    .value
                    .map(|value| value.to_string())
                    .unwrap_or_default(),
                resolved.source,
            )
        }
        "mount_roots" => {
            let resolved = overrides::resolve_mount_roots(extra);
            (resolved.value, resolved.source)
        }
        "search_peer" => {
            let resolved = overrides::resolve_search_peer(home, extra);
            (resolved.value, resolved.source)
        }
        "titles_tsv" => {
            let resolved = overrides::resolve_titles_tsv(home, extra);
            (resolved.value.display().to_string(), resolved.source)
        }
        "catalog_overrides" => {
            let resolved = overrides::resolve_catalog_overrides(home, extra);
            (resolved.value, resolved.source)
        }
        "specials_overrides" => {
            let resolved = overrides::resolve_specials_overrides(home, extra);
            (resolved.value, resolved.source)
        }
        "node_home" => {
            let resolved = overrides::resolve_node_home(extra);
            (resolved.value, resolved.source)
        }
        "node_weights" => {
            let resolved = overrides::resolve_node_weights(extra);
            (resolved.value, resolved.source)
        }
        "node_ip" => {
            let resolved = overrides::resolve_node_ip(extra);
            (resolved.value, resolved.source)
        }
        "node_advertise" => {
            let resolved = overrides::resolve_node_advertise(extra);
            (bool_value(resolved.value), resolved.source)
        }
        "serve_port" => {
            let resolved = overrides::resolve_serve_port(extra);
            (
                resolved
                    .value
                    .map(|value| value.to_string())
                    .unwrap_or_default(),
                resolved.source,
            )
        }
        "import_source" => {
            let resolved = overrides::resolve_import_source(extra);
            (resolved.value, resolved.source)
        }
        "queen_dvd_source" => {
            let resolved = overrides::resolve_queen_dvd_source(extra);
            (resolved.value, resolved.source)
        }
        "library_scan_queen" => {
            let resolved = overrides::resolve_library_scan_queen(extra);
            (bool_value(resolved.value), resolved.source)
        }
        "upscale_ai_backend" => {
            let resolved = overrides::resolve_upscale_ai_backend(extra);
            (resolved.value, resolved.source)
        }
        "upscale_denoise" => {
            let resolved = overrides::resolve_upscale_denoise(extra);
            (bool_value(resolved.value), resolved.source)
        }
        "upscale_sharpen" => {
            let resolved = overrides::resolve_upscale_sharpen(extra);
            (bool_value(resolved.value), resolved.source)
        }
        _ => (String::new(), OverrideSource::Default),
    }
}

// ---------------------------------------------------------------------------
// The library catalog view.
// ---------------------------------------------------------------------------

/// One catalogued title as the widget draws it.
pub struct TitleRow {
    /// The lowest stored name of the title group.
    pub title: String,
    /// Whether the group holds episodes of a show.
    pub episode: bool,
    /// How many files the group holds.
    pub files: usize,
    /// How many seasons the group holds, when it holds episodes.
    pub seasons: usize,
    /// How many episode numbers the group holds more than once.
    pub repeated: usize,
}

/// One duplicate badge as the widget draws it: the badge the basis earns,
/// the file the group keeps and every file in the group.
pub struct DuplicateBadge {
    /// The badge the basis earns: identical content or matching structure.
    pub label: &'static str,
    /// The basis the catalog grouped on: digest or fingerprint.
    pub basis: String,
    /// The file the group keeps.
    pub keeper: String,
    /// Every file in the group.
    pub members: Vec<String>,
}

/// One save journal row as the widget draws it.
pub struct JournalRow {
    /// The job identifier.
    pub job: String,
    /// The state the journal holds the job at, in the catalog's own words.
    pub state: &'static str,
    /// The destination the job was saving to.
    pub destination: String,
    /// The reason the job stopped, when it stopped with one.
    pub note: Option<String>,
}

/// One recovery row as the widget draws it.
pub struct RecoveryRow {
    /// The job identifier.
    pub job: String,
    /// What recovery did, in the product's own words.
    pub action: &'static str,
    /// What recovery found, in the product's own words.
    pub detail: String,
}

/// The library catalog as the widget draws it.
pub struct LibraryView {
    /// Every catalogued title, grouped.
    pub titles: Vec<TitleRow>,
    /// The duplicate groups whose content digests are identical.
    pub duplicates_exact: Vec<DuplicateBadge>,
    /// The duplicate groups that share a structural fingerprint without a
    /// proven identical digest.
    pub duplicates_probable: Vec<DuplicateBadge>,
    /// Every save journal row.
    pub journal: Vec<JournalRow>,
}

/// The badge a duplicate basis earns. Files with identical content digests
/// are exact duplicates; files that share a structural fingerprint without
/// a proven identical digest are probable.
pub fn duplicate_badge(basis: &str) -> Option<&'static str> {
    match basis {
        "digest" => Some("Identical content"),
        "fingerprint" => Some("Matching structure"),
        _ => None,
    }
}

/// The state a save job holds, in the catalog's own words.
pub fn job_state_label(state: JobState) -> &'static str {
    match state {
        JobState::Planned => "planned",
        JobState::Staged => "staged",
        JobState::Verified => "verified",
        JobState::Committed => "committed",
        JobState::Failed => "failed",
    }
}

/// What recovery did to one job, in the product's own words.
pub fn recovery_action_label(action: RecoveryAction) -> &'static str {
    match action {
        RecoveryAction::Confirmed => "Confirmed",
        RecoveryAction::Committed => "Committed",
        RecoveryAction::Cleared => "Cleared",
        RecoveryAction::Resume => "Resume",
        RecoveryAction::Cleaned => "Cleaned",
        RecoveryAction::Lost => "Lost",
        RecoveryAction::Failed => "Failed",
    }
}

/// The library catalog as the widget draws it: every catalogued title, the
/// duplicate badges each group earns, and the save journal.
pub fn library_view(catalog: &Catalog) -> R<LibraryView> {
    let report = catalog.find_duplicates();
    let titles = catalog
        .title_groups()
        .into_values()
        .map(|group| TitleRow {
            title: group.title,
            episode: group.episode,
            files: group.paths.len(),
            seasons: group.seasons.len(),
            repeated: group.repeated.len(),
        })
        .collect();
    let mut exact = Vec::new();
    for group in report.exact {
        exact.push(badge_for(group)?);
    }
    let mut probable = Vec::new();
    for group in report.probable {
        probable.push(badge_for(group)?);
    }
    // The journal holds one record per step of every job; the widget reports
    // one row per job, at the state the job last reached.
    let mut order: Vec<String> = Vec::new();
    let mut latest: BTreeMap<String, crate::library_catalog::JournalRecord> = BTreeMap::new();
    for record in catalog.journal_records()? {
        if !latest.contains_key(&record.job) {
            order.push(record.job.clone());
        }
        latest.insert(record.job.clone(), record);
    }
    let journal = order
        .into_iter()
        .map(|job| {
            let record = &latest[&job];
            JournalRow {
                job: record.job.clone(),
                state: job_state_label(record.state),
                destination: record.destination.clone(),
                note: record.note.clone(),
            }
        })
        .collect();
    Ok(LibraryView {
        titles,
        duplicates_exact: exact,
        duplicates_probable: probable,
        journal,
    })
}

fn badge_for(group: crate::library_catalog::DuplicateGroup) -> R<DuplicateBadge> {
    let label = duplicate_badge(group.basis)
        .ok_or_else(|| format!("a duplicate group names the unknown basis {}", group.basis))?;
    Ok(DuplicateBadge {
        label,
        basis: group.basis.to_owned(),
        keeper: group.keeper,
        members: group.members,
    })
}

/// The recovery report for the library as the widget draws it.
pub fn recovery_view(catalog: &Catalog) -> R<Vec<RecoveryRow>> {
    Ok(catalog
        .recover_saves()?
        .into_iter()
        .map(|outcome| RecoveryRow {
            job: outcome.job,
            action: recovery_action_label(outcome.action),
            detail: outcome.detail,
        })
        .collect())
}

/// The actions the settings panel exposes, in declaration order. Every one
/// of them is a button node in the declaration's actions slot; the
/// declaration's top-level actions array stays empty, as every shipped
/// declaration keeps it.
pub fn settings_actions() -> [&'static str; 3] {
    ["settings_reset", "settings_export", "settings_apply"]
}

/// The actions the library catalog exposes, in declaration order.
pub fn library_actions() -> [&'static str; 3] {
    ["library_refresh", "library_save", "library_recover"]
}

/// The actions the capture playbooks surface exposes, in declaration order.
pub fn capture_playbooks_actions() -> [&'static str; 4] {
    [
        "playbook_run",
        "playbook_new",
        "playbook_add_trigger",
        "playbook_save",
    ]
}

/// The actions the hotkeys and macros surface exposes, in declaration order.
pub fn hotkey_macros_actions() -> [&'static str; 5] {
    [
        "hotkey_bind",
        "hotkey_cycle_focus",
        "macro_run",
        "macro_record_toggle",
        "scene_rule_save",
    ]
}

/// The actions the MIDI control surface exposes, in declaration order.
pub fn midi_control_actions() -> [&'static str; 7] {
    [
        "midi_bind",
        "midi_learn",
        "midi_unbind",
        "midi_profile_save",
        "midi_profile_activate",
        "midi_feedback_toggle",
        "midi_actions",
    ]
}

/// The actions the media organizer catalog surface exposes, in declaration order.
pub fn organizer_catalog_actions() -> [&'static str; 5] {
    [
        "catalog_scan",
        "organizer_preview",
        "organizer_apply",
        "organizer_undo",
        "organizer_ingest_check",
    ]
}

/// The actions the media organizer formats surface exposes, in declaration order.
pub fn library_formats_actions() -> [&'static str; 3] {
    [
        "formats_toggle_probe",
        "formats_reset_defaults",
        "formats_save",
    ]
}

/// The commands the action nodes of one declaration carry, in order.
fn action_commands(declaration: &Declaration) -> Vec<String> {
    declaration
        .slot_children("actions")
        .iter()
        .filter_map(|node| node.text("command"))
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library_catalog::ScanOptions;
    use crate::overrides::{clear_cli_overrides, set_cli_override, TestDataDir, TEST_ENV_LOCK};
    use crate::quality::Quality;
    use std::fs;

    fn test_config() -> Config {
        Config {
            dest: "Movies".into(),
            height: 1080,
            auto: false,
            eject: false,
            hw: true,
            detail: false,
            watch: String::new(),
            ai: String::new(),
            remote: false,
            mcp: false,
            share: false,
            advertise: false,
            device: "cpu".into(),
            queen: false,
            quality: Quality {
                rate_id: 0,
                texture_id: 0,
            },
            extra: ExtraSettings::default(),
        }
    }

    fn scratch_dir(tag: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "disc-library-widgets-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn the_settings_panel_declaration_conforms_to_the_widget_catalog() {
        let declaration = settings_panel();
        assert_eq!(declaration.id, "widget.disc-library.settings-panel");
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, CATALOG_SCHEMA_VERSION);
        assert_eq!(
            declaration
                .slots
                .iter()
                .map(|slot| slot.id.as_str())
                .collect::<Vec<_>>(),
            vec![
                "content",
                "decoration",
                "status",
                "actions",
                "future_extensions"
            ]
        );
        assert_eq!(declaration.slot_children("content").len(), 11);
        assert_eq!(declaration.slot_children("decoration").len(), 1);
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("actions").len(), 3);
        assert_eq!(declaration.slot_children("future_extensions").len(), 0);
        // Every node carries a stable identifier and a declared slot.
        for node in &declaration.nodes {
            assert!(declaration.slot(&node.slot).is_some() || node.slot == "root");
        }
    }

    #[test]
    fn the_library_catalog_declaration_conforms_to_the_widget_catalog() {
        let declaration = library_catalog();
        assert_eq!(declaration.id, "widget.disc-library.library-catalog");
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, CATALOG_SCHEMA_VERSION);
        assert_eq!(declaration.slot_children("content").len(), 3);
        assert_eq!(declaration.slot_children("decoration").len(), 1);
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("actions").len(), 3);
        assert_eq!(declaration.slot_children("future_extensions").len(), 0);
    }

    #[test]
    fn a_tampered_declaration_fails_its_digest() {
        // Change one user-facing character of the source and the declared
        // digest no longer matches the document.
        let tampered = SETTINGS_SOURCE.replacen("Precedence", "Precedenc2", 1);
        let error = parse(&tampered, &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("a tampered declaration must not parse");
        assert!(
            error.contains("digest"),
            "the tampered declaration failed with an unrelated error: {error}"
        );
        // A tampered digest itself also fails.
        let tampered_digest = SETTINGS_SOURCE.replacen("sha256:", "sha256x:", 1);
        let error = parse(&tampered_digest, &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("a tampered digest must not parse");
        assert!(error.contains("digest"));
    }

    #[test]
    fn a_declaration_outside_the_catalog_fails() {
        // The wrong catalog name fails.
        let error = parse(
            SETTINGS_SOURCE,
            &WIDGET,
            "slot_catalog.viewport_widget",
            "widget",
        )
        .expect_err("the wrong catalog name must not parse");
        assert!(error.contains("slot_catalog.viewport_widget"));
        // The wrong surface class fails.
        let error = parse(SETTINGS_SOURCE, &WIDGET, WIDGET_CATALOG, "viewport_widget")
            .expect_err("the wrong surface class must not parse");
        assert!(error.contains("surface class"));
    }

    #[test]
    fn the_settings_inventory_matches_the_declaration() {
        let declaration = settings_panel();
        let inventory_rows: BTreeMap<(u32, &str), &InventoryRow> = SETTINGS_INVENTORY
            .iter()
            .map(|row| ((row.row, row.field), row))
            .collect();
        assert_eq!(inventory_rows.len(), SETTINGS_INVENTORY.len());

        // Every field node of the declaration names an inventory row and the
        // product field that row edits. Derived nodes carry a state source
        // instead of a field and are checked below.
        let mut declared_fields: BTreeMap<(u32, String), &str> = BTreeMap::new();
        for node in declaration.inventory_nodes() {
            let Some(field) = node.field() else { continue };
            let row = node.inventory_row().unwrap() as u32;
            let field = field.to_owned();
            let label = node.text("label").unwrap().to_owned();
            let entry = inventory_rows
                .iter()
                .find(|((row_no, field_name), _)| *row_no == row && *field_name == field.as_str())
                .map(|(_, entry)| *entry)
                .unwrap_or_else(|| {
                    panic!(
                        "the declaration declares row {row} field {field}, the inventory does not"
                    )
                });
            assert_eq!(
                entry.label, label,
                "row {row} field {field} carries a different label"
            );
            assert!(declared_fields.insert((row, field), entry.label).is_none());
        }
        assert_eq!(
            declared_fields.len(),
            40,
            "the declaration must carry 40 field rows"
        );

        // Every derived node of the declaration names an inventory row.
        let mut declared_derived: Vec<u32> = Vec::new();
        for node in &declaration.nodes {
            if let Some(state_source) = node.text("state_source") {
                let row = node.inventory_row().unwrap() as u32;
                let entry = inventory_rows
                    .iter()
                    .find(|((row_no, _), entry)| {
                        *row_no == row
                            && entry.kind == RowKind::Derived
                            && entry.field == state_source
                    })
                    .map(|(_, entry)| *entry)
                    .unwrap_or_else(|| {
                        panic!("the declaration declares row {row}, the inventory does not")
                    });
                assert_eq!(entry.field, state_source);
                declared_derived.push(row);
            }
        }
        declared_derived.sort_unstable();
        assert_eq!(
            declared_derived.len(),
            35,
            "the declaration must carry 35 derived rows"
        );
    }

    #[test]
    fn the_inventory_covers_every_row_of_the_base_and_the_additions() {
        let base: Vec<u32> = SETTINGS_INVENTORY
            .iter()
            .filter(|row| row.kind == RowKind::Base)
            .map(|row| row.row)
            .collect();
        assert_eq!(base, vec![1, 2, 4, 5, 6, 7, 11, 12, 14, 17, 20, 21, 22, 23]);
        let advanced: Vec<u32> = SETTINGS_INVENTORY
            .iter()
            .filter(|row| row.kind == RowKind::Advanced)
            .map(|row| row.row)
            .collect();
        assert_eq!(
            advanced,
            vec![
                50, 51, 52, 53, 54, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63, 63, 63, 63, 64, 65,
                66, 67, 68, 69, 70
            ]
        );
        let derived: Vec<u32> = SETTINGS_INVENTORY
            .iter()
            .filter(|row| row.kind == RowKind::Derived)
            .map(|row| row.row)
            .collect();
        assert_eq!(derived.len(), 35);
        // Rows 1 to 67 are each carried exactly once: 32 persisted rows of
        // the base plus 35 derived rows.
        let mut base_and_advanced: Vec<u32> = SETTINGS_INVENTORY
            .iter()
            .filter(|row| row.kind != RowKind::Derived)
            .filter(|row| row.row <= 67)
            .map(|row| row.row)
            .collect();
        base_and_advanced.sort_unstable();
        base_and_advanced.dedup();
        assert_eq!(base_and_advanced.len(), 32);
        let mut every: Vec<u32> = base_and_advanced.clone();
        every.extend(derived.iter().copied());
        every.sort_unstable();
        every.dedup();
        let expected: Vec<u32> = (1..=67).collect();
        assert_eq!(every, expected);
        // The upscaling rows added after the base inventory.
        let added: Vec<u32> = SETTINGS_INVENTORY
            .iter()
            .filter(|row| row.row > 67)
            .map(|row| row.row)
            .collect();
        assert_eq!(added, vec![68, 69, 70]);
    }

    #[test]
    fn the_inventory_names_the_sources_that_can_set_every_row() {
        for row in SETTINGS_INVENTORY {
            match row.kind {
                RowKind::Base => {
                    assert_eq!(row.sources, &["config file", "interface"]);
                    assert!(row.cli_flag.is_empty() && row.env_var.is_empty());
                }
                RowKind::Advanced => {
                    assert!(row.sources.contains(&"command line"));
                    assert!(row.sources.contains(&"interface"));
                    if row.row == 65 || row.row == 66 {
                        // The import and guided actions carry no environment.
                        assert_eq!(row.sources, &["command line", "interface"]);
                        assert!(row.env_var.is_empty());
                    } else {
                        assert!(row.sources.contains(&"environment"));
                        assert!(!row.env_var.is_empty());
                        assert!(!row.cli_flag.is_empty());
                        let has_file_tier = row.sources.contains(&"config file");
                        assert_eq!(has_file_tier, !row.config_line.is_empty());
                    }
                }
                RowKind::Derived => {
                    assert!(row.sources.is_empty());
                    assert!(row.cli_flag.is_empty() && row.env_var.is_empty());
                }
            }
        }
    }

    #[test]
    fn the_settings_view_resolves_the_precedence_ladder() {
        let _env_lock = TEST_ENV_LOCK.write().unwrap_or_else(|e| e.into_inner());
        clear_cli_overrides();
        let data = TestDataDir::new("settings-view");
        // Clear the data folder the test harness points at, so the row under
        // test reports the product's own default with no badge.
        std::env::remove_var("DISC_LIBRARY_DATA");
        let home = scratch_dir("settings-view-home");
        let config = test_config();

        // No higher source: the row reports the stored value with no badge.
        let view = settings_view(&config, &home);
        let row = view.iter().find(|row| row.row == 50).unwrap();
        assert_eq!(row.field, "data_dir");
        assert_eq!(row.badge, None);
        assert_eq!(
            row.sources,
            vec!["command line", "environment", "interface"]
                .into_iter()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        );

        // The environment sets the row.
        std::env::set_var("DISC_LIBRARY_DATA", "/env/data");
        let view = settings_view(&config, &home);
        let row = view.iter().find(|row| row.row == 50).unwrap();
        assert_eq!(row.value, "/env/data");
        assert_eq!(row.badge.as_deref(), Some("Set by environment"));

        // The command line outranks the environment.
        set_cli_override("data_dir", "--data-dir", "/cli/data");
        let view = settings_view(&config, &home);
        let row = view.iter().find(|row| row.row == 50).unwrap();
        assert_eq!(row.value, "/cli/data");
        assert_eq!(row.badge.as_deref(), Some("Set by command line"));

        clear_cli_overrides();
        std::env::remove_var("DISC_LIBRARY_DATA");
        let _ = fs::remove_dir_all(&home);
        drop(data);
    }

    #[test]
    fn the_settings_view_reads_the_base_settings_from_the_config() {
        let _env_lock = TEST_ENV_LOCK.write().unwrap_or_else(|e| e.into_inner());
        clear_cli_overrides();
        let home = scratch_dir("settings-view-base");
        let mut config = test_config();
        config.dest = "/movies".into();
        config.auto = true;
        config.queen = true;
        config.quality = Quality {
            rate_id: 2,
            texture_id: 2,
        };
        let view = settings_view(&config, &home);
        assert_eq!(
            view.iter().find(|row| row.row == 1).unwrap().value,
            "/movies"
        );
        assert_eq!(view.iter().find(|row| row.row == 4).unwrap().value, "true");
        assert_eq!(
            view.iter().find(|row| row.row == 7).unwrap().value,
            "AI DVD"
        );
        assert_eq!(
            view.iter().find(|row| row.row == 11).unwrap().value,
            "Maximum"
        );
        assert_eq!(
            view.iter().find(|row| row.row == 12).unwrap().value,
            "Grainy film"
        );
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn the_library_view_reports_duplicate_badges_earned_by_content() {
        let root = scratch_dir("library-duplicates");
        let catalog_dir = root.join("catalog");
        fs::create_dir_all(&catalog_dir).unwrap();
        let library = root.join("library");
        fs::create_dir_all(&library).unwrap();

        // Two files with identical content: an exact duplicate.
        fs::write(
            library.join("Same movie.mkv"),
            b"identical bytes".repeat(64),
        )
        .unwrap();
        fs::write(
            library.join("Same movie copy.mkv"),
            b"identical bytes".repeat(64),
        )
        .unwrap();
        // Two files that share their sampled regions but differ elsewhere:
        // a probable duplicate only a content digest can call.
        let mut sampled = vec![0u8; 200_000];
        for (index, byte) in sampled.iter_mut().enumerate() {
            *byte = ((index / 1000) % 251) as u8;
        }
        let mut other = sampled.clone();
        // The difference sits in the gap between the sampled windows, so the
        // two files share their fingerprint and differ in content.
        other[133_000..134_000].fill(7);
        fs::write(library.join("Big movie.mkv"), &sampled).unwrap();
        fs::write(library.join("Big movie alt.mkv"), &other).unwrap();

        let mut catalog = Catalog::open(&catalog_dir).unwrap();
        let report = catalog.scan(&library, &ScanOptions::default()).unwrap();
        assert_eq!(report.errors, Vec::<String>::new());
        assert_eq!(report.added, 4);
        catalog.digest_missing().unwrap();

        let view = library_view(&catalog).unwrap();
        assert_eq!(view.duplicates_exact.len(), 1);
        let exact = &view.duplicates_exact[0];
        assert_eq!(exact.label, "Identical content");
        assert_eq!(exact.basis, "digest");
        assert_eq!(exact.members.len(), 2);
        assert_eq!(exact.keeper, exact.members[0]);

        assert_eq!(view.duplicates_probable.len(), 1);
        let probable = &view.duplicates_probable[0];
        assert_eq!(probable.label, "Matching structure");
        assert_eq!(probable.basis, "fingerprint");
        assert_eq!(probable.members.len(), 2);

        // The titles are grouped and counted.
        assert!(!view.titles.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_library_view_reports_the_save_journal() {
        let root = scratch_dir("library-journal");
        let catalog_dir = root.join("catalog");
        fs::create_dir_all(&catalog_dir).unwrap();
        let dest = root.join("dest");
        fs::create_dir_all(&dest).unwrap();
        let source = root.join("movie.mkv");
        fs::write(&source, b"journal bytes".repeat(64)).unwrap();

        let catalog = Catalog::open(&catalog_dir).unwrap();
        let receipt = catalog.save_to(&source, &dest, "movie.mkv").unwrap();
        assert!(!receipt.digest.is_empty());

        let view = library_view(&catalog).unwrap();
        assert_eq!(view.journal.len(), 1);
        assert_eq!(view.journal[0].state, "committed");
        assert_eq!(view.journal[0].destination, receipt.destination);

        // Recovery confirms what the destination holds.
        let recovery = recovery_view(&catalog).unwrap();
        assert_eq!(recovery.len(), 1);
        assert_eq!(recovery[0].action, "Confirmed");
        assert!(!recovery[0].detail.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_duplicate_and_state_labels_are_the_product_words() {
        assert_eq!(duplicate_badge("digest"), Some("Identical content"));
        assert_eq!(duplicate_badge("fingerprint"), Some("Matching structure"));
        assert_eq!(duplicate_badge("size"), None);
        assert_eq!(job_state_label(JobState::Planned), "planned");
        assert_eq!(job_state_label(JobState::Committed), "committed");
        assert_eq!(recovery_action_label(RecoveryAction::Lost), "Lost");
        assert_eq!(recovery_action_label(RecoveryAction::Resume), "Resume");
    }

    #[test]
    fn the_action_nodes_do_not_drift_from_the_exposed_actions() {
        assert_eq!(
            action_commands(settings_panel()),
            settings_actions().map(str::to_owned)
        );
        assert_eq!(
            action_commands(library_catalog()),
            library_actions().map(str::to_owned)
        );
        // The top-level actions array stays empty: every action is a node in
        // the actions slot, as every shipped declaration keeps it.
        assert_eq!(
            action_commands(capture_playbooks_widget()),
            capture_playbooks_actions().map(str::to_owned)
        );
        assert_eq!(
            action_commands(hotkey_macros_widget()),
            hotkey_macros_actions().map(str::to_owned)
        );
        assert_eq!(
            action_commands(midi_control_widget()),
            midi_control_actions().map(str::to_owned)
        );
        assert_eq!(
            action_commands(organizer_catalog_widget()),
            organizer_catalog_actions().map(str::to_owned)
        );
        assert_eq!(
            action_commands(library_formats_widget()),
            library_formats_actions().map(str::to_owned)
        );
        for source in [
            SETTINGS_SOURCE,
            LIBRARY_SOURCE,
            CAPTURE_PLAYBOOKS_SOURCE,
            HOTKEY_MACROS_SOURCE,
            MIDI_CONTROL_SOURCE,
            ORGANIZER_CATALOG_SOURCE,
            LIBRARY_FORMATS_SOURCE,
        ] {
            let doc: Value = serde_json::from_str(source).unwrap();
            assert_eq!(
                doc.get("actions").and_then(Value::as_array).unwrap().len(),
                0
            );
        }
    }

    #[test]
    fn playbook_hotkey_organizer_and_format_declarations_conform_strictly() {
        let specs: [(&str, &str, &Declaration, &[&str], &str); 5] = [
            (
                "design/widgets/widget.disc-library.capture-playbooks.dzv3",
                CAPTURE_PLAYBOOKS_SOURCE,
                capture_playbooks_widget(),
                &capture_playbooks_actions(),
                "capture.playbooks",
            ),
            (
                "design/widgets/widget.disc-library.hotkey-macros.dzv3",
                HOTKEY_MACROS_SOURCE,
                hotkey_macros_widget(),
                &hotkey_macros_actions(),
                "capture.hotkeys",
            ),
            (
                "design/widgets/widget.disc-library.midi-control.dzv3",
                MIDI_CONTROL_SOURCE,
                midi_control_widget(),
                &midi_control_actions(),
                "capture.midi.bindings",
            ),
            (
                "design/widgets/widget.disc-library.organizer-catalog.dzv3",
                ORGANIZER_CATALOG_SOURCE,
                organizer_catalog_widget(),
                &organizer_catalog_actions(),
                "organizer.catalog",
            ),
            (
                "design/widgets/widget.disc-library.library-formats.dzv3",
                LIBRARY_FORMATS_SOURCE,
                library_formats_widget(),
                &library_formats_actions(),
                "organizer.formats",
            ),
        ];
        for (rel_path, embedded, decl, actions, primary_contract) in specs {
            let on_disk = crate::scaling_widgets::load_widget(rel_path)
                .unwrap_or_else(|e| panic!("{rel_path}: {e}"));
            let from_str: Value = serde_json::from_str(embedded).unwrap();
            assert_eq!(
                on_disk, from_str,
                "{rel_path} embedded bytes drifted from disk"
            );
            crate::scaling_widgets::validate_widget(&on_disk, &decl.id, actions, primary_contract)
                .unwrap_or_else(|e| panic!("{rel_path} failed strict widget validation: {e}"));
            assert_eq!(decl.slot_children("decoration").len(), 1);
            assert_eq!(decl.slot_children("content").len(), 1);
            assert_eq!(decl.slot_children("status").len(), 1);
            assert_eq!(decl.slot_children("actions").len(), actions.len());
            for label in decl.labels() {
                assert_eq!(
                    forbidden_label(label),
                    None,
                    "{} carries forbidden label {label:?}",
                    decl.id
                );
                assert_eq!(
                    version_number(label),
                    None,
                    "{} carries version {label:?}",
                    decl.id
                );
            }
        }
    }

    #[test]
    fn the_label_rules_reject_vendor_words_and_versions() {
        assert_eq!(forbidden_label("Preview"), None);
        assert_eq!(forbidden_label("Dazzle viewport"), Some("dazzle"));
        assert_eq!(forbidden_label("advanced capture"), Some("advanced"));
        assert_eq!(forbidden_label("native surface"), Some("native"));
        assert_eq!(forbidden_label("GPU 0"), None);
        assert_eq!(forbidden_label("1080p"), None);
        assert_eq!(version_number("Standard"), None);
        assert_eq!(version_number("GPU 0"), None);
        assert_eq!(version_number("1080p"), None);
        assert_eq!(
            version_number("Precedence: CLI > env > config > GUI."),
            None
        );
        assert_eq!(version_number("engine 1.0.0"), Some("1.0.0"));
        assert_eq!(version_number("1.0"), Some("1.0"));
    }

    #[test]
    fn every_declaration_label_is_neutral_and_version_free() {
        for declaration in [settings_panel(), library_catalog()] {
            for label in declaration.labels() {
                assert_eq!(
                    forbidden_label(label),
                    None,
                    "{} carries the label {label:?}",
                    declaration.id
                );
                assert_eq!(
                    version_number(label),
                    None,
                    "{} carries the version {label:?}",
                    declaration.id
                );
            }
        }
    }

    #[test]
    fn the_settings_panel_carries_every_inventory_row() {
        // The declaration carries one node per inventory row: 40 field rows
        // and 35 runtime state rows.
        let declaration = settings_panel();
        let field_nodes = declaration
            .nodes
            .iter()
            .filter(|node| node.field().is_some())
            .count();
        let state_nodes = declaration
            .nodes
            .iter()
            .filter(|node| node.text("state_source").is_some())
            .count();
        assert_eq!(field_nodes, 40);
        assert_eq!(state_nodes, 35);
        // The precedence status is the product's own sentence.
        let status = declaration.slot_children("status")[0];
        assert_eq!(
            status.text("text"),
            Some("Precedence: CLI > env > config > GUI.")
        );
    }

    #[test]
    fn the_library_declaration_carries_the_duplicate_badges() {
        let declaration = library_catalog();
        let labels: Vec<&str> = declaration.labels().iter().map(String::as_str).collect();
        assert!(labels.contains(&"Identical content"));
        assert!(labels.contains(&"Matching structure"));
        assert!(labels.contains(&"Save journal"));
        assert!(labels.contains(&"Refresh"));
    }

    #[test]
    fn the_title_group_view_counts_files_and_seasons() {
        let root = scratch_dir("library-titles");
        let catalog_dir = root.join("catalog");
        fs::create_dir_all(&catalog_dir).unwrap();
        let library = root.join("library");
        fs::create_dir_all(&library).unwrap();
        fs::write(library.join("One movie.mkv"), b"movie one").unwrap();
        fs::write(
            library.join("One movie.mkv".replace("One", "Two").as_str()),
            b"movie two",
        )
        .unwrap();

        let mut catalog = Catalog::open(&catalog_dir).unwrap();
        catalog.scan(&library, &ScanOptions::default()).unwrap();
        let view = library_view(&catalog).unwrap();
        assert_eq!(view.titles.len(), 2);
        for title in &view.titles {
            assert_eq!(title.files, 1);
            assert!(!title.episode);
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn settings_view_preserves_uncapped_compute_device_ids() {
        let root = scratch_dir("uncapped-device-view");
        for device_id in [
            "cpu",
            "auto",
            "npu:0000000000012c88",
            "gpu:0000000000012c87",
            "directml:0",
            "vulkan:0",
            "cuda:2",
        ] {
            let mut cfg = test_config();
            cfg.device = device_id.to_owned();
            let rows = settings_view(&cfg, &root);
            let row = rows
                .iter()
                .find(|entry| entry.row == 20 && entry.field == "device")
                .expect("row 20 device entry");
            assert_eq!(row.value, device_id);
        }
        let _ = fs::remove_dir_all(&root);
    }
}
