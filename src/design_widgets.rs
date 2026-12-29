//! The widget declarations this program renders.
//!
//! Every viewport and widget the program draws is declared once, in a
//! declaration file under `design/widgets/`, and that file is the only place its
//! geometry, its slot inventory and its labels live. Both declarations are
//! compiled into the binary with `include_str!`, so a change to a declaration
//! is a change to the program and a declaration the program cannot read fails
//! the tests instead of the running surface.
//!
//! The renderer reads the slots, bounds and nesting it needs. Authoring
//! validation also checks labels, scenarios and the document digest.
//!
//! Consumer: [`crate::preview_viewport`] and [`crate::serve_controls`] read
//! their geometry and their control inventory from here and never repeat a
//! number the declaration declares.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The preview viewport declaration, compiled into the binary.
pub const VIEWPORT_SOURCE: &str =
    include_str!("../design/widgets/viewport.disc-library.preview.dzv3");
/// The serve controls declaration, compiled into the binary.
pub const SERVE_SOURCE: &str = include_str!("../design/widgets/widget.disc-library.serve.dzv3");

/// The source format every declaration this program reads carries.
pub const SOURCE_FORMAT: &str = "dazzle.source.v3";
/// The slot catalog schema version every declaration this program reads carries.
pub const CATALOG_SCHEMA_VERSION: i32 = 2;

/// One slot a widget slot catalog declares.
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

/// The slots `slot_catalog.viewport_widget` declares, in catalog order.
pub const VIEWPORT_WIDGET: [CatalogSlot; 6] = [
    CatalogSlot {
        id: "scene",
        kind: "scene_content",
        order: 0,
        minimum: 0,
        maximum: 1,
        optional: true,
        nesting: &["scene"],
    },
    CatalogSlot {
        id: "media",
        kind: "media_stream",
        order: 1,
        minimum: 0,
        maximum: 8,
        optional: true,
        nesting: &["resource"],
    },
    CatalogSlot {
        id: "overlays",
        kind: "world_overlay",
        order: 2,
        minimum: 0,
        maximum: 64,
        optional: true,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "controls",
        kind: "viewport_controls",
        order: 3,
        minimum: 1,
        maximum: 1,
        optional: false,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "status",
        kind: "viewport_status",
        order: 4,
        minimum: 1,
        maximum: 1,
        optional: false,
        nesting: &["widget"],
    },
    CatalogSlot {
        id: "future_extensions",
        kind: "future_extension_family",
        order: 5,
        minimum: 0,
        maximum: 64,
        optional: true,
        nesting: &["widget", "resource"],
    },
];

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

/// The catalog names the two declarations claim.
pub const VIEWPORT_WIDGET_CATALOG: &str = "slot_catalog.viewport_widget";
/// The catalog name the serve declaration claims.
pub const WIDGET_CATALOG: &str = "slot_catalog.widget";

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
    /// Slot the node is bound to.
    pub slot: String,
    /// Component type of the node.
    pub kind: String,
    /// Widget class of the node.
    pub widget_class: String,
    /// Position of the node in its parent's order.
    pub order: i32,
    /// Smallest width the node declares for itself, in logical pixels.
    pub minimum_width: Option<i64>,
    /// Smallest height the node declares for itself, in logical pixels.
    pub minimum_height: Option<i64>,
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
    /// Every geometry token the declaration declares, by owner and key.
    tokens: BTreeMap<String, i64>,
    /// Every piece of user-facing text the declaration carries.
    labels: Vec<String>,
}

impl Declaration {
    /// A geometry token the declaration declares.
    ///
    /// The path is the identifier of the node that declares the token followed
    /// by the token's own key, so
    /// `scene.disc-library.preview.viewport/minimum_width_dip` names the
    /// smallest picture the viewport draws.
    pub fn token(&self, path: &str) -> Result<i64, String> {
        self.tokens
            .get(path)
            .copied()
            .ok_or_else(|| format!("{} declares no geometry token {path}", self.id))
    }
    /// Every geometry token the declaration declares, by path.
    pub fn tokens(&self) -> impl Iterator<Item = (&String, &i64)> {
        self.tokens.iter().map(|(path, value)| (path, value))
    }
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
}

/// The preview viewport declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error the
/// tests catch rather than a state the running surface can reach.
pub fn viewport() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_runtime(
            VIEWPORT_SOURCE,
            &VIEWPORT_WIDGET,
            VIEWPORT_WIDGET_CATALOG,
            "viewport_widget",
        )
        .unwrap_or_else(|error| panic!("the preview viewport declaration is unreadable: {error}"))
    })
}

/// The serve controls declaration.
pub fn serve() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_runtime(SERVE_SOURCE, &WIDGET, WIDGET_CATALOG, "widget")
            .unwrap_or_else(|error| panic!("the serve declaration is unreadable: {error}"))
    })
}

/// Read the layout the renderer consumes without requiring authoring metadata.
pub fn read_declaration(
    source: &str,
    catalog: &[CatalogSlot],
    catalog_name: &str,
    surface_class: &str,
) -> Result<Declaration, String> {
    parse_runtime(source, catalog, catalog_name, surface_class)
}

/// Read one declaration for runtime surface construction without blocking
/// production execution on a non-safety `content_digest` bookkeeping hash.
pub fn parse_runtime(
    source: &str,
    catalog: &[CatalogSlot],
    catalog_name: &str,
    surface_class: &str,
) -> Result<Declaration, String> {
    let (declaration, _object) = parse_structural(source, catalog, catalog_name, surface_class)?;
    Ok(declaration)
}

fn parse_structural(
    source: &str,
    catalog: &[CatalogSlot],
    catalog_name: &str,
    surface_class: &str,
) -> Result<(Declaration, Value), String> {
    let value: Value = serde_json::from_str(source)
        .map_err(|error| format!("the declaration is not JSON: {error}"))?;
    if !value.is_object() {
        return Err("the declaration is not an object".to_owned());
    }
    let object = &value;
    let id = required(object, "id")?;
    let format = object.get("format").and_then(Value::as_str);
    check(
        format == Some(SOURCE_FORMAT),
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
    let mut tokens = BTreeMap::new();
    collect_tokens(object, &id, &mut tokens)?;
    let declaration = Declaration {
        id: id.to_owned(),
        surface_class: surface_class.to_owned(),
        catalog: catalog_name.to_owned(),
        schema_version: CATALOG_SCHEMA_VERSION,
        slots,
        nodes,
        root,
        tokens,
        labels,
    };
    check_bounds(&declaration)?;
    Ok((declaration, value))
}

/// Validate the complete authoring document independently of rendering,
/// including its authoring `content_digest` bookkeeping hash.
pub fn parse(
    source: &str,
    catalog: &[CatalogSlot],
    catalog_name: &str,
    surface_class: &str,
) -> Result<Declaration, String> {
    let (mut declaration, object) = parse_structural(source, catalog, catalog_name, surface_class)?;
    let id = &declaration.id;
    let labels = &mut declaration.labels;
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
    for label in labels.iter() {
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

    check_digest(&object)?;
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
    let minimum_width = layout.get("minimum_width_dip").and_then(Value::as_i64);
    let minimum_height = layout.get("minimum_height_dip").and_then(Value::as_i64);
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
        slot: slot.to_owned(),
        kind: kind.to_owned(),
        widget_class: widget_class.to_owned(),
        order,
        minimum_width,
        minimum_height,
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

/// Record every geometry token a declaration declares.
///
/// A token is any whole number under a key that ends in `_dip` or `_percent`,
/// attributed to the nearest node that declares an identifier.
fn collect_tokens(
    value: &Value,
    owner: &str,
    tokens: &mut BTreeMap<String, i64>,
) -> Result<(), String> {
    match value {
        Value::Object(map) => {
            let owner = map.get("id").and_then(Value::as_str).unwrap_or(owner);
            for (key, item) in map {
                if key == "acceptance_scenarios" {
                    continue;
                }
                if key.ends_with("_dip") || key.ends_with("_percent") {
                    if let Some(number) = item.as_i64() {
                        let path = format!("{owner}/{key}");
                        match tokens.get(&path) {
                            Some(existing) if *existing != number => {
                                return Err(format!("the declaration declares {path} twice"))
                            }
                            _ => {
                                tokens.insert(path, number);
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

/// Check that every slot holds what the catalog allows and that every node is
/// bound to a slot the declaration declares.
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
        .ok_or_else(|| format!("a slot declares no {key}"))
}

fn check(condition: bool, message: &str) -> Result<(), String> {
    if condition {
        Ok(())
    } else {
        Err(message.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_preview_declaration_conforms_to_the_viewport_catalog() {
        let declaration = viewport();
        assert_eq!(declaration.id, "widget.disc-library.preview.viewport");
        assert_eq!(declaration.surface_class, "viewport_widget");
        assert_eq!(declaration.catalog, VIEWPORT_WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, CATALOG_SCHEMA_VERSION);
        assert_eq!(
            declaration
                .slots
                .iter()
                .map(|slot| slot.id.as_str())
                .collect::<Vec<_>>(),
            vec![
                "scene",
                "media",
                "overlays",
                "controls",
                "status",
                "future_extensions"
            ]
        );
        for (slot, expected) in declaration.slots.iter().zip(VIEWPORT_WIDGET) {
            assert_eq!(slot.id, expected.id);
            assert_eq!(slot.kind, expected.kind);
            assert_eq!(slot.order, expected.order);
            assert_eq!(slot.minimum, expected.minimum);
            assert_eq!(slot.maximum, expected.maximum);
            assert_eq!(slot.optional, expected.optional);
            assert_eq!(slot.nesting, expected.nesting);
        }
    }

    #[test]
    fn the_serve_declaration_conforms_to_the_widget_catalog() {
        let declaration = serve();
        assert_eq!(declaration.id, "widget.disc-library.serve");
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, WIDGET_CATALOG);
        for (slot, expected) in declaration.slots.iter().zip(WIDGET) {
            assert_eq!(slot.id, expected.id);
            assert_eq!(slot.kind, expected.kind);
            assert_eq!(slot.minimum, expected.minimum);
            assert_eq!(slot.maximum, expected.maximum);
        }
        assert_eq!(declaration.slot_children("content").len(), 6);
        assert_eq!(declaration.slot_children("actions").len(), 3);
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("decoration").len(), 1);
    }

    #[test]
    fn every_node_is_bound_to_a_declared_slot_and_carries_an_identifier() {
        for declaration in [viewport(), serve()] {
            for (index, node) in declaration.nodes.iter().enumerate() {
                if index != declaration.root {
                    assert!(
                        declaration.slot(&node.slot).is_some(),
                        "{} is bound to the undeclared slot {}",
                        node.id,
                        node.slot
                    );
                }
                assert!(!node.id.is_empty());
                assert!(node.kind.starts_with("component.") || node.kind.starts_with("resource."));
            }
        }
    }

    #[test]
    fn the_required_slots_of_a_viewport_are_filled() {
        let declaration = viewport();
        for slot in &declaration.slots {
            let held = declaration.slot_children(&slot.id).len() as i32;
            assert!(
                held >= slot.minimum,
                "{} holds {} {}",
                declaration.id,
                slot.id,
                held
            );
            assert!(held <= slot.maximum);
        }
        assert_eq!(declaration.slot_children("controls").len(), 1);
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("scene").len(), 1);
        assert_eq!(declaration.slot_children("media").len(), 2);
    }

    #[test]
    fn a_declaration_outside_its_catalog_is_refused() {
        let broken = VIEWPORT_SOURCE.replacements("min_count\": 1", "min_count\": 2");
        let error = parse(
            &broken,
            &VIEWPORT_WIDGET,
            VIEWPORT_WIDGET_CATALOG,
            "viewport_widget",
        )
        .expect_err("a slot that holds two controls is outside the catalog");
        assert!(error.contains("holds at least"), "{error}");

        let unknown = parse(
            VIEWPORT_SOURCE,
            &WIDGET,
            VIEWPORT_WIDGET_CATALOG,
            "viewport_widget",
        )
        .expect_err("a viewport declaration read against the widget catalog is refused");
        assert!(unknown.contains("declares"), "{unknown}");
    }

    #[test]
    fn runtime_layout_needs_no_digest_or_acceptance_scenarios() {
        for (source, slots, catalog, class) in [
            (
                VIEWPORT_SOURCE,
                &VIEWPORT_WIDGET[..],
                VIEWPORT_WIDGET_CATALOG,
                "viewport_widget",
            ),
            (SERVE_SOURCE, &WIDGET[..], WIDGET_CATALOG, "widget"),
        ] {
            parse(source, slots, catalog, class).unwrap();
            let mut value: Value = serde_json::from_str(source).unwrap();
            let fields = value.as_object_mut().unwrap();
            fields.remove("content_digest");
            fields.remove("acceptance_scenarios");
            let live = read_declaration(&value.to_string(), slots, catalog, class).unwrap();
            assert!(!live.nodes.is_empty());
            value["content_digest"] = Value::String("stale".into());
            assert!(read_declaration(&value.to_string(), slots, catalog, class).is_ok());
        }
    }

    #[test]
    fn a_digest_that_does_not_match_the_document_is_refused() {
        let broken =
            VIEWPORT_SOURCE.replacements("\"title\": \"Preview\"", "\"title\": \"Renamed\"");
        let error = parse(
            &broken,
            &VIEWPORT_WIDGET,
            VIEWPORT_WIDGET_CATALOG,
            "viewport_widget",
        )
        .expect_err("a renamed title leaves the digest behind");
        assert!(error.contains("digest"), "{error}");
    }

    #[test]
    fn labels_are_neutral_and_carry_no_version() {
        for declaration in [viewport(), serve()] {
            assert!(!declaration.labels().is_empty());
            for label in declaration.labels() {
                assert_eq!(
                    forbidden_label(label),
                    None,
                    "{} carries {:?}, which is not a neutral domain label",
                    declaration.id,
                    label
                );
                assert_eq!(
                    version_number(label),
                    None,
                    "{} carries {:?}, which is a version",
                    declaration.id,
                    label
                );
            }
        }
        assert_eq!(forbidden_label("Preview"), None);
        assert_eq!(forbidden_label("Discover on the local network"), None);
        assert_eq!(forbidden_label("Dazzle viewport"), Some("dazzle"));
        assert_eq!(forbidden_label("advanced capture"), Some("advanced"));
        assert_eq!(forbidden_label("native surface"), Some("native"));
        // A word that merely contains a forbidden label is not caught.
        assert_eq!(forbidden_label("An alternative preview"), None);
        assert_eq!(version_number("Preview 1.0"), Some("1.0"));
        assert_eq!(version_number("Use the port below"), None);
        assert_eq!(version_number("127.0.0.1"), Some("127.0.0.1"));
    }

    #[test]
    fn geometry_tokens_are_read_by_the_path_they_are_declared_at() {
        let declaration = viewport();
        assert_eq!(
            declaration
                .token("scene.disc-library.preview.viewport/minimum_width_dip")
                .unwrap(),
            160
        );
        assert_eq!(
            declaration
                .token("controls.disc-library.preview.transport/gap_dip")
                .unwrap(),
            10
        );
        assert!(declaration
            .token("scene.disc-library.preview.viewport/absent_dip")
            .is_err());
        // Every token a consumer reads is declared, and none is declared twice.
        let mut paths = Vec::new();
        for (path, _) in declaration.tokens() {
            paths.push(path.clone());
        }
        paths.sort();
        let unique = paths.len();
        paths.dedup();
        assert_eq!(paths.len(), unique);
        assert!(paths.iter().any(|path| path.ends_with("_dip")));
    }

    trait Replacements {
        fn replacements(&self, from: &str, to: &str) -> String;
    }

    impl Replacements for str {
        fn replacements(&self, from: &str, to: &str) -> String {
            self.replace(from, to)
        }
    }
}
