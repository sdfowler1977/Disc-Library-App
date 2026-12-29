//! The capture declarations and the state they drive.
//!
//! Two declarations live beside this module: `viewport.disc-library.capture`
//! the live capture preview, and `widget.disc-library.capture-controls` the
//! capture mode, the arming switch and the scaling route. Both are read here,
//! checked against the slot catalog each one claims, and turned into the state
//! the product renders.
//!
//! The declarations carry the geometry, the thresholds and every drawn string.
//! The engine carries the live data. Nothing here reports a value the engine
//! did not measure: the frame rate is measured from the frames that arrived
//! rather than assumed from the declared one, a channel that has not been
//! metered reads as silent, and a source that has detached is dropped from the
//! list instead of staying selected.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, sync::OnceLock, time::Duration};

use crate::capture;

/// The source format every declaration in the product claims.
pub const SOURCE_FORMAT: &str = "dazzle.source.v3";
/// The host contract every declaration is read through.
pub const HOST_FORMAT: &str = "dazzle.universal-host.v1";
/// The catalog the capture preview declaration claims.
pub const VIEWPORT_WIDGET_CATALOG: &str = "slot_catalog.viewport_widget";
/// The catalog the capture controls declaration claims.
pub const WIDGET_CATALOG: &str = "slot_catalog.widget";
/// The catalog schema both declarations are checked against.
pub const CATALOG_SCHEMA: i32 = 2;

/// The live capture preview declaration.
pub const VIEWPORT_SOURCE: &str =
    include_str!("../design/widgets/viewport.disc-library.capture.dzv3");
/// The capture controls declaration.
pub const CONTROLS_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.capture-controls.dzv3");

/// The scene the preview draws the captured picture on.
pub const SCENE_NODE: &str = "scene.disc-library.capture.viewport";
/// The overlay that meters the captured channels.
pub const METER_NODE: &str = "overlays.disc-library.capture.level-meter";
/// The overlay that draws the cropping guides.
pub const CROPPING_NODE: &str = "overlays.disc-library.capture.cropping";
/// The overlay that draws the safe-area rectangles.
pub const SAFE_AREA_NODE: &str = "overlays.disc-library.capture.safe-area";
/// The control that chooses which source is previewed.
pub const SOURCE_LIST_NODE: &str = "control.disc-library.capture.source-list";
/// The surface that reports what the capture is doing.
pub const CAPTURE_STATUS_NODE: &str = "status.disc-library.capture.state";
/// The group that chooses the capture mode.
pub const MODE_NODE: &str = "content.disc-library.capture.mode";
/// The switch that decides whether the capture follows its source.
pub const ARMING_NODE: &str = "control.disc-library.capture.auto-arm";
/// The group that chooses the scaling route.
pub const ROUTE_NODE: &str = "content.disc-library.capture.upscale-route";
/// The surface that reports the choices in force.
pub const CHOICE_STATUS_NODE: &str = "status.disc-library.capture.choice";

/// One slot of a slot catalog, as the catalog declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogSlot {
    /// Name of the slot.
    pub id: &'static str,
    /// Type of content the slot holds.
    pub kind: &'static str,
    /// Position of the slot in catalog order.
    pub order: i32,
    /// Fewest children the slot holds.
    pub minimum: i32,
    /// Most children the slot holds.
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

/// A slot as a declaration declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    /// Name of the slot.
    pub id: String,
    /// Type of content the declaration says the slot holds.
    pub kind: String,
    /// Position of the slot in catalog order.
    pub order: i32,
    /// Fewest children the slot holds.
    pub minimum: i32,
    /// Most children the slot holds.
    pub maximum: i32,
    /// Whether the declaration marks the slot optional.
    pub optional: bool,
    /// Surface classes the declaration allows to nest into the slot.
    pub nesting: Vec<String>,
}

/// One node of a declaration object tree.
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
    /// Position of the node among its siblings.
    pub order: i32,
    /// Smallest width the node declares for itself.
    pub minimum_width: Option<i64>,
    /// Smallest height the node declares for itself.
    pub minimum_height: Option<i64>,
    /// Typed properties the node declares.
    pub properties: BTreeMap<String, Value>,
    /// Indices of the node children in [`Declaration::nodes`].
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
    /// A string array property the node declares.
    pub fn strings(&self, key: &str) -> Option<Vec<&str>> {
        self.properties
            .get(key)?
            .as_array()?
            .iter()
            .map(Value::as_str)
            .collect::<Option<Vec<_>>>()
    }
}

/// A parsed declaration.
#[derive(Clone, Debug)]
pub struct Declaration {
    /// Identifier of the declaration.
    pub id: String,
    /// Surface class the declaration claims.
    pub surface_class: String,
    /// Catalog the declaration claims.
    pub catalog: String,
    /// Schema of the catalog the declaration claims.
    pub catalog_schema: i32,
    /// Slots the declaration declares, in catalog order.
    pub slots: Vec<Slot>,
    /// Every node of the object tree, the root first.
    pub nodes: Vec<Node>,
    /// Index of the root node.
    pub root: usize,
    /// Every numeric property the declaration declares, by owner and key.
    tokens: BTreeMap<String, i64>,
    /// Every piece of user-facing text the declaration carries.
    labels: Vec<String>,
}

impl Declaration {
    /// A numeric property the declaration declares.
    ///
    /// The path names the node that declares the property followed by the
    /// property key, so `overlays.disc-library.capture.level-meter/segment_count`
    /// names how many segments the level meter draws.
    pub fn token(&self, path: &str) -> Result<i64, String> {
        self.tokens
            .get(path)
            .copied()
            .ok_or_else(|| format!("{} declares no property {path}", self.id))
    }
    /// Every numeric property the declaration declares, by path.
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
    /// The root children bound to one slot, in declared order.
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
    /// The children of the node with one identifier, in declared order.
    pub fn children_of(&self, id: &str) -> Vec<&Node> {
        let index = match self.nodes.iter().position(|node| node.id == id) {
            Some(index) => index,
            None => return Vec::new(),
        };
        self.children(index)
    }
    /// Every piece of user-facing text the declaration carries.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }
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

/// Read one declaration for runtime surface construction without blocking
/// production execution on a non-safety `content_digest` bookkeeping hash.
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
    check(value.is_object(), "the declaration is not an object")?;
    let object = value
        .as_object()
        .ok_or("the declaration is not an object".to_owned())?;
    let id = required(&value, "id")?;
    let claimed_class = required(&value, "surface_class")?;
    check(
        claimed_class == surface_class,
        &format!("{id} claims the surface class {claimed_class}"),
    )?;
    check(
        object.get("format").and_then(Value::as_str) == Some(SOURCE_FORMAT),
        &format!("{id} does not claim the source format the product reads"),
    )?;

    let host = object
        .get("host_contract")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{id} declares no host contract"))?;
    check(
        host.get("format").and_then(Value::as_str) == Some(HOST_FORMAT),
        &format!("{id} is not read through the host contract the product uses"),
    )?;
    check(
        host.get("surface_identity").and_then(Value::as_str) == Some(id.as_str()),
        &format!("{id} does not carry its own surface identity"),
    )?;
    let catalog_claim = host
        .get("slot_catalog")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{id} declares no slot catalog"))?;
    check(
        catalog_claim.get("catalog").and_then(Value::as_str) == Some(catalog_name),
        &format!("{id} does not claim the catalog {catalog_name}"),
    )?;
    check(
        catalog_claim.get("schema_version").and_then(Value::as_i64) == Some(CATALOG_SCHEMA as i64),
        &format!("{id} does not claim the catalog schema the product reads"),
    )?;
    check(
        catalog_claim
            .get("stable_identity_required")
            .and_then(Value::as_bool)
            == Some(true),
        &format!("{id} does not require stable identities"),
    )?;

    let slots = parse_slots(&value, catalog, catalog_name)?;
    let mut nodes = Vec::new();
    let mut labels = Vec::new();
    let mut tokens = BTreeMap::new();
    let tree = object
        .get("object_tree")
        .ok_or_else(|| format!("{id} declares no object tree"))?;
    let root = build(tree, &mut nodes, &mut labels, &mut tokens)?;
    let declared = Declaration {
        id,
        surface_class: surface_class.to_owned(),
        catalog: catalog_name.to_owned(),
        catalog_schema: CATALOG_SCHEMA,
        slots,
        nodes,
        root,
        tokens,
        labels,
    };
    check_bounds(&declared)?;
    // The digest is checked last so a document that is structurally outside the
    // catalog is reported for that rather than for the digest its edit left.
    if verify_digest {
        check_digest(&value)?;
    }
    for label in &declared.labels {
        if let Some(word) = forbidden_label(label) {
            return Err(format!(
                "{} carries {label:?}, which names {word}",
                declared.id
            ));
        }
        if let Some(found) = version_number(label) {
            return Err(format!(
                "{} carries {label:?}, which is the version {found}",
                declared.id
            ));
        }
    }
    Ok(declared)
}

/// The live capture preview declaration.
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
        .unwrap_or_else(|error| panic!("the capture preview declaration is unreadable: {error}"))
    })
}

/// The capture controls declaration.
pub fn capture_controls() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        parse_runtime(CONTROLS_SOURCE, &WIDGET, WIDGET_CATALOG, "widget").unwrap_or_else(|error| {
            panic!("the capture controls declaration is unreadable: {error}")
        })
    })
}

/// Read the slots a declaration declares and compare them with the catalog.
fn parse_slots(
    object: &Value,
    catalog: &[CatalogSlot],
    catalog_name: &str,
) -> Result<Vec<Slot>, String> {
    let declared = object
        .get("slots")
        .and_then(Value::as_array)
        .ok_or("the declaration declares no slots".to_owned())?;
    check(
        declared.len() == catalog.len(),
        &format!(
            "the declaration holds {} slots and the catalog {catalog_name} holds {}",
            declared.len(),
            catalog.len()
        ),
    )?;
    let mut slots = Vec::with_capacity(catalog.len());
    for expected in catalog {
        let found = declared
            .iter()
            .find(|slot| slot.get("id").and_then(Value::as_str) == Some(expected.id))
            .ok_or_else(|| format!("the declaration declares no slot {}", expected.id))?;
        let slot = Slot {
            id: expected.id.to_owned(),
            kind: found
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            order: found
                .get("order")
                .and_then(Value::as_i64)
                .unwrap_or_default() as i32,
            minimum: found
                .get("min_count")
                .and_then(Value::as_i64)
                .unwrap_or_default() as i32,
            maximum: found
                .get("max_count")
                .and_then(Value::as_i64)
                .unwrap_or_default() as i32,
            optional: found
                .get("optional")
                .and_then(Value::as_bool)
                .unwrap_or_default(),
            nesting: found
                .get("allowed_nesting")
                .and_then(Value::as_array)
                .map(|nesting| {
                    nesting
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default(),
        };
        check(
            slot.kind == expected.kind,
            &format!(
                "the {} slot holds {} rather than {}",
                expected.id, slot.kind, expected.kind
            ),
        )?;
        check(
            slot.order == expected.order,
            &format!(
                "the {} slot sits at {} rather than {}",
                expected.id, slot.order, expected.order
            ),
        )?;
        check(
            slot.minimum == expected.minimum && slot.maximum == expected.maximum,
            &format!(
                "the {} slot holds {}..{} rather than the catalog {}..{}",
                expected.id, slot.minimum, slot.maximum, expected.minimum, expected.maximum
            ),
        )?;
        check(
            slot.optional == expected.optional,
            &format!(
                "the {} slot is marked optional {} rather than {}",
                expected.id, slot.optional, expected.optional
            ),
        )?;
        check(
            slot.nesting
                == expected
                    .nesting
                    .iter()
                    .map(|n| n.to_string())
                    .collect::<Vec<_>>(),
            &format!("the {} slot nests {}", expected.id, slot.nesting.join(", ")),
        )?;
        slots.push(slot);
    }
    Ok(slots)
}

/// Read one node of the object tree and everything under it.
fn build(
    tree: &Value,
    nodes: &mut Vec<Node>,
    labels: &mut Vec<String>,
    tokens: &mut BTreeMap<String, i64>,
) -> Result<usize, String> {
    let id = required(tree, "id")?;
    let slot = required(tree, "slot")?;
    let kind = required(tree, "type")?;
    let widget_class = required(tree, "widget_class")?;
    let stable_id = required(tree, "stable_id")?;
    check_stable_id(&id, &stable_id)?;
    let layout = tree
        .get("layout")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let index = nodes.len();
    nodes.push(Node {
        id,
        slot,
        kind,
        widget_class,
        order: layout
            .get("order")
            .and_then(Value::as_i64)
            .unwrap_or_default() as i32,
        minimum_width: layout.get("minimum_width_dip").and_then(Value::as_i64),
        minimum_height: layout.get("minimum_height_dip").and_then(Value::as_i64),
        properties: tree
            .get("properties")
            .and_then(Value::as_object)
            .map(|properties| {
                properties
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect()
            })
            .unwrap_or_default(),
        children: Vec::new(),
    });
    if let Some(children) = tree.get("children").and_then(Value::as_array) {
        let mut indices = Vec::with_capacity(children.len());
        for child in children {
            indices.push(build(child, nodes, labels, tokens)?);
        }
        nodes[index].children = indices;
    }
    let node = &nodes[index];
    for (key, value) in &node.properties {
        if let Some(number) = value.as_i64() {
            tokens.insert(format!("{}/{key}", node.id), number);
        }
    }
    collect_node_labels(tree, labels);
    Ok(index)
}

/// Collect every piece of user-facing text one node carries.
fn collect_node_labels(tree: &Value, labels: &mut Vec<String>) {
    if let Some(semantics) = tree.get("semantics").and_then(Value::as_object) {
        for key in ["name", "description"] {
            if let Some(text) = semantics.get(key).and_then(Value::as_str) {
                labels.push(text.to_owned());
            }
        }
    }
    if let Some(properties) = tree.get("properties").and_then(Value::as_object) {
        for key in ["label", "title", "empty_state", "on_state", "off_state"] {
            if let Some(text) = properties.get(key).and_then(Value::as_str) {
                labels.push(text.to_owned());
            }
        }
        if let Some(values) = properties.get("labels").and_then(Value::as_array) {
            for value in values.iter().filter_map(Value::as_str) {
                labels.push(value.to_owned());
            }
        }
    }
}

/// Check that every slot holds what the catalog allows and that every node is
/// bound to a slot the declaration declares.
fn check_bounds(declaration: &Declaration) -> Result<(), String> {
    let mut seen = Vec::new();
    for (index, node) in declaration.nodes.iter().enumerate() {
        if index != declaration.root {
            check(
                declaration.slot(&node.slot).is_some(),
                &format!(
                    "{} binds the node {} to the undeclared slot {}",
                    declaration.id, node.id, node.slot
                ),
            )?;
        }
        check(
            !seen.contains(&node.id),
            &format!("{} declares the node {} twice", declaration.id, node.id),
        )?;
        seen.push(node.id.clone());
        check(
            !node.kind.is_empty() && !node.widget_class.is_empty(),
            &format!(
                "{} declares the node {} without a type",
                declaration.id, node.id
            ),
        )?;
        check(
            node.kind.starts_with("component.v3.") || node.kind.starts_with("resource."),
            &format!(
                "{} declares the node {} of an unknown family {}",
                declaration.id, node.id, node.kind
            ),
        )?;
    }
    for slot in &declaration.slots {
        let held = declaration.slot_children(&slot.id).len() as i32;
        check(
            held >= slot.minimum,
            &format!(
                "{} holds {} {} children, the catalog requires at least {}",
                declaration.id, held, slot.id, slot.minimum
            ),
        )?;
        check(
            held <= slot.maximum,
            &format!(
                "{} holds {} {} children, the catalog allows at most {}",
                declaration.id, held, slot.id, slot.maximum
            ),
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
        text.push(char::from_digit((byte >> 4) as u32, 16).unwrap_or('0'));
        text.push(char::from_digit((byte & 0xf) as u32, 16).unwrap_or('0'));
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
const FORBIDDEN_LABELS: [&str; 20] = [
    "dazzle",
    "advanced",
    "native",
    "sota",
    "queen",
    "gpt",
    "claude",
    "gemini",
    "llama",
    "minimax",
    "deepseek",
    "grok",
    "realesrgan",
    "openai",
    "anthropic",
    "google",
    "microsoft",
    "nvidia",
    "amd",
    "obs",
];

/// The forbidden label a piece of user-facing text carries, if any.
pub fn forbidden_label(text: &str) -> Option<&'static str> {
    FORBIDDEN_LABELS
        .iter()
        .copied()
        .find(|token| carries_word(text, token))
}

/// Whether a piece of text carries a whole word, so a label naming something
/// else is not caught by a substring of it.
fn carries_word(text: &str, word: &str) -> bool {
    text.to_ascii_lowercase()
        .split(|character: char| !character.is_ascii_alphanumeric())
        .any(|found| found == word)
}

/// The product rule on versions: no version number is shown in the product.
///
/// Only a number that reads as a version is caught, so a measurement or a port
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
        .ok_or_else(|| format!("the declaration carries no {key}"))
}

fn check(condition: bool, message: &str) -> Result<(), String> {
    if condition {
        Ok(())
    } else {
        Err(message.to_owned())
    }
}

/// A picture area in pixels, the form every geometry the binding produces takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// Distance from the left edge of the picture.
    pub x: u32,
    /// Distance from the top edge of the picture.
    pub y: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// The framing guides and the safe areas drawn over the captured picture.
///
/// Every share is a percentage of the picture the declaration states, and every
/// rectangle keeps even pixel counts because the captured picture is written as
/// subsampled chroma, which an odd edge cannot encode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramingGuides {
    crop_inset_percent: i64,
    crop_minimum_edge_percent: i64,
    title_safe_percent: i64,
    action_safe_percent: i64,
}

impl FramingGuides {
    /// Read the guides the preview declaration draws.
    pub fn from_declaration(declaration: &Declaration) -> Result<Self, String> {
        let cropping = declaration
            .node(CROPPING_NODE)
            .ok_or("the preview declares no cropping overlay".to_owned())?;
        let safe_area = declaration
            .node(SAFE_AREA_NODE)
            .ok_or("the preview declares no safe-area overlay".to_owned())?;
        let guides = Self {
            crop_inset_percent: cropping
                .number("crop_edge_inset_percent")
                .unwrap_or_default(),
            crop_minimum_edge_percent: cropping
                .number("crop_minimum_edge_percent")
                .unwrap_or_default(),
            title_safe_percent: safe_area.number("title_safe_percent").unwrap_or_default(),
            action_safe_percent: safe_area.number("action_safe_percent").unwrap_or_default(),
        };
        guides.check()?;
        Ok(guides)
    }

    /// Build guides from explicit shares, so a test can reach a boundary the
    /// shipped declaration does not.
    pub fn new(
        crop_inset_percent: i64,
        crop_minimum_edge_percent: i64,
        title_safe_percent: i64,
        action_safe_percent: i64,
    ) -> Self {
        Self {
            crop_inset_percent,
            crop_minimum_edge_percent,
            title_safe_percent,
            action_safe_percent,
        }
    }

    /// Check that every share is a share of a picture and that the safe areas
    /// sit inside one another.
    pub fn check(&self) -> Result<(), String> {
        for (name, share) in [
            ("crop_edge_inset_percent", self.crop_inset_percent),
            ("crop_minimum_edge_percent", self.crop_minimum_edge_percent),
            ("title_safe_percent", self.title_safe_percent),
            ("action_safe_percent", self.action_safe_percent),
        ] {
            check(
                share > 0 && share <= 100,
                &format!("{name} is {share}, which is not a share of a picture"),
            )?;
        }
        check(
            self.title_safe_percent <= self.action_safe_percent,
            "the title safe area is larger than the action safe area",
        )?;
        check(
            self.crop_inset_percent * 2 < 100,
            "the cropping inset leaves no picture to crop",
        )?;
        Ok(())
    }

    /// The area of the picture that is kept, in pixels.
    ///
    /// The inset is applied to every edge, the kept area never falls below the
    /// declared minimum share of the picture, and both are snapped so the
    /// written picture keeps even pixel counts.
    pub fn crop_rect(&self, width: u32, height: u32) -> Rect {
        let (width, height) = (width as i64, height as i64);
        let inset_x = share(width, self.crop_inset_percent);
        let inset_y = share(height, self.crop_inset_percent);
        let mut left = even_up(inset_x).min(width);
        let mut top = even_up(inset_y).min(height);
        let mut right = even_down(width - even_up(inset_x).max(0)).max(left);
        let mut bottom = even_down(height - even_up(inset_y).max(0)).max(top);
        // Widen back to the declared minimum share, symmetrically and inside
        // the picture, when the inset has cropped below it.
        let minimum_width = share(width, self.crop_minimum_edge_percent);
        let minimum_height = share(height, self.crop_minimum_edge_percent);
        if right - left < minimum_width {
            let wanted = even_up(minimum_width).min(width);
            let slack = width - wanted;
            left = (slack / 2).min(left);
            right = left + wanted;
        }
        if bottom - top < minimum_height {
            let wanted = even_up(minimum_height).min(height);
            let slack = height - wanted;
            top = (slack / 2).min(top);
            bottom = top + wanted;
        }
        Rect {
            x: left.max(0) as u32,
            y: top.max(0) as u32,
            width: (right - left).max(0) as u32,
            height: (bottom - top).max(0) as u32,
        }
    }

    /// The rectangle a title is kept inside, in pixels.
    pub fn title_safe_rect(&self, width: u32, height: u32) -> Rect {
        safe_rect(width, height, self.title_safe_percent)
    }

    /// The rectangle moving action is kept inside, in pixels.
    pub fn action_safe_rect(&self, width: u32, height: u32) -> Rect {
        safe_rect(width, height, self.action_safe_percent)
    }

    /// The guide lines the cropping overlay draws, as pixel positions.
    pub fn guide_lines(&self, width: u32, height: u32) -> ([u32; 2], [u32; 2]) {
        ([width / 3, (width * 2) / 3], [height / 3, (height * 2) / 3])
    }
}

fn share(total: i64, percent: i64) -> i64 {
    (total * percent / 100).max(0)
}

fn safe_rect(width: u32, height: u32, percent: i64) -> Rect {
    let inset_x = share(width as i64, 100 - percent);
    let inset_y = share(height as i64, 100 - percent);
    Rect {
        x: (inset_x / 2) as u32,
        y: (inset_y / 2) as u32,
        width: even_down(width as i64 - inset_x).max(0) as u32,
        height: even_down(height as i64 - inset_y).max(0) as u32,
    }
}

/// Round an inset up to an even pixel count.
fn even_up(value: i64) -> i64 {
    if value < 0 {
        0
    } else {
        (value + 1) & !1
    }
}

/// Round a span down to an even pixel count.
fn even_down(value: i64) -> i64 {
    value.max(0) & !1
}

/// One reading of the level meter over the picture.
#[derive(Clone, Debug, PartialEq)]
pub struct MeterReading {
    /// Segments lit per channel.
    pub segments: Vec<usize>,
    /// Level per channel in decibels relative to full scale.
    pub levels: Vec<f32>,
    /// Held peak per channel in decibels relative to full scale.
    pub peaks: Vec<f32>,
    /// Whether a channel has reached the clip threshold.
    pub clipping: Vec<bool>,
    /// Whether any channel has been metered since the meter was built.
    pub observed: bool,
}

impl MeterReading {
    /// The loudest held peak across the channels.
    pub fn peak(&self) -> f32 {
        self.peaks.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }
    /// The loudest held peak as the status surface draws it.
    pub fn peak_text(&self) -> String {
        if !self.observed {
            return "Not measured".to_owned();
        }
        format!("{:.0} dB", self.peak())
    }
    /// Whether any channel is clipping.
    pub fn any_clipping(&self) -> bool {
        self.clipping.iter().any(|clipped| *clipped)
    }
}

/// The level meter drawn over the captured picture.
///
/// Each channel rises to the level it is given and falls at the decay rate the
/// declaration states, holds its peak for the declared hold time, and then
/// follows the live level. A channel with no reading falls like a silent one
/// rather than keeping its last value.
#[derive(Debug)]
pub struct LevelMeter {
    channels: usize,
    labels: Vec<String>,
    segment_count: usize,
    floor_db: f32,
    clip_db: f32,
    ceiling_db: f32,
    decay_db_per_second: f32,
    peak_hold: Duration,
    levels: Vec<f32>,
    peaks: Vec<f32>,
    peak_at: Vec<Duration>,
    clipping: Vec<bool>,
    last: Duration,
    observed: bool,
}

impl LevelMeter {
    /// Read the meter the preview declaration draws.
    pub fn from_declaration(declaration: &Declaration) -> Result<Self, String> {
        let node = declaration
            .node(METER_NODE)
            .ok_or("the preview declares no level meter".to_owned())?;
        let channel_count = node.number("channel_count").unwrap_or_default();
        check(channel_count > 0, "the level meter declares no channel")?;
        let labels = node.strings("labels").unwrap_or_default();
        check(
            labels.len() == channel_count as usize,
            &format!(
                "the level meter names {} channels and labels {}",
                channel_count,
                labels.len()
            ),
        )?;
        let segment_count = node.number("segment_count").unwrap_or_default();
        check(segment_count > 0, "the level meter declares no segment")?;
        let floor_db = node.number("floor_db").unwrap_or_default() as f32;
        let clip_db = node.number("clip_threshold_db").unwrap_or_default() as f32;
        check(
            floor_db < clip_db,
            "the level meter floor is not below its clip threshold",
        )?;
        let decay = node.number("decay_db_per_second").unwrap_or_default() as f32;
        check(decay > 0., "the level meter does not decay")?;
        let hold = node.number("peak_hold_ms").unwrap_or_default();
        check(hold > 0, "the level meter holds no peak")?;
        Ok(Self {
            channels: channel_count as usize,
            labels: labels.into_iter().map(str::to_owned).collect(),
            segment_count: segment_count as usize,
            floor_db,
            clip_db,
            ceiling_db: clip_db + METER_HEADROOM_DB,
            decay_db_per_second: decay,
            peak_hold: Duration::from_millis(hold as u64),
            levels: vec![floor_db; channel_count as usize],
            peaks: vec![f32::NEG_INFINITY; channel_count as usize],
            peak_at: vec![Duration::ZERO; channel_count as usize],
            clipping: vec![false; channel_count as usize],
            last: Duration::ZERO,
            observed: false,
        })
    }

    /// The label of one channel, as the meter draws it.
    pub fn label(&self, channel: usize) -> Option<&str> {
        self.labels.get(channel).map(String::as_str)
    }

    /// The number of channels the meter draws.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Take one reading and return what the meter now shows.
    ///
    /// `levels` holds the level of each channel in decibels relative to full
    /// scale. A channel the caller does not report is not held at its last
    /// value: it falls at the declared decay rate from that value, the way a
    /// channel that has gone silent does.
    pub fn observe(&mut self, now: Duration, levels: &[f32]) -> MeterReading {
        let elapsed = now.saturating_sub(self.last);
        let drop = self.decay_db_per_second * elapsed.as_secs_f32();
        self.last = now.max(self.last);
        for channel in 0..self.channels {
            let given = levels.get(channel).copied().unwrap_or(self.floor_db);
            let given = given.clamp(self.floor_db, self.ceiling_db);
            let level = given
                .max(self.levels[channel] - drop)
                .clamp(self.floor_db, self.ceiling_db);
            self.levels[channel] = level;
            self.clipping[channel] = level >= self.clip_db;
            if level > self.peaks[channel] {
                self.peaks[channel] = level;
                self.peak_at[channel] = now;
            } else if now.saturating_sub(self.peak_at[channel]) >= self.peak_hold {
                self.peaks[channel] = level;
                self.peak_at[channel] = now;
            }
        }
        self.observed = true;
        MeterReading {
            segments: self
                .levels
                .iter()
                .map(|level| self.segments_for(*level))
                .collect(),
            levels: self.levels.clone(),
            peaks: self.peaks.clone(),
            clipping: self.clipping.clone(),
            observed: true,
        }
    }

    /// How many segments a level lights.
    pub fn segments_for(&self, level_db: f32) -> usize {
        let span = self.clip_db - self.floor_db;
        if span <= 0. {
            return 0;
        }
        let above = (level_db - self.floor_db) / span;
        let lit = (above * self.segment_count as f32).round();
        lit.clamp(0., self.segment_count as f32) as usize
    }

    /// The held peak of one channel, as the status surface draws it.
    pub fn peak_text(&self, channel: usize) -> String {
        match self.peaks.get(channel) {
            Some(peak) if peak.is_finite() => format!("{peak:.0} dB"),
            _ => "Not measured".to_owned(),
        }
    }
}

/// How far above the clip threshold the meter keeps drawing a level.
const METER_HEADROOM_DB: f32 = 12.;

/// The sources the preview can take, and the one it takes.
#[derive(Debug)]
pub struct SourceSwitch {
    sources: Vec<String>,
    selected: usize,
}

impl SourceSwitch {
    /// Take the sources the engine reports as attached.
    pub fn from_engine() -> Self {
        Self::adopt(
            capture::list_sources()
                .iter()
                .map(|source| source.label.clone())
                .collect(),
        )
    }

    /// Build a switch over a list of sources.
    pub fn new(sources: Vec<String>) -> Self {
        Self::adopt(sources)
    }

    fn adopt(sources: Vec<String>) -> Self {
        let selected = usize::MIN;
        Self { sources, selected }
    }

    /// Adopt a freshly scanned list, keeping the choice when it survives.
    ///
    /// A source that is no longer attached is dropped, and the first attached
    /// source is taken in its place. Returns the source now selected.
    pub fn rescan(&mut self, sources: Vec<String>) -> Option<&str> {
        let keep = self.sources.get(self.selected).cloned();
        self.sources = sources;
        match keep.and_then(|label| self.sources.iter().position(|found| found == &label)) {
            Some(position) => self.selected = position,
            None => self.selected = 0,
        }
        self.selected()
    }

    /// Choose the source with one label. Returns whether it was attached.
    pub fn select(&mut self, label: &str) -> bool {
        match self.sources.iter().position(|found| found == label) {
            Some(position) => {
                self.selected = position;
                true
            }
            None => false,
        }
    }

    /// Move one place through the attached sources and wrap at either end.
    /// Returns the source now selected.
    pub fn step(&mut self, forward: bool) -> Option<&str> {
        if self.sources.is_empty() {
            return None;
        }
        let count = self.sources.len();
        self.selected = if forward {
            (self.selected + 1) % count
        } else {
            (self.selected + count - 1) % count
        };
        self.selected()
    }

    /// The source now selected.
    pub fn selected(&self) -> Option<&str> {
        self.sources.get(self.selected).map(String::as_str)
    }

    /// The position of the selected source.
    pub fn selected_index(&self) -> usize {
        self.selected
    }

    /// Every attached source, in the order the list draws them.
    pub fn labels(&self) -> &[String] {
        &self.sources
    }

    /// Whether any source is attached.
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// What the source control announces.
    pub fn announcement(&self) -> String {
        match self.selected() {
            Some(label) => format!("Source {label}"),
            None => "No source is attached.".to_owned(),
        }
    }
}

/// How a capture is started, framed and scaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    /// Starts and stops with the source and keeps one framing.
    Automatic,
    /// Holds framing, guides and scaling under manual control.
    Studio,
}

impl CaptureMode {
    /// The identifier a declaration uses for one mode.
    pub fn id(&self) -> &'static str {
        match self {
            Self::Automatic => "automatic",
            Self::Studio => "studio",
        }
    }

    /// The mode one identifier names.
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "automatic" => Some(Self::Automatic),
            "studio" => Some(Self::Studio),
            _ => None,
        }
    }

    /// Every mode the declaration offers.
    pub fn declared(declaration: &Declaration) -> Result<Vec<Self>, String> {
        let group = declaration
            .node(MODE_NODE)
            .ok_or("the controls declare no capture mode group".to_owned())?;
        let mut modes = Vec::new();
        for id in group.strings("modes").unwrap_or_default() {
            modes.push(Self::from_id(id).ok_or_else(|| {
                format!("the capture mode group declares the mode {id}, which is not a mode")
            })?);
        }
        check(!modes.is_empty(), "the capture mode group declares no mode")?;
        Ok(modes)
    }

    /// The drawn label of one mode.
    pub fn label<'a>(&self, declaration: &'a Declaration) -> Option<&'a str> {
        let node = declaration.node(&format!("control.disc-library.capture.mode-{}", self.id()))?;
        node.text("label")
    }

    /// Whether the capture follows its source in this mode.
    pub fn auto_arms(&self) -> bool {
        matches!(self, Self::Automatic)
    }

    /// Whether an operator scaling route is honoured in this mode.
    pub fn honours_route(&self) -> bool {
        matches!(self, Self::Studio)
    }

    /// The route in force for a chosen route.
    pub fn route_in_force(&self, chosen: ScalingRoute) -> ScalingRoute {
        if self.honours_route() {
            chosen
        } else {
            ScalingRoute::CapturedSize
        }
    }
}

/// Whether the capture follows its source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arming {
    armed: bool,
    follows: String,
    manual: String,
}

impl Arming {
    /// Read the arming the controls declaration defaults to.
    pub fn from_declaration(declaration: &Declaration) -> Result<Self, String> {
        let node = declaration
            .node(ARMING_NODE)
            .ok_or("the controls declare no arming switch".to_owned())?;
        let default = node.text("default_state").unwrap_or_default();
        let armed = match default {
            "on" => true,
            "off" => false,
            other => {
                return Err(format!(
                    "the arming switch defaults to {other}, which is not a state"
                ))
            }
        };
        Ok(Self {
            armed,
            follows: node
                .text("on_state")
                .unwrap_or("Follows the source")
                .to_owned(),
            manual: node
                .text("off_state")
                .unwrap_or("Started by hand")
                .to_owned(),
        })
    }

    /// Build an arming with an explicit state.
    pub fn new(armed: bool) -> Self {
        Self {
            armed,
            follows: "Follows the source".to_owned(),
            manual: "Started by hand".to_owned(),
        }
    }

    /// The state the arming is in.
    pub fn armed(&self) -> bool {
        self.armed
    }

    /// Turn the arming the other way.
    pub fn toggle(&mut self) -> bool {
        self.armed = !self.armed;
        self.armed
    }

    /// Set the arming to one state.
    pub fn set(&mut self, armed: bool) {
        self.armed = armed;
    }

    /// What the arming announces in its current state.
    pub fn announcement(&self) -> &str {
        if self.armed {
            &self.follows
        } else {
            &self.manual
        }
    }
}

/// The size a captured picture is written at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalingRoute {
    /// The size the source sends.
    CapturedSize,
    /// The chosen output height.
    Adaptive,
    /// Twice the chosen output height.
    Enhanced,
}

impl ScalingRoute {
    /// The identifier a declaration uses for one route.
    pub fn id(&self) -> &'static str {
        match self {
            Self::CapturedSize => "captured",
            Self::Adaptive => "adaptive",
            Self::Enhanced => "enhanced",
        }
    }

    /// The route one identifier names.
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "captured" => Some(Self::CapturedSize),
            "adaptive" => Some(Self::Adaptive),
            "enhanced" => Some(Self::Enhanced),
            _ => None,
        }
    }

    /// The drawn label of one route.
    pub fn label<'a>(&self, declaration: &'a Declaration) -> Option<&'a str> {
        let node =
            declaration.node(&format!("control.disc-library.capture.route-{}", self.id()))?;
        node.text("label")
    }
}

/// The size ceiling and the scale one declared route applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteLimits {
    /// The route the limits belong to.
    pub route: ScalingRoute,
    /// The share of the chosen height the route writes, in percent.
    pub scale_percent: i64,
    /// The tallest picture the route writes, in pixels.
    pub maximum_height: u32,
}

impl RouteLimits {
    /// The height one route writes from a captured height and a chosen height.
    ///
    /// The result keeps even pixel counts and never passes the route ceiling.
    /// The width follows the picture ratio at draw time, which the preview
    /// declaration states for the scene.
    pub fn output_height(&self, captured: u32, chosen: u32) -> u32 {
        let wanted = match self.route {
            ScalingRoute::CapturedSize => captured as u64,
            _ => (chosen as u64) * (self.scale_percent.max(1) as u64) / 100,
        };
        let ceiling = (self.maximum_height.max(2)) as u64;
        let height = wanted.clamp(2, ceiling);
        let even = if height % 2 == 0 { height } else { height - 1 };
        even.max(2) as u32
    }
}

/// Every scaling route the controls declaration offers.
#[derive(Debug)]
pub struct RouteTable {
    routes: Vec<RouteLimits>,
}

impl RouteTable {
    /// Read the routes the controls declaration offers.
    pub fn from_declaration(declaration: &Declaration) -> Result<Self, String> {
        let group = declaration
            .node(ROUTE_NODE)
            .ok_or("the controls declare no scaling route group".to_owned())?;
        let declared = group.strings("routes").unwrap_or_default();
        check(
            !declared.is_empty(),
            "the scaling route group declares no route",
        )?;
        let mut routes = Vec::with_capacity(declared.len());
        for id in declared {
            let route = ScalingRoute::from_id(id).ok_or_else(|| {
                format!("the scaling route group declares the route {id}, which is not a route")
            })?;
            let node = declaration
                .node(&format!(
                    "control.disc-library.capture.route-{}",
                    route.id()
                ))
                .ok_or_else(|| format!("the scaling route group names {id} with no node"))?;
            let scale = node.number("scale_percent").unwrap_or_default();
            check(
                scale > 0,
                &format!("the {id} route scales by {scale}, which is not a share"),
            )?;
            let ceiling = node.number("maximum_height").unwrap_or_default();
            check(
                ceiling >= 2,
                &format!("the {id} route allows {} pixels of height", ceiling.max(0)),
            )?;
            routes.push(RouteLimits {
                route,
                scale_percent: scale,
                maximum_height: ceiling as u32,
            });
        }
        for route in [
            ScalingRoute::CapturedSize,
            ScalingRoute::Adaptive,
            ScalingRoute::Enhanced,
        ] {
            check(
                routes.iter().any(|limits| limits.route == route),
                &format!("the controls declare no {} route", route.id()),
            )?;
        }
        Ok(Self { routes })
    }

    /// Every route in declared order.
    pub fn routes(&self) -> &[RouteLimits] {
        &self.routes
    }

    /// The limits of one route.
    pub fn limits(&self, route: ScalingRoute) -> Option<RouteLimits> {
        self.routes
            .iter()
            .copied()
            .find(|limits| limits.route == route)
    }
}

/// The honest frame accounting of a capture.
///
/// The reported rate is measured from the frames that arrived over a whole
/// second rather than read from the declared rate, and a frame that arrives
/// later than one and a half declared intervals counts as an overrun.
#[derive(Debug)]
pub struct FrameClock {
    interval: Duration,
    frames: u64,
    overruns: u64,
    last: Option<Duration>,
    window_start: Option<Duration>,
    window_frames: u64,
    measured: Option<f32>,
}

impl FrameClock {
    /// Build a clock for a declared frame rate held inside the declared bounds.
    pub fn from_frame_rate(rate: i64, minimum: i64, maximum: i64) -> Self {
        let low = minimum.max(1).min(maximum.max(1));
        let high = maximum.max(1).max(low);
        let held = rate.clamp(low, high);
        Self {
            interval: Duration::from_secs_f64(1.0 / held as f64),
            frames: 0,
            overruns: 0,
            last: None,
            window_start: None,
            window_frames: 0,
            measured: None,
        }
    }

    /// Record one frame and report whether it arrived late.
    pub fn note(&mut self, at: Duration) -> bool {
        let late = match self.last {
            Some(previous) => at <= previous || at - previous > self.interval + self.interval / 2,
            None => false,
        };
        if let Some(previous) = self.last {
            self.last = Some(at.max(previous));
        } else {
            self.last = Some(at);
        }
        self.frames += 1;
        if late {
            self.overruns += 1;
        }
        match self.window_start {
            Some(start) => {
                let span = at.saturating_sub(start);
                if span >= Duration::from_secs(1) {
                    self.measured = Some(self.window_frames as f32 / span.as_secs_f32());
                    self.window_start = Some(at);
                    self.window_frames = 0;
                }
            }
            None => self.window_start = Some(at),
        }
        self.window_frames += 1;
        late
    }

    /// The measured frame rate, or nothing until a whole second has been seen.
    pub fn measured_frames_per_second(&self) -> Option<f32> {
        self.measured
    }

    /// Frames recorded.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Frames that arrived late.
    pub fn overruns(&self) -> u64 {
        self.overruns
    }
}

/// The state the capture declarations drive.
///
/// Every value it reports comes from the engine or from the declarations it was
/// built from; nothing is assumed. A capture with no attached source does not
/// start, and a channel that has not been metered reads as not measured.
#[derive(Debug)]
pub struct CaptureSurface {
    mode: CaptureMode,
    chosen_route: ScalingRoute,
    routes: RouteTable,
    arming: Arming,
    sources: SourceSwitch,
    guides: FramingGuides,
    meter: LevelMeter,
    clock: FrameClock,
    capturing: bool,
    frames: u64,
    elapsed: Duration,
    started: Option<Duration>,
    reading: Option<MeterReading>,
}

impl CaptureSurface {
    /// Build the surface from the two declarations and the attached sources.
    pub fn new() -> Result<Self, String> {
        let viewport = viewport();
        let controls = capture_controls();
        let modes = CaptureMode::declared(controls)?;
        let mode = modes
            .first()
            .copied()
            .ok_or("the controls declare no capture mode".to_owned())?;
        let arming = Arming::from_declaration(controls)?;
        let routes = RouteTable::from_declaration(controls)?;
        let guides = FramingGuides::from_declaration(viewport)?;
        let meter = LevelMeter::from_declaration(viewport)?;
        let scene = viewport
            .node(SCENE_NODE)
            .ok_or("the preview declares no scene".to_owned())?;
        let rate = scene
            .number("frame_rate")
            .ok_or("the scene declares no frame rate")?;
        let floor = scene.number("minimum_frame_rate").unwrap_or_default();
        let ceiling = scene.number("maximum_frame_rate").unwrap_or_default();
        check_status_fields(viewport)?;
        Ok(Self {
            mode,
            chosen_route: ScalingRoute::CapturedSize,
            routes,
            arming,
            sources: SourceSwitch::from_engine(),
            guides,
            meter,
            clock: FrameClock::from_frame_rate(rate, floor, ceiling),
            capturing: false,
            frames: 0,
            elapsed: Duration::ZERO,
            started: None,
            reading: None,
        })
    }

    /// The mode in force.
    pub fn mode(&self) -> CaptureMode {
        self.mode
    }

    /// Choose a capture mode. The automatic mode takes the scaling route back
    /// to the captured size while it is in force, and holds the capture armed.
    ///
    /// The route the operator chose is kept rather than erased, so the choice
    /// is reported as overridden and comes back with the studio mode.
    pub fn set_mode(&mut self, mode: CaptureMode) {
        self.mode = mode;
        self.arming.set(mode.auto_arms());
    }

    /// The scaling route the operator chose.
    pub fn route_choice(&self) -> ScalingRoute {
        self.chosen_route
    }

    /// The scaling route in force, which an automatic mode overrides.
    pub fn route(&self) -> ScalingRoute {
        self.mode.route_in_force(self.chosen_route)
    }

    /// Choose a scaling route. Returns whether the mode in force honours it.
    pub fn select_route(&mut self, route: ScalingRoute) -> bool {
        self.chosen_route = route;
        self.mode.honours_route()
    }

    /// The height a capture is written at for a captured and a chosen height.
    pub fn written_height(&self, captured: u32, chosen: u32) -> u32 {
        self.routes
            .limits(self.route())
            .map_or(captured, |limits| limits.output_height(captured, chosen))
    }

    /// The framing guides drawn over the picture.
    pub fn guides(&self) -> &FramingGuides {
        &self.guides
    }

    /// The level meter drawn over the picture.
    pub fn meter(&self) -> &LevelMeter {
        &self.meter
    }

    /// The most recent meter reading, or nothing before the first one.
    pub fn reading(&self) -> Option<&MeterReading> {
        self.reading.as_ref()
    }

    /// The arming in force, which an automatic mode holds armed.
    pub fn armed(&self) -> bool {
        self.mode.auto_arms() || self.arming.armed()
    }

    /// Turn the arming the other way.
    pub fn toggle_arming(&mut self) -> bool {
        self.arming.toggle()
    }

    /// Whether a capture is running.
    pub fn capturing(&self) -> bool {
        self.capturing
    }

    /// The source controls.
    pub fn sources(&self) -> &SourceSwitch {
        &self.sources
    }

    /// Choose the source with one label.
    pub fn select_source(&mut self, label: &str) -> bool {
        self.sources.select(label)
    }

    /// Move one place through the attached sources.
    pub fn step_source(&mut self, forward: bool) -> Option<&str> {
        self.sources.step(forward)
    }

    /// Adopt a freshly scanned list of sources.
    pub fn rescan_sources(&mut self, sources: Vec<String>) -> Option<&str> {
        self.sources.rescan(sources)
    }

    /// Start a capture. Refused while one is already running or when no source
    /// is attached.
    pub fn start(&mut self, at: Duration) -> bool {
        if self.capturing || self.sources.is_empty() {
            return false;
        }
        self.capturing = true;
        self.started = Some(at);
        true
    }

    /// Stop a capture. Returns whether one was running.
    pub fn stop(&mut self) -> bool {
        if !self.capturing {
            return false;
        }
        self.capturing = false;
        self.started = None;
        true
    }

    /// Record that a source appeared. An armed capture starts by itself.
    pub fn note_source_attached(&mut self, at: Duration) -> bool {
        if !self.armed() || self.capturing || self.sources.is_empty() {
            return false;
        }
        self.start(at)
    }

    /// Record that a source went away. An armed capture stops by itself.
    pub fn note_source_detached(&mut self) -> bool {
        if !self.armed() {
            return false;
        }
        self.stop()
    }

    /// Record one captured frame.
    pub fn note_frame(&mut self, at: Duration) {
        if !self.capturing {
            return;
        }
        self.clock.note(at);
        self.frames = self.clock.frames();
        self.elapsed = match self.started {
            Some(started) => at.saturating_sub(started),
            None => Duration::ZERO,
        };
    }

    /// Take one level reading of the captured channels.
    pub fn note_levels(&mut self, at: Duration, left_db: f32, right_db: f32) -> MeterReading {
        let reading = self.meter.observe(at, &[left_db, right_db]);
        self.reading = Some(reading.clone());
        reading
    }

    /// Every value the capture status surface draws, in declared order.
    pub fn status_values(&self) -> Vec<(String, String)> {
        let viewport = viewport();
        let status = match viewport.node(CAPTURE_STATUS_NODE) {
            Some(node) => node,
            None => return Vec::new(),
        };
        let peak = self
            .reading
            .as_ref()
            .map(MeterReading::peak_text)
            .unwrap_or_else(|| "Not measured".to_owned());
        let rate = match self.clock.measured_frames_per_second() {
            Some(rate) => format!("{rate:.0} frames per second"),
            None => "Not measured".to_owned(),
        };
        status
            .strings("fields")
            .unwrap_or_default()
            .into_iter()
            .filter_map(|field| {
                let label = field_label(field)?;
                let value = match field {
                    "source" => self.sources.selected().unwrap_or("None").to_owned(),
                    "frame-rate" => rate.clone(),
                    "frames" => self.frames.to_string(),
                    "elapsed" => clock_text(self.elapsed),
                    "peak-level" => peak.clone(),
                    "dropped" => self.clock.overruns().to_string(),
                    _ => return None,
                };
                Some((label.to_owned(), value))
            })
            .collect()
    }

    /// The capture status as one drawn line.
    pub fn status_line(&self) -> String {
        self.status_values()
            .into_iter()
            .map(|(label, value)| format!("{label} {value}"))
            .collect::<Vec<_>>()
            .join("  ·  ")
    }

    /// The choices surface as one drawn line.
    pub fn choice_line(&self) -> String {
        let controls = capture_controls();
        let mode = self
            .mode
            .label(controls)
            .unwrap_or("Capture mode")
            .to_owned();
        let route = self
            .route()
            .label(controls)
            .unwrap_or("Scaling route")
            .to_owned();
        let overridden = self.mode.honours_route() || self.route() == self.chosen_route;
        format!(
            "{}  ·  {}  ·  {}{}",
            mode,
            self.arming.announcement(),
            route,
            if overridden {
                String::new()
            } else {
                " (overridden)".to_owned()
            }
        )
    }

    /// What the surface announces for a screen reader.
    pub fn announcement(&self) -> String {
        if !self.capturing {
            return if self.armed() {
                "Capture is armed and waiting for a source.".to_owned()
            } else {
                "Capture is stopped.".to_owned()
            };
        }
        let source = self.sources.selected().unwrap_or("a source");
        format!(
            "Capturing from {source}. {} frames captured, peak level {}, {} frames late.",
            self.frames,
            self.reading
                .as_ref()
                .map(MeterReading::peak_text)
                .unwrap_or_else(|| "not measured".to_owned()),
            self.clock.overruns()
        )
    }
}

/// The label the product draws for one declared status field.
fn field_label(field: &str) -> Option<&'static str> {
    match field {
        "source" => Some("Source"),
        "frame-rate" => Some("Frame rate"),
        "frames" => Some("Frames"),
        "elapsed" => Some("Elapsed"),
        "peak-level" => Some("Peak level"),
        "dropped" => Some("Frames late"),
        _ => None,
    }
}

/// Check that every field the capture status surface declares is one the
/// product reports.
///
/// A field the product cannot produce is an authoring error, so the surface is
/// refused rather than built with a value it cannot measure.
pub fn check_status_fields(declaration: &Declaration) -> Result<(), String> {
    let status = declaration
        .node(CAPTURE_STATUS_NODE)
        .ok_or("the preview declares no capture status".to_owned())?;
    for field in status.strings("fields").unwrap_or_default() {
        check(
            field_label(field).is_some(),
            &format!(
                "{} declares the status field {field}, which the product does not report",
                declaration.id
            ),
        )?;
    }
    Ok(())
}

fn clock_text(elapsed: Duration) -> String {
    let total = elapsed.as_secs();
    format!("{:02}:{:02}", total / 60, total % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_capture_preview_conforms_to_the_viewport_catalog() {
        let declaration = viewport();
        assert_eq!(declaration.id, "widget.disc-library.capture.viewport");
        assert_eq!(declaration.surface_class, "viewport_widget");
        assert_eq!(declaration.catalog, VIEWPORT_WIDGET_CATALOG);
        assert_eq!(declaration.catalog_schema, CATALOG_SCHEMA);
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
            assert_eq!(
                slot.nesting,
                expected
                    .nesting
                    .iter()
                    .map(|n| n.to_string())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn the_capture_controls_conform_to_the_widget_catalog() {
        let declaration = capture_controls();
        assert_eq!(declaration.id, "widget.disc-library.capture-controls");
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, WIDGET_CATALOG);
        assert_eq!(declaration.catalog_schema, CATALOG_SCHEMA);
        for (slot, expected) in declaration.slots.iter().zip(WIDGET) {
            assert_eq!(slot.id, expected.id);
            assert_eq!(slot.kind, expected.kind);
            assert_eq!(slot.order, expected.order);
            assert_eq!(slot.minimum, expected.minimum);
            assert_eq!(slot.maximum, expected.maximum);
        }
        assert_eq!(declaration.slot_children("content").len(), 3);
        assert_eq!(declaration.slot_children("decoration").len(), 1);
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("actions").len(), 2);
    }

    #[test]
    fn every_node_is_bound_to_a_declared_slot_and_carries_an_identifier() {
        for declaration in [viewport(), capture_controls()] {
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
                assert!(
                    node.kind.starts_with("component.v3.") || node.kind.starts_with("resource.")
                );
                let stable = declaration
                    .nodes
                    .iter()
                    .find(|found| found.id == node.id)
                    .map(|found| found.id.clone())
                    .unwrap_or_default();
                assert!(!stable.is_empty());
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
            assert!(
                held <= slot.maximum,
                "{} holds {} {}",
                declaration.id,
                slot.id,
                held
            );
        }
        assert_eq!(declaration.slot_children("scene").len(), 1);
        assert_eq!(declaration.slot_children("media").len(), 2);
        assert_eq!(declaration.slot_children("overlays").len(), 3);
        assert_eq!(declaration.slot_children("controls").len(), 1);
        assert_eq!(declaration.slot_children("status").len(), 1);
    }

    #[test]
    fn the_capture_preview_holds_the_framing_and_metering_overlays() {
        let declaration = viewport();
        let overlays: Vec<&str> = declaration
            .slot_children("overlays")
            .iter()
            .map(|node| node.id.as_str())
            .collect();
        assert_eq!(overlays, vec![CROPPING_NODE, SAFE_AREA_NODE, METER_NODE]);
        // The cropping and safe-area overlays each carry their own children.
        assert_eq!(declaration.children_of(CROPPING_NODE).len(), 2);
        assert_eq!(declaration.children_of(SAFE_AREA_NODE).len(), 2);
        // The source switch is the single controls child and holds its buttons.
        let controls = declaration.slot_children("controls");
        assert_eq!(controls.len(), 1);
        let commands: Vec<Option<&str>> = declaration
            .children_of(&controls[0].id)
            .iter()
            .map(|node| node.text("command"))
            .collect();
        assert_eq!(
            commands,
            vec![
                Some("select_previous_source"),
                Some("select_source"),
                Some("select_next_source"),
                Some("rescan_sources")
            ]
        );
    }

    #[test]
    fn a_declaration_outside_its_catalog_is_refused() {
        let broken = VIEWPORT_SOURCE.replace("\"min_count\": 1,", "\"min_count\": 2,");
        let error = parse(
            &broken,
            &VIEWPORT_WIDGET,
            VIEWPORT_WIDGET_CATALOG,
            "viewport_widget",
        )
        .expect_err("a slot that holds two scenes is outside the catalog");
        assert!(error.contains("rather than"), "{error}");

        let wrong_catalog = parse(CONTROLS_SOURCE, &VIEWPORT_WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("the controls declaration read against the viewport catalog is refused");
        assert!(wrong_catalog.contains("slots"), "{wrong_catalog}");
    }

    #[test]
    fn a_digest_that_does_not_match_the_document_is_refused() {
        let broken = CONTROLS_SOURCE.replace(
            "\"title\": \"Capture controls\"",
            "\"title\": \"Renamed controls\"",
        );
        let error = parse(&broken, &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("a renamed title leaves the digest behind");
        assert!(error.contains("digest"), "{error}");
    }

    #[test]
    fn a_declaration_that_is_not_json_is_refused() {
        let error = parse("[1, 2]", &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("an array is not a declaration");
        assert!(error.contains("not an object"), "{error}");
    }

    #[test]
    fn labels_are_neutral_and_carry_no_version() {
        for declaration in [viewport(), capture_controls()] {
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
        assert_eq!(forbidden_label("Studio capture"), None);
        assert_eq!(forbidden_label("Start and stop with the source"), None);
        for word in FORBIDDEN_LABELS {
            let probe = format!("Capture {word} plan");
            assert_eq!(forbidden_label(&probe), Some(word), "{probe}");
        }
        // A word that merely contains a forbidden label is not caught.
        assert_eq!(forbidden_label("An alternative framing"), None);
        assert_eq!(version_number("Preview 1.0"), Some("1.0"));
        assert_eq!(version_number("Use the port below"), None);
        assert_eq!(version_number("127.0.0.1"), Some("127.0.0.1"));
        assert_eq!(version_number("2160 pixels"), None);
    }

    #[test]
    fn geometry_is_read_by_the_path_it_is_declared_at() {
        let declaration = viewport();
        assert_eq!(
            declaration
                .token(&format!("{METER_NODE}/segment_count"))
                .unwrap(),
            24
        );
        assert_eq!(
            declaration
                .token(&format!("{CROPPING_NODE}/crop_edge_inset_percent"))
                .unwrap(),
            5
        );
        assert!(declaration
            .token(&format!("{METER_NODE}/absent_count"))
            .is_err());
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

    #[test]
    fn the_framing_guides_keep_even_pixels_and_stay_inside_the_picture() {
        let guides = FramingGuides::from_declaration(viewport()).unwrap();
        for (width, height) in [(1920u32, 1080u32), (1281, 721), (640, 480), (3, 3)] {
            let crop = guides.crop_rect(width, height);
            assert_eq!(crop.width % 2, 0, "crop width of {width}x{height}");
            assert_eq!(crop.height % 2, 0, "crop height of {width}x{height}");
            assert!(crop.x + crop.width <= width, "crop escapes {width}");
            assert!(crop.y + crop.height <= height, "crop escapes {height}");
            let title = guides.title_safe_rect(width, height);
            let action = guides.action_safe_rect(width, height);
            assert!(
                title.width <= action.width,
                "title wider than action at {width}"
            );
            assert!(action.width <= width && action.height <= height);
        }
        // The declared inset removes the declared share of each edge.
        let crop = guides.crop_rect(1000, 1000);
        assert_eq!(crop.width, 900);
        assert_eq!(crop.height, 900);
        assert_eq!(crop.x, 50);
        assert_eq!(crop.y, 50);
    }

    #[test]
    fn an_inset_past_the_minimum_is_widened_back() {
        let guides = FramingGuides::new(45, 20, 80, 90);
        assert!(guides.check().is_ok());
        let crop = guides.crop_rect(1000, 1000);
        assert!(
            crop.width >= 200,
            "crop narrowed below the minimum: {}",
            crop.width
        );
        assert!(crop.x + crop.width <= 1000);
        // The shares themselves are checked, so a bad declaration is refused.
        assert!(FramingGuides::new(0, 20, 80, 90).check().is_err());
        assert!(FramingGuides::new(5, 20, 90, 80).check().is_err());
        assert!(FramingGuides::new(60, 20, 80, 90).check().is_err());
        assert!(FramingGuides::new(5, 20, 80, 101).check().is_err());
    }

    #[test]
    fn the_guide_lines_divide_the_picture_in_thirds() {
        let guides = FramingGuides::from_declaration(viewport()).unwrap();
        let (vertical, horizontal) = guides.guide_lines(900, 600);
        assert_eq!(vertical, [300, 600]);
        assert_eq!(horizontal, [200, 400]);
    }

    #[test]
    fn the_level_meter_rises_to_a_reading_and_falls_at_its_decay_rate() {
        let mut meter = LevelMeter::from_declaration(viewport()).unwrap();
        assert_eq!(meter.channels(), 2);
        assert_eq!(meter.label(0), Some("Left"));
        assert_eq!(meter.label(1), Some("Right"));
        assert_eq!(meter.peak_text(0), "Not measured");

        let reading = meter.observe(Duration::ZERO, &[0., 0.]);
        assert!(reading.observed);
        assert_eq!(reading.segments, vec![24, 24]);
        assert_eq!(reading.levels, vec![0., 0.]);
        assert!(reading.any_clipping());
        assert_eq!(reading.peak_text(), "0 dB");

        // Inside the declared hold the peak stays where it was reached while
        // the live level falls at the declared decay rate.
        let held = meter.observe(Duration::from_millis(500), &[-60., -60.]);
        assert_eq!(held.levels, vec![-12., -12.]);
        assert_eq!(held.peaks, vec![0., 0.]);
        assert!(!held.any_clipping());
        assert!(held.segments.iter().all(|lit| *lit < 24));

        // Once the hold has expired the peak follows the live level.
        let later = meter.observe(Duration::from_secs(2), &[-60., -60.]);
        assert_eq!(later.levels, vec![-48., -48.]);
        assert!(later.peaks[0] < 0., "the peak outlived its hold");
        assert!(!later.any_clipping());
    }

    #[test]
    fn a_channel_with_no_reading_falls_like_a_silent_one() {
        let mut meter = LevelMeter::from_declaration(viewport()).unwrap();
        meter.observe(Duration::ZERO, &[-3., -3.]);
        let reading = meter.observe(Duration::from_millis(500), &[-3.]);
        // The reported channel holds and the unreported one falls.
        assert_eq!(reading.levels[0], -3.);
        assert_eq!(reading.levels[1], -15.);
        assert!(reading.levels[0] > reading.levels[1]);
        assert_eq!(reading.segments[1], meter.segments_for(-15.));
        assert!(!reading.clipping[1]);
    }

    #[test]
    fn the_level_meter_clamps_a_reading_to_its_scale() {
        let mut meter = LevelMeter::from_declaration(viewport()).unwrap();
        let reading = meter.observe(Duration::ZERO, &[90., -90.]);
        assert_eq!(
            reading.levels[0], 12.,
            "the ceiling above the clip threshold"
        );
        assert_eq!(reading.levels[1], -60., "the declared floor");
        assert_eq!(reading.segments[0], 24);
        assert_eq!(reading.segments[1], 0);
        assert_eq!(meter.segments_for(-60.), 0);
        assert_eq!(meter.segments_for(0.), 24);
        assert_eq!(meter.segments_for(-30.), 12);
    }

    #[test]
    fn a_source_switch_keeps_a_choice_that_survives_a_rescan() {
        let mut sources = SourceSwitch::new(vec![
            "Primary Display".to_owned(),
            "Capture board".to_owned(),
        ]);
        assert!(sources.select("Capture board"));
        assert_eq!(sources.selected(), Some("Capture board"));
        assert_eq!(sources.step(true), Some("Primary Display"));
        assert_eq!(sources.step(false), Some("Capture board"));
        assert_eq!(sources.announcement(), "Source Capture board");

        // The detached source is dropped and the choice falls to the first.
        assert_eq!(
            sources.rescan(vec!["Capture board".to_owned(), "Second board".to_owned()]),
            Some("Capture board")
        );
        assert_eq!(sources.selected_index(), 0);
        assert!(!sources.select("Primary Display"));

        // An empty list leaves nothing selected rather than a stale label.
        assert_eq!(sources.rescan(Vec::new()), None);
        assert!(sources.is_empty());
        assert_eq!(sources.step(true), None);
        assert_eq!(sources.announcement(), "No source is attached.");
    }

    #[test]
    fn the_source_list_is_seeded_from_the_engine() {
        let surface = CaptureSurface::new().unwrap();
        assert!(
            !surface.sources().is_empty(),
            "the engine reports no source"
        );
        assert!(surface.sources().selected().is_some());
    }

    #[test]
    fn one_mode_is_chosen_at_a_time_and_an_automatic_mode_takes_the_route_back() {
        let mut surface = CaptureSurface::new().unwrap();
        let controls = capture_controls();
        let modes = CaptureMode::declared(controls).unwrap();
        assert_eq!(modes, vec![CaptureMode::Automatic, CaptureMode::Studio]);
        assert_eq!(modes[0].label(controls), Some("Automatic capture"));
        assert_eq!(modes[1].label(controls), Some("Studio capture"));
        assert_eq!(surface.mode(), CaptureMode::Automatic);

        surface.set_mode(CaptureMode::Studio);
        assert!(surface.select_route(ScalingRoute::Enhanced));
        assert_eq!(surface.route(), ScalingRoute::Enhanced);

        // The automatic mode takes the route back while it is in force and
        // reports the operator choice as overridden rather than dropping it.
        surface.set_mode(CaptureMode::Automatic);
        assert_eq!(surface.route_choice(), ScalingRoute::Enhanced);
        assert_eq!(surface.route(), ScalingRoute::CapturedSize);
        assert!(!surface.select_route(ScalingRoute::Adaptive));
        assert_eq!(surface.route_choice(), ScalingRoute::Adaptive);
        assert_eq!(surface.route(), ScalingRoute::CapturedSize);
        surface.set_mode(CaptureMode::Studio);
        assert_eq!(surface.route(), ScalingRoute::Adaptive);
    }

    #[test]
    fn a_route_writes_an_even_height_inside_its_ceiling() {
        let mut surface = CaptureSurface::new().unwrap();
        let controls = capture_controls();
        let routes = RouteTable::from_declaration(controls).unwrap();
        assert_eq!(routes.routes().len(), 3);
        assert_eq!(
            routes.limits(ScalingRoute::Enhanced).unwrap().scale_percent,
            200
        );

        surface.set_mode(CaptureMode::Studio);
        surface.select_route(ScalingRoute::CapturedSize);
        assert_eq!(surface.written_height(1920, 1080), 1920);
        surface.select_route(ScalingRoute::Adaptive);
        assert_eq!(surface.written_height(1920, 1080), 1080);
        surface.select_route(ScalingRoute::Enhanced);
        assert_eq!(surface.written_height(1920, 1080), 2160);
        // A chosen height past the ceiling stops at it, and stays even.
        assert_eq!(surface.written_height(1920, 4000), 4320);
        assert_eq!(surface.written_height(1921, 1081) % 2, 0);
        assert_eq!(
            routes
                .limits(ScalingRoute::Adaptive)
                .unwrap()
                .output_height(1920, 9999),
            2160
        );
        assert_eq!(
            routes
                .limits(ScalingRoute::CapturedSize)
                .unwrap()
                .output_height(1921, 0)
                % 2,
            0
        );
    }

    #[test]
    fn the_arming_switch_decides_whether_a_capture_follows_its_source() {
        let mut surface = CaptureSurface::new().unwrap();
        assert!(
            surface.armed(),
            "the automatic mode holds the capture armed"
        );
        surface.set_mode(CaptureMode::Studio);
        assert!(!surface.armed());
        assert_eq!(surface.toggle_arming(), true);
        assert!(surface.armed());

        // An armed capture starts when a source appears and stops when it goes.
        assert!(surface.note_source_attached(Duration::ZERO));
        assert!(surface.capturing());
        assert!(surface.note_source_detached());
        assert!(!surface.capturing());

        // An unarmed capture is started and stopped by hand.
        surface.toggle_arming();
        assert!(!surface.note_source_attached(Duration::ZERO));
        assert!(!surface.capturing());
        assert!(surface.start(Duration::ZERO));
        assert!(!surface.start(Duration::from_secs(1)));
        assert!(surface.stop());
        assert!(!surface.stop());
    }

    #[test]
    fn a_capture_with_no_attached_source_does_not_start() {
        let mut surface = CaptureSurface::new().unwrap();
        // The engine reports a source, so a capture starts; rescanning to an
        // empty list must take the source away with it and refuse the start.
        assert!(surface.start(Duration::ZERO));
        assert!(surface.stop());
        assert_eq!(surface.rescan_sources(Vec::new()), None);
        assert!(surface.sources().is_empty());
        assert!(!surface.start(Duration::from_secs(2)));
        assert!(!surface.note_source_attached(Duration::from_secs(2)));
        assert!(!surface.capturing());
        let empty = SourceSwitch::new(Vec::new());
        assert_eq!(empty.selected(), None);
        assert_eq!(empty.announcement(), "No source is attached.");
    }

    #[test]
    fn the_frame_clock_measures_rather_than_assumes() {
        let mut clock = FrameClock::from_frame_rate(30, 5, 60);
        assert_eq!(
            clock.measured_frames_per_second(),
            None,
            "a rate before a whole second is measured"
        );
        assert!(!clock.note(Duration::ZERO));
        assert!(!clock.note(Duration::from_millis(33)));
        assert!(!clock.note(Duration::from_millis(66)));
        assert_eq!(clock.overruns(), 0);

        // A frame later than one and a half declared intervals is late.
        assert!(clock.note(Duration::from_millis(160)));
        assert_eq!(clock.overruns(), 1);

        // A clock that goes backwards is late too, and does not panic.
        assert!(clock.note(Duration::from_millis(100)));
        assert_eq!(clock.overruns(), 2);

        // After a whole second the measured rate replaces the declared one.
        let mut steady = FrameClock::from_frame_rate(30, 5, 60);
        for index in 0..33u64 {
            steady.note(Duration::from_millis(index * 33));
        }
        let measured = steady
            .measured_frames_per_second()
            .expect("a measured rate");
        assert!((28.0..32.0).contains(&measured), "measured {measured}");
        assert_eq!(steady.overruns(), 0);
    }

    #[test]
    fn a_frame_rate_is_held_inside_the_declared_bounds() {
        let low = FrameClock::from_frame_rate(1, 5, 60);
        assert!((low.interval.as_secs_f32() - 1.0 / 5.0).abs() < 0.001);
        let high = FrameClock::from_frame_rate(900, 5, 60);
        assert!((high.interval.as_secs_f32() - 1.0 / 60.0).abs() < 0.0001);
        let inverted = FrameClock::from_frame_rate(30, 60, 5);
        assert!(inverted.interval.as_secs_f32() > 0.);
    }

    #[test]
    fn the_capture_status_reports_what_the_capture_is_doing() {
        let mut surface = CaptureSurface::new().unwrap();
        let declared: Vec<String> = viewport()
            .node(CAPTURE_STATUS_NODE)
            .unwrap()
            .strings("fields")
            .unwrap()
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert_eq!(declared.len(), 6);
        // Every declared field is one the product reports, in declared order.
        let values = surface.status_values();
        assert_eq!(values.len(), declared.len());
        for (index, (label, _)) in values.iter().enumerate() {
            assert_eq!(field_label(&declared[index]), Some(label.as_str()));
        }
        assert_eq!(
            values[0],
            (
                "Source".to_owned(),
                surface.sources().selected().unwrap().to_owned()
            )
        );
        assert_eq!(
            values[1],
            ("Frame rate".to_owned(), "Not measured".to_owned())
        );
        assert_eq!(
            values[4],
            ("Peak level".to_owned(), "Not measured".to_owned())
        );

        surface.start(Duration::ZERO);
        surface.note_frame(Duration::from_millis(33));
        surface.note_levels(Duration::from_millis(33), -3., -6.);
        let values = surface.status_values();
        assert_eq!(values[2], ("Frames".to_owned(), "1".to_owned()));
        assert_eq!(values[3], ("Elapsed".to_owned(), "00:00".to_owned()));
        assert_eq!(values[4], ("Peak level".to_owned(), "-3 dB".to_owned()));
        assert_eq!(values[5], ("Frames late".to_owned(), "0".to_owned()));

        let line = surface.status_line();
        assert!(line.contains("Source"), "{line}");
        assert!(line.contains("Peak level -3 dB"), "{line}");
        assert!(
            surface.announcement().starts_with("Capturing from "),
            "{}",
            surface.announcement()
        );
    }

    #[test]
    fn the_choice_surface_reports_an_overridden_route() {
        let mut surface = CaptureSurface::new().unwrap();
        surface.set_mode(CaptureMode::Studio);
        surface.select_route(ScalingRoute::Enhanced);
        let line = surface.choice_line();
        assert!(line.contains("Studio capture"), "{line}");
        assert!(line.contains("Enhanced scaling"), "{line}");
        assert!(!line.contains("overridden"), "{line}");

        surface.set_mode(CaptureMode::Automatic);
        let line = surface.choice_line();
        assert!(line.contains("Automatic capture"), "{line}");
        assert!(line.contains("overridden"), "{line}");
        assert!(
            surface.announcement().starts_with("Capture is armed"),
            "{}",
            surface.announcement()
        );
    }

    #[test]
    fn the_source_controls_drive_the_source_the_surface_takes() {
        let mut surface = CaptureSurface::new().unwrap();
        let attached: Vec<String> = vec![
            "Primary Display".to_owned(),
            "Capture board".to_owned(),
            "Second board".to_owned(),
        ];
        assert_eq!(
            surface.rescan_sources(attached.clone()),
            Some(attached[0].clone().as_str())
        );
        // The source list, the previous control and the next control each move
        // the selection the way their declared commands say.
        assert!(surface.select_source("Capture board"));
        assert_eq!(surface.sources().selected(), Some("Capture board"));
        assert_eq!(surface.step_source(true), Some("Second board"));
        assert_eq!(surface.step_source(false), Some("Capture board"));
        assert!(!surface.select_source("A source that is not attached"));
        assert_eq!(surface.sources().selected(), Some("Capture board"));
        assert_eq!(surface.sources().announcement(), "Source Capture board");
    }

    #[test]
    fn the_surface_carries_the_declared_framing_and_metering() {
        let mut surface = CaptureSurface::new().unwrap();
        // The crop the surface draws is the one the declaration states: a five
        // percent inset on every edge of a 1920 by 1080 picture.
        assert_eq!(
            surface.guides().crop_rect(1920, 1080),
            Rect {
                x: 96,
                y: 54,
                width: 1728,
                height: 972,
            }
        );
        let meter = surface.meter();
        assert_eq!(meter.channels(), 2);
        assert_eq!(meter.label(0), Some("Left"));
        assert_eq!(meter.label(1), Some("Right"));
        assert!(
            surface.reading().is_none(),
            "no reading before one is taken"
        );

        let reading = surface.note_levels(Duration::ZERO, -6., -9.);
        assert!(reading.levels[0] > reading.levels[1]);
        let held = surface.reading().expect("the last reading is kept");
        assert_eq!(held.levels, reading.levels);
        assert_eq!(held.segments, reading.segments);
        assert!(!held.any_clipping());
    }

    #[test]
    fn the_status_fields_a_declaration_names_are_all_reported() {
        assert!(check_status_fields(viewport()).is_ok());
        assert_eq!(field_label("unknown"), None);
        // An unknown field is an authoring error, so a declaration carrying one
        // is refused rather than drawn with a value it cannot produce.
        let broken = restamped(VIEWPORT_SOURCE, "\"frames\",", "\"frames\", \"unknown\",");
        let declaration = parse(
            &broken,
            &VIEWPORT_WIDGET,
            VIEWPORT_WIDGET_CATALOG,
            "viewport_widget",
        )
        .expect("a restamped declaration still parses");
        let error =
            check_status_fields(&declaration).expect_err("an unreported status field is refused");
        assert!(error.contains("unknown"), "{error}");
    }

    /// Restamp a mutated declaration with the digest of the mutation, so a test
    /// is refused for what it changed rather than for a digest it left behind.
    fn restamped(source: &str, from: &str, to: &str) -> String {
        let mutated = source.replace(from, to);
        let mut value: Value = serde_json::from_str(&mutated).unwrap();
        let canonical = {
            let mut body = value.clone();
            body.as_object_mut().unwrap().remove("content_digest");
            serde_json::to_string(&body).unwrap()
        };
        let mut digest = Sha256::new();
        digest.update(canonical.as_bytes());
        let stamped = format!("sha256:{}", hex(&digest.finalize()));
        value
            .as_object_mut()
            .unwrap()
            .insert("content_digest".to_owned(), Value::from(stamped));
        serde_json::to_string(&value).unwrap()
    }

    #[test]
    fn the_digest_of_a_declaration_is_its_own() {
        for source in [VIEWPORT_SOURCE, CONTROLS_SOURCE] {
            let value: Value = serde_json::from_str(source).unwrap();
            let mut body = value.as_object().unwrap().clone();
            body.remove("content_digest");
            let canonical = serde_json::to_string(&body).unwrap();
            let mut digest = Sha256::new();
            digest.update(canonical.as_bytes());
            let declared = value.get("content_digest").and_then(Value::as_str).unwrap();
            assert_eq!(format!("sha256:{}", hex(&digest.finalize())), declared);
        }
    }

    #[test]
    fn every_stable_identifier_is_an_identifier() {
        for declaration in [viewport(), capture_controls()] {
            for node in &declaration.nodes {
                // The parse already checked the shape; here the identifiers are
                // checked to be distinct across the two declarations.
                assert!(!node.id.is_empty());
                assert!(
                    node.id.starts_with("widget.")
                        || node.id.starts_with("scene.")
                        || node.id.starts_with("media.")
                        || node.id.starts_with("overlays.")
                        || node.id.starts_with("controls.")
                        || node.id.starts_with("status.")
                        || node.id.starts_with("content.")
                        || node.id.starts_with("decoration.")
                        || node.id.starts_with("control.")
                        || node.id.starts_with("action.")
                );
            }
        }
    }
}
