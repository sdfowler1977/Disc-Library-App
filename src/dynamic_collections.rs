//! Dynamic collections over the local media library catalog.
//!
//! A dynamic collection is a saved, nested AND/OR rule tree over catalog
//! fields (title, year, genre, duration, media type, folder, path and
//! size). Membership is recomputed from the local library catalog whenever
//! the catalog changes, so the collection always mirrors the library as it
//! is now. A dynamic collection can be frozen into a regular saved collection
//! or exported as a playlist. All state lives in the local store folder;
//! nothing leaves the machine and no account or telemetry is involved.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

pub type R<T> = Result<T, String>;

/// The operation name the CLI flag, RPC tool and settings registry share.
pub const OPERATION: &str = "dynamic_collections";

/// The actions the operation accepts.
pub const ACTIONS: [&str; 10] = [
    "status", "list", "describe", "create", "update", "delete", "refresh", "members", "convert",
    "export",
];

/// The catalog fields a rule may read.
pub const FIELDS: [&str; 8] = [
    "title",
    "year",
    "genre",
    "duration",
    "media_type",
    "folder",
    "path",
    "size",
];

/// The fields read as text.
pub const TEXT_FIELDS: [&str; 5] = ["title", "genre", "folder", "path", "media_type"];

/// The fields read as numbers.
pub const NUMERIC_FIELDS: [&str; 3] = ["year", "duration", "size"];

/// The comparisons a text field accepts. `contains` on `media_type` reads
/// its value as a comma-separated list and matches membership.
pub const TEXT_OPS: [&str; 6] = [
    "contains",
    "not_contains",
    "equals",
    "not_equals",
    "starts_with",
    "ends_with",
];

/// The comparisons a numeric field accepts.
pub const NUMERIC_OPS: [&str; 6] = [
    "equals",
    "not_equals",
    "before",
    "after",
    "at_least",
    "at_most",
];

/// The playlist formats an export can write.
pub const EXPORT_FORMATS: [&str; 3] = ["m3u", "pls", "json"];

const STORE_FILE: &str = "collections.json";
const EXPORT_DIR: &str = "exports";

/// One node of a dynamic collection's rule tree: an AND group, an OR group,
/// or a single condition over one catalog field.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Rule {
    /// Every child rule must match.
    All {
        /// The child rules.
        rules: Vec<Rule>,
    },
    /// At least one child rule must match.
    Any {
        /// The child rules.
        rules: Vec<Rule>,
    },
    /// One comparison over one catalog field.
    Condition {
        /// The catalog field the comparison reads.
        field: String,
        /// The comparison, from `TEXT_OPS` or `NUMERIC_OPS`.
        op: String,
        /// The value the field is compared against.
        value: String,
    },
}

/// One member of a collection: the catalog facts the membership was taken
/// from, so a saved collection keeps its contents readable without the
/// catalog.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Member {
    /// The path of the catalogued file.
    pub path: String,
    /// The title the file name states.
    pub title: String,
    /// Whether the entry is a movie or one episode of a show.
    pub media_type: String,
    /// The size of the file in bytes.
    pub size: u64,
}

/// The old on-disk spelling is accepted only while reading stored records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectionKind {
    #[serde(alias = "smart")]
    Dynamic,
    Saved,
}

/// Dynamic collections retain their rules and last computed membership.
/// Saved collections retain a frozen member list without rules.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Collection {
    /// The unique collection name.
    pub name: String,
    pub kind: CollectionKind,
    /// Only dynamic collections have a rule tree.
    pub rules: Option<Rule>,
    /// The members the collection last resolved to.
    pub members: Vec<Member>,
    /// When the collection was created, in milliseconds since the epoch.
    pub created_ms: u64,
    /// When the collection was last edited, in milliseconds since the epoch.
    pub updated_ms: u64,
    /// When membership was last computed, in milliseconds since the epoch.
    pub refreshed_ms: u64,
    /// The catalog stamp membership was computed against; a mismatch means
    /// the library changed and the membership is stale.
    pub catalog_stamp: String,
}

impl Collection {
    fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "kind": self.kind,
            "rules": self.rules.as_ref().map(rule_json),
            "members": self.members.iter().map(member_json).collect::<Vec<_>>(),
            "created_ms": self.created_ms,
            "updated_ms": self.updated_ms,
            "refreshed_ms": self.refreshed_ms,
            "catalog_stamp": self.catalog_stamp,
        })
    }

    fn from_value(value: &Value) -> Option<Self> {
        let collection: Self = serde_json::from_value(value.clone()).ok()?;
        match (collection.kind, &collection.rules) {
            (CollectionKind::Dynamic, Some(rule)) => validate_rule(rule, 1, 0, 0).ok()?,
            (CollectionKind::Saved, None) => (),
            _ => return None,
        }
        Some(collection)
    }

    /// A one-line summary of the rule tree for listings and panels.
    pub fn rules_summary(&self) -> String {
        match &self.rules {
            None => "saved collection".to_owned(),
            Some(rule) => rule_summary(rule),
        }
    }
}

fn member_json(member: &Member) -> Value {
    json!({
        "path": member.path,
        "title": member.title,
        "media_type": member.media_type,
        "size": member.size,
    })
}

fn rule_json(rule: &Rule) -> Value {
    serde_json::to_value(rule).unwrap_or(Value::Null)
}

pub(crate) fn rule_summary(rule: &Rule) -> String {
    match rule {
        Rule::All { rules } => format!(
            "AND({})",
            rules
                .iter()
                .map(rule_summary)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Rule::Any { rules } => format!(
            "OR({})",
            rules
                .iter()
                .map(rule_summary)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Rule::Condition { field, op, value } => {
            format!("{} {} {value}", field.replace('_', " "), op.replace('_', " "))
        }
    }
}

/// Where the collections live and how membership is kept. Every field is
/// a runtime setting, so no operational parameter is fixed in code.
#[derive(Clone, Debug)]
pub struct Config {
    /// The library catalog directory membership is read from.
    pub catalog_dir: PathBuf,
    /// The folder holding the collection store.
    pub store_dir: PathBuf,
    /// Whether membership refreshes automatically when the catalog changes.
    pub auto_refresh: bool,
    /// The playlist format `export` writes when a request names none.
    pub export_format: String,
    /// The largest number of conditions a rule tree may hold; zero removes
    /// the ceiling.
    pub max_rules: u64,
    /// The largest rule-tree nesting depth; zero removes the ceiling.
    pub max_depth: u64,
}

/// The current time in milliseconds since the epoch.
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// The fields one action reads, in the order the request table publishes
/// them. A field outside the list is refused for that action.
const QUERY_FIELDS: &[&str] = &["action"];
const NAMED_FIELDS: &[&str] = &["action", "name"];
const CREATE_FIELDS: &[&str] = &["action", "name", "rules"];
const UPDATE_FIELDS: &[&str] = &["action", "name", "new_name", "rules"];
const CONVERT_FIELDS: &[&str] = &["action", "name", "output", "overwrite"];
const EXPORT_FIELDS: &[&str] = &["action", "name", "output", "format", "overwrite"];

pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "status" | "list" => Ok(QUERY_FIELDS),
        "describe" | "members" | "delete" | "refresh" => Ok(NAMED_FIELDS),
        "create" => Ok(CREATE_FIELDS),
        "update" => Ok(UPDATE_FIELDS),
        "convert" => Ok(CONVERT_FIELDS),
        "export" => Ok(EXPORT_FIELDS),
        other => Err(format!("Unknown dynamic collection action '{other}'")),
    }
}

/// Validates one rule tree against the field, operator and limit rules.
/// `depth` counts from one at the root.
fn validate_rule(rule: &Rule, depth: u64, max_rules: u64, max_depth: u64) -> R<()> {
    if max_depth > 0 && depth > max_depth {
        return Err(format!(
            "The rule tree nests {depth} deep; library.dynamic_collections_max_depth allows {max_depth}"
        ));
    }
    match rule {
        Rule::All { rules } | Rule::Any { rules } => {
            if rules.is_empty() {
                let kind = if matches!(rule, Rule::All { .. }) {
                    "AND"
                } else {
                    "OR"
                };
                return Err(format!("A {kind} group needs at least one child rule"));
            }
            for child in rules {
                validate_rule(child, depth + 1, max_rules, max_depth)?;
            }
        }
        Rule::Condition { field, op, value } => {
            if !FIELDS.contains(&field.as_str()) {
                return Err(format!(
                    "Unknown dynamic collection field '{field}'; the catalog publishes {}",
                    FIELDS.join(", ")
                ));
            }
            if value.trim().is_empty() {
                return Err(format!("The {field} condition carries an empty value"));
            }
            if TEXT_FIELDS.contains(&field.as_str()) {
                if !TEXT_OPS.contains(&op.as_str()) {
                    return Err(format!(
                        "Unknown comparison '{op}' for the text field '{field}'; the field accepts {}",
                        TEXT_OPS.join(", ")
                    ));
                }
            } else {
                if !NUMERIC_OPS.contains(&op.as_str()) {
                    return Err(format!(
                        "Unknown comparison '{op}' for the numeric field '{field}'; the field accepts {}",
                        NUMERIC_OPS.join(", ")
                    ));
                }
                if field == "size" {
                    parse_byte_size(value).ok_or_else(|| {
                        format!(
                            "The size condition value '{value}' must be a non-negative whole number of bytes"
                        )
                    })?;
                } else {
                    parse_number(value).ok_or_else(|| {
                        format!("The {field} condition value '{value}' is not a number")
                    })?;
                }
            }
        }
    }
    if max_rules > 0 && count_conditions(rule) > max_rules {
        return Err(format!(
            "The rule tree holds {} conditions; library.dynamic_collections_max_rules allows {max_rules}",
            count_conditions(rule)
        ));
    }
    Ok(())
}

/// The number of conditions in a rule tree.
fn count_conditions(rule: &Rule) -> u64 {
    match rule {
        Rule::All { rules } | Rule::Any { rules } => rules.iter().map(count_conditions).sum(),
        Rule::Condition { .. } => 1,
    }
}

fn parse_number(value: &str) -> Option<f64> {
    value.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_byte_size(value: &str) -> Option<u64> {
    let trimmed = value.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Parses a rule request value into a `Rule`.
fn rule_from_value(value: &Value) -> R<Rule> {
    serde_json::from_value(value.clone())
        .map_err(|e| format!("The rules must be a nested AND/OR rule tree: {e}"))
}

/// Validates one explicit dynamic collection request: the action, the fields
/// its action reads, the required siblings and the rule tree itself.
pub fn validate_request_fields(fields: &Value) -> R<()> {
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|action| !action.is_empty())
        .ok_or("The request carries no action")?;
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "Unknown dynamic collection action '{action}'; the operation accepts {}",
            ACTIONS.join(", ")
        ));
    }
    let allowed = allowed_fields_for_action(action)?;
    if let Some(object) = fields.as_object() {
        for key in object.keys() {
            if !allowed.iter().any(|field| field == key) {
                return Err(format!(
                    "The {action} action does not read the '{key}' field"
                ));
            }
        }
    }
    for key in ["name", "new_name", "output", "format"] {
        if fields.get(key).is_some_and(|value| !value.is_string()) {
            return Err(format!("The {key} field must be text"));
        }
    }
    if fields
        .get("overwrite")
        .is_some_and(|value| !value.is_boolean())
    {
        return Err("The overwrite field must be boolean".into());
    }
    let text = |key: &str| -> R<String> {
        fields
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| format!("The {action} action needs a '{key}' value"))
    };
    match action {
        "create" => {
            text("name")?;
            let rules = fields
                .get("rules")
                .filter(|value| !value.is_null())
                .ok_or("The create action needs a rules object")?;
            validate_rule_tree(rules)?;
        }
        "update" => {
            text("name")?;
            let has_rules = fields.get("rules").is_some_and(|v| !v.is_null());
            let has_new_name = fields
                .get("new_name")
                .and_then(Value::as_str)
                .is_some_and(|value| !value.trim().is_empty());
            if !has_rules && !has_new_name {
                return Err("The update action needs rules, new_name, or both".into());
            }
            if let Some(rules) = fields.get("rules").filter(|v| !v.is_null()) {
                validate_rule_tree(rules)?;
            }
        }
        "describe" | "members" | "delete" | "convert" | "export" => {
            text("name")?;
        }
        "refresh" => {
            if let Some(name) = fields.get("name").and_then(Value::as_str) {
                if name.trim().is_empty() {
                    return Err("The refresh action carries an empty name".into());
                }
            }
        }
        _ => {}
    }
    if let Some(format) = fields.get("format").and_then(Value::as_str) {
        if !EXPORT_FORMATS.contains(&format.trim().to_ascii_lowercase().as_str()) {
            return Err(format!(
                "Unknown export format '{format}'; the operation writes {}",
                EXPORT_FORMATS.join(", ")
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_rule_tree(rules: &Value) -> R<()> {
    let parsed = rule_from_value(rules)?;
    validate_rule(&parsed, 1, 0, 0)
}

/// Validates a saved dynamic collection settings document. The document only
/// ever carries the standing action and, at most, a rule shape; limits are
/// enforced where the request runs.
pub fn validate_defaults(values: &Value) -> R<()> {
    if let Some(action) = values.get("action").and_then(Value::as_str) {
        if !ACTIONS.contains(&action) {
            return Err(format!(
                "Unknown dynamic collection action '{action}'; the operation accepts {}",
                ACTIONS.join(", ")
            ));
        }
    }
    if let Some(rules) = values.get("rules").filter(|v| !v.is_null()) {
        let parsed = rule_from_value(rules)?;
        validate_rule(&parsed, 1, 0, 0)?;
    }
    Ok(())
}
/// Runs one dynamic collection request against the configured store.
pub fn operation(fields: &Value, config: &Config) -> R<Value> {
    validate_request_fields(fields)?;
    // A read can also publish refreshed membership. Serialize the complete
    // read/modify/write sequence across the desktop, CLI and served requests.
    let _guard = lock_store(&config.store_dir)?;
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("list")
        .trim();
    match action {
        "status" => status(config),
        "list" => list(config),
        "describe" => describe(name(fields)?, config),
        "members" => members(name(fields)?, config),
        "create" => create(
            name(fields)?,
            fields
                .get("rules")
                .ok_or("The create action needs a rules object")?,
            config,
        ),
        "update" => update(name(fields)?, fields, config),
        "delete" => delete(name(fields)?, config),
        "refresh" => refresh(
            fields
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|v| !v.is_empty()),
            config,
        ),
        "convert" => convert(name(fields)?, fields, config),
        "export" => export(name(fields)?, fields, config),
        other => Err(format!("Unknown dynamic collection action '{other}'")),
    }
}

fn name(fields: &Value) -> R<String> {
    fields
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| "The request carries no collection name".to_owned())
}

fn status(config: &Config) -> R<Value> {
    let store = load_store(&config.store_dir)?;
    let dynamic = store
        .collections
        .iter()
        .filter(|collection| collection.kind == CollectionKind::Dynamic)
        .count();
    let saved = store.collections.len() - dynamic;
    Ok(json!({
        "action": "status",
        "operation": OPERATION,
        "store_dir": config.store_dir.display().to_string(),
        "catalog_dir": config.catalog_dir.display().to_string(),
        "auto_refresh": config.auto_refresh,
        "export_format": config.export_format,
        "workers": worker_count(),
        "max_rules": config.max_rules,
        "max_depth": config.max_depth,
        "collections": store.collections.len(),
        "dynamic": dynamic,
        "saved": saved,
    }))
}

fn list(config: &Config) -> R<Value> {
    let (catalog, stamp) = open_catalog(config)?;
    let (store, refreshed) = freshen(config, &catalog, &stamp)?;
    let collections = store
        .collections
        .iter()
        .map(|collection| {
            json!({
                "name": collection.name,
                "kind": collection.kind,
                "rules_summary": collection.rules_summary(),
                "members": collection.members.len(),
                "updated_ms": collection.updated_ms,
                "refreshed_ms": collection.refreshed_ms,
                "stale": collection.kind == CollectionKind::Dynamic && collection.catalog_stamp != stamp,
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "action": "list",
        "operation": OPERATION,
        "collections": collections,
        "auto_refreshed": refreshed,
    }))
}

fn describe(collection_name: String, config: &Config) -> R<Value> {
    let (catalog, stamp) = open_catalog(config)?;
    let (store, refreshed) = freshen(config, &catalog, &stamp)?;
    let collection = store
        .collections
        .iter()
        .find(|candidate| candidate.name == collection_name)
        .ok_or_else(|| format!("No dynamic collection named '{collection_name}'"))?;
    Ok(json!({
        "action": "describe",
        "operation": OPERATION,
        "collection": collection.to_json(),
        "auto_refreshed": refreshed,
    }))
}

fn members(collection_name: String, config: &Config) -> R<Value> {
    let (catalog, stamp) = open_catalog(config)?;
    let (store, refreshed) = freshen(config, &catalog, &stamp)?;
    let collection = store
        .collections
        .iter()
        .find(|candidate| candidate.name == collection_name)
        .ok_or_else(|| format!("No dynamic collection named '{collection_name}'"))?;
    Ok(json!({
        "action": "members",
        "operation": OPERATION,
        "name": collection.name,
        "kind": collection.kind,
        "members": collection.members.iter().map(member_json).collect::<Vec<_>>(),
        "refreshed_ms": collection.refreshed_ms,
        "auto_refreshed": refreshed,
    }))
}

fn create(collection_name: String, rules: &Value, config: &Config) -> R<Value> {
    let mut store = load_store(&config.store_dir)?;
    if store
        .collections
        .iter()
        .any(|collection| collection.name == collection_name)
    {
        return Err(format!(
            "A collection named '{collection_name}' already exists in the store"
        ));
    }
    let parsed = rule_from_value(rules)?;
    validate_rule(&parsed, 1, config.max_rules, config.max_depth)?;
    let (catalog, stamp) = open_catalog(config)?;
    let now = now_ms();
    let mut collection = Collection {
        name: collection_name.clone(),
        kind: CollectionKind::Dynamic,
        rules: Some(parsed),
        members: Vec::new(),
        created_ms: now,
        updated_ms: now,
        refreshed_ms: now,
        catalog_stamp: stamp.clone(),
    };
    refresh_membership(&mut collection, &catalog, &stamp);
    store.collections.push(collection.clone());
    sort_store(&mut store);
    save_store(&config.store_dir, &store)?;
    Ok(json!({
        "action": "create",
        "operation": OPERATION,
        "name": collection.name,
        "kind": collection.kind,
        "rules_summary": collection.rules_summary(),
        "members": collection.members.len(),
        "member_list": collection.members.iter().map(member_json).collect::<Vec<_>>(),
    }))
}

fn update(collection_name: String, fields: &Value, config: &Config) -> R<Value> {
    let mut store = load_store(&config.store_dir)?;
    let index = store
        .collections
        .iter()
        .position(|collection| collection.name == collection_name)
        .ok_or_else(|| format!("No dynamic collection named '{collection_name}'"))?;
    let new_name = fields
        .get("new_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    if let Some(candidate) = &new_name {
        if candidate != &collection_name
            && store
                .collections
                .iter()
                .any(|collection| &collection.name == candidate)
        {
            return Err(format!(
                "A collection named '{candidate}' already exists in the store"
            ));
        }
    }
    let has_rules = fields.get("rules").is_some_and(|v| !v.is_null());
    let parsed = if has_rules {
        let parsed = rule_from_value(fields.get("rules").unwrap())?;
        validate_rule(&parsed, 1, config.max_rules, config.max_depth)?;
        Some(parsed)
    } else {
        None
    };
    let (catalog, stamp) = open_catalog(config)?;
    let now = now_ms();
    {
        let collection = &mut store.collections[index];
        if let Some(candidate) = new_name {
            collection.name = candidate;
        }
        if let Some(parsed) = parsed {
            collection.rules = Some(parsed);
            collection.kind = CollectionKind::Dynamic;
        }
        collection.updated_ms = now;
        collection.catalog_stamp = stamp.clone();
        refresh_membership(collection, &catalog, &stamp);
    }
    let final_name = store.collections[index].name.clone();
    sort_store(&mut store);
    save_store(&config.store_dir, &store)?;
    let collection = store
        .collections
        .iter()
        .find(|entry| entry.name == final_name)
        .ok_or_else(|| format!("The updated collection '{final_name}' vanished from the store"))?;
    Ok(json!({
        "action": "update",
        "operation": OPERATION,
        "name": collection.name,
        "kind": collection.kind,
        "rules_summary": collection.rules_summary(),
        "members": collection.members.len(),
        "member_list": collection.members.iter().map(member_json).collect::<Vec<_>>(),
    }))
}

fn delete(collection_name: String, config: &Config) -> R<Value> {
    let mut store = load_store(&config.store_dir)?;
    let before = store.collections.len();
    store
        .collections
        .retain(|collection| collection.name != collection_name);
    if store.collections.len() == before {
        return Err(format!("No dynamic collection named '{collection_name}'"));
    }
    save_store(&config.store_dir, &store)?;
    Ok(json!({
        "action": "delete",
        "operation": OPERATION,
        "name": collection_name,
        "deleted": true,
        "collections": store.collections.len(),
    }))
}

fn refresh(collection_name: Option<&str>, config: &Config) -> R<Value> {
    let (catalog, stamp) = open_catalog(config)?;
    let mut store = load_store(&config.store_dir)?;
    let mut refreshed: Vec<String> = Vec::new();
    let mut dirty = false;
    for collection in &mut store.collections {
        if collection.kind != CollectionKind::Dynamic {
            continue;
        }
        if let Some(wanted) = collection_name {
            if collection.name != wanted {
                continue;
            }
        }
        refresh_membership(collection, &catalog, &stamp);
        refreshed.push(collection.name.clone());
        dirty = true;
    }
    if let Some(wanted) = collection_name {
        if refreshed.is_empty()
            && !store
                .collections
                .iter()
                .any(|collection| collection.name == wanted)
        {
            return Err(format!("No dynamic collection named '{wanted}'"));
        }
    }
    if dirty {
        save_store(&config.store_dir, &store)?;
    }
    Ok(json!({
        "action": "refresh",
        "operation": OPERATION,
        "names": refreshed,
        "refreshed": refreshed.len(),
    }))
}

fn convert(collection_name: String, fields: &Value, config: &Config) -> R<Value> {
    let target = fields
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{collection_name} (saved)"));
    let overwrite = fields
        .get("overwrite")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut store = load_store(&config.store_dir)?;
    let source = store
        .collections
        .iter()
        .find(|collection| collection.name == collection_name)
        .cloned()
        .ok_or_else(|| format!("No dynamic collection named '{collection_name}'"))?;
    if store.collections.iter().any(|c| c.name == target) {
        if !overwrite {
            return Err(format!(
                "A collection named '{target}' already exists; pass overwrite to replace it"
            ));
        }
        store.collections.retain(|c| c.name != target);
    }
    let (catalog, stamp) = open_catalog(config)?;
    let now = now_ms();
    let mut saved = Collection {
        name: target.clone(),
        kind: CollectionKind::Saved,
        rules: None,
        members: source.members.clone(),
        created_ms: now,
        updated_ms: now,
        refreshed_ms: now,
        catalog_stamp: stamp.clone(),
    };
    // The saved copy snapshots exactly what the source resolves to right
    // now, so refreshing it never moves its contents again.
    saved.members = resolve_members(&source, &catalog);
    store.collections.push(saved.clone());
    sort_store(&mut store);
    save_store(&config.store_dir, &store)?;
    Ok(json!({
        "action": "convert",
        "operation": OPERATION,
        "name": collection_name,
        "output": saved.name,
        "kind": saved.kind,
        "members": saved.members.len(),
        "member_list": saved.members.iter().map(member_json).collect::<Vec<_>>(),
    }))
}

fn export(collection_name: String, fields: &Value, config: &Config) -> R<Value> {
    let format = fields
        .get("format")
        .and_then(Value::as_str)
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| config.export_format.trim().to_ascii_lowercase());
    if !EXPORT_FORMATS.contains(&format.as_str()) {
        return Err(format!(
            "Unknown export format '{format}'; the operation writes {}",
            EXPORT_FORMATS.join(", ")
        ));
    }
    let overwrite = fields
        .get("overwrite")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let (catalog, stamp) = open_catalog(config)?;
    let (store, _) = freshen(config, &catalog, &stamp)?;
    let collection = store
        .collections
        .iter()
        .find(|candidate| candidate.name == collection_name)
        .ok_or_else(|| format!("No dynamic collection named '{collection_name}'"))?;
    let output = fields
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            config
                .store_dir
                .join(EXPORT_DIR)
                .join(format!("{}.{}", slug(&collection.name), format))
        });
    if output.exists() && !overwrite {
        return Err(format!(
            "The export file {} already exists; pass overwrite to replace it",
            output.display()
        ));
    }
    if output.exists() {
        let aliases = |path: &Path| disc_os_ffi::fs::same_file_identity(&output, path);
        if aliases(&config.store_dir.join(STORE_FILE))
            || previous_store(&config.store_dir).is_some_and(|path| aliases(&path))
            || aliases(&config.store_dir.join("collections.lock"))
            || aliases(&config.catalog_dir.join("catalog.json"))
            || aliases(&config.catalog_dir.join("journal.jsonl"))
            || aliases(&crate::queue::home().join("studio.json"))
            || catalog.iter().any(|entry| {
                aliases(Path::new(&entry.path))
                    || aliases(&Path::new(&entry.path).with_extension("nfo"))
            })
            || collection
                .members
                .iter()
                .any(|entry| aliases(Path::new(&entry.path)))
        {
            return Err("The playlist output would replace library data or source media".into());
        }
    }
    if format != "json"
        && collection
            .members
            .iter()
            .any(|entry| entry.path.contains(['\r', '\n']) || entry.title.contains(['\r', '\n']))
    {
        return Err("Line breaks in a title or path require a JSON playlist".into());
    }
    let text = match format.as_str() {
        "m3u" => playlist_m3u(collection),
        "pls" => playlist_pls(collection),
        _ => playlist_json(collection, now_ms()),
    };
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("The export folder cannot be created: {e}"))?;
    }
    if overwrite {
        crate::queue::save(&output, &text)?;
    } else {
        use std::io::Write;
        let part = output.with_extension(format!("{}.part", crate::queue::id()));
        let mut file = fs::File::create_new(&part).map_err(|e| e.to_string())?;
        let written = file
            .write_all(text.as_bytes())
            .and_then(|_| file.sync_all());
        drop(file);
        if let Err(error) =
            written.and_then(|_| disc_os_ffi::fs::atomic_move_no_replace(&part, &output))
        {
            let _ = fs::remove_file(&part);
            return Err(format!("The export file cannot be written: {error}"));
        }
    }
    Ok(json!({
        "action": "export",
        "operation": OPERATION,
        "name": collection.name,
        "path": output.display().to_string(),
        "format": format,
        "entries": collection.members.len(),
        "bytes": text.len(),
    }))
}

// ---------------------------------------------------------------------------
// Membership
// ---------------------------------------------------------------------------

/// The catalog facts one rule reads for one catalogued entry.
#[derive(serde::Serialize)]
struct Facts {
    title: String,
    media_type: &'static str,
    folder: String,
    path: String,
    size: u64,
    year: Option<f64>,
    genre: Option<String>,
    duration: Option<f64>,
}

fn facts(entry: &crate::library_catalog::CatalogEntry) -> Facts {
    let (title, media_type) = match &entry.title {
        crate::library_catalog::Title::Movie { name } => (name.clone(), "movie"),
        crate::library_catalog::Title::Episode {
            show,
            season,
            episode,
        } => (format!("{show} S{season:02}E{episode:02}"), "episode"),
    };
    let path = Path::new(&entry.path);
    let folder = path
        .parent()
        .map(|parent| parent.display().to_string())
        .unwrap_or_default();
    let (mut year, mut genre, duration) = sidecar_facts(path);
    if year.is_none() || genre.is_none() {
        let extension = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if matches!(extension.as_str(), "mp4" | "mov" | "m4v" | "m4a") {
            if let Ok(tags) = crate::media_pipeline::mp4::read_mp4_metadata(path) {
                year = year.or_else(|| tags.year.filter(|y| *y > 0).map(|y| y as f64));
                genre = genre.or(tags.genre);
            }
        }
        year = year.or_else(|| crate::media_organizer::auto_tag(path).year.map(f64::from));
    }
    let duration = duration.or_else(|| probe_duration(path));
    Facts {
        title,
        media_type,
        folder,
        path: entry.path.clone(),
        size: entry.size,
        year,
        genre,
        duration,
    }
}

/// Reads the `<stem>.nfo` sidecar beside a media file for the year, genre
/// and duration. A missing or unreadable sidecar simply leaves the fields
/// absent; a condition over an absent field never matches.
fn sidecar_facts(path: &Path) -> (Option<f64>, Option<String>, Option<f64>) {
    let sidecar = match path.with_extension("nfo").to_str() {
        Some(text) => PathBuf::from(text),
        None => return (None, None, None),
    };
    let Ok(text) = fs::read_to_string(&sidecar) else {
        return (None, None, None);
    };
    let year = nfo_tag(&text, "year")
        .and_then(|value| parse_number(&value))
        .filter(|value| *value >= 0.0);
    let genre = nfo_tag(&text, "genre")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty());
    let duration = nfo_tag(&text, "duration").and_then(|value| parse_duration(&value));
    (year, genre, duration)
}

/// Extracts one XML tag value, case-insensitively, without pulling in a
/// full parser: the sidecar is product-written and small.
fn nfo_tag(text: &str, tag: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let mut from = 0;
    while let Some(start) = lower[from..].find(&open) {
        let value_start = from + start + open.len();
        if let Some(end) = lower[value_start..].find(&close) {
            let value = text[value_start..value_start + end].trim();
            if !value.is_empty() {
                return Some(value.to_owned());
            }
            from = value_start + end + close.len();
        } else {
            break;
        }
    }
    None
}

/// Parses a duration stated as seconds, `MM:SS` or `HH:MM:SS`.
fn parse_duration(value: &str) -> Option<f64> {
    let value = value.trim();
    if let Some(secs) = parse_number(value) {
        return (secs >= 0.0).then_some(secs);
    }
    let parts: Vec<&str> = value.split(':').collect();
    if parts.len() < 2 || parts.len() > 3 {
        return None;
    }
    let mut total = 0f64;
    for part in &parts {
        let piece: f64 = part.trim().parse().ok()?;
        if !piece.is_finite() || piece < 0.0 {
            return None;
        }
        total = total * 60.0 + piece;
    }
    Some(total)
}

/// Read fractional seconds from the container without decoding the movie.
fn probe_duration(path: &Path) -> Option<f64> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "wav" | "wave" => wav_duration_secs(fs::File::open(path).ok()?),
        "mp4" | "m4v" | "mov" | "m4a" => crate::media_pipeline::mp4::inspect_tracks_streaming(path)
            .ok()?
            .iter()
            .filter(|track| track.timescale > 0 && track.duration_ticks > 0)
            .map(|track| track.duration_ticks as f64 / f64::from(track.timescale))
            .reduce(f64::max),
        "mkv" | "webm" => crate::media_pipeline::containers::probe_matroska_detail(path)
            .ok()
            .and_then(|detail| detail.duration_secs)
            .filter(|secs| *secs > 0.0),
        _ => None,
    }
}

/// The duration of a RIFF/WAVE file, read from its `fmt ` and `data`
/// chunks.
fn wav_duration_secs(mut reader: impl std::io::Read + std::io::Seek) -> Option<f64> {
    use std::io::SeekFrom;
    let length = reader.seek(SeekFrom::End(0)).ok()?;
    reader.rewind().ok()?;
    let mut header = [0; 12];
    reader.read_exact(&mut header).ok()?;
    if &header[..4] != b"RIFF" || &header[8..] != b"WAVE" {
        return None;
    }
    let mut byte_rate = None;
    let mut chunk = [0; 8];
    while reader.read_exact(&mut chunk).is_ok() {
        let size = u64::from(u32::from_le_bytes(chunk[4..].try_into().ok()?));
        let end = reader.stream_position().ok()?.checked_add(size)?;
        if end > length {
            return None;
        }
        match &chunk[..4] {
            b"fmt " if size >= 16 => {
                reader.read_exact(&mut header).ok()?;
                byte_rate = Some(u32::from_le_bytes(header[8..].try_into().ok()?));
            }
            b"data" => return Some(size as f64 / f64::from(byte_rate.filter(|rate| *rate > 0)?)),
            _ => (),
        }
        reader
            .seek(SeekFrom::Start(end.checked_add(size & 1)?))
            .ok()?;
    }
    None
}

/// Whether one entry matches one rule.
fn matches(rule: &Rule, facts: &Facts) -> bool {
    match rule {
        Rule::All { rules } => rules.iter().all(|child| matches(child, facts)),
        Rule::Any { rules } => rules.iter().any(|child| matches(child, facts)),
        Rule::Condition { field, op, value } => matches_condition(field, op, value, facts),
    }
}

fn matches_condition(field: &str, op: &str, value: &str, facts: &Facts) -> bool {
    if TEXT_FIELDS.contains(&field) {
        let actual: &str = match field {
            "title" => &facts.title,
            "genre" => facts.genre.as_deref().unwrap_or(""),
            "media_type" => facts.media_type,
            "folder" => &facts.folder,
            _ => &facts.path,
        };
        let missing = field == "genre" && facts.genre.is_none();
        let needle = value.trim();
        let hit = match field {
            // `contains` on the media type reads its value as a list.
            "media_type" if op == "contains" || op == "not_contains" => {
                let listed = needle
                    .split(',')
                    .map(|item| item.trim().to_ascii_lowercase())
                    .any(|item| !item.is_empty() && actual.eq_ignore_ascii_case(&item));
                return if op == "contains" { listed } else { !listed };
            }
            _ => {
                let lower_actual = actual.to_ascii_lowercase();
                let lower_value = needle.to_ascii_lowercase();
                match op {
                    "contains" => lower_actual.contains(&lower_value),
                    "not_contains" => !lower_actual.contains(&lower_value),
                    "equals" => lower_actual == lower_value,
                    "not_equals" => lower_actual != lower_value,
                    "starts_with" => lower_actual.starts_with(&lower_value),
                    "ends_with" => lower_actual.ends_with(&lower_value),
                    _ => false,
                }
            }
        };
        // A condition over a field the entry does not carry never matches,
        // so a library without sidecars stays out of the collection instead
        // of filling it with guesses.
        if missing && !op.starts_with("not_") {
            return false;
        }
        return hit;
    }
    if field == "size" {
        let Some(wanted) = parse_byte_size(value) else {
            return false;
        };
        return match op {
            "equals" => facts.size == wanted,
            "not_equals" => facts.size != wanted,
            "before" => facts.size < wanted,
            "after" => facts.size > wanted,
            "at_least" => facts.size >= wanted,
            "at_most" => facts.size <= wanted,
            _ => false,
        };
    }
    let actual: Option<f64> = match field {
        "year" => facts.year,
        "duration" => facts.duration,
        _ => None,
    };
    let wanted = match parse_number(value) {
        Some(wanted) => wanted,
        None => return false,
    };
    let Some(actual) = actual else {
        return false;
    };
    match op {
        "equals" => actual == wanted,
        "not_equals" => actual != wanted,
        "before" => actual < wanted,
        "after" => actual > wanted,
        "at_least" => actual >= wanted,
        "at_most" => actual <= wanted,
        _ => false,
    }
}

/// The members one collection resolves to against the current catalog.
fn resolve_members(collection: &Collection, catalog: &[Facts]) -> Vec<Member> {
    let Some(rules) = &collection.rules else {
        return collection.members.clone();
    };
    catalog
        .iter()
        .filter(|entry| matches(rules, entry))
        .map(|entry| Member {
            path: entry.path.clone(),
            title: entry.title.clone(),
            media_type: entry.media_type.to_owned(),
            size: entry.size,
        })
        .collect()
}

/// Recomputes one collection's membership and stamp.
fn refresh_membership(collection: &mut Collection, catalog: &[Facts], stamp: &str) {
    collection.members = resolve_members(collection, catalog);
    collection.refreshed_ms = now_ms();
    collection.catalog_stamp = stamp.to_owned();
}

fn worker_count() -> usize {
    use crate::memory_budget::*;
    shared_parallel_encodes()
        .unwrap_or_else(|| auto_parallel_encodes(shared_mode(), host_cpu_cores()))
}

/// Probe each entry once, in catalog order. Both the change detector and
/// every rule tree see the same metadata, including sidecar-only edits.
fn open_catalog(config: &Config) -> R<(Vec<Facts>, String)> {
    use crate::media_pipeline::{compute, types::MemoryPolicy};
    use crate::memory_budget::{shared_mode, shared_parallel_encodes, ResourceMode};
    let catalog = crate::library_catalog::Catalog::open(&config.catalog_dir)?;
    let entries: Vec<_> = catalog.entries().values().collect();
    let policy = match shared_mode() {
        ResourceMode::Standard => MemoryPolicy::Standard,
        ResourceMode::Performance => MemoryPolicy::Performance,
        ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    let topology = compute::ComputeTopology::discover(policy, false);
    let (rows, _) = compute::parallel_map_workers(
        &topology,
        OPERATION,
        worker_count(),
        shared_parallel_encodes().is_some(),
        &entries,
        |entry| facts(entry),
    );
    let mut digest = Sha256::new();
    for (row, entry) in rows.iter().zip(entries) {
        digest.update(
            serde_json::to_vec(&(row, entry.modified_ns)).map_err(|error| error.to_string())?,
        );
    }
    Ok((rows, format!("{:x}", digest.finalize())))
}

/// Refreshes every stale dynamic collection when auto-refresh is on. This is
/// the hook the catalog scan, save and recovery run after they change the
/// library, so membership follows the library without a request.
pub fn refresh_all_stale(config: &Config) -> R<usize> {
    if !config.auto_refresh || store_for_read(&config.store_dir)?.is_none() {
        return Ok(0);
    }
    let _guard = lock_store(&config.store_dir)?;
    let (catalog, stamp) = open_catalog(config)?;
    let (store, refreshed) = freshen_store(config, &catalog, &stamp)?;
    if !refreshed.is_empty() {
        save_store(&config.store_dir, &store)?;
    }
    Ok(refreshed.len())
}

/// The store brought up to date against the current catalog, plus the names
/// that were refreshed.
fn freshen(config: &Config, catalog: &[Facts], stamp: &str) -> R<(Store, Vec<String>)> {
    let (store, refreshed) = freshen_store(config, catalog, stamp)?;
    if !refreshed.is_empty() {
        save_store(&config.store_dir, &store)?;
    }
    Ok((store, refreshed))
}

fn freshen_store(config: &Config, catalog: &[Facts], stamp: &str) -> R<(Store, Vec<String>)> {
    let mut store = load_store(&config.store_dir)?;
    let mut refreshed: Vec<String> = Vec::new();
    if !config.auto_refresh {
        return Ok((store, refreshed));
    }
    for collection in &mut store.collections {
        if collection.kind == CollectionKind::Dynamic && collection.catalog_stamp != stamp {
            refresh_membership(collection, catalog, stamp);
            refreshed.push(collection.name.clone());
        }
    }
    Ok((store, refreshed))
}

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Store {
    collections: Vec<Collection>,
}

impl Store {
    fn to_json(&self) -> Value {
        json!({
            "collections": self.collections.iter().map(Collection::to_json).collect::<Vec<_>>(),
        })
    }

    fn from_value(value: &Value) -> R<Self> {
        let collections = value
            .get("collections")
            .and_then(Value::as_array)
            .ok_or("The dynamic collection store carries no collection list")?;
        let mut store = Store::default();
        for entry in collections {
            store.collections.push(
                Collection::from_value(entry)
                    .ok_or("The dynamic collection store holds a damaged record")?,
            );
        }
        Ok(store)
    }
}

fn sort_store(store: &mut Store) {
    store
        .collections
        .sort_by(|left, right| left.name.to_lowercase().cmp(&right.name.to_lowercase()));
}

fn lock_store(dir: &Path) -> R<fs::File> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("collections.lock"))
        .map_err(|e| e.to_string())?;
    file.lock().map_err(|e| e.to_string())?;
    Ok(file)
}

/// Only the product's default directory moved. User-selected folders are independent.
fn previous_store(dir: &Path) -> Option<PathBuf> {
    let (current, previous) = crate::settings_registry::collection_store_dirs();
    (dir == current).then(|| previous.join(STORE_FILE))
}

/// Prefer the current store, including an empty collection list. The first
/// successful write saves any imported records under the current name.
fn store_for_read(dir: &Path) -> R<Option<PathBuf>> {
    let current = dir.join(STORE_FILE);
    if current.try_exists().map_err(|e| e.to_string())? {
        return Ok(Some(current));
    }
    if let Some(previous) = previous_store(dir) {
        if previous.try_exists().map_err(|e| e.to_string())? {
            return Ok(Some(previous));
        }
    }
    Ok(None)
}

fn load_store(dir: &Path) -> R<Store> {
    let Some(path) = store_for_read(dir)? else {
        return Ok(Store::default());
    };
    let text = fs::read_to_string(path)
        .map_err(|e| format!("The dynamic collection store cannot be read: {e}"))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| format!("The dynamic collection store cannot be read: {e}"))?;
    Store::from_value(&value)
}

fn save_store(dir: &Path, store: &Store) -> R<()> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("The collection store folder cannot be created: {e}"))?;
    crate::queue::save(&dir.join(STORE_FILE), &store.to_json().to_string())
}

// ---------------------------------------------------------------------------
// Playlists
// ---------------------------------------------------------------------------

fn playlist_m3u(collection: &Collection) -> String {
    let mut text = String::from("#EXTM3U\n");
    for member in &collection.members {
        text.push_str(&format!("#EXTINF:-1,{}\n{}\n", member.title, member.path));
    }
    text
}

fn playlist_pls(collection: &Collection) -> String {
    let mut text = format!("[playlist]\nNumberOfEntries={}\n", collection.members.len());
    for (index, member) in collection.members.iter().enumerate() {
        let number = index + 1;
        text.push_str(&format!("File{number}={}\n", member.path));
        text.push_str(&format!(
            "Title{number}={}\nLength{number}=-1\n",
            member.title
        ));
    }
    text.push_str("Version=2\n");
    text
}

fn playlist_json(collection: &Collection, exported_ms: u64) -> String {
    json!({
        "name": collection.name,
        "kind": collection.kind,
        "exported_ms": exported_ms,
        "entries": collection.members.len(),
        "members": collection.members.iter().map(member_json).collect::<Vec<_>>(),
    })
    .to_string()
}

/// A file-name-safe form of a collection name for default export paths.
fn slug(name: &str) -> String {
    let slug: String = name
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let slug = slug.trim_matches('-').to_owned();
    if slug.is_empty() {
        "collection".to_owned()
    } else {
        slug
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> TempDir {
            let dir = std::env::temp_dir().join(format!(
                "dynamic-collections-{label}-{}-{}",
                std::process::id(),
                TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).expect("the temp folder is created");
            TempDir(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn config(temp: &TempDir) -> Config {
        Config {
            catalog_dir: temp.0.join("catalog"),
            store_dir: temp.0.join("collections"),
            auto_refresh: true,
            export_format: "m3u".to_owned(),
            max_rules: 0,
            max_depth: 0,
        }
    }

    fn entry(path: &str, title: serde_json::Value, size: u64, modified_ns: i64) -> Value {
        json!({
            "path": path,
            "size": size,
            "modified_ns": modified_ns,
            "title": title,
            "fingerprint": null,
            "digest": null,
        })
    }

    /// Writes one catalog state document into the temp folder.
    fn write_catalog(temp: &TempDir, entries: Vec<Value>) {
        let dir = temp.0.join("catalog");
        fs::create_dir_all(&dir).expect("the catalog folder is created");
        fs::write(
            dir.join("catalog.json"),
            json!({"entries": entries, "missing": []}).to_string(),
        )
        .expect("the catalog state is written");
    }

    fn movie(path: &str, name: &str, size: u64) -> Value {
        entry(
            path,
            json!({"kind": "movie", "name": name}),
            size,
            1_700_000_000_000_000_000,
        )
    }

    fn episode(path: &str, show: &str, season: u32, episode: u32, size: u64) -> Value {
        entry(
            path,
            json!({"kind": "episode", "show": show, "season": season, "episode": episode}),
            size,
            1_700_000_000_000_000_000,
        )
    }

    fn rule(field: &str, op: &str, value: &str) -> Value {
        json!({"kind": "condition", "field": field, "op": op, "value": value})
    }

    fn all(rules: Vec<Value>) -> Value {
        json!({"kind": "all", "rules": rules})
    }

    fn any(rules: Vec<Value>) -> Value {
        json!({"kind": "any", "rules": rules})
    }

    #[test]
    fn the_action_table_matches_the_published_contract() {
        assert_eq!(ACTIONS.len(), 10, "every published action is reachable");
        for action in ACTIONS {
            let allowed = allowed_fields_for_action(action).expect("the action is published");
            assert!(allowed.contains(&"action"));
        }
        assert!(allowed_fields_for_action("nonsense").is_err());
        let create = allowed_fields_for_action("create").unwrap();
        assert!(create.contains(&"rules"));
        assert!(!create.contains(&"format"));
        let export = allowed_fields_for_action("export").unwrap();
        assert!(export.contains(&"format"));
        assert!(!export.contains(&"rules"));
    }

    #[test]
    fn requests_carry_an_action_and_the_fields_their_action_reads() {
        let error =
            validate_request_fields(&json!({"name": "x"})).expect_err("the action is missing");
        assert!(error.contains("no action"), "{error}");
        let error =
            validate_request_fields(&json!({"action": "fly"})).expect_err("the action is unknown");
        assert!(error.contains("fly"), "{error}");
        let error = validate_request_fields(&json!({"action": "list", "name": "x"}))
            .expect_err("list reads no name");
        assert!(error.contains("name"), "{error}");
        let error = validate_request_fields(&json!({"action": "create", "name": "x"}))
            .expect_err("create needs rules");
        assert!(error.contains("rules"), "{error}");
        let error = validate_request_fields(&json!({"action": "update", "name": "x"}))
            .expect_err("update needs rules or a new name");
        assert!(error.contains("new_name"), "{error}");
        let error = validate_request_fields(&json!({
            "action": "export", "name": "x", "format": "wma"
        }))
        .expect_err("the format is unknown");
        assert!(error.contains("wma"), "{error}");
        validate_request_fields(&json!({"action": "status"})).expect("status reads nothing");
        validate_request_fields(&json!({"action": "list"})).expect("list reads nothing");
        validate_request_fields(&json!({
            "action": "create",
            "name": "x",
            "rules": all(vec![rule("title", "contains", "star")])
        }))
        .expect("a well-formed create request passes");
    }

    #[test]
    fn rule_trees_refuse_unknown_fields_operators_and_empty_groups() {
        let error = validate_rule_tree(&rule("colour", "contains", "red"))
            .expect_err("the field is unknown");
        assert!(error.contains("colour"), "{error}");
        let error = validate_rule_tree(&rule("title", "matches", "star"))
            .expect_err("the operator is unknown");
        assert!(error.contains("matches"), "{error}");
        let error = validate_rule_tree(&rule("year", "contains", "1999"))
            .expect_err("a numeric field takes numeric operators");
        assert!(error.contains("contains"), "{error}");
        let error = validate_rule_tree(&rule("year", "after", "nineteen"))
            .expect_err("the numeric value is not a number");
        assert!(error.contains("nineteen"), "{error}");
        let error = validate_rule_tree(&json!({"kind": "all", "rules": []}))
            .expect_err("an empty AND group");
        assert!(error.contains("AND"), "{error}");
        let error = validate_rule_tree(&json!({"kind": "any", "rules": []}))
            .expect_err("an empty OR group");
        assert!(error.contains("OR"), "{error}");
        let error =
            validate_rule_tree(&rule("title", "contains", "  ")).expect_err("the value is empty");
        assert!(error.contains("empty"), "{error}");
    }

    #[test]
    fn limits_are_runtime_settings_and_zero_removes_the_ceiling() {
        let deep = all(vec![all(vec![all(vec![rule(
            "title", "contains", "star",
        )])])]);
        validate_rule(&serde_json::from_value(deep.clone()).unwrap(), 1, 0, 0)
            .expect("zero limits are no limits");
        let error = validate_rule(&serde_json::from_value(deep.clone()).unwrap(), 1, 0, 2)
            .expect_err("the depth ceiling refuses");
        assert!(error.contains("max_depth"), "{error}");
        let wide = all(vec![
            rule("title", "contains", "a"),
            rule("title", "contains", "b"),
            rule("title", "contains", "c"),
        ]);
        let error = validate_rule(&serde_json::from_value(wide).unwrap(), 1, 2, 0)
            .expect_err("the condition ceiling refuses");
        assert!(error.contains("max_rules"), "{error}");
    }

    #[test]
    fn text_and_numeric_conditions_match_the_catalog_facts() {
        let temp = TempDir::new("conditions");
        write_catalog(
            &temp,
            vec![
                movie("/lib/Star Trek First.mp4", "Star Trek First", 100),
                movie("/lib/Star Trek Second.mp4", "Star Trek Second", 200),
                episode("/lib/Show S01E02.mkv", "Show", 1, 2, 300),
            ],
        );
        let (catalog, stamp) = open_catalog(&config(&temp)).unwrap();
        assert!(!stamp.is_empty());

        let collection = Collection {
            name: "probe".to_owned(),
            kind: CollectionKind::Dynamic,
            rules: Some(
                serde_json::from_value(all(vec![
                    rule("title", "contains", "star trek"),
                    rule("media_type", "contains", "movie"),
                ]))
                .unwrap(),
            ),
            members: Vec::new(),
            created_ms: 0,
            updated_ms: 0,
            refreshed_ms: 0,
            catalog_stamp: String::new(),
        };
        let members = resolve_members(&collection, &catalog);
        assert_eq!(
            members.len(),
            2,
            "the AND of title and media type matches both films"
        );

        let collection = Collection {
            name: "probe".to_owned(),
            kind: CollectionKind::Dynamic,
            rules: Some(
                serde_json::from_value(any(vec![
                    rule("media_type", "equals", "episode"),
                    rule("title", "starts_with", "star trek second"),
                ]))
                .unwrap(),
            ),
            members: Vec::new(),
            created_ms: 0,
            updated_ms: 0,
            refreshed_ms: 0,
            catalog_stamp: String::new(),
        };
        let members = resolve_members(&collection, &catalog);
        assert_eq!(
            members.len(),
            2,
            "the OR matches the episode and the second film"
        );

        let collection = Collection {
            name: "probe".to_owned(),
            kind: CollectionKind::Dynamic,
            rules: Some(serde_json::from_value(rule("folder", "contains", "/lib")).unwrap()),
            members: Vec::new(),
            created_ms: 0,
            updated_ms: 0,
            refreshed_ms: 0,
            catalog_stamp: String::new(),
        };
        let members = resolve_members(&collection, &catalog);
        assert_eq!(members.len(), 3, "the folder condition matches every entry");
    }

    #[test]
    fn conditions_over_absent_sidecar_fields_never_match() {
        let condition = rule("year", "after", "1900");
        let facts = Facts {
            title: "Anonymous".to_owned(),
            media_type: "movie",
            folder: "/lib".to_owned(),
            path: "/lib/Anonymous.mp4".to_owned(),
            size: 10,
            year: None,
            genre: None,
            duration: None,
        };
        assert!(!matches(
            &serde_json::from_value(condition.clone()).unwrap(),
            &facts
        ));
        let negated = rule("genre", "not_contains", "drama");
        assert!(
            matches(&serde_json::from_value(negated).unwrap(), &facts),
            "a negated condition over an absent field still holds"
        );
    }

    #[test]
    fn sidecars_supply_year_genre_and_duration() {
        let temp = TempDir::new("sidecar");
        let path = temp.0.join("Film.mp4");
        fs::write(&path, b"video").unwrap();
        fs::write(
            temp.0.join("Film.nfo"),
            "<movie><title>Film</title><year>1999</year><genre>Drama</genre><duration>01:30:00</duration></movie>",
        )
        .unwrap();
        let (year, genre, duration) = sidecar_facts(&path);
        assert_eq!(year, Some(1999.0));
        assert_eq!(genre.as_deref(), Some("Drama"));
        assert_eq!(duration, Some(5400.0));

        let missing = temp.0.join("Missing.mp4");
        fs::write(&missing, b"video").unwrap();
        let (year, genre, duration) = sidecar_facts(&missing);
        assert!(year.is_none() && genre.is_none() && duration.is_none());
    }

    #[test]
    fn duration_parsing_accepts_seconds_and_clocks() {
        assert_eq!(parse_duration("90"), Some(90.0));
        assert_eq!(parse_duration("01:30"), Some(90.0));
        assert_eq!(parse_duration("01:30:00"), Some(5400.0));
        assert_eq!(parse_duration("nope"), None);
        assert_eq!(parse_duration("-5"), None);
    }

    #[test]
    fn wav_headers_state_their_own_duration() {
        // A 44.1 kHz mono 16-bit WAV holding one second of silence: the
        // average byte rate is 44.1k samples per second times two bytes
        // per sample, and the data chunk holds exactly one second of it.
        let byte_rate = 44_100u32 * 2;
        let data = vec![0u8; byte_rate as usize];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&44_100u32.to_le_bytes());
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&data);
        use std::io::Cursor;
        assert_eq!(wav_duration_secs(Cursor::new(&bytes)), Some(1.0));
        assert_eq!(wav_duration_secs(Cursor::new(b"not a wav at all")), None);
        bytes.pop();
        assert_eq!(
            wav_duration_secs(Cursor::new(&bytes)),
            None,
            "truncated audio"
        );
        bytes.push(0);
        bytes.splice(36..36, *b"JUNK\x01\0\0\0x\0");
        bytes[4..8].copy_from_slice(&(46 + data.len() as u32).to_le_bytes());
        assert_eq!(wav_duration_secs(Cursor::new(&bytes)), Some(1.0));
    }

    #[test]
    fn nfo_tags_are_read_case_insensitively() {
        let text = "<MOVIE><YEAR>2001</YEAR><GENRE>Space</GENRE></MOVIE>";
        assert_eq!(nfo_tag(text, "year").as_deref(), Some("2001"));
        assert_eq!(nfo_tag(text, "genre").as_deref(), Some("Space"));
        assert_eq!(nfo_tag(text, "studio"), None);
    }

    #[test]
    fn the_store_round_trips_and_refresh_follows_the_library() {
        let temp = TempDir::new("store");
        let config = config(&temp);
        write_catalog(
            &temp,
            vec![movie("/lib/Star Trek First.mp4", "Star Trek First", 100)],
        );
        let created = operation(
            &json!({
                "action": "create",
                "name": "Trek",
                "rules": all(vec![rule("title", "contains", "trek")])
            }),
            &config,
        )
        .expect("the collection is created");
        assert_eq!(created["members"], json!(1));
        let stored: Value =
            serde_json::from_slice(&fs::read(config.store_dir.join(STORE_FILE)).unwrap()).unwrap();
        assert!(stored.get("version").is_none(), "{stored}");
        assert_eq!(stored["collections"][0]["kind"], "dynamic");

        // The library grows; auto-refresh moves the membership on the next
        // read without any explicit refresh request.
        write_catalog(
            &temp,
            vec![
                movie("/lib/Star Trek First.mp4", "Star Trek First", 100),
                movie("/lib/Star Trek Second.mp4", "Star Trek Second", 200),
            ],
        );
        let listed = operation(&json!({"action": "list"}), &config).expect("the list succeeds");
        assert_eq!(listed["collections"][0]["members"], json!(2));
        assert_eq!(
            listed["auto_refreshed"],
            json!(["Trek"]),
            "the stale collection refreshed itself"
        );

        let described = operation(&json!({"action": "describe", "name": "Trek"}), &config)
            .expect("the describe succeeds");
        assert_eq!(described["collection"]["kind"], json!("dynamic"));
        assert_eq!(
            described["collection"]["members"].as_array().unwrap().len(),
            2
        );

        let updated = operation(
            &json!({
                "action": "update",
                "name": "Trek",
                "new_name": "Trek Files",
                "rules": all(vec![rule("title", "contains", "second")])
            }),
            &config,
        )
        .expect("the update succeeds");
        assert_eq!(updated["name"], json!("Trek Files"));
        assert_eq!(updated["members"], json!(1));

        let duplicate = operation(
            &json!({
                "action": "create",
                "name": "Trek Files",
                "rules": rule("title", "contains", "x")
            }),
            &config,
        )
        .expect_err("the name is taken");
        assert!(duplicate.contains("already exists"), "{duplicate}");

        let missing = operation(&json!({"action": "delete", "name": "Nothing"}), &config)
            .expect_err("the collection is missing");
        assert!(missing.contains("Nothing"), "{missing}");

        let deleted = operation(&json!({"action": "delete", "name": "Trek Files"}), &config)
            .expect("the delete succeeds");
        assert_eq!(deleted["collections"], json!(0));
    }

    #[test]
    fn convert_freezes_members_and_export_writes_real_playlists() {
        let temp = TempDir::new("convert");
        let config = config(&temp);
        write_catalog(
            &temp,
            vec![
                movie("/lib/Star Trek First.mp4", "Star Trek First", 100),
                movie("/lib/Star Trek Second.mp4", "Star Trek Second", 200),
            ],
        );
        operation(
            &json!({
                "action": "create",
                "name": "Trek",
                "rules": all(vec![rule("title", "contains", "trek")])
            }),
            &config,
        )
        .expect("the collection is created");

        let converted = operation(
            &json!({"action": "convert", "name": "Trek", "output": "Trek saved"}),
            &config,
        )
        .expect("the convert succeeds");
        assert_eq!(converted["kind"], json!("saved"));
        assert_eq!(converted["members"], json!(2));

        // The saved copy keeps its contents even when the library moves on.
        write_catalog(
            &temp,
            vec![movie("/lib/Star Trek First.mp4", "Star Trek First", 100)],
        );
        let described = operation(
            &json!({"action": "describe", "name": "Trek saved"}),
            &config,
        )
        .expect("the describe succeeds");
        assert_eq!(
            described["collection"]["members"].as_array().unwrap().len(),
            2,
            "a saved collection never loses frozen members"
        );

        let clash = operation(
            &json!({"action": "convert", "name": "Trek", "output": "Trek saved"}),
            &config,
        )
        .expect_err("the target name is taken");
        assert!(clash.contains("overwrite"), "{clash}");

        let m3u = operation(
            &json!({"action": "export", "name": "Trek saved", "format": "m3u"}),
            &config,
        )
        .expect("the m3u export succeeds");
        let text = fs::read_to_string(m3u["path"].as_str().unwrap()).unwrap();
        assert!(text.starts_with("#EXTM3U\n"), "{text}");
        assert!(text.contains("/lib/Star Trek First.mp4"), "{text}");

        let clash = operation(
            &json!({"action": "export", "name": "Trek saved", "format": "m3u"}),
            &config,
        )
        .expect_err("the file exists and overwrite is off");
        assert!(clash.contains("already exists"), "{clash}");

        let pls = operation(
            &json!({"action": "export", "name": "Trek saved", "format": "pls", "overwrite": true}),
            &config,
        )
        .expect("the pls export succeeds");
        let text = fs::read_to_string(pls["path"].as_str().unwrap()).unwrap();
        assert!(text.starts_with("[playlist]\n"), "{text}");
        assert!(text.contains("NumberOfEntries=2"), "{text}");

        let exported = operation(
            &json!({"action": "export", "name": "Trek saved", "format": "json", "output": temp.0.join("out.json").display().to_string()}),
            &config,
        )
        .expect("the json export succeeds");
        let value: Value =
            serde_json::from_str(&fs::read_to_string(exported["path"].as_str().unwrap()).unwrap())
                .unwrap();
        assert_eq!(value["entries"], json!(2));

        // The default export path comes from the runtime setting.
        let config = Config {
            export_format: "pls".to_owned(),
            ..config
        };
        let defaulted = operation(
            &json!({"action": "export", "name": "Trek saved", "overwrite": true}),
            &config,
        )
        .expect("the default export succeeds");
        assert_eq!(defaulted["format"], json!("pls"));
        assert!(
            defaulted["path"]
                .as_str()
                .unwrap()
                .ends_with("trek-saved.pls"),
            "{}",
            defaulted["path"]
        );
    }

    #[test]
    fn status_reports_the_runtime_settings() {
        let temp = TempDir::new("status");
        let config = config(&temp);
        let status = operation(&json!({"action": "status"}), &config).expect("the status succeeds");
        assert_eq!(status["auto_refresh"], json!(true));
        assert_eq!(status["export_format"], json!("m3u"));
        assert_eq!(status["collections"], json!(0));
        assert_eq!(
            status["store_dir"],
            json!(config.store_dir.display().to_string())
        );
    }

    #[test]
    fn refresh_all_stale_follows_the_library_without_a_request() {
        let temp = TempDir::new("auto");
        let config = config(&temp);
        write_catalog(&temp, vec![movie("/lib/One.mp4", "One", 10)]);
        operation(
            &json!({
                "action": "create",
                "name": "All",
                "rules": rule("media_type", "equals", "movie")
            }),
            &config,
        )
        .expect("the collection is created");
        write_catalog(
            &temp,
            vec![
                movie("/lib/One.mp4", "One", 10),
                movie("/lib/Two.mp4", "Two", 20),
            ],
        );
        let refreshed = refresh_all_stale(&config).expect("the refresh succeeds");
        assert_eq!(refreshed, 1);
        let listed = operation(&json!({"action": "list"}), &config).expect("the list succeeds");
        assert_eq!(listed["collections"][0]["members"], json!(2));

        let config = Config {
            auto_refresh: false,
            ..config
        };
        write_catalog(
            &temp,
            vec![
                movie("/lib/One.mp4", "One", 10),
                movie("/lib/Two.mp4", "Two", 20),
                movie("/lib/Three.mp4", "Three", 30),
            ],
        );
        assert_eq!(refresh_all_stale(&config).unwrap(), 0);
        let listed = operation(&json!({"action": "list"}), &config).expect("the list succeeds");
        assert_eq!(
            listed["collections"][0]["members"],
            json!(2),
            "with auto-refresh off the membership stands still"
        );
        assert_eq!(listed["collections"][0]["stale"], json!(true));
    }

    #[test]
    fn previous_store_is_read_only_and_never_replaces_an_empty_current_store() {
        let _lock = crate::overrides::test_env_lock();
        let _home = crate::overrides::TestDataDir::new("collection-migration");
        let (current, previous) = crate::settings_registry::collection_store_dirs();
        let temp = TempDir::new("catalog");
        let mut config = config(&temp);
        config.store_dir = current.clone();
        write_catalog(&temp, vec![movie("/lib/One.mp4", "One", 10)]);
        operation(
            &json!({"action":"create", "name":"Films", "rules":rule("title","equals","One")}),
            &config,
        )
        .unwrap();
        fs::rename(&current, &previous).unwrap();
        let original = fs::read(previous.join(STORE_FILE)).unwrap();
        let status = operation(&json!({"action":"status"}), &config).unwrap();
        assert_eq!(status["dynamic"], 1);
        let export = json!({"action":"export", "name":"Films", "overwrite":true,
                            "output":previous.join(STORE_FILE)});
        assert!(operation(&export, &config).is_err());
        operation(&json!({"action":"delete","name":"Films"}), &config).unwrap();
        let status = operation(&json!({"action":"status"}), &config).unwrap();
        assert_eq!(status["collections"], 0);
        assert!(current.join(STORE_FILE).is_file());
        assert_eq!(fs::read(previous.join(STORE_FILE)).unwrap(), original);
    }

    #[test]
    fn damaged_stores_are_refused_honestly() {
        let temp = TempDir::new("damaged");
        let config = config(&temp);
        fs::create_dir_all(&config.store_dir).unwrap();
        fs::write(config.store_dir.join("collections.json"), "{broken").unwrap();
        let error =
            operation(&json!({"action": "status"}), &config).expect_err("the store is damaged");
        assert!(error.contains("cannot be read"), "{error}");
    }

    #[test]
    fn damaged_rules_are_never_rewritten_as_a_frozen_collection() {
        let temp = TempDir::new("broken-rules");
        let config = config(&temp);
        operation(
            &json!({"action":"create", "name":"One", "rules":rule("title","equals","One")}),
            &config,
        )
        .unwrap();
        let file = config.store_dir.join(STORE_FILE);
        let mut store: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
        store["collections"][0]["rules"] = json!({"kind":"broken"});
        fs::write(&file, store.to_string()).unwrap();
        assert!(refresh_all_stale(&config).is_err());
        assert_eq!(fs::read_to_string(file).unwrap(), store.to_string());
    }

    #[test]
    fn size_validation_requires_exact_unsigned_byte_integers() {
        for valid in ["0", "42", " 9007199254740993 ", "18446744073709551615"] {
            validate_rule_tree(&rule("size", "equals", valid))
                .unwrap_or_else(|error| panic!("'{valid}' should be accepted: {error}"));
        }
        for invalid in [
            "-1",
            "+10",
            "10.5",
            "10.0",
            "1e16",
            "18446744073709551616",
            "NaN",
            "inf",
            "bytes",
        ] {
            let error = validate_rule_tree(&rule("size", "equals", invalid))
                .expect_err(&format!("'{invalid}' must be refused"));
            assert!(
                error.contains(invalid) && error.contains("whole number of bytes"),
                "{error}"
            );
        }
    }

    #[test]
    fn size_predicates_compare_exact_64_bit_byte_counts() {
        let temp = TempDir::new("exact-size");
        let config = config(&temp);
        let boundary = 1u64 << 53; // 9007199254740992
        let boundary_plus_one = boundary + 1; // 9007199254740993 (same f64 as 2^53)
        let boundary_plus_two = boundary + 2; // 9007199254740994
        let near_max = u64::MAX - 1;
        let max = u64::MAX;
        write_catalog(
            &temp,
            vec![
                movie("/lib/Boundary.mp4", "Boundary", boundary),
                movie("/lib/BoundaryPlusOne.mp4", "BoundaryPlusOne", boundary_plus_one),
                movie("/lib/BoundaryPlusTwo.mp4", "BoundaryPlusTwo", boundary_plus_two),
                movie("/lib/NearMax.mp4", "NearMax", near_max),
                movie("/lib/Max.mp4", "Max", max),
            ],
        );

        let selected = |name: &str, op: &str, wanted: u64| -> Vec<u64> {
            let created = operation(
                &json!({
                    "action": "create",
                    "name": name,
                    "rules": rule("size", op, &wanted.to_string()),
                }),
                &config,
            )
            .expect("the exact byte-size collection is created");
            let mut sizes: Vec<u64> = created["member_list"]
                .as_array()
                .unwrap()
                .iter()
                .map(|member| member["size"].as_u64().unwrap())
                .collect();
            sizes.sort_unstable();
            sizes
        };

        assert_eq!(
            selected("eq_plus_one", "equals", boundary_plus_one),
            vec![boundary_plus_one]
        );
        assert_eq!(
            selected("ne_plus_one", "not_equals", boundary_plus_one),
            vec![boundary, boundary_plus_two, near_max, max]
        );
        assert_eq!(
            selected("before_plus_one", "before", boundary_plus_one),
            vec![boundary]
        );
        assert_eq!(
            selected("after_boundary", "after", boundary),
            vec![boundary_plus_one, boundary_plus_two, near_max, max]
        );
        assert_eq!(
            selected("at_least_plus_one", "at_least", boundary_plus_one),
            vec![boundary_plus_one, boundary_plus_two, near_max, max]
        );
        assert_eq!(
            selected("at_most_boundary", "at_most", boundary),
            vec![boundary]
        );
        assert_eq!(selected("eq_max", "equals", max), vec![max]);
        assert_eq!(
            selected("before_max", "before", max),
            vec![boundary, boundary_plus_one, boundary_plus_two, near_max]
        );
    }

    #[test]
    fn saved_defaults_pass_validation() {
        validate_defaults(&json!({"action": "list"})).expect("the standing default passes");
        validate_defaults(&json!({
            "action": "create",
            "rules": all(vec![rule("title", "contains", "x")])
        }))
        .expect("a standing rule shape passes");
        let error =
            validate_defaults(&json!({"action": "fly"})).expect_err("the action is unknown");
        assert!(error.contains("fly"), "{error}");
    }
}
