//! User-installable processing extensions.
//!
//! A processing extension is a small piece of code a user installs that
//! supplies a custom frame source, a video filter or an audio filter. The
//! product defines one stable C-compatible interface for all three
//! ([`abi`]), so an extension needs no scripting runtime and no third-party
//! plugin framework, and every extension runs in its own worker process
//! ([`worker`]) so a faulty one cannot crash recording or preview.
//!
//! Users install, enable, order and save extensions through the
//! `processing_extensions` operation. Installed extensions and their runtime
//! settings live in a store under the product's data directory, so a setting
//! survives a restart and a fault bypasses the extension instead of ending
//! the run.

pub mod abi;
pub mod builtin;
pub mod library;
pub mod media;
pub mod worker;

use crate::disc::R;
use crate::memory_budget::{self, BudgetPolicy, HostMemoryLease, ResourceMode, UNBOUNDED_CEILING};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// The operation name the command line, the served surface and the settings
/// registry all use.
pub const NAME: &str = "processing_extensions";

/// The actions the operation carries.
pub const ACTIONS: [&str; 8] = [
    "list",
    "install",
    "remove",
    "enable",
    "disable",
    "order",
    "save",
    "process",
];

/// The longest identifier an extension may carry.
const MAX_ID: usize = 64;
/// The most runtime settings one extension may declare.
const MAX_PARAMETERS: usize = 32;
/// The worker budget a run waits on before it bypasses an extension.
const DEFAULT_TIMEOUT_MS: u64 = 30_000;

/// What an extension supplies to a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionKind {
    /// Generates pictures instead of reading them.
    FrameSource,
    /// Transforms pictures.
    VideoFilter,
    /// Transforms sound.
    AudioFilter,
}

impl ExtensionKind {
    /// The spellings a manifest or a request may use.
    pub const ALL: [&'static str; 3] = ["frame_source", "video_filter", "audio_filter"];

    /// Reads a kind from its manifest or request spelling.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "frame_source" => Ok(Self::FrameSource),
            "video_filter" => Ok(Self::VideoFilter),
            "audio_filter" => Ok(Self::AudioFilter),
            other => Err(format!(
                "Unknown extension kind {other}; use one of {}",
                Self::ALL.join(", ")
            )),
        }
    }

    /// The spelling a report or a manifest uses.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FrameSource => "frame_source",
            Self::VideoFilter => "video_filter",
            Self::AudioFilter => "audio_filter",
        }
    }

    /// The number the C interface carries for this kind.
    pub fn as_u32(self) -> u32 {
        match self {
            Self::FrameSource => 0,
            Self::VideoFilter => 1,
            Self::AudioFilter => 2,
        }
    }
}

/// How a runtime setting is interpreted by the interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParameterKind {
    /// A real number.
    Float,
    /// A whole number.
    Integer,
}

/// Where an extension's code comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Payload {
    /// Shipped with the product.
    #[serde(rename = "builtin")]
    BuiltIn,
    /// A library the user installed.
    Library,
}

impl Payload {
    /// Reads a payload from its manifest spelling.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "builtin" => Ok(Self::BuiltIn),
            "library" => Ok(Self::Library),
            other => Err(format!(
                "Unknown extension payload {other}; use builtin or library"
            )),
        }
    }

    /// The spelling a report or a manifest uses.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BuiltIn => "builtin",
            Self::Library => "library",
        }
    }
}

/// One runtime setting an extension declares.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExtensionParameter {
    /// The name an extension reads this setting under.
    pub name: String,
    /// How the value is interpreted.
    pub kind: ParameterKind,
    /// The value used when the user has not saved one.
    pub default: f64,
    /// The smallest value the interface accepts.
    pub minimum: f64,
    /// The largest value the interface accepts.
    pub maximum: f64,
    /// The unit the value is expressed in, when it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// What the setting controls, for the panel and the report.
    #[serde(default)]
    pub description: String,
}

/// What an installed extension is and how it is reached.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExtensionManifest {
    /// The identifier the store, the command line and the panel use.
    pub id: String,
    /// The name the panel shows.
    pub name: String,
    /// What the extension supplies.
    pub kind: ExtensionKind,
    /// Where the code comes from.
    pub payload: Payload,
    /// The library file carrying the code, when the payload is a library.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library: Option<String>,
    /// The interface revision the extension was written against.
    #[serde(default = "default_abi")]
    pub abi: u32,
    /// The runtime settings the extension declares.
    #[serde(default)]
    pub parameters: Vec<ExtensionParameter>,
    /// The picture width a frame source produces, when it declares one.
    #[serde(default)]
    pub width: u32,
    /// The picture height a frame source produces, when it declares one.
    #[serde(default)]
    pub height: u32,
    /// The number of frames a frame source produces, when it declares one.
    #[serde(default)]
    pub frames: u64,
    /// Whether this extension is purely stateless (output for each frame or
    /// sample depends only on its inputs and stream coordinates, with no
    /// cross-frame or cross-sample recurrence state). Built-in extensions
    /// default to `true`; user-installed libraries default to `false` so
    /// stateful filters execute sequentially on one persistent worker process
    /// and produce identical output regardless of requested worker count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stateless: Option<bool>,
}

impl ExtensionManifest {
    /// Reports whether this extension can safely process independent frame
    /// ranges or audio stripes in parallel across multiple worker processes.
    pub fn is_stateless(&self) -> bool {
        self.stateless.unwrap_or(self.payload == Payload::BuiltIn)
    }
}

fn default_abi() -> u32 {
    abi::ABI_VERSION
}

/// An installed extension together with the state the user gave it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstalledExtension {
    /// What the extension is and how it is reached.
    pub manifest: ExtensionManifest,
    /// Whether the extension takes part in a run.
    pub enabled: bool,
    /// The position the extension holds in a chain.
    pub order: usize,
    /// The runtime settings the user saved for this extension.
    #[serde(default)]
    pub settings: BTreeMap<String, f64>,
}

/// The installed extensions, in chain order.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Store {
    /// Every installed extension.
    #[serde(default)]
    pub extensions: Vec<InstalledExtension>,
}

impl Store {
    /// The extension carrying `id`, when it is installed.
    pub fn find(&self, id: &str) -> Option<&InstalledExtension> {
        self.extensions.iter().find(|entry| entry.manifest.id == id)
    }

    /// The extensions that take part in a run, in chain order.
    pub fn enabled(&self) -> Vec<&InstalledExtension> {
        let mut selected: Vec<&InstalledExtension> =
            self.extensions.iter().filter(|entry| entry.enabled).collect();
        selected.sort_by_key(|entry| entry.order);
        selected
    }

    /// The runtime settings an extension runs with: the declared defaults
    /// with the settings the user saved laid over them.
    pub fn values(&self, entry: &InstalledExtension) -> BTreeMap<String, f64> {
        let mut values = BTreeMap::new();
        for parameter in &entry.manifest.parameters {
            values.insert(
                parameter.name.clone(),
                entry.settings.get(&parameter.name).copied().unwrap_or(parameter.default),
            );
        }
        values
    }
}

/// The directory the installed extensions and their store live in.
pub fn store_directory() -> PathBuf {
    crate::queue::home().join("processing_extensions")
}

/// The file the installed extensions and their settings are persisted in.
pub fn store_path() -> PathBuf {
    store_directory().join("store.json")
}

/// Resolves a library file name to the copy installed inside the product's
/// extension store, always returning a path with a directory component so the
/// platform loader opens the installed file instead of searching system paths.
pub fn installed_library_path(library: &str) -> PathBuf {
    let raw = Path::new(library);
    let path = if raw.is_absolute() || raw.components().count() > 1 {
        raw.to_path_buf()
    } else {
        store_directory().join(raw)
    };
    if path.is_absolute() {
        path
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        Path::new(".").join(path)
    }
}

/// Reads the store, treating a missing store as an empty one.
pub fn load_store() -> R<Store> {
    let path = store_path();
    match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|error| format!("Read {}: {error}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Store::default()),
        Err(error) => Err(format!("Read {}: {error}", path.display())),
    }
}

/// Persists the store, creating its directory when needed.
pub fn save_store(store: &Store) -> R<()> {
    let directory = store_directory();
    std::fs::create_dir_all(&directory)
        .map_err(|error| format!("Create {}: {error}", directory.display()))?;
    let bytes = serde_json::to_vec_pretty(store)
        .map_err(|error| format!("Encode the extension store: {error}"))?;
    std::fs::write(store_path(), bytes).map_err(|error| format!("Write {}: {error}", store_path().display()))
}

/// Whether `text` is an identifier the store accepts.
fn valid_id(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= MAX_ID
        && text
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_' || byte == b'-')
}

/// Checks one declared runtime setting.
fn valid_parameter(parameter: &ExtensionParameter, seen: &mut Vec<String>) -> R<()> {
    if parameter.name.is_empty() || parameter.name.len() > 64 {
        return Err("An extension parameter needs a name of 1 to 64 characters".into());
    }
    if !parameter
        .name
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return Err(format!(
            "The extension parameter {} uses a character other than a letter, a digit or an underscore",
            parameter.name
        ));
    }
    if seen.contains(&parameter.name) {
        return Err(format!(
            "The extension declares the parameter {} twice",
            parameter.name
        ));
    }
    seen.push(parameter.name.clone());
    if !parameter.minimum.is_finite() || !parameter.maximum.is_finite() || !parameter.default.is_finite()
    {
        return Err(format!(
            "The extension parameter {} carries a value that is not a number",
            parameter.name
        ));
    }
    if parameter.minimum > parameter.maximum {
        return Err(format!(
            "The extension parameter {} allows a minimum above its maximum",
            parameter.name
        ));
    }
    if parameter.default < parameter.minimum || parameter.default > parameter.maximum {
        return Err(format!(
            "The extension parameter {} defaults outside the range it allows",
            parameter.name
        ));
    }
    if parameter.kind == ParameterKind::Integer && parameter.default.fract() != 0.0 {
        return Err(format!(
            "The extension parameter {} defaults to a fraction of an integer",
            parameter.name
        ));
    }
    Ok(())
}

/// Checks a manifest before it enters the store.
pub fn validate_manifest(manifest: &ExtensionManifest) -> R<()> {
    if !valid_id(&manifest.id) {
        return Err(format!(
            "The extension id {} must be 1 to {MAX_ID} lower-case letters, digits, underscores or hyphens",
            manifest.id
        ));
    }
    if manifest.name.trim().is_empty() {
        return Err("An extension needs a name".into());
    }
    if manifest.name.chars().count() > 120 {
        return Err("An extension name may not exceed 120 characters".into());
    }
    if manifest.abi != abi::ABI_VERSION {
        return Err(format!(
            "{} was written for extension ABI version {} instead of {}",
            manifest.id,
            manifest.abi,
            abi::ABI_VERSION
        ));
    }
    if manifest.parameters.len() > MAX_PARAMETERS {
        return Err(format!(
            "{} declares more than {MAX_PARAMETERS} runtime settings",
            manifest.id
        ));
    }
    let mut seen: Vec<String> = Vec::new();
    for parameter in &manifest.parameters {
        valid_parameter(parameter, &mut seen)?;
    }
    match manifest.payload {
        Payload::BuiltIn => {
            if manifest.library.is_some() {
                return Err(format!(
                    "{} is a built-in extension and names a library",
                    manifest.id
                ));
            }
            if builtin::manifest(&manifest.id).is_none() {
                return Err(format!(
                    "{} is not one of the built-in extensions the product ships ({})",
                    manifest.id,
                    builtin::BUILT_IN_IDS.join(", ")
                ));
            }
        }
        Payload::Library => {
            let library = manifest
                .library
                .as_deref()
                .filter(|library| !library.trim().is_empty())
                .ok_or_else(|| format!("{} names no library", manifest.id))?;
            if Path::new(library).is_absolute() || library.contains('/') || library.contains('\\') {
                return Err(format!(
                    "{} names the library {library}, which must sit beside its manifest",
                    manifest.id
                ));
            }
            if !library::is_library(Path::new(library)) {
                return Err(format!(
                    "{} names {library}, which is not one of {}",
                    manifest.id,
                    library::library_suffixes().join(", ")
                ));
            }
        }
    }
    Ok(())
}

/// Reads a manifest out of a request or a file.
pub fn read_manifest(value: &Value) -> R<ExtensionManifest> {
    let manifest = serde_json::from_value::<ExtensionManifest>(value.clone())
        .map_err(|error| format!("The extension manifest is malformed: {error}"))?;
    validate_manifest(&manifest)?;
    Ok(manifest)
}

/// The runtime settings a saved request carries for one extension.
fn saved_settings(
    entry: &InstalledExtension,
    parameters: &Value,
) -> R<BTreeMap<String, f64>> {
    let object = parameters
        .as_object()
        .ok_or_else(|| "Provide the settings as an object of name and value pairs".to_string())?;
    let mut settings = BTreeMap::new();
    for (name, value) in object {
        let declared = entry
            .manifest
            .parameters
            .iter()
            .find(|parameter| parameter.name == *name)
            .ok_or_else(|| format!("{} declares no parameter {name}", entry.manifest.id))?;
        let number = value
            .as_f64()
            .or_else(|| value.as_str().and_then(|text| text.parse::<f64>().ok()))
            .ok_or_else(|| format!("The value saved for {name} is not a number"))?;
        if !number.is_finite() {
            return Err(format!("The value saved for {name} is not a number"));
        }
        if declared.kind == ParameterKind::Integer && number.fract() != 0.0 {
            return Err(format!("The value saved for {name} is not a whole number"));
        }
        if number < declared.minimum || number > declared.maximum {
            return Err(format!(
                "The value saved for {name} falls outside {} to {}",
                declared.minimum, declared.maximum
            ));
        }
        settings.insert(name.clone(), number);
    }
    Ok(settings)
}

/// Reads a required text field.
fn text(request: &Value, key: &str) -> R<String> {
    request
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("Provide {key}"))
}

/// Reads an optional text field.
fn optional_text(request: &Value, key: &str) -> Option<String> {
    request
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

/// Reads an identifier list, in the order the request gives them.
fn identifier_list(request: &Value, key: &str) -> R<Vec<String>> {
    let raw = match request.get(key) {
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(str::to_string)
                    .ok_or_else(|| format!("Every {key} entry must be a non-empty string"))
            })
            .collect::<R<Vec<_>>>()?,
        Some(Value::String(value)) => value
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(str::to_string)
            .collect(),
        _ => return Err(format!("Provide {key}")),
    };
    if raw.is_empty() {
        return Err(format!("Provide {key}"));
    }
    Ok(raw)
}

/// Reads an unsigned field, falling back to `fallback` when it is absent.
fn unsigned(request: &Value, key: &str, fallback: u64) -> R<u64> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(value) => value
            .as_u64()
            .ok_or_else(|| format!("{key} must be a whole number of zero or more")),
    }
}

/// Reads a real field, falling back to `fallback` when it is absent.
fn real(request: &Value, key: &str, fallback: f64) -> R<f64> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| format!("{key} must be a number")),
    }
}

/// Reads a switch.
fn flag(request: &Value, key: &str) -> bool {
    request.get(key).and_then(Value::as_bool).unwrap_or(false)
}

/// One extension as a run saw it.
struct RunReport {
    id: String,
    name: String,
    kind: ExtensionKind,
    state: &'static str,
    workers: usize,
    applied: usize,
    bypassed: usize,
    abi_table_size: Option<usize>,
    message: Option<String>,
}

impl RunReport {
    fn json(&self) -> Value {
        let mut entry = json!({
            "id": self.id,
            "name": self.name,
            "kind": self.kind.as_str(),
            "state": self.state,
            "workers": self.workers,
            "applied": self.applied,
            "bypassed": self.bypassed,
        });
        if let Some(table_size) = self.abi_table_size {
            entry["abi_table_size"] = json!(table_size);
        }
        if let Some(message) = &self.message {
            entry["message"] = json!(message);
        }
        entry
    }
}

/// Runs the `processing_extensions` operation.
pub fn operation(request: &Value, cancel: &AtomicBool) -> R<Value> {
    let action = optional_text(request, "action").unwrap_or_else(|| "list".to_string());
    match action.as_str() {
        "list" => list(request),
        "install" => install(request),
        "remove" => remove(request),
        "enable" => set_enabled(request, true),
        "disable" => set_enabled(request, false),
        "order" => order(request),
        "save" => save(request),
        "process" => process(request, cancel),
        other => Err(format!(
            "Unknown processing extension action {other}; use one of {}",
            ACTIONS.join(", ")
        )),
    }
}

/// Reports what is installed, which shipped built-in extensions are available,
/// and how each extension is configured. Optional `kind` and `payload` fields
/// filter both the installed list and the built-in catalog.
pub fn list(request: &Value) -> R<Value> {
    let kind_filter = match optional_text(request, "kind") {
        Some(raw) if !raw.eq_ignore_ascii_case("all") => Some(ExtensionKind::parse(&raw)?),
        _ => None,
    };
    let payload_filter = match optional_text(request, "payload") {
        Some(raw) if !raw.eq_ignore_ascii_case("all") => Some(Payload::parse(&raw)?),
        _ => None,
    };
    let store = load_store()?;
    let extensions: Vec<Value> = store
        .extensions
        .iter()
        .filter(|entry| kind_filter.is_none_or(|kind| entry.manifest.kind == kind))
        .filter(|entry| payload_filter.is_none_or(|payload| entry.manifest.payload == payload))
        .map(describe)
        .collect();
    let builtins: Vec<Value> = if payload_filter.is_none_or(|payload| payload == Payload::BuiltIn) {
        builtin::BUILT_IN_IDS
            .iter()
            .filter_map(|id| builtin::manifest(id))
            .filter(|manifest| kind_filter.is_none_or(|kind| manifest.kind == kind))
            .map(|manifest| {
                let installed = store.find(&manifest.id).is_some();
                describe_builtin(&manifest, installed)
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut response = json!({
        "operation": NAME,
        "action": "list",
        "store": store_path().display().to_string(),
        "count": extensions.len(),
        "extensions": extensions,
        "builtins": builtins,
        "available_kinds": ExtensionKind::ALL,
    });
    if let Some(kind) = kind_filter {
        response["kind_filter"] = json!(kind.as_str());
    }
    if let Some(payload) = payload_filter {
        response["payload_filter"] = json!(payload.as_str());
    }
    Ok(response)
}

/// One shipped built-in extension as the catalog reports it.
fn describe_builtin(manifest: &ExtensionManifest, installed: bool) -> Value {
    json!({
        "id": manifest.id,
        "name": manifest.name,
        "kind": manifest.kind.as_str(),
        "payload": manifest.payload.as_str(),
        "abi": manifest.abi,
        "stateless": manifest.is_stateless(),
        "installed": installed,
        "parameters": manifest.parameters.iter().map(|parameter| json!({
            "name": parameter.name,
            "kind": if parameter.kind == ParameterKind::Float { "float" } else { "integer" },
            "default": parameter.default,
            "minimum": parameter.minimum,
            "maximum": parameter.maximum,
            "unit": parameter.unit,
            "description": parameter.description,
        })).collect::<Vec<_>>(),
    })
}

/// One installed extension as a report or a panel sees it.
fn describe(entry: &InstalledExtension) -> Value {
    json!({
        "id": entry.manifest.id,
        "name": entry.manifest.name,
        "kind": entry.manifest.kind.as_str(),
        "payload": entry.manifest.payload.as_str(),
        "library": entry.manifest.library,
        "abi": entry.manifest.abi,
        "stateless": entry.manifest.is_stateless(),
        "enabled": entry.enabled,
        "order": entry.order,
        "parameters": entry.manifest.parameters.iter().map(|parameter| json!({
            "name": parameter.name,
            "kind": if parameter.kind == ParameterKind::Float { "float" } else { "integer" },
            "default": parameter.default,
            "minimum": parameter.minimum,
            "maximum": parameter.maximum,
            "unit": parameter.unit,
            "description": parameter.description,
        })).collect::<Vec<_>>(),
        "settings": entry.settings.iter().map(|(name, value)| json!({"name": name, "value": value})).collect::<Vec<_>>(),
    })
}

/// Fills in the parts of a shipped example's manifest the user did not
/// restate, so installing one of them is a single identifier.
///
/// Anything the manifest does state wins, so a user can still restate a name
/// or refuse a revision of the interface.
fn merge_shipped_fields(document: &Value) -> R<Value> {
    if let Some(kind) = document.get("kind").and_then(Value::as_str) {
        ExtensionKind::parse(kind)?;
    }
    let payload = match document.get("payload").and_then(Value::as_str) {
        Some(raw) => Payload::parse(raw)?,
        None => Payload::BuiltIn,
    };
    let Some(id) = document.get("id").and_then(Value::as_str) else {
        return Ok(document.clone());
    };
    if payload != Payload::BuiltIn {
        return Ok(document.clone());
    }
    let Some(shipped) = builtin::manifest(id) else {
        return Err(format!(
            "{id} is not one of the built-in extensions the product ships ({})",
            builtin::BUILT_IN_IDS.join(", ")
        ));
    };
    let mut merged =
        serde_json::to_value(&shipped).map_err(|error| format!("Read the shipped manifest: {error}"))?;
    let Some(restated) = merged.as_object_mut() else {
        return Ok(document.clone());
    };
    if let Value::Object(values) = document {
        for (key, value) in values {
            restated.insert(key.clone(), value.clone());
        }
    }
    Ok(merged)
}

/// Returns the store-local file name for an extension's installed library.
///
/// Because every valid extension id consists only of lower-case ASCII letters,
/// digits, underscores and hyphens (never `.`), prefixing `{id}.` guarantees
/// distinct extensions never share the same stored library file name.
fn stored_library_name(id: &str, library: &str) -> String {
    let prefix = format!("{id}.");
    if library.starts_with(&prefix) {
        library.to_string()
    } else {
        format!("{prefix}{library}")
    }
}

/// Reports whether any installed library extension in `store` other than
/// `exclude_id` references the same installed library path as `library`.
fn library_referenced_by_other(
    store: &Store,
    exclude_id: Option<&str>,
    library: &str,
) -> bool {
    let target = installed_library_path(library);
    let target_canon = std::fs::canonicalize(&target).ok();
    store.extensions.iter().any(|entry| {
        if entry.manifest.payload != Payload::Library {
            return false;
        }
        if exclude_id.is_some_and(|id| entry.manifest.id == id) {
            return false;
        }
        let Some(other) = entry.manifest.library.as_deref() else {
            return false;
        };
        if other == library {
            return true;
        }
        let other_path = installed_library_path(other);
        if other_path == target {
            return true;
        }
        if let (Some(a), Ok(b)) = (&target_canon, std::fs::canonicalize(&other_path)) {
            return a == &b;
        }
        false
    })
}

/// Removes a store-local library file only when no remaining extension in
/// `store` still references it.
fn remove_unreferenced_library(store: &Store, directory: &Path, library: &str) {
    if library_referenced_by_other(store, None, library) {
        return;
    }
    let path = Path::new(library);
    if !path.is_absolute() && path.components().count() == 1 {
        let _ = std::fs::remove_file(directory.join(path));
    }
}

/// Installs an extension from a manifest file or installs a shipped built-in
/// extension directly by its `id`.
fn install(request: &Value) -> R<Value> {
    let (manifest_path, mut manifest) = if let Some(path_text) = optional_text(request, "manifest")
    {
        let manifest_path = PathBuf::from(path_text);
        let bytes = std::fs::read(&manifest_path)
            .map_err(|error| format!("Read {}: {error}", manifest_path.display()))?;
        let document: Value = serde_json::from_slice(&bytes).map_err(|error| {
            format!(
                "The manifest {} is malformed: {error}",
                manifest_path.display()
            )
        })?;
        let document = merge_shipped_fields(&document)?;
        let manifest = read_manifest(&document)?;
        (Some(manifest_path), manifest)
    } else if let Some(id) = optional_text(request, "id") {
        let Some(shipped) = builtin::manifest(&id) else {
            return Err(format!(
                "{id} is not one of the built-in extensions the product ships ({})",
                builtin::BUILT_IN_IDS.join(", ")
            ));
        };
        validate_manifest(&shipped)?;
        (None, shipped)
    } else {
        return Err(format!(
            "Provide manifest or a built-in id ({})",
            builtin::BUILT_IN_IDS.join(", ")
        ));
    };
    let mut store = load_store()?;
    let directory = store_directory();
    std::fs::create_dir_all(&directory)
        .map_err(|error| format!("Create {}: {error}", directory.display()))?;
    let target = directory.join(format!("{}.json", manifest.id));
    if manifest.payload == Payload::Library {
        let library = manifest.library.clone().unwrap_or_default();
        let source = manifest_path
            .as_deref()
            .and_then(Path::parent)
            .unwrap_or_else(|| Path::new("."))
            .join(&library);
        if !source.is_file() {
            return Err(format!(
                "{} names the library {}, which sits beside it and is missing",
                manifest.id,
                source.display()
            ));
        }
        let stored_name = stored_library_name(&manifest.id, &library);
        if library_referenced_by_other(&store, Some(&manifest.id), &stored_name) {
            return Err(format!(
                "{} cannot install {}: another installed extension already uses that library path",
                manifest.id, stored_name
            ));
        }
        let installed = directory.join(&stored_name);
        let same_file = match (std::fs::canonicalize(&source), std::fs::canonicalize(&installed)) {
            (Ok(src), Ok(dst)) => src == dst,
            _ => false,
        };
        if !same_file {
            std::fs::copy(&source, &installed).map_err(|error| {
                format!("Install {}: {error}", installed.display())
            })?;
        }
        manifest.library = Some(stored_name);
    }
    std::fs::write(&target, serde_json::to_vec_pretty(&manifest).map_err(|error| error.to_string())?)
        .map_err(|error| format!("Install {}: {error}", target.display()))?;

    if let Some(position) = store
        .extensions
        .iter()
        .position(|entry| entry.manifest.id == manifest.id)
    {
        // Replacing the manifest keeps the settings and the position the user
        // gave the extension, so a reinstall never resets a tuned chain.
        let previous_library = if store.extensions[position].manifest.payload == Payload::Library {
            store.extensions[position].manifest.library.clone()
        } else {
            None
        };
        let current_library = if manifest.payload == Payload::Library {
            manifest.library.clone()
        } else {
            None
        };
        let id = manifest.id.clone();
        store.extensions[position].manifest = manifest;
        save_store(&store)?;
        if let Some(old_library) = previous_library {
            if current_library.as_deref() != Some(old_library.as_str()) {
                remove_unreferenced_library(&store, &directory, &old_library);
            }
        }
        return Ok(json!({
            "operation": NAME,
            "action": "install",
            "id": id,
            "replaced": true,
            "extensions": store.extensions.iter().map(describe).collect::<Vec<_>>(),
        }));
    }
    let order = store.extensions.iter().map(|entry| entry.order).max().unwrap_or(0) + 1;
    store.extensions.push(InstalledExtension {
        manifest,
        enabled: true,
        order,
        settings: BTreeMap::new(),
    });
    save_store(&store)?;
    Ok(json!({
        "operation": NAME,
        "action": "install",
        "id": store.extensions.last().map(|entry| entry.manifest.id.clone()).unwrap_or_default(),
        "replaced": false,
        "extensions": store.extensions.iter().map(describe).collect::<Vec<_>>(),
    }))
}

/// Removes an installed extension.
fn remove(request: &Value) -> R<Value> {
    let id = text(request, "id")?;
    let mut store = load_store()?;
    let position = store
        .extensions
        .iter()
        .position(|entry| entry.manifest.id == id)
        .ok_or_else(|| format!("{id} is not installed"))?;
    let removed = store.extensions.remove(position);
    let directory = store_directory();
    if let Payload::Library = removed.manifest.payload {
        if let Some(library) = &removed.manifest.library {
            remove_unreferenced_library(&store, &directory, library);
        }
    }
    let _ = std::fs::remove_file(directory.join(format!("{}.json", removed.manifest.id)));
    save_store(&store)?;
    Ok(json!({
        "operation": NAME,
        "action": "remove",
        "id": id,
        "extensions": store.extensions.iter().map(describe).collect::<Vec<_>>(),
    }))
}

/// Turns an extension on or off.
fn set_enabled(request: &Value, enabled: bool) -> R<Value> {
    let id = text(request, "id")?;
    let mut store = load_store()?;
    let position = store
        .extensions
        .iter()
        .position(|entry| entry.manifest.id == id)
        .ok_or_else(|| format!("{id} is not installed"))?;
    store.extensions[position].enabled = enabled;
    save_store(&store)?;
    Ok(json!({
        "operation": NAME,
        "action": if enabled { "enable" } else { "disable" },
        "id": id,
        "enabled": enabled,
        "extensions": store.extensions.iter().map(describe).collect::<Vec<_>>(),
    }))
}

/// Puts the installed extensions in the order a run follows.
fn order(request: &Value) -> R<Value> {
    let requested = identifier_list(request, "ids")?;
    let mut store = load_store()?;
    if requested.len() != store.extensions.len() {
        return Err(format!(
            "The order names {} extensions but {} are installed",
            requested.len(),
            store.extensions.len()
        ));
    }
    let mut seen = Vec::with_capacity(requested.len());
    for id in &requested {
        if !store.extensions.iter().any(|entry| &entry.manifest.id == id) {
            return Err(format!("{id} is not installed"));
        }
        if seen.contains(id) {
            return Err(format!("{id} appears twice in the order"));
        }
        seen.push(id.clone());
    }
    for (order, id) in requested.iter().enumerate() {
        if let Some(entry) = store.extensions.iter_mut().find(|entry| &entry.manifest.id == id) {
            entry.order = order;
        }
    }
    store
        .extensions
        .sort_by_key(|entry| (entry.order, entry.manifest.id.clone()));
    save_store(&store)?;
    Ok(json!({
        "operation": NAME,
        "action": "order",
        "ids": requested,
        "extensions": store.extensions.iter().map(describe).collect::<Vec<_>>(),
    }))
}

/// Saves the runtime settings a user gave one extension.
fn save(request: &Value) -> R<Value> {
    let id = text(request, "id")?;
    let parameters = request
        .get("parameters")
        .filter(|value| !value.is_null())
        .ok_or_else(|| "Provide the settings to save".to_string())?;
    // The panel and the command line carry one text box, so a JSON object
    // reaches this operation as text and is parsed here rather than refused.
    let parameters = match parameters {
        Value::String(body) if !body.trim().is_empty() => serde_json::from_str(body)
            .map_err(|error| format!("The saved settings are malformed: {error}"))?,
        Value::String(_) => Value::Object(serde_json::Map::new()),
        other => other.clone(),
    };
    let mut store = load_store()?;
    let position = store
        .extensions
        .iter()
        .position(|entry| entry.manifest.id == id)
        .ok_or_else(|| format!("{id} is not installed"))?;
    let settings = saved_settings(&store.extensions[position], &parameters)?;
    store.extensions[position].settings = settings;
    save_store(&store)?;
    Ok(json!({
        "operation": NAME,
        "action": "save",
        "id": id,
        "settings": store.extensions[position].settings.iter().map(|(name, value)| json!({"name": name, "value": value})).collect::<Vec<_>>(),
        "extensions": store.extensions.iter().map(describe).collect::<Vec<_>>(),
    }))
}

/// The extensions a run follows.
fn selection(store: &Store, request: &Value) -> R<(Vec<InstalledExtension>, Vec<String>)> {
    let ids: Option<Vec<String>> = match request.get("ids") {
        None | Some(Value::Null) => None,
        Some(_) => Some(identifier_list(request, "ids")?),
    };
    let mut skipped: Vec<String> = Vec::new();
    let selected: Vec<InstalledExtension> = match ids {
        None => store.enabled().into_iter().cloned().collect(),
        Some(requested) => {
            let mut ordered = Vec::with_capacity(requested.len());
            for id in &requested {
                let entry = store
                    .find(id)
                    .ok_or_else(|| format!("{id} is not installed"))?;
                ordered.push(entry.clone());
            }
            ordered.sort_by_key(|entry| entry.order);
            ordered
        }
    };
    for entry in &store.extensions {
        if !entry.enabled && !selected.iter().any(|chosen| chosen.manifest.id == entry.manifest.id) {
            skipped.push(entry.manifest.id.clone());
        }
    }
    Ok((selected, skipped))
}

/// Preferred streaming window bytes for picture batches per resource mode.
const STANDARD_PICTURE_WINDOW_BYTES: u64 = 16 << 20;
const PERFORMANCE_PICTURE_WINDOW_BYTES: u64 = 64 << 20;
const YOLO_PICTURE_WINDOW_BYTES: u64 = 256 << 20;

/// Preferred streaming window bytes for audio chunks per resource mode.
const STANDARD_AUDIO_WINDOW_BYTES: u64 = 4 << 20;
const PERFORMANCE_AUDIO_WINDOW_BYTES: u64 = 16 << 20;
const YOLO_AUDIO_WINDOW_BYTES: u64 = 64 << 20;

/// Reads the requested worker count (`0` means schedule automatically).
fn requested_workers(request: &Value) -> R<usize> {
    let requested = unsigned(request, "workers", 0)?;
    usize::try_from(requested).map_err(|_| "The worker count is too large".to_string())
}

/// Returns the remaining system memory headroom in the shared R16 ledger under
/// `policy` (`UNBOUNDED_CEILING` in YOLO mode).
fn available_system_headroom(policy: &BudgetPolicy) -> u64 {
    if policy.mode.is_yolo() {
        return UNBOUNDED_CEILING;
    }
    let ledger = memory_budget::shared_ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dispatch_host = ledger.dispatch_host_bytes();
    if policy.capacity.unified {
        policy
            .combined_ceiling()
            .saturating_sub(ledger.resident_total().saturating_add(dispatch_host))
    } else {
        policy
            .system_ceiling()
            .saturating_sub(ledger.resident_system().saturating_add(dispatch_host))
    }
}

/// Preferred buffered I/O size derived from the active resource policy.
fn preferred_io_bytes(policy: &BudgetPolicy) -> usize {
    let limits = policy.runtime_limits();
    match policy.mode {
        ResourceMode::Standard => limits.io_chunk_bytes.min(64 << 10).max(media::MIN_IO_BUFFER_BYTES),
        ResourceMode::Performance => limits.io_chunk_bytes.min(1 << 20).max(media::MIN_IO_BUFFER_BYTES),
        ResourceMode::Yolo => limits.io_chunk_bytes.max(1 << 20),
    }
}

/// Dynamically schedules the number of isolated worker processes from live CPU
/// topology, active resource mode, work volume, and available memory headroom.
///
/// Never allocates one worker per requested thread blindly and never imposes
/// an arbitrary fixed product cap that reduces performance on larger hosts.
pub(crate) fn plan_workers(
    requested: usize,
    work_units: usize,
    per_worker_bytes: u64,
    fixed_bytes: u64,
    policy: &BudgetPolicy,
    ledger_headroom: u64,
) -> usize {
    let cores = memory_budget::host_cpu_cores().max(1);
    let cpu_target = if requested == 0 {
        match memory_budget::shared_parallel_encodes() {
            Some(configured) => configured.min(cores),
            None => memory_budget::auto_parallel_encodes(policy.mode, cores),
        }
    } else {
        requested.min(cores)
    }
    .max(1);
    let mut scheduled = cpu_target.min(work_units.max(1)).max(1);
    if !policy.mode.is_yolo() && per_worker_bytes > 0 {
        let sizing_headroom = if policy.capacity.system_total > 0 {
            let live_free = policy
                .capacity
                .system_available
                .saturating_sub(policy.effective_reserve());
            ledger_headroom.min(live_free)
        } else {
            ledger_headroom
        };
        let remaining = sizing_headroom.saturating_sub(fixed_bytes);
        let mem_slots = usize::try_from(remaining / per_worker_bytes).unwrap_or(usize::MAX);
        scheduled = scheduled.min(mem_slots.max(1)).max(1);
    }
    scheduled
}

/// Reserves one `HostMemoryLease` per stage worker pool, pinning stateful
/// stages to 1 persistent worker while dynamically reducing `parallel_workers`
/// for stateless stages toward 1 if live headroom shrinks under concurrent
/// load.
fn reserve_stage_pool_leases(
    stage_is_stateless: &[bool],
    target_parallel_workers: usize,
) -> R<(usize, Vec<HostMemoryLease>)> {
    if stage_is_stateless.is_empty() {
        return Ok((1, Vec::new()));
    }
    let has_parallel = stage_is_stateless.iter().any(|&stateless| stateless);
    let mut parallel_workers = if has_parallel {
        target_parallel_workers.max(1)
    } else {
        1
    };
    loop {
        let mut leases = Vec::with_capacity(stage_is_stateless.len());
        let mut ok = true;
        let mut last_err = String::new();
        for &stateless in stage_is_stateless {
            let stage_workers = if stateless { parallel_workers } else { 1 };
            let per_pool_bytes =
                (stage_workers as u64).saturating_mul(worker::WORKER_OVERHEAD_BYTES);
            match memory_budget::reserve_host_memory(per_pool_bytes, 0) {
                Ok(lease) => leases.push(lease),
                Err(err) => {
                    ok = false;
                    last_err = err;
                    break;
                }
            }
        }
        if ok {
            return Ok((parallel_workers, leases));
        }
        drop(leases);
        if parallel_workers <= 1 {
            return Err(last_err);
        }
        parallel_workers = (parallel_workers / 2).max(1);
    }
}

/// The budget one worker gets before the extension is bypassed.
fn worker_timeout(request: &Value) -> R<Duration> {
    let millis = unsigned(request, "timeout_ms", DEFAULT_TIMEOUT_MS)?;
    if millis == 0 {
        return Err("The worker budget must be a whole number of milliseconds above zero".into());
    }
    Ok(Duration::from_millis(millis))
}

/// Runs the installed extensions over a source and writes the result using
/// memory-budgeted streaming I/O and dynamically scheduled worker pools.
fn process(request: &Value, cancel: &AtomicBool) -> R<Value> {
    let store = load_store()?;
    let (selected, skipped) = selection(&store, request)?;
    if selected.is_empty() {
        return Err(
            "No extension is enabled; install one or enable an installed extension".to_string(),
        );
    }
    let requested = requested_workers(request)?;
    let timeout = worker_timeout(request)?;
    let frame_rate = real(request, "frame_rate", 25.0)?;
    if !(1.0..=480.0).contains(&frame_rate) {
        return Err("The frame rate must fall between 1 and 480".to_string());
    }
    let overwrite = flag(request, "overwrite");
    let source = optional_text(request, "source").map(PathBuf::from);
    let output = optional_text(request, "output").map(PathBuf::from);
    let audio_source = optional_text(request, "audio").map(PathBuf::from);
    let audio_output = optional_text(request, "audio_output").map(PathBuf::from);

    let picture = selected
        .iter()
        .any(|entry| !matches!(entry.manifest.kind, ExtensionKind::AudioFilter));
    let sound = selected
        .iter()
        .any(|entry| entry.manifest.kind == ExtensionKind::AudioFilter);
    let want_picture = picture || source.is_some() || output.is_some();
    let want_sound = sound || audio_source.is_some() || audio_output.is_some();
    if !want_picture && !want_sound {
        return Err("The selection carries nothing to process".to_string());
    }
    if want_picture && output.is_none() {
        return Err("Provide output for the processed picture".to_string());
    }
    if want_sound && audio_output.is_none() {
        return Err("Provide audio_output for the processed sound".to_string());
    }
    if want_sound && audio_source.is_none() {
        return Err("Provide audio for the sound the extensions process".to_string());
    }

    let policy = memory_budget::shared_system_policy();
    let mut reports: Vec<RunReport> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut picture_report = json!(null);
    let mut sound_report = json!(null);
    let mut peak_reserved_bytes: u64 = 0;
    let mut effective_workers: usize = 0;

    if want_picture {
        let output = output.clone().unwrap_or_default();
        let (pic_report, pic_workers, pic_peak) = process_pictures(
            &store,
            &selected,
            request,
            source.as_deref(),
            &output,
            overwrite,
            requested,
            timeout,
            frame_rate,
            &policy,
            cancel,
            &mut reports,
            &mut warnings,
        )?;
        picture_report = pic_report;
        effective_workers = effective_workers.max(pic_workers);
        peak_reserved_bytes = peak_reserved_bytes.max(pic_peak);
    }

    if want_sound {
        let audio_source = audio_source.clone().unwrap_or_default();
        let audio_output = audio_output.clone().unwrap_or_default();
        let (aud_report, aud_workers, aud_peak) = process_audio(
            &store,
            &selected,
            &audio_source,
            &audio_output,
            overwrite,
            requested,
            timeout,
            &policy,
            cancel,
            &mut reports,
            &mut warnings,
        )?;
        sound_report = aud_report;
        effective_workers = effective_workers.max(aud_workers);
        peak_reserved_bytes = peak_reserved_bytes.max(aud_peak);
    }

    let ceiling = if policy.mode.is_yolo() {
        None
    } else {
        let raw = if policy.capacity.unified {
            policy.combined_ceiling()
        } else {
            policy.system_ceiling()
        };
        (raw != UNBOUNDED_CEILING).then_some(raw)
    };

    Ok(json!({
        "operation": NAME,
        "action": "process",
        "workers": effective_workers.max(1),
        "resource_mode": policy.mode.key(),
        "memory_budget": {
            "mode": policy.mode.key(),
            "ceiling_bytes": ceiling,
            "peak_reserved_bytes": peak_reserved_bytes,
            "streaming": true,
        },
        "skipped": skipped,
        "extensions": reports.iter().map(RunReport::json).collect::<Vec<_>>(),
        "picture": picture_report,
        "sound": sound_report,
        "warnings": warnings,
    }))
}

/// Streams picture input or frame-source generation through all video filters
/// to the staged output file under R16 `HostMemoryLease` accounting. Every
/// lease and staging file is released automatically on completion or failure.
#[allow(clippy::too_many_arguments)]
fn process_pictures(
    store: &Store,
    selected: &[InstalledExtension],
    request: &Value,
    source: Option<&Path>,
    output: &Path,
    overwrite: bool,
    requested_workers: usize,
    timeout: Duration,
    frame_rate: f64,
    policy: &BudgetPolicy,
    cancel: &AtomicBool,
    reports: &mut Vec<RunReport>,
    warnings: &mut Vec<String>,
) -> R<(Value, usize, u64)> {
    media::refuse_existing(output, "output", overwrite)?;
    let req_width = unsigned(request, "width", 0)? as u32;
    let req_height = unsigned(request, "height", 0)? as u32;
    let req_frames = unsigned(request, "frames", 16)? as usize;

    let generator = selected
        .iter()
        .find(|entry| entry.manifest.kind == ExtensionKind::FrameSource)
        .cloned();
    let video_filters: Vec<InstalledExtension> = selected
        .iter()
        .filter(|entry| entry.manifest.kind == ExtensionKind::VideoFilter)
        .cloned()
        .collect();
    let io_pref = preferred_io_bytes(policy);

    let (mut reader, active_generator, width, height, total_frames, frame_bytes) =
        if let Some(path) = source {
            if let Some(entry) = &generator {
                warnings.push(format!(
                    "{} generates pictures, so the source {} was left unread",
                    entry.manifest.id,
                    path.display()
                ));
            }
            let r = media::FrameReader::open(path, req_width, req_height, io_pref)?;
            let w = r.width;
            let h = r.height;
            let n = r.total_frames;
            let fb = r.frame_bytes;
            (Some(r), generator, w, h, n, fb)
        } else {
            let fallback = builtin::manifest("pattern_source")
                .map(|manifest| InstalledExtension {
                    manifest,
                    enabled: true,
                    order: 0,
                    settings: BTreeMap::new(),
                })
                .ok_or_else(|| "The product ships no built-in frame source".to_string())?;
            let entry = generator.unwrap_or(fallback);
            let w = if req_width > 0 {
                req_width
            } else {
                entry.manifest.width.max(640)
            };
            let h = if req_height > 0 {
                req_height
            } else {
                entry.manifest.height.max(360)
            };
            let n = if req_frames > 0 {
                req_frames
            } else {
                usize::try_from(entry.manifest.frames).unwrap_or(16).max(1)
            };
            let fb = usize::try_from(w)
                .ok()
                .and_then(|wv| wv.checked_mul(usize::try_from(h).ok()?))
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| "Requested picture dimensions overflow".to_string())?;
            if fb == 0 {
                return Err("The requested picture is empty".to_string());
            }
            (None, Some(entry), w, h, n, fb)
        };

    if frame_bytes.saturating_add(1024) > worker::MAX_MESSAGE {
        return Err(format!(
            "Frame size ({frame_bytes} bytes) exceeds the worker message limit ({} bytes)",
            worker::MAX_MESSAGE
        ));
    }

    let mut writer = media::FrameWriter::create(output, width, height, total_frames, overwrite, io_pref)?;
    let io_leased = reader.as_ref().map_or(0, media::FrameReader::leased_bytes) + writer.leased_bytes();

    if total_frames == 0 {
        let has_parallel = active_generator
            .as_ref()
            .is_some_and(|entry| entry.manifest.is_stateless())
            || video_filters
                .iter()
                .any(|entry| entry.manifest.is_stateless());
        let scheduled = if has_parallel {
            plan_workers(
                requested_workers,
                1,
                worker::WORKER_OVERHEAD_BYTES,
                0,
                policy,
                available_system_headroom(policy),
            )
        } else {
            1
        };
        for filter in &video_filters {
            reports.push(RunReport {
                id: filter.manifest.id.clone(),
                name: filter.manifest.name.clone(),
                kind: filter.manifest.kind,
                state: "bypassed",
                workers: if filter.manifest.is_stateless() {
                    scheduled
                } else {
                    1
                },
                applied: 0,
                bypassed: 0,
                abi_table_size: None,
                message: None,
            });
        }
        writer.finish()?;
        return Ok((
            json!({
                "source": source.map(|p| p.display().to_string()).unwrap_or_else(|| "generated".to_string()),
                "output": output.display().to_string(),
                "width": width,
                "height": height,
                "frames": 0,
            }),
            scheduled,
            io_leased,
        ));
    }

    // Account for both the host batch buffer and in-flight worker IPC buffer
    // per frame so resident memory stays within the active R16 budget.
    let per_frame_slot_bytes = (frame_bytes as u64)
        .checked_mul(2)
        .ok_or("Picture working-set size overflow")?;
    let mut stage_is_stateless: Vec<bool> =
        Vec::with_capacity(usize::from(active_generator.is_some()) + video_filters.len());
    if let Some(entry) = &active_generator {
        stage_is_stateless.push(entry.manifest.is_stateless());
    }
    for entry in &video_filters {
        stage_is_stateless.push(entry.manifest.is_stateless());
    }
    let stage_count = stage_is_stateless.len();
    let parallel_stages = stage_is_stateless.iter().filter(|&&s| s).count();
    let sequential_stages = stage_count - parallel_stages;
    let min_worker_overhead =
        (stage_count.max(1) as u64).saturating_mul(worker::WORKER_OVERHEAD_BYTES);
    let sequential_overhead =
        (sequential_stages as u64).saturating_mul(worker::WORKER_OVERHEAD_BYTES);
    let headroom = available_system_headroom(policy);
    let mut parallel_workers = if parallel_stages > 0 {
        let per_worker_bytes = (parallel_stages as u64)
            .saturating_mul(worker::WORKER_OVERHEAD_BYTES)
            .saturating_add(per_frame_slot_bytes);
        plan_workers(
            requested_workers,
            total_frames,
            per_worker_bytes,
            sequential_overhead,
            policy,
            headroom,
        )
    } else {
        1
    };

    let mode_window = match policy.mode {
        ResourceMode::Standard => STANDARD_PICTURE_WINDOW_BYTES,
        ResourceMode::Performance => PERFORMANCE_PICTURE_WINDOW_BYTES,
        ResourceMode::Yolo => YOLO_PICTURE_WINDOW_BYTES,
    };
    let all_frames_bytes = (total_frames as u64).saturating_mul(per_frame_slot_bytes);
    let preferred_batch_bytes = mode_window
        .max((parallel_workers as u64).saturating_mul(per_frame_slot_bytes))
        .min(all_frames_bytes)
        .max(per_frame_slot_bytes);
    let desired_worker_overhead = sequential_overhead.saturating_add(
        (parallel_stages as u64)
            .saturating_mul(parallel_workers as u64)
            .saturating_mul(worker::WORKER_OVERHEAD_BYTES),
    );
    let (_batch_lease, granted_batch_bytes) = memory_budget::reserve_host_chunk(
        preferred_batch_bytes,
        per_frame_slot_bytes,
        per_frame_slot_bytes,
        desired_worker_overhead,
    )
    .or_else(|_| {
        memory_budget::reserve_host_chunk(
            preferred_batch_bytes,
            per_frame_slot_bytes,
            per_frame_slot_bytes,
            min_worker_overhead,
        )
    })?;
    let batch_frames = ((granted_batch_bytes / per_frame_slot_bytes) as usize)
        .clamp(1, total_frames);
    if parallel_stages > 0 {
        parallel_workers = parallel_workers.min(batch_frames).max(1);
    }

    let (parallel_workers, pool_leases) =
        reserve_stage_pool_leases(&stage_is_stateless, parallel_workers)?;
    let pool_leased: u64 = pool_leases.iter().map(HostMemoryLease::bytes).sum();
    let peak_reserved_bytes = io_leased
        .saturating_add(granted_batch_bytes)
        .saturating_add(pool_leased);

    let mut lease_iter = pool_leases.into_iter();
    let mut generator_pool = active_generator.map(|entry| {
        let stage_workers = if entry.manifest.is_stateless() {
            parallel_workers
        } else {
            1
        };
        let values = generator_values(store, &entry, request);
        let lease = lease_iter.next().unwrap_or_else(HostMemoryLease::empty);
        worker::WorkerPool::new(entry, values, stage_workers, timeout, lease)
    });
    let mut filter_pools: Vec<worker::WorkerPool> = video_filters
        .into_iter()
        .map(|entry| {
            let stage_workers = if entry.manifest.is_stateless() {
                parallel_workers
            } else {
                1
            };
            let values = store.values(&entry);
            let lease = lease_iter.next().unwrap_or_else(HostMemoryLease::empty);
            worker::WorkerPool::new(entry, values, stage_workers, timeout, lease)
        })
        .collect();
    let effective_workers = if parallel_stages > 0 {
        parallel_workers
    } else {
        1
    };

    let mut batch: Vec<Vec<u8>> = Vec::with_capacity(batch_frames);
    let mut generator_bypassed = false;
    let mut batch_start = 0usize;

    while batch_start < total_frames {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".to_string());
        }
        let batch_len = (total_frames - batch_start).min(batch_frames);

        if let Some(pool) = generator_pool.as_mut() {
            if !generator_bypassed {
                match pool.produce_batch(batch_start, batch_len, width, height, frame_rate, &mut batch) {
                    Ok(()) => {}
                    Err(fault) => {
                        if let Some(src_reader) = reader.as_mut() {
                            // A faulting frame source passes through the user's
                            // supplied source frames rather than losing them.
                            warnings.push(format!(
                                "{} was bypassed and the source was passed through: {}",
                                pool.extension().manifest.id,
                                fault.message
                            ));
                            generator_bypassed = true;
                            src_reader.seek_frame(batch_start)?;
                            src_reader.read_batch(batch_len, &mut batch)?;
                        } else {
                            return Err(fault.message);
                        }
                    }
                }
            } else if let Some(src_reader) = reader.as_mut() {
                src_reader.seek_frame(batch_start)?;
                src_reader.read_batch(batch_len, &mut batch)?;
            }
        } else if let Some(src_reader) = reader.as_mut() {
            src_reader.read_batch(batch_len, &mut batch)?;
        }

        for pool in &mut filter_pools {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".to_string());
            }
            pool.apply_video_batch(batch_start, width, height, &mut batch);
        }

        for frame in &batch {
            writer.write_frame(frame)?;
        }
        batch_start += batch_len;
    }

    if let Some(pool) = generator_pool {
        let _ = pool.finish();
    }
    for pool in filter_pools {
        let ext = pool.extension().clone();
        let summary = pool.finish();
        let state = if summary.unsupported {
            "unsupported"
        } else {
            match &summary.fault {
                None if summary.applied == total_frames => "applied",
                None => "bypassed",
                Some(_) => "faulted",
            }
        };
        reports.push(RunReport {
            id: ext.manifest.id,
            name: ext.manifest.name,
            kind: ext.manifest.kind,
            state,
            workers: summary.workers,
            applied: summary.applied,
            bypassed: summary.bypassed,
            abi_table_size: summary.abi_table_size,
            message: summary.fault,
        });
    }

    // Close the reader before committing the output so in-place overwrite works
    // cleanly on every platform.
    drop(reader);
    writer.finish()?;

    Ok((
        json!({
            "source": source.map(|path| path.display().to_string()).unwrap_or_else(|| "generated".to_string()),
            "output": output.display().to_string(),
            "width": width,
            "height": height,
            "frames": total_frames,
        }),
        effective_workers,
        peak_reserved_bytes,
    ))
}

/// Streams WAVE audio input through all audio filters to the staged 24-bit PCM
/// WAVE output under R16 `HostMemoryLease` accounting. Every lease and staging
/// file is released automatically on completion or failure.
#[allow(clippy::too_many_arguments)]
fn process_audio(
    store: &Store,
    selected: &[InstalledExtension],
    audio_source: &Path,
    audio_output: &Path,
    overwrite: bool,
    requested_workers: usize,
    timeout: Duration,
    policy: &BudgetPolicy,
    cancel: &AtomicBool,
    reports: &mut Vec<RunReport>,
    _warnings: &mut Vec<String>,
) -> R<(Value, usize, u64)> {
    media::refuse_existing(audio_output, "audio output", overwrite)?;
    let io_pref = preferred_io_bytes(policy);
    let mut reader = media::WaveReader::open(audio_source, io_pref)?;
    let sample_rate = reader.sample_rate;
    let channels = reader.channels;
    let total_frames = reader.total_frames;

    let audio_filters: Vec<InstalledExtension> = selected
        .iter()
        .filter(|entry| entry.manifest.kind == ExtensionKind::AudioFilter)
        .cloned()
        .collect();

    let mut writer = media::WaveWriter::create(
        audio_output,
        sample_rate,
        channels,
        total_frames,
        overwrite,
        io_pref,
    )?;
    let io_leased = reader.leased_bytes() + writer.leased_bytes();

    if total_frames == 0 {
        let has_parallel = audio_filters
            .iter()
            .any(|entry| entry.manifest.is_stateless());
        let scheduled = if has_parallel {
            plan_workers(
                requested_workers,
                1,
                worker::WORKER_OVERHEAD_BYTES,
                0,
                policy,
                available_system_headroom(policy),
            )
        } else {
            1
        };
        for filter in &audio_filters {
            reports.push(RunReport {
                id: filter.manifest.id.clone(),
                name: filter.manifest.name.clone(),
                kind: filter.manifest.kind,
                state: "bypassed",
                workers: if filter.manifest.is_stateless() {
                    scheduled
                } else {
                    1
                },
                applied: 0,
                bypassed: 0,
                abi_table_size: None,
                message: None,
            });
        }
        drop(reader);
        writer.finish()?;
        return Ok((
            json!({
                "source": audio_source.display().to_string(),
                "output": audio_output.display().to_string(),
                "sample_rate": sample_rate,
                "channels": channels,
                "frames": 0,
            }),
            scheduled,
            io_leased,
        ));
    }

    let channels_nz = usize::from(channels).max(1);
    // Per-frame working set across raw input, float32 samples, IPC request,
    // IPC response, and 24-bit output scratch.
    let per_frame_bytes = (reader.input_frame_bytes as u64)
        .saturating_add((channels_nz as u64).saturating_mul(15))
        .max(1);
    let stage_is_stateless: Vec<bool> = audio_filters
        .iter()
        .map(|entry| entry.manifest.is_stateless())
        .collect();
    let stage_count = stage_is_stateless.len();
    let parallel_stages = stage_is_stateless.iter().filter(|&&s| s).count();
    let sequential_stages = stage_count - parallel_stages;
    let min_worker_overhead = (stage_count as u64).saturating_mul(worker::WORKER_OVERHEAD_BYTES);
    let sequential_overhead =
        (sequential_stages as u64).saturating_mul(worker::WORKER_OVERHEAD_BYTES);
    let headroom = available_system_headroom(policy);
    let mut parallel_workers = if parallel_stages > 0 {
        let per_worker_bytes = (parallel_stages as u64)
            .saturating_mul(worker::WORKER_OVERHEAD_BYTES)
            .saturating_add(per_frame_bytes);
        plan_workers(
            requested_workers,
            total_frames,
            per_worker_bytes,
            sequential_overhead,
            policy,
            headroom,
        )
    } else {
        1
    };

    let mode_window = match policy.mode {
        ResourceMode::Standard => STANDARD_AUDIO_WINDOW_BYTES,
        ResourceMode::Performance => PERFORMANCE_AUDIO_WINDOW_BYTES,
        ResourceMode::Yolo => YOLO_AUDIO_WINDOW_BYTES,
    };
    // Ensure a single IPC message payload stays well inside `worker::MAX_MESSAGE`.
    let ipc_frame_bytes = (channels_nz as u64).saturating_mul(4).max(1);
    let max_ipc_frames = ((worker::MAX_MESSAGE.saturating_sub(4096)) as u64) / ipc_frame_bytes;
    let max_chunk_frames = (total_frames as u64).min(max_ipc_frames.max(1));
    let max_chunk_bytes = max_chunk_frames.saturating_mul(per_frame_bytes);
    let preferred_chunk_bytes = mode_window.min(max_chunk_bytes).max(per_frame_bytes);

    let desired_worker_overhead = sequential_overhead.saturating_add(
        (parallel_stages as u64)
            .saturating_mul(parallel_workers as u64)
            .saturating_mul(worker::WORKER_OVERHEAD_BYTES),
    );
    let (_chunk_lease, granted_chunk_bytes) = memory_budget::reserve_host_chunk(
        preferred_chunk_bytes,
        per_frame_bytes,
        per_frame_bytes,
        desired_worker_overhead,
    )
    .or_else(|_| {
        memory_budget::reserve_host_chunk(
            preferred_chunk_bytes,
            per_frame_bytes,
            per_frame_bytes,
            min_worker_overhead,
        )
    })?;
    let chunk_frames = ((granted_chunk_bytes / per_frame_bytes) as usize)
        .clamp(1, total_frames);
    if parallel_stages > 0 {
        parallel_workers = parallel_workers.min(chunk_frames).max(1);
    }

    let (parallel_workers, pool_leases) =
        reserve_stage_pool_leases(&stage_is_stateless, parallel_workers)?;
    let pool_leased: u64 = pool_leases.iter().map(HostMemoryLease::bytes).sum();
    let peak_reserved_bytes = io_leased
        .saturating_add(granted_chunk_bytes)
        .saturating_add(pool_leased);

    let mut lease_iter = pool_leases.into_iter();
    let mut filter_pools: Vec<worker::WorkerPool> = audio_filters
        .into_iter()
        .map(|entry| {
            let stage_workers = if entry.manifest.is_stateless() {
                parallel_workers
            } else {
                1
            };
            let values = store.values(&entry);
            let lease = lease_iter.next().unwrap_or_else(HostMemoryLease::empty);
            worker::WorkerPool::new(entry, values, stage_workers, timeout, lease)
        })
        .collect();
    let effective_workers = if parallel_stages > 0 {
        parallel_workers
    } else {
        1
    };

    let mut raw_in: Vec<u8> = Vec::new();
    let mut samples_f32: Vec<f32> = Vec::new();
    let mut raw_out: Vec<u8> = Vec::new();
    let mut global_frame = 0usize;

    while global_frame < total_frames {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".to_string());
        }
        let read_frames = reader.read_frames_f32(chunk_frames, &mut raw_in, &mut samples_f32)?;
        if read_frames == 0 {
            break;
        }
        for pool in &mut filter_pools {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".to_string());
            }
            pool.apply_audio_chunk(
                global_frame as u64,
                total_frames as u64,
                sample_rate,
                channels,
                &mut samples_f32[..read_frames * channels_nz],
            );
        }
        writer.write_frames_f32(&samples_f32[..read_frames * channels_nz], &mut raw_out)?;
        global_frame += read_frames;
    }

    for pool in filter_pools {
        let ext = pool.extension().clone();
        let summary = pool.finish();
        let state = if summary.unsupported {
            "unsupported"
        } else {
            match &summary.fault {
                None if summary.applied > 0 => "applied",
                None => "bypassed",
                Some(_) => "faulted",
            }
        };
        reports.push(RunReport {
            id: ext.manifest.id,
            name: ext.manifest.name,
            kind: ext.manifest.kind,
            state,
            workers: summary.workers,
            applied: summary.applied,
            bypassed: summary.bypassed,
            abi_table_size: summary.abi_table_size,
            message: summary.fault,
        });
    }

    drop(reader);
    writer.finish()?;

    Ok((
        json!({
            "source": audio_source.display().to_string(),
            "output": audio_output.display().to_string(),
            "sample_rate": sample_rate,
            "channels": channels,
            "frames": total_frames,
        }),
        effective_workers,
        peak_reserved_bytes,
    ))
}

/// The settings a frame source runs with: declared defaults overlaid with the
/// extension's saved settings, then overridden by explicit request fields.
fn generator_values(
    store: &Store,
    entry: &InstalledExtension,
    request: &Value,
) -> BTreeMap<String, f64> {
    let mut values = store.values(entry);
    if let Some(pattern) = optional_text(request, "pattern") {
        let index = match pattern.trim() {
            "bars" => Some(0.0),
            "gradient" => Some(1.0),
            "checker" => Some(2.0),
            "ramp" => Some(3.0),
            "solid" => Some(4.0),
            _ => None,
        };
        if let Some(index) = index {
            if values.contains_key("pattern") {
                values.insert("pattern".to_string(), index);
            }
        }
    }
    if values.contains_key("intensity") {
        if let Ok(intensity) = real(request, "intensity", f64::NAN) {
            if intensity.is_finite() {
                values.insert("intensity".to_string(), intensity);
            }
        }
    }
    values
}

/// Turns a run result into the lines the panel shows.
pub fn format_result(result: &Value) -> Vec<String> {
    let mut lines = Vec::new();
    let action = result.get("action").and_then(Value::as_str).unwrap_or("");
    match action {
        "process" => {
            let mut ran = 0usize;
            for entry in result
                .get("extensions")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let state = entry.get("state").and_then(Value::as_str).unwrap_or("");
                let id = entry.get("id").and_then(Value::as_str).unwrap_or("");
                let name = entry.get("name").and_then(Value::as_str).unwrap_or(id);
                let applied = entry.get("applied").and_then(Value::as_u64).unwrap_or(0);
                let bypassed = entry.get("bypassed").and_then(Value::as_u64).unwrap_or(0);
                let abi_suffix = entry
                    .get("abi_table_size")
                    .and_then(Value::as_u64)
                    .map(|size| format!(" (ABI table {size} B)"))
                    .unwrap_or_default();
                lines.push(format!(
                    "{name} ({id}): {state}, {applied} applied, {bypassed} bypassed across {} workers{abi_suffix}",
                    entry.get("workers").and_then(Value::as_u64).unwrap_or(0)
                ));
                if let Some(message) = entry.get("message").and_then(Value::as_str) {
                    lines.push(format!("  {message}"));
                }
                ran += 1;
            }
            if let Some(picture) = result.get("picture").and_then(Value::as_object) {
                lines.push(format!(
                    "Picture: {} frame(s) of {}x{} written to {}",
                    picture.get("frames").and_then(Value::as_u64).unwrap_or(0),
                    picture.get("width").and_then(Value::as_u64).unwrap_or(0),
                    picture.get("height").and_then(Value::as_u64).unwrap_or(0),
                    picture.get("output").and_then(Value::as_str).unwrap_or("")
                ));
            }
            if let Some(sound) = result.get("sound").and_then(Value::as_object) {
                lines.push(format!(
                    "Sound: {} frame(s) at {} Hz written to {}",
                    sound.get("frames").and_then(Value::as_u64).unwrap_or(0),
                    sound.get("sample_rate").and_then(Value::as_u64).unwrap_or(0),
                    sound.get("output").and_then(Value::as_str).unwrap_or("")
                ));
            }
            for warning in result
                .get("warnings")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
            {
                lines.push(format!("Warning: {warning}"));
            }
            for id in result
                .get("skipped")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
            {
                lines.push(format!("{id} is installed but disabled and took no part"));
            }
            if ran == 0 {
                lines.push("No extension changed the media".to_string());
            }
        }
        "list" => {
            let count = result.get("count").and_then(Value::as_u64).unwrap_or(0);
            let mut filters = Vec::new();
            if let Some(kind) = result.get("kind_filter").and_then(Value::as_str) {
                filters.push(format!("kind={kind}"));
            }
            if let Some(payload) = result.get("payload_filter").and_then(Value::as_str) {
                filters.push(format!("payload={payload}"));
            }
            if filters.is_empty() {
                lines.push(format!("{count} extension(s) installed"));
            } else {
                lines.push(format!(
                    "{count} extension(s) installed (filter: {})",
                    filters.join(", ")
                ));
            }
            for entry in result
                .get("extensions")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let state = if entry
                    .get("enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    "enabled"
                } else {
                    "disabled"
                };
                lines.push(format!(
                    "{} ({}): {}, {}, order {}, {state}",
                    entry.get("name").and_then(Value::as_str).unwrap_or(""),
                    entry.get("id").and_then(Value::as_str).unwrap_or(""),
                    entry.get("kind").and_then(Value::as_str).unwrap_or(""),
                    entry.get("payload").and_then(Value::as_str).unwrap_or(""),
                    entry.get("order").and_then(Value::as_u64).unwrap_or(0),
                ));
            }
            if let Some(builtins) = result.get("builtins").and_then(Value::as_array) {
                if !builtins.is_empty() {
                    let labels: Vec<String> = builtins
                        .iter()
                        .map(|entry| {
                            let id = entry.get("id").and_then(Value::as_str).unwrap_or("");
                            let kind = entry.get("kind").and_then(Value::as_str).unwrap_or("");
                            let status = if entry
                                .get("installed")
                                .and_then(Value::as_bool)
                                .unwrap_or(false)
                            {
                                ", installed"
                            } else {
                                ""
                            };
                            format!("{id} ({kind}{status})")
                        })
                        .collect();
                    lines.push(format!("Built-in extensions: {}", labels.join(", ")));
                }
            }
            if let Some(store) = result.get("store").and_then(Value::as_str) {
                lines.push(format!("Store: {store}"));
            }
        }
        _ => {
            let id = result.get("id").and_then(Value::as_str).unwrap_or("");
            let count = result
                .get("extensions")
                .and_then(Value::as_array)
                .map(|entries| entries.len())
                .unwrap_or(0);
            lines.push(format!("{action} {id}: {count} extension(s) installed"));
        }
    }
    lines
}