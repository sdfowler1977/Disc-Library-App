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
                    "{} is not one of the built-in extensions the product ships",
                    manifest.id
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
        "list" => list(),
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

/// Reports what is installed and how each extension is configured.
pub fn list() -> R<Value> {
    let store = load_store()?;
    let extensions: Vec<Value> = store.extensions.iter().map(describe).collect();
    Ok(json!({
        "operation": NAME,
        "action": "list",
        "store": store_path().display().to_string(),
        "count": extensions.len(),
        "extensions": extensions,
    }))
}

/// One installed extension as a report or a panel sees it.
fn describe(entry: &InstalledExtension) -> Value {
    json!({
        "id": entry.manifest.id,
        "name": entry.manifest.name,
        "kind": entry.manifest.kind.as_str(),
        "payload": if entry.manifest.payload == Payload::BuiltIn { "builtin" } else { "library" },
        "library": entry.manifest.library,
        "abi": entry.manifest.abi,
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
    let Some(id) = document.get("id").and_then(Value::as_str) else {
        return Ok(document.clone());
    };
    let payload = document
        .get("payload")
        .and_then(Value::as_str)
        .unwrap_or("builtin");
    if payload != "builtin" {
        return Ok(document.clone());
    }
    let Some(shipped) = builtin::manifest(id) else {
        return Err(format!(
            "{id} is not one of the built-in extensions the product ships"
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

/// Installs an extension from a manifest the user supplied.
fn install(request: &Value) -> R<Value> {
    let manifest_path = PathBuf::from(text(request, "manifest")?);
    let bytes = std::fs::read(&manifest_path)
        .map_err(|error| format!("Read {}: {error}", manifest_path.display()))?;
    let document: Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("The manifest {} is malformed: {error}", manifest_path.display()))?;
    let document = merge_shipped_fields(&document)?;
    let mut manifest = read_manifest(&document)?;
    let directory = store_directory();
    std::fs::create_dir_all(&directory)
        .map_err(|error| format!("Create {}: {error}", directory.display()))?;
    let target = directory.join(format!("{}.json", manifest.id));
    if manifest.payload == Payload::Library {
        let library = manifest.library.clone().unwrap_or_default();
        let source = manifest_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(&library);
        if !source.is_file() {
            return Err(format!(
                "{} names the library {}, which sits beside it and is missing",
                manifest.id,
                source.display()
            ));
        }
        let installed = directory.join(&library);
        std::fs::copy(&source, &installed).map_err(|error| {
            format!("Install {}: {error}", installed.display())
        })?;
        manifest.library = Some(library);
    }
    std::fs::write(&target, serde_json::to_vec_pretty(&manifest).map_err(|error| error.to_string())?)
        .map_err(|error| format!("Install {}: {error}", target.display()))?;

    let mut store = load_store()?;
    if let Some(position) = store
        .extensions
        .iter()
        .position(|entry| entry.manifest.id == manifest.id)
    {
        // Replacing the manifest keeps the settings and the position the user
        // gave the extension, so a reinstall never resets a tuned chain.
        let id = manifest.id.clone();
        store.extensions[position].manifest = manifest;
        save_store(&store)?;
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
            let installed = directory.join(library);
            let _ = std::fs::remove_file(installed);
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

/// The number of worker processes a run splits its work across.
fn worker_count(request: &Value) -> R<usize> {
    let requested = unsigned(request, "workers", 0)?;
    if requested == 0 {
        return Ok(std::thread::available_parallelism()
            .map(|cores| cores.get())
            .unwrap_or(1));
    }
    usize::try_from(requested).map_err(|_| "The worker count is too large".to_string())
}

/// The budget one worker gets before the extension is bypassed.
fn worker_timeout(request: &Value) -> R<Duration> {
    let millis = unsigned(request, "timeout_ms", DEFAULT_TIMEOUT_MS)?;
    if millis == 0 {
        return Err("The worker budget must be a whole number of milliseconds above zero".into());
    }
    Ok(Duration::from_millis(millis))
}

/// Runs the installed extensions over a source and writes the result.
fn process(request: &Value, cancel: &AtomicBool) -> R<Value> {
    let store = load_store()?;
    let (selected, skipped) = selection(&store, request)?;
    if selected.is_empty() {
        return Err(
            "No extension is enabled; install one or enable an installed extension".to_string(),
        );
    }
    let workers = worker_count(request)?.max(1);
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

    let mut reports: Vec<RunReport> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut picture_report = json!(null);
    let mut sound_report = json!(null);

    if want_picture {
        let output = output.clone().unwrap_or_default();
        media::refuse_existing(&output, "output", overwrite)?;
        let mut sequence = build_sequence(&selected, request, source.as_deref(), workers, timeout, frame_rate, cancel, &mut warnings)?;
        for entry in &selected {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".to_string());
            }
            match entry.manifest.kind {
                ExtensionKind::FrameSource => continue,
                ExtensionKind::VideoFilter => {
                    let values = store.values(entry);
                    let outcome =
                        worker::apply_video(entry, &values, &sequence, workers, timeout);
                    let state = match &outcome.fault {
                        None if outcome.applied == outcome.frames.len() => "applied",
                        None => "bypassed",
                        Some(_) => "faulted",
                    };
                    reports.push(RunReport {
                        id: entry.manifest.id.clone(),
                        name: entry.manifest.name.clone(),
                        kind: entry.manifest.kind,
                        state,
                        workers,
                        applied: outcome.applied,
                        bypassed: outcome.bypassed,
                        message: outcome.fault.clone(),
                    });
                    // Whatever the worker handed back is what the next
                    // extension and the file see: a bypassed or faulted
                    // extension leaves its pictures exactly as they arrived.
                    sequence.frames = outcome.frames;
                }
                ExtensionKind::AudioFilter => {}
            }
        }
        let written = media::FrameSequence {
            width: sequence.width,
            height: sequence.height,
            frames: sequence.frames,
        };
        media::write_frames(&output, &written, overwrite)?;
        picture_report = json!({
            "source": source.as_ref().map(|path| path.display().to_string()).unwrap_or_else(|| "generated".to_string()),
            "output": output.display().to_string(),
            "width": written.width,
            "height": written.height,
            "frames": written.len(),
        });
    }

    if want_sound {
        let audio_source = audio_source.clone().unwrap_or_default();
        let audio_output = audio_output.clone().unwrap_or_default();
        media::refuse_existing(&audio_output, "audio output", overwrite)?;
        let mut block = media::read_audio(&audio_source)?;
        for entry in &selected {
            if entry.manifest.kind != ExtensionKind::AudioFilter {
                continue;
            }
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".to_string());
            }
            let values = store.values(entry);
            let outcome = worker::apply_audio(entry, &values, &block, workers, timeout);
            let state = match &outcome.fault {
                None if outcome.applied > 0 => "applied",
                None => "bypassed",
                Some(_) => "faulted",
            };
            reports.push(RunReport {
                id: entry.manifest.id.clone(),
                name: entry.manifest.name.clone(),
                kind: entry.manifest.kind,
                state,
                workers,
                applied: outcome.applied,
                bypassed: outcome.bypassed,
                message: outcome.fault.clone(),
            });
            block = media::AudioBlock {
                sample_rate: block.sample_rate,
                channels: block.channels,
                samples: outcome.samples,
            };
        }
        media::write_audio(&audio_output, &block, overwrite)?;
        sound_report = json!({
            "source": audio_source.display().to_string(),
            "output": audio_output.display().to_string(),
            "sample_rate": block.sample_rate,
            "channels": block.channels,
            "frames": block.len(),
        });
    }

    Ok(json!({
        "operation": NAME,
        "action": "process",
        "workers": workers,
        "skipped": skipped,
        "extensions": reports.iter().map(RunReport::json).collect::<Vec<_>>(),
        "picture": picture_report,
        "sound": sound_report,
        "warnings": warnings,
    }))
}

/// Produces the pictures a run starts from.
fn build_sequence(
    selected: &[InstalledExtension],
    request: &Value,
    source: Option<&Path>,
    workers: usize,
    timeout: Duration,
    frame_rate: f64,
    cancel: &AtomicBool,
    warnings: &mut Vec<String>,
) -> R<media::FrameSequence> {
    let width = unsigned(request, "width", 0)? as u32;
    let height = unsigned(request, "height", 0)? as u32;
    let frames = unsigned(request, "frames", 16)? as usize;
    let generator = selected
        .iter()
        .find(|entry| entry.manifest.kind == ExtensionKind::FrameSource)
        .cloned();
    let fallback = builtin::manifest("pattern_source")
        .map(|manifest| InstalledExtension {
            manifest,
            enabled: true,
            order: 0,
            settings: BTreeMap::new(),
        })
        .ok_or_else(|| "The product ships no built-in frame source".to_string())?;

    if let Some(path) = source {
        if generator.is_some() {
            warnings.push(format!(
                "{} generates pictures, so the source {} was left unread",
                generator.as_ref().map(|entry| entry.manifest.id.as_str()).unwrap_or_default(),
                path.display()
            ));
        }
        let sequence = media::read_frames(path, width, height)?;
        return Ok(match generator {
            Some(entry) => {
                let values = generator_values(&entry, request);
                match worker::produce_frames(
                    &entry,
                    &values,
                    sequence.width,
                    sequence.height,
                    sequence.len(),
                    frame_rate,
                    workers,
                    timeout,
                ) {
                    Ok(produced) => produced,
                    // A generator that faults must not cost the user the
                    // pictures they supplied, so the source is passed through.
                    Err(fault) => {
                        warnings.push(format!(
                            "{} was bypassed and the source was passed through: {}",
                            entry.manifest.id, fault.message
                        ));
                        sequence
                    }
                }
            }
            None => sequence,
        });
    }

    let entry = generator.unwrap_or(fallback);
    let width = if width > 0 {
        width
    } else {
        entry.manifest.width.max(640)
    };
    let height = if height > 0 {
        height
    } else {
        entry.manifest.height.max(360)
    };
    let count = if frames > 0 {
        frames
    } else {
        usize::try_from(entry.manifest.frames).unwrap_or(16).max(1)
    };
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".to_string());
    }
    let values = generator_values(&entry, request);
    worker::produce_frames(&entry, &values, width, height, count, frame_rate, workers, timeout)
        .map_err(|fault| fault.message)
}

/// The settings a frame source runs with, seeded from the request.
fn generator_values(entry: &InstalledExtension, request: &Value) -> BTreeMap<String, f64> {
    let mut values: BTreeMap<String, f64> = entry
        .manifest
        .parameters
        .iter()
        .map(|parameter| (parameter.name.clone(), parameter.default))
        .collect();
    if let Some(pattern) = optional_text(request, "pattern") {
        let index = match pattern.trim() {
            "bars" => 0.0,
            "gradient" => 1.0,
            "checker" => 2.0,
            "ramp" => 3.0,
            "solid" => 4.0,
            other => {
                return values;
            }
        };
        if values.contains_key("pattern") {
            values.insert("pattern".to_string(), index);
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
                lines.push(format!(
                    "{name} ({id}): {state}, {applied} applied, {bypassed} bypassed across {} workers",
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
            lines.push(format!("{count} extension(s) installed"));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_round_trip_through_their_spelling() {
        for kind in [
            ExtensionKind::FrameSource,
            ExtensionKind::VideoFilter,
            ExtensionKind::AudioFilter,
        ] {
            assert_eq!(ExtensionKind::parse(kind.as_str()).unwrap(), kind);
        }
        assert!(ExtensionKind::parse("frame-source").is_err());
        assert_eq!(
            ExtensionKind::VideoFilter.as_u32(),
            1,
            "the C interface numbers the kinds in declaration order"
        );
    }

    #[test]
    fn payloads_round_trip_through_their_spelling() {
        assert_eq!(Payload::parse("builtin").unwrap(), Payload::BuiltIn);
        assert_eq!(Payload::parse("library").unwrap(), Payload::Library);
        assert!(Payload::parse("script").is_err());
        for (payload, spelling) in [
            (Payload::BuiltIn, "builtin"),
            (Payload::Library, "library"),
        ] {
            let written = serde_json::to_value(payload).unwrap();
            assert_eq!(written, json!(spelling), "the manifest spelling drifted");
            assert_eq!(
                serde_json::from_value::<Payload>(written).unwrap(),
                payload
            );
        }
        let mut manifest = builtin::manifest("pattern_source").unwrap();
        manifest.payload = Payload::BuiltIn;
        let document = serde_json::to_value(&manifest).unwrap();
        assert_eq!(document["payload"], json!("builtin"), "{document}");
        assert_eq!(
            read_manifest(&document).unwrap().payload,
            Payload::BuiltIn
        );
    }

    #[test]
    fn a_manifest_naming_an_unknown_builtin_is_refused() {
        let mut manifest = builtin::manifest("scanline_filter").unwrap();
        assert!(validate_manifest(&manifest).is_ok());
        manifest.id = "not_shipped".into();
        let error = validate_manifest(&manifest).unwrap_err();
        assert!(error.contains("not one of the built-in extensions"), "{error}");
    }

    #[test]
    fn a_manifest_naming_a_missing_library_is_refused() {
        let mut manifest = builtin::manifest("gain_filter").unwrap();
        manifest.payload = Payload::Library;
        manifest.library = Some("gain.dll".into());
        assert!(validate_manifest(&manifest).is_ok());
        manifest.library = Some("gain.txt".into());
        let error = validate_manifest(&manifest).unwrap_err();
        assert!(error.contains("not one of"), "{error}");
        manifest.library = Some("nested/gain.dll".into());
        assert!(validate_manifest(&manifest).is_err());
    }

    #[test]
    fn a_parameter_outside_its_own_range_is_refused() {
        let mut manifest = builtin::manifest("gain_filter").unwrap();
        manifest.parameters[0].default = 48.0;
        let error = validate_manifest(&manifest).unwrap_err();
        assert!(error.contains("defaults outside"), "{error}");
        manifest.parameters[0].default = 0.0;
        manifest.parameters[0].minimum = 48.0;
        let error = validate_manifest(&manifest).unwrap_err();
        assert!(error.contains("minimum above its maximum"), "{error}");
    }

    #[test]
    fn a_duplicate_parameter_name_is_refused() {
        let mut manifest = builtin::manifest("scanline_filter").unwrap();
        manifest.parameters.push(manifest.parameters[0].clone());
        let error = validate_manifest(&manifest).unwrap_err();
        assert!(error.contains("twice"), "{error}");
    }

    #[test]
    fn an_identifier_must_be_lower_case_and_short() {
        assert!(valid_id("scanline_filter"));
        assert!(!valid_id("Scanline"));
        assert!(!valid_id("scan line"));
        assert!(!valid_id(""));
        assert!(!valid_id(&"a".repeat(MAX_ID + 1)));
    }

    #[test]
    fn an_enabled_extension_is_reported_in_chain_order() {
        let mut store = Store::default();
        for (id, order) in [("b", 1usize), ("a", 0usize), ("c", 2usize)] {
            store.extensions.push(InstalledExtension {
                manifest: ExtensionManifest {
                    id: id.into(),
                    name: id.into(),
                    kind: ExtensionKind::VideoFilter,
                    payload: Payload::BuiltIn,
                    library: None,
                    abi: abi::ABI_VERSION,
                    parameters: Vec::new(),
                    width: 0,
                    height: 0,
                    frames: 0,
                },
                enabled: true,
                order,
                settings: BTreeMap::new(),
            });
        }
        store.extensions[0].enabled = false;
        let order: Vec<String> = store
            .enabled()
            .into_iter()
            .map(|entry| entry.manifest.id.clone())
            .collect();
        assert_eq!(order, vec!["a".to_string(), "c".to_string()]);
    }

    #[test]
    fn saved_settings_lay_over_the_declared_defaults() {
        let mut store = Store::default();
        store.extensions.push(InstalledExtension {
            manifest: builtin::manifest("gain_filter").unwrap(),
            enabled: true,
            order: 0,
            settings: BTreeMap::new(),
        });
        store.extensions[0]
            .settings
            .insert("gain_db".to_string(), -6.0);
        let values = store.values(&store.extensions[0]);
        assert_eq!(values["gain_db"], -6.0);
        assert_eq!(values["fade_ms"], 0.0);
    }

    #[test]
    fn a_saved_setting_must_name_a_declared_parameter() {
        let entry = InstalledExtension {
            manifest: builtin::manifest("gain_filter").unwrap(),
            enabled: true,
            order: 0,
            settings: BTreeMap::new(),
        };
        let error = saved_settings(&entry, &json!({"loudness": 1.0})).unwrap_err();
        assert!(error.contains("declares no parameter"), "{error}");
        let error = saved_settings(&entry, &json!({"gain_db": 96.0})).unwrap_err();
        assert!(error.contains("falls outside"), "{error}");
        let saved = saved_settings(&entry, &json!({"gain_db": -3.0})).unwrap();
        assert_eq!(saved["gain_db"], -3.0);
        let rows = InstalledExtension {
            manifest: builtin::manifest("scanline_filter").unwrap(),
            enabled: true,
            order: 0,
            settings: BTreeMap::new(),
        };
        let error = saved_settings(&rows, &json!({"period": 2.5})).unwrap_err();
        assert!(error.contains("whole number"), "{error}");
        let saved = saved_settings(&rows, &json!({"period": 3.0})).unwrap();
        assert_eq!(saved["period"], 3.0);
    }

    #[test]
    fn stripes_cover_every_item_exactly_once() {
        for count in [1usize, 3, 8, 17] {
            for workers in [1usize, 2, 4, 64] {
                let mut seen = vec![0usize; count];
                for stripe in worker::split(count, workers) {
                    assert!(!stripe.is_empty());
                    for index in stripe {
                        seen[index] += 1;
                    }
                }
                assert!(seen.iter().all(|hits| *hits == 1), "{count} {workers}");
            }
        }
        assert!(worker::split(0, 4).iter().all(Vec::is_empty));
    }
}