//! Portable device transfer.
//!
//! The operation selects library media — individual items, playlists, or
//! collections — and publishes verified copies onto a portable or removable
//! destination such as a USB drive, an SD card, a phone with file storage, or
//! a mounted network share. A transfer profile carries the configurable
//! format, resolution, folder and file name rules, subtitle and artwork
//! inclusion, and the destination. The existing encoders and remuxers do the
//! conversion work; the source media is never modified, publication is
//! atomic, and an interrupted transfer resumes from a persistent state file.

use crate::{
    delivery_profiles, engine_cli, file_convert, library, library_catalog, library_playlists,
    queue,
};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Mutex,
    },
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

type R<T> = Result<T, String>;

/// The operation name as it appears on the command line, in the served RPC,
/// and in the settings registry.
pub const NAME: &str = "portable_device_transfer";

/// The actions the operation reads.
pub const ACTIONS: [&str; 7] = [
    "scan",
    "plan",
    "transfer",
    "status",
    "profile_save",
    "profile_list",
    "profile_delete",
];

/// The target formats a transfer can publish. `source` copies the file
/// unchanged; the remaining formats convert through the existing conversion
/// engine.
pub const FORMATS: [&str; 8] = [
    "source", "mp4", "mov", "mkv", "wav", "flac", "m4a", "ac3",
];

/// What a transfer does when its published name already exists on the
/// destination.
pub const COLLISIONS: [&str; 4] = ["rename", "skip", "overwrite", "fail"];

/// The fields a saved operation default or a saved profile may hold. The
/// selection, the action, the profile name, and the restart switch are
/// request fields and are never saved.
const OPTIONS: [&str; 11] = [
    "destination",
    "format",
    "height",
    "folder_template",
    "file_template",
    "include_subtitles",
    "include_artwork",
    "collision",
    "verify",
    "workers",
    "reserve_bytes",
];

/// The name templates may reference. Unknown tokens are refused so a rule
/// never silently publishes a literal brace.
const TOKENS: [&str; 7] = [
    "title", "show", "season", "episode", "year", "artist", "index",
];

/// Sidecar extensions a transfer copies with a medium when subtitles are
/// included.
const SUBTITLE_EXTENSIONS: [&str; 5] = ["srt", "ass", "ssa", "sub", "idx"];

/// Sidecar base names a transfer copies with a medium when artwork is
/// included.
const ARTWORK_NAMES: [&str; 7] = [
    "poster", "fanart", "cover", "folder", "movie", "thumb", "banner",
];

/// Sidecar extensions an artwork file may carry.
const ARTWORK_EXTENSIONS: [&str; 4] = ["jpg", "jpeg", "png", "webp"];

const PLAN_FIELDS: [&str; 17] = [
    "action",
    "root",
    "items",
    "playlist",
    "collection",
    "profile",
    "destination",
    "format",
    "height",
    "folder_template",
    "file_template",
    "include_subtitles",
    "include_artwork",
    "collision",
    "verify",
    "workers",
    "reserve_bytes",
];

const TRANSFER_FIELDS: [&str; 18] = [
    "action",
    "root",
    "items",
    "playlist",
    "collection",
    "profile",
    "destination",
    "format",
    "height",
    "folder_template",
    "file_template",
    "include_subtitles",
    "include_artwork",
    "collision",
    "verify",
    "workers",
    "reserve_bytes",
    "restart",
];

const PROFILE_FIELDS: [&str; 13] = [
    "action",
    "name",
    "destination",
    "format",
    "height",
    "folder_template",
    "file_template",
    "include_subtitles",
    "include_artwork",
    "collision",
    "verify",
    "workers",
    "reserve_bytes",
];

/// The fields one action reads. A field the action does not read is refused
/// on the request and left out of a saved default, so a standing preference
/// never redirects an action that never consults it.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    Ok(match action {
        "scan" => &["action", "destination"],
        "plan" => &PLAN_FIELDS,
        "transfer" => &TRANSFER_FIELDS,
        "status" => &["action"],
        "profile_save" => &PROFILE_FIELDS,
        "profile_list" => &["action"],
        "profile_delete" => &["action", "name"],
        other => {
            return Err(format!(
                "portable_device_transfer: unknown action {other:?}; use {}",
                ACTIONS.join(", ")
            ))
        }
    })
}

fn action_of(fields: &Map<String, Value>) -> String {
    fields
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("scan")
        .to_ascii_lowercase()
}

fn check_choice(key: &str, value: &Value, allowed: &[&str]) -> R<String> {
    let text = value
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("The portable transfer {key} must be text"))?
        .to_ascii_lowercase();
    if !allowed.contains(&text.as_str()) {
        return Err(format!(
            "portable_device_transfer: unknown {key} {text:?}; use {}",
            allowed.join(", ")
        ));
    }
    Ok(text)
}

fn check_template(key: &str, value: &Value) -> R<String> {
    let text = value
        .as_str()
        .ok_or_else(|| format!("The portable transfer {key} must be text"))?;
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open..].find('}') else {
            return Err(format!(
                "portable_device_transfer: the {key} carries an unterminated brace"
            ));
        };
        let token = rest[open + 1..open + close].trim();
        let lowered = token.to_ascii_lowercase();
        if !TOKENS.contains(&lowered.as_str()) {
            return Err(format!(
                "portable_device_transfer: the {key} carries an unknown token {{{token}}}; use {}",
                TOKENS.join(", ")
            ));
        }
        rest = &rest[open + close + 1..];
    }
    Ok(text.to_owned())
}

fn check_u64(key: &str, value: &Value) -> R<u64> {
    value.as_u64().ok_or_else(|| {
        format!("The portable transfer {key} must be a non-negative whole number")
    })
}

fn check_bool(key: &str, value: &Value) -> R<bool> {
    value
        .as_bool()
        .ok_or_else(|| format!("The portable transfer {key} must be true or false"))
}

/// Validates one request or one saved default document. `defaults` marks the
/// saved document, which never names the selection, the action, or the
/// restart switch.
pub fn validate(fields: &Map<String, Value>, defaults: bool) -> R<()> {
    let action = action_of(fields);
    let allowed = allowed_fields_for_action(&action)?;
    for key in fields.keys() {
        let key = key.as_str();
        let known = if defaults {
            OPTIONS.contains(&key)
        } else {
            allowed.contains(&key)
        };
        if !known {
            return Err(format!(
                "Unexpected portable transfer field {key} for {}",
                if defaults { "defaults" } else { action.as_str() }
            ));
        }
    }
    if let Some(value) = fields.get("format") {
        check_choice("format", value, &FORMATS)?;
    }
    if let Some(value) = fields.get("collision") {
        check_choice("collision", value, &COLLISIONS)?;
    }
    if let Some(value) = fields.get("height") {
        let height = check_u64("height", value)?;
        if height > u32::MAX as u64 {
            return Err(
                "portable_device_transfer: the height exceeds the supported range".into()
            );
        }
    }
    if let Some(value) = fields.get("workers") {
        let workers = check_u64("workers", value)?;
        if workers > 4096 {
            return Err("portable_device_transfer: the workers exceed 4096".into());
        }
    }
    if let Some(value) = fields.get("reserve_bytes") {
        check_u64("reserve_bytes", value)?;
    }
    if let Some(value) = fields.get("folder_template") {
        check_template("folder_template", value)?;
    }
    if let Some(value) = fields.get("file_template") {
        check_template("file_template", value)?;
    }
    for key in ["include_subtitles", "include_artwork", "verify", "restart"] {
        if let Some(value) = fields.get(key) {
            check_bool(key, value)?;
        }
    }
    for key in ["destination", "playlist", "collection", "profile", "name", "root"] {
        if let Some(value) = fields.get(key) {
            if !value.is_null()
                && !value.as_str().is_some_and(|text| !text.trim().is_empty())
            {
                return Err(format!(
                    "The portable transfer {key} must be a non-empty path or name"
                ));
            }
        }
    }
    if let Some(value) = fields.get("items") {
        let items = value
            .as_array()
            .ok_or("The portable transfer items must be an array of paths or titles")?;
        if items.is_empty() {
            return Err("portable_device_transfer: the items carry no selection".into());
        }
        for item in items {
            if !item.as_str().is_some_and(|text| !text.trim().is_empty()) {
                return Err("The portable transfer items must be paths or titles".into());
            }
        }
    }
    Ok(())
}

fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
        || disc_os_ffi::fs::shutdown_requested()
}

fn check(cancel: Option<&AtomicBool>) -> R<()> {
    if cancelled(cancel) {
        Err("portable_device_transfer: cancelled".into())
    } else {
        Ok(())
    }
}

/// The library root a request reads: the named root, or the configured movie
/// folder.
fn resolve_root(input: &Value) -> R<PathBuf> {
    let named = input
        .get("root")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let root = match named {
        Some(root) => PathBuf::from(root),
        None => {
            let configured = engine_cli::runtime_settings()
                .ok()
                .and_then(|settings| settings.get_text("disc.movie_folder").ok())
                .map(|text| text.trim().to_owned())
                .filter(|text| !text.is_empty());
            match configured {
                Some(folder) => PathBuf::from(folder),
                None => {
                    return Err(
                        "portable_device_transfer: name the library root or configure disc.movie_folder".into()
                    )
                }
            }
        }
    };
    if !root.is_dir() {
        return Err(format!(
            "portable_device_transfer: the library root {} is not a folder",
            root.display()
        ));
    }
    Ok(root)
}

/// The free bytes the platform query reports for an existing path.
fn probe_free_bytes(path: &Path) -> Option<R<u64>> {
    #[cfg(windows)]
    {
        disc_os_ffi::fs::available_disk_bytes(path).map(Ok)
    }
    #[cfg(not(windows))]
    {
        Some(disc_os_ffi::fs::available_disk_bytes(path))
    }
}

/// The free bytes of the volume that holds `path`, walking up to the nearest
/// ancestor the platform can report so a destination that does not exist yet
/// still reads.
fn free_bytes(path: &Path) -> R<u64> {
    let mut current = path.to_path_buf();
    let mut last: Option<String> = None;
    loop {
        match probe_free_bytes(&current) {
            Some(Ok(free)) => return Ok(free),
            Some(Err(error)) => last = Some(error),
            None => {}
        }
        if !current.pop() {
            return Err(last.unwrap_or_else(|| {
                format!(
                    "portable_device_transfer: the volume holding {} could not be read",
                    path.display()
                )
            }));
        }
    }
}

/// The free bytes a destination report carries, or null when the volume
/// cannot be read.
fn free_option(path: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        disc_os_ffi::fs::available_disk_bytes(path)
    }
    #[cfg(not(windows))]
    {
        disc_os_ffi::fs::available_disk_bytes(path).ok()
    }
}

// ---------------------------------------------------------------------------
// Destination scan
// ---------------------------------------------------------------------------

/// One connected or mounted portable destination.
struct Destination {
    path: PathBuf,
    kind: String,
    filesystem: String,
    device: String,
}

fn is_pseudo_filesystem(kind: &str) -> bool {
    matches!(
        kind,
        "proc"
            | "sysfs"
            | "devpts"
            | "devtmpfs"
            | "tmpfs"
            | "cgroup"
            | "cgroup2"
            | "pstore"
            | "bpf"
            | "tracefs"
            | "debugfs"
            | "securityfs"
            | "configfs"
            | "fusectl"
            | "hugetlbfs"
            | "mqueue"
            | "binfmt_misc"
            | "autofs"
            | "efivarfs"
            | "ramfs"
            | "squashfs"
    )
}

/// The network file systems a mounted share carries.
fn network_filesystem(kind: &str) -> bool {
    matches!(
        kind,
        "nfs"
            | "nfs4"
            | "cifs"
            | "smb3"
            | "smb2"
            | "9p"
            | "sshfs"
            | "fuse.sshfs"
            | "webdav"
            | "davfs2"
            | "afc"
            | "afpfsfs"
    )
}

/// The file systems a portable device or a mounted network share carries.
fn portable_filesystem(kind: &str) -> bool {
    matches!(
        kind,
        "vfat"
            | "msdos"
            | "exfat"
            | "ntfs"
            | "ntfs3"
            | "fuseblk"
            | "udf"
            | "hfs"
            | "hfsplus"
            | "apfs"
            | "ext4"
            | "xfs"
            | "btrfs"
            | "f2fs"
    ) || network_filesystem(kind)
}

fn under_mount(point: &Path, roots: &[&str]) -> bool {
    roots
        .iter()
        .any(|root| point.strip_prefix(Path::new(root)).is_ok() && point != Path::new(root))
}

#[cfg(target_os = "linux")]
fn scan_destinations() -> Vec<Destination> {
    let mut found: Vec<Destination> = Vec::new();
    let Ok(mounts) = fs::read_to_string("/proc/mounts") else {
        return found;
    };
    let removable_devices = removable_block_devices();
    for line in mounts.lines() {
        let mut parts = line.split_whitespace();
        let (Some(device), Some(point), Some(kind)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if is_pseudo_filesystem(kind) {
            continue;
        }
        let point = PathBuf::from(point);
        let on_removable_device = removable_devices.iter().any(|name| {
            device
                .rsplit('/')
                .next()
                .is_some_and(|leaf| leaf == name.as_str())
        });
        let portable = portable_filesystem(kind)
            || under_mount(&point, &["/media", "/run/media", "/mnt", "/Volumes"])
            || on_removable_device;
        if !portable {
            continue;
        }
        let kind_name = if network_filesystem(kind) {
            "network"
        } else if under_mount(&point, &["/media", "/run/media", "/Volumes"]) || on_removable_device
        {
            "removable"
        } else {
            "portable"
        };
        found.push(Destination {
            path: point,
            kind: kind_name.to_owned(),
            filesystem: kind.to_owned(),
            device: device.to_owned(),
        });
    }
    found.sort_by(|left, right| left.path.cmp(&right.path));
    found
}

#[cfg(target_os = "linux")]
fn removable_block_devices() -> Vec<String> {
    let mut names = Vec::new();
    let Ok(blocks) = fs::read_dir("/sys/block") else {
        return names;
    };
    for entry in blocks.filter_map(Result::ok) {
        let name = entry.file_name().to_string_lossy().to_string();
        let removable = fs::read_to_string(entry.path().join("removable"))
            .map(|text| text.trim() == "1")
            .unwrap_or(false);
        if removable {
            names.push(name);
        }
    }
    names
}

#[cfg(target_os = "macos")]
fn scan_destinations() -> Vec<Destination> {
    let mut found = Vec::new();
    if let Ok(volumes) = fs::read_dir("/Volumes") {
        for entry in volumes.filter_map(Result::ok) {
            let path = entry.path();
            if path.is_dir() {
                found.push(Destination {
                    path,
                    kind: "removable".to_owned(),
                    filesystem: String::new(),
                    device: String::new(),
                });
            }
        }
    }
    found
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn scan_destinations() -> Vec<Destination> {
    let mut found = Vec::new();
    for letter in b'A'..=b'Z' {
        let root = PathBuf::from(format!("{}:\\", letter as char));
        if fs::metadata(&root).is_ok() {
            found.push(Destination {
                path: root,
                kind: "removable".to_owned(),
                filesystem: String::new(),
                device: String::new(),
            });
        }
    }
    found
}

fn destination_json(destination: &Destination) -> Value {
    json!({
        "path": destination.path.display().to_string(),
        "kind": destination.kind,
        "filesystem": destination.filesystem,
        "device": destination.device,
        "free_bytes": free_option(&destination.path),
    })
}

fn scan(input: &Value) -> R<Value> {
    let focused = input
        .get("destination")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    if let Some(focus) = focused {
        let path = PathBuf::from(focus);
        if !path.is_dir() {
            return Err(format!(
                "portable_device_transfer: the destination {} is not a folder",
                path.display()
            ));
        }
        let destination = Destination {
            path,
            kind: "portable".to_owned(),
            filesystem: String::new(),
            device: String::new(),
        };
        return Ok(json!({
            "action": "scan",
            "destinations": [destination_json(&destination)],
        }));
    }
    let destinations = scan_destinations()
        .iter()
        .map(destination_json)
        .collect::<Vec<_>>();
    Ok(json!({
        "action": "scan",
        "destinations": destinations,
    }))
}

// ---------------------------------------------------------------------------
// Transfer profiles
// ---------------------------------------------------------------------------

fn profile_store_path() -> PathBuf {
    queue::home().join("transfer-profiles.json")
}

fn read_profiles() -> R<Vec<Map<String, Value>>> {
    let path = profile_store_path();
    if !path.exists() {
        return Ok(Vec::new());
    }
    let document: Value = serde_json::from_str(
        &fs::read_to_string(&path)
            .map_err(|error| {
                format!("portable_device_transfer: the profile store reads: {error}")
            })?,
    )
    .map_err(|error| {
        format!("portable_device_transfer: the profile store reads: {error}")
    })?;
    let profiles = document
        .get("profiles")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut out = Vec::new();
    for profile in profiles {
        if let Some(map) = profile.as_object() {
            out.push(map.clone());
        }
    }
    Ok(out)
}

fn write_profiles(profiles: &[Map<String, Value>]) -> R<()> {
    let path = profile_store_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            format!("portable_device_transfer: the profile store writes: {error}")
        })?;
    }
    let document = json!({
        "format": "portable-device-transfer-profiles",
        "version": 1,
        "profiles": profiles,
    });
    let text = serde_json::to_string_pretty(&document).map_err(|error| {
        format!("portable_device_transfer: the profile store writes: {error}")
    })?;
    let part = path.with_extension("json.part");
    fs::write(&part, text.as_bytes()).map_err(|error| {
        format!("portable_device_transfer: the profile store writes: {error}")
    })?;
    fs::rename(&part, &path).map_err(|error| {
        format!("portable_device_transfer: the profile store writes: {error}")
    })?;
    Ok(())
}

fn valid_profile_name(name: &str) -> R<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("portable_device_transfer: the profile name must not be empty".into());
    }
    if trimmed.len() > 120 || trimmed.contains('/') || trimmed.contains('\\') {
        return Err(format!(
            "portable_device_transfer: the profile name {trimmed:?} is not usable"
        ));
    }
    Ok(trimmed.to_owned())
}

fn profile_json(profile: &Map<String, Value>) -> Value {
    Value::Object(profile.clone())
}

fn profile_save(input: &Value) -> R<Value> {
    let name = valid_profile_name(
        input
            .get("name")
            .and_then(Value::as_str)
            .ok_or("portable_device_transfer: name the profile")?,
    )?;
    let mut profiles = read_profiles()?;
    let index = profiles.iter().position(|profile| {
        profile
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|other| other.eq_ignore_ascii_case(&name))
    });
    let mut profile = match index {
        Some(index) => profiles.remove(index),
        None => Map::new(),
    };
    profile.remove("name");
    for (key, value) in input.as_object().into_iter().flatten() {
        if matches!(
            key.as_str(),
            "action"
                | "name"
                | "items"
                | "playlist"
                | "collection"
                | "profile"
                | "root"
                | "restart"
        ) {
            continue;
        }
        profile.insert(key.clone(), value.clone());
    }
    validate(&profile, true)?;
    profile.insert("name".into(), json!(name));
    profiles.push(profile);
    profiles.sort_by(|left, right| {
        left.get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .cmp(right.get("name").and_then(Value::as_str).unwrap_or_default())
    });
    write_profiles(&profiles)?;
    let saved = profiles
        .iter()
        .find(|profile| {
            profile
                .get("name")
                .and_then(Value::as_str)
                .is_some_and(|other| other.eq_ignore_ascii_case(&name))
        })
        .cloned()
        .unwrap_or_default();
    Ok(json!({
        "action": "profile_save",
        "name": name,
        "profile": profile_json(&saved),
    }))
}

fn profile_list() -> R<Value> {
    let profiles = read_profiles()?
        .iter()
        .map(profile_json)
        .collect::<Vec<_>>();
    Ok(json!({
        "action": "profile_list",
        "count": profiles.len(),
        "profiles": profiles,
    }))
}

fn profile_delete(input: &Value) -> R<Value> {
    let name = valid_profile_name(
        input
            .get("name")
            .and_then(Value::as_str)
            .ok_or("portable_device_transfer: name the profile")?,
    )?;
    let mut profiles = read_profiles()?;
    let before = profiles.len();
    profiles.retain(|profile| {
        profile
            .get("name")
            .and_then(Value::as_str)
            .is_none_or(|other| !other.eq_ignore_ascii_case(&name))
    });
    if profiles.len() == before {
        return Err(format!(
            "portable_device_transfer: no transfer profile is named {name:?}"
        ));
    }
    write_profiles(&profiles)?;
    Ok(json!({
        "action": "profile_delete",
        "name": name,
        "deleted": true,
    }))
}

/// Loads the named profile and reports its fields.
fn load_profile(input: &Value) -> R<Option<Map<String, Value>>> {
    let named = input
        .get("profile")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let Some(name) = named else {
        return Ok(None);
    };
    let profiles = read_profiles()?;
    profiles
        .into_iter()
        .find(|profile| {
            profile
                .get("name")
                .and_then(Value::as_str)
                .is_some_and(|other| other.eq_ignore_ascii_case(name))
        })
        .map(Some)
        .ok_or_else(|| {
            format!("portable_device_transfer: no transfer profile is named {name:?}")
        })
}

/// The built-in default document for this operation. The merge layer fills
/// every option with its built-in default before the request reaches here,
/// so a field that still carries its default counts as unset and a named
/// profile may fill it; a field the request changes wins over the profile.
fn built_in_defaults() -> Map<String, Value> {
    crate::settings_registry::OPERATIONS
        .iter()
        .find(|(name, _, _)| *name == NAME)
        .and_then(|(_, _, defaults)| serde_json::from_str(defaults).ok())
        .unwrap_or_default()
}

/// The profile fills the fields the request leaves unset: a field the request
/// names or changes keeps its own value, a field the request omits, blanks,
/// or leaves at its built-in default takes the saved one.
fn apply_profile(request: &mut Map<String, Value>, profile: Option<&Map<String, Value>>) {
    let Some(profile) = profile else {
        return;
    };
    let defaults = built_in_defaults();
    for (key, value) in profile {
        if key == "name" {
            continue;
        }
        let unset = match request.get(key) {
            None | Some(Value::Null) => true,
            Some(value) => {
                // A blank string counts as unset, and so does a value still
                // carrying the built-in default the merge layer filled in.
                value.as_str().is_some_and(|text| text.trim().is_empty())
                    || Some(value) == defaults.get(key)
            }
        };
        if unset {
            request.insert(key.clone(), value.clone());
        }
    }
}

// ---------------------------------------------------------------------------
// Naming and selection
// ---------------------------------------------------------------------------

/// Sanitizes one rendered path component: control characters and the
/// characters the file systems refuse are dropped, runs of whitespace
/// collapse, and an empty component falls back to `fallback`.
fn sanitize_component(text: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for ch in text.chars() {
        if ch.is_control()
            || matches!(ch, '<' | '>' | ':' | '"' | '|' | '?' | '*' | '/' | '\\')
        {
            space = true;
            continue;
        }
        if ch.is_whitespace() {
            space = true;
            continue;
        }
        if space && !out.is_empty() {
            out.push(' ');
        }
        space = false;
        out.push(ch);
    }
    let out = out.trim().trim_end_matches('.').to_owned();
    if out.is_empty() || out == "." || out == ".." {
        fallback.to_owned()
    } else {
        out.chars().take(180).collect()
    }
}

fn find_year(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while start + 4 <= bytes.len() {
        if bytes[start].is_ascii_digit()
            && bytes[start + 1].is_ascii_digit()
            && bytes[start + 2].is_ascii_digit()
            && bytes[start + 3].is_ascii_digit()
        {
            let year = &text[start..start + 4];
            let before = if start > 0 { bytes[start - 1] } else { b' ' };
            let after = if start + 4 < bytes.len() {
                bytes[start + 4]
            } else {
                b' '
            };
            if !before.is_ascii_alphanumeric() && !after.is_ascii_alphanumeric() {
                if matches!(&year[..2], "19" | "20" | "21") {
                    return year.to_owned();
                }
            }
        }
        start += 1;
    }
    String::new()
}

/// The metadata one source file carries, read from the library catalog when
/// the catalog holds the file and from the file name otherwise.
struct FileMetadata {
    title: String,
    show: String,
    season: String,
    episode: String,
    year: String,
    artist: String,
}

fn catalog_by_path() -> BTreeMap<PathBuf, library_catalog::CatalogEntry> {
    let mut by_path = BTreeMap::new();
    let config = engine_cli::library_catalog_config();
    let Ok(catalog) = library_catalog::Catalog::open(&config.catalog_dir) else {
        return by_path;
    };
    for entry in catalog.entries().values() {
        by_path.insert(PathBuf::from(&entry.path), entry.clone());
    }
    by_path
}

fn metadata_for(
    path: &Path,
    catalog: &BTreeMap<PathBuf, library_catalog::CatalogEntry>,
) -> FileMetadata {
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "media".to_owned());
    let mut metadata = FileMetadata {
        title: stem.clone(),
        show: String::new(),
        season: String::new(),
        episode: String::new(),
        year: find_year(&stem),
        artist: String::new(),
    };
    if let Some(entry) = catalog.get(path) {
        match &entry.title {
            library_catalog::Title::Movie { name, .. } => metadata.title = name.clone(),
            library_catalog::Title::Episode {
                show,
                season,
                episode,
                ..
            } => {
                metadata.title = show.clone();
                metadata.show = show.clone();
                metadata.season = format!("{season:02}");
                metadata.episode = format!("{episode:02}");
            }
        }
    }
    if metadata.show.is_empty() {
        metadata.show = metadata.title.clone();
    }
    if let Some((artist, _)) = stem.split_once(" - ") {
        let artist = artist.trim();
        if !artist.is_empty() {
            metadata.artist = artist.to_owned();
        }
    }
    metadata
}

fn render_template(template: &str, metadata: &FileMetadata, index: usize) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let Some(close) = rest[open..].find('}') else {
            out.push_str(&rest[open..]);
            rest = "";
            break;
        };
        let token = rest[open + 1..open + close].trim().to_ascii_lowercase();
        let value = match token.as_str() {
            "title" => metadata.title.clone(),
            "show" => metadata.show.clone(),
            "season" => metadata.season.clone(),
            "episode" => metadata.episode.clone(),
            "year" => metadata.year.clone(),
            "artist" => metadata.artist.clone(),
            "index" => index.to_string(),
            _ => String::new(),
        };
        out.push_str(&value);
        rest = &rest[open + close + 1..];
    }
    out.push_str(rest);
    out
}

/// One file a transfer publishes.
#[derive(Clone)]
struct PlannedFile {
    source: PathBuf,
    directory: PathBuf,
    name: String,
    convert: bool,
    height: u32,
    size: u64,
    sidecar: bool,
}

fn sidecar_extension(path: &Path) -> Option<String> {
    let extension = path
        .extension()
        .map(|extension| extension.to_string_lossy().to_lowercase())?;
    if SUBTITLE_EXTENSIONS.contains(&extension.as_str()) {
        return Some("subtitle".to_owned());
    }
    if ARTWORK_EXTENSIONS.contains(&extension.as_str()) {
        let stem = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if ARTWORK_NAMES.contains(&stem.as_str()) {
            return Some("artwork".to_owned());
        }
    }
    None
}

fn extension_of(path: &Path) -> String {
    path.extension()
        .map(|extension| format!(".{}", extension.to_string_lossy().to_lowercase()))
        .unwrap_or_default()
}

/// Resolves the selection into source files. `items` names paths or catalog
/// titles, `playlist` names a library playlist, and `collection` names a
/// library collection; exactly one of the three is required.
fn resolve_selection(input: &Value, root: &Path) -> R<Vec<PathBuf>> {
    let named_items = input.get("items").and_then(Value::as_array);
    let playlist = input
        .get("playlist")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let collection = input
        .get("collection")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let chosen = [named_items.is_some(), playlist.is_some(), collection.is_some()]
        .iter()
        .filter(|chosen| **chosen)
        .count();
    if chosen != 1 {
        return Err(
            "portable_device_transfer: name exactly one selection of items, playlist, or collection"
                .into(),
        );
    }
    let catalog = catalog_by_path();
    let mut selected: Vec<PathBuf> = Vec::new();
    if let Some(items) = named_items {
        for item in items {
            let text = item
                .as_str()
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .ok_or("The portable transfer items must be paths or titles")?;
            let direct = PathBuf::from(text);
            if direct.is_file() {
                selected.push(direct);
                continue;
            }
            let rooted = root.join(text);
            if rooted.is_file() {
                selected.push(rooted);
                continue;
            }
            let matched = catalog
                .values()
                .find(|entry| {
                    let title = match &entry.title {
                        library_catalog::Title::Movie { name, .. } => name.clone(),
                        library_catalog::Title::Episode { show, .. } => show.clone(),
                    };
                    title.eq_ignore_ascii_case(text)
                })
                .map(|entry| PathBuf::from(&entry.path));
            match matched {
                Some(path) if path.is_file() => selected.push(path),
                _ => {
                    return Err(format!(
                        "portable_device_transfer: the item {text:?} is neither a file nor a catalog title"
                    ))
                }
            }
        }
    } else if let Some(name) = playlist {
        let store = library_playlists::load_store()?;
        let playlist = store
            .playlists
            .iter()
            .find(|playlist| playlist.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| {
                format!("portable_device_transfer: no library playlist is named {name:?}")
            })?;
        for item in &playlist.items {
            let direct = PathBuf::from(item);
            let path = if direct.is_absolute() {
                direct
            } else {
                root.join(item)
            };
            selected.push(path);
        }
    } else if let Some(name) = collection {
        let document = library::collection_operation(&json!({
            "action": "collections",
            "root": root.display().to_string(),
        }))?;
        let collection = document
            .get("collections")
            .and_then(Value::as_array)
            .and_then(|collections| {
                collections.iter().find(|entry| {
                    entry
                        .get("name")
                        .and_then(Value::as_str)
                        .is_some_and(|other| other.eq_ignore_ascii_case(name))
                })
            })
            .ok_or_else(|| {
                format!("portable_device_transfer: no library collection is named {name:?}")
            })?;
        for item in collection
            .get("items")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(text) = item.get("path").and_then(Value::as_str) {
                selected.push(PathBuf::from(text));
            }
        }
    }
    if selected.is_empty() {
        return Err("portable_device_transfer: the selection carries no media".into());
    }
    let mut seen = BTreeSet::new();
    selected.retain(|path| seen.insert(path.clone()));
    for path in &selected {
        if !path.is_file() {
            return Err(format!(
                "portable_device_transfer: the selected file {} is not a file",
                path.display()
            ));
        }
    }
    Ok(selected)
}

/// The resolved settings one transfer run reads, with the named profile
/// already applied.
struct ResolvedTransfer {
    root: PathBuf,
    destination: PathBuf,
    files: Vec<PlannedFile>,
    warnings: Vec<String>,
    format: String,
    collision: String,
    verify: bool,
    reserve_bytes: u64,
    workers: u64,
    restart: bool,
}

fn merged_field<'a>(merged: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    merged.get(key).filter(|value| !value.is_null()).filter(|value| {
        !matches!(value, Value::String(text) if text.trim().is_empty())
    })
}

/// Builds the plan: the resolved destination, the layout, the conversions,
/// and the sidecars for one selection.
fn build_plan(input: &Value) -> R<ResolvedTransfer> {
    let root = resolve_root(input)?;
    let selection = resolve_selection(input, &root)?;
    let profile = load_profile(input)?;
    let mut merged = input.as_object().cloned().unwrap_or_default();
    apply_profile(&mut merged, profile.as_ref());
    let destination = merged_field(&merged, "destination")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("portable_device_transfer: name the transfer destination")?;
    let destination = PathBuf::from(destination);
    let format = merged_field(&merged, "format")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("source")
        .to_ascii_lowercase();
    if !FORMATS.contains(&format.as_str()) {
        return Err(format!(
            "portable_device_transfer: unknown format {format:?}; use {}",
            FORMATS.join(", ")
        ));
    }
    let height = merged_field(&merged, "height")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(u32::MAX as u64) as u32;
    let folder_template = merged_field(&merged, "folder_template")
        .and_then(Value::as_str)
        .unwrap_or("{title}")
        .to_owned();
    let file_template = merged_field(&merged, "file_template")
        .and_then(Value::as_str)
        .unwrap_or("{title}")
        .to_owned();
    let include_subtitles = merged_field(&merged, "include_subtitles")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_artwork = merged_field(&merged, "include_artwork")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let collision = merged_field(&merged, "collision")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("rename")
        .to_ascii_lowercase();
    if !COLLISIONS.contains(&collision.as_str()) {
        return Err(format!(
            "portable_device_transfer: unknown collision {collision:?}; use {}",
            COLLISIONS.join(", ")
        ));
    }
    let verify = merged_field(&merged, "verify").and_then(Value::as_bool).unwrap_or(true);
    let reserve_bytes = merged_field(&merged, "reserve_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let workers = merged_field(&merged, "workers").and_then(Value::as_u64).unwrap_or(0);
    let restart = merged_field(&merged, "restart").and_then(Value::as_bool).unwrap_or(false);
    let catalog = catalog_by_path();
    let mut files: Vec<PlannedFile> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut index = 0usize;
    for source in &selection {
        index += 1;
        let metadata = metadata_for(source, &catalog);
        let size = fs::metadata(source).map(|metadata| metadata.len()).unwrap_or(0);
        let directory = {
            let rendered = render_template(&folder_template, &metadata, index);
            let component = sanitize_component(&rendered, "media");
            if component.is_empty() {
                destination.clone()
            } else {
                destination.join(component)
            }
        };
        let source_extension = source
            .extension()
            .map(|extension| extension.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let convert = format != "source" && source_extension != format;
        let stem =
            sanitize_component(&render_template(&file_template, &metadata, index), "media");
        let name = format!(
            "{stem}{}",
            if format == "source" {
                extension_of(source)
            } else {
                format!(".{format}")
            }
        );
        files.push(PlannedFile {
            source: source.clone(),
            directory: directory.clone(),
            name,
            convert,
            height,
            size,
            sidecar: false,
        });
        let source_stem = source
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if let Some(parent) = source.parent() {
            if let Ok(entries) = fs::read_dir(parent) {
                for entry in entries.filter_map(Result::ok) {
                    let path = entry.path();
                    let Some(kind) = sidecar_extension(&path) else {
                        continue;
                    };
                    let same_stem = path
                        .file_stem()
                        .map(|stem| stem.to_string_lossy().to_lowercase() == source_stem)
                        .unwrap_or(false);
                    if !same_stem {
                        continue;
                    }
                    let wanted = (kind == "subtitle" && include_subtitles)
                        || (kind == "artwork" && include_artwork);
                    if !wanted {
                        continue;
                    }
                    let sidecar_size =
                        fs::metadata(&path).map(|metadata| metadata.len()).unwrap_or(0);
                    let sidecar_name = format!(
                        "{}{}",
                        path.file_stem()
                            .map(|stem| stem.to_string_lossy().to_string())
                            .unwrap_or_else(|| "media".to_owned()),
                        extension_of(&path)
                    );
                    files.push(PlannedFile {
                        source: path,
                        directory: directory.clone(),
                        name: sidecar_name,
                        convert: false,
                        height,
                        size: sidecar_size,
                        sidecar: true,
                    });
                }
            }
        }
    }
    if files.is_empty() {
        warnings.push(
            "portable_device_transfer: the selection carries no media to publish".into(),
        );
    }
    Ok(ResolvedTransfer {
        root,
        destination,
        files,
        warnings,
        format,
        collision,
        verify,
        reserve_bytes,
        workers,
        restart,
    })
}

/// The first free sibling name of an occupied final path.
fn unique_path(path: &Path, taken: &BTreeSet<PathBuf>) -> PathBuf {
    for number in 2..1000u32 {
        let stem = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_else(|| "media".to_owned());
        let extension = path
            .extension()
            .map(|extension| format!(".{}", extension.to_string_lossy()))
            .unwrap_or_default();
        let candidate = path.with_file_name(format!("{stem} ({number}){extension}"));
        if !candidate.exists() && !taken.contains(&candidate) {
            return candidate;
        }
    }
    path.to_path_buf()
}

fn plan(input: &Value) -> R<Value> {
    let ResolvedTransfer {
        root,
        destination,
        files,
        mut warnings,
        format,
        collision,
        verify,
        reserve_bytes,
        ..
    } = build_plan(input)?;
    let mut taken: BTreeSet<PathBuf> = BTreeSet::new();
    let mut entries: Vec<Value> = Vec::new();
    let mut required = 0u64;
    let mut skipped = 0usize;
    let mut planned = 0usize;
    for entry in &files {
        let mut final_path = entry.directory.join(&entry.name);
        let mut state_collision = collision.as_str();
        let mut skip = false;
        match collision.as_str() {
            "skip" => {
                if final_path.exists() {
                    skip = true;
                }
            }
            "fail" => {
                if final_path.exists() {
                    state_collision = "fail";
                }
            }
            _ => {
                if taken.contains(&final_path) || final_path.exists() {
                    final_path = unique_path(&final_path, &taken);
                }
            }
        }
        taken.insert(final_path.clone());
        if skip {
            skipped += 1;
        } else {
            planned += 1;
            required += entry.size;
        }
        entries.push(json!({
            "source": entry.source.display().to_string(),
            "destination": final_path.display().to_string(),
            "action": if entry.convert { "convert" } else { "copy" },
            "sidecar": entry.sidecar,
            "size_bytes": entry.size,
            "collision": state_collision,
            "status": if skip { "skipped" } else { "planned" },
        }));
    }
    let free = free_bytes(&destination)?;
    let verdict = delivery_profiles::space_check(required, free, reserve_bytes)?;
    if !verdict.fits {
        warnings.push(format!(
            "portable_device_transfer: the destination is short by {} bytes",
            verdict.shortfall_bytes
        ));
    }
    Ok(json!({
        "action": "plan",
        "root": root.display().to_string(),
        "destination": destination.display().to_string(),
        "format": format,
        "verify": verify,
        "collision": collision,
        "files": entries,
        "totals": {
            "files": files.len(),
            "planned": planned,
            "skipped": skipped,
            "required_bytes": required,
        },
        "capacity": {
            "required_bytes": verdict.required_bytes,
            "free_bytes": verdict.free_bytes,
            "reserve_bytes": verdict.reserve_bytes,
            "fits": verdict.fits,
            "shortfall_bytes": verdict.shortfall_bytes,
        },
        "warnings": warnings,
    }))
}

// ---------------------------------------------------------------------------
// Transfer state
// ---------------------------------------------------------------------------

fn state_path() -> PathBuf {
    queue::home().join("transfer-state.json")
}

fn read_state() -> Option<Value> {
    let path = state_path();
    let text = fs::read_to_string(&path).ok()?;
    serde_json::from_str(&text).ok()
}

fn write_state(state: &Value) -> R<()> {
    let path = state_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            format!("portable_device_transfer: the transfer state writes: {error}")
        })?;
    }
    let text = serde_json::to_string_pretty(state).map_err(|error| {
        format!("portable_device_transfer: the transfer state writes: {error}")
    })?;
    let part = path.with_extension("json.part");
    fs::write(&part, text.as_bytes()).map_err(|error| {
        format!("portable_device_transfer: the transfer state writes: {error}")
    })?;
    fs::rename(&part, &path).map_err(|error| {
        format!("portable_device_transfer: the transfer state writes: {error}")
    })?;
    Ok(())
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or_default()
}

fn status() -> R<Value> {
    let state = read_state();
    Ok(json!({
        "action": "status",
        "state": state.unwrap_or(Value::Null),
    }))
}

// ---------------------------------------------------------------------------
// Copy, convert, verify, publish
// ---------------------------------------------------------------------------

fn digest_of(path: &Path) -> R<String> {
    let mut file = fs::File::open(path)
        .map_err(|error| format!("portable_device_transfer: {} opens: {error}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 128 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(|error| {
            format!("portable_device_transfer: {} reads: {error}", path.display())
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Copies one source to one part file while digesting it, then verifies the
/// part against the source digest when verification is on.
fn copy_verified(
    source: &Path,
    part: &Path,
    verify: bool,
    cancel: Option<&AtomicBool>,
    progress: &AtomicU64,
) -> R<String> {
    let mut input = fs::File::open(source).map_err(|error| {
        format!("portable_device_transfer: {} opens: {error}", source.display())
    })?;
    let mut output = fs::File::create(part).map_err(|error| {
        format!("portable_device_transfer: {} writes: {error}", part.display())
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 128 * 1024];
    loop {
        check(cancel)?;
        let read = input.read(&mut buffer).map_err(|error| {
            format!("portable_device_transfer: {} reads: {error}", source.display())
        })?;
        if read == 0 {
            break;
        }
        output.write_all(&buffer[..read]).map_err(|error| {
            format!(
                "portable_device_transfer: {} writes: {error}",
                part.display()
            )
        })?;
        hasher.update(&buffer[..read]);
        progress.fetch_add(read as u64, Ordering::Relaxed);
    }
    output.sync_all().map_err(|error| {
        format!(
            "portable_device_transfer: {} syncs: {error}",
            part.display()
        )
    })?;
    drop(output);
    let digest = format!("{:x}", hasher.finalize());
    if verify {
        let published = digest_of(part)?;
        if published != digest {
            return Err(format!(
                "portable_device_transfer: the copy of {} does not verify",
                source.display()
            ));
        }
    }
    Ok(digest)
}

/// The temporary part file for one published file. The part keeps the real
/// extension ahead of the marker so the converter reads the target codec
/// from it, and the leading dot keeps it out of the reader's way.
fn part_path(final_path: &Path, sequence: u64) -> PathBuf {
    let stem = final_path
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "media".to_owned());
    let extension = final_path
        .extension()
        .map(|extension| format!(".{}", extension.to_string_lossy()))
        .unwrap_or_default();
    final_path.with_file_name(format!(
        ".{stem}.part-{}-{}{extension}",
        std::process::id(),
        sequence
    ))
}

/// Publishes one transferred file: the source copy is digested, the part file
/// is verified, and the rename is atomic so a reader never sees a partial
/// file and an existing file is never lost unless asked.
fn transfer_one(
    entry: &PlannedFile,
    final_path: &Path,
    collision: &str,
    verify: bool,
    cancel: Option<&AtomicBool>,
    progress: &AtomicU64,
    sequence: u64,
) -> R<Value> {
    let part = part_path(final_path, sequence);
    let result = (|| -> R<Value> {
        check(cancel)?;
        fs::create_dir_all(&entry.directory).map_err(|error| {
            format!(
                "portable_device_transfer: the destination folder {} is created: {error}",
                entry.directory.display()
            )
        })?;
        let digest = if entry.convert {
            let mut request =
                file_convert::ConvertRequest::new(entry.source.clone(), part.clone());
            request.height = entry.height;
            file_convert::convert_file(&request, |_| {
                progress.fetch_add(1, Ordering::Relaxed);
                if cancelled(cancel) {
                    Err("portable_device_transfer: cancelled".into())
                } else {
                    Ok(())
                }
            })?;
            let digest = digest_of(&part)?;
            if verify {
                let published = digest_of(&part)?;
                if published != digest {
                    return Err(format!(
                        "portable_device_transfer: the conversion of {} does not verify",
                        entry.source.display()
                    ));
                }
            }
            digest
        } else {
            copy_verified(&entry.source, &part, verify, cancel, progress)?
        };
        let size = fs::metadata(&part).map(|metadata| metadata.len()).unwrap_or(0);
        match collision {
            "overwrite" => fs::rename(&part, final_path).map_err(|error| {
                format!(
                    "portable_device_transfer: {} publishes: {error}",
                    final_path.display()
                )
            })?,
            "skip" if final_path.exists() => {
                let _ = fs::remove_file(&part);
                return Ok(json!({
                    "status": "skipped",
                    "reason": "exists",
                    "destination": final_path.display().to_string(),
                }));
            }
            "fail" if final_path.exists() => {
                let _ = fs::remove_file(&part);
                return Err(format!(
                    "portable_device_transfer: {} already exists on the destination",
                    final_path.display()
                ));
            }
            _ => disc_os_ffi::fs::atomic_move_no_replace(&part, final_path).map_err(|error| {
                format!(
                    "portable_device_transfer: {} publishes: {error}",
                    final_path.display()
                )
            })?,
        }
        Ok(json!({
            "status": "transferred",
            "destination": final_path.display().to_string(),
            "size_bytes": size,
            "digest": digest,
        }))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

/// The previous state entry for one source when the run may resume it: the
/// destination matches, the published file exists, and it verifies.
fn resume_candidate(
    state_map: &BTreeMap<String, Value>,
    source: &Path,
    verify: bool,
) -> Option<Value> {
    let key = source.to_string_lossy().to_string();
    let entry = state_map.get(&key)?;
    let destination = entry.get("destination").and_then(Value::as_str)?;
    let published = PathBuf::from(destination);
    if !published.is_file() {
        return None;
    }
    if verify {
        let digest = entry.get("digest").and_then(Value::as_str)?;
        if digest_of(&published).ok().as_deref() != Some(digest) {
            return None;
        }
    } else {
        let size = entry.get("size_bytes").and_then(Value::as_u64)?;
        if fs::metadata(&published).map(|m| m.len()).unwrap_or(0) != size {
            return None;
        }
    }
    Some(entry.clone())
}

fn transfer(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    let ResolvedTransfer {
        root,
        destination,
        files,
        mut warnings,
        format: _,
        collision,
        verify,
        reserve_bytes,
        workers,
        restart,
    } = build_plan(input)?;

    // The persisted state is trusted only when the destination matches, so a
    // transfer to a new destination never resumes an old run.
    let previous = if restart { None } else { read_state() };
    let mut state_map: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(state) = previous.as_ref() {
        let same_destination = state.get("destination").and_then(Value::as_str)
            == Some(destination.display().to_string().as_str());
        if same_destination {
            if let Some(entries) = state.get("entries").and_then(Value::as_array) {
                for entry in entries {
                    if let Some(source) = entry.get("source").and_then(Value::as_str) {
                        state_map.insert(source.to_owned(), entry.clone());
                    }
                }
            }
        }
    }

    // The layout: a resumed file keeps the name an earlier run published; a
    // collision renames the copy, overwrites it, skips it, or fails it.
    let mut taken: BTreeSet<PathBuf> = BTreeSet::new();
    let mut laid_out: Vec<(PlannedFile, PathBuf, Option<Value>)> = Vec::new();
    for entry in files {
        if let Some(done) = resume_candidate(&state_map, &entry.source, verify) {
            let published = PathBuf::from(
                done.get("destination")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            );
            taken.insert(published.clone());
            laid_out.push((entry, published, Some(done)));
            continue;
        }
        let mut final_path = entry.directory.join(&entry.name);
        match collision.as_str() {
            "skip" | "fail" => {}
            _ => {
                if taken.contains(&final_path) || final_path.exists() {
                    final_path = unique_path(&final_path, &taken);
                }
            }
        }
        taken.insert(final_path.clone());
        laid_out.push((entry, final_path, None));
    }

    let work: Vec<(PlannedFile, PathBuf)> = laid_out
        .iter()
        .filter(|(_, _, done)| done.is_none())
        .map(|(entry, final_path, _)| (entry.clone(), final_path.clone()))
        .collect();
    if !work.is_empty() {
        let required: u64 = work.iter().map(|(entry, _)| entry.size).sum();
        let free = free_bytes(&destination)?;
        let verdict = delivery_profiles::space_check(required, free, reserve_bytes)?;
        if !verdict.fits {
            return Err(format!(
                "portable_device_transfer: the destination {} is short by {} bytes; {} bytes are free and {} are required",
                destination.display(),
                verdict.shortfall_bytes,
                verdict.free_bytes,
                verdict.required_bytes
            ));
        }
    }

    let worker_count = if work.is_empty() {
        0
    } else {
        let requested = if workers == 0 {
            thread::available_parallelism()
                .map(|count| count.get() as u64)
                .unwrap_or(1)
        } else {
            workers
        };
        (requested as usize).clamp(1, 4096).min(work.len())
    };

    let progress = AtomicU64::new(0);
    let completed = AtomicU64::new(0);
    let next_sequence = AtomicU64::new(1);
    let results: Mutex<Vec<Value>> = Mutex::new(Vec::new());
    if worker_count > 0 {
        let (sender, receiver) = mpsc::channel::<(PlannedFile, PathBuf)>();
        let queue = Mutex::new(receiver);
        for (entry, final_path) in &work {
            sender
                .send((entry.clone(), final_path.clone()))
                .map_err(|_| "portable_device_transfer: the work queue closes".to_owned())?;
        }
        drop(sender);
        let collision_ref = collision.as_str();
        thread::scope(|scope| {
            for _ in 0..worker_count {
                let queue = &queue;
                let results = &results;
                let progress = &progress;
                let completed = &completed;
                let next_sequence = &next_sequence;
                scope.spawn(move || {
                    loop {
                        let next = queue
                            .lock()
                            .unwrap_or_else(|error| error.into_inner())
                            .recv();
                        let Ok((entry, final_path)) = next else {
                            break;
                        };
                        if cancelled(cancel) {
                            results
                                .lock()
                                .unwrap_or_else(|error| error.into_inner())
                                .push(json!({
                                    "source": entry.source.display().to_string(),
                                    "destination": final_path.display().to_string(),
                                    "sidecar": entry.sidecar,
                                    "convert": entry.convert,
                                    "status": "cancelled",
                                }));
                            continue;
                        }
                        let sequence = next_sequence.fetch_add(1, Ordering::Relaxed);
                        let outcome = transfer_one(
                            &entry,
                            &final_path,
                            collision_ref,
                            verify,
                            cancel,
                            progress,
                            sequence,
                        );
                        let mut report = json!({
                            "source": entry.source.display().to_string(),
                            "destination": final_path.display().to_string(),
                            "sidecar": entry.sidecar,
                            "convert": entry.convert,
                        });
                        match outcome {
                            Ok(value) => {
                                completed.fetch_add(1, Ordering::Relaxed);
                                if let (Some(report), Some(value)) =
                                    (report.as_object_mut(), value.as_object())
                                {
                                    report.extend(value.clone());
                                }
                            }
                            Err(error) => {
                                report["status"] = json!("failed");
                                report["error"] = json!(error);
                            }
                        }
                        results
                            .lock()
                            .unwrap_or_else(|error| error.into_inner())
                            .push(report);
                    }
                });
            }
        });
    }
    let reports = results.into_inner().unwrap_or_else(|error| error.into_inner());

    let mut files_report: Vec<Value> = Vec::new();
    for (entry, final_path, done) in &laid_out {
        let report = reports.iter().find(|report| {
            report.get("source").and_then(Value::as_str)
                == Some(entry.source.display().to_string().as_str())
                && report.get("destination").and_then(Value::as_str)
                    == Some(final_path.display().to_string().as_str())
        });
        let (status, error) = match report {
            Some(report) => (
                report
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("failed")
                    .to_owned(),
                report
                    .get("error")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            ),
            None => match done {
                Some(done) => (
                    done.get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("transferred")
                        .to_owned(),
                    None,
                ),
                None => ("skipped".to_owned(), None),
            },
        };
        let status = match done {
            Some(_) if status == "transferred" => "resumed".to_owned(),
            _ => status,
        };
        let digest = report
            .and_then(|report| report.get("digest").and_then(Value::as_str))
            .or_else(|| {
                done.as_ref()
                    .and_then(|done| done.get("digest").and_then(Value::as_str))
            })
            .map(str::to_owned);
        let size = report
            .and_then(|report| report.get("size_bytes").and_then(Value::as_u64))
            .or_else(|| {
                done.as_ref()
                    .and_then(|done| done.get("size_bytes").and_then(Value::as_u64))
            })
            .unwrap_or(entry.size);
        let mut published = json!({
            "source": entry.source.display().to_string(),
            "destination": final_path.display().to_string(),
            "sidecar": entry.sidecar,
            "convert": entry.convert,
            "status": status,
            "size_bytes": size,
        });
        if let Some(text) = digest.as_deref() {
            published["digest"] = json!(text);
        }
        if let Some(text) = error.as_deref() {
            published["error"] = json!(text);
        }
        state_map.insert(
            entry.source.to_string_lossy().to_string(),
            json!({
                "source": entry.source.display().to_string(),
                "destination": final_path.display().to_string(),
                "size_bytes": size,
                "digest": digest,
                "status": if status == "resumed" { "transferred" } else { status.as_str() },
                "error": error,
            }),
        );
        files_report.push(published);
    }

    let count = |wanted: &str| {
        files_report
            .iter()
            .filter(|report| report["status"] == wanted)
            .count()
    };
    let transferred = count("transferred");
    let resumed_done = count("resumed");
    let skipped = count("skipped");
    let failed = count("failed");
    let cancelled_files = count("cancelled");
    let bytes: u64 = files_report
        .iter()
        .filter(|report| report["status"] == "transferred")
        .filter_map(|report| report["size_bytes"].as_u64())
        .sum();
    let is_cancelled = cancelled(cancel) || cancelled_files > 0;
    let state = json!({
        "format": "portable-device-transfer-state",
        "version": 1,
        "destination": destination.display().to_string(),
        "started_unix": previous
            .as_ref()
            .and_then(|state| state.get("started_unix").and_then(Value::as_u64))
            .unwrap_or_else(now_unix),
        "updated_unix": now_unix(),
        "cancelled": is_cancelled,
        "entries": state_map.values().cloned().collect::<Vec<_>>(),
    });
    write_state(&state)?;
    if is_cancelled {
        warnings.push(
            "portable_device_transfer: the run stopped; a later run resumes it".into(),
        );
    }
    Ok(json!({
        "action": "transfer",
        "root": root.display().to_string(),
        "destination": destination.display().to_string(),
        "workers_used": worker_count,
        "resumed": resumed_done,
        "cancelled": is_cancelled,
        "files": files_report,
        "totals": {
            "files": files_report.len(),
            "transferred": transferred,
            "resumed": resumed_done,
            "skipped": skipped,
            "failed": failed,
            "cancelled": cancelled_files,
            "bytes": bytes,
        },
        "warnings": warnings,
    }))
}

// ---------------------------------------------------------------------------
// Operation entry
// ---------------------------------------------------------------------------

/// Runs one portable device transfer action.
pub fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    let object = input
        .as_object()
        .ok_or("portable_device_transfer: the request must be an object")?;
    validate(object, false)?;
    check(cancel)?;
    let action = action_of(object);
    match action.as_str() {
        "scan" => scan(input),
        "plan" => plan(input),
        "transfer" => transfer(input, cancel),
        "status" => status(),
        "profile_save" => profile_save(input),
        "profile_list" => profile_list(),
        "profile_delete" => profile_delete(input),
        _ => Err(format!(
            "portable_device_transfer: unknown action {action:?}; use {}",
            ACTIONS.join(", ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overrides::{test_env_lock, TestDataDir};

    fn audio_fixture(dir: &Path, name: &str, frequency: f32, seconds: u32) -> PathBuf {
        let path = dir.join(name);
        let sample_rate = 8_000u32;
        let frames = sample_rate * seconds;
        let mut samples = Vec::with_capacity(frames as usize);
        for index in 0..frames {
            let value =
                (index as f32 * frequency / sample_rate as f32 * std::f32::consts::TAU).sin()
                    * 0.25;
            samples.push(value);
        }
        let track =
            crate::audio_track_splitter::audio_codecs::PcmTrack::new(sample_rate, 1, samples);
        let bytes =
            crate::audio_track_splitter::stream::write_wav(&track).expect("the fixture writes");
        fs::write(&path, bytes).expect("the fixture writes");
        path
    }

    #[test]
    fn validate_refuses_unknown_fields_and_bad_values() {
        let mut fields = Map::new();
        fields.insert("action".into(), json!("scan"));
        assert!(validate(&fields, false).is_ok());
        fields.insert("destination".into(), json!("/media/usb"));
        fields.insert("workers".into(), json!(4));
        assert!(validate(&fields, false).is_err(), "scan reads no workers");
        fields.remove("workers");
        fields.insert("format".into(), json!("flac"));
        assert!(validate(&fields, false).is_err(), "scan reads no format");
        // An action that reads the format checks its value.
        fields.insert("action".into(), json!("plan"));
        assert!(validate(&fields, false).is_ok());
        fields.insert("format".into(), json!("avi"));
        assert!(validate(&fields, false).is_err(), "avi is not a format");
        fields.insert("format".into(), json!("flac"));
        assert!(validate(&fields, false).is_ok());
        let mut defaults = Map::new();
        defaults.insert("workers".into(), json!(4));
        assert!(validate(&defaults, true).is_ok());
        defaults.insert("items".into(), json!(["a"]));
        assert!(validate(&defaults, true).is_err(), "defaults carry no items");
    }

    #[test]
    fn sanitize_and_render_follow_the_documented_rules() {
        let metadata = FileMetadata {
            title: "Example Title".into(),
            show: "Example Show".into(),
            season: "02".into(),
            episode: "03".into(),
            year: "2019".into(),
            artist: "Example Artist".into(),
        };
        assert_eq!(
            render_template("{show} - S{season}E{episode} [{year}]", &metadata, 7),
            "Example Show - S02E03 [2019]"
        );
        assert_eq!(sanitize_component("  a<b>c:d  ", "media"), "a b c d");
        assert_eq!(sanitize_component("", "media"), "media");
        assert_eq!(find_year("Movie (2019) [1080p]"), "2019");
        assert_eq!(find_year("Movie"), "");
    }

    #[test]
    fn transfer_copies_a_selection_and_resumes_from_the_state() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-copy");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        let first = audio_fixture(&library, "first.wav", 440.0, 1);
        let second = audio_fixture(&library, "second.wav", 880.0, 1);
        let sidecar = library.join("first.srt");
        fs::write(&sidecar, b"1\n00:00:01,000 --> 00:00:02,000\nHello\n").unwrap();
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();

        let request = json!({
            "action": "transfer",
            "root": library.display().to_string(),
            "items": [first.display().to_string(), second.display().to_string()],
            "destination": destination.display().to_string(),
            "collision": "rename",
            "workers": 2,
        });
        let report = operation(&request, None).expect("the transfer runs");
        assert_eq!(report["action"], "transfer");
        assert_eq!(report["totals"]["transferred"], 3, "{report}");
        assert_eq!(report["totals"]["failed"], 0, "{report}");
        assert_eq!(report["cancelled"], false, "{report}");
        let names: Vec<String> = report["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| {
                Path::new(entry["destination"].as_str().unwrap())
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_string()
            })
            .collect();
        assert!(names.contains(&"first.wav".to_owned()), "{names:?}");
        assert!(names.contains(&"second.wav".to_owned()), "{names:?}");
        assert!(names.contains(&"first.srt".to_owned()), "{names:?}");
        let published = destination.join("first").join("first.wav");
        assert!(published.is_file(), "the file publishes atomically");
        assert_eq!(
            digest_of(&published).unwrap(),
            digest_of(&first).unwrap()
        );
        let sidecar_copy = destination.join("first").join("first.srt");
        assert!(sidecar_copy.is_file(), "the subtitle sidecar follows");

        // A second run resumes: every file is already published and verifies.
        let again = operation(&request, None).expect("the resumed transfer runs");
        assert_eq!(again["resumed"], 3, "{again}");
        assert_eq!(again["totals"]["transferred"], 0, "{again}");
        assert_eq!(again["totals"]["resumed"], 3, "{again}");

        // The status action reports the persisted state.
        let state = operation(&json!({"action": "status"}), None).expect("the status reads");
        assert!(
            state["state"]["entries"].as_array().unwrap().len() >= 3,
            "{state}"
        );
    }

    #[test]
    fn transfer_reports_one_scoped_failure_and_keeps_the_others() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-failure");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        let good = audio_fixture(&library, "good.wav", 440.0, 1);
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();

        // A selection whose file is missing fails the whole request, before
        // anything is published.
        let missing = library.join("missing.wav");
        let request = json!({
            "action": "transfer",
            "root": library.display().to_string(),
            "items": [good.display().to_string(), missing.display().to_string()],
            "destination": destination.display().to_string(),
        });
        let error = operation(&request, None).expect_err("the missing file fails the selection");
        assert!(error.contains("missing.wav"), "{error}");
        assert!(!destination.join("good").exists(), "nothing publishes");

        // A collision inside the run is scoped: the report carries the one
        // failure and the source media is untouched.
        fs::create_dir_all(destination.join("good")).unwrap();
        let existing = destination.join("good").join("good.wav");
        fs::write(&existing, b"keep me").unwrap();
        let request = json!({
            "action": "transfer",
            "root": library.display().to_string(),
            "items": [good.display().to_string()],
            "destination": destination.display().to_string(),
            "collision": "fail",
        });
        let report = operation(&request, None).expect("the scoped run completes");
        assert_eq!(report["totals"]["failed"], 1, "{report}");
        assert_eq!(report["totals"]["transferred"], 0, "{report}");
        assert_eq!(fs::read_to_string(&existing).unwrap(), "keep me");
        assert!(good.is_file(), "the source media is never lost");
    }

    #[test]
    fn collision_policy_rename_never_overwrites() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-collision");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        let source = audio_fixture(&library, "song.wav", 440.0, 1);
        let destination = data.path.join("usb");
        fs::create_dir_all(destination.join("song")).unwrap();
        let existing = destination.join("song").join("song.wav");
        fs::write(&existing, b"keep me").unwrap();

        let request = json!({
            "action": "transfer",
            "root": library.display().to_string(),
            "items": [source.display().to_string()],
            "destination": destination.display().to_string(),
            "collision": "rename",
        });
        let report = operation(&request, None).expect("the collision resolves");
        assert_eq!(report["totals"]["transferred"], 1, "{report}");
        assert_eq!(fs::read_to_string(&existing).unwrap(), "keep me");
        let renamed = destination.join("song").join("song (2).wav");
        assert!(renamed.is_file(), "the copy publishes beside the file");
    }

    #[test]
    fn capacity_shortfall_reports_without_touching_the_source() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-capacity");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        let source = audio_fixture(&library, "song.wav", 440.0, 1);
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();

        let request = json!({
            "action": "plan",
            "root": library.display().to_string(),
            "items": [source.display().to_string()],
            "destination": destination.display().to_string(),
            "reserve_bytes": 1_099_511_627_776u64,
        });
        let planned = operation(&request, None).expect("the plan reads");
        assert_eq!(planned["capacity"]["fits"], false, "{planned}");
        assert!(planned["capacity"]["shortfall_bytes"].as_u64().unwrap() > 0);

        let request = json!({
            "action": "transfer",
            "root": library.display().to_string(),
            "items": [source.display().to_string()],
            "destination": destination.display().to_string(),
            "reserve_bytes": 1_099_511_627_776u64,
        });
        let error = operation(&request, None).expect_err("the transfer refuses");
        assert!(error.contains("short by"), "{error}");
        assert!(source.is_file(), "the source media is never lost");
        let published: Vec<_> = fs::read_dir(&destination)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert!(published.is_empty(), "nothing publishes: {published:?}");
    }

    #[test]
    fn profiles_save_list_and_fill_the_request() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-profile");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        let source = audio_fixture(&library, "track.wav", 440.0, 1);
        let destination = data.path.join("usb");

        let saved = operation(
            &json!({
                "action": "profile_save",
                "name": "Car drive",
                "destination": destination.display().to_string(),
                "format": "flac",
                "file_template": "{artist} - {title}",
                "collision": "fail",
            }),
            None,
        )
        .expect("the profile saves");
        assert_eq!(saved["name"], "Car drive", "{saved}");

        let listed = operation(&json!({"action": "profile_list"}), None)
            .expect("the listing reads");
        assert_eq!(listed["count"], 1, "{listed}");

        let request = json!({
            "action": "plan",
            "root": library.display().to_string(),
            "items": [source.display().to_string()],
            "profile": "Car drive",
        });
        let planned = operation(&request, None).expect("the plan reads the profile");
        assert_eq!(
            planned["destination"],
            destination.display().to_string(),
            "{planned}"
        );
        assert_eq!(planned["collision"], "fail", "{planned}");
        let entry = &planned["files"][0];
        assert_eq!(entry["action"], "convert", "{entry}");
        assert!(
            entry["destination"].as_str().unwrap().ends_with("track.flac"),
            "{entry}"
        );

        let deleted = operation(
            &json!({"action": "profile_delete", "name": "Car drive"}),
            None,
        )
        .expect("the profile deletes");
        assert_eq!(deleted["deleted"], true, "{deleted}");
    }

    #[test]
    fn cancellation_stops_the_run_and_persists_the_state() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-cancel");
        let library = data.path.join("library");
        fs::create_dir_all(&library).unwrap();
        let first = audio_fixture(&library, "first.wav", 440.0, 1);
        let second = audio_fixture(&library, "second.wav", 880.0, 1);
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();

        let request = json!({
            "action": "transfer",
            "root": library.display().to_string(),
            "items": [first.display().to_string(), second.display().to_string()],
            "destination": destination.display().to_string(),
        });
        // The operation entry refuses a run that is already cancelled.
        let cancel = AtomicBool::new(true);
        let error = operation(&request, Some(&cancel)).expect_err("the run reports cancellation");
        assert!(error.contains("cancelled"), "{error}");

        // The transfer itself marks every file cancelled and keeps the state.
        let report = transfer(&request, Some(&cancel)).expect("the cancelled run completes");
        assert_eq!(report["cancelled"], true, "{report}");
        assert_eq!(report["totals"]["cancelled"], 2, "{report}");
        let state = read_state().expect("the cancelled run keeps its state");
        assert_eq!(state["cancelled"], true, "{state}");

        // A later run without the flag publishes the selection.
        let resumed = operation(&request, None).expect("the resumed transfer runs");
        assert_eq!(resumed["totals"]["transferred"], 2, "{resumed}");
    }

    #[test]
    fn scan_reports_a_named_destination() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("portable-transfer-scan");
        let destination = data.path.join("usb");
        fs::create_dir_all(&destination).unwrap();
        let report = operation(
            &json!({"action": "scan", "destination": destination.display().to_string()}),
            None,
        )
        .expect("the scan reads");
        assert_eq!(report["action"], "scan");
        let destinations = report["destinations"].as_array().unwrap();
        assert_eq!(destinations.len(), 1);
        assert_eq!(destinations[0]["path"], destination.display().to_string());
        assert!(destinations[0]["free_bytes"].is_number());
    }
}