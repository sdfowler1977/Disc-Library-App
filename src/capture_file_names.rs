//! Capture file names.
//!
//! A capture writes its songs to disk as they arrive. The names it gives
//! them are the names the recorder happened to use: a number and a title, a
//! station name and a timestamp, the file name the splitter cut them with.
//! A library wants something else - a name that states the title, the
//! genre, the season, the episode, the place in the sequence - and it wants
//! the same naming rule applied to every item in it.
//!
//! This operation is that rule. It takes any number of selected library
//! items, renders a name for each one from a template, shows what the names
//! would become, and applies the batch when the preview looks right. The
//! template is a runtime setting: it is edited, saved and changed between
//! runs without touching the program.
//!
//! The names come from the media itself and from the metadata the capture
//! recorded, in this order:
//!
//! * the capture manifest, which names the song a captured file holds;
//! * the tags the file carries;
//! * the name the file already has.
//!
//! The capture date is the day the file was written, which is the day the
//! capture recorded it. The season and the episode are what the name
//! states. The sequence number is the place the item holds in the batch,
//! counted from the sequence start the request names.
//!
//! Nothing here overwrites a file. A name that is already taken, a name
//! that cannot be written and a name that would land outside the folder are
//! all reported and left alone, and a batch that was applied can be undone
//! as one batch.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::audials_autotag::manifest::{CaptureManifest, MANIFEST_NAME};
use crate::audio_track_splitter::stream::{detect_format, InputFormat, R};
use crate::audio_track_splitter::tags::{read_input_tags, TrackTags};
use crate::library::OrganizerBatch;

/// The name this operation refuses under.
const CONTEXT: &str = "capture_file_names";

/// The actions the operation runs.
pub const ACTIONS: &[&str] = &["status", "items", "preview", "apply", "undo"];

/// The placeholders a name template may use.
pub const PLACEHOLDERS: &[&str] = &[
    "title",
    "genre",
    "capture_date",
    "season",
    "episode",
    "sequence",
    "artist",
    "album",
    "year",
    "track",
    "original_stem",
];

/// The ways a name that is already taken are handled.
pub const COLLISION_POLICIES: &[&str] = &["skip", "suffix", "abort"];

/// The template a batch starts from.
pub const DEFAULT_TEMPLATE: &str = "{sequence:03} - {title}";

/// The fields that may be persisted as saved defaults for this operation.
///
/// Paths are not on this list: a persisted preference must never redirect a
/// run to another library, so every path is named by the request.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "name_template",
    "sequence_start",
    "collision_policy",
    "metadata_read_bytes",
];

/// Count one file name in the units the platform's file systems count it
/// in. Windows file systems (NTFS, FAT32, exFAT, ReFS) carry a name
/// component in UTF-16 code units; Unix file systems carry it in bytes.
#[cfg(windows)]
fn name_units(name: &str) -> (usize, &'static str) {
    (name.encode_utf16().count(), "UTF-16 code units")
}
#[cfg(not(windows))]
fn name_units(name: &str) -> (usize, &'static str) {
    (name.len(), "bytes")
}

/// The longest file name component the platform's file systems carry: 255
/// UTF-16 code units on Windows, 255 bytes on Unix.
const MAX_NAME_UNITS: usize = 255;

/// The request the operation runs.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileNameRequest {
    /// The action to run. It defaults to `status`.
    #[serde(default)]
    pub action: Option<String>,
    /// The library folder the captured items live in.
    #[serde(default)]
    pub library_dir: Option<String>,
    /// The library items the batch covers, named by their path inside the
    /// library folder.
    #[serde(default)]
    pub items: Option<Vec<String>>,
    /// The template the names are rendered from.
    #[serde(default)]
    pub name_template: Option<String>,
    /// The number the first item of the batch carries.
    #[serde(default)]
    pub sequence_start: Option<u64>,
    /// Search this many bytes from the start, or the entire file at zero.
    #[serde(default)]
    pub metadata_read_bytes: u64,
    /// What happens to an item whose name is already taken.
    #[serde(default)]
    pub collision_policy: Option<String>,
    /// The library index the batch updates.
    #[serde(default)]
    pub catalog_path: Option<String>,
}

/// Process a selection of captured files.
///
/// The merged operation input - the built-in defaults, the persisted
/// operation settings and the explicit request fields - arrives already
/// combined; this entry point validates it, runs the requested action and
/// reports what happened. Invalid input is refused with the reason and
/// writes nothing.
pub fn operation(input: &Value) -> R<Value> {
    let request: FileNameRequest =
        serde_json::from_value(input.clone()).map_err(|error| format!("{CONTEXT}: {error}"))?;
    validate_values(&request)?;
    let action = request.action.as_deref().unwrap_or("status");
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "{CONTEXT}: unknown action {action:?}; expected {}",
            ACTIONS.join(", ")
        ));
    }
    let mut report = match action {
        "status" => Ok(status_report()),
        "items" => list_items(&request),
        "preview" => preview(&request),
        "apply" => apply(&request),
        "undo" => undo(&request),
        other => Err(format!("{CONTEXT}: unknown action {other:?}")),
    }?;
    // Every answer names the action it answers, so the pages that show the
    // result can tell a preview from an apply without reading the request.
    if let Some(object) = report.as_object_mut() {
        object.insert("action".to_owned(), json!(action));
        if action != "undo" {
            object.insert(
                "metadata_read_bytes".to_owned(),
                json!(request.metadata_read_bytes),
            );
        }
    }
    Ok(report)
}

/// Validate one saved operation document against this operation's saved
/// defaults allowlist and value bounds.
///
/// Any key outside [`SAVED_DEFAULT_FIELDS`], any null value, or any value
/// that fails a type, range or template check is refused here before it can
/// be written to `studio.json` or redirect a later run.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "{CONTEXT}: unknown field `{key}` in saved defaults"
            ));
        }
        if value.is_null() {
            return Err(format!("{CONTEXT}: saved default `{key}` cannot be null"));
        }
    }
    let request: FileNameRequest = serde_json::from_value(Value::Object(values.clone()))
        .map_err(|error| format!("{CONTEXT}: {error}"))?;
    validate_values(&request)
}

/// Validate one dotted `capture_file_names.<field>` setting value using
/// the exact same [`validate_defaults`] rules enforced on whole-JSON saved
/// defaults.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut single = Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// Check every value the request carries, so a bad value is refused before
/// any file is written.
pub fn validate_values(request: &FileNameRequest) -> R<()> {
    if let Some(policy) = request.collision_policy.as_deref() {
        if !COLLISION_POLICIES.contains(&policy) {
            return Err(format!(
                "{CONTEXT}: collision_policy must be one of {}, got {policy:?}",
                COLLISION_POLICIES.join(", ")
            ));
        }
    }
    if let Some(template) = request.name_template.as_deref() {
        if template.trim().is_empty() {
            return Err(format!("{CONTEXT}: the name template cannot be empty"));
        }
        validate_template(template)?;
    }
    Ok(())
}

/// Check that the template only asks for placeholders and widths this
/// operation carries, before it is saved or used.
pub fn validate_template(template: &str) -> R<()> {
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or_else(|| {
            format!("{CONTEXT}: the name template has an unclosed placeholder at byte {open}")
        })?;
        let spec = &after[..close];
        parse_placeholder_spec(spec)?;
        rest = &after[close + 1..];
    }
    Ok(())
}

/// The status the operation reports when it is asked what it can do.
pub fn status_report() -> Value {
    json!({
        "actions": ACTIONS,
        "placeholders": PLACEHOLDERS,
        "collision_policies": COLLISION_POLICIES,
        "default_template": DEFAULT_TEMPLATE,
        "saved_default_fields": SAVED_DEFAULT_FIELDS,
        "network": false,
    })
}

/// What the plan says about one selected item.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PlanStatus {
    /// The item can be renamed as planned.
    Ready,
    /// The planned name is the name the item already has.
    Unchanged,
    /// The planned name is already taken.
    Collision,
    /// The planned name cannot be written.
    Invalid,
}

impl PlanStatus {
    /// The name the status carries in the report.
    fn as_str(self) -> &'static str {
        match self {
            PlanStatus::Ready => "ready",
            PlanStatus::Unchanged => "unchanged",
            PlanStatus::Collision => "collision",
            PlanStatus::Invalid => "invalid",
        }
    }
}

/// One library item the batch may rename.
#[derive(Clone, Debug)]
struct Item {
    /// The file the item is.
    path: PathBuf,
    /// The path of the file inside the library folder.
    relative: String,
    /// The name of the file.
    file_name: String,
    /// The name of the file without its extension.
    stem: String,
    /// The extension of the file, without the dot.
    extension: String,
    /// The size of the file in bytes.
    size_bytes: u64,
    /// The manifest and segment path used to name this item.
    manifest: Option<(PathBuf, String)>,
    /// The values the name template may draw on.
    values: BTreeMap<String, String>,
}

/// One planned rename.
#[derive(Clone, Debug)]
struct PlanEntry {
    /// The item the plan covers.
    item: Item,
    /// The name the item would carry.
    target_name: String,
    /// The path the item would move to.
    target_path: PathBuf,
    /// What the plan says about the item.
    status: PlanStatus,
    /// Why the item cannot be renamed, when it cannot.
    reason: Option<String>,
    /// The sidecars that travel with the item: the old path and the new.
    companions: Vec<(PathBuf, PathBuf)>,
    /// The capture manifest entries that name the item: the manifest, the
    /// path it names now and the path it would name.
    manifest_edits: Vec<(PathBuf, String, String)>,
}

/// The plan for one batch.
#[derive(Clone, Debug, Default)]
struct Plan {
    /// Every selected item, in the order it was selected.
    entries: Vec<PlanEntry>,
}

impl Plan {
    /// The items that can be renamed.
    fn ready(&self) -> impl Iterator<Item = &PlanEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.status == PlanStatus::Ready)
    }

    /// The items whose name is already taken.
    fn collisions(&self) -> Vec<&PlanEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.status == PlanStatus::Collision)
            .collect()
    }

    /// The items whose name cannot be written.
    fn invalid(&self) -> Vec<&PlanEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.status == PlanStatus::Invalid)
            .collect()
    }

    /// The items whose name would not change.
    fn unchanged(&self) -> Vec<&PlanEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.status == PlanStatus::Unchanged)
            .collect()
    }
}

/// Report the library items the batch may cover.
///
/// Nothing is written: the listing names the items, the place each one
/// holds in the listing and the values a template can draw on, so a caller
/// can choose the items the batch covers before naming a template.
fn list_items(request: &FileNameRequest) -> R<Value> {
    let library_dir = library_dir(request)?;
    let extensions = crate::library::configured_extensions();
    let mut files = Vec::new();
    collect_media(&library_dir, &extensions, &mut files)?;
    files.sort();
    let mut items = Vec::with_capacity(files.len());
    for (index, item) in read_items(&files, &library_dir, 1, request.metadata_read_bytes)?
        .into_iter()
        .enumerate()
    {
        items.push(json!({
            "path": item.relative,
            "file_name": item.file_name,
            "size_bytes": item.size_bytes,
            "metadata_limited": request.metadata_read_bytes != 0 && request.metadata_read_bytes < item.size_bytes,
            "sequence": index as u64 + 1,
            "captured": item.manifest.is_some(),
            "values": item.values,
        }));
    }
    Ok(json!({
        "directory": library_dir.display().to_string(),
        "count": items.len(),
        "items": items,
        "placeholders": PLACEHOLDERS,
    }))
}

/// Report the names the batch would give the selected items.
///
/// Nothing is written. The report names every selected item, the name it
/// would carry and the name it has now, and it says which items cannot be
/// renamed and why.
fn preview(request: &FileNameRequest) -> R<Value> {
    let library_dir = library_dir(request)?;
    let plan = build_plan(request, &library_dir)?;
    Ok(plan_report(&plan, &library_dir, request, false))
}

/// Apply the batch.
///
/// Every item the plan holds ready is renamed, the sidecars that travel
/// with it travel with it, the capture manifest that names it names it
/// again under the new name, the library index follows and the queued
/// references follow. Failures include any errors encountered during rollback.
fn apply(request: &FileNameRequest) -> R<Value> {
    let library_dir = library_dir(request)?;
    OrganizerBatch::run(&library_dir, "Apply", |batch| {
        apply_batch(request, &library_dir, batch)
    })
    .map_err(|error| {
        if error.starts_with(CONTEXT) {
            error
        } else {
            format!("{CONTEXT}: {error}")
        }
    })
}

fn apply_batch(
    request: &FileNameRequest,
    library_dir: &Path,
    batch: &mut OrganizerBatch,
) -> R<Value> {
    let canonical_library = canonicalize_library_dir(library_dir)?;
    let policy = request.collision_policy.as_deref().unwrap_or("skip");
    let plan = build_plan(request, library_dir)?;
    if policy == "abort" && !plan.collisions().is_empty() {
        let first = plan.collisions()[0];
        return Err(format!(
            "{}. The collision policy is abort. Nothing was renamed.",
            first.reason.as_deref().unwrap_or("File name collision")
        ));
    }
    let ready: Vec<PlanEntry> = plan.ready().cloned().collect();
    if ready.is_empty() {
        let mut report = plan_report(&plan, library_dir, request, true);
        report["applied"] = json!(0);
        report["undo_available"] = json!(false);
        return Ok(report);
    }

    // Re-verify every source and target stays inside the selected library
    // before mutating disk.
    for entry in &ready {
        ensure_within_library(&entry.item.path, library_dir, &canonical_library)?;
        ensure_target_within_library(&entry.target_path, library_dir, &canonical_library)?;
        for (from, to) in &entry.companions {
            ensure_within_library(from, library_dir, &canonical_library)?;
            ensure_target_within_library(to, library_dir, &canonical_library)?;
        }
    }

    let mut journal_entries: Vec<Value> = Vec::with_capacity(ready.len());
    let catalog_path = catalog_path(request);
    let mut renames = HashMap::new();
    for entry in &ready {
        batch.move_file(&entry.item.path, &entry.target_path)?;
        renames.insert(
            entry.item.path.display().to_string(),
            entry.target_path.display().to_string(),
        );
        for (from, to) in &entry.companions {
            batch.move_file(from, to)?;
        }
        for (manifest_path, from_path, to_path) in &entry.manifest_edits {
            batch.snapshot_file(manifest_path)?;
            rewrite_manifest(manifest_path, from_path, to_path)?;
        }
        journal_entries.push(json!({
            "from": entry.item.file_name,
            "to": entry.target_name,
            "from_path": entry.item.path.display().to_string(),
            "to_path": entry.target_path.display().to_string(),
            "size_bytes": entry.item.size_bytes,
            "catalog_path": catalog_path,
            "companions": entry.companions.iter().map(|(from, to)| json!({
                "from_path": from.display().to_string(),
                "to_path": to.display().to_string(),
            })).collect::<Vec<Value>>(),
            "manifest_edits": entry.manifest_edits.iter().map(|(manifest, from, to)| json!({
                "manifest_path": manifest.display().to_string(),
                "from_path": from,
                "to_path": to,
            })).collect::<Vec<Value>>(),
        }));
    }

    let catalog = update_catalog(&catalog_path, &ready, batch)?;
    let queued = update_queued_references(&renames, batch)?;
    batch.append_journal(&journal_entries)?;
    let mut report = plan_report(&plan, library_dir, request, true);
    report["applied"] = json!(ready.len());
    report["catalog_path"] = json!(catalog_path.display().to_string());
    report["catalog_entries_updated"] = json!(catalog);
    report["queued_references_updated"] = json!(queued);
    report["undo_available"] = json!(true);
    report["journal_path"] = json!(crate::library::organizer_journal_file(library_dir)
        .display()
        .to_string());
    Ok(report)
}

/// Undo the batch that was applied last to the library folder.
///
/// The undo journal of the library holds every applied batch, so one undo
/// serves the library whatever wrote the batch.
fn undo(request: &FileNameRequest) -> R<Value> {
    let library_dir = library_dir(request)?;
    let catalog_path = request
        .catalog_path
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(Path::new);
    let mut report = crate::library::organizer_undo_dir(&library_dir, catalog_path)
        .map_err(|error| format!("{CONTEXT}: {error}"))?;
    report["operation"] = json!(CONTEXT);
    Ok(report)
}

/// Build the plan for the selected items.
fn build_plan(request: &FileNameRequest, library_dir: &Path) -> R<Plan> {
    let selection = request.items.clone().unwrap_or_default();
    if selection.is_empty() {
        return Err(format!(
            "{CONTEXT}: no library items were selected; name the items the batch covers"
        ));
    }
    let canonical_library = canonicalize_library_dir(library_dir)?;
    let template = request
        .name_template
        .clone()
        .unwrap_or_else(|| DEFAULT_TEMPLATE.to_owned());
    validate_template(&template)?;
    let sequence_start = request.sequence_start.unwrap_or(1);
    let policy = request.collision_policy.as_deref().unwrap_or("skip");

    // The selection is resolved first, so the sequence number each item
    // carries follows the order it was selected in.
    let mut paths: Vec<PathBuf> = Vec::with_capacity(selection.len());
    let mut seen: HashSet<PathBuf> = HashSet::new();
    for name in &selection {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (path, canonical_path) = resolve_selection(trimmed, library_dir, &canonical_library)?;
        if !seen.insert(canonical_path) {
            return Err(format!(
                "{CONTEXT}: the item {} is selected twice",
                path.display()
            ));
        }
        paths.push(path);
    }
    if paths.is_empty() {
        return Err(format!(
            "{CONTEXT}: no library items were selected; name the items the batch covers"
        ));
    }

    let extensions = crate::library::configured_extensions();
    let mut plan = Plan::default();
    let mut claimed = HashSet::new();
    let mut sidecar_sources = HashSet::new();
    for item in read_items(
        &paths,
        library_dir,
        sequence_start,
        request.metadata_read_bytes,
    )? {
        let stem = sanitize_name(&render_template(&template, &item.values)?);
        let target_name = with_extension(&stem, &item.extension);
        let mut entry = PlanEntry {
            target_path: item.path.with_file_name(&target_name),
            target_name,
            item,
            status: PlanStatus::Ready,
            reason: None,
            companions: Vec::new(),
            manifest_edits: Vec::new(),
        };
        if let Err(problem) = validate_name(&stem).and_then(|_| validate_name(&entry.target_name)) {
            entry.status = PlanStatus::Invalid;
            entry.reason = Some(problem);
        } else if stem == entry.item.stem {
            entry.status = PlanStatus::Unchanged;
            entry.reason = Some("the template gives the item the name it already has".to_owned());
        } else {
            let path = &entry.item.path;
            let sources = companions_of(path, &extensions, &paths)?;
            let parent = canonicalize_library_dir(path.parent().unwrap_or(library_dir))?;
            let mut group = vec![entry.item.extension.as_str()];
            for (source, extension) in &sources {
                let canonical = ensure_within_library(source, library_dir, &canonical_library)?;
                if sidecar_sources.contains(&canonical) {
                    entry.status = PlanStatus::Collision;
                    entry.reason = Some(format!(
                        "{} already belongs to another item",
                        source.display()
                    ));
                    break;
                }
                if group.contains(&extension.as_str()) {
                    entry.status = PlanStatus::Collision;
                    entry.reason = Some(format!("Two files would share the extension {extension}"));
                    break;
                }
                group.push(extension);
            }
            if entry.status == PlanStatus::Ready {
                match available_stem(&parent, &stem, &group, &claimed, policy == "suffix")? {
                    Destination::Invalid(problem) => {
                        entry.status = PlanStatus::Invalid;
                        entry.reason = Some(problem);
                    }
                    Destination::Collision(occupied) => {
                        entry.status = PlanStatus::Collision;
                        entry.reason = Some(format!("{} already exists", occupied.display()));
                    }
                    Destination::Available(stem) => {
                        entry.target_name = with_extension(&stem, &entry.item.extension);
                        entry.target_path = path.with_file_name(&entry.target_name);
                        ensure_target_within_library(
                            &entry.target_path,
                            library_dir,
                            &canonical_library,
                        )?;
                        claimed.insert(parent.join(&entry.target_name));
                        for (source, extension) in sources {
                            let name = with_extension(&stem, &extension);
                            let target = path.with_file_name(&name);
                            ensure_target_within_library(&target, library_dir, &canonical_library)?;
                            sidecar_sources.insert(ensure_within_library(
                                &source,
                                library_dir,
                                &canonical_library,
                            )?);
                            claimed.insert(parent.join(name));
                            entry.companions.push((source, target));
                        }
                        if let Some((manifest, current)) = &entry.item.manifest {
                            let updated = replace_file_name(current, &entry.target_name);
                            entry
                                .manifest_edits
                                .push((manifest.clone(), current.clone(), updated));
                        }
                    }
                }
            }
        }
        plan.entries.push(entry);
    }
    Ok(plan)
}

#[derive(Debug, PartialEq)]
enum Destination {
    Available(String),
    Collision(PathBuf),
    Invalid(String),
}

/// Probe one common basename for all destinations, including names already
/// reserved by earlier items. The first candidate has no numeric suffix.
fn available_stem(
    parent: &Path,
    original: &str,
    extensions: &[&str],
    claimed: &HashSet<PathBuf>,
    suffix: bool,
) -> R<Destination> {
    let mut index = 1u64;
    loop {
        let stem = if index == 1 {
            original.to_owned()
        } else {
            format!("{original} ({index})")
        };
        let mut collision = None;
        for extension in extensions {
            let name = with_extension(&stem, extension);
            if let Err(error) = validate_name(&name) {
                return Ok(Destination::Invalid(error));
            }
            let target = parent.join(name);
            if claimed.contains(&target) || occupied(&target)? {
                collision = Some(target);
                break;
            }
        }
        let Some(taken) = collision else {
            return Ok(Destination::Available(stem));
        };
        if !suffix || index == u64::MAX {
            return Ok(Destination::Collision(taken));
        }
        index += 1;
    }
}

/// A dangling link occupies a name. Only a missing entry is free.
fn occupied(path: &Path) -> R<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(format!(
            "{CONTEXT}: cannot inspect {}: {error}",
            path.display()
        )),
    }
}

/// Report the plan.
fn plan_report(plan: &Plan, library_dir: &Path, request: &FileNameRequest, applied: bool) -> Value {
    let entries: Vec<Value> = plan
        .entries
        .iter()
        .map(|entry| {
            json!({
                "from": entry.item.file_name,
                "to": entry.target_name,
                "from_path": entry.item.path.display().to_string(),
                "to_path": entry.target_path.display().to_string(),
                "status": entry.status.as_str(),
                "reason": entry.reason,
                "sequence": entry.item.values.get("sequence").cloned(),
                "metadata_limited": request.metadata_read_bytes != 0 && request.metadata_read_bytes < entry.item.size_bytes,
                "values": entry.item.values,
                "companions": entry.companions.iter().map(|(from, to)| json!({
                    "from_path": from.display().to_string(),
                    "to_path": to.display().to_string(),
                })).collect::<Vec<Value>>(),
            })
        })
        .collect();
    json!({
        "directory": library_dir.display().to_string(),
        "template": request.name_template.clone().unwrap_or_else(|| DEFAULT_TEMPLATE.to_owned()),
        "collision_policy": request.collision_policy.clone().unwrap_or_else(|| "skip".to_owned()),
        "selected": plan.entries.len(),
        "ready": plan.ready().count(),
        "unchanged": plan.unchanged().len(),
        "collisions": plan.collisions().len(),
        "invalid": plan.invalid().len(),
        "applied": applied,
        "entries": entries,
    })
}

/// The library folder the batch works on.
fn library_dir(request: &FileNameRequest) -> R<PathBuf> {
    let dir = request
        .library_dir
        .as_deref()
        .map(str::trim)
        .filter(|dir| !dir.is_empty())
        .ok_or_else(|| {
            format!("{CONTEXT}: the library folder is not named; name the folder the captured items live in")
        })?;
    let path = PathBuf::from(dir);
    if !path.is_dir() {
        return Err(format!(
            "{CONTEXT}: the library folder does not exist: {}",
            path.display()
        ));
    }
    Ok(path)
}

/// The library index the batch updates.
fn catalog_path(request: &FileNameRequest) -> PathBuf {
    request
        .catalog_path
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(crate::library::configured_catalog_path)
}

/// Canonicalize the library directory so containment checks resolve symlinks
/// and relative segments consistently.
fn canonicalize_library_dir(library_dir: &Path) -> R<PathBuf> {
    fs::canonicalize(library_dir).map_err(|error| {
        format!(
            "{CONTEXT}: cannot resolve the library folder {}: {error}",
            library_dir.display()
        )
    })
}

/// Whether a path string carries a parent directory traversal segment (`..`).
fn has_parent_component(raw: &str) -> bool {
    Path::new(raw)
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
        || raw.split(['/', '\\']).any(|segment| segment == "..")
}

/// Verify an existing file path has no parent components and canonicalizes
/// inside the selected library folder.
fn ensure_within_library(path: &Path, library_dir: &Path, canonical_library: &Path) -> R<PathBuf> {
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(format!(
            "{CONTEXT}: the selected item {} contains a parent directory component (\"..\") and is outside the library folder {}",
            path.display(),
            library_dir.display()
        ));
    }
    let canonical_path = fs::canonicalize(path).map_err(|error| {
        format!(
            "{CONTEXT}: cannot resolve the selected item {}: {error}",
            path.display()
        )
    })?;
    if !canonical_path.starts_with(canonical_library) {
        return Err(format!(
            "{CONTEXT}: the selected item {} is outside the library folder {}",
            path.display(),
            library_dir.display()
        ));
    }
    Ok(canonical_path)
}

/// Verify a planned destination path cannot escape the selected library folder.
fn ensure_target_within_library(
    target_path: &Path,
    library_dir: &Path,
    canonical_library: &Path,
) -> R<()> {
    if target_path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(format!(
            "{CONTEXT}: the destination {} contains a parent directory component (\"..\") and is outside the library folder {}",
            target_path.display(),
            library_dir.display()
        ));
    }
    let Some(file_name) = target_path.file_name().and_then(|name| name.to_str()) else {
        return Err(format!(
            "{CONTEXT}: the destination {} has no file name",
            target_path.display()
        ));
    };
    if file_name == "." || file_name == ".." || file_name.contains('/') || file_name.contains('\\')
    {
        return Err(format!(
            "{CONTEXT}: the destination {} escapes the library folder {}",
            target_path.display(),
            library_dir.display()
        ));
    }
    let Some(parent) = target_path.parent() else {
        return Err(format!(
            "{CONTEXT}: the destination {} is outside the library folder {}",
            target_path.display(),
            library_dir.display()
        ));
    };
    let canonical_parent = fs::canonicalize(parent).map_err(|error| {
        format!(
            "{CONTEXT}: cannot resolve the destination folder {}: {error}",
            parent.display()
        )
    })?;
    if !canonical_parent.starts_with(canonical_library) {
        return Err(format!(
            "{CONTEXT}: the destination {} is outside the library folder {}",
            target_path.display(),
            library_dir.display()
        ));
    }
    Ok(())
}

/// Resolve one selected item to the file it names.
///
/// A name inside the library folder is taken to be relative to it. Any path
/// carrying a parent component (`..`) or canonicalizing outside the library
/// folder is refused before any rename can run.
fn resolve_selection(
    name: &str,
    library_dir: &Path,
    canonical_library: &Path,
) -> R<(PathBuf, PathBuf)> {
    if has_parent_component(name) {
        return Err(format!(
            "{CONTEXT}: the selected item {name:?} contains a parent directory component (\"..\") and is outside the library folder {}",
            library_dir.display()
        ));
    }
    let candidate = PathBuf::from(name);
    let path = if candidate.is_absolute() {
        candidate
    } else {
        library_dir.join(candidate)
    };
    let metadata = fs::metadata(&path).map_err(|error| {
        format!(
            "{CONTEXT}: the selected item is not a file: {}: {error}",
            path.display()
        )
    })?;
    if !metadata.is_file() {
        return Err(format!(
            "{CONTEXT}: the selected item is not a file: {}",
            path.display()
        ));
    }
    let canonical_path = ensure_within_library(&path, library_dir, canonical_library)?;
    Ok((path, canonical_path))
}

/// Resolve every sequence number before starting any metadata work. The
/// scheduler preserves input order for collision handling and reporting.
fn read_items(
    paths: &[PathBuf],
    library_dir: &Path,
    first: u64,
    metadata_read_bytes: u64,
) -> R<Vec<Item>> {
    let selection = paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let sequence = first.checked_add(index as u64).ok_or_else(|| {
                format!(
                    "{CONTEXT}: sequence overflow for {} items starting at {first}",
                    paths.len()
                )
            })?;
            Ok((path, sequence))
        })
        .collect::<R<Vec<_>>>()?;
    let topology = crate::media_pipeline::active_topology(false);
    let (items, _) = crate::media_pipeline::compute::parallel_map_scheduled(
        &topology,
        CONTEXT,
        0,
        &selection,
        |&(path, sequence)| read_item(path, library_dir, sequence, metadata_read_bytes),
    );
    items.into_iter().collect()
}

/// Read one library item and the values its name template can draw on.
fn read_item(path: &Path, library_dir: &Path, sequence: u64, metadata_read_bytes: u64) -> R<Item> {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("")
        .to_owned();
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("")
        .to_owned();
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_owned();
    let metadata = fs::metadata(path).map_err(|error| {
        format!(
            "{CONTEXT}: cannot read metadata for {}: {error}",
            path.display()
        )
    })?;
    let size_bytes = metadata.len();
    let relative = path
        .strip_prefix(library_dir)
        .map(|path| path.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| file_name.clone());

    let tags = crate::media_organizer::auto_tag(path);
    let embedded = embedded_tags(path, size_bytes, metadata_read_bytes).map_err(|error| {
        format!(
            "{CONTEXT}: cannot read tags for {}: {error}",
            path.display()
        )
    })?;
    let manifest = manifest_naming(path, library_dir)?;
    let segment = manifest
        .as_ref()
        .and_then(|(_, manifest)| manifest.segment_for_file(&file_name));

    let title = segment
        .and_then(|segment| segment.title.clone())
        .or_else(|| embedded.as_ref().and_then(|tags| tags.title.clone()))
        .or_else(|| tags.title.clone())
        .unwrap_or_default();
    let artist = segment
        .and_then(|segment| segment.artist.clone())
        .or_else(|| embedded.as_ref().and_then(|tags| tags.artist.clone()))
        .or_else(|| tags.artist.clone())
        .unwrap_or_default();
    let album = segment
        .and_then(|segment| segment.album.clone())
        .or_else(|| {
            manifest
                .as_ref()
                .and_then(|(_, manifest)| manifest.album.clone())
        })
        .or_else(|| embedded.as_ref().and_then(|tags| tags.album.clone()))
        .or_else(|| tags.album.clone())
        .unwrap_or_default();
    let genre = segment
        .and_then(|segment| segment.genre.clone())
        .or_else(|| {
            manifest
                .as_ref()
                .and_then(|(_, manifest)| manifest.genre.clone())
        })
        .or_else(|| embedded.as_ref().and_then(|tags| tags.genre.clone()))
        .unwrap_or_default();
    let track = segment
        .and_then(|segment| segment.track_number.map(u32::from))
        .or_else(|| {
            embedded
                .as_ref()
                .and_then(|tags| tags.track_number.map(u32::from))
        })
        .or(tags.track);
    let year = embedded
        .as_ref()
        .and_then(|tags| tags.year.map(u32::from))
        .or(tags.year);

    let mut values = BTreeMap::new();
    values.insert("title".to_owned(), title);
    values.insert("artist".to_owned(), artist);
    values.insert("album".to_owned(), album);
    values.insert("genre".to_owned(), genre);
    values.insert("season".to_owned(), number_text(tags.season));
    values.insert("episode".to_owned(), number_text(tags.episode));
    values.insert("track".to_owned(), number_text(track));
    values.insert("year".to_owned(), number_text(year));
    let modified = metadata.modified().map_err(|error| {
        format!(
            "{CONTEXT}: cannot read modification time for {}: {error}",
            path.display()
        )
    })?;
    values.insert("capture_date".to_owned(), capture_date(modified));
    values.insert("sequence".to_owned(), sequence.to_string());
    values.insert("original_stem".to_owned(), stem.clone());

    Ok(Item {
        path: path.to_path_buf(),
        relative,
        file_name,
        stem,
        extension,
        size_bytes,
        manifest: manifest
            .as_ref()
            .and_then(|(path, _)| Some((path.clone(), segment?.path.clone()?))),
        values,
    })
}

/// The number a placeholder carries, as text.
fn number_text(value: Option<u32>) -> String {
    value.map(|value| value.to_string()).unwrap_or_default()
}

/// The day the file was written, which is the day the capture recorded it.
fn capture_date(modified: std::time::SystemTime) -> String {
    let Ok(since) = modified.duration_since(std::time::UNIX_EPOCH) else {
        return String::new();
    };
    let days = (since.as_secs() / 86_400) as i64;
    let (year, month, day) = crate::radio_podcast::recorder_manager::civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}")
}

/// With no prefix limit, follow container offsets and skip media payloads.
/// An explicit shorter range restricts the tag parser to those bytes.
fn embedded_tags(path: &Path, size: u64, limit: u64) -> R<Option<TrackTags>> {
    let mut file = fs::File::open(path).map_err(|error| error.to_string())?;
    let length = if limit == 0 { size } else { size.min(limit) };
    let mut header = [0u8; 12];
    let header = &mut header[..length.min(12) as usize];
    file.read_exact(header).map_err(|error| error.to_string())?;
    let Some(format) = detect_format(header) else {
        return Ok(None);
    };
    if format == InputFormat::Wav {
        return Ok(None);
    }
    if length == size {
        return crate::music_video_rip::identify::read_container_tags(path, format).map(Some);
    }
    let bytes = usize::try_from(length).map_err(|_| "Metadata range exceeds addressable memory")?;
    let mut prefix = crate::memory_budget::AccountedVec::new(
        CONTEXT,
        crate::memory_budget::shared_mode().is_yolo(),
    );
    prefix.resize_filled(bytes, 0u8, "capture metadata range")?;
    prefix[..header.len()].copy_from_slice(header);
    file.read_exact(&mut prefix[header.len()..])
        .map_err(|error| error.to_string())?;
    Ok(Some(read_input_tags(format, &prefix)))
}

/// Missing manifests are optional. An existing, unreadable manifest must
/// never be skipped when a batch would leave its paths stale.
fn manifest_naming(path: &Path, library_dir: &Path) -> R<Option<(PathBuf, CaptureManifest)>> {
    let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
        return Ok(None);
    };
    let parent = path.parent().filter(|parent| *parent != library_dir);
    for dir in parent.into_iter().chain([library_dir]) {
        let candidate = dir.join(MANIFEST_NAME);
        if !occupied(&candidate)? {
            continue;
        }
        let manifest =
            CaptureManifest::read(&candidate).map_err(|error| format!("{CONTEXT}: {error}"))?;
        if manifest.segment_for_file(file_name).is_some() {
            return Ok(Some((candidate, manifest)));
        }
    }
    Ok(None)
}

/// The path a manifest entry would carry when the file it names is renamed.
fn replace_file_name(path: &str, file_name: &str) -> String {
    let separator = path.rfind(['/', '\\']).map(|index| index + 1).unwrap_or(0);
    let mut updated = path[..separator].to_owned();
    updated.push_str(file_name);
    updated
}

/// Rewrite one capture manifest entry to name the new path.
pub(crate) fn rewrite_manifest(manifest_path: &Path, from_path: &str, to_path: &str) -> R<()> {
    let mut manifest = CaptureManifest::read(manifest_path)?;
    for segment in manifest.segments.iter_mut() {
        if segment.path.as_deref() == Some(from_path) {
            segment.path = Some(to_path.to_owned());
        }
    }
    let text = serde_json::to_string_pretty(&manifest).map_err(|error| error.to_string())?;
    crate::queue::save(manifest_path, &text).map_err(|error| {
        format!(
            "Cannot update manifest {}: {error}",
            manifest_path.display()
        )
    })
}

/// The sidecars that travel with the item: the files beside it that carry
/// its name and are not media of their own.
fn companions_of(
    path: &Path,
    extensions: &[String],
    selection: &[PathBuf],
) -> R<Vec<(PathBuf, String)>> {
    let Some(parent) = path.parent() else {
        return Ok(Vec::new());
    };
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("");
    let extension = path.extension().and_then(|extension| extension.to_str());
    let entries = fs::read_dir(parent).map_err(|error| {
        format!(
            "{CONTEXT}: cannot read library directory {}: {error}",
            parent.display()
        )
    })?;
    let mut companions = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "{CONTEXT}: cannot read entry in library directory {}: {error}",
                parent.display()
            )
        })?;
        let candidate = entry.path();
        if candidate == path {
            continue;
        }
        if selection.contains(&candidate) {
            continue;
        }
        let candidate_stem = candidate
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("");
        if candidate_stem != stem {
            continue;
        }
        let metadata = fs::metadata(&candidate).map_err(|error| {
            format!("{CONTEXT}: cannot inspect {}: {error}", candidate.display())
        })?;
        if !metadata.is_file() {
            continue;
        }
        let Some(candidate_extension) = candidate
            .extension()
            .and_then(|extension| extension.to_str())
        else {
            continue;
        };
        if Some(candidate_extension) == extension {
            continue;
        }
        let lowered = candidate_extension.to_ascii_lowercase();
        if extensions
            .iter()
            .any(|known| known.trim_start_matches('.').eq_ignore_ascii_case(&lowered))
        {
            continue;
        }
        companions.push((candidate, lowered));
    }
    companions.sort();
    Ok(companions)
}

/// Render one name from the template and the values of one item.
fn render_template(template: &str, values: &BTreeMap<String, String>) -> R<String> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or_else(|| {
            format!("{CONTEXT}: the name template has an unclosed placeholder at byte {open}")
        })?;
        out.push_str(&render_placeholder(&after[..close], values)?);
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Parse and validate one placeholder specification, such as `title` or
/// `sequence:07`.
fn parse_placeholder_spec(spec: &str) -> R<(&str, Option<(bool, usize)>)> {
    let (name, width) = match spec.split_once(':') {
        Some((name, width)) => (name.trim(), Some(width.trim())),
        None => (spec.trim(), None),
    };
    if !PLACEHOLDERS.contains(&name) {
        return Err(format!(
            "{CONTEXT}: the name template placeholder {{{spec}}} is not a placeholder this operation carries; expected {}",
            PLACEHOLDERS.join(", ")
        ));
    }
    let Some(width) = width else {
        return Ok((name, None));
    };
    let (zero_padded, digits) = match width.strip_prefix('0') {
        Some(rest) => (true, rest),
        None => (false, width),
    };
    let digits: usize = digits.parse().map_err(|_| {
        format!("{CONTEXT}: the name template placeholder {{{spec}}} needs a numeric width")
    })?;
    if !(1..=MAX_NAME_UNITS).contains(&digits) {
        return Err(format!(
            "{CONTEXT}: the name template placeholder {{{spec}}} needs a width between 1 and {MAX_NAME_UNITS}"
        ));
    }
    Ok((name, Some((zero_padded, digits))))
}

/// Render one placeholder of the name template.
fn render_placeholder(spec: &str, values: &BTreeMap<String, String>) -> R<String> {
    let (name, width) = parse_placeholder_spec(spec)?;
    let Some(value) = values.get(name) else {
        return Err(format!(
            "{CONTEXT}: the name template placeholder {{{spec}}} is not a placeholder this operation carries; expected {}",
            PLACEHOLDERS.join(", ")
        ));
    };
    let Some((zero_padded, digits)) = width else {
        return Ok(value.clone());
    };
    let Ok(number) = value.parse::<u64>() else {
        // A width only shapes a number; text is left as it is.
        return Ok(value.clone());
    };
    Ok(if zero_padded {
        format!("{number:0digits$}")
    } else {
        number.to_string()
    })
}

/// Bring a rendered name into the shape a file name can carry.
///
/// The characters a file name cannot hold become spaces and the runs of
/// spaces are closed up, so a title that carries a slash still names a
/// file.
fn sanitize_name(text: &str) -> String {
    let mut replaced = String::with_capacity(text.len());
    for character in text.chars() {
        if character.is_control()
            || matches!(
                character,
                '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'
            )
        {
            replaced.push(' ');
        } else {
            replaced.push(character);
        }
    }
    let mut out = String::with_capacity(replaced.len());
    let mut space = false;
    for character in replaced.chars() {
        if character.is_whitespace() {
            space = true;
            continue;
        }
        if space && !out.is_empty() {
            out.push(' ');
        }
        space = false;
        out.push(character);
    }
    out
}

/// Check that a name can be written as a file name.
fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("the template gives the item an empty name".to_owned());
    }
    if name == "." || name == ".." {
        return Err("the template gives the item a folder name".to_owned());
    }
    let (units, unit_label) = name_units(name);
    if units > MAX_NAME_UNITS {
        return Err(format!(
            "the name is {units} {unit_label} long, and a file name cannot be longer than {MAX_NAME_UNITS} {unit_label} on this platform"
        ));
    }
    if name.contains('/') || name.contains('\\') {
        return Err("the name carries a path separator".to_owned());
    }
    Ok(())
}

/// The file name a stem and an extension make.
fn with_extension(stem: &str, extension: &str) -> String {
    if extension.is_empty() {
        stem.to_owned()
    } else {
        format!("{stem}.{extension}")
    }
}

/// Collect every media file under a folder.
///
/// Any filesystem error reading the root or a nested directory is reported
/// directly so callers never mistake a partial listing for a complete one.
fn collect_media(dir: &Path, extensions: &[String], files: &mut Vec<PathBuf>) -> R<()> {
    let entries = fs::read_dir(dir).map_err(|error| {
        format!(
            "{CONTEXT}: cannot read library directory {}: {error}",
            dir.display()
        )
    })?;
    let mut names: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "{CONTEXT}: cannot read entry in library directory {}: {error}",
                dir.display()
            )
        })?;
        names.push(entry.path());
    }
    names.sort();
    for path in names {
        let meta = fs::symlink_metadata(&path).map_err(|error| {
            format!(
                "{CONTEXT}: cannot inspect library entry {}: {error}",
                path.display()
            )
        })?;
        if meta.file_type().is_dir() {
            collect_media(&path, extensions, files)?;
            continue;
        }
        if !meta.file_type().is_file() {
            continue;
        }
        let Some(extension) = path.extension().and_then(|extension| extension.to_str()) else {
            continue;
        };
        if extensions.iter().any(|known| {
            known
                .trim_start_matches('.')
                .eq_ignore_ascii_case(extension)
        }) {
            files.push(path);
        }
    }
    Ok(())
}

/// Bring the library index in line with the names that changed.
fn update_catalog(
    catalog_path: &Path,
    ready: &[PlanEntry],
    batch: &mut OrganizerBatch,
) -> R<usize> {
    if !catalog_path
        .try_exists()
        .map_err(|error| format!("Cannot inspect {}: {error}", catalog_path.display()))?
    {
        return Ok(0);
    }
    if !catalog_path.is_file() {
        return Err(format!(
            "cannot update library index {}: path is not a file",
            catalog_path.display()
        ));
    }
    let mut catalog = crate::media_organizer::MediaCatalog::load(catalog_path)?;
    let mut updated = 0;
    for entry in ready {
        let old_path = entry.item.path.display().to_string();
        let found = catalog
            .entries()
            .into_iter()
            .find(|entry| entry.path.as_deref() == Some(old_path.as_str()))
            .cloned();
        let Some(found) = found else {
            continue;
        };
        catalog.remove(&found.key, &old_path);
        let tags = crate::media_organizer::auto_tag(&entry.target_path);
        catalog.add_path(&entry.target_path, tags, found.facts.clone())?;
        updated += 1;
    }
    if updated > 0 {
        batch.snapshot_file(catalog_path)?;
        catalog.save(catalog_path)?;
    }
    Ok(updated)
}

/// Point the queued references at the names that changed.
///
/// A queue job holds the files it is working on. When one of them is
/// renamed, the job has to name the new file, or the job goes on working
/// on a path that is no longer there.
pub(crate) fn update_queued_references(
    renames: &HashMap<String, String>,
    batch: &mut OrganizerBatch,
) -> R<usize> {
    if renames.is_empty() {
        return Ok(0);
    }
    let cache = crate::queue::home().join("cache");
    if !cache
        .try_exists()
        .map_err(|error| format!("Cannot inspect {}: {error}", cache.display()))?
    {
        return Ok(0);
    }
    let entries = fs::read_dir(&cache)
        .map_err(|error| format!("cannot read queue cache {}: {error}", cache.display()))?;
    let mut updated = 0;
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "cannot read entry in queue cache {}: {error}",
                cache.display()
            )
        })?;
        if !entry.path().is_dir() {
            continue;
        }
        let job = entry.path().join("job");
        if !occupied(&job)? {
            continue;
        }
        let text = fs::read_to_string(&job)
            .map_err(|error| format!("cannot read queued job {}: {error}", job.display()))?;
        let mut lines: Vec<String> = text.lines().map(|line| line.to_owned()).collect();
        let mut changed = false;
        // The source, the ready file and the saved file are the three lines
        // that name a path.
        for index in [2usize, 3, 4] {
            let Some(line) = lines.get(index) else {
                continue;
            };
            if let Some(new_path) = renames.get(line) {
                lines[index] = new_path.clone();
                changed = true;
            }
        }
        if changed {
            batch.snapshot_file(&job)?;
            let mut body = lines.join("\n");
            body.push('\n');
            crate::queue::save(&job, &body)
                .map_err(|error| format!("cannot update queued job {}: {error}", job.display()))?;
            updated += 1;
        }
    }
    Ok(updated)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[test]
    fn a_template_renders_the_values_of_the_item() {
        let rendered = render_template(
            "{sequence:03} - {title}",
            &values(&[("sequence", "7"), ("title", "Quiet Town")]),
        )
        .expect("the template renders");
        assert_eq!(rendered, "007 - Quiet Town");
    }

    #[test]
    fn a_template_refuses_a_placeholder_it_does_not_carry() {
        let error = render_template("{mood}", &values(&[("title", "Quiet Town")]))
            .expect_err("the unknown placeholder is refused");
        assert!(error.contains("{mood}"), "{error}");
    }

    #[test]
    fn a_template_refuses_an_unclosed_placeholder() {
        let error = render_template("{title", &values(&[("title", "Quiet Town")]))
            .expect_err("the unclosed placeholder is refused");
        assert!(error.contains("unclosed"), "{error}");
    }

    #[test]
    fn a_width_only_shapes_a_number() {
        let rendered =
            render_template("{season:02}", &values(&[("season", "4")])).expect("renders");
        assert_eq!(rendered, "04");
        let rendered =
            render_template("{title:02}", &values(&[("title", "Aria")])).expect("renders");
        assert_eq!(rendered, "Aria");
    }

    #[test]
    fn a_name_that_cannot_be_written_is_brought_into_shape() {
        assert_eq!(sanitize_name("AC/DC"), "AC DC");
        assert_eq!(sanitize_name("What?  Now"), "What Now");
        assert_eq!(sanitize_name("  Trim  "), "Trim");
    }

    #[test]
    fn an_empty_name_is_refused() {
        assert!(validate_name("").is_err());
        assert!(validate_name(".").is_err());
        assert!(validate_name("..").is_err());
        assert!(validate_name("Aria").is_ok());
    }

    #[test]
    fn a_long_name_is_refused() {
        let name = "a".repeat(MAX_NAME_UNITS + 1);
        assert!(validate_name(&name).is_err());
        // The limit is the platform's own component limit: one unit under
        // it is still carried.
        assert!(validate_name(&"a".repeat(MAX_NAME_UNITS)).is_ok());
    }

    /// A 100-character CJK name plus its .wav extension carries 304 UTF-8
    /// bytes and 104 UTF-16 code units. The Windows file systems count a
    /// name component in UTF-16 code units, so they accept this name; a
    /// byte count alone must not refuse it. This is the name Windows
    /// accepted that the branch once rejected for being longer than 255
    /// bytes.
    #[test]
    fn a_304_byte_cjk_name_is_judged_by_the_platform_component_limit() {
        let name = format!("{}.wav", "曲".repeat(100));
        assert_eq!(name.len(), 304, "the name carries 304 UTF-8 bytes");
        assert_eq!(name.chars().count(), 104);
        assert_eq!(name.encode_utf16().count(), 104);
        #[cfg(windows)]
        {
            // 104 UTF-16 code units are well within the 255 the Windows
            // file systems carry, so the name is accepted.
            assert!(
                validate_name(&name).is_ok(),
                "the Windows file systems carry 255 UTF-16 code units and this name is 104"
            );
            assert!(validate_name(&"曲".repeat(255)).is_ok());
            assert!(validate_name(&"曲".repeat(256)).is_err());
        }
        #[cfg(not(windows))]
        {
            // Unix file systems count the component in bytes: the same
            // name stays over the 255 bytes a byte-counting file system
            // carries, while a name within 255 bytes is carried.
            assert!(validate_name(&name).is_err());
            assert!(validate_name(&"曲".repeat(85)).is_ok());
            assert!(validate_name(&"曲".repeat(86)).is_err());
        }
    }

    /// The full planning pipeline judges a CJK title by the platform's
    /// component limit, not by a byte count alone. A source whose manifest
    /// title is 83 CJK characters renders a target name of 259 bytes
    /// through the sequence template: the Windows file systems carry it in
    /// 93 UTF-16 code units and the plan readies it, while a Unix file
    /// system counting bytes reports it beyond its own limit.
    #[test]
    fn a_cjk_title_is_planned_against_the_platform_component_limit() {
        let dir = library_with_one_item();
        let stem = "曲".repeat(83);
        let source = format!("{stem}.wav");
        fs::write(dir.join(&source), b"RIFF").expect("the CJK item is written");
        let manifest = json!({
            "version": 1,
            "segments": [{ "path": source, "title": stem }],
        });
        fs::write(
            dir.join(MANIFEST_NAME),
            serde_json::to_vec_pretty(&manifest).expect("the manifest is written"),
        )
        .expect("the manifest is written");
        let request = FileNameRequest {
            library_dir: Some(dir.display().to_string()),
            items: Some(vec![source.clone()]),
            name_template: Some("{sequence:03} - {title}".to_owned()),
            sequence_start: Some(1),
            collision_policy: Some("skip".to_owned()),
            ..Default::default()
        };
        let plan = build_plan(&request, &dir).expect("the plan is built");
        let rendered = format!("001 - {stem}");
        assert_eq!(rendered.len(), 255, "the rendered stem carries 255 bytes");
        assert_eq!(rendered.encode_utf16().count(), 89);
        let entry = &plan.entries[0];
        #[cfg(windows)]
        {
            // 89 + 4 extension code units are within the 255 the Windows
            // file systems carry, so the plan readies the name.
            assert_eq!(entry.status, PlanStatus::Ready, "{:?}", entry.reason);
            assert_eq!(entry.target_name, format!("{rendered}.wav"));
        }
        #[cfg(not(windows))]
        {
            // 259 bytes are beyond the 255 a byte-counting file system
            // carries, so the plan reports the name it cannot write.
            assert_eq!(entry.status, PlanStatus::Invalid, "{:?}", entry.reason);
            let reason = entry.reason.as_deref().unwrap_or_default();
            assert!(reason.contains("bytes"), "{reason}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_extension_travels_with_the_item() {
        assert_eq!(with_extension("001 - Aria", "mp3"), "001 - Aria.mp3");
        assert_eq!(with_extension("001 - Aria", ""), "001 - Aria");
    }

    #[test]
    fn a_manifest_entry_names_the_new_file() {
        assert_eq!(
            replace_file_name("Radio/01 - Aria.mp3", "001 - Aria.mp3"),
            "Radio/001 - Aria.mp3"
        );
        assert_eq!(
            replace_file_name("Aria.mp3", "001 - Aria.mp3"),
            "001 - Aria.mp3"
        );
    }

    #[test]
    fn the_status_names_what_the_operation_can_do() {
        let report = status_report();
        assert!(report["actions"]
            .as_array()
            .expect("actions")
            .contains(&json!("preview")));
        assert!(report["placeholders"]
            .as_array()
            .expect("placeholders")
            .contains(&json!("capture_date")));
        assert!(report["collision_policies"]
            .as_array()
            .expect("policies")
            .contains(&json!("abort")));
    }

    #[test]
    fn a_collision_policy_outside_the_vocabulary_is_refused() {
        let request = FileNameRequest {
            collision_policy: Some("clobber".to_owned()),
            ..Default::default()
        };
        assert!(validate_values(&request).is_err());
    }

    #[test]
    fn a_saved_default_outside_the_allowlist_is_refused() {
        let mut values = Map::new();
        values.insert("library_dir".to_owned(), json!("/tmp/library"));
        assert!(validate_defaults(&values).is_err());
    }

    #[test]
    fn a_saved_default_inside_the_allowlist_is_accepted() {
        let mut values = Map::new();
        values.insert("name_template".to_owned(), json!("{title}"));
        values.insert("sequence_start".to_owned(), json!(10));
        values.insert("collision_policy".to_owned(), json!("suffix"));
        values.insert("metadata_read_bytes".to_owned(), json!(u64::MAX));
        assert!(validate_defaults(&values).is_ok());
        for bad in [json!(-1), json!(1.5), json!(null), json!("123")] {
            assert!(validate_default_field("metadata_read_bytes", bad).is_err());
        }
    }

    #[test]
    fn a_template_with_an_unknown_placeholder_is_refused() {
        assert!(validate_template("{title} - {mood}").is_err());
        assert!(validate_template("{title} - {sequence:03}").is_ok());
    }

    /// A library folder with one item in it, named `title`.
    fn library_with_one_item() -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("test-scratch")
            .join("capture-file-names")
            .join(format!(
                "unit-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|since| since.as_nanos())
                    .unwrap_or_default()
            ));
        fs::create_dir_all(&dir).expect("the library folder is created");
        fs::write(dir.join("01 - Quiet Town.wav"), b"RIFF").expect("the item is written");
        dir
    }

    #[test]
    fn failed_metadata_reads_are_distinct_from_empty_files() {
        let dir = library_with_one_item();
        let path = dir.join("missing.wav");
        let error = read_item(&path, &dir, 1, 0).unwrap_err();
        assert!(
            error.contains(CONTEXT) && error.contains("missing.wav"),
            "{error}"
        );
        fs::write(&path, []).unwrap();
        assert_eq!(read_item(&path, &dir, 1, 0).unwrap().size_bytes, 0);
        fs::write(dir.join(MANIFEST_NAME), b"{").unwrap();
        let error = read_item(&path, &dir, 1, 0).unwrap_err();
        assert!(error.contains(MANIFEST_NAME), "{error}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn destination_and_rollback_conflicts_preserve_new_files_and_report_every_error() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("file-names");
        let dir = library_with_one_item();
        let source = dir.join("01 - Quiet Town.wav");
        let destination = dir.join("Field.wav");
        let cue = source.with_extension("cue");
        let target_cue = destination.with_extension("cue");
        let record = dir.join("job");
        fs::write(&cue, b"original cue").unwrap();
        fs::write(&record, b"original job").unwrap();
        let error = OrganizerBatch::run(&dir, "Apply", |batch| {
            batch.move_file(&source, &destination)?;
            batch.snapshot_file(&record)?;
            // A writer outside the organizer has taken the next destination
            // and the original media path, and the record is no longer writable.
            fs::write(&target_cue, b"new cue").unwrap();
            fs::write(&source, b"new recording").unwrap();
            fs::remove_file(&record).unwrap();
            fs::create_dir(&record).unwrap();
            batch.move_file(&cue, &target_cue)
        })
        .unwrap_err();
        for expected in ["Field.cue", "Rollback failed", "job", "01 - Quiet Town.wav"] {
            assert!(error.contains(expected), "{error}");
        }
        assert_eq!(fs::read(&source).unwrap(), b"new recording");
        assert_eq!(fs::read(&destination).unwrap(), b"RIFF");
        assert_eq!(fs::read(&cue).unwrap(), b"original cue");
        assert_eq!(fs::read(&target_cue).unwrap(), b"new cue");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn organizer_lock_excludes_apply_and_undo_before_any_changes() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("file-names-lock");
        let dir = library_with_one_item();
        let request = FileNameRequest {
            library_dir: Some(dir.display().to_string()),
            items: Some(vec!["01 - Quiet Town.wav".into()]),
            name_template: Some("Field".into()),
            ..Default::default()
        };
        OrganizerBatch::run(&dir, "Apply", |_| {
            assert!(apply(&request).unwrap_err().contains("busy"));
            assert!(undo(&request).unwrap_err().contains("busy"));
            assert_eq!(preview(&request)?["ready"], 1);
            assert!(dir.join("01 - Quiet Town.wav").is_file());
            Ok(())
        })
        .unwrap();
        assert_eq!(apply(&request).unwrap()["applied"], 1);
        assert_eq!(undo(&request).unwrap()["undone"], true);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sidecar_claims_participate_in_suffix_skip_and_abort_planning() {
        let dir = library_with_one_item();
        for name in ["01 - Quiet Town.cue", "Other.cue", "Other.mp3"] {
            fs::write(dir.join(name), []).unwrap();
        }
        let mut request = FileNameRequest {
            library_dir: Some(dir.display().to_string()),
            items: Some(vec!["01 - Quiet Town.wav".into(), "Other.mp3".into()]),
            name_template: Some("Field".into()),
            ..Default::default()
        };
        for policy in ["skip", "abort", "suffix"] {
            request.collision_policy = Some(policy.into());
            let plan = build_plan(&request, &dir).unwrap();
            let second = &plan.entries[1];
            if policy == "suffix" {
                assert_eq!(second.target_name, "Field (2).mp3");
                assert_eq!(second.companions[0].1, dir.join("Field (2).cue"));
            } else {
                assert_eq!(second.status, PlanStatus::Collision);
                assert!(second.reason.as_ref().unwrap().contains("Field.cue"));
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_suffix_policy_only_touches_a_name_that_is_taken() {
        let dir = library_with_one_item();
        let request = FileNameRequest {
            library_dir: Some(dir.display().to_string()),
            items: Some(vec!["01 - Quiet Town.wav".to_owned()]),
            name_template: Some("{sequence:03} - {title}".to_owned()),
            sequence_start: Some(1),
            collision_policy: Some("suffix".to_owned()),
            ..Default::default()
        };
        // Nothing holds the name the template renders, so the item keeps it.
        let plan = build_plan(&request, &dir).expect("the plan is built");
        assert_eq!(plan.entries.len(), 1);
        assert_eq!(plan.entries[0].status, PlanStatus::Ready);
        assert_eq!(plan.entries[0].target_name, "001 - Quiet Town.wav");

        // Now the name is taken, so the item takes a free variant of it.
        fs::write(dir.join("001 - Quiet Town.wav"), b"RIFF").expect("the name is taken");
        let plan = build_plan(&request, &dir).expect("the plan is built");
        assert_eq!(plan.entries[0].status, PlanStatus::Ready);
        assert_eq!(plan.entries[0].target_name, "001 - Quiet Town (2).wav");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_skip_policy_refuses_a_name_that_is_taken() {
        let dir = library_with_one_item();
        fs::write(dir.join("001 - Quiet Town.wav"), b"RIFF").expect("the name is taken");
        let request = FileNameRequest {
            library_dir: Some(dir.display().to_string()),
            items: Some(vec!["01 - Quiet Town.wav".to_owned()]),
            name_template: Some("{sequence:03} - {title}".to_owned()),
            sequence_start: Some(1),
            collision_policy: Some("skip".to_owned()),
            ..Default::default()
        };
        let plan = build_plan(&request, &dir).expect("the plan is built");
        assert_eq!(plan.entries[0].status, PlanStatus::Collision);
        assert_eq!(plan.entries[0].target_name, "001 - Quiet Town.wav");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_parent_traversal_selection_is_refused_before_renaming() {
        let root = library_with_one_item();
        let library = root.join("library");
        let nested = library.join("sub");
        fs::create_dir_all(&nested).expect("the nested library folder is created");
        fs::write(library.join("01 - Quiet Town.wav"), b"RIFF-inside")
            .expect("the inside item is written");
        let outside = root.join("outside-traversal.wav");
        fs::write(&outside, b"RIFF-outside").expect("the outside file is written");

        let absolute_with_parent = nested
            .join("..")
            .join("..")
            .join("outside-traversal.wav")
            .display()
            .to_string();

        for bad_item in [
            "../outside-traversal.wav".to_owned(),
            "..\\outside-traversal.wav".to_owned(),
            "sub/../../outside-traversal.wav".to_owned(),
            "sub/../01 - Quiet Town.wav".to_owned(),
            absolute_with_parent,
        ] {
            let request = FileNameRequest {
                library_dir: Some(library.display().to_string()),
                items: Some(vec![bad_item.clone()]),
                name_template: Some("{sequence:03} - {title}".to_owned()),
                sequence_start: Some(1),
                collision_policy: Some("skip".to_owned()),
                ..Default::default()
            };
            let error = apply(&request).expect_err(&format!(
                "traversal path {bad_item:?} must be refused before renaming"
            ));
            assert!(
                error.contains("..") || error.contains("outside the library folder"),
                "unexpected refusal for {bad_item:?}: {error}"
            );
        }

        // Neither the outside file nor any renamed counterpart was touched.
        assert_eq!(
            fs::read(&outside).expect("the outside file remains intact"),
            b"RIFF-outside"
        );
        assert!(!root.join("001 - outside-traversal.wav").exists());
        assert!(library.join("01 - Quiet Town.wav").is_file());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn numeric_template_width_above_six_is_accepted() {
        assert!(validate_template("{sequence:07} - {title}").is_ok());
        assert!(validate_template("{sequence:012} - {title}").is_ok());
        assert!(validate_template("{sequence:00}").is_err());
        assert!(validate_template("{sequence:0256}").is_err());

        let rendered = render_template(
            "{sequence:07} - {title}",
            &values(&[("sequence", "7"), ("title", "Quiet Town")]),
        )
        .expect("width 7 renders cleanly");
        assert_eq!(rendered, "0000007 - Quiet Town");

        let rendered_12 = render_template("{sequence:012}", &values(&[("sequence", "42")]))
            .expect("width 12 renders cleanly");
        assert_eq!(rendered_12, "000000000042");
    }

    #[test]
    fn suffix_policy_probes_past_9999_when_lower_variants_are_claimed() {
        let dir = library_with_one_item();
        let mut claimed = HashSet::new();
        for counter in 2u64..=10_005 {
            claimed.insert(dir.join(format!("001 - Quiet Town ({counter}).wav")));
        }
        claimed.insert(dir.join("001 - Quiet Town.wav"));
        let destination = available_stem(&dir, "001 - Quiet Town", &["wav"], &claimed, true)
            .expect("a free suffix past 9999 is found");
        assert_eq!(
            destination,
            Destination::Available("001 - Quiet Town (10006)".into())
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn collect_media_reports_read_dir_errors_instead_of_partial_success() {
        let dir = library_with_one_item();
        let extensions = vec!["wav".to_owned()];
        let mut files = Vec::new();

        let missing = dir.join("does-not-exist");
        let missing_err = collect_media(&missing, &extensions, &mut files)
            .expect_err("a missing directory must return an error");
        assert!(
            missing_err.contains("cannot read library directory"),
            "{missing_err}"
        );

        let regular_file = dir.join("01 - Quiet Town.wav");
        let file_err = collect_media(&regular_file, &extensions, &mut files)
            .expect_err("a non-directory path must return an error");
        assert!(
            file_err.contains("cannot read library directory"),
            "{file_err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn organizer_lock_and_journal_share_one_canonical_store_across_path_aliases() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("file-names-canonical-store");
        let dir = library_with_one_item();
        let nested = dir.join("sub");
        fs::create_dir_all(&nested).expect("sub directory created");
        let dotdot_alias = nested.join("..");
        let canonical = fs::canonicalize(&dir).expect("library canonicalizes");

        assert_eq!(
            crate::library::organizer_journal_file(&dir),
            crate::library::organizer_journal_file(&canonical),
            "journal path must match canonical path"
        );
        assert_eq!(
            crate::library::organizer_journal_file(&dotdot_alias),
            crate::library::organizer_journal_file(&canonical),
            "journal path for relative parent alias must match canonical path"
        );

        #[cfg(unix)]
        let symlink_alias = {
            let link = dir.parent().unwrap().join(format!(
                "link-{}",
                dir.file_name().unwrap().to_string_lossy()
            ));
            let _ = fs::remove_file(&link);
            std::os::unix::fs::symlink(&dir, &link).expect("symlink created");
            assert_eq!(
                crate::library::organizer_journal_file(&link),
                crate::library::organizer_journal_file(&canonical),
                "journal path for symlink alias must match canonical path"
            );
            link
        };

        #[cfg(unix)]
        let apply_dir = symlink_alias.clone();
        #[cfg(not(unix))]
        let apply_dir = dir.join(".");

        let apply_request = FileNameRequest {
            library_dir: Some(apply_dir.display().to_string()),
            items: Some(vec!["01 - Quiet Town.wav".into()]),
            name_template: Some("Field".into()),
            ..Default::default()
        };
        let applied = apply(&apply_request).expect("apply through alias succeeds");
        assert_eq!(applied["applied"], 1);
        assert_eq!(
            applied["journal_path"],
            crate::library::organizer_journal_file(&canonical)
                .display()
                .to_string()
        );

        let stores: Vec<PathBuf> = fs::read_dir(data.path.join("libraries"))
            .expect("libraries dir exists")
            .map(|entry| entry.expect("entry").path())
            .collect();
        assert_eq!(
            stores.len(),
            1,
            "lock and journal must share exactly one store directory: {stores:?}"
        );
        assert!(stores[0].join("organizer-renames.lock").is_file());
        assert!(stores[0].join("organizer-renames.json").is_file());

        let undo_request = FileNameRequest {
            library_dir: Some(canonical.display().to_string()),
            ..Default::default()
        };
        let undone = undo(&undo_request).expect("undo through canonical path finds alias batch");
        assert_eq!(undone["undone"], true);
        assert!(dir.join("01 - Quiet Town.wav").is_file());

        #[cfg(unix)]
        let _ = fs::remove_file(&symlink_alias);
        let _ = fs::remove_dir_all(&dir);
    }
}
