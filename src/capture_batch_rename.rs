//! Batch rename of captured library items.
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
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::audials_autotag::manifest::{CaptureManifest, MANIFEST_NAME};
use crate::audio_track_splitter::stream::R;

/// The name this operation refuses under.
const CONTEXT: &str = "capture_batch_rename";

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
pub const SAVED_DEFAULT_FIELDS: &[&str] = &["name_template", "sequence_start", "collision_policy"];

/// The longest file name the library writes, in bytes. It is the limit the
/// filesystems the library is read on carry.
const MAX_NAME_BYTES: usize = 255;

/// The request the operation runs.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchRenameRequest {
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
    /// What happens to an item whose name is already taken.
    #[serde(default)]
    pub collision_policy: Option<String>,
    /// The library index the batch updates.
    #[serde(default)]
    pub catalog_path: Option<String>,
}

/// Run one capture batch rename.
///
/// The merged operation input - the built-in defaults, the persisted
/// operation settings and the explicit request fields - arrives already
/// combined; this entry point validates it, runs the requested action and
/// reports what happened. Invalid input is refused with the reason and
/// writes nothing.
pub fn operation(input: &Value) -> R<Value> {
    let request: BatchRenameRequest = serde_json::from_value(input.clone())
        .map_err(|error| format!("{CONTEXT}: {error}"))?;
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
    let request: BatchRenameRequest = serde_json::from_value(Value::Object(values.clone()))
        .map_err(|error| format!("{CONTEXT}: {error}"))?;
    validate_values(&request)
}

/// Validate one dotted `capture_batch_rename.<field>` setting value using
/// the exact same [`validate_defaults`] rules enforced on whole-JSON saved
/// defaults.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut single = Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// Check every value the request carries, so a bad value is refused before
/// any file is written.
pub fn validate_values(request: &BatchRenameRequest) -> R<()> {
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

/// Check that the template only asks for placeholders this operation
/// carries, before it is saved or used.
pub fn validate_template(template: &str) -> R<()> {
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or_else(|| {
            format!("{CONTEXT}: the name template has an unclosed placeholder at byte {open}")
        })?;
        let spec = &after[..close];
        let name = spec.split(':').next().unwrap_or("").trim();
        if !PLACEHOLDERS.contains(&name) {
            return Err(format!(
                "{CONTEXT}: the name template placeholder {{{spec}}} is not a placeholder this operation carries; expected {}",
                PLACEHOLDERS.join(", ")
            ));
        }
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
fn list_items(request: &BatchRenameRequest) -> R<Value> {
    let library_dir = library_dir(request)?;
    let extensions = crate::library::configured_extensions();
    let mut files = Vec::new();
    collect_media(&library_dir, &extensions, &mut files)?;
    files.sort();
    let mut items = Vec::with_capacity(files.len());
    for (index, path) in files.iter().enumerate() {
        let item = read_item(path, &library_dir, Some(index as u64 + 1))?;
        let manifest = manifest_naming(path, &library_dir);
        items.push(json!({
            "path": item.relative,
            "file_name": item.file_name,
            "size_bytes": item.size_bytes,
            "sequence": index as u64 + 1,
            "captured": manifest.is_some(),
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
fn preview(request: &BatchRenameRequest) -> R<Value> {
    let library_dir = library_dir(request)?;
    let plan = build_plan(request, &library_dir)?;
    Ok(plan_report(&plan, &library_dir, request, false))
}

/// Apply the batch.
///
/// Every item the plan holds ready is renamed, the sidecars that travel
/// with it travel with it, the capture manifest that names it names it
/// again under the new name, the library index follows and the queued
/// references follow. A failure halfway rolls the whole batch back, so the
/// library is never left half renamed.
fn apply(request: &BatchRenameRequest) -> R<Value> {
    let library_dir = library_dir(request)?;
    let policy = request
        .collision_policy
        .as_deref()
        .unwrap_or("skip")
        .to_owned();
    let plan = build_plan(request, &library_dir)?;
    if policy == "abort" && !plan.collisions().is_empty() {
        let first = plan.collisions()[0];
        return Err(format!(
            "{CONTEXT}: {} already exists, and the collision policy is abort; nothing was renamed",
            first.target_path.display()
        ));
    }
    let ready: Vec<PlanEntry> = plan.ready().cloned().collect();
    if ready.is_empty() {
        let mut report = plan_report(&plan, &library_dir, request, true);
        report["applied"] = json!(0);
        report["undo_available"] = json!(false);
        return Ok(report);
    }

    let mut journal_entries: Vec<Value> = Vec::with_capacity(ready.len());
    let mut applied: Vec<(PathBuf, PathBuf)> = Vec::new();
    for entry in &ready {
        // The media moves first, then the sidecars that travel with it, then
        // the manifest that names it.
        if let Err(error) = fs::rename(&entry.item.path, &entry.target_path) {
            rollback(&applied);
            return Err(format!("{CONTEXT}: {error}"));
        }
        applied.push((entry.item.path.clone(), entry.target_path.clone()));
        for (from, to) in &entry.companions {
            if let Err(error) = fs::rename(from, to) {
                rollback(&applied);
                return Err(format!("{CONTEXT}: {error}"));
            }
            applied.push((from.clone(), to.clone()));
        }
        for (manifest_path, from_path, to_path) in &entry.manifest_edits {
            if let Err(error) = rewrite_manifest(manifest_path, from_path, to_path) {
                rollback(&applied);
                return Err(format!("{CONTEXT}: {error}"));
            }
        }
        journal_entries.push(json!({
            "from": entry.item.file_name,
            "to": entry.target_name,
            "from_path": entry.item.path.display().to_string(),
            "to_path": entry.target_path.display().to_string(),
            "size_bytes": entry.item.size_bytes,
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

    let catalog_path = catalog_path(request);
    let catalog = update_catalog(&catalog_path, &ready);
    let queued = update_queued_references(&ready);
    if let Err(error) = crate::library::organizer_append_journal_batch(&library_dir, &journal_entries) {
        rollback(&applied);
        return Err(format!("{CONTEXT}: {error}"));
    }
    let mut report = plan_report(&plan, &library_dir, request, true);
    report["applied"] = json!(ready.len());
    report["catalog_path"] = json!(catalog_path.display().to_string());
    report["catalog_entries_updated"] = json!(catalog);
    report["queued_references_updated"] = json!(queued);
    report["undo_available"] = json!(true);
    report["journal_path"] = json!(crate::library::organizer_journal_file(&library_dir)
        .display()
        .to_string());
    Ok(report)
}

/// Undo the batch that was applied last to the library folder.
///
/// The undo journal of the library holds every applied batch, so one undo
/// serves the library whatever wrote the batch.
fn undo(request: &BatchRenameRequest) -> R<Value> {
    let library_dir = library_dir(request)?;
    let catalog_path = catalog_path(request);
    let mut report = crate::library::organizer_undo_dir(
        &library_dir,
        Some(catalog_path.as_path()),
    )?;
    report["operation"] = json!(CONTEXT);
    Ok(report)
}

/// Build the plan for the selected items.
fn build_plan(request: &BatchRenameRequest, library_dir: &Path) -> R<Plan> {
    let selection = request.items.clone().unwrap_or_default();
    if selection.is_empty() {
        return Err(format!(
            "{CONTEXT}: no library items were selected; name the items the batch covers"
        ));
    }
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
        let path = resolve_selection(trimmed, library_dir)?;
        if !seen.insert(path.clone()) {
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
    // The names the batch has already claimed, so two items cannot be
    // renamed to the same name.
    let mut claimed: HashSet<PathBuf> = HashSet::new();
    for (index, path) in paths.iter().enumerate() {
        let sequence = sequence_start.saturating_add(index as u64);
        let item = read_item(path, library_dir, Some(sequence))?;
        let extension = item.extension.clone();
        let stem = item.stem.clone();
        let rendered = render_template(&template, &item.values)?;
        let sanitized = sanitize_name(&rendered);
        let mut target_stem = sanitized.clone();
        let mut target_name = with_extension(&target_stem, &extension);
        let mut target_path = path.with_file_name(&target_name);
        let mut status = PlanStatus::Ready;
        let mut reason: Option<String> = None;

        if let Err(problem) = validate_name(&sanitized) {
            status = PlanStatus::Invalid;
            reason = Some(problem);
        } else if sanitized == stem {
            status = PlanStatus::Unchanged;
            reason = Some("the template gives the item the name it already has".to_owned());
        } else {
            // A name that is taken on disk, or that another item of this
            // batch has already claimed, is a collision.
            let mut taken = target_path.exists() || claimed.contains(&target_path);
            if taken && policy == "suffix" {
                // The suffix policy takes a free variant of the rendered
                // name instead of refusing the item.
                let mut counter = 2u32;
                while counter <= 9999 {
                    let candidate = format!("{sanitized} ({counter})");
                    let candidate_name = with_extension(&candidate, &extension);
                    let candidate_path = path.with_file_name(&candidate_name);
                    if !candidate_path.exists() && !claimed.contains(&candidate_path) {
                        target_stem = candidate;
                        target_name = candidate_name;
                        target_path = candidate_path;
                        taken = false;
                        break;
                    }
                    counter += 1;
                }
            }
            if taken {
                status = PlanStatus::Collision;
                reason = Some(format!(
                    "{} already exists",
                    target_path.display()
                ));
            }
        }

        let mut companions = Vec::new();
        let mut manifest_edits = Vec::new();
        if status == PlanStatus::Ready {
            let companions_for_item = companions_of(path, library_dir, &extensions, &paths)?;
            for companion in companions_for_item {
                let companion_name = with_extension(&target_stem, &companion.1);
                let companion_target = path.with_file_name(&companion_name);
                if companion_target.exists() {
                    status = PlanStatus::Collision;
                    reason = Some(format!(
                        "{} already exists",
                        companion_target.display()
                    ));
                    break;
                }
                companions.push((companion.0.clone(), companion_target));
            }
        }
        if status == PlanStatus::Ready {
            manifest_edits = manifest_edits_for(path, library_dir, &target_name)?;
        }
        if status == PlanStatus::Ready {
            claimed.insert(target_path.clone());
        }
        plan.entries.push(PlanEntry {
            item,
            target_name,
            target_path,
            status,
            reason,
            companions,
            manifest_edits,
        });
    }
    Ok(plan)
}

/// Report the plan.
fn plan_report(plan: &Plan, library_dir: &Path, request: &BatchRenameRequest, applied: bool) -> Value {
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
fn library_dir(request: &BatchRenameRequest) -> R<PathBuf> {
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
fn catalog_path(request: &BatchRenameRequest) -> PathBuf {
    request
        .catalog_path
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(crate::library::configured_catalog_path)
}

/// Resolve one selected item to the file it names.
///
/// A name inside the library folder is taken to be relative to it. An
/// absolute name has to sit inside the library folder: the batch renames
/// the items of one library and does not reach outside it.
fn resolve_selection(name: &str, library_dir: &Path) -> R<PathBuf> {
    let candidate = PathBuf::from(name);
    let path = if candidate.is_absolute() {
        candidate
    } else {
        library_dir.join(candidate)
    };
    if !path.is_file() {
        return Err(format!(
            "{CONTEXT}: the selected item is not a file: {}",
            path.display()
        ));
    }
    if !path.starts_with(library_dir) {
        return Err(format!(
            "{CONTEXT}: the selected item {} is outside the library folder {}",
            path.display(),
            library_dir.display()
        ));
    }
    Ok(path)
}

/// Read one library item and the values its name template can draw on.
fn read_item(path: &Path, library_dir: &Path, sequence: Option<u64>) -> R<Item> {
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
    let size_bytes = fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
    let relative = path
        .strip_prefix(library_dir)
        .map(|path| path.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| file_name.clone());

    let tags = crate::media_organizer::auto_tag(path);
    let embedded = embedded_tags(path);
    let manifest = manifest_naming(path, library_dir);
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
        .or_else(|| embedded.as_ref().and_then(|tags| tags.track_number.map(u32::from)))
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
    values.insert("capture_date".to_owned(), capture_date(path));
    values.insert(
        "sequence".to_owned(),
        sequence.map(|value| value.to_string()).unwrap_or_default(),
    );
    values.insert("original_stem".to_owned(), stem.clone());

    Ok(Item {
        path: path.to_path_buf(),
        relative,
        file_name,
        stem,
        extension,
        size_bytes,
        values,
    })
}

/// The number a placeholder carries, as text.
fn number_text(value: Option<u32>) -> String {
    value.map(|value| value.to_string()).unwrap_or_default()
}

/// The day the file was written, which is the day the capture recorded it.
fn capture_date(path: &Path) -> String {
    let Ok(modified) = fs::metadata(path).and_then(|meta| meta.modified()) else {
        return String::new();
    };
    let Ok(since) = modified.duration_since(std::time::UNIX_EPOCH) else {
        return String::new();
    };
    let days = (since.as_secs() / 86_400) as i64;
    let (year, month, day) = crate::radio_podcast::recorder_manager::civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}")
}

/// The tags the file itself carries.
fn embedded_tags(path: &Path) -> Option<crate::audio_track_splitter::tags::TrackTags> {
    use std::io::Read;
    let mut file = fs::File::open(path).ok()?;
    let mut head = vec![0u8; 512 * 1024];
    let read = file.read(&mut head).ok()?;
    head.truncate(read);
    let format = crate::audio_track_splitter::stream::detect_format(&head)?;
    Some(crate::audio_track_splitter::tags::read_input_tags(
        format, &head,
    ))
}

/// The capture manifest that names the file, and the manifest itself.
fn manifest_naming(path: &Path, library_dir: &Path) -> Option<(PathBuf, CaptureManifest)> {
    let file_name = path.file_name().and_then(|name| name.to_str())?;
    let mut candidates = Vec::new();
    if let Some(parent) = path.parent() {
        candidates.push(parent.join(MANIFEST_NAME));
    }
    candidates.push(library_dir.join(MANIFEST_NAME));
    for candidate in candidates {
        if !candidate.is_file() {
            continue;
        }
        let Ok(manifest) = CaptureManifest::read(&candidate) else {
            continue;
        };
        if manifest.segment_for_file(file_name).is_some() {
            return Some((candidate, manifest));
        }
    }
    None
}

/// The capture manifest entries that name the file, and the paths they
/// would carry under the new name.
fn manifest_edits_for(
    path: &Path,
    library_dir: &Path,
    target_name: &str,
) -> R<Vec<(PathBuf, String, String)>> {
    let Some((manifest_path, manifest)) = manifest_naming(path, library_dir) else {
        return Ok(Vec::new());
    };
    let Some(segment) = manifest.segment_for_file(
        path.file_name().and_then(|name| name.to_str()).unwrap_or(""),
    ) else {
        return Ok(Vec::new());
    };
    let Some(current) = segment.path.clone() else {
        return Ok(Vec::new());
    };
    let updated = replace_file_name(&current, target_name);
    if updated == current {
        return Ok(Vec::new());
    }
    Ok(vec![(manifest_path, current, updated)])
}

/// The path a manifest entry would carry when the file it names is renamed.
fn replace_file_name(path: &str, file_name: &str) -> String {
    let separator = path
        .rfind(['/', '\\'])
        .map(|index| index + 1)
        .unwrap_or(0);
    let mut updated = path[..separator].to_owned();
    updated.push_str(file_name);
    updated
}

/// Rewrite one capture manifest entry to name the new path.
fn rewrite_manifest(manifest_path: &Path, from_path: &str, to_path: &str) -> R<()> {
    let mut manifest = CaptureManifest::read(manifest_path)?;
    for segment in manifest.segments.iter_mut() {
        if segment.path.as_deref() == Some(from_path) {
            segment.path = Some(to_path.to_owned());
        }
    }
    CaptureManifest::write(manifest_path, &manifest)
}

/// The sidecars that travel with the item: the files beside it that carry
/// its name and are not media of their own.
fn companions_of(
    path: &Path,
    _library_dir: &Path,
    extensions: &[String],
    selection: &[PathBuf],
) -> R<Vec<(PathBuf, String)>> {
    let Some(parent) = path.parent() else {
        return Ok(Vec::new());
    };
    let stem = path.file_stem().and_then(|stem| stem.to_str()).unwrap_or("");
    let extension = path.extension().and_then(|extension| extension.to_str());
    let Ok(entries) = fs::read_dir(parent) else {
        return Ok(Vec::new());
    };
    let mut companions = Vec::new();
    for entry in entries.flatten() {
        let candidate = entry.path();
        if candidate == path || !candidate.is_file() {
            continue;
        }
        if selection.contains(&candidate) {
            continue;
        }
        let candidate_stem = candidate.file_stem().and_then(|stem| stem.to_str()).unwrap_or("");
        if candidate_stem != stem {
            continue;
        }
        let Some(candidate_extension) = candidate.extension().and_then(|extension| extension.to_str())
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

/// Render one placeholder of the name template.
fn render_placeholder(spec: &str, values: &BTreeMap<String, String>) -> R<String> {
    let (name, width) = match spec.split_once(':') {
        Some((name, width)) => (name, Some(width)),
        None => (spec, None),
    };
    let Some(value) = values.get(name.trim()) else {
        return Err(format!(
            "{CONTEXT}: the name template placeholder {{{spec}}} is not a placeholder this operation carries; expected {}",
            PLACEHOLDERS.join(", ")
        ));
    };
    let Some(width) = width else {
        return Ok(value.clone());
    };
    let (zero_padded, digits) = match width.strip_prefix('0') {
        Some(rest) => (true, rest),
        None => (false, width),
    };
    let digits: usize = digits.parse().map_err(|_| {
        format!(
            "{CONTEXT}: the name template placeholder {{{spec}}} needs a numeric width"
        )
    })?;
    if !(1..=6).contains(&digits) {
        return Err(format!(
            "{CONTEXT}: the name template placeholder {{{spec}}} needs a width between 1 and 6"
        ));
    }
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
        if character.is_control() || matches!(character, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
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
    if name.len() > MAX_NAME_BYTES {
        return Err(format!(
            "the name is {} bytes long, and a file name cannot be longer than {MAX_NAME_BYTES} bytes",
            name.len()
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
fn collect_media(dir: &Path, extensions: &[String], files: &mut Vec<PathBuf>) -> R<()> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Ok(());
    };
    let mut names: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    names.sort();
    for path in names {
        if path.is_dir() {
            collect_media(&path, extensions, files)?;
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let Some(extension) = path.extension().and_then(|extension| extension.to_str()) else {
            continue;
        };
        if extensions
            .iter()
            .any(|known| known.trim_start_matches('.').eq_ignore_ascii_case(extension))
        {
            files.push(path);
        }
    }
    Ok(())
}

/// Put the renamed items back where they were, after a failure.
fn rollback(applied: &[(PathBuf, PathBuf)]) {
    for (from, to) in applied.iter().rev() {
        let _ = fs::rename(to, from);
    }
}

/// Bring the library index in line with the names that changed.
fn update_catalog(catalog_path: &Path, ready: &[PlanEntry]) -> usize {
    if !catalog_path.is_file() {
        return 0;
    }
    let Ok(mut catalog) = crate::media_organizer::MediaCatalog::load(catalog_path) else {
        return 0;
    };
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
        if catalog
            .add_path(&entry.target_path, tags, found.facts.clone())
            .is_ok()
        {
            updated += 1;
        }
    }
    if updated > 0 && catalog.save(catalog_path).is_err() {
        return 0;
    }
    updated
}

/// Point the queued references at the names that changed.
///
/// A queue job holds the files it is working on. When one of them is
/// renamed, the job has to name the new file, or the job goes on working
/// on a path that is no longer there.
fn update_queued_references(ready: &[PlanEntry]) -> usize {
    let mut renames: HashMap<String, String> = HashMap::new();
    for entry in ready {
        renames.insert(
            entry.item.path.display().to_string(),
            entry.target_path.display().to_string(),
        );
    }
    if renames.is_empty() {
        return 0;
    }
    let cache = crate::queue::home().join("cache");
    let Ok(entries) = fs::read_dir(&cache) else {
        return 0;
    };
    let mut updated = 0;
    for entry in entries.flatten() {
        let job = entry.path().join("job");
        let Ok(text) = fs::read_to_string(&job) else {
            continue;
        };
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
            let mut body = lines.join("\n");
            body.push('\n');
            if fs::write(&job, body).is_ok() {
                updated += 1;
            }
        }
    }
    updated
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
        let rendered = render_template("{season:02}", &values(&[("season", "4")])).expect("renders");
        assert_eq!(rendered, "04");
        let rendered = render_template("{title:02}", &values(&[("title", "Aria")])).expect("renders");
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
        let name = "a".repeat(MAX_NAME_BYTES + 1);
        assert!(validate_name(&name).is_err());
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
        assert_eq!(replace_file_name("Aria.mp3", "001 - Aria.mp3"), "001 - Aria.mp3");
    }

    #[test]
    fn the_status_names_what_the_operation_can_do() {
        let report = status_report();
        assert!(report["actions"].as_array().expect("actions").contains(&json!("preview")));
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
        let request = BatchRenameRequest {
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
        assert!(validate_defaults(&values).is_ok());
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
            .join("capture-batch-rename")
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
    fn the_suffix_policy_only_touches_a_name_that_is_taken() {
        let dir = library_with_one_item();
        let request = BatchRenameRequest {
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
        let request = BatchRenameRequest {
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
}
