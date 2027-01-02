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
    let invalid = plan.invalid();
    if !invalid.is_empty() {
        let first = invalid[0];
        let reason = first
            .reason
            .as_deref()
            .unwrap_or("invalid destination file name");
        let detail = if invalid.len() == 1 {
            format!(
                "Cannot rename {} to {}: {reason}",
                first.item.file_name, first.target_name
            )
        } else {
            format!(
                "{} items have invalid destination names (first: {} -> {}: {reason})",
                invalid.len(),
                first.item.file_name,
                first.target_name
            )
        };
        return Err(format!("{detail}. Nothing was renamed."));
    }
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
    // and carries a valid destination name before mutating disk.
    for entry in &ready {
        validate_name(&entry.target_name)?;
        ensure_within_library(&entry.item.path, library_dir, &canonical_library)?;
        ensure_target_within_library(&entry.target_path, library_dir, &canonical_library)?;
        for (from, to) in &entry.companions {
            let companion_name = to
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            validate_name(companion_name)?;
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
    build_plan_with_case_detector(request, library_dir, directory_is_case_insensitive)
}

/// Per-directory case-sensitivity state cached across items in one plan.
struct ParentCaseInfo {
    case_insensitive: bool,
    existing_folded: HashMap<String, PathBuf>,
}

/// Fold a file name for case-insensitive directory comparison using simple
/// one-to-one Unicode uppercase mapping, matching Windows NTFS `$UpCase` and
/// ordinal filename matching across ASCII and Unicode scripts.
fn case_fold_name(name: &str) -> String {
    name.chars()
        .map(|character| {
            let mut upper = character.to_uppercase();
            match (upper.next(), upper.next()) {
                (Some(mapped), None) => mapped,
                _ => character,
            }
        })
        .collect()
}

/// Whether two file name parts match under the directory's case rules.
fn names_match(left: &str, right: &str, case_insensitive: bool) -> bool {
    if case_insensitive {
        case_fold_name(left) == case_fold_name(right)
    } else {
        left == right
    }
}

/// Key under which a planned destination name is reserved inside one canonical
/// parent directory.
fn claim_key(parent: &Path, file_name: &str, case_insensitive: bool) -> (PathBuf, String) {
    let key = if case_insensitive {
        case_fold_name(file_name)
    } else {
        file_name.to_owned()
    };
    (parent.to_path_buf(), key)
}

/// Build a distinct case-only variant of `name` for read-only case-sensitivity
/// probing. Prefers ASCII letters, falling back to reversible 1-to-1 Unicode
/// case pairs, and returns `None` when `name` has no cased characters.
fn flip_case_variant(name: &str) -> Option<String> {
    if name.bytes().any(|byte| byte.is_ascii_alphabetic()) {
        let flipped: String = name
            .chars()
            .map(|character| {
                if character.is_ascii_lowercase() {
                    character.to_ascii_uppercase()
                } else if character.is_ascii_uppercase() {
                    character.to_ascii_lowercase()
                } else {
                    character
                }
            })
            .collect();
        return (flipped != name).then_some(flipped);
    }
    let mut changed = false;
    let mut out = String::with_capacity(name.len());
    for character in name.chars() {
        let fold = case_fold_name(&character.to_string());
        let mut upper = character.to_uppercase();
        let alt_upper = match (upper.next(), upper.next()) {
            (Some(mapped), None)
                if mapped != character && case_fold_name(&mapped.to_string()) == fold =>
            {
                Some(mapped)
            }
            _ => None,
        };
        let mut lower = character.to_lowercase();
        let alt_lower = match (lower.next(), lower.next()) {
            (Some(mapped), None)
                if mapped != character && case_fold_name(&mapped.to_string()) == fold =>
            {
                Some(mapped)
            }
            _ => None,
        };
        if let Some(alt) = alt_upper.or(alt_lower) {
            out.push(alt);
            changed = true;
        } else {
            out.push(character);
        }
    }
    changed.then_some(out)
}

/// Return true only when `dir` holds both `first` and `second` as distinct
/// literal directory entries (proving the directory distinguishes case).
fn directory_has_both_literal_entries(dir: &Path, first: &str, second: &str) -> R<bool> {
    let entries = fs::read_dir(dir).map_err(|error| {
        format!(
            "{CONTEXT}: cannot read library directory {}: {error}",
            dir.display()
        )
    })?;
    let mut has_first = false;
    let mut has_second = false;
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "{CONTEXT}: cannot read entry in library directory {}: {error}",
                dir.display()
            )
        })?;
        if let Some(name) = entry.file_name().to_str() {
            if name == first {
                has_first = true;
            }
            if name == second {
                has_second = true;
            }
            if has_first && has_second {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Scan existing directory entries for any cased entry we can probe without
/// modifying `dir`.
fn probe_directory_entries_case_insensitivity(dir: &Path) -> R<Option<bool>> {
    let entries = fs::read_dir(dir).map_err(|error| {
        format!(
            "{CONTEXT}: cannot read library directory {}: {error}",
            dir.display()
        )
    })?;
    let mut names: HashSet<String> = HashSet::new();
    let mut folded: HashSet<String> = HashSet::new();
    let mut ascii_candidate: Option<String> = None;
    let mut unicode_candidate: Option<String> = None;
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "{CONTEXT}: cannot read entry in library directory {}: {error}",
                dir.display()
            )
        })?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        // Two distinct entries with the same case-folded name prove case sensitivity.
        if !folded.insert(case_fold_name(&name)) {
            return Ok(Some(false));
        }
        if ascii_candidate.is_none() && name.bytes().any(|byte| byte.is_ascii_alphabetic()) {
            ascii_candidate = Some(name.clone());
        } else if unicode_candidate.is_none() && flip_case_variant(&name).is_some() {
            unicode_candidate = Some(name.clone());
        }
        names.insert(name);
    }
    let Some(existing) = ascii_candidate.or(unicode_candidate) else {
        return Ok(None);
    };
    let Some(flipped) = flip_case_variant(&existing) else {
        return Ok(None);
    };
    if names.contains(&flipped) {
        return Ok(Some(false));
    }
    match fs::symlink_metadata(dir.join(&flipped)) {
        Ok(_) => Ok(Some(true)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Some(false)),
        Err(error) => Err(format!(
            "{CONTEXT}: cannot inspect {}: {error}",
            dir.join(&flipped).display()
        )),
    }
}

/// Determine whether `dir` matches file names case-insensitively without
/// creating or modifying any files in `dir`.
fn directory_is_case_insensitive(dir: &Path, sample_name: Option<&str>) -> R<bool> {
    if let Ok(Some(case_sensitive)) = disc_os_ffi::fs::directory_is_case_sensitive(dir) {
        return Ok(!case_sensitive);
    }
    if let Some(existing) = sample_name {
        if let Some(flipped) = flip_case_variant(existing) {
            match fs::symlink_metadata(dir.join(&flipped)) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
                Ok(_) => {
                    return Ok(!directory_has_both_literal_entries(dir, existing, &flipped)?);
                }
                Err(error) => {
                    return Err(format!(
                        "{CONTEXT}: cannot inspect {}: {error}",
                        dir.join(&flipped).display()
                    ));
                }
            }
        }
    }
    if let Some(case_insensitive) = probe_directory_entries_case_insensitivity(dir)? {
        return Ok(case_insensitive);
    }
    Ok(cfg!(windows))
}

/// Collect the case-folded map of existing entries inside a case-insensitive
/// directory so planning catches case-only collisions against on-disk names.
fn existing_folded_entries(dir: &Path) -> R<HashMap<String, PathBuf>> {
    let entries = fs::read_dir(dir).map_err(|error| {
        format!(
            "{CONTEXT}: cannot read library directory {}: {error}",
            dir.display()
        )
    })?;
    let mut folded = HashMap::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "{CONTEXT}: cannot read entry in library directory {}: {error}",
                dir.display()
            )
        })?;
        if let Some(name) = entry.file_name().to_str() {
            folded
                .entry(case_fold_name(name))
                .or_insert_with(|| dir.join(name));
        }
    }
    Ok(folded)
}

fn parent_case_info<'a, F>(
    cache: &'a mut HashMap<PathBuf, ParentCaseInfo>,
    parent: &Path,
    sample_name: Option<&str>,
    detect_case_insensitive: &F,
) -> R<&'a ParentCaseInfo>
where
    F: Fn(&Path, Option<&str>) -> R<bool>,
{
    if !cache.contains_key(parent) {
        let case_insensitive = detect_case_insensitive(parent, sample_name)?;
        let existing_folded = if case_insensitive {
            existing_folded_entries(parent)?
        } else {
            HashMap::new()
        };
        cache.insert(
            parent.to_path_buf(),
            ParentCaseInfo {
                case_insensitive,
                existing_folded,
            },
        );
    }
    Ok(&cache[parent])
}

fn build_plan_with_case_detector<F>(
    request: &FileNameRequest,
    library_dir: &Path,
    detect_case_insensitive: F,
) -> R<Plan>
where
    F: Fn(&Path, Option<&str>) -> R<bool>,
{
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
    let mut claimed: HashMap<(PathBuf, String), PathBuf> = HashMap::new();
    let mut parent_cache: HashMap<PathBuf, ParentCaseInfo> = HashMap::new();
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
            let parent = canonicalize_library_dir(path.parent().unwrap_or(library_dir))?;
            let parent_info = parent_case_info(
                &mut parent_cache,
                &parent,
                Some(entry.item.file_name.as_str()),
                &detect_case_insensitive,
            )?;
            let case_insensitive = parent_info.case_insensitive;
            let sources = companions_of(path, &extensions, &seen, case_insensitive)?;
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
                if group
                    .iter()
                    .any(|existing| names_match(existing, extension, case_insensitive))
                {
                    entry.status = PlanStatus::Collision;
                    entry.reason = Some(format!("Two files would share the extension {extension}"));
                    break;
                }
                group.push(extension);
            }
            if entry.status == PlanStatus::Ready {
                match available_stem(
                    &parent,
                    &stem,
                    &group,
                    &claimed,
                    &parent_info.existing_folded,
                    case_insensitive,
                    policy == "suffix",
                )? {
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
                        claimed.insert(
                            claim_key(&parent, &entry.target_name, case_insensitive),
                            parent.join(&entry.target_name),
                        );
                        for (source, extension) in sources {
                            let name = with_extension(&stem, &extension);
                            let target = path.with_file_name(&name);
                            ensure_target_within_library(&target, library_dir, &canonical_library)?;
                            sidecar_sources.insert(ensure_within_library(
                                &source,
                                library_dir,
                                &canonical_library,
                            )?);
                            claimed.insert(
                                claim_key(&parent, &name, case_insensitive),
                                parent.join(name),
                            );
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
    claimed: &HashMap<(PathBuf, String), PathBuf>,
    existing_folded: &HashMap<String, PathBuf>,
    case_insensitive: bool,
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
            let key = claim_key(parent, &name, case_insensitive);
            if let Some(taken) = claimed.get(&key) {
                collision = Some(taken.clone());
                break;
            }
            if case_insensitive {
                if let Some(taken) = existing_folded.get(&key.1) {
                    collision = Some(taken.clone());
                    break;
                }
            }
            let target = parent.join(name);
            if occupied(&target)? {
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
    canonical_selection: &HashSet<PathBuf>,
    case_insensitive: bool,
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
        let candidate_stem = candidate
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("");
        if !names_match(candidate_stem, stem, case_insensitive) {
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
        if extension.is_some_and(|ext| names_match(candidate_extension, ext, case_insensitive)) {
            continue;
        }
        if let Ok(canonical_candidate) = fs::canonicalize(&candidate) {
            if canonical_selection.contains(&canonical_candidate) {
                continue;
            }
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
/// The characters a file name cannot hold become spaces, runs of spaces are
/// closed up, and trailing dots and spaces are trimmed so a title that
/// carries a slash or trailing punctuation still names a portable file.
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
    while out.ends_with(['.', ' ']) {
        out.pop();
    }
    out
}

/// Whether `name` addresses a Windows reserved device name, matching case
/// variations, trailing spaces before the extension separator, and any
/// trailing extension (for example `con`, `CON.wav`, `Nul.tar.gz`, `PRN .mp3`,
/// `com1`–`com9`, `COM0`, `COM¹`–`COM³`, `lpt0`–`lpt9`, `LPT¹`–`LPT³`,
/// `CONIN$`, `CONOUT$`, and `CLOCK$`).
fn is_reserved_windows_name(name: &str) -> bool {
    let base = name
        .split('.')
        .next()
        .unwrap_or(name)
        .trim_end_matches(|character: char| character.is_whitespace());
    if base.eq_ignore_ascii_case("CON")
        || base.eq_ignore_ascii_case("PRN")
        || base.eq_ignore_ascii_case("AUX")
        || base.eq_ignore_ascii_case("NUL")
        || base.eq_ignore_ascii_case("CONIN$")
        || base.eq_ignore_ascii_case("CONOUT$")
        || base.eq_ignore_ascii_case("CLOCK$")
    {
        return true;
    }
    let prefix_matches = base.get(..3).is_some_and(|prefix| {
        prefix.eq_ignore_ascii_case("COM") || prefix.eq_ignore_ascii_case("LPT")
    });
    if !prefix_matches {
        return false;
    }
    let mut suffix = base[3..].chars();
    matches!(
        (suffix.next(), suffix.next()),
        (Some('0'..='9' | '\u{00B9}' | '\u{00B2}' | '\u{00B3}'), None)
    )
}

/// Check that a name can be written as a file name.
fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("the template gives the item an empty name".to_owned());
    }
    if name == "." || name == ".." {
        return Err("the template gives the item a folder name".to_owned());
    }
    if name.contains('/') || name.contains('\\') {
        return Err("the name carries a path separator".to_owned());
    }
    if name.chars().any(|character| {
        character.is_control()
            || matches!(character, ':' | '*' | '?' | '"' | '<' | '>' | '|')
    }) {
        return Err("the file name carries a character that cannot be written".to_owned());
    }
    if name.ends_with('.') || name.ends_with(|character: char| character.is_whitespace()) {
        return Err("the file name cannot end with a period or space".to_owned());
    }
    if is_reserved_windows_name(name) {
        return Err(format!(
            "the file name {name:?} uses a reserved operating-system device name"
        ));
    }
    let (units, unit_label) = name_units(name);
    if units > MAX_NAME_UNITS {
        return Err(format!(
            "the name is {units} {unit_label} long, and a file name cannot be longer than {MAX_NAME_UNITS} {unit_label} on this platform"
        ));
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
