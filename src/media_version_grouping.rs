//! Library versions. Measurements are replaced on scan. Manual sets, detached
//! items and preferred copies survive scans independently of the source files.
mod recording;

use crate::{library_catalog, media_pipeline, memory_budget};
use disc_library::media_versions::Policy;
use recording::Recording;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

type R<T> = Result<T, String>;
pub const NAME: &str = "media_version_grouping";
pub const ACTIONS: &[&str] = &["scan", "list", "group", "ungroup", "prefer", "restore"];
const OPTIONS: &[&str] = &[
    "workers",
    "recursive",
    "samples",
    "similarity_percent",
    "tagged_percent",
    "tolerance_ms",
];

pub fn validate(fields: &Map<String, Value>, defaults: bool) -> R<()> {
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("scan");
    for key in fields.keys() {
        let valid = if defaults {
            OPTIONS.contains(&key.as_str())
        } else {
            match key.as_str() {
                "action" | "root" => true,
                "members" => !matches!(action, "scan" | "list"),
                key => action == "scan" && OPTIONS.contains(&key),
            }
        };
        if !valid {
            return Err(format!(
                "Unexpected media versions field {key} for {}",
                if defaults { "defaults" } else { action }
            ));
        }
    }
    Ok(())
}

fn check(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
        || disc_os_ffi::fs::shutdown_requested()
    {
        Err("Media version grouping cancelled".into())
    } else {
        Ok(())
    }
}

fn path_text(path: &Path) -> R<&str> {
    path.to_str()
        .ok_or_else(|| format!("Non-Unicode library path: {}", path.display()))
}

/// Return an ordinary drive or share path when the operating system adds an
/// extended Windows namespace prefix during canonicalization.
pub(crate) fn normalize_path(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_owned();
    };
    if let Some(share) = text.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{share}"));
    }
    if let Some(drive_path) = text.strip_prefix(r"\\?\") {
        let bytes = drive_path.as_bytes();
        if bytes.len() >= 3 && bytes[1] == b':' && matches!(bytes[2], b'\\' | b'/') {
            return PathBuf::from(drive_path.to_owned());
        }
    }
    path.to_owned()
}

fn normalize_path_text(text: &str) -> String {
    normalize_path(Path::new(text)).to_string_lossy().into_owned()
}

fn files(
    root: &Path,
    recursive: bool,
    options: &library_catalog::ScanOptions,
    cancel: Option<&AtomicBool>,
) -> R<Vec<PathBuf>> {
    let mut pending = vec![root.to_owned()];
    let mut files = vec![];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            check(cancel)?;
            let entry = entry.map_err(|e| e.to_string())?;
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            let path = entry.path();
            if kind.is_dir() && recursive && entry.file_name() != library_catalog::STAGING_DIR {
                pending.push(path);
            } else if kind.is_file()
                && !crate::media_organizer::is_reserved_disc_structure(&path)
                && library_catalog::is_media(&path, options)
            {
                path_text(&path)?;
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

fn number(v: &Value) -> u64 {
    v.as_u64().unwrap_or_default()
}

// Stable, measured order for the initially visible version. Lossless audio
// outranks compressed audio even if a larger bitrate is claimed in a name.
fn quality(row: &Value) -> (u64, u64, bool, u64, u64, u64, usize, usize, u64) {
    let video = &row["video"];
    let audio = row["audio_tracks"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let (lossless, rate, bits, channels) = audio
        .iter()
        .map(|t| {
            let codec = t["codec"].as_str().unwrap_or("").to_ascii_lowercase();
            let lossless = codec.contains("pcm")
                || codec.contains("flac")
                || matches!(
                    codec.as_str(),
                    "alac" | "a_alac" | "sowt" | "twos" | "in24" | "in32" | "fl32" | "fl64"
                );
            (
                lossless,
                number(&t["sample_rate"]),
                number(&t["bit_depth"]),
                number(&t["channels"]),
            )
        })
        .max()
        .unwrap_or_default();
    (
        number(&video["width"]) * number(&video["height"]),
        number(&video["bit_depth"]),
        lossless,
        rate,
        bits,
        channels,
        audio.len(),
        row["subtitle_tracks"].as_array().map_or(0, Vec::len),
        number(&row["bitrate_bps"]),
    )
}

fn path(row: &Value) -> &str {
    row["path"].as_str().unwrap_or_default()
}

/// Complete linkage prevents two unrelated recordings from being joined
/// through a third near-match. Index candidate groups by their anchor clock.
fn cluster(
    mut recordings: Vec<Recording>,
    policy: &Policy,
    cancel: Option<&AtomicBool>,
) -> R<Vec<Value>> {
    recordings.sort_by_cached_key(|r| Reverse(quality(&r.row)));
    let mut by_time: BTreeMap<u64, Vec<Vec<usize>>> = BTreeMap::new();
    for index in 0..recordings.len() {
        check(cancel)?;
        let item = &recordings[index].signature;
        let low = item.duration_ms.saturating_sub(policy.tolerance_ms);
        let high = item.duration_ms.saturating_add(policy.tolerance_ms);
        let mut found = None;
        'group: for groups in by_time.range_mut(low..=high).map(|(_, g)| g) {
            for group in groups {
                check(cancel)?;
                if group
                    .iter()
                    .all(|&other| item.compare(&recordings[other].signature, policy).matches)
                {
                    found = Some(group[0]);
                    group.push(index);
                    break 'group;
                }
            }
        }
        let anchor = found.unwrap_or(index);
        if found.is_none() {
            by_time
                .entry(item.duration_ms)
                .or_default()
                .push(vec![index]);
        }
        let reference = path(&recordings[anchor].row).to_owned();
        if anchor != index {
            let comparison = item.compare(&recordings[anchor].signature, policy);
            recordings[index].row["comparison"] = json!({"reference":reference,"metadata":comparison.metadata,
                "visual_percent":comparison.visual_percent,"audio_percent":comparison.audio_percent});
        }
        recordings[index].row["automatic_group"] = reference.into();
    }
    Ok(recordings.into_iter().map(|record| record.row).collect())
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Library {
    items: Vec<Value>,
    manual: Vec<BTreeSet<String>>,
    detached: BTreeSet<String>,
    preferred: Vec<String>,
    warnings: Vec<String>,
    settings: Value,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    format: String,
    libraries: BTreeMap<String, Library>,
}

impl Catalog {
    fn open(file: &Path) -> R<Self> {
        match fs::symlink_metadata(file) {
            Ok(meta) if !meta.is_file() => Err("Expected a regular versions catalog".into()),
            Ok(_) => {
                let data = fs::read(file).map_err(|e| e.to_string())?;
                let mut catalog: Self = serde_json::from_slice(&data)
                    .map_err(|e| format!("Cannot read versions catalog: {e}"))?;
                catalog.normalize_paths();
                if catalog.format != "media-versions"
                    || catalog.libraries.values().any(|lib| {
                        lib.items
                            .iter()
                            .any(|row| path(row).is_empty() || !row["automatic_group"].is_string())
                    })
                {
                    return Err("Unknown or invalid versions catalog".into());
                }
                Ok(catalog)
            }
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Self {
                format: "media-versions".into(),
                libraries: BTreeMap::new(),
            }),
            Err(e) => Err(e.to_string()),
        }
    }

    fn normalize_paths(&mut self) {
        let mut libraries = BTreeMap::<String, Library>::new();
        for (root, mut library) in std::mem::take(&mut self.libraries) {
            for row in &mut library.items {
                for key in ["path", "automatic_group"] {
                    if let Some(value) = row.get(key).and_then(Value::as_str) {
                        row[key] = normalize_path_text(value).into();
                    }
                }
                if let Some(reference) = row
                    .get_mut("comparison")
                    .and_then(Value::as_object_mut)
                    .and_then(|comparison| comparison.get_mut("reference"))
                    .and_then(|value| value.as_str())
                    .map(normalize_path_text)
                {
                    row["comparison"]["reference"] = reference.into();
                }
            }
            for group in &mut library.manual {
                *group = std::mem::take(group)
                    .into_iter()
                    .map(|member| normalize_path_text(&member))
                    .collect();
            }
            library.detached = std::mem::take(&mut library.detached)
                .into_iter()
                .map(|member| normalize_path_text(&member))
                .collect();
            library.preferred = std::mem::take(&mut library.preferred)
                .into_iter()
                .map(|member| normalize_path_text(&member))
                .collect();

            let root = normalize_path_text(&root);
            if let Some(existing) = libraries.get_mut(&root) {
                existing.merge(library);
            } else {
                libraries.insert(root, library);
            }
        }
        self.libraries = libraries;
    }

    fn save(&self, file: &Path, cancel: Option<&AtomicBool>) -> R<()> {
        // The last cancellation check is after flush and before the single
        // publication point. Never truncate or remove the previous catalog.
        let staged = file.with_extension(format!("{}.tmp", crate::queue::id()));
        let mut output = File::create_new(&staged).map_err(|e| e.to_string())?;
        let write = (|| {
            let mut buffer = std::io::BufWriter::new(&mut output);
            serde_json::to_writer(&mut buffer, self).map_err(|e| e.to_string())?;
            buffer.flush().map_err(|e| e.to_string())
        })();
        let result = write.and_then(|_| output.sync_all().map_err(|e| e.to_string()));
        drop(output);
        let result = result
            .and_then(|_| check(cancel))
            .and_then(|_| fs::rename(&staged, file).map_err(|e| e.to_string()));
        if result.is_err() {
            let _ = fs::remove_file(staged);
        }
        result
    }
}

impl Library {
    fn merge(&mut self, other: Self) {
        let use_other_settings = self.items.is_empty();
        let mut known: BTreeSet<String> = self
            .items
            .iter()
            .map(|row| path(row).to_owned())
            .collect();
        for item in other.items {
            if known.insert(path(&item).to_owned()) {
                self.items.push(item);
            }
        }
        for mut incoming in other.manual {
            let mut index = 0;
            while index < self.manual.len() {
                if !self.manual[index].is_disjoint(&incoming) {
                    incoming.extend(self.manual.remove(index));
                    index = 0;
                } else {
                    index += 1;
                }
            }
            self.manual.push(incoming);
        }
        self.detached.extend(other.detached);
        for preferred in other.preferred {
            if !self.preferred.contains(&preferred) {
                self.preferred.push(preferred);
            }
        }
        for warning in other.warnings {
            if !self.warnings.contains(&warning) {
                self.warnings.push(warning);
            }
        }
        if use_other_settings {
            self.settings = other.settings;
        }
    }

    fn scan(
        &mut self,
        root: &Path,
        input: &Value,
        config: &library_catalog::Config,
        cancel: Option<&AtomicBool>,
    ) -> R<usize> {
        let options = input.as_object().ok_or("Expected scan options")?;
        let samples = usize::try_from(input["samples"].as_u64().ok_or("Missing sample count")?)
            .map_err(|e| e.to_string())?;
        if samples == 0 {
            return Err("Choose at least one sample".into());
        }
        let requested = usize::try_from(number(&input["workers"])).map_err(|e| e.to_string())?;
        let paths = files(root, input["recursive"] == true, &config.scan, cancel)?;
        if paths.is_empty() {
            return Err(format!("No media found in {}", root.display()));
        }
        let policy = Policy {
            similarity_percent: input["similarity_percent"]
                .as_f64()
                .ok_or("Missing similarity")?,
            tagged_percent: input["tagged_percent"]
                .as_f64()
                .ok_or("Missing tagged similarity")?,
            tolerance_ms: number(&input["tolerance_ms"]),
        };
        let topology = media_pipeline::active_topology(false);
        let workers = if requested == 0 {
            topology.cpu_cores
        } else {
            requested
        };
        let budget = memory_budget::effective_config();
        let (results, receipt) = media_pipeline::compute::parallel_map_workers(
            &topology,
            NAME,
            workers,
            requested > 0,
            &paths,
            |path| {
                let _guard = memory_budget::enter_local_config(budget);
                recording::inspect(path, samples, cancel)
            },
        );
        check(cancel)?;
        self.warnings.clear();
        let mut items = vec![];
        for (path, result) in paths.iter().zip(results) {
            match result {
                Ok(item) => items.push(item),
                Err(error) => self.warnings.push(format!("{}: {error}", path.display())),
            }
        }
        if items.is_empty() {
            return Err(format!("No playable media. {}", self.warnings.join("\n")));
        }
        self.items = cluster(items, &policy, cancel)?;
        self.settings = Value::Object(
            options
                .iter()
                .filter(|(key, _)| OPTIONS.contains(&key.as_str()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        );
        Ok(receipt.threads)
    }

    fn edit(&mut self, action: &str, selected: BTreeSet<String>) -> R<()> {
        if selected.is_empty()
            || action == "group" && selected.len() < 2
            || action == "prefer" && selected.len() != 1
        {
            return Err(match action {
                "group" => "Select two or more distinct versions",
                "prefer" => "Select one preferred version",
                _ => "Select at least one version",
            }
            .into());
        }
        let items: BTreeMap<_, _> = self.items.iter().map(|row| (path(row), row)).collect();
        for member in &selected {
            let row = items
                .get(member.as_str())
                .ok_or_else(|| format!("No playable library member at {member}"))?;
            let metadata = fs::metadata(member).map_err(|e| format!("{member}: {e}"))?;
            if !metadata.is_file()
                || metadata.len() != number(&row["bytes"])
                || row["modified_ns"].as_i64() != Some(library_catalog::modified_ns(&metadata))
            {
                return Err(format!("Source changed, scan the library again: {member}"));
            }
        }
        if action == "prefer" {
            self.preferred.retain(|p| !selected.contains(p));
            self.preferred.extend(selected);
            return Ok(());
        }
        self.detached.retain(|p| !selected.contains(p));
        for group in &mut self.manual {
            group.retain(|p| !selected.contains(p));
        }
        self.manual.retain(|members| members.len() > 1);
        match action {
            "group" => self.manual.push(selected),
            "ungroup" => self.detached.extend(selected),
            "restore" => self.preferred.retain(|p| !selected.contains(p)),
            _ => return Err("Unknown version action".into()),
        }
        Ok(())
    }

    fn report(&self, root: &Path, action: &str, workers: usize) -> Value {
        let mut manual = BTreeMap::new();
        for (index, group) in self.manual.iter().enumerate() {
            for p in group {
                manual.insert(p.as_str(), index);
            }
        }
        let preferences: BTreeMap<_, _> = self
            .preferred
            .iter()
            .enumerate()
            .map(|(i, p)| (p.as_str(), i))
            .collect();
        let mut sets = BTreeMap::<_, Vec<&Value>>::new();
        for row in &self.items {
            let p = path(row);
            let key = if let Some(index) = manual.get(p) {
                ("manual", *index, "")
            } else if self.detached.contains(p) {
                ("detached", 0, p)
            } else {
                ("automatic", 0, row["automatic_group"].as_str().unwrap_or(p))
            };
            sets.entry(key).or_default().push(row);
        }
        let mut groups = vec![];
        let mut singles = vec![];
        for ((origin, _, _), mut members) in sets {
            let best = path(members[0]);
            members.sort_by_key(|row| Reverse(preferences.get(path(row))));
            let selected = path(members[0]);
            if members.len() == 1 {
                let mut single = members[0].clone();
                single["origin"] = origin.into();
                singles.push(single);
                continue;
            }
            let differences: Vec<_> = [
                "container",
                "video",
                "audio_tracks",
                "subtitle_tracks",
                "duration_ms",
                "bitrate_bps",
                "bytes",
            ]
            .into_iter()
            .filter(|&field| {
                members
                    .iter()
                    .skip(1)
                    .any(|v| v[field] != members[0][field])
            })
            .collect();
            groups.push(
                json!({"title":members[0]["title"],"origin":origin,"preferred":selected,"best":best,
                "differences":differences,"members":members}),
            );
        }
        groups.sort_by(|a, b| a["preferred"].as_str().cmp(&b["preferred"].as_str()));
        json!({"action":action,"root":root,"total":self.items.len(),"group_count":groups.len(),
            "groups":groups,"singles":singles,"warnings":self.warnings,"workers_used":workers,"settings":self.settings})
    }
}

pub fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    check(cancel)?;
    let config = crate::engine_cli::library_catalog_config();
    let action = input["action"].as_str().unwrap_or("scan");
    let requested = input["root"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or("Choose a library folder")?;
    let root = normalize_path(
        &fs::canonicalize(requested)
            .map_err(|e| format!("Library folder {requested}: {e}"))?,
    );
    if !root.is_dir() {
        return Err(format!("Expected a library folder at {requested}"));
    }
    let mut selected = BTreeSet::new();
    for value in input["members"].as_array().into_iter().flatten() {
        let member = value.as_str().ok_or("Expected a member path")?;
        let file = normalize_path(
            &fs::canonicalize(root.join(member)).map_err(|e| format!("{member}: {e}"))?,
        );
        if !file.starts_with(&root) || !file.is_file() {
            return Err(format!("Not a file inside this library: {member}"));
        }
        if !selected.insert(path_text(&file)?.to_owned()) {
            return Err(format!("Repeated member {member}"));
        }
    }
    let dir = &config.catalog_dir;
    let file = dir.join("media-versions.json");
    let _lock = if action != "list" {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(dir.join("media-versions.lock"))
            .map_err(|e| e.to_string())?;
        lock.try_lock()
            .map_err(|e| format!("Cannot update library versions: {e}"))?;
        Some(lock)
    } else {
        None
    };
    let mut catalog = Catalog::open(&file)?;
    let library = catalog
        .libraries
        .entry(path_text(&root)?.to_owned())
        .or_default();
    let workers = if action == "scan" || (action != "list" && library.items.is_empty()) {
        library.scan(&root, input, &config, cancel)?
    } else {
        0
    };
    if !matches!(action, "scan" | "list") {
        library.edit(action, selected)?;
    }
    let result = library.report(&root, action, workers);
    check(cancel)?;
    if action != "list" {
        catalog.save(&file, cancel)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_extended_drive_and_share_paths_have_ordinary_forms() {
        assert_eq!(
            normalize_path(Path::new(r"\\?\C:\Library\Recording.wav")),
            PathBuf::from(r"C:\Library\Recording.wav")
        );
        assert_eq!(
            normalize_path(Path::new(r"\\?\UNC\media-host\library\Recording.wav")),
            PathBuf::from(r"\\media-host\library\Recording.wav")
        );
        assert_eq!(
            normalize_path(Path::new(r"\\?\Volume{abc}\Recording.wav")),
            PathBuf::from(r"\\?\Volume{abc}\Recording.wav")
        );
    }

    #[test]
    fn catalog_migration_normalizes_all_path_references() {
        let extended_root = r"\\?\C:\Library";
        let extended_file = r"\\?\C:\Library\Recording.wav";
        let mut library = Library::default();
        library.items.push(json!({
            "path": extended_file,
            "automatic_group": extended_file,
            "comparison": {"reference": extended_file}
        }));
        library.manual.push(BTreeSet::from([extended_file.to_owned()]));
        library.detached.insert(extended_file.to_owned());
        library.preferred.push(extended_file.to_owned());
        let mut catalog = Catalog {
            format: "media-versions".into(),
            libraries: BTreeMap::from([(extended_root.to_owned(), library)]),
        };

        catalog.normalize_paths();

        let library = catalog.libraries.get(r"C:\Library").unwrap();
        let ordinary_file = r"C:\Library\Recording.wav";
        assert_eq!(path(&library.items[0]), ordinary_file);
        assert_eq!(library.items[0]["automatic_group"], ordinary_file);
        assert_eq!(library.items[0]["comparison"]["reference"], ordinary_file);
        assert!(library.manual[0].contains(ordinary_file));
        assert!(library.detached.contains(ordinary_file));
        assert_eq!(library.preferred, vec![ordinary_file]);
    }

    #[test]
    fn cancellation_before_publish_does_not_change_a_previous_catalog() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("version-cancel");
        let state = data.path.join("media-versions.json");
        let original = br#"{"format":"media-versions","libraries":{}}"#;
        fs::write(&state, original).unwrap();
        let mut catalog = Catalog::open(&state).unwrap();
        catalog.libraries.insert("music".into(), Library::default());
        let cancelled = AtomicBool::new(true);
        assert!(catalog
            .save(&state, Some(&cancelled))
            .unwrap_err()
            .contains("cancelled"));
        assert_eq!(fs::read(&state).unwrap(), original);
        assert_eq!(fs::read_dir(&data.path).unwrap().count(), 1);
        let request = json!({"root":data.path,"action":"scan"});
        let error =
            crate::engine_cli::operation_cancellable(NAME, &request.to_string(), &cancelled)
                .unwrap_err();
        assert!(error.contains("cancelled"), "{error}");
    }

    #[test]
    fn malformed_or_busy_catalog_is_preserved() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("version-catalog");
        let dir = data.path.join("library-catalog");
        fs::create_dir(&dir).unwrap();
        let file = dir.join("media-versions.json");
        fs::write(&file, b"unrecoverable").unwrap();
        let request = json!({"root":data.path,"action":"scan"}).to_string();
        let lock = File::create(dir.join("media-versions.lock")).unwrap();
        lock.lock().unwrap();
        let error = crate::engine_cli::operation(NAME, &request).unwrap_err();
        assert!(error.contains("Cannot update library versions"), "{error}");
        drop(lock);
        let error = crate::engine_cli::operation(NAME, &request).unwrap_err();
        assert!(error.contains("Cannot read versions catalog"), "{error}");
        assert_eq!(fs::read(file).unwrap(), b"unrecoverable");
    }

    #[test]
    fn operation_settings_exclude_actions_and_paths() {
        for invalid in [
            json!({"members":["file.wav"]}),
            json!({"action":"group"}),
            json!({"root":"elsewhere"}),
            json!({"samples":0}),
            json!({"similarity_percent":101}),
            json!({"recursive":"false"}),
        ] {
            assert!(
                crate::engine_cli::validate_operation_defaults(NAME, &invalid.to_string()).is_err(),
                "{invalid}"
            );
        }
        crate::engine_cli::validate_operation_defaults(
            NAME,
            r#"{"tagged_percent":80.5,"workers":1024,"tolerance_ms":0,"recursive":true}"#,
        )
        .unwrap();
    }
}
