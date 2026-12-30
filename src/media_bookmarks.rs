//! Local media bookmarks and labelled time ranges.
//!
//! A bookmark is a labelled position in a media file and a range is a
//! labelled span of one. Both live in a small store that belongs to the
//! media, either beside the file itself or in a folder the operator names.
//!
//! The store is anonymous. It records the work - where a bookmark sits and
//! what it is called - and nothing else. There is no viewer name, no user
//! list, no record of who looked at the media or when, and no field that
//! says which tool made the mark. A store can therefore be copied, synced
//! or handed to someone else without carrying a viewer list along with it,
//! and the `clear` action empties it completely.
//!
//! The media file itself is never written to. A range is exported by
//! writing a new file beside it, and the bookmarks are exported either as
//! the chapter index of a new file or as a metadata sidecar beside it. The
//! only thing this module adds to the media's own directory is the store
//! that holds the marks themselves.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::settings_registry::SettingsRegistry;

pub type R<T> = Result<T, String>;

/// The name of the operation this module answers.
pub const OPERATION: &str = "media_bookmarks";

/// The actions the operation answers, in the order the manual lists them.
pub const ACTIONS: &[&str] = &[
    "list",
    "add_bookmark",
    "rename_bookmark",
    "reorder_bookmark",
    "delete_bookmark",
    "add_range",
    "rename_range",
    "reorder_range",
    "delete_range",
    "navigate",
    "clear",
    "export_range",
    "export_chapters",
];

/// The setting keys this path reads.
pub const SETTING_KEYS: &[&str] = &[
    "media_bookmarks.store_dir",
    "media_bookmarks.default_label",
    "media_bookmarks.max_entries",
    "media_bookmarks.export_container",
    "media_bookmarks.chapter_format",
];

/// The containers a range export may be written in.
pub const EXPORT_CONTAINERS: &[&str] = &["mp4", "mkv"];

/// The ways the bookmarks may be written out as chapters.
pub const CHAPTER_FORMATS: &[&str] = &["auto", "index", "metadata"];

/// The suffix the store carries when it sits beside its media.
const STORE_SUFFIX: &str = "disc-library-bookmarks.json";

/// The version of the store format this build writes.
const STORE_VERSION: u32 = 1;

/// The operational parameters this path reads at run time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    /// The folder the stores live in. `None` keeps each store beside its
    /// own media file.
    pub store_dir: Option<PathBuf>,
    /// The label a mark created without one carries.
    pub default_label: String,
    /// The most bookmarks and ranges one media file may hold. Zero means
    /// no limit.
    pub max_entries: usize,
    /// The container a range export is written in.
    pub export_container: String,
    /// How the bookmarks are written out as chapters.
    pub chapter_format: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            store_dir: None,
            default_label: String::new(),
            max_entries: 0,
            export_container: "mp4".to_owned(),
            chapter_format: "auto".to_owned(),
        }
    }
}

impl Settings {
    /// Resolve the operational parameters from a registry the caller already
    /// holds, so a persisted choice changes what the next run does without
    /// a rebuild.
    pub fn from_registry(registry: &SettingsRegistry) -> Self {
        let store_dir = registry
            .get_text("media_bookmarks.store_dir")
            .unwrap_or_default()
            .trim()
            .to_owned();
        let export_container = registry
            .get_text("media_bookmarks.export_container")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let chapter_format = registry
            .get_text("media_bookmarks.chapter_format")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        Self {
            store_dir: (!store_dir.is_empty()).then(|| PathBuf::from(store_dir)),
            default_label: registry
                .get_text("media_bookmarks.default_label")
                .unwrap_or_default()
                .trim()
                .to_owned(),
            max_entries: registry
                .get_u64("media_bookmarks.max_entries")
                .unwrap_or(0)
                .min(usize::MAX as u64) as usize,
            export_container: if EXPORT_CONTAINERS.contains(&export_container.as_str()) {
                export_container
            } else {
                "mp4".to_owned()
            },
            chapter_format: if CHAPTER_FORMATS.contains(&chapter_format.as_str()) {
                chapter_format
            } else {
                "auto".to_owned()
            },
        }
    }

    /// Every setting this path reads, named by the key it was resolved
    /// from, so a control surface can show an operator why a run behaved
    /// the way it did.
    pub fn resolved(&self) -> Value {
        let mut report = Map::new();
        for key in SETTING_KEYS {
            let value = match *key {
                "media_bookmarks.store_dir" => json!(self
                    .store_dir
                    .as_ref()
                    .map(|path| path.display().to_string())
                    .unwrap_or_default()),
                "media_bookmarks.default_label" => json!(self.default_label),
                "media_bookmarks.max_entries" => json!(self.max_entries),
                "media_bookmarks.export_container" => json!(self.export_container),
                "media_bookmarks.chapter_format" => json!(self.chapter_format),
                other => json!(other),
            };
            report.insert((*key).to_owned(), value);
        }
        Value::Object(report)
    }

    /// The label a mark created without one carries. An empty setting falls
    /// back to the mark's own place in the list, which reads cleanly in a
    /// player.
    pub fn label_for(&self, index: usize) -> String {
        if self.default_label.is_empty() {
            format!("Bookmark {}", index + 1)
        } else {
            self.default_label.clone()
        }
    }
}

/// One labelled position in a media file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bookmark {
    /// The number that names this bookmark within its store.
    pub id: u64,
    /// Where the bookmark sits, in milliseconds from the start of the media.
    pub position_ms: u64,
    /// What the bookmark is called.
    pub label: String,
}

/// One labelled span of a media file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeRange {
    /// The number that names this range within its store.
    pub id: u64,
    /// Where the range starts, in milliseconds from the start of the media.
    pub start_ms: u64,
    /// Where the range ends, in milliseconds from the start of the media.
    pub end_ms: u64,
    /// What the range is called.
    pub label: String,
}

/// The bookmarks and ranges of one media file.
///
/// The store holds the marks and nothing else. There is no field for who
/// made them, when they were made, or which surface they came in through,
/// so the file cannot grow a viewer list by accident.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Store {
    /// The version of the store format.
    #[serde(default = "store_version")]
    pub version: u32,
    /// The bookmarks, in the order the list shows them.
    #[serde(default)]
    pub bookmarks: Vec<Bookmark>,
    /// The ranges, in the order the list shows them.
    #[serde(default)]
    pub ranges: Vec<TimeRange>,
}

fn store_version() -> u32 {
    STORE_VERSION
}

impl Default for Store {
    fn default() -> Self {
        Self {
            version: STORE_VERSION,
            bookmarks: Vec::new(),
            ranges: Vec::new(),
        }
    }
}

impl Store {
    /// The number the next bookmark of this store takes.
    fn next_bookmark_id(&self) -> u64 {
        self.bookmarks.iter().map(|mark| mark.id).max().unwrap_or(0) + 1
    }

    /// The number the next range of this store takes.
    fn next_range_id(&self) -> u64 {
        self.ranges.iter().map(|mark| mark.id).max().unwrap_or(0) + 1
    }

    /// How many marks the store holds in all.
    pub fn len(&self) -> usize {
        self.bookmarks.len() + self.ranges.len()
    }

    /// True when the store holds no marks at all.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bookmark of this store that carries the given number.
    pub fn bookmark(&self, id: u64) -> Option<&Bookmark> {
        self.bookmarks.iter().find(|mark| mark.id == id)
    }

    /// The range of this store that carries the given number.
    pub fn range(&self, id: u64) -> Option<&TimeRange> {
        self.ranges.iter().find(|mark| mark.id == id)
    }

    /// The chapters the bookmarks of this store describe, ordered by where
    /// they sit and each running until the next one starts.
    pub fn chapters(&self, duration_ms: Option<u64>) -> Vec<crate::interchange_atoms::Chapter> {
        self.chapter_spans(duration_ms)
            .into_iter()
            .map(|(start_ms, _, label)| crate::interchange_atoms::Chapter { start_ms, label })
            .collect()
    }

    /// The chapters of this store as a start, an end and a label.
    pub fn chapter_spans(&self, duration_ms: Option<u64>) -> Vec<(u64, u64, String)> {
        let mut ordered: Vec<&Bookmark> = self.bookmarks.iter().collect();
        ordered.sort_by_key(|mark| (mark.position_ms, mark.id));
        let mut spans = Vec::with_capacity(ordered.len());
        for (index, mark) in ordered.iter().enumerate() {
            let end = ordered
                .get(index + 1)
                .map(|next| next.position_ms)
                .or(duration_ms)
                .unwrap_or(mark.position_ms);
            if end <= mark.position_ms {
                continue;
            }
            spans.push((mark.position_ms, end, mark.label.clone()));
        }
        spans
    }

    /// The store as the operation reports it.
    fn to_json(&self, path: &Path) -> Value {
        json!({
            "store": path.display().to_string(),
            "version": self.version,
            "count": self.len(),
            "bookmarks": self.bookmarks.iter().map(bookmark_json).collect::<Vec<_>>(),
            "ranges": self.ranges.iter().map(range_json).collect::<Vec<_>>(),
        })
    }
}

fn bookmark_json(mark: &Bookmark) -> Value {
    json!({
        "id": mark.id,
        "position_ms": mark.position_ms,
        "label": mark.label,
    })
}

fn range_json(mark: &TimeRange) -> Value {
    json!({
        "id": mark.id,
        "start_ms": mark.start_ms,
        "end_ms": mark.end_ms,
        "label": mark.label,
    })
}

/// Where a media file's store lives.
///
/// With no folder named by the operator the store sits beside the media it
/// belongs to, named after its full file name so distinct files that share a
/// stem (such as `source.mp4` and `source.wav`) never share a store. With a
/// folder named, the store lives there under a name derived from the media's
/// path, so two media files with the same name never share a store.
pub fn store_path(media: &Path, settings: &Settings) -> PathBuf {
    match &settings.store_dir {
        None => {
            let name = media
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "media".to_owned());
            let parent = media.parent().unwrap_or_else(|| Path::new("."));
            parent.join(format!("{name}.{STORE_SUFFIX}"))
        }
        Some(dir) => dir.join(format!("{}.bookmarks.json", media_key(media))),
    }
}

/// The earlier stem-only beside-media store path (`{stem}.disc-library-bookmarks.json`),
/// when it differs from the per-file `store_path`.
fn legacy_store_path(media: &Path, settings: &Settings) -> Option<PathBuf> {
    if settings.store_dir.is_some() {
        return None;
    }
    let primary = store_path(media, settings);
    let stem = media
        .file_stem()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "media".to_owned());
    let parent = media.parent().unwrap_or_else(|| Path::new("."));
    let legacy = parent.join(format!("{stem}.{STORE_SUFFIX}"));
    (legacy != primary).then_some(legacy)
}

fn names_equal(left: &str, right: &str) -> bool {
    #[cfg(windows)]
    {
        left.eq_ignore_ascii_case(right)
    }
    #[cfg(not(windows))]
    {
        left == right
    }
}

fn is_non_media_sidecar_extension(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "srt"
            | "vtt"
            | "ass"
            | "ssa"
            | "sub"
            | "idx"
            | "sup"
            | "ffmetadata"
            | "json"
            | "nfo"
            | "txt"
            | "xml"
            | "jpg"
            | "jpeg"
            | "png"
            | "webp"
            | "bmp"
            | "gif"
            | "tif"
            | "tiff"
            | "lrc"
            | "cue"
            | "log"
            | "md5"
            | "sha256"
            | "toml"
            | "yaml"
            | "yml"
            | "ini"
            | "cfg"
            | "bak"
            | "tmp"
    )
}

/// True when `legacy` (`{stem}.disc-library-bookmarks.json`) belongs solely to
/// `media`: no other sibling non-sidecar file in the directory shares the same
/// stem and no sibling already has a migrated per-file store for that stem.
fn legacy_store_belongs_exclusively_to(media: &Path, primary: &Path, legacy: &Path) -> bool {
    if !legacy.is_file() {
        return false;
    }
    let Some(media_name) = media
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
    else {
        return false;
    };
    let Some(media_stem) = media
        .file_stem()
        .map(|name| name.to_string_lossy().into_owned())
    else {
        return false;
    };
    let primary_name = primary
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let legacy_name = legacy
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let parent = media
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let Ok(entries) = fs::read_dir(parent) else {
        return false;
    };
    let suffix = format!(".{STORE_SUFFIX}");
    let lower_suffix = suffix.to_ascii_lowercase();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if names_equal(&name, &media_name)
            || names_equal(&name, &primary_name)
            || names_equal(&name, &legacy_name)
        {
            continue;
        }
        if name.to_ascii_lowercase().ends_with(&lower_suffix) {
            let prefix_len = name.len() - suffix.len();
            let prefix = &name[..prefix_len];
            if let Some(prefix_stem) = Path::new(prefix).file_stem() {
                if names_equal(&prefix_stem.to_string_lossy(), &media_stem) {
                    return false;
                }
            }
            continue;
        }
        if let Some(entry_stem) = path.file_stem() {
            if names_equal(&entry_stem.to_string_lossy(), &media_stem) {
                let is_sidecar = path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(is_non_media_sidecar_extension);
                if !is_sidecar {
                    return false;
                }
            }
        }
    }
    true
}

/// The name a media file's store takes when it lives in a folder of its
/// own. The name is derived from the media's path, so it names the same
/// file on every machine without carrying the path itself.
fn media_key(media: &Path) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(media.to_string_lossy().as_bytes());
    let digest = hasher.finalize();
    digest[..8].iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Read an existing store file, returning `Ok(None)` only when the file does
/// not exist yet.
fn read_existing_store(path: &Path) -> R<Option<Store>> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("{}: {error}", path.display())),
    };
    let store: Store = serde_json::from_str(&text)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if store.version > STORE_VERSION {
        return Err(format!(
            "{}: the store is version {} and this build reads version {STORE_VERSION}",
            path.display(),
            store.version
        ));
    }
    Ok(Some(store))
}

/// Read the store of a media file. A media file with no store yet has an
/// empty one.
pub fn read_store(path: &Path) -> R<Store> {
    Ok(read_existing_store(path)?.unwrap_or_default())
}

/// Write the store of a media file.
///
/// The write goes to a temporary file beside the store and is then moved
/// into place, so a store is never left half written.
pub fn write_store(path: &Path, store: &Store) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
        }
    }
    let text = serde_json::to_string_pretty(store)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    fs::write(&temporary, text.as_bytes())
        .map_err(|error| format!("{}: {error}", temporary.display()))?;
    fs::rename(&temporary, path).map_err(|error| {
        let _ = fs::remove_file(&temporary);
        format!("{}: {error}", path.display())
    })
}

/// The folder the studio keeps its settings in, named the same way the
/// engine names it, so a saved default and a run-time read agree.
fn data_home() -> PathBuf {
    let mut extra = crate::overrides::ExtraSettings::default();
    if std::env::var_os("DISC_LIBRARY_DATA").is_none() {
        if let Ok(text) =
            fs::read_to_string(crate::overrides::default_data_dir().join("settings"))
        {
            extra.load_from_lines(text.lines().skip(16));
        }
    }
    crate::overrides::resolve_data_dir(&extra).value
}

/// The operational parameters as the run-time settings hold them.
pub fn runtime_settings() -> R<Settings> {
    let path = data_home().join("studio.json");
    match fs::read_to_string(&path) {
        Ok(text) => {
            let document: Value =
                serde_json::from_str(&text).map_err(|error| format!("{}: {error}", path.display()))?;
            let registry = SettingsRegistry::from_json_value(&document)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            Ok(Settings::from_registry(&registry))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Settings::default()),
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}

/// Check one label against the rules a chapter index and a player impose.
///
/// A label names the work. It may not name a tool, a host or a user, and
/// it has to fit the length field a chapter index carries.
fn check_label(label: &str) -> R<()> {
    crate::interchange_atoms::validate_chapter_label(label)
        .map_err(|error| format!("media_bookmarks: {error}"))
}

/// The fields one action reads.
///
/// The list is the module's own: a field the operation reads but this list
/// refuses would be unreachable from the command line, and one listed here
/// but not read would pass the gate and then be refused deeper in.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    Ok(match action {
        "list" | "clear" => &["action", "source"],
        "add_bookmark" => &["action", "source", "position_ms", "label"],
        "rename_bookmark" => &["action", "source", "id", "label"],
        "reorder_bookmark" => &["action", "source", "id", "index"],
        "delete_bookmark" => &["action", "source", "id"],
        "add_range" => &["action", "source", "start_ms", "end_ms", "label"],
        "rename_range" => &["action", "source", "id", "label"],
        "reorder_range" => &["action", "source", "id", "index"],
        "delete_range" => &["action", "source", "id"],
        "navigate" => &["action", "source", "direction", "kind", "at_ms"],
        "export_range" => &[
            "action",
            "source",
            "id",
            "start_ms",
            "end_ms",
            "label",
            "output",
            "container",
        ],
        "export_chapters" => &["action", "source", "output", "format"],
        other => {
            return Err(format!(
                "media_bookmarks: unknown action `{other}`; expected one of {}",
                ACTIONS.join(", ")
            ))
        }
    })
}

/// Check a request against the fields its action reads.
pub fn validate_request_object(fields: &Map<String, Value>) -> R<()> {
    let action = match fields.get("action") {
        None => "list".to_owned(),
        Some(value) => value
            .as_str()
            .ok_or("media_bookmarks: the action must be text")?
            .trim()
            .to_ascii_lowercase(),
    };
    let allowed = allowed_fields_for_action(&action)?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "media_bookmarks: `{key}` is not a field the `{action}` action reads"
            ));
        }
    }
    Ok(())
}

/// The request the operation answers.
#[derive(Clone, Debug)]
pub struct Request {
    action: String,
    source: PathBuf,
    id: Option<u64>,
    label: Option<String>,
    position_ms: Option<u64>,
    start_ms: Option<u64>,
    end_ms: Option<u64>,
    index: Option<usize>,
    direction: Option<String>,
    kind: Option<String>,
    at_ms: Option<u64>,
    output: Option<PathBuf>,
    container: Option<String>,
    format: Option<String>,
}

impl Request {
    /// Read the request, refusing a field the operation does not carry.
    pub fn from_input(input: &Value) -> R<Self> {
        let object = input
            .as_object()
            .ok_or("media_bookmarks: the request must be a JSON object")?;
        for key in object.keys() {
            if !matches!(
                key.as_str(),
                "action"
                    | "source"
                    | "id"
                    | "label"
                    | "position_ms"
                    | "start_ms"
                    | "end_ms"
                    | "index"
                    | "direction"
                    | "kind"
                    | "at_ms"
                    | "output"
                    | "container"
                    | "format"
            ) {
                return Err(format!("media_bookmarks: unknown field `{key}`"));
            }
        }
        let action = object
            .get("action")
            .and_then(Value::as_str)
            .ok_or("media_bookmarks: the request needs an action")?
            .trim()
            .to_ascii_lowercase();
        if !ACTIONS.contains(&action.as_str()) {
            return Err(format!(
                "media_bookmarks: unknown action `{action}`; expected one of {}",
                ACTIONS.join(", ")
            ));
        }
        let source = object
            .get("source")
            .and_then(Value::as_str)
            .ok_or("media_bookmarks: the request needs the media file in `source`")?
            .trim();
        if source.is_empty() {
            return Err("media_bookmarks: `source` is empty".to_owned());
        }
        Ok(Self {
            action,
            source: PathBuf::from(source),
            id: read_u64(object, "id")?,
            label: read_label(object)?,
            position_ms: read_u64(object, "position_ms")?,
            start_ms: read_u64(object, "start_ms")?,
            end_ms: read_u64(object, "end_ms")?,
            index: read_u64(object, "index")?.map(|value| value as usize),
            direction: read_text(object, "direction")?,
            kind: read_text(object, "kind")?,
            at_ms: read_u64(object, "at_ms")?,
            output: read_text(object, "output")?.map(PathBuf::from),
            container: read_text(object, "container")?,
            format: read_text(object, "format")?,
        })
    }
}

fn read_u64(object: &Map<String, Value>, key: &str) -> R<Option<u64>> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let number = value.as_i64().ok_or_else(|| {
                format!("media_bookmarks: `{key}` must be a whole number of milliseconds")
            })?;
            u64::try_from(number)
                .map(Some)
                .map_err(|_| format!("media_bookmarks: `{key}` cannot be negative"))
        }
    }
}

fn read_text(object: &Map<String, Value>, key: &str) -> R<Option<String>> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|text| Some(text.trim().to_owned()))
            .ok_or_else(|| format!("media_bookmarks: `{key}` must be text")),
    }
}

fn read_label(object: &Map<String, Value>) -> R<Option<String>> {
    match object.get("label") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|text| Some(text.trim().to_owned()))
            .ok_or_else(|| "media_bookmarks: `label` must be text".to_owned()),
    }
}

/// Answer one request.
pub fn operation(input: &Value) -> R<Value> {
    let request = Request::from_input(input)?;
    let settings = runtime_settings()?;
    run(&request, &settings)
}

/// Answer one request with operational parameters the caller already holds.
pub fn run(request: &Request, settings: &Settings) -> R<Value> {
    match request.action.as_str() {
        "list" => list(request, settings),
        "add_bookmark" => add_bookmark(request, settings),
        "rename_bookmark" => rename_bookmark(request, settings),
        "reorder_bookmark" => reorder_bookmark(request, settings),
        "delete_bookmark" => delete_bookmark(request, settings),
        "add_range" => add_range(request, settings),
        "rename_range" => rename_range(request, settings),
        "reorder_range" => reorder_range(request, settings),
        "delete_range" => delete_range(request, settings),
        "navigate" => navigate(request, settings),
        "clear" => clear(request, settings),
        "export_range" => export_range(request, settings),
        "export_chapters" => export_chapters(request, settings),
        other => Err(format!("media_bookmarks: unknown action `{other}`")),
    }
}

/// The media file of a request, checked to exist.
fn media_of(request: &Request) -> R<&Path> {
    if !request.source.exists() {
        return Err(format!(
            "media_bookmarks: the media file does not exist: {}",
            request.source.display()
        ));
    }
    Ok(&request.source)
}

/// The store of a request's media file.
///
/// The returned path is always the file's separated per-file store path so any
/// write lands in its own store. If that file does not yet exist on disk and an
/// unambiguous legacy stem-only store exists beside the media, its marks are
/// loaded so existing bookmarks are preserved.
fn store_of(request: &Request, settings: &Settings) -> R<(PathBuf, Store)> {
    let media = media_of(request)?;
    let path = store_path(media, settings);
    if let Some(store) = read_existing_store(&path)? {
        return Ok((path, store));
    }
    if let Some(legacy) = legacy_store_path(media, settings) {
        if legacy_store_belongs_exclusively_to(media, &path, &legacy) {
            if let Some(store) = read_existing_store(&legacy)? {
                return Ok((path, store));
            }
        }
    }
    Ok((path, Store::default()))
}

/// Save a store and report what it holds.
fn saved(path: &Path, store: &Store) -> Value {
    store.to_json(path)
}

/// Report the marks a media file carries.
fn list(request: &Request, settings: &Settings) -> R<Value> {
    let (path, store) = store_of(request, settings)?;
    Ok(saved(&path, &store))
}

/// Add a bookmark at a place in the media.
fn add_bookmark(request: &Request, settings: &Settings) -> R<Value> {
    let (path, mut store) = store_of(request, settings)?;
    let position_ms = request.position_ms.ok_or(
        "media_bookmarks: adding a bookmark needs the place it sits in `position_ms`",
    )?;
    if settings.max_entries > 0 && store.len() >= settings.max_entries {
        return Err(format!(
            "media_bookmarks: the media already holds {} marks, the limit the settings name",
            store.len()
        ));
    }
    let label = match &request.label {
        Some(label) if !label.is_empty() => {
            check_label(label)?;
            label.clone()
        }
        _ => settings.label_for(store.bookmarks.len()),
    };
    let id = store.next_bookmark_id();
    store.bookmarks.push(Bookmark {
        id,
        position_ms,
        label,
    });
    write_store(&path, &store)?;
    Ok(saved(&path, &store))
}

/// Change the label of a bookmark.
fn rename_bookmark(request: &Request, settings: &Settings) -> R<Value> {
    let (path, mut store) = store_of(request, settings)?;
    let id = request.id.ok_or("media_bookmarks: renaming a bookmark needs its `id`")?;
    let label = request
        .label
        .as_ref()
        .filter(|label| !label.is_empty())
        .ok_or("media_bookmarks: renaming a bookmark needs the new `label`")?;
    check_label(label)?;
    let mark = store
        .bookmarks
        .iter_mut()
        .find(|mark| mark.id == id)
        .ok_or_else(|| format!("media_bookmarks: no bookmark carries the id {id}"))?;
    mark.label = label.clone();
    write_store(&path, &store)?;
    Ok(saved(&path, &store))
}

/// Move a bookmark to another place in the list.
fn reorder_bookmark(request: &Request, settings: &Settings) -> R<Value> {
    let (path, mut store) = store_of(request, settings)?;
    let id = request.id.ok_or("media_bookmarks: reordering a bookmark needs its `id`")?;
    let index = request
        .index
        .ok_or("media_bookmarks: reordering a bookmark needs the place it moves to in `index`")?;
    let from = store
        .bookmarks
        .iter()
        .position(|mark| mark.id == id)
        .ok_or_else(|| format!("media_bookmarks: no bookmark carries the id {id}"))?;
    if index >= store.bookmarks.len() {
        return Err(format!(
            "media_bookmarks: a bookmark list of {} cannot take the place {index}",
            store.bookmarks.len()
        ));
    }
    let mark = store.bookmarks.remove(from);
    store.bookmarks.insert(index, mark);
    write_store(&path, &store)?;
    Ok(saved(&path, &store))
}

/// Remove a bookmark.
fn delete_bookmark(request: &Request, settings: &Settings) -> R<Value> {
    let (path, mut store) = store_of(request, settings)?;
    let id = request.id.ok_or("media_bookmarks: deleting a bookmark needs its `id`")?;
    let before = store.bookmarks.len();
    store.bookmarks.retain(|mark| mark.id != id);
    if store.bookmarks.len() == before {
        return Err(format!("media_bookmarks: no bookmark carries the id {id}"));
    }
    write_store(&path, &store)?;
    Ok(saved(&path, &store))
}

/// Add a labelled span of the media.
fn add_range(request: &Request, settings: &Settings) -> R<Value> {
    let (path, mut store) = store_of(request, settings)?;
    let start_ms = request
        .start_ms
        .ok_or("media_bookmarks: adding a range needs where it starts in `start_ms`")?;
    let end_ms = request
        .end_ms
        .ok_or("media_bookmarks: adding a range needs where it ends in `end_ms`")?;
    if end_ms <= start_ms {
        return Err(format!(
            "media_bookmarks: a range that ends at {end_ms} ms must end after it starts at {start_ms} ms"
        ));
    }
    if settings.max_entries > 0 && store.len() >= settings.max_entries {
        return Err(format!(
            "media_bookmarks: the media already holds {} marks, the limit the settings name",
            store.len()
        ));
    }
    let label = match &request.label {
        Some(label) if !label.is_empty() => {
            check_label(label)?;
            label.clone()
        }
        _ => settings.label_for(store.ranges.len()),
    };
    let id = store.next_range_id();
    store.ranges.push(TimeRange {
        id,
        start_ms,
        end_ms,
        label,
    });
    write_store(&path, &store)?;
    Ok(saved(&path, &store))
}

/// Change the label of a range.
fn rename_range(request: &Request, settings: &Settings) -> R<Value> {
    let (path, mut store) = store_of(request, settings)?;
    let id = request.id.ok_or("media_bookmarks: renaming a range needs its `id`")?;
    let label = request
        .label
        .as_ref()
        .filter(|label| !label.is_empty())
        .ok_or("media_bookmarks: renaming a range needs the new `label`")?;
    check_label(label)?;
    let mark = store
        .ranges
        .iter_mut()
        .find(|mark| mark.id == id)
        .ok_or_else(|| format!("media_bookmarks: no range carries the id {id}"))?;
    mark.label = label.clone();
    write_store(&path, &store)?;
    Ok(saved(&path, &store))
}

/// Move a range to another place in the list.
fn reorder_range(request: &Request, settings: &Settings) -> R<Value> {
    let (path, mut store) = store_of(request, settings)?;
    let id = request.id.ok_or("media_bookmarks: reordering a range needs its `id`")?;
    let index = request
        .index
        .ok_or("media_bookmarks: reordering a range needs the place it moves to in `index`")?;
    let from = store
        .ranges
        .iter()
        .position(|mark| mark.id == id)
        .ok_or_else(|| format!("media_bookmarks: no range carries the id {id}"))?;
    if index >= store.ranges.len() {
        return Err(format!(
            "media_bookmarks: a range list of {} cannot take the place {index}",
            store.ranges.len()
        ));
    }
    let mark = store.ranges.remove(from);
    store.ranges.insert(index, mark);
    write_store(&path, &store)?;
    Ok(saved(&path, &store))
}

/// Remove a range.
fn delete_range(request: &Request, settings: &Settings) -> R<Value> {
    let (path, mut store) = store_of(request, settings)?;
    let id = request.id.ok_or("media_bookmarks: deleting a range needs its `id`")?;
    let before = store.ranges.len();
    store.ranges.retain(|mark| mark.id != id);
    if store.ranges.len() == before {
        return Err(format!("media_bookmarks: no range carries the id {id}"));
    }
    write_store(&path, &store)?;
    Ok(saved(&path, &store))
}

/// Report the mark that follows or precedes a place in the media.
///
/// The list is walked in the order the list shows, so a mark the operator
/// moved is found in the place they moved it to.
fn navigate(request: &Request, settings: &Settings) -> R<Value> {
    let (path, store) = store_of(request, settings)?;
    let direction = request
        .direction
        .as_deref()
        .unwrap_or("next")
        .trim()
        .to_ascii_lowercase();
    if direction != "next" && direction != "previous" {
        return Err(format!(
            "media_bookmarks: `direction` must be `next` or `previous`, not `{direction}`"
        ));
    }
    let kind = request
        .kind
        .as_deref()
        .unwrap_or("bookmark")
        .trim()
        .to_ascii_lowercase();
    if kind != "bookmark" && kind != "range" {
        return Err(format!(
            "media_bookmarks: `kind` must be `bookmark` or `range`, not `{kind}`"
        ));
    }
    let at_ms = request.at_ms.unwrap_or(0);
    let forward = direction == "next";
    let entry = if kind == "bookmark" {
        let places: Vec<u64> = store
            .bookmarks
            .iter()
            .map(|mark| mark.position_ms)
            .collect();
        pick_index(&places, forward, at_ms)
            .map(|index| bookmark_json(&store.bookmarks[index]))
            .unwrap_or(Value::Null)
    } else {
        let places: Vec<u64> = store.ranges.iter().map(|mark| mark.start_ms).collect();
        pick_index(&places, forward, at_ms)
            .map(|index| range_json(&store.ranges[index]))
            .unwrap_or(Value::Null)
    };
    Ok(json!({
        "store": path.display().to_string(),
        "direction": direction,
        "kind": kind,
        "at_ms": at_ms,
        "entry": entry,
    }))
}

/// The place in the list of the mark that follows or precedes a place.
fn pick_index(places: &[u64], forward: bool, at_ms: u64) -> Option<usize> {
    if forward {
        places.iter().position(|place| *place > at_ms)
    } else {
        places.iter().rposition(|place| *place < at_ms)
    }
}

/// Remove every mark of a media file.
fn clear(request: &Request, settings: &Settings) -> R<Value> {
    let (path, mut store) = store_of(request, settings)?;
    let cleared = store.len();
    store.bookmarks.clear();
    store.ranges.clear();
    write_store(&path, &store)?;
    Ok(json!({
        "store": path.display().to_string(),
        "cleared": cleared,
        "count": store.len(),
        "bookmarks": Vec::<Value>::new(),
        "ranges": Vec::<Value>::new(),
    }))
}

/// Confirm an exported file exists on disk with a readable non-empty byte size.
fn written_file_bytes(path: &Path) -> R<u64> {
    let meta = fs::metadata(path).map_err(|error| {
        format!(
            "media_bookmarks: could not read exported file metadata for {}: {error}",
            path.display()
        )
    })?;
    if !meta.is_file() {
        return Err(format!(
            "media_bookmarks: exported output is not a regular file: {}",
            path.display()
        ));
    }
    let bytes = meta.len();
    if bytes == 0 {
        return Err(format!(
            "media_bookmarks: exported file is empty: {}",
            path.display()
        ));
    }
    Ok(bytes)
}

fn range_export_response(
    store: &Path,
    written: &Path,
    container: &str,
    start_ms: u64,
    end_ms: u64,
    label: &str,
) -> R<Value> {
    let bytes = written_file_bytes(written)?;
    Ok(json!({
        "store": store.display().to_string(),
        "output": written.display().to_string(),
        "container": container,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "label": label,
        "bytes": bytes,
    }))
}

fn chapters_export_response(
    store: &Path,
    written: &Path,
    container: &str,
    chapters: usize,
) -> R<Value> {
    let bytes = written_file_bytes(written)?;
    Ok(json!({
        "store": store.display().to_string(),
        "output": written.display().to_string(),
        "format": if written.extension().and_then(|ext| ext.to_str()) == Some("ffmetadata") {
            "metadata".to_owned()
        } else {
            "index".to_owned()
        },
        "container": container,
        "chapters": chapters,
        "bytes": bytes,
    }))
}

/// Write a selected range to a file of its own.
fn export_range(request: &Request, settings: &Settings) -> R<Value> {
    let media = media_of(request)?.to_path_buf();
    let (path, store) = store_of(request, settings)?;
    let (start_ms, end_ms, label) = match request.id {
        Some(id) => {
            let mark = store
                .range(id)
                .ok_or_else(|| format!("media_bookmarks: no range carries the id {id}"))?;
            (mark.start_ms, mark.end_ms, mark.label.clone())
        }
        None => {
            let start_ms = request
                .start_ms
                .ok_or("media_bookmarks: exporting a range needs its `id` or a `start_ms`")?;
            let end_ms = request
                .end_ms
                .ok_or("media_bookmarks: exporting a range needs its `id` or an `end_ms`")?;
            let label = request.label.clone().unwrap_or_default();
            (start_ms, end_ms, label)
        }
    };
    if end_ms <= start_ms {
        return Err(format!(
            "media_bookmarks: a range that ends at {end_ms} ms must end after it starts at {start_ms} ms"
        ));
    }
    let container = request
        .container
        .clone()
        .unwrap_or_else(|| settings.export_container.clone())
        .trim()
        .to_ascii_lowercase();
    if !EXPORT_CONTAINERS.contains(&container.as_str()) {
        return Err(format!(
            "media_bookmarks: `container` must be one of {}, not `{container}`",
            EXPORT_CONTAINERS.join(", ")
        ));
    }
    let output = request.output.clone().unwrap_or_else(|| {
        let stem = media
            .file_stem()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "media".to_owned());
        media
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{stem}.{start_ms}-{end_ms}.{container}"))
    });
    let written = write_range(&media, &output, start_ms, end_ms, &container)?;
    range_export_response(&path, &written, &container, start_ms, end_ms, &label)
}

/// Write the bookmarks of a media file out as chapters.
fn export_chapters(request: &Request, settings: &Settings) -> R<Value> {
    let media = media_of(request)?.to_path_buf();
    let (path, store) = store_of(request, settings)?;
    if store.bookmarks.is_empty() {
        return Err("media_bookmarks: the media carries no bookmarks to write as chapters".into());
    }
    let format = request
        .format
        .clone()
        .unwrap_or_else(|| settings.chapter_format.clone())
        .trim()
        .to_ascii_lowercase();
    if !CHAPTER_FORMATS.contains(&format.as_str()) {
        return Err(format!(
            "media_bookmarks: `format` must be one of {}, not `{format}`",
            CHAPTER_FORMATS.join(", ")
        ));
    }
    let duration_ms = duration_of(&media);
    let spans = store.chapter_spans(duration_ms);
    if spans.is_empty() {
        return Err("media_bookmarks: the bookmarks do not describe a chapter".into());
    }
    let chapters = store.chapters(duration_ms);
    crate::interchange_atoms::validate_chapters(&chapters)
        .map_err(|error| format!("media_bookmarks: {error}"))?;
    let container = crate::live_chapter_markers::container_of(&media)
        .ok()
        .map(|kind| kind.as_str())
        .unwrap_or_default();
    let carries_index = matches!(container, "mp4" | "mov" | "mkv");
    let output = request.output.clone().unwrap_or_else(|| {
        let stem = media
            .file_stem()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "media".to_owned());
        // A copy that carries the chapters keeps the extension of the media
        // it was cut from, so a player opens it as the media it came from.
        let extension = if format == "metadata" {
            "ffmetadata".to_owned()
        } else {
            media
                .extension()
                .map(|ext| ext.to_string_lossy().into_owned())
                .unwrap_or_else(|| container.to_owned())
        };
        media
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{stem}.chapters.{extension}"))
    });
    let written = match format.as_str() {
        "index" if carries_index => write_chapter_index(&media, &output, &chapters)?,
        "index" => {
            return Err(format!(
                "media_bookmarks: a {container} file carries no chapter index; write the chapters as metadata"
            ))
        }
        "metadata" => write_chapter_metadata(&output, &spans)?,
        _ if carries_index => write_chapter_index(&media, &output, &chapters)?,
        _ => write_chapter_metadata(&output, &spans)?,
    };
    chapters_export_response(&path, &written, container, chapters.len())
}

/// The length of a media file in milliseconds, where the container can be
/// asked for it.
fn duration_of(media: &Path) -> Option<u64> {
    crate::live_chapter_markers::media_duration_ms(media).ok()
}

/// Write a range of a media file to a file of its own.
///
/// A video file is cut with the in-house cut path, which copies the
/// streams of the range into a new file. An audio file is decoded, cut and
/// written back out by the in-house audio path. Either way the source file
/// is left exactly as it was.
fn write_range(
    media: &Path,
    output: &Path,
    start_ms: u64,
    end_ms: u64,
    container: &str,
) -> R<PathBuf> {
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
        }
    }
    let source = crate::music_video_rip::detect_file_format(media)
        .ok_or_else(|| format!("media_bookmarks: {}: no media format found", media.display()))?;
    match source {
        crate::audio_track_splitter::stream::InputFormat::Mp4
        | crate::audio_track_splitter::stream::InputFormat::Mkv => {
            let kind = if container == "mkv" {
                crate::music_video_rip::cut::Container::Mkv
            } else {
                crate::music_video_rip::cut::Container::Mp4
            };
            let outcome = crate::music_video_rip::cut::cut(
                media,
                output,
                start_ms,
                end_ms,
                kind,
                &crate::media_pipeline::types::MediaTags::default(),
                &crate::audio_track_splitter::tags::TrackTags::default(),
            )
            .map_err(|error| format!("media_bookmarks: {error}"))?;
            Ok(outcome.path)
        }
        _ => write_audio_range(media, output, start_ms, end_ms, container),
    }
}

/// Write a range of an audio file to a file of its own.
fn write_audio_range(
    media: &Path,
    output: &Path,
    start_ms: u64,
    end_ms: u64,
    container: &str,
) -> R<PathBuf> {
    use crate::audio_track_splitter::audio_codecs::PcmTrack;
    use crate::audio_track_splitter::stream;

    let bytes = fs::read(media).map_err(|error| format!("{}: {error}", media.display()))?;
    let format = stream::detect_format(&bytes)
        .ok_or_else(|| format!("media_bookmarks: {}: no audio format found", media.display()))?;
    let track = stream::decode_input(format, &bytes, media)
        .map_err(|error| format!("media_bookmarks: {}: {error}", media.display()))?;
    let channels = track.channels.max(1);
    let rate = track.sample_rate.max(1) as u64;
    let first = (start_ms.saturating_mul(rate) / 1000) as usize;
    let last = (end_ms.saturating_mul(rate) / 1000) as usize;
    let first_frame = first.min(track.frames());
    let last_frame = last.min(track.frames());
    if last_frame <= first_frame {
        return Err(format!(
            "media_bookmarks: the range {start_ms} ms to {end_ms} ms holds no audio"
        ));
    }
    let samples = track.samples[first_frame * channels..last_frame * channels].to_vec();
    let cut = PcmTrack::new(track.sample_rate, channels, samples);
    match container {
        "mkv" => write_audio_matroska(output, &cut),
        _ => {
            let out_format =
                stream::resolve_output_format(stream::OutputFormat::M4a, format, None)
                    .map_err(|error| format!("media_bookmarks: {error}"))?;
            let rendered = stream::render_output(
                out_format,
                &cut,
                &crate::audio_track_splitter::tags::TrackTags::default(),
                192,
            )
            .map_err(|error| format!("media_bookmarks: {error}"))?;
            fs::write(output, &rendered)
                .map_err(|error| format!("{}: {error}", output.display()))?;
            Ok(output.to_path_buf())
        }
    }
}

/// Write a range of an audio file into a Matroska file of its own.
///
/// The samples are carried as FLAC, which the in-house Matroska writer muxes
/// without changing the audio the range holds.
fn write_audio_matroska(
    output: &Path,
    cut: &crate::audio_track_splitter::audio_codecs::PcmTrack,
) -> R<PathBuf> {
    let (codec_private, frames) =
        crate::audio_track_splitter::audio_codecs::flac::encode_flac_packets(cut)
            .map_err(|error| format!("media_bookmarks: {error}"))?;
    let rate = u64::from(cut.sample_rate.max(1));
    let mut sample_pos = 0u64;
    let mut packets = Vec::with_capacity(frames.len());
    for (frame_bytes, frame_samples) in frames {
        let timestamp_ms = (sample_pos.saturating_mul(1000)) / rate;
        let duration_ms = ((u64::from(frame_samples).saturating_mul(1000)) / rate).max(1);
        sample_pos = sample_pos.saturating_add(u64::from(frame_samples));
        packets.push(crate::media_pipeline::mkv::MkvPacket {
            timestamp_ms,
            duration_ms,
            keyframe: true,
            data: frame_bytes,
        });
    }
    let track = crate::media_pipeline::mkv::MkvAudioTrack {
        codec_id: "A_FLAC".to_owned(),
        codec_private,
        sample_rate: cut.sample_rate,
        channels: cut.channels,
        bit_depth: u32::from(cut.bit_depth),
        language: *b"und",
        name: "Audio".to_owned(),
        default_track: true,
        codec_delay_ns: 0,
        packets,
    };
    crate::media_pipeline::mkv::write_mkv(output, None, &[track])
        .map_err(|error| format!("media_bookmarks: {error}"))?;
    Ok(output.to_path_buf())
}

/// Write the chapters into a copy of the media file that carries them.
///
/// The copy is written beside the source; the source itself is never opened
/// for writing.
fn write_chapter_index(
    media: &Path,
    output: &Path,
    chapters: &[crate::interchange_atoms::Chapter],
) -> R<PathBuf> {
    crate::live_chapter_markers::embed_chapters(media, output, chapters)
        .map_err(|error| format!("media_bookmarks: {error}"))?;
    Ok(output.to_path_buf())
}

/// Write the chapters as a metadata sidecar beside the media file.
fn write_chapter_metadata(output: &Path, spans: &[(u64, u64, String)]) -> R<PathBuf> {
    let path = if output.extension().and_then(|ext| ext.to_str()) == Some("ffmetadata") {
        output.to_path_buf()
    } else {
        output.with_extension("ffmetadata")
    };
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
        }
    }
    let mut text = String::from(";FFMETADATA1\n");
    for (start_ms, end_ms, label) in spans {
        text.push_str("\n[CHAPTER]\n");
        text.push_str("TIMEBASE=1/1000\n");
        text.push_str(&format!("START={start_ms}\n"));
        text.push_str(&format!("END={end_ms}\n"));
        text.push_str(&format!("title={}\n", escape_metadata(label)));
    }
    fs::write(&path, text.as_bytes())
        .map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(path)
}

/// Escape the characters a metadata sidecar reserves.
fn escape_metadata(label: &str) -> String {
    let mut escaped = String::with_capacity(label.len());
    for character in label.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '=' => escaped.push_str("\\="),
            ';' => escaped.push_str("\\;"),
            '#' => escaped.push_str("\\#"),
            '\n' => escaped.push_str("\\n"),
            other => escaped.push(other),
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings_registry::{SettingValue, SettingsRegistry};

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-library-media-bookmarks-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn media_in(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, b"media").expect("media file");
        path
    }

    fn request(action: &str, source: &Path) -> Value {
        json!({"action": action, "source": source.display().to_string()})
    }

    #[test]
    fn a_store_beside_its_media_is_named_after_it() {
        let settings = Settings::default();
        let mp4 = store_path(Path::new("/films/movie.mp4"), &settings);
        let wav = store_path(Path::new("/films/movie.wav"), &settings);
        assert_eq!(
            mp4,
            PathBuf::from("/films/movie.mp4.disc-library-bookmarks.json")
        );
        assert_eq!(
            wav,
            PathBuf::from("/films/movie.wav.disc-library-bookmarks.json")
        );
        assert_ne!(mp4, wav, "distinct files sharing a stem keep separate stores");
    }

    #[test]
    fn distinct_files_sharing_a_stem_keep_separate_stores() {
        let dir = temp_dir("distinct-stem");
        let mp4 = media_in(&dir, "source.mp4");
        let wav = media_in(&dir, "source.wav");
        let settings = Settings::default();

        let added_mp4 = run(
            &Request::from_input(&{
                let mut value = request("add_bookmark", &mp4);
                value["position_ms"] = json!(500);
                value["label"] = json!("Video marker");
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("mp4 bookmark created");
        assert_eq!(added_mp4["count"], json!(1));

        let listed_wav = run(
            &Request::from_input(&request("list", &wav)).expect("request"),
            &settings,
        )
        .expect("wav listed");
        assert_eq!(listed_wav["count"], json!(0));
        assert_eq!(listed_wav["bookmarks"], json!([]));
        assert_ne!(added_mp4["store"], listed_wav["store"]);

        let added_wav = run(
            &Request::from_input(&{
                let mut value = request("add_bookmark", &wav);
                value["position_ms"] = json!(900);
                value["label"] = json!("Audio marker");
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("wav bookmark created");
        assert_eq!(added_wav["count"], json!(1));
        assert_eq!(added_wav["bookmarks"][0]["label"], json!("Audio marker"));

        let listed_mp4 = run(
            &Request::from_input(&request("list", &mp4)).expect("request"),
            &settings,
        )
        .expect("mp4 listed");
        assert_eq!(listed_mp4["count"], json!(1));
        assert_eq!(listed_mp4["bookmarks"][0]["label"], json!("Video marker"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_stem_store_is_preserved_and_isolated_from_new_siblings() {
        let dir = temp_dir("legacy-preserve");
        let mp4 = media_in(&dir, "movie.mp4");
        let _subtitle = media_in(&dir, "movie.srt");
        let settings = Settings::default();

        let legacy = dir.join(format!("movie.{STORE_SUFFIX}"));
        let mut existing = Store::default();
        existing.bookmarks.push(Bookmark {
            id: 1,
            position_ms: 1200,
            label: "Existing opening".to_owned(),
        });
        existing.ranges.push(TimeRange {
            id: 1,
            start_ms: 100,
            end_ms: 800,
            label: "Existing clip".to_owned(),
        });
        write_store(&legacy, &existing).expect("legacy store written");

        // Reading preserves the existing marks even alongside non-media sidecars.
        let listed = run(
            &Request::from_input(&request("list", &mp4)).expect("request"),
            &settings,
        )
        .expect("listed");
        assert_eq!(listed["count"], json!(2));
        assert_eq!(listed["bookmarks"][0]["label"], json!("Existing opening"));
        assert_eq!(listed["ranges"][0]["label"], json!("Existing clip"));

        // Mutating preserves existing marks and persists to the per-file store.
        let updated = run(
            &Request::from_input(&{
                let mut value = request("add_bookmark", &mp4);
                value["position_ms"] = json!(2400);
                value["label"] = json!("Second mark");
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("updated");
        assert_eq!(updated["count"], json!(3));
        assert_eq!(updated["bookmarks"][0]["label"], json!("Existing opening"));
        assert_eq!(updated["bookmarks"][1]["label"], json!("Second mark"));
        assert!(store_path(&mp4, &settings).is_file());

        // A sibling media file introduced later does not inherit the legacy store.
        let wav = media_in(&dir, "movie.wav");
        let listed_wav = run(
            &Request::from_input(&request("list", &wav)).expect("request"),
            &settings,
        )
        .expect("wav listed");
        assert_eq!(listed_wav["count"], json!(0));
        assert_eq!(listed_wav["bookmarks"], json!([]));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ambiguous_legacy_store_is_not_cross_associated_across_sibling_media() {
        let dir = temp_dir("legacy-ambiguous");
        let mp4 = media_in(&dir, "source.mp4");
        let wav = media_in(&dir, "source.wav");
        let settings = Settings::default();

        let legacy = dir.join(format!("source.{STORE_SUFFIX}"));
        let mut existing = Store::default();
        existing.bookmarks.push(Bookmark {
            id: 1,
            position_ms: 400,
            label: "Ambiguous mark".to_owned(),
        });
        write_store(&legacy, &existing).expect("legacy store written");

        let listed_mp4 = run(
            &Request::from_input(&request("list", &mp4)).expect("request"),
            &settings,
        )
        .expect("mp4 listed");
        let listed_wav = run(
            &Request::from_input(&request("list", &wav)).expect("request"),
            &settings,
        )
        .expect("wav listed");
        assert_eq!(listed_mp4["count"], json!(0));
        assert_eq!(listed_wav["count"], json!(0));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extensionless_media_store_does_not_contaminate_extensioned_sibling() {
        let dir = temp_dir("extensionless-sibling");
        let plain = media_in(&dir, "clip");
        let mp4 = media_in(&dir, "clip.mp4");
        let settings = Settings::default();

        run(
            &Request::from_input(&{
                let mut value = request("add_bookmark", &plain);
                value["position_ms"] = json!(250);
                value["label"] = json!("Plain mark");
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("plain bookmark added");

        let listed_mp4 = run(
            &Request::from_input(&request("list", &mp4)).expect("request"),
            &settings,
        )
        .expect("mp4 listed");
        assert_eq!(listed_mp4["count"], json!(0));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_metadata_lookup_failure_returns_an_error() {
        let dir = temp_dir("export-meta");
        let store = dir.join(format!("source.mp4.{STORE_SUFFIX}"));
        let missing = dir.join("does-not-exist.mp4");
        let empty = dir.join("empty.mp4");
        fs::write(&empty, b"").expect("empty file");
        let valid = dir.join("valid.mp4");
        fs::write(&valid, b"non-empty-payload").expect("valid file");

        let missing_range = range_export_response(&store, &missing, "mp4", 100, 400, "Clip");
        assert!(
            missing_range.is_err(),
            "missing exported range file must return an error rather than bytes: 0"
        );
        let missing_chapters = chapters_export_response(&store, &missing, "mp4", 2);
        assert!(
            missing_chapters.is_err(),
            "missing exported chapter file must return an error rather than bytes: 0"
        );
        let empty_err = written_file_bytes(&empty);
        assert!(empty_err.is_err(), "zero-byte export must fail");
        let dir_err = written_file_bytes(&dir);
        assert!(dir_err.is_err(), "directory path export must fail");

        let ok_range = range_export_response(&store, &valid, "mp4", 100, 400, "Clip")
            .expect("valid range response");
        assert_eq!(ok_range["bytes"], json!(17));
        let ok_chapters = chapters_export_response(&store, &valid, "mp4", 2)
            .expect("valid chapters response");
        assert_eq!(ok_chapters["bytes"], json!(17));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_named_folder_holds_a_store_under_a_name_of_its_own() {
        let settings = Settings {
            store_dir: Some(PathBuf::from("/marks")),
            ..Settings::default()
        };
        let first = store_path(Path::new("/films/movie.mp4"), &settings);
        let second = store_path(Path::new("/films/other/movie.mp4"), &settings);
        assert!(first.starts_with("/marks"));
        assert!(
            first
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".bookmarks.json")),
            "{first:?} is named after the store it holds"
        );
        assert_ne!(first, second, "two media of the same name keep separate stores");
    }

    #[test]
    fn a_store_holds_no_viewer_and_no_provenance() {
        let dir = temp_dir("anonymous");
        let media = media_in(&dir, "film.mp4");
        let settings = Settings::default();
        let store_path = store_path(&media, &settings);

        let mut store = Store::default();
        store.bookmarks.push(Bookmark {
            id: 1,
            position_ms: 1200,
            label: "Opening".to_owned(),
        });
        write_store(&store_path, &store).expect("store written");

        let text = fs::read_to_string(&store_path).expect("store read");
        let document: Value = serde_json::from_str(&text).expect("store is json");
        let object = document.as_object().expect("store is an object");
        for key in ["viewer", "user", "users", "author", "created", "created_at", "source"] {
            assert!(
                !object.contains_key(key),
                "the store carries `{key}`, which names who marked the media"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_store_round_trips() {
        let dir = temp_dir("round-trip");
        let media = media_in(&dir, "film.mp4");
        let settings = Settings::default();
        let path = store_path(&media, &settings);
        let mut store = Store::default();
        store.bookmarks.push(Bookmark {
            id: 1,
            position_ms: 500,
            label: "One".to_owned(),
        });
        store.ranges.push(TimeRange {
            id: 1,
            start_ms: 100,
            end_ms: 900,
            label: "Two".to_owned(),
        });
        write_store(&path, &store).expect("store written");
        let read = read_store(&path).expect("store read");
        assert_eq!(read, store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bookmark_is_created_renamed_reordered_and_deleted() {
        let dir = temp_dir("lifecycle");
        let media = media_in(&dir, "film.mp4");
        let settings = Settings::default();

        let created = run(
            &Request::from_input(&{
                let mut value = request("add_bookmark", &media);
                value["position_ms"] = json!(4200);
                value["label"] = json!("Opening");
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("bookmark created");
        assert_eq!(created["count"], json!(1));
        assert_eq!(created["bookmarks"][0]["label"], json!("Opening"));

        let id = created["bookmarks"][0]["id"].as_u64().expect("an id");
        let renamed = run(
            &Request::from_input(&{
                let mut value = request("rename_bookmark", &media);
                value["id"] = json!(id);
                value["label"] = json!("Cold open");
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("bookmark renamed");
        assert_eq!(renamed["bookmarks"][0]["label"], json!("Cold open"));

        // A second bookmark gives the list somewhere to reorder the first to.
        run(
            &Request::from_input(&{
                let mut value = request("add_bookmark", &media);
                value["position_ms"] = json!(100);
                value["label"] = json!("Teaser");
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("bookmark created");

        let reordered = run(
            &Request::from_input(&{
                let mut value = request("reorder_bookmark", &media);
                value["id"] = json!(id);
                value["index"] = json!(1);
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("bookmark reordered");
        assert_eq!(reordered["bookmarks"][1]["id"], json!(id));
        assert_eq!(reordered["bookmarks"][0]["label"], json!("Teaser"));

        let deleted = run(
            &Request::from_input(&{
                let mut value = request("delete_bookmark", &media);
                value["id"] = json!(id);
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("bookmark deleted");
        assert_eq!(deleted["count"], json!(1));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_range_is_created_and_kept_in_span() {
        let dir = temp_dir("range");
        let media = media_in(&dir, "film.mp4");
        let settings = Settings::default();
        let created = run(
            &Request::from_input(&{
                let mut value = request("add_range", &media);
                value["start_ms"] = json!(1000);
                value["end_ms"] = json!(4000);
                value["label"] = json!("Verse");
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("range created");
        assert_eq!(created["ranges"][0]["start_ms"], json!(1000));
        assert_eq!(created["ranges"][0]["end_ms"], json!(4000));

        let refused = run(
            &Request::from_input(&{
                let mut value = request("add_range", &media);
                value["start_ms"] = json!(4000);
                value["end_ms"] = json!(1000);
                value
            })
            .expect("request"),
            &settings,
        );
        assert!(refused.is_err(), "a range that ends before it starts is refused");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn navigation_follows_the_list() {
        let dir = temp_dir("navigate");
        let media = media_in(&dir, "film.mp4");
        let settings = Settings::default();
        for (position, label) in [(1000u64, "One"), (3000, "Two"), (7000, "Three")] {
            run(
                &Request::from_input(&{
                    let mut value = request("add_bookmark", &media);
                    value["position_ms"] = json!(position);
                    value["label"] = json!(label);
                    value
                })
                .expect("request"),
                &settings,
            )
            .expect("bookmark created");
        }
        let forward = run(
            &Request::from_input(&{
                let mut value = request("navigate", &media);
                value["direction"] = json!("next");
                value["at_ms"] = json!(1000);
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("navigated");
        assert_eq!(forward["entry"]["label"], json!("Two"));

        let backward = run(
            &Request::from_input(&{
                let mut value = request("navigate", &media);
                value["direction"] = json!("previous");
                value["at_ms"] = json!(3000);
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("navigated");
        assert_eq!(backward["entry"]["label"], json!("One"));

        let past = run(
            &Request::from_input(&{
                let mut value = request("navigate", &media);
                value["direction"] = json!("next");
                value["at_ms"] = json!(9000);
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("navigated");
        assert!(past["entry"].is_null(), "there is nothing past the last mark");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn clearing_empties_the_store() {
        let dir = temp_dir("clear");
        let media = media_in(&dir, "film.mp4");
        let settings = Settings::default();
        run(
            &Request::from_input(&{
                let mut value = request("add_bookmark", &media);
                value["position_ms"] = json!(10);
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("bookmark created");
        let cleared = run(
            &Request::from_input(&request("clear", &media)).expect("request"),
            &settings,
        )
        .expect("cleared");
        assert_eq!(cleared["cleared"], json!(1));
        assert_eq!(cleared["count"], json!(0));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_label_that_names_a_user_is_refused() {
        assert!(check_label("Opening").is_ok());
        assert!(check_label("marked by shawn@host").is_err());
        assert!(check_label("").is_err());
    }

    #[test]
    fn an_unknown_field_is_refused() {
        let value = json!({"action": "list", "source": "/films/a.mp4", "viewer": "shawn"});
        let error = Request::from_input(&value).expect_err("the viewer field is refused");
        assert!(error.contains("viewer"), "{error}");
    }

    #[test]
    fn the_settings_are_read_from_the_registry() {
        let mut registry = SettingsRegistry::new();
        registry
            .set_user(
                "media_bookmarks.store_dir",
                SettingValue::Text("/marks".to_owned()),
            )
            .expect("setting");
        registry
            .set_user(
                "media_bookmarks.default_label",
                SettingValue::Text("Mark".to_owned()),
            )
            .expect("setting");
        registry
            .set_user("media_bookmarks.max_entries", SettingValue::Int(5))
            .expect("setting");
        registry
            .set_user(
                "media_bookmarks.export_container",
                SettingValue::Text("mkv".to_owned()),
            )
            .expect("setting");
        let settings = Settings::from_registry(&registry);
        assert_eq!(settings.store_dir, Some(PathBuf::from("/marks")));
        assert_eq!(settings.default_label, "Mark");
        assert_eq!(settings.max_entries, 5);
        assert_eq!(settings.export_container, "mkv");
        assert_eq!(settings.label_for(2), "Mark");
    }

    #[test]
    fn a_store_over_the_limit_is_refused() {
        let dir = temp_dir("limit");
        let media = media_in(&dir, "film.mp4");
        let settings = Settings {
            max_entries: 1,
            ..Settings::default()
        };
        run(
            &Request::from_input(&{
                let mut value = request("add_bookmark", &media);
                value["position_ms"] = json!(10);
                value
            })
            .expect("request"),
            &settings,
        )
        .expect("bookmark created");
        let refused = run(
            &Request::from_input(&{
                let mut value = request("add_bookmark", &media);
                value["position_ms"] = json!(20);
                value
            })
            .expect("request"),
            &settings,
        );
        assert!(refused.is_err(), "the limit the settings name is honoured");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn chapters_run_until_the_next_one() {
        let mut store = Store::default();
        store.bookmarks.push(Bookmark {
            id: 1,
            position_ms: 1000,
            label: "One".to_owned(),
        });
        store.bookmarks.push(Bookmark {
            id: 2,
            position_ms: 3000,
            label: "Two".to_owned(),
        });
        let chapters = store.chapters(Some(9000));
        assert_eq!(chapters.len(), 2);
        assert_eq!(chapters[0].start_ms, 1000);
        assert_eq!(chapters[1].start_ms, 3000);
    }

    #[test]
    fn metadata_sidecars_escape_what_they_reserve() {
        assert_eq!(escape_metadata("a=b;c\\d"), "a\\=b\\;c\\\\d");
    }
}
