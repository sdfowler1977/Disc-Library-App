//! Live recording chapter markers.
//!
//! A recording carries a marker journal beside its own media, so a marker
//! survives a crash exactly when the media it points at does. While a
//! recording runs the product accepts a marker, lists, renames and removes
//! them, splits the file on demand and reports its state. When the recording
//! stops, every recording container this product writes carries the markers
//! as real chapters, and a recording that has already finished can be given
//! chapters from a marker list or a journal without its original file being
//! touched.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::interchange_atoms::{self, Chapter};
use crate::recording_pause::{PauseAction, PauseController, PauseObserver, PauseState};
use crate::settings_registry::SettingsRegistry;

type R<T> = Result<T, String>;

/// The operation the CLI flag `--live-chapter-markers` and the `--serve` tool
/// of the same name dispatch to.
pub const OPERATION: &str = "live_chapter_markers";

/// The settings the live marker path reads while a recording runs, in the
/// order `status` reports them.
pub const SETTING_KEYS: [&str; 5] = [
    "recording.chapter_markers_enabled",
    "recording.chapter_default_label",
    "recording.embed_chapters_on_stop",
    "output.split_mode",
    "recording.pause_enabled",
];

/// The live recording operation each recording hotkey setting binds, and the
/// setting that binds it. The control surface reads this pair so the setting a
/// user edits and the operation the key runs cannot drift apart.
pub const HOTKEY_SETTING_KEYS: [(&str, &str); 2] = [
    ("add_chapter_marker", "recording.chapter_marker_hotkey"),
    ("split_recording", "recording.split_hotkey"),
];

/// The recording settings the marker path resolves at run time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveSettings {
    /// Whether a running recording accepts markers at all.
    pub markers_enabled: bool,
    /// The label a marker carries when it is dropped without one.
    pub default_label: String,
    /// Whether the finished file is written with its chapters.
    pub embed_on_stop: bool,
    /// How the recording output splits, which decides whether a manual split
    /// is available at all.
    pub split_mode: String,
    /// Whether recording pause is permitted by `recording.pause_enabled`.
    pub pause_enabled: bool,
}

impl Default for LiveSettings {
    fn default() -> Self {
        Self {
            markers_enabled: true,
            default_label: String::new(),
            embed_on_stop: true,
            split_mode: "none".to_owned(),
            pause_enabled: true,
        }
    }
}

impl LiveSettings {
    /// Resolve the live marker settings from a registry the caller already
    /// holds, so a persisted choice changes the behaviour of a recording that
    /// is already running.
    pub fn from_registry(registry: &SettingsRegistry) -> Self {
        Self {
            markers_enabled: registry
                .get_bool("recording.chapter_markers_enabled")
                .unwrap_or(true),
            default_label: registry
                .get_text("recording.chapter_default_label")
                .unwrap_or_default()
                .trim()
                .to_owned(),
            embed_on_stop: registry
                .get_bool("recording.embed_chapters_on_stop")
                .unwrap_or(true),
            split_mode: registry
                .get_text("output.split_mode")
                .unwrap_or_else(|_| "none".to_owned()),
            pause_enabled: registry.get_bool("recording.pause_enabled").unwrap_or(true),
        }
    }

    /// The label a marker dropped without one carries. An empty setting falls
    /// back to the marker's own position, which reads cleanly in a player.
    pub fn label_for(&self, index: usize) -> String {
        if self.default_label.is_empty() {
            format!("Chapter {}", index + 1)
        } else {
            self.default_label.clone()
        }
    }

    /// Every setting this path reads, named by the key it was resolved from,
    /// so a control surface can show an operator why a marker behaved the way
    /// it did.
    pub fn resolved(&self) -> Value {
        let mut report = Map::new();
        for key in SETTING_KEYS {
            let value = match key {
                "recording.chapter_markers_enabled" => json!(self.markers_enabled),
                "recording.chapter_default_label" => json!(self.default_label),
                "recording.embed_chapters_on_stop" => json!(self.embed_on_stop),
                "output.split_mode" => json!(self.split_mode),
                "recording.pause_enabled" => json!(self.pause_enabled),
                other => json!(other),
            };
            report.insert((*key).to_owned(), value);
        }
        Value::Object(report)
    }
}

/// Where a marker was dropped from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerSource {
    /// The Add Chapter Marker control in the capture interface.
    Button,
    /// A bound hotkey or a macro step.
    Hotkey,
    /// The JSON-RPC surface.
    Rpc,
    /// The command line.
    Cli,
}

impl MarkerSource {
    /// Every source a marker can name, in the order the product reports them.
    pub const ALL: [&'static str; 4] = ["button", "hotkey", "rpc", "cli"];

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "button" => Some(Self::Button),
            "hotkey" => Some(Self::Hotkey),
            "rpc" => Some(Self::Rpc),
            "cli" => Some(Self::Cli),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Button => "button",
            Self::Hotkey => "hotkey",
            Self::Rpc => "rpc",
            Self::Cli => "cli",
        }
    }
}

/// One chapter marker on the recording timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct Marker {
    /// The marker's identity inside its own recording.
    pub id: u64,
    /// The position on the recording timeline, in milliseconds. A span of the
    /// recording during which the recorder was paused is not part of it.
    pub at_ms: u64,
    /// The label a player shows for the chapter this marker becomes.
    pub label: String,
    /// Where the marker was dropped from.
    pub source: MarkerSource,
    /// Optional extra information about the marker.
    pub metadata: Option<BTreeMap<String, Value>>,
}

/// The fields a marker record carries, in the order it is written.
const MARKER_FIELDS: [&str; 5] = ["id", "at_ms", "label", "source", "metadata"];

impl Marker {
    /// The marker as the product reports it.
    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("id".into(), json!(self.id));
        object.insert("at_ms".into(), json!(self.at_ms));
        object.insert("label".into(), json!(self.label));
        object.insert("source".into(), json!(self.source.as_str()));
        match &self.metadata {
            Some(metadata) => {
                let mut entries = Map::new();
                for (key, value) in metadata {
                    entries.insert(key.clone(), value.clone());
                }
                object.insert("metadata".into(), Value::Object(entries));
            }
            None => {
                object.insert("metadata".into(), Value::Null);
            }
        }
        Value::Object(object)
    }

    /// Read a marker record back, refusing any field the model does not carry.
    pub fn from_value(value: &Value) -> R<Marker> {
        let object = value
            .as_object()
            .ok_or_else(|| format!("A marker must be an object, found {value}"))?;
        let mut unknown: Vec<&str> = Vec::new();
        for key in object.keys() {
            if !MARKER_FIELDS.contains(&key.as_str()) {
                unknown.push(key.as_str());
            }
        }
        if !unknown.is_empty() {
            return Err(format!(
                "A marker carries unknown field(s) {}; a marker carries {}",
                unknown.join(", "),
                MARKER_FIELDS.join(", ")
            ));
        }
        let id = object
            .get("id")
            .and_then(Value::as_u64)
            .ok_or_else(|| "A marker carries no id".to_owned())?;
        let at_ms = object
            .get("at_ms")
            .and_then(Value::as_u64)
            .ok_or_else(|| "A marker carries no at_ms".to_owned())?;
        let label = object
            .get("label")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("Marker {id} carries no label"))?
            .to_owned();
        // A marker read from a journal or supplied to an offline operation
        // carries the source it was dropped from when one is known; a list an
        // operator typed for an offline operation names none, and the command
        // line that carries it is the honest account of where it came from.
        let source = match object.get("source") {
            None | Some(Value::Null) => MarkerSource::Cli,
            Some(Value::String(text)) => MarkerSource::parse(text).ok_or_else(|| {
                format!(
                    "Marker {id} carries a source that is not one of the known sources: {}",
                    MarkerSource::ALL.join(", ")
                )
            })?,
            Some(other) => {
                return Err(format!(
                    "The source of marker {id} is {}, not a string",
                    kind_of(other)
                ))
            }
        };
        let metadata = match object.get("metadata") {
            None | Some(Value::Null) => None,
            Some(Value::Object(entries)) => Some(read_metadata(entries)?),
            Some(other) => {
                return Err(format!(
                    "The metadata of marker {id} is {}, not an object",
                    kind_of(other)
                ))
            }
        };
        Ok(Marker {
            id,
            at_ms,
            label,
            source,
            metadata,
        })
    }
}

/// The name of a JSON value's type, for an error that names what was found.
fn kind_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Read a marker's optional metadata, refusing a key that names nothing and a
/// value that is not a plain scalar.
fn read_metadata(entries: &Map<String, Value>) -> R<BTreeMap<String, Value>> {
    let mut metadata = BTreeMap::new();
    for (key, value) in entries {
        if key.trim().is_empty() {
            return Err("A marker metadata key is empty".to_owned());
        }
        match value {
            Value::String(_) | Value::Number(_) | Value::Bool(_) => {
                metadata.insert(key.clone(), value.clone());
            }
            other => {
                return Err(format!(
                    "The marker metadata key {key:?} holds {}, not a string, a number or a boolean",
                    kind_of(other)
                ))
            }
        }
    }
    Ok(metadata)
}

/// Validate the fields of a request object, refusing anything unknown.
fn check_fields(object: &Map<String, Value>, allowed: &[&str], required: &[&str]) -> R<()> {
    let mut unknown: Vec<&str> = Vec::new();
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            unknown.push(key.as_str());
        }
    }
    if !unknown.is_empty() {
        return Err(format!(
            "The request carries unknown field(s) {}; it carries {}",
            unknown.join(", "),
            allowed.join(", ")
        ));
    }
    for key in required {
        match object.get(*key) {
            None | Some(Value::Null) => return Err(format!("The request carries no {key}")),
            Some(_) => {}
        }
    }
    Ok(())
}

/// A span of a recording during which the recorder was paused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PausedSpan {
    /// Where the pause began on the recording timeline.
    pub start_ms: u64,
    /// Where the pause ended, or `None` while the recording is still paused.
    pub end_ms: Option<u64>,
}

/// One output file of a recording that was split while it ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// The file this segment was written to.
    pub path: PathBuf,
    /// Where this segment begins on the whole-recording timeline.
    pub base_ms: u64,
}

/// The crash-safe journal written beside an in-progress recording.
///
/// Every record is appended and flushed before the action that produced it
/// returns, and a record whose line was torn by a crash is dropped on read:
/// the media it points at is not there either.
pub struct MarkerJournal {
    path: PathBuf,
}

impl MarkerJournal {
    /// The journal path beside a recording, so a marker file travels with the
    /// media it describes.
    pub fn path_for(recording: &Path) -> PathBuf {
        let stem = recording
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("capture");
        let name = format!("{stem}.markers.json");
        match recording.parent() {
            Some(parent) => parent.join(name),
            None => PathBuf::from(name),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Start a journal for a recording that is beginning now. A journal that
    /// already stood there described media that has already been finalized.
    pub fn create(recording: &Path) -> R<Self> {
        let journal = Self {
            path: Self::path_for(recording),
        };
        if let Some(parent) = journal.path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        fs::write(&journal.path, b"").map_err(|e| format!("{}: {e}", journal.path.display()))?;
        Ok(journal)
    }

    /// Open the journal of a recording that is already under way.
    pub fn open(recording: &Path) -> R<Self> {
        let journal = Self {
            path: Self::path_for(recording),
        };
        if !journal.path.is_file() {
            return Err(format!(
                "{} holds no marker journal",
                journal.path.display()
            ));
        }
        Ok(journal)
    }

    /// Open a journal by its own path.
    pub fn open_path(path: &Path) -> R<Self> {
        if !path.is_file() {
            return Err(format!("{} holds no marker journal", path.display()));
        }
        Ok(Self {
            path: path.to_path_buf(),
        })
    }

    fn append(&self, record: &Value) -> R<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        let mut line = serde_json::to_string(record).map_err(|e| e.to_string())?;
        line.push('\n');
        file.write_all(line.as_bytes())
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        file.sync_all()
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        Ok(())
    }

    /// Replace the whole journal with `records`, atomically, so a rename or a
    /// removal cannot leave a half-written journal behind.
    fn rewrite(&self, records: &[Value]) -> R<()> {
        let temporary = Self::temporary_path(&self.path);
        let mut text = String::new();
        for record in records {
            text.push_str(&serde_json::to_string(record).map_err(|e| e.to_string())?);
            text.push('\n');
        }
        {
            let mut file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&temporary)
                .map_err(|e| format!("{}: {e}", temporary.display()))?;
            file.write_all(text.as_bytes())
                .map_err(|e| format!("{}: {e}", temporary.display()))?;
            file.sync_all()
                .map_err(|e| format!("{}: {e}", temporary.display()))?;
        }
        fs::rename(&temporary, &self.path).map_err(|e| format!("{}: {e}", self.path.display()))?;
        sync_directory(self.path.parent());
        Ok(())
    }

    fn temporary_path(path: &Path) -> PathBuf {
        let mut name = path.as_os_str().to_os_string();
        name.push(".tmp");
        PathBuf::from(name)
    }

    /// Append a marker record.
    pub fn append_marker(&self, marker: &Marker) -> R<()> {
        let mut object = Map::new();
        object.insert("v".into(), json!(1));
        object.insert("kind".into(), json!("marker"));
        object.insert("id".into(), json!(marker.id));
        object.insert("at_ms".into(), json!(marker.at_ms));
        object.insert("label".into(), json!(marker.label));
        object.insert("source".into(), json!(marker.source.as_str()));
        match &marker.metadata {
            Some(metadata) => {
                let mut entries = Map::new();
                for (key, value) in metadata {
                    entries.insert(key.clone(), value.clone());
                }
                object.insert("metadata".into(), Value::Object(entries));
            }
            None => {
                object.insert("metadata".into(), Value::Null);
            }
        }
        self.append(&Value::Object(object))
    }

    /// Append a pause record.
    pub fn append_pause(&self, at_ms: u64) -> R<()> {
        self.append(&json!({"v": 1, "kind": "pause", "at_ms": at_ms}))
    }

    /// Append a resume record.
    pub fn append_resume(&self, at_ms: u64) -> R<()> {
        self.append(&json!({"v": 1, "kind": "resume", "at_ms": at_ms}))
    }

    /// Append the record that closes the journal, naming how many chapters the
    /// finished media carries.
    pub fn append_final(&self, chapters: usize) -> R<()> {
        self.append(&json!({"v": 1, "kind": "final", "chapters": chapters}))
    }

    /// Read the journal back. A torn final line ends the read; a torn line in
    /// the middle of the file is an error, because nothing was rewritten after
    /// it.
    pub fn read(&self) -> R<Journal> {
        let file = File::open(&self.path).map_err(|e| format!("{}: {e}", self.path.display()))?;
        let mut journal = Journal::default();
        let reader = BufReader::new(file);
        let mut lines: Vec<String> = Vec::new();
        for line in reader.lines() {
            let line = line.map_err(|e| format!("{}: {e}", self.path.display()))?;
            if line.trim().is_empty() {
                continue;
            }
            lines.push(line);
        }
        for (index, line) in lines.iter().enumerate() {
            let last = index + 1 == lines.len();
            let record: Value = match serde_json::from_str(line) {
                Ok(record) => record,
                Err(error) => {
                    if last {
                        // A crash mid-write leaves a torn tail; the media it
                        // points at did not make it either.
                        break;
                    }
                    return Err(format!(
                        "{}: line {} is not a journal record ({error})",
                        self.path.display(),
                        index + 1
                    ));
                }
            };
            apply_journal_record(&mut journal, &record, &self.path)?;
        }
        Ok(journal)
    }
}

/// Flush a directory so a rename inside it survives a crash.
fn sync_directory(directory: Option<&Path>) {
    if let Some(directory) = directory {
        if let Ok(handle) = File::open(directory) {
            let _ = handle.sync_all();
        }
    }
}

/// Everything a journal holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Journal {
    /// The markers the recording carries.
    pub markers: Vec<Marker>,
    /// The spans of the recording during which the recorder was paused.
    pub pauses: Vec<PausedSpan>,
    /// Whether the recording this journal describes was finalized.
    pub finalized: bool,
    /// How many chapters the finalized media carries, once it is known.
    pub chapters: Option<usize>,
}

/// Fold one journal record into a journal.
fn apply_journal_record(journal: &mut Journal, record: &Value, path: &Path) -> R<()> {
    let kind = record
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{}: a journal record names no kind", path.display()))?;
    match kind {
        "marker" => {
            // The journal envelope (the version and the kind) stands around the
            // marker fields; the marker model refuses anything it does not
            // carry, so the envelope comes off before the record is parsed.
            let held = record
                .as_object()
                .ok_or_else(|| format!("{}: a journal record is not an object", path.display()))?;
            let mut marker_fields = Map::with_capacity(held.len());
            for (key, value) in held {
                if key != "v" && key != "kind" {
                    marker_fields.insert(key.clone(), value.clone());
                }
            }
            let marker = Marker::from_value(&Value::Object(marker_fields))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if journal.markers.iter().any(|held| held.id == marker.id) {
                return Err(format!(
                    "{}: marker {} is journalled twice",
                    path.display(),
                    marker.id
                ));
            }
            journal.markers.push(marker);
        }
        "pause" => {
            let at_ms = record
                .get("at_ms")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("{}: a pause record names no at_ms", path.display()))?;
            journal.pauses.push(PausedSpan {
                start_ms: at_ms,
                end_ms: None,
            });
        }
        "resume" => {
            let at_ms = record
                .get("at_ms")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("{}: a resume record names no at_ms", path.display()))?;
            match journal.pauses.last_mut() {
                Some(span) if span.end_ms.is_none() => span.end_ms = Some(at_ms),
                _ => {
                    return Err(format!(
                        "{}: a resume record at {} ms follows no pause",
                        path.display(),
                        at_ms
                    ))
                }
            }
        }
        "final" => {
            journal.finalized = true;
            journal.chapters = record
                .get("chapters")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
        }
        other => {
            return Err(format!(
                "{}: a journal record holds the unknown kind {other:?}",
                path.display()
            ))
        }
    }
    Ok(())
}

/// The live marker state of one recording, shared between the control surface
/// that drops markers and the recording worker that writes the media.
pub struct LiveMarkerSession {
    output: Option<PathBuf>,
    journal: Option<MarkerJournal>,
    recording: bool,
    /// The wall-clock instant the recording started, from which the recording
    /// timeline is measured. A marker lands where the operator dropped it in
    /// real time, so the timeline is the elapsed wall clock rather than the
    /// frame counter: on a source that produces pictures slowly the frame
    /// counter would still read zero seconds after the first marker, and two
    /// markers dropped close together would collide on the same position.
    started_at: Option<Instant>,
    /// A manual split the control surface asked for, which the worker takes on
    /// its next picture.
    split: Arc<AtomicBool>,
    /// Whether the active recording backend supports live segment rotation.
    split_supported: bool,
    paused: bool,
    pauses: Vec<PausedSpan>,
    /// Optional weak reference to the active recording's [`PauseController`].
    /// Lock ordering invariant: never lock `PauseController` while holding
    /// `LiveMarkerSession`'s mutex; always upgrade/clone the `Arc`, release
    /// `LiveMarkerSession`, and then call `recording_pause::perform_action`.
    pause_controller: Option<Weak<Mutex<PauseController>>>,
    markers: Vec<Marker>,
    next_id: u64,
    segments: Vec<Segment>,
    settings: LiveSettings,
}

/// A live marker session handed to the recording worker and the control
/// surface at once.
pub type SharedMarkers = Arc<Mutex<LiveMarkerSession>>;

impl LiveMarkerSession {
    /// Begin a session for a recording that is starting at `output`.
    pub fn start(output: PathBuf, settings: LiveSettings) -> R<SharedMarkers> {
        let journal = MarkerJournal::create(&output)?;
        let session = LiveMarkerSession {
            output: Some(output),
            journal: Some(journal),
            recording: true,
            started_at: Some(Instant::now()),
            split: Arc::new(AtomicBool::new(false)),
            split_supported: true,
            paused: false,
            pauses: Vec::new(),
            pause_controller: None,
            markers: Vec::new(),
            next_id: 1,
            segments: Vec::new(),
            settings,
        };
        Ok(Arc::new(Mutex::new(session)))
    }

    /// A session with no recording behind it, for a request that must be
    /// refused rather than answered from nothing.
    pub fn idle(settings: LiveSettings) -> SharedMarkers {
        Arc::new(Mutex::new(LiveMarkerSession {
            output: None,
            journal: None,
            recording: false,
            started_at: None,
            split: Arc::new(AtomicBool::new(false)),
            split_supported: true,
            paused: false,
            pauses: Vec::new(),
            pause_controller: None,
            markers: Vec::new(),
            next_id: 1,
            segments: Vec::new(),
            settings,
        }))
    }

    /// Upgrade the linked [`PauseController`], if one is attached and still live.
    pub fn pause_controller(&self) -> Option<Arc<Mutex<PauseController>>> {
        self.pause_controller.as_ref().and_then(Weak::upgrade)
    }

    /// The recording this session describes.
    pub fn output(&self) -> Option<&Path> {
        self.output.as_deref()
    }

    /// The journal this session writes to.
    pub fn journal(&self) -> Option<&MarkerJournal> {
        self.journal.as_ref()
    }

    /// Whether a recording is running.
    pub fn recording(&self) -> bool {
        self.recording
    }

    /// The settings this session resolves.
    pub fn settings(&self) -> &LiveSettings {
        &self.settings
    }

    pub fn set_settings(&mut self, settings: LiveSettings) {
        self.settings = settings;
    }

    /// Note the file a split opened and where it begins on the whole-recording
    /// timeline.
    pub fn begin_segment(&mut self, path: PathBuf, base_ms: u64) {
        self.segments.push(Segment { path, base_ms });
    }

    /// Whether the active recording backend can rotate segments on demand.
    pub fn split_supported(&self) -> bool {
        self.split_supported
    }

    /// Record whether the active recording backend polls [`Self::take_split`].
    pub fn set_split_supported(&mut self, supported: bool) {
        self.split_supported = supported;
    }

    /// Ask the recording worker to close the file it is writing and open the
    /// next one on its next picture.
    pub fn request_split(&self) {
        self.split.store(true, Ordering::Relaxed);
    }

    /// Take a pending split request, if one stands.
    pub fn take_split(&self) -> bool {
        self.split.swap(false, Ordering::Relaxed)
    }

    /// The wall-clock milliseconds since the recording started, whether or not
    /// a recording is running. This is the raw clock the timeline is measured
    /// from; [`LiveMarkerSession::now_ms`] subtracts the paused spans from it.
    fn wall_elapsed_ms(&self) -> u64 {
        match self.started_at {
            Some(started) => started.elapsed().as_millis().try_into().unwrap_or(u64::MAX),
            None => 0,
        }
    }

    /// The whole-recording timeline position a marker dropped now lands on.
    ///
    /// This is the wall clock since the recording started with the paused spans
    /// taken out, so the timeline stands still while a recording is paused and a
    /// marker dropped afterwards excludes the paused time, exactly as the file
    /// the worker writes does. Measuring it from the wall clock rather than from
    /// the pictures the worker has written matters on a source that produces
    /// pictures slowly: the frame counter would still read zero seconds after
    /// the first marker, and two markers dropped close together would collide on
    /// one position and the chapter index would refuse to be written.
    pub fn now_ms(&self) -> u64 {
        self.wall_elapsed_ms().saturating_sub(self.paused_ms())
    }

    /// Refuse a request when no recording is running.
    fn require_recording(&self) -> R<()> {
        if !self.recording {
            return Err("No recording is running".to_owned());
        }
        Ok(())
    }

    /// Refuse a marker while the setting that governs markers refuses it.
    fn require_enabled(&self) -> R<()> {
        self.require_recording()?;
        if !self.settings.markers_enabled {
            return Err("Chapter markers are disabled for this recording".to_owned());
        }
        Ok(())
    }

    /// Drop a marker on the recording timeline.
    pub fn add_marker(
        &mut self,
        label: Option<&str>,
        metadata: Option<&Value>,
        source: MarkerSource,
    ) -> R<Marker> {
        self.require_enabled()?;
        let text = match label {
            Some(text) => text.trim().to_owned(),
            None => self.settings.label_for(self.markers.len()),
        };
        if text.is_empty() {
            return Err("A chapter marker label is empty".to_owned());
        }
        let metadata = match metadata {
            Some(Value::Object(entries)) => Some(read_metadata(entries)?),
            Some(Value::Null) | None => None,
            Some(other) => {
                return Err(format!(
                    "The marker metadata is {}, not an object",
                    kind_of(other)
                ))
            }
        };
        interchange_atoms::validate_chapter_label(&text)?;
        let mut at_ms = self.now_ms();
        if self.markers.iter().any(|existing| existing.at_ms == at_ms) {
            if self.paused {
                return Err(format!(
                    "A chapter marker already exists at {at_ms} ms while paused; rename or remove it, or resume before adding another"
                ));
            }
            for _ in 0..5 {
                std::thread::sleep(Duration::from_millis(1));
                at_ms = self.now_ms();
                if self.markers.iter().all(|existing| existing.at_ms != at_ms) {
                    break;
                }
            }
            if self.markers.iter().any(|existing| existing.at_ms == at_ms) {
                return Err(format!("A chapter marker already exists at {at_ms} ms"));
            }
        }
        let id = self.next_id;
        let marker = Marker {
            id,
            at_ms,
            label: text,
            source,
            metadata,
        };
        if let Some(journal) = &self.journal {
            journal.append_marker(&marker)?;
        }
        self.next_id += 1;
        self.markers.push(marker.clone());
        Ok(marker)
    }

    /// Every marker the recording carries, in timeline order.
    pub fn list_markers(&self) -> R<Vec<Marker>> {
        self.require_recording()?;
        let mut markers = self.markers.clone();
        markers.sort_by_key(|marker| marker.at_ms);
        Ok(markers)
    }

    /// Relabel a marker.
    pub fn rename_marker(&mut self, id: u64, label: &str) -> R<Marker> {
        self.require_enabled()?;
        let text = label.trim();
        if text.is_empty() {
            return Err("A chapter marker label is empty".to_owned());
        }
        interchange_atoms::validate_chapter_label(text)?;
        let position = self
            .markers
            .iter()
            .position(|marker| marker.id == id)
            .ok_or_else(|| format!("The recording carries no marker {id}"))?;
        let previous = self.markers[position].label.clone();
        self.markers[position].label = text.to_owned();
        if let Err(err) = self.rewrite_journal() {
            self.markers[position].label = previous;
            return Err(err);
        }
        Ok(self.markers[position].clone())
    }

    /// Remove a marker.
    pub fn remove_marker(&mut self, id: u64) -> R<Marker> {
        self.require_enabled()?;
        let position = self
            .markers
            .iter()
            .position(|marker| marker.id == id)
            .ok_or_else(|| format!("The recording carries no marker {id}"))?;
        let removed = self.markers.remove(position);
        if let Err(err) = self.rewrite_journal() {
            self.markers.insert(position, removed);
            return Err(err);
        }
        Ok(removed)
    }

    /// Rewrite the journal so it holds exactly the markers the recording
    /// carries now, keeping the pause records that stand around them.
    fn rewrite_journal(&mut self) -> R<()> {
        let Some(journal) = &self.journal else {
            return Ok(());
        };
        let mut records: Vec<Value> = Vec::new();
        for marker in &self.markers {
            let mut object = Map::new();
            object.insert("v".into(), json!(1));
            object.insert("kind".into(), json!("marker"));
            object.insert("id".into(), json!(marker.id));
            object.insert("at_ms".into(), json!(marker.at_ms));
            object.insert("label".into(), json!(marker.label));
            object.insert("source".into(), json!(marker.source.as_str()));
            match &marker.metadata {
                Some(metadata) => {
                    let mut entries = Map::new();
                    for (key, value) in metadata {
                        entries.insert(key.clone(), value.clone());
                    }
                    object.insert("metadata".into(), Value::Object(entries));
                }
                None => {
                    object.insert("metadata".into(), Value::Null);
                }
            }
            records.push(Value::Object(object));
        }
        // Pause records are re-appended after the markers they describe, so a
        // journal read stays a faithful account of the recording.
        for span in &self.pauses {
            records.push(json!({"v": 1, "kind": "pause", "at_ms": span.start_ms}));
            if let Some(end_ms) = span.end_ms {
                records.push(json!({"v": 1, "kind": "resume", "at_ms": end_ms}));
            }
        }
        journal.rewrite(&records)
    }

    /// Pause the recording. The recording timeline stops while it is paused,
    /// so a marker dropped afterwards excludes the paused span.
    pub fn pause(&mut self) -> R<()> {
        self.require_recording()?;
        if self.paused {
            return Err("The recording is already paused".to_owned());
        }
        let at_ms = self.wall_elapsed_ms();
        if let Some(journal) = &self.journal {
            journal.append_pause(at_ms)?;
        }
        self.paused = true;
        self.pauses.push(PausedSpan {
            start_ms: at_ms,
            end_ms: None,
        });
        Ok(())
    }

    /// Resume a paused recording.
    pub fn resume(&mut self) -> R<()> {
        self.require_recording()?;
        if !self.paused {
            return Err("The recording is not paused".to_owned());
        }
        let at_ms = self.wall_elapsed_ms();
        if let Some(journal) = &self.journal {
            journal.append_resume(at_ms)?;
        }
        self.paused = false;
        if let Some(span) = self.pauses.last_mut() {
            if span.end_ms.is_none() {
                span.end_ms = Some(at_ms);
            }
        }
        Ok(())
    }

    /// Idempotently mirror a pause-state transition from the linked
    /// [`PauseController`] so the marker clock and journal stay locked to the
    /// recorded media timeline regardless of which control surface triggered
    /// pause or resume.
    pub fn sync_pause_state(&mut self, state: PauseState) -> R<()> {
        if !self.recording {
            return Ok(());
        }
        match state {
            PauseState::Paused => {
                if self.paused {
                    return Ok(());
                }
                let at_ms = self.wall_elapsed_ms();
                self.paused = true;
                self.pauses.push(PausedSpan {
                    start_ms: at_ms,
                    end_ms: None,
                });
                if let Some(journal) = &self.journal {
                    journal.append_pause(at_ms)?;
                }
                Ok(())
            }
            PauseState::Recording => {
                if !self.paused {
                    return Ok(());
                }
                let at_ms = self.wall_elapsed_ms();
                self.paused = false;
                if let Some(span) = self.pauses.last_mut() {
                    if span.end_ms.is_none() {
                        span.end_ms = Some(at_ms);
                    }
                }
                if let Some(journal) = &self.journal {
                    journal.append_resume(at_ms)?;
                }
                Ok(())
            }
        }
    }

    /// Whether the recording is paused.
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// The total time the recording spent paused.
    ///
    /// The spans hold wall-clock bounds, so an open span measures against the
    /// wall clock now rather than against [`LiveMarkerSession::now_ms`], which
    /// already has these very spans subtracted from it.
    pub fn paused_ms(&self) -> u64 {
        let wall = self.wall_elapsed_ms();
        self.pauses
            .iter()
            .map(|span| span.end_ms.unwrap_or(wall).saturating_sub(span.start_ms))
            .sum()
    }

    /// The chapters the finished file of one segment carries: the markers that
    /// fall inside it, rebased onto the file's own timeline.
    pub fn chapters_for(&self, base_ms: u64, duration_ms: u64) -> R<Vec<Chapter>> {
        self.chapters_for_range(base_ms, base_ms.saturating_add(duration_ms), true)
    }

    /// The chapters that fall inside `[base_ms, end_ms]` (when `inclusive_end`
    /// is true, for the final segment) or `[base_ms, end_ms)` (when false, for
    /// a rotated segment whose successor starts at `end_ms`), rebased onto the
    /// segment's timeline.
    pub fn chapters_for_range(
        &self,
        base_ms: u64,
        end_ms: u64,
        inclusive_end: bool,
    ) -> R<Vec<Chapter>> {
        let mut held: Vec<(u64, u64, String)> = self
            .markers
            .iter()
            .filter(|marker| {
                marker.at_ms >= base_ms
                    && if inclusive_end {
                        marker.at_ms <= end_ms
                    } else {
                        marker.at_ms < end_ms
                    }
            })
            .map(|marker| {
                (
                    marker.at_ms.saturating_sub(base_ms),
                    marker.id,
                    marker.label.clone(),
                )
            })
            .collect();
        held.sort_by_key(|(at_ms, id, _)| (*at_ms, *id));
        let mut chapters: Vec<Chapter> = Vec::with_capacity(held.len());
        for (at_ms, _, label) in held {
            if let Some(last) = chapters.last_mut() {
                if last.start_ms == at_ms {
                    last.label = label;
                    continue;
                }
            }
            chapters.push(Chapter {
                start_ms: at_ms,
                label,
            });
        }
        interchange_atoms::validate_chapters(&chapters)?;
        Ok(chapters)
    }

    /// Close the recording: the journal is finished and the session stops
    /// accepting live actions.
    pub fn stop(&mut self, chapters: usize) -> R<()> {
        if let Some(journal) = &self.journal {
            journal.append_final(chapters)?;
        }
        self.recording = false;
        self.paused = false;
        Ok(())
    }

    /// Mark the recording stopped without appending a final journal record,
    /// leaving an unfinished journal available for recovery when stop or
    /// chapter embedding fails.
    pub fn mark_stopped(&mut self) {
        self.recording = false;
        self.paused = false;
    }

    /// The state of the live recording, as the control surface reports it.
    pub fn status(&self) -> Value {
        let markers: Vec<Value> = self.markers.iter().map(Marker::to_json).collect();
        let pauses: Vec<Value> = self
            .pauses
            .iter()
            .map(|span| {
                json!({
                    "start_ms": span.start_ms,
                    "end_ms": span.end_ms,
                })
            })
            .collect();
        let segments: Vec<Value> = self
            .segments
            .iter()
            .map(|segment| {
                json!({
                    "path": segment.path.display().to_string(),
                    "base_ms": segment.base_ms,
                })
            })
            .collect();
        json!({
            "recording": self.recording,
            "paused": self.paused,
            "output": self.output.as_ref().map(|path| path.display().to_string()),
            "journal": self.journal().map(|journal| journal.path().display().to_string()),
            "timeline_ms": self.now_ms(),
            "paused_ms": self.paused_ms(),
            "marker_count": self.markers.len(),
            "markers": markers,
            "pauses": pauses,
            "segments": segments,
            "settings": self.settings.resolved(),
        })
    }
}

/// The recording whose markers the running process serves, so a control
/// surface and a command line reach the same session.
static CURRENT: Mutex<Option<SharedMarkers>> = Mutex::new(None);

/// Make `session` the recording this process serves live actions for.
pub fn register(session: SharedMarkers) {
    if let Ok(mut held) = CURRENT.lock() {
        *held = Some(session);
    }
}

/// The recording this process serves live actions for, if any.
pub fn current() -> Option<SharedMarkers> {
    CURRENT.lock().ok().and_then(|held| held.clone())
}

/// Stop serving live actions.
pub fn clear() {
    if let Ok(mut held) = CURRENT.lock() {
        *held = None;
    }
}

/// Stop serving live actions only if `session` is still the active session.
pub fn clear_if_same(session: &SharedMarkers) {
    if let Ok(mut held) = CURRENT.lock() {
        if held
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, session))
        {
            *held = None;
        }
    }
}

/// Bind a live marker session to the recording's [`PauseController`] so pause
/// and resume transitions initiated from either `recording_pause` or
/// `live_chapter_markers` keep both timelines, states, and journals in sync.
pub fn attach_pause_controller(session: &SharedMarkers, controller: &Arc<Mutex<PauseController>>) {
    let weak_session = Arc::downgrade(session);
    let observer: PauseObserver = Arc::new(move |state| {
        let Some(live) = weak_session.upgrade() else {
            return false;
        };
        let keep = match live.lock() {
            Ok(mut held) => {
                if !held.recording() {
                    false
                } else {
                    let _ = held.sync_pause_state(state);
                    true
                }
            }
            Err(_) => false,
        };
        keep
    });
    // Strict lock hierarchy: acquire PauseController first, release it, then
    // acquire LiveMarkerSession.
    let initial_state = {
        let Ok(mut guard) = controller.lock() else {
            return;
        };
        guard.add_observer(observer);
        if guard.is_paused() {
            Some(PauseState::Paused)
        } else {
            None
        }
    };
    if let Ok(mut held) = session.lock() {
        held.pause_controller = Some(Arc::downgrade(controller));
        if let Some(state) = initial_state {
            let _ = held.sync_pause_state(state);
        }
    }
}

/// RAII guard for a live marker session whose media writer does not own its
/// own [`Drop`] cleanup (such as Windows Media Foundation capture sinks).
///
/// Dropping the guard before [`Self::finalize`] consumes it — for example on an
/// early `?` error return — marks the session stopped, leaves its unfinished
/// journal on disk for recovery, and clears the process-global active slot when
/// this session is still registered.
pub struct LiveSessionGuard {
    session: Option<SharedMarkers>,
}

impl LiveSessionGuard {
    pub fn new(session: SharedMarkers) -> Self {
        Self {
            session: Some(session),
        }
    }

    /// Embed chapters, finalize the journal, clear `CURRENT`, and disarm the guard.
    pub fn finalize(mut self, output: &Path) -> R<usize> {
        match self.session.take() {
            Some(session) => finalize_recording(&session, output),
            None => Ok(0),
        }
    }

    fn cleanup(&mut self) {
        if let Some(session) = self.session.take() {
            if let Ok(mut held) = session.lock() {
                held.mark_stopped();
            }
            clear_if_same(&session);
        }
    }
}

impl Drop for LiveSessionGuard {
    fn drop(&mut self) {
        self.cleanup();
    }
}

/// The recording containers a finished recording can carry chapters in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    /// An ISO base media file: standard, hybrid or fragmented MP4.
    IsoMp4,
    /// QuickTime container.
    QuickTime,
    /// EBML Matroska.
    Matroska,
    /// MPEG-2 transport stream, which carries no chapter index.
    MpegTs,
    /// FLV container, which carries no chapter index.
    Flv,
}

impl Container {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::IsoMp4 => "mp4",
            Self::QuickTime => "mov",
            Self::Matroska => "mkv",
            Self::MpegTs => "ts",
            Self::Flv => "flv",
        }
    }

    /// Whether a container can carry a chapter index at all.
    pub fn carries_chapters(self) -> bool {
        matches!(self, Self::IsoMp4 | Self::QuickTime | Self::Matroska)
    }
}

/// Read the first bytes of a recording and name its container without loading
/// the whole file into memory.
pub fn container_of(path: &Path) -> R<Container> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    container_of_file(&mut file)
}

fn container_of_file(file: &mut File) -> R<Container> {
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut header = [0u8; 16];
    let mut read_total = 0;
    while read_total < header.len() {
        let n = file
            .read(&mut header[read_total..])
            .map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        read_total += n;
    }
    container_of_path(&header[..read_total])
}

/// How long the media of a finished recording runs, in milliseconds, reading
/// only container metadata boxes/elements instead of buffering the full file.
pub fn media_duration_ms(path: &Path) -> R<u64> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    match container_of_file(&mut file)? {
        Container::Matroska => matroska_duration_ms_file(&mut file, file_len),
        Container::IsoMp4 | Container::QuickTime => iso_duration_ms_file(&mut file, file_len),
        other => Err(format!(
            "The {} container of {} carries no duration a marker can be measured against",
            other.as_str(),
            path.display()
        )),
    }
}

/// Read one ISO box header `(header_len, box_size, tag)` from `file` at `at`.
fn iso_box_file(file: &mut File, at: u64, limit: u64) -> R<(u64, u64, [u8; 4])> {
    if at + 8 > limit {
        return Err("The file ends inside a box header".to_owned());
    }
    file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
    let mut head = [0u8; 8];
    file.read_exact(&mut head).map_err(|e| e.to_string())?;
    let declared = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
    let tag = [head[4], head[5], head[6], head[7]];
    match declared {
        0 => Ok((8, limit - at, tag)),
        1 => {
            if at + 16 > limit {
                return Err("The file ends inside a wide box header".to_owned());
            }
            let mut wide = [0u8; 8];
            file.read_exact(&mut wide).map_err(|e| e.to_string())?;
            let size = u64::from_be_bytes(wide);
            if size < 16 {
                return Err("An ISO wide box claims a size smaller than its header".to_owned());
            }
            Ok((16, size, tag))
        }
        size => {
            let size = u64::from(size);
            if size < 8 {
                return Err("An ISO box claims a size smaller than its header".to_owned());
            }
            Ok((8, size, tag))
        }
    }
}

/// Clear private identifiers emitted by the platform muxer in a newly
/// recorded file. Equal-sized padding preserves all media and chunk offsets.
/// Imported inputs still go through the strict provenance checks unchanged.
#[cfg(windows)]
pub fn clear_recording_identifiers(path: &Path) -> R<()> {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut at = 0;
    while at < len {
        let (header, size, tag) = iso_box_file(&mut file, at, len)?;
        if size > len - at {
            return Err("A recording box extends past end of file".to_owned());
        }
        if &tag == b"uuid" {
            // The header reader leaves the cursor at the payload. Clear the
            // identifier and its data before changing the box type.
            std::io::copy(&mut std::io::repeat(0).take(size - header), &mut file)
                .map_err(|e| e.to_string())?;
            file.seek(SeekFrom::Start(at + 4))
                .map_err(|e| e.to_string())?;
            file.write_all(b"free").map_err(|e| e.to_string())?;
        }
        at += size;
    }
    Ok(())
}

/// Find the first child box tagged `wanted` inside `[start, end)` of `file`,
/// returning `(box_start, payload_start, payload_end)`.
fn find_box_file(
    file: &mut File,
    start: u64,
    end: u64,
    wanted: &[u8; 4],
) -> R<Option<(u64, u64, u64)>> {
    let mut position = start;
    while position + 8 <= end {
        let (header, size, tag) = iso_box_file(file, position, end)?;
        let box_end = position
            .checked_add(size)
            .ok_or_else(|| "An ISO box size overflows the file offset".to_owned())?;
        if box_end > end {
            return Err("An ISO box extends past the end of its parent".to_owned());
        }
        if &tag == wanted {
            return Ok(Some((position, position + header, box_end)));
        }
        position = box_end;
    }
    Ok(None)
}

fn read_exact_range(file: &mut File, start: u64, len: usize) -> R<Vec<u8>> {
    file.seek(SeekFrom::Start(start))
        .map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

/// Read one ISO box header `(header_len, box_size, tag)` from `file` at `at`,
/// returning `Ok(None)` cleanly if the file ends inside a torn trailing box
/// header or carries an invalid trailing size.
fn iso_box_file_tolerant(file: &mut File, at: u64, limit: u64) -> R<Option<(u64, u64, [u8; 4])>> {
    if at + 8 > limit {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
    let mut head = [0u8; 8];
    file.read_exact(&mut head).map_err(|e| e.to_string())?;
    let declared = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
    let tag = [head[4], head[5], head[6], head[7]];
    match declared {
        0 => Ok(Some((8, limit - at, tag))),
        1 => {
            if at + 16 > limit {
                return Ok(None);
            }
            let mut wide = [0u8; 8];
            file.read_exact(&mut wide).map_err(|e| e.to_string())?;
            let size = u64::from_be_bytes(wide);
            if size < 16 {
                return Ok(None);
            }
            Ok(Some((16, size, tag)))
        }
        size => {
            let size = u64::from(size);
            if size < 8 {
                return Ok(None);
            }
            Ok(Some((8, size, tag)))
        }
    }
}

struct IsoTrafRun {
    data_offset: Option<i32>,
    samples: Vec<(u32, u32)>,
}

struct IsoTrafInfo {
    track_id: u32,
    base_data_offset: Option<u64>,
    default_base_is_moof: bool,
    tfdt_base: Option<u64>,
    runs: Vec<IsoTrafRun>,
}

fn parse_iso_moof_trafs(
    moof_body: &[u8],
    trex_defaults: &BTreeMap<u32, (u32, u32)>,
) -> Vec<IsoTrafInfo> {
    let mut out = Vec::new();
    for (tag, _, traf_start, traf_end) in child_boxes(moof_body, 0, moof_body.len()) {
        if &tag != b"traf" {
            continue;
        }
        let mut track_id = 0u32;
        let mut base_data_offset: Option<u64> = None;
        let mut default_base_is_moof = false;
        let mut default_duration: Option<u32> = None;
        let mut default_size: Option<u32> = None;
        let mut tfdt_base: Option<u64> = None;
        let mut raw_truns: Vec<(usize, usize)> = Vec::new();

        for (ctag, _, cstart, cend) in child_boxes(moof_body, traf_start, traf_end) {
            let body = &moof_body[cstart..cend];
            match &ctag {
                b"tfhd" if body.len() >= 8 => {
                    let flags = u32::from_be_bytes([0, body[1], body[2], body[3]]);
                    default_base_is_moof = (flags & 0x02_0000) != 0;
                    if let Ok(tid) = read_u32(body, 4) {
                        track_id = tid;
                    }
                    let mut at = 8usize;
                    if (flags & 0x01) != 0 {
                        if let Ok(v) = read_u64(body, at) {
                            base_data_offset = Some(v);
                        }
                        at += 8;
                    }
                    if (flags & 0x02) != 0 {
                        at += 4;
                    }
                    if (flags & 0x08) != 0 {
                        if let Ok(v) = read_u32(body, at) {
                            default_duration = Some(v);
                        }
                        at += 4;
                    }
                    if (flags & 0x10) != 0 {
                        if let Ok(v) = read_u32(body, at) {
                            default_size = Some(v);
                        }
                    }
                }
                b"tfdt" if body.len() >= 8 => {
                    let version = body[0];
                    if version == 1 {
                        if let Ok(v) = read_u64(body, 4) {
                            tfdt_base = Some(v);
                        }
                    } else if let Ok(v) = read_u32(body, 4) {
                        tfdt_base = Some(u64::from(v));
                    }
                }
                b"trun" => {
                    raw_truns.push((cstart, cend));
                }
                _ => {}
            }
        }

        let (trex_dur, trex_size) = trex_defaults.get(&track_id).copied().unwrap_or((0, 0));
        let eff_dur = default_duration.unwrap_or(trex_dur);
        let eff_size = default_size.unwrap_or(trex_size);
        let mut runs = Vec::with_capacity(raw_truns.len());

        for (rstart, rend) in raw_truns {
            let body = &moof_body[rstart..rend];
            if body.len() < 8 {
                continue;
            }
            let flags = u32::from_be_bytes([0, body[1], body[2], body[3]]);
            let Ok(sample_count) = read_u32(body, 4) else {
                continue;
            };
            let mut at = 8usize;
            let data_offset = if (flags & 0x01) != 0 {
                let Ok(raw) = read_u32(body, at) else {
                    continue;
                };
                at += 4;
                Some(raw as i32)
            } else {
                None
            };
            if (flags & 0x04) != 0 {
                at += 4;
            }
            let mut samples = Vec::with_capacity((sample_count as usize).min(4096));
            for _ in 0..sample_count {
                let dur = if (flags & 0x100) != 0 {
                    let Ok(v) = read_u32(body, at) else {
                        break;
                    };
                    at += 4;
                    v
                } else {
                    eff_dur
                };
                let sz = if (flags & 0x200) != 0 {
                    let Ok(v) = read_u32(body, at) else {
                        break;
                    };
                    at += 4;
                    v
                } else {
                    eff_size
                };
                if (flags & 0x400) != 0 {
                    if at + 4 > body.len() {
                        break;
                    }
                    at += 4;
                }
                if (flags & 0x800) != 0 {
                    if at + 4 > body.len() {
                        break;
                    }
                    at += 4;
                }
                samples.push((dur, sz));
            }
            runs.push(IsoTrafRun {
                data_offset,
                samples,
            });
        }
        out.push(IsoTrafInfo {
            track_id,
            base_data_offset,
            default_base_is_moof,
            tfdt_base,
            runs,
        });
    }
    out
}

/// Compute surviving media duration in milliseconds across `moof`/`mdat`
/// fragments of an unfinalized `hybrid_mp4` or `fmp4` file, tolerating a torn
/// trailing fragment at EOF without loading media payloads into memory.
fn iso_fragmented_duration_ms(
    file: &mut File,
    file_len: u64,
    moov_start: u64,
    moov_end: u64,
) -> R<u64> {
    let moov_len = usize::try_from(moov_end - moov_start)
        .map_err(|_| "The moov box is too large to read".to_owned())?;
    let moov_body = read_exact_range(file, moov_start, moov_len)?;

    let mut track_timescales: BTreeMap<u32, u32> = BTreeMap::new();
    let mut trex_defaults: BTreeMap<u32, (u32, u32)> = BTreeMap::new();

    for (tag, _, child_start, child_end) in child_boxes(&moov_body, 0, moov_body.len()) {
        if &tag == b"trak" {
            let mut track_id: Option<u32> = None;
            let mut timescale: Option<u32> = None;
            if let Some((_, tkhd_s, tkhd_e)) = find_box(&moov_body, child_start, child_end, b"tkhd")
            {
                let tkhd = &moov_body[tkhd_s..tkhd_e];
                if !tkhd.is_empty() {
                    let offset = if tkhd[0] == 1 { 20 } else { 12 };
                    if let Ok(tid) = read_u32(tkhd, offset) {
                        track_id = Some(tid);
                    }
                }
            }
            if let Some((_, mdia_s, mdia_e)) = find_box(&moov_body, child_start, child_end, b"mdia")
            {
                if let Some((_, mdhd_s, mdhd_e)) = find_box(&moov_body, mdia_s, mdia_e, b"mdhd") {
                    let mdhd = &moov_body[mdhd_s..mdhd_e];
                    if !mdhd.is_empty() {
                        let offset = if mdhd[0] == 1 { 20 } else { 12 };
                        if let Ok(ts) = read_u32(mdhd, offset) {
                            if ts > 0 {
                                timescale = Some(ts);
                            }
                        }
                    }
                }
            }
            if let (Some(tid), Some(ts)) = (track_id, timescale) {
                track_timescales.insert(tid, ts);
            }
        } else if &tag == b"mvex" {
            for (mtag, _, ts, te) in child_boxes(&moov_body, child_start, child_end) {
                if &mtag == b"trex" && te - ts >= 20 {
                    let body = &moov_body[ts..te];
                    if let (Ok(tid), Ok(dur), Ok(sz)) =
                        (read_u32(body, 4), read_u32(body, 12), read_u32(body, 16))
                    {
                        trex_defaults.insert(tid, (dur, sz));
                    }
                }
            }
        }
    }

    let mut track_end_ticks: BTreeMap<u32, u64> = BTreeMap::new();
    let mut pending_moof: Option<(u64, Vec<IsoTrafInfo>)> = None;
    let mut pos = 0u64;
    while pos + 8 <= file_len {
        let Some((header, size, tag)) = iso_box_file_tolerant(file, pos, file_len)? else {
            break;
        };
        let Some(box_end) = pos.checked_add(size) else {
            break;
        };
        let cut = box_end > file_len;
        match &tag {
            b"moof" => {
                if cut {
                    break;
                }
                let body_len = usize::try_from(size - header)
                    .map_err(|_| "A moof box is too large to read".to_owned())?;
                let moof_body = read_exact_range(file, pos + header, body_len)?;
                pending_moof = Some((pos, parse_iso_moof_trafs(&moof_body, &trex_defaults)));
            }
            b"mdat" => {
                if let Some((moof_start, trafs)) = pending_moof.take() {
                    let mdat_payload_start = pos + header;
                    let available_end = box_end.min(file_len);
                    for traf in trafs {
                        let mut sample_cursor =
                            traf.base_data_offset
                                .unwrap_or(if traf.default_base_is_moof {
                                    moof_start
                                } else {
                                    mdat_payload_start
                                });
                        let mut surviving_ticks = 0u64;
                        let mut surviving_samples = 0usize;
                        for run in traf.runs {
                            if let Some(offset) = run.data_offset {
                                let base = traf.base_data_offset.unwrap_or(moof_start);
                                sample_cursor =
                                    (i128::from(base) + i128::from(offset)).max(0) as u64;
                            }
                            for (dur, sz) in run.samples {
                                let Some(sample_end) = sample_cursor.checked_add(u64::from(sz))
                                else {
                                    break;
                                };
                                if sample_end > available_end {
                                    break;
                                }
                                sample_cursor = sample_end;
                                surviving_ticks = surviving_ticks.saturating_add(u64::from(dur));
                                surviving_samples += 1;
                            }
                        }
                        if surviving_samples > 0 {
                            let entry = track_end_ticks.entry(traf.track_id).or_insert(0);
                            let start_ticks = traf.tfdt_base.map_or(*entry, |b| b.max(*entry));
                            *entry = start_ticks.saturating_add(surviving_ticks);
                        }
                    }
                }
            }
            _ => {}
        }
        if cut {
            break;
        }
        pos = box_end;
    }

    let mut max_ms = 0u64;
    for (track_id, ticks) in track_end_ticks {
        if let Some(&timescale) = track_timescales.get(&track_id) {
            let scale = u128::from(timescale);
            if scale > 0 {
                let ms = (u128::from(ticks) * 1_000 + scale / 2) / scale;
                max_ms = max_ms.max(u64::try_from(ms).unwrap_or(u64::MAX));
            }
        }
    }
    Ok(max_ms)
}

/// Read the duration of an ISO base media file from its `mvhd` box via seeking,
/// falling back to surviving `moof`/`mdat` fragment durations when `mvhd`
/// carries a zero placeholder (unfinalized `hybrid_mp4` or `fmp4`).
fn iso_duration_ms_file(file: &mut File, file_len: u64) -> R<u64> {
    let mut moov_loc: Option<(u64, u64)> = None;
    let mut pos = 0u64;
    while pos + 8 <= file_len {
        let Some((header, size, tag)) = iso_box_file_tolerant(file, pos, file_len)? else {
            break;
        };
        let Some(box_end) = pos.checked_add(size) else {
            break;
        };
        if box_end > file_len {
            break;
        }
        if &tag == b"moov" {
            moov_loc = Some((pos + header, box_end));
            break;
        }
        pos = box_end;
    }
    let (moov_start, moov_end) =
        moov_loc.ok_or_else(|| "The recording carries no moov box".to_owned())?;
    let (_, mvhd_start, mvhd_end) = find_box_file(file, moov_start, moov_end, b"mvhd")?
        .ok_or_else(|| "The recording carries no mvhd box".to_owned())?;
    let mvhd_len = usize::try_from(mvhd_end - mvhd_start)
        .map_err(|_| "The mvhd box is too large to read".to_owned())?;
    let bytes = read_exact_range(file, mvhd_start, mvhd_len)?;
    if bytes.is_empty() {
        return Err("The mvhd box is empty".to_owned());
    }
    let version = bytes[0];
    let (timescale, duration) = if version == 1 {
        (u64::from(read_u32(&bytes, 20)?), read_u64(&bytes, 24)?)
    } else {
        (
            u64::from(read_u32(&bytes, 12)?),
            u64::from(read_u32(&bytes, 16)?),
        )
    };
    if timescale == 0 {
        return Err("The mvhd box carries a zero timescale".to_owned());
    }
    let mvhd_ms =
        u64::try_from((u128::from(duration) * 1_000) / u128::from(timescale)).unwrap_or(u64::MAX);
    if mvhd_ms > 0 {
        return Ok(mvhd_ms);
    }
    iso_fragmented_duration_ms(file, file_len, moov_start, moov_end)
}

/// Read one EBML element header `(id, id_len, size, size_len)` from `file` at `at`.
fn ebml_read_header_file(
    file: &mut File,
    at: u64,
    limit: u64,
) -> R<(u32, usize, Option<u64>, usize)> {
    if at >= limit {
        return Err("The file ends inside an EBML element header".to_owned());
    }
    file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
    let to_read = (limit - at).min(12) as usize;
    let mut head = [0u8; 12];
    file.read_exact(&mut head[..to_read])
        .map_err(|e| e.to_string())?;
    let slice = &head[..to_read];
    let (id, id_len) = ebml_read_id(slice, 0)?;
    let (size, size_len) = ebml_read_size(slice, id_len)?;
    Ok((id, id_len, size, size_len))
}

struct MatroskaInfoMeta {
    timestamp_scale_ns: u64,
    duration_ticks: Option<f64>,
    duration_ms: Option<u64>,
    duration_val_rel: Option<(usize, usize)>,
}

/// Parse Matroska `Info` payload metadata, honoring 4-byte (`f32`) and 8-byte
/// (`f64`) durations as well as `TimestampScale`, and returning the exact byte
/// span of the `Duration` value inside `info_body` when present.
fn parse_matroska_info(info_body: &[u8]) -> R<MatroskaInfoMeta> {
    let mut inner = 0;
    let mut timestamp_scale_ns: u64 = 1_000_000;
    let mut duration_ticks: Option<f64> = None;
    let mut duration_val_rel: Option<(usize, usize)> = None;
    while inner < info_body.len() {
        let (inner_id, inner_id_len) = ebml_read_id(info_body, inner)?;
        let (inner_size, inner_size_len) = ebml_read_size(info_body, inner + inner_id_len)?;
        let inner_body = inner + inner_id_len + inner_size_len;
        let inner_end = match inner_size {
            Some(size) => {
                let size = usize::try_from(size)
                    .map_err(|_| "A Matroska Info element size overflows memory".to_owned())?;
                inner_body
                    .checked_add(size)
                    .ok_or_else(|| "A Matroska Info element overflows bounds".to_owned())?
            }
            None => info_body.len(),
        };
        if inner_end > info_body.len() {
            return Err("The Matroska Info element is truncated".to_owned());
        }
        match inner_id {
            0x2A_D7_B1 => {
                let scale = ebml_uint(info_body, inner_body, inner_end)?;
                if scale == 0 {
                    return Err("The Matroska TimestampScale is zero".to_owned());
                }
                timestamp_scale_ns = scale;
            }
            0x44_89 => {
                let raw = &info_body[inner_body..inner_end];
                let value = match raw.len() {
                    4 => f64::from(f32::from_bits(u32::from_be_bytes([
                        raw[0], raw[1], raw[2], raw[3],
                    ]))),
                    8 => f64::from_bits(u64::from_be_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ])),
                    other => {
                        return Err(format!(
                            "The Matroska duration is {other} bytes wide, not 4 or 8"
                        ))
                    }
                };
                if !value.is_finite() {
                    return Err("The Matroska duration is not finite".to_owned());
                }
                duration_ticks = Some(value);
                duration_val_rel = Some((inner_body, raw.len()));
            }
            _ => {}
        }
        if inner_size.is_none() {
            break;
        }
        inner = inner_end;
    }
    let duration_ms = match duration_ticks {
        Some(ticks) => {
            let ms = (ticks.max(0.0) * (timestamp_scale_ns as f64)) / 1_000_000.0;
            if !ms.is_finite() {
                return Err("The scaled Matroska duration is not finite".to_owned());
            }
            Some(ms.round() as u64)
        }
        None => None,
    };
    Ok(MatroskaInfoMeta {
        timestamp_scale_ns,
        duration_ticks,
        duration_ms,
        duration_val_rel,
    })
}

/// Parse per-track `DefaultDuration` (`0x23E383`, in nanoseconds) keyed by
/// `TrackNumber` (`0xD7`) from a Matroska `Tracks` payload.
fn parse_matroska_track_default_durations(tracks_body: &[u8]) -> BTreeMap<u64, u64> {
    let mut out = BTreeMap::new();
    let mut cursor = 0usize;
    while cursor < tracks_body.len() {
        let Ok((id, id_len)) = ebml_read_id(tracks_body, cursor) else {
            break;
        };
        let Ok((size, size_len)) = ebml_read_size(tracks_body, cursor + id_len) else {
            break;
        };
        let body = cursor + id_len + size_len;
        let Some(elem_end) = (match size {
            Some(sz) => usize::try_from(sz).ok().and_then(|s| body.checked_add(s)),
            None => Some(tracks_body.len()),
        }) else {
            break;
        };
        if elem_end > tracks_body.len() {
            break;
        }
        if id == 0xAE {
            let mut track_num: Option<u64> = None;
            let mut default_dur_ns: Option<u64> = None;
            let mut inner = body;
            while inner < elem_end {
                let Ok((cid, cid_len)) = ebml_read_id(tracks_body, inner) else {
                    break;
                };
                let Ok((csz, csz_len)) = ebml_read_size(tracks_body, inner + cid_len) else {
                    break;
                };
                let cbody = inner + cid_len + csz_len;
                let Some(cend) = (match csz {
                    Some(sz) => usize::try_from(sz).ok().and_then(|s| cbody.checked_add(s)),
                    None => Some(elem_end),
                }) else {
                    break;
                };
                if cend > elem_end {
                    break;
                }
                if cid == 0xD7 {
                    if let Ok(n) = ebml_uint(tracks_body, cbody, cend) {
                        track_num = Some(n);
                    }
                } else if cid == 0x23_E383 {
                    if let Ok(ns) = ebml_uint(tracks_body, cbody, cend) {
                        default_dur_ns = Some(ns);
                    }
                }
                if csz.is_none() {
                    break;
                }
                inner = cend;
            }
            if let (Some(num), Some(dur)) = (track_num, default_dur_ns) {
                out.insert(num, dur);
            }
        }
        if size.is_none() {
            break;
        }
        cursor = elem_end;
    }
    out
}

/// Read `(track_num, relative_timestamp_i16)` from the opening bytes of a
/// Matroska `SimpleBlock` (`0xA3`) or `Block` (`0xA1`) element without reading
/// the frame payload.
fn read_matroska_block_header(file: &mut File, body: u64, body_end: u64) -> R<Option<(u64, i16)>> {
    let available = body_end.saturating_sub(body);
    if available < 4 {
        return Ok(None);
    }
    let to_read = available.min(12) as usize;
    let head = read_exact_range(file, body, to_read)?;
    let Ok((track_num, vint_len)) = ebml_read_vint(&head, 0) else {
        return Ok(None);
    };
    if vint_len + 2 > head.len() {
        return Ok(None);
    }
    let rel_ts = i16::from_be_bytes([head[vint_len], head[vint_len + 1]]);
    Ok(Some((track_num, rel_ts)))
}

struct MatroskaInspection {
    segment_size_pos: u64,
    segment_size_len: usize,
    segment_size_unknown: bool,
    segment_start: u64,
    last_complete_end: u64,
    has_torn_tail: bool,
    info_range: Option<(u64, u64, u64)>,
    info_meta: Option<MatroskaInfoMeta>,
    seek_head_ranges: Vec<(u64, u64, u64)>,
    cues_ranges: Vec<(u64, u64, u64)>,
    cluster_count: usize,
    block_count: usize,
    scanned_duration_ms: u64,
}

/// Stream-inspect a Matroska recording: reads `Info`, `Tracks`, `SeekHead` and
/// `Cues` ranges, tolerates a torn trailing element at EOF, and when
/// `Info.Duration` is missing or zero scans surviving `Cluster` timestamps and
/// `SimpleBlock`/`BlockGroup` headers via seeking (O(1) memory).
fn inspect_matroska_file(file: &mut File, file_len: u64) -> R<MatroskaInspection> {
    let (_, hdr_id_len, hdr_size, hdr_size_len) = ebml_read_header_file(file, 0, file_len)?;
    let segment_pos = (hdr_id_len + hdr_size_len) as u64 + hdr_size.unwrap_or(0);
    let (_, seg_id_len, seg_size, seg_size_len) =
        ebml_read_header_file(file, segment_pos, file_len)?;
    let segment_size_pos = segment_pos + seg_id_len as u64;
    let segment_start = segment_size_pos + seg_size_len as u64;
    let segment_size_unknown = seg_size.is_none();
    let limit = match seg_size {
        Some(size) => segment_start
            .checked_add(size)
            .ok_or_else(|| "The Matroska Segment size overflows file offset".to_owned())?
            .min(file_len),
        None => file_len,
    };

    let mut info_range: Option<(u64, u64, u64)> = None;
    let mut info_meta: Option<MatroskaInfoMeta> = None;
    let mut track_default_ns: BTreeMap<u64, u64> = BTreeMap::new();
    let mut seek_head_ranges: Vec<(u64, u64, u64)> = Vec::new();
    let mut cues_ranges: Vec<(u64, u64, u64)> = Vec::new();
    let mut cluster_count = 0usize;
    let mut block_count = 0usize;
    let mut max_end_ns = 0u128;
    let mut last_complete_end = segment_start;
    let mut has_torn_tail = false;

    let mut cursor = segment_start;
    while cursor < limit {
        let Ok((id, id_len, size, size_len)) = ebml_read_header_file(file, cursor, limit) else {
            has_torn_tail = true;
            break;
        };
        let body = cursor + (id_len + size_len) as u64;
        let elem_end = match size {
            Some(sz) => {
                let Some(end) = body.checked_add(sz) else {
                    has_torn_tail = true;
                    break;
                };
                if end > limit {
                    has_torn_tail = true;
                    break;
                }
                end
            }
            None => limit,
        };
        match id {
            0x15_49_A966 => {
                let info_len = usize::try_from(elem_end - body)
                    .map_err(|_| "The Matroska Info element is too large".to_owned())?;
                let info_body = read_exact_range(file, body, info_len)?;
                info_meta = Some(parse_matroska_info(&info_body)?);
                info_range = Some((cursor, body, elem_end));
            }
            0x16_54_AE6B => {
                if elem_end - body <= 1_048_576 {
                    let tracks_body = read_exact_range(file, body, (elem_end - body) as usize)?;
                    track_default_ns = parse_matroska_track_default_durations(&tracks_body);
                }
            }
            EBML_SEEK_HEAD if size.is_some() => {
                seek_head_ranges.push((cursor, body, elem_end));
            }
            0x1C_53_BB6B if size.is_some() => {
                cues_ranges.push((cursor, body, elem_end));
            }
            0x1F_43_B675 => {
                cluster_count += 1;
                let need_cluster_scan =
                    info_meta.as_ref().and_then(|m| m.duration_ms).unwrap_or(0) == 0;
                if need_cluster_scan {
                    let scale_ns = info_meta
                        .as_ref()
                        .map(|m| m.timestamp_scale_ns)
                        .unwrap_or(1_000_000);
                    let mut cluster_ts: u64 = 0;
                    let mut cpos = body;
                    while cpos < elem_end {
                        let Ok((cid, cid_len, csize, csize_len)) =
                            ebml_read_header_file(file, cpos, elem_end)
                        else {
                            break;
                        };
                        let cbody = cpos + (cid_len + csize_len) as u64;
                        let cend = match csize {
                            Some(sz) => match cbody.checked_add(sz) {
                                Some(end) if end <= elem_end => end,
                                _ => break,
                            },
                            None => elem_end,
                        };
                        match cid {
                            0xE7 => {
                                if cend - cbody <= 8 {
                                    let raw =
                                        read_exact_range(file, cbody, (cend - cbody) as usize)?;
                                    if let Ok(ts) = ebml_uint(&raw, 0, raw.len()) {
                                        cluster_ts = ts;
                                    }
                                }
                            }
                            0xA3 => {
                                if let Some((track_num, rel_ts)) =
                                    read_matroska_block_header(file, cbody, cend)?
                                {
                                    let abs_ticks = (i128::from(cluster_ts) + i128::from(rel_ts))
                                        .max(0)
                                        as u128;
                                    let start_ns = abs_ticks * u128::from(scale_ns);
                                    let dur_ns = u128::from(
                                        track_default_ns.get(&track_num).copied().unwrap_or(0),
                                    );
                                    max_end_ns = max_end_ns.max(start_ns + dur_ns);
                                    block_count += 1;
                                }
                            }
                            0xA0 => {
                                // BlockGroup: locate Block (0xA1) and optional BlockDuration (0x9B).
                                let mut bg_pos = cbody;
                                let mut block_hdr: Option<(u64, i16)> = None;
                                let mut block_dur_ticks: Option<u64> = None;
                                while bg_pos < cend {
                                    let Ok((bid, bid_len, bsize, bsize_len)) =
                                        ebml_read_header_file(file, bg_pos, cend)
                                    else {
                                        break;
                                    };
                                    let bbody = bg_pos + (bid_len + bsize_len) as u64;
                                    let bend = match bsize {
                                        Some(sz) => match bbody.checked_add(sz) {
                                            Some(end) if end <= cend => end,
                                            _ => break,
                                        },
                                        None => cend,
                                    };
                                    if bid == 0xA1 {
                                        block_hdr = read_matroska_block_header(file, bbody, bend)?;
                                    } else if bid == 0x9B && bend - bbody <= 8 {
                                        let raw =
                                            read_exact_range(file, bbody, (bend - bbody) as usize)?;
                                        if let Ok(d) = ebml_uint(&raw, 0, raw.len()) {
                                            block_dur_ticks = Some(d);
                                        }
                                    }
                                    if bsize.is_none() {
                                        break;
                                    }
                                    bg_pos = bend;
                                }
                                if let Some((track_num, rel_ts)) = block_hdr {
                                    let abs_ticks = (i128::from(cluster_ts) + i128::from(rel_ts))
                                        .max(0)
                                        as u128;
                                    let start_ns = abs_ticks * u128::from(scale_ns);
                                    let dur_ns = match block_dur_ticks {
                                        Some(d) => u128::from(d) * u128::from(scale_ns),
                                        None => u128::from(
                                            track_default_ns.get(&track_num).copied().unwrap_or(0),
                                        ),
                                    };
                                    max_end_ns = max_end_ns.max(start_ns + dur_ns);
                                    block_count += 1;
                                }
                            }
                            _ => {}
                        }
                        if csize.is_none() {
                            break;
                        }
                        cpos = cend;
                    }
                }
            }
            _ => {}
        }
        last_complete_end = elem_end;
        if size.is_none() {
            break;
        }
        cursor = elem_end;
    }

    if let Some(size) = seg_size {
        if let Some(declared_end) = segment_start.checked_add(size) {
            if declared_end > file_len {
                has_torn_tail = true;
            }
        }
    }

    let scanned_duration_ms = if block_count > 0 {
        u64::try_from(((max_end_ns + 500_000) / 1_000_000).max(1)).unwrap_or(u64::MAX)
    } else {
        0
    };

    Ok(MatroskaInspection {
        segment_size_pos,
        segment_size_len: seg_size_len,
        segment_size_unknown,
        segment_start,
        last_complete_end,
        has_torn_tail,
        info_range,
        info_meta,
        seek_head_ranges,
        cues_ranges,
        cluster_count,
        block_count,
        scanned_duration_ms,
    })
}

/// Read the duration of a Matroska recording from its `Info` element via
/// seeking, falling back to surviving `Cluster` / `SimpleBlock` timestamps when
/// `Info.Duration` is zero or absent (unfinalized/crashed Matroska).
fn matroska_duration_ms_file(file: &mut File, file_len: u64) -> R<u64> {
    let insp = inspect_matroska_file(file, file_len)?;
    let Some(meta) = insp.info_meta else {
        return Err("The Matroska recording carries no Info element".to_owned());
    };
    if let Some(ms) = meta.duration_ms {
        if ms > 0 {
            return Ok(ms);
        }
    }
    if insp.block_count > 0 {
        return Ok(insp.scanned_duration_ms);
    }
    if meta.duration_ticks.is_some() {
        return Ok(0);
    }
    Err("The Matroska Info element carries no duration".to_owned())
}

/// Read one big-endian u32.
fn read_u32(bytes: &[u8], at: usize) -> R<u32> {
    if at + 4 > bytes.len() {
        return Err("The file ends inside a 32-bit field".to_owned());
    }
    Ok(u32::from_be_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
    ]))
}

/// Read one big-endian u64.
fn read_u64(bytes: &[u8], at: usize) -> R<u64> {
    if at + 8 > bytes.len() {
        return Err("The file ends inside a 64-bit field".to_owned());
    }
    let mut wide = [0u8; 8];
    wide.copy_from_slice(&bytes[at..at + 8]);
    Ok(u64::from_be_bytes(wide))
}

/// The size of the ISO box that starts at `at`, as `(header length, size)`.
fn iso_box(bytes: &[u8], at: usize) -> R<(usize, usize)> {
    if at + 8 > bytes.len() {
        return Err("The file ends inside a box header".to_owned());
    }
    let declared = read_u32(bytes, at)? as usize;
    match declared {
        0 => Ok((8, bytes.len() - at)),
        1 => {
            if at + 16 > bytes.len() {
                return Err("The file ends inside a wide box header".to_owned());
            }
            Ok((16, read_u64(bytes, at + 8)? as usize))
        }
        size => Ok((8, size)),
    }
}

/// Find the first box tagged `tag` inside `[start, end)`, as
/// `(box start, payload start, payload end)`.
fn find_box(
    bytes: &[u8],
    start: usize,
    end: usize,
    tag: &[u8; 4],
) -> Option<(usize, usize, usize)> {
    let mut position = start;
    while position + 8 <= end {
        let Ok((header, size)) = iso_box(bytes, position) else {
            return None;
        };
        if size < header || position + size > end {
            return None;
        }
        if &bytes[position + 4..position + 8] == tag {
            return Some((position, position + header, position + size));
        }
        position += size;
    }
    None
}

/// Every child box of `[start, end)`, in file order, as
/// `(tag, box_start, payload_start, payload_end)`.
fn child_boxes(bytes: &[u8], start: usize, end: usize) -> Vec<([u8; 4], usize, usize, usize)> {
    let mut found = Vec::new();
    let mut position = start;
    while position + 8 <= end {
        let Ok((header, size)) = iso_box(bytes, position) else {
            break;
        };
        if size < header || position + size > end {
            break;
        }
        let tag = [
            bytes[position + 4],
            bytes[position + 5],
            bytes[position + 6],
            bytes[position + 7],
        ];
        found.push((tag, position, position + header, position + size));
        position += size;
    }
    found
}

/// The ISO boxes whose payload holds child boxes.
const CONTAINER_TAGS: [&[u8; 4]; 13] = [
    b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta", b"dinf", b"mvex", b"moof",
    b"traf", b"sinf", b"schi",
];

/// Add `delta` to the size field of the ISO box that starts at `at`.
///
/// The delta is signed because a chapter index the recording already carries
/// is replaced, and the replacement may be the smaller of the two. A box with
/// `size == 0` runs to end-of-file and keeps `0` untouched.
fn grow_box(bytes: &mut [u8], at: usize, delta: isize) -> R<()> {
    let (header, _) = iso_box(bytes, at)?;
    let size = read_u32(bytes, at)?;
    if size == 0 {
        return Ok(());
    }
    if size == 1 {
        let wide = read_u64(bytes, at + 8)?;
        let grown = i128::from(wide) + (delta as i128);
        if grown < header as i128 || grown > i128::from(u64::MAX) {
            return Err("An ISO wide box size moved outside valid bounds".to_owned());
        }
        write_u64(bytes, at + 8, grown as u64);
    } else {
        let grown = i128::from(size) + (delta as i128);
        if grown < header as i128 {
            return Err("An ISO box shrank smaller than its header".to_owned());
        }
        if grown > i128::from(u32::MAX) {
            return Err(format!(
                "An ISO box grew to {grown} bytes, past the 32-bit size field limit"
            ));
        }
        write_u32(bytes, at, grown as u32);
    }
    Ok(())
}

fn write_u32(bytes: &mut [u8], at: usize, value: u32) {
    let raw = value.to_be_bytes();
    bytes[at..at + 4].copy_from_slice(&raw);
}

fn write_u64(bytes: &mut [u8], at: usize, value: u64) {
    let raw = value.to_be_bytes();
    bytes[at..at + 8].copy_from_slice(&raw);
}

/// Insert `data` at `at`, keeping the byte stream whole.
fn splice_bytes(bytes: &mut Vec<u8>, at: usize, data: &[u8]) {
    bytes.splice(at..at, data.iter().copied());
}

/// Wrap `body` in an ISO box tagged `tag`.
fn iso_box_of(tag: &[u8; 4], body: &[u8]) -> R<Vec<u8>> {
    let total = body
        .len()
        .checked_add(8)
        .ok_or_else(|| "ISO box size overflow".to_owned())?;
    let size = u32::try_from(total).map_err(|_| {
        format!(
            "ISO box {} exceeds 32-bit size field",
            String::from_utf8_lossy(tag)
        )
    })?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    Ok(out)
}

/// Streaming provenance scanner checking every byte written to disk against
/// `interchange_atoms::FORBIDDEN_PROVENANCE_STRINGS` with O(1) memory.
struct ProvenanceScanner {
    overlap: usize,
    tail: Vec<u8>,
}

impl ProvenanceScanner {
    fn new() -> Self {
        let max_len = interchange_atoms::FORBIDDEN_PROVENANCE_STRINGS
            .iter()
            .map(|n| n.len())
            .max()
            .unwrap_or(0);
        Self {
            overlap: max_len.saturating_sub(1),
            tail: Vec::with_capacity(max_len),
        }
    }

    fn scan(&mut self, chunk: &[u8]) -> R<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        let mut combined = Vec::with_capacity(self.tail.len() + chunk.len());
        combined.extend_from_slice(&self.tail);
        combined.extend_from_slice(chunk);
        for needle in interchange_atoms::FORBIDDEN_PROVENANCE_STRINGS {
            if combined.windows(needle.len()).any(|w| w == *needle) {
                return Err(format!(
                    "forbidden provenance string found: {}",
                    String::from_utf8_lossy(needle)
                ));
            }
        }
        self.tail.clear();
        if self.overlap > 0 {
            let keep_from = combined.len().saturating_sub(self.overlap);
            self.tail.extend_from_slice(&combined[keep_from..]);
        }
        Ok(())
    }
}

/// Stream-copy `[src_offset, src_offset + len)` from `src` to `dst` in 64 KiB
/// chunks while running `scanner` across every copied byte.
fn copy_range_checked(
    src: &mut File,
    dst: &mut File,
    src_offset: u64,
    mut remaining: u64,
    scanner: &mut ProvenanceScanner,
) -> R<()> {
    if remaining == 0 {
        return Ok(());
    }
    src.seek(SeekFrom::Start(src_offset))
        .map_err(|e| e.to_string())?;
    let mut buf = [0u8; 65_536];
    while remaining > 0 {
        let want = remaining.min(buf.len() as u64) as usize;
        let n = src.read(&mut buf[..want]).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("Unexpected end of file while streaming media".to_owned());
        }
        scanner.scan(&buf[..n])?;
        dst.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        remaining -= n as u64;
    }
    Ok(())
}

/// Write `chunk` to `dst` while scanning it for forbidden provenance strings.
fn write_chunk_checked(dst: &mut File, chunk: &[u8], scanner: &mut ProvenanceScanner) -> R<()> {
    scanner.scan(chunk)?;
    dst.write_all(chunk).map_err(|e| e.to_string())
}

/// Find every `stco` / `co64` box inside `moov_bytes`, recording its ancestor
/// box offsets so an `stco` that overflows `u32::MAX` can be upgraded cleanly
/// to `co64` in place.
fn collect_chunk_tables(bytes: &[u8]) -> Vec<(usize, usize, usize, bool, Vec<usize>)> {
    let mut stack: Vec<(usize, usize, Vec<usize>)> = vec![(0, bytes.len(), Vec::new())];
    let mut tables = Vec::new();
    while let Some((start, end, ancestors)) = stack.pop() {
        for (tag, box_start, child_start, child_end) in child_boxes(bytes, start, end) {
            if tag == *b"stco" || tag == *b"co64" {
                tables.push((
                    box_start,
                    child_start,
                    child_end,
                    tag == *b"co64",
                    ancestors.clone(),
                ));
            } else if CONTAINER_TAGS.contains(&&tag) {
                let mut next = ancestors.clone();
                next.push(box_start);
                stack.push((child_start, child_end, next));
            }
        }
    }
    tables
}

/// Upgrade any `stco` box inside `moov_bytes` whose shifted entries would
/// exceed `u32::MAX` into a `co64` box, updating all ancestor sizes cleanly.
fn upgrade_overflowing_stco_to_co64(
    moov_bytes: &mut Vec<u8>,
    old_moov_end: u64,
    old_moov_len: u64,
) -> R<()> {
    loop {
        let file_delta = (moov_bytes.len() as i128) - i128::from(old_moov_len);
        let tables = collect_chunk_tables(moov_bytes);
        let mut to_upgrade: Option<(usize, usize, usize, Vec<usize>)> = None;
        for (box_start, payload_start, payload_end, wide, ancestors) in tables {
            if wide {
                continue;
            }
            let count = read_u32(moov_bytes, payload_start + 4)? as usize;
            let mut pos = payload_start + 8;
            let mut overflows = false;
            for _ in 0..count {
                if pos + 4 > payload_end {
                    return Err("A chunk offset table ends inside its last entry".to_owned());
                }
                let value = u64::from(read_u32(moov_bytes, pos)?);
                if value >= old_moov_end {
                    let shifted = i128::from(value) + file_delta;
                    if shifted > i128::from(u32::MAX) {
                        overflows = true;
                        break;
                    }
                }
                pos += 4;
            }
            if overflows {
                to_upgrade = Some((box_start, payload_start, payload_end, ancestors));
                break;
            }
        }
        let Some((box_start, payload_start, payload_end, ancestors)) = to_upgrade else {
            break;
        };
        let count = read_u32(moov_bytes, payload_start + 4)? as usize;
        let version_flags = read_u32(moov_bytes, payload_start)?;
        let mut co64_body = Vec::with_capacity(8 + count * 8);
        co64_body.extend_from_slice(&version_flags.to_be_bytes());
        co64_body.extend_from_slice(&(count as u32).to_be_bytes());
        for i in 0..count {
            let entry = u64::from(read_u32(moov_bytes, payload_start + 8 + i * 4)?);
            co64_body.extend_from_slice(&entry.to_be_bytes());
        }
        let co64 = iso_box_of(b"co64", &co64_body)?;
        let growth = co64.len() as isize - (payload_end - box_start) as isize;
        moov_bytes.splice(box_start..payload_end, co64.iter().copied());
        for &anc in ancestors.iter().rev() {
            grow_box(moov_bytes, anc, growth)?;
        }
    }
    Ok(())
}

/// Move every `stco`/`co64` chunk offset pointing at or past `shift_from` by
/// `delta`.
fn shift_chunk_offsets(bytes: &mut [u8], shift_from: u64, delta: i64) -> R<()> {
    if delta == 0 {
        return Ok(());
    }
    let tables = collect_chunk_tables(bytes);
    for (_, start, end, wide, _) in tables {
        let entry_width = if wide { 8 } else { 4 };
        // A chunk offset table is a full box: version and flags, then the
        // entry count, then the offsets themselves.
        let count = read_u32(bytes, start + 4)? as usize;
        let mut position = start + 8;
        for _ in 0..count {
            if position + entry_width > end {
                return Err("A chunk offset table ends inside its last entry".to_owned());
            }
            let value = if wide {
                read_u64(bytes, position)?
            } else {
                u64::from(read_u32(bytes, position)?)
            };
            let shifted = if value >= shift_from {
                let moved = i128::from(value) + i128::from(delta);
                if moved < 0 || moved > i128::from(u64::MAX) {
                    return Err("A shifted chunk offset moved outside 64-bit bounds".to_owned());
                }
                moved as u64
            } else {
                value
            };
            if wide {
                write_u64(bytes, position, shifted);
            } else {
                let narrow = u32::try_from(shifted).map_err(|_| {
                    format!("Chunk offset {shifted} overflows 32-bit stco after chapter embedding")
                })?;
                write_u32(bytes, position, narrow);
            }
            position += entry_width;
        }
    }
    Ok(())
}

/// Stream-embed chapters into an ISO MP4 / QuickTime file, loading only `moov`
/// into memory while copying `mdat` and surrounding boxes in 64 KiB chunks.
fn embed_iso_stream(src: &mut File, file_len: u64, dst: &mut File, chapters: &[Chapter]) -> R<()> {
    let chpl = interchange_atoms::write_chpl(chapters)?;
    // Scan top-level boxes: find `moov` and refuse any top-level provenance box.
    let mut moov_loc: Option<(u64, u64, u64)> = None;
    let mut pos = 0u64;
    while pos + 8 <= file_len {
        let (header, size, tag) = iso_box_file(src, pos, file_len)?;
        let box_end = pos
            .checked_add(size)
            .ok_or_else(|| "An ISO top-level box overflows the file".to_owned())?;
        if box_end > file_len {
            return Err("An ISO top-level box extends past end of file".to_owned());
        }
        if interchange_atoms::FORBIDDEN_PROVENANCE_BOXES.contains(&&tag) {
            return Err(format!(
                "forbidden provenance box found: {:?}",
                String::from_utf8_lossy(&tag)
            ));
        }
        if &tag == b"moov" && moov_loc.is_none() {
            moov_loc = Some((pos, pos + header, box_end));
        }
        pos = box_end;
    }
    let (moov_at, _, moov_end) = moov_loc
        .ok_or_else(|| "The recording carries no moov box to hold a chapter index".to_owned())?;
    let old_moov_len = moov_end - moov_at;
    let old_moov_usize = usize::try_from(old_moov_len)
        .map_err(|_| "The moov box is too large for host memory".to_owned())?;
    let mut moov_bytes = read_exact_range(src, moov_at, old_moov_usize)?;

    let (moov_hdr, _) = iso_box(&moov_bytes, 0)?;
    let moov_payload_start = moov_hdr;
    let moov_payload_end = moov_bytes.len();
    match find_box(&moov_bytes, moov_payload_start, moov_payload_end, b"udta") {
        Some((udta_at, udta_start, udta_end)) => {
            match find_box(&moov_bytes, udta_start, udta_end, b"chpl") {
                Some((chpl_at, _, chpl_end)) => {
                    let delta = chpl.len() as isize - (chpl_end - chpl_at) as isize;
                    moov_bytes.splice(chpl_at..chpl_end, chpl.iter().copied());
                    grow_box(&mut moov_bytes, udta_at, delta)?;
                    grow_box(&mut moov_bytes, 0, delta)?;
                }
                None => {
                    splice_bytes(&mut moov_bytes, udta_end, &chpl);
                    grow_box(&mut moov_bytes, udta_at, chpl.len() as isize)?;
                    grow_box(&mut moov_bytes, 0, chpl.len() as isize)?;
                }
            }
        }
        None => {
            let udta = iso_box_of(b"udta", &chpl)?;
            let length = udta.len() as isize;
            splice_bytes(&mut moov_bytes, moov_payload_end, &udta);
            grow_box(&mut moov_bytes, 0, length)?;
        }
    }

    // Upgrade any `stco` table that would cross `u32::MAX` after the shift,
    // then shift every chunk offset at or after `moov_end` by the exact net
    // growth of `moov`.
    upgrade_overflowing_stco_to_co64(&mut moov_bytes, moov_end, old_moov_len)?;
    let file_delta = (moov_bytes.len() as i64) - (old_moov_len as i64);
    shift_chunk_offsets(&mut moov_bytes, moov_end, file_delta)?;
    interchange_atoms::verify_playback_only(&moov_bytes)?;

    let mut scanner = ProvenanceScanner::new();
    copy_range_checked(src, dst, 0, moov_at, &mut scanner)?;
    write_chunk_checked(dst, &moov_bytes, &mut scanner)?;
    copy_range_checked(src, dst, moov_end, file_len - moov_end, &mut scanner)?;
    Ok(())
}

/// The Matroska elements a chapter index is built from.
///
/// An identifier keeps its marker bit, so its width follows from its leading
/// zero bits. The registry's `0x43_A770` opens no identifier at any width —
/// `0x43` reads as two bytes — so the `Chapters` element is written as the
/// four-byte `0x10_43_A770` the width rule reads back, and every atom sits
/// inside a default-flagged `EditionEntry`, the only level a player descends
/// into.
const EBML_CHAPTERS: u32 = 0x10_43_A770;
const EBML_SEEK_HEAD: u32 = 0x11_4D_9B74;
const EBML_SEEK: u32 = 0x4D_BB;
const EBML_SEEK_POSITION: u32 = 0x53_AC;
const EBML_EDITION_ENTRY: u32 = 0x45_B9;
const EBML_EDITION_FLAG_DEFAULT: u32 = 0x45_DB;
const EBML_CHAPTER_ATOM: u32 = 0xB6;
const EBML_CHAPTER_UID: u32 = 0x73_C4;
const EBML_CHAPTER_TIME_START: u32 = 0x91;
const EBML_CHAPTER_DISPLAY: u32 = 0x80;
const EBML_CHAPTER_STRING: u32 = 0x85;
const EBML_CHAPTER_LANGUAGE: u32 = 0x437C;

/// Write one EBML element identifier.
fn ebml_write_id(out: &mut Vec<u8>, id: u32) {
    let width = if id <= 0xFF {
        1
    } else if id <= 0xFFFF {
        2
    } else if id <= 0xFF_FFFF {
        3
    } else {
        4
    };
    match width {
        1 => out.push(id as u8),
        2 => out.extend_from_slice(&(id as u16).to_be_bytes()),
        3 => {
            let raw = (id as u32).to_be_bytes();
            out.extend_from_slice(&raw[1..4]);
        }
        _ => out.extend_from_slice(&id.to_be_bytes()),
    }
}

/// Write one EBML element size.
fn ebml_write_size(out: &mut Vec<u8>, len: usize) {
    if len < 0x7F {
        out.push(0x80 | len as u8);
    } else if len < 0x3FFF {
        out.extend_from_slice(&(0x4000u16 | len as u16).to_be_bytes());
    } else if len < 0x1F_FFFF {
        let raw = (0x20_0000u32 | len as u32).to_be_bytes();
        out.extend_from_slice(&raw[1..4]);
    } else if len < 0x0FFF_FFFF {
        out.extend_from_slice(&(0x1000_0000u32 | len as u32).to_be_bytes());
    } else {
        let raw = (0x01_00_0000_0000_0000u64 | len as u64).to_be_bytes();
        out.extend_from_slice(&raw);
    }
}

/// Write one EBML element with a definite size.
fn ebml_element(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 12);
    ebml_write_id(&mut out, id);
    ebml_write_size(&mut out, body.len());
    out.extend_from_slice(body);
    out
}

/// Append one unsigned integer element.
fn ebml_push_uint(out: &mut Vec<u8>, id: u32, value: u64) {
    let raw = value.to_be_bytes();
    let first = raw.iter().position(|byte| *byte != 0).unwrap_or(7);
    ebml_write_id(out, id);
    ebml_write_size(out, raw.len() - first);
    out.extend_from_slice(&raw[first..]);
}

/// Append one string element.
fn ebml_push_string(out: &mut Vec<u8>, id: u32, text: &[u8]) {
    ebml_write_id(out, id);
    ebml_write_size(out, text.len());
    out.extend_from_slice(text);
}

/// Build the Matroska `Chapters` element a chapter index becomes.
///
/// Players read chapter times in nanoseconds and drop any `ChapterAtom` that
/// carries no identifier, so the times are scaled and every atom is given one.
fn write_matroska_chapters(chapters: &[Chapter]) -> R<Vec<u8>> {
    interchange_atoms::validate_chapters(chapters)?;
    let mut atoms = Vec::new();
    for (index, chapter) in chapters.iter().enumerate() {
        interchange_atoms::validate_chapter_label(&chapter.label)?;
        let start_ns = chapter.start_ms.checked_mul(1_000_000).ok_or_else(|| {
            format!(
                "Chapter start time {} ms overflows Matroska nanosecond timestamp range",
                chapter.start_ms
            )
        })?;
        let mut atom = Vec::new();
        ebml_push_uint(&mut atom, EBML_CHAPTER_TIME_START, start_ns);
        ebml_push_uint(&mut atom, EBML_CHAPTER_UID, (index + 1) as u64);
        let mut display = Vec::new();
        ebml_push_string(&mut display, EBML_CHAPTER_STRING, chapter.label.as_bytes());
        ebml_push_string(&mut display, EBML_CHAPTER_LANGUAGE, b"eng");
        atom.extend_from_slice(&ebml_element(EBML_CHAPTER_DISPLAY, &display));
        atoms.extend_from_slice(&ebml_element(EBML_CHAPTER_ATOM, &atom));
    }
    let mut edition = Vec::new();
    ebml_push_uint(&mut edition, EBML_EDITION_FLAG_DEFAULT, 1);
    edition.extend_from_slice(&atoms);
    Ok(ebml_element(
        EBML_CHAPTERS,
        &ebml_element(EBML_EDITION_ENTRY, &edition),
    ))
}

/// The width of an EBML variable-size integer whose first byte is `first`.
///
/// The marker is a single set bit at the position that fixes the width, so a
/// first byte of `0x80` is one byte wide and `0x01` is eight.
fn ebml_width(first: u8) -> R<usize> {
    if first == 0 {
        return Err("An EBML integer starts with a byte that sets no marker bit".to_owned());
    }
    Ok(1 + first.leading_zeros() as usize)
}

/// Read the value of an EBML variable-size integer that starts at `at`.
fn ebml_read_vint(bytes: &[u8], at: usize) -> R<(u64, usize)> {
    if at >= bytes.len() {
        return Err("The file ends inside an EBML integer".to_owned());
    }
    let width = ebml_width(bytes[at])?;
    if at + width > bytes.len() {
        return Err("The file ends inside an EBML integer".to_owned());
    }
    let value_mask = !(0x80u8 >> (width - 1));
    let mut value = (u64::from(bytes[at]) & u64::from(value_mask)) as u64;
    for index in 1..width {
        value = (value << 8) | u64::from(bytes[at + index]);
    }
    Ok((value, width))
}

/// Read one EBML element identifier at `at`.
///
/// An identifier keeps its marker bit: the value is the bytes exactly as
/// written, while a size drops its marker bit to report the width.
fn ebml_read_id(bytes: &[u8], at: usize) -> R<(u32, usize)> {
    if at >= bytes.len() {
        return Err("The file ends inside an EBML identifier".to_owned());
    }
    let width = ebml_width(bytes[at])?;
    if width > 4 {
        return Err(format!(
            "An EBML identifier is {width} bytes wide, past the 4-byte limit"
        ));
    }
    if at + width > bytes.len() {
        return Err("The file ends inside an EBML identifier".to_owned());
    }
    let mut value = u64::from(bytes[at]);
    for index in 1..width {
        value = (value << 8) | u64::from(bytes[at + index]);
    }
    Ok((value as u32, width))
}

/// Read one EBML element size at `at`, reporting `None` for an unknown size.
fn ebml_read_size(bytes: &[u8], at: usize) -> R<(Option<u64>, usize)> {
    let (value, width) = ebml_read_vint(bytes, at)?;
    // An all-ones value field is the unknown size of an element that grows.
    let all_ones = (1u64 << (7 * width)) - 1;
    if value == all_ones {
        return Ok((None, width));
    }
    Ok((Some(value), width))
}

/// Read the header of the EBML element that starts at `at`, as its length and
/// its size.
#[cfg(test)]
fn ebml_read_element(bytes: &[u8], at: usize) -> R<(usize, Option<u64>)> {
    let (_, id_len) = ebml_read_id(bytes, at)?;
    let (size, size_len) = ebml_read_size(bytes, at + id_len)?;
    Ok((id_len + size_len, size))
}

/// Rewrite a Matroska `SeekHead` (`0x114D9B74`) element payload so every
/// `Seek` (`0x4DBB`) -> `SeekPosition` (`0x53AC`) shifts according to
/// `shift_for(old_rel)`.
fn rewrite_matroska_seek_head(
    seek_head_body: &[u8],
    shift_for: &impl Fn(u64) -> R<i64>,
) -> R<Vec<u8>> {
    let mut out_body = Vec::with_capacity(seek_head_body.len() + 16);
    let mut cursor = 0usize;
    while cursor < seek_head_body.len() {
        let (id, id_len) = ebml_read_id(seek_head_body, cursor)?;
        let (size, size_len) = ebml_read_size(seek_head_body, cursor + id_len)?;
        let body = cursor + id_len + size_len;
        let elem_end = match size {
            Some(sz) => {
                let sz = usize::try_from(sz)
                    .map_err(|_| "A Matroska SeekHead child overflows memory".to_owned())?;
                body.checked_add(sz)
                    .ok_or_else(|| "A Matroska SeekHead child overflows bounds".to_owned())?
            }
            None => seek_head_body.len(),
        };
        if elem_end > seek_head_body.len() {
            return Err("A Matroska SeekHead element is truncated".to_owned());
        }
        if id == EBML_SEEK {
            let mut seek_out = Vec::with_capacity(elem_end - body + 8);
            let mut scur = body;
            while scur < elem_end {
                let (sid, sid_len) = ebml_read_id(seek_head_body, scur)?;
                let (ssz, ssz_len) = ebml_read_size(seek_head_body, scur + sid_len)?;
                let sbody = scur + sid_len + ssz_len;
                let send = match ssz {
                    Some(sz) => sbody
                        .checked_add(
                            usize::try_from(sz).map_err(|_| "Seek entry overflow".to_owned())?,
                        )
                        .ok_or_else(|| "Seek entry overflow".to_owned())?,
                    None => elem_end,
                };
                if send > elem_end {
                    return Err("A Matroska Seek entry is truncated".to_owned());
                }
                if sid == EBML_SEEK_POSITION {
                    let old_pos = ebml_uint(seek_head_body, sbody, send)?;
                    let delta = shift_for(old_pos)?;
                    let moved = i128::from(old_pos) + i128::from(delta);
                    if moved < 0 || moved > i128::from(u64::MAX) {
                        return Err("A shifted Matroska SeekPosition moved out of range".to_owned());
                    }
                    ebml_push_uint(&mut seek_out, EBML_SEEK_POSITION, moved as u64);
                } else {
                    seek_out.extend_from_slice(&seek_head_body[scur..send]);
                }
                if ssz.is_none() {
                    break;
                }
                scur = send;
            }
            out_body.extend_from_slice(&ebml_element(EBML_SEEK, &seek_out));
        } else {
            out_body.extend_from_slice(&seek_head_body[cursor..elem_end]);
        }
        if size.is_none() {
            break;
        }
        cursor = elem_end;
    }
    Ok(ebml_element(EBML_SEEK_HEAD, &out_body))
}

/// Rewrite a Matroska `Cues` element payload so every `CueClusterPosition`
/// (`0xF1`) shifts according to `shift_for(old_rel)`.
fn rewrite_matroska_cues(cues_body: &[u8], shift_for: &impl Fn(u64) -> R<i64>) -> R<Vec<u8>> {
    let mut out_body = Vec::with_capacity(cues_body.len() + 32);
    let mut cursor = 0;
    while cursor < cues_body.len() {
        let (id, id_len) = ebml_read_id(cues_body, cursor)?;
        let (size, size_len) = ebml_read_size(cues_body, cursor + id_len)?;
        let body = cursor + id_len + size_len;
        let elem_end = match size {
            Some(sz) => {
                let sz = usize::try_from(sz)
                    .map_err(|_| "A Matroska Cues child overflows memory".to_owned())?;
                body.checked_add(sz)
                    .ok_or_else(|| "A Matroska Cues child overflows bounds".to_owned())?
            }
            None => cues_body.len(),
        };
        if elem_end > cues_body.len() {
            return Err("A Matroska Cues element is truncated".to_owned());
        }
        if id == 0xBB {
            let mut point_out = Vec::with_capacity(elem_end - body + 8);
            let mut pcur = body;
            while pcur < elem_end {
                let (pid, pid_len) = ebml_read_id(cues_body, pcur)?;
                let (psz, psz_len) = ebml_read_size(cues_body, pcur + pid_len)?;
                let pbody = pcur + pid_len + psz_len;
                let pend = match psz {
                    Some(sz) => pbody
                        .checked_add(usize::try_from(sz).map_err(|_| "Cues overflow".to_owned())?)
                        .ok_or_else(|| "Cues overflow".to_owned())?,
                    None => elem_end,
                };
                if pend > elem_end {
                    return Err("A Matroska CuePoint is truncated".to_owned());
                }
                if pid == 0xB7 {
                    let mut tp_out = Vec::with_capacity(pend - pbody + 8);
                    let mut tcur = pbody;
                    while tcur < pend {
                        let (tid, tid_len) = ebml_read_id(cues_body, tcur)?;
                        let (tsz, tsz_len) = ebml_read_size(cues_body, tcur + tid_len)?;
                        let tbody = tcur + tid_len + tsz_len;
                        let tend = match tsz {
                            Some(sz) => tbody
                                .checked_add(
                                    usize::try_from(sz)
                                        .map_err(|_| "CueTrack overflow".to_owned())?,
                                )
                                .ok_or_else(|| "CueTrack overflow".to_owned())?,
                            None => pend,
                        };
                        if tend > pend {
                            return Err("A Matroska CueTrackPositions is truncated".to_owned());
                        }
                        if tid == 0xF1 {
                            let old_pos = ebml_uint(cues_body, tbody, tend)?;
                            let delta = shift_for(old_pos)?;
                            let moved = i128::from(old_pos) + i128::from(delta);
                            if moved < 0 || moved > i128::from(u64::MAX) {
                                return Err(
                                    "A shifted Matroska CueClusterPosition moved out of range"
                                        .to_owned(),
                                );
                            }
                            ebml_push_uint(&mut tp_out, 0xF1, moved as u64);
                        } else {
                            tp_out.extend_from_slice(&cues_body[tcur..tend]);
                        }
                        if tsz.is_none() {
                            break;
                        }
                        tcur = tend;
                    }
                    point_out.extend_from_slice(&ebml_element(0xB7, &tp_out));
                } else {
                    point_out.extend_from_slice(&cues_body[pcur..pend]);
                }
                if psz.is_none() {
                    break;
                }
                pcur = pend;
            }
            out_body.extend_from_slice(&ebml_element(0xBB, &point_out));
        } else {
            out_body.extend_from_slice(&cues_body[cursor..elem_end]);
        }
        if size.is_none() {
            break;
        }
        cursor = elem_end;
    }
    Ok(ebml_element(0x1C_53_BB6B, &out_body))
}

/// Converge all `SeekHead` (`0x114D9B74`) and `Cues` (`0x1C53BB6B`) offsets
/// around `primary_edit` (such as inserting/replacing `Chapters` or growing
/// `Info`), returning the final list of `(start, end, bytes)` edits and the
/// combined byte delta across all edits.
fn converge_matroska_index_edits(
    src: &mut File,
    segment_start: u64,
    primary_edit: Option<(u64, u64, Vec<u8>)>,
    seek_head_ranges: &[(u64, u64, u64)],
    cues_ranges: &[(u64, u64, u64)],
) -> R<(Vec<(u64, u64, Vec<u8>)>, i64)> {
    let mut seek_bodies = Vec::with_capacity(seek_head_ranges.len());
    for &(sh_start, sh_body_start, sh_end) in seek_head_ranges {
        let len = usize::try_from(sh_end - sh_body_start)
            .map_err(|_| "The Matroska SeekHead element is too large".to_owned())?;
        seek_bodies.push((sh_start, sh_end, read_exact_range(src, sh_body_start, len)?));
    }
    let mut cues_bodies = Vec::with_capacity(cues_ranges.len());
    for &(c_start, c_body_start, c_end) in cues_ranges {
        let len = usize::try_from(c_end - c_body_start)
            .map_err(|_| "The Matroska Cues element is too large".to_owned())?;
        cues_bodies.push((c_start, c_end, read_exact_range(src, c_body_start, len)?));
    }

    let primary_span = primary_edit.as_ref().map(|(s, e, bytes)| {
        (
            *e - segment_start,
            (bytes.len() as i64) - ((*e - *s) as i64),
        )
    });
    let mut seek_deltas = vec![0i64; seek_bodies.len()];
    let mut cues_deltas = vec![0i64; cues_bodies.len()];
    let mut seek_edits: Vec<(u64, u64, Vec<u8>)> = Vec::with_capacity(seek_bodies.len());
    let mut cues_edits: Vec<(u64, u64, Vec<u8>)> = Vec::with_capacity(cues_bodies.len());
    let mut converged = false;

    for _pass in 0..8 {
        // Universal offset shift rule: for any edit replacing
        // `[edit_start_rel, edit_end_rel)` (where insertions have
        // `edit_start_rel == edit_end_rel`), a target originally at `old_rel`
        // shifts by `delta` iff `old_rel >= edit_end_rel`.
        let shift_for = |old_rel: u64| -> R<i64> {
            let mut total: i128 = 0;
            if let Some((end_rel, delta)) = primary_span {
                if old_rel >= end_rel {
                    total += i128::from(delta);
                }
            }
            for ((_, end, _), &delta) in seek_bodies.iter().zip(seek_deltas.iter()) {
                if old_rel >= *end - segment_start {
                    total += i128::from(delta);
                }
            }
            for ((_, end, _), &delta) in cues_bodies.iter().zip(cues_deltas.iter()) {
                if old_rel >= *end - segment_start {
                    total += i128::from(delta);
                }
            }
            i64::try_from(total).map_err(|_| "Matroska offset shift overflows 64 bits".to_owned())
        };

        seek_edits.clear();
        let mut next_seek_deltas = Vec::with_capacity(seek_bodies.len());
        for (start, end, body) in &seek_bodies {
            let updated = rewrite_matroska_seek_head(body, &shift_for)?;
            let delta = (updated.len() as i64) - ((*end - *start) as i64);
            next_seek_deltas.push(delta);
            seek_edits.push((*start, *end, updated));
        }

        cues_edits.clear();
        let mut next_cues_deltas = Vec::with_capacity(cues_bodies.len());
        for (start, end, body) in &cues_bodies {
            let updated = rewrite_matroska_cues(body, &shift_for)?;
            let delta = (updated.len() as i64) - ((*end - *start) as i64);
            next_cues_deltas.push(delta);
            cues_edits.push((*start, *end, updated));
        }

        if next_seek_deltas == seek_deltas && next_cues_deltas == cues_deltas {
            converged = true;
            break;
        }
        seek_deltas = next_seek_deltas;
        cues_deltas = next_cues_deltas;
    }

    if !converged {
        return Err("Matroska SeekHead/Cues offset convergence did not stabilize".to_owned());
    }

    let primary_delta = primary_span.map_or(0, |(_, d)| d);
    let total_delta = primary_delta
        + seek_deltas.iter().copied().sum::<i64>()
        + cues_deltas.iter().copied().sum::<i64>();
    let mut edits = Vec::with_capacity(1 + seek_edits.len() + cues_edits.len());
    if let Some(edit) = primary_edit {
        edits.push(edit);
    }
    edits.extend(seek_edits);
    edits.extend(cues_edits);
    Ok((edits, total_delta))
}

/// Encode `value` into a fixed-width EBML VINT size field (`1..=8` bytes).
fn encode_ebml_size_fixed(value: u64, width: usize) -> R<Vec<u8>> {
    if !(1..=8).contains(&width) {
        return Err(format!("Unsupported EBML size width {width}"));
    }
    let capacity = (1u64 << (7 * width)) - 2;
    if value > capacity {
        return Err(format!(
            "The Matroska segment size {value} exceeds {capacity} for a {width}-byte VINT"
        ));
    }
    let mut raw = value.to_be_bytes();
    raw[8 - width] |= 0x80u8 >> (width - 1);
    Ok(raw[8 - width..8].to_vec())
}

/// Stream-embed chapters into a Matroska file, loading only metadata
/// (`SeekHead` / `Cues`) into memory while seeking past `Cluster` payloads and
/// copying untouched media in 64 KiB chunks.
fn embed_matroska_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    chapters: &[Chapter],
) -> R<()> {
    let chapters_elem = write_matroska_chapters(chapters)?;
    let (_, hdr_id_len, hdr_size, hdr_size_len) = ebml_read_header_file(src, 0, file_len)?;
    let segment_pos = (hdr_id_len + hdr_size_len) as u64 + hdr_size.unwrap_or(0);
    let (_, seg_id_len, seg_size, seg_size_len) =
        ebml_read_header_file(src, segment_pos, file_len)?;
    let seg_size_pos = segment_pos + seg_id_len as u64;
    let segment_start = seg_size_pos + seg_size_len as u64;
    let limit = match seg_size {
        Some(size) => segment_start
            .checked_add(size)
            .ok_or_else(|| "The Matroska Segment size overflows file offset".to_owned())?
            .min(file_len),
        None => file_len,
    };

    let mut first_cluster: Option<u64> = None;
    let mut existing_chapters: Option<(u64, u64)> = None;
    let mut seek_head_ranges: Vec<(u64, u64, u64)> = Vec::new();
    let mut cues_ranges: Vec<(u64, u64, u64)> = Vec::new();
    let mut cursor = segment_start;
    while cursor < limit {
        let (id, id_len, size, size_len) = ebml_read_header_file(src, cursor, limit)?;
        let body = cursor + (id_len + size_len) as u64;
        let elem_end = match size {
            Some(sz) => {
                let end = body
                    .checked_add(sz)
                    .ok_or_else(|| "A Matroska element size overflows file offset".to_owned())?;
                if end > limit {
                    return Err("A Matroska element extends past the Segment".to_owned());
                }
                end
            }
            None => limit,
        };
        if id == EBML_CHAPTERS && existing_chapters.is_none() {
            if size.is_some() {
                existing_chapters = Some((cursor, elem_end));
            }
        } else if id == 0x1F_43_B675 && first_cluster.is_none() {
            first_cluster = Some(cursor);
        } else if id == EBML_SEEK_HEAD && size.is_some() {
            seek_head_ranges.push((cursor, body, elem_end));
        } else if id == 0x1C_53_BB6B && size.is_some() {
            cues_ranges.push((cursor, body, elem_end));
        }
        if size.is_none() {
            break;
        }
        cursor = elem_end;
    }

    let (splice_start, splice_end) = match existing_chapters {
        Some((at, end)) => (at, end),
        None => {
            let at = first_cluster.ok_or_else(|| {
                "The Matroska recording carries no cluster for a chapter index to precede"
                    .to_owned()
            })?;
            (at, at)
        }
    };

    let (mut edits, total_delta) = converge_matroska_index_edits(
        src,
        segment_start,
        Some((splice_start, splice_end, chapters_elem)),
        &seek_head_ranges,
        &cues_ranges,
    )?;

    if seg_size.is_some() {
        let mut seg_sz_bytes = read_exact_range(src, seg_size_pos, seg_size_len)?;
        grow_ebml_size(&mut seg_sz_bytes, 0, total_delta as isize)?;
        edits.push((
            seg_size_pos,
            seg_size_pos + seg_size_len as u64,
            seg_sz_bytes,
        ));
    }
    edits.sort_by_key(|(start, _, _)| *start);

    let mut scanner = ProvenanceScanner::new();
    let mut written_up_to = 0u64;
    for (edit_start, edit_end, replacement) in edits {
        if edit_start < written_up_to {
            return Err("Overlapping Matroska edits".to_owned());
        }
        copy_range_checked(
            src,
            dst,
            written_up_to,
            edit_start - written_up_to,
            &mut scanner,
        )?;
        write_chunk_checked(dst, &replacement, &mut scanner)?;
        written_up_to = edit_end;
    }
    copy_range_checked(
        src,
        dst,
        written_up_to,
        file_len - written_up_to,
        &mut scanner,
    )?;
    Ok(())
}

/// Grow a definite EBML size in place, keeping the width it was written in.
///
/// The delta is signed: an embed that replaces a larger chapter index with a
/// smaller one shrinks the segment.
fn grow_ebml_size(bytes: &mut [u8], at: usize, delta: isize) -> R<()> {
    let (size, width) = ebml_read_size(bytes, at)?;
    let Some(size) = size else {
        return Ok(());
    };
    let grown_i128 = i128::from(size) + (delta as i128);
    if grown_i128 < 0 {
        return Err("The Matroska segment size shrank below zero".to_owned());
    }
    let grown = grown_i128 as u64;
    // All-ones ((1 << (7 * width)) - 1) is the reserved unknown-size sentinel.
    let capacity = (1u64 << (7 * width)) - 2;
    if grown > capacity {
        return Err(format!(
            "The Matroska segment size grows to {grown}, past the {capacity} the {width} byte size field holds"
        ));
    }
    let mut raw = grown.to_be_bytes();
    raw[8 - width] |= 0x80u8 >> (width - 1);
    bytes[at..at + width].copy_from_slice(&raw[8 - width..8]);
    Ok(())
}

/// Stream-embed chapters from `source` into `dst`, returning the container.
fn embed_chapters_stream(source: &Path, dst: &mut File, chapters: &[Chapter]) -> R<Container> {
    let mut src = File::open(source).map_err(|e| format!("{}: {e}", source.display()))?;
    let file_len = src
        .metadata()
        .map_err(|e| format!("{}: {e}", source.display()))?
        .len();
    let container = container_of_file(&mut src)?;
    if !container.carries_chapters() {
        return Err(format!(
            "The {} container of {} carries no chapter index",
            container.as_str(),
            source.display()
        ));
    }
    match container {
        Container::Matroska => embed_matroska_stream(&mut src, file_len, dst, chapters)?,
        Container::IsoMp4 | Container::QuickTime => {
            embed_iso_stream(&mut src, file_len, dst, chapters)?
        }
        other => {
            return Err(format!(
                "The {} container carries no chapter index",
                other.as_str()
            ))
        }
    }
    Ok(container)
}

/// Name the container of a byte stream.
fn container_of_path(bytes: &[u8]) -> R<Container> {
    if bytes.len() >= 4 && bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        return Ok(Container::Matroska);
    }
    if bytes.len() >= 12 && bytes[4..8] == *b"ftyp" {
        if &bytes[8..12] == b"qt  " {
            return Ok(Container::QuickTime);
        }
        return Ok(Container::IsoMp4);
    }
    if bytes.len() >= 3 && bytes.starts_with(b"FLV") {
        return Ok(Container::Flv);
    }
    if bytes.first() == Some(&0x47) {
        return Ok(Container::MpegTs);
    }
    Err("The recording does not open with a container this product writes".to_owned())
}

/// Read the chapters a finished recording carries, seeking directly to the
/// chapter metadata without loading the full media file into memory.
pub fn read_chapters(path: &Path) -> R<Vec<Chapter>> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    match container_of_file(&mut file)? {
        Container::Matroska => read_matroska_chapters_file(&mut file, file_len),
        Container::IsoMp4 | Container::QuickTime => {
            let (_, moov_start, moov_end) = find_box_file(&mut file, 0, file_len, b"moov")?
                .ok_or_else(|| "The recording carries no moov box".to_owned())?;
            let (_, udta_start, udta_end) =
                find_box_file(&mut file, moov_start, moov_end, b"udta")?
                    .ok_or_else(|| "The recording carries no chapter index".to_owned())?;
            let (chpl_at, _, chpl_end) =
                find_box_file(&mut file, udta_start, udta_end, b"chpl")?
                    .ok_or_else(|| "The recording carries no chapter index".to_owned())?;
            let chpl_len = usize::try_from(chpl_end - chpl_at)
                .map_err(|_| "The chpl box is too large to read".to_owned())?;
            let chpl_bytes = read_exact_range(&mut file, chpl_at, chpl_len)?;
            interchange_atoms::parse_chpl(&chpl_bytes)
        }
        other => Err(format!(
            "The {} container carries no chapter index",
            other.as_str()
        )),
    }
}

/// Read the chapters of a Matroska file via seeking to its `Chapters` element.
fn read_matroska_chapters_file(file: &mut File, file_len: u64) -> R<Vec<Chapter>> {
    let (_, hdr_id_len, hdr_size, hdr_size_len) = ebml_read_header_file(file, 0, file_len)?;
    let segment_pos = (hdr_id_len + hdr_size_len) as u64 + hdr_size.unwrap_or(0);
    let (_, seg_id_len, seg_size, seg_size_len) =
        ebml_read_header_file(file, segment_pos, file_len)?;
    let segment_start = segment_pos + (seg_id_len + seg_size_len) as u64;
    let limit = match seg_size {
        Some(size) => segment_start
            .checked_add(size)
            .ok_or_else(|| "The Matroska Segment size overflows file offset".to_owned())?
            .min(file_len),
        None => file_len,
    };
    let mut cursor = segment_start;
    while cursor < limit {
        let (id, id_len, size, size_len) = ebml_read_header_file(file, cursor, limit)?;
        let body = cursor + (id_len + size_len) as u64;
        let elem_end = match size {
            Some(sz) => {
                let end = body
                    .checked_add(sz)
                    .ok_or_else(|| "A Matroska element size overflows file offset".to_owned())?;
                if end > limit {
                    return Err("A Matroska element extends past the Segment".to_owned());
                }
                end
            }
            None => limit,
        };
        if id == EBML_CHAPTERS {
            let len = usize::try_from(elem_end - body)
                .map_err(|_| "The Matroska Chapters element is too large".to_owned())?;
            let chapters_body = read_exact_range(file, body, len)?;
            return read_chapter_atoms(&chapters_body, 0, chapters_body.len());
        }
        if size.is_none() {
            break;
        }
        cursor = elem_end;
    }
    Err("The Matroska recording carries no chapter index".to_owned())
}

/// Read the chapters of an in-memory Matroska byte slice.
#[cfg(test)]
fn read_matroska_chapters(bytes: &[u8]) -> R<Vec<Chapter>> {
    let mut position = 0;
    let (header_len, header_size) = ebml_read_element(bytes, position)?;
    position = position
        .checked_add(header_len)
        .and_then(|p| p.checked_add(usize::try_from(header_size.unwrap_or(0)).ok()?))
        .ok_or_else(|| "EBML header size overflows bounds".to_owned())?;
    if position > bytes.len() {
        return Err("The Matroska file ends inside its EBML header".to_owned());
    }
    let (segment_header, segment_size) = ebml_read_element(bytes, position)?;
    let segment_start = position + segment_header;
    let limit = match segment_size {
        Some(size) => segment_start
            .checked_add(usize::try_from(size).map_err(|_| "Segment size overflow".to_owned())?)
            .ok_or_else(|| "Segment size overflow".to_owned())?
            .min(bytes.len()),
        None => bytes.len(),
    };
    let mut cursor = segment_start;
    while cursor < limit {
        let (id, id_len) = ebml_read_id(bytes, cursor)?;
        let (size, size_len) = ebml_read_size(bytes, cursor + id_len)?;
        let body = cursor + id_len + size_len;
        let elem_end = match size {
            Some(sz) => {
                let end = body
                    .checked_add(
                        usize::try_from(sz).map_err(|_| "Element size overflow".to_owned())?,
                    )
                    .ok_or_else(|| "Element size overflow".to_owned())?;
                if end > limit {
                    return Err("A Matroska element extends past the end of the file".to_owned());
                }
                end
            }
            None => limit,
        };
        if id == EBML_CHAPTERS {
            return read_chapter_atoms(bytes, body, elem_end);
        }
        if size.is_none() {
            break;
        }
        cursor = elem_end;
    }
    Err("The Matroska recording carries no chapter index".to_owned())
}

/// Read every `ChapterAtom` of a Matroska `Chapters` element. The atoms sit
/// inside `EditionEntry` elements rather than under the element itself.
fn read_chapter_atoms(bytes: &[u8], start: usize, end: usize) -> R<Vec<Chapter>> {
    if end > bytes.len() || start > end {
        return Err("The Matroska Chapters element is truncated".to_owned());
    }
    let mut chapters = Vec::new();
    let mut cursor = start;
    while cursor < end {
        let (id, id_len) = ebml_read_id(bytes, cursor)?;
        let (size, size_len) = ebml_read_size(bytes, cursor + id_len)?;
        let body = cursor + id_len + size_len;
        let elem_end = match size {
            Some(sz) => {
                let end_pos = body
                    .checked_add(
                        usize::try_from(sz).map_err(|_| "Edition size overflow".to_owned())?,
                    )
                    .ok_or_else(|| "Edition size overflow".to_owned())?;
                if end_pos > end {
                    return Err("A Matroska EditionEntry is truncated".to_owned());
                }
                end_pos
            }
            None => end,
        };
        if id == EBML_EDITION_ENTRY {
            chapters.extend(read_edition_chapters(bytes, body, elem_end)?);
        }
        if size.is_none() {
            break;
        }
        cursor = elem_end;
    }
    Ok(chapters)
}

/// Read every `ChapterAtom` of one Matroska `EditionEntry`. Its chapter times
/// are nanoseconds; the module's chapters are milliseconds.
fn read_edition_chapters(bytes: &[u8], start: usize, end: usize) -> R<Vec<Chapter>> {
    if end > bytes.len() || start > end {
        return Err("The Matroska EditionEntry is truncated".to_owned());
    }
    let mut chapters = Vec::new();
    let mut cursor = start;
    while cursor < end {
        let (id, id_len) = ebml_read_id(bytes, cursor)?;
        let (size, size_len) = ebml_read_size(bytes, cursor + id_len)?;
        let body = cursor + id_len + size_len;
        let elem_end = match size {
            Some(sz) => {
                let end_pos = body
                    .checked_add(
                        usize::try_from(sz).map_err(|_| "ChapterAtom size overflow".to_owned())?,
                    )
                    .ok_or_else(|| "ChapterAtom size overflow".to_owned())?;
                if end_pos > end {
                    return Err("A Matroska ChapterAtom is truncated".to_owned());
                }
                end_pos
            }
            None => end,
        };
        if id == EBML_CHAPTER_ATOM {
            let mut at_ms = None;
            let mut label = None;
            let mut inner = body;
            while inner < elem_end {
                let (inner_id, inner_id_len) = ebml_read_id(bytes, inner)?;
                let (inner_size, inner_size_len) = ebml_read_size(bytes, inner + inner_id_len)?;
                let inner_body = inner + inner_id_len + inner_size_len;
                let inner_end = match inner_size {
                    Some(sz) => {
                        let end_pos = inner_body
                            .checked_add(
                                usize::try_from(sz)
                                    .map_err(|_| "Chapter child overflow".to_owned())?,
                            )
                            .ok_or_else(|| "Chapter child overflow".to_owned())?;
                        if end_pos > elem_end {
                            return Err("A Matroska ChapterAtom child is truncated".to_owned());
                        }
                        end_pos
                    }
                    None => elem_end,
                };
                if inner_id == EBML_CHAPTER_TIME_START {
                    at_ms = Some(ebml_uint(bytes, inner_body, inner_end)? / 1_000_000);
                } else if inner_id == EBML_CHAPTER_DISPLAY {
                    let mut held = inner_body;
                    while held < inner_end {
                        let (display_id, display_id_len) = ebml_read_id(bytes, held)?;
                        let (display_size, display_size_len) =
                            ebml_read_size(bytes, held + display_id_len)?;
                        let display_body = held + display_id_len + display_size_len;
                        let display_end = match display_size {
                            Some(sz) => {
                                let end_pos = display_body
                                    .checked_add(
                                        usize::try_from(sz)
                                            .map_err(|_| "ChapterDisplay overflow".to_owned())?,
                                    )
                                    .ok_or_else(|| "ChapterDisplay overflow".to_owned())?;
                                if end_pos > inner_end {
                                    return Err(
                                        "A Matroska ChapterDisplay child is truncated".to_owned()
                                    );
                                }
                                end_pos
                            }
                            None => inner_end,
                        };
                        if display_id == EBML_CHAPTER_STRING {
                            label = Some(
                                String::from_utf8_lossy(&bytes[display_body..display_end])
                                    .into_owned(),
                            );
                        }
                        if display_size.is_none() {
                            break;
                        }
                        held = display_end;
                    }
                }
                if inner_size.is_none() {
                    break;
                }
                inner = inner_end;
            }
            let at_ms = at_ms.ok_or_else(|| "A Matroska chapter names no start".to_owned())?;
            let label = label.ok_or_else(|| "A Matroska chapter names no label".to_owned())?;
            chapters.push(Chapter {
                start_ms: at_ms,
                label,
            });
        }
        if size.is_none() {
            break;
        }
        cursor = elem_end;
    }
    Ok(chapters)
}

/// Read one unsigned integer element.
fn ebml_uint(bytes: &[u8], start: usize, end: usize) -> R<u64> {
    if start > end || end > bytes.len() {
        return Err("The file ends inside an EBML unsigned integer".to_owned());
    }
    if end - start > 8 {
        return Err(format!(
            "An EBML unsigned integer is {} bytes wide, past the 8-byte limit",
            end - start
        ));
    }
    let mut value = 0u64;
    for byte in &bytes[start..end] {
        value = (value << 8) | u64::from(*byte);
    }
    Ok(value)
}

/// Compare two filesystem paths semantically (resolving symlinks, `.`, `..`,
/// and relative prefixes) even when the destination does not yet exist.
fn same_path(left: &Path, right: &Path) -> bool {
    fn resolve(path: &Path) -> PathBuf {
        if let Ok(canon) = fs::canonicalize(path) {
            return canon;
        }
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        };
        if let (Some(parent), Some(name)) = (abs.parent(), abs.file_name()) {
            if let Ok(canon_parent) = fs::canonicalize(parent) {
                return canon_parent.join(name);
            }
        }
        let mut normalized = PathBuf::new();
        for comp in abs.components() {
            match comp {
                std::path::Component::CurDir => {}
                std::path::Component::ParentDir => {
                    normalized.pop();
                }
                other => normalized.push(other.as_os_str()),
            }
        }
        normalized
    }
    resolve(left) == resolve(right)
}

/// Write the chapters of `chapters` into `output`, leaving `source` alone.
///
/// This is the offline action: a recording that has already finished is given
/// its chapters in a new file, and the file it came from is not touched.
pub fn embed_chapters(source: &Path, output: &Path, chapters: &[Chapter]) -> R<Value> {
    if chapters.is_empty() {
        return Err("No chapter markers were supplied to embed".to_owned());
    }
    interchange_atoms::validate_chapters(chapters)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let temporary = journal_temporary(output);
    let container = {
        let mut dst =
            File::create(&temporary).map_err(|e| format!("{}: {e}", temporary.display()))?;
        let res = embed_chapters_stream(source, &mut dst, chapters).and_then(|c| {
            dst.sync_all()
                .map_err(|e| format!("{}: {e}", temporary.display()))?;
            Ok(c)
        });
        match res {
            Ok(c) => c,
            Err(err) => {
                drop(dst);
                let _ = fs::remove_file(&temporary);
                return Err(err);
            }
        }
    };
    let written = match read_chapters(&temporary) {
        Ok(read) if read == chapters => read,
        Ok(_) => {
            let _ = fs::remove_file(&temporary);
            return Err(format!(
                "{} does not read back the {} chapters it was written with",
                output.display(),
                chapters.len()
            ));
        }
        Err(err) => {
            let _ = fs::remove_file(&temporary);
            return Err(err);
        }
    };
    if let Err(err) = fs::rename(&temporary, output) {
        let _ = fs::remove_file(&temporary);
        return Err(format!("{}: {err}", output.display()));
    }
    sync_directory(output.parent());
    Ok(json!({
        "output": output.display().to_string(),
        "container": container.as_str(),
        "chapters": chapters.len(),
        "chapter_list": written.iter().map(|chapter| json!({
            "start_ms": chapter.start_ms,
            "label": chapter.label,
        })).collect::<Vec<Value>>(),
    }))
}

/// Close a recording whose writer is not the product media sink: the markers
/// the journal holds become chapters in the finished file, and the journal is
/// finalised. The number of chapters written is reported.
pub fn finalize_recording(session: &SharedMarkers, output: &Path) -> R<usize> {
    let outcome: R<usize> = (|| {
        let (embed, chapters) = {
            let held = session
                .lock()
                .map_err(|_| "The marker session is busy".to_owned())?;
            if !held.settings().embed_on_stop {
                (false, Vec::new())
            } else {
                let duration_ms = media_duration_ms(output)?;
                (true, held.chapters_for(0, duration_ms)?)
            }
        };
        let mut written = 0;
        if embed && !chapters.is_empty() && container_of(output)?.carries_chapters() {
            written = embed_in_place(output, &chapters)?;
        }
        Ok(written)
    })();
    match outcome {
        Ok(written) => {
            let stop_res = match session.lock() {
                Ok(mut held) => held.stop(written),
                Err(_) => Err("The marker session is busy".to_owned()),
            };
            clear_if_same(session);
            stop_res?;
            Ok(written)
        }
        Err(err) => {
            if let Ok(mut held) = session.lock() {
                held.mark_stopped();
            }
            clear_if_same(session);
            Err(err)
        }
    }
}

/// Write the chapters into a recording that is already finished, in place.
///
/// The finished file is written beside itself via streaming I/O and renamed
/// over the original, so a crash mid-write leaves the recording whole.
pub fn embed_in_place(path: &Path, chapters: &[Chapter]) -> R<usize> {
    if chapters.is_empty() {
        return Ok(0);
    }
    interchange_atoms::validate_chapters(chapters)?;
    let temporary = journal_temporary(path);
    {
        let mut dst =
            File::create(&temporary).map_err(|e| format!("{}: {e}", temporary.display()))?;
        let res = embed_chapters_stream(path, &mut dst, chapters).and_then(|_| {
            dst.sync_all()
                .map_err(|e| format!("{}: {e}", temporary.display()))
        });
        if let Err(err) = res {
            drop(dst);
            let _ = fs::remove_file(&temporary);
            return Err(err);
        }
    }
    match read_chapters(&temporary) {
        Ok(read) if read == chapters => {}
        Ok(_) => {
            let _ = fs::remove_file(&temporary);
            return Err(format!(
                "{} does not read back the {} chapters it was written with",
                path.display(),
                chapters.len()
            ));
        }
        Err(err) => {
            let _ = fs::remove_file(&temporary);
            return Err(err);
        }
    }
    if let Err(err) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(format!("{}: {err}", path.display()));
    }
    sync_directory(path.parent());
    Ok(chapters.len())
}

/// The scratch name a finished recording is written to before it is renamed.
fn journal_temporary(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".chapters.tmp");
    PathBuf::from(name)
}

/// The recordings under `directory` whose journal was never closed.
pub fn unfinished_recordings(directory: &Path) -> R<Vec<Value>> {
    let entries = fs::read_dir(directory).map_err(|e| format!("{}: {e}", directory.display()))?;
    let mut found = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .strip_suffix(".markers")
            .unwrap_or_default()
            .to_owned();
        if stem.is_empty() {
            continue;
        }
        let journal = MarkerJournal::open_path(&path)?;
        let held = journal.read()?;
        if held.finalized {
            continue;
        }
        // The media a journal describes is the file of the same stem in the
        // same directory; which container it is, the bytes decide.
        let media = match find_media(directory, &stem) {
            Some(media) => media,
            None => PathBuf::from(directory.join(format!("{stem}.mp4"))),
        };
        found.push(json!({
            "recording": media.display().to_string(),
            "journal": path.display().to_string(),
            "media_present": media.is_file(),
            "marker_count": held.markers.len(),
            "markers": held.markers.iter().map(Marker::to_json).collect::<Vec<Value>>(),
            "pauses": held.pauses.iter().map(|span| json!({
                "start_ms": span.start_ms,
                "end_ms": span.end_ms,
            })).collect::<Vec<Value>>(),
        }));
    }
    found.sort_by(|left, right| {
        left["recording"]
            .as_str()
            .unwrap_or_default()
            .cmp(right["recording"].as_str().unwrap_or_default())
    });
    Ok(found)
}

/// The recording file whose stem a journal stands for.
fn find_media(directory: &Path, stem: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(directory).ok()?;
    let mut found = None;
    for entry in entries.flatten() {
        let path = entry.path();
        let is_media = path.is_file()
            && path.file_stem().and_then(|s| s.to_str()) == Some(stem)
            && path.extension().and_then(|e| e.to_str()) != Some("json");
        if is_media && found.is_none() {
            found = Some(path);
        }
    }
    found
}

/// Optional binary-registered crash-safe ISO MP4 recovery hook (backed by
/// `crash_safe_mp4::inspect` + `crash_safe_mp4::recover` in the product binary).
/// Returns `Ok(Some(duration_ms))` when surviving fragments were collapsed into
/// a playable faststart MP4, or `Ok(None)` when zero decodable samples survived.
pub type FragmentedIsoSalvager = fn(&Path) -> R<Option<u64>>;

static FRAGMENTED_ISO_SALVAGER: OnceLock<FragmentedIsoSalvager> = OnceLock::new();

/// Register the binary's crash-safe fragmented ISO MP4 recovery function so
/// `recover(finalize=true)` collapses crashed `hybrid_mp4` / `fmp4` fragments
/// (including leading whole samples of a torn `mdat`) into a faststart MP4.
pub fn register_fragmented_iso_salvager(salvager: FragmentedIsoSalvager) {
    let _ = FRAGMENTED_ISO_SALVAGER.set(salvager);
}

/// Inspect and, when fragmented or torn, salvage an ISO MP4 / QuickTime
/// recording in place before chapter embedding. Returns `(duration_ms, playable)`.
fn salvage_iso_media(media: &Path) -> R<(u64, bool)> {
    let mut file = File::open(media).map_err(|e| format!("{}: {e}", media.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", media.display()))?
        .len();
    let mut moov_loc: Option<(u64, u64)> = None;
    let mut has_moof = false;
    let mut has_torn_tail = false;
    let mut last_complete_end = 0u64;
    let mut pending_moof_start: Option<u64> = None;
    let mut pos = 0u64;
    while pos + 8 <= file_len {
        let Some((header, size, tag)) = iso_box_file_tolerant(&mut file, pos, file_len)? else {
            has_torn_tail = true;
            break;
        };
        let Some(box_end) = pos.checked_add(size) else {
            has_torn_tail = true;
            break;
        };
        if box_end > file_len {
            has_torn_tail = true;
            break;
        }
        if &tag == b"moov" && moov_loc.is_none() {
            moov_loc = Some((pos + header, box_end));
            last_complete_end = box_end;
        } else if &tag == b"moof" {
            has_moof = true;
            pending_moof_start = Some(pos);
        } else if &tag == b"mdat" {
            pending_moof_start = None;
            last_complete_end = box_end;
        } else if pending_moof_start.is_none() {
            last_complete_end = box_end;
        }
        pos = box_end;
    }
    if pos < file_len || pending_moof_start.is_some() {
        has_torn_tail = true;
    }
    let Some((moov_start, moov_end)) = moov_loc else {
        return Ok((0, false));
    };
    let has_mvex = find_box_file(&mut file, moov_start, moov_end, b"mvex")?.is_some();

    if has_mvex || has_moof || has_torn_tail {
        drop(file);
        if let Some(salvager) = FRAGMENTED_ISO_SALVAGER.get() {
            let Some(recovered_ms) = salvager(media)? else {
                return Ok((0, false));
            };
            sync_directory(media.parent());
            let measured_ms = media_duration_ms(media)?;
            let duration_ms = measured_ms.max(recovered_ms);
            return Ok((duration_ms, duration_ms > 0));
        }

        // Library-only fallback when no binary crash_safe_mp4 salvager is
        // registered: verify surviving fragment duration and trim any torn tail
        // back to the last complete fragment boundary before embedding.
        let mut src = File::open(media).map_err(|e| format!("{}: {e}", media.display()))?;
        let duration_ms =
            iso_fragmented_duration_ms(&mut src, last_complete_end, moov_start, moov_end)?;
        if duration_ms == 0 {
            return Ok((0, false));
        }
        if has_torn_tail && last_complete_end < file_len {
            let temporary = journal_temporary(media);
            {
                let mut dst = File::create(&temporary)
                    .map_err(|e| format!("{}: {e}", temporary.display()))?;
                let res = (|| -> R<()> {
                    let mut scanner = ProvenanceScanner::new();
                    copy_range_checked(&mut src, &mut dst, 0, last_complete_end, &mut scanner)?;
                    dst.sync_all()
                        .map_err(|e| format!("{}: {e}", temporary.display()))
                })();
                if let Err(err) = res {
                    drop(dst);
                    let _ = fs::remove_file(&temporary);
                    return Err(err);
                }
            }
            drop(src);
            if let Err(err) = fs::rename(&temporary, media) {
                let _ = fs::remove_file(&temporary);
                return Err(format!("{}: {err}", media.display()));
            }
            sync_directory(media.parent());
        }
        return Ok((duration_ms, true));
    }

    drop(file);
    let duration_ms = media_duration_ms(media)?;
    Ok((duration_ms, duration_ms > 0))
}

/// Inspect and, when unfinalized or torn, salvage a Matroska recording in place
/// before chapter embedding (patching `Info.Duration`, dropping any torn
/// trailing bytes, and writing a definite `Segment` size). Returns
/// `(duration_ms, playable)`.
fn salvage_matroska_media(media: &Path) -> R<(u64, bool)> {
    let mut src = File::open(media).map_err(|e| format!("{}: {e}", media.display()))?;
    let file_len = src
        .metadata()
        .map_err(|e| format!("{}: {e}", media.display()))?
        .len();
    let insp = inspect_matroska_file(&mut src, file_len)?;
    let (Some((info_start, info_body_start, info_end)), Some(meta)) =
        (insp.info_range, insp.info_meta)
    else {
        return Ok((0, false));
    };

    let info_ms = meta.duration_ms.unwrap_or(0);
    if info_ms > 0 && !insp.segment_size_unknown && !insp.has_torn_tail {
        return Ok((info_ms, true));
    }

    if insp.cluster_count == 0 || insp.block_count == 0 {
        return Ok((0, false));
    }

    let duration_ms = if info_ms > 0 {
        info_ms
    } else {
        insp.scanned_duration_ms.max(1)
    };
    let duration_ticks = (duration_ms as f64) * 1_000_000.0 / (meta.timestamp_scale_ns as f64);

    let (mut edits, info_delta) = match meta.duration_val_rel {
        Some((rel_off, 8)) => (
            vec![(
                info_body_start + rel_off as u64,
                info_body_start + rel_off as u64 + 8,
                duration_ticks.to_be_bytes().to_vec(),
            )],
            0i64,
        ),
        Some((rel_off, 4)) => (
            vec![(
                info_body_start + rel_off as u64,
                info_body_start + rel_off as u64 + 4,
                (duration_ticks as f32).to_be_bytes().to_vec(),
            )],
            0i64,
        ),
        _ => {
            let info_len = usize::try_from(info_end - info_body_start)
                .map_err(|_| "The Matroska Info element is too large".to_owned())?;
            let mut new_info_body = read_exact_range(&mut src, info_body_start, info_len)?;
            new_info_body.extend_from_slice(&[0x44, 0x89, 0x88]);
            new_info_body.extend_from_slice(&duration_ticks.to_be_bytes());
            let new_info = ebml_element(0x15_49_A966, &new_info_body);
            converge_matroska_index_edits(
                &mut src,
                insp.segment_start,
                Some((info_start, info_end, new_info)),
                &insp.seek_head_ranges,
                &insp.cues_ranges,
            )?
        }
    };

    let copy_end = insp.last_complete_end;
    let new_seg_len_i128 =
        i128::from(copy_end.saturating_sub(insp.segment_start)) + i128::from(info_delta);
    if new_seg_len_i128 < 0 {
        return Err("Salvaged Matroska segment size moved below zero".to_owned());
    }
    let new_seg_len = new_seg_len_i128 as u64;
    if let Ok(seg_sz_bytes) = encode_ebml_size_fixed(new_seg_len, insp.segment_size_len) {
        edits.push((
            insp.segment_size_pos,
            insp.segment_size_pos + insp.segment_size_len as u64,
            seg_sz_bytes,
        ));
    }
    edits.sort_by_key(|(start, _, _)| *start);

    let temporary = journal_temporary(media);
    {
        let mut dst =
            File::create(&temporary).map_err(|e| format!("{}: {e}", temporary.display()))?;
        let res = (|| -> R<()> {
            let mut scanner = ProvenanceScanner::new();
            let mut written_up_to = 0u64;
            for (edit_start, edit_end, replacement) in edits {
                if edit_start < written_up_to {
                    return Err("Overlapping Matroska salvage edits".to_owned());
                }
                copy_range_checked(
                    &mut src,
                    &mut dst,
                    written_up_to,
                    edit_start - written_up_to,
                    &mut scanner,
                )?;
                write_chunk_checked(&mut dst, &replacement, &mut scanner)?;
                written_up_to = edit_end;
            }
            copy_range_checked(
                &mut src,
                &mut dst,
                written_up_to,
                copy_end - written_up_to,
                &mut scanner,
            )?;
            dst.sync_all()
                .map_err(|e| format!("{}: {e}", temporary.display()))
        })();
        if let Err(err) = res {
            drop(dst);
            let _ = fs::remove_file(&temporary);
            return Err(err);
        }
    }
    drop(src);
    if let Err(err) = fs::rename(&temporary, media) {
        let _ = fs::remove_file(&temporary);
        return Err(format!("{}: {err}", media.display()));
    }
    sync_directory(media.parent());
    Ok((duration_ms, true))
}

/// Finalize the recordings under `directory` whose journal was never closed:
/// crash-safe fragmented MP4 / unfinalized Matroska media is salvaged first,
/// then every marker the surviving media holds is written into the file as a
/// chapter. Zero-frame unrecoverable media is reported truthfully and its
/// unfinished journal is preserved rather than sealed as finalized with zero
/// chapters.
pub fn salvage_recordings(directory: &Path) -> R<Value> {
    let recordings = unfinished_recordings(directory)?;
    let mut finalized = Vec::new();
    for recording in &recordings {
        let Some(media) = recording["recording"].as_str() else {
            continue;
        };
        let media = Path::new(media);
        if !media.is_file() {
            finalized.push(json!({
                "recording": media.display().to_string(),
                "chapters": 0,
                "recovered": false,
                "note": "the media is gone, so its markers go with it",
            }));
            continue;
        }
        // The journal a recording carries is the one its own media names, so
        // the salvage path derives it from the media it is about to write into
        // rather than from a stored string another recording could have taken.
        let journal = MarkerJournal::open(media)?;
        let held = journal.read()?;
        let (duration_ms, playable) = match container_of(media)? {
            Container::IsoMp4 | Container::QuickTime => salvage_iso_media(media)?,
            Container::Matroska => salvage_matroska_media(media)?,
            other => {
                return Err(format!(
                    "The {} container of {} carries no duration a marker can be measured against",
                    other.as_str(),
                    media.display()
                ));
            }
        };
        if !playable {
            finalized.push(json!({
                "recording": media.display().to_string(),
                "chapters": 0,
                "duration_ms": 0,
                "recovered": false,
                "note": "the media holds no decodable frames or clusters to salvage; journal left open",
            }));
            continue;
        }
        // A marker survives exactly when the media it points at does.
        let mut sorted: Vec<(u64, u64, String)> = held
            .markers
            .iter()
            .filter(|marker| marker.at_ms <= duration_ms)
            .map(|marker| (marker.at_ms, marker.id, marker.label.clone()))
            .collect();
        sorted.sort_by_key(|(at_ms, id, _)| (*at_ms, *id));
        let mut chapters: Vec<Chapter> = Vec::with_capacity(sorted.len());
        for (at_ms, _, label) in sorted {
            if let Some(last) = chapters.last_mut() {
                if last.start_ms == at_ms {
                    last.label = label;
                    continue;
                }
            }
            chapters.push(Chapter {
                start_ms: at_ms,
                label,
            });
        }
        let written = embed_in_place(media, &chapters)?;
        journal.append_final(written)?;
        finalized.push(json!({
            "recording": media.display().to_string(),
            "chapters": written,
            "duration_ms": duration_ms,
            "recovered": true,
        }));
    }
    Ok(json!({
        "directory": directory.display().to_string(),
        "unfinished": recordings.len(),
        "finalized": finalized,
    }))
}

/// The offline actions: give a finished recording chapters, and recover the
/// recordings a crash left unfinished.
fn offline_action(input: &Value) -> R<Value> {
    let object = input
        .as_object()
        .ok_or_else(|| "The live chapter marker request must be an object".to_owned())?;
    check_fields(
        object,
        &[
            "action",
            "source",
            "output",
            "markers",
            "journal",
            "directory",
            "finalize",
        ],
        &["action"],
    )?;
    let action = object["action"].as_str().unwrap_or_default();
    match action {
        "embed_chapters" => {
            let source = object
                .get("source")
                .and_then(Value::as_str)
                .ok_or_else(|| "The embed request carries no source recording".to_owned())?;
            let output = object
                .get("output")
                .and_then(Value::as_str)
                .ok_or_else(|| "The embed request carries no output file".to_owned())?;
            let source_path = Path::new(source);
            let output_path = Path::new(output);
            if same_path(source_path, output_path) {
                return Err(
                    "The output file is the source recording; a new file is written beside it"
                        .to_owned(),
                );
            }
            let chapters = match (object.get("markers"), object.get("journal")) {
                (Some(_), Some(_)) => {
                    return Err(
                        "The embed request must carry either markers or a journal, not both"
                            .to_owned(),
                    )
                }
                (Some(Value::Array(markers)), None) => {
                    let mut held = Vec::with_capacity(markers.len());
                    for marker in markers {
                        let marker = Marker::from_value(marker)?;
                        held.push(Chapter {
                            start_ms: marker.at_ms,
                            label: marker.label,
                        });
                    }
                    held.sort_by_key(|chapter| chapter.start_ms);
                    held
                }
                (None, Some(Value::String(path))) => {
                    let journal = MarkerJournal::open_path(Path::new(path))?;
                    let held = journal.read()?;
                    let mut chapters: Vec<Chapter> = held
                        .markers
                        .iter()
                        .map(|marker| Chapter {
                            start_ms: marker.at_ms,
                            label: marker.label.clone(),
                        })
                        .collect();
                    chapters.sort_by_key(|chapter| chapter.start_ms);
                    chapters
                }
                (Some(other), _) => {
                    return Err(format!(
                        "The markers of the embed request are {}, not an array",
                        kind_of(other)
                    ))
                }
                (None, Some(other)) => {
                    return Err(format!(
                        "The journal of the embed request is {}, not a path",
                        kind_of(other)
                    ))
                }
                (None, None) => {
                    return Err("The embed request carries neither markers nor a journal".to_owned())
                }
            };
            embed_chapters(source_path, output_path, &chapters)
        }
        "recover" => {
            let directory = object
                .get("directory")
                .and_then(Value::as_str)
                .ok_or_else(|| "The recover request carries no directory".to_owned())?;
            let directory = Path::new(directory);
            if !directory.is_dir() {
                return Err(format!("{} is not a directory", directory.display()));
            }
            let finalize = object.get("finalize").and_then(Value::as_bool);
            match finalize {
                Some(false) | None => Ok(json!({
                    "directory": directory.display().to_string(),
                    "recordings": unfinished_recordings(directory)?,
                })),
                Some(true) => salvage_recordings(directory),
            }
        }
        other => Err(format!("The offline action {other:?} is not known")),
    }
}

/// Run one live chapter marker action.
///
/// `live` is the session of the recording this process serves; `None` means no
/// recording is running here. The action then runs against a session with no
/// recording behind it, so every action that changes the recording is refused
/// by the recording check the session itself holds, and `status` reports the
/// state a control surface sees before the first recording starts.
pub fn operation(input: &Value, live: Option<SharedMarkers>) -> R<Value> {
    let object = input
        .as_object()
        .ok_or_else(|| "The live chapter marker request must be an object".to_owned())?;
    let action = object
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| "The live chapter marker request carries no action".to_owned())?;
    match action {
        "embed_chapters" | "recover" => offline_action(input),
        "add_marker" | "list_markers" | "rename_marker" | "remove_marker" | "split_now"
        | "status" | "pause" | "resume" => {
            let session = live.unwrap_or_else(|| LiveMarkerSession::idle(LiveSettings::default()));
            live_action(&session, action, object)
        }
        other => Err(format!(
            "The live chapter marker action {other:?} is not known"
        )),
    }
}

/// Run one live action against the recording this process serves.
pub fn live_action(session: &SharedMarkers, action: &str, object: &Map<String, Value>) -> R<Value> {
    match action {
        "add_marker" => {
            check_fields(
                object,
                &["action", "label", "metadata", "source"],
                &["action"],
            )?;
            let label = match object.get("label") {
                None | Some(Value::Null) => None,
                Some(Value::String(text)) => Some(text.as_str()),
                Some(other) => {
                    return Err(format!(
                        "The marker label is {}, not a string",
                        kind_of(other)
                    ))
                }
            };
            let metadata = object.get("metadata");
            let source = match object.get("source") {
                None | Some(Value::Null) => MarkerSource::Rpc,
                Some(Value::String(text)) => MarkerSource::parse(text).ok_or_else(|| {
                    format!(
                        "The marker source {text:?} is not one of the known sources: {}",
                        MarkerSource::ALL.join(", ")
                    )
                })?,
                Some(other) => {
                    return Err(format!(
                        "The marker source is {}, not a string",
                        kind_of(other)
                    ))
                }
            };
            let mut held = session.lock().map_err(|_| "The marker session is busy")?;
            let marker = held.add_marker(label, metadata, source)?;
            Ok(json!({
                "action": "add_marker",
                "marker": marker.to_json(),
                "marker_count": held.list_markers()?.len(),
            }))
        }
        "list_markers" => {
            check_fields(object, &["action"], &["action"])?;
            let held = session.lock().map_err(|_| "The marker session is busy")?;
            let markers = held.list_markers()?;
            Ok(json!({
                "action": "list_markers",
                "recording": held.output().map(|path| path.display().to_string()),
                "marker_count": markers.len(),
                "markers": markers.iter().map(Marker::to_json).collect::<Vec<Value>>(),
            }))
        }
        "rename_marker" => {
            check_fields(
                object,
                &["action", "id", "label"],
                &["action", "id", "label"],
            )?;
            let id = object["id"]
                .as_u64()
                .ok_or_else(|| "The rename request carries no marker id".to_owned())?;
            let label = object["label"]
                .as_str()
                .ok_or_else(|| "The rename request carries no label".to_owned())?;
            let mut held = session.lock().map_err(|_| "The marker session is busy")?;
            let marker = held.rename_marker(id, label)?;
            Ok(json!({
                "action": "rename_marker",
                "marker": marker.to_json(),
            }))
        }
        "remove_marker" => {
            check_fields(object, &["action", "id"], &["action", "id"])?;
            let id = object["id"]
                .as_u64()
                .ok_or_else(|| "The remove request carries no marker id".to_owned())?;
            let mut held = session.lock().map_err(|_| "The marker session is busy")?;
            let marker = held.remove_marker(id)?;
            Ok(json!({
                "action": "remove_marker",
                "marker": marker.to_json(),
                "marker_count": held.list_markers()?.len(),
            }))
        }
        "split_now" => {
            check_fields(object, &["action"], &["action"])?;
            let held = session.lock().map_err(|_| "The marker session is busy")?;
            if !held.recording() {
                return Err("No recording is running".to_owned());
            }
            let mode = held.settings.split_mode.clone();
            if mode != "manual" {
                return Err(format!(
                    "The recording splits on {mode}; a manual split needs output.split_mode set to manual"
                ));
            }
            if !held.split_supported() {
                return Err(
                    "The active recording backend does not support live segment splitting; restart with output.split_mode set to manual"
                        .to_owned(),
                );
            }
            let output = held
                .output()
                .ok_or_else(|| "The recording carries no output file".to_owned())?
                .to_path_buf();
            let at_ms = held.now_ms();
            held.request_split();
            Ok(json!({
                "action": "split_now",
                "at_ms": at_ms,
                "output": output.display().to_string(),
            }))
        }
        "pause" => {
            check_fields(object, &["action"], &["action"])?;
            let (controller, pause_enabled) = {
                let held = session.lock().map_err(|_| "The marker session is busy")?;
                held.require_recording()?;
                (held.pause_controller(), held.settings().pause_enabled)
            };
            if let Some(controller) = controller {
                crate::recording_pause::perform_action(
                    &controller,
                    PauseAction::Pause,
                    pause_enabled,
                )?;
                let mut held = session.lock().map_err(|_| "The marker session is busy")?;
                held.sync_pause_state(PauseState::Paused)?;
                Ok(json!({ "action": "pause", "paused_ms": held.paused_ms() }))
            } else {
                let mut held = session.lock().map_err(|_| "The marker session is busy")?;
                held.pause()?;
                Ok(json!({ "action": "pause", "paused_ms": held.paused_ms() }))
            }
        }
        "resume" => {
            check_fields(object, &["action"], &["action"])?;
            let (controller, pause_enabled) = {
                let held = session.lock().map_err(|_| "The marker session is busy")?;
                held.require_recording()?;
                (held.pause_controller(), held.settings().pause_enabled)
            };
            if let Some(controller) = controller {
                crate::recording_pause::perform_action(
                    &controller,
                    PauseAction::Resume,
                    pause_enabled,
                )?;
                let mut held = session.lock().map_err(|_| "The marker session is busy")?;
                held.sync_pause_state(PauseState::Recording)?;
                Ok(json!({ "action": "resume", "paused_ms": held.paused_ms() }))
            } else {
                let mut held = session.lock().map_err(|_| "The marker session is busy")?;
                held.resume()?;
                Ok(json!({ "action": "resume", "paused_ms": held.paused_ms() }))
            }
        }
        "status" => {
            check_fields(object, &["action"], &["action"])?;
            let held = session.lock().map_err(|_| "The marker session is busy")?;
            let mut status = held.status();
            status["action"] = json!("status");
            Ok(status)
        }
        other => Err(format!("The live action {other:?} is not known")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ebml_write_size_eight_byte_vint_round_trips() {
        let mut buf = Vec::new();
        ebml_write_size(&mut buf, 0x20_0000);
        let (decoded, width) = ebml_read_size(&buf, 0).expect("valid EBML size");
        assert_eq!(decoded, Some(0x20_0000));
        assert_eq!(width, buf.len());

        let mut wide = Vec::new();
        ebml_write_size(&mut wide, 0x1000_0000);
        let (decoded_wide, width_wide) = ebml_read_size(&wide, 0).expect("valid 8-byte EBML size");
        assert_eq!(decoded_wide, Some(0x1000_0000));
        assert_eq!(width_wide, 8);
        assert_eq!(wide[0], 0x01);
    }

    #[test]
    fn grow_ebml_size_preserves_marker_bit_across_all_widths() {
        for width in 1..=8usize {
            let initial: u64 = 10;
            let mut raw = initial.to_be_bytes();
            raw[8 - width] |= 0x80u8 >> (width - 1);
            let mut field = raw[8 - width..8].to_vec();
            grow_ebml_size(&mut field, 0, 25).expect("grow_ebml_size succeeds");
            let (decoded, decoded_width) =
                ebml_read_size(&field, 0).expect("marker bit preserved after grow");
            assert_eq!(decoded_width, width, "width={width}");
            assert_eq!(decoded, Some(35), "width={width}");
        }
    }

    #[test]
    fn truncated_matroska_returns_err_without_panicking() {
        // Valid EBML header + Segment + Chapters + EditionEntry + ChapterAtom
        // whose ChapterDisplay claims 200 bytes past EOF.
        let truncated: Vec<u8> = vec![
            0x1A, 0x45, 0xDF, 0xA3, 0x80, // EBML empty
            0x18, 0x53, 0x80, 0x67, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xFF, // Segment unknown
            0x10, 0x43, 0xA7, 0x70, 0x90, // Chapters (16 bytes declared, truncated)
            0x45, 0xB9, 0x8E, // EditionEntry
            0xB6, 0x8C, // ChapterAtom
            0x91, 0x81, 0x00, // ChapterTimeStart = 0
            0x80, 0x88, // ChapterDisplay
            0x85, 0xC0, b'X', // ChapterString claims 64 bytes, only 1 present
        ];
        assert!(read_matroska_chapters(&truncated).is_err());
    }

    #[test]
    fn grow_box_preserves_eof_zero_size_box() {
        let mut box_bytes = vec![0, 0, 0, 0, b'm', b'o', b'o', b'v', 1, 2, 3, 4];
        grow_box(&mut box_bytes, 0, 40).expect("grow_box on size=0 succeeds");
        assert_eq!(
            &box_bytes[0..4],
            &[0, 0, 0, 0],
            "size=0 box must remain size=0"
        );
    }

    #[test]
    fn chapters_for_includes_marker_at_exact_end_ms() {
        let mut session = LiveMarkerSession {
            output: None,
            journal: None,
            recording: true,
            started_at: Some(Instant::now()),
            split: Arc::new(AtomicBool::new(false)),
            split_supported: true,
            paused: false,
            pauses: Vec::new(),
            pause_controller: None,
            markers: vec![
                Marker {
                    id: 1,
                    at_ms: 0,
                    label: "Start".into(),
                    source: MarkerSource::Rpc,
                    metadata: None,
                },
                Marker {
                    id: 2,
                    at_ms: 1000,
                    label: "Boundary".into(),
                    source: MarkerSource::Rpc,
                    metadata: None,
                },
            ],
            next_id: 3,
            segments: Vec::new(),
            settings: LiveSettings::default(),
        };
        let chapters = session
            .chapters_for(0, 1000)
            .expect("chapters_for succeeds");
        assert_eq!(
            chapters.len(),
            2,
            "marker at exact end_ms must not be dropped"
        );
        assert_eq!(chapters[1].start_ms, 1000);
        session.recording = false;
    }

    #[test]
    fn segment_split_partition_has_no_gap_and_no_overlap() {
        let session = LiveMarkerSession {
            output: None,
            journal: None,
            recording: true,
            started_at: Some(Instant::now()),
            split: Arc::new(AtomicBool::new(false)),
            split_supported: true,
            paused: false,
            pauses: Vec::new(),
            pause_controller: None,
            markers: vec![
                Marker {
                    id: 1,
                    at_ms: 100,
                    label: "Seg0".into(),
                    source: MarkerSource::Rpc,
                    metadata: None,
                },
                Marker {
                    id: 2,
                    at_ms: 500,
                    label: "AtSplit".into(),
                    source: MarkerSource::Rpc,
                    metadata: None,
                },
                Marker {
                    id: 3,
                    at_ms: 520,
                    label: "DuringIo".into(),
                    source: MarkerSource::Rpc,
                    metadata: None,
                },
                Marker {
                    id: 4,
                    at_ms: 1000,
                    label: "AtEnd".into(),
                    source: MarkerSource::Rpc,
                    metadata: None,
                },
            ],
            next_id: 5,
            segments: Vec::new(),
            settings: LiveSettings::default(),
        };
        let seg0 = session.chapters_for_range(0, 500, false).unwrap();
        let seg1 = session.chapters_for_range(500, 1000, true).unwrap();
        assert_eq!(seg0.len(), 1);
        assert_eq!(seg0[0].label, "Seg0");
        assert_eq!(seg1.len(), 3);
        assert_eq!(
            seg1[0],
            Chapter {
                start_ms: 0,
                label: "AtSplit".into()
            }
        );
        assert_eq!(
            seg1[1],
            Chapter {
                start_ms: 20,
                label: "DuringIo".into()
            }
        );
        assert_eq!(
            seg1[2],
            Chapter {
                start_ms: 500,
                label: "AtEnd".into()
            }
        );
    }

    #[test]
    fn stco_crossing_u32_max_upgrades_to_co64_and_shifts_cleanly() {
        // Minimal moov -> trak -> mdia -> minf -> stbl -> stco with an entry
        // just below u32::MAX so shifting by +100 crosses u32::MAX.
        let mut stco_body = Vec::new();
        stco_body.extend_from_slice(&0u32.to_be_bytes()); // version + flags
        stco_body.extend_from_slice(&1u32.to_be_bytes()); // entry count = 1
        stco_body.extend_from_slice(&(u32::MAX - 20).to_be_bytes());
        let stco = iso_box_of(b"stco", &stco_body).unwrap();
        let stbl = iso_box_of(b"stbl", &stco).unwrap();
        let minf = iso_box_of(b"minf", &stbl).unwrap();
        let mdia = iso_box_of(b"mdia", &minf).unwrap();
        let trak = iso_box_of(b"trak", &mdia).unwrap();
        let mut moov = iso_box_of(b"moov", &trak).unwrap();
        let old_moov_len = moov.len() as u64;
        let old_moov_end = 100 + old_moov_len;

        // Simulate adding 100 bytes of udta/chpl inside moov.
        let pad = iso_box_of(b"udta", &[0u8; 92]).unwrap();
        moov.extend_from_slice(&pad);
        grow_box(&mut moov, 0, pad.len() as isize).unwrap();

        upgrade_overflowing_stco_to_co64(&mut moov, old_moov_end, old_moov_len).unwrap();
        let delta = (moov.len() as i64) - (old_moov_len as i64);
        shift_chunk_offsets(&mut moov, old_moov_end, delta).unwrap();

        let tables = collect_chunk_tables(&moov);
        assert_eq!(tables.len(), 1);
        assert!(tables[0].3, "overflowing stco must upgrade to co64");
        let shifted = read_u64(&moov, tables[0].1 + 8).unwrap();
        assert_eq!(shifted, u64::from(u32::MAX - 20) + delta as u64);
    }

    #[test]
    fn finalize_recording_clears_current_even_on_error() {
        let dir = std::env::temp_dir().join(format!("lcm-err-cleanup-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let bad_media = dir.join("corrupt.mp4");
        fs::write(&bad_media, b"not a valid media file").unwrap();
        let session = LiveMarkerSession::start(bad_media.clone(), LiveSettings::default()).unwrap();
        register(session.clone());
        let res = finalize_recording(&session, &bad_media);
        assert!(res.is_err(), "corrupt media must fail finalize_recording");
        assert!(
            current().is_none(),
            "global CURRENT must be cleared when finalize_recording fails"
        );
        assert!(
            !session.lock().unwrap().recording(),
            "session must be marked stopped after failed finalize_recording"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_session_guard_clears_current_and_preserves_journal_on_early_drop() {
        let dir = std::env::temp_dir().join(format!(
            "lcm-guard-drop-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let media = dir.join("mf-early-err.mp4");
        let session = LiveMarkerSession::start(media.clone(), LiveSettings::default()).unwrap();
        register(session.clone());
        let journal_path = session
            .lock()
            .unwrap()
            .journal()
            .unwrap()
            .path()
            .to_path_buf();

        let err: R<()> = (|| {
            let _guard = LiveSessionGuard::new(session.clone());
            session
                .lock()
                .unwrap()
                .add_marker(Some("BeforeError"), None, MarkerSource::Button)?;
            Err("simulated Media Foundation write error".to_owned())
        })();
        assert!(err.is_err());
        assert!(
            current().is_none(),
            "LiveSessionGuard drop must clear global CURRENT on early error return"
        );
        assert!(
            !session.lock().unwrap().recording(),
            "LiveSessionGuard drop must mark session stopped"
        );
        let held = MarkerJournal::open_path(&journal_path)
            .unwrap()
            .read()
            .unwrap();
        assert!(
            !held.finalized,
            "aborted session must leave journal unfinished for recovery"
        );
        assert_eq!(held.markers.len(), 1);
        assert_eq!(held.markers[0].label, "BeforeError");
        assert_eq!(held.markers[0].source, MarkerSource::Button);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pause_controller_and_marker_session_stay_synchronized_bidirectionally() {
        let dir = std::env::temp_dir().join(format!(
            "lcm-pause-sync-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let media = dir.join("sync-rec.mp4");
        let controller = Arc::new(Mutex::new(PauseController::new()));
        let session = LiveMarkerSession::start(media, LiveSettings::default()).unwrap();
        attach_pause_controller(&session, &controller);

        // 1. Pause via recording_pause -> LiveMarkerSession pauses and freezes clock.
        std::thread::sleep(Duration::from_millis(40));
        let p1 = crate::recording_pause::perform_action(&controller, PauseAction::Pause, true)
            .expect("recording_pause pause succeeds");
        assert_eq!(p1.state, PauseState::Paused);
        assert!(
            session.lock().unwrap().is_paused(),
            "LiveMarkerSession must immediately pause when PauseController pauses"
        );
        let m1 = session
            .lock()
            .unwrap()
            .add_marker(Some("AtPause"), None, MarkerSource::Rpc)
            .expect("first paused marker succeeds");
        let dup_err = session
            .lock()
            .unwrap()
            .add_marker(Some("DupAtPause"), None, MarkerSource::Rpc)
            .expect_err("second marker at same frozen paused timestamp must be refused");
        assert!(
            dup_err.contains("while paused"),
            "unexpected dup error: {dup_err}"
        );

        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(
            session.lock().unwrap().now_ms(),
            m1.at_ms,
            "marker timeline must remain frozen while PauseController is paused"
        );
        assert!(
            session.lock().unwrap().paused_ms() >= 100,
            "marker paused_ms must accumulate during recording_pause pause"
        );

        // 2. Resume via live_chapter_markers -> PauseController resumes with keyframe pending.
        let res = operation(&json!({"action": "resume"}), Some(session.clone()))
            .expect("live_chapter_markers resume succeeds");
        assert_eq!(res["action"], json!("resume"));
        assert!(!controller.lock().unwrap().is_paused());
        assert!(
            controller.lock().unwrap().take_resume_keyframe(),
            "resuming via live_chapter_markers must request a resume keyframe on PauseController"
        );
        assert!(!session.lock().unwrap().is_paused());

        // 3. Pause via live_chapter_markers -> PauseController pauses (and honors pause_enabled=false).
        {
            let mut held = session.lock().unwrap();
            let mut s = held.settings().clone();
            s.pause_enabled = false;
            held.set_settings(s);
        }
        let disabled_err = operation(&json!({"action": "pause"}), Some(session.clone()))
            .expect_err("pause_enabled=false must refuse live_chapter_markers pause");
        assert!(
            disabled_err.contains("recording.pause_enabled"),
            "{disabled_err}"
        );
        {
            let mut held = session.lock().unwrap();
            let mut s = held.settings().clone();
            s.pause_enabled = true;
            held.set_settings(s);
        }
        let p2 = operation(&json!({"action": "pause"}), Some(session.clone()))
            .expect("live_chapter_markers pause succeeds");
        assert_eq!(p2["action"], json!("pause"));
        assert!(
            controller.lock().unwrap().is_paused(),
            "PauseController must immediately pause when live_chapter_markers pauses"
        );
        assert_eq!(controller.lock().unwrap().status().pause_count, 2);

        // 4. Resume via recording_pause -> LiveMarkerSession resumes.
        let r2 = crate::recording_pause::perform_action(&controller, PauseAction::Resume, true)
            .expect("recording_pause resume succeeds");
        assert_eq!(r2.state, PauseState::Recording);
        assert!(!session.lock().unwrap().is_paused());

        // 5. Late attach when PauseController is already paused catches up immediately.
        let pre_paused = Arc::new(Mutex::new(PauseController::new()));
        crate::recording_pause::perform_action(&pre_paused, PauseAction::Pause, true).unwrap();
        let late_session =
            LiveMarkerSession::start(dir.join("late.mp4"), LiveSettings::default()).unwrap();
        attach_pause_controller(&late_session, &pre_paused);
        assert!(
            late_session.lock().unwrap().is_paused(),
            "late attach to already-paused PauseController must sync paused state immediately"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn matroska_and_chpl_reject_overflowing_chapter_timestamps() {
        let too_large_mkv = vec![Chapter {
            start_ms: (u64::MAX / 1_000_000) + 1,
            label: "OverflowMkv".into(),
        }];
        let err_mkv = write_matroska_chapters(&too_large_mkv)
            .expect_err("write_matroska_chapters must reject start_ms overflow without panicking");
        assert!(err_mkv.contains("overflow"), "{err_mkv}");

        let max_mkv = vec![Chapter {
            start_ms: u64::MAX,
            label: "MaxMkv".into(),
        }];
        assert!(write_matroska_chapters(&max_mkv).is_err());

        let too_large_chpl = vec![Chapter {
            start_ms: (u64::MAX / 10_000) + 1,
            label: "OverflowChpl".into(),
        }];
        let err_chpl = interchange_atoms::write_chpl(&too_large_chpl)
            .expect_err("write_chpl must reject start_ms overflow instead of silently clamping");
        assert!(err_chpl.contains("overflow"), "{err_chpl}");

        let track = interchange_atoms::ChapterTrack {
            duration_ms: u64::MAX,
            chapters: vec![Chapter {
                start_ms: 0,
                label: "Start".into(),
            }],
        };
        assert!(
            interchange_atoms::write_chapter_track(&track).is_err(),
            "write_chapter_track must reject duration overflow"
        );
    }

    #[test]
    fn split_now_refuses_when_backend_does_not_support_splitting() {
        let dir = std::env::temp_dir().join(format!(
            "lcm-split-unsupported-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let media = dir.join("mf-nosplit.mp4");
        let settings = LiveSettings {
            split_mode: "manual".to_owned(),
            ..LiveSettings::default()
        };
        let session = LiveMarkerSession::start(media, settings).unwrap();
        session.lock().unwrap().set_split_supported(false);

        let err = operation(&json!({"action": "split_now"}), Some(session.clone()))
            .expect_err("split_now must refuse when backend does not support segment rotation");
        assert!(
            err.contains("does not support live segment splitting"),
            "unexpected split_now refusal: {err}"
        );
        assert!(
            !session.lock().unwrap().take_split(),
            "refused split_now must not arm the split flag"
        );
        let status = operation(&json!({"action": "status"}), Some(session)).unwrap();
        assert_eq!(status["settings"]["recording.pause_enabled"], json!(true));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn matroska_seek_head_and_cues_converge_across_chapter_insert_and_replace() {
        let dir = std::env::temp_dir().join(format!(
            "lcm-seekhead-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        // Build a valid Matroska file with a front SeekHead (pointing to Info,
        // Cluster, Cues, and a trailing secondary SeekHead), placed such that
        // inserting Chapters pushes a SeekPosition across the 1-byte -> 2-byte
        // EBML uint boundary (<= 255 -> > 255) so SeekHead itself grows by +1!
        let mut ebml_body = Vec::new();
        ebml_push_string(&mut ebml_body, 0x4282, b"matroska");
        let ebml_hdr = ebml_element(0x1A_45_DF_A3, &ebml_body);

        let mut info_body = Vec::new();
        ebml_push_uint(&mut info_body, 0x2A_D7_B1, 1_000_000);
        info_body.extend_from_slice(&[0x44, 0x89, 0x88]);
        info_body.extend_from_slice(&5000.0f64.to_be_bytes());
        let info_elem = ebml_element(0x15_49_A966, &info_body);

        // Pad Cluster so Cues starts near offset ~220 (1-byte SeekPosition) and
        // crosses 256 after inserting Chapters!
        let mut cluster_body = Vec::new();
        ebml_push_uint(&mut cluster_body, 0xE7, 0);
        let mut sblock = vec![0x81, 0x00, 0x00, 0x80];
        sblock.extend_from_slice(&[0x55; 120]);
        cluster_body.extend_from_slice(&ebml_element(0xA3, &sblock));
        let cluster_elem = ebml_element(0x1F_43_B675, &cluster_body);

        let build_seek = |target_id: u32, pos: u64| -> Vec<u8> {
            let mut id_bytes = Vec::new();
            ebml_write_id(&mut id_bytes, target_id);
            let mut body = Vec::new();
            ebml_push_string(&mut body, 0x53_AB, &id_bytes);
            ebml_push_uint(&mut body, EBML_SEEK_POSITION, pos);
            ebml_element(EBML_SEEK, &body)
        };

        // Iterate layout once to make initial SeekHead/Cues positions exact.
        let mut sh1_len = 0usize;
        let mut seg_body = Vec::new();
        for _ in 0..4 {
            let info_rel = sh1_len as u64;
            let cluster_rel = info_rel + info_elem.len() as u64;
            let mut tp = Vec::new();
            ebml_push_uint(&mut tp, 0xF7, 1);
            ebml_push_uint(&mut tp, 0xF1, cluster_rel);
            let mut cp = Vec::new();
            ebml_push_uint(&mut cp, 0xB3, 0);
            cp.extend_from_slice(&ebml_element(0xB7, &tp));
            let cues_elem = ebml_element(0x1C_53_BB6B, &ebml_element(0xBB, &cp));
            let cues_rel = cluster_rel + cluster_elem.len() as u64;
            let sh2_rel = cues_rel + cues_elem.len() as u64;

            let mut sh1_body = Vec::new();
            sh1_body.extend_from_slice(&build_seek(0x15_49_A966, info_rel));
            sh1_body.extend_from_slice(&build_seek(0x1F_43_B675, cluster_rel));
            sh1_body.extend_from_slice(&build_seek(0x1C_53_BB6B, cues_rel));
            sh1_body.extend_from_slice(&build_seek(EBML_SEEK_HEAD, sh2_rel));
            let sh1 = ebml_element(EBML_SEEK_HEAD, &sh1_body);

            let mut sh2_body = Vec::new();
            sh2_body.extend_from_slice(&build_seek(0x1C_53_BB6B, cues_rel));
            let sh2 = ebml_element(EBML_SEEK_HEAD, &sh2_body);

            if sh1.len() == sh1_len {
                seg_body.clear();
                seg_body.extend_from_slice(&sh1);
                seg_body.extend_from_slice(&info_elem);
                seg_body.extend_from_slice(&cluster_elem);
                seg_body.extend_from_slice(&cues_elem);
                seg_body.extend_from_slice(&sh2);
                break;
            }
            sh1_len = sh1.len();
        }
        assert!(!seg_body.is_empty());

        let mut raw_mkv = ebml_hdr;
        ebml_write_id(&mut raw_mkv, 0x18_53_8067);
        raw_mkv.extend_from_slice(&encode_ebml_size_fixed(seg_body.len() as u64, 4).unwrap());
        raw_mkv.extend_from_slice(&seg_body);

        let src_path = dir.join("with-seekhead.mkv");
        let out1 = dir.join("out1.mkv");
        let out2 = dir.join("out2.mkv");
        fs::write(&src_path, &raw_mkv).unwrap();

        let assert_seek_heads_and_cues_exact = |path: &Path| {
            let bytes = fs::read(path).unwrap();
            let (hdr_len, hdr_sz) = ebml_read_element(&bytes, 0).unwrap();
            let seg_pos = hdr_len + hdr_sz.unwrap() as usize;
            let (seg_hdr_len, seg_sz) = ebml_read_element(&bytes, seg_pos).unwrap();
            let seg_start = seg_pos + seg_hdr_len;
            let seg_end = seg_start + seg_sz.unwrap() as usize;
            assert_eq!(seg_end, bytes.len(), "Segment size must match exact EOF");

            let mut actual_offsets: Vec<(u32, u64)> = Vec::new();
            let mut seek_targets: Vec<(u32, u64)> = Vec::new();
            let mut cue_positions: Vec<u64> = Vec::new();
            let mut cur = seg_start;
            while cur < seg_end {
                let (id, il) = ebml_read_id(&bytes, cur).unwrap();
                let (sz, sl) = ebml_read_size(&bytes, cur + il).unwrap();
                let body = cur + il + sl;
                let end = body + sz.unwrap() as usize;
                actual_offsets.push((id, (cur - seg_start) as u64));
                if id == EBML_SEEK_HEAD {
                    let mut p = body;
                    while p < end {
                        let (sid, sil) = ebml_read_id(&bytes, p).unwrap();
                        let (ssz, ssl) = ebml_read_size(&bytes, p + sil).unwrap();
                        let sbody = p + sil + ssl;
                        let send = sbody + ssz.unwrap() as usize;
                        if sid == EBML_SEEK {
                            let mut target_id = 0u32;
                            let mut target_pos = 0u64;
                            let mut q = sbody;
                            while q < send {
                                let (qid, qil) = ebml_read_id(&bytes, q).unwrap();
                                let (qsz, qsl) = ebml_read_size(&bytes, q + qil).unwrap();
                                let qbody = q + qil + qsl;
                                let qend = qbody + qsz.unwrap() as usize;
                                if qid == 0x53_AB {
                                    let (tid, _) = ebml_read_id(&bytes, qbody).unwrap();
                                    target_id = tid;
                                } else if qid == EBML_SEEK_POSITION {
                                    target_pos = ebml_uint(&bytes, qbody, qend).unwrap();
                                }
                                q = qend;
                            }
                            seek_targets.push((target_id, target_pos));
                        }
                        p = send;
                    }
                } else if id == 0x1C_53_BB6B {
                    let mut p = body;
                    while p < end {
                        let (cid, cil) = ebml_read_id(&bytes, p).unwrap();
                        let (csz, csl) = ebml_read_size(&bytes, p + cil).unwrap();
                        let cbody = p + cil + csl;
                        let cend = cbody + csz.unwrap() as usize;
                        if cid == 0xBB {
                            let mut q = cbody;
                            while q < cend {
                                let (qid, qil) = ebml_read_id(&bytes, q).unwrap();
                                let (qsz, qsl) = ebml_read_size(&bytes, q + qil).unwrap();
                                let qbody = q + qil + qsl;
                                let qend = qbody + qsz.unwrap() as usize;
                                if qid == 0xB7 {
                                    let mut r = qbody;
                                    while r < qend {
                                        let (rid, ril) = ebml_read_id(&bytes, r).unwrap();
                                        let (rsz, rsl) = ebml_read_size(&bytes, r + ril).unwrap();
                                        let rbody = r + ril + rsl;
                                        let rend = rbody + rsz.unwrap() as usize;
                                        if rid == 0xF1 {
                                            cue_positions
                                                .push(ebml_uint(&bytes, rbody, rend).unwrap());
                                        }
                                        r = rend;
                                    }
                                }
                                q = qend;
                            }
                        }
                        p = cend;
                    }
                }
                cur = end;
            }
            assert!(!seek_targets.is_empty());
            for (tid, tpos) in &seek_targets {
                assert!(
                    actual_offsets.contains(&(*tid, *tpos)),
                    "SeekHead target (0x{tid:X}, {tpos}) does not match actual elements {actual_offsets:?}"
                );
            }
            let cluster_off = actual_offsets
                .iter()
                .find(|(id, _)| *id == 0x1F_43_B675)
                .unwrap()
                .1;
            assert_eq!(cue_positions, vec![cluster_off]);
        };

        // Insert chapters (pushes Cues & secondary SeekHead past 255 -> SeekHead grows).
        embed_chapters(
            &src_path,
            &out1,
            &[
                Chapter {
                    start_ms: 0,
                    label: "Opening Chapter Title".into(),
                },
                Chapter {
                    start_ms: 2500,
                    label: "Midpoint Chapter Title".into(),
                },
            ],
        )
        .unwrap();
        assert_seek_heads_and_cues_exact(&out1);

        // Replace existing chapters with a much larger list and verify exact convergence again.
        embed_chapters(
            &out1,
            &out2,
            &[
                Chapter {
                    start_ms: 0,
                    label: "Replacement Chapter One With Extra Text".into(),
                },
                Chapter {
                    start_ms: 1500,
                    label: "Replacement Chapter Two With Extra Text".into(),
                },
                Chapter {
                    start_ms: 3500,
                    label: "Replacement Chapter Three With Extra Text".into(),
                },
            ],
        )
        .unwrap();
        assert_seek_heads_and_cues_exact(&out2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn salvage_handles_unfinalized_mkv_torn_tail_and_zero_frame_media_without_losing_journal() {
        let dir = std::env::temp_dir().join(format!(
            "lcm-salvage-unit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        // 1. Crashed MKV: unknown Segment size, Info.Duration = 0.0, Tracks with
        //    DefaultDuration = 33_333_333 ns, 2 complete Clusters (0ms and 1000ms
        //    with SimpleBlock at rel=+500ms -> 1533ms), plus a torn trailing Cluster.
        let mkv_dir = dir.join("crashed-mkv");
        fs::create_dir_all(&mkv_dir).unwrap();
        let mut ebml_body = Vec::new();
        ebml_push_string(&mut ebml_body, 0x4282, b"matroska");
        let mut mkv = ebml_element(0x1A_45_DF_A3, &ebml_body);
        ebml_write_id(&mut mkv, 0x18_53_8067);
        mkv.extend_from_slice(&0x01FF_FFFF_FFFF_FFFFu64.to_be_bytes()); // unknown size

        let mut info_body = Vec::new();
        ebml_push_uint(&mut info_body, 0x2A_D7_B1, 1_000_000);
        info_body.extend_from_slice(&[0x44, 0x89, 0x88]);
        info_body.extend_from_slice(&0.0f64.to_be_bytes()); // unfinalized 0.0 placeholder
        mkv.extend_from_slice(&ebml_element(0x15_49_A966, &info_body));

        let mut track_entry = Vec::new();
        ebml_push_uint(&mut track_entry, 0xD7, 1);
        ebml_push_uint(&mut track_entry, 0x23_E383, 33_333_333);
        mkv.extend_from_slice(&ebml_element(
            0x16_54_AE6B,
            &ebml_element(0xAE, &track_entry),
        ));

        let mut c1 = Vec::new();
        ebml_push_uint(&mut c1, 0xE7, 0);
        c1.extend_from_slice(&ebml_element(0xA3, &[0x81, 0x00, 0x00, 0x80, 0xAA, 0xBB]));
        mkv.extend_from_slice(&ebml_element(0x1F_43_B675, &c1));

        let mut c2 = Vec::new();
        ebml_push_uint(&mut c2, 0xE7, 1000);
        let rel_500 = 500i16.to_be_bytes();
        c2.extend_from_slice(&ebml_element(
            0xA3,
            &[0x81, rel_500[0], rel_500[1], 0x80, 0xCC, 0xDD],
        ));
        mkv.extend_from_slice(&ebml_element(0x1F_43_B675, &c2));

        // Append torn trailing Cluster claiming 500 bytes when only 5 exist.
        ebml_write_id(&mut mkv, 0x1F_43_B675);
        ebml_write_size(&mut mkv, 500);
        mkv.extend_from_slice(&[0xE7, 0x81, 0x01, 0x00, 0x00]);

        let crashed_mkv = mkv_dir.join("clip.mkv");
        fs::write(&crashed_mkv, &mkv).unwrap();
        assert_eq!(media_duration_ms(&crashed_mkv).unwrap(), 1533);

        let journal_path = mkv_dir.join("clip.markers.json");
        fs::write(
            &journal_path,
            concat!(
                "{\"v\":1,\"kind\":\"marker\",\"id\":1,\"at_ms\":100,\"label\":\"KeepOne\",\"source\":\"rpc\",\"metadata\":null}\n",
                "{\"v\":1,\"kind\":\"marker\",\"id\":2,\"at_ms\":1400,\"label\":\"KeepTwo\",\"source\":\"rpc\",\"metadata\":null}\n",
                "{\"v\":1,\"kind\":\"marker\",\"id\":3,\"at_ms\":4000,\"label\":\"PastCrash\",\"source\":\"rpc\",\"metadata\":null}\n",
            ),
        )
        .unwrap();

        let res = salvage_recordings(&mkv_dir).unwrap();
        assert_eq!(res["finalized"][0]["recovered"], json!(true));
        assert_eq!(res["finalized"][0]["chapters"], json!(2));
        assert_eq!(res["finalized"][0]["duration_ms"], json!(1533));
        assert_eq!(
            read_chapters(&crashed_mkv).unwrap(),
            vec![
                Chapter {
                    start_ms: 100,
                    label: "KeepOne".into()
                },
                Chapter {
                    start_ms: 1400,
                    label: "KeepTwo".into()
                },
            ]
        );
        assert!(
            MarkerJournal::open_path(&journal_path)
                .unwrap()
                .read()
                .unwrap()
                .finalized
        );

        // 2. Zero-frame crashed MKV (header + Info=0.0, zero Clusters):
        //    salvage_recordings must NOT seal the journal with chapters: 0!
        let zero_dir = dir.join("zero-mkv");
        fs::create_dir_all(&zero_dir).unwrap();
        let mut zero_mkv = ebml_element(0x1A_45_DF_A3, &ebml_body);
        ebml_write_id(&mut zero_mkv, 0x18_53_8067);
        zero_mkv.extend_from_slice(&0x01FF_FFFF_FFFF_FFFFu64.to_be_bytes());
        zero_mkv.extend_from_slice(&ebml_element(0x15_49_A966, &info_body));
        let zero_path = zero_dir.join("empty.mkv");
        fs::write(&zero_path, &zero_mkv).unwrap();
        let zero_journal = zero_dir.join("empty.markers.json");
        fs::write(
            &zero_journal,
            "{\"v\":1,\"kind\":\"marker\",\"id\":1,\"at_ms\":500,\"label\":\"MustSurviveJournal\",\"source\":\"rpc\",\"metadata\":null}\n",
        )
        .unwrap();

        let zero_res = salvage_recordings(&zero_dir).unwrap();
        assert_eq!(zero_res["finalized"][0]["recovered"], json!(false));
        assert_eq!(zero_res["finalized"][0]["chapters"], json!(0));
        let held = MarkerJournal::open_path(&zero_journal)
            .unwrap()
            .read()
            .unwrap();
        assert!(
            !held.finalized,
            "zero-frame unrecoverable media must leave journal unfinished rather than sealing chapters=0"
        );
        assert_eq!(held.markers.len(), 1);
        assert_eq!(unfinished_recordings(&zero_dir).unwrap().len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn iso_fragmented_duration_and_zero_frame_salvage_preserve_markers() {
        let dir = std::env::temp_dir().join(format!(
            "lcm-iso-frag-unit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        // Build minimal ftyp + moov (mvhd.duration=0, trak id=1 mdhd timescale=30, mvex/trex)
        let ftyp = iso_box_of(b"ftyp", b"isom\x00\x00\x02\x00isomiso6mp41").unwrap();
        let mut mvhd_body = vec![0u8; 100];
        mvhd_body[12..16].copy_from_slice(&1000u32.to_be_bytes()); // timescale = 1000
                                                                   // duration at 16..20 stays 0!
        let mvhd = iso_box_of(b"mvhd", &mvhd_body).unwrap();

        let mut tkhd_body = vec![0u8; 84];
        tkhd_body[12..16].copy_from_slice(&1u32.to_be_bytes()); // track_id = 1
        let tkhd = iso_box_of(b"tkhd", &tkhd_body).unwrap();

        let mut mdhd_body = vec![0u8; 24];
        mdhd_body[12..16].copy_from_slice(&30u32.to_be_bytes()); // timescale = 30
        let mdhd = iso_box_of(b"mdhd", &mdhd_body).unwrap();
        let mdia = iso_box_of(b"mdia", &mdhd).unwrap();
        let mut trak_body = tkhd;
        trak_body.extend_from_slice(&mdia);
        let trak = iso_box_of(b"trak", &trak_body).unwrap();

        let mut trex_body = vec![0u8; 24];
        trex_body[4..8].copy_from_slice(&1u32.to_be_bytes());
        trex_body[12..16].copy_from_slice(&1u32.to_be_bytes()); // default dur = 1 tick
        trex_body[16..20].copy_from_slice(&4u32.to_be_bytes()); // default size = 4 bytes
        let trex = iso_box_of(b"trex", &trex_body).unwrap();
        let mvex = iso_box_of(b"mvex", &trex).unwrap();

        let mut moov_body = mvhd;
        moov_body.extend_from_slice(&trak);
        moov_body.extend_from_slice(&mvex);
        let moov = iso_box_of(b"moov", &moov_body).unwrap();

        // Build one complete moof+mdat with 60 samples (60 / 30 = 2000 ms).
        let build_frag =
            |seq: u32, tfdt_ticks: u64, sample_count: u32, payload_bytes: usize| -> Vec<u8> {
                let mut mfhd = vec![0u8; 8];
                mfhd[4..8].copy_from_slice(&seq.to_be_bytes());
                let mfhd_box = iso_box_of(b"mfhd", &mfhd).unwrap();

                let mut tfhd = vec![0u8; 8];
                tfhd[1] = 0x02; // default-base-is-moof (0x020000)
                tfhd[4..8].copy_from_slice(&1u32.to_be_bytes());
                let tfhd_box = iso_box_of(b"tfhd", &tfhd).unwrap();

                let mut tfdt = vec![0u8; 12];
                tfdt[0] = 1; // version 1
                tfdt[4..12].copy_from_slice(&tfdt_ticks.to_be_bytes());
                let tfdt_box = iso_box_of(b"tfdt", &tfdt).unwrap();

                // Probe trun size (flags = 0x000301: data_offset + duration + size).
                let trun_len = 8 + 8 + 4 + (sample_count as usize) * 8;
                let moof_len = 8 + mfhd_box.len() + 8 + tfhd_box.len() + tfdt_box.len() + trun_len;
                let data_offset = (moof_len + 8) as i32;

                let mut trun = Vec::with_capacity(8 + 4 + (sample_count as usize) * 8);
                trun.extend_from_slice(&0x0000_0301u32.to_be_bytes());
                trun.extend_from_slice(&sample_count.to_be_bytes());
                trun.extend_from_slice(&data_offset.to_be_bytes());
                for _ in 0..sample_count {
                    trun.extend_from_slice(&1u32.to_be_bytes()); // duration = 1
                    trun.extend_from_slice(&4u32.to_be_bytes()); // size = 4
                }
                let trun_box = iso_box_of(b"trun", &trun).unwrap();
                let mut traf_body = tfhd_box;
                traf_body.extend_from_slice(&tfdt_box);
                traf_body.extend_from_slice(&trun_box);
                let traf_box = iso_box_of(b"traf", &traf_body).unwrap();
                let mut moof_body = mfhd_box;
                moof_body.extend_from_slice(&traf_box);
                let moof_box = iso_box_of(b"moof", &moof_body).unwrap();
                assert_eq!(moof_box.len(), moof_len);

                let mut out = moof_box;
                let declared_mdat = (8 + sample_count * 4) as u32;
                out.extend_from_slice(&declared_mdat.to_be_bytes());
                out.extend_from_slice(b"mdat");
                out.extend(std::iter::repeat(0x42u8).take(payload_bytes));
                out
            };

        // 1. Complete 60-sample fragment (2000ms) + torn 2nd fragment where 15 of 30 samples fit (500ms) -> 2500ms.
        let mut torn_fmp4 = ftyp.clone();
        torn_fmp4.extend_from_slice(&moov);
        torn_fmp4.extend_from_slice(&build_frag(1, 0, 60, 60 * 4));
        torn_fmp4.extend_from_slice(&build_frag(2, 60, 30, 15 * 4 + 2)); // 15 whole + 2 torn bytes
        let torn_path = dir.join("torn_fmp4.mp4");
        fs::write(&torn_path, &torn_fmp4).unwrap();
        assert_eq!(media_duration_ms(&torn_path).unwrap(), 2500);

        // 2. Zero-frame unfinalized hybrid_mp4 (ftyp + moov only, 0 fragments):
        //    salvage_recordings must NOT seal the journal with chapters: 0!
        let zero_dir = dir.join("zero-iso");
        fs::create_dir_all(&zero_dir).unwrap();
        let mut zero_iso = ftyp;
        zero_iso.extend_from_slice(&moov);
        fs::write(zero_dir.join("empty.mp4"), &zero_iso).unwrap();
        let zero_journal = zero_dir.join("empty.markers.json");
        fs::write(
            &zero_journal,
            "{\"v\":1,\"kind\":\"marker\",\"id\":1,\"at_ms\":500,\"label\":\"KeepIsoJournal\",\"source\":\"rpc\",\"metadata\":null}\n",
        )
        .unwrap();
        let zero_res = salvage_recordings(&zero_dir).unwrap();
        assert_eq!(zero_res["finalized"][0]["recovered"], json!(false));
        assert_eq!(zero_res["finalized"][0]["chapters"], json!(0));
        assert!(
            !MarkerJournal::open_path(&zero_journal)
                .unwrap()
                .read()
                .unwrap()
                .finalized,
            "zero-frame ISO MP4 must leave unfinished journal intact"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
