//! Intro, recap, preview, and end-credits markers: the feature that finds,
//! edits, and exports the spans between an episode's opening theme and its
//! closing credits.
//!
//! The detector reads real audio and video with the product's own decoders
//! (see [`detection`]) and never shells out. Repeated spans across episodes are
//! matched spectrally, black fades and credit text are measured from sampled
//! frames, and every marker carries the evidence that produced it plus a
//! confidence in `0.0..=1.0`.
//!
//! Markers live in one sidecar document per media file
//! (`<stem>.intro-markers.json`, see [`store`]). The `markers` action edits
//! that document by hand; the `export` action renders it as chapters and as
//! sidecar metadata. The library reads the sidecar to show marker counts and
//! the built-in player reads it to offer a skip-intro jump, which stays off
//! until the owner turns `intro_credits_markers.auto_skip` on.
//!
//! Every operating parameter is a field of this operation, registered in the
//! settings registry, so the CLI, the JSON-RPC bridge, and the settings UI
//! all configure the same knobs at runtime.

pub mod detection;
pub mod store;

use crate::intro_credits_markers::store::{Marker, MarkerStore};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

type R<T> = Result<T, String>;

/// The marker kinds this operation produces and accepts.
pub const MARKER_KINDS: [&str; 4] = ["intro", "recap", "preview", "end_credits"];

/// The operation's actions.
pub const ACTIONS: [&str; 3] = ["analyze", "markers", "export"];

/// The `markers` action's sub-actions.
pub const MARKER_ACTIONS: [&str; 4] = ["list", "add", "edit", "remove"];

/// The export formats.
pub const EXPORT_FORMATS: [&str; 2] = ["chapters", "sidecar"];

/// The container families the video side of the detector decodes.
const VIDEO_EXTENSIONS: [&str; 7] = ["mp4", "m4v", "mov", "mkv", "mka", "m4a", "webm"];

/// The fields a saved settings document may carry: every tuning knob of the
/// detector plus the player's skip policy, none of the per-run paths.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "sample_fps",
    "black_threshold",
    "black_spread",
    "black_min_ms",
    "silence_threshold_db",
    "silence_min_ms",
    "audio_block_ms",
    "match_threshold",
    "match_min_ms",
    "match_step_ms",
    "repeat_search_seconds",
    "intro_min_ms",
    "credits_edge_density",
    "credits_min_ms",
    "credits_tail_share",
    "min_confidence",
    "max_frames",
    "workers",
    "auto_skip",
];

/// The human-readable label of one marker kind.
pub fn kind_label(kind: &str) -> String {
    match kind {
        "intro" => "Intro".to_owned(),
        "recap" => "Recap".to_owned(),
        "preview" => "Preview".to_owned(),
        "end_credits" => "End credits".to_owned(),
        other => other.to_owned(),
    }
}

/// Validates one saved default field exactly the way the settings registry
/// writes it, so a bad knob is refused at the moment it is saved.
pub fn validate_default_field(field: &str, value: Value) -> Result<(), String> {
    if !SAVED_DEFAULT_FIELDS.contains(&field) {
        return Err(format!("Unknown intro_credits_markers field {field:?}"));
    }
    if value.is_null() {
        return Err(format!(
            "intro_credits_markers: saved default `{field}` cannot be null"
        ));
    }
    let mut map = serde_json::Map::new();
    map.insert(field.to_owned(), value);
    Settings::from_value(&Value::Object(map)).map(|_| ())
}

/// Validates a whole saved default document against the same bounds a live
/// request faces.
pub fn validate_defaults(values: &serde_json::Map<String, Value>) -> Result<(), String> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown intro_credits_markers field {key:?}"));
        }
        if value.is_null() {
            return Err(format!(
                "intro_credits_markers: saved default `{key}` cannot be null"
            ));
        }
    }
    Settings::from_value(&Value::Object(values.clone())).map(|_| ())
}

/// Every operating parameter of the operation, with its validated value.
#[derive(Debug, Clone)]
pub struct Settings {
    pub action: String,
    pub action_value: String,
    pub source: String,
    pub sources: Vec<String>,
    pub output: String,
    pub sidecar: String,
    pub overwrite: bool,
    pub save: bool,
    pub marker: Option<Value>,
    pub index: Option<u64>,
    pub kind: String,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub note: String,
    pub formats: Vec<String>,
    pub duration_ms: Option<u64>,
    // Detection knobs.
    pub sample_fps: f64,
    pub black_threshold: u8,
    pub black_spread: u8,
    pub black_min_ms: u64,
    pub silence_threshold_db: f64,
    pub silence_min_ms: u64,
    pub audio_block_ms: u64,
    pub match_threshold: f64,
    pub match_min_ms: u64,
    pub match_step_ms: u64,
    pub repeat_search_seconds: u64,
    pub intro_min_ms: u64,
    pub credits_edge_density: f64,
    pub credits_min_ms: u64,
    pub credits_tail_share: f64,
    pub min_confidence: f64,
    pub max_frames: u64,
    pub workers: u64,
    /// The player policy: when true the built-in player skips past an intro
    /// marker on playback. Off by default.
    pub auto_skip: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            action: "analyze".to_owned(),
            action_value: "list".to_owned(),
            source: String::new(),
            sources: Vec::new(),
            output: String::new(),
            sidecar: String::new(),
            overwrite: false,
            save: false,
            marker: None,
            index: None,
            kind: String::new(),
            start_ms: None,
            end_ms: None,
            note: String::new(),
            formats: EXPORT_FORMATS.iter().map(|format| (*format).to_owned()).collect(),
            duration_ms: None,
            sample_fps: 2.0,
            black_threshold: 16,
            black_spread: 24,
            black_min_ms: 400,
            silence_threshold_db: -45.0,
            silence_min_ms: 700,
            audio_block_ms: 200,
            match_threshold: 0.82,
            match_min_ms: 3000,
            match_step_ms: 1000,
            repeat_search_seconds: 120,
            intro_min_ms: 5000,
            credits_edge_density: 20.0,
            credits_min_ms: 4000,
            credits_tail_share: 0.35,
            min_confidence: 0.35,
            max_frames: 0,
            workers: 0,
            auto_skip: false,
        }
    }
}

impl Settings {
    /// Reads and validates one operation request. Unknown fields are refused
    /// so a misspelled knob cannot silently do nothing.
    pub fn from_value(value: &Value) -> R<Self> {
        let object = value.as_object().ok_or("Expected an argument object")?;
        let known: &[&str] = &[
            "action",
            "action_value",
            "source",
            "sources",
            "output",
            "sidecar",
            "overwrite",
            "save",
            "marker",
            "index",
            "kind",
            "start_ms",
            "end_ms",
            "note",
            "formats",
            "duration_ms",
            "sample_fps",
            "black_threshold",
            "black_spread",
            "black_min_ms",
            "silence_threshold_db",
            "silence_min_ms",
            "audio_block_ms",
            "match_threshold",
            "match_min_ms",
            "match_step_ms",
            "repeat_search_seconds",
            "intro_min_ms",
            "credits_edge_density",
            "credits_min_ms",
            "credits_tail_share",
            "min_confidence",
            "max_frames",
            "workers",
            "auto_skip",
        ];
        for key in object.keys() {
            if !known.contains(&key.as_str()) {
                return Err(format!("Unknown intro_credits_markers field '{key}'"));
            }
        }
        let mut settings = Self::default();
        if let Some(action) = object.get("action").and_then(Value::as_str) {
            if !ACTIONS.contains(&action) {
                return Err(format!(
                    "Unknown action '{action}'; expected one of {}",
                    ACTIONS.join(", ")
                ));
            }
            settings.action = action.to_owned();
        }
        if let Some(action) = object.get("action_value").and_then(Value::as_str) {
            if !MARKER_ACTIONS.contains(&action) {
                return Err(format!(
                    "Unknown markers action '{action}'; expected one of {}",
                    MARKER_ACTIONS.join(", ")
                ));
            }
            settings.action_value = action.to_owned();
        }
        settings.source = object
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        settings.sources = list_field(object, "sources");
        settings.output = object
            .get("output")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        settings.sidecar = object
            .get("sidecar")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        settings.overwrite = object
            .get("overwrite")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        settings.save = object.get("save").and_then(Value::as_bool).unwrap_or(false);
        settings.marker = object.get("marker").cloned();
        settings.index = object.get("index").and_then(Value::as_u64);
        settings.kind = object
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        settings.start_ms = object.get("start_ms").and_then(Value::as_u64);
        settings.end_ms = object.get("end_ms").and_then(Value::as_u64);
        settings.note = object
            .get("note")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let formats = list_field(object, "formats");
        if !formats.is_empty() {
            settings.formats = formats;
        }
        settings.duration_ms = object.get("duration_ms").and_then(Value::as_u64);
        settings.sample_fps = bounded_f64(object, "sample_fps", settings.sample_fps, 0.25, 10.0)?;
        settings.black_threshold =
            bounded_u64(object, "black_threshold", u64::from(settings.black_threshold), 0, 255)?
                as u8;
        settings.black_spread =
            bounded_u64(object, "black_spread", u64::from(settings.black_spread), 0, 255)?
                as u8;
        settings.black_min_ms =
            bounded_u64(object, "black_min_ms", settings.black_min_ms, 0, 600_000)?;
        settings.silence_threshold_db =
            bounded_f64(object, "silence_threshold_db", settings.silence_threshold_db, -90.0, 0.0)?;
        settings.silence_min_ms = bounded_u64(object, "silence_min_ms", settings.silence_min_ms, 0, 600_000)?;
        settings.audio_block_ms =
            bounded_u64(object, "audio_block_ms", settings.audio_block_ms, 50, 2_000)?;
        settings.match_threshold =
            bounded_f64(object, "match_threshold", settings.match_threshold, 0.5, 0.99)?;
        settings.match_min_ms = bounded_u64(object, "match_min_ms", settings.match_min_ms, 500, 60_000)?;
        settings.match_step_ms = bounded_u64(object, "match_step_ms", settings.match_step_ms, 100, 10_000)?;
        settings.repeat_search_seconds =
            bounded_u64(object, "repeat_search_seconds", settings.repeat_search_seconds, 10, 1_800)?;
        settings.intro_min_ms = bounded_u64(object, "intro_min_ms", settings.intro_min_ms, 0, 300_000)?;
        settings.credits_edge_density = bounded_f64(
            object,
            "credits_edge_density",
            settings.credits_edge_density,
            0.0,
            255.0,
        )?;
        settings.credits_min_ms =
            bounded_u64(object, "credits_min_ms", settings.credits_min_ms, 500, 120_000)?;
        settings.credits_tail_share =
            bounded_f64(object, "credits_tail_share", settings.credits_tail_share, 0.05, 0.9)?;
        settings.min_confidence =
            bounded_f64(object, "min_confidence", settings.min_confidence, 0.0, 1.0)?;
        settings.max_frames = bounded_u64(object, "max_frames", settings.max_frames, 0, u64::MAX / 2)?;
        settings.workers = bounded_u64(object, "workers", settings.workers, 0, u64::MAX / 2)?;
        settings.auto_skip = match object.get("auto_skip") {
            None => false,
            Some(Value::Bool(flag)) => *flag,
            Some(other) => {
                return Err(format!(
                    "The field 'auto_skip' expects a boolean, got {other}"
                ))
            }
        };
        Ok(settings)
    }

    /// The effective settings as JSON, printed in the report so a run can be
    /// reproduced exactly.
    pub fn to_json(&self) -> Value {
        json!({
            "action": self.action,
            "action_value": self.action_value,
            "source": self.source,
            "sources": self.sources,
            "output": self.output,
            "sidecar": self.sidecar,
            "overwrite": self.overwrite,
            "save": self.save,
            "marker": self.marker,
            "index": self.index,
            "kind": self.kind,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "note": self.note,
            "formats": self.formats,
            "duration_ms": self.duration_ms,
            "sample_fps": self.sample_fps,
            "black_threshold": self.black_threshold,
            "black_spread": self.black_spread,
            "black_min_ms": self.black_min_ms,
            "silence_threshold_db": self.silence_threshold_db,
            "silence_min_ms": self.silence_min_ms,
            "audio_block_ms": self.audio_block_ms,
            "match_threshold": self.match_threshold,
            "match_min_ms": self.match_min_ms,
            "match_step_ms": self.match_step_ms,
            "repeat_search_seconds": self.repeat_search_seconds,
            "intro_min_ms": self.intro_min_ms,
            "credits_edge_density": self.credits_edge_density,
            "credits_min_ms": self.credits_min_ms,
            "credits_tail_share": self.credits_tail_share,
            "min_confidence": self.min_confidence,
            "max_frames": self.max_frames,
            "workers": self.workers,
            "auto_skip": self.auto_skip,
        })
    }
}

fn bounded_f64(object: &serde_json::Map<String, Value>, key: &str, default: f64, low: f64, high: f64) -> R<f64> {
    let Some(raw) = object.get(key) else {
        return Ok(default);
    };
    let value = raw
        .as_f64()
        .ok_or_else(|| format!("The field '{key}' expects a number"))?;
    if !value.is_finite() || value < low || value > high {
        return Err(format!("The field '{key}' must sit in {low}..={high}"));
    }
    Ok(value)
}

/// Splits the comma, semicolon, or newline separated list the GUI's text
/// fields carry into the items a list field expects.
fn split_list(text: &str) -> Vec<String> {
    text.split([',', ';', '\n', '\r'])
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Reads a list field that either arrives as a JSON array of strings or,
/// from the GUI's text field, as one separated string.
fn list_field(object: &serde_json::Map<String, Value>, key: &str) -> Vec<String> {
    match object.get(key) {
        Some(Value::String(text)) => split_list(text),
        Some(value) => value
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default(),
        None => Vec::new(),
    }
}

fn bounded_u64(object: &serde_json::Map<String, Value>, key: &str, default: u64, low: u64, high: u64) -> R<u64> {
    let Some(raw) = object.get(key) else {
        return Ok(default);
    };
    let value = raw
        .as_u64()
        .ok_or_else(|| format!("The field '{key}' expects a whole number"))?;
    if value < low || value > high {
        return Err(format!("The field '{key}' must sit in {low}..={high}"));
    }
    Ok(value)
}

/// The operation entry point: one request, one action, one JSON report.
pub fn operation(input: &Value) -> R<Value> {
    let settings = Settings::from_value(input)?;
    match settings.action.as_str() {
        "analyze" => analyze(&settings),
        "markers" => markers_action(&settings),
        "export" => export(&settings),
        other => Err(format!("Unknown action '{other}'")),
    }
}

/// Expands `source` and `sources` into the concrete media file list. A
/// directory contributes every video file it holds, sorted by name, which is
/// how a season folder becomes a batch.
fn resolve_sources(settings: &Settings) -> R<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = Vec::new();
    if !settings.sources.is_empty() {
        for source in &settings.sources {
            paths.push(PathBuf::from(source));
        }
    } else if !settings.source.is_empty() {
        let source = Path::new(&settings.source);
        if source.is_dir() {
            let entries = std::fs::read_dir(source)
                .map_err(|e| format!("Read {}: {e}", source.display()))?;
            let mut found: Vec<PathBuf> = entries
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .map(|name| {
                            path.extension()
                                .map(|ext| {
                                    VIDEO_EXTENSIONS
                                        .iter()
                                        .any(|known| ext.eq_ignore_ascii_case(known))
                                })
                                .unwrap_or(false)
                                && !name.starts_with('.')
                        })
                        .unwrap_or(false)
                })
                .collect();
            found.sort();
            if found.is_empty() {
                return Err(format!(
                    "{} holds no video file the marker detector reads",
                    source.display()
                ));
            }
            paths.extend(found);
        } else {
            paths.push(source.to_path_buf());
        }
    }
    if paths.is_empty() {
        return Err("Provide a source file, a source folder, or a sources list".to_owned());
    }
    for path in &paths {
        if !path.is_file() {
            return Err(format!("{} is not a file", path.display()));
        }
    }
    Ok(paths)
}

/// The per-episode marker list after merging batch and fallback findings.
fn merge_markers(
    batch: Vec<Marker>,
    fallback: Vec<Marker>,
    settings: &Settings,
    duration_ms: u64,
) -> Vec<Marker> {
    let mut merged: Vec<Marker> = Vec::new();
    for candidate in batch.into_iter().chain(fallback) {
        let mut candidate = candidate;
        if duration_ms > 0 {
            candidate.end_ms = candidate.end_ms.min(duration_ms);
            candidate.start_ms = candidate.start_ms.min(candidate.end_ms.saturating_sub(1));
        }
        if candidate.end_ms <= candidate.start_ms {
            continue;
        }
        if candidate.confidence < settings.min_confidence {
            continue;
        }
        // One marker per kind per episode: the stronger finding wins and the
        // weaker one's evidence is kept beside it.
        let clash = merged
            .iter_mut()
            .find(|existing| existing.kind == candidate.kind);
        match clash {
            Some(existing) => {
                if candidate.confidence > existing.confidence {
                    let mut evidence = std::mem::take(&mut existing.evidence);
                    evidence.extend(candidate.evidence.iter().cloned());
                    *existing = candidate;
                    existing.evidence = evidence;
                } else {
                    existing.evidence.extend(candidate.evidence);
                    existing.evidence.sort();
                    existing.evidence.dedup();
                }
            }
            None => merged.push(candidate),
        }
    }
    merged.sort_by(|a, b| {
        let rank = |kind: &str| MARKER_KINDS.iter().position(|known| *known == kind).unwrap_or(9);
        a.start_ms
            .cmp(&b.start_ms)
            .then_with(|| rank(&a.kind).cmp(&rank(&b.kind)))
    });
    merged
}

/// The `analyze` action: detect markers over one file or a batch of episodes.
fn analyze(settings: &Settings) -> R<Value> {
    let paths = resolve_sources(settings)?;
    let workers = if settings.workers == 0 {
        std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            .min(paths.len())
            .max(1)
    } else {
        usize::try_from(settings.workers).unwrap_or(usize::MAX)
    };
    let analyses = run_analyses(&paths, settings, workers)?;
    let count = analyses.len();
    let batch = if count >= 2 {
        Some(detection::match_batch(&analyses, settings))
    } else {
        None
    };
    let mut episodes: Vec<Value> = Vec::new();
    let mut sidecars_written: Vec<Value> = Vec::new();
    for (index, analysis) in analyses.iter().enumerate() {
        let mut markers: Vec<Marker> = Vec::new();
        if let Some(batch) = batch.as_ref() {
            markers.extend(batch.head_markers[index].iter().cloned());
            markers.extend(batch.credits[index].iter().cloned());
        }
        // The single-file fallback runs for every episode: it adds the
        // visual-credits and silence-boundary findings the audio match cannot
        // see, and `merge_markers` keeps the stronger of any overlap.
        markers.extend(detection::single_file_markers(analysis, settings));
        let markers = merge_markers(markers, Vec::new(), settings, analysis.duration_ms);
        let mut entry = analysis.to_json();
        entry["markers"] = Value::Array(
            markers
                .iter()
                .map(|marker| {
                    let mut value = marker.to_json();
                    value["evidence"] = Value::Array(
                        marker
                            .evidence
                            .iter()
                            .map(|item| Value::String(item.clone()))
                            .collect(),
                    );
                    value
                })
                .collect(),
        );
        if settings.save {
            let sidecar = store::sidecar_path_for(Path::new(&analysis.path));
            let mut document = MarkerStore::new(Path::new(&analysis.path));
            document.markers = markers.clone();
            document.updated_ms = now_ms();
            document
                .save(&sidecar, settings.overwrite || !sidecar.exists())
                .map_err(|e| format!("{}: {e}", sidecar.display()))?;
            sidecars_written.push(json!({
                "source": analysis.path,
                "sidecar": sidecar.to_string_lossy(),
                "markers": markers.len(),
            }));
        }
        episodes.push(entry);
    }
    let mut report = json!({
        "operation": "intro_credits_markers",
        "action": "analyze",
        "settings": settings.to_json(),
        "episodes": episodes,
    });
    if let Some(batch) = batch.as_ref() {
        report["batch"] = batch.summary.clone();
    }
    if settings.save {
        report["sidecars"] = Value::Array(sidecars_written);
    }
    Ok(report)
}

/// Runs the per-file analyses across `workers` threads, keeping the caller's
/// file order.
fn run_analyses(
    paths: &[PathBuf],
    settings: &Settings,
    workers: usize,
) -> R<Vec<detection::FileAnalysis>> {
    let count = paths.len();
    let slots: Vec<std::sync::Mutex<Option<detection::FileAnalysis>>> =
        (0..count).map(|_| std::sync::Mutex::new(None)).collect();
    let failures: Vec<std::sync::Mutex<Option<String>>> =
        (0..count).map(|_| std::sync::Mutex::new(None)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers.min(count).max(1) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if index >= paths.len() {
                    break;
                }
                let outcome = detection::analyse_file(&paths[index], settings);
                match outcome {
                    Ok(analysis) => {
                        *slots[index].lock().unwrap_or_else(|e| e.into_inner()) = Some(analysis);
                    }
                    Err(error) => {
                        *failures[index].lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                    }
                }
            });
        }
    });
    let mut out = Vec::with_capacity(count);
    for (index, (slot, failure_slot)) in
        slots.into_iter().zip(failures.into_iter()).enumerate()
    {
        let analysis = slot.into_inner().unwrap_or_else(|e| e.into_inner());
        match analysis {
            Some(analysis) => out.push(analysis),
            None => {
                let failure = failure_slot.into_inner().unwrap_or_else(|e| e.into_inner());
                return Err(failure.unwrap_or_else(|| {
                    format!("{} could not be analysed", paths[index].display())
                }));
            }
        }
    }
    Ok(out)
}

/// The `markers` action: list, add, edit, or remove markers in the sidecar.
fn markers_action(settings: &Settings) -> R<Value> {
    let sidecar = marker_sidecar_path(settings)?;
    let mut document = MarkerStore::load(&sidecar)?;
    let result = match settings.action_value.as_str() {
        "list" => json!({"action": "list"}),
        "add" => {
            let mut marker = match settings.marker.as_ref() {
                Some(marker) => Marker::from_value(marker)?,
                None => {
                    // The GUI's marker panel carries the fields at the top
                    // level, so a hand-made marker can be built from them.
                    let kind = settings.kind.as_str();
                    if kind.is_empty() {
                        return Err("The add action needs a marker object or a kind".to_owned());
                    }
                    if !MARKER_KINDS.contains(&kind) {
                        return Err(format!("Unknown marker kind '{kind}'"));
                    }
                    let start_ms = settings
                        .start_ms
                        .ok_or("The add action needs a start_ms")?;
                    let end_ms = settings
                        .end_ms
                        .ok_or("The add action needs an end_ms")?;
                    Marker {
                        kind: kind.to_owned(),
                        start_ms,
                        end_ms,
                        confidence: 1.0,
                        source: "manual".to_owned(),
                        evidence: Vec::new(),
                        note: settings.note.clone(),
                    }
                }
            };
            if marker.source != "manual" {
                marker.source = "manual".to_owned();
                marker.confidence = 1.0;
                marker.evidence.clear();
            }
            if marker.end_ms <= marker.start_ms {
                return Err(format!(
                    "The added marker ends at {} ms which is not after its {} ms start",
                    marker.end_ms, marker.start_ms
                ));
            }
            document.markers.push(marker);
            document.markers.sort_by(|a, b| a.start_ms.cmp(&b.start_ms));
            json!({"action": "add"})
        }
        "edit" => {
            let index = settings
                .index
                .ok_or("The edit action needs an index")? as usize;
            let Some(marker) = document.markers.get_mut(index) else {
                return Err(format!(
                    "The marker index {index} is outside the {} markers",
                    document.markers.len()
                ));
            };
            let kind = settings
                .marker
                .as_ref()
                .and_then(|marker| marker.get("kind"))
                .and_then(Value::as_str)
                .filter(|kind| !kind.is_empty())
                .or_else(|| {
                    if settings.kind.is_empty() {
                        None
                    } else {
                        Some(settings.kind.as_str())
                    }
                });
            if let Some(kind) = kind {
                if !MARKER_KINDS.contains(&kind) {
                    return Err(format!("Unknown marker kind '{kind}'"));
                }
                marker.kind = kind.to_owned();
            }
            if let Some(start) = settings.start_ms {
                marker.start_ms = start;
            }
            if let Some(end) = settings.end_ms {
                marker.end_ms = end;
            }
            if !settings.note.is_empty() {
                marker.note = settings.note.clone();
            }
            if marker.end_ms <= marker.start_ms {
                return Err(format!(
                    "The edited marker ends at {} ms which is not after its {} ms start",
                    marker.end_ms, marker.start_ms
                ));
            }
            document.markers.sort_by(|a, b| a.start_ms.cmp(&b.start_ms));
            json!({"action": "edit", "index": index})
        }
        "remove" => {
            let index = settings
                .index
                .ok_or("The remove action needs an index")? as usize;
            if index >= document.markers.len() {
                return Err(format!(
                    "The marker index {index} is outside the {} markers",
                    document.markers.len()
                ));
            }
            document.markers.remove(index);
            json!({"action": "remove", "index": index})
        }
        other => return Err(format!("Unknown markers action '{other}'")),
    };
    document.updated_ms = now_ms();
    document
        .save(&sidecar, true)
        .map_err(|e| format!("{}: {e}", sidecar.display()))?;
    Ok(json!({
        "operation": "intro_credits_markers",
        "action": "markers",
        "sidecar": sidecar.to_string_lossy(),
        "result": result,
        "store": document.to_json(),
    }))
}

/// Resolves the sidecar path the `markers` and `export` actions work on.
fn marker_sidecar_path(settings: &Settings) -> R<PathBuf> {
    if !settings.sidecar.is_empty() {
        return Ok(PathBuf::from(&settings.sidecar));
    }
    if settings.source.is_empty() {
        return Err("Provide a source or a sidecar".to_owned());
    }
    let source = Path::new(&settings.source);
    if source.extension().map(|ext| ext.eq_ignore_ascii_case("json")).unwrap_or(false) {
        return Ok(source.to_path_buf());
    }
    if !source.is_file() {
        return Err(format!("{} is not a file", source.display()));
    }
    Ok(store::sidecar_path_for(source))
}

/// The `export` action: render the markers as chapters and sidecar metadata.
fn export(settings: &Settings) -> R<Value> {
    for format in &settings.formats {
        if !EXPORT_FORMATS.contains(&format.as_str()) {
            return Err(format!(
                "Unknown export format '{format}'; expected one of {}",
                EXPORT_FORMATS.join(", ")
            ));
        }
    }
    let sidecar = marker_sidecar_path(settings)?;
    let document = MarkerStore::load(&sidecar)?;
    if document.markers.is_empty() {
        return Err(format!(
            "{} carries no markers to export",
            sidecar.display()
        ));
    }
    let duration_ms = match settings.duration_ms {
        Some(duration) => duration,
        None => {
            // Probe the media when it is reachable; otherwise the export uses
            // the last marker's end as the horizon.
            let media = media_path_for(&sidecar, settings);
            media
                .as_ref()
                .and_then(|path| crate::media_pipeline::profile::profile(path).ok())
                .and_then(|profile| {
                    profile.duration.filter(|s| s.is_finite() && *s > 0.0).map(|s| (s * 1000.0).round() as u64)
                })
                .unwrap_or_else(|| {
                    document
                        .markers
                        .iter()
                        .map(|marker| marker.end_ms)
                        .max()
                        .unwrap_or(0)
                })
        }
    };
    let base = if !settings.output.is_empty() {
        PathBuf::from(&settings.output)
    } else {
        sidecar
            .parent()
            .unwrap_or(Path::new("."))
            .join(
                sidecar
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().trim_end_matches(".intro-markers").to_owned())
                    .unwrap_or_else(|| "markers".to_owned()),
            )
    };
    let mut written: Vec<Value> = Vec::new();
    if settings.formats.iter().any(|format| format == "chapters") {
        let paths = store::export_chapters(&document, &base, duration_ms, settings.overwrite)
            .map_err(|e| format!("{e}"))?;
        for path in paths {
            written.push(json!({"format": "chapters", "path": path.to_string_lossy()}));
        }
    }
    if settings.formats.iter().any(|format| format == "sidecar") {
        let path = base.with_file_name(format!(
            "{}.{}",
            base.file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_else(|| "markers".to_owned()),
            store::SIDECAR_SUFFIX
        ));
        document
            .save(&path, settings.overwrite || !path.exists())
            .map_err(|e| format!("{e}"))?;
        written.push(json!({"format": "sidecar", "path": path.to_string_lossy()}));
    }
    Ok(json!({
        "operation": "intro_credits_markers",
        "action": "export",
        "source": document.source,
        "duration_ms": duration_ms,
        "markers": document.markers.len(),
        "written": written,
    }))
}

/// The media path a sidecar belongs to, when it can be resolved.
fn media_path_for(sidecar: &Path, settings: &Settings) -> Option<PathBuf> {
    if !settings.source.is_empty() {
        let source = Path::new(&settings.source);
        if source.is_file() {
            return Some(source.to_path_buf());
        }
    }
    let stem = sidecar.file_stem()?.to_string_lossy();
    let stem = stem.trim_end_matches(".intro-markers");
    let candidate = sidecar.parent()?.join(stem);
    // The media may carry any video extension; try the sidecar's own family.
    for extension in ["mp4", "mkv", "mov", "m4v"] {
        let mut path = candidate.clone().into_os_string();
        path.push(format!(".{extension}"));
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

/// Whole milliseconds since the epoch.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_millis() as u64)
        .unwrap_or(0)
}

/// The marker store the built-in player and the library read for one media
/// file, when it carries sidecar markers.
pub fn markers_for(media: &Path) -> Option<MarkerStore> {
    store::markers_for(media)
}

/// Whether the player should auto-skip the intro at `position_ms`, per the
/// `intro_credits_markers.auto_skip` setting and the marker store.
pub fn auto_skip_target(store: &MarkerStore, position_ms: u64, enabled: bool) -> Option<u64> {
    if !enabled {
        return None;
    }
    store
        .sorted()
        .into_iter()
        .find(|marker| {
            marker.kind == "intro" && position_ms >= marker.start_ms && position_ms < marker.end_ms
        })
        .map(|marker| marker.end_ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_validate_and_round_trip() {
        let settings = Settings::from_value(&json!({})).unwrap();
        assert_eq!(settings.action, "analyze");
        assert_eq!(settings.action_value, "list");
        let value = settings.to_json();
        let again = Settings::from_value(&value).unwrap();
        assert_eq!(again.to_json(), value);
    }

    #[test]
    fn unknown_fields_and_ranges_are_refused() {
        assert!(Settings::from_value(&json!({"colour": "red"})).is_err());
        assert!(Settings::from_value(&json!({"action": "scan"})).is_err());
        assert!(Settings::from_value(&json!({"sample_fps": 0.0})).is_err());
        assert!(Settings::from_value(&json!({"match_threshold": 1.5})).is_err());
        assert!(Settings::from_value(&json!({"black_threshold": 300})).is_err());
        assert!(Settings::from_value(&json!({"workers": -1})).is_err());
    }

    #[test]
    fn explicit_values_are_accepted() {
        let settings = Settings::from_value(&json!({
            "action": "analyze",
            "source": "/x/e01.mp4",
            "sample_fps": 4.0,
            "black_threshold": 32,
            "match_threshold": 0.9,
            "workers": 3,
            "save": true,
        }))
        .unwrap();
        assert_eq!(settings.source, "/x/e01.mp4");
        assert_eq!(settings.sample_fps, 4.0);
        assert_eq!(settings.black_threshold, 32);
        assert_eq!(settings.match_threshold, 0.9);
        assert_eq!(settings.workers, 3);
        assert!(settings.save);
    }

    #[test]
    fn merge_keeps_the_stronger_marker_and_unions_evidence() {
        let settings = Settings::default();
        let strong = Marker {
            kind: "intro".to_owned(),
            start_ms: 0,
            end_ms: 40_000,
            confidence: 0.9,
            source: "detected".to_owned(),
            evidence: vec!["audio_repeat:1:0.95".to_owned()],
            note: String::new(),
        };
        let weak = Marker {
            kind: "intro".to_owned(),
            start_ms: 0,
            end_ms: 38_000,
            confidence: 0.6,
            source: "detected".to_owned(),
            evidence: vec!["silence_boundary:38000".to_owned()],
            note: String::new(),
        };
        let other = Marker {
            kind: "end_credits".to_owned(),
            start_ms: 200_000,
            end_ms: 240_000,
            confidence: 0.8,
            source: "detected".to_owned(),
            evidence: vec!["credit_visual_run".to_owned()],
            note: String::new(),
        };
        let merged = merge_markers(vec![strong], vec![weak, other], &settings, 250_000);
        assert_eq!(merged.len(), 2);
        let intro = merged.iter().find(|m| m.kind == "intro").unwrap();
        assert_eq!(intro.confidence, 0.9);
        assert_eq!(intro.end_ms, 40_000);
        assert!(intro.evidence.contains(&"silence_boundary:38000".to_owned()));
        assert!(intro.evidence.contains(&"audio_repeat:1:0.95".to_owned()));
    }

    #[test]
    fn merge_clamps_to_the_duration_and_drops_weak_markers() {
        let settings = Settings::default();
        let marker = Marker {
            kind: "intro".to_owned(),
            start_ms: 0,
            end_ms: 999_000,
            confidence: 0.9,
            source: "detected".to_owned(),
            evidence: Vec::new(),
            note: String::new(),
        };
        let merged = merge_markers(vec![marker], Vec::new(), &settings, 250_000);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].end_ms, 250_000);
        let weak = Marker {
            kind: "recap".to_owned(),
            start_ms: 50_000,
            end_ms: 60_000,
            confidence: 0.1,
            source: "detected".to_owned(),
            evidence: Vec::new(),
            note: String::new(),
        };
        let merged = merge_markers(vec![weak], Vec::new(), &settings, 250_000);
        assert!(merged.is_empty());
    }

    #[test]
    fn auto_skip_needs_the_setting_and_an_intro_marker() {
        let mut store = MarkerStore::new(Path::new("/x/e01.mp4"));
        store.markers.push(Marker {
            kind: "intro".to_owned(),
            start_ms: 0,
            end_ms: 38_000,
            confidence: 0.9,
            source: "detected".to_owned(),
            evidence: Vec::new(),
            note: String::new(),
        });
        assert_eq!(auto_skip_target(&store, 10_000, false), None);
        assert_eq!(auto_skip_target(&store, 10_000, true), Some(38_000));
        assert_eq!(auto_skip_target(&store, 38_000, true), None);
        assert_eq!(auto_skip_target(&store, 100_000, true), None);
    }

    #[test]
    fn kind_labels_are_human() {
        assert_eq!(kind_label("intro"), "Intro");
        assert_eq!(kind_label("end_credits"), "End credits");
        assert_eq!(kind_label("recap"), "Recap");
        assert_eq!(kind_label("preview"), "Preview");
    }

    #[test]
    fn workers_above_256_are_accepted_without_clamping() {
        let settings = Settings::from_value(&json!({ "workers": 512 })).unwrap();
        assert_eq!(settings.workers, 512);
        assert_eq!(settings.to_json()["workers"], json!(512));
        validate_default_field("workers", json!(1024)).unwrap();
        assert!(Settings::from_value(&json!({ "workers": -1 })).is_err());
        assert!(validate_default_field("workers", json!(-1)).is_err());
    }

    #[test]
    fn detection_module_is_wired_under_neutral_name() {
        assert_eq!(detection::FINGERPRINT_BANDS, 16);
        assert_eq!(detection::FINGERPRINT_RATE, 8000);
    }
}