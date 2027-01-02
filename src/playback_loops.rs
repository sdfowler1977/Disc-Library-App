//! A-B repeat loops for the player: loop points, repeat budgets, saved named
//! loops and clip export.
//!
//! A loop is a named span of one media item. Loops are saved on this machine
//! and are anonymous — a loop carries no account, no user and no network
//! identity — and several loops may be saved for one media item. The player
//! loads the loop a media item activates and repeats the span until its
//! repeat budget runs out; a budget of zero repeats the span without end.
//! Export copies the span out of the source into a file of its own without
//! touching the source.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::interchange_atoms::Chapter;
use crate::media_pipeline::mp4::{
    self,
    sample_edits::{copy_selection, verify_copied_movie, SampleEntry, TrackEdit},
};

type R<T> = Result<T, String>;

/// The request fields the loops operation accepts.
pub const FIELDS: [&str; 8] = [
    "action",
    "source",
    "name",
    "start_ms",
    "end_ms",
    "repeats",
    "output",
    "overwrite",
];

/// The setting that carries the repeat budget of a loop saved without an
/// explicit count.
pub const REPEATS_SETTING: &str = "playback_loops.default_repeats";

/// The setting that carries the grid live marks snap onto.
pub const SNAP_SETTING: &str = "playback_loops.mark_snap_ms";

/// One saved loop: a named span of one media item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Loop {
    /// The media item the loop belongs to.
    pub source: String,
    /// The name the loop was saved under, unique within its media item.
    pub name: String,
    /// Where the loop starts, in milliseconds.
    pub start_ms: u64,
    /// Where the loop ends, in milliseconds.
    pub end_ms: u64,
    /// Extra passes after the first. Zero repeats without end.
    pub repeats: u64,
}

impl Loop {
    /// The span of the loop and its repeat budget.
    pub fn span(&self) -> (u64, u64, u64) {
        (self.start_ms, self.end_ms, self.repeats)
    }
}

// ---------------------------------------------------------------------------
// The loop clock
// ---------------------------------------------------------------------------

/// What the loop clock decides when the playhead reaches the loop end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopAdvance {
    /// The span keeps repeating: playback resumes at `at_ms`, which carries
    /// the overshoot past the loop end into the next pass.
    Continue { at_ms: u64 },
    /// The repeat budget is spent: playback stops at `at_ms`.
    Finished { at_ms: u64 },
}

/// The playback clock of one loop: it counts the passes that completed and
/// decides where playback goes when the playhead reaches the loop end.
///
/// The overshoot past the loop end carries into the next pass, so a frame
/// that arrives late is not lost and the picture and the sound resume at the
/// same place on every pass.
#[derive(Clone, Copy, Debug)]
pub struct LoopClock {
    start_ms: u64,
    end_ms: u64,
    repeats: u64,
    // The initial pass plus u64::MAX repeats needs one more bit.
    completed: u128,
}

impl LoopClock {
    /// A clock for a span that repeats `repeats` times. Zero repeats
    /// without end.
    pub fn new(start_ms: u64, end_ms: u64, repeats: u64) -> Self {
        Self {
            start_ms,
            end_ms,
            repeats,
            completed: 0,
        }
    }

    /// The span and the repeat budget the clock runs.
    pub fn spec(&self) -> (u64, u64, u64) {
        (self.start_ms, self.end_ms, self.repeats)
    }

    /// How many passes completed so far, saturating at the public counter's limit.
    pub fn completed(&self) -> u64 {
        u64::try_from(self.completed).unwrap_or(u64::MAX)
    }

    pub(crate) fn finished(&self) -> bool {
        self.repeats != 0 && self.completed > u128::from(self.repeats)
    }

    /// Count the passes anew, for a loop played from its beginning.
    pub fn reset(&mut self) {
        self.completed = 0;
    }

    /// The playhead reached or passed the loop end. Counts the completed
    /// pass and returns where playback goes next.
    pub fn advance(&mut self, position_ms: u64) -> LoopAdvance {
        self.completed = self.completed.saturating_add(1);
        if self.finished() {
            return LoopAdvance::Finished {
                at_ms: self.end_ms,
            };
        }
        let overshoot = position_ms.saturating_sub(self.end_ms);
        let wrapped = self.start_ms.saturating_add(overshoot);
        let at_ms = if wrapped >= self.end_ms {
            self.start_ms
        } else {
            wrapped
        };
        LoopAdvance::Continue { at_ms }
    }
}

/// Snap a timestamp onto a marking grid. A grid of zero leaves the
/// timestamp as it is.
pub fn snap(ms: u64, snap_ms: u64) -> u64 {
    if snap_ms == 0 {
        return ms;
    }
    let remainder = ms % snap_ms;
    let next = snap_ms - remainder;
    if remainder >= next {
        ms.saturating_add(next)
    } else {
        ms - remainder
    }
}

/// What a loop mark did, for the surface to announce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopMark {
    /// The grid placed this mark past the media. Existing marks are unchanged.
    OutsideMedia { at_ms: u64, duration_ms: u64 },
    /// The mark is held; the loop completes when the other end is marked.
    Held { at_ms: u64 },
    /// Both ends are marked and the loop is set.
    Set { start_ms: u64, end_ms: u64 },
    /// The mark moved the start or the end of a running loop.
    Moved { start_ms: u64, end_ms: u64 },
}

// ---------------------------------------------------------------------------
// The saved loop store
// ---------------------------------------------------------------------------

/// The loops saved on this machine, and the loop each media item activates.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LoopStore {
    /// Every saved loop.
    #[serde(default)]
    pub loops: Vec<Loop>,
    /// The loop each media item activates, keyed by normalized source path.
    #[serde(default)]
    pub active: BTreeMap<String, String>,
}

/// The data directory the store lives in, mirroring the queue's resolution.
pub fn data_dir() -> PathBuf {
    let mut ex = crate::overrides::ExtraSettings::default();
    if std::env::var_os("DISC_LIBRARY_DATA").is_none() {
        if let Ok(s) = fs::read_to_string(crate::overrides::default_data_dir().join("settings")) {
            ex.load_from_lines(s.lines().skip(16));
        }
    }
    crate::overrides::resolve_data_dir(&ex).value
}

/// The file the store is saved in.
pub fn store_path() -> PathBuf {
    data_dir().join("loops.json")
}

/// Read the store. A machine that never saved a loop holds an empty one.
pub fn load_store() -> R<LoopStore> {
    load_store_at(&store_path())
}

/// Read the store from an explicit path.
pub fn load_store_at(path: &Path) -> R<LoopStore> {
    match fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text)
            .map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(LoopStore::default()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Write the store, replacing the file in one step.
pub fn save_store(store: &LoopStore) -> R<()> {
    save_store_at(store, &store_path())
}

/// Write the store to an explicit path.
pub fn save_store_at(store: &LoopStore, path: &Path) -> R<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let text = serde_json::to_string_pretty(store).map_err(|e| e.to_string())?;
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file =
        File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    file.write_all(text.as_bytes())
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("{}: {e}", tmp.display()))?;
    drop(file);
    fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

impl LoopStore {
    /// The path a source is stored under: the canonical path when the file
    /// exists, so the same file reached under different names is one item.
    pub fn normalize_source(path: &Path) -> String {
        path.canonicalize()
            .unwrap_or_else(|_| path.to_path_buf())
            .to_string_lossy()
            .into_owned()
    }

    /// The loop saved under a name for one media item.
    pub fn find(&self, source: &str, name: &str) -> Option<&Loop> {
        self.loops
            .iter()
            .find(|l| l.source == source && l.name == name)
    }

    /// The loop the media item activates.
    pub fn find_active(&self, source: &str) -> Option<&Loop> {
        let name = self.active.get(source)?;
        self.find(source, name)
    }

    /// Save a loop, replacing the loop already held under the same name.
    pub fn set(&mut self, loop_def: Loop) {
        match self
            .loops
            .iter_mut()
            .find(|l| l.source == loop_def.source && l.name == loop_def.name)
        {
            Some(slot) => *slot = loop_def,
            None => self.loops.push(loop_def),
        }
        self.loops
            .sort_by(|a, b| (&a.source, &a.name).cmp(&(&b.source, &b.name)));
    }

    /// Drop the loop saved under a name. Reports whether one was there.
    pub fn remove(&mut self, source: &str, name: &str) -> bool {
        let before = self.loops.len();
        self.loops.retain(|l| !(l.source == source && l.name == name));
        if self.active.get(source).map(String::as_str) == Some(name) {
            self.active.remove(source);
        }
        self.loops.len() != before
    }

    /// Drop every loop saved for one media item. Reports how many went.
    pub fn clear_source(&mut self, source: &str) -> usize {
        let before = self.loops.len();
        self.loops.retain(|l| l.source != source);
        self.active.remove(source);
        before - self.loops.len()
    }

    /// Activate a saved loop for its media item.
    pub fn activate(&mut self, source: &str, name: &str) -> R<()> {
        if self.find(source, name).is_none() {
            return Err(format!("No saved loop {name:?} for this source"));
        }
        self.active.insert(source.to_owned(), name.to_owned());
        Ok(())
    }

    /// The next free name for a loop of one media item.
    pub fn auto_name(&self, source: &str) -> String {
        let taken = |name: &str| {
            self.loops
                .iter()
                .any(|l| l.source == source && l.name == name)
        };
        let mut n = 1u32;
        while taken(&format!("loop-{n}")) {
            n += 1;
        }
        format!("loop-{n}")
    }
}

/// The loop the media item activates, if one is saved and active.
pub fn active_loop_for(source: &Path) -> Option<Loop> {
    load_store().ok().and_then(|store| {
        let key = LoopStore::normalize_source(source);
        store.find_active(&key).cloned()
    })
}

/// The repeat budget a loop saved without an explicit count carries.
pub fn default_repeats() -> u64 {
    setting_u64(REPEATS_SETTING, 0)
}

/// The grid live marks snap onto.
pub fn mark_snap_ms() -> u64 {
    setting_u64(SNAP_SETTING, 0)
}

/// Read one integer setting from the saved registry, falling back to the
/// built-in default when the registry cannot be read.
fn setting_u64(key: &str, fallback: u64) -> u64 {
    let path = data_dir().join("studio.json");
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(_) => return fallback,
    };
    let document: Value = match serde_json::from_str(&text) {
        Ok(document) => document,
        Err(_) => return fallback,
    };
    let registry =
        match crate::settings_registry::SettingsRegistry::from_json_value(&document) {
            Ok(registry) => registry,
            Err(_) => return fallback,
        };
    registry.get_u64(key).unwrap_or(fallback)
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Resolve a duration on the same millisecond clock for the player and saved
/// loops. A source without a container duration may still have timed frames.
pub fn media_duration_ms(path: &Path, seconds: Option<f64>) -> Option<u64> {
    seconds
        .filter(|s| s.is_finite() && *s > 0.0)
        .map(|s| (s * 1000.0).round() as u64)
        .or_else(|| {
            let wave = wav_layout(File::open(path).ok()?).ok()?;
            Some(wave.duration_ms())
        })
        .or_else(|| crate::watch_state::file_duration(path).ok())
}

pub(crate) fn validate_span(start_ms: u64, end_ms: u64, duration_ms: Option<u64>) -> R<()> {
    if start_ms >= end_ms {
        return Err("The loop start must sit before the loop end".into());
    }
    if let Some(duration) = duration_ms.filter(|&duration| end_ms > duration) {
        return Err(format!(
            "The loop end sits past the end of the media ({duration} ms)"
        ));
    }
    Ok(())
}

fn validate_source_span(path: &Path, start_ms: u64, end_ms: u64) -> R<()> {
    let seconds = crate::media_pipeline::profile::profile(path).ok().and_then(|p| p.duration);
    validate_span(start_ms, end_ms, media_duration_ms(path, seconds))
}

/// Validate a saved defaults document for the loops operation.
pub fn validate_defaults(x: &serde_json::Map<String, Value>) -> R<()> {
    for key in x.keys() {
        if !FIELDS.contains(&key.as_str()) {
            return Err(format!("playback_loops: unknown field {key:?}"));
        }
    }
    if x.get("overwrite").is_some_and(|v| !v.is_boolean()) {
        return Err("playback_loops: overwrite must be a boolean".into());
    }
    if let Some(value) = x.get("repeats") {
        value
            .as_u64()
            .ok_or("playback_loops: repeats must be a whole number")?;
    }
    for key in ["start_ms", "end_ms"] {
        if let Some(value) = x.get(key) {
            value.as_u64().ok_or_else(|| {
                format!("playback_loops: {key} must be a whole number of milliseconds")
            })?;
        }
    }
    Ok(())
}

/// Run one loops operation: set, list, delete, clear, activate or export a
/// saved loop.
pub fn operation(x: &Value) -> R<Value> {
    operation_at(x, &store_path())
}

/// The operation against an explicit store file, so a test never depends on
/// the machine's data directory.
pub fn operation_at(x: &Value, store_file: &Path) -> R<Value> {
    operation_with_renderer(x, store_file, render_audio)
}

/// The application also supplies its full decoded footage and audio writer.
/// All callers share the same store, stream-copy paths and publication rules.
pub fn operation_with_renderer(
    x: &Value,
    store_file: &Path,
    render: fn(&Path, u64, u64, &Path) -> R<Exported>,
) -> R<Value> {
    let obj = x
        .as_object()
        .ok_or("playback_loops: the request must be an object")?;
    for key in obj.keys() {
        if !FIELDS.contains(&key.as_str()) {
            return Err(format!("playback_loops: unknown field {key:?}"));
        }
    }
    let text = |key: &str| -> R<String> {
        obj.get(key)
            .map(Value::as_str)
            .flatten()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| format!("playback_loops: {key} is required"))
    };
    let whole = |key: &str| -> R<u64> {
        obj.get(key)
            .map(Value::as_u64)
            .flatten()
            .ok_or_else(|| format!("playback_loops: {key} must be a whole number"))
    };
    let action = obj.get("action").and_then(Value::as_str).unwrap_or("set");
    match action {
        "set" => {
            let source_path = PathBuf::from(text("source")?);
            if !source_path.is_file() {
                return Err(format!(
                    "The loop source does not exist: {}",
                    source_path.display()
                ));
            }
            let source = LoopStore::normalize_source(&source_path);
            let start_ms = whole("start_ms")?;
            let end_ms = whole("end_ms")?;
            validate_source_span(&source_path, start_ms, end_ms)?;
            let repeats = match obj.get("repeats") {
                Some(value) if !value.is_null() => whole("repeats")?,
                _ => default_repeats(),
            };
            let mut store = load_store_at(store_file)?;
            let name = match obj
                .get("name")
                .map(Value::as_str)
                .flatten()
                .map(str::trim)
            {
                Some(name) if !name.is_empty() => name.to_owned(),
                _ => store.auto_name(&source),
            };
            store.set(Loop {
                source: source.clone(),
                name: name.clone(),
                start_ms,
                end_ms,
                repeats,
            });
            save_store_at(&store, store_file)?;
            Ok(json!({
                "action": "set",
                "source": source,
                "name": name,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "repeats": repeats,
                "saved": store.loops.len(),
            }))
        }
        "list" => {
            let store = load_store_at(store_file)?;
            let filter = obj
                .get("source")
                .map(Value::as_str)
                .flatten()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| LoopStore::normalize_source(Path::new(s)));
            let loops: Vec<Value> = store
                .loops
                .iter()
                .filter(|l| {
                    filter
                        .as_deref()
                        .map_or(true, |wanted| l.source == wanted)
                })
                .map(|l| {
                    let active = store.active.get(&l.source).map(String::as_str)
                        == Some(l.name.as_str());
                    json!({
                        "source": l.source,
                        "name": l.name,
                        "start_ms": l.start_ms,
                        "end_ms": l.end_ms,
                        "repeats": l.repeats,
                        "active": active,
                    })
                })
                .collect();
            let count = loops.len();
            Ok(json!({"action": "list", "loops": loops, "count": count}))
        }
        "delete" => {
            let source = LoopStore::normalize_source(Path::new(&text("source")?));
            let name = text("name")?;
            let mut store = load_store_at(store_file)?;
            if !store.remove(&source, &name) {
                return Err(format!("No saved loop {name:?} for this source"));
            }
            save_store_at(&store, store_file)?;
            Ok(json!({
                "action": "delete",
                "source": source,
                "name": name,
                "deleted": true,
            }))
        }
        "clear" => {
            let source = LoopStore::normalize_source(Path::new(&text("source")?));
            let mut store = load_store_at(store_file)?;
            let cleared = store.clear_source(&source);
            save_store_at(&store, store_file)?;
            Ok(json!({
                "action": "clear",
                "source": source,
                "cleared": cleared,
            }))
        }
        "activate" => {
            let source = LoopStore::normalize_source(Path::new(&text("source")?));
            let name = text("name")?;
            let mut store = load_store_at(store_file)?;
            // A saved loop may predate a change to the media's length.
            if let Some(saved) = store.find(&source, &name) {
                validate_source_span(Path::new(&source), saved.start_ms, saved.end_ms)?;
            }
            store.activate(&source, &name)?;
            save_store_at(&store, store_file)?;
            Ok(json!({
                "action": "activate",
                "source": source,
                "name": name,
                "active": true,
            }))
        }
        "export" => {
            let source_path = PathBuf::from(text("source")?);
            if !source_path.is_file() {
                return Err(format!(
                    "The loop source does not exist: {}",
                    source_path.display()
                ));
            }
            let source = LoopStore::normalize_source(&source_path);
            let name = text("name")?;
            let store = load_store_at(store_file)?;
            let found = store
                .find(&source, &name)
                .cloned()
                .ok_or_else(|| format!("No saved loop {name:?} for this source"))?;
            let output = PathBuf::from(text("output")?);
            let parent = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            if !parent.is_dir() {
                return Err(format!(
                    "The export directory does not exist: {}",
                    parent.display()
                ));
            }
            let overwrite = obj.get("overwrite").map_or(Ok(false), |v| {
                v.as_bool().ok_or("playback_loops: overwrite must be a boolean")
            })?;
            let source_path = Path::new(&source);
            let target = parent.canonicalize().map_err(|e| e.to_string())?
                .join(output.file_name().ok_or("The export needs a file name")?);
            check_destination(source_path, store_file, &target, overwrite)?;
            validate_source_span(source_path, found.start_ms, found.end_ms)?;
            let stage = ClipStage::new(&target)?;
            let exported = write_clip(
                source_path, found.start_ms, found.end_ms, &stage.path, render,
            )?;
            stage.publish(source_path, store_file, &target, overwrite)?;
            Ok(json!({
                "action": "export",
                "source": source,
                "name": name,
                "output": output.to_string_lossy(),
                "start_ms": found.start_ms,
                "end_ms": found.end_ms,
                "duration_ms": exported.duration_ms,
                "tracks": exported.tracks,
            }))
        }
        other => Err(format!("playback_loops: unknown action {other:?}")),
    }
}

/// What an export produced: the length of the clip and the tracks it holds.
pub struct Exported {
    pub duration_ms: u64,
    pub tracks: usize,
}

fn check_destination(source: &Path, store: &Path, output: &Path, overwrite: bool) -> R<()> {
    use disc_os_ffi::fs::same_file_identity;
    match output.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{}: {e}", output.display())),
        Ok(_) if output == source || same_file_identity(source, output) => {
            Err("The export destination refers to the loop source".into())
        }
        Ok(_) if same_file_identity(store, output) => {
            Err("The export destination refers to the saved loops".into())
        }
        Ok(meta) if !meta.is_file() => Err("The export destination must be a regular file".into()),
        Ok(_) if !overwrite => Err(format!(
            "The export destination already exists: {}",
            output.display()
        )),
        Ok(_) => Ok(()),
    }
}

/// Container writers may open their own files. Give them a private, exclusive
/// directory on the destination volume, never the user's file name in place.
struct ClipStage {
    path: PathBuf,
}

impl ClipStage {
    fn new(target: &Path) -> R<Self> {
        use std::{collections::hash_map::RandomState, hash::BuildHasher};
        // The randomized name avoids contention. Exclusive directory creation
        // below is what guarantees ownership, even on a name collision.
        let nonce = RandomState::new().hash_one(target);
        let dir = target.with_file_name(format!(".loop-{nonce:016x}"));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder
            .create(&dir)
            .map_err(|e| format!("Cannot stage loop export: {e}"))?;
        Ok(Self {
            path: dir.join(target.file_name().unwrap()),
        })
    }

    fn publish(&self, source: &Path, store: &Path, output: &Path, overwrite: bool) -> R<()> {
        let file = File::options()
            .write(true)
            .open(&self.path)
            .map_err(|e| e.to_string())?;
        if file.metadata().map_err(|e| e.to_string())?.len() == 0 {
            return Err("The loop export produced an empty file".into());
        }
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        if overwrite {
            check_destination(source, store, output, true)?;
            fs::rename(&self.path, output)
        } else {
            // The initial check cannot protect against another export racing us.
            match disc_os_ffi::fs::atomic_move_no_replace(&self.path, output) {
                Err(e) if e.kind() == std::io::ErrorKind::Unsupported => fs::hard_link(&self.path, output),
                result => result,
            }
        }
        .map_err(|e| format!("Cannot publish {}: {e}", output.display()))
    }
}

impl Drop for ClipStage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_dir(self.path.parent().unwrap());
    }
}

fn write_clip(
    source: &Path,
    start: u64,
    end: u64,
    output: &Path,
    render: fn(&Path, u64, u64, &Path) -> R<Exported>,
) -> R<Exported> {
    use crate::audio_codecs::AudioFormat;
    use crate::media_pipeline::source::{detect, SourceKind};
    use crate::music_video_rip::cut::{cut, Container};

    // Choose readers by file contents. Only the requested output name selects
    // the delivery format, including when a source has been renamed.
    let format = AudioFormat::from_path(output);
    let kind = detect(source).ok();
    let no_extension = output.extension().is_none();
    let audio_only = output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mka"));
    if no_extension || format == Some(AudioFormat::Wav) {
        if let Ok(layout) = wav_layout(File::open(source).map_err(|e| e.to_string())?) {
            return export_wav(source, start, end, output, layout);
        }
    }
    if kind == Some(SourceKind::Mp4) {
        let mut head = [0; 12];
        File::open(source)
            .and_then(|mut f| f.read_exact(&mut head))
            .map_err(|e| e.to_string())?;
        let brand = match &head[8..12] {
            b"qt  " => AudioFormat::Mov,
            b"M4A " | b"M4B " => AudioFormat::M4a,
            _ => AudioFormat::Mp4,
        };
        let yolo = crate::memory_budget::effective_config().mode.is_yolo();
        if no_extension
            || format == Some(brand)
            || brand == AudioFormat::M4a
                && format == Some(AudioFormat::Alac)
                && mp4::read_tracks_budgeted(source, yolo)?
                    .iter()
                    .all(|t| t.codec == "alac")
        {
            return export_mp4(source, start, end, output);
        }
    }
    let remux = match (kind, format) {
        (Some(SourceKind::Matroska), Some(AudioFormat::Mkv | AudioFormat::Mp4)) => {
            !audio_only
                && crate::media_pipeline::mkv::read_mkv_metadata(source)?
                    .tracks
                    .iter()
                    .any(|t| {
                        t.track_type == 1
                            && (format == Some(AudioFormat::Mkv) || t.codec_id == "V_MPEG4/ISO/AVC")
                    })
        }
        (Some(SourceKind::Mp4), Some(AudioFormat::Mkv)) => {
            let yolo = crate::memory_budget::effective_config().mode.is_yolo();
            !audio_only
                && mp4::read_tracks_budgeted(source, yolo)?
                    .iter()
                    .any(|t| t.is_video() && matches!(t.codec.as_str(), "avc1" | "avc3"))
        }
        _ => false,
    };
    if remux {
        let container = if format == Some(AudioFormat::Mkv) {
            Container::Mkv
        } else {
            Container::Mp4
        };
        let clip = cut(
            source,
            output,
            start,
            end,
            container,
            &Default::default(),
            &Default::default(),
        )?;
        return Ok(Exported {
            duration_ms: clip.end_ms.saturating_sub(clip.start_ms),
            tracks: 1 + clip.audio_tracks + clip.subtitle_tracks,
        });
    }
    render(source, start, end, output)
}

/// Sample bounds are half-open. Use the same rounding on both sides so two
/// adjacent spans never duplicate or drop a frame.
pub fn frame_at(ms: u64, rate: u32) -> usize {
    usize::try_from(u128::from(ms) * u128::from(rate) / 1000).unwrap_or(usize::MAX)
}

fn render_audio(source: &Path, start: u64, end: u64, output: &Path) -> R<Exported> {
    use crate::audio_track_splitter::stream::{self, OutputFormat};
    let bytes = crate::preview_media_io::read_file_within_budget(source, 0)?;
    let input = stream::detect_format(&bytes).ok_or("Unrecognized loop source")?;
    let mut track = stream::decode_input(input, &bytes, source)?;
    drop(bytes);
    let first = frame_at(start, track.sample_rate);
    let last = frame_at(end, track.sample_rate);
    if first >= last || last > track.frames() {
        return Err("The loop span is outside the audio track".into());
    }
    track.samples.truncate(last * track.channels);
    track.samples.drain(..first * track.channels);
    let ext = output.extension().and_then(|e| e.to_str()).unwrap_or("source");
    let format = stream::resolve_output_format(OutputFormat::from_option(ext)?, input, None)?;
    let clip = stream::render_output(format, &track, &Default::default(), 0)?;
    File::create_new(output)
        .and_then(|mut file| file.write_all(&clip))
        .map_err(|e| e.to_string())?;
    Ok(Exported {
        duration_ms: track.frames() as u64 * 1000 / u64::from(track.sample_rate),
        tracks: 1,
    })
}

/// Copy one span of an MP4 source into a file of its own without touching
/// the source. A copy can only resume on a sync sample, so the picture
/// begins at the last sync sample at or before the loop start; the sound
/// and the subtitles line up with that real start, which is what keeps
/// picture and sound aligned across the clip.
fn export_mp4(source: &Path, start_ms: u64, end_ms: u64, output: &Path) -> R<Exported> {
    let yolo = crate::memory_budget::effective_config().mode.is_yolo();
    let tracks = mp4::read_tracks_budgeted(source, yolo)?;
    let (movie_clock, edits) = mp4::read_track_edits(source)?;
    if tracks.len() != edits.len() {
        return Err("The movie holds tracks its edit lists do not describe".into());
    }
    if tracks.iter().filter(|t| t.is_video()).count() > 1
        || tracks
            .iter()
            .any(|t| !t.is_video() && !t.is_audio() && !t.is_subtitle())
    {
        return Err(
            "Loop export copies one video, the sound and the subtitles of a movie"
                .into(),
        );
    }
    let mut clocks = Vec::with_capacity(tracks.len());
    for (index, t) in tracks.iter().enumerate() {
        let (orig_media_start, orig_delay_movie) = edits[index];
        clocks.push(track_clock(t, orig_media_start, orig_delay_movie, movie_clock)?);
    }
    let video_selection = match tracks.iter().position(|t| t.is_video()) {
        Some(index) => Some((
            index,
            select_video_range(
                &tracks[index],
                &clocks[index],
                edits[index].0,
                start_ms,
                end_ms,
            )?,
        )),
        None => None,
    };
    let (clip_start_num, clip_start_den) = match video_selection {
        Some((index, (_, _, video_vis_start_track))) => {
            let v_scale = u64::from(tracks[index].timescale);
            if u128::from(video_vis_start_track) * 1000 <= u128::from(start_ms) * u128::from(v_scale)
            {
                (video_vis_start_track, v_scale)
            } else {
                (start_ms, 1000)
            }
        }
        None => (start_ms, 1000),
    };
    let clip_start_ms = scale_round(clip_start_num, 1000, clip_start_den)?;
    let mut track_edits: Vec<TrackEdit> = Vec::with_capacity(tracks.len());
    let mut counts: Vec<usize> = Vec::with_capacity(tracks.len());
    for (index, t) in tracks.iter().enumerate() {
        let (orig_media_start, orig_delay_movie) = edits[index];
        let clock = &clocks[index];
        if t.is_subtitle() {
            let edit = build_subtitle_track_edit(
                t,
                clock,
                orig_media_start,
                movie_clock,
                clip_start_num,
                clip_start_den,
                end_ms,
            )?;
            let count = edit.samples.len();
            track_edits.push(edit);
            if count > 0 {
                counts.push(count);
            }
            continue;
        }
        // Video holds a contiguous decode-order slice starting at a sync
        // sample that covers every reordered picture overlapping
        // `[start_ms, end_ms)`. Audio holds every visible sample overlapping
        // `[clip_start, end_ms)`.
        let (first, last) = if let Some((video_idx, (first, last, _))) = video_selection {
            if index == video_idx {
                (first, last)
            } else {
                select_audio_range(
                    t,
                    clock,
                    orig_media_start,
                    clip_start_num,
                    clip_start_den,
                    end_ms,
                )?
            }
        } else {
            select_audio_range(
                t,
                clock,
                orig_media_start,
                clip_start_num,
                clip_start_den,
                end_ms,
            )?
        };
        let samples = (first..last)
            .map(|i| SampleEntry::Copy {
                index: i,
                duration: None,
            })
            .collect();
        let (media_start, delay_movie) = recompute_track_elst_for_clip(
            t,
            clock,
            orig_media_start,
            orig_delay_movie,
            movie_clock,
            first,
            last,
            clip_start_num,
            clip_start_den,
        )?;
        track_edits.push(TrackEdit {
            samples,
            media_start,
            delay_movie,
        });
        counts.push(last - first);
    }
    // The chapters that overlap the clip move onto the clip's clock; a
    // chapter that began before the clip's real start clamps onto its head.
    let chapters: Vec<Chapter> = mp4::read_chapters(source)?
        .into_iter()
        .filter(|chapter| chapter.end_ms > clip_start_ms && chapter.start_ms < end_ms)
        .map(|chapter| Chapter {
            start_ms: chapter.start_ms.saturating_sub(clip_start_ms),
            label: chapter.label,
        })
        .collect();
    let file =
        File::create_new(output).map_err(|e| format!("{}: {e}", output.display()))?;
    copy_selection(source, file, &tracks, &track_edits, &chapters)?;
    verify_copied_movie(output, &counts)?;
    let duration_ms = crate::media_pipeline::profile::profile(output)
        .ok()
        .and_then(|profile| {
            profile
                .duration
                .filter(|d| d.is_finite() && *d > 0.0)
                .map(|d| (d * 1000.0).round() as u64)
        })
        .unwrap_or_else(|| end_ms.saturating_sub(clip_start_ms));
    Ok(Exported {
        duration_ms,
        tracks: counts.len(),
    })
}

pub struct WavLayout {
    fmt_off: usize,
    fmt_size: usize,
    pub data_off: usize,
    pub frame_bytes: usize,
    pub total_frames: usize,
    pub rate: u32,
    pub channels: u16,
    pub code: u16,
    pub bits: u16,
}

impl WavLayout {
    fn duration_ms(&self) -> u64 {
        self.total_frames as u64 * 1000 / u64::from(self.rate)
    }
}

/// Read the same PCM frame boundaries for marking and export. Seeking over
/// the sample data keeps a duration check independent of the recording size.
pub fn wav_layout(mut source: impl Read + Seek) -> R<WavLayout> {
    let len = source.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    let mut read_at = |pos: usize, buf: &mut [u8]| {
        source.seek(SeekFrom::Start(pos as u64))
            .and_then(|_| source.read_exact(buf))
            .map_err(|e| e.to_string())
    };
    let mut header = [0; 12];
    read_at(0, &mut header)?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err("The loop source is not a WAV file".into());
    }
    let mut pos = 12usize;
    let mut fmt: Option<(usize, usize)> = None;
    let mut data: Option<(usize, usize)> = None;
    while pos as u64 + 8 <= len {
        let mut chunk = [0; 8];
        read_at(pos, &mut chunk)?;
        let id = &chunk[..4];
        let size = u32::from_le_bytes(chunk[4..].try_into().expect("four bytes")) as usize;
        let body = pos + 8;
        if (body + size) as u64 > len {
            return Err("The WAV file is truncated".into());
        }
        if id == b"fmt " {
            fmt = Some((body, size));
        } else if id == b"data" {
            data = Some((body, size));
        }
        pos = body + size + (size & 1);
    }
    let (fmt_off, fmt_size) = fmt.ok_or("The WAV file carries no format chunk")?;
    let (data_off, data_size) = data.ok_or("The WAV file carries no data chunk")?;
    if fmt_size < 16 {
        return Err("The WAV format chunk is too short".into());
    }
    let mut format = [0; 26];
    read_at(fmt_off, &mut format[..fmt_size.min(26)])?;
    let word = |at: usize| u16::from_le_bytes(format[at..at + 2].try_into().expect("two bytes"));
    // Both integer and floating-point PCM can be copied without quantizing.
    let code = if fmt_size >= 26 && word(0) == 0xfffe { word(24) } else { word(0) };
    if !matches!(code, 1 | 3) {
        return Err("Loop export slices PCM WAV sources only".into());
    }
    let channels = u32::from(word(2));
    let rate = u32::from_le_bytes(format[4..8].try_into().expect("four bytes"));
    let bits = u32::from(word(14));
    if channels == 0 || rate == 0 || bits == 0 || bits % 8 != 0 {
        return Err("The WAV format chunk is empty".into());
    }
    let frame_bytes = (channels * bits / 8) as usize;
    if frame_bytes != usize::from(word(12)) || data_size % frame_bytes != 0 {
        return Err("The WAV samples are not aligned to whole frames".into());
    }
    let total_frames = data_size / frame_bytes;
    Ok(WavLayout {
        fmt_off, fmt_size, data_off, frame_bytes, total_frames, rate,
        channels: word(2), code, bits: word(14),
    })
}

/// Slice one span of a WAV source into a file of its own, leaving the source
/// untouched. The slice starts and ends on whole sample frames of the clip.
fn export_wav(source: &Path, start_ms: u64, end_ms: u64, output: &Path, layout: WavLayout) -> R<Exported> {
    validate_span(start_ms, end_ms, Some(layout.duration_ms()))?;
    let WavLayout { fmt_off, fmt_size, data_off, frame_bytes, rate, .. } = layout;
    let first = frame_at(start_ms, rate);
    let last = frame_at(end_ms, rate);
    if first == last {
        return Err("The loop span holds no audio samples".into());
    }
    let slice_len = (last - first) * frame_bytes;
    let size = u32::try_from(20 + fmt_size.next_multiple_of(2) + slice_len.next_multiple_of(2))
        .map_err(|_| "The loop clip is too large for a WAV file")?;
    let write = || -> std::io::Result<()> {
        let mut input = File::open(source)?;
        let mut out = File::create_new(output)?;
        out.write_all(b"RIFF")?;
        out.write_all(&size.to_le_bytes())?;
        out.write_all(b"WAVE")?;
        for (tag, offset, len) in [
            (b"fmt ", fmt_off, fmt_size),
            (b"data", data_off + first * frame_bytes, slice_len),
        ] {
            out.write_all(tag)?;
            out.write_all(&(len as u32).to_le_bytes())?;
            input.seek(SeekFrom::Start(offset as u64))?;
            if std::io::copy(&mut (&mut input).take(len as u64), &mut out)? != len as u64 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            if len % 2 == 1 {
                out.write_all(&[0])?;
            }
        }
        Ok(())
    };
    write().map_err(|e| format!("{}: {e}", output.display()))?;
    let checked = wav_layout(File::open(output).map_err(|e| e.to_string())?)?;
    if checked.total_frames != last - first {
        return Err("The exported WAV has an incomplete sample range".into());
    }
    Ok(Exported {
        duration_ms: checked.duration_ms(),
        tracks: 1,
    })
}

// ---------------------------------------------------------------------------
// The copy machinery, shared in shape with the ad break export
// ---------------------------------------------------------------------------

/// Scale and round an integer timestamp between two clocks without floating-point loss.
fn scale_round(value: u64, numerator: u64, denominator: u64) -> R<u64> {
    if denominator == 0 {
        return Err("Invalid clock timescale".into());
    }
    u64::try_from(
        (u128::from(value) * u128::from(numerator) + u128::from(denominator) / 2)
            / u128::from(denominator),
    )
    .map_err(|_| "Timestamp scaling overflow".into())
}

/// Decode-order sample timing for one MP4 track mapped onto the movie clock.
struct TrackClock {
    decode_ticks: Vec<u64>,
    /// Sample media presentation intervals `[media_starts[i], media_ends[i])` in track ticks.
    media_starts: Vec<i128>,
    media_ends: Vec<i128>,
    /// Empty-edit delay converted to track timescale ticks.
    orig_delay_track: i128,
}

/// Build the exact decode-order timing of one track using its `elst`
/// `(orig_media_start, orig_delay_movie)`.
///
/// In MP4 edit lists, `orig_media_start` trims leading media ticks (shifting
/// samples earlier on the movie clock), while `orig_delay_movie` inserts an
/// empty edit before playback starts (shifting samples later on the movie clock).
fn track_clock(
    t: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
) -> R<TrackClock> {
    if movie_clock == 0 {
        return Err("Invalid movie timescale".into());
    }
    if t.timescale == 0 || t.sizes.len() != t.sample_durations.len() {
        return Err("Incomplete sample timing".into());
    }
    if !t.is_subtitle() && (t.sizes.is_empty() || t.sample_durations.contains(&0)) {
        return Err("Incomplete sample timing".into());
    }
    if !t.composition_offsets.is_empty() && t.composition_offsets.len() != t.sizes.len() {
        return Err("Incomplete composition times".into());
    }
    let scale = u64::from(t.timescale);
    let orig_delay_track = i128::from(scale_round(orig_delay_movie, scale, movie_clock)?);
    let mut running = 0u64;
    let mut decode_ticks = Vec::with_capacity(t.sizes.len());
    let mut media_starts = Vec::with_capacity(t.sizes.len());
    let mut media_ends = Vec::with_capacity(t.sizes.len());
    for (index, &d) in t.sample_durations.iter().enumerate() {
        decode_ticks.push(running);
        let ctts = i128::from(t.composition_offsets.get(index).copied().unwrap_or(0));
        let m_start = i128::from(running) + ctts;
        let m_end = m_start + i128::from(d);
        media_starts.push(m_start);
        media_ends.push(m_end);
        running = running
            .checked_add(u64::from(d))
            .ok_or("Track duration overflow")?;
    }
    let _ = orig_media_start;
    Ok(TrackClock {
        decode_ticks,
        media_starts,
        media_ends,
        orig_delay_track,
    })
}

/// The visible movie-clock interval `[start, end)` (in track timescale ticks)
/// of sample `index` after applying `(orig_media_start, orig_delay_movie)`.
/// Returns `None` when the sample ends at or before `orig_media_start`.
fn visible_movie_interval(
    clock: &TrackClock,
    orig_media_start: u64,
    index: usize,
) -> Option<(i128, i128)> {
    let m_start = clock.media_starts[index];
    let m_end = clock.media_ends[index];
    let edit_start = i128::from(orig_media_start);
    if m_end <= edit_start {
        return None;
    }
    let vis_m_start = m_start.max(edit_start);
    let vis_p_start = clock.orig_delay_track + (vis_m_start - edit_start);
    let vis_p_end = clock.orig_delay_track + (m_end - edit_start);
    Some((vis_p_start, vis_p_end))
}

/// Select the contiguous decode-order slice `[first, last)` of a video track
/// covering every visible frame whose presentation interval overlaps
/// `[start_ms, end_ms)`, snapping `first` back onto a sync sample.
///
/// Because B-frame presentation times can move backward in decode order, this
/// scans all samples rather than assuming monotonic presentation order.
/// Returns `(first, last, video_vis_start_track)` where `video_vis_start_track`
/// is the exact movie-clock start of the kept video in `track.timescale` ticks.
fn select_video_range(
    track: &mp4::Mp4Track,
    clock: &TrackClock,
    orig_media_start: u64,
    start_ms: u64,
    end_ms: u64,
) -> R<(usize, usize, u64)> {
    let scale = u64::from(track.timescale);
    let start_track = i128::from(scale_round(start_ms, scale, 1000)?);
    let end_track = i128::from(scale_round(end_ms, scale, 1000)?);
    let mut first_needed: Option<usize> = None;
    let mut last_needed: Option<usize> = None;
    for index in 0..track.sizes.len() {
        let Some((p_start, p_end)) = visible_movie_interval(clock, orig_media_start, index) else {
            continue;
        };
        if p_end > start_track && p_start < end_track {
            first_needed.get_or_insert(index);
            last_needed = Some(index);
        }
    }
    let (Some(first_needed), Some(last_needed)) = (first_needed, last_needed) else {
        return Err("The loop span holds no samples on a track".into());
    };
    let is_sync = |index: usize| {
        track.sync_samples.is_empty()
            || track.sync_samples.binary_search(&(index as u32 + 1)).is_ok()
    };
    let first = (0..=first_needed)
        .rev()
        .find(|&i| is_sync(i))
        .or_else(|| (first_needed..=last_needed).find(|&i| is_sync(i)))
        .ok_or_else(|| "The loop span holds no sync video frame".to_owned())?;
    let last = last_needed + 1;

    let first_decode_tick = i128::from(clock.decode_ticks[first]);
    let edit_start = i128::from(orig_media_start);
    let min_vis_media = (first..last)
        .filter(|&i| clock.media_ends[i] > edit_start)
        .map(|i| clock.media_starts[i].max(first_decode_tick).max(edit_start))
        .min()
        .ok_or_else(|| "The loop span holds no samples on a track".to_owned())?;
    let video_vis_start_track = u64::try_from(
        (clock.orig_delay_track + (min_vis_media - edit_start)).max(0),
    )
    .map_err(|_| "Video presentation time overflow".to_owned())?;
    Ok((first, last, video_vis_start_track))
}

/// Select the contiguous decode-order slice `[first, last)` of an audio track
/// covering every visible sample overlapping `[clip_start, end_ms)`.
fn select_audio_range(
    track: &mp4::Mp4Track,
    clock: &TrackClock,
    orig_media_start: u64,
    clip_start_num: u64,
    clip_start_den: u64,
    end_ms: u64,
) -> R<(usize, usize)> {
    let scale = u64::from(track.timescale);
    let clip_start_track = i128::from(scale_round(clip_start_num, scale, clip_start_den)?);
    let clip_end_track = i128::from(scale_round(end_ms, scale, 1000)?);
    let mut first_needed: Option<usize> = None;
    let mut last_needed: Option<usize> = None;
    for index in 0..track.sizes.len() {
        let Some((p_start, p_end)) = visible_movie_interval(clock, orig_media_start, index) else {
            continue;
        };
        if p_end > clip_start_track && p_start < clip_end_track {
            first_needed.get_or_insert(index);
            last_needed = Some(index);
        }
    }
    let (Some(first_needed), Some(last_needed)) = (first_needed, last_needed) else {
        return Err("The loop span holds no samples on a track".into());
    };
    Ok((first_needed, last_needed + 1))
}

/// Select and trim every visible subtitle sample whose interval overlaps
/// `[clip_start, end_ms)`, including cues that began before the clip start
/// and continue into it.
fn build_subtitle_track_edit(
    track: &mp4::Mp4Track,
    clock: &TrackClock,
    orig_media_start: u64,
    movie_clock: u64,
    clip_start_num: u64,
    clip_start_den: u64,
    end_ms: u64,
) -> R<TrackEdit> {
    if track.sizes.is_empty() {
        return Ok(TrackEdit {
            samples: Vec::new(),
            media_start: 0,
            delay_movie: 0,
        });
    }
    let scale = u64::from(track.timescale);
    let clip_start_track = i128::from(scale_round(clip_start_num, scale, clip_start_den)?);
    let clip_end_track = i128::from(scale_round(end_ms, scale, 1000)?);
    let mut samples = Vec::new();
    let mut first_out_start: Option<u64> = None;
    let mut first_index: Option<usize> = None;
    for index in 0..track.sizes.len() {
        if track.sample_durations[index] == 0 {
            continue;
        }
        let Some((p_start, p_end)) = visible_movie_interval(clock, orig_media_start, index) else {
            continue;
        };
        let ov_start = p_start.max(clip_start_track);
        let ov_end = p_end.min(clip_end_track);
        if ov_end <= ov_start {
            continue;
        }
        let out_start = u64::try_from(ov_start - clip_start_track)
            .map_err(|_| "Subtitle start overflow".to_owned())?;
        let new_dur = u32::try_from(ov_end - ov_start)
            .map_err(|_| "Subtitle duration overflow".to_owned())?;
        first_out_start.get_or_insert(out_start);
        first_index.get_or_insert(index);
        samples.push(SampleEntry::Copy {
            index,
            duration: Some(new_dur),
        });
    }
    if samples.is_empty() {
        return Ok(TrackEdit {
            samples,
            media_start: 0,
            delay_movie: 0,
        });
    }
    let c0 = first_index
        .and_then(|idx| track.composition_offsets.get(idx).copied())
        .unwrap_or(0);
    let mut delay_track = i128::from(first_out_start.unwrap_or(0));
    let media_start = if c0 >= 0 {
        c0 as u64
    } else {
        delay_track += -i128::from(c0);
        0
    };
    let delay_movie = scale_round(
        u64::try_from(delay_track).map_err(|_| "Subtitle delay overflow".to_owned())?,
        movie_clock,
        scale,
    )?;
    Ok(TrackEdit {
        samples,
        media_start,
        delay_movie,
    })
}


/// Recompute the edit list of one track so the kept samples align with
/// `clip_start_num / clip_start_den` on the movie clock while preserving
/// source edit trims and empty-edit delays.
fn recompute_track_elst_for_clip(
    t: &mp4::Mp4Track,
    clock: &TrackClock,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
    first_kept: usize,
    last_kept: usize,
    clip_start_num: u64,
    clip_start_den: u64,
) -> R<(u64, u64)> {
    if clip_start_num == 0 && first_kept == 0 {
        return Ok((orig_media_start, orig_delay_movie));
    }
    let scale = u64::from(t.timescale);
    let first_decode_tick = i128::from(clock.decode_ticks[first_kept]);
    let min_kept_media = (first_kept..last_kept)
        .map(|i| clock.media_starts[i])
        .min()
        .unwrap_or(first_decode_tick)
        .max(first_decode_tick);
    let m_avail = i128::from(orig_media_start).max(min_kept_media);
    let src_movie_avail = clock.orig_delay_track + (m_avail - i128::from(orig_media_start));
    let clip_start_track = i128::from(scale_round(clip_start_num, scale, clip_start_den)?);

    let mut out_delay_track = src_movie_avail - clip_start_track;
    let mut m_start = m_avail;
    if out_delay_track < 0 {
        m_start += -out_delay_track;
        out_delay_track = 0;
    }
    let mut out_media_start = m_start - first_decode_tick;
    if out_media_start < 0 {
        out_delay_track += -out_media_start;
        out_media_start = 0;
    }
    let media_start =
        u64::try_from(out_media_start).map_err(|_| "Media start overflow".to_owned())?;
    let delay_movie = if out_delay_track == 0 {
        0
    } else if clip_start_num == 0 && out_delay_track == clock.orig_delay_track {
        orig_delay_movie
    } else {
        scale_round(
            u64::try_from(out_delay_track).map_err(|_| "Track delay overflow".to_owned())?,
            movie_clock,
            scale,
        )?
    };
    Ok((media_start, delay_movie))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

