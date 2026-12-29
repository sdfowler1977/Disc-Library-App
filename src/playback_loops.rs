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
        if no_extension
            || format == Some(brand)
            || brand == AudioFormat::M4a
                && format == Some(AudioFormat::Alac)
                && mp4::read_tracks(source)?.iter().all(|t| t.codec == "alac")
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
            !audio_only
                && mp4::read_tracks(source)?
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
    let tracks = mp4::read_tracks(source)?;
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
    let clip_start_ms = match tracks.iter().position(|t| t.is_video()) {
        Some(index) => clocks[index]
            .1
            .get(video_index_at(
                &tracks[index].sync_samples,
                &clocks[index].1,
                start_ms,
            ))
            .copied()
            .unwrap_or(start_ms),
        None => start_ms,
    };
    let mut track_edits: Vec<TrackEdit> = Vec::with_capacity(tracks.len());
    let mut counts: Vec<usize> = Vec::with_capacity(tracks.len());
    for (index, t) in tracks.iter().enumerate() {
        let (orig_media_start, orig_delay_movie) = edits[index];
        let (decode_ticks, times) = &clocks[index];
        // The video holds the samples whose presentation time reaches into
        // `[start_ms, end_ms)`, snapped back onto a sync sample; the other
        // tracks hold the matching span of the clip's real start.
        let first = if t.is_video() {
            video_index_at(&t.sync_samples, times, start_ms)
        } else {
            times.partition_point(|&v| v < clip_start_ms)
        };
        let last = first + times[first..].partition_point(|&v| v < end_ms);
        if t.is_subtitle() && last <= first {
            track_edits.push(TrackEdit {
                samples: Vec::new(),
                media_start: orig_media_start,
                delay_movie: orig_delay_movie,
            });
            continue;
        }
        if first >= t.sizes.len() || last <= first {
            return Err("The loop span holds no samples on a track".into());
        }
        let samples = (first..last)
            .map(|i| SampleEntry::Copy {
                index: i,
                duration: None,
            })
            .collect();
        // The head of the track before the first kept sample was removed,
        // so the recomputed edit list lands the first kept sample at zero.
        let head_ms = times[first];
        let cuts_before_first = if head_ms == 0 {
            Vec::new()
        } else {
            vec![Cut {
                start_ms: 0,
                end_ms: head_ms,
            }]
        };
        let (media_start, delay_movie) = recompute_track_elst(
            t,
            orig_media_start,
            orig_delay_movie,
            movie_clock,
            first,
            decode_ticks[first],
            &cuts_before_first,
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

/// One removed span of a track, in milliseconds of the movie clock.
#[derive(Clone, Copy, Debug)]
struct Cut {
    start_ms: u64,
    end_ms: u64,
}

/// A duration in the movie clock, in milliseconds.
fn ms(ticks: u64, timescale: u64) -> u64 {
    if timescale == 0 {
        return 0;
    }
    (ticks * 1000).div_ceil(timescale)
}

/// Round one side of a ratio to a whole number.
fn scale_round(value: f64, numerator: u64, denominator: u64) -> u64 {
    if denominator == 0 {
        return value.round() as u64;
    }
    let result = value * numerator as f64 / denominator as f64;
    if result.is_finite() {
        result.max(0.0) as u64
    } else {
        0
    }
}

/// The presentation time of every sample of one track, in milliseconds of
/// the movie clock.
fn track_clock(
    t: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
) -> R<(Vec<u64>, Vec<u64>)> {
    let media = if t.timescale == 0 {
        0
    } else {
        orig_media_start
            .saturating_mul(movie_clock)
            .checked_div(t.timescale as u64)
            .ok_or_else(|| "The media start overflows the movie clock".to_owned())?
    };
    let c0 = media + ms(t.edit_delay_ticks, t.movie_timescale as u64);
    let delay_ms = ms(orig_delay_movie, movie_clock);
    let mut running = 0u64;
    let mut times = Vec::with_capacity(t.sizes.len());
    let mut decode_ticks = Vec::with_capacity(t.sizes.len());
    for (index, &d) in t.sample_durations.iter().enumerate() {
        decode_ticks.push(t.media_start + running);
        let presentation = t
            .composition_offsets
            .get(index)
            .copied()
            .unwrap_or(0)
            .max(0) as u64;
        let at = c0
            .saturating_add(ms(t.media_start + running + presentation, t.timescale as u64))
            .saturating_sub(delay_ms);
        times.push(at);
        running += u64::from(d);
    }
    Ok((decode_ticks, times))
}

/// The index of the first picture of the clip: the last sync sample at or
/// before the boundary, because a copy cannot begin in the middle of a
/// picture without decoding what came before it. The sync table holds
/// 1-based sample numbers. A track without one has every sample as a sync
/// sample, so the clip begins at the last sample of the boundary.
fn video_index_at(sync_samples: &[u32], times: &[u64], target_ms: u64) -> usize {
    if sync_samples.is_empty() {
        return times.partition_point(|&v| v <= target_ms).saturating_sub(1);
    }
    let is_sync = |index: usize| sync_samples.binary_search(&(index as u32 + 1)).is_ok();
    let mut first = usize::MAX;
    for (index, &v) in times.iter().enumerate() {
        if !is_sync(index) {
            continue;
        }
        if v <= target_ms {
            first = index;
        } else {
            break;
        }
    }
    if first != usize::MAX {
        return first;
    }
    // No sync sample reaches the boundary: the first one after it.
    for (index, &v) in times.iter().enumerate() {
        if v >= target_ms && is_sync(index) {
            return index;
        }
    }
    times.len()
}

/// Recompute the edit list of one track so the samples the selection keeps
/// start at zero and run in their original order.
///
/// The ad break export carries its own copy of this; the library cannot
/// reach the binary module, so the loops export keeps the same computation.
fn recompute_track_elst(
    t: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
    first_kept: usize,
    first_decode_tick: u64,
    cuts_before_first: &[Cut],
) -> R<(u64, u64)> {
    if cuts_before_first.is_empty() && first_kept == 0 {
        return Ok((orig_media_start, orig_delay_movie));
    }
    let track_ms = if t.timescale == 0 {
        0
    } else {
        orig_media_start
            .saturating_mul(movie_clock)
            .checked_div(t.timescale as u64)
            .ok_or_else(|| "The media start overflows the movie clock".to_owned())?
    };
    let c0 = track_ms + ms(t.edit_delay_ticks, t.movie_timescale as u64);
    let orig_pts_track = t.media_start + first_decode_tick;
    let cut_end_track = |cut: &Cut| -> Option<u64> {
        let cut_end_ms = ms(cut.end_ms, movie_clock);
        if cut_end_ms > c0 {
            Some((cut_end_ms - c0) * t.timescale as u64 / movie_clock)
        } else {
            None
        }
    };
    let mut removed_ms: u64 = 0;
    for cut in cuts_before_first {
        removed_ms = removed_ms
            .checked_add(cut.end_ms.saturating_sub(cut.start_ms))
            .filter(|sum| *sum <= u64::MAX)
            .ok_or_else(|| "The removed duration overflows the movie clock".to_owned())?;
    }
    let removed_track = if movie_clock == 0 {
        0
    } else {
        removed_ms * t.timescale as u64 / movie_clock
    };
    // The head was trimmed. The trim is measured against the original
    // presentation time of the first kept sample.
    if let Some(last_cut) = cuts_before_first.last() {
        let cut_end_ms = ms(last_cut.end_ms, movie_clock);
        if cut_end_ms > c0 && orig_pts_track < cut_end_track(last_cut).unwrap_or(0) {
            let orig_pts_track = orig_pts_track.max(removed_track);
            let target_pts_track = orig_pts_track - removed_track;
            let new_delay_movie = scale_round(
                target_pts_track as f64,
                movie_clock,
                t.timescale as u64,
            );
            let media_start = t.media_start
                + target_pts_track
                - new_delay_movie * t.timescale as u64 / movie_clock.max(1);
            return Ok((media_start, new_delay_movie));
        }
    }
    let mut media_start = match cuts_before_first.first() {
        Some(cut) if cut.start_ms == 0 => c0,
        _ => t.media_start,
    };
    if let Some(cut) = cuts_before_first.first() {
        if cut.start_ms > 0 {
            let cut_start_ms = ms(cut.start_ms, movie_clock);
            if cut_start_ms > c0 {
                let trim_track = (cut_start_ms - c0) * t.timescale as u64 / movie_clock;
                media_start = t.media_start + trim_track;
            }
        }
    }
    // Re-time the track from its first sample. The empty-edit delay keeps
    // the original start offset; the media start moves by the samples the
    // trim removed.
    let first_presentation = if first_decode_tick >= media_start {
        first_decode_tick - media_start
    } else {
        0
    };
    let shift = if first_presentation >= removed_track {
        first_presentation - removed_track
    } else {
        0
    };
    media_start = first_decode_tick.saturating_sub(shift);
    let presentation_ms = if t.timescale == 0 {
        0
    } else {
        (first_presentation as f64 * movie_clock as f64 / t.timescale as f64).round() as u64
    };
    let delay_movie = presentation_ms.saturating_sub(removed_ms);
    Ok((media_start, delay_movie))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// A clean directory for one test, removed when the test ends.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-loops-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).expect("the scratch directory is made");
        dir
    }

    /// A one second PCM WAV file, 48 kHz stereo 16 bit.
    fn write_wav(path: &Path, milliseconds: u64) {
        let rate = 48_000u32;
        let channels = 2u16;
        let bits = 16u16;
        let frames = rate as u64 * milliseconds / 1000;
        let data_size = (frames * u64::from(channels) * u64::from(bits) / 8) as u32;
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_size as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
        out.extend_from_slice(&((u32::from(channels) * u32::from(bits) / 8) as u16).to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_size.to_le_bytes());
        // A ramp, so a slice can be told apart from the source.
        for i in 0..data_size {
            out.push((i % 251) as u8);
        }
        fs::write(path, &out).expect("the WAV file is written");
    }

    #[test]
    fn publication_protects_aliases_and_racing_writers_and_cleans_up_failed_clips() {
        let dir = scratch("publication");
        let store = dir.join("loops.json");
        let source = dir.join("tone.wav");
        write_wav(&source, 500);
        let original = fs::read(&source).unwrap();
        operation_at(
            &json!({"source":source,"name":"slice","start_ms":100,"end_ms":400}),
            &store,
        )
        .unwrap();
        let alias = dir.join("alias.wav");
        fs::hard_link(&source, &alias).unwrap();
        let request = |out: &Path| {
            json!({"action":"export","source":source,"name":"slice",
                                         "output":out,"overwrite":true})
        };
        for out in [&source, &alias, &store] {
            assert!(operation_at(&request(out), &store).is_err());
        }
        assert_eq!(fs::read(&source).unwrap(), original);
        assert_eq!(load_store_at(&store).unwrap().loops.len(), 1);

        let target = dir.join("clip.wav");
        let stage = ClipStage::new(&target).unwrap();
        fs::write(&stage.path, b"pending").unwrap();
        fs::write(&target, b"racing output").unwrap();
        assert!(stage.publish(&source, &store, &target, false).is_err());
        let folder = stage.path.parent().unwrap().to_owned();
        drop(stage);
        assert!(!folder.exists());
        assert_eq!(fs::read(&target).unwrap(), b"racing output");
        operation_at(&request(&target), &store).unwrap();
        assert_eq!(
            &fs::read(&target).unwrap()[44..],
            &original[44 + 19_200..44 + 76_800]
        );
        assert_eq!(fs::read(&source).unwrap(), original);
    }

    #[test]
    fn renamed_audio_is_decoded_and_sliced_at_sample_boundaries() {
        use crate::audio_codecs::{flac, PcmTrack};
        let dir = scratch("flac");
        let store = dir.join("loops.json");
        let source = dir.join("recording.data");
        let pcm = PcmTrack::new(
            44_100,
            1,
            (0..44_100).map(|i| ((i % 256) as f32 - 128.0) / 128.0).collect(),
        );
        fs::write(&source, flac::encode_flac(&pcm).unwrap()).unwrap();
        operation_at(
            &json!({"source":source,"name":"slice","start_ms":121,"end_ms":621}),
            &store,
        )
        .unwrap();
        let output = dir.join("selection.flac");
        operation_at(
            &json!({"action":"export","source":source,"name":"slice","output":output}),
            &store,
        )
        .unwrap();
        let decoded = flac::decode_flac(&fs::read(&output).unwrap()).unwrap();
        let recorded = flac::decode_flac(&fs::read(&source).unwrap()).unwrap();
        assert_eq!(decoded.frames(), 22_050);
        assert!(decoded
            .samples
            .iter()
            .zip(&recorded.samples[5336..27386])
            .all(|(a, b)| (a - b).abs() <= 1.0 / 8_388_608.0));
    }

    #[test]
    fn the_loop_clock_wraps_at_the_loop_end() {
        let mut clock = LoopClock::new(1000, 2000, 0);
        assert_eq!(clock.advance(2000), LoopAdvance::Continue { at_ms: 1000 });
        // The overshoot past the loop end carries into the next pass.
        assert_eq!(clock.advance(2050), LoopAdvance::Continue { at_ms: 1050 });
        assert_eq!(clock.completed(), 2);
        assert_eq!(clock.spec(), (1000, 2000, 0));
    }

    #[test]
    fn the_loop_clock_stops_when_the_budget_is_spent() {
        let mut clock = LoopClock::new(0, 100, 2);
        assert_eq!(clock.advance(100), LoopAdvance::Continue { at_ms: 0 });
        assert_eq!(clock.advance(110), LoopAdvance::Continue { at_ms: 10 });
        assert_eq!(clock.advance(100), LoopAdvance::Finished { at_ms: 100 });
        assert_eq!(clock.completed(), 3);
        clock.reset();
        assert_eq!(clock.completed(), 0);
    }

    #[test]
    fn largest_repeat_count_still_has_a_final_pass() {
        let mut clock = LoopClock::new(10, 20, u64::MAX);
        clock.completed = u128::from(u64::MAX - 1);
        assert_eq!(clock.advance(20), LoopAdvance::Continue { at_ms: 10 });
        assert_eq!(clock.advance(20), LoopAdvance::Finished { at_ms: 20 });
        clock.reset();
        assert!(!clock.finished());
    }

    #[test]
    fn a_huge_overshoot_restarts_the_span() {
        let mut clock = LoopClock::new(100, 200, 0);
        assert_eq!(clock.advance(5000), LoopAdvance::Continue { at_ms: 100 });
    }

    #[test]
    fn snapping_follows_the_grid() {
        assert_eq!(snap(1234, 250), 1250);
        assert_eq!(snap(1249, 250), 1250);
        assert_eq!(snap(124, 250), 0);
        assert_eq!(snap(1234, 0), 1234);
        assert_eq!(snap(u64::MAX, u64::MAX), u64::MAX);
        assert_eq!(snap(u64::MAX - 1, 10), u64::MAX - 5);
    }

    #[test]
    fn a_clip_resumes_on_the_last_sync_sample_before_its_boundary() {
        // 30 ms frames, key frames at samples 1, 13 and 25 (1-based).
        let times: Vec<u64> = (0..60).map(|i| i * 30).collect();
        let sync = [1u32, 13, 25];
        // The last key frame at or before 500 ms is sample 13, at 360 ms.
        assert_eq!(video_index_at(&sync, &times, 500), 12);
        // The boundary sits exactly on a key frame.
        assert_eq!(video_index_at(&sync, &times, 360), 12);
        // Past the last key frame the clip still resumes on one.
        assert_eq!(video_index_at(&sync, &times, 900), 24);
        // Without a sync table every sample is a sync sample.
        assert_eq!(video_index_at(&[], &times, 500), 16);
        assert_eq!(video_index_at(&[], &times, 0), 0);
        // A track whose first samples are not key frames resumes on the
        // first one that reaches the boundary.
        assert_eq!(video_index_at(&[2u32, 13], &times, 10), 1);
    }

    #[test]
    fn the_store_round_trips_through_disk() {
        let dir = scratch("round-trip");
        let path = dir.join("loops.json");
        let mut store = LoopStore::default();
        store.set(Loop {
            source: "/m.mp4".into(),
            name: "loop-1".into(),
            start_ms: 10,
            end_ms: 20,
            repeats: 3,
        });
        store.set(Loop {
            source: "/m.mp4".into(),
            name: "loop-2".into(),
            start_ms: 30,
            end_ms: 40,
            repeats: 0,
        });
        store.activate("/m.mp4", "loop-2").expect("the loop exists");
        save_store_at(&store, &path).expect("the store is written");
        let loaded = load_store_at(&path).expect("the store is read back");
        assert_eq!(loaded.loops.len(), 2);
        assert_eq!(loaded.find("/m.mp4", "loop-1").expect("saved").repeats, 3);
        assert_eq!(loaded.find_active("/m.mp4").expect("active").name, "loop-2");
        // Saving over an existing name replaces the loop in place.
        store.set(Loop {
            source: "/m.mp4".into(),
            name: "loop-1".into(),
            start_ms: 12,
            end_ms: 22,
            repeats: 0,
        });
        save_store_at(&store, &path).expect("the store is rewritten");
        let loaded = load_store_at(&path).expect("the store is read back");
        assert_eq!(loaded.find("/m.mp4", "loop-1").expect("saved").start_ms, 12);
        assert_eq!(loaded.loops.len(), 2);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_store_removes_and_clears() {
        let mut store = LoopStore::default();
        store.set(Loop {
            source: "/a.mp4".into(),
            name: "loop-1".into(),
            start_ms: 0,
            end_ms: 10,
            repeats: 0,
        });
        store.set(Loop {
            source: "/a.mp4".into(),
            name: "loop-2".into(),
            start_ms: 10,
            end_ms: 20,
            repeats: 0,
        });
        store.set(Loop {
            source: "/b.mp4".into(),
            name: "loop-1".into(),
            start_ms: 0,
            end_ms: 5,
            repeats: 0,
        });
        assert!(store.remove("/a.mp4", "loop-1"));
        assert!(!store.remove("/a.mp4", "loop-1"));
        assert_eq!(store.clear_source("/a.mp4"), 1);
        assert_eq!(store.loops.len(), 1);
        assert_eq!(store.auto_name("/a.mp4"), "loop-1");
        assert_eq!(store.auto_name("/b.mp4"), "loop-2");
    }

    #[test]
    fn the_store_activates_only_saved_loops() {
        let mut store = LoopStore::default();
        store.set(Loop {
            source: "/a.mp4".into(),
            name: "loop-1".into(),
            start_ms: 0,
            end_ms: 10,
            repeats: 0,
        });
        assert!(store.activate("/a.mp4", "missing").is_err());
        store.activate("/a.mp4", "loop-1").expect("the loop exists");
        assert_eq!(store.find_active("/a.mp4").expect("active").name, "loop-1");
    }

    #[test]
    fn unknown_fields_are_refused() {
        let mut x = serde_json::Map::new();
        x.insert("repeats".into(), json!(2));
        assert!(validate_defaults(&x).is_ok());
        x.insert("colour".into(), json!("red"));
        assert!(validate_defaults(&x).is_err());
        let mut y = serde_json::Map::new();
        y.insert("repeats".into(), json!(u64::MAX));
        assert!(validate_defaults(&y).is_ok());
        y.insert("repeats".into(), json!(-1));
        assert!(validate_defaults(&y).is_err());
        let mut z = serde_json::Map::new();
        z.insert("start_ms".into(), json!("soon"));
        assert!(validate_defaults(&z).is_err());
    }

    /// The operation refuses a span the media cannot hold and an unknown
    /// action, and saves and lists a real loop.
    #[test]
    fn the_operation_saves_lists_and_refuses() {
        let dir = scratch("operation");
        let store_file = dir.join("loops.json");
        let media = dir.join("m.mp4");
        fs::write(&media, b"not really an mp4").expect("the media file is written");
        let listed = operation_at(&json!({"action": "list"}), &store_file)
            .expect("an empty store lists");
        assert_eq!(listed["count"], 0);

        let err = operation_at(
            &json!({"action": "set", "source": dir.join("missing.mp4").to_string_lossy(),
                    "start_ms": 0, "end_ms": 10}),
            &store_file,
        )
        .expect_err("a missing source is refused");
        assert!(err.contains("does not exist"), "{err}");

        let err = operation_at(
            &json!({"action": "set", "source": media.to_string_lossy(),
                    "start_ms": 10, "end_ms": 10}),
            &store_file,
        )
        .expect_err("a flat span is refused");
        assert!(err.contains("before"), "{err}");

        let err = operation_at(&json!({"action": "shuffle"}), &store_file)
            .expect_err("an unknown action is refused");
        assert!(err.contains("unknown action"), "{err}");

        let err = operation_at(
            &json!({"action": "list", "colour": "red"}),
            &store_file,
        )
        .expect_err("an unknown field is refused");
        assert!(err.contains("unknown field"), "{err}");

        let saved = operation_at(
            &json!({"action": "set", "source": media.to_string_lossy(),
                    "name": "night", "start_ms": 0, "end_ms": 10, "repeats": 4}),
            &store_file,
        )
        .expect("the loop is saved");
        assert_eq!(saved["name"], "night");
        assert_eq!(saved["repeats"], 4);

        let listed = operation_at(&json!({"action": "list"}), &store_file)
            .expect("the store lists");
        assert_eq!(listed["count"], 1);
        assert_eq!(listed["loops"][0]["name"], "night");

        let source = media.canonicalize().expect("the source exists");
        let activated = operation_at(
            &json!({"action": "activate", "source": source.to_string_lossy(),
                    "name": "night"}),
            &store_file,
        )
        .expect("the loop activates");
        assert_eq!(activated["active"], true);

        let deleted = operation_at(
            &json!({"action": "delete", "source": source.to_string_lossy(),
                    "name": "night"}),
            &store_file,
        )
        .expect("the loop deletes");
        assert_eq!(deleted["deleted"], true);
        let err = operation_at(
            &json!({"action": "delete", "source": source.to_string_lossy(),
                    "name": "night"}),
            &store_file,
        )
        .expect_err("a second delete is refused");
        assert!(err.contains("No saved loop"), "{err}");

        let cleared = operation_at(
            &json!({"action": "clear", "source": source.to_string_lossy()}),
            &store_file,
        )
        .expect("the clear runs");
        assert_eq!(cleared["cleared"], 0);
        fs::remove_dir_all(&dir).ok();
    }

    /// A WAV span exports as a clip of its own and the source is untouched.
    #[test]
    fn a_wav_span_exports_as_its_own_clip() {
        let dir = scratch("wav-export");
        let store_file = dir.join("loops.json");
        let wav = dir.join("tone.wav");
        write_wav(&wav, 1000);
        let source = wav.canonicalize().expect("the source exists");
        let saved = operation_at(
            &json!({"action": "set", "source": source.to_string_lossy(),
                    "name": "middle", "start_ms": 250, "end_ms": 750}),
            &store_file,
        )
        .expect("the loop is saved");
        assert_eq!(saved["name"], "middle");

        let out = dir.join("clip.wav");
        let receipt = operation_at(
            &json!({"action": "export", "source": source.to_string_lossy(),
                    "name": "middle", "output": out.to_string_lossy()}),
            &store_file,
        )
        .expect("the span exports");
        assert_eq!(receipt["duration_ms"], 500);
        assert_eq!(receipt["tracks"], 1);
        let bytes = fs::read(&out).expect("the clip exists");
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        // The clip holds exactly the 500 ms slice.
        assert_eq!(
            u32::from_le_bytes(bytes[40..44].try_into().expect("four bytes")) as usize,
            bytes.len() - 44
        );
        // The source still holds its whole second.
        let whole = fs::read(&wav).expect("the source is read");
        assert_eq!(
            u32::from_le_bytes(whole[40..44].try_into().expect("four bytes")) as u64,
            48_000 * 2 * 2
        );

        // An unsupported source is refused with a scoped error.
        let txt = dir.join("journal.txt");
        fs::write(&txt, b"notes").expect("the file is written");
        let txt_source = txt.canonicalize().expect("the file exists");
        operation_at(
            &json!({"action": "set", "source": txt_source.to_string_lossy(),
                    "name": "span", "start_ms": 0, "end_ms": 3}),
            &store_file,
        )
        .expect("the loop is saved");
        let err = operation_at(
            &json!({"action": "export", "source": txt_source.to_string_lossy(),
                    "name": "span", "output": dir.join("invalid.wav")}),
            &store_file,
        )
        .expect_err("an unsupported source is refused");
        assert!(err.contains("Unrecognized loop source"), "{err}");
        fs::remove_dir_all(&dir).ok();
    }
}
