//! Persistent history of recently played radio songs.
//!
//! Every song the radio subsystem plays is recorded here with its station,
//! title, artist and start/end times, using the existing ICY stream metadata
//! and recordings. The user browses, searches, filters and exports the
//! history, and can late-save a song that already finished playing once a
//! retained recording or buffer file for it is available. Retention length
//! and audio retention are user settings; no fixed entry cap is imposed.
//!
//! Numeric ranges (docs/radio-song-history.md): unsigned epoch seconds,
//! durations, counts and IDs start at u64::MIN (0). Computed times and
//! retention cutoffs saturate at 0 and u64::MAX (18446744073709551615).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::radio_podcast::recorder_manager::{
    read_json_or_default, slug_id, state_dir, write_json_atomic,
};
use crate::radio_podcast::{format_rfc3339_utc, parse_rfc3339_utc, RadioHistoryEntry, R};

const HISTORY_FILE: &str = "radio_song_history.json";
const LEGACY_HISTORY_FILE: &str = "radio_history.json";
const AUDIO_DIR: &str = "song-audio";
const STATIONS_FILE: &str = "radio_stations.json";

/// Every action the `radio_song_history` operation accepts.
pub const RADIO_SONG_HISTORY_ACTIONS: [&str; 10] = [
    "status",
    "record",
    "list",
    "search",
    "filter",
    "export",
    "save_audio",
    "prune",
    "remove",
    "clear",
];

/// One remembered song. `audio_path` is a bare file name inside the history
/// audio directory when the history owns the audio (late-saved or kept at
/// record time), or the recording's own path when the entry only references
/// a retained recording.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioSongEntry {
    pub id: u64,
    pub station_id: String,
    pub station_name: String,
    pub stream_url: String,
    pub artist: String,
    pub title: String,
    pub album: String,
    pub genre: String,
    pub started_epoch_secs: u64,
    pub ended_epoch_secs: u64,
    pub duration_secs: u64,
    #[serde(default)]
    pub audio_path: Option<String>,
    pub audio_bytes: u64,
    #[serde(default)]
    pub audio_format: String,
    pub audio_saved: bool,
    pub source: String,
    pub wishlist_matched: bool,
    pub recorded_utc: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RadioSongHistoryStore {
    #[serde(default)]
    pub next_id: u64,
    #[serde(default)]
    pub entries: Vec<RadioSongEntry>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct LegacyRadioHistoryStore {
    #[serde(default)]
    entries: Vec<RadioHistoryEntry>,
}

/// A song the radio subsystem already recorded or captured; the recording
/// hooks hand these to [`append_entries`] so played songs land in the
/// history without re-reading the stream.
#[derive(Clone, Debug)]
pub struct NewSongEntry {
    pub station_id: String,
    pub station_name: String,
    pub stream_url: String,
    pub artist: String,
    pub title: String,
    pub album: String,
    pub genre: String,
    pub started_epoch_secs: u64,
    pub ended_epoch_secs: u64,
    pub audio_path: Option<String>,
    pub audio_format: String,
    pub source: String,
    pub wishlist_matched: bool,
}

struct SongFilter {
    station_id: Option<String>,
    station_name: Option<String>,
    genre: Option<String>,
    query: Option<String>,
    from_epoch_secs: Option<u64>,
    to_epoch_secs: Option<u64>,
    wishlist_matched: Option<bool>,
    has_audio: Option<bool>,
    audio_saved: Option<bool>,
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

fn store_path(dir: &Path) -> PathBuf {
    dir.join(HISTORY_FILE)
}

fn audio_dir(dir: &Path) -> PathBuf {
    dir.join(AUDIO_DIR)
}

fn load_store(dir: &Path) -> R<RadioSongHistoryStore> {
    if store_path(dir).exists() {
        let mut store: RadioSongHistoryStore = read_json_or_default(dir, HISTORY_FILE)?;
        for entry in &mut store.entries {
            if owns_audio(entry) {
                entry.audio_saved = true;
            }
        }
        return Ok(store);
    }
    if dir.join(LEGACY_HISTORY_FILE).exists() {
        let legacy: LegacyRadioHistoryStore = read_json_or_default(dir, LEGACY_HISTORY_FILE)?;
        let mut store = RadioSongHistoryStore::default();
        for item in legacy.entries {
            let epoch = parse_rfc3339_utc(&item.recorded_utc)
                .ok()
                .filter(|ts| *ts >= 0)
                .map(|ts| ts as u64)
                .unwrap_or(0);
            let id = store.next_id;
            store.next_id += 1;
            let audio_path = (!item.path.trim().is_empty()).then_some(item.path);
            let audio_saved = is_owned_audio_path(audio_path.as_deref());
            store.entries.push(RadioSongEntry {
                id,
                station_id: String::new(),
                station_name: item.station_name,
                stream_url: item.stream_url,
                artist: item.artist.unwrap_or_default(),
                title: item.title,
                album: String::new(),
                genre: String::new(),
                started_epoch_secs: epoch,
                ended_epoch_secs: epoch,
                duration_secs: 0,
                audio_path,
                audio_bytes: item.bytes,
                audio_format: item.format,
                audio_saved,
                source: "radio_recorder".to_owned(),
                wishlist_matched: item.wishlist_matched,
                recorded_utc: item.recorded_utc,
            });
        }
        return Ok(store);
    }
    Ok(RadioSongHistoryStore::default())
}

fn save_store(dir: &Path, store: &RadioSongHistoryStore) -> R<()> {
    write_json_atomic(dir, HISTORY_FILE, store)
}

/// Number of entries in the unified radio song history store.
pub(crate) fn entry_count(dir: &Path) -> R<usize> {
    Ok(load_store(dir)?.entries.len())
}

/// Legacy `radio_recorder history` view backed by the single unified song
/// history store so every recording route and clear/remove/prune action
/// shares the same entries.
pub(crate) fn legacy_history_view(
    dir: &Path,
    limit: Option<usize>,
) -> R<(usize, Vec<RadioHistoryEntry>)> {
    let store = load_store(dir)?;
    let total = store.entries.len();
    let sorted = sorted_entries(&store.entries);
    let selected = match limit.filter(|n| *n > 0) {
        Some(n) => &sorted[..sorted.len().min(n)],
        None => &sorted[..],
    };
    let entries = selected
        .iter()
        .map(|entry| {
            let path = match &entry.audio_path {
                Some(p) => resolve_audio_file(dir, p).display().to_string(),
                None => String::new(),
            };
            let format = if !entry.audio_format.is_empty() {
                entry.audio_format.clone()
            } else {
                entry
                    .audio_path
                    .as_deref()
                    .map(|p| audio_extension(Path::new(p)))
                    .unwrap_or_default()
            };
            RadioHistoryEntry {
                recorded_utc: entry.recorded_utc.clone(),
                station_name: entry.station_name.clone(),
                stream_url: entry.stream_url.clone(),
                title: entry.title.clone(),
                artist: (!entry.artist.is_empty()).then(|| entry.artist.clone()),
                path,
                format,
                bytes: entry.audio_bytes,
                wishlist_matched: entry.wishlist_matched,
            }
        })
        .collect();
    Ok((total, entries))
}

fn text_field(fields: &Map<String, Value>, key: &str) -> Option<String> {
    fields
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn u64_field(fields: &Map<String, Value>, key: &str) -> Option<u64> {
    match fields.get(key) {
        Some(Value::Number(n)) => n.as_u64(),
        Some(Value::String(s)) => s.trim().parse::<u64>().ok(),
        _ => None,
    }
}

fn bool_field(fields: &Map<String, Value>, key: &str) -> Option<bool> {
    fields.get(key).and_then(Value::as_bool)
}

fn entry_json(entry: &RadioSongEntry) -> Value {
    serde_json::to_value(entry).unwrap_or_else(|_| json!({"id": entry.id}))
}

fn sorted_entries(entries: &[RadioSongEntry]) -> Vec<&RadioSongEntry> {
    let mut sorted: Vec<&RadioSongEntry> = entries.iter().collect();
    sorted.sort_by(|a, b| {
        b.started_epoch_secs
            .cmp(&a.started_epoch_secs)
            .then(b.id.cmp(&a.id))
    });
    sorted
}

fn page_params(fields: &Map<String, Value>) -> (usize, Option<usize>) {
    let offset = u64_field(fields, "offset").unwrap_or(0) as usize;
    let limit = u64_field(fields, "limit")
        .filter(|l| *l > 0)
        .and_then(|l| usize::try_from(l).ok());
    (offset, limit)
}

fn page_json(action: &str, entries: &[RadioSongEntry], fields: &Map<String, Value>) -> Value {
    let (offset, limit) = page_params(fields);
    let sorted = sorted_entries(entries);
    let total = sorted.len();
    let skipped = sorted.iter().skip(offset);
    let page: Vec<Value> = match limit {
        Some(count) => skipped.take(count).map(|entry| entry_json(entry)).collect(),
        None => skipped.map(|entry| entry_json(entry)).collect(),
    };
    let returned = page.len();
    json!({
        "action": action,
        "entries": page,
        "total": total,
        "offset": offset,
        "returned": returned,
        "workers": resolve_workers(workers_from_fields(fields)),
    })
}

fn matches_query(entry: &RadioSongEntry, query: &str) -> bool {
    let needle = query.to_ascii_lowercase();
    [
        &entry.title,
        &entry.artist,
        &entry.album,
        &entry.station_name,
        &entry.stream_url,
        &entry.genre,
    ]
    .iter()
    .any(|field| field.to_ascii_lowercase().contains(&needle))
}

fn matches_filter(entry: &RadioSongEntry, filter: &SongFilter) -> bool {
    if let Some(station_id) = &filter.station_id {
        if !entry.station_id.eq_ignore_ascii_case(station_id) {
            return false;
        }
    }
    if let Some(station_name) = &filter.station_name {
        if !entry
            .station_name
            .to_ascii_lowercase()
            .contains(&station_name.to_ascii_lowercase())
        {
            return false;
        }
    }
    if let Some(genre) = &filter.genre {
        if !entry
            .genre
            .to_ascii_lowercase()
            .contains(&genre.to_ascii_lowercase())
        {
            return false;
        }
    }
    if let Some(query) = &filter.query {
        if !matches_query(entry, query) {
            return false;
        }
    }
    if let Some(from) = filter.from_epoch_secs {
        if entry.ended_epoch_secs < from {
            return false;
        }
    }
    if let Some(to) = filter.to_epoch_secs {
        if entry.started_epoch_secs > to {
            return false;
        }
    }
    if let Some(wishlist_matched) = filter.wishlist_matched {
        if entry.wishlist_matched != wishlist_matched {
            return false;
        }
    }
    if let Some(has_audio) = filter.has_audio {
        if entry.audio_path.is_some() != has_audio {
            return false;
        }
    }
    if let Some(audio_saved) = filter.audio_saved {
        if entry.audio_saved != audio_saved {
            return false;
        }
    }
    true
}

fn read_filter(fields: &Map<String, Value>) -> SongFilter {
    SongFilter {
        station_id: text_field(fields, "station_id"),
        station_name: text_field(fields, "station_name"),
        genre: text_field(fields, "genre"),
        query: text_field(fields, "query"),
        from_epoch_secs: u64_field(fields, "from_epoch_secs"),
        to_epoch_secs: u64_field(fields, "to_epoch_secs"),
        wishlist_matched: bool_field(fields, "wishlist_matched"),
        has_audio: bool_field(fields, "has_audio"),
        audio_saved: bool_field(fields, "audio_saved"),
    }
}

/// The station the request names, resolved against the radio station store
/// so a saved station's id, name, URL and genre fill in automatically.
fn resolve_station(
    dir: &Path,
    fields: &Map<String, Value>,
) -> R<(String, String, String, Option<String>)> {
    let store: crate::radio_podcast::recorder_manager::RadioStationStore =
        read_json_or_default(dir, STATIONS_FILE)?;
    let by_id = text_field(fields, "station_id");
    let by_url = text_field(fields, "url");
    let by_name = text_field(fields, "station_name");
    if let Some(id) = &by_id {
        if let Some(station) = store.stations.iter().find(|s| &s.id == id) {
            return Ok((
                id.clone(),
                by_name.clone().unwrap_or_else(|| station.name.clone()),
                by_url.clone().unwrap_or_else(|| station.url.clone()),
                Some(station.genre.clone()),
            ));
        }
        return Ok((
            id.clone(),
            by_name.unwrap_or_default(),
            by_url.unwrap_or_default(),
            None,
        ));
    }
    if let Some(url) = &by_url {
        if let Some(station) = store.stations.iter().find(|s| &s.url == url) {
            return Ok((
                station.id.clone(),
                by_name.unwrap_or_else(|| station.name.clone()),
                url.clone(),
                Some(station.genre.clone()),
            ));
        }
        return Ok((
            String::new(),
            by_name.unwrap_or_default(),
            url.clone(),
            None,
        ));
    }
    if let Some(name) = &by_name {
        if let Some(station) = store
            .stations
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(name))
        {
            return Ok((
                station.id.clone(),
                station.name.clone(),
                station.url.clone(),
                Some(station.genre.clone()),
            ));
        }
        return Ok((String::new(), name.clone(), String::new(), None));
    }
    Ok((String::new(), String::new(), String::new(), None))
}

/// Start/end epoch seconds from whatever timing fields the request carries.
/// Any combination of started, ended and duration resolves deterministically;
/// a missing end defaults to the start (or now, for a duration-only request).
fn resolve_timing(fields: &Map<String, Value>) -> R<(u64, u64)> {
    let started = u64_field(fields, "started_epoch_secs");
    let ended = u64_field(fields, "ended_epoch_secs");
    let duration = u64_field(fields, "duration_seconds");
    let now = now_epoch_secs();
    match (started, ended, duration) {
        (Some(s), Some(e), _) if e >= s => Ok((s, e)),
        (Some(s), Some(e), _) => Err(format!(
            "ended_epoch_secs {e} is before started_epoch_secs {s}"
        )),
        (Some(s), None, Some(d)) => Ok((s, s.saturating_add(d))),
        (Some(s), None, None) => Ok((s, s)),
        (None, Some(e), Some(d)) => Ok((e.saturating_sub(d), e)),
        (None, Some(e), None) => Ok((e, e)),
        (None, None, Some(d)) => Ok((now.saturating_sub(d), now)),
        (None, None, None) => Ok((now, now)),
    }
}

/// True when `audio_path` is a bare file name inside the history audio
/// directory (owned/saved by the history). Recording references keep their
/// own absolute path and are never deleted by the history.
fn is_owned_audio_path(audio_path: Option<&str>) -> bool {
    match audio_path {
        Some(path) if !path.is_empty() => {
            let candidate = Path::new(path);
            !candidate.is_absolute()
                && candidate
                    .parent()
                    .map_or(true, |parent| parent.as_os_str().is_empty())
        }
        _ => false,
    }
}

fn owns_audio(entry: &RadioSongEntry) -> bool {
    is_owned_audio_path(entry.audio_path.as_deref())
}

fn resolve_audio_file(dir: &Path, audio_path: &str) -> PathBuf {
    if is_owned_audio_path(Some(audio_path)) {
        audio_dir(dir).join(audio_path)
    } else {
        PathBuf::from(audio_path)
    }
}

fn owned_audio_file(dir: &Path, entry: &RadioSongEntry) -> Option<PathBuf> {
    entry
        .audio_path
        .as_ref()
        .filter(|_| owns_audio(entry))
        .map(|name| audio_dir(dir).join(name))
}

/// The audio an entry owns could not be released. The entry keeps its audio
/// so the file stays reachable from the history instead of being orphaned.
struct AudioRemovalFailure {
    entry_id: u64,
    error: String,
}

/// Only a successful unlink returns Some, including Some(0) for an empty
/// file. A missing file or an external recording needs no deletion.
fn remove_owned_audio(dir: &Path, entry: &RadioSongEntry) -> R<Option<u64>> {
    let Some(path) = owned_audio_file(dir, entry) else {
        return Ok(None);
    };
    let bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    match fs::remove_file(&path) {
        Ok(()) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Delete the audio the history owns for a set of entries, spread over the
/// requested workers, and return the bytes really unlinked together with the
/// entries whose audio could not be released. Every entry owns a distinct
/// file, so the deletions do not contend.
fn remove_owned_audio_batch(
    dir: &Path,
    entries: &[RadioSongEntry],
    workers: usize,
) -> (u64, Vec<AudioRemovalFailure>) {
    let results = parallel_map(entries, workers, |entry| remove_owned_audio(dir, entry));
    let mut bytes = 0u64;
    let mut failures = Vec::new();
    for (entry, result) in entries.iter().zip(results) {
        match result {
            Ok(Some(removed)) => bytes += removed,
            Ok(None) => {}
            Err(error) => failures.push(AudioRemovalFailure {
                entry_id: entry.id,
                error,
            }),
        }
    }
    (bytes, failures)
}

/// The extension a copied audio file keeps, or an empty string when the
/// source has no usable alphanumeric extension.
fn audio_extension(source: &Path) -> String {
    source
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .filter(|ext| !ext.is_empty() && ext.chars().all(|c| c.is_alphanumeric()))
        .unwrap_or_default()
}

/// Reserve the name the history gives a copy of a song for `entry_id`, and
/// the path the copy is written to.
///
/// The name steps to the next free name whenever this one is taken, so a
/// copy never clobbers a file already in the history and a replaced copy
/// stays a distinct file the history can remove. `taken` holds the names
/// reserved in the same batch, which are not on disk yet. Suffixes advance
/// without an arbitrary collision cap and only fail if Rust's `u64::MAX`
/// counter space is exhausted. The recorder's slug_id format uses 48
/// characters or a 12-digit hexadecimal fallback. The six-digit ID padding
/// is a minimum width only and never truncates an ID.
fn reserve_audio_name(
    dir: &Path,
    entry_id: u64,
    label: &str,
    extension: &str,
    taken: &mut Vec<String>,
) -> R<(String, PathBuf)> {
    let base = slug_id(label);
    let audio = audio_dir(dir);
    fs::create_dir_all(&audio).map_err(|e| format!("{}: {e}", audio.display()))?;
    let mut suffix: u64 = 1;
    loop {
        let name = match (extension.is_empty(), suffix) {
            (true, 1) => format!("{entry_id:06}-{base}"),
            (true, _) => format!("{entry_id:06}-{base}-{suffix}"),
            (false, 1) => format!("{entry_id:06}-{base}.{extension}"),
            (false, _) => format!("{entry_id:06}-{base}-{suffix}.{extension}"),
        };
        let target = audio.join(&name);
        if !taken.iter().any(|other| other == &name) && !target.exists() {
            taken.push(name.clone());
            return Ok((name, target));
        }
        suffix = suffix.checked_add(1).ok_or_else(|| {
            format!(
                "{}: exhausted u64 audio file suffix space for entry {entry_id}",
                audio.display()
            )
        })?;
    }
}

/// Copy `source` to `target` and return the size of the copy.
fn copy_audio(source: &Path, target: &Path) -> R<u64> {
    let metadata = fs::metadata(source).map_err(|e| format!("{}: {e}", source.display()))?;
    if !metadata.is_file() {
        return Err(format!("{} is not a file", source.display()));
    }
    fs::copy(source, target).map_err(|e| format!("{}: {e}", target.display()))?;
    Ok(metadata.len())
}

/// Copy `source` into the history audio directory under a unique name and
/// return the bare file name and its size.
fn retain_audio_copy(dir: &Path, source: &Path, entry_id: u64, label: &str) -> R<(String, u64)> {
    let metadata = fs::metadata(source).map_err(|e| format!("{}: {e}", source.display()))?;
    if !metadata.is_file() {
        return Err(format!("{} is not a file", source.display()));
    }
    let extension = audio_extension(source);
    let (name, target) = reserve_audio_name(dir, entry_id, label, &extension, &mut Vec::new())?;
    fs::copy(source, &target).map_err(|e| format!("{}: {e}", target.display()))?;
    Ok((name, metadata.len()))
}

fn insert_entry(
    dir: &Path,
    store: &mut RadioSongHistoryStore,
    new: NewSongEntry,
) -> RadioSongEntry {
    let id = store.next_id;
    store.next_id += 1;
    let duration_secs = new.ended_epoch_secs.saturating_sub(new.started_epoch_secs);
    let audio_bytes = new
        .audio_path
        .as_deref()
        .and_then(|path| fs::metadata(resolve_audio_file(dir, path)).ok())
        .map(|m| m.len())
        .unwrap_or(0);
    let audio_saved = is_owned_audio_path(new.audio_path.as_deref());
    let audio_format = if !new.audio_format.is_empty() {
        new.audio_format
    } else {
        new.audio_path
            .as_deref()
            .map(|path| audio_extension(Path::new(path)))
            .unwrap_or_default()
    };
    let entry = RadioSongEntry {
        id,
        station_id: new.station_id,
        station_name: new.station_name,
        stream_url: new.stream_url,
        artist: new.artist,
        title: new.title,
        album: new.album,
        genre: new.genre,
        started_epoch_secs: new.started_epoch_secs,
        ended_epoch_secs: new.ended_epoch_secs,
        duration_secs,
        audio_path: new.audio_path,
        audio_bytes,
        audio_format,
        audio_saved,
        source: new.source,
        wishlist_matched: new.wishlist_matched,
        recorded_utc: format_rfc3339_utc(now_epoch_secs() as i64),
    };
    store.entries.push(entry.clone());
    entry
}

/// Apply the user's retention window: entries that ended before
/// `now - retention_seconds` are dropped together with any audio the history
/// owns. `retention_seconds == 0` keeps everything; no entry cap is imposed.
///
/// An entry whose owned audio cannot be released stays in the store, so the
/// file it points at is never orphaned; the failures are returned so the
/// caller can report them.
fn apply_retention(
    dir: &Path,
    store: &mut RadioSongHistoryStore,
    retention_seconds: u64,
    now: u64,
    workers: usize,
) -> (u64, u64, Vec<AudioRemovalFailure>) {
    if retention_seconds == 0 {
        return (0, 0, Vec::new());
    }
    let cutoff = now.saturating_sub(retention_seconds);
    let before = store.entries.len();
    let expired: Vec<RadioSongEntry> = store
        .entries
        .iter()
        .filter(|entry| entry.ended_epoch_secs < cutoff)
        .cloned()
        .collect();
    let (removed_audio_bytes, failures) = remove_owned_audio_batch(dir, &expired, workers);
    let kept: Vec<u64> = failures.iter().map(|failure| failure.entry_id).collect();
    store
        .entries
        .retain(|entry| entry.ended_epoch_secs >= cutoff || kept.contains(&entry.id));
    let pruned = (before - store.entries.len()) as u64;
    (pruned, removed_audio_bytes, failures)
}

fn retention_from_fields(fields: &Map<String, Value>) -> u64 {
    u64_field(fields, "retention_seconds").unwrap_or(0)
}

fn keep_audio_from_fields(fields: &Map<String, Value>) -> bool {
    bool_field(fields, "keep_audio").unwrap_or(false)
}

fn status(dir: &Path, fields: &Map<String, Value>) -> R<Value> {
    let workers = resolve_workers(workers_from_fields(fields));
    let store = load_store(dir)?;
    let retained_audio_bytes: u64 = store
        .entries
        .iter()
        .filter(|entry| owns_audio(entry))
        .map(|entry| entry.audio_bytes)
        .sum();
    let owned_audio_files = store
        .entries
        .iter()
        .filter(|entry| owns_audio(entry))
        .count();
    let stations: std::collections::BTreeSet<&str> = store
        .entries
        .iter()
        .map(|entry| entry.station_id.as_str())
        .filter(|id| !id.is_empty())
        .collect();
    let oldest = store
        .entries
        .iter()
        .map(|entry| entry.started_epoch_secs)
        .min();
    let newest = store
        .entries
        .iter()
        .map(|entry| entry.started_epoch_secs)
        .max();
    Ok(json!({
        "action": "status",
        "entries": store.entries.len(),
        "stations": stations.len(),
        "retained_audio_bytes": retained_audio_bytes,
        "retained_audio_files": owned_audio_files,
        "audio_directory": audio_dir(dir).display().to_string(),
        "store": store_path(dir).display().to_string(),
        "retention_seconds": retention_from_fields(fields),
        "keep_audio": keep_audio_from_fields(fields),
        "workers": workers,
        "oldest_started_epoch_secs": oldest,
        "newest_started_epoch_secs": newest,
    }))
}

fn record(dir: &Path, fields: &Map<String, Value>) -> R<Value> {
    let title = text_field(fields, "title")
        .ok_or_else(|| "A radio song history record needs a title".to_string())?;
    let (station_id, station_name, stream_url, station_genre) = resolve_station(dir, fields)?;
    let artist = text_field(fields, "artist").unwrap_or_default();
    let album = text_field(fields, "album").unwrap_or_default();
    let genre = station_genre
        .filter(|genre| !genre.trim().is_empty())
        .or_else(|| text_field(fields, "genre"))
        .unwrap_or_default();
    let (started_epoch_secs, ended_epoch_secs) = resolve_timing(fields)?;
    let keep_audio = keep_audio_from_fields(fields);
    let audio_source = if keep_audio {
        text_field(fields, "audio_path")
    } else {
        None
    };
    let source = text_field(fields, "source").unwrap_or_else(|| "manual".to_owned());
    let wishlist_matched = bool_field(fields, "wishlist_matched").unwrap_or(false);
    let mut store = load_store(dir)?;
    let id = store.next_id;
    let (audio_name, audio_bytes, audio_format) = match audio_source {
        Some(audio_path) => {
            let label = if artist.is_empty() {
                title.clone()
            } else {
                format!("{artist} - {title}")
            };
            let source_path = Path::new(&audio_path);
            let format = audio_extension(source_path);
            let (name, bytes) = retain_audio_copy(dir, source_path, id, &label)?;
            (Some(name), bytes, format)
        }
        None => (None, 0, String::new()),
    };
    let audio_saved = is_owned_audio_path(audio_name.as_deref());
    let entry = RadioSongEntry {
        id,
        station_id,
        station_name,
        stream_url,
        artist,
        title,
        album,
        genre,
        started_epoch_secs,
        ended_epoch_secs,
        duration_secs: ended_epoch_secs.saturating_sub(started_epoch_secs),
        audio_path: audio_name,
        audio_bytes,
        audio_format,
        audio_saved,
        source,
        wishlist_matched,
        recorded_utc: format_rfc3339_utc(now_epoch_secs() as i64),
    };
    store.next_id = id + 1;
    store.entries.push(entry.clone());
    let retention = retention_from_fields(fields);
    let workers = resolve_workers(workers_from_fields(fields));
    let now = now_epoch_secs();
    let (pruned, removed_audio_bytes, failures) =
        apply_retention(dir, &mut store, retention, now, workers);
    save_store(dir, &store)?;
    Ok(json!({
        "action": "record",
        "entry": entry_json(&entry),
        "entries": store.entries.len(),
        "retention_seconds": retention,
        "pruned": pruned,
        "removed_audio_bytes": removed_audio_bytes,
        "retained": failures.len(),
        "audio_removal_failures": audio_removal_failures_json(&failures),
        "workers": workers,
    }))
}

fn list(dir: &Path, fields: &Map<String, Value>) -> R<Value> {
    let store = load_store(dir)?;
    Ok(page_json("list", &store.entries, fields))
}

fn search(dir: &Path, fields: &Map<String, Value>) -> R<Value> {
    let query = text_field(fields, "query")
        .ok_or_else(|| "A radio song history search needs a query".to_string())?;
    let workers = resolve_workers(workers_from_fields(fields));
    let store = load_store(dir)?;
    let matched: Vec<RadioSongEntry> = parallel_map(&store.entries, workers, |entry| {
        matches_query(entry, &query).then(|| entry.clone())
    })
    .into_iter()
    .flatten()
    .collect();
    Ok(page_json("search", &matched, fields))
}

fn filter(dir: &Path, fields: &Map<String, Value>) -> R<Value> {
    let filter = read_filter(fields);
    let workers = resolve_workers(workers_from_fields(fields));
    let store = load_store(dir)?;
    let matched: Vec<RadioSongEntry> = parallel_map(&store.entries, workers, |entry| {
        matches_filter(entry, &filter).then(|| entry.clone())
    })
    .into_iter()
    .flatten()
    .collect();
    Ok(page_json("filter", &matched, fields))
}

fn export(dir: &Path, fields: &Map<String, Value>) -> R<Value> {
    let output = text_field(fields, "output")
        .ok_or_else(|| "A radio song history export needs an output path".to_string())?;
    let output_path = PathBuf::from(&output);
    let overwrite = bool_field(fields, "overwrite").unwrap_or(false);
    if output_path.exists() && !overwrite {
        return Err(format!(
            "{} already exists; pass overwrite to replace it",
            output_path.display()
        ));
    }
    let filter = read_filter(fields);
    let workers = resolve_workers(workers_from_fields(fields));
    let store = load_store(dir)?;
    let sorted = sorted_entries(&store.entries);
    let matched: Vec<&RadioSongEntry> = parallel_map(&sorted, workers, |entry| {
        matches_filter(entry, &filter).then(|| *entry)
    })
    .into_iter()
    .flatten()
    .collect();
    let document = json!({
        "action": "export",
        "exported_utc": format_rfc3339_utc(now_epoch_secs() as i64),
        "count": matched.len(),
        "entries": matched.iter().map(|entry| entry_json(entry)).collect::<Vec<_>>(),
    });
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    let text = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())?;
    fs::write(&output_path, format!("{text}\n"))
        .map_err(|e| format!("{}: {e}", output_path.display()))?;
    Ok(json!({
        "action": "export",
        "output": output_path.display().to_string(),
        "count": matched.len(),
        "bytes": text.len() + 1,
        "workers": workers,
    }))
}

fn save_audio(dir: &Path, fields: &Map<String, Value>) -> R<Value> {
    let entry_id = u64_field(fields, "entry_id")
        .ok_or_else(|| "A radio song history save_audio needs an entry_id".to_string())?;
    let source = text_field(fields, "audio_path")
        .ok_or_else(|| "A radio song history save_audio needs an audio_path".to_string())?;
    let move_source = bool_field(fields, "move").unwrap_or(false);
    let replace = bool_field(fields, "replace").unwrap_or(false);
    let source_path = PathBuf::from(&source);
    let mut store = load_store(dir)?;
    let index = store
        .entries
        .iter()
        .position(|entry| entry.id == entry_id)
        .ok_or_else(|| format!("radio_song_history: no entry with id {entry_id}"))?;
    let label = {
        let entry = &store.entries[index];
        if entry.artist.is_empty() {
            entry.title.clone()
        } else {
            format!("{} - {}", entry.artist, entry.title)
        }
    };
    if store.entries[index].audio_path.is_some() && !replace {
        return Err(format!(
            "entry {entry_id} already has audio; pass replace to swap it"
        ));
    }
    let (audio_name, audio_bytes) = retain_audio_copy(dir, &source_path, entry_id, &label)?;
    let previous = &store.entries[index];
    let replaced = previous.audio_path.is_some();
    if replace && previous.audio_path.as_deref() != Some(&audio_name) {
        // Only a file the history owns is removed; a recording reference
        // belongs to the recording and stays where it is. retain_audio_copy
        // picks a free name, so a previous name equal to the new one means
        // its file was already gone and deleting by name would remove the
        // fresh copy.
        if let Err(error) = remove_owned_audio(dir, previous) {
            let _ = fs::remove_file(audio_dir(dir).join(&audio_name));
            return Err(format!(
                "the audio of entry {entry_id} could not be replaced: {error}"
            ));
        }
    }
    if move_source {
        // The source is only consumed once the copy is in place and the
        // previous audio is released, so a failure here loses nothing.
        if let Err(e) = fs::remove_file(&source_path) {
            let _ = fs::remove_file(audio_dir(dir).join(&audio_name));
            return Err(format!("{}: {e}", source_path.display()));
        }
    }
    store.entries[index].audio_path = Some(audio_name.clone());
    store.entries[index].audio_bytes = audio_bytes;
    store.entries[index].audio_format = audio_extension(&source_path);
    store.entries[index].audio_saved = true;
    let updated = store.entries[index].clone();
    save_store(dir, &store)?;
    Ok(json!({
        "action": "save_audio",
        "entry": entry_json(&updated),
        "audio_path": audio_name,
        "audio_bytes": audio_bytes,
        "moved": move_source,
        "replaced": replace && replaced,
        "workers": resolve_workers(workers_from_fields(fields)),
    }))
}

fn prune(dir: &Path, fields: &Map<String, Value>) -> R<Value> {
    let retention = u64_field(fields, "retention_seconds").unwrap_or(0);
    let now = u64_field(fields, "now_epoch_secs").unwrap_or_else(now_epoch_secs);
    let workers = resolve_workers(workers_from_fields(fields));
    let mut store = load_store(dir)?;
    let (pruned, removed_audio_bytes, failures) =
        apply_retention(dir, &mut store, retention, now, workers);
    if pruned > 0 {
        save_store(dir, &store)?;
    }
    Ok(json!({
        "action": "prune",
        "retention_seconds": retention,
        "pruned": pruned,
        "removed_audio_bytes": removed_audio_bytes,
        "retained": failures.len(),
        "audio_removal_failures": audio_removal_failures_json(&failures),
        "entries": store.entries.len(),
        "workers": workers,
        "note": if retention == 0 {
            "retention is disabled; every entry is kept"
        } else if failures.is_empty() {
            "entries older than the retention window were removed"
        } else {
            "entries whose audio could not be deleted were kept so their files stay reachable"
        },
    }))
}

fn remove(dir: &Path, fields: &Map<String, Value>) -> R<Value> {
    let entry_id = u64_field(fields, "entry_id")
        .ok_or_else(|| "A radio song history remove needs an entry_id".to_string())?;
    let remove_audio = bool_field(fields, "remove_audio").unwrap_or(true);
    let mut store = load_store(dir)?;
    let index = store
        .entries
        .iter()
        .position(|entry| entry.id == entry_id)
        .ok_or_else(|| format!("radio_song_history: no entry with id {entry_id}"))?;
    let entry = store.entries[index].clone();
    // The audio is released before the entry is dropped. A file that cannot
    // be deleted keeps its entry, so the file is never orphaned and the
    // action never claims a deletion that did not happen.
    let removed_audio_bytes = if remove_audio {
        remove_owned_audio(dir, &entry).map_err(|error| {
            format!(
                "radio_song_history: the audio of entry {entry_id} could not be deleted and the entry was kept: {error}"
            )
        })?
    } else {
        None
    };
    store.entries.remove(index);
    save_store(dir, &store)?;
    Ok(json!({
        "action": "remove",
        "entry": entry_json(&entry),
        "removed_audio": removed_audio_bytes.is_some(),
        "removed_audio_bytes": removed_audio_bytes.unwrap_or_default(),
        "workers": resolve_workers(workers_from_fields(fields)),
    }))
}

fn clear(dir: &Path, fields: &Map<String, Value>) -> R<Value> {
    let remove_audio = bool_field(fields, "remove_audio").unwrap_or(true);
    let workers = resolve_workers(workers_from_fields(fields));
    let mut store = load_store(dir)?;
    let (removed_audio_bytes, failures) = if remove_audio {
        remove_owned_audio_batch(dir, &store.entries, workers)
    } else {
        (0, Vec::new())
    };
    // An entry whose owned audio could not be deleted keeps its entry so the
    // file stays reachable from the history instead of being orphaned.
    let kept: Vec<u64> = failures.iter().map(|failure| failure.entry_id).collect();
    let before = store.entries.len();
    store.entries.retain(|entry| kept.contains(&entry.id));
    let removed = (before - store.entries.len()) as u64;
    save_store(dir, &store)?;
    Ok(json!({
        "action": "clear",
        "removed": removed,
        "entries": store.entries.len(),
        "removed_audio_bytes": removed_audio_bytes,
        "retained": failures.len(),
        "audio_removal_failures": audio_removal_failures_json(&failures),
        "workers": workers,
    }))
}

/// The entries whose audio could not be released, named so a caller can see
/// which files are still on disk.
fn audio_removal_failures_json(failures: &[AudioRemovalFailure]) -> Vec<Value> {
    failures
        .iter()
        .map(|failure| {
            json!({
                "entry_id": failure.entry_id,
                "error": failure.error,
            })
        })
        .collect()
}

/// Run one `radio_song_history` request. The request is the merged operation
/// fields object; `action` defaults to `status`.
pub fn operation(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or_else(|| "The radio song history request must be an object".to_string())?;
    let action = match fields.get("action") {
        None | Some(Value::Null) => "status",
        Some(value) => value
            .as_str()
            .map(str::trim)
            .filter(|action| !action.is_empty())
            .ok_or_else(|| "The radio song history action must be text".to_string())?,
    };
    if !RADIO_SONG_HISTORY_ACTIONS.contains(&action) {
        return Err(format!("radio_song_history: unknown action {action:?}"));
    }
    let dir = state_dir();
    match action {
        "status" => status(&dir, fields),
        "record" => record(&dir, fields),
        "list" => list(&dir, fields),
        "search" => search(&dir, fields),
        "filter" => filter(&dir, fields),
        "export" => export(&dir, fields),
        "save_audio" => save_audio(&dir, fields),
        "prune" => prune(&dir, fields),
        "remove" => remove(&dir, fields),
        "clear" => clear(&dir, fields),
        _ => unreachable!("action checked above"),
    }
}

/// The fields the strict field validation accepts for one action. The saved
/// `radio_song_history.*` settings ride in through the settings merge and are
/// read where they apply; they are not part of the per-action surface.
pub fn allowed_fields_for_action(action: &str) -> Result<Vec<String>, String> {
    let mut allowed: Vec<String> = Vec::new();
    allowed.push("action".to_owned());
    // Every action spreads its independent work over the worker pool, so
    // every action accepts a worker count.
    allowed.push("workers".to_owned());
    match action {
        "status" => {
            allowed.push("retention_seconds".to_owned());
            allowed.push("keep_audio".to_owned());
        }
        "record" => {
            for field in [
                "station_id",
                "station_name",
                "url",
                "title",
                "artist",
                "album",
                "genre",
                "started_epoch_secs",
                "ended_epoch_secs",
                "duration_seconds",
                "audio_path",
                "source",
                "wishlist_matched",
                "retention_seconds",
                "keep_audio",
            ] {
                allowed.push(field.to_owned());
            }
        }
        "list" => {
            allowed.push("offset".to_owned());
            allowed.push("limit".to_owned());
        }
        "search" => {
            for field in ["query", "offset", "limit"] {
                allowed.push(field.to_owned());
            }
        }
        "filter" => {
            for field in [
                "station_id",
                "station_name",
                "genre",
                "query",
                "from_epoch_secs",
                "to_epoch_secs",
                "wishlist_matched",
                "has_audio",
                "audio_saved",
                "offset",
                "limit",
            ] {
                allowed.push(field.to_owned());
            }
        }
        "export" => {
            for field in [
                "output",
                "overwrite",
                "station_id",
                "station_name",
                "genre",
                "query",
                "from_epoch_secs",
                "to_epoch_secs",
                "wishlist_matched",
                "has_audio",
                "audio_saved",
            ] {
                allowed.push(field.to_owned());
            }
        }
        "save_audio" => {
            for field in ["entry_id", "audio_path", "move", "replace"] {
                allowed.push(field.to_owned());
            }
        }
        "prune" => {
            allowed.push("retention_seconds".to_owned());
            allowed.push("now_epoch_secs".to_owned());
        }
        "remove" => {
            allowed.push("entry_id".to_owned());
            allowed.push("remove_audio".to_owned());
        }
        "clear" => {
            allowed.push("remove_audio".to_owned());
        }
        other => return Err(format!("radio_song_history: unknown action {other:?}")),
    }
    Ok(allowed)
}

/// Append songs the radio subsystem already recorded or captured, then apply
/// the persisted retention window. Returns the number of entries added.
///
/// Every entry carries the path of the file the recording session wrote; the
/// persisted `radio_song_history.keep_audio` decides whether the history
/// keeps its own copy of that audio. A copy the history owns is removed with
/// the entry; a path the history does not own is never touched.
pub fn append_entries(entries: &[NewSongEntry]) -> R<usize> {
    append_entries_gated(&state_dir(), entries, persisted_keep_audio())
}

/// [`append_entries`] against an explicit state directory (tests).
pub fn append_entries_to(dir: &Path, entries: &[NewSongEntry]) -> R<usize> {
    append_entries_gated(dir, entries, persisted_keep_audio())
}

/// Parallel recording workers finish at different moments and can append at
/// the same time; the store is a whole-file document, so appends serialize.
fn append_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn append_entries_gated(dir: &Path, entries: &[NewSongEntry], keep_audio: bool) -> R<usize> {
    let _guard = append_lock();
    if entries.is_empty() {
        return Ok(0);
    }
    let mut store = load_store(dir)?;
    let now = now_epoch_secs();
    let workers = resolve_workers(None);
    // keep_audio copies the recording into the history; otherwise the
    // recording is linked by its absolute path and the history never
    // deletes a reference it does not own. A song whose audio cannot be
    // copied still lands in the history; the user can attach it later
    // with save_audio.
    //
    // The names are reserved first, in entry order, so every copy lands in
    // its own file; the copies themselves then run across the workers.
    let mut taken: Vec<String> = Vec::new();
    let mut plan: Vec<(Option<(String, PathBuf)>, Option<PathBuf>)> =
        Vec::with_capacity(entries.len());
    for (index, new) in entries.iter().enumerate() {
        let entry_id = store.next_id + index as u64;
        let reservation = match (keep_audio, new.audio_path.as_deref()) {
            (true, Some(source)) => {
                let label = if new.artist.is_empty() {
                    new.title.clone()
                } else {
                    format!("{} - {}", new.artist, new.title)
                };
                let extension = audio_extension(Path::new(source));
                reserve_audio_name(dir, entry_id, &label, &extension, &mut taken).ok()
            }
            _ => None,
        };
        plan.push((reservation, new.audio_path.as_deref().map(PathBuf::from)));
    }
    let copies: Vec<Option<(String, u64)>> =
        parallel_map(&plan, workers, |(reservation, source)| {
            let (name, target) = match reservation {
                Some(pair) => pair,
                None => return None,
            };
            let source = match source {
                Some(path) => path,
                None => return None,
            };
            match copy_audio(source, target) {
                Ok(bytes) => Some((name.clone(), bytes)),
                Err(_) => None,
            }
        });
    for (index, new) in entries.iter().enumerate() {
        let audio_path = match (keep_audio, new.audio_path.as_deref()) {
            (true, Some(_)) => copies[index].as_ref().map(|(name, _)| name.clone()),
            (_, Some(source)) => Some(
                std::path::absolute(source)
                    .map_err(|e| format!("{source}: {e}"))?
                    .display()
                    .to_string(),
            ),
            (_, None) => None,
        };
        let gated = NewSongEntry {
            audio_path,
            ..new.clone()
        };
        insert_entry(dir, &mut store, gated);
    }
    let retention = persisted_retention_seconds();
    // A retention pass that cannot release an expired entry's audio keeps
    // that entry, so the file stays reachable from the history.
    apply_retention(dir, &mut store, retention, now, workers);
    save_store(dir, &store)?;
    Ok(entries.len())
}

/// The persisted `radio_song_history.retention_seconds`, or 0 when unset.
fn persisted_retention_seconds() -> u64 {
    crate::stream_ingest::load_radio_podcast_settings()
        .get_int("radio_song_history.retention_seconds")
        .ok()
        .filter(|secs| *secs >= 0)
        .map(|secs| secs as u64)
        .unwrap_or(0)
}

/// The persisted `radio_song_history.keep_audio`, false when unset.
fn persisted_keep_audio() -> bool {
    crate::stream_ingest::load_radio_podcast_settings()
        .get_bool("radio_song_history.keep_audio")
        .unwrap_or(false)
}

/// The persisted `radio_song_history.workers`, or 0 when unset.
fn persisted_workers() -> usize {
    crate::stream_ingest::load_radio_podcast_settings()
        .get_int("radio_song_history.workers")
        .ok()
        .and_then(|count| usize::try_from(count).ok())
        .unwrap_or(0)
}

/// Resolves the worker count the history's parallel work runs on:
/// - An explicit positive request is honored verbatim, whatever the count.
/// - Otherwise a positive saved `radio_song_history.workers` is honored.
/// - Otherwise the host's automatic multicore count for the active resource
///   mode applies, so the history spreads its work over the cores by default.
pub fn resolve_workers(requested: Option<usize>) -> usize {
    if let Some(count) = requested.filter(|count| *count > 0) {
        return count;
    }
    let configured = persisted_workers();
    if configured > 0 {
        return configured;
    }
    if let Some(count) = crate::memory_budget::shared_parallel_encodes().filter(|count| *count > 0)
    {
        return count;
    }
    crate::memory_budget::auto_parallel_encodes(
        crate::memory_budget::shared_mode(),
        crate::memory_budget::host_cpu_cores(),
    )
}

/// The worker count a request asks for; `None` means "use the automatic
/// multicore count".
fn workers_from_fields(fields: &Map<String, Value>) -> Option<usize> {
    u64_field(fields, "workers")
        .and_then(|count| usize::try_from(count).ok())
        .filter(|count| *count > 0)
}

/// Run `work` over `count` independent items on a bounded pool of workers
/// and return the results in the order the items were given.
///
/// The items are split into contiguous slices, one per worker, so no two
/// workers touch the same item and the assembled result is the same whatever
/// the worker count.
fn parallel_map<T: Sync, R: Send>(
    items: &[T],
    workers: usize,
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    if items.is_empty() {
        return Vec::new();
    }
    let pool_size = workers.min(items.len());
    if pool_size <= 1 {
        return items.iter().map(&work).collect();
    }
    let slice = items.len().div_ceil(pool_size);
    let work = &work;
    let parts: Vec<Vec<R>> = std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(slice)
            .map(|part| scope.spawn(move || part.iter().map(&work).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    parts.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-library-radio-song-history-{name}-{}-{}",
            std::process::id(),
            now_epoch_secs()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn new_entry(title: &str, started: u64, ended: u64) -> NewSongEntry {
        NewSongEntry {
            station_id: "test-station".to_owned(),
            station_name: "Test Station".to_owned(),
            stream_url: "http://stream.example/live".to_owned(),
            artist: "Test Artist".to_owned(),
            title: title.to_owned(),
            album: String::new(),
            genre: "Electronic".to_owned(),
            started_epoch_secs: started,
            ended_epoch_secs: ended,
            audio_path: None,
            audio_format: String::new(),
            source: "recording".to_owned(),
            wishlist_matched: false,
        }
    }

    #[test]
    fn append_and_list_orders_newest_first() {
        let dir = temp_dir("append-list");
        append_entries_to(
            &dir,
            &[
                new_entry("Older Song", 1000, 1060),
                new_entry("Newer Song", 2000, 2060),
            ],
        )
        .unwrap();
        let store = load_store(&dir).unwrap();
        assert_eq!(store.entries.len(), 2);
        assert_eq!(store.entries[0].id, 0);
        assert_eq!(store.entries[1].id, 1);
        assert_eq!(store.entries[0].duration_secs, 60);
        let listed = list(
            &dir,
            &json!({"action": "list"}).as_object().unwrap().clone(),
        )
        .unwrap();
        assert_eq!(listed["total"], 2);
        assert_eq!(listed["entries"][0]["title"], "Newer Song");
        assert_eq!(listed["entries"][1]["title"], "Older Song");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn search_and_filter_narrow_the_history() {
        let dir = temp_dir("search-filter");
        let mut second = new_entry("Second Song", 2000, 2060);
        second.genre = "Jazz".to_owned();
        second.wishlist_matched = true;
        append_entries_to(&dir, &[new_entry("First Song", 1000, 1060), second]).unwrap();
        let search = search(
            &dir,
            &json!({"action": "search", "query": "second"})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(search["total"], 1);
        assert_eq!(search["entries"][0]["title"], "Second Song");
        let filtered = filter(
            &dir,
            &json!({"action": "filter", "genre": "jazz", "wishlist_matched": true})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(filtered["total"], 1);
        let windowed = filter(
            &dir,
            &json!({"action": "filter", "from_epoch_secs": 1500, "to_epoch_secs": 2500})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(windowed["total"], 1);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn record_requires_title_and_resolves_station() {
        let dir = temp_dir("record");
        fs::write(
            dir.join(STATIONS_FILE),
            serde_json::to_string(&json!({"stations": [{
                "id": "station-1",
                "name": "Saved Station",
                "url": "http://saved.example/live",
                "genre": "Rock"
            }]}))
            .unwrap(),
        )
        .unwrap();
        let missing = record(
            &dir,
            &json!({"action": "record"}).as_object().unwrap().clone(),
        );
        assert!(missing.is_err());
        let recorded = record(
            &dir,
            &json!({
                "action": "record",
                "station_id": "station-1",
                "title": "Recorded Song",
                "artist": "Recorded Artist",
                "started_epoch_secs": 5000,
                "ended_epoch_secs": 5060
            })
            .as_object()
            .unwrap()
            .clone(),
        )
        .unwrap();
        assert_eq!(recorded["entry"]["station_name"], "Saved Station");
        assert_eq!(recorded["entry"]["stream_url"], "http://saved.example/live");
        assert_eq!(recorded["entry"]["genre"], "Rock");
        assert_eq!(recorded["entry"]["duration_secs"], 60);
        assert_eq!(recorded["entry"]["source"], "manual");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn timing_combinations_resolve_deterministically() {
        let fields = |value: Value| value.as_object().unwrap().clone();
        assert_eq!(
            resolve_timing(&fields(
                json!({"started_epoch_secs": 10, "ended_epoch_secs": 40})
            ))
            .unwrap(),
            (10, 40)
        );
        assert_eq!(
            resolve_timing(&fields(
                json!({"started_epoch_secs": 10, "duration_seconds": 30})
            ))
            .unwrap(),
            (10, 40)
        );
        assert_eq!(
            resolve_timing(&fields(json!({"started_epoch_secs": 10}))).unwrap(),
            (10, 10)
        );
        assert_eq!(
            resolve_timing(&fields(
                json!({"ended_epoch_secs": 40, "duration_seconds": 30})
            ))
            .unwrap(),
            (10, 40)
        );
        assert_eq!(
            resolve_timing(&fields(json!({"ended_epoch_secs": 40}))).unwrap(),
            (40, 40)
        );
        let started_only = resolve_timing(&fields(
            json!({"started_epoch_secs": 40, "ended_epoch_secs": 10}),
        ));
        assert!(started_only.is_err());
    }

    #[test]
    fn save_audio_attaches_retained_files_late() {
        let dir = temp_dir("save-audio");
        append_entries_to(&dir, &[new_entry("Late Song", 1000, 1060)]).unwrap();
        let source = dir.join("retained-buffer.bin");
        fs::write(&source, vec![7u8; 1024]).unwrap();
        let saved = save_audio(
            &dir,
            &json!({"action": "save_audio", "entry_id": 0, "audio_path": source.display().to_string()})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(saved["entry"]["audio_saved"], true);
        assert_eq!(saved["audio_bytes"], 1024);
        assert!(audio_dir(&dir)
            .join(saved["audio_path"].as_str().unwrap())
            .is_file());
        let again = save_audio(
            &dir,
            &json!({"action": "save_audio", "entry_id": 0, "audio_path": source.display().to_string()})
                .as_object()
                .unwrap()
                .clone(),
        );
        assert!(again.is_err());
        let replaced = save_audio(
            &dir,
            &json!({
                "action": "save_audio",
                "entry_id": 0,
                "audio_path": source.display().to_string(),
                "replace": true,
                "move": true
            })
            .as_object()
            .unwrap()
            .clone(),
        )
        .unwrap();
        assert_eq!(replaced["replaced"], true);
        assert!(!source.exists());
        let missing_entry = save_audio(
            &dir,
            &json!({"action": "save_audio", "entry_id": 99, "audio_path": source.display().to_string()})
                .as_object()
                .unwrap()
                .clone(),
        );
        assert!(missing_entry.is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn record_keeps_audio_only_when_asked() {
        let dir = temp_dir("keep-audio");
        let source = dir.join("buffer.mp3");
        fs::write(&source, vec![3u8; 2048]).unwrap();
        let ignored = record(
            &dir,
            &json!({
                "action": "record",
                "title": "No Audio",
                "audio_path": source.display().to_string(),
                "started_epoch_secs": 10,
                "ended_epoch_secs": 40
            })
            .as_object()
            .unwrap()
            .clone(),
        )
        .unwrap();
        assert_eq!(ignored["entry"]["audio_path"], Value::Null);
        let kept = record(
            &dir,
            &json!({
                "action": "record",
                "title": "Kept Audio",
                "artist": "Kept Artist",
                "audio_path": source.display().to_string(),
                "keep_audio": true,
                "started_epoch_secs": 10,
                "ended_epoch_secs": 40
            })
            .as_object()
            .unwrap()
            .clone(),
        )
        .unwrap();
        assert_eq!(ignored["entry"]["audio_saved"], false);
        assert!(kept["entry"]["audio_path"].as_str().is_some());
        assert_eq!(kept["entry"]["audio_bytes"], 2048);
        assert_eq!(kept["entry"]["audio_saved"], true);
        assert!(audio_dir(&dir)
            .join(kept["entry"]["audio_path"].as_str().unwrap())
            .is_file());
        let saved_only = filter(
            &dir,
            &json!({"action": "filter", "has_audio": true, "audio_saved": true})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(saved_only["total"], 1);
        assert_eq!(saved_only["entries"][0]["title"], "Kept Audio");
        let unsaved_only = filter(
            &dir,
            &json!({"action": "filter", "audio_saved": false})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(unsaved_only["total"], 1);
        assert_eq!(unsaved_only["entries"][0]["title"], "No Audio");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prune_honours_retention_and_keeps_everything_at_zero() {
        let dir = temp_dir("prune");
        append_entries_to(
            &dir,
            &[
                new_entry("Old Song", 1000, 1060),
                new_entry("Recent Song", 9000, 9060),
            ],
        )
        .unwrap();
        let kept_all = prune(
            &dir,
            &json!({"action": "prune", "retention_seconds": 0, "now_epoch_secs": 10_000})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(kept_all["pruned"], 0);
        assert_eq!(kept_all["retained"], 0);
        assert_eq!(kept_all["entries"], 2);
        let pruned = prune(
            &dir,
            &json!({"action": "prune", "retention_seconds": 5000, "now_epoch_secs": 10_000})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(pruned["pruned"], 1);
        assert_eq!(pruned["retained"], 0);
        assert_eq!(pruned["entries"], 1);
        let store = load_store(&dir).unwrap();
        assert_eq!(store.entries[0].title, "Recent Song");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prune_removes_owned_audio_but_not_recording_files() {
        let dir = temp_dir("prune-audio");
        let owned_source = dir.join("owned.bin");
        fs::write(&owned_source, vec![1u8; 512]).unwrap();
        let recording = dir.join("recording.wav");
        fs::write(&recording, vec![2u8; 4096]).unwrap();
        let mut owned = new_entry("Owned Song", 1000, 1060);
        owned.audio_path = Some(
            retain_audio_copy(&dir, &owned_source, 0, "Owned Song")
                .unwrap()
                .0,
        );
        let mut referenced = new_entry("Referenced Song", 1001, 1061);
        referenced.audio_path = Some(recording.display().to_string());
        let mut store = load_store(&dir).unwrap();
        insert_entry(&dir, &mut store, owned);
        insert_entry(&dir, &mut store, referenced);
        save_store(&dir, &store).unwrap();
        prune(
            &dir,
            &json!({"action": "prune", "retention_seconds": 5000, "now_epoch_secs": 10_000})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert!(!audio_dir(&dir).join("000000-owned-song.bin").exists());
        assert!(recording.exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn remove_and_clear_drop_entries() {
        let dir = temp_dir("remove-clear");
        append_entries_to(
            &dir,
            &[new_entry("One", 1000, 1060), new_entry("Two", 2000, 2060)],
        )
        .unwrap();
        let removed = remove(
            &dir,
            &json!({"action": "remove", "entry_id": 0})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(removed["entry"]["title"], "One");
        let cleared = clear(
            &dir,
            &json!({"action": "clear"}).as_object().unwrap().clone(),
        )
        .unwrap();
        assert_eq!(cleared["removed"], 1);
        let store = load_store(&dir).unwrap();
        assert!(store.entries.is_empty());
        fs::remove_dir_all(&dir).ok();
    }

    /// Give the history an owned audio copy so the removal path has a file
    /// to delete, and return the file name it owns.
    fn owned_audio_copy(dir: &Path, entry_id: u64, bytes: usize) -> String {
        let source = dir.join(format!("source-{entry_id}.wav"));
        fs::write(&source, vec![3u8; bytes]).unwrap();
        let saved = save_audio(
            dir,
            &json!({
                "action": "save_audio",
                "entry_id": entry_id,
                "audio_path": source.display().to_string(),
            })
            .as_object()
            .unwrap()
            .clone(),
        )
        .unwrap();
        saved["audio_path"].as_str().unwrap().to_owned()
    }

    /// remove_file refuses a directory even with elevated privileges.
    /// Preserve each real copy while the directory occupies its path.
    fn with_blocked_audio<T>(paths: &[&Path], operation: impl FnOnce() -> T) -> T {
        for path in paths {
            fs::rename(path, path.with_extension("held")).unwrap();
            fs::create_dir(path).unwrap();
        }
        let result = operation();
        for path in paths {
            fs::remove_dir(path).unwrap();
            fs::rename(path.with_extension("held"), path).unwrap();
        }
        result
    }

    #[test]
    fn remove_reports_a_failed_audio_deletion_and_keeps_the_entry() {
        let dir = temp_dir("remove-audio-failure");
        append_entries_to(&dir, &[new_entry("Kept Song", 1000, 1060)]).unwrap();
        let owned = owned_audio_copy(&dir, 0, 48);
        let owned_path = audio_dir(&dir).join(&owned);
        assert!(owned_path.is_file());

        let outcome = with_blocked_audio(&[&owned_path], || {
            remove(&dir, json!({"entry_id": 0}).as_object().unwrap())
        });

        // The deletion failed, so the action reports the failure instead of
        // claiming the audio is gone.
        let error = outcome.unwrap_err();
        assert!(error.contains("could not be deleted"), "{error}");
        assert!(error.contains("the entry was kept"), "{error}");
        // The entry is still in the history and its audio is still on disk,
        // so the file is not orphaned.
        let store = load_store(&dir).unwrap();
        assert_eq!(store.entries.len(), 1);
        assert_eq!(store.entries[0].id, 0);
        assert!(owned_path.is_file());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prune_and_clear_keep_entries_whose_audio_cannot_be_deleted() {
        let dir = temp_dir("prune-clear-audio-failure");
        append_entries_to(
            &dir,
            &[
                new_entry("Old", 1000, 1060),
                new_entry("Recent", 9000, 9060),
            ],
        )
        .unwrap();
        let old_owned = owned_audio_copy(&dir, 0, 48);
        let recent_owned = owned_audio_copy(&dir, 1, 48);
        let old_path = audio_dir(&dir).join(&old_owned);
        let recent_path = audio_dir(&dir).join(&recent_owned);

        let (pruned, cleared) = with_blocked_audio(&[&old_path, &recent_path], || {
            let fields = json!({"retention_seconds": 5000, "now_epoch_secs": 10_000});
            let pruned = prune(&dir, fields.as_object().unwrap()).unwrap();
            let cleared = clear(&dir, &Map::new()).unwrap();
            (pruned, cleared)
        });

        // Nothing was retired, because retiring it would orphan its audio.
        assert_eq!(pruned["pruned"], 0);
        assert_eq!(pruned["retained"], 1);
        assert_eq!(pruned["entries"], 2);
        assert_eq!(pruned["removed_audio_bytes"], 0);
        assert_eq!(pruned["audio_removal_failures"][0]["entry_id"], 0);
        assert_eq!(cleared["removed"], 0);
        assert_eq!(cleared["retained"], 2);
        assert_eq!(cleared["entries"], 2);
        assert_eq!(cleared["removed_audio_bytes"], 0);
        assert_eq!(
            cleared["audio_removal_failures"].as_array().unwrap().len(),
            2
        );

        let store = load_store(&dir).unwrap();
        assert_eq!(store.entries.len(), 2);
        assert!(old_path.is_file());
        assert!(recent_path.is_file());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn removal_failures_are_reported_without_hiding_the_success_path() {
        let dir = temp_dir("remove-audio-success");
        append_entries_to(&dir, &[new_entry("Gone", 1000, 1060)]).unwrap();
        let owned = owned_audio_copy(&dir, 0, 48);
        let owned_path = audio_dir(&dir).join(&owned);
        assert!(owned_path.is_file());

        let removed = remove(
            &dir,
            &json!({"action": "remove", "entry_id": 0})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(removed["removed_audio"], true);
        assert_eq!(removed["removed_audio_bytes"], 48);
        assert!(!owned_path.exists());
        assert!(load_store(&dir).unwrap().entries.is_empty());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn appends_gate_retained_audio_by_setting() {
        let dir = temp_dir("append-audio");
        let recording = dir.join("recording.mp3");
        fs::write(&recording, b"audio".repeat(64)).unwrap();

        let entries = [NewSongEntry {
            audio_path: Some(recording.display().to_string()),
            ..new_entry("So What", 100, 200)
        }];

        // Keep audio off: the song lands in the history linked to its
        // recording; the history owns no copy of it.
        let added = append_entries_gated(&dir, &entries, false).unwrap();
        assert_eq!(added, 1);
        let listed = list(&dir, &json!({"limit": 10}).as_object().unwrap().clone()).unwrap();
        assert_eq!(listed["total"], 1);
        let linked = listed["entries"][0]["audio_path"].as_str().unwrap();
        assert_eq!(linked, recording.display().to_string());
        assert!(Path::new(linked).is_absolute());
        assert_eq!(listed["entries"][0]["audio_saved"], false);
        assert!(!audio_dir(&dir)
            .join("000000-test-artist-so-what.mp3")
            .exists());

        // Keep audio on: the history owns a copy; the recording is untouched.
        let added = append_entries_gated(&dir, &entries, true).unwrap();
        assert_eq!(added, 1);
        let listed = list(&dir, &json!({"limit": 10}).as_object().unwrap().clone()).unwrap();
        assert_eq!(listed["total"], 2);
        let newest = &listed["entries"][0];
        assert_eq!(newest["id"], 1);
        assert_eq!(newest["audio_saved"], true);
        let audio_path = newest["audio_path"].as_str().unwrap().to_owned();
        assert!(!Path::new(&audio_path).is_absolute());
        let copy = audio_dir(&dir).join(&audio_path);
        assert!(copy.is_file());
        assert_eq!(newest["audio_bytes"], fs::metadata(&copy).unwrap().len());
        assert!(recording.is_file());

        // Pruning removes the owned copy and leaves the recording alone.
        let pruned = prune(
            &dir,
            &json!({"retention_seconds": 10, "now_epoch_secs": now_epoch_secs() + 1000})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(pruned["pruned"], 2);
        assert!(!copy.exists());
        assert!(recording.is_file());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn export_writes_sorted_filtered_json() {
        let dir = temp_dir("export");
        append_entries_to(
            &dir,
            &[
                new_entry("Alpha", 1000, 1060),
                new_entry("Beta", 2000, 2060),
            ],
        )
        .unwrap();
        let output = dir.join("exports").join("history.json");
        let exported = export(
            &dir,
            &json!({"action": "export", "output": output.display().to_string(), "query": "a"})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(exported["count"], 2);
        let text = fs::read_to_string(&output).unwrap();
        let document: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(document["count"], 2);
        assert_eq!(document["entries"][0]["title"], "Beta");
        let clash = export(
            &dir,
            &json!({"action": "export", "output": output.display().to_string()})
                .as_object()
                .unwrap()
                .clone(),
        );
        assert!(clash.is_err());
        let overwritten = export(
            &dir,
            &json!({"action": "export", "output": output.display().to_string(), "overwrite": true})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(overwritten["count"], 2);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn status_reports_counts_and_settings() {
        let dir = temp_dir("status");
        append_entries_to(&dir, &[new_entry("Statused", 1000, 1060)]).unwrap();
        let reported = status(
            &dir,
            &json!({"action": "status", "retention_seconds": 3600, "keep_audio": true})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(reported["entries"], 1);
        assert_eq!(reported["stations"], 1);
        assert_eq!(reported["retention_seconds"], 3600);
        assert_eq!(reported["keep_audio"], true);
        assert_eq!(reported["oldest_started_epoch_secs"], 1000);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unknown_actions_and_fields_are_refused() {
        let unknown = operation(&json!({"action": "frobnicate"}));
        assert!(unknown.is_err());
        let allowed = allowed_fields_for_action("record").unwrap();
        assert!(allowed.contains(&"title".to_owned()));
        assert!(allowed.contains(&"keep_audio".to_owned()));
        assert!(!allowed.contains(&"query".to_owned()));
        assert!(allowed_fields_for_action("nonsense").is_err());
        // Strict per-action field validation lives in engine_cli; the served
        // request tests cover it end to end. Here the field surface itself is
        // checked so the operation and the validation agree.
        for action in RADIO_SONG_HISTORY_ACTIONS {
            let fields = allowed_fields_for_action(action).unwrap();
            assert!(fields.contains(&"action".to_owned()), "{action}");
            assert!(fields.contains(&"workers".to_owned()), "{action}");
        }
    }

    #[test]
    fn explicit_worker_counts_are_honored() {
        assert_eq!(resolve_workers(Some(1)), 1);
        assert_eq!(resolve_workers(Some(3)), 3);
        assert_eq!(resolve_workers(Some(64)), 64);
        // A count of zero means "use the automatic multicore count" rather
        // than "use no workers".
        assert!(resolve_workers(Some(0)) >= 1);
        assert!(resolve_workers(None) >= 1);
    }

    #[test]
    fn parallel_map_keeps_the_input_order() {
        let items: Vec<u64> = (0..64).collect();
        for workers in [1usize, 2, 3, 8, 64] {
            let doubled = parallel_map(&items, workers, |value| value * 2);
            assert_eq!(
                doubled,
                items.iter().map(|value| value * 2).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn worker_count_does_not_change_the_results() {
        let dir = temp_dir("workers");
        append_entries_to(
            &dir,
            &[
                new_entry("Alpha", 1000, 1060),
                new_entry("Beta", 2000, 2060),
                new_entry("Gamma", 3000, 3060),
            ],
        )
        .unwrap();
        let one = search(
            &dir,
            &json!({"action": "search", "query": "a", "workers": 1})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        let many = search(
            &dir,
            &json!({"action": "search", "query": "a", "workers": 8})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(one["entries"], many["entries"]);
        assert_eq!(one["total"], many["total"]);
        assert_eq!(one["workers"], 1);
        assert_eq!(many["workers"], 8);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn kept_audio_copies_land_in_their_own_files() {
        let dir = temp_dir("keep-audio-batch");
        let recordings = dir.join("recordings");
        fs::create_dir_all(&recordings).unwrap();
        let mut entries = Vec::new();
        for index in 0..4u64 {
            let source = recordings.join(format!("take-{index}.flac"));
            fs::write(&source, format!("audio {index}")).unwrap();
            let mut entry = new_entry(
                &format!("Song {index}"),
                1000 + index * 60,
                1060 + index * 60,
            );
            entry.audio_path = Some(source.display().to_string());
            entries.push(entry);
        }
        append_entries_gated(&dir, &entries, true).unwrap();
        let store = load_store(&dir).unwrap();
        assert_eq!(store.entries.len(), 4);
        let mut names: Vec<String> = Vec::new();
        for entry in &store.entries {
            let name = entry.audio_path.clone().expect("kept audio");
            assert!(!names.contains(&name), "duplicate audio name {name}");
            names.push(name);
            let copy = audio_dir(&dir).join(entry.audio_path.clone().unwrap());
            assert!(copy.is_file(), "{} is missing", copy.display());
        }
        assert_eq!(names.len(), 4);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn list_and_legacy_view_honor_limits_beyond_the_former_ceiling() {
        let dir = temp_dir("uncapped-list");
        let batch: Vec<NewSongEntry> = (0..2002u64)
            .map(|i| new_entry(&format!("Track {i:03}"), 1000 + i * 60, 1060 + i * 60))
            .collect();
        append_entries_to(&dir, &batch).unwrap();

        // Exercise both sides of the old recorder limits (100 and 2000).
        let all = list(
            &dir,
            &json!({"action": "list"}).as_object().unwrap().clone(),
        )
        .unwrap();
        assert_eq!(all["total"], batch.len());
        assert_eq!(all["returned"], batch.len());

        // Passing a limit above 1000 is honored without error or clamping.
        let high = list(
            &dir,
            &json!({"action": "list", "limit": 1500})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
        assert_eq!(high["total"], batch.len());
        assert_eq!(high["returned"], 1500);

        for (limit, expected) in [
            (None, batch.len()),
            (Some(0), batch.len()),
            (Some(2001), 2001),
            (Some(1), 1),
        ] {
            let (total, entries) = legacy_history_view(&dir, limit).unwrap();
            assert_eq!(total, batch.len());
            assert_eq!(entries.len(), expected);
            assert_eq!(entries[0].title, batch.last().unwrap().title);
        }
        assert_eq!(entry_count(&dir).unwrap(), batch.len());

        // Long alphanumeric extensions are preserved without an 8-char cap.
        assert_eq!(
            audio_extension(Path::new("/tmp/recording.longaudioext")),
            "longaudioext"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn legacy_radio_history_migrates_and_stays_cleared_after_clear() {
        let dir = temp_dir("legacy-migrate");
        fs::write(
            dir.join(LEGACY_HISTORY_FILE),
            serde_json::to_string_pretty(&json!({
                "entries": [{
                    "recorded_utc": "2026-01-01T00:00:00Z",
                    "station_name": "Legacy Jazz",
                    "stream_url": "http://legacy.example/jazz",
                    "title": "Autumn Leaves",
                    "artist": "Cannonball Adderley",
                    "path": "/tmp/legacy.flac",
                    "format": "flac",
                    "bytes": 4096,
                    "wishlist_matched": true
                }]
            }))
            .unwrap(),
        )
        .unwrap();

        let listed = list(
            &dir,
            &json!({"action": "list"}).as_object().unwrap().clone(),
        )
        .unwrap();
        assert_eq!(listed["total"], 1);
        assert_eq!(listed["entries"][0]["title"], "Autumn Leaves");
        assert_eq!(listed["entries"][0]["audio_saved"], false);

        let (legacy_total, legacy_entries) = legacy_history_view(&dir, None).unwrap();
        assert_eq!(legacy_total, 1);
        assert_eq!(legacy_entries[0].title, "Autumn Leaves");
        assert_eq!(legacy_entries[0].format, "flac");

        let cleared = clear(
            &dir,
            &json!({"action": "clear"}).as_object().unwrap().clone(),
        )
        .unwrap();
        assert_eq!(cleared["removed"], 1);
        assert_eq!(entry_count(&dir).unwrap(), 0);
        let (after_total, after_entries) = legacy_history_view(&dir, None).unwrap();
        assert_eq!(after_total, 0);
        assert!(after_entries.is_empty());
        fs::remove_dir_all(&dir).ok();
    }
}
