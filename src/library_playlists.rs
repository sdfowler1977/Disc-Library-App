//! Local anonymous playlists for the built-in library player.
//!
//! A playlist is an ordered list of local media paths. It carries no titles,
//! artwork or catalogue identity: the items are the paths themselves, which
//! is what keeps the list anonymous and what lets the same list travel as a
//! standard M3U8 file with relative paths. Playback runs over the built-in
//! player in sequential, shuffle, repeat-one and repeat-all orders; an item
//! whose file has vanished is reported as a scoped error and playback
//! continues with the next available item.
//!
//! The store is a single JSON document under the application data directory
//! so the CLI, the RPC server and the native GUI share one truth.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// The operation name this module answers to on the CLI, RPC and GUI surfaces.
pub const OPERATION: &str = "library_playlists";
/// The file the playlist store is persisted to, inside the data directory.
pub const STORE_FILE: &str = "library_playlists.json";
/// Every action the operation accepts.
pub const ACTIONS: [&str; 16] = [
    "status",
    "create",
    "rename",
    "delete",
    "duplicate",
    "move_playlist",
    "add_item",
    "remove_item",
    "move_item",
    "import",
    "export",
    "play",
    "next",
    "previous",
    "stop",
    "set_mode",
];
/// Every playback order the operation accepts.
pub const MODES: [&str; 4] = ["sequential", "shuffle", "repeat_one", "repeat_all"];
/// The playback order applied to a playlist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Sequential,
    Shuffle,
    RepeatOne,
    RepeatAll,
}

impl Mode {
    /// Reads a mode from its wire spelling.
    pub fn parse(text: &str) -> Result<Mode, String> {
        match text.trim() {
            "sequential" => Ok(Mode::Sequential),
            "shuffle" => Ok(Mode::Shuffle),
            "repeat_one" => Ok(Mode::RepeatOne),
            "repeat_all" => Ok(Mode::RepeatAll),
            other => Err(format!(
                "unknown playback mode {other:?}; the modes are {}",
                MODES.join(", ")
            )),
        }
    }

    /// The wire spelling of a mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Sequential => "sequential",
            Mode::Shuffle => "shuffle",
            Mode::RepeatOne => "repeat_one",
            Mode::RepeatAll => "repeat_all",
        }
    }
}

/// One stored playlist. Items are paths; the list carries no other identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Playlist {
    pub id: String,
    pub name: String,
    pub items: Vec<String>,
    pub created_ms: i64,
    pub updated_ms: i64,
}

/// A missing item reported as a scoped error while playback continues.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MissingItem {
    pub index: usize,
    pub path: String,
    pub reason: String,
}

impl MissingItem {
    fn to_json(&self) -> Value {
        json!({"index": self.index, "path": self.path, "reason": self.reason})
    }
}

/// The live playback session over one playlist.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Session {
    pub playlist_id: String,
    pub mode: Mode,
    /// Playback order over playlist item indexes.
    pub order: Vec<usize>,
    /// Position inside `order`.
    pub cursor: usize,
    /// Scoped errors collected while advancing.
    pub missing: Vec<MissingItem>,
    #[serde(default)]
    pub exhausted: bool,
}

/// The persisted playlist store.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Store {
    pub version: u32,
    pub playlists: Vec<Playlist>,
    pub active: Option<Session>,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or_default()
}

/// The data directory the store lives in, honouring `DISC_LIBRARY_DATA`.
pub fn store_path() -> PathBuf {
    if let Ok(dir) = std::env::var("DISC_LIBRARY_DATA") {
        let dir = dir.trim();
        if !dir.is_empty() {
            return Path::new(dir).join(STORE_FILE);
        }
    }
    crate::overrides::default_data_dir().join(STORE_FILE)
}

/// Lexically normalises an absolute path without touching the file system.
fn normalize_absolute(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        use std::path::Component::*;
        match component {
            Prefix(_) | RootDir => out.push(component.as_os_str()),
            CurDir => {}
            ParentDir => {
                out.pop();
            }
            Normal(c) => out.push(c),
        }
    }
    out
}

/// Resolves an M3U8 URI against the directory the playlist file lives in.
///
/// The result is spelled the way the platform spells a path, so a caller that
/// hands in a native path gets that same path back rather than a rewritten
/// one with foreign separators.
fn resolve_uri(uri: &str, base: Option<&Path>) -> String {
    let uri = uri.trim();
    if uri.contains("://") {
        return uri.to_string();
    }
    let candidate = Path::new(uri);
    let absolute = if candidate.is_absolute() {
        normalize_absolute(candidate)
    } else {
        let joined = base.unwrap_or(Path::new(".")).join(candidate);
        normalize_absolute(&std::path::absolute(&joined).unwrap_or(joined))
    };
    absolute.to_string_lossy().to_string()
}

/// Compares two paths the way the platform reads them: the separator is
/// interchangeable and Windows ignores case. A remote URI is compared as it
/// stands, because it names a stream rather than a file on disk.
fn same_path(left: &str, right: &str) -> bool {
    if left.contains("://") || right.contains("://") {
        return left == right;
    }
    let left: Vec<String> = Path::new(left)
        .components()
        .map(|component| comparable_component(component.as_os_str()))
        .collect();
    let right: Vec<String> = Path::new(right)
        .components()
        .map(|component| comparable_component(component.as_os_str()))
        .collect();
    left == right
}

/// Renders one path component in the spelling the platform compares by.
fn comparable_component(text: &std::ffi::OsStr) -> String {
    let text = text.to_string_lossy();
    if cfg!(windows) {
        text.to_lowercase()
    } else {
        text.into_owned()
    }
}

/// Renders a path for an M3U8 document, where the separator is a forward
/// slash on every platform. A Linux file name may carry a backslash of its
/// own, so only Windows rewrites the separator.
fn m3u8_path_text(path: &Path) -> String {
    let text = path.to_string_lossy();
    if cfg!(windows) {
        text.replace('\\', "/")
    } else {
        text.into_owned()
    }
}

/// Parses M3U8 text into resolved item paths.
///
/// `#EXTM3U`, `#EXTINF` and comment lines are skipped; every other line is a
/// URI. Relative URIs resolve against `base`, the directory the playlist file
/// was read from, so an imported playlist keeps working when it travels with
/// its media.
pub fn parse_m3u8(text: &str, base: Option<&Path>) -> Result<Vec<String>, String> {
    let mut items = Vec::new();
    for (number, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.chars().any(|c| c.is_control()) {
            return Err(format!(
                "m3u8 line {} carries a control character",
                number + 1
            ));
        }
        items.push(resolve_uri(line, base));
    }
    Ok(items)
}

/// Writes items as a standard M3U8 document.
///
/// An item that lives under the directory the playlist is written to is
/// recorded with a relative path, so the file travels with its media; every
/// other item keeps its absolute path.
pub fn write_m3u8(items: &[String], output: &Path) -> Result<Value, String> {
    let absolute = std::path::absolute(output).map_err(|e| e.to_string())?;
    let base = absolute.parent().ok_or("An output file is required")?;
    if let Ok(target) = fs::canonicalize(output) {
        let store = store_path();
        let protected = [store.clone(), store.with_extension("lock")];
        if protected
            .iter()
            .map(PathBuf::as_path)
            .chain(items.iter().map(Path::new))
            .any(|path| fs::canonicalize(path).is_ok_and(|p| p == target))
        {
            return Err(
                "The M3U8 output would overwrite the playlist store or a media item".into(),
            );
        }
    }
    let mut body = String::from("#EXTM3U\n");
    let mut relative = 0usize;
    for item in items {
        let displayed = match Path::new(item).strip_prefix(base) {
            Ok(rel) if !rel.as_os_str().is_empty() => {
                relative += 1;
                let name = m3u8_path_text(rel);
                if name.starts_with('#') || name.starts_with(' ') {
                    format!("./{name}")
                } else {
                    name
                }
            }
            _ => m3u8_path_text(Path::new(item)),
        };
        let title = Path::new(item)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| item.clone());
        body.push_str(&format!("#EXTINF:-1,{title}\n{displayed}\n"));
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() && !parent.is_dir() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    // Publish only after the whole document has been written. Replacing the
    // directory entry also avoids truncating media via an existing hard link.
    let tmp = base.join(format!(
        ".playlist-{}-{}.tmp",
        std::process::id(),
        default_seed()
    ));
    let mut file =
        fs::File::create_new(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    let written =
        std::io::Write::write_all(&mut file, body.as_bytes()).and_then(|_| file.sync_all());
    drop(file);
    if let Err(e) = written.and_then(|_| fs::rename(&tmp, output)) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("cannot write {}: {e}", output.display()));
    }
    Ok(json!({
        "output": output.to_string_lossy(),
        "items": items.len(),
        "relative": relative,
        "absolute": items.len() - relative,
    }))
}

/// A small deterministic PRNG used to shuffle without pulling in a dependency.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, limit: usize) -> usize {
        if limit == 0 {
            return 0;
        }
        (self.next_u64() % limit as u64) as usize
    }
}

/// Fisher-Yates shuffle over `0..len` with the supplied seed.
pub fn shuffled_order(len: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    let mut rng = Rng::new(seed);
    for i in (1..order.len()).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
    order
}

fn default_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    nanos ^ (std::process::id() as u64) << 32
}

/// Reads the store, reporting a clear error when the document is unreadable.
pub fn load_store() -> Result<Store, String> {
    let path = store_path();
    if !path.exists() {
        return Ok(Store {
            version: 1,
            playlists: Vec::new(),
            active: None,
        });
    }
    let text =
        fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("{} is not a valid playlist store: {e}", path.display()))
}

/// Writes the store atomically so a crash cannot leave a half document.
pub fn save_store(store: &Store) -> Result<(), String> {
    let path = store_path();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.is_dir() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    let text = serde_json::to_string_pretty(store)
        .map_err(|e| format!("cannot encode the playlist store: {e}"))?;
    let temporary = path.with_extension("json.tmp");
    fs::write(&temporary, text)
        .map_err(|e| format!("cannot write {}: {e}", temporary.display()))?;
    fs::rename(&temporary, &path)
        .map_err(|e| format!("cannot move {} into place: {e}", path.display()))?;
    Ok(())
}

fn next_playlist_id(store: &Store) -> String {
    let mut highest = 0u64;
    for playlist in &store.playlists {
        if let Some(number) = playlist
            .id
            .strip_prefix("pl-")
            .and_then(|n| n.parse::<u64>().ok())
        {
            highest = highest.max(number);
        }
    }
    format!("pl-{}", highest + 1)
}

fn find_playlist(store: &Store, name: &str) -> Result<usize, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("A playlist name is required".into());
    }
    store
        .playlists
        .iter()
        .position(|p| p.name == name)
        .ok_or_else(|| format!("no playlist named {name:?}"))
}

fn require_name(text: Option<&Value>) -> Result<String, String> {
    let name = text
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("A playlist name is required")?;
    Ok(name.to_string())
}

fn read_index(value: Option<&Value>, limit: usize, what: &str) -> Result<usize, String> {
    let number = value
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("A {what} index is required"))?;
    if number as usize >= limit {
        return Err(format!("The {what} index {number} is outside the playlist"));
    }
    Ok(number as usize)
}

fn item_exists(item: &str) -> Result<(), String> {
    if item.contains("://") {
        return Err("a remote URI is not a local file".into());
    }
    match fs::metadata(item) {
        Ok(metadata) if metadata.is_file() => Ok(()),
        Ok(_) => Err("the path is not a file".into()),
        Err(_) => Err("the file is missing".into()),
    }
}

/// Builds the playback order for a mode over a playlist.
fn build_order(mode: Mode, len: usize, seed: Option<u64>) -> Vec<usize> {
    match mode {
        Mode::Sequential | Mode::RepeatAll | Mode::RepeatOne => (0..len).collect(),
        Mode::Shuffle => shuffled_order(len, seed.unwrap_or_else(default_seed)),
    }
}

/// Where a session lands when it steps in one direction.
enum Step {
    Found(usize),
    Exhausted,
}

fn next_position(cursor: usize, limit: usize, mode: Mode, forward: bool) -> Step {
    if limit == 0 {
        return Step::Exhausted;
    }
    if forward {
        let next = cursor + 1;
        if next < limit {
            Step::Found(next)
        } else if mode == Mode::RepeatAll {
            Step::Found(0)
        } else {
            Step::Exhausted
        }
    } else if cursor == 0 {
        if mode == Mode::RepeatAll {
            Step::Found(limit - 1)
        } else {
            Step::Exhausted
        }
    } else {
        Step::Found(cursor - 1)
    }
}

/// Open the selected position or step once. Inspect each candidate at most
/// once, even if the entire repeating list has disappeared.
fn advance(store: &mut Store, forward: bool, include_current: bool) -> Result<Value, String> {
    let session = store
        .active
        .as_mut()
        .ok_or("no playlist is playing; use action play first")?;
    let position = store
        .playlists
        .iter()
        .position(|p| p.id == session.playlist_id)
        .ok_or("The playing playlist vanished")?;
    let items = &store.playlists[position].items;
    let limit = session.order.len();
    let mut candidate = session.cursor;
    let mut reported: std::collections::HashSet<_> =
        session.missing.iter().map(|m| m.index).collect();
    session.exhausted = true;
    for step in 0..limit {
        if step != 0 || !(include_current || (session.mode == Mode::RepeatOne && forward)) {
            let Step::Found(next) = next_position(candidate, limit, session.mode, forward) else {
                break;
            };
            candidate = next;
        }
        let index = *session
            .order
            .get(candidate)
            .ok_or("Invalid playlist position")?;
        let path = items.get(index).ok_or("Invalid playlist item index")?;
        match item_exists(path) {
            Ok(()) => {
                session.cursor = candidate;
                session.exhausted = false;
                break;
            }
            Err(reason) => {
                if reported.insert(index) {
                    session.missing.push(MissingItem {
                        index,
                        path: path.clone(),
                        reason,
                    });
                }
            }
        }
    }
    current_item(store, position, store.active.as_ref().unwrap())
}

fn current_item(store: &Store, position: usize, session: &Session) -> Result<Value, String> {
    let playlist = &store.playlists[position];
    let index = session
        .order
        .get(session.cursor)
        .copied()
        .unwrap_or_default();
    let path = playlist.items.get(index).cloned().unwrap_or_default();
    let available = !session.exhausted && !path.is_empty() && item_exists(&path).is_ok();
    Ok(json!({
        "action": "current",
        "playlist": playlist.name,
        "playlist_id": playlist.id,
        "mode": session.mode.as_str(),
        "item": if available {
            json!({"index": index, "position": index + 1, "total": playlist.items.len(), "path": path})
        } else {
            Value::Null
        },
        "skipped": session.missing.iter().map(MissingItem::to_json).collect::<Vec<_>>(),
        "exhausted": !available,
    }))
}

fn playlist_json(playlist: &Playlist, active: Option<&Session>) -> Value {
    let playing = active
        .map(|s| s.playlist_id == playlist.id)
        .unwrap_or(false);
    json!({
        "id": playlist.id,
        "name": playlist.name,
        "items": playlist.items,
        "item_count": playlist.items.len(),
        "created_ms": playlist.created_ms,
        "updated_ms": playlist.updated_ms,
        "playing": playing,
    })
}

fn status_json(store: &Store, name: Option<&str>) -> Value {
    let playlists: Vec<Value> = match name {
        Some(wanted) => store
            .playlists
            .iter()
            .filter(|p| p.name == wanted)
            .map(|p| playlist_json(p, store.active.as_ref()))
            .collect(),
        None => store
            .playlists
            .iter()
            .map(|p| playlist_json(p, store.active.as_ref()))
            .collect(),
    };
    let active = store.active.as_ref().and_then(|session| {
        let at = store
            .playlists
            .iter()
            .position(|p| p.id == session.playlist_id)?;
        let playlist = &store.playlists[at];
        // The GUI adopts an outside session through this status, so the item
        // the session currently rests on travels with it.
        let item = current_item(store, at, session)
            .ok()
            .and_then(|value| value.get("item").cloned())
            .unwrap_or(Value::Null);
        Some(json!({
            "playlist": playlist.name,
            "playlist_id": playlist.id,
            "mode": session.mode.as_str(),
            "exhausted": session.exhausted,
            "position": session.order.get(session.cursor).copied().map(|i| i + 1),
            "total": playlist.items.len(),
            "missing": session.missing.iter().map(MissingItem::to_json).collect::<Vec<_>>(),
            "item": item,
        }))
    });
    json!({
        "action": "status",
        "store": store_path().to_string_lossy(),
        "playlists": playlists,
        "active": active,
    })
}

/// The fields one action accepts, shared by the strict validator and the GUI.
pub fn allowed_fields_for_action(action: &str) -> Result<Vec<&'static str>, String> {
    let mut fields: Vec<&'static str> = match action {
        "status" => vec!["action", "name"],
        "create" => vec!["action", "name"],
        "rename" => vec!["action", "name", "new_name"],
        "delete" => vec!["action", "name"],
        "move_playlist" => vec!["action", "name", "to"],
        "duplicate" => vec!["action", "name", "new_name"],
        "add_item" => vec!["action", "name", "path", "items"],
        "remove_item" => vec!["action", "name", "path", "index"],
        "move_item" => vec!["action", "name", "path", "index", "from", "to"],
        "import" => vec!["action", "name", "file"],
        "export" => vec!["action", "name", "output"],
        "play" => vec!["action", "name", "mode", "index", "seed"],
        // A step walks inside the order the session already holds; set_mode
        // is the only way to change the order while a list is playing, so a
        // step never carries a mode of its own.
        "next" | "previous" => vec!["action"],
        "stop" => vec!["action"],
        "set_mode" => vec!["action", "mode", "seed"],
        other => {
            return Err(format!(
                "unknown action {other:?}; the actions are {}",
                ACTIONS.join(", ")
            ))
        }
    };
    fields.push("action");
    fields.sort_unstable();
    fields.dedup();
    Ok(fields)
}

fn text_field<'a>(fields: &'a Map<String, Value>, key: &str) -> Result<&'a str, String> {
    fields
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("The {key} field is required"))
}

fn seed_field(fields: &Map<String, Value>) -> Result<Option<u64>, String> {
    match fields.get("seed") {
        None => Ok(None),
        Some(value) => match value.as_u64() {
            Some(seed) => Ok(Some(seed)),
            None => Err("The seed field must be a whole number".into()),
        },
    }
}

/// Collects the paths an `add_item` request carries.
fn requested_items(fields: &Map<String, Value>) -> Result<Vec<String>, String> {
    let mut items = Vec::new();
    if let Some(path) = fields.get("path").and_then(Value::as_str) {
        let path = path.trim();
        if !path.is_empty() {
            items.push(path.to_string());
        }
    }
    if let Some(list) = fields.get("items").and_then(Value::as_array) {
        for entry in list {
            let path = match entry {
                Value::String(text) => text.trim().to_string(),
                Value::Object(object) => object
                    .get("path")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .ok_or("Every entry of items carries a path")?,
                other => return Err(format!("An items entry must be text or an object: {other}")),
            };
            items.push(path);
        }
    }
    if items.is_empty() {
        return Err("An add_item request carries a path or items".into());
    }
    if items
        .iter()
        .any(|item| item.is_empty() || item.chars().any(char::is_control))
    {
        return Err("Every item needs a nonempty, single-line path".into());
    }
    Ok(items)
}

fn append_items(store: &mut Store, at: usize, items: &[String]) {
    let playlist = &mut store.playlists[at];
    let start = playlist.items.len();
    playlist.items.extend_from_slice(items);
    playlist.updated_ms = now_ms();
    if let Some(session) = store
        .active
        .as_mut()
        .filter(|s| s.playlist_id == playlist.id)
    {
        session.order.extend(start..playlist.items.len());
        if session.mode == Mode::Shuffle {
            let remaining = session.cursor.saturating_add(1).min(session.order.len());
            let tail = &mut session.order[remaining..];
            let mut rng = Rng::new(default_seed());
            for i in (1..tail.len()).rev() {
                tail.swap(i, rng.below(i + 1));
            }
        }
    }
}

/// Runs one playlist operation over an already-validated request.
pub fn operation(input: &Value) -> Result<Value, String> {
    let fields = input
        .as_object()
        .ok_or("The playlist request must be a JSON object")?
        .clone();
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("status");
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "unknown action {action:?}; the actions are {}",
            ACTIONS.join(", ")
        ));
    }
    let allowed = allowed_fields_for_action(action)?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "Unknown library_playlists field {key:?} for action {action}"
            ));
        }
    }
    // Serialize the complete read/modify/rename across UI, CLI and RPC.
    // The lock lives on a stable file because the store itself is replaced.
    let _writer = if action == "status" {
        None
    } else {
        let path = store_path().with_extension("lock");
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        lock.lock()
            .map_err(|e| format!("Cannot lock {}: {e}", path.display()))?;
        Some(lock)
    };
    let mut store = load_store()?;
    let result = match action {
        "status" => {
            let name = fields
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            status_json(&store, name)
        }
        "create" => {
            let name = require_name(fields.get("name"))?;
            if store.playlists.iter().any(|p| p.name == name) {
                return Err(format!("A playlist named {name:?} already exists"));
            }
            let id = next_playlist_id(&store);
            let now = now_ms();
            store.playlists.push(Playlist {
                id: id.clone(),
                name: name.clone(),
                items: Vec::new(),
                created_ms: now,
                updated_ms: now,
            });
            save_store(&store)?;
            json!({
                "action": "create",
                "playlist": {"id": id, "name": name, "item_count": 0},
            })
        }
        "rename" => {
            let name = require_name(fields.get("name"))?;
            let new_name = require_name(fields.get("new_name"))?;
            let at = find_playlist(&store, &name)?;
            if store.playlists.iter().any(|p| p.name == new_name) {
                return Err(format!("A playlist named {new_name:?} already exists"));
            }
            store.playlists[at].name = new_name.clone();
            store.playlists[at].updated_ms = now_ms();
            save_store(&store)?;
            json!({
                "action": "rename",
                "playlist": {"id": store.playlists[at].id.clone(), "name": new_name},
            })
        }
        "delete" => {
            let name = require_name(fields.get("name"))?;
            let at = find_playlist(&store, &name)?;
            let id = store.playlists[at].id.clone();
            store.playlists.remove(at);
            if store
                .active
                .as_ref()
                .is_some_and(|session| session.playlist_id == id)
            {
                store.active = None;
            }
            save_store(&store)?;
            json!({"action": "delete", "playlist_id": id, "name": name})
        }
        "move_playlist" => {
            let name = require_name(fields.get("name"))?;
            let from = find_playlist(&store, &name)?;
            let to = read_index(fields.get("to"), store.playlists.len(), "destination")?;
            let playlist = store.playlists.remove(from);
            store.playlists.insert(to, playlist);
            save_store(&store)?;
            json!({"action": action, "playlist": name, "from": from, "to": to})
        }
        "duplicate" => {
            let name = require_name(fields.get("name"))?;
            let at = find_playlist(&store, &name)?;
            let new_name = fields
                .get("new_name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("{name} copy"));
            if store.playlists.iter().any(|p| p.name == new_name) {
                return Err(format!("A playlist named {new_name:?} already exists"));
            }
            let id = next_playlist_id(&store);
            let now = now_ms();
            let items = store.playlists[at].items.clone();
            let item_count = items.len();
            store.playlists.push(Playlist {
                id: id.clone(),
                name: new_name.clone(),
                items,
                created_ms: now,
                updated_ms: now,
            });
            save_store(&store)?;
            json!({
                "action": "duplicate",
                "playlist": {"id": id, "name": new_name, "item_count": item_count},
            })
        }
        "add_item" => {
            let name = require_name(fields.get("name"))?;
            let items = requested_items(&fields)?;
            let at = find_playlist(&store, &name)?;
            let added: Vec<_> = items.iter().map(|item| resolve_uri(item, None)).collect();
            append_items(&mut store, at, &added);
            save_store(&store)?;
            json!({
                "action": "add_item",
                "playlist": store.playlists[at].name.clone(),
                "added": added,
                "item_count": store.playlists[at].items.len(),
            })
        }
        "remove_item" => {
            let name = require_name(fields.get("name"))?;
            let at = find_playlist(&store, &name)?;
            let index = match fields.get("path").and_then(Value::as_str) {
                Some(path) => {
                    let path = path.trim();
                    let resolved = resolve_uri(path, None);
                    store.playlists[at]
                        .items
                        .iter()
                        .position(|item| same_path(item, &resolved))
                        .ok_or_else(|| format!("The playlist does not carry {path:?}"))?
                }
                None => read_index(fields.get("index"), store.playlists[at].items.len(), "item")?,
            };
            let removed = store.playlists[at].items.remove(index);
            store.playlists[at].updated_ms = now_ms();
            if let Some(session) = store.active.as_mut() {
                if session.playlist_id == store.playlists[at].id {
                    if session
                        .order
                        .iter()
                        .position(|&i| i == index)
                        .is_some_and(|i| i < session.cursor)
                    {
                        session.cursor -= 1;
                    }
                    session.order = session
                        .order
                        .iter()
                        .filter(|&&i| i != index)
                        .map(|&i| if i > index { i - 1 } else { i })
                        .collect();
                    session.cursor = session.cursor.min(session.order.len().saturating_sub(1));
                    session.missing.retain(|missing| missing.index != index);
                    for missing in &mut session.missing {
                        if missing.index > index {
                            missing.index -= 1;
                        }
                    }
                }
            }
            save_store(&store)?;
            json!({
                "action": "remove_item",
                "playlist": store.playlists[at].name.clone(),
                "removed": removed,
                "item_count": store.playlists[at].items.len(),
            })
        }
        "move_item" => {
            let name = require_name(fields.get("name"))?;
            let at = find_playlist(&store, &name)?;
            let len = store.playlists[at].items.len();
            let from = match fields.get("path").and_then(Value::as_str) {
                Some(path) => {
                    let resolved = resolve_uri(path.trim(), None);
                    store.playlists[at]
                        .items
                        .iter()
                        .position(|item| same_path(item, &resolved))
                        .ok_or_else(|| format!("The playlist does not carry {:?}", path.trim()))?
                }
                None => read_index(fields.get("from").or(fields.get("index")), len, "from")?,
            };
            let to = read_index(fields.get("to"), len, "to")?;
            let item = store.playlists[at].items.remove(from);
            store.playlists[at].items.insert(to, item);
            store.playlists[at].updated_ms = now_ms();
            if let Some(session) = store.active.as_mut() {
                if session.playlist_id == store.playlists[at].id {
                    let remap = |i: usize| {
                        if i == from {
                            to
                        } else if from < i && i <= to {
                            i - 1
                        } else if to <= i && i < from {
                            i + 1
                        } else {
                            i
                        }
                    };
                    if session.mode == Mode::Shuffle {
                        for i in &mut session.order {
                            *i = remap(*i);
                        }
                    } else {
                        session.cursor = remap(session.cursor);
                    }
                    for missing in &mut session.missing {
                        missing.index = remap(missing.index);
                    }
                }
            }
            save_store(&store)?;
            json!({
                "action": "move_item",
                "playlist": store.playlists[at].name.clone(),
                "from": from,
                "to": to,
                "items": store.playlists[at].items,
            })
        }
        "import" => {
            let name = require_name(fields.get("name"))?;
            let file = text_field(&fields, "file")?;
            let file = Path::new(file);
            let text = fs::read_to_string(file)
                .map_err(|e| format!("cannot read {}: {e}", file.display()))?;
            let base = file.parent().map(|p| p.to_path_buf());
            let items = parse_m3u8(&text, base.as_deref())?;
            let at = find_playlist(&store, &name)?;
            let added = items.len();
            append_items(&mut store, at, &items);
            save_store(&store)?;
            json!({
                "action": "import",
                "playlist": store.playlists[at].name.clone(),
                "file": file.to_string_lossy(),
                "added": added,
                "item_count": store.playlists[at].items.len(),
            })
        }
        "export" => {
            let name = require_name(fields.get("name"))?;
            let at = find_playlist(&store, &name)?;
            let output = Path::new(text_field(&fields, "output")?);
            let report = write_m3u8(&store.playlists[at].items, output)?;
            json!({
                "action": "export",
                "playlist": store.playlists[at].name.clone(),
                "item_count": store.playlists[at].items.len(),
                "export": report,
            })
        }
        "play" => {
            let name = require_name(fields.get("name"))?;
            let at = find_playlist(&store, &name)?;
            let mode = fields
                .get("mode")
                .and_then(Value::as_str)
                .map(Mode::parse)
                .transpose()?
                .unwrap_or_else(|| {
                    store
                        .active
                        .as_ref()
                        .map(|s| s.mode)
                        .unwrap_or(Mode::Sequential)
                });
            let start = match fields.get("index") {
                Some(value) => Some(read_index(
                    Some(value),
                    store.playlists[at].items.len(),
                    "start",
                )?),
                None => None,
            };
            let len = store.playlists[at].items.len();
            let mut order = build_order(mode, len, seed_field(&fields)?);
            let mut cursor = start
                .and_then(|item| order.iter().position(|&i| i == item))
                .unwrap_or(0);
            if mode == Mode::Shuffle && !order.is_empty() {
                order.rotate_left(cursor);
                cursor = 0;
            }
            store.active = Some(Session {
                playlist_id: store.playlists[at].id.clone(),
                mode,
                order,
                cursor,
                missing: Vec::new(),
                exhausted: false,
            });
            let mut value = advance(&mut store, true, true)?;
            value["action"] = json!("play");
            save_store(&store)?;
            value
        }
        "next" | "previous" => {
            let forward = action == "next";
            let mut value = advance(&mut store, forward, false)?;
            value["action"] = json!(action);
            save_store(&store)?;
            value
        }
        "stop" => {
            store.active = None;
            save_store(&store)?;
            json!({"action": "stop", "stopped": true})
        }
        "set_mode" => {
            let mode = fields
                .get("mode")
                .and_then(Value::as_str)
                .map(Mode::parse)
                .transpose()?
                .ok_or("The set_mode action carries a mode")?;
            let seed = seed_field(&fields)?;
            let (held, len) = {
                let session = store
                    .active
                    .as_ref()
                    .ok_or("no playlist is playing; use action play first")?;
                let held = session
                    .order
                    .get(session.cursor)
                    .copied()
                    .unwrap_or_default();
                let len = store
                    .playlists
                    .iter()
                    .find(|p| p.id == session.playlist_id)
                    .map(|p| p.items.len())
                    .unwrap_or(0);
                (held, len)
            };
            {
                let session = store.active.as_mut().unwrap();
                session.mode = mode;
                session.order = build_order(mode, len, seed);
                session.cursor = session.order.iter().position(|&i| i == held).unwrap_or(0);
                if mode == Mode::Shuffle && !session.order.is_empty() {
                    session.order.rotate_left(session.cursor);
                    session.cursor = 0;
                }
            }
            save_store(&store)?;
            let mut value = match store.active.as_ref().and_then(|session| {
                store
                    .playlists
                    .iter()
                    .position(|p| p.id == session.playlist_id)
                    .map(|position| current_item(&store, position, session))
            }) {
                Some(Ok(value)) => value,
                Some(Err(e)) => return Err(e),
                None => json!({"action": "set_mode", "mode": mode.as_str()}),
            };
            value["action"] = json!("set_mode");
            value
        }
        other => return Err(format!("unknown action {other:?}")),
    };
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_store<T>(name: &str, body: impl FnOnce(&Path) -> T) -> T {
        // The lib test process runs tests in parallel; the environment lock
        // keeps one test's DISC_LIBRARY_DATA from leaking into another's
        // store, exactly as the other store-backed modules take it.
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new(&format!("playlists-{name}"));
        body(&dir.path)
    }

    fn media_file(dir: &Path, name: &str) -> String {
        let path = dir.join(name);
        write_media(&path);
        path.to_string_lossy().to_string()
    }

    fn write_media(path: &Path) {
        use crate::media_pipeline::{mp4::Mp4Writer, types::MediaTags};
        let mut writer = Mp4Writer::create(path, 16, 16, 24, &MediaTags::default(), &[]).unwrap();
        writer.set_brand(crate::media_pipeline::mp4::Mp4Brand::QuickTime);
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        writer
            .write_video_sample(&vec![255; 16 * 16 * 8], true)
            .unwrap();
        writer.finish().unwrap();
    }

    #[test]
    fn empty_and_missing_repeats_terminate_and_continue_when_possible() {
        with_store("empty", |dir| {
            operation(&json!({"action":"create","name":"Loop"})).unwrap();
            for mode in MODES {
                let result =
                    operation(&json!({"action":"play","name":"Loop","mode":mode})).unwrap();
                assert_eq!(result["exhausted"], true);
                assert!(result["item"].is_null());
            }
            let first = media_file(dir, "first.mp4");
            let second = media_file(dir, "second.mp4");
            operation(&json!({"action":"add_item","name":"Loop","items":[first,second]})).unwrap();
            operation(&json!({"action":"play","name":"Loop","mode":"repeat_one"})).unwrap();
            fs::remove_file(&first).unwrap();
            let next = operation(&json!({"action":"next"})).unwrap();
            assert_eq!(next["item"]["path"], second);
            assert_eq!(next["skipped"][0]["path"], first);
            fs::remove_file(&second).unwrap();
            let end =
                operation(&json!({"action":"play","name":"Loop","mode":"repeat_all"})).unwrap();
            assert_eq!(end["skipped"].as_array().unwrap().len(), 2);
            assert_eq!(
                operation(&json!({"action":"next"})).unwrap()["skipped"],
                end["skipped"]
            );
            assert_eq!(operation(&json!({})).unwrap()["active"]["exhausted"], true);
        });
    }

    #[test]
    fn edits_keep_the_current_item_and_the_new_sequential_order() {
        with_store("edits", |dir| {
            let items: Vec<_> = ["first.mp4", "second.mp4", "last.mp4"]
                .map(|n| media_file(dir, n))
                .into();
            for name in ["One", "Two"] {
                operation(&json!({"action":"create","name":name})).unwrap();
            }
            operation(&json!({"action":"add_item","name":"One","items":items})).unwrap();
            operation(&json!({"action":"play","name":"One","index":1})).unwrap();
            operation(&json!({"action":"move_playlist","name":"One","to":1})).unwrap();
            operation(&json!({"action":"move_item","name":"One","index":2,"to":0})).unwrap();
            operation(&json!({"action":"remove_item","name":"One","index":1})).unwrap();
            let status = operation(&json!({})).unwrap();
            assert_eq!(status["playlists"][1]["name"], "One");
            assert_eq!(status["active"]["item"]["path"], items[1]);
            assert_eq!(
                operation(&json!({"action":"previous"})).unwrap()["item"]["path"],
                items[2]
            );
            assert!(operation(&json!({"action":"move_playlist","name":"One","to":2})).is_err());
        });
    }

    #[test]
    fn imports_parent_paths_and_preserves_hash_names_and_long_entries() {
        with_store("paths", |dir| {
            let item = media_file(dir, "#one.mp4");
            let list = dir.join("export.m3u8");
            write_m3u8(std::slice::from_ref(&item), &list).unwrap();
            let text = fs::read_to_string(list).unwrap();
            assert_eq!(parse_m3u8(&text, Some(dir)).unwrap(), [item.clone()]);
            assert_eq!(
                parse_m3u8(
                    "\u{feff}#EXTM3U\r\n../#one.mp4\r\n",
                    Some(&dir.join("child"))
                )
                .unwrap(),
                [item]
            );
            assert!(parse_m3u8(&"x".repeat(4097), Some(dir)).is_ok());
        });
    }

    #[test]
    fn export_refuses_a_media_or_store_destination_without_modifying_either() {
        with_store("protected", |dir| {
            let path = media_file(dir, "clip.mp4");
            let before = fs::read(&path).unwrap();
            operation(&json!({"action":"create","name":"List"})).unwrap();
            operation(&json!({"action":"add_item","name":"List","path":path})).unwrap();
            for output in [PathBuf::from(&path), store_path()] {
                assert!(
                    operation(&json!({"action":"export","name":"List","output":output})).is_err()
                );
            }
            assert_eq!(fs::read(&path).unwrap(), before);
            assert_eq!(load_store().unwrap().playlists[0].items, [path]);
        });
    }

    #[test]
    fn concurrent_edits_do_not_lose_playlists() {
        with_store("concurrent", |_| {
            std::thread::scope(|scope| {
                for i in 0..8 {
                    scope.spawn(move || {
                        operation(&json!({"action":"create","name":format!("List {i}")})).unwrap()
                    });
                }
            });
            assert_eq!(load_store().unwrap().playlists.len(), 8);
        });
    }

    #[test]
    fn modes_parse_and_print_their_wire_spelling() {
        for mode in MODES {
            assert_eq!(Mode::parse(mode).unwrap().as_str(), mode);
        }
        assert!(Mode::parse("linear").is_err());
    }

    #[test]
    fn m3u8_import_resolves_relative_paths_against_the_playlist_file() {
        with_store("m3u8-relative", |dir| {
            let base = dir.join("lists");
            let absolute = dir.join("two.mp4");
            let text = format!(
                "#EXTM3U\n#EXTINF:12,First\nmovies/one.mp4\n#EXTINF:-1,Second\n{}\n",
                absolute.to_string_lossy()
            );
            let items = parse_m3u8(&text, Some(&base)).unwrap();
            assert_eq!(
                items[0],
                base.join("movies").join("one.mp4").to_string_lossy()
            );
            assert_eq!(items[1], absolute.to_string_lossy());
            // A rooted entry names a path from the filesystem root, which
            // every platform reads as an absolute path.
            let rooted = parse_m3u8("#EXTM3U\n/two.mp4\n", Some(&base)).unwrap();
            assert!(Path::new(&rooted[0]).is_absolute());
        });
    }

    #[test]
    fn resolved_paths_keep_the_platform_spelling() {
        with_store("spelling", |dir| {
            let native = dir.join("clip.mp4").to_string_lossy().to_string();
            // The same path spelled with forward slashes names the same file
            // on Windows and must come back in the platform spelling.
            let foreign = native.replace('\\', "/");
            assert_eq!(resolve_uri(&native, None), native);
            assert_eq!(resolve_uri(&foreign, None), native);
        });
    }

    #[test]
    fn stored_items_keep_the_platform_spelling() {
        with_store("stored", |dir| {
            let native = dir.join("clip.mp4").to_string_lossy().to_string();
            let foreign = native.replace('\\', "/");
            operation(&json!({"action":"create","name":"Native"})).unwrap();
            operation(&json!({"action":"add_item","name":"Native","items":[foreign]})).unwrap();
            let status = operation(&json!({})).unwrap();
            assert_eq!(status["playlists"][0]["items"], json!([native]));
        });
    }

    #[test]
    fn items_are_found_by_any_spelling_of_their_path() {
        with_store("lookup", |dir| {
            let native = dir.join("clip.mp4").to_string_lossy().to_string();
            let foreign = native.replace('\\', "/");
            operation(&json!({"action":"create","name":"Spelled"})).unwrap();
            operation(&json!({"action":"add_item","name":"Spelled","items":[native]})).unwrap();
            let removed =
                operation(&json!({"action":"remove_item","name":"Spelled","path":foreign})).unwrap();
            assert_eq!(removed["item_count"], json!(0));
            operation(&json!({"action":"add_item","name":"Spelled","items":[native]})).unwrap();
            let moved = operation(
                &json!({"action":"move_item","name":"Spelled","path":foreign,"to":0}),
            )
            .unwrap();
            assert_eq!(moved["items"], json!([native]));
        });
    }

    #[test]
    fn an_item_is_found_by_the_path_the_platform_reads_as_the_same_file() {
        with_store("case", |dir| {
            let native = dir.join("clip.mp4").to_string_lossy().to_string();
            // Windows reads a path without regard to case; elsewhere the
            // spelling has to match exactly.
            let respelled = if cfg!(windows) {
                native.to_lowercase()
            } else {
                native.clone()
            };
            operation(&json!({"action":"create","name":"Cased"})).unwrap();
            operation(&json!({"action":"add_item","name":"Cased","items":[native]})).unwrap();
            let removed =
                operation(&json!({"action":"remove_item","name":"Cased","path":respelled})).unwrap();
            assert_eq!(removed["item_count"], json!(0));
        });
    }

    #[test]
    fn m3u8_export_writes_absolute_paths_with_forward_slashes() {
        with_store("absolute-export", |dir| {
            let item = media_file(dir, "far.mp4");
            let lists = dir.join("lists");
            fs::create_dir_all(&lists).unwrap();
            let output = lists.join("playlist.m3u8");
            let report = write_m3u8(std::slice::from_ref(&item), &output).unwrap();
            assert_eq!(report["relative"], json!(0));
            assert_eq!(report["absolute"], json!(1));
            let text = fs::read_to_string(&output).unwrap();
            // A portable document carries no native separator.
            assert!(!text.contains('\\'));
            assert!(text.contains(&item.replace('\\', "/")));
            // The document reads back to the very same path.
            assert_eq!(parse_m3u8(&text, Some(&lists)).unwrap(), vec![item]);
        });
    }

    #[test]
    fn m3u8_import_keeps_remote_uris_verbatim_and_rejects_control_characters() {
        let items = parse_m3u8("#EXTM3U\nhttp://example.test/a.mp4\n", None).unwrap();
        assert_eq!(items, vec!["http://example.test/a.mp4"]);
        assert!(parse_m3u8("bad\u{0}line\n", None).is_err());
    }

    #[test]
    fn m3u8_export_writes_relative_paths_under_the_output_directory() {
        with_store("export", |dir| {
            let one = media_file(dir, "one.mp4");
            let sub = dir.join("movies");
            fs::create_dir_all(&sub).unwrap();
            let two_path = sub.join("two.mp4");
            write_media(&two_path);
            let two = two_path.to_string_lossy().to_string();
            let output = dir.join("playlist.m3u8");
            let report = write_m3u8(&[one, two], &output).unwrap();
            assert_eq!(report["items"], json!(2));
            assert_eq!(report["relative"], json!(2));
            let text = fs::read_to_string(&output).unwrap();
            assert!(text.starts_with("#EXTM3U\n"));
            assert!(text.contains("\none.mp4\n"));
            assert!(text.contains("\nmovies/two.mp4\n"));
            let parsed = parse_m3u8(&text, Some(dir)).unwrap();
            assert_eq!(parsed.len(), 2);
        });
    }

    #[test]
    fn shuffled_order_is_a_permutation_of_the_same_length() {
        let order = shuffled_order(50, 7);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..50).collect::<Vec<_>>());
        assert_eq!(shuffled_order(0, 7), Vec::<usize>::new());
    }

    #[test]
    fn create_rename_duplicate_delete_round_trip_through_the_store() {
        with_store("crud", |_dir| {
            let created = operation(&json!({"action": "create", "name": "Night"})).unwrap();
            assert_eq!(created["playlist"]["name"], json!("Night"));
            assert!(operation(&json!({"action": "create", "name": "Night"})).is_err());

            let renamed =
                operation(&json!({"action": "rename", "name": "Night", "new_name": "Late"}))
                    .unwrap();
            assert_eq!(renamed["playlist"]["name"], json!("Late"));

            let duplicated = operation(&json!({"action": "duplicate", "name": "Late"})).unwrap();
            assert_eq!(duplicated["playlist"]["name"], json!("Late copy"));

            let status = operation(&json!({"action": "status"})).unwrap();
            let names: Vec<&str> = status["playlists"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p["name"].as_str().unwrap())
                .collect();
            assert_eq!(names, vec!["Late", "Late copy"]);

            let deleted = operation(&json!({"action": "delete", "name": "Late copy"})).unwrap();
            assert_eq!(deleted["action"], json!("delete"));
            let status = operation(&json!({"action": "status"})).unwrap();
            assert_eq!(status["playlists"].as_array().unwrap().len(), 1);
        });
    }

    #[test]
    fn sequential_playback_skips_missing_items_and_reports_them_scoped() {
        with_store("sequential", |dir| {
            let one = media_file(dir, "one.mp4");
            let three = media_file(dir, "three.mp4");
            operation(&json!({"action": "create", "name": "Mix"})).unwrap();
            operation(&json!({"action": "add_item", "name": "Mix", "path": one})).unwrap();
            operation(&json!({
                "action": "add_item",
                "name": "Mix",
                "items": [{"path": format!("{}/gone.mp4", dir.display())}, {"path": three}],
            }))
            .unwrap();
            let played = operation(&json!({"action": "play", "name": "Mix"})).unwrap();
            assert_eq!(played["item"]["path"], json!(one));
            assert_eq!(played["skipped"].as_array().unwrap().len(), 0);

            let next = operation(&json!({"action": "next"})).unwrap();
            assert_eq!(next["item"]["path"], json!(three));
            let skipped = next["skipped"].as_array().unwrap();
            assert_eq!(skipped.len(), 1);
            assert_eq!(skipped[0]["reason"], json!("the file is missing"));

            let exhausted = operation(&json!({"action": "next"})).unwrap();
            assert_eq!(exhausted["item"], json!(Value::Null));
            assert_eq!(exhausted["exhausted"], json!(true));
        });
    }

    #[test]
    fn repeat_one_holds_and_repeat_all_wraps() {
        with_store("repeat", |dir| {
            let one = media_file(dir, "one.mp4");
            let two = media_file(dir, "two.mp4");
            operation(&json!({"action": "create", "name": "Loop"})).unwrap();
            operation(&json!({"action": "add_item", "name": "Loop", "path": one})).unwrap();
            operation(&json!({"action": "add_item", "name": "Loop", "path": two})).unwrap();
            operation(&json!({"action": "play", "name": "Loop", "mode": "repeat_one"})).unwrap();
            let held = operation(&json!({"action": "next"})).unwrap();
            assert_eq!(held["item"]["path"], json!(one));
            assert_eq!(held["mode"], json!("repeat_one"));

            operation(&json!({"action": "set_mode", "mode": "repeat_all"})).unwrap();
            let first = operation(&json!({"action": "next"})).unwrap();
            assert_eq!(first["item"]["path"], json!(two));
            let wrapped = operation(&json!({"action": "next"})).unwrap();
            assert_eq!(wrapped["item"]["path"], json!(one));
            assert_eq!(wrapped["exhausted"], json!(false));
        });
    }

    #[test]
    fn shuffle_with_a_seed_visits_every_item_exactly_once() {
        with_store("shuffle", |dir| {
            let mut paths = Vec::new();
            for name in ["a.mp4", "b.mp4", "c.mp4", "d.mp4"] {
                paths.push(media_file(dir, name));
            }
            operation(&json!({"action": "create", "name": "Mixed"})).unwrap();
            for path in &paths {
                operation(&json!({"action": "add_item", "name": "Mixed", "path": path})).unwrap();
            }
            let played = operation(&json!({
                "action": "play",
                "name": "Mixed",
                "mode": "shuffle",
                "seed": 42
            }))
            .unwrap();
            let mut visited = vec![played["item"]["path"].as_str().unwrap().to_string()];
            for _ in 0..3 {
                let next = operation(&json!({"action": "next"})).unwrap();
                visited.push(next["item"]["path"].as_str().unwrap().to_string());
            }
            let mut sorted = visited.clone();
            sorted.sort();
            let mut expected = paths.clone();
            expected.sort();
            assert_eq!(sorted, expected);
        });
    }

    #[test]
    fn previous_walks_back_and_stop_clears_the_session() {
        with_store("previous", |dir| {
            let one = media_file(dir, "one.mp4");
            let two = media_file(dir, "two.mp4");
            operation(&json!({"action": "create", "name": "Back"})).unwrap();
            operation(&json!({"action": "add_item", "name": "Back", "path": one})).unwrap();
            operation(&json!({"action": "add_item", "name": "Back", "path": two})).unwrap();
            operation(&json!({"action": "play", "name": "Back", "index": 1})).unwrap();
            let back = operation(&json!({"action": "previous"})).unwrap();
            assert_eq!(back["item"]["path"], json!(one));
            let stopped = operation(&json!({"action": "stop"})).unwrap();
            assert_eq!(stopped["stopped"], json!(true));
            assert!(operation(&json!({"action": "next"})).is_err());
        });
    }

    #[test]
    fn import_exports_and_moves_items() {
        with_store("m3u8", |dir| {
            let one = media_file(dir, "one.mp4");
            let two = media_file(dir, "two.mp4");
            let playlist_file = dir.join("incoming.m3u8");
            fs::write(
                &playlist_file,
                format!(
                    "#EXTM3U\n#EXTINF:-1,One\n{}\n#EXTINF:-1,Two\n{}\n",
                    one, two
                ),
            )
            .unwrap();
            operation(&json!({"action": "create", "name": "Imported"})).unwrap();
            let imported = operation(&json!({
                "action": "import",
                "name": "Imported",
                "file": playlist_file.to_string_lossy(),
            }))
            .unwrap();
            assert_eq!(imported["added"], json!(2));

            let moved =
                operation(&json!({"action": "move_item", "name": "Imported", "from": 0, "to": 1}))
                    .unwrap();
            assert_eq!(moved["items"].as_array().unwrap()[0], json!(two));

            let output = dir.join("out.m3u8");
            let exported = operation(&json!({
                "action": "export",
                "name": "Imported",
                "output": output.to_string_lossy(),
            }))
            .unwrap();
            assert_eq!(exported["export"]["items"], json!(2));
            let text = fs::read_to_string(&output).unwrap();
            assert!(text.contains("one.mp4"));
            assert!(text.contains("two.mp4"));
        });
    }

    #[test]
    fn remove_item_accepts_a_path_or_an_index() {
        with_store("remove", |dir| {
            let one = media_file(dir, "one.mp4");
            let two = media_file(dir, "two.mp4");
            operation(&json!({"action": "create", "name": "Trim"})).unwrap();
            operation(&json!({"action": "add_item", "name": "Trim", "path": one})).unwrap();
            operation(&json!({"action": "add_item", "name": "Trim", "path": two})).unwrap();
            let removed =
                operation(&json!({"action": "remove_item", "name": "Trim", "path": one})).unwrap();
            assert_eq!(removed["removed"], json!(one));
            let removed =
                operation(&json!({"action": "remove_item", "name": "Trim", "index": 0})).unwrap();
            assert_eq!(removed["removed"], json!(two));
            assert!(
                operation(&json!({"action": "remove_item", "name": "Trim", "index": 5})).is_err()
            );
        });
    }

    #[test]
    fn unknown_actions_and_fields_are_refused() {
        with_store("reject", |_dir| {
            assert!(operation(&json!({"action": "explode"})).is_err());
            assert!(
                operation(&json!({"action": "create", "name": "X", "mode": "shuffle"})).is_err()
            );
            assert!(operation(&json!({"action": "status", "nope": 1})).is_err());
        });
    }

    #[test]
    fn allowed_fields_cover_every_action() {
        for action in ACTIONS {
            let fields = allowed_fields_for_action(action).unwrap();
            assert!(fields.contains(&"action"));
        }
        assert!(allowed_fields_for_action("nope").is_err());
    }
}
