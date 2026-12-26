//! The DVD/BD virtual remote: one operation over the real disc structures.
//!
//! The engine drives the navigation a physical remote drives: a title menu
//! that lists the disc's titles, playback of one title chapter by chapter,
//! and angle, audio and subtitle selection. The arrow keys move the highlight
//! on the title menu; `enter` starts the highlighted title; `title` moves to
//! the next title and restarts playback there when one is running; `menu` and
//! `top_menu` return to the title menu; `next` and `previous` step the chapter
//! within a title; `angle`, `audio` and `subtitle` cycle the current title's
//! streams. The session - the highlighted title, the running chapter and the
//! selected streams - persists under the product data directory, so repeated
//! invocations resume one session.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::bdmv_reader::{parse_playlist, BdmvRoot, MoviePlaylist, StreamGroup};
use crate::disc_optical::ifo::{
    read_dvd_structure, read_dvd_title_chapters, DvdSummary, TitleSummary,
};
use crate::settings_registry::SettingsRegistry;

/// The sixteen buttons every remote carries, in canonical order.
pub const BUTTONS: [&str; 16] = [
    "up", "down", "left", "right", "enter", "select", "menu", "title", "next", "previous", "angle",
    "audio", "subtitle", "top_menu", "play", "pause",
];

/// Drive one disc through the virtual remote.
///
/// The action is `inspect` or `status` (report the disc and the session),
/// `press` (one of the sixteen buttons, with `select` aliasing `enter`),
/// `jump` (select a validated title, chapter, angle, audio or subtitle), or
/// `keymap` (return or apply the button aliases). Every call reads the disc
/// structures from disk and persists the session, so repeated invocations
/// resume one session.
pub fn operation(input: &Value) -> Result<Value, String> {
    let dir = crate::overrides::unified_data_dir();
    if input["action"] == "keymap" {
        return operation_in(input, &dir);
    }
    let registry = load_registry(&dir)?;
    let mut fields = input
        .as_object()
        .cloned()
        .ok_or("Expected a remote request")?;
    for descriptor in registry.descriptors() {
        let Some(field) = descriptor.key.strip_prefix("dvd_remote.") else {
            continue;
        };
        if fields.contains_key(field) {
            continue;
        }
        let value = match crate::overrides::studio_environment(descriptor.key)? {
            Some((variable, raw)) => {
                crate::settings_registry::parse_text_value(descriptor.kind, &raw)
                    .map_err(|e| format!("{variable}: {e}"))?
                    .to_json()
            }
            None => registry
                .get(descriptor.key)
                .map_err(|e| e.to_string())?
                .to_json(),
        };
        fields.insert(field.to_owned(), value);
    }
    operation_in(&Value::Object(fields), &dir)
}

/// Execute an already merged request in the same store as the studio settings.
pub fn operation_in(input: &Value, dir: &Path) -> Result<Value, String> {
    let fields = input.as_object().ok_or("Expected a remote request")?;
    validate_fields(fields, false)?;
    let action = input["action"].as_str().unwrap_or("inspect");
    if action == "keymap" {
        return keymap_operation(input, dir);
    }
    if !matches!(action, "inspect" | "status" | "press" | "jump") {
        return Err(format!("Unknown dvd_remote action \"{action}\""));
    }
    let settings: Settings = serde_json::from_value(input.clone()).map_err(|e| e.to_string())?;
    let source = input["source"]
        .as_str()
        .filter(|path| !path.trim().is_empty())
        .ok_or("Provide a source disc path")?;
    let disc = Disc::open(Path::new(source))?;
    if disc.title_count() == 0 && matches!(action, "press" | "jump") {
        return Err("the disc carries no titles".to_owned());
    }
    // Serialize the whole read/modify/write so concurrent peers cannot lose presses.
    let _lock = state_lock(dir, "dvd-remote-session.lock")?;
    let path = dir.join("dvd-remote-session.json");
    let mut sessions = read_map(&path)?;
    let mut remote = Remote::open(disc, dir, settings, &sessions);
    match action {
        "press" => {
            let button = resolve_button(input, &remote.keymap)?;
            remote.press(&button)?;
        }
        "jump" => remote.jump(input)?,
        _ => {}
    }
    sessions.insert(
        remote.disc.source.to_string_lossy().into_owned(),
        remote.session.to_value(),
    );
    save_map(&path, &sessions)?;
    drop(_lock);
    Ok(remote.report(action, input))
}

/// The canonical button a press names: a saved alias first, then the
/// built-in select/enter alias, then one of the sixteen canonical names.
fn resolve_button(input: &Value, keymap: &BTreeMap<String, String>) -> Result<String, String> {
    let raw = input
        .get("button")
        .and_then(Value::as_str)
        .ok_or("A press needs a button")?;
    if let Some(mapped) = keymap.get(raw) {
        return Ok(mapped.clone());
    }
    if BUTTONS.contains(&raw) {
        return Ok(raw.to_owned());
    }
    Err(format!("Unknown button \"{raw}\""))
}

/// The settings store beside the session: `studio.json` when the product
/// wrote one, built-in defaults otherwise.
fn load_registry(dir: &Path) -> Result<SettingsRegistry, String> {
    let path = dir.join("studio.json");
    match fs::read_to_string(&path) {
        Ok(text) => {
            let document: Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            SettingsRegistry::from_json_value(&document).map_err(|e| e.to_string())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(SettingsRegistry::new()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// The runtime settings the remote reads for one operation.
#[derive(serde::Deserialize, Default)]
#[serde(default)]
struct Settings {
    default_audio_language: String,
    default_subtitle_language: String,
    auto_skip_warnings: bool,
    resume_last_position: bool,
    #[serde(default = "repeat_delay_default")]
    repeat_delay_ms: i64,
}

fn repeat_delay_default() -> i64 {
    crate::settings_registry::DVD_REMOTE_REPEAT_DELAY_MS
}

pub fn validate_defaults(fields: &Map<String, Value>) -> Result<(), String> {
    validate_fields(fields, true)
}

fn validate_fields(fields: &Map<String, Value>, defaults: bool) -> Result<(), String> {
    for (key, value) in fields {
        let valid = match key.as_str() {
            "source" | "action" | "alias" | "keymap" if !defaults => value.is_string(),
            "button" | "default_audio_language" | "default_subtitle_language" => value.is_string(),
            "auto_skip_warnings" | "resume_last_position" => value.is_boolean(),
            "repeat_delay_ms" => value.as_i64().is_some_and(|delay| delay >= 0),
            "title" | "chapter" | "angle" | "audio" | "subtitle" => {
                value.is_u64() || value.is_null()
            }
            _ => return Err(format!("Unknown dvd_remote field {key:?}")),
        };
        if !valid {
            return Err(format!("Invalid dvd_remote field {key:?}"));
        }
    }
    Ok(())
}

fn state_lock(dir: &Path, name: &str) -> Result<fs::File, String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(name);
    let file = fs::File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.lock()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(file)
}

/// Explicit choices made on the menu take priority over the defaults applied
/// when Play or Enter starts the title. Each choice can be made separately.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default)]
struct MenuSelection {
    chapter: bool,
    angle: bool,
    audio: bool,
    subtitle: bool,
}

/// One disc's remote session: what the remote points at and where playback
/// stands. Persisted under the data directory so repeated invocations resume
/// one session.
#[derive(Clone, Debug, PartialEq)]
struct Session {
    selected: MenuSelection,
    current_title: u32,
    current_chapter: u32,
    current_angle: u32,
    current_audio: u32,
    current_subtitle: u32,
    in_title: bool,
    menu_open: bool,
    paused: bool,
    position_ms: u64,
}

impl Session {
    /// A freshly inserted disc: the first title highlighted on the title menu.
    fn fresh() -> Session {
        Session {
            selected: MenuSelection::default(),
            current_title: 1,
            current_chapter: 1,
            current_angle: 1,
            current_audio: 0,
            current_subtitle: 0,
            in_title: false,
            menu_open: true,
            paused: false,
            position_ms: 0,
        }
    }

    /// The view a re-opened disc presents when the remote does not resume the
    /// last playback position: the disc behaves as freshly inserted, the last
    /// selections stay, and playback restarts from the title menu.
    fn fresh_insertion_view(&self) -> Session {
        Session {
            selected: MenuSelection::default(),
            current_title: self.current_title,
            current_chapter: 1,
            current_angle: self.current_angle,
            current_audio: self.current_audio,
            current_subtitle: self.current_subtitle,
            in_title: false,
            menu_open: true,
            paused: false,
            position_ms: 0,
        }
    }

    fn to_value(&self) -> Value {
        json!({
            "selected": self.selected,
            "current_title": self.current_title,
            "current_chapter": self.current_chapter,
            "current_angle": self.current_angle,
            "current_audio": self.current_audio,
            "current_subtitle": self.current_subtitle,
            "in_title": self.in_title,
            "menu_open": self.menu_open,
            "paused": self.paused,
            "position_ms": self.position_ms,
        })
    }

    /// Read one persisted session, falling back to a fresh value for every
    /// field the file does not carry cleanly.
    fn from_value(value: &Value) -> Session {
        let mut session = Session::fresh();
        if let Some(selected) = value.get("selected") {
            session.selected = serde_json::from_value(selected.clone()).unwrap_or_default();
        }
        if let Some(number) = value.get("current_title").and_then(Value::as_u64) {
            session.current_title = number as u32;
        }
        if let Some(number) = value.get("current_chapter").and_then(Value::as_u64) {
            session.current_chapter = number as u32;
        }
        if let Some(number) = value.get("current_angle").and_then(Value::as_u64) {
            session.current_angle = number as u32;
        }
        if let Some(number) = value.get("current_audio").and_then(Value::as_u64) {
            session.current_audio = number as u32;
        }
        if let Some(number) = value.get("current_subtitle").and_then(Value::as_u64) {
            session.current_subtitle = number as u32;
        }
        if let Some(flag) = value.get("in_title").and_then(Value::as_bool) {
            session.in_title = flag;
        }
        if let Some(flag) = value.get("menu_open").and_then(Value::as_bool) {
            session.menu_open = flag;
        }
        if let Some(flag) = value.get("paused").and_then(Value::as_bool) {
            session.paused = flag;
        }
        if let Some(ms) = value.get("position_ms").and_then(Value::as_u64) {
            session.position_ms = ms;
        }
        session
    }
}

fn read_map(path: &Path) -> Result<Map<String, Value>, String> {
    match fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn save_map(path: &Path, map: &Map<String, Value>) -> Result<(), String> {
    let text = serde_json::to_string_pretty(map).map_err(|e| e.to_string())?;
    crate::render_queue::write_atomic(path, &(text + "\n"))
}

/// Pull a persisted session back inside what the disc carries: a title the
/// disc no longer numbers falls to the first, and a stream selection falls to
/// the first track or off.
fn clamp_session(disc: &Disc, session: &mut Session) {
    let count = disc.title_count();
    if count == 0 {
        return;
    }
    if session.current_title < 1 || session.current_title > count as u32 {
        session.selected = MenuSelection::default();
        session.current_title = 1;
        session.current_chapter = 1;
        session.position_ms = 0;
    }
    let chapters = disc.title_chapters(session.current_title);
    if session.current_chapter < 1 || session.current_chapter > chapters {
        session.current_chapter = 1;
        session.position_ms = disc.chapter_start_ms(session.current_title, 1);
    }
    let angles = disc.title_angles(session.current_title);
    if session.current_angle < 1 || session.current_angle > angles {
        session.current_angle = 1;
    }
    let audio = disc.title_audio_count(session.current_title);
    if session.current_audio > audio {
        session.current_audio = audio;
    }
    let subtitles = disc.title_subtitle_count(session.current_title);
    if session.current_subtitle > subtitles {
        session.current_subtitle = 0;
    }
}

/// The keymap the remote answers to: the saved aliases plus the built-in
/// select/enter alias. A saved alias wins over the built-in one.
fn effective_keymap(dir: &Path) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    map.insert("select".to_owned(), "enter".to_owned());
    map.extend(load_keymap(dir));
    map
}

fn load_keymap(dir: &Path) -> BTreeMap<String, String> {
    fs::read_to_string(dir.join("dvd-remote-keymap.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| {
            value.as_object().map(|object| {
                object
                    .iter()
                    .filter_map(|(key, mapped)| {
                        mapped
                            .as_str()
                            .map(|target| (key.clone(), target.to_owned()))
                    })
                    .collect()
            })
        })
        .unwrap_or_default()
}

/// Answer a keymap request: `load` returns the effective aliases, `apply`
/// maps one more alias onto a canonical button and persists it.
fn keymap_operation(input: &Value, dir: &Path) -> Result<Value, String> {
    let mode = input
        .get("keymap")
        .and_then(Value::as_str)
        .unwrap_or("load");
    match mode {
        "load" => Ok(json!({
            "operation": "dvd_remote",
            "action": "keymap",
            "keymap": effective_keymap(dir),
        })),
        "apply" => {
            let alias = input
                .get("alias")
                .and_then(Value::as_str)
                .filter(|alias| !alias.is_empty())
                .ok_or("keymap apply requires an alias")?;
            let button = input
                .get("button")
                .and_then(Value::as_str)
                .ok_or("keymap apply requires a button")?;
            if !BUTTONS.contains(&button) {
                return Err(format!("Unknown button \"{button}\""));
            }
            let _lock = state_lock(dir, "dvd-remote-keymap.lock")?;
            let path = dir.join("dvd-remote-keymap.json");
            let mut saved = read_map(&path)?;
            saved.insert(alias.to_owned(), json!(button));
            save_map(&path, &saved)?;
            Ok(json!({
                "operation": "dvd_remote",
                "action": "keymap",
                "keymap": effective_keymap(dir),
            }))
        }
        other => Err(format!("Unknown keymap mode \"{other}\"")),
    }
}

/// A disc the remote can drive, read from disk as DVD-Video or Blu-ray.
struct Disc {
    /// The canonical path of the disc the caller named.
    source: PathBuf,
    /// The folder holding the disc's structures.
    root: PathBuf,
    /// `"dvd"` or `"bluray"`.
    format: &'static str,
    dvd: Option<DvdDisc>,
    bluray: Option<BlurayDisc>,
}

struct DvdDisc {
    summary: DvdSummary,
    video_ts: PathBuf,
    /// The subtitle languages of each VTS, keyed by VTS number.
    subtitles: BTreeMap<u8, Vec<String>>,
}

struct BlurayDisc {
    root: PathBuf,
    playlists: Vec<MoviePlaylist>,
    title_order: Vec<usize>,
}

impl Disc {
    fn open(source: &Path) -> Result<Disc, String> {
        if !source.is_dir() {
            return Err(format!("{} holds no disc structure", source.display()));
        }
        let video_ts = if source.join("VIDEO_TS").is_dir() {
            source.join("VIDEO_TS")
        } else {
            source.to_path_buf()
        };
        let canonical = fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
        if video_ts.join("VIDEO_TS.IFO").is_file() {
            let dvd = DvdDisc::open(source, &video_ts)?;
            return Ok(Disc {
                source: canonical,
                root: video_ts,
                format: "dvd",
                dvd: Some(dvd),
                bluray: None,
            });
        }
        let found = BdmvRoot::discover(source)
            .map_err(|_| format!("no DVD or Blu-ray structure found at {}", source.display()))?;
        let bluray = BlurayDisc::open(found)?;
        Ok(Disc {
            source: canonical,
            root: bluray.root.clone(),
            format: "bluray",
            dvd: None,
            bluray: Some(bluray),
        })
    }

    fn title_count(&self) -> usize {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => dvd.summary.titles.len(),
            (None, Some(bluray)) => bluray.title_order.len(),
            (None, None) => 0,
        }
    }

    fn dvd_title(&self, number: u32) -> Option<&TitleSummary> {
        self.dvd
            .as_ref()?
            .summary
            .titles
            .iter()
            .find(|title| u32::from(title.title_number) == number)
    }

    fn title_chapters(&self, number: u32) -> u32 {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(_), _) => self
                .dvd_title(number)
                .map_or(1, |title| u32::from(title.chapters).max(1)),
            (None, Some(bluray)) => bluray
                .title_order
                .get(number.saturating_sub(1) as usize)
                .copied()
                .map(|index| bluray.playlists[index].chapter_positions_ms().len().max(1) as u32)
                .unwrap_or(1),
            (None, None) => 1,
        }
    }

    fn title_angles(&self, number: u32) -> u32 {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(_), _) => self
                .dvd_title(number)
                .map_or(1, |title| u32::from(title.angles).max(1)),
            (None, Some(bluray)) => bluray
                .title_order
                .get(number.saturating_sub(1) as usize)
                .copied()
                .map(|index| {
                    bluray.playlists[index]
                        .play_items
                        .iter()
                        .map(|item| item.angles.len())
                        .max()
                        .unwrap_or(1)
                        .max(1) as u32
                })
                .unwrap_or(1),
            (None, None) => 1,
        }
    }

    fn audio_languages(&self, number: u32) -> Vec<String> {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => dvd
                .summary
                .titles
                .iter()
                .find(|title| u32::from(title.title_number) == number)
                .map(|title| {
                    title
                        .audio_tracks
                        .iter()
                        .map(|track| track.language.clone())
                        .collect()
                })
                .unwrap_or_default(),
            (None, Some(bluray)) => bluray
                .title_order
                .get(number.saturating_sub(1) as usize)
                .copied()
                .map(|index| stream_languages(&bluray.playlists[index], StreamGroup::Audio))
                .unwrap_or_default(),
            (None, None) => Vec::new(),
        }
    }

    fn subtitle_languages(&self, number: u32) -> Vec<String> {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => dvd
                .summary
                .titles
                .iter()
                .find(|title| u32::from(title.title_number) == number)
                .map(|title| {
                    dvd.subtitles
                        .get(&title.vts_number)
                        .cloned()
                        .unwrap_or_default()
                })
                .unwrap_or_default(),
            (None, Some(bluray)) => bluray
                .title_order
                .get(number.saturating_sub(1) as usize)
                .copied()
                .map(|index| {
                    stream_languages(&bluray.playlists[index], StreamGroup::PresentationGraphic)
                })
                .unwrap_or_default(),
            (None, None) => Vec::new(),
        }
    }

    fn title_audio_count(&self, number: u32) -> u32 {
        self.audio_languages(number).len() as u32
    }

    fn title_subtitle_count(&self, number: u32) -> u32 {
        self.subtitle_languages(number).len() as u32
    }

    /// The audio track a title starts on: the one whose language matches the
    /// setting, otherwise the first track. A title without audio carries none.
    fn default_audio(&self, number: u32, language: &str) -> u32 {
        let count = self.title_audio_count(number);
        if count == 0 {
            return 0;
        }
        if !language.is_empty() {
            let wanted = language.to_ascii_lowercase();
            if let Some(index) = self
                .audio_languages(number)
                .iter()
                .position(|found| found == &wanted)
            {
                return index as u32 + 1;
            }
        }
        1
    }

    /// The subtitle track a title starts on: the one whose language matches
    /// the setting, otherwise off. A title without subtitles carries none.
    fn default_subtitle(&self, number: u32, language: &str) -> u32 {
        let count = self.title_subtitle_count(number);
        if count == 0 {
            return 0;
        }
        if !language.is_empty() {
            let wanted = language.to_ascii_lowercase();
            if let Some(index) = self
                .subtitle_languages(number)
                .iter()
                .position(|found| found == &wanted)
            {
                return index as u32 + 1;
            }
        }
        0
    }

    /// Where a chapter of a title starts, in milliseconds from its start.
    fn chapter_start_ms(&self, number: u32, chapter: u32) -> u64 {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => match self.dvd_title(number) {
                Some(title) => read_dvd_title_chapters(&dvd.video_ts, title)
                    .ok()
                    .and_then(|chapters| {
                        chapters
                            .chapters
                            .get(chapter.saturating_sub(1) as usize)
                            .and_then(|entry| entry.start_ms)
                    })
                    .unwrap_or(0),
                None => 0,
            },
            (None, Some(bluray)) => bluray
                .title_order
                .get(number.saturating_sub(1) as usize)
                .copied()
                .and_then(|index| {
                    bluray.playlists[index]
                        .chapter_positions_ms()
                        .get(chapter.saturating_sub(1) as usize)
                        .copied()
                })
                .unwrap_or(0),
            (None, None) => 0,
        }
    }

    /// The structure report of every title of the disc.
    fn title_reports(&self) -> Vec<Value> {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => dvd
                .summary
                .titles
                .iter()
                .map(|title| {
                    let audio: Vec<Value> = title
                        .audio_tracks
                        .iter()
                        .enumerate()
                        .map(|(index, track)| {
                            json!({
                                "index": index as u32 + 1,
                                "language": track.language,
                                "channels": track.channels,
                                "coding": track.coding.label(),
                                "role": track.role.label(),
                            })
                        })
                        .collect();
                    json!({
                        "title": title.title_number,
                        "vts": title.vts_number,
                        "chapters": title.chapters,
                        "angles": title.angles,
                        "aspect": title.aspect.label(),
                        "audio_tracks": audio,
                        "subtitle_tracks": dvd
                            .subtitles
                            .get(&title.vts_number)
                            .map_or(0, |streams| streams.len() as u32),
                        "menu": title.vm_command_count > 0,
                    })
                })
                .collect(),
            (None, Some(bluray)) => bluray.title_order.iter().enumerate()
                .map(|(slot, &index)| {
                    let number = slot + 1;
                    let playlist = &bluray.playlists[index];
                    let audio: Vec<Value> = stream_languages(playlist, StreamGroup::Audio)
                        .into_iter().enumerate()
                        .map(|(position, language)| json!({"index":position + 1, "language":language}))
                        .collect();
                    let subtitles = stream_languages(playlist, StreamGroup::PresentationGraphic).len();
                    let angles = playlist
                        .play_items
                        .iter()
                        .map(|item| item.angles.len())
                        .max()
                        .unwrap_or(1)
                        .max(1) as u32;
                    json!({
                        "title": number,
                        "chapters": playlist.chapter_positions_ms().len().max(1),
                        "angles": angles,
                        "aspect": if playlist.is_widescreen() { "16:9" } else { "4:3" },
                        "audio_tracks": audio,
                        "subtitle_tracks": subtitles,
                        "menu": playlist.playback_type == 2,
                        "duration_ms": playlist.duration_ms(),
                    })
                })
                .collect(),
            (None, None) => Vec::new(),
        }
    }

    /// The running title in detail: its length and the real start of every
    /// chapter, as the disc's own tables record them.
    fn title_detail(&self, number: u32) -> Option<Value> {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => {
                let title = self.dvd_title(number)?;
                let chapters = read_dvd_title_chapters(&dvd.video_ts, title).ok()?;
                let mut entries = Vec::with_capacity(chapters.chapters.len());
                for chapter in &chapters.chapters {
                    let mut entry = json!({"number": chapter.number});
                    if let Some(start) = chapter.start_ms {
                        entry["start_ms"] = json!(start);
                    }
                    if let Some(name) = chapter.name.as_deref() {
                        entry["name"] = json!(name);
                    }
                    entries.push(entry);
                }
                Some(json!({
                    "duration_ms": chapters.duration_ms,
                    "chapters": entries,
                }))
            }
            (None, Some(bluray)) => {
                let slot = bluray
                    .title_order
                    .get(number.saturating_sub(1) as usize)
                    .copied()?;
                let playlist = bluray.playlists.get(slot)?;
                let entries: Vec<Value> = playlist
                    .chapter_positions_ms()
                    .iter()
                    .enumerate()
                    .map(|(index, start)| json!({"number": index as u32 + 1, "start_ms": start}))
                    .collect();
                Some(json!({
                    "duration_ms": playlist.duration_ms(),
                    "chapters": entries,
                }))
            }
            (None, None) => None,
        }
    }

    /// The warnings the disc's own structures carry: titles with more than
    /// one angle and titles whose menus can intercept the remote.
    fn warnings(&self) -> Vec<Value> {
        let mut warnings = Vec::new();
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => {
                for title in &dvd.summary.titles {
                    if title.angles > 1 {
                        warnings.push(json!({
                            "kind": "multi_angle",
                            "title": title.title_number,
                            "message": format!(
                                "title {} carries {} angles",
                                title.title_number, title.angles
                            ),
                        }));
                    }
                    if title.vm_command_count > 0 {
                        warnings.push(json!({
                            "kind": "interactive_menu",
                            "title": title.title_number,
                            "message": format!(
                                "title {} carries {} menu VM commands",
                                title.title_number, title.vm_command_count
                            ),
                        }));
                    }
                }
            }
            (None, Some(bluray)) => {
                for (index, position) in bluray.title_order.iter().enumerate() {
                    let playlist = &bluray.playlists[*position];
                    if playlist.playback_type == 2 {
                        warnings.push(json!({
                            "kind": "interactive_title",
                            "title": index + 1,
                            "message": format!("title {} is an interactive title", index + 1),
                        }));
                    }
                    let angles = playlist
                        .play_items
                        .iter()
                        .map(|item| item.angles.len())
                        .max()
                        .unwrap_or(1);
                    if angles > 1 {
                        warnings.push(json!({
                            "kind": "multi_angle",
                            "title": index + 1,
                            "message": format!("title {} carries {} angles", index + 1, angles),
                        }));
                    }
                }
            }
            (None, None) => {}
        }
        warnings
    }
}

impl DvdDisc {
    fn open(source: &Path, video_ts: &Path) -> Result<DvdDisc, String> {
        let summary = read_dvd_structure(source)?;
        let mut subtitles = BTreeMap::new();
        let vts_numbers: BTreeSet<u8> = summary
            .titles
            .iter()
            .map(|title| title.vts_number)
            .collect();
        for vts_number in vts_numbers {
            let path = video_ts.join(format!("VTS_{vts_number:02}_0.IFO"));
            if let Ok(bytes) = fs::read(&path) {
                let languages = subtitle_languages(&bytes);
                if !languages.is_empty() {
                    subtitles.insert(vts_number, languages);
                }
            }
        }
        Ok(DvdDisc {
            summary,
            video_ts: video_ts.to_path_buf(),
            subtitles,
        })
    }
}

impl BlurayDisc {
    fn open(found: BdmvRoot) -> Result<Self, String> {
        let root = found.path().to_path_buf();
        let mut playlists = Vec::new();
        let mut numbers = BTreeMap::new();
        for path in found.playlists()? {
            let bytes =
                fs::read(&path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            if let Some(number) = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .and_then(|stem| stem.parse::<u16>().ok())
            {
                numbers.insert(number, playlists.len());
            }
            playlists.push(parse_playlist(&bytes).map_err(|e| format!("{}: {e}", path.display()))?);
        }
        // An index can reference 00800.mpls even if there are only two files.
        // Retain positional references for older structures without a matching file number.
        let mut title_order = Vec::new();
        if let Some(index) = found.index()? {
            for title in index.titles.iter().filter(|title| title.names_playlist()) {
                let number = title.playlist_ref;
                if let Some(slot) = numbers.get(&number).copied().or_else(|| {
                    (usize::from(number) < playlists.len()).then_some(usize::from(number))
                }) {
                    title_order.push(slot);
                }
            }
        }
        if title_order.is_empty() {
            title_order.extend(0..playlists.len());
        }
        Ok(Self {
            root,
            playlists,
            title_order,
        })
    }
}

/// A continuous stream can be listed in each clip of the same playlist.
fn stream_languages(playlist: &MoviePlaylist, group: StreamGroup) -> Vec<String> {
    let mut seen = BTreeSet::new();
    playlist
        .play_items
        .iter()
        .flat_map(|item| item.streams.iter())
        .filter(|stream| stream.group == group)
        .filter(|stream| {
            stream.pid.is_none_or(|pid| {
                seen.insert((
                    pid,
                    stream.sub_path_id,
                    stream.sub_clip_id,
                    stream.language.as_deref(),
                ))
            })
        })
        .map(|stream| stream.language.clone().unwrap_or_else(|| "und".to_owned()))
        .collect()
}

/// Read the VTS subtitle pointer table: the stream count at 0x254 and
/// six-byte entries from 0x256, each carrying its two-letter language at
/// +2. A disc that records no subtitles, or one whose table lies past the
/// end of the file, reports none.
fn subtitle_languages(bytes: &[u8]) -> Vec<String> {
    if bytes.len() < 0x256 || &bytes[0..12] != b"DVDVIDEO-VTS" {
        return Vec::new();
    }
    let count = u16::from_be_bytes([bytes[0x254], bytes[0x255]]) as usize;
    (0..count.min(32))
        .filter_map(|index| {
            let entry = 0x256 + index * 6;
            if entry + 4 > bytes.len() {
                return None;
            }
            if bytes[entry + 2].is_ascii_alphabetic() && bytes[entry + 3].is_ascii_alphabetic() {
                Some(String::from_utf8_lossy(&bytes[entry + 2..entry + 4]).to_ascii_lowercase())
            } else {
                Some("und".to_owned())
            }
        })
        .collect()
}

/// The running remote: one disc, one session, one keymap, one settings read.
struct Remote {
    disc: Disc,
    session: Session,
    keymap: BTreeMap<String, String>,
    settings: Settings,
}

impl Remote {
    fn open(disc: Disc, dir: &Path, settings: Settings, sessions: &Map<String, Value>) -> Remote {
        let keymap = effective_keymap(dir);
        let mut session = sessions
            .get(disc.source.to_string_lossy().as_ref())
            .map(Session::from_value)
            .unwrap_or_else(Session::fresh);
        clamp_session(&disc, &mut session);
        Remote {
            disc,
            session,
            keymap,
            settings,
        }
    }

    fn press(&mut self, button: &str) -> Result<(), String> {
        match button {
            "up" | "left" => self.move_highlight(-1),
            "down" | "right" => self.move_highlight(1),
            "title" => self.select_title(1),
            "enter" | "select" => self.enter(),
            "menu" | "top_menu" => {
                self.open_menu();
                Ok(())
            }
            "next" => {
                self.step_chapter(1);
                Ok(())
            }
            "previous" => {
                self.step_chapter(-1);
                Ok(())
            }
            "angle" => self.cycle_angle(),
            "audio" => self.cycle_audio(),
            "subtitle" => self.cycle_subtitle(),
            "play" => {
                self.play();
                Ok(())
            }
            "pause" => {
                self.pause();
                Ok(())
            }
            other => Err(format!("Unknown button \"{other}\"")),
        }
    }

    /// Move the title-menu highlight. The arrows answer only on the menu;
    /// during playback they leave the session alone.
    fn move_highlight(&mut self, delta: i32) -> Result<(), String> {
        if self.session.menu_open {
            self.select_title(delta)
        } else {
            Ok(())
        }
    }

    /// Move to the next or previous title. On the menu the highlight moves
    /// and the stream selections follow; while a title runs, playback
    /// restarts on the newly selected title.
    fn select_title(&mut self, delta: i32) -> Result<(), String> {
        let count = self.disc.title_count();
        if count == 0 {
            return Err("the disc carries no titles".to_owned());
        }
        let next = (i64::from(self.session.current_title) + i64::from(delta) - 1)
            .rem_euclid(count as i64)
            + 1;
        self.change_title(next as u32);
        Ok(())
    }

    fn change_title(&mut self, number: u32) {
        self.session.current_title = number;
        self.session.selected = MenuSelection::default();
        self.session.paused = false;
        self.apply_title_defaults();
    }

    fn apply_title_defaults(&mut self) {
        let number = self.session.current_title;
        let selected = std::mem::take(&mut self.session.selected);
        if !selected.chapter {
            self.session.current_chapter = 1;
        }
        self.session.position_ms = self
            .disc
            .chapter_start_ms(number, self.session.current_chapter);
        if !selected.angle {
            self.session.current_angle = 1;
        }
        if !selected.audio {
            self.session.current_audio = self
                .disc
                .default_audio(number, &self.settings.default_audio_language);
        }
        if !selected.subtitle {
            self.session.current_subtitle = self
                .disc
                .default_subtitle(number, &self.settings.default_subtitle_language);
        }
    }

    /// Start the highlighted title at the selected chapter, or the first one.
    fn anchor_title(&mut self) {
        self.apply_title_defaults();
        self.session.in_title = true;
        self.session.menu_open = false;
        self.session.paused = false;
    }

    fn enter(&mut self) -> Result<(), String> {
        if self.session.menu_open {
            if self.disc.title_count() == 0 {
                return Err("the disc carries no titles".to_owned());
            }
            self.anchor_title();
        }
        Ok(())
    }

    fn open_menu(&mut self) {
        self.session.in_title = false;
        self.session.menu_open = true;
        self.session.paused = false;
    }

    /// Step the chapter within the running title, clamped at its ends.
    fn step_chapter(&mut self, delta: i32) {
        if !self.session.in_title {
            return;
        }
        let chapters = self.disc.title_chapters(self.session.current_title);
        let next = (i64::from(self.session.current_chapter) + i64::from(delta))
            .clamp(1, i64::from(chapters));
        self.session.current_chapter = next as u32;
        self.session.position_ms = self
            .disc
            .chapter_start_ms(self.session.current_title, next as u32);
    }

    fn cycle_angle(&mut self) -> Result<(), String> {
        let angles = self.disc.title_angles(self.session.current_title);
        if angles < 2 {
            return Err(format!(
                "title {} carries a single angle",
                self.session.current_title
            ));
        }
        self.session.current_angle = (self.session.current_angle % angles) + 1;
        self.session.selected.angle = self.session.menu_open;
        Ok(())
    }

    fn cycle_audio(&mut self) -> Result<(), String> {
        let count = self.disc.title_audio_count(self.session.current_title);
        if count == 0 {
            return Err(format!(
                "title {} carries no audio tracks",
                self.session.current_title
            ));
        }
        let current = self.session.current_audio.min(count);
        self.session.current_audio = (current % count) + 1;
        self.session.selected.audio = self.session.menu_open;
        Ok(())
    }

    /// Cycle the subtitle selection through every stream and off.
    fn cycle_subtitle(&mut self) -> Result<(), String> {
        let count = self.disc.title_subtitle_count(self.session.current_title);
        if count == 0 {
            return Err(format!(
                "title {} carries no subtitle streams",
                self.session.current_title
            ));
        }
        let current = self.session.current_subtitle.min(count);
        self.session.current_subtitle = (current + 1) % (count + 1);
        self.session.selected.subtitle = self.session.menu_open;
        Ok(())
    }

    fn play(&mut self) {
        if self.session.paused {
            self.session.paused = false;
        } else if !self.session.in_title && self.disc.title_count() > 0 {
            self.anchor_title();
        }
    }

    fn pause(&mut self) {
        if self.session.in_title {
            self.session.paused = !self.session.paused;
        }
    }

    /// Select validated title, chapter, angle, audio and subtitle streams.
    /// The whole jump is validated before any of it applies, so a refused
    /// jump leaves the session exactly as it was.
    fn jump(&mut self, input: &Value) -> Result<(), String> {
        let title = optional_count(input, "title")?;
        let chapter = optional_count(input, "chapter")?;
        let angle = optional_count(input, "angle")?;
        let audio = optional_count(input, "audio")?;
        let subtitle = optional_count(input, "subtitle")?;

        if let Some(title) = title {
            let count = self.disc.title_count() as u64;
            if title < 1 || title > count {
                return Err(format!(
                    "title {title} is not on this disc ({count} titles)"
                ));
            }
        }
        let target = title.unwrap_or(u64::from(self.session.current_title));
        if let Some(chapter) = chapter {
            let chapters = u64::from(self.disc.title_chapters(target as u32));
            if chapter < 1 || chapter > chapters {
                return Err(format!(
                    "chapter {chapter} is not on title {target} ({chapters} chapters)"
                ));
            }
        }
        if let Some(angle) = angle {
            let angles = u64::from(self.disc.title_angles(target as u32));
            if angle < 1 || angle > angles {
                return Err(format!(
                    "angle {angle} is not on title {target} ({angles} angles)"
                ));
            }
        }
        if let Some(audio) = audio {
            let count = u64::from(self.disc.title_audio_count(target as u32));
            if audio < 1 || audio > count {
                return Err(format!(
                    "audio track {audio} is not on title {target} ({count} tracks)"
                ));
            }
        }
        if let Some(subtitle) = subtitle {
            let count = u64::from(self.disc.title_subtitle_count(target as u32));
            if subtitle > count {
                return Err(format!(
                    "subtitle {subtitle} is not on title {target} ({count} streams)"
                ));
            }
        }

        if let Some(title) = title {
            self.change_title(title as u32);
        }
        if self.session.menu_open {
            self.session.selected.chapter |= chapter.is_some();
            self.session.selected.angle |= angle.is_some();
            self.session.selected.audio |= audio.is_some();
            self.session.selected.subtitle |= subtitle.is_some();
        }
        if let Some(chapter) = chapter {
            self.session.current_chapter = chapter as u32;
            self.session.position_ms = self
                .disc
                .chapter_start_ms(self.session.current_title, chapter as u32);
        }
        if let Some(angle) = angle {
            self.session.current_angle = angle as u32;
        }
        if let Some(audio) = audio {
            self.session.current_audio = audio as u32;
        }
        if let Some(subtitle) = subtitle {
            self.session.current_subtitle = subtitle as u32;
        }
        Ok(())
    }

    /// The report every call answers with: the disc's structure, the session
    /// the remote is holding, and the settings the remote reads.
    fn report(&self, action: &str, input: &Value) -> Value {
        let mut report = Map::new();
        report.insert("operation".into(), json!("dvd_remote"));
        report.insert("action".into(), json!(action));
        if action == "press" {
            if let Some(button) = input.get("button").and_then(Value::as_str) {
                report.insert("button".into(), json!(button));
            }
        }
        report.insert("source".into(), json!(self.disc.source.to_string_lossy()));
        report.insert("disc".into(), json!(self.disc.format));
        report.insert("root".into(), json!(self.disc.root.to_string_lossy()));
        report.insert("title_count".into(), json!(self.disc.title_count()));
        report.insert("titles".into(), Value::Array(self.disc.title_reports()));
        // Inspect shows how the disc would open. Status always reports the
        // live session shared by local and connected remotes.
        let view = if action == "inspect"
            && !self.settings.resume_last_position
            && self.session.in_title
        {
            self.session.fresh_insertion_view()
        } else {
            self.session.clone()
        };
        report.insert("current_title".into(), json!(view.current_title));
        report.insert("current_chapter".into(), json!(view.current_chapter));
        report.insert("current_angle".into(), json!(view.current_angle));
        report.insert("current_audio".into(), json!(view.current_audio));
        report.insert("current_subtitle".into(), json!(view.current_subtitle));
        report.insert("in_title".into(), json!(view.in_title));
        report.insert("menu_open".into(), json!(view.menu_open));
        report.insert("paused".into(), json!(view.paused));
        report.insert("position_ms".into(), json!(view.position_ms));
        if let Some(detail) = self.disc.title_detail(view.current_title) {
            report.insert("title".into(), detail);
        }
        let warnings = self.disc.warnings();
        report.insert(
            "warnings".into(),
            if self.settings.auto_skip_warnings {
                Value::Array(Vec::new())
            } else {
                Value::Array(warnings)
            },
        );
        report.insert(
            "repeat_delay_ms".into(),
            json!(self.settings.repeat_delay_ms),
        );
        report.insert("keymap".into(), json!(self.keymap));
        Value::Object(report)
    }
}

fn optional_count(input: &Value, field: &str) -> Result<Option<u64>, String> {
    match input.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{field} must be a whole number")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bdmv_reader::tests::{
        chapter_mark, fixture_streams, play_item, playlist_bytes, stream_table, title_index_bytes,
    };

    #[test]
    fn indexed_playlists_use_disc_numbers_and_count_continuous_tracks_once() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("remote-playlists");
        let root = data.path.join("disc");
        let bdmv = root.join("BDMV");
        let lists = bdmv.join("PLAYLIST");
        fs::create_dir_all(&lists).unwrap();
        fs::write(bdmv.join("index.bdmv"), title_index_bytes()).unwrap();
        let table = stream_table(&fixture_streams());
        let opening = play_item("00001", &[], 0, 90_000, 0, 0, &table);
        let closing = play_item("00002", &["00003"], 90_000, 180_000, 0, 0, &table);
        let marks = [
            chapter_mark(1, 0, 0, 0x1011),
            chapter_mark(1, 1, 90_000, 0x1011),
        ];
        fs::write(
            lists.join("00801.mpls"),
            playlist_bytes(std::slice::from_ref(&opening), &[], &[]),
        )
        .unwrap();
        fs::write(
            lists.join("00800.mpls"),
            playlist_bytes(&[opening, closing], &[], &marks),
        )
        .unwrap();
        let inspect = operation(&json!({"source":root})).unwrap();
        assert_eq!(inspect["disc"], "bluray");
        assert_eq!(inspect["title_count"], 2);
        assert_eq!(
            inspect["titles"][0]["audio_tracks"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(inspect["titles"][0]["subtitle_tracks"], 1);
        let jump = operation(&json!({"source":root,"action":"jump","title":1,
            "chapter":2,"angle":2,"audio":1,"subtitle":1}))
        .unwrap();
        assert_eq!(jump["position_ms"], 2000);
        assert_eq!(jump["title"]["duration_ms"], 4000);
        assert!(operation(&json!({"source":root,"action":"jump","audio":2})).is_err());
        let next = operation(&json!({"source":root,"action":"press","button":"title"})).unwrap();
        assert_eq!(next["current_title"], 2);
        assert_eq!(next["position_ms"], 0);
        assert_eq!(next["title"]["duration_ms"], 2000);
    }
}
