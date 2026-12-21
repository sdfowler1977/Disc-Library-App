//! The DVD/BD virtual remote: one operation over the real disc structures.
//!
//! Every crate root that declares `mod dvd_remote` compiles this file, so it
//! references only the modules those roots already carry: `disc_optical` for
//! the DVD-Video IFO structures, `bdmv_reader` for the Blu-ray BDMV
//! structures, and `settings_registry` for the runtime settings the remote
//! reads. The desktop window that mirrors these buttons lives in
//! `dvd_remote_window`.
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

use crate::bdmv_reader::{parse_playlist, BdmvRoot, MoviePlaylist, StreamGroup, TitleIndex};
use crate::disc_optical::ifo::{read_dvd_structure, read_dvd_title_chapters, DvdSummary, TitleSummary};
use crate::settings_registry::SettingsRegistry;

/// The sixteen buttons every remote carries, in canonical order.
pub const BUTTONS: [&str; 16] = [
    "up",
    "down",
    "left",
    "right",
    "enter",
    "select",
    "menu",
    "title",
    "next",
    "previous",
    "angle",
    "audio",
    "subtitle",
    "top_menu",
    "play",
    "pause",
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
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("inspect");
    let dir = data_dir();
    if action == "keymap" {
        return keymap_operation(input, &dir);
    }
    if !matches!(action, "inspect" | "status" | "press" | "jump") {
        return Err(format!("Unknown dvd_remote action \"{action}\""));
    }
    let registry = load_registry(&dir)?;
    let settings = Settings::load(input, &registry)?;
    let source = input
        .get("source")
        .and_then(Value::as_str)
        .ok_or("Provide a source disc path")?;
    let mut remote = Remote::open(Path::new(source), &dir, settings)?;
    match action {
        "press" => {
            let button = resolve_button(input, &remote.keymap)?;
            remote.press(&button)?;
        }
        "jump" => remote.jump(input)?,
        _ => {}
    }
    remote.persist(&dir)?;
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

/// The product data directory: `DISC_LIBRARY_DATA` when set, the platform
/// default otherwise. The session and the keymap live beside the product's
/// other runtime state, so an isolated data directory isolates them.
fn data_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("DISC_LIBRARY_DATA") {
        return PathBuf::from(dir);
    }
    #[cfg(target_os = "linux")]
    {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share")
            })
            .join("DiscLibrary")
    }
    #[cfg(windows)]
    {
        PathBuf::from(
            std::env::var_os("LOCALAPPDATA")
                .unwrap_or_else(|| std::env::temp_dir().into_os_string()),
        )
        .join("DiscLibrary")
    }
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
        Err(_) => Ok(SettingsRegistry::new()),
    }
}

/// The runtime settings the remote reads for one operation.
struct Settings {
    default_audio_language: String,
    default_subtitle_language: String,
    auto_skip_warnings: bool,
    resume_last_position: bool,
    repeat_delay_ms: i64,
}

impl Settings {
    fn load(input: &Value, registry: &SettingsRegistry) -> Result<Settings, String> {
        Ok(Settings {
            default_audio_language: text_setting(input, registry, "default_audio_language")?,
            default_subtitle_language: text_setting(input, registry, "default_subtitle_language")?,
            auto_skip_warnings: bool_setting(input, registry, "auto_skip_warnings")?,
            resume_last_position: bool_setting(input, registry, "resume_last_position")?,
            repeat_delay_ms: int_setting(input, registry, "repeat_delay_ms")?,
        })
    }
}

/// The setting an operation was handed, or the saved setting behind its key.
/// The engine merge hands saved and explicit values through the input, so the
/// input wins and the registry only answers a direct call.
fn text_setting(input: &Value, registry: &SettingsRegistry, field: &str) -> Result<String, String> {
    if let Some(value) = input.get(field).and_then(Value::as_str) {
        return Ok(value.to_owned());
    }
    registry.get_text(&format!("dvd_remote.{field}")).map_err(|e| e.to_string())
}

fn bool_setting(input: &Value, registry: &SettingsRegistry, field: &str) -> Result<bool, String> {
    if let Some(value) = input.get(field).and_then(Value::as_bool) {
        return Ok(value);
    }
    registry.get_bool(&format!("dvd_remote.{field}")).map_err(|e| e.to_string())
}

fn int_setting(input: &Value, registry: &SettingsRegistry, field: &str) -> Result<i64, String> {
    if let Some(value) = input.get(field).and_then(Value::as_i64) {
        return Ok(value);
    }
    registry.get_int(&format!("dvd_remote.{field}")).map_err(|e| e.to_string())
}

/// One disc's remote session: what the remote points at and where playback
/// stands. Persisted under the data directory so repeated invocations resume
/// one session.
#[derive(Clone, Debug, PartialEq)]
struct Session {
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

/// The session the disc's last invocation left behind. The file always holds
/// the real session; `resume_last_position` decides what a re-opened disc
/// presents, which `report` answers through `Session::fresh_insertion_view`.
fn load_session(dir: &Path, source: &str) -> Session {
    fs::read_to_string(dir.join("dvd-remote-session.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.get(source).cloned())
        .map(|value| Session::from_value(&value))
        .unwrap_or_else(Session::fresh)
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
        session.current_title = 1;
    }
    let chapters = disc.title_chapters(session.current_title);
    if session.current_chapter < 1 || session.current_chapter > chapters {
        session.current_chapter = 1;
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
                        mapped.as_str().map(|target| (key.clone(), target.to_owned()))
                    })
                    .collect()
            })
        })
        .unwrap_or_default()
}

/// Answer a keymap request: `load` returns the effective aliases, `apply`
/// maps one more alias onto a canonical button and persists it.
fn keymap_operation(input: &Value, dir: &Path) -> Result<Value, String> {
    let mode = input.get("keymap").and_then(Value::as_str).unwrap_or("load");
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
            fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let path = dir.join("dvd-remote-keymap.json");
            let mut saved = load_keymap(dir);
            saved.insert(alias.to_owned(), button.to_owned());
            let text = serde_json::to_string_pretty(&saved).map_err(|e| e.to_string())?;
            fs::write(&path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))?;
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
    index: Option<TitleIndex>,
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
        match BlurayDisc::open(source) {
            Ok(bluray) => {
                let root = bluray.root.clone();
                Ok(Disc {
                    source: canonical,
                    root,
                    format: "bluray",
                    dvd: None,
                    bluray: Some(bluray),
                })
            }
            Err(_) => Err(format!(
                "no DVD or Blu-ray structure found at {}",
                source.display()
            )),
        }
    }

    fn title_count(&self) -> usize {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => dvd.summary.titles.len(),
            (None, Some(bluray)) => bluray.title_playlists().len(),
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
                .title_playlists()
                .get(number.saturating_sub(1) as usize)
                .and_then(|slot| *slot)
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
                .title_playlists()
                .get(number.saturating_sub(1) as usize)
                .and_then(|slot| *slot)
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
                .title_playlists()
                .get(number.saturating_sub(1) as usize)
                .and_then(|slot| *slot)
                .map(|index| {
                    bluray.playlists[index]
                        .play_items
                        .iter()
                        .flat_map(|item| item.streams.iter())
                        .filter(|stream| stream.group == StreamGroup::Audio)
                        .map(|stream| {
                            stream
                                .language
                                .clone()
                                .unwrap_or_else(|| "und".to_owned())
                        })
                        .collect()
                })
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
                .title_playlists()
                .get(number.saturating_sub(1) as usize)
                .and_then(|slot| *slot)
                .map(|index| {
                    bluray.playlists[index]
                        .play_items
                        .iter()
                        .flat_map(|item| item.streams.iter())
                        .filter(|stream| stream.group == StreamGroup::PresentationGraphic)
                        .map(|stream| {
                            stream
                                .language
                                .clone()
                                .unwrap_or_else(|| "und".to_owned())
                        })
                        .collect()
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
                .title_playlists()
                .get(number.saturating_sub(1) as usize)
                .and_then(|slot| *slot)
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
            (None, Some(bluray)) => (1..=bluray.title_playlists().len())
                .map(|number| {
                    let slot = bluray.title_playlists()[number - 1];
                    match slot {
                        Some(index) => {
                            let playlist = &bluray.playlists[index];
                            let audio: Vec<Value> = playlist
                                .play_items
                                .iter()
                                .flat_map(|item| item.streams.iter())
                                .filter(|stream| stream.group == StreamGroup::Audio)
                                .enumerate()
                                .map(|(position, stream)| {
                                    json!({
                                        "index": position as u32 + 1,
                                        "language": stream.language.clone().unwrap_or_else(|| "und".to_owned()),
                                    })
                                })
                                .collect();
                            let subtitles = playlist
                                .play_items
                                .iter()
                                .flat_map(|item| item.streams.iter())
                                .filter(|stream| stream.group == StreamGroup::PresentationGraphic)
                                .count() as u32;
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
                        }
                        None => json!({
                            "title": number,
                            "chapters": 1,
                            "angles": 1,
                            "aspect": "16:9",
                            "audio_tracks": [],
                            "subtitle_tracks": 0,
                            "menu": false,
                            "duration_ms": 0,
                        }),
                    }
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
                    .title_playlists()
                    .get(number.saturating_sub(1) as usize)
                    .and_then(|slot| *slot)?;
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
                for (index, slot) in bluray.title_playlists().iter().enumerate() {
                    let Some(position) = slot else { continue };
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
        let vts_numbers: BTreeSet<u8> = summary.titles.iter().map(|title| title.vts_number).collect();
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
    fn open(source: &Path) -> Result<BlurayDisc, String> {
        let found = BdmvRoot::discover(source)?;
        let root = found.path().to_path_buf();
        let mut playlists = Vec::new();
        for path in found.playlists()? {
            let bytes =
                fs::read(&path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            playlists.push(parse_playlist(&bytes)?);
        }
        let index = found.index()?;
        Ok(BlurayDisc {
            root,
            playlists,
            index,
        })
    }

    /// The playlist each title plays, in title order. A disc without a title
    /// index plays its playlists in order; a disc with one maps each named
    /// title through its playlist reference.
    fn title_playlists(&self) -> Vec<Option<usize>> {
        match &self.index {
            Some(index) if !index.titles.is_empty() => index
                .titles
                .iter()
                .map(|title| {
                    usize::try_from(title.playlist_ref)
                        .ok()
                        .filter(|reference| *reference < self.playlists.len())
                })
                .collect(),
            _ => (0..self.playlists.len()).map(Some).collect(),
        }
    }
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
                Some(
                    String::from_utf8_lossy(&bytes[entry + 2..entry + 4])
                        .to_ascii_lowercase(),
                )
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
    fn open(source: &Path, dir: &Path, settings: Settings) -> Result<Remote, String> {
        let disc = Disc::open(source)?;
        let keymap = effective_keymap(dir);
        let mut session = load_session(dir, &disc.source.to_string_lossy());
        clamp_session(&disc, &mut session);
        Ok(Remote {
            disc,
            session,
            keymap,
            settings,
        })
    }

    fn press(&mut self, button: &str) -> Result<(), String> {
        match button {
            "up" | "left" => self.move_highlight(-1),
            "down" | "right" => self.move_highlight(1),
            "title" => self.select_title(1),
            "enter" => self.enter(),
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
        self.session.current_title = next as u32;
        if self.session.in_title {
            self.anchor_title();
        } else {
            self.apply_title_defaults();
        }
        Ok(())
    }

    /// Point the remote at the current title without starting it: the first
    /// chapter, the first angle, and the streams the settings default to.
    fn apply_title_defaults(&mut self) {
        let number = self.session.current_title;
        self.session.current_chapter = 1;
        self.session.current_angle = 1;
        self.session.current_audio =
            self.disc.default_audio(number, &self.settings.default_audio_language);
        self.session.current_subtitle =
            self.disc.default_subtitle(number, &self.settings.default_subtitle_language);
    }

    /// Start the highlighted title: playback anchors on its first chapter.
    fn anchor_title(&mut self) {
        self.apply_title_defaults();
        self.session.in_title = true;
        self.session.menu_open = false;
        self.session.paused = false;
        self.session.position_ms = self.disc.chapter_start_ms(self.session.current_title, 1);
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
        self.session.position_ms =
            self.disc.chapter_start_ms(self.session.current_title, next as u32);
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
                return Err(format!("title {title} is not on this disc ({count} titles)"));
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
            self.session.current_title = title as u32;
            if self.session.in_title {
                self.anchor_title();
            } else {
                self.apply_title_defaults();
            }
        }
        if let Some(chapter) = chapter {
            self.session.current_chapter = chapter as u32;
            self.session.position_ms =
                self.disc.chapter_start_ms(self.session.current_title, chapter as u32);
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

    /// Write the session back beside the product's other runtime state, under
    /// the same lock the settings store uses.
    fn persist(&self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let lock_path = dir.join("dvd-remote-session.lock");
        let lock = fs::File::options()
            .create(true)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|e| format!("{}: {e}", lock_path.display()))?;
        lock.lock().map_err(|e| e.to_string())?;
        let path = dir.join("dvd-remote-session.json");
        let mut sessions: Map<String, Value> = fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default();
        sessions.insert(
            self.disc.source.to_string_lossy().into_owned(),
            self.session.to_value(),
        );
        let text = serde_json::to_string_pretty(&Value::Object(sessions)).map_err(|e| e.to_string())?;
        fs::write(&path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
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
        // Without resume a re-opened disc that was mid-playback presents
        // itself as freshly inserted; the selections stay and playback
        // restarts from the title menu. The persisted session keeps the real
        // state, so the next press still drives the disc the remote holds.
        let view = if matches!(action, "inspect" | "status")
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