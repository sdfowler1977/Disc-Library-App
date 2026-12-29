//! The DVD/BD virtual remote and live playback control engine.
//!
//! Drives real DVD-Video and Blu-ray discs from extracted folders, ISO 9660 /
//! Joliet / UDF 1.02 / UDF 2.50 disc images, and physical optical drives.
//! Commands execute through the product-owned DVD VM / Blu-ray HDMV command
//! interpreter and live pure-Rust MPEG-2 / H.264 / HEVC + AC-3 / MP2 / LPCM +
//! SPU / PGS playback engine, reporting measured live playback telemetry and
//! persisting versioned session and keymap contracts under the product data
//! directory.

mod disc_io;
mod playback_engine;
mod vm;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::bdmv_reader::{parse_playlist, parse_title_index, MoviePlaylist, StreamGroup};
use crate::disc_optical::ifo::{
    read_dvd_structure_with, read_dvd_title_chapters_from_bytes, DvdSummary, TitleSummary,
};
use crate::media_pipeline::dts;
use crate::settings_registry::SettingsRegistry;

pub use playback_engine::{
    drain_live_audio, live_frame, unload_all_players, unload_player, DecodedAudioChunk,
    DecodedFrame,
};
pub(crate) use playback_engine::active_player_count;

use disc_io::DiscMedium;
use playback_engine::{
    sync_live_playback, validate_frame_output_path, write_frame_png, PlaybackRequest,
    PlaybackSnapshot,
};
use vm::{BlurayMovieObjects, DvdVm, HdmvEffect, MenuDirection, MenuDomain, PciMenu, VmEffect};

/// Public contract identifier for the virtual remote operation.
pub const CONTRACT_NAME: &str = "disc_library.dvd_remote";
/// Current contract revision for requests and reports.
pub const CONTRACT_VERSION: u64 = 2;
/// Contract revisions accepted by the virtual remote (older revisions migrate cleanly).
pub const SUPPORTED_CONTRACT_VERSIONS: [u64; 2] = [1, 2];

/// Versioned persistence contract for `dvd-remote-session.json`.
pub const SESSION_CONTRACT: &str = "disc_library.dvd_remote.session";
pub const SESSION_SCHEMA_VERSION: u64 = 2;

/// Versioned persistence contract for `dvd-remote-keymap.json`.
pub const KEYMAP_CONTRACT: &str = "disc_library.dvd_remote.keymap";
pub const KEYMAP_SCHEMA_VERSION: u64 = 2;

/// The sixteen canonical remote buttons, in panel order.
pub const BUTTONS: [&str; 16] = [
    "up", "down", "left", "right", "enter", "select", "menu", "title", "next", "previous", "angle",
    "audio", "subtitle", "top_menu", "play", "pause",
];

/// Additional disc-player domain buttons supported alongside the sixteen canonical buttons.
pub const EXTENDED_BUTTONS: [&str; 7] = [
    "popup_menu",
    "root_menu",
    "chapter_menu",
    "audio_menu",
    "subtitle_menu",
    "angle_menu",
    "stop",
];

fn is_known_button(name: &str) -> bool {
    BUTTONS.contains(&name) || EXTENDED_BUTTONS.contains(&name)
}

/// Drive one disc through the virtual remote using the default product data directory.
pub fn operation(input: &Value) -> Result<Value, String> {
    let dir = crate::overrides::unified_data_dir();
    if input["action"] == "keymap" || input["action"] == "unload" {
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

/// Execute an already merged request in `dir` and return the JSON report.
pub fn operation_in(input: &Value, dir: &Path) -> Result<Value, String> {
    operation_with_frame(input, dir).map(|(report, _)| report)
}

/// Execute an already merged request in `dir` and return both the report and the
/// latest decoded live RGBA frame (when the disc carries playable media).
pub fn operation_with_frame(
    input: &Value,
    dir: &Path,
) -> Result<(Value, Option<DecodedFrame>), String> {
    execute(input, dir, None)
}

pub(crate) fn watch_duration(path: &Path, title: u32) -> Result<u64, String> {
    let disc = Disc::open(path)?;
    if title == 0 || title as usize > disc.title_count() {
        return Err(format!("Title {title} is not on this disc"));
    }
    Ok(disc.title_duration_ms(title))
}

pub(crate) fn resume_title(
    dir: &Path, source: &Path, title: u32, position: u64,
) -> Result<Value, String> {
    let input = json!({"source":source, "action":"status"});
    execute(&input, dir, Some((title, position))).map(|(report, _)| report)
}

fn execute(
    input: &Value, dir: &Path, resume: Option<(u32, u64)>,
) -> Result<(Value, Option<DecodedFrame>), String> {
    let fields = input.as_object().ok_or("Expected a remote request")?;
    validate_fields(fields, false)?;
    let requested_contract = negotiate_contract(fields)?;
    let action = input["action"].as_str().unwrap_or("inspect");
    if action == "keymap" {
        return keymap_operation(input, dir, requested_contract).map(|v| (v, None));
    }
    if action == "unload" {
        let source = input
            .get("source")
            .and_then(Value::as_str)
            .filter(|path| !path.trim().is_empty());
        let (unloaded, unloaded_count, canon_source) = match source {
            Some(raw) => {
                let p = Path::new(raw);
                let canon = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
                let removed = unload_player(dir, p);
                (
                    removed,
                    usize::from(removed),
                    Some(canon.to_string_lossy().into_owned()),
                )
            }
            None => {
                let count = unload_all_players();
                (count > 0, count, None)
            }
        };
        let mut report = json!({
            "operation": "dvd_remote",
            "contract": CONTRACT_NAME,
            "contract_version": requested_contract,
            "supported_contract_versions": SUPPORTED_CONTRACT_VERSIONS,
            "action": "unload",
            "unloaded": unloaded,
            "unloaded_count": unloaded_count,
            "active_players": active_player_count(),
            "resident_bytes": 0,
        });
        if let Some(src) = canon_source {
            report["source"] = json!(src);
        }
        return Ok((report, None));
    }
    if !matches!(action, "inspect" | "status" | "press" | "jump" | "frame") {
        return Err(format!("Unknown dvd_remote action \"{action}\""));
    }
    if action == "frame" {
        if let Some(out) = input
            .get("output")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            validate_frame_output_path(Path::new(out))?;
        }
    }
    let settings: Settings = serde_json::from_value(input.clone()).map_err(|e| e.to_string())?;
    let source = input["source"]
        .as_str()
        .filter(|path| !path.trim().is_empty())
        .ok_or("Provide a source disc path")?;
    let disc = Disc::open(Path::new(source))?;
    if disc.title_count() == 0 && matches!(action, "press" | "jump" | "frame") {
        return Err("the disc carries no titles".to_owned());
    }

    // Serialize the whole read/modify/write so concurrent peers cannot lose presses.
    let _lock = state_lock(dir, "dvd-remote-session.lock")?;
    let path = dir.join("dvd-remote-session.json");
    let mut store = read_session_store(&path)?;
    let session_key = disc.source.to_string_lossy().into_owned();
    let mut remote = Remote::open(disc, dir, settings, store.sessions.get(&session_key));
    let previous = (remote.session.current_title, remote.session.position_ms);
    if let Some((title, position)) = resume {
        let chapter = (1..=remote.disc.title_chapters(title)).rev()
            .find(|&c| remote.disc.chapter_start_ms(title, c) <= position)
            .unwrap_or(1);
        remote.jump(&json!({"title":title, "chapter":chapter}))?;
        remote.session.in_title = true;
        remote.session.menu_open = false;
        remote.session.menu_domain = MenuDomain::None;
        remote.session.paused = false;
        remote.session.position_ms = position;
        playback_engine::unload_player(dir, &remote.disc.source);
    }

    let mut reset_clock = false;
    let mut freeze_clock_now = false;
    let mut resume_clock_now = false;

    // On a newly inserted disc with `auto_skip_warnings` enabled, skip any
    // dedicated leading short warning intro title or warning VM pre-commands.
    if resume.is_none() && remote.is_fresh_session && remote.settings.auto_skip_warnings {
        remote.apply_auto_skip_warnings();
    }

    match action {
        "press" => {
            let button = resolve_button(input, &remote.keymap)?;
            let change = remote.press(&button)?;
            if button == "stop" {
                let _ = unload_player(dir, &remote.disc.source);
            }
            reset_clock = change.reset_clock;
            freeze_clock_now = change.freeze_clock_now;
            resume_clock_now = change.resume_clock_now;
        }
        "jump" => {
            remote.jump(input)?;
            reset_clock = true;
        }
        "inspect" => {
            // Inspect opens/refreshes the initial state without resetting an active playing clock.
        }
        "status" | "frame" => {}
        _ => {}
    }

    let chapter_anchor_ms = remote
        .disc
        .chapter_start_ms(remote.session.current_title, remote.session.current_chapter);
    let title_duration_ms = remote
        .disc
        .title_duration_ms(remote.session.current_title);

    // Sync the product-owned live playback engine (real VOB/M2TS demux + decode + clock).
    let (dvd_title, dvd_vmg_bytes, dvd_vts_bytes) = remote.disc.dvd_playback_parts(remote.session.current_title);
    let bluray_playlist = remote
        .disc
        .bluray_playlist_for(remote.session.current_title);

    // The decoder reads the DTS settings of the product, so the live playback
    // engine follows the same choice the rest of the product shows.
    apply_dts_playback_settings(dir);

    let (measured_ms, playback, decoded_frame) = sync_live_playback(
        dir,
        PlaybackRequest {
            medium: &remote.disc.medium,
            format: remote.disc.format,
            in_title: remote.session.in_title,
            menu_domain: remote.session.menu_domain,
            paused: remote.session.paused,
            title: remote.session.current_title,
            chapter: remote.session.current_chapter,
            angle: remote.session.current_angle,
            audio: remote.session.current_audio,
            subtitle: remote.session.current_subtitle,
            highlighted_button: remote.session.highlighted_button,
            chapter_anchor_ms,
            session_position_ms: remote.session.position_ms,
            title_duration_ms,
            dvd_title,
            dvd_vmg_bytes,
            dvd_vts_bytes,
            bluray_playlist,
            vm: &remote.vm,
            warnings_skipped: remote.session.warnings_skipped,
            reset_clock,
            freeze_clock_now,
            resume_clock_now,
        },
    )?;

    // Feed measured live playback position and menu button telemetry back into the session.
    if remote.session.in_title && playback.media_backed {
        remote.session.position_ms = measured_ms;
    }
    remote.session.vm_commands_executed = remote.vm.commands_executed;
    remote.session.last_vm_command = remote.vm.last_command.clone();
    remote.session.gprm = remote.vm.gprm;

    let mut exported_frame_path: Option<String> = None;
    if action == "frame" {
        let Some(ref frame) = decoded_frame else {
            return Err(format!(
                "No playable VOB or M2TS media frame is available at {}",
                remote.disc.source.display()
            ));
        };
        if let Some(out) = input
            .get("output")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            write_frame_png(frame, Path::new(out))?;
            exported_frame_path = Some(out.to_owned());
        }
    }

    if resume.is_some() && (!playback.media_backed || decoded_frame.is_none()) {
        return Err("The selected title has no playable disc media".into());
    }
    store.sessions.insert(session_key, remote.session.to_value());
    save_session_store(&path, &store)?;
    drop(_lock);

    let mut report = remote.report(
        action,
        input,
        requested_contract,
        store.migrated_from.as_deref(),
        &playback,
        decoded_frame.as_ref(),
        exported_frame_path.as_deref(),
    );
    if remote.session.in_title && playback.media_backed && title_duration_ms > 0 && resume.is_none()
        && measured_ms > 0 && (previous != (remote.session.current_title, measured_ms) || freeze_clock_now)
    {
        let save = (|| {
            let threshold = crate::watch_state::preferences(dir)?.threshold_percent;
            let mut player = crate::watch_state::Playback::open(
                dir, &remote.disc.source, remote.session.current_title,
                title_duration_ms, threshold,
            )?;
            player.record(measured_ms)
        })();
        if let Err(error) = save {
            report["watch_error"] = json!(error);
        }
    }
    Ok((report, decoded_frame))
}

fn negotiate_contract(fields: &Map<String, Value>) -> Result<u64, String> {
    let Some(raw) = fields.get("contract_version") else {
        return Ok(CONTRACT_VERSION);
    };
    let Some(num) = raw.as_u64() else {
        return Err("Invalid dvd_remote field \"contract_version\"".into());
    };
    if !SUPPORTED_CONTRACT_VERSIONS.contains(&num) {
        return Err(format!(
            "Unsupported dvd_remote contract {num}; supported revisions are {:?}",
            SUPPORTED_CONTRACT_VERSIONS
        ));
    }
    Ok(num)
}

/// The canonical button a press names: a saved alias first, then one of the
/// canonical or extended disc-player buttons.
fn resolve_button(input: &Value, keymap: &BTreeMap<String, String>) -> Result<String, String> {
    let raw = input
        .get("button")
        .and_then(Value::as_str)
        .ok_or("A press needs a button")?;
    if let Some(mapped) = keymap.get(raw) {
        return Ok(mapped.clone());
    }
    if is_known_button(raw) {
        return Ok(raw.to_owned());
    }
    Err(format!("Unknown button \"{raw}\""))
}

/// The settings store beside the session: `studio.json` when the product
/// wrote one, built-in defaults otherwise.
pub(crate) fn load_registry(dir: &Path) -> Result<SettingsRegistry, String> {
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

/// Hand the DTS settings of the product to the decoder.
///
/// The settings live in the registry beside the session, so the playback
/// engine reads the same values the rest of the product shows.
pub(crate) fn apply_dts_playback_settings(dir: &Path) {
    let Ok(registry) = load_registry(dir) else {
        return;
    };
    let mode = registry
        .get("dts.mode")
        .ok()
        .and_then(|value| value.as_text().map(str::to_owned))
        .and_then(|text| dts::DtsPlaybackMode::from_name(&text))
        .unwrap_or_default();
    let channels = registry
        .get("dts.channels")
        .ok()
        .and_then(|value| value.as_u64())
        .map(|value| value as usize)
        .unwrap_or(0);
    dts::set_shared_playback_config(dts::DtsPlaybackConfig { mode, channels });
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
            "source" | "action" | "alias" | "keymap" | "output" | "window" if !defaults => {
                value.is_string()
            }
            "hidden" if !defaults => value.is_boolean(),
            "contract_version" => value.as_u64().is_some(),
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

/// One disc's remote session: active navigation domain, title/chapter/stream
/// selections, VM registers, and playback position.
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
    menu_domain: MenuDomain,
    highlighted_button: usize,
    paused: bool,
    position_ms: u64,
    vm_commands_executed: u64,
    last_vm_command: Option<String>,
    gprm: [u16; 16],
    warnings_skipped: usize,
}

impl Session {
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
            menu_domain: MenuDomain::TitleMenu,
            highlighted_button: 1,
            paused: false,
            position_ms: 0,
            vm_commands_executed: 0,
            last_vm_command: None,
            gprm: [0; 16],
            warnings_skipped: 0,
        }
    }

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
            menu_domain: MenuDomain::TitleMenu,
            highlighted_button: 1,
            paused: false,
            position_ms: 0,
            vm_commands_executed: self.vm_commands_executed,
            last_vm_command: self.last_vm_command.clone(),
            gprm: self.gprm,
            warnings_skipped: self.warnings_skipped,
        }
    }

    fn to_value(&self) -> Value {
        json!({
            "schema_version": SESSION_SCHEMA_VERSION,
            "selected": self.selected,
            "current_title": self.current_title,
            "current_chapter": self.current_chapter,
            "current_angle": self.current_angle,
            "current_audio": self.current_audio,
            "current_subtitle": self.current_subtitle,
            "in_title": self.in_title,
            "menu_open": self.menu_open,
            "menu_domain": self.menu_domain.as_str(),
            "highlighted_button": self.highlighted_button,
            "paused": self.paused,
            "position_ms": self.position_ms,
            "vm_commands_executed": self.vm_commands_executed,
            "last_vm_command": self.last_vm_command,
            "gprm": self.gprm.iter().copied().collect::<Vec<_>>(),
            "warnings_skipped": self.warnings_skipped,
        })
    }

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
        if let Some(domain) = value.get("menu_domain").and_then(Value::as_str) {
            session.menu_domain = MenuDomain::from_str(domain);
        } else {
            session.menu_domain = if session.menu_open {
                MenuDomain::TitleMenu
            } else {
                MenuDomain::None
            };
        }
        if let Some(btn) = value.get("highlighted_button").and_then(Value::as_u64) {
            session.highlighted_button = (btn as usize).max(1);
        }
        if let Some(flag) = value.get("paused").and_then(Value::as_bool) {
            session.paused = flag;
        }
        if let Some(ms) = value.get("position_ms").and_then(Value::as_u64) {
            session.position_ms = ms;
        }
        if let Some(n) = value.get("vm_commands_executed").and_then(Value::as_u64) {
            session.vm_commands_executed = n;
        }
        if let Some(cmd) = value.get("last_vm_command").and_then(Value::as_str) {
            session.last_vm_command = Some(cmd.to_owned());
        }
        if let Some(regs) = value.get("gprm").and_then(Value::as_array) {
            for (slot, val) in session.gprm.iter_mut().zip(regs.iter()) {
                if let Some(n) = val.as_u64() {
                    *slot = n as u16;
                }
            }
        }
        if let Some(w) = value.get("warnings_skipped").and_then(Value::as_u64) {
            session.warnings_skipped = w as usize;
        }
        session
    }
}

struct SessionStore {
    sessions: Map<String, Value>,
    migrated_from: Option<String>,
}

/// Recover saved disc playback positions from an existing session store when
/// not already tracked in watch-state.
pub(crate) fn saved_positions(dir: &Path) -> Vec<(PathBuf, u32, u64)> {
    let Ok(store) = read_session_store(&dir.join("dvd-remote-session.json")) else {
        return Vec::new();
    };
    store.sessions.into_iter().filter_map(|(key, value)| {
        let source = PathBuf::from(key);
        let session = Session::from_value(&value);
        (source.is_absolute() && session.in_title && session.position_ms > 0)
            .then_some((source, session.current_title, session.position_ms))
    }).collect()
}

pub(crate) fn clear_saved_positions(dir: &Path, target: Option<(&Path, u32)>) -> Result<(), String> {
    let path = dir.join("dvd-remote-session.json");
    if !path.exists() {
        return Ok(());
    }
    let _lock = state_lock(dir, "dvd-remote-session.lock")?;
    let mut store = read_session_store(&path)?;
    let mut changed = false;
    for (key, value) in &mut store.sessions {
        let Some(obj) = value.as_object_mut() else {
            continue;
        };
        let matches = match target {
            None => true,
            Some((source, title)) => {
                let key_path = PathBuf::from(key.as_str());
                let resolved_key = crate::watch_state::canonical(&key_path).unwrap_or(key_path);
                let session_title = obj
                    .get("current_title")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32;
                resolved_key == source && session_title == title
            }
        };
        if matches && obj.get("position_ms").and_then(Value::as_u64).unwrap_or(0) > 0 {
            obj.insert("position_ms".into(), json!(0));
            changed = true;
        }
    }
    if changed {
        save_session_store(&path, &store)?;
    }
    Ok(())
}

fn read_session_store(path: &Path) -> Result<SessionStore, String> {
    let raw = match fs::read_to_string(path) {
        Ok(text) => serde_json::from_str::<Value>(&text)
            .map_err(|e| format!("{}: {e}", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(SessionStore {
                sessions: Map::new(),
                migrated_from: None,
            });
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let obj = raw
        .as_object()
        .ok_or_else(|| format!("{}: expected JSON object", path.display()))?;
    if let Some(ver) = obj.get("schema_version") {
        let ver_num = ver
            .as_u64()
            .ok_or_else(|| format!("{}: invalid schema_version", path.display()))?;
        if ver_num == 0 || ver_num > SESSION_SCHEMA_VERSION {
            return Err(format!(
                "{}: unsupported session schema {ver_num}",
                path.display()
            ));
        }
        let sessions = obj
            .get("sessions")
            .and_then(Value::as_object)
            .cloned()
            .ok_or_else(|| format!("{}: missing sessions table", path.display()))?;
        let migrated_from = (ver_num < SESSION_SCHEMA_VERSION)
            .then(|| format!("schema_{ver_num}"));
        return Ok(SessionStore {
            sessions,
            migrated_from,
        });
    }
    // Legacy unversioned session map `{ "<source>": { ... } }` -> migrate automatically.
    Ok(SessionStore {
        sessions: obj.clone(),
        migrated_from: (!obj.is_empty()).then(|| "legacy_unversioned".to_owned()),
    })
}

fn save_session_store(path: &Path, store: &SessionStore) -> Result<(), String> {
    let envelope = json!({
        "contract": SESSION_CONTRACT,
        "schema_version": SESSION_SCHEMA_VERSION,
        "sessions": store.sessions,
    });
    let text = serde_json::to_string_pretty(&envelope).map_err(|e| e.to_string())?;
    crate::render_queue::write_atomic(path, &(text + "\n"))
}

struct KeymapStore {
    aliases: BTreeMap<String, String>,
    migrated_from: Option<String>,
}

fn read_keymap_store(path: &Path) -> Result<KeymapStore, String> {
    let raw = match fs::read_to_string(path) {
        Ok(text) => serde_json::from_str::<Value>(&text)
            .map_err(|e| format!("{}: {e}", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(KeymapStore {
                aliases: BTreeMap::new(),
                migrated_from: None,
            });
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let obj = raw
        .as_object()
        .ok_or_else(|| format!("{}: expected JSON object", path.display()))?;
    if let Some(ver) = obj.get("schema_version") {
        let ver_num = ver
            .as_u64()
            .ok_or_else(|| format!("{}: invalid schema_version", path.display()))?;
        if ver_num == 0 || ver_num > KEYMAP_SCHEMA_VERSION {
            return Err(format!(
                "{}: unsupported keymap schema {ver_num}",
                path.display()
            ));
        }
        let table = obj
            .get("aliases")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{}: missing aliases table", path.display()))?;
        let aliases = table
            .iter()
            .filter_map(|(k, v)| v.as_str().map(|t| (k.clone(), t.to_owned())))
            .collect();
        let migrated_from = (ver_num < KEYMAP_SCHEMA_VERSION)
            .then(|| format!("schema_{ver_num}"));
        return Ok(KeymapStore {
            aliases,
            migrated_from,
        });
    }
    // Legacy unversioned keymap `{ "ok": "enter" }` -> migrate automatically.
    let aliases: BTreeMap<String, String> = obj
        .iter()
        .filter_map(|(k, v)| v.as_str().map(|t| (k.clone(), t.to_owned())))
        .collect();
    let migrated_from = (!aliases.is_empty()).then(|| "legacy_unversioned".to_owned());
    Ok(KeymapStore {
        aliases,
        migrated_from,
    })
}

fn save_keymap_store(path: &Path, store: &KeymapStore) -> Result<(), String> {
    let envelope = json!({
        "contract": KEYMAP_CONTRACT,
        "schema_version": KEYMAP_SCHEMA_VERSION,
        "aliases": store.aliases,
    });
    let text = serde_json::to_string_pretty(&envelope).map_err(|e| e.to_string())?;
    crate::render_queue::write_atomic(path, &(text + "\n"))
}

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
    if let Some(menu) = disc.pci_menu() {
        let max_btn = menu.buttons.len().max(1);
        if session.highlighted_button < 1 || session.highlighted_button > max_btn {
            session.highlighted_button = 1;
        }
    }
}

fn effective_keymap(dir: &Path) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    map.insert("select".to_owned(), "enter".to_owned());
    if let Ok(store) = read_keymap_store(&dir.join("dvd-remote-keymap.json")) {
        map.extend(store.aliases);
    }
    map
}

fn keymap_operation(input: &Value, dir: &Path, contract_version: u64) -> Result<Value, String> {
    let mode = input
        .get("keymap")
        .and_then(Value::as_str)
        .unwrap_or("load");
    let path = dir.join("dvd-remote-keymap.json");
    match mode {
        "load" => {
            let store = read_keymap_store(&path)?;
            let mut map = BTreeMap::new();
            map.insert("select".to_owned(), "enter".to_owned());
            map.extend(store.aliases);
            let mut report = json!({
                "operation": "dvd_remote",
                "contract": CONTRACT_NAME,
                "contract_version": contract_version,
                "supported_contract_versions": SUPPORTED_CONTRACT_VERSIONS,
                "action": "keymap",
                "keymap": map,
                "keymap_schema_version": KEYMAP_SCHEMA_VERSION,
            });
            if let Some(from) = store.migrated_from {
                report["migrated_from"] = json!(from);
            }
            Ok(report)
        }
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
            if !is_known_button(button) {
                return Err(format!("Unknown button \"{button}\""));
            }
            let _lock = state_lock(dir, "dvd-remote-keymap.lock")?;
            let mut store = read_keymap_store(&path)?;
            store.aliases.insert(alias.to_owned(), button.to_owned());
            save_keymap_store(&path, &store)?;
            let mut map = BTreeMap::new();
            map.insert("select".to_owned(), "enter".to_owned());
            map.extend(store.aliases);
            let mut report = json!({
                "operation": "dvd_remote",
                "contract": CONTRACT_NAME,
                "contract_version": contract_version,
                "supported_contract_versions": SUPPORTED_CONTRACT_VERSIONS,
                "action": "keymap",
                "keymap": map,
                "keymap_schema_version": KEYMAP_SCHEMA_VERSION,
            });
            if let Some(from) = store.migrated_from {
                report["migrated_from"] = json!(from);
            }
            Ok(report)
        }
        other => Err(format!("Unknown keymap mode \"{other}\"")),
    }
}

/// A disc the remote drives, loaded from a directory, ISO/IMG image, or optical drive.
struct Disc {
    medium: DiscMedium,
    source: PathBuf,
    root: PathBuf,
    format: &'static str,
    dvd: Option<DvdDisc>,
    bluray: Option<BlurayDisc>,
}

struct DvdDisc {
    summary: DvdSummary,
    vmg_bytes: Vec<u8>,
    vts_ifos: BTreeMap<u8, Vec<u8>>,
    subtitles: BTreeMap<u8, Vec<String>>,
    pci_menu: Option<PciMenu>,
    pgc_vm_commands: BTreeMap<(u8, u8), Vec<[u8; 8]>>,
}

struct BlurayDisc {
    playlists: Vec<MoviePlaylist>,
    playlist_numbers: BTreeMap<u16, usize>,
    title_order: Vec<usize>,
    movie_objects: BlurayMovieObjects,
}

impl Disc {
    fn open(source: &Path) -> Result<Disc, String> {
        let medium = DiscMedium::open(source)?;
        let canonical = medium.source().to_path_buf();
        if medium.has_dvd() {
            let dvd = DvdDisc::open(&medium)?;
            let root = medium.structure_root("VIDEO_TS");
            return Ok(Disc {
                medium,
                source: canonical,
                root,
                format: "dvd",
                dvd: Some(dvd),
                bluray: None,
            });
        }
        if medium.has_bluray() {
            let bluray = BlurayDisc::open(&medium)?;
            let root = medium.structure_root("BDMV");
            return Ok(Disc {
                medium,
                source: canonical,
                root,
                format: "bluray",
                dvd: None,
                bluray: Some(bluray),
            });
        }
        Err(format!(
            "no DVD or Blu-ray structure found at {}",
            source.display()
        ))
    }

    fn pci_menu(&self) -> Option<&PciMenu> {
        self.dvd.as_ref()?.pci_menu.as_ref()
    }

    fn has_bluray_popup_menu(&self, title: u32) -> bool {
        let Some(playlist) = self.bluray_playlist_for(title) else {
            return false;
        };
        playlist.playback_type == 2
            || playlist.sub_paths.iter().any(|sp| sp.kind == 7)
            || playlist
                .play_items
                .iter()
                .flat_map(|item| item.streams.iter())
                .any(|s| s.group == StreamGroup::InteractiveGraphic)
    }

    fn dvd_playback_parts(
        &self,
        title: u32,
    ) -> (Option<&TitleSummary>, Option<&[u8]>, Option<&[u8]>) {
        let Some(dvd) = self.dvd.as_ref() else {
            return (None, None, None);
        };
        let summary = dvd
            .summary
            .titles
            .iter()
            .find(|t| u32::from(t.title_number) == title);
        let vts = summary.and_then(|t| dvd.vts_ifos.get(&t.vts_number).map(Vec::as_slice));
        (summary, Some(dvd.vmg_bytes.as_slice()), vts)
    }

    fn bluray_playlist_for(&self, title: u32) -> Option<&MoviePlaylist> {
        let bd = self.bluray.as_ref()?;
        let slot = bd.title_order.get(title.saturating_sub(1) as usize).copied()?;
        bd.playlists.get(slot)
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

    fn title_duration_ms(&self, number: u32) -> u64 {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => self
                .dvd_title(number)
                .and_then(|title| {
                    let vts = dvd.vts_ifos.get(&title.vts_number)?;
                    read_dvd_title_chapters_from_bytes(&dvd.vmg_bytes, vts, title)
                        .ok()
                        .map(|c| c.duration_ms)
                })
                .unwrap_or(0),
            (None, Some(bluray)) => bluray
                .title_order
                .get(number.saturating_sub(1) as usize)
                .copied()
                .map(|idx| bluray.playlists[idx].duration_ms())
                .unwrap_or(0),
            (None, None) => 0,
        }
    }

    fn chapter_start_ms(&self, number: u32, chapter: u32) -> u64 {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => match self.dvd_title(number) {
                Some(title) => dvd
                    .vts_ifos
                    .get(&title.vts_number)
                    .and_then(|vts| {
                        read_dvd_title_chapters_from_bytes(&dvd.vmg_bytes, vts, title).ok()
                    })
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

    /// Identify a leading short silent/warning intro title that precedes a real feature title.
    fn leading_warning_title(&self) -> Option<u32> {
        let count = self.title_count();
        if count < 2 {
            return None;
        }
        let first_dur = self.title_duration_ms(1);
        let first_audio = self.title_audio_count(1);
        let first_chapters = self.title_chapters(1);
        let longer_exists = (2..=count as u32)
            .any(|t| self.title_duration_ms(t) > first_dur.saturating_mul(2).max(20_000));
        if first_dur > 0
            && first_dur <= 15_000
            && first_chapters == 1
            && first_audio == 0
            && longer_exists
        {
            return Some(1);
        }
        None
    }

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
            (None, Some(bluray)) => bluray
                .title_order
                .iter()
                .enumerate()
                .map(|(slot, &index)| {
                    let number = slot + 1;
                    let playlist = &bluray.playlists[index];
                    let audio: Vec<Value> = stream_languages(playlist, StreamGroup::Audio)
                        .into_iter()
                        .enumerate()
                        .map(|(position, language)| {
                            json!({"index": position + 1, "language": language})
                        })
                        .collect();
                    let subtitles =
                        stream_languages(playlist, StreamGroup::PresentationGraphic).len();
                    let angles = playlist
                        .play_items
                        .iter()
                        .map(|item| item.angles.len())
                        .max()
                        .unwrap_or(1)
                        .max(1) as u32;
                    let has_ig = playlist.playback_type == 2
                        || playlist.sub_paths.iter().any(|sp| sp.kind == 7)
                        || playlist
                            .play_items
                            .iter()
                            .flat_map(|item| item.streams.iter())
                            .any(|s| s.group == StreamGroup::InteractiveGraphic);
                    json!({
                        "title": number,
                        "chapters": playlist.chapter_positions_ms().len().max(1),
                        "angles": angles,
                        "aspect": if playlist.is_widescreen() { "16:9" } else { "4:3" },
                        "audio_tracks": audio,
                        "subtitle_tracks": subtitles,
                        "menu": has_ig,
                        "popup_menu": playlist.sub_paths.iter().any(|sp| sp.kind == 7)
                            || playlist
                                .play_items
                                .iter()
                                .flat_map(|item| item.streams.iter())
                                .any(|s| s.group == StreamGroup::InteractiveGraphic),
                        "duration_ms": playlist.duration_ms(),
                    })
                })
                .collect(),
            (None, None) => Vec::new(),
        }
    }

    fn title_detail(&self, number: u32) -> Option<Value> {
        match (self.dvd.as_ref(), self.bluray.as_ref()) {
            (Some(dvd), _) => {
                let title = self.dvd_title(number)?;
                let vts = dvd.vts_ifos.get(&title.vts_number)?;
                let chapters =
                    read_dvd_title_chapters_from_bytes(&dvd.vmg_bytes, vts, title).ok()?;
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
    fn open(medium: &DiscMedium) -> Result<DvdDisc, String> {
        let vmg_bytes = medium.read_file("VIDEO_TS/VIDEO_TS.IFO")?;
        let mut vts_ifos = BTreeMap::new();
        let summary = read_dvd_structure_with(|name| {
            if name.eq_ignore_ascii_case("VIDEO_TS.IFO") {
                return Ok(vmg_bytes.clone());
            }
            let bytes = medium.read_file(&format!("VIDEO_TS/{name}"))?;
            if let Some(num) = name
                .strip_prefix("VTS_")
                .and_then(|s| s.get(..2))
                .and_then(|s| s.parse::<u8>().ok())
            {
                vts_ifos.insert(num, bytes.clone());
            }
            Ok(bytes)
        })?;

        let mut subtitles = BTreeMap::new();
        let mut pgc_vm_commands = BTreeMap::new();
        for (&vts_number, bytes) in &vts_ifos {
            let languages = subtitle_languages(bytes);
            if !languages.is_empty() {
                subtitles.insert(vts_number, languages);
            }
            for title in summary
                .titles
                .iter()
                .filter(|t| t.vts_number == vts_number)
            {
                let pgc_num = title.vts_title_number.max(1);
                let cmds = extract_pgc_pre_commands(bytes, usize::from(pgc_num));
                if !cmds.is_empty() {
                    pgc_vm_commands.insert((vts_number, pgc_num), cmds);
                }
            }
        }

        // Parse real PCI navigation buttons from VIDEO_TS.VOB (or VTS_01_0.VOB) if present.
        let pci_menu = ["VIDEO_TS/VIDEO_TS.VOB", "VIDEO_TS/VTS_01_0.VOB"]
            .into_iter()
            .find_map(|rel| {
                medium
                    .read_range(rel, 0, 512 * 1024)
                    .ok()
                    .and_then(|bytes| PciMenu::parse(&bytes))
            });

        Ok(DvdDisc {
            summary,
            vmg_bytes,
            vts_ifos,
            subtitles,
            pci_menu,
            pgc_vm_commands,
        })
    }
}

fn extract_pgc_pre_commands(vts: &[u8], pgc_num: usize) -> Vec<[u8; 8]> {
    let Some(pgci_sec) = vts
        .get(0xCC..0xD0)
        .and_then(|b| b.try_into().ok())
        .map(u32::from_be_bytes)
    else {
        return Vec::new();
    };
    let pgci_base = (pgci_sec as usize).saturating_mul(2048);
    if pgci_base == 0 || pgci_base + 8 + pgc_num * 8 > vts.len() {
        return Vec::new();
    }
    let nr_pgcs = u16::from_be_bytes([vts[pgci_base], vts[pgci_base + 1]]) as usize;
    if pgc_num == 0 || pgc_num > nr_pgcs {
        return Vec::new();
    }
    let srp = pgci_base + 8 + (pgc_num - 1) * 8;
    let pgc_rel = u32::from_be_bytes(vts[srp + 4..srp + 8].try_into().unwrap()) as usize;
    let pgc_pos = pgci_base + pgc_rel;
    if pgc_pos + 0xE6 > vts.len() {
        return Vec::new();
    }
    let cmd_off = u16::from_be_bytes([vts[pgc_pos + 0xE4], vts[pgc_pos + 0xE5]]) as usize;
    if cmd_off == 0 || pgc_pos + cmd_off + 8 > vts.len() {
        return Vec::new();
    }
    let pre_count =
        u16::from_be_bytes([vts[pgc_pos + cmd_off], vts[pgc_pos + cmd_off + 1]]) as usize;
    let mut out = Vec::with_capacity(pre_count.min(128));
    for i in 0..pre_count.min(128) {
        let at = pgc_pos + cmd_off + 8 + i * 8;
        if at + 8 > vts.len() {
            break;
        }
        let mut cmd = [0u8; 8];
        cmd.copy_from_slice(&vts[at..at + 8]);
        out.push(cmd);
    }
    out
}

impl BlurayDisc {
    fn open(medium: &DiscMedium) -> Result<Self, String> {
        let mut playlists = Vec::new();
        let mut playlist_numbers = BTreeMap::new();
        for rel in medium.list_files("BDMV/PLAYLIST", "mpls") {
            let bytes = medium.read_file(&rel)?;
            if let Some(number) = Path::new(&rel)
                .file_stem()
                .and_then(|stem| stem.to_str())
                .and_then(|stem| stem.parse::<u16>().ok())
            {
                playlist_numbers.insert(number, playlists.len());
            }
            playlists.push(parse_playlist(&bytes).map_err(|e| format!("{rel}: {e}"))?);
        }

        let index = if medium.has_file("BDMV/index.bdmv") {
            let bytes = medium.read_file("BDMV/index.bdmv")?;
            Some(parse_title_index(&bytes)?)
        } else {
            None
        };

        let movie_objects = if medium.has_file("BDMV/MovieObject.bdmv") {
            medium
                .read_file("BDMV/MovieObject.bdmv")
                .ok()
                .and_then(|b| BlurayMovieObjects::parse(&b).ok())
                .unwrap_or_default()
        } else {
            BlurayMovieObjects::default()
        };

        let mut title_order = Vec::new();
        if let Some(ref idx) = index {
            for title in idx.titles.iter().filter(|title| title.names_playlist()) {
                let number = title.playlist_ref;
                if let Some(slot) = playlist_numbers.get(&number).copied().or_else(|| {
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
            playlists,
            playlist_numbers,
            title_order,
            movie_objects,
        })
    }
}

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

struct PressClockChange {
    reset_clock: bool,
    freeze_clock_now: bool,
    resume_clock_now: bool,
}

impl PressClockChange {
    const NONE: Self = Self {
        reset_clock: false,
        freeze_clock_now: false,
        resume_clock_now: false,
    };
}

/// The running remote: one disc, one session, one VM, one keymap, one settings read.
struct Remote {
    disc: Disc,
    session: Session,
    vm: DvdVm,
    keymap: BTreeMap<String, String>,
    settings: Settings,
    is_fresh_session: bool,
}

impl Remote {
    fn open(disc: Disc, dir: &Path, settings: Settings, existing: Option<&Value>) -> Remote {
        let keymap = effective_keymap(dir);
        let is_fresh_session = existing.is_none();
        let mut session = existing.map(Session::from_value).unwrap_or_else(Session::fresh);
        clamp_session(&disc, &mut session);
        let mut vm = DvdVm::default();
        vm.commands_executed = session.vm_commands_executed;
        vm.last_command = session.last_vm_command.clone();
        vm.gprm = session.gprm;
        vm.sync_sprms(
            session.current_title,
            session.current_chapter,
            session.current_angle,
            session.current_audio,
            session.current_subtitle,
            session.highlighted_button,
        );
        Remote {
            disc,
            session,
            vm,
            keymap,
            settings,
            is_fresh_session,
        }
    }

    fn apply_auto_skip_warnings(&mut self) {
        if let Some(warning_title) = self.disc.leading_warning_title() {
            if self.session.current_title == warning_title && self.disc.title_count() > 1 {
                self.session.current_title = warning_title + 1;
                self.session.current_chapter = 1;
                self.session.position_ms = self
                    .disc
                    .chapter_start_ms(self.session.current_title, 1);
                self.session.warnings_skipped = self.session.warnings_skipped.saturating_add(1);
                self.vm.last_command = Some(format!("SKIP_WARNING_TITLE({warning_title})"));
            }
        }
        if let Some(dvd) = self.disc.dvd.as_ref() {
            if !dvd.summary.menu_vm_commands.is_empty() && self.session.warnings_skipped == 0 {
                self.session.warnings_skipped = self.session.warnings_skipped.saturating_add(1);
            }
        }
    }

    fn press(&mut self, button: &str) -> Result<PressClockChange, String> {
        match button {
            "up" => {
                self.move_highlight(MenuDirection::Up)?;
                Ok(PressClockChange::NONE)
            }
            "down" => {
                self.move_highlight(MenuDirection::Down)?;
                Ok(PressClockChange::NONE)
            }
            "left" => {
                self.move_highlight(MenuDirection::Left)?;
                Ok(PressClockChange::NONE)
            }
            "right" => {
                self.move_highlight(MenuDirection::Right)?;
                Ok(PressClockChange::NONE)
            }
            "title" => {
                self.select_title(1)?;
                Ok(PressClockChange {
                    reset_clock: true,
                    ..PressClockChange::NONE
                })
            }
            "enter" | "select" => self.enter(),
            "menu" => {
                if self.session.in_title
                    && self.disc.has_bluray_popup_menu(self.session.current_title)
                {
                    if self.session.menu_domain == MenuDomain::PopupMenu {
                        self.session.menu_domain = MenuDomain::None;
                        self.session.menu_open = false;
                    } else {
                        self.session.menu_domain = MenuDomain::PopupMenu;
                        self.session.menu_open = true;
                        self.session.highlighted_button = self.session.current_chapter as usize;
                    }
                    Ok(PressClockChange::NONE)
                } else {
                    self.open_menu(MenuDomain::TitleMenu)?;
                    Ok(PressClockChange::NONE)
                }
            }
            "top_menu" => {
                self.open_menu(MenuDomain::TitleMenu)?;
                Ok(PressClockChange::NONE)
            }
            "popup_menu" => {
                if self.session.in_title {
                    if self.session.menu_domain == MenuDomain::PopupMenu {
                        self.session.menu_domain = MenuDomain::None;
                        self.session.menu_open = false;
                    } else {
                        self.session.menu_domain = MenuDomain::PopupMenu;
                        self.session.menu_open = true;
                        self.session.highlighted_button = self.session.current_chapter as usize;
                    }
                } else {
                    self.open_menu(MenuDomain::PopupMenu)?;
                }
                Ok(PressClockChange::NONE)
            }
            "root_menu" => {
                self.open_menu(MenuDomain::RootMenu)?;
                Ok(PressClockChange::NONE)
            }
            "chapter_menu" => {
                self.open_menu(MenuDomain::ChapterMenu)?;
                Ok(PressClockChange::NONE)
            }
            "audio_menu" => {
                self.open_menu(MenuDomain::AudioMenu)?;
                Ok(PressClockChange::NONE)
            }
            "subtitle_menu" => {
                self.open_menu(MenuDomain::SubtitleMenu)?;
                Ok(PressClockChange::NONE)
            }
            "angle_menu" => {
                self.open_menu(MenuDomain::AngleMenu)?;
                Ok(PressClockChange::NONE)
            }
            "stop" => {
                self.open_menu(MenuDomain::TitleMenu)?;
                self.session.position_ms = 0;
                Ok(PressClockChange {
                    reset_clock: true,
                    ..PressClockChange::NONE
                })
            }
            "next" => {
                self.step_chapter(1);
                Ok(PressClockChange {
                    reset_clock: self.session.in_title,
                    ..PressClockChange::NONE
                })
            }
            "previous" => {
                self.step_chapter(-1);
                Ok(PressClockChange {
                    reset_clock: self.session.in_title,
                    ..PressClockChange::NONE
                })
            }
            "angle" => {
                self.cycle_angle()?;
                Ok(PressClockChange::NONE)
            }
            "audio" => {
                self.cycle_audio()?;
                Ok(PressClockChange::NONE)
            }
            "subtitle" => {
                self.cycle_subtitle()?;
                Ok(PressClockChange::NONE)
            }
            "play" => self.play(),
            "pause" => Ok(self.pause()),
            other => Err(format!("Unknown button \"{other}\"")),
        }
    }

    fn move_highlight(&mut self, dir: MenuDirection) -> Result<(), String> {
        if !self.session.menu_open {
            return Ok(());
        }
        // Blu-ray / title pop-up menu navigates chapter buttons while staying in title.
        if self.session.menu_domain == MenuDomain::PopupMenu && self.session.in_title {
            let count = self.disc.title_chapters(self.session.current_title).max(1) as usize;
            let cur = self.session.highlighted_button.saturating_sub(1).min(count - 1);
            let next = match dir {
                MenuDirection::Up | MenuDirection::Left => (cur + count - 1) % count + 1,
                MenuDirection::Down | MenuDirection::Right => (cur + 1) % count + 1,
            };
            self.session.highlighted_button = next;
            self.vm.sync_sprms(
                self.session.current_title,
                self.session.current_chapter,
                self.session.current_angle,
                self.session.current_audio,
                self.session.current_subtitle,
                self.session.highlighted_button,
            );
            return Ok(());
        }

        // Authored DVD PCI menu button navigation follows real PCI neighbor links.
        if let Some(pci) = self.disc.pci_menu().cloned() {
            let next_btn = pci.navigate(self.session.highlighted_button, dir);
            self.session.highlighted_button = next_btn;
            if let Some(btn) = pci.button(next_btn) {
                if let Some((target_title, _)) = DvdVm::preview_target(&btn.command) {
                    if target_title >= 1 && target_title as usize <= self.disc.title_count() {
                        if target_title != self.session.current_title {
                            self.change_title(target_title);
                        }
                    }
                }
            }
            self.vm.sync_sprms(
                self.session.current_title,
                self.session.current_chapter,
                self.session.current_angle,
                self.session.current_audio,
                self.session.current_subtitle,
                self.session.highlighted_button,
            );
            return Ok(());
        }

        // Fallback title menu cycles disc titles.
        let delta = match dir {
            MenuDirection::Up | MenuDirection::Left => -1,
            MenuDirection::Down | MenuDirection::Right => 1,
        };
        self.select_title(delta)
    }

    fn select_title(&mut self, delta: i32) -> Result<(), String> {
        let count = self.disc.title_count();
        if count == 0 {
            return Err("the disc carries no titles".to_owned());
        }
        let next = (i64::from(self.session.current_title) + i64::from(delta) - 1)
            .rem_euclid(count as i64)
            + 1;
        self.change_title(next as u32);
        if let Some(pci) = self.disc.pci_menu() {
            if let Some(btn) = pci.buttons.iter().find(|b| {
                DvdVm::preview_target(&b.command).is_some_and(|(t, _)| t == next as u32)
            }) {
                self.session.highlighted_button = usize::from(btn.number);
            }
        }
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

    fn anchor_title(&mut self) -> Result<(), String> {
        self.apply_title_defaults();
        self.session.in_title = true;
        self.session.menu_open = false;
        self.session.menu_domain = MenuDomain::None;
        self.session.paused = false;
        self.execute_title_entry_vm()?;
        self.vm.sync_sprms(
            self.session.current_title,
            self.session.current_chapter,
            self.session.current_angle,
            self.session.current_audio,
            self.session.current_subtitle,
            self.session.highlighted_button,
        );
        Ok(())
    }

    fn execute_title_entry_vm(&mut self) -> Result<(), String> {
        // Execute DVD PGC pre-commands or Blu-ray MovieObject HDMV commands on title start.
        if let Some(dvd) = self.disc.dvd.as_ref() {
            if let Some(title) = self.disc.dvd_title(self.session.current_title) {
                let key = (title.vts_number, title.vts_title_number.max(1));
                if let Some(cmds) = dvd.pgc_vm_commands.get(&key).cloned() {
                    let effect = self.vm.execute(&cmds)?;
                    self.apply_non_interrupting_vm_effect(effect);
                }
            }
        } else if let Some(bd) = self.disc.bluray.as_ref() {
            let obj_idx = self.session.current_title.saturating_sub(1) as usize;
            let effect = bd.movie_objects.execute_object(obj_idx, &mut self.vm)?;
            match effect {
                Some(HdmvEffect::PlayPlaylist { playlist, mark }) => {
                    if let Some(&slot) = bd.playlist_numbers.get(&playlist) {
                        if let Some(title_pos) = bd.title_order.iter().position(|&s| s == slot) {
                            self.session.current_title = (title_pos + 1) as u32;
                        }
                    }
                    if let Some(ch) = mark {
                        let max_ch = self.disc.title_chapters(self.session.current_title);
                        self.session.current_chapter = ch.clamp(1, max_ch);
                        self.session.position_ms = self.disc.chapter_start_ms(
                            self.session.current_title,
                            self.session.current_chapter,
                        );
                    }
                }
                Some(HdmvEffect::JumpTitle(title)) => {
                    if title >= 1 && title as usize <= self.disc.title_count() {
                        self.session.current_title = title;
                        self.session.current_chapter = 1;
                        self.session.position_ms = self.disc.chapter_start_ms(title, 1);
                    }
                }
                Some(HdmvEffect::JumpMark(mark)) => {
                    let max_ch = self.disc.title_chapters(self.session.current_title);
                    self.session.current_chapter = mark.clamp(1, max_ch);
                    self.session.position_ms = self.disc.chapter_start_ms(
                        self.session.current_title,
                        self.session.current_chapter,
                    );
                }
                Some(HdmvEffect::SetStreams {
                    audio,
                    subtitle,
                    angle,
                }) => {
                    self.apply_non_interrupting_vm_effect(VmEffect::SetStreams {
                        audio,
                        subtitle,
                        angle,
                    });
                }
                Some(HdmvEffect::TerminatePlaylist) => {
                    self.session.in_title = false;
                    self.session.menu_open = true;
                    self.session.menu_domain = MenuDomain::TitleMenu;
                }
                Some(HdmvEffect::JumpObject(_)) | Some(HdmvEffect::Resume) | None => {}
            }
        }
        Ok(())
    }

    fn apply_non_interrupting_vm_effect(&mut self, effect: VmEffect) {
        match effect {
            VmEffect::SetStreams {
                audio,
                subtitle,
                angle,
            } => {
                if let Some(a) = audio {
                    if a >= 1 && a <= self.disc.title_audio_count(self.session.current_title) {
                        self.session.current_audio = a;
                    }
                }
                if let Some(s) = subtitle {
                    if s <= self.disc.title_subtitle_count(self.session.current_title) {
                        self.session.current_subtitle = s;
                    }
                }
                if let Some(ang) = angle {
                    if ang >= 1 && ang <= self.disc.title_angles(self.session.current_title) {
                        self.session.current_angle = ang;
                    }
                }
            }
            VmEffect::HighlightButton(btn) => {
                self.session.highlighted_button = btn.max(1);
            }
            _ => {}
        }
    }

    fn enter(&mut self) -> Result<PressClockChange, String> {
        if !self.session.menu_open {
            return Ok(PressClockChange::NONE);
        }
        if self.disc.title_count() == 0 {
            return Err("the disc carries no titles".to_owned());
        }
        // Blu-ray pop-up menu activation jumps to the highlighted chapter & closes pop-up.
        if self.session.menu_domain == MenuDomain::PopupMenu && self.session.in_title {
            let max_ch = self.disc.title_chapters(self.session.current_title);
            let ch = (self.session.highlighted_button as u32).clamp(1, max_ch);
            self.session.current_chapter = ch;
            self.session.position_ms = self.disc.chapter_start_ms(self.session.current_title, ch);
            self.session.menu_domain = MenuDomain::None;
            self.session.menu_open = false;
            return Ok(PressClockChange {
                reset_clock: true,
                ..PressClockChange::NONE
            });
        }

        // Execute authored DVD PCI menu button VM command when present.
        let button_cmd = self
            .disc
            .pci_menu()
            .and_then(|menu| menu.button(self.session.highlighted_button))
            .map(|btn| btn.command);
        if let Some(cmd) = button_cmd {
            let effect = self.vm.execute(&[cmd])?;
            match effect {
                VmEffect::JumpTitle { title, chapter } => {
                    if title >= 1 && title as usize <= self.disc.title_count() {
                        // Preserve any explicit menu choices if the button targets the current title.
                        if title != self.session.current_title {
                            self.session.current_title = title;
                            self.session.selected = MenuSelection::default();
                        }
                        if let Some(ch) = chapter {
                            let max_ch = self.disc.title_chapters(self.session.current_title);
                            if !self.session.selected.chapter {
                                self.session.current_chapter = ch.clamp(1, max_ch);
                                self.session.selected.chapter = true;
                            }
                        }
                    }
                    self.anchor_title()?;
                    return Ok(PressClockChange {
                        reset_clock: true,
                        ..PressClockChange::NONE
                    });
                }
                VmEffect::JumpChapter(ch) => {
                    let max_ch = self.disc.title_chapters(self.session.current_title);
                    self.session.current_chapter = ch.clamp(1, max_ch);
                    self.session.selected.chapter = true;
                    self.anchor_title()?;
                    return Ok(PressClockChange {
                        reset_clock: true,
                        ..PressClockChange::NONE
                    });
                }
                VmEffect::JumpCell(cell) => {
                    let max_ch = self.disc.title_chapters(self.session.current_title);
                    self.session.current_chapter = cell.clamp(1, max_ch);
                    self.session.selected.chapter = true;
                    self.anchor_title()?;
                    return Ok(PressClockChange {
                        reset_clock: true,
                        ..PressClockChange::NONE
                    });
                }
                VmEffect::JumpMenu(domain) => {
                    self.open_menu(domain)?;
                    return Ok(PressClockChange::NONE);
                }
                VmEffect::Exit => {
                    self.open_menu(MenuDomain::TitleMenu)?;
                    self.session.position_ms = 0;
                    return Ok(PressClockChange {
                        reset_clock: true,
                        ..PressClockChange::NONE
                    });
                }
                VmEffect::SetStreams {
                    audio,
                    subtitle,
                    angle,
                } => {
                    self.apply_non_interrupting_vm_effect(VmEffect::SetStreams {
                        audio,
                        subtitle,
                        angle,
                    });
                    self.session.selected.audio |= audio.is_some();
                    self.session.selected.subtitle |= subtitle.is_some();
                    self.session.selected.angle |= angle.is_some();
                    return Ok(PressClockChange::NONE);
                }
                VmEffect::HighlightButton(btn) => {
                    self.session.highlighted_button = btn.max(1);
                    return Ok(PressClockChange::NONE);
                }
                VmEffect::ResumeTitle => {
                    self.anchor_title()?;
                    return Ok(PressClockChange {
                        reset_clock: true,
                        ..PressClockChange::NONE
                    });
                }
                VmEffect::None => {}
            }
        }

        self.anchor_title()?;
        Ok(PressClockChange {
            reset_clock: true,
            ..PressClockChange::NONE
        })
    }

    fn open_menu(&mut self, domain: MenuDomain) -> Result<(), String> {
        self.session.in_title = false;
        self.session.menu_open = true;
        self.session.menu_domain = domain;
        self.session.paused = false;
        // Align menu highlight to the button matching the current title if one exists.
        if let Some(pci) = self.disc.pci_menu() {
            if let Some(btn) = pci.buttons.iter().find(|b| {
                DvdVm::preview_target(&b.command)
                    .is_some_and(|(t, _)| t == self.session.current_title)
            }) {
                self.session.highlighted_button = usize::from(btn.number);
            } else {
                self.session.highlighted_button =
                    self.session.highlighted_button.clamp(1, pci.buttons.len().max(1));
            }
        }
        if let Some(dvd) = self.disc.dvd.as_ref() {
            if !self.settings.auto_skip_warnings && !dvd.summary.menu_vm_commands.is_empty() {
                let effect = self.vm.execute(&dvd.summary.menu_vm_commands)?;
                self.apply_non_interrupting_vm_effect(effect);
            }
        }
        Ok(())
    }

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

    fn play(&mut self) -> Result<PressClockChange, String> {
        if self.session.paused {
            self.session.paused = false;
            Ok(PressClockChange {
                resume_clock_now: true,
                ..PressClockChange::NONE
            })
        } else if !self.session.in_title && self.disc.title_count() > 0 {
            self.anchor_title()?;
            Ok(PressClockChange {
                reset_clock: true,
                ..PressClockChange::NONE
            })
        } else {
            Ok(PressClockChange::NONE)
        }
    }

    fn pause(&mut self) -> PressClockChange {
        if self.session.in_title {
            let now_paused = !self.session.paused;
            self.session.paused = now_paused;
            if now_paused {
                PressClockChange {
                    freeze_clock_now: true,
                    ..PressClockChange::NONE
                }
            } else {
                PressClockChange {
                    resume_clock_now: true,
                    ..PressClockChange::NONE
                }
            }
        } else {
            PressClockChange::NONE
        }
    }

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
            if let Some(pci) = self.disc.pci_menu() {
                if let Some(btn) = pci.buttons.iter().find(|b| {
                    DvdVm::preview_target(&b.command).is_some_and(|(t, _)| t == title as u32)
                }) {
                    self.session.highlighted_button = usize::from(btn.number);
                }
            }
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

    #[allow(clippy::too_many_arguments)]
    fn report(
        &self,
        action: &str,
        input: &Value,
        contract_version: u64,
        migrated_from: Option<&str>,
        playback: &PlaybackSnapshot,
        decoded_frame: Option<&DecodedFrame>,
        exported_frame_path: Option<&str>,
    ) -> Value {
        let mut report = Map::new();
        report.insert("operation".into(), json!("dvd_remote"));
        report.insert("contract".into(), json!(CONTRACT_NAME));
        report.insert("contract_version".into(), json!(contract_version));
        report.insert(
            "supported_contract_versions".into(),
            json!(SUPPORTED_CONTRACT_VERSIONS),
        );
        report.insert("session_schema_version".into(), json!(SESSION_SCHEMA_VERSION));
        if let Some(from) = migrated_from {
            report.insert("migrated_from".into(), json!(from));
        }
        report.insert("action".into(), json!(action));
        if action == "press" {
            if let Some(button) = input.get("button").and_then(Value::as_str) {
                report.insert("button".into(), json!(button));
            }
        }
        report.insert("source".into(), json!(self.disc.source.to_string_lossy()));
        report.insert(
            "source_kind".into(),
            json!(self.disc.medium.source_kind().as_str()),
        );
        report.insert("disc".into(), json!(self.disc.format));
        report.insert("root".into(), json!(self.disc.root.to_string_lossy()));
        report.insert("title_count".into(), json!(self.disc.title_count()));
        report.insert("titles".into(), Value::Array(self.disc.title_reports()));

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
        report.insert("menu_domain".into(), json!(view.menu_domain.as_str()));
        report.insert("highlighted_button".into(), json!(view.highlighted_button));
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
        report.insert("playback".into(), playback.to_json());
        if action == "frame" {
            if let Some(frame) = decoded_frame {
                let mut frame_obj = json!({
                    "width": frame.width,
                    "height": frame.height,
                    "digest": frame.digest,
                    "mean_luma": frame.mean_luma,
                    "pts_ms": frame.pts_ms,
                    "frame_index": frame.frame_index,
                });
                if let Some(out) = exported_frame_path {
                    frame_obj["output"] = json!(out);
                }
                report.insert("frame".into(), frame_obj);
            }
        }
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
        assert_eq!(inspect["playback"]["media_backed"], false);
        assert_eq!(inspect["playback"]["state"], "metadata_only");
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

    #[test]
    fn dvd_vm_executes_jump_set_stn_and_conditional_instructions() {
        let mut vm = DvdVm::default();
        // SetGPRM r2 = 5, SetSTN audio=2 sub=1 angle=2, JumpTT 2
        let cmds = [
            [0x71, 0x00, 0x00, 0x02, 0x00, 0x05, 0x00, 0x00],
            [0x51, 0x00, 0x00, 0x81, 0xC0, 0x82, 0x00, 0x00],
            [0x30, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00],
        ];
        let effect = vm.execute(&cmds).unwrap();
        assert_eq!(vm.gprm[2], 5);
        assert_eq!(vm.commands_executed, 3);
        assert_eq!(
            effect,
            VmEffect::JumpTitle {
                title: 2,
                chapter: None
            }
        );
    }
}
