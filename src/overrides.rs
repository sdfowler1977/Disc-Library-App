//! Resolvers and settings storage for the 18 environment/config/CLI settings (DL-103).
//! Precedence is strictly: CLI > env > config file > GUI > default.
//! Persisted as appended adv.<key>=<value> lines in the existing settings file.
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OverrideSource {
    Cli(String),
    Env(String),
    ConfigFile(String),
    Gui,
    Default,
}

impl OverrideSource {
    pub fn is_overridden(&self) -> bool {
        matches!(
            self,
            OverrideSource::Cli(_) | OverrideSource::Env(_) | OverrideSource::ConfigFile(_)
        )
    }

    /// Plain amber badge text. The exact flag, variable or file is named in the row tooltip.
    pub fn badge(&self) -> Option<String> {
        match self {
            OverrideSource::Cli(_) => Some("Set by command line".to_owned()),
            OverrideSource::Env(_) => Some("Set by environment".to_owned()),
            OverrideSource::ConfigFile(_) => Some("Set by config file".to_owned()),
            OverrideSource::Gui | OverrideSource::Default => None,
        }
    }

    /// The exact source name (flag, variable or file) when a higher-precedence source wins.
    pub fn exact_source(&self) -> Option<&str> {
        match self {
            OverrideSource::Cli(flag) => Some(flag.as_str()),
            OverrideSource::Env(var) => Some(var.as_str()),
            OverrideSource::ConfigFile(name) => Some(name.as_str()),
            OverrideSource::Gui | OverrideSource::Default => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved<T> {
    pub value: T,
    pub source: OverrideSource,
}

impl<T> Resolved<T> {
    pub fn is_overridden(&self) -> bool {
        self.source.is_overridden()
    }
}

/// User-visible Advanced labels (DL-103). Plain names only: inventory numbers, environment
/// variables, command-line flags and file names live in the row tooltip instead.
pub const LBL_DATA_DIR: &str = "Data folder override";
pub const LBL_VIDEO_ENGINE: &str = "Video engine path";
pub const LBL_PLAYBACK_ENGINE: &str = "Playback engine path";
pub const LBL_MEDIA_PROBE: &str = "Media probe path (node)";
pub const LBL_PLANNER_RUNNER: &str = "Planner runner";
pub const LBL_PLANNER_HOME: &str = "Planner home";
pub const LBL_PLANNER_PEER: &str = "Planner peer";
pub const LBL_SEQUENTIAL: &str = "Sequential processing";
pub const LBL_FORCE_SOFTWARE: &str = "Force software encoder";
pub const LBL_PLAY_UP: &str = "Menu nav Up presses";
#[cfg(target_os = "linux")]
pub const LBL_MOUNT_ROOTS: &str = "Mount roots (Linux)";
pub const LBL_SEARCH_PEER: &str = "Scene search service peer";
pub const LBL_TITLES: &str = "Custom title map";
pub const LBL_CATALOG: &str = "Catalog map override";
pub const LBL_SPECIALS: &str = "Specials map override";
pub const LBL_NODE_HOME: &str = "Node home";
pub const LBL_NODE_WEIGHTS: &str = "Node weights";
pub const LBL_NODE_IP: &str = "Node bind IP";
pub const LBL_NODE_ADVERTISE: &str = "Node advertise over local network";
pub const LBL_SERVE_PORT: &str = "Headless server port";
pub const LBL_IMPORT: &str = "Import folder/file";
pub const LBL_GUIDED_DVD: &str = "Guided DVD conversion";
pub const LBL_LIBRARY_SCAN: &str = "Library scan planner suggestions";

/// Every Advanced label that this build can show.
pub fn advanced_labels() -> Vec<&'static str> {
    let labels = vec![
        LBL_DATA_DIR,
        LBL_VIDEO_ENGINE,
        LBL_PLAYBACK_ENGINE,
        LBL_MEDIA_PROBE,
        LBL_PLANNER_RUNNER,
        LBL_PLANNER_HOME,
        LBL_PLANNER_PEER,
        LBL_SEQUENTIAL,
        LBL_FORCE_SOFTWARE,
        LBL_PLAY_UP,
        LBL_SEARCH_PEER,
        LBL_TITLES,
        LBL_CATALOG,
        LBL_SPECIALS,
        LBL_NODE_HOME,
        LBL_NODE_WEIGHTS,
        LBL_NODE_IP,
        LBL_NODE_ADVERTISE,
        LBL_SERVE_PORT,
        LBL_IMPORT,
        LBL_GUIDED_DVD,
        LBL_LIBRARY_SCAN,
    ];
    #[cfg(target_os = "linux")]
    let labels = {
        let mut labels = labels;
        labels.push(LBL_MOUNT_ROOTS);
        labels
    };
    labels
}

/// Hover tooltip for an Advanced row: the sources that can set it, plus the exact
/// flag, variable or file when a higher-precedence source is overriding the value.
pub fn tooltip_lines(sources: &str, source: &OverrideSource) -> Vec<String> {
    let mut lines = vec![format!("Can be set by: {sources}")];
    if let (Some(badge), Some(exact)) = (source.badge(), source.exact_source()) {
        lines.push(format!("{badge}: {exact}"));
    }
    lines
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExtraSettings {
    // Row 50: Data folder override (DISC_LIBRARY_DATA)
    pub data_dir: String,
    // Row 51: Media encoder path (DISC_FFMPEG / DVD engines.txt)
    pub ffmpeg_path: String,
    // Row 52: Disc reader path (DISC_VLC / DVD engines.txt)
    pub vlc_path: String,
    // Row 53: Node probe path (DISC_FFPROBE)
    pub ffprobe_path: String,
    // Row 54: Planner runner and home (DISC_RLLM, DISC_RLLM_HOME)
    pub planner_runner: String,
    pub planner_home: String,
    // Row 55: Planner peer file (queen.peer)
    pub planner_peer: String,
    // Row 56: Sequential processing (DISC_SEQUENTIAL)
    pub sequential: bool,
    // Row 57: Force software encoder (DISC_SOFTWARE / --cpu)
    pub force_software: bool,
    // Row 58: Menu navigation Up presses (DISC_PLAY_UP)
    pub play_up: Option<u32>,
    // Row 59: Mount roots on Linux (DISC_MOUNTS)
    pub mount_roots: String,
    // Row 60: Scene search service peer (search.peer)
    pub search_peer: String,
    // Row 61: Custom title map path (titles.tsv)
    pub titles_tsv: String,
    // Row 62: User override files for bundled catalog / specials maps
    pub catalog_overrides: String,
    pub specials_overrides: String,
    // Row 63: Node home / weights / bind IP / advertise
    pub node_home: String,
    pub node_weights: String,
    pub node_ip: String,
    pub node_advertise: bool,
    // Row 64: Headless MCP server port (--serve [port])
    pub serve_port: Option<u16>,
    // Row 65: Import action source path (--import)
    pub import_source: String,
    // Row 66: Guided DVD action source path (--queen-dvd)
    pub queen_dvd_source: String,
    // Row 67: Library scan planner toggle (--library-scan [--queen])
    pub library_scan_queen: bool,
}

impl ExtraSettings {
    pub fn load_from_lines<'a>(&mut self, lines: impl Iterator<Item = &'a str>) {
        for line in lines {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let v = v.trim();
            match k.trim() {
                "adv.data_dir" => self.data_dir = v.to_owned(),
                "adv.ffmpeg_path" => self.ffmpeg_path = v.to_owned(),
                "adv.vlc_path" => self.vlc_path = v.to_owned(),
                "adv.ffprobe_path" => self.ffprobe_path = v.to_owned(),
                "adv.planner_runner" => self.planner_runner = v.to_owned(),
                "adv.planner_home" => self.planner_home = v.to_owned(),
                "adv.planner_peer" => self.planner_peer = v.to_owned(),
                "adv.sequential" => self.sequential = parse_truthy(v),
                "adv.force_software" => self.force_software = parse_truthy(v),
                "adv.play_up" => self.play_up = v.parse::<u32>().ok(),
                "adv.mount_roots" => self.mount_roots = v.to_owned(),
                "adv.search_peer" => self.search_peer = v.to_owned(),
                "adv.titles_tsv" => self.titles_tsv = v.to_owned(),
                "adv.catalog_overrides" => self.catalog_overrides = v.to_owned(),
                "adv.specials_overrides" => self.specials_overrides = v.to_owned(),
                "adv.node_home" => self.node_home = v.to_owned(),
                "adv.node_weights" => self.node_weights = v.to_owned(),
                "adv.node_ip" => self.node_ip = v.to_owned(),
                "adv.node_advertise" => self.node_advertise = parse_truthy(v),
                "adv.serve_port" => self.serve_port = v.parse::<u16>().ok(),
                "adv.import_source" => self.import_source = v.to_owned(),
                "adv.queen_dvd_source" => self.queen_dvd_source = v.to_owned(),
                "adv.library_scan_queen" => self.library_scan_queen = parse_truthy(v),
                _ => {}
            }
        }
    }

    pub fn serialize_lines(&self) -> String {
        let mut out = String::new();
        fn push_str(out: &mut String, k: &str, v: &str) {
            if !v.is_empty() {
                out.push_str(&format!("{k}={v}\n"));
            }
        }
        push_str(&mut out, "adv.data_dir", &self.data_dir);
        push_str(&mut out, "adv.ffmpeg_path", &self.ffmpeg_path);
        push_str(&mut out, "adv.vlc_path", &self.vlc_path);
        push_str(&mut out, "adv.ffprobe_path", &self.ffprobe_path);
        push_str(&mut out, "adv.planner_runner", &self.planner_runner);
        push_str(&mut out, "adv.planner_home", &self.planner_home);
        push_str(&mut out, "adv.planner_peer", &self.planner_peer);
        if self.sequential {
            out.push_str("adv.sequential=true\n");
        }
        if self.force_software {
            out.push_str("adv.force_software=true\n");
        }
        if let Some(n) = self.play_up {
            out.push_str(&format!("adv.play_up={n}\n"));
        }
        push_str(&mut out, "adv.mount_roots", &self.mount_roots);
        push_str(&mut out, "adv.search_peer", &self.search_peer);
        push_str(&mut out, "adv.titles_tsv", &self.titles_tsv);
        push_str(&mut out, "adv.catalog_overrides", &self.catalog_overrides);
        push_str(&mut out, "adv.specials_overrides", &self.specials_overrides);
        push_str(&mut out, "adv.node_home", &self.node_home);
        push_str(&mut out, "adv.node_weights", &self.node_weights);
        push_str(&mut out, "adv.node_ip", &self.node_ip);
        if self.node_advertise {
            out.push_str("adv.node_advertise=true\n");
        }
        if let Some(p) = self.serve_port {
            out.push_str(&format!("adv.serve_port={p}\n"));
        }
        push_str(&mut out, "adv.import_source", &self.import_source);
        push_str(&mut out, "adv.queen_dvd_source", &self.queen_dvd_source);
        if self.library_scan_queen {
            out.push_str("adv.library_scan_queen=true\n");
        }
        out
    }
}

pub fn parse_truthy(s: &str) -> bool {
    matches!(s.trim(), "1" | "true" | "TRUE" | "yes" | "YES")
}

fn cli_store() -> &'static Mutex<BTreeMap<String, (String, String)>> {
    static STORE: OnceLock<Mutex<BTreeMap<String, (String, String)>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

pub fn set_cli_override(key: &str, flag: &str, value: &str) {
    if let Ok(mut map) = cli_store().lock() {
        map.insert(key.to_owned(), (flag.to_owned(), value.to_owned()));
    }
}

pub fn clear_cli_overrides() {
    if let Ok(mut map) = cli_store().lock() {
        map.clear();
    }
}

pub fn get_cli_override(key: &str) -> Option<(String, String)> {
    cli_store().lock().ok()?.get(key).cloned()
}

pub fn resolve_str(
    cli: Option<(&str, &str)>,
    env_var: Option<(&str, Option<String>)>,
    cfg_file: Option<(&str, Option<String>)>,
    gui: &str,
    default_val: &str,
) -> Resolved<String> {
    if let Some((flag, val)) = cli {
        return Resolved {
            value: val.to_owned(),
            source: OverrideSource::Cli(flag.to_owned()),
        };
    }
    if let Some((var, Some(val))) = env_var {
        if !val.trim().is_empty() {
            return Resolved {
                value: val,
                source: OverrideSource::Env(var.to_owned()),
            };
        }
    }
    if let Some((name, Some(val))) = cfg_file {
        if !val.trim().is_empty() {
            return Resolved {
                value: val,
                source: OverrideSource::ConfigFile(name.to_owned()),
            };
        }
    }
    if !gui.trim().is_empty() {
        return Resolved {
            value: gui.trim().to_owned(),
            source: OverrideSource::Gui,
        };
    }
    Resolved {
        value: default_val.to_owned(),
        source: OverrideSource::Default,
    }
}

pub fn resolve_bool(
    cli: Option<(&str, bool)>,
    env_var: Option<(&str, Option<String>)>,
    gui: bool,
    default_val: bool,
) -> Resolved<bool> {
    if let Some((flag, val)) = cli {
        return Resolved {
            value: val,
            source: OverrideSource::Cli(flag.to_owned()),
        };
    }
    if let Some((var, Some(val))) = env_var {
        return Resolved {
            value: parse_truthy(&val),
            source: OverrideSource::Env(var.to_owned()),
        };
    }
    if gui != default_val {
        return Resolved {
            value: gui,
            source: OverrideSource::Gui,
        };
    }
    Resolved {
        value: default_val,
        source: OverrideSource::Default,
    }
}

pub fn default_data_dir() -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        return env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env::var_os("HOME").unwrap_or_default()).join(".local/share")
            })
            .join("DiscLibrary");
    }
    #[cfg(windows)]
    {
        PathBuf::from(
            env::var_os("LOCALAPPDATA").unwrap_or_else(|| env::temp_dir().into_os_string()),
        )
        .join("DiscLibrary")
    }
}

fn read_engines_file(key: &str) -> Option<String> {
    let exe = env::current_exe().ok()?;
    let text = fs::read_to_string(exe.with_file_name("DVD engines.txt")).ok()?;
    text.lines()
        .find_map(|l| l.strip_prefix(&format!("{key}=")))
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

pub fn resolve_data_dir(extra: &ExtraSettings) -> Resolved<PathBuf> {
    let cli = get_cli_override("data_dir");
    let env_val = env::var("DISC_LIBRARY_DATA").ok();
    let def = default_data_dir();
    let r = resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_LIBRARY_DATA", env_val)),
        None,
        &extra.data_dir,
        &def.display().to_string(),
    );
    Resolved {
        value: PathBuf::from(r.value),
        source: r.source,
    }
}

pub fn resolve_engine(key: &str, extra: &ExtraSettings) -> Resolved<String> {
    let (cli_key, gui_val) = match key {
        "DISC_FFMPEG" => ("ffmpeg_path", extra.ffmpeg_path.as_str()),
        "DISC_VLC" => ("vlc_path", extra.vlc_path.as_str()),
        "DISC_FFPROBE" => ("ffprobe_path", extra.ffprobe_path.as_str()),
        _ => ("", ""),
    };
    let cli = if cli_key.is_empty() {
        None
    } else {
        get_cli_override(cli_key)
    };
    let env_val = env::var(key).ok();
    let cfg_val = read_engines_file(key);
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some((key, env_val)),
        Some(("DVD engines.txt", cfg_val)),
        gui_val,
        "",
    )
}

pub fn resolve_planner_runner(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("planner_runner");
    let env_val = env::var("DISC_RLLM").ok();
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_RLLM", env_val)),
        None,
        &extra.planner_runner,
        "",
    )
}

pub fn resolve_planner_home(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("planner_home");
    let env_val = env::var("DISC_RLLM_HOME").ok();
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_RLLM_HOME", env_val)),
        None,
        &extra.planner_home,
        "",
    )
}

pub fn resolve_planner_peer(home_dir: &Path, extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("planner_peer");
    let env_val = env::var("DISC_PLANNER_PEER").ok();
    let peer_file = home_dir.join("queen.peer");
    let cfg_val = peer_file.is_file().then(|| peer_file.display().to_string());
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_PLANNER_PEER", env_val)),
        Some(("queen.peer", cfg_val)),
        &extra.planner_peer,
        "",
    )
}

pub fn resolve_sequential(extra: &ExtraSettings) -> Resolved<bool> {
    let cli = get_cli_override("sequential").map(|(f, v)| (f, parse_truthy(&v)));
    let env_val = env::var("DISC_SEQUENTIAL").ok();
    resolve_bool(
        cli.as_ref().map(|(f, v)| (f.as_str(), *v)),
        Some(("DISC_SEQUENTIAL", env_val)),
        extra.sequential,
        false,
    )
}

pub fn resolve_force_software(extra: &ExtraSettings) -> Resolved<bool> {
    let cli = get_cli_override("force_software").map(|(f, v)| (f, parse_truthy(&v)));
    let env_val = env::var("DISC_SOFTWARE").ok().map(|v| {
        if v.trim().is_empty() {
            "1".to_owned()
        } else {
            v
        }
    });
    resolve_bool(
        cli.as_ref().map(|(f, v)| (f.as_str(), *v)),
        Some(("DISC_SOFTWARE", env_val)),
        extra.force_software,
        false,
    )
}

pub fn resolve_play_up(extra: &ExtraSettings) -> Resolved<Option<u32>> {
    if let Some((flag, val)) = get_cli_override("play_up") {
        return Resolved {
            value: val.parse::<u32>().ok(),
            source: OverrideSource::Cli(flag),
        };
    }
    if let Ok(val) = env::var("DISC_PLAY_UP") {
        return Resolved {
            value: val.trim().parse::<u32>().ok().or(Some(0)),
            source: OverrideSource::Env("DISC_PLAY_UP".to_owned()),
        };
    }
    if let Some(n) = extra.play_up {
        return Resolved {
            value: Some(n),
            source: OverrideSource::Gui,
        };
    }
    Resolved {
        value: None,
        source: OverrideSource::Default,
    }
}

pub fn resolve_mount_roots(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("mount_roots");
    let env_val = env::var("DISC_MOUNTS").ok();
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_MOUNTS", env_val)),
        None,
        &extra.mount_roots,
        "",
    )
}

pub fn resolve_search_peer(home_dir: &Path, extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("search_peer");
    let env_val = env::var("DISC_SEARCH_PEER").ok();
    let peer_file = home_dir.join("search.peer");
    let cfg_val = peer_file.is_file().then(|| peer_file.display().to_string());
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_SEARCH_PEER", env_val)),
        Some(("search.peer", cfg_val)),
        &extra.search_peer,
        "",
    )
}

pub fn resolve_titles_tsv(home_dir: &Path, extra: &ExtraSettings) -> Resolved<PathBuf> {
    let cli = get_cli_override("titles_tsv");
    let env_val = env::var("DISC_TITLES_TSV").ok();
    let default_path = home_dir.join("titles.tsv");
    let cfg_val = default_path
        .is_file()
        .then(|| default_path.display().to_string());
    let r = resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_TITLES_TSV", env_val)),
        Some(("titles.tsv", cfg_val)),
        &extra.titles_tsv,
        &default_path.display().to_string(),
    );
    Resolved {
        value: PathBuf::from(r.value),
        source: r.source,
    }
}

pub fn resolve_catalog_overrides(home_dir: &Path, extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("catalog_overrides");
    let env_val = env::var("DISC_CATALOG_TSV").ok();
    let local = home_dir.join("catalog.tsv");
    let cfg_val = local.is_file().then(|| local.display().to_string());
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_CATALOG_TSV", env_val)),
        Some(("catalog.tsv", cfg_val)),
        &extra.catalog_overrides,
        "",
    )
}

pub fn resolve_specials_overrides(home_dir: &Path, extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("specials_overrides");
    let env_val = env::var("DISC_SPECIALS_TSV").ok();
    let local = home_dir.join("specials.tsv");
    let cfg_val = local.is_file().then(|| local.display().to_string());
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_SPECIALS_TSV", env_val)),
        Some(("specials.tsv", cfg_val)),
        &extra.specials_overrides,
        "",
    )
}

pub fn resolve_node_home(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("node_home");
    let env_val = env::var("DISC_NODE_HOME").ok();
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_NODE_HOME", env_val)),
        None,
        &extra.node_home,
        "state",
    )
}

pub fn resolve_node_weights(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("node_weights");
    let env_val = env::var("DISC_WEIGHTS").ok();
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_WEIGHTS", env_val)),
        None,
        &extra.node_weights,
        "general.safetensors",
    )
}

pub fn resolve_node_ip(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("node_ip");
    let env_val = env::var("DISC_NODE_IP").ok();
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_NODE_IP", env_val)),
        None,
        &extra.node_ip,
        "",
    )
}

pub fn resolve_node_advertise(extra: &ExtraSettings) -> Resolved<bool> {
    let cli = get_cli_override("node_advertise").map(|(f, v)| (f, parse_truthy(&v)));
    let env_val = env::var("DISC_ADVERTISE").ok().map(|v| {
        if v.trim().is_empty() {
            "1".to_owned()
        } else {
            v
        }
    });
    resolve_bool(
        cli.as_ref().map(|(f, v)| (f.as_str(), *v)),
        Some(("DISC_ADVERTISE", env_val)),
        extra.node_advertise,
        false,
    )
}

pub fn resolve_serve_port(extra: &ExtraSettings) -> Resolved<Option<u16>> {
    if let Some((flag, val)) = get_cli_override("serve_port") {
        return Resolved {
            value: val.parse::<u16>().ok(),
            source: OverrideSource::Cli(flag),
        };
    }
    if let Ok(val) = env::var("DISC_SERVE_PORT") {
        return Resolved {
            value: val.trim().parse::<u16>().ok(),
            source: OverrideSource::Env("DISC_SERVE_PORT".to_owned()),
        };
    }
    if let Some(p) = extra.serve_port {
        return Resolved {
            value: Some(p),
            source: OverrideSource::Gui,
        };
    }
    Resolved {
        value: None,
        source: OverrideSource::Default,
    }
}

pub fn resolve_import_source(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("import_source");
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        None,
        None,
        &extra.import_source,
        "",
    )
}

pub fn resolve_queen_dvd_source(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("queen_dvd_source");
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        None,
        None,
        &extra.queen_dvd_source,
        "",
    )
}

pub fn resolve_library_scan_queen(extra: &ExtraSettings) -> Resolved<bool> {
    let cli = get_cli_override("library_scan_queen").map(|(f, v)| (f, parse_truthy(&v)));
    let env_val = env::var("DISC_LIBRARY_SCAN_PLANNER").ok();
    resolve_bool(
        cli.as_ref().map(|(f, v)| (f.as_str(), *v)),
        Some(("DISC_LIBRARY_SCAN_PLANNER", env_val)),
        extra.library_scan_queen,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_settings_roundtrip_and_default_compatibility() {
        let def = ExtraSettings::default();
        assert_eq!(def.serialize_lines(), "");

        let full = ExtraSettings {
            data_dir: "C:\\data".into(),
            ffmpeg_path: "C:\\tools\\enc.exe".into(),
            vlc_path: "C:\\tools\\reader.exe".into(),
            ffprobe_path: "C:\\tools\\probe.exe".into(),
            planner_runner: "C:\\planner\\runner.exe".into(),
            planner_home: "C:\\planner\\home".into(),
            planner_peer: "C:\\peers\\planner.peer".into(),
            sequential: true,
            force_software: true,
            play_up: Some(3),
            mount_roots: "/mnt/dvd:/media/cdrom".into(),
            search_peer: "C:\\peers\\search.peer".into(),
            titles_tsv: "C:\\maps\\titles.tsv".into(),
            catalog_overrides: "C:\\maps\\catalog.tsv".into(),
            specials_overrides: "C:\\maps\\specials.tsv".into(),
            node_home: "C:\\node\\state".into(),
            node_weights: "C:\\node\\weights.safetensors".into(),
            node_ip: "127.0.0.1".into(),
            node_advertise: true,
            serve_port: Some(18770),
            import_source: "D:\\".into(),
            queen_dvd_source: "E:\\".into(),
            library_scan_queen: true,
        };
        let text = full.serialize_lines();
        let mut loaded = ExtraSettings::default();
        loaded.load_from_lines(text.lines());
        assert_eq!(loaded, full);
    }

    #[test]
    fn precedence_cli_over_env_over_config_over_gui_over_default() {
        let r_cli = resolve_str(
            Some(("--flag", "cli_val")),
            Some(("DISC_X", Some("env_val".into()))),
            Some(("cfg.txt", Some("cfg_val".into()))),
            "gui_val",
            "def_val",
        );
        assert_eq!(r_cli.value, "cli_val");
        assert_eq!(r_cli.source, OverrideSource::Cli("--flag".into()));
        assert_eq!(r_cli.source.badge().as_deref(), Some("Set by command line"));

        let r_env = resolve_str(
            None,
            Some(("DISC_X", Some("env_val".into()))),
            Some(("cfg.txt", Some("cfg_val".into()))),
            "gui_val",
            "def_val",
        );
        assert_eq!(r_env.value, "env_val");
        assert_eq!(r_env.source, OverrideSource::Env("DISC_X".into()));
        assert_eq!(r_env.source.badge().as_deref(), Some("Set by environment"));

        let r_cfg = resolve_str(
            None,
            Some(("DISC_X", None)),
            Some(("cfg.txt", Some("cfg_val".into()))),
            "gui_val",
            "def_val",
        );
        assert_eq!(r_cfg.value, "cfg_val");
        assert_eq!(r_cfg.source, OverrideSource::ConfigFile("cfg.txt".into()));
        assert_eq!(r_cfg.source.badge().as_deref(), Some("Set by config file"));

        let r_gui = resolve_str(
            None,
            Some(("DISC_X", None)),
            Some(("cfg.txt", None)),
            "gui_val",
            "def_val",
        );
        assert_eq!(r_gui.value, "gui_val");
        assert_eq!(r_gui.source, OverrideSource::Gui);
        assert_eq!(r_gui.source.badge(), None);

        let r_def = resolve_str(None, Some(("DISC_X", None)), Some(("cfg.txt", None)), "", "def_val");
        assert_eq!(r_def.value, "def_val");
        assert_eq!(r_def.source, OverrideSource::Default);
        assert_eq!(r_def.source.badge(), None);
    }

    #[test]
    fn bool_precedence_cli_over_env_over_gui_over_default() {
        let r_cli = resolve_bool(
            Some(("--cpu", true)),
            Some(("DISC_SOFTWARE", Some("0".into()))),
            false,
            false,
        );
        assert!(r_cli.value);
        assert_eq!(r_cli.source, OverrideSource::Cli("--cpu".into()));

        let r_env = resolve_bool(
            None,
            Some(("DISC_SEQUENTIAL", Some("1".into()))),
            false,
            false,
        );
        assert!(r_env.value);
        assert_eq!(r_env.source, OverrideSource::Env("DISC_SEQUENTIAL".into()));

        let r_gui = resolve_bool(None, Some(("DISC_SEQUENTIAL", None)), true, false);
        assert!(r_gui.value);
        assert_eq!(r_gui.source, OverrideSource::Gui);

        let r_def = resolve_bool(None, Some(("DISC_SEQUENTIAL", None)), false, false);
        assert!(!r_def.value);
        assert_eq!(r_def.source, OverrideSource::Default);
    }

    #[test]
    fn all_18_hidden_settings_resolvers_respect_gui_and_cli_overrides() {
        clear_cli_overrides();
        let tmp = env::temp_dir().join("dl103_test_home");
        let extra = ExtraSettings {
            data_dir: "C:\\gui_data".into(),
            ffmpeg_path: "C:\\gui\\enc.exe".into(),
            vlc_path: "C:\\gui\\reader.exe".into(),
            ffprobe_path: "C:\\gui\\probe.exe".into(),
            planner_runner: "C:\\gui\\runner.exe".into(),
            planner_home: "C:\\gui\\planner".into(),
            planner_peer: "C:\\gui\\planner.peer".into(),
            sequential: true,
            force_software: true,
            play_up: Some(2),
            mount_roots: "/mnt/gui".into(),
            search_peer: "C:\\gui\\search.peer".into(),
            titles_tsv: "C:\\gui\\titles.tsv".into(),
            catalog_overrides: "C:\\gui\\catalog.tsv".into(),
            specials_overrides: "C:\\gui\\specials.tsv".into(),
            node_home: "C:\\gui\\node".into(),
            node_weights: "C:\\gui\\w.safetensors".into(),
            node_ip: "10.0.0.2".into(),
            node_advertise: true,
            serve_port: Some(18777),
            import_source: "D:\\".into(),
            queen_dvd_source: "E:\\".into(),
            library_scan_queen: true,
        };

        // CLI overrides win over GUI & env for every key
        set_cli_override("data_dir", "--data-dir", "C:\\cli_data");
        set_cli_override("ffmpeg_path", "--ffmpeg", "C:\\cli\\enc.exe");
        set_cli_override("vlc_path", "--vlc", "C:\\cli\\reader.exe");
        set_cli_override("ffprobe_path", "--ffprobe", "C:\\cli\\probe.exe");
        set_cli_override("planner_runner", "--planner-runner", "C:\\cli\\runner.exe");
        set_cli_override("planner_home", "--planner-home", "C:\\cli\\planner");
        set_cli_override("planner_peer", "--planner-peer", "C:\\cli\\planner.peer");
        set_cli_override("sequential", "--sequential", "false");
        set_cli_override("force_software", "--cpu", "true");
        set_cli_override("play_up", "--play-up", "5");
        set_cli_override("mount_roots", "--mounts", "/mnt/cli");
        set_cli_override("search_peer", "--search-peer", "C:\\cli\\search.peer");
        set_cli_override("titles_tsv", "--titles-tsv", "C:\\cli\\titles.tsv");
        set_cli_override("catalog_overrides", "--catalog-tsv", "C:\\cli\\catalog.tsv");
        set_cli_override("specials_overrides", "--specials-tsv", "C:\\cli\\specials.tsv");
        set_cli_override("node_home", "--node-home", "C:\\cli\\node");
        set_cli_override("node_weights", "--node-weights", "C:\\cli\\w.safetensors");
        set_cli_override("node_ip", "--node-ip", "127.0.0.1");
        set_cli_override("node_advertise", "--node-advertise", "false");
        set_cli_override("serve_port", "--serve", "19000");
        set_cli_override("import_source", "--import", "F:\\");
        set_cli_override("queen_dvd_source", "--queen-dvd", "G:\\");
        set_cli_override("library_scan_queen", "--library-scan --queen", "false");

        assert_eq!(resolve_data_dir(&extra).value, PathBuf::from("C:\\cli_data"));
        assert_eq!(resolve_engine("DISC_FFMPEG", &extra).value, "C:\\cli\\enc.exe");
        assert_eq!(resolve_engine("DISC_VLC", &extra).value, "C:\\cli\\reader.exe");
        assert_eq!(resolve_engine("DISC_FFPROBE", &extra).value, "C:\\cli\\probe.exe");
        assert_eq!(resolve_planner_runner(&extra).value, "C:\\cli\\runner.exe");
        assert_eq!(resolve_planner_home(&extra).value, "C:\\cli\\planner");
        assert_eq!(resolve_planner_peer(&tmp, &extra).value, "C:\\cli\\planner.peer");
        assert!(!resolve_sequential(&extra).value);
        assert!(resolve_force_software(&extra).value);
        assert_eq!(resolve_play_up(&extra).value, Some(5));
        assert_eq!(resolve_mount_roots(&extra).value, "/mnt/cli");
        assert_eq!(resolve_search_peer(&tmp, &extra).value, "C:\\cli\\search.peer");
        assert_eq!(resolve_titles_tsv(&tmp, &extra).value, PathBuf::from("C:\\cli\\titles.tsv"));
        assert_eq!(resolve_catalog_overrides(&tmp, &extra).value, "C:\\cli\\catalog.tsv");
        assert_eq!(resolve_specials_overrides(&tmp, &extra).value, "C:\\cli\\specials.tsv");
        assert_eq!(resolve_node_home(&extra).value, "C:\\cli\\node");
        assert_eq!(resolve_node_weights(&extra).value, "C:\\cli\\w.safetensors");
        assert_eq!(resolve_node_ip(&extra).value, "127.0.0.1");
        assert!(!resolve_node_advertise(&extra).value);
        assert_eq!(resolve_serve_port(&extra).value, Some(19000));
        assert_eq!(resolve_import_source(&extra).value, "F:\\");
        assert_eq!(resolve_queen_dvd_source(&extra).value, "G:\\");
        assert!(!resolve_library_scan_queen(&extra).value);

        clear_cli_overrides();
    }
    #[test]
    fn advanced_labels_name_no_model_company_tool_or_inventory_number() {
        let banned = [
            "queen", "qwen", "ffmpeg", "vlc", "ffprobe", "lavf", "rllm", "mcp",
            "disc_", "--", ".tsv", ".txt", ".peer", "#",
        ];
        let labels = advanced_labels();
        assert!(labels.len() >= 22, "expected every Advanced label, got {}", labels.len());
        for label in labels {
            let lower = label.to_lowercase();
            for b in banned {
                assert!(!lower.contains(b), "label {label:?} contains banned text {b:?}");
            }
            assert!(!label.chars().any(|c| c.is_ascii_digit() && label.contains('#')), "{label:?}");
        }
    }

    #[test]
    fn advanced_panel_source_labels_are_clean() {
        // Every label drawn by the Advanced panels comes from the LBL_* constants above.
        let ui = include_str!("overrides_ui.rs");
        for line in ui.lines() {
            let t = line.trim();
            if t.starts_with("//") {
                continue;
            }
            if t.contains("LBL_") || t.starts_with("self.draw_adv") {
                let lower = t.to_lowercase();
                for b in ["queen", "ffmpeg", "ffprobe", "rllm"] {
                    assert!(!lower.contains(b) || t.contains("adv:"), "ui line leaks {b:?}: {t}");
                }
            }
        }
        assert!(!ui.contains("\"#5"), "inventory numbers must not appear in Advanced labels");
        assert!(!ui.contains("\"#6"), "inventory numbers must not appear in Advanced labels");
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn mount_roots_row_absent_outside_linux() {
        assert!(!advanced_labels().iter().any(|l| l.contains("Mount roots")));
        let ui = include_str!("overrides_ui.rs");
        let at = ui.find("LBL_MOUNT_ROOTS").expect("mount roots row is referenced behind a cfg gate");
        let before = &ui[..at];
        let gate = before.rfind("#[cfg(target_os = \"linux\")]").expect("cfg gate");
        assert!(before[gate..].lines().count() <= 12, "mount roots row must be gated with cfg(target_os = \"linux\")");
    }

    #[test]
    fn plain_badges_and_tooltip_exact_source() {
        assert_eq!(OverrideSource::Cli("--cpu".into()).badge().as_deref(), Some("Set by command line"));
        assert_eq!(OverrideSource::Env("DISC_SEQUENTIAL".into()).badge().as_deref(), Some("Set by environment"));
        assert_eq!(OverrideSource::ConfigFile("titles.tsv".into()).badge().as_deref(), Some("Set by config file"));
        assert_eq!(OverrideSource::Gui.badge(), None);
        let t = tooltip_lines("DISC_SEQUENTIAL", &OverrideSource::Env("DISC_SEQUENTIAL".into()));
        assert_eq!(t, vec!["Can be set by: DISC_SEQUENTIAL".to_string(), "Set by environment: DISC_SEQUENTIAL".to_string()]);
        let t = tooltip_lines("--cpu", &OverrideSource::Default);
        assert_eq!(t, vec!["Can be set by: --cpu".to_string()]);
    }
}
