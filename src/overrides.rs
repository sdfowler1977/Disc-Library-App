//! Resolvers and settings storage for the 21 environment/config/CLI settings (DL-103).
//! Precedence is strictly: CLI > env > config file > GUI > default.
//! Persisted as appended adv.<key>=<value> lines in the existing settings file, together
//! with the compute.* rows and the folded cap.* capture rows.
use std::{
    collections::BTreeMap,
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex, OnceLock,
    },
};

static SETTINGS_IO: Mutex<()> = Mutex::new(());
static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn write_atomic_settings(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let pid = std::process::id();
    let (tmp, mut file) = (|| -> Result<(PathBuf, fs::File), std::io::Error> {
        for attempt in 0..1024u32 {
            let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let candidate = path.with_extension(format!("{pid}.{nanos}.{seq}.{attempt}.tmp"));
            match fs::File::create_new(&candidate) {
                Ok(file) => return Ok((candidate, file)),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "exhausted temporary settings file attempts",
        ))
    })()
    .map_err(|e| format!("Could not open temp file for {}: {e}", path.display()))?;
    if let Err(err) = file.write_all(bytes).and_then(|_| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp);
        return Err(format!("Could not write {}: {err}", tmp.display()));
    }
    drop(file);
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Could not move {}: {err}", tmp.display()));
    }
    Ok(())
}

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
pub const LBL_UPSCALE_AI_BACKEND: &str = "Upscale AI backend command";
pub const LBL_UPSCALE_DENOISE: &str = "Noise reduction before upscaling";
pub const LBL_UPSCALE_SHARPEN: &str = "Sharpening after upscaling";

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
        LBL_UPSCALE_AI_BACKEND,
        LBL_UPSCALE_DENOISE,
        LBL_UPSCALE_SHARPEN,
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

#[derive(Clone, Debug, PartialEq)]
pub struct ExtraSettings {
    pub accelerator: String,
    pub accelerator_tile: usize,
    pub accelerator_halo: usize,
    pub accelerator_budget_ms: f64,
    pub denoise_grain_mode: String,
    /// AI enhancement tier: "auto" | "fast" | "temporal_ai" | "deep_ai".
    pub upscale_mode: String,
    /// Invalid persisted policy rows, retained verbatim until that key is repaired.
    pub invalid_policy_rows: Vec<(String, String)>,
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
    // The ACP agent endpoint switch on the serve surface (adv.serve_acp)
    pub serve_acp: bool,
    // The A2A task exchange endpoint switch on the serve surface (adv.serve_a2a)
    pub serve_a2a: bool,
    // Row 65: Import action source path (--import)
    pub import_source: String,
    // Row 66: Guided DVD action source path (--queen-dvd)
    pub queen_dvd_source: String,
    // Row 67: Library scan planner toggle (--library-scan [--queen])
    pub library_scan_queen: bool,
    // Row 68: Optional AI backend command for upscaling (DISC_UPSCALE_AI_BACKEND)
    pub upscale_ai_backend: String,
    // Row 69: Median pre-filter before the upscale (DISC_UPSCALE_DENOISE)
    pub upscale_denoise: bool,
    // Row 70: Detail boost after the upscale (DISC_UPSCALE_SHARPEN); on by default
    pub upscale_sharpen: bool,
    // Row 71: Capture product mode (DISC_CAPTURE_MODE): "basic" (default) or "professional".
    // Basic = hands-free local recording of played video. Advanced = live studio mixer.
    pub capture_mode: String,
    // Row 72: Advanced capture - active scene name
    pub capture_scene: String,
    // Row 73: Advanced capture - semicolon-separated source layers
    pub capture_layers: String,
    // Row 74: Advanced capture - stream output target (empty = local file only)
    pub capture_stream: String,
    // Row 75: Advanced capture - AI camera effects
    pub capture_camera_fx: bool,
    // Row 76: Advanced capture - AI microphone effects
    pub capture_mic_fx: bool,
    // Row 77: Advanced capture - professional capture card / input device
    pub capture_card: String,
    // Row 78: Advanced capture - hardware encoder tuning preset
    pub capture_encoder_tune: String,
    // Row 79: AI assistance master toggle (provider-agnostic; the product runs 100% with AI off)
    pub ai_assist: bool,
    // Row 80: Capture automation - start recording automatically when a source is detected
    pub capture_auto_record: bool,
    // compute.parallel_encodes - how many encodes may run at once. None keeps the default
    // of two. Any value >= 1 is honoured; no ceiling clamps it.
    pub parallel_encodes: Option<u32>,
    // compute.threads - software encoder thread count. None measures the core count.
    // Any value >= 1 is honoured; no ceiling clamps it.
    pub threads: Option<u32>,
    // The cap.* capture rows folded into the unified settings file. Each row keeps its
    // original line verbatim, so every capture setting round-trips through the one
    // persistence file and an unknown cap.* row is carried, not dropped.
    pub capture_rows: Vec<(String, String)>,
    // Row 81: Runtime capture - video bitrate in kbps, uncapped
    // (DISC_CAPTURE_BITRATE / --capture-bitrate)
    pub capture_video_bitrate_kbps: String,
    // Row 82: Runtime capture - frames per second, uncapped
    // (DISC_CAPTURE_FPS / --capture-fps)
    pub capture_fps: String,
    // Row 83: Runtime capture - rate control mode: cbr, vbr, cqp or lossless
    pub capture_rate_control: String,
    // Row 84: Runtime capture - video codec: h264, hevc or av1
    pub capture_codec: String,
    // Row 85: Runtime capture - keyframe interval in frames (0 = encoder default)
    pub capture_keyframes: String,
    // Row 86: Runtime capture - B-frames
    pub capture_bframes: String,
    // Row 87: Runtime capture - lookahead frames
    pub capture_lookahead: String,
    // Row 88: Runtime capture - frame timing: cfr (default) or vfr
    pub capture_timing: String,
    // Row 89: Runtime capture - MP4 container
    pub capture_container: String,
    // Row 90: Runtime capture - semicolon-separated audio track list
    pub capture_audio_tracks: String,
    // Row 91: Runtime capture - default audio track sample rate in Hz
    pub capture_audio_hz: String,
    // Row 92: Runtime capture - default audio track channel count
    pub capture_audio_channels: String,
    // Row 93: Runtime capture - default audio track bitrate in kbps
    pub capture_audio_bitrate_kbps: String,
    // Moved-media recovery: extra folders searched for a moved source
    pub recovery_folders: String,
    // Moved-media recovery: directory levels searched under each folder
    pub recovery_search_depth: usize,
    // Moved-media recovery: confirm candidates by full content digest
    pub recovery_verify_digest: bool,
    // Moved-media recovery: ceiling on candidate matches reported per item
    pub recovery_max_matches: usize,
    // Moved-media recovery: explicit scan worker count (0 defers to the resource mode)
    pub recovery_workers: u32,
}

impl Default for ExtraSettings {
    fn default() -> Self {
        Self {
            accelerator: "auto".into(),
            accelerator_tile: 256,
            accelerator_halo: 16,
            accelerator_budget_ms: 16.667,
            denoise_grain_mode: "off".into(),
            upscale_mode: "auto".into(),
            invalid_policy_rows: Vec::new(),
            data_dir: String::new(),
            ffmpeg_path: String::new(),
            vlc_path: String::new(),
            ffprobe_path: String::new(),
            planner_runner: String::new(),
            planner_home: String::new(),
            planner_peer: String::new(),
            sequential: false,
            force_software: false,
            play_up: None,
            mount_roots: String::new(),
            search_peer: String::new(),
            titles_tsv: String::new(),
            catalog_overrides: String::new(),
            specials_overrides: String::new(),
            node_home: String::new(),
            node_weights: String::new(),
            node_ip: String::new(),
            node_advertise: false,
            serve_port: None,
            serve_acp: false,
            serve_a2a: false,
            import_source: String::new(),
            queen_dvd_source: String::new(),
            library_scan_queen: false,
            upscale_ai_backend: String::new(),
            upscale_denoise: false,
            upscale_sharpen: true,
            capture_mode: String::new(),
            capture_scene: String::new(),
            capture_layers: String::new(),
            capture_stream: String::new(),
            capture_camera_fx: false,
            capture_mic_fx: false,
            capture_card: String::new(),
            capture_encoder_tune: String::new(),
            ai_assist: false,
            capture_auto_record: false,
            parallel_encodes: None,
            threads: None,
            capture_rows: Vec::new(),
            capture_video_bitrate_kbps: String::new(),
            capture_fps: String::new(),
            capture_rate_control: String::new(),
            capture_codec: String::new(),
            capture_keyframes: String::new(),
            capture_bframes: String::new(),
            capture_lookahead: String::new(),
            capture_timing: String::new(),
            capture_container: String::new(),
            capture_audio_tracks: String::new(),
            capture_audio_hz: String::new(),
            capture_audio_channels: String::new(),
            capture_audio_bitrate_kbps: String::new(),
            recovery_folders: String::new(),
            recovery_search_depth: 4,
            recovery_verify_digest: true,
            recovery_max_matches: 16,
            recovery_workers: 0,
        }
    }
}

impl ExtraSettings {
    /// Discard a malformed saved policy row only after the user repairs that key.
    pub fn clear_invalid_policy_row(&mut self, key: &str) {
        self.invalid_policy_rows.retain(|(stored, _)| stored != key);
    }

    pub fn load_from_lines<'a>(&mut self, lines: impl Iterator<Item = &'a str>) {
        for line in lines {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let raw_value = v;
            let v = v.trim();
            if matches!(k.trim(), "adv.accelerator" | "adv.accelerator_tile" | "adv.accelerator_halo" | "adv.accelerator_budget_ms" | "adv.denoise_grain_mode") {
                self.invalid_policy_rows.retain(|(key, _)| key != k.trim());
            }
            match k.trim() {
                "adv.accelerator"
                    if matches!(v, "auto" | "npu" | "gpu" | "cpu" | "dsp" | "simd")
                        || ["gpu:", "npu:"].iter().any(|prefix| {
                            v.strip_prefix(prefix).is_some_and(|id| !id.is_empty())
                        }) =>
                {
                    self.accelerator = v.to_owned()
                }
                "adv.accelerator_tile"
                    if v.parse::<usize>()
                        .is_ok_and(|n| n > 0 && i64::try_from(n).is_ok()) =>
                {
                    self.accelerator_tile = v.parse().expect("validated tile")
                }
                "adv.accelerator_halo"
                    if v.parse::<usize>().is_ok_and(|n| i64::try_from(n).is_ok()) =>
                {
                    self.accelerator_halo = v.parse().expect("validated halo")
                }
                "adv.accelerator_budget_ms"
                    if v.parse::<f64>().is_ok_and(|n| n.is_finite() && n > 0.0) =>
                {
                    self.accelerator_budget_ms = v.parse().expect("validated budget")
                }
                "adv.denoise_grain_mode"
                    if matches!(v, "off" | "remove" | "preserve" | "synthesize") =>
                {
                    self.denoise_grain_mode = v.to_owned()
                }
                "adv.upscale_mode"
                    if matches!(v, "auto" | "fast" | "temporal_ai" | "deep_ai") =>
                {
                    self.upscale_mode = v.to_owned()
                }
                key @ ("adv.accelerator"
                | "adv.accelerator_tile"
                | "adv.accelerator_halo"
                | "adv.accelerator_budget_ms"
                | "adv.denoise_grain_mode") => self
                    .invalid_policy_rows
                    .push((key.to_owned(), raw_value.to_owned())),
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
                "adv.serve_acp" => self.serve_acp = parse_truthy(v),
                "adv.serve_a2a" => self.serve_a2a = parse_truthy(v),
                "adv.import_source" => self.import_source = v.to_owned(),
                "adv.queen_dvd_source" => self.queen_dvd_source = v.to_owned(),
                "adv.library_scan_queen" => self.library_scan_queen = parse_truthy(v),
                "adv.upscale_ai_backend" => self.upscale_ai_backend = v.to_owned(),
                "adv.upscale_denoise" => self.upscale_denoise = parse_truthy(v),
                "adv.upscale_sharpen" => self.upscale_sharpen = parse_truthy(v),
                "adv.capture_mode" => self.capture_mode = v.to_owned(),
                "adv.capture_scene" => self.capture_scene = v.to_owned(),
                "adv.capture_layers" => self.capture_layers = v.to_owned(),
                "adv.capture_stream" => self.capture_stream = v.to_owned(),
                "adv.capture_camera_fx" => self.capture_camera_fx = parse_truthy(v),
                "adv.capture_mic_fx" => self.capture_mic_fx = parse_truthy(v),
                "adv.capture_card" => self.capture_card = v.to_owned(),
                "adv.capture_encoder_tune" => self.capture_encoder_tune = v.to_owned(),
                "adv.ai_assist" => self.ai_assist = parse_truthy(v),
                "adv.capture_auto_record" => self.capture_auto_record = parse_truthy(v),
                "adv.capture_video_bitrate_kbps" => self.capture_video_bitrate_kbps = v.to_owned(),
                "adv.capture_fps" => self.capture_fps = v.to_owned(),
                "adv.capture_rate_control" => self.capture_rate_control = v.to_owned(),
                "adv.capture_codec" => self.capture_codec = v.to_owned(),
                "adv.capture_keyframes" => self.capture_keyframes = v.to_owned(),
                "adv.capture_bframes" => self.capture_bframes = v.to_owned(),
                "adv.capture_lookahead" => self.capture_lookahead = v.to_owned(),
                "adv.capture_timing" => self.capture_timing = v.to_owned(),
                "adv.capture_container" => {
                    self.capture_container = if v.eq_ignore_ascii_case("wmv") {
                        "mp4".to_owned()
                    } else if let Some(c) = disc_library::settings_registry::normalize_recording_container(v) {
                        c.to_owned()
                    } else {
                        v.to_owned()
                    }
                }
                "adv.capture_audio_tracks" => self.capture_audio_tracks = v.to_owned(),
                "adv.capture_audio_hz" => self.capture_audio_hz = v.to_owned(),
                "adv.capture_audio_channels" => self.capture_audio_channels = v.to_owned(),
                "adv.capture_audio_bitrate_kbps" => self.capture_audio_bitrate_kbps = v.to_owned(),
                "adv.media_recovery_folders" => self.recovery_folders = v.to_owned(),
                "adv.media_recovery_search_depth" => {
                    self.recovery_search_depth = v.parse().unwrap_or(4)
                }
                "adv.media_recovery_verify_digest" => self.recovery_verify_digest = parse_truthy(v),
                "adv.media_recovery_max_matches" => {
                    self.recovery_max_matches = v.parse().unwrap_or(16)
                }
                "adv.media_recovery_workers" => self.recovery_workers = v.parse().unwrap_or(0),
                "compute.parallel_encodes" => self.parallel_encodes = v.parse::<u32>().ok(),
                "compute.threads" => self.threads = v.parse::<u32>().ok(),
                // The cap.* capture rows fold into the unified settings file verbatim; an
                // unrecognised row is carried, not dropped.
                _ => {
                    if k.starts_with("cap.") {
                        self.capture_rows.push((k.to_owned(), v.to_owned()));
                    }
                }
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
        if self.accelerator != "auto" { out.push_str(&format!("adv.accelerator={}\n", self.accelerator)); }
        if self.accelerator_tile != 256 { out.push_str(&format!("adv.accelerator_tile={}\n", self.accelerator_tile)); }
        if self.accelerator_halo != 16 { out.push_str(&format!("adv.accelerator_halo={}\n", self.accelerator_halo)); }
        if self.accelerator_budget_ms != 16.667 { out.push_str(&format!("adv.accelerator_budget_ms={}\n", self.accelerator_budget_ms)); }
        if self.denoise_grain_mode != "off" { out.push_str(&format!("adv.denoise_grain_mode={}\n", self.denoise_grain_mode)); }
        if self.upscale_mode != "auto" { out.push_str(&format!("adv.upscale_mode={}\n", self.upscale_mode)); }
        for (key, value) in &self.invalid_policy_rows { out.push_str(&format!("{key}={value}\n")); }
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
        if self.serve_acp {
            out.push_str("adv.serve_acp=true\n");
        }
        if self.serve_a2a {
            out.push_str("adv.serve_a2a=true\n");
        }
        push_str(&mut out, "adv.import_source", &self.import_source);
        push_str(&mut out, "adv.queen_dvd_source", &self.queen_dvd_source);
        if self.library_scan_queen {
            out.push_str("adv.library_scan_queen=true\n");
        }
        push_str(&mut out, "adv.upscale_ai_backend", &self.upscale_ai_backend);
        if self.upscale_denoise {
            out.push_str("adv.upscale_denoise=true\n");
        }
        if !self.upscale_sharpen {
            out.push_str("adv.upscale_sharpen=false\n");
        }
        push_str(&mut out, "adv.capture_mode", &self.capture_mode);
        push_str(&mut out, "adv.capture_scene", &self.capture_scene);
        push_str(&mut out, "adv.capture_layers", &self.capture_layers);
        push_str(&mut out, "adv.capture_stream", &self.capture_stream);
        if self.capture_camera_fx {
            out.push_str("adv.capture_camera_fx=true\n");
        }
        if self.capture_mic_fx {
            out.push_str("adv.capture_mic_fx=true\n");
        }
        push_str(&mut out, "adv.capture_card", &self.capture_card);
        push_str(&mut out, "adv.capture_encoder_tune", &self.capture_encoder_tune);
        if self.ai_assist {
            out.push_str("adv.ai_assist=true\n");
        }
        if self.capture_auto_record {
            out.push_str("adv.capture_auto_record=true\n");
        }
        if let Some(n) = self.parallel_encodes {
            out.push_str(&format!("compute.parallel_encodes={n}\n"));
        }
        if let Some(n) = self.threads {
            out.push_str(&format!("compute.threads={n}\n"));
        }
        for (k, v) in &self.capture_rows {
            out.push_str(k);
            out.push('=');
            out.push_str(v);
            out.push('\n');
        }
        push_str(&mut out, "adv.capture_video_bitrate_kbps", &self.capture_video_bitrate_kbps);
        push_str(&mut out, "adv.capture_fps", &self.capture_fps);
        push_str(&mut out, "adv.capture_rate_control", &self.capture_rate_control);
        push_str(&mut out, "adv.capture_codec", &self.capture_codec);
        push_str(&mut out, "adv.capture_keyframes", &self.capture_keyframes);
        push_str(&mut out, "adv.capture_bframes", &self.capture_bframes);
        push_str(&mut out, "adv.capture_lookahead", &self.capture_lookahead);
        push_str(&mut out, "adv.capture_timing", &self.capture_timing);
        let held_container = self.capture_container.trim();
        let norm_container = if held_container.eq_ignore_ascii_case("wmv") {
            Some("mp4")
        } else {
            disc_library::settings_registry::normalize_recording_container(held_container)
        };
        let container = norm_container.unwrap_or(self.capture_container.as_str());
        push_str(&mut out, "adv.capture_container", container);
        push_str(&mut out, "adv.capture_audio_tracks", &self.capture_audio_tracks);
        push_str(&mut out, "adv.capture_audio_hz", &self.capture_audio_hz);
        push_str(&mut out, "adv.capture_audio_channels", &self.capture_audio_channels);
        push_str(&mut out, "adv.capture_audio_bitrate_kbps", &self.capture_audio_bitrate_kbps);
        push_str(&mut out, "adv.media_recovery_folders", &self.recovery_folders);
        if self.recovery_search_depth != 4 {
            out.push_str(&format!("adv.media_recovery_search_depth={}\n", self.recovery_search_depth));
        }
        if !self.recovery_verify_digest {
            out.push_str("adv.media_recovery_verify_digest=false\n");
        }
        if self.recovery_max_matches != 16 {
            out.push_str(&format!("adv.media_recovery_max_matches={}\n", self.recovery_max_matches));
        }
        if self.recovery_workers != 0 {
            out.push_str(&format!("adv.media_recovery_workers={}\n", self.recovery_workers));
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
    let owned_norm;
    let value = if key == "capture_container" {
        let Some(c) = disc_library::settings_registry::normalize_recording_container(value) else {
            return;
        };
        owned_norm = c.to_owned();
        owned_norm.as_str()
    } else {
        value
    };
    if let Ok(mut map) = cli_store().lock() {
        map.insert(key.to_owned(), (flag.to_owned(), value.to_owned()));
    }
}

pub fn clear_cli_overrides() {
    if let Ok(mut map) = cli_store().lock() {
        map.clear();
    }
}

pub fn remove_cli_override(key: &str) {
    if let Ok(mut map) = cli_store().lock() {
        map.remove(key);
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

/// The folder the product keeps its data in.
///
/// The environment names the folder directly; otherwise the settings file
/// beside the default folder names it. Every part of the product reads the
/// folder through this one place, so the command line, the server and the
/// desktop all look at the same data.
pub fn data_home() -> PathBuf {
    let mut extra = ExtraSettings::default();
    if env::var_os("DISC_LIBRARY_DATA").is_none() {
        if let Ok(text) = fs::read_to_string(default_data_dir().join("settings")) {
            extra.load_from_lines(text.lines().skip(16));
        }
    }
    resolve_data_dir(&extra).value
}

/// Neutral primary names and their legacy aliases (DL-103). When both are set, the neutral one wins.
pub const ENV_ALIASES: &[(&str, &str)] = &[
    ("DISC_PLANNER", "DISC_RLLM"),
    ("DISC_PLANNER_HOME", "DISC_RLLM_HOME"),
    ("DISC_VIDEO_ENGINE", "DISC_FFMPEG"),
    ("DISC_PLAYBACK_ENGINE", "DISC_VLC"),
    ("DISC_MEDIA_PROBE", "DISC_FFPROBE"),
];

fn legacy_env_name(neutral: &str) -> Option<&'static str> {
    ENV_ALIASES.iter().find(|(n, _)| *n == neutral).map(|(_, l)| *l)
}

fn nonempty_env(name: &str) -> Option<String> {
    env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// Reads a neutral environment variable, falling back to its legacy alias.
/// Returns the name that supplied the value, so the tooltip can name the exact source.
pub fn env_alias(neutral: &'static str) -> (&'static str, Option<String>) {
    if let Some(v) = nonempty_env(neutral) {
        return (neutral, Some(v));
    }
    if let Some(legacy) = legacy_env_name(neutral) {
        if let Some(v) = nonempty_env(legacy) {
            return (legacy, Some(v));
        }
    }
    (neutral, None)
}

/// Copies each neutral environment variable onto its legacy name, so code that still reads
/// the legacy name sees the neutral value. Neutral wins when both are set.
pub fn apply_env_aliases() {
    for (neutral, legacy) in ENV_ALIASES {
        if let Some(v) = env::var_os(neutral).filter(|v| !v.is_empty()) {
            env::set_var(legacy, v);
        }
    }
}

fn engines_lines() -> Option<Vec<String>> {
    let exe = env::current_exe().ok()?;
    let text = fs::read_to_string(exe.with_file_name("DVD engines.txt")).ok()?;
    Some(text.lines().map(str::to_owned).collect())
}

/// Neutral DVD engines.txt key for a legacy engines key, if it has one.
pub fn neutral_engine_key(legacy: &str) -> Option<&'static str> {
    match legacy {
        "DISC_FFMPEG" => Some("DISC_VIDEO_ENGINE"),
        "DISC_VLC" => Some("DISC_PLAYBACK_ENGINE"),
        "DISC_FFPROBE" => Some("DISC_MEDIA_PROBE"),
        _ => None,
    }
}

/// Looks up an engines key in DVD engines.txt lines, trying the neutral key before the legacy key.
/// Returns the key that supplied the value.
pub fn engines_alias_value(lines: &[String], legacy: &str) -> Option<(&'static str, String)> {
    if let Some(neutral) = neutral_engine_key(legacy) {
        if let Some(v) = engines_value(lines, neutral) {
            return Some((neutral, v));
        }
    }
    engines_value(lines, legacy).map(|v| {
        let name: &'static str = match legacy {
            "DISC_FFMPEG" => "DISC_FFMPEG",
            "DISC_VLC" => "DISC_VLC",
            "DISC_FFPROBE" => "DISC_FFPROBE",
            _ => "",
        };
        (name, v)
    })
}

fn engines_value(lines: &[String], key: &str) -> Option<String> {
    lines
        .iter()
        .find_map(|l| l.strip_prefix(&format!("{key}=")))
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

pub fn read_engines_file(key: &str) -> Option<String> {
    let exe = env::current_exe().ok()?;
    let text = fs::read_to_string(exe.with_file_name("DVD engines.txt")).ok()?;
    text.lines()
        .find_map(|l| l.strip_prefix(&format!("{key}=")))
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

/// Load the persisted advanced settings the same way queue::Config::load does,
/// for binaries (disc-node) that share overrides but do not declare the queue module.
pub fn load_extra_settings() -> ExtraSettings {
    let mut seed = ExtraSettings::default();
    if env::var_os("DISC_LIBRARY_DATA").is_none() {
        if let Ok(s) = fs::read_to_string(default_data_dir().join("settings")) {
            seed.load_from_lines(s.lines().skip(16));
        }
    }
    let home = resolve_data_dir(&seed).value;
    let s = fs::read_to_string(home.join("settings")).unwrap_or_default();
    let mut ex = ExtraSettings::default();
    ex.load_from_lines(s.lines().skip(16));
    ex
}

/// Saved accelerator policy shared by the UI and the headless engine.
pub fn accelerator_options() -> Result<(String, usize, usize, f64), String> {
    let saved = load_extra_settings();
    if let Some((key, value)) = saved.invalid_policy_rows.iter().find(|(key, _)| key != "adv.denoise_grain_mode") {
        return Err(format!("Invalid saved {key} value: {value:?}"));
    }
    Ok((saved.accelerator, saved.accelerator_tile, saved.accelerator_halo, saved.accelerator_budget_ms))
}

/// Whether hardware accelerators are enabled under the active CLI override
/// (`--accelerator`) or persisted `adv.accelerator` setting.
///
/// Enabled by default (R20) unless explicitly disabled with `"cpu"`.
pub fn accelerators_enabled() -> bool {
    if let Some((_, value)) = get_cli_override("accelerator") {
        return !value.trim().eq_ignore_ascii_case("cpu");
    }
    !load_extra_settings()
        .accelerator
        .trim()
        .eq_ignore_ascii_case("cpu")
}

/// Saved grain handling for the local picture path.
pub fn denoise_grain_mode() -> Result<String, String> {
    if let Some(value) = get_cli_override("denoise_grain_mode").map(|(_, value)| value) {
        if matches!(value.as_str(), "off" | "remove" | "preserve" | "synthesize") { return Ok(value); }
        return Err(format!("Invalid grain override: {value:?}"));
    }
    let saved = load_extra_settings();
    if let Some((key, value)) = saved.invalid_policy_rows.iter().find(|(key, _)| key == "adv.denoise_grain_mode") {
        return Err(format!("Invalid saved {key} value: {value:?}"));
    }
    Ok(saved.denoise_grain_mode)
}

/// Save a grain choice in the unified settings file while retaining other rows.
pub fn save_grain_mode(mode: &str) -> Result<(), String> {
    if !matches!(mode, "off" | "remove" | "preserve" | "synthesize") {
        return Err("Invalid grain mode".into());
    }
    save_setting_lines(&[("adv.denoise_grain_mode", mode.to_owned())])
}

/// Persist the accelerator policy without changing other settings.
fn valid_accelerator(value: &str) -> bool {
    if matches!(value, "auto" | "npu" | "gpu" | "cpu" | "dsp" | "simd") {
        return true;
    }
    let Some((backend, id)) = value.split_once(':') else {
        return false;
    };
    if id.is_empty() {
        return false;
    }
    let report = match backend {
        "gpu" => disc_os_ffi::compute::probe_gpu_only(),
        "npu" => {
            if !disc_os_ffi::compute::has_reusable_probe()
                && !disc_os_ffi::compute::has_npu_adapter_id(id)
            {
                return false;
            }
            disc_os_ffi::compute::probe()
        }
        _ => return false,
    };
    report.devices.iter().any(|device| {
        device.backend == backend
            && device.id == id
            && match backend {
                "gpu" => report.gpu.is_ok(),
                "npu" => report.npu.is_ok(),
                _ => false,
            }
    })
}

pub fn save_accelerator_options(
    accelerator: &str,
    tile: usize,
    halo: usize,
    budget_ms: f64,
) -> Result<(), String> {
    if !valid_accelerator(accelerator) || tile == 0 || !budget_ms.is_finite() || budget_ms <= 0.0 {
        return Err("Invalid accelerator policy".into());
    }
    save_setting_lines(&[
        ("adv.accelerator", accelerator.to_owned()),
        ("adv.accelerator_tile", tile.to_string()),
        ("adv.accelerator_halo", halo.to_string()),
        ("adv.accelerator_budget_ms", budget_ms.to_string()),
    ])
}

/// Repair one persisted policy row without rewriting other policy rows.
pub fn save_accelerator_setting(key: &str, value: &str) -> Result<(), String> {
    let valid = match key {
        "adv.accelerator" => valid_accelerator(value),
        "adv.accelerator_tile" => value.parse::<usize>().is_ok_and(|n| n > 0),
        "adv.accelerator_halo" => value.parse::<usize>().is_ok(),
        "adv.accelerator_budget_ms" => value.parse::<f64>().is_ok_and(|n| n.is_finite() && n > 0.0),
        "adv.media_recovery_folders" => !value.contains(['\n', '\r', '\0']),
        "adv.media_recovery_search_depth" => value.parse::<usize>().is_ok(),
        "adv.media_recovery_verify_digest" => {
            parse_truthy(value)
                || matches!(value.trim(), "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF")
        }
        "adv.media_recovery_max_matches" => value.parse::<usize>().is_ok(),
        "adv.media_recovery_workers" => value.parse::<u32>().is_ok(),
        _ => return Err(format!("Unknown accelerator setting: {key}")),
    };
    if !valid { return Err(format!("Invalid {key} value: {value:?}")); }
    save_setting_lines(&[(key, value.to_owned())])
}

/// Persist the selected compute device into base row 13 (index 12) of the
/// unified settings file without modifying any other base, `adv.*`, or `cap.*`
/// row.
pub fn save_encode_device(device: &str) -> Result<(), String> {
    let trimmed = device.trim();
    if trimmed.is_empty() || trimmed.contains(['\n', '\r']) {
        return Err("Invalid compute device".into());
    }
    let _io_guard = SETTINGS_IO.lock().unwrap_or_else(|e| e.into_inner());
    let path = unified_data_dir().join("settings");
    fs::create_dir_all(path.parent().ok_or("Missing settings directory")?)
        .map_err(|e| e.to_string())?;
    let current = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            default_base_rows_for_dir(path.parent()).join("\n")
        }
        Err(error) => return Err(error.to_string()),
    };
    let mut lines: Vec<String> = current.lines().map(str::to_owned).collect();
    let base_count = lines
        .iter()
        .position(|line| {
            line.split_once('=').is_some_and(|(key, _)| {
                !key.is_empty()
                    && key
                        .chars()
                        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '.')
            })
        })
        .unwrap_or(lines.len())
        .min(16);
    if base_count < 16 {
        let defaults = default_base_rows();
        lines.splice(
            base_count..base_count,
            defaults[base_count..].iter().map(|row| (*row).to_owned()),
        );
    }
    lines[12] = trimmed.to_owned();
    let body = format!("{}\n", lines.join("\n"));
    write_atomic_settings(&path, body.as_bytes())
}

/// Persist the target output height into base row 2 (index 1) of the unified
/// settings file without modifying any other base, `adv.*`, or `cap.*` row.
pub fn save_target_height(height: u32) -> Result<(), String> {
    if height != 0 && (!(16..=4320).contains(&height) || height % 2 != 0) {
        return Err("enc.target_height must be 0 or an even height between 16 and 4320".into());
    }
    let _io_guard = SETTINGS_IO.lock().unwrap_or_else(|e| e.into_inner());
    let path = unified_data_dir().join("settings");
    fs::create_dir_all(path.parent().ok_or("Missing settings directory")?)
        .map_err(|e| e.to_string())?;
    let current = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            default_base_rows_for_dir(path.parent()).join("\n")
        }
        Err(error) => return Err(error.to_string()),
    };
    let mut lines: Vec<String> = current.lines().map(str::to_owned).collect();
    let base_count = lines
        .iter()
        .position(|line| {
            line.split_once('=').is_some_and(|(key, _)| {
                !key.is_empty()
                    && key
                        .chars()
                        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '.')
            })
        })
        .unwrap_or(lines.len())
        .min(16);
    if base_count < 16 {
        let defaults = default_base_rows();
        lines.splice(
            base_count..base_count,
            defaults[base_count..].iter().map(|row| (*row).to_owned()),
        );
    }
    lines[1] = height.to_string();
    let body = format!("{}\n", lines.join("\n"));
    write_atomic_settings(&path, body.as_bytes())
}

fn save_setting_lines(changes: &[(&str, String)]) -> Result<(), String> {
    let _io_guard = SETTINGS_IO.lock().unwrap_or_else(|e| e.into_inner());
    let path = unified_data_dir().join("settings");
    fs::create_dir_all(path.parent().ok_or("Missing settings directory")?).map_err(|e| e.to_string())?;
    let current = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            default_base_rows_for_dir(path.parent()).join("\n")
        }
        Err(error) => return Err(error.to_string()),
    };
    let mut lines: Vec<String> = current.lines().filter(|line| !changes.iter().any(|(key, _)| line.starts_with(&format!("{key}=")))).map(str::to_owned).collect();
    let base_count = lines.iter().position(|line| line.split_once('=').is_some_and(|(key, _)|
        !key.is_empty() && key.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '.')
    )).unwrap_or(lines.len()).min(16);
    if base_count < 16 {
        let defaults = default_base_rows();
        lines.splice(base_count..base_count, defaults[base_count..].iter().map(|row| (*row).to_owned()));
    }
    lines.extend(changes.iter().map(|(key, value)| format!("{key}={value}")));
    let body = format!("{}\n", lines.join("\n"));
    write_atomic_settings(&path, body.as_bytes())
}

/// The data directory that holds the unified settings file, resolved the way
/// queue::home resolves it, so the folded cap.* rows sit beside the base rows.
pub(crate) fn unified_data_dir() -> PathBuf {
    let mut seed = ExtraSettings::default();
    if env::var_os("DISC_LIBRARY_DATA").is_none() {
        if let Ok(text) = fs::read_to_string(default_data_dir().join("settings")) {
            seed.load_from_lines(text.lines().skip(16));
        }
    }
    resolve_data_dir(&seed).value
}

/// The path of the legacy capture-settings file.
///
/// The cap.* rows have folded into the unified settings file. The legacy file stays
/// read-only: its rows are read once for migration into the unified file, and the
/// product never writes it again.
pub fn capture_settings_file() -> PathBuf {
    unified_data_dir().join("capture-settings")
}

/// The cap.* rows of the unified settings file.
///
/// When the unified file carries no cap.* rows, the legacy capture-settings file -
/// read-only - is read instead, so an install that saved its capture choices before
/// the fold keeps them.
pub fn load_capture_rows() -> Vec<(String, String)> {
    let unified = load_extra_settings().capture_rows;
    if !unified.is_empty() {
        return unified;
    }
    read_rows(capture_settings_file())
}

/// The 16 base rows of the unified settings file, in the order the queue settings
/// load reads them positionally. They are the starting-point defaults: a missing
/// row falls back to these values on load, so materialising them when the cap.*
/// rows fold into a data folder that never saved a settings file keeps the
/// positional base layout intact without rewriting any saved choice.
fn default_base_rows_for_dir(dir: Option<&Path>) -> [String; 16] {
    let mut rows = default_base_rows().map(str::to_owned);
    if let Some(dir) = dir {
        if let Ok(raw) = fs::read_to_string(dir.join("studio.json")) {
            if let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) {
                for section in ["overrides", "profile"] {
                    if let Some(h) = doc
                        .get(section)
                        .and_then(|s| s.get("enc.target_height"))
                        .and_then(serde_json::Value::as_u64)
                        .and_then(|v| u32::try_from(v).ok())
                    {
                        if h == 0 || ((16..=4320).contains(&h) && h % 2 == 0) {
                            rows[1] = h.to_string();
                            break;
                        }
                    }
                }
            }
        }
    }
    rows
}

fn default_base_rows() -> [&'static str; 16] {
    [
        "",
        "1080",
        "false",
        "false",
        "true",
        "false",
        "",
        "",
        "false",
        "false",
        "false",
        "false",
        "cpu",
        "false",
        "normal",
        "off",
    ]
}

/// Fold rows into the unified settings file: its cap.* rows are replaced with these and
/// every other line is kept verbatim. The legacy capture-settings file is never written.
pub fn save_capture_rows(rows: &[(String, String)]) -> Result<(), String> {
    let _io_guard = SETTINGS_IO.lock().unwrap_or_else(|e| e.into_inner());
    let path = unified_data_dir().join("settings");
    let mut out = String::new();
    let mut kept = 0usize;
    if let Ok(text) = fs::read_to_string(&path) {
        for line in text.lines() {
            if !line.starts_with("cap.") {
                out.push_str(line);
                out.push('\n');
                kept += 1;
            }
        }
    }
    if kept == 0 {
        // Nothing but cap.* rows to keep, or no file at all: a fresh install.
        // The base layout's default rows come first so the cap.* rows land
        // after the 16 positional base rows instead of in their place.
        out = default_base_rows().join("\n");
        out.push('\n');
    }
    for (k, v) in rows {
        out.push_str(k);
        out.push('=');
        out.push_str(v);
        out.push('\n');
    }
    write_atomic_settings(&path, out.as_bytes())
}

fn read_rows(path: PathBuf) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Ok(text) = fs::read_to_string(path) {
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                let k = k.trim();
                if k.starts_with("cap.") {
                    out.push((k.to_owned(), v.trim().to_owned()));
                }
            }
        }
    }
    out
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
    // `key` is the legacy engines key; map it to the neutral name.
    let neutral: &'static str = match key {
        "DISC_FFMPEG" => "DISC_VIDEO_ENGINE",
        "DISC_VLC" => "DISC_PLAYBACK_ENGINE",
        "DISC_FFPROBE" => "DISC_MEDIA_PROBE",
        _ => "",
    };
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
    let (env_name, env_val) = if neutral.is_empty() {
        (key, env::var(key).ok())
    } else {
        env_alias(neutral)
    };
    // DVD engines.txt: neutral key first, legacy key as alias.
    let lines = engines_lines().unwrap_or_default();
    let (cfg_key, cfg_val) = match engines_alias_value(&lines, key) {
        Some((k, v)) => (k, Some(v)),
        None => (key, None),
    };
    let cfg_name = format!("DVD engines.txt ({cfg_key})");
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some((env_name, env_val)),
        Some((cfg_name.as_str(), cfg_val)),
        gui_val,
        "",
    )
}

pub fn resolve_planner_runner(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("planner_runner");
    let (env_name, env_val) = env_alias("DISC_PLANNER");
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some((env_name, env_val)),
        None,
        &extra.planner_runner,
        "",
    )
}

pub fn resolve_planner_home(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("planner_home");
    let (env_name, env_val) = env_alias("DISC_PLANNER_HOME");
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some((env_name, env_val)),
        None,
        &extra.planner_home,
        "",
    )
}

pub fn resolve_planner_peer(home_dir: &Path, extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("planner_peer");
    let env_val = env::var("DISC_PLANNER_PEER").ok();
    // planner.peer is the neutral file name; queen.peer stays as the legacy alias.
    let neutral_peer = home_dir.join("planner.peer");
    let legacy_peer = home_dir.join("queen.peer");
    let (peer_name, peer_file) = if neutral_peer.is_file() {
        ("planner.peer", neutral_peer)
    } else {
        ("queen.peer", legacy_peer)
    };
    let cfg_val = peer_file.is_file().then(|| peer_file.display().to_string());
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_PLANNER_PEER", env_val)),
        Some((peer_name, cfg_val)),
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

/// The default number of encodes that may run at once. A starting point, not a ceiling.
pub const DEFAULT_PARALLEL_ENCODES: u32 = 2;

/// The measured CPU core count. It is the starting point for the software encoder thread
/// count when compute.threads is not set.
pub fn measured_core_count() -> u32 {
    std::thread::available_parallelism()
        .map(|n| n.get().max(1) as u32)
        .unwrap_or(1)
        .max(1)
}

/// compute.parallel_encodes - how many encodes may run at once.
///
/// Precedence: CLI > env (DISC_PARALLEL_ENCODES) > config > default two. Any value >= 1
/// is honoured and no ceiling clamps it; an encoder needs at least one slot, so one is
/// the genuine floor.
pub fn resolve_parallel_encodes(extra: &ExtraSettings) -> Resolved<u32> {
    if let Some((flag, val)) = get_cli_override("parallel_encodes") {
        let value = val.trim().parse::<u32>().unwrap_or(DEFAULT_PARALLEL_ENCODES);
        return Resolved {
            value: value.max(1),
            source: OverrideSource::Cli(flag),
        };
    }
    if let Ok(val) = env::var("DISC_PARALLEL_ENCODES") {
        if !val.trim().is_empty() {
            let value = val.trim().parse::<u32>().unwrap_or(DEFAULT_PARALLEL_ENCODES);
            return Resolved {
                value: value.max(1),
                source: OverrideSource::Env("DISC_PARALLEL_ENCODES".to_owned()),
            };
        }
    }
    if let Some(n) = extra.parallel_encodes {
        return Resolved {
            value: n.max(1),
            source: OverrideSource::Gui,
        };
    }
    Resolved {
        value: DEFAULT_PARALLEL_ENCODES,
        source: OverrideSource::Default,
    }
}

/// compute.threads - software encoder thread count.
///
/// Precedence: CLI > env (DISC_COMPUTE_THREADS) > config > measured core count. Any value
/// >= 1 is honoured and no ceiling clamps it; an encoder needs at least one thread, so
/// one is the genuine floor.
pub fn resolve_compute_threads(extra: &ExtraSettings) -> Resolved<u32> {
    if let Some((flag, val)) = get_cli_override("compute_threads") {
        let value = val.trim().parse::<u32>().unwrap_or_else(|_| measured_core_count());
        return Resolved {
            value: value.max(1),
            source: OverrideSource::Cli(flag),
        };
    }
    if let Ok(val) = env::var("DISC_COMPUTE_THREADS") {
        if !val.trim().is_empty() {
            let value = val.trim().parse::<u32>().unwrap_or_else(|_| measured_core_count());
            return Resolved {
                value: value.max(1),
                source: OverrideSource::Env("DISC_COMPUTE_THREADS".to_owned()),
            };
        }
    }
    if let Some(n) = extra.threads {
        return Resolved {
            value: n.max(1),
            source: OverrideSource::Gui,
        };
    }
    Resolved {
        value: measured_core_count(),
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

/// The optional user-configured AI backend command for upscaling. An empty command
/// leaves the built-in model or the pure-software baseline in charge.
pub fn resolve_upscale_ai_backend(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("upscale_ai_backend");
    let env_val = env::var("DISC_UPSCALE_AI_BACKEND").ok();
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_UPSCALE_AI_BACKEND", env_val)),
        None,
        &extra.upscale_ai_backend,
        "",
    )
}

/// Median noise reduction applied before upscaling. Off by default.
pub fn resolve_upscale_denoise(extra: &ExtraSettings) -> Resolved<bool> {
    let cli = get_cli_override("upscale_denoise").map(|(f, v)| (f, parse_truthy(&v)));
    let env_val = env::var("DISC_UPSCALE_DENOISE").ok();
    resolve_bool(
        cli.as_ref().map(|(f, v)| (f.as_str(), *v)),
        Some(("DISC_UPSCALE_DENOISE", env_val)),
        extra.upscale_denoise,
        false,
    )
}

/// Effective capture product mode: "standard" (automated professional local recording and
/// disc conversion) or "professional" (multi-pane studio). Legacy values ("basic" -> "standard",
/// "advanced" -> "professional") are canonicalized transparently.
/// Priority: CLI > env (DISC_CAPTURE_MODE) > config > GUI default.
pub fn resolve_capture_mode(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("capture_mode");
    let env_val = env::var("DISC_CAPTURE_MODE").ok();
    let resolved = resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_CAPTURE_MODE", env_val)),
        None,
        &extra.capture_mode,
        "standard",
    );
    Resolved {
        value: match resolved.value.to_ascii_lowercase().as_str() {
            "basic" => "standard".into(),
            "advanced" => "professional".into(),
            mode => mode.to_owned(),
        },
        source: resolved.source,
    }
}

/// True when the effective capture product mode is the Professional (studio) mode.
pub fn capture_mode_is_advanced(extra: &ExtraSettings) -> bool {
    resolve_capture_mode(extra).value == "professional"
}

/// AI assistance master toggle (provider-agnostic; the product runs 100% with AI off).
/// Priority: CLI > env (DISC_AI_ASSIST) > config.
pub fn resolve_ai_assist(extra: &ExtraSettings) -> Resolved<bool> {
    let cli = get_cli_override("ai_assist").map(|(f, v)| (f, parse_truthy(&v)));
    let env_val = env::var("DISC_AI_ASSIST").ok();
    resolve_bool(
        cli.as_ref().map(|(f, v)| (f.as_str(), *v)),
        Some(("DISC_AI_ASSIST", env_val)),
        extra.ai_assist,
        false,
    )
}

/// Detail sharpening applied after upscaling. On by default.
pub fn resolve_upscale_sharpen(extra: &ExtraSettings) -> Resolved<bool> {
    let cli = get_cli_override("upscale_sharpen").map(|(f, v)| (f, parse_truthy(&v)));
    let env_val = env::var("DISC_UPSCALE_SHARPEN").ok();
    resolve_bool(
        cli.as_ref().map(|(f, v)| (f.as_str(), *v)),
        Some(("DISC_UPSCALE_SHARPEN", env_val)),
        extra.upscale_sharpen,
        true,
    )
}

/// AI enhancement quality/speed tier: "auto" (default), "fast", "temporal_ai", or "deep_ai".
pub fn resolve_upscale_mode(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("upscale_mode");
    let env_val = env::var("DISC_UPSCALE_MODE").ok();
    let raw = resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_UPSCALE_MODE", env_val)),
        None,
        &extra.upscale_mode,
        "auto",
    );
    let norm = match raw.value.trim().to_ascii_lowercase().as_str() {
        "fast" => "fast",
        "temporal_ai" | "smart" | "smart_ai" => "temporal_ai",
        "deep_ai" | "max" | "max_ai" => "deep_ai",
        _ => "auto",
    };
    Resolved {
        value: norm.to_owned(),
        source: raw.source,
    }
}

/// Capture automation: start recording automatically when a source is detected.
/// Priority: CLI > env (DISC_CAPTURE_AUTO_RECORD) > config.
pub fn resolve_capture_auto_record(extra: &ExtraSettings) -> Resolved<bool> {
    let cli = get_cli_override("capture_auto_record").map(|(f, v)| (f, parse_truthy(&v)));
    let env_val = env::var("DISC_CAPTURE_AUTO_RECORD").ok();
    resolve_bool(
        cli.as_ref().map(|(f, v)| (f.as_str(), *v)),
        Some(("DISC_CAPTURE_AUTO_RECORD", env_val)),
        extra.capture_auto_record,
        false,
    )
}

/// Environment variables and the CLI override store are process-wide; tests
/// that mutate them hold an exclusive write guard via `test_env_lock()`, while
/// tests that only read environment-backed settings hold a concurrent read
/// guard via `test_env_read_lock()` so parallel readers never race with
/// temporary `TestDataDir` / env overrides.
///
/// The guard and the temporary data directory live in the library crate
/// because the library and the binaries compile the same settings module:
/// one guard keeps every writer in one process on the same lock.
pub static TEST_ENV_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

pub fn test_env_lock() -> std::sync::RwLockWriteGuard<'static, ()> {
    TEST_ENV_LOCK.write().unwrap_or_else(|e| e.into_inner())
}

pub fn test_env_read_lock() -> std::sync::RwLockReadGuard<'static, ()> {
    TEST_ENV_LOCK.read().unwrap_or_else(|e| e.into_inner())
}

/// Point DISC_LIBRARY_DATA at a fresh temporary folder for one test and restore it afterwards.
pub struct TestDataDir {
    previous: Option<std::ffi::OsString>,
    pub path: PathBuf,
}
impl TestDataDir {
    pub fn new(tag: &str) -> Self {
        let path = env::temp_dir().join(format!(
            "disc-library-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&path).unwrap();
        let previous = env::var_os("DISC_LIBRARY_DATA");
        env::set_var("DISC_LIBRARY_DATA", &path);
        Self { previous, path }
    }
}
impl Drop for TestDataDir {
    fn drop(&mut self) {
        match &self.previous {
            Some(v) => env::set_var("DISC_LIBRARY_DATA", v),
            None => env::remove_var("DISC_LIBRARY_DATA"),
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}


/// Read per-operation overrides at dispatch time, including for a live server.
pub fn studio_environment(key: &str) -> Result<Option<(String, String)>, String> {
    let variable = format!("DISC_LIBRARY_{}", key.replace('.', "_").to_ascii_uppercase());
    match std::env::var(&variable) {
        Ok(raw) => Ok(Some((variable, raw))),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(format!("{variable}: {e}")),
    }
}
