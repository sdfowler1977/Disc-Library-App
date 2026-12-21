//! Resolvers and settings storage for the 21 environment/config/CLI settings (DL-103).
//! Precedence is strictly: CLI > env > config file > GUI > default.
//! Persisted as appended adv.<key>=<value> lines in the existing settings file, together
//! with the compute.* rows and the folded cap.* capture rows.
use std::{
    collections::BTreeMap,
    env, fs,
    io::Write,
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
    // Basic = hands-free local recording of played video. Advanced = OBS-style studio.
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
    // The time-base correction engine: every knob the engine exposes is a
    // runtime setting. None of them carries a ceiling the program invented.
    // Row 94: Crosstalk comb filter.
    pub tbc_crosstalk: bool,
    // Row 95: Jitter search limit, in pixels.
    pub tbc_jitter_limit: String,
    // Row 96: Jitter correction strength, a fraction of the measured correction.
    pub tbc_jitter_strength: String,
    // Row 97: Jitter search confidence margin.
    pub tbc_jitter_confidence: String,
    // Row 98: Chroma delay alignment.
    pub tbc_chroma_align: bool,
    // Row 99: Chroma delay search limit, in chroma samples.
    pub tbc_chroma_delay_limit: String,
    // Row 100: Head-switch band detection.
    pub tbc_head_switch: bool,
    // Row 101: Head-switch band inpainting.
    pub tbc_head_switch_inpaint: bool,
    // Row 102: Head-switch band, in rows.
    pub tbc_head_switch_max_lines: String,
    // Row 103: Dropout detection and concealment.
    pub tbc_dropouts: bool,
    // Row 104: Dropout threshold, in code values.
    pub tbc_dropout_threshold: String,
    // Row 105: Longest damaged run replaced, in pixels.
    pub tbc_dropout_max_run: String,
    // Row 106: Temporal reference from the previous picture.
    pub tbc_temporal_reference: bool,
    // Row 107: Motion beyond which the reference is dropped, in code values.
    pub tbc_temporal_motion_limit: String,
    // Row 108: Worker bands for the engine.
    pub tbc_workers: String,
}

impl Default for ExtraSettings {
    fn default() -> Self {
        Self {
            accelerator: "auto".into(),
            accelerator_tile: 256,
            accelerator_halo: 16,
            accelerator_budget_ms: 16.667,
            denoise_grain_mode: "off".into(),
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
            tbc_crosstalk: true,
            tbc_jitter_limit: String::new(),
            tbc_jitter_strength: String::new(),
            tbc_jitter_confidence: String::new(),
            tbc_chroma_align: true,
            tbc_chroma_delay_limit: String::new(),
            tbc_head_switch: true,
            tbc_head_switch_inpaint: true,
            tbc_head_switch_max_lines: String::new(),
            tbc_dropouts: true,
            tbc_dropout_threshold: String::new(),
            tbc_dropout_max_run: String::new(),
            tbc_temporal_reference: true,
            tbc_temporal_motion_limit: String::new(),
            tbc_workers: String::new(),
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
                "adv.accelerator" if matches!(v, "auto" | "npu" | "gpu" | "cpu" | "dsp") => self.accelerator = v.to_owned(),
                "adv.accelerator_tile" if v.parse::<usize>().is_ok_and(|n| n > 0 && i64::try_from(n).is_ok()) => self.accelerator_tile = v.parse().expect("validated tile"),
                "adv.accelerator_halo" if v.parse::<usize>().is_ok_and(|n| i64::try_from(n).is_ok()) => self.accelerator_halo = v.parse().expect("validated halo"),
                "adv.accelerator_budget_ms" if v.parse::<f64>().is_ok_and(|n| n.is_finite() && n > 0.0) => self.accelerator_budget_ms = v.parse().expect("validated budget"),
                "adv.denoise_grain_mode" if matches!(v, "off" | "remove" | "preserve" | "synthesize") => self.denoise_grain_mode = v.to_owned(),
                key @ ("adv.accelerator" | "adv.accelerator_tile" | "adv.accelerator_halo" | "adv.accelerator_budget_ms" | "adv.denoise_grain_mode") => self.invalid_policy_rows.push((key.to_owned(), raw_value.to_owned())),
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
                    self.capture_container = if v.eq_ignore_ascii_case("wmv")
                        || v.eq_ignore_ascii_case("mp4")
                    {
                        "mp4".to_owned()
                    } else {
                        v.to_owned()
                    }
                }
                "adv.capture_audio_tracks" => self.capture_audio_tracks = v.to_owned(),
                "adv.capture_audio_hz" => self.capture_audio_hz = v.to_owned(),
                "adv.capture_audio_channels" => self.capture_audio_channels = v.to_owned(),
                "adv.capture_audio_bitrate_kbps" => self.capture_audio_bitrate_kbps = v.to_owned(),
                "adv.tbc_crosstalk" => self.tbc_crosstalk = parse_truthy(v),
                "adv.tbc_jitter_limit" => self.tbc_jitter_limit = v.to_owned(),
                "adv.tbc_jitter_strength" => self.tbc_jitter_strength = v.to_owned(),
                "adv.tbc_jitter_confidence" => self.tbc_jitter_confidence = v.to_owned(),
                "adv.tbc_chroma_align" => self.tbc_chroma_align = parse_truthy(v),
                "adv.tbc_chroma_delay_limit" => self.tbc_chroma_delay_limit = v.to_owned(),
                "adv.tbc_head_switch" => self.tbc_head_switch = parse_truthy(v),
                "adv.tbc_head_switch_inpaint" => self.tbc_head_switch_inpaint = parse_truthy(v),
                "adv.tbc_head_switch_max_lines" => self.tbc_head_switch_max_lines = v.to_owned(),
                "adv.tbc_dropouts" => self.tbc_dropouts = parse_truthy(v),
                "adv.tbc_dropout_threshold" => self.tbc_dropout_threshold = v.to_owned(),
                "adv.tbc_dropout_max_run" => self.tbc_dropout_max_run = v.to_owned(),
                "adv.tbc_temporal_reference" => self.tbc_temporal_reference = parse_truthy(v),
                "adv.tbc_temporal_motion_limit" => self.tbc_temporal_motion_limit = v.to_owned(),
                "adv.tbc_workers" => self.tbc_workers = v.to_owned(),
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
        let container = if held_container.eq_ignore_ascii_case("wmv")
            || held_container.eq_ignore_ascii_case("mp4")
        {
            "mp4"
        } else {
            self.capture_container.as_str()
        };
        push_str(&mut out, "adv.capture_container", container);
        push_str(&mut out, "adv.capture_audio_tracks", &self.capture_audio_tracks);
        push_str(&mut out, "adv.capture_audio_hz", &self.capture_audio_hz);
        push_str(&mut out, "adv.capture_audio_channels", &self.capture_audio_channels);
        push_str(&mut out, "adv.capture_audio_bitrate_kbps", &self.capture_audio_bitrate_kbps);
        if !self.tbc_crosstalk {
            out.push_str("adv.tbc_crosstalk=false\n");
        }
        push_str(&mut out, "adv.tbc_jitter_limit", &self.tbc_jitter_limit);
        push_str(&mut out, "adv.tbc_jitter_strength", &self.tbc_jitter_strength);
        push_str(&mut out, "adv.tbc_jitter_confidence", &self.tbc_jitter_confidence);
        if !self.tbc_chroma_align {
            out.push_str("adv.tbc_chroma_align=false\n");
        }
        push_str(&mut out, "adv.tbc_chroma_delay_limit", &self.tbc_chroma_delay_limit);
        if !self.tbc_head_switch {
            out.push_str("adv.tbc_head_switch=false\n");
        }
        if !self.tbc_head_switch_inpaint {
            out.push_str("adv.tbc_head_switch_inpaint=false\n");
        }
        push_str(&mut out, "adv.tbc_head_switch_max_lines", &self.tbc_head_switch_max_lines);
        if !self.tbc_dropouts {
            out.push_str("adv.tbc_dropouts=false\n");
        }
        push_str(&mut out, "adv.tbc_dropout_threshold", &self.tbc_dropout_threshold);
        push_str(&mut out, "adv.tbc_dropout_max_run", &self.tbc_dropout_max_run);
        if !self.tbc_temporal_reference {
            out.push_str("adv.tbc_temporal_reference=false\n");
        }
        push_str(&mut out, "adv.tbc_temporal_motion_limit", &self.tbc_temporal_motion_limit);
        push_str(&mut out, "adv.tbc_workers", &self.tbc_workers);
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
    if key == "capture_container" && !value.trim().eq_ignore_ascii_case("mp4") {
        return;
    }
    let value = if key == "capture_container" {
        "mp4"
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

fn read_engines_file(key: &str) -> Option<String> {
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
pub fn save_accelerator_options(accelerator: &str, tile: usize, halo: usize, budget_ms: f64) -> Result<(), String> {
    if !matches!(accelerator, "auto" | "npu" | "gpu" | "cpu" | "dsp")
        || tile == 0 || !budget_ms.is_finite() || budget_ms <= 0.0 {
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
        "adv.accelerator" => matches!(value, "auto" | "npu" | "gpu" | "cpu" | "dsp"),
        "adv.accelerator_tile" => value.parse::<usize>().is_ok_and(|n| n > 0),
        "adv.accelerator_halo" => value.parse::<usize>().is_ok(),
        "adv.accelerator_budget_ms" => value.parse::<f64>().is_ok_and(|n| n.is_finite() && n > 0.0),
        _ => return Err(format!("Unknown accelerator setting: {key}")),
    };
    if !valid { return Err(format!("Invalid {key} value: {value:?}")); }
    save_setting_lines(&[(key, value.to_owned())])
}

fn save_setting_lines(changes: &[(&str, String)]) -> Result<(), String> {
    let path = unified_data_dir().join("settings");
    fs::create_dir_all(path.parent().ok_or("Missing settings directory")?).map_err(|e| e.to_string())?;
    let current = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => default_base_rows().join("\n"),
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
    let tmp = path.with_extension(format!("{}.{}.tmp", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos()));
    let mut file = fs::File::create_new(&tmp).map_err(|e| e.to_string())?;
    file.write_all(format!("{}\n", lines.join("\n")).as_bytes()).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

/// The data directory that holds the unified settings file, resolved the way
/// queue::home resolves it, so the folded cap.* rows sit beside the base rows.
fn unified_data_dir() -> PathBuf {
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
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let mut f =
        fs::File::create_new(&tmp).map_err(|e| format!("Could not open {}: {e}", tmp.display()))?;
    f.write_all(out.as_bytes())
        .map_err(|e| format!("Could not write {}: {e}", tmp.display()))?;
    f.sync_all()
        .map_err(|e| format!("Could not sync {}: {e}", tmp.display()))?;
    drop(f);
    fs::rename(&tmp, &path).map_err(|e| format!("Could not move {}: {e}", tmp.display()))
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

/// Effective capture product mode: "basic" (hands-free local recording of played video) or
/// "professional" (studio). Priority: CLI > env (DISC_CAPTURE_MODE) > config > GUI default.
pub fn resolve_capture_mode(extra: &ExtraSettings) -> Resolved<String> {
    let cli = get_cli_override("capture_mode");
    let env_val = env::var("DISC_CAPTURE_MODE").ok();
    let resolved = resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some(("DISC_CAPTURE_MODE", env_val)),
        None,
        &extra.capture_mode,
        "basic",
    );
    Resolved {
        value: match resolved.value.to_ascii_lowercase().as_str() {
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

fn resolve_bool_with_config(
    cli: Option<(&str, bool)>,
    env_var: Option<(&str, Option<String>)>,
    cfg_file: Option<(&str, Option<bool>)>,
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
    if let Some((name, Some(val))) = cfg_file {
        return Resolved {
            value: val,
            source: OverrideSource::ConfigFile(name.to_owned()),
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

/// Path of the Studio settings file (`studio.json`) in the unified data directory.
pub fn studio_settings_path() -> PathBuf {
    unified_data_dir().join("studio.json")
}

fn validate_studio_tbc_entry(path: &Path, key: &str, value: &serde_json::Value) -> Result<(), String> {
    match key {
        "tbc.crosstalk"
        | "tbc.chroma_align"
        | "tbc.head_switch"
        | "tbc.head_switch_inpaint"
        | "tbc.dropouts"
        | "tbc.temporal_reference" => {
            if value.is_boolean() {
                Ok(())
            } else {
                Err(format!(
                    "{}: {key} must be a boolean, got {value}",
                    path.display()
                ))
            }
        }
        "tbc.jitter_strength" => match value.as_f64() {
            Some(v) if v.is_finite() && (0.0..=1.0).contains(&v) => Ok(()),
            _ => Err(format!(
                "{}: {key} must be a finite number between 0 and 1, got {value}",
                path.display()
            )),
        },
        "tbc.jitter_limit"
        | "tbc.jitter_confidence"
        | "tbc.dropout_threshold"
        | "tbc.temporal_motion_limit" => match value.as_f64() {
            Some(v) if v.is_finite() && v >= 0.0 => Ok(()),
            _ => Err(format!(
                "{}: {key} must be a non-negative finite number, got {value}",
                path.display()
            )),
        },
        "tbc.chroma_delay_limit"
        | "tbc.head_switch_max_lines"
        | "tbc.dropout_max_run"
        | "tbc.workers" => match value.as_i64() {
            Some(v) if v >= 0 => Ok(()),
            _ => Err(format!(
                "{}: {key} must be a non-negative whole number, got {value}",
                path.display()
            )),
        },
        _ => Err(format!("{}: unknown setting {key:?}", path.display())),
    }
}

/// Read persisted Studio overrides from `studio.json` (profile overlaid by overrides).
/// Returns an empty map when `studio.json` does not exist, and an explicit error naming
/// `studio.json` when the file is unreadable, malformed JSON, or contains invalid `tbc.*` values.
pub fn load_studio_overrides() -> Result<BTreeMap<String, serde_json::Value>, String> {
    let path = studio_settings_path();
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let document: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let object = document
        .as_object()
        .ok_or_else(|| format!("{}: expected a JSON object", path.display()))?;
    for mode_key in ["mode", "capture_mode", "adv.capture_mode"] {
        if let Some(value) = object.get(mode_key) {
            if !value.is_string() {
                return Err(format!("{}: {mode_key} must be a string", path.display()));
            }
        }
    }
    if let Some(proposals) = object.get("proposals") {
        if !proposals.is_object() {
            return Err(format!(
                "{}: the proposals section must be an object",
                path.display()
            ));
        }
    }
    let mut merged = BTreeMap::new();
    for section in ["profile", "overrides"] {
        let Some(values) = object.get(section) else {
            continue;
        };
        let values = values.as_object().ok_or_else(|| {
            format!(
                "{}: the {section} section must be an object",
                path.display()
            )
        })?;
        for (key, value) in values {
            if key.starts_with("tbc.") {
                validate_studio_tbc_entry(&path, key, value)?;
            }
            merged.insert(key.clone(), value.clone());
        }
    }
    Ok(merged)
}

/// Persist one or more validated `tbc.*` overrides into `studio.json` atomically,
/// preserving all other sections and keys. Fails explicitly if existing `studio.json` is corrupt.
pub fn save_studio_tbc_overrides(pairs: &[(&str, serde_json::Value)]) -> Result<(), String> {
    let path = studio_settings_path();
    for (key, value) in pairs {
        if !key.starts_with("tbc.") {
            return Err(format!("Expected a tbc.* setting key, got {key:?}"));
        }
        validate_studio_tbc_entry(&path, key, value)?;
    }
    let mut document: serde_json::Value = match fs::read_to_string(&path) {
        Ok(text) => {
            let parsed: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            if !parsed.is_object() {
                return Err(format!("{}: expected a JSON object", path.display()));
            }
            parsed
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => serde_json::json!({
            "mode": "basic",
            "profile": {},
            "overrides": {},
            "proposals": {},
        }),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let root = document
        .as_object_mut()
        .ok_or_else(|| format!("{}: expected a JSON object", path.display()))?;
    if !root.contains_key("overrides") {
        root.insert(
            "overrides".to_owned(),
            serde_json::Value::Object(serde_json::Map::new()),
        );
    }
    let overrides = root
        .get_mut("overrides")
        .and_then(serde_json::Value::as_object_mut)
        .ok_or_else(|| {
            format!(
                "{}: the overrides section must be an object",
                path.display()
            )
        })?;
    for (key, value) in pairs {
        overrides.insert((*key).to_owned(), value.clone());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let mut file = fs::File::create_new(&tmp)
        .map_err(|e| format!("Could not open {}: {e}", tmp.display()))?;
    file.write_all(document.to_string().as_bytes())
        .map_err(|e| format!("Could not write {}: {e}", tmp.display()))?;
    file.sync_all()
        .map_err(|e| format!("Could not sync {}: {e}", tmp.display()))?;
    drop(file);
    fs::rename(&tmp, &path).map_err(|e| format!("Could not move {}: {e}", tmp.display()))
}

// ---------------------------------------------------------------------------
// The time-base correction engine
//
// Every knob the engine exposes is a runtime setting, resolved through the
// same chain as every other setting: CLI > env (DISC_TBC_*) > studio.json >
// GUI > default. None of them carries a ceiling the program invented.
// ---------------------------------------------------------------------------

fn tbc_env(var: &str, studio_key: &str) -> (String, Option<String>) {
    if let Ok(val) = env::var(var) {
        if !val.trim().is_empty() {
            return (var.to_owned(), Some(val));
        }
    }
    if let Ok(Some((studio_var, val))) = studio_environment(studio_key) {
        if !val.trim().is_empty() {
            return (studio_var, Some(val));
        }
    }
    (var.to_owned(), None)
}

fn tbc_switch(
    key: &str,
    var: &str,
    studio_key: &str,
    gui: bool,
    default: bool,
) -> Resolved<bool> {
    let cli = get_cli_override(key).map(|(f, v)| (f, parse_truthy(&v)));
    let (env_name, env_val) = tbc_env(var, studio_key);
    let studio_val = load_studio_overrides()
        .ok()
        .and_then(|map| map.get(studio_key).and_then(serde_json::Value::as_bool));
    resolve_bool_with_config(
        cli.as_ref().map(|(f, v)| (f.as_str(), *v)),
        Some((env_name.as_str(), env_val)),
        Some(("studio.json", studio_val)),
        gui,
        default,
    )
}

fn tbc_number(
    key: &str,
    var: &str,
    studio_key: &str,
    gui: &str,
    default: &str,
) -> Resolved<String> {
    let cli = get_cli_override(key);
    let (env_name, env_val) = tbc_env(var, studio_key);
    let studio_val = load_studio_overrides().ok().and_then(|map| {
        map.get(studio_key)
            .and_then(serde_json::Value::as_number)
            .map(ToString::to_string)
    });
    resolve_str(
        cli.as_ref().map(|(f, v)| (f.as_str(), v.as_str())),
        Some((env_name.as_str(), env_val)),
        Some(("studio.json", studio_val)),
        gui,
        default,
    )
}

/// Crosstalk comb filter: separates the luma and chroma crosstalk of the tape.
/// Priority: CLI > env (DISC_TBC_CROSSTALK) > studio.json > config.
pub fn resolve_tbc_crosstalk(extra: &ExtraSettings) -> Resolved<bool> {
    tbc_switch(
        "tbc_crosstalk",
        "DISC_TBC_CROSSTALK",
        "tbc.crosstalk",
        extra.tbc_crosstalk,
        true,
    )
}

/// Largest horizontal correction the jitter search may apply, in pixels.
/// Priority: CLI > env (DISC_TBC_JITTER_LIMIT) > studio.json > config.
pub fn resolve_tbc_jitter_limit(extra: &ExtraSettings) -> Resolved<String> {
    tbc_number(
        "tbc_jitter_limit",
        "DISC_TBC_JITTER_LIMIT",
        "tbc.jitter_limit",
        &extra.tbc_jitter_limit,
        "8",
    )
}

/// Correction strength, a fraction of the measured jitter correction.
/// Priority: CLI > env (DISC_TBC_JITTER_STRENGTH) > studio.json > config.
pub fn resolve_tbc_jitter_strength(extra: &ExtraSettings) -> Resolved<String> {
    tbc_number(
        "tbc_jitter_strength",
        "DISC_TBC_JITTER_STRENGTH",
        "tbc.jitter_strength",
        &extra.tbc_jitter_strength,
        "1",
    )
}

/// Confidence margin a jitter match has to beat to be accepted.
/// Priority: CLI > env (DISC_TBC_JITTER_CONFIDENCE) > studio.json > config.
pub fn resolve_tbc_jitter_confidence(extra: &ExtraSettings) -> Resolved<String> {
    tbc_number(
        "tbc_jitter_confidence",
        "DISC_TBC_JITTER_CONFIDENCE",
        "tbc.jitter_confidence",
        &extra.tbc_jitter_confidence,
        "0.05",
    )
}

/// Chroma delay alignment against the corrected luma.
/// Priority: CLI > env (DISC_TBC_CHROMA_ALIGN) > studio.json > config.
pub fn resolve_tbc_chroma_align(extra: &ExtraSettings) -> Resolved<bool> {
    tbc_switch(
        "tbc_chroma_align",
        "DISC_TBC_CHROMA_ALIGN",
        "tbc.chroma_align",
        extra.tbc_chroma_align,
        true,
    )
}

/// Chroma delay search limit, in chroma samples.
/// Priority: CLI > env (DISC_TBC_CHROMA_DELAY_LIMIT) > studio.json > config.
pub fn resolve_tbc_chroma_delay_limit(extra: &ExtraSettings) -> Resolved<String> {
    tbc_number(
        "tbc_chroma_delay_limit",
        "DISC_TBC_CHROMA_DELAY_LIMIT",
        "tbc.chroma_delay_limit",
        &extra.tbc_chroma_delay_limit,
        "4",
    )
}

/// Head-switch band detection at the field edges.
/// Priority: CLI > env (DISC_TBC_HEAD_SWITCH) > studio.json > config.
pub fn resolve_tbc_head_switch(extra: &ExtraSettings) -> Resolved<bool> {
    tbc_switch(
        "tbc_head_switch",
        "DISC_TBC_HEAD_SWITCH",
        "tbc.head_switch",
        extra.tbc_head_switch,
        true,
    )
}

/// Head-switch band inpainting from the lines beside the band.
/// Priority: CLI > env (DISC_TBC_HEAD_SWITCH_INPAINT) > studio.json > config.
pub fn resolve_tbc_head_switch_inpaint(extra: &ExtraSettings) -> Resolved<bool> {
    tbc_switch(
        "tbc_head_switch_inpaint",
        "DISC_TBC_HEAD_SWITCH_INPAINT",
        "tbc.head_switch_inpaint",
        extra.tbc_head_switch_inpaint,
        true,
    )
}

/// Head-switch band, in rows.
/// Priority: CLI > env (DISC_TBC_HEAD_SWITCH_MAX_LINES) > studio.json > config.
pub fn resolve_tbc_head_switch_max_lines(extra: &ExtraSettings) -> Resolved<String> {
    tbc_number(
        "tbc_head_switch_max_lines",
        "DISC_TBC_HEAD_SWITCH_MAX_LINES",
        "tbc.head_switch_max_lines",
        &extra.tbc_head_switch_max_lines,
        "16",
    )
}

/// Dropout detection and concealment.
/// Priority: CLI > env (DISC_TBC_DROPOUTS) > studio.json > config.
pub fn resolve_tbc_dropouts(extra: &ExtraSettings) -> Resolved<bool> {
    tbc_switch(
        "tbc_dropouts",
        "DISC_TBC_DROPOUTS",
        "tbc.dropouts",
        extra.tbc_dropouts,
        true,
    )
}

/// Deviation from the local median that marks a dropout, in code values.
/// Priority: CLI > env (DISC_TBC_DROPOUT_THRESHOLD) > studio.json > config.
pub fn resolve_tbc_dropout_threshold(extra: &ExtraSettings) -> Resolved<String> {
    tbc_number(
        "tbc_dropout_threshold",
        "DISC_TBC_DROPOUT_THRESHOLD",
        "tbc.dropout_threshold",
        &extra.tbc_dropout_threshold,
        "48",
    )
}

/// Longest damaged run replaced, in pixels.
/// Priority: CLI > env (DISC_TBC_DROPOUT_MAX_RUN) > studio.json > config.
pub fn resolve_tbc_dropout_max_run(extra: &ExtraSettings) -> Resolved<String> {
    tbc_number(
        "tbc_dropout_max_run",
        "DISC_TBC_DROPOUT_MAX_RUN",
        "tbc.dropout_max_run",
        &extra.tbc_dropout_max_run,
        "8",
    )
}

/// Temporal reference taken from the previous picture.
/// Priority: CLI > env (DISC_TBC_TEMPORAL_REFERENCE) > studio.json > config.
pub fn resolve_tbc_temporal_reference(extra: &ExtraSettings) -> Resolved<bool> {
    tbc_switch(
        "tbc_temporal_reference",
        "DISC_TBC_TEMPORAL_REFERENCE",
        "tbc.temporal_reference",
        extra.tbc_temporal_reference,
        true,
    )
}

/// Motion beyond which the temporal reference is dropped, in code values.
/// Priority: CLI > env (DISC_TBC_TEMPORAL_MOTION_LIMIT) > studio.json > config.
pub fn resolve_tbc_temporal_motion_limit(extra: &ExtraSettings) -> Resolved<String> {
    tbc_number(
        "tbc_temporal_motion_limit",
        "DISC_TBC_TEMPORAL_MOTION_LIMIT",
        "tbc.temporal_motion_limit",
        &extra.tbc_temporal_motion_limit,
        "24",
    )
}

/// Worker bands for the correction engine. Zero picks the usable core count.
/// Priority: CLI > env (DISC_TBC_WORKERS) > studio.json > config.
pub fn resolve_tbc_workers(extra: &ExtraSettings) -> Resolved<String> {
    tbc_number(
        "tbc_workers",
        "DISC_TBC_WORKERS",
        "tbc.workers",
        &extra.tbc_workers,
        "0",
    )
}

/// Environment variables and the CLI override store are process-wide; every test that
/// reads or changes them holds this lock.
#[cfg(test)]
pub(crate) static TEST_ENV_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn test_env_lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Point DISC_LIBRARY_DATA at a fresh temporary folder for one test and restore it afterwards.
#[cfg(test)]
pub(crate) struct TestDataDir {
    previous: Option<std::ffi::OsString>,
    pub(crate) path: PathBuf,
}
#[cfg(test)]
impl TestDataDir {
    pub(crate) fn new(tag: &str) -> Self {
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
#[cfg(test)]
impl Drop for TestDataDir {
    fn drop(&mut self) {
        match &self.previous {
            Some(v) => env::set_var("DISC_LIBRARY_DATA", v),
            None => env::remove_var("DISC_LIBRARY_DATA"),
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    fn env_read_lock() -> std::sync::MutexGuard<'static, ()> {
        super::test_env_lock()
    }
    use super::*;

    #[test]
    fn accelerator_save_keeps_short_existing_settings() {
        let _env_lock = env_read_lock();
        let _data = TestDataDir::new("short-accelerator-settings");
        let path = unified_data_dir().join("settings");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "custom.note=keep\n").unwrap();
        save_accelerator_options("cpu", 1, 0, 1000.0).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("custom.note=keep\n"));
        assert_eq!(load_extra_settings().accelerator_tile, 1);
        assert_eq!(accelerator_options().unwrap(), ("cpu".into(), 1, 0, 1000.0));
    }

    #[test]
    fn accelerator_save_keeps_positional_equals_values() {
        let _env_lock = env_read_lock();
        let _data = TestDataDir::new("positional-equals-settings");
        let path = unified_data_dir().join("settings");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "/media/films=mine\n1080\nadv.denoise_grain_mode=preserve\n").unwrap();
        save_accelerator_options("cpu", 2, 3, 5.0).unwrap();
        let lines = fs::read_to_string(&path).unwrap();
        let rows: Vec<&str> = lines.lines().collect();
        assert_eq!(rows[0], "/media/films=mine");
        assert_eq!(rows[1], "1080");
        assert_eq!(rows[16], "adv.denoise_grain_mode=preserve");
        assert_eq!(accelerator_options().unwrap(), ("cpu".into(), 2, 3, 5.0));
    }

    #[test]
    fn invalid_policy_rows_remain_visible_and_round_trip_until_repaired() {
        let _lock = env_read_lock();
        let _data = TestDataDir::new("invalid-policy-rows");
        let path = unified_data_dir().join("settings");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, format!("{}\nadv.accelerator=unknown\nadv.accelerator_tile=abc\nadv.accelerator_halo=bad\nadv.accelerator_budget_ms=NaN\nadv.denoise_grain_mode=wrong\n", default_base_rows().join("\n"))).unwrap();
        assert!(accelerator_options().unwrap_err().contains("adv.accelerator"));
        assert!(denoise_grain_mode().unwrap_err().contains("adv.denoise_grain_mode"));
        let extra = load_extra_settings();
        let serialized = extra.serialize_lines();
        for row in ["adv.accelerator=unknown", "adv.accelerator_tile=abc", "adv.accelerator_halo=bad", "adv.accelerator_budget_ms=NaN", "adv.denoise_grain_mode=wrong"] {
            assert!(serialized.contains(row));
        }
        save_accelerator_setting("adv.accelerator", "cpu").unwrap();
        assert!(accelerator_options().unwrap_err().contains("adv.accelerator_tile"));
        assert!(fs::read_to_string(&path).unwrap().contains("adv.accelerator_budget_ms=NaN"));
        save_accelerator_setting("adv.accelerator_tile", "512").unwrap();
        save_accelerator_setting("adv.accelerator_halo", "3").unwrap();
        save_accelerator_setting("adv.accelerator_budget_ms", "10.5").unwrap();
        save_grain_mode("preserve").unwrap();
        assert_eq!(accelerator_options().unwrap(), ("cpu".into(), 512, 3, 10.5));
        assert_eq!(denoise_grain_mode().unwrap(), "preserve");
    }

    #[test]
    fn extra_settings_roundtrip_and_default_compatibility() {
        let def = ExtraSettings::default();
        assert_eq!(def.serialize_lines(), "");

        let full = ExtraSettings {
            accelerator: "npu".into(),
            accelerator_tile: 128,
            accelerator_halo: 8,
            accelerator_budget_ms: 12.5,
            denoise_grain_mode: "preserve".into(),
            invalid_policy_rows: Vec::new(),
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
            upscale_ai_backend: "C:\\gui\\backend --model large".into(),
            upscale_denoise: true,
            upscale_sharpen: false,
            capture_mode: "advanced".into(),
            capture_scene: "Main scene".into(),
            capture_layers: "Screen;Audio;Camera".into(),
            capture_stream: "rtmp://example.live/app/key".into(),
            capture_camera_fx: true,
            capture_mic_fx: true,
            capture_card: "Capture card 1".into(),
            capture_encoder_tune: "quality".into(),
            ai_assist: true,
            capture_auto_record: true,
            parallel_encodes: Some(4),
            threads: Some(3),
            capture_rows: vec![
                ("cap.basic.fps".to_owned(), "24".to_owned()),
                ("cap.adv.record".to_owned(), "true".to_owned()),
            ],
            capture_video_bitrate_kbps: "60000".into(),
            capture_fps: "120".into(),
            capture_rate_control: "cbr".into(),
            capture_codec: "hevc".into(),
            capture_keyframes: "120".into(),
            capture_bframes: "4".into(),
            capture_lookahead: "8".into(),
            capture_timing: "cfr".into(),
            capture_container: "mp4".into(),
            capture_audio_tracks: "aac:48000:2:16:256;pcm:48000:2:16:0".into(),
            capture_audio_hz: "48000".into(),
            capture_audio_channels: "2".into(),
            capture_audio_bitrate_kbps: "256".into(),
            tbc_crosstalk: false,
            tbc_jitter_limit: "6".into(),
            tbc_jitter_strength: "0.5".into(),
            tbc_jitter_confidence: "0.1".into(),
            tbc_chroma_align: false,
            tbc_chroma_delay_limit: "3".into(),
            tbc_head_switch: false,
            tbc_head_switch_inpaint: false,
            tbc_head_switch_max_lines: "12".into(),
            tbc_dropouts: false,
            tbc_dropout_threshold: "40".into(),
            tbc_dropout_max_run: "6".into(),
            tbc_temporal_reference: false,
            tbc_temporal_motion_limit: "20".into(),
            tbc_workers: "4".into(),
        };
        let text = full.serialize_lines();
        let mut loaded = ExtraSettings::default();
        loaded.load_from_lines(text.lines());
        assert_eq!(loaded, full);
        // The 0.4.41 inventory rows 1-70 keep their exact meaning: the new capture rows are
        // additive and never rewrite an earlier row.
        assert_eq!(def.capture_mode, "");
        assert_eq!(def.capture_scene, "");
        assert_eq!(def.capture_layers, "");
        assert_eq!(def.capture_stream, "");
        assert!(!def.capture_camera_fx);
        assert!(!def.capture_mic_fx);
        assert_eq!(def.capture_card, "");
        assert_eq!(def.capture_encoder_tune, "");
        assert!(!def.ai_assist);
        assert!(!def.capture_auto_record);
        // The runtime capture rows 81-93 are additive too: a default file
        // holds no runtime choice, so the engine's own defaults stand.
        assert_eq!(def.capture_video_bitrate_kbps, "");
        assert_eq!(def.capture_fps, "");
        assert_eq!(def.capture_rate_control, "");
        assert_eq!(def.capture_codec, "");
        assert_eq!(def.capture_keyframes, "");
        assert_eq!(def.capture_bframes, "");
        assert_eq!(def.capture_lookahead, "");
        assert_eq!(def.capture_timing, "");
        assert_eq!(def.capture_container, "");
        assert_eq!(def.capture_audio_tracks, "");
        assert_eq!(def.capture_audio_hz, "");
        assert_eq!(def.capture_audio_channels, "");
        assert_eq!(def.capture_audio_bitrate_kbps, "");
        // The time-base correction rows are additive too: the switches start
        // on and the numbers start empty, so the engine's own defaults stand.
        assert!(def.tbc_crosstalk);
        assert!(def.tbc_chroma_align);
        assert!(def.tbc_head_switch);
        assert!(def.tbc_head_switch_inpaint);
        assert!(def.tbc_dropouts);
        assert!(def.tbc_temporal_reference);
        assert_eq!(def.tbc_jitter_limit, "");
        assert_eq!(def.tbc_jitter_strength, "");
        assert_eq!(def.tbc_jitter_confidence, "");
        assert_eq!(def.tbc_chroma_delay_limit, "");
        assert_eq!(def.tbc_head_switch_max_lines, "");
        assert_eq!(def.tbc_dropout_threshold, "");
        assert_eq!(def.tbc_dropout_max_run, "");
        assert_eq!(def.tbc_temporal_motion_limit, "");
        assert_eq!(def.tbc_workers, "");
    }

    #[test]
    fn persisted_wmv_capture_container_migrates_to_mp4() {
        let mut settings = ExtraSettings::default();
        settings.load_from_lines(["adv.capture_container=WMV"].iter().copied());
        assert_eq!(settings.capture_container, "mp4");
        assert_eq!(settings.serialize_lines(), "adv.capture_container=mp4\n");

        settings.capture_container = "wmv".to_owned();
        assert_eq!(settings.serialize_lines(), "adv.capture_container=mp4\n");
    }

    #[test]
    fn capture_cli_override_rejects_a_new_wmv_choice() {
        let _env_lock = env_read_lock();
        clear_cli_overrides();
        set_cli_override("capture_container", "--capture-container", "mp4");
        set_cli_override("capture_container", "--capture-container", "wmv");
        assert_eq!(
            get_cli_override("capture_container"),
            Some(("--capture-container".to_owned(), "mp4".to_owned()))
        );
        clear_cli_overrides();
    }

    #[test]
    fn precedence_cli_over_env_over_config_over_gui_over_default() {
        let _env_lock = env_read_lock();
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
        let _env_lock = env_read_lock();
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
    fn all_21_hidden_settings_resolvers_respect_gui_and_cli_overrides() {
        let _env_lock = env_read_lock();
        clear_cli_overrides();
        let tmp = env::temp_dir().join("dl103_test_home");
        let extra = ExtraSettings {
            accelerator: "gpu".into(),
            accelerator_tile: 256,
            accelerator_halo: 16,
            accelerator_budget_ms: 16.667,
            denoise_grain_mode: "off".into(),
            invalid_policy_rows: Vec::new(),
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
            upscale_ai_backend: "C:\\gui\\backend".into(),
            upscale_denoise: true,
            upscale_sharpen: false,
            capture_mode: "advanced".into(),
            capture_scene: "Gui scene".into(),
            capture_layers: "Screen;Audio".into(),
            capture_stream: "rtmp://gui.live/app/key".into(),
            capture_camera_fx: true,
            capture_mic_fx: true,
            capture_card: "Gui card".into(),
            capture_encoder_tune: "quality".into(),
            ai_assist: true,
            capture_auto_record: true,
            parallel_encodes: Some(4),
            threads: Some(3),
            capture_rows: vec![],
            capture_video_bitrate_kbps: "60000".into(),
            capture_fps: "120".into(),
            capture_rate_control: "cbr".into(),
            capture_codec: "hevc".into(),
            capture_keyframes: "120".into(),
            capture_bframes: "4".into(),
            capture_lookahead: "8".into(),
            capture_timing: "cfr".into(),
            capture_container: "mp4".into(),
            capture_audio_tracks: "aac:48000:2:16:256;pcm:48000:2:16:0".into(),
            capture_audio_hz: "48000".into(),
            capture_audio_channels: "2".into(),
            capture_audio_bitrate_kbps: "256".into(),
            tbc_crosstalk: true,
            tbc_jitter_limit: "7".into(),
            tbc_jitter_strength: "0.75".into(),
            tbc_jitter_confidence: "0.2".into(),
            tbc_chroma_align: true,
            tbc_chroma_delay_limit: "5".into(),
            tbc_head_switch: true,
            tbc_head_switch_inpaint: true,
            tbc_head_switch_max_lines: "20".into(),
            tbc_dropouts: true,
            tbc_dropout_threshold: "50".into(),
            tbc_dropout_max_run: "10".into(),
            tbc_temporal_reference: true,
            tbc_temporal_motion_limit: "30".into(),
            tbc_workers: "2".into(),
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
        set_cli_override("upscale_ai_backend", "--upscale-ai-backend", "C:\\cli\\backend");
        set_cli_override("upscale_denoise", "--upscale-denoise", "false");
        set_cli_override("upscale_sharpen", "--upscale-sharpen", "true");
        set_cli_override("capture_mode", "--capture-mode", "basic");
        set_cli_override("ai_assist", "--ai-assist", "false");
        set_cli_override("capture_auto_record", "--capture-auto-record", "false");
        // The runtime capture rows 81-93 answer to the command line too.
        set_cli_override("capture_video_bitrate_kbps", "--capture-bitrate", "80000");
        set_cli_override("capture_fps", "--capture-fps", "240");
        set_cli_override("capture_rate_control", "--capture-rate-control", "lossless");
        set_cli_override("capture_codec", "--capture-codec", "av1");
        set_cli_override("capture_keyframes", "--capture-keyframes", "480");
        set_cli_override("capture_bframes", "--capture-bframes", "4");
        set_cli_override("capture_lookahead", "--capture-lookahead", "8");
        set_cli_override("capture_timing", "--capture-timing", "cfr");
        set_cli_override("capture_container", "--capture-container", "mp4");
        set_cli_override(
            "capture_audio_tracks",
            "--capture-audio-tracks",
            "aac:48000:2:16:320;pcm:48000:2:16:0;aac:48000:6:24:384;pcm:96000:8:24:0;aac:44100:2:16:256;pcm:48000:2:16:0",
        );
        set_cli_override("capture_audio_hz", "--capture-audio-hz", "96000");
        set_cli_override("capture_audio_channels", "--capture-audio-channels", "6");
        set_cli_override("capture_audio_bitrate_kbps", "--capture-audio-bitrate", "320");
        // The time-base correction knobs answer to the command line too.
        set_cli_override("tbc_crosstalk", "--tbc-crosstalk", "false");
        set_cli_override("tbc_jitter_limit", "--tbc-jitter-limit", "12");
        set_cli_override("tbc_jitter_strength", "--tbc-jitter-strength", "0.25");
        set_cli_override("tbc_jitter_confidence", "--tbc-jitter-confidence", "0.9");
        set_cli_override("tbc_chroma_align", "--tbc-chroma-align", "false");
        set_cli_override("tbc_chroma_delay_limit", "--tbc-chroma-delay-limit", "9");
        set_cli_override("tbc_head_switch", "--tbc-head-switch", "false");
        set_cli_override("tbc_head_switch_inpaint", "--tbc-head-switch-inpaint", "false");
        set_cli_override("tbc_head_switch_max_lines", "--tbc-head-switch-max-lines", "40");
        set_cli_override("tbc_dropouts", "--tbc-dropouts", "false");
        set_cli_override("tbc_dropout_threshold", "--tbc-dropout-threshold", "80");
        set_cli_override("tbc_dropout_max_run", "--tbc-dropout-max-run", "20");
        set_cli_override("tbc_temporal_reference", "--tbc-temporal-reference", "false");
        set_cli_override("tbc_temporal_motion_limit", "--tbc-temporal-motion-limit", "60");
        set_cli_override("tbc_workers", "--tbc-workers", "8");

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
        assert_eq!(resolve_upscale_ai_backend(&extra).value, "C:\\cli\\backend");
        assert!(!resolve_upscale_denoise(&extra).value);
        assert!(resolve_upscale_sharpen(&extra).value);
        // The GUI asked for "advanced" but the command line asked for "basic": CLI wins.
        assert_eq!(resolve_capture_mode(&extra).value, "basic");
        assert!(!resolve_ai_assist(&extra).value);
        assert!(!resolve_capture_auto_record(&extra).value);
        // The runtime capture rows carry the command line's choices whole.
        assert_eq!(
            get_cli_override("capture_video_bitrate_kbps").map(|(_, v)| v),
            Some("80000".to_string())
        );
        assert_eq!(
            get_cli_override("capture_fps").map(|(_, v)| v),
            Some("240".to_string())
        );
        assert_eq!(
            get_cli_override("capture_rate_control").map(|(_, v)| v),
            Some("lossless".to_string())
        );
        assert_eq!(
            get_cli_override("capture_codec").map(|(_, v)| v),
            Some("av1".to_string())
        );
        assert_eq!(
            get_cli_override("capture_container").map(|(_, v)| v),
            Some("mp4".to_string())
        );
        assert_eq!(
            get_cli_override("capture_audio_tracks").map(|(_, v)| v),
            Some(
                "aac:48000:2:16:320;pcm:48000:2:16:0;aac:48000:6:24:384;pcm:96000:8:24:0;aac:44100:2:16:256;pcm:48000:2:16:0"
                    .to_string()
            )
        );
        // The GUI asked for the switches on and the command line asked them
        // off: the command line wins, and the numbers carry its values.
        assert!(!resolve_tbc_crosstalk(&extra).value);
        assert_eq!(resolve_tbc_jitter_limit(&extra).value, "12");
        assert_eq!(resolve_tbc_jitter_strength(&extra).value, "0.25");
        assert_eq!(resolve_tbc_jitter_confidence(&extra).value, "0.9");
        assert!(!resolve_tbc_chroma_align(&extra).value);
        assert_eq!(resolve_tbc_chroma_delay_limit(&extra).value, "9");
        assert!(!resolve_tbc_head_switch(&extra).value);
        assert!(!resolve_tbc_head_switch_inpaint(&extra).value);
        assert_eq!(resolve_tbc_head_switch_max_lines(&extra).value, "40");
        assert!(!resolve_tbc_dropouts(&extra).value);
        assert_eq!(resolve_tbc_dropout_threshold(&extra).value, "80");
        assert_eq!(resolve_tbc_dropout_max_run(&extra).value, "20");
        assert!(!resolve_tbc_temporal_reference(&extra).value);
        assert_eq!(resolve_tbc_temporal_motion_limit(&extra).value, "60");
        assert_eq!(resolve_tbc_workers(&extra).value, "8");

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

    // Environment variables are process-wide; serialize tests that change them.

    struct EnvGuard(Vec<(&'static str, Option<std::ffi::OsString>)>);
    impl EnvGuard {
        fn clear(vars: &[&'static str]) -> Self {
            let saved = vars.iter().map(|k| (*k, env::var_os(k))).collect();
            for k in vars {
                env::remove_var(k);
            }
            EnvGuard(saved)
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (k, v) in &self.0 {
                match v {
                    Some(v) => env::set_var(k, v),
                    None => env::remove_var(k),
                }
            }
        }
    }

    const ALIAS_ENV: &[&str] = &[
        "DISC_PLANNER", "DISC_RLLM", "DISC_PLANNER_HOME", "DISC_RLLM_HOME",
        "DISC_VIDEO_ENGINE", "DISC_FFMPEG", "DISC_PLAYBACK_ENGINE", "DISC_VLC",
        "DISC_MEDIA_PROBE", "DISC_FFPROBE",
    ];

    #[test]
    fn alias_pairs_resolve_the_same_way() {
        let _lock = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvGuard::clear(ALIAS_ENV);
        let extra = ExtraSettings::default();
        for (neutral, legacy, which) in [
            ("DISC_PLANNER", "DISC_RLLM", 0),
            ("DISC_PLANNER_HOME", "DISC_RLLM_HOME", 1),
            ("DISC_VIDEO_ENGINE", "DISC_FFMPEG", 2),
            ("DISC_PLAYBACK_ENGINE", "DISC_VLC", 3),
            ("DISC_MEDIA_PROBE", "DISC_FFPROBE", 4),
        ] {
            let resolve = |extra: &ExtraSettings| -> Resolved<String> {
                match which {
                    0 => resolve_planner_runner(extra),
                    1 => resolve_planner_home(extra),
                    2 => resolve_engine("DISC_FFMPEG", extra),
                    3 => resolve_engine("DISC_VLC", extra),
                    _ => resolve_engine("DISC_FFPROBE", extra),
                }
            };
            env::set_var(neutral, "alias-value");
            let a = resolve(&extra);
            env::remove_var(neutral);
            env::set_var(legacy, "alias-value");
            let b = resolve(&extra);
            env::remove_var(legacy);
            assert_eq!(a.value, "alias-value", "{neutral}");
            assert_eq!(a.value, b.value, "{neutral} vs {legacy}");
            assert_eq!(a.source, OverrideSource::Env(neutral.to_owned()));
            assert_eq!(b.source, OverrideSource::Env(legacy.to_owned()));
        }
    }

    #[test]
    fn neutral_name_beats_legacy_name_when_both_are_set() {
        let _lock = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvGuard::clear(ALIAS_ENV);
        let extra = ExtraSettings::default();
        env::set_var("DISC_PLANNER", "neutral-runner");
        env::set_var("DISC_RLLM", "legacy-runner");
        env::set_var("DISC_PLANNER_HOME", "neutral-home");
        env::set_var("DISC_RLLM_HOME", "legacy-home");
        env::set_var("DISC_VIDEO_ENGINE", "neutral-video");
        env::set_var("DISC_FFMPEG", "legacy-video");
        env::set_var("DISC_PLAYBACK_ENGINE", "neutral-play");
        env::set_var("DISC_VLC", "legacy-play");
        env::set_var("DISC_MEDIA_PROBE", "neutral-probe");
        env::set_var("DISC_FFPROBE", "legacy-probe");
        assert_eq!(resolve_planner_runner(&extra).value, "neutral-runner");
        assert_eq!(resolve_planner_home(&extra).value, "neutral-home");
        assert_eq!(resolve_engine("DISC_FFMPEG", &extra).value, "neutral-video");
        assert_eq!(resolve_engine("DISC_VLC", &extra).value, "neutral-play");
        assert_eq!(resolve_engine("DISC_FFPROBE", &extra).value, "neutral-probe");
        // Code that still reads the legacy name sees the neutral value after startup mapping.
        apply_env_aliases();
        assert_eq!(env::var("DISC_RLLM").unwrap(), "neutral-runner");
        assert_eq!(env::var("DISC_RLLM_HOME").unwrap(), "neutral-home");
        assert_eq!(env::var("DISC_FFMPEG").unwrap(), "neutral-video");
        assert_eq!(env::var("DISC_VLC").unwrap(), "neutral-play");
        assert_eq!(env::var("DISC_FFPROBE").unwrap(), "neutral-probe");
    }

    #[test]
    fn planner_peer_reads_neutral_file_before_legacy_file() {
        // Reads CLI overrides and the environment; serialize with tests that change them.
        let _env_lock = env_read_lock();
        let tmp = env::temp_dir().join(format!("dl103-peer-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let extra = ExtraSettings::default();
        fs::write(tmp.join("queen.peer"), "legacy").unwrap();
        let legacy = resolve_planner_peer(&tmp, &extra);
        assert_eq!(legacy.value, tmp.join("queen.peer").display().to_string());
        assert_eq!(legacy.source, OverrideSource::ConfigFile("queen.peer".into()));
        fs::write(tmp.join("planner.peer"), "neutral").unwrap();
        let neutral = resolve_planner_peer(&tmp, &extra);
        assert_eq!(neutral.value, tmp.join("planner.peer").display().to_string());
        assert_eq!(neutral.source, OverrideSource::ConfigFile("planner.peer".into()));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_aliases_keep_legacy_flags_and_accept_neutral_flags() {
        let _env_lock = env_read_lock();
        clear_cli_overrides();
        let extra = ExtraSettings::default();
        set_cli_override("queen_dvd_source", "--guided-dvd", "D:\\");
        let a = resolve_queen_dvd_source(&extra);
        set_cli_override("queen_dvd_source", "--queen-dvd", "D:\\");
        let b = resolve_queen_dvd_source(&extra);
        assert_eq!(a.value, b.value);
        assert_eq!(a.source, OverrideSource::Cli("--guided-dvd".into()));
        assert_eq!(b.source, OverrideSource::Cli("--queen-dvd".into()));
        set_cli_override("library_scan_queen", "--library-scan --guided", "true");
        let c = resolve_library_scan_queen(&extra);
        set_cli_override("library_scan_queen", "--library-scan --queen", "true");
        let d = resolve_library_scan_queen(&extra);
        assert!(c.value && d.value);
        clear_cli_overrides();
    }

    #[test]
    fn tooltip_shows_neutral_by_default_and_legacy_only_when_in_use() {
        let ui = include_str!("overrides_ui.rs");
        let defaults: Vec<&str> = ui.lines().filter(|l| l.contains("tooltip_lines(")).collect();
        assert!(defaults.len() >= 20);
        for line in &defaults {
            let lower = line.to_lowercase();
            for b in ["queen", "rllm", "ffmpeg", "vlc", "ffprobe"] {
                assert!(!lower.contains(b), "default tooltip leaks {b:?}: {line}");
            }
        }
        let d = tooltip_lines("DISC_PLANNER", &OverrideSource::Default);
        assert_eq!(d, vec!["Can be set by: DISC_PLANNER".to_string()]);
        let legacy = tooltip_lines("DISC_PLANNER", &OverrideSource::Env("DISC_RLLM".into()));
        assert_eq!(legacy[1], "Set by environment: DISC_RLLM");
        let neutral = tooltip_lines("DISC_PLANNER", &OverrideSource::Env("DISC_PLANNER".into()));
        assert_eq!(neutral[1], "Set by environment: DISC_PLANNER");
        let cli = tooltip_lines("--guided-dvd", &OverrideSource::Cli("--queen-dvd".into()));
        assert_eq!(
            cli,
            vec![
                "Can be set by: --guided-dvd".to_string(),
                "Set by command line: --queen-dvd".to_string()
            ]
        );
    }

    #[test]
    fn engines_txt_neutral_key_wins_and_legacy_key_still_works() {
        let legacy_only: Vec<String> = vec!["DISC_VLC=C:\\legacy\\reader.exe".into(), "DISC_FFMPEG=C:\\legacy\\enc.exe".into()];
        let both: Vec<String> = vec![
            "DISC_VLC=C:\\legacy\\reader.exe".into(),
            "DISC_PLAYBACK_ENGINE=C:\\neutral\\reader.exe".into(),
            "DISC_FFMPEG=C:\\legacy\\enc.exe".into(),
            "DISC_VIDEO_ENGINE=C:\\neutral\\enc.exe".into(),
            "DISC_MEDIA_PROBE=C:\\neutral\\probe.exe".into(),
        ];
        assert_eq!(engines_alias_value(&legacy_only, "DISC_VLC"), Some(("DISC_VLC", "C:\\legacy\\reader.exe".to_string())));
        assert_eq!(engines_alias_value(&legacy_only, "DISC_FFMPEG"), Some(("DISC_FFMPEG", "C:\\legacy\\enc.exe".to_string())));
        assert_eq!(engines_alias_value(&both, "DISC_VLC"), Some(("DISC_PLAYBACK_ENGINE", "C:\\neutral\\reader.exe".to_string())));
        assert_eq!(engines_alias_value(&both, "DISC_FFMPEG"), Some(("DISC_VIDEO_ENGINE", "C:\\neutral\\enc.exe".to_string())));
        assert_eq!(engines_alias_value(&both, "DISC_FFPROBE"), Some(("DISC_MEDIA_PROBE", "C:\\neutral\\probe.exe".to_string())));
        assert_eq!(engines_alias_value(&legacy_only, "DISC_FFPROBE"), None);
    }

    #[test]
    fn override_precedence_cli_env_config_gui_default() {
        let _lock = super::test_env_lock();
        let _env = EnvGuard::clear(&["DISC_TITLES_TSV", "DISC_SEQUENTIAL", "DISC_LIBRARY_DATA"]);
        let data = super::TestDataDir::new("precedence");
        clear_cli_overrides();

        // Path setting: titles.tsv. Config layer is the titles.tsv file in the data folder.
        let default_titles = data.path.join("titles.tsv");
        let mut gui = ExtraSettings::default();
        let r = resolve_titles_tsv(&data.path, &gui);
        assert_eq!(r.source, OverrideSource::Default);
        assert_eq!(r.value, default_titles);

        gui.titles_tsv = "gui-titles.tsv".into();
        let r = resolve_titles_tsv(&data.path, &gui);
        assert_eq!(r.source, OverrideSource::Gui);
        assert_eq!(r.value, PathBuf::from("gui-titles.tsv"));

        fs::write(&default_titles, "KEY\tTitle\n").unwrap();
        let r = resolve_titles_tsv(&data.path, &gui);
        assert_eq!(r.source, OverrideSource::ConfigFile("titles.tsv".into()));
        assert_eq!(r.value, default_titles);

        env::set_var("DISC_TITLES_TSV", "env-titles.tsv");
        let r = resolve_titles_tsv(&data.path, &gui);
        assert_eq!(r.source, OverrideSource::Env("DISC_TITLES_TSV".into()));
        assert_eq!(r.value, PathBuf::from("env-titles.tsv"));

        set_cli_override("titles_tsv", "--titles-tsv", "cli-titles.tsv");
        let r = resolve_titles_tsv(&data.path, &gui);
        assert_eq!(r.source, OverrideSource::Cli("--titles-tsv".into()));
        assert_eq!(r.value, PathBuf::from("cli-titles.tsv"));

        // Peel layers back off in reverse order.
        clear_cli_overrides();
        assert_eq!(resolve_titles_tsv(&data.path, &gui).source, OverrideSource::Env("DISC_TITLES_TSV".into()));
        env::remove_var("DISC_TITLES_TSV");
        assert_eq!(resolve_titles_tsv(&data.path, &gui).source, OverrideSource::ConfigFile("titles.tsv".into()));
        fs::remove_file(&default_titles).unwrap();
        assert_eq!(resolve_titles_tsv(&data.path, &gui).source, OverrideSource::Gui);
        gui.titles_tsv.clear();
        assert_eq!(resolve_titles_tsv(&data.path, &gui).source, OverrideSource::Default);

        // Bool setting: sequential processing. It has no config-file layer; its saved
        // Advanced value (the settings file) is the GUI layer.
        let mut gui = ExtraSettings::default();
        let r = resolve_sequential(&gui);
        assert_eq!((r.value, r.source), (false, OverrideSource::Default));

        gui.sequential = true;
        let r = resolve_sequential(&gui);
        assert_eq!((r.value, r.source), (true, OverrideSource::Gui));

        env::set_var("DISC_SEQUENTIAL", "false");
        let r = resolve_sequential(&gui);
        assert_eq!((r.value, r.source), (false, OverrideSource::Env("DISC_SEQUENTIAL".into())));

        set_cli_override("sequential", "--sequential", "true");
        let r = resolve_sequential(&gui);
        assert_eq!((r.value, r.source), (true, OverrideSource::Cli("--sequential".into())));

        clear_cli_overrides();
        assert_eq!(resolve_sequential(&gui).source, OverrideSource::Env("DISC_SEQUENTIAL".into()));
        env::remove_var("DISC_SEQUENTIAL");
        assert_eq!(resolve_sequential(&gui).source, OverrideSource::Gui);
        gui.sequential = false;
        assert_eq!(resolve_sequential(&gui).source, OverrideSource::Default);
        clear_cli_overrides();
    }

    #[test]
    fn compute_and_capture_rows_round_trip_through_the_unified_file() {
        let def = ExtraSettings::default();
        assert_eq!(def.serialize_lines(), "");

        let mut ex = ExtraSettings::default();
        ex.parallel_encodes = Some(8);
        ex.threads = Some(64);
        ex.capture_rows = vec![
            ("cap.basic.fps".to_owned(), "24".to_owned()),
            // An unknown cap.* row is carried, not dropped.
            ("cap.future.setting".to_owned(), "7".to_owned()),
        ];
        let text = ex.serialize_lines();
        assert!(text.contains("compute.parallel_encodes=8\n"));
        assert!(text.contains("compute.threads=64\n"));
        assert!(text.contains("cap.basic.fps=24\n"));
        assert!(text.contains("cap.future.setting=7\n"));
        let mut loaded = ExtraSettings::default();
        loaded.load_from_lines(text.lines());
        assert_eq!(loaded, ex);
    }

    #[test]
    fn parallel_encodes_default_floor_and_no_ceiling() {
        let _lock = super::test_env_lock();
        let _env = EnvGuard::clear(&["DISC_PARALLEL_ENCODES"]);
        clear_cli_overrides();

        let ex = ExtraSettings::default();
        // The default of two is the starting point.
        let r = resolve_parallel_encodes(&ex);
        assert_eq!(r.value, DEFAULT_PARALLEL_ENCODES);
        assert_eq!(r.source, OverrideSource::Default);

        // A saved value above the old cap of two is honoured: no ceiling clamps it.
        let mut ex = ExtraSettings::default();
        ex.parallel_encodes = Some(8);
        let r = resolve_parallel_encodes(&ex);
        assert_eq!(r.value, 8);
        assert_eq!(r.source, OverrideSource::Gui);

        // The genuine floor: an encoder needs at least one slot.
        ex.parallel_encodes = Some(0);
        assert_eq!(resolve_parallel_encodes(&ex).value, 1);

        // Env beats config, CLI beats env.
        env::set_var("DISC_PARALLEL_ENCODES", "6");
        let mut ex = ExtraSettings::default();
        ex.parallel_encodes = Some(8);
        let r = resolve_parallel_encodes(&ex);
        assert_eq!(r.value, 6);
        assert_eq!(r.source, OverrideSource::Env("DISC_PARALLEL_ENCODES".to_owned()));
        set_cli_override("parallel_encodes", "--parallel-encodes", "3");
        let r = resolve_parallel_encodes(&ex);
        assert_eq!(r.value, 3);
        assert_eq!(r.source, OverrideSource::Cli("--parallel-encodes".to_owned()));
        clear_cli_overrides();
    }

    #[test]
    fn compute_threads_default_cores_floor_and_no_ceiling() {
        let _lock = super::test_env_lock();
        let _env = EnvGuard::clear(&["DISC_COMPUTE_THREADS"]);
        clear_cli_overrides();

        let cores = measured_core_count();
        let ex = ExtraSettings::default();
        // The default is the measured core count.
        let r = resolve_compute_threads(&ex);
        assert_eq!(r.value, cores);
        assert_eq!(r.source, OverrideSource::Default);

        // A saved value above the old cap of eight is honoured: no ceiling clamps it.
        let mut ex = ExtraSettings::default();
        ex.threads = Some(64);
        assert_eq!(resolve_compute_threads(&ex).value, 64);

        // The genuine floor: an encoder needs at least one thread.
        ex.threads = Some(0);
        assert_eq!(resolve_compute_threads(&ex).value, 1);

        // Env beats config, CLI beats env.
        env::set_var("DISC_COMPUTE_THREADS", "4");
        let mut ex = ExtraSettings::default();
        ex.threads = Some(64);
        let r = resolve_compute_threads(&ex);
        assert_eq!(r.value, 4);
        assert_eq!(r.source, OverrideSource::Env("DISC_COMPUTE_THREADS".to_owned()));
        set_cli_override("compute_threads", "--compute-threads", "2");
        let r = resolve_compute_threads(&ex);
        assert_eq!(r.value, 2);
        assert_eq!(r.source, OverrideSource::Cli("--compute-threads".to_owned()));
        clear_cli_overrides();
    }

    #[test]
    fn legacy_capture_settings_migrate_and_stay_read_only() {
        let _lock = super::test_env_lock();
        let data = super::TestDataDir::new("capture-fold");

        // A pre-fold install: the capture choices live in the legacy file.
        let legacy = "cap.basic.fps=24\ncap.adv.record=false\ncap.adv.video_kbps=4000\n";
        fs::write(data.path.join("capture-settings"), legacy).unwrap();

        // The unified file carries no cap.* rows yet: the legacy rows are read
        // for migration, read-only.
        let rows = load_capture_rows();
        assert_eq!(
            rows,
            vec![
                ("cap.basic.fps".to_owned(), "24".to_owned()),
                ("cap.adv.record".to_owned(), "false".to_owned()),
                ("cap.adv.video_kbps".to_owned(), "4000".to_owned()),
            ]
        );

        // Fold the rows into the unified settings file; the base rows and the
        // advanced rows stay verbatim.
        fs::write(
            data.path.join("settings"),
            "movies\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\nfalse\nfalse\nfalse\ncpu\nfalse\nnormal\noff\nadv.sequential=true\n",
        )
        .unwrap();
        save_capture_rows(&rows).unwrap();
        let text = fs::read_to_string(data.path.join("settings")).unwrap();
        assert!(text.contains("movies\n"));
        assert!(text.contains("adv.sequential=true\n"));
        assert!(text.contains("cap.basic.fps=24\n"));
        assert_eq!(load_capture_rows(), rows);

        // The legacy file was never written: it still holds only its original rows.
        assert_eq!(
            fs::read_to_string(data.path.join("capture-settings")).unwrap(),
            legacy
        );
    }

    #[test]
    fn a_fresh_install_keeps_the_base_layout_when_the_cap_rows_fold() {
        let _lock = super::test_env_lock();
        let data = super::TestDataDir::new("capture-fresh");

        // A pre-fold install whose capture choices exist only in the legacy file,
        // and which never saved a unified settings file.
        let legacy = "cap.basic.fps=24\n";
        fs::write(data.path.join("capture-settings"), legacy).unwrap();
        let rows = load_capture_rows();
        assert_eq!(rows, vec![("cap.basic.fps".to_owned(), "24".to_owned())]);

        // Folding materialises the base layout's default rows first, so the
        // cap.* row lands after the 16 positional base rows instead of in
        // their place: a positional load still sees the base defaults.
        save_capture_rows(&rows).unwrap();
        let text = fs::read_to_string(data.path.join("settings")).unwrap();
        assert_eq!(
            text,
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\nfalse\nfalse\nfalse\ncpu\nfalse\nnormal\noff\ncap.basic.fps=24\n"
        );

        // The migrated choice survives, and the legacy file was never written.
        assert_eq!(load_capture_rows(), rows);
        assert_eq!(
            fs::read_to_string(data.path.join("capture-settings")).unwrap(),
            legacy
        );
    }

    #[test]
    fn unified_capture_rows_win_over_the_legacy_file() {
        let _lock = super::test_env_lock();
        let data = super::TestDataDir::new("capture-unified");
        fs::write(data.path.join("capture-settings"), "cap.basic.fps=24\n").unwrap();
        fs::write(
            data.path.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\nfalse\nfalse\nfalse\ncpu\nfalse\nnormal\noff\ncap.basic.fps=60\n",
        )
        .unwrap();
        let rows = load_capture_rows();
        assert_eq!(rows, vec![("cap.basic.fps".to_owned(), "60".to_owned())]);
    }

    #[test]
    fn studio_json_tbc_overrides_resolve_and_fail_on_corrupt_file() {
        let _lock = super::test_env_lock();
        let data = super::TestDataDir::new("studio-tbc");
        clear_cli_overrides();
        let _env = EnvGuard::clear(&[
            "DISC_TBC_JITTER_STRENGTH",
            "DISC_LIBRARY_TBC_JITTER_STRENGTH",
            "DISC_TBC_CROSSTALK",
            "DISC_LIBRARY_TBC_CROSSTALK",
        ]);
        let extra = ExtraSettings::default();
        assert_eq!(resolve_tbc_jitter_strength(&extra).value, "1");
        assert!(resolve_tbc_crosstalk(&extra).value);

        save_studio_tbc_overrides(&[
            ("tbc.jitter_strength", serde_json::json!(0.5)),
            ("tbc.crosstalk", serde_json::json!(false)),
            ("tbc.workers", serde_json::json!(4)),
        ])
        .unwrap();

        let strength = resolve_tbc_jitter_strength(&extra);
        assert_eq!(strength.value, "0.5");
        assert_eq!(
            strength.source,
            OverrideSource::ConfigFile("studio.json".into())
        );
        let crosstalk = resolve_tbc_crosstalk(&extra);
        assert!(!crosstalk.value);
        assert_eq!(
            crosstalk.source,
            OverrideSource::ConfigFile("studio.json".into())
        );
        assert_eq!(resolve_tbc_workers(&extra).value, "4");

        // CLI still beats studio.json.
        set_cli_override("tbc_jitter_strength", "--tbc-jitter-strength", "0.25");
        assert_eq!(resolve_tbc_jitter_strength(&extra).value, "0.25");
        clear_cli_overrides();

        // Corrupt JSON fails explicitly with a studio.json diagnostic.
        fs::write(data.path.join("studio.json"), "{broken").unwrap();
        let err = load_studio_overrides().unwrap_err();
        assert!(err.contains("studio.json"), "{err}");

        // Invalid TBC value type or range fails explicitly.
        fs::write(
            data.path.join("studio.json"),
            r#"{"overrides":{"tbc.jitter_limit":-3}}"#,
        )
        .unwrap();
        let err = load_studio_overrides().unwrap_err();
        assert!(err.contains("tbc.jitter_limit"), "{err}");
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
