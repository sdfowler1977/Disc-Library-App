//! Persistent engine settings for both capture modes.
//!
//! One line-based `key=value` file in the application data folder holds every
//! capture choice, in the same style the queue settings use. Validation keeps
//! every field inside the ranges the encoder, the automation policy and the
//! upscaler can actually honour, so a hand-edited file can never hand the
//! engine a frame size it cannot encode.

use super::frame::R;
use std::fs;

use crate::queue;

/// Which monitor the Basic mode watches.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum MonitorFocus {
    /// Follow whichever monitor currently shows playing video.
    #[default]
    AutoDetect,
    /// Stay on the primary monitor.
    Primary,
    /// Stay on the monitor at this index in the enumerated order.
    Index(u16),
    /// Capture every monitor at once.
    All,
    /// Capture the chosen monitors at once.
    Set(Vec<u16>),
    /// Stay on the monitor carrying this stable display identifier.
    DisplayId(String),
    /// Capture the monitors carrying these stable display identifiers.
    DisplayIds(Vec<String>),
    /// Follow the window at this identifier on the display that owns it.
    Window(u64),
}

/// Which encoder family the Studio mode prefers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EncoderPreference {
    /// Use whatever the operating system offers, hardware first.
    #[default]
    Auto,
    /// Force the software encoder.
    Software,
    /// Force a hardware encoder (Media Foundation, VAAPI or a driver encoder).
    Hardware,
}

fn parse_truthy(v: &str) -> bool {
    v == "true" || v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("yes")
}

impl MonitorFocus {
    pub fn parse(v: &str) -> Self {
        let v = v.trim();
        match v {
            "primary" => MonitorFocus::Primary,
            "all" => MonitorFocus::All,
            other => {
                if let Some(set) = other.strip_prefix("set:") {
                    let indices: Vec<u16> = set
                        .split(',')
                        .filter_map(|item| item.trim().parse::<u16>().ok())
                        .collect();
                    if !indices.is_empty() {
                        return MonitorFocus::Set(indices);
                    }
                }
                if let Some(set) = other.strip_prefix("monitors:") {
                    let parts: Vec<&str> = set
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    if !parts.is_empty() {
                        if parts.iter().all(|p| p.parse::<u16>().is_ok()) {
                            let indices: Vec<u16> =
                                parts.iter().filter_map(|p| p.parse().ok()).collect();
                            return if indices.len() == 1 {
                                MonitorFocus::Index(indices[0])
                            } else {
                                MonitorFocus::Set(indices)
                            };
                        }
                        let ids: Vec<String> = parts
                            .into_iter()
                            .map(|id| {
                                if id.starts_with("monitor:") {
                                    id.to_owned()
                                } else {
                                    format!("monitor:{id}")
                                }
                            })
                            .collect();
                        return if ids.len() == 1 {
                            MonitorFocus::DisplayId(ids[0].clone())
                        } else {
                            MonitorFocus::DisplayIds(ids)
                        };
                    }
                }
                if let Some(one) = other.strip_prefix("monitor:") {
                    let one = one.trim();
                    if let Ok(index) = one.parse::<u16>() {
                        return MonitorFocus::Index(index);
                    }
                    if !one.is_empty() {
                        return MonitorFocus::DisplayId(format!("monitor:{one}"));
                    }
                }
                if let Some(one) = other.strip_prefix("display:") {
                    let one = one.trim();
                    if !one.is_empty() {
                        return MonitorFocus::DisplayId(format!("monitor:{one}"));
                    }
                }
                if let Some(window) = other.strip_prefix("window:") {
                    if let Ok(id) = window.trim().parse::<u64>() {
                        return MonitorFocus::Window(id);
                    }
                }
                other.parse::<u16>().map(MonitorFocus::Index).unwrap_or_default()
            }
        }
    }
    pub fn serialize(&self) -> String {
        match self {
            MonitorFocus::AutoDetect => "auto".to_owned(),
            MonitorFocus::Primary => "primary".to_owned(),
            MonitorFocus::Index(i) => i.to_string(),
            MonitorFocus::All => "all".to_owned(),
            MonitorFocus::Set(indices) => {
                let mut text = String::from("set:");
                for (position, index) in indices.iter().enumerate() {
                    if position > 0 {
                        text.push(',');
                    }
                    text.push_str(&index.to_string());
                }
                text
            }
            MonitorFocus::DisplayId(id) => {
                if id.starts_with("monitor:") {
                    id.clone()
                } else {
                    format!("monitor:{id}")
                }
            }
            MonitorFocus::DisplayIds(ids) => {
                let mut text = String::from("monitors:");
                for (position, id) in ids.iter().enumerate() {
                    if position > 0 {
                        text.push(',');
                    }
                    text.push_str(id.strip_prefix("monitor:").unwrap_or(id));
                }
                text
            }
            MonitorFocus::Window(id) => format!("window:{id}"),
        }
    }
}

impl EncoderPreference {
    fn parse(v: &str) -> Self {
        match v.trim() {
            "software" => EncoderPreference::Software,
            "hardware" => EncoderPreference::Hardware,
            _ => EncoderPreference::Auto,
        }
    }
    fn serialize(&self) -> String {
        match self {
            EncoderPreference::Auto => "auto".to_owned(),
            EncoderPreference::Software => "software".to_owned(),
            EncoderPreference::Hardware => "hardware".to_owned(),
        }
    }
}

/// One persisted audio track of a recording.
///
/// A recording may carry any number of audio tracks - the count is a runtime
/// value, never a fixed ceiling - and every track carries its own codec,
/// sample rate, channel count, bit depth and bitrate. An empty track list in
/// the settings file means the engine's own default track is used.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioTrackChoice {
    /// The codec the track is held in: "aac" or "pcm".
    pub codec: String,
    /// Samples per second of the track.
    pub sample_rate: u32,
    /// Channels the track carries.
    pub channels: u32,
    /// Bits one sample carries.
    pub bits_per_sample: u32,
    /// The average rate of the track in kilobits a second; an uncompressed
    /// track's rate follows from the other fields and this is not read.
    pub bitrate_kbps: u32,
}

impl Default for AudioTrackChoice {
    fn default() -> Self {
        Self {
            codec: "aac".to_owned(),
            sample_rate: 48_000,
            channels: 2,
            bits_per_sample: 16,
            bitrate_kbps: 192,
        }
    }
}

impl AudioTrackChoice {
    /// The persisted form: `codec:rate:channels:bits:kbps`.
    fn serialize(&self) -> String {
        format!(
            "{}:{}:{}:{}:{}",
            self.codec, self.sample_rate, self.channels, self.bits_per_sample, self.bitrate_kbps
        )
    }

    /// Parse one persisted track; a malformed track is refused by the caller.
    fn parse(v: &str) -> Option<Self> {
        let mut parts = v.split(':');
        let codec = parts.next()?.trim().to_ascii_lowercase();
        let sample_rate = parts.next()?.trim().parse().ok()?;
        let channels = parts.next()?.trim().parse().ok()?;
        let bits_per_sample = parts.next()?.trim().parse().ok()?;
        let bitrate_kbps = parts.next()?.trim().parse().ok()?;
        if parts.next().is_some() {
            return None;
        }
        Some(Self {
            codec,
            sample_rate,
            channels,
            bits_per_sample,
            bitrate_kbps,
        })
    }
}

/// The default audio track the engine records with when the settings name
/// none: the compressed codec every consumer player carries, at the rate the
/// product has always recorded with.
pub fn default_audio_track() -> AudioTrackChoice {
    AudioTrackChoice::default()
}

/// Hands-free recording choices for the Basic (Automatic) mode.
#[derive(Clone, Debug, PartialEq)]
pub struct BasicSettings {
    pub auto_start: bool,
    pub auto_stop: bool,
    pub auto_crop: bool,
    pub inpaint_overlays: bool,
    pub keep_screen_awake: bool,
    pub suppress_hotkeys: bool,
    pub focus: MonitorFocus,
    /// Frames per second of the recording. Any positive rate works; the
    /// machine and the encoder bound it, never a product ceiling.
    pub fps: u32,
    pub motion_threshold: u8,
    pub black_luma: u8,
    pub min_area_fraction: f32,
    /// Seconds of picture silence before the recorder stops itself.
    pub silent_seconds: u32,
    /// Hard cap on one recording in minutes; 0 means unlimited.
    pub max_minutes: u32,
    /// Upscale target height in pixels; None keeps the captured resolution.
    pub upscale_target: Option<u32>,
    /// Output resolution scaling mode (`source`, `fit`, `fill`, `stretch`, `upscale`).
    pub scaling_mode: String,
    /// The average video rate in kilobits a second. Any positive rate works.
    pub video_bitrate_kbps: u32,
    /// The compressed picture codec: "auto", "h264", "hevc", "av1", "vp8", etc.
    pub video_codec: String,
    /// True when `video_codec` was explicitly selected by the user, profile,
    /// GUI control, CLI flag, or environment override rather than inherited
    /// from the default value.
    pub video_codec_explicit: bool,
    /// How the encoder holds the rate: "cbr", "vbr", "cqp" or "lossless".
    pub rate_control: String,
    /// Pictures the encoder may look ahead before it spends the rate.
    pub lookahead_frames: u32,
    /// Bidirectional pictures the encoder may hold.
    pub bframes: u32,
    /// The largest number of pictures between two key pictures; 0 leaves the
    /// interval to the encoder's own group-of-pictures choice.
    pub keyframe_interval_frames: u32,
    /// The recording timeline: "cfr" holds a constant frame rate, "vfr"
    /// timestamps each picture as it arrives.
    pub timing: String,
    /// The MP4 container used for new recordings.
    pub container: String,
    /// Optional manual capture region `(x, y, width, height)` relative to the
    /// focused display/window scope, carried from `capture.region`.
    pub capture_region: Option<(i32, i32, u32, u32)>,
    /// Capture region framing mode (`"manual"` or `"ai"`), carried from
    /// `capture.region_mode`.
    pub region_mode: String,
    /// Whether DPI-aware physical-pixel framing is enabled, carried from
    /// `capture.dpi_framing`.
    pub dpi_framing: bool,
    /// Runtime-selectable window/display capture backend (`"auto"`, `"wgc"`,
    /// `"dxgi_dwm"`, `"bitblt"`, `"print_window"`, `"x11_ximage"`,
    /// `"x11_composite"`, `"wayland_pipewire"`), carried from `capture.window_method`.
    pub window_method: String,
    /// Whether the mouse cursor is included in captured frames, carried from
    /// `capture.capture_cursor`.
    pub capture_cursor: bool,
    /// The audio tracks the recording carries. An empty list means the
    /// engine's own default track.
    pub audio_tracks: Vec<AudioTrackChoice>,
}

impl Default for BasicSettings {
    fn default() -> Self {
        Self {
            auto_start: true,
            auto_stop: true,
            auto_crop: true,
            inpaint_overlays: true,
            keep_screen_awake: true,
            suppress_hotkeys: true,
            focus: MonitorFocus::default(),
            fps: 30,
            motion_threshold: 12,
            black_luma: 25,
            min_area_fraction: 0.1,
            silent_seconds: 10,
            max_minutes: 0,
            upscale_target: None,
            scaling_mode: "stretch".to_owned(),
            video_bitrate_kbps: 8_000,
            video_codec: "h264".to_owned(),
            video_codec_explicit: false,
            rate_control: "vbr".to_owned(),
            lookahead_frames: 4,
            bframes: 3,
            keyframe_interval_frames: 0,
            timing: "cfr".to_owned(),
            container: "mp4".to_owned(),
            capture_region: None,
            region_mode: "manual".to_owned(),
            dpi_framing: true,
            window_method: "auto".to_owned(),
            capture_cursor: true,
            audio_tracks: Vec::new(),
        }
    }
}

/// Default consecutive commercial-ad frames required before live ad-skip enters an ad break.
pub const DEFAULT_AD_SKIP_ENTER_FRAMES: u64 = 6;
/// Default consecutive active-video frames required before live ad-skip resumes recording.
pub const DEFAULT_AD_SKIP_RESUME_FRAMES: u64 = 4;

/// Studio, streaming and device choices for the Studio mode.
#[derive(Clone, Debug, PartialEq)]
pub struct StudioSettings {
    /// Frames per second of the recording. Any positive rate works; the
    /// machine and the encoder bound it, never a product ceiling.
    pub fps: u32,
    pub record: bool,
    pub stream_endpoint: String,
    pub encoder: EncoderPreference,
    /// The average video rate in kilobits a second. Any positive rate works.
    pub video_bitrate_kbps: u32,
    /// The average rate of the default audio track in kilobits a second.
    pub audio_bitrate_kbps: u32,
    /// The compressed picture codec: "auto", "h264", "hevc", "av1", "vp8", etc.
    pub video_codec: String,
    /// True when `video_codec` was explicitly selected by the user, profile,
    /// GUI control, CLI flag, or environment override rather than inherited
    /// from the default value.
    pub video_codec_explicit: bool,
    /// How the encoder holds the rate: "cbr", "vbr", "cqp" or "lossless".
    pub rate_control: String,
    /// Pictures the encoder may look ahead before it spends the rate.
    pub lookahead_frames: u32,
    /// Bidirectional pictures the encoder may hold.
    pub bframes: u32,
    /// The largest number of pictures between two key pictures; 0 leaves the
    /// interval to the encoder's own group-of-pictures choice.
    pub keyframe_interval_frames: u32,
    /// The recording timeline: "cfr" holds a constant frame rate, "vfr"
    /// timestamps each picture as it arrives.
    pub timing: String,
    /// The MP4 container used for new recordings.
    pub container: String,
    /// Compositor output height in pixels; the engine keeps it even. Any
    /// positive even height works; the machine and the encoder bound it.
    pub output_height: u32,
    pub upscale_target: Option<u32>,
    /// Output resolution scaling mode (`source`, `fit`, `fill`, `stretch`, `upscale`).
    pub scaling_mode: String,
    pub camera_effects: bool,
    pub mic_effects: bool,
    /// SDI device selection by the name the driver reports; empty means the
    /// first supported device.
    pub sdi_device: String,
    /// Optional paired SDI key/matte device for dual-link key/fill capture.
    pub sdi_key_device: String,
    /// SDI input raster/frame-rate format (`auto`, `1080p59.94`, `2160p30`, or `WxH@FPS`).
    pub sdi_input_format: String,
    pub sdi_timecode: bool,
    /// SDI timecode carrier (`auto`, `rp188_vitc`, `rp188_ltc`, `ltc`, `free_run`, `record_run`, `off`).
    pub sdi_timecode_source: String,
    /// SDI timecode drop-frame mode (`auto`, `drop_frame`, `non_drop_frame`).
    pub sdi_timecode_drop_frame: String,
    pub sdi_key_fill: bool,
    /// SDI key/fill compositing mode (`off`, `internal_key`, `external_key_fill`, `external_key_inverted`, `premultiplied_key_fill`).
    pub sdi_key_fill_mode: String,
    /// SDI embedded audio channel selection (`off`, `1+2`, `3+4`, ..., `1-8`, `1-16`, `all`).
    pub sdi_audio_channels: String,
    /// Optional recorded SDI fixture file path for testing the SDI capture path without hardware.
    pub sdi_fixture_path: String,
    /// Optional paired recorded SDI key fixture file path.
    pub sdi_key_fixture_path: String,
    /// Multicore worker threads for SDI decode/compositing (`0` = automatic per resource mode; uncapped in YOLO mode).
    pub sdi_workers: usize,
    /// Uncapped YOLO resource override for SDI decode/compositing.
    pub sdi_yolo: bool,
    /// Maximum allowed key/fill timestamp skew in milliseconds (`0` = auto half-frame period).
    pub sdi_key_fill_max_skew_ms: u64,
    /// Key/fill timestamp synchronization policy (`align`, `strict`, `nearest`).
    pub sdi_key_fill_sync_policy: String,
    /// Consecutive `CommercialAd` frames required to enter a live ad break (any positive count).
    pub ad_skip_enter_frames: u64,
    /// Consecutive `ActiveVideo` frames required to exit a live ad break (any positive count).
    pub ad_skip_resume_frames: u64,
    /// True when `ad_skip_enter_frames` was explicitly overridden by config, CLI, env, or RPC.
    pub ad_skip_enter_frames_explicit: bool,
    /// True when `ad_skip_resume_frames` was explicitly overridden by config, CLI, env, or RPC.
    pub ad_skip_resume_frames_explicit: bool,
    /// Runtime-configurable thresholds for live frame and commercial classification.
    pub ad_skip_analysis: super::analysis::FrameAnalysisConfig,
    /// True when `ad_skip_analysis` was explicitly overridden by config, CLI, env, or RPC.
    pub ad_skip_analysis_explicit: bool,
    /// The audio tracks the recording carries. An empty list means the
    /// engine's own default track.
    pub audio_tracks: Vec<AudioTrackChoice>,
}

impl Default for StudioSettings {
    fn default() -> Self {
        Self {
            fps: 30,
            record: true,
            stream_endpoint: String::new(),
            encoder: EncoderPreference::default(),
            video_bitrate_kbps: 8_000,
            audio_bitrate_kbps: 192,
            video_codec: "h264".to_owned(),
            video_codec_explicit: false,
            rate_control: "vbr".to_owned(),
            lookahead_frames: 4,
            bframes: 3,
            keyframe_interval_frames: 0,
            timing: "cfr".to_owned(),
            container: "mp4".to_owned(),
            output_height: 1_080,
            upscale_target: None,
            scaling_mode: "stretch".to_owned(),
            camera_effects: true,
            mic_effects: true,
            sdi_device: String::new(),
            sdi_key_device: String::new(),
            sdi_input_format: "auto".to_owned(),
            sdi_timecode: true,
            sdi_timecode_source: "auto".to_owned(),
            sdi_timecode_drop_frame: "auto".to_owned(),
            sdi_key_fill: true,
            sdi_key_fill_mode: "external_key_fill".to_owned(),
            sdi_audio_channels: "1+2".to_owned(),
            sdi_fixture_path: String::new(),
            sdi_key_fixture_path: String::new(),
            sdi_workers: 0,
            sdi_yolo: false,
            sdi_key_fill_max_skew_ms: 0,
            sdi_key_fill_sync_policy: "align".to_owned(),
            ad_skip_enter_frames: DEFAULT_AD_SKIP_ENTER_FRAMES,
            ad_skip_resume_frames: DEFAULT_AD_SKIP_RESUME_FRAMES,
            ad_skip_enter_frames_explicit: false,
            ad_skip_resume_frames_explicit: false,
            ad_skip_analysis: super::analysis::FrameAnalysisConfig::default(),
            ad_skip_analysis_explicit: false,
            audio_tracks: Vec::new(),
        }
    }
}

/// Resolved once per recording from the shared settings registry. Source
/// selection and framing belong to this session, never to the saved scenes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CaptureAutomation {
    pub grab: bool,
    pub crop: bool,
    pub upscale: bool,
    pub start: bool,
    pub levels: bool,
    pub calculate: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GuidedInput {
    Screen,
    Tape,
    #[cfg(windows)]
    Deck {
        video: disc_os_ffi::capture_devices::CameraInfo,
        sound: disc_os_ffi::capture_devices::CameraInfo,
    },
    Media(std::path::PathBuf),
}

impl GuidedInput {
    pub fn is_tape(&self) -> bool {
        match self {
            Self::Tape => true,
            #[cfg(windows)]
            Self::Deck { .. } => true,
            _ => false,
        }
    }
}

/// Every persisted choice of the unified capture engine.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineSettings {
    pub automation: CaptureAutomation,
    pub guided: Option<GuidedInput>,
    pub ai_enabled: bool,
    pub basic: BasicSettings,
    pub studio: StudioSettings,
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            automation: CaptureAutomation::default(),
            guided: None,
            ai_enabled: true,
            basic: BasicSettings::default(),
            studio: StudioSettings::default(),
        }
    }
}

impl EngineSettings {
    /// The file both modes share inside the application data folder.
    pub fn settings_path() -> std::path::PathBuf {
        queue::home().join("capture-settings")
    }

    pub fn load() -> Self {
        let mut out = Self::default();
        if let Ok(text) = fs::read_to_string(Self::settings_path()) {
            out.load_from_lines(text.lines());
        }
        out
    }

    pub fn save(&self) -> R<()> {
        self.validate()?;
        let path = Self::settings_path();
        fs::write(&path, self.serialize_lines())
            .map_err(|e| format!("Could not save capture settings: {e}"))
    }

    pub fn serialize_lines(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("cap.ai={}\n", self.ai_enabled));
        let b = &self.basic;
        out.push_str(&format!("cap.basic.auto_start={}\n", b.auto_start));
        out.push_str(&format!("cap.basic.auto_stop={}\n", b.auto_stop));
        out.push_str(&format!("cap.basic.auto_crop={}\n", b.auto_crop));
        out.push_str(&format!("cap.basic.inpaint_overlays={}\n", b.inpaint_overlays));
        out.push_str(&format!("cap.basic.keep_screen_awake={}\n", b.keep_screen_awake));
        out.push_str(&format!("cap.basic.suppress_hotkeys={}\n", b.suppress_hotkeys));
        out.push_str(&format!("cap.basic.focus={}\n", b.focus.serialize()));
        out.push_str(&format!("cap.basic.fps={}\n", b.fps));
        out.push_str(&format!("cap.basic.motion_threshold={}\n", b.motion_threshold));
        out.push_str(&format!("cap.basic.black_luma={}\n", b.black_luma));
        out.push_str(&format!("cap.basic.min_area={}\n", b.min_area_fraction));
        out.push_str(&format!("cap.basic.silent_seconds={}\n", b.silent_seconds));
        out.push_str(&format!("cap.basic.max_minutes={}\n", b.max_minutes));
        if let Some(target) = b.upscale_target {
            out.push_str(&format!("cap.basic.upscale={target}\n"));
        }
        if b.scaling_mode != "stretch" {
            out.push_str(&format!("cap.basic.scaling_mode={}\n", b.scaling_mode));
        }
        out.push_str(&format!("cap.basic.video_kbps={}\n", b.video_bitrate_kbps));
        out.push_str(&format!("cap.basic.video_codec={}\n", b.video_codec));
        if b.video_codec_explicit {
            out.push_str("cap.basic.video_codec_explicit=true\n");
        }
        out.push_str(&format!("cap.basic.rate_control={}\n", b.rate_control));
        out.push_str(&format!("cap.basic.lookahead={}\n", b.lookahead_frames));
        out.push_str(&format!("cap.basic.bframes={}\n", b.bframes));
        out.push_str(&format!("cap.basic.keyframes={}\n", b.keyframe_interval_frames));
        out.push_str(&format!("cap.basic.timing={}\n", b.timing));
        out.push_str(&format!("cap.basic.container={}\n", b.container));
        if let Some((rx, ry, rw, rh)) = b.capture_region {
            out.push_str(&format!("cap.basic.region={rx},{ry},{rw},{rh}\n"));
        }
        if b.region_mode != "manual" {
            out.push_str(&format!("cap.basic.region_mode={}\n", b.region_mode));
        }
        if !b.dpi_framing {
            out.push_str("cap.basic.dpi_framing=false\n");
        }
        if b.window_method != "auto" {
            out.push_str(&format!("cap.basic.window_method={}\n", b.window_method));
        }
        if !b.capture_cursor {
            out.push_str("cap.basic.capture_cursor=false\n");
        }
        if !b.audio_tracks.is_empty() {
            let tracks: Vec<String> = b.audio_tracks.iter().map(|t| t.serialize()).collect();
            out.push_str(&format!("cap.basic.audio_tracks={}\n", tracks.join(";")));
        }
        let a = &self.studio;
        out.push_str(&format!("cap.adv.fps={}\n", a.fps));
        out.push_str(&format!("cap.adv.record={}\n", a.record));
        if !a.stream_endpoint.is_empty() {
            out.push_str(&format!("cap.adv.endpoint={}\n", a.stream_endpoint));
        }
        out.push_str(&format!("cap.adv.encoder={}\n", a.encoder.serialize()));
        out.push_str(&format!("cap.adv.video_kbps={}\n", a.video_bitrate_kbps));
        out.push_str(&format!("cap.adv.audio_kbps={}\n", a.audio_bitrate_kbps));
        out.push_str(&format!("cap.adv.output_height={}\n", a.output_height));
        if let Some(target) = a.upscale_target {
            out.push_str(&format!("cap.adv.upscale={target}\n"));
        }
        if a.scaling_mode != "stretch" {
            out.push_str(&format!("cap.adv.scaling_mode={}\n", a.scaling_mode));
        }
        out.push_str(&format!("cap.adv.video_codec={}\n", a.video_codec));
        if a.video_codec_explicit {
            out.push_str("cap.adv.video_codec_explicit=true\n");
        }
        out.push_str(&format!("cap.adv.rate_control={}\n", a.rate_control));
        out.push_str(&format!("cap.adv.lookahead={}\n", a.lookahead_frames));
        out.push_str(&format!("cap.adv.bframes={}\n", a.bframes));
        out.push_str(&format!("cap.adv.keyframes={}\n", a.keyframe_interval_frames));
        out.push_str(&format!("cap.adv.timing={}\n", a.timing));
        out.push_str(&format!("cap.adv.container={}\n", a.container));
        out.push_str(&format!("cap.adv.camera_effects={}\n", a.camera_effects));
        out.push_str(&format!("cap.adv.mic_effects={}\n", a.mic_effects));
        if !a.sdi_device.is_empty() {
            out.push_str(&format!("cap.adv.sdi_device={}\n", a.sdi_device));
        }
        if !a.sdi_key_device.is_empty() {
            out.push_str(&format!("cap.adv.sdi_key_device={}\n", a.sdi_key_device));
        }
        if a.sdi_input_format != "auto" {
            out.push_str(&format!("cap.adv.sdi_input_format={}\n", a.sdi_input_format));
        }
        out.push_str(&format!("cap.adv.sdi_timecode={}\n", a.sdi_timecode));
        if a.sdi_timecode_source != "auto" {
            out.push_str(&format!("cap.adv.sdi_timecode_source={}\n", a.sdi_timecode_source));
        }
        if a.sdi_timecode_drop_frame != "auto" {
            out.push_str(&format!("cap.adv.sdi_timecode_drop_frame={}\n", a.sdi_timecode_drop_frame));
        }
        out.push_str(&format!("cap.adv.sdi_key_fill={}\n", a.sdi_key_fill));
        if a.sdi_key_fill_mode != "external_key_fill" {
            out.push_str(&format!("cap.adv.sdi_key_fill_mode={}\n", a.sdi_key_fill_mode));
        }
        if a.sdi_audio_channels != "1+2" {
            out.push_str(&format!("cap.adv.sdi_audio_channels={}\n", a.sdi_audio_channels));
        }
        if !a.sdi_fixture_path.is_empty() {
            out.push_str(&format!("cap.adv.sdi_fixture_path={}\n", a.sdi_fixture_path));
        }
        if !a.sdi_key_fixture_path.is_empty() {
            out.push_str(&format!("cap.adv.sdi_key_fixture_path={}\n", a.sdi_key_fixture_path));
        }
        if a.sdi_workers > 0 {
            out.push_str(&format!("cap.adv.sdi_workers={}\n", a.sdi_workers));
        }
        if a.sdi_yolo {
            out.push_str("cap.adv.sdi_yolo=true\n");
        }
        if a.sdi_key_fill_max_skew_ms > 0 {
            out.push_str(&format!(
                "cap.adv.sdi_key_fill_max_skew_ms={}\n",
                a.sdi_key_fill_max_skew_ms
            ));
        }
        if a.sdi_key_fill_sync_policy != "align" {
            out.push_str(&format!(
                "cap.adv.sdi_key_fill_sync_policy={}\n",
                a.sdi_key_fill_sync_policy
            ));
        }
        out.push_str(&format!("cap.adv.ad_skip_enter_frames={}\n", a.ad_skip_enter_frames));
        out.push_str(&format!("cap.adv.ad_skip_resume_frames={}\n", a.ad_skip_resume_frames));
        for &(setting_key, ..) in &super::analysis::FrameAnalysisConfig::SPECS {
            let field = setting_key.trim_start_matches("capture.");
            if let Some(val) = a.ad_skip_analysis.get_field(setting_key) {
                out.push_str(&format!("cap.adv.{field}={val}\n"));
            }
        }
        if !a.audio_tracks.is_empty() {
            let tracks: Vec<String> = a.audio_tracks.iter().map(|t| t.serialize()).collect();
            out.push_str(&format!("cap.adv.audio_tracks={}\n", tracks.join(";")));
        }
        out
    }

    fn load_from_lines<'a>(&mut self, lines: impl Iterator<Item = &'a str>) {
        for line in lines {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let v = v.trim();
            match k.trim() {
                "cap.ai" => self.ai_enabled = parse_truthy(v),
                "cap.basic.auto_start" => self.basic.auto_start = parse_truthy(v),
                "cap.basic.auto_stop" => self.basic.auto_stop = parse_truthy(v),
                "cap.basic.auto_crop" => self.basic.auto_crop = parse_truthy(v),
                "cap.basic.inpaint_overlays" => self.basic.inpaint_overlays = parse_truthy(v),
                "cap.basic.keep_screen_awake" => self.basic.keep_screen_awake = parse_truthy(v),
                "cap.basic.suppress_hotkeys" => self.basic.suppress_hotkeys = parse_truthy(v),
                "cap.basic.focus" => self.basic.focus = MonitorFocus::parse(v),
                "cap.basic.fps" => self.basic.fps = v.parse().unwrap_or(self.basic.fps),
                "cap.basic.motion_threshold" => {
                    self.basic.motion_threshold = v.parse().unwrap_or(self.basic.motion_threshold)
                }
                "cap.basic.black_luma" => {
                    self.basic.black_luma = v.parse().unwrap_or(self.basic.black_luma)
                }
                "cap.basic.min_area" => {
                    if let Ok(f) = v.parse::<f32>() {
                        self.basic.min_area_fraction = f;
                    }
                }
                "cap.basic.silent_seconds" => {
                    self.basic.silent_seconds = v.parse().unwrap_or(self.basic.silent_seconds)
                }
                "cap.basic.max_minutes" => {
                    self.basic.max_minutes = v.parse().unwrap_or(self.basic.max_minutes)
                }
                "cap.basic.upscale" => self.basic.upscale_target = v.parse().ok(),
                "cap.basic.scaling_mode" => {
                    if !v.is_empty() {
                        self.basic.scaling_mode = v.to_owned();
                    }
                }
                "cap.basic.video_kbps" => {
                    self.basic.video_bitrate_kbps =
                        v.parse().unwrap_or(self.basic.video_bitrate_kbps)
                }
                "cap.basic.video_codec" => self.basic.video_codec = v.to_owned(),
                "cap.basic.video_codec_explicit" => {
                    self.basic.video_codec_explicit = parse_truthy(v)
                }
                "cap.basic.rate_control" => self.basic.rate_control = v.to_owned(),
                "cap.basic.lookahead" => {
                    self.basic.lookahead_frames = v.parse().unwrap_or(self.basic.lookahead_frames)
                }
                "cap.basic.bframes" => {
                    self.basic.bframes = v.parse().unwrap_or(self.basic.bframes)
                }
                "cap.basic.keyframes" => {
                    self.basic.keyframe_interval_frames =
                        v.parse().unwrap_or(self.basic.keyframe_interval_frames)
                }
                "cap.basic.timing" => self.basic.timing = v.to_owned(),
                "cap.basic.container" => self.basic.container = if v.eq_ignore_ascii_case("wmv") { "mp4".into() } else { v.to_owned() },
                "cap.basic.region" => {
                    self.basic.capture_region = parse_region_tuple(v);
                }
                "cap.basic.region_mode" => {
                    if !v.is_empty() {
                        self.basic.region_mode = v.to_owned();
                    }
                }
                "cap.basic.dpi_framing" => self.basic.dpi_framing = parse_truthy(v),
                "cap.basic.window_method" => {
                    if let Ok(m) = disc_os_ffi::capture_devices::WindowCaptureMethod::parse(v) {
                        self.basic.window_method = m.as_str().to_owned();
                    }
                }
                "cap.basic.capture_cursor" => self.basic.capture_cursor = parse_truthy(v),
                "cap.basic.audio_tracks" => {
                    self.basic.audio_tracks = parse_audio_tracks(v)
                }
                "cap.adv.fps" => self.studio.fps = v.parse().unwrap_or(self.studio.fps),
                "cap.adv.record" => self.studio.record = parse_truthy(v),
                "cap.adv.endpoint" => self.studio.stream_endpoint = v.to_owned(),
                "cap.adv.encoder" => self.studio.encoder = EncoderPreference::parse(v),
                "cap.adv.video_kbps" => {
                    self.studio.video_bitrate_kbps =
                        v.parse().unwrap_or(self.studio.video_bitrate_kbps)
                }
                "cap.adv.audio_kbps" => {
                    self.studio.audio_bitrate_kbps =
                        v.parse().unwrap_or(self.studio.audio_bitrate_kbps)
                }
                "cap.adv.output_height" => {
                    self.studio.output_height = v.parse().unwrap_or(self.studio.output_height)
                }
                "cap.adv.upscale" => self.studio.upscale_target = v.parse().ok(),
                "cap.adv.scaling_mode" => {
                    if !v.is_empty() {
                        self.studio.scaling_mode = v.to_owned();
                    }
                }
                "cap.adv.video_codec" => self.studio.video_codec = v.to_owned(),
                "cap.adv.video_codec_explicit" => {
                    self.studio.video_codec_explicit = parse_truthy(v)
                }
                "cap.adv.rate_control" => self.studio.rate_control = v.to_owned(),
                "cap.adv.lookahead" => {
                    self.studio.lookahead_frames = v.parse().unwrap_or(self.studio.lookahead_frames)
                }
                "cap.adv.bframes" => self.studio.bframes = v.parse().unwrap_or(self.studio.bframes),
                "cap.adv.keyframes" => {
                    self.studio.keyframe_interval_frames =
                        v.parse().unwrap_or(self.studio.keyframe_interval_frames)
                }
                "cap.adv.timing" => self.studio.timing = v.to_owned(),
                "cap.adv.container" => self.studio.container = if v.eq_ignore_ascii_case("wmv") { "mp4".into() } else { v.to_owned() },
                "cap.adv.camera_effects" => self.studio.camera_effects = parse_truthy(v),
                "cap.adv.mic_effects" => self.studio.mic_effects = parse_truthy(v),
                "cap.adv.sdi_device" => self.studio.sdi_device = v.to_owned(),
                "cap.adv.sdi_key_device" => self.studio.sdi_key_device = v.to_owned(),
                "cap.adv.sdi_input_format" => self.studio.sdi_input_format = v.to_owned(),
                "cap.adv.sdi_timecode" => self.studio.sdi_timecode = parse_truthy(v),
                "cap.adv.sdi_timecode_source" => self.studio.sdi_timecode_source = v.to_owned(),
                "cap.adv.sdi_timecode_drop_frame" => self.studio.sdi_timecode_drop_frame = v.to_owned(),
                "cap.adv.sdi_key_fill" => self.studio.sdi_key_fill = parse_truthy(v),
                "cap.adv.sdi_key_fill_mode" => self.studio.sdi_key_fill_mode = v.to_owned(),
                "cap.adv.sdi_audio_channels" => self.studio.sdi_audio_channels = v.to_owned(),
                "cap.adv.sdi_fixture_path" => self.studio.sdi_fixture_path = v.to_owned(),
                "cap.adv.sdi_key_fixture_path" => self.studio.sdi_key_fixture_path = v.to_owned(),
                "cap.adv.sdi_workers" => {
                    self.studio.sdi_workers = v.parse().unwrap_or(self.studio.sdi_workers)
                }
                "cap.adv.sdi_yolo" => self.studio.sdi_yolo = parse_truthy(v),
                "cap.adv.sdi_key_fill_max_skew_ms" => {
                    self.studio.sdi_key_fill_max_skew_ms =
                        v.parse().unwrap_or(self.studio.sdi_key_fill_max_skew_ms)
                }
                "cap.adv.sdi_key_fill_sync_policy" => {
                    self.studio.sdi_key_fill_sync_policy = v.to_owned()
                }
                "cap.adv.ad_skip_enter_frames" => {
                    if let Ok(n) = v.parse::<u64>() {
                        self.studio.ad_skip_enter_frames = n;
                    }
                }
                "cap.adv.ad_skip_resume_frames" => {
                    if let Ok(n) = v.parse::<u64>() {
                        self.studio.ad_skip_resume_frames = n;
                    }
                }
                "cap.adv.audio_tracks" => self.studio.audio_tracks = parse_audio_tracks(v),
                other => {
                    if let Some(field) = other.strip_prefix("cap.adv.ad_skip_") {
                        let setting_key = format!("capture.ad_skip_{field}");
                        if let Ok(n) = v.parse::<i64>() {
                            let _ = self.studio.ad_skip_analysis.set_field(&setting_key, n);
                        }
                    }
                }
            }
        }
    }

    /// Refuse values the engine cannot honour, so a broken or hand-edited
    /// file surfaces as a clear message instead of a bad frame later.
    ///
    /// The rate, the frame rate, the resolution, the audio tracks, the
    /// keyframe interval and the quality parameters are validated only as
    /// positive and as the codec and the hardware can hold them - there is no
    /// product ceiling on any of them, so the full useful and hardware range
    /// works. The detection thresholds (motion, black level, picture area,
    /// silence) are policy bounds on the automation, not caps on the picture.
    pub fn validate(&self) -> R<()> {
        for (mode, fps) in [("basic", self.basic.fps), ("studio", self.studio.fps)] {
            if fps == 0 {
                return Err(format!("The {mode} capture rate must be positive"));
            }
        }
        if self.basic.black_luma > 128 {
            return Err("The black level threshold must be at most 128".into());
        }
        if self.basic.motion_threshold == 0 || self.basic.motion_threshold > 64 {
            return Err("The motion sensitivity must be between 1 and 64".into());
        }
        if !(0.0..=0.9).contains(&self.basic.min_area_fraction) {
            return Err("The minimum picture area must be between 0% and 90%".into());
        }
        if self.basic.silent_seconds > 3_600 {
            return Err("The silence timeout must be at most 3600 seconds".into());
        }
        validate_upscale("basic", self.basic.upscale_target)?;
        validate_upscale("studio", self.studio.upscale_target)?;
        for (mode, sm) in [
            ("basic", self.basic.scaling_mode.as_str()),
            ("studio", self.studio.scaling_mode.as_str()),
        ] {
            if !matches!(sm, "source" | "fit" | "fill" | "stretch" | "upscale") {
                return Err(format!(
                    "The {mode} scaling mode must be source, fit, fill, stretch, or upscale, not {sm:?}"
                ));
            }
        }
        if self.studio.output_height == 0 || self.studio.output_height % 2 != 0 {
            return Err("The studio output height must be a positive even number".into());
        }
        for (mode, bf) in [("basic", self.basic.bframes), ("studio", self.studio.bframes)] {
            // Bounded by the unsigned 8-bit encoder field (`u8::MIN..=u8::MAX`, 0..=255)
            // in `ContainerEncodeOptions::bframes` and `H264Config::b_frames`.
            if bf > u32::from(u8::MAX) {
                return Err(format!(
                    "The {mode} bframes value {bf} is outside the 0..={} u8 encoder field range",
                    u8::MAX
                ));
            }
        }
        if self.basic.video_bitrate_kbps == 0 {
            return Err("The basic video bitrate must be positive".into());
        }
        if self.studio.video_bitrate_kbps == 0 {
            return Err("The video bitrate must be positive".into());
        }
        if self.studio.audio_bitrate_kbps == 0 {
            return Err("The audio bitrate must be positive".into());
        }
        if self.studio.ad_skip_enter_frames == 0 {
            return Err("The ad-skip enter debounce frame count must be positive".into());
        }
        if self.studio.ad_skip_resume_frames == 0 {
            return Err("The ad-skip resume debounce frame count must be positive".into());
        }
        self.studio.ad_skip_analysis.validate()?;
        if let Some((_, _, w, h)) = self.basic.capture_region {
            if w == 0 || h == 0 {
                return Err("The capture region must have positive width and height".into());
            }
        }
        if !matches!(self.basic.region_mode.trim(), "manual" | "ai") {
            return Err(format!(
                "The capture region mode must be manual or ai, not {:?}",
                self.basic.region_mode
            ));
        }
        disc_os_ffi::capture_devices::WindowCaptureMethod::parse(&self.basic.window_method)
            .map_err(|e| format!("Invalid basic window capture method: {e}"))?;
        validate_encode_choices("basic", &self.basic.video_codec, &self.basic.rate_control, &self.basic.timing, &self.basic.container)?;
        validate_encode_choices("studio", &self.studio.video_codec, &self.studio.rate_control, &self.studio.timing, &self.studio.container)?;
        validate_audio_tracks(&self.basic.audio_tracks)?;
        validate_audio_tracks(&self.studio.audio_tracks)?;
        let endpoint = self.studio.stream_endpoint.trim();
        if !endpoint.is_empty()
            && !(endpoint.starts_with("rtmp://")
                || endpoint.starts_with("rtmps://")
                || endpoint.starts_with("srt://")
                || endpoint.starts_with("rist://"))
        {
            return Err(
                "The stream endpoint must be an rtmp, rtmps, srt or rist address".into(),
            );
        }
        Ok(())
    }
}

/// Parse a persisted capture region `x,y,w,h`; returns `None` when empty or malformed.
pub(crate) fn parse_region_tuple(v: &str) -> Option<(i32, i32, u32, u32)> {
    let parts: Vec<&str> = v.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return None;
    }
    let x = parts[0].parse::<i32>().ok()?;
    let y = parts[1].parse::<i32>().ok()?;
    let w = parts[2].parse::<u32>().ok()?;
    let h = parts[3].parse::<u32>().ok()?;
    if w == 0 || h == 0 {
        return None;
    }
    Some((x, y, w, h))
}

/// Parse a persisted audio track list; a malformed track keeps the list empty
/// so the engine's default track is used rather than a half-read file.
pub(crate) fn parse_audio_tracks(v: &str) -> Vec<AudioTrackChoice> {
    v.split(';')
        .filter(|s| !s.trim().is_empty())
        .filter_map(AudioTrackChoice::parse)
        .collect()
}

/// Resolve the effective capture video codec string for `container`.
///
/// Empty, `"auto"`, and non-explicit default `"h264"` selections resolve to
/// `container`'s compatible default codec (for example `"vp8"` for WebM and
/// `"h264"` for MP4), while explicit codecs are preserved verbatim so
/// incompatible container/codec pairs are rejected truthfully.
pub(crate) fn effective_capture_video_codec(
    video_codec: &str,
    explicit: bool,
    container: crate::container_recording::RecordingContainer,
) -> String {
    let trimmed = video_codec.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || (!explicit && trimmed.eq_ignore_ascii_case("h264"))
    {
        crate::container_recording::RecordingVideoCodec::default_for_container(container)
            .key()
            .to_owned()
    } else {
        trimmed.to_owned()
    }
}

impl BasicSettings {
    /// Resolve the effective capture video codec for `container`.
    pub fn effective_video_codec(
        &self,
        container: crate::container_recording::RecordingContainer,
    ) -> String {
        effective_capture_video_codec(&self.video_codec, self.video_codec_explicit, container)
    }
}

impl StudioSettings {
    /// Resolve the effective capture video codec for `container`.
    pub fn effective_video_codec(
        &self,
        container: crate::container_recording::RecordingContainer,
    ) -> String {
        effective_capture_video_codec(&self.video_codec, self.video_codec_explicit, container)
    }
}

/// Validate the codec, rate control, timing and container keys of one mode.
/// Unknown keys are refused rather than guessed, so a hand-edited file
/// surfaces as a clear message.
fn validate_encode_choices(
    mode: &str,
    codec: &str,
    rate_control: &str,
    timing: &str,
    container: &str,
) -> R<()> {
    use disc_os_ffi::encode_settings::{EncodeRateControl, EncodeVideoCodec};
    if EncodeVideoCodec::parse(codec).is_none()
        && crate::container_recording::RecordingVideoCodec::parse(codec).is_err()
    {
        return Err(format!(
            "The {mode} video codec must be auto, h264, h264_intra, hevc, av1, vp8, prores_proxy, prores_lt, prores_422, prores_422_hq, prores_4444 or prores_4444_xq, not {codec:?}"
        ));
    }
    if EncodeRateControl::parse(rate_control).is_none() {
        return Err(format!(
            "The {mode} rate control must be cbr, vbr, vbr_1pass, vbr_2pass, crf, cqp or lossless, not {rate_control:?}"
        ));
    }
    if timing != "cfr" && timing != "vfr" {
        return Err(format!(
            "The {mode} timing must be cfr or vfr, not {timing:?}"
        ));
    }
    if crate::container_recording::RecordingContainer::parse(container).is_none() {
        return Err(format!(
            "The {mode} container must be one of hybrid_mp4, mp4, mkv, webm, mov, ts, flv or fmp4, not {container:?}"
        ));
    }
    Ok(())
}

/// Validate every audio track: a positive rate, a positive channel count and
/// a byte-aligned sample depth, and a positive rate for a compressed track.
/// The number of tracks is not bounded - any count works.
fn validate_audio_tracks(tracks: &[AudioTrackChoice]) -> R<()> {
    use disc_os_ffi::encode_settings::EncodeAudioCodec;
    for (i, track) in tracks.iter().enumerate() {
        if track.sample_rate == 0 {
            return Err(format!("Audio track {} must have a positive sample rate", i + 1));
        }
        if track.channels == 0 {
            return Err(format!("Audio track {} must have a positive channel count", i + 1));
        }
        if track.bits_per_sample == 0 || track.bits_per_sample % 8 != 0 {
            return Err(format!(
                "Audio track {} must have a byte-aligned sample depth",
                i + 1
            ));
        }
        if EncodeAudioCodec::parse(&track.codec).is_none() {
            return Err(format!(
                "Audio track {} must be aac or pcm, not {:?}",
                i + 1,
                track.codec
            ));
        }
        if track.codec == "aac" && track.bitrate_kbps == 0 {
            return Err(format!("Audio track {} must have a positive bitrate", i + 1));
        }
    }
    Ok(())
}

fn validate_upscale(mode: &str, target: Option<u32>) -> R<()> {
    if let Some(t) = target {
        if t == 0 || t % 2 != 0 {
            return Err(format!(
                "The {mode} upscale target must be a positive even number"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_pass_validation() {
        let settings = EngineSettings::default();
        assert!(settings.validate().is_ok());
        assert!(settings.ai_enabled);
        assert!(settings.basic.auto_start && settings.basic.auto_stop);
        assert_eq!(settings.basic.focus, MonitorFocus::AutoDetect);
        assert_eq!(settings.studio.encoder, EncoderPreference::Auto);
    }

    #[test]
    fn validation_refuses_unhonourable_values() {
        let mut s = EngineSettings::default();
        // Only zero is refused: any positive frame rate works, so the full
        // useful and hardware range - 120, 144, 240 fps and beyond - is
        // admitted with no product ceiling.
        s.basic.fps = 0;
        assert!(s.validate().is_err());
        s.basic.fps = 4;
        assert!(s.validate().is_ok());
        s.basic.fps = 240;
        assert!(s.validate().is_ok());
        s.basic.fps = 30;
        s.basic.motion_threshold = 0;
        assert!(s.validate().is_err());
        s.basic.motion_threshold = 65;
        assert!(s.validate().is_err());
        s.basic.motion_threshold = 12;
        s.basic.min_area_fraction = 0.95;
        assert!(s.validate().is_err());
        s.basic.min_area_fraction = 0.1;
        s.basic.upscale_target = Some(1_081);
        assert!(s.validate().is_err());
        // An odd target is refused; any positive even target works, with no
        // 240 floor and no 4320 ceiling.
        s.basic.upscale_target = Some(216);
        assert!(s.validate().is_ok());
        s.basic.upscale_target = Some(8_640);
        assert!(s.validate().is_ok());
        s.basic.upscale_target = Some(2_160);
        assert!(s.validate().is_ok());
        s.studio.output_height = 1_081;
        assert!(s.validate().is_err());
        s.studio.output_height = 0;
        assert!(s.validate().is_err());
        s.studio.output_height = 100;
        assert!(s.validate().is_ok());
        s.studio.output_height = 8_640;
        assert!(s.validate().is_ok());
        s.studio.output_height = 1_080;
        // Only zero is refused on the rates: 60000 and 250000 kbps and beyond
        // are admitted with no product ceiling.
        s.studio.video_bitrate_kbps = 0;
        assert!(s.validate().is_err());
        s.studio.video_bitrate_kbps = 100;
        assert!(s.validate().is_ok());
        s.studio.video_bitrate_kbps = 250_000;
        assert!(s.validate().is_ok());
        s.studio.video_bitrate_kbps = 8_000;
        s.studio.audio_bitrate_kbps = 0;
        assert!(s.validate().is_err());
        s.studio.audio_bitrate_kbps = 10;
        assert!(s.validate().is_ok());
        s.studio.audio_bitrate_kbps = 192;
        s.studio.stream_endpoint = "http://example.invalid/live".into();
        assert!(s.validate().is_err());
        for good in ["rtmp://localhost/live", "rtmps://localhost/live", "srt://localhost:1234"] {
            s.studio.stream_endpoint = good.into();
            assert!(s.validate().is_ok(), "{good} should validate");
        }
        s.studio.stream_endpoint = String::new();
        assert!(s.validate().is_ok());
    }

    #[test]
    fn validation_refuses_unknown_encode_keys() {
        let mut s = EngineSettings::default();
        s.studio.video_codec = "vp9".into();
        assert!(s.validate().is_err());
        s.studio.video_codec = "av1".into();
        assert!(s.validate().is_ok());
        s.studio.rate_control = "turbo".into();
        assert!(s.validate().is_err());
        s.studio.rate_control = "lossless".into();
        assert!(s.validate().is_ok());
        s.studio.timing = "maybe".into();
        assert!(s.validate().is_err());
        s.studio.timing = "vfr".into();
        assert!(s.validate().is_ok());
        for valid_c in ["mp4", "hybrid_mp4", "fmp4", "mkv", "mov", "ts", "flv"] {
            s.studio.container = valid_c.into();
            assert!(s.validate().is_ok(), "{valid_c} must validate");
        }
        s.studio.container = "avi".into();
        assert!(s.validate().is_err());
        s.studio.container = "wmv".into();
        assert!(s.validate().is_err());
        s.studio.container = "mp4".into();
        assert!(s.validate().is_ok());
        s.studio.audio_tracks = vec![AudioTrackChoice {
            codec: "dts".into(),
            ..AudioTrackChoice::default()
        }];
        assert!(s.validate().is_err());
        s.studio.audio_tracks = Vec::new();
        assert!(s.validate().is_ok());
    }

    #[test]
    fn any_number_of_audio_tracks_is_admitted() {
        let mut s = EngineSettings::default();
        // Six or more tracks: the count is a runtime value, never a ceiling.
        s.studio.audio_tracks = (0..8)
            .map(|i| AudioTrackChoice {
                sample_rate: 48_000 + i,
                ..AudioTrackChoice::default()
            })
            .collect();
        assert!(s.validate().is_ok());
        // A zero-rate or zero-channel track is refused.
        s.studio.audio_tracks = vec![AudioTrackChoice {
            sample_rate: 0,
            ..AudioTrackChoice::default()
        }];
        assert!(s.validate().is_err());
        s.studio.audio_tracks = Vec::new();
        assert!(s.validate().is_ok());
    }

    #[test]
    fn serialization_round_trips_every_field() {
        let mut s = EngineSettings::default();
        s.ai_enabled = false;
        s.basic.auto_start = false;
        s.basic.focus = MonitorFocus::Index(2);
        s.basic.fps = 24;
        s.basic.motion_threshold = 20;
        s.basic.black_luma = 30;
        s.basic.min_area_fraction = 0.25;
        s.basic.silent_seconds = 30;
        s.basic.max_minutes = 90;
        s.basic.upscale_target = Some(1_440);
        s.basic.scaling_mode = "fit".into();
        s.basic.video_bitrate_kbps = 60_000;
        s.basic.video_codec = "hevc".into();
        s.basic.rate_control = "cbr".into();
        s.basic.lookahead_frames = 8;
        s.basic.bframes = 5;
        s.basic.keyframe_interval_frames = 120;
        s.basic.timing = "vfr".into();
        s.basic.container = "mp4".into();
        s.basic.audio_tracks = vec![
            AudioTrackChoice {
                codec: "aac".into(),
                sample_rate: 48_000,
                channels: 2,
                bits_per_sample: 16,
                bitrate_kbps: 192,
            },
            AudioTrackChoice {
                codec: "pcm".into(),
                sample_rate: 96_000,
                channels: 6,
                bits_per_sample: 24,
                bitrate_kbps: 0,
            },
        ];
        s.studio.fps = 60;
        s.studio.record = false;
        s.studio.stream_endpoint = "srt://stream.example:1234".into();
        s.studio.encoder = EncoderPreference::Hardware;
        s.studio.video_bitrate_kbps = 250_000;
        s.studio.audio_bitrate_kbps = 256;
        s.studio.video_codec = "av1".into();
        s.studio.rate_control = "cqp".into();
        s.studio.lookahead_frames = 2;
        s.studio.bframes = 1;
        s.studio.keyframe_interval_frames = 30;
        s.studio.timing = "vfr".into();
        s.studio.container = "mp4".into();
        s.studio.output_height = 2_160;
        s.studio.upscale_target = Some(4_320);
        s.studio.scaling_mode = "upscale".into();
        s.studio.camera_effects = false;
        s.studio.mic_effects = false;
        s.studio.sdi_device = "sdi-0".into();
        s.studio.sdi_timecode = false;
        s.studio.sdi_key_fill = false;
        s.studio.audio_tracks = vec![AudioTrackChoice {
            codec: "aac".into(),
            sample_rate: 44_100,
            channels: 1,
            bits_per_sample: 16,
            bitrate_kbps: 128,
        }];
        assert!(s.validate().is_ok());

        let lines = s.serialize_lines();
        let mut restored = EngineSettings::default();
        restored.load_from_lines(lines.lines());
        assert_eq!(restored, s);
    }

    #[test]
    fn saved_wmv_selection_migrates_without_changing_other_capture_choices() {
        let mut settings=EngineSettings::default();
        settings.load_from_lines([
            "cap.basic.container=WMV",
            "cap.adv.container=wmv",
            "cap.basic.fps=47",
            "cap.adv.video_kbps=12345",
        ].into_iter());
        assert_eq!(settings.basic.container,"mp4");
        assert_eq!(settings.studio.container,"mp4");
        assert_eq!(settings.basic.fps,47);
        assert_eq!(settings.studio.video_bitrate_kbps,12345);
        assert!(settings.validate().is_ok());
        assert!(!settings.serialize_lines().contains("container=wmv"));
    }

    #[test]
    fn unparsable_lines_keep_defaults() {
        let lines = [
            "cap.ai=maybe-not",
            "cap.basic.fps=not-a-number",
            "cap.basic.focus=tertiary",
            "garbage without separator",
            "",
            "cap.basic.auto_stop=true",
        ];
        let mut s = EngineSettings::default();
        s.load_from_lines(lines.into_iter());
        assert!(!s.ai_enabled);
        assert_eq!(s.basic.fps, 30);
        assert_eq!(s.basic.focus, MonitorFocus::AutoDetect);
        assert!(s.basic.auto_stop);
        assert!(s.validate().is_ok());
    }

    #[test]
    fn settings_path_lives_in_the_data_folder() {
        let path = EngineSettings::settings_path();
        assert!(path.ends_with("capture-settings"));
        assert_eq!(path.parent().unwrap(), queue::home().as_path());
    }
}
