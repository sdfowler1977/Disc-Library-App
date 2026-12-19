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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MonitorFocus {
    /// Follow whichever monitor currently shows playing video.
    #[default]
    AutoDetect,
    /// Stay on the primary monitor.
    Primary,
    /// Stay on the monitor at this index in the enumerated order.
    Index(u16),
}

/// Which encoder family the Advanced mode prefers.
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
    fn parse(v: &str) -> Self {
        match v.trim() {
            "primary" => MonitorFocus::Primary,
            other => other.parse::<u16>().map(MonitorFocus::Index).unwrap_or_default(),
        }
    }
    fn serialize(&self) -> String {
        match self {
            MonitorFocus::AutoDetect => "auto".to_owned(),
            MonitorFocus::Primary => "primary".to_owned(),
            MonitorFocus::Index(i) => i.to_string(),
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
        }
    }
}

/// Studio, streaming and device choices for the Advanced mode.
#[derive(Clone, Debug, PartialEq)]
pub struct AdvancedSettings {
    pub fps: u32,
    pub record: bool,
    pub stream_endpoint: String,
    pub encoder: EncoderPreference,
    pub video_bitrate_kbps: u32,
    pub audio_bitrate_kbps: u32,
    /// Compositor output height in pixels; the engine keeps it even.
    pub output_height: u32,
    pub upscale_target: Option<u32>,
    pub camera_effects: bool,
    pub mic_effects: bool,
    /// DeckLink/AJA SDI device selection; empty means the first supported device.
    pub sdi_device: String,
    pub sdi_timecode: bool,
    pub sdi_key_fill: bool,
}

impl Default for AdvancedSettings {
    fn default() -> Self {
        Self {
            fps: 30,
            record: true,
            stream_endpoint: String::new(),
            encoder: EncoderPreference::default(),
            video_bitrate_kbps: 8_000,
            audio_bitrate_kbps: 192,
            output_height: 1_080,
            upscale_target: None,
            camera_effects: true,
            mic_effects: true,
            sdi_device: String::new(),
            sdi_timecode: true,
            sdi_key_fill: true,
        }
    }
}

/// Every persisted choice of the unified capture engine.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineSettings {
    pub ai_enabled: bool,
    pub basic: BasicSettings,
    pub advanced: AdvancedSettings,
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            ai_enabled: true,
            basic: BasicSettings::default(),
            advanced: AdvancedSettings::default(),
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
        let a = &self.advanced;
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
        out.push_str(&format!("cap.adv.camera_effects={}\n", a.camera_effects));
        out.push_str(&format!("cap.adv.mic_effects={}\n", a.mic_effects));
        if !a.sdi_device.is_empty() {
            out.push_str(&format!("cap.adv.sdi_device={}\n", a.sdi_device));
        }
        out.push_str(&format!("cap.adv.sdi_timecode={}\n", a.sdi_timecode));
        out.push_str(&format!("cap.adv.sdi_key_fill={}\n", a.sdi_key_fill));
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
                "cap.adv.fps" => self.advanced.fps = v.parse().unwrap_or(self.advanced.fps),
                "cap.adv.record" => self.advanced.record = parse_truthy(v),
                "cap.adv.endpoint" => self.advanced.stream_endpoint = v.to_owned(),
                "cap.adv.encoder" => self.advanced.encoder = EncoderPreference::parse(v),
                "cap.adv.video_kbps" => {
                    self.advanced.video_bitrate_kbps =
                        v.parse().unwrap_or(self.advanced.video_bitrate_kbps)
                }
                "cap.adv.audio_kbps" => {
                    self.advanced.audio_bitrate_kbps =
                        v.parse().unwrap_or(self.advanced.audio_bitrate_kbps)
                }
                "cap.adv.output_height" => {
                    self.advanced.output_height = v.parse().unwrap_or(self.advanced.output_height)
                }
                "cap.adv.upscale" => self.advanced.upscale_target = v.parse().ok(),
                "cap.adv.camera_effects" => self.advanced.camera_effects = parse_truthy(v),
                "cap.adv.mic_effects" => self.advanced.mic_effects = parse_truthy(v),
                "cap.adv.sdi_device" => self.advanced.sdi_device = v.to_owned(),
                "cap.adv.sdi_timecode" => self.advanced.sdi_timecode = parse_truthy(v),
                "cap.adv.sdi_key_fill" => self.advanced.sdi_key_fill = parse_truthy(v),
                _ => {}
            }
        }
    }

    /// Refuse values the engine cannot honour, so a broken or hand-edited
    /// file surfaces as a clear message instead of a bad frame later.
    pub fn validate(&self) -> R<()> {
        for (mode, fps) in [("basic", self.basic.fps), ("advanced", self.advanced.fps)] {
            if !(5..=60).contains(&fps) {
                return Err(format!("The {mode} capture rate must be between 5 and 60 fps"));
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
        validate_upscale("advanced", self.advanced.upscale_target)?;
        if !(240..=4_320).contains(&self.advanced.output_height) || self.advanced.output_height % 2 != 0
        {
            return Err("The studio output height must be an even number between 240 and 4320".into());
        }
        if !(500..=100_000).contains(&self.advanced.video_bitrate_kbps) {
            return Err("The video bitrate must be between 500 and 100000 kbps".into());
        }
        if !(32..=512).contains(&self.advanced.audio_bitrate_kbps) {
            return Err("The audio bitrate must be between 32 and 512 kbps".into());
        }
        let endpoint = self.advanced.stream_endpoint.trim();
        if !endpoint.is_empty()
            && !(endpoint.starts_with("rtmp://")
                || endpoint.starts_with("rtmps://")
                || endpoint.starts_with("srt://"))
        {
            return Err("The stream endpoint must be an rtmp, rtmps or srt address".into());
        }
        Ok(())
    }
}

fn validate_upscale(mode: &str, target: Option<u32>) -> R<()> {
    if let Some(t) = target {
        if !(240..=4_320).contains(&t) || t % 2 != 0 {
            return Err(format!(
                "The {mode} upscale target must be an even number between 240 and 4320"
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
        assert_eq!(settings.advanced.encoder, EncoderPreference::Auto);
    }

    #[test]
    fn validation_refuses_unhonourable_values() {
        let mut s = EngineSettings::default();
        s.basic.fps = 4;
        assert!(s.validate().is_err());
        s.basic.fps = 61;
        assert!(s.validate().is_err());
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
        s.basic.upscale_target = Some(216);
        assert!(s.validate().is_err());
        s.basic.upscale_target = Some(2_160);
        assert!(s.validate().is_ok());
        s.advanced.output_height = 1_081;
        assert!(s.validate().is_err());
        s.advanced.output_height = 1_080;
        s.advanced.video_bitrate_kbps = 100;
        assert!(s.validate().is_err());
        s.advanced.video_bitrate_kbps = 8_000;
        s.advanced.audio_bitrate_kbps = 10;
        assert!(s.validate().is_err());
        s.advanced.audio_bitrate_kbps = 192;
        s.advanced.stream_endpoint = "http://example.invalid/live".into();
        assert!(s.validate().is_err());
        for good in ["rtmp://localhost/live", "rtmps://localhost/live", "srt://localhost:1234"] {
            s.advanced.stream_endpoint = good.into();
            assert!(s.validate().is_ok(), "{good} should validate");
        }
        s.advanced.stream_endpoint = String::new();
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
        s.advanced.fps = 60;
        s.advanced.record = false;
        s.advanced.stream_endpoint = "srt://stream.example:1234".into();
        s.advanced.encoder = EncoderPreference::Hardware;
        s.advanced.video_bitrate_kbps = 12_000;
        s.advanced.audio_bitrate_kbps = 256;
        s.advanced.output_height = 2_160;
        s.advanced.upscale_target = Some(4_320);
        s.advanced.camera_effects = false;
        s.advanced.mic_effects = false;
        s.advanced.sdi_device = "decklink-0".into();
        s.advanced.sdi_timecode = false;
        s.advanced.sdi_key_fill = false;
        assert!(s.validate().is_ok());

        let lines = s.serialize_lines();
        let mut restored = EngineSettings::default();
        restored.load_from_lines(lines.lines());
        assert_eq!(restored, s);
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