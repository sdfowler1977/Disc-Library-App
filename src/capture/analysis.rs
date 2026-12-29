//! Frame and audio content analysis shared by both capture modes.
//!
//! The classifier tells black, static, active video, scrolling credits and
//! commercial ads apart from mean luma, dark/bright coverage, chroma
//! saturation and per-pixel motion, and audio activity decides whether "black
//! with sound" means a protected playback window. Every function here is pure
//! so the automation policy can be tested against synthetic frames without a
//! display.

use super::frame::{
    channel_delta, content_rect, detect_motion_and_crop, luma, motion_energy, Frame, Rect,
};

pub type R<T> = Result<T, String>;

/// Programme sound above this level (tenths of a dBFS) counts as active audio.
pub const AUDIO_GATE_DBFS_TENTHS: i32 = -480;

/// Runtime-configurable thresholds for live frame and audio content analysis.
/// Every threshold maps directly to a registered `capture.ad_skip_*` setting,
/// a `--capture-ad-skip-*` CLI override, and a `DISC_CAPTURE_AD_SKIP_*` env var.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameAnalysisConfig {
    pub ad_chroma_min: u32,
    pub ad_luma_min: u8,
    pub ad_motion_min: u32,
    pub black_luma_max: u8,
    pub dark_luma_max: u8,
    pub bright_luma_min: u8,
    pub dark_scene_luma_max: u8,
    pub dark_pct_min: u32,
    pub grayscale_chroma_max: u32,
    pub low_sat_chroma_max: u32,
    pub static_motion_max: u32,
    pub audio_gate_dbfs_tenths: i32,
    pub audio_loud_dbfs_tenths: i32,
    pub credits_dark_pct_min: u32,
    pub credits_bright_pct_min: u32,
    pub credits_bright_pct_max: u32,
    pub credits_chroma_max: u32,
    pub credits_motion_min: u32,
}

impl Default for FrameAnalysisConfig {
    fn default() -> Self {
        Self {
            ad_chroma_min: 125,
            ad_luma_min: 90,
            ad_motion_min: 8,
            black_luma_max: 12,
            dark_luma_max: 24,
            bright_luma_min: 180,
            dark_scene_luma_max: 72,
            dark_pct_min: 60,
            grayscale_chroma_max: 12,
            low_sat_chroma_max: 48,
            static_motion_max: 2,
            audio_gate_dbfs_tenths: AUDIO_GATE_DBFS_TENTHS,
            audio_loud_dbfs_tenths: -100,
            credits_dark_pct_min: 65,
            credits_bright_pct_min: 2,
            credits_bright_pct_max: 28,
            credits_chroma_max: 18,
            credits_motion_min: 2,
        }
    }
}

impl FrameAnalysisConfig {
    /// Setting key, CLI override key, env var, and valid inclusive `[min, max]` range.
    pub const SPECS: [(&'static str, &'static str, &'static str, i64, i64); 18] = [
        ("capture.ad_skip_chroma_min", "capture_ad_skip_chroma_min", "DISC_CAPTURE_AD_SKIP_CHROMA_MIN", 0, 255),
        ("capture.ad_skip_luma_min", "capture_ad_skip_luma_min", "DISC_CAPTURE_AD_SKIP_LUMA_MIN", 0, 255),
        ("capture.ad_skip_motion_min", "capture_ad_skip_motion_min", "DISC_CAPTURE_AD_SKIP_MOTION_MIN", 0, 765),
        ("capture.ad_skip_black_luma_max", "capture_ad_skip_black_luma_max", "DISC_CAPTURE_AD_SKIP_BLACK_LUMA_MAX", 0, 255),
        ("capture.ad_skip_dark_luma_max", "capture_ad_skip_dark_luma_max", "DISC_CAPTURE_AD_SKIP_DARK_LUMA_MAX", 0, 255),
        ("capture.ad_skip_bright_luma_min", "capture_ad_skip_bright_luma_min", "DISC_CAPTURE_AD_SKIP_BRIGHT_LUMA_MIN", 0, 255),
        ("capture.ad_skip_dark_scene_luma_max", "capture_ad_skip_dark_scene_luma_max", "DISC_CAPTURE_AD_SKIP_DARK_SCENE_LUMA_MAX", 0, 255),
        ("capture.ad_skip_dark_pct_min", "capture_ad_skip_dark_pct_min", "DISC_CAPTURE_AD_SKIP_DARK_PCT_MIN", 0, 100),
        ("capture.ad_skip_grayscale_chroma_max", "capture_ad_skip_grayscale_chroma_max", "DISC_CAPTURE_AD_SKIP_GRAYSCALE_CHROMA_MAX", 0, 255),
        ("capture.ad_skip_low_sat_chroma_max", "capture_ad_skip_low_sat_chroma_max", "DISC_CAPTURE_AD_SKIP_LOW_SAT_CHROMA_MAX", 0, 255),
        ("capture.ad_skip_static_motion_max", "capture_ad_skip_static_motion_max", "DISC_CAPTURE_AD_SKIP_STATIC_MOTION_MAX", 0, 765),
        ("capture.ad_skip_audio_gate_dbfs_tenths", "capture_ad_skip_audio_gate_dbfs_tenths", "DISC_CAPTURE_AD_SKIP_AUDIO_GATE_DBFS_TENTHS", -2000, 0),
        ("capture.ad_skip_audio_loud_dbfs_tenths", "capture_ad_skip_audio_loud_dbfs_tenths", "DISC_CAPTURE_AD_SKIP_AUDIO_LOUD_DBFS_TENTHS", -2000, 0),
        ("capture.ad_skip_credits_dark_pct_min", "capture_ad_skip_credits_dark_pct_min", "DISC_CAPTURE_AD_SKIP_CREDITS_DARK_PCT_MIN", 0, 100),
        ("capture.ad_skip_credits_bright_pct_min", "capture_ad_skip_credits_bright_pct_min", "DISC_CAPTURE_AD_SKIP_CREDITS_BRIGHT_PCT_MIN", 0, 100),
        ("capture.ad_skip_credits_bright_pct_max", "capture_ad_skip_credits_bright_pct_max", "DISC_CAPTURE_AD_SKIP_CREDITS_BRIGHT_PCT_MAX", 0, 100),
        ("capture.ad_skip_credits_chroma_max", "capture_ad_skip_credits_chroma_max", "DISC_CAPTURE_AD_SKIP_CREDITS_CHROMA_MAX", 0, 255),
        ("capture.ad_skip_credits_motion_min", "capture_ad_skip_credits_motion_min", "DISC_CAPTURE_AD_SKIP_CREDITS_MOTION_MIN", 0, 765),
    ];

    pub fn set_field(&mut self, setting_key: &str, value: i64) -> R<()> {
        let Some(&(_, _, _, min, max)) = Self::SPECS.iter().find(|(k, ..)| *k == setting_key) else {
            return Err(format!("Unknown live ad-skip threshold {setting_key}"));
        };
        if value < min || value > max {
            return Err(format!("{setting_key} must be between {min} and {max}, not {value}"));
        }
        match setting_key {
            "capture.ad_skip_chroma_min" => self.ad_chroma_min = value as u32,
            "capture.ad_skip_luma_min" => self.ad_luma_min = value as u8,
            "capture.ad_skip_motion_min" => self.ad_motion_min = value as u32,
            "capture.ad_skip_black_luma_max" => self.black_luma_max = value as u8,
            "capture.ad_skip_dark_luma_max" => self.dark_luma_max = value as u8,
            "capture.ad_skip_bright_luma_min" => self.bright_luma_min = value as u8,
            "capture.ad_skip_dark_scene_luma_max" => self.dark_scene_luma_max = value as u8,
            "capture.ad_skip_dark_pct_min" => self.dark_pct_min = value as u32,
            "capture.ad_skip_grayscale_chroma_max" => self.grayscale_chroma_max = value as u32,
            "capture.ad_skip_low_sat_chroma_max" => self.low_sat_chroma_max = value as u32,
            "capture.ad_skip_static_motion_max" => self.static_motion_max = value as u32,
            "capture.ad_skip_audio_gate_dbfs_tenths" => self.audio_gate_dbfs_tenths = value as i32,
            "capture.ad_skip_audio_loud_dbfs_tenths" => self.audio_loud_dbfs_tenths = value as i32,
            "capture.ad_skip_credits_dark_pct_min" => self.credits_dark_pct_min = value as u32,
            "capture.ad_skip_credits_bright_pct_min" => self.credits_bright_pct_min = value as u32,
            "capture.ad_skip_credits_bright_pct_max" => self.credits_bright_pct_max = value as u32,
            "capture.ad_skip_credits_chroma_max" => self.credits_chroma_max = value as u32,
            "capture.ad_skip_credits_motion_min" => self.credits_motion_min = value as u32,
            _ => unreachable!(),
        }
        Ok(())
    }

    pub fn get_field(&self, setting_key: &str) -> Option<i64> {
        Some(match setting_key {
            "capture.ad_skip_chroma_min" => i64::from(self.ad_chroma_min),
            "capture.ad_skip_luma_min" => i64::from(self.ad_luma_min),
            "capture.ad_skip_motion_min" => i64::from(self.ad_motion_min),
            "capture.ad_skip_black_luma_max" => i64::from(self.black_luma_max),
            "capture.ad_skip_dark_luma_max" => i64::from(self.dark_luma_max),
            "capture.ad_skip_bright_luma_min" => i64::from(self.bright_luma_min),
            "capture.ad_skip_dark_scene_luma_max" => i64::from(self.dark_scene_luma_max),
            "capture.ad_skip_dark_pct_min" => i64::from(self.dark_pct_min),
            "capture.ad_skip_grayscale_chroma_max" => i64::from(self.grayscale_chroma_max),
            "capture.ad_skip_low_sat_chroma_max" => i64::from(self.low_sat_chroma_max),
            "capture.ad_skip_static_motion_max" => i64::from(self.static_motion_max),
            "capture.ad_skip_audio_gate_dbfs_tenths" => i64::from(self.audio_gate_dbfs_tenths),
            "capture.ad_skip_audio_loud_dbfs_tenths" => i64::from(self.audio_loud_dbfs_tenths),
            "capture.ad_skip_credits_dark_pct_min" => i64::from(self.credits_dark_pct_min),
            "capture.ad_skip_credits_bright_pct_min" => i64::from(self.credits_bright_pct_min),
            "capture.ad_skip_credits_bright_pct_max" => i64::from(self.credits_bright_pct_max),
            "capture.ad_skip_credits_chroma_max" => i64::from(self.credits_chroma_max),
            "capture.ad_skip_credits_motion_min" => i64::from(self.credits_motion_min),
            _ => return None,
        })
    }

    pub fn from_registry(reg: Option<&crate::settings_registry::SettingsRegistry>) -> Self {
        let mut cfg = Self::default();
        if let Some(reg) = reg {
            for &(setting_key, ..) in &Self::SPECS {
                if let Ok(v) = reg.get_int(setting_key) {
                    let _ = cfg.set_field(setting_key, v);
                }
            }
        }
        cfg
    }

    pub fn apply_cli_env_overrides(&mut self) {
        for &(setting_key, cli_key, env_key, min, max) in &Self::SPECS {
            let parsed = crate::overrides::get_cli_override(cli_key)
                .and_then(|(_, raw)| raw.trim().parse::<i64>().ok())
                .or_else(|| {
                    std::env::var(env_key)
                        .ok()
                        .and_then(|raw| raw.trim().parse::<i64>().ok())
                })
                .filter(|&v| v >= min && v <= max);
            if let Some(v) = parsed {
                let _ = self.set_field(setting_key, v);
            }
        }
    }

    pub fn resolve(
        studio: &super::config::StudioSettings,
        reg: Option<&crate::settings_registry::SettingsRegistry>,
    ) -> Self {
        let mut cfg = Self::from_registry(reg);
        cfg.apply_cli_env_overrides();
        if studio.ad_skip_analysis_explicit {
            cfg = studio.ad_skip_analysis;
        }
        cfg
    }

    pub fn validate(&self) -> R<()> {
        for &(setting_key, _, _, min, max) in &Self::SPECS {
            let v = self.get_field(setting_key).unwrap_or(0);
            if v < min || v > max {
                return Err(format!("{setting_key} must be between {min} and {max}, not {v}"));
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        for &(setting_key, ..) in &Self::SPECS {
            let field = setting_key.trim_start_matches("capture.");
            if let Some(v) = self.get_field(setting_key) {
                map.insert(field.to_owned(), serde_json::json!(v));
            }
        }
        serde_json::Value::Object(map)
    }
}

/// One chunk of interleaved 16-bit PCM samples.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AudioChunk {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<i16>,
}

impl AudioChunk {
    pub fn silence(sample_rate: u32, channels: u16, sample_frames: u32) -> Self {
        Self {
            sample_rate,
            channels,
            samples: vec![0; sample_frames as usize * channels as usize],
        }
    }

    /// Root-mean-square level in tenths of a dBFS relative to full scale;
    /// -2000 means silence.
    pub fn rms_dbfs_tenths(&self) -> i32 {
        if self.samples.is_empty() {
            return -2000;
        }
        let sum: i64 = self.samples.iter().map(|s| (*s as i64) * (*s as i64)).sum();
        let rms = ((sum / self.samples.len() as i64) as f64).sqrt();
        if rms < 0.5 {
            -2000
        } else {
            (200.0 * (rms / 32768.0).log10()) as i32
        }
    }

    /// True when the chunk carries audible programme sound above the threshold.
    pub fn is_active(&self, threshold_dbfs_tenths: i32) -> bool {
        self.rms_dbfs_tenths() > threshold_dbfs_tenths
    }
}

/// What the camera is looking at, in the vocabulary the automation policy uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisualKind {
    Black,
    Static,
    ActiveVideo,
    ScrollingCredits,
    CommercialAd,
}

/// One frame's measured content, including the audio gate state the DRM rule
/// downstream needs to tell "ended movie" from "protected playback window".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameAnalysis {
    pub visual: VisualKind,
    pub mean_luma: u8,
    pub motion_energy: u32,
    pub chroma_saturation: u32,
    pub dark_pct: u32,
    pub bright_pct: u32,
    pub audio_active: bool,
    pub audio_rms_dbfs_tenths: i32,
}

impl FrameAnalysis {
    /// True when the frame is a dark non-black scene under `cfg`.
    pub fn is_dark_scene(&self, cfg: &FrameAnalysisConfig) -> bool {
        !matches!(self.visual, VisualKind::Black | VisualKind::ScrollingCredits)
            && (self.mean_luma <= cfg.dark_scene_luma_max || self.dark_pct >= cfg.dark_pct_min)
    }

    /// True when the frame is monochrome / grayscale under `cfg`.
    pub fn is_grayscale(&self, cfg: &FrameAnalysisConfig) -> bool {
        !matches!(self.visual, VisualKind::Black | VisualKind::ScrollingCredits)
            && self.chroma_saturation <= cfg.grayscale_chroma_max
    }

    /// True when the frame is desaturated / low-saturation under `cfg`.
    pub fn is_low_saturation(&self, cfg: &FrameAnalysisConfig) -> bool {
        !matches!(self.visual, VisualKind::Black | VisualKind::ScrollingCredits)
            && self.chroma_saturation > cfg.grayscale_chroma_max
            && self.chroma_saturation <= cfg.low_sat_chroma_max
    }

    /// True when audio exceeds the commercial loudness floor under `cfg`.
    pub fn is_loud_audio(&self, cfg: &FrameAnalysisConfig) -> bool {
        self.audio_rms_dbfs_tenths >= cfg.audio_loud_dbfs_tenths
    }
}

/// Mean luma, dark/bright coverage and mean chroma saturation of one frame,
/// sampled every second pixel in both directions so full-HD analysis stays
/// cheap. Dark/bright pixel boundaries come from `FrameAnalysisConfig`.
fn picture_stats(frame: &Frame, dark_luma_max: u8, bright_luma_min: u8) -> (u8, u32, u32, u32) {
    let mut total_luma = 0u64;
    let mut total_chroma = 0u64;
    let mut dark = 0u64;
    let mut bright = 0u64;
    let mut sampled = 0u64;
    let dark_bound = u64::from(dark_luma_max);
    let bright_bound = u64::from(bright_luma_min);
    for y in (0..frame.height).step_by(2) {
        for x in (0..frame.width).step_by(2) {
            let p = frame.pixel(x, y);
            let y_luma = luma(p) as u64;
            total_luma += y_luma;
            let max = p[0].max(p[1]).max(p[2]);
            let min = p[0].min(p[1]).min(p[2]);
            total_chroma += (max - min) as u64;
            if y_luma < dark_bound {
                dark += 1;
            }
            if y_luma > bright_bound {
                bright += 1;
            }
            sampled += 1;
        }
    }
    let denom = sampled.max(1);
    let mean = (total_luma / denom).min(255) as u8;
    let dark_pct = (dark * 100 / denom) as u32;
    let bright_pct = (bright * 100 / denom) as u32;
    let chroma = (total_chroma / denom) as u32;
    (mean, dark_pct, bright_pct, chroma)
}

/// Mean per-pixel sum of absolute channel differences between two frames:
/// the motion signal the classifier thresholds against. Identical frames read
/// zero; mismatched sizes read zero because there is nothing to compare.
pub(crate) fn mean_channel_motion(cur: &Frame, prev: &Frame) -> u32 {
    if cur.width != prev.width || cur.height != prev.height {
        return 0;
    }
    let mut total = 0u64;
    let mut sampled = 0u64;
    for y in (0..cur.height).step_by(2) {
        for x in (0..cur.width).step_by(2) {
            total += channel_delta(cur.pixel(x, y), prev.pixel(x, y)) as u64;
            sampled += 1;
        }
    }
    (total / sampled.max(1)) as u32
}

/// Classify one frame using runtime-configurable thresholds, optionally against
/// its predecessor for motion, with the audio chunk that covers the same window.
pub fn analyze_frame_with_config(
    cur: &Frame,
    prev: Option<&Frame>,
    audio: Option<&AudioChunk>,
    cfg: &FrameAnalysisConfig,
) -> FrameAnalysis {
    let (mean, dark_pct, bright_pct, chroma) =
        picture_stats(cur, cfg.dark_luma_max, cfg.bright_luma_min);
    let energy = prev.map(|p| mean_channel_motion(cur, p)).unwrap_or(0);
    let audio_active = audio
        .map(|a| a.is_active(cfg.audio_gate_dbfs_tenths))
        .unwrap_or(false);
    let audio_rms = audio.map(|a| a.rms_dbfs_tenths()).unwrap_or(-2000);
    let visual = if mean <= cfg.black_luma_max && bright_pct == 0 {
        VisualKind::Black
    } else if dark_pct >= cfg.credits_dark_pct_min
        && bright_pct >= cfg.credits_bright_pct_min
        && bright_pct <= cfg.credits_bright_pct_max
        && chroma < cfg.credits_chroma_max
        && energy > cfg.credits_motion_min
    {
        // Dark background plus a small bright monochrome band that moves is
        // end credits, not a protected window and not an ad.
        VisualKind::ScrollingCredits
    } else if energy == 0 && prev.is_some() {
        VisualKind::Static
    } else if chroma > cfg.ad_chroma_min
        && mean > cfg.ad_luma_min
        && energy > cfg.ad_motion_min
        && (audio.is_none() || audio_active)
    {
        VisualKind::CommercialAd
    } else {
        VisualKind::ActiveVideo
    };
    FrameAnalysis {
        visual,
        mean_luma: mean,
        motion_energy: energy,
        chroma_saturation: chroma,
        dark_pct,
        bright_pct,
        audio_active,
        audio_rms_dbfs_tenths: audio_rms,
    }
}

/// Classify one frame with default thresholds, optionally against its predecessor
/// for motion, with the audio chunk that covers the same window.
pub fn analyze_frame(
    cur: &Frame,
    prev: Option<&Frame>,
    audio: Option<&AudioChunk>,
) -> FrameAnalysis {
    analyze_frame_with_config(cur, prev, audio, &FrameAnalysisConfig::default())
}

/// Locate the playing picture across a frame pair: the raw motion bounding
/// box plus a rectangle refined by trimming residual black bars. Returns None
/// when nothing movie-like is moving (a clock, a cursor, a still desktop).
pub fn find_playing_content(
    cur: &Frame,
    prev: &Frame,
    motion_threshold: u8,
    step: u32,
    black_luma: u8,
    min_area_fraction: f32,
) -> Option<(Rect, Rect)> {
    let (raw, _cropped) =
        detect_motion_and_crop(cur, prev, motion_threshold, step, 4, 16)?;
    // Refinement: strip any near-black bars the motion box still covers. When
    // the box is already tight on the picture, nothing trims and the raw box
    // stands as the crop.
    let refined = content_rect(cur, raw, black_luma, min_area_fraction).unwrap_or(raw);
    Some((raw, refined))
}

/// Trim the dark bars of an already located region.
pub fn trim_region(
    frame: &Frame,
    region: Rect,
    black_luma: u8,
    min_area_fraction: f32,
) -> Option<Rect> {
    content_rect(frame, region, black_luma, min_area_fraction)
}

/// Gated luma energy between two frames, used by the automation layer as a
/// cheap "is anything moving" signal without paying for full classification.
pub fn activity_energy(cur: &Frame, prev: &Frame, motion_threshold: u8, step: u32) -> u32 {
    motion_energy(cur, prev, motion_threshold, step)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noisy_gray(seed: u32, width: u32, height: u32, pts_ms: u64) -> Frame {
        let mut frame = Frame::new(width, height, pts_ms);
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        for y in 0..height {
            for x in 0..width {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let delta = ((state >> 24) % 160) as u8;
                let v = 60 + delta / 2;
                frame.set_pixel(x, y, [v, v, v, 255]);
            }
        }
        frame
    }

    fn credits_frame(band_top: u32, width: u32, height: u32, pts_ms: u64) -> Frame {
        let mut frame = Frame::solid([10, 10, 10, 255], width, height, pts_ms);
        for y in band_top..band_top + 24 {
            for x in 8..56 {
                frame.set_pixel(x, y, [200, 200, 200, 255]);
            }
        }
        frame
    }

    #[test]
    fn audio_level_detection_separates_silence_from_programme() {
        let silent = AudioChunk::silence(48_000, 2, 480);
        assert_eq!(silent.rms_dbfs_tenths(), -2000);
        assert!(!silent.is_active(AUDIO_GATE_DBFS_TENTHS));
        let mut tone = AudioChunk::silence(48_000, 2, 480);
        for (i, sample) in tone.samples.iter_mut().enumerate() {
            *sample = ((i as i32 * 977 % 4_000) - 2_000) as i16;
        }
        let level = tone.rms_dbfs_tenths();
        assert!(level > AUDIO_GATE_DBFS_TENTHS, "tone should read above the gate, got {level}");
        assert!(level < 0, "a sub-full-scale tone must read negative dBFS, got {level}");
        assert!(tone.is_active(AUDIO_GATE_DBFS_TENTHS));
        let quiet = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![3; 960],
        };
        assert!(!quiet.is_active(AUDIO_GATE_DBFS_TENTHS));
        assert!(AudioChunk::default().samples.is_empty());
        assert_eq!(AudioChunk::default().rms_dbfs_tenths(), -2000);
    }

    #[test]
    fn classifier_separates_the_five_visual_kinds() {
        let black = Frame::solid([0, 0, 0, 255], 64, 64, 0);
        let a = analyze_frame(&black, None, None);
        assert_eq!(a.visual, VisualKind::Black);
        assert_eq!(a.motion_energy, 0);
        assert!(!a.audio_active);
        assert_eq!(a.audio_rms_dbfs_tenths, -2000);

        let still = Frame::solid([120, 120, 120, 255], 64, 64, 0);
        let b = analyze_frame(&still, Some(&still), None);
        assert_eq!(b.visual, VisualKind::Static);

        // Grey noise pair: real motion, no chroma, not dark - active video.
        let prev = noisy_gray(7, 64, 64, 0);
        let cur = noisy_gray(8, 64, 64, 33);
        let c = analyze_frame(&cur, Some(&prev), None);
        assert_eq!(c.visual, VisualKind::ActiveVideo);
        assert!(c.motion_energy > 8, "noise pair should move, got {}", c.motion_energy);
        assert_eq!(c.chroma_saturation, 0);

        // Credits: a dark frame whose bright band scrolled between frames.
        let credits_prev = credits_frame(20, 64, 64, 0);
        let credits_cur = credits_frame(24, 64, 64, 33);
        let d = analyze_frame(&credits_cur, Some(&credits_prev), None);
        assert_eq!(d.visual, VisualKind::ScrollingCredits);
        assert!(d.dark_pct >= 65, "credits frame should be mostly dark, got {}", d.dark_pct);
        assert!(d.bright_pct >= 2 && d.bright_pct <= 28);
        assert!(d.motion_energy > 2);

        // An ad: a saturated bright scene that changed between frames.
        let ad_prev = Frame::solid([255, 60, 60, 255], 64, 64, 0);
        let ad_cur = Frame::solid([60, 200, 255, 255], 64, 64, 33);
        let e = analyze_frame(&ad_cur, Some(&ad_prev), None);
        assert_eq!(e.visual, VisualKind::CommercialAd);
        assert!(e.chroma_saturation > 125);
        assert!(e.mean_luma > 90);

        // Active audio is recorded on the analysis for the DRM rule.
        let tone = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![8_000; 960],
        };
        let f = analyze_frame(&black, None, Some(&tone));
        assert_eq!(f.visual, VisualKind::Black);
        assert!(f.audio_active);
        assert!(f.audio_rms_dbfs_tenths > AUDIO_GATE_DBFS_TENTHS);
    }

    #[test]
    fn playing_content_detection_finds_and_trims() {
        let prev = Frame::solid([0, 0, 0, 255], 96, 96, 0);
        // Letterboxed picture: black bars top and bottom, content in between.
        let mut cur = prev.clone();
        for y in 20..76 {
            for x in 8..88 {
                cur.set_pixel(x, y, [180, 60, 60, 255]);
            }
        }
        let (raw, cropped) = find_playing_content(&cur, &prev, 12, 1, 25, 0.1).unwrap();
        assert_eq!(raw, Rect::new(8, 20, 80, 56));
        // The box is already tight on the picture: the crop keeps it as-is.
        assert_eq!(cropped, Rect::new(8, 20, 80, 56));
        // Nothing moving: no detection.
        assert!(find_playing_content(&prev, &prev, 12, 1, 25, 0.1).is_none());
        // Motion that spilled into a mostly black row: the refinement trims it.
        let spilled_prev = Frame::solid([0, 0, 0, 255], 64, 64, 0);
        let mut spilled = spilled_prev.clone();
        for y in 10..40 {
            for x in 0..64 {
                spilled.set_pixel(x, y, [180, 60, 60, 255]);
            }
        }
        for x in [10, 20, 30, 40] {
            spilled.set_pixel(x, 50, [255, 255, 255, 255]);
        }
        let (raw2, cropped2) =
            find_playing_content(&spilled, &spilled_prev, 12, 1, 25, 0.1).unwrap();
        // The spilled motion pulls the raw box down to row 50, but the black
        // rows it drags along are trimmed, leaving exactly the 30 content rows.
        assert_eq!(raw2, Rect::new(0, 10, 64, 40));
        assert_eq!(cropped2, Rect::new(0, 10, 64, 30));
    }

    #[test]
    fn picture_stats_are_percentage_scaled() {
        let half = {
            let mut f = Frame::solid([0, 0, 0, 255], 16, 16, 0);
            for y in 0..8 {
                for x in 0..16 {
                    f.set_pixel(x, y, [255, 255, 255, 255]);
                }
            }
            f
        };
        let (mean, dark, bright, _chroma) = picture_stats(&half, 24, 180);
        assert_eq!(bright, 50);
        assert_eq!(dark, 50);
        assert_eq!(mean, 127);
        let empty = Frame { width: 0, height: 0, pts_ms: 0, bgra: vec![] };
        let (mean, dark, bright, chroma) = picture_stats(&empty, 24, 180);
        assert_eq!((mean, dark, bright, chroma), (0, 0, 0, 0));
    }

    #[test]
    fn activity_energy_gates_small_noise() {
        let base = Frame::solid([30, 30, 30, 255], 32, 32, 0);
        // A change below the threshold is ignored.
        let mut tiny = base.clone();
        tiny.set_pixel(16, 16, [34, 34, 34, 255]); // luma delta 4 < 12
        assert_eq!(activity_energy(&tiny, &base, 12, 1), 0);
        // A change at or above the threshold registers.
        let mut big = base.clone();
        big.set_pixel(16, 16, [200, 200, 200, 255]); // luma delta 170 >= 12
        assert!(activity_energy(&big, &base, 12, 1) > 0);
        // Raising the threshold past the change ignores it too.
        assert_eq!(activity_energy(&big, &base, 200, 1), 0);
    }

    #[test]
    fn configurable_frame_analysis_thresholds_govern_classification() {
        let mut cfg = FrameAnalysisConfig::default();

        // 1. Chroma/luma/motion thresholds govern bright-saturated commercial classification.
        let ad_prev = Frame::solid([255, 60, 60, 255], 64, 64, 0);
        let ad_cur = Frame::solid([60, 200, 255, 255], 64, 64, 33);
        assert_eq!(
            analyze_frame_with_config(&ad_cur, Some(&ad_prev), None, &cfg).visual,
            VisualKind::CommercialAd
        );
        cfg.ad_chroma_min = 250;
        assert_eq!(
            analyze_frame_with_config(&ad_cur, Some(&ad_prev), None, &cfg).visual,
            VisualKind::ActiveVideo,
            "raising ad_chroma_min above scene chroma must change classification"
        );
        cfg = FrameAnalysisConfig::default();
        cfg.ad_luma_min = 240;
        assert_eq!(
            analyze_frame_with_config(&ad_cur, Some(&ad_prev), None, &cfg).visual,
            VisualKind::ActiveVideo,
            "raising ad_luma_min above scene luma must change classification"
        );

        // 2. Black, dark, bright, and audio gate thresholds are honored.
        let dim = Frame::solid([20, 20, 20, 255], 32, 32, 0);
        assert_eq!(
            analyze_frame_with_config(&dim, None, None, &FrameAnalysisConfig::default()).visual,
            VisualKind::ActiveVideo
        );
        let mut black_cfg = FrameAnalysisConfig::default();
        black_cfg.black_luma_max = 25;
        assert_eq!(
            analyze_frame_with_config(&dim, None, None, &black_cfg).visual,
            VisualKind::Black
        );

        let tone = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![600; 960], // ~ -34.7 dBFS
        };
        let mut gate_cfg = FrameAnalysisConfig::default();
        assert!(analyze_frame_with_config(&dim, None, Some(&tone), &gate_cfg).audio_active);
        gate_cfg.audio_gate_dbfs_tenths = -200; // -20.0 dBFS
        assert!(!analyze_frame_with_config(&dim, None, Some(&tone), &gate_cfg).audio_active);

        // 3. Dark, grayscale, and low-saturation predicates honor configured bounds.
        let muted = Frame::solid([100, 120, 130, 255], 32, 32, 0); // chroma = 30
        let an_muted = analyze_frame_with_config(&muted, None, None, &FrameAnalysisConfig::default());
        assert!(an_muted.is_low_saturation(&FrameAnalysisConfig::default()));
        assert!(!an_muted.is_grayscale(&FrameAnalysisConfig::default()));
        let mut tight_sat = FrameAnalysisConfig::default();
        tight_sat.low_sat_chroma_max = 20;
        assert!(!an_muted.is_low_saturation(&tight_sat));
    }
}