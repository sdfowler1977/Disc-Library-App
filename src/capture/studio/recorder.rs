//! The recording host: an Studio session driven against real hardware.
//!
//! The session itself is pure: it renders the active scene from the
//! registered sources and schedules packets to its sinks. This module
//! supplies the hardware half - a live display grab, the system audio
//! loopback, the recording file and the streaming connection - and owns the
//! worker thread that runs the loop until the product stops it.
//!
//! Everything the studio records is the composited canvas: the layers, the
//! filters, the camera and microphone effects and the shared upscale all run
//! before a frame leaves here, so the recording and the stream carry the
//! same picture.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use disc_os_ffi::capture_devices::{self as devices, CaptureRect};

use super::super::analysis::{
    analyze_frame_with_config, AudioChunk, FrameAnalysis, FrameAnalysisConfig, VisualKind,
};
#[cfg(test)]
use super::super::analysis::analyze_frame;
use super::super::config::{EngineSettings, GuidedInput};
use super::guidance;
use super::super::frame::{Frame, R};
use super::encoder::{Packet, PacketSink};
#[cfg(windows)]
use super::encoder::PacketKind;
#[cfg(windows)]
use disc_os_ffi::encode_settings::{
    cfr_frame_duration_hns, cfr_frame_timestamp_hns, AudioTrackSettings, EncodePixelFormat,
    VideoEncodeSettings,
};
use super::scene::{Layer, SourceSpec};
use super::sources::{ColorSource, FrameSource, SourceKind, SourceRegistry};
use super::sources::application_audio::{self, ApplicationFrame, ApplicationSources};
use disc_library::studio_audio_mixer::{
    application_inputs, compute_group_sync_delays, PanLaw, SourceBalanceSyncConfig,
    SourceBalanceSyncProcessor,
};
use super::stream::{
    Endpoint, RistStreamSink, RtmpAudioMode, RtmpStreamMetadata, RtmpStreamSink, RtmpVideoCodec,
    SrtStreamSink, StreamTracks,
};
use super::StudioSession;
use crate::live_chapter_markers;
use crate::recording_pause::{PauseController, PauseState, PauseStatus};
use crate::replay_buffer::{ReplayBuffer, ReplayPacket, PacketKind as ReplayKind};
use disc_library::render_delay_filter::RenderDelayControl;
use disc_library::source_scroll_filter::ScrollControl;

/// Independent streaming encoder configuration resolved from the `stream.*`
/// keys in `SettingsRegistry`, completely decoupled from local recording
/// (`output.*`) settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StreamEncoderSettings {
    pub video_encoder: String,
    pub video_encoder_explicit: bool,
    pub rate_control: String,
    pub rate_control_explicit: bool,
    pub video_bitrate_kbps: u32,
    pub video_bitrate_explicit: bool,
    pub video_max_bitrate_kbps: Option<u32>,
    pub video_max_bitrate_explicit: bool,
    pub audio_bitrate_kbps: u32,
    pub audio_bitrate_explicit: bool,
    pub keyframe_interval_sec: u32,
    pub keyframe_interval_explicit: bool,
}

impl Default for StreamEncoderSettings {
    fn default() -> Self {
        Self {
            video_encoder: "h264".into(),
            video_encoder_explicit: false,
            rate_control: "cbr".into(),
            rate_control_explicit: false,
            video_bitrate_kbps: 6_000,
            video_bitrate_explicit: false,
            video_max_bitrate_kbps: None,
            video_max_bitrate_explicit: false,
            audio_bitrate_kbps: 160,
            audio_bitrate_explicit: false,
            keyframe_interval_sec: 2,
            keyframe_interval_explicit: false,
        }
    }
}

impl StreamEncoderSettings {
    pub(crate) fn from_registry(reg: &disc_library::settings_registry::SettingsRegistry) -> Self {
        use disc_library::settings_registry::Origin;
        let is_explicit = |key: &str| -> bool {
            reg.get_with_origin(key).is_ok_and(|(_, o)| {
                matches!(
                    o,
                    Origin::Profile | Origin::UserOverride | Origin::CliOrServeSession
                )
            })
        };
        let video_encoder = reg
            .get_text("stream.video_encoder")
            .unwrap_or_else(|_| "h264".into())
            .trim()
            .to_ascii_lowercase();
        let rate_control = reg
            .get_text("stream.rate_control")
            .unwrap_or_else(|_| "cbr".into())
            .trim()
            .to_ascii_lowercase();
        let video_bitrate_kbps = reg
            .get_int("stream.video_bitrate_kbps")
            .ok()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(6_000);
        let video_max_bitrate_kbps = reg
            .get_int("stream.video_max_bitrate_kbps")
            .ok()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0);
        let audio_bitrate_kbps = reg
            .get_int("stream.audio_bitrate_kbps")
            .ok()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(160);
        let keyframe_interval_sec = reg
            .get_int("stream.keyframe_interval_sec")
            .ok()
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(2);
        Self {
            video_encoder: if video_encoder.is_empty() {
                "h264".into()
            } else {
                video_encoder
            },
            video_encoder_explicit: is_explicit("stream.video_encoder"),
            rate_control: if rate_control.is_empty() {
                "cbr".into()
            } else {
                rate_control
            },
            rate_control_explicit: is_explicit("stream.rate_control"),
            video_bitrate_kbps,
            video_bitrate_explicit: is_explicit("stream.video_bitrate_kbps"),
            video_max_bitrate_kbps,
            video_max_bitrate_explicit: is_explicit("stream.video_max_bitrate_kbps"),
            audio_bitrate_kbps,
            audio_bitrate_explicit: is_explicit("stream.audio_bitrate_kbps"),
            keyframe_interval_sec,
            keyframe_interval_explicit: is_explicit("stream.keyframe_interval_sec"),
        }
    }

    pub(crate) fn from_registry_opt(
        reg: Option<&disc_library::settings_registry::SettingsRegistry>,
    ) -> Self {
        reg.map(Self::from_registry).unwrap_or_default()
    }

    pub(crate) fn from_runtime_settings() -> Self {
        crate::engine_cli::runtime_settings()
            .ok()
            .map(|r| Self::from_registry(&r))
            .unwrap_or_default()
    }

    pub(crate) fn effective_max_bitrate_kbps(&self, bitrate_kbps: u32) -> Option<u32> {
        let safe_br = bitrate_kbps.max(1);
        match self.rate_control.as_str() {
            "cbr" => Some(self.video_max_bitrate_kbps.unwrap_or(safe_br).max(safe_br)),
            _ => self.video_max_bitrate_kbps.map(|m| m.max(safe_br)),
        }
    }

    pub(crate) fn h264_rate_control_mode(rate_control: &str) -> crate::media_pipeline::h264::RateControlMode {
        use crate::media_pipeline::h264::RateControlMode;
        match rate_control.trim().to_ascii_lowercase().as_str() {
            "cbr" => RateControlMode::Cbr,
            "cqp" => RateControlMode::Cqp { qp: 22 },
            "crf" => RateControlMode::Crf { crf: 21 },
            "lossless" => RateControlMode::Lossless,
            // "vbr", "abr", or default
            _ => RateControlMode::Vbr,
        }
    }
}

/// Measured audio/video capture telemetry exported from each rendered studio
/// frame into both live playbook trigger evaluation and automatic scene rules.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveCaptureMetrics {
    pub pts_ms: u64,
    pub visual: &'static str,
    pub mean_luma: u8,
    pub motion_energy: u32,
    pub chroma_saturation: u32,
    pub dark_pct: u32,
    pub bright_pct: u32,
    pub audio_active: bool,
    pub audio_rms_dbfs_tenths: i32,
    pub audio_level: f64,
    pub lufs_momentary: f64,
    pub idle_ms: u64,
    pub scope_luma: Vec<f32>,
    pub scope_chroma: Vec<f32>,
    pub scope_audio: Vec<f32>,
}

impl LiveCaptureMetrics {
    /// Convert a measured [`FrameAnalysis`] sample (plus optional raw frame and
    /// audio chunk for 64-column signal scope readouts) into live telemetry.
    pub fn from_analysis(pts_ms: u64, analysis: &FrameAnalysis, idle_ms: u64) -> Self {
        Self::from_analysis_and_signal(pts_ms, analysis, idle_ms, None, None)
    }

    pub fn from_analysis_and_signal(
        pts_ms: u64,
        analysis: &FrameAnalysis,
        idle_ms: u64,
        frame: Option<&Frame>,
        audio: Option<&AudioChunk>,
    ) -> Self {
        let visual = match analysis.visual {
            VisualKind::Black => "black",
            VisualKind::Static => "static",
            VisualKind::ActiveVideo => "active_video",
            VisualKind::ScrollingCredits => "scrolling_credits",
            VisualKind::CommercialAd => "commercial_ad",
        };
        let audio_level = if analysis.audio_rms_dbfs_tenths <= -2000 {
            0.0
        } else {
            10.0_f64
                .powf(f64::from(analysis.audio_rms_dbfs_tenths) / 200.0)
                .clamp(0.0, 1.0)
        };
        let (scope_luma, scope_chroma) = frame.map(measure_frame_scope_columns).unwrap_or_default();
        let scope_audio = audio.map(measure_audio_scope_columns).unwrap_or_default();
        let lufs_momentary = audio.map(measure_k_weighted_lufs).unwrap_or(-70.0);
        Self {
            pts_ms,
            visual,
            mean_luma: analysis.mean_luma,
            motion_energy: analysis.motion_energy,
            chroma_saturation: analysis.chroma_saturation,
            dark_pct: analysis.dark_pct,
            bright_pct: analysis.bright_pct,
            audio_active: analysis.audio_active,
            audio_rms_dbfs_tenths: analysis.audio_rms_dbfs_tenths,
            audio_level,
            lufs_momentary,
            idle_ms,
            scope_luma,
            scope_chroma,
            scope_audio,
        }
    }

    /// Project this telemetry sample into a [`disc_library::hotkey_macros::SceneObservation`]
    /// for automatic scene-rule evaluation.
    pub fn to_observation(
        &self,
        window_title: &str,
        window_process: &str,
        time_of_day_ms: u64,
    ) -> disc_library::hotkey_macros::SceneObservation {
        disc_library::hotkey_macros::SceneObservation {
            now_ms: self.pts_ms,
            window_title: window_title.to_owned(),
            window_process: window_process.to_owned(),
            audio_level: self.audio_level,
            idle_ms: self.idle_ms,
            time_of_day_ms,
        }
    }
}

fn measure_frame_scope_columns(frame: &Frame) -> (Vec<f32>, Vec<f32>) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || frame.bgra.len() < w * h * 4 {
        return (Vec::new(), Vec::new());
    }
    let cols = 64usize;
    let mut luma = vec![0.0f32; cols];
    let mut chroma = vec![0.0f32; cols];
    let row_step = (h / 32).max(1);
    for col in 0..cols {
        let x0 = col * w / cols;
        let x1 = ((col + 1) * w / cols).max(x0 + 1).min(w);
        let mut l_sum = 0.0f64;
        let mut c_sum = 0.0f64;
        let mut n = 0u64;
        let mut y = 0usize;
        while y < h {
            for x in x0..x1 {
                let p = (y * w + x) * 4;
                let b = f64::from(frame.bgra[p]);
                let g = f64::from(frame.bgra[p + 1]);
                let r = f64::from(frame.bgra[p + 2]);
                let y_val = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0;
                let mx = r.max(g).max(b);
                let mn = r.min(g).min(b);
                let sat = (mx - mn) / 255.0;
                l_sum += y_val;
                c_sum += sat;
                n += 1;
            }
            y += row_step;
        }
        if n > 0 {
            luma[col] = (l_sum / n as f64).clamp(0.0, 1.0) as f32;
            chroma[col] = (c_sum / n as f64).clamp(0.0, 1.0) as f32;
        }
    }
    (luma, chroma)
}

fn measure_audio_scope_columns(audio: &AudioChunk) -> Vec<f32> {
    if audio.samples.is_empty() {
        return Vec::new();
    }
    let cols = 64usize;
    let mut out = vec![0.0f32; cols];
    let len = audio.samples.len();
    for col in 0..cols {
        let s0 = col * len / cols;
        let s1 = ((col + 1) * len / cols).max(s0 + 1).min(len);
        let mut peak = 0.0f32;
        for &s in &audio.samples[s0..s1] {
            let amp = (f32::from(s.unsigned_abs()) / 32768.0).min(1.0);
            if amp > peak {
                peak = amp;
            }
        }
        out[col] = peak;
    }
    out
}

/// A chapter or commercial boundary marker logged during live capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureChapterMarker {
    pub pts_ms: u64,
    pub label: String,
    pub kind: String,
}

/// One timestamped multi-track 48 kHz stereo PCM audio bundle captured
/// from the live studio audio mixer (`mix_scene_audio`).
#[derive(Clone, Debug)]
pub struct LiveProgramAudioFrame {
    pub pts_ms: u64,
    pub sample_rate: u32,
    pub channels: u16,
    /// Ordered stereo 48 kHz i16 PCM buses:
    /// - Track 0: Program Mix (post-DSP master bus)
    /// - Track 1: Microphone / Aux 1 isolated bus
    /// - Track 2: VOD Clean / stream-override bus
    /// - Track 3: Desktop / loopback isolated bus
    /// - Track 4+: Per-scene isolated source audio buses
    /// With application inputs the buses are stream mix, microphone,
    /// then each configured application in order. Private buses are empty.
    pub tracks: Vec<Vec<i16>>,
}

pub const DEFAULT_AD_SKIP_ENTER_FRAMES: u64 =
    super::super::config::DEFAULT_AD_SKIP_ENTER_FRAMES;
pub const DEFAULT_AD_SKIP_RESUME_FRAMES: u64 =
    super::super::config::DEFAULT_AD_SKIP_RESUME_FRAMES;

/// Runtime debounce counts for live commercial ad-skip and chapter boundary tracking.
/// Any positive frame count is accepted with no upper ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdSkipDebounceConfig {
    /// Consecutive `CommercialAd` frames required before entering an ad break.
    pub enter_frames: u64,
    /// Consecutive `ActiveVideo` frames required before exiting an ad break.
    pub resume_frames: u64,
}

impl Default for AdSkipDebounceConfig {
    fn default() -> Self {
        Self {
            enter_frames: DEFAULT_AD_SKIP_ENTER_FRAMES,
            resume_frames: DEFAULT_AD_SKIP_RESUME_FRAMES,
        }
    }
}

impl AdSkipDebounceConfig {
    pub fn new(enter_frames: u64, resume_frames: u64) -> Self {
        Self {
            enter_frames: enter_frames.max(1),
            resume_frames: resume_frames.max(1),
        }
    }

    fn parse_top_layer(cli_key: &str, env_key: &str) -> Option<u64> {
        if let Some((_, raw)) = crate::overrides::get_cli_override(cli_key) {
            if let Ok(n) = raw.trim().parse::<u64>() {
                if n >= 1 {
                    return Some(n);
                }
            }
        }
        if let Ok(raw) = std::env::var(env_key) {
            if let Ok(n) = raw.trim().parse::<u64>() {
                if n >= 1 {
                    return Some(n);
                }
            }
        }
        None
    }

    /// Resolve effective live ad-skip debounce counts across built-in defaults,
    /// persisted `studio.json` settings, CLI/environment overrides, and explicit
    /// per-session `StudioSettings` values.
    pub fn resolve(
        settings: &super::super::config::StudioSettings,
        registry: Option<&disc_library::settings_registry::SettingsRegistry>,
    ) -> Self {
        let mut enter = registry
            .and_then(|r| r.get_int("capture.ad_skip_enter_frames").ok())
            .and_then(|v| u64::try_from(v).ok())
            .filter(|&n| n >= 1)
            .unwrap_or(DEFAULT_AD_SKIP_ENTER_FRAMES);
        let mut resume = registry
            .and_then(|r| r.get_int("capture.ad_skip_resume_frames").ok())
            .and_then(|v| u64::try_from(v).ok())
            .filter(|&n| n >= 1)
            .unwrap_or(DEFAULT_AD_SKIP_RESUME_FRAMES);

        if let Some(n) =
            Self::parse_top_layer("capture_ad_skip_enter_frames", "DISC_CAPTURE_AD_SKIP_ENTER_FRAMES")
        {
            enter = n;
        }
        if let Some(n) =
            Self::parse_top_layer("capture_ad_skip_resume_frames", "DISC_CAPTURE_AD_SKIP_RESUME_FRAMES")
        {
            resume = n;
        }

        if settings.ad_skip_enter_frames_explicit && settings.ad_skip_enter_frames >= 1 {
            enter = settings.ad_skip_enter_frames;
        }
        if settings.ad_skip_resume_frames_explicit && settings.ad_skip_resume_frames >= 1 {
            resume = settings.ad_skip_resume_frames;
        }
        Self::new(enter, resume)
    }
}

/// Pure debounced commercial ad-skip and chapter boundary state machine used by
/// the live Studio recorder loop. Connects live classification to the broader
/// offline `ad_breaks::analysis` cues (audio level/7-band Haar spectrum, 4-corner
/// logo loss, histogram scene cuts, and black/silence separators) alongside live
/// dark, grayscale, low-saturation, static slate, and bright-saturated cues.
#[derive(Clone, Debug)]
pub struct LiveAdSkipTracker {
    config: AdSkipDebounceConfig,
    analysis_config: FrameAnalysisConfig,
    offline_thresholds: crate::ad_breaks::Thresholds,
    auto_skip_ads: bool,
    auto_chapter_markers: bool,
    ad_streak: u64,
    content_streak: u64,
    in_ad_break: bool,
    ads_skipped_frames: u64,
    last_visual_kind: Option<VisualKind>,
    prog_audio_count: u64,
    prog_audio_db_sum: i64,
    prog_audio_bands_sum: [u64; crate::ad_breaks::analysis::BANDS],
    prog_logo_frames: u32,
    prog_corner_counts: [[u32; 64]; 4],
    prev_histogram: Option<Vec<u32>>,
    recent_scene_cuts: std::collections::VecDeque<bool>,
    sep_black_ms: Option<u64>,
    sep_silence_ms: Option<u64>,
    last_score: u32,
    last_cues: Vec<&'static str>,
}

impl LiveAdSkipTracker {
    pub fn new(
        config: AdSkipDebounceConfig,
        auto_skip_ads: bool,
        auto_chapter_markers: bool,
    ) -> Self {
        Self::with_thresholds(
            config,
            FrameAnalysisConfig::default(),
            crate::ad_breaks::Thresholds::default(),
            auto_skip_ads,
            auto_chapter_markers,
        )
    }

    pub fn with_thresholds(
        config: AdSkipDebounceConfig,
        analysis_config: FrameAnalysisConfig,
        offline_thresholds: crate::ad_breaks::Thresholds,
        auto_skip_ads: bool,
        auto_chapter_markers: bool,
    ) -> Self {
        Self {
            config: AdSkipDebounceConfig::new(config.enter_frames, config.resume_frames),
            analysis_config,
            offline_thresholds,
            auto_skip_ads,
            auto_chapter_markers,
            ad_streak: 0,
            content_streak: 0,
            in_ad_break: false,
            ads_skipped_frames: 0,
            last_visual_kind: None,
            prog_audio_count: 0,
            prog_audio_db_sum: 0,
            prog_audio_bands_sum: [0; crate::ad_breaks::analysis::BANDS],
            prog_logo_frames: 0,
            prog_corner_counts: [[0; 64]; 4],
            prev_histogram: None,
            recent_scene_cuts: std::collections::VecDeque::new(),
            sep_black_ms: None,
            sep_silence_ms: None,
            last_score: 0,
            last_cues: Vec::new(),
        }
    }

    pub fn config(&self) -> AdSkipDebounceConfig {
        self.config
    }

    pub fn set_config(&mut self, config: AdSkipDebounceConfig) {
        self.config = AdSkipDebounceConfig::new(config.enter_frames, config.resume_frames);
    }

    pub fn analysis_config(&self) -> FrameAnalysisConfig {
        self.analysis_config
    }

    pub fn set_analysis_config(&mut self, analysis_config: FrameAnalysisConfig) {
        self.analysis_config = analysis_config;
    }

    pub fn set_offline_thresholds(&mut self, offline_thresholds: crate::ad_breaks::Thresholds) {
        self.offline_thresholds = offline_thresholds;
    }

    pub fn in_ad_break(&self) -> bool {
        self.in_ad_break
    }

    pub fn ads_skipped_frames(&self) -> u64 {
        self.ads_skipped_frames
    }

    pub fn last_score(&self) -> u32 {
        self.last_score
    }

    pub fn last_cues(&self) -> &[&'static str] {
        &self.last_cues
    }

    /// Classify one live frame by combining configurable `FrameAnalysisConfig`
    /// measurements with the offline `ad_breaks::analysis` cues (7-band Haar
    /// audio level/spectrum shift, 4-corner station-bug logo loss, histogram
    /// scene changes, and black/silence separators) plus dark, grayscale,
    /// low-saturation, and static-slate ad detection.
    pub fn classify_frame(
        &mut self,
        frame: &Frame,
        prev: Option<&Frame>,
        audio: Option<&AudioChunk>,
        pts_ms: u64,
    ) -> FrameAnalysis {
        let mut analysis = analyze_frame_with_config(frame, prev, audio, &self.analysis_config);
        let pic = crate::ad_breaks::analysis::picture_from_bgra(
            &frame.bgra,
            frame.width as usize,
            frame.height as usize,
        );
        let vis = crate::ad_breaks::analysis::picture_features(&pic, &self.offline_thresholds);
        let sound = audio.filter(|a| !a.samples.is_empty()).map(|a| {
            crate::ad_breaks::analysis::sound_i16(&a.samples, usize::from(a.channels.max(1)))
        });

        let scene_cut = self.prev_histogram.as_ref().is_some_and(|prev_hist| {
            crate::ad_breaks::analysis::picture_histogram_distance(prev_hist, &vis.histogram)
                >= self.offline_thresholds.scene_percent
        });
        self.prev_histogram = Some(vis.histogram);

        let is_black = analysis.visual == VisualKind::Black || vis.black;
        if let Some(a) = sound {
            if a.db <= self.offline_thresholds.silence_db {
                self.sep_silence_ms = Some(pts_ms);
            }
        }
        if is_black {
            self.sep_black_ms = Some(pts_ms);
            analysis.visual = VisualKind::Black;
            self.last_score = 0;
            self.last_cues.clear();
            return analysis;
        }
        if analysis.visual == VisualKind::ScrollingCredits {
            self.last_score = 0;
            self.last_cues.clear();
            return analysis;
        }

        if self.recent_scene_cuts.len() >= 90 {
            self.recent_scene_cuts.pop_front();
        }
        self.recent_scene_cuts.push_back(scene_cut);

        let sep_active = |sep: Option<u64>| {
            sep.is_some_and(|t| {
                self.in_ad_break || self.ad_streak > 0 || pts_ms.saturating_sub(t) <= 2_000
            })
        };

        let mut score = 0u32;
        let mut cues: Vec<&'static str> = Vec::new();
        let mut changed = false;

        if sep_active(self.sep_black_ms) {
            score += 20;
            cues.push("black");
        }
        if sep_active(self.sep_silence_ms) {
            score += 20;
            cues.push("silence");
        }
        if analysis.visual == VisualKind::CommercialAd {
            score = score.max(self.offline_thresholds.score);
            cues.push("bright_saturated");
            changed = true;
        }

        let baseline_audio = (self.prog_audio_count >= 2).then(|| {
            crate::ad_breaks::analysis::Audio {
                db: (self.prog_audio_db_sum / self.prog_audio_count as i64) as i32,
                bands: self
                    .prog_audio_bands_sum
                    .map(|sum| (sum / self.prog_audio_count) as u8),
            }
        });

        if let Some(a) = sound {
            if a.db > self.offline_thresholds.silence_db {
                let mut level_jump = false;
                if let Some(base) = baseline_audio {
                    let (level_diff, spec_diff) =
                        crate::ad_breaks::analysis::difference(base, a);
                    if level_diff >= self.offline_thresholds.level_db {
                        score += 25;
                        cues.push("audio_level");
                        changed = true;
                        level_jump = true;
                    }
                    if spec_diff >= self.offline_thresholds.spectrum_percent {
                        score += 25;
                        cues.push("audio_spectrum");
                        changed = true;
                    }
                }
                if analysis.is_loud_audio(&self.analysis_config) {
                    if level_jump {
                        score += 20;
                        cues.push("audio_loud");
                        changed = true;
                    } else if baseline_audio.is_none() {
                        score += 25;
                        cues.push("audio_loud");
                        changed = true;
                    }
                }
            }
        }

        if self.prog_logo_frames >= 3 {
            let mut logo_lost = false;
            for corner in 0..4 {
                let mut stable_mask = 0u64;
                for bit in 0..64 {
                    if self.prog_corner_counts[corner][bit] * 5 >= self.prog_logo_frames * 4 {
                        stable_mask |= 1u64 << bit;
                    }
                }
                if stable_mask.count_ones() >= 4 {
                    let seen = u64::from((vis.corners[corner] & stable_mask).count_ones());
                    let possible = u64::from(stable_mask.count_ones());
                    if (possible - seen) * 100
                        >= possible * u64::from(self.offline_thresholds.logo_percent)
                    {
                        logo_lost = true;
                        break;
                    }
                }
            }
            if logo_lost {
                score += 45;
                cues.push("logo_loss");
                changed = true;
            }
        }

        let recent_cuts = self.recent_scene_cuts.iter().filter(|&&c| c).count();
        if recent_cuts >= 3 {
            score += 20;
            cues.push("scene");
            changed = true;
        } else if scene_cut {
            score += 15;
            cues.push("scene_cut");
        }

        let is_dark = analysis.is_dark_scene(&self.analysis_config);
        let is_gray = analysis.is_grayscale(&self.analysis_config);
        let is_low_sat = analysis.is_low_saturation(&self.analysis_config);
        let is_static_slate =
            prev.is_some() && analysis.motion_energy <= self.analysis_config.static_motion_max;
        if changed && (is_dark || is_gray || is_low_sat || is_static_slate) {
            score += 20;
            if is_dark {
                cues.push("dark");
            }
            if is_gray {
                cues.push("grayscale");
            }
            if is_low_sat {
                cues.push("low_saturation");
            }
            if is_static_slate {
                cues.push("static_slate");
            }
        }

        if changed && score >= self.offline_thresholds.score {
            analysis.visual = VisualKind::CommercialAd;
        } else if !self.in_ad_break
            && self.ad_streak == 0
            && analysis.visual == VisualKind::ActiveVideo
        {
            // Update rolling program baseline only on confident non-ad program frames.
            if let Some(a) = sound {
                if a.db > self.offline_thresholds.silence_db {
                    if self.prog_audio_count >= 300 {
                        self.prog_audio_count /= 2;
                        self.prog_audio_db_sum /= 2;
                        for b in &mut self.prog_audio_bands_sum {
                            *b /= 2;
                        }
                    }
                    self.prog_audio_count += 1;
                    self.prog_audio_db_sum += i64::from(a.db);
                    for (sum, band) in self.prog_audio_bands_sum.iter_mut().zip(a.bands) {
                        *sum += u64::from(band);
                    }
                }
            }
            if self.prog_logo_frames >= 300 {
                self.prog_logo_frames /= 2;
                for corner in &mut self.prog_corner_counts {
                    for count in corner.iter_mut() {
                        *count /= 2;
                    }
                }
            }
            self.prog_logo_frames += 1;
            for corner in 0..4 {
                let mask = vis.corners[corner];
                for bit in 0..64 {
                    if (mask >> bit) & 1 != 0 {
                        self.prog_corner_counts[corner][bit] += 1;
                    }
                }
            }
        }

        self.last_score = score.min(100);
        self.last_cues = cues;
        analysis
    }

    /// Analyze a live capture frame with offline cues + configurable thresholds
    /// and advance the debounced ad-skip & chapter-marker state machine.
    pub fn observe_frame(
        &mut self,
        frame: &Frame,
        prev: Option<&Frame>,
        audio: Option<&AudioChunk>,
        pts_ms: u64,
        chapter_markers: &mut Vec<CaptureChapterMarker>,
    ) -> (FrameAnalysis, Option<bool>) {
        let analysis = self.classify_frame(frame, prev, audio, pts_ms);
        let gate = self.observe(analysis.visual, pts_ms, chapter_markers);
        if gate == Some(false) {
            self.sep_black_ms = None;
            self.sep_silence_ms = None;
            self.recent_scene_cuts.clear();
        }
        (analysis, gate)
    }

    /// Observe one analyzed frame and return `Some(true)` when ad-skip gating
    /// turns on, `Some(false)` when ad-skip gating turns off, or `None` when
    /// the gate state is unchanged.
    pub fn observe(
        &mut self,
        visual: VisualKind,
        pts_ms: u64,
        chapter_markers: &mut Vec<CaptureChapterMarker>,
    ) -> Option<bool> {
        let mut gate_change = None;
        match visual {
            VisualKind::CommercialAd => {
                self.ad_streak = self.ad_streak.saturating_add(1);
                self.content_streak = 0;
                if !self.in_ad_break && self.ad_streak >= self.config.enter_frames {
                    self.in_ad_break = true;
                    if self.auto_skip_ads {
                        gate_change = Some(true);
                    }
                    if self.auto_chapter_markers {
                        chapter_markers.push(CaptureChapterMarker {
                            pts_ms,
                            label: if self.auto_skip_ads {
                                "Commercial Break (Auto-Skipped)".into()
                            } else {
                                "Commercial Break Detected".into()
                            },
                            kind: "commercial_start".into(),
                        });
                    }
                }
            }
            VisualKind::ActiveVideo => {
                self.content_streak = self.content_streak.saturating_add(1);
                self.ad_streak = 0;
                if self.in_ad_break && self.content_streak >= self.config.resume_frames {
                    self.in_ad_break = false;
                    gate_change = Some(false);
                    if self.auto_chapter_markers {
                        chapter_markers.push(CaptureChapterMarker {
                            pts_ms,
                            label: "Program Resumed".into(),
                            kind: "program_resume".into(),
                        });
                    }
                } else if self.auto_chapter_markers
                    && self.last_visual_kind == Some(VisualKind::Black)
                    && pts_ms > 3_000
                    && chapter_markers
                        .last()
                        .is_none_or(|m| pts_ms.saturating_sub(m.pts_ms) >= 15_000)
                {
                    let idx = chapter_markers.len() + 1;
                    chapter_markers.push(CaptureChapterMarker {
                        pts_ms,
                        label: format!("Chapter {idx}"),
                        kind: "black_transition".into(),
                    });
                }
            }
            VisualKind::Black | VisualKind::Static | VisualKind::ScrollingCredits => {
                self.ad_streak = 0;
                self.content_streak = 0;
            }
        }
        if self.in_ad_break && self.auto_skip_ads {
            self.ads_skipped_frames = self.ads_skipped_frames.saturating_add(1);
        }
        self.last_visual_kind = Some(visual);
        gate_change
    }
}

#[derive(Default)]
pub struct LiveCaptureControl {
    program_recorders: usize,
    program_producers: usize,
    pub recording_labels: Vec<String>,
    listeners: Vec<std::sync::Weak<SceneMailbox>>,
    pub transition_error: Option<String>,
    pub tracks: std::collections::BTreeMap<u64, (bool, f64)>,
    pub solo_tracks: std::collections::BTreeSet<u64>,
    pub track_balance: std::collections::BTreeMap<u64, SourceBalanceSyncConfig>,
    pub track_levels: std::collections::BTreeMap<u64, (f32, f32)>,
    /// The input and output loudness readings of every source that runs the
    /// live loudness filter, keyed by the track the source feeds. The input
    /// and output loudness meters read these.
    pub loudness_meters: std::collections::BTreeMap<u64, crate::planner::LiveLoudnessReading>,
    pub source_filters: Option<Arc<SourceFilters>>,
    pub latest_program_frame: Option<Arc<Frame>>,
    program_policy: Option<Arc<crate::private_data_redaction::Policy>>,
    pub latest_program_audio: std::collections::VecDeque<LiveProgramAudioFrame>,
    pub latest_monitor_audio: std::collections::VecDeque<LiveProgramAudioFrame>,
    pub latest_metrics: Option<LiveCaptureMetrics>,
    pub auto_switcher: Option<(disc_library::hotkey_macros::SceneSwitcher,
        fn(&super::scene::Scene, &str) -> R<super::PreparedTransition>)>,
    pub selected_transition: String,
    pub automatic_job: std::sync::Weak<()>,
    pub pending_scene_switches: Vec<disc_library::hotkey_macros::SceneSwitch>,
    pub chapter_markers: Vec<CaptureChapterMarker>,
    pub ads_skipped_frames: u64,
    pub ad_skip_debounce: Option<AdSkipDebounceConfig>,
    pub ad_skip_analysis: Option<FrameAnalysisConfig>,
    pub ad_skip_offline_thresholds: Option<crate::ad_breaks::Thresholds>,
    pub window_title: String,
    pub window_process: String,
    pub camera: super::program_camera::Camera,
    pub replay_error: Option<String>,
    pub replay_dropped_packets: u64,
    pub replay_taps: Vec<disc_library::capture_tray_replay::ReplayTapChannel>,
}

pub(crate) fn forward_replay_packet(
    control: Option<&Arc<Mutex<LiveCaptureControl>>>,
    packet: &ReplayPacket,
) {
    let Some(control) = control else {
        return;
    };
    if let Ok(mut guard) = control.lock() {
        if guard.replay_taps.is_empty() {
            return;
        }
        guard
            .replay_taps
            .retain(|tap| tap.push_packet(packet.clone()));
    }
}

pub(crate) fn forward_frame_observation(
    control: Option<&Arc<Mutex<LiveCaptureControl>>>,
    obs: disc_library::capture_tray_replay::FrameObservation,
) {
    let Some(control) = control else {
        return;
    };
    if let Ok(mut guard) = control.lock() {
        if guard.replay_taps.is_empty() {
            return;
        }
        guard.replay_taps.retain(|tap| tap.push_observation(obs));
    }
}

/// Map a 1-based Studio secondary audio track ID (`2..=N`) to its 0-based
/// `ReplayKind::AudioAux(idx)` identifier without capping above 6 tracks:
/// - Studio Track 2 (Mic / Aux 1) -> `AudioAux(1)`
/// - Studio Track 3 (Desktop / Loopback) -> `AudioAux(3)`
/// - Studio Track `tid >= 4` (Scene Sources 1..=N) -> `AudioAux(tid as u32)`
///
/// (`AudioAux(2)` is reserved for the dedicated VOD Clean / stream-override bus.)
fn replay_aux_kind_for_studio_track(track_id: u64) -> Option<ReplayKind> {
    match track_id {
        2 => Some(ReplayKind::AudioAux(1)),
        3 => Some(ReplayKind::AudioAux(3)),
        tid if tid >= 4 => u32::try_from(tid).ok().map(ReplayKind::AudioAux),
        _ => None,
    }
}

// The stream can select a single source while the archive contains the
// whole mix minus its excluded source. Use the same aligned archive as the
// recording, even during the final drain. Never fill a delay gap with the
// selected stream.
fn replay_archive_bytes(
    dsp: &AudioMixDspConfig,
    tracks: &std::collections::BTreeMap<u64, AudioChunk>,
    stream: Option<&[u8]>,
) -> Option<Vec<u8>> {
    if dsp.vod_track_enabled {
        tracks.get(&dsp.vod_track_index).map(super::encoder::audio_packet_bytes)
    } else {
        stream.map(<[u8]>::to_vec)
    }
}

/// Collect all auxiliary replay audio packets for one live capture tick so
/// every enabled isolated track (Mic, VOD Clean, Desktop, and all active or
/// configured scene source tracks `4..=N`, uncapped) flows into both the
/// shared `ReplayBuffer` and every live `ReplayTapChannel`.
fn collect_live_replay_aux_packets(
    isolated_mic: Option<&AudioChunk>,
    isolated_desktop: Option<&AudioChunk>,
    isolated_sources: &[(u64, AudioChunk)],
    aligned_extra_tracks: &std::collections::BTreeMap<u64, AudioChunk>,
    aligned_track_ids: &std::collections::BTreeSet<u64>,
    vod_replay_bytes: Option<&[u8]>,
    audio_dsp: &AudioMixDspConfig,
    replay_audio_pts: u64,
) -> Vec<ReplayPacket> {
    let track_enabled = |id: u64| -> bool {
        audio_dsp
            .enabled_tracks
            .as_ref()
            .map_or(true, |set| set.contains(&id))
    };
    let is_vod_slot = |id: u64| -> bool {
        audio_dsp.vod_track_enabled && audio_dsp.vod_track_index == id
    };
    let mut packets = Vec::new();

    // Replay Track 1 (Studio Track 2): Microphone / Aux 1
    if track_enabled(2) {
        let mic_chunk = if aligned_track_ids.contains(&2) && !is_vod_slot(2) {
            aligned_extra_tracks.get(&2)
        } else {
            isolated_mic
        };
        if let Some(chunk) = mic_chunk {
            packets.push(ReplayPacket {
                kind: ReplayKind::AudioAux(1),
                pts_ms: replay_audio_pts,
                bytes: super::encoder::audio_packet_bytes(chunk),
            });
        }
    }

    // Replay Track 2: VOD Clean / stream-override bus
    if let Some(vod_bytes) = vod_replay_bytes {
        packets.push(ReplayPacket {
            kind: ReplayKind::AudioAux(2),
            pts_ms: replay_audio_pts,
            bytes: vod_bytes.to_vec(),
        });
    }

    // Replay Track 3 (Studio Track 3): Desktop / Loopback
    if track_enabled(3) {
        let desk_chunk = if aligned_track_ids.contains(&3) && !is_vod_slot(3) {
            aligned_extra_tracks.get(&3)
        } else {
            isolated_desktop
        };
        if let Some(chunk) = desk_chunk {
            packets.push(ReplayPacket {
                kind: ReplayKind::AudioAux(3),
                pts_ms: replay_audio_pts,
                bytes: super::encoder::audio_packet_bytes(chunk),
            });
        }
    }

    // Replay Tracks 4+: Every enabled or configured scene source track (uncapped).
    let mut source_track_ids = std::collections::BTreeSet::<u64>::new();
    for &tid in aligned_extra_tracks.keys() {
        if tid >= 4 && !is_vod_slot(tid) && track_enabled(tid) {
            source_track_ids.insert(tid);
        }
    }
    for (tid, _) in isolated_sources {
        if *tid >= 4 && track_enabled(*tid) {
            source_track_ids.insert(*tid);
        }
    }
    for tid in source_track_ids {
        let Some(kind) = replay_aux_kind_for_studio_track(tid) else {
            continue;
        };
        let chunk = if aligned_track_ids.contains(&tid) && !is_vod_slot(tid) {
            aligned_extra_tracks.get(&tid)
        } else {
            isolated_sources
                .iter()
                .find(|(src_tid, _)| *src_tid == tid)
                .map(|(_, chunk)| chunk)
        };
        if let Some(chunk) = chunk {
            packets.push(ReplayPacket {
                kind,
                pts_ms: replay_audio_pts,
                bytes: super::encoder::audio_packet_bytes(chunk),
            });
        }
    }

    packets
}

fn push_live_replay_packets(
    replay_ring: &Arc<Mutex<ReplayBuffer>>,
    replay_errors: &Arc<Mutex<ReplayErrorState>>,
    control: Option<&Arc<Mutex<LiveCaptureControl>>>,
    packets: Vec<ReplayPacket>,
) {
    if packets.is_empty() {
        return;
    }
    match replay_ring.lock() {
        Ok(mut ring) => {
            for pkt in packets {
                forward_replay_packet(control, &pkt);
                if let Err(err) = ring.push(pkt) {
                    record_replay_error(replay_errors, control, err.to_string());
                }
            }
        }
        Err(_) => {
            record_replay_error(
                replay_errors,
                control,
                "Replay ring lock failed".to_string(),
            );
        }
    }
}

// A recorder and a stream can be active together. Each consumes its own
// latest update, sharing the immutable overlay, never racing to take it.
#[derive(Clone)]
struct SceneUpdate {
    scenes: super::scene::SceneSet,
    effect: Option<super::PreparedTransition>,
}

type SceneMailbox = Mutex<Option<SceneUpdate>>;

impl LiveCaptureControl {
    fn subscribe(&mut self) -> Arc<SceneMailbox> {
        self.listeners.retain(|listener| listener.strong_count() > 0);
        if self.listeners.is_empty() {
            self.automatic_job = Default::default();
        }
        let mailbox = Arc::new(Mutex::new(None));
        self.listeners.push(Arc::downgrade(&mailbox));
        mailbox
    }

    pub fn publish_scenes(&mut self, scenes: &super::scene::SceneSet, effect: Option<super::PreparedTransition>) {
        self.camera.scene(effect.clone());
        self.automatic_job = Default::default();
        self.listeners.retain(|weak| {
            let Some(mailbox) = weak.upgrade() else { return false };
            let mut slot = mailbox.lock().unwrap_or_else(|p| p.into_inner());
            // A same-scene layer edit must not erase a take waiting for its first frame.
            let pending = slot.take().filter(|u| u.scenes.active == scenes.active);
            *slot = Some(SceneUpdate {
                scenes: scenes.clone(),
                effect: effect.clone().or_else(|| pending.and_then(|u| u.effect)),
            });
            true
        });
    }
}

/// First mixer track ID reserved for scene audio sources (Track 1 = Program Mix,
/// Track 2 = Mic / Aux 1, Track 3 = Desktop / Loopback, Tracks 4+ = Scene Sources).
pub(crate) const FIRST_SCENE_SOURCE_TRACK_ID: u64 = 4;

/// Track one is the program bus. Additional inputs follow the visible
/// scene layer order, with one fader per distinct source.
pub fn audio_sources(scenes: &super::scene::SceneSet) -> Vec<String> {
    scene_audio_inputs(scenes.active_scene())
}

pub(super) fn scene_audio_inputs(scene: Option<&super::scene::Scene>) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    scene.into_iter().flat_map(|scene| scene.layers.iter())
        .filter(|layer| {
            #[cfg(windows)]
            if layer.visible && layer.source.kind == SourceKind::Camera && layer.source.id == super::deck::ID {
                return true;
            }
            layer.visible
                && matches!(
                    layer.source.kind,
                    SourceKind::MediaFile
                        | SourceKind::Srt
                        | SourceKind::Sdi
                        | SourceKind::AudioOutput
                        | SourceKind::ApplicationAudio
                        | SourceKind::WebPage
                )
        })
        .filter(|layer| seen.insert(&layer.source.id))
        .map(|layer| layer.source.id.clone()).collect()
}

/// The registry id the host registers the live display under.
pub const DISPLAY_SOURCE_ID: &str = "screen";

/// The layer name the host gives the display when the scene carries none.
const DISPLAY_LAYER_NAME: &str = "Display";

/// The presentation clock the display source stamps its frames with.
type Clock = Arc<AtomicU64>;

/// A source that reads the display: every read is a real grab of the screen
/// region, so the compositor works on the pixels the user sees.
pub struct DisplaySource {
    rect: CaptureRect,
    options: devices::WindowCaptureOptions,
    window: Option<u64>,
    pts_ms: Clock,
    #[cfg(windows)]
    wgc: Option<disc_os_ffi::capture_win::WgcSession>,
    #[cfg(windows)]
    wgc_primed: bool,
    #[cfg(windows)]
    wgc_unavailable: bool,
    #[cfg(target_os = "linux")]
    session: Option<devices::LinuxDisplaySession>,
}

impl DisplaySource {
    pub fn new(rect: CaptureRect, pts_ms: Clock) -> Self {
        Self::with_options(rect, pts_ms, devices::WindowCaptureOptions::default(), None)
    }

    pub fn with_options(
        rect: CaptureRect,
        pts_ms: Clock,
        options: devices::WindowCaptureOptions,
        window: Option<u64>,
    ) -> Self {
        Self {
            rect,
            options,
            window,
            pts_ms,
            #[cfg(windows)]
            wgc: None,
            #[cfg(windows)]
            wgc_primed: false,
            #[cfg(windows)]
            wgc_unavailable: false,
            #[cfg(target_os = "linux")]
            session: None,
        }
    }

    fn for_session(rect: CaptureRect, clock: Clock, settings: &EngineSettings) -> Self {
        let options = devices::WindowCaptureOptions {
            method: devices::WindowCaptureMethod::parse(&settings.basic.window_method)
                .unwrap_or_default(),
            capture_cursor: settings.basic.capture_cursor,
        };
        let window = match settings.basic.focus {
            super::super::config::MonitorFocus::Window(id)
                if settings.basic.capture_region.is_none()
                    || settings.automation.grab
                    || matches!(settings.guided, Some(GuidedInput::Tape)) =>
            {
                Some(id)
            }
            _ => None,
        };
        Self::with_options(rect, clock, options, window)
    }

    fn for_scene_layer(
        kind: SourceKind,
        id: &str,
        fallback_rect: CaptureRect,
        clock: Clock,
        settings: &EngineSettings,
    ) -> Self {
        let options = devices::WindowCaptureOptions {
            method: devices::WindowCaptureMethod::parse(&settings.basic.window_method)
                .unwrap_or_default(),
            capture_cursor: settings.basic.capture_cursor,
        };
        if kind == SourceKind::Window {
            let trimmed = id.trim();
            let needle = trimmed.strip_prefix("window:").unwrap_or(trimmed).trim();
            if !needle.is_empty() && !needle.eq_ignore_ascii_case("window") && id != DISPLAY_SOURCE_ID {
                let parsed_id = needle
                    .strip_prefix("0x")
                    .or_else(|| needle.strip_prefix("0X"))
                    .and_then(|hex| u64::from_str_radix(hex, 16).ok())
                    .or_else(|| needle.parse::<u64>().ok());
                let windows = devices::enumerate_windows();
                let needle_lower = needle.to_ascii_lowercase();
                if let Some(matched) = parsed_id
                    .and_then(|wid| windows.iter().find(|w| w.id == wid))
                    .or_else(|| windows.iter().find(|w| w.title.eq_ignore_ascii_case(needle)))
                    .or_else(|| {
                        windows
                            .iter()
                            .find(|w| w.title.to_ascii_lowercase().contains(&needle_lower))
                    })
                {
                    let win_rect = matched.bounds.even();
                    if win_rect.width >= 2 && win_rect.height >= 2 {
                        return Self::with_options(win_rect, clock, options, Some(matched.id));
                    }
                }
            }
        }
        Self::for_session(fallback_rect, clock, settings)
    }

    /// The region the studio records: honors saved `capture.source`,
    /// `capture.region`, `capture.region_mode`, and `capture.dpi_framing`,
    /// falling back to the primary display when no specific selection stands.
    pub fn configured_display(settings: &EngineSettings) -> R<CaptureRect> {
        let dpi_aware = devices::set_dpi_awareness();
        let monitors = devices::enumerate_monitors();
        if monitors.is_empty() {
            return Err("No display reports a capture region".into());
        }
        let has_explicit = !matches!(
            settings.basic.focus,
            super::super::config::MonitorFocus::AutoDetect
        ) || settings.basic.capture_region.is_some()
            || settings.basic.region_mode.eq_ignore_ascii_case("ai")
            || !settings.basic.dpi_framing;
        let allow_partial_clip = matches!(
            settings.basic.focus,
            super::super::config::MonitorFocus::Window(_)
        );
        let mut rect = if !has_explicit {
            Self::primary_display()?
        } else {
            let windows = if allow_partial_clip {
                devices::enumerate_windows()
            } else {
                Vec::new()
            };
            super::super::basic::resolve_basic_capture_rect(
                &settings.basic,
                &monitors,
                &windows,
                dpi_aware,
            )?
            .even()
        };
        if rect.width < 2 || rect.height < 2 {
            return Err("The display region is too small to record".into());
        }
        // Verify that the selected display region produces readable pixels covering
        // the full requested rectangle before opening any output file so an unbacked,
        // locked, or off-framebuffer display (such as "all" spanning a negative-origin
        // virtual RandR monitor) fails honestly rather than writing black-bar frames.
        let (fw, fh, bgra) = devices::capture_region_bgra(rect)?;
        devices::validate_framebuffer_coverage(
            rect,
            fw,
            fh,
            allow_partial_clip,
        )?;
        if settings.basic.capture_region.is_none()
            && settings.basic.region_mode.eq_ignore_ascii_case("ai")
        {
            let refined = super::super::basic::refine_ai_capture_rect(
                rect,
                fw as u32,
                fh as u32,
                &bgra,
            );
            if refined != rect {
                let (rw, rh, _) = devices::capture_region_bgra(refined)?;
                devices::validate_framebuffer_coverage(
                    refined,
                    rw,
                    rh,
                    allow_partial_clip,
                )?;
                rect = refined;
            }
        }
        Ok(rect)
    }

    /// The region the studio records: the primary display when the platform
    /// reports one, otherwise the first display it finds.
    pub fn primary_display() -> R<CaptureRect> {
        let dpi_aware = devices::set_dpi_awareness();
        let monitors = devices::enumerate_monitors();
        let monitor = monitors
            .iter()
            .find(|m| m.primary)
            .or_else(|| monitors.first())
            .ok_or("No display reports a capture region")?;
        let (pw, ph) = super::super::basic::capture_dimensions(monitor, dpi_aware);
        let rect = CaptureRect::new(monitor.bounds.x, monitor.bounds.y, pw, ph).even();
        if rect.width < 2 || rect.height < 2 {
            return Err("The display region is too small to record".into());
        }
        Ok(rect)
    }
}

impl LiveCaptureControl {
    /// A cached program from before protection changed cannot be sent to a
    /// new subscriber. The producer replaces it on the next studio step.
    pub(crate) fn protected_program(&self) -> Option<Frame> {
        let policy = crate::private_data_redaction::live().ok()?;
        if policy.enabled && !self.program_policy.as_ref().is_some_and(|old| Arc::ptr_eq(old, &policy)) {
            return None;
        }
        self.latest_program_frame.as_deref().cloned()
    }
}

impl FrameSource for DisplaySource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let policy = crate::private_data_redaction::live()?;
        let positions = policy.observe();
        #[cfg(target_os = "linux")]
        let (w, h, mut bgra) = {
            if self.session.is_none() {
                self.session = devices::LinuxDisplaySession::open_with_options(self.options).ok();
            }
            if let Some(win_id) = self.window {
                let win_frame = if let Some(ref mut sess) = self.session {
                    sess.capture_window_bgra(win_id, Some(self.rect))
                } else {
                    devices::capture_window_bgra_with_options(win_id, Some(self.rect), self.options)
                };
                match win_frame {
                    Ok(frame) => (frame.width, frame.height, frame.bgra),
                    Err(_) => {
                        if let Some(ref mut sess) = self.session {
                            sess.capture_region_bgra(self.rect)?
                        } else {
                            devices::capture_region_bgra(self.rect)?
                        }
                    }
                }
            } else if let Some(ref mut sess) = self.session {
                sess.capture_region_bgra(self.rect)?
            } else {
                devices::capture_region_bgra(self.rect)?
            }
        };
        #[cfg(windows)]
        let (w, h, mut bgra) = if let Some(win_id) = self.window {
            // Bind the selected app using the configured capture method & cursor setting.
            let hwnd = win_id as isize;
            let (w, h) = (self.rect.width as i32, self.rect.height as i32);
            if hwnd <= 0 || w <= 0 || h <= 0 {
                return Err("The selected window is unavailable.".into());
            }
            let mut pixels = vec![0; w as usize * h as usize * 4];
            let allow_wgc = matches!(
                self.options.method,
                devices::WindowCaptureMethod::Auto | devices::WindowCaptureMethod::Wgc
            );
            let mut got_wgc = false;
            if allow_wgc {
                if self.wgc.is_none() && !self.wgc_unavailable {
                    match disc_os_ffi::capture_win::WgcSession::open_with_cursor(
                        hwnd,
                        self.options.capture_cursor,
                    ) {
                        Ok(session) => self.wgc = Some(session),
                        Err(_) => self.wgc_unavailable = true,
                    }
                }
                if let Some(ref mut wgc) = self.wgc {
                    let wait_ms = if self.wgc_primed { 16 } else { 400 };
                    match wgc.next_bgra_wait(wait_ms, w as usize, h as usize, &mut pixels) {
                        Ok(true) => {
                            if self.options.capture_cursor && !wgc.cursor_control_supported() {
                                let (ox, oy) = disc_os_ffi::capture_win::window_bounds(hwnd)
                                    .map(|r| (r.x, r.y))
                                    .unwrap_or((self.rect.x, self.rect.y));
                                let _ = disc_os_ffi::capture_win::composite_cursor_on_bgra(
                                    &mut pixels,
                                    w as usize,
                                    h as usize,
                                    ox,
                                    oy,
                                );
                            }
                            self.wgc_primed = true;
                            got_wgc = true;
                        }
                        Ok(false) => {}
                        Err(_) => {
                            self.wgc = None;
                        }
                    }
                }
            }
            if !got_wgc {
                disc_os_ffi::capture_win::capture_window_bgra_with_options(
                    hwnd,
                    w,
                    h,
                    &mut pixels,
                    self.options,
                )?;
            }
            (w as usize, h as usize, pixels)
        } else {
            let frame = devices::capture_region_bgra_with_options(self.rect, self.options)?;
            (frame.width, frame.height, frame.bgra)
        };
        #[cfg(not(any(windows, target_os = "linux")))]
        let (w, h, mut bgra) = devices::capture_region_bgra(self.rect)?;
        if w < 2 || h < 2 {
            return Ok(None);
        }
        for px in bgra.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let pts = self.pts_ms.load(Ordering::Relaxed);
        let mut frame = Frame::from_bgra(w as u32, h as u32, pts, bgra)?;
        policy.desktop(&mut frame, self.rect, self.window, &positions, &policy.observe())?;
        Ok(Some(frame))
    }
}

/// True when `scene` has no visible layers yet or consists solely of full-canvas
/// screen/window capture layers, so its recording canvas should match the
/// resolved display/window crop size rather than letterboxing onto 1920x1080.
pub fn scene_tracks_display_bounds(scene: &super::scene::Scene) -> bool {
    for layer in scene.layers.iter().filter(|l| l.visible) {
        let is_display_kind = matches!(layer.source.kind, SourceKind::Screen | SourceKind::Window);
        let is_full_canvas = layer.transform.x == 0
            && layer.transform.y == 0
            && layer.transform.width == scene.width
            && layer.transform.height == scene.height;
        if !is_display_kind || !is_full_canvas {
            return false;
        }
    }
    true
}

/// Resize the active scene canvas (and any full-canvas layers on it) to `width`
/// by `height` even physical pixels so recordings come out at exact crop size.
pub fn resize_active_scene_canvas(
    scenes: &mut super::scene::SceneSet,
    width: u32,
    height: u32,
) {
    let w = (width & !1).max(2);
    let h = (height & !1).max(2);
    if let Some(scene) = scenes.active_scene_mut() {
        let prev_w = scene.width;
        let prev_h = scene.height;
        scene.width = w;
        scene.height = h;
        for layer in &mut scene.layers {
            if layer.transform.x == 0
                && layer.transform.y == 0
                && layer.transform.width == prev_w
                && layer.transform.height == prev_h
            {
                layer.transform.width = w;
                layer.transform.height = h;
            }
        }
    }
}

/// Give the studio a display layer when the active scene carries none: an
/// empty scene renders an empty canvas, and a recording of nothing is no
/// recording at all. The display source is registered either way, so a scene
/// that names it keeps working.
pub fn attach_display(session: &mut StudioSession, rect: CaptureRect, pts_ms: Clock) {
    {
        let scenes = session.scenes_mut();
        if let Some(scene) = scenes.active_scene_mut() {
            if !scene.layers.iter().any(|layer| layer.visible) {
                scene.layers.push(Layer::full_canvas(
                    DISPLAY_LAYER_NAME,
                    SourceSpec {
                        kind: SourceKind::Screen,
                        id: DISPLAY_SOURCE_ID.to_string(),
                    },
                    scene.width,
                    scene.height,
                ));
            }
        }
    }
    let source = DisplaySource::for_session(rect, pts_ms, session.settings());
    session.registry_mut().register(DISPLAY_SOURCE_ID, Box::new(source));
}

/// What a finished studio capture produced.
#[derive(Clone, Debug)]
pub struct StudioSummary {
    /// The recording file.
    pub output: PathBuf,
    /// The number of picture packets sent to the recorder.
    pub frames: u64,
    /// How long the session ran.
    pub duration_ms: u64,
    /// What produced the picture and the sound.
    pub backend: String,
    /// The streaming endpoint, when the settings named one.
    pub stream: Option<String>,
    /// Why the stream stopped carrying packets, when it did.
    pub stream_failure: Option<String>,
    /// The chapter sidecar written beside the recording, when one was written.
    pub chapters_sidecar: Option<PathBuf>,
    /// Things that went wrong beside the recording itself, reported truthfully
    /// instead of being swallowed.
    pub warnings: Vec<String>,
}

/// A running studio capture.
pub struct StudioHandle {
    stop: Arc<AtomicBool>,
    started: Instant,
    frames: Arc<AtomicU64>,
    pause: Arc<Mutex<PauseController>>,
    worker: Option<JoinHandle<R<StudioSummary>>>,
}

/// Read-only counters for the desktop while the control bridge owns stop.
pub struct Monitor {
    pub started: Instant,
    pub frames: Arc<AtomicU64>,
    pub pause: Arc<Mutex<PauseController>>,
}

impl StudioHandle {
    pub fn monitor(&self) -> Monitor {
        Monitor { started: self.started, frames: self.frames.clone(), pause: self.pause.clone() }
    }
    pub fn finished(&self) -> bool {
        self.worker.as_ref().is_none_or(JoinHandle::is_finished)
    }
    /// How long the capture has been running.
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// The number of picture packets sent to the recorder so far.
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    /// The pause controller shared with the recording sink.
    pub fn pause_controller(&self) -> Arc<Mutex<PauseController>> {
        self.pause.clone()
    }

    /// The current pause state and timing.
    pub fn pause_status(&self) -> R<PauseStatus> {
        self.pause
            .lock()
            .map_err(|_| "The recording pause lock failed".to_string())
            .map(|controller| controller.status())
    }

    /// Stop the capture and collect what it produced.
    pub fn stop(mut self) -> R<StudioSummary> {
        self.stop.store(true, Ordering::SeqCst);
        match self.worker.take() {
            Some(j) => j
                .join()
                .map_err(|_| "The studio capture worker panicked".to_string())?,
            None => Err("The studio capture already stopped".into()),
        }
    }
}

/// Start a studio capture: the worker thread owns the session, the display
/// grab, the audio loopback and every output until the product stops it.
pub fn start_studio_capture(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
) -> R<StudioHandle> {
    start_studio_capture_with_replay(settings, out_dir, name, None, None)
}

pub fn start_studio_capture_with_replay(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
    replay: Option<Arc<Mutex<ReplayBuffer>>>,
    control: Option<Arc<Mutex<LiveCaptureControl>>>,
) -> R<StudioHandle> {
    start_studio_capture_with_pause(settings, out_dir, name, replay, control, None)
}

pub fn start_studio_capture_with_pause(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
    replay: Option<Arc<Mutex<ReplayBuffer>>>,
    control: Option<Arc<Mutex<LiveCaptureControl>>>,
    pause: Option<Arc<Mutex<PauseController>>>,
) -> R<StudioHandle> {
    start_outputs(settings, out_dir, name, replay, control, pause, Output::Combined, None)
}

#[derive(Clone, Copy, PartialEq)]
pub enum Output {
    Combined,
    Recording,
    Stream,
}

pub fn start_outputs(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
    replay: Option<Arc<Mutex<ReplayBuffer>>>,
    control: Option<Arc<Mutex<LiveCaptureControl>>>,
    pause: Option<Arc<Mutex<PauseController>>>,
    output: Output,
    cancel: Option<Arc<AtomicBool>>,
) -> R<StudioHandle> {
    settings.validate()?;
    let registry = crate::engine_cli::runtime_settings()?;
    let inputs = application_inputs(&registry.get_text("capture.app_audio_inputs").map_err(|e| e.to_string())?)?;
    let stop = cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let frames = Arc::new(AtomicU64::new(0));
    let pause = pause.unwrap_or_else(|| Arc::new(Mutex::new(PauseController::new())));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    let pause_c = pause.clone();
    let is_guided = settings.guided.is_some();
    let settings = settings.clone();
    let name = name.to_string();
    let (ready, startup) = std::sync::mpsc::sync_channel::<()>(1);
    // Startup can return while the worker is still opening sources. Publish
    // its monitor first so status and threshold changes address this capture
    // immediately. The worker owns cleanup even if initialization fails.
    let budget_ms = 1000.0 / f64::from(settings.studio.fps.max(1));
    let perf = crate::capture_performance::PerformanceSession::from_registry(&registry, budget_ms);
    let worker = thread::spawn(move || {
        run(
            &settings,
            out_dir,
            &name,
            stop_c,
            frames_c,
            replay,
            control,
            pause_c,
            output,
            ready,
            registry,
            inputs,
            perf,
        )
    });
    // Guided live launches start asynchronously ("state": "starting") so
    // playback-waiting or an unreadable source transitions to "finished" in
    // studio_status and can be reaped by the next start.
    // Standard Studio captures wait until one-time source/encoder/audio
    // initialization completes (or fails early); stream-only outputs wait for
    // actual video delivery (or cancellation).
    if !is_guided {
        if output == Output::Stream {
            if startup.recv().is_err() {
                worker.join().map_err(|_| "Studio worker panicked")??;
                return Err("Studio output ended before startup".into());
            }
        } else {
            match startup.recv_timeout(Duration::from_secs(10)) {
                Ok(()) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return match worker.join() {
                        Ok(Err(err)) => Err(err),
                        Ok(Ok(_)) => Err("Studio capture exited before becoming ready".into()),
                        Err(_) => Err("The studio capture worker panicked".into()),
                    };
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }
            if worker.is_finished() {
                return match worker.join() {
                    Ok(Err(err)) => Err(err),
                    Ok(Ok(_)) => Err("Studio capture exited before becoming ready".into()),
                    Err(_) => Err("The studio capture worker panicked".into()),
                };
            }
        }
    }
    Ok(StudioHandle {
        stop,
        started: Instant::now(),
        frames,
        pause,
        worker: Some(worker),
    })
}

/// One lockstep audio block for isolated secondary recording tracks (Tracks 2..=N),
/// paired 1-to-1 with a primary program audio packet on the Studio timeline.
#[derive(Clone, Debug)]
struct ExtraTrackBlock {
    /// Exact number of PCM sample frames in the paired primary audio packet.
    frame_count: usize,
    /// Output channel count (`1..=8`) carried on every track in this block.
    channels: usize,
    /// Active isolated tracks (`2..=N`) for this tick; any configured secondary
    /// track missing here was muted or inactive and must emit `frame_count`
    /// frames of silence so subsequent audio stays sample-accurate.
    tracks: std::collections::BTreeMap<u64, AudioChunk>,
}

/// Shared queue passing isolated auxiliary audio tracks (Tracks 2..=N) from
/// the Studio mixer to multi-track container sinks in lockstep with Track 1.
type ExtraTrackBus = Arc<Mutex<std::collections::VecDeque<ExtraTrackBlock>>>;

/// The recording the studio writes: the platform's own encoder turns the
/// composited picture into a real media file.
struct Recording {
    sink: Box<dyn PacketSink>,
    output: PathBuf,
    backend: String,
    /// RAII guard for the live chapter marker session of a recording whose
    /// writer does not own its own `Drop` cleanup (Windows Media Foundation).
    markers: Option<live_chapter_markers::LiveSessionGuard>,
    /// Multi-track isolated audio bus (Tracks 2..=N) when the container writer
    /// carries secondary audio tracks alongside the primary program track.
    extra_track_bus: Option<ExtraTrackBus>,
}

/// The presentation timestamp and the duration of one audio block, in the
/// hundred-nanosecond units the platform encoder writes.
pub fn audio_timing(samples_written: u64, sample_frames: u64) -> (i64, i64) {
    let ts = (samples_written.saturating_mul(10_000_000) / 48_000) as i64;
    let dur = (sample_frames.saturating_mul(10_000_000) / 48_000) as i64;
    (ts, dur)
}

/// The presentation timestamp of one picture, in the hundred-nanosecond
/// units the platform encoder writes.
pub fn video_timing(pts_ms: u64) -> i64 {
    (pts_ms as i64).saturating_mul(10_000)
}

// A local file can be pulled at the output cadence. Asking it for all audio
// elapsed during a slow encode makes the next block even more expensive.
// Live devices, network streams and variable-rate output keep real time.
fn file_scene(scene: &super::scene::Scene) -> bool {
    let mut media = false;
    for layer in scene.layers.iter().filter(|layer| layer.visible) {
        match layer.source.kind {
            SourceKind::MediaFile => media = true,
            SourceKind::Color => {}
            _ => return false,
        }
    }
    media
}

#[derive(Default)]
struct ProgramClock {
    wall_origin: Option<(u64, u64)>,
    last_pts: Option<u64>,
    remainder: u64,
}

impl ProgramClock {
    fn advance(&mut self, wall_ms: u64, file_rate: Option<u32>) -> u64 {
        let raw = if let Some(fps) = file_rate {
            // Carry the remainder of 1,000 ms per second so fractional
            // millisecond frame periods never accumulate rounding drift.
            let pts = self.last_pts.map_or(0, |previous| {
                let ticks = self.remainder + 1_000;
                self.remainder = ticks % u64::from(fps);
                previous.saturating_add(ticks / u64::from(fps))
            });
            self.wall_origin = Some((wall_ms, pts));
            pts
        } else {
            self.remainder = 0;
            let (origin, pts) = self.wall_origin.unwrap_or_default();
            pts.saturating_add(wall_ms.saturating_sub(origin))
        };
        // Packetizer timestamps must advance by at least one tick (1 ms).
        let pts = self
            .last_pts
            .map_or(raw, |prev| raw.max(prev.saturating_add(1)));
        self.last_pts = Some(pts);
        pts
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
    stop: Arc<AtomicBool>,
    frames: Arc<AtomicU64>,
    replay: Option<Arc<Mutex<ReplayBuffer>>>,
    control: Option<Arc<Mutex<LiveCaptureControl>>>,
    pause: Arc<Mutex<PauseController>>,
    role: Output,
    ready: std::sync::mpsc::SyncSender<()>,
    registry: disc_library::settings_registry::SettingsRegistry,
    inputs: Vec<disc_library::studio_audio_mixer::ApplicationInput>,
    mut perf: Option<crate::capture_performance::PerformanceSession>,
) -> R<StudioSummary> {
    #[cfg(windows)]
    let _mf = disc_os_ffi::capture_win::MfSession::start()?;
    let mailbox = control.as_ref().map(|c| c.lock().unwrap_or_else(|p| p.into_inner()).subscribe());
    let mut resolved = settings.clone();
    let settings = &mut resolved;
    let clock: Clock = Arc::new(AtomicU64::new(0));
    let mut scenes = if settings.guided.is_some() {
        super::scene::SceneSet::default_set()
    } else {
        super::scene::SceneSet::load_or_default()?
    };
    let has_blocking_srt_source = scenes.active_scene().is_some_and(|scene| {
        scene
            .layers
            .iter()
            .any(|layer| {
                layer.visible && matches!(layer.source.kind, SourceKind::Srt | SourceKind::Rist)
            })
    });
    let mut media: Option<(String, Box<dyn FrameSource>)> = None;
    #[cfg(windows)]
    if let Some(GuidedInput::Deck { video, sound }) = &settings.guided {
        let deck = super::deck::Deck::open(video, sound)?;
        let (w, h) = (deck.size.0 & !1, deck.size.1 & !1);
        settings.studio.camera_effects = false;
        resize_active_scene_canvas(&mut scenes, w, h);
        let id = super::deck::ID.to_owned();
        scenes.scenes[0].layers.push(Layer::full_canvas(
            "Tape", SourceSpec { kind: SourceKind::Camera, id: id.clone() }, w, h,
        ));
        media = Some((id, Box::new(deck)));
    }
    if let Some(GuidedInput::Media(path)) = &settings.guided {
        let source = MediaFileSource::open(path, clock.clone())?;
        let w = source.clip.width as u32 & !1;
        let h = source.clip.height as u32 & !1;
        resize_active_scene_canvas(&mut scenes, w, h);
        let id = path.to_string_lossy().into_owned();
        scenes.scenes[0].layers.push(Layer::full_canvas(
            "Playback", SourceSpec { kind: SourceKind::MediaFile, id: id.clone() }, w, h,
        ));
        media = Some((id, Box::new(source)));
    }
    if scenes.active_scene().is_some_and(|scene| scene.layers.is_empty() ||
        scene.layers.iter().any(|l| l.visible && matches!(l.source.kind, SourceKind::Window | SourceKind::Screen))) {
        guidance::select_display(settings);
    }
    let pre_resolved_display = if scenes
        .active_scene()
        .is_some_and(scene_tracks_display_bounds)
    {
        let rect = DisplaySource::configured_display(settings)?;
        resize_active_scene_canvas(&mut scenes, rect.width, rect.height);
        Some(rect)
    } else {
        None
    };
    let mut session = StudioSession::load_with_scenes(settings, scenes)?;
    let pinned_canvas = (
        session
            .scenes()
            .active_scene()
            .map(|s| s.width)
            .unwrap_or(session.encoder_config().width),
        session
            .scenes()
            .active_scene()
            .map(|s| s.height)
            .unwrap_or(session.encoder_config().height),
    );
    let embedded_sound = media.is_some();
    if let Some((id, source)) = media {
        session.registry_mut().register(&id, source);
    }
    if has_blocking_srt_source && role != Output::Stream {
        // Let the owner cancel while a listener waits for its first peer.
        let _ = ready.try_send(());
    }
    let mut scene_notes = register_scene_sources(
        &mut session,
        settings,
        &clock,
        pre_resolved_display,
        &stop,
        Some(&registry),
    )?;
    let runtime_reg = Some(registry);
    let _ = crate::engine_cli::sync_memory_budget_settings();
    // The delay each source carries. The control is published so a command
    // that runs in this process changes the delay while the capture runs;
    // the capture applies the change on its next frame.
    let delay_control = Arc::new(Mutex::new(RenderDelayControl::new()));
    if let Some(reg) = runtime_reg.as_ref() {
        let default = disc_library::settings_registry::render_delay_spec(reg)?;
        let sources = disc_library::settings_registry::render_delay_sources(reg)?;
        if let Ok(mut held) = delay_control.lock() {
            held.set_default(default);
            for (id, spec) in sources {
                held.set(&id, spec);
            }
        }
    }
    disc_library::render_delay_filter::register_active(&delay_control);
    // The scroll each source carries. The control is published the same way
    // the delay control is, so a scroll, a pause or a reset set while the
    // capture runs reaches the compositor on its next frame.
    let scroll_control = Arc::new(Mutex::new(ScrollControl::new()));
    if let Some(reg) = runtime_reg.as_ref() {
        let default = disc_library::settings_registry::source_scroll_spec(reg)?;
        let sources = disc_library::settings_registry::source_scroll_sources(reg)?;
        if let Ok(mut held) = scroll_control.lock() {
            held.set_default(default);
            for (id, spec) in sources {
                held.set(&id, spec);
            }
        }
    }
    disc_library::source_scroll_filter::register_active(&scroll_control);
    let mut audio_dsp = AudioMixDspConfig::try_from_registry(runtime_reg.as_ref())?;
    crate::dereverberation::register(&audio_dsp.dereverberation);
    if settings.guided.as_ref().is_some_and(GuidedInput::is_tape) {
        audio_dsp.mic_1_disabled = !embedded_sound;
        audio_dsp.restoration_preset = "vinyl_tape".into();
    }
    // A file or digitizer supplies its own embedded scene soundtrack instead of
    // OS loopback/mic capture; scene sources are routed on tracks 4+.
    if embedded_sound {
        audio_dsp.mic_1_disabled = false;
    }
    let studio_desktop_selectors = audio_dsp.effective_desktop_selectors();
    let mic_device = runtime_reg
        .as_ref()
        .and_then(|r| r.get_text("audio.mic_device_1").ok());
    let enable_loopback = inputs.is_empty();
    let mut audio = if embedded_sound {
        None
    } else {
        Some(AudioSource::open_selected_with_mic(
            if enable_loopback {
                &studio_desktop_selectors
            } else {
                &[]
            },
            !audio_dsp.mic_1_disabled,
            enable_loopback,
            mic_device.as_deref(),
            audio_dsp.channel_count,
            audio_dsp.desktop_sync_offset_ms,
        )?)
    };
    let mut applications = if inputs.is_empty() {
        None
    } else {
        let has_mic = audio.as_ref().is_some_and(AudioSource::has_mic);
        if !has_mic
            && !audio_dsp.mic_1_disabled
            && runtime_reg.as_ref().is_some_and(|r| {
                r.get_with_origin("audio.mic_device_1")
                    .is_ok_and(|(_, origin)| {
                        use disc_library::settings_registry::Origin;
                        matches!(
                            origin,
                            Origin::Profile | Origin::UserOverride | Origin::CliOrServeSession
                        )
                    })
            })
        {
            return Err("The selected microphone could not be opened".into());
        }
        Some(ApplicationSources::open(
            &inputs,
            has_mic,
            audio_dsp.stream_audio_track,
            audio_dsp.vod_track_enabled.then_some(audio_dsp.vod_track_index),
        )?)
    };
    if let Some(app) = &mut applications {
        app.dereverberation = audio_dsp.dereverberation.clone();
    }
    let labels = applications.as_ref().map(|app| app.desk.labels());
    if applications.is_some() {
        // The labelled application desk supplies stereo blocks at its own clock.
        audio_dsp.sample_rate = 48_000;
        audio_dsp.channel_count = 2;
    }
    let mut initial_tracks = std::collections::BTreeMap::new();
    let mut initial_solo = std::collections::BTreeSet::new();
    let mut initial_balance = std::collections::BTreeMap::new();
    for (index, input) in inputs.iter().enumerate() {
        let id = index as u64 + 3;
        initial_tracks.insert(id, (input.mute, input.gain_db));
        if input.solo {
            initial_solo.insert(id);
        }
        initial_balance.insert(
            id,
            SourceBalanceSyncConfig {
                balance: input.balance,
                pan_law: input.pan_law,
                mono_downmix: input.mono_downmix,
                sync_offset_ms: input.sync_offset_ms,
                smoothing_ms: audio_dsp.master_balance_sync.smoothing_ms,
            },
        );
    }
    let mut input_offset = 0;
    let mut crop = None;
    if settings.automation.start || settings.automation.crop {
        // Sources and display bounds have already been validated; release
        // callers before entering the unbounded playback/audio probe wait.
        if role != Output::Stream {
            let _ = ready.try_send(());
        }
        let mut probe = guidance::Probe::default();
        let armed = Instant::now();
        let source_ids = audio_sources(session.scenes());
        loop {
            if stop.load(Ordering::Acquire) {
                return Err("Stopped before recording began. No file was saved.".into());
            }
            let pts = armed.elapsed().as_millis() as u64;
            clock.store(pts, Ordering::Relaxed);
            let canvas = session.render_scene_frame(session.scenes().active, pts)?;
            let (desktop, mic) = audio.as_mut().map(AudioSource::read_inputs).transpose()?.unwrap_or_default();
            let mut sound = audio_dsp.desktop_capture_enabled && desktop.is_some_and(|a| a.is_active(-420))
                || mic.is_some_and(|a| a.is_active(-360));
            for id in &source_ids {
                if let Some(source) = session.registry_mut().get_mut(id) {
                    sound |= source.take_audio(pts)?.is_some_and(|a| a.is_active(-420));
                }
            }
            if let Some(area) = probe.observe(settings, canvas, sound) {
                input_offset = pts;
                crop = Some(area);
                break;
            }
            thread::sleep(Duration::from_millis(33));
        }
    }
    if crop.is_some() || settings.automation.upscale || settings.automation.calculate || settings.guided.is_some() {
        let key_seconds = runtime_reg.as_ref().and_then(|r| r.get_int("output.keyframe_interval_sec").ok())
            .and_then(|v| u32::try_from(v).ok()).unwrap_or(0);
        session.apply_guidance(settings, crop, key_seconds)?;
    }
    let settings = &*settings;

    // The recording file: the platform encoder writes the composited
    // picture into a real media file, optionally gated by automatic ad auto-skip.
    let ad_skip_gate = Arc::new(AtomicBool::new(false));
    let (output, mut backend, trailing_markers, extra_track_bus) = if role == Output::Stream {
        (PathBuf::new(), "Studio".to_owned(), None, None)
    } else {
        let recording = open_recording(
            &mut session,
            settings,
            &out_dir,
            name,
            &pause,
            labels.as_deref(),
            &audio_dsp,
        )?;
        let rec_enc_cfg = *session.encoder_config();
        let caption_recording_sink = crate::caption_burn_in::CaptionBurnInPacketSink::live(
            recording.sink,
            rec_enc_cfg.width,
            rec_enc_cfg.height,
            Some(recording.output.clone()),
        );
        session.add_sink(Box::new(AdGateSink {
            inner: Box::new(PausingSink {
                inner: Box::new(caption_recording_sink),
                pause: pause.clone(),
            }),
            paused: ad_skip_gate.clone(),
        }));
        (
            recording.output,
            recording.backend,
            recording.markers,
            recording.extra_track_bus,
        )
    };
    if let Some(control) = &control {
        let mut ctrl = control.lock().map_err(|_| "Capture control lock failed")?;
        if role != Output::Stream || ctrl.program_recorders == 0 {
            ctrl.recording_labels.clear();
            if let Some(labels) = &labels {
                ctrl.recording_labels.push("Program Mix".into());
                ctrl.recording_labels.extend_from_slice(labels);
                for (&id, &state) in &initial_tracks {
                    if let std::collections::btree_map::Entry::Vacant(entry) = ctrl.tracks.entry(id) {
                        entry.insert(state);
                        if initial_solo.contains(&id) { ctrl.solo_tracks.insert(id); }
                    }
                }
                for (&id, &cfg) in &initial_balance {
                    ctrl.track_balance.entry(id).or_insert(cfg);
                }
            }
        }
    }
    let mut program = ProgramOutputs(Vec::new());
    let has_replay = replay.is_some();
    let replay_aux = replay.clone();
    let replay_errors = Arc::new(Mutex::new(ReplayErrorState::default()));
    if let Some(ctrl) = &control {
        if let Ok(mut guard) = ctrl.lock() {
            guard.replay_error = None;
            guard.replay_dropped_packets = 0;
        }
    }
    if let Some(replay) = replay {
        let recording_labels = labels
            .as_ref()
            .map(|extra| {
                std::iter::once("Program Mix".to_string())
                    .chain(extra.iter().cloned())
                    .collect()
            })
            .unwrap_or_default();
        program.0.push(Box::new(ReplaySink {
            ring: replay,
            first: true,
            recording_labels,
            errors: replay_errors.clone(),
            control: control.clone(),
        }));
    }

    let auto_skip_ads = settings.guided.is_none() && runtime_reg
        .as_ref()
        .and_then(|r| r.get_bool("capture.auto_skip_ads").ok())
        .unwrap_or(false);
    let auto_chapter_markers = runtime_reg
        .as_ref()
        .and_then(|r| r.get_bool("capture.auto_chapter_markers").ok())
        .unwrap_or(true);
    let ad_skip_debounce = AdSkipDebounceConfig::resolve(&settings.studio, runtime_reg.as_ref());
    let ad_skip_analysis = FrameAnalysisConfig::resolve(&settings.studio, runtime_reg.as_ref());
    let ad_skip_offline = crate::ad_breaks::thresholds_from_registry(runtime_reg.as_ref());
    let dynamic_stream_bitrate = runtime_reg
        .as_ref()
        .and_then(|r| r.get_bool("stream.dynamic_bitrate").ok())
        .unwrap_or(false);
    let extra_endpoints_raw = runtime_reg
        .as_ref()
        .and_then(|r| r.get_text("stream.extra_endpoints").ok())
        .unwrap_or_default();
    let whip_bearer_token = runtime_reg
        .as_ref()
        .and_then(|r| r.get_text("stream.whip_bearer_token").ok())
        .filter(|s| !s.trim().is_empty());
    let stream_cfg = StreamEncoderSettings::from_registry_opt(runtime_reg.as_ref());
    let stream_audio_override: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));

    // Replay and live streaming outputs (RTMP/RTMPS with Enhanced RTMP v2
    // HEVC/AV1, SRT, and WHIP — including simultaneous multi-destination simulcast
    // fan-out!) honor independent `stream.*` encoder settings (`stream.video_encoder`,
    // `stream.rate_control`, `stream.video_bitrate_kbps`, `stream.video_max_bitrate_kbps`,
    // `stream.audio_bitrate_kbps`, `stream.keyframe_interval_sec`) decoupled from
    // local `output.*` recording settings.
    let endpoint_text = settings.studio.stream_endpoint.trim().to_string();
    // A guided local recording or recording-only worker never starts a configured broadcast.
    let endpoints = if role == Output::Recording || settings.guided.is_some() {
        Vec::new()
    } else {
        collect_stream_endpoints(&endpoint_text, &extra_endpoints_raw)
    };
    let mut destination_failures: Vec<(String, Arc<Mutex<Option<String>>>)> = Vec::new();
    let enc_cfg = *session.encoder_config();
    let stream_video_codec_name = if stream_cfg.video_encoder == "auto" {
        settings.studio.video_codec.as_str()
    } else {
        stream_cfg.video_encoder.as_str()
    };
    let requested_stream_codec = parse_live_video_codec(stream_video_codec_name);
    let stream_video_bitrate_kbps = if !stream_cfg.video_bitrate_explicit && endpoints.is_empty() {
        settings.studio.video_bitrate_kbps
    } else {
        stream_cfg.video_bitrate_kbps
    };
    let stream_max_bitrate_kbps = stream_cfg.effective_max_bitrate_kbps(stream_video_bitrate_kbps);
    let stream_audio_bitrate_kbps = stream_cfg.audio_bitrate_kbps;
    let stream_kf_sec = if stream_cfg.keyframe_interval_sec > 0 {
        stream_cfg.keyframe_interval_sec
    } else {
        2
    };
    let stream_gop = if endpoints.is_empty() {
        settings.studio.fps.saturating_mul(2)
    } else {
        settings.studio.fps.checked_mul(stream_kf_sec)
            .ok_or("Stream keyframe interval exceeds the encoder frame counter")?
    };
    let separate_replay_and_stream = has_replay
        && !endpoints.is_empty()
        && (requested_stream_codec != disc_os_ffi::h264_annexb::LiveVideoCodec::H264
            || stream_video_bitrate_kbps != settings.studio.video_bitrate_kbps
            || !stream_cfg
                .rate_control
                .eq_ignore_ascii_case(&settings.studio.rate_control)
            || stream_max_bitrate_kbps.is_some()
            || (stream_cfg.keyframe_interval_explicit && stream_kf_sec != 2));
    let mut stream_outputs = ProgramOutputs(Vec::new());
    let live_encoder = if !endpoints.is_empty() {
        Some(LiveVideoEncoder::open_codec_configured(
            enc_cfg.width as usize,
            enc_cfg.height as usize,
            settings.studio.fps,
            stream_video_bitrate_kbps,
            stream_max_bitrate_kbps,
            &stream_cfg.rate_control,
            stream_gop,
            settings.studio.encoder,
            requested_stream_codec,
        ))
    } else if !program.0.is_empty() {
        Some(LiveVideoEncoder::open_codec_configured(
            enc_cfg.width as usize,
            enc_cfg.height as usize,
            settings.studio.fps,
            settings.studio.video_bitrate_kbps,
            None,
            &settings.studio.rate_control,
            settings.studio.fps.max(1).saturating_mul(2),
            settings.studio.encoder,
            disc_os_ffi::h264_annexb::LiveVideoCodec::H264,
        ))
    } else {
        None
    };
    let active_live_codec = live_encoder
        .as_ref()
        .map(|e| e.codec())
        .unwrap_or(disc_os_ffi::h264_annexb::LiveVideoCodec::H264);
    let active_rtmp_codec = RtmpVideoCodec::from_live_codec(active_live_codec);
    let rtmp_meta = RtmpStreamMetadata {
        width: enc_cfg.width,
        height: enc_cfg.height,
        fps: settings.studio.fps.max(1),
        video_bitrate_kbps: stream_video_bitrate_kbps,
        audio_bitrate_kbps: stream_audio_bitrate_kbps.max(if applications.is_some() { 192 } else { 64 }),
        video_codec: active_rtmp_codec,
    };
    let whip_feedback = Arc::new(Mutex::new(super::whip::WhipEncoderFeedback::default()));
    let backup_endpoint_text = runtime_reg
        .as_ref()
        .and_then(|r| r.get_text("stream.backup_endpoint").ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let default_failover_policy = {
        let mut policy = disc_library::simulcast_failover::FailoverPolicy::default();
        if let Some(reg) = runtime_reg.as_ref() {
            if let Ok(promote) = reg.get_int("stream.failover_promote_after_failures") {
                if let Ok(v) = u32::try_from(promote) {
                    if v >= 1 {
                        policy.promote_after_failures = v;
                    }
                }
            }
            if let Ok(hold) = reg.get_int("stream.failover_hold_ms") {
                if let Ok(v) = u64::try_from(hold) {
                    policy.hold_ms = v;
                }
            }
            if let Ok(fb) = reg.get_text("stream.failover_failback") {
                if let Some(parsed) =
                    disc_library::simulcast_failover::FailbackPolicy::parse(&fb.trim().to_ascii_lowercase())
                {
                    policy.failback = parsed;
                }
            }
        }
        policy
    };
    let configured_failover_targets: Vec<disc_library::streaming_outputs::TargetRecord> =
        runtime_reg
            .as_ref()
            .and_then(|r| r.get_text("streaming_outputs").ok())
            .and_then(|raw| disc_library::streaming_outputs::OperationState::from_text(&raw).ok())
            .map(|mut state| {
                if let Ok(secrets) = crate::engine_cli::load_streaming_outputs_secrets_snapshot() {
                    state.hydrate_secrets(&secrets);
                }
                state.targets
            })
            .unwrap_or_default();
    let mut live_dests = 0usize;
    let delivered = Arc::new(AtomicBool::new(false));
    let mut awaiting_picture = role == Output::Stream;
    for (dest_idx, target_url) in endpoints.iter().enumerate() {
        if role == Output::Stream && stop.load(Ordering::Acquire) {
            return Err("Stream start cancelled".into());
        }
        let dest_failure: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let matched_record = configured_failover_targets.iter().find(|t| {
            let norm = t.url.trim();
            !norm.is_empty()
                && (target_url.trim().eq_ignore_ascii_case(norm)
                    || target_url.trim().starts_with(norm))
        });
        let backup_url_for_dest = matched_record
            .filter(|t| t.has_backup())
            .map(|t| {
                let base = t.backup_url.trim().to_string();
                let key = if t.backup_stream_key.is_empty() {
                    t.stream_key.as_str()
                } else {
                    t.backup_stream_key.as_str()
                };
                if matches!(
                    t.protocol,
                    disc_library::streaming_outputs::StreamProtocol::Rtmp
                        | disc_library::streaming_outputs::StreamProtocol::Rtmps
                ) && !key.is_empty()
                    && !base.ends_with(key)
                {
                    format!("{}/{}", base.trim_end_matches('/'), key)
                } else {
                    base
                }
            })
            .or_else(|| {
                (dest_idx == 0 && !backup_endpoint_text.is_empty())
                    .then(|| backup_endpoint_text.clone())
            });
        let backup_passphrase_for_dest = matched_record
            .filter(|t| t.has_backup())
            .map(|t| {
                if t.backup_stream_key.is_empty() {
                    t.stream_key.clone()
                } else {
                    t.backup_stream_key.clone()
                }
            })
            .unwrap_or_default();
        let dest_policy = matched_record
            .map(|t| t.failover_policy.clone())
            .unwrap_or_else(|| default_failover_policy.clone());
        let dest_record = matched_record
            .map(|t| t.failover.clone())
            .unwrap_or_default();
        let connected = (|| -> R<Box<dyn PacketSink>> {
            let endpoint = Endpoint::parse(target_url)?;
            let backup_ep = match backup_url_for_dest.as_deref() {
                Some(b_url) => Some(Endpoint::parse(b_url)?),
                None => None,
            };
            let sink: Box<dyn PacketSink> = match &endpoint {
                Endpoint::Srt { .. } => {
                    let primary_pass = matched_record
                        .map(|t| t.stream_key.clone())
                        .filter(|s| !s.is_empty())
                        .or_else(|| crate::engine_cli::stream_passphrase().ok().flatten())
                        .unwrap_or_default();
                    let backup_pass = if backup_passphrase_for_dest.is_empty() {
                        primary_pass.as_str()
                    } else {
                        backup_passphrase_for_dest.as_str()
                    };
                    Box::new(
                        SrtStreamSink::connect_with_failover(
                            &endpoint,
                            &primary_pass,
                            backup_ep.as_ref().map(|b| (b, backup_pass)),
                            dest_policy,
                            dest_record,
                            StreamTracks::BOTH,
                            Duration::from_secs(20),
                        )?
                        .with_studio_pcm(),
                    )
                }
                Endpoint::Rist { .. } => Box::new(RistStreamSink::connect(
                    &endpoint,
                    StreamTracks::BOTH,
                    Duration::from_secs(20),
                )?),
                Endpoint::Rtmp { .. } | Endpoint::Rtmps { .. } => {
                    Box::new(RtmpStreamSink::connect_with_failover(
                        &endpoint,
                        backup_ep.as_ref(),
                        dest_policy,
                        dest_record,
                        StreamTracks::BOTH,
                        rtmp_meta,
                        RtmpAudioMode::AacLc,
                        1,
                        Duration::from_secs(10),
                    )?)
                }
                Endpoint::Whip { .. } => Box::new(super::whip::WhipStreamSink::connect_with_codec(
                    &endpoint,
                    StreamTracks::BOTH,
                    active_live_codec,
                    stream_video_bitrate_kbps,
                    whip_bearer_token.as_deref(),
                    whip_feedback.clone(),
                    Duration::from_secs(12),
                )?),
            };
            Ok(sink)
        })();
        match connected {
            Ok(sink) => {
                let wrapped: Box<dyn PacketSink> = Box::new(ResilientSink {
                    inner: sink,
                    failure: dest_failure.clone(),
                    first_picture: Some(delivered.clone()),
                });
                if separate_replay_and_stream {
                    stream_outputs.0.push(wrapped);
                } else {
                    program.0.push(wrapped);
                }
                live_dests += 1;
            }
            Err(reason) => {
                *dest_failure
                    .lock()
                    .map_err(|_| "Stream status lock failed".to_string())? = Some(reason);
            }
        }
        destination_failures.push((redact_stream_url(target_url), dest_failure));
    }
    if role == Output::Stream && live_dests == 0 {
        return Err("No streaming destination accepted the connection".into());
    }
    let mut live_encoder_label: Option<String> = None;
    if separate_replay_and_stream {
        let video = *session.encoder_config();
        if !program.0.is_empty() {
            let replay_enc = LiveVideoEncoder::open_codec_configured(
                video.width as usize,
                video.height as usize,
                settings.studio.fps,
                settings.studio.video_bitrate_kbps,
                None,
                &settings.studio.rate_control,
                settings.studio.fps.max(1).saturating_mul(2),
                settings.studio.encoder,
                disc_os_ffi::h264_annexb::LiveVideoCodec::H264,
            );
            let encoded_replay = EncodedStreamSink::with_encoder_configured(
                Box::new(program),
                replay_enc,
                video.width as usize,
                video.height as usize,
                settings.studio.fps,
                settings.studio.video_bitrate_kbps,
                None,
                &settings.studio.rate_control,
                settings.studio.fps.max(1).saturating_mul(2),
                false,
                Arc::new(Mutex::new(None)),
                None,
            );
            session.add_sink(Box::new(encoded_replay));
        }
        if !stream_outputs.0.is_empty() {
            let encoder = live_encoder.unwrap_or_else(|| {
                LiveVideoEncoder::open_codec_configured(
                    video.width as usize,
                    video.height as usize,
                    settings.studio.fps,
                    stream_video_bitrate_kbps,
                    stream_max_bitrate_kbps,
                    &stream_cfg.rate_control,
                    stream_gop,
                    settings.studio.encoder,
                    requested_stream_codec,
                )
            });
            let encoded_stream = EncodedStreamSink::with_encoder_configured(
                Box::new(stream_outputs),
                encoder,
                video.width as usize,
                video.height as usize,
                settings.studio.fps,
                stream_video_bitrate_kbps,
                stream_max_bitrate_kbps,
                &stream_cfg.rate_control,
                stream_gop,
                dynamic_stream_bitrate,
                stream_audio_override.clone(),
                Some(whip_feedback.clone()),
            );
            live_encoder_label = Some(encoded_stream.encoder_label().to_owned());
            session.add_sink(Box::new(encoded_stream));
        }
    } else if !program.0.is_empty() {
        let video = session.encoder_config();
        let encoder = live_encoder.unwrap_or_else(|| {
            LiveVideoEncoder::open_codec_configured(
                video.width as usize,
                video.height as usize,
                settings.studio.fps,
                stream_video_bitrate_kbps,
                stream_max_bitrate_kbps,
                &stream_cfg.rate_control,
                stream_gop,
                settings.studio.encoder,
                requested_stream_codec,
            )
        });
        let encoded = EncodedStreamSink::with_encoder_configured(
            Box::new(program),
            encoder,
            video.width as usize,
            video.height as usize,
            settings.studio.fps,
            stream_video_bitrate_kbps,
            stream_max_bitrate_kbps,
            &stream_cfg.rate_control,
            stream_gop,
            dynamic_stream_bitrate,
            stream_audio_override.clone(),
            Some(whip_feedback.clone()),
        );
        live_encoder_label = Some(encoded.encoder_label().to_owned());
        session.add_sink(Box::new(encoded));
    }
    if !endpoints.is_empty() {
        let enc_tag = live_encoder_label.as_deref().unwrap_or("H.264");
        if live_dests == endpoints.len() {
            if live_dests == 1 {
                backend.push_str(&format!("; streaming ({enc_tag}/AAC)"));
            } else {
                backend.push_str(&format!(
                    "; simulcasting to {live_dests} destinations ({enc_tag}/AAC)"
                ));
            }
        } else if live_dests > 0 {
            backend.push_str(&format!(
                "; simulcasting ({live_dests}/{} destinations live, {enc_tag}/AAC)",
                endpoints.len()
            ));
        } else {
            backend.push_str("; stream unavailable");
        }
    }

    // The frame rate is a runtime value: any positive rate works and the
    // machine and the encoder bound it, never a product ceiling.
    let mut audio_dsp_state = AudioMixDspState::default();
    let lookahead_frames = audio_dsp.try_lookahead_frames()?;
    let align_app_voice = applications.is_some() && audio_dsp.voice_chain.is_some();
    let mut app_delays = Vec::<std::collections::VecDeque<f32>>::new();
    let mut program_aligner = LiveAudioTimelineAligner::new(
        lookahead_frames,
        audio_dsp.sync_offset_ms,
        audio_dsp.channel_count,
        audio_dsp.sample_rate,
    );
    let mut stream_aligner = LiveAudioTimelineAligner::new(
        lookahead_frames,
        audio_dsp.sync_offset_ms,
        audio_dsp.channel_count,
        audio_dsp.sample_rate,
    );
    let extra_track_ids = studio_extra_audio_track_ids(runtime_reg.as_ref());
    let mut extra_track_aligners: std::collections::BTreeMap<u64, ExtraTrackTimelineAligner> =
        extra_track_ids
            .iter()
            .copied()
            .map(|tid| {
                let is_vod_archive =
                    audio_dsp.vod_track_enabled && tid == audio_dsp.vod_track_index;
                let aligner = if is_vod_archive {
                    ExtraTrackTimelineAligner::new_pre_delayed(
                        lookahead_frames,
                        audio_dsp.sync_offset_ms,
                        audio_dsp.channel_count,
                        audio_dsp.sample_rate,
                    )
                } else {
                    ExtraTrackTimelineAligner::new(
                        lookahead_frames,
                        audio_dsp.sync_offset_ms,
                        audio_dsp.channel_count,
                        audio_dsp.sample_rate,
                    )
                };
                (tid, aligner)
            })
            .collect();
    let mut held_levels: std::collections::BTreeMap<u64, (f32, f32)> = Default::default();
    let vcam_enabled = settings.guided.is_none() && runtime_reg
        .as_ref()
        .and_then(|r| r.get_bool("output.virtual_camera_enabled").ok())
        .unwrap_or(false);
    let vcam_source_setting = runtime_reg
        .as_ref()
        .and_then(|r| r.get_text("output.virtual_camera_source").ok())
        .unwrap_or_else(|| "program".to_owned());
    let vcam_scene_setting = runtime_reg
        .as_ref()
        .and_then(|r| r.get_text("output.virtual_camera_scene").ok())
        .unwrap_or_default();
    let initial_vcam_feed = super::program_camera::FeedSource::from_settings(
        &vcam_source_setting,
        &vcam_scene_setting,
    );
    // A camera failure must never unwind the recorder. One feed is shared
    // by simultaneous recording and streaming workers and detached on errors.
    let control = control.or_else(|| vcam_enabled.then(|| Arc::new(Mutex::new(LiveCaptureControl::default()))));
    struct Attachment(Arc<Mutex<LiveCaptureControl>>, bool);
    impl Drop for Attachment {
        fn drop(&mut self) {
            let mut ctrl = self.0.lock().unwrap_or_else(|e| e.into_inner());
            ctrl.program_recorders -= usize::from(self.1);
            ctrl.program_producers -= 1;
            if ctrl.program_producers == 0 {
                ctrl.track_levels.clear();
                ctrl.loudness_meters.clear();
                ctrl.latest_metrics = None;
                ctrl.latest_program_frame = None;
                ctrl.latest_program_audio.clear();
                ctrl.latest_monitor_audio.clear();
            }
            ctrl.camera.detach();
        }
    }
    let _attachment = control.as_ref().map(|ctrl| {
        let mut held = ctrl.lock().unwrap_or_else(|e| e.into_inner());
        held.program_recorders += usize::from(role != Output::Stream);
        held.program_producers += 1;
        let (_, existing_preview, _) = held.camera.feed_source();
        if let Some(settings) = runtime_reg.as_ref() {
            held.camera.set_ring_capacity(settings);
        }
        held.camera.set_feed_source(initial_vcam_feed.clone(), existing_preview);
        held.camera.attach(vcam_enabled, settings);
        Attachment(ctrl.clone(), role != Output::Stream)
    });

    let fps = settings.studio.fps;
    let interval = Duration::from_nanos(1_000_000_000 / fps as u64);
    let mut count = 0u64;
    // Discard any audio buffered while sinks, encoders, or live stream handshakes
    // were initializing so Frame 1 starts aligned with `pts = 0` and never dumps
    // seconds of pre-start PCM into the first live packet. If a slow stream
    // handshake filled the loopback queue before Frame 1 began, reopen the
    // capture fresh so active recording starts with a clean queue.
    if audio.as_mut().is_some_and(|input| input.read_inputs().is_err()) {
        drop(audio.take());
        let mut fresh = AudioSource::open_selected_with_mic(
            if enable_loopback {
                &studio_desktop_selectors
            } else {
                &[]
            },
            !audio_dsp.mic_1_disabled,
            enable_loopback,
            mic_device.as_deref(),
            audio_dsp.channel_count,
            audio_dsp.desktop_sync_offset_ms,
        )?;
        let _ = fresh.read_inputs();
        audio = Some(fresh);
    }
    // The input container also exists for a video-only scene. Only an
    // open device or application feed is expected to supply live samples.
    let live_audio_input = applications.is_some() || audio.as_ref().is_some_and(AudioSource::has_input);
    if let Some(note) = audio.as_ref().and_then(AudioSource::backend_note) {
        backend.push_str("; ");
        backend.push_str(&note);
    }
    let start = Instant::now();
    if settings.automation.start || settings.automation.crop {
        pause.lock().map_err(|_| "Recording clock unavailable")?.begin_recording(start);
    }
    let mut prev_canvas: Option<Arc<Frame>> = None;
    let mut idle_since_ms: Option<u64> = None;
    let mut last_window_probe_ms: Option<u64> = None;
    let mut os_window_title = String::new();
    let mut os_window_process = String::new();
    let mut ad_skip_tracker = LiveAdSkipTracker::with_thresholds(
        ad_skip_debounce,
        ad_skip_analysis,
        ad_skip_offline,
        auto_skip_ads,
        auto_chapter_markers,
    );
    let mut chapter_markers: Vec<CaptureChapterMarker> = Vec::new();
    let mut step_iters = 0u64;
    let mut program_clock = ProgramClock::default();
    let file_recording = role == Output::Recording
        && !live_audio_input
        && settings.studio.timing.eq_ignore_ascii_case("cfr");
    let mut delay_applied: Option<(u64, usize)> = None;
    let mut applied_filters: Option<Arc<SourceFilters>> = None;
    let mut scroll_applied: Option<(u64, u64, std::collections::BTreeMap<String, u64>, usize)> =
        None;
    while !stop.load(Ordering::Relaxed) || (count == 0 && step_iters < 4) {
        if role == Output::Stream && count == 0 && stop.load(Ordering::Acquire) {
            return Err("Stream start cancelled".into());
        }
        step_iters += 1;
        let tick = Instant::now();
        let file_rate = (file_recording
            && session.active_transition.is_none()
            && session.scenes().active_scene().is_some_and(file_scene))
        .then_some(fps);
        let wall_ms = u64::try_from(start.elapsed().as_millis())
            .map_err(|_| "Recording duration exceeds the millisecond clock")?;
        let pts = program_clock.advance(wall_ms, file_rate);
        clock.store(pts + input_offset, Ordering::Relaxed);
        if last_window_probe_ms.is_none_or(|prev| pts.saturating_sub(prev) >= 200) {
            last_window_probe_ms = Some(pts);
            if let Some((fg_title, fg_process)) = devices::active_window_info() {
                os_window_title = fg_title;
                os_window_process = fg_process;
            }
        }
        let (tracks, solo_tracks, track_balance) = if let Some(control) = &control {
            let control = control.lock().map_err(|_| "Capture control lock failed".to_string())?;
            if let Some(update) = &control.source_filters {
                if !applied_filters.as_ref().is_some_and(|old| Arc::ptr_eq(old, update)) {
                    audio_dsp.apply_source_filters(update);
                    applied_filters = Some(Arc::clone(update));
                }
            }
            (
                control.tracks.clone(),
                control.solo_tracks.clone(),
                control.track_balance.clone(),
            )
        } else {
            (
                initial_tracks.clone(),
                initial_solo.clone(),
                initial_balance.clone(),
            )
        };
        let update = mailbox.as_ref().and_then(|slot| slot.lock().unwrap_or_else(|p| p.into_inner()).take());
        if let Some(update) = update {
            let previous = session.scenes().active_scene().cloned();
            let mut scenes = update.scenes;
            let name = scenes.active_scene().ok_or("No active scene")?.name.clone();
            let from = previous.as_ref().and_then(|s| scenes.scenes.iter().position(|old| old.name == s.name));
            if let (Some(i), Some(scene)) = (from, previous) {
                if i != scenes.active {
                    // Keep the exact outgoing canvas, including automatic display layers.
                    scenes.scenes[i] = scene;
                }
            }
            *session.scenes_mut() = scenes;
            resize_active_scene_canvas(session.scenes_mut(), pinned_canvas.0, pinned_canvas.1);
            scene_notes.extend(register_scene_sources(
                &mut session,
                settings,
                &clock,
                pre_resolved_display,
                &stop,
                runtime_reg.as_ref(),
            )?);
            delay_applied = None;
            scroll_applied = None;
            if auto_chapter_markers {
                chapter_markers.push(CaptureChapterMarker {
                    pts_ms: pts,
                    label: format!("Scene: {name}"),
                    kind: "scene_change".into(),
                });
            }
            if let (Some(index), Some(effect)) = (from, update.effect) {
                session.begin_transition(index, effect, pts);
            } else if from != Some(session.scenes().active) {
                session.active_transition = None;
            }
        }
        // A delay set while the capture runs reaches the compositor here, on
        // the next frame.
        apply_render_delay(session.registry_mut(), &delay_control, &mut delay_applied);
        // A scroll, a pause or a reset set while the capture runs reaches the
        // compositor here too, on the next frame.
        apply_scroll(session.registry_mut(), &scroll_control, &mut scroll_applied);
        let (loopback_chunk, mut mic_chunk) =
            audio.as_mut().map(AudioSource::read_inputs).transpose()?.unwrap_or_default();
        let mut app_meters = std::collections::BTreeMap::new();
        let app_frame = if let Some(app) = &mut applications {
            app.read_with_balance(
                pts,
                mic_chunk.take(),
                &tracks,
                &solo_tracks,
                &track_balance,
                |id, label, block| {
                    if let Some(reading) = filter_application_loudness(
                        id,
                        label,
                        block,
                        &audio_dsp,
                        &mut audio_dsp_state,
                    )? {
                        app_meters.insert(id, reading);
                    }
                    Ok(())
                },
            )?
        } else {
            None
        };
        let mixed = mix_scene_audio_with_balance(
            &mut session,
            pts + input_offset,
            loopback_chunk,
            mic_chunk,
            &tracks,
            &solo_tracks,
            &track_balance,
            &audio_dsp,
            &mut audio_dsp_state,
            app_frame.as_ref(),
        )?;
        let effective_sync_ms = mixed.effective_sync_offset_ms;
        let sync_smoothing_ms = mixed.sync_smoothing_ms;
        program_aligner.update_sync_offset_ms(effective_sync_ms, sync_smoothing_ms)?;
        stream_aligner.update_sync_offset_ms(effective_sync_ms, sync_smoothing_ms)?;
        for aligner in extra_track_aligners.values_mut() {
            aligner.update_sync_offset_ms(effective_sync_ms, sync_smoothing_ms)?;
        }
        let mix_channels = audio_dsp.channel_count.max(1);
        let raw_samples = mixed.program.as_ref().map_or(0, |audio| audio.samples.len());
        let mut aligned_extra_tracks = std::collections::BTreeMap::new();
        let align_app_sync = applications.is_some()
            && (align_app_voice || effective_sync_ms.abs() > 1e-6);
        let (
            aligned_program,
            aligned_stream,
            app_stream_override,
            chunk,
            stream_bytes,
            vod_replay_bytes,
        ) = if align_app_sync {
            let program = match mixed.program {
                Some(c) => program_aligner.align_chunk(c)?,
                None => None,
            };
            let stream = match mixed.stream_override {
                Some(c) => stream_aligner.align_chunk(c)?,
                None => None,
            };
            let chunk = program.as_ref().map(|(_, c)| c.clone());
            let stream_chunk = stream.as_ref().map(|(_, c)| c.clone());
            let bytes = stream_chunk.as_ref().map(super::encoder::audio_packet_bytes);
            (program, stream, stream_chunk, chunk, bytes, None)
        } else if applications.is_some() {
            let chunk = mixed.program.filter(|_| app_frame.is_some());
            let stream_bytes = mixed
                .stream_override
                .as_ref()
                .map(super::encoder::audio_packet_bytes);
            (None, None, mixed.stream_override, chunk, stream_bytes, None)
        } else {
            let raw_block_frames = mixed
                .program
                .as_ref()
                .map_or(0, |c| c.samples.len() / mix_channels);
            if raw_block_frames > 0 && !extra_track_aligners.is_empty() {
                for (&tid, aligner) in extra_track_aligners.iter_mut() {
                    if let Some(aligned_chunk) =
                        aligner.process_block(mixed.recorded_tracks.get(&tid), raw_block_frames)?
                    {
                        aligned_extra_tracks.insert(tid, aligned_chunk);
                    }
                }
            }
            let aligned_program = match mixed.program {
                Some(c) => program_aligner.align_chunk(c)?,
                None => None,
            };
            let aligned_stream = match mixed.stream_override {
                Some(c) => stream_aligner.align_chunk(c)?,
                None => None,
            };
            let chunk = aligned_program.as_ref().map(|(_, c)| c.clone());
            let stream_bytes = aligned_stream
                .as_ref()
                .map(|(_, c)| super::encoder::audio_packet_bytes(c));
            let vod_replay_bytes = replay_archive_bytes(
                &audio_dsp, &aligned_extra_tracks, stream_bytes.as_deref(),
            );
            (
                aligned_program,
                aligned_stream,
                None,
                chunk,
                stream_bytes,
                vod_replay_bytes,
            )
        };
        let measured_tracks = mixed.measured;
        let mut loudness_tracks = mixed.loudness;
        loudness_tracks.extend(app_meters);
        if let Ok(mut guard) = stream_audio_override.lock() {
            *guard = stream_bytes;
        }
        // Update measured per-track audio meter levels with configured decay (0.0 when silent).
        let decay = audio_dsp.meter_decay_factor;
        for (&tid, &(lvl, pk)) in &measured_tracks {
            let entry = held_levels.entry(tid).or_insert((0.0, 0.0));
            let next_lvl = if lvl >= entry.0 { lvl } else { (entry.0 * decay).max(lvl) };
            let next_pk = if pk >= entry.1 { pk } else { (entry.1 * (decay * 0.98 + 0.015)).max(pk) };
            entry.0 = if next_lvl < 0.002 { 0.0 } else { next_lvl };
            entry.1 = if next_pk < 0.002 { 0.0 } else { next_pk };
        }
        for (tid, entry) in held_levels.iter_mut() {
            if !measured_tracks.contains_key(tid) {
                entry.0 *= decay;
                entry.1 *= decay;
                if entry.0 < 0.002 {
                    entry.0 = 0.0;
                }
                if entry.1 < 0.002 {
                    entry.1 = 0.0;
                }
            }
        }

        let mut stems = match (&applications, &app_frame) {
            (Some(app), Some(signals)) => app.desk.stems(signals),
            _ => Vec::new(),
        };
        let aligned_stems;
        if align_app_voice && raw_samples > 0 {
            aligned_stems = aligned_application_stems(&mut app_delays, &stems, mixed.vod.as_deref(),
                lookahead_frames * mix_channels, raw_samples, chunk.as_ref().map_or(0, |c| c.samples.len()))?;
            stems = aligned_stems.iter().map(Vec::as_slice).collect();
        } else if let Some(vod) = &mixed.vod {
            stems.push(vod);
        }
        let replay_audio_pts = if applications.is_some() && !align_app_voice {
            pts
        } else {
            aligned_program
                .as_ref()
                .map(|(apts, _)| *apts)
                .unwrap_or(pts)
        };
        let replay_aux_packets = if replay_aux.is_some() && applications.is_none() {
            let aligned_track_ids: std::collections::BTreeSet<u64> =
                extra_track_aligners.keys().copied().collect();
            collect_live_replay_aux_packets(
                mixed.isolated_mic.as_ref(),
                mixed.isolated_desktop.as_ref(),
                &mixed.isolated_sources,
                &aligned_extra_tracks,
                &aligned_track_ids,
                vod_replay_bytes.as_deref(),
                &audio_dsp,
                replay_audio_pts,
            )
        } else {
            Vec::new()
        };
        let step_started = Instant::now();
        let frame = if align_app_voice {
            session.step_with_audio_pts_and_stems(pts, aligned_program.as_ref().map(|(at, c)| (*at, c)), &stems)?
        } else if applications.is_some() {
            session.step_with_stems(pts, chunk.as_ref(), &stems)?
        } else {
            // Queue the paired isolated-track block BEFORE stepping sinks so that
            // active packets consume it in lockstep and paused / ad-gated packets
            // discard it identically to Track 1.
            if let (Some(extra_bus), Some((_, prog_chunk))) =
                (extra_track_bus.as_ref(), aligned_program.as_ref())
            {
                let frame_count = prog_chunk.samples.len() / mix_channels;
                if frame_count > 0 {
                    if let Ok(mut guard) = extra_bus.lock() {
                        guard.push_back(ExtraTrackBlock {
                            frame_count,
                            channels: mix_channels,
                            tracks: aligned_extra_tracks,
                        });
                    }
                }
            }
            session.step_with_audio_pts(
                pts,
                aligned_program.as_ref().map(|(apts, c)| (*apts, c)),
            )?
        };
        let encode_ms = step_started.elapsed().as_millis() as u64;
        let budget_ms = (1000 / u64::from(settings.studio.fps.max(1))).max(1);
        forward_frame_observation(
            control.as_ref(),
            disc_library::capture_tray_replay::FrameObservation::new(pts, encode_ms, budget_ms, false),
        );
        // Performance monitoring: the studio session measures its own
        // segments, so each frame reports honest render, encoder and write
        // times. A picture packet that reached no sink was dropped, and a
        // step that scheduled no audio while the mixer expects channels and
        // an audio source is open is an underrun. Warnings never stop or
        // discard the recording; they are reported.
        if let Some(session) = perf.as_mut() {
            let dropped = u64::from(
                frame.video_kind != super::encoder::PacketKind::Config && frame.packets_sent == 0,
            );
            let underruns = u64::from(
                live_audio_input
                    && audio_dsp.channel_count > 0
                    && !frame.audio_scheduled
                    && stems.is_empty(),
            );
            session.frame(crate::capture_performance::FrameMetrics {
                render_ms: Some(frame.render_ms),
                encoder_ms: (frame.encoder_ms > 0.0).then_some(frame.encoder_ms),
                write_ms: Some(frame.write_ms),
                dropped_frames: dropped,
                audio_underruns: underruns,
            });
        }
        // Feed all enabled isolated auxiliary audio tracks into the shared
        // ReplayBuffer after session.step so Track 0 (Program Mix) and every
        // isolated track stay frame-accurate in one replay clip. Replay follows
        // the local recording layout when application inputs are active.
        if let Some(ref replay_ring) = replay_aux {
            if applications.is_some() {
                if let Some(program) = &chunk {
                    let mut app_packets = Vec::with_capacity(1 + stems.len());
                    app_packets.push(ReplayPacket {
                        kind: ReplayKind::Audio,
                        pts_ms: replay_audio_pts,
                        bytes: super::encoder::audio_packet_bytes(program),
                    });
                    for (index, samples) in stems.iter().enumerate() {
                        if let Ok(track_idx) = u32::try_from(index + 1) {
                            app_packets.push(ReplayPacket {
                                kind: ReplayKind::AudioAux(track_idx),
                                pts_ms: replay_audio_pts,
                                bytes: samples
                                    .iter()
                                    .flat_map(|s| ((s * 32768.0).round() as i16).to_le_bytes())
                                    .collect(),
                            });
                        }
                    }
                    push_live_replay_packets(
                        replay_ring,
                        &replay_errors,
                        control.as_ref(),
                        app_packets,
                    );
                }
            } else {
                push_live_replay_packets(
                    replay_ring,
                    &replay_errors,
                    control.as_ref(),
                    replay_aux_packets,
                );
            }
        }
        if let Some(control) = &control {
            if let Ok(ctrl) = control.lock() {
                if let Some(updated) = ctrl.ad_skip_debounce {
                    ad_skip_tracker.set_config(updated);
                }
                if let Some(updated_analysis) = ctrl.ad_skip_analysis {
                    ad_skip_tracker.set_analysis_config(updated_analysis);
                }
                if let Some(ref updated_offline) = ctrl.ad_skip_offline_thresholds {
                    ad_skip_tracker.set_offline_thresholds(updated_offline.clone());
                }
            }
        }
        // Debounced multi-cue commercial ad auto-skip & chapter boundary detection.
        let (analysis, gate_change) = ad_skip_tracker.observe_frame(
            &frame.canvas,
            prev_canvas.as_deref(),
            chunk.as_ref(),
            pts,
            &mut chapter_markers,
        );
        if let Some(gate) = gate_change {
            ad_skip_gate.store(gate, Ordering::Relaxed);
        }

        if matches!(analysis.visual, VisualKind::Static | VisualKind::Black) && !analysis.audio_active {
            idle_since_ms.get_or_insert(pts);
        } else {
            idle_since_ms = None;
        }
        let idle_ms = idle_since_ms.map_or(0, |since| pts.saturating_sub(since));
        let metrics = LiveCaptureMetrics::from_analysis_and_signal(
            pts,
            &analysis,
            idle_ms,
            Some(&frame.canvas),
            chunk.as_ref(),
        );
        // One clock drives the monitor, camera and live meters when a stream
        // and recording coexist. The remaining worker takes over on detach.
        let program = Arc::new(frame.canvas);
        let vcam_feed = control.as_ref().and_then(|control| {
            let ctrl = control.lock().ok()
                .filter(|c| role != Output::Stream || c.program_recorders == 0)?;
            ctrl.camera.is_running().then(|| ctrl.camera.feed_source())
        });
        let vcam_output = vcam_feed.map(|(feed_source, preview_scene, revision)| {
            use super::program_camera::Picture;
            let picture = match feed_source {
                super::program_camera::FeedSource::Program => {
                    let scene_name = session
                        .scenes()
                        .active_scene()
                        .map(|s| s.name.clone())
                        .unwrap_or_default();
                    Ok(Picture::Composed(program.clone(), scene_name))
                }
                super::program_camera::FeedSource::Preview
                | super::program_camera::FeedSource::Scene(_) => {
                    feed_source
                        .resolve_scene_index(session.scenes(), preview_scene.as_deref())
                        .and_then(|idx| {
                            let scene = &session.scenes().scenes[idx];
                            let scene_name = scene.name.clone();
                            if idx == session.scenes().active && !session.in_transition() {
                                Ok(Picture::Composed(program.clone(), scene_name))
                            } else if idx != session.scenes().active && scene.layers.iter().any(|layer| {
                                layer.visible && matches!(layer.source.kind, SourceKind::MediaFile |
                                    SourceKind::Image | SourceKind::ImageSlideshow | SourceKind::Browser | SourceKind::Srt |
                                    SourceKind::Rist | SourceKind::NetworkStream | SourceKind::WhepStream)
                            }) {
                                Ok(Picture::Separate(scene.clone()))
                            } else {
                                session
                                    .render_scene_frame(idx, pts)
                                    .map(|rendered| Picture::Composed(Arc::new(rendered), scene_name))
                            }
                        })
                }
            };
            (picture, revision)
        });
        if let Some(control) = &control {
            let mut automatic = None;
            if let Some(mut ctrl) = control.lock().ok()
                .filter(|c| role != Output::Stream || c.program_recorders == 0) {
                ctrl.latest_metrics = Some(metrics.clone());
                ctrl.track_levels = held_levels.clone();
                ctrl.loudness_meters = loudness_tracks.clone();
                if let Some((picture, revision)) = vcam_output {
                    ctrl.camera.publish(picture, fps, revision);
                }
                ctrl.latest_program_frame = Some(program.clone());
                ctrl.program_policy = Some(frame.policy);
                let mut live_audio_tracks: Vec<Vec<i16>> = Vec::new();
                if let (Some(app), Some(signals), Some(stream)) = (&applications, &app_frame, &app_stream_override) {
                    // The separate live delivery backend consumes these buses.
                    // Keep private program/VOD material out of its feed.
                    live_audio_tracks.push(stream.samples.clone());
                    if !app.desk.mic { live_audio_tracks.push(Vec::new()); }
                    live_audio_tracks.extend(app.desk.stream_channels(signals));
                } else if let Some(ref prog) = chunk {
                    live_audio_tracks.push(prog.samples.clone());
                }
                if applications.is_none() {
                    if let Some(ref mic_iso) = mixed.isolated_mic {
                        if live_audio_tracks.is_empty() {
                            live_audio_tracks.push(mic_iso.samples.clone());
                        }
                        live_audio_tracks.push(mic_iso.samples.clone());
                    }
                    if let Some(ref vod_iso) = aligned_stream.as_ref().map(|(_, c)| c) {
                        while live_audio_tracks.len() < 2 {
                            live_audio_tracks.push(Vec::new());
                        }
                        live_audio_tracks.push(vod_iso.samples.clone());
                    }
                    if let Some(ref desk_iso) = mixed.isolated_desktop {
                        while live_audio_tracks.len() < 3 {
                            live_audio_tracks.push(Vec::new());
                        }
                        live_audio_tracks.push(desk_iso.samples.clone());
                    }
                    if !mixed.isolated_sources.is_empty() {
                        while live_audio_tracks.len() < 4 {
                            live_audio_tracks.push(Vec::new());
                        }
                        for (tid, src_iso) in &mixed.isolated_sources {
                            let slot = usize::try_from(*tid).unwrap_or(live_audio_tracks.len());
                            while live_audio_tracks.len() < slot {
                                live_audio_tracks.push(Vec::new());
                            }
                            if slot == live_audio_tracks.len() {
                                live_audio_tracks.push(src_iso.samples.clone());
                            } else {
                                live_audio_tracks[slot] = src_iso.samples.clone();
                            }
                        }
                    }
                }
                if live_audio_tracks.iter().any(|t| !t.is_empty()) {
                    let frame = LiveProgramAudioFrame {
                        pts_ms: replay_audio_pts,
                        sample_rate: audio_dsp.sample_rate,
                        channels: audio_dsp.channel_count as u16,
                        tracks: live_audio_tracks,
                    };
                    if ctrl.latest_program_audio.len() >= 32 {
                        ctrl.latest_program_audio.pop_front();
                    }
                    ctrl.latest_program_audio.push_back(frame.clone());
                    // Preview monitoring carries the exact aligned program mix
                    // (same balance/pan/mono downmix, same sync offset, and same
                    // timestamps as recording and streaming) unless monitoring
                    // is explicitly disabled.
                    if audio_dsp.monitoring_enabled {
                        let monitor_tracks = if let Some(ref prog) = chunk {
                            vec![prog.samples.clone()]
                        } else {
                            frame.tracks.clone()
                        };
                        if ctrl.latest_monitor_audio.len() >= 32 {
                            ctrl.latest_monitor_audio.pop_front();
                        }
                        ctrl.latest_monitor_audio.push_back(LiveProgramAudioFrame {
                            pts_ms: replay_audio_pts,
                            sample_rate: audio_dsp.sample_rate,
                            channels: audio_dsp.channel_count as u16,
                            tracks: monitor_tracks,
                        });
                    }
                }
                ctrl.chapter_markers = chapter_markers.clone();
                ctrl.ads_skipped_frames = ad_skip_tracker.ads_skipped_frames();
                if !os_window_title.is_empty() || !os_window_process.is_empty() {
                    ctrl.window_title = os_window_title.clone();
                    ctrl.window_process = os_window_process.clone();
                }
                // Use only the real tracked foreground window (or an explicit
                // observation override); never fabricate a window title from
                // the active scene name.
                let title = ctrl.window_title.clone();
                let process = ctrl.window_process.clone();
                let tod_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| (d.as_millis() as u64) % 86_400_000)
                    .unwrap_or(0);
                let obs = metrics.to_observation(&title, &process, tod_ms);
                if ctrl.automatic_job.upgrade().is_none() {
                    if let Some((switcher, prepare)) = ctrl.auto_switcher.as_mut() {
                        if let Some(switch) = switcher.evaluate(&obs) {
                            let token = Arc::new(());
                            automatic = Some((switch, *prepare, token.clone(), ctrl.selected_transition.clone()));
                            ctrl.automatic_job = Arc::downgrade(&token);
                        }
                    }
                }
            }
            if let Some((switch, prepare, token, selected)) = automatic {
                // A slow disk or video decoder must not block the live frame clock.
                let weak = Arc::downgrade(control);
                let worker = thread::Builder::new().name("scene-media".into()).spawn(move || {
                    let result = (|| -> R<_> {
                        let mut scenes = super::scene::SceneSet::load()?;
                        let index = scenes.scenes.iter().position(|s| s.name == switch.scene)
                            .ok_or_else(|| format!("Unknown scene {}", switch.scene))?;
                        let effect = prepare(&scenes.scenes[index], &selected)?;
                        scenes.active = index;
                        Ok((scenes, effect))
                    })();
                    let Some(control) = weak.upgrade() else { return };
                    let mut ctrl = control.lock().unwrap_or_else(|p| p.into_inner());
                    // A newer manual take, a profile change or an ended recording wins.
                    if !ctrl.automatic_job.ptr_eq(&Arc::downgrade(&token))
                        || !ctrl.listeners.iter().any(|w| w.strong_count() > 0) {
                        return;
                    }
                    match result {
                        Ok((scenes, effect)) => {
                            ctrl.publish_scenes(&scenes, Some(effect));
                            ctrl.pending_scene_switches.push(switch);
                            ctrl.transition_error = None;
                        }
                        Err(error) => ctrl.transition_error = Some(error),
                    }
                });
                if let Err(error) = worker {
                    control.lock().unwrap_or_else(|p| p.into_inner()).transition_error = Some(error.to_string());
                }
            }
        }
        prev_canvas = Some(program);
        if frame.video_kind != super::encoder::PacketKind::Config {
            count += 1;
            frames.store(count, Ordering::Relaxed);
            if count == 1 && role != Output::Stream {
                let _ = ready.try_send(());
            }
            if awaiting_picture {
                if destination_failures.iter().all(|(_, e)| e.lock().map_or(true, |e| e.is_some())) {
                    let reason = destination_failures.iter().find_map(|(_, slot)| {
                        slot.lock().ok()?.as_deref()?.strip_prefix("SRT_RETRYABLE: ").map(str::to_owned)
                    }).unwrap_or_else(|| "output rejected the stream".into());
                    return Err(format!("No streaming destination accepted the first frame. {reason}"));
                }
                // A hardware encoder can buffer several input pictures.
                // Report startup only after a destination has taken video.
                if delivered.load(Ordering::Acquire) {
                    awaiting_picture = false;
                    let _ = ready.send(());
                }
            }
        }
        let spent = tick.elapsed();
        if spent < interval {
            thread::sleep(interval - spent);
        }
    }
    let gated_at_stop = ad_skip_gate.load(Ordering::Acquire)
        || pause
            .lock()
            .is_ok_and(|p| p.status().state == PauseState::Paused);
    // Drain any frames held inside the lookahead limiter delay lines (both
    // program and stream/VOD/extra-track mixes) before closing sinks so zero
    // audio is lost at stop and A/V timestamps stay aligned end-to-end.
    // Never flush held lookahead audio when stopping while paused or ad-gated.
    if !gated_at_stop && (applications.is_none() || align_app_voice) {
        if let Some((tail_pts_ms, tail_chunk, tail_stream_override)) = drain_audio_dsp_tail(
            &mut audio_dsp_state,
            &audio_dsp,
            &mut program_aligner,
            &mut stream_aligner,
        )? {
            let stream_tail_bytes = tail_stream_override
                .as_ref()
                .map(super::encoder::audio_packet_bytes);
            if let Ok(mut guard) = stream_audio_override.lock() {
                *guard = stream_tail_bytes.clone();
            }
            let mut tail_tracks = std::collections::BTreeMap::new();
            if !align_app_voice && (extra_track_bus.is_some() || replay_aux.is_some()) {
                let ch = audio_dsp.channel_count.max(1);
                for (&tid, aligner) in extra_track_aligners.iter_mut() {
                    let is_vod_archive =
                        audio_dsp.vod_track_enabled && tid == audio_dsp.vod_track_index;
                    let chunk = if is_vod_archive {
                        if audio_dsp.stream_audio_track > 1 {
                            match drain_archive_tail(&mut audio_dsp_state, &audio_dsp, ch)? {
                                Some(c) => aligner.align_pre_delayed_tail(c)?,
                                None => None,
                            }
                        } else {
                            tail_stream_override.clone()
                        }
                    } else {
                        aligner.drain_tail()?
                    };
                    if let Some(c) = chunk {
                        tail_tracks.insert(tid, c);
                    }
                }
                if let Some(ref extra_bus) = extra_track_bus {
                    let tail_frames = tail_chunk.samples.len() / ch;
                    if tail_frames > 0 {
                        if let Ok(mut guard) = extra_bus.lock() {
                            guard.push_back(ExtraTrackBlock {
                                frame_count: tail_frames,
                                channels: ch,
                                tracks: tail_tracks.clone(),
                            });
                        }
                    }
                }
            }
            let mut app_tail = Vec::new();
            if align_app_voice {
                let ch = audio_dsp.channel_count;
                let vod = drain_archive_tail(&mut audio_dsp_state, &audio_dsp, ch)?
                    .map(|audio| audio.samples.into_iter().map(|s| f32::from(s) / 32768.0).collect::<Vec<_>>());
                app_tail = aligned_application_stems(&mut app_delays, &[], vod.as_deref(),
                    lookahead_frames * ch, lookahead_frames * ch, tail_chunk.samples.len())?;
                let stems = app_tail.iter().map(Vec::as_slice).collect::<Vec<_>>();
                session.flush_audio_with_stems(tail_pts_ms, &tail_chunk, &stems)?;
            } else {
                session.flush_audio(tail_pts_ms, &tail_chunk)?;
            }
            if let Some(ref replay_ring) = replay_aux {
                let mut tail_replay_packets = Vec::new();
                if align_app_voice {
                    tail_replay_packets.push(ReplayPacket {
                        kind: ReplayKind::Audio, pts_ms: tail_pts_ms,
                        bytes: super::encoder::audio_packet_bytes(&tail_chunk),
                    });
                    for (index, stem) in app_tail.iter().enumerate() {
                        tail_replay_packets.push(ReplayPacket {
                            kind: ReplayKind::AudioAux(u32::try_from(index + 1).map_err(|e| e.to_string())?),
                            pts_ms: tail_pts_ms,
                            bytes: stem.iter().flat_map(|s| ((s * 32768.0).round() as i16).to_le_bytes()).collect(),
                        });
                    }
                } else if let Some(vod_bytes) = replay_archive_bytes(
                    &audio_dsp, &tail_tracks, stream_tail_bytes.as_deref(),
                ) {
                    tail_replay_packets.push(ReplayPacket {
                        kind: ReplayKind::AudioAux(2),
                        pts_ms: tail_pts_ms,
                        bytes: vod_bytes,
                    });
                }
                for (tid, chunk) in tail_tracks {
                    if audio_dsp.vod_track_enabled && tid == audio_dsp.vod_track_index {
                        continue;
                    }
                    if let Some(kind) = replay_aux_kind_for_studio_track(tid) {
                        tail_replay_packets.push(ReplayPacket {
                            kind,
                            pts_ms: tail_pts_ms,
                            bytes: super::encoder::audio_packet_bytes(&chunk),
                        });
                    }
                }
                push_live_replay_packets(
                    replay_ring,
                    &replay_errors,
                    control.as_ref(),
                    tail_replay_packets,
                );
            }
        }
    }
    ad_skip_gate.store(false, Ordering::Release);
    // If `session.finish()` fails, `trailing_markers` (a `LiveSessionGuard`)
    // drops automatically, marking the session stopped and clearing `CURRENT`.
    session.finish()?;
    drop(session);
    #[cfg(windows)]
    if trailing_markers.is_some() {
        // Only this writer uses the platform MP4 muxer. Release its file
        // handle before cleaning the output and embedding live chapters.
        live_chapter_markers::clear_recording_identifiers(&output)?;
    }
    let mut chapters_sidecar = None;
    let mut warnings = Vec::new();
    // Close the performance record: the diagnostic summary rides next to
    // the media when the operator asked for one, and a monitoring error
    // never reaches back into the recording. Its warnings join the
    // recording's warnings so they surface where the capture reports them.
    if let Some(session) = perf.as_mut() {
        let summary = session.finish((role != Output::Stream).then_some(output.as_path()));
        if let Some(history) = summary
            .get("warnings")
            .and_then(|warnings| warnings.get("history"))
            .and_then(|history| history.as_array())
        {
            for item in history {
                if let Some(text) = item.get("message").and_then(|message| message.as_str()) {
                    if !text.is_empty() {
                        warnings.push(text.to_owned());
                    }
                }
            }
        }
    }
    if role != Output::Stream && auto_chapter_markers && !chapter_markers.is_empty() {
        let sidecar = output.with_extension("chapters.json");
        let entries: Vec<serde_json::Value> = chapter_markers
            .iter()
            .map(|m| {
                serde_json::json!({
                    "pts_ms": m.pts_ms,
                    "label": m.label,
                    "kind": m.kind,
                })
            })
            .collect();
        let payload = serde_json::json!({
            "recording": output.file_name().and_then(|s| s.to_str()).unwrap_or(""),
            "ads_skipped_frames": ad_skip_tracker.ads_skipped_frames(),
            "chapters": entries,
        });
        match serde_json::to_string_pretty(&payload)
            .map_err(|e| e.to_string())
            .and_then(|text| std::fs::write(&sidecar, text).map_err(|e| e.to_string()))
        {
            Ok(()) => chapters_sidecar = Some(sidecar),
            Err(reason) => warnings.push(format!(
                "the chapter sidecar beside {} was not written: {reason}",
                output.display()
            )),
        }
    }
    if let Some(guard) = trailing_markers {
        guard.finalize(&output)?;
    }

    let failed_notes: Vec<String> = destination_failures
        .iter()
        .filter_map(|(label, slot)| {
            let err = slot.lock().ok().and_then(|f| f.clone())?;
            if destination_failures.len() == 1 {
                Some(err)
            } else {
                Some(format!("{label}: {err}"))
            }
        })
        .collect();
    warnings.extend(scene_notes);
    let stream_failure = (!failed_notes.is_empty()).then(|| failed_notes.join(" | "));
    if let Some(reason) = &stream_failure {
        backend.push_str(&format!("; the stream stopped: {reason}"));
    }
    if let Some(reason) = replay_errors.lock().ok().and_then(|state| state.summary()) {
        backend.push_str(&format!("; {reason}"));
        warnings.push(reason);
    }
    let elapsed_ms = pause
        .lock()
        .map(|controller| controller.recorded_duration().as_millis() as u64)
        .unwrap_or_else(|_| start.elapsed().as_millis() as u64);
    // The capture is over, so the delays it carried are no longer live.
    disc_library::render_delay_filter::clear_active(&delay_control);
    // The capture is over, so the scrolls it carried are no longer live.
    disc_library::source_scroll_filter::clear_active(&scroll_control);
    Ok(StudioSummary {
        output,
        frames: count,
        duration_ms: elapsed_ms,
        backend,
        stream: if endpoints.is_empty() {
            None
        } else if endpoints.len() == 1 {
            Some(endpoints[0].clone())
        } else {
            Some(endpoints.join("; "))
        },
        stream_failure,
        chapters_sidecar,
        warnings,
    })
}

/// Collect primary + additional simulcast endpoints (separated by `;` or newline),
/// deduplicated while preserving order.
pub fn collect_stream_endpoints(primary: &str, extra: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in std::iter::once(primary).chain(extra.split(|c| c == ';' || c == '\n' || c == '\r')) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
            out.push(trimmed.to_owned());
        }
    }
    out
}

/// Strip stream key or WHIP bearer token from an endpoint URL for safe diagnostic reporting.
fn redact_stream_url(url: &str) -> String {
    if let Ok(ep) = Endpoint::parse(url) {
        match ep {
            Endpoint::Rtmp { host, port, app, .. } => format!("rtmp://{host}:{port}/{app}/***"),
            Endpoint::Rtmps { host, port, app, .. } => format!("rtmps://{host}:{port}/{app}/***"),
            Endpoint::Srt { host, port, .. } => format!("srt://{host}:{port}"),
            Endpoint::Rist { host, port, .. } => format!("rist://{host}:{port}"),
            Endpoint::Whip { secure, host, port, path, .. } => {
                let clean_path = path.split('?').next().unwrap_or("/whip");
                let scheme = if secure { "whips" } else { "whip" };
                format!("{scheme}://{host}:{port}{clean_path}")
            }
        }
    } else {
        "stream".into()
    }
}

#[derive(Clone, Debug)]
struct AudioMixDspConfig {
    enabled_tracks: Option<std::collections::BTreeSet<u64>>,
    sample_rate: u32,
    channel_count: usize,
    sync_offset_ms: i64,
    desktop_capture_enabled: bool,
    desktop_device_1: String,
    desktop_device_2: String,
    desktop_sync_offset_ms: f64,
    mic_1_disabled: bool,
    mic_2_disabled: bool,
    stream_audio_track: u64,
    vod_track_enabled: bool,
    vod_track_index: u64,
    noise_suppression_enabled: bool,
    noise_suppression_method: String,
    noise_suppression_level_db: f64,
    noise_gate_enabled: bool,
    noise_gate_close_lin: f64,
    noise_gate_open_lin: f64,
    noise_gate_attack_ms: Option<f64>,
    noise_gate_hold_ms: f64,
    noise_gate_release_ms: Option<f64>,
    expander_enabled: bool,
    expander_preset: String,
    expander_threshold_lin: f64,
    expander_ratio: f64,
    expander_attack_ms: f64,
    expander_release_ms: f64,
    expander_output_gain_lin: f64,
    expander_detector: String,
    compressor_enabled: bool,
    compressor_thresh_lin: f64,
    compressor_ratio: f64,
    compressor_attack_ms: Option<f64>,
    compressor_release_ms: Option<f64>,
    compressor_output_gain_lin: f64,
    compressor_sidechain_track: u64,
    limiter_enabled: bool,
    /// `audio.attack_ms` - the peak limiter attack time (and fallback for
    /// stages without an explicit per-stage attack setting).
    attack_ms: f64,
    /// `audio.release_ms` - the peak limiter release time (and fallback for
    /// stages without an explicit per-stage release setting).
    release_ms: f64,
    /// `audio.lookahead_ms` - the advance knowledge the limiter gets of the
    /// signal.
    lookahead_ms: f64,
    /// `audio.ceiling_db` - the loudest peak the output may reach, in decibels
    /// below full scale.
    ceiling_db: f64,
    eq_enabled: bool,
    eq_bands: Vec<ParametricEqBand>,
    source_filters: std::collections::BTreeMap<String, SourceFilterChainConfig>,
    dereverberation: crate::dereverberation::Control,
    master_balance_sync: SourceBalanceSyncConfig,
    source_balance_sync: std::collections::BTreeMap<String, SourceBalanceSyncConfig>,
    monitoring_enabled: bool,
    restoration_preset: String,
    meter_type: String,
    meter_decay_factor: f32,
    duck: Option<disc_library::audio_ducking::DuckSettings>,
    /// The live voice chain, once the user has chosen a voice setting. The
    /// chain is off until then, so the default mix keeps the output it has
    /// always had.
    voice_chain: Option<disc_library::live_voice_chain::VoiceChainSettings>,
}

/// Filter topology for a parametric equalizer biquad band (Robert Bristow-Johnson cookbook).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParametricEqFilterType {
    Off,
    HighPass,
    LowShelf,
    Peaking,
    HighShelf,
    LowPass,
}

impl ParametricEqFilterType {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "high_pass" | "highpass" | "hpf" => Self::HighPass,
            "low_shelf" | "lowshelf" => Self::LowShelf,
            "peaking" | "peak" | "bell" => Self::Peaking,
            "high_shelf" | "highshelf" => Self::HighShelf,
            "low_pass" | "lowpass" | "lpf" => Self::LowPass,
            _ => Self::Off,
        }
    }
}

/// One independently tunable band of the parametric channel equalizer.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParametricEqBand {
    #[serde(default = "default_eq_band_enabled")]
    pub enabled: bool,
    pub filter_type: ParametricEqFilterType,
    pub freq_hz: f64,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default = "default_eq_q")]
    pub q: f64,
}

fn default_eq_band_enabled() -> bool {
    true
}

fn default_eq_q() -> f64 {
    0.707
}

fn default_parametric_eq_bands() -> Vec<ParametricEqBand> {
    vec![
        ParametricEqBand {
            enabled: true,
            filter_type: ParametricEqFilterType::HighPass,
            freq_hz: 80.0,
            gain_db: 0.0,
            q: 0.707,
        },
        ParametricEqBand {
            enabled: true,
            filter_type: ParametricEqFilterType::LowShelf,
            freq_hz: 250.0,
            gain_db: 0.0,
            q: 0.707,
        },
        ParametricEqBand {
            enabled: true,
            filter_type: ParametricEqFilterType::Peaking,
            freq_hz: 2_500.0,
            gain_db: 2.5,
            q: 1.2,
        },
        ParametricEqBand {
            enabled: true,
            filter_type: ParametricEqFilterType::HighShelf,
            freq_hz: 8_000.0,
            gain_db: 0.0,
            q: 0.707,
        },
    ]
}

#[derive(Clone, Copy, Debug)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadCoeffs {
    const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    fn from_band(band: &ParametricEqBand, sample_rate: f64) -> Self {
        if !band.enabled || band.filter_type == ParametricEqFilterType::Off {
            return Self::IDENTITY;
        }
        let sr = sample_rate.max(8_000.0);
        let nyquist = sr * 0.49;
        let freq = band.freq_hz.clamp(20.0, nyquist.min(20_000.0));
        let q = band.q.clamp(0.1, 24.0);
        let gain_db = band.gain_db.clamp(-24.0, 24.0);
        let w0 = 2.0 * std::f64::consts::PI * freq / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);
        let a_amp = 10.0_f64.powf(gain_db / 40.0);

        let (b0, b1, b2, a0, a1, a2) = match band.filter_type {
            ParametricEqFilterType::Off => return Self::IDENTITY,
            ParametricEqFilterType::HighPass => (
                (1.0 + cos_w0) * 0.5,
                -(1.0 + cos_w0),
                (1.0 + cos_w0) * 0.5,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            ParametricEqFilterType::LowPass => (
                (1.0 - cos_w0) * 0.5,
                1.0 - cos_w0,
                (1.0 - cos_w0) * 0.5,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            ParametricEqFilterType::Peaking => {
                if gain_db.abs() < 1e-6 {
                    return Self::IDENTITY;
                }
                (
                    1.0 + alpha * a_amp,
                    -2.0 * cos_w0,
                    1.0 - alpha * a_amp,
                    1.0 + alpha / a_amp,
                    -2.0 * cos_w0,
                    1.0 - alpha / a_amp,
                )
            }
            ParametricEqFilterType::LowShelf => {
                if gain_db.abs() < 1e-6 {
                    return Self::IDENTITY;
                }
                let beta = 2.0 * a_amp.sqrt() * alpha;
                (
                    a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + beta),
                    2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0),
                    a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - beta),
                    (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + beta,
                    -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0),
                    (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - beta,
                )
            }
            ParametricEqFilterType::HighShelf => {
                if gain_db.abs() < 1e-6 {
                    return Self::IDENTITY;
                }
                let beta = 2.0 * a_amp.sqrt() * alpha;
                (
                    a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + beta),
                    -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0),
                    a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - beta),
                    (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + beta,
                    2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0),
                    (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - beta,
                )
            }
        };
        if a0.abs() < 1e-12 {
            return Self::IDENTITY;
        }
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        }
    }
}

/// Direct Form II Transposed per-band, per-channel state (uncapped channels).
#[derive(Clone, Debug, Default)]
struct ParametricEqState {
    z1: Vec<Vec<f64>>,
    z2: Vec<Vec<f64>>,
}

fn apply_parametric_eq(
    samples: &mut [f64],
    channels: usize,
    sample_rate: f64,
    bands: &[ParametricEqBand],
    state: &mut ParametricEqState,
) {
    let ch = channels.max(1);
    if samples.len() < ch || bands.is_empty() {
        return;
    }
    let count = bands.len();
    if state.z1.len() != count {
        state.z1.resize(count, vec![0.0; ch]);
        state.z2.resize(count, vec![0.0; ch]);
    }
    for band_idx in 0..count {
        if state.z1[band_idx].len() < ch {
            state.z1[band_idx].resize(ch, 0.0);
        }
        if state.z2[band_idx].len() < ch {
            state.z2[band_idx].resize(ch, 0.0);
        }
    }
    for (band_idx, band) in bands.iter().enumerate() {
        if !band.enabled || band.filter_type == ParametricEqFilterType::Off {
            continue;
        }
        let c = BiquadCoeffs::from_band(band, sample_rate);
        if (c.b0 - 1.0).abs() < 1e-12
            && c.b1.abs() < 1e-12
            && c.b2.abs() < 1e-12
            && c.a1.abs() < 1e-12
            && c.a2.abs() < 1e-12
        {
            continue;
        }
        let z1 = &mut state.z1[band_idx];
        let z2 = &mut state.z2[band_idx];
        for frame in samples.chunks_exact_mut(ch) {
            for k in 0..ch {
                let x = frame[k];
                let y = c.b0 * x + z1[k];
                z1[k] = c.b1 * x - c.a1 * y + z2[k];
                z2[k] = c.b2 * x - c.a2 * y;
                frame[k] = y;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct SourceFilters {
    chains: std::collections::BTreeMap<String, SourceFilterChainConfig>,
    dereverberation: crate::dereverberation::Control,
}

pub fn parse_source_filters(raw: &str) -> R<SourceFilters> {
    let (chains, dereverberation) = crate::dereverberation::split_filters(raw)?;
    let chains = serde_json::from_value(chains)
        .map_err(|e| format!("Invalid audio.source_filters_json: {e}"))?;
    Ok(SourceFilters {
        chains,
        dereverberation,
    })
}

/// Independent per-source filter chain (`audio.source_filters_json`),
/// keyed by source ID (`"desktop"`, `"mic"`, `"track:N"`, or scene audio source ID).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SourceFilterChainConfig {
    pub gain_db: f64,
    pub invert_polarity: bool,
    pub noise_suppression_enabled: bool,
    pub noise_suppression_method: String,
    pub noise_suppression_level_db: f64,
    pub noise_gate_enabled: bool,
    pub noise_gate_close_db: f64,
    pub noise_gate_open_db: f64,
    pub noise_gate_attack_ms: f64,
    pub noise_gate_hold_ms: f64,
    pub noise_gate_release_ms: f64,
    pub expander_enabled: bool,
    pub expander_preset: String,
    pub expander_threshold_db: f64,
    pub expander_ratio: f64,
    pub expander_attack_ms: f64,
    pub expander_release_ms: f64,
    pub expander_output_gain_db: f64,
    pub expander_detector: String,
    pub eq_enabled: bool,
    pub eq_bands: Vec<ParametricEqBand>,
    pub compressor_enabled: bool,
    pub compressor_threshold_db: f64,
    pub compressor_ratio: f64,
    pub compressor_attack_ms: f64,
    pub compressor_release_ms: f64,
    pub compressor_output_gain_db: f64,
    pub limiter_enabled: bool,
    pub limiter_ceiling_db: f64,
    pub limiter_attack_ms: f64,
    pub limiter_release_ms: f64,
    /// Whether the live loudness filter runs on this source.
    pub loudness_enabled: bool,
    /// The loudness the live loudness filter brings the source to, in LUFS.
    pub loudness_target_lufs: f64,
    /// The true-peak ceiling the live loudness filter holds the source under,
    /// in dBTP.
    pub loudness_ceiling_dbtp: f64,
    /// The gain response time constant of the live loudness filter, in
    /// milliseconds.
    pub loudness_response_ms: f64,
    /// Whether the live loudness filter is bypassed: the source passes
    /// through untouched while its meters keep reading.
    pub loudness_bypass: bool,
    /// BS.1770-6 Annex 3 speaker positions in the source's interleaved PCM
    /// order. Advanced layouts provide one position per channel.
    pub loudness_channel_positions:
        Option<Vec<disc_library::audio_restoration::LoudnessChannelPosition>>,
    /// The rendering context for object-based audio already rendered to PCM.
    pub loudness_render_context: Option<crate::planner::LiveLoudnessRenderContext>,
}

impl Default for SourceFilterChainConfig {
    fn default() -> Self {
        Self {
            gain_db: 0.0,
            invert_polarity: false,
            noise_suppression_enabled: false,
            noise_suppression_method: "adaptive".into(),
            noise_suppression_level_db: -30.0,
            noise_gate_enabled: false,
            noise_gate_close_db: -45.0,
            noise_gate_open_db: -32.0,
            noise_gate_attack_ms: 25.0,
            noise_gate_hold_ms: 200.0,
            noise_gate_release_ms: 150.0,
            expander_enabled: false,
            expander_preset: "expander".into(),
            expander_threshold_db: -40.0,
            expander_ratio: 2.0,
            expander_attack_ms: 10.0,
            expander_release_ms: 50.0,
            expander_output_gain_db: 0.0,
            expander_detector: "rms".into(),
            eq_enabled: false,
            eq_bands: Vec::new(),
            compressor_enabled: false,
            compressor_threshold_db: -18.0,
            compressor_ratio: 4.0,
            compressor_attack_ms: 6.0,
            compressor_release_ms: 60.0,
            compressor_output_gain_db: 0.0,
            limiter_enabled: false,
            limiter_ceiling_db: -1.0,
            limiter_attack_ms: 1.0,
            limiter_release_ms: 60.0,
            loudness_enabled: false,
            loudness_target_lufs: -23.0,
            loudness_ceiling_dbtp: -1.0,
            loudness_response_ms: 400.0,
            loudness_bypass: false,
            loudness_channel_positions: None,
            loudness_render_context: None,
        }
    }
}

struct SourceFilterChainState {
    dereverberation: Option<disc_library::audio_dereverberation::Processor>,
    ns_band_floor: [f64; 4],
    ns_band_env: [f64; 4],
    ns_band_gain: [f64; 4],
    ns_lp1: Vec<f64>,
    ns_lp2: Vec<f64>,
    ns_lp3: Vec<f64>,
    ns_initialized: bool,
    gate_open: bool,
    gate_hold_remaining: usize,
    gate_gain: f64,
    exp_rms_sq: f64,
    exp_gain_db: f64,
    eq_state: ParametricEqState,
    comp_gain_db: f64,
    limiter_gain_db: f64,
    /// The live loudness filter, once a source turns it on.
    loudness: Option<crate::planner::LiveLoudnessNormalizer>,
    /// The readings the live loudness filter last produced, for the meters.
    loudness_reading: crate::planner::LiveLoudnessReading,
}

impl Default for SourceFilterChainState {
    fn default() -> Self {
        Self {
            dereverberation: None,
            ns_band_floor: [1e-4; 4],
            ns_band_env: [0.0; 4],
            ns_band_gain: [1.0; 4],
            ns_lp1: Vec::new(),
            ns_lp2: Vec::new(),
            ns_lp3: Vec::new(),
            ns_initialized: false,
            gate_open: false,
            gate_hold_remaining: 0,
            gate_gain: 0.0,
            exp_rms_sq: 0.0,
            exp_gain_db: 0.0,
            eq_state: ParametricEqState::default(),
            comp_gain_db: 0.0,
            limiter_gain_db: 0.0,
            loudness: None,
            loudness_reading: crate::planner::LiveLoudnessReading::default(),
        }
    }
}

/// Apply the per-source brickwall peak limiter in the filter chain's PCM16
/// amplitude domain (32768 = full scale, per docs/live-loudness.md). Returns
/// the configured linear ceiling `32768 * 10^(dB/20)`.
fn apply_source_peak_limiter(
    buf: &mut [f64],
    ch: usize,
    cfg: &SourceFilterChainConfig,
    state: &mut SourceFilterChainState,
) -> f64 {
    let ceiling_lin = limiter_ceiling(cfg.limiter_ceiling_db);
    if ch == 0 || buf.len() < ch {
        return ceiling_lin;
    }
    let attack = one_pole_coefficient(cfg.limiter_attack_ms);
    let release = one_pole_coefficient(cfg.limiter_release_ms);
    for frame in buf.chunks_exact_mut(ch) {
        let peak = frame.iter().fold(0.0f64, |m, &s| m.max(s.abs()));
        let target_db = if peak > ceiling_lin {
            20.0 * (ceiling_lin / peak).log10()
        } else {
            0.0
        };
        let coeff = if target_db < state.limiter_gain_db {
            attack
        } else {
            release
        };
        state.limiter_gain_db += (target_db - state.limiter_gain_db) * coeff;
        let gain = 10.0_f64.powf(state.limiter_gain_db / 20.0);
        for s in frame.iter_mut() {
            *s = (*s * gain).clamp(-ceiling_lin, ceiling_lin);
        }
    }
    ceiling_lin
}

fn source_loudness(
    cfg: &SourceFilterChainConfig,
    state: &mut SourceFilterChainState,
    samples: &mut [f64],
    channels: usize,
    rate: u32,
) -> R<crate::planner::LiveLoudnessReading> {
    let settings = crate::planner::LiveLoudnessSettings {
        target_lufs: cfg.loudness_target_lufs,
        // The tighter enabled ceiling wins (docs/live-loudness.md).
        ceiling_dbtp: if cfg.limiter_enabled {
            cfg.loudness_ceiling_dbtp.min(cfg.limiter_ceiling_db)
        } else {
            cfg.loudness_ceiling_dbtp
        },
        response_ms: cfg.loudness_response_ms,
        bypass: cfg.loudness_bypass,
        channel_positions: cfg.loudness_channel_positions.clone(),
        render_context: cfg.loudness_render_context.clone(),
    };
    if state.loudness.is_none() {
        state.loudness = Some(crate::planner::LiveLoudnessNormalizer::new(
            settings.clone(),
            channels,
            rate,
        )?);
    }
    let filter = state
        .loudness
        .as_mut()
        .ok_or("live loudness state is missing")?;
    filter.set_settings(settings)?;
    state.loudness_reading = filter.process(samples, channels, rate)?;
    Ok(state.loudness_reading.clone())
}

// Application taps share the 48 kHz desk clock. Process the original floating
// point blocks before the desk sends them to program, stream, VOD and stems.
// Run the configured per-source limiter separately from live loudness so
// bypassed loudness (or a limiter-only source) still holds peaks under its ceiling.
fn filter_application_loudness(
    id: u64,
    label: &str,
    block: &mut disc_library::studio_audio_mixer::Block,
    dsp: &AudioMixDspConfig,
    state: &mut AudioMixDspState,
) -> R<Option<crate::planner::LiveLoudnessReading>> {
    let key = if id == 2 { "mic" } else { label };
    let state_key = format!("application:{id}");
    let Some(cfg) = dsp
        .source_filters
        .get(key)
        .or_else(|| dsp.source_filters.get(&format!("track:{id}")))
        .filter(|c| c.loudness_enabled || c.limiter_enabled)
    else {
        state.source_states.remove(&state_key);
        return Ok(None);
    };
    let filter = state.source_states.entry(state_key).or_default();
    let mut pcm: Vec<_> = block
        .samples()
        .iter()
        .map(|&v| f64::from(v) * 32768.0)
        .collect();
    let ch = block.channels();
    let mut clamp_lim = if cfg.limiter_enabled {
        Some(apply_source_peak_limiter(&mut pcm, ch, cfg, filter))
    } else {
        filter.limiter_gain_db = 0.0;
        None
    };
    let reading = if cfg.loudness_enabled {
        let reading = source_loudness(cfg, filter, &mut pcm, ch, 48_000)?;
        if !cfg.loudness_bypass && cfg.loudness_ceiling_dbtp.is_finite() {
            // Use the tighter enabled ceiling in PCM16 amplitude units
            // (32768 * 10^(dBTP/20), docs/live-loudness.md).
            let loudness_lim = 10.0_f64.powf(cfg.loudness_ceiling_dbtp / 20.0) * 32768.0;
            clamp_lim = Some(clamp_lim.map_or(loudness_lim, |lim| lim.min(loudness_lim)));
        }
        Some(reading)
    } else {
        filter.loudness = None;
        filter.loudness_reading = crate::planner::LiveLoudnessReading::default();
        None
    };
    if cfg.limiter_enabled || (cfg.loudness_enabled && !cfg.loudness_bypass) {
        let samples = pcm
            .into_iter()
            .map(|v| {
                let bounded = clamp_lim.map_or(v, |lim| v.clamp(-lim, lim));
                (bounded / 32768.0) as f32
            })
            .collect();
        *block =
            disc_library::studio_audio_mixer::Block::new(ch, samples).map_err(|e| e.to_string())?;
    }
    Ok(reading)
}

fn apply_source_filter_chain(
    chunk: AudioChunk,
    cfg: &SourceFilterChainConfig,
    state: &mut SourceFilterChainState,
    room: Option<disc_library::audio_dereverberation::Settings>,
) -> R<AudioChunk> {
    if chunk.channels == 0 {
        return Err("source filter chain needs a positive channel count".into());
    }
    let ch = usize::from(chunk.channels);
    if chunk.samples.is_empty() {
        return Ok(chunk);
    }
    if chunk.samples.len() % ch != 0 {
        return Err(format!(
            "source filter chain received {} samples, which do not form whole frames of {ch} channels",
            chunk.samples.len()
        ));
    }
    let mut buf: Vec<f64> = chunk.samples.iter().map(|&s| f64::from(s)).collect();

    // Estimate the room before applying any nonlinear dynamics. Preserve
    // history across capture packets, never across sources or route changes.
    crate::dereverberation::filter_source(
        &mut state.dereverberation, room, chunk.sample_rate, ch, &mut buf,
    )?;

    // 1. Gain + Polarity Invert
    let gain_lin = 10.0_f64.powf(cfg.gain_db.clamp(-60.0, 30.0) / 20.0)
        * if cfg.invert_polarity { -1.0 } else { 1.0 };
    if (gain_lin - 1.0).abs() > 1e-9 {
        for s in &mut buf {
            *s *= gain_lin;
        }
    }

    // 2. Per-source 4-band adaptive noise suppression
    if cfg.noise_suppression_enabled {
        let mut ns_state = AudioMixDspState {
            ns_band_floor: state.ns_band_floor,
            ns_band_env: state.ns_band_env,
            ns_band_gain: state.ns_band_gain,
            ns_lp1: std::mem::take(&mut state.ns_lp1),
            ns_lp2: std::mem::take(&mut state.ns_lp2),
            ns_lp3: std::mem::take(&mut state.ns_lp3),
            ns_initialized: state.ns_initialized,
            ..AudioMixDspState::default()
        };
        let mut ns_cfg = AudioMixDspConfig::from_registry(None);
        ns_cfg.sample_rate = chunk.sample_rate.max(1);
        ns_cfg.noise_suppression_enabled = true;
        ns_cfg.noise_suppression_method = cfg.noise_suppression_method.clone();
        ns_cfg.noise_suppression_level_db = cfg.noise_suppression_level_db;
        apply_live_noise_suppression(&mut buf, ch, &ns_cfg, &mut ns_state);
        state.ns_band_floor = ns_state.ns_band_floor;
        state.ns_band_env = ns_state.ns_band_env;
        state.ns_band_gain = ns_state.ns_band_gain;
        state.ns_lp1 = ns_state.ns_lp1;
        state.ns_lp2 = ns_state.ns_lp2;
        state.ns_lp3 = ns_state.ns_lp3;
        state.ns_initialized = ns_state.ns_initialized;
    }

    // 3. Per-source noise gate
    if cfg.noise_gate_enabled {
        let close_lin = 10.0_f64.powf(cfg.noise_gate_close_db / 20.0);
        let open_lin = 10.0_f64.powf(cfg.noise_gate_open_db.max(cfg.noise_gate_close_db) / 20.0);
        let peak_norm = buf.iter().fold(0.0f64, |m, &s| m.max(s.abs() / 32768.0));
        let hold_frames = (cfg.noise_gate_hold_ms.max(0.0) * 48.0).round() as usize;
        let block_frames = buf.len() / ch;
        if state.gate_open {
            if peak_norm >= close_lin {
                state.gate_hold_remaining = hold_frames;
            } else if state.gate_hold_remaining > block_frames {
                state.gate_hold_remaining -= block_frames;
            } else {
                state.gate_hold_remaining = 0;
                state.gate_open = false;
            }
        } else if peak_norm >= open_lin {
            state.gate_open = true;
            state.gate_hold_remaining = hold_frames;
        }
        let target = if state.gate_open { 1.0 } else { 0.0 };
        let coeff = if target > state.gate_gain {
            one_pole_coefficient(cfg.noise_gate_attack_ms)
        } else {
            one_pole_coefficient(cfg.noise_gate_release_ms)
        };
        for frame in buf.chunks_exact_mut(ch) {
            state.gate_gain = (state.gate_gain + (target - state.gate_gain) * coeff).clamp(0.0, 1.0);
            for s in frame.iter_mut() {
                *s *= state.gate_gain;
            }
        }
    }

    // 4. Per-source downward expander
    if cfg.expander_enabled {
        let thresh = 10.0_f64.powf(cfg.expander_threshold_db / 20.0) * 32768.0;
        let eff_ratio = if cfg.expander_preset.eq_ignore_ascii_case("gate") {
            cfg.expander_ratio.max(10.0)
        } else {
            cfg.expander_ratio.clamp(1.0, 20.0)
        };
        let use_rms = !cfg.expander_detector.eq_ignore_ascii_case("peak");
        let rms_coeff = one_pole_coefficient(10.0);
        let attack = one_pole_coefficient(cfg.expander_attack_ms);
        let release = one_pole_coefficient(cfg.expander_release_ms);
        let out_gain = 10.0_f64.powf(cfg.expander_output_gain_db / 20.0);
        for frame in buf.chunks_exact_mut(ch) {
            let level = if use_rms {
                let mean_sq = frame.iter().map(|&s| s * s).sum::<f64>() / ch as f64;
                state.exp_rms_sq += (mean_sq - state.exp_rms_sq) * rms_coeff;
                state.exp_rms_sq.max(0.0).sqrt()
            } else {
                frame.iter().fold(0.0f64, |m, &s| m.max(s.abs()))
            };
            let target_db = if thresh > 0.0 && level < thresh {
                let safe_lvl = level.max(thresh * 1e-4);
                let below_db = 20.0 * (safe_lvl / thresh).log10();
                (below_db * (eff_ratio - 1.0)).clamp(-60.0, 0.0)
            } else {
                0.0
            };
            let coeff = if target_db > state.exp_gain_db { attack } else { release };
            state.exp_gain_db += (target_db - state.exp_gain_db) * coeff;
            let gain = 10.0_f64.powf(state.exp_gain_db / 20.0) * out_gain;
            for s in frame.iter_mut() {
                *s *= gain;
            }
        }
    }

    // 5. Per-source multi-band parametric EQ
    if cfg.eq_enabled && !cfg.eq_bands.is_empty() {
        apply_parametric_eq(
            &mut buf,
            ch,
            f64::from(chunk.sample_rate.max(8_000)),
            &cfg.eq_bands,
            &mut state.eq_state,
        );
    }

    // 6. Per-source compressor
    if cfg.compressor_enabled {
        let thresh = 10.0_f64.powf(cfg.compressor_threshold_db / 20.0) * 32768.0;
        let inv_ratio = 1.0 / cfg.compressor_ratio.max(1.0);
        let attack = one_pole_coefficient(cfg.compressor_attack_ms);
        let release = one_pole_coefficient(cfg.compressor_release_ms);
        let out_gain = 10.0_f64.powf(cfg.compressor_output_gain_db / 20.0);
        for frame in buf.chunks_exact_mut(ch) {
            let av = frame.iter().fold(0.0f64, |m, &s| m.max(s.abs()));
            let target_db = if av > thresh && thresh > 0.0 {
                20.0 * ((thresh + (av - thresh) * inv_ratio) / av).log10()
            } else {
                0.0
            };
            let coeff = if target_db < state.comp_gain_db { attack } else { release };
            state.comp_gain_db += (target_db - state.comp_gain_db) * coeff;
            let gain = 10.0_f64.powf(state.comp_gain_db / 20.0) * out_gain;
            for s in frame.iter_mut() {
                *s *= gain;
            }
        }
    }

    // 7. Per-source brickwall peak limiter
    // Signed PCM16 spans -32768..=32767. Use the tighter enabled
    // ceiling in amplitude units (32768 * 10^(dB/20)) before conversion.
    let mut clamp_lim = if cfg.limiter_enabled {
        apply_source_peak_limiter(&mut buf, ch, cfg, state)
    } else {
        state.limiter_gain_db = 0.0;
        // Allow the negative full-scale code. The final i16 conversion
        // already saturates positive full scale to 32767.
        -f64::from(i16::MIN)
    };

    // 8. Per-source live loudness filter (capture-live-loudness): the
    // in-house loudness processing applied to the live captured audio before
    // it is recorded and streamed. It keeps the channel layout and the sample
    // count, so the source stays in step with its picture, and a silent block
    // holds the last gain instead of chasing a level that is not there. When
    // it runs, its true-peak ceiling becomes the clamp the chain finalises
    // under; when it is bypassed the source passes through untouched while
    // its input and output meters keep reading.
    if cfg.loudness_enabled {
        source_loudness(cfg, state, &mut buf, ch, chunk.sample_rate)?;
        if !cfg.loudness_bypass && cfg.loudness_ceiling_dbtp.is_finite() {
            clamp_lim = clamp_lim.min(10.0_f64.powf(cfg.loudness_ceiling_dbtp / 20.0) * 32768.0);
        }
    } else {
        state.loudness = None;
        state.loudness_reading = crate::planner::LiveLoudnessReading::default();
    }

    Ok(AudioChunk {
        sample_rate: chunk.sample_rate,
        channels: chunk.channels,
        samples: buf
            .into_iter()
            .map(|v| v.round().clamp(-clamp_lim, clamp_lim) as i16)
            .collect(),
    })
}

fn parse_channel_layout_count(layout: &str) -> usize {
    let trimmed = layout.trim().to_ascii_lowercase();
    match trimmed.as_str() {
        "mono" | "1" | "1.0" => 1,
        "stereo" | "2" | "2.0" => 2,
        "surround_2_1" | "2.1" | "3" => 3,
        "surround_4_0" | "4.0" | "quad" | "4" => 4,
        "surround_5_1" | "5.1" | "6" => 6,
        "surround_7_1" | "7.1" | "8" => 8,
        other => other.parse::<usize>().ok().filter(|&n| n > 0).unwrap_or(2),
    }
}

impl AudioMixDspConfig {
    fn apply_source_filters(&mut self, filters: &SourceFilters) {
        self.source_filters.clone_from(&filters.chains);
        // Preserve the registered control shared by the application desk.
        let rooms = filters
            .dereverberation
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        *self
            .dereverberation
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = rooms;
    }

    fn effective_gate_attack_ms(&self) -> f64 {
        self.noise_gate_attack_ms.unwrap_or(self.attack_ms)
    }

    fn effective_gate_release_ms(&self) -> f64 {
        self.noise_gate_release_ms.unwrap_or(self.release_ms)
    }

    fn effective_compressor_attack_ms(&self) -> f64 {
        self.compressor_attack_ms.unwrap_or(self.attack_ms)
    }

    fn effective_compressor_release_ms(&self) -> f64 {
        self.compressor_release_ms.unwrap_or(self.release_ms)
    }

    #[cfg(test)]
    fn lookahead_frames(&self) -> usize {
        self.try_lookahead_frames().expect("valid mix timing")
    }

    fn try_lookahead_frames(&self) -> R<usize> {
        let rate = self.sample_rate.max(1);
        let desk = if self.limiter_enabled {
            (self.lookahead_ms.max(0.0) * (f64::from(rate) / 1_000.0)).round() as usize
        } else {
            0
        };
        // The voice chain carries the delay of its own suppressor and of the
        // limiter lookahead behind it, so the timeline aligner has to
        // compensate that too or the audio lags the video once the chain
        // runs.
        let chain = self.voice_chain.as_ref()
            .map(|settings| settings.latency_frames(rate, self.channel_count))
            .transpose()?.unwrap_or(0);
        desk.checked_add(chain).ok_or_else(|| "Audio delay overflow".to_owned())
    }

    fn from_registry(reg: Option<&disc_library::settings_registry::SettingsRegistry>) -> Self {
        Self::try_from_registry(reg)
            .expect("AudioMixDspConfig::from_registry requires valid audio settings")
    }

    fn effective_desktop_selectors(&self) -> Vec<String> {
        let is_disabled = |s: &str| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "disabled" | "none" | "off"
            )
        };
        let sel = disc_library::desktop_audio_loopback::selected_studio_source();
        if !sel.enabled {
            return Vec::new();
        }
        let is_app_kind = sel
            .kind
            .as_deref()
            .is_some_and(|k| k.trim().eq_ignore_ascii_case("application"));
        let mut out = Vec::new();
        if sel.has_explicit_selector() {
            if let Some(id) = sel.device.or(sel.device_name) {
                let formatted = if is_app_kind
                    && !id.trim().starts_with("app_audio:")
                    && !id.trim().starts_with("application_audio:")
                {
                    format!("app_audio:{}", id.trim())
                } else {
                    id
                };
                out.push(formatted);
            }
        } else if is_app_kind {
            out.push("app_audio".to_string());
        } else if !is_disabled(&self.desktop_device_1) {
            out.push(self.desktop_device_1.clone());
        }
        if !is_disabled(&self.desktop_device_2) && !out.iter().any(|existing| existing == &self.desktop_device_2) {
            out.push(self.desktop_device_2.clone());
        }
        out
    }

    fn try_from_registry(
        reg: Option<&disc_library::settings_registry::SettingsRegistry>,
    ) -> R<Self> {
        let studio_sel = disc_library::desktop_audio_loopback::selected_studio_source();
        let selected_sample_rate = (studio_sel.sample_rate > 0).then_some(studio_sel.sample_rate);
        let selected_channels = (studio_sel.channels > 0).then_some(usize::from(studio_sel.channels));
        let Some(r) = reg else {
            return Ok(Self {
                enabled_tracks: None,
                sample_rate: selected_sample_rate.unwrap_or(48_000),
                channel_count: selected_channels.unwrap_or(2),
                sync_offset_ms: 0,
                desktop_capture_enabled: studio_sel.enabled,
                desktop_device_1: studio_sel
                    .device
                    .or(studio_sel.device_name)
                    .unwrap_or_else(|| "Default".into()),
                desktop_device_2: "Disabled".into(),
                desktop_sync_offset_ms: studio_sel.sync_offset_ms,
                mic_1_disabled: false,
                mic_2_disabled: false,
                stream_audio_track: 1,
                vod_track_enabled: false,
                vod_track_index: 2,
                noise_suppression_enabled: false,
                noise_suppression_method: "adaptive".into(),
                noise_suppression_level_db: -30.0,
                noise_gate_enabled: false,
                noise_gate_close_lin: 10.0_f64.powf(-45.0 / 20.0),
                noise_gate_open_lin: 10.0_f64.powf(-32.0 / 20.0),
                noise_gate_attack_ms: None,
                noise_gate_hold_ms: 0.0,
                noise_gate_release_ms: None,
                expander_enabled: false,
                expander_preset: "expander".into(),
                expander_threshold_lin: 10.0_f64.powf(-40.0 / 20.0),
                expander_ratio: 2.0,
                expander_attack_ms: 10.0,
                expander_release_ms: 50.0,
                expander_output_gain_lin: 1.0,
                expander_detector: "rms".into(),
                compressor_enabled: false,
                compressor_thresh_lin: 10.0_f64.powf(-18.0 / 20.0),
                compressor_ratio: 4.0,
                compressor_attack_ms: None,
                compressor_release_ms: None,
                compressor_output_gain_lin: 1.0,
                compressor_sidechain_track: 0,
                limiter_enabled: true,
                attack_ms: 1.0,
                release_ms: 60.0,
                lookahead_ms: 5.0,
                ceiling_db: -1.0,
                eq_enabled: false,
                eq_bands: default_parametric_eq_bands(),
                source_filters: Default::default(),
                dereverberation: Default::default(),
                master_balance_sync: SourceBalanceSyncConfig::default(),
                source_balance_sync: Default::default(),
                monitoring_enabled: true,
                restoration_preset: "off".into(),
                meter_type: "true_peak".into(),
                meter_decay_factor: 0.72,
                duck: None,
                voice_chain: None,
            });
        };
        use disc_library::settings_registry::Origin;
        let is_explicit = |k: &str| -> bool {
            r.get_with_origin(k).is_ok_and(|(_, o)| {
                matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession)
            })
        };
        let is_disabled_label = |s: &str| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "disabled" | "none" | "off"
            )
        };
        let d1 = r
            .get_text("audio.desktop_device_1")
            .unwrap_or_else(|_| "Default".into());
        let d2 = r
            .get_text("audio.desktop_device_2")
            .unwrap_or_else(|_| "Disabled".into());
        let desktop_capture_enabled = studio_sel.enabled
            && (studio_sel.has_explicit_selector()
                || !(is_disabled_label(&d1) && is_disabled_label(&d2)));
        let mic_1_disabled = is_explicit("audio.mic_device_1")
            && r.get_text("audio.mic_device_1")
                .is_ok_and(|v| is_disabled_label(&v));
        let mic_2_disabled = is_explicit("audio.mic_device_2")
            && r.get_text("audio.mic_device_2")
                .is_ok_and(|v| is_disabled_label(&v));
        let stream_audio_track = r.get_int("stream.audio_track").unwrap_or(1).max(1) as u64;
        let vod_track_enabled = r.get_bool("stream.vod_track_enabled").unwrap_or(false);
        let vod_track_index = r.get_int("stream.vod_track_index").unwrap_or(2).max(1) as u64;
        let sample_rate = selected_sample_rate.unwrap_or_else(|| {
            r.get_int("audio.sample_rate_hz")
                .ok()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .unwrap_or(48_000)
        });
        let channel_count = selected_channels.unwrap_or_else(|| {
            r.get_text("audio.channels")
                .ok()
                .map(|layout| parse_channel_layout_count(&layout))
                .unwrap_or(2)
        });
        let sync_offset_ms = r.get_int("audio.sync_offset_ms").unwrap_or(0);
        let enabled_tracks = r.get_with_origin("output.record_audio_tracks").ok().and_then(|(v, o)| {
            if !matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession) {
                return None;
            }
            let text = v.as_text()?;
            let set: std::collections::BTreeSet<u64> = text
                .split(',')
                .filter_map(|t| t.trim().parse::<u64>().ok())
                .filter(|&t| t >= 1)
                .collect();
            (!set.is_empty()).then_some(set)
        });
        let close_db = r.get_float("audio.noise_gate_close_db").unwrap_or(-45.0);
        let open_db = r.get_float("audio.noise_gate_open_db").unwrap_or(-32.0).max(close_db);
        let thresh_db = r.get_float("audio.compressor_threshold_db").unwrap_or(-18.0);
        let ratio = r.get_float("audio.compressor_ratio").unwrap_or(4.0).max(1.0);
        let exp_thresh_db = r.get_float("audio.expander_threshold_db").unwrap_or(-40.0);
        let exp_ratio = r.get_float("audio.expander_ratio").unwrap_or(2.0).clamp(1.0, 20.0);
        let exp_out_db = r.get_float("audio.expander_output_gain_db").unwrap_or(0.0);
        let comp_out_db = r.get_float("audio.compressor_output_gain_db").unwrap_or(0.0);
        let global_attack_explicit = is_explicit("audio.attack_ms");
        let global_release_explicit = is_explicit("audio.release_ms");
        let noise_gate_attack_ms = if is_explicit("audio.noise_gate_attack_ms") || !global_attack_explicit {
            Some(r.get_float("audio.noise_gate_attack_ms").unwrap_or(25.0))
        } else {
            None
        };
        let noise_gate_release_ms = if is_explicit("audio.noise_gate_release_ms") || !global_release_explicit {
            Some(r.get_float("audio.noise_gate_release_ms").unwrap_or(150.0))
        } else {
            None
        };
        let compressor_attack_ms = if is_explicit("audio.compressor_attack_ms") || !global_attack_explicit {
            Some(r.get_float("audio.compressor_attack_ms").unwrap_or(6.0))
        } else {
            None
        };
        let compressor_release_ms = if is_explicit("audio.compressor_release_ms") || !global_release_explicit {
            Some(r.get_float("audio.compressor_release_ms").unwrap_or(60.0))
        } else {
            None
        };
        let decay_factor = match r.get_text("audio.meter_decay_rate").unwrap_or_default().as_str() {
            "slow" => 0.90,
            "medium" => 0.82,
            _ => 0.70,
        };
        let duck = r
            .get_bool("audio_ducking.enabled")
            .unwrap_or(false)
            .then(|| {
                let base = disc_library::audio_ducking::DuckSettings::default();
                let settings = disc_library::audio_ducking::DuckSettings {
                    threshold_db: r
                        .get_float("audio_ducking.threshold_db")
                        .unwrap_or(base.threshold_db),
                    ratio: r.get_float("audio_ducking.ratio").unwrap_or(base.ratio),
                    amount_db: r
                        .get_float("audio_ducking.amount_db")
                        .unwrap_or(base.amount_db),
                    attack_ms: r
                        .get_float("audio_ducking.attack_ms")
                        .unwrap_or(base.attack_ms),
                    release_ms: r
                        .get_float("audio_ducking.release_ms")
                        .unwrap_or(base.release_ms),
                    hold_ms: r
                        .get_float("audio_ducking.hold_ms")
                        .unwrap_or(base.hold_ms),
                    max_output_tracks: r
                        .get_int("audio_ducking.max_output_tracks")
                        .ok()
                        .and_then(|v| usize::try_from(v).ok())
                        .unwrap_or(base.max_output_tracks),
                };
                settings.validate().is_ok().then_some(settings)
            })
            .flatten();
        let voice = disc_library::live_voice_chain::VoiceChainSettings::from_registry(r);
        let voice_chain = voice.active().then_some(voice);
        let eq_bands_raw = r.get_text("audio.eq_bands_json").unwrap_or_default();
        let eq_bands: Vec<ParametricEqBand> = if eq_bands_raw.trim().is_empty() {
            let defaults = default_parametric_eq_bands();
            (1..=4)
                .map(|idx| {
                    let d = &defaults[idx - 1];
                    let filter_type = r
                        .get_text(&format!("audio.eq_band_{idx}_type"))
                        .ok()
                        .map(|s| ParametricEqFilterType::parse(&s))
                        .unwrap_or(d.filter_type);
                    let freq_hz = r
                        .get_float(&format!("audio.eq_band_{idx}_freq_hz"))
                        .unwrap_or(d.freq_hz);
                    let gain_db = r
                        .get_float(&format!("audio.eq_band_{idx}_gain_db"))
                        .unwrap_or(d.gain_db);
                    let q = r
                        .get_float(&format!("audio.eq_band_{idx}_q"))
                        .unwrap_or(d.q);
                    ParametricEqBand {
                        enabled: filter_type != ParametricEqFilterType::Off,
                        filter_type,
                        freq_hz,
                        gain_db,
                        q,
                    }
                })
                .collect()
        } else {
            disc_library::settings_registry::validate_eq_bands_json(&eq_bands_raw)?;
            serde_json::from_str::<Vec<ParametricEqBand>>(eq_bands_raw.trim())
                .map_err(|e| format!("Invalid audio.eq_bands_json: {e}"))?
        };
        let source_filters_raw = r.get_text("audio.source_filters_json").unwrap_or_default();
        let SourceFilters {
            chains: source_filters,
            dereverberation,
        } = parse_source_filters(&source_filters_raw)?;
        let master_pan_law = r
            .get_text("audio.pan_law")
            .ok()
            .and_then(|s| PanLaw::parse(&s))
            .unwrap_or(PanLaw::Balance);
        let master_smoothing_ms = r
            .get_float("audio.transition_smoothing_ms")
            .unwrap_or(10.0)
            .max(0.0);
        let master_balance_sync = SourceBalanceSyncConfig {
            balance: r.get_float("audio.balance").unwrap_or(0.0).clamp(-1.0, 1.0),
            pan_law: master_pan_law,
            mono_downmix: r.get_bool("audio.mono_downmix").unwrap_or(false),
            sync_offset_ms: 0.0,
            smoothing_ms: master_smoothing_ms,
        };
        let source_balance_raw = r
            .get_text("audio.source_balance_sync_json")
            .unwrap_or_default();
        let source_balance_sync: std::collections::BTreeMap<String, SourceBalanceSyncConfig> =
            if source_balance_raw.trim().is_empty() {
                Default::default()
            } else {
                disc_library::settings_registry::validate_source_balance_sync_json(
                    &source_balance_raw,
                )?;
                serde_json::from_str(source_balance_raw.trim())
                    .map_err(|e| format!("Invalid audio.source_balance_sync_json: {e}"))?
            };
        let monitoring_dev = r
            .get_text("audio.monitoring_device")
            .unwrap_or_else(|_| "Default".into());
        let monitoring_enabled = !is_disabled_label(&monitoring_dev);
        Ok(Self {
            enabled_tracks,
            sample_rate,
            channel_count,
            sync_offset_ms,
            desktop_capture_enabled,
            desktop_device_1: d1,
            desktop_device_2: d2,
            desktop_sync_offset_ms: studio_sel.sync_offset_ms,
            mic_1_disabled,
            mic_2_disabled,
            stream_audio_track,
            vod_track_enabled,
            vod_track_index,
            noise_suppression_enabled: r.get_bool("audio.noise_suppression_enabled").unwrap_or(false),
            noise_suppression_method: r
                .get_text("audio.noise_suppression_method")
                .unwrap_or_else(|_| "adaptive".into()),
            noise_suppression_level_db: r
                .get_float("audio.noise_suppression_level_db")
                .unwrap_or(-30.0),
            noise_gate_enabled: r.get_bool("audio.noise_gate_enabled").unwrap_or(false),
            noise_gate_close_lin: 10.0_f64.powf(close_db / 20.0),
            noise_gate_open_lin: 10.0_f64.powf(open_db / 20.0),
            noise_gate_attack_ms,
            noise_gate_hold_ms: r.get_float("audio.noise_gate_hold_ms").unwrap_or(200.0).max(0.0),
            noise_gate_release_ms,
            expander_enabled: r.get_bool("audio.expander_enabled").unwrap_or(false),
            expander_preset: r
                .get_text("audio.expander_preset")
                .unwrap_or_else(|_| "expander".into()),
            expander_threshold_lin: 10.0_f64.powf(exp_thresh_db / 20.0),
            expander_ratio: exp_ratio,
            expander_attack_ms: r.get_float("audio.expander_attack_ms").unwrap_or(10.0),
            expander_release_ms: r.get_float("audio.expander_release_ms").unwrap_or(50.0),
            expander_output_gain_lin: 10.0_f64.powf(exp_out_db / 20.0),
            expander_detector: r
                .get_text("audio.expander_detector")
                .unwrap_or_else(|_| "rms".into()),
            compressor_enabled: r.get_bool("audio.compressor_enabled").unwrap_or(false),
            compressor_thresh_lin: 10.0_f64.powf(thresh_db / 20.0),
            compressor_ratio: ratio,
            compressor_attack_ms,
            compressor_release_ms,
            compressor_output_gain_lin: 10.0_f64.powf(comp_out_db / 20.0),
            compressor_sidechain_track: r
                .get_int("audio.compressor_sidechain_track")
                .unwrap_or(0)
                .max(0) as u64,
            limiter_enabled: r.get_bool("audio.limiter_enabled").unwrap_or(true),
            attack_ms: r.get_float("audio.attack_ms").unwrap_or(1.0),
            release_ms: r.get_float("audio.release_ms").unwrap_or(60.0),
            lookahead_ms: r.get_float("audio.lookahead_ms").unwrap_or(5.0),
            ceiling_db: r.get_float("audio.ceiling_db").unwrap_or(-1.0),
            eq_enabled: r.get_bool("audio.eq_enabled").unwrap_or(false),
            eq_bands,
            source_filters,
            dereverberation,
            master_balance_sync,
            source_balance_sync,
            monitoring_enabled,
            restoration_preset: r
                .get_text("audio.restoration_preset")
                .unwrap_or_else(|_| "off".into()),
            meter_type: r.get_text("audio.meter_type").unwrap_or_else(|_| "true_peak".into()),
            meter_decay_factor: decay_factor,
            duck,
            voice_chain,
        })
    }
}

struct AudioMixDspState {
    desktop: guidance::Level,
    sources: std::collections::BTreeMap<String, guidance::Level>,
    microphone: guidance::Level,
    /// Four-band adaptive minimum-statistics noise suppressor state (uncapped channels).
    ns_band_floor: [f64; 4],
    ns_band_env: [f64; 4],
    ns_band_gain: [f64; 4],
    ns_lp1: Vec<f64>,
    ns_lp2: Vec<f64>,
    ns_lp3: Vec<f64>,
    ns_initialized: bool,
    gate_open: bool,
    /// Remaining frames in the noise gate hold window before release begins.
    gate_hold_remaining: usize,
    /// The gate's current linear gain (0 closed, 1 open), moved toward its
    /// target over the configured attack and release times.
    gate_gain: f64,
    /// Expander running squared RMS detector state and current gain in dB.
    exp_rms_sq: f64,
    exp_gain_db: f64,
    /// The compressor's current gain reduction in decibels (0 transparent).
    comp_gain_db: f64,
    eq_state: ParametricEqState,
    source_states: std::collections::BTreeMap<String, SourceFilterChainState>,
    source_balance_processors: std::collections::BTreeMap<String, SourceBalanceSyncProcessor>,
    master_balance_processor: Option<SourceBalanceSyncProcessor>,
    stream_balance_processor: Option<SourceBalanceSyncProcessor>,
    vod_balance_processor: Option<SourceBalanceSyncProcessor>,
    program_limiter: LimiterState,
    stream_limiter: LimiterState,
    vod_limiter: LimiterState,
    /// The live voice chain of the programme, built from the settings the
    /// user chose. It carries its state from chunk to chunk.
    voice_chain: Option<disc_library::live_voice_chain::VoiceChain>,
    /// The live voice chain of the stream output, built the same way when
    /// the stream is carried separately from the programme.
    voice_stream_chain: Option<disc_library::live_voice_chain::VoiceChain>,
    voice_vod_chain: Option<disc_library::live_voice_chain::VoiceChain>,
    /// Live broadcast sidechain ducking detector and gain trace state.
    duck: Option<(
        disc_library::audio_ducking::DuckSettings,
        u32,
        disc_library::audio_ducking::DuckEngine,
    )>,
}

impl Default for AudioMixDspState {
    fn default() -> Self {
        Self {
            desktop: guidance::Level::default(),
            sources: std::collections::BTreeMap::new(),
            microphone: guidance::Level::default(),
            ns_band_floor: [1e-4; 4],
            ns_band_env: [0.0; 4],
            ns_band_gain: [1.0; 4],
            ns_lp1: Vec::new(),
            ns_lp2: Vec::new(),
            ns_lp3: Vec::new(),
            ns_initialized: false,
            gate_open: false,
            gate_hold_remaining: 0,
            gate_gain: 0.0,
            exp_rms_sq: 0.0,
            exp_gain_db: 0.0,
            comp_gain_db: 0.0,
            eq_state: ParametricEqState::default(),
            source_states: std::collections::BTreeMap::new(),
            source_balance_processors: std::collections::BTreeMap::new(),
            master_balance_processor: None,
            stream_balance_processor: None,
            vod_balance_processor: None,
            program_limiter: LimiterState::default(),
            stream_limiter: LimiterState::default(),
            vod_limiter: LimiterState::default(),
            voice_chain: None,
            voice_stream_chain: None,
            voice_vod_chain: None,
            duck: None,
        }
    }
}

/// Compensates lookahead DSP latency and user-configured `audio.sync_offset_ms`
/// (plus runtime per-source negative offset anchoring) across live audio blocks
/// and stop-time drained tail frames so audio stays sample-accurately aligned
/// to video PTS with smooth click-free transitions and monotonic timestamps.
struct LiveAudioTimelineAligner {
    channels: usize,
    sample_rate: u32,
    applied_sync_frames: i128,
    drop_frames: usize,
    prepend_frames: usize,
    emitted_frames: u64,
    last_pts_ms: Option<u64>,
    fade_in_remaining: usize,
    fade_in_total: usize,
    last_emitted_frame: Vec<f64>,
}

impl LiveAudioTimelineAligner {
    fn new(lookahead_frames: usize, sync_offset_ms: i64, channels: usize, sample_rate: u32) -> Self {
        let sr = sample_rate.max(1);
        let sync_frames = (i128::from(sync_offset_ms) * i128::from(sr)) / 1_000;
        let net_shift = sync_frames - i128::from(lookahead_frames as u64);
        let (drop_frames, prepend_frames) = if net_shift < 0 {
            ((-net_shift).min(usize::MAX as i128) as usize, 0)
        } else {
            (0, net_shift.min(usize::MAX as i128) as usize)
        };
        let ch = channels.max(1);
        Self {
            channels: ch,
            sample_rate: sr,
            applied_sync_frames: sync_frames,
            drop_frames,
            prepend_frames,
            emitted_frames: 0,
            last_pts_ms: None,
            fade_in_remaining: 0,
            fade_in_total: 0,
            last_emitted_frame: vec![0.0; ch],
        }
    }

    /// Update the active synchronization offset at runtime without resetting
    /// the monotonic PTS clock. Any change schedules a smooth crossfade over
    /// `smoothing_ms` to avoid audible clicks.
    fn update_sync_offset_ms(&mut self, new_sync_offset_ms: f64, smoothing_ms: f64) -> R<()> {
        if !new_sync_offset_ms.is_finite() {
            return Err("sync_offset_ms must be a finite number of milliseconds".into());
        }
        let sr = f64::from(self.sample_rate.max(1));
        let target_f = (new_sync_offset_ms * 0.001 * sr).round();
        let max_frames = (isize::MAX as usize / std::mem::size_of::<i16>()) as f64;
        if !target_f.is_finite() || target_f.abs() > max_frames {
            return Err(format!(
                "Timeline sync offset ({new_sync_offset_ms} ms at {} Hz) overflows addressable frame count",
                self.sample_rate
            ));
        }
        let target_sync_frames = target_f as i128;
        let delta = target_sync_frames - self.applied_sync_frames;
        if delta == 0 {
            return Ok(());
        }
        let smooth_frames = if self.emitted_frames > 0 && smoothing_ms.is_finite() && smoothing_ms > 0.0 {
            let sf = (smoothing_ms * 0.001 * sr).round();
            if !sf.is_finite() || sf >= usize::MAX as f64 {
                usize::MAX
            } else {
                sf.max(0.0) as usize
            }
        } else {
            0
        };
        let mut next_drop = self.drop_frames;
        let mut next_prepend = self.prepend_frames;
        if delta > 0 {
            let mut add = usize::try_from(delta).map_err(|_| {
                "Timeline sync prepend frame count overflows addressable capacity".to_owned()
            })?;
            let cancel = add.min(next_drop);
            next_drop -= cancel;
            add -= cancel;
            next_prepend = next_prepend.checked_add(add).ok_or_else(|| {
                "Timeline sync prepend frame count overflows addressable capacity".to_owned()
            })?;
        } else {
            let mut sub = usize::try_from(-delta).map_err(|_| {
                "Timeline sync advance frame count overflows addressable capacity".to_owned()
            })?;
            let cancel = sub.min(next_prepend);
            next_prepend -= cancel;
            sub -= cancel;
            next_drop = next_drop.checked_add(sub).ok_or_else(|| {
                "Timeline sync advance frame count overflows addressable capacity".to_owned()
            })?;
        }
        if next_prepend > 0 {
            let prepend_bytes = (next_prepend as u64)
                .checked_mul(self.channels.max(1) as u64)
                .and_then(|s| s.checked_mul(std::mem::size_of::<i16>() as u64))
                .ok_or_else(|| {
                    "Timeline sync prepend buffer overflows memory accounting".to_owned()
                })?;
            let policy = disc_library::memory_budget::effective_config()
                .to_policy(disc_library::memory_budget::measure_system());
            if !policy.mode.is_yolo() && policy.bounded() && prepend_bytes > policy.system_ceiling() {
                return Err(format!(
                    "Timeline sync offset ({new_sync_offset_ms} ms) requires {prepend_bytes} bytes of prepend audio buffer, exceeding the active {} memory budget ceiling ({} bytes); reduce sync_offset_ms, raise memory_budget.ceiling_bytes, or switch to Performance or YOLO mode",
                    policy.mode.label(),
                    policy.system_ceiling()
                ));
            }
        }
        self.applied_sync_frames = target_sync_frames;
        self.drop_frames = next_drop;
        self.prepend_frames = next_prepend;
        if smooth_frames > 1 {
            self.fade_in_total = smooth_frames;
            self.fade_in_remaining = smooth_frames;
        }
        Ok(())
    }

    fn align_chunk(&mut self, chunk: AudioChunk) -> R<Option<(u64, AudioChunk)>> {
        let ch = usize::from(chunk.channels).max(1);
        if self.channels != ch {
            self.channels = ch;
            self.last_emitted_frame.resize(ch, 0.0);
        }
        let total_frames = chunk.samples.len() / ch;
        if total_frames == 0 {
            return Ok(None);
        }
        let mut start_frame = 0usize;
        if self.drop_frames > 0 {
            let skip = self.drop_frames.min(total_frames);
            self.drop_frames -= skip;
            start_frame = skip;
        }
        let remaining = &chunk.samples[start_frame * ch..];
        if remaining.is_empty() && self.prepend_frames == 0 {
            return Ok(None);
        }
        let mut out_samples = if self.prepend_frames > 0 {
            let lead = self.prepend_frames;
            let lead_samples = lead.checked_mul(ch).ok_or_else(|| {
                "Timeline sync prepend sample count overflows addressable capacity".to_owned()
            })?;
            let total_samples = lead_samples.checked_add(remaining.len()).ok_or_else(|| {
                "Timeline sync prepend buffer overflows addressable capacity".to_owned()
            })?;
            let total_bytes = (total_samples as u64)
                .checked_mul(std::mem::size_of::<i16>() as u64)
                .ok_or_else(|| {
                    "Timeline sync prepend buffer overflows memory accounting".to_owned()
                })?;
            let _prepend_lease = disc_library::memory_budget::BudgetLease::reserve(
                "studio_audio.timeline_prepend",
                total_bytes,
                false,
            )?;
            let mut buf = Vec::new();
            buf.try_reserve_exact(total_samples).map_err(|err| {
                format!(
                    "Could not allocate timeline sync prepend buffer ({total_bytes} bytes): {err}"
                )
            })?;
            buf.resize(total_samples, 0i16);
            self.prepend_frames = 0;
            // If we are inserting silence mid-stream (runtime positive offset
            // jump), ramp the previous frame down smoothly at the front of the
            // inserted span so there is no step discontinuity.
            if self.emitted_frames > 0 && self.fade_in_total > 1 && lead > 0 {
                let ramp = lead.min(self.fade_in_total);
                for f in 0..ramp {
                    let t = (f + 1) as f64 / ramp as f64;
                    let fade_out = 0.5 * (1.0 + (std::f64::consts::PI * t).cos());
                    for c in 0..ch {
                        buf[f * ch + c] =
                            (self.last_emitted_frame[c] * fade_out).round().clamp(-32768.0, 32767.0)
                                as i16;
                    }
                }
                for c in 0..ch {
                    self.last_emitted_frame[c] = 0.0;
                }
            }
            buf[lead_samples..].copy_from_slice(remaining);
            if self.emitted_frames > 0 && self.fade_in_total > 1 && !remaining.is_empty() {
                let rem_frames = remaining.len() / ch;
                let ramp = rem_frames.min(self.fade_in_total);
                for f in 0..ramp {
                    let t = (f + 1) as f64 / ramp as f64;
                    let fade_in = 0.5 * (1.0 - (std::f64::consts::PI * t).cos());
                    for c in 0..ch {
                        let idx = (lead + f) * ch + c;
                        buf[idx] = (f64::from(buf[idx]) * fade_in)
                            .round()
                            .clamp(-32768.0, 32767.0) as i16;
                    }
                }
                self.fade_in_remaining = 0;
            }
            buf
        } else {
            remaining.to_vec()
        };
        if out_samples.is_empty() {
            return Ok(None);
        }
        let aligned_len = (out_samples.len() / ch) * ch;
        out_samples.truncate(aligned_len);
        let out_frames = out_samples.len() / ch;
        if out_frames == 0 {
            return Ok(None);
        }
        if self.fade_in_remaining > 0 && self.fade_in_total > 1 {
            let done_before = self.fade_in_total.saturating_sub(self.fade_in_remaining);
            let span = out_frames.min(self.fade_in_remaining);
            for f in 0..span {
                let t = (done_before + f + 1) as f64 / self.fade_in_total as f64;
                let alpha = 0.5 * (1.0 - (std::f64::consts::PI * t).cos());
                for c in 0..ch {
                    let idx = f * ch + c;
                    let blended =
                        (1.0 - alpha) * self.last_emitted_frame[c] + alpha * f64::from(out_samples[idx]);
                    out_samples[idx] = blended.round().clamp(-32768.0, 32767.0) as i16;
                }
            }
            self.fade_in_remaining = self.fade_in_remaining.saturating_sub(span);
        }
        let tail_base = (out_frames - 1) * ch;
        for c in 0..ch {
            self.last_emitted_frame[c] = f64::from(out_samples[tail_base + c]);
        }
        let raw_pts_ms = (self.emitted_frames.saturating_mul(1_000)) / u64::from(self.sample_rate);
        let pts_ms = match self.last_pts_ms {
            Some(prev) if raw_pts_ms <= prev => prev.saturating_add(1),
            _ => raw_pts_ms,
        };
        self.last_pts_ms = Some(pts_ms);
        self.emitted_frames = self.emitted_frames.saturating_add(out_frames as u64);
        Ok(Some((
            pts_ms,
            AudioChunk {
                sample_rate: chunk.sample_rate,
                channels: chunk.channels,
                samples: out_samples,
            },
        )))
    }
}

/// Lockstep delay + timeline aligner for isolated secondary tracks (`2..=N`) so
/// every secondary track matches Track 1 sample-for-sample across lookahead
/// latency, `audio.sync_offset_ms`, mute/inactivity silence padding, and stop tail drain.
struct ExtraTrackTimelineAligner {
    channels: usize,
    sample_rate: u32,
    lookahead_frames: usize,
    delay_buf: std::collections::VecDeque<i16>,
    aligner: LiveAudioTimelineAligner,
}

impl ExtraTrackTimelineAligner {
    fn new(
        lookahead_frames: usize,
        sync_offset_ms: i64,
        channels: usize,
        sample_rate: u32,
    ) -> Self {
        let ch = channels.max(1);
        let mut delay_buf = std::collections::VecDeque::with_capacity(lookahead_frames * ch);
        delay_buf.resize(lookahead_frames * ch, 0);
        Self {
            channels: ch,
            sample_rate: sample_rate.max(1),
            lookahead_frames,
            delay_buf,
            aligner: LiveAudioTimelineAligner::new(lookahead_frames, sync_offset_ms, ch, sample_rate),
        }
    }

    /// For tracks that already passed through their own lookahead limiter
    /// (e.g. the VOD archive mix), skip extra FIFO delay and apply the exact
    /// same timeline alignment as Track 1.
    fn new_pre_delayed(
        lookahead_frames: usize,
        sync_offset_ms: i64,
        channels: usize,
        sample_rate: u32,
    ) -> Self {
        let ch = channels.max(1);
        Self {
            channels: ch,
            sample_rate: sample_rate.max(1),
            lookahead_frames: 0,
            delay_buf: std::collections::VecDeque::new(),
            aligner: LiveAudioTimelineAligner::new(lookahead_frames, sync_offset_ms, ch, sample_rate),
        }
    }

    fn process_block(
        &mut self,
        maybe_chunk: Option<&AudioChunk>,
        block_frames: usize,
    ) -> R<Option<AudioChunk>> {
        if block_frames == 0 {
            return Ok(None);
        }
        let ch = self.channels;
        let needed = block_frames * ch;
        let mut raw = vec![0i16; needed];
        if let Some(chunk) = maybe_chunk {
            if usize::from(chunk.channels) == ch {
                let copy_len = chunk.samples.len().min(needed);
                raw[..copy_len].copy_from_slice(&chunk.samples[..copy_len]);
            } else {
                let mapped = remap_pcm_chunk_channels(chunk, ch, 1.0);
                let copy_len = mapped.samples.len().min(needed);
                raw[..copy_len].copy_from_slice(&mapped.samples[..copy_len]);
            }
        }
        let delayed = if self.lookahead_frames > 0 {
            let mut out = Vec::with_capacity(needed);
            for sample in raw {
                self.delay_buf.push_back(sample);
                out.push(self.delay_buf.pop_front().unwrap_or(0));
            }
            out
        } else {
            raw
        };
        let chunk = AudioChunk {
            sample_rate: self.sample_rate,
            channels: ch as u16,
            samples: delayed,
        };
        Ok(self.aligner.align_chunk(chunk)?.map(|(_, c)| c))
    }

    fn drain_tail(&mut self) -> R<Option<AudioChunk>> {
        if self.delay_buf.is_empty() {
            return Ok(None);
        }
        let samples: Vec<i16> = self.delay_buf.drain(..).collect();
        let chunk = AudioChunk {
            sample_rate: self.sample_rate,
            channels: self.channels as u16,
            samples,
        };
        Ok(self.aligner.align_chunk(chunk)?.map(|(_, c)| c))
    }

    fn align_pre_delayed_tail(&mut self, chunk: AudioChunk) -> R<Option<AudioChunk>> {
        Ok(self.aligner.align_chunk(chunk)?.map(|(_, c)| c))
    }

    fn update_sync_offset_ms(&mut self, new_sync_offset_ms: f64, smoothing_ms: f64) -> R<()> {
        self.aligner
            .update_sync_offset_ms(new_sync_offset_ms, smoothing_ms)
    }
}

/// Duck one interleaved audio chunk with the gains the last `advance`
/// recorded. The detector runs over the microphone key once per block; the
/// chunk carries the program the voice ducks.
fn duck_audio_chunk(
    audio: &AudioChunk,
    engine: &mut disc_library::audio_ducking::DuckEngine,
) -> AudioChunk {
    let channels = usize::from(audio.channels).max(1);
    let mut floats: Vec<f32> = audio
        .samples
        .iter()
        .map(|&s| f32::from(s) / 32768.0)
        .collect();
    engine.apply(&mut floats, channels);
    AudioChunk {
        sample_rate: audio.sample_rate,
        channels: audio.channels,
        samples: floats
            .iter()
            .map(|&s| (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
            .collect(),
    }
}

#[derive(Default)]
struct LimiterState {
    /// The limiter's delay line: the stereo frames queued for output, holding
    /// exactly the configured lookahead of the signal. Each frame carries the
    /// sequence number it entered the line with.
    limiter_delay: std::collections::VecDeque<(f64, u64)>,
    /// The limiter's sliding window maximum over the delay line: a decreasing
    /// list of (peak, sequence) candidates whose front is the loudest queued
    /// frame, so reading the window's peak costs amortized constant time per
    /// frame instead of a scan of the whole window.
    limiter_peaks: std::collections::VecDeque<(f64, u64)>,
    /// The sequence number the next frame entering the delay line takes.
    limiter_seq: u64,
    /// The limiter's current gain reduction in decibels (0 transparent).
    limiter_gain_db: f64,
}

fn measure_pcm_meter(samples: &[i16], scale: f64, meter_type: &str) -> (f32, f32) {
    if samples.is_empty() || scale <= 0.0 {
        return (0.0, 0.0);
    }
    let mut max_abs = 0.0f64;
    let mut true_pk = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut prev = 0.0f64;
    for &raw in samples {
        let v = (f64::from(raw) * scale / 32768.0).clamp(-1.0, 1.0);
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
        let mid = (0.5 * (prev + v)).abs();
        let tp = av.max(mid);
        if tp > true_pk {
            true_pk = tp;
        }
        sum_sq += v * v;
        prev = v;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt();
    match meter_type {
        "sample_peak" => (rms.clamp(0.0, 1.0) as f32, max_abs.clamp(0.0, 1.0) as f32),
        "lufs_momentary" => {
            let lufs_norm = if rms <= 1e-6 {
                0.0
            } else {
                let db = 20.0 * rms.log10();
                ((db + 60.0) / 60.0).clamp(0.0, 1.0)
            };
            (lufs_norm as f32, true_pk.clamp(0.0, 1.0) as f32)
        }
        _ => (rms.clamp(0.0, 1.0) as f32, true_pk.clamp(0.0, 1.0) as f32),
    }
}

/// Measure ITU-R BS.1770-4 / EBU R128 K-weighted momentary loudness (LUFS) on
/// a stereo 48 kHz PCM16 audio chunk (returns `-70.0` on digital silence).
pub fn measure_k_weighted_lufs(audio: &AudioChunk) -> f64 {
    if audio.samples.len() < 4 || audio.channels == 0 {
        return -70.0;
    }
    let ch = usize::from(audio.channels);
    let frames = audio.samples.len() / ch;
    if frames == 0 {
        return -70.0;
    }
    // Two-stage ITU-R BS.1770-4 K-weighting at 48 kHz:
    // Stage 1 (pre-filter shelf): b = [1.53512485958697, -2.69169618940638, 1.19839281085285],
    //                             a = [1.0, -1.69065929318241, 0.73248077421585]
    // Stage 2 (RLB high-pass):    b = [1.0, -2.0, 1.0],
    //                             a = [1.0, -1.99004745483398, 0.99007225036621]
    let mut total_energy = 0.0f64;
    for c in 0..ch.min(2) {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut u1, mut u2, mut v1, mut v2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut ch_sum = 0.0f64;
        for f in 0..frames {
            let x = f64::from(audio.samples[f * ch + c]) / 32768.0;
            let y = 1.53512485958697 * x
                - 2.69169618940638 * x1
                + 1.19839281085285 * x2
                + 1.69065929318241 * y1
                - 0.73248077421585 * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;

            let v = y - 2.0 * u1 + u2 + 1.99004745483398 * v1 - 0.99007225036621 * v2;
            u2 = u1;
            u1 = y;
            v2 = v1;
            v1 = v;
            ch_sum += v * v;
        }
        total_energy += ch_sum / frames as f64;
    }
    if total_energy <= 1e-12 {
        -70.0
    } else {
        (-0.691 + 10.0 * total_energy.log10()).clamp(-70.0, 0.0)
    }
}

/// Apply real-time streaming-safe pure-Rust `disc_library::audio_restoration::RestorationRack`
/// stages (impulse de-clicker, 60 Hz mains hum harmonic notch bank, sibilance de-esser, plus
/// smooth broadband floor suppression on ultra-quiet room noise — deliberately disabling
/// whole-file self-learning spectral subtraction so short live buffers never cancel active speech).
fn apply_live_audio_restoration(
    samples: &mut [f64],
    channels: usize,
    sample_rate: u32,
    preset: &str,
) {
    let preset_lc = preset.trim().to_ascii_lowercase();
    let ch = channels.max(1);
    if preset_lc.is_empty() || preset_lc == "off" || samples.len() < 64 * ch {
        return;
    }
    let frames = samples.len() / ch;
    let Ok(mut program) =
        disc_library::audio_restoration::AudioProgram::new(sample_rate.max(1), ch)
    else {
        return;
    };
    for c in 0..ch {
        let mut plane = Vec::with_capacity(frames);
        for f in 0..frames {
            plane.push((samples[f * ch + c] / 32768.0).clamp(-1.0, 1.0));
        }
        if program.set_channel(c, plane).is_err() {
            return;
        }
    }
    let mut settings = disc_library::audio_restoration::RestorationSettings::default();
    // Never run whole-file self-learning noise-profile subtraction on 20-40ms live buffers.
    settings.denoise.enabled = false;
    settings.leveler.enabled = false;
    let floor_gate_lin: f64 = match preset_lc.as_str() {
        "voice" => {
            settings.de_click.enabled = false;
            settings.de_hum.enabled = true;
            settings.de_esser.enabled = true;
            10.0_f64.powf(-50.0 / 20.0)
        }
        "broadcast" => {
            settings.de_click.enabled = true;
            settings.de_hum.enabled = true;
            settings.de_esser.enabled = true;
            10.0_f64.powf(-52.0 / 20.0)
        }
        "vinyl_tape" => {
            settings.de_click.enabled = true;
            settings.de_hum.enabled = true;
            settings.de_esser.enabled = false;
            0.0
        }
        "aggressive" => {
            settings.de_click.enabled = true;
            settings.de_hum.enabled = true;
            settings.de_esser.enabled = true;
            10.0_f64.powf(-44.0 / 20.0)
        }
        _ => return,
    };
    if let Ok(mut rack) = disc_library::audio_restoration::RestorationRack::new(settings) {
        if rack.process(&mut program).is_ok() {
            for c in 0..ch {
                if let Ok(plane) = program.channel(c) {
                    for f in 0..frames.min(plane.len()) {
                        let mut v = plane[f];
                        if floor_gate_lin > 0.0 && v.abs() < floor_gate_lin {
                            let ratio = v.abs() / floor_gate_lin;
                            v *= ratio * ratio; // smooth quadratic downward expansion on quiet room hiss
                        }
                        samples[f * ch + c] = (v * 32768.0).clamp(-32768.0, 32767.0);
                    }
                }
            }
        }
    }
}

/// Real-time 4-band adaptive subband noise suppression (`audio.noise_suppression_*`),
/// channel-linked across all active channels so spatial imaging never drifts.
fn apply_live_noise_suppression(
    samples: &mut [f64],
    channels: usize,
    dsp: &AudioMixDspConfig,
    state: &mut AudioMixDspState,
) {
    let ch = channels.max(1);
    if !dsp.noise_suppression_enabled || samples.len() < ch {
        return;
    }
    if state.ns_lp1.len() < ch {
        state.ns_lp1.resize(ch, 0.0);
        state.ns_lp2.resize(ch, 0.0);
        state.ns_lp3.resize(ch, 0.0);
    }
    let sr = f64::from(dsp.sample_rate.max(1));
    let min_gain = 10.0_f64.powf(dsp.noise_suppression_level_db.clamp(-70.0, 0.0) / 20.0);
    // 4-band one-pole crossover coefficients: ~250 Hz, ~1200 Hz, ~4500 Hz.
    let a1 = 1.0 - (-2.0 * std::f64::consts::PI * 250.0 / sr).exp();
    let a2 = 1.0 - (-2.0 * std::f64::consts::PI * 1_200.0 / sr).exp();
    let a3 = 1.0 - (-2.0 * std::f64::consts::PI * 4_500.0 / sr).exp();
    let env_coeff = one_pole_coefficient_at(8.0, dsp.sample_rate);
    let floor_fall = one_pole_coefficient_at(15.0, dsp.sample_rate);
    let floor_rise = one_pole_coefficient_at(1_200.0, dsp.sample_rate);
    let gain_attack = one_pole_coefficient_at(4.0, dsp.sample_rate);
    let gain_release = one_pole_coefficient_at(45.0, dsp.sample_rate);
    let method = dsp.noise_suppression_method.trim().to_ascii_lowercase();
    let mut bands = vec![[0.0f64; 4]; ch];

    for frame in samples.chunks_exact_mut(ch) {
        let mut band_peak = [0.0f64; 4];
        for c in 0..ch {
            let x = frame[c] / 32768.0;
            state.ns_lp1[c] += (x - state.ns_lp1[c]) * a1;
            state.ns_lp2[c] += (x - state.ns_lp2[c]) * a2;
            state.ns_lp3[c] += (x - state.ns_lp3[c]) * a3;
            let b0 = state.ns_lp1[c];
            let b1 = state.ns_lp2[c] - state.ns_lp1[c];
            let b2 = state.ns_lp3[c] - state.ns_lp2[c];
            let b3 = x - state.ns_lp3[c];
            bands[c] = [b0, b1, b2, b3];
            band_peak[0] = band_peak[0].max(b0.abs());
            band_peak[1] = band_peak[1].max(b1.abs());
            band_peak[2] = band_peak[2].max(b2.abs());
            band_peak[3] = band_peak[3].max(b3.abs());
        }
        if !state.ns_initialized {
            for b in 0..4 {
                state.ns_band_env[b] = band_peak[b];
                state.ns_band_floor[b] = band_peak[b].clamp(1e-5, 0.05);
                state.ns_band_gain[b] = 1.0;
            }
            state.ns_initialized = true;
        }
        for b in 0..4 {
            state.ns_band_env[b] += (band_peak[b] - state.ns_band_env[b]) * env_coeff;
            let env = state.ns_band_env[b].max(1e-9);
            // Track stationary noise floor without chasing active speech transients.
            if env < state.ns_band_floor[b] {
                state.ns_band_floor[b] += (env - state.ns_band_floor[b]) * floor_fall;
            } else if env < state.ns_band_floor[b] * 2.5 {
                state.ns_band_floor[b] += (env - state.ns_band_floor[b]) * floor_rise;
            }
            let floor = state.ns_band_floor[b].clamp(1e-6, 0.08);
            let snr = env / floor;
            let target_gain = match method.as_str() {
                "spectral_gate" => {
                    let threshold = floor * 2.2;
                    if env >= threshold {
                        1.0
                    } else {
                        let ratio = (env / threshold).clamp(0.0, 1.0);
                        min_gain + (1.0 - min_gain) * ratio * ratio
                    }
                }
                "wiener" => {
                    let e2 = env * env;
                    let n2 = (floor * 1.6) * (floor * 1.6);
                    ((e2 - n2) / e2).clamp(min_gain, 1.0)
                }
                _ => {
                    // Adaptive speech-preserving Wiener suppression: gentler over speech
                    // presence bands (250-4500 Hz) and firmer on low rumble / high hiss.
                    let over_sub = if b == 1 || b == 2 { 1.4 } else { 2.0 };
                    let e2 = env * env;
                    let n2 = (floor * over_sub) * (floor * over_sub);
                    let wiener = ((e2 - n2) / e2).clamp(0.0, 1.0);
                    let speech_boost = if (b == 1 || b == 2) && snr > 3.0 { 1.0 } else { wiener };
                    speech_boost.clamp(min_gain, 1.0)
                }
            };
            let coeff = if target_gain > state.ns_band_gain[b] {
                gain_attack
            } else {
                gain_release
            };
            state.ns_band_gain[b] += (target_gain - state.ns_band_gain[b]) * coeff;
        }
        for c in 0..ch {
            let y = bands[c][0] * state.ns_band_gain[0]
                + bands[c][1] * state.ns_band_gain[1]
                + bands[c][2] * state.ns_band_gain[2]
                + bands[c][3] * state.ns_band_gain[3];
            frame[c] = (y * 32768.0).clamp(-32768.0, 32767.0);
        }
    }
}

struct MixedSceneAudio {
    program: Option<AudioChunk>,
    stream_override: Option<AudioChunk>,
    vod: Option<Vec<f32>>,
    isolated_mic: Option<AudioChunk>,
    isolated_desktop: Option<AudioChunk>,
    isolated_sources: Vec<(u64, AudioChunk)>,
    /// Multi-track isolated buses (Tracks 1..=N, uncapped) routed according to
    /// `output.record_audio_tracks` for multi-track containers and live replay.
    recorded_tracks: std::collections::BTreeMap<u64, AudioChunk>,
    measured: std::collections::BTreeMap<u64, (f32, f32)>,
    /// The input and output loudness readings of every source that runs the
    /// live loudness filter, keyed by the track the source feeds. The input
    /// and output meters read these.
    loudness: std::collections::BTreeMap<u64, crate::planner::LiveLoudnessReading>,
    /// Effective global timeline sync offset (master offset + negative per-source
    /// anchor) to keep preview monitoring, recording, and streaming lockstep.
    effective_sync_offset_ms: f64,
    /// Smoothing window in milliseconds for runtime sync offset transitions.
    sync_smoothing_ms: f64,
}

fn remap_pcm_chunk_channels(audio: &AudioChunk, target_channels: usize, level: f64) -> AudioChunk {
    let in_ch = usize::from(audio.channels).max(1);
    let out_ch = target_channels.max(1);
    let frames = audio.samples.len() / in_ch;
    let mut samples = Vec::with_capacity(frames * out_ch);
    let mut out = vec![0.0f64; out_ch];
    for frame in audio.samples.chunks_exact(in_ch) {
        out.fill(0.0);
        if in_ch == out_ch {
            for c in 0..out_ch {
                out[c] = f64::from(frame[c]) * level;
            }
        } else if in_ch > 8 || out_ch > 8 {
            // Preserve all lower channels directly without capping at 8;
            // fold excess channels only when downmixing.
            let copy = in_ch.min(out_ch);
            for c in 0..copy {
                out[c] = f64::from(frame[c]) * level;
            }
            if out_ch == 1 {
                let sum: f64 = frame.iter().map(|&s| f64::from(s) * level).sum();
                out[0] = sum / in_ch as f64;
            } else if in_ch > out_ch {
                for c in copy..in_ch {
                    out[c % out_ch] += f64::from(frame[c]) * level * 0.7071;
                }
            }
        } else {
            let l = f64::from(frame[0]) * level;
            let r = if in_ch >= 2 { f64::from(frame[1]) * level } else { l };
            let mid = (l + r) * 0.5;
            match out_ch {
                1 => {
                    let sum: f64 = frame.iter().map(|&s| f64::from(s) * level).sum();
                    out[0] = sum / in_ch as f64;
                }
                2 => {
                    out[0] = l;
                    out[1] = r;
                    if in_ch >= 3 {
                        let c_val = f64::from(frame[2]) * level * 0.7071;
                        out[0] += c_val;
                        out[1] += c_val;
                    }
                    if in_ch >= 6 {
                        out[0] += f64::from(frame[4]) * level * 0.7071;
                        out[1] += f64::from(frame[5]) * level * 0.7071;
                    }
                    if in_ch >= 8 {
                        out[0] += f64::from(frame[6]) * level * 0.7071;
                        out[1] += f64::from(frame[7]) * level * 0.7071;
                    }
                }
                3 => {
                    // 2.1: L, R, LFE
                    out[0] = l;
                    out[1] = r;
                    out[2] = mid * 0.5;
                }
                4 => {
                    // 4.0 Quad: FL, FR, RL, RR
                    out[0] = l;
                    out[1] = r;
                    out[2] = l * 0.7071;
                    out[3] = r * 0.7071;
                }
                6 => {
                    // 5.1 SMPTE/ITU: FL, FR, FC, LFE, BL, BR
                    out[0] = l;
                    out[1] = r;
                    out[2] = mid * 0.7071;
                    out[3] = mid * 0.35;
                    out[4] = l * 0.7071;
                    out[5] = r * 0.7071;
                }
                8 => {
                    // 7.1 SMPTE/ITU: FL, FR, FC, LFE, BL, BR, SL, SR
                    out[0] = l;
                    out[1] = r;
                    out[2] = mid * 0.7071;
                    out[3] = mid * 0.35;
                    out[4] = l * 0.55;
                    out[5] = r * 0.55;
                    out[6] = l * 0.7071;
                    out[7] = r * 0.7071;
                }
                n => {
                    for c in 0..n {
                        out[c] = f64::from(frame[c % in_ch]) * level;
                    }
                }
            }
        }
        for c in 0..out_ch {
            samples.push(out[c].round().clamp(-32768.0, 32767.0) as i16);
        }
    }
    AudioChunk {
        sample_rate: audio.sample_rate,
        channels: out_ch as u16,
        samples,
    }
}

fn conform_pcm_chunk_format(
    audio: &AudioChunk,
    target_sample_rate: u32,
    target_channels: usize,
    level: f64,
) -> AudioChunk {
    let dst_rate = target_sample_rate.max(1);
    let src_rate = audio.sample_rate.max(1);
    let remapped = remap_pcm_chunk_channels(audio, target_channels, level);
    if src_rate == dst_rate {
        return remapped;
    }
    let ch = usize::from(remapped.channels).max(1);
    let as_f32: Vec<f32> = remapped
        .samples
        .iter()
        .map(|&s| f32::from(s) / 32_768.0)
        .collect();
    let mut resampler =
        disc_library::desktop_audio_loopback::StreamingResampler::new(src_rate, dst_rate, ch);
    let mut resampled = resampler.process(&as_f32);
    resampled.extend(resampler.finish());
    let samples = resampled
        .into_iter()
        .map(|s| (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16)
        .collect();
    AudioChunk {
        sample_rate: dst_rate,
        channels: remapped.channels,
        samples,
    }
}

fn scale_pcm_chunk(audio: &AudioChunk, level: f64) -> AudioChunk {
    remap_pcm_chunk_channels(audio, usize::from(audio.channels).max(1), level)
}

fn resolve_source_balance_sync(
    track_id: u64,
    keys: &[&str],
    track_balance: &std::collections::BTreeMap<u64, SourceBalanceSyncConfig>,
    dsp: &AudioMixDspConfig,
) -> SourceBalanceSyncConfig {
    if let Some(&live) = track_balance.get(&track_id) {
        return live;
    }
    for &k in keys {
        if let Some(&configured) = dsp.source_balance_sync.get(k) {
            return configured;
        }
    }
    SourceBalanceSyncConfig {
        smoothing_ms: dsp.master_balance_sync.smoothing_ms,
        ..SourceBalanceSyncConfig::default()
    }
}

fn apply_source_balance_sync_chunk(
    mut chunk: AudioChunk,
    state_key: &str,
    cfg: SourceBalanceSyncConfig,
    causal_delay_ms: f64,
    out_channels: usize,
    dsp_state: &mut AudioMixDspState,
) -> R<AudioChunk> {
    let already_active = dsp_state.source_balance_processors.contains_key(state_key);
    if !already_active && cfg.is_identity() && causal_delay_ms.abs() < 1e-9 {
        return Ok(chunk);
    }
    // Expand mono sources into stereo/multichannel before balance/pan so a
    // mono microphone or mono clip can pan smoothly across left/right.
    if chunk.channels == 1 && out_channels >= 2 && (cfg.balance.abs() > 1e-9 || cfg.pan_law != PanLaw::Balance) {
        chunk = remap_pcm_chunk_channels(&chunk, out_channels, 1.0);
    }
    let ch = usize::from(chunk.channels).max(1);
    let sr = chunk.sample_rate.max(1);
    if !dsp_state.source_balance_processors.contains_key(state_key) {
        let mut init = cfg;
        init.sync_offset_ms = causal_delay_ms;
        let created = SourceBalanceSyncProcessor::new(ch, sr, init)?;
        dsp_state
            .source_balance_processors
            .insert(state_key.to_owned(), created);
    }
    let proc = dsp_state
        .source_balance_processors
        .get_mut(state_key)
        .ok_or("Missing source balance/sync processor")?;
    proc.process_interleaved_i16(&mut chunk.samples, ch, sr, cfg, causal_delay_ms)?;
    Ok(chunk)
}

#[allow(dead_code)]
fn mix_scene_audio(
    session: &mut StudioSession,
    pts_ms: u64,
    loopback: Option<AudioChunk>,
    mic_input: Option<AudioChunk>,
    tracks: &std::collections::BTreeMap<u64, (bool, f64)>,
    solo_tracks: &std::collections::BTreeSet<u64>,
    dsp: &AudioMixDspConfig,
    dsp_state: &mut AudioMixDspState,
    app: Option<&ApplicationFrame>,
) -> R<MixedSceneAudio> {
    let empty_balance = std::collections::BTreeMap::new();
    mix_scene_audio_with_balance(
        session,
        pts_ms,
        loopback,
        mic_input,
        tracks,
        solo_tracks,
        &empty_balance,
        dsp,
        dsp_state,
        app,
    )
}

#[allow(clippy::too_many_arguments)]
fn mix_scene_audio_with_balance(
    session: &mut StudioSession,
    pts_ms: u64,
    loopback: Option<AudioChunk>,
    mic_input: Option<AudioChunk>,
    tracks: &std::collections::BTreeMap<u64, (bool, f64)>,
    solo_tracks: &std::collections::BTreeSet<u64>,
    track_balance: &std::collections::BTreeMap<u64, SourceBalanceSyncConfig>,
    dsp: &AudioMixDspConfig,
    dsp_state: &mut AudioMixDspState,
    app: Option<&ApplicationFrame>,
) -> R<MixedSceneAudio> {
    let out_channels = dsp.channel_count.max(1);
    let out_sample_rate = dsp.sample_rate.max(1);
    let master_balance_cfg = track_balance
        .get(&1)
        .copied()
        .or_else(|| dsp.source_balance_sync.get("track:1").copied())
        .or_else(|| dsp.source_balance_sync.get("master").copied())
        .unwrap_or(dsp.master_balance_sync);
    let master_sync_offset_ms =
        dsp.sync_offset_ms as f64 + master_balance_cfg.sync_offset_ms;
    let desktop_balance_cfg =
        resolve_source_balance_sync(3, &["desktop", "track:3"], track_balance, dsp);
    let mic_balance_cfg =
        resolve_source_balance_sync(2, &["mic", "track:2"], track_balance, dsp);

    // Pre-resolve active scene routes so negative per-source offsets anchor all
    // active sources together in a single causal delay group.
    let first_scene_source_track_id =
        app.map_or(FIRST_SCENE_SOURCE_TRACK_ID, |a| 3 + a.app_count as u64);
    let start_ms = std::mem::replace(&mut session.last_audio_pts, pts_ms);
    let current = audio_sources(session.scenes());
    let previous = session
        .active_transition
        .as_ref()
        .map(|tr| scene_audio_inputs(session.scenes().scenes.get(tr.from_scene)))
        .unwrap_or_default();
    let active_envelope = session
        .active_transition
        .as_ref()
        .map(|tr| (tr.effect.scene_audio(), tr.effect.duration_of(), tr.start_pts_ms));
    let mut routes: Vec<(u64, String, bool)> = Vec::with_capacity(current.len() + previous.len());
    for (index, id) in current.iter().enumerate() {
        let track_id = if let Some(tr) = session.active_transition.as_mut() {
            first_scene_source_track_id + (tr.track_id_for(id) - FIRST_SCENE_SOURCE_TRACK_ID)
        } else {
            first_scene_source_track_id + index as u64
        };
        routes.push((track_id, id.clone(), true));
    }
    for id in &previous {
        if current.contains(id) {
            continue;
        }
        let track_id = if let Some(tr) = session.active_transition.as_mut() {
            first_scene_source_track_id + (tr.track_id_for(id) - FIRST_SCENE_SOURCE_TRACK_ID)
        } else {
            first_scene_source_track_id + routes.len() as u64
        };
        routes.push((track_id, id.clone(), false));
    }
    let route_balance_cfgs: Vec<SourceBalanceSyncConfig> = routes
        .iter()
        .map(|(tid, id, _)| {
            let track_key = format!("track:{tid}");
            resolve_source_balance_sync(*tid, &[id.as_str(), track_key.as_str()], track_balance, dsp)
        })
        .collect();
    let mut group_offsets: Vec<f64> = Vec::with_capacity(2 + route_balance_cfgs.len() + 1);
    if loopback.is_some() {
        group_offsets.push(desktop_balance_cfg.sync_offset_ms);
    }
    if mic_input.is_some() {
        group_offsets.push(mic_balance_cfg.sync_offset_ms);
    }
    if let Some(app_frame) = app {
        group_offsets.push(app_frame.base_sync_offset_ms);
    }
    for cfg in &route_balance_cfgs {
        group_offsets.push(cfg.sync_offset_ms);
    }
    let (effective_sync_offset_ms, _) =
        compute_group_sync_delays(&group_offsets, master_sync_offset_ms);
    let base_negative_anchor_ms = effective_sync_offset_ms - master_sync_offset_ms;
    let desktop_causal_delay_ms =
        (desktop_balance_cfg.sync_offset_ms - base_negative_anchor_ms).max(0.0);
    let mic_causal_delay_ms =
        (mic_balance_cfg.sync_offset_ms - base_negative_anchor_ms).max(0.0);
    let any_solo = !solo_tracks.is_empty();
    let any_input_solo = solo_tracks.iter().any(|&t| t >= 2);
    let track_allowed = |track: u64| -> bool {
        if (track == 2 && dsp.mic_1_disabled) || (track == 3 && dsp.mic_2_disabled) {
            return false;
        }
        if let Some(ref enabled) = dsp.enabled_tracks {
            if track >= 2 && !enabled.contains(&track) {
                if !(dsp.vod_track_enabled && track == dsp.vod_track_index) {
                    return false;
                }
            }
        }
        if !any_solo {
            return true;
        }
        if track == 1 {
            true
        } else if any_input_solo {
            solo_tracks.contains(&track)
        } else {
            false
        }
    };
    let gain = |track: u64| -> f64 {
        if !track_allowed(track) {
            return 0.0;
        }
        match tracks.get(&track) {
            Some((true, _)) => 0.0,
            Some((false, db)) => 10.0_f64.powf(db / 20.0),
            None => 1.0,
        }
    };

    let mut measured = std::collections::BTreeMap::<u64, (f32, f32)>::new();
    let mut loudness = std::collections::BTreeMap::<
        u64,
        crate::planner::LiveLoudnessReading,
    >::new();
    let to_mix = |bus: &disc_library::studio_audio_mixer::Block| -> Vec<f64> {
        bus.samples().iter().map(|&s| f64::from(s) * 32768.0).collect()
    };
    let mut samples = app.map(|a| to_mix(&a.program)).unwrap_or_default();
    let need_separate_stream = app.is_some() || dsp.stream_audio_track > 1 || dsp.vod_track_enabled;
    let need_dedicated_vod_archive =
        app.is_none() && dsp.vod_track_enabled && dsp.stream_audio_track > 1;
    let mut stream_samples = app.map(|a| to_mix(&a.stream)).unwrap_or_default();
    let mut vod = app.and_then(|a| a.vod.as_ref()).map(to_mix);
    let mut vod_archive_samples = Vec::<f64>::new();
    let mut isolated_desktop: Option<AudioChunk> = None;
    let mut voice_mic = None;
    let mut isolated_mic: Option<AudioChunk> = None;
    if let Some(app) = app {
        for (id, block) in &app.channels {
            let pcm = application_audio::pcm(block);
            measured.insert(*id, measure_pcm_meter(&pcm, 1.0, &dsp.meter_type));
            if *id == 2 {
                if dsp.voice_chain.is_some() { voice_mic = Some(to_mix(block)); }
                isolated_mic = Some(AudioChunk { sample_rate: 48_000, channels: 2, samples: pcm });
            }
        }
    }
    let mut isolated_sources: Vec<(u64, AudioChunk)> = Vec::new();
    let mut track_chunks: std::collections::BTreeMap<u64, AudioChunk> = Default::default();
    let add_to = |buf: &mut Vec<f64>,
                  audio: &AudioChunk,
                  level: f64,
                  envelope: Option<(disc_library::scene_transitions::AudioPlan, u64, u64, bool)>|
     -> R<()> {
        let in_ch = usize::from(audio.channels);
        if audio.sample_rate == 0 || in_ch == 0 {
            return Err("Scene audio source must provide positive sample rate and channel count".into());
        }
        let mapped_storage;
        let samples_slice: &[i16] = if audio.sample_rate == out_sample_rate && in_ch == out_channels {
            &audio.samples
        } else {
            mapped_storage = conform_pcm_chunk_format(audio, out_sample_rate, out_channels, 1.0);
            &mapped_storage.samples
        };
        if buf.len() < samples_slice.len() {
            buf.resize(samples_slice.len(), 0.0);
        }
        let mut level_at_sample = level;
        let frames = samples_slice.len() / out_channels;
        for frame_idx in 0..frames {
            if let Some((plan, duration, start, incoming)) = envelope {
                // take_audio_since returns the PCM interval ending at this PTS.
                let remaining = (frames - frame_idx) as f64 * 1000.0 / f64::from(out_sample_rate);
                let elapsed = pts_ms as f64 - start as f64 - remaining;
                let (out, next) = if elapsed < 0.0 {
                    (u16::MAX, 0)
                } else if elapsed >= duration as f64 {
                    (0, u16::MAX)
                } else {
                    plan.gains_at(elapsed, duration)
                };
                level_at_sample =
                    level * f64::from(if incoming { next } else { out }) / f64::from(u16::MAX);
            }
            let base = frame_idx * out_channels;
            for ch in 0..out_channels {
                buf[base + ch] += f64::from(samples_slice[base + ch]) * level_at_sample;
            }
        }
        Ok(())
    };
    let apply_per_source = |chunk: AudioChunk,
                            keys: &[&str],
                            track_id: u64,
                            loudness: &mut std::collections::BTreeMap<
                                u64,
                                crate::planner::LiveLoudnessReading,
                            >,
                            dsp: &AudioMixDspConfig,
                            state: &mut AudioMixDspState|
     -> R<AudioChunk> {
        let room = crate::dereverberation::source_settings(&dsp.dereverberation, keys);
        let chain = keys.iter().find_map(|&k| dsp.source_filters.get(k));
        if chain.is_none() && room.is_none() {
            state.source_states.remove(keys[0]);
            return Ok(chunk);
        }
        let st = state.source_states.entry(keys[0].to_owned()).or_default();
        let default_chain = SourceFilterChainConfig::default();
        let config = chain.unwrap_or(&default_chain);
        let filtered = apply_source_filter_chain(chunk, config, st, room)?;
        if config.loudness_enabled {
            loudness.insert(track_id, st.loudness_reading.clone());
        }
        Ok(filtered)
    };
    // Broadcast sidechain ducking: the microphone is the key and every
    // other source is ducked while the voice speaks. The detector runs once
    // per block over the key; with no microphone the key is silence, so the
    // hold runs down and the duck opens again.
    if let Some(settings) = &dsp.duck {
        let rate = out_sample_rate.max(1);
        let rebuild = dsp_state
            .duck
            .as_ref()
            .map_or(true, |(current, current_rate, _)| {
                current != settings || *current_rate != rate
            });
        if rebuild {
            dsp_state.duck = Some((
                *settings,
                rate,
                disc_library::audio_ducking::DuckEngine::new(settings, rate),
            ));
        }
    } else {
        dsp_state.duck = None;
    }
    if let Some((_, _, engine)) = dsp_state.duck.as_mut() {
        let block_frames = loopback
            .as_ref()
            .map(|audio| audio.samples.len() / usize::from(audio.channels).max(1))
            .unwrap_or(0);
        let (key, key_channels): (Vec<f32>, usize) = match &mic_input {
            Some(mic) => {
                let ch = usize::from(mic.channels).max(1);
                (
                    mic.samples.iter().map(|&s| f32::from(s) / 32768.0).collect(),
                    ch,
                )
            }
            None => (vec![0.0; block_frames * out_channels.max(1)], out_channels.max(1)),
        };
        engine.advance(&key, key_channels);
    }
    let auto_levels = session.settings().automation.levels;
    if let Some(raw_audio) = loopback {
        let mut audio = apply_per_source(
            raw_audio,
            &["desktop", "track:1", "track:3"],
            3,
            &mut loudness,
            dsp,
            dsp_state,
        )?;
        audio = apply_source_balance_sync_chunk(
            audio,
            "desktop",
            desktop_balance_cfg,
            desktop_causal_delay_ms,
            out_channels,
            dsp_state,
        )?;
        if auto_levels {
            dsp_state.desktop.balance(&mut audio, -22.0);
        }
        if let Some((_, _, engine)) = dsp_state.duck.as_mut() {
            audio = duck_audio_chunk(&audio, engine);
        }
        let track3_gain = match tracks.get(&3) {
            Some((true, _)) => 0.0,
            Some((false, db)) => 10.0_f64.powf(db / 20.0),
            None => 1.0,
        };
        let loop_gain = if !dsp.desktop_capture_enabled
            || (any_input_solo && !solo_tracks.contains(&1) && !solo_tracks.contains(&3))
        {
            0.0
        } else {
            track3_gain
        };
        measured.insert(3, measure_pcm_meter(&audio.samples, loop_gain, &dsp.meter_type));
        add_to(&mut samples, &audio, loop_gain, None)?;
        if need_separate_stream {
            let include_in_stream = if dsp.stream_audio_track > 1 {
                dsp.stream_audio_track == 3
            } else {
                !(dsp.vod_track_enabled && dsp.vod_track_index == 3)
            };
            if include_in_stream {
                add_to(&mut stream_samples, &audio, loop_gain, None)?;
            }
        }
        if need_dedicated_vod_archive && dsp.vod_track_index != 3 {
            add_to(&mut vod_archive_samples, &audio, loop_gain, None)?;
        }
        if loop_gain > 0.0 {
            let scaled = conform_pcm_chunk_format(&audio, out_sample_rate, out_channels, loop_gain);
            track_chunks.insert(3, scaled.clone());
            isolated_desktop = Some(scaled);
        }
    }
    // Track 2: Live OS Microphone / Aux 1 capture (`WasapiMicCapture` on Windows, PipeWire/ALSA on Linux).
    if let Some(raw_mic) = mic_input {
        let mut mic_audio = apply_per_source(
            raw_mic,
            &["mic", "track:2"],
            2,
            &mut loudness,
            dsp,
            dsp_state,
        )?;
        mic_audio = apply_source_balance_sync_chunk(
            mic_audio,
            "mic",
            mic_balance_cfg,
            mic_causal_delay_ms,
            out_channels,
            dsp_state,
        )?;
        if auto_levels {
            dsp_state.microphone.balance(&mut mic_audio, -17.0);
        }
        let mic_gain = gain(2);
        measured.insert(2, measure_pcm_meter(&mic_audio.samples, mic_gain, &dsp.meter_type));
        add_to(&mut samples, &mic_audio, mic_gain, None)?;
        if dsp.voice_chain.is_some() {
            let mut mic = Vec::new();
            add_to(&mut mic, &mic_audio, mic_gain, None)?;
            voice_mic = Some(mic);
        }
        if mic_gain > 0.0 {
            let scaled = conform_pcm_chunk_format(&mic_audio, out_sample_rate, out_channels, mic_gain);
            track_chunks.insert(2, scaled.clone());
            isolated_mic = Some(scaled);
        }
        if need_separate_stream {
            let include_in_stream = if dsp.stream_audio_track > 1 {
                dsp.stream_audio_track == 2
            } else {
                !(dsp.vod_track_enabled && dsp.vod_track_index == 2)
            };
            if include_in_stream {
                add_to(&mut stream_samples, &mic_audio, mic_gain, None)?;
            }
        }
        if need_dedicated_vod_archive && dsp.vod_track_index != 2 {
            add_to(&mut vod_archive_samples, &mic_audio, mic_gain, None)?;
        }
    }
    for ((track_id, id, incoming), src_balance_cfg) in routes.into_iter().zip(route_balance_cfgs) {
        let Some(source) = session.registry_mut().get_mut(&id) else {
            continue;
        };
        let Some(raw_audio) = source.take_audio_since(start_ms, pts_ms)? else {
            continue;
        };
        let track_key = format!("track:{track_id}");
        let mut audio = apply_per_source(
            raw_audio,
            &[id.as_str(), track_key.as_str()],
            track_id,
            &mut loudness,
            dsp,
            dsp_state,
        )?;
        let src_causal_delay_ms =
            (src_balance_cfg.sync_offset_ms - base_negative_anchor_ms).max(0.0);
        audio = apply_source_balance_sync_chunk(
            audio,
            &id,
            src_balance_cfg,
            src_causal_delay_ms,
            out_channels,
            dsp_state,
        )?;
        if auto_levels {
            dsp_state.sources.entry(id.clone()).or_default().balance(&mut audio, -22.0);
        }
        if let Some((_, _, engine)) = dsp_state.duck.as_mut() {
            audio = duck_audio_chunk(&audio, engine);
        }
        let envelope = active_envelope
            .filter(|_| !incoming || !previous.contains(&id))
            .map(|(plan, duration, start)| (plan, duration, start, incoming));
        if let Some(app) = app {
            if audio.sample_rate != out_sample_rate || usize::from(audio.channels) != out_channels {
                audio = conform_pcm_chunk_format(&audio, out_sample_rate, out_channels, 1.0);
            }
            audio.samples.resize(app.program.samples().len(), 0);
        }
        let tr_gain = gain(track_id);
        measured.insert(track_id, measure_pcm_meter(&audio.samples, tr_gain, &dsp.meter_type));
        add_to(&mut samples, &audio, tr_gain, envelope)?;
        if let Some(archive) = vod.as_mut() {
            if track_id != dsp.vod_track_index {
                add_to(archive, &audio, tr_gain, envelope)?;
            }
        }
        if tr_gain > 0.0 {
            let scaled = conform_pcm_chunk_format(&audio, out_sample_rate, out_channels, tr_gain);
            track_chunks.insert(track_id, scaled.clone());
            isolated_sources.push((track_id, scaled));
        }
        if need_separate_stream {
            let include_in_stream = if dsp.stream_audio_track > 1 {
                track_id == dsp.stream_audio_track
            } else {
                app.is_some() || !(dsp.vod_track_enabled && track_id == dsp.vod_track_index)
            };
            if include_in_stream {
                add_to(&mut stream_samples, &audio, tr_gain, envelope)?;
            }
        }
        if need_dedicated_vod_archive && track_id != dsp.vod_track_index {
            add_to(&mut vod_archive_samples, &audio, tr_gain, envelope)?;
        }
    }
    if samples.is_empty() {
        return Ok(MixedSceneAudio {
            program: None,
            stream_override: None,
            vod: None,
            isolated_mic,
            isolated_desktop,
            isolated_sources,
            recorded_tracks: std::collections::BTreeMap::new(),
            measured,
            loudness,
            effective_sync_offset_ms,
            sync_smoothing_ms: master_balance_cfg.smoothing_ms,
        });
    }
    let master = if dsp.enabled_tracks.as_ref().is_some_and(|set| !set.contains(&1)) {
        0.0
    } else {
        gain(1)
    };
    for v in &mut samples {
        *v *= master;
    }
    if need_separate_stream {
        // Advance both delay lines on the program clock even when the selected
        // source supplies a shorter block or falls silent.
        stream_samples.resize(samples.len(), 0.0);
    }
    for v in &mut stream_samples {
        *v *= master;
    }
    if need_dedicated_vod_archive {
        vod_archive_samples.resize(samples.len(), 0.0);
        for v in &mut vod_archive_samples {
            *v *= master;
        }
    }

    // Apply master bus balance/pan/mono downmix smoothly across program,
    // stream, and archive mixes so preview monitoring, recording, and
    // streaming stay identical.
    let master_bus_cfg = SourceBalanceSyncConfig {
        sync_offset_ms: 0.0,
        ..master_balance_cfg
    };
    let master_balance_active =
        !master_bus_cfg.is_identity() || dsp_state.master_balance_processor.is_some();
    if master_balance_active {
        if dsp_state.master_balance_processor.is_none() {
            dsp_state.master_balance_processor = Some(SourceBalanceSyncProcessor::new(
                out_channels,
                out_sample_rate,
                master_bus_cfg,
            )?);
        }
        if let Some(proc) = dsp_state.master_balance_processor.as_mut() {
            proc.process_interleaved_f64(
                &mut samples,
                out_channels,
                out_sample_rate,
                master_bus_cfg,
                0.0,
            )?;
        }
        if need_separate_stream {
            if dsp_state.stream_balance_processor.is_none() {
                dsp_state.stream_balance_processor = Some(SourceBalanceSyncProcessor::new(
                    out_channels,
                    out_sample_rate,
                    master_bus_cfg,
                )?);
            }
            if let Some(proc) = dsp_state.stream_balance_processor.as_mut() {
                proc.process_interleaved_f64(
                    &mut stream_samples,
                    out_channels,
                    out_sample_rate,
                    master_bus_cfg,
                    0.0,
                )?;
            }
        }
        if need_dedicated_vod_archive {
            if dsp_state.vod_balance_processor.is_none() {
                dsp_state.vod_balance_processor = Some(SourceBalanceSyncProcessor::new(
                    out_channels,
                    out_sample_rate,
                    master_bus_cfg,
                )?);
            }
            if let Some(proc) = dsp_state.vod_balance_processor.as_mut() {
                proc.process_interleaved_f64(
                    &mut vod_archive_samples,
                    out_channels,
                    out_sample_rate,
                    master_bus_cfg,
                    0.0,
                )?;
            }
        }
    }

    // Remove only the microphone contribution, process it, then restore it
    // over the equally delayed desktop and media. Isolated tracks stay dry.
    if let Some(settings) = dsp.voice_chain.as_ref() {
        let mic = voice_mic.as_deref().unwrap_or_default();
        voice_front(&mut dsp_state.voice_chain, settings, out_sample_rate, out_channels, &mut samples, mic, master)?;
        if need_separate_stream {
            let routed = if app.is_some() {
                matches!(dsp.stream_audio_track, 1 | 2)
            } else if dsp.stream_audio_track > 1 {
                dsp.stream_audio_track == 2
            } else {
                !(dsp.vod_track_enabled && dsp.vod_track_index == 2)
            };
            voice_front(&mut dsp_state.voice_stream_chain, settings, out_sample_rate, out_channels,
                &mut stream_samples, if routed { mic } else { &[] }, master)?;
            voice_rear(&mut dsp_state.voice_stream_chain, &mut stream_samples)?;
        }
        if need_dedicated_vod_archive || vod.is_some() {
            let archive = if let Some(bus) = vod.as_mut() {
                bus.resize(samples.len(), 0.0);
                for v in bus.iter_mut() { *v *= master; }
                bus
            } else { &mut vod_archive_samples };
            voice_front(&mut dsp_state.voice_vod_chain, settings, out_sample_rate, out_channels, archive,
                if dsp.vod_track_index != 2 { mic } else { &[] }, master)?;
            voice_rear(&mut dsp_state.voice_vod_chain, archive)?;
        }
    }
    apply_live_audio_restoration(&mut samples, out_channels, out_sample_rate, &dsp.restoration_preset);
    program_dynamics(&mut samples, out_channels, out_sample_rate, dsp, dsp_state, &track_chunks);
    voice_rear(&mut dsp_state.voice_chain, &mut samples)?;

    // Stage 6: Lookahead peak limiter (channel-linked across 1..=8 channels).
    let ceiling = if dsp.limiter_enabled {
        limit_samples_with_lookahead_channels(
            &mut samples,
            out_channels,
            &mut dsp_state.program_limiter,
            dsp,
        );
        if need_separate_stream {
            limit_samples_with_lookahead_channels(
                &mut stream_samples,
                out_channels,
                &mut dsp_state.stream_limiter,
                dsp,
            );
        }
        if let Some(bus) = vod.as_mut().filter(|_| dsp.voice_chain.is_some()) {
            limit_samples_with_lookahead_channels(bus, out_channels, &mut dsp_state.vod_limiter, dsp);
        }
        if need_dedicated_vod_archive {
            limit_samples_with_lookahead_channels(
                &mut vod_archive_samples,
                out_channels,
                &mut dsp_state.vod_limiter,
                dsp,
            );
        }
        limiter_ceiling(dsp.ceiling_db)
    } else {
        f64::from(i16::MAX)
    };
    let out_samples: Vec<i16> = samples
        .into_iter()
        .map(|value| value.round().clamp(-ceiling, ceiling) as i16)
        .collect();
    let stream_out = need_separate_stream.then(|| AudioChunk {
        sample_rate: out_sample_rate,
        channels: out_channels as u16,
        samples: stream_samples
            .into_iter()
            .map(|value| value.round().clamp(-ceiling, ceiling) as i16)
            .collect(),
    });
    let vod_archive_out = if !dsp.vod_track_enabled {
        None
    } else if need_dedicated_vod_archive {
        Some(AudioChunk {
            sample_rate: out_sample_rate,
            channels: out_channels as u16,
            samples: vod_archive_samples
                .into_iter()
                .map(|value| value.round().clamp(-ceiling, ceiling) as i16)
                .collect(),
        })
    } else {
        stream_out.clone()
    };
    measured.insert(1, measure_pcm_meter(&out_samples, 1.0, &dsp.meter_type));
    let program_chunk = AudioChunk {
        sample_rate: out_sample_rate,
        channels: out_channels as u16,
        samples: out_samples,
    };

    // Assemble isolated output buses (Tracks 1..=N; uncapped).
    let mut recorded_tracks = std::collections::BTreeMap::new();
    let track_enabled = |id: u64| -> bool {
        dsp.enabled_tracks
            .as_ref()
            .map_or(true, |set| set.contains(&id))
    };
    if track_enabled(1) {
        recorded_tracks.insert(1, program_chunk.clone());
    }
    for (tid, ch_chunk) in track_chunks {
        if tid >= 2 && track_enabled(tid) {
            recorded_tracks.insert(tid, ch_chunk);
        }
    }
    // Only populate the archive track when `stream.vod_track_enabled` is true,
    // and always bind it to the true archive/VOD mix (never to an unrelated
    // `stream.audio_track` override or a flip-flopping source fallback).
    if dsp.vod_track_enabled {
        if let Some(vod) = vod_archive_out {
            if dsp.vod_track_index >= 2 {
                recorded_tracks.insert(dsp.vod_track_index, vod);
            }
        }
    }

    Ok(MixedSceneAudio {
        program: Some(program_chunk),
        stream_override: stream_out,
        vod: vod.map(|bus| bus.into_iter().map(|v| {
            let level = if dsp.voice_chain.is_some() { v } else { v * master };
            (level.clamp(-ceiling, ceiling) / 32768.0) as f32
        }).collect()),
        isolated_mic,
        isolated_desktop,
        isolated_sources,
        recorded_tracks,
        measured,
        loudness,
        effective_sync_offset_ms,
        sync_smoothing_ms: master_balance_cfg.smoothing_ms,
    })
}

/// Isolated application stems are dry f32 PCM. Give them the program delay
/// without changing their precision. A routed archive already has that delay.
fn aligned_application_stems(
    lines: &mut Vec<std::collections::VecDeque<f32>>,
    dry: &[&[f32]],
    archive: Option<&[f32]>,
    delay: usize,
    input: usize,
    output: usize,
) -> R<Vec<Vec<f32>>> {
    while lines.len() < dry.len() {
        let mut line = std::collections::VecDeque::new();
        line.try_reserve_exact(delay).map_err(|e| e.to_string())?;
        line.resize(delay, 0.0);
        lines.push(line);
    }
    let align = |mut block: Vec<f32>| {
        if output < input {
            block.drain(..input - output);
        } else if output > input {
            block.resize(output, 0.0);
            block.rotate_right(output - input);
        }
        block
    };
    let mut result = Vec::new();
    for (index, line) in lines.iter_mut().enumerate() {
        let src = dry.get(index).copied().unwrap_or_default();
        line.extend(src.iter().copied().take(input));
        line.resize(delay + input, 0.0);
        result.push(align(line.drain(..input).collect()));
    }
    if let Some(wet) = archive {
        let mut block = wet.to_vec();
        block.resize(input, 0.0);
        result.push(align(block));
    }
    Ok(result)
}

fn voice_front(
    slot: &mut Option<disc_library::live_voice_chain::VoiceChain>,
    settings: &disc_library::live_voice_chain::VoiceChainSettings,
    sample_rate: u32,
    channels: usize,
    bus: &mut [f64],
    mic: &[f64],
    master: f64,
) -> R<()> {
    if slot.is_none() {
        *slot = Some(disc_library::live_voice_chain::VoiceChain::new(sample_rate.max(1), channels, settings)?);
    }
    let chain = slot.as_mut().ok_or("Missing voice processor")?;
    if chain.settings() != settings { chain.apply(settings)?; }
    let mut voice = vec![0.0; bus.len()];
    for ((mix, sample), &input) in bus.iter_mut().zip(&mut voice).zip(mic) {
        *mix -= input * master;
        *sample = input * master / 32768.0;
    }
    chain.process_source(0, &mut voice)?;
    chain.process_bypass(0, bus)?;
    for (mix, sample) in bus.iter_mut().zip(voice) {
        *mix += sample * 32768.0;
    }
    Ok(())
}

fn voice_rear(
    slot: &mut Option<disc_library::live_voice_chain::VoiceChain>,
    bus: &mut [f64],
) -> R<()> {
    if let Some(chain) = slot {
        for value in bus.iter_mut() { *value /= 32768.0; }
        chain.process_programme(bus)?;
        for value in bus.iter_mut() { *value *= 32768.0; }
    }
    Ok(())
}

fn program_dynamics(
    samples: &mut [f64],
    out_channels: usize,
    out_sample_rate: u32,
    dsp: &AudioMixDspConfig,
    dsp_state: &mut AudioMixDspState,
    track_chunks: &std::collections::BTreeMap<u64, AudioChunk>,
) {
    // Stage 1: Real-time adaptive noise suppression (`audio.noise_suppression_*`).
    apply_live_noise_suppression(samples, out_channels, dsp, dsp_state);

    // Stage 2: Noise gate with separately tunable attack, hold, and release.
    if dsp.noise_gate_enabled && !samples.is_empty() {
        let peak_norm = samples
            .iter()
            .fold(0.0f64, |m, &s| m.max(s.abs() / 32768.0));
        let hold_frames =
            (dsp.noise_gate_hold_ms.max(0.0) * (f64::from(out_sample_rate) / 1_000.0)).round()
                as usize;
        let block_frames = samples.len() / out_channels;
        if dsp_state.gate_open {
            if peak_norm >= dsp.noise_gate_close_lin {
                dsp_state.gate_hold_remaining = hold_frames;
            } else if dsp_state.gate_hold_remaining > block_frames {
                dsp_state.gate_hold_remaining -= block_frames;
            } else {
                dsp_state.gate_hold_remaining = 0;
                dsp_state.gate_open = false;
            }
        } else if peak_norm >= dsp.noise_gate_open_lin {
            dsp_state.gate_open = true;
            dsp_state.gate_hold_remaining = hold_frames;
        }
        let target = if dsp_state.gate_open { 1.0 } else { 0.0 };
        let coefficient = if target > dsp_state.gate_gain {
            one_pole_coefficient(dsp.effective_gate_attack_ms())
        } else {
            one_pole_coefficient(dsp.effective_gate_release_ms())
        };
        for frame in samples.chunks_exact_mut(out_channels) {
            dsp_state.gate_gain = (dsp_state.gate_gain
                + (target - dsp_state.gate_gain) * coefficient)
                .clamp(0.0, 1.0);
            for s in frame.iter_mut() {
                *s *= dsp_state.gate_gain;
            }
        }
    }

    // Stage 3: Downward expander / gate-expander (`audio.expander_*`).
    if dsp.expander_enabled && !samples.is_empty() {
        let thresh = dsp.expander_threshold_lin * 32768.0;
        let eff_ratio = if dsp.expander_preset.eq_ignore_ascii_case("gate") {
            dsp.expander_ratio.max(10.0)
        } else {
            dsp.expander_ratio.max(1.0)
        };
        let use_rms = !dsp.expander_detector.eq_ignore_ascii_case("peak");
        let rms_coeff = one_pole_coefficient(10.0);
        let attack = one_pole_coefficient(dsp.expander_attack_ms);
        let release = one_pole_coefficient(dsp.expander_release_ms);
        let out_gain = dsp.expander_output_gain_lin;
        for frame in samples.chunks_exact_mut(out_channels) {
            let level = if use_rms {
                let mean_sq = frame.iter().map(|&s| s * s).sum::<f64>() / out_channels as f64;
                dsp_state.exp_rms_sq += (mean_sq - dsp_state.exp_rms_sq) * rms_coeff;
                dsp_state.exp_rms_sq.max(0.0).sqrt()
            } else {
                frame.iter().fold(0.0f64, |m, &s| m.max(s.abs()))
            };
            let target_db = if thresh > 0.0 && level < thresh {
                let safe_lvl = level.max(thresh * 1e-4);
                let below_db = 20.0 * (safe_lvl / thresh).log10(); // negative
                (below_db * (eff_ratio - 1.0)).clamp(-60.0, 0.0)
            } else {
                0.0
            };
            // Attack moves gain up toward unity when signal rises; release attenuates downward.
            let coeff = if target_db > dsp_state.exp_gain_db {
                attack
            } else {
                release
            };
            dsp_state.exp_gain_db += (target_db - dsp_state.exp_gain_db) * coeff;
            let gain = 10.0_f64.powf(dsp_state.exp_gain_db / 20.0) * out_gain;
            for s in frame.iter_mut() {
                *s *= gain;
            }
        }
    }

    // Stage 4: True multi-band parametric channel equalizer (64-bit RBJ biquad cascade)
    // across all active output channels with per-band type, frequency, gain dB, and Q.
    if dsp.eq_enabled {
        apply_parametric_eq(
            samples,
            out_channels,
            f64::from(out_sample_rate),
            &dsp.eq_bands,
            &mut dsp_state.eq_state,
        );
    }

    // Stage 5: Channel-linked downward compressor with independent attack/release,
    // makeup output gain, and optional sidechain ducking track.
    if dsp.compressor_enabled {
        let thresh = dsp.compressor_thresh_lin * 32768.0;
        let inv_ratio = 1.0 / dsp.compressor_ratio.max(1.0);
        let attack = one_pole_coefficient(dsp.effective_compressor_attack_ms());
        let release = one_pole_coefficient(dsp.effective_compressor_release_ms());
        let out_gain = dsp.compressor_output_gain_lin;
        let sidechain = (dsp.compressor_sidechain_track > 0)
            .then(|| track_chunks.get(&dsp.compressor_sidechain_track))
            .flatten();
        for (frame_idx, frame) in samples.chunks_exact_mut(out_channels).enumerate() {
            let av = if let Some(sc) = sidechain {
                let sc_ch = usize::from(sc.channels).max(1);
                let base = frame_idx * sc_ch;
                if base + sc_ch <= sc.samples.len() {
                    sc.samples[base..base + sc_ch]
                        .iter()
                        .fold(0.0f64, |m, &s| m.max(f64::from(s).abs()))
                } else {
                    0.0
                }
            } else {
                frame.iter().fold(0.0f64, |m, &s| m.max(s.abs()))
            };
            let target_db = if av > thresh && thresh > 0.0 {
                20.0 * ((thresh + (av - thresh) * inv_ratio) / av).log10()
            } else {
                0.0
            };
            let coefficient = if target_db < dsp_state.comp_gain_db {
                attack
            } else {
                release
            };
            dsp_state.comp_gain_db += (target_db - dsp_state.comp_gain_db) * coefficient;
            let gain = 10.0f64.powf(dsp_state.comp_gain_db / 20.0) * out_gain;
            for s in frame.iter_mut() {
                *s *= gain;
            }
        }
    }
}

/// The one-pole smoothing coefficient for one frame at `sample_rate` Hz for a
/// time constant given in milliseconds.
fn one_pole_coefficient_at(time_ms: f64, sample_rate: u32) -> f64 {
    let frames_per_ms = f64::from(sample_rate.max(1)) / 1_000.0;
    1.0 - (-1.0 / (time_ms.max(0.01) * frames_per_ms)).exp()
}

/// The one-pole smoothing coefficient for one frame at 48 kHz for a time
/// constant given in milliseconds.
fn one_pole_coefficient(time_ms: f64) -> f64 {
    one_pole_coefficient_at(time_ms, 48_000)
}

/// The linear output ceiling for a ceiling given in decibels below full scale.
/// Full scale is 32768, so -1.0 dB is the -1 dBFS brickwall the product ships.
/// The value is used exactly as the registry holds it: the sound level rule
/// accepts -70..0 dB and the engine never moves a value inside that band.
fn limiter_ceiling(ceiling_db: f64) -> f64 {
    32768.0 * 10.0f64.powf(ceiling_db / 20.0)
}

/// Apply the product's lookahead peak limiter to one stereo mixed block.
fn limit_samples_with_lookahead(
    samples: &mut [f64],
    dsp_state: &mut LimiterState,
    dsp: &AudioMixDspConfig,
) {
    limit_samples_with_lookahead_channels(samples, 2, dsp_state, dsp);
}

/// Apply the product's lookahead peak limiter to an uncapped multichannel mixed block.
/// The configured lookahead (`audio.lookahead_ms`) delays the signal so the gain
/// envelope sees the peaks coming; `audio.attack_ms` and `audio.release_ms`
/// shape how fast the gain moves; `audio.ceiling_db` is the maximum peak above
/// full scale. The delay line and the gain envelope live in the state, so the
/// limiter runs continuously across blocks.
fn limit_samples_with_lookahead_channels(
    samples: &mut [f64],
    channels: usize,
    dsp_state: &mut LimiterState,
    dsp: &AudioMixDspConfig,
) {
    let ch = channels.max(1);
    let ceiling_lin = limiter_ceiling(dsp.ceiling_db);
    let lookahead_frames =
        (dsp.lookahead_ms.max(0.0) * (f64::from(dsp.sample_rate.max(1)) / 1_000.0)).round()
            as usize;
    let attack = one_pole_coefficient_at(dsp.attack_ms, dsp.sample_rate);
    let release = one_pole_coefficient_at(dsp.release_ms, dsp.sample_rate);
    let move_gain = |state: &mut LimiterState, peak: f64| -> f64 {
        let target_db = if peak > ceiling_lin {
            20.0 * (ceiling_lin / peak).log10()
        } else {
            0.0
        };
        let coefficient = if target_db < state.limiter_gain_db {
            attack
        } else {
            release
        };
        state.limiter_gain_db += (target_db - state.limiter_gain_db) * coefficient;
        10.0f64.powf(state.limiter_gain_db / 20.0)
    };
    if lookahead_frames == 0 {
        // No lookahead: an instantaneous peak limiter with the same envelope.
        dsp_state.limiter_delay.clear();
        dsp_state.limiter_peaks.clear();
        for frame in samples.chunks_exact_mut(ch) {
            let peak = frame.iter().fold(0.0f64, |m, &s| m.max(s.abs()));
            let gain = move_gain(dsp_state, peak);
            for s in frame.iter_mut() {
                *s *= gain;
            }
        }
        return;
    }
    let window = lookahead_frames * ch;
    while dsp_state.limiter_delay.len() > window {
        let (_, seq) = dsp_state.limiter_delay.pop_front().unwrap_or((0.0, 0));
        drop_peak_candidates_from(dsp_state, seq);
    }
    while dsp_state.limiter_delay.len() < window {
        let seq = dsp_state.limiter_seq;
        dsp_state.limiter_seq += 1;
        dsp_state.limiter_delay.push_back((0.0, seq));
        push_peak_candidate(dsp_state, 0.0, seq);
    }
    let mut popped = vec![0.0f64; ch];
    for frame in samples.chunks_exact_mut(ch) {
        let mut seq_left = 0u64;
        for c in 0..ch {
            let seq = dsp_state.limiter_seq;
            dsp_state.limiter_seq += 1;
            dsp_state.limiter_delay.push_back((frame[c], seq));
            push_peak_candidate(dsp_state, frame[c].abs(), seq);
        }
        for c in 0..ch {
            let (y, s_seq) = dsp_state.limiter_delay.pop_front().unwrap_or((0.0, 0));
            popped[c] = y;
            seq_left = s_seq;
        }
        drop_peak_candidates_from(dsp_state, seq_left);
        let queued_peak = dsp_state.limiter_peaks.front().map_or(0.0, |&(peak, _)| peak);
        let mut peak = queued_peak;
        for c in 0..ch {
            peak = peak.max(popped[c].abs());
        }
        let gain = move_gain(dsp_state, peak);
        for c in 0..ch {
            frame[c] = popped[c] * gain;
        }
    }
}

/// Drain every remaining sample held inside `dsp_state`'s lookahead delay line
/// through the same peak envelope and ceiling clamp so capture stop never drops
/// the final `lookahead_ms` of audio.
fn drain_limiter_tail(
    dsp_state: &mut LimiterState,
    dsp: &AudioMixDspConfig,
    channels: usize,
) -> Option<AudioChunk> {
    if !dsp.limiter_enabled || dsp_state.limiter_delay.is_empty() {
        return None;
    }
    let ch = channels.max(1);
    let queued_samples = (dsp_state.limiter_delay.len() / ch) * ch;
    if queued_samples == 0 {
        dsp_state.limiter_delay.clear();
        dsp_state.limiter_peaks.clear();
        return None;
    }
    let mut zeros = vec![0.0f64; queued_samples];
    limit_samples_with_lookahead_channels(&mut zeros, ch, dsp_state, dsp);
    dsp_state.limiter_delay.clear();
    dsp_state.limiter_peaks.clear();
    let ceiling = limiter_ceiling(dsp.ceiling_db);
    let out_samples: Vec<i16> = zeros
        .into_iter()
        .map(|value| value.round().clamp(-ceiling, ceiling) as i16)
        .collect();
    Some(AudioChunk {
        sample_rate: dsp.sample_rate.max(1),
        channels: ch as u16,
        samples: out_samples,
    })
}

/// Advance delayed microphone and bypass audio together before draining the
/// desk limiter. Taking each processor ensures stop can only emit its tail once.
fn voice_tail(
    slot: &mut Option<disc_library::live_voice_chain::VoiceChain>,
    sample_rate: u32,
    ch: usize,
) -> R<Vec<f64>> {
    let Some(chain) = slot.as_ref() else { return Ok(Vec::new()) };
    let settings = chain.settings().clone();
    let mut tail = Vec::new();
    let count = chain.latency().checked_mul(ch).ok_or("Voice delay overflow")?;
    tail.try_reserve_exact(count).map_err(|e| e.to_string())?;
    tail.resize(count, 0.0);
    voice_front(slot, &settings, sample_rate, ch, &mut tail, &[], 1.0)?;
    Ok(tail)
}

fn finish_audio_bus(
    mut tail: Vec<f64>,
    slot: &mut Option<disc_library::live_voice_chain::VoiceChain>,
    limiter: &mut LimiterState,
    dsp: &AudioMixDspConfig,
    ch: usize,
) -> R<Option<AudioChunk>> {
    voice_rear(slot, &mut tail)?;
    *slot = None;
    if tail.is_empty() {
        return Ok(drain_limiter_tail(limiter, dsp, ch));
    }
    let ceiling = if dsp.limiter_enabled {
        limit_samples_with_lookahead_channels(&mut tail, ch, limiter, dsp);
        limiter_ceiling(dsp.ceiling_db)
    } else { f64::from(i16::MAX) };
    let mut samples: Vec<i16> = tail.into_iter()
        .map(|v| v.round().clamp(-ceiling, ceiling) as i16).collect();
    if let Some(desk) = drain_limiter_tail(limiter, dsp, ch) {
        samples.extend(desk.samples);
    }
    Ok(Some(AudioChunk { sample_rate: dsp.sample_rate.max(1), channels: ch as u16, samples }))
}

fn drain_archive_tail(state: &mut AudioMixDspState, dsp: &AudioMixDspConfig, ch: usize) -> R<Option<AudioChunk>> {
    let tail = voice_tail(&mut state.voice_vod_chain, dsp.sample_rate.max(1), ch)?;
    finish_audio_bus(tail, &mut state.voice_vod_chain, &mut state.vod_limiter, dsp, ch)
}

fn drain_audio_dsp_tail(
    state: &mut AudioMixDspState,
    dsp: &AudioMixDspConfig,
    program_aligner: &mut LiveAudioTimelineAligner,
    stream_aligner: &mut LiveAudioTimelineAligner,
) -> R<Option<(u64, AudioChunk, Option<AudioChunk>)>> {
    let ch = dsp.channel_count.max(1);
    let rate = dsp.sample_rate.max(1);
    let mut program = voice_tail(&mut state.voice_chain, rate, ch)?;
    if !program.is_empty() {
        apply_live_audio_restoration(&mut program, ch, rate, &dsp.restoration_preset);
        program_dynamics(&mut program, ch, rate, dsp, state, &Default::default());
    }
    let prog_tail = match finish_audio_bus(program, &mut state.voice_chain, &mut state.program_limiter, dsp, ch)? {
        Some(chunk) => program_aligner.align_chunk(chunk)?,
        None => None,
    };
    let stream = voice_tail(&mut state.voice_stream_chain, rate, ch)?;
    let stream_tail = match finish_audio_bus(stream, &mut state.voice_stream_chain, &mut state.stream_limiter, dsp, ch)? {
        Some(chunk) => stream_aligner.align_chunk(chunk)?.map(|(_, chunk)| chunk),
        None => None,
    };
    Ok(prog_tail.map(|(pts_ms, chunk)| (pts_ms, chunk, stream_tail)))
}

/// Record one frame's peak in the limiter's sliding window maximum. A
/// candidate the new peak dominates can never be the window's loudest frame
/// while the new frame is queued, so it leaves the list; the front of the
/// list is always the loudest frame the delay line currently holds.
fn push_peak_candidate(state: &mut LimiterState, peak: f64, seq: u64) {
    while matches!(state.limiter_peaks.back(), Some(&(dominated, _)) if dominated <= peak) {
        state.limiter_peaks.pop_back();
    }
    state.limiter_peaks.push_back((peak, seq));
}

/// Remove the peak candidates for the frames that have left the delay line.
/// Sequence numbers are handed out in the order frames enter the line, so
/// every candidate at or behind the last frame that left is no longer in the
/// window.
fn drop_peak_candidates_from(state: &mut LimiterState, last_left: u64) {
    while matches!(state.limiter_peaks.front(), Some(&(_, seq)) if seq <= last_left) {
        state.limiter_peaks.pop_front();
    }
}

pub fn parse_color_source_bgra(id: &str) -> [u8; 4] {
    let trimmed = id.trim().trim_start_matches('#');
    if matches!(trimmed.len(), 6 | 8) && trimmed.bytes().all(|c| c.is_ascii_hexdigit()) {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&trimmed[0..2], 16),
            u8::from_str_radix(&trimmed[2..4], 16),
            u8::from_str_radix(&trimmed[4..6], 16),
        ) {
            let alpha = trimmed.get(6..).and_then(|s| u8::from_str_radix(s, 16).ok()).unwrap_or(255);
            return [b, g, r, alpha];
        }
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "red" => [32, 32, 220, 255],
        "green" => [48, 196, 48, 255],
        "blue" => [220, 96, 32, 255],
        "cyan" => [220, 200, 32, 255],
        "amber" | "yellow" => [32, 190, 240, 255],
        "white" => [235, 235, 235, 255],
        "black" => [12, 12, 12, 255],
        _ => [32, 40, 56, 255],
    }
}

pub fn detect_linux_v4l2_loopback() -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let entries = std::fs::read_dir("/sys/class/video4linux").ok()?;
        for entry in entries.flatten() {
            let name_path = entry.path().join("name");
            if let Ok(label) = std::fs::read_to_string(&name_path) {
                let lower = label.to_ascii_lowercase();
                if lower.contains("loopback") || lower.contains("dummy") || lower.contains("virtual") {
                    let dev = PathBuf::from("/dev").join(entry.file_name());
                    if std::fs::OpenOptions::new().write(true).open(&dev).is_ok() {
                        return Some(dev);
                    }
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Render a one-shot composited frame for `scene_index` (`0..scenes.len()`)
/// so the Studio Preview and Standby Program monitors show real scene imagery.
pub fn render_preview_scene_snapshot(settings: &EngineSettings, scene_index: usize) -> Option<Frame> {
    let mut session = StudioSession::load(settings).ok()?;
    if scene_index >= session.scenes().scenes.len() {
        return None;
    }
    let clock: Clock = Arc::new(AtomicU64::new(0));
    let target_layers: Vec<_> = session
        .scenes()
        .scenes
        .get(scene_index)?
        .layers
        .iter()
        .filter(|l| l.visible)
        .map(|l| (l.source.kind, l.source.id.clone()))
        .collect();
    let w = session.scenes().scenes[scene_index].width;
    let h = session.scenes().scenes[scene_index].height;
    if target_layers.is_empty()
        || target_layers
            .iter()
            .any(|(k, _)| matches!(*k, SourceKind::Screen | SourceKind::Window))
    {
        if let Ok(rect) = DisplaySource::configured_display(settings).or_else(|_| DisplaySource::primary_display()) {
            attach_display(&mut session, rect, clock.clone());
            for (kind, id) in &target_layers {
                if matches!(*kind, SourceKind::Screen | SourceKind::Window) && id != DISPLAY_SOURCE_ID {
                    session.registry_mut().register(
                        id,
                        Box::new(DisplaySource::for_scene_layer(
                            *kind,
                            id,
                            rect,
                            clock.clone(),
                            settings,
                        )),
                    );
                }
            }
        }
    }
    let runtime_reg = crate::engine_cli::runtime_settings().ok();
    for (kind, id) in target_layers {
        match kind {
            SourceKind::Color => {
                session.registry_mut().register(
                    &id,
                    Box::new(ColorSource {
                        color: parse_color_source_bgra(&id),
                        width: w,
                        height: h,
                        pts_ms: 0,
                    }),
                );
            }
            SourceKind::MediaFile => {
                if let Ok(src) = MediaFileSource::open(Path::new(&id), clock.clone()) {
                    session.registry_mut().register(&id, Box::new(src));
                }
            }
            SourceKind::Sdi => {
                let reg = crate::engine_cli::runtime_settings().ok();
                if let Ok(mut cfg) = super::sdi::SdiSourceConfig::from_settings_and_registry(
                    &settings.studio,
                    reg.as_ref(),
                ) {
                    if cfg.apply_source_id(&id).is_ok() {
                        if let Ok(tel) = session.registry_mut().register_sdi(&id, &cfg) {
                            session.track_sdi_telemetry(tel);
                        }
                    }
                }
            }
            SourceKind::WebPage => {
                let registry = crate::engine_cli::runtime_settings().ok();
                if let Ok(request) =
                    crate::web_page::scene_source_request(&id, w, h, registry.as_ref())
                {
                    if let Ok(src) =
                        super::sources::WebPageFrameSource::open(request, clock.clone())
                    {
                        session.registry_mut().register(&id, Box::new(src));
                    }
                }
            }
            SourceKind::Image | SourceKind::ImageSlideshow => {
                let _ = session.registry_mut().register_image(&id, &id);
            }
            SourceKind::Text => {
                session.registry_mut().register_text(&id, &id, w, h);
            }
            SourceKind::Browser => {
                let stop_preview = Arc::new(AtomicBool::new(true));
                let _ = session
                    .registry_mut()
                    .register_browser(&id, &id, w, h, stop_preview);
            }
            SourceKind::GameCapture => {
                let _ = session.registry_mut().register_game_capture_with_settings(
                    &id,
                    &id,
                    clock.clone(),
                    runtime_reg.as_ref(),
                );
            }
            _ => {}
        }
    }
    session.render_scene_frame(scene_index, 0).ok()
}

/// Give every registered source the delay it carries.
///
/// The delays come from the control the operation writes to, so a delay set
/// while the capture runs reaches the compositor on the next frame. The work
/// is skipped when neither the delays nor the set of sources has changed
/// since the last frame.
fn apply_render_delay(
    registry: &mut SourceRegistry,
    control: &Arc<Mutex<RenderDelayControl>>,
    applied: &mut Option<(u64, usize)>,
) {
    let (generation, count) = {
        let Ok(held) = control.lock() else {
            return;
        };
        (held.generation(), registry.len())
    };
    if !applied.is_some_and(|(seen, seen_count)| seen == generation && seen_count == count) {
        let (default, sources) = {
            let Ok(held) = control.lock() else {
                return;
            };
            (*held.default_spec(), held.specs().clone())
        };
        for id in registry.ids() {
            let spec = sources.get(&id).copied().unwrap_or(default);
            registry.set_render_delay(&id, &spec);
        }
        *applied = Some((generation, count));
    }
    // The state of the delays is what the surfaces report.
    let reports = registry.render_delay_reports();
    if let Ok(mut held) = control.lock() {
        held.set_reports(reports);
    }
}

/// Give every registered source the scroll it carries.
///
/// The scrolls come from the control the operation writes to, so a scroll, a
/// pause or a reset set while the capture runs reaches the compositor on the
/// next frame. A reset takes the pictures back to their start; the scroll
/// they carry is kept. The work is skipped when neither the scrolls, the
/// resets nor the set of sources has changed since the last frame.
fn apply_scroll(
    registry: &mut SourceRegistry,
    control: &Arc<Mutex<ScrollControl>>,
    applied: &mut Option<(u64, u64, std::collections::BTreeMap<String, u64>, usize)>,
) {
    let (generation, reset_epoch, source_epochs, count) = {
        let Ok(held) = control.lock() else {
            return;
        };
        (
            held.generation(),
            held.reset_epoch(),
            held.source_reset_epochs().clone(),
            registry.len(),
        )
    };
    let (seen_generation, seen_reset, seen_source_epochs, seen_count) = applied
        .as_ref()
        .cloned()
        .unwrap_or((0, 0, std::collections::BTreeMap::new(), 0));
    // The first frame always applies, so a scroll the settings carry is on
    // the sources before the first picture goes out.
    let first = applied.is_none();
    let specs_changed =
        first || generation != seen_generation || count != seen_count;
    let reset_all = reset_epoch > seen_reset;
    let mut resets: Vec<String> = Vec::new();
    for (id, epoch) in &source_epochs {
        if *epoch > seen_source_epochs.get(id).copied().unwrap_or(0) {
            resets.push(id.clone());
        }
    }
    if specs_changed || reset_all || !resets.is_empty() {
        if specs_changed {
            let (default, sources) = {
                let Ok(held) = control.lock() else {
                    return;
                };
                (*held.default_spec(), held.specs().clone())
            };
            for id in registry.ids() {
                let spec = sources.get(&id).copied().unwrap_or(default);
                registry.set_scroll(&id, &spec);
            }
        }
        for id in &resets {
            registry.reset_scroll(id);
        }
        if reset_all {
            registry.reset_all_scroll();
        }
        *applied = Some((generation, reset_epoch, source_epochs, count));
    }
    // The state of the scrolls is what the surfaces report.
    let reports = registry.scroll_reports();
    if let Ok(mut held) = control.lock() {
        held.set_reports(reports);
    }
}

pub(crate) fn register_scene_sources(
    session: &mut StudioSession,
    settings: &EngineSettings,
    clock: &Clock,
    pre_resolved: Option<CaptureRect>,
    stop: &Arc<AtomicBool>,
    registry: Option<&crate::settings_registry::SettingsRegistry>,
) -> R<Vec<String>> {
    let mut game_capture_notes = Vec::new();
    let active_idx = session.scenes().active;
    let all_visible: Vec<_> = session
        .scenes()
        .scenes
        .iter()
        .enumerate()
        .flat_map(|(idx, scene)| {
            scene
                .layers
                .iter()
                .filter(|layer| layer.visible)
                .map(move |layer| (idx == active_idx, layer.source.kind, layer.source.id.clone(), scene.width, scene.height))
        })
        .collect();
    let active_has_layers = all_visible.iter().any(|(is_act, _, _, _, _)| *is_act);
    let active_needs_display = !active_has_layers
        || all_visible.iter().any(|(is_act, kind, _, _, _)| {
            *is_act && matches!(*kind, SourceKind::Screen | SourceKind::Window)
        });
    let any_needs_display = active_needs_display
        || all_visible
            .iter()
            .any(|(_, kind, _, _, _)| matches!(*kind, SourceKind::Screen | SourceKind::Window));
    if any_needs_display {
        let resolved_rect = match pre_resolved {
            Some(rect) => Ok(rect),
            None => DisplaySource::configured_display(settings),
        };
        match resolved_rect {
            Ok(rect) => {
                attach_display(session, rect, clock.clone());
                for (_, kind, id, _, _) in &all_visible {
                    if matches!(*kind, SourceKind::Screen | SourceKind::Window)
                        && id != DISPLAY_SOURCE_ID
                    {
                        session.registry_mut().register(
                            id,
                            Box::new(DisplaySource::for_scene_layer(
                                *kind,
                                id,
                                rect,
                                clock.clone(),
                                settings,
                            )),
                        );
                    }
                }
            }
            Err(err) if active_needs_display => return Err(err),
            Err(_) => {
                // Only an inactive scene references a display/window source; do not
                // fail an active synthetic Color, Media, or network-stream scene.
                // If the session later switches to that scene, `register_scene_sources`
                // runs again with `active_needs_display = true` and fails honestly.
            }
        }
    }
    for (is_active, kind, id, width, height) in all_visible {
        match kind {
            SourceKind::Color => {
                session.registry_mut().register(
                    &id,
                    Box::new(ColorSource {
                        color: parse_color_source_bgra(&id),
                        width,
                        height,
                        pts_ms: 0,
                    }),
                );
            }
            SourceKind::MediaFile if is_active => {
                if !session.registry_mut().contains(&id) {
                    // `source_switch` without an explicit `id` creates an unbound
                    // placeholder slot whose id equals `SourceKind::MediaFile.name()`
                    // (`"media"`). Only open a file when an actual path is bound
                    // (or a file literally exists at that path); bound paths on
                    // the active scene still fail honestly if unreadable.
                    let is_unbound_placeholder =
                        id == SourceKind::MediaFile.name() && !Path::new(&id).is_file();
                    if !is_unbound_placeholder {
                        match MediaFileSource::open(Path::new(&id), clock.clone()) {
                            Ok(src) => {
                                session.registry_mut().register(&id, Box::new(src));
                            }
                            Err(err) if is_active => return Err(err),
                            Err(_) => {
                                // Only an inactive scene references a missing or
                                // unreadable media file; do not fail the active
                                // scene. Switching to that scene re-runs
                                // `register_scene_sources` with `is_active = true`
                                // and reports the error honestly.
                            }
                        }
                    }
                }
            }
            SourceKind::Image | SourceKind::ImageSlideshow if is_active => {
                if !session.registry_mut().contains(&id) {
                    session.registry_mut().register_image(&id, &id)?;
                }
            }
            SourceKind::Text => {
                if !session.registry_mut().contains(&id) {
                    session.registry_mut().register_text(&id, &id, width, height);
                }
            }
            SourceKind::Browser if is_active => {
                // These sources signal their own worker on drop. A layer
                // change must never set the recorder or camera stop flag.
                if !session.registry_mut().contains(&id) {
                    session
                        .registry_mut()
                        .register_browser(&id, &id, width, height, Arc::default())?;
                }
            }
            SourceKind::GameCapture if !session.registry_mut().contains(&id) => {
                // The layer's identity names the window to follow, layered over
                // the saved game-capture settings. A desktop that reports no
                // window falls back only when `fallback` is enabled, and the
                // studio summary carries the reason instead of hiding it.
                if let Some(note) = session.registry_mut().register_game_capture_with_settings(
                    &id,
                    &id,
                    clock.clone(),
                    registry,
                )? {
                    game_capture_notes.push(format!("game capture '{id}': {note}"));
                }
            }
            SourceKind::Srt if is_active => {
                // A scene refresh can reference the same running listener.
                // Keep its socket and decoder state across layer changes.
                if session.registry_mut().contains(&id) {
                    continue;
                }
                let endpoint = Endpoint::parse(&id)?;
                let Endpoint::Srt { host, port, .. } = endpoint else {
                    return Err("SRT scene source requires an srt endpoint".into());
                };
                use std::net::ToSocketAddrs;
                let bind = (host.as_str(), port)
                    .to_socket_addrs()
                    .map_err(|error| format!("Resolve stream listener: {error}"))?
                    .next()
                    .ok_or("Stream listener has no address")?;
                let passphrase = crate::engine_cli::stream_passphrase()?.unwrap_or_default();
                let source = super::stream::SrtStreamSource::open_listener_until_stopped(
                    bind,
                    &passphrase,
                    Duration::from_secs(30),
                    stop,
                )?;
                session.registry_mut().register_srt(&id, source);
            }
            SourceKind::Rist if is_active => {
                if session.registry_mut().contains(&id) {
                    continue;
                }
                let endpoint = Endpoint::parse(&id)?;
                let Endpoint::Rist { url, .. } = endpoint else {
                    return Err("RIST scene source requires a rist:// endpoint".into());
                };
                let passphrase = crate::engine_cli::rist_passphrase().ok().flatten();
                let source = super::stream::RistStreamSource::open_from_url(
                    &url,
                    passphrase.as_deref(),
                )?;
                session.registry_mut().register_rist(&id, source);
            }
            SourceKind::NetworkStream if is_active => {
                if session.registry_mut().contains(&id) {
                    continue;
                }
                session
                    .registry_mut()
                    .register_network_stream(&id, &id, Arc::default())?;
            }
            SourceKind::WhepStream if is_active => {
                if session.registry_mut().contains(&id) {
                    continue;
                }
                match super::whep::parse_source_target(&id)? {
                    super::whep::WhepSourceTarget::Local { endpoint, resource } => {
                        session
                            .registry_mut()
                            .register_whep(&id, &endpoint, &resource, Arc::default())?;
                    }
                    super::whep::WhepSourceTarget::RemoteUrl(url) => {
                        session
                            .registry_mut()
                            .register_whep_url(&id, &url, None, Arc::default())?;
                    }
                }
            }
            SourceKind::Sdi if is_active => {
                if session.registry_mut().contains(&id) {
                    continue;
                }
                let reg = crate::engine_cli::runtime_settings().ok();
                let mut cfg = super::sdi::SdiSourceConfig::from_settings_and_registry(
                    &settings.studio,
                    reg.as_ref(),
                )?;
                cfg.apply_source_id(&id)?;
                let tel = session.registry_mut().register_sdi(&id, &cfg)?;
                session.track_sdi_telemetry(tel);
            }
            SourceKind::WebPage if is_active => {
                if session.registry_mut().contains(&id) {
                    continue;
                }
                let registry = crate::engine_cli::runtime_settings().ok();
                let request =
                    crate::web_page::scene_source_request(&id, width, height, registry.as_ref())?;
                session.registry_mut().register(
                    &id,
                    Box::new(super::sources::WebPageFrameSource::open(request, clock.clone())?),
                );
            }
            SourceKind::Camera if is_active => {
                // A scene refresh can name the device a running source already
                // holds, and the guided tape deck registers its own camera
                // source before the scene sources are resolved.
                if session.registry_mut().contains(&id) {
                    continue;
                }
                // A host with no capture device leaves the layer unserved: the
                // compositor skips it and every other source keeps recording.
                // The video_capture_device operation is what reports the
                // missing device, so one absent camera never fails a session.
                let _ = crate::video_capture_device::register(session.registry_mut(), &id);
            }
            SourceKind::AudioOutput | SourceKind::ApplicationAudio if is_active => {
                if session.registry_mut().contains(&id) {
                    continue;
                }
                let sel = disc_library::desktop_audio_loopback::selected_studio_source();
                let mode_override = sel
                    .resource_mode
                    .as_deref()
                    .and_then(disc_library::memory_budget::ResourceMode::parse);
                let target_kind = if kind == SourceKind::ApplicationAudio {
                    disc_library::desktop_audio_loopback::SourceTargetKind::Application
                } else {
                    disc_library::desktop_audio_loopback::SourceTargetKind::Monitor
                };
                let source = DesktopAudioFrameSource::open_for_kind_with_budget_and_format(
                    target_kind,
                    &id,
                    sel.queue_limit_ms,
                    mode_override,
                    sel.sync_offset_ms,
                    sel.sample_rate,
                    sel.channels,
                )?;
                session.registry_mut().register(&id, Box::new(source));
            }
            _ => {}
        }
    }

    Ok(game_capture_notes)
}

struct MediaFileSource {
    clip: crate::footage::Clip,
    video: Option<Box<crate::footage::PrecisionVideoReader>>,
    clock: Clock,
    audio_at: u64,
}

impl MediaFileSource {
    fn open(path: &Path, clock: Clock) -> R<Self> {
        // Pull AVC pictures by presentation index. Opening an entire movie
        // up front can take longer than the capture itself. The mixer uses
        // only the primary soundtrack, in the reader's usual language order.
        let indexed = crate::media_pipeline::mp4::read_tracks(path).is_ok_and(|tracks| {
            tracks
                .iter()
                .find(|t| t.is_video())
                .is_some_and(|v| matches!(v.codec.as_str(), "avc1" | "avc3"))
                && tracks
                    .iter()
                    .filter(|t| t.is_audio())
                    .all(|t| t.codec == "mp4a" && !t.sizes.is_empty())
        });
        let (mut clip, video) = if indexed {
            // PrecisionVideoReader::open_budgeted has a two-picture minimum
            // cache. Sequential playback needs the current and previous frame.
            let mut reader = Box::new(crate::footage::PrecisionVideoReader::open(path, 2)?);
            reader.load_frame(0)?;
            let mut audio = Vec::new();
            if reader.header().audio_tracks != 0 {
                let status = disc_library::memory_budget::shared_status();
                let budget = (!status.mode.is_yolo()).then_some(status.headroom_system);
                audio.push(reader.read_audio_track(0, budget)?.0);
            }
            let header = reader.header();
            let clip = crate::footage::Clip {
                width: header.width,
                height: header.height,
                fps: header.fps,
                frames: Vec::new(),
                audio,
            };
            (clip, Some(reader))
        } else {
            let clip = crate::footage::read(path)?;
            if clip.frames.is_empty() {
                return Err("Media source has no video frames".into());
            }
            (clip, None)
        };
        clip.audio = clip
            .audio
            .into_iter()
            .map(|sound| {
                // ExtraTrackBlock carries 1 through 8 channels on
                // this bus. Other layouts use the existing stereo fold (2).
                if (1..=8).contains(&sound.channels) {
                    sound
                } else {
                    crate::audio_mastering::fold_to_channels(
                        &sound,
                        2,
                        crate::audio_mastering::LowFrequencyRouting::Drop,
                    )
                }
            })
            .collect();
        Ok(Self {
            clip,
            video,
            clock,
            audio_at: 0,
        })
    }

    fn frame_count(&self) -> usize {
        self.video
            .as_ref()
            .map_or(self.clip.frames.len(), |reader| reader.header().frame_count)
    }
}

impl FrameSource for MediaFileSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let pts = self.clock.load(Ordering::Relaxed);
        let position = u128::from(pts) * u128::from(self.clip.fps.0)
            / (1_000 * u128::from(self.clip.fps.1));
        let index = usize::try_from(position % self.frame_count() as u128)
            .map_err(|_| "Media frame index exceeds the host address space")?;
        let decoded;
        let rgb = if let Some(reader) = &mut self.video {
            let crate::footage::PrecisionFrame::Yuv(frame) = reader.load_frame(index)? else {
                return Err("Unexpected AVC picture format".into());
            };
            let (y, u, v) = frame.to_yuv420p8();
            decoded = crate::media_pipeline::color::yuv420p_to_rgb24(
                &y,
                &u,
                &v,
                self.clip.width,
                self.clip.height,
            )?;
            &decoded
        } else {
            &self.clip.frames[index]
        };
        // RGB24 has 3 bytes per pixel. BGRA8 has 4, with opaque alpha 255.
        let mut bgra = Vec::with_capacity(self.clip.width * self.clip.height * 4);
        for pixel in rgb.chunks_exact(3) {
            bgra.extend_from_slice(&[pixel[2], pixel[1], pixel[0], 255]);
        }
        Ok(Some(Frame::from_bgra(
            u32::try_from(self.clip.width).map_err(|_| "Media width exceeds frame format")?,
            u32::try_from(self.clip.height).map_err(|_| "Media height exceeds frame format")?,
            pts,
            bgra,
        )?))
    }

    fn take_audio_since(&mut self, start_ms: u64, end_ms: u64) -> R<Option<AudioChunk>> {
        self.audio_at = self.audio_at.max(start_ms);
        self.take_audio(end_ms)
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<AudioChunk>> {
        let Some(sound) = self.clip.audio.first() else { return Ok(None) };
        let ch = sound.channels.clamp(1, 8);
        if sound.frames() == 0 || pts_ms <= self.audio_at { return Ok(None) }
        let start = (u128::from(self.audio_at) * 48_000 / 1000) as usize;
        let end = (u128::from(pts_ms) * 48_000 / 1000) as usize;
        self.audio_at = pts_ms;
        let mut samples = Vec::with_capacity((end - start) * ch);
        let video_frames_at_48k = (self.frame_count() as u128 * 48_000
            * u128::from(self.clip.fps.1) / u128::from(self.clip.fps.0)).max(1);
        for output_frame in start..end {
            let within_video = output_frame as u128 % video_frames_at_48k;
            let source_pos = within_video as f64 * f64::from(sound.sample_rate) / 48_000.0;
            if source_pos >= sound.frames() as f64 {
                samples.extend(std::iter::repeat_n(0i16, ch));
                continue;
            }
            let first = source_pos.floor() as usize;
            let next = (first + 1).min(sound.frames() - 1);
            let fraction = (source_pos - first as f64) as f32;
            for channel in 0..ch {
                let left = sound.samples[first * ch + channel];
                let right = sound.samples[next * ch + channel];
                let value = left + (right - left) * fraction;
                samples.push((value.clamp(-1.0, 1.0) * 32767.0).round() as i16);
            }
        }
        Ok(Some(AudioChunk { sample_rate: 48_000, channels: ch as u16, samples }))
    }
}

struct ProgramOutputs(Vec<Box<dyn PacketSink>>);
impl PacketSink for ProgramOutputs {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let mut first_err: Option<String> = None;
        for sink in &mut self.0 {
            if let Err(err) = sink.write_packet(packet) {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
    fn finish(&mut self) -> R<()> {
        let mut first_err: Option<String> = None;
        for sink in &mut self.0 {
            if let Err(err) = sink.finish() {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
    fn wants_keyframe(&self) -> bool {
        self.0.iter().any(|sink| sink.wants_keyframe())
    }
}

fn parse_live_video_codec(label: &str) -> disc_os_ffi::h264_annexb::LiveVideoCodec {
    match label.trim().to_ascii_lowercase().as_str() {
        "hevc" | "h265" | "h.265" | "hvc1" => disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc,
        "av1" | "av01" => disc_os_ffi::h264_annexb::LiveVideoCodec::Av1,
        _ => disc_os_ffi::h264_annexb::LiveVideoCodec::H264,
    }
}

pub(crate) enum LiveVideoEncoder {
    #[cfg(windows)]
    HardwareMf(disc_os_ffi::media_mf::MfLiveVideoEncoder),
    #[cfg(target_os = "linux")]
    HardwareNvenc(disc_os_ffi::media_linux::NvencLiveVideoEncoder),
    #[cfg(target_os = "linux")]
    HardwareVulkan(disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder),
    #[cfg(target_os = "linux")]
    HardwareVaapi(disc_os_ffi::media_linux::VaapiLiveVideoEncoder),
    SoftwareCabac(crate::media_pipeline::h264::RealH264Encoder),
}

#[cfg(any(windows, target_os = "linux"))]
fn i420_planes_to_nv12(y: &[u8], u: &[u8], v: &[u8], dst: &mut Vec<u8>) {
    let y_len = y.len();
    let uv_len = u.len().min(v.len());
    dst.clear();
    dst.reserve(y_len + uv_len * 2);
    dst.extend_from_slice(y);
    for i in 0..uv_len {
        dst.push(u[i]);
        dst.push(v[i]);
    }
}

#[cfg(any(windows, target_os = "linux"))]
fn i420_planes_to_p010(y: &[u8], u: &[u8], v: &[u8], dst: &mut Vec<u8>) {
    let y_len = y.len();
    let uv_len = u.len().min(v.len());
    dst.clear();
    dst.reserve((y_len + uv_len * 2) * 2);
    for &sample in y {
        let s16 = (u16::from(sample) << 8) | u16::from(sample);
        dst.extend_from_slice(&s16.to_le_bytes());
    }
    for i in 0..uv_len {
        let u16v = (u16::from(u[i]) << 8) | u16::from(u[i]);
        let v16v = (u16::from(v[i]) << 8) | u16::from(v[i]);
        dst.extend_from_slice(&u16v.to_le_bytes());
        dst.extend_from_slice(&v16v.to_le_bytes());
    }
}

impl LiveVideoEncoder {
    /// Open an encoder honoring the exact requested codec (`h264`, `hevc`, or
    /// `av1`) with R20 hardware encoder probing first and deterministic
    /// multicore CPU CABAC fallback ONLY for H.264. When `hevc` or `av1` is
    /// requested and no compatible hardware encoder is available (or hardware
    /// acceleration is disabled), returns a truthful error instead of silently
    /// streaming H.264.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_strict_codec(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        gop: u32,
        preference: super::super::config::EncoderPreference,
        requested: disc_os_ffi::h264_annexb::LiveVideoCodec,
        cpu_mv_threads: usize,
    ) -> R<Self> {
        Self::open_strict_codec_with_rc(
            width,
            height,
            fps,
            bitrate_kbps,
            None,
            "vbr",
            gop,
            preference,
            requested,
            cpu_mv_threads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_strict_codec_with_rc(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        rate_control: &str,
        gop: u32,
        preference: super::super::config::EncoderPreference,
        requested: disc_os_ffi::h264_annexb::LiveVideoCodec,
        cpu_mv_threads: usize,
    ) -> R<Self> {
        use disc_os_ffi::h264_annexb::LiveVideoCodec;
        let safe_fps = fps.max(1);
        let safe_gop = gop.max(1);
        let safe_br = bitrate_kbps.max(1);
        let mut probe_errors: Vec<String> = Vec::new();

        let use_hardware_probe = preference != super::super::config::EncoderPreference::Software
            && !(preference == super::super::config::EncoderPreference::Auto
                && requested == LiveVideoCodec::H264
                && (width < 128 || height < 128));
        if use_hardware_probe {
            #[cfg(windows)]
            {
                use disc_os_ffi::media_mf::{MfLiveVideoEncoder, PixelFormat, VideoCodec};
                let candidates: &[(VideoCodec, PixelFormat)] = match requested {
                    LiveVideoCodec::Hevc => &[
                        (VideoCodec::Hevc, PixelFormat::Nv12),
                        (VideoCodec::Hevc, PixelFormat::P010),
                    ],
                    LiveVideoCodec::Av1 => &[
                        (VideoCodec::Av1, PixelFormat::Nv12),
                        (VideoCodec::Av1, PixelFormat::P010),
                    ],
                    LiveVideoCodec::H264 => &[(VideoCodec::H264, PixelFormat::Nv12)],
                };
                for &(vc, pf) in candidates {
                    match MfLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        safe_gop,
                        true,
                    ) {
                        Ok(hw) => return Ok(Self::HardwareMf(hw)),
                        Err(e) => probe_errors.push(format!("Media Foundation: {e}")),
                    }
                }
            }
            #[cfg(target_os = "linux")]
            {
                use disc_os_ffi::media_linux::{
                    NvencLiveVideoEncoder, PixelFormat, VaapiLiveVideoEncoder, VideoCodec,
                };
                let candidates: &[(VideoCodec, PixelFormat)] = match requested {
                    LiveVideoCodec::Hevc => &[
                        (VideoCodec::Hevc, PixelFormat::Nv12),
                        (VideoCodec::Hevc, PixelFormat::P010),
                    ],
                    LiveVideoCodec::Av1 => &[
                        (VideoCodec::Av1, PixelFormat::Nv12),
                        (VideoCodec::Av1, PixelFormat::P010),
                    ],
                    LiveVideoCodec::H264 => &[(VideoCodec::H264, PixelFormat::Nv12)],
                };
                for &(vc, pf) in candidates {
                    match NvencLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        safe_gop,
                    ) {
                        Ok(hw) => return Ok(Self::HardwareNvenc(hw)),
                        Err(e) => {
                            if !probe_errors.iter().any(|s| s.starts_with("NVENC:")) {
                                probe_errors.push(format!("NVENC: {e}"));
                            }
                        }
                    }
                }
                for &(vc, pf) in candidates {
                    match disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        safe_gop,
                    ) {
                        Ok(hw) => return Ok(Self::HardwareVulkan(hw)),
                        Err(e) => {
                            if !probe_errors.iter().any(|s| s.starts_with("Vulkan Video:")) {
                                probe_errors.push(format!("Vulkan Video: {e}"));
                            }
                        }
                    }
                }
                for &(vc, pf) in candidates {
                    match VaapiLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        safe_gop,
                    ) {
                        Ok(hw) => return Ok(Self::HardwareVaapi(hw)),
                        Err(e) => {
                            if !probe_errors.iter().any(|s| s.starts_with("VA-API:")) {
                                probe_errors.push(format!("VA-API: {e}"));
                            }
                        }
                    }
                }
            }
        }

        if requested == LiveVideoCodec::H264 {
            let mut h264_cfg = crate::media_pipeline::h264::H264EncoderConfig::new(
                width,
                height,
                safe_fps,
                safe_br,
            );
            h264_cfg.rate_control = StreamEncoderSettings::h264_rate_control_mode(rate_control);
            h264_cfg.max_bitrate_kbps = match h264_cfg.rate_control {
                crate::media_pipeline::h264::RateControlMode::Cbr => {
                    Some(max_bitrate_kbps.unwrap_or(safe_br).max(safe_br))
                }
                _ => max_bitrate_kbps.map(|m| m.max(safe_br)),
            };
            h264_cfg.keyframe_interval = safe_gop;
            h264_cfg.b_frames = 0;
            let mut sw = crate::media_pipeline::h264::RealH264Encoder::with_config(h264_cfg);
            sw.set_frame_rate(safe_fps, 1);
            sw.mv_track_threads = cpu_mv_threads.max(1);
            return Ok(Self::SoftwareCabac(sw));
        }

        let codec_id = match requested {
            LiveVideoCodec::Hevc => "hevc",
            LiveVideoCodec::Av1 => "av1",
            LiveVideoCodec::H264 => "h264",
        };
        if preference == super::super::config::EncoderPreference::Software {
            return Err(format!(
                "configured codec '{codec_id}' requires a hardware {} encoder, but hardware acceleration is disabled (enc.device=cpu); set codec to 'h264' for the pure-Rust multicore CPU baseline or set enc.device=auto",
                requested.label()
            ));
        }
        let detail = if probe_errors.is_empty() {
            "no hardware video encoder backend compiled for this platform".to_string()
        } else {
            probe_errors.join("; ")
        };
        Err(format!(
            "configured codec '{codec_id}' requires a supported hardware {} encoder, which is unavailable on this host ({detail}); set codec to 'h264' for the pure-Rust multicore CPU baseline",
            requested.label()
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_i420(
        &mut self,
        topo: &crate::media_pipeline::compute::ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pixel_buf: &mut Vec<u8>,
        fps: u32,
        pts_ms: u64,
        force_key: bool,
    ) -> R<Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame>> {
        if self.is_hardware() {
            #[cfg(any(windows, target_os = "linux"))]
            {
                if self.is_p010() {
                    i420_planes_to_p010(y, u, v, pixel_buf);
                } else {
                    i420_planes_to_nv12(y, u, v, pixel_buf);
                }
            }
            let _ = pixel_buf;
            match self {
                #[cfg(windows)]
                Self::HardwareMf(hw) => {
                    let dur_hns = 10_000_000i64 / i64::from(fps.max(1));
                    let pts_hns = (pts_ms as i64).saturating_mul(10_000);
                    hw.encode_frame(pixel_buf, pts_hns, dur_hns, force_key)
                }
                #[cfg(target_os = "linux")]
                Self::HardwareNvenc(hw) => {
                    let dur_us = 1_000_000u64 / u64::from(fps.max(1));
                    hw.encode_frame(pixel_buf, pts_ms.saturating_mul(1_000), dur_us, force_key)
                }
                #[cfg(target_os = "linux")]
                Self::HardwareVulkan(hw) => {
                    let dur_us = 1_000_000u64 / u64::from(fps.max(1));
                    hw.encode_frame(pixel_buf, pts_ms.saturating_mul(1_000), dur_us, force_key)
                }
                #[cfg(target_os = "linux")]
                Self::HardwareVaapi(hw) => {
                    let dur_us = 1_000_000u64 / u64::from(fps.max(1));
                    hw.encode_frame(pixel_buf, pts_ms.saturating_mul(1_000), dur_us, force_key)
                }
                Self::SoftwareCabac(_) => unreachable!(),
            }
        } else {
            let Self::SoftwareCabac(sw) = self else {
                unreachable!()
            };
            let pts_us = pts_ms.saturating_mul(1_000);
            let (compressed, _receipt) = sw.try_encode_yuv420p(topo, y, u, v, pts_us, force_key)?;
            let config_record = compressed.keyframe.then(|| sw.avcc_record());
            Ok(vec![disc_os_ffi::h264_annexb::EncodedVideoFrame {
                codec: disc_os_ffi::h264_annexb::LiveVideoCodec::H264,
                sample: compressed.avcc_sample,
                keyframe: compressed.keyframe,
                config_record,
            }])
        }
    }

    pub(crate) fn flush_frames(&mut self) -> Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame> {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(hw) => hw.flush_frames().unwrap_or_default(),
            Self::SoftwareCabac(_) => Vec::new(),
        }
    }
    fn open(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        preference: super::super::config::EncoderPreference,
    ) -> Self {
        Self::open_codec(
            width,
            height,
            fps,
            bitrate_kbps,
            preference,
            disc_os_ffi::h264_annexb::LiveVideoCodec::H264,
        )
    }

    fn open_codec(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        preference: super::super::config::EncoderPreference,
        requested: disc_os_ffi::h264_annexb::LiveVideoCodec,
    ) -> Self {
        Self::open_codec_configured(
            width,
            height,
            fps,
            bitrate_kbps,
            None,
            "vbr",
            fps.max(1).saturating_mul(2),
            preference,
            requested,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_codec_configured(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        rate_control: &str,
        gop: u32,
        preference: super::super::config::EncoderPreference,
        requested: disc_os_ffi::h264_annexb::LiveVideoCodec,
    ) -> Self {
        use disc_os_ffi::h264_annexb::LiveVideoCodec;
        let safe_fps = fps.max(1);
        let safe_br = bitrate_kbps.max(1);
        let gop = gop.max(1);
        let use_hardware_probe = preference != super::super::config::EncoderPreference::Software
            && !(preference == super::super::config::EncoderPreference::Auto
                && requested == LiveVideoCodec::H264
                && (width < 128 || height < 128));
        if use_hardware_probe {
            #[cfg(windows)]
            {
                use disc_os_ffi::media_mf::{MfLiveVideoEncoder, PixelFormat, VideoCodec};
                let candidates: &[(VideoCodec, PixelFormat)] = match requested {
                    LiveVideoCodec::Hevc => &[
                        (VideoCodec::Hevc, PixelFormat::P010),
                        (VideoCodec::Hevc, PixelFormat::Nv12),
                        (VideoCodec::H264, PixelFormat::Nv12),
                    ],
                    LiveVideoCodec::Av1 => &[
                        (VideoCodec::Av1, PixelFormat::Nv12),
                        (VideoCodec::Av1, PixelFormat::P010),
                        (VideoCodec::H264, PixelFormat::Nv12),
                    ],
                    LiveVideoCodec::H264 => &[(VideoCodec::H264, PixelFormat::Nv12)],
                };
                for &(vc, pf) in candidates {
                    if let Ok(hw) = MfLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        gop,
                        true,
                    ) {
                        return Self::HardwareMf(hw);
                    }
                }
            }
            #[cfg(target_os = "linux")]
            {
                use disc_os_ffi::media_linux::{
                    NvencLiveVideoEncoder, PixelFormat, VaapiLiveVideoEncoder, VideoCodec,
                };
                let candidates: &[(VideoCodec, PixelFormat)] = match requested {
                    LiveVideoCodec::Hevc => &[
                        (VideoCodec::Hevc, PixelFormat::P010),
                        (VideoCodec::Hevc, PixelFormat::Nv12),
                        (VideoCodec::H264, PixelFormat::Nv12),
                    ],
                    LiveVideoCodec::Av1 => &[
                        (VideoCodec::Av1, PixelFormat::Nv12),
                        (VideoCodec::Av1, PixelFormat::P010),
                        (VideoCodec::H264, PixelFormat::Nv12),
                    ],
                    LiveVideoCodec::H264 => &[(VideoCodec::H264, PixelFormat::Nv12)],
                };
                for &(vc, pf) in candidates {
                    if let Ok(hw) = NvencLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        gop,
                    ) {
                        return Self::HardwareNvenc(hw);
                    }
                }
                for &(vc, pf) in candidates {
                    if let Ok(hw) = disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        gop,
                    ) {
                        return Self::HardwareVulkan(hw);
                    }
                }
                for &(vc, pf) in candidates {
                    if let Ok(hw) = VaapiLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        gop,
                    ) {
                        return Self::HardwareVaapi(hw);
                    }
                }
            }
        }
        let mut h264_cfg =
            crate::media_pipeline::h264::H264EncoderConfig::new(width, height, safe_fps, safe_br);
        h264_cfg.rate_control = StreamEncoderSettings::h264_rate_control_mode(rate_control);
        h264_cfg.max_bitrate_kbps = match h264_cfg.rate_control {
            crate::media_pipeline::h264::RateControlMode::Cbr => {
                Some(max_bitrate_kbps.unwrap_or(safe_br).max(safe_br))
            }
            _ => max_bitrate_kbps.map(|m| m.max(safe_br)),
        };
        h264_cfg.keyframe_interval = gop;
        h264_cfg.b_frames = 0;
        let mut sw = crate::media_pipeline::h264::RealH264Encoder::with_config(h264_cfg);
        sw.set_frame_rate(safe_fps, 1);
        Self::SoftwareCabac(sw)
    }

    pub(crate) fn codec(&self) -> disc_os_ffi::h264_annexb::LiveVideoCodec {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(hw) => match hw.codec() {
                disc_os_ffi::media_mf::VideoCodec::H264 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::H264
                }
                disc_os_ffi::media_mf::VideoCodec::Hevc => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc
                }
                disc_os_ffi::media_mf::VideoCodec::Av1 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Av1
                }
            },
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(hw) => match hw.codec() {
                disc_os_ffi::media_linux::VideoCodec::H264 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::H264
                }
                disc_os_ffi::media_linux::VideoCodec::Hevc => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc
                }
                disc_os_ffi::media_linux::VideoCodec::Av1 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Av1
                }
            },
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(hw) => match hw.codec() {
                disc_os_ffi::media_linux::VideoCodec::H264 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::H264
                }
                disc_os_ffi::media_linux::VideoCodec::Hevc => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc
                }
                disc_os_ffi::media_linux::VideoCodec::Av1 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Av1
                }
            },
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(hw) => match hw.codec() {
                disc_os_ffi::media_linux::VideoCodec::H264 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::H264
                }
                disc_os_ffi::media_linux::VideoCodec::Hevc => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc
                }
                disc_os_ffi::media_linux::VideoCodec::Av1 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Av1
                }
            },
            Self::SoftwareCabac(_) => disc_os_ffi::h264_annexb::LiveVideoCodec::H264,
        }
    }

    pub(crate) fn is_p010(&self) -> bool {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(hw) => {
                hw.pixel_format() == disc_os_ffi::media_mf::PixelFormat::P010
            }
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(hw) => {
                hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010
            }
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(hw) => {
                hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010
            }
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(hw) => {
                hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010
            }
            Self::SoftwareCabac(_) => false,
        }
    }

    pub(crate) fn label(&self) -> String {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(hw) => {
                let depth = if hw.pixel_format() == disc_os_ffi::media_mf::PixelFormat::P010 {
                    " 10-bit"
                } else {
                    ""
                };
                format!("HW {} ({}{depth})", hw.friendly_name(), hw.codec().label())
            }
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(hw) => {
                let depth = if hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010 {
                    " 10-bit"
                } else {
                    ""
                };
                let codec_name = match hw.codec() {
                    disc_os_ffi::media_linux::VideoCodec::H264 => "H.264",
                    disc_os_ffi::media_linux::VideoCodec::Hevc => "HEVC",
                    disc_os_ffi::media_linux::VideoCodec::Av1 => "AV1",
                };
                format!("HW {} ({codec_name}{depth})", hw.friendly_name())
            }
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(hw) => {
                let depth = if hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010 {
                    " 10-bit"
                } else {
                    ""
                };
                let codec_name = match hw.codec() {
                    disc_os_ffi::media_linux::VideoCodec::H264 => "H.264",
                    disc_os_ffi::media_linux::VideoCodec::Hevc => "HEVC",
                    disc_os_ffi::media_linux::VideoCodec::Av1 => "AV1",
                };
                format!("HW {} ({codec_name}{depth})", hw.friendly_name())
            }
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(hw) => {
                let depth = if hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010 {
                    " 10-bit"
                } else {
                    ""
                };
                let codec_name = match hw.codec() {
                    disc_os_ffi::media_linux::VideoCodec::H264 => "H.264",
                    disc_os_ffi::media_linux::VideoCodec::Hevc => "HEVC",
                    disc_os_ffi::media_linux::VideoCodec::Av1 => "AV1",
                };
                format!("HW {} ({codec_name}{depth})", hw.friendly_name())
            }
            Self::SoftwareCabac(_) => "Pure-Rust CABAC H.264".into(),
        }
    }

    /// Attempt to open a compatible hardware H.264 NV12 encoder (Media
    /// Foundation on Windows; NVENC, Vulkan Video, or VA-API on Linux).
    /// Returns `Err(reason)` when no compatible hardware encoder is available,
    /// without silently substituting a software encoder so callers can execute
    /// their own configured CPU fallback and record the truthful fallback reason.
    pub(crate) fn open_hardware_h264(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        gop: u32,
    ) -> R<Self> {
        let safe_fps = fps.max(1);
        let safe_gop = gop.max(1);
        let safe_br = bitrate_kbps.max(1);
        let mut probe_errors: Vec<String> = Vec::new();

        #[cfg(windows)]
        {
            use disc_os_ffi::media_mf::{MfLiveVideoEncoder, PixelFormat, VideoCodec};
            match MfLiveVideoEncoder::open_codec(
                VideoCodec::H264,
                PixelFormat::Nv12,
                width as u32,
                height as u32,
                safe_fps,
                safe_br,
                safe_gop,
                true,
            ) {
                Ok(hw) => return Ok(Self::HardwareMf(hw)),
                Err(e) => probe_errors.push(format!("Media Foundation: {e}")),
            }
        }
        #[cfg(target_os = "linux")]
        {
            use disc_os_ffi::media_linux::{
                NvencLiveVideoEncoder, PixelFormat, VaapiLiveVideoEncoder, VideoCodec,
            };
            match NvencLiveVideoEncoder::open_codec(
                VideoCodec::H264,
                PixelFormat::Nv12,
                width as u32,
                height as u32,
                safe_fps,
                safe_br,
                safe_gop,
            ) {
                Ok(hw) => return Ok(Self::HardwareNvenc(hw)),
                Err(e) => probe_errors.push(format!("NVENC: {e}")),
            }
            match disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
                VideoCodec::H264,
                PixelFormat::Nv12,
                width as u32,
                height as u32,
                safe_fps,
                safe_br,
                safe_gop,
            ) {
                Ok(hw) => return Ok(Self::HardwareVulkan(hw)),
                Err(e) => probe_errors.push(format!("Vulkan Video: {e}")),
            }
            match VaapiLiveVideoEncoder::open_codec(
                VideoCodec::H264,
                PixelFormat::Nv12,
                width as u32,
                height as u32,
                safe_fps,
                safe_br,
                safe_gop,
            ) {
                Ok(hw) => return Ok(Self::HardwareVaapi(hw)),
                Err(e) => probe_errors.push(format!("VA-API: {e}")),
            }
        }

        if probe_errors.is_empty() {
            Err("no hardware H.264 encoder backend compiled for this platform".to_string())
        } else {
            Err(probe_errors.join("; "))
        }
    }

    pub(crate) fn execution_device_id(&self) -> &'static str {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(_) => "gpu:media_foundation",
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(_) => "gpu:nvenc",
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(_) => "gpu:vulkan_video",
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(_) => "gpu:vaapi",
            Self::SoftwareCabac(_) => "cpu:0",
        }
    }

    pub(crate) fn is_hardware(&self) -> bool {
        !matches!(self, Self::SoftwareCabac(_))
    }

    /// Return the target CBR bitrate (kbps) actually applied by the encoder.
    pub(crate) fn applied_bitrate_kbps(&self) -> u32 {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(hw) => hw.applied_bitrate_kbps(),
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(hw) => hw.applied_bitrate_kbps(),
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(hw) => hw.applied_bitrate_kbps(),
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(hw) => hw.applied_bitrate_kbps(),
            Self::SoftwareCabac(sw) => sw.config.bitrate_kbps.max(1),
        }
    }

    /// Update the live target bitrate on a hardware encoder in place.
    pub(crate) fn set_hardware_bitrate_kbps(&mut self, bitrate_kbps: u32) -> bool {
        let kbps = bitrate_kbps.max(1);
        match self {
            #[cfg(windows)]
            Self::HardwareMf(hw) => hw.set_bitrate_kbps(kbps),
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(hw) => hw.set_bitrate_kbps(kbps),
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(hw) => hw.set_bitrate_kbps(kbps),
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(hw) => hw.set_bitrate_kbps(kbps),
            Self::SoftwareCabac(_) => false,
        }
    }
}

struct EncodedStreamSink {
    inner: Box<dyn PacketSink>,
    encoder: LiveVideoEncoder,
    encoder_label: String,
    topology: crate::media_pipeline::compute::ComputeTopology,
    pixel_buf: Vec<u8>,
    width: usize,
    height: usize,
    fps: u32,
    base_bitrate_kbps: u32,
    active_bitrate_kbps: u32,
    max_bitrate_kbps: Option<u32>,
    rate_control: String,
    gop: u32,
    dynamic_bitrate: bool,
    pending_bitrate_kbps: Option<u32>,
    sent_config: bool,
    audio_override: Arc<Mutex<Option<Vec<u8>>>>,
    whip_feedback: Option<Arc<Mutex<super::whip::WhipEncoderFeedback>>>,
    abr_monitor: disc_library::stream_health::AbrLadderMonitor,
    abr_sequence: u64,
}

impl EncodedStreamSink {
    fn new(
        inner: Box<dyn PacketSink>,
        width: usize,
        height: usize,
        fps: u32,
        bitrate: u32,
        preference: super::super::config::EncoderPreference,
        dynamic_bitrate: bool,
        audio_override: Arc<Mutex<Option<Vec<u8>>>>,
    ) -> Self {
        let safe_br = bitrate.max(1);
        let encoder = LiveVideoEncoder::open(width, height, fps, safe_br, preference);
        Self::with_encoder(
            inner,
            encoder,
            width,
            height,
            fps,
            safe_br,
            dynamic_bitrate,
            audio_override,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_encoder(
        inner: Box<dyn PacketSink>,
        encoder: LiveVideoEncoder,
        width: usize,
        height: usize,
        fps: u32,
        bitrate: u32,
        dynamic_bitrate: bool,
        audio_override: Arc<Mutex<Option<Vec<u8>>>>,
    ) -> Self {
        Self::with_encoder_and_feedback(
            inner,
            encoder,
            width,
            height,
            fps,
            bitrate,
            dynamic_bitrate,
            audio_override,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_encoder_and_feedback(
        inner: Box<dyn PacketSink>,
        encoder: LiveVideoEncoder,
        width: usize,
        height: usize,
        fps: u32,
        bitrate: u32,
        dynamic_bitrate: bool,
        audio_override: Arc<Mutex<Option<Vec<u8>>>>,
        whip_feedback: Option<Arc<Mutex<super::whip::WhipEncoderFeedback>>>,
    ) -> Self {
        Self::with_encoder_configured(
            inner,
            encoder,
            width,
            height,
            fps,
            bitrate,
            None,
            "vbr",
            fps.max(1).saturating_mul(2),
            dynamic_bitrate,
            audio_override,
            whip_feedback,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_encoder_configured(
        inner: Box<dyn PacketSink>,
        encoder: LiveVideoEncoder,
        width: usize,
        height: usize,
        fps: u32,
        bitrate: u32,
        max_bitrate_kbps: Option<u32>,
        rate_control: &str,
        gop: u32,
        dynamic_bitrate: bool,
        audio_override: Arc<Mutex<Option<Vec<u8>>>>,
        whip_feedback: Option<Arc<Mutex<super::whip::WhipEncoderFeedback>>>,
    ) -> Self {
        let safe_br = bitrate.max(1);
        let encoder_label = encoder.label();
        let buf_len = if encoder.is_p010() {
            width * height * 3
        } else {
            width * height * 3 / 2
        };
        let safe_fps = fps.max(1);
        let budget_ms = (1_000.0 / f64::from(safe_fps)).max(4.0);
        let floor = (safe_br / 3).max(1);
        let mut rungs = vec![
            floor,
            ((u64::from(safe_br) * 55) / 100).max(u64::from(floor)) as u32,
            ((u64::from(safe_br) * 80) / 100).max(u64::from(floor)) as u32,
            safe_br,
        ];
        rungs.sort_unstable();
        rungs.dedup();
        let abr_thresholds = disc_library::stream_health::AbrThresholds::new(
            budget_ms * 2.0,
            budget_ms * 0.5,
            0.0,
            0.0,
            disc_library::stream_health::DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT,
            disc_library::stream_health::DEFAULT_PACKET_LOSS_STEP_UP_PERCENT,
            0,
            0,
            0.0,
            0.0,
            1,
        )
        .unwrap_or_default();
        let abr_monitor = disc_library::stream_health::AbrLadderMonitor::new(rungs, abr_thresholds)
            .expect("valid studio ABR ladder");
        Self {
            inner,
            encoder,
            encoder_label,
            topology: crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled()),
            pixel_buf: vec![0u8; buf_len],
            width,
            height,
            fps: safe_fps,
            base_bitrate_kbps: safe_br,
            active_bitrate_kbps: safe_br,
            max_bitrate_kbps,
            rate_control: rate_control.to_owned(),
            gop: gop.max(1),
            dynamic_bitrate,
            pending_bitrate_kbps: None,
            sent_config: false,
            audio_override,
            whip_feedback,
            abr_monitor,
            abr_sequence: 0,
        }
    }

    fn encoder_label(&self) -> &str {
        &self.encoder_label
    }

    fn active_codec(&self) -> disc_os_ffi::h264_annexb::LiveVideoCodec {
        self.encoder.codec()
    }

    fn emit_hw_frames(
        &mut self,
        frames: Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame>,
        pts_ms: u64,
    ) -> R<()> {
        for frame in frames {
            if frame.keyframe || !self.sent_config {
                if let Some(cfg) = frame.config_record {
                    self.inner.write_packet(&Packet {
                        kind: super::encoder::PacketKind::Config,
                        pts_ms,
                        bytes: cfg,
                    })?;
                    self.sent_config = true;
                }
            }
            self.inner.write_packet(&Packet {
                kind: if frame.keyframe {
                    super::encoder::PacketKind::KeyFrame
                } else {
                    super::encoder::PacketKind::DeltaFrame
                },
                pts_ms,
                bytes: frame.sample,
            })?;
        }
        Ok(())
    }

    fn build_software_h264(&self) -> crate::media_pipeline::h264::RealH264Encoder {
        let mut h264_cfg = crate::media_pipeline::h264::H264EncoderConfig::new(
            self.width,
            self.height,
            self.fps,
            self.active_bitrate_kbps,
        );
        h264_cfg.rate_control = StreamEncoderSettings::h264_rate_control_mode(&self.rate_control);
        h264_cfg.max_bitrate_kbps = match h264_cfg.rate_control {
            crate::media_pipeline::h264::RateControlMode::Cbr => Some(
                self.max_bitrate_kbps
                    .unwrap_or(self.active_bitrate_kbps)
                    .max(self.active_bitrate_kbps),
            ),
            _ => self
                .max_bitrate_kbps
                .map(|m| m.max(self.active_bitrate_kbps)),
        };
        h264_cfg.keyframe_interval = self.gop.max(1);
        h264_cfg.b_frames = 0;
        let mut sw = crate::media_pipeline::h264::RealH264Encoder::with_config(h264_cfg);
        sw.set_frame_rate(self.fps.max(1), 1);
        sw
    }

    fn fallback_to_software(&mut self) {
        self.encoder = LiveVideoEncoder::SoftwareCabac(self.build_software_h264());
        self.encoder_label = self.encoder.label();
        self.sent_config = false;
    }
}

impl PacketSink for EncodedStreamSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        match packet.kind {
            super::encoder::PacketKind::Config => Ok(()),
            super::encoder::PacketKind::KeyFrame | super::encoder::PacketKind::DeltaFrame => {
                if packet.bytes.len() != self.width * self.height * 4 {
                    return Err("Stream picture size differs from canvas".into());
                }
                let mut force_key = matches!(packet.kind, super::encoder::PacketKind::KeyFrame)
                    || self.inner.wants_keyframe();
                if let Some(ref fb_arc) = self.whip_feedback {
                    if let Ok(mut fb) = fb_arc.lock() {
                        if fb.take_keyframe_request() {
                            force_key = true;
                        }
                        if let Some(rtcp_br) = fb.take_target_bitrate_kbps() {
                            self.pending_bitrate_kbps = Some(rtcp_br);
                        }
                    }
                }
                if let Some(next_br) = self.pending_bitrate_kbps.take() {
                    if next_br != self.active_bitrate_kbps {
                        self.active_bitrate_kbps = next_br;
                        match &mut self.encoder {
                            #[cfg(windows)]
                            LiveVideoEncoder::HardwareMf(hw) => {
                                let _ = hw.set_bitrate_kbps(next_br);
                            }
                            #[cfg(target_os = "linux")]
                            LiveVideoEncoder::HardwareNvenc(hw) => {
                                let _ = hw.set_bitrate_kbps(next_br);
                            }
                            #[cfg(target_os = "linux")]
                            LiveVideoEncoder::HardwareVulkan(hw) => {
                                let _ = hw.set_bitrate_kbps(next_br);
                            }
                            #[cfg(target_os = "linux")]
                            LiveVideoEncoder::HardwareVaapi(hw) => {
                                let _ = hw.set_bitrate_kbps(next_br);
                            }
                            LiveVideoEncoder::SoftwareCabac(sw) => {
                                let mut h264_cfg =
                                    crate::media_pipeline::h264::H264EncoderConfig::new(
                                        self.width,
                                        self.height,
                                        self.fps,
                                        self.active_bitrate_kbps,
                                    );
                                h264_cfg.rate_control =
                                    StreamEncoderSettings::h264_rate_control_mode(&self.rate_control);
                                h264_cfg.max_bitrate_kbps = match h264_cfg.rate_control {
                                    crate::media_pipeline::h264::RateControlMode::Cbr => Some(
                                        self.max_bitrate_kbps
                                            .unwrap_or(self.active_bitrate_kbps)
                                            .max(self.active_bitrate_kbps),
                                    ),
                                    _ => self
                                        .max_bitrate_kbps
                                        .map(|m| m.max(self.active_bitrate_kbps)),
                                };
                                h264_cfg.keyframe_interval = self.gop.max(1);
                                h264_cfg.b_frames = 0;
                                let mut next_sw =
                                    crate::media_pipeline::h264::RealH264Encoder::with_config(
                                        h264_cfg,
                                    );
                                next_sw.set_frame_rate(self.fps.max(1), 1);
                                *sw = next_sw;
                            }
                        }
                        force_key = true;
                    }
                }
                let encode_start = Instant::now();
                let res = if self.encoder.is_hardware() {
                    if self.encoder.is_p010() {
                        if self.pixel_buf.len() != self.width * self.height * 3 {
                            self.pixel_buf.resize(self.width * self.height * 3, 0);
                        }
                        crate::capture::bgra_to_p010(
                            &packet.bytes,
                            self.width,
                            self.height,
                            &mut self.pixel_buf,
                        );
                    } else {
                        if self.pixel_buf.len() != self.width * self.height * 3 / 2 {
                            self.pixel_buf.resize(self.width * self.height * 3 / 2, 0);
                        }
                        crate::capture::bgra_to_nv12(
                            &packet.bytes,
                            self.width,
                            self.height,
                            &mut self.pixel_buf,
                        );
                    }
                    let active_codec = self.encoder.codec();
                    let hw_out = match &mut self.encoder {
                        #[cfg(windows)]
                        LiveVideoEncoder::HardwareMf(hw) => {
                            let dur_hns = 10_000_000i64 / i64::from(self.fps.max(1));
                            let pts_hns = (packet.pts_ms as i64).saturating_mul(10_000);
                            hw.encode_frame(&self.pixel_buf, pts_hns, dur_hns, force_key)
                        }
                        #[cfg(target_os = "linux")]
                        LiveVideoEncoder::HardwareNvenc(hw) => {
                            let dur_us = 1_000_000u64 / u64::from(self.fps.max(1));
                            hw.encode_frame(
                                &self.pixel_buf,
                                packet.pts_ms.saturating_mul(1_000),
                                dur_us,
                                force_key,
                            )
                        }
                        #[cfg(target_os = "linux")]
                        LiveVideoEncoder::HardwareVulkan(hw) => {
                            let dur_us = 1_000_000u64 / u64::from(self.fps.max(1));
                            hw.encode_frame(
                                &self.pixel_buf,
                                packet.pts_ms.saturating_mul(1_000),
                                dur_us,
                                force_key,
                            )
                        }
                        #[cfg(target_os = "linux")]
                        LiveVideoEncoder::HardwareVaapi(hw) => {
                            let dur_us = 1_000_000u64 / u64::from(self.fps.max(1));
                            hw.encode_frame(
                                &self.pixel_buf,
                                packet.pts_ms.saturating_mul(1_000),
                                dur_us,
                                force_key,
                            )
                        }
                        LiveVideoEncoder::SoftwareCabac(_) => unreachable!(),
                    };
                    match hw_out {
                        Ok(frames) => {
                            super::add_video_encode_time(encode_start.elapsed());
                            self.emit_hw_frames(frames, packet.pts_ms)
                        }
                        Err(hw_err) => {
                            if active_codec != disc_os_ffi::h264_annexb::LiveVideoCodec::H264 {
                                // Never silently stuff H.264 AVCC bytes into an Enhanced RTMP HEVC/AV1 stream.
                                return Err(format!(
                                    "Hardware {} live encoder failed: {hw_err}",
                                    active_codec.label()
                                ));
                            }
                            // Seamless fallback to pure-Rust CABAC so an H.264 live stream never drops.
                            self.fallback_to_software();
                            force_key = true;
                            let mut rgb = Vec::with_capacity(self.width * self.height * 3);
                            for pixel in packet.bytes.chunks_exact(4) {
                                rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
                            }
                            let (y, u, v) = crate::media_pipeline::color::rgb24_to_yuv420p(
                                &rgb,
                                self.width,
                                self.height,
                            )?;
                            let LiveVideoEncoder::SoftwareCabac(ref mut sw) = self.encoder else {
                                unreachable!()
                            };
                            let (compressed, _) = sw.try_encode_yuv420p(
                                &self.topology,
                                &y,
                                &u,
                                &v,
                                packet.pts_ms.saturating_mul(1000),
                                force_key,
                            )?;
                            super::add_video_encode_time(encode_start.elapsed());
                            if compressed.keyframe {
                                self.inner.write_packet(&Packet {
                                    kind: super::encoder::PacketKind::Config,
                                    pts_ms: packet.pts_ms,
                                    bytes: sw.avcc_record(),
                                })?;
                                self.sent_config = true;
                            }
                            self.inner.write_packet(&Packet {
                                kind: if compressed.keyframe {
                                    super::encoder::PacketKind::KeyFrame
                                } else {
                                    super::encoder::PacketKind::DeltaFrame
                                },
                                pts_ms: packet.pts_ms,
                                bytes: compressed.avcc_sample,
                            })
                        }
                    }
                } else {
                    let mut rgb = Vec::with_capacity(self.width * self.height * 3);
                    for pixel in packet.bytes.chunks_exact(4) {
                        rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
                    }
                    let (y, u, v) = crate::media_pipeline::color::rgb24_to_yuv420p(
                        &rgb,
                        self.width,
                        self.height,
                    )?;
                    let LiveVideoEncoder::SoftwareCabac(ref mut sw) = self.encoder else {
                        unreachable!()
                    };
                    let (compressed, _) = sw.try_encode_yuv420p(
                        &self.topology,
                        &y,
                        &u,
                        &v,
                        packet.pts_ms.saturating_mul(1000),
                        force_key,
                    )?;
                    super::add_video_encode_time(encode_start.elapsed());
                    if compressed.keyframe {
                        self.inner.write_packet(&Packet {
                            kind: super::encoder::PacketKind::Config,
                            pts_ms: packet.pts_ms,
                            bytes: sw.avcc_record(),
                        })?;
                        self.sent_config = true;
                    }
                    self.inner.write_packet(&Packet {
                        kind: if compressed.keyframe {
                            super::encoder::PacketKind::KeyFrame
                        } else {
                            super::encoder::PacketKind::DeltaFrame
                        },
                        pts_ms: packet.pts_ms,
                        bytes: compressed.avcc_sample,
                    })
                };
                if self.dynamic_bitrate {
                    let protocol = if self.whip_feedback.is_some() {
                        disc_library::streaming_outputs::StreamProtocol::Whip
                    } else {
                        disc_library::streaming_outputs::StreamProtocol::Rtmp
                    };
                    // Use truthful transport wire counters from the inner sink
                    // (preserving unavailable metrics as `None` and keeping
                    // local estimates distinct from receiver measurements).
                    let counters = self.inner.telemetry_counters().or_else(|| {
                        let measured_loss = self.whip_feedback.as_ref().and_then(|fb| {
                            fb.lock().ok().and_then(|g| {
                                g.loss_measured
                                    .then(|| f64::from(g.last_loss_percent).clamp(0.0, 100.0))
                            })
                        });
                        measured_loss.map(|loss_pct| {
                            disc_library::stream_health::ProtocolCounters {
                                rtt_ms: None,
                                jitter_ms: None,
                                packet_loss_percent: Some(loss_pct),
                                bitrate_kbps: None,
                                dropped_frames: None,
                                send_buffer_percent: None,
                                measurement_sources: disc_library::stream_health::MetricSources {
                                    packet_loss_percent: Some(
                                        disc_library::stream_health::MetricOrigin::ReceiverMeasured,
                                    ),
                                    ..Default::default()
                                },
                            }
                        })
                    });
                    if let Some(counters) = counters {
                        self.abr_sequence = self.abr_sequence.saturating_add(1);
                        if let Ok(sample) =
                            counters.to_sample(self.abr_sequence, protocol, packet.pts_ms)
                        {
                            let decision = self.abr_monitor.on_sample(&sample);
                            if decision.kbps_after != self.active_bitrate_kbps
                                && self.pending_bitrate_kbps.is_none()
                            {
                                self.pending_bitrate_kbps = Some(decision.kbps_after);
                            }
                        }
                    }
                }
                res
            }
            super::encoder::PacketKind::Audio => {
                if let Ok(mut guard) = self.audio_override.lock() {
                    if let Some(override_bytes) = guard.take() {
                        return self.inner.write_packet(&Packet {
                            kind: super::encoder::PacketKind::Audio,
                            pts_ms: packet.pts_ms,
                            bytes: override_bytes,
                        });
                    }
                }
                self.inner.write_packet(packet)
            }
        }
    }
    fn finish(&mut self) -> R<()> {
        let trailing = match &mut self.encoder {
            #[cfg(windows)]
            LiveVideoEncoder::HardwareMf(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            LiveVideoEncoder::HardwareNvenc(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            LiveVideoEncoder::HardwareVulkan(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            LiveVideoEncoder::HardwareVaapi(hw) => hw.flush_frames().unwrap_or_default(),
            LiveVideoEncoder::SoftwareCabac(_) => Vec::new(),
        };
        if !trailing.is_empty() {
            let _ = self.emit_hw_frames(trailing, 0);
        }
        self.inner.finish()
    }
}

#[derive(Clone, Debug, Default)]
struct ReplayErrorState {
    first_error: Option<String>,
    last_error: Option<String>,
    dropped_packets: u64,
}

impl ReplayErrorState {
    fn record(&mut self, message: String) {
        if self.first_error.is_none() {
            self.first_error = Some(message.clone());
        }
        self.last_error = Some(message);
        self.dropped_packets = self.dropped_packets.saturating_add(1);
    }

    fn summary(&self) -> Option<String> {
        let reason = self.last_error.as_deref().or(self.first_error.as_deref())?;
        let count = self.dropped_packets.max(1);
        Some(format!("replay buffer dropped {count} packet(s): {reason}"))
    }
}

fn record_replay_error(
    errors: &Arc<Mutex<ReplayErrorState>>,
    control: Option<&Arc<Mutex<LiveCaptureControl>>>,
    message: String,
) {
    let mut dropped = 1u64;
    if let Ok(mut state) = errors.lock() {
        state.record(message.clone());
        dropped = state.dropped_packets;
    }
    if let Some(ctrl) = control {
        if let Ok(mut guard) = ctrl.lock() {
            guard.replay_error = Some(message);
            guard.replay_dropped_packets = dropped;
        }
    }
}

/// A sink that feeds encoded program packets into the rolling replay ring
/// while isolating replay-only errors so recording and sibling stream outputs
/// continue uninterrupted.
struct ReplaySink {
    ring: Arc<Mutex<ReplayBuffer>>,
    first: bool,
    recording_labels: Vec<String>,
    errors: Arc<Mutex<ReplayErrorState>>,
    control: Option<Arc<Mutex<LiveCaptureControl>>>,
}

impl PacketSink for ReplaySink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let kind = match packet.kind {
            super::encoder::PacketKind::Config => ReplayKind::Config,
            super::encoder::PacketKind::KeyFrame => ReplayKind::KeyFrame,
            super::encoder::PacketKind::DeltaFrame => ReplayKind::DeltaFrame,
            super::encoder::PacketKind::Audio => ReplayKind::Audio,
        };
        let mut ring = match self.ring.lock() {
            Ok(guard) => guard,
            Err(_) => {
                record_replay_error(
                    &self.errors,
                    self.control.as_ref(),
                    "Replay ring lock failed".to_string(),
                );
                return Ok(());
            }
        };
        if self.first {
            *ring = ReplayBuffer::new(*ring.config());
            ring.recording_labels = self.recording_labels.clone();
            self.first = false;
        }
        if kind == ReplayKind::Audio && !self.recording_labels.is_empty() {
            // This feed carries the network mix. The recorder inserts local
            // audio and all isolated stems together on the capture clock.
            return Ok(());
        }
        let replay_packet = ReplayPacket {
            kind,
            pts_ms: packet.pts_ms,
            bytes: packet.bytes.clone(),
        };
        forward_replay_packet(self.control.as_ref(), &replay_packet);
        if let Err(error) = ring.push(replay_packet) {
            record_replay_error(&self.errors, self.control.as_ref(), error.to_string());
        }
        Ok(())
    }
    fn finish(&mut self) -> R<()> { Ok(()) }
}

/// A sink that keeps the recording alive when the stream breaks: the first
/// error is kept, the packets stop reaching the socket and the studio keeps
/// recording.
struct ResilientSink {
    inner: Box<dyn PacketSink>,
    failure: Arc<Mutex<Option<String>>>,
    first_picture: Option<Arc<AtomicBool>>,
}

fn is_retryable_stream_error(error: &str) -> bool {
    error.starts_with("SRT_RETRYABLE:")
        || error.starts_with("RIST_RETRYABLE:")
        || error.starts_with("RTMP_RETRYABLE:")
}

impl PacketSink for ResilientSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let broken = self
            .failure
            .lock()
            .map(|f| f.as_deref().is_some_and(|error| !is_retryable_stream_error(error)))
            .unwrap_or(true);
        if broken {
            return Ok(());
        }
        if let Err(e) = self.inner.write_packet(packet) {
            if is_retryable_stream_error(&e) {
                if let Ok(mut failure) = self.failure.lock() {
                    // Preserve the actual link failure while reconnection is pending.
                    failure.get_or_insert(e);
                }
            } else {
                self.keep(&e);
            }
        } else if let Ok(mut failure) = self.failure.lock() {
            if matches!(packet.kind, super::encoder::PacketKind::KeyFrame | super::encoder::PacketKind::DeltaFrame) {
                if let Some(first) = self.first_picture.take() {
                    first.store(true, Ordering::Release);
                }
            }
            if failure.as_deref().is_some_and(is_retryable_stream_error) {
                *failure = None;
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> R<()> {
        if let Err(e) = self.inner.finish() {
            self.keep(&e);
        }
        Ok(())
    }

    fn telemetry_counters(&self) -> Option<disc_library::stream_health::ProtocolCounters> {
        self.inner.telemetry_counters()
    }

    fn wants_keyframe(&self) -> bool {
        self.inner.wants_keyframe()
    }
}

impl ResilientSink {
    fn keep(&self, error: &str) {
        if let Ok(mut f) = self.failure.lock() {
            if f.is_none() {
                *f = Some(error.to_string());
            }
        }
    }
}

/// Recording sink wrapper implementing commercial ad auto-skip:
/// drops video/audio recording packets while `paused` is true while always letting
/// Config and `finish()` pass cleanly so the output container stays 100% valid.
struct AdGateSink {
    inner: Box<dyn PacketSink>,
    paused: Arc<AtomicBool>,
}

impl PacketSink for AdGateSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        self.write_bundle(packet, &[])
    }
    fn write_bundle(&mut self, packet: &Packet, stems: &[&[f32]]) -> R<()> {
        if self.paused.load(Ordering::Acquire)
            && !matches!(packet.kind, super::encoder::PacketKind::Config)
        {
            self.inner.discard_dropped_packet(packet.kind);
            return Ok(());
        }
        self.inner.write_bundle(packet, stems)
    }

    fn finish(&mut self) -> R<()> {
        if self.paused.load(Ordering::Acquire) {
            self.inner
                .discard_dropped_packet(super::encoder::PacketKind::Audio);
        }
        self.inner.finish()
    }

    fn request_keyframe(&mut self) {
        self.inner.request_keyframe();
    }

    fn set_paused_offset_ms(&mut self, offset_ms: u64) {
        self.inner.set_paused_offset_ms(offset_ms);
    }

    fn discard_dropped_packet(&mut self, kind: super::encoder::PacketKind) {
        self.inner.discard_dropped_packet(kind);
    }
}

/// Live desktop/application audio loopback adapter that implements `FrameSource`
/// so any OS monitor device, per-application audio stream, or deterministic
/// `CaptureSource` fixture can feed directly into the live Studio mixer,
/// multi-track isolator, meters, and recorder.
pub struct DesktopAudioFrameSource {
    source: Box<dyn disc_library::desktop_audio_loopback::CaptureSource>,
    resampler: disc_library::desktop_audio_loopback::StreamingResampler,
    target_sample_rate: u32,
    target_channels: u16,
    pending_delay_frames: u64,
    skip_frames_remaining: u64,
}

impl DesktopAudioFrameSource {
    /// Open a live desktop monitor or application audio source by selector,
    /// computing the queue limit from the **actual opened source's** native
    /// sample rate and channel count.
    pub fn open_with_budget(
        selector: &str,
        queue_limit_ms: Option<u64>,
        mode_override: Option<disc_library::memory_budget::ResourceMode>,
        sync_offset_ms: f64,
    ) -> R<Self> {
        Self::open_for_kind_with_budget_and_format(
            disc_library::desktop_audio_loopback::SourceTargetKind::Any,
            selector,
            queue_limit_ms,
            mode_override,
            sync_offset_ms,
            0,
            0,
        )
    }

    /// Open a live desktop monitor or application audio source by selector,
    /// applying an explicit target `sample_rate` (`0` = 48 kHz Studio default)
    /// and uncapped target `channels` (`0` = native device channel count).
    pub fn open_with_budget_and_format(
        selector: &str,
        queue_limit_ms: Option<u64>,
        mode_override: Option<disc_library::memory_budget::ResourceMode>,
        sync_offset_ms: f64,
        target_sample_rate: u32,
        target_channels: u16,
    ) -> R<Self> {
        Self::open_for_kind_with_budget_and_format(
            disc_library::desktop_audio_loopback::SourceTargetKind::Any,
            selector,
            queue_limit_ms,
            mode_override,
            sync_offset_ms,
            target_sample_rate,
            target_channels,
        )
    }

    /// Open a live desktop monitor or application audio source with an explicit
    /// `SourceTargetKind`, computing the queue limit from the opened source's
    /// actual native sample rate and channel count.
    pub fn open_for_kind_with_budget(
        target_kind: disc_library::desktop_audio_loopback::SourceTargetKind,
        selector: &str,
        queue_limit_ms: Option<u64>,
        mode_override: Option<disc_library::memory_budget::ResourceMode>,
        sync_offset_ms: f64,
    ) -> R<Self> {
        Self::open_for_kind_with_budget_and_format(
            target_kind,
            selector,
            queue_limit_ms,
            mode_override,
            sync_offset_ms,
            0,
            0,
        )
    }

    /// Open a live desktop monitor or application audio source with an explicit
    /// `SourceTargetKind`, target `sample_rate` (`0` = 48 kHz), and uncapped
    /// target `channels` (`0` = preserve native channels without any 8ch cap).
    pub fn open_for_kind_with_budget_and_format(
        target_kind: disc_library::desktop_audio_loopback::SourceTargetKind,
        selector: &str,
        queue_limit_ms: Option<u64>,
        mode_override: Option<disc_library::memory_budget::ResourceMode>,
        sync_offset_ms: f64,
        target_sample_rate: u32,
        target_channels: u16,
    ) -> R<Self> {
        let trimmed = selector.trim();
        let (effective_kind, stripped) = if let Some(rest) = trimmed
            .strip_prefix("app_audio:")
            .or_else(|| trimmed.strip_prefix("application_audio:"))
        {
            (
                disc_library::desktop_audio_loopback::SourceTargetKind::Application,
                rest.trim(),
            )
        } else if let Some(rest) = trimmed.strip_prefix("audio_output:") {
            (
                disc_library::desktop_audio_loopback::SourceTargetKind::Monitor,
                rest.trim(),
            )
        } else if trimmed.eq_ignore_ascii_case("app_audio")
            || trimmed.eq_ignore_ascii_case("application_audio")
        {
            (
                disc_library::desktop_audio_loopback::SourceTargetKind::Application,
                "",
            )
        } else if trimmed.eq_ignore_ascii_case("audio_output") {
            (
                disc_library::desktop_audio_loopback::SourceTargetKind::Monitor,
                "",
            )
        } else {
            (target_kind, trimmed)
        };

        let source = if effective_kind
            == disc_library::desktop_audio_loopback::SourceTargetKind::Application
        {
            if stripped.is_empty() || stripped.eq_ignore_ascii_case("default") {
                return Err(
                    "application audio source requires a process id (pid:<pid>) or application name"
                        .into(),
                );
            }
            disc_library::desktop_audio_loopback::open_source_with_budget_and_format(
                Some(stripped),
                Some(stripped),
                effective_kind,
                queue_limit_ms,
                mode_override,
                target_channels,
                target_sample_rate,
            )?
        } else if stripped.is_empty() || stripped.eq_ignore_ascii_case("default") {
            disc_library::desktop_audio_loopback::open_source_with_budget_and_format(
                None,
                None,
                effective_kind,
                queue_limit_ms,
                mode_override,
                target_channels,
                target_sample_rate,
            )?
        } else {
            disc_library::desktop_audio_loopback::open_source_with_budget_and_format(
                Some(stripped),
                Some(stripped),
                effective_kind,
                queue_limit_ms,
                mode_override,
                target_channels,
                target_sample_rate,
            )?
        };
        Ok(Self::from_source_with_format(
            source,
            sync_offset_ms,
            target_sample_rate,
            target_channels,
        ))
    }

    /// Open a live desktop monitor or application audio source by selector with
    /// an explicit interleaved sample queue limit.
    pub fn open(
        selector: &str,
        sample_limit: Option<usize>,
        sync_offset_ms: f64,
    ) -> R<Self> {
        let frame_src = Self::open_with_budget(selector, Some(0), None, sync_offset_ms)?;
        frame_src.source.set_queue_limit_samples(sample_limit);
        Ok(frame_src)
    }

    /// Wrap an already-opened desktop/app `CaptureSource` (real OS loopback or
    /// deterministic fixture) as a Studio `FrameSource` at 48 kHz preserving
    /// all native channels (no 8-channel cap).
    pub fn from_source(
        source: Box<dyn disc_library::desktop_audio_loopback::CaptureSource>,
        sync_offset_ms: f64,
    ) -> Self {
        Self::from_source_with_format(source, sync_offset_ms, 0, 0)
    }

    /// Wrap an already-opened desktop/app `CaptureSource` as a Studio
    /// `FrameSource`, applying `target_sample_rate` (`0` = 48 kHz) and uncapped
    /// `target_channels` (`0` = preserve native channels without any 8ch cap).
    pub fn from_source_with_format(
        source: Box<dyn disc_library::desktop_audio_loopback::CaptureSource>,
        sync_offset_ms: f64,
        target_sample_rate: u32,
        target_channels: u16,
    ) -> Self {
        let src_rate = source.sample_rate().max(1);
        let src_channels = usize::from(source.channels().max(1));
        let out_rate = if target_sample_rate > 0 {
            target_sample_rate
        } else {
            48_000
        };
        let out_channels = if target_channels > 0 {
            target_channels
        } else {
            source.channels().max(1)
        };
        let offset_frames = ((sync_offset_ms / 1_000.0) * f64::from(out_rate)).round() as i64;
        Self {
            source,
            resampler: disc_library::desktop_audio_loopback::StreamingResampler::new(
                src_rate,
                out_rate,
                src_channels,
            ),
            target_sample_rate: out_rate,
            target_channels: out_channels,
            pending_delay_frames: offset_frames.max(0) as u64,
            skip_frames_remaining: offset_frames.min(0).unsigned_abs(),
        }
    }

    pub fn describe(&self) -> String {
        self.source.describe()
    }

    pub fn channels(&self) -> u16 {
        self.target_channels.max(1)
    }

    pub fn sample_rate(&self) -> u32 {
        self.target_sample_rate.max(1)
    }

    pub fn native_channels(&self) -> u16 {
        self.source.channels().max(1)
    }

    pub fn native_sample_rate(&self) -> u32 {
        self.source.sample_rate().max(1)
    }

    pub fn queue_limit_samples(&self) -> Option<usize> {
        self.source.queue_limit_samples()
    }

    /// Drain available samples resampled to `target_sample_rate` preserving or
    /// converting to `target_channels` without any eight-channel ceiling.
    pub fn read_chunk(&mut self) -> R<Option<AudioChunk>> {
        let raw = self.source.read()?;
        if raw.is_empty() {
            return Ok(None);
        }
        let src_rate = self.source.sample_rate().max(1);
        let src_ch = usize::from(self.source.channels().max(1));
        let resampled = if src_rate == self.target_sample_rate {
            let usable = (raw.len() / src_ch) * src_ch;
            let mut passthrough = raw;
            passthrough.truncate(usable);
            passthrough
        } else {
            self.resampler.process(&raw)
        };
        let out_ch = usize::from(self.target_channels.max(1));
        let mapped = if src_ch == out_ch {
            resampled
        } else {
            disc_library::desktop_audio_loopback::convert_channels(&resampled, src_ch, out_ch)
        };
        let frames_in = (mapped.len() / out_ch) as u64;
        if frames_in == 0 {
            return Ok(None);
        }
        let slice: &[f32] = if self.skip_frames_remaining > 0 {
            if frames_in <= self.skip_frames_remaining {
                self.skip_frames_remaining -= frames_in;
                return Ok(None);
            }
            let drop_samples = (self.skip_frames_remaining as usize) * out_ch;
            self.skip_frames_remaining = 0;
            &mapped[drop_samples..]
        } else {
            &mapped[..]
        };
        let delay = (self.pending_delay_frames as usize).checked_mul(out_ch)
            .ok_or("Desktop audio delay exceeds the address space")?;
        let mut samples = Vec::new();
        samples.try_reserve_exact(slice.len().checked_add(delay).ok_or("Audio block overflow")?)
            .map_err(|e| format!("Desktop audio delay: {e}"))?;
        if self.pending_delay_frames > 0 {
            samples.resize(delay, 0i16);
            self.pending_delay_frames = 0;
        }
        for &s in slice {
            samples.push((s.clamp(-1.0, 1.0) * 32_767.0).round() as i16);
        }
        if samples.len() < out_ch {
            return Ok(None);
        }
        Ok(Some(AudioChunk {
            sample_rate: self.target_sample_rate,
            channels: out_ch as u16,
            samples,
        }))
    }
}

impl FrameSource for DesktopAudioFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        Ok(None)
    }

    fn take_audio(&mut self, _pts_ms: u64) -> R<Option<AudioChunk>> {
        self.read_chunk()
    }
}

/// The sound the studio records: one or more selected desktop/app loopback
/// sources (Track 3 / Program bus) AND live microphone input (Track 2) where
/// the platform offers them (Windows WASAPI or Linux PipeWire / PulseAudio / ALSA).
struct AudioSource {
    loopback_sources: Vec<DesktopAudioFrameSource>,
    #[cfg(target_os = "linux")]
    linux_fallback_loopback: Option<disc_os_ffi::audio_linux::LinuxAudioCapture>,
    #[cfg(windows)]
    mic: Option<disc_os_ffi::capture_win::WasapiMicCapture>,
    #[cfg(target_os = "linux")]
    mic: Option<disc_os_ffi::audio_linux::LinuxAudioCapture>,
}

impl AudioSource {
    fn has_input(&self) -> bool {
        #[cfg(target_os = "linux")]
        if self.linux_fallback_loopback.is_some() {
            return true;
        }
        self.has_mic() || !self.loopback_sources.is_empty()
    }

    fn has_mic(&self) -> bool {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.mic.is_some()
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            false
        }
    }

    #[allow(dead_code)]
    fn open(enable_mic: bool, requested_channels: usize) -> R<Self> {
        Self::open_selected(&["Default".to_string()], enable_mic, requested_channels, 0.0)
    }

    fn open_selected(
        desktop_selectors: &[String],
        enable_mic: bool,
        requested_channels: usize,
        sync_offset_ms: f64,
    ) -> R<Self> {
        Self::open_selected_with_mic(
            desktop_selectors,
            enable_mic,
            !desktop_selectors.is_empty(),
            None,
            requested_channels,
            sync_offset_ms,
        )
    }

    fn open_selected_with_mic(
        desktop_selectors: &[String],
        enable_mic: bool,
        enable_loopback: bool,
        mic_device: Option<&str>,
        requested_channels: usize,
        sync_offset_ms: f64,
    ) -> R<Self> {
        #[cfg(target_os = "linux")]
        let req_ch = requested_channels.clamp(1, 255) as u8;
        #[cfg(not(target_os = "linux"))]
        let _ = requested_channels;
        let sel = disc_library::desktop_audio_loopback::selected_studio_source();
        let mode_override = sel
            .resource_mode
            .as_deref()
            .and_then(disc_library::memory_budget::ResourceMode::parse);
        let mut loopback_sources = Vec::new();
        if enable_loopback {
            for selector in desktop_selectors {
                let trimmed = selector.trim();
                let is_implicit_default =
                    trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default");
                match DesktopAudioFrameSource::open_with_budget_and_format(
                    selector,
                    sel.queue_limit_ms,
                    mode_override,
                    sync_offset_ms,
                    sel.sample_rate,
                    sel.channels,
                ) {
                    Ok(src) => loopback_sources.push(src),
                    Err(err) => {
                        if !is_implicit_default {
                            return Err(format!(
                                "failed to open selected desktop audio source '{trimmed}': {err}"
                            ));
                        }
                        // On headless systems with no audio hardware attached, an
                        // implicit Default selector falls back cleanly below (and
                        // Linux may still open its PulseAudio/ALSA fallback).
                    }
                }
            }
        }
        #[cfg(target_os = "linux")]
        let linux_fallback_loopback = if loopback_sources.is_empty()
            && desktop_selectors
                .iter()
                .any(|s| s.trim().is_empty() || s.trim().eq_ignore_ascii_case("default"))
        {
            disc_os_ffi::audio_linux::LinuxAudioCapture::open_loopback_channels(req_ch)
        } else {
            None
        };
        #[cfg(windows)]
        {
            Ok(Self {
                loopback_sources,
                mic: match mic_device.map(str::trim) {
                    _ if !enable_mic => None,
                    Some(id)
                        if !enable_loopback
                            && !id.is_empty()
                            && !id.eq_ignore_ascii_case("default") =>
                    {
                        disc_os_ffi::capture_win::WasapiMicCapture::open_endpoint(id)
                    }
                    _ => disc_os_ffi::capture_win::WasapiMicCapture::open(),
                },
            })
        }
        #[cfg(target_os = "linux")]
        {
            Ok(Self {
                loopback_sources,
                linux_fallback_loopback,
                mic: match mic_device.map(str::trim) {
                    _ if !enable_mic => None,
                    Some(name)
                        if !enable_loopback
                            && !name.is_empty()
                            && !name.eq_ignore_ascii_case("default") =>
                    {
                        disc_os_ffi::audio_linux::LinuxAudioCapture::open_named_microphone_channels(
                            name, req_ch,
                        )
                    }
                    _ => disc_os_ffi::audio_linux::LinuxAudioCapture::open_microphone_channels(
                        req_ch,
                    ),
                },
            })
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = (enable_mic, enable_loopback, mic_device);
            Ok(Self { loopback_sources })
        }
    }

    #[cfg(test)]
    fn from_loopback_source(
        source: Box<dyn disc_library::desktop_audio_loopback::CaptureSource>,
        sync_offset_ms: f64,
    ) -> Self {
        Self {
            loopback_sources: vec![DesktopAudioFrameSource::from_source(source, sync_offset_ms)],
            #[cfg(target_os = "linux")]
            linux_fallback_loopback: None,
            #[cfg(windows)]
            mic: None,
            #[cfg(target_os = "linux")]
            mic: None,
        }
    }

    /// Describe which live OS audio capture channels opened (selected desktop/app
    /// loopback and microphone) along with their native captured channel counts (`1..=8ch`).
    fn backend_note(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if !self.loopback_sources.is_empty() {
            let desc = self
                .loopback_sources
                .iter()
                .map(|src| src.describe())
                .collect::<Vec<_>>()
                .join(" + ");
            parts.push(desc);
        } else {
            #[cfg(target_os = "linux")]
            if let Some(l) = self.linux_fallback_loopback.as_ref() {
                parts.push(format!("{} Desktop ({}ch)", l.backend().label(), l.channels()));
            }
        }
        #[cfg(windows)]
        if let Some(m) = self.mic.as_ref() {
            parts.push(format!("WASAPI Mic ({}ch)", m.channels()));
        }
        #[cfg(target_os = "linux")]
        if let Some(m) = self.mic.as_ref() {
            parts.push(format!("{} Mic ({}ch)", m.backend().label(), m.channels()));
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" + "))
        }
    }

    /// Whatever desktop/app loopback and microphone audio were captured since the last read,
    /// preserving the selected layout and reporting failed capture reads.
    fn read_inputs(&mut self) -> R<(Option<AudioChunk>, Option<AudioChunk>)> {
        let mut loop_chunks: Vec<AudioChunk> = Vec::new();
        for src in &mut self.loopback_sources {
            if let Some(chunk) = src.read_chunk()? {
                loop_chunks.push(chunk);
            }
        }
        let loop_chunk = if loop_chunks.len() == 1 {
            loop_chunks.pop()
        } else if loop_chunks.len() > 1 {
            let target_rate = loop_chunks[0].sample_rate.max(1);
            let target_ch = loop_chunks
                .iter()
                .map(|c| usize::from(c.channels).max(1))
                .max()
                .unwrap_or(2);
            let mut sum = Vec::<f64>::new();
            for chunk in &loop_chunks {
                let mapped = if chunk.sample_rate == target_rate
                    && usize::from(chunk.channels) == target_ch
                {
                    chunk.clone()
                } else {
                    conform_pcm_chunk_format(chunk, target_rate, target_ch, 1.0)
                };
                if sum.len() < mapped.samples.len() {
                    sum.resize(mapped.samples.len(), 0.0);
                }
                for (dst, &s) in sum.iter_mut().zip(mapped.samples.iter()) {
                    *dst += f64::from(s);
                }
            }
            let samples: Vec<i16> = sum
                .into_iter()
                .map(|v| v.round().clamp(-32768.0, 32767.0) as i16)
                .collect();
            Some(AudioChunk {
                sample_rate: target_rate,
                channels: target_ch as u16,
                samples,
            })
        } else {
            #[cfg(target_os = "linux")]
            {
                self.linux_fallback_loopback.as_ref().and_then(|l| {
                    let (ch, bytes) = l.read_multichannel_48k_pcm();
                    let ch = ch.max(1);
                    if bytes.is_empty() {
                        return None;
                    }
                    let samples: Vec<i16> = bytes
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    (samples.len() >= usize::from(ch)).then_some(AudioChunk {
                        sample_rate: 48_000,
                        channels: ch,
                        samples,
                    })
                })
            }
            #[cfg(not(target_os = "linux"))]
            {
                None
            }
        };

        #[cfg(windows)]
        let mic_chunk = self.mic.as_ref().and_then(|m| {
            let (ch, bytes) =
                m.read_multichannel_48k_pcm(crate::capture::resample_multichannel_i16);
            let ch = ch.max(1);
            if bytes.is_empty() {
                return None;
            }
            let samples: Vec<i16> = bytes
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            (samples.len() >= usize::from(ch)).then_some(AudioChunk {
                sample_rate: 48_000,
                channels: ch,
                samples,
            })
        });
        #[cfg(target_os = "linux")]
        let mic_chunk = self.mic.as_ref().and_then(|m| {
            let (ch, bytes) = m.read_multichannel_48k_pcm();
            let ch = ch.max(1);
            if bytes.is_empty() {
                return None;
            }
            let samples: Vec<i16> = bytes
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            (samples.len() >= usize::from(ch)).then_some(AudioChunk {
                sample_rate: 48_000,
                channels: ch,
                samples,
            })
        });
        #[cfg(not(any(windows, target_os = "linux")))]
        let mic_chunk = None;

        Ok((loop_chunk, mic_chunk))
    }
}

/// The recording sink: it hands the composited picture and the sound to the
/// platform's own encoder, which writes a real media file.
#[cfg(windows)]
#[allow(dead_code)]
struct Mp4Sink {
    journal: crate::recording_recovery_prompt::Recording,
    writer: disc_os_ffi::capture_win::Mp4SinkWriter,
    profile: super::encoder::EncoderProfile,
    width: usize,
    height: usize,
    frame_dur_hns: i64,
    /// The frame rate the constant frame rate timeline is computed from.
    fps: u32,
    /// Whether the recording holds a constant frame rate timeline; a false
    /// value stamps each picture from the wall clock instead.
    cfr: bool,
    /// The index of the next picture, the constant frame rate timeline's
    /// input.
    frame_index: u64,
    /// Wall time the recording spent paused, subtracted from wall-clock
    /// stamped pictures on a variable frame rate timeline.
    paused_offset_ms: u64,
    nv12: Vec<u8>,
    picture: Vec<u8>,
    audio_samples: u64,
    audio_channels: usize,
}

#[cfg(windows)]
impl Mp4Sink {
    fn new(
        writer: disc_os_ffi::capture_win::Mp4SinkWriter,
        journal: crate::recording_recovery_prompt::Recording,
        profile: super::encoder::EncoderProfile,
        width: usize,
        height: usize,
        fps: u32,
        cfr: bool,
        audio_channels: usize,
    ) -> Self {
        Self {
            writer,
            journal,
            profile,
            width,
            height,
            frame_dur_hns: 10_000_000 / fps.max(1) as i64,
            fps,
            cfr,
            frame_index: 0,
            paused_offset_ms: 0,
            nv12: vec![0u8; width * height * 3 / 2],
            picture: Vec::new(),
            audio_samples: 0,
            audio_channels: audio_channels.max(1),
        }
    }
}

#[cfg(windows)]
impl PacketSink for Mp4Sink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        match packet.kind {
            // The config packet announces the codec; it carries no picture.
            PacketKind::Config => Ok(()),
            PacketKind::KeyFrame | PacketKind::DeltaFrame => {
                let expected = self.width * self.height * 4;
                if packet.bytes.len() != expected {
                    return Err(format!(
                        "the composited picture holds {} bytes, expected {expected} for {}x{}",
                        packet.bytes.len(),
                        self.width,
                        self.height
                    ));
                }
                let encode_start = Instant::now();
                crate::capture::bgra_to_nv12(&packet.bytes, self.width, self.height, &mut self.nv12);
                // The picture is handed over in the format the profile
                // names, so a ten bit encoder is fed ten bit samples.
                self.profile.prepare_picture(
                    &self.nv12,
                    self.width as u32,
                    self.height as u32,
                    &mut self.picture,
                )?;
                // A constant frame rate recording stamps each picture from
                // its index and the frame rate, so the timeline is
                // deterministic and a reader can reconstruct the whole
                // recording from the frame rate alone; a variable frame rate
                // recording stamps each picture from the wall clock instead.
                let (v_ts, v_dur) = if self.cfr {
                    (
                        cfr_frame_timestamp_hns(self.frame_index, self.fps),
                        cfr_frame_duration_hns(self.frame_index, self.fps),
                    )
                } else {
                    (
                        video_timing(packet.pts_ms.saturating_sub(self.paused_offset_ms)),
                        self.frame_dur_hns,
                    )
                };
                self.frame_index += 1;
                super::add_video_encode_time(encode_start.elapsed());
                self.writer.write_video(&self.picture, v_ts, v_dur)
            }
            PacketKind::Audio => {
                let bytes_per_frame = (self.audio_channels.max(1) * 2) as usize;
                let sample_frames = (packet.bytes.len() / bytes_per_frame) as u64;
                if sample_frames == 0 {
                    return Ok(());
                }
                let (ts, dur) = audio_timing(self.audio_samples, sample_frames);
                self.writer.write_audio(&packet.bytes, ts, dur)?;
                self.audio_samples += sample_frames;
                Ok(())
            }
        }
    }

    fn finish(&mut self) -> R<()> {
        self.writer.finalize()?;
        self.journal.finish();
        Ok(())
    }

    fn request_keyframe(&mut self) {
        let _ = self.writer.request_keyframe();
    }

    fn set_paused_offset_ms(&mut self, offset_ms: u64) {
        self.paused_offset_ms = offset_ms;
    }
}

fn configure_application_recording(
    opts: &mut crate::container_recording::ContainerEncodeOptions,
    labels: &[String],
) -> R<()> {
    use crate::container_recording::{AudioTrackSource, ExtraAudioTrackConfig, RecordingAudioCodec, RecordingContainer};
    if !matches!(opts.container, RecordingContainer::Mp4 | RecordingContainer::HybridMp4
        | RecordingContainer::FragmentedMp4 | RecordingContainer::Matroska | RecordingContainer::QuickTime)
    {
        return Err("Labelled application recording requires MP4, MKV or MOV".into());
    }
    if opts.audio_codec == RecordingAudioCodec::Ac3 {
        return Err("Choose AAC, PCM or FLAC for application tracks".into());
    }
    opts.primary_audio_name = "Program Mix".into();
    opts.audio_bitrate_kbps = opts.audio_bitrate_kbps.max(192);
    if opts.audio_codec == RecordingAudioCodec::Aac && opts.audio_bitrate_kbps > 576 {
        return Err("48 kHz stereo AAC-LC supports at most 576 kbps".into());
    }
    opts.extra_audio_tracks = labels.iter().map(|name| ExtraAudioTrackConfig {
        name: name.clone(),
        language: *b"und",
        sample_rate: 48_000,
        channels: 2,
        source: AudioTrackSource::MixBus(name.clone()),
    }).collect();
    Ok(())
}

/// Open the recording: the platform's own encoder writes the composited
/// picture into a real media file.
///
/// The writer is configured from the resolved runtime settings - the rate,
/// the frame rate, the rate control, the codec, the keyframe interval and
/// the audio tracks are all values the user, the environment or the command
/// line chose, carried through uncapped - at the picture format the
/// negotiation settled on, so the fed picture keeps the profile's bit depth.
/// A writer that will not take that combination falls back to the baseline
/// codec at eight bits, and the change is recorded so the receipt keeps
/// naming what was really used.
fn studio_extra_audio_track_ids(
    reg: Option<&disc_library::settings_registry::SettingsRegistry>,
) -> Vec<u64> {
    let Some(r) = reg else {
        return Vec::new();
    };
    use disc_library::settings_registry::Origin;
    let mut ids = Vec::new();
    let explicit_tracks = r.get_with_origin("output.record_audio_tracks").ok().and_then(|(v, o)| {
        if !matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession) {
            return None;
        }
        let text = v.as_text()?;
        let parsed: Vec<u64> = text
            .split(',')
            .filter_map(|t| t.trim().parse::<u64>().ok())
            .filter(|&id| id >= 2)
            .collect();
        (!parsed.is_empty()).then_some(parsed)
    });
    if let Some(list) = explicit_tracks {
        for id in list {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    if r.get_bool("stream.vod_track_enabled").unwrap_or(false) {
        let vod = r.get_int("stream.vod_track_index").unwrap_or(2).max(2) as u64;
        if !ids.contains(&vod) {
            ids.push(vod);
        }
    }
    ids.sort_unstable();
    ids
}

fn configure_studio_extra_tracks(
    opts: &mut crate::container_recording::ContainerEncodeOptions,
    extra_track_ids: &[u64],
    channels: usize,
    reg: Option<&disc_library::settings_registry::SettingsRegistry>,
) -> Option<ExtraTrackBus> {
    if extra_track_ids.is_empty() {
        return None;
    }
    let vod_enabled = reg.is_some_and(|r| r.get_bool("stream.vod_track_enabled").unwrap_or(false));
    let vod_index = reg
        .and_then(|r| r.get_int("stream.vod_track_index").ok())
        .unwrap_or(2)
        .max(2) as u64;
    for &tid in extra_track_ids {
        let label = if vod_enabled && tid == vod_index {
            format!("Track {tid} (Archive / VOD)")
        } else {
            match tid {
                2 => "Track 2 (Mic / Aux 1)".to_owned(),
                3 => "Track 3 (Desktop / Loopback)".to_owned(),
                n if n >= 4 => format!("Track {n} (Source {})", n - 3),
                _ => format!("Track {tid} (Auxiliary)"),
            }
        };
        let language = disc_library::settings_registry::resolve_audio_track_language(
            reg,
            tid,
            opts.primary_audio_language,
        );
        opts.extra_audio_tracks
            .push(crate::container_recording::ExtraAudioTrackConfig {
                source: crate::container_recording::AudioTrackSource::MixBus(label.clone()),
                name: label,
                language,
                sample_rate: opts.audio_format.map_or(48_000, |(rate, _)| rate),
                channels: channels.max(1),
            });
    }
    Some(Arc::new(Mutex::new(std::collections::VecDeque::new())))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_studio_container_options(
    parsed_container: crate::container_recording::RecordingContainer,
    width: usize,
    height: usize,
    settings: &EngineSettings,
    audio_sample_rate: u32,
    effective_channels: usize,
    registry: Option<&crate::settings_registry::SettingsRegistry>,
) -> R<crate::container_recording::ContainerEncodeOptions> {
    let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
        parsed_container,
        width,
        height,
        (settings.studio.fps.max(1), 1),
        settings.studio.video_bitrate_kbps,
        Some((audio_sample_rate, effective_channels)),
    );
    if let Some(reg) = registry {
        opts.apply_registry(reg)?;
    }
    opts.target_audio_channels = Some(effective_channels);
    opts.target_sample_rate_hz = Some(audio_sample_rate);
    opts.container = parsed_container;
    opts.cfr = !settings.studio.timing.trim().eq_ignore_ascii_case("vfr");
    opts.encoder_preference = match settings.studio.encoder {
        super::super::config::EncoderPreference::Auto => {
            crate::container_recording::ContainerEncoderPreference::Auto
        }
        super::super::config::EncoderPreference::Software => {
            crate::container_recording::ContainerEncoderPreference::Software
        }
        super::super::config::EncoderPreference::Hardware => {
            crate::container_recording::ContainerEncoderPreference::Hardware
        }
    };
    opts.rate_control = settings.studio.rate_control.clone();
    let effective_codec = settings.studio.effective_video_codec(opts.container);
    opts.video_codec = crate::container_recording::RecordingVideoCodec::parse_for_container(
        &effective_codec,
        opts.container,
    )?;
    if settings.studio.keyframe_interval_frames > 0 {
        opts.keyframe_interval_frames = settings.studio.keyframe_interval_frames;
    }
    Ok(opts)
}

#[cfg(windows)]
fn open_recording(
    session: &mut StudioSession,
    settings: &EngineSettings,
    out_dir: &Path,
    name: &str,
    pause: &Arc<Mutex<PauseController>>,
    labels: Option<&[String]>,
    audio_dsp: &AudioMixDspConfig,
) -> R<Recording> {
    use std::time::SystemTime;

    let config = *session.encoder_config();
    let parsed_container =
        crate::container_recording::RecordingContainer::parse(&settings.studio.container)
            .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let output = super::super::basic::plan_output_path(
        out_dir,
        Some(name),
        SystemTime::now(),
        parsed_container.key(),
    );
    let registry = crate::engine_cli::runtime_settings().ok();
    let live_settings = live_chapter_markers::LiveSettings::from_registry(
        registry.as_ref().unwrap_or(&crate::settings_registry::SettingsRegistry::default()),
    );
    let audio_channels = audio_dsp.channel_count;
    let extra_track_ids = studio_extra_audio_track_ids(registry.as_ref());
    let effective_channels = if labels.is_some() { 2 } else { audio_channels };
    let mut opts = build_studio_container_options(
        parsed_container,
        config.width as usize,
        config.height as usize,
        settings,
        audio_dsp.sample_rate,
        effective_channels,
        registry.as_ref(),
    )?;
    let (extra_track_ids, extra_track_bus) = if let Some(labels) = labels {
        configure_application_recording(&mut opts, labels)?;
        (Vec::new(), None)
    } else {
        // The live Studio audio timeline aligner already applies `audio.sync_offset_ms`
        // uniformly across recording, streaming, and replay outputs.
        opts.audio_sync_offset_ms = 0;
        let bus = configure_studio_extra_tracks(
            &mut opts,
            &extra_track_ids,
            effective_channels,
            registry.as_ref(),
        );
        (extra_track_ids, bus)
    };
    let mut sink = crate::recording_recovery_prompt::open_container(&output, opts)?;
    let markers = live_chapter_markers::LiveMarkerSession::start(
        output.clone(),
        live_settings,
    )?;
    live_chapter_markers::attach_pause_controller(&markers, pause);
    sink.attach_markers(markers)?;
    Ok(Recording {
        sink: Box::new(OwnedContainerSink {
            sink: Some(sink),
            audio_channels: effective_channels,
            extra_track_ids,
            extra_track_bus: extra_track_bus.clone(),
        }),
        output,
        backend: format!("Studio compositor + owned Rust {}", parsed_container.label()),
        markers: None,
        extra_track_bus,
    })
}

/// The picture format the negotiation settled on, as the runtime encode
/// settings name it.
#[cfg(windows)]
#[allow(dead_code)]
fn map_pixel_format(format: crate::hw_encoder_tuning::PixelFormat) -> EncodePixelFormat {
    match format {
        crate::hw_encoder_tuning::PixelFormat::Nv12 => EncodePixelFormat::Nv12,
        crate::hw_encoder_tuning::PixelFormat::P010 => EncodePixelFormat::P010,
    }
}

/// A writer that is ready to take the picture and the sound.
///
/// The writer is configured from the runtime encode settings and the runtime
/// audio tracks, and it refuses the ones the platform will not carry.
#[cfg(windows)]
#[allow(dead_code)]
fn open_writer(
    output: &Path,
    preference: super::super::config::EncoderPreference,
    video: &VideoEncodeSettings,
    audio: &[AudioTrackSettings],
) -> R<disc_os_ffi::capture_win::Mp4SinkWriter> {
    let mut writer = disc_os_ffi::capture_win::Mp4SinkWriter::create()?;
    match preference {
        super::super::config::EncoderPreference::Hardware => writer.enable_hardware_transforms()?,
        // Auto prefers the hardware encoder and falls back to software on its
        // own; Software simply never requests the hardware transform.
        super::super::config::EncoderPreference::Auto
        | super::super::config::EncoderPreference::Software => {
            let _ = writer.enable_hardware_transforms();
        }
    }
    writer.open_url(output)?;
    writer.configure_video(video)?;
    writer.configure_audio_tracks(audio)?;
    writer.begin_writing()?;
    Ok(writer)
}

#[cfg(not(windows))]
fn open_recording(
    session: &mut StudioSession,
    settings: &EngineSettings,
    out_dir: &Path,
    name: &str,
    pause: &Arc<Mutex<PauseController>>,
    labels: Option<&[String]>,
    audio_dsp: &AudioMixDspConfig,
) -> R<Recording> {
    let config = *session.encoder_config();
    std::fs::create_dir_all(out_dir).map_err(|error| error.to_string())?;
    let container = crate::container_recording::RecordingContainer::parse(&settings.studio.container)
        .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let output = out_dir.join(format!("{name}.{}", container.extension()));
    let registry = crate::engine_cli::runtime_settings().ok();
    let audio_channels = audio_dsp.channel_count;
    let extra_track_ids = studio_extra_audio_track_ids(registry.as_ref());
    let effective_channels = if labels.is_some() { 2 } else { audio_channels };
    let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
        container,
        config.width as usize,
        config.height as usize,
        (settings.studio.fps.max(1), 1),
        settings.studio.video_bitrate_kbps,
        Some((audio_dsp.sample_rate, effective_channels)),
    );
    if let Some(reg) = registry.as_ref() {
        opts.apply_registry(reg)?;
    }
    opts.target_audio_channels = Some(effective_channels);
    opts.target_sample_rate_hz = Some(audio_dsp.sample_rate);
    opts.container = container;
    opts.cfr = !settings.studio.timing.trim().eq_ignore_ascii_case("vfr");
    opts.encoder_preference = match settings.studio.encoder {
        super::super::config::EncoderPreference::Auto => {
            crate::container_recording::ContainerEncoderPreference::Auto
        }
        super::super::config::EncoderPreference::Software => {
            crate::container_recording::ContainerEncoderPreference::Software
        }
        super::super::config::EncoderPreference::Hardware => {
            crate::container_recording::ContainerEncoderPreference::Hardware
        }
    };
    opts.rate_control = settings.studio.rate_control.clone();
    let effective_codec = settings.studio.effective_video_codec(opts.container);
    opts.video_codec = crate::container_recording::RecordingVideoCodec::parse_for_container(
        &effective_codec,
        opts.container,
    )?;
    if settings.studio.keyframe_interval_frames > 0 {
        opts.keyframe_interval_frames = settings.studio.keyframe_interval_frames;
    }
    let (extra_track_ids, extra_track_bus) = if let Some(labels) = labels {
        configure_application_recording(&mut opts, labels)?;
        (Vec::new(), None)
    } else {
        // Applied uniformly in the live Studio mixer timeline aligner.
        opts.audio_sync_offset_ms = 0;
        let bus = configure_studio_extra_tracks(
            &mut opts,
            &extra_track_ids,
            effective_channels,
            registry.as_ref(),
        );
        (extra_track_ids, bus)
    };
    let mut sink = crate::recording_recovery_prompt::open_container(&output, opts)?;
    let markers = live_chapter_markers::LiveMarkerSession::start(
        output.clone(),
        live_chapter_markers::LiveSettings::from_registry(
            registry
                .as_ref()
                .unwrap_or(&crate::settings_registry::SettingsRegistry::default()),
        ),
    )?;
    live_chapter_markers::attach_pause_controller(&markers, pause);
    sink.attach_markers(markers)?;
    Ok(Recording {
        sink: Box::new(OwnedContainerSink {
            sink: Some(sink),
            audio_channels: effective_channels,
            extra_track_ids,
            extra_track_bus: extra_track_bus.clone(),
        }),
        output,
        backend: format!("Product video encoder ({})", container.label()),
        markers: None,
        extra_track_bus,
    })
}

/// Gates one recording sink on the shared pause state while every other
/// output keeps receiving the live program.
struct PausingSink {
    inner: Box<dyn PacketSink>,
    pause: Arc<Mutex<PauseController>>,
}

impl PacketSink for PausingSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        self.write_bundle(packet, &[])
    }
    fn write_bundle(&mut self, packet: &Packet, stems: &[&[f32]]) -> R<()> {
        let (paused, resume_keyframe, paused_ms) = {
            let mut controller = self
                .pause
                .lock()
                .map_err(|_| "The recording pause lock failed".to_string())?;
            let status = controller.status();
            if status.state == PauseState::Paused {
                (true, false, status.paused_ms())
            } else {
                (false, controller.take_resume_keyframe(), status.paused_ms())
            }
        };
        if paused {
            self.inner.discard_dropped_packet(packet.kind);
            return Ok(());
        }
        self.inner.set_paused_offset_ms(paused_ms);
        if resume_keyframe {
            self.inner.request_keyframe();
        }
        self.inner.write_bundle(packet, stems)
    }

    fn finish(&mut self) -> R<()> {
        if self
            .pause
            .lock()
            .is_ok_and(|c| c.status().state == PauseState::Paused)
        {
            self.inner
                .discard_dropped_packet(super::encoder::PacketKind::Audio);
        }
        self.inner.finish()
    }

    fn request_keyframe(&mut self) {
        self.inner.request_keyframe();
    }

    fn set_paused_offset_ms(&mut self, offset_ms: u64) {
        self.inner.set_paused_offset_ms(offset_ms);
    }

    fn discard_dropped_packet(&mut self, kind: super::encoder::PacketKind) {
        self.inner.discard_dropped_packet(kind);
    }
}

struct OwnedContainerSink {
    sink: Option<crate::container_recording::ContainerMediaSink>,
    audio_channels: usize,
    extra_track_ids: Vec<u64>,
    extra_track_bus: Option<ExtraTrackBus>,
}

impl OwnedContainerSink {
    fn clear_extra_track_bus(&mut self) {
        if let Some(ref bus) = self.extra_track_bus {
            if let Ok(mut guard) = bus.lock() {
                guard.clear();
            }
        }
    }

    fn write_extra_tracks_for_frames(&mut self, primary_frames: usize) -> R<()> {
        if self.extra_track_ids.is_empty() || primary_frames == 0 {
            return Ok(());
        }
        let Some(sink) = self.sink.as_mut() else {
            return Ok(());
        };
        let block = self
            .extra_track_bus
            .as_ref()
            .and_then(|bus| bus.lock().ok().and_then(|mut g| g.pop_front()));
        let ch = block
            .as_ref()
            .map(|b| b.channels.max(1))
            .unwrap_or_else(|| self.audio_channels.max(1));
        let needed_samples = primary_frames * ch;
        for (extra_idx, &tid) in self.extra_track_ids.iter().enumerate() {
            if let Some(chunk) = block.as_ref().and_then(|b| b.tracks.get(&tid)) {
                let normalized = if usize::from(chunk.channels) == ch {
                    chunk.samples.as_slice()
                } else {
                    &[]
                };
                let mut f32_samples: Vec<f32> = if !normalized.is_empty() {
                    normalized
                        .iter()
                        .take(needed_samples)
                        .map(|&s| f32::from(s) / 32768.0)
                        .collect()
                } else {
                    remap_pcm_chunk_channels(chunk, ch, 1.0)
                        .samples
                        .into_iter()
                        .take(needed_samples)
                        .map(|s| f32::from(s) / 32768.0)
                        .collect()
                };
                if f32_samples.len() < needed_samples {
                    f32_samples.resize(needed_samples, 0.0);
                }
                sink.push_extra_audio(extra_idx, &f32_samples)?;
            } else {
                // Muted or inactive track: emit exact silence frames so secondary
                // track timestamps remain sample-accurately aligned to Track 1.
                sink.push_extra_audio_silence(extra_idx, primary_frames)?;
            }
        }
        Ok(())
    }
}

impl PacketSink for OwnedContainerSink {
    fn write_bundle(&mut self, packet: &Packet, stems: &[&[f32]]) -> R<()> {
        if packet.kind != super::encoder::PacketKind::Audio
            || (stems.is_empty() && !self.extra_track_ids.is_empty())
        {
            return self.write_packet(packet);
        }
        let sink = self.sink.as_mut().ok_or("Recording already finished")?;
        if stems.len() != sink.external_extra_audio_tracks_carried()
            || stems.iter().any(|samples| samples.len() != packet.bytes.len() / 2)
        {
            return Err("Recorded audio does not match the configured track layout or clock".into());
        }
        sink.push_audio_i16_le(&packet.bytes)?;
        for (index, samples) in stems.iter().enumerate() {
            sink.push_extra_audio(index, samples)?;
        }
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        match packet.kind {
            super::encoder::PacketKind::KeyFrame | super::encoder::PacketKind::DeltaFrame => {
                let sink = self.sink.as_mut().ok_or("Recording already finished")?;
                let before = sink.video_write_time();
                let started = Instant::now();
                // The studio's picture carries the compositor timestamp that
                // shares the audio clock, so it goes through the capture clock
                // rather than straight to the encoder.
                sink.push_capture_picture(&packet.bytes, packet.pts_ms)?;
                let write = sink.video_write_time().saturating_sub(before);
                super::add_video_encode_time(started.elapsed().saturating_sub(write));
            }
            super::encoder::PacketKind::Audio => {
                let bytes_per_frame = self.audio_channels.max(1) * 2;
                let primary_frames = packet.bytes.len() / bytes_per_frame;
                self.sink
                    .as_mut()
                    .ok_or("Recording already finished")?
                    .push_audio_i16_le(&packet.bytes)?;
                self.write_extra_tracks_for_frames(primary_frames)?;
            }
            super::encoder::PacketKind::Config => {}
        }
        Ok(())
    }
    fn finish(&mut self) -> R<()> {
        // Discard any unconsumed extra-track entries (e.g. queued while paused
        // or ad-gated) rather than flushing them past the primary timeline.
        self.clear_extra_track_bus();
        let mut sink = self.sink.take().ok_or("Recording already finished")?;
        sink.flush_capture_picture()?;
        sink.finish()
    }
    fn request_keyframe(&mut self) {
        if let Some(sink) = self.sink.as_mut() {
            sink.request_keyframe();
        }
    }
    fn discard_dropped_packet(&mut self, kind: super::encoder::PacketKind) {
        if matches!(
            kind,
            super::encoder::PacketKind::Audio
                | super::encoder::PacketKind::KeyFrame
                | super::encoder::PacketKind::DeltaFrame
        ) {
            self.clear_extra_track_bus();
            if kind != super::encoder::PacketKind::Audio {
                if let Some(sink) = self.sink.as_mut() {
                    sink.interrupt_capture_picture();
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "application_checks.rs"]
mod application_checks;

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::encoder::PacketKind;

    #[test]
    fn guided_mixer_balances_independent_inputs_and_respects_mute() {
        let mut settings = EngineSettings::default();
        settings.automation.levels = true;
        let mut session = StudioSession::new(&settings, super::super::scene::SceneSet::default_set()).unwrap();
        let pcm = |sample| AudioChunk { sample_rate: 48000, channels: 2, samples: vec![sample; 960] };
        let mut state = AudioMixDspState::default();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.lookahead_ms = 0.0;
        let mut mix = |tracks: &std::collections::BTreeMap<u64, (bool, f64)>| mix_scene_audio(
            &mut session, 0, Some(pcm(24000)), Some(pcm(900)), tracks, &Default::default(),
            &dsp, &mut state, None).unwrap();
        let result = mix(&Default::default());
        let desktop = result.isolated_desktop.unwrap().rms_dbfs_tenths();
        let mic = result.isolated_mic.unwrap().rms_dbfs_tenths();
        assert!((desktop + 220).abs() < 3 && (mic + 170).abs() < 3);
        let muted = mix(&[(2,(true,0.0))].into());
        assert!(muted.isolated_mic.is_none());
        assert_eq!(muted.program.unwrap().samples,muted.isolated_desktop.unwrap().samples);
    }

    #[test]
    fn transition_buses_follow_the_cut_and_envelopes_without_replaying_off_air_pcm() {
        use disc_library::scene_transitions::{
            AudioPlan, AudioShape, Color, Picture, StingerClip, StingerSettings, Transition, TransitionKind,
        };
        use super::super::scene::{Scene, SceneSet};
        let mut scenes = SceneSet { scenes: Vec::new(), active: 1 };
        for id in ["old", "new"] {
            let mut scene = Scene::new(id, 16, 16);
            for name in [id, "shared"] {
                scene.layers.push(Layer::full_canvas(name, SourceSpec {
                    id: name.into(), kind: SourceKind::MediaFile,
                }, 16, 16));
            }
            scenes.scenes.push(scene);
        }
        let mut control = LiveCaptureControl::default();
        let recording = control.subscribe();
        let streaming = control.subscribe();
        for plan in [
            AudioPlan::Switch { point_ms: 40 },
            AudioPlan::CrossFade(AudioShape::Linear),
            AudioPlan::FadeOutFadeIn { shape: AudioShape::Linear, fade_out_ms: 40, fade_in_ms: 60 },
        ] {
            let mut session = StudioSession::new(&EngineSettings::default(), scenes.clone()).unwrap();
            let clock = Arc::new(AtomicU64::new(0));
            for (id, sample) in [("old", [0.25, 0.0]), ("new", [0.0, 0.25]), ("shared", [0.125, 0.125])] {
                let sound = crate::audio_mastering::Soundtrack::new(48_000, 2, sample.repeat(48_000));
                let clip = crate::footage::Clip {
                    width:16, height:16, fps:(1,1),
                    frames: vec![vec![0;16*16*3]], audio: vec![sound],
                };
                session.registry_mut().register(id, Box::new(MediaFileSource {
                    clip, video: None, clock: clock.clone(), audio_at: 0,
                }));
            }
            let media = StingerClip::new(vec![Picture::solid(16, 16, Color::from_rgb8(0, 255, 0))], 100).unwrap();
            let stinger = StingerSettings::new(media, 40, 0, 0, plan).unwrap();
            let effect = Arc::new(Transition::new(TransitionKind::Stinger { stinger }, 100));
            control.publish_scenes(&scenes, Some(effect.clone()));
            for slot in [&recording, &streaming] {
                let update = slot.lock().unwrap().take().unwrap();
                assert!(Arc::ptr_eq(&effect, &update.effect.unwrap()));
            }
            session.begin_transition(0, effect, 2000);
            session.last_audio_pts = 2000;
            let mut dsp = AudioMixDspConfig::from_registry(None);
            dsp.lookahead_ms = 0.0;
            dsp.vod_track_enabled = true;
            dsp.vod_track_index = 2;
            let mixed = mix_scene_audio(&mut session, 2100, None, None, &Default::default(),
                &Default::default(), &dsp, &mut Default::default(), None).unwrap();
            let audio = mixed.program.unwrap();
            assert_eq!(audio.samples.len(), 9600);
            assert_eq!(mixed.stream_override.unwrap().samples, audio.samples);
            let at_cut = &audio.samples[3840..3842];
            match plan {
                AudioPlan::Switch { .. } => {
                    assert_eq!(&audio.samples[3838..3840], &[12288, 4096]);
                    assert_eq!(at_cut, &[4096, 12288]);
                }
                AudioPlan::CrossFade(_) => assert_eq!(&audio.samples[4800..4802], &[8192, 8192]),
                AudioPlan::FadeOutFadeIn { .. } => assert_eq!(at_cut, &[4096, 4096]),
                _ => unreachable!(),
            }
            let frame = session.step(2050, None).unwrap().canvas;
            assert_eq!(&frame.bgra[..4], &[0, 255, 0, 255]);
            assert_eq!(&session.step(2100, Some(&audio)).unwrap().canvas.bgra[..4], &[0, 0, 0, 255]);
            assert!(session.active_transition.is_none());
        }
    }

    #[test]
    fn transition_exclusive_source_buses_have_unique_stable_mixer_ids_and_meters() {
        use disc_library::scene_transitions::{Transition, TransitionKind};
        use super::super::scene::{Scene, SceneSet};

        let make_scenes = || {
            let mut scenes = SceneSet { scenes: Vec::new(), active: 1 };
            for id in ["old", "new"] {
                let mut scene = Scene::new(id, 16, 16);
                for name in [id, "shared"] {
                    scene.layers.push(Layer::full_canvas(
                        name,
                        SourceSpec {
                            id: name.into(),
                            kind: SourceKind::MediaFile,
                        },
                        16,
                        16,
                    ));
                }
                scenes.scenes.push(scene);
            }
            scenes
        };

        let make_session = |scenes: SceneSet| {
            let mut session = StudioSession::new(&EngineSettings::default(), scenes).unwrap();
            let clock = Arc::new(AtomicU64::new(0));
            for (id, sample) in [
                ("old", [0.5, 0.0]),
                ("new", [0.0, 0.5]),
                ("shared", [0.125, 0.125]),
                ("extra", [0.0625, 0.0625]),
            ] {
                let sound =
                    crate::audio_mastering::Soundtrack::new(48_000, 2, sample.repeat(48_000));
                let clip = crate::footage::Clip {
                    width: 16,
                    height: 16,
                    fps: (1, 1),
                    frames: vec![vec![0; 16 * 16 * 3]],
                    audio: vec![sound],
                };
                session.registry_mut().register(
                    id,
                    Box::new(MediaFileSource {
                        clip, video: None,
                        clock: clock.clone(),
                        audio_at: 0,
                    }),
                );
            }
            let effect = Arc::new(Transition::new(TransitionKind::CrossFade, 100));
            session.begin_transition(0, effect, 2000);
            session.last_audio_pts = 2000;
            session
        };

        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.limiter_enabled = false;
        dsp.lookahead_ms = 0.0;

        // Track 4 = "new" (incoming exclusive), Track 5 = "shared", Track 6 = "old" (outgoing-only exclusive).
        // 1. Baseline: both exclusive buses and shared bus report distinct non-zero meter entries.
        let mut session = make_session(make_scenes());
        let base = mix_scene_audio(
            &mut session,
            2100,
            None,
            None,
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut Default::default(),
            None,
        )
        .unwrap();
        let m4 = base.measured.get(&4).copied().expect("incoming exclusive meter on track 4");
        let m5 = base.measured.get(&5).copied().expect("shared source meter on track 5");
        let m6 = base.measured.get(&6).copied().expect("outgoing-only exclusive meter on track 6");
        assert!(m4.1 > 0.45 && m4.1 < 0.55, "track 4 peak should reflect incoming bus ~0.5: {m4:?}");
        assert!(m5.1 > 0.10 && m5.1 < 0.15, "track 5 peak should reflect shared bus ~0.125: {m5:?}");
        assert!(m6.1 > 0.45 && m6.1 < 0.55, "track 6 peak should reflect outgoing bus ~0.5: {m6:?}");
        // At 50ms midpoint (sample index 4800..4802): L = 0.5*0.5 + 0.125 = 0.375 (12288), R = 12288.
        let base_mid = &base.program.as_ref().unwrap().samples[4800..4802];
        assert_eq!(base_mid, &[12288, 12288]);

        // 2. Independently mute incoming exclusive bus (Track 4) while keeping outgoing-only bus (Track 6) active.
        let mut session = make_session(make_scenes());
        let mute_in = mix_scene_audio(
            &mut session,
            2100,
            None,
            None,
            &[(4, (true, 0.0))].into(),
            &Default::default(),
            &dsp,
            &mut Default::default(),
            None,
        )
        .unwrap();
        assert_eq!(mute_in.measured.get(&4), Some(&(0.0, 0.0)));
        assert!(mute_in.measured.get(&6).unwrap().1 > 0.45);
        assert_eq!(&mute_in.program.as_ref().unwrap().samples[4800..4802], &[12288, 4096]);

        // 3. Independently mute outgoing-only exclusive bus (Track 6) while keeping incoming bus (Track 4) active.
        let mut session = make_session(make_scenes());
        let mute_out = mix_scene_audio(
            &mut session,
            2100,
            None,
            None,
            &[(6, (true, 0.0))].into(),
            &Default::default(),
            &dsp,
            &mut Default::default(),
            None,
        )
        .unwrap();
        assert!(mute_out.measured.get(&4).unwrap().1 > 0.45);
        assert_eq!(mute_out.measured.get(&6), Some(&(0.0, 0.0)));
        assert_eq!(&mute_out.program.as_ref().unwrap().samples[4800..4802], &[4096, 12288]);

        // 4. Independently attenuate incoming (-6.02 dB -> 0.5x) and outgoing (-12.04 dB -> 0.25x)
        //    and verify both meter entries reflect their independent fader gains.
        let mut session = make_session(make_scenes());
        let fader = mix_scene_audio(
            &mut session,
            2100,
            None,
            None,
            &[(4, (false, -6.0206)), (6, (false, -12.0412))].into(),
            &Default::default(),
            &dsp,
            &mut Default::default(),
            None,
        )
        .unwrap();
        let f4 = fader.measured.get(&4).copied().expect("attenuated track 4 meter");
        let f6 = fader.measured.get(&6).copied().expect("attenuated track 6 meter");
        assert!((f4.1 - 0.25).abs() < 0.02, "track 4 peak should be ~0.25: {f4:?}");
        assert!((f6.1 - 0.125).abs() < 0.02, "track 6 peak should be ~0.125: {f6:?}");
        let fader_mid = &fader.program.as_ref().unwrap().samples[4800..4802];
        // L = 0.5 * 0.25 * 0.5 + 0.125 = 0.1875 (6144), R = 0.5 * 0.5 * 0.5 + 0.125 = 0.25 (8192).
        assert!((fader_mid[0] - 6144).abs() <= 2, "left mid mismatch: {fader_mid:?}");
        assert!((fader_mid[1] - 8192).abs() <= 2, "right mid mismatch: {fader_mid:?}");

        // 5. Independent solo of Track 4 vs Track 6 isolates only the soloed exclusive bus.
        let mut session = make_session(make_scenes());
        let solo_in = mix_scene_audio(
            &mut session,
            2100,
            None,
            None,
            &Default::default(),
            &[4u64].into(),
            &dsp,
            &mut Default::default(),
            None,
        )
        .unwrap();
        assert!(solo_in.measured.get(&4).unwrap().1 > 0.45);
        assert_eq!(solo_in.measured.get(&5), Some(&(0.0, 0.0)));
        assert_eq!(solo_in.measured.get(&6), Some(&(0.0, 0.0)));
        assert_eq!(&solo_in.program.as_ref().unwrap().samples[4800..4802], &[0, 8192]);

        let mut session = make_session(make_scenes());
        let solo_out = mix_scene_audio(
            &mut session,
            2100,
            None,
            None,
            &Default::default(),
            &[6u64].into(),
            &dsp,
            &mut Default::default(),
            None,
        )
        .unwrap();
        assert_eq!(solo_out.measured.get(&4), Some(&(0.0, 0.0)));
        assert_eq!(solo_out.measured.get(&5), Some(&(0.0, 0.0)));
        assert!(solo_out.measured.get(&6).unwrap().1 > 0.45);
        assert_eq!(&solo_out.program.as_ref().unwrap().samples[4800..4802], &[8192, 0]);

        // 6. Stability during the transition: editing layers on the active scene mid-transition
        //    must not shift existing mixer IDs for "shared" (5) or "old" (6), and any newly
        //    inserted source receives a fresh unused ID (7).
        let mut session = make_session(make_scenes());
        let tick1 = mix_scene_audio(
            &mut session,
            2040,
            None,
            None,
            &[(6, (true, 0.0))].into(),
            &Default::default(),
            &dsp,
            &mut Default::default(),
            None,
        )
        .unwrap();
        assert!(tick1.measured.get(&4).unwrap().1 > 0.45);
        assert!(tick1.measured.get(&5).unwrap().1 > 0.10);
        assert_eq!(tick1.measured.get(&6), Some(&(0.0, 0.0)));

        // Hide "new" and insert "extra" at index 0 of the active scene while the transition is still active.
        {
            let active_scene = session.scenes_mut().active_scene_mut().unwrap();
            active_scene.layers[0].visible = false;
            active_scene.layers.insert(
                0,
                Layer::full_canvas(
                    "extra",
                    SourceSpec {
                        id: "extra".into(),
                        kind: SourceKind::MediaFile,
                    },
                    16,
                    16,
                ),
            );
        }
        let tick2 = mix_scene_audio(
            &mut session,
            2080,
            None,
            None,
            &[(6, (true, 0.0))].into(),
            &Default::default(),
            &dsp,
            &mut Default::default(),
            None,
        )
        .unwrap();
        assert!(!tick2.measured.contains_key(&4), "hidden source should not meter on track 4");
        assert!(
            tick2.measured.get(&5).unwrap().1 > 0.10,
            "shared source must remain stably mapped to track 5: {:?}",
            tick2.measured
        );
        assert_eq!(
            tick2.measured.get(&6),
            Some(&(0.0, 0.0)),
            "outgoing-only source must remain stably mapped to track 6 and muted: {:?}",
            tick2.measured
        );
        let m7 = tick2
            .measured
            .get(&7)
            .copied()
            .expect("newly added mid-transition source should get fresh track 7");
        assert!(m7.1 > 0.05 && m7.1 < 0.08, "track 7 peak should reflect extra bus ~0.0625: {m7:?}");
    }

    #[test]
    fn transition_sources_follow_per_app_audio_tracks_without_collision() {
        use disc_library::scene_transitions::{Transition, TransitionKind};
        use disc_library::studio_audio_mixer::Block;
        use super::super::scene::{Scene, SceneSet};

        let mut scenes = SceneSet { scenes: Vec::new(), active: 1 };
        for id in ["old", "new"] {
            let mut scene = Scene::new(id, 16, 16);
            for name in [id, "shared"] {
                scene.layers.push(Layer::full_canvas(
                    name,
                    SourceSpec { id: name.into(), kind: SourceKind::MediaFile },
                    16,
                    16,
                ));
            }
            scenes.scenes.push(scene);
        }
        let mut session = StudioSession::new(&EngineSettings::default(), scenes).unwrap();
        let clock = Arc::new(AtomicU64::new(0));
        for (id, sample) in [
            ("old", [0.5, 0.0]),
            ("new", [0.0, 0.5]),
            ("shared", [0.125, 0.125]),
        ] {
            let sound = crate::audio_mastering::Soundtrack::new(48_000, 2, sample.repeat(48_000));
            let clip = crate::footage::Clip {
                width: 16,
                height: 16,
                fps: (1, 1),
                frames: vec![vec![0; 16 * 16 * 3]],
                audio: vec![sound],
            };
            session.registry_mut().register(
                id,
                Box::new(MediaFileSource { clip, video: None, clock: clock.clone(), audio_at: 0 }),
            );
        }
        let effect = Arc::new(Transition::new(TransitionKind::CrossFade, 100));
        session.begin_transition(0, effect, 2000);
        session.last_audio_pts = 2000;

        let silent = || Block::new(2, vec![0.0f32; 9600]).unwrap();
        let app_tone = |amp: f32| Block::new(2, vec![amp; 9600]).unwrap();
        let app = ApplicationFrame {
            program: silent(),
            stream: silent(),
            vod: Some(silent()),
            channels: vec![(3, app_tone(0.25)), (4, app_tone(0.125))],
            app_count: 2,
            base_sync_offset_ms: 0.0,
        };
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.limiter_enabled = false;
        dsp.lookahead_ms = 0.0;
        dsp.vod_track_enabled = true;
        dsp.vod_track_index = 3;

        // With 2 per-app inputs on tracks 3..=4, transition scene sources start at track 5:
        // track 5 = "new", track 6 = "shared", track 7 = "old".
        let mixed = mix_scene_audio(
            &mut session,
            2100,
            None,
            None,
            &[(5, (true, 0.0))].into(),
            &Default::default(),
            &dsp,
            &mut Default::default(),
            Some(&app),
        )
        .unwrap();
        let app4 = mixed.measured.get(&4).copied().expect("app track 4 meter preserved");
        assert!(app4.1 > 0.10 && app4.1 < 0.15, "app track 4 must not be overwritten by scene sources: {app4:?}");
        assert_eq!(mixed.measured.get(&5), Some(&(0.0, 0.0)), "muted incoming scene source on track 5");
        assert!(mixed.measured.get(&6).unwrap().1 > 0.10, "shared scene source on track 6");
        assert!(mixed.measured.get(&7).unwrap().1 > 0.45, "outgoing scene source on track 7");
        // At 50ms midpoint with "new" muted: L = 0.5*0.5 + 0.125 = 0.375 (12288), R = 0.125 (4096).
        assert_eq!(&mixed.program.as_ref().unwrap().samples[4800..4802], &[12288, 4096]);
        let vod = mixed.vod.as_ref().expect("per-app VOD bus populated");
        assert!((vod[4800] - 0.375).abs() < 0.01, "VOD bus left midpoint should follow envelope: {}", vod[4800]);
        assert!((vod[4801] - 0.125).abs() < 0.01, "VOD bus right midpoint should follow envelope: {}", vod[4801]);
    }

    #[test]
    fn indexed_media_opens_on_first_picture_and_loops_in_presentation_order() {
        let path = std::env::temp_dir().join(format!("scene-index-{}.mp4", std::process::id()));
        let clip = crate::footage::Clip {
            // One H.264 macroblock. Three pictures at 25 fps loop at 120 ms.
            width: 16,
            height: 16,
            fps: (25, 1),
            frames: [40, 100, 170].map(|v| vec![v; 16 * 16 * 3]).into(),
            audio: Vec::new(),
        };
        crate::footage::write(&path, &clip, 600).unwrap();
        let clock = Arc::new(AtomicU64::new(0));
        let mut source = MediaFileSource::open(&path, clock.clone()).unwrap();
        assert_eq!(source.video.as_ref().unwrap().frames_decoded(), 1);
        let reference = crate::footage::read(&path).unwrap();
        for (pts, rgb) in [0, 40, 80, 120]
            .into_iter()
            .zip(reference.frames.iter().cycle())
        {
            clock.store(pts, Ordering::Relaxed);
            let frame = source.read_frame().unwrap().unwrap();
            assert_eq!(frame.pts_ms, pts);
            for (bgra, pixel) in frame.bgra.chunks_exact(4).zip(rgb.chunks_exact(3)) {
                assert_eq!(bgra, [pixel[2], pixel[1], pixel[0], 255]);
            }
        }
        drop(source);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn media_source_audio_follows_capture_clock() {
        let sound = crate::audio_mastering::Soundtrack::new(48_000, 2,
            vec![0.25; 48_000 * 2]);
        let clip = crate::footage::Clip { width: 16, height: 16, fps: (25, 1),
            frames: vec![vec![0; 16 * 16 * 3]], audio: vec![sound] };
        let mut source = MediaFileSource { clip, video: None, clock: Arc::new(AtomicU64::new(0)), audio_at: 0 };
        let chunk = source.take_audio(20).unwrap().unwrap();
        assert_eq!((chunk.sample_rate, chunk.channels), (48_000, 2));
        assert_eq!(chunk.samples.len(), 960 * 2);
        assert!(chunk.samples.iter().all(|sample| *sample > 0));
        assert!(source.take_audio(20).unwrap().is_none());
        assert_eq!(source.take_audio(40).unwrap().unwrap().samples.len(), 960 * 2);
    }

    fn session() -> StudioSession {
        StudioSession::load(&EngineSettings::default()).unwrap()
    }

    #[test]
    fn file_clock_preserves_audio_duration_across_slow_encodes_and_live_takes() {
        let mut clock = ProgramClock::default();
        // At 30 fps, 30 periods span exactly one second of source audio
        // even when each encode takes one wall-clock second.
        for frame in 0..=30 {
            let pts = clock.advance(frame * 1_000, Some(30));
            assert_eq!(pts, frame * 1_000 / 30);
        }
        assert_eq!(clock.advance(30_040, None), 1_040);
        assert_eq!(clock.advance(30_140, None), 1_140);
        assert_eq!(clock.advance(30_240, Some(30)), 1_173);
    }

    #[test]
    fn a_scene_without_layers_gets_the_display() {
        let mut session = session();
        assert!(
            session
                .scenes()
                .active_scene()
                .map(|s| s.layers.is_empty())
                .unwrap_or(false),
            "the default scene set starts empty"
        );
        let clock: Clock = Arc::new(AtomicU64::new(0));
        attach_display(
            &mut session,
            CaptureRect::new(0, 0, 1280, 720),
            clock.clone(),
        );
        let scene = session.scenes().active_scene().unwrap();
        assert_eq!(scene.layers.len(), 1);
        assert_eq!(scene.layers[0].source.id, DISPLAY_SOURCE_ID);
        assert_eq!(scene.layers[0].source.kind, SourceKind::Screen);
        assert!(scene.layers[0].visible);
        // The source is registered, so the compositor can read it.
        assert!(session.registry_mut().get_mut(DISPLAY_SOURCE_ID).is_some());
    }

    #[test]
    fn a_scene_with_layers_keeps_its_own() {
        let mut session = session();
        let clock: Clock = Arc::new(AtomicU64::new(0));
        attach_display(
            &mut session,
            CaptureRect::new(0, 0, 1280, 720),
            clock,
        );
        let scene = session.scenes().active_scene().unwrap();
        let layers = scene.layers.len();
        // A second attach must not pile another display layer on top.
        let mut session = session;
        let clock: Clock = Arc::new(AtomicU64::new(0));
        attach_display(&mut session, CaptureRect::new(0, 0, 640, 480), clock);
        assert_eq!(session.scenes().active_scene().unwrap().layers.len(), layers);
    }

    #[test]
    fn the_media_timestamps_follow_the_presentation_clock() {
        assert_eq!(video_timing(0), 0);
        assert_eq!(video_timing(1_000), 10_000_000);
        // 48 kHz audio: 48000 frames are one second.
        let (ts, dur) = audio_timing(0, 48_000);
        assert_eq!((ts, dur), (0, 10_000_000));
        let (ts, dur) = audio_timing(48_000, 24_000);
        assert_eq!((ts, dur), (10_000_000, 5_000_000));
    }

    #[test]
    fn a_broken_stream_does_not_stop_the_recording() {
        struct Failing;
        impl PacketSink for Failing {
            fn write_packet(&mut self, _packet: &Packet) -> R<()> {
                Err("The socket is gone".into())
            }
            fn finish(&mut self) -> R<()> {
                Ok(())
            }
        }
        let failure = Arc::new(Mutex::new(None));
        let mut sink = ResilientSink {
            inner: Box::new(Failing),
            first_picture: None,
            failure: failure.clone(),
        };
        // The error is kept, but the session keeps running.
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 0,
            bytes: vec![0; 4],
        })
        .unwrap();
        assert_eq!(
            failure.lock().unwrap().clone(),
            Some("The socket is gone".to_string())
        );
        // A later packet is dropped without another error.
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 20,
            bytes: vec![0; 4],
        })
        .unwrap();
        assert_eq!(failure.lock().unwrap().as_ref().map(|e| e.as_str()), Some("The socket is gone"));
    }

    #[test]
    fn collect_stream_endpoints_dedupes_and_redacts_stream_keys() {
        let eps = collect_stream_endpoints(
            "rtmps://a.rtmps.youtube.com/live2/secret-yt-key",
            "rtmps://live.twitch.tv/app/secret-tw-key;\nrtmps://a.rtmps.youtube.com/live2/secret-yt-key\nsrt://127.0.0.1:9000",
        );
        assert_eq!(eps.len(), 3);
        assert_eq!(
            redact_stream_url(&eps[0]),
            "rtmps://a.rtmps.youtube.com:443/live2/***"
        );
        assert_eq!(
            redact_stream_url(&eps[1]),
            "rtmps://live.twitch.tv:443/app/***"
        );
        assert!(!redact_stream_url(&eps[0]).contains("secret-yt-key"));
        assert!(!redact_stream_url(&eps[1]).contains("secret-tw-key"));
    }

    #[test]
    fn resilient_sink_recovers_from_rtmp_retryable_errors() {
        struct Flaky(u32);
        impl PacketSink for Flaky {
            fn write_packet(&mut self, _packet: &Packet) -> R<()> {
                self.0 += 1;
                if self.0 == 1 {
                    Err("RTMP_RETRYABLE: reconnect pending".into())
                } else {
                    Ok(())
                }
            }
            fn finish(&mut self) -> R<()> {
                Ok(())
            }
        }
        let failure = Arc::new(Mutex::new(None));
        let delivered = Arc::new(AtomicBool::new(false));
        let mut sink = ResilientSink {
            inner: Box::new(Flaky(0)),
            first_picture: Some(delivered.clone()),
            failure: failure.clone(),
        };
        let pkt = Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: vec![0; 4],
        };
        sink.write_packet(&pkt).unwrap();
        assert!(failure
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|e| e.starts_with("RTMP_RETRYABLE:")));
        assert!(!delivered.load(Ordering::Acquire));
        sink.write_packet(&Packet { kind: PacketKind::Config, ..pkt.clone() }).unwrap();
        assert!(!delivered.load(Ordering::Acquire), "configuration is not a picture");
        sink.write_packet(&pkt).unwrap();
        assert!(delivered.load(Ordering::Acquire));
        assert!(
            failure.lock().unwrap().is_none(),
            "recovery must clear transient RTMP_RETRYABLE error"
        );
    }

    #[test]
    fn encoded_stream_sink_streams_decodable_h264_over_rtmp_and_simulcast_outputs() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use crate::media_pipeline::h264::BaselineH264Decoder;

        // Spin up TWO independent loopback RTMP servers to prove simultaneous multi-destination fan-out!
        fn spawn_rtmp_collector() -> (u16, std::thread::JoinHandle<Vec<(u8, Vec<u8>)>>) {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let handle = std::thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut c0c1 = vec![0u8; 1_537];
                s.read_exact(&mut c0c1).unwrap();
                let s1 = vec![0x42u8; 1_536];
                let mut resp = vec![3u8];
                resp.extend_from_slice(&s1);
                resp.extend_from_slice(&s1);
                s.write_all(&resp).unwrap();
                let mut c2 = vec![0u8; 1_536];
                s.read_exact(&mut c2).unwrap();

                let mut in_chunk = 128usize;
                let mut collected = Vec::new();
                loop {
                    let mut b = [0u8; 1];
                    if s.read_exact(&mut b).is_err() {
                        break;
                    }
                    let fmt = b[0] >> 6;
                    let mut hdr = vec![0u8; match fmt { 0 => 11, 1 => 7, 2 => 3, _ => 0 }];
                    if !hdr.is_empty() && s.read_exact(&mut hdr).is_err() {
                        break;
                    }
                    if fmt != 0 {
                        continue;
                    }
                    let len = u32::from_be_bytes([0, hdr[3], hdr[4], hdr[5]]) as usize;
                    let msg_type = hdr[6];
                    let mut payload = Vec::with_capacity(len);
                    while payload.len() < len {
                        if !payload.is_empty() {
                            let mut cont = [0u8; 1];
                            if s.read_exact(&mut cont).is_err() {
                                break;
                            }
                        }
                        let want = (len - payload.len()).min(in_chunk);
                        let mut blk = vec![0u8; want];
                        s.read_exact(&mut blk).unwrap();
                        payload.extend_from_slice(&blk);
                    }
                    if msg_type == super::super::stream::RTMP_MSG_SET_CHUNK_SIZE {
                        in_chunk = u32::from_be_bytes(payload[..4].try_into().unwrap()) as usize;
                        continue;
                    }
                    if msg_type == super::super::stream::RTMP_MSG_COMMAND {
                        let mut reply = super::super::stream::amf0_string("_result");
                        reply.extend_from_slice(&super::super::stream::amf0_number(1.0));
                        reply.extend_from_slice(&super::super::stream::amf0_null());
                        reply.extend_from_slice(&super::super::stream::amf0_number(1.0));
                        let out = super::super::stream::rtmp_chunk_message(
                            3,
                            0,
                            super::super::stream::RTMP_MSG_COMMAND,
                            0,
                            128,
                            &reply,
                        )
                        .unwrap();
                        s.write_all(&out).unwrap();
                        continue;
                    }
                    collected.push((msg_type, payload));
                }
                collected
            });
            (port, handle)
        }

        let (p1, srv1) = spawn_rtmp_collector();
        let (p2, srv2) = spawn_rtmp_collector();
        let ep1 = Endpoint::parse(&format!("rtmp://127.0.0.1:{p1}/live/dest1")).unwrap();
        let ep2 = Endpoint::parse(&format!("rtmp://127.0.0.1:{p2}/live/dest2")).unwrap();
        let meta = RtmpStreamMetadata {
            width: 32,
            height: 32,
            fps: 30,
            video_bitrate_kbps: 800,
            audio_bitrate_kbps: 128,
            video_codec: RtmpVideoCodec::H264,
        };
        let sink1 = RtmpStreamSink::connect_with_metadata(
            &ep1,
            StreamTracks::BOTH,
            meta,
            RtmpAudioMode::AacLc,
            Duration::from_secs(5),
        )
        .unwrap();
        let sink2 = RtmpStreamSink::connect_with_metadata(
            &ep2,
            StreamTracks::BOTH,
            meta,
            RtmpAudioMode::AacLc,
            Duration::from_secs(5),
        )
        .unwrap();

        let program = ProgramOutputs(vec![Box::new(sink1), Box::new(sink2)]);
        let mut encoded = EncodedStreamSink::new(
            Box::new(program),
            32,
            32,
            30,
            800,
            super::super::super::config::EncoderPreference::Software,
            false,
            Arc::new(Mutex::new(None)),
        );
        // Feed 1 keyframe BGRA (32x32) + 1024 stereo PCM samples.
        let mut bgra = vec![0u8; 32 * 32 * 4];
        for (i, px) in bgra.chunks_exact_mut(4).enumerate() {
            px[0] = (i % 251) as u8;
            px[1] = ((i * 3) % 251) as u8;
            px[2] = ((i * 7) % 251) as u8;
            px[3] = 255;
        }
        encoded
            .write_packet(&Packet {
                kind: PacketKind::KeyFrame,
                pts_ms: 0,
                bytes: bgra,
            })
            .unwrap();
        // Send an actual mid-stinger picture to both live destinations.
        use disc_library::scene_transitions::{
            AudioPlan, Color, Picture, StingerClip, StingerSettings, Transition, TransitionKind,
        };
        let media = StingerClip::video(vec![Picture::solid(1, 1, Color::from_rgb8(0, 255, 0))], (2, 1)).unwrap();
        let stinger = StingerSettings::new(media, 250, 100, 100, AudioPlan::Switch { point_ms: 250 }).unwrap();
        let effect = Transition::new(TransitionKind::Stinger { stinger }, 500);
        let source = Frame::from_bgra(32, 32, 250, [255, 0, 0, 255].repeat(32 * 32)).unwrap();
        let dest = Frame::from_bgra(32, 32, 250, [0, 0, 255, 255].repeat(32 * 32)).unwrap();
        let picture = super::super::blend_transition_frames(&source, &dest, &effect, 250).unwrap();
        encoded.write_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 250,
            bytes: picture.bgra,
        }).unwrap();
        let mut pcm = Vec::with_capacity(1024 * 4);
        for i in 0..1024usize {
            let v = ((i as f64 * 0.08).sin() * 10_000.0) as i16;
            pcm.extend_from_slice(&v.to_le_bytes());
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        encoded
            .write_packet(&Packet {
                kind: PacketKind::Audio,
                pts_ms: 0,
                bytes: pcm,
            })
            .unwrap();
        encoded.finish().unwrap();

        for collected in [srv1.join().unwrap(), srv2.join().unwrap()] {
            let avc_seq = collected
                .iter()
                .find(|(t, p)| *t == super::super::stream::RTMP_MSG_VIDEO && p.len() > 5 && p[0] == 0x17 && p[1] == 0x00)
                .expect("AVC sequence header missing");
            let avc_key = collected
                .iter()
                .find(|(t, p)| *t == super::super::stream::RTMP_MSG_VIDEO && p.len() > 5 && p[0] == 0x17 && p[1] == 0x01)
                .expect("AVC keyframe missing");
            let mut decoder = BaselineH264Decoder::from_avcc(&avc_seq.1[5..]).unwrap();
            let decoded = decoder.decode_avcc_sample(&avc_key.1[5..]).unwrap();
            assert_eq!((decoded.width, decoded.height), (32, 32));
            let (_, second) = collected.iter().filter(|(t, p)|
                *t == super::super::stream::RTMP_MSG_VIDEO && p.len() > 5 && p[1] == 1
            ).nth(1).expect("missing stinger frame on live output");
            let frame = decoder.decode_avcc_sample(&second[5..]).unwrap();
            let rgb = crate::media_pipeline::color::yuv420p_to_rgb24(
                &frame.y, &frame.u, &frame.v, frame.width, frame.height,
            ).unwrap();
            assert!(rgb[0] < 55 && rgb[1] > 180 && rgb[2] < 55, "stinger: {:?}", &rgb[..3]);

            let aac_seq = collected
                .iter()
                .find(|(t, p)| *t == super::super::stream::RTMP_MSG_AUDIO && p == &[0xAF, 0x00, 0x11, 0x90]);
            assert!(aac_seq.is_some(), "AAC sequence header missing");
            let aac_frame = collected
                .iter()
                .find(|(t, p)| *t == super::super::stream::RTMP_MSG_AUDIO && p.len() > 4 && p[0] == 0xAF && p[1] == 0x01);
            assert!(aac_frame.is_some(), "AAC-LC frame missing");
        }
    }

    #[test]
    fn replay_sink_error_is_isolated_so_recording_and_stream_outputs_continue() {
        struct CountSink {
            packets: Arc<Mutex<Vec<super::super::encoder::PacketKind>>>,
            finished: Arc<AtomicBool>,
        }
        impl PacketSink for CountSink {
            fn write_packet(&mut self, packet: &Packet) -> R<()> {
                self.packets.lock().unwrap().push(packet.kind);
                Ok(())
            }
            fn finish(&mut self) -> R<()> {
                self.finished.store(true, Ordering::SeqCst);
                Ok(())
            }
        }

        // Tiny 1-byte replay budget guarantees every encoded packet fails
        // ReplayBuffer::push with PacketOverBudget.
        let tiny_cfg = crate::replay_buffer::ReplayConfig::new(
            crate::replay_buffer::CaptureMode::Professional,
            10_000,
            1,
        )
        .unwrap();
        let ring = Arc::new(Mutex::new(ReplayBuffer::new(tiny_cfg)));
        let replay_errors = Arc::new(Mutex::new(ReplayErrorState::default()));
        let control = Arc::new(Mutex::new(LiveCaptureControl::default()));

        let recording_packets = Arc::new(Mutex::new(Vec::new()));
        let recording_finished = Arc::new(AtomicBool::new(false));
        let stream_packets = Arc::new(Mutex::new(Vec::new()));
        let stream_finished = Arc::new(AtomicBool::new(false));

        let program = ProgramOutputs(vec![
            Box::new(ReplaySink {
                ring: ring.clone(),
                first: true,
                recording_labels: Vec::new(),
                errors: replay_errors.clone(),
                control: Some(control.clone()),
            }),
            Box::new(CountSink {
                packets: stream_packets.clone(),
                finished: stream_finished.clone(),
            }),
        ]);
        let encoded = EncodedStreamSink::new(
            Box::new(program),
            32,
            32,
            30,
            800,
            super::super::super::config::EncoderPreference::Software,
            false,
            Arc::new(Mutex::new(None)),
        );

        let mut settings = EngineSettings::default();
        settings.studio.fps = 30;
        let scene = super::super::scene::Scene::new("Isolation", 32, 32);
        let scenes = super::super::scene::SceneSet {
            scenes: vec![scene],
            active: 0,
        };
        let mut session = StudioSession::new(&settings, scenes).unwrap();
        session.add_sink(Box::new(CountSink {
            packets: recording_packets.clone(),
            finished: recording_finished.clone(),
        }));
        session.add_sink(Box::new(encoded));

        let audio = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![1_000i16; 1024 * 2],
        };
        for i in 0..4u64 {
            session
                .step(i * 33, Some(&audio))
                .expect("replay-only error must not abort StudioSession::step");
        }
        session
            .finish()
            .expect("replay-only error must not abort StudioSession::finish");

        // Recording sink received every video and audio packet and finished.
        let rec = recording_packets.lock().unwrap();
        assert!(
            rec.iter().filter(|k| matches!(k, PacketKind::KeyFrame | PacketKind::DeltaFrame)).count() >= 3,
            "recording sink must continue receiving frames: {rec:?}"
        );
        assert!(
            rec.iter().filter(|k| matches!(k, PacketKind::Audio)).count() == 4,
            "recording sink must continue receiving audio: {rec:?}"
        );
        assert!(recording_finished.load(Ordering::SeqCst));

        // Sibling stream sink inside ProgramOutputs also received all encoded packets.
        let stream = stream_packets.lock().unwrap();
        assert!(
            stream.iter().any(|k| matches!(k, PacketKind::Config)),
            "sibling stream sink must receive H.264 Config: {stream:?}"
        );
        assert!(
            stream.iter().any(|k| matches!(k, PacketKind::KeyFrame)),
            "sibling stream sink must receive H.264 KeyFrame: {stream:?}"
        );
        assert!(
            stream.iter().filter(|k| matches!(k, PacketKind::Audio)).count() == 4,
            "sibling stream sink must receive all audio blocks: {stream:?}"
        );
        assert!(stream_finished.load(Ordering::SeqCst));

        // Replay-only error was isolated and truthfully reported.
        let err_state = replay_errors.lock().unwrap();
        assert!(err_state.dropped_packets > 0);
        assert!(err_state
            .summary()
            .as_deref()
            .is_some_and(|s| s.contains("budget")));
        let ctrl = control.lock().unwrap();
        assert!(ctrl.replay_dropped_packets > 0);
        assert!(ctrl.replay_error.is_some());
    }

    #[test]
    fn program_outputs_continues_to_remaining_sinks_when_one_sink_fails() {
        struct FailSink;
        impl PacketSink for FailSink {
            fn write_packet(&mut self, _: &Packet) -> R<()> {
                Err("first sink failed".into())
            }
            fn finish(&mut self) -> R<()> {
                Err("first sink finish failed".into())
            }
        }
        struct OkSink {
            writes: Arc<AtomicU64>,
            finished: Arc<AtomicBool>,
        }
        impl PacketSink for OkSink {
            fn write_packet(&mut self, _: &Packet) -> R<()> {
                self.writes.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            fn finish(&mut self) -> R<()> {
                self.finished.store(true, Ordering::SeqCst);
                Ok(())
            }
        }
        let writes = Arc::new(AtomicU64::new(0));
        let finished = Arc::new(AtomicBool::new(false));
        let mut program = ProgramOutputs(vec![
            Box::new(FailSink),
            Box::new(OkSink {
                writes: writes.clone(),
                finished: finished.clone(),
            }),
        ]);
        let pkt = Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: vec![1, 2, 3],
        };
        assert!(program.write_packet(&pkt).is_err());
        assert_eq!(writes.load(Ordering::SeqCst), 1);
        assert!(program.finish().is_err());
        assert!(finished.load(Ordering::SeqCst));
    }

    #[test]
    fn live_mic_mixing_restoration_and_k_weighted_lufs_work_end_to_end() {
        let mut session = session();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.restoration_preset = "broadcast".into();
        let mut state = AudioMixDspState::default();

        // Generate 1024 stereo frames (2048 samples): 1 kHz tone on Track 2 mic + 60 Hz hum + impulse spike.
        let mut mic_samples = Vec::with_capacity(2048);
        for i in 0..1024usize {
            let t = i as f64 / 48_000.0;
            let tone = (2.0 * std::f64::consts::PI * 1_000.0 * t).sin() * 8_000.0;
            let hum = (2.0 * std::f64::consts::PI * 60.0 * t).sin() * 2_000.0;
            let mut s = (tone + hum).round() as i16;
            if i == 512 {
                s = 30_000; // impulse pop
            }
            mic_samples.push(s);
            mic_samples.push(s);
        }
        let mic = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: mic_samples,
        };
        let result = mix_scene_audio(
            &mut session,
            0,
            None,
            Some(mic),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut state,
            None,
        )
        .unwrap();
        let mixed = result.program.expect("mic audio must produce mixed output");
        assert!(result.isolated_mic.is_some(), "isolated mic track must be captured for multi-track replay");
        let meters = result.measured;
        assert!(meters.get(&2).is_some_and(|&(lvl, _)| lvl > 0.05), "Track 2 meter must measure live mic");
        assert!(meters.get(&1).is_some_and(|&(lvl, _)| lvl > 0.05), "Master Track 1 meter must reflect mix");

        let lufs = measure_k_weighted_lufs(&mixed);
        assert!(lufs > -35.0 && lufs < -3.0, "expected calibrated K-weighted LUFS, got {lufs}");
        let silent = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![0; 256],
        };
        assert_eq!(measure_k_weighted_lufs(&silent), -70.0);
    }

    fn stereo_block(pair: [i16; 2], frames: usize) -> AudioChunk {
        AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: pair.repeat(frames),
        }
    }

    #[test]
    fn gate_tracks_the_bounded_stereo_envelope_across_blocks() {
        let mut session = session();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.noise_gate_enabled = true;
        dsp.limiter_enabled = false;
        for (attack, release) in [(1.0, 10.0), (80.0, 250.0)] {
            dsp.attack_ms = attack;
            dsp.release_ms = release;
            let mut state = AudioMixDspState::default();
            for block in 0..24 {
                let open = block % 4 < 2;
                let input = if open { 16000 } else { 128 };
                let target = if open { 1.0 } else { 0.0 };
                let tau = 48.0 * if open { attack } else { release };
                let start = state.gate_gain;
                let mixed = mix_scene_audio(
                    &mut session, block * 21, None, Some(stereo_block([input, -input], 1024)),
                    &Default::default(), &Default::default(), &dsp, &mut state, None,
                ).unwrap();
                assert_eq!(state.gate_open, open);
                let expected = |n: usize| target + (start - target) * (-(n as f64) / tau).exp();
                let samples = mixed.program.unwrap().samples;
                for (i, pair) in samples.chunks_exact(2).enumerate() {
                    assert!((0..=input).contains(&pair[0]));
                    assert_eq!(pair[1], -pair[0]);
                    assert_eq!(pair[0], (f64::from(input) * expected(i + 1)).round() as i16);
                }
                assert!((0.0..=1.0).contains(&state.gate_gain));
                assert!((state.gate_gain - expected(1024)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn compressor_links_panned_channels_at_the_frame_rate() {
        let mut session = session();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.compressor_enabled = true;
        dsp.limiter_enabled = false;
        dsp.compressor_thresh_lin = 0.25;
        dsp.compressor_ratio = 4.0;
        dsp.attack_ms = 2.0;
        dsp.release_ms = 10.0;
        // 16384 compresses to 8192 + (16384 - 8192) / 4 at steady state.
        let reduction = 20.0 * (10240.0_f64 / 16384.0).log10();
        for loud in [[16384, -2048], [-2048, 16384]] {
            let mut state = AudioMixDspState::default();
            for (pair, frames, target) in [(loud, 96, reduction), ([1024, -512], 480, 0.0)] {
                let start = state.comp_gain_db;
                let mixed = mix_scene_audio(
                    &mut session, 0, None, Some(stereo_block(pair, frames)),
                    &Default::default(), &Default::default(), &dsp, &mut state, None,
                ).unwrap();
                for (i, output) in mixed.program.unwrap().samples.chunks_exact(2).enumerate() {
                    let elapsed = (i + 1) as f64 / frames as f64;
                    let db = target + (start - target) * (-elapsed).exp();
                    let gain = 10.0_f64.powf(db / 20.0);
                    assert_eq!(output, pair.map(|s| (f64::from(s) * gain).round() as i16));
                }
                let expected = target + (start - target) * (-1.0_f64).exp();
                assert!((state.comp_gain_db - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn stream_and_vod_limit_their_own_mix_across_blocks() {
        let mut session = session();
        for vod in [false, true] {
            let mut dsp = AudioMixDspConfig::from_registry(None);
            dsp.stream_audio_track = if vod { 1 } else { 2 };
            dsp.vod_track_enabled = vod;
            dsp.ceiling_db = -20.0;
            dsp.lookahead_ms = 5.0;
            let mut state = AudioMixDspState::default();
            // Opposite inputs cancel in program. Only one reaches the stream.
            for block in 0..2 {
                let mixed = mix_scene_audio(
                    &mut session, block * 5,
                    Some(stereo_block(if block == 0 { [20000, -10000] } else { [0, 0] }, 240)),
                    (block == 0).then(|| stereo_block([-20000, 10000], 240)),
                    &Default::default(), &Default::default(), &dsp, &mut state, None,
                ).unwrap();
                assert_eq!(mixed.program.unwrap().samples, vec![0; 480]);
                let stream = mixed.stream_override.unwrap().samples;
                if block == 0 {
                    assert_eq!(stream, vec![0; 480]);
                } else {
                    let sign = if vod { 1 } else { -1 };
                    for pair in stream.chunks_exact(2) {
                        assert_eq!(pair[0] * sign, 3276);
                        // A hard clamp would flatten both channels at the ceiling.
                        assert!((1637..=1660).contains(&(-pair[1] * sign)));
                    }
                }
            }
        }
    }

    /// Mix one loud 1 kHz tone through the live chain with the given
    /// `audio.ceiling_db` and `audio.lookahead_ms` and return the loudest
    /// output sample. The gate and compressor stay off (the `None` registry
    /// defaults), so the limiter is the only effect acting on the tone.
    fn mixed_peak_with_dsp(ceiling_db: f64, lookahead_ms: f64) -> i16 {
        let mut session = session();
        let mut mic_samples = Vec::with_capacity(2048);
        for i in 0..1024usize {
            let t = i as f64 / 48_000.0;
            let s = (2.0 * std::f64::consts::PI * 1_000.0 * t).sin() * 20_000.0;
            mic_samples.push(s.round() as i16);
            mic_samples.push(s.round() as i16);
        }
        let mic = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: mic_samples,
        };
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.ceiling_db = ceiling_db;
        dsp.lookahead_ms = lookahead_ms;
        let mut state = AudioMixDspState::default();
        let result = mix_scene_audio(
            &mut session,
            0,
            None,
            Some(mic),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut state,
            None,
        )
        .unwrap();
        result
            .program
            .expect("the mixed program must be produced")
            .samples
            .iter()
            .map(|s| s.abs())
            .max()
            .unwrap()
    }

    #[test]
    fn the_audio_dsp_settings_are_read_from_the_registry() {
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};
        let mut registry = SettingsRegistry::new();
        registry
            .set_user("audio.attack_ms", SettingValue::Float(7.5))
            .unwrap();
        registry
            .set_user("audio.release_ms", SettingValue::Float(250.0))
            .unwrap();
        registry
            .set_user("audio.lookahead_ms", SettingValue::Float(12.0))
            .unwrap();
        registry
            .set_user("audio.ceiling_db", SettingValue::Float(-6.0))
            .unwrap();
        let dsp = AudioMixDspConfig::from_registry(Some(&registry));
        assert_eq!(dsp.attack_ms, 7.5);
        assert_eq!(dsp.release_ms, 250.0);
        assert_eq!(dsp.lookahead_ms, 12.0);
        assert_eq!(dsp.ceiling_db, -6.0);
    }

    #[test]
    fn the_audio_ceiling_setting_shapes_the_mixed_output() {
        // `audio.ceiling_db` -20 clamps the output at 3277, while -1 (29204)
        // lets the 20000-peak tone through, so the setting is not dead.
        let low = mixed_peak_with_dsp(-20.0, 5.0);
        let high = mixed_peak_with_dsp(-1.0, 5.0);
        assert!(low <= 3400, "the -20 dB ceiling must clamp the output, got {low}");
        assert!(high > 5000, "the -1 dB ceiling must pass the tone, got {high}");
        assert!(high > low, "a higher ceiling must allow a higher peak");
    }

    #[test]
    fn the_audio_lookahead_setting_delays_the_limiter_output() {
        // A 5 ms lookahead (240 frames) still passes the tone through the
        // block; a 100 ms lookahead (4800 frames) holds the whole block inside
        // the delay line, so the first block comes out silent.
        let short = mixed_peak_with_dsp(-1.0, 5.0);
        let long = mixed_peak_with_dsp(-1.0, 100.0);
        assert!(short > 5000, "a short lookahead must pass the tone, got {short}");
        assert_eq!(long, 0, "a lookahead longer than the block must delay it out");
    }

    /// The limiter as it first shipped: one output frame at a time, with the
    /// whole lookahead window rescanned for every frame. The sliding window
    /// maximum in production must agree with it sample for sample.
    #[derive(Default)]
    struct WholeWindowScanLimiter {
        delay: std::collections::VecDeque<f64>,
        gain_db: f64,
    }

    impl WholeWindowScanLimiter {
        fn run(&mut self, samples: &mut [f64], dsp: &AudioMixDspConfig) {
            let ceiling_lin = limiter_ceiling(dsp.ceiling_db);
            let lookahead_frames = (dsp.lookahead_ms.max(0.0) * 48.0).round() as usize;
            let attack = one_pole_coefficient(dsp.attack_ms);
            let release = one_pole_coefficient(dsp.release_ms);
            let move_gain = |gain_db: &mut f64, peak: f64| -> f64 {
                let target_db = if peak > ceiling_lin {
                    20.0 * (ceiling_lin / peak).log10()
                } else {
                    0.0
                };
                let coefficient = if target_db < *gain_db { attack } else { release };
                *gain_db += (target_db - *gain_db) * coefficient;
                10.0f64.powf(*gain_db / 20.0)
            };
            if lookahead_frames == 0 {
                self.delay.clear();
                for pair in samples.chunks_exact_mut(2) {
                    let peak = pair[0].abs().max(pair[1].abs());
                    let gain = move_gain(&mut self.gain_db, peak);
                    pair[0] *= gain;
                    pair[1] *= gain;
                }
                return;
            }
            while self.delay.len() > lookahead_frames * 2 {
                self.delay.pop_front();
            }
            while self.delay.len() < lookahead_frames * 2 {
                self.delay.push_back(0.0);
            }
            for pair in samples.chunks_exact_mut(2) {
                self.delay.push_back(pair[0]);
                self.delay.push_back(pair[1]);
                let y0 = self.delay.pop_front().unwrap_or(0.0);
                let y1 = self.delay.pop_front().unwrap_or(0.0);
                let mut peak = y0.abs().max(y1.abs());
                for &queued in self.delay.iter().take(lookahead_frames * 2) {
                    peak = peak.max(queued.abs());
                }
                let gain = move_gain(&mut self.gain_db, peak);
                pair[0] = y0 * gain;
                pair[1] = y1 * gain;
            }
        }
    }

    #[test]
    fn the_lookahead_limiter_matches_a_whole_window_scan() {
        // The sliding window maximum must produce exactly the peaks the whole
        // window scan produced, at every lookahead the rule accepts, and
        // across a mid-run change that shrinks and grows the delay line. The
        // candidate list must stay far below the window size: the per-frame
        // peak read is amortized constant time, not a scan.
        let signal: Vec<f64> = (0..3072usize)
            .map(|i| {
                let t = i as f64;
                (t * 0.017).sin() * 18_000.0 + (t * 0.31).sin() * 9_000.0
            })
            .collect();
        let mut fast_state = LimiterState::default();
        let mut scan_state = WholeWindowScanLimiter::default();
        for &lookahead_ms in &[1.0_f64, 5.0, 0.0, 5.0, 40.0, 100.0, 250.0, 0.0, 2.0] {
            let mut dsp = AudioMixDspConfig::from_registry(None);
            dsp.lookahead_ms = lookahead_ms;
            dsp.ceiling_db = -12.0;
            let mut fast_samples = signal.clone();
            let mut scan_samples = signal.clone();
            limit_samples_with_lookahead(&mut fast_samples, &mut fast_state, &dsp);
            if lookahead_ms == 0.0 {
                assert!(fast_state.limiter_delay.is_empty());
                assert!(fast_state.limiter_peaks.is_empty());
            }
            scan_state.run(&mut scan_samples, &dsp);
            assert_eq!(
                fast_samples, scan_samples,
                "the sliding window peak must match the whole window scan at {lookahead_ms} ms lookahead"
            );
            assert!(
                fast_state.limiter_peaks.len() < 512,
                "the peak candidate list must stay small, held {} entries at {lookahead_ms} ms lookahead",
                fast_state.limiter_peaks.len()
            );
        }
    }

    #[test]
    fn the_ceiling_setting_below_minus_sixty_is_honoured_at_its_own_level() {
        // The sound level rule accepts down to -70 dB, so the engine must
        // limit at exactly the configured ceiling: -65 dB is 18 at full scale
        // 32768, while a silent floor at -60 dB would have let 33 through.
        let peak = mixed_peak_with_dsp(-65.0, 5.0);
        let ceiling_at_minus_65_db = 32768.0 * 10f64.powf(-65.0 / 20.0);
        assert!(
            peak <= ceiling_at_minus_65_db.ceil() as i16,
            "the -65 dB ceiling must limit the output at its own level, got {peak}"
        );
        assert!(peak > 5, "the limited tone must still be audible, got {peak}");
    }

    #[test]
    fn live_voice_application_stems_follow_program_delay_and_archive() {
        let mut queues = Vec::new();
        let first = aligned_application_stems(&mut queues, &[&[0.12, -0.22]], Some(&[0.0; 2]), 4, 2, 0).unwrap();
        assert!(first.iter().all(Vec::is_empty));
        let second = aligned_application_stems(&mut queues, &[&[0.3, 0.4, 0.5, 0.6]],
            Some(&[0.0, 0.0, 0.7, 0.8]), 4, 4, 2).unwrap();
        assert_eq!(second, [vec![0.12, -0.22], vec![0.7, 0.8]]);
        let tail = aligned_application_stems(&mut queues, &[], Some(&[1.0; 4]), 4, 4, 4).unwrap();
        assert_eq!(tail, [vec![0.3, 0.4, 0.5, 0.6], vec![1.0; 4]]);
    }

    #[test]
    fn live_voice_replay_uses_the_archive_mix_through_the_last_frame() {
        let mut session = session();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        let mut settings = disc_library::live_voice_chain::VoicePreset::Streaming.settings();
        settings.loudness.enabled = false;
        dsp.voice_chain = Some(settings);
        dsp.limiter_enabled = false;
        dsp.stream_audio_track = 2;
        dsp.vod_track_enabled = true;
        dsp.vod_track_index = 2;
        let mut state = AudioMixDspState::default();
        let delay = dsp.lookahead_frames();
        let mut archive = ExtraTrackTimelineAligner::new_pre_delayed(delay, 0, 2, 48_000);
        let mut program = LiveAudioTimelineAligner::new(delay, 0, 2, 48_000);
        let mut stream = LiveAudioTimelineAligner::new(delay, 0, 2, 48_000);
        let frames = delay + 77;
        let chunk = |level| AudioChunk {
            sample_rate: 48_000, channels: 2, samples: vec![level; frames * 2],
        };
        let desktop = chunk(1234);
        let expected = super::super::encoder::audio_packet_bytes(&desktop);
        let mixed = mix_scene_audio(&mut session, 0, Some(desktop), Some(chunk(-700)),
            &Default::default(), &Default::default(), &dsp, &mut state, None).unwrap();
        let mut tracks = std::collections::BTreeMap::new();
        program.align_chunk(mixed.program.unwrap()).unwrap().unwrap();
        let (_, selected) = stream.align_chunk(mixed.stream_override.unwrap()).unwrap().unwrap();
        let selected = super::super::encoder::audio_packet_bytes(&selected);
        assert!(replay_archive_bytes(&dsp, &tracks, Some(&selected)).is_none());
        tracks.insert(2, archive.process_block(mixed.recorded_tracks.get(&2), frames).unwrap().unwrap());
        let mut bytes = replay_archive_bytes(&dsp, &tracks, Some(&selected)).unwrap();
        assert_ne!(bytes, selected);
        let (_, _, separate) = drain_audio_dsp_tail(&mut state, &dsp, &mut program, &mut stream)
            .unwrap().unwrap();
        let selected = super::super::encoder::audio_packet_bytes(&separate.unwrap());
        let tail = drain_archive_tail(&mut state, &dsp, 2).unwrap().unwrap();
        tracks.insert(2, archive.align_pre_delayed_tail(tail).unwrap().unwrap());
        bytes.extend(replay_archive_bytes(&dsp, &tracks, Some(&selected)).unwrap());
        assert_eq!(bytes, expected);
        dsp.vod_track_enabled = false;
        assert_eq!(replay_archive_bytes(&dsp, &tracks, Some(&selected)).unwrap(), selected);
    }

    #[test]
    fn live_voice_chain_drains_short_mixes_once_and_keeps_desktop_dry() {
        for desk in [false, true] {
            let mut session = session();
            let mut dsp = AudioMixDspConfig::from_registry(None);
            let mut settings = disc_library::live_voice_chain::VoicePreset::Podcast.settings();
            settings.loudness.max_cut_db = 0.0;
            settings.loudness.max_boost_db = 0.0;
            dsp.voice_chain = Some(settings);
            dsp.limiter_enabled = desk;
            dsp.lookahead_ms = 4.0;
            dsp.stream_audio_track = 3;
            dsp.vod_track_enabled = true;
            dsp.vod_track_index = 2;
            let mut state = AudioMixDspState::default();
            let mut pcm = vec![0; 116];
            pcm[0] = 1800;
            pcm[115] = -2500;
            let desktop = AudioChunk { sample_rate: 48_000, channels: 2, samples: pcm.clone() };
            let mixed = mix_scene_audio(&mut session, 0, Some(desktop), None,
                &Default::default(), &Default::default(), &dsp, &mut state, None).unwrap();
            let aligner = || LiveAudioTimelineAligner::new(dsp.lookahead_frames(), 0, 2, 48_000);
            let (mut program, mut stream, mut archive) = (aligner(), aligner(), aligner());
            assert!(program.align_chunk(mixed.program.unwrap()).unwrap().is_none());
            assert!(stream.align_chunk(mixed.stream_override.unwrap()).unwrap().is_none());
            assert!(archive.align_chunk(mixed.recorded_tracks[&2].clone()).unwrap().is_none());
            let (pts, main, separate) = drain_audio_dsp_tail(&mut state, &dsp, &mut program, &mut stream).unwrap().unwrap();
            assert_eq!(pts, 0);
            assert_eq!(main.samples, pcm);
            assert_eq!(separate.unwrap().samples, pcm);
            let vod = drain_archive_tail(&mut state, &dsp, 2).unwrap().unwrap();
            assert_eq!(archive.align_chunk(vod).unwrap().unwrap().1.samples, pcm);
            assert!(drain_audio_dsp_tail(&mut state, &dsp, &mut program, &mut stream).unwrap().is_none());
        }
    }

    #[test]
    fn live_voice_chain_settings_drive_the_live_mix() {
        use disc_library::settings_registry::{Origin, SettingValue, SettingsRegistry};
        let untouched = SettingsRegistry::new();
        assert!(
            AudioMixDspConfig::from_registry(Some(&untouched)).voice_chain.is_none(),
            "the built-in defaults must leave the live voice chain off"
        );
        let mut chosen = SettingsRegistry::new();
        chosen
            .set(
                "audio.voice_preset",
                SettingValue::Text("broadcast".into()),
                Origin::UserOverride,
            )
            .unwrap();
        let settings = AudioMixDspConfig::from_registry(Some(&chosen))
            .voice_chain
            .expect("the chosen voice preset must build the live voice chain");
        assert!(settings.active());
        assert_eq!(settings.loudness.target_lufs, -23.0);
        let mut off = SettingsRegistry::new();
        off.set(
            "audio.voice_preset",
            SettingValue::Text("off".into()),
            Origin::UserOverride,
        )
        .unwrap();
        assert!(
            AudioMixDspConfig::from_registry(Some(&off))
                .voice_chain
                .is_none(),
            "the off preset must leave the live voice chain off"
        );
    }

    #[test]
    fn live_voice_chain_suppresses_rides_and_limits_the_live_mix() {
        use disc_library::live_voice_chain::{VoiceChainSettings, VoicePreset};
        let mut session = session();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        let mut settings = VoiceChainSettings::from_preset(VoicePreset::Broadcast);
        // A low ceiling and a quick ride so the work of both stages is
        // measurable inside a couple of live chunks.
        settings.loudness.ceiling_dbtp = -14.0;
        settings.loudness.ride_ms = 400.0;
        dsp.voice_chain = Some(settings);
        // The desk clamp is off so the measurement proves the voice chain's
        // limiter and not the desk's brickwall.
        dsp.limiter_enabled = false;
        // The stream is carried separately so the stream chain is proved too.
        dsp.stream_audio_track = 2;
        let mut state = AudioMixDspState::default();

        // One second of room noise followed by one second of a hot voice, in
        // two live chunks so the chain is proved to carry its state across
        // buffer boundaries.
        let chunk = |seconds: f64, voice: bool| -> AudioChunk {
            let count = (48_000.0 * seconds) as usize;
            let mut samples = Vec::with_capacity(count * 2);
            let mut seed = 0x2545_f491_4f6c_dd1du64;
            for index in 0..count {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let noise = (seed as f64 / u64::MAX as f64 * 2.0 - 1.0) * 0.02;
                let voice_sample = if voice {
                    0.9 * (2.0 * std::f64::consts::PI * 220.0 * index as f64 / 48_000.0).sin()
                } else {
                    0.0
                };
                let sample = ((noise + voice_sample) * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                samples.push(sample);
                samples.push(sample);
            }
            AudioChunk {
                sample_rate: 48_000,
                channels: 2,
                samples,
            }
        };

        let noise_result = mix_scene_audio(
            &mut session,
            0,
            None,
            Some(chunk(1.0, false)),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut state,
            None,
        )
        .unwrap();
        assert!(noise_result.program.is_some(), "the noise chunk must mix");
        let voice_result = mix_scene_audio(
            &mut session,
            1000,
            None,
            Some(chunk(1.0, true)),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut state,
            None,
        )
        .unwrap();
        let voice = voice_result.program.expect("the voice chunk must mix");

        let chain = state
            .voice_chain
            .as_ref()
            .expect("the live mix must build the voice chain");
        let report = chain.report();
        assert!(
            report.noise_floor_db < -30.0,
            "the chain must learn the room noise floor, it holds {:.1} dB",
            report.noise_floor_db
        );
        assert!(
            report.noise_reduction_db > 0.0,
            "the chain must hold the noise down, it holds {:.1} dB",
            report.noise_reduction_db
        );

        let lufs = measure_k_weighted_lufs(&voice);
        assert!(
            lufs > -26.0 && lufs < -10.0,
            "the live mix must ride toward its target, it sits at {lufs:.1} LUFS"
        );
        let ceiling = 10f64.powf(-14.0 / 20.0);
        let peak = voice
            .samples
            .iter()
            .map(|&sample| f64::from(sample).abs() / 32768.0)
            .fold(0.0f64, f64::max);
        assert!(
            peak <= ceiling + 0.01,
            "the voice chain limiter must hold the ceiling, the peak was {peak:.3} over {ceiling:.3}"
        );

        let stream = voice_result
            .stream_override
            .expect("the separate stream must be produced");
        assert_eq!((stream.sample_rate, stream.channels), (48_000, 2));
        let stream_peak = stream
            .samples
            .iter()
            .map(|&sample| f64::from(sample).abs() / 32768.0)
            .fold(0.0f64, f64::max);
        assert!(
            stream_peak <= ceiling + 0.01,
            "the stream chain must hold the ceiling too, the peak was {stream_peak:.3}"
        );
        assert!(
            state
                .voice_stream_chain
                .as_ref()
                .is_some_and(|chain| chain.report().noise_reduction_db > 0.0),
            "the stream chain must hold the noise down as well"
        );
    }

    #[test]
    fn the_live_sidechain_ducks_the_desktop_while_the_mic_speaks() {
        let frames = 48_000;
        let tone = |frequency_hz: f64| -> Vec<i16> {
            (0..frames)
                .flat_map(|i| {
                    let v = (2.0 * std::f64::consts::PI * frequency_hz * i as f64
                        / 48_000.0)
                        .sin()
                        * 16_384.0;
                    [v as i16, v as i16]
                })
                .collect()
        };
        let desktop = || AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: tone(1_000.0),
        };
        let voice = || AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: tone(440.0),
        };
        let level = |chunk: &AudioChunk| -> f64 {
            let sum: f64 = chunk
                .samples
                .iter()
                .map(|&s| {
                    let v = f64::from(s) / 32768.0;
                    v * v
                })
                .sum();
            20.0 * (sum / chunk.samples.len() as f64)
                .sqrt()
                .max(1e-9)
                .log10()
        };

        let mut duck_settings = disc_library::audio_ducking::DuckSettings::default();
        duck_settings.threshold_db = -20.0;
        duck_settings.ratio = 4.0;
        duck_settings.amount_db = 18.0;
        duck_settings.attack_ms = 1.0;
        duck_settings.release_ms = 50.0;
        duck_settings.hold_ms = 0.0;
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.duck = Some(duck_settings);

        // The microphone speaks: the sidechain closes the duck on the
        // desktop while the voice is up.
        let mut speaking = AudioMixDspState::default();
        let ducked = mix_scene_audio(
            &mut session(),
            0,
            Some(desktop()),
            Some(voice()),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut speaking,
            None,
        )
        .expect("a mix of desktop and voice");
        let ducked_level = level(
            ducked
                .isolated_desktop
                .as_ref()
                .expect("the ducked desktop is captured"),
        );

        // The microphone is silent: the key never engages, so the desktop
        // plays through at its own level.
        let mut quiet = AudioMixDspState::default();
        let plain = mix_scene_audio(
            &mut session(),
            0,
            Some(desktop()),
            Some(AudioChunk {
                sample_rate: 48_000,
                channels: 2,
                samples: vec![0; frames * 2],
            }),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut quiet,
            None,
        )
        .expect("a mix of desktop and silence");
        let plain_level = level(
            plain
                .isolated_desktop
                .as_ref()
                .expect("the plain desktop is captured"),
        );

        assert!(
            plain_level < -3.0,
            "a silent key leaves the desktop alone, found {plain_level} dB"
        );
        assert!(
            ducked_level < plain_level - 5.0,
            "a speaking key ducks the desktop: ducked {ducked_level} dB, plain {plain_level} dB"
        );
    }

    #[test]
    fn ad_gate_sink_skips_commercial_packets_while_preserving_config_and_resume() {
        struct CountSink {
            configs: Arc<AtomicU64>,
            media: Arc<AtomicU64>,
            dropped: Arc<AtomicU64>,
            finished: Arc<AtomicBool>,
        }
        impl PacketSink for CountSink {
            fn write_packet(&mut self, packet: &Packet) -> R<()> {
                if packet.kind == PacketKind::Config {
                    self.configs.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.media.fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            }
            fn finish(&mut self) -> R<()> {
                self.finished.store(true, Ordering::Relaxed);
                Ok(())
            }
            fn discard_dropped_packet(&mut self, _kind: PacketKind) {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
        let configs = Arc::new(AtomicU64::new(0));
        let media = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicU64::new(0));
        let finished = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let mut gate = AdGateSink {
            inner: Box::new(CountSink {
                configs: configs.clone(),
                media: media.clone(),
                dropped: dropped.clone(),
                finished: finished.clone(),
            }),
            paused: paused.clone(),
        };
        let cfg = Packet { kind: PacketKind::Config, pts_ms: 0, bytes: vec![1] };
        let key = Packet { kind: PacketKind::KeyFrame, pts_ms: 33, bytes: vec![2] };
        gate.write_packet(&cfg).unwrap();
        gate.write_packet(&key).unwrap();
        paused.store(true, Ordering::Release);
        gate.write_packet(&cfg).unwrap(); // Config always passes
        gate.write_packet(&key).unwrap(); // Dropped during commercial ad break
        paused.store(false, Ordering::Release);
        gate.write_packet(&key).unwrap(); // Resumes after commercial ad break
        gate.finish().unwrap();

        assert_eq!(configs.load(Ordering::Acquire), 2, "Config packets must always pass through AdGateSink");
        assert_eq!(media.load(Ordering::Acquire), 2, "Only pre-ad and resumed media packets should pass");
        assert_eq!(dropped.load(Ordering::Acquire), 1, "Commercial media packet must be discarded");
        assert!(finished.load(Ordering::Acquire), "finish() must propagate to inner sink");
    }

    #[test]
    fn encoded_stream_sink_uses_hardware_and_software_encoders_cleanly() {
        struct Collector {
            packets: Arc<Mutex<Vec<(PacketKind, usize)>>>,
            avcc: Arc<Mutex<Option<Vec<u8>>>>,
        }
        impl PacketSink for Collector {
            fn write_packet(&mut self, packet: &Packet) -> R<()> {
                if packet.kind == PacketKind::Config {
                    *self.avcc.lock().unwrap() = Some(packet.bytes.clone());
                }
                self.packets.lock().unwrap().push((packet.kind, packet.bytes.len()));
                Ok(())
            }
            fn finish(&mut self) -> R<()> {
                Ok(())
            }
        }

        for pref in [
            super::super::super::config::EncoderPreference::Auto,
            super::super::super::config::EncoderPreference::Software,
        ] {
            let packets = Arc::new(Mutex::new(Vec::new()));
            let avcc = Arc::new(Mutex::new(None));
            let mut sink = EncodedStreamSink::new(
                Box::new(Collector {
                    packets: packets.clone(),
                    avcc: avcc.clone(),
                }),
                320,
                180,
                30,
                2_000,
                pref,
                false,
                Arc::new(Mutex::new(None)),
            );
            if pref == super::super::super::config::EncoderPreference::Software {
                assert!(sink.encoder_label().contains("CABAC"));
            }
            let mut bgra = vec![0u8; 320 * 180 * 4];
            for idx in 0..8u64 {
                for px in bgra.chunks_exact_mut(4) {
                    px[0] = (idx * 25) as u8;
                    px[1] = 120;
                    px[2] = 200u8.saturating_sub((idx * 15) as u8);
                    px[3] = 255;
                }
                sink.write_packet(&Packet {
                    kind: if idx == 0 { PacketKind::KeyFrame } else { PacketKind::DeltaFrame },
                    pts_ms: idx * 33,
                    bytes: bgra.clone(),
                })
                .unwrap();
            }
            sink.finish().unwrap();
            let got = packets.lock().unwrap();
            assert!(
                got.iter().any(|(k, sz)| *k == PacketKind::KeyFrame && *sz > 16),
                "pref={pref:?} label={} must emit keyframe",
                sink.encoder_label()
            );
            assert!(
                avcc.lock().unwrap().as_ref().is_some_and(|b| b.first() == Some(&1)),
                "pref={pref:?} must emit valid avcC"
            );
        }
    }

    #[test]
    fn encoded_stream_sink_streams_hardware_av1_over_enhanced_rtmp_v2_when_present() {
        let encoder = LiveVideoEncoder::open_codec(
            320,
            180,
            30,
            2_000,
            super::super::super::config::EncoderPreference::Auto,
            disc_os_ffi::h264_annexb::LiveVideoCodec::Av1,
        );
        if encoder.codec() != disc_os_ffi::h264_annexb::LiveVideoCodec::Av1 {
            return;
        }
        let mut p010 = vec![0u8; 4 * 4 * 3];
        crate::capture::bgra_to_p010(&vec![255u8; 4 * 4 * 4], 4, 4, &mut p010);
        assert_eq!(u16::from_le_bytes([p010[0], p010[1]]) >> 6, 940);

        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut c0c1 = vec![0u8; 1_537];
            s.read_exact(&mut c0c1).unwrap();
            let s1 = vec![0x24u8; 1_536];
            let mut resp = vec![3u8];
            resp.extend_from_slice(&s1);
            resp.extend_from_slice(&s1);
            s.write_all(&resp).unwrap();
            let mut c2 = vec![0u8; 1_536];
            s.read_exact(&mut c2).unwrap();

            let mut in_chunk = 128usize;
            let mut collected = Vec::new();
            loop {
                let mut b = [0u8; 1];
                if s.read_exact(&mut b).is_err() {
                    break;
                }
                let fmt = b[0] >> 6;
                let mut hdr = vec![0u8; match fmt { 0 => 11, 1 => 7, 2 => 3, _ => 0 }];
                if !hdr.is_empty() && s.read_exact(&mut hdr).is_err() {
                    break;
                }
                if fmt != 0 {
                    continue;
                }
                let len = u32::from_be_bytes([0, hdr[3], hdr[4], hdr[5]]) as usize;
                let msg_type = hdr[6];
                let mut payload = Vec::with_capacity(len);
                while payload.len() < len {
                    if !payload.is_empty() {
                        let mut cont = [0u8; 1];
                        if s.read_exact(&mut cont).is_err() {
                            break;
                        }
                    }
                    let want = (len - payload.len()).min(in_chunk);
                    let mut blk = vec![0u8; want];
                    s.read_exact(&mut blk).unwrap();
                    payload.extend_from_slice(&blk);
                }
                if msg_type == super::super::stream::RTMP_MSG_SET_CHUNK_SIZE {
                    in_chunk = u32::from_be_bytes(payload[..4].try_into().unwrap()) as usize;
                    continue;
                }
                if msg_type == super::super::stream::RTMP_MSG_COMMAND {
                    let mut reply = super::super::stream::amf0_string("_result");
                    reply.extend_from_slice(&super::super::stream::amf0_number(1.0));
                    reply.extend_from_slice(&super::super::stream::amf0_null());
                    reply.extend_from_slice(&super::super::stream::amf0_number(1.0));
                    s.write_all(
                        &super::super::stream::rtmp_chunk_message(
                            3,
                            0,
                            super::super::stream::RTMP_MSG_COMMAND,
                            0,
                            128,
                            &reply,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                    continue;
                }
                collected.push((msg_type, payload));
            }
            collected
        });

        let ep = Endpoint::parse(&format!("rtmp://127.0.0.1:{port}/live/av1test")).unwrap();
        let meta = RtmpStreamMetadata {
            width: 320,
            height: 180,
            fps: 30,
            video_bitrate_kbps: 2_000,
            audio_bitrate_kbps: 128,
            video_codec: RtmpVideoCodec::Av1,
        };
        let rtmp = RtmpStreamSink::connect_with_metadata(
            &ep,
            StreamTracks::BOTH,
            meta,
            RtmpAudioMode::AacLc,
            Duration::from_secs(5),
        )
        .unwrap();
        let mut sink = EncodedStreamSink::with_encoder(
            Box::new(rtmp),
            encoder,
            320,
            180,
            30,
            2_000,
            false,
            Arc::new(Mutex::new(None)),
        );
        assert_eq!(sink.active_codec(), disc_os_ffi::h264_annexb::LiveVideoCodec::Av1);
        let mut bgra = vec![0u8; 320 * 180 * 4];
        for idx in 0..10u64 {
            for px in bgra.chunks_exact_mut(4) {
                px[0] = (idx * 20) as u8;
                px[1] = 110;
                px[2] = 220u8.saturating_sub((idx * 12) as u8);
                px[3] = 255;
            }
            sink.write_packet(&Packet {
                kind: if idx == 0 { PacketKind::KeyFrame } else { PacketKind::DeltaFrame },
                pts_ms: idx * 33,
                bytes: bgra.clone(),
            })
            .unwrap();
        }
        sink.finish().unwrap();

        let collected = server.join().unwrap();
        let av1_seq = collected
            .iter()
            .find(|(t, p)| {
                *t == super::super::stream::RTMP_MSG_VIDEO
                    && p.len() >= 9
                    && p[0] == 0x90
                    && &p[1..5] == b"av01"
                    && p[5] == 0x81
            })
            .expect("Enhanced RTMP v2 AV1 sequence header (0x90 av01 + av1C) missing");
        assert!(av1_seq.1.len() >= 9);
        let av1_key = collected
            .iter()
            .find(|(t, p)| {
                *t == super::super::stream::RTMP_MSG_VIDEO
                    && p.len() > 8
                    && p[0] == 0x91
                    && &p[1..5] == b"av01"
            })
            .expect("Enhanced RTMP v2 AV1 coded keyframe (0x91 av01 + OBUs) missing");
        assert!(av1_key.1.len() > 16);
    }

    #[test]
    fn lookahead_aligner_eliminates_delay_and_drains_complete_tail_at_default_and_max_lookahead() {
        for lookahead_ms in [5.0_f64, 250.0_f64] {
            let mut session = session();
            let mut dsp = AudioMixDspConfig::from_registry(None);
            dsp.limiter_enabled = true;
            dsp.lookahead_ms = lookahead_ms;
            dsp.ceiling_db = -1.0;
            dsp.sync_offset_ms = 0;

            let mut state = AudioMixDspState::default();
            let mut prog_aligner = LiveAudioTimelineAligner::new(
                dsp.lookahead_frames(),
                dsp.sync_offset_ms,
                2,
                48_000,
            );
            let mut stream_aligner = LiveAudioTimelineAligner::new(
                dsp.lookahead_frames(),
                dsp.sync_offset_ms,
                2,
                48_000,
            );

            // Feed 400 ms total audio (20 blocks x 960 stereo frames = 19,200 frames)
            // with distinct markers at frame 0 (first sample) and frame 19,199 (final sample).
            let blocks = 20usize;
            let block_frames = 960usize;
            let total_frames = blocks * block_frames;
            let mut emitted_frames = Vec::<[i16; 2]>::new();
            let mut first_pts_ms = None;

            for b in 0..blocks {
                let mut samples = vec![0i16; block_frames * 2];
                for f in 0..block_frames {
                    let global = b * block_frames + f;
                    let val = if global == 0 {
                        12_000
                    } else if global == total_frames - 1 {
                        -11_000
                    } else {
                        ((global as f64 * 0.05).sin() * 4_000.0).round() as i16
                    };
                    samples[f * 2] = val;
                    samples[f * 2 + 1] = val;
                }
                let mixed = mix_scene_audio(
                    &mut session,
                    (b as u64) * 20,
                    None,
                    Some(AudioChunk {
                        sample_rate: 48_000,
                        channels: 2,
                        samples,
                    }),
                    &Default::default(),
                    &Default::default(),
                    &dsp,
                    &mut state,
                    None,
                )
                .unwrap();
                if let Some((apts, chunk)) =
                    mixed.program.and_then(|c| prog_aligner.align_chunk(c).unwrap())
                {
                    first_pts_ms.get_or_insert(apts);
                    for pair in chunk.samples.chunks_exact(2) {
                        emitted_frames.push([pair[0], pair[1]]);
                    }
                }
            }

            // Before draining, the tail (`lookahead_frames`) is still buffered.
            assert_eq!(
                emitted_frames.len(),
                total_frames - dsp.lookahead_frames(),
                "pre-drain count for {lookahead_ms} ms lookahead"
            );

            // Drain buffered tail at stop and verify zero audio loss & zero PTS shift.
            let (tail_pts, tail_chunk, _) =
                drain_audio_dsp_tail(&mut state, &dsp, &mut prog_aligner, &mut stream_aligner).unwrap()
                    .expect("lookahead tail must drain on stop");
            first_pts_ms.get_or_insert(tail_pts);
            for pair in tail_chunk.samples.chunks_exact(2) {
                emitted_frames.push([pair[0], pair[1]]);
            }

            assert_eq!(
                first_pts_ms,
                Some(0),
                "aligned audio must start at PTS 0 ms for {lookahead_ms} ms lookahead"
            );
            assert_eq!(
                emitted_frames.len(),
                total_frames,
                "drain must recover every buffered frame for {lookahead_ms} ms lookahead"
            );
            assert!(
                emitted_frames[0][0] > 10_000,
                "first impulse must land at frame 0 with zero lookahead shift, got {:?}",
                emitted_frames[0]
            );
            assert!(
                emitted_frames[total_frames - 1][0] < -9_000,
                "final tail impulse must survive drain intact, got {:?}",
                emitted_frames[total_frames - 1]
            );
        }

        // Short capture (20 ms = 960 frames) with max 250 ms lookahead (12,000 frames):
        // all 960 frames sit inside the delay line during capture and emerge cleanly at drain.
        let mut session = session();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.lookahead_ms = 250.0;
        let mut state = AudioMixDspState::default();
        let mut prog_aligner =
            LiveAudioTimelineAligner::new(dsp.lookahead_frames(), 0, 2, 48_000);
        let mut stream_aligner =
            LiveAudioTimelineAligner::new(dsp.lookahead_frames(), 0, 2, 48_000);
        let mixed = mix_scene_audio(
            &mut session,
            0,
            None,
            Some(stereo_block([9_000, -9_000], 960)),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut state,
            None,
        )
        .unwrap();
        assert!(mixed.program.and_then(|c| prog_aligner.align_chunk(c).unwrap()).is_none());
        let (tail_pts, tail_chunk, _) =
            drain_audio_dsp_tail(&mut state, &dsp, &mut prog_aligner, &mut stream_aligner).unwrap()
                .expect("short capture must emit all frames at drain");
        assert_eq!(tail_pts, 0);
        assert_eq!(tail_chunk.samples.len(), 960 * 2);
        assert!(tail_chunk.samples[0] > 8_000);
    }

    #[test]
    fn live_audio_sync_offset_shifts_positive_and_negative_with_lookahead() {
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};
        let mut reg = SettingsRegistry::new();
        reg.set_user("audio.sync_offset_ms", SettingValue::Int(50)).unwrap();
        reg.set_user("audio.lookahead_ms", SettingValue::Float(10.0)).unwrap();
        let dsp_pos = AudioMixDspConfig::from_registry(Some(&reg));
        assert_eq!(dsp_pos.sync_offset_ms, 50);

        // Positive +50 ms offset delays impulse by exactly 2,400 frames despite 10 ms lookahead.
        let mut session = session();
        let mut state = AudioMixDspState::default();
        let mut aligner = LiveAudioTimelineAligner::new(
            dsp_pos.lookahead_frames(),
            dsp_pos.sync_offset_ms,
            2,
            48_000,
        );
        let mut stream_aligner = LiveAudioTimelineAligner::new(
            dsp_pos.lookahead_frames(),
            dsp_pos.sync_offset_ms,
            2,
            48_000,
        );
        let mut input = vec![0i16; 4_800 * 2];
        input[0] = 10_000;
        input[1] = 10_000;
        let mixed = mix_scene_audio(
            &mut session,
            0,
            None,
            Some(AudioChunk {
                sample_rate: 48_000,
                channels: 2,
                samples: input,
            }),
            &Default::default(),
            &Default::default(),
            &dsp_pos,
            &mut state,
            None,
        )
        .unwrap();
        let mut out = Vec::<[i16; 2]>::new();
        if let Some((_, c)) = mixed.program.and_then(|c| aligner.align_chunk(c).unwrap()) {
            out.extend(c.samples.chunks_exact(2).map(|p| [p[0], p[1]]));
        }
        if let Some((_, c, _)) =
            drain_audio_dsp_tail(&mut state, &dsp_pos, &mut aligner, &mut stream_aligner).unwrap()
        {
            out.extend(c.samples.chunks_exact(2).map(|p| [p[0], p[1]]));
        }
        assert_eq!(out[2_399], [0, 0]);
        assert!(out[2_400][0] > 9_000, "impulse must land at +50 ms (frame 2400), got {:?}", out[2_400]);

        // Negative -50 ms offset advances audio by dropping first 2,400 frames.
        let mut dsp_neg = dsp_pos.clone();
        dsp_neg.sync_offset_ms = -50;
        let mut state_neg = AudioMixDspState::default();
        let mut aligner_neg = LiveAudioTimelineAligner::new(
            dsp_neg.lookahead_frames(),
            dsp_neg.sync_offset_ms,
            2,
            48_000,
        );
        let mut stream_neg = LiveAudioTimelineAligner::new(
            dsp_neg.lookahead_frames(),
            dsp_neg.sync_offset_ms,
            2,
            48_000,
        );
        let mut input_neg = vec![0i16; 4_800 * 2];
        input_neg[2_400 * 2] = 10_000;
        input_neg[2_400 * 2 + 1] = 10_000;
        let mixed_neg = mix_scene_audio(
            &mut session,
            0,
            None,
            Some(AudioChunk {
                sample_rate: 48_000,
                channels: 2,
                samples: input_neg,
            }),
            &Default::default(),
            &Default::default(),
            &dsp_neg,
            &mut state_neg,
            None,
        )
        .unwrap();
        let mut out_neg = Vec::<[i16; 2]>::new();
        if let Some((_, c)) = mixed_neg.program.and_then(|c| aligner_neg.align_chunk(c).unwrap()) {
            out_neg.extend(c.samples.chunks_exact(2).map(|p| [p[0], p[1]]));
        }
        if let Some((_, c, _)) =
            drain_audio_dsp_tail(&mut state_neg, &dsp_neg, &mut aligner_neg, &mut stream_neg).unwrap()
        {
            out_neg.extend(c.samples.chunks_exact(2).map(|p| [p[0], p[1]]));
        }
        assert!(
            out_neg[0][0] > 9_000,
            "negative -50 ms offset must advance frame 2400 to frame 0, got {:?}",
            out_neg[0]
        );
    }

    #[test]
    fn audio_filter_rack_supports_8ch_noise_suppression_expander_per_stage_and_6_tracks() {
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};
        let mut reg = SettingsRegistry::new();
        reg.set_user("audio.channels", SettingValue::Text("surround_7_1".into()))
            .unwrap();
        reg.set_user("audio.noise_suppression_enabled", SettingValue::Bool(true))
            .unwrap();
        reg.set_user("audio.noise_suppression_method", SettingValue::Text("adaptive".into()))
            .unwrap();
        reg.set_user("audio.noise_suppression_level_db", SettingValue::Float(-30.0))
            .unwrap();
        reg.set_user("audio.expander_enabled", SettingValue::Bool(true))
            .unwrap();
        reg.set_user("audio.expander_threshold_db", SettingValue::Float(-24.0))
            .unwrap();
        reg.set_user("audio.expander_ratio", SettingValue::Float(4.0))
            .unwrap();
        reg.set_user("audio.noise_gate_attack_ms", SettingValue::Float(12.0))
            .unwrap();
        reg.set_user("audio.noise_gate_hold_ms", SettingValue::Float(120.0))
            .unwrap();
        reg.set_user("audio.noise_gate_release_ms", SettingValue::Float(180.0))
            .unwrap();
        reg.set_user("audio.compressor_attack_ms", SettingValue::Float(8.0))
            .unwrap();
        reg.set_user("audio.compressor_release_ms", SettingValue::Float(90.0))
            .unwrap();
        reg.set_user("output.record_audio_tracks", SettingValue::Text("1,2,3,4,5,6".into()))
            .unwrap();

        let dsp = AudioMixDspConfig::from_registry(Some(&reg));
        assert_eq!(dsp.channel_count, 8);
        assert_eq!(dsp.effective_gate_attack_ms(), 12.0);
        assert_eq!(dsp.effective_gate_release_ms(), 180.0);
        assert_eq!(dsp.noise_gate_hold_ms, 120.0);
        assert_eq!(dsp.effective_compressor_attack_ms(), 8.0);
        assert_eq!(dsp.effective_compressor_release_ms(), 90.0);

        let mut session = session();
        let mut state = AudioMixDspState::default();
        // Low-level room hiss (-38 dBFS ~ 400 amplitude) in 8-channel surround must be attenuated
        // by noise suppression + downward expander relative to dry input.
        let mut quiet_8ch = vec![0i16; 960 * 8];
        for f in 0..960usize {
            let hiss = (((f * 7919) % 800) as i16) - 400;
            for c in 0..8 {
                quiet_8ch[f * 8 + c] = hiss;
            }
        }
        let mut last_out = None;
        for blk in 0..6u64 {
            let mixed = mix_scene_audio(
                &mut session,
                blk * 20,
                Some(AudioChunk {
                    sample_rate: 48_000,
                    channels: 8,
                    samples: quiet_8ch.clone(),
                }),
                Some(stereo_block([200, -200], 960)),
                &Default::default(),
                &Default::default(),
                &dsp,
                &mut state,
                None,
            )
            .unwrap();
            assert_eq!(mixed.program.as_ref().unwrap().channels, 8);
            assert!(mixed.recorded_tracks.contains_key(&1));
            assert!(mixed.recorded_tracks.contains_key(&2));
            assert!(mixed.recorded_tracks.contains_key(&3));
            last_out = mixed.program;
        }
        let rms_out = (last_out
            .unwrap()
            .samples
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / (960.0 * 8.0))
            .sqrt();
        assert!(
            rms_out < 120.0,
            "noise suppression + expander must strongly attenuate quiet hiss, got rms={rms_out:.1}"
        );
    }

    #[test]
    fn parametric_eq_shapes_frequency_response_accurately_with_band_type_freq_gain_and_q() {
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};
        let measure_gain_db = |reg: &SettingsRegistry, freq_hz: f64| -> f64 {
            let dsp = AudioMixDspConfig::from_registry(Some(reg));
            let mut st = AudioMixDspState::default();
            let total_frames = 9_600usize; // 200 ms at 48 kHz for clean steady-state response
            let amp = 4_000.0f64;
            let mut buf = vec![0.0f64; total_frames * 2];
            for f in 0..total_frames {
                let v = (2.0 * std::f64::consts::PI * freq_hz * f as f64 / 48_000.0).sin() * amp;
                buf[f * 2] = v;
                buf[f * 2 + 1] = v;
            }
            apply_parametric_eq(&mut buf, 2, 48_000.0, &dsp.eq_bands, &mut st.eq_state);
            // Measure RMS over second half (steady state)
            let start = total_frames / 2;
            let mut sum_sq = 0.0f64;
            for f in start..total_frames {
                let s = buf[f * 2];
                sum_sq += s * s;
            }
            let out_rms = (sum_sq / (total_frames - start) as f64).sqrt();
            let in_rms = amp / std::f64::consts::SQRT_2;
            20.0 * (out_rms / in_rms).max(1e-6).log10()
        };

        let mut reg = SettingsRegistry::new();
        reg.set_user("audio.eq_enabled", SettingValue::Bool(true)).unwrap();
        // Band 1: 150 Hz high-pass (Q=0.707)
        reg.set_user("audio.eq_band_1_type", SettingValue::Text("high_pass".into())).unwrap();
        reg.set_user("audio.eq_band_1_freq_hz", SettingValue::Float(150.0)).unwrap();
        reg.set_user("audio.eq_band_1_q", SettingValue::Float(0.707)).unwrap();
        // Band 2: Off
        reg.set_user("audio.eq_band_2_type", SettingValue::Text("off".into())).unwrap();
        // Band 3: +10 dB narrow peaking bell at 1000 Hz (Q=4.0)
        reg.set_user("audio.eq_band_3_type", SettingValue::Text("peaking".into())).unwrap();
        reg.set_user("audio.eq_band_3_freq_hz", SettingValue::Float(1000.0)).unwrap();
        reg.set_user("audio.eq_band_3_gain_db", SettingValue::Float(10.0)).unwrap();
        reg.set_user("audio.eq_band_3_q", SettingValue::Float(4.0)).unwrap();
        // Band 4: -8 dB high-shelf at 4500 Hz (Q=0.707)
        reg.set_user("audio.eq_band_4_type", SettingValue::Text("high_shelf".into())).unwrap();
        reg.set_user("audio.eq_band_4_freq_hz", SettingValue::Float(4500.0)).unwrap();
        reg.set_user("audio.eq_band_4_gain_db", SettingValue::Float(-8.0)).unwrap();
        reg.set_user("audio.eq_band_4_q", SettingValue::Float(0.707)).unwrap();

        let g_40 = measure_gain_db(&reg, 40.0);
        let g_400 = measure_gain_db(&reg, 400.0);
        let g_1000 = measure_gain_db(&reg, 1000.0);
        let g_10000 = measure_gain_db(&reg, 10000.0);

        assert!(g_40 < -18.0, "150 Hz 2nd-order HPF must attenuate 40 Hz >18 dB, got {g_40:.2} dB");
        assert!(g_400.abs() < 1.5, "400 Hz passband away from narrow Q=4 1kHz bell must stay near 0 dB, got {g_400:.2} dB");
        assert!((8.5..=11.5).contains(&g_1000), "+10 dB peaking at 1 kHz must boost ~+10 dB, got {g_1000:.2} dB");
        assert!((-9.5..=-6.5).contains(&g_10000), "-8 dB high-shelf at 4.5 kHz must cut 10 kHz ~-8 dB, got {g_10000:.2} dB");
    }

    #[test]
    fn audio_dereverberation_follows_the_live_source_without_muting_the_desktop() {
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};
        let _guard = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("room-source");
        let mut reg = SettingsRegistry::new();
        reg.set_user("audio.limiter_enabled", SettingValue::Bool(false)).unwrap();
        reg.set_user("output.record_audio_tracks", SettingValue::Text("1,2,3".into())).unwrap();
        reg.set_user("audio.source_filters_json", SettingValue::Text(
            r#"{"track:2":{"gain_db":-6},"desktop":{"invert_polarity":true}}"#.into(),
        )).unwrap();
        crate::engine_cli::save_studio_settings(&reg).unwrap();
        let dsp = AudioMixDspConfig::try_from_registry(Some(&reg)).unwrap();
        crate::dereverberation::register(&dsp.dereverberation);
        let result = crate::engine_cli::operation("audio_dereverberation",
            r#"{"action":"live","source_id":"mic","strength":1,"workers":2}"#).unwrap();
        assert_eq!(result["active_sessions"], 1);
        let saved = crate::engine_cli::runtime_settings().unwrap();
        let reopened = AudioMixDspConfig::try_from_registry(Some(&saved)).unwrap();
        assert_eq!(reopened.source_filters["track:2"].gain_db, -6.0);
        assert_eq!(reopened.dereverberation.lock().unwrap()["mic"].strength, 1.0);
        let mut session = session();
        let mut state = AudioMixDspState::default();
        let mut before = 0.0;
        let mut after = 0.0;
        for block in 0..22 {
            let samples: Vec<_> = (0..960).flat_map(|i| {
                let t = (block * 960 + i) as f64 / 48000.0;
                let x = (18000.0 * (t * 500.0 * std::f64::consts::TAU).sin()
                    * 10.0_f64.powf(-5.0 * (t - 0.08).max(0.0))).round() as i16;
                [x,x]
            }).collect();
            let chunk = |samples| AudioChunk {sample_rate: 48000, channels: 2, samples};
            let mixed = mix_scene_audio(&mut session, (block+1)*20,
                Some(chunk(vec![1200;1920])), Some(chunk(samples.clone())),
                &Default::default(), &Default::default(), &dsp, &mut state, None).unwrap();
            assert_eq!(mixed.isolated_desktop.unwrap().samples, vec![-1200;1920]);
            let mic = mixed.isolated_mic.unwrap();
            assert_eq!(mic.samples.len(),samples.len());
            if block == 0 {
                // Every sample in the first packet falls within the early
                // interval. Compare both interleaved channels at the track gain.
                let gain = 10.0_f64.powf(-6.0 / 20.0);
                for (&input, &actual) in samples.iter().zip(&mic.samples) {
                    let expected = f64::from(input) * gain;
                    assert!((f64::from(actual) - expected).abs() < 1.0, "{actual} vs {expected}");
                }
            }
            if block >= 8 {
                before += samples.iter().map(|&x| (0.501 * f64::from(x)).powi(2)).sum::<f64>();
                after += mic.samples.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
            }
        }
        assert!(before > 0.0 && after < 0.35 * before, "{after} / {before}");
        crate::engine_cli::operation("audio_dereverberation",
            r#"{"action":"disable","source_id":"mic"}"#).unwrap();
        assert!(dsp.dereverberation.lock().unwrap().is_empty());
    }

    #[test]
    fn per_source_filter_chains_apply_independently_to_desktop_and_mic_in_8ch_mix() {
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};
        let mut reg = SettingsRegistry::new();
        reg.set_user("audio.channels", SettingValue::Text("surround_7_1".into())).unwrap();
        reg.set_user("audio.limiter_enabled", SettingValue::Bool(false)).unwrap();
        reg.set_user("output.record_audio_tracks", SettingValue::Text("1,2,3".into())).unwrap();
        let filters_json = serde_json::json!({
            "desktop": {
                "gain_db": -6.0,
                "invert_polarity": true
            },
            "mic": {
                "gain_db": 6.0,
                "eq_enabled": true,
                "eq_bands": [
                    { "enabled": true, "filter_type": "high_pass", "freq_hz": 200.0, "gain_db": 0.0, "q": 0.707 }
                ]
            }
        })
        .to_string();
        reg.set_user("audio.source_filters_json", SettingValue::Text(filters_json)).unwrap();

        let dsp = AudioMixDspConfig::from_registry(Some(&reg));
        assert_eq!(dsp.channel_count, 8);
        assert!(dsp.source_filters.contains_key("desktop"));
        assert!(dsp.source_filters.contains_key("mic"));

        // Feed discrete 8-channel desktop chunk where each channel carries a distinct positive amplitude
        // (1000, 2000, ..., 8000) and stereo mic with 1 kHz tone.
        let frames = 960usize;
        let mut desktop_8ch = Vec::with_capacity(frames * 8);
        for _ in 0..frames {
            for c in 0..8 {
                desktop_8ch.push(((c + 1) * 1000) as i16);
            }
        }
        let mut mic_stereo = Vec::with_capacity(frames * 2);
        for f in 0..frames {
            let s = ((2.0 * std::f64::consts::PI * 1000.0 * f as f64 / 48_000.0).sin() * 2000.0).round() as i16;
            mic_stereo.push(s);
            mic_stereo.push(s);
        }

        let mut session = session();
        let mut state = AudioMixDspState::default();
        let mixed = mix_scene_audio(
            &mut session,
            0,
            Some(AudioChunk { sample_rate: 48_000, channels: 8, samples: desktop_8ch }),
            Some(AudioChunk { sample_rate: 48_000, channels: 2, samples: mic_stereo }),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut state,
            None,
        )
        .unwrap();

        // Isolated desktop stem (Track 3): all 8 channels must be distinct, polarity-inverted, and ~-6 dB (~0.501x)!
        let desk = mixed.isolated_desktop.expect("isolated desktop stem");
        assert_eq!(desk.channels, 8);
        for c in 0..8 {
            let expected = -((c + 1) as f64 * 1000.0 * 10.0_f64.powf(-6.0 / 20.0));
            let actual = f64::from(desk.samples[100 * 8 + c]);
            assert!(
                (actual - expected).abs() < 4.0,
                "desktop ch {c} must preserve discrete channel with -6 dB + polarity invert: expected {expected:.1}, got {actual:.1}"
            );
        }

        // Isolated mic stem (Track 2): +6 dB (~2.0x) on 1 kHz tone -> peak near 4000, NOT inverted/attenuated like desktop!
        let mic = mixed.isolated_mic.expect("isolated mic stem");
        let mic_peak = mic.samples.iter().map(|&s| s.abs()).max().unwrap_or(0);
        assert!(
            mic_peak > 3_500 && mic_peak < 4_500,
            "mic filter chain (+6 dB + 200 Hz HPF) must boost 1 kHz tone to ~4000 peak independently of desktop, got {mic_peak}"
        );
    }

    // -- capture-live-loudness: the per-source filter chain stage ----------

    /// A continuous 1 kHz stereo tone chunk at the given frame offset.
    fn loudness_tone_chunk(offset_frames: usize, frames: usize, amplitude: f64) -> AudioChunk {
        AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: (0..frames * 2)
                .map(|n| {
                    let frame = offset_frames + n / 2;
                    (2.0 * std::f64::consts::PI * 1000.0 * frame as f64 / 48_000.0)
                        .sin()
                        * amplitude
                        * 32768.0
                })
                .map(|v| v as i16)
                .collect(),
        }
    }

    #[test]
    fn live_loudness_recording_clock_keeps_quantized_frames_across_cuts() {
        use crate::container_recording::{ContainerEncodeOptions, ContainerMediaSink, RecordingContainer};
        let path = std::env::temp_dir().join(format!("capture-cuts-{}.mp4", std::process::id()));
        let options = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4, 64, 64, (30, 1), 512, None,
        );
        let mut sink = ContainerMediaSink::create(&path, options).unwrap();
        let pixels = vec![64; 64 * 64 * 4];
        for pts in [0, 33, 66, 330, 363, 396] {
            if pts == 330 {
                sink.interrupt_capture_picture();
            }
            sink.push_capture_picture(&pixels, pts).unwrap();
        }
        sink.flush_capture_picture().unwrap();
        sink.finish().unwrap();
        let tracks = disc_library::media_pipeline::mp4::read_tracks(&path).unwrap();
        let video = tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(video.sizes.len(), 6);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn live_loudness_recording_clock_holds_gaps_and_excludes_pauses() {
        use crate::container_recording::{ContainerEncodeOptions, ContainerMediaSink, RecordingContainer};
        for cfr in [true, false] {
            let path = std::env::temp_dir().join(format!(
                "capture-clock-{}-{cfr}.mp4", std::process::id()
            ));
            let mut options = ContainerEncodeOptions::basic_default(
                RecordingContainer::Mp4, 64, 64, (25, 1), 512, None,
            );
            options.cfr = cfr;
            let mut sink = ContainerMediaSink::create(&path, options).unwrap();
            let pixels = vec![64; 64 * 64 * 4];
            sink.push_capture_picture(&pixels, 0).unwrap();
            sink.push_capture_picture(&pixels, 400).unwrap();
            sink.interrupt_capture_picture();
            sink.push_capture_picture(&pixels, 3440).unwrap();
            sink.push_capture_picture(&pixels, 3960).unwrap();
            sink.flush_capture_picture().unwrap();
            sink.finish().unwrap();
            let tracks = disc_library::media_pipeline::mp4::read_tracks(&path).unwrap();
            let video = tracks.iter().find(|t| t.is_video()).unwrap();
            assert_eq!(video.sizes.len(), if cfr { 25 } else { 4 });
            assert_eq!(video.duration_ticks, u64::from(video.timescale));
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn application_loudness_reaches_recording_and_stream_before_routing() {
        use disc_library::studio_audio_mixer::{application_inputs, Block};
        let inputs = application_inputs(r#"[{"label":"Player","executable":"player"}]"#).unwrap();
        let mut desk = application_audio::ApplicationDesk::new(&inputs, false, 1, None).unwrap();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.source_filters.insert(
            "track:3".into(),
            SourceFilterChainConfig {
                loudness_enabled: true,
                loudness_response_ms: 0.0,
                ..Default::default()
            },
        );
        let mut state = AudioMixDspState::default();
        let stereo = loudness_tone_chunk(0, 38400, 0.05);
        let mut block = Block::new(
            2,
            stereo
                .samples
                .into_iter()
                .map(|v| v as f32 / 32768.0)
                .collect(),
        )
        .unwrap();
        let reading = filter_application_loudness(3, "Player", &mut block, &dsp, &mut state)
            .unwrap()
            .unwrap();
        assert!((reading.output_lufs.unwrap() + 23.0).abs() < 0.2);
        let frame = desk
            .mix(&[block], &Default::default(), &Default::default())
            .unwrap();
        assert_eq!(frame.program.samples(), frame.stream.samples());
        assert_eq!(frame.program.frames(), 38400);
        assert!(frame.program.peak() > 0.06);
    }

    #[test]
    fn application_limiter_holds_ceiling_when_loudness_is_bypassed() {
        use disc_library::studio_audio_mixer::{application_inputs, Block};
        let inputs = application_inputs(r#"[{"label":"Player","executable":"player"}]"#).unwrap();
        let mut desk = application_audio::ApplicationDesk::new(&inputs, false, 1, None).unwrap();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.source_filters.insert(
            "track:3".into(),
            SourceFilterChainConfig {
                limiter_enabled: true,
                limiter_ceiling_db: -6.0,
                loudness_enabled: true,
                loudness_bypass: true,
                loudness_response_ms: 0.0,
                ..Default::default()
            },
        );
        let mut state = AudioMixDspState::default();
        // 0.9 full-scale stereo tone (~ -0.9 dBFS) exceeds the -6 dB limiter ceiling.
        let stereo = loudness_tone_chunk(0, 38400, 0.9);
        let mut block = Block::new(
            2,
            stereo
                .samples
                .into_iter()
                .map(|v| v as f32 / 32768.0)
                .collect(),
        )
        .unwrap();
        assert!(
            block.peak() > 0.85,
            "input block must exceed the -6 dB ceiling"
        );

        let reading = filter_application_loudness(3, "Player", &mut block, &dsp, &mut state)
            .unwrap()
            .expect("bypassed loudness still produces meter readings");
        assert!(reading.bypass);
        assert!(reading.input_lufs.is_some());
        assert_eq!(
            reading.input_lufs, reading.output_lufs,
            "loudness stage remains bypassed while metering the limited signal"
        );

        let ceiling_lin = 10.0_f64.powf(-6.0 / 20.0);
        // IEEE 754 binary32 conversion from f64 rounds by at most f32::EPSILON.
        let ceiling_tol = f64::from(f32::EPSILON);
        let peak_db = 20.0 * f64::from(block.peak()).log10();
        assert!(
            f64::from(block.peak()) <= ceiling_lin + ceiling_tol,
            "per-source limiter must hold peaks under -6 dB even with loudness bypass, got {peak_db:.3} dBFS"
        );

        let frame = desk
            .mix(&[block], &Default::default(), &Default::default())
            .unwrap();
        assert_eq!(frame.program.samples(), frame.stream.samples());
        assert!(
            f64::from(frame.program.peak()) <= ceiling_lin + ceiling_tol,
            "routed program bus must stay under the -6 dB limiter ceiling, got {:.3} dBFS",
            20.0 * f64::from(frame.program.peak()).log10()
        );

        // Turning loudness off while keeping the per-source limiter enabled
        // clears loudness state and still limits the application block.
        dsp.source_filters
            .get_mut("track:3")
            .unwrap()
            .loudness_enabled = false;
        let stereo_hot = loudness_tone_chunk(38400, 19200, 0.9);
        let mut limiter_only = Block::new(
            2,
            stereo_hot
                .samples
                .into_iter()
                .map(|v| v as f32 / 32768.0)
                .collect(),
        )
        .unwrap();
        let reading =
            filter_application_loudness(3, "Player", &mut limiter_only, &dsp, &mut state).unwrap();
        assert!(
            reading.is_none(),
            "disabled loudness emits no meter reading"
        );
        assert!(
            state.source_states["application:3"].loudness.is_none(),
            "disabling loudness releases its state"
        );
        assert!(
            f64::from(limiter_only.peak()) <= ceiling_lin + ceiling_tol,
            "limiter-only application source must stay under -6 dB, got {:.3} dBFS",
            20.0 * f64::from(limiter_only.peak()).log10()
        );

        // Regular per-source filter chains also hold the limiter ceiling when
        // loudness is bypassed.
        let mut chain_cfg = SourceFilterChainConfig {
            limiter_enabled: true,
            limiter_ceiling_db: -6.0,
            loudness_enabled: true,
            loudness_bypass: true,
            loudness_response_ms: 0.0,
            ..Default::default()
        };
        let mut chain_state = SourceFilterChainState::default();
        let out = apply_source_filter_chain(
            loudness_tone_chunk(0, 19200, 0.9),
            &chain_cfg,
            &mut chain_state,
            None,
        )
        .unwrap();
        let chain_peak = out
            .samples
            .iter()
            .map(|&s| f64::from(s.abs()) / 32768.0)
            .fold(0.0f64, f64::max);
        assert!(
            chain_peak <= ceiling_lin + 1.0 / 32768.0,
            "regular source limiter must hold under -6 dB when loudness is bypassed, got {:.3} dBFS",
            20.0 * chain_peak.log10()
        );
        assert_eq!(
            chain_state.loudness_reading.input_lufs,
            chain_state.loudness_reading.output_lufs
        );
        chain_cfg.limiter_enabled = false;
        let _ = apply_source_filter_chain(
            loudness_tone_chunk(19200, 19200, 0.05),
            &chain_cfg,
            &mut chain_state,
            None,
        )
        .unwrap();
        assert_eq!(chain_state.limiter_gain_db, 0.0);
    }

    #[test]
    fn source_filter_chain_reloads_room_processing_and_loudness_together() {
        let mut dsp = AudioMixDspConfig::try_from_registry(None).unwrap();
        let desk = dsp.dereverberation.clone();
        let update = parse_source_filters(
            r#"{"mic":{"dereverberation":{"strength":1}},"track:2":{"loudness_enabled":true}}"#,
        )
        .unwrap();
        dsp.apply_source_filters(&update);
        assert!(crate::dereverberation::source_settings(&desk, &["mic"]).is_some());

        let mut state = AudioMixDspState::default();
        let mut session = session();
        // One BS.1770 block at 48 kHz supplies 19,200 frames to the mic bus.
        let mixed = mix_scene_audio(
            &mut session,
            400,
            None,
            Some(loudness_tone_chunk(0, 19_200, 0.05)),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut state,
            None,
        )
        .unwrap();
        assert!(mixed.loudness[&2].input_lufs.is_some());
        assert!(state.source_states["mic"].dereverberation.is_some());
        dsp.apply_source_filters(&parse_source_filters("{}").unwrap());
        assert!(desk.lock().unwrap().is_empty());
        assert!(dsp.source_filters.is_empty());
    }

    #[test]
    fn source_filter_chain_loudness_normalizes_and_reports_meters() {
        let mut cfg = SourceFilterChainConfig::default();
        cfg.loudness_enabled = true;
        cfg.loudness_target_lufs = -23.0;
        cfg.loudness_ceiling_dbtp = -1.0;
        cfg.loudness_response_ms = 0.0;
        let mut state = SourceFilterChainState::default();

        // Two momentary blocks (400 ms each) at 200 ms per chunk: the first
        // block measures at unity gain, the second runs the normalized gain.
        let frames = 9600usize;
        let mut first_peak = 0i16;
        let mut last_peak = 0i16;
        for i in 0..4 {
            let out = apply_source_filter_chain(
                loudness_tone_chunk(i * frames, frames, 0.05),
                &cfg,
                &mut state,
                None,
            )
            .unwrap();
            assert_eq!(
                out.samples.len(),
                frames * 2,
                "the sample count is preserved"
            );
            assert_eq!(out.channels, 2, "the channel layout is preserved");
            let peak = out.samples.iter().map(|&s| s.abs()).max().unwrap_or(0);
            if i == 0 {
                first_peak = peak;
            }
            last_peak = peak;
        }
        assert!(
            last_peak > first_peak * 6 / 5,
            "the second block must run louder than the first: {last_peak} vs {first_peak}"
        );

        let reading = state.loudness_reading;
        let input = reading.input_lufs.expect("input loudness reported");
        let output = reading.output_lufs.expect("output loudness reported");
        assert!(input < -25.0, "the tone should start quiet, got {input}");
        assert!(
            (output - (-23.0)).abs() < 1.0,
            "output {output} should hold the -23 LUFS target"
        );
        assert!(
            reading.input_peak_dbtp.is_some(),
            "the input peak is reported"
        );
        assert!(
            reading.output_peak_dbtp.is_some(),
            "the output peak is reported"
        );

        // The runtime settings reach the filter, and the state's reading is
        // the reading the filter last produced.
        let normalizer = state.loudness.as_ref().expect("the filter runs");
        assert!(!normalizer.settings().bypass);
        assert!((normalizer.settings().target_lufs - (-23.0)).abs() < 1e-9);
        assert_eq!(normalizer.readings(), reading);
    }

    #[test]
    fn source_filter_chain_loudness_bypass_leaves_audio_untouched() {
        let mut cfg = SourceFilterChainConfig::default();
        cfg.loudness_enabled = true;
        cfg.loudness_bypass = true;
        cfg.loudness_response_ms = 0.0;
        let mut state = SourceFilterChainState::default();
        let mut chunk = loudness_tone_chunk(0, 19200, 0.2);
        chunk.samples[..2].copy_from_slice(&[i16::MIN, i16::MAX]);
        let original = chunk.samples.clone();
        let out = apply_source_filter_chain(chunk, &cfg, &mut state, None).unwrap();
        assert_eq!(out.samples, original);
        let reading = state.loudness_reading;
        assert!(
            reading.input_lufs.is_some(),
            "the meters keep reading under bypass"
        );
        assert_eq!(
            reading.input_lufs, reading.output_lufs,
            "a bypassed output reads as its input"
        );
    }

    #[test]
    fn source_filter_chain_measures_advanced_positions_after_object_rendering() {
        use disc_library::audio_restoration::LoudnessChannelPosition;
        let mut cfg = SourceFilterChainConfig::default();
        cfg.loudness_enabled = true;
        cfg.loudness_bypass = true;
        cfg.loudness_channel_positions = Some(vec![
            LoudnessChannelPosition {
                azimuth_degrees: -30.0,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            },
            LoudnessChannelPosition {
                azimuth_degrees: 30.0,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            },
            LoudnessChannelPosition {
                azimuth_degrees: 0.0,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            },
            LoudnessChannelPosition {
                azimuth_degrees: 0.0,
                elevation_degrees: 0.0,
                low_frequency_effect: true,
            },
            LoudnessChannelPosition {
                azimuth_degrees: -90.0,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            },
            LoudnessChannelPosition {
                azimuth_degrees: 90.0,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            },
            LoudnessChannelPosition {
                azimuth_degrees: -150.0,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            },
            LoudnessChannelPosition {
                azimuth_degrees: 150.0,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            },
            LoudnessChannelPosition {
                azimuth_degrees: -45.0,
                elevation_degrees: 45.0,
                low_frequency_effect: false,
            },
        ]);
        cfg.loudness_render_context = Some(crate::planner::LiveLoudnessRenderContext {
            loudspeaker_configuration: "custom 9-channel layout".into(),
            rendering_algorithm: "product render path".into(),
        });
        let mut state = SourceFilterChainState::default();
        let channels = 9usize;
        let frames = 19_200usize;
        let samples = (0..frames * channels)
            .map(|index| {
                let frame = index / channels;
                let phase = 2.0 * std::f64::consts::PI * 1000.0 * frame as f64 / 48_000.0;
                (0.05 * phase.sin() * 32768.0).round() as i16
            })
            .collect();
        let input = AudioChunk {
            sample_rate: 48_000,
            channels: channels as u16,
            samples,
        };
        let before = input.samples.clone();
        let output = apply_source_filter_chain(input, &cfg, &mut state, None).unwrap();
        assert_eq!(output.channels as usize, channels);
        assert_eq!(output.samples, before, "bypass preserves rendered PCM");
        assert_eq!(
            state.loudness_reading.render_context, cfg.loudness_render_context,
            "Annex 4 render metadata reaches the live meter"
        );
        assert!(state.loudness_reading.input_lufs.is_some());
    }

    #[test]
    fn source_filter_chain_refuses_advanced_channels_without_positions() {
        let mut cfg = SourceFilterChainConfig::default();
        cfg.loudness_enabled = true;
        let mut state = SourceFilterChainState::default();
        let chunk = AudioChunk {
            sample_rate: 48_000,
            channels: 9,
            samples: vec![0; 19_200 * 9],
        };
        let error = apply_source_filter_chain(chunk, &cfg, &mut state, None)
            .expect_err("an advanced layout without positions is a current input error");
        assert!(error.contains("BS.1770-6 Annex 3"), "{error}");
        assert!(
            state.loudness.is_none(),
            "the invalid source state is local"
        );
    }

    #[test]
    fn source_filter_chain_loudness_ceiling_bounds_the_output() {
        let mut cfg = SourceFilterChainConfig::default();
        cfg.loudness_enabled = true;
        cfg.loudness_target_lufs = 10.0;
        cfg.loudness_ceiling_dbtp = -6.0;
        cfg.loudness_response_ms = 0.0;
        let mut state = SourceFilterChainState::default();
        // The first block measures at unity gain; the second runs the boosted
        // gain, which the ceiling must hold under its limit.
        let _ =
            apply_source_filter_chain(loudness_tone_chunk(0, 19200, 0.1), &cfg, &mut state, None)
                .unwrap();
        let out = apply_source_filter_chain(
            loudness_tone_chunk(19200, 19200, 0.1),
            &cfg,
            &mut state,
            None,
        )
        .unwrap();
        let peak = out
            .samples
            .iter()
            .map(|&s| f64::from(s.abs()))
            .fold(0.0f64, f64::max);
        let peak_dbtp = 20.0 * (peak / 32768.0).log10();
        assert!(
            peak_dbtp <= -5.5,
            "the chain's output must hold under the -6 dBTP ceiling, got {peak_dbtp}"
        );
    }

    #[test]
    fn source_filter_chain_loudness_disabled_clears_the_filter_state() {
        let mut cfg = SourceFilterChainConfig::default();
        cfg.loudness_enabled = true;
        cfg.loudness_response_ms = 0.0;
        let mut state = SourceFilterChainState::default();
        let chunk = || AudioChunk {
            sample_rate: 48_000,
            channels: 1,
            samples: vec![1000i16; 19200],
        };
        let _ = apply_source_filter_chain(chunk(), &cfg, &mut state, None).unwrap();
        assert!(
            state.loudness.is_some(),
            "the filter exists while the source runs it"
        );
        cfg.loudness_enabled = false;
        let _ = apply_source_filter_chain(chunk(), &cfg, &mut state, None).unwrap();
        assert!(
            state.loudness.is_none(),
            "disabling the filter releases its state"
        );
        assert!(state.loudness_reading.input_lufs.is_none());
        assert!(state.loudness_reading.output_lufs.is_none());
    }

    #[test]
    fn source_filter_chain_rejects_partial_pcm_frames_and_keeps_valid_state() {
        let mut cfg = SourceFilterChainConfig::default();
        cfg.loudness_enabled = true;
        cfg.loudness_response_ms = 0.0;
        let mut state = SourceFilterChainState::default();

        let _ =
            apply_source_filter_chain(loudness_tone_chunk(0, 19_200, 0.05), &cfg, &mut state, None)
                .unwrap();
        let before = state.loudness_reading.clone();
        assert!(before.input_lufs.is_some());

        for bad_samples in [vec![100i16, 200, 300], vec![100i16]] {
            let malformed = AudioChunk {
                sample_rate: 48_000,
                channels: 2,
                samples: bad_samples,
            };
            let err = apply_source_filter_chain(malformed, &cfg, &mut state, None)
                .expect_err("partial stereo PCM frame must fail with a scoped error");
            assert!(err.contains("whole frames"), "{err}");
            assert_eq!(
                state.loudness_reading, before,
                "rejected partial frame must leave existing loudness state intact"
            );
        }

        // Subsequent valid audio continues normalizing without reset.
        let _ = apply_source_filter_chain(
            loudness_tone_chunk(19_200, 4_800, 0.05),
            &cfg,
            &mut state,
            None,
        )
        .unwrap();
        assert!(state.loudness_reading.output_lufs.is_some());
    }

    #[test]
    fn source_filter_chain_reports_ungated_sliding_momentary_loudness() {
        let mut cfg = SourceFilterChainConfig::default();
        cfg.loudness_enabled = true;
        cfg.loudness_bypass = true;
        cfg.loudness_response_ms = 0.0;
        let mut state = SourceFilterChainState::default();

        // A 1 kHz stereo tone at 3 PCM16 codes (~ -81 LUFS) sits well below
        // the -70 LUFS integrated gate and must still read on the ungated
        // EBU Tech 3341 momentary meter.
        let quiet_amp = 3.0 / 32768.0;
        let _ = apply_source_filter_chain(
            loudness_tone_chunk(0, 19_200, quiet_amp),
            &cfg,
            &mut state,
            None,
        )
        .unwrap();
        let quiet_in = state
            .loudness_reading
            .input_lufs
            .expect("sub--70 LUFS stereo tone must report on momentary meter");
        assert!(
            quiet_in < -70.0 && quiet_in.is_finite(),
            "expected finite sub--70 LUFS reading, got {quiet_in}"
        );
        assert_eq!(state.loudness_reading.output_lufs, Some(quiet_in));

        // Feeding 100 ms (quarter of the 400 ms window) of a louder tone must
        // move the sliding momentary reading immediately.
        let _ = apply_source_filter_chain(
            loudness_tone_chunk(19_200, 4_800, 0.05),
            &cfg,
            &mut state,
            None,
        )
        .unwrap();
        let after_hop = state
            .loudness_reading
            .input_lufs
            .expect("sliding reading after 100 ms hop");
        assert!(
            after_hop > quiet_in + 30.0,
            "100 ms louder hop must immediately raise sliding momentary loudness: before={quiet_in}, after={after_hop}"
        );
    }

    #[test]
    fn scene_source_tracks_start_at_track_4_without_colliding_with_mic_or_desktop() {
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};

        struct ConstantAudioSource {
            sample: i16,
            frames: usize,
        }
        impl FrameSource for ConstantAudioSource {
            fn read_frame(&mut self) -> R<Option<Frame>> {
                Ok(None)
            }
            fn take_audio(&mut self, _pts_ms: u64) -> R<Option<AudioChunk>> {
                Ok(Some(stereo_block([self.sample, -self.sample], self.frames)))
            }
        }

        let make_session = || -> StudioSession {
            let mut scenes = super::super::scene::SceneSet::default_set();
            scenes.scenes[0].layers.push(Layer::full_canvas(
                "Source One",
                SourceSpec {
                    kind: SourceKind::MediaFile,
                    id: "scene-src-1".into(),
                },
                64,
                48,
            ));
            scenes.scenes[0].layers.push(Layer::full_canvas(
                "Source Two",
                SourceSpec {
                    kind: SourceKind::MediaFile,
                    id: "scene-src-2".into(),
                },
                64,
                48,
            ));
            let mut s = StudioSession::new(&EngineSettings::default(), scenes).unwrap();
            s.registry_mut().register(
                "scene-src-1",
                Box::new(ConstantAudioSource {
                    sample: 2_000,
                    frames: 128,
                }),
            );
            s.registry_mut().register(
                "scene-src-2",
                Box::new(ConstantAudioSource {
                    sample: 5_000,
                    frames: 128,
                }),
            );
            s
        };

        let desk_val = 1_000i16;
        let mic_val = 3_000i16;
        let src1_val = 2_000i16;
        let src2_val = 5_000i16;

        // Verify all 4 combinations of (desktop present, mic present).
        for (has_desktop, has_mic) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut reg = SettingsRegistry::new();
            reg.set_user("audio.limiter_enabled", SettingValue::Bool(false))
                .unwrap();
            reg.set_user(
                "output.record_audio_tracks",
                SettingValue::Text("1,2,3,4,5,6".into()),
            )
            .unwrap();
            let dsp = AudioMixDspConfig::from_registry(Some(&reg));

            let mut s = make_session();
            let mut state = AudioMixDspState::default();
            let mixed = mix_scene_audio(
                &mut s,
                0,
                has_desktop.then(|| stereo_block([desk_val, -desk_val], 128)),
                has_mic.then(|| stereo_block([mic_val, -mic_val], 128)),
                &Default::default(),
                &Default::default(),
                &dsp,
                &mut state,
                None,
            )
            .unwrap();

            // 1. Main program mix (Track 1) sums every active source cleanly.
            let expected_prog = (if has_desktop { desk_val } else { 0 })
                + (if has_mic { mic_val } else { 0 })
                + src1_val
                + src2_val;
            let prog = mixed.program.as_ref().expect("program mix present");
            assert_eq!(
                prog.samples[0..2],
                [expected_prog, -expected_prog],
                "program mix mismatch for desktop={has_desktop}, mic={has_mic}"
            );
            assert_eq!(
                mixed.recorded_tracks.get(&1).unwrap().samples[0..2],
                [expected_prog, -expected_prog]
            );

            // 2. Track 2 is strictly reserved for mic; never occupied by a scene source.
            if has_mic {
                assert_eq!(
                    mixed.recorded_tracks.get(&2).unwrap().samples[0..2],
                    [mic_val, -mic_val],
                    "track 2 must hold mic for desktop={has_desktop}, mic={has_mic}"
                );
                assert!(mixed.measured.contains_key(&2));
            } else {
                assert!(
                    !mixed.recorded_tracks.contains_key(&2),
                    "track 2 must stay empty when mic is absent (desktop={has_desktop})"
                );
                assert!(!mixed.measured.contains_key(&2));
            }

            // 3. Track 3 is strictly reserved for desktop; never overwritten by or blocking scene sources.
            if has_desktop {
                assert_eq!(
                    mixed.recorded_tracks.get(&3).unwrap().samples[0..2],
                    [desk_val, -desk_val],
                    "track 3 must hold desktop for desktop={has_desktop}, mic={has_mic}"
                );
            } else {
                assert!(
                    !mixed.recorded_tracks.contains_key(&3),
                    "track 3 must stay empty when desktop is absent (mic={has_mic})"
                );
            }

            // 4. Scene sources ALWAYS land on Tracks 4 and 5 regardless of mic/desktop presence.
            assert_eq!(
                mixed
                    .recorded_tracks
                    .get(&4)
                    .expect("Source 1 must occupy Track 4")
                    .samples[0..2],
                [src1_val, -src1_val],
                "track 4 mismatch for desktop={has_desktop}, mic={has_mic}"
            );
            assert_eq!(
                mixed
                    .recorded_tracks
                    .get(&5)
                    .expect("Source 2 must occupy Track 5")
                    .samples[0..2],
                [src2_val, -src2_val],
                "track 5 mismatch for desktop={has_desktop}, mic={has_mic}"
            );
            assert!(mixed.measured.contains_key(&4));
            assert!(mixed.measured.contains_key(&5));

            // 5. Source-specific stream selection picks Track 4 or Track 5 cleanly.
            for (sel_track, expected_sample) in [(4u64, src1_val), (5u64, src2_val)] {
                let mut sel_dsp = dsp.clone();
                sel_dsp.stream_audio_track = sel_track;
                let mut sel_session = make_session();
                let mut sel_state = AudioMixDspState::default();
                let sel_mixed = mix_scene_audio(
                    &mut sel_session,
                    0,
                    has_desktop.then(|| stereo_block([desk_val, -desk_val], 128)),
                    has_mic.then(|| stereo_block([mic_val, -mic_val], 128)),
                    &Default::default(),
                    &Default::default(),
                    &sel_dsp,
                    &mut sel_state,
                    None,
                )
                .unwrap();
                assert_eq!(
                    sel_mixed.program.as_ref().unwrap().samples[0..2],
                    [expected_prog, -expected_prog],
                    "selecting stream track {sel_track} must leave program mix intact"
                );
                assert_eq!(
                    sel_mixed
                        .stream_override
                        .as_ref()
                        .expect("selected stream track must be emitted")
                        .samples[0..2],
                    [expected_sample, -expected_sample],
                    "stream.audio_track={sel_track} mismatch for desktop={has_desktop}, mic={has_mic}"
                );
            }

            // 6. Selecting Desktop stream track 3 yields desktop only (or silence when absent).
            let mut desk_dsp = dsp.clone();
            desk_dsp.stream_audio_track = 3;
            let mut desk_session = make_session();
            let mut desk_state = AudioMixDspState::default();
            let desk_mixed = mix_scene_audio(
                &mut desk_session,
                0,
                has_desktop.then(|| stereo_block([desk_val, -desk_val], 128)),
                has_mic.then(|| stereo_block([mic_val, -mic_val], 128)),
                &Default::default(),
                &Default::default(),
                &desk_dsp,
                &mut desk_state,
                None,
            )
            .unwrap();
            let expected_desk_stream = if has_desktop { desk_val } else { 0 };
            assert_eq!(
                desk_mixed.stream_override.as_ref().unwrap().samples[0..2],
                [expected_desk_stream, -expected_desk_stream],
                "stream.audio_track=3 mismatch for desktop={has_desktop}, mic={has_mic}"
            );

            // 7. VOD exclusion on Track 4 removes only Source 1 from stream_override while preserving Program Mix.
            let mut vod_dsp = dsp.clone();
            vod_dsp.stream_audio_track = 1;
            vod_dsp.vod_track_enabled = true;
            vod_dsp.vod_track_index = 4;
            let mut vod_session = make_session();
            let mut vod_state = AudioMixDspState::default();
            let vod_mixed = mix_scene_audio(
                &mut vod_session,
                0,
                has_desktop.then(|| stereo_block([desk_val, -desk_val], 128)),
                has_mic.then(|| stereo_block([mic_val, -mic_val], 128)),
                &Default::default(),
                &Default::default(),
                &vod_dsp,
                &mut vod_state,
                None,
            )
            .unwrap();
            assert_eq!(
                vod_mixed.program.as_ref().unwrap().samples[0..2],
                [expected_prog, -expected_prog]
            );
            let expected_vod = expected_prog - src1_val;
            assert_eq!(
                vod_mixed.stream_override.as_ref().unwrap().samples[0..2],
                [expected_vod, -expected_vod],
                "VOD excluding Track 4 mismatch for desktop={has_desktop}, mic={has_mic}"
            );
        }

        // 8. Selective per-track recording (`1,4,5`) keeps both scene sources isolated even when
        //    mic and desktop are simultaneously active.
        let mut sel_reg = SettingsRegistry::new();
        sel_reg
            .set_user("audio.limiter_enabled", SettingValue::Bool(false))
            .unwrap();
        sel_reg
            .set_user("output.record_audio_tracks", SettingValue::Text("1,4,5".into()))
            .unwrap();
        let sel_dsp = AudioMixDspConfig::from_registry(Some(&sel_reg));
        let mut s = make_session();
        let mut state = AudioMixDspState::default();
        let mixed = mix_scene_audio(
            &mut s,
            0,
            Some(stereo_block([desk_val, -desk_val], 128)),
            Some(stereo_block([mic_val, -mic_val], 128)),
            &Default::default(),
            &Default::default(),
            &sel_dsp,
            &mut state,
            None,
        )
        .unwrap();
        assert!(mixed.recorded_tracks.contains_key(&1));
        assert!(!mixed.recorded_tracks.contains_key(&2));
        assert!(!mixed.recorded_tracks.contains_key(&3));
        assert_eq!(
            mixed.recorded_tracks.get(&4).unwrap().samples[0..2],
            [src1_val, -src1_val]
        );
        assert_eq!(
            mixed.recorded_tracks.get(&5).unwrap().samples[0..2],
            [src2_val, -src2_val]
        );
    }

    #[test]
    fn desktop_audio_loopback_preserves_twelve_channel_pcm_in_both_recorded_tracks() {
        use crate::container_recording::{
            ContainerEncodeOptions, ContainerMediaSink, RecordingAudioCodec, RecordingContainer,
        };
        let path = std::env::temp_dir().join(format!(
            "desktop-surround-{}-{}.mkv", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos(),
        ));
        let mut options = ContainerEncodeOptions::basic_default(
            RecordingContainer::Matroska, 32, 32, (50, 1), 512, Some((96_000, 12)),
        );
        options.audio_codec = RecordingAudioCodec::Pcm;
        options.audio_bit_depth = 16;
        let bus = configure_studio_extra_tracks(&mut options, &[3], 12, None).unwrap();
        let mut sink = OwnedContainerSink {
            sink: Some(ContainerMediaSink::create(&path, options).unwrap()),
            audio_channels: 12,
            extra_track_ids: vec![3],
            extra_track_bus: Some(bus.clone()),
        };
        sink.write_packet(&Packet {
            kind: PacketKind::KeyFrame, pts_ms: 0, bytes: vec![48; 32 * 32 * 4],
        }).unwrap();
        let mut pcm = vec![0i16; 1920 * 12];
        for (index, frame) in pcm.chunks_exact_mut(12).enumerate() {
            frame[11] = if index % 2 == 0 { 8192 } else { -8192 };
        }
        let desktop = AudioChunk { sample_rate: 96_000, channels: 12, samples: pcm };
        let bytes = super::super::encoder::audio_packet_bytes(&desktop);
        bus.lock().unwrap().push_back(ExtraTrackBlock {
            frame_count: 1920, channels: 12, tracks: [(3, desktop)].into_iter().collect(),
        });
        sink.write_packet(&Packet { kind: PacketKind::Audio, pts_ms: 0, bytes }).unwrap();
        let writer = sink.sink.as_ref().unwrap();
        assert_eq!(writer.primary_audio_frames_pushed(), 1920);
        assert_eq!(writer.extra_audio_frames_pushed(0), 1920);
        sink.finish().unwrap();
        let file = std::fs::read(path).unwrap();
        let mut format = vec![0xB5, 0x88];
        format.extend_from_slice(&96_000_f64.to_be_bytes());
        format.extend_from_slice(&[0x9F, 0x81, 12]);
        assert_eq!(file.windows(format.len()).filter(|w| *w == format).count(), 2);
        // Both PCM streams must carry the alternating signal on the last channel.
        let mut frame_pair = [0u8; 48];
        frame_pair[22..24].copy_from_slice(&8192i16.to_le_bytes());
        frame_pair[46..48].copy_from_slice(&(-8192i16).to_le_bytes());
        assert!(file.windows(frame_pair.len()).filter(|w| *w == frame_pair).count() >= 1900);
    }

    #[test]
    fn isolated_tracks_stay_sample_synced_across_mute_and_inactivity_in_mp4_and_mkv() {
        use crate::container_recording::{
            ContainerEncodeOptions, ContainerMediaSink, RecordingAudioCodec, RecordingContainer,
        };
        use crate::media_pipeline::mp4::{read_sample, read_tracks};
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};

        let scratch_root = std::env::temp_dir().join(format!(
            "dl-isolated-sync-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch_root).unwrap();

        let make_pcm_mov_and_verify = |lookahead_ms: f64, tag: &str| {
            let out_path = scratch_root.join(format!("sync-{tag}.mov"));
            let mut reg = SettingsRegistry::new();
            reg.set_user("audio.limiter_enabled", SettingValue::Bool(lookahead_ms > 0.0))
                .unwrap();
            reg.set_user("audio.lookahead_ms", SettingValue::Float(lookahead_ms))
                .unwrap();
            reg.set_user(
                "output.record_audio_tracks",
                SettingValue::Text("1,2,3".into()),
            )
            .unwrap();
            let dsp = AudioMixDspConfig::try_from_registry(Some(&reg)).unwrap();
            let extra_track_ids = studio_extra_audio_track_ids(Some(&reg));
            assert_eq!(extra_track_ids, vec![2, 3]);

            let mut opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::QuickTime,
                32,
                32,
                (50, 1),
                512,
                Some((48_000, 2)),
            );
            opts.audio_codec = RecordingAudioCodec::Pcm;
            opts.audio_bit_depth = 16;
            let extra_bus =
                configure_studio_extra_tracks(&mut opts, &extra_track_ids, 2, Some(&reg))
                    .expect("extra track bus");
            let container_sink = ContainerMediaSink::create(&out_path, opts).unwrap();
            let mut owned_sink = OwnedContainerSink {
                sink: Some(container_sink),
                audio_channels: 2,
                extra_track_ids: extra_track_ids.clone(),
                extra_track_bus: Some(extra_bus.clone()),
            };

            let mut studio_session = session();
            let mut dsp_state = AudioMixDspState::default();
            let lookahead_frames = dsp.lookahead_frames();
            let mut program_aligner = LiveAudioTimelineAligner::new(lookahead_frames, 0, 2, 48_000);
            let mut extra_aligners: std::collections::BTreeMap<u64, ExtraTrackTimelineAligner> =
                extra_track_ids
                    .iter()
                    .copied()
                    .map(|tid| {
                        (
                            tid,
                            ExtraTrackTimelineAligner::new(lookahead_frames, 0, 2, 48_000),
                        )
                    })
                    .collect();

            let block_frames = 960usize; // 20 ms at 48 kHz
            let phase_blocks = 15usize; // 300 ms per phase (14,400 frames)
            let total_blocks = phase_blocks * 4;
            let video_bytes = vec![64u8; 32 * 32 * 4];

            for blk in 0..total_blocks {
                let pts_ms = (blk as u64) * 20;
                // Track 3 (Desktop) stays active throughout at +3000 / -3000.
                let desk_chunk = stereo_block([3_000, -3_000], block_frames);
                // Track 2 (Mic):
                //   Phase 0 (0..300ms): active +6000
                //   Phase 1 (300..600ms): MUTED via mixer track map
                //   Phase 2 (600..900ms): INACTIVE (None)
                //   Phase 3 (900..1200ms): unmuted/active +6000
                let phase = blk / phase_blocks;
                let mut tracks_map = std::collections::BTreeMap::new();
                let mic_chunk = match phase {
                    0 => Some(stereo_block([6_000, -6_000], block_frames)),
                    1 => {
                        tracks_map.insert(2u64, (true, 0.0));
                        Some(stereo_block([6_000, -6_000], block_frames))
                    }
                    2 => None,
                    _ => Some(stereo_block([6_000, -6_000], block_frames)),
                };
                let mixed = mix_scene_audio(
                    &mut studio_session,
                    pts_ms,
                    Some(desk_chunk),
                    mic_chunk,
                    &tracks_map,
                    &Default::default(),
                    &dsp,
                    &mut dsp_state,
                    None,
                )
                .unwrap();
                let raw_frames = mixed.program.as_ref().unwrap().samples.len() / 2;
                let mut aligned_extras = std::collections::BTreeMap::new();
                for (&tid, aligner) in extra_aligners.iter_mut() {
                    if let Some(ch) =
                        aligner.process_block(mixed.recorded_tracks.get(&tid), raw_frames).unwrap()
                    {
                        aligned_extras.insert(tid, ch);
                    }
                }
                let aligned_prog = mixed
                    .program
                    .and_then(|c| program_aligner.align_chunk(c).unwrap());
                owned_sink
                    .write_packet(&Packet {
                        kind: if blk == 0 {
                            PacketKind::KeyFrame
                        } else {
                            PacketKind::DeltaFrame
                        },
                        pts_ms,
                        bytes: video_bytes.clone(),
                    })
                    .unwrap();
                if let Some((apts, prog)) = aligned_prog {
                    extra_bus.lock().unwrap().push_back(ExtraTrackBlock {
                        frame_count: prog.samples.len() / 2,
                        channels: 2,
                        tracks: aligned_extras,
                    });
                    owned_sink
                        .write_packet(&Packet {
                            kind: PacketKind::Audio,
                            pts_ms: apts,
                            bytes: super::super::encoder::audio_packet_bytes(&prog),
                        })
                        .unwrap();
                }
            }

            // Drain lookahead tails cleanly at stop.
            let mut stream_aligner = LiveAudioTimelineAligner::new(lookahead_frames, 0, 2, 48_000);
            if let Some((tail_pts, tail_chunk, _)) = drain_audio_dsp_tail(
                &mut dsp_state,
                &dsp,
                &mut program_aligner,
                &mut stream_aligner,
            ).unwrap() {
                let mut tail_extras = std::collections::BTreeMap::new();
                for (&tid, aligner) in extra_aligners.iter_mut() {
                    if let Some(c) = aligner.drain_tail().unwrap() {
                        tail_extras.insert(tid, c);
                    }
                }
                extra_bus.lock().unwrap().push_back(ExtraTrackBlock {
                    frame_count: tail_chunk.samples.len() / 2,
                    channels: 2,
                    tracks: tail_extras,
                });
                owned_sink
                    .write_packet(&Packet {
                        kind: PacketKind::Audio,
                        pts_ms: tail_pts,
                        bytes: super::super::encoder::audio_packet_bytes(&tail_chunk),
                    })
                    .unwrap();
            }
            owned_sink.finish().unwrap();

            // Decode every PCM sample of all 3 audio tracks from the finalized MP4.
            let tracks = read_tracks(&out_path).unwrap();
            let audio_tracks: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
            assert_eq!(audio_tracks.len(), 3, "expected 3 audio tracks (Program, Mic, Desktop)");
            let expected_frames = (total_blocks * block_frames) as u64;
            let mut file = std::fs::File::open(&out_path).unwrap();
            let mut decoded: Vec<Vec<i16>> = Vec::new();
            for tr in &audio_tracks {
                assert_eq!(
                    tr.duration_ticks, expected_frames,
                    "track {:?} duration mismatch for lookahead={lookahead_ms}",
                    tr.name
                );
                let mut pcm = Vec::new();
                for i in 0..tr.sizes.len() {
                    let bytes = read_sample(&mut file, tr, i).unwrap();
                    for pair in bytes.chunks_exact(2) {
                        pcm.push(i16::from_le_bytes([pair[0], pair[1]]));
                    }
                }
                assert_eq!(pcm.len(), (expected_frames as usize) * 2);
                decoded.push(pcm);
            }

            let mic_pcm = &decoded[1];
            let desk_pcm = &decoded[2];
            let phase_frames = phase_blocks * block_frames;

            // Helper to measure peak abs sample inside [start_frame, end_frame) on channel 0.
            let peak_in = |pcm: &[i16], start_f: usize, end_f: usize| -> i32 {
                (start_f..end_f)
                    .map(|f| i32::from(pcm[f * 2]).abs())
                    .max()
                    .unwrap_or(0)
            };

            // Desktop (Track 3) must remain active across all 4 phases.
            for p in 0..4 {
                let pk = peak_in(desk_pcm, p * phase_frames + 10, (p + 1) * phase_frames - 10);
                assert!(
                    (pk - 3_000).abs() <= 4,
                    "desktop phase {p} must stay ~3000, got {pk} (lookahead={lookahead_ms})"
                );
            }

            // Mic (Track 2) must be:
            //   Phase 0 (0..phase_frames): ~6000
            //   Phase 1 (muted): EXACT 0
            //   Phase 2 (inactive): EXACT 0
            //   Phase 3 (unmuted at 3*phase_frames): ~6000 starting right at frame 3*phase_frames!
            assert!((peak_in(mic_pcm, 10, phase_frames - 10) - 6_000).abs() <= 4);
            assert_eq!(
                peak_in(mic_pcm, phase_frames, 2 * phase_frames),
                0,
                "muted interval on isolated mic track must emit silence (lookahead={lookahead_ms})"
            );
            assert_eq!(
                peak_in(mic_pcm, 2 * phase_frames, 3 * phase_frames),
                0,
                "inactive interval on isolated mic track must emit silence (lookahead={lookahead_ms})"
            );
            assert!(
                (i32::from(mic_pcm[(3 * phase_frames) * 2]).abs() - 6_000).abs() <= 4,
                "unmuted mic audio must resume sample-accurately at frame {} (lookahead={lookahead_ms}), got {}",
                3 * phase_frames,
                mic_pcm[(3 * phase_frames) * 2]
            );
        };

        make_pcm_mov_and_verify(0.0, "no-lookahead");
        make_pcm_mov_and_verify(5.0, "5ms-lookahead");

        // Also verify AAC-in-MP4 keeps all 3 tracks identical in duration across mute/inactivity.
        let mp4_path = scratch_root.join("sync-aac.mp4");
        let mut mp4_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            32,
            32,
            (50, 1),
            512,
            Some((48_000, 2)),
        );
        let mp4_bus = configure_studio_extra_tracks(&mut mp4_opts, &[2, 3], 2, None).unwrap();
        let mut mp4_sink = OwnedContainerSink {
            sink: Some(ContainerMediaSink::create(&mp4_path, mp4_opts).unwrap()),
            audio_channels: 2,
            extra_track_ids: vec![2, 3],
            extra_track_bus: Some(mp4_bus.clone()),
        };
        let mp4_vid = vec![32u8; 32 * 32 * 4];
        for blk in 0..20usize {
            mp4_sink
                .write_packet(&Packet {
                    kind: if blk == 0 {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms: (blk as u64) * 20,
                    bytes: mp4_vid.clone(),
                })
                .unwrap();
            let mut map = std::collections::BTreeMap::new();
            map.insert(3, stereo_block([2_000, -2_000], 960));
            if blk < 5 || blk >= 15 {
                map.insert(2, stereo_block([5_000, -5_000], 960));
            }
            mp4_bus.lock().unwrap().push_back(ExtraTrackBlock {
                frame_count: 960,
                channels: 2,
                tracks: map,
            });
            mp4_sink
                .write_packet(&Packet {
                    kind: PacketKind::Audio,
                    pts_ms: (blk as u64) * 20,
                    bytes: super::super::encoder::audio_packet_bytes(&stereo_block(
                        [2_000, -2_000],
                        960,
                    )),
                })
                .unwrap();
        }
        mp4_sink.finish().unwrap();
        let mp4_tracks = read_tracks(&mp4_path).unwrap();
        let mp4_audio: Vec<_> = mp4_tracks.iter().filter(|t| t.is_audio()).collect();
        assert_eq!(mp4_audio.len(), 3);
        assert_eq!(mp4_audio[0].duration_ticks, mp4_audio[1].duration_ticks);
        assert_eq!(mp4_audio[0].duration_ticks, mp4_audio[2].duration_ticks);

        // Also verify ContainerMediaSink + OwnedContainerSink in Matroska (MKV) keeps
        // extra_audio_frames_pushed sample-exact across missing/muted chunks.
        let mkv_path = scratch_root.join("sync.mkv");
        let mut opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Matroska,
            32,
            32,
            (50, 1),
            512,
            Some((48_000, 2)),
        );
        opts.audio_codec = RecordingAudioCodec::Pcm;
        let extra_bus = configure_studio_extra_tracks(&mut opts, &[2, 3], 2, None).unwrap();
        let container_sink = ContainerMediaSink::create(&mkv_path, opts).unwrap();
        let mut owned_sink = OwnedContainerSink {
            sink: Some(container_sink),
            audio_channels: 2,
            extra_track_ids: vec![2, 3],
            extra_track_bus: Some(extra_bus.clone()),
        };
        let video_bytes = vec![32u8; 32 * 32 * 4];
        for blk in 0..10usize {
            owned_sink
                .write_packet(&Packet {
                    kind: if blk == 0 {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms: (blk as u64) * 20,
                    bytes: video_bytes.clone(),
                })
                .unwrap();
            let mut map = std::collections::BTreeMap::new();
            map.insert(3, stereo_block([2_000, -2_000], 960));
            if blk == 0 || blk == 9 {
                map.insert(2, stereo_block([5_000, -5_000], 960));
            }
            extra_bus.lock().unwrap().push_back(ExtraTrackBlock {
                frame_count: 960,
                channels: 2,
                tracks: map,
            });
            owned_sink
                .write_packet(&Packet {
                    kind: PacketKind::Audio,
                    pts_ms: (blk as u64) * 20,
                    bytes: super::super::encoder::audio_packet_bytes(&stereo_block([2_000, -2_000], 960)),
                })
                .unwrap();
        }
        assert_eq!(owned_sink.sink.as_ref().unwrap().primary_audio_frames_pushed(), 9_600);
        assert_eq!(owned_sink.sink.as_ref().unwrap().extra_audio_frames_pushed(0), 9_600);
        assert_eq!(owned_sink.sink.as_ref().unwrap().extra_audio_frames_pushed(1), 9_600);
        owned_sink.finish().unwrap();
        assert!(std::fs::metadata(&mkv_path).unwrap().len() > 256);

        let _ = std::fs::remove_dir_all(&scratch_root);
    }

    #[test]
    fn paused_and_ad_gated_intervals_drop_extra_tracks_with_zero_leakage_on_resume_and_finish() {
        use crate::container_recording::{
            ContainerEncodeOptions, ContainerMediaSink, RecordingAudioCodec, RecordingContainer,
        };
        use crate::media_pipeline::mp4::{read_sample, read_tracks};

        let scratch_root = std::env::temp_dir().join(format!(
            "dl-pause-adgate-extra-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch_root).unwrap();
        let out_path = scratch_root.join("gated.mov");

        let mut opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::QuickTime,
            32,
            32,
            (50, 1),
            512,
            Some((48_000, 2)),
        );
        opts.audio_codec = RecordingAudioCodec::Pcm;
        opts.audio_bit_depth = 16;
        let extra_bus = configure_studio_extra_tracks(&mut opts, &[2, 3], 2, None).unwrap();
        let container_sink = ContainerMediaSink::create(&out_path, opts).unwrap();

        let pause = Arc::new(Mutex::new(PauseController::new()));
        let ad_gate = Arc::new(AtomicBool::new(false));
        let mut gated_sink = AdGateSink {
            inner: Box::new(PausingSink {
                inner: Box::new(OwnedContainerSink {
                    sink: Some(container_sink),
                    audio_channels: 2,
                    extra_track_ids: vec![2, 3],
                    extra_track_bus: Some(extra_bus.clone()),
                }),
                pause: pause.clone(),
            }),
            paused: ad_gate.clone(),
        };

        let block_frames = 960usize;
        let video_bytes = vec![48u8; 32 * 32 * 4];
        let mut pts_ms = 0u64;
        let mut emit_phase = |sink: &mut AdGateSink,
                              blocks: usize,
                              prog_amp: i16,
                              mic_amp: i16,
                              desk_amp: i16| {
            for _ in 0..blocks {
                let mut map = std::collections::BTreeMap::new();
                map.insert(2, stereo_block([mic_amp, -mic_amp], block_frames));
                map.insert(3, stereo_block([desk_amp, -desk_amp], block_frames));
                extra_bus.lock().unwrap().push_back(ExtraTrackBlock {
                    frame_count: block_frames,
                    channels: 2,
                    tracks: map,
                });
                sink.write_packet(&Packet {
                    kind: if pts_ms == 0 {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms,
                    bytes: video_bytes.clone(),
                })
                .unwrap();
                sink.write_packet(&Packet {
                    kind: PacketKind::Audio,
                    pts_ms,
                    bytes: super::super::encoder::audio_packet_bytes(&stereo_block(
                        [prog_amp, -prog_amp],
                        block_frames,
                    )),
                })
                .unwrap();
                pts_ms += 20;
            }
        };

        // Phase 1: Active (10 blocks) -> amp 4000 / 2000 / 3000
        emit_phase(&mut gated_sink, 10, 4_000, 2_000, 3_000);

        // Phase 2: Paused (10 blocks) -> distinct marker amplitude 26000..28000 (MUST BE DROPPED!)
        pause.lock().unwrap().pause().unwrap();
        emit_phase(&mut gated_sink, 10, 28_000, 26_000, 27_000);
        assert!(
            extra_bus.lock().unwrap().is_empty(),
            "PausingSink must discard queued extra-track blocks during pause"
        );

        // Phase 3: Resumed (10 blocks) -> amp 4000 / 2000 / 3000
        pause.lock().unwrap().resume().unwrap();
        emit_phase(&mut gated_sink, 10, 4_000, 2_000, 3_000);

        // Phase 4: Ad-gated (10 blocks) -> distinct negative marker amplitude -26000..-28000 (MUST BE DROPPED!)
        ad_gate.store(true, Ordering::Release);
        emit_phase(&mut gated_sink, 10, -28_000, -26_000, -27_000);
        assert!(
            extra_bus.lock().unwrap().is_empty(),
            "AdGateSink must discard queued extra-track blocks during ad-skip"
        );

        // Phase 5: Ad break ended (10 blocks) -> amp 4000 / 2000 / 3000
        ad_gate.store(false, Ordering::Release);
        emit_phase(&mut gated_sink, 10, 4_000, 2_000, 3_000);

        // Phase 6: Dangling extra-track audio queued right before finish while ad-gated (MUST NOT FLUSH!)
        ad_gate.store(true, Ordering::Release);
        let mut leaked_map = std::collections::BTreeMap::new();
        leaked_map.insert(2, stereo_block([30_000, -30_000], block_frames));
        leaked_map.insert(3, stereo_block([30_000, -30_000], block_frames));
        extra_bus.lock().unwrap().push_back(ExtraTrackBlock {
            frame_count: block_frames,
            channels: 2,
            tracks: leaked_map,
        });
        gated_sink.finish().unwrap();

        // Inspect finalized MP4: ONLY the 30 active blocks (28,800 frames) may exist on ALL 3 tracks!
        let tracks = read_tracks(&out_path).unwrap();
        let audio_tracks: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
        assert_eq!(audio_tracks.len(), 3);
        let expected_frames = (30 * block_frames) as u64;
        let mut file = std::fs::File::open(&out_path).unwrap();
        for (idx, tr) in audio_tracks.iter().enumerate() {
            assert_eq!(
                tr.duration_ticks, expected_frames,
                "track {idx} ({:?}) leaked paused/ad-gated frames",
                tr.name
            );
            let mut max_abs = 0i32;
            for i in 0..tr.sizes.len() {
                let bytes = read_sample(&mut file, tr, i).unwrap();
                for pair in bytes.chunks_exact(2) {
                    let s = i32::from(i16::from_le_bytes([pair[0], pair[1]])).abs();
                    max_abs = max_abs.max(s);
                }
            }
            assert!(
                max_abs <= 5_000,
                "track {idx} ({:?}) leaked paused/ad-gated marker audio (max_abs={max_abs})",
                tr.name
            );
        }

        let _ = std::fs::remove_dir_all(&scratch_root);
    }

    #[test]
    fn archive_track_respects_vod_enabled_and_never_mismatches_mix() {
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};

        struct ConstantAudioSource(i16);
        impl FrameSource for ConstantAudioSource {
            fn read_frame(&mut self) -> R<Option<Frame>> {
                Ok(None)
            }
            fn take_audio(&mut self, _pts_ms: u64) -> R<Option<AudioChunk>> {
                Ok(Some(stereo_block([self.0, -self.0], 128)))
            }
        }

        let make_session = || -> StudioSession {
            let mut scenes = super::super::scene::SceneSet::default_set();
            scenes.scenes[0].layers.push(Layer::full_canvas(
                "Music",
                SourceSpec {
                    kind: SourceKind::MediaFile,
                    id: "music-src".into(),
                },
                64,
                48,
            ));
            let mut s = StudioSession::new(&EngineSettings::default(), scenes).unwrap();
            s.registry_mut()
                .register("music-src", Box::new(ConstantAudioSource(4_000)));
            s
        };

        // 1. vod_track_enabled = false, stream_audio_track = 4, mic absent:
        //    Track 2 must stay absent (NEVER populated with Track 4's stream_override!).
        let mut reg = SettingsRegistry::new();
        reg.set_user("audio.limiter_enabled", SettingValue::Bool(false))
            .unwrap();
        reg.set_user("stream.audio_track", SettingValue::Int(4))
            .unwrap();
        reg.set_user("stream.vod_track_enabled", SettingValue::Bool(false))
            .unwrap();
        reg.set_user("stream.vod_track_index", SettingValue::Int(2))
            .unwrap();
        reg.set_user(
            "output.record_audio_tracks",
            SettingValue::Text("1,2,3,4".into()),
        )
        .unwrap();
        let dsp = AudioMixDspConfig::try_from_registry(Some(&reg)).unwrap();
        let mut s = make_session();
        let mut st = AudioMixDspState::default();
        let mixed = mix_scene_audio(
            &mut s,
            0,
            Some(stereo_block([1_000, -1_000], 128)),
            None,
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut st,
            None,
        )
        .unwrap();
        assert_eq!(mixed.stream_override.as_ref().unwrap().samples[0], 4_000);
        assert!(
            !mixed.recorded_tracks.contains_key(&2),
            "Track 2 must not receive stream.audio_track=4 when vod_track_enabled is false"
        );

        // 2. vod_track_enabled = true, vod_track_index = 2, stream_audio_track = 1:
        //    Track 2 must ALWAYS be the VOD archive mix (Desktop + Music = 5000),
        //    BOTH when Mic is active (+2000) AND when Mic is muted/absent!
        reg.set_user("stream.audio_track", SettingValue::Int(1))
            .unwrap();
        reg.set_user("stream.vod_track_enabled", SettingValue::Bool(true))
            .unwrap();
        let dsp_vod = AudioMixDspConfig::try_from_registry(Some(&reg)).unwrap();
        for mic in [Some(stereo_block([2_000, -2_000], 128)), None] {
            let mut s = make_session();
            let mut st = AudioMixDspState::default();
            let m = mix_scene_audio(
                &mut s,
                0,
                Some(stereo_block([1_000, -1_000], 128)),
                mic,
                &Default::default(),
                &Default::default(),
                &dsp_vod,
                &mut st,
                None,
            )
            .unwrap();
            assert_eq!(
                m.recorded_tracks.get(&2).unwrap().samples[0..2],
                [5_000, -5_000],
                "archive track 2 must consistently carry the VOD mix (Desktop+Music=5000)"
            );
        }

        // 3. vod_track_enabled = true, vod_track_index = 2, stream_audio_track = 4:
        //    stream_override carries Track 4 (4000), while archive track 2 carries
        //    the true VOD archive mix (Desktop + Music = 5000), NOT Track 4 alone!
        reg.set_user("stream.audio_track", SettingValue::Int(4))
            .unwrap();
        let dsp_both = AudioMixDspConfig::try_from_registry(Some(&reg)).unwrap();
        let mut s = make_session();
        let mut st = AudioMixDspState::default();
        let m = mix_scene_audio(
            &mut s,
            0,
            Some(stereo_block([1_000, -1_000], 128)),
            Some(stereo_block([2_000, -2_000], 128)),
            &Default::default(),
            &Default::default(),
            &dsp_both,
            &mut st,
            None,
        )
        .unwrap();
        assert_eq!(m.stream_override.as_ref().unwrap().samples[0..2], [4_000, -4_000]);
        assert_eq!(
            m.recorded_tracks.get(&2).unwrap().samples[0..2],
            [5_000, -5_000],
            "archive track 2 must carry the VOD archive mix even when stream.audio_track=4"
        );
    }

    #[test]
    fn extra_track_language_is_runtime_configurable_in_mp4_headers() {
        use crate::container_recording::{
            ContainerEncodeOptions, ContainerMediaSink, RecordingAudioCodec, RecordingContainer,
        };
        use crate::media_pipeline::mp4::read_tracks;
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};

        let scratch_root = std::env::temp_dir().join(format!(
            "dl-track-lang-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch_root).unwrap();
        let out_path = scratch_root.join("langs.mp4");

        let mut reg = SettingsRegistry::new();
        reg.set_user("speech_boost.enabled", SettingValue::Bool(false))
            .unwrap();
        reg.set_user(
            "output.record_audio_tracks",
            SettingValue::Text("1,2,3".into()),
        )
        .unwrap();
        reg.set_user(
            "disc.preferred_languages",
            SettingValue::Text("deu".into()),
        )
        .unwrap();
        reg.set_user(
            "output.audio_track_languages",
            SettingValue::Text("2:jpn,3:fr".into()),
        )
        .unwrap();

        let extra_ids = studio_extra_audio_track_ids(Some(&reg));
        let mut opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            32,
            32,
            (30, 1),
            512,
            Some((48_000, 2)),
        );
        opts.apply_registry(&reg).unwrap();
        opts.audio_codec = RecordingAudioCodec::Pcm;
        let _bus = configure_studio_extra_tracks(&mut opts, &extra_ids, 2, Some(&reg)).unwrap();

        let mut sink = ContainerMediaSink::create(&out_path, opts).unwrap();
        sink.push_bgra(&vec![0u8; 32 * 32 * 4]).unwrap();
        sink.push_audio(&vec![0.1f32; 960 * 2]).unwrap();
        sink.push_extra_audio(0, &vec![0.2f32; 960 * 2]).unwrap();
        sink.push_extra_audio(1, &vec![0.3f32; 960 * 2]).unwrap();
        sink.finish().unwrap();

        let tracks = read_tracks(&out_path).unwrap();
        let audio_tracks: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
        assert_eq!(audio_tracks.len(), 3);
        assert_eq!(&audio_tracks[0].language, b"deu", "Track 1 inherits disc.preferred_languages");
        assert_eq!(&audio_tracks[1].language, b"jpn", "Track 2 uses per-track jpn override");
        assert_eq!(&audio_tracks[2].language, b"fra", "Track 3 normalizes per-track fr -> fra");

        let _ = std::fs::remove_dir_all(&scratch_root);
    }

    #[test]
    fn malformed_audio_json_and_whip_tracks_settings_are_rejected() {
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};

        let mut reg = SettingsRegistry::new();
        for bad_eq in [
            "{not json",
            "{}",
            "[]",
            r#"[{"filter_type":"peaking","freq_hz":1000,"unknown_field":1}]"#,
            r#"[{"filter_type":"notch","freq_hz":1000}]"#,
            r#"[{"filter_type":"peaking","freq_hz":0}]"#,
            r#"[{"filter_type":"peaking","freq_hz":1000,"gain_db":50.0}]"#,
            r#"[{"filter_type":"peaking","freq_hz":1000,"q":0.0}]"#,
        ] {
            assert!(
                reg.set_user("audio.eq_bands_json", SettingValue::Text(bad_eq.into()))
                    .is_err(),
                "malformed audio.eq_bands_json must be rejected: {bad_eq}"
            );
        }

        for bad_sf in [
            "{not json",
            "[]",
            r#"{"": {"gain_db": 0.0}}"#,
            r#"{"desktop": {"gain": -6.0}}"#,
            r#"{"desktop": {"gain_db": 99.0}}"#,
            r#"{"mic": {"noise_suppression_method": "magic"}}"#,
            r#"{"mic": {"eq_bands": [{"filter_type": "bad", "freq_hz": 100.0}]}}"#,
        ] {
            assert!(
                reg.set_user("audio.source_filters_json", SettingValue::Text(bad_sf.into()))
                    .is_err(),
                "malformed audio.source_filters_json must be rejected: {bad_sf}"
            );
        }

        for bad_whip in ["0", "7", "abc", "1,abc", "1,", ",2", "1,,2", "2,2"] {
            assert!(
                reg.set_user("stream.whip_audio_tracks", SettingValue::Text(bad_whip.into()))
                    .is_err(),
                "malformed stream.whip_audio_tracks must be rejected: {bad_whip}"
            );
        }

        // Valid values are accepted and parsed cleanly by AudioMixDspConfig::try_from_registry.
        reg.set_user(
            "audio.eq_bands_json",
            SettingValue::Text(
                r#"[{"enabled":true,"filter_type":"peaking","freq_hz":1200.0,"gain_db":3.0,"q":1.5}]"#
                    .into(),
            ),
        )
        .unwrap();
        reg.set_user(
            "audio.source_filters_json",
            SettingValue::Text(r#"{"mic":{"gain_db":3.0,"invert_polarity":true}}"#.into()),
        )
        .unwrap();
        reg.set_user("stream.whip_audio_tracks", SettingValue::Text("1,2,3".into()))
            .unwrap();
        let dsp = AudioMixDspConfig::try_from_registry(Some(&reg)).unwrap();
        assert_eq!(dsp.eq_bands.len(), 1);
        assert_eq!(dsp.eq_bands[0].freq_hz, 1200.0);
        assert!(dsp.source_filters.contains_key("mic"));
    }

    #[test]
    fn selected_desktop_and_app_audio_sources_wire_into_live_studio_mixer_and_tracks() {
        super::super::with_private_process(check_desktop_and_app_audio_selection);
    }

    fn check_desktop_and_app_audio_selection() {
        use disc_library::desktop_audio_loopback::{
            clear_studio_source, select_studio_source, CaptureSource, StudioDesktopSelection,
        };
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

        // Test-only local multichannel source for deterministic Studio mixer routing checks.
        struct TestToneSource {
            buffer: Vec<f32>,
            rate: u32,
            channels: u16,
            pos: AtomicUsize,
            captured: AtomicU64,
            desc: String,
        }
        impl TestToneSource {
            fn multichannel(seconds: f32, rate: u32, channels: u16, base_hz: f32, amp: f32) -> Self {
                let ch = channels.max(1) as usize;
                let frames = (rate as f32 * seconds).round().max(1.0) as usize;
                let mut buffer = Vec::with_capacity(frames * ch);
                for frame in 0..frames {
                    let t = frame as f32 / rate as f32;
                    for c in 0..ch {
                        let freq = base_hz * (c + 1) as f32;
                        let scale = amp * (1.0 - (c as f32 * 0.08)).max(0.2);
                        buffer.push((2.0 * std::f32::consts::PI * freq * t).sin() * scale);
                    }
                }
                Self {
                    buffer,
                    rate,
                    channels: channels.max(1),
                    pos: AtomicUsize::new(0),
                    captured: AtomicU64::new(0),
                    desc: format!("test multichannel ({} ch @ {rate} Hz)", channels.max(1)),
                }
            }
        }
        impl CaptureSource for TestToneSource {
            fn read(&self) -> Result<Vec<f32>, String> {
                let ch = usize::from(self.channels);
                let total = self.buffer.len() / ch;
                let chunk_frames = 1_024usize;
                let mut out = Vec::with_capacity(chunk_frames * ch);
                for _ in 0..chunk_frames {
                    let idx = self.pos.fetch_add(1, Ordering::Relaxed) % total;
                    out.extend_from_slice(&self.buffer[idx * ch..(idx + 1) * ch]);
                }
                self.captured.fetch_add(chunk_frames as u64, Ordering::Relaxed);
                Ok(out)
            }
            fn frames_captured(&self) -> u64 {
                self.captured.load(Ordering::Relaxed)
            }
            fn is_running(&self) -> bool {
                true
            }
            fn sample_rate(&self) -> u32 {
                self.rate
            }
            fn channels(&self) -> u16 {
                self.channels
            }
            fn describe(&self) -> String {
                self.desc.clone()
            }
        }

        struct ClearGuard;
        impl Drop for ClearGuard {
            fn drop(&mut self) {
                clear_studio_source();
            }
        }
        let _guard = ClearGuard;

        // 1. AudioMixDspConfig honors explicit Studio desktop/app selection AND
        //    falls back to audio.desktop_device_1 / audio.desktop_device_2 settings.
        let mut reg = SettingsRegistry::new();
        reg.set_user(
            "audio.desktop_device_1",
            SettingValue::Text("Speakers (6ch)".into()),
        )
        .unwrap();
        reg.set_user(
            "audio.desktop_device_2",
            SettingValue::Text("Headphones".into()),
        )
        .unwrap();
        reg.set_user("audio.channels", SettingValue::Text("surround_5_1".into()))
            .unwrap();
        clear_studio_source();
        let dsp_from_settings = AudioMixDspConfig::try_from_registry(Some(&reg)).unwrap();
        assert!(dsp_from_settings.desktop_capture_enabled);
        assert_eq!(
            dsp_from_settings.effective_desktop_selectors(),
            vec!["Speakers (6ch)".to_string(), "Headphones".to_string()]
        );

        select_studio_source(StudioDesktopSelection {
            enabled: true,
            device: Some("app-node-42".into()),
            device_name: Some("MediaPlayer".into()),
            kind: Some("application".into()),
            sync_offset_ms: 0.0,
            sample_rate: 96_000,
            channels: 6,
            queue_limit_ms: None,
            resource_mode: Some("yolo".into()),
        });
        let dsp_selected = AudioMixDspConfig::try_from_registry(Some(&reg)).unwrap();
        assert!(dsp_selected.desktop_capture_enabled);
        assert_eq!(dsp_selected.channel_count, 6);
        assert_eq!(
            dsp_selected.effective_desktop_selectors()[0],
            "app_audio:app-node-42"
        );

        // Explicit missing monitor and application selectors must surface errors instead of
        // silently skipping open failures.
        assert!(
            AudioSource::open_selected(
                &["nonexistent-monitor-device-xyz".to_string()],
                false,
                2,
                0.0,
            )
            .is_err(),
            "missing selected desktop monitor must return an error"
        );
        assert!(
            AudioSource::open_selected(
                &["app_audio:pid:4294967292".to_string()],
                false,
                2,
                0.0,
            )
            .is_err(),
            "dead/missing selected app_audio PID must return an error"
        );
        assert!(
            DesktopAudioFrameSource::open_for_kind_with_budget(
                disc_library::desktop_audio_loopback::SourceTargetKind::Application,
                "default",
                None,
                None,
                0.0,
            )
            .is_err(),
            "ApplicationAudio without an explicit process/app target must not fall back to default monitor"
        );

        #[cfg(windows)]
        {
            let pid_selector = format!("app_audio:pid:{}", std::process::id());
            let app_src = DesktopAudioFrameSource::open_with_budget(
                &pid_selector,
                None,
                Some(disc_library::memory_budget::ResourceMode::Standard),
                0.0,
            )
            .expect("Windows per-process loopback frame source should open for current PID");
            let (_, expected_limit) =
                disc_library::desktop_audio_loopback::resolve_queue_limit_samples(
                    app_src.native_sample_rate(),
                    app_src.native_channels(),
                    None,
                    Some(disc_library::memory_budget::ResourceMode::Standard),
                );
            assert_eq!(app_src.queue_limit_samples(), expected_limit);
            assert!(app_src.describe().contains("wasapi application audio loopback"));
        }

        // 2. Live AudioSource wrapping a 6ch 96 kHz desktop/app fixture preserves
        //    all 6 discrete channels into the Studio mixer, updates Track 3 meter,
        //    and respects Track 3 mute/gain faders.
        let mut settings = EngineSettings::default();
        settings.automation.levels = false;
        let mut scenes = super::super::scene::SceneSet::default_set();
        let (w, h) = (scenes.scenes[0].width, scenes.scenes[0].height);
        scenes.scenes[0].layers.push(Layer::full_canvas(
            "AppAudio",
            SourceSpec {
                kind: SourceKind::ApplicationAudio,
                id: "app_audio:player".into(),
            },
            w,
            h,
        ));
        scenes.scenes[0].layers.push(Layer::full_canvas(
            "DesktopMonitor",
            SourceSpec {
                kind: SourceKind::AudioOutput,
                id: "audio_output:speakers".into(),
            },
            w,
            h,
        ));
        let discovered = audio_sources(&scenes);
        assert!(discovered.contains(&"app_audio:player".to_string()));
        assert!(discovered.contains(&"audio_output:speakers".to_string()));

        let mut session = StudioSession::load_with_scenes(&settings, scenes).unwrap();
        session.registry_mut().register(
            "app_audio:player",
            Box::new(DesktopAudioFrameSource::from_source(
                Box::new(TestToneSource::multichannel(0.5, 48_000, 6, 440.0, 0.35)),
                0.0,
            )),
        );
        session.registry_mut().register(
            "audio_output:speakers",
            Box::new(DesktopAudioFrameSource::from_source(
                Box::new(TestToneSource::multichannel(0.5, 96_000, 6, 220.0, 0.25)),
                0.0,
            )),
        );

        let mut audio = AudioSource::from_loopback_source(
            Box::new(TestToneSource::multichannel(0.5, 96_000, 6, 330.0, 0.45)),
            0.0,
        );
        assert!(
            audio.backend_note().is_some_and(|n| n.contains("6 ch")),
            "backend_note should describe the active multichannel desktop source"
        );
        let (loop_chunk, _) = audio.read_inputs().unwrap();
        let loop_chunk = loop_chunk.expect("loopback chunk delivered");
        assert_eq!(loop_chunk.channels, 6);
        assert_eq!(loop_chunk.sample_rate, 48_000);

        let mut dsp_state = AudioMixDspState::default();
        let tracks = std::collections::BTreeMap::new();
        let solos = std::collections::BTreeSet::new();
        let mixed = mix_scene_audio(
            &mut session,
            100,
            Some(loop_chunk.clone()),
            None,
            &tracks,
            &solos,
            &dsp_selected,
            &mut dsp_state,
            None,
        )
        .unwrap();
        let program = mixed.program.expect("program bus mixed");
        assert_eq!(program.channels, 6, "5.1 desktop mix must preserve 6 channels");
        assert!(
            program.samples.iter().any(|&s| s.abs() > 1000),
            "mixed program audio must carry real desktop/app energy"
        );
        assert!(
            mixed.measured.get(&3).is_some_and(|&(lvl, pk)| lvl > 0.0 && pk > 0.0),
            "Track 3 (Desktop / Loopback) meter must report live level"
        );
        assert!(mixed.isolated_desktop.is_some());
        assert_eq!(mixed.isolated_sources.len(), 2, "both app_audio and audio_output layers mixed");

        // Muting Track 3 silences the desktop loopback bus cleanly.
        let mut muted_tracks = std::collections::BTreeMap::new();
        muted_tracks.insert(3u64, (true, 0.0));
        let mixed_muted = mix_scene_audio(
            &mut session,
            200,
            Some(loop_chunk),
            None,
            &muted_tracks,
            &solos,
            &dsp_selected,
            &mut dsp_state,
            None,
        )
        .unwrap();
        assert!(mixed_muted.isolated_desktop.is_none());
        assert_eq!(mixed_muted.measured.get(&3), Some(&(0.0, 0.0)));

        // 2. Selected sample_rate and >8 channels (12ch @ 96 kHz) are applied
        //    end-to-end by AudioMixDspConfig, DesktopAudioFrameSource, and
        //    mix_scene_audio without any eight-channel ceiling.
        select_studio_source(StudioDesktopSelection {
            enabled: true,
            device: Some("atmos-bus".into()),
            device_name: Some("Atmos 12ch Bus".into()),
            kind: Some("monitor".into()),
            sync_offset_ms: 0.0,
            sample_rate: 96_000,
            channels: 12,
            queue_limit_ms: Some(0),
            resource_mode: Some("yolo".into()),
        });
        let dsp_12ch = AudioMixDspConfig::try_from_registry(Some(&reg)).unwrap();
        assert_eq!(
            dsp_12ch.sample_rate, 96_000,
            "StudioDesktopSelection.sample_rate must be applied to AudioMixDspConfig"
        );
        assert_eq!(
            dsp_12ch.channel_count, 12,
            "StudioDesktopSelection.channels (>8) must be applied without an 8-channel cap"
        );
        let dsp_12ch_no_reg = AudioMixDspConfig::try_from_registry(None).unwrap();
        assert_eq!(dsp_12ch_no_reg.sample_rate, 96_000);
        assert_eq!(dsp_12ch_no_reg.channel_count, 12);

        // Native 12-channel source wrapped without explicit format preserves all 12 channels.
        let mut native_12ch = DesktopAudioFrameSource::from_source(
            Box::new(TestToneSource::multichannel(0.2, 96_000, 12, 330.0, 0.4)),
            0.0,
        );
        assert_eq!(
            native_12ch.channels(),
            12,
            "DesktopAudioFrameSource::channels must not clamp 12ch to 8"
        );
        let native_12ch_chunk = native_12ch.read_chunk().unwrap().expect("12ch chunk");
        assert_eq!(
            native_12ch_chunk.channels, 12,
            "DesktopAudioFrameSource::read_chunk must not clamp 12ch to 8"
        );

        // Explicit format selection (96 kHz, 12ch) applies both rate and uncapped channels.
        let mut formatted_12ch = DesktopAudioFrameSource::from_source_with_format(
            Box::new(TestToneSource::multichannel(0.2, 48_000, 12, 440.0, 0.45)),
            0.0,
            96_000,
            12,
        );
        assert_eq!(formatted_12ch.sample_rate(), 96_000);
        assert_eq!(formatted_12ch.channels(), 12);
        let chunk_12ch_96k = formatted_12ch
            .read_chunk()
            .unwrap()
            .expect("96 kHz 12ch chunk");
        assert_eq!(chunk_12ch_96k.sample_rate, 96_000);
        assert_eq!(chunk_12ch_96k.channels, 12);

        // Verify channel 11 (above 8ch ceiling) carries real energy before and after mix_scene_audio
        // with EQ, noise suppression, and lookahead limiter active.
        let ch11_in_peak = chunk_12ch_96k
            .samples
            .chunks_exact(12)
            .fold(0i16, |m, f| m.max(f[11].abs()));
        assert!(ch11_in_peak > 1000, "ch11 input energy missing: {ch11_in_peak}");

        let mut dsp_12ch_fx = dsp_12ch.clone();
        dsp_12ch_fx.eq_enabled = true;
        dsp_12ch_fx.noise_suppression_enabled = true;
        dsp_12ch_fx.limiter_enabled = true;
        let mut dsp_12ch_state = AudioMixDspState::default();
        // Run two blocks so lookahead delay line flushes active samples.
        let _ = mix_scene_audio(
            &mut session,
            300,
            Some(chunk_12ch_96k.clone()),
            None,
            &tracks,
            &solos,
            &dsp_12ch_fx,
            &mut dsp_12ch_state,
            None,
        )
        .unwrap();
        let mixed_12ch = mix_scene_audio(
            &mut session,
            350,
            Some(chunk_12ch_96k),
            None,
            &tracks,
            &solos,
            &dsp_12ch_fx,
            &mut dsp_12ch_state,
            None,
        )
        .unwrap();
        let prog_12ch = mixed_12ch.program.expect("12ch 96 kHz program mix");
        assert_eq!(prog_12ch.sample_rate, 96_000);
        assert_eq!(prog_12ch.channels, 12);
        let ch11_out_peak = prog_12ch
            .samples
            .chunks_exact(12)
            .fold(0i16, |m, f| m.max(f[11].abs()));
        assert!(
            ch11_out_peak > 500,
            "12ch mix_scene_audio lost channel 11 energy (peak={ch11_out_peak})"
        );
    }

    #[test]
    fn uncapped_recording_and_live_replay_tracks_exceed_six_while_default_stays_six() {
        use disc_library::settings_registry::{SettingValue, SettingsRegistry};

        struct TaggedToneSource(i16);
        impl FrameSource for TaggedToneSource {
            fn read_frame(&mut self) -> R<Option<Frame>> {
                Ok(None)
            }
            fn take_audio(&mut self, _pts_ms: u64) -> R<Option<AudioChunk>> {
                Ok(Some(AudioChunk {
                    sample_rate: 48_000,
                    channels: 2,
                    samples: [self.0, -self.0].repeat(128),
                }))
            }
        }

        // 1. Default setting stays six tracks ("1,2,3,4,5,6") without forcing extra recording tracks.
        let default_reg = SettingsRegistry::new();
        assert_eq!(
            default_reg.get_text("output.record_audio_tracks").unwrap(),
            "1,2,3,4,5,6"
        );
        assert!(studio_extra_audio_track_ids(Some(&default_reg)).is_empty());

        // 2. Explicit configuration beyond six tracks is preserved uncapped across
        //    AudioMixDspConfig, studio_extra_audio_track_ids, and ContainerEncodeOptions.
        let mut reg = SettingsRegistry::new();
        reg.set_user("audio.limiter_enabled", SettingValue::Bool(false))
            .unwrap();
        reg.set_user(
            "output.record_audio_tracks",
            SettingValue::Text("1,2,3,4,5,6,7,8,9,10".into()),
        )
        .unwrap();
        let dsp = AudioMixDspConfig::try_from_registry(Some(&reg)).unwrap();
        assert_eq!(
            dsp.enabled_tracks,
            Some((1u64..=10).collect()),
            "enabled_tracks must not truncate tracks above 6"
        );
        let extra_ids = studio_extra_audio_track_ids(Some(&reg));
        assert_eq!(extra_ids, vec![2, 3, 4, 5, 6, 7, 8, 9, 10]);

        let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
            crate::container_recording::RecordingContainer::Mp4,
            64,
            64,
            (25, 1),
            512,
            Some((48_000, 2)),
        );
        let bus = configure_studio_extra_tracks(&mut opts, &extra_ids, 2, Some(&reg));
        assert!(bus.is_some());
        assert_eq!(opts.extra_audio_tracks.len(), 9);
        assert_eq!(opts.extra_audio_tracks[5].name, "Track 7 (Source 4)");
        assert_eq!(opts.extra_audio_tracks[8].name, "Track 10 (Source 7)");

        // 3. Build a scene with 7 distinct visible media audio sources (Studio Tracks 4..=10)
        //    plus live Desktop (Track 3) and Mic (Track 2) and verify mix_scene_audio +
        //    collect_live_replay_aux_packets feed all 10 tracks without a 6-track cap.
        let make_seven_source_session = || {
            let mut scenes = super::super::scene::SceneSet::default_set();
            for i in 1..=7u64 {
                scenes.scenes[0].layers.push(Layer::full_canvas(
                    &format!("Src{i}"),
                    SourceSpec {
                        kind: SourceKind::MediaFile,
                        id: format!("media-{i}.mp4"),
                    },
                    64,
                    64,
                ));
            }
            let mut studio = StudioSession::new(&EngineSettings::default(), scenes).unwrap();
            for i in 1..=7i16 {
                studio.registry_mut().register(
                    &format!("media-{i}.mp4"),
                    Box::new(TaggedToneSource(i * 500)),
                );
            }
            studio
        };

        let desk = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: [100i16, -100].repeat(128),
        };
        let mic = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: [200i16, -200].repeat(128),
        };

        let mut s = make_seven_source_session();
        let mut dsp_state = AudioMixDspState::default();
        let mixed = mix_scene_audio(
            &mut s,
            40,
            Some(desk.clone()),
            Some(mic.clone()),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut dsp_state,
            None,
        )
        .unwrap();

        assert_eq!(mixed.recorded_tracks.len(), 10);
        for tid in 1u64..=10 {
            assert!(
                mixed.recorded_tracks.contains_key(&tid),
                "recorded_tracks missing Track {tid}"
            );
        }
        for i in 1..=7u64 {
            let tid = 3 + i;
            let expected = (i as i16) * 500;
            assert_eq!(
                mixed.recorded_tracks.get(&tid).unwrap().samples[0..2],
                [expected, -expected],
                "Track {tid} isolated sample mismatch"
            );
        }

        let aux_packets = collect_live_replay_aux_packets(
            mixed.isolated_mic.as_ref(),
            mixed.isolated_desktop.as_ref(),
            &mixed.isolated_sources,
            &std::collections::BTreeMap::new(),
            &std::collections::BTreeSet::new(),
            None,
            &dsp,
            40,
        );
        let aux_ids: Vec<u32> = aux_packets
            .iter()
            .filter_map(|p| p.kind.audio_track_index())
            .collect();
        assert_eq!(
            aux_ids,
            vec![1, 3, 4, 5, 6, 7, 8, 9, 10],
            "replay producer must emit Mic(1), Desktop(3), and all 7 scene source aux tracks(4..=10)"
        );
        for i in 1..=7u32 {
            let aux_id = 3 + i;
            let pkt = aux_packets
                .iter()
                .find(|p| p.kind == ReplayKind::AudioAux(aux_id))
                .unwrap();
            let first_sample = i16::from_le_bytes([pkt.bytes[0], pkt.bytes[1]]);
            assert_eq!(first_sample, (i as i16) * 500);
        }

        // 4. Selective configuration including tracks > 6 (`1,4,7,9`) restricts both
        //    recorded_tracks and replay aux packets to the chosen subset.
        let mut sel_reg = SettingsRegistry::new();
        sel_reg
            .set_user("audio.limiter_enabled", SettingValue::Bool(false))
            .unwrap();
        sel_reg
            .set_user("output.record_audio_tracks", SettingValue::Text("1,4,7,9".into()))
            .unwrap();
        let sel_dsp = AudioMixDspConfig::try_from_registry(Some(&sel_reg)).unwrap();
        assert_eq!(studio_extra_audio_track_ids(Some(&sel_reg)), vec![4, 7, 9]);
        let mut sel_session = make_seven_source_session();
        let mut sel_state = AudioMixDspState::default();
        let sel_mixed = mix_scene_audio(
            &mut sel_session,
            40,
            Some(desk),
            Some(mic),
            &Default::default(),
            &Default::default(),
            &sel_dsp,
            &mut sel_state,
            None,
        )
        .unwrap();
        assert_eq!(
            sel_mixed.recorded_tracks.keys().copied().collect::<Vec<_>>(),
            vec![1, 4, 7, 9]
        );
        let sel_aux = collect_live_replay_aux_packets(
            sel_mixed.isolated_mic.as_ref(),
            sel_mixed.isolated_desktop.as_ref(),
            &sel_mixed.isolated_sources,
            &std::collections::BTreeMap::new(),
            &std::collections::BTreeSet::new(),
            None,
            &sel_dsp,
            40,
        );
        let sel_aux_ids: Vec<u32> = sel_aux
            .iter()
            .filter_map(|p| p.kind.audio_track_index())
            .collect();
        assert_eq!(sel_aux_ids, vec![4, 7, 9]);

        // 5. VOD track index > 6 is honored without clamping to 6.
        let mut vod_reg = SettingsRegistry::new();
        vod_reg
            .set_user("stream.vod_track_enabled", SettingValue::Bool(true))
            .unwrap();
        vod_reg
            .set_user("stream.vod_track_index", SettingValue::Int(8))
            .unwrap();
        assert_eq!(studio_extra_audio_track_ids(Some(&vod_reg)), vec![8]);
    }

    #[test]
    fn owned_container_sink_write_bundle_preserves_derived_speech_boost_and_stems() {
        use crate::caption_burn_in::CaptionBurnInPacketSink;
        use crate::container_recording::{
            ContainerEncodeOptions, ContainerMediaSink, RecordingContainer,
        };
        use disc_library::settings_registry::SettingsRegistry;

        let dir = std::env::temp_dir().join(format!(
            "disc-owned-sink-speech-boost-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let rate = 48_000usize;
        let frames_per_packet = 1_600usize; // 1/30 s at 48 kHz
        let make_speech_i16_bytes = |block_idx: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(frames_per_packet * 2 * 2);
            for n in 0..frames_per_packet {
                let t = (block_idx * frames_per_packet + n) as f64 / rate as f64;
                let env = 0.5 + 0.5 * (2.0 * std::f64::consts::PI * 4.0 * t).sin();
                let carrier = 0.35 * (2.0 * std::f64::consts::PI * 1_400.0 * t).sin();
                let s = (env * carrier * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
                out.extend_from_slice(&s.to_le_bytes());
                out.extend_from_slice(&s.to_le_bytes());
            }
            out
        };
        let video_bytes = vec![96u8; 64 * 48 * 4];

        // 1. Default registry enables speech_boost with zero caller-fed extra tracks.
        //    Through AdGateSink -> PausingSink -> CaptionBurnInPacketSink -> OwnedContainerSink,
        //    write_packet/write_bundle(&pkt, &[]) must succeed and write Primary + Speech Boost.
        let plain_path = dir.join("studio-speech-boost.mp4");
        let reg = SettingsRegistry::new();
        let mut plain_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            64,
            48,
            (30, 1),
            800,
            Some((rate as u32, 2)),
        );
        plain_opts.apply_registry(&reg).unwrap();
        let plain_container = ContainerMediaSink::create(&plain_path, plain_opts).unwrap();
        assert_eq!(plain_container.extra_audio_tracks_carried(), 1);
        assert_eq!(plain_container.external_extra_audio_tracks_carried(), 0);
        let pause = Arc::new(Mutex::new(PauseController::new()));
        let ad_gate = Arc::new(AtomicBool::new(false));
        let mut plain_stack = AdGateSink {
            inner: Box::new(PausingSink {
                inner: Box::new(CaptionBurnInPacketSink::live(
                    Box::new(OwnedContainerSink {
                        sink: Some(plain_container),
                        audio_channels: 2,
                        extra_track_ids: Vec::new(),
                        extra_track_bus: None,
                    }),
                    64,
                    48,
                    None,
                )),
                pause: pause.clone(),
            }),
            paused: ad_gate.clone(),
        };
        let spurious_stem = vec![0.1f32; frames_per_packet * 2];
        for i in 0..8usize {
            let pts_ms = (i as u64) * 33;
            plain_stack
                .write_packet(&Packet {
                    kind: if i == 0 {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms,
                    bytes: video_bytes.clone(),
                })
                .unwrap();
            let audio_pkt = Packet {
                kind: PacketKind::Audio,
                pts_ms,
                bytes: make_speech_i16_bytes(i),
            };
            if i == 0 {
                let err = plain_stack
                    .write_bundle(&audio_pkt, &[&spurious_stem])
                    .unwrap_err();
                assert!(
                    err.contains("track layout or clock"),
                    "unexpected layout mismatch error: {err}"
                );
            }
            plain_stack.write_packet(&audio_pkt).unwrap();
        }
        plain_stack.finish().unwrap();
        let plain_tracks = disc_library::media_pipeline::mp4::read_tracks(&plain_path).unwrap();
        let plain_audio: Vec<_> = plain_tracks.iter().filter(|t| t.is_audio()).collect();
        assert_eq!(
            plain_audio.len(),
            2,
            "expected primary + derived Speech Boost audio tracks, got {}",
            plain_audio.len()
        );
        assert_eq!(plain_audio[1].name, "Speech Boost");
        assert!(plain_audio.iter().all(|t| !t.sizes.is_empty()));

        // 2. Per-app labelled stems + default speech_boost through CaptionBurnInPacketSink:
        //    both application stems and the derived Speech Boost track must survive end to end.
        let app_path = dir.join("studio-app-stems-speech-boost.mp4");
        let labels = vec!["Game".to_owned(), "Voice".to_owned()];
        let mut app_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            64,
            48,
            (30, 1),
            800,
            Some((rate as u32, 2)),
        );
        app_opts.apply_registry(&reg).unwrap();
        configure_application_recording(&mut app_opts, &labels).unwrap();
        let app_container = ContainerMediaSink::create(&app_path, app_opts).unwrap();
        assert_eq!(app_container.extra_audio_tracks_carried(), 3);
        assert_eq!(app_container.external_extra_audio_tracks_carried(), 2);
        let mut app_stack = AdGateSink {
            inner: Box::new(PausingSink {
                inner: Box::new(CaptionBurnInPacketSink::live(
                    Box::new(OwnedContainerSink {
                        sink: Some(app_container),
                        audio_channels: 2,
                        extra_track_ids: Vec::new(),
                        extra_track_bus: None,
                    }),
                    64,
                    48,
                    None,
                )),
                pause,
            }),
            paused: ad_gate,
        };
        let game_stem = vec![0.2f32; frames_per_packet * 2];
        let voice_stem = vec![0.35f32; frames_per_packet * 2];
        for i in 0..8usize {
            let pts_ms = (i as u64) * 33;
            app_stack
                .write_packet(&Packet {
                    kind: if i == 0 {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms,
                    bytes: video_bytes.clone(),
                })
                .unwrap();
            let audio_pkt = Packet {
                kind: PacketKind::Audio,
                pts_ms,
                bytes: make_speech_i16_bytes(i),
            };
            if i == 0 {
                let wrong_count = app_stack
                    .write_bundle(&audio_pkt, &[&game_stem])
                    .unwrap_err();
                assert!(wrong_count.contains("track layout or clock"), "{wrong_count}");
                let wrong_len = app_stack
                    .write_bundle(&audio_pkt, &[&game_stem[..16], &voice_stem])
                    .unwrap_err();
                assert!(wrong_len.contains("track layout or clock"), "{wrong_len}");
            }
            app_stack
                .write_bundle(&audio_pkt, &[&game_stem, &voice_stem])
                .unwrap();
        }
        app_stack.finish().unwrap();
        let app_tracks = disc_library::media_pipeline::mp4::read_tracks(&app_path).unwrap();
        let app_audio: Vec<_> = app_tracks.iter().filter(|t| t.is_audio()).collect();
        assert_eq!(
            app_audio.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
            vec!["Program Mix", "Game", "Voice", "Speech Boost"]
        );
        assert!(app_audio.iter().all(|t| !t.sizes.is_empty()));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_capture_regions_are_even_and_usable() {
        // The platform may or may not have a display here; either way the
        // region the host picks is one the encoder can take.
        match DisplaySource::primary_display() {
            Ok(rect) => {
                assert_eq!(rect.width % 2, 0);
                assert_eq!(rect.height % 2, 0);
                assert!(rect.width >= 2 && rect.height >= 2);
            }
            Err(e) => {
                assert!(e.contains("display"), "unexpected error: {e}");
            }
        }
    }

    #[test]
    fn live_ad_skip_debounce_honors_custom_uncapped_and_live_updated_counts_on_real_frames() {
        fn active_frame(seed: u32, pts_ms: u64) -> Frame {
            let mut frame = Frame::new(64, 64, pts_ms);
            let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
            for y in 0..64 {
                for x in 0..64 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let v = 60 + (((state >> 24) % 160) as u8) / 2;
                    frame.set_pixel(x, y, [v, v, v, 255]);
                }
            }
            frame
        }
        fn ad_frame(toggle: bool, pts_ms: u64) -> Frame {
            // Both alternating BGRA colours must be bright (Rec. 601 mean luma > 90)
            // and highly saturated (chroma > 125) with high inter-frame delta so every
            // frame in an alternating commercial sequence classifies as CommercialAd.
            //   toggle=true:  [60, 200, 255, 255] -> luma 200, chroma 195
            //   toggle=false: [255, 190, 50, 255] -> luma 155, chroma 205
            let px = if toggle {
                [60, 200, 255, 255]
            } else {
                [255, 190, 50, 255]
            };
            Frame::solid(px, 64, 64, pts_ms)
        }

        // Verify real frame analysis produces ActiveVideo and CommercialAd on these frames,
        // including the dim-to-bright commercial pair where the current frame has mean luma > 90.
        let p0 = active_frame(1, 0);
        let p1 = active_frame(2, 33);
        assert_eq!(analyze_frame(&p1, Some(&p0), None).visual, VisualKind::ActiveVideo);
        let dim_prev = Frame::solid([255, 60, 60, 255], 64, 64, 33);
        let a0 = ad_frame(false, 66);
        let a1 = ad_frame(true, 100);
        let dim_to_bright = analyze_frame(&a1, Some(&dim_prev), None);
        assert_eq!(dim_to_bright.visual, VisualKind::CommercialAd);
        assert!(dim_to_bright.mean_luma > 90);
        let pair_ab = analyze_frame(&a1, Some(&a0), None);
        assert_eq!(pair_ab.visual, VisualKind::CommercialAd);
        assert!(pair_ab.mean_luma > 90);
        let pair_ba = analyze_frame(&a0, Some(&a1), None);
        assert_eq!(pair_ba.visual, VisualKind::CommercialAd);
        assert!(pair_ba.mean_luma > 90);

        // 1. Default debounce remains 6 enter / 4 resume.
        let mut default_tracker =
            LiveAdSkipTracker::new(AdSkipDebounceConfig::default(), true, true);
        let mut default_markers = Vec::new();
        let mut prev = active_frame(10, 0);
        for i in 1..=5u64 {
            let cur = ad_frame(i % 2 == 1, i * 33);
            let analysis = analyze_frame(&cur, Some(&prev), None);
            assert_eq!(analysis.visual, VisualKind::CommercialAd);
            assert_eq!(
                default_tracker.observe(analysis.visual, i * 33, &mut default_markers),
                None,
                "default config must not enter ad break before frame 6"
            );
            prev = cur;
        }
        let cur6 = ad_frame(false, 6 * 33);
        let analysis6 = analyze_frame(&cur6, Some(&prev), None);
        assert_eq!(analysis6.visual, VisualKind::CommercialAd);
        assert_eq!(
            default_tracker.observe(analysis6.visual, 6 * 33, &mut default_markers),
            Some(true)
        );
        assert!(default_tracker.in_ad_break());
        prev = cur6;
        for i in 1..=3u64 {
            let cur = active_frame(20 + i as u32, (6 + i) * 33);
            let analysis = analyze_frame(&cur, Some(&prev), None);
            assert_eq!(analysis.visual, VisualKind::ActiveVideo);
            assert_eq!(
                default_tracker.observe(analysis.visual, (6 + i) * 33, &mut default_markers),
                None,
                "default config must not resume before frame 4"
            );
            prev = cur;
        }
        let cur_res = active_frame(99, 10 * 33);
        let analysis_res = analyze_frame(&cur_res, Some(&prev), None);
        assert_eq!(analysis_res.visual, VisualKind::ActiveVideo);
        assert_eq!(
            default_tracker.observe(analysis_res.visual, 10 * 33, &mut default_markers),
            Some(false)
        );
        assert!(!default_tracker.in_ad_break());

        // 2. Custom short counts (enter=2, resume=1) enter and resume immediately at 2 and 1.
        let mut fast = LiveAdSkipTracker::new(AdSkipDebounceConfig::new(2, 1), true, true);
        let mut fast_markers = Vec::new();
        let prev = active_frame(100, 0);
        let ad1 = ad_frame(false, 33);
        let a1_an = analyze_frame(&ad1, Some(&prev), None);
        assert_eq!(a1_an.visual, VisualKind::CommercialAd);
        assert_eq!(fast.observe(a1_an.visual, 33, &mut fast_markers), None);
        let ad2 = ad_frame(true, 66);
        let a2_an = analyze_frame(&ad2, Some(&ad1), None);
        assert_eq!(a2_an.visual, VisualKind::CommercialAd);
        assert_eq!(fast.observe(a2_an.visual, 66, &mut fast_markers), Some(true));
        assert!(fast.in_ad_break());
        assert_eq!(fast.ads_skipped_frames(), 1);
        let prog1 = active_frame(101, 100);
        let p1_an = analyze_frame(&prog1, Some(&ad2), None);
        assert_eq!(p1_an.visual, VisualKind::ActiveVideo);
        assert_eq!(fast.observe(p1_an.visual, 100, &mut fast_markers), Some(false));
        assert!(!fast.in_ad_break());
        assert_eq!(fast_markers.len(), 2);
        assert_eq!(fast_markers[0].kind, "commercial_start");
        assert_eq!(fast_markers[1].kind, "program_resume");

        // 3. High / uncapped counts (enter=12, resume=8; and 100_000 / 50_000) never trigger at 6/4.
        let mut slow = LiveAdSkipTracker::new(AdSkipDebounceConfig::new(12, 8), true, true);
        let mut slow_markers = Vec::new();
        let mut slow_prev = active_frame(200, 0);
        for i in 1..=11u64 {
            let cur = ad_frame(i % 2 == 1, i * 33);
            let analysis = analyze_frame(&cur, Some(&slow_prev), None);
            assert_eq!(analysis.visual, VisualKind::CommercialAd);
            assert_eq!(slow.observe(analysis.visual, i * 33, &mut slow_markers), None);
            slow_prev = cur;
        }
        assert!(!slow.in_ad_break());
        let slow_ad12 = ad_frame(false, 12 * 33);
        let slow_ad12_an = analyze_frame(&slow_ad12, Some(&slow_prev), None);
        assert_eq!(slow_ad12_an.visual, VisualKind::CommercialAd);
        assert_eq!(slow.observe(slow_ad12_an.visual, 12 * 33, &mut slow_markers), Some(true));
        slow_prev = slow_ad12;
        for i in 1..=7u64 {
            let cur = active_frame(220 + i as u32, (12 + i) * 33);
            let analysis = analyze_frame(&cur, Some(&slow_prev), None);
            assert_eq!(analysis.visual, VisualKind::ActiveVideo);
            assert_eq!(slow.observe(analysis.visual, (12 + i) * 33, &mut slow_markers), None);
            slow_prev = cur;
        }
        assert!(slow.in_ad_break());
        let slow_res8 = active_frame(299, 20 * 33);
        let slow_res8_an = analyze_frame(&slow_res8, Some(&slow_prev), None);
        assert_eq!(slow_res8_an.visual, VisualKind::ActiveVideo);
        assert_eq!(slow.observe(slow_res8_an.visual, 20 * 33, &mut slow_markers), Some(false));

        let uncapped = AdSkipDebounceConfig::new(100_000, 50_000);
        assert_eq!(uncapped.enter_frames, 100_000);
        assert_eq!(uncapped.resume_frames, 50_000);

        // 4. Runtime live update mid-session changes thresholds on subsequent real frames.
        slow.set_config(AdSkipDebounceConfig::new(1, 2));
        let dyn_ad = ad_frame(true, 700);
        let dyn_ad_an = analyze_frame(&dyn_ad, Some(&slow_res8), None);
        assert_eq!(dyn_ad_an.visual, VisualKind::CommercialAd);
        assert_eq!(slow.observe(dyn_ad_an.visual, 700, &mut slow_markers), Some(true));
        let dyn_p1 = active_frame(301, 733);
        let dyn_p1_an = analyze_frame(&dyn_p1, Some(&dyn_ad), None);
        assert_eq!(dyn_p1_an.visual, VisualKind::ActiveVideo);
        assert_eq!(slow.observe(dyn_p1_an.visual, 733, &mut slow_markers), None);
        let dyn_p2 = active_frame(302, 766);
        let dyn_p2_an = analyze_frame(&dyn_p2, Some(&dyn_p1), None);
        assert_eq!(dyn_p2_an.visual, VisualKind::ActiveVideo);
        assert_eq!(slow.observe(dyn_p2_an.visual, 766, &mut slow_markers), Some(false));
    }

    #[test]
    fn live_ad_skip_debounce_resolves_settings_cli_env_and_explicit_precedence() {
        let _guard = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        std::env::remove_var("DISC_CAPTURE_AD_SKIP_ENTER_FRAMES");
        std::env::remove_var("DISC_CAPTURE_AD_SKIP_RESUME_FRAMES");

        let default_studio = super::super::super::config::StudioSettings::default();
        assert_eq!(
            AdSkipDebounceConfig::resolve(&default_studio, None),
            AdSkipDebounceConfig::new(6, 4)
        );

        let mut reg = disc_library::settings_registry::SettingsRegistry::new();
        reg.set_user(
            "capture.ad_skip_enter_frames",
            disc_library::settings_registry::SettingValue::Int(11),
        )
        .unwrap();
        reg.set_user(
            "capture.ad_skip_resume_frames",
            disc_library::settings_registry::SettingValue::Int(7),
        )
        .unwrap();
        assert_eq!(
            AdSkipDebounceConfig::resolve(&default_studio, Some(&reg)),
            AdSkipDebounceConfig::new(11, 7)
        );

        // CLI overrides outrank persisted studio.json settings with no upper cap.
        crate::overrides::set_cli_override(
            "capture_ad_skip_enter_frames",
            "--capture-ad-skip-enter-frames",
            "25000",
        );
        crate::overrides::set_cli_override(
            "capture_ad_skip_resume_frames",
            "--capture-ad-skip-resume-frames",
            "15000",
        );
        assert_eq!(
            AdSkipDebounceConfig::resolve(&default_studio, Some(&reg)),
            AdSkipDebounceConfig::new(25_000, 15_000)
        );

        // Explicit per-session StudioSettings outrank both registry and CLI (even back to 6/4).
        let mut explicit_studio = super::super::super::config::StudioSettings::default();
        explicit_studio.ad_skip_enter_frames = 6;
        explicit_studio.ad_skip_enter_frames_explicit = true;
        explicit_studio.ad_skip_resume_frames = 4;
        explicit_studio.ad_skip_resume_frames_explicit = true;
        assert_eq!(
            AdSkipDebounceConfig::resolve(&explicit_studio, Some(&reg)),
            AdSkipDebounceConfig::new(6, 4)
        );

        // Non-explicit StudioSettings values must NOT override CLI even if non-default.
        let mut non_explicit_studio = super::super::super::config::StudioSettings::default();
        non_explicit_studio.ad_skip_enter_frames = 11;
        non_explicit_studio.ad_skip_enter_frames_explicit = false;
        non_explicit_studio.ad_skip_resume_frames = 7;
        non_explicit_studio.ad_skip_resume_frames_explicit = false;
        assert_eq!(
            AdSkipDebounceConfig::resolve(&non_explicit_studio, Some(&reg)),
            AdSkipDebounceConfig::new(25_000, 15_000)
        );

        crate::overrides::clear_cli_overrides();
    }

    #[test]
    fn live_ad_skip_debounce_breaks_enter_and_resume_streaks_on_neutral_visual_classes() {
        fn active_frame(seed: u32, pts_ms: u64) -> Frame {
            let mut frame = Frame::new(64, 64, pts_ms);
            let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
            for y in 0..64 {
                for x in 0..64 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let v = 60 + (((state >> 24) % 160) as u8) / 2;
                    frame.set_pixel(x, y, [v, v, v, 255]);
                }
            }
            frame
        }
        fn ad_frame(toggle: bool, pts_ms: u64) -> Frame {
            let px = if toggle {
                [60, 200, 255, 255]
            } else {
                [255, 190, 50, 255]
            };
            Frame::solid(px, 64, 64, pts_ms)
        }
        fn black_frame(pts_ms: u64) -> Frame {
            Frame::solid([0, 0, 0, 255], 64, 64, pts_ms)
        }
        fn credits_frame(band_y: u32, pts_ms: u64) -> Frame {
            let mut frame = Frame::solid([4, 4, 4, 255], 64, 64, pts_ms);
            for y in band_y..(band_y + 8).min(64) {
                for x in 0..64 {
                    frame.set_pixel(x, y, [240, 240, 240, 255]);
                }
            }
            frame
        }

        // Verify each neutral class (Black, Static, ScrollingCredits) breaks BOTH
        // the CommercialAd enter streak and the ActiveVideo resume streak on real frames.
        for neutral_kind in [
            VisualKind::Black,
            VisualKind::Static,
            VisualKind::ScrollingCredits,
        ] {
            let mut tracker = LiveAdSkipTracker::new(AdSkipDebounceConfig::new(2, 2), true, true);
            let mut markers = Vec::new();
            let mut pts = 0u64;
            let mut prev = active_frame(1, pts);

            // 1) Ad #1 -> streak = 1 (not entered).
            pts += 33;
            let ad1 = ad_frame(false, pts);
            let a1 = analyze_frame(&ad1, Some(&prev), None);
            assert_eq!(a1.visual, VisualKind::CommercialAd);
            assert_eq!(tracker.observe(a1.visual, pts, &mut markers), None);
            assert!(!tracker.in_ad_break());
            prev = ad1;

            // 2) Neutral frame MUST reset ad_streak back to 0.
            pts += 33;
            let neutral = match neutral_kind {
                VisualKind::Black => black_frame(pts),
                VisualKind::Static => {
                    let mut dup = prev.clone();
                    dup.pts_ms = pts;
                    dup
                }
                VisualKind::ScrollingCredits => credits_frame(20, pts),
                _ => unreachable!(),
            };
            let an = analyze_frame(&neutral, Some(&prev), None);
            assert_eq!(an.visual, neutral_kind, "fixture must classify as {neutral_kind:?}");
            assert_eq!(tracker.observe(an.visual, pts, &mut markers), None);
            assert!(!tracker.in_ad_break());
            prev = neutral;

            // 3) Single Ad frame after neutral MUST NOT enter (requires 2 consecutive).
            pts += 33;
            let ad2 = ad_frame(true, pts);
            let a2 = analyze_frame(&ad2, Some(&prev), None);
            assert_eq!(a2.visual, VisualKind::CommercialAd);
            assert_eq!(
                tracker.observe(a2.visual, pts, &mut markers),
                None,
                "{neutral_kind:?} must break the CommercialAd enter streak"
            );
            assert!(!tracker.in_ad_break());
            prev = ad2;

            // 4) Second consecutive Ad frame enters the ad break.
            pts += 33;
            let ad3 = ad_frame(false, pts);
            let a3 = analyze_frame(&ad3, Some(&prev), None);
            assert_eq!(a3.visual, VisualKind::CommercialAd);
            assert_eq!(tracker.observe(a3.visual, pts, &mut markers), Some(true));
            assert!(tracker.in_ad_break());
            prev = ad3;

            // 5) ActiveVideo #1 -> content_streak = 1 (still in ad break).
            pts += 33;
            let p1 = active_frame(10, pts);
            let pa1 = analyze_frame(&p1, Some(&prev), None);
            assert_eq!(pa1.visual, VisualKind::ActiveVideo);
            assert_eq!(tracker.observe(pa1.visual, pts, &mut markers), None);
            assert!(tracker.in_ad_break());
            prev = p1;

            // 6) Neutral frame MUST reset content_streak back to 0 while remaining in ad break.
            pts += 33;
            let neutral2 = match neutral_kind {
                VisualKind::Black => black_frame(pts),
                VisualKind::Static => {
                    let mut dup = prev.clone();
                    dup.pts_ms = pts;
                    dup
                }
                VisualKind::ScrollingCredits => credits_frame(28, pts),
                _ => unreachable!(),
            };
            let an2 = analyze_frame(&neutral2, Some(&prev), None);
            assert_eq!(an2.visual, neutral_kind, "resume fixture must classify as {neutral_kind:?}");
            assert_eq!(tracker.observe(an2.visual, pts, &mut markers), None);
            assert!(tracker.in_ad_break());
            prev = neutral2;

            // 7) Single ActiveVideo after neutral MUST NOT resume (requires 2 consecutive).
            pts += 33;
            let p2 = active_frame(11, pts);
            let pa2 = analyze_frame(&p2, Some(&prev), None);
            assert_eq!(pa2.visual, VisualKind::ActiveVideo);
            assert_eq!(
                tracker.observe(pa2.visual, pts, &mut markers),
                None,
                "{neutral_kind:?} must break the ActiveVideo resume streak"
            );
            assert!(tracker.in_ad_break());
            prev = p2;

            // 8) Second consecutive ActiveVideo resumes program recording.
            pts += 33;
            let p3 = active_frame(12, pts);
            let pa3 = analyze_frame(&p3, Some(&prev), None);
            assert_eq!(pa3.visual, VisualKind::ActiveVideo);
            assert_eq!(tracker.observe(pa3.visual, pts, &mut markers), Some(false));
            assert!(!tracker.in_ad_break());
        }
    }

    #[test]
    fn live_ad_skip_auto_skip_omits_detected_ad_and_retains_program_in_real_mp4_container() {
        use crate::container_recording::{
            ContainerEncodeOptions, ContainerMediaSink, RecordingAudioCodec, RecordingContainer,
        };
        use crate::media_pipeline::h264::BaselineH264Decoder;
        use crate::media_pipeline::mp4::{read_sample, read_tracks};

        fn program_frame(seed: u32, base_luma: u8, pts_ms: u64) -> Frame {
            let mut frame = Frame::new(64, 64, pts_ms);
            let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
            for y in 0..64 {
                for x in 0..64 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let jitter = ((state >> 24) % 32) as u8;
                    let v = base_luma.saturating_add(jitter);
                    frame.set_pixel(x, y, [v, v, v, 255]);
                }
            }
            frame
        }
        fn commercial_frame(toggle: bool, pts_ms: u64) -> Frame {
            let px = if toggle {
                [60, 200, 255, 255]
            } else {
                [255, 190, 50, 255]
            };
            Frame::solid(px, 64, 64, pts_ms)
        }
        fn decode_mp4_video_stats(path: &Path) -> (Vec<(f64, f64)>, u64) {
            let tracks = read_tracks(path).expect("read finalized MP4 tracks");
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .expect("MP4 contains video track");
            let audio = tracks
                .iter()
                .find(|t| t.is_audio())
                .expect("MP4 contains audio track");
            assert!(!video.avcc_record.is_empty(), "MP4 video track carries avcC config");
            let mut file = std::fs::File::open(path).expect("open MP4 for sample reads");
            let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)
                .expect("create H.264 decoder from MP4 avcC");
            let mut stats = Vec::with_capacity(video.sizes.len());
            for i in 0..video.sizes.len() {
                let sample = read_sample(&mut file, video, i).expect("read MP4 video sample");
                let decoded = decoder
                    .decode_avcc_sample(&sample)
                    .expect("decode H.264 sample from finalized MP4");
                assert_eq!((decoded.width, decoded.height), (64, 64));
                let mean_y = decoded.y.iter().map(|&v| f64::from(v)).sum::<f64>()
                    / (decoded.y.len().max(1) as f64);
                let chroma_dev = decoded
                    .u
                    .iter()
                    .zip(decoded.v.iter())
                    .map(|(&u, &v)| (f64::from(u) - 128.0).abs() + (f64::from(v) - 128.0).abs())
                    .sum::<f64>()
                    / (decoded.u.len().max(1) as f64);
                stats.push((mean_y, chroma_dev));
            }
            (stats, audio.duration_ticks)
        }

        // Build a deterministic 26-frame timeline:
        //   0..8:   Pre-ad program frames (dark neutral gray, ActiveVideo)
        //   8..18:  Commercial break (10 bright highly saturated alternating frames, CommercialAd)
        //   18..26: Post-ad program frames (bright neutral gray, ActiveVideo)
        let mut timeline: Vec<(Frame, VisualKind, i16)> = Vec::with_capacity(26);
        for i in 0..8u64 {
            timeline.push((program_frame(10 + i as u32, 54, i * 33), VisualKind::ActiveVideo, 3_000));
        }
        for i in 0..10u64 {
            timeline.push((
                commercial_frame(i % 2 == 1, (8 + i) * 33),
                VisualKind::CommercialAd,
                22_000,
            ));
        }
        for i in 0..8u64 {
            timeline.push((
                program_frame(100 + i as u32, 150, (18 + i) * 33),
                VisualKind::ActiveVideo,
                4_000,
            ));
        }

        let scratch_root = std::env::temp_dir().join(format!(
            "dl-adskip-mp4-proof-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch_root).unwrap();

        let record_run = |file_name: &str, auto_skip_ads: bool| -> (PathBuf, Vec<CaptureChapterMarker>, u64) {
            let out_path = scratch_root.join(file_name);
            let mut opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Mp4,
                64,
                64,
                (30, 1),
                1_200,
                Some((48_000, 2)),
            );
            opts.profile = "baseline".into();
            opts.audio_codec = RecordingAudioCodec::Aac;
            opts.audio_bitrate_kbps = 128;
            let container_sink = ContainerMediaSink::create(&out_path, opts).unwrap();
            let ad_gate = Arc::new(AtomicBool::new(false));
            let mut sink = AdGateSink {
                inner: Box::new(OwnedContainerSink {
                    sink: Some(container_sink),
                    audio_channels: 2,
                    extra_track_ids: Vec::new(),
                    extra_track_bus: None,
                }),
                paused: ad_gate.clone(),
            };
            let mut tracker = LiveAdSkipTracker::new(
                AdSkipDebounceConfig::new(2, 2),
                auto_skip_ads,
                true,
            );
            let mut markers = Vec::new();
            let mut prev: Option<Frame> = None;

            for (idx, (frame, expected_visual, amp)) in timeline.iter().enumerate() {
                let audio_chunk = stereo_block([*amp, -*amp], 1_600);
                // Match production recorder loop: write current frame through AdGateSink,
                // then analyze and update gate state for subsequent frames.
                sink.write_packet(&Packet {
                    kind: if idx == 0 {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms: frame.pts_ms,
                    bytes: frame.bgra.clone(),
                })
                .unwrap();
                sink.write_packet(&Packet {
                    kind: PacketKind::Audio,
                    pts_ms: frame.pts_ms,
                    bytes: super::super::encoder::audio_packet_bytes(&audio_chunk),
                })
                .unwrap();

                let analysis = analyze_frame(frame, prev.as_ref(), Some(&audio_chunk));
                assert_eq!(
                    analysis.visual, *expected_visual,
                    "frame {idx} must classify as {expected_visual:?}"
                );
                if let Some(gate) = tracker.observe(analysis.visual, frame.pts_ms, &mut markers) {
                    ad_gate.store(gate, Ordering::Release);
                }
                prev = Some(frame.clone());
            }
            sink.finish().unwrap();
            (out_path, markers, tracker.ads_skipped_frames())
        };

        let (control_path, control_markers, control_skipped) =
            record_run("control_no_skip.mp4", false);
        let (skipped_path, skipped_markers, auto_skipped) =
            record_run("auto_skip_enabled.mp4", true);

        assert_eq!(control_skipped, 0);
        assert!(auto_skipped >= 8, "tracker must account for skipped ad frames, got {auto_skipped}");
        assert!(control_markers.iter().any(|m| m.kind == "commercial_start"));
        assert!(skipped_markers
            .iter()
            .any(|m| m.kind == "commercial_start" && m.label.contains("Auto-Skipped")));
        assert!(skipped_markers.iter().any(|m| m.kind == "program_resume"));

        let (control_frames, control_audio_ticks) = decode_mp4_video_stats(&control_path);
        let (skipped_frames, skipped_audio_ticks) = decode_mp4_video_stats(&skipped_path);

        // Control MP4 contains all 26 frames (8 pre-ad + 10 ad + 8 post-ad).
        assert_eq!(control_frames.len(), 26);
        let control_ad_frames = control_frames
            .iter()
            .filter(|&&(_, chroma_dev)| chroma_dev > 50.0)
            .count();
        assert_eq!(
            control_ad_frames, 10,
            "control MP4 must preserve all 10 commercial ad frames"
        );

        // Auto-skipped MP4 omits the 8 post-debounce ad frames + 2 resume-debounce frames
        // (26 - 10 = 16 frames total: 8 pre-ad + 2 enter-debounce lead-in + 6 post-ad).
        assert_eq!(
            skipped_frames.len(),
            16,
            "auto-skipped MP4 must omit the detected ad while keeping surrounding program frames"
        );
        assert!(
            skipped_audio_ticks < control_audio_ticks,
            "auto-skipped MP4 audio track ({skipped_audio_ticks}) must be shorter than control ({control_audio_ticks})"
        );

        // Verify decoded content of auto-skipped MP4:
        // - Pre-ad program frames (0..8) retained: low chroma, darker neutral luma (~55..90).
        for (i, &(mean_y, chroma_dev)) in skipped_frames[..8].iter().enumerate() {
            assert!(
                chroma_dev < 15.0 && (45.0..=95.0).contains(&mean_y),
                "pre-ad frame {i} must retain dark-neutral program content, got y={mean_y:.1} chroma_dev={chroma_dev:.1}"
            );
        }
        // - Detected ad body is omitted (only the 2 enter-debounce confirmation frames appear before gate activates).
        let skipped_ad_frames = skipped_frames
            .iter()
            .filter(|&&(_, chroma_dev)| chroma_dev > 50.0)
            .count();
        assert_eq!(
            skipped_ad_frames, 2,
            "auto-skipped MP4 must omit the 8 gated commercial ad frames"
        );
        // - Post-ad resumed program frames (10..16) retained: low chroma, brighter neutral luma (~145..185).
        for (i, &(mean_y, chroma_dev)) in skipped_frames[10..16].iter().enumerate() {
            assert!(
                chroma_dev < 15.0 && (140.0..=190.0).contains(&mean_y),
                "post-ad frame {i} must retain bright-neutral resumed program content, got y={mean_y:.1} chroma_dev={chroma_dev:.1}"
            );
        }

        let _ = std::fs::remove_dir_all(&scratch_root);
    }

    #[test]
    fn live_ad_skip_detects_dark_grayscale_low_saturation_and_static_ads_via_offline_cues_in_real_mp4() {
        use crate::container_recording::{
            ContainerEncodeOptions, ContainerMediaSink, RecordingAudioCodec, RecordingContainer,
        };
        use crate::media_pipeline::h264::BaselineH264Decoder;
        use crate::media_pipeline::mp4::{read_sample, read_tracks};

        fn stamp_station_bug(frame: &mut Frame) {
            // High-contrast top-right corner bug matching offline 4-corner edge detection.
            for y in 2..14 {
                for x in 48..62 {
                    let v = if ((x + y) % 2) == 0 { 235 } else { 15 };
                    frame.set_pixel(x, y, [v, v, v, 255]);
                }
            }
        }
        fn program_frame(seed: u32, with_bug: bool, pts_ms: u64) -> Frame {
            let mut frame = Frame::new(64, 64, pts_ms);
            let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
            for y in 0..64 {
                for x in 0..64 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let jitter = ((state >> 24) % 28) as u8;
                    let v = 90u8.saturating_add(jitter);
                    frame.set_pixel(x, y, [v, v, v, 255]);
                }
            }
            if with_bug {
                stamp_station_bug(&mut frame);
            }
            frame
        }
        fn dark_ad_frame(seed: u32, pts_ms: u64) -> Frame {
            let mut frame = Frame::new(64, 64, pts_ms);
            let mut state = seed.wrapping_mul(1_103_515_245).wrapping_add(7);
            for y in 0..64 {
                for x in 0..64 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let j = ((state >> 24) % 16) as u8;
                    frame.set_pixel(x, y, [32 + j, 36 + j, 44 + j, 255]);
                }
            }
            frame
        }
        fn grayscale_ad_frame(seed: u32, pts_ms: u64) -> Frame {
            let mut frame = Frame::new(64, 64, pts_ms);
            // Smooth moving monochrome scene (real motion, zero chroma, no station bug).
            let phase = (seed as i32 * 7) % 64;
            for y in 0..64 {
                for x in 0..64 {
                    let band = ((x as i32 + y as i32 + phase) / 16) % 2;
                    let v = if band == 0 { 110u8 } else { 155u8 };
                    frame.set_pixel(x, y, [v, v, v, 255]);
                }
            }
            frame
        }
        fn low_sat_ad_frame(seed: u32, pts_ms: u64) -> Frame {
            let mut frame = Frame::new(64, 64, pts_ms);
            let mut state = seed.wrapping_mul(3_266_489_917).wrapping_add(11);
            for y in 0..64 {
                for x in 0..64 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let j = ((state >> 24) % 20) as u8;
                    // Chroma ~ 28 (low saturation, far below legacy 125 chroma floor).
                    frame.set_pixel(x, y, [100 + j, 114 + j, 128 + j, 255]);
                }
            }
            frame
        }
        fn prog_audio() -> AudioChunk {
            // Low-frequency calm program speech/dialogue band (~ -22 dBFS).
            let mut samples = Vec::with_capacity(1600 * 2);
            for i in 0..1600usize {
                let s: i16 = if i % 64 < 32 { 2_400 } else { -2_400 };
                samples.push(s);
                samples.push(-s);
            }
            AudioChunk { sample_rate: 48_000, channels: 2, samples }
        }
        fn ad_audio_shifted() -> AudioChunk {
            // Louder, high-frequency commercial jingle (~ -4 dBFS, spectrally distinct).
            let mut samples = Vec::with_capacity(1600 * 2);
            for i in 0..1600usize {
                let s: i16 = if i % 4 < 2 { 20_000 } else { -20_000 };
                samples.push(s);
                samples.push(-s);
            }
            AudioChunk { sample_rate: 48_000, channels: 2, samples }
        }

        // Verify negative control: dark, grayscale, and low-saturation program scenes
        // with matching program audio and intact station bug stay ActiveVideo.
        {
            let mut ctrl_tracker = LiveAdSkipTracker::new(
                AdSkipDebounceConfig::new(2, 2),
                true,
                true,
            );
            let mut markers = Vec::new();
            let mut prev = None;
            let pa = prog_audio();
            for i in 0..8u64 {
                let mut f = if i < 4 {
                    program_frame(i as u32 + 1, true, i * 33)
                } else if i < 6 {
                    let mut d = dark_ad_frame(i as u32, i * 33);
                    stamp_station_bug(&mut d);
                    d
                } else {
                    let mut l = low_sat_ad_frame(i as u32, i * 33);
                    stamp_station_bug(&mut l);
                    l
                };
                let (an, gate) = ctrl_tracker.observe_frame(&f, prev.as_ref(), Some(&pa), i * 33, &mut markers);
                assert_eq!(an.visual, VisualKind::ActiveVideo, "frame {i} normal program must not false-trigger (cues={:?})", ctrl_tracker.last_cues());
                assert!(gate.is_none());
                f.pts_ms = i * 33;
                prev = Some(f);
            }
            assert!(!ctrl_tracker.in_ad_break());
        }

        // Verify all 4 missed ad classes (dark, grayscale logo-loss, low-saturation, static slate)
        // in real product-encoded H.264/AAC MP4 files through AdGateSink.
        let scratch_root = std::env::temp_dir().join(format!(
            "dl-adskip-broad-cues-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch_root).unwrap();

        let static_slate = Frame::solid([125, 125, 125, 255], 64, 64, 0);
        let scenarios: [(&str, &str, Vec<(Frame, AudioChunk)>); 4] = [
            (
                "dark_audio_ad",
                "dark",
                (0..10u64).map(|i| (dark_ad_frame(50 + i as u32, (6 + i) * 33), ad_audio_shifted())).collect(),
            ),
            (
                "grayscale_logo_loss_ad",
                "logo_loss",
                // Grayscale ad with SAME program audio — caught purely via offline corner logo loss + grayscale!
                (0..10u64).map(|i| (grayscale_ad_frame(70 + i as u32, (6 + i) * 33), prog_audio())).collect(),
            ),
            (
                "low_sat_audio_ad",
                "low_saturation",
                (0..10u64).map(|i| (low_sat_ad_frame(90 + i as u32, (6 + i) * 33), ad_audio_shifted())).collect(),
            ),
            (
                "static_slate_audio_ad",
                "static_slate",
                (0..10u64)
                    .map(|i| {
                        let mut f = static_slate.clone();
                        f.pts_ms = (6 + i) * 33;
                        (f, ad_audio_shifted())
                    })
                    .collect(),
            ),
        ];

        for (label, expected_cue, ad_segment) in scenarios {
            let mut timeline: Vec<(Frame, AudioChunk)> = Vec::with_capacity(22);
            for i in 0..6u64 {
                timeline.push((program_frame(10 + i as u32, true, i * 33), prog_audio()));
            }
            timeline.extend(ad_segment);
            for i in 0..6u64 {
                timeline.push((program_frame(200 + i as u32, true, (16 + i) * 33), prog_audio()));
            }

            let out_path = scratch_root.join(format!("{label}.mp4"));
            let mut opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Mp4,
                64,
                64,
                (30, 1),
                1_200,
                Some((48_000, 2)),
            );
            opts.profile = "baseline".into();
            opts.audio_codec = RecordingAudioCodec::Aac;
            opts.audio_bitrate_kbps = 128;
            let container_sink = ContainerMediaSink::create(&out_path, opts).unwrap();
            let ad_gate = Arc::new(AtomicBool::new(false));
            let mut sink = AdGateSink {
                inner: Box::new(OwnedContainerSink {
                    sink: Some(container_sink),
                    audio_channels: 2,
                    extra_track_ids: Vec::new(),
                    extra_track_bus: None,
                }),
                paused: ad_gate.clone(),
            };
            let mut tracker = LiveAdSkipTracker::new(
                AdSkipDebounceConfig::new(2, 2),
                true,
                true,
            );
            let mut markers = Vec::new();
            let mut prev: Option<Frame> = None;
            let mut saw_expected_cue = false;

            for (idx, (frame, audio_chunk)) in timeline.iter().enumerate() {
                sink.write_packet(&Packet {
                    kind: if idx == 0 { PacketKind::KeyFrame } else { PacketKind::DeltaFrame },
                    pts_ms: frame.pts_ms,
                    bytes: frame.bgra.clone(),
                })
                .unwrap();
                sink.write_packet(&Packet {
                    kind: PacketKind::Audio,
                    pts_ms: frame.pts_ms,
                    bytes: super::super::encoder::audio_packet_bytes(audio_chunk),
                })
                .unwrap();

                let (analysis, gate) = tracker.observe_frame(
                    frame,
                    prev.as_ref(),
                    Some(audio_chunk),
                    frame.pts_ms,
                    &mut markers,
                );
                if (6..16).contains(&idx) {
                    assert_eq!(
                        analysis.visual,
                        VisualKind::CommercialAd,
                        "{label}: ad frame {idx} must classify as CommercialAd (score={}, cues={:?})",
                        tracker.last_score(),
                        tracker.last_cues()
                    );
                    if tracker.last_cues().contains(&expected_cue) {
                        saw_expected_cue = true;
                    }
                }
                if let Some(g) = gate {
                    ad_gate.store(g, Ordering::Release);
                }
                prev = Some(frame.clone());
            }
            sink.finish().unwrap();

            assert!(saw_expected_cue, "{label}: expected cue {expected_cue:?} to fire");
            assert!(
                markers.iter().any(|m| m.kind == "commercial_start"),
                "{label}: must emit commercial_start marker"
            );
            assert!(
                markers.iter().any(|m| m.kind == "program_resume"),
                "{label}: must emit program_resume marker after break"
            );
            assert!(
                tracker.ads_skipped_frames() >= 8,
                "{label}: must skip detected ad frames, got {}",
                tracker.ads_skipped_frames()
            );

            // Reopen the finalized MP4 and decode every retained H.264 frame to verify
            // the ad was genuinely omitted and the output container is valid.
            let tracks = read_tracks(&out_path).unwrap();
            let video = tracks.iter().find(|t| t.is_video()).unwrap();
            assert_eq!(
                video.sizes.len(),
                12,
                "{label}: 22-frame stream minus 10 gated frames must keep 12 decoded MP4 frames"
            );
            let mut file = std::fs::File::open(&out_path).unwrap();
            let mut dec = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
            for i in 0..video.sizes.len() {
                let sample = read_sample(&mut file, video, i).unwrap();
                let pic = dec.decode_avcc_sample(&sample).unwrap();
                assert_eq!((pic.width, pic.height), (64, 64));
            }
        }

        let _ = std::fs::remove_dir_all(&scratch_root);
    }

    #[test]
    fn live_capture_balance_mono_and_runtime_sync_offset_align_consistently_without_clicks() {
        use disc_library::studio_audio_mixer::{PanLaw, SourceBalanceSyncConfig};

        let mut scenes = super::super::scene::SceneSet::default_set();
        scenes.scenes[0].layers.clear();
        let mut session = StudioSession::new(&EngineSettings::default(), scenes).unwrap();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.limiter_enabled = false;
        dsp.lookahead_ms = 0.0;
        dsp.channel_count = 2;
        dsp.sample_rate = 48_000;
        dsp.stream_audio_track = 1;
        dsp.vod_track_enabled = true;
        dsp.vod_track_index = 2;

        let mut state = AudioMixDspState::default();
        let mut program_aligner = LiveAudioTimelineAligner::new(0, 0, 2, 48_000);
        let mut stream_aligner = LiveAudioTimelineAligner::new(0, 0, 2, 48_000);
        let mut extra_track3_aligner = ExtraTrackTimelineAligner::new(0, 0, 2, 48_000);

        let block_frames = 960usize; // 20 ms
        let mut make_tone = |start_frame: usize, l_amp: f64, r_amp: f64, freq_hz: f64| -> AudioChunk {
            let mut pcm = Vec::with_capacity(block_frames * 2);
            for i in 0..block_frames {
                let phase = 2.0 * std::f64::consts::PI * freq_hz * (start_frame + i) as f64 / 48_000.0;
                pcm.push((phase.sin() * l_amp * 16_000.0).round() as i16);
                pcm.push((phase.sin() * r_amp * 16_000.0).round() as i16);
            }
            AudioChunk {
                sample_rate: 48_000,
                channels: 2,
                samples: pcm,
            }
        };

        let tracks = std::collections::BTreeMap::new();
        let solo = std::collections::BTreeSet::new();
        let mut balance = std::collections::BTreeMap::new();
        // Desktop (Track 3): stereo-to-mono downmix panned hard right with constant power, +20 ms offset.
        balance.insert(
            3,
            SourceBalanceSyncConfig {
                balance: 1.0,
                pan_law: PanLaw::ConstantPower,
                mono_downmix: true,
                sync_offset_ms: 20.0,
                smoothing_ms: 10.0,
            },
        );
        // Mic (Track 2): panned hard left, -10 ms negative offset.
        balance.insert(
            2,
            SourceBalanceSyncConfig {
                balance: -1.0,
                pan_law: PanLaw::ConstantPower,
                mono_downmix: false,
                sync_offset_ms: -10.0,
                smoothing_ms: 10.0,
            },
        );

        let mut prev_pts: Option<u64> = None;
        let mut emitted_program_blocks = 0usize;
        let mut max_runtime_step = 0i32;
        let mut prev_tail = [0i16; 2];
        for tick in 0..8usize {
            if tick == 4 {
                // Runtime change mid-capture: shift Track 3 to -15 ms and center balance!
                balance.insert(
                    3,
                    SourceBalanceSyncConfig {
                        balance: 0.0,
                        pan_law: PanLaw::Balance,
                        mono_downmix: false,
                        sync_offset_ms: -15.0,
                        smoothing_ms: 10.0,
                    },
                );
            }
            let desktop = make_tone(tick * block_frames, 1.0, 0.0, 300.0);
            let mic = make_tone(tick * block_frames, 0.5, 0.5, 600.0);
            let mixed = mix_scene_audio_with_balance(
                &mut session,
                (tick as u64 + 1) * 20,
                Some(desktop),
                Some(mic),
                &tracks,
                &solo,
                &balance,
                &dsp,
                &mut state,
                None,
            )
            .expect("live balance/sync mix");

            // Effective negative anchor must track the most negative source (-10 ms then -15 ms).
            if tick < 4 {
                assert!((mixed.effective_sync_offset_ms - (-10.0)).abs() < 1e-6);
            } else {
                assert!((mixed.effective_sync_offset_ms - (-15.0)).abs() < 1e-6);
            }

            program_aligner
                .update_sync_offset_ms(mixed.effective_sync_offset_ms, mixed.sync_smoothing_ms)
                .unwrap();
            stream_aligner
                .update_sync_offset_ms(mixed.effective_sync_offset_ms, mixed.sync_smoothing_ms)
                .unwrap();
            extra_track3_aligner
                .update_sync_offset_ms(mixed.effective_sync_offset_ms, mixed.sync_smoothing_ms)
                .unwrap();

            let aligned_prog = mixed
                .program
                .as_ref()
                .cloned()
                .and_then(|c| program_aligner.align_chunk(c).unwrap());
            let aligned_stream = mixed
                .stream_override
                .as_ref()
                .cloned()
                .and_then(|c| stream_aligner.align_chunk(c).unwrap());
            let aligned_extra = extra_track3_aligner
                .process_block(mixed.recorded_tracks.get(&3), block_frames)
                .unwrap();

            if let Some((pts, prog)) = aligned_prog {
                // Timestamps remain strictly monotonic across runtime negative/positive changes.
                if let Some(p) = prev_pts {
                    assert!(pts > p, "PTS must be strictly monotonic: {pts} <= {p}");
                }
                prev_pts = Some(pts);
                // Recording (program), Streaming (stream_override), and isolated Track 3
                // stay in lockstep on PTS and sample count.
                let (s_pts, s_chunk) = aligned_stream.expect("stream aligned alongside program");
                assert_eq!(s_pts, pts, "stream and recording PTS must match identically");
                assert_eq!(s_chunk.samples.len(), prog.samples.len());
                let extra = aligned_extra.expect("isolated track aligned alongside program");
                assert_eq!(extra.samples.len(), prog.samples.len());

                // During ticks 1..4, Track 3 (mono-downmixed, panned hard right) must have
                // zero left energy and nonzero right energy.
                if tick == 2 {
                    let left_peak = extra.samples.iter().step_by(2).map(|&s| i32::from(s).abs()).max().unwrap_or(0);
                    let right_peak = extra.samples.iter().skip(1).step_by(2).map(|&s| i32::from(s).abs()).max().unwrap_or(0);
                    assert!(left_peak < 10, "panned-right mono desktop must silence left: {left_peak}");
                    assert!(right_peak > 3_000, "panned-right mono desktop must carry signal on right: {right_peak}");
                }
                if tick == 5 && emitted_program_blocks > 0 {
                    // Check smooth crossfade boundary after the tick-4 runtime offset change.
                    let step_l = (i32::from(prog.samples[0]) - i32::from(prev_tail[0])).abs();
                    let step_r = (i32::from(prog.samples[1]) - i32::from(prev_tail[1])).abs();
                    max_runtime_step = max_runtime_step.max(step_l).max(step_r);
                }
                let n = prog.samples.len();
                prev_tail = [prog.samples[n - 2], prog.samples[n - 1]];
                emitted_program_blocks += 1;
            }
        }
        assert!(emitted_program_blocks >= 5);
        assert!(
            max_runtime_step < 4_000,
            "runtime sync offset transition must crossfade smoothly without click, max_step={max_runtime_step}"
        );
    }

    #[test]
    fn live_capture_sync_delay_and_aligner_enforce_memory_budget_and_recover() {
        super::super::with_private_process(check_live_capture_sync_delay_and_aligner_memory_budget);
    }

    fn check_live_capture_sync_delay_and_aligner_memory_budget() {
        use disc_library::memory_budget::{
            enter_local_config, BudgetConfig, Ceiling, ResourceMode,
        };
        use disc_library::studio_audio_mixer::{PanLaw, SourceBalanceSyncConfig};

        // Only this mix should see the deliberately tight ceiling. Other
        // capture sessions must keep their own budgets while it is active.
        let _guard = enter_local_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(8 * 1024 * 1024), // 8 MiB Standard ceiling
            reserve: None,
        });

        let mut session = session();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.limiter_enabled = false;
        dsp.lookahead_ms = 0.0;
        let mut state = AudioMixDspState::default();
        let tracks = std::collections::BTreeMap::new();
        let solo = std::collections::BTreeSet::new();

        // A different session can still fit the same timeline prepend
        // refused below, even while this thread has the small ceiling.
        std::thread::spawn(|| {
            let mut peer = LiveAudioTimelineAligner::new(0, 0, 2, 48_000);
            peer.update_sync_offset_ms(120_000.0, 5.0).unwrap();
        })
        .join()
        .unwrap();

        // Seed a valid live block with a small 10 ms offset.
        let mut valid_balance = std::collections::BTreeMap::new();
        valid_balance.insert(
            3u64,
            SourceBalanceSyncConfig {
                balance: 0.0,
                pan_law: PanLaw::Balance,
                mono_downmix: false,
                sync_offset_ms: 10.0,
                smoothing_ms: 5.0,
            },
        );
        let chunk = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![1_000i16; 960 * 2],
        };
        if let Err(err) = mix_scene_audio_with_balance(
            &mut session,
            20,
            Some(chunk.clone()),
            None,
            &tracks,
            &solo,
            &valid_balance,
            &dsp,
            &mut state,
            None,
        ) {
            panic!("small 10 ms live sync offset must succeed: {err}");
        }

        // Over-budget per-source sync delay (30 s -> ~23 MiB f64 > 8 MiB) returns a scoped error.
        let mut over_balance = std::collections::BTreeMap::new();
        over_balance.insert(
            3u64,
            SourceBalanceSyncConfig {
                sync_offset_ms: 30_000.0,
                smoothing_ms: 5.0,
                ..Default::default()
            },
        );
        let err = match mix_scene_audio_with_balance(
            &mut session,
            40,
            Some(chunk.clone()),
            None,
            &tracks,
            &solo,
            &over_balance,
            &dsp,
            &mut state,
            None,
        ) {
            Ok(_) => panic!("30 s delay must exceed 8 MiB Standard budget"),
            Err(err) => err,
        };
        assert!(err.contains("memory") || err.contains("budget"), "{err}");

        // Subsequent valid block recovers cleanly on the same AudioMixDspState.
        if let Err(err) = mix_scene_audio_with_balance(
            &mut session,
            60,
            Some(chunk.clone()),
            None,
            &tracks,
            &solo,
            &valid_balance,
            &dsp,
            &mut state,
            None,
        ) {
            panic!("live mixer must recover after scoped refusal: {err}");
        }

        // Timeline aligner refuses over-budget positive prepend and overflowing offsets cleanly.
        let mut aligner = LiveAudioTimelineAligner::new(0, 0, 2, 48_000);
        let align_err = aligner
            .update_sync_offset_ms(120_000.0, 5.0) // 120 s i16 stereo = ~23 MiB > 8 MiB
            .expect_err("120 s timeline prepend must exceed 8 MiB Standard budget");
        assert!(align_err.contains("memory budget"), "{align_err}");
        let overflow_err = aligner
            .update_sync_offset_ms(1e18, 5.0)
            .expect_err("overflowing timeline offset must fail cleanly");
        assert!(overflow_err.contains("overflow"), "{overflow_err}");
        // Aligner still processes valid chunks cleanly afterward.
        let emitted = aligner
            .align_chunk(chunk)
            .expect("aligner must remain healthy after refused update");
        assert!(emitted.is_some());
    }

    #[test]
    fn studio_capture_honors_applied_profile_bframes_above_eight() {
        use crate::container_recording::{ContainerMediaSink, RecordingContainer};
        use crate::screen_capture::config::EncoderPreference;
        use crate::settings_registry::{SettingValue, SettingsRegistry};
        use std::fs;

        let dir = std::env::temp_dir().join(format!(
            "studio-capture-bframes-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        for expected_bframes in [12u8, 16, 255] {
            let mut reg = SettingsRegistry::new();
            reg.set_user("output.bframes", SettingValue::Int(i128::from(expected_bframes)))
                .unwrap();
            let mut engine = EngineSettings::default();
            engine.studio.encoder = EncoderPreference::Software;
            engine.studio.bframes = u32::from(expected_bframes);

            let opts = build_studio_container_options(
                RecordingContainer::Mp4,
                64,
                48,
                &engine,
                48_000,
                2,
                Some(&reg),
            )
            .unwrap();
            assert_eq!(
                opts.bframes, expected_bframes,
                "Studio capture options must preserve applied bframes={expected_bframes}"
            );

            let out_path = dir.join(format!("studio-bf-{expected_bframes}.mp4"));
            let mut sink = ContainerMediaSink::create(&out_path, opts).unwrap();
            assert_eq!(sink.configured_bframes(), expected_bframes);
            assert_eq!(sink.h264_bframes(), Some(expected_bframes));
            let frame = vec![120u8; 64 * 48 * 4];
            sink.push_bgra(&frame).unwrap();
            sink.finish_with_report().unwrap();
            assert!(out_path.is_file());
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
