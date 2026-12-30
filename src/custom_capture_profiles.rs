//! Custom capture profile builder, local profile store, target compatibility
//! validation, runtime settings application, and real-media profile execution.
//!
//! Users can create, update, duplicate, rename, delete (archive), import, and
//! export named local capture profiles covering output container, in-house
//! video and audio codecs, bitrate or quality, resolution and scaling,
//! fractional frame rate, audio channels, and live streaming transport
//! parameters.
//!
//! Built-in delivery profiles (`delivery_profiles::PlaybackProfile` and
//! `delivery_presets::Catalog`) are preserved intact and protected from
//! mutation, deletion, or name collision; any built-in delivery profile can be
//! inspected or duplicated as a starting point for a new local capture profile.
//!
//! Applying a profile to basic capture, studio recording, or streaming
//! validates every codec/container/audio/rate-control/transport combination
//! against real product capabilities first and refuses incompatible
//! combinations with scoped errors without mutating existing profiles or
//! runtime settings.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use disc_os_ffi::encode_settings::{EncodeAudioCodec, EncodeRateControl, EncodeVideoCodec};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, RecordingAudioCodec, RecordingContainer,
    RecordingVideoCodec,
};
use crate::delivery_presets::PresetCatalog as DeliveryPresetCatalog;
use crate::delivery_profiles::PlaybackProfile;
use crate::media_pipeline::{
    aac_lc, ac3, color,
    compute::{parallel_map_scheduled, ComputeTopology},
    h264::{AnnexBH264StreamDecoder, BaselineH264Decoder},
    mkv, mp4,
    types::MemoryPolicy,
};
use crate::memory_budget::ResourceMode;
use crate::screen_capture::{
    config::{AudioTrackChoice, EngineSettings},
    frame::Frame,
    studio::{resize_bgra_frame, stream::Endpoint},
    upscale::rgb24_to_bgra,
};
use crate::settings_registry::{SettingValue, SettingsRegistry};
use crate::streaming_outputs::{StreamProtocol, TargetSettings};

pub type R<T> = Result<T, String>;

/// Operation name registered across CLI, RPC, settings, and GUI.
pub const OPERATION: &str = "custom_capture_profiles";
/// Neutral format marker carried by local and exported capture profile JSON files.
pub const FORMAT_MARKER: &str = "disc-library.capture-profile";
/// Default directory under the application data folder storing local profiles.
pub const PROFILES_FOLDER: &str = "capture-profiles";
/// Archive subdirectory used when deleting local profiles (non-destructive).
pub const ARCHIVED_FOLDER: &str = "archived";

/// Every action accepted by the `custom_capture_profiles` operation.
pub const ALL_ACTIONS: &[&str] = &[
    "list",
    "show",
    "create",
    "update",
    "duplicate",
    "rename",
    "delete",
    "import",
    "export",
    "validate",
    "apply",
    "record",
];

/// Every container choice accepted by custom capture profiles.
pub const CONTAINERS: &[&str] = &[
    "mp4",
    "hybrid_mp4",
    "fmp4",
    "mkv",
    "webm",
    "mov",
    "ts",
    "flv",
];

/// Every in-house video codec choice accepted by custom capture profiles.
pub const VIDEO_CODECS: &[&str] = &[
    "h264",
    "h264_intra",
    "avc_intra",
    "hevc",
    "av1",
    "vp8",
    "prores_proxy",
    "prores_lt",
    "prores_422",
    "prores_422_hq",
    "prores_4444",
    "prores_4444_xq",
    "dnxhr_lb",
    "dnxhr_sq",
    "dnxhr_hq",
    "dnxhr_hqx",
    "dnxhr_444",
    "dnxhd",
    "ffv1",
    "mjpeg",
];

/// Every in-house audio codec choice accepted by custom capture profiles.
pub const AUDIO_CODECS: &[&str] = &["aac", "pcm", "flac", "ac3", "vorbis"];

/// Every rate-control mode accepted by custom capture profiles.
pub const RATE_CONTROLS: &[&str] = &[
    "vbr",
    "cbr",
    "vbr_1pass",
    "vbr_2pass",
    "crf",
    "cqp",
    "lossless",
];

/// Every encoder preset choice accepted by custom capture profiles.
pub const ENCODER_PRESETS: &[&str] = &[
    "ultrafast",
    "fast",
    "balanced",
    "quality",
    "max_quality",
    "low_latency",
];

/// Every bitstream profile choice accepted by custom capture profiles.
pub const BITSTREAM_PROFILES: &[&str] = &[
    "baseline", "main", "high", "main10", "high422", "high444",
];

/// Every resolution scaling mode accepted by custom capture profiles.
pub const SCALING_MODES: &[&str] = &["source", "fit", "fill", "stretch", "upscale"];

/// Every scaling filter choice accepted by custom capture profiles.
pub const SCALING_FILTERS: &[&str] = &["lanczos", "bicubic", "bilinear", "area"];

/// Every frame-rate mode choice accepted by custom capture profiles.
pub const FPS_MODES: &[&str] = &["fractional", "common", "integer"];

/// Every frame-timing choice accepted by custom capture profiles.
pub const FRAME_TIMINGS: &[&str] = &["cfr", "vfr"];

/// Every audio channel layout choice accepted by custom capture profiles.
pub const AUDIO_CHANNEL_LAYOUTS: &[&str] = &[
    "mono",
    "stereo",
    "surround_2_1",
    "surround_4_0",
    "surround_5_1",
    "surround_7_1",
];

/// Every streaming transport protocol choice accepted by custom capture profiles.
pub const STREAM_PROTOCOLS: &[&str] = &["rtmps", "rtmp", "srt", "rist", "whip"];

/// Every target choice accepted by `apply`, `validate`, and `record`.
pub const TARGET_CHOICES: &[&str] = &["studio", "basic", "streaming", "all"];

/// Every request field accepted across `custom_capture_profiles` actions.
pub const FIELDS: &[&str] = &[
    "action",
    "profile",
    "name",
    "new_name",
    "from_builtin",
    "description",
    "target",
    "targets",
    "container",
    "video_codec",
    "audio_codec",
    "rate_control",
    "bitrate_kbps",
    "max_bitrate_kbps",
    "quality",
    "preset",
    "bitstream_profile",
    "keyframe_interval_sec",
    "bframes",
    "width",
    "height",
    "scaling_mode",
    "scaling_filter",
    "fps_num",
    "fps_den",
    "fps_mode",
    "frame_timing",
    "audio_bitrate_kbps",
    "audio_sample_rate_hz",
    "audio_channels",
    "audio_bit_depth",
    "stream_protocol",
    "endpoint",
    "source",
    "output",
    "path",
    "directory",
    "overwrite",
    "force",
    "workers",
    "resource_mode",
];

/// Saved operation default fields accepted in `studio.json` under `custom_capture_profiles`.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "directory",
    "target",
    "container",
    "video_codec",
    "audio_codec",
    "rate_control",
    "bitrate_kbps",
    "max_bitrate_kbps",
    "quality",
    "preset",
    "bitstream_profile",
    "keyframe_interval_sec",
    "bframes",
    "width",
    "height",
    "scaling_mode",
    "scaling_filter",
    "fps_num",
    "fps_den",
    "fps_mode",
    "frame_timing",
    "audio_bitrate_kbps",
    "audio_sample_rate_hz",
    "audio_channels",
    "audio_bit_depth",
    "stream_protocol",
    "workers",
    "resource_mode",
];

static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Data model
// ---------------------------------------------------------------------------

/// One capture/delivery target a profile can be applied to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CaptureTarget {
    Basic,
    Studio,
    Streaming,
}

impl CaptureTarget {
    pub const ALL: [Self; 3] = [Self::Basic, Self::Studio, Self::Streaming];

    pub fn key(self) -> &'static str {
        match self {
            Self::Basic => "basic",
            Self::Studio => "studio",
            Self::Streaming => "streaming",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Basic => "Basic capture",
            Self::Studio => "Studio recording",
            Self::Streaming => "Streaming",
        }
    }

    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "basic" | "basic_capture" => Ok(Self::Basic),
            "studio" | "studio_recording" | "recording" => Ok(Self::Studio),
            "streaming" | "stream" | "live" => Ok(Self::Streaming),
            other => Err(format!(
                "Unknown capture profile target {other:?}; expected basic, studio, or streaming"
            )),
        }
    }
}

/// Target selector for `apply` / `validate` (either one target or all three).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplyTarget {
    One(CaptureTarget),
    All,
}

impl ApplyTarget {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            other => Ok(Self::One(CaptureTarget::parse(other)?)),
        }
    }

    pub fn targets(self) -> Vec<CaptureTarget> {
        match self {
            Self::One(t) => vec![t],
            Self::All => CaptureTarget::ALL.to_vec(),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::One(t) => t.key(),
            Self::All => "all",
        }
    }
}

/// Video settings carried by a named local capture profile.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ProfileVideo {
    pub codec: String,
    pub rate_control: String,
    pub bitrate_kbps: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bitrate_kbps: Option<u32>,
    pub quality: u8,
    pub preset: String,
    pub bitstream_profile: String,
    pub keyframe_interval_sec: u32,
    pub bframes: u8,
    /// Output width in pixels; 0 preserves the source/canvas width.
    pub width: u32,
    /// Output height in pixels; 0 preserves the source/canvas height.
    pub height: u32,
    /// Resolution scaling behavior: `source`, `fit`, `fill`, `stretch`, or `upscale`.
    pub scaling_mode: String,
    /// Resampling kernel: `lanczos`, `bicubic`, `bilinear`, or `area`.
    pub scaling_filter: String,
    /// Fractional frame rate numerator (e.g. `30000`, `24000`, `60000`, `30`, `60`).
    pub fps_num: u32,
    /// Fractional frame rate denominator (e.g. `1001`, `1`).
    pub fps_den: u32,
    /// Frame rate interpretation: `fractional`, `common`, or `integer`.
    pub fps_mode: String,
    /// Frame timeline mode: `cfr` or `vfr`.
    pub frame_timing: String,
}

impl Default for ProfileVideo {
    fn default() -> Self {
        Self {
            codec: "h264".to_owned(),
            rate_control: "vbr".to_owned(),
            bitrate_kbps: 8_000,
            max_bitrate_kbps: None,
            quality: 18,
            preset: "balanced".to_owned(),
            bitstream_profile: "high".to_owned(),
            keyframe_interval_sec: 2,
            bframes: 2,
            width: 1_920,
            height: 1_080,
            scaling_mode: "fit".to_owned(),
            scaling_filter: "lanczos".to_owned(),
            fps_num: 30_000,
            fps_den: 1_001,
            fps_mode: "fractional".to_owned(),
            frame_timing: "cfr".to_owned(),
        }
    }
}

/// Audio settings carried by a named local capture profile.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ProfileAudio {
    pub codec: String,
    pub bitrate_kbps: u32,
    pub sample_rate_hz: u32,
    pub channels: u32,
    pub channel_layout: String,
    pub bit_depth: u16,
}

impl Default for ProfileAudio {
    fn default() -> Self {
        Self {
            codec: "aac".to_owned(),
            bitrate_kbps: 192,
            sample_rate_hz: 48_000,
            channels: 2,
            channel_layout: "stereo".to_owned(),
            bit_depth: 16,
        }
    }
}

/// Live streaming transport defaults carried by a named local capture profile.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ProfileStreaming {
    pub protocol: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub endpoint: String,
}

impl Default for ProfileStreaming {
    fn default() -> Self {
        Self {
            protocol: "rtmps".to_owned(),
            endpoint: String::new(),
        }
    }
}

/// A named local capture profile persisted on disk or exchanged as JSON.
///
/// Contains only technical capture configuration — never user identity, host
/// paths, or creation metadata.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct CaptureProfile {
    pub format: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    pub targets: Vec<CaptureTarget>,
    pub container: String,
    pub video: ProfileVideo,
    pub audio: ProfileAudio,
    #[serde(default)]
    pub streaming: ProfileStreaming,
}

impl CaptureProfile {
    /// Construct a new local capture profile seeded with neutral defaults.
    pub fn new(name: &str) -> Self {
        Self {
            format: FORMAT_MARKER.to_owned(),
            name: name.trim().to_owned(),
            description: String::new(),
            targets: CaptureTarget::ALL.to_vec(),
            container: "mp4".to_owned(),
            video: ProfileVideo::default(),
            audio: ProfileAudio::default(),
            streaming: ProfileStreaming::default(),
        }
    }

    /// Fractional frame rate as floating-point frames per second.
    pub fn fps_f64(&self) -> f64 {
        f64::from(self.video.fps_num) / f64::from(self.video.fps_den.max(1))
    }

    /// Rounded whole-number frame rate for integer-only fields.
    pub fn fps_rounded(&self) -> u32 {
        ((u64::from(self.video.fps_num) + u64::from(self.video.fps_den) / 2)
            / u64::from(self.video.fps_den.max(1)))
        .max(1) as u32
    }

    /// Exact fractional rate label (`num/den`).
    pub fn fps_text(&self) -> String {
        format!("{}/{}", self.video.fps_num, self.video.fps_den)
    }

    /// Normalize canonical keys and channel/layout correspondence.
    pub fn normalize(&mut self) {
        self.format = FORMAT_MARKER.to_owned();
        self.name = self.name.trim().to_owned();
        self.description = self.description.trim().to_owned();
        self.container = self.container.trim().to_ascii_lowercase();
        self.video.codec = canonical_video_codec(&self.video.codec);
        self.video.rate_control = canonical_rate_control(&self.video.rate_control);
        self.video.preset = self.video.preset.trim().to_ascii_lowercase();
        self.video.bitstream_profile = self.video.bitstream_profile.trim().to_ascii_lowercase();
        self.video.scaling_mode = self.video.scaling_mode.trim().to_ascii_lowercase();
        self.video.scaling_filter = self.video.scaling_filter.trim().to_ascii_lowercase();
        self.video.fps_mode = self.video.fps_mode.trim().to_ascii_lowercase();
        self.video.frame_timing = self.video.frame_timing.trim().to_ascii_lowercase();
        self.audio.codec = self.audio.codec.trim().to_ascii_lowercase();
        self.audio.channel_layout = self.audio.channel_layout.trim().to_ascii_lowercase();
        if let Some((ch, layout)) = parse_audio_channels_text(&self.audio.channel_layout) {
            if self.audio.channels == 0 {
                self.audio.channels = ch;
            }
            if self.audio.channels == ch {
                self.audio.channel_layout = layout.to_owned();
            }
        }
        if let Some(layout) = layout_for_channel_count(self.audio.channels) {
            self.audio.channel_layout = layout.to_owned();
        }
        self.streaming.protocol = self.streaming.protocol.trim().to_ascii_lowercase();
        self.streaming.endpoint = self.streaming.endpoint.trim().to_owned();
        let mut dedup = BTreeSet::new();
        self.targets.retain(|t| dedup.insert(*t));
    }

    /// Validate all structural, numeric, container, video, audio, and streaming fields.
    pub fn validate(&self) -> R<()> {
        validate_profile_name(&self.name)?;
        if is_builtin_delivery_profile(&self.name) {
            return Err(format!(
                "Profile name {:?} is reserved by a built-in delivery profile; choose a distinct custom name",
                self.name
            ));
        }
        if self.format != FORMAT_MARKER {
            return Err(format!(
                "Unsupported capture profile format {:?}; expected {:?}",
                self.format, FORMAT_MARKER
            ));
        }
        if self.targets.is_empty() {
            return Err("Capture profile must allow at least one target (basic, studio, or streaming)".into());
        }

        let container = RecordingContainer::parse(&self.container).ok_or_else(|| {
            format!(
                "Unsupported output container {:?}; expected one of {}",
                self.container,
                CONTAINERS.join(", ")
            )
        })?;
        let video_codec = RecordingVideoCodec::parse(&self.video.codec)?;
        validate_video_codec_container(video_codec, container)?;

        if !RATE_CONTROLS.contains(&self.video.rate_control.as_str()) {
            return Err(format!(
                "Unsupported rate control {:?}; expected one of {}",
                self.video.rate_control,
                RATE_CONTROLS.join(", ")
            ));
        }
        if self.video.rate_control == "lossless"
            && container == RecordingContainer::WebM
            && video_codec == RecordingVideoCodec::Vp8
        {
            return Err(
                "Incompatible combination: VP8 in WebM does not support lossless rate control"
                    .into(),
            );
        }
        if self.video.rate_control == "vbr_2pass" && video_codec != RecordingVideoCodec::H264 {
            return Err(format!(
                "Incompatible combination: two-pass VBR (vbr_2pass) requires inter-frame H.264, not {:?}",
                video_codec.key()
            ));
        }
        if matches!(
            self.video.rate_control.as_str(),
            "cbr" | "vbr" | "vbr_1pass" | "vbr_2pass"
        ) && self.video.bitrate_kbps == 0
        {
            return Err("Video bitrate_kbps must be positive for bitrate-targeted rate control".into());
        }
        if let Some(max_kbps) = self.video.max_bitrate_kbps {
            if max_kbps == 0 {
                return Err("Video max_bitrate_kbps must be positive when specified".into());
            }
            if matches!(
                self.video.rate_control.as_str(),
                "vbr" | "vbr_1pass" | "vbr_2pass"
            ) && max_kbps < self.video.bitrate_kbps
            {
                return Err(format!(
                    "Video max_bitrate_kbps ({max_kbps}) must be at least bitrate_kbps ({})",
                    self.video.bitrate_kbps
                ));
            }
            if self.video.rate_control == "cbr" && max_kbps != self.video.bitrate_kbps {
                return Err(format!(
                    "CBR requires max_bitrate_kbps ({max_kbps}) to equal bitrate_kbps ({})",
                    self.video.bitrate_kbps
                ));
            }
        }
        if self.video.quality > 51 {
            return Err(format!(
                "Video quality (QP/CRF) must be between 0 and 51, got {}",
                self.video.quality
            ));
        }
        if !ENCODER_PRESETS.contains(&self.video.preset.as_str()) {
            return Err(format!(
                "Unsupported encoder preset {:?}; expected one of {}",
                self.video.preset,
                ENCODER_PRESETS.join(", ")
            ));
        }
        if !BITSTREAM_PROFILES.contains(&self.video.bitstream_profile.as_str()) {
            return Err(format!(
                "Unsupported bitstream profile {:?}; expected one of {}",
                self.video.bitstream_profile,
                BITSTREAM_PROFILES.join(", ")
            ));
        }
        if self.video.bframes > 8 {
            return Err(format!(
                "Video bframes must be between 0 and 8, got {}",
                self.video.bframes
            ));
        }
        if (self.video.width == 0) != (self.video.height == 0) {
            return Err(
                "Specify both width and height together, or set both to 0 to preserve source resolution"
                    .into(),
            );
        }
        if self.video.width > 0 {
            if self.video.width < 16 || self.video.width % 2 != 0 {
                return Err(format!(
                    "Video width must be an even integer >= 16 (or 0 to keep source), got {}",
                    self.video.width
                ));
            }
            if self.video.height < 16 || self.video.height % 2 != 0 {
                return Err(format!(
                    "Video height must be an even integer >= 16 (or 0 to keep source), got {}",
                    self.video.height
                ));
            }
        }
        if !SCALING_MODES.contains(&self.video.scaling_mode.as_str()) {
            return Err(format!(
                "Unsupported scaling_mode {:?}; expected one of {}",
                self.video.scaling_mode,
                SCALING_MODES.join(", ")
            ));
        }
        if !SCALING_FILTERS.contains(&self.video.scaling_filter.as_str()) {
            return Err(format!(
                "Unsupported scaling_filter {:?}; expected one of {}",
                self.video.scaling_filter,
                SCALING_FILTERS.join(", ")
            ));
        }
        if self.video.fps_num == 0 || self.video.fps_den == 0 {
            return Err(format!(
                "Fractional frame rate {}/{} requires positive numerator and denominator",
                self.video.fps_num, self.video.fps_den
            ));
        }
        if !FPS_MODES.contains(&self.video.fps_mode.as_str()) {
            return Err(format!(
                "Unsupported fps_mode {:?}; expected one of {}",
                self.video.fps_mode,
                FPS_MODES.join(", ")
            ));
        }
        if !FRAME_TIMINGS.contains(&self.video.frame_timing.as_str()) {
            return Err(format!(
                "Unsupported frame_timing {:?}; expected one of {}",
                self.video.frame_timing,
                FRAME_TIMINGS.join(", ")
            ));
        }

        // Audio validation
        if !AUDIO_CODECS.contains(&self.audio.codec.as_str()) {
            return Err(format!(
                "Unsupported audio codec {:?}; expected one of {}",
                self.audio.codec,
                AUDIO_CODECS.join(", ")
            ));
        }
        validate_audio_codec_container(&self.audio, container)?;
        if !matches!(self.audio.bit_depth, 16 | 24) {
            return Err(format!(
                "Audio bit_depth must be 16 or 24, got {}",
                self.audio.bit_depth
            ));
        }
        if self.audio.sample_rate_hz < 8_000 {
            return Err(format!(
                "Audio sample_rate_hz must be at least 8000 Hz, got {}",
                self.audio.sample_rate_hz
            ));
        }
        if layout_for_channel_count(self.audio.channels).is_none() {
            return Err(format!(
                "Unsupported audio channel count {}; expected 1, 2, 3, 4, 6, or 8",
                self.audio.channels
            ));
        }
        if matches!(self.audio.codec.as_str(), "aac" | "ac3" | "vorbis")
            && self.audio.bitrate_kbps == 0
        {
            return Err(format!(
                "Audio bitrate_kbps must be positive for compressed codec {:?}",
                self.audio.codec
            ));
        }

        // Streaming transport defaults validation
        if !STREAM_PROTOCOLS.contains(&self.streaming.protocol.as_str()) {
            return Err(format!(
                "Unsupported stream_protocol {:?}; expected one of {}",
                self.streaming.protocol,
                STREAM_PROTOCOLS.join(", ")
            ));
        }
        if !self.streaming.endpoint.is_empty() {
            Endpoint::parse(&self.streaming.endpoint)?;
        }
        Ok(())
    }

    /// Validate that this profile can be truthfully applied to `target` without
    /// silent codec, container, rate-control, or audio downgrades.
    pub fn validate_for_target(
        &self,
        target: CaptureTarget,
        stream_protocol_override: Option<&str>,
        endpoint_override: Option<&str>,
    ) -> R<TargetCompatibility> {
        self.validate()?;
        if !self.targets.contains(&target) {
            let allowed = self
                .targets
                .iter()
                .map(|t| t.key())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "Profile {:?} is not enabled for {} target (enabled targets: {})",
                self.name,
                target.key(),
                allowed
            ));
        }
        let container = RecordingContainer::parse(&self.container)
            .ok_or_else(|| format!("Unsupported container {:?}", self.container))?;
        let video_codec = RecordingVideoCodec::parse(&self.video.codec)?;

        match target {
            CaptureTarget::Basic => {
                if EncodeVideoCodec::parse(&self.video.codec).is_none() {
                    return Err(format!(
                        "Incompatible combination for basic capture: video codec {:?} is not supported by basic capture (use h264, h264_intra, hevc, av1, or prores_* — or apply to studio recording instead)",
                        self.video.codec
                    ));
                }
                if EncodeAudioCodec::parse(&self.audio.codec).is_none() {
                    return Err(format!(
                        "Incompatible combination for basic capture: audio codec {:?} is not supported by basic capture (use aac or pcm — or apply to studio recording instead)",
                        self.audio.codec
                    ));
                }
                if self.video.rate_control == "vbr_2pass" {
                    return Err(
                        "Incompatible combination for basic capture: two-pass VBR (vbr_2pass) cannot run in live basic capture; use cbr, vbr, crf, cqp, or lossless"
                            .into(),
                    );
                }
                if EncodeRateControl::parse(&self.video.rate_control).is_none() {
                    return Err(format!(
                        "Incompatible rate control {:?} for basic capture",
                        self.video.rate_control
                    ));
                }
                Ok(TargetCompatibility {
                    target,
                    compatible: true,
                    effective_container: container.key().to_owned(),
                    effective_protocol: None,
                    notes: vec![format!(
                        "{}: {} / {} + {} ({} ch, {} Hz) @ {} fps",
                        target.label(),
                        container.key(),
                        video_codec.key(),
                        self.audio.codec,
                        self.audio.channels,
                        self.audio.sample_rate_hz,
                        self.fps_text()
                    )],
                })
            }
            CaptureTarget::Studio => Ok(TargetCompatibility {
                target,
                compatible: true,
                effective_container: container.key().to_owned(),
                effective_protocol: None,
                notes: vec![format!(
                    "{}: {} / {} + {} ({} ch, {} Hz) @ {} fps",
                    target.label(),
                    container.key(),
                    video_codec.key(),
                    self.audio.codec,
                    self.audio.channels,
                    self.audio.sample_rate_hz,
                    self.fps_text()
                )],
            }),
            CaptureTarget::Streaming => {
                let proto_raw = stream_protocol_override
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&self.streaming.protocol);
                let protocol = StreamProtocol::parse(proto_raw).ok_or_else(|| {
                    format!(
                        "Unsupported streaming protocol {proto_raw:?}; expected one of {}",
                        STREAM_PROTOCOLS.join(", ")
                    )
                })?;

                // Streaming video codec compatibility per transport.
                let video_ok = match protocol {
                    StreamProtocol::Rtmp
                    | StreamProtocol::Rtmps
                    | StreamProtocol::Srt
                    | StreamProtocol::Rist => {
                        matches!(
                            video_codec,
                            RecordingVideoCodec::H264
                                | RecordingVideoCodec::Hevc
                                | RecordingVideoCodec::Av1
                        )
                    }
                    StreamProtocol::Whip => matches!(
                        video_codec,
                        RecordingVideoCodec::H264
                            | RecordingVideoCodec::Vp8
                            | RecordingVideoCodec::Av1
                    ),
                };
                if !video_ok {
                    return Err(format!(
                        "Incompatible combination for {} streaming: video codec {:?} cannot be transported over {} (use h264, hevc, or av1 for RTMP/SRT/RIST; h264, vp8, or av1 for WHIP)",
                        protocol.label(),
                        video_codec.key(),
                        protocol.label()
                    ));
                }

                // Streaming rate control compatibility.
                if matches!(
                    self.video.rate_control.as_str(),
                    "lossless" | "vbr_2pass"
                ) {
                    return Err(format!(
                        "Incompatible combination for {} streaming: rate control {:?} is not supported for live streaming (use cbr, vbr, vbr_1pass, crf, or cqp)",
                        protocol.label(),
                        self.video.rate_control
                    ));
                }
                if self.video.bitrate_kbps == 0 {
                    return Err(format!(
                        "Incompatible combination for {} streaming: video bitrate_kbps must be positive",
                        protocol.label()
                    ));
                }
                if self.video.keyframe_interval_sec == 0 {
                    return Err(format!(
                        "Incompatible combination for {} streaming: keyframe_interval_sec must be at least 1 second",
                        protocol.label()
                    ));
                }

                // Streaming audio codec & channel compatibility per transport.
                let audio_ok = match protocol {
                    StreamProtocol::Rtmp | StreamProtocol::Rtmps => {
                        self.audio.codec == "aac" && self.audio.channels <= 2
                    }
                    StreamProtocol::Srt | StreamProtocol::Rist => {
                        matches!(self.audio.codec.as_str(), "aac" | "ac3")
                            && (self.audio.codec != "ac3" || self.audio.channels <= 6)
                    }
                    StreamProtocol::Whip => {
                        matches!(self.audio.codec.as_str(), "aac" | "vorbis")
                            && self.audio.channels <= 2
                    }
                };
                if !audio_ok {
                    return Err(format!(
                        "Incompatible combination for {} streaming: audio codec {:?} with {} channel(s) is not supported over {}",
                        protocol.label(),
                        self.audio.codec,
                        self.audio.channels,
                        protocol.label()
                    ));
                }
                if self.audio.bitrate_kbps == 0 {
                    return Err(format!(
                        "Incompatible combination for {} streaming: audio_bitrate_kbps must be positive",
                        protocol.label()
                    ));
                }

                let endpoint = endpoint_override
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        (!self.streaming.endpoint.is_empty())
                            .then_some(self.streaming.endpoint.as_str())
                    });
                if let Some(url) = endpoint {
                    let parsed = Endpoint::parse(url)?;
                    let matches_proto = matches!(
                        (protocol, parsed.scheme()),
                        (StreamProtocol::Rtmp, "rtmp")
                            | (StreamProtocol::Rtmps, "rtmps")
                            | (StreamProtocol::Srt, "srt")
                            | (StreamProtocol::Rist, "rist")
                            | (StreamProtocol::Whip, "whip" | "whips")
                    );
                    if !matches_proto {
                        return Err(format!(
                            "Incompatible streaming endpoint scheme {:?} for selected protocol {:?}",
                            parsed.scheme(),
                            protocol.id()
                        ));
                    }
                }

                let wire_container = match protocol {
                    StreamProtocol::Rtmp | StreamProtocol::Rtmps => "flv",
                    StreamProtocol::Srt | StreamProtocol::Rist => "ts",
                    StreamProtocol::Whip => {
                        if video_codec == RecordingVideoCodec::Vp8 {
                            "webm"
                        } else {
                            "mp4"
                        }
                    }
                };

                // Validate streaming TargetSettings invariants when explicit dimensions are configured.
                if self.video.width > 0 && self.video.height > 0 {
                    TargetSettings::new(
                        self.video.bitrate_kbps,
                        self.video.width,
                        self.video.height,
                        self.video.keyframe_interval_sec,
                        1,
                    )?;
                }

                Ok(TargetCompatibility {
                    target,
                    compatible: true,
                    effective_container: wire_container.to_owned(),
                    effective_protocol: Some(protocol.id().to_owned()),
                    notes: vec![format!(
                        "{} ({}): {} + {} ({} ch, {} kbps) @ {} kbps, {} fps, keyframe {}s",
                        target.label(),
                        protocol.label(),
                        video_codec.key(),
                        self.audio.codec,
                        self.audio.channels,
                        self.audio.bitrate_kbps,
                        self.video.bitrate_kbps,
                        self.fps_text(),
                        self.video.keyframe_interval_sec
                    )],
                })
            }
        }
    }

    /// Evaluate compatibility across all three targets without failing.
    pub fn compatibility_matrix(&self) -> Value {
        let mut matrix = Map::new();
        for target in CaptureTarget::ALL {
            match self.validate_for_target(target, None, None) {
                Ok(info) => {
                    matrix.insert(
                        target.key().to_owned(),
                        json!({
                            "label": target.label(),
                            "compatible": true,
                            "effective_container": info.effective_container,
                            "effective_protocol": info.effective_protocol,
                            "notes": info.notes,
                        }),
                    );
                }
                Err(reason) => {
                    matrix.insert(
                        target.key().to_owned(),
                        json!({
                            "label": target.label(),
                            "compatible": false,
                            "reason": reason,
                        }),
                    );
                }
            }
        }
        Value::Object(matrix)
    }
}

/// Measured compatibility result for one target.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TargetCompatibility {
    pub target: CaptureTarget,
    pub compatible: bool,
    pub effective_container: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_protocol: Option<String>,
    pub notes: Vec<String>,
}

/// Receipt returned when exporting a capture profile.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ExportReceipt {
    pub name: String,
    pub path: String,
    pub format: String,
    pub bytes: u64,
    pub sha256: String,
}

// ---------------------------------------------------------------------------
// Built-in delivery profile preservation & seeding
// ---------------------------------------------------------------------------

/// Return true if `name` matches any preserved built-in delivery profile or
/// built-in delivery preset identifier (case-insensitive).
pub fn is_builtin_delivery_profile(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if PlaybackProfile::ALL
        .iter()
        .any(|p| p.id().eq_ignore_ascii_case(&lower) || p.label().eq_ignore_ascii_case(&lower))
    {
        return true;
    }
    DeliveryPresetCatalog::with_builtins()
        .presets()
        .iter()
        .any(|p| p.id.eq_ignore_ascii_case(&lower) || p.label.eq_ignore_ascii_case(&lower))
}

/// Return the preserved built-in delivery profiles and presets as read-only summaries.
pub fn builtin_delivery_profiles_json() -> Vec<Value> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for p in PlaybackProfile::ALL {
        seen.insert(p.id().to_owned());
        let height = p.target_height(2_160);
        let width = ((f64::from(height) * 16.0 / 9.0) * 0.5).round() as u32 * 2;
        let kbps = crate::delivery_profiles::video_kbps(p, height, 30.0);
        let audio = crate::delivery_profiles::select_audio(p, 6);
        out.push(json!({
            "id": p.id(),
            "label": p.label(),
            "built_in": true,
            "kind": "playback_delivery_profile",
            "container": "mp4",
            "video_codec": "h264",
            "width": width,
            "height": height,
            "video_bitrate_kbps": kbps,
            "keyframe_interval_sec": p.gop_seconds(),
            "audio_codec": audio.codec,
            "audio_channels": audio.channels,
            "audio_sample_rate_hz": audio.sample_rate_hz,
            "audio_bitrate_kbps": audio.bitrate_kbps,
        }));
    }
    for preset in DeliveryPresetCatalog::with_builtins().presets() {
        if !seen.insert(preset.id.clone()) {
            continue;
        }
        out.push(json!({
            "id": preset.id,
            "label": preset.label,
            "built_in": true,
            "kind": "delivery_preset",
            "target": preset.target.id(),
            "container": preset.container,
            "video_codec": preset.video.codec,
            "width": preset.video.width,
            "height": preset.video.height,
            "fps_num": preset.video.frame_rate.numerator,
            "fps_den": preset.video.frame_rate.denominator,
            "video_bitrate_kbps": (preset.video.bitrate_bps / 1_000).max(1),
            "keyframe_interval_sec": preset.video.gop_seconds.round().max(1.0) as u32,
            "audio_codec": preset.audio.codec,
            "audio_channels": preset.audio.channels,
            "audio_sample_rate_hz": preset.audio.sample_rate_hz,
            "audio_bitrate_kbps": (preset.audio.bitrate_bps / 1_000).max(1),
        }));
    }
    out
}

/// Seed a new custom capture profile from a preserved built-in delivery profile
/// or delivery preset, keeping the built-in entry completely untouched.
pub fn seed_from_builtin(builtin_id: &str, new_name: &str) -> R<CaptureProfile> {
    let key = builtin_id.trim().to_ascii_lowercase();
    let mut profile = CaptureProfile::new(new_name);
    if let Some(p) = PlaybackProfile::from_id(&key) {
        let height = p.target_height(2_160);
        let width = ((f64::from(height) * 16.0 / 9.0) * 0.5).round() as u32 * 2;
        let audio = crate::delivery_profiles::select_audio(p, 2);
        profile.description = format!("Seeded from built-in delivery profile {}", p.label());
        profile.container = "mp4".to_owned();
        profile.video.codec = "h264".to_owned();
        profile.video.rate_control = "vbr".to_owned();
        profile.video.width = width;
        profile.video.height = height;
        profile.video.bitrate_kbps = crate::delivery_profiles::video_kbps(p, height, 30.0);
        profile.video.keyframe_interval_sec = p.gop_seconds();
        profile.video.fps_num = 30_000;
        profile.video.fps_den = 1_001;
        profile.audio.codec = "aac".to_owned();
        profile.audio.channels = audio.channels;
        profile.audio.channel_layout = layout_for_channel_count(audio.channels)
            .unwrap_or("stereo")
            .to_owned();
        profile.audio.sample_rate_hz = audio.sample_rate_hz;
        profile.audio.bitrate_kbps = audio.bitrate_kbps;
        profile.normalize();
        return Ok(profile);
    }
    let catalog = DeliveryPresetCatalog::with_builtins();
    if let Some(preset) = catalog.get(&key) {
        profile.description = format!("Seeded from built-in delivery preset {}", preset.label);
        profile.container = RecordingContainer::parse(&preset.container)
            .map(|c| c.key().to_owned())
            .unwrap_or_else(|| "mp4".to_owned());
        profile.video.codec = match RecordingVideoCodec::parse(&preset.video.codec) {
            Ok(vc) if validate_video_codec_container(
                vc,
                RecordingContainer::parse(&profile.container).unwrap_or(RecordingContainer::Mp4),
            )
            .is_ok() =>
            {
                vc.key().to_owned()
            }
            _ => "h264".to_owned(),
        };
        profile.video.width = preset.video.width;
        profile.video.height = preset.video.height;
        profile.video.fps_num = preset.video.frame_rate.numerator;
        profile.video.fps_den = preset.video.frame_rate.denominator;
        profile.video.bitrate_kbps = ((preset.video.bitrate_bps / 1_000).max(1)) as u32;
        profile.video.keyframe_interval_sec = preset.video.gop_seconds.round().max(1.0) as u32;
        let mapped_audio = match preset.audio.codec.to_ascii_lowercase().as_str() {
            "pcm" | "lpcm" => "pcm",
            "flac" => "flac",
            "ac3" | "ac-3" => "ac3",
            _ => "aac",
        };
        profile.audio.codec = mapped_audio.to_owned();
        profile.audio.channels = if layout_for_channel_count(preset.audio.channels).is_some() {
            preset.audio.channels
        } else {
            2
        };
        profile.audio.channel_layout = layout_for_channel_count(profile.audio.channels)
            .unwrap_or("stereo")
            .to_owned();
        profile.audio.sample_rate_hz = preset.audio.sample_rate_hz.max(8_000);
        profile.audio.bitrate_kbps = ((preset.audio.bitrate_bps / 1_000).max(1)) as u32;
        if profile.video.codec.starts_with("prores_") || profile.video.codec == "ffv1" {
            profile.targets = vec![CaptureTarget::Studio];
        }
        profile.normalize();
        return Ok(profile);
    }
    Err(format!(
        "Unknown built-in delivery profile {builtin_id:?}"
    ))
}

// ---------------------------------------------------------------------------
// Compatibility helpers
// ---------------------------------------------------------------------------

fn canonical_video_codec(raw: &str) -> String {
    match RecordingVideoCodec::parse(raw) {
        Ok(codec) => codec.key().to_owned(),
        Err(_) => raw.trim().to_ascii_lowercase(),
    }
}

fn canonical_rate_control(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "abr" => "vbr".to_owned(),
        "vbr-1pass" | "vbr1pass" | "1pass" => "vbr_1pass".to_owned(),
        "vbr-2pass" | "vbr2pass" | "2pass" | "two_pass" | "twopass" => "vbr_2pass".to_owned(),
        other => other.to_owned(),
    }
}

/// Convert channel count into the settings registry's canonical channel layout key.
pub fn layout_for_channel_count(channels: u32) -> Option<&'static str> {
    match channels {
        1 => Some("mono"),
        2 => Some("stereo"),
        3 => Some("surround_2_1"),
        4 => Some("surround_4_0"),
        6 => Some("surround_5_1"),
        8 => Some("surround_7_1"),
        _ => None,
    }
}

/// Parse an audio channel count or layout string (`"stereo"`, `"5.1"`, `"6"`, `"surround_5_1"`, etc.).
pub fn parse_audio_channels_text(raw: &str) -> Option<(u32, &'static str)> {
    let norm = raw.trim().to_ascii_lowercase();
    match norm.as_str() {
        "1" | "1.0" | "mono" => Some((1, "mono")),
        "2" | "2.0" | "stereo" => Some((2, "stereo")),
        "3" | "2.1" | "surround_2_1" | "surround-2-1" => Some((3, "surround_2_1")),
        "4" | "4.0" | "quad" | "surround_4_0" | "surround-4-0" => Some((4, "surround_4_0")),
        "6" | "5.1" | "surround_5_1" | "surround-5-1" => Some((6, "surround_5_1")),
        "8" | "7.1" | "surround_7_1" | "surround-7-1" => Some((8, "surround_7_1")),
        _ => None,
    }
}

fn validate_video_codec_container(
    codec: RecordingVideoCodec,
    container: RecordingContainer,
) -> R<()> {
    codec.validate_for_container(container)?;
    match codec {
        RecordingVideoCodec::ProResProxy
        | RecordingVideoCodec::ProResLt
        | RecordingVideoCodec::ProRes422
        | RecordingVideoCodec::ProRes422Hq
        | RecordingVideoCodec::ProRes4444
        | RecordingVideoCodec::ProRes4444Xq => {
            if !matches!(
                container,
                RecordingContainer::QuickTime | RecordingContainer::Matroska
            ) {
                return Err(format!(
                    "Incompatible combination: video codec '{}' requires QuickTime MOV or Matroska MKV, not {}",
                    codec.key(),
                    container.label()
                ));
            }
        }
        RecordingVideoCodec::Ffv1 => {
            if !matches!(
                container,
                RecordingContainer::Matroska | RecordingContainer::QuickTime
            ) {
                return Err(format!(
                    "Incompatible combination: FFV1 requires Matroska MKV or QuickTime MOV, not {}",
                    container.label()
                ));
            }
        }
        RecordingVideoCodec::Mjpeg | RecordingVideoCodec::Dnx(_) => {
            if !matches!(
                container,
                RecordingContainer::QuickTime
                    | RecordingContainer::Matroska
                    | RecordingContainer::Mp4
            ) {
                return Err(format!(
                    "Incompatible combination: video codec '{}' requires MOV, MKV, or MP4, not {}",
                    codec.key(),
                    container.label()
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn validate_audio_codec_container(audio: &ProfileAudio, container: RecordingContainer) -> R<()> {
    match container {
        RecordingContainer::WebM => {
            if audio.codec != "vorbis" {
                return Err(format!(
                    "Incompatible combination: WebM container requires vorbis audio, not {:?}",
                    audio.codec
                ));
            }
        }
        RecordingContainer::MpegTs => {
            if !matches!(audio.codec.as_str(), "aac" | "ac3") {
                return Err(format!(
                    "Incompatible combination: MPEG-TS container supports aac or ac3 audio only, not {:?}",
                    audio.codec
                ));
            }
        }
        RecordingContainer::Flv => {
            if !matches!(audio.codec.as_str(), "aac" | "pcm") {
                return Err(format!(
                    "Incompatible combination: FLV container supports aac or pcm audio only, not {:?}",
                    audio.codec
                ));
            }
            if audio.codec == "pcm" && audio.channels > 2 {
                return Err(format!(
                    "Incompatible combination: FLV PCM audio supports at most 2 channels, got {}",
                    audio.channels
                ));
            }
        }
        RecordingContainer::HybridMp4 | RecordingContainer::FragmentedMp4 => {
            if !matches!(audio.codec.as_str(), "aac" | "flac" | "ac3") {
                return Err(format!(
                    "Incompatible combination: {} container does not support {:?} audio (use aac, flac, or ac3)",
                    container.label(),
                    audio.codec
                ));
            }
        }
        RecordingContainer::Mp4 | RecordingContainer::QuickTime => {
            if audio.codec == "vorbis" {
                return Err(format!(
                    "Incompatible combination: {} container does not carry vorbis audio (use aac, pcm, flac, or ac3)",
                    container.label()
                ));
            }
        }
        RecordingContainer::Matroska => {
            // MKV supports aac, pcm, flac, ac3, and vorbis.
        }
    }
    if audio.codec == "ac3" {
        if audio.channels > 6 {
            return Err(format!(
                "Incompatible combination: AC-3 audio supports at most 6 channels (5.1), got {}",
                audio.channels
            ));
        }
        if !matches!(audio.sample_rate_hz, 32_000 | 44_100 | 48_000) {
            return Err(format!(
                "Incompatible combination: AC-3 audio requires 32000, 44100, or 48000 Hz sample rate, got {} Hz",
                audio.sample_rate_hz
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Path & storage management
// ---------------------------------------------------------------------------

/// Validate a local capture profile name and reject traversal or unsafe filename tokens.
pub fn validate_profile_name(name: &str) -> R<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("A capture profile name is required".to_owned());
    }
    if trimmed.len() > 80 {
        return Err("Capture profile name must be at most 80 characters".to_owned());
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!(
            "Capture profile name {name:?} contains control characters"
        ));
    }
    if Path::new(trimmed).is_absolute()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
    {
        return Err(format!(
            "Capture profile name {name:?} must not contain path separators or absolute paths"
        ));
    }
    if trimmed == "." || trimmed == ".." || trimmed.contains("..") {
        return Err(format!(
            "Capture profile name {name:?} must not contain parent-directory traversal ('..')"
        ));
    }
    if trimmed.starts_with('.') || trimmed.ends_with('.') {
        return Err(format!(
            "Capture profile name {name:?} must not start or end with a dot"
        ));
    }
    if trimmed
        .chars()
        .any(|ch| matches!(ch, '*' | '?' | '"' | '<' | '>' | '|'))
    {
        return Err(format!(
            "Capture profile name {name:?} contains disallowed filename characters"
        ));
    }
    Ok(trimmed.to_owned())
}

/// Default storage folder for local capture profiles.
pub fn default_directory() -> PathBuf {
    crate::queue::home().join(PROFILES_FOLDER)
}

/// Resolve the file path of a named capture profile inside `dir`.
pub fn profile_path(dir: &Path, name: &str) -> R<PathBuf> {
    let safe = validate_profile_name(name)?;
    Ok(dir.join(format!("{safe}.json")))
}

/// Write raw bytes atomically via a temporary sibling file and rename.
fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create folder '{}': {e}", parent.display()))?;
        }
    }
    let tmp = sibling_staging_path(path)?;
    fs::write(&tmp, bytes).map_err(|e| format!("Cannot write '{}': {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Cannot publish '{}': {e}", path.display())
    })
}

/// Write a file atomically via a temporary sibling file and rename.
fn write_atomic(path: &Path, content: &str) -> R<()> {
    write_atomic_bytes(path, content.as_bytes())
}

/// Build a unique sibling staging path in `target`'s parent directory, keeping
/// any file extension intact so container writers see the expected extension.
fn sibling_staging_path(target: &Path) -> R<PathBuf> {
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Path '{}' must name a destination file", target.display()))?;
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let staged_name = match target.extension().and_then(|e| e.to_str()) {
        Some(ext) if !ext.is_empty() => {
            let stem = target
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(file_name);
            format!(".{stem}.tmp.{pid}.{seq}.{ext}")
        }
        _ => format!(".{file_name}.tmp.{pid}.{seq}"),
    };
    Ok(match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(staged_name),
        _ => PathBuf::from(staged_name),
    })
}

struct StagingCleanupGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingCleanupGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingCleanupGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

struct SettingsRollbackSnapshot {
    prev_reg: SettingsRegistry,
    studio_path: PathBuf,
    studio_existed: bool,
    engine_path: PathBuf,
    prev_engine_bytes: Option<Vec<u8>>,
}

impl SettingsRollbackSnapshot {
    fn capture(prev_reg: &SettingsRegistry) -> Self {
        let studio_path = crate::queue::home().join("studio.json");
        let engine_path = EngineSettings::settings_path();
        Self {
            prev_reg: prev_reg.clone(),
            studio_existed: studio_path.exists(),
            studio_path,
            prev_engine_bytes: fs::read(&engine_path).ok(),
            engine_path,
        }
    }

    fn rollback(&self) {
        if self.studio_existed {
            let _ = crate::engine_cli::save_runtime_settings(&self.prev_reg);
        } else {
            let _ = fs::remove_file(&self.studio_path);
        }
        match &self.prev_engine_bytes {
            Some(bytes) => {
                let _ = write_atomic_bytes(&self.engine_path, bytes);
            }
            None => {
                let _ = fs::remove_file(&self.engine_path);
            }
        }
    }
}

/// Resolve and validate an external export path (refusing `..`, directories,
/// symlink escapes, and paths inside the profile store itself).
pub fn resolve_export_path(path: &Path, store_dir: &Path) -> R<PathBuf> {
    let raw = path
        .to_str()
        .ok_or_else(|| "Export path must be valid UTF-8".to_owned())?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("An export path is required".to_owned());
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!("Export path {trimmed:?} contains control characters"));
    }
    if path.components().any(|c| matches!(c, Component::ParentDir))
        || trimmed.split(['/', '\\']).any(|s| s == "..")
    {
        return Err(format!(
            "Export path {trimmed:?} must not contain parent-directory ('..') traversal segments"
        ));
    }
    if path.file_name().is_none()
        || trimmed.ends_with('/')
        || trimmed.ends_with('\\')
        || trimmed == "."
    {
        return Err(format!("Export path {trimmed:?} must name a destination file"));
    }
    let resolved = if path.is_absolute() {
        PathBuf::from(trimmed)
    } else {
        std::env::current_dir()
            .map_err(|e| format!("Cannot determine working directory: {e}"))?
            .join(trimmed)
    };
    if resolved.is_dir() {
        return Err(format!(
            "Export path '{}' names a directory, not a file",
            resolved.display()
        ));
    }
    let canon_store = fs::canonicalize(store_dir).unwrap_or_else(|_| store_dir.to_path_buf());
    let canon_parent = resolved
        .parent()
        .and_then(|p| fs::canonicalize(p).ok())
        .unwrap_or_else(|| resolved.parent().map(Path::to_path_buf).unwrap_or_default());
    if canon_parent.starts_with(&canon_store) {
        return Err(format!(
            "Export path '{}' must be outside the local capture profiles store '{}'",
            resolved.display(),
            store_dir.display()
        ));
    }
    Ok(resolved)
}

/// List all valid local capture profiles stored in `dir`, sorted by name.
pub fn list_profiles(dir: &Path) -> R<Vec<CaptureProfile>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut profiles = Vec::new();
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("Cannot read capture profiles folder '{}': {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if !path.is_file() || path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Ok(profile) = read_profile_file(&path) {
            profiles.push(profile);
        }
    }
    profiles.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    Ok(profiles)
}

/// Read and validate one profile JSON document from `path`.
pub fn read_profile_file(path: &Path) -> R<CaptureProfile> {
    let bytes = fs::read(path)
        .map_err(|e| format!("Cannot read capture profile '{}': {e}", path.display()))?;
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("Capture profile '{}' is not valid UTF-8", path.display()))?;
    crate::engine_cli::reject_duplicate_json_keys(&text)?;
    let mut profile: CaptureProfile = serde_json::from_str(&text)
        .map_err(|e| format!("Invalid capture profile '{}': {e}", path.display()))?;
    profile.normalize();
    profile.validate()?;
    Ok(profile)
}

/// Find a named local capture profile in `dir` (case-insensitive fallback).
pub fn find_profile(dir: &Path, name: &str) -> R<(CaptureProfile, PathBuf)> {
    let safe = validate_profile_name(name)?;
    let direct = dir.join(format!("{safe}.json"));
    if direct.is_file() {
        let profile = read_profile_file(&direct)?;
        return Ok((profile, direct));
    }
    if dir.exists() {
        let lower = safe.to_ascii_lowercase();
        for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("json") {
                if let Ok(profile) = read_profile_file(&path) {
                    if profile.name.to_ascii_lowercase() == lower {
                        return Ok((profile, path));
                    }
                }
            }
        }
    }
    Err(format!("Capture profile {name:?} was not found"))
}

/// Save a new local capture profile to `dir`.
pub fn create_profile(dir: &Path, profile: &CaptureProfile, overwrite: bool) -> R<PathBuf> {
    let mut normalized = profile.clone();
    normalized.normalize();
    normalized.validate()?;
    let path = profile_path(dir, &normalized.name)?;
    if !overwrite && (path.exists() || find_profile(dir, &normalized.name).is_ok()) {
        return Err(format!(
            "Capture profile {:?} already exists (set overwrite: true to replace it)",
            normalized.name
        ));
    }
    let body = serde_json::to_string_pretty(&normalized).map_err(|e| e.to_string())?;
    write_atomic(&path, &body)?;
    Ok(path)
}

/// Update an existing local capture profile in `dir`.
pub fn update_profile(dir: &Path, profile: &CaptureProfile) -> R<PathBuf> {
    let mut normalized = profile.clone();
    normalized.normalize();
    normalized.validate()?;
    let (_existing, existing_path) = find_profile(dir, &normalized.name)?;
    let body = serde_json::to_string_pretty(&normalized).map_err(|e| e.to_string())?;
    write_atomic(&existing_path, &body)?;
    Ok(existing_path)
}

/// Duplicate a local capture profile or built-in delivery profile to `new_name`.
pub fn duplicate_profile(
    dir: &Path,
    from: &str,
    new_name: &str,
    overrides: Option<&Map<String, Value>>,
    overwrite: bool,
) -> R<(CaptureProfile, PathBuf)> {
    let target_name = validate_profile_name(new_name)?;
    if is_builtin_delivery_profile(&target_name) {
        return Err(format!(
            "Profile name {target_name:?} is reserved by a built-in delivery profile"
        ));
    }
    let mut copy = if let Ok((existing, _)) = find_profile(dir, from) {
        existing
    } else if is_builtin_delivery_profile(from) {
        seed_from_builtin(from, &target_name)?
    } else {
        return Err(format!("Source capture profile {from:?} was not found"));
    };
    copy.name = target_name;
    if let Some(fields) = overrides {
        apply_field_overrides(&mut copy, fields)?;
    }
    copy.normalize();
    copy.validate()?;
    let path = create_profile(dir, &copy, overwrite)?;
    Ok((copy, path))
}

/// Rename an existing local capture profile atomically.
pub fn rename_profile(dir: &Path, from: &str, to: &str) -> R<(CaptureProfile, PathBuf)> {
    if is_builtin_delivery_profile(from) {
        return Err(format!(
            "Built-in delivery profile {from:?} cannot be renamed"
        ));
    }
    let target_name = validate_profile_name(to)?;
    if is_builtin_delivery_profile(&target_name) {
        return Err(format!(
            "Profile name {target_name:?} is reserved by a built-in delivery profile"
        ));
    }
    let (mut profile, old_path) = find_profile(dir, from)?;
    let new_path = profile_path(dir, &target_name)?;
    if old_path != new_path && (new_path.exists() || find_profile(dir, &target_name).is_ok()) {
        return Err(format!(
            "Capture profile {target_name:?} already exists"
        ));
    }
    profile.name = target_name;
    profile.normalize();
    profile.validate()?;
    let body = serde_json::to_string_pretty(&profile).map_err(|e| e.to_string())?;
    write_atomic(&new_path, &body)?;
    if old_path != new_path {
        let _ = fs::remove_file(&old_path);
    }
    Ok((profile, new_path))
}

/// Remove a local capture profile from active storage by relocating it to `archived/`.
pub fn delete_profile(
    dir: &Path,
    name: &str,
    active_names: &[&str],
    force: bool,
) -> R<(PathBuf, PathBuf)> {
    if is_builtin_delivery_profile(name) {
        return Err(format!(
            "Built-in delivery profile {name:?} is preserved and cannot be deleted"
        ));
    }
    let (profile, original) = find_profile(dir, name)?;
    if !force
        && active_names
            .iter()
            .any(|active| active.eq_ignore_ascii_case(&profile.name))
    {
        return Err(format!(
            "Capture profile {:?} is currently active; switch to another profile or pass force: true to delete it",
            profile.name
        ));
    }
    let archive_dir = dir.join(ARCHIVED_FOLDER);
    fs::create_dir_all(&archive_dir)
        .map_err(|e| format!("Cannot create archive folder '{}': {e}", archive_dir.display()))?;
    let mut archived = archive_dir.join(format!("{}.json", profile.name));
    let mut suffix = 1u64;
    while archived.exists() {
        archived = archive_dir.join(format!("{}-{suffix}.json", profile.name));
        suffix += 1;
    }
    fs::rename(&original, &archived).map_err(|e| {
        format!(
            "Cannot archive capture profile '{}' to '{}': {e}",
            original.display(),
            archived.display()
        )
    })?;
    Ok((original, archived))
}

/// Export a named local capture profile to an external standalone JSON file.
pub fn export_profile(
    profile: &CaptureProfile,
    dest: &Path,
    store_dir: &Path,
    overwrite: bool,
) -> R<ExportReceipt> {
    let mut normalized = profile.clone();
    normalized.normalize();
    normalized.validate()?;
    let target = resolve_export_path(dest, store_dir)?;
    if target.exists() && !overwrite {
        return Err(format!(
            "Export destination '{}' already exists (set overwrite: true to replace it)",
            target.display()
        ));
    }
    let body = serde_json::to_string_pretty(&normalized).map_err(|e| e.to_string())?;
    write_atomic(&target, &body)?;
    let bytes = body.len() as u64;
    let sha256 = format!("{:x}", Sha256::digest(body.as_bytes()));
    Ok(ExportReceipt {
        name: normalized.name,
        path: target.display().to_string(),
        format: FORMAT_MARKER.to_owned(),
        bytes,
        sha256,
    })
}

/// Import a capture profile JSON file into the local store.
pub fn import_profile(
    dir: &Path,
    src: &Path,
    rename_to: Option<&str>,
    overwrite: bool,
) -> R<(CaptureProfile, PathBuf)> {
    if !src.is_file() {
        return Err(format!(
            "Import file '{}' was not found",
            src.display()
        ));
    }
    let bytes = fs::read(src)
        .map_err(|e| format!("Cannot read import file '{}': {e}", src.display()))?;
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("Import file '{}' is not valid UTF-8", src.display()))?;
    crate::engine_cli::reject_duplicate_json_keys(&text)?;
    let raw: Value = serde_json::from_str(&text)
        .map_err(|e| format!("Invalid capture profile JSON in '{}': {e}", src.display()))?;
    let format = raw
        .get("format")
        .and_then(Value::as_str)
        .ok_or_else(|| "Import file is missing the required 'format' marker".to_owned())?;
    if format != FORMAT_MARKER {
        return Err(format!(
            "Unsupported import format {format:?}; expected {FORMAT_MARKER:?}"
        ));
    }
    let mut profile: CaptureProfile = serde_json::from_value(raw)
        .map_err(|e| format!("Invalid capture profile fields in '{}': {e}", src.display()))?;
    if let Some(new_name) = rename_to.map(str::trim).filter(|s| !s.is_empty()) {
        profile.name = new_name.to_owned();
    }
    profile.normalize();
    profile.validate()?;
    let saved = create_profile(dir, &profile, overwrite)?;
    Ok((profile, saved))
}

// ---------------------------------------------------------------------------
// Apply to SettingsRegistry and EngineSettings
// ---------------------------------------------------------------------------

/// Compute the runtime settings updates for applying `profile` to `target` and
/// apply them cleanly into `registry`.
pub fn apply_profile_to_registry(
    profile: &CaptureProfile,
    target: ApplyTarget,
    stream_protocol_override: Option<&str>,
    endpoint_override: Option<&str>,
    registry: &mut SettingsRegistry,
) -> R<Vec<(&'static str, SettingValue)>> {
    // Validate ALL requested targets before mutating a single setting.
    let mut validated = Vec::new();
    for one in target.targets() {
        let compat = profile.validate_for_target(one, stream_protocol_override, endpoint_override)?;
        validated.push((one, compat));
    }

    let mut updates: Vec<(&'static str, SettingValue)> = Vec::new();
    updates.push((
        "capture.active_profile",
        SettingValue::Text(profile.name.clone()),
    ));

    let rounded_fps = profile.fps_rounded();
    let apply_common_video_audio = |updates: &mut Vec<(&'static str, SettingValue)>| {
        updates.push((
            "video.fps_num",
            SettingValue::Int(i128::from(profile.video.fps_num)),
        ));
        updates.push((
            "video.fps_den",
            SettingValue::Int(i128::from(profile.video.fps_den)),
        ));
        updates.push((
            "video.fps_mode",
            SettingValue::Text(profile.video.fps_mode.clone()),
        ));
        updates.push((
            "video.scaling_mode",
            SettingValue::Text(profile.video.scaling_mode.clone()),
        ));
        updates.push((
            "video.downscale_filter",
            SettingValue::Text(profile.video.scaling_filter.clone()),
        ));
        if profile.video.width > 0 && profile.video.height > 0 {
            updates.push((
                "video.output_width",
                SettingValue::Int(i128::from(profile.video.width)),
            ));
            updates.push((
                "video.output_height",
                SettingValue::Int(i128::from(profile.video.height)),
            ));
        }
        updates.push((
            "audio.sample_rate_hz",
            SettingValue::Int(i128::from(profile.audio.sample_rate_hz)),
        ));
        updates.push((
            "audio.channels",
            SettingValue::Text(profile.audio.channel_layout.clone()),
        ));
        updates.push((
            "audio.bit_depth",
            SettingValue::Int(i128::from(profile.audio.bit_depth)),
        ));
        if profile.audio.bitrate_kbps > 0 {
            updates.push((
                "output.audio_bitrate_kbps",
                SettingValue::Int(i128::from(profile.audio.bitrate_kbps)),
            ));
        }
        if profile.video.bitrate_kbps > 0 {
            updates.push((
                "output.video_bitrate_kbps",
                SettingValue::Int(i128::from(profile.video.bitrate_kbps)),
            ));
        }
        if let Some(max_kbps) = profile.video.max_bitrate_kbps {
            updates.push((
                "output.video_max_bitrate_kbps",
                SettingValue::Int(i128::from(max_kbps)),
            ));
        }
        updates.push((
            "output.qp_crf",
            SettingValue::Int(i128::from(profile.video.quality)),
        ));
        updates.push((
            "output.encoder_preset",
            SettingValue::Text(profile.video.preset.clone()),
        ));
        updates.push((
            "output.profile",
            SettingValue::Text(profile.video.bitstream_profile.clone()),
        ));
        updates.push((
            "output.keyframe_interval_sec",
            SettingValue::Int(i128::from(profile.video.keyframe_interval_sec)),
        ));
        updates.push((
            "output.bframes",
            SettingValue::Int(i128::from(profile.video.bframes)),
        ));
        updates.push((
            "nle.frame_timing",
            SettingValue::Text(profile.video.frame_timing.clone()),
        ));
    };

    let mut applied_common = false;
    for (one, compat) in &validated {
        if !applied_common {
            apply_common_video_audio(&mut updates);
            applied_common = true;
        }
        match one {
            CaptureTarget::Basic => {
                updates.push((
                    "capture.basic_profile",
                    SettingValue::Text(profile.name.clone()),
                ));
                updates.push((
                    "output.container",
                    SettingValue::Text(profile.container.clone()),
                ));
                updates.push((
                    "output.video_encoder",
                    SettingValue::Text(profile.video.codec.clone()),
                ));
                updates.push((
                    "output.rate_control",
                    SettingValue::Text(profile.video.rate_control.clone()),
                ));
                if matches!(profile.audio.codec.as_str(), "aac" | "pcm" | "flac" | "ac3") {
                    updates.push((
                        "output.audio_encoder",
                        SettingValue::Text(profile.audio.codec.clone()),
                    ));
                }
                updates.push(("cap.basic.fps", SettingValue::Int(i128::from(rounded_fps))));
                if profile.video.scaling_mode == "upscale" {
                    if matches!(profile.video.height, 1080 | 1440 | 2160) {
                        updates.push((
                            "cap.basic.upscale",
                            SettingValue::Text(profile.video.height.to_string()),
                        ));
                    }
                } else {
                    updates.push((
                        "cap.basic.upscale",
                        SettingValue::Text("none".to_owned()),
                    ));
                }
            }
            CaptureTarget::Studio => {
                updates.push((
                    "capture.studio_profile",
                    SettingValue::Text(profile.name.clone()),
                ));
                updates.push((
                    "output.container",
                    SettingValue::Text(profile.container.clone()),
                ));
                updates.push((
                    "output.video_encoder",
                    SettingValue::Text(profile.video.codec.clone()),
                ));
                updates.push((
                    "output.rate_control",
                    SettingValue::Text(profile.video.rate_control.clone()),
                ));
                if matches!(profile.audio.codec.as_str(), "aac" | "pcm" | "flac" | "ac3") {
                    updates.push((
                        "output.audio_encoder",
                        SettingValue::Text(profile.audio.codec.clone()),
                    ));
                }
                updates.push(("cap.pro.fps", SettingValue::Int(i128::from(rounded_fps))));
                if profile.video.bitrate_kbps > 0 {
                    updates.push((
                        "cap.pro.video_kbps",
                        SettingValue::Int(i128::from(profile.video.bitrate_kbps)),
                    ));
                }
                if profile.audio.bitrate_kbps > 0 {
                    updates.push((
                        "cap.pro.audio_kbps",
                        SettingValue::Int(i128::from(profile.audio.bitrate_kbps)),
                    ));
                }
                if profile.video.height > 0 {
                    updates.push((
                        "cap.pro.output_height",
                        SettingValue::Int(i128::from(profile.video.height)),
                    ));
                }
            }
            CaptureTarget::Streaming => {
                updates.push((
                    "capture.stream_profile",
                    SettingValue::Text(profile.name.clone()),
                ));
                let proto = compat
                    .effective_protocol
                    .as_deref()
                    .unwrap_or(&profile.streaming.protocol);
                let registry_proto = if proto == "whip" { "custom" } else { proto };
                updates.push((
                    "stream.protocol",
                    SettingValue::Text(registry_proto.to_owned()),
                ));
                if matches!(profile.video.codec.as_str(), "h264" | "hevc" | "av1") {
                    updates.push((
                        "stream.video_encoder",
                        SettingValue::Text(profile.video.codec.clone()),
                    ));
                }
                let stream_rc = match profile.video.rate_control.as_str() {
                    "vbr_1pass" => "vbr",
                    other => other,
                };
                if matches!(stream_rc, "cbr" | "vbr" | "cqp" | "crf" | "abr") {
                    updates.push((
                        "stream.rate_control",
                        SettingValue::Text(stream_rc.to_owned()),
                    ));
                }
                updates.push(("cap.pro.fps", SettingValue::Int(i128::from(rounded_fps))));
                if profile.video.bitrate_kbps > 0 {
                    updates.push((
                        "cap.pro.video_kbps",
                        SettingValue::Int(i128::from(profile.video.bitrate_kbps)),
                    ));
                }
                if profile.audio.bitrate_kbps > 0 {
                    updates.push((
                        "cap.pro.audio_kbps",
                        SettingValue::Int(i128::from(profile.audio.bitrate_kbps)),
                    ));
                }
                let endpoint = endpoint_override
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        (!profile.streaming.endpoint.is_empty())
                            .then_some(profile.streaming.endpoint.as_str())
                    });
                if let Some(url) = endpoint {
                    updates.push(("stream.server", SettingValue::Text(url.to_owned())));
                    if url.starts_with("rtmp://")
                        || url.starts_with("rtmps://")
                        || url.starts_with("srt://")
                        || url.starts_with("rist://")
                    {
                        updates.push(("cap.pro.endpoint", SettingValue::Text(url.to_owned())));
                    }
                }
            }
        }
    }

    // Deduplicate while preserving last write per key, then validate on a probe clone first.
    let mut final_updates: Vec<(&'static str, SettingValue)> = Vec::new();
    for (k, v) in updates {
        if let Some(slot) = final_updates.iter_mut().find(|(ek, _)| *ek == k) {
            slot.1 = v;
        } else {
            final_updates.push((k, v));
        }
    }
    let mut probe = registry.clone();
    for (k, v) in &final_updates {
        probe
            .set_user(k, v.clone())
            .map_err(|e| format!("Apply setting {k}: {e}"))?;
    }
    *registry = probe;
    Ok(final_updates)
}

/// Apply `profile` to `EngineSettings` for `target` and validate `EngineSettings`
/// before committing.
pub fn apply_profile_to_engine_settings(
    profile: &CaptureProfile,
    target: ApplyTarget,
    stream_protocol_override: Option<&str>,
    endpoint_override: Option<&str>,
    engine: &mut EngineSettings,
) -> R<()> {
    let mut probe = engine.clone();
    let fps = profile.fps_rounded();
    let kf_frames = profile.video.keyframe_interval_sec.saturating_mul(fps);
    let audio_track = EncodeAudioCodec::parse(&profile.audio.codec).map(|_| AudioTrackChoice {
        codec: profile.audio.codec.clone(),
        sample_rate: profile.audio.sample_rate_hz,
        channels: profile.audio.channels,
        bits_per_sample: u32::from(profile.audio.bit_depth),
        bitrate_kbps: profile.audio.bitrate_kbps,
    });

    for one in target.targets() {
        profile.validate_for_target(one, stream_protocol_override, endpoint_override)?;
        match one {
            CaptureTarget::Basic => {
                probe.basic.fps = fps;
                probe.basic.video_bitrate_kbps = profile.video.bitrate_kbps.max(1);
                probe.basic.video_codec = profile.video.codec.clone();
                probe.basic.rate_control = profile.video.rate_control.clone();
                probe.basic.bframes = u32::from(profile.video.bframes);
                probe.basic.keyframe_interval_frames = kf_frames;
                probe.basic.timing = profile.video.frame_timing.clone();
                probe.basic.container = profile.container.clone();
                probe.basic.upscale_target =
                    (profile.video.scaling_mode == "upscale" && profile.video.height > 0)
                        .then_some(profile.video.height);
                probe.basic.scaling_mode = profile.video.scaling_mode.clone();
                if let Some(track) = audio_track.clone() {
                    probe.basic.audio_tracks = vec![track];
                }
            }
            CaptureTarget::Studio => {
                probe.studio.fps = fps;
                probe.studio.video_bitrate_kbps = profile.video.bitrate_kbps.max(1);
                if profile.audio.bitrate_kbps > 0 {
                    probe.studio.audio_bitrate_kbps = profile.audio.bitrate_kbps;
                }
                if EncodeVideoCodec::parse(&profile.video.codec).is_some() {
                    probe.studio.video_codec = profile.video.codec.clone();
                }
                if EncodeRateControl::parse(&profile.video.rate_control).is_some() {
                    probe.studio.rate_control = profile.video.rate_control.clone();
                }
                probe.studio.bframes = u32::from(profile.video.bframes);
                probe.studio.keyframe_interval_frames = kf_frames;
                probe.studio.timing = profile.video.frame_timing.clone();
                probe.studio.container = profile.container.clone();
                if profile.video.height >= 2 && profile.video.height % 2 == 0 {
                    probe.studio.output_height = profile.video.height;
                }
                probe.studio.scaling_mode = profile.video.scaling_mode.clone();
                probe.studio.upscale_target =
                    (profile.video.scaling_mode == "upscale" && profile.video.height > 0)
                        .then_some(profile.video.height);
                probe.studio.scaling_mode = profile.video.scaling_mode.clone();
                if let Some(track) = audio_track.clone() {
                    probe.studio.audio_tracks = vec![track];
                }
            }
            CaptureTarget::Streaming => {
                probe.studio.fps = fps;
                probe.studio.video_bitrate_kbps = profile.video.bitrate_kbps.max(1);
                if profile.audio.bitrate_kbps > 0 {
                    probe.studio.audio_bitrate_kbps = profile.audio.bitrate_kbps;
                }
                if EncodeVideoCodec::parse(&profile.video.codec).is_some() {
                    probe.studio.video_codec = profile.video.codec.clone();
                }
                if EncodeRateControl::parse(&profile.video.rate_control).is_some() {
                    probe.studio.rate_control = profile.video.rate_control.clone();
                }
                probe.studio.keyframe_interval_frames = kf_frames;
                if profile.video.height >= 2 && profile.video.height % 2 == 0 {
                    probe.studio.output_height = profile.video.height;
                }
                probe.studio.scaling_mode = profile.video.scaling_mode.clone();
                let endpoint = endpoint_override
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        (!profile.streaming.endpoint.is_empty())
                            .then_some(profile.streaming.endpoint.as_str())
                    });
                if let Some(url) = endpoint {
                    if url.starts_with("rtmp://")
                        || url.starts_with("rtmps://")
                        || url.starts_with("srt://")
                        || url.starts_with("rist://")
                    {
                        probe.studio.stream_endpoint = url.to_owned();
                    }
                }
            }
        }
    }
    probe.validate()?;
    *engine = probe;
    Ok(())
}

// ---------------------------------------------------------------------------
// Real-media profile execution
// ---------------------------------------------------------------------------

struct DecodedSourceMedia {
    width: u32,
    height: u32,
    frames_bgra: Vec<Frame>,
    audio_sample_rate: u32,
    audio_channels: usize,
    audio_pcm_f32: Vec<f32>,
}

fn decode_real_media_source(source: &Path) -> R<DecodedSourceMedia> {
    if !source.is_file() {
        return Err(format!("Media source '{}' was not found", source.display()));
    }
    let ext = source
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if matches!(ext.as_str(), "mkv" | "webm") {
        decode_mkv_source(source)
    } else {
        decode_mp4_source(source)
    }
}

fn decode_mp4_source(source: &Path) -> R<DecodedSourceMedia> {
    let tracks = mp4::read_tracks(source)?;
    let video_track = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| format!("Source '{}' carries no video track", source.display()))?;
    let mut file = fs::File::open(source)
        .map_err(|e| format!("Cannot open source '{}': {e}", source.display()))?;

    let mut frames_bgra = Vec::new();
    let width = video_track.width;
    let height = video_track.height;
    let mut avcc_decoder = if !video_track.avcc_record.is_empty() {
        Some(BaselineH264Decoder::from_avcc(&video_track.avcc_record)?)
    } else {
        None
    };

    for i in 0..video_track.sizes.len() {
        let sample = mp4::read_sample(&mut file, video_track, i)?;
        let decoded = if let Some(ref mut decoder) = avcc_decoder {
            decoder.decode_avcc_sample(&sample)?
        } else {
            let mut annex = AnnexBH264StreamDecoder::new(4);
            annex.push(&sample)?;
            annex.finish()?;
            annex
                .next_frame()
                .ok_or_else(|| "Decoded H.264 sample yielded no picture".to_owned())?
        };
        let rgb = color::yuv420p_to_rgb24(
            &decoded.y,
            &decoded.u,
            &decoded.v,
            decoded.width,
            decoded.height,
        )?;
        let bgra = rgb24_to_bgra(&rgb);
        frames_bgra.push(Frame {
            width: decoded.width as u32,
            height: decoded.height as u32,
            bgra,
            pts_ms: (i as u64) * 33,
        });
    }
    if frames_bgra.is_empty() {
        return Err(format!("Source '{}' yielded zero video frames", source.display()));
    }

    let (audio_sample_rate, audio_channels, audio_pcm_f32) =
        if let Some(audio_track) = tracks.iter().find(|t| !t.is_video()) {
            decode_mp4_audio(&mut file, audio_track)?
        } else {
            (0, 0, Vec::new())
        };

    Ok(DecodedSourceMedia {
        width,
        height,
        frames_bgra,
        audio_sample_rate,
        audio_channels,
        audio_pcm_f32,
    })
}

fn decode_mp4_audio(file: &mut fs::File, track: &mp4::Mp4Track) -> R<(u32, usize, Vec<f32>)> {
    let sample_rate = track.sample_rate.max(8_000);
    let channels = (track.channels as usize).max(1);
    let mut pcm = Vec::new();
    if track.codec == "mp4a" {
        let mut dec = aac_lc::AacLcStreamDecoder::new(channels, sample_rate)?;
        for i in 0..track.sizes.len() {
            let sample = mp4::read_sample(file, track, i)?;
            dec.decode_frame(&sample, &mut pcm)?;
        }
    } else if track.is_ac3 {
        let mut dec = ac3::Ac3StreamDecoder::new();
        for i in 0..track.sizes.len() {
            let sample = mp4::read_sample(file, track, i)?;
            dec.decode_chunk(&sample, &mut pcm)?;
        }
    } else if matches!(track.codec.as_str(), "lpcm" | "sowt" | "twos" | "in24") {
        let bps = if track.codec == "in24" { 3usize } else { 2usize };
        let le = track.pcm_little_endian || track.codec == "sowt";
        for i in 0..track.sizes.len() {
            let raw = mp4::read_sample(file, track, i)?;
            for chunk in raw.chunks_exact(bps) {
                let sample = if bps == 2 {
                    let v = if le {
                        i16::from_le_bytes([chunk[0], chunk[1]])
                    } else {
                        i16::from_be_bytes([chunk[0], chunk[1]])
                    };
                    f32::from(v) / 32768.0
                } else {
                    let v = if le {
                        ((chunk[2] as i8 as i32) << 16)
                            | ((chunk[1] as i32) << 8)
                            | (chunk[0] as i32)
                    } else {
                        ((chunk[0] as i8 as i32) << 16)
                            | ((chunk[1] as i32) << 8)
                            | (chunk[2] as i32)
                    };
                    (v as f32) / 8_388_608.0
                };
                pcm.push(sample);
            }
        }
    }
    Ok((sample_rate, channels, pcm))
}

fn decode_mkv_source(source: &Path) -> R<DecodedSourceMedia> {
    let parsed = mkv::read_mkv_media(source)?;
    let video_track = parsed
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .ok_or_else(|| format!("MKV source '{}' carries no video track", source.display()))?;
    let mut decoder = BaselineH264Decoder::from_avcc(&video_track.codec_private)?;
    let mut frames_bgra = Vec::new();
    for (idx, block) in parsed
        .blocks
        .iter()
        .filter(|b| b.track_number == video_track.track_number)
        .enumerate()
    {
        let decoded = decoder.decode_avcc_sample(&block.data)?;
        let rgb = color::yuv420p_to_rgb24(
            &decoded.y,
            &decoded.u,
            &decoded.v,
            decoded.width,
            decoded.height,
        )?;
        frames_bgra.push(Frame {
            width: decoded.width as u32,
            height: decoded.height as u32,
            bgra: rgb24_to_bgra(&rgb),
            pts_ms: block.pts_ms.max((idx as u64) * 33),
        });
    }
    if frames_bgra.is_empty() {
        return Err(format!("MKV source '{}' yielded zero video frames", source.display()));
    }
    Ok(DecodedSourceMedia {
        width: video_track.width,
        height: video_track.height,
        frames_bgra,
        audio_sample_rate: 0,
        audio_channels: 0,
        audio_pcm_f32: Vec::new(),
    })
}

/// Compute output dimensions for `(src_w, src_h)` given profile `(target_w, target_h, scaling_mode)`.
pub fn plan_output_dimensions(
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
    scaling_mode: &str,
) -> (u32, u32) {
    let even = |v: u32| (v.max(16) / 2) * 2;
    if scaling_mode == "source" || target_w == 0 || target_h == 0 {
        return (even(src_w), even(src_h));
    }
    match scaling_mode {
        "fit" => {
            let sx = f64::from(target_w) / f64::from(src_w.max(1));
            let sy = f64::from(target_h) / f64::from(src_h.max(1));
            let scale = sx.min(sy);
            let w = ((f64::from(src_w) * scale) * 0.5).round() as u32 * 2;
            let h = ((f64::from(src_h) * scale) * 0.5).round() as u32 * 2;
            (w.max(16), h.max(16))
        }
        "upscale" => {
            if src_h >= target_h && src_w >= target_w {
                (even(src_w), even(src_h))
            } else {
                (even(target_w), even(target_h))
            }
        }
        // "stretch" | "fill"
        _ => (even(target_w), even(target_h)),
    }
}

fn remap_audio_channels(
    input: &[f32],
    in_channels: usize,
    out_channels: usize,
) -> Vec<f32> {
    if in_channels == 0 || out_channels == 0 || input.is_empty() {
        return Vec::new();
    }
    if in_channels == out_channels {
        return input.to_vec();
    }
    let frames = input.len() / in_channels;
    let mut out = vec![0.0f32; frames * out_channels];
    for f in 0..frames {
        let src = &input[f * in_channels..(f + 1) * in_channels];
        let dst = &mut out[f * out_channels..(f + 1) * out_channels];
        if out_channels == 1 {
            let sum: f32 = src.iter().copied().sum();
            dst[0] = (sum / in_channels as f32).clamp(-1.0, 1.0);
        } else if in_channels == 1 {
            for ch in dst.iter_mut() {
                *ch = src[0];
            }
        } else {
            // Stereo / multi-channel mapping preserving L/R front pair and deriving center/surround cleanly.
            let left = src[0];
            let right = src[1.min(in_channels - 1)];
            dst[0] = left;
            dst[1] = right;
            if out_channels >= 3 {
                dst[2] = ((left + right) * 0.5).clamp(-1.0, 1.0);
            }
            for c in 3..out_channels {
                if c < in_channels {
                    dst[c] = src[c];
                } else {
                    dst[c] = if c % 2 == 0 { left * 0.5 } else { right * 0.5 };
                }
            }
        }
    }
    out
}

fn resample_pcm_linear(
    input: &[f32],
    channels: usize,
    src_rate: u32,
    dst_rate: u32,
) -> Vec<f32> {
    if channels == 0 || input.is_empty() || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return input.to_vec();
    }
    let src_frames = input.len() / channels;
    if src_frames <= 1 {
        return input.to_vec();
    }
    let dst_frames =
        (((src_frames as u64) * u64::from(dst_rate)) / u64::from(src_rate)).max(1) as usize;
    let mut out = vec![0.0f32; dst_frames * channels];
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    for df in 0..dst_frames {
        let pos = df as f64 * ratio;
        let i0 = (pos.floor() as usize).min(src_frames - 1);
        let i1 = (i0 + 1).min(src_frames - 1);
        let frac = (pos - i0 as f64) as f32;
        for c in 0..channels {
            let a = input[i0 * channels + c];
            let b = input[i1 * channels + c];
            out[df * channels + c] = a + (b - a) * frac;
        }
    }
    out
}

fn resolve_worker_count(requested_workers: Option<usize>, resource_mode: &str) -> R<(usize, ResourceMode)> {
    let mode = match resource_mode.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => crate::memory_budget::shared_mode(),
        other => ResourceMode::parse(other)
            .ok_or_else(|| format!("Unsupported resource_mode {other:?}; expected auto, standard, performance, or yolo"))?,
    };
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let workers = match requested_workers {
        Some(n) if n > 0 => n, // Honor explicit user worker count without clamping (R16).
        _ => match mode {
            ResourceMode::Yolo | ResourceMode::Performance => cores,
            ResourceMode::Standard => {
                if cores <= 1 {
                    1
                } else {
                    (cores / 2).max(2).min(cores)
                }
            }
        },
    };
    Ok((workers, mode))
}

/// Execute `profile` on real media `source` -> `output` for `target`
/// (`basic`, `studio`, or `streaming`).
pub fn execute_profile_on_media(
    profile: &CaptureProfile,
    target: CaptureTarget,
    stream_protocol_override: Option<&str>,
    endpoint_override: Option<&str>,
    source: &Path,
    output: &Path,
    overwrite: bool,
    requested_workers: Option<usize>,
    resource_mode: &str,
) -> R<Value> {
    let compat = profile.validate_for_target(target, stream_protocol_override, endpoint_override)?;
    if output.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "Output path '{}' must not contain parent-directory ('..') traversal",
            output.display()
        ));
    }
    if output.is_dir() {
        return Err(format!(
            "Output path '{}' names a directory, not a file",
            output.display()
        ));
    }
    let staged_path = sibling_staging_path(output)?;
    if output.exists() && !overwrite {
        return Err(format!(
            "Output path '{}' already exists (set overwrite: true to replace it)",
            output.display()
        ));
    }

    let (workers, mode) = resolve_worker_count(requested_workers, resource_mode)?;
    let media = decode_real_media_source(source)?;
    let (out_w, out_h) = plan_output_dimensions(
        media.width,
        media.height,
        profile.video.width,
        profile.video.height,
        &profile.video.scaling_mode,
    );

    let mem_policy = match mode {
        ResourceMode::Standard => MemoryPolicy::Standard,
        ResourceMode::Performance => MemoryPolicy::Performance,
        ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    let topology = ComputeTopology::discover(mem_policy, false);

    let filter = profile.video.scaling_filter.clone();
    let scaled_frames: Vec<Frame> = if out_w == media.width && out_h == media.height {
        media.frames_bgra
    } else {
        let (results, _receipt) = parallel_map_scheduled(
            &topology,
            "custom_capture_profiles_scale",
            workers,
            &media.frames_bgra,
            |frame| resize_bgra_frame(frame, out_w, out_h, &filter),
        );
        results.into_iter().collect::<R<Vec<_>>>()?
    };

    let container = RecordingContainer::parse(&compat.effective_container).ok_or_else(|| {
        format!(
            "Unsupported effective container {:?}",
            compat.effective_container
        )
    })?;
    let video_codec = RecordingVideoCodec::parse(&profile.video.codec)?;
    let audio_codec = RecordingAudioCodec::parse(&profile.audio.codec);

    let has_audio = !media.audio_pcm_f32.is_empty();
    let target_rate = profile.audio.sample_rate_hz;
    let target_ch = profile.audio.channels as usize;
    let prepared_audio = if has_audio {
        let ch_mapped = remap_audio_channels(&media.audio_pcm_f32, media.audio_channels, target_ch);
        resample_pcm_linear(&ch_mapped, target_ch, media.audio_sample_rate, target_rate)
    } else {
        Vec::new()
    };

    let audio_format = has_audio.then_some((target_rate, target_ch));
    let mut opts = ContainerEncodeOptions::basic_default(
        container,
        out_w as usize,
        out_h as usize,
        (profile.video.fps_num, profile.video.fps_den),
        profile.video.bitrate_kbps.max(1),
        audio_format,
    );
    opts.video_codec = video_codec;
    opts.rate_control = profile.video.rate_control.clone();
    opts.max_bitrate_kbps = profile.video.max_bitrate_kbps;
    opts.qp_crf = profile.video.quality;
    opts.preset = profile.video.preset.clone();
    opts.profile = profile.video.bitstream_profile.clone();
    opts.bframes = profile.video.bframes;
    opts.cfr = profile.video.frame_timing == "cfr";
    let rounded_fps = profile.fps_rounded();
    if profile.video.keyframe_interval_sec > 0 {
        opts.keyframe_interval_frames = profile
            .video
            .keyframe_interval_sec
            .saturating_mul(rounded_fps)
            .max(1);
    }
    opts.two_pass = profile.video.rate_control == "vbr_2pass";
    if opts.two_pass {
        opts.multipass = "two_pass".to_owned();
    }
    opts.audio_codec = audio_codec;
    opts.audio_bitrate_kbps = profile.audio.bitrate_kbps.max(16);
    opts.audio_bit_depth = profile.audio.bit_depth;
    if has_audio {
        opts.target_sample_rate_hz = Some(target_rate);
        opts.target_audio_channels = Some(target_ch);
    }

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create output folder '{}': {e}", parent.display()))?;
        }
    }

    // Encode into a sibling staging file and publish atomically so any decode,
    // scale, or encode failure leaves any preexisting output intact.
    let mut staging_guard = StagingCleanupGuard::new(staged_path.clone());
    let report = {
        let mut sink = ContainerMediaSink::create(&staged_path, opts)?;
        let frame_period_us = ((1_000_000.0 * f64::from(profile.video.fps_den))
            / f64::from(profile.video.fps_num.max(1)))
        .round()
        .max(1.0) as u64;
        let is_cfr = profile.video.frame_timing == "cfr";
        for (idx, frame) in scaled_frames.iter().enumerate() {
            if is_cfr {
                sink.push_bgra(&frame.bgra)?;
            } else {
                let pts_us = (idx as u64).saturating_mul(frame_period_us);
                sink.push_bgra_vfr(&frame.bgra, pts_us, frame_period_us)?;
            }
        }
        if has_audio && !prepared_audio.is_empty() {
            sink.push_audio(&prepared_audio)?;
        }
        sink.finish_with_report()?
    };

    if output.exists() && !overwrite {
        return Err(format!(
            "Output path '{}' already exists (set overwrite: true to replace it)",
            output.display()
        ));
    }
    fs::rename(&staged_path, output).map_err(|e| {
        format!(
            "Cannot atomically publish '{}' to '{}': {e}",
            staged_path.display(),
            output.display()
        )
    })?;
    staging_guard.disarm();

    let out_bytes = fs::read(output)
        .map_err(|e| format!("Cannot inspect encoded output '{}': {e}", output.display()))?;
    let sha256 = format!("{:x}", Sha256::digest(&out_bytes));

    Ok(json!({
        "profile": profile.name,
        "target": target.key(),
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "container": report.container,
        "video_codec": report.video_codec,
        "audio_codec": if container == RecordingContainer::WebM { "vorbis" } else { profile.audio.codec.as_str() },
        "rate_control": report.rate_control,
        "width": out_w,
        "height": out_h,
        "scaling_mode": profile.video.scaling_mode,
        "scaling_filter": profile.video.scaling_filter,
        "fps_num": report.fps.0,
        "fps_den": report.fps.1,
        "fps": f64::from(report.fps.0) / f64::from(report.fps.1.max(1)),
        "cfr": report.cfr,
        "frames_encoded": report.frames_encoded,
        "video_bitrate_kbps": report.target_bitrate_kbps,
        "achieved_bitrate_kbps": report.achieved_bitrate_kbps,
        "quality": report.qp_crf,
        "audio_present": has_audio,
        "audio_channels": if has_audio { profile.audio.channels } else { 0 },
        "audio_sample_rate_hz": if has_audio { target_rate } else { 0 },
        "stream_protocol": compat.effective_protocol,
        "bytes": out_bytes.len() as u64,
        "sha256": sha256,
        "workers": workers,
        "resource_mode": mode.key(),
    }))
}

// ---------------------------------------------------------------------------
// Operation request parsing, validation, and dispatch
// ---------------------------------------------------------------------------

/// Normalize an action alias to its canonical action identifier.
pub fn normalize_action(raw: &str) -> R<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "list" | "ls" => Ok("list"),
        "show" | "get" | "inspect" => Ok("show"),
        "create" | "new" | "save" => Ok("create"),
        "update" | "edit" | "modify" => Ok("update"),
        "duplicate" | "copy" | "clone" => Ok("duplicate"),
        "rename" | "mv" => Ok("rename"),
        "delete" | "remove" | "rm" => Ok("delete"),
        "import" => Ok("import"),
        "export" => Ok("export"),
        "validate" | "check" => Ok("validate"),
        "apply" | "use" | "activate" => Ok("apply"),
        "record" | "capture" | "run" => Ok("record"),
        other => Err(format!(
            "Unknown {OPERATION} action {other:?}; expected one of {}",
            ALL_ACTIONS.join(", ")
        )),
    }
}

/// Allowed fields for each action, used by strict CLI/RPC validation and GUI scoping.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    let canonical = normalize_action(action)?;
    const LIST: &[&str] = &["action", "directory"];
    const SHOW: &[&str] = &["action", "directory", "profile", "name"];
    const PROFILE_EDIT: &[&str] = &[
        "action",
        "directory",
        "profile",
        "name",
        "from_builtin",
        "description",
        "targets",
        "container",
        "video_codec",
        "audio_codec",
        "rate_control",
        "bitrate_kbps",
        "max_bitrate_kbps",
        "quality",
        "preset",
        "bitstream_profile",
        "keyframe_interval_sec",
        "bframes",
        "width",
        "height",
        "scaling_mode",
        "scaling_filter",
        "fps_num",
        "fps_den",
        "fps_mode",
        "frame_timing",
        "audio_bitrate_kbps",
        "audio_sample_rate_hz",
        "audio_channels",
        "audio_bit_depth",
        "stream_protocol",
        "endpoint",
        "overwrite",
    ];
    const DUPLICATE: &[&str] = &[
        "action",
        "directory",
        "profile",
        "name",
        "new_name",
        "description",
        "targets",
        "container",
        "video_codec",
        "audio_codec",
        "rate_control",
        "bitrate_kbps",
        "max_bitrate_kbps",
        "quality",
        "preset",
        "bitstream_profile",
        "keyframe_interval_sec",
        "bframes",
        "width",
        "height",
        "scaling_mode",
        "scaling_filter",
        "fps_num",
        "fps_den",
        "fps_mode",
        "frame_timing",
        "audio_bitrate_kbps",
        "audio_sample_rate_hz",
        "audio_channels",
        "audio_bit_depth",
        "stream_protocol",
        "endpoint",
        "overwrite",
    ];
    const RENAME: &[&str] = &["action", "directory", "profile", "name", "new_name"];
    const DELETE: &[&str] = &["action", "directory", "profile", "name", "force"];
    const EXPORT: &[&str] = &["action", "directory", "profile", "name", "path", "overwrite"];
    const IMPORT: &[&str] = &[
        "action",
        "directory",
        "path",
        "name",
        "new_name",
        "profile",
        "overwrite",
    ];
    const VALIDATE: &[&str] = &[
        "action",
        "directory",
        "profile",
        "name",
        "target",
        "targets",
        "container",
        "video_codec",
        "audio_codec",
        "rate_control",
        "bitrate_kbps",
        "max_bitrate_kbps",
        "quality",
        "preset",
        "bitstream_profile",
        "keyframe_interval_sec",
        "bframes",
        "width",
        "height",
        "scaling_mode",
        "scaling_filter",
        "fps_num",
        "fps_den",
        "fps_mode",
        "frame_timing",
        "audio_bitrate_kbps",
        "audio_sample_rate_hz",
        "audio_channels",
        "audio_bit_depth",
        "stream_protocol",
        "endpoint",
    ];
    const APPLY_RECORD: &[&str] = &[
        "action",
        "directory",
        "profile",
        "name",
        "target",
        "stream_protocol",
        "endpoint",
        "source",
        "output",
        "overwrite",
        "workers",
        "resource_mode",
    ];
    Ok(match canonical {
        "list" => LIST,
        "show" => SHOW,
        "create" | "update" => PROFILE_EDIT,
        "duplicate" => DUPLICATE,
        "rename" => RENAME,
        "delete" => DELETE,
        "export" => EXPORT,
        "import" => IMPORT,
        "validate" => VALIDATE,
        "apply" | "record" => APPLY_RECORD,
        _ => unreachable!(),
    })
}

/// Validate a request map before dispatch.
pub fn validate_request_object(fields: &Map<String, Value>) -> R<()> {
    let action = match fields.get("action") {
        None => "list",
        Some(Value::String(s)) => normalize_action(s)?,
        Some(_) => return Err("The 'action' field must be text".into()),
    };
    let allowed = allowed_fields_for_action(action)?;
    for key in fields.keys() {
        if !FIELDS.contains(&key.as_str()) || !allowed.contains(&key.as_str()) {
            return Err(format!(
                "Unknown {OPERATION} field {key:?} for action {action:?}"
            ));
        }
    }
    Ok(())
}

/// Validate saved default overrides in `studio.json` under `custom_capture_profiles`.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (k, v) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&k.as_str()) {
            return Err(format!(
                "Unknown saved default field {k:?} for {OPERATION}"
            ));
        }
        match k.as_str() {
            "target" => {
                let s = v.as_str().ok_or("Default target must be text")?;
                ApplyTarget::parse(s)?;
            }
            "container" => {
                let s = v.as_str().ok_or("Default container must be text")?;
                RecordingContainer::parse(s)
                    .ok_or_else(|| format!("Unsupported default container {s:?}"))?;
            }
            "video_codec" => {
                let s = v.as_str().ok_or("Default video_codec must be text")?;
                RecordingVideoCodec::parse(s)?;
            }
            "audio_codec" => {
                let s = v.as_str().ok_or("Default audio_codec must be text")?;
                if !AUDIO_CODECS.contains(&s.trim().to_ascii_lowercase().as_str()) {
                    return Err(format!("Unsupported default audio_codec {s:?}"));
                }
            }
            "rate_control" => {
                let s = v.as_str().ok_or("Default rate_control must be text")?;
                if !RATE_CONTROLS.contains(&canonical_rate_control(s).as_str()) {
                    return Err(format!("Unsupported default rate_control {s:?}"));
                }
            }
            "scaling_filter" => {
                let s = v.as_str().ok_or("Default scaling_filter must be text")?;
                if !SCALING_FILTERS.contains(&s.trim().to_ascii_lowercase().as_str()) {
                    return Err(format!("Unsupported default scaling_filter {s:?}"));
                }
            }
            "scaling_mode" => {
                let s = v.as_str().ok_or("Default scaling_mode must be text")?;
                if !SCALING_MODES.contains(&s.trim().to_ascii_lowercase().as_str()) {
                    return Err(format!("Unsupported default scaling_mode {s:?}"));
                }
            }
            "resource_mode" => {
                let s = v.as_str().ok_or("Default resource_mode must be text")?;
                if !s.eq_ignore_ascii_case("auto") {
                    ResourceMode::parse(s).ok_or_else(|| {
                        format!("Unsupported default resource_mode {s:?}; expected auto, standard, performance, or yolo")
                    })?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn text_opt(map: &Map<String, Value>, key: &str) -> R<Option<String>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("Field {key:?} must be text")),
    }
}

fn bool_opt(map: &Map<String, Value>, key: &str) -> R<Option<bool>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("Field {key:?} must be a boolean")),
    }
}

fn u32_opt(map: &Map<String, Value>, key: &str) -> R<Option<u32>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let v = n
                .as_u64()
                .ok_or_else(|| format!("Field {key:?} must be a non-negative integer"))?;
            u32::try_from(v)
                .map(Some)
                .map_err(|_| format!("Field {key:?} exceeds 32-bit unsigned integer range"))
        }
        Some(Value::String(s)) if !s.trim().is_empty() => s
            .trim()
            .parse::<u32>()
            .map(Some)
            .map_err(|_| format!("Field {key:?} must be a non-negative integer, got {s:?}")),
        Some(_) => Err(format!("Field {key:?} must be a non-negative integer")),
    }
}

fn parse_targets_value(value: &Value) -> R<Vec<CaptureTarget>> {
    match value {
        Value::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                let s = item
                    .as_str()
                    .ok_or("Each entry in 'targets' must be text (basic, studio, or streaming)")?;
                out.push(CaptureTarget::parse(s)?);
            }
            Ok(out)
        }
        Value::String(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            if trimmed.eq_ignore_ascii_case("all") {
                return Ok(CaptureTarget::ALL.to_vec());
            }
            let mut out = Vec::new();
            for part in trimmed.split([',', '|', ' ']) {
                let tok = part.trim();
                if !tok.is_empty() {
                    out.push(CaptureTarget::parse(tok)?);
                }
            }
            Ok(out)
        }
        _ => Err("Field 'targets' must be a list or comma-separated text of basic, studio, streaming".into()),
    }
}

/// Apply request field overrides onto a `CaptureProfile`.
pub fn apply_field_overrides(profile: &mut CaptureProfile, map: &Map<String, Value>) -> R<()> {
    if let Some(desc) = text_opt(map, "description")? {
        profile.description = desc;
    }
    if let Some(v) = map.get("targets") {
        let targets = parse_targets_value(v)?;
        if !targets.is_empty() {
            profile.targets = targets;
        }
    }
    if let Some(c) = text_opt(map, "container")?.filter(|s| !s.trim().is_empty()) {
        profile.container = c;
    }
    if let Some(vc) = text_opt(map, "video_codec")?.filter(|s| !s.trim().is_empty()) {
        profile.video.codec = vc;
    }
    if let Some(rc) = text_opt(map, "rate_control")?.filter(|s| !s.trim().is_empty()) {
        profile.video.rate_control = rc;
    }
    if let Some(br) = u32_opt(map, "bitrate_kbps")? {
        profile.video.bitrate_kbps = br;
    }
    if let Some(mbr) = u32_opt(map, "max_bitrate_kbps")? {
        profile.video.max_bitrate_kbps = (mbr > 0).then_some(mbr);
    }
    if let Some(q) = u32_opt(map, "quality")? {
        if q > 51 {
            return Err(format!("Field 'quality' must be between 0 and 51, got {q}"));
        }
        profile.video.quality = q as u8;
    }
    if let Some(preset) = text_opt(map, "preset")?.filter(|s| !s.trim().is_empty()) {
        profile.video.preset = preset;
    }
    if let Some(bp) = text_opt(map, "bitstream_profile")?.filter(|s| !s.trim().is_empty()) {
        profile.video.bitstream_profile = bp;
    }
    if let Some(kf) = u32_opt(map, "keyframe_interval_sec")? {
        profile.video.keyframe_interval_sec = kf;
    }
    if let Some(bf) = u32_opt(map, "bframes")? {
        if bf > 8 {
            return Err(format!("Field 'bframes' must be between 0 and 8, got {bf}"));
        }
        profile.video.bframes = bf as u8;
    }
    if let Some(w) = u32_opt(map, "width")? {
        profile.video.width = w;
    }
    if let Some(h) = u32_opt(map, "height")? {
        profile.video.height = h;
    }
    if let Some(sm) = text_opt(map, "scaling_mode")?.filter(|s| !s.trim().is_empty()) {
        profile.video.scaling_mode = sm;
    }
    if let Some(sf) = text_opt(map, "scaling_filter")?.filter(|s| !s.trim().is_empty()) {
        profile.video.scaling_filter = sf;
    }
    if let Some(fn_v) = u32_opt(map, "fps_num")? {
        profile.video.fps_num = fn_v;
    }
    if let Some(fd_v) = u32_opt(map, "fps_den")? {
        profile.video.fps_den = fd_v;
    }
    if let Some(fm) = text_opt(map, "fps_mode")?.filter(|s| !s.trim().is_empty()) {
        profile.video.fps_mode = fm;
    }
    if let Some(ft) = text_opt(map, "frame_timing")?.filter(|s| !s.trim().is_empty()) {
        profile.video.frame_timing = ft;
    }
    if let Some(ac) = text_opt(map, "audio_codec")?.filter(|s| !s.trim().is_empty()) {
        profile.audio.codec = ac;
    }
    if let Some(abr) = u32_opt(map, "audio_bitrate_kbps")? {
        profile.audio.bitrate_kbps = abr;
    }
    if let Some(sr) = u32_opt(map, "audio_sample_rate_hz")? {
        profile.audio.sample_rate_hz = sr;
    }
    if let Some(v) = map.get("audio_channels") {
        match v {
            Value::Null => {}
            Value::Number(n) => {
                let ch = n
                    .as_u64()
                    .and_then(|u| u32::try_from(u).ok())
                    .ok_or("Field 'audio_channels' must be a valid channel count or layout")?;
                let layout = layout_for_channel_count(ch).ok_or_else(|| {
                    format!("Unsupported audio_channels count {ch}; expected 1, 2, 3, 4, 6, or 8")
                })?;
                profile.audio.channels = ch;
                profile.audio.channel_layout = layout.to_owned();
            }
            Value::String(s) if !s.trim().is_empty() => {
                let (ch, layout) = parse_audio_channels_text(s).ok_or_else(|| {
                    format!(
                        "Unsupported audio_channels {s:?}; expected one of {} or 1, 2, 3, 4, 6, 8",
                        AUDIO_CHANNEL_LAYOUTS.join(", ")
                    )
                })?;
                profile.audio.channels = ch;
                profile.audio.channel_layout = layout.to_owned();
            }
            Value::String(_) => {}
            _ => return Err("Field 'audio_channels' must be a channel layout or integer".into()),
        }
    }
    if let Some(bd) = u32_opt(map, "audio_bit_depth")? {
        if !matches!(bd, 16 | 24) {
            return Err(format!("Field 'audio_bit_depth' must be 16 or 24, got {bd}"));
        }
        profile.audio.bit_depth = bd as u16;
    }
    if let Some(proto) = text_opt(map, "stream_protocol")?.filter(|s| !s.trim().is_empty()) {
        profile.streaming.protocol = proto;
    }
    if let Some(ep) = text_opt(map, "endpoint")? {
        profile.streaming.endpoint = ep;
    }
    Ok(())
}

fn select_profile_name(map: &Map<String, Value>) -> R<String> {
    let p = text_opt(map, "profile")?.filter(|s| !s.trim().is_empty());
    let n = text_opt(map, "name")?.filter(|s| !s.trim().is_empty());
    match (p, n) {
        (Some(a), Some(b)) if a.trim() != b.trim() => {
            Err("Provide matching 'profile' and 'name' or set only one selector".into())
        }
        (Some(a), _) => Ok(a.trim().to_owned()),
        (None, Some(b)) => Ok(b.trim().to_owned()),
        (None, None) => Err("A capture profile name is required: set 'profile' or 'name'".into()),
    }
}

fn profile_json(profile: &CaptureProfile) -> Value {
    json!({
        "format": profile.format,
        "name": profile.name,
        "description": profile.description,
        "built_in": false,
        "targets": profile.targets.iter().map(|t| t.key()).collect::<Vec<_>>(),
        "container": profile.container,
        "video": profile.video,
        "audio": profile.audio,
        "streaming": profile.streaming,
        "fps_text": profile.fps_text(),
        "fps": profile.fps_f64(),
        "compatibility": profile.compatibility_matrix(),
    })
}

/// Execute the `custom_capture_profiles` operation from CLI, RPC, or GUI.
pub fn operation(request: &Value) -> R<Value> {
    let map = request
        .as_object()
        .ok_or_else(|| format!("The {OPERATION} request must be a JSON object"))?;
    validate_request_object(map)?;

    let action = match map.get("action") {
        None => "list",
        Some(Value::String(s)) => normalize_action(s)?,
        Some(_) => return Err("Field 'action' must be text".into()),
    };

    let dir = match text_opt(map, "directory")?.filter(|s| !s.trim().is_empty()) {
        Some(raw) => PathBuf::from(raw.trim()),
        None => {
            let configured = crate::engine_cli::runtime_settings()
                .ok()
                .and_then(|reg| reg.get_text("custom_capture_profiles.directory").ok())
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty());
            configured.map(PathBuf::from).unwrap_or_else(default_directory)
        }
    };
    let overwrite = bool_opt(map, "overwrite")?.unwrap_or(false);

    match action {
        "list" => {
            let profiles = list_profiles(&dir)?;
            let reg = crate::engine_cli::runtime_settings().ok();
            let active = |key: &str| -> Value {
                reg.as_ref()
                    .and_then(|r| r.get_text(key).ok())
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .map(Value::String)
                    .unwrap_or(Value::Null)
            };
            let builtins = builtin_delivery_profiles_json();
            Ok(json!({
                "action": "list",
                "directory": dir.display().to_string(),
                "profiles": profiles.iter().map(profile_json).collect::<Vec<_>>(),
                "count": profiles.len(),
                "delivery_profiles": builtins,
                "delivery_profiles_count": builtins.len(),
                "active_profiles": {
                    "active": active("capture.active_profile"),
                    "basic": active("capture.basic_profile"),
                    "studio": active("capture.studio_profile"),
                    "streaming": active("capture.stream_profile"),
                }
            }))
        }
        "show" => {
            let name = select_profile_name(map)?;
            if let Ok((profile, path)) = find_profile(&dir, &name) {
                Ok(json!({
                    "action": "show",
                    "name": profile.name,
                    "path": path.display().to_string(),
                    "profile": profile_json(&profile),
                }))
            } else if is_builtin_delivery_profile(&name) {
                let lower = name.to_ascii_lowercase();
                let found = builtin_delivery_profiles_json()
                    .into_iter()
                    .find(|v| {
                        v["id"].as_str().is_some_and(|s| s.eq_ignore_ascii_case(&lower))
                            || v["label"]
                                .as_str()
                                .is_some_and(|s| s.eq_ignore_ascii_case(&lower))
                    })
                    .ok_or_else(|| format!("Built-in delivery profile {name:?} was not found"))?;
                Ok(json!({
                    "action": "show",
                    "name": found["id"],
                    "built_in": true,
                    "profile": found,
                }))
            } else {
                Err(format!("Capture profile {name:?} was not found"))
            }
        }
        "create" => {
            let name = select_profile_name(map)?;
            let mut profile =
                if let Some(builtin_id) = text_opt(map, "from_builtin")?.filter(|s| !s.trim().is_empty())
                {
                    seed_from_builtin(&builtin_id, &name)?
                } else {
                    CaptureProfile::new(&name)
                };
            apply_field_overrides(&mut profile, map)?;
            profile.normalize();
            profile.validate()?;
            let path = create_profile(&dir, &profile, overwrite)?;
            Ok(json!({
                "action": "create",
                "name": profile.name,
                "path": path.display().to_string(),
                "directory": dir.display().to_string(),
                "profile": profile_json(&profile),
            }))
        }
        "update" => {
            let name = select_profile_name(map)?;
            if is_builtin_delivery_profile(&name) {
                return Err(format!(
                    "Built-in delivery profile {name:?} is read-only; duplicate it to a custom profile name to customize it"
                ));
            }
            let (mut profile, _) = find_profile(&dir, &name)?;
            apply_field_overrides(&mut profile, map)?;
            profile.normalize();
            profile.validate()?;
            let path = update_profile(&dir, &profile)?;
            Ok(json!({
                "action": "update",
                "name": profile.name,
                "path": path.display().to_string(),
                "profile": profile_json(&profile),
            }))
        }
        "duplicate" => {
            let from = text_opt(map, "profile")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("Source profile selector 'profile' is required for duplicate")?;
            let new_name = text_opt(map, "new_name")?
                .or(text_opt(map, "name")?)
                .filter(|s| !s.trim().is_empty())
                .ok_or("Destination name 'new_name' (or 'name') is required for duplicate")?;
            let (profile, path) = duplicate_profile(&dir, &from, &new_name, Some(map), overwrite)?;
            Ok(json!({
                "action": "duplicate",
                "source": from,
                "name": profile.name,
                "path": path.display().to_string(),
                "profile": profile_json(&profile),
            }))
        }
        "rename" => {
            let from = text_opt(map, "profile")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("Existing profile selector 'profile' is required for rename")?;
            let to = text_opt(map, "new_name")?
                .or(text_opt(map, "name")?)
                .filter(|s| !s.trim().is_empty())
                .ok_or("New profile name 'new_name' (or 'name') is required for rename")?;
            let (profile, path) = rename_profile(&dir, &from, &to)?;
            // Update active profile settings if the renamed profile was active.
            if let Ok(mut reg) = crate::engine_cli::runtime_settings() {
                let mut changed = false;
                for key in [
                    "capture.active_profile",
                    "capture.basic_profile",
                    "capture.studio_profile",
                    "capture.stream_profile",
                ] {
                    if reg
                        .get_text(key)
                        .is_ok_and(|cur| cur.eq_ignore_ascii_case(&from))
                    {
                        let _ = reg.set_user(key, SettingValue::Text(profile.name.clone()));
                        changed = true;
                    }
                }
                if changed {
                    crate::engine_cli::save_runtime_settings(&reg)?;
                }
            }
            Ok(json!({
                "action": "rename",
                "from": from,
                "name": profile.name,
                "path": path.display().to_string(),
                "profile": profile_json(&profile),
            }))
        }
        "delete" => {
            let name = select_profile_name(map)?;
            let force = bool_opt(map, "force")?.unwrap_or(false);
            let mut active_owned: Vec<String> = Vec::new();
            if let Ok(reg) = crate::engine_cli::runtime_settings() {
                for key in [
                    "capture.active_profile",
                    "capture.basic_profile",
                    "capture.studio_profile",
                    "capture.stream_profile",
                ] {
                    if let Ok(cur) = reg.get_text(key) {
                        let trimmed = cur.trim();
                        if !trimmed.is_empty() {
                            active_owned.push(trimmed.to_owned());
                        }
                    }
                }
            }
            let active_refs: Vec<&str> = active_owned.iter().map(String::as_str).collect();
            let (original, archived) = delete_profile(&dir, &name, &active_refs, force)?;
            if force {
                if let Ok(mut reg) = crate::engine_cli::runtime_settings() {
                    let mut changed = false;
                    for key in [
                        "capture.active_profile",
                        "capture.basic_profile",
                        "capture.studio_profile",
                        "capture.stream_profile",
                    ] {
                        if reg
                            .get_text(key)
                            .is_ok_and(|cur| cur.eq_ignore_ascii_case(&name))
                        {
                            let _ = reg.set_user(key, SettingValue::Text(String::new()));
                            changed = true;
                        }
                    }
                    if changed {
                        crate::engine_cli::save_runtime_settings(&reg)?;
                    }
                }
            }
            Ok(json!({
                "action": "delete",
                "name": name,
                "path": original.display().to_string(),
                "archived": archived.display().to_string(),
                "removed": true,
            }))
        }
        "export" => {
            let name = select_profile_name(map)?;
            let raw_path = text_opt(map, "path")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("Destination 'path' is required for export")?;
            let (profile, _) = find_profile(&dir, &name)?;
            let receipt = export_profile(&profile, Path::new(&raw_path), &dir, overwrite)?;
            Ok(json!({
                "action": "export",
                "name": receipt.name,
                "path": receipt.path,
                "format": receipt.format,
                "bytes": receipt.bytes,
                "sha256": receipt.sha256,
            }))
        }
        "import" => {
            let raw_path = text_opt(map, "path")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("Source 'path' is required for import")?;
            let rename_to = text_opt(map, "new_name")?
                .or(text_opt(map, "name")?)
                .or(text_opt(map, "profile")?)
                .filter(|s| !s.trim().is_empty());
            let (profile, saved) =
                import_profile(&dir, Path::new(&raw_path), rename_to.as_deref(), overwrite)?;
            Ok(json!({
                "action": "import",
                "name": profile.name,
                "path": raw_path,
                "saved": saved.display().to_string(),
                "profile": profile_json(&profile),
            }))
        }
        "validate" => {
            let mut profile = if let Ok(name) = select_profile_name(map) {
                let (loaded, _) = find_profile(&dir, &name)?;
                loaded
            } else {
                CaptureProfile::new("inline-validation")
            };
            apply_field_overrides(&mut profile, map)?;
            profile.normalize();
            profile.validate()?;
            let target_opt = text_opt(map, "target")?.filter(|s| !s.trim().is_empty());
            let proto_override =
                text_opt(map, "stream_protocol")?.filter(|s| !s.trim().is_empty());
            let endpoint_override = text_opt(map, "endpoint")?.filter(|s| !s.trim().is_empty());
            if let Some(target_str) = target_opt {
                let apply_target = ApplyTarget::parse(&target_str)?;
                let mut results = Vec::new();
                for one in apply_target.targets() {
                    let compat = profile.validate_for_target(
                        one,
                        proto_override.as_deref(),
                        endpoint_override.as_deref(),
                    )?;
                    results.push(compat);
                }
                Ok(json!({
                    "action": "validate",
                    "valid": true,
                    "target": apply_target.key(),
                    "results": results,
                    "profile": profile_json(&profile),
                }))
            } else {
                Ok(json!({
                    "action": "validate",
                    "valid": true,
                    "profile": profile_json(&profile),
                }))
            }
        }
        "apply" => {
            let name = select_profile_name(map)?;
            let (profile, path) = find_profile(&dir, &name)?;
            let target_str = text_opt(map, "target")?
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    crate::engine_cli::runtime_settings()
                        .ok()
                        .and_then(|r| r.get_text("custom_capture_profiles.default_target").ok())
                })
                .unwrap_or_else(|| "studio".to_owned());
            let apply_target = ApplyTarget::parse(&target_str)?;
            let proto_override =
                text_opt(map, "stream_protocol")?.filter(|s| !s.trim().is_empty());
            let endpoint_override = text_opt(map, "endpoint")?.filter(|s| !s.trim().is_empty());

            // Validate optional real-media execution parameters BEFORE mutating or saving settings.
            let source_opt = text_opt(map, "source")?.filter(|s| !s.trim().is_empty());
            let output_opt = text_opt(map, "output")?.filter(|s| !s.trim().is_empty());
            let media_exec = match (source_opt, output_opt) {
                (Some(src), Some(dst)) => {
                    let workers = u32_opt(map, "workers")?.map(|w| w as usize);
                    let rmode = text_opt(map, "resource_mode")?.unwrap_or_else(|| "auto".to_owned());
                    let _ = resolve_worker_count(workers, &rmode)?;
                    Some((src, dst, workers, rmode))
                }
                (Some(_), None) | (None, Some(_)) => {
                    return Err("Provide both 'source' and 'output' together to execute real media recording during apply".into());
                }
                (None, None) => None,
            };

            // Validate & apply cleanly into cloned SettingsRegistry and EngineSettings before saving either.
            let prev_reg = crate::engine_cli::runtime_settings()?;
            let mut next_reg = prev_reg.clone();
            let updates = apply_profile_to_registry(
                &profile,
                apply_target,
                proto_override.as_deref(),
                endpoint_override.as_deref(),
                &mut next_reg,
            )?;
            let mut next_engine = EngineSettings::load();
            apply_profile_to_engine_settings(
                &profile,
                apply_target,
                proto_override.as_deref(),
                endpoint_override.as_deref(),
                &mut next_engine,
            )?;

            let snapshot = SettingsRollbackSnapshot::capture(&prev_reg);
            crate::engine_cli::save_runtime_settings(&next_reg)?;
            if let Err(err) = next_engine.save() {
                snapshot.rollback();
                return Err(err);
            }

            // Optional real-media execution when source + output are supplied; roll back persisted
            // settings on any execution failure so failed applies never leave mutated state behind.
            let execution = match media_exec {
                Some((src, dst, workers, rmode)) => {
                    let exec_target = match apply_target {
                        ApplyTarget::One(t) => t,
                        ApplyTarget::All => CaptureTarget::Studio,
                    };
                    match execute_profile_on_media(
                        &profile,
                        exec_target,
                        proto_override.as_deref(),
                        endpoint_override.as_deref(),
                        Path::new(&src),
                        Path::new(&dst),
                        overwrite,
                        workers,
                        &rmode,
                    ) {
                        Ok(res) => Some(res),
                        Err(err) => {
                            snapshot.rollback();
                            return Err(err);
                        }
                    }
                }
                None => None,
            };

            let applied_map: Map<String, Value> = updates
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v.to_json()))
                .collect();
            Ok(json!({
                "action": "apply",
                "profile": profile.name,
                "path": path.display().to_string(),
                "target": apply_target.key(),
                "applied_targets": apply_target.targets().iter().map(|t| t.key()).collect::<Vec<_>>(),
                "applied_settings": Value::Object(applied_map),
                "execution": execution,
            }))
        }
        "record" => {
            let name = select_profile_name(map)?;
            let (profile, _) = find_profile(&dir, &name)?;
            let target_str = text_opt(map, "target")?
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "studio".to_owned());
            let target = CaptureTarget::parse(&target_str)?;
            let proto_override =
                text_opt(map, "stream_protocol")?.filter(|s| !s.trim().is_empty());
            let endpoint_override = text_opt(map, "endpoint")?.filter(|s| !s.trim().is_empty());
            let src = text_opt(map, "source")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("Field 'source' is required for record")?;
            let dst = text_opt(map, "output")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("Field 'output' is required for record")?;
            let workers = u32_opt(map, "workers")?.map(|w| w as usize);
            let rmode = text_opt(map, "resource_mode")?.unwrap_or_else(|| "auto".to_owned());
            let mut result = execute_profile_on_media(
                &profile,
                target,
                proto_override.as_deref(),
                endpoint_override.as_deref(),
                Path::new(&src),
                Path::new(&dst),
                overwrite,
                workers,
                &rmode,
            )?;
            if let Some(obj) = result.as_object_mut() {
                obj.insert("action".to_owned(), json!("record"));
            }
            Ok(result)
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "custom-capture-profiles-unit-{tag}-{}-{}",
            std::process::id(),
            ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn lifecycle_create_duplicate_rename_export_import_delete_preserves_builtins() {
        let root = temp_store("lifecycle");
        let store = root.join("profiles");
        let external = root.join("exports").join("master.json");

        // Built-in delivery profiles are preserved and protected from collision.
        assert!(is_builtin_delivery_profile("archival-master"));
        assert!(is_builtin_delivery_profile("living-room-1080p"));
        assert!(is_builtin_delivery_profile("web-streaming"));
        let bad_builtin = CaptureProfile::new("archival-master");
        assert!(create_profile(&store, &bad_builtin, false).is_err());

        // Seed a custom profile from a built-in delivery profile without mutating built-ins.
        let mut seeded = seed_from_builtin("living-room-1080p", "Broadcast-1080p").unwrap();
        seeded.video.fps_num = 60_000;
        seeded.video.fps_den = 1_001;
        seeded.audio.channels = 6;
        seeded.audio.channel_layout = "surround_5_1".to_owned();
        seeded.audio.bitrate_kbps = 384;
        create_profile(&store, &seeded, false).unwrap();

        let listed = list_profiles(&store).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "Broadcast-1080p");
        assert_eq!(listed[0].video.fps_num, 60_000);
        assert_eq!(listed[0].video.fps_den, 1_001);
        assert_eq!(listed[0].audio.channels, 6);

        // Duplicate with overrides.
        let mut overrides = Map::new();
        overrides.insert("container".into(), json!("mkv"));
        overrides.insert("video_codec".into(), json!("ffv1"));
        overrides.insert("audio_codec".into(), json!("flac"));
        overrides.insert("targets".into(), json!(["studio"]));
        let (dup, _) = duplicate_profile(
            &store,
            "Broadcast-1080p",
            "Studio-Archival",
            Some(&overrides),
            false,
        )
        .unwrap();
        assert_eq!(dup.container, "mkv");
        assert_eq!(dup.video.codec, "ffv1");
        assert_eq!(dup.audio.codec, "flac");

        // Rename.
        let (renamed, _) = rename_profile(&store, "Studio-Archival", "Studio-Lossless").unwrap();
        assert_eq!(renamed.name, "Studio-Lossless");
        assert!(find_profile(&store, "Studio-Archival").is_err());

        // Export and verify zero digital trail and round-trip import.
        let receipt = export_profile(&renamed, &external, &store, false).unwrap();
        assert!(receipt.bytes > 0);
        let exported_text = fs::read_to_string(&external).unwrap();
        assert!(exported_text.contains(FORMAT_MARKER));
        assert!(!exported_text.contains("created_by"));
        assert!(!exported_text.contains("hostname"));
        // Refuses silent overwrite on export.
        assert!(export_profile(&renamed, &external, &store, false).is_err());

        let (imported, _) =
            import_profile(&store, &external, Some("Imported-Lossless"), false).unwrap();
        assert_eq!(imported.name, "Imported-Lossless");
        assert_eq!(imported.video.codec, "ffv1");
        assert_eq!(imported.audio.codec, "flac");

        // Delete refuses active profile unless forced, and archives non-destructively.
        assert!(delete_profile(&store, "Imported-Lossless", &["Imported-Lossless"], false).is_err());
        let (_orig, archived) = delete_profile(&store, "Imported-Lossless", &[], false).unwrap();
        assert!(archived.is_file());
        assert!(find_profile(&store, "Imported-Lossless").is_err());

        // Built-in delivery profiles cannot be renamed or deleted.
        assert!(rename_profile(&store, "archival-master", "other").is_err());
        assert!(delete_profile(&store, "archival-master", &[], true).is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn target_compatibility_rejects_incompatible_combinations_with_scoped_errors() {
        // 1. Container + video codec mismatch.
        let mut vp8_mp4 = CaptureProfile::new("Bad-VP8-MP4");
        vp8_mp4.container = "mp4".to_owned();
        vp8_mp4.video.codec = "vp8".to_owned();
        assert!(vp8_mp4.validate().is_err());

        // 2. Container + audio codec mismatch (AAC in WebM, FLAC in FLV).
        let mut aac_webm = CaptureProfile::new("Bad-AAC-WebM");
        aac_webm.container = "webm".to_owned();
        aac_webm.video.codec = "vp8".to_owned();
        aac_webm.audio.codec = "aac".to_owned();
        assert!(aac_webm.validate().is_err());

        let mut flac_flv = CaptureProfile::new("Bad-FLAC-FLV");
        flac_flv.container = "flv".to_owned();
        flac_flv.video.codec = "h264".to_owned();
        flac_flv.audio.codec = "flac".to_owned();
        assert!(flac_flv.validate().is_err());

        // 3. Valid studio FFV1/FLAC/MKV profile is accepted for studio, rejected for basic & streaming.
        let mut archival = CaptureProfile::new("Studio-FFV1");
        archival.container = "mkv".to_owned();
        archival.video.codec = "ffv1".to_owned();
        archival.audio.codec = "flac".to_owned();
        archival.validate().unwrap();
        assert!(archival
            .validate_for_target(CaptureTarget::Studio, None, None)
            .is_ok());
        assert!(archival
            .validate_for_target(CaptureTarget::Basic, None, None)
            .is_err());
        assert!(archival
            .validate_for_target(CaptureTarget::Streaming, Some("rtmps"), None)
            .is_err());

        // 4. Streaming rejects vbr_2pass and lossless, and RTMP rejects 5.1 surround / AC-3.
        let mut stream_ok = CaptureProfile::new("Live-1080p60");
        stream_ok.container = "mp4".to_owned();
        stream_ok.video.codec = "h264".to_owned();
        stream_ok.video.rate_control = "cbr".to_owned();
        stream_ok.video.bitrate_kbps = 6_000;
        stream_ok.video.fps_num = 60_000;
        stream_ok.video.fps_den = 1_001;
        stream_ok.audio.codec = "aac".to_owned();
        stream_ok.audio.channels = 2;
        stream_ok.audio.channel_layout = "stereo".to_owned();
        assert!(stream_ok
            .validate_for_target(CaptureTarget::Basic, None, None)
            .is_ok());
        assert!(stream_ok
            .validate_for_target(CaptureTarget::Studio, None, None)
            .is_ok());
        assert!(stream_ok
            .validate_for_target(CaptureTarget::Streaming, Some("rtmps"), None)
            .is_ok());

        let mut two_pass = stream_ok.clone();
        two_pass.video.rate_control = "vbr_2pass".to_owned();
        assert!(two_pass
            .validate_for_target(CaptureTarget::Studio, None, None)
            .is_ok());
        assert!(two_pass
            .validate_for_target(CaptureTarget::Basic, None, None)
            .is_err());
        assert!(two_pass
            .validate_for_target(CaptureTarget::Streaming, Some("rtmps"), None)
            .is_err());

        // 5. Failed apply leaves SettingsRegistry completely untouched.
        let mut reg = SettingsRegistry::new();
        let before = reg.get_text("output.video_encoder").unwrap();
        assert!(apply_profile_to_registry(
            &archival,
            ApplyTarget::One(CaptureTarget::Streaming),
            Some("rtmps"),
            None,
            &mut reg
        )
        .is_err());
        assert_eq!(reg.get_text("output.video_encoder").unwrap(), before);
        assert_eq!(reg.get_text("capture.stream_profile").unwrap(), "");
    }

    #[test]
    fn overwrite_malformed_source_preserves_preexisting_output_and_cleans_staging() {
        let root = temp_store("atomic-overwrite");
        let corrupt_src = root.join("corrupt.mp4");
        let existing_out = root.join("existing.mp4");
        let sentinel = b"PREEXISTING-SENTINEL-OUTPUT-CONTENT";
        fs::write(&corrupt_src, b"not-a-valid-mp4-stream").unwrap();
        fs::write(&existing_out, sentinel).unwrap();

        let profile = CaptureProfile::new("Atomic-Overwrite-Test");
        let err = execute_profile_on_media(
            &profile,
            CaptureTarget::Studio,
            None,
            None,
            &corrupt_src,
            &existing_out,
            true,
            None,
            "auto",
        )
        .expect_err("malformed source must fail");
        assert!(!err.is_empty());
        assert!(
            existing_out.is_file(),
            "existing output must remain on disk after failed overwrite"
        );
        assert_eq!(
            fs::read(&existing_out).unwrap(),
            sentinel,
            "existing output bytes must remain untouched after failed overwrite"
        );
        for entry in fs::read_dir(&root).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".tmp."),
                "leftover staging file found after failed overwrite: {name}"
            );
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn apply_persists_scaling_mode_and_rolls_back_on_failure() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("custom-capture-profiles-rollback");
        let store = data.path.join("profiles");

        // 1. Apply baseline profile with scaling_mode = "fit".
        let mut baseline = CaptureProfile::new("Baseline-Fit");
        baseline.video.width = 1280;
        baseline.video.height = 720;
        baseline.video.scaling_mode = "fit".to_owned();
        baseline.video.scaling_filter = "bicubic".to_owned();
        create_profile(&store, &baseline, false).unwrap();

        let applied_base = operation(&json!({
            "action": "apply",
            "directory": store.to_string_lossy(),
            "profile": "Baseline-Fit",
            "target": "all"
        }))
        .unwrap();
        assert_eq!(applied_base["applied_settings"]["video.scaling_mode"], "fit");
        let reg_after_base = crate::engine_cli::runtime_settings().unwrap();
        assert_eq!(reg_after_base.get_text("video.scaling_mode").unwrap(), "fit");
        assert_eq!(
            reg_after_base.get_text("capture.studio_profile").unwrap(),
            "Baseline-Fit"
        );
        let engine_after_base = EngineSettings::load();
        assert_eq!(engine_after_base.basic.scaling_mode, "fit");
        assert_eq!(engine_after_base.studio.scaling_mode, "fit");

        // 2. Create candidate profile with scaling_mode = "upscale".
        let mut candidate = CaptureProfile::new("Candidate-Upscale");
        candidate.video.width = 1920;
        candidate.video.height = 1080;
        candidate.video.scaling_mode = "upscale".to_owned();
        candidate.video.scaling_filter = "lanczos".to_owned();
        create_profile(&store, &candidate, false).unwrap();

        // 3. Mismatched source-only or output-only apply fails BEFORE saving settings.
        let src_only_err = operation(&json!({
            "action": "apply",
            "directory": store.to_string_lossy(),
            "profile": "Candidate-Upscale",
            "target": "studio",
            "source": data.path.join("missing.mp4").to_string_lossy()
        }))
        .expect_err("source without output must fail");
        assert!(src_only_err.contains("source") && src_only_err.contains("output"));

        let out_only_err = operation(&json!({
            "action": "apply",
            "directory": store.to_string_lossy(),
            "profile": "Candidate-Upscale",
            "target": "studio",
            "output": data.path.join("unused.mp4").to_string_lossy()
        }))
        .expect_err("output without source must fail");
        assert!(out_only_err.contains("source") && out_only_err.contains("output"));

        let reg_check = crate::engine_cli::runtime_settings().unwrap();
        assert_eq!(
            reg_check.get_text("capture.studio_profile").unwrap(),
            "Baseline-Fit"
        );
        assert_eq!(reg_check.get_text("video.scaling_mode").unwrap(), "fit");
        assert_eq!(EngineSettings::load().studio.scaling_mode, "fit");

        // 4. Apply with bad source + existing sentinel output + overwrite=true rolls back settings AND preserves sentinel output.
        let corrupt = data.path.join("bad.mp4");
        let sentinel_out = data.path.join("sentinel.mp4");
        let sentinel_bytes = b"KEEP-ME-ON-APPLY-FAILURE";
        fs::write(&corrupt, b"invalid-mp4").unwrap();
        fs::write(&sentinel_out, sentinel_bytes).unwrap();

        let exec_err = operation(&json!({
            "action": "apply",
            "directory": store.to_string_lossy(),
            "profile": "Candidate-Upscale",
            "target": "all",
            "source": corrupt.to_string_lossy(),
            "output": sentinel_out.to_string_lossy(),
            "overwrite": true
        }))
        .expect_err("apply with corrupt media source must fail");
        assert!(
            exec_err.to_ascii_lowercase().contains("mp4"),
            "expected media decode error triggering rollback, got: {exec_err}"
        );

        let reg_rolled_back = crate::engine_cli::runtime_settings().unwrap();
        assert_eq!(
            reg_rolled_back.get_text("capture.studio_profile").unwrap(),
            "Baseline-Fit"
        );
        assert_eq!(
            reg_rolled_back.get_text("video.scaling_mode").unwrap(),
            "fit"
        );
        let engine_rolled_back = EngineSettings::load();
        assert_eq!(engine_rolled_back.basic.scaling_mode, "fit");
        assert_eq!(engine_rolled_back.studio.scaling_mode, "fit");
        assert_eq!(
            fs::read(&sentinel_out).unwrap(),
            sentinel_bytes,
            "failed apply overwrite must preserve existing output bytes"
        );

        // 5. Applying Candidate-Upscale (1080p) without media succeeds and persists both video.scaling_mode and cap.basic.upscale.
        let ok_upscale = operation(&json!({
            "action": "apply",
            "directory": store.to_string_lossy(),
            "profile": "Candidate-Upscale",
            "target": "all"
        }))
        .unwrap();
        assert_eq!(ok_upscale["applied_settings"]["video.scaling_mode"], "upscale");
        assert_eq!(ok_upscale["applied_settings"]["cap.basic.upscale"], "1080");
        let reg_upscale = crate::engine_cli::runtime_settings().unwrap();
        assert_eq!(reg_upscale.get_text("video.scaling_mode").unwrap(), "upscale");
        assert_eq!(reg_upscale.get_text("cap.basic.upscale").unwrap(), "1080");
        let engine_upscale = EngineSettings::load();
        assert_eq!(engine_upscale.basic.scaling_mode, "upscale");
        assert_eq!(engine_upscale.basic.upscale_target, Some(1080));
        assert_eq!(engine_upscale.studio.scaling_mode, "upscale");
        assert_eq!(engine_upscale.studio.upscale_target, Some(1080));
    }

    #[test]
    fn operation_constants_fields_and_target_labels_are_consistent() {
        assert_eq!(OPERATION, "custom_capture_profiles");
        for action in ALL_ACTIONS {
            let allowed = allowed_fields_for_action(action).unwrap();
            for field in allowed {
                assert!(
                    FIELDS.contains(field),
                    "field {field:?} for action {action:?} must be listed in FIELDS"
                );
            }
        }
        for field in SAVED_DEFAULT_FIELDS {
            assert!(
                FIELDS.contains(field),
                "saved default field {field:?} must be listed in FIELDS"
            );
        }
        let profile = CaptureProfile::new("Label-Check");
        let matrix = profile.compatibility_matrix();
        for target in CaptureTarget::ALL {
            assert_eq!(
                matrix[target.key()]["label"].as_str(),
                Some(target.label())
            );
        }
    }
}
