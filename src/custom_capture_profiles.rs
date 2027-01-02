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
//!
//! Quality, B-frame, dimension, sample-rate, channel, and profile-name limits
//! follow the published codec and container standards rather than artificial
//! ceilings:
//! - `video.quality`: validated against each codec's own quantizer range
//!   (ITU-T H.264 clause 7.4.1 and ITU-T H.265 clause 8.6 define Qp as 0..51
//!   for 8-bit and extend it by QpBdOffset = 6 * (BitDepth - 8) above 8-bit;
//!   AV1 uses the spec's 8-bit `base_q_idx` quantization index 0..255; the VP8
//!   path consumes H.264-style QP 0..51 mapped to the 7-bit VP8 q-index
//!   0..127; MJPEG derives ITU-T T.81 tables from QP 0..51; ProRes, DNxHR, and
//!   FFV1 are variant-based mezzanine codecs with no QP quantizer, so no
//!   ceiling applies to them).
//! - `video.bframes`: no codec standard in this set defines a B-frame count
//!   limit, so `bframes` is bounded only by its `u8` storage type (0..=255)
//!   across profile validation, registry persistence, and Basic/Studio capture.
//! - `video.width` / `video.height`: when non-zero, must be even (YUV 4:2:0
//!   2x2 chroma subsampling) and >= 16 pixels (one 16x16 luma macroblock per
//!   ITU-T H.264 clause 6.2 / 7.4.2.1.1).
//! - `audio.sample_rate_hz`: must be positive; AAC-LC enforces >= 8000 Hz per
//!   ISO/IEC 14496-3 Table 1.18 (Sampling Frequency Index 0x0..=0xB: 96000..=
//!   8000 Hz); AC-3 enforces 32000, 44100, or 48000 Hz per ATSC A/52 (ETSI
//!   TS 102 366) Table 4.1 (`fscod`); PCM, FLAC, and Vorbis accept any
//!   positive rate.
//! - `audio.channels`: FLV/RTMP/RTMPS audio tags carry at most 2 channels per
//!   Adobe FLV Specification v10.1 Annex E.4.2.1 (1-bit `SoundType`: mono/stereo);
//!   AC-3 carries at most 6 channels (5.1) per ATSC A/52 (ETSI TS 102 366)
//!   clause 4.3.2 (`acmod` + `lfeon`); WHIP carries up to 2 channels over the
//!   product's stereo WebRTC audio path.
//! - `audio.bit_depth`: 16-bit or 24-bit integer PCM (`sowt`/`in24` in
//!   ISO BMFF / QuickTime and `A_PCM/INT/*` in Matroska).
//! - Profile names carry no length cap.
//! - Variable frame rate (`frame_timing: "vfr"`) preserves actual source
//!   presentation timestamps and frame durations end-to-end across MP4, MKV,
//!   and FLV sources into both local container recordings and live streaming.

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

use disc_library::audio_codecs::{flac as flac_codec, ogg as ogg_codec, opus as opus_codec};
use disc_os_ffi::{
    encode_settings::{EncodeAudioCodec, EncodeRateControl, EncodeVideoCodec},
    h264_annexb::LiveVideoCodec,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, RecordingAudioCodec, RecordingContainer,
    RecordingVideoCodec,
};
use crate::delivery_presets::{
    self, AudioSpec as DeliveryAudioSpec, DeliveryPreset, DeliveryTarget,
    FrameRate as DeliveryFrameRate, PresetCatalog as DeliveryPresetCatalog,
    VideoSpec as DeliveryVideoSpec,
};
use crate::delivery_profiles::PlaybackProfile;
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    aac_lc, ac3,
    av1::RealAv1Encoder,
    color,
    compute::{parallel_map_admitted, ComputeTopology},
    ffv1,
    h264::{
        AnnexBH264StreamDecoder, BaselineH264Decoder, H264EncoderConfig, RateControlMode,
        RealH264Encoder,
    },
    mkv, mp4,
    types::{ExecReceipt, MemoryPolicy},
    vp8,
};
use crate::memory_budget::ResourceMode;
use crate::screen_capture::{
    config::{AudioTrackChoice, EngineSettings},
    frame::Frame,
    studio::{
        encoder::{Packet, PacketKind, PacketSink},
        plan_scale_geometry, scale_bgra_frame_with_plan,
        stream::{
            Endpoint, RistStreamSink, RtmpAudioMode, RtmpStreamMetadata, RtmpStreamSink,
            RtmpVideoCodec, SrtStreamSink, StreamTracks,
        },
        whip::{WhipEncoderFeedback, WhipStreamSink},
        PlannedScaleGeometry,
    },
    upscale::{bgra_to_rgb24, rgb24_to_bgra},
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
pub const BITSTREAM_PROFILES: &[&str] =
    &["baseline", "main", "high", "main10", "high422", "high444"];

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
    "batch_frames",
    "audio_packet_batch",
    "stream_connect_timeout_ms",
    "digest_buffer_bytes",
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
    "batch_frames",
    "audio_packet_batch",
    "stream_connect_timeout_ms",
    "digest_buffer_bytes",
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

    /// Construct a new local capture profile seeded from the registered
    /// `custom_capture_profiles.default_*` runtime settings in `registry`.
    pub fn from_registry_defaults(name: &str, registry: &SettingsRegistry) -> Self {
        let mut profile = Self::new(name);
        if let Ok(c) = registry.get_text("custom_capture_profiles.default_container") {
            let trimmed = c.trim();
            if !trimmed.is_empty() {
                profile.container = trimmed.to_owned();
            }
        }
        if let Ok(vc) = registry.get_text("custom_capture_profiles.default_video_codec") {
            let trimmed = vc.trim();
            if !trimmed.is_empty() {
                profile.video.codec = trimmed.to_owned();
            }
        }
        if let Ok(ac) = registry.get_text("custom_capture_profiles.default_audio_codec") {
            let trimmed = ac.trim();
            if !trimmed.is_empty() {
                profile.audio.codec = trimmed.to_owned();
            }
        }
        if let Ok(sm) = registry.get_text("custom_capture_profiles.default_scaling_mode") {
            let trimmed = sm.trim();
            if !trimmed.is_empty() {
                profile.video.scaling_mode = trimmed.to_owned();
            }
        }
        if let Ok(sf) = registry.get_text("custom_capture_profiles.default_scaling_filter") {
            let trimmed = sf.trim();
            if !trimmed.is_empty() {
                profile.video.scaling_filter = trimmed.to_owned();
            }
        }
        profile.normalize();
        profile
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
            return Err(
                "Capture profile must allow at least one target (basic, studio, or streaming)"
                    .into(),
            );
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
            return Err(
                "Video bitrate_kbps must be positive for bitrate-targeted rate control".into(),
            );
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
        let (quality_min, quality_max, quality_citation) = video_quality_limits(video_codec);
        if self.video.quality > quality_max {
            return Err(format!(
                "Video quality (QP/CRF) for {} must be between {quality_min} and {quality_max} ({quality_citation}), got {}",
                video_codec.key(),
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
        // No codec standard in this codec set defines a B-frame count limit,
        // so bframes is bounded only by its u8 storage type (see module docs).
        if (self.video.width == 0) != (self.video.height == 0) {
            return Err(
                "Specify both width and height together, or set both to 0 to preserve source resolution"
                    .into(),
            );
        }
        if self.video.width > 0 {
            // ITU-T H.264 clause 6.2 / 7.4.2.1.1: 16x16 luma macroblock minimum
            // and even alignment for 4:2:0 2x2 chroma subsampling.
            if self.video.width < 16 || self.video.width % 2 != 0 {
                return Err(format!(
                    "Video width must be an even integer >= 16 (ITU-T H.264 clause 6.2 macroblock minimum, or 0 to keep source), got {}",
                    self.video.width
                ));
            }
            if self.video.height < 16 || self.video.height % 2 != 0 {
                return Err(format!(
                    "Video height must be an even integer >= 16 (ITU-T H.264 clause 6.2 macroblock minimum, or 0 to keep source), got {}",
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
        // Product integer PCM container writers support 16-bit (`sowt`) and
        // 24-bit (`in24`) sample depths (QuickTime / ISO BMFF / Matroska).
        if !matches!(self.audio.bit_depth, 16 | 24) {
            return Err(format!(
                "Audio bit_depth must be 16 or 24, got {}",
                self.audio.bit_depth
            ));
        }
        if self.audio.sample_rate_hz == 0 {
            return Err("Audio sample_rate_hz must be positive".into());
        }
        if self.audio.codec == "aac" && self.audio.sample_rate_hz < 8_000 {
            // ISO/IEC 14496-3 Table 1.18: standard MPEG-4 AAC-LC Sampling
            // Frequency Index 0x0..=0xB spans 96000..=8000 Hz (`AacEncoder::freq_index`).
            return Err(format!(
                "AAC audio sample_rate_hz must be at least 8000 Hz (ISO/IEC 14496-3 Table 1.18 index 0xB), got {} Hz",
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
                if matches!(self.video.rate_control.as_str(), "lossless" | "vbr_2pass") {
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

                // Streaming audio codec & channel compatibility per transport:
                // - RTMP/RTMPS (Adobe FLV Spec v10.1 Annex E.4.2.1): 1-bit SoundType -> <= 2 ch.
                // - SRT/RIST AC-3 (ATSC A/52 clause 4.3.2): acmod + lfeon -> <= 6 ch (5.1).
                // - WHIP: product WebRTC stereo audio packetizer -> <= 2 ch.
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

/// Find a built-in delivery preset by identifier or label (case-insensitive).
fn find_builtin_delivery_preset<'a>(
    catalog: &'a DeliveryPresetCatalog,
    selector: &str,
) -> Option<&'a DeliveryPreset> {
    let key = selector.trim();
    if key.is_empty() {
        return None;
    }
    catalog.get(key).or_else(|| {
        catalog
            .presets()
            .iter()
            .find(|p| p.id.eq_ignore_ascii_case(key) || p.label.eq_ignore_ascii_case(key))
    })
}

/// Build `<preset_id>.<field>=<value>` override tokens from a `custom_capture_profiles`
/// request map so overrides on built-in delivery presets flow directly through
/// `PresetCatalog::apply_overrides` -> `DeliveryPreset::apply_field`.
fn delivery_preset_override_tokens(
    preset: &DeliveryPreset,
    map: &Map<String, Value>,
) -> R<Vec<String>> {
    let id = &preset.id;
    let mut tokens = Vec::new();
    if let Some(c) = text_opt(map, "container")?.filter(|s| !s.trim().is_empty()) {
        tokens.push(format!("{id}.container={}", c.trim()));
    }
    if let Some(vc) = text_opt(map, "video_codec")?.filter(|s| !s.trim().is_empty()) {
        tokens.push(format!("{id}.video.codec={}", vc.trim()));
    }
    if let Some(w) = u32_opt(map, "width")? {
        if w > 0 {
            tokens.push(format!("{id}.video.width={w}"));
        }
    }
    if let Some(h) = u32_opt(map, "height")? {
        if h > 0 {
            tokens.push(format!("{id}.video.height={h}"));
        }
    }
    let fps_num = u32_opt(map, "fps_num")?;
    let fps_den = u32_opt(map, "fps_den")?;
    if fps_num.is_some() || fps_den.is_some() {
        let num = fps_num.unwrap_or(preset.video.frame_rate.numerator);
        let den = fps_den.unwrap_or(preset.video.frame_rate.denominator);
        tokens.push(format!("{id}.video.frame_rate={num}/{den}"));
    }
    if let Some(kbps) = u32_opt(map, "bitrate_kbps")? {
        if kbps > 0 {
            let bps = u64::from(kbps) * 1_000;
            tokens.push(format!("{id}.video.bitrate_bps={bps}"));
        }
    }
    if let Some(kf) = u32_opt(map, "keyframe_interval_sec")? {
        if kf > 0 {
            tokens.push(format!("{id}.video.gop_seconds={kf}"));
        }
    }
    if let Some(ac) = text_opt(map, "audio_codec")?.filter(|s| !s.trim().is_empty()) {
        tokens.push(format!("{id}.audio.codec={}", ac.trim()));
    }
    if let Some(v) = map.get("audio_channels") {
        let ch_opt = match v {
            Value::Null => None,
            Value::Number(n) => Some(
                n.as_u64()
                    .and_then(|u| u32::try_from(u).ok())
                    .filter(|&c| c > 0)
                    .ok_or("Field 'audio_channels' must be a positive channel count or layout")?,
            ),
            Value::String(s) if !s.trim().is_empty() => Some(
                parse_audio_channels_text(s)
                    .map(|(c, _)| c)
                    .ok_or_else(|| {
                        format!(
                            "Unsupported audio_channels {s:?}; expected one of {} or 1, 2, 3, 4, 6, 8",
                            AUDIO_CHANNEL_LAYOUTS.join(", ")
                        )
                    })?,
            ),
            Value::String(_) => None,
            _ => return Err("Field 'audio_channels' must be a channel layout or integer".into()),
        };
        if let Some(ch) = ch_opt {
            tokens.push(format!("{id}.audio.channels={ch}"));
        }
    }
    if let Some(sr) = u32_opt(map, "audio_sample_rate_hz")? {
        if sr > 0 {
            tokens.push(format!("{id}.audio.sample_rate_hz={sr}"));
        }
    }
    if let Some(abr) = u32_opt(map, "audio_bitrate_kbps")? {
        if abr > 0 {
            let bps = u64::from(abr) * 1_000;
            tokens.push(format!("{id}.audio.bitrate_bps={bps}"));
        }
    }
    Ok(tokens)
}

/// Convert a `delivery_presets::DeliveryPreset` into a `CaptureProfile` without
/// silently truncating bitrates or GOP intervals.
fn capture_profile_from_delivery_preset(
    preset: &DeliveryPreset,
    new_name: &str,
) -> R<CaptureProfile> {
    let mut profile = CaptureProfile::new(new_name);
    profile.description = format!("Seeded from built-in delivery preset {}", preset.label);
    profile.container = RecordingContainer::parse(&preset.container)
        .map(|c| c.key().to_owned())
        .unwrap_or_else(|| "mp4".to_owned());
    profile.video.codec = match RecordingVideoCodec::parse(&preset.video.codec) {
        Ok(vc)
            if validate_video_codec_container(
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
    let video_kbps = (preset.video.bitrate_bps / 1_000).max(1);
    profile.video.bitrate_kbps = u32::try_from(video_kbps).map_err(|_| {
        format!(
            "Delivery preset {} video bitrate {} kbps exceeds u32 storage range",
            preset.id, video_kbps
        )
    })?;
    let rounded_gop = preset.video.gop_seconds.round().max(1.0);
    if !rounded_gop.is_finite() || rounded_gop > f64::from(u32::MAX) {
        return Err(format!(
            "Delivery preset {} keyframe interval {} s exceeds u32 storage range",
            preset.id, preset.video.gop_seconds
        ));
    }
    profile.video.keyframe_interval_sec = rounded_gop as u32;
    let mapped_audio = match preset.audio.codec.to_ascii_lowercase().as_str() {
        "pcm" | "lpcm" => "pcm",
        "flac" => "flac",
        "ac3" | "ac-3" => "ac3",
        "vorbis" => "vorbis",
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
    profile.audio.sample_rate_hz = if preset.audio.sample_rate_hz > 0 {
        preset.audio.sample_rate_hz
    } else {
        48_000
    };
    let audio_kbps = (preset.audio.bitrate_bps / 1_000).max(1);
    profile.audio.bitrate_kbps = u32::try_from(audio_kbps).map_err(|_| {
        format!(
            "Delivery preset {} audio bitrate {} kbps exceeds u32 storage range",
            preset.id, audio_kbps
        )
    })?;
    let resolved_container =
        RecordingContainer::parse(&profile.container).unwrap_or(RecordingContainer::Mp4);
    if validate_audio_codec_container(&profile.audio, resolved_container).is_err() {
        let vc =
            RecordingVideoCodec::parse(&profile.video.codec).unwrap_or(RecordingVideoCodec::H264);
        if validate_video_codec_container(vc, RecordingContainer::Matroska).is_ok()
            && validate_audio_codec_container(&profile.audio, RecordingContainer::Matroska).is_ok()
        {
            // Preserve lossless/multichannel audio (e.g. Blu-ray 6-ch PCM) in Matroska
            // rather than downgrading audio when the capture container cannot carry PCM.
            profile.container = RecordingContainer::Matroska.key().to_owned();
        } else {
            profile.audio.codec = "aac".to_owned();
        }
    }
    if profile.video.codec.starts_with("prores_") || profile.video.codec == "ffv1" {
        profile.targets = vec![CaptureTarget::Studio];
    }
    profile.normalize();
    Ok(profile)
}

/// Build a `DeliveryPreset` view of a `CaptureProfile` for file-target size and
/// compatibility estimation when explicit positive dimensions and rates are set.
fn delivery_preset_from_capture_profile(profile: &CaptureProfile) -> Option<DeliveryPreset> {
    if profile.video.width == 0
        || profile.video.height == 0
        || profile.video.bitrate_kbps == 0
        || profile.video.keyframe_interval_sec == 0
        || profile.audio.bitrate_kbps == 0
    {
        return None;
    }
    let clean_id: String = profile
        .name
        .chars()
        .map(|c| {
            if c.is_whitespace() || matches!(c, '.' | '=' | ',') {
                '-'
            } else {
                c
            }
        })
        .collect();
    let id = if clean_id.is_empty() {
        "capture-profile".to_owned()
    } else {
        clean_id
    };
    let preset = DeliveryPreset {
        id,
        label: profile.name.clone(),
        target: DeliveryTarget::File,
        container: profile.container.clone(),
        video: DeliveryVideoSpec {
            width: profile.video.width,
            height: profile.video.height,
            frame_rate: DeliveryFrameRate::new(profile.video.fps_num, profile.video.fps_den),
            codec: profile.video.codec.clone(),
            bitrate_bps: u64::from(profile.video.bitrate_kbps) * 1_000,
            gop_seconds: f64::from(profile.video.keyframe_interval_sec),
        },
        audio: DeliveryAudioSpec {
            codec: profile.audio.codec.clone(),
            channels: profile.audio.channels,
            sample_rate_hz: profile.audio.sample_rate_hz,
            bitrate_bps: u64::from(profile.audio.bitrate_kbps) * 1_000,
        },
    };
    preset.validate().ok()?;
    Some(preset)
}

/// Compute a 1-minute (60 s SI minute reference) delivery size estimate and
/// target compatibility report using `delivery_presets::{estimate, compatibility}`.
fn delivery_preset_report_json(preset: &DeliveryPreset) -> R<(Value, Value)> {
    const ONE_MINUTE_SECONDS: f64 = 60.0;
    let est = delivery_presets::estimate(preset, ONE_MINUTE_SECONDS)?;
    let report = delivery_presets::compatibility(preset, &est);
    let estimate_json = json!({
        "video_bytes": est.video_bytes,
        "audio_bytes": est.audio_bytes,
        "total_bytes": est.total_bytes,
        "gop_frames": est.gop_frames,
        "duration_seconds": est.duration_seconds,
    });
    let compat_json = json!({
        "preset": report.preset,
        "compatible": report.compatible,
        "checks": report
            .checks
            .iter()
            .map(|c| {
                json!({
                    "field": c.field,
                    "compatible": c.compatible,
                    "detail": c.detail,
                })
            })
            .collect::<Vec<_>>(),
    });
    Ok((estimate_json, compat_json))
}

/// Seed a new custom capture profile from a preserved built-in delivery profile
/// or delivery preset, keeping the built-in entry completely untouched.
pub fn seed_from_builtin(builtin_id: &str, new_name: &str) -> R<CaptureProfile> {
    seed_from_builtin_with_overrides(builtin_id, new_name, None)
}

/// Seed a new custom capture profile from a preserved built-in delivery profile
/// or delivery preset, routing delivery-preset field overrides through
/// `PresetCatalog::apply_overrides` (`DeliveryPreset::apply_field`).
fn seed_from_builtin_with_overrides(
    builtin_id: &str,
    new_name: &str,
    overrides: Option<&Map<String, Value>>,
) -> R<CaptureProfile> {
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
    let mut catalog = DeliveryPresetCatalog::with_builtins();
    if let Some(existing_id) = find_builtin_delivery_preset(&catalog, &key).map(|p| p.id.clone()) {
        if let Some(map) = overrides {
            let base = catalog
                .get(&existing_id)
                .cloned()
                .ok_or_else(|| format!("Unknown built-in delivery preset {builtin_id:?}"))?;
            let tokens = delivery_preset_override_tokens(&base, map)?;
            if !tokens.is_empty() {
                catalog.apply_overrides(&tokens)?;
            }
        }
        let preset = catalog
            .get(&existing_id)
            .ok_or_else(|| format!("Unknown built-in delivery preset {builtin_id:?}"))?;
        return capture_profile_from_delivery_preset(preset, new_name);
    }
    Err(format!("Unknown built-in delivery profile {builtin_id:?}"))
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

/// Quantizer limits for `video.quality`, cited per codec standard.
///
/// Returns `(min, max, citation)` describing the codec's own quantizer range:
///
/// - H.264 family (`h264`, `h264_intra`, `avc_intra`): ITU-T H.264 clause
///   7.4.1 defines the luma quantization parameter Qp in 0..=51 for 8-bit
///   video and extends the range by `QpBdOffsetY = 6 * (BitDepthY - 8)` for
///   higher bit depths. This product's H.264 custom-capture path is 8-bit
///   only (`media_pipeline/h264.rs` writes `bit_depth_luma_minus8 = 0` and
///   the H.264 decoder rejects other depths), so the enforced range is
///   0..=51.
/// - HEVC: ITU-T H.265 clause 8.6 derives the luma quantization parameter
///   (cf. `legacy_footage/hevc/tables.rs`, Clause 8.6.1 for the qPi -> Qp_C
///   mapping) with Qp in 0..=51 for 8-bit, extended by
///   `QpBdOffset = 6 * (BitDepth - 8)`; `legacy_footage/hevc.rs`
///   `hevc_qp_for_comp` implements exactly that extension. Custom-capture
///   HEVC here is 8-bit, so the enforced range is 0..=51.
/// - AV1: the AV1 bitstream carries `base_q_idx` as an 8-bit quantization
///   index 0..=255 (`RealAv1Encoder` writes one byte and clamps to 1..=255),
///   so no 51 ceiling applies.
/// - VP8: the product VP8 encoder consumes an H.264-style QP in 0..=51 and
///   maps it onto the 7-bit VP8 q-index 0..=127 (`media_pipeline/vp8.rs`,
///   `qp_to_vp8_q_index`), so the enforced range is 0..=51.
/// - MJPEG: `MjpegIntraEncoder` derives its JPEG quantization tables from
///   QP-scaled ITU-T T.81 tables bounded at QP 51.
/// - ProRes / DNxHR / FFV1: variant-based mezzanine codecs (SMPTE RDD 36,
///   SMPTE ST 2019 VC-3, RFC 9043) with no QP quantizer at all, so no
///   ceiling applies and the full u8 range is accepted.
fn video_quality_limits(codec: RecordingVideoCodec) -> (u8, u8, &'static str) {
    match codec {
        RecordingVideoCodec::H264
        | RecordingVideoCodec::H264Intra
        | RecordingVideoCodec::AvcIntra => (
            0,
            51,
            "ITU-T H.264 clause 7.4.1: Qp 0..51 at 8-bit, extended by QpBdOffsetY = 6 * (BitDepthY - 8) above 8-bit; this product's H.264 path is 8-bit",
        ),
        RecordingVideoCodec::Hevc => (
            0,
            51,
            "ITU-T H.265 clause 8.6: Qp 0..51 at 8-bit, extended by QpBdOffset = 6 * (BitDepth - 8) above 8-bit; custom-capture HEVC here is 8-bit",
        ),
        RecordingVideoCodec::Av1 => (
            0,
            255,
            "AV1 spec: base_q_idx is an 8-bit quantization index 0..255",
        ),
        RecordingVideoCodec::Vp8 => (
            0,
            51,
            "product VP8 encoder maps H.264-style QP 0..51 onto the 7-bit VP8 q-index 0..127 (media_pipeline/vp8.rs)",
        ),
        RecordingVideoCodec::Mjpeg => (
            0,
            51,
            "MjpegIntraEncoder derives ITU-T T.81 quantization tables scaled from QP 0..51",
        ),
        RecordingVideoCodec::ProResProxy
        | RecordingVideoCodec::ProResLt
        | RecordingVideoCodec::ProRes422
        | RecordingVideoCodec::ProRes422Hq
        | RecordingVideoCodec::ProRes4444
        | RecordingVideoCodec::ProRes4444Xq
        | RecordingVideoCodec::DnxHrHq
        | RecordingVideoCodec::Dnx(_)
        | RecordingVideoCodec::Vc3Hd
        | RecordingVideoCodec::Vc3Hr
        | RecordingVideoCodec::Ffv1 => (
            0,
            255,
            "variant-based mezzanine codec (SMPTE RDD 36 / SMPTE ST 2019 / RFC 9043) with no QP quantizer",
        ),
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
            // Adobe FLV Specification v10.1 Annex E.4.2.1: 1-bit SoundType
            // field encodes only mono (1) or stereo (2) channels.
            if audio.codec == "pcm" && audio.channels > 2 {
                return Err(format!(
                    "Incompatible combination: FLV PCM audio supports at most 2 channels (Adobe FLV v10.1 Annex E.4.2.1), got {}",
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
        RecordingContainer::Vc3 => {
            // SMPTE ST 2019-1 VC-3 elementary stream carries video only without a muxed audio track.
        }
    }
    if audio.codec == "ac3" {
        // ATSC A/52 (ETSI TS 102 366) clause 4.3.2: acmod (up to 5) + lfeon (1) = 6 channels.
        if audio.channels > 6 {
            return Err(format!(
                "Incompatible combination: AC-3 audio supports at most 6 channels / 5.1 (ATSC A/52 clause 4.3.2), got {}",
                audio.channels
            ));
        }
        // ATSC A/52 (ETSI TS 102 366) Table 4.1: `fscod` defines only 48000, 44100, and 32000 Hz.
        if !matches!(audio.sample_rate_hz, 32_000 | 44_100 | 48_000) {
            return Err(format!(
                "Incompatible combination: AC-3 audio requires 32000, 44100, or 48000 Hz sample rate (ATSC A/52 Table 4.1), got {} Hz",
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
        return Err(format!(
            "Export path {trimmed:?} contains control characters"
        ));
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
        return Err(format!(
            "Export path {trimmed:?} must name a destination file"
        ));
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
    let entries = fs::read_dir(dir).map_err(|e| {
        format!(
            "Cannot read capture profiles folder '{}': {e}",
            dir.display()
        )
    })?;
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
    profiles.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
    });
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
        if overrides.is_some() {
            seed_from_builtin_with_overrides(from, &target_name, overrides)?
        } else {
            seed_from_builtin(from, &target_name)?
        }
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
        return Err(format!("Capture profile {target_name:?} already exists"));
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
    fs::create_dir_all(&archive_dir).map_err(|e| {
        format!(
            "Cannot create archive folder '{}': {e}",
            archive_dir.display()
        )
    })?;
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

/// Export the delivery preset catalog (`disc-delivery-presets`) to an external
/// standalone JSON file using `PresetCatalog::export_json`.
pub fn export_delivery_presets_catalog(
    catalog: &DeliveryPresetCatalog,
    name: &str,
    dest: &Path,
    store_dir: &Path,
    overwrite: bool,
) -> R<ExportReceipt> {
    let target = resolve_export_path(dest, store_dir)?;
    if target.exists() && !overwrite {
        return Err(format!(
            "Export destination '{}' already exists (set overwrite: true to replace it)",
            target.display()
        ));
    }
    let body = catalog.export_json()?;
    write_atomic(&target, &body)?;
    let bytes = body.len() as u64;
    let sha256 = format!("{:x}", Sha256::digest(body.as_bytes()));
    Ok(ExportReceipt {
        name: name.to_owned(),
        path: target.display().to_string(),
        format: delivery_presets::FORMAT_MARKER.to_owned(),
        bytes,
        sha256,
    })
}

/// Import a capture profile JSON file (`disc-library.capture-profile`) or a
/// delivery preset catalog JSON file (`disc-delivery-presets`) into the local store.
pub fn import_profile(
    dir: &Path,
    src: &Path,
    rename_to: Option<&str>,
    overwrite: bool,
) -> R<(CaptureProfile, PathBuf)> {
    import_profile_selecting(dir, src, None, rename_to, overwrite)
}

fn import_profile_selecting(
    dir: &Path,
    src: &Path,
    preset_selector: Option<&str>,
    rename_to: Option<&str>,
    overwrite: bool,
) -> R<(CaptureProfile, PathBuf)> {
    if !src.is_file() {
        return Err(format!("Import file '{}' was not found", src.display()));
    }
    let bytes =
        fs::read(src).map_err(|e| format!("Cannot read import file '{}': {e}", src.display()))?;
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("Import file '{}' is not valid UTF-8", src.display()))?;
    crate::engine_cli::reject_duplicate_json_keys(&text)?;
    let raw: Value = serde_json::from_str(&text)
        .map_err(|e| format!("Invalid capture profile JSON in '{}': {e}", src.display()))?;
    let format = raw
        .get("format")
        .and_then(Value::as_str)
        .ok_or_else(|| "Import file is missing the required 'format' marker".to_owned())?;
    if format == delivery_presets::FORMAT_MARKER {
        let mut catalog = DeliveryPresetCatalog::with_builtins();
        catalog.import_json(&text)?;
        let file_ids: Vec<String> = raw
            .get("presets")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.get("id").and_then(Value::as_str).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        if file_ids.is_empty() {
            return Err("Delivery preset file carries no presets to import".into());
        }
        let chosen_id = if let Some(sel) = preset_selector.map(str::trim).filter(|s| !s.is_empty())
        {
            file_ids
                .iter()
                .find(|id| {
                    id.eq_ignore_ascii_case(sel)
                        || catalog
                            .get(id)
                            .is_some_and(|p| p.label.eq_ignore_ascii_case(sel))
                })
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "Delivery preset {sel:?} was not found in '{}'",
                        src.display()
                    )
                })?
        } else {
            file_ids
                .iter()
                .find(|id| !is_builtin_delivery_profile(id))
                .cloned()
                .unwrap_or_else(|| file_ids[0].clone())
        };
        let preset = catalog
            .get(&chosen_id)
            .ok_or_else(|| format!("Delivery preset {chosen_id:?} was not loaded"))?;
        let local_name = rename_to
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&preset.id);
        let mut profile = capture_profile_from_delivery_preset(preset, local_name)?;
        profile.normalize();
        profile.validate()?;
        let saved = create_profile(dir, &profile, overwrite)?;
        return Ok((profile, saved));
    }
    if format != FORMAT_MARKER {
        return Err(format!(
            "Unsupported import format {format:?}; expected {FORMAT_MARKER:?} or {:?}",
            delivery_presets::FORMAT_MARKER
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
        let compat =
            profile.validate_for_target(one, stream_protocol_override, endpoint_override)?;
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
                    // `cap.basic.upscale` is a registry choice enum (`none`, `1080`, `1440`, `2160`).
                    if matches!(profile.video.height, 1080 | 1440 | 2160) {
                        updates.push((
                            "cap.basic.upscale",
                            SettingValue::Text(profile.video.height.to_string()),
                        ));
                    }
                } else {
                    updates.push(("cap.basic.upscale", SettingValue::Text("none".to_owned())));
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
                probe.basic.upscale_target = (profile.video.scaling_mode == "upscale"
                    && profile.video.height > 0)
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
                probe.studio.upscale_target = (profile.video.scaling_mode == "upscale"
                    && profile.video.height > 0)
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
// Real-media streaming reader, R16 memory admission, accelerator scaling,
// local container recording, and live network streaming transport
// ---------------------------------------------------------------------------

/// Default streaming file digest I/O buffer size in bytes (runtime-configurable, uncapped).
pub const DEFAULT_DIGEST_BUFFER_BYTES: usize = 64 * 1024;
/// Default audio packet chunk size for Standard/Performance modes (runtime-configurable, uncapped).
pub const DEFAULT_AUDIO_PACKET_BATCH: usize = 32;
/// Default live streaming transport connect timeout in milliseconds (runtime-configurable, uncapped).
pub const DEFAULT_STREAM_CONNECT_TIMEOUT_MS: u64 = 5_000;

/// Runtime-configurable queue, I/O, and network parameters for real-media
/// profile execution (`apply` with media and `record`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecutionRuntimeOptions {
    /// Explicit video frame batch size (`None` or `Some(0)` = automatic).
    pub batch_frames: Option<usize>,
    /// Explicit audio packet chunk size (`None` or `Some(0)` = automatic).
    pub audio_packet_batch: Option<usize>,
    /// Live streaming transport connect timeout in milliseconds (`None` = default 5000 ms).
    pub stream_connect_timeout_ms: Option<u64>,
    /// Streaming output file digest I/O buffer size in bytes (`None` = default 65536 bytes).
    pub digest_buffer_bytes: Option<usize>,
}

impl ExecutionRuntimeOptions {
    /// Resolve execution runtime parameters from a request map with fallback to
    /// registered runtime settings (`custom_capture_profiles.*`).
    pub fn resolve(map: &Map<String, Value>, registry: Option<&SettingsRegistry>) -> R<Self> {
        let batch_frames = match usize_opt(map, "batch_frames")? {
            Some(0) => None,
            Some(n) => Some(n),
            None => registry
                .and_then(|r| r.get_int("custom_capture_profiles.batch_frames").ok())
                .and_then(|v| (v > 0).then(|| usize::try_from(v).ok()).flatten()),
        };
        let audio_packet_batch = match usize_opt(map, "audio_packet_batch")? {
            Some(0) => None,
            Some(n) => Some(n),
            None => registry
                .and_then(|r| r.get_int("custom_capture_profiles.audio_packet_batch").ok())
                .and_then(|v| (v > 0).then(|| usize::try_from(v).ok()).flatten()),
        };
        let stream_connect_timeout_ms = match u64_opt(map, "stream_connect_timeout_ms")? {
            Some(0) => {
                return Err(
                    "Field 'stream_connect_timeout_ms' must be at least 1 millisecond".into(),
                );
            }
            Some(ms) => Some(ms),
            None => registry
                .and_then(|r| {
                    r.get_int("custom_capture_profiles.stream_connect_timeout_ms")
                        .ok()
                })
                .and_then(|v| (v > 0).then(|| u64::try_from(v).ok()).flatten()),
        };
        let digest_buffer_bytes = match usize_opt(map, "digest_buffer_bytes")? {
            Some(0) => {
                return Err("Field 'digest_buffer_bytes' must be at least 1 byte".into());
            }
            Some(bytes) => Some(bytes),
            None => registry
                .and_then(|r| {
                    r.get_int("custom_capture_profiles.digest_buffer_bytes")
                        .ok()
                })
                .and_then(|v| (v > 0).then(|| usize::try_from(v).ok()).flatten()),
        };
        Ok(Self {
            batch_frames,
            audio_packet_batch,
            stream_connect_timeout_ms,
            digest_buffer_bytes,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceContainerKind {
    Mp4,
    Mkv,
    Flv,
}

fn detect_source_container(source: &Path) -> R<SourceContainerKind> {
    let mut file = fs::File::open(source)
        .map_err(|e| format!("Cannot open source '{}': {e}", source.display()))?;
    let mut magic = [0u8; 12];
    let n = file
        .read(&mut magic)
        .map_err(|e| format!("Cannot read source header '{}': {e}", source.display()))?;
    if n >= 4 && magic[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return Ok(SourceContainerKind::Mkv);
    }
    if n >= 3 && &magic[..3] == b"FLV" {
        return Ok(SourceContainerKind::Flv);
    }
    if n >= 8
        && matches!(
            &magic[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"free" | b"wide"
        )
    {
        return Ok(SourceContainerKind::Mp4);
    }
    let ext = source
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match ext.as_str() {
        "mkv" | "webm" => Ok(SourceContainerKind::Mkv),
        "flv" => Ok(SourceContainerKind::Flv),
        _ => Ok(SourceContainerKind::Mp4),
    }
}

/// Xiph-laced codec-private packet splitter (used for Matroska `A_VORBIS`).
fn split_xiph_laced(data: &[u8]) -> Option<Vec<&[u8]>> {
    let count = usize::from(*data.first()?) + 1;
    let mut pos = 1usize;
    let mut lens = Vec::with_capacity(count);
    for _ in 0..count.saturating_sub(1) {
        let mut len = 0usize;
        loop {
            let b = *data.get(pos)?;
            pos += 1;
            len = len.checked_add(usize::from(b))?;
            if b < 255 {
                break;
            }
        }
        lens.push(len);
    }
    let mut out = Vec::with_capacity(count);
    for len in lens {
        let end = pos.checked_add(len)?;
        out.push(data.get(pos..end)?);
        pos = end;
    }
    out.push(data.get(pos..)?);
    Some(out)
}

#[derive(Clone, Debug)]
struct FlvTagSpan {
    pts_ms: u64,
    data_offset: u64,
    data_len: usize,
}

struct FlvIndex {
    width: u32,
    height: u32,
    avcc_record: Vec<u8>,
    video_tags: Vec<FlvTagSpan>,
    audio_codec: Option<u8>, // 10 = AAC, 0/3 = PCM
    audio_sample_rate: u32,
    audio_channels: usize,
    audio_bits: u16,
    audio_tags: Vec<FlvTagSpan>,
}

fn index_flv_media(source: &Path) -> R<FlvIndex> {
    let mut file = fs::File::open(source)
        .map_err(|e| format!("Cannot open FLV source '{}': {e}", source.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot stat FLV source '{}': {e}", source.display()))?
        .len();
    let mut hdr = [0u8; 9];
    file.read_exact(&mut hdr).map_err(|e| {
        format!(
            "FLV source '{}' has truncated header: {e}",
            source.display()
        )
    })?;
    if &hdr[..3] != b"FLV" {
        return Err(format!(
            "Source '{}' is not a valid FLV stream",
            source.display()
        ));
    }
    let data_offset = u64::from(u32::from_be_bytes([hdr[5], hdr[6], hdr[7], hdr[8]]));
    let mut pos = data_offset.saturating_add(4); // skip PreviousTagSize0
    let mut avcc_record = Vec::new();
    let mut video_tags = Vec::new();
    let mut audio_tags = Vec::new();
    let mut audio_codec = None;
    let mut audio_sample_rate = 48_000u32;
    let mut audio_channels = 2usize;
    let mut audio_bits = 16u16;

    while pos + 11 <= file_len {
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Seek FLV tag: {e}"))?;
        let mut th = [0u8; 11];
        if file.read_exact(&mut th).is_err() {
            break;
        }
        let tag_type = th[0] & 0x1F;
        let data_size = ((th[1] as usize) << 16) | ((th[2] as usize) << 8) | (th[3] as usize);
        let ts_low = ((th[4] as u32) << 16) | ((th[5] as u32) << 8) | (th[6] as u32);
        let ts_ext = th[7] as u32;
        let pts_ms = u64::from((ts_ext << 24) | ts_low);
        let payload_offset = pos + 11;
        let next_pos = payload_offset
            .saturating_add(data_size as u64)
            .saturating_add(4);
        if payload_offset + (data_size as u64) > file_len {
            break;
        }

        if tag_type == 9 && data_size >= 5 {
            let mut vhdr = [0u8; 5];
            file.read_exact(&mut vhdr)
                .map_err(|e| format!("Read FLV video tag header: {e}"))?;
            let codec_id = vhdr[0] & 0x0F;
            if codec_id == 7 {
                // AVC (H.264)
                let avc_pkt_type = vhdr[1];
                if avc_pkt_type == 0 {
                    let mut cfg = vec![0u8; data_size - 5];
                    file.read_exact(&mut cfg)
                        .map_err(|e| format!("Read FLV AVC sequence header: {e}"))?;
                    avcc_record = cfg;
                } else if avc_pkt_type == 1 {
                    // Adobe FLV Specification v10.1 Annex E.4.3.1: signed 24-bit
                    // big-endian CompositionTime offset in milliseconds.
                    let cts_raw =
                        ((vhdr[2] as u32) << 16) | ((vhdr[3] as u32) << 8) | (vhdr[4] as u32);
                    let cts_ms = ((cts_raw << 8) as i32) >> 8;
                    let frame_pts_ms = (pts_ms as i64 + i64::from(cts_ms)).max(0) as u64;
                    video_tags.push(FlvTagSpan {
                        pts_ms: frame_pts_ms,
                        data_offset: payload_offset + 5,
                        data_len: data_size - 5,
                    });
                }
            }
        } else if tag_type == 8 && data_size >= 2 {
            let mut ahdr = [0u8; 2];
            file.read_exact(&mut ahdr)
                .map_err(|e| format!("Read FLV audio tag header: {e}"))?;
            let fmt = ahdr[0] >> 4;
            let rate_idx = (ahdr[0] >> 2) & 0x03;
            let bits = if (ahdr[0] & 0x02) != 0 { 16 } else { 8 };
            let ch = if (ahdr[0] & 0x01) != 0 { 2 } else { 1 };
            let fallback_rate = match rate_idx {
                0 => 5_512,
                1 => 11_025,
                2 => 22_050,
                _ => 44_100,
            };
            if fmt == 10 {
                audio_codec = Some(10);
                if ahdr[1] == 0 {
                    let mut asc = vec![0u8; data_size - 2];
                    file.read_exact(&mut asc)
                        .map_err(|e| format!("Read FLV AAC sequence header: {e}"))?;
                    if let Ok((sr, channels)) = aac_lc::validate_aac_lc_config(&asc) {
                        audio_sample_rate = sr;
                        audio_channels = usize::from(channels);
                    } else {
                        audio_sample_rate = fallback_rate;
                        audio_channels = ch;
                    }
                } else if ahdr[1] == 1 {
                    audio_tags.push(FlvTagSpan {
                        pts_ms,
                        data_offset: payload_offset + 2,
                        data_len: data_size - 2,
                    });
                }
            } else if fmt == 0 || fmt == 3 {
                audio_codec = Some(fmt);
                audio_sample_rate = fallback_rate;
                audio_channels = ch;
                audio_bits = bits;
                audio_tags.push(FlvTagSpan {
                    pts_ms,
                    data_offset: payload_offset + 1,
                    data_len: data_size - 1,
                });
            }
        }
        pos = next_pos;
    }

    if video_tags.is_empty() || avcc_record.is_empty() {
        return Err(format!(
            "FLV source '{}' carries no decodable H.264 video frames",
            source.display()
        ));
    }

    // Probe frame dimensions by decoding the first keyframe header.
    let mut probe_dec = BaselineH264Decoder::from_avcc(&avcc_record)?;
    let mut first_buf = vec![0u8; video_tags[0].data_len];
    file.seek(SeekFrom::Start(video_tags[0].data_offset))
        .map_err(|e| format!("Seek first FLV video frame: {e}"))?;
    file.read_exact(&mut first_buf)
        .map_err(|e| format!("Read first FLV video frame: {e}"))?;
    let first = probe_dec.decode_avcc_sample(&first_buf)?;

    Ok(FlvIndex {
        width: first.width as u32,
        height: first.height as u32,
        avcc_record,
        video_tags,
        audio_codec,
        audio_sample_rate,
        audio_channels,
        audio_bits,
        audio_tags,
    })
}

enum MkvVideoDecoderState {
    H264Avcc(BaselineH264Decoder),
    H264AnnexB,
    Ffv1 {
        codec_private: Vec<u8>,
        width: usize,
        height: usize,
    },
    Vp8,
}

/// A decoded video frame paired with its source presentation timestamp and
/// on-screen duration in microseconds so VFR timing is preserved end-to-end.
#[derive(Clone, Debug)]
struct TimedVideoFrame {
    frame: Frame,
    pts_us: u64,
    duration_us: u64,
}

enum StreamingVideoReader {
    Mp4 {
        file: fs::File,
        track: mp4::Mp4Track,
        /// Per-decode-sample `(pts_us, duration_us)` derived from the MP4
        /// track's `timescale`, `stts`, and `ctts` tables.
        sample_timings: Vec<(u64, u64)>,
        next_idx: usize,
        avcc_decoder: Option<BaselineH264Decoder>,
    },
    Mkv {
        file: fs::File,
        spans: Vec<mkv::MkvBlockSpan>,
        base_pts_us: u64,
        default_duration_us: u64,
        next_idx: usize,
        decoder: MkvVideoDecoderState,
        scratch: Vec<u8>,
    },
    Flv {
        file: fs::File,
        tags: Vec<FlvTagSpan>,
        base_pts_us: u64,
        next_idx: usize,
        decoder: BaselineH264Decoder,
        scratch: Vec<u8>,
    },
}

impl StreamingVideoReader {
    fn total_frames(&self) -> usize {
        match self {
            Self::Mp4 { track, .. } => track.sizes.len(),
            Self::Mkv { spans, .. } => spans.len(),
            Self::Flv { tags, .. } => tags.len(),
        }
    }

    fn remaining_frames(&self) -> usize {
        match self {
            Self::Mp4 {
                track, next_idx, ..
            } => track.sizes.len().saturating_sub(*next_idx),
            Self::Mkv {
                spans, next_idx, ..
            } => spans.len().saturating_sub(*next_idx),
            Self::Flv { tags, next_idx, .. } => tags.len().saturating_sub(*next_idx),
        }
    }

    fn next_batch(&mut self, max_frames: usize) -> R<Vec<TimedVideoFrame>> {
        let limit = max_frames.max(1).min(self.remaining_frames());
        let mut out = Vec::new();
        out.try_reserve(limit).map_err(|_| {
            format!(
                "custom_capture_profiles: insufficient memory to allocate video frame batch of {limit} frame(s)"
            )
        })?;
        for _ in 0..limit {
            let Some(frame) = self.next_frame()? else {
                break;
            };
            out.push(frame);
        }
        Ok(out)
    }

    fn next_frame(&mut self) -> R<Option<TimedVideoFrame>> {
        match self {
            Self::Mp4 {
                file,
                track,
                sample_timings,
                next_idx,
                avcc_decoder,
            } => {
                if *next_idx >= track.sizes.len() {
                    return Ok(None);
                }
                let idx = *next_idx;
                *next_idx += 1;
                let sample = mp4::read_sample(file, track, idx)?;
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
                let (pts_us, duration_us) = sample_timings.get(idx).copied().unwrap_or((0, 0));
                Ok(Some(TimedVideoFrame {
                    frame: Frame {
                        width: decoded.width as u32,
                        height: decoded.height as u32,
                        bgra: rgb24_to_bgra(&rgb),
                        pts_ms: pts_us / 1_000,
                    },
                    pts_us,
                    duration_us,
                }))
            }
            Self::Mkv {
                file,
                spans,
                base_pts_us,
                default_duration_us,
                next_idx,
                decoder,
                scratch,
            } => {
                if *next_idx >= spans.len() {
                    return Ok(None);
                }
                let idx = *next_idx;
                *next_idx += 1;
                let span = &spans[idx];
                mkv::read_mkv_block_span(file, span, scratch)?;
                let (w, h, y, u, v) = match decoder {
                    MkvVideoDecoderState::H264Avcc(dec) => {
                        let d = dec.decode_avcc_sample(scratch)?;
                        (d.width, d.height, d.y, d.u, d.v)
                    }
                    MkvVideoDecoderState::H264AnnexB => {
                        let mut annex = AnnexBH264StreamDecoder::new(4);
                        annex.push(scratch)?;
                        annex.finish()?;
                        let d = annex.next_frame().ok_or_else(|| {
                            "Decoded MKV H.264 sample yielded no picture".to_owned()
                        })?;
                        (d.width, d.height, d.y, d.u, d.v)
                    }
                    MkvVideoDecoderState::Ffv1 {
                        codec_private,
                        width,
                        height,
                    } => {
                        let (y, u, v) =
                            ffv1::decode_ffv1_frame(codec_private, scratch, *width, *height)?;
                        (*width, *height, y, u, v)
                    }
                    MkvVideoDecoderState::Vp8 => vp8::decode_vp8_keyframe(scratch)?,
                };
                let rgb = color::yuv420p_to_rgb24(&y, &u, &v, w, h)?;
                let pts_us = span
                    .pts_ms
                    .saturating_mul(1_000)
                    .saturating_sub(*base_pts_us);
                let duration_us = if let Some(dur_ms) = span.duration_ms.filter(|&d| d > 0) {
                    dur_ms.saturating_mul(1_000)
                } else if let Some(next) = spans.get(idx + 1).filter(|n| n.pts_ms > span.pts_ms) {
                    (next.pts_ms - span.pts_ms).saturating_mul(1_000)
                } else if idx > 0 && span.pts_ms > spans[idx - 1].pts_ms {
                    (span.pts_ms - spans[idx - 1].pts_ms).saturating_mul(1_000)
                } else {
                    *default_duration_us
                };
                Ok(Some(TimedVideoFrame {
                    frame: Frame {
                        width: w as u32,
                        height: h as u32,
                        bgra: rgb24_to_bgra(&rgb),
                        pts_ms: pts_us / 1_000,
                    },
                    pts_us,
                    duration_us,
                }))
            }
            Self::Flv {
                file,
                tags,
                base_pts_us,
                next_idx,
                decoder,
                scratch,
            } => {
                if *next_idx >= tags.len() {
                    return Ok(None);
                }
                let idx = *next_idx;
                *next_idx += 1;
                let tag = &tags[idx];
                scratch.resize(tag.data_len, 0);
                file.seek(SeekFrom::Start(tag.data_offset))
                    .map_err(|e| format!("Seek FLV video tag: {e}"))?;
                file.read_exact(scratch)
                    .map_err(|e| format!("Read FLV video tag: {e}"))?;
                let decoded = decoder.decode_avcc_sample(scratch)?;
                let rgb = color::yuv420p_to_rgb24(
                    &decoded.y,
                    &decoded.u,
                    &decoded.v,
                    decoded.width,
                    decoded.height,
                )?;
                let pts_us = tag
                    .pts_ms
                    .saturating_mul(1_000)
                    .saturating_sub(*base_pts_us);
                let duration_us =
                    if let Some(next) = tags.get(idx + 1).filter(|n| n.pts_ms > tag.pts_ms) {
                        (next.pts_ms - tag.pts_ms).saturating_mul(1_000)
                    } else if idx > 0 && tag.pts_ms > tags[idx - 1].pts_ms {
                        (tag.pts_ms - tags[idx - 1].pts_ms).saturating_mul(1_000)
                    } else {
                        0
                    };
                Ok(Some(TimedVideoFrame {
                    frame: Frame {
                        width: decoded.width as u32,
                        height: decoded.height as u32,
                        bgra: rgb24_to_bgra(&rgb),
                        pts_ms: pts_us / 1_000,
                    },
                    pts_us,
                    duration_us,
                }))
            }
        }
    }
}

enum Mp4AudioDecoderState {
    Aac(aac_lc::AacLcStreamDecoder),
    Ac3(ac3::Ac3StreamDecoder),
    Flac {
        header: Vec<u8>,
    },
    Pcm {
        bps: usize,
        le: bool,
        is_float: bool,
    },
}

enum MkvAudioDecoderState {
    Aac(aac_lc::AacLcStreamDecoder),
    Ac3(ac3::Ac3StreamDecoder),
    Flac {
        codec_private: Vec<u8>,
    },
    Vorbis {
        codec_private: Vec<u8>,
    },
    Opus {
        codec_private: Vec<u8>,
    },
    Pcm {
        bits: u16,
        big_endian: bool,
        is_float: bool,
    },
}

enum FlvAudioDecoderState {
    Aac(aac_lc::AacLcStreamDecoder),
    Pcm { bits: u16, little_endian: bool },
}

enum StreamingAudioReader {
    None,
    Mp4 {
        file: fs::File,
        track: mp4::Mp4Track,
        sample_rate: u32,
        channels: usize,
        next_idx: usize,
        decoder: Mp4AudioDecoderState,
    },
    Mkv {
        file: fs::File,
        spans: Vec<mkv::MkvBlockSpan>,
        sample_rate: u32,
        channels: usize,
        next_idx: usize,
        decoder: MkvAudioDecoderState,
        scratch: Vec<u8>,
    },
    Flv {
        file: fs::File,
        tags: Vec<FlvTagSpan>,
        sample_rate: u32,
        channels: usize,
        next_idx: usize,
        decoder: FlvAudioDecoderState,
        scratch: Vec<u8>,
    },
}

fn decode_pcm_bytes_to_f32(
    raw: &[u8],
    bits: u16,
    little_endian: bool,
    is_float: bool,
    out: &mut Vec<f32>,
) -> R<()> {
    let bps = usize::from(bits) / 8;
    if bps == 0 || bits % 8 != 0 {
        return Err(format!("Unsupported PCM bit depth {bits}"));
    }
    for chunk in raw.chunks_exact(bps) {
        let sample = if is_float {
            match bits {
                32 => {
                    let b = [chunk[0], chunk[1], chunk[2], chunk[3]];
                    if little_endian {
                        f32::from_le_bytes(b)
                    } else {
                        f32::from_be_bytes(b)
                    }
                }
                64 => {
                    let b = [
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ];
                    let v = if little_endian {
                        f64::from_le_bytes(b)
                    } else {
                        f64::from_be_bytes(b)
                    };
                    v as f32
                }
                _ => return Err(format!("Unsupported float PCM bit depth {bits}")),
            }
        } else {
            match bits {
                8 => (f32::from(chunk[0]) - 128.0) / 128.0,
                16 => {
                    let v = if little_endian {
                        i16::from_le_bytes([chunk[0], chunk[1]])
                    } else {
                        i16::from_be_bytes([chunk[0], chunk[1]])
                    };
                    f32::from(v) / 32_768.0
                }
                24 => {
                    let v = if little_endian {
                        ((chunk[2] as i8 as i32) << 16)
                            | ((chunk[1] as i32) << 8)
                            | (chunk[0] as i32)
                    } else {
                        ((chunk[0] as i8 as i32) << 16)
                            | ((chunk[1] as i32) << 8)
                            | (chunk[2] as i32)
                    };
                    (v as f32) / 8_388_608.0
                }
                32 => {
                    let b = [chunk[0], chunk[1], chunk[2], chunk[3]];
                    let v = if little_endian {
                        i32::from_le_bytes(b)
                    } else {
                        i32::from_be_bytes(b)
                    };
                    (v as f64 / 2_147_483_648.0) as f32
                }
                _ => return Err(format!("Unsupported integer PCM bit depth {bits}")),
            }
        };
        // Normalized IEEE-754 full-scale PCM amplitude domain [-1.0, +1.0].
        out.push(sample.clamp(-1.0, 1.0));
    }
    Ok(())
}

impl StreamingAudioReader {
    fn has_audio(&self) -> bool {
        !matches!(self, Self::None)
    }

    fn sample_rate(&self) -> u32 {
        match self {
            Self::None => 0,
            Self::Mp4 { sample_rate, .. }
            | Self::Mkv { sample_rate, .. }
            | Self::Flv { sample_rate, .. } => *sample_rate,
        }
    }

    fn channels(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Mp4 { channels, .. }
            | Self::Mkv { channels, .. }
            | Self::Flv { channels, .. } => *channels,
        }
    }

    fn total_packets(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Mp4 { track, .. } => track.sizes.len(),
            Self::Mkv { spans, .. } => spans.len(),
            Self::Flv { tags, .. } => tags.len(),
        }
    }

    /// Decode the next bounded chunk of interleaved `f32` PCM samples.
    fn next_chunk(&mut self, max_packets: usize) -> R<Option<Vec<f32>>> {
        let batch_limit = max_packets.max(1);
        match self {
            Self::None => Ok(None),
            Self::Mp4 {
                file,
                track,
                next_idx,
                decoder,
                ..
            } => {
                if *next_idx >= track.sizes.len() {
                    return Ok(None);
                }
                let end = next_idx.saturating_add(batch_limit).min(track.sizes.len());
                let mut pcm = Vec::new();
                match decoder {
                    Mp4AudioDecoderState::Aac(dec) => {
                        for idx in *next_idx..end {
                            let sample = mp4::read_sample(file, track, idx)?;
                            dec.decode_frame(&sample, &mut pcm)?;
                        }
                    }
                    Mp4AudioDecoderState::Ac3(dec) => {
                        for idx in *next_idx..end {
                            let sample = mp4::read_sample(file, track, idx)?;
                            dec.decode_chunk(&sample, &mut pcm)?;
                        }
                    }
                    Mp4AudioDecoderState::Flac { header } => {
                        let mut packets = Vec::with_capacity(end - *next_idx);
                        for idx in *next_idx..end {
                            packets.push(mp4::read_sample(file, track, idx)?);
                        }
                        let decoded = flac_codec::decode_flac_packets(header, &packets)?;
                        pcm = decoded.samples;
                    }
                    Mp4AudioDecoderState::Pcm { bps, le, is_float } => {
                        for idx in *next_idx..end {
                            let raw = mp4::read_sample(file, track, idx)?;
                            decode_pcm_bytes_to_f32(
                                &raw,
                                (*bps * 8) as u16,
                                *le,
                                *is_float,
                                &mut pcm,
                            )?;
                        }
                    }
                }
                *next_idx = end;
                Ok(Some(pcm))
            }
            Self::Mkv {
                file,
                spans,
                next_idx,
                decoder,
                scratch,
                ..
            } => {
                if *next_idx >= spans.len() {
                    return Ok(None);
                }
                let mut pcm = Vec::new();
                match decoder {
                    MkvAudioDecoderState::Aac(dec) => {
                        let end = next_idx.saturating_add(batch_limit).min(spans.len());
                        for span in &spans[*next_idx..end] {
                            mkv::read_mkv_block_span(file, span, scratch)?;
                            dec.decode_frame(scratch, &mut pcm)?;
                        }
                        *next_idx = end;
                    }
                    MkvAudioDecoderState::Ac3(dec) => {
                        let end = next_idx.saturating_add(batch_limit).min(spans.len());
                        for span in &spans[*next_idx..end] {
                            mkv::read_mkv_block_span(file, span, scratch)?;
                            dec.decode_chunk(scratch, &mut pcm)?;
                        }
                        *next_idx = end;
                    }
                    MkvAudioDecoderState::Flac { codec_private } => {
                        let end = next_idx.saturating_add(batch_limit).min(spans.len());
                        let mut packets = Vec::with_capacity(end - *next_idx);
                        for span in &spans[*next_idx..end] {
                            mkv::read_mkv_block_span(file, span, scratch)?;
                            packets.push(scratch.clone());
                        }
                        let decoded = flac_codec::decode_flac_packets(codec_private, &packets)?;
                        pcm = decoded.samples;
                        *next_idx = end;
                    }
                    MkvAudioDecoderState::Vorbis { codec_private } => {
                        // Vorbis maintains overlap-add window state across consecutive packets,
                        // so decode each bounded slice only when Vorbis headers are present.
                        let end = spans.len();
                        let mut packets = Vec::with_capacity(end - *next_idx);
                        for span in &spans[*next_idx..end] {
                            mkv::read_mkv_block_span(file, span, scratch)?;
                            packets.push(scratch.clone());
                        }
                        let decoded = if let Some(headers) =
                            split_xiph_laced(codec_private).filter(|h| h.len() >= 3)
                        {
                            ogg_codec::decode_vorbis_packets(
                                headers[0], headers[1], headers[2], &packets, None,
                            )?
                        } else if packets.len() >= 4 {
                            ogg_codec::decode_vorbis_packets(
                                &packets[0],
                                &packets[1],
                                &packets[2],
                                &packets[3..],
                                None,
                            )?
                        } else {
                            return Err(
                                "Matroska Vorbis track carries insufficient header/audio packets"
                                    .into(),
                            );
                        };
                        pcm = decoded.samples;
                        *next_idx = end;
                    }
                    MkvAudioDecoderState::Opus { codec_private } => {
                        let end = next_idx.saturating_add(batch_limit).min(spans.len());
                        let mut packets = Vec::with_capacity(end - *next_idx);
                        for span in &spans[*next_idx..end] {
                            mkv::read_mkv_block_span(file, span, scratch)?;
                            packets.push(scratch.clone());
                        }
                        let decoded = if codec_private.starts_with(b"OpusHead") {
                            opus_codec::decode_opus_packets(codec_private, &packets, None)?
                        } else {
                            return Err(
                                "Matroska Opus track is missing OpusHead CodecPrivate".into()
                            );
                        };
                        pcm = decoded.samples;
                        *next_idx = end;
                    }
                    MkvAudioDecoderState::Pcm {
                        bits,
                        big_endian,
                        is_float,
                    } => {
                        let end = next_idx.saturating_add(batch_limit).min(spans.len());
                        for span in &spans[*next_idx..end] {
                            mkv::read_mkv_block_span(file, span, scratch)?;
                            decode_pcm_bytes_to_f32(
                                scratch,
                                *bits,
                                !*big_endian,
                                *is_float,
                                &mut pcm,
                            )?;
                        }
                        *next_idx = end;
                    }
                }
                Ok(Some(pcm))
            }
            Self::Flv {
                file,
                tags,
                next_idx,
                decoder,
                scratch,
                ..
            } => {
                if *next_idx >= tags.len() {
                    return Ok(None);
                }
                let end = next_idx.saturating_add(batch_limit).min(tags.len());
                let mut pcm = Vec::new();
                for tag in &tags[*next_idx..end] {
                    scratch.resize(tag.data_len, 0);
                    file.seek(SeekFrom::Start(tag.data_offset))
                        .map_err(|e| format!("Seek FLV audio tag: {e}"))?;
                    file.read_exact(scratch)
                        .map_err(|e| format!("Read FLV audio tag: {e}"))?;
                    match decoder {
                        FlvAudioDecoderState::Aac(dec) => {
                            dec.decode_frame(scratch, &mut pcm)?;
                        }
                        FlvAudioDecoderState::Pcm {
                            bits,
                            little_endian,
                        } => {
                            decode_pcm_bytes_to_f32(
                                scratch,
                                *bits,
                                *little_endian,
                                false,
                                &mut pcm,
                            )?;
                        }
                    }
                }
                *next_idx = end;
                Ok(Some(pcm))
            }
        }
    }
}

struct StreamingMediaSource {
    width: u32,
    height: u32,
    video: StreamingVideoReader,
    audio: StreamingAudioReader,
}

fn open_streaming_media_source(source: &Path) -> R<StreamingMediaSource> {
    if !source.is_file() {
        return Err(format!("Media source '{}' was not found", source.display()));
    }
    match detect_source_container(source)? {
        SourceContainerKind::Mkv => open_mkv_streaming_source(source),
        SourceContainerKind::Flv => open_flv_streaming_source(source),
        SourceContainerKind::Mp4 => open_mp4_streaming_source(source),
    }
}

fn open_mp4_streaming_source(source: &Path) -> R<StreamingMediaSource> {
    let tracks = mp4::read_tracks(source)?;
    let video_track = tracks
        .iter()
        .find(|t| t.is_video())
        .cloned()
        .ok_or_else(|| format!("Source '{}' carries no video track", source.display()))?;
    if video_track.sizes.is_empty() {
        return Err(format!(
            "Source '{}' yielded zero video frames",
            source.display()
        ));
    }
    let width = video_track.width;
    let height = video_track.height;
    let avcc_decoder = if !video_track.avcc_record.is_empty() {
        Some(BaselineH264Decoder::from_avcc(&video_track.avcc_record)?)
    } else {
        None
    };
    let video_file = fs::File::open(source)
        .map_err(|e| format!("Cannot open source '{}': {e}", source.display()))?;
    let sample_timings = build_mp4_sample_timings(&video_track);

    let audio = if let Some(audio_track) = tracks.iter().find(|t| !t.is_video()).cloned() {
        if audio_track.sizes.is_empty() {
            StreamingAudioReader::None
        } else {
            let sample_rate = if audio_track.sample_rate > 0 {
                audio_track.sample_rate
            } else {
                48_000
            };
            let channels = (audio_track.channels as usize).max(1);
            let decoder = if audio_track.codec == "mp4a" {
                Mp4AudioDecoderState::Aac(aac_lc::AacLcStreamDecoder::new(channels, sample_rate)?)
            } else if audio_track.is_ac3 || audio_track.codec == "ac-3" {
                Mp4AudioDecoderState::Ac3(ac3::Ac3StreamDecoder::new())
            } else if audio_track.codec.eq_ignore_ascii_case("flac") {
                if audio_track.avcc_record.is_empty() {
                    return Err(format!(
                        "MP4 source '{}' carries FLAC audio without dfLa STREAMINFO header",
                        source.display()
                    ));
                }
                let mut header = Vec::with_capacity(4 + audio_track.avcc_record.len());
                if !audio_track.avcc_record.starts_with(b"fLaC") {
                    header.extend_from_slice(b"fLaC");
                }
                header.extend_from_slice(&audio_track.avcc_record);
                Mp4AudioDecoderState::Flac { header }
            } else if matches!(
                audio_track.codec.as_str(),
                "lpcm" | "sowt" | "twos" | "in24" | "in32" | "fl32"
            ) {
                let (bps, is_float) = match audio_track.codec.as_str() {
                    "in24" => (3usize, false),
                    "in32" => (4usize, false),
                    "fl32" => (4usize, true),
                    _ => (2usize, false),
                };
                let le = audio_track.pcm_little_endian
                    || matches!(audio_track.codec.as_str(), "sowt" | "lpcm");
                Mp4AudioDecoderState::Pcm { bps, le, is_float }
            } else {
                return Err(format!(
                    "MP4 source '{}' carries unsupported audio codec {:?}",
                    source.display(),
                    audio_track.codec
                ));
            };
            let audio_file = fs::File::open(source)
                .map_err(|e| format!("Cannot open source '{}': {e}", source.display()))?;
            StreamingAudioReader::Mp4 {
                file: audio_file,
                track: audio_track,
                sample_rate,
                channels,
                next_idx: 0,
                decoder,
            }
        }
    } else {
        StreamingAudioReader::None
    };

    Ok(StreamingMediaSource {
        width,
        height,
        video: StreamingVideoReader::Mp4 {
            file: video_file,
            track: video_track,
            sample_timings,
            next_idx: 0,
            avcc_decoder,
        },
        audio,
    })
}

/// Extract per-decode-sample `(pts_us, duration_us)` from an MP4 video track's
/// `timescale`, `stts`, and `ctts` tables with exact rounded microsecond math.
fn build_mp4_sample_timings(track: &mp4::Mp4Track) -> Vec<(u64, u64)> {
    let count = track.sizes.len();
    if count == 0 || track.timescale == 0 {
        return vec![(0, 0); count];
    }
    let ts = u128::from(track.timescale);
    let ticks_to_us =
        |ticks: u64| -> u64 { ((u128::from(ticks) * 1_000_000 + ts / 2) / ts) as u64 };
    if let Ok(timeline) = track.presentation_timeline() {
        let mut timings = vec![(0u64, 0u64); count];
        for sample in &timeline.samples {
            if sample.decode_index < count {
                let start_us = ticks_to_us(sample.pts);
                let end_us = ticks_to_us(sample.pts.saturating_add(sample.duration));
                let dur_us = end_us.saturating_sub(start_us);
                timings[sample.decode_index] = (start_us, dur_us);
            }
        }
        return timings;
    }
    // Fallback if ctts/duration metadata overflows: accumulate stts sample deltas directly.
    let mut timings = Vec::with_capacity(count);
    let mut dts = 0u64;
    for idx in 0..count {
        let delta = u64::from(
            track
                .sample_durations
                .get(idx)
                .copied()
                .unwrap_or(track.sample_delta),
        );
        let start_us = ticks_to_us(dts);
        let end_us = ticks_to_us(dts.saturating_add(delta));
        timings.push((start_us, end_us.saturating_sub(start_us)));
        dts = dts.saturating_add(delta);
    }
    timings
}

fn open_mkv_streaming_source(source: &Path) -> R<StreamingMediaSource> {
    let index = mkv::index_mkv_media(source)?;
    let video_track = index
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .cloned()
        .ok_or_else(|| format!("MKV source '{}' carries no video track", source.display()))?;
    let video_spans: Vec<mkv::MkvBlockSpan> = index
        .blocks
        .iter()
        .filter(|b| b.track_number == video_track.track_number)
        .cloned()
        .collect();
    if video_spans.is_empty() {
        return Err(format!(
            "MKV source '{}' yielded zero video frames",
            source.display()
        ));
    }

    let video_decoder = match video_track.codec_id.as_str() {
        "V_MPEG4/ISO/AVC" => {
            if !video_track.codec_private.is_empty() {
                MkvVideoDecoderState::H264Avcc(BaselineH264Decoder::from_avcc(
                    &video_track.codec_private,
                )?)
            } else {
                MkvVideoDecoderState::H264AnnexB
            }
        }
        "V_FFV1" => MkvVideoDecoderState::Ffv1 {
            codec_private: video_track.codec_private.clone(),
            width: video_track.width as usize,
            height: video_track.height as usize,
        },
        "V_VP8" => MkvVideoDecoderState::Vp8,
        other => {
            return Err(format!(
                "MKV source '{}' carries unsupported video codec {other:?}",
                source.display()
            ));
        }
    };

    let video_file = fs::File::open(source)
        .map_err(|e| format!("Cannot open MKV source '{}': {e}", source.display()))?;

    let audio = if let Some(audio_track) = index.tracks.iter().find(|t| t.track_type == 2).cloned()
    {
        let audio_spans: Vec<mkv::MkvBlockSpan> = index
            .blocks
            .iter()
            .filter(|b| b.track_number == audio_track.track_number)
            .cloned()
            .collect();
        if audio_spans.is_empty() {
            StreamingAudioReader::None
        } else {
            let mut sample_rate = if audio_track.sample_rate > 0 {
                audio_track.sample_rate
            } else {
                48_000
            };
            let mut channels = usize::from(audio_track.channels.max(1));
            let decoder = match audio_track.codec_id.as_str() {
                "A_AAC" => {
                    if !audio_track.codec_private.is_empty() {
                        if let Ok((sr, ch)) =
                            aac_lc::validate_aac_lc_config(&audio_track.codec_private)
                        {
                            sample_rate = sr;
                            channels = usize::from(ch);
                        }
                    }
                    MkvAudioDecoderState::Aac(aac_lc::AacLcStreamDecoder::new(
                        channels,
                        sample_rate,
                    )?)
                }
                "A_AC3" => MkvAudioDecoderState::Ac3(ac3::Ac3StreamDecoder::new()),
                "A_FLAC" => {
                    if audio_track.codec_private.is_empty() {
                        return Err(format!(
                            "MKV source '{}' carries A_FLAC track without STREAMINFO CodecPrivate",
                            source.display()
                        ));
                    }
                    MkvAudioDecoderState::Flac {
                        codec_private: audio_track.codec_private.clone(),
                    }
                }
                "A_VORBIS" => MkvAudioDecoderState::Vorbis {
                    codec_private: audio_track.codec_private.clone(),
                },
                "A_OPUS" => {
                    sample_rate = 48_000;
                    MkvAudioDecoderState::Opus {
                        codec_private: audio_track.codec_private.clone(),
                    }
                }
                "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE" => {
                    let is_float = audio_track.codec_id == "A_PCM/FLOAT/IEEE";
                    let big_endian = audio_track.codec_id == "A_PCM/INT/BIG";
                    let bits = if audio_track.bit_depth > 0 {
                        audio_track.bit_depth
                    } else if is_float {
                        32
                    } else {
                        16
                    };
                    MkvAudioDecoderState::Pcm {
                        bits,
                        big_endian,
                        is_float,
                    }
                }
                other => {
                    return Err(format!(
                        "MKV source '{}' carries unsupported audio codec {other:?}",
                        source.display()
                    ));
                }
            };
            let audio_file = fs::File::open(source)
                .map_err(|e| format!("Cannot open MKV source '{}': {e}", source.display()))?;
            StreamingAudioReader::Mkv {
                file: audio_file,
                spans: audio_spans,
                sample_rate,
                channels,
                next_idx: 0,
                decoder,
                scratch: Vec::new(),
            }
        }
    } else {
        StreamingAudioReader::None
    };

    let base_pts_us = video_spans
        .first()
        .map_or(0, |s| s.pts_ms.saturating_mul(1_000));
    let default_duration_us = video_track.default_duration_ns / 1_000;
    Ok(StreamingMediaSource {
        width: video_track.width,
        height: video_track.height,
        video: StreamingVideoReader::Mkv {
            file: video_file,
            spans: video_spans,
            base_pts_us,
            default_duration_us,
            next_idx: 0,
            decoder: video_decoder,
            scratch: Vec::new(),
        },
        audio,
    })
}

fn open_flv_streaming_source(source: &Path) -> R<StreamingMediaSource> {
    let idx = index_flv_media(source)?;
    let video_decoder = BaselineH264Decoder::from_avcc(&idx.avcc_record)?;
    let video_file = fs::File::open(source)
        .map_err(|e| format!("Cannot open FLV source '{}': {e}", source.display()))?;
    let audio = match idx.audio_codec {
        Some(10) if !idx.audio_tags.is_empty() => {
            let audio_file = fs::File::open(source)
                .map_err(|e| format!("Cannot open FLV source '{}': {e}", source.display()))?;
            StreamingAudioReader::Flv {
                file: audio_file,
                tags: idx.audio_tags,
                sample_rate: idx.audio_sample_rate,
                channels: idx.audio_channels,
                next_idx: 0,
                decoder: FlvAudioDecoderState::Aac(aac_lc::AacLcStreamDecoder::new(
                    idx.audio_channels,
                    idx.audio_sample_rate,
                )?),
                scratch: Vec::new(),
            }
        }
        Some(fmt @ (0 | 3)) if !idx.audio_tags.is_empty() => {
            let audio_file = fs::File::open(source)
                .map_err(|e| format!("Cannot open FLV source '{}': {e}", source.display()))?;
            StreamingAudioReader::Flv {
                file: audio_file,
                tags: idx.audio_tags,
                sample_rate: idx.audio_sample_rate,
                channels: idx.audio_channels,
                next_idx: 0,
                decoder: FlvAudioDecoderState::Pcm {
                    bits: idx.audio_bits,
                    little_endian: fmt == 3,
                },
                scratch: Vec::new(),
            }
        }
        _ => StreamingAudioReader::None,
    };

    let base_pts_us = idx
        .video_tags
        .first()
        .map_or(0, |t| t.pts_ms.saturating_mul(1_000));
    Ok(StreamingMediaSource {
        width: idx.width,
        height: idx.height,
        video: StreamingVideoReader::Flv {
            file: video_file,
            tags: idx.video_tags,
            base_pts_us,
            next_idx: 0,
            decoder: video_decoder,
            scratch: Vec::new(),
        },
        audio,
    })
}

/// Plan complete scaling and optional center-crop geometry for `(src_w, src_h)`
/// targeting `(target_w, target_h)` under `scaling_mode`.
pub fn plan_output_geometry(
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
    scaling_mode: &str,
) -> PlannedScaleGeometry {
    plan_scale_geometry(src_w, src_h, target_w, target_h, scaling_mode)
}

/// Compute output dimensions for `(src_w, src_h)` given profile `(target_w, target_h, scaling_mode)`.
#[allow(dead_code)]
pub fn plan_output_dimensions(
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
    scaling_mode: &str,
) -> (u32, u32) {
    let plan = plan_output_geometry(src_w, src_h, target_w, target_h, scaling_mode);
    (plan.output_width, plan.output_height)
}

fn remap_audio_channels(input: &[f32], in_channels: usize, out_channels: usize) -> Vec<f32> {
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
            // Normalized full-scale PCM amplitude domain [-1.0, +1.0].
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
                // Normalized full-scale PCM amplitude domain [-1.0, +1.0].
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

fn resample_pcm_linear(input: &[f32], channels: usize, src_rate: u32, dst_rate: u32) -> Vec<f32> {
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

fn resolve_worker_count(
    requested_workers: Option<usize>,
    resource_mode: &str,
) -> R<(usize, ResourceMode)> {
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
                // R16: Standard mode targets 50% of system capacity; R4:
                // multicore CPU baseline never defaults to 1 worker when
                // more than one usable core is available.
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

/// Stream file bytes through a runtime-configured buffer to compute `(bytes, sha256_hex)`
/// without loading the encoded output into resident RAM.
fn stream_file_sha256(path: &Path, buffer_bytes: usize) -> R<(u64, String)> {
    let cap = buffer_bytes.max(1);
    let mut file = fs::File::open(path)
        .map_err(|e| format!("Cannot inspect encoded output '{}': {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = Vec::new();
    buf.try_reserve_exact(cap).map_err(|_| {
        format!(
            "custom_capture_profiles: insufficient memory to allocate digest I/O buffer of {cap} bytes"
        )
    })?;
    buf.resize(cap, 0);
    let mut total = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Cannot read encoded output '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    Ok((total, format!("{:x}", hasher.finalize())))
}

/// Resolve the video frame batch size according to R16 memory policy and any
/// explicit user override, with zero artificial batch caps:
/// - In YOLO mode, software batch caps and resident memory ceilings are lifted;
///   automatic mode batches all `total_video_frames` without throttling, and an
///   explicit `requested_batch_frames` is honored directly.
/// - In Standard/Performance modes, an explicit `requested_batch_frames` is
///   honored whenever it fits within `resident_ceiling` (refusing cleanly when
///   it exceeds R16 memory headroom), and automatic mode scales with
///   `workers * 2` bounded only by `max_by_mem` and `total_video_frames`.
#[allow(clippy::too_many_arguments)]
fn choose_video_batch_frames(
    mem_policy: MemoryPolicy,
    mode: ResourceMode,
    workers: usize,
    total_video_frames: usize,
    resident_ceiling: u64,
    retained_bytes: u64,
    per_worker_bytes: u64,
    requested_batch_frames: Option<usize>,
) -> R<usize> {
    let total = total_video_frames.max(1);
    let explicit = requested_batch_frames.filter(|&n| n > 0);
    if mem_policy == MemoryPolicy::Yolo {
        return Ok(explicit.map_or(total, |req| req.min(total).max(1)));
    }
    let headroom = resident_ceiling.saturating_sub(retained_bytes);
    let max_by_mem = (headroom / per_worker_bytes.max(1)) as usize;
    if max_by_mem == 0 {
        return Err(format!(
            "custom_capture_profiles: resident memory ceiling ({resident_ceiling} bytes) cannot admit a single frame working set ({per_worker_bytes} bytes) in {} mode",
            mode.key()
        ));
    }
    if let Some(req) = explicit {
        let effective = req.min(total).max(1);
        if effective > max_by_mem {
            let needed =
                retained_bytes.saturating_add(per_worker_bytes.saturating_mul(effective as u64));
            return Err(format!(
                "custom_capture_profiles: requested batch_frames ({effective}) requires {needed} bytes ({effective} frame(s) x {per_worker_bytes} bytes + {retained_bytes} retained bytes), exceeding resident memory ceiling of {resident_ceiling} bytes in {} mode",
                mode.key()
            ));
        }
        return Ok(effective);
    }
    let worker_target = workers.saturating_mul(2).max(1);
    Ok(max_by_mem.min(worker_target).min(total).max(1))
}

/// Resolve the audio packet chunk size: honors any explicit positive override
/// without a ceiling, lifts the default batch cap in YOLO auto mode, and uses
/// `DEFAULT_AUDIO_PACKET_BATCH` in Standard/Performance auto mode.
fn choose_audio_packet_batch(
    mem_policy: MemoryPolicy,
    total_audio_packets: usize,
    requested_audio_packet_batch: Option<usize>,
) -> usize {
    if let Some(req) = requested_audio_packet_batch.filter(|&n| n > 0) {
        return req;
    }
    if mem_policy == MemoryPolicy::Yolo {
        total_audio_packets.max(1)
    } else {
        DEFAULT_AUDIO_PACKET_BATCH
    }
}

/// Check whether GPU/accelerator probing is explicitly blocked by environment
/// (e.g. `CUDA_VISIBLE_DEVICES=""` or `"-1"`).
fn env_disables_accelerators() -> bool {
    std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|v| v.is_empty() || v == "-1")
}

struct BatchScaleTelemetry {
    device_id: String,
    engine: String,
    threads: usize,
    bytes_processed: u64,
    host_device_transfers: u64,
    fallback_used: bool,
    fallback_reason: Option<String>,
    elapsed_us: u64,
    peak_admitted_bytes: u64,
    workers_admitted: usize,
}

impl BatchScaleTelemetry {
    fn initial(topology: &ComputeTopology, workers: usize, retained_bytes: u64) -> Self {
        let (fallback_used, fallback_reason) = if !topology.accelerators_enabled {
            (true, Some("accelerators disabled by policy".to_owned()))
        } else if env_disables_accelerators() {
            (
                true,
                Some("accelerators disabled by CUDA_VISIBLE_DEVICES; CPU baseline".to_owned()),
            )
        } else {
            (false, None)
        };
        Self {
            device_id: "cpu:0".to_owned(),
            engine: if workers > 1 {
                "cpu-multicore".to_owned()
            } else {
                "cpu-single".to_owned()
            },
            threads: workers,
            bytes_processed: 0,
            host_device_transfers: 0,
            fallback_used,
            fallback_reason,
            elapsed_us: 0,
            peak_admitted_bytes: retained_bytes,
            workers_admitted: workers,
        }
    }

    fn merge_cpu_receipt(
        &mut self,
        receipt: &ExecReceipt,
        admitted_bytes: u64,
        workers_admitted: usize,
        batch_frame_bytes: u64,
        fallback_note: Option<String>,
    ) {
        self.device_id = receipt.device_id.clone();
        self.engine = receipt.engine.clone();
        self.threads = self.threads.max(receipt.threads);
        self.bytes_processed = self.bytes_processed.saturating_add(batch_frame_bytes);
        self.elapsed_us = self.elapsed_us.saturating_add(receipt.elapsed_us);
        self.peak_admitted_bytes = self.peak_admitted_bytes.max(admitted_bytes);
        self.workers_admitted = self.workers_admitted.max(workers_admitted);
        if receipt.fallback_used || fallback_note.is_some() {
            self.fallback_used = true;
            if self.fallback_reason.is_none() {
                self.fallback_reason = fallback_note.or_else(|| receipt.fallback_reason.clone());
            }
        }
    }
}

/// Try compatible hardware acceleration for exact 2x bicubic non-cropped scaling
/// via `crate::accelerator::process_channels`, returning `Ok(Some((frame, device, bytes, elapsed_us)))`
/// only when a real hardware device actually executed the frame.
fn try_accelerate_scale_frame(
    frame: &Frame,
    plan: PlannedScaleGeometry,
    filter: &str,
    topology: &ComputeTopology,
) -> Option<(Frame, String, String, u64, u64)> {
    if !topology.accelerators_enabled || env_disables_accelerators() {
        return None;
    }
    // Product accelerator kernel supports exact 2x bicubic non-cropped scaling.
    let is_2x_uncropped = plan.crop_x == 0
        && plan.crop_y == 0
        && plan.scaled_width == plan.output_width
        && plan.scaled_height == plan.output_height
        && plan.output_width == frame.width.saturating_mul(2)
        && plan.output_height == frame.height.saturating_mul(2)
        && matches!(filter, "bicubic" | "lanczos");
    if !is_2x_uncropped || !crate::accelerator::hardware_selected() {
        return None;
    }
    let start = Instant::now();
    let w = frame.width as usize;
    let h = frame.height as usize;
    let plane = w.checked_mul(h)?;
    let mut chw = Vec::new();
    chw.try_reserve_exact(plane.checked_mul(3)?).ok()?;
    for ch in 0..3 {
        let src_offset = 2 - ch; // BGRA -> planar RGB
        for px in frame.bgra.chunks_exact(4) {
            chw.push(f32::from(px[src_offset]));
        }
    }
    let (out_chw, receipt) = crate::accelerator::process_channels(&chw, w, h, 2, 3).ok()?;
    let backend = receipt["backend"].as_str().unwrap_or("cpu");
    if backend == "cpu" {
        return None;
    }
    let dw = plan.output_width as usize;
    let dh = plan.output_height as usize;
    let out_plane = dw.checked_mul(dh)?;
    if out_chw.len() != out_plane * 3 {
        return None;
    }
    let mut bgra = vec![255u8; out_plane * 4];
    for idx in 0..out_plane {
        // 8-bit unsigned channel range [u8::MIN, u8::MAX] = [0, 255].
        bgra[idx * 4] = out_chw[2 * out_plane + idx].round().clamp(0.0, 255.0) as u8;
        bgra[idx * 4 + 1] = out_chw[out_plane + idx].round().clamp(0.0, 255.0) as u8;
        bgra[idx * 4 + 2] = out_chw[idx].round().clamp(0.0, 255.0) as u8;
        bgra[idx * 4 + 3] = 255;
    }
    let out_frame =
        Frame::from_bgra(plan.output_width, plan.output_height, frame.pts_ms, bgra).ok()?;
    let device_id = receipt["device"].as_str().unwrap_or(backend).to_owned();
    let engine = format!("{backend}-accelerator");
    let bytes = (frame.bgra.len() + out_frame.bgra.len()) as u64;
    Some((
        out_frame,
        device_id,
        engine,
        bytes,
        start.elapsed().as_micros() as u64,
    ))
}

fn scale_batch_admitted(
    batch: &[TimedVideoFrame],
    plan: PlannedScaleGeometry,
    filter: &str,
    topology: &ComputeTopology,
    requested_workers: usize,
    per_worker_bytes: u64,
    retained_bytes: u64,
    telemetry: &mut BatchScaleTelemetry,
) -> R<Vec<TimedVideoFrame>> {
    if batch.is_empty() {
        return Ok(Vec::new());
    }
    let identity = batch[0].frame.width == plan.output_width
        && batch[0].frame.height == plan.output_height
        && plan.scaled_width == plan.output_width
        && plan.scaled_height == plan.output_height
        && plan.crop_x == 0
        && plan.crop_y == 0;
    if identity {
        let bytes: u64 = batch.iter().map(|f| f.frame.bgra.len() as u64).sum();
        telemetry.bytes_processed = telemetry.bytes_processed.saturating_add(bytes);
        return Ok(batch.to_vec());
    }

    // Attempt compatible hardware acceleration on the first frame when enabled.
    let mut accel_fallback_note: Option<String> = None;
    if topology.accelerators_enabled && !env_disables_accelerators() {
        if let Some((first_out, dev_id, eng, first_bytes, first_us)) =
            try_accelerate_scale_frame(&batch[0].frame, plan, filter, topology)
        {
            let mut out = Vec::with_capacity(batch.len());
            out.push(TimedVideoFrame {
                frame: first_out,
                pts_us: batch[0].pts_us,
                duration_us: batch[0].duration_us,
            });
            let mut total_bytes = first_bytes;
            let mut total_us = first_us;
            let mut transfers = 2u64;
            let mut all_hw = true;
            for item in &batch[1..] {
                if let Some((scaled, _, _, b, us)) =
                    try_accelerate_scale_frame(&item.frame, plan, filter, topology)
                {
                    out.push(TimedVideoFrame {
                        frame: scaled,
                        pts_us: item.pts_us,
                        duration_us: item.duration_us,
                    });
                    total_bytes = total_bytes.saturating_add(b);
                    total_us = total_us.saturating_add(us);
                    transfers = transfers.saturating_add(2);
                } else {
                    all_hw = false;
                    break;
                }
            }
            if all_hw {
                telemetry.device_id = dev_id;
                telemetry.engine = eng;
                telemetry.bytes_processed = telemetry.bytes_processed.saturating_add(total_bytes);
                telemetry.host_device_transfers =
                    telemetry.host_device_transfers.saturating_add(transfers);
                telemetry.elapsed_us = telemetry.elapsed_us.saturating_add(total_us);
                telemetry.fallback_used = false;
                telemetry.fallback_reason = None;
                return Ok(out);
            }
            accel_fallback_note = Some(
                "hardware accelerator declined batch frame; deterministic multicore CPU fallback"
                    .to_owned(),
            );
        } else {
            let reason = if crate::accelerator::hardware_selected() {
                "scaling geometry/filter uses deterministic multicore CPU kernel"
            } else {
                "no compatible hardware accelerator available; deterministic multicore CPU fallback"
            };
            accel_fallback_note = Some(reason.to_owned());
        }
    }

    let filter_owned = filter.to_owned();
    let (results, receipt, admission) = parallel_map_admitted(
        topology,
        "custom_capture_profiles_scale",
        requested_workers,
        per_worker_bytes,
        retained_bytes,
        batch,
        |item| {
            scale_bgra_frame_with_plan(&item.frame, plan, &filter_owned).map(|frame| {
                TimedVideoFrame {
                    frame,
                    pts_us: item.pts_us,
                    duration_us: item.duration_us,
                }
            })
        },
    )?;
    let scaled: Vec<TimedVideoFrame> = results.into_iter().collect::<R<Vec<_>>>()?;
    let batch_bytes: u64 = batch
        .iter()
        .zip(scaled.iter())
        .map(|(s, d)| (s.frame.bgra.len() + d.frame.bgra.len()) as u64)
        .sum();
    telemetry.merge_cpu_receipt(
        &receipt,
        admission.admitted_bytes,
        admission.workers_admitted,
        batch_bytes,
        accel_fallback_note,
    );
    Ok(scaled)
}

fn avcc_extract_sps_pps(avcc: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if avcc.len() < 7 || avcc[0] != 1 {
        return out;
    }
    let mut pos = 5usize;
    let num_sps = usize::from(avcc[pos] & 0x1F);
    pos += 1;
    for _ in 0..num_sps {
        if pos + 2 > avcc.len() {
            return out;
        }
        let len = usize::from(u16::from_be_bytes([avcc[pos], avcc[pos + 1]]));
        pos += 2;
        if pos + len > avcc.len() {
            return out;
        }
        out.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    if pos >= avcc.len() {
        return out;
    }
    let num_pps = usize::from(avcc[pos]);
    pos += 1;
    for _ in 0..num_pps {
        if pos + 2 > avcc.len() {
            return out;
        }
        let len = usize::from(u16::from_be_bytes([avcc[pos], avcc[pos + 1]]));
        pos += 2;
        if pos + len > avcc.len() {
            return out;
        }
        out.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    out
}

fn length_prefixed_to_annex_b(sample: &[u8], param_sets: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 64);
    for ps in param_sets {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(ps);
    }
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        pos += 4;
        if len == 0 || pos + len > sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[pos..pos + len]);
        pos += len;
    }
    out
}

enum LiveStreamVideoEncoder {
    H264(RealH264Encoder),
    Hevc(crate::legacy_footage::hevc::HevcPrecisionIntraEncoder),
    Av1(RealAv1Encoder),
    Vp8(vp8::Vp8Encoder),
}

impl LiveStreamVideoEncoder {
    fn open(profile: &CaptureProfile, width: u32, height: u32) -> R<Self> {
        let fps = profile.fps_rounded().max(1);
        let kf = profile
            .video
            .keyframe_interval_sec
            .saturating_mul(fps)
            .max(1);
        match RecordingVideoCodec::parse(&profile.video.codec)? {
            RecordingVideoCodec::H264
            | RecordingVideoCodec::H264Intra
            | RecordingVideoCodec::AvcIntra => {
                // Quality already validated against ITU-T H.264 clause 7.4.1 (0..=51 at 8-bit).
                let rate_control = match profile.video.rate_control.as_str() {
                    "cbr" => RateControlMode::Cbr,
                    "crf" => RateControlMode::Crf {
                        crf: profile.video.quality,
                    },
                    "cqp" => RateControlMode::Cqp {
                        qp: profile.video.quality,
                    },
                    _ => RateControlMode::Vbr,
                };
                let cfg = H264EncoderConfig {
                    rate_control,
                    keyframe_interval: kf,
                    use_cabac: profile.video.bitstream_profile != "baseline",
                    ..H264EncoderConfig::new(
                        width as usize,
                        height as usize,
                        fps,
                        profile.video.bitrate_kbps.max(1),
                    )
                };
                Ok(Self::H264(RealH264Encoder::with_config(cfg)))
            }
            RecordingVideoCodec::Hevc => {
                let enc = crate::legacy_footage::hevc::HevcPrecisionIntraEncoder::new(
                    width as usize,
                    height as usize,
                    (profile.video.fps_num.max(1), profile.video.fps_den.max(1)),
                    8,
                    disc_library::time_remap::ChromaSubsampling::Yuv420,
                    disc_library::time_remap::ColorMetadata::bt709(),
                )?;
                Ok(Self::Hevc(enc))
            }
            RecordingVideoCodec::Av1 => {
                // AV1 consumes quality directly as its 8-bit base_q_idx
                // quantization index (RealAv1Encoder clamps to 1..=255).
                let q = profile.video.quality;
                Ok(Self::Av1(RealAv1Encoder::new(
                    width as usize,
                    height as usize,
                    fps,
                    q,
                    0,
                )))
            }
            RecordingVideoCodec::Vp8 => Ok(Self::Vp8(vp8::Vp8Encoder::new(
                width as usize,
                height as usize,
                profile.video.quality,
                profile.video.bitrate_kbps.max(1),
            ))),
            other => Err(format!(
                "Live streaming encoder does not support video codec {:?}",
                other.key()
            )),
        }
    }

    fn config_record(&self) -> Option<Vec<u8>> {
        match self {
            Self::H264(enc) => Some(enc.avcc_record()),
            Self::Hevc(enc) => Some(enc.hvcc()),
            Self::Av1(enc) => Some(enc.av1c_record()),
            Self::Vp8(_) => None,
        }
    }

    fn encode_bgra(
        &mut self,
        topology: &ComputeTopology,
        frame: &Frame,
        pts_us: u64,
        force_key: bool,
    ) -> R<(Vec<u8>, bool)> {
        let rgb = bgra_to_rgb24(frame);
        let (y, u, v) = color::rgb24_to_yuv420p(&rgb, frame.width as usize, frame.height as usize)?;
        match self {
            Self::H264(enc) => {
                let (coded, _) = enc.encode_yuv420p(topology, &y, &u, &v, pts_us, force_key);
                Ok((coded.avcc_sample, coded.keyframe))
            }
            Self::Hevc(enc) => {
                let (sample, _) = enc.encode_yuv420p8_hvcc(&y, &u, &v)?;
                Ok((sample, true))
            }
            Self::Av1(enc) => {
                let obu = enc.encode_yuv420p(
                    &y,
                    &u,
                    &v,
                    force_key,
                    true,
                    if force_key { 0xFF } else { 0x01 },
                )?;
                Ok((obu, force_key))
            }
            Self::Vp8(enc) => {
                let bytes = enc.encode_keyframe(&y, &u, &v);
                Ok((bytes, true))
            }
        }
    }
}

enum LiveTransportSink {
    Rtmp(RtmpStreamSink),
    Srt {
        sink: SrtStreamSink,
        aac: Option<AacPcmStream>,
    },
    Rist {
        sink: RistStreamSink,
        aac: Option<AacPcmStream>,
    },
    Whip(WhipStreamSink),
}

struct LiveTransportStats {
    protocol: String,
    endpoint: String,
    wire_bytes: u64,
    packets_sent: u64,
    video_packets_sent: u64,
    audio_packets_sent: u64,
    stream_id: Option<u32>,
}

struct LiveStreamSession {
    protocol: StreamProtocol,
    endpoint_url: String,
    sink: LiveTransportSink,
    encoder: LiveStreamVideoEncoder,
    config_record: Option<Vec<u8>>,
    config_sent: bool,
    video_packets_sent: u64,
    audio_packets_sent: u64,
    audio_pts_ms: u64,
}

impl LiveStreamSession {
    fn connect(
        profile: &CaptureProfile,
        protocol: StreamProtocol,
        endpoint_url: &str,
        width: u32,
        height: u32,
        has_audio: bool,
        connect_timeout: Duration,
    ) -> R<Self> {
        let parsed = Endpoint::parse(endpoint_url)?;
        let tracks = StreamTracks {
            video: true,
            audio: has_audio,
        };
        let fps = profile.fps_rounded().max(1);
        let encoder = LiveStreamVideoEncoder::open(profile, width, height)?;
        let config_record = encoder.config_record();
        let live_codec = match RecordingVideoCodec::parse(&profile.video.codec)? {
            RecordingVideoCodec::Hevc => LiveVideoCodec::Hevc,
            RecordingVideoCodec::Av1 => LiveVideoCodec::Av1,
            _ => LiveVideoCodec::H264,
        };
        let sink = match protocol {
            StreamProtocol::Rtmp | StreamProtocol::Rtmps => {
                let meta = RtmpStreamMetadata {
                    width,
                    height,
                    fps,
                    video_bitrate_kbps: profile.video.bitrate_kbps.max(1),
                    audio_bitrate_kbps: profile.audio.bitrate_kbps.max(1),
                    video_codec: match live_codec {
                        LiveVideoCodec::Hevc => RtmpVideoCodec::Hevc,
                        LiveVideoCodec::Av1 => RtmpVideoCodec::Av1,
                        LiveVideoCodec::H264 => RtmpVideoCodec::H264,
                    },
                };
                let rtmp = RtmpStreamSink::connect_with_metadata(
                    &parsed,
                    tracks,
                    meta,
                    RtmpAudioMode::AacLc,
                    connect_timeout,
                )
                .map_err(|e| format!("{e} (connect timeout {} ms)", connect_timeout.as_millis()))?;
                LiveTransportSink::Rtmp(rtmp)
            }
            StreamProtocol::Srt => {
                let pass = crate::engine_cli::stream_passphrase()
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                let srt =
                    SrtStreamSink::connect_with_passphrase(&parsed, tracks, &pass, connect_timeout)
                        .map_err(|e| {
                            format!("{e} (connect timeout {} ms)", connect_timeout.as_millis())
                        })?;
                let aac = has_audio.then(|| {
                    AacPcmStream::new(AacEncoder::new(
                        48_000,
                        2,
                        profile.audio.bitrate_kbps.max(1),
                    ))
                });
                LiveTransportSink::Srt { sink: srt, aac }
            }
            StreamProtocol::Rist => {
                let pass = crate::engine_cli::stream_passphrase()
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                let rist = RistStreamSink::connect_with_passphrase(
                    &parsed,
                    tracks,
                    &pass,
                    connect_timeout,
                )
                .map_err(|e| format!("{e} (connect timeout {} ms)", connect_timeout.as_millis()))?;
                let aac = has_audio.then(|| {
                    AacPcmStream::new(AacEncoder::new(
                        48_000,
                        2,
                        profile.audio.bitrate_kbps.max(1),
                    ))
                });
                LiveTransportSink::Rist { sink: rist, aac }
            }
            StreamProtocol::Whip => {
                let feedback = Arc::new(Mutex::new(WhipEncoderFeedback::default()));
                let whip = WhipStreamSink::connect_with_codec(
                    &parsed,
                    tracks,
                    live_codec,
                    profile.video.bitrate_kbps.max(1),
                    None,
                    feedback,
                    connect_timeout,
                )
                .map_err(|e| format!("{e} (connect timeout {} ms)", connect_timeout.as_millis()))?;
                LiveTransportSink::Whip(whip)
            }
        };

        Ok(Self {
            protocol,
            endpoint_url: endpoint_url.to_owned(),
            sink,
            encoder,
            config_record,
            config_sent: false,
            video_packets_sent: 0,
            audio_packets_sent: 0,
            audio_pts_ms: 0,
        })
    }

    fn push_video_frame(
        &mut self,
        topology: &ComputeTopology,
        frame: &Frame,
        pts_us: u64,
        force_key: bool,
    ) -> R<()> {
        if !self.config_sent {
            if let Some(cfg) = self.config_record.clone() {
                let pkt = Packet {
                    kind: PacketKind::Config,
                    pts_ms: 0,
                    bytes: cfg,
                };
                match &mut self.sink {
                    LiveTransportSink::Rtmp(s) => s.write_packet(&pkt)?,
                    LiveTransportSink::Srt { sink, .. } => sink.write_packet(&pkt)?,
                    LiveTransportSink::Rist { sink, .. } => sink.write_packet(&pkt)?,
                    LiveTransportSink::Whip(s) => s.write_packet(&pkt)?,
                }
                self.video_packets_sent = self.video_packets_sent.saturating_add(1);
            }
            self.config_sent = true;
        }
        let (sample, keyframe) = self
            .encoder
            .encode_bgra(topology, frame, pts_us, force_key)?;
        let kind = if keyframe {
            PacketKind::KeyFrame
        } else {
            PacketKind::DeltaFrame
        };
        let pts_ms = pts_us / 1_000;
        let payload = match (&self.sink, &self.encoder) {
            (
                LiveTransportSink::Srt { .. } | LiveTransportSink::Rist { .. },
                LiveStreamVideoEncoder::H264(_),
            ) => {
                let ps = if keyframe {
                    self.config_record
                        .as_deref()
                        .map(avcc_extract_sps_pps)
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                length_prefixed_to_annex_b(&sample, &ps)
            }
            _ => sample,
        };
        let pkt = Packet {
            kind,
            pts_ms,
            bytes: payload,
        };
        match &mut self.sink {
            LiveTransportSink::Rtmp(s) => s.write_packet(&pkt)?,
            LiveTransportSink::Srt { sink, .. } => sink.write_packet(&pkt)?,
            LiveTransportSink::Rist { sink, .. } => sink.write_packet(&pkt)?,
            LiveTransportSink::Whip(s) => s.write_packet(&pkt)?,
        }
        self.video_packets_sent = self.video_packets_sent.saturating_add(1);
        Ok(())
    }

    fn push_audio_f32(&mut self, samples: &[f32], in_channels: usize, in_rate: u32) -> R<()> {
        if samples.is_empty() || in_channels == 0 || in_rate == 0 {
            return Ok(());
        }
        // Live RTMP/SRT/RIST/WHIP audio sinks operate on 48 kHz stereo 16-bit LE PCM.
        let stereo = remap_audio_channels(samples, in_channels, 2);
        let stereo_48k = resample_pcm_linear(&stereo, 2, in_rate, 48_000);
        let mut pcm_i16 = Vec::with_capacity(stereo_48k.len());
        let mut pcm_le = Vec::with_capacity(stereo_48k.len() * 2);
        for &s in &stereo_48k {
            // Scale normalized full-scale PCM [-1.0, +1.0] to signed 16-bit integer (i16::MAX = 32767).
            let v = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
            pcm_i16.push(v);
            pcm_le.extend_from_slice(&v.to_le_bytes());
        }
        let duration_ms = ((stereo_48k.len() / 2) as u64 * 1_000) / 48_000;
        let pts_ms = self.audio_pts_ms;
        self.audio_pts_ms = self.audio_pts_ms.saturating_add(duration_ms.max(1));

        match &mut self.sink {
            LiveTransportSink::Rtmp(s) => {
                s.write_packet(&Packet {
                    kind: PacketKind::Audio,
                    pts_ms,
                    bytes: pcm_le,
                })?;
                self.audio_packets_sent = self.audio_packets_sent.saturating_add(1);
            }
            LiveTransportSink::Whip(s) => {
                s.write_packet(&Packet {
                    kind: PacketKind::Audio,
                    pts_ms,
                    bytes: pcm_le,
                })?;
                self.audio_packets_sent = self.audio_packets_sent.saturating_add(1);
            }
            LiveTransportSink::Srt { sink, aac } => {
                if let Some(enc) = aac.as_mut() {
                    for frame in enc.push(&pcm_i16) {
                        sink.write_packet(&Packet {
                            kind: PacketKind::Audio,
                            pts_ms: frame.pts_us / 1_000,
                            bytes: frame.data,
                        })?;
                        self.audio_packets_sent = self.audio_packets_sent.saturating_add(1);
                    }
                }
            }
            LiveTransportSink::Rist { sink, aac } => {
                if let Some(enc) = aac.as_mut() {
                    for frame in enc.push(&pcm_i16) {
                        sink.write_packet(&Packet {
                            kind: PacketKind::Audio,
                            pts_ms: frame.pts_us / 1_000,
                            bytes: frame.data,
                        })?;
                        self.audio_packets_sent = self.audio_packets_sent.saturating_add(1);
                    }
                }
            }
        }
        Ok(())
    }

    fn finish(mut self) -> R<LiveTransportStats> {
        match &mut self.sink {
            LiveTransportSink::Rtmp(s) => {
                let sid = s.stream_id();
                s.finish()?;
                let wire_bytes = s.wire_bytes_sent();
                Ok(LiveTransportStats {
                    protocol: self.protocol.id().to_owned(),
                    endpoint: self.endpoint_url,
                    wire_bytes,
                    packets_sent: self
                        .video_packets_sent
                        .saturating_add(self.audio_packets_sent),
                    video_packets_sent: self.video_packets_sent,
                    audio_packets_sent: self.audio_packets_sent,
                    stream_id: Some(sid),
                })
            }
            LiveTransportSink::Srt { sink, aac } => {
                if let Some(enc) = aac.as_mut() {
                    for frame in enc.finish() {
                        sink.write_packet(&Packet {
                            kind: PacketKind::Audio,
                            pts_ms: frame.pts_us / 1_000,
                            bytes: frame.data,
                        })?;
                        self.audio_packets_sent = self.audio_packets_sent.saturating_add(1);
                    }
                }
                sink.finish()?;
                let wire_bytes = sink.wire_bytes_sent();
                Ok(LiveTransportStats {
                    protocol: self.protocol.id().to_owned(),
                    endpoint: self.endpoint_url,
                    wire_bytes,
                    packets_sent: self
                        .video_packets_sent
                        .saturating_add(self.audio_packets_sent),
                    video_packets_sent: self.video_packets_sent,
                    audio_packets_sent: self.audio_packets_sent,
                    stream_id: None,
                })
            }
            LiveTransportSink::Rist { sink, aac } => {
                if let Some(enc) = aac.as_mut() {
                    for frame in enc.finish() {
                        sink.write_packet(&Packet {
                            kind: PacketKind::Audio,
                            pts_ms: frame.pts_us / 1_000,
                            bytes: frame.data,
                        })?;
                        self.audio_packets_sent = self.audio_packets_sent.saturating_add(1);
                    }
                }
                sink.finish()?;
                let wire_bytes = sink.wire_bytes_sent();
                Ok(LiveTransportStats {
                    protocol: self.protocol.id().to_owned(),
                    endpoint: self.endpoint_url,
                    wire_bytes,
                    packets_sent: self
                        .video_packets_sent
                        .saturating_add(self.audio_packets_sent),
                    video_packets_sent: self.video_packets_sent,
                    audio_packets_sent: self.audio_packets_sent,
                    stream_id: None,
                })
            }
            LiveTransportSink::Whip(s) => {
                s.finish()?;
                let wire_bytes = s.wire_bytes_sent();
                Ok(LiveTransportStats {
                    protocol: self.protocol.id().to_owned(),
                    endpoint: self.endpoint_url,
                    wire_bytes,
                    packets_sent: self
                        .video_packets_sent
                        .saturating_add(self.audio_packets_sent),
                    video_packets_sent: self.video_packets_sent,
                    audio_packets_sent: self.audio_packets_sent,
                    stream_id: None,
                })
            }
        }
    }
}

/// Execute `profile` on real media `source` -> `output` for `target`
/// (`basic`, `studio`, or `streaming`).
#[allow(dead_code)]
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
    execute_profile_on_media_opt(
        profile,
        target,
        stream_protocol_override,
        endpoint_override,
        source,
        Some(output),
        overwrite,
        requested_workers,
        resource_mode,
    )
}

/// Execute `profile` on real media `source` with an optional local `output`
/// (required for `basic`/`studio`; optional local mirror alongside live network
/// transmission for `streaming`) using default runtime options.
#[allow(clippy::too_many_arguments)]
pub fn execute_profile_on_media_opt(
    profile: &CaptureProfile,
    target: CaptureTarget,
    stream_protocol_override: Option<&str>,
    endpoint_override: Option<&str>,
    source: &Path,
    output: Option<&Path>,
    overwrite: bool,
    requested_workers: Option<usize>,
    resource_mode: &str,
) -> R<Value> {
    execute_profile_on_media_with_options(
        profile,
        target,
        stream_protocol_override,
        endpoint_override,
        source,
        output,
        overwrite,
        requested_workers,
        resource_mode,
        ExecutionRuntimeOptions::default(),
    )
}

/// Execute `profile` on real media `source` with an optional local `output` and
/// explicit runtime-configurable queue, I/O, and network parameters.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn execute_profile_on_media_with_options(
    profile: &CaptureProfile,
    target: CaptureTarget,
    stream_protocol_override: Option<&str>,
    endpoint_override: Option<&str>,
    source: &Path,
    output: Option<&Path>,
    overwrite: bool,
    requested_workers: Option<usize>,
    resource_mode: &str,
    runtime_options: ExecutionRuntimeOptions,
) -> R<Value> {
    // Capture the caller thread's local R16 budget config before running the
    // media decode/scale/encode pipeline on a scoped worker thread with an
    // 8 MiB stack (Windows main threads default to 1 MiB, which unoptimized
    // multi-codec frames can exceed).
    let inherited_budget_config = crate::memory_budget::effective_config();
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("custom-capture-profile-exec".to_owned())
            .stack_size(8 * 1024 * 1024)
            .spawn_scoped(scope, || {
                execute_profile_on_media_inner(
                    profile,
                    target,
                    stream_protocol_override,
                    endpoint_override,
                    source,
                    output,
                    overwrite,
                    requested_workers,
                    resource_mode,
                    runtime_options,
                    inherited_budget_config,
                )
            })
            .map_err(|e| format!("custom_capture_profiles: start execution worker: {e}"))?
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn execute_profile_on_media_inner(
    profile: &CaptureProfile,
    target: CaptureTarget,
    stream_protocol_override: Option<&str>,
    endpoint_override: Option<&str>,
    source: &Path,
    output: Option<&Path>,
    overwrite: bool,
    requested_workers: Option<usize>,
    resource_mode: &str,
    runtime_options: ExecutionRuntimeOptions,
    mut budget_config: crate::memory_budget::BudgetConfig,
) -> R<Value> {
    let compat =
        profile.validate_for_target(target, stream_protocol_override, endpoint_override)?;

    let effective_endpoint = endpoint_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            (!profile.streaming.endpoint.is_empty()).then_some(profile.streaming.endpoint.as_str())
        });
    if target == CaptureTarget::Streaming && effective_endpoint.is_none() {
        return Err(
            "Streaming target requires a configured streaming endpoint (set 'endpoint' on the profile or request)"
                .into(),
        );
    }
    if target != CaptureTarget::Streaming && output.is_none() {
        return Err("Field 'output' is required for local capture/studio recording".into());
    }

    let staged_path = if let Some(out) = output {
        if out.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(format!(
                "Output path '{}' must not contain parent-directory ('..') traversal",
                out.display()
            ));
        }
        if out.is_dir() {
            return Err(format!(
                "Output path '{}' names a directory, not a file",
                out.display()
            ));
        }
        if out.exists() && !overwrite {
            return Err(format!(
                "Output path '{}' already exists (set overwrite: true to replace it)",
                out.display()
            ));
        }
        Some(sibling_staging_path(out)?)
    } else {
        None
    };

    // Resolve R16 resource mode and bind per-request local budget config without
    // mutating process-wide shared state.
    let (workers, mode) = resolve_worker_count(requested_workers, resource_mode)?;
    budget_config.mode = mode;
    let _local_budget_guard = crate::memory_budget::enter_local_config(budget_config);
    let policy_budget = budget_config.to_policy(crate::memory_budget::measure_cached());
    let mem_policy = match mode {
        ResourceMode::Standard => MemoryPolicy::Standard,
        ResourceMode::Performance => MemoryPolicy::Performance,
        ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    let ceiling_override = if mem_policy == MemoryPolicy::Yolo {
        None
    } else {
        Some(policy_budget.system_ceiling())
    };
    let accelerators_enabled = crate::overrides::accelerators_enabled();
    let mut topology = ComputeTopology::discover_with_memory(
        policy_budget.capacity.system_total,
        ceiling_override,
        mem_policy,
        accelerators_enabled,
    );
    topology.memory.unified_memory = policy_budget.capacity.unified;

    // Open source in streaming mode (metadata + block index only; zero media payloads in RAM).
    let mut media = Box::new(open_streaming_media_source(source)?);
    let scale_plan = plan_output_geometry(
        media.width,
        media.height,
        profile.video.width,
        profile.video.height,
        &profile.video.scaling_mode,
    );
    let out_w = scale_plan.output_width;
    let out_h = scale_plan.output_height;

    // Estimate exact per-frame working-set bytes and retained decoder/encoder state,
    // and enforce R16 resident-memory admission BEFORE decoding or allocating frames.
    let src_bgra_bytes = u64::from(media.width)
        .saturating_mul(u64::from(media.height))
        .saturating_mul(4);
    let cover_bgra_bytes = u64::from(scale_plan.scaled_width)
        .saturating_mul(u64::from(scale_plan.scaled_height))
        .saturating_mul(4);
    let dst_bgra_bytes = u64::from(out_w)
        .saturating_mul(u64::from(out_h))
        .saturating_mul(4);
    let per_worker_bytes = src_bgra_bytes
        .saturating_add(cover_bgra_bytes)
        .saturating_add(dst_bgra_bytes)
        .max(1);
    // Retained working set: active source/encoder reference planes + staging audio buffer.
    let retained_bytes = src_bgra_bytes
        .saturating_mul(2)
        .saturating_add(dst_bgra_bytes.saturating_mul(2));

    let resident_ceiling = if mem_policy == MemoryPolicy::Yolo {
        u64::MAX
    } else {
        topology.memory.resident_ceiling_bytes
    };
    let min_workers_required = requested_workers.filter(|&w| w > 0).unwrap_or(1);
    let min_required_bytes =
        retained_bytes.saturating_add(per_worker_bytes.saturating_mul(min_workers_required as u64));
    if mem_policy != MemoryPolicy::Yolo && min_required_bytes > resident_ceiling {
        return Err(format!(
            "custom_capture_profiles: requires {min_required_bytes} bytes ({min_workers_required} worker(s) x {per_worker_bytes} bytes + {retained_bytes} retained bytes), exceeding resident memory ceiling of {resident_ceiling} bytes in {} mode",
            mode.key()
        ));
    }

    // Reserve retained working set against the process-wide R16 memory ledger.
    let _retained_lease = if mem_policy == MemoryPolicy::Yolo {
        crate::memory_budget::record_host_memory(retained_bytes)
    } else {
        crate::memory_budget::reserve_host_memory(retained_bytes, 0)
            .map_err(|e| format!("custom_capture_profiles: {e}"))?
    };

    let total_video_frames = media.video.total_frames().max(1);
    let batch_frames = choose_video_batch_frames(
        mem_policy,
        mode,
        workers,
        total_video_frames,
        resident_ceiling,
        retained_bytes,
        per_worker_bytes,
        runtime_options.batch_frames,
    )?;
    let audio_packet_batch = choose_audio_packet_batch(
        mem_policy,
        media.audio.total_packets(),
        runtime_options.audio_packet_batch,
    );
    let connect_timeout_ms = runtime_options
        .stream_connect_timeout_ms
        .filter(|&ms| ms > 0)
        .unwrap_or(DEFAULT_STREAM_CONNECT_TIMEOUT_MS);
    let digest_buffer_bytes = runtime_options
        .digest_buffer_bytes
        .filter(|&b| b > 0)
        .unwrap_or(DEFAULT_DIGEST_BUFFER_BYTES);

    let container = RecordingContainer::parse(&compat.effective_container).ok_or_else(|| {
        format!(
            "Unsupported effective container {:?}",
            compat.effective_container
        )
    })?;
    let video_codec = RecordingVideoCodec::parse(&profile.video.codec)?;
    let audio_codec = RecordingAudioCodec::parse(&profile.audio.codec);

    let has_audio = media.audio.has_audio();
    let target_rate = profile.audio.sample_rate_hz;
    let target_ch = profile.audio.channels as usize;
    let rounded_fps = profile.fps_rounded();
    let frame_period_us = ((1_000_000.0 * f64::from(profile.video.fps_den))
        / f64::from(profile.video.fps_num.max(1)))
    .round()
    .max(1.0) as u64;
    let kf_interval_frames = profile
        .video
        .keyframe_interval_sec
        .saturating_mul(rounded_fps)
        .max(1) as u64;

    // For Streaming target, connect to the real remote/loopback endpoint BEFORE creating
    // or touching any local output file so connection failures leave local state untouched.
    let mut live_stream = if target == CaptureTarget::Streaming {
        let proto_id = compat
            .effective_protocol
            .as_deref()
            .unwrap_or(&profile.streaming.protocol);
        let protocol = StreamProtocol::parse(proto_id)
            .ok_or_else(|| format!("Unsupported streaming protocol {proto_id:?}"))?;
        let ep_url = effective_endpoint.expect("validated endpoint above");
        Some(Box::new(LiveStreamSession::connect(
            profile,
            protocol,
            ep_url,
            out_w,
            out_h,
            has_audio,
            Duration::from_millis(connect_timeout_ms),
        )?))
    } else {
        None
    };

    // Optional local container sink (always created for basic/studio; optional local mirror for streaming).
    let mut staging_guard = staged_path
        .as_ref()
        .map(|p| StagingCleanupGuard::new(p.clone()));
    let mut local_sink = if let (Some(out), Some(staged)) = (output, staged_path.as_ref()) {
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("Cannot create output folder '{}': {e}", parent.display())
                })?;
            }
        }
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
        if profile.video.keyframe_interval_sec > 0 {
            opts.keyframe_interval_frames = kf_interval_frames as u32;
        }
        opts.two_pass = profile.video.rate_control == "vbr_2pass";
        if opts.two_pass {
            opts.multipass = "two_pass".to_owned();
        }
        opts.audio_codec = audio_codec;
        if profile.audio.bitrate_kbps > 0 {
            opts.audio_bitrate_kbps = profile.audio.bitrate_kbps;
        }
        opts.audio_bit_depth = profile.audio.bit_depth;
        if has_audio {
            opts.target_sample_rate_hz = Some(target_rate);
            opts.target_audio_channels = Some(target_ch);
        }
        Some(Box::new(ContainerMediaSink::create(staged, opts)?))
    } else {
        None
    };

    // Stream video in R16-bounded batches: decode batch -> admitted/accelerated scale -> encode & transmit.
    let mut telemetry = BatchScaleTelemetry::initial(&topology, workers, retained_bytes);
    let is_cfr = profile.video.frame_timing == "cfr";
    let fps_num = u128::from(profile.video.fps_num.max(1));
    let fps_den = u128::from(profile.video.fps_den.max(1));
    let mut frame_index = 0u64;
    let mut last_vfr_pts_us: Option<u64> = None;
    let mut last_vfr_dur_us = frame_period_us.max(1);
    let mut last_key_pts_us = 0u64;
    let req_workers = requested_workers.unwrap_or(0);
    loop {
        let raw_batch = media.video.next_batch(batch_frames)?;
        if raw_batch.is_empty() {
            break;
        }
        let scaled_batch = scale_batch_admitted(
            &raw_batch,
            scale_plan,
            &profile.video.scaling_filter,
            &topology,
            req_workers,
            per_worker_bytes,
            retained_bytes,
            &mut telemetry,
        )?;
        for timed in &scaled_batch {
            let (pts_us, duration_us, force_key) = if is_cfr {
                let pts = ((u128::from(frame_index) * 1_000_000 * fps_den + fps_num / 2) / fps_num)
                    as u64;
                let key = frame_index == 0 || frame_index % kf_interval_frames == 0;
                (pts, frame_period_us, key)
            } else {
                let pts = match last_vfr_pts_us {
                    None => timed.pts_us,
                    Some(prev) if timed.pts_us > prev => timed.pts_us,
                    Some(prev) => prev.saturating_add(last_vfr_dur_us.max(1)),
                };
                let dur = if timed.duration_us > 0 {
                    timed.duration_us
                } else {
                    last_vfr_dur_us.max(1)
                };
                last_vfr_pts_us = Some(pts);
                last_vfr_dur_us = dur;
                let key = frame_index == 0
                    || (profile.video.keyframe_interval_sec > 0
                        && pts.saturating_sub(last_key_pts_us)
                            >= u64::from(profile.video.keyframe_interval_sec)
                                .saturating_mul(1_000_000));
                if key {
                    last_key_pts_us = pts;
                }
                (pts, dur, key)
            };
            if let Some(ref mut sink) = local_sink {
                if is_cfr {
                    sink.push_bgra(&timed.frame.bgra)?;
                } else {
                    sink.push_bgra_vfr(&timed.frame.bgra, pts_us, duration_us)?;
                }
            }
            if let Some(ref mut stream) = live_stream {
                stream.push_video_frame(&topology, &timed.frame, pts_us, force_key)?;
            }
            frame_index = frame_index.saturating_add(1);
        }
    }

    // Stream audio in bounded packet chunks: decode -> channel remap + resample -> encode & transmit.
    let mut audio_samples_encoded = 0u64;
    let src_audio_ch = media.audio.channels();
    let src_audio_rate = media.audio.sample_rate();
    if has_audio {
        while let Some(chunk) = media.audio.next_chunk(audio_packet_batch)? {
            if chunk.is_empty() {
                continue;
            }
            let ch_mapped = remap_audio_channels(&chunk, src_audio_ch, target_ch);
            let resampled = resample_pcm_linear(&ch_mapped, target_ch, src_audio_rate, target_rate);
            if !resampled.is_empty() {
                audio_samples_encoded =
                    audio_samples_encoded.saturating_add((resampled.len() / target_ch) as u64);
                if let Some(ref mut sink) = local_sink {
                    sink.push_audio(&resampled)?;
                }
                if let Some(ref mut stream) = live_stream {
                    stream.push_audio_f32(&resampled, target_ch, target_rate)?;
                }
            }
        }
    }

    // Finish live network transport first so transport failure prevents publishing staged local output.
    let transport_stats = match live_stream {
        Some(stream) => Some(stream.finish()?),
        None => None,
    };

    // Finish and atomically publish optional local container file, computing SHA-256 via streaming I/O.
    let (report_opt, out_bytes, sha256) =
        if let (Some(sink), Some(out), Some(staged)) = (local_sink, output, staged_path.as_ref()) {
            let report = sink.finish_with_report()?;
            if out.exists() && !overwrite {
                return Err(format!(
                    "Output path '{}' already exists (set overwrite: true to replace it)",
                    out.display()
                ));
            }
            fs::rename(staged, out).map_err(|e| {
                format!(
                    "Cannot atomically publish '{}' to '{}': {e}",
                    staged.display(),
                    out.display()
                )
            })?;
            if let Some(ref mut guard) = staging_guard {
                guard.disarm();
            }
            let (bytes, digest) = stream_file_sha256(out, digest_buffer_bytes)?;
            (Some(report), bytes, Some(digest))
        } else {
            let bytes = transport_stats.as_ref().map_or(0, |t| t.wire_bytes);
            (None, bytes, None)
        };

    let frames_encoded = report_opt
        .as_ref()
        .map_or(frame_index, |r| r.frames_encoded);
    let container_label = report_opt
        .as_ref()
        .map(|r| r.container.clone())
        .unwrap_or_else(|| compat.effective_container.clone());
    let video_codec_label = report_opt
        .as_ref()
        .map(|r| r.video_codec.clone())
        .unwrap_or_else(|| profile.video.codec.clone());
    let rate_control_label = report_opt
        .as_ref()
        .map(|r| r.rate_control.clone())
        .unwrap_or_else(|| profile.video.rate_control.clone());
    let fps_pair = report_opt
        .as_ref()
        .map(|r| r.fps)
        .unwrap_or((profile.video.fps_num, profile.video.fps_den));
    let achieved_bitrate = report_opt
        .as_ref()
        .map_or(profile.video.bitrate_kbps, |r| r.achieved_bitrate_kbps);
    let audio_present = has_audio && audio_samples_encoded > 0;

    let transport_json = transport_stats.as_ref().map(|t| {
        json!({
            "protocol": t.protocol,
            "endpoint": t.endpoint,
            "connected": true,
            "wire_bytes": t.wire_bytes,
            "packets_sent": t.packets_sent,
            "video_packets_sent": t.video_packets_sent,
            "audio_packets_sent": t.audio_packets_sent,
            "stream_id": t.stream_id,
        })
    });

    let scale_plan_json = json!({
        "scaled_width": scale_plan.scaled_width,
        "scaled_height": scale_plan.scaled_height,
        "crop_x": scale_plan.crop_x,
        "crop_y": scale_plan.crop_y,
        "preserves_aspect_ratio": scale_plan.preserves_aspect_ratio,
    });
    let compute_json = json!({
        "accelerators_enabled": topology.accelerators_enabled,
        "device_id": telemetry.device_id,
        "engine": telemetry.engine,
        "threads": telemetry.threads,
        "bytes_processed": telemetry.bytes_processed,
        "host_device_transfers": telemetry.host_device_transfers,
        "fallback_used": telemetry.fallback_used,
        "fallback_reason": telemetry.fallback_reason,
        "elapsed_us": telemetry.elapsed_us,
        "memory_policy": mode.key(),
        "resident_ceiling_bytes": resident_ceiling,
        "peak_admitted_bytes": telemetry.peak_admitted_bytes,
        "batch_frames": batch_frames,
        "audio_packet_batch": audio_packet_batch,
        "stream_connect_timeout_ms": connect_timeout_ms,
        "digest_buffer_bytes": digest_buffer_bytes,
        "workers_admitted": telemetry.workers_admitted,
    });

    let mut out_obj = Map::new();
    out_obj.insert("profile".into(), json!(profile.name));
    out_obj.insert("target".into(), json!(target.key()));
    out_obj.insert("source".into(), json!(source.display().to_string()));
    out_obj.insert(
        "output".into(),
        json!(output.map(|p| p.display().to_string())),
    );
    out_obj.insert("container".into(), json!(container_label));
    out_obj.insert("video_codec".into(), json!(video_codec_label));
    out_obj.insert(
        "audio_codec".into(),
        json!(if container == RecordingContainer::WebM {
            "vorbis"
        } else {
            profile.audio.codec.as_str()
        }),
    );
    out_obj.insert("rate_control".into(), json!(rate_control_label));
    out_obj.insert("width".into(), json!(out_w));
    out_obj.insert("height".into(), json!(out_h));
    out_obj.insert("scaling_mode".into(), json!(profile.video.scaling_mode));
    out_obj.insert("scaling_filter".into(), json!(profile.video.scaling_filter));
    out_obj.insert("scale_plan".into(), scale_plan_json);
    out_obj.insert("fps_num".into(), json!(fps_pair.0));
    out_obj.insert("fps_den".into(), json!(fps_pair.1));
    out_obj.insert(
        "fps".into(),
        json!(f64::from(fps_pair.0) / f64::from(fps_pair.1.max(1))),
    );
    out_obj.insert("cfr".into(), json!(is_cfr));
    out_obj.insert("frames_encoded".into(), json!(frames_encoded));
    out_obj.insert(
        "video_bitrate_kbps".into(),
        json!(profile.video.bitrate_kbps),
    );
    out_obj.insert("achieved_bitrate_kbps".into(), json!(achieved_bitrate));
    out_obj.insert("quality".into(), json!(profile.video.quality));
    out_obj.insert("audio_present".into(), json!(audio_present));
    out_obj.insert("audio_samples_encoded".into(), json!(audio_samples_encoded));
    out_obj.insert(
        "audio_channels".into(),
        json!(if audio_present {
            profile.audio.channels
        } else {
            0
        }),
    );
    out_obj.insert(
        "audio_sample_rate_hz".into(),
        json!(if audio_present { target_rate } else { 0 }),
    );
    out_obj.insert("stream_protocol".into(), json!(compat.effective_protocol));
    out_obj.insert("transport".into(), json!(transport_json));
    out_obj.insert("bytes".into(), json!(out_bytes));
    out_obj.insert("sha256".into(), json!(sha256));
    out_obj.insert("workers".into(), json!(telemetry.workers_admitted));
    out_obj.insert("resource_mode".into(), json!(mode.key()));
    out_obj.insert("compute".into(), compute_json);
    Ok(Value::Object(out_obj))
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
    const EXPORT: &[&str] = &[
        "action",
        "directory",
        "profile",
        "name",
        "path",
        "overwrite",
    ];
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
        "batch_frames",
        "audio_packet_batch",
        "stream_connect_timeout_ms",
        "digest_buffer_bytes",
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
            return Err(format!("Unknown saved default field {k:?} for {OPERATION}"));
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
            "bframes" => {
                // Bounded by the unsigned 8-bit encoder field (`u8::MIN..=u8::MAX`, 0..=255)
                // in `ContainerEncodeOptions::bframes` and `H264Config::b_frames`.
                let n = v
                    .as_u64()
                    .ok_or("Default bframes must be a non-negative integer")?;
                if u8::try_from(n).is_err() {
                    return Err(format!(
                        "Default bframes value {n} is outside the 0..={} u8 encoder field range",
                        u8::MAX
                    ));
                }
            }
            "workers" | "batch_frames" | "audio_packet_batch" => {
                if v.as_u64().is_none() {
                    return Err(format!("Default {k} must be a non-negative integer"));
                }
            }
            "stream_connect_timeout_ms" | "digest_buffer_bytes" => {
                let n = v
                    .as_u64()
                    .ok_or_else(|| format!("Default {k} must be a positive integer"))?;
                if n == 0 {
                    return Err(format!("Default {k} must be at least 1"));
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
        Some(Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(Value::String(s)) => s
            .trim()
            .parse::<u32>()
            .map(Some)
            .map_err(|_| format!("Field {key:?} must be a non-negative integer, got {s:?}")),
        Some(_) => Err(format!("Field {key:?} must be a non-negative integer")),
    }
}

fn u64_opt(map: &Map<String, Value>, key: &str) -> R<Option<u64>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("Field {key:?} must be a non-negative integer")),
        Some(Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(Value::String(s)) => s
            .trim()
            .parse::<u64>()
            .map(Some)
            .map_err(|_| format!("Field {key:?} must be a non-negative integer, got {s:?}")),
        Some(_) => Err(format!("Field {key:?} must be a non-negative integer")),
    }
}

fn usize_opt(map: &Map<String, Value>, key: &str) -> R<Option<usize>> {
    match u64_opt(map, key)? {
        None => Ok(None),
        Some(v) => usize::try_from(v)
            .map(Some)
            .map_err(|_| format!("Field {key:?} exceeds addressable integer range")),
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
        _ => Err(
            "Field 'targets' must be a list or comma-separated text of basic, studio, streaming"
                .into(),
        ),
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
        let codec = RecordingVideoCodec::parse(&profile.video.codec)?;
        let (quality_min, quality_max, quality_citation) = video_quality_limits(codec);
        if q > u32::from(quality_max) {
            return Err(format!(
                "Field 'quality' must be between {quality_min} and {quality_max} for {} ({quality_citation}), got {q}",
                codec.key()
            ));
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
        if bf > u8::MAX as u32 {
            return Err(format!(
                "Field 'bframes' must be at most {} (u8 storage), got {bf}",
                u8::MAX
            ));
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
            return Err(format!(
                "Field 'audio_bit_depth' must be 16 or 24, got {bd}"
            ));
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
            configured
                .map(PathBuf::from)
                .unwrap_or_else(default_directory)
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
            let delivery_catalog = DeliveryPresetCatalog::with_builtins();
            Ok(json!({
                "action": "list",
                "directory": dir.display().to_string(),
                "profiles": profiles.iter().map(profile_json).collect::<Vec<_>>(),
                "count": profiles.len(),
                "delivery_profiles": builtins,
                "delivery_profiles_count": builtins.len(),
                "delivery_preset_ids": delivery_catalog.ids(),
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
                        v["id"]
                            .as_str()
                            .is_some_and(|s| s.eq_ignore_ascii_case(&lower))
                            || v["label"]
                                .as_str()
                                .is_some_and(|s| s.eq_ignore_ascii_case(&lower))
                    })
                    .ok_or_else(|| format!("Built-in delivery profile {name:?} was not found"))?;
                let delivery_catalog = DeliveryPresetCatalog::with_builtins();
                let mut resp = json!({
                    "action": "show",
                    "name": found["id"],
                    "built_in": true,
                    "profile": found,
                });
                if let Some(preset) = find_builtin_delivery_preset(&delivery_catalog, &name) {
                    let (est, compat) = delivery_preset_report_json(preset)?;
                    if let Some(obj) = resp.as_object_mut() {
                        obj.insert("delivery_estimate".to_owned(), est);
                        obj.insert("delivery_compatibility".to_owned(), compat);
                    }
                }
                Ok(resp)
            } else {
                Err(format!("Capture profile {name:?} was not found"))
            }
        }
        "create" => {
            let name = select_profile_name(map)?;
            let runtime_reg = crate::engine_cli::runtime_settings().ok();
            let mut profile = if let Some(builtin_id) =
                text_opt(map, "from_builtin")?.filter(|s| !s.trim().is_empty())
            {
                let mut seeded = seed_from_builtin_with_overrides(&builtin_id, &name, Some(map))?;
                if let Some(ref reg) = runtime_reg {
                    if let Ok(sm) = reg.get_text("custom_capture_profiles.default_scaling_mode") {
                        let t = sm.trim();
                        if !t.is_empty() {
                            seeded.video.scaling_mode = t.to_owned();
                        }
                    }
                    if let Ok(sf) = reg.get_text("custom_capture_profiles.default_scaling_filter") {
                        let t = sf.trim();
                        if !t.is_empty() {
                            seeded.video.scaling_filter = t.to_owned();
                        }
                    }
                }
                seeded
            } else if let Some(ref reg) = runtime_reg {
                CaptureProfile::from_registry_defaults(&name, reg)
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
            if let Ok((profile, _)) = find_profile(&dir, &name) {
                let receipt = export_profile(&profile, Path::new(&raw_path), &dir, overwrite)?;
                Ok(json!({
                    "action": "export",
                    "name": receipt.name,
                    "path": receipt.path,
                    "format": receipt.format,
                    "bytes": receipt.bytes,
                    "sha256": receipt.sha256,
                }))
            } else {
                let catalog = DeliveryPresetCatalog::with_builtins();
                if name.eq_ignore_ascii_case("delivery-presets")
                    || find_builtin_delivery_preset(&catalog, &name).is_some()
                {
                    let label = find_builtin_delivery_preset(&catalog, &name)
                        .map(|p| p.id.as_str())
                        .unwrap_or("delivery-presets");
                    let receipt = export_delivery_presets_catalog(
                        &catalog,
                        label,
                        Path::new(&raw_path),
                        &dir,
                        overwrite,
                    )?;
                    Ok(json!({
                        "action": "export",
                        "name": receipt.name,
                        "built_in": true,
                        "path": receipt.path,
                        "format": receipt.format,
                        "preset_ids": catalog.ids(),
                        "bytes": receipt.bytes,
                        "sha256": receipt.sha256,
                    }))
                } else {
                    Err(format!("Capture profile {name:?} was not found"))
                }
            }
        }
        "import" => {
            let raw_path = text_opt(map, "path")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("Source 'path' is required for import")?;
            let explicit_name = text_opt(map, "new_name")?
                .or(text_opt(map, "name")?)
                .filter(|s| !s.trim().is_empty());
            let explicit_profile = text_opt(map, "profile")?.filter(|s| !s.trim().is_empty());
            let (preset_selector, rename_to) = match (explicit_profile, explicit_name) {
                (Some(sel), Some(dst)) => (Some(sel), Some(dst)),
                (None, Some(dst)) => (None, Some(dst)),
                (Some(only), None) => {
                    // When importing a single capture profile, `profile` acts as `rename_to`.
                    // When importing a delivery preset catalog, if `only` names a built-in
                    // preset ID we still pass it as `rename_to` unless overridden by `new_name`.
                    (None, Some(only))
                }
                (None, None) => (None, None),
            };
            let (profile, saved) = match preset_selector.as_deref() {
                Some(sel) => import_profile_selecting(
                    &dir,
                    Path::new(&raw_path),
                    Some(sel),
                    rename_to.as_deref(),
                    overwrite,
                )?,
                None => {
                    import_profile(&dir, Path::new(&raw_path), rename_to.as_deref(), overwrite)?
                }
            };
            Ok(json!({
                "action": "import",
                "name": profile.name,
                "path": raw_path,
                "saved": saved.display().to_string(),
                "profile": profile_json(&profile),
            }))
        }
        "validate" => {
            if let Ok(name) = select_profile_name(map) {
                if find_profile(&dir, &name).is_err() {
                    let mut catalog = DeliveryPresetCatalog::with_builtins();
                    if let Some(base) = find_builtin_delivery_preset(&catalog, &name).cloned() {
                        let tokens = delivery_preset_override_tokens(&base, map)?;
                        if !tokens.is_empty() {
                            catalog.apply_overrides(&tokens)?;
                        }
                        let updated = catalog
                            .get(&base.id)
                            .ok_or_else(|| format!("Delivery preset {:?} missing", base.id))?;
                        let (delivery_estimate, delivery_compatibility) =
                            delivery_preset_report_json(updated)?;
                        return Ok(json!({
                            "action": "validate",
                            "valid": delivery_compatibility["compatible"],
                            "built_in": true,
                            "delivery_preset": updated.id,
                            "target": updated.target.id(),
                            "delivery_estimate": delivery_estimate,
                            "delivery_compatibility": delivery_compatibility,
                        }));
                    }
                }
            }
            let mut profile = if let Ok(name) = select_profile_name(map) {
                let (loaded, _) = find_profile(&dir, &name)?;
                loaded
            } else if let Ok(reg) = crate::engine_cli::runtime_settings() {
                CaptureProfile::from_registry_defaults("inline-validation", &reg)
            } else {
                CaptureProfile::new("inline-validation")
            };
            apply_field_overrides(&mut profile, map)?;
            profile.normalize();
            profile.validate()?;
            let delivery_report = delivery_preset_from_capture_profile(&profile)
                .map(|dp| delivery_preset_report_json(&dp))
                .transpose()?;
            let target_opt = text_opt(map, "target")?.filter(|s| !s.trim().is_empty());
            let proto_override = text_opt(map, "stream_protocol")?.filter(|s| !s.trim().is_empty());
            let endpoint_override = text_opt(map, "endpoint")?.filter(|s| !s.trim().is_empty());
            let mut response = if let Some(target_str) = target_opt {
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
                json!({
                    "action": "validate",
                    "valid": true,
                    "target": apply_target.key(),
                    "results": results,
                    "profile": profile_json(&profile),
                })
            } else {
                json!({
                    "action": "validate",
                    "valid": true,
                    "profile": profile_json(&profile),
                })
            };
            if let (Some((est, compat)), Some(obj)) = (delivery_report, response.as_object_mut()) {
                obj.insert("delivery_estimate".to_owned(), est);
                obj.insert("delivery_compatibility".to_owned(), compat);
            }
            Ok(response)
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
            let proto_override = text_opt(map, "stream_protocol")?.filter(|s| !s.trim().is_empty());
            let endpoint_override = text_opt(map, "endpoint")?.filter(|s| !s.trim().is_empty());

            // Validate runtime execution options and optional real-media execution parameters
            // BEFORE mutating or saving settings.
            let prev_reg = crate::engine_cli::runtime_settings()?;
            let runtime_options = ExecutionRuntimeOptions::resolve(map, Some(&prev_reg))?;
            let source_opt = text_opt(map, "source")?.filter(|s| !s.trim().is_empty());
            let output_opt = text_opt(map, "output")?.filter(|s| !s.trim().is_empty());
            let is_streaming_apply =
                matches!(apply_target, ApplyTarget::One(CaptureTarget::Streaming));
            let media_exec = match (source_opt, output_opt) {
                (Some(src), Some(dst)) => {
                    let workers = usize_opt(map, "workers")?;
                    let rmode =
                        text_opt(map, "resource_mode")?.unwrap_or_else(|| "auto".to_owned());
                    let _ = resolve_worker_count(workers, &rmode)?;
                    Some((src, Some(dst), workers, rmode))
                }
                (Some(src), None) if is_streaming_apply => {
                    let workers = usize_opt(map, "workers")?;
                    let rmode =
                        text_opt(map, "resource_mode")?.unwrap_or_else(|| "auto".to_owned());
                    let _ = resolve_worker_count(workers, &rmode)?;
                    Some((src, None, workers, rmode))
                }
                (Some(_), None) | (None, Some(_)) => {
                    return Err("Provide both 'source' and 'output' together to execute real media recording during apply".into());
                }
                (None, None) => None,
            };

            // Validate & apply cleanly into cloned SettingsRegistry and EngineSettings before saving either.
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

            // Optional real-media execution when source + output (or source + streaming endpoint)
            // are supplied; roll back persisted settings on any execution failure so failed
            // applies never leave mutated state behind.
            let execution = match media_exec {
                Some((src, dst, workers, rmode)) => {
                    let exec_target = match apply_target {
                        ApplyTarget::One(t) => t,
                        ApplyTarget::All => CaptureTarget::Studio,
                    };
                    match execute_profile_on_media_with_options(
                        &profile,
                        exec_target,
                        proto_override.as_deref(),
                        endpoint_override.as_deref(),
                        Path::new(&src),
                        dst.as_deref().map(Path::new),
                        overwrite,
                        workers,
                        &rmode,
                        runtime_options,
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
                .or_else(|| {
                    crate::engine_cli::runtime_settings()
                        .ok()
                        .and_then(|r| r.get_text("custom_capture_profiles.default_target").ok())
                        .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("all"))
                })
                .unwrap_or_else(|| "studio".to_owned());
            let target = CaptureTarget::parse(&target_str)?;
            let proto_override = text_opt(map, "stream_protocol")?.filter(|s| !s.trim().is_empty());
            let endpoint_override = text_opt(map, "endpoint")?.filter(|s| !s.trim().is_empty());
            let src = text_opt(map, "source")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("Field 'source' is required for record")?;
            let dst = text_opt(map, "output")?.filter(|s| !s.trim().is_empty());
            if target != CaptureTarget::Streaming && dst.is_none() {
                return Err("Field 'output' is required for record".into());
            }
            let runtime_reg = crate::engine_cli::runtime_settings().ok();
            let runtime_options = ExecutionRuntimeOptions::resolve(map, runtime_reg.as_ref())?;
            let workers = usize_opt(map, "workers")?;
            let rmode = text_opt(map, "resource_mode")?.unwrap_or_else(|| "auto".to_owned());
            let mut result = execute_profile_on_media_with_options(
                &profile,
                target,
                proto_override.as_deref(),
                endpoint_override.as_deref(),
                Path::new(&src),
                dst.as_deref().map(Path::new),
                overwrite,
                workers,
                &rmode,
                runtime_options,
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
        assert!(
            delete_profile(&store, "Imported-Lossless", &["Imported-Lossless"], false).is_err()
        );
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
        // Hold the shared budget lock while the pipeline runs so concurrent
        // ledger-exactness tests see an uncontended R16 headroom.
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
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
        assert_eq!(
            applied_base["applied_settings"]["video.scaling_mode"],
            "fit"
        );
        let reg_after_base = crate::engine_cli::runtime_settings().unwrap();
        assert_eq!(
            reg_after_base.get_text("video.scaling_mode").unwrap(),
            "fit"
        );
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
        assert_eq!(
            ok_upscale["applied_settings"]["video.scaling_mode"],
            "upscale"
        );
        assert_eq!(ok_upscale["applied_settings"]["cap.basic.upscale"], "1080");
        let reg_upscale = crate::engine_cli::runtime_settings().unwrap();
        assert_eq!(
            reg_upscale.get_text("video.scaling_mode").unwrap(),
            "upscale"
        );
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
            assert_eq!(matrix[target.key()]["label"].as_str(), Some(target.label()));
        }
    }

    fn author_test_mp4(path: &Path, width: usize, height: usize, frames: usize) {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, true);
        let cfg = H264EncoderConfig {
            rate_control: RateControlMode::Cqp { qp: 20 },
            keyframe_interval: 4,
            use_cabac: false,
            ..H264EncoderConfig::new(width, height, 30, 1_500)
        };
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut writer = mp4::Mp4Writer::create(
            path,
            width as u32,
            height as u32,
            30,
            &crate::media_pipeline::types::MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_config(enc.avcc_record());
        for i in 0..frames {
            let y = vec![(50 + i * 25) as u8; width * height];
            let uv = vec![128u8; (width / 2) * (height / 2)];
            let (coded, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, (i as u64) * 33_333, i == 0);
            writer
                .write_video_sample(&coded.avcc_sample, coded.keyframe)
                .unwrap();
        }
        let audio_track = writer.add_audio(mp4::AudioTrackSpec::ac3("Main", *b"eng", 48_000, 2));
        let ac3_stream = ac3::generate_ac3_stream(6, ac3::Ac3Role::Main);
        for packet in ac3::split_syncframes(&ac3_stream).frames {
            writer.set_audio_frame_samples(audio_track, 1536);
            writer.write_audio_sample(audio_track, &packet).unwrap();
        }
        writer.finish().unwrap();
    }

    #[test]
    fn registered_profile_defaults_control_create_and_explicit_overrides_win() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("custom-capture-profiles-defaults");
        let store = data.path.join("profiles");

        let mut reg = crate::engine_cli::runtime_settings().unwrap();
        reg.set_user(
            "custom_capture_profiles.default_container",
            SettingValue::Text("mkv".into()),
        )
        .unwrap();
        reg.set_user(
            "custom_capture_profiles.default_video_codec",
            SettingValue::Text("ffv1".into()),
        )
        .unwrap();
        reg.set_user(
            "custom_capture_profiles.default_audio_codec",
            SettingValue::Text("flac".into()),
        )
        .unwrap();
        reg.set_user(
            "custom_capture_profiles.default_scaling_mode",
            SettingValue::Text("upscale".into()),
        )
        .unwrap();
        reg.set_user(
            "custom_capture_profiles.default_scaling_filter",
            SettingValue::Text("bicubic".into()),
        )
        .unwrap();
        reg.set_user(
            "custom_capture_profiles.default_target",
            SettingValue::Text("basic".into()),
        )
        .unwrap();
        crate::engine_cli::save_runtime_settings(&reg).unwrap();

        // Creating a profile without overrides must pick up all five registered defaults.
        let created = operation(&json!({
            "action": "create",
            "directory": store.to_string_lossy(),
            "name": "From-Registered-Defaults"
        }))
        .unwrap();
        assert_eq!(created["profile"]["container"], "mkv");
        assert_eq!(created["profile"]["video"]["codec"], "ffv1");
        assert_eq!(created["profile"]["audio"]["codec"], "flac");
        assert_eq!(created["profile"]["video"]["scaling_mode"], "upscale");
        assert_eq!(created["profile"]["video"]["scaling_filter"], "bicubic");

        // Explicit overrides supersede registered defaults cleanly.
        let overridden = operation(&json!({
            "action": "create",
            "directory": store.to_string_lossy(),
            "name": "Explicit-Override",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "scaling_mode": "fill",
            "scaling_filter": "lanczos"
        }))
        .unwrap();
        assert_eq!(overridden["profile"]["container"], "mp4");
        assert_eq!(overridden["profile"]["video"]["codec"], "h264");
        assert_eq!(overridden["profile"]["audio"]["codec"], "aac");
        assert_eq!(overridden["profile"]["video"]["scaling_mode"], "fill");
        assert_eq!(overridden["profile"]["video"]["scaling_filter"], "lanczos");
    }

    #[test]
    fn fill_scaling_mode_preserves_aspect_ratio_and_center_crops_unlike_stretch() {
        // 96x64 (3:2): left 16px RED, center 64px GREEN, right 16px BLUE.
        let mut src = Frame::new(96, 64, 0);
        for y in 0..64u32 {
            for x in 0..96u32 {
                let bgra = if x < 16 {
                    [0, 0, 255, 255] // red
                } else if x < 80 {
                    [0, 255, 0, 255] // green
                } else {
                    [255, 0, 0, 255] // blue
                };
                src.set_pixel(x, y, bgra);
            }
        }

        let fill_plan = plan_output_geometry(96, 64, 64, 64, "fill");
        assert_eq!((fill_plan.output_width, fill_plan.output_height), (64, 64));
        assert_eq!((fill_plan.scaled_width, fill_plan.scaled_height), (96, 64));
        assert_eq!((fill_plan.crop_x, fill_plan.crop_y), (16, 0));
        assert!(fill_plan.preserves_aspect_ratio);

        let filled = scale_bgra_frame_with_plan(&src, fill_plan, "lanczos").unwrap();
        assert_eq!((filled.width, filled.height), (64, 64));
        // Both outer edges must be pure green (red/blue margins cropped cleanly).
        assert_eq!(filled.pixel(2, 32), [0, 255, 0, 255]);
        assert_eq!(filled.pixel(32, 32), [0, 255, 0, 255]);
        assert_eq!(filled.pixel(61, 32), [0, 255, 0, 255]);

        let stretch_plan = plan_output_geometry(96, 64, 64, 64, "stretch");
        assert_eq!((stretch_plan.crop_x, stretch_plan.crop_y), (0, 0));
        assert!(!stretch_plan.preserves_aspect_ratio);
        let stretched = scale_bgra_frame_with_plan(&src, stretch_plan, "lanczos").unwrap();
        // Stretch squashes the entire 96px frame into 64px so left stays red and right stays blue.
        assert!(
            stretched.pixel(2, 32)[2] > 200,
            "left edge should stay red under stretch"
        );
        assert!(
            stretched.pixel(61, 32)[0] > 200,
            "right edge should stay blue under stretch"
        );
    }

    #[test]
    fn standard_memory_policy_enforces_resident_ceiling_and_yolo_lifts_cap() {
        // Asserts exact shared residency-ledger headroom under default parallel
        // execution, so serialize against other pipeline tests that occupy the
        // shared R16 ledger (see memory_budget::shared_budget_test_lock docs).
        let _budget_guard = crate::memory_budget::SharedBudgetTestGuard::lock();
        let root = temp_store("r16-memory-policy");
        let src = root.join("src.mp4");
        let out_std_fail = root.join("std-fail.mp4");
        let out_std_stream = root.join("std-stream.mp4");
        let out_yolo = root.join("yolo.mp4");
        author_test_mp4(&src, 96, 64, 6);

        let mut profile = CaptureProfile::new("Memory-Policy-Test");
        profile.video.width = 128;
        profile.video.height = 80;
        profile.video.scaling_mode = "stretch".to_owned();
        profile.video.scaling_filter = "bilinear".to_owned();

        // 1. Tight Standard ceiling (32 KiB) must refuse cleanly before decoding/writing.
        {
            let mut tight_cfg = crate::memory_budget::effective_config();
            tight_cfg.mode = ResourceMode::Standard;
            tight_cfg.ceiling = crate::memory_budget::Ceiling::Bytes(32 * 1024);
            let _guard = crate::memory_budget::enter_local_config(tight_cfg);

            let err = execute_profile_on_media(
                &profile,
                CaptureTarget::Studio,
                None,
                None,
                &src,
                &out_std_fail,
                false,
                None,
                "standard",
            )
            .expect_err("Standard mode must refuse work exceeding resident ceiling");
            assert!(
                err.contains("resident memory ceiling") || err.contains("memory budget"),
                "expected R16 ceiling refusal, got: {err}"
            );
            assert!(!out_std_fail.exists());

            // 2. Under the exact same tight configured ceiling, explicit YOLO mode lifts the cap and succeeds.
            let yolo_res = execute_profile_on_media(
                &profile,
                CaptureTarget::Studio,
                None,
                None,
                &src,
                &out_yolo,
                false,
                None,
                "yolo",
            )
            .unwrap();
            assert_eq!(yolo_res["resource_mode"], "yolo");
            assert_eq!(yolo_res["frames_encoded"], 6);
            assert!(out_yolo.is_file());
        }

        // 3. Moderate Standard ceiling (400 KiB) admits bounded streaming batches (batch_frames < total_frames)
        // and reports measured compute receipt + accelerator policy (never hardcoded false).
        {
            let mut mod_cfg = crate::memory_budget::effective_config();
            mod_cfg.mode = ResourceMode::Standard;
            mod_cfg.ceiling = crate::memory_budget::Ceiling::Bytes(400 * 1024);
            let _guard = crate::memory_budget::enter_local_config(mod_cfg);

            let res = execute_profile_on_media(
                &profile,
                CaptureTarget::Studio,
                None,
                None,
                &src,
                &out_std_stream,
                false,
                Some(1),
                "standard",
            )
            .unwrap();
            assert_eq!(res["frames_encoded"], 6);
            assert_eq!(res["compute"]["memory_policy"], "standard");
            let batch_frames = res["compute"]["batch_frames"].as_u64().unwrap();
            assert!(
                (1..6).contains(&batch_frames),
                "expected bounded streaming batch size < 6 under 400 KiB ceiling, got {batch_frames}"
            );
            let peak = res["compute"]["peak_admitted_bytes"].as_u64().unwrap();
            let ceiling = res["compute"]["resident_ceiling_bytes"].as_u64().unwrap();
            assert!(
                peak <= ceiling,
                "peak admitted bytes ({peak}) must stay within Standard ceiling ({ceiling})"
            );
            assert_eq!(
                res["compute"]["accelerators_enabled"].as_bool().unwrap(),
                crate::overrides::accelerators_enabled()
            );
            assert!(res["compute"]["bytes_processed"].as_u64().unwrap() > 0);
            assert!(res["sha256"].as_str().unwrap().len() == 64);
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn mkv_real_media_reader_preserves_video_and_audio_across_codecs() {
        // Hold the shared budget lock while the pipeline runs so concurrent
        // ledger-exactness tests see an uncontended R16 headroom.
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let root = temp_store("mkv-audio-preservation");
        let src_mp4 = root.join("seed.mp4");
        let mkv_ffv1_flac = root.join("ffv1-flac.mkv");
        let mkv_h264_aac = root.join("h264-aac.mkv");
        let out_from_ffv1 = root.join("from-ffv1.mp4");
        let out_from_h264 = root.join("from-h264.mp4");
        author_test_mp4(&src_mp4, 64, 48, 4);

        // Produce a real FFV1 + FLAC MKV source using our own profile pipeline.
        let mut ffv1_profile = CaptureProfile::new("Make-FFV1-MKV");
        ffv1_profile.container = "mkv".to_owned();
        ffv1_profile.video.codec = "ffv1".to_owned();
        ffv1_profile.audio.codec = "flac".to_owned();
        ffv1_profile.video.width = 64;
        ffv1_profile.video.height = 48;
        ffv1_profile.video.scaling_mode = "source".to_owned();
        let mkv1 = execute_profile_on_media(
            &ffv1_profile,
            CaptureTarget::Studio,
            None,
            None,
            &src_mp4,
            &mkv_ffv1_flac,
            false,
            None,
            "standard",
        )
        .unwrap();
        assert_eq!(mkv1["audio_present"], true);

        // Produce a real H.264 + AAC MKV source.
        let mut h264_mkv_profile = CaptureProfile::new("Make-H264-MKV");
        h264_mkv_profile.container = "mkv".to_owned();
        h264_mkv_profile.video.codec = "h264".to_owned();
        h264_mkv_profile.audio.codec = "aac".to_owned();
        h264_mkv_profile.video.width = 64;
        h264_mkv_profile.video.height = 48;
        h264_mkv_profile.video.scaling_mode = "source".to_owned();
        let mkv2 = execute_profile_on_media(
            &h264_mkv_profile,
            CaptureTarget::Studio,
            None,
            None,
            &src_mp4,
            &mkv_h264_aac,
            false,
            None,
            "standard",
        )
        .unwrap();
        assert_eq!(mkv2["audio_present"], true);

        // Now ingest BOTH MKV files back through execute_profile_on_media -> MP4 and prove audio is preserved!
        let mut mp4_profile = CaptureProfile::new("Target-MP4");
        mp4_profile.container = "mp4".to_owned();
        mp4_profile.video.codec = "h264".to_owned();
        mp4_profile.audio.codec = "aac".to_owned();
        mp4_profile.video.width = 64;
        mp4_profile.video.height = 48;
        mp4_profile.video.scaling_mode = "source".to_owned();

        let rec1 = execute_profile_on_media(
            &mp4_profile,
            CaptureTarget::Studio,
            None,
            None,
            &mkv_ffv1_flac,
            &out_from_ffv1,
            false,
            None,
            "standard",
        )
        .unwrap();
        assert_eq!(rec1["frames_encoded"], 4);
        assert_eq!(rec1["audio_present"], true);
        assert!(rec1["audio_samples_encoded"].as_u64().unwrap() > 0);
        let tracks1 = mp4::read_tracks(&out_from_ffv1).unwrap();
        assert!(tracks1.iter().any(|t| !t.is_video() && !t.sizes.is_empty()));

        let rec2 = execute_profile_on_media(
            &mp4_profile,
            CaptureTarget::Studio,
            None,
            None,
            &mkv_h264_aac,
            &out_from_h264,
            false,
            None,
            "standard",
        )
        .unwrap();
        assert_eq!(rec2["frames_encoded"], 4);
        assert_eq!(rec2["audio_present"], true);
        assert!(rec2["audio_samples_encoded"].as_u64().unwrap() > 0);
        let tracks2 = mp4::read_tracks(&out_from_h264).unwrap();
        assert!(tracks2.iter().any(|t| !t.is_video() && !t.sizes.is_empty()));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn streaming_target_requires_endpoint_and_rejects_unreachable_peer() {
        // Hold the shared budget lock while the pipeline runs so concurrent
        // ledger-exactness tests see an uncontended R16 headroom.
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let root = temp_store("streaming-transport-check");
        let src = root.join("src.mp4");
        let sentinel_out = root.join("sentinel.flv");
        let sentinel = b"DO-NOT-OVERWRITE-ON-STREAM-FAIL";
        author_test_mp4(&src, 64, 48, 3);
        fs::write(&sentinel_out, sentinel).unwrap();

        // Missing endpoint must fail cleanly.
        let mut no_ep = CaptureProfile::new("Stream-No-Endpoint");
        no_ep.video.rate_control = "cbr".to_owned();
        no_ep.video.bitrate_kbps = 2_000;
        no_ep.streaming.protocol = "rtmp".to_owned();
        no_ep.streaming.endpoint.clear();
        let err_missing = execute_profile_on_media_opt(
            &no_ep,
            CaptureTarget::Streaming,
            None,
            None,
            &src,
            Some(&sentinel_out),
            true,
            None,
            "standard",
        )
        .expect_err("streaming target without endpoint must fail");
        assert!(
            err_missing.to_ascii_lowercase().contains("endpoint"),
            "{err_missing}"
        );
        assert_eq!(fs::read(&sentinel_out).unwrap(), sentinel);

        // Unreachable local loopback port must fail cleanly without touching sentinel output.
        let closed_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let closed_port = closed_listener.local_addr().unwrap().port();
        drop(closed_listener);
        let mut unreachable = no_ep.clone();
        unreachable.streaming.endpoint = format!("rtmp://127.0.0.1:{closed_port}/live/key");
        let err_connect = execute_profile_on_media_opt(
            &unreachable,
            CaptureTarget::Streaming,
            None,
            None,
            &src,
            Some(&sentinel_out),
            true,
            None,
            "standard",
        )
        .expect_err("streaming target with unreachable endpoint must fail");
        assert!(!err_connect.is_empty());
        assert_eq!(fs::read(&sentinel_out).unwrap(), sentinel);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn uncapped_batch_frames_and_runtime_options_honor_explicit_and_yolo_modes() {
        // 1. Direct batch sizing policy: zero artificial 16-frame or 32-frame caps.
        assert_eq!(
            choose_video_batch_frames(
                MemoryPolicy::Yolo,
                ResourceMode::Yolo,
                4,
                64,
                32 * 1024,
                16 * 1024,
                8 * 1024,
                None,
            )
            .unwrap(),
            64,
            "YOLO automatic mode must lift 16/32 caps and batch all frames"
        );
        assert_eq!(
            choose_video_batch_frames(
                MemoryPolicy::Yolo,
                ResourceMode::Yolo,
                4,
                64,
                32 * 1024,
                16 * 1024,
                8 * 1024,
                Some(40),
            )
            .unwrap(),
            40,
            "YOLO explicit batch_frames > 32 must be honored"
        );
        assert_eq!(
            choose_video_batch_frames(
                MemoryPolicy::Standard,
                ResourceMode::Standard,
                24,
                64,
                16 * 1024 * 1024 * 1024,
                1024 * 1024,
                1024 * 1024,
                None,
            )
            .unwrap(),
            48,
            "Standard automatic mode must scale with workers*2 without a 16-frame cap"
        );
        assert_eq!(
            choose_video_batch_frames(
                MemoryPolicy::Performance,
                ResourceMode::Performance,
                4,
                64,
                16 * 1024 * 1024 * 1024,
                1024 * 1024,
                1024 * 1024,
                Some(40),
            )
            .unwrap(),
            40,
            "Performance explicit batch_frames > 32 must be honored when memory admits it"
        );
        let tight_explicit_err = choose_video_batch_frames(
            MemoryPolicy::Standard,
            ResourceMode::Standard,
            4,
            64,
            5 * 1024 * 1024,
            1024 * 1024,
            1024 * 1024,
            Some(40),
        )
        .expect_err("Standard explicit batch_frames exceeding R16 ceiling must be refused");
        assert!(
            tight_explicit_err.contains("resident memory ceiling"),
            "{tight_explicit_err}"
        );

        // 2. Audio packet batch sizing: uncapped explicit override and YOLO auto lift.
        assert_eq!(
            choose_audio_packet_batch(MemoryPolicy::Standard, 64, None),
            DEFAULT_AUDIO_PACKET_BATCH
        );
        assert_eq!(choose_audio_packet_batch(MemoryPolicy::Yolo, 64, None), 64);
        assert_eq!(
            choose_audio_packet_batch(MemoryPolicy::Standard, 64, Some(128)),
            128
        );

        // 3. Real-media execution on a 36-frame clip (>32) proves uncapped batch_frames,
        // runtime-configurable audio_packet_batch, and runtime-configurable digest_buffer_bytes.
        let _lock = crate::overrides::test_env_lock();
        // Shared budget lock acquired after the env lock per the documented
        // lock hierarchy; held while the pipeline runs so concurrent
        // ledger-exactness tests see an uncontended R16 headroom.
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let data = crate::overrides::TestDataDir::new("custom-capture-profiles-runtime-opts");
        let root = data.path.join("media");
        fs::create_dir_all(&root).unwrap();
        let src = root.join("src-36f.mp4");
        let out_yolo = root.join("out-yolo.mp4");
        let out_std_a = root.join("out-std-a.mp4");
        let out_std_b = root.join("out-std-b.mp4");
        author_test_mp4(&src, 64, 48, 36);

        let mut profile = CaptureProfile::new("Uncapped-Runtime-Test");
        profile.video.width = 64;
        profile.video.height = 48;
        profile.video.scaling_mode = "source".to_owned();

        let yolo_res = execute_profile_on_media_with_options(
            &profile,
            CaptureTarget::Studio,
            None,
            None,
            &src,
            Some(&out_yolo),
            false,
            None,
            "yolo",
            ExecutionRuntimeOptions::default(),
        )
        .unwrap();
        assert_eq!(yolo_res["frames_encoded"], 36);
        assert_eq!(yolo_res["compute"]["batch_frames"], 36);
        assert!(yolo_res["compute"]["batch_frames"].as_u64().unwrap() > 32);

        let std_a = execute_profile_on_media_with_options(
            &profile,
            CaptureTarget::Studio,
            None,
            None,
            &src,
            Some(&out_std_a),
            false,
            Some(2),
            "standard",
            ExecutionRuntimeOptions {
                batch_frames: Some(24),
                audio_packet_batch: Some(64),
                stream_connect_timeout_ms: Some(1250),
                digest_buffer_bytes: Some(4096),
            },
        )
        .unwrap();
        assert_eq!(std_a["frames_encoded"], 36);
        assert_eq!(std_a["compute"]["batch_frames"], 24);
        assert_eq!(std_a["compute"]["audio_packet_batch"], 64);
        assert_eq!(std_a["compute"]["stream_connect_timeout_ms"], 1250);
        assert_eq!(std_a["compute"]["digest_buffer_bytes"], 4096);

        let std_b = execute_profile_on_media_with_options(
            &profile,
            CaptureTarget::Studio,
            None,
            None,
            &src,
            Some(&out_std_b),
            false,
            Some(2),
            "standard",
            ExecutionRuntimeOptions {
                batch_frames: Some(24),
                audio_packet_batch: Some(64),
                stream_connect_timeout_ms: Some(1250),
                digest_buffer_bytes: Some(131_072),
            },
        )
        .unwrap();
        assert_eq!(std_b["compute"]["digest_buffer_bytes"], 131_072);
        assert_eq!(
            std_a["sha256"], std_b["sha256"],
            "digest_buffer_bytes must change only I/O buffering, never output SHA-256"
        );

        // 4. SettingsRegistry fallback and invalid-value refusal via operation().
        let store = data.path.join("profiles");
        create_profile(&store, &profile, false).unwrap();
        let mut reg = crate::engine_cli::runtime_settings().unwrap();
        reg.set_user(
            "custom_capture_profiles.batch_frames",
            SettingValue::Int(20),
        )
        .unwrap();
        reg.set_user(
            "custom_capture_profiles.audio_packet_batch",
            SettingValue::Int(48),
        )
        .unwrap();
        reg.set_user(
            "custom_capture_profiles.stream_connect_timeout_ms",
            SettingValue::Int(250),
        )
        .unwrap();
        reg.set_user(
            "custom_capture_profiles.digest_buffer_bytes",
            SettingValue::Int(8192),
        )
        .unwrap();
        crate::engine_cli::save_runtime_settings(&reg).unwrap();

        let out_reg = root.join("out-from-registry.mp4");
        let reg_rec = operation(&json!({
            "action": "record",
            "directory": store.to_string_lossy(),
            "profile": "Uncapped-Runtime-Test",
            "target": "studio",
            "source": src.to_string_lossy(),
            "output": out_reg.to_string_lossy(),
            "resource_mode": "standard"
        }))
        .unwrap();
        assert_eq!(reg_rec["compute"]["batch_frames"], 20);
        assert_eq!(reg_rec["compute"]["audio_packet_batch"], 48);
        assert_eq!(reg_rec["compute"]["stream_connect_timeout_ms"], 250);
        assert_eq!(reg_rec["compute"]["digest_buffer_bytes"], 8192);

        // Reject invalid zero timeout/digest buffer cleanly without mutating settings.
        let bad_timeout = operation(&json!({
            "action": "apply",
            "directory": store.to_string_lossy(),
            "profile": "Uncapped-Runtime-Test",
            "target": "studio",
            "stream_connect_timeout_ms": 0
        }))
        .expect_err("zero stream_connect_timeout_ms must be refused");
        assert!(
            bad_timeout.contains("stream_connect_timeout_ms"),
            "{bad_timeout}"
        );
        let bad_buf = operation(&json!({
            "action": "record",
            "directory": store.to_string_lossy(),
            "profile": "Uncapped-Runtime-Test",
            "target": "studio",
            "source": src.to_string_lossy(),
            "output": root.join("never.mp4").to_string_lossy(),
            "digest_buffer_bytes": 0
        }))
        .expect_err("zero digest_buffer_bytes must be refused");
        assert!(bad_buf.contains("digest_buffer_bytes"), "{bad_buf}");

        // 5. Runtime stream_connect_timeout_ms actually governs live socket handshake timeout:
        // a silent loopback listener accepts TCP but never replies to RTMP C0/C1.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done_srv = Arc::clone(&done);
        let srv = std::thread::spawn(move || {
            if let Ok((_sock, _)) = listener.accept() {
                while !done_srv.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        });
        let mut stream_prof = CaptureProfile::new("Timeout-Proof");
        stream_prof.video.rate_control = "cbr".to_owned();
        stream_prof.video.bitrate_kbps = 2_000;
        stream_prof.streaming.protocol = "rtmp".to_owned();
        stream_prof.streaming.endpoint = format!("rtmp://127.0.0.1:{port}/live/stall");
        let timeout_err = execute_profile_on_media_with_options(
            &stream_prof,
            CaptureTarget::Streaming,
            None,
            None,
            &src,
            None,
            false,
            None,
            "standard",
            ExecutionRuntimeOptions {
                stream_connect_timeout_ms: Some(150),
                ..ExecutionRuntimeOptions::default()
            },
        )
        .expect_err("stalled RTMP handshake must fail after runtime connect timeout");
        done.store(true, Ordering::Release);
        let _ = srv.join();
        assert!(
            timeout_err.contains("connect timeout 150 ms"),
            "expected configured 150 ms connect timeout in error, got: {timeout_err}"
        );
    }

    #[test]
    fn profile_names_have_no_artificial_length_cap() {
        // Regression: the 80-character profile name ceiling was removed; a
        // name is bounded only by the empty and control-character rules.
        let long_name = format!("Uncapped-{}", "L".repeat(120));
        let validated = validate_profile_name(&long_name).expect("long name must validate");
        assert_eq!(validated, long_name);

        let root = temp_store("name-length");
        let store = root.join("profiles");
        let profile = CaptureProfile::new(&long_name);
        create_profile(&store, &profile, false).expect("create profile with >80-char name");
        let listed = list_profiles(&store).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, long_name);

        // Export and re-import round-trip the long name intact.
        let external = root.join("exports").join("long-name.json");
        let receipt = export_profile(&profile, &external, &store, false).unwrap();
        assert!(receipt.bytes > 0);
        let (imported, _) =
            import_profile(&store, &external, Some("Imported-Long-Name"), false).unwrap();
        assert_eq!(imported.name, "Imported-Long-Name");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn quality_limits_cite_the_per_codec_standard_range() {
        // ITU-T H.264 clause 7.4.1: Qp 0..51 at 8-bit; QpBdOffsetY =
        // 6 * (BitDepthY - 8) extends the range above 8-bit (this product's
        // H.264 path is 8-bit only).
        for codec in [
            RecordingVideoCodec::H264,
            RecordingVideoCodec::H264Intra,
            RecordingVideoCodec::AvcIntra,
        ] {
            let (min, max, citation) = video_quality_limits(codec);
            assert_eq!((min, max), (0, 51), "{}", codec.key());
            assert!(
                citation.contains("ITU-T H.264 clause 7.4.1"),
                "{}: {citation}",
                codec.key()
            );
        }
        // ITU-T H.265 clause 8.6: Qp 0..51 at 8-bit; QpBdOffset =
        // 6 * (BitDepth - 8) extends the range above 8-bit.
        let (min, max, citation) = video_quality_limits(RecordingVideoCodec::Hevc);
        assert_eq!((min, max), (0, 51));
        assert!(citation.contains("ITU-T H.265 clause 8.6"), "{citation}");
        // AV1: 8-bit base_q_idx quantization index 0..255, no 51 ceiling.
        let (min, max, citation) = video_quality_limits(RecordingVideoCodec::Av1);
        assert_eq!((min, max), (0, 255));
        assert!(citation.contains("base_q_idx"), "{citation}");
        // VP8: H.264-style QP 0..51 mapped onto the 7-bit q-index 0..127.
        let (min, max, citation) = video_quality_limits(RecordingVideoCodec::Vp8);
        assert_eq!((min, max), (0, 51));
        assert!(citation.contains("vp8"), "{citation}");
        // MJPEG: ITU-T T.81 tables scaled from QP 0..51.
        let (min, max, citation) = video_quality_limits(RecordingVideoCodec::Mjpeg);
        assert_eq!((min, max), (0, 51));
        assert!(citation.contains("T.81"), "{citation}");
        // Mezzanine: no QP quantizer, full u8 range.
        for codec in [
            RecordingVideoCodec::ProResProxy,
            RecordingVideoCodec::ProResLt,
            RecordingVideoCodec::ProRes422,
            RecordingVideoCodec::ProRes422Hq,
            RecordingVideoCodec::ProRes4444,
            RecordingVideoCodec::ProRes4444Xq,
            RecordingVideoCodec::DnxHrHq,
            RecordingVideoCodec::Vc3Hd,
            RecordingVideoCodec::Vc3Hr,
            RecordingVideoCodec::Ffv1,
        ] {
            let (min, max, citation) = video_quality_limits(codec);
            assert_eq!((min, max), (0, 255), "{}", codec.key());
            assert!(
                citation.contains("no QP quantizer"),
                "{}: {citation}",
                codec.key()
            );
        }
    }

    #[test]
    fn validate_enforces_quality_against_per_codec_ranges() {
        // H.264 family: 51 accepted, 52 rejected citing ITU-T H.264.
        for codec in ["h264", "h264_intra", "avc_intra"] {
            let mut profile = CaptureProfile::new(&format!("QP-{codec}"));
            profile.video.codec = codec.to_owned();
            profile.video.quality = 51;
            profile
                .validate()
                .unwrap_or_else(|e| panic!("{codec} quality 51 must be accepted: {e}"));
            profile.video.quality = 52;
            let err = profile
                .validate()
                .expect_err("quality 52 must be rejected for the H.264 family");
            assert!(err.contains("ITU-T H.264 clause 7.4.1"), "{err}");
            assert!(err.contains("got 52"), "{err}");
        }
        // HEVC: 51 accepted, 52 rejected citing ITU-T H.265.
        let mut profile = CaptureProfile::new("QP-hevc");
        profile.video.codec = "hevc".to_owned();
        profile.video.quality = 51;
        profile.validate().unwrap();
        profile.video.quality = 52;
        let err = profile
            .validate()
            .expect_err("hevc quality 52 must be rejected");
        assert!(err.contains("ITU-T H.265 clause 8.6"), "{err}");

        // AV1: 8-bit base_q_idx 0..255, no 51 ceiling.
        let mut profile = CaptureProfile::new("QP-av1");
        profile.video.codec = "av1".to_owned();
        profile.container = "mkv".to_owned();
        for quality in [18u8, 52, 200, 255] {
            profile.video.quality = quality;
            profile
                .validate()
                .unwrap_or_else(|e| panic!("av1 quality {quality} must be accepted: {e}"));
        }

        // VP8: QP 0..51 mapped onto the 7-bit q-index.
        let mut profile = CaptureProfile::new("QP-vp8");
        profile.video.codec = "vp8".to_owned();
        profile.container = "mkv".to_owned();
        profile.video.quality = 51;
        profile.validate().unwrap();
        profile.video.quality = 52;
        assert!(profile.validate().is_err());

        // MJPEG: ITU-T T.81 tables scaled from QP 0..51.
        let mut profile = CaptureProfile::new("QP-mjpeg");
        profile.video.codec = "mjpeg".to_owned();
        profile.container = "mov".to_owned();
        profile.video.quality = 51;
        profile.validate().unwrap();
        profile.video.quality = 52;
        let err = profile
            .validate()
            .expect_err("mjpeg quality 52 must be rejected");
        assert!(err.contains("T.81"), "{err}");

        // Mezzanine: no QP quantizer, full u8 range accepted.
        let mut profile = CaptureProfile::new("QP-prores");
        profile.video.codec = "prores".to_owned();
        profile.container = "mov".to_owned();
        profile.video.quality = 255;
        profile.validate().unwrap();
        let mut profile = CaptureProfile::new("QP-ffv1");
        profile.video.codec = "ffv1".to_owned();
        profile.container = "mkv".to_owned();
        profile.video.quality = 255;
        profile.validate().unwrap();
    }

    #[test]
    fn bframes_have_no_artificial_ceiling() {
        // No codec standard in this set defines a B-frame count limit; the
        // only bound is the u8 storage type.
        let mut profile = CaptureProfile::new("BF-uncapped");
        for bframes in [9u8, 16, 64, 255] {
            profile.video.bframes = bframes;
            profile
                .validate()
                .unwrap_or_else(|e| panic!("bframes {bframes} must be accepted: {e}"));
        }
        // The parse path accepts bframes above 8 and bounds them by u8 storage.
        let mut profile = CaptureProfile::new("BF-parse");
        let mut map = Map::new();
        map.insert("bframes".into(), json!(16));
        apply_field_overrides(&mut profile, &map).unwrap();
        assert_eq!(profile.video.bframes, 16);
        map.insert("bframes".into(), json!(300));
        let err =
            apply_field_overrides(&mut profile, &map).expect_err("bframes 300 exceeds u8 storage");
        assert!(err.contains("u8 storage"), "{err}");
    }

    #[test]
    fn quality_field_overrides_enforce_per_codec_ranges() {
        let mut profile = CaptureProfile::new("Q-override");
        let mut map = Map::new();
        map.insert("quality".into(), json!(51));
        apply_field_overrides(&mut profile, &map).unwrap();
        assert_eq!(profile.video.quality, 51);
        map.insert("quality".into(), json!(52));
        let err = apply_field_overrides(&mut profile, &map)
            .expect_err("h264 quality 52 must be rejected");
        assert!(err.contains("ITU-T H.264 clause 7.4.1"), "{err}");

        // AV1 accepts quality above the removed 51 ceiling.
        let mut profile = CaptureProfile::new("Q-override-av1");
        profile.video.codec = "av1".to_owned();
        let mut map = Map::new();
        map.insert("quality".into(), json!(200));
        apply_field_overrides(&mut profile, &map).unwrap();
        assert_eq!(profile.video.quality, 200);
        map.insert("quality".into(), json!(256));
        let err = apply_field_overrides(&mut profile, &map)
            .expect_err("quality 256 exceeds the AV1 8-bit range");
        assert!(err.contains("255"), "{err}");
    }

    /// Author a real variable-frame-rate H.264 MP4 fixture at 90 kHz timescale
    /// with the exact per-sample durations in `durations_90k`.
    fn author_vfr_test_mp4(path: &Path, width: usize, height: usize, durations_90k: &[u32]) {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let cfg = H264EncoderConfig {
            rate_control: RateControlMode::Cqp { qp: 20 },
            keyframe_interval: 1,
            use_cabac: false,
            ..H264EncoderConfig::new(width, height, 30, 1_500)
        };
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut writer = mp4::Mp4Writer::create(
            path,
            width as u32,
            height as u32,
            30,
            &crate::media_pipeline::types::MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_picture_rate(90_000, 1).unwrap();
        writer.set_video_config(enc.avcc_record());
        let mut pts_ticks = 0u64;
        for (i, &dur) in durations_90k.iter().enumerate() {
            let mut y = vec![0u8; width * height];
            for r in 0..height {
                for c in 0..width {
                    y[r * width + c] = ((40 + c * 2 + r + i * 25) % 235) as u8;
                }
            }
            let uv = vec![128u8; (width / 2) * (height / 2)];
            let pts_us = (pts_ticks * 1_000_000) / 90_000;
            let (coded, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_us, i == 0);
            writer
                .write_video_sample(&coded.avcc_sample, coded.keyframe)
                .unwrap();
            pts_ticks += u64::from(dur);
        }
        writer.set_video_durations(durations_90k).unwrap();
        writer.finish().unwrap();
    }

    #[test]
    fn vfr_timing_preserved_across_mp4_mkv_and_flv_roundtrip() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let root = temp_store("vfr-timing-preservation");
        let src_vfr_mp4 = root.join("source-vfr.mp4");
        // Non-uniform 90 kHz frame durations: ~16.7ms, 60ms, 20ms, 100ms, 45ms.
        // Includes intervals both below and above 33 ms so any 33 ms floor or
        // constant-interval synthesis fails immediately.
        let src_durations_90k = [1_500u32, 5_400, 1_800, 9_000, 4_050];
        author_vfr_test_mp4(&src_vfr_mp4, 64, 48, &src_durations_90k);

        let mut vfr_mp4_profile = CaptureProfile::new("VFR-MP4");
        vfr_mp4_profile.container = "mp4".to_owned();
        vfr_mp4_profile.video.width = 64;
        vfr_mp4_profile.video.height = 48;
        vfr_mp4_profile.video.scaling_mode = "source".to_owned();
        vfr_mp4_profile.video.frame_timing = "vfr".to_owned();

        // 1. MP4 -> VFR MP4 preserves exact variable sample durations.
        let out_vfr_mp4 = root.join("out-vfr.mp4");
        let rec_mp4 = execute_profile_on_media(
            &vfr_mp4_profile,
            CaptureTarget::Studio,
            None,
            None,
            &src_vfr_mp4,
            &out_vfr_mp4,
            false,
            None,
            "standard",
        )
        .unwrap();
        assert_eq!(rec_mp4["cfr"], false);
        assert_eq!(rec_mp4["frames_encoded"], src_durations_90k.len() as u64);
        let tracks = mp4::read_tracks(&out_vfr_mp4).unwrap();
        let vtrack = tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(vtrack.timescale, 90_000);
        assert_eq!(
            vtrack.sample_durations, src_durations_90k,
            "VFR MP4 output must preserve variable source frame durations"
        );

        // 2. MP4 -> VFR MKV preserves non-uniform block timestamps (including <33 ms gaps).
        let mut vfr_mkv_profile = vfr_mp4_profile.clone();
        vfr_mkv_profile.container = "mkv".to_owned();
        let out_vfr_mkv = root.join("out-vfr.mkv");
        execute_profile_on_media(
            &vfr_mkv_profile,
            CaptureTarget::Studio,
            None,
            None,
            &src_vfr_mp4,
            &out_vfr_mkv,
            false,
            None,
            "standard",
        )
        .unwrap();
        let mkv_idx = mkv::index_mkv_media(&out_vfr_mkv).unwrap();
        let mkv_vnum = mkv_idx
            .tracks
            .iter()
            .find(|t| t.track_type == 1)
            .unwrap()
            .track_number;
        let mkv_pts: Vec<u64> = mkv_idx
            .blocks
            .iter()
            .filter(|b| b.track_number == mkv_vnum)
            .map(|b| b.pts_ms)
            .collect();
        assert_eq!(mkv_pts, vec![0, 16, 76, 96, 196]);

        // 3. MKV -> VFR MP4 round-trip preserves variable timing without 33 ms floor.
        let out_from_mkv = root.join("from-vfr-mkv.mp4");
        execute_profile_on_media(
            &vfr_mp4_profile,
            CaptureTarget::Studio,
            None,
            None,
            &out_vfr_mkv,
            &out_from_mkv,
            false,
            None,
            "standard",
        )
        .unwrap();
        let from_mkv_tracks = mp4::read_tracks(&out_from_mkv).unwrap();
        let from_mkv_v = from_mkv_tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(from_mkv_v.timescale, 90_000);
        // Deltas from MKV pts [0, 16, 76, 96, 196 ms] -> [16, 60, 20, 100, 100 ms] = [1440, 5400, 1800, 9000, 9000] ticks.
        assert_eq!(
            from_mkv_v.sample_durations,
            vec![1_440, 5_400, 1_800, 9_000, 9_000],
            "MKV reader must preserve <33 ms and variable VFR timestamps"
        );

        // 4. MP4 -> VFR FLV and FLV -> VFR MP4 round-trip preserve variable timing without 33 ms floor.
        let mut vfr_flv_profile = vfr_mp4_profile.clone();
        vfr_flv_profile.container = "flv".to_owned();
        let out_vfr_flv = root.join("out-vfr.flv");
        execute_profile_on_media(
            &vfr_flv_profile,
            CaptureTarget::Studio,
            None,
            None,
            &src_vfr_mp4,
            &out_vfr_flv,
            false,
            None,
            "standard",
        )
        .unwrap();
        let flv_idx = index_flv_media(&out_vfr_flv).unwrap();
        let flv_pts: Vec<u64> = flv_idx.video_tags.iter().map(|t| t.pts_ms).collect();
        assert_eq!(flv_pts, vec![0, 16, 76, 96, 196]);

        let out_from_flv = root.join("from-vfr-flv.mp4");
        execute_profile_on_media(
            &vfr_mp4_profile,
            CaptureTarget::Studio,
            None,
            None,
            &out_vfr_flv,
            &out_from_flv,
            false,
            None,
            "standard",
        )
        .unwrap();
        let from_flv_tracks = mp4::read_tracks(&out_from_flv).unwrap();
        let from_flv_v = from_flv_tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(from_flv_v.timescale, 90_000);
        assert_eq!(
            from_flv_v.sample_durations,
            vec![1_440, 5_400, 1_800, 9_000, 9_000],
            "FLV reader must preserve <33 ms and variable VFR timestamps"
        );

        // 5. Contrast with CFR: CFR produces uniform constant durations.
        let mut cfr_profile = vfr_mp4_profile.clone();
        cfr_profile.video.frame_timing = "cfr".to_owned();
        cfr_profile.video.fps_num = 30;
        cfr_profile.video.fps_den = 1;
        let out_cfr_mp4 = root.join("out-cfr.mp4");
        let rec_cfr = execute_profile_on_media(
            &cfr_profile,
            CaptureTarget::Studio,
            None,
            None,
            &src_vfr_mp4,
            &out_cfr_mp4,
            false,
            None,
            "standard",
        )
        .unwrap();
        assert_eq!(rec_cfr["cfr"], true);
        let cfr_tracks = mp4::read_tracks(&out_cfr_mp4).unwrap();
        let cfr_v = cfr_tracks.iter().find(|t| t.is_video()).unwrap();
        assert!(
            cfr_v
                .sample_durations
                .iter()
                .all(|&d| d == cfr_v.sample_durations[0]),
            "CFR output must carry uniform sample durations: {:?}",
            cfr_v.sample_durations
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn per_codec_sample_rates_and_registry_bframes_above_eight() {
        // PCM and FLAC accept positive sample rates below 8000 Hz.
        let mut pcm = CaptureProfile::new("LowRate-PCM");
        pcm.container = "mkv".to_owned();
        pcm.audio.codec = "pcm".to_owned();
        pcm.audio.sample_rate_hz = 4_000;
        pcm.validate().expect("PCM 4000 Hz must validate");

        let mut flac = CaptureProfile::new("LowRate-FLAC");
        flac.container = "mkv".to_owned();
        flac.audio.codec = "flac".to_owned();
        flac.audio.sample_rate_hz = 4_000;
        flac.validate().expect("FLAC 4000 Hz must validate");

        // AAC enforces ISO/IEC 14496-3 Table 1.18 index 0xB (8000 Hz minimum).
        let mut aac = CaptureProfile::new("LowRate-AAC");
        aac.audio.codec = "aac".to_owned();
        aac.audio.sample_rate_hz = 4_000;
        let aac_err = aac.validate().expect_err("AAC 4000 Hz must be rejected");
        assert!(aac_err.contains("ISO/IEC 14496-3 Table 1.18"), "{aac_err}");

        // Applying bframes > 8 to SettingsRegistry and EngineSettings propagates
        // un-clamped into ContainerEncodeOptions, Basic capture, and Studio capture.
        for bf in [9u8, 16, 255] {
            let mut profile = CaptureProfile::new(&format!("BF-Reg-{bf}"));
            profile.video.bframes = bf;
            let mut reg = SettingsRegistry::new();
            let mut engine = EngineSettings::default();
            apply_profile_to_registry(&profile, ApplyTarget::All, None, None, &mut reg).unwrap();
            apply_profile_to_engine_settings(&profile, ApplyTarget::All, None, None, &mut engine)
                .unwrap();
            assert_eq!(reg.get_int("output.bframes").unwrap(), i64::from(bf));
            assert_eq!(engine.basic.bframes, u32::from(bf));
            assert_eq!(engine.studio.bframes, u32::from(bf));

            let mut opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Mp4,
                64,
                48,
                (30, 1),
                1_500,
                Some((48_000, 2)),
            );
            opts.apply_registry(&reg).unwrap();
            assert_eq!(
                opts.bframes, bf,
                "ContainerEncodeOptions::apply_registry must preserve bframes={bf} without clamping at 8"
            );

            let basic_opts = crate::screen_capture::basic::build_basic_container_options(
                RecordingContainer::Mp4,
                64,
                48,
                30,
                1_500,
                Some((48_000, 2)),
                true,
                crate::screen_capture::config::EncoderPreference::Software,
                "h264",
                "vbr",
                30,
                Some(&reg),
            )
            .unwrap();
            assert_eq!(
                basic_opts.bframes, bf,
                "Basic capture consumer must preserve applied profile bframes={bf}"
            );

            let studio_opts =
                crate::screen_capture::studio::recorder::build_studio_container_options(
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
                studio_opts.bframes, bf,
                "Studio capture consumer must preserve applied profile bframes={bf}"
            );
        }
    }

    #[test]
    fn delivery_presets_wired_through_public_operations_and_bframes_default_bound() {
        let root = temp_store("delivery-presets-wired");
        let store = root.join("profiles");

        // 1. list exposes delivery_preset_ids from PresetCatalog::ids().
        let listed = operation(&json!({
            "action": "list",
            "directory": store.to_string_lossy(),
        }))
        .unwrap();
        let ids: Vec<&str> = listed["delivery_preset_ids"]
            .as_array()
            .expect("delivery_preset_ids array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(ids.contains(&"optical-dvd"));
        assert!(ids.contains(&"optical-bluray"));
        assert!(ids.contains(&"web-streaming"));

        // 2. show on a built-in delivery preset includes 1-minute estimate & compatibility.
        let shown = operation(&json!({
            "action": "show",
            "directory": store.to_string_lossy(),
            "profile": "optical-dvd",
        }))
        .unwrap();
        assert_eq!(shown["built_in"], true);
        assert_eq!(shown["delivery_estimate"]["duration_seconds"], 60.0);
        assert!(shown["delivery_estimate"]["total_bytes"].as_u64().unwrap() > 0);
        assert_eq!(shown["delivery_compatibility"]["compatible"], true);

        // 3. validate on a built-in delivery preset applies overrides through
        //    PresetCatalog::apply_overrides -> DeliveryPreset::apply_field and
        //    reports DVD target limit violations via delivery_presets::compatibility.
        let dvd_over = operation(&json!({
            "action": "validate",
            "directory": store.to_string_lossy(),
            "profile": "optical-dvd",
            "bitrate_kbps": 15_000,
        }))
        .unwrap();
        assert_eq!(dvd_over["built_in"], true);
        assert_eq!(dvd_over["valid"], false);
        assert_eq!(dvd_over["delivery_compatibility"]["compatible"], false);
        let checks = dvd_over["delivery_compatibility"]["checks"]
            .as_array()
            .expect("compatibility checks");
        assert!(checks
            .iter()
            .any(|c| { c["field"] == "video bitrate" && c["compatible"] == false }));

        // 4. export on built-in delivery presets uses PresetCatalog::export_json.
        let exported_path = root.join("exports").join("delivery-catalog.json");
        let exp = operation(&json!({
            "action": "export",
            "directory": store.to_string_lossy(),
            "profile": "delivery-presets",
            "path": exported_path.to_string_lossy(),
        }))
        .unwrap();
        assert_eq!(exp["format"], delivery_presets::FORMAT_MARKER);
        assert_eq!(exp["built_in"], true);
        assert!(exported_path.is_file());

        // 5. import reads a disc-delivery-presets file via PresetCatalog::import_json.
        let imp = operation(&json!({
            "action": "import",
            "directory": store.to_string_lossy(),
            "path": exported_path.to_string_lossy(),
            "profile": "optical-bluray",
            "new_name": "Imported-Bluray-Copy",
        }))
        .unwrap();
        assert_eq!(imp["name"], "Imported-Bluray-Copy");
        assert_eq!(imp["profile"]["video"]["width"], 1920);
        assert_eq!(imp["profile"]["video"]["height"], 1080);
        assert_eq!(imp["profile"]["video"]["fps_num"], 24_000);
        assert_eq!(imp["profile"]["video"]["fps_den"], 1_001);

        // 6. Saved defaults enforce the u8 encoder field bound (0..=255) on bframes.
        let mut ok_defaults = Map::new();
        ok_defaults.insert("bframes".to_owned(), json!(255));
        assert!(validate_defaults(&ok_defaults).is_ok());

        let mut bad_defaults = Map::new();
        bad_defaults.insert("bframes".to_owned(), json!(256));
        let err = validate_defaults(&bad_defaults)
            .expect_err("saved default bframes=256 must fail validation");
        assert!(err.contains("255"), "{err}");

        let _ = fs::remove_dir_all(&root);
    }
}
