//! File-backed time remapping with broadcast, streaming, and edit-ready delivery.
//!
//! Source time is measured in seconds and drives both high-precision picture
//! synthesis (8/10/12/16-bit, 4:2:0/4:2:2/4:4:4, alpha, HDR colourimetry) and
//! curve-aware pitch-preserving audio remapping across every soundtrack within
//! the active R16 memory budget.
use super::{
    active_topology, field, refuse_parent_dir_segments, save, validate_new_output_path,
};
use crate::audio_mastering::Soundtrack;
use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, ExtraAudioTrackConfig, PrecisionMatroskaSink,
    RecordingAudioCodec, RecordingContainer, RecordingVideoCodec, TimedPacket,
};
use crate::footage::{
    self, pack_b64a, pack_v210, pack_yuv16, yuv16_fourcc, PrecisionFrame, PrecisionVideoReader,
};
use crate::legacy_footage::{
    hevc::HevcPrecisionIntraEncoder, AviStreamWriter, AviVideoCodec,
};
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    ac3,
    audio_sync::try_gcc_phat_lag,
    compute::{active_pool_threads, parallel_for_measured, parallel_map, ComputeTopology, SyncPtr},
    h264::{
        estimate_yuv420p_frame_complexity, H264EncoderConfig, RateControlMode, RealH264Encoder,
    },
    mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
    vp8::Vp8Encoder,
};
use disc_library::audio_codecs::{alac, AudioFormat};
use disc_library::time_remap::{
    blend, blend_yuv, estimate_motion_with_conv, estimate_motion_yuv_with_conv,
    occlusion_from_flows, stretch_audio_layout, synthesize, synthesize_yuv,
    AudioStretchMode, ChromaSubsampling, ColorMetadata, Conv3x3Op, Direction, FrameSample,
    Interpolation, MotionPair, MotionSettings, Picture, RampLayout, RampSegment, RampShape,
    SpeedProfile, SpeedRamp, YuvPicture,
};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

mod timeline;
use timeline::{FrameRate, Timeline, Timing};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoContainer {
    Mp4,
    HybridMp4,
    Fmp4,
    Mov,
    Mkv,
    WebM,
    Avi,
    Ts,
    Flv,
}

impl VideoContainer {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mp4" => Some(Self::Mp4),
            "hybrid_mp4" | "hybrid-mp4" => Some(Self::HybridMp4),
            "fmp4" | "fragmented_mp4" => Some(Self::Fmp4),
            "mov" | "qt" | "quicktime" => Some(Self::Mov),
            "mkv" | "matroska" => Some(Self::Mkv),
            "webm" => Some(Self::WebM),
            "avi" => Some(Self::Avi),
            "ts" | "mpegts" | "mpeg-ts" | "m2ts" => Some(Self::Ts),
            "flv" => Some(Self::Flv),
            _ => None,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::HybridMp4 => "hybrid_mp4",
            Self::Fmp4 => "fmp4",
            Self::Mov => "mov",
            Self::Mkv => "mkv",
            Self::WebM => "webm",
            Self::Avi => "avi",
            Self::Ts => "ts",
            Self::Flv => "flv",
        }
    }

    fn from_extension(path: &Path) -> Result<Self, String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        match ext.as_str() {
            "mp4" | "m4v" => Ok(Self::Mp4),
            "mov" => Ok(Self::Mov),
            "mkv" => Ok(Self::Mkv),
            "webm" => Ok(Self::WebM),
            "avi" => Ok(Self::Avi),
            "ts" | "m2ts" => Ok(Self::Ts),
            "flv" => Ok(Self::Flv),
            "" => Err("Unsupported video output container (missing file extension; expected mp4, mov, mkv, webm, avi, ts, or flv)".into()),
            other => Err(format!(
                "Unsupported video output container extension .{other} (expected mp4, mov, mkv, webm, avi, ts, or flv)"
            )),
        }
    }

    fn accepts_extension(self, path: &Path) -> bool {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        match self {
            Self::Mp4 | Self::HybridMp4 | Self::Fmp4 => matches!(ext.as_str(), "mp4" | "m4v"),
            Self::Mov => ext == "mov",
            Self::Mkv => ext == "mkv",
            Self::WebM => ext == "webm",
            Self::Avi => ext == "avi",
            Self::Ts => matches!(ext.as_str(), "ts" | "m2ts"),
            Self::Flv => ext == "flv",
        }
    }

    fn to_recording_container(self) -> Option<RecordingContainer> {
        match self {
            Self::Mp4 => Some(RecordingContainer::Mp4),
            Self::HybridMp4 => Some(RecordingContainer::HybridMp4),
            Self::Fmp4 => Some(RecordingContainer::FragmentedMp4),
            Self::Mov => Some(RecordingContainer::QuickTime),
            Self::Mkv => Some(RecordingContainer::Matroska),
            Self::WebM => Some(RecordingContainer::WebM),
            Self::Ts => Some(RecordingContainer::MpegTs),
            Self::Flv => Some(RecordingContainer::Flv),
            Self::Avi => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoCodecChoice {
    Auto,
    H264,
    H264Intra,
    HevcIntra,
    V210,
    Yuv16,
    Rgba16,
    Vp8,
}

impl VideoCodecChoice {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "h264" | "avc" | "avc1" => Ok(Self::H264),
            "h264_intra" | "avc_intra" | "intra" => Ok(Self::H264Intra),
            "hevc_intra" | "hevc" | "h265" | "hvc1" => Ok(Self::HevcIntra),
            "v210" | "yuv10_422" | "mezzanine_10bit" => Ok(Self::V210),
            "yuv16" | "p016" | "y216" | "y416" | "mezzanine_16bit" => Ok(Self::Yuv16),
            "rgba16" | "b64a" | "rgba" | "alpha" => Ok(Self::Rgba16),
            "vp8" => Ok(Self::Vp8),
            other => Err(format!(
                "Unknown video_codec {other:?} (expected auto, h264, h264_intra, hevc_intra, v210, yuv16, rgba16, or vp8)"
            )),
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::H264 => "h264",
            Self::H264Intra => "h264_intra",
            Self::HevcIntra => "hevc_intra",
            Self::V210 => "v210",
            Self::Yuv16 => "yuv16",
            Self::Rgba16 => "rgba16",
            Self::Vp8 => "vp8",
        }
    }

    fn is_uncompressed_mezzanine(self) -> bool {
        matches!(self, Self::V210 | Self::Yuv16 | Self::Rgba16)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioCodecChoice {
    Auto,
    Aac,
    Pcm,
    Flac,
    Alac,
    Ac3,
    Vorbis,
}

impl AudioCodecChoice {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "aac" => Ok(Self::Aac),
            "pcm" | "wav" | "lpcm" => Ok(Self::Pcm),
            "flac" => Ok(Self::Flac),
            "alac" => Ok(Self::Alac),
            "ac3" | "ac-3" => Ok(Self::Ac3),
            "vorbis" => Ok(Self::Vorbis),
            other => Err(format!(
                "Unknown audio_codec {other:?} (expected auto, aac, pcm, flac, alac, ac3, or vorbis)"
            )),
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Aac => "aac",
            Self::Pcm => "pcm",
            Self::Flac => "flac",
            Self::Alac => "alac",
            Self::Ac3 => "ac3",
            Self::Vorbis => "vorbis",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RateControlChoice {
    Vbr1Pass,
    Vbr2Pass,
    Cbr,
    Cqp,
    Crf,
    Lossless,
}

impl RateControlChoice {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "vbr" | "vbr_1pass" | "vbr1" => Ok(Self::Vbr1Pass),
            "vbr_2pass" | "vbr2" | "2pass" => Ok(Self::Vbr2Pass),
            "cbr" => Ok(Self::Cbr),
            "cqp" => Ok(Self::Cqp),
            "crf" => Ok(Self::Crf),
            "lossless" => Ok(Self::Lossless),
            other => Err(format!(
                "Unknown rate_control {other:?} (expected vbr_1pass, vbr_2pass, cbr, cqp, crf, or lossless)"
            )),
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Vbr1Pass => "vbr_1pass",
            Self::Vbr2Pass => "vbr_2pass",
            Self::Cbr => "cbr",
            Self::Cqp => "cqp",
            Self::Crf => "crf",
            Self::Lossless => "lossless",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioResyncMode {
    Exact,
    Auto,
    None,
}

impl AudioResyncMode {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "exact" => Ok(Self::Exact),
            "auto" => Ok(Self::Auto),
            "none" | "off" => Ok(Self::None),
            other => Err(format!(
                "Unknown audio_resync {other:?} (expected exact, auto, or none)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcceleratorChoice {
    Auto,
    Gpu,
    Npu,
    Cpu,
}

impl AcceleratorChoice {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "npu" => Ok(Self::Npu),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "Unknown accelerator {other:?} (expected auto, gpu, npu, or cpu)"
            )),
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Npu => "npu",
            Self::Cpu => "cpu",
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum RampShapeSpec {
    Linear,
    Bezier {
        first: Option<f64>,
        second: Option<f64>,
    },
    EaseIn,
    EaseOut,
    EaseInOut,
}

impl RampShapeSpec {
    fn resolve(self, from: f64, to: f64) -> RampShape {
        match self {
            Self::Linear => RampShape::Linear,
            Self::Bezier { first, second } => RampShape::Bezier {
                first: first.unwrap_or(from),
                second: second.unwrap_or(to),
            },
            Self::EaseIn => RampShape::Bezier {
                first: from,
                second: from + (to - from) * 0.25,
            },
            Self::EaseOut => RampShape::Bezier {
                first: from + (to - from) * 0.75,
                second: to,
            },
            Self::EaseInOut => RampShape::Bezier {
                first: from,
                second: to,
            },
        }
    }
}

#[derive(Debug, Clone)]
struct SpeedPointSpec {
    at_seconds: f64,
    speed: f64,
    direction: Option<Direction>,
    shape: Option<RampShapeSpec>,
    hold_seconds: f64,
}

#[derive(Debug, Clone)]
enum SegmentSpec {
    Play {
        start: f64,
        end: f64,
        from_speed: f64,
        to_speed: f64,
        direction: Direction,
        shape: RampShapeSpec,
    },
    Hold {
        at: f64,
        duration: f64,
    },
}

struct Options {
    speed: f64,
    direction: Direction,
    ramp_shape: RampShapeSpec,
    points: Vec<SpeedPointSpec>,
    segments: Vec<SegmentSpec>,
    method: Interpolation,
    scene_cut_threshold: Option<f64>,
    requested_workers: usize,
    refinements: Option<u32>,
    search_radius: Option<u32>,
    window_radius: Option<u32>,
    audio_format: Option<AudioFormat>,
    video_container: Option<VideoContainer>,
    video_codec: VideoCodecChoice,
    audio_codec: AudioCodecChoice,
    rate_control: RateControlChoice,
    rate_control_explicit: bool,
    bitrate_kbps: Option<u32>,
    max_bitrate_kbps: Option<u32>,
    qp: Option<u8>,
    crf_tenths: Option<u16>,
    passes: Option<u32>,
    /// None selects a constant clock at the source rate after probing.
    timing: Option<Timing>,
    keyframe_interval: Option<u32>,
    bit_depth: Option<u8>,
    chroma: Option<ChromaSubsampling>,
    preserve_alpha: Option<bool>,
    audio_mode: AudioStretchMode,
    audio_resync: AudioResyncMode,
    audio_sync_offset_ms: i64,
    audio_sync_max_offset_ms: u64,
    audio_resync_horizon_ms: u64,
    sync_reference: Option<String>,
    audio_bitrate_kbps: Option<u32>,
    audio_bit_depth: Option<u16>,
    accelerator: AcceleratorChoice,
}

/// Check saved settings and pipeline steps without opening a source or
/// inventing a duration. Only actual execution can check the final timestamp.
pub(crate) fn validate_remap_options(fields: &Map<String, Value>) -> Result<(), String> {
    Options::parse(fields).map(|_| ())
}

fn parse_direction(raw: &str) -> Result<Direction, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "forward" => Ok(Direction::Forward),
        "reverse" | "backward" => Ok(Direction::Reverse),
        other => Err(format!(
            "Unknown direction {other:?} (expected forward or reverse)"
        )),
    }
}

fn parse_control_speed(value: &Value, label: &str) -> Result<f64, String> {
    value
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| format!("Invalid {label}: expected positive finite control speed"))
}

fn parse_ramp_shape(
    raw: Option<&str>,
    bezier_first: Option<&Value>,
    bezier_second: Option<&Value>,
) -> Result<RampShapeSpec, String> {
    let custom_first = bezier_first
        .map(|v| parse_control_speed(v, "bezier_first"))
        .transpose()?;
    let custom_second = bezier_second
        .map(|v| parse_control_speed(v, "bezier_second"))
        .transpose()?;
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("linear") => {
            if custom_first.is_some() || custom_second.is_some() {
                Ok(RampShapeSpec::Bezier {
                    first: custom_first,
                    second: custom_second,
                })
            } else {
                Ok(RampShapeSpec::Linear)
            }
        }
        Some("bezier") => Ok(RampShapeSpec::Bezier {
            first: custom_first,
            second: custom_second,
        }),
        Some("ease_in") => {
            if custom_first.is_some() || custom_second.is_some() {
                Ok(RampShapeSpec::Bezier {
                    first: custom_first,
                    second: custom_second,
                })
            } else {
                Ok(RampShapeSpec::EaseIn)
            }
        }
        Some("ease_out") => {
            if custom_first.is_some() || custom_second.is_some() {
                Ok(RampShapeSpec::Bezier {
                    first: custom_first,
                    second: custom_second,
                })
            } else {
                Ok(RampShapeSpec::EaseOut)
            }
        }
        Some("ease_in_out") => {
            if custom_first.is_some() || custom_second.is_some() {
                Ok(RampShapeSpec::Bezier {
                    first: custom_first,
                    second: custom_second,
                })
            } else {
                Ok(RampShapeSpec::EaseInOut)
            }
        }
        Some(other) => Err(format!(
            "Unknown ramp_shape {other:?} (expected linear, bezier, ease_in, ease_out, or ease_in_out)"
        )),
    }
}

fn parse_target_fps_value(value: &Value) -> Result<Option<(u32, u32)>, String> {
    if value.is_null() {
        return Ok(None);
    }
    if let Some(num) = value.as_f64() {
        if !num.is_finite() || num < 0.0 {
            return Err("Invalid target_fps: must be a finite non-negative frame rate".into());
        }
        if num == 0.0 {
            return Ok(None);
        }
        let ratio = rational_fps_from_f64(num)?;
        FrameRate::new(ratio)?;
        return Ok(Some(ratio));
    }
    if let Some(raw) = value.as_str() {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("source")
            || trimmed.eq_ignore_ascii_case("auto")
        {
            return Ok(None);
        }
        if let Some((n_str, d_str)) = trimmed.split_once('/') {
            let n: u32 = n_str
                .trim()
                .parse()
                .map_err(|_| "Invalid target_fps rational numerator")?;
            let d: u32 = d_str
                .trim()
                .parse()
                .map_err(|_| "Invalid target_fps rational denominator")?;
            if n == 0 || d == 0 {
                return Err("Invalid target_fps rational rate".into());
            }
            let ratio = reduce_ratio(n, d);
            FrameRate::new(ratio)?;
            return Ok(Some(ratio));
        }
        let parsed: f64 = trimmed
            .parse()
            .map_err(|_| "Invalid target_fps: expected positive number or N/D rational")?;
        if !parsed.is_finite() || parsed <= 0.0 {
            return Err("Invalid target_fps: must be a positive finite frame rate".into());
        }
        let ratio = rational_fps_from_f64(parsed)?;
        FrameRate::new(ratio)?;
        return Ok(Some(ratio));
    }
    Err("Invalid target_fps".into())
}

fn reduce_ratio(mut num: u32, mut den: u32) -> (u32, u32) {
    let (mut a, mut b) = (num, den);
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    if a > 1 {
        num /= a;
        den /= a;
    }
    (num, den)
}

fn rational_fps_from_f64(fps: f64) -> Result<(u32, u32), String> {
    if !fps.is_finite() || fps <= 0.0 || fps > 1_000_000_000.0 {
        return Err("Invalid frame rate for the nanosecond presentation clock".into());
    }
    for &(approx, num, den) in &[
        (23.976, 24_000u32, 1001u32),
        (29.97, 30_000u32, 1001u32),
        (47.952, 48_000u32, 1001u32),
        (59.94, 60_000u32, 1001u32),
        (119.88, 120_000u32, 1001u32),
    ] {
        if (fps - approx).abs() < 0.002 {
            return Ok((num, den));
        }
    }
    let rounded = fps.round();
    if (fps - rounded).abs() < 1e-4 && rounded >= 1.0 && rounded <= 1_000_000_000.0 {
        return Ok((rounded as u32, 1));
    }
    for scale in [1_000u32, 100, 10, 1, 1_000_000] {
        let scaled = (fps * f64::from(scale)).round();
        if scaled.is_finite() && scaled >= 1.0 && scaled <= f64::from(u32::MAX) {
            let ratio = reduce_ratio(scaled as u32, scale);
            if FrameRate::new(ratio).is_ok() {
                return Ok(ratio);
            }
        }
    }
    Err("target_fps overflows rational clock".into())
}

impl Options {
    fn parse(fields: &Map<String, Value>) -> Result<Self, String> {
        for key in fields.keys() {
            match key.as_str() {
                "source"
                | "output"
                | "speed"
                | "direction"
                | "ramp_shape"
                | "speed_points"
                | "segments"
                | "interpolation"
                | "scene_cut_threshold"
                | "workers"
                | "refinements"
                | "search_radius"
                | "window_radius"
                | "media"
                | "format"
                | "container"
                | "video_codec"
                | "audio_codec"
                | "rate_control"
                | "bitrate_kbps"
                | "max_bitrate_kbps"
                | "qp"
                | "crf"
                | "passes"
                | "target_fps"
                | "target_fps_num"
                | "target_fps_den"
                | "cfr"
                | "keyframe_interval"
                | "bit_depth"
                | "chroma"
                | "preserve_alpha"
                | "audio_mode"
                | "audio_resync"
                | "audio_sync_offset_ms"
                | "audio_sync_max_offset_ms"
                | "audio_resync_horizon_ms"
                | "sync_reference"
                | "audio_bitrate_kbps"
                | "audio_bit_depth"
                | "accelerator" => {}
                _ => return Err(format!("Unknown time_remap field {key:?}")),
            }
        }
        let uint = |key: &str| {
            fields
                .get(key)
                .map(|value| {
                    value
                        .as_u64()
                        .and_then(|n| u32::try_from(n).ok())
                        .ok_or_else(|| format!("Invalid {key}"))
                })
                .transpose()
        };
        let bitrate_kbps = uint("bitrate_kbps")?.filter(|&v| v > 0);
        let max_bitrate_kbps = uint("max_bitrate_kbps")?.filter(|&v| v > 0);
        if let (Some(target), Some(max_br)) = (bitrate_kbps, max_bitrate_kbps) {
            if max_br < target {
                return Err(format!(
                    "max_bitrate_kbps ({max_br}) must be greater than or equal to bitrate_kbps ({target})"
                ));
            }
        }
        if fields.get("media").is_some_and(|value| !value.is_boolean()) {
            return Err("Invalid media".into());
        }
        let cfr = match fields.get("cfr") {
            None => true,
            Some(v) => v.as_bool().ok_or("Invalid cfr")?,
        };
        let preserve_alpha = fields
            .get("preserve_alpha")
            .map(|v| v.as_bool().ok_or("Invalid preserve_alpha"))
            .transpose()?;

        let mut audio_format = None;
        let mut video_container = None;
        if let Some(value) = fields.get("format") {
            let raw = value.as_str().ok_or("Invalid format")?;
            if !raw.trim().is_empty() && !raw.trim().eq_ignore_ascii_case("auto") {
                if let Some(vc) = VideoContainer::parse(raw) {
                    video_container = Some(vc);
                    if vc == VideoContainer::Mp4 {
                        audio_format = Some(AudioFormat::Mp4);
                    }
                } else {
                    audio_format = AudioFormat::parse_option(raw)?;
                }
            }
        }
        if let Some(value) = fields.get("container") {
            let raw = value.as_str().ok_or("Invalid container")?;
            if !raw.trim().is_empty() && !raw.trim().eq_ignore_ascii_case("auto") {
                let parsed = VideoContainer::parse(raw).ok_or_else(|| {
                    format!(
                        "Unknown container {raw:?} (expected auto, mp4, hybrid_mp4, fmp4, mov, mkv, webm, avi, ts, or flv)"
                    )
                })?;
                if let Some(existing) = video_container {
                    if existing != parsed {
                        return Err("Conflicting format and container values".into());
                    }
                }
                video_container = Some(parsed);
            }
        }

        let video_codec = match fields.get("video_codec") {
            None => VideoCodecChoice::Auto,
            Some(v) => VideoCodecChoice::parse(v.as_str().ok_or("Invalid video_codec")?)?,
        };
        let audio_codec = match fields.get("audio_codec") {
            None => AudioCodecChoice::Auto,
            Some(v) => AudioCodecChoice::parse(v.as_str().ok_or("Invalid audio_codec")?)?,
        };
        let rate_control_explicit = fields
            .get("rate_control")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        let mut rate_control = match fields.get("rate_control") {
            None => RateControlChoice::Vbr1Pass,
            Some(v) => RateControlChoice::parse(v.as_str().ok_or("Invalid rate_control")?)?,
        };
        let passes = uint("passes")?.filter(|&p| p > 0);
        if let Some(p) = passes {
            if !matches!(p, 1 | 2) {
                return Err("Invalid passes: must be 1 or 2".into());
            }
            if p == 2 && rate_control == RateControlChoice::Vbr1Pass {
                rate_control = RateControlChoice::Vbr2Pass;
            }
        }
        let qp = match fields.get("qp") {
            None => None,
            Some(v) => {
                let n = v.as_u64().ok_or("Invalid qp")?;
                if n > 51 {
                    return Err("Invalid qp: must be within 0..=51".into());
                }
                Some(n as u8)
            }
        };
        let crf_tenths = match fields.get("crf") {
            None => None,
            Some(v) => {
                let n = crate::frame_interpolation::validate_crf(v)?;
                Some((n * 10.0).round() as u16)
            }
        };
        let keyframe_interval = match uint("keyframe_interval")? {
            Some(0) => None,
            other => other,
        };
        let target_fps = if let Some(val) = fields.get("target_fps") {
            parse_target_fps_value(val)?
        } else {
            let num = uint("target_fps_num")?;
            let den = uint("target_fps_den")?;
            match (num, den) {
                (None, None) | (Some(0), None) | (Some(0), Some(1)) => None,
                (Some(n), Some(d)) if n > 0 && d > 0 => Some(reduce_ratio(n, d)),
                (Some(n), None) if n > 0 => Some((n, 1)),
                _ => return Err("Invalid target_fps_num/target_fps_den".into()),
            }
        };
        let timing = match (cfr, target_fps) {
            (false, Some(_)) => {
                return Err("target_fps requests constant timing and conflicts with cfr: false".into());
            }
            (false, None) => Some(Timing::Preserve),
            (true, Some(rate)) => Some(Timing::Constant(FrameRate::new(rate)?)),
            (true, None) => None,
        };
        let bit_depth = match fields.get("bit_depth") {
            None => None,
            Some(v) if v.is_string() => {
                let s = v.as_str().unwrap_or_default().trim().to_ascii_lowercase();
                match s.as_str() {
                    "" | "auto" => None,
                    "8" => Some(8),
                    "10" => Some(10),
                    "12" => Some(12),
                    "16" => Some(16),
                    _ => return Err(format!("Invalid bit_depth {s:?} (expected auto, 8, 10, 12, or 16)")),
                }
            }
            Some(v) => {
                let n = v.as_u64().ok_or("Invalid bit_depth")?;
                match n {
                    0 => None,
                    8 | 10 | 12 | 16 => Some(n as u8),
                    _ => return Err(format!("Invalid bit_depth {n} (expected 8, 10, 12, or 16)")),
                }
            }
        };
        let chroma = match fields.get("chroma") {
            None => None,
            Some(v) => {
                let s = v.as_str().ok_or("Invalid chroma")?.trim().to_ascii_lowercase();
                match s.as_str() {
                    "" | "auto" => None,
                    "420" | "4:2:0" | "yuv420" => Some(ChromaSubsampling::Yuv420),
                    "422" | "4:2:2" | "yuv422" => Some(ChromaSubsampling::Yuv422),
                    "444" | "4:4:4" | "yuv444" => Some(ChromaSubsampling::Yuv444),
                    _ => return Err(format!("Unknown chroma {s:?} (expected auto, 420, 422, or 444)")),
                }
            }
        };
        let audio_mode = match fields.get("audio_mode") {
            None => AudioStretchMode::Phase,
            Some(v) => {
                let s = v.as_str().ok_or("Invalid audio_mode")?;
                AudioStretchMode::parse(s).ok_or_else(|| {
                    format!("Unknown audio_mode {s:?} (expected phase, wsola, or resample)")
                })?
            }
        };
        let audio_resync = match fields.get("audio_resync") {
            None => AudioResyncMode::Exact,
            Some(v) => AudioResyncMode::parse(v.as_str().ok_or("Invalid audio_resync")?)?,
        };
        let audio_sync_max_offset_ms = match fields.get("audio_sync_max_offset_ms") {
            None => 0u64,
            Some(v) => v
                .as_u64()
                .or_else(|| {
                    v.as_f64()
                        .filter(|f| f.is_finite() && f.fract() == 0.0 && *f >= 0.0 && *f <= u64::MAX as f64)
                        .map(|f| f as u64)
                })
                .ok_or("Invalid audio_sync_max_offset_ms")?,
        };
        let audio_resync_horizon_ms = match fields.get("audio_resync_horizon_ms") {
            None => 5_000u64,
            Some(v) => v
                .as_u64()
                .or_else(|| {
                    v.as_f64()
                        .filter(|f| f.is_finite() && f.fract() == 0.0 && *f >= 0.0 && *f <= u64::MAX as f64)
                        .map(|f| f as u64)
                })
                .ok_or("Invalid audio_resync_horizon_ms")?,
        };
        let audio_sync_offset_ms = match fields.get("audio_sync_offset_ms") {
            None => 0i64,
            Some(v) => {
                let ms = v
                    .as_i64()
                    .or_else(|| {
                        v.as_f64()
                            .filter(|f| f.is_finite() && f.fract() == 0.0 && *f >= i64::MIN as f64 && *f <= i64::MAX as f64)
                            .map(|f| f as i64)
                    })
                    .ok_or("Invalid audio_sync_offset_ms")?;
                if ms == i64::MIN {
                    return Err("audio_sync_offset_ms overflows signed millisecond range".into());
                }
                if audio_sync_max_offset_ms > 0 && ms.unsigned_abs() > audio_sync_max_offset_ms {
                    return Err(format!(
                        "audio_sync_offset_ms ({ms} ms) exceeds configured audio_sync_max_offset_ms ({audio_sync_max_offset_ms} ms)"
                    ));
                }
                ms
            }
        };
        let sync_reference = match fields.get("sync_reference") {
            None => None,
            Some(v) => {
                let raw = v.as_str().ok_or("Invalid sync_reference")?.trim();
                if raw.is_empty() {
                    None
                } else {
                    if raw.chars().any(char::is_control) {
                        return Err("Invalid sync_reference: control characters are not allowed".into());
                    }
                    refuse_parent_dir_segments(raw, "sync_reference")?;
                    Some(raw.to_owned())
                }
            }
        };
        let audio_bitrate_kbps = uint("audio_bitrate_kbps")?.filter(|&v| v > 0);
        let audio_bit_depth = fields
            .get("audio_bit_depth")
            .map(crate::frame_interpolation::validate_audio_bit_depth)
            .transpose()?
            .flatten();
        let accelerator = match fields.get("accelerator") {
            None => AcceleratorChoice::Auto,
            Some(v) => AcceleratorChoice::parse(v.as_str().ok_or("Invalid accelerator")?)?,
        };

        let method = match fields.get("interpolation").map(Value::as_str) {
            None | Some(Some("motion")) => Interpolation::Motion,
            Some(Some("blend")) => Interpolation::Blend,
            _ => return Err("Unknown interpolation method".into()),
        };
        let scene_cut_threshold = fields
            .get("scene_cut_threshold")
            .map(|value| {
                value
                    .as_f64()
                    .filter(|threshold| threshold.is_finite() && (0.0..=1.0).contains(threshold))
                    .ok_or("Invalid scene_cut_threshold: expected a fraction from 0 to 1")
            })
            .transpose()?;
        let requested_workers = fields
            .get("workers")
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|number| usize::try_from(number).ok())
                    .ok_or("Invalid workers: expected a non-negative worker count")
            })
            .transpose()?
            .unwrap_or(0);
        let speed = fields
            .get("speed")
            .map_or(Some(1.0), Value::as_f64)
            .filter(|v| v.is_finite())
            .ok_or("Invalid speed")?;
        if speed <= 0.0 {
            return Err("speed must be positive".into());
        }
        let direction = match fields.get("direction") {
            None => Direction::Forward,
            Some(v) => parse_direction(v.as_str().ok_or("Invalid direction")?)?,
        };
        let ramp_shape = parse_ramp_shape(
            match fields.get("ramp_shape") {
                None => None,
                Some(v) => Some(v.as_str().ok_or("Invalid ramp_shape")?),
            },
            None,
            None,
        )?;

        let mut points = Vec::new();
        if let Some(value) = fields.get("speed_points") {
            let rows = value.as_array().ok_or("speed_points must be an array")?;
            if rows.is_empty() {
                return Err("speed_points must not be empty".into());
            }
            for row in rows {
                let point = row.as_object().ok_or("Invalid speed point")?;
                for key in point.keys() {
                    match key.as_str() {
                        "at_seconds"
                        | "speed"
                        | "direction"
                        | "shape"
                        | "hold_seconds"
                        | "bezier_first"
                        | "bezier_second" => {}
                        _ => {
                            return Err(format!(
                                "Invalid speed point: unknown field {key:?}"
                            ));
                        }
                    }
                }
                if !point.contains_key("at_seconds") || !point.contains_key("speed") {
                    return Err("Invalid speed point: provide at_seconds and speed".into());
                }
                let at = point["at_seconds"]
                    .as_f64()
                    .filter(|t| t.is_finite() && *t >= 0.0)
                    .ok_or("Invalid speed point: at_seconds")?;
                let ratio = point["speed"]
                    .as_f64()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or("Invalid speed point: speed")?;
                let pt_dir = point
                    .get("direction")
                    .map(|v| parse_direction(v.as_str().ok_or("Invalid speed point: direction")?))
                    .transpose()?;
                let pt_shape = if point.contains_key("shape")
                    || point.contains_key("bezier_first")
                    || point.contains_key("bezier_second")
                {
                    let shape_str = point
                        .get("shape")
                        .map(|v| v.as_str().ok_or("Invalid speed point: shape"))
                        .transpose()?;
                    Some(parse_ramp_shape(
                        shape_str,
                        point.get("bezier_first"),
                        point.get("bezier_second"),
                    )?)
                } else {
                    None
                };
                let hold_seconds = match point.get("hold_seconds") {
                    None => 0.0,
                    Some(v) => v
                        .as_f64()
                        .filter(|h| h.is_finite() && *h >= 0.0)
                        .ok_or("Invalid speed point: hold_seconds")?,
                };
                if points.is_empty() && at != 0.0 {
                    return Err("First speed point must start at zero".into());
                }
                if points
                    .last()
                    .is_some_and(|prev: &SpeedPointSpec| at <= prev.at_seconds)
                {
                    return Err("Speed points must increase".into());
                }
                points.push(SpeedPointSpec {
                    at_seconds: at,
                    speed: ratio,
                    direction: pt_dir,
                    shape: pt_shape,
                    hold_seconds,
                });
            }
        }

        let mut segments = Vec::new();
        if let Some(value) = fields.get("segments") {
            let rows = value.as_array().ok_or("segments must be an array")?;
            if rows.is_empty() {
                return Err("segments must not be empty".into());
            }
            for row in rows {
                let seg = row.as_object().ok_or("Invalid segment")?;
                let kind = seg
                    .get("kind")
                    .and_then(Value::as_str)
                    .ok_or("Invalid segment: missing kind")?;
                match kind {
                    "play" => {
                        for key in seg.keys() {
                            match key.as_str() {
                                "kind"
                                | "start"
                                | "end"
                                | "speed"
                                | "from_speed"
                                | "to_speed"
                                | "direction"
                                | "shape"
                                | "bezier_first"
                                | "bezier_second" => {}
                                _ => return Err(format!("Invalid segment: unknown field {key:?}")),
                            }
                        }
                        let start = seg
                            .get("start")
                            .and_then(Value::as_f64)
                            .filter(|v| v.is_finite() && *v >= 0.0)
                            .ok_or("Invalid segment: start")?;
                        let end = seg
                            .get("end")
                            .and_then(Value::as_f64)
                            .filter(|v| v.is_finite() && *v > start)
                            .ok_or("Invalid segment: end must exceed start")?;
                        let seg_speed = seg
                            .get("speed")
                            .map(|v| {
                                v.as_f64()
                                    .filter(|x| x.is_finite() && *x > 0.0)
                                    .ok_or("Invalid segment: speed")
                            })
                            .transpose()?;
                        let from_speed = seg
                            .get("from_speed")
                            .map(|v| {
                                v.as_f64()
                                    .filter(|x| x.is_finite() && *x > 0.0)
                                    .ok_or("Invalid segment: from_speed")
                            })
                            .transpose()?
                            .or(seg_speed)
                            .unwrap_or(speed);
                        let to_speed = seg
                            .get("to_speed")
                            .map(|v| {
                                v.as_f64()
                                    .filter(|x| x.is_finite() && *x > 0.0)
                                    .ok_or("Invalid segment: to_speed")
                            })
                            .transpose()?
                            .or(seg_speed)
                            .unwrap_or(from_speed);
                        let seg_dir = match seg.get("direction") {
                            None => direction,
                            Some(v) => {
                                parse_direction(v.as_str().ok_or("Invalid segment: direction")?)?
                            }
                        };
                        let seg_shape_str = seg
                            .get("shape")
                            .map(|v| v.as_str().ok_or("Invalid segment: shape"))
                            .transpose()?;
                        let seg_shape = if seg_shape_str.is_some()
                            || seg.contains_key("bezier_first")
                            || seg.contains_key("bezier_second")
                        {
                            parse_ramp_shape(
                                seg_shape_str,
                                seg.get("bezier_first"),
                                seg.get("bezier_second"),
                            )?
                        } else {
                            ramp_shape
                        };
                        segments.push(SegmentSpec::Play {
                            start,
                            end,
                            from_speed,
                            to_speed,
                            direction: seg_dir,
                            shape: seg_shape,
                        });
                    }
                    "hold" => {
                        for key in seg.keys() {
                            match key.as_str() {
                                "kind" | "at" | "duration" => {}
                                _ => return Err(format!("Invalid segment: unknown field {key:?}")),
                            }
                        }
                        let at = seg
                            .get("at")
                            .and_then(Value::as_f64)
                            .filter(|v| v.is_finite() && *v >= 0.0)
                            .ok_or("Invalid segment: at")?;
                        let duration = seg
                            .get("duration")
                            .and_then(Value::as_f64)
                            .filter(|v| v.is_finite() && *v > 0.0)
                            .ok_or("Invalid segment: duration")?;
                        segments.push(SegmentSpec::Hold { at, duration });
                    }
                    other => {
                        return Err(format!(
                            "Invalid segment kind {other:?} (expected play or hold)"
                        ));
                    }
                }
            }
        }

        Ok(Self {
            speed,
            direction,
            ramp_shape,
            points,
            segments,
            method,
            scene_cut_threshold,
            requested_workers,
            refinements: uint("refinements")?,
            search_radius: uint("search_radius")?,
            window_radius: uint("window_radius")?,
            audio_format,
            video_container,
            video_codec,
            audio_codec,
            rate_control,
            rate_control_explicit,
            bitrate_kbps,
            max_bitrate_kbps,
            qp,
            crf_tenths,
            passes,
            timing,
            keyframe_interval,
            bit_depth,
            chroma,
            preserve_alpha,
            audio_mode,
            audio_resync,
            audio_sync_offset_ms,
            audio_sync_max_offset_ms,
            audio_resync_horizon_ms,
            sync_reference,
            audio_bitrate_kbps,
            audio_bit_depth,
            accelerator,
        })
    }

    fn has_explicit_lossy_rate_control(&self) -> bool {
        (self.rate_control_explicit && self.rate_control != RateControlChoice::Lossless)
            || self.bitrate_kbps.is_some()
            || self.max_bitrate_kbps.is_some()
            || self.qp.is_some()
            || self.crf_tenths.is_some()
            || self.passes == Some(2)
    }

    fn layout(&self, duration: f64) -> Result<RampLayout, String> {
        if !self.segments.is_empty() {
            let mut ramp = SpeedRamp::new();
            for seg in &self.segments {
                match *seg {
                    SegmentSpec::Play {
                        start,
                        end,
                        from_speed,
                        to_speed,
                        direction,
                        shape,
                    } => {
                        if end > duration + 1e-6 {
                            return Err("Invalid segment: end exceeds source duration".into());
                        }
                        let clamped_end = end.min(duration);
                        let profile = if (from_speed - to_speed).abs() < 1e-12
                            && matches!(shape, RampShapeSpec::Linear)
                        {
                            SpeedProfile::Constant(from_speed)
                        } else {
                            SpeedProfile::Ramp {
                                from: from_speed,
                                to: to_speed,
                                shape: shape.resolve(from_speed, to_speed),
                            }
                        };
                        ramp.push(RampSegment::Play {
                            start,
                            end: clamped_end,
                            direction,
                            profile,
                        })
                        .map_err(|e| e.to_string())?;
                    }
                    SegmentSpec::Hold { at, duration: hold_dur } => {
                        if at > duration + 1e-6 {
                            return Err("Invalid segment: hold time exceeds source duration".into());
                        }
                        ramp.push(RampSegment::Hold {
                            at: at.min(duration),
                            seconds: hold_dur,
                        })
                        .map_err(|e| e.to_string())?;
                    }
                }
            }
            return Ok(ramp.layout());
        }

        if self.points.is_empty() {
            let mut ramp = SpeedRamp::new();
            ramp.push(RampSegment::Play {
                start: 0.0,
                end: duration,
                direction: self.direction,
                profile: SpeedProfile::Constant(self.speed),
            })
            .map_err(|e| e.to_string())?;
            return Ok(ramp.layout());
        }

        if self.points.last().is_some_and(|p| p.at_seconds >= duration) {
            return Err(
                "Invalid speed point: at_seconds must precede the end of the source".into(),
            );
        }
        let mut ramp = SpeedRamp::new();
        for (index, pt) in self.points.iter().enumerate() {
            if pt.hold_seconds > 0.0 {
                ramp.push(RampSegment::Hold {
                    at: pt.at_seconds,
                    seconds: pt.hold_seconds,
                })
                .map_err(|e| e.to_string())?;
            }
            let (end, to) = self
                .points
                .get(index + 1)
                .map(|next| (next.at_seconds, next.speed))
                .unwrap_or((duration, pt.speed));
            let shape_spec = pt.shape.unwrap_or(self.ramp_shape);
            ramp.push(RampSegment::Play {
                start: pt.at_seconds,
                end,
                direction: pt.direction.unwrap_or(self.direction),
                profile: SpeedProfile::Ramp {
                    from: pt.speed,
                    to,
                    shape: shape_spec.resolve(pt.speed, to),
                },
            })
            .map_err(|e| e.to_string())?;
        }
        Ok(ramp.layout())
    }
}

fn detect_simd_tier() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "avx512";
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return "avx2+fma";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return "sse4.1";
        }
        "sse2"
    }
    #[cfg(target_arch = "aarch64")]
    {
        "neon"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "scalar"
    }
}

fn detect_isa_extensions() -> Vec<&'static str> {
    let mut exts = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        exts.push("sse2");
        if std::arch::is_x86_feature_detected!("sse4.1") {
            exts.push("sse4.1");
        }
        if std::arch::is_x86_feature_detected!("avx") {
            exts.push("avx");
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            exts.push("avx2");
        }
        if std::arch::is_x86_feature_detected!("fma") {
            exts.push("fma");
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            exts.push("avx512f");
        }
        if std::arch::is_x86_feature_detected!("avx512bw") {
            exts.push("avx512bw");
        }
        if std::arch::is_x86_feature_detected!("avx512vl") {
            exts.push("avx512vl");
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        exts.push("neon");
        #[cfg(target_os = "linux")]
        {
            if std::arch::is_aarch64_feature_detected!("sve") {
                exts.push("sve");
            }
            if std::arch::is_aarch64_feature_detected!("sve2") {
                exts.push("sve2");
            }
        }
    }
    if exts.is_empty() {
        exts.push("scalar");
    }
    exts
}

fn memory_policy_key(policy: MemoryPolicy) -> &'static str {
    match policy {
        MemoryPolicy::Standard => "standard",
        MemoryPolicy::Performance => "performance",
        MemoryPolicy::Yolo => "yolo",
    }
}

fn resolve_topology(choice: AcceleratorChoice) -> ComputeTopology {
    let enabled = match choice {
        AcceleratorChoice::Cpu => false,
        AcceleratorChoice::Auto => crate::overrides::accelerators_enabled(),
        AcceleratorChoice::Gpu | AcceleratorChoice::Npu => true,
    };
    active_topology(enabled)
}

#[derive(Clone)]
struct DiscoveredComputeDevice {
    id: String,
    route_id: String,
    name: String,
    backend: String,
    vendor_id: u32,
    device_id: u32,
    dedicated_bytes: Option<u64>,
    shared_bytes: Option<u64>,
    unified_memory: bool,
    numa_node: Option<u32>,
    media_engines: Vec<String>,
    compute_preference: &'static str,
    supported_numeric_formats: Vec<&'static str>,
    interconnect: &'static str,
    cache_coherency_domain: &'static str,
    fabric: String,
    peer_paths: Vec<Value>,
    self_owned_execution_verified: bool,
}

impl DiscoveredComputeDevice {
    fn to_json(&self) -> Value {
        json!({
            "id": self.route_id,
            "raw_id": self.id,
            "name": self.name,
            "backend": self.backend,
            "vendor_id": self.vendor_id,
            "device_id": self.device_id,
            "dedicated_bytes": self.dedicated_bytes,
            "shared_bytes": self.shared_bytes,
            "unified_memory": self.unified_memory,
            "numa_node": self.numa_node,
            "media_engines": self.media_engines,
            "compute_preference": self.compute_preference,
            "supported_numeric_formats": self.supported_numeric_formats,
            "interconnect": self.interconnect,
            "cache_coherency_domain": self.cache_coherency_domain,
            "fabric": self.fabric,
            "peer_paths": self.peer_paths,
            "self_owned_execution_verified": self.self_owned_execution_verified,
        })
    }
}

#[derive(Clone)]
struct CachedAccelProbe {
    host: disc_os_ffi::fs::HostComputeTopology,
    devices: Vec<DiscoveredComputeDevice>,
    gpu_devices: Vec<DiscoveredComputeDevice>,
    npu_devices: Vec<DiscoveredComputeDevice>,
    discovered_ids: Vec<String>,
    media_engines: Vec<String>,
    cdsp_unavailable_reason: Option<String>,
}

fn discover_os_media_engines() -> Vec<String> {
    let mut engines = Vec::new();
    #[cfg(windows)]
    {
        for fam in disc_os_ffi::media_mf::encoder_families() {
            if fam.hardware {
                let label = format!("mf-hw-{:?}-{:?}", fam.codec, fam.pixel_format)
                    .to_ascii_lowercase();
                if !engines.contains(&label) {
                    engines.push(label);
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if std::path::Path::new("/dev/dri").is_dir() {
            engines.push("linux-drm-render".to_owned());
        }
    }
    engines
}

fn preference_label(pref: disc_os_ffi::accel::ComputePreference) -> &'static str {
    match pref {
        disc_os_ffi::accel::ComputePreference::HighPerformance => "high_performance",
        disc_os_ffi::accel::ComputePreference::MinimumPower => "minimum_power",
        disc_os_ffi::accel::ComputePreference::Unspecified => "unspecified",
    }
}

/// Discover compute topology strictly via OS-native interfaces and self-owned
/// kernels (`disc_os_ffi::accel::accelerators`, `disc_os_ffi::compute::probe_gpu_only`,
/// `disc_os_ffi::signal::probe`, `disc_os_ffi::fs::host_compute_topology`).
/// Never loads external vendor SDK packages. Re-evaluates automatically if the
/// isolated DSP probe transitions between unavailable and healthy.
#[cfg(not(test))]
fn remap_signal_probe() -> disc_os_ffi::signal::Report {
    disc_os_ffi::signal::probe()
}

#[cfg(test)]
fn remap_signal_probe() -> disc_os_ffi::signal::Report {
    tests::test_signal_probe()
}

fn discover_accelerators_cached() -> std::sync::Arc<CachedAccelProbe> {
    static PROBE: OnceLock<
        Mutex<Option<(Result<String, String>, std::sync::Arc<CachedAccelProbe>)>>,
    > = OnceLock::new();
    let signal_report = remap_signal_probe();
    let signal_key = signal_report.unsigned.clone();
    let cache = PROBE.get_or_init(|| Mutex::new(None));
    {
        let guard = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((cached_key, cached_probe)) = guard.as_ref() {
            if *cached_key == signal_key {
                return std::sync::Arc::clone(cached_probe);
            }
        }
    }
    let host = disc_os_ffi::fs::host_compute_topology();
    let os_accels = disc_os_ffi::accel::accelerators();
    let gpu_report = disc_os_ffi::compute::probe_gpu_only();
    let host_media_engines = discover_os_media_engines();
    let default_numa = (host.numa_node_count <= 1).then_some(0u32);
    let cdsp_self_owned_ok = signal_report.transport.is_ok() && signal_report.unsigned.is_ok();
    let cdsp_unavailable_reason = if cdsp_self_owned_ok {
        None
    } else {
        signal_report
            .unsigned
            .as_ref()
            .err()
            .or_else(|| signal_report.transport.as_ref().err())
            .cloned()
    };

    let mut devices: Vec<DiscoveredComputeDevice> = Vec::new();
        let mut gpu_devices: Vec<DiscoveredComputeDevice> = Vec::new();
        let mut npu_devices: Vec<DiscoveredComputeDevice> = Vec::new();

        // 1. OS-native verified GPUs (System32 DXCore/D3D12/DirectML on Windows; native driver on Linux).
        for dev in &gpu_report.devices {
            if dev.backend != "gpu" || gpu_report.gpu.is_err() {
                continue;
            }
            let matched = os_accels.iter().find(|a| {
                a.device.kind == disc_os_ffi::accel::Kind::Gpu
                    && (a.device.name == dev.name || a.device.path == dev.id)
            });
            let ded = dev.dedicated_bytes.or_else(|| {
                matched.and_then(|a| (a.device_bytes > 0).then_some(a.device_bytes))
            });
            let shr = dev.shared_bytes.or_else(|| {
                matched.and_then(|a| (a.shared_bytes > 0).then_some(a.shared_bytes))
            });
            let unified_memory = matched.map_or(
                ded.unwrap_or(0) == 0 && shr.unwrap_or(0) > 0,
                |a| a.unified || (ded.unwrap_or(0) == 0 && shr.unwrap_or(0) > 0),
            );
            let mut dev_engines: Vec<String> = matched
                .and_then(|a| a.ml.as_ref())
                .map(|ml| ml.engines.iter().map(|e| e.name.clone()).collect())
                .unwrap_or_default();
            for me in &host_media_engines {
                if !dev_engines.contains(me) {
                    dev_engines.push(me.clone());
                }
            }
            let route_id = format!("gpu:{}", dev.id);
            let entry = DiscoveredComputeDevice {
                id: dev.id.clone(),
                route_id,
                name: dev.name.clone(),
                backend: "gpu".into(),
                vendor_id: matched.map_or(0, |a| a.vendor_id),
                device_id: matched.map_or(0, |a| a.device_id),
                dedicated_bytes: ded,
                shared_bytes: shr,
                unified_memory,
                numa_node: default_numa,
                media_engines: dev_engines,
                compute_preference: matched
                    .map_or("unspecified", |a| preference_label(a.preference)),
                supported_numeric_formats: vec!["fp32", "fp16", "u16", "u8"],
                interconnect: if unified_memory {
                    "integrated-coherent-soc"
                } else {
                    "pcie-host-staged"
                },
                cache_coherency_domain: if unified_memory {
                    "coherent-unified"
                } else {
                    "explicit-transfer-noncoherent"
                },
                fabric: host.fabric.clone(),
                peer_paths: Vec::new(),
                self_owned_execution_verified: true,
            };
            gpu_devices.push(entry.clone());
            devices.push(entry);
        }
        if gpu_report.gpu.is_ok() && gpu_devices.is_empty() {
            let name = gpu_report.gpu.clone().unwrap_or_else(|_| "GPU".into());
            let entry = DiscoveredComputeDevice {
                id: "0".into(),
                route_id: "gpu:0".into(),
                name,
                backend: "gpu".into(),
                vendor_id: 0,
                device_id: 0,
                dedicated_bytes: None,
                shared_bytes: None,
                unified_memory: false,
                numa_node: default_numa,
                media_engines: host_media_engines.clone(),
                compute_preference: "unspecified",
                supported_numeric_formats: vec!["fp32", "fp16", "u16", "u8"],
                interconnect: "pcie-host-staged",
                cache_coherency_domain: "explicit-transfer-noncoherent",
                fabric: host.fabric.clone(),
                peer_paths: Vec::new(),
                self_owned_execution_verified: true,
            };
            gpu_devices.push(entry.clone());
            devices.push(entry);
        }

        // 2. OS-native NPU discovery via DXCore/sysfs + self-owned Rust Hexagon
        //    kernel verification over CDSP FastRPC (never loads external vendor SDKs).
        for (idx, a) in os_accels
            .iter()
            .filter(|a| a.device.kind == disc_os_ffi::accel::Kind::Npu)
            .enumerate()
        {
            let raw_id = if a.device.path.is_empty() {
                idx.to_string()
            } else {
                a.device.path.clone()
            };
            let route_id = format!("npu:{raw_id}");
            let unified_memory = a.unified || a.device_bytes == 0;
            let mut dev_engines: Vec<String> = a
                .ml
                .as_ref()
                .map(|ml| ml.engines.iter().map(|e| e.name.clone()).collect())
                .unwrap_or_default();
            if cdsp_self_owned_ok {
                dev_engines.push("owned-cdsp-rust-kernel".to_owned());
            }
            let entry = DiscoveredComputeDevice {
                id: raw_id,
                route_id,
                name: a.device.name.clone(),
                backend: "npu".into(),
                vendor_id: a.vendor_id,
                device_id: a.device_id,
                dedicated_bytes: (a.device_bytes > 0).then_some(a.device_bytes),
                shared_bytes: (a.shared_bytes > 0).then_some(a.shared_bytes),
                unified_memory,
                numa_node: default_numa,
                media_engines: dev_engines,
                compute_preference: preference_label(a.preference),
                supported_numeric_formats: vec!["fp32", "fp16", "int8"],
                interconnect: if cdsp_self_owned_ok {
                    "cdsp-fastrpc-shared"
                } else if unified_memory {
                    "integrated-coherent-soc"
                } else {
                    "pcie-host-staged"
                },
                cache_coherency_domain: if unified_memory {
                    "coherent-unified"
                } else {
                    "explicit-transfer-noncoherent"
                },
                fabric: host.fabric.clone(),
                peer_paths: Vec::new(),
                self_owned_execution_verified: cdsp_self_owned_ok,
            };
            if cdsp_self_owned_ok {
                npu_devices.push(entry.clone());
            }
            devices.push(entry);
        }
        if cdsp_self_owned_ok && npu_devices.is_empty() {
            let entry = DiscoveredComputeDevice {
                id: "cdsp0".into(),
                route_id: "npu:cdsp0".into(),
                name: "Owned CDSP Vector Accelerator".into(),
                backend: "npu".into(),
                vendor_id: 0,
                device_id: 0,
                dedicated_bytes: None,
                shared_bytes: host.total_system_memory_bytes,
                unified_memory: true,
                numa_node: default_numa,
                media_engines: vec!["owned-cdsp-rust-kernel".to_owned()],
                compute_preference: "unspecified",
                supported_numeric_formats: vec!["fp32", "fp16", "int8"],
                interconnect: "cdsp-fastrpc-shared",
                cache_coherency_domain: "coherent-unified",
                fabric: host.fabric.clone(),
                peer_paths: Vec::new(),
                self_owned_execution_verified: true,
            };
            npu_devices.push(entry.clone());
            devices.push(entry);
        }

        // 3. Populate peer-path topology edges truthfully across discovered devices.
        let snapshot: Vec<(String, bool, Option<u32>)> = devices
            .iter()
            .map(|d| (d.route_id.clone(), d.unified_memory, d.numa_node))
            .collect();
        for dev in &mut devices {
            let mut peers = Vec::new();
            for (peer_id, peer_unified, peer_numa) in &snapshot {
                if *peer_id == dev.route_id {
                    continue;
                }
                let access = if dev.unified_memory && *peer_unified && dev.numa_node == *peer_numa {
                    "coherent-shared-memory"
                } else {
                    "host-staged"
                };
                peers.push(json!({
                    "peer_id": peer_id,
                    "access": access,
                    "same_numa_node": dev.numa_node.is_some() && dev.numa_node == *peer_numa,
                }));
            }
            dev.peer_paths = peers;
        }
        for dev in &mut gpu_devices {
            if let Some(full) = devices.iter().find(|d| d.route_id == dev.route_id) {
                dev.peer_paths = full.peer_paths.clone();
            }
        }
        for dev in &mut npu_devices {
            if let Some(full) = devices.iter().find(|d| d.route_id == dev.route_id) {
                dev.peer_paths = full.peer_paths.clone();
            }
        }

        let discovered_ids: Vec<String> = devices.iter().map(|d| d.route_id.clone()).collect();
        let built = std::sync::Arc::new(CachedAccelProbe {
            host,
            devices,
            gpu_devices,
            npu_devices,
            discovered_ids,
            media_engines: host_media_engines,
            cdsp_unavailable_reason,
        });
        let mut guard = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some((signal_key, std::sync::Arc::clone(&built)));
        built
}

/// Topology-aware concurrent multi-device schedule across all verified
/// OS-native GPUs and self-owned CDSP NPUs with deterministic CPU fallback.
struct AccelRoutePlan {
    scheduled_devices: Vec<DiscoveredComputeDevice>,
    discovered_devices: Vec<DiscoveredComputeDevice>,
    discovered_ids: Vec<String>,
    min_pixels: usize,
    fallback_used: bool,
    fallback_reason: Option<String>,
    rr_cursor: AtomicUsize,
}

fn cpu_device_name() -> String {
    format!(
        "Multicore CPU ({} {})",
        std::env::consts::ARCH,
        detect_simd_tier()
    )
}

fn resolve_hw_compute(choice: AcceleratorChoice) -> AccelRoutePlan {
    let probe = discover_accelerators_cached();
    let discovered_devices = probe.devices.clone();
    let discovered_ids = probe.discovered_ids.clone();
    const MIN_PIXELS: usize = 256;
    // In Auto mode, offload 3x3 optical-flow convolutions once frames reach
    // SD-scale (>= 256x256) where GPU/NPU throughput exceeds host-staged D3D12
    // submission latency; explicit `gpu`/`npu` requests honor `MIN_PIXELS`.
    const AUTO_MIN_PIXELS: usize = 65_536;

    match choice {
        AcceleratorChoice::Cpu => AccelRoutePlan {
            scheduled_devices: Vec::new(),
            discovered_devices,
            discovered_ids,
            min_pixels: MIN_PIXELS,
            fallback_used: false,
            fallback_reason: None,
            rr_cursor: AtomicUsize::new(0),
        },
        AcceleratorChoice::Gpu => {
            if !probe.gpu_devices.is_empty() {
                AccelRoutePlan {
                    scheduled_devices: probe.gpu_devices.clone(),
                    discovered_devices,
                    discovered_ids,
                    min_pixels: MIN_PIXELS,
                    fallback_used: false,
                    fallback_reason: None,
                    rr_cursor: AtomicUsize::new(0),
                }
            } else {
                AccelRoutePlan {
                    scheduled_devices: Vec::new(),
                    discovered_devices,
                    discovered_ids,
                    min_pixels: MIN_PIXELS,
                    fallback_used: true,
                    fallback_reason: Some("requested GPU unavailable; executed on multicore CPU".into()),
                    rr_cursor: AtomicUsize::new(0),
                }
            }
        }
        AcceleratorChoice::Npu => {
            if !probe.npu_devices.is_empty() {
                AccelRoutePlan {
                    scheduled_devices: probe.npu_devices.clone(),
                    discovered_devices,
                    discovered_ids,
                    min_pixels: MIN_PIXELS,
                    fallback_used: false,
                    fallback_reason: None,
                    rr_cursor: AtomicUsize::new(0),
                }
            } else {
                AccelRoutePlan {
                    scheduled_devices: Vec::new(),
                    discovered_devices,
                    discovered_ids,
                    min_pixels: MIN_PIXELS,
                    fallback_used: true,
                    fallback_reason: Some(match probe.cdsp_unavailable_reason.as_deref() {
                        Some(reason) => format!(
                            "self-owned NPU execution transport unavailable ({reason}); executed on multicore CPU"
                        ),
                        None => "self-owned NPU execution transport unavailable on this host; executed on multicore CPU"
                            .into(),
                    }),
                    rr_cursor: AtomicUsize::new(0),
                }
            }
        }
        AcceleratorChoice::Auto => {
            if !crate::overrides::accelerators_enabled() {
                return AccelRoutePlan {
                    scheduled_devices: Vec::new(),
                    discovered_devices,
                    discovered_ids,
                    min_pixels: MIN_PIXELS,
                    fallback_used: false,
                    fallback_reason: None,
                    rr_cursor: AtomicUsize::new(0),
                };
            }
            // Schedule ALL verified OS-native GPUs and self-owned NPUs concurrently
            // in topology order rather than holding secondary accelerators idle.
            let mut scheduled = Vec::with_capacity(probe.gpu_devices.len() + probe.npu_devices.len());
            let max_len = probe.gpu_devices.len().max(probe.npu_devices.len());
            for i in 0..max_len {
                if let Some(g) = probe.gpu_devices.get(i) {
                    scheduled.push(g.clone());
                }
                if let Some(n) = probe.npu_devices.get(i) {
                    scheduled.push(n.clone());
                }
            }
            AccelRoutePlan {
                scheduled_devices: scheduled,
                discovered_devices,
                discovered_ids,
                min_pixels: AUTO_MIN_PIXELS,
                fallback_used: false,
                fallback_reason: None,
                rr_cursor: AtomicUsize::new(0),
            }
        }
    }
}

#[derive(Default, Clone)]
struct DeviceExecStats {
    name: String,
    backend: String,
    engine: String,
    unified_memory: bool,
    dispatches: u64,
    bytes_computed: u64,
    elapsed_us: u64,
    peak_residency_bytes: u64,
    host_device_transfers: u64,
    transfer_bytes: u64,
}

/// Live tracked memory high-water mark for R16/R20 measured residency reporting.
struct WorkingSetTracker {
    current: AtomicU64,
    peak: AtomicU64,
}

impl WorkingSetTracker {
    fn new() -> Self {
        Self {
            current: AtomicU64::new(0),
            peak: AtomicU64::new(0),
        }
    }

    fn alloc(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let after = self.current.fetch_add(bytes, Ordering::Relaxed).saturating_add(bytes);
        let mut prev = self.peak.load(Ordering::Relaxed);
        while after > prev {
            match self.peak.compare_exchange_weak(
                prev,
                after,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(cur) => prev = cur,
            }
        }
    }

    fn free(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let _ = self
            .current
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(bytes))
            });
    }

    fn observe_peak_with_extra(&self, extra_bytes: u64) {
        let total = self.current.load(Ordering::Relaxed).saturating_add(extra_bytes);
        let mut prev = self.peak.load(Ordering::Relaxed);
        while total > prev {
            match self.peak.compare_exchange_weak(
                prev,
                total,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(cur) => prev = cur,
            }
        }
    }

    fn peak_bytes(&self) -> u64 {
        self.peak.load(Ordering::Relaxed)
    }

    fn lease(&self, bytes: u64) -> MemLease<'_> {
        self.alloc(bytes);
        MemLease {
            tracker: self,
            bytes,
        }
    }
}

struct MemLease<'a> {
    tracker: &'a WorkingSetTracker,
    bytes: u64,
}

impl Drop for MemLease<'_> {
    fn drop(&mut self) {
        self.tracker.free(self.bytes);
    }
}

/// Writers need a path with the requested extension. Give them an exclusive
/// directory on the destination filesystem, never the requested public name.
struct OutputStage<'a> {
    destination: &'a Path,
    directory: PathBuf,
    media: PathBuf,
}

impl<'a> OutputStage<'a> {
    fn new(destination: &'a Path) -> Result<Self, String> {
        use std::collections::hash_map::RandomState;
        use std::hash::BuildHasher;

        crate::container_recording::validate_safe_new_output_path(destination)?;
        let extension = destination.extension().ok_or("Missing media extension")?;
        if let Some(parent) = destination.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create output directory {}: {e}", parent.display()))?;
        }
        let nonce = RandomState::new().hash_one(std::process::id());
        let directory = destination.with_file_name(format!(".remap-{nonce:016x}"));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&directory)
            .map_err(|e| format!("Cannot stage output {}: {e}", destination.display()))?;
        let media = directory.join("media").with_extension(extension);
        Ok(Self { destination, directory, media })
    }

    fn publish(self) -> Result<u64, String> {
        let file = std::fs::OpenOptions::new().write(true).open(&self.media)
            .map_err(|e| format!("Cannot reopen completed media: {e}"))?;
        let bytes = file.metadata().map_err(|e| format!("Cannot measure completed media: {e}"))?.len();
        if bytes == 0 {
            return Err("The media writer produced an empty file".into());
        }
        file.sync_all().map_err(|e| format!("Cannot sync completed media: {e}"))?;
        drop(file);
        crate::container_recording::validate_safe_new_output_path(self.destination)?;
        #[cfg(windows)]
        disc_os_ffi::fs::publish_no_replace(&self.media, self.destination)?;
        #[cfg(not(windows))]
        {
            #[cfg(target_os = "linux")]
            if disc_os_ffi::fs::rename_noreplace(&self.media, self.destination)? {
                return Ok(bytes);
            }
            // A hard link binds the finished file only if the name is free.
            // The guard cleans up its private name, never the destination.
            std::fs::hard_link(&self.media, self.destination)
                .map_err(|e| format!("Cannot publish {} without overwriting: {e}", self.destination.display()))?;
        }
        Ok(bytes)
    }
}

impl Drop for OutputStage<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.media);
        let _ = std::fs::remove_dir(&self.directory);
    }
}

struct JobDeviceGuard(Option<String>);

impl JobDeviceGuard {
    fn set(route_id: String) -> Self {
        let prev = disc_os_ffi::compute::JOB_DEVICE.with_borrow(|c| c.clone());
        disc_os_ffi::compute::JOB_DEVICE.set(Some(route_id));
        Self(prev)
    }
}

impl Drop for JobDeviceGuard {
    fn drop(&mut self) {
        disc_os_ffi::compute::JOB_DEVICE.set(self.0.take());
    }
}

struct RemapExecTelemetry {
    accelerator_dispatches: AtomicU64,
    host_device_transfers: AtomicU64,
    host_device_transfer_bytes: AtomicU64,
    runtime_fallbacks: AtomicU64,
    bytes_read: AtomicU64,
    video_render_bytes: AtomicU64,
    motion_compute_bytes: AtomicU64,
    audio_compute_bytes: AtomicU64,
    codec_encode_input_bytes: AtomicU64,
    codec_encode_output_bytes: AtomicU64,
    accelerator_compute_bytes: AtomicU64,
    bytes_written: AtomicU64,
    decode_us: AtomicU64,
    motion_us: AtomicU64,
    synthesis_us: AtomicU64,
    audio_us: AtomicU64,
    encode_us: AtomicU64,
    render_dispatches: AtomicU64,
    motion_dispatches: AtomicU64,
    codec_dispatches: AtomicU64,
    per_device: Mutex<BTreeMap<String, DeviceExecStats>>,
    working_set: WorkingSetTracker,
}

impl RemapExecTelemetry {
    fn new() -> Self {
        Self {
            accelerator_dispatches: AtomicU64::new(0),
            host_device_transfers: AtomicU64::new(0),
            host_device_transfer_bytes: AtomicU64::new(0),
            runtime_fallbacks: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            video_render_bytes: AtomicU64::new(0),
            motion_compute_bytes: AtomicU64::new(0),
            audio_compute_bytes: AtomicU64::new(0),
            codec_encode_input_bytes: AtomicU64::new(0),
            codec_encode_output_bytes: AtomicU64::new(0),
            accelerator_compute_bytes: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            decode_us: AtomicU64::new(0),
            motion_us: AtomicU64::new(0),
            synthesis_us: AtomicU64::new(0),
            audio_us: AtomicU64::new(0),
            encode_us: AtomicU64::new(0),
            render_dispatches: AtomicU64::new(0),
            motion_dispatches: AtomicU64::new(0),
            codec_dispatches: AtomicU64::new(0),
            per_device: Mutex::new(BTreeMap::new()),
            working_set: WorkingSetTracker::new(),
        }
    }

    fn record_codec_work(&self, input_bytes: u64, output_bytes: u64, elapsed_us: u64) {
        self.codec_dispatches.fetch_add(1, Ordering::Relaxed);
        self.codec_encode_input_bytes
            .fetch_add(input_bytes, Ordering::Relaxed);
        self.codec_encode_output_bytes
            .fetch_add(output_bytes, Ordering::Relaxed);
        self.encode_us.fetch_add(elapsed_us, Ordering::Relaxed);
    }

    fn record_device_dispatch(
        &self,
        dev: &DiscoveredComputeDevice,
        input_bytes: u64,
        kernel_bytes: u64,
        output_bytes: u64,
        elapsed_us: u64,
    ) {
        // Compute bytes = actual tensor operands processed by the accelerator.
        let compute_bytes = input_bytes
            .saturating_add(kernel_bytes)
            .saturating_add(output_bytes);
        // Discrete non-coherent devices pay explicit upload+download transfers;
        // coherent unified-memory devices operate over shared physical memory.
        let (transfers, xfer_bytes) = if dev.unified_memory {
            (0u64, 0u64)
        } else {
            (
                u64::from(input_bytes > 0) + u64::from(output_bytes > 0),
                input_bytes.saturating_add(output_bytes),
            )
        };
        let residency_bytes = input_bytes.saturating_add(output_bytes);
        let engine = if dev.backend == "npu" {
            "owned-cdsp-rust-kernel"
        } else {
            "os-gpu-compute"
        };
        self.accelerator_dispatches.fetch_add(1, Ordering::Relaxed);
        self.host_device_transfers
            .fetch_add(transfers, Ordering::Relaxed);
        self.host_device_transfer_bytes
            .fetch_add(xfer_bytes, Ordering::Relaxed);
        self.accelerator_compute_bytes
            .fetch_add(compute_bytes, Ordering::Relaxed);
        let mut map = self
            .per_device
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = map
            .entry(dev.route_id.clone())
            .or_insert_with(|| DeviceExecStats {
                name: dev.name.clone(),
                backend: dev.backend.clone(),
                engine: engine.to_owned(),
                unified_memory: dev.unified_memory,
                dispatches: 0,
                bytes_computed: 0,
                elapsed_us: 0,
                peak_residency_bytes: 0,
                host_device_transfers: 0,
                transfer_bytes: 0,
            });
        entry.dispatches = entry.dispatches.saturating_add(1);
        entry.bytes_computed = entry.bytes_computed.saturating_add(compute_bytes);
        entry.elapsed_us = entry.elapsed_us.saturating_add(elapsed_us);
        entry.peak_residency_bytes = entry.peak_residency_bytes.max(residency_bytes);
        entry.host_device_transfers = entry.host_device_transfers.saturating_add(transfers);
        entry.transfer_bytes = entry.transfer_bytes.saturating_add(xfer_bytes);
    }

    fn total_bytes_computed(&self) -> u64 {
        self.video_render_bytes
            .load(Ordering::Relaxed)
            .saturating_add(self.motion_compute_bytes.load(Ordering::Relaxed))
            .saturating_add(self.audio_compute_bytes.load(Ordering::Relaxed))
            .saturating_add(self.codec_encode_input_bytes.load(Ordering::Relaxed))
            .saturating_add(self.codec_encode_output_bytes.load(Ordering::Relaxed))
            .saturating_add(self.accelerator_compute_bytes.load(Ordering::Relaxed))
    }

    fn total_bytes_processed(&self) -> u64 {
        self.bytes_read
            .load(Ordering::Relaxed)
            .saturating_add(self.total_bytes_computed())
            .saturating_add(self.bytes_written.load(Ordering::Relaxed))
    }

    fn executed_devices_summary(&self) -> (Option<(String, String, String)>, Vec<Value>) {
        let map = self
            .per_device
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut primary: Option<(u64, String, String, String)> = None;
        let mut rows = Vec::with_capacity(map.len());
        for (id, st) in map.iter() {
            if primary.as_ref().is_none_or(|p| st.dispatches > p.0) {
                primary = Some((
                    st.dispatches,
                    id.clone(),
                    st.name.clone(),
                    st.backend.clone(),
                ));
            }
            rows.push(json!({
                "id": id,
                "name": st.name,
                "backend": st.backend,
                "engine": st.engine,
                "unified_memory": st.unified_memory,
                "dispatches": st.dispatches,
                "bytes_computed": st.bytes_computed,
                "elapsed_us": st.elapsed_us,
                "residency_bytes": st.peak_residency_bytes,
                "host_device_transfers": st.host_device_transfers,
                "transfer_bytes": st.transfer_bytes,
                "precision": "fp32",
            }));
        }
        (
            primary.map(|(_, id, name, backend)| (id, name, backend)),
            rows,
        )
    }
}

/// Native accelerator route for the separable smoothing pass used by keyframe
/// motion pyramids. It shares the product's verified GPU/NPU discovery and
/// keeps a per-operation receipt of device work that actually completed.
pub(crate) struct KeyframeMotionConvolver {
    choice: AcceleratorChoice,
    plan: AccelRoutePlan,
    telemetry: RemapExecTelemetry,
    fallback_reason: Mutex<Option<String>>,
}

impl KeyframeMotionConvolver {
    pub(crate) fn new(raw: &str) -> Result<Self, String> {
        let choice = AcceleratorChoice::parse(raw)?;
        let mut plan = resolve_hw_compute(choice);
        // The keyframe pyramid filter is independent for every pixel and can
        // use the native convolution path at any image extent.
        plan.min_pixels = 0;
        Ok(Self {
            choice,
            plan,
            telemetry: RemapExecTelemetry::new(),
            fallback_reason: Mutex::new(None),
        })
    }

    pub(crate) fn convolve(
        &self,
        pixels: &[f32],
        width: usize,
        height: usize,
        kernel: &[f32; 9],
    ) -> Option<Vec<f32>> {
        let Some(pixel_count) = width.checked_mul(height).filter(|n| *n > 0) else {
            self.record_fallback("motion convolution dimensions overflow".into());
            return None;
        };
        if pixel_count != pixels.len()
            || pixels.iter().chain(kernel).any(|value| !value.is_finite())
        {
            self.record_fallback("motion convolution input is invalid".into());
            return None;
        }
        if pixel_count < self.plan.min_pixels || self.plan.scheduled_devices.is_empty() {
            return None;
        }

        let output_bytes = match pixel_count
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| u64::try_from(bytes).ok())
        {
            Some(bytes) => bytes,
            None => {
                self.record_fallback("motion convolution output size overflow".into());
                return None;
            }
        };
        let _output_lease = match crate::memory_budget::reserve_dispatch(
            &crate::memory_budget::shared_system_policy(),
            output_bytes,
            None,
        ) {
            Ok(lease) => lease,
            Err(error) => {
                self.record_fallback(format!("accelerator output residency refused: {error}"));
                return None;
            }
        };

        let start = self.plan.rr_cursor.fetch_add(1, Ordering::Relaxed)
            % self.plan.scheduled_devices.len();
        let mut failures = Vec::new();
        for offset in 0..self.plan.scheduled_devices.len() {
            let device = &self.plan.scheduled_devices
                [(start + offset) % self.plan.scheduled_devices.len()];
            let started = Instant::now();
            let result = if device.backend == "npu" {
                disc_os_ffi::signal::convolve(pixels, width, height, 1, 1, kernel)
            } else {
                let _pin = JobDeviceGuard::set(device.route_id.clone());
                disc_os_ffi::compute::convolve(false, pixels, width, height, 1, 1, kernel)
            };
            match result {
                Ok(output)
                    if output.len() == pixel_count
                        && output.iter().all(|value| value.is_finite()) =>
                {
                    let input_bytes = (pixels.len() * size_of::<f32>()) as u64;
                    let kernel_bytes = (kernel.len() * size_of::<f32>()) as u64;
                    self.telemetry.record_device_dispatch(
                        device,
                        input_bytes,
                        kernel_bytes,
                        output_bytes,
                        started.elapsed().as_micros() as u64,
                    );
                    return Some(output);
                }
                Ok(_) => failures.push(format!(
                    "{} returned an invalid motion convolution result",
                    device.route_id
                )),
                Err(error) => failures.push(format!("{}: {error}", device.route_id)),
            }
        }
        self.record_fallback(format!(
            "all compatible accelerators rejected the motion pass: {}",
            failures.join("; ")
        ));
        None
    }

    fn record_fallback(&self, reason: String) {
        self.telemetry.runtime_fallbacks.fetch_add(1, Ordering::Relaxed);
        *self
            .fallback_reason
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = Some(reason);
    }

    pub(crate) fn receipt(&self) -> Value {
        let (primary, devices) = self.telemetry.executed_devices_summary();
        let dispatches = self
            .telemetry
            .accelerator_dispatches
            .load(Ordering::Relaxed);
        let fallback_dispatches = self
            .telemetry
            .runtime_fallbacks
            .load(Ordering::Relaxed);
        let selected = primary
            .as_ref()
            .map_or("cpu", |(_, _, backend)| backend.as_str());
        let fallback_reason = self
            .fallback_reason
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
            .or_else(|| self.plan.fallback_reason.clone())
            .or_else(|| {
                (dispatches == 0 && self.choice != AcceleratorChoice::Cpu).then(|| {
                    if self.plan.discovered_devices.is_empty() {
                        "no compatible accelerator was discovered; motion ran on the multicore CPU"
                            .to_owned()
                    } else {
                        "no accelerator motion pass completed; motion ran on the multicore CPU"
                            .to_owned()
                    }
                })
            });
        json!({
            "requested": self.choice.key(),
            "selected": selected,
            "device_id": primary.as_ref().map(|(id, _, _)| id),
            "discovered_devices": self.plan.discovered_ids,
            "executed_devices": devices,
            "dispatches": dispatches,
            "fallback_dispatches": fallback_dispatches,
            "fallback_used": fallback_dispatches > 0
                || (self.choice != AcceleratorChoice::Cpu && selected == "cpu"),
            "fallback_reason": fallback_reason,
            "precision": "fp32",
        })
    }
}

fn hw_conv3x3(
    plan: &AccelRoutePlan,
    telemetry: &RemapExecTelemetry,
    src: &[f64],
    width: u32,
    height: u32,
    kernel: &[f32; 9],
) -> Option<Vec<f64>> {
    if plan.scheduled_devices.is_empty() {
        return None;
    }
    let w = width as usize;
    let h = height as usize;
    let pixels = w.checked_mul(h)?;
    if pixels < plan.min_pixels {
        return None;
    }
    let input_f32: Vec<f32> = src.iter().map(|&v| v as f32).collect();
    let input_bytes = (input_f32.len() * size_of::<f32>()) as u64;
    let kernel_bytes = (kernel.len() * size_of::<f32>()) as u64;
    let _scratch_lease = telemetry.working_set.lease(input_bytes.saturating_mul(2));

    let n = plan.scheduled_devices.len();
    let start_idx = plan.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
    for offset in 0..n {
        let dev = &plan.scheduled_devices[(start_idx + offset) % n];
        let t0 = Instant::now();
        let res = if dev.backend == "npu" {
            // Self-owned freestanding Rust Hexagon kernel over OS CDSP FastRPC.
            disc_os_ffi::signal::convolve(&input_f32, w, h, 1, 1, kernel)
        } else {
            let _job_guard = JobDeviceGuard::set(dev.route_id.clone());
            disc_os_ffi::compute::convolve(false, &input_f32, w, h, 1, 1, kernel)
        };
        if let Ok(out) = res {
            let output_bytes = (out.len() * size_of::<f32>()) as u64;
            telemetry.record_device_dispatch(
                dev,
                input_bytes,
                kernel_bytes,
                output_bytes,
                t0.elapsed().as_micros() as u64,
            );
            return Some(out.into_iter().map(f64::from).collect());
        }
    }
    telemetry.runtime_fallbacks.fetch_add(1, Ordering::Relaxed);
    None
}

/// Metadata for a retimed audio track (whether resident in memory or spooled to disk).
#[derive(Clone)]
struct RetimedAudioMeta {
    sample_rate: u32,
    source_pcm_bits: Option<u16>,
    channels: usize,
    frames: usize,
    language: [u8; 3],
    name: String,
}

/// RAII temporary disk spool storing f32 little-endian interleaved PCM samples
/// for a retimed audio track when resident audio + video would exceed the R16
/// memory ceiling. Automatically unlinked on drop.
struct SpooledAudioTrack {
    meta: RetimedAudioMeta,
    path: PathBuf,
}

impl SpooledAudioTrack {
    /// Establish ownership immediately after exclusive creation. A failed
    /// write, flush or timeline lookup must also release the private spool.
    fn begin(track: &Soundtrack) -> Result<(Self, BufWriter<std::fs::File>), String> {
        use std::collections::hash_map::RandomState;
        use std::hash::BuildHasher;

        let nonce = RandomState::new().hash_one(std::process::id());
        let path = std::env::temp_dir().join(format!(".remap-audio-{nonce:016x}.f32"));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(&path)
            .map_err(|e| format!("Cannot create audio spool: {e}"))?;
        let spool = Self {
            meta: RetimedAudioMeta {
                sample_rate: track.sample_rate,
                source_pcm_bits: track.source_pcm_bits,
                channels: track.channels.max(1),
                frames: 0,
                language: track.language,
                name: track.name.clone(),
            },
            path,
        };
        Ok((spool, BufWriter::with_capacity(32 * 1024, file)))
    }

    fn create_from_samples(track: &Soundtrack, offset_ms: i64) -> Result<Self, String> {
        let (mut spool, mut writer) = Self::begin(track)?;
        let ch = spool.meta.channels;
        let shift_frames = sync_shift_frames(offset_ms, track.sample_rate)?;
        let mut written_samples = 0usize;
        if offset_ms > 0 && shift_frames > 0 {
            let silence = vec![0u8; 4096 * 4];
            let mut rem_samples = shift_frames
                .checked_mul(ch)
                .ok_or("Audio sync shift sample count overflow")?;
            while rem_samples > 0 {
                let n = rem_samples.min(4096);
                writer
                    .write_all(&silence[..n * 4])
                    .map_err(|e| format!("Cannot write audio spool silence: {e}"))?;
                written_samples = written_samples
                    .checked_add(n)
                    .ok_or("Audio spool sample count overflow")?;
                rem_samples -= n;
            }
        }
        let start_idx = if offset_ms < 0 && shift_frames > 0 {
            shift_frames
                .checked_mul(ch)
                .unwrap_or(usize::MAX)
                .min(track.samples.len().saturating_sub(ch))
        } else {
            0
        };
        let mut raw_buf = Vec::with_capacity(4096 * 4);
        for chunk in track.samples[start_idx..].chunks(4096) {
            raw_buf.clear();
            for &s in chunk {
                raw_buf.extend_from_slice(&s.to_le_bytes());
            }
            writer
                .write_all(&raw_buf)
                .map_err(|e| format!("Cannot write audio spool samples: {e}"))?;
            written_samples += chunk.len();
        }
        writer
            .flush()
            .map_err(|e| format!("Cannot flush audio spool: {e}"))?;
        spool.meta.frames = written_samples / ch;
        Ok(spool)
    }

    /// Stream-resample `track` along `layout` directly into a disk spool in
    /// bounded chunks so full retimed output PCM is never materialized in RAM
    /// when disk spooling is active, while parallelizing independent output
    /// samples across available CPU workers.
    fn create_streaming_resample(
        track: &Soundtrack,
        layout: &RampLayout,
        offset_ms: i64,
        max_workers: usize,
    ) -> Result<(Self, u64, AudioRetimeStats), String> {
        let rate = f64::from(track.sample_rate.max(1));
        let ch = track.channels.max(1);
        let in_frames = track.frames();
        if in_frames == 0 {
            return Err("Empty soundtrack".into());
        }
        let out_frames = frame_count(layout, rate)?;
        let (mut spool, mut writer) = Self::begin(track)?;
        let shift_frames = sync_shift_frames(offset_ms, track.sample_rate)?;
        let mut written_frames = 0usize;
        if offset_ms > 0 && shift_frames > 0 {
            let silence = vec![0u8; 4096 * ch * 4];
            let mut rem = shift_frames;
            while rem > 0 {
                let n = rem.min(4096);
                writer
                    .write_all(&silence[..n * ch * 4])
                    .map_err(|e| format!("Cannot write audio spool silence: {e}"))?;
                written_frames += n;
                rem -= n;
            }
        }
        let start_frame = if offset_ms < 0 && shift_frames > 0 {
            shift_frames.min(out_frames.saturating_sub(1))
        } else {
            0
        };
        let chunk_frames = 2048usize;
        let mut samples_buf = vec![0.0f32; chunk_frames * ch];
        let mut raw_buf = Vec::with_capacity(chunk_frames * ch * 4);
        let mut stats = AudioRetimeStats::default();
        let mut f_idx = start_frame;
        while f_idx < out_frames {
            let end = (f_idx + chunk_frames).min(out_frames);
            let slice_samples = (end - f_idx) * ch;
            let chunk_stats = resample_range_parallel(
                track,
                layout,
                f_idx..end,
                &mut samples_buf[..slice_samples],
                max_workers,
            )?;
            stats.merge(chunk_stats);
            raw_buf.clear();
            for &s in &samples_buf[..slice_samples] {
                raw_buf.extend_from_slice(&s.to_le_bytes());
            }
            writer
                .write_all(&raw_buf)
                .map_err(|e| format!("Cannot write resampled audio spool: {e}"))?;
            written_frames += end - f_idx;
            f_idx = end;
        }
        writer
            .flush()
            .map_err(|e| format!("Cannot flush audio spool: {e}"))?;
        let out_bytes = (written_frames * ch * size_of::<f32>()) as u64;
        spool.meta.frames = written_frames;
        Ok((spool, out_bytes, stats))
    }

    fn open_chunk_reader(&self, chunk_frames: usize) -> Result<SpooledAudioReader, String> {
        let file = std::fs::File::open(&self.path)
            .map_err(|e| format!("Cannot reopen audio spool: {e}"))?;
        let chunk_samples = chunk_frames.max(256) * self.meta.channels.max(1);
        Ok(SpooledAudioReader {
            reader: BufReader::with_capacity(32 * 1024, file),
            raw_buf: vec![0u8; chunk_samples * 4],
        })
    }
}

impl Drop for SpooledAudioTrack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

struct SpooledAudioReader {
    reader: BufReader<std::fs::File>,
    raw_buf: Vec<u8>,
}

impl SpooledAudioReader {
    fn next_chunk(&mut self, out: &mut Vec<f32>) -> Result<bool, String> {
        out.clear();
        let mut filled = 0usize;
        while filled < self.raw_buf.len() {
            let n = self
                .reader
                .read(&mut self.raw_buf[filled..])
                .map_err(|e| format!("Cannot read audio spool: {e}"))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        let usable = filled - (filled % 4);
        if usable == 0 {
            return Ok(false);
        }
        out.reserve(usable / 4);
        for chunk in self.raw_buf[..usable].chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(true)
    }
}

enum RetimedAudioStore {
    Memory(Vec<Soundtrack>),
    DiskSpool(Vec<SpooledAudioTrack>),
}

impl RetimedAudioStore {
    fn len(&self) -> usize {
        match self {
            Self::Memory(v) => v.len(),
            Self::DiskSpool(v) => v.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn residency_label(&self) -> &'static str {
        if self.is_empty() {
            "none"
        } else {
            match self {
                Self::Memory(_) => "in-memory",
                Self::DiskSpool(_) => "disk-spooled",
            }
        }
    }

    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Memory(v) => v
                .iter()
                .map(|s| (s.samples.len() * size_of::<f32>()) as u64)
                .sum(),
            Self::DiskSpool(_) => 0,
        }
    }

    fn max_frames(&self) -> usize {
        match self {
            Self::Memory(v) => v.iter().map(Soundtrack::frames).max().unwrap_or(0),
            Self::DiskSpool(v) => v.iter().map(|s| s.meta.frames).max().unwrap_or(0),
        }
    }

    fn metas(&self) -> Vec<RetimedAudioMeta> {
        match self {
            Self::Memory(v) => v
                .iter()
                .map(|s| RetimedAudioMeta {
                    sample_rate: s.sample_rate,
                    source_pcm_bits: s.source_pcm_bits,
                    channels: s.channels,
                    frames: s.frames(),
                    language: s.language,
                    name: s.name.clone(),
                })
                .collect(),
            Self::DiskSpool(v) => v.iter().map(|s| s.meta.clone()).collect(),
        }
    }

    fn stream_track<F>(&self, track_idx: usize, chunk_frames: usize, mut on_chunk: F) -> Result<(), String>
    where
        F: FnMut(&[f32]) -> Result<(), String>,
    {
        match self {
            Self::Memory(v) => {
                let s = &v[track_idx];
                let step = chunk_frames.max(256) * s.channels.max(1);
                for chunk in s.samples.chunks(step) {
                    on_chunk(chunk)?;
                }
                Ok(())
            }
            Self::DiskSpool(v) => {
                let mut reader = v[track_idx].open_chunk_reader(chunk_frames)?;
                let mut buf = Vec::new();
                while reader.next_chunk(&mut buf)? {
                    on_chunk(&buf)?;
                }
                Ok(())
            }
        }
    }
}

fn frame_count(layout: &RampLayout, rate: f64) -> Result<usize, String> {
    let exact = layout.output_duration() * rate;
    let count = snap_sample(exact).ceil();
    if !count.is_finite() || count < 1.0 || count >= usize::MAX as f64 {
        return Err("Output duration overflow".into());
    }
    Ok(count as usize)
}

fn snap_sample(value: f64) -> f64 {
    let nearest = value.round();
    if (value - nearest).abs() <= 8.0 * f64::EPSILON * value.abs() {
        nearest
    } else {
        value
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct AudioRetimeStats {
    workers_used: usize,
    dispatches: usize,
}

impl AudioRetimeStats {
    fn merge(&mut self, other: Self) {
        self.workers_used = self.workers_used.max(other.workers_used);
        self.dispatches = self.dispatches.saturating_add(other.dispatches);
    }
}

/// Both residency paths sample exactly the same edit. A hold plays silence,
/// and a reversed interval starts with the sample immediately before its end.
fn resample_range_into(
    input: &Soundtrack,
    layout: &RampLayout,
    range: std::ops::Range<usize>,
    dst: &mut [f32],
) -> Result<(), String> {
    let rate = f64::from(input.sample_rate);
    let last = input.frames().checked_sub(1).ok_or("Empty soundtrack")?;
    let channels = input.channels;
    let mut out_pos = 0usize;
    for index in range {
        let moment = timeline::moment(layout, index as f64 / rate)?;
        let boundary = snap_sample(moment.source_time * rate);
        let position = if moment.direction == Direction::Reverse {
            boundary - 1.0
        } else {
            boundary
        };
        if moment.held || position < 0.0 || position >= input.frames() as f64 {
            for _ in 0..channels {
                dst[out_pos] = 0.0;
                out_pos += 1;
            }
            continue;
        }
        let start = position.floor() as usize;
        let end = (start + 1).min(last);
        let fraction = position - start as f64;
        for channel in 0..channels {
            let a = f64::from(input.samples[start * channels + channel]);
            let b = f64::from(input.samples[end * channels + channel]);
            dst[out_pos] = (a + (b - a) * fraction) as f32;
            out_pos += 1;
        }
    }
    Ok(())
}

/// Parallelize independent output frames (including mono soundtracks) across
/// the bounded multicore CPU pool, writing directly into disjoint slices of
/// `dst` with zero additional scratch allocation and deterministic ordering.
fn resample_range_parallel(
    input: &Soundtrack,
    layout: &RampLayout,
    range: std::ops::Range<usize>,
    dst: &mut [f32],
    max_workers: usize,
) -> Result<AudioRetimeStats, String> {
    let total_frames = range.len();
    let channels = input.channels;
    if total_frames == 0 {
        return Ok(AudioRetimeStats::default());
    }
    if dst.len() != total_frames.saturating_mul(channels) {
        return Err("Resample destination buffer size mismatch".into());
    }
    let pool_cap = active_pool_threads(max_workers.max(1));
    let desired_workers = max_workers.min(pool_cap).min(total_frames).max(1);
    let chunk_frames = total_frames.div_ceil(desired_workers);
    let active_chunks = total_frames.div_ceil(chunk_frames);
    if active_chunks <= 1 {
        resample_range_into(input, layout, range, dst)?;
        return Ok(AudioRetimeStats {
            workers_used: 1,
            dispatches: 1,
        });
    }
    let dst_ptr = SyncPtr(dst.as_mut_ptr());
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let range_start = range.start;
    let workers_used = parallel_for_measured(active_chunks, |chunk_idx| {
        let local_start = chunk_idx * chunk_frames;
        let local_end = (local_start + chunk_frames).min(total_frames);
        let frame_range = (range_start + local_start)..(range_start + local_end);
        let slice = unsafe {
            std::slice::from_raw_parts_mut(
                dst_ptr.offset(local_start * channels),
                (local_end - local_start) * channels,
            )
        };
        if let Err(err) = resample_range_into(input, layout, frame_range, slice) {
            let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(err);
            }
        }
    });
    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(AudioRetimeStats {
        workers_used: workers_used.max(1),
        dispatches: active_chunks,
    })
}

fn try_alloc_zeroed<T: Copy + Default>(len: usize, label: &str) -> Result<Vec<T>, String> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| format!("Cannot allocate {label} ({len} elements)"))?;
    buf.resize(len, T::default());
    Ok(buf)
}

fn sync_shift_frames(offset_ms: i64, sample_rate: u32) -> Result<usize, String> {
    if offset_ms == 0 || sample_rate == 0 {
        return Ok(0);
    }
    let frames_u128 = u128::from(offset_ms.unsigned_abs())
        .checked_mul(u128::from(sample_rate))
        .and_then(|n| n.checked_add(500))
        .map(|n| n / 1000)
        .ok_or("Audio sync offset overflows sample frame count")?;
    usize::try_from(frames_u128)
        .map_err(|_| "Audio sync offset overflows addressable sample count".into())
}

fn sync_shift_extra_bytes(offset_ms: i64, sample_rate: u32, channels: usize) -> Result<u128, String> {
    if offset_ms <= 0 || sample_rate == 0 || channels == 0 {
        return Ok(0);
    }
    let frames = sync_shift_frames(offset_ms, sample_rate)?;
    (frames as u128)
        .checked_mul(channels as u128)
        .and_then(|n| n.checked_mul(size_of::<f32>() as u128))
        .ok_or_else(|| "Audio sync shift byte size overflow".into())
}

/// Retime a soundtrack within the active R16 memory budget. Checks full working
/// set BEFORE allocation and batches channels so peak scratch never exceeds
/// the resident ceiling.
fn soundtrack(
    input: Soundtrack,
    layout: &RampLayout,
    mode: AudioStretchMode,
    accelerator: AcceleratorChoice,
) -> Result<(Soundtrack, AudioRetimeStats), String> {
    soundtrack_with_budget(input, layout, mode, accelerator, None)
}

fn soundtrack_with_budget(
    mut input: Soundtrack,
    layout: &RampLayout,
    mode: AudioStretchMode,
    accelerator: AcceleratorChoice,
    budget_override: Option<u64>,
) -> Result<(Soundtrack, AudioRetimeStats), String> {
    let rate = f64::from(input.sample_rate);
    let out_frames = frame_count(layout, rate)?;
    if input.channels == 0 || input.frames() == 0 {
        return Err("Empty soundtrack".into());
    }
    let channels = input.channels;
    let in_frames = input.frames();
    let in_bytes = (in_frames as u128)
        .checked_mul(channels as u128)
        .and_then(|n| n.checked_mul(size_of::<f32>() as u128))
        .ok_or("Audio input duration overflow")?;
    let out_samples = out_frames
        .checked_mul(channels)
        .ok_or("Audio output duration overflow")?;
    let out_bytes = (out_samples as u128)
        .checked_mul(size_of::<f32>() as u128)
        .ok_or("Audio output duration overflow")?;
    let single_ch_scratch = if mode == AudioStretchMode::Resample {
        0u128
    } else {
        (in_frames as u128)
            .checked_add(out_frames as u128)
            .and_then(|n| n.checked_mul(size_of::<f64>() as u128))
            .ok_or("Audio scratch overflow")?
    };

    let mut topology = resolve_topology(accelerator);
    let is_yolo = topology.memory.policy == MemoryPolicy::Yolo;
    let ceiling = u128::from(budget_override.unwrap_or(topology.memory.resident_ceiling_bytes));
    let min_bytes = in_bytes
        .saturating_add(out_bytes)
        .saturating_add(single_ch_scratch);
    if !is_yolo && min_bytes > ceiling {
        return Err(format!(
            "Retimed audio exceeds the current memory budget ({min_bytes} bytes required, ceiling {ceiling} bytes)"
        ));
    }

    let max_workers = if is_yolo {
        disc_library::memory_budget::host_cpu_cores().max(1)
    } else {
        topology.default_workers.max(1)
    };
    if is_yolo {
        topology.default_workers = max_workers;
    }

    if mode == AudioStretchMode::Resample {
        let mut interleaved = try_alloc_zeroed::<f32>(out_samples, "retimed audio samples")?;
        let stats = resample_range_parallel(
            &input,
            layout,
            0..out_frames,
            &mut interleaved,
            max_workers,
        )?;
        input.samples = interleaved;
        return Ok((input, stats));
    }

    let batch_channels = if is_yolo {
        channels.min(max_workers).max(1)
    } else {
        let rem_for_scratch = ceiling.saturating_sub(in_bytes.saturating_add(out_bytes));
        ((rem_for_scratch / single_ch_scratch.max(1)) as usize)
            .clamp(1, channels.min(max_workers))
    };

    let mut interleaved = try_alloc_zeroed::<f32>(out_samples, "retimed audio samples")?;
    let mut stats = AudioRetimeStats::default();
    let mut ch_start = 0usize;
    while ch_start < channels {
        let ch_end = (ch_start + batch_channels).min(channels);
        let batch_indices: Vec<usize> = (ch_start..ch_end).collect();
        let (stretched_batch, receipt) =
            parallel_map(&topology, "time_remap_audio", &batch_indices, |&ch| {
                let mut plane = Vec::new();
                plane
                    .try_reserve_exact(in_frames)
                    .map_err(|_| "Cannot allocate audio channel scratch buffer".to_string())?;
                for f in 0..in_frames {
                    plane.push(f64::from(input.samples[f * channels + ch]));
                }
                stretch_audio_layout(&plane, rate, layout, out_frames, mode)
                    .map_err(|e| e.to_string())
            });
        stats.merge(AudioRetimeStats {
            workers_used: receipt.threads.max(1),
            dispatches: batch_indices.len(),
        });
        for (offset, plane_res) in stretched_batch.into_iter().enumerate() {
            let ch = ch_start + offset;
            let plane = plane_res?;
            for (f, &sample) in plane.iter().enumerate() {
                interleaved[f * channels + ch] = sample as f32;
            }
        }
        ch_start = ch_end;
    }
    input.samples = interleaved;
    Ok((input, stats))
}

fn downsample_mono_2khz(sound: &Soundtrack) -> Result<Vec<f64>, String> {
    if sound.channels == 0 || sound.sample_rate == 0 || sound.frames() == 0 {
        return Ok(Vec::new());
    }
    let in_frames = sound.frames();
    let out_frames_u128 = (in_frames as u128)
        .checked_mul(2000)
        .map(|n| n / u128::from(sound.sample_rate))
        .ok_or("Audio resync preview length overflow")?
        .max(1);
    let out_frames = usize::try_from(out_frames_u128)
        .map_err(|_| "Audio resync preview exceeds addressable length")?;
    let ratio = f64::from(sound.sample_rate) / 2000.0;
    let mut out = Vec::new();
    out.try_reserve_exact(out_frames)
        .map_err(|_| format!("Cannot allocate audio resync preview ({out_frames} samples)"))?;
    for i in 0..out_frames {
        let start = ((i as f64) * ratio).floor() as usize;
        let end = (((i + 1) as f64) * ratio).ceil().min(in_frames as f64) as usize;
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for f in start..end.max(start + 1).min(in_frames) {
            let mut frame_sum = 0.0f64;
            for ch in 0..sound.channels {
                frame_sum += f64::from(sound.samples[f * sound.channels + ch]);
            }
            sum += frame_sum / sound.channels as f64;
            count += 1;
        }
        out.push(if count > 0 { sum / count as f64 } else { 0.0 });
    }
    Ok(out)
}

fn resync_max_lag_samples(target_len: usize, ref_len: usize, horizon_ms: u64) -> usize {
    let full_overlap = target_len.max(ref_len).saturating_sub(1).max(1);
    if horizon_ms == 0 {
        return full_overlap;
    }
    let horizon_u128 = u128::from(horizon_ms)
        .saturating_mul(2000)
        .saturating_add(500)
        / 1000;
    usize::try_from(horizon_u128)
        .unwrap_or(full_overlap)
        .clamp(1, full_overlap)
}

fn compute_resync_offset_ms_from_preview(
    options: &Options,
    primary_2k: Option<&[f64]>,
    budget_limit: Option<u64>,
) -> Result<i64, String> {
    if options.audio_resync == AudioResyncMode::None {
        return Ok(0);
    }
    let mut total_ms = options.audio_sync_offset_ms;
    if let Some(ref_path) = options.sync_reference.as_deref() {
        if let Some(target_2k) = primary_2k {
            let ref_clip = footage::read(Path::new(ref_path))?;
            let ref_track = ref_clip
                .audio
                .first()
                .ok_or("sync_reference has no audio track")?;
            let ref_2k = downsample_mono_2khz(ref_track)?;
            let common = target_2k.len().min(ref_2k.len());
            if common >= 64 {
                if let Some(limit) = budget_limit {
                    let total_len = target_2k
                        .len()
                        .checked_add(ref_2k.len())
                        .ok_or("Audio resync FFT size overflow")?;
                    let fft_len = total_len
                        .checked_next_power_of_two()
                        .ok_or("Audio resync FFT size overflow")?
                        .max(64);
                    let fft_bytes = (fft_len as u128)
                        .checked_mul(7)
                        .and_then(|n| n.checked_mul(size_of::<f64>() as u128))
                        .ok_or("Audio resync FFT working-set overflow")?;
                    if fft_bytes > u128::from(limit) {
                        return Err(format!(
                            "Audio auto-resync correlation exceeds the current memory budget ({fft_bytes} bytes required, ceiling {limit} bytes)"
                        ));
                    }
                }
                let max_lag = resync_max_lag_samples(
                    target_2k.len(),
                    ref_2k.len(),
                    options.audio_resync_horizon_ms,
                );
                let (lag_samples, confidence) = try_gcc_phat_lag(target_2k, &ref_2k, max_lag)?;
                if confidence > 1.5 && lag_samples.is_finite() {
                    let measured_ms = (lag_samples * 1000.0 / 2000.0).round() as i64;
                    total_ms = total_ms
                        .checked_add(measured_ms)
                        .ok_or("Audio resync total offset overflow")?;
                }
            }
        }
    }
    if options.audio_sync_max_offset_ms > 0
        && total_ms.unsigned_abs() > options.audio_sync_max_offset_ms
    {
        return Err(format!(
            "Resolved audio sync offset ({total_ms} ms) exceeds configured audio_sync_max_offset_ms ({} ms)",
            options.audio_sync_max_offset_ms
        ));
    }
    Ok(total_ms)
}

fn compute_resync_offset_ms(
    options: &Options,
    tracks: &[Soundtrack],
    budget_limit: Option<u64>,
) -> Result<i64, String> {
    let preview = tracks.first().map(downsample_mono_2khz).transpose()?;
    compute_resync_offset_ms_from_preview(options, preview.as_deref(), budget_limit)
}

fn apply_audio_sync_shift(
    mut track: Soundtrack,
    offset_ms: i64,
    budget_limit: Option<u64>,
) -> Result<Soundtrack, String> {
    if offset_ms == 0 || track.channels == 0 || track.sample_rate == 0 {
        return Ok(track);
    }
    let ch = track.channels;
    let shift_frames = sync_shift_frames(offset_ms, track.sample_rate)?;
    if shift_frames == 0 {
        return Ok(track);
    }
    if offset_ms > 0 {
        let shift_samples = shift_frames
            .checked_mul(ch)
            .ok_or("Audio sync shift sample count overflow")?;
        let total_samples = shift_samples
            .checked_add(track.samples.len())
            .ok_or("Audio sync shifted sample count overflow")?;
        let old_bytes = (track.samples.len() as u128)
            .checked_mul(size_of::<f32>() as u128)
            .ok_or("Audio input byte size overflow")?;
        let new_bytes = (total_samples as u128)
            .checked_mul(size_of::<f32>() as u128)
            .ok_or("Audio sync shifted byte size overflow")?;
        let peak_bytes = old_bytes
            .checked_add(new_bytes)
            .ok_or("Audio sync peak byte size overflow")?;
        if let Some(limit) = budget_limit {
            if peak_bytes > u128::from(limit) {
                return Err(format!(
                    "Audio sync shift exceeds the current memory budget ({peak_bytes} bytes required, ceiling {limit} bytes)"
                ));
            }
        }
        let mut shifted = try_alloc_zeroed::<f32>(total_samples, "sync-shifted audio samples")?;
        shifted[shift_samples..].copy_from_slice(&track.samples);
        track.samples = shifted;
    } else {
        let drop_samples = shift_frames
            .checked_mul(ch)
            .unwrap_or(usize::MAX)
            .min(track.samples.len().saturating_sub(ch));
        track.samples.drain(..drop_samples);
    }
    Ok(track)
}

pub(super) fn audio(x: &Value, input: Soundtrack) -> Result<Value, String> {
    let start = Instant::now();
    let options = Options::parse(x.as_object().ok_or("Expected a JSON object")?)?;
    let layout = options.layout(input.duration())?;
    let topology = resolve_topology(options.accelerator);
    let is_yolo = topology.memory.policy == MemoryPolicy::Yolo;
    let ceiling = u128::from(topology.memory.resident_ceiling_bytes);
    let budget_limit = if is_yolo {
        None
    } else {
        Some(topology.memory.resident_ceiling_bytes)
    };
    let in_bytes = (input.samples.len() * size_of::<f32>()) as u64;
    let in_frames = input.frames();
    let out_frames = frame_count(&layout, f64::from(input.sample_rate))?;
    let out_samples = out_frames
        .checked_mul(input.channels)
        .ok_or("Audio output duration overflow")?;
    let pre_shift_out_bytes = (out_samples as u128)
        .checked_mul(size_of::<f32>() as u128)
        .ok_or("Audio output byte size overflow")?;
    if options.audio_resync != AudioResyncMode::None && options.audio_sync_offset_ms > 0 {
        let shift_extra =
            sync_shift_extra_bytes(options.audio_sync_offset_ms, input.sample_rate, input.channels)?;
        let shift_peak = pre_shift_out_bytes
            .checked_mul(2)
            .and_then(|n| n.checked_add(shift_extra))
            .ok_or("Audio sync shift working-set overflow")?;
        if !is_yolo && shift_peak > ceiling {
            return Err(format!(
                "Audio sync shift exceeds the current memory budget ({shift_peak} bytes required, ceiling {ceiling} bytes)"
            ));
        }
    }
    let single_ch_scratch = if options.audio_mode == AudioStretchMode::Resample {
        0u64
    } else {
        ((in_frames + out_frames) * size_of::<f64>()) as u64
    };
    let (mut retimed, retime_stats) =
        soundtrack(input, &layout, options.audio_mode, options.accelerator)?;
    let offset_ms = compute_resync_offset_ms(&options, std::slice::from_ref(&retimed), budget_limit)?;
    retimed = apply_audio_sync_shift(retimed, offset_ms, budget_limit)?;
    let out_bytes = (retimed.samples.len() * size_of::<f32>()) as u64;
    let measured_peak = in_bytes
        .saturating_add(out_bytes)
        .saturating_add(single_ch_scratch);
    let actual_workers = retime_stats.workers_used.max(1);
    let actual_dispatches = retime_stats.dispatches.max(1);
    let dsp_engine = if actual_workers > 1 {
        "owned-multicore-cpu-dsp"
    } else {
        "owned-cpu-dsp"
    };
    let proc_mem = disc_os_ffi::fs::process_memory_usage();
    let proc_ws = proc_mem.map(|(w, _)| w);
    let proc_peak_ws = proc_mem.map(|(_, p)| p);
    let probe = discover_accelerators_cached();
    let cache_domains_json: Vec<Value> = probe
        .host
        .cache_domains
        .iter()
        .map(|c| {
            json!({
                "level": c.level,
                "kind": c.kind,
                "size_bytes": c.size_bytes,
                "line_size_bytes": c.line_size_bytes,
                "count": c.count,
            })
        })
        .collect();
    let cpu_name = cpu_device_name();
    let elapsed_us = start.elapsed().as_micros() as u64;
    let computed_bytes = in_bytes.saturating_add(out_bytes);
    let mut exec = json!({
        "device_id": "cpu:0",
        "device_name": cpu_name,
        "engine": "owned-time-remap-audio-cpu",
        "accelerator_requested": options.accelerator.key(),
        "discovered_accelerators": probe.discovered_ids,
        "discovered_devices": probe.devices.iter().map(DiscoveredComputeDevice::to_json).collect::<Vec<_>>(),
        "executed_devices": [{
            "id": "cpu:0",
            "name": cpu_name,
            "backend": "cpu",
            "engine": dsp_engine,
            "unified_memory": true,
            "dispatches": actual_dispatches,
            "bytes_computed": computed_bytes,
            "elapsed_us": elapsed_us,
            "residency_bytes": measured_peak,
            "host_device_transfers": 0,
            "transfer_bytes": 0,
            "precision": "f32/f64"
        }],
        "topology": {
            "cpu": {
                "arch": std::env::consts::ARCH,
                "logical_cores": probe.host.logical_processors,
                "scheduled_workers": actual_workers,
                "numa_nodes": probe.host.numa_node_count,
                "cache_domains": cache_domains_json,
                "isa_extensions": detect_isa_extensions(),
            },
            "memory": {
                "total_system_bytes": probe.host.total_system_memory_bytes,
                "available_system_bytes": probe.host.available_system_memory_bytes,
                "policy": memory_policy_key(topology.memory.policy),
                "ceiling_bytes": topology.memory.resident_ceiling_bytes,
                "unified_memory_single_counted": true,
            },
            "media_engines": probe.media_engines,
            "peer_paths": [],
            "fabric": probe.host.fabric,
            "external_sdk_dependencies": [],
        },
        "workers": actual_workers,
        "simd_tier": detect_simd_tier(),
        "residency": "chunked-channel-streaming",
        "audio_residency": "in-memory",
    });
    if let Some(map) = exec.as_object_mut() {
        map.insert("memory_policy".into(), json!(memory_policy_key(topology.memory.policy)));
        map.insert("memory_ceiling_bytes".into(), json!(topology.memory.resident_ceiling_bytes));
        map.insert("planned_working_set_bytes".into(), json!(measured_peak));
        map.insert("peak_working_set_bytes".into(), json!(measured_peak));
        map.insert("process_memory_measured".into(), json!(proc_mem.is_some()));
        map.insert("process_working_set_bytes".into(), json!(proc_ws));
        map.insert("process_peak_working_set_bytes".into(), json!(proc_peak_ws));
        map.insert("bytes_read".into(), json!(in_bytes));
        map.insert("bytes_computed".into(), json!(computed_bytes));
        map.insert("bytes_written".into(), json!(out_bytes));
        map.insert(
            "bytes_processed".into(),
            json!(in_bytes.saturating_add(computed_bytes).saturating_add(out_bytes)),
        );
        map.insert("host_device_transfers".into(), json!(0));
        map.insert("host_device_transfer_bytes".into(), json!(0));
        map.insert("accelerator_dispatches".into(), json!(0));
        map.insert("fallback_used".into(), json!(false));
        map.insert("fallback_reason".into(), Value::Null);
        map.insert("elapsed_us".into(), json!(elapsed_us));
    }
    let detail = if !options.segments.is_empty() {
        json!({"segments": x["segments"], "audio_mode": options.audio_mode.key(), "execution": exec})
    } else if options.points.is_empty() {
        json!({"speed": options.speed, "execution": exec})
    } else {
        json!({"speed_points": x["speed_points"], "execution": exec})
    };
    save(x, &retimed, detail)
}

fn resolve_video_container(options: &Options, output: &Path) -> Result<VideoContainer, String> {
    if let Some(afmt) = options.audio_format {
        if !afmt.supports_video() {
            return Err(
                "Time remap video output requires a video container (mp4, mov, mkv, webm, avi, ts, flv)".into(),
            );
        }
    }
    if let Some(explicit) = options.video_container {
        if !explicit.accepts_extension(output) {
            return Err(format!(
                "Output path {} does not match requested container {:?}",
                output.display(),
                explicit
            ));
        }
        return Ok(explicit);
    }
    VideoContainer::from_extension(output)
}

/// All writers consume the same negotiated format. An explicit codec choice
/// alone never grants permission to reduce a separate precision dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeliveryPlan {
    video_codec: VideoCodecChoice,
    out_bit_depth: u8,
    out_chroma: ChromaSubsampling,
    out_alpha: bool,
    audio_codec: AudioCodecChoice,
    effective_rc: RateControlChoice,
}

fn resolve_video_codec(
    options: &Options,
    container: VideoContainer,
    src_bit_depth: u8,
    src_chroma: ChromaSubsampling,
    src_has_alpha: bool,
    src_color: ColorMetadata,
) -> Result<DeliveryPlan, String> {
    let want_alpha = options.preserve_alpha.unwrap_or(src_has_alpha);
    let target_bd = options.bit_depth.unwrap_or(src_bit_depth);
    let target_chroma = options.chroma.unwrap_or(src_chroma);
    let explicit_lossy_rc = options.has_explicit_lossy_rate_control();

    let codec = match options.video_codec {
        VideoCodecChoice::Auto => match container {
            VideoContainer::WebM => VideoCodecChoice::Vp8,
            VideoContainer::Mov | VideoContainer::Mkv | VideoContainer::Avi
                if want_alpha && src_has_alpha =>
            {
                VideoCodecChoice::Rgba16
            }
            VideoContainer::Mov | VideoContainer::Mkv | VideoContainer::Avi
                if target_bd == 16 =>
            {
                VideoCodecChoice::Yuv16
            }
            _ if target_bd == 16 => {
                return Err(format!(
                    "16-bit YUV cannot be preserved in {} without silent precision downgrade; use MOV (.mov), MKV (.mkv), or AVI (.avi) with yuv16, or explicitly request bit_depth 12 with hevc_intra",
                    container.key()
                ));
            }
            VideoContainer::Mov | VideoContainer::Avi
                if target_bd == 10
                    && target_chroma == ChromaSubsampling::Yuv422
                    && (!explicit_lossy_rc || container == VideoContainer::Avi) =>
            {
                VideoCodecChoice::V210
            }
            VideoContainer::Avi if target_bd > 8 || target_chroma != ChromaSubsampling::Yuv420 => {
                VideoCodecChoice::Yuv16
            }
            VideoContainer::Mp4
            | VideoContainer::Mov
            | VideoContainer::Mkv
            | VideoContainer::HybridMp4
            | VideoContainer::Fmp4
            | VideoContainer::Ts
                if target_bd > 8
                    || target_chroma != ChromaSubsampling::Yuv420
                    || src_color.is_hdr() =>
            {
                VideoCodecChoice::HevcIntra
            }
            _ => VideoCodecChoice::H264,
        },
        explicit => explicit,
    };

    if want_alpha && src_has_alpha && codec != VideoCodecChoice::Rgba16 {
        return Err(format!(
            "{} cannot preserve source alpha. Select rgba16 in MOV or MKV, or explicitly set preserve_alpha to false",
            codec.key()
        ));
    }
    let (out_bit_depth, out_chroma, out_alpha) = match codec {
        VideoCodecChoice::Vp8 => {
            if container != VideoContainer::WebM {
                return Err("VP8 video codec requires WebM (.webm) container".into());
            }
            if target_bd > 8 {
                return Err(
                    "VP8 supports 8-bit 4:2:0 only. Explicitly set bit_depth to 8 to reduce precision, or choose a higher-precision codec"
                        .into(),
                );
            }
            if target_chroma != ChromaSubsampling::Yuv420 {
                return Err(
                    "VP8 supports 4:2:0 chroma only; choose hevc_intra, v210, or yuv16 for 4:2:2/4:4:4"
                        .into(),
                );
            }
            (8, ChromaSubsampling::Yuv420, false)
        }
        VideoCodecChoice::V210 => {
            if !matches!(
                container,
                VideoContainer::Mov | VideoContainer::Mkv | VideoContainer::Avi
            ) {
                return Err("v210 10-bit 4:2:2 codec requires MOV (.mov), MKV (.mkv), or AVI (.avi)".into());
            }
            if target_bd > 10 || options.bit_depth.is_some_and(|bd| bd != 10) {
                return Err(format!(
                    "v210 is fixed 10-bit 4:2:2. Cannot carry {target_bd}-bit depth. Explicitly set bit_depth to 10, or use yuv16"
                ));
            }
            if target_chroma == ChromaSubsampling::Yuv444 || options.chroma.is_some_and(|c| c != ChromaSubsampling::Yuv422) {
                return Err("v210 is fixed 4:2:2 chroma; use hevc_intra or yuv16 for 4:2:0/4:4:4".into());
            }
            (10, ChromaSubsampling::Yuv422, false)
        }
        VideoCodecChoice::Yuv16 => {
            if !matches!(
                container,
                VideoContainer::Mov | VideoContainer::Mkv | VideoContainer::Avi
            ) {
                return Err(
                    "yuv16 16-bit planar YUV mezzanine codec requires MOV (.mov), MKV (.mkv), or AVI (.avi)"
                        .into(),
                );
            }
            if options.bit_depth.is_some_and(|bd| bd != 16) {
                return Err(format!(
                    "yuv16 carries 16-bit YUV (requested {}-bit); use hevc_intra or v210 for 8/10/12-bit",
                    options.bit_depth.unwrap()
                ));
            }
            (16, target_chroma, false)
        }
        VideoCodecChoice::Rgba16 => {
            if !matches!(
                container,
                VideoContainer::Mov | VideoContainer::Mkv | VideoContainer::Avi
            ) {
                return Err("rgba16/b64a alpha codec requires MOV (.mov), MKV (.mkv), or AVI (.avi)".into());
            }
            if container == VideoContainer::Avi && target_bd > 8 {
                return Err(
                    "AVI uncompressed DIB RGBA is 8-bit per channel. Use MOV or MKV to preserve precision, or explicitly set bit_depth to 8"
                        .into(),
                );
            }
            let out_bd = if container == VideoContainer::Avi { 8 } else { 16 };
            (out_bd, ChromaSubsampling::Yuv444, true)
        }
        VideoCodecChoice::HevcIntra => {
            if matches!(container, VideoContainer::WebM | VideoContainer::Avi) {
                return Err("hevc_intra codec is not supported in WebM or AVI; use MP4, MOV, MKV, or TS".into());
            }
            if target_bd == 16 {
                return Err(
                    "hevc_intra supports 8, 10, or 12-bit depth only and refuses silent downgrade from 16-bit; use yuv16 in MOV (.mov), MKV (.mkv), or AVI (.avi) for lossless 16-bit YUV, or explicitly request bit_depth 12"
                        .into(),
                );
            }
            let out_bd = match target_bd {
                8 | 10 | 12 => target_bd,
                other => {
                    return Err(format!(
                        "hevc_intra supports 8, 10, or 12-bit depth (got {other})"
                    ));
                }
            };
            (out_bd, target_chroma, false)
        }
        VideoCodecChoice::H264 | VideoCodecChoice::H264Intra => {
            if container == VideoContainer::WebM {
                return Err("H.264 codec is not supported in WebM; use VP8 for WebM or MP4/MOV/MKV/AVI/TS/FLV for H.264".into());
            }
            if target_bd > 8 {
                return Err(format!(
                    "{} supports 8-bit 4:2:0 only (received {target_bd}-bit). Explicitly set bit_depth to 8, or use a higher-precision codec",
                    codec.key()
                ));
            }
            if target_chroma != ChromaSubsampling::Yuv420 {
                return Err(format!(
                    "{} supports 4:2:0 chroma only; use hevc_intra, v210, or yuv16 for 4:2:2/4:4:4",
                    codec.key()
                ));
            }
            (8, ChromaSubsampling::Yuv420, false)
        }
        VideoCodecChoice::Auto => unreachable!(),
    };
    let effective_rc = validate_codec_rate_control(options, codec)?;
    let audio_codec = resolve_audio_codec(options, container, codec)?;
    let precision_sink = match container {
        VideoContainer::Mov | VideoContainer::Mp4 => audio_codec != AudioCodecChoice::Flac,
        VideoContainer::Mkv | VideoContainer::Avi => true,
        _ => false,
    };
    if !precision_sink && (out_bit_depth > 8 || out_chroma != ChromaSubsampling::Yuv420 || out_alpha) {
        return Err(format!(
            "The {} writer for this codec combination only accepts 8-bit 4:2:0 without alpha. Use MKV or MOV to preserve precision, or specify bit_depth 8, chroma 420 and preserve_alpha false",
            container.key()
        ));
    }
    Ok(DeliveryPlan { video_codec: codec, out_bit_depth, out_chroma, out_alpha, audio_codec, effective_rc })
}

fn validate_codec_rate_control(
    options: &Options,
    video_codec: VideoCodecChoice,
) -> Result<RateControlChoice, String> {
    if video_codec == VideoCodecChoice::Vp8 && options.rate_control == RateControlChoice::Lossless {
        return Err(
            "VP8 does not support lossless coding; choose h264, hevc_intra, v210, yuv16, or rgba16 for lossless output"
                .into(),
        );
    }
    if video_codec.is_uncompressed_mezzanine() {
        if options.has_explicit_lossy_rate_control() {
            return Err(format!(
                "Uncompressed mezzanine codec {} is inherently lossless and does not accept lossy rate-control parameters (bitrate_kbps, max_bitrate_kbps, qp, crf, passes=2, or lossy rate_control); omit those controls or select h264, h264_intra, hevc_intra, or vp8",
                video_codec.key()
            ));
        }
        return Ok(RateControlChoice::Lossless);
    }
    Ok(options.rate_control)
}

fn resolve_audio_codec(
    options: &Options,
    container: VideoContainer,
    video_codec: VideoCodecChoice,
) -> Result<AudioCodecChoice, String> {
    let codec = match options.audio_codec {
        AudioCodecChoice::Auto => match container {
            VideoContainer::WebM => AudioCodecChoice::Vorbis,
            VideoContainer::Avi => AudioCodecChoice::Pcm,
            VideoContainer::Mov if video_codec.is_uncompressed_mezzanine() => AudioCodecChoice::Pcm,
            _ => AudioCodecChoice::Aac,
        },
        explicit => explicit,
    };
    match (container, codec) {
        (VideoContainer::WebM, AudioCodecChoice::Vorbis) => Ok(codec),
        (VideoContainer::WebM, _) => Err("WebM container requires Vorbis audio_codec".into()),
        (_, AudioCodecChoice::Vorbis) => Err("Vorbis audio_codec requires WebM container".into()),
        (VideoContainer::Avi, AudioCodecChoice::Pcm) => Ok(codec),
        (VideoContainer::Avi, _) => Err("AVI container supports PCM audio_codec".into()),
        (VideoContainer::HybridMp4 | VideoContainer::Fmp4, AudioCodecChoice::Pcm) => {
            Err("Fragmented MP4 cannot carry PCM on this output path. Use MP4, MOV or MKV for PCM".into())
        }
        (VideoContainer::Mp4 | VideoContainer::Mov, AudioCodecChoice::Alac) => Ok(codec),
        (_, AudioCodecChoice::Alac) => Err("ALAC audio_codec requires MP4 or MOV container".into()),
        (VideoContainer::Ts, AudioCodecChoice::Pcm | AudioCodecChoice::Flac) => {
            Err("MPEG-TS container supports AAC or AC-3 audio_codec".into())
        }
        (VideoContainer::Flv, AudioCodecChoice::Flac | AudioCodecChoice::Ac3) => {
            Err("FLV container supports AAC or PCM audio_codec".into())
        }
        _ => Ok(codec),
    }
}

fn rate_control_mode_from_choice(
    choice: RateControlChoice,
    options: &Options,
) -> RateControlMode {
    match choice {
        RateControlChoice::Vbr1Pass | RateControlChoice::Vbr2Pass => RateControlMode::Vbr,
        RateControlChoice::Cbr => RateControlMode::Cbr,
        RateControlChoice::Cqp => RateControlMode::Cqp {
            qp: options.qp.unwrap_or(18),
        },
        RateControlChoice::Crf => RateControlMode::CrfTenths {
            crf_tenths: options.crf_tenths.unwrap_or(180),
        },
        RateControlChoice::Lossless => RateControlMode::Lossless,
    }
}

fn build_h264_config(
    width: usize,
    height: usize,
    fps_rounded: u32,
    video_codec: VideoCodecChoice,
    effective_rc: RateControlChoice,
    options: &Options,
    color: ColorMetadata,
) -> H264EncoderConfig {
    let target_kbps = options.bitrate_kbps.unwrap_or(8_000);
    let mut cfg = H264EncoderConfig::new(width, height, fps_rounded, target_kbps);
    cfg.max_bitrate_kbps = options.max_bitrate_kbps;
    cfg.keyframe_interval = if video_codec == VideoCodecChoice::H264Intra {
        1
    } else {
        options.keyframe_interval.unwrap_or(fps_rounded * 2).max(1)
    };
    cfg.b_frames = 0;
    cfg.rate_control = match effective_rc {
        RateControlChoice::Vbr1Pass | RateControlChoice::Vbr2Pass => {
            cfg.qp_max = 51;
            RateControlMode::Vbr
        }
        RateControlChoice::Cbr => {
            cfg.qp_max = 51;
            RateControlMode::Cbr
        }
        RateControlChoice::Cqp => RateControlMode::Cqp {
            qp: options.qp.unwrap_or(18),
        },
        RateControlChoice::Crf => {
            if cfg.max_bitrate_kbps.is_some() {
                cfg.qp_max = 51;
            }
            RateControlMode::CrfTenths {
                crf_tenths: options.crf_tenths.unwrap_or(180),
            }
        }
        RateControlChoice::Lossless => {
            cfg.qp_min = 0;
            cfg.use_cabac = false;
            cfg.keyframe_interval = 1;
            RateControlMode::Lossless
        }
    };
    cfg.color_primaries = Some(color.primaries.min(255) as u8);
    cfg.transfer_characteristics = Some(color.transfer_characteristics.min(255) as u8);
    cfg.matrix_coefficients = Some(color.matrix_coefficients.min(255) as u8);
    cfg.full_range = color.full_range;
    cfg
}

/// Compact per-frame Pass-1 statistics for streaming two-pass VBR (17 bytes/frame).
#[derive(Clone, Copy)]
struct TwoPassFrameStat {
    p1_bits: f64,
    complexity: f64,
    p1_qp: u8,
}

/// Water-filling two-pass bit allocation honoring both `target_bitrate_kbps`
/// and strict `max_bitrate_kbps` without any overshoot multiplier.
/// Returns `(planned_qp, planned_bits)` per frame.
fn plan_two_pass_schedule(
    stats: &[TwoPassFrameStat],
    target_bitrate_kbps: u32,
    max_bitrate_kbps: Option<u32>,
    out_fps: (u32, u32),
    qp_min: u8,
    qp_max: u8,
) -> Vec<(u8, f64)> {
    let n = stats.len();
    if n == 0 {
        return Vec::new();
    }
    let fps_f = f64::from(out_fps.0) / f64::from(out_fps.1.max(1));
    let total_target_bits = (n as f64 / fps_f) * f64::from(target_bitrate_kbps.max(32)) * 1000.0;
    let max_frame_bits = max_bitrate_kbps
        .filter(|&m| m > 0)
        .map(|m| (f64::from(m) * 1000.0 * 0.94) / fps_f);

    let weights: Vec<f64> = stats
        .iter()
        .map(|s| s.p1_bits.max(64.0) * s.complexity.powf(0.35))
        .collect();

    // Iterative water-filling so no frame exceeds `max_frame_bits` while
    // redistributed surplus still matches `total_target_bits`.
    let mut alloc = vec![0.0f64; n];
    let mut capped = vec![false; n];
    let mut remaining_bits = total_target_bits;
    for _ in 0..8 {
        let active_weight: f64 = (0..n)
            .filter(|&i| !capped[i])
            .map(|i| weights[i])
            .sum();
        if active_weight <= 0.0 || remaining_bits <= 0.0 {
            break;
        }
        let mut newly_capped = false;
        for i in 0..n {
            if capped[i] {
                continue;
            }
            let share = remaining_bits * (weights[i] / active_weight);
            if let Some(ceiling) = max_frame_bits {
                if share > ceiling {
                    alloc[i] = ceiling;
                    capped[i] = true;
                    remaining_bits = (remaining_bits - ceiling).max(0.0);
                    newly_capped = true;
                } else {
                    alloc[i] = share;
                }
            } else {
                alloc[i] = share;
            }
        }
        if !newly_capped {
            break;
        }
    }

    let mut schedule = Vec::with_capacity(n);
    for i in 0..n {
        let ratio = (alloc[i].max(64.0) / stats[i].p1_bits.max(64.0)).clamp(0.0625, 16.0);
        let delta_qp = (-6.0 * ratio.log2()).round() as i32;
        let base = i32::from(stats[i].p1_qp);
        let qp = (base + delta_qp).clamp(i32::from(qp_min), i32::from(qp_max)) as u8;
        schedule.push((qp, alloc[i].max(64.0)));
    }
    schedule
}

/// Closed-loop Pass-2 QP governor combining the two-pass schedule with real-time
/// cumulative drift feedback and a strict 1-second sliding peak-bitrate window.
struct ClosedLoopTwoPass {
    schedule: Vec<(u8, f64)>,
    qp_min: u8,
    qp_max: u8,
    window_cap: usize,
    max_window_bits: Option<f64>,
    max_frame_bits: Option<f64>,
    window_bits: VecDeque<u64>,
    window_sum: u64,
    cum_planned_bits: f64,
    cum_actual_bits: f64,
}

impl ClosedLoopTwoPass {
    fn new(
        schedule: Vec<(u8, f64)>,
        out_fps: (u32, u32),
        max_bitrate_kbps: Option<u32>,
        qp_min: u8,
        qp_max: u8,
    ) -> Self {
        let fps_f = (f64::from(out_fps.0) / f64::from(out_fps.1.max(1))).max(1.0);
        let window_cap = fps_f.round().max(1.0) as usize;
        let max_window_bits = max_bitrate_kbps
            .filter(|&m| m > 0)
            .map(|m| f64::from(m) * 1000.0 * (window_cap as f64 / fps_f));
        let max_frame_bits = max_bitrate_kbps
            .filter(|&m| m > 0)
            .map(|m| (f64::from(m) * 1000.0) / fps_f);
        Self {
            schedule,
            qp_min,
            qp_max,
            window_cap,
            max_window_bits,
            max_frame_bits,
            window_bits: VecDeque::with_capacity(window_cap + 1),
            window_sum: 0,
            cum_planned_bits: 0.0,
            cum_actual_bits: 0.0,
        }
    }

    fn select_qp(&self, idx: usize) -> Option<u8> {
        let &(planned_qp, planned_bits) = self.schedule.get(idx)?;
        let mut qp = i32::from(planned_qp);
        if self.cum_planned_bits > 0.0 && self.cum_actual_bits > 0.0 {
            let drift = (self.cum_actual_bits / self.cum_planned_bits).clamp(0.25, 4.0);
            if drift > 1.03 {
                qp += (5.5 * drift.log2()).ceil() as i32;
            } else if drift < 0.96 {
                qp += (4.5 * drift.log2()).floor() as i32;
            }
        }
        if let (Some(max_win), Some(max_frm)) = (self.max_window_bits, self.max_frame_bits) {
            let projected_sum = if self.window_bits.len() >= self.window_cap {
                self.window_sum.saturating_sub(self.window_bits.front().copied().unwrap_or(0))
            } else {
                self.window_sum
            } as f64
                + planned_bits;
            let active_frames = (self.window_bits.len().min(self.window_cap - 1) + 1) as f64;
            let active_cap = max_win * (active_frames / (self.window_cap as f64));
            if projected_sum > active_cap * 0.90 {
                let over = (projected_sum / (active_cap * 0.88).max(1.0)).max(1.05);
                qp += (6.0 * over.log2()).ceil().clamp(2.0, 12.0) as i32;
            } else if planned_bits > max_frm * 0.94 {
                let over = (planned_bits / (max_frm * 0.92).max(1.0)).max(1.05);
                qp += (6.0 * over.log2()).ceil().clamp(1.0, 10.0) as i32;
            }
        }
        Some(qp.clamp(i32::from(self.qp_min), i32::from(self.qp_max)) as u8)
    }

    fn record_frame(&mut self, idx: usize, actual_bits: u64) {
        let planned_bits = self.schedule.get(idx).map_or(actual_bits as f64, |s| s.1);
        self.cum_planned_bits += planned_bits;
        self.cum_actual_bits += actual_bits as f64;
        self.window_bits.push_back(actual_bits);
        self.window_sum = self.window_sum.saturating_add(actual_bits);
        while self.window_bits.len() > self.window_cap {
            if let Some(old) = self.window_bits.pop_front() {
                self.window_sum = self.window_sum.saturating_sub(old);
            }
        }
    }
}

fn write_mp4_audio_tracks(
    writer: &mut Mp4Writer,
    audio_store: &RetimedAudioStore,
    audio_codec: AudioCodecChoice,
    audio_bitrate_kbps: u32,
    audio_bit_depth: u16,
    telemetry: &RemapExecTelemetry,
) -> Result<(), String> {
    if audio_store.is_empty() {
        return Ok(());
    }
    let metas = audio_store.metas();
    match audio_codec {
        AudioCodecChoice::Aac => {
            let mut encoders = Vec::with_capacity(metas.len());
            for meta in &metas {
                if !matches!(meta.channels, 1 | 2 | 6) || meta.sample_rate == 0 {
                    return Err("The soundtrack format is unsupported by the AAC encoder".into());
                }
                let rate = if matches!(
                    meta.sample_rate,
                    32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
                ) {
                    meta.sample_rate
                } else {
                    48_000
                };
                let enc = AacEncoder::new(rate, meta.channels as u16, audio_bitrate_kbps);
                let idx = writer.add_audio(AudioTrackSpec::aac(
                    &meta.name,
                    meta.language,
                    enc.sample_rate,
                    enc.channels,
                    enc.audio_specific_config(),
                ));
                encoders.push((idx, rate, meta.sample_rate, meta.channels, AacPcmStream::new(enc)));
            }
            for (t_idx, (idx, out_rate, in_rate, channels, mut stream)) in
                encoders.into_iter().enumerate()
            {
                let _buf_lease = telemetry
                    .working_set
                    .lease((4096 * channels * size_of::<f32>()) as u64);
                audio_store.stream_track(t_idx, 4096, |chunk| {
                    let t0 = Instant::now();
                    let in_b = (chunk.len() * size_of::<f32>()) as u64;
                    let mut out_b = 0u64;
                    let mut pcm: Vec<i16> = chunk
                        .iter()
                        .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                        .collect();
                    if out_rate != in_rate {
                        pcm = crate::media_pipeline::aac::resample_pcm_i16(
                            &pcm,
                            channels,
                            in_rate,
                            out_rate,
                        );
                    }
                    for sample in stream.push(&pcm) {
                        out_b = out_b.saturating_add(sample.data.len() as u64);
                        writer.set_audio_frame_samples(idx, sample.samples_per_channel as u32);
                        writer.write_audio_sample(idx, &sample.data)?;
                    }
                    telemetry.record_codec_work(in_b, out_b, t0.elapsed().as_micros() as u64);
                    Ok(())
                })?;
                let t_flush = Instant::now();
                let mut flush_out = 0u64;
                for sample in stream.finish() {
                    flush_out = flush_out.saturating_add(sample.data.len() as u64);
                    writer.set_audio_frame_samples(idx, sample.samples_per_channel as u32);
                    writer.write_audio_sample(idx, &sample.data)?;
                }
                if flush_out > 0 {
                    telemetry.record_codec_work(0, flush_out, t_flush.elapsed().as_micros() as u64);
                }
            }
        }
        AudioCodecChoice::Pcm => {
            let bits = if audio_bit_depth >= 24 { 24u16 } else { 16u16 };
            let mut indices = Vec::with_capacity(metas.len());
            for meta in &metas {
                let idx = writer.add_audio(AudioTrackSpec::pcm(
                    &meta.name,
                    meta.language,
                    meta.sample_rate,
                    meta.channels as u16,
                    bits,
                ));
                indices.push((idx, meta.channels.max(1)));
            }
            for (t_idx, (idx, ch)) in indices.into_iter().enumerate() {
                let _buf_lease = telemetry
                    .working_set
                    .lease((1024 * ch * size_of::<f32>()) as u64);
                audio_store.stream_track(t_idx, 1024, |chunk| {
                    let t0 = Instant::now();
                    let in_b = (chunk.len() * size_of::<f32>()) as u64;
                    let spc = (chunk.len() / ch) as u32;
                    let mut raw = Vec::with_capacity(chunk.len() * usize::from(bits / 8));
                    if bits == 24 {
                        for &s in chunk {
                            let v = (f64::from(s) * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                            let be = v.to_be_bytes();
                            raw.extend_from_slice(&be[1..4]);
                        }
                    } else {
                        for &s in chunk {
                            let v = (f64::from(s) * 32_768.0).round() as i16;
                            raw.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    telemetry.record_codec_work(
                        in_b,
                        raw.len() as u64,
                        t0.elapsed().as_micros() as u64,
                    );
                    writer.write_audio_sample_with_duration(idx, &raw, spc)?;
                    Ok(())
                })?;
            }
        }
        AudioCodecChoice::Alac => {
            let mut encoders = Vec::with_capacity(metas.len());
            for meta in &metas {
                let enc = alac::AlacStreamEncoder::new(meta.sample_rate, meta.channels)?;
                let idx = writer.add_audio(AudioTrackSpec::alac(
                    &meta.name,
                    meta.language,
                    meta.sample_rate,
                    meta.channels as u16,
                    enc.magic_cookie(),
                ));
                encoders.push((idx, meta.channels, enc));
            }
            for (t_idx, (idx, channels, mut enc)) in encoders.into_iter().enumerate() {
                let _buf_lease = telemetry
                    .working_set
                    .lease((4096 * channels * (size_of::<f32>() + 3)) as u64);
                audio_store.stream_track(t_idx, 4096, |chunk| {
                    let t0 = Instant::now();
                    let in_b = (chunk.len() * size_of::<f32>()) as u64;
                    let mut out_b = 0u64;
                    for (pkt, dur) in enc.push_f32(chunk)? {
                        out_b = out_b.saturating_add(pkt.len() as u64);
                        writer.write_audio_sample_with_duration(idx, &pkt, dur)?;
                    }
                    telemetry.record_codec_work(in_b, out_b, t0.elapsed().as_micros() as u64);
                    Ok(())
                })?;
                let t_flush = Instant::now();
                if let Some((pkt, dur)) = enc.finish()? {
                    let out_b = pkt.len() as u64;
                    writer.write_audio_sample_with_duration(idx, &pkt, dur)?;
                    telemetry.record_codec_work(0, out_b, t_flush.elapsed().as_micros() as u64);
                }
            }
        }
        AudioCodecChoice::Ac3 => {
            let mut specs = Vec::with_capacity(metas.len());
            for meta in &metas {
                if !(1..=6).contains(&meta.channels) || meta.sample_rate == 0 {
                    return Err(format!(
                        "AC-3 supports 1..=6 channels with positive sample rate (got {} channels, {} Hz)",
                        meta.channels, meta.sample_rate
                    ));
                }
                let out_sr = ac3::resolve_sample_rate(meta.sample_rate);
                let kbps = ac3::resolve_bitrate_kbps(meta.channels, audio_bitrate_kbps);
                let idx = writer.add_audio(AudioTrackSpec::ac3(
                    &meta.name,
                    meta.language,
                    out_sr,
                    meta.channels as u16,
                ));
                specs.push((idx, meta.channels, meta.sample_rate, kbps));
            }
            for (t_idx, (idx, channels, sample_rate, kbps)) in specs.into_iter().enumerate() {
                let mut enc = ac3::Ac3StreamEncoder::new(sample_rate, channels, kbps)?;
                let _buf_lease = telemetry
                    .working_set
                    .lease((3072 * channels * size_of::<f32>()) as u64);
                audio_store.stream_track(t_idx, 3072, |chunk| {
                    let t0 = Instant::now();
                    let in_b = (chunk.len() * size_of::<f32>()) as u64;
                    let mut out_b = 0u64;
                    for (frame, spc) in enc.push_audio(ac3::AudioBuffer {
                        samples: chunk, channels, layout: ac3::ChannelLayout::Wave,
                    })? {
                        out_b = out_b.saturating_add(frame.len() as u64);
                        writer.set_audio_frame_samples(idx, spc);
                        writer.write_audio_sample(idx, &frame)?;
                    }
                    telemetry.record_codec_work(in_b, out_b, t0.elapsed().as_micros() as u64);
                    Ok(())
                })?;
                let t_flush = Instant::now();
                let mut flush_out = 0u64;
                for (frame, spc) in enc.flush()? {
                    flush_out = flush_out.saturating_add(frame.len() as u64);
                    writer.set_audio_frame_samples(idx, spc);
                    writer.write_audio_sample(idx, &frame)?;
                }
                if flush_out > 0 {
                    telemetry.record_codec_work(0, flush_out, t_flush.elapsed().as_micros() as u64);
                }
            }
        }
        _ => return Err("Unsupported audio codec for MP4/MOV writer".into()),
    }
    Ok(())
}

enum RenderedChunk {
    Yuv(Vec<YuvPicture>),
    Rgb16(Vec<Picture>),
}

fn yuv_picture_bytes(p: &YuvPicture) -> u64 {
    let n = p.y().len() + p.cb().len() + p.cr().len() + p.alpha().map_or(0, <[u16]>::len);
    (n * size_of::<u16>()) as u64
}

fn rgb16_picture_bytes(p: &Picture) -> u64 {
    let pixels = (p.width() as u64).saturating_mul(p.height() as u64);
    pixels.saturating_mul(if p.has_alpha() { 8 } else { 6 })
}

fn luma_change_u16(left: &[u16], right: &[u16], max_sample: f64) -> f64 {
    if left.is_empty() || left.len() != right.len() {
        return 0.0;
    }
    left.iter()
        .zip(right)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() / max_sample)
        .sum::<f64>()
        / left.len() as f64
}

fn luma_change_rgb(left: &Picture, right: &Picture) -> f64 {
    if left.width() != right.width() || left.height() != right.height() || left.pixels().is_empty() {
        return 0.0;
    }
    left.pixels()
        .iter()
        .zip(right.pixels())
        .map(|(a, b)| {
            let luma_a = 0.2126 * f64::from(a.r) + 0.7152 * f64::from(a.g) + 0.0722 * f64::from(a.b);
            let luma_b = 0.2126 * f64::from(b.r) + 0.7152 * f64::from(b.g) + 0.0722 * f64::from(b.b);
            (luma_a - luma_b).abs() / 65535.0
        })
        .sum::<f64>()
        / left.pixels().len() as f64
}

#[allow(clippy::too_many_arguments)]
fn render_chunk(
    reader: &mut PrecisionVideoReader,
    chunk: &[FrameSample],
    use_yuv_space: bool,
    out_bit_depth: u8,
    out_chroma: ChromaSubsampling,
    color: ColorMetadata,
    method: Interpolation,
    scene_cut_threshold: Option<f64>,
    motion: MotionSettings,
    topology: &ComputeTopology,
    accel_plan: &AccelRoutePlan,
    telemetry: &RemapExecTelemetry,
) -> Result<RenderedChunk, String> {
    let mut index_map: BTreeMap<usize, usize> = BTreeMap::new();
    for s in chunk {
        let a = s.source_frame as usize;
        index_map.entry(a).or_insert(0);
        if s.fraction > 0.0 {
            let b = s.next_source_frame as usize;
            index_map.entry(b).or_insert(0);
        }
    }
    let ordered_indices: Vec<usize> = index_map.keys().copied().collect();
    for (local, &src_idx) in ordered_indices.iter().enumerate() {
        index_map.insert(src_idx, local);
    }
    let remapped: Vec<FrameSample> = chunk
        .iter()
        .map(|s| FrameSample {
            output_index: s.output_index,
            output_time: s.output_time,
            source_time: s.source_time,
            source_frame: index_map[&(s.source_frame as usize)] as u64,
            next_source_frame: if s.fraction > 0.0 {
                index_map[&(s.next_source_frame as usize)] as u64
            } else {
                index_map[&(s.source_frame as usize)] as u64
            },
            fraction: s.fraction,
            direction: s.direction,
        })
        .collect();
    let mut unique_pairs: Vec<(usize, usize)> = Vec::new();
    let mut seen_pairs = BTreeSet::new();
    if method == Interpolation::Motion {
        for s in &remapped {
            let a = s.source_frame as usize;
            let b = s.next_source_frame as usize;
            if s.fraction > 0.0 && a != b && seen_pairs.insert((a, b)) {
                unique_pairs.push((a, b));
            }
        }
    }
    let has_motion = !unique_pairs.is_empty();
    let pixels = (reader.header().width as u64).saturating_mul(reader.header().height as u64);
    let motion_scratch_est = if has_motion {
        let active_w = topology
            .default_workers
            .min(unique_pairs.len().saturating_mul(2).max(1)) as u64;
        pixels.saturating_mul(128).saturating_mul(active_w)
    } else {
        0
    };

    if use_yuv_space {
        let decode_t0 = Instant::now();
        let mut local_yuv = Vec::with_capacity(ordered_indices.len());
        let yuv_bd = out_bit_depth.clamp(8, 16);
        let mut local_bytes = 0u64;
        for &src_idx in &ordered_indices {
            let pic = match reader.load_frame(src_idx)? {
                PrecisionFrame::Yuv(p) => p,
                PrecisionFrame::Rgb16(p) => {
                    YuvPicture::from_picture(&p, yuv_bd, out_chroma, color)
                }
            };
            local_bytes = local_bytes.saturating_add(yuv_picture_bytes(&pic));
            local_yuv.push(pic);
        }
        telemetry
            .decode_us
            .fetch_add(decode_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        let _src_lease = telemetry.working_set.lease(local_bytes);
        let _motion_lease = telemetry.working_set.lease(motion_scratch_est);

        let mut cut_pairs = BTreeSet::new();
        let mut pair_index = BTreeMap::new();
        let mut motion_pairs_to_estimate = Vec::new();
        for &(a, b) in &unique_pairs {
            let is_cut = scene_cut_threshold.is_some_and(|threshold| {
                luma_change_u16(local_yuv[a].y(), local_yuv[b].y(), f64::from(local_yuv[a].max_sample()))
                    > threshold
            });
            if is_cut {
                cut_pairs.insert((a, b));
            } else {
                let index = motion_pairs_to_estimate.len();
                motion_pairs_to_estimate.push((a, b));
                pair_index.insert((a, b), index);
            }
        }

        // Stage 2: Topology-scheduled bidirectional optical flow (forward & backward
        // directions scheduled concurrently across CPU cores + GPU/self-owned CDSP).
        let motion_pairs: Vec<MotionPair> = if !motion_pairs_to_estimate.is_empty() {
            let motion_t0 = Instant::now();
            let mut dir_tasks = Vec::with_capacity(motion_pairs_to_estimate.len() * 2);
            for (p_idx, &(a, b)) in motion_pairs_to_estimate.iter().enumerate() {
                dir_tasks.push((p_idx, a, b));
                dir_tasks.push((p_idx, b, a));
            }
            let (flows_res, _) = parallel_map(topology, "time_remap_motion_yuv", &dir_tasks, |&(_, a, b)| {
                let conv_fn = |buf: &[f64], w: u32, h: u32, kernel: &[f32; 9]| {
                    hw_conv3x3(accel_plan, telemetry, buf, w, h, kernel)
                };
                let conv: Option<Conv3x3Op<'_>> = if accel_plan.scheduled_devices.is_empty() {
                    None
                } else {
                    Some(&conv_fn)
                };
                estimate_motion_yuv_with_conv(&local_yuv[a], &local_yuv[b], motion, conv)
            });
            let mut flows = Vec::with_capacity(flows_res.len());
            for f in flows_res {
                flows.push(f.map_err(|e| e.to_string())?);
            }
            let pair_ids: Vec<usize> = (0..motion_pairs_to_estimate.len()).collect();
            let (occlusions, _) = parallel_map(topology, "time_remap_occ_yuv", &pair_ids, |&p_idx| {
                occlusion_from_flows(&flows[p_idx * 2], &flows[p_idx * 2 + 1])
            });
            let mut flow_iter = flows.into_iter();
            let mut pairs_out = Vec::with_capacity(motion_pairs_to_estimate.len());
            for occ in occlusions {
                let forward = flow_iter.next().expect("forward flow");
                let backward = flow_iter.next().expect("backward flow");
                pairs_out.push(MotionPair {
                    forward,
                    backward,
                    occlusion: occ,
                });
            }
            // Per pair: 2 luma f64 inputs + 2 (Ix,Iy) gradient fields + 2 (u,v) f64 flow fields + 2 bool occlusion masks.
            let pair_compute_b = pixels.saturating_mul(8 * 8 + 2);
            telemetry.motion_compute_bytes.fetch_add(
                pair_compute_b.saturating_mul(motion_pairs_to_estimate.len() as u64),
                Ordering::Relaxed,
            );
            telemetry
                .motion_dispatches
                .fetch_add(dir_tasks.len() as u64, Ordering::Relaxed);
            telemetry
                .motion_us
                .fetch_add(motion_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            pairs_out
        } else {
            Vec::new()
        };

        // Stage 3: Per-frame parallel synthesis/blending across all workers.
        let synth_t0 = Instant::now();
        let (rendered, _) = parallel_map(topology, "time_remap_synth_yuv", &remapped, |sample| {
            let a = sample.source_frame as usize;
            let b = sample.next_source_frame as usize;
            if a == b || sample.fraction == 0.0 {
                return Ok(local_yuv[a].clone());
            }
            match method {
                Interpolation::Blend => blend_yuv(&local_yuv[a], &local_yuv[b], sample.fraction),
                Interpolation::Motion => {
                    if cut_pairs.contains(&(a, b)) {
                        return Ok(if sample.fraction < 0.5 {
                            local_yuv[a].clone()
                        } else {
                            local_yuv[b].clone()
                        });
                    }
                    let p_idx = pair_index[&(a, b)];
                    synthesize_yuv(&local_yuv[a], &local_yuv[b], sample.fraction, &motion_pairs[p_idx])
                }
            }
        });
        let mut out = Vec::with_capacity(chunk.len());
        let mut out_bytes = 0u64;
        for pic in rendered {
            let pic = pic.map_err(|e| e.to_string())?;
            out_bytes = out_bytes.saturating_add(yuv_picture_bytes(&pic));
            out.push(pic);
        }
        telemetry
            .synthesis_us
            .fetch_add(synth_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        telemetry
            .render_dispatches
            .fetch_add(out.len() as u64, Ordering::Relaxed);
        telemetry
            .working_set
            .observe_peak_with_extra(reader.cache_resident_bytes().saturating_add(out_bytes));
        telemetry
            .video_render_bytes
            .fetch_add(local_bytes.saturating_add(out_bytes), Ordering::Relaxed);
        Ok(RenderedChunk::Yuv(out))
    } else {
        let decode_t0 = Instant::now();
        let mut local_rgb = Vec::with_capacity(ordered_indices.len());
        let mut local_bytes = 0u64;
        for &src_idx in &ordered_indices {
            let pic = match reader.load_frame(src_idx)? {
                PrecisionFrame::Rgb16(p) => p,
                PrecisionFrame::Yuv(p) => p.to_picture16(),
            };
            local_bytes = local_bytes.saturating_add(rgb16_picture_bytes(&pic));
            local_rgb.push(pic);
        }
        telemetry
            .decode_us
            .fetch_add(decode_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        let _src_lease = telemetry.working_set.lease(local_bytes);
        let _motion_lease = telemetry.working_set.lease(motion_scratch_est);

        let mut cut_pairs = BTreeSet::new();
        let mut pair_index = BTreeMap::new();
        let mut motion_pairs_to_estimate = Vec::new();
        for &(a, b) in &unique_pairs {
            let is_cut = scene_cut_threshold
                .is_some_and(|threshold| luma_change_rgb(&local_rgb[a], &local_rgb[b]) > threshold);
            if is_cut {
                cut_pairs.insert((a, b));
            } else {
                let index = motion_pairs_to_estimate.len();
                motion_pairs_to_estimate.push((a, b));
                pair_index.insert((a, b), index);
            }
        }

        let motion_pairs: Vec<MotionPair> = if !motion_pairs_to_estimate.is_empty() {
            let motion_t0 = Instant::now();
            let mut dir_tasks = Vec::with_capacity(motion_pairs_to_estimate.len() * 2);
            for (p_idx, &(a, b)) in motion_pairs_to_estimate.iter().enumerate() {
                dir_tasks.push((p_idx, a, b));
                dir_tasks.push((p_idx, b, a));
            }
            let (flows_res, _) = parallel_map(topology, "time_remap_motion_rgb", &dir_tasks, |&(_, a, b)| {
                let conv_fn = |buf: &[f64], w: u32, h: u32, kernel: &[f32; 9]| {
                    hw_conv3x3(accel_plan, telemetry, buf, w, h, kernel)
                };
                let conv: Option<Conv3x3Op<'_>> = if accel_plan.scheduled_devices.is_empty() {
                    None
                } else {
                    Some(&conv_fn)
                };
                estimate_motion_with_conv(&local_rgb[a], &local_rgb[b], motion, conv)
            });
            let mut flows = Vec::with_capacity(flows_res.len());
            for f in flows_res {
                flows.push(f.map_err(|e| e.to_string())?);
            }
            let pair_ids: Vec<usize> = (0..motion_pairs_to_estimate.len()).collect();
            let (occlusions, _) = parallel_map(topology, "time_remap_occ_rgb", &pair_ids, |&p_idx| {
                occlusion_from_flows(&flows[p_idx * 2], &flows[p_idx * 2 + 1])
            });
            let mut flow_iter = flows.into_iter();
            let mut pairs_out = Vec::with_capacity(motion_pairs_to_estimate.len());
            for occ in occlusions {
                let forward = flow_iter.next().expect("forward flow");
                let backward = flow_iter.next().expect("backward flow");
                pairs_out.push(MotionPair {
                    forward,
                    backward,
                    occlusion: occ,
                });
            }
            let pair_compute_b = pixels.saturating_mul(8 * 8 + 2);
            telemetry.motion_compute_bytes.fetch_add(
                pair_compute_b.saturating_mul(motion_pairs_to_estimate.len() as u64),
                Ordering::Relaxed,
            );
            telemetry
                .motion_dispatches
                .fetch_add(dir_tasks.len() as u64, Ordering::Relaxed);
            telemetry
                .motion_us
                .fetch_add(motion_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            pairs_out
        } else {
            Vec::new()
        };

        let synth_t0 = Instant::now();
        let (rendered, _) = parallel_map(topology, "time_remap_synth_rgb", &remapped, |sample| {
            let a = sample.source_frame as usize;
            let b = sample.next_source_frame as usize;
            if a == b || sample.fraction == 0.0 {
                return Ok(local_rgb[a].clone());
            }
            match method {
                Interpolation::Blend => blend(&local_rgb[a], &local_rgb[b], sample.fraction),
                Interpolation::Motion => {
                    if cut_pairs.contains(&(a, b)) {
                        return Ok(if sample.fraction < 0.5 {
                            local_rgb[a].clone()
                        } else {
                            local_rgb[b].clone()
                        });
                    }
                    let p_idx = pair_index[&(a, b)];
                    synthesize(&local_rgb[a], &local_rgb[b], sample.fraction, &motion_pairs[p_idx])
                }
            }
        });
        let mut out = Vec::with_capacity(chunk.len());
        let mut out_bytes = 0u64;
        for pic in rendered {
            let pic = pic.map_err(|e| e.to_string())?;
            out_bytes = out_bytes.saturating_add(rgb16_picture_bytes(&pic));
            out.push(pic);
        }
        telemetry
            .synthesis_us
            .fetch_add(synth_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        telemetry
            .render_dispatches
            .fetch_add(out.len() as u64, Ordering::Relaxed);
        telemetry
            .working_set
            .observe_peak_with_extra(reader.cache_resident_bytes().saturating_add(out_bytes));
        telemetry
            .video_render_bytes
            .fetch_add(local_bytes.saturating_add(out_bytes), Ordering::Relaxed);
        Ok(RenderedChunk::Rgb16(out))
    }
}

fn rendered_to_yuv_frame(
    chunk: &RenderedChunk,
    i: usize,
    bd: u8,
    ch: ChromaSubsampling,
    color: ColorMetadata,
) -> YuvPicture {
    match chunk {
        RenderedChunk::Yuv(v) => {
            let p = &v[i];
            if p.bit_depth() == bd && p.chroma() == ch {
                p.clone()
            } else {
                p.convert(bd, ch)
            }
        }
        RenderedChunk::Rgb16(v) => YuvPicture::from_picture(&v[i], bd, ch, color),
    }
}

fn rendered_to_yuv420p8_frame(
    chunk: &RenderedChunk,
    i: usize,
    color: ColorMetadata,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    match chunk {
        RenderedChunk::Yuv(v) => v[i].to_yuv420p8(),
        RenderedChunk::Rgb16(v) => {
            YuvPicture::from_picture(&v[i], 8, ChromaSubsampling::Yuv420, color).to_yuv420p8()
        }
    }
}

fn rendered_to_rgb16_frame(chunk: &RenderedChunk, i: usize) -> Picture {
    match chunk {
        RenderedChunk::Rgb16(v) => v[i].clone(),
        RenderedChunk::Yuv(v) => v[i].to_picture16(),
    }
}

fn pack_bgra32_avi_frame(pic: &Picture, width: usize, height: usize) -> Vec<u8> {
    let stride = (width * 4 + 3) & !3;
    let mut buf = vec![0u8; stride * height];
    for y in 0..height {
        for x in 0..width {
            let rgb = pic.rgb_at(x, y);
            let a = pic.alpha_at(x as u32, y as u32).unwrap_or(65535);
            let at = y * stride + x * 4;
            buf[at] = ((u32::from(rgb[2]) * 255 + 32768) / 65535) as u8;
            buf[at + 1] = ((u32::from(rgb[1]) * 255 + 32768) / 65535) as u8;
            buf[at + 2] = ((u32::from(rgb[0]) * 255 + 32768) / 65535) as u8;
            buf[at + 3] = ((u32::from(a) * 255 + 32768) / 65535) as u8;
        }
    }
    buf
}

#[allow(clippy::too_many_arguments)]
fn run_streaming_two_pass_pass1(
    reader: &mut PrecisionVideoReader,
    timeline: &Timeline,
    chunk_frames: usize,
    use_yuv_space: bool,
    video_codec: VideoCodecChoice,
    out_bit_depth: u8,
    out_chroma: ChromaSubsampling,
    color: ColorMetadata,
    out_fps: (u32, u32),
    fps_rounded: u32,
    width: usize,
    height: usize,
    options: &Options,
    motion: MotionSettings,
    topology: &ComputeTopology,
    accel_plan: &AccelRoutePlan,
    telemetry: &RemapExecTelemetry,
) -> Result<Vec<(u8, f64)>, String> {
    enum Pass1Encoder {
        H264(RealH264Encoder),
        Hevc(HevcPrecisionIntraEncoder),
        Vp8(Vp8Encoder),
    }
    let target_kbps = options.bitrate_kbps.unwrap_or(8_000);
    let (mut p1_enc, qp_min, qp_max) = match video_codec {
        VideoCodecChoice::H264 | VideoCodecChoice::H264Intra => {
            let mut cfg = build_h264_config(
                width,
                height,
                fps_rounded,
                video_codec,
                RateControlChoice::Vbr1Pass,
                options,
                color,
            );
            // Pass 1 analyzes complexity cleanly without strict abort so Pass 2
            // owns the exact ceiling enforcement against the planned curve.
            cfg.max_bitrate_kbps = None;
            let qmin = cfg.qp_min;
            let qmax = cfg.qp_max;
            let mut enc = RealH264Encoder::with_config(cfg);
            enc.set_frame_rate(out_fps.0, out_fps.1);
            (Pass1Encoder::H264(enc), qmin, qmax)
        }
        VideoCodecChoice::HevcIntra => {
            let enc = HevcPrecisionIntraEncoder::with_rate_control(
                width,
                height,
                out_fps,
                out_bit_depth,
                out_chroma,
                color,
                target_kbps,
                None,
                RateControlMode::Vbr,
            )?;
            (Pass1Encoder::Hevc(enc), 0u8, 51u8)
        }
        VideoCodecChoice::Vp8 => {
            let mut enc = Vp8Encoder::with_rate_control(
                width,
                height,
                fps_rounded,
                target_kbps,
                None,
                RateControlMode::Vbr,
            );
            enc.set_frame_rate(out_fps.0, out_fps.1);
            (Pass1Encoder::Vp8(enc), 0u8, 51u8)
        }
        _ => return Ok(Vec::new()),
    };

    let samples = &timeline.samples;
    let mut stats = Vec::with_capacity(samples.len());
    let mut prev_luma8: Option<Vec<u8>> = None;
    let mut frame_idx = 0usize;

    for chunk in samples.chunks(chunk_frames) {
        let rendered = render_chunk(
            reader,
            chunk,
            use_yuv_space,
            out_bit_depth,
            out_chroma,
            color,
            options.method,
            options.scene_cut_threshold,
            motion,
            topology,
            accel_plan,
            telemetry,
        )?;
        for i in 0..chunk.len() {
            let t_enc = Instant::now();
            let (p1_bits, p1_qp, luma8, enc_in_b, enc_out_b) = match &mut p1_enc {
                Pass1Encoder::H264(enc) => {
                    let (y, u, v) = rendered_to_yuv420p8_frame(&rendered, i, color);
                    let in_b = (y.len() + u.len() + v.len()) as u64;
                    let pts = timeline.start_ns(frame_idx) / 1_000;
                    let force_key = frame_idx == 0 || video_codec == VideoCodecChoice::H264Intra;
                    let (coded, _) = enc.encode_yuv420p(topology, &y, &u, &v, pts, force_key);
                    let out_b = coded.avcc_sample.len() as u64;
                    ((out_b as f64) * 8.0, coded.qp_used, y, in_b, out_b)
                }
                Pass1Encoder::Hevc(enc) => {
                    let yuv = rendered_to_yuv_frame(&rendered, i, out_bit_depth, out_chroma, color);
                    let in_b = yuv_picture_bytes(&yuv);
                    let (sample, qp_used) = enc.encode_idr_hvcc_rc(&yuv)?;
                    let out_b = sample.len() as u64;
                    let shift = out_bit_depth.saturating_sub(8);
                    let y8: Vec<u8> = yuv.y().iter().map(|&v| (v >> shift) as u8).collect();
                    ((out_b as f64) * 8.0, qp_used, y8, in_b, out_b)
                }
                Pass1Encoder::Vp8(enc) => {
                    let (y, u, v) = rendered_to_yuv420p8_frame(&rendered, i, color);
                    let in_b = (y.len() + u.len() + v.len()) as u64;
                    let sample = enc.encode_keyframe(&y, &u, &v);
                    let out_b = sample.len() as u64;
                    ((out_b as f64) * 8.0, enc.last_qp(), y, in_b, out_b)
                }
            };
            telemetry.record_codec_work(enc_in_b, enc_out_b, t_enc.elapsed().as_micros() as u64);
            let complexity = estimate_yuv420p_frame_complexity(
                &luma8,
                prev_luma8.as_deref(),
                width,
                height,
            );
            prev_luma8 = Some(luma8);
            stats.push(TwoPassFrameStat {
                p1_bits,
                complexity,
                p1_qp,
            });
            frame_idx += 1;
        }
    }

    Ok(plan_two_pass_schedule(
        &stats,
        target_kbps,
        options.max_bitrate_kbps,
        out_fps,
        qp_min,
        qp_max,
    ))
}

/// Full end-to-end streaming video time-remap execution supporting
/// multi-container export, full rate control (VBR 1-pass/2-pass with target
/// and max bitrate, CBR, CQP, CRF, bit-exact lossless), CFR frame-rate
/// conversion, precision 8/10/12/16-bit & 4:2:0/4:2:2/4:4:4 & Alpha & HDR
/// preservation, pitch-preserving audio + sample-accurate resync, R16
/// pre-decode memory budgets, and R20 accelerator routing & receipts.
pub(super) fn execute_video(x: &Value) -> Result<Value, String> {
    let start = Instant::now();
    let fields = x.as_object().ok_or("Expected a JSON object")?;
    let source = field(x, "source")?;
    refuse_parent_dir_segments(source, "source")?;
    let output = field(x, "output")?;
    validate_new_output_path(output, &[source])?;
    let options = Options::parse(fields)?;
    let output_path = Path::new(output);
    let container = resolve_video_container(&options, output_path)?;

    // 1. Header-only probe BEFORE decoding any pixel or audio sample (R16).
    let mut header = footage::probe_precision_header(Path::new(source))?;
    if header.frame_count == 0 || header.width == 0 || header.height == 0 {
        return Err("Time remap requires video".into());
    }
    if header.fps.0 == 0 || header.fps.1 == 0 {
        return Err("Invalid frame rate".into());
    }

    let DeliveryPlan { video_codec, out_bit_depth, out_chroma, out_alpha, audio_codec, effective_rc } = resolve_video_codec(
        &options,
        container,
        header.bit_depth,
        header.chroma,
        header.has_alpha,
        header.color,
    )?;

    let mut topology = resolve_topology(options.accelerator);
    let is_yolo = topology.memory.policy == MemoryPolicy::Yolo;
    let ceiling = u128::from(topology.memory.resident_ceiling_bytes);
    let timeline_limit = (!is_yolo).then_some(topology.memory.resident_ceiling_bytes);
    let mut timeline = Timeline::build(&header, &options, container, timeline_limit)?;
    let mut count = timeline.samples.len();
    let width = u32::try_from(header.width).map_err(|_| "Picture width overflow")?;
    let height = u32::try_from(header.height).map_err(|_| "Picture height overflow")?;
    let pixels = header
        .width
        .checked_mul(header.height)
        .filter(|&n| n > 0)
        .ok_or("Invalid source dimensions")?;
    if matches!(
        video_codec,
        VideoCodecChoice::H264 | VideoCodecChoice::H264Intra | VideoCodecChoice::Vp8
    ) && (header.width < 16 || header.height < 16 || header.width % 2 != 0 || header.height % 2 != 0)
    {
        return Err("H.264/VP8 requires even picture dimensions of at least 16 pixels".into());
    }

    let use_yuv_space = header.is_native_yuv && !out_alpha;
    let frame_bytes: u128 = if use_yuv_space {
        let (sw, sh) = match out_chroma {
            ChromaSubsampling::Yuv420 => (2u128, 2u128),
            ChromaSubsampling::Yuv422 => (2u128, 1u128),
            ChromaSubsampling::Yuv444 => (1u128, 1u128),
        };
        (pixels as u128) * (2 + 4 / (sw * sh))
    } else {
        (pixels as u128) * 8
    };
    let mut sample_table_bytes = timeline.table_bytes();
    let encoder_state_bytes = (pixels as u128) * 6;
    let has_motion =
        options.method == Interpolation::Motion && timeline.samples.iter().any(|s| s.fraction > 0.0);
    let motion_per_worker: u128 = if has_motion {
        (pixels as u128) * 128
    } else {
        0
    };
    let dur_scale = timeline.layout.output_duration() / timeline.source_duration;
    let sync_shift_scale = if options.audio_resync != AudioResyncMode::None
        && options.audio_sync_offset_ms > 0
        && timeline.source_duration > 0.0
    {
        (options.audio_sync_offset_ms as f64 / 1000.0) / timeline.source_duration
    } else {
        0.0
    };
    let est_retimed_audio_per_track: Vec<u128> = if !header.audio_track_estimated_bytes.is_empty() {
        header
            .audio_track_estimated_bytes
            .iter()
            .map(|&b| ((b as f64) * dur_scale).ceil() as u128)
            .collect()
    } else if header.audio_tracks > 0 && header.estimated_audio_bytes > 0 {
        let per = ((header.estimated_audio_bytes as f64 / header.audio_tracks as f64) * dur_scale)
            .ceil() as u128;
        vec![per; header.audio_tracks]
    } else {
        Vec::new()
    };
    let est_sync_extra_per_track: Vec<u128> = if sync_shift_scale > 0.0 {
        if !header.audio_track_estimated_bytes.is_empty() {
            header
                .audio_track_estimated_bytes
                .iter()
                .map(|&b| ((b as f64) * sync_shift_scale).ceil() as u128)
                .collect()
        } else if header.audio_tracks > 0 && header.estimated_audio_bytes > 0 {
            let per = ((header.estimated_audio_bytes as f64 / header.audio_tracks as f64)
                * sync_shift_scale)
                .ceil() as u128;
            vec![per; header.audio_tracks]
        } else {
            Vec::new()
        }
    } else {
        vec![0u128; est_retimed_audio_per_track.len()]
    };
    let total_resident_audio_est: u128 = est_retimed_audio_per_track
        .iter()
        .zip(est_sync_extra_per_track.iter())
        .map(|(&out_b, &extra_b)| out_b.saturating_add(extra_b))
        .sum();
    let mut in_memory_audio_build_peak = 0u128;
    let mut max_single_track_spool_phase = 0u128;
    let mut running_prev_tracks = 0u128;
    for (t_idx, (&in_b, &out_b)) in header
        .audio_track_estimated_bytes
        .iter()
        .zip(est_retimed_audio_per_track.iter())
        .enumerate()
    {
        let in_u = u128::from(in_b);
        let decode_peak_u = u128::from(
            header
                .audio_track_decode_peak_bytes
                .get(t_idx)
                .copied()
                .unwrap_or(in_b)
                .max(in_b),
        );
        let single_track_stretch = if options.audio_mode == AudioStretchMode::Resample {
            in_u.saturating_add(out_b)
        } else {
            // Stereo-conservative 1-channel f64 scratch: (in_frames + out_frames) * 8 <= in_u + out_b.
            let scratch_1ch = in_u.saturating_add(out_b);
            in_u.saturating_add(out_b).saturating_add(scratch_1ch)
        };
        let single_track_in_mem = single_track_stretch.max(decode_peak_u);
        let single_track_spool = if options.audio_mode == AudioStretchMode::Resample {
            // Streaming chunked resample writes directly to disk with ~32 KiB working chunk.
            in_u.saturating_add(64 * 1024).max(decode_peak_u)
        } else {
            single_track_in_mem
        };
        in_memory_audio_build_peak =
            in_memory_audio_build_peak.max(running_prev_tracks.saturating_add(single_track_in_mem));
        max_single_track_spool_phase = max_single_track_spool_phase.max(single_track_spool);
        running_prev_tracks = running_prev_tracks.saturating_add(out_b);
    }
    if sync_shift_scale > 0.0 {
        let mut shifted_so_far = running_prev_tracks;
        for (&out_b, &extra_b) in est_retimed_audio_per_track
            .iter()
            .zip(est_sync_extra_per_track.iter())
        {
            // During positive sync shift, both the unshifted track and its
            // newly allocated shifted copy coexist transiently in RAM.
            let transient_peak = shifted_so_far
                .saturating_add(out_b)
                .saturating_add(extra_b);
            in_memory_audio_build_peak = in_memory_audio_build_peak.max(transient_peak);
            shifted_so_far = shifted_so_far.saturating_add(extra_b);
        }
    }

    // 2. Pre-decode R16 budget check, audio residency decision, & chunk sizing.
    //    YOLO lifts all software chunk, thread, and memory budget caps (R16).
    let mut spool_audio_to_disk = false;
    let (mut chunk_frames, reader_cache_frames, mut planned_working_set_bytes, residency_label) =
        if is_yolo {
            // YOLO mode: zero artificial chunk/thread/memory cap.
            topology.default_workers = disc_library::memory_budget::host_cpu_cores();
            let yolo_chunk = count.max(1);
            let yolo_cache = header.frame_count.max(2);
            let planned = frame_bytes
                .saturating_mul((yolo_cache + yolo_chunk) as u128)
                .saturating_add(encoder_state_bytes)
                .saturating_add(sample_table_bytes)
                .saturating_add(total_resident_audio_est)
                .saturating_add(motion_per_worker.saturating_mul(topology.default_workers as u128))
                .min(u128::from(u64::MAX)) as u64;
            let label = if header.supports_streaming {
                "yolo-unbounded"
            } else {
                "yolo-resident"
            };
            (yolo_chunk, yolo_cache, planned, label)
        } else if header.supports_streaming {
            let min_video_working = frame_bytes
                .saturating_mul(5)
                .saturating_add(motion_per_worker)
                .saturating_add(encoder_state_bytes)
                .saturating_add(sample_table_bytes);
            if min_video_working > ceiling {
                return Err(format!(
                    "Retimed video exceeds the current memory budget ({min_video_working} bytes required for minimum streaming window, ceiling {ceiling} bytes)"
                ));
            }
            // Check whether resident audio fits alongside the video streaming window
            // AND whether building all tracks in memory stays inside `ceiling`.
            // If not, verify sequential per-track audio processing fits inside `ceiling`
            // and spool retimed audio to disk so audio NEVER overlaps video uncounted.
            let audio_resident_for_video = if total_resident_audio_est > 0
                && (min_video_working.saturating_add(total_resident_audio_est) > ceiling
                    || in_memory_audio_build_peak.saturating_add(sample_table_bytes) > ceiling)
            {
                if max_single_track_spool_phase.saturating_add(sample_table_bytes) > ceiling {
                    return Err(format!(
                        "Retimed audio track exceeds the current memory budget ({} bytes required, ceiling {ceiling} bytes)",
                        max_single_track_spool_phase.saturating_add(sample_table_bytes)
                    ));
                }
                spool_audio_to_disk = true;
                0u128
            } else {
                total_resident_audio_est
            };
            // Size streaming chunk directly from remaining R16 budget headroom,
            // accounting for reader LRU cache + chunk local source slice + rendered output
            // (no artificial fixed 16-frame ceiling when budget allows larger chunks).
            let avail_for_frames = ceiling
                .saturating_sub(encoder_state_bytes)
                .saturating_sub(sample_table_bytes)
                .saturating_sub(audio_resident_for_video)
                .saturating_sub(motion_per_worker);
            let max_by_mem = if frame_bytes > 0 {
                ((avail_for_frames / frame_bytes).saturating_sub(4) / 3).max(1) as usize
            } else {
                count.max(1)
            };
            let max_chunk_by_clip = count.max(1).min(max_by_mem.max(1));
            let mut chosen_chunk = 1usize;
            let mut chosen_workers = 1usize;
            for cand_chunk in (1..=max_chunk_by_clip).rev() {
                let cache_slots = (cand_chunk + 2).min(header.frame_count).max(2) as u128;
                let base_bytes = frame_bytes
                    .saturating_mul(cache_slots.saturating_mul(2).saturating_add(cand_chunk as u128))
                    .saturating_add(encoder_state_bytes)
                    .saturating_add(sample_table_bytes)
                    .saturating_add(audio_resident_for_video);
                if base_bytes > ceiling {
                    continue;
                }
                let avail_motion = ceiling - base_bytes;
                if motion_per_worker == 0 {
                    chosen_chunk = cand_chunk;
                    chosen_workers = topology.default_workers.max(1);
                    break;
                }
                let w = (avail_motion / motion_per_worker) as usize;
                if w >= 1 {
                    chosen_chunk = cand_chunk;
                    chosen_workers = topology.default_workers.min(w).max(1);
                    break;
                }
            }
            let cache_slots = (chosen_chunk + 2).min(header.frame_count).max(2);
            let video_phase_bytes = frame_bytes
                .saturating_mul((cache_slots * 2 + chosen_chunk) as u128)
                .saturating_add(encoder_state_bytes)
                .saturating_add(sample_table_bytes)
                .saturating_add(audio_resident_for_video)
                .saturating_add(motion_per_worker.saturating_mul(chosen_workers as u128));
            if video_phase_bytes > ceiling {
                return Err(format!(
                    "Retimed video and audio exceed the current memory budget ({video_phase_bytes} bytes required, ceiling {ceiling} bytes)"
                ));
            }
            topology.default_workers = chosen_workers;
            let planned = video_phase_bytes
                .max(if spool_audio_to_disk {
                    max_single_track_spool_phase.saturating_add(sample_table_bytes)
                } else {
                    in_memory_audio_build_peak.saturating_add(sample_table_bytes)
                })
                .min(u128::from(u64::MAX)) as u64;
            (chosen_chunk, cache_slots, planned, "chunked-streaming")
        } else {
            // Non-indexed legacy container: verify full decoded clip + resident audio
            // fits R16 ceiling BEFORE decoding.
            let avail_chunk = if frame_bytes > 0 {
                let rem = ceiling
                    .saturating_sub(frame_bytes.saturating_mul(header.frame_count as u128))
                    .saturating_sub(encoder_state_bytes)
                    .saturating_sub(sample_table_bytes)
                    .saturating_sub(total_resident_audio_est)
                    .saturating_sub(motion_per_worker);
                (rem / frame_bytes).max(1) as usize
            } else {
                count.max(1)
            };
            let chunk_c = count.max(1).min(avail_chunk.max(1));
            let resident = frame_bytes
                .saturating_mul(header.frame_count as u128 + chunk_c as u128)
                .saturating_add(encoder_state_bytes)
                .saturating_add(sample_table_bytes)
                .saturating_add(total_resident_audio_est);
            if resident + motion_per_worker > ceiling {
                return Err(format!(
                    "Retimed video exceeds the current memory budget ({} bytes required, ceiling {ceiling} bytes)",
                    resident + motion_per_worker
                ));
            }
            if motion_per_worker > 0 {
                let w = ((ceiling - resident) / motion_per_worker) as usize;
                if w == 0 {
                    return Err("Motion estimation exceeds the current memory budget".into());
                }
                topology.default_workers = topology.default_workers.min(w).max(1);
            }
            let planned = resident
                .saturating_add(motion_per_worker.saturating_mul(topology.default_workers as u128))
                .max(in_memory_audio_build_peak.saturating_add(sample_table_bytes))
                .min(u128::from(u64::MAX)) as u64;
            (chunk_c, header.frame_count.max(2), planned, "bounded-resident")
        };

    // 3. Open bounded streaming reader and resolve R20 OS-native / self-owned accelerator route.
    let mut reader = PrecisionVideoReader::open(Path::new(source), reader_cache_frames)?;
    if !header.supports_streaming
        && (reader.header().frame_count != header.frame_count || reader.header().fps != header.fps
            || reader.header().presentation_ns() != header.presentation_ns())
    {
        header = reader.header().clone();
        timeline = Timeline::build(&header, &options, container, timeline_limit)?;
        count = timeline.samples.len();
        sample_table_bytes = timeline.table_bytes();
        if is_yolo {
            chunk_frames = count.max(1);
        } else {
            let actual_audio_est = u128::from(header.estimated_audio_bytes);
            let actual_sample_table = sample_table_bytes;
            let avail_chunk = if frame_bytes > 0 {
                let rem = ceiling
                    .saturating_sub(frame_bytes.saturating_mul(header.frame_count as u128))
                    .saturating_sub(encoder_state_bytes)
                    .saturating_sub(actual_sample_table)
                    .saturating_sub(actual_audio_est)
                    .saturating_sub(motion_per_worker);
                (rem / frame_bytes).max(1) as usize
            } else {
                count.max(1)
            };
            chunk_frames = count.max(1).min(avail_chunk.max(1));
            let actual_resident = frame_bytes
                .saturating_mul(header.frame_count as u128 + chunk_frames as u128)
                .saturating_add(encoder_state_bytes)
                .saturating_add(actual_sample_table)
                .saturating_add(actual_audio_est);
            if actual_resident + motion_per_worker > ceiling {
                return Err(format!(
                    "Retimed video exceeds the current memory budget ({} bytes required, ceiling {ceiling} bytes)",
                    actual_resident + motion_per_worker
                ));
            }
            planned_working_set_bytes = actual_resident
                .saturating_add(motion_per_worker.saturating_mul(topology.default_workers as u128))
                .max(in_memory_audio_build_peak.saturating_add(actual_sample_table))
                .min(u128::from(u64::MAX)) as u64;
        }
    }
    // An explicit worker count is honoured per R16: the policy ceiling
    // applies and YOLO stays uncapped. The memory bound the planner chose
    // above still wins, because that ceiling is physical.
    if options.requested_workers > 0 {
        let honored = topology.resolve_workers(options.requested_workers, usize::MAX);
        topology.default_workers = if is_yolo {
            honored
        } else {
            honored.min(topology.default_workers.max(1))
        };
    }
    let samples = &timeline.samples;
    let layout = &timeline.layout;
    let out_fps = timeline.rate;
    let mut motion = MotionSettings::for_picture(width, height);
    motion.refinements = options.refinements.unwrap_or(motion.refinements);
    motion.search_radius = options.search_radius.unwrap_or(motion.search_radius);
    motion.window_radius = options.window_radius.unwrap_or(motion.window_radius);

    let accel_plan = resolve_hw_compute(options.accelerator);
    let telemetry = RemapExecTelemetry::new();
    let _sample_table_lease = telemetry
        .working_set
        .lease(sample_table_bytes.min(u128::from(u64::MAX)) as u64);

    // 4. Retime audio tracks sequentially within R16 budget and apply resync.
    //    When `spool_audio_to_disk` is active, each retimed track is written to
    //    an auto-cleaned disk spool and dropped from RAM BEFORE Pass 1 & video
    //    encoding so resident audio never overlaps the video working set uncounted.
    let audio_stage_t0 = Instant::now();
    let sample_table_u64 = sample_table_bytes.min(u128::from(u64::MAX)) as u64;
    let track_budget_opt = if is_yolo {
        None
    } else {
        Some(topology.memory.resident_ceiling_bytes.saturating_sub(sample_table_u64))
    };
    let audio_max_workers = if is_yolo {
        disc_library::memory_budget::host_cpu_cores().max(1)
    } else {
        topology.default_workers.max(1)
    };
    let mut audio_retime_stats = AudioRetimeStats::default();
    let audio_store = if header.audio_tracks == 0 {
        RetimedAudioStore::Memory(Vec::new())
    } else if spool_audio_to_disk {
        let mut spooled = Vec::with_capacity(header.audio_tracks);
        let mut sync_ms_resolved: Option<i64> = None;
        for t_idx in 0..header.audio_tracks {
            let pre_decode_peak = header
                .audio_track_decode_peak_bytes
                .get(t_idx)
                .copied()
                .unwrap_or(0);
            if let Some(limit) = track_budget_opt {
                if pre_decode_peak > limit {
                    return Err(format!(
                        "Audio track {t_idx} decode peak exceeds the current memory budget ({pre_decode_peak} bytes, ceiling {limit} bytes)"
                    ));
                }
            }
            let (raw_track, measured_decode_peak) =
                reader.read_audio_track(t_idx, track_budget_opt)?;
            let in_bytes = (raw_track.samples.len() * size_of::<f32>()) as u64;
            telemetry
                .working_set
                .observe_peak_with_extra(measured_decode_peak.max(in_bytes));
            let raw_lease = telemetry.working_set.lease(in_bytes);
            if options.audio_mode == AudioStretchMode::Resample && options.sync_reference.is_none()
            {
                let effective_sync = match sync_ms_resolved {
                    Some(ms) => ms,
                    None => {
                        let ms = compute_resync_offset_ms_from_preview(
                            &options,
                            None,
                            track_budget_opt,
                        )?;
                        sync_ms_resolved = Some(ms);
                        ms
                    }
                };
                let chunk_lease = telemetry.working_set.lease(64 * 1024);
                let (spool, out_bytes, track_stats) = SpooledAudioTrack::create_streaming_resample(
                    &raw_track,
                    layout,
                    effective_sync,
                    audio_max_workers,
                )?;
                audio_retime_stats.merge(track_stats);
                drop(chunk_lease);
                drop(raw_track);
                drop(raw_lease);
                telemetry
                    .audio_compute_bytes
                    .fetch_add(in_bytes.saturating_add(out_bytes), Ordering::Relaxed);
                spooled.push(spool);
            } else {
                let (retimed, track_stats) = soundtrack_with_budget(
                    raw_track,
                    layout,
                    options.audio_mode,
                    options.accelerator,
                    track_budget_opt,
                )?;
                audio_retime_stats.merge(track_stats);
                drop(raw_lease);
                let out_bytes = (retimed.samples.len() * size_of::<f32>()) as u64;
                let retimed_lease = telemetry.working_set.lease(out_bytes);
                telemetry
                    .audio_compute_bytes
                    .fetch_add(in_bytes.saturating_add(out_bytes), Ordering::Relaxed);
                let effective_sync = match sync_ms_resolved {
                    Some(ms) => ms,
                    None => {
                        let preview = downsample_mono_2khz(&retimed)?;
                        let ms = compute_resync_offset_ms_from_preview(
                            &options,
                            Some(&preview),
                            track_budget_opt.map(|b| b.saturating_sub(out_bytes)),
                        )?;
                        sync_ms_resolved = Some(ms);
                        ms
                    }
                };
                let spool = SpooledAudioTrack::create_from_samples(&retimed, effective_sync)?;
                drop(retimed);
                drop(retimed_lease);
                spooled.push(spool);
            }
        }
        RetimedAudioStore::DiskSpool(spooled)
    } else {
        let mut tracks = Vec::with_capacity(header.audio_tracks);
        let mut cumulative_audio_bytes = 0u64;
        for t_idx in 0..header.audio_tracks {
            let rem_budget = track_budget_opt.map(|c| c.saturating_sub(cumulative_audio_bytes));
            let pre_decode_peak = header
                .audio_track_decode_peak_bytes
                .get(t_idx)
                .copied()
                .unwrap_or(0);
            if let Some(limit) = rem_budget {
                if pre_decode_peak > limit {
                    return Err(format!(
                        "Audio track {t_idx} decode peak exceeds remaining memory budget ({pre_decode_peak} bytes, remaining {limit} bytes)"
                    ));
                }
            }
            let (raw_track, measured_decode_peak) = reader.read_audio_track(t_idx, rem_budget)?;
            let in_bytes = (raw_track.samples.len() * size_of::<f32>()) as u64;
            telemetry
                .working_set
                .observe_peak_with_extra(measured_decode_peak.max(in_bytes));
            let raw_lease = telemetry.working_set.lease(in_bytes);
            let (retimed, track_stats) = soundtrack_with_budget(
                raw_track,
                layout,
                options.audio_mode,
                options.accelerator,
                rem_budget,
            )?;
            audio_retime_stats.merge(track_stats);
            drop(raw_lease);
            let out_bytes = (retimed.samples.len() * size_of::<f32>()) as u64;
            cumulative_audio_bytes = cumulative_audio_bytes.saturating_add(out_bytes);
            if !is_yolo && u128::from(cumulative_audio_bytes) > ceiling {
                return Err(format!(
                    "Multi-track retimed audio exceeds the current memory budget ({cumulative_audio_bytes} bytes required, ceiling {ceiling} bytes)"
                ));
            }
            telemetry.working_set.alloc(out_bytes);
            telemetry
                .audio_compute_bytes
                .fetch_add(in_bytes.saturating_add(out_bytes), Ordering::Relaxed);
            tracks.push(retimed);
        }
        let effective_sync_ms = compute_resync_offset_ms(
            &options,
            &tracks,
            track_budget_opt.map(|b| b.saturating_sub(cumulative_audio_bytes)),
        )?;
        if effective_sync_ms != 0 {
            let prev_bytes = cumulative_audio_bytes;
            let mut shift_peak_bytes = u128::from(cumulative_audio_bytes);
            let mut shifted_total_bytes = u128::from(cumulative_audio_bytes);
            if effective_sync_ms > 0 {
                for track in &tracks {
                    let old_b = (track.samples.len() as u128)
                        .checked_mul(size_of::<f32>() as u128)
                        .ok_or("Audio track byte size overflow")?;
                    let extra_b = sync_shift_extra_bytes(
                        effective_sync_ms,
                        track.sample_rate,
                        track.channels,
                    )?;
                    let new_b = old_b
                        .checked_add(extra_b)
                        .ok_or("Audio sync shifted byte size overflow")?;
                    shift_peak_bytes = shift_peak_bytes.max(
                        shifted_total_bytes
                            .checked_add(new_b)
                            .ok_or("Audio sync peak byte size overflow")?,
                    );
                    shifted_total_bytes = shifted_total_bytes
                        .checked_add(extra_b)
                        .ok_or("Audio sync total byte size overflow")?;
                }
            }
            if !is_yolo && track_budget_opt.is_some_and(|b| shift_peak_bytes > u128::from(b)) {
                if header.supports_streaming {
                    let mut spooled = Vec::with_capacity(tracks.len());
                    for track in tracks {
                        let spool =
                            SpooledAudioTrack::create_from_samples(&track, effective_sync_ms)?;
                        spooled.push(spool);
                    }
                    telemetry.working_set.free(prev_bytes);
                    RetimedAudioStore::DiskSpool(spooled)
                } else {
                    return Err(format!(
                        "Audio sync shift exceeds the current memory budget ({shift_peak_bytes} bytes required, ceiling {ceiling} bytes)"
                    ));
                }
            } else {
                let mut shifted_tracks = Vec::with_capacity(tracks.len());
                let mut running_bytes = u128::from(cumulative_audio_bytes);
                for track in tracks {
                    let old_b = (track.samples.len() as u128)
                        .checked_mul(size_of::<f32>() as u128)
                        .ok_or("Audio track byte size overflow")?;
                    let other_bytes = running_bytes.saturating_sub(old_b);
                    let per_track_budget = track_budget_opt.map(|b| {
                        u128::from(b)
                            .saturating_sub(other_bytes)
                            .min(u128::from(u64::MAX)) as u64
                    });
                    let shifted =
                        apply_audio_sync_shift(track, effective_sync_ms, per_track_budget)?;
                    let new_b = (shifted.samples.len() as u128)
                        .checked_mul(size_of::<f32>() as u128)
                        .ok_or("Audio sync shifted byte size overflow")?;
                    running_bytes = other_bytes.saturating_add(new_b);
                    shifted_tracks.push(shifted);
                }
                let new_bytes: u64 = shifted_tracks
                    .iter()
                    .map(|s| (s.samples.len() * size_of::<f32>()) as u64)
                    .sum();
                telemetry.working_set.free(prev_bytes);
                telemetry.working_set.alloc(new_bytes);
                RetimedAudioStore::Memory(shifted_tracks)
            }
        } else {
            RetimedAudioStore::Memory(tracks)
        }
    };
    if header.audio_tracks > 0 {
        telemetry
            .audio_us
            .fetch_add(audio_stage_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    let resident_audio_bytes = audio_store.resident_bytes();
    let audio_residency_label = audio_store.residency_label();

    let video_frame_count = samples.len();
    let audio_frame_count = audio_store.max_frames();
    let audio_track_count = audio_store.len();
    let audio_metas = audio_store.metas();
    let source_bits = audio_metas.iter().filter_map(|m| m.source_pcm_bits).max();
    // A PCM source can be discovered only after reading the track. Preserve
    // every track at the highest source depth when the sink has one setting.
    let audio_codec = if options.audio_codec == AudioCodecChoice::Auto && source_bits.is_some() {
        match container {
            VideoContainer::Mov | VideoContainer::Mkv | VideoContainer::Avi | VideoContainer::Flv => AudioCodecChoice::Pcm,
            VideoContainer::Mp4 if options.audio_bit_depth == Some(16) => AudioCodecChoice::Pcm,
            VideoContainer::Mp4 => AudioCodecChoice::Alac,
            VideoContainer::HybridMp4 | VideoContainer::Fmp4 => AudioCodecChoice::Flac,
            VideoContainer::WebM | VideoContainer::Ts => {
                return Err(format!(
                    "{} cannot preserve source PCM. Explicitly choose a supported lossy audio_codec or use MOV, MKV or MP4",
                    container.key()
                ));
            }
        }
    } else {
        audio_codec
    };
    let source_bits = source_bits.unwrap_or(16);
    let audio_bit_depth = match options.audio_bit_depth {
        Some(bits) => bits,
        None if source_bits > 24 && matches!(audio_codec, AudioCodecChoice::Pcm | AudioCodecChoice::Flac | AudioCodecChoice::Alac) =>
            return Err(format!("Cannot preserve {source_bits}-bit audio. Explicitly select audio_bit_depth 24 or 16 to reduce precision")),
        None if source_bits > 16 => 24,
        None => 16,
    };
    if container == VideoContainer::Flv && audio_codec == AudioCodecChoice::Pcm && audio_bit_depth > 16 {
        return Err("FLV PCM is 16-bit. Choose another container or explicitly set audio_bit_depth to 16".into());
    }
    let fps_rounded = ((u64::from(out_fps.0) + u64::from(out_fps.1) / 2)
        / u64::from(out_fps.1.max(1)))
    .max(1) as u32;
    let target_bitrate = options.bitrate_kbps.unwrap_or(8_000);
    let audio_bitrate = options
        .audio_bitrate_kbps
        .unwrap_or_else(|| (target_bitrate / 8).clamp(96, 512));

    // 5. Optional Pass 1 for streaming two-pass VBR across H.264, HEVC, and VP8.
    let mut two_pass_ctrl = if effective_rc == RateControlChoice::Vbr2Pass
        && matches!(
            video_codec,
            VideoCodecChoice::H264
                | VideoCodecChoice::H264Intra
                | VideoCodecChoice::HevcIntra
                | VideoCodecChoice::Vp8
        )
    {
        let _p1_enc_lease = telemetry
            .working_set
            .lease(encoder_state_bytes.min(u128::from(u64::MAX)) as u64);
        let schedule = run_streaming_two_pass_pass1(
            &mut reader,
            &timeline,
            chunk_frames,
            use_yuv_space,
            video_codec,
            out_bit_depth,
            out_chroma,
            header.color,
            out_fps,
            fps_rounded,
            header.width,
            header.height,
            &options,
            motion,
            &topology,
            &accel_plan,
            &telemetry,
        )?;
        let (qmin, qmax) = match video_codec {
            VideoCodecChoice::H264 | VideoCodecChoice::H264Intra => (10u8, 51u8),
            _ => (0u8, 51u8),
        };
        Some(ClosedLoopTwoPass::new(
            schedule,
            out_fps,
            options.max_bitrate_kbps,
            qmin,
            qmax,
        ))
    } else {
        None
    };

    // 6. Stream chunk-by-chunk directly into the selected output container writer.
    let stage = OutputStage::new(output_path)?;
    let output_path = stage.media.as_path();
    let hevc_rc_mode = rate_control_mode_from_choice(effective_rc, &options);
    match container {
        VideoContainer::Mp4 | VideoContainer::Mov if audio_codec != AudioCodecChoice::Flac => {
            let brand = if container == VideoContainer::Mov {
                Mp4Brand::QuickTime
            } else {
                Mp4Brand::Isom
            };
            let mut writer = Mp4Writer::create_exclusive(
                output_path,
                width,
                height,
                fps_rounded,
                &MediaTags::default(),
                &[],
            )?;
            writer.set_brand(brand);
            let ((timescale, delta), durations) = timeline.mp4_clock()?;
            writer.set_picture_rate(timescale, delta)?;
            writer.set_color_info(
                header.color.primaries,
                header.color.transfer_characteristics,
                header.color.matrix_coefficients,
                header.color.full_range,
            );

            {
                let _enc_lease = telemetry
                    .working_set
                    .lease(encoder_state_bytes.min(u128::from(u64::MAX)) as u64);
                match video_codec {
                    VideoCodecChoice::H264 | VideoCodecChoice::H264Intra => {
                        let cfg = build_h264_config(
                            header.width,
                            header.height,
                            fps_rounded,
                            video_codec,
                            effective_rc,
                            &options,
                            header.color,
                        );
                        let mut encoder = RealH264Encoder::with_config(cfg);
                        encoder.set_frame_rate(out_fps.0, out_fps.1);
                        writer.set_video_config(encoder.avcc_record());
                        let mut idx = 0usize;
                        for chunk in samples.chunks(chunk_frames) {
                            let rendered = render_chunk(
                                &mut reader,
                                chunk,
                                use_yuv_space,
                                out_bit_depth,
                                out_chroma,
                                header.color,
                                options.method,
                                options.scene_cut_threshold,
                                motion,
                                &topology,
                                &accel_plan,
                                &telemetry,
                            )?;
                            for i in 0..chunk.len() {
                                if let Some(tp) = two_pass_ctrl.as_ref() {
                                    encoder.set_next_qp_override(tp.select_qp(idx));
                                }
                                let t_enc = Instant::now();
                                let (y, u, v) =
                                    rendered_to_yuv420p8_frame(&rendered, i, header.color);
                                let enc_in_b = (y.len() + u.len() + v.len()) as u64;
                                let pts = timeline.start_ns(idx) / 1_000;
                                let force_key =
                                    idx == 0 || video_codec == VideoCodecChoice::H264Intra;
                                let (coded, _) = encoder.encode_yuv420p_checked(
                                    &topology, &y, &u, &v, pts, force_key,
                                )?;
                                telemetry.record_codec_work(
                                    enc_in_b,
                                    coded.avcc_sample.len() as u64,
                                    t_enc.elapsed().as_micros() as u64,
                                );
                                if let Some(tp) = two_pass_ctrl.as_mut() {
                                    tp.record_frame(idx, (coded.avcc_sample.len() as u64) * 8);
                                }
                                writer.write_video_sample(&coded.avcc_sample, coded.keyframe)?;
                                idx += 1;
                            }
                        }
                    }
                    VideoCodecChoice::HevcIntra => {
                        let mut enc = HevcPrecisionIntraEncoder::with_rate_control(
                            header.width,
                            header.height,
                            out_fps,
                            out_bit_depth,
                            out_chroma,
                            header.color,
                            target_bitrate,
                            options.max_bitrate_kbps,
                            hevc_rc_mode,
                        )?;
                        writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
                        let mut idx = 0usize;
                        for chunk in samples.chunks(chunk_frames) {
                            let rendered = render_chunk(
                                &mut reader,
                                chunk,
                                use_yuv_space,
                                out_bit_depth,
                                out_chroma,
                                header.color,
                                options.method,
                                options.scene_cut_threshold,
                                motion,
                                &topology,
                                &accel_plan,
                                &telemetry,
                            )?;
                            for i in 0..chunk.len() {
                                if let Some(tp) = two_pass_ctrl.as_ref() {
                                    enc.set_next_qp_override(tp.select_qp(idx));
                                }
                                let t_enc = Instant::now();
                                let frame = rendered_to_yuv_frame(
                                    &rendered,
                                    i,
                                    out_bit_depth,
                                    out_chroma,
                                    header.color,
                                );
                                let enc_in_b = yuv_picture_bytes(&frame);
                                let (sample, _) = enc.encode_idr_hvcc_rc(&frame)?;
                                telemetry.record_codec_work(
                                    enc_in_b,
                                    sample.len() as u64,
                                    t_enc.elapsed().as_micros() as u64,
                                );
                                if let Some(tp) = two_pass_ctrl.as_mut() {
                                    tp.record_frame(idx, (sample.len() as u64) * 8);
                                }
                                writer.write_video_sample(&sample, true)?;
                                idx += 1;
                            }
                        }
                    }
                    VideoCodecChoice::V210 => {
                        writer.set_video_codec(*b"v210", [0; 4], Vec::new());
                        for chunk in samples.chunks(chunk_frames) {
                            let rendered = render_chunk(
                                &mut reader,
                                chunk,
                                use_yuv_space,
                                10,
                                ChromaSubsampling::Yuv422,
                                header.color,
                                options.method,
                                options.scene_cut_threshold,
                                motion,
                                &topology,
                                &accel_plan,
                                &telemetry,
                            )?;
                            for i in 0..chunk.len() {
                                let t_enc = Instant::now();
                                let frame = rendered_to_yuv_frame(
                                    &rendered,
                                    i,
                                    10,
                                    ChromaSubsampling::Yuv422,
                                    header.color,
                                );
                                let enc_in_b = yuv_picture_bytes(&frame);
                                let packed = pack_v210(&frame)?;
                                telemetry.record_codec_work(
                                    enc_in_b,
                                    packed.len() as u64,
                                    t_enc.elapsed().as_micros() as u64,
                                );
                                writer.write_video_sample(&packed, true)?;
                            }
                        }
                    }
                    VideoCodecChoice::Yuv16 => {
                        let fourcc = yuv16_fourcc(out_chroma);
                        writer.set_video_codec(fourcc, [0; 4], Vec::new());
                        for chunk in samples.chunks(chunk_frames) {
                            let rendered = render_chunk(
                                &mut reader,
                                chunk,
                                use_yuv_space,
                                16,
                                out_chroma,
                                header.color,
                                options.method,
                                options.scene_cut_threshold,
                                motion,
                                &topology,
                                &accel_plan,
                                &telemetry,
                            )?;
                            for i in 0..chunk.len() {
                                let t_enc = Instant::now();
                                let frame = rendered_to_yuv_frame(
                                    &rendered,
                                    i,
                                    16,
                                    out_chroma,
                                    header.color,
                                );
                                let enc_in_b = yuv_picture_bytes(&frame);
                                let (_, packed) = pack_yuv16(&frame)?;
                                telemetry.record_codec_work(
                                    enc_in_b,
                                    packed.len() as u64,
                                    t_enc.elapsed().as_micros() as u64,
                                );
                                writer.write_video_sample(&packed, true)?;
                            }
                        }
                    }
                    VideoCodecChoice::Rgba16 => {
                        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
                        for chunk in samples.chunks(chunk_frames) {
                            let rendered = render_chunk(
                                &mut reader,
                                chunk,
                                false,
                                16,
                                ChromaSubsampling::Yuv444,
                                header.color,
                                options.method,
                                options.scene_cut_threshold,
                                motion,
                                &topology,
                                &accel_plan,
                                &telemetry,
                            )?;
                            for i in 0..chunk.len() {
                                let t_enc = Instant::now();
                                let pic = rendered_to_rgb16_frame(&rendered, i);
                                let enc_in_b = rgb16_picture_bytes(&pic);
                                let packed = pack_b64a(&pic);
                                telemetry.record_codec_work(
                                    enc_in_b,
                                    packed.len() as u64,
                                    t_enc.elapsed().as_micros() as u64,
                                );
                                writer.write_video_sample(&packed, true)?;
                            }
                        }
                    }
                    _ => return Err("Unsupported video codec for MP4/MOV output".into()),
                }
            }
            reader.clear_cache();

            if let Some(durations) = durations {
                writer.set_video_durations(&durations)?;
            }
            write_mp4_audio_tracks(
                &mut writer,
                &audio_store,
                audio_codec,
                audio_bitrate,
                audio_bit_depth,
                &telemetry,
            )?;
            writer.finish()?;
        }
        VideoContainer::Mkv => {
            let mut enc_opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Matroska,
                header.width,
                header.height,
                out_fps,
                target_bitrate,
                audio_metas.first().map(|a| (a.sample_rate, a.channels)),
            );
            enc_opts.cfr = matches!(timeline.timing, Timing::Constant(_));
            enc_opts.video_bit_depth = out_bit_depth;
            enc_opts.color_primaries = header.color.primaries;
            enc_opts.transfer_characteristics = header.color.transfer_characteristics;
            enc_opts.matrix_coefficients = header.color.matrix_coefficients;
            enc_opts.full_range = header.color.full_range;
            enc_opts.write_colr_nclx = true;
            enc_opts.audio_bitrate_kbps = audio_bitrate;
            enc_opts.audio_bit_depth = audio_bit_depth;
            enc_opts.audio_codec = match audio_codec {
                AudioCodecChoice::Pcm => RecordingAudioCodec::Pcm,
                AudioCodecChoice::Flac => RecordingAudioCodec::Flac,
                AudioCodecChoice::Ac3 => RecordingAudioCodec::Ac3,
                _ => RecordingAudioCodec::Aac,
            };
            let audio_meta: Vec<(u32, usize, [u8; 3], String)> = audio_metas
                .iter()
                .map(|s| (s.sample_rate, s.channels, s.language, s.name.clone()))
                .collect();

            let mut sink = match video_codec {
                VideoCodecChoice::H264 | VideoCodecChoice::H264Intra => {
                    let _enc_lease = telemetry.working_set.lease(encoder_state_bytes.min(u128::from(u64::MAX)) as u64);
                    let cfg = build_h264_config(
                        header.width, header.height, fps_rounded, video_codec, effective_rc, &options, header.color,
                    );
                    let mut encoder = RealH264Encoder::with_config(cfg);
                    encoder.set_frame_rate(out_fps.0, out_fps.1);
                    let mut sink = PrecisionMatroskaSink::create(
                        output_path, &enc_opts, *b"avc1", &encoder.avcc_record(), &audio_meta,
                    )?;
                    for chunk in samples.chunks(chunk_frames) {
                        let rendered = render_chunk(
                            &mut reader,
                            chunk,
                            use_yuv_space,
                            out_bit_depth,
                            out_chroma,
                            header.color,
                            options.method,
                            options.scene_cut_threshold,
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for (i, frame) in chunk.iter().enumerate() {
                            let idx = frame.output_index as usize;
                            if let Some(tp) = two_pass_ctrl.as_ref() {
                                encoder.set_next_qp_override(tp.select_qp(idx));
                            }
                            let t_enc = Instant::now();
                            let (y, u, v) = rendered_to_yuv420p8_frame(&rendered, i, header.color);
                            let force_key = idx == 0 || video_codec == VideoCodecChoice::H264Intra;
                            let (coded, _) = encoder.encode_yuv420p_checked(
                                &topology, &y, &u, &v, timeline.start_ns(idx) / 1_000, force_key,
                            )?;
                            let out_bytes = coded.avcc_sample.len() as u64;
                            telemetry.record_codec_work((y.len() + u.len() + v.len()) as u64, out_bytes, t_enc.elapsed().as_micros() as u64);
                            if let Some(tp) = two_pass_ctrl.as_mut() {
                                tp.record_frame(idx, out_bytes * 8);
                            }
                            sink.write_video_packet(timeline.packet(idx, &coded.avcc_sample, coded.keyframe))?;
                        }
                    }
                    sink
                }
                VideoCodecChoice::HevcIntra => {
                    let _enc_lease = telemetry
                        .working_set
                        .lease(encoder_state_bytes.min(u128::from(u64::MAX)) as u64);
                    let mut enc = HevcPrecisionIntraEncoder::with_rate_control(
                        header.width,
                        header.height,
                        out_fps,
                        out_bit_depth,
                        out_chroma,
                        header.color,
                        target_bitrate,
                        options.max_bitrate_kbps,
                        hevc_rc_mode,
                    )?;
                    let mut sink = PrecisionMatroskaSink::create(
                        output_path,
                        &enc_opts,
                        *b"hvc1",
                        &enc.hvcc(),
                        &audio_meta,
                    )?;
                    let mut idx = 0usize;
                    for chunk in samples.chunks(chunk_frames) {
                        let rendered = render_chunk(
                            &mut reader,
                            chunk,
                            use_yuv_space,
                            out_bit_depth,
                            out_chroma,
                            header.color,
                            options.method,
                            options.scene_cut_threshold,
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            if let Some(tp) = two_pass_ctrl.as_ref() {
                                enc.set_next_qp_override(tp.select_qp(idx));
                            }
                            let t_enc = Instant::now();
                            let frame = rendered_to_yuv_frame(
                                &rendered,
                                i,
                                out_bit_depth,
                                out_chroma,
                                header.color,
                            );
                            let enc_in_b = yuv_picture_bytes(&frame);
                            let (sample, _) = enc.encode_idr_hvcc_rc(&frame)?;
                            telemetry.record_codec_work(
                                enc_in_b,
                                sample.len() as u64,
                                t_enc.elapsed().as_micros() as u64,
                            );
                            if let Some(tp) = two_pass_ctrl.as_mut() {
                                tp.record_frame(idx, (sample.len() as u64) * 8);
                            }
                            sink.write_video_packet(timeline.packet(idx, &sample, true))?;
                            idx += 1;
                        }
                    }
                    sink
                }
                VideoCodecChoice::V210 => {
                    let mut sink = PrecisionMatroskaSink::create(
                        output_path,
                        &enc_opts,
                        *b"v210",
                        b"v210",
                        &audio_meta,
                    )?;
                    for chunk in samples.chunks(chunk_frames) {
                        let rendered = render_chunk(
                            &mut reader,
                            chunk,
                            use_yuv_space,
                            10,
                            ChromaSubsampling::Yuv422,
                            header.color,
                            options.method,
                            options.scene_cut_threshold,
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let t_enc = Instant::now();
                            let frame = rendered_to_yuv_frame(
                                &rendered,
                                i,
                                10,
                                ChromaSubsampling::Yuv422,
                                header.color,
                            );
                            let enc_in_b = yuv_picture_bytes(&frame);
                            let packed = pack_v210(&frame)?;
                            telemetry.record_codec_work(
                                enc_in_b,
                                packed.len() as u64,
                                t_enc.elapsed().as_micros() as u64,
                            );
                            sink.write_video_packet(timeline.packet(chunk[i].output_index as usize, &packed, true))?;
                        }
                    }
                    sink
                }
                VideoCodecChoice::Yuv16 => {
                    let fourcc = yuv16_fourcc(out_chroma);
                    let mut sink = PrecisionMatroskaSink::create(
                        output_path,
                        &enc_opts,
                        fourcc,
                        &fourcc,
                        &audio_meta,
                    )?;
                    for chunk in samples.chunks(chunk_frames) {
                        let rendered = render_chunk(
                            &mut reader,
                            chunk,
                            use_yuv_space,
                            16,
                            out_chroma,
                            header.color,
                            options.method,
                            options.scene_cut_threshold,
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let t_enc = Instant::now();
                            let frame = rendered_to_yuv_frame(
                                &rendered,
                                i,
                                16,
                                out_chroma,
                                header.color,
                            );
                            let enc_in_b = yuv_picture_bytes(&frame);
                            let (_, packed) = pack_yuv16(&frame)?;
                            telemetry.record_codec_work(
                                enc_in_b,
                                packed.len() as u64,
                                t_enc.elapsed().as_micros() as u64,
                            );
                            sink.write_video_packet(timeline.packet(chunk[i].output_index as usize, &packed, true))?;
                        }
                    }
                    sink
                }
                VideoCodecChoice::Rgba16 => {
                    let mut sink = PrecisionMatroskaSink::create(
                        output_path,
                        &enc_opts,
                        *b"b64a",
                        b"b64a",
                        &audio_meta,
                    )?;
                    for chunk in samples.chunks(chunk_frames) {
                        let rendered = render_chunk(
                            &mut reader,
                            chunk,
                            false,
                            16,
                            ChromaSubsampling::Yuv444,
                            header.color,
                            options.method,
                            options.scene_cut_threshold,
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let t_enc = Instant::now();
                            let pic = rendered_to_rgb16_frame(&rendered, i);
                            let enc_in_b = rgb16_picture_bytes(&pic);
                            let packed = pack_b64a(&pic);
                            telemetry.record_codec_work(
                                enc_in_b,
                                packed.len() as u64,
                                t_enc.elapsed().as_micros() as u64,
                            );
                            sink.write_video_packet(timeline.packet(chunk[i].output_index as usize, &packed, true))?;
                        }
                    }
                    sink
                }
                _ => unreachable!(),
            };
            reader.clear_cache();
            for (t_idx, meta) in audio_metas.iter().enumerate() {
                let _buf_lease = telemetry
                    .working_set
                    .lease((4096 * meta.channels * size_of::<f32>()) as u64);
                match &audio_store {
                    RetimedAudioStore::Memory(tracks) => {
                        let mut offset = 0usize;
                        let step = 4096 * meta.channels.max(1);
                        let src = &tracks[t_idx].samples;
                        sink.write_audio_track_streaming(
                            t_idx,
                            meta.sample_rate,
                            meta.channels,
                            |buf| {
                                buf.clear();
                                if offset >= src.len() {
                                    return Ok(false);
                                }
                                let end = (offset + step).min(src.len());
                                buf.extend_from_slice(&src[offset..end]);
                                offset = end;
                                Ok(true)
                            },
                        )?;
                    }
                    RetimedAudioStore::DiskSpool(spools) => {
                        let mut sr = spools[t_idx].open_chunk_reader(4096)?;
                        sink.write_audio_track_streaming(
                            t_idx,
                            meta.sample_rate,
                            meta.channels,
                            |buf| sr.next_chunk(buf),
                        )?;
                    }
                }
            }
            sink.finish()?;
        }
        VideoContainer::Avi => {
            let audio_specs: Vec<(u32, usize, u16)> = audio_metas
                .iter()
                .map(|s| (s.sample_rate, s.channels, audio_bit_depth))
                .collect();
            let mut writer = match video_codec {
                VideoCodecChoice::V210 => {
                    let mut writer = AviStreamWriter::create(
                        output_path,
                        header.width,
                        header.height,
                        out_fps,
                        AviVideoCodec::V210,
                        &audio_specs,
                    )?;
                    for chunk in samples.chunks(chunk_frames) {
                        let rendered = render_chunk(
                            &mut reader,
                            chunk,
                            use_yuv_space,
                            10,
                            ChromaSubsampling::Yuv422,
                            header.color,
                            options.method,
                            options.scene_cut_threshold,
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let t_enc = Instant::now();
                            let frame = rendered_to_yuv_frame(
                                &rendered,
                                i,
                                10,
                                ChromaSubsampling::Yuv422,
                                header.color,
                            );
                            let enc_in_b = yuv_picture_bytes(&frame);
                            let packed = pack_v210(&frame)?;
                            telemetry.record_codec_work(
                                enc_in_b,
                                packed.len() as u64,
                                t_enc.elapsed().as_micros() as u64,
                            );
                            writer.push_video_frame(&packed)?;
                        }
                    }
                    writer
                }
                VideoCodecChoice::Yuv16 => {
                    let mut writer = AviStreamWriter::create(
                        output_path,
                        header.width,
                        header.height,
                        out_fps,
                        AviVideoCodec::Yuv16 { chroma: out_chroma },
                        &audio_specs,
                    )?;
                    for chunk in samples.chunks(chunk_frames) {
                        let rendered = render_chunk(
                            &mut reader,
                            chunk,
                            use_yuv_space,
                            16,
                            out_chroma,
                            header.color,
                            options.method,
                            options.scene_cut_threshold,
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let t_enc = Instant::now();
                            let frame = rendered_to_yuv_frame(
                                &rendered,
                                i,
                                16,
                                out_chroma,
                                header.color,
                            );
                            let enc_in_b = yuv_picture_bytes(&frame);
                            let (_, packed) = pack_yuv16(&frame)?;
                            telemetry.record_codec_work(
                                enc_in_b,
                                packed.len() as u64,
                                t_enc.elapsed().as_micros() as u64,
                            );
                            writer.push_video_frame(&packed)?;
                        }
                    }
                    writer
                }
                VideoCodecChoice::Rgba16 => {
                    let mut writer = AviStreamWriter::create(
                        output_path,
                        header.width,
                        header.height,
                        out_fps,
                        AviVideoCodec::Rgba32,
                        &audio_specs,
                    )?;
                    for chunk in samples.chunks(chunk_frames) {
                        let rendered = render_chunk(
                            &mut reader,
                            chunk,
                            false,
                            16,
                            ChromaSubsampling::Yuv444,
                            header.color,
                            options.method,
                            options.scene_cut_threshold,
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let t_enc = Instant::now();
                            let pic = rendered_to_rgb16_frame(&rendered, i);
                            let enc_in_b = rgb16_picture_bytes(&pic);
                            let packed = pack_bgra32_avi_frame(&pic, header.width, header.height);
                            telemetry.record_codec_work(
                                enc_in_b,
                                packed.len() as u64,
                                t_enc.elapsed().as_micros() as u64,
                            );
                            writer.push_video_frame(&packed)?;
                        }
                    }
                    writer
                }
                VideoCodecChoice::H264 | VideoCodecChoice::H264Intra => {
                    let _enc_lease = telemetry
                        .working_set
                        .lease(encoder_state_bytes.min(u128::from(u64::MAX)) as u64);
                    let cfg = build_h264_config(
                        header.width,
                        header.height,
                        fps_rounded,
                        video_codec,
                        effective_rc,
                        &options,
                        header.color,
                    );
                    let mut encoder = RealH264Encoder::with_config(cfg);
                    encoder.set_frame_rate(out_fps.0, out_fps.1);
                    let avcc = encoder.avcc_record();
                    let mut writer = AviStreamWriter::create(
                        output_path,
                        header.width,
                        header.height,
                        out_fps,
                        AviVideoCodec::H264 { avcc: &avcc },
                        &audio_specs,
                    )?;
                    let mut idx = 0usize;
                    for chunk in samples.chunks(chunk_frames) {
                        let rendered = render_chunk(
                            &mut reader,
                            chunk,
                            use_yuv_space,
                            8,
                            ChromaSubsampling::Yuv420,
                            header.color,
                            options.method,
                            options.scene_cut_threshold,
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            if let Some(tp) = two_pass_ctrl.as_ref() {
                                encoder.set_next_qp_override(tp.select_qp(idx));
                            }
                            let t_enc = Instant::now();
                            let (y, u, v) = rendered_to_yuv420p8_frame(&rendered, i, header.color);
                            let enc_in_b = (y.len() + u.len() + v.len()) as u64;
                            let pts = timeline.start_ns(idx) / 1_000;
                            let force_key =
                                idx == 0 || video_codec == VideoCodecChoice::H264Intra;
                            let (coded, _) = encoder.encode_yuv420p_checked(
                                &topology, &y, &u, &v, pts, force_key,
                            )?;
                            telemetry.record_codec_work(
                                enc_in_b,
                                coded.avcc_sample.len() as u64,
                                t_enc.elapsed().as_micros() as u64,
                            );
                            if let Some(tp) = two_pass_ctrl.as_mut() {
                                tp.record_frame(idx, (coded.avcc_sample.len() as u64) * 8);
                            }
                            writer.push_video_frame(&coded.avcc_sample)?;
                            idx += 1;
                        }
                    }
                    writer
                }
                _ => return Err("Unsupported video codec for AVI output".into()),
            };
            reader.clear_cache();
            match &audio_store {
                RetimedAudioStore::Memory(tracks) => {
                    for (idx, sound) in tracks.iter().enumerate() {
                        writer.push_audio_track(idx, sound, audio_bit_depth)?;
                    }
                }
                RetimedAudioStore::DiskSpool(spools) => {
                    for (idx, spool) in spools.iter().enumerate() {
                        let _buf_lease = telemetry
                            .working_set
                            .lease((4096 * spool.meta.channels * size_of::<f32>()) as u64);
                        let mut sr = spool.open_chunk_reader(4096)?;
                        writer.push_audio_track_streaming(
                            idx,
                            spool.meta.channels,
                            spool.meta.frames,
                            audio_bit_depth,
                            |buf| sr.next_chunk(buf),
                        )?;
                    }
                }
            }
            writer.finish()?;
        }
        other => {
            let rec_container = other
                .to_recording_container()
                .ok_or("Unsupported output container")?;
            let primary_audio = audio_metas.first().map(|a| (a.sample_rate, a.channels));
            let mut enc_opts = ContainerEncodeOptions::basic_default(
                rec_container,
                header.width,
                header.height,
                out_fps,
                target_bitrate,
                primary_audio,
            );
            enc_opts.cfr = matches!(timeline.timing, Timing::Constant(_));
            enc_opts.video_codec = match video_codec {
                VideoCodecChoice::HevcIntra => RecordingVideoCodec::Hevc,
                _ => RecordingVideoCodec::H264,
            };
            enc_opts.video_bit_depth = out_bit_depth;
            enc_opts.max_bitrate_kbps = options.max_bitrate_kbps;
            enc_opts.rate_control = match effective_rc {
                RateControlChoice::Vbr1Pass | RateControlChoice::Vbr2Pass => "vbr".into(),
                RateControlChoice::Cbr => "cbr".into(),
                RateControlChoice::Cqp => "cqp".into(),
                RateControlChoice::Crf => "crf".into(),
                RateControlChoice::Lossless => "lossless".into(),
            };
            enc_opts.qp_crf = match effective_rc {
                RateControlChoice::Cqp => options.qp.unwrap_or(18),
                RateControlChoice::Crf => {
                    (f64::from(options.crf_tenths.unwrap_or(180)) / 10.0).round() as u8
                }
                _ => 18,
            };
            enc_opts.crf_tenths = options.crf_tenths;
            enc_opts.keyframe_interval_frames = if video_codec == VideoCodecChoice::H264Intra {
                1
            } else {
                options.keyframe_interval.unwrap_or(fps_rounded * 2).max(1)
            };
            enc_opts.audio_bitrate_kbps = audio_bitrate;
            enc_opts.audio_bit_depth = audio_bit_depth;
            enc_opts.audio_codec = match audio_codec {
                AudioCodecChoice::Pcm => RecordingAudioCodec::Pcm,
                AudioCodecChoice::Flac => RecordingAudioCodec::Flac,
                AudioCodecChoice::Ac3 => RecordingAudioCodec::Ac3,
                _ => RecordingAudioCodec::Aac,
            };
            enc_opts.write_colr_nclx = true;
            enc_opts.color_primaries = header.color.primaries;
            enc_opts.transfer_characteristics = header.color.transfer_characteristics;
            enc_opts.matrix_coefficients = header.color.matrix_coefficients;
            enc_opts.full_range = header.color.full_range;
            if let Some(first) = audio_metas.first() {
                enc_opts.primary_audio_name = first.name.clone();
                enc_opts.primary_audio_language = first.language;
            }
            for extra in audio_metas.iter().skip(1) {
                enc_opts.extra_audio_tracks.push(ExtraAudioTrackConfig {
                    name: extra.name.clone(),
                    language: extra.language,
                    sample_rate: extra.sample_rate,
                    channels: extra.channels,
                    source: crate::container_recording::AudioTrackSource::default(),
                });
            }

            let mut sink = ContainerMediaSink::create(output_path, enc_opts)?;
            {
                let _enc_lease = telemetry
                    .working_set
                    .lease(encoder_state_bytes.min(u128::from(u64::MAX)) as u64);
                let mut idx = 0usize;
                for chunk in samples.chunks(chunk_frames) {
                    let rendered = render_chunk(
                        &mut reader,
                        chunk,
                        use_yuv_space,
                        8,
                        ChromaSubsampling::Yuv420,
                        header.color,
                        options.method,
                        options.scene_cut_threshold,
                        motion,
                        &topology,
                        &accel_plan,
                        &telemetry,
                    )?;
                    for i in 0..chunk.len() {
                        if let Some(tp) = two_pass_ctrl.as_ref() {
                            sink.set_next_qp_override(tp.select_qp(idx));
                        }
                        if video_codec == VideoCodecChoice::H264Intra {
                            sink.request_keyframe();
                        }
                        let t_enc = Instant::now();
                        let (y, u, v) = rendered_to_yuv420p8_frame(&rendered, i, header.color);
                        let enc_in_b = (y.len() + u.len() + v.len()) as u64;
                        let before_bytes = sink.segment_bytes_written();
                        match timeline.timing {
                            Timing::Preserve => sink.push_yuv420p_timed(
                                &y, &u, &v, timeline.start_ns(idx), timeline.duration_ns(idx),
                            )?,
                            Timing::Constant(_) => sink.push_yuv420p(&y, &u, &v)?,
                        }
                        let after_bytes = sink.segment_bytes_written();
                        let out_delta = after_bytes.saturating_sub(before_bytes);
                        telemetry.record_codec_work(
                            enc_in_b,
                            out_delta,
                            t_enc.elapsed().as_micros() as u64,
                        );
                        if let Some(tp) = two_pass_ctrl.as_mut() {
                            tp.record_frame(idx, out_delta * 8);
                        }
                        idx += 1;
                    }
                }
            }
            reader.clear_cache();
            if !audio_store.is_empty() {
                let ch0 = audio_metas[0].channels.max(1);
                let _buf_lease = telemetry
                    .working_set
                    .lease((4096 * ch0 * size_of::<f32>()) as u64);
                audio_store.stream_track(0, 4096, |chunk| {
                    let t0 = Instant::now();
                    let in_b = (chunk.len() * size_of::<f32>()) as u64;
                    let before_b = sink.segment_bytes_written();
                    sink.push_audio(chunk)?;
                    let out_b = sink.segment_bytes_written().saturating_sub(before_b);
                    telemetry.record_codec_work(in_b, out_b, t0.elapsed().as_micros() as u64);
                    Ok(())
                })?;
            }
            for ex_idx in 0..audio_metas.len().saturating_sub(1) {
                if ex_idx < sink.extra_audio_tracks_carried() {
                    let ch = audio_metas[ex_idx + 1].channels.max(1);
                    let _buf_lease = telemetry
                        .working_set
                        .lease((4096 * ch * size_of::<f32>()) as u64);
                    audio_store.stream_track(ex_idx + 1, 4096, |chunk| {
                        let t0 = Instant::now();
                        let in_b = (chunk.len() * size_of::<f32>()) as u64;
                        let before_b = sink.segment_bytes_written();
                        sink.push_extra_audio(ex_idx, chunk)?;
                        let out_b = sink.segment_bytes_written().saturating_sub(before_b);
                        telemetry.record_codec_work(in_b, out_b, t0.elapsed().as_micros() as u64);
                        Ok(())
                    })?;
                }
            }
            let _ = sink.finish()?;
        }
    }
    let bytes_written = stage.publish()?;
    telemetry.working_set.free(resident_audio_bytes);

    let bytes_read = reader.bytes_read();
    telemetry.bytes_read.store(bytes_read, Ordering::Relaxed);
    telemetry.bytes_written.store(bytes_written, Ordering::Relaxed);

    let runtime_fallbacks = telemetry.runtime_fallbacks.load(Ordering::Relaxed);
    let dispatches = telemetry.accelerator_dispatches.load(Ordering::Relaxed);
    let transfers = telemetry.host_device_transfers.load(Ordering::Relaxed);
    let transfer_bytes = telemetry.host_device_transfer_bytes.load(Ordering::Relaxed);
    let video_render_bytes = telemetry.video_render_bytes.load(Ordering::Relaxed);
    let motion_compute_bytes = telemetry.motion_compute_bytes.load(Ordering::Relaxed);
    let audio_compute_bytes = telemetry.audio_compute_bytes.load(Ordering::Relaxed);
    let codec_encode_input_bytes = telemetry.codec_encode_input_bytes.load(Ordering::Relaxed);
    let codec_encode_output_bytes = telemetry.codec_encode_output_bytes.load(Ordering::Relaxed);
    let accelerator_compute_bytes = telemetry.accelerator_compute_bytes.load(Ordering::Relaxed);
    let bytes_computed = telemetry.total_bytes_computed();
    let total_bytes = telemetry.total_bytes_processed();
    let measured_peak_ws = telemetry.working_set.peak_bytes();
    let proc_mem = disc_os_ffi::fs::process_memory_usage();
    let proc_ws = proc_mem.map(|(w, _)| w);
    let proc_peak_ws = proc_mem.map(|(_, p)| p);
    let decode_us = telemetry.decode_us.load(Ordering::Relaxed);
    let motion_us = telemetry.motion_us.load(Ordering::Relaxed);
    let synthesis_us = telemetry.synthesis_us.load(Ordering::Relaxed);
    let audio_us = telemetry.audio_us.load(Ordering::Relaxed);
    let encode_us = telemetry.encode_us.load(Ordering::Relaxed);
    let render_dispatches = telemetry.render_dispatches.load(Ordering::Relaxed);
    let motion_dispatches = telemetry.motion_dispatches.load(Ordering::Relaxed);
    let codec_dispatches = telemetry.codec_dispatches.load(Ordering::Relaxed);

    let fallback_used = accel_plan.fallback_used || runtime_fallbacks > 0;
    let fallback_reason = accel_plan.fallback_reason.or_else(|| {
        (runtime_fallbacks > 0)
            .then(|| format!("{runtime_fallbacks} accelerator dispatch(es) fell back to CPU"))
    });
    let (primary_accel, mut executed_devices) = telemetry.executed_devices_summary();
    let cpu_name = cpu_device_name();
    let cpu_compute_bytes = video_render_bytes
        .saturating_add(motion_compute_bytes)
        .saturating_add(audio_compute_bytes)
        .saturating_add(codec_encode_input_bytes)
        .saturating_add(codec_encode_output_bytes);
    let cpu_elapsed_us = decode_us
        .saturating_add(motion_us)
        .saturating_add(synthesis_us)
        .saturating_add(audio_us)
        .saturating_add(encode_us);
    let cpu_precision = format!("{}-bit/f64", out_bit_depth);
    let cpu_row = json!({
        "id": "cpu:0",
        "name": cpu_name,
        "backend": "cpu",
        "engine": "owned-multicore-cpu-simd",
        "unified_memory": true,
        "dispatches": render_dispatches
            .saturating_add(motion_dispatches)
            .saturating_add(codec_dispatches)
            .max(1),
        "bytes_computed": cpu_compute_bytes,
        "elapsed_us": cpu_elapsed_us,
        "residency_bytes": measured_peak_ws,
        "host_device_transfers": 0,
        "transfer_bytes": 0,
        "precision": cpu_precision,
    });
    executed_devices.push(cpu_row);

    let (effective_device_id, effective_device_name, effective_engine) =
        if let Some((id, name, backend)) = primary_accel {
            let engine = match backend.as_str() {
                "npu" => "owned-time-remap-cdsp-cpu",
                "gpu" => "owned-time-remap-gpu-cpu",
                _ => "owned-time-remap-accel-cpu",
            };
            (id, name, engine)
        } else {
            ("cpu:0".to_string(), cpu_name, "owned-time-remap-cpu")
        };
    let discovered_devices_json: Vec<Value> = accel_plan
        .discovered_devices
        .iter()
        .map(DiscoveredComputeDevice::to_json)
        .collect();

    let probe = discover_accelerators_cached();
    let cache_domains_json: Vec<Value> = probe
        .host
        .cache_domains
        .iter()
        .map(|c| {
            json!({
                "level": c.level,
                "kind": c.kind,
                "size_bytes": c.size_bytes,
                "line_size_bytes": c.line_size_bytes,
                "count": c.count,
            })
        })
        .collect();
    let peer_paths_json: Vec<Value> = accel_plan
        .discovered_devices
        .iter()
        .flat_map(|d| {
            d.peer_paths.iter().map(move |p| {
                json!({
                    "source_id": d.route_id,
                    "peer_id": p["peer_id"],
                    "access": p["access"],
                    "same_numa_node": p["same_numa_node"],
                })
            })
        })
        .collect();
    let topology_json = json!({
        "cpu": {
            "arch": std::env::consts::ARCH,
            "logical_cores": probe.host.logical_processors,
            "scheduled_workers": topology.default_workers,
            "numa_nodes": probe.host.numa_node_count,
            "cache_domains": cache_domains_json,
            "isa_extensions": detect_isa_extensions(),
        },
        "memory": {
            "total_system_bytes": probe.host.total_system_memory_bytes,
            "available_system_bytes": probe.host.available_system_memory_bytes,
            "policy": memory_policy_key(topology.memory.policy),
            "ceiling_bytes": topology.memory.resident_ceiling_bytes,
            "unified_memory_single_counted": topology.memory.unified_memory
                || accel_plan.discovered_devices.iter().any(|d| d.unified_memory),
        },
        "media_engines": probe.media_engines,
        "peer_paths": peer_paths_json,
        "fabric": probe.host.fabric,
        "external_sdk_dependencies": [],
    });

    let pipeline_stages = json!([
        {
            "stage": "decode",
            "engine": "owned-streaming-reader",
            "dispatches": video_frame_count,
            "bytes_computed": bytes_read,
            "elapsed_us": decode_us,
        },
        {
            "stage": "motion_estimation",
            "engine": if dispatches > 0 { effective_engine } else { "owned-multicore-cpu-simd" },
            "dispatches": motion_dispatches.saturating_add(dispatches),
            "bytes_computed": motion_compute_bytes.saturating_add(accelerator_compute_bytes),
            "elapsed_us": motion_us,
        },
        {
            "stage": "frame_synthesis",
            "engine": "owned-multicore-cpu-simd",
            "dispatches": render_dispatches,
            "bytes_computed": video_render_bytes,
            "elapsed_us": synthesis_us,
        },
        {
            "stage": "audio_retime",
            "engine": if audio_retime_stats.workers_used > 1 {
                "owned-multicore-cpu-dsp"
            } else {
                "owned-cpu-dsp"
            },
            "dispatches": if audio_track_count == 0 {
                0
            } else {
                audio_retime_stats.dispatches.max(audio_track_count)
            },
            "bytes_computed": audio_compute_bytes,
            "elapsed_us": audio_us,
        },
        {
            "stage": "codec_encode",
            "engine": format!("owned-codec-{}", video_codec.key()),
            "dispatches": codec_dispatches,
            "bytes_computed": codec_encode_input_bytes.saturating_add(codec_encode_output_bytes),
            "elapsed_us": encode_us,
        },
    ]);

    let precision = json!({
        "bit_depth": out_bit_depth,
        "chroma": out_chroma.label(),
        "alpha": out_alpha,
        "hdr": header.color.is_hdr(),
        "video_codec": video_codec.key(),
        "audio_codec": audio_codec.key(),
        "audio_bit_depth": match audio_codec {
            AudioCodecChoice::Pcm | AudioCodecChoice::Flac => Some(audio_bit_depth),
            AudioCodecChoice::Alac => Some(24),
            _ => None,
        },
        "rate_control": effective_rc.key(),
    });
    let mut execution = json!({
        "timing": {
            "mode": match timeline.timing { Timing::Preserve => "preserve", Timing::Constant(_) => "constant" },
            "nominal_fps_num": out_fps.0,
            "nominal_fps_den": out_fps.1,
            "duration_ns": timeline.start_ns(video_frame_count),
            "source_presentation_times": header.presentation_ns().is_some(),
        },
        "device_id": effective_device_id,
        "device_name": effective_device_name,
        "engine": effective_engine,
        "accelerator_requested": options.accelerator.key(),
        "discovered_accelerators": accel_plan.discovered_ids,
        "discovered_devices": discovered_devices_json,
        "executed_devices": executed_devices,
        "topology": topology_json,
        "pipeline_stages": pipeline_stages,
        "workers": topology.default_workers,
        "simd_tier": detect_simd_tier(),
        "residency": residency_label,
        "audio_residency": audio_residency_label,
    });
    if let Some(map) = execution.as_object_mut() {
        map.insert("memory_policy".into(), json!(memory_policy_key(topology.memory.policy)));
        map.insert("memory_ceiling_bytes".into(), json!(topology.memory.resident_ceiling_bytes));
        map.insert("planned_working_set_bytes".into(), json!(planned_working_set_bytes));
        map.insert("peak_working_set_bytes".into(), json!(measured_peak_ws));
        map.insert("process_memory_measured".into(), json!(proc_mem.is_some()));
        map.insert("process_working_set_bytes".into(), json!(proc_ws));
        map.insert("process_peak_working_set_bytes".into(), json!(proc_peak_ws));
        map.insert("chunk_frames".into(), json!(chunk_frames));
        map.insert("bytes_read".into(), json!(bytes_read));
        map.insert("video_render_bytes".into(), json!(video_render_bytes));
        map.insert("motion_compute_bytes".into(), json!(motion_compute_bytes));
        map.insert("audio_compute_bytes".into(), json!(audio_compute_bytes));
        map.insert("codec_encode_input_bytes".into(), json!(codec_encode_input_bytes));
        map.insert("codec_encode_output_bytes".into(), json!(codec_encode_output_bytes));
        map.insert("accelerator_compute_bytes".into(), json!(accelerator_compute_bytes));
        map.insert("bytes_computed".into(), json!(bytes_computed));
        map.insert("bytes_written".into(), json!(bytes_written));
        map.insert("bytes_processed".into(), json!(total_bytes));
        map.insert("host_device_transfers".into(), json!(transfers));
        map.insert("host_device_transfer_bytes".into(), json!(transfer_bytes));
        map.insert("accelerator_dispatches".into(), json!(dispatches));
        map.insert("fallback_used".into(), json!(fallback_used));
        map.insert("fallback_reason".into(), json!(fallback_reason));
        map.insert("elapsed_us".into(), json!(start.elapsed().as_micros() as u64));
        map.insert("precision".into(), precision);
    }

    Ok(json!({
        "output": output,
        "video_frames": video_frame_count,
        "audio_frames": audio_frame_count,
        "audio_tracks": audio_track_count,
        "width": header.width,
        "height": header.height,
        "execution": execution,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_parallel_matches_serial_and_uses_multiple_workers_for_mono() {
        let sr = 48_000u32;
        let in_frames = 12_000usize;
        let samples: Vec<f32> = (0..in_frames)
            .map(|i| {
                let t = i as f64 / f64::from(sr);
                ((t * 330.0 * std::f64::consts::TAU).sin() * 0.4
                    + (t * 740.0 * std::f64::consts::TAU).cos() * 0.25) as f32
            })
            .collect();
        let input = Soundtrack::new(sr, 1, samples);
        let mut ramp = SpeedRamp::new();
        ramp.push(RampSegment::Play {
            start: 0.0,
            end: 0.12,
            direction: Direction::Forward,
            profile: SpeedProfile::Ramp {
                from: 0.75,
                to: 1.5,
                shape: RampShape::Linear,
            },
        })
        .unwrap();
        ramp.push(RampSegment::Hold {
            at: 0.12,
            seconds: 0.05,
        })
        .unwrap();
        ramp.push(RampSegment::Play {
            start: 0.12,
            end: 0.25,
            direction: Direction::Reverse,
            profile: SpeedProfile::Constant(1.25),
        })
        .unwrap();
        let layout = ramp.layout();
        let out_frames = frame_count(&layout, f64::from(sr)).unwrap();

        let mut serial_out = vec![0.0f32; out_frames];
        resample_range_into(&input, &layout, 0..out_frames, &mut serial_out).unwrap();

        let mut parallel_out = vec![0.0f32; out_frames];
        let max_workers = active_pool_threads(8).max(1);
        let par_stats = resample_range_parallel(
            &input,
            &layout,
            0..out_frames,
            &mut parallel_out,
            max_workers,
        )
        .unwrap();
        assert_eq!(parallel_out, serial_out);
        if max_workers > 1 {
            assert!(
                par_stats.workers_used > 1,
                "mono Resample must use multiple CPU workers when available (got {})",
                par_stats.workers_used
            );
            assert_eq!(par_stats.dispatches, par_stats.workers_used);
        }

        let mut single_out = vec![0.0f32; out_frames];
        let single_stats =
            resample_range_parallel(&input, &layout, 0..out_frames, &mut single_out, 1).unwrap();
        assert_eq!(single_out, serial_out);
        assert_eq!(single_stats.workers_used, 1);
        assert_eq!(single_stats.dispatches, 1);
    }

    #[test]
    fn resync_max_lag_samples_honors_configured_horizon_and_full_overlap() {
        // Equal-length 5 s signals at 2 kHz (10,000 samples):
        // old code silently capped at common / 2 = 5,000 samples (2,500 ms).
        assert_eq!(resync_max_lag_samples(10_000, 10_000, 0), 9_999);
        assert_eq!(resync_max_lag_samples(10_000, 10_000, 4_000), 8_000);
        assert_eq!(resync_max_lag_samples(10_000, 10_000, 6_000), 9_999);

        // Asymmetric lengths (9 s target = 18,000 samples, 5 s ref = 10,000 samples):
        assert_eq!(resync_max_lag_samples(18_000, 10_000, 7_000), 14_000);
        assert_eq!(resync_max_lag_samples(18_000, 10_000, 0), 17_999);
        assert_eq!(resync_max_lag_samples(18_000, 10_000, 1_500), 3_000);
    }

    fn write_real_pcm16_wav(path: &Path, sample_rate: u32, channels: u16, interleaved: &[f32]) {
        let frames = interleaved.len() / usize::from(channels);
        let block_align = channels * 2;
        let data_bytes = (frames * usize::from(block_align)) as u32;
        let riff_size = 36u32.checked_add(data_bytes).expect("wav size fits u32");
        let mut bytes = Vec::with_capacity(44 + data_bytes as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_size.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in interleaved {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            bytes.extend_from_slice(&q.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("write real wav");
    }

    #[test]
    fn disk_spooled_resample_matches_in_memory_on_real_wav_material() {
        use std::collections::hash_map::RandomState;
        use std::hash::BuildHasher;

        let sr = 48_000u32;
        let in_frames = 18_000usize; // 0.375 s -> output spans multiple 2048-frame spool chunks
        let nonce = RandomState::new().hash_one((std::process::id(), "disk-spooled-resample-wav"));
        let dir = std::env::temp_dir().join(format!("disc-lib-spooled-resample-{nonce:016x}"));
        std::fs::create_dir_all(&dir).unwrap();

        let mut ramp = SpeedRamp::new();
        ramp.push(RampSegment::Play {
            start: 0.0,
            end: 0.16,
            direction: Direction::Forward,
            profile: SpeedProfile::Ramp {
                from: 0.75,
                to: 1.5,
                shape: RampShape::Linear,
            },
        })
        .unwrap();
        ramp.push(RampSegment::Hold {
            at: 0.16,
            seconds: 0.05,
        })
        .unwrap();
        ramp.push(RampSegment::Play {
            start: 0.16,
            end: 0.375,
            direction: Direction::Reverse,
            profile: SpeedProfile::Constant(1.25),
        })
        .unwrap();
        let layout = ramp.layout();
        let max_workers = active_pool_threads(8).max(1);

        for channels in [1u16, 2u16] {
            let ch = usize::from(channels);
            let mut raw = Vec::with_capacity(in_frames * ch);
            for i in 0..in_frames {
                let t = i as f64 / f64::from(sr);
                let left = ((t * 440.0 * std::f64::consts::TAU).sin() * 0.45
                    + (t * 880.0 * std::f64::consts::TAU).cos() * 0.2) as f32;
                raw.push(left);
                if channels == 2 {
                    let right = ((t * 660.0 * std::f64::consts::TAU).sin() * 0.4
                        - (t * 330.0 * std::f64::consts::TAU).cos() * 0.25) as f32;
                    raw.push(right);
                }
            }
            let src_wav = dir.join(format!("source-{channels}ch.wav"));
            write_real_pcm16_wav(&src_wav, sr, channels, &raw);
            let decoded = crate::audio_io::read_media(&src_wav).expect("decode real wav");
            assert_eq!(decoded.audio.len(), 1);
            let input = decoded.audio.into_iter().next().unwrap();
            assert_eq!(input.sample_rate, sr);
            assert_eq!(input.channels, ch);
            assert_eq!(input.frames(), in_frames);

            for offset_ms in [0i64, 25, -25] {
                let (in_mem_base, _) = soundtrack(
                    input.clone(),
                    &layout,
                    AudioStretchMode::Resample,
                    AcceleratorChoice::Cpu,
                )
                .unwrap();
                let in_mem = apply_audio_sync_shift(in_mem_base, offset_ms, None).unwrap();

                let (spool, out_bytes, stats) = SpooledAudioTrack::create_streaming_resample(
                    &input,
                    &layout,
                    offset_ms,
                    max_workers,
                )
                .unwrap();
                let spool_path = spool.path.clone();
                assert!(spool_path.is_file(), "disk spool file must exist while active");
                assert_eq!(
                    out_bytes,
                    (in_mem.samples.len() * size_of::<f32>()) as u64,
                    "spooled byte count must match in-memory output"
                );
                if max_workers > 1 {
                    assert!(
                        stats.workers_used > 1,
                        "disk-spooled CPU Resample ({channels}ch, offset {offset_ms}ms) must use multiple workers when available (got {})",
                        stats.workers_used
                    );
                    assert!(
                        stats.dispatches >= stats.workers_used,
                        "dispatches ({}) must be >= workers_used ({})",
                        stats.dispatches,
                        stats.workers_used
                    );
                }

                let store = RetimedAudioStore::DiskSpool(vec![spool]);
                assert_eq!(store.residency_label(), "disk-spooled");
                assert_eq!(store.resident_bytes(), 0);
                assert_eq!(store.max_frames(), in_mem.frames());

                let mut streamed = Vec::with_capacity(in_mem.samples.len());
                store
                    .stream_track(0, 1024, |chunk| {
                        streamed.extend_from_slice(chunk);
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(
                    streamed, in_mem.samples,
                    "disk-spooled Resample samples must be bit-identical to in-memory CPU Resample ({channels}ch, offset {offset_ms}ms)"
                );

                // Round-trip both outputs through real WAV serialization and verify byte equality.
                let spooled_wav = dir.join(format!("spooled-{channels}ch-{offset_ms}.wav"));
                let mem_wav = dir.join(format!("inmem-{channels}ch-{offset_ms}.wav"));
                let spooled_track = Soundtrack {
                    sample_rate: sr,
                    channels: ch,
                    channel_mask: input.channel_mask,
                    samples: streamed,
                    source_pcm_bits: input.source_pcm_bits,
                    source_pcm_float: input.source_pcm_float,
                    source_f64_samples: None,
                    language: input.language,
                    name: input.name.clone(),
                };
                crate::audio_io::write_media(
                    &spooled_wav,
                    &crate::audio_io::MediaProgram::audio_only(vec![spooled_track]),
                    Some("wav"),
                    0,
                )
                .unwrap();
                crate::audio_io::write_media(
                    &mem_wav,
                    &crate::audio_io::MediaProgram::audio_only(vec![in_mem]),
                    Some("wav"),
                    0,
                )
                .unwrap();
                assert_eq!(
                    std::fs::read(&spooled_wav).unwrap(),
                    std::fs::read(&mem_wav).unwrap(),
                    "disk-spooled and in-memory WAV output bytes must be identical ({channels}ch, offset {offset_ms}ms)"
                );

                drop(store);
                assert!(
                    !spool_path.exists(),
                    "dropping disk-spooled track must unlink temporary spool file"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn remap_dsp_sim_child_worker() {
        let Ok(mode) = std::env::var("DISC_TEST_REMAP_DSP_MODE") else {
            return;
        };
        let out_path = std::env::var("DISC_TEST_REMAP_DSP_OUT").expect("out path");
        match mode.as_str() {
            "hang" => loop {
                std::thread::park();
            },
            "healthy" => {
                let report = disc_os_ffi::signal::Report {
                    request: disc_os_ffi::signal::CDSP_UNSIGNED_MODULE_REQUEST,
                    file: Ok("simulated/libcdsprpc.dll".to_string()),
                    library: Ok("simulated/libcdsprpc.dll".to_string()),
                    shell: Ok("installed CDSP unsigned shell present".to_string()),
                    session: Ok("OEM unsigned CDSP request accepted".to_string()),
                    queue: Ok("DSP queue request and completion verified".to_string()),
                    transport: Ok("queue".to_string()),
                    unsigned: Ok("OEM CDSP skeleton returned verified probe output".to_string()),
                };
                std::fs::write(out_path, disc_os_ffi::signal::encode_report(&report)).unwrap();
            }
            other => panic!("unexpected mode: {other}"),
        }
    }

    type TestSignalProbeFn = dyn Fn() -> disc_os_ffi::signal::Report + Send + Sync;
    static TEST_SIGNAL_PROBE: Mutex<Option<std::sync::Arc<TestSignalProbeFn>>> = Mutex::new(None);

    pub(super) fn test_signal_probe() -> disc_os_ffi::signal::Report {
        let hook = TEST_SIGNAL_PROBE
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        match hook {
            Some(f) => f(),
            None => disc_os_ffi::signal::probe(),
        }
    }

    struct TestSignalProbeGuard;
    impl Drop for TestSignalProbeGuard {
        fn drop(&mut self) {
            *TEST_SIGNAL_PROBE.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
    }

    #[test]
    fn dsp_probe_hang_preserves_cpu_fallback_and_recovers_when_healthy() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        let healthy = Arc::new(AtomicBool::new(false));
        let healthy_hook = Arc::clone(&healthy);
        let coord = Arc::new(disc_os_ffi::signal::ProbeCoordinator::new());
        let coord_hook = Arc::clone(&coord);
        let seq = Arc::new(AtomicUsize::new(0));
        let seq_hook = Arc::clone(&seq);

        *TEST_SIGNAL_PROBE.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(move || {
            let is_healthy = healthy_hook.load(Ordering::SeqCst);
            let fp = u64::from(is_healthy);
            let cfg = disc_os_ffi::signal::ProbeConfig {
                timeout: Duration::from_millis(200),
                failure_cooldown: Duration::from_secs(10),
            };
            coord_hook.probe_with(cfg, fp, false, |timeout| {
                let id = seq_hook.fetch_add(1, Ordering::SeqCst);
                let out_path = std::env::temp_dir().join(format!(
                    "disc-remap-dsp-test-{}-{id}.txt",
                    std::process::id()
                ));
                let exe = std::env::current_exe().expect("test binary");
                let mut cmd = std::process::Command::new(exe);
                cmd.arg("--exact")
                    .arg("sound::remap::tests::remap_dsp_sim_child_worker")
                    .arg("--nocapture")
                    .env(
                        "DISC_TEST_REMAP_DSP_MODE",
                        if is_healthy { "healthy" } else { "hang" },
                    )
                    .env("DISC_TEST_REMAP_DSP_OUT", &out_path);
                let res =
                    disc_os_ffi::signal::run_isolated_child_probe(&mut cmd, &out_path, timeout);
                let _ = std::fs::remove_file(&out_path);
                match res {
                    Ok(report) => report,
                    Err(err) => disc_os_ffi::signal::Report::unavailable(err),
                }
            })
        }));
        let _guard = TestSignalProbeGuard;

        let started = Instant::now();
        let plan_wedged = resolve_hw_compute(AcceleratorChoice::Npu);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "remap discovery hung on wedged DSP loader"
        );
        assert!(plan_wedged.fallback_used);
        assert!(
            plan_wedged
                .fallback_reason
                .as_deref()
                .is_some_and(|r| r.contains("timed out") && r.contains("DSP unavailable")),
            "expected scoped DSP unavailable reason: {:?}",
            plan_wedged.fallback_reason
        );

        // Once the simulated DSP driver recovers, remap discovery observes it.
        healthy.store(true, Ordering::SeqCst);
        let plan_recovered = resolve_hw_compute(AcceleratorChoice::Npu);
        assert!(!plan_recovered.fallback_used);
        assert!(
            !plan_recovered.scheduled_devices.is_empty(),
            "expected recovered CDSP device in scheduled_devices"
        );
    }
}
