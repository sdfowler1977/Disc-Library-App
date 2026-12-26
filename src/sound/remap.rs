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
    RecordingAudioCodec, RecordingContainer, RecordingVideoCodec,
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
    audio_sync::gcc_phat_lag,
    compute::{parallel_map, ComputeTopology},
    h264::{
        estimate_yuv420p_frame_complexity, H264EncoderConfig, RateControlMode, RealH264Encoder,
    },
    mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
    vp8::Vp8Encoder,
};
use disc_library::audio_codecs::{alac, AudioFormat, PcmTrack};
use disc_library::time_remap::{
    render_samples_with_smoother, render_yuv_samples_with_smoother, sample_frames,
    stretch_audio_layout, AudioStretchMode, ChromaSubsampling, ColorMetadata, Direction,
    FrameSample, Interpolation, MotionSettings, Picture, PyramidSmoother, RampLayout, RampSegment,
    RampShape, SpeedProfile, SpeedRamp, YuvPicture,
};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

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
    target_fps: Option<(u32, u32)>,
    cfr: bool,
    keyframe_interval: Option<u32>,
    bit_depth: Option<u8>,
    chroma: Option<ChromaSubsampling>,
    preserve_alpha: Option<bool>,
    audio_mode: AudioStretchMode,
    audio_resync: AudioResyncMode,
    audio_sync_offset_ms: i64,
    sync_reference: Option<String>,
    audio_bitrate_kbps: Option<u32>,
    audio_bit_depth: u16,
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
        if !num.is_finite() || num < 0.0 || num > 1000.0 {
            return Err("Invalid target_fps: must be finite and within 0..=1000".into());
        }
        if num == 0.0 {
            return Ok(None);
        }
        return Ok(Some(rational_fps_from_f64(num)?));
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
            if n == 0 || d == 0 || f64::from(n) / f64::from(d) > 1000.0 {
                return Err("Invalid target_fps rational rate".into());
            }
            return Ok(Some(reduce_ratio(n, d)));
        }
        let parsed: f64 = trimmed
            .parse()
            .map_err(|_| "Invalid target_fps: expected positive number or N/D rational")?;
        if !parsed.is_finite() || parsed <= 0.0 || parsed > 1000.0 {
            return Err("Invalid target_fps: must be positive and <= 1000".into());
        }
        return Ok(Some(rational_fps_from_f64(parsed)?));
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
    if (fps - rounded).abs() < 1e-4 && rounded >= 1.0 && rounded <= 1000.0 {
        return Ok((rounded as u32, 1));
    }
    let scaled = (fps * 1000.0).round();
    if !scaled.is_finite() || scaled < 1.0 || scaled > f64::from(u32::MAX) {
        return Err("target_fps overflows rational clock".into());
    }
    Ok(reduce_ratio(scaled as u32, 1000))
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
                let n = v.as_f64().filter(|f| f.is_finite()).ok_or("Invalid crf")?;
                if !(0.0..=51.0).contains(&n) {
                    return Err("Invalid crf: must be within 0.0..=51.0".into());
                }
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
        let audio_sync_offset_ms = match fields.get("audio_sync_offset_ms") {
            None => 0i64,
            Some(v) => {
                let ms = v
                    .as_i64()
                    .or_else(|| {
                        v.as_f64()
                            .filter(|f| f.is_finite() && f.fract() == 0.0)
                            .map(|f| f as i64)
                    })
                    .ok_or("Invalid audio_sync_offset_ms")?;
                if !(-60_000..=60_000).contains(&ms) {
                    return Err("audio_sync_offset_ms must be within -60000..=60000 ms".into());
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
        let audio_bit_depth = match uint("audio_bit_depth")? {
            None | Some(0) | Some(16) => 16u16,
            Some(24) => 24u16,
            Some(other) => {
                return Err(format!(
                    "Invalid audio_bit_depth {other} (expected 16 or 24)"
                ));
            }
        };
        let accelerator = match fields.get("accelerator") {
            None => AcceleratorChoice::Auto,
            Some(v) => AcceleratorChoice::parse(v.as_str().ok_or("Invalid accelerator")?)?,
        };

        let method = match fields.get("interpolation").map(Value::as_str) {
            None | Some(Some("motion")) => Interpolation::Motion,
            Some(Some("blend")) => Interpolation::Blend,
            _ => return Err("Unknown interpolation method".into()),
        };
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
            target_fps,
            cfr,
            keyframe_interval,
            bit_depth,
            chroma,
            preserve_alpha,
            audio_mode,
            audio_resync,
            audio_sync_offset_ms,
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
    dedicated_bytes: Option<u64>,
    shared_bytes: Option<u64>,
    unified_memory: bool,
}

impl DiscoveredComputeDevice {
    fn to_json(&self) -> Value {
        json!({
            "id": self.route_id,
            "raw_id": self.id,
            "name": self.name,
            "backend": self.backend,
            "dedicated_bytes": self.dedicated_bytes,
            "shared_bytes": self.shared_bytes,
            "unified_memory": self.unified_memory,
        })
    }
}

#[derive(Clone)]
struct CachedAccelProbe {
    devices: Vec<DiscoveredComputeDevice>,
    gpu_devices: Vec<DiscoveredComputeDevice>,
    npu_devices: Vec<DiscoveredComputeDevice>,
    discovered_ids: Vec<String>,
}

fn discover_accelerators_cached() -> &'static CachedAccelProbe {
    static PROBE: OnceLock<CachedAccelProbe> = OnceLock::new();
    PROBE.get_or_init(|| {
        let report = disc_os_ffi::compute::probe();
        let mut devices = Vec::new();
        let mut gpu_devices = Vec::new();
        let mut npu_devices = Vec::new();
        for dev in &report.devices {
            let backend = dev.backend.as_str();
            let verified = match backend {
                "gpu" => report.gpu.is_ok(),
                "npu" => report.npu.is_ok(),
                _ => false,
            };
            if !verified {
                continue;
            }
            let ded = dev.dedicated_bytes.unwrap_or(0);
            let shr = dev.shared_bytes.unwrap_or(0);
            let unified_memory = ded == 0 && shr > 0;
            let route_id = format!("{}:{}", dev.backend, dev.id);
            let entry = DiscoveredComputeDevice {
                id: dev.id.clone(),
                route_id,
                name: dev.name.clone(),
                backend: dev.backend.clone(),
                dedicated_bytes: dev.dedicated_bytes,
                shared_bytes: dev.shared_bytes,
                unified_memory,
            };
            if backend == "gpu" {
                gpu_devices.push(entry.clone());
            } else if backend == "npu" {
                npu_devices.push(entry.clone());
            }
            devices.push(entry);
        }
        // Fallback metadata entry if probe verified a backend without populating DeviceInfo rows.
        if report.gpu.is_ok() && gpu_devices.is_empty() {
            let name = report.gpu.clone().unwrap_or_else(|_| "GPU".into());
            let entry = DiscoveredComputeDevice {
                id: "0".into(),
                route_id: "gpu:0".into(),
                name,
                backend: "gpu".into(),
                dedicated_bytes: None,
                shared_bytes: None,
                unified_memory: false,
            };
            gpu_devices.push(entry.clone());
            devices.push(entry);
        }
        if report.npu.is_ok() && npu_devices.is_empty() {
            let name = report.npu.clone().unwrap_or_else(|_| "NPU".into());
            let entry = DiscoveredComputeDevice {
                id: "0".into(),
                route_id: "npu:0".into(),
                name,
                backend: "npu".into(),
                dedicated_bytes: None,
                shared_bytes: None,
                unified_memory: true,
            };
            npu_devices.push(entry.clone());
            devices.push(entry);
        }
        let discovered_ids: Vec<String> = devices.iter().map(|d| d.route_id.clone()).collect();
        CachedAccelProbe {
            devices,
            gpu_devices,
            npu_devices,
            discovered_ids,
        }
    })
}

/// Topology-aware concurrent multi-device schedule across all eligible
/// discovered GPUs and NPUs with deterministic per-dispatch fallback.
struct AccelRoutePlan {
    scheduled_devices: Vec<DiscoveredComputeDevice>,
    discovered_devices: Vec<DiscoveredComputeDevice>,
    discovered_ids: Vec<String>,
    min_pixels: usize,
    uses_npu: bool,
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

fn resolve_hw_smoother(choice: AcceleratorChoice) -> AccelRoutePlan {
    let probe = discover_accelerators_cached();
    let discovered_devices = probe.devices.clone();
    let discovered_ids = probe.discovered_ids.clone();
    const MIN_PIXELS: usize = 256;

    match choice {
        AcceleratorChoice::Cpu => AccelRoutePlan {
            scheduled_devices: Vec::new(),
            discovered_devices,
            discovered_ids,
            min_pixels: MIN_PIXELS,
            uses_npu: false,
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
                    uses_npu: false,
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
                    uses_npu: false,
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
                    uses_npu: true,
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
                    uses_npu: false,
                    fallback_used: true,
                    fallback_reason: Some("requested NPU unavailable; executed on multicore CPU".into()),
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
                    uses_npu: false,
                    fallback_used: false,
                    fallback_reason: None,
                    rr_cursor: AtomicUsize::new(0),
                };
            }
            // Schedule ALL eligible discovered GPUs and NPUs concurrently in
            // topology order rather than holding secondary accelerators idle.
            let mut scheduled = Vec::with_capacity(probe.devices.len());
            let max_len = probe.gpu_devices.len().max(probe.npu_devices.len());
            for i in 0..max_len {
                if let Some(g) = probe.gpu_devices.get(i) {
                    scheduled.push(g.clone());
                }
                if let Some(n) = probe.npu_devices.get(i) {
                    scheduled.push(n.clone());
                }
            }
            let uses_npu = scheduled.iter().any(|d| d.backend == "npu");
            AccelRoutePlan {
                scheduled_devices: scheduled,
                discovered_devices,
                discovered_ids,
                min_pixels: MIN_PIXELS,
                uses_npu,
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
    unified_memory: bool,
    dispatches: u64,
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

/// RAII guard that unlinks an in-progress output file if execution fails or is
/// refused mid-stream so no truncated/violating output file is left behind.
struct OutputFileGuard<'a> {
    path: &'a Path,
    committed: bool,
}

impl<'a> OutputFileGuard<'a> {
    fn new(path: &'a Path) -> Self {
        Self {
            path,
            committed: false,
        }
    }

    fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for OutputFileGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(self.path);
        }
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
    bytes_computed: AtomicU64,
    bytes_written: AtomicU64,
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
            bytes_computed: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            per_device: Mutex::new(BTreeMap::new()),
            working_set: WorkingSetTracker::new(),
        }
    }

    fn record_device_dispatch(
        &self,
        dev: &DiscoveredComputeDevice,
        upload_bytes: u64,
        download_bytes: u64,
    ) {
        let transfers = u64::from(upload_bytes > 0) + u64::from(download_bytes > 0);
        let xfer_bytes = upload_bytes.saturating_add(download_bytes);
        self.accelerator_dispatches.fetch_add(1, Ordering::Relaxed);
        self.host_device_transfers
            .fetch_add(transfers, Ordering::Relaxed);
        self.host_device_transfer_bytes
            .fetch_add(xfer_bytes, Ordering::Relaxed);
        self.bytes_computed
            .fetch_add(xfer_bytes, Ordering::Relaxed);
        let mut map = self
            .per_device
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = map
            .entry(dev.route_id.clone())
            .or_insert_with(|| DeviceExecStats {
                name: dev.name.clone(),
                backend: dev.backend.clone(),
                unified_memory: dev.unified_memory,
                dispatches: 0,
                host_device_transfers: 0,
                transfer_bytes: 0,
            });
        entry.dispatches = entry.dispatches.saturating_add(1);
        entry.host_device_transfers = entry.host_device_transfers.saturating_add(transfers);
        entry.transfer_bytes = entry.transfer_bytes.saturating_add(xfer_bytes);
    }

    fn total_bytes_processed(&self) -> u64 {
        self.bytes_read
            .load(Ordering::Relaxed)
            .saturating_add(self.bytes_computed.load(Ordering::Relaxed))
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
                "unified_memory": st.unified_memory,
                "dispatches": st.dispatches,
                "host_device_transfers": st.host_device_transfers,
                "transfer_bytes": st.transfer_bytes,
            }));
        }
        (
            primary.map(|(_, id, name, backend)| (id, name, backend)),
            rows,
        )
    }
}

fn hw_smooth_1d(
    plan: &AccelRoutePlan,
    telemetry: &RemapExecTelemetry,
    src: &[f64],
    width: u32,
    height: u32,
) -> Option<Vec<f64>> {
    const HORIZ_KERNEL: [f32; 9] = [0.0, 0.0, 0.0, 0.25, 0.5, 0.25, 0.0, 0.0, 0.0];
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
    let upload_bytes = (input_f32.len() * size_of::<f32>()) as u64;
    let _scratch_lease = telemetry.working_set.lease(upload_bytes.saturating_mul(2));

    let n = plan.scheduled_devices.len();
    let start_idx = plan.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
    for offset in 0..n {
        let dev = &plan.scheduled_devices[(start_idx + offset) % n];
        let _job_guard = JobDeviceGuard::set(dev.route_id.clone());
        let use_npu = dev.backend == "npu";
        if let Ok(out) =
            disc_os_ffi::compute::convolve(use_npu, &input_f32, w, h, 1, 1, &HORIZ_KERNEL)
        {
            let download_bytes = (out.len() * size_of::<f32>()) as u64;
            telemetry.record_device_dispatch(dev, upload_bytes, download_bytes);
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
    fn create_from_samples(track: &Soundtrack, offset_ms: i64) -> Result<Self, String> {
        static SPOOL_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SPOOL_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "disc-lib-remap-audio-spool-{}-{seq}.f32",
            std::process::id()
        ));
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| format!("Cannot create audio spool: {e}"))?;
        let mut writer = BufWriter::with_capacity(32 * 1024, file);
        let ch = track.channels.max(1);
        let shift_frames = if offset_ms != 0 && track.sample_rate > 0 {
            ((offset_ms.unsigned_abs() * u64::from(track.sample_rate) + 500) / 1000) as usize
        } else {
            0
        };
        let mut written_samples = 0usize;
        if offset_ms > 0 && shift_frames > 0 {
            let silence = vec![0u8; 4096 * 4];
            let mut rem_samples = shift_frames * ch;
            while rem_samples > 0 {
                let n = rem_samples.min(4096);
                writer
                    .write_all(&silence[..n * 4])
                    .map_err(|e| format!("Cannot write audio spool silence: {e}"))?;
                written_samples += n;
                rem_samples -= n;
            }
        }
        let start_idx = if offset_ms < 0 && shift_frames > 0 {
            (shift_frames * ch).min(track.samples.len().saturating_sub(ch))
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
        Ok(Self {
            meta: RetimedAudioMeta {
                sample_rate: track.sample_rate,
                channels: ch,
                frames: written_samples / ch,
                language: track.language,
                name: track.name.clone(),
            },
            path,
        })
    }

    /// Stream-resample `track` along `layout` directly into a disk spool in
    /// bounded 4096-frame (~32 KiB) chunks so full retimed output PCM is never
    /// materialized in RAM when disk spooling is active.
    fn create_streaming_resample(
        track: &Soundtrack,
        layout: &RampLayout,
        offset_ms: i64,
    ) -> Result<(Self, u64), String> {
        static SPOOL_SEQ: AtomicU64 = AtomicU64::new(100_000);
        let seq = SPOOL_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "disc-lib-remap-audio-spool-{}-{seq}.f32",
            std::process::id()
        ));
        let rate = f64::from(track.sample_rate.max(1));
        let ch = track.channels.max(1);
        let in_frames = track.frames();
        if in_frames == 0 {
            return Err("Empty soundtrack".into());
        }
        let out_frames = frame_count(layout, rate)?;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| format!("Cannot create audio spool: {e}"))?;
        let mut writer = BufWriter::with_capacity(32 * 1024, file);
        let shift_frames = if offset_ms != 0 && track.sample_rate > 0 {
            ((offset_ms.unsigned_abs() * u64::from(track.sample_rate) + 500) / 1000) as usize
        } else {
            0
        };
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
        let max_in = (in_frames - 1) as f64;
        let mut raw_buf = Vec::with_capacity(4096 * ch * 4);
        let mut f_idx = start_frame;
        while f_idx < out_frames {
            let end = (f_idx + 4096).min(out_frames);
            raw_buf.clear();
            for out_f in f_idx..end {
                let out_t = out_f as f64 / rate;
                let src_t = layout.source_at(out_t).map_or(0.0, |m| m.source_time);
                let src_pos = (src_t * rate).clamp(0.0, max_in);
                let i0 = src_pos.floor() as usize;
                let i1 = (i0 + 1).min(in_frames - 1);
                let frac = (src_pos - i0 as f64) as f32;
                let base0 = i0 * ch;
                let base1 = i1 * ch;
                for c in 0..ch {
                    let s0 = track.samples[base0 + c];
                    let s1 = track.samples[base1 + c];
                    let sample = s0 + (s1 - s0) * frac;
                    raw_buf.extend_from_slice(&sample.to_le_bytes());
                }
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
        Ok((
            Self {
                meta: RetimedAudioMeta {
                    sample_rate: track.sample_rate,
                    channels: ch,
                    frames: written_frames,
                    language: track.language,
                    name: track.name.clone(),
                },
                path,
            },
            out_bytes,
        ))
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

    fn load_track_full(&self, track_idx: usize) -> Result<Soundtrack, String> {
        match self {
            Self::Memory(v) => Ok(v[track_idx].clone()),
            Self::DiskSpool(v) => {
                let meta = &v[track_idx].meta;
                let mut samples = Vec::with_capacity(meta.frames * meta.channels);
                self.stream_track(track_idx, 4096, |chunk| {
                    samples.extend_from_slice(chunk);
                    Ok(())
                })?;
                let mut s = Soundtrack::new(meta.sample_rate, meta.channels, samples);
                s.language = meta.language;
                s.name = meta.name.clone();
                Ok(s)
            }
        }
    }
}

fn frame_count(layout: &RampLayout, rate: f64) -> Result<usize, String> {
    let count = (layout.output_duration() * rate).ceil();
    if !count.is_finite() || count < 1.0 || count >= usize::MAX as f64 {
        return Err("Output duration overflow".into());
    }
    Ok(count as usize)
}

/// Retime a soundtrack within the active R16 memory budget. Checks full working
/// set BEFORE allocation and batches channels so peak scratch never exceeds
/// the resident ceiling.
fn soundtrack(
    input: Soundtrack,
    layout: &RampLayout,
    mode: AudioStretchMode,
    accelerator: AcceleratorChoice,
) -> Result<Soundtrack, String> {
    soundtrack_with_budget(input, layout, mode, accelerator, None)
}

fn soundtrack_with_budget(
    mut input: Soundtrack,
    layout: &RampLayout,
    mode: AudioStretchMode,
    accelerator: AcceleratorChoice,
    budget_override: Option<u64>,
) -> Result<Soundtrack, String> {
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
    let out_bytes = (out_frames as u128)
        .checked_mul(channels as u128)
        .and_then(|n| n.checked_mul(size_of::<f32>() as u128))
        .ok_or("Audio output duration overflow")?;
    let single_ch_scratch = if mode == AudioStretchMode::Resample {
        0u128
    } else {
        ((in_frames as u128) + (out_frames as u128))
            .checked_mul(size_of::<f64>() as u128)
            .ok_or("Audio scratch overflow")?
    };

    let topology = resolve_topology(accelerator);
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

    if mode == AudioStretchMode::Resample {
        let mut interleaved = vec![0.0f32; out_frames * channels];
        let max_in = (in_frames - 1) as f64;
        for out_f in 0..out_frames {
            let out_t = out_f as f64 / rate;
            let src_t = layout.source_at(out_t).map_or(0.0, |m| m.source_time);
            let src_pos = (src_t * rate).clamp(0.0, max_in);
            let i0 = src_pos.floor() as usize;
            let i1 = (i0 + 1).min(in_frames - 1);
            let frac = (src_pos - i0 as f64) as f32;
            let b0 = i0 * channels;
            let b1 = i1 * channels;
            let dst = out_f * channels;
            for c in 0..channels {
                let s0 = input.samples[b0 + c];
                let s1 = input.samples[b1 + c];
                interleaved[dst + c] = s0 + (s1 - s0) * frac;
            }
        }
        input.samples = interleaved;
        return Ok(input);
    }

    let max_workers = if is_yolo {
        disc_library::memory_budget::host_cpu_cores()
    } else {
        topology.default_workers.max(1)
    };
    let batch_channels = if is_yolo {
        channels.min(max_workers).max(1)
    } else {
        let rem_for_scratch = ceiling.saturating_sub(in_bytes.saturating_add(out_bytes));
        ((rem_for_scratch / single_ch_scratch.max(1)) as usize)
            .clamp(1, channels.min(max_workers))
    };

    let mut interleaved = vec![0.0f32; out_frames * channels];
    let mut ch_start = 0usize;
    while ch_start < channels {
        let ch_end = (ch_start + batch_channels).min(channels);
        let batch_indices: Vec<usize> = (ch_start..ch_end).collect();
        let (stretched_batch, _) =
            parallel_map(&topology, "time_remap_audio", &batch_indices, |&ch| {
                let mut plane = Vec::with_capacity(in_frames);
                for f in 0..in_frames {
                    plane.push(f64::from(input.samples[f * channels + ch]));
                }
                stretch_audio_layout(&plane, rate, layout, out_frames, mode)
            });
        for (offset, plane_res) in stretched_batch.into_iter().enumerate() {
            let ch = ch_start + offset;
            let plane = plane_res.map_err(|e| e.to_string())?;
            for (f, &sample) in plane.iter().enumerate() {
                interleaved[f * channels + ch] = sample as f32;
            }
        }
        ch_start = ch_end;
    }
    input.samples = interleaved;
    Ok(input)
}

fn downsample_mono_2khz(sound: &Soundtrack) -> Vec<f64> {
    if sound.channels == 0 || sound.sample_rate == 0 || sound.frames() == 0 {
        return Vec::new();
    }
    let in_frames = sound.frames();
    let out_frames = ((in_frames as u64 * 2000) / u64::from(sound.sample_rate)).max(1) as usize;
    let ratio = f64::from(sound.sample_rate) / 2000.0;
    let mut out = Vec::with_capacity(out_frames);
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
    out
}

fn compute_resync_offset_ms_from_preview(
    options: &Options,
    primary_2k: Option<&[f64]>,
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
            let ref_2k = downsample_mono_2khz(ref_track);
            let common = target_2k.len().min(ref_2k.len());
            if common >= 64 {
                let max_lag = (common / 2).clamp(1, 2000 * 5);
                let (lag_samples, confidence) =
                    gcc_phat_lag(&target_2k[..common], &ref_2k[..common], max_lag);
                if confidence > 1.5 && lag_samples.is_finite() {
                    let measured_ms = (lag_samples * 1000.0 / 2000.0).round() as i64;
                    total_ms = total_ms.saturating_add(measured_ms);
                }
            }
        }
    }
    Ok(total_ms)
}

fn compute_resync_offset_ms(
    options: &Options,
    tracks: &[Soundtrack],
) -> Result<i64, String> {
    let preview = tracks.first().map(downsample_mono_2khz);
    compute_resync_offset_ms_from_preview(options, preview.as_deref())
}

fn apply_audio_sync_shift(mut track: Soundtrack, offset_ms: i64) -> Soundtrack {
    if offset_ms == 0 || track.channels == 0 || track.sample_rate == 0 {
        return track;
    }
    let ch = track.channels;
    let shift_frames =
        ((offset_ms.unsigned_abs() * u64::from(track.sample_rate) + 500) / 1000) as usize;
    if shift_frames == 0 {
        return track;
    }
    if offset_ms > 0 {
        let mut shifted = vec![0.0f32; shift_frames * ch + track.samples.len()];
        shifted[shift_frames * ch..].copy_from_slice(&track.samples);
        track.samples = shifted;
    } else {
        let drop_samples = (shift_frames * ch).min(track.samples.len().saturating_sub(ch));
        track.samples.drain(..drop_samples);
    }
    track
}

pub(super) fn audio(x: &Value, input: Soundtrack) -> Result<Value, String> {
    let start = Instant::now();
    let options = Options::parse(x.as_object().ok_or("Expected a JSON object")?)?;
    let layout = options.layout(input.duration())?;
    let topology = resolve_topology(options.accelerator);
    let in_bytes = (input.samples.len() * size_of::<f32>()) as u64;
    let in_frames = input.frames();
    let out_frames = frame_count(&layout, f64::from(input.sample_rate))?;
    let single_ch_scratch = ((in_frames + out_frames) * size_of::<f64>()) as u64;
    let mut retimed = soundtrack(input, &layout, options.audio_mode, options.accelerator)?;
    let offset_ms = compute_resync_offset_ms(&options, std::slice::from_ref(&retimed))?;
    retimed = apply_audio_sync_shift(retimed, offset_ms);
    let out_bytes = (retimed.samples.len() * size_of::<f32>()) as u64;
    let measured_peak = in_bytes
        .saturating_add(out_bytes)
        .saturating_add(single_ch_scratch);
    let (proc_ws, proc_peak_ws) = disc_os_ffi::fs::process_memory_usage().unwrap_or((0, 0));
    let cpu_name = cpu_device_name();
    let mut exec = json!({
        "device_id": "cpu:0",
        "device_name": cpu_name,
        "engine": "owned-time-remap-audio-cpu",
        "accelerator_requested": options.accelerator.key(),
        "discovered_accelerators": [],
        "discovered_devices": [],
        "executed_devices": [{
            "id": "cpu:0",
            "name": cpu_name,
            "backend": "cpu",
            "unified_memory": true,
            "dispatches": 1,
            "host_device_transfers": 0,
            "transfer_bytes": 0
        }],
        "workers": topology.default_workers.min(retimed.channels.max(1)),
        "simd_tier": detect_simd_tier(),
        "residency": "chunked-channel-streaming",
        "audio_residency": "in-memory",
    });
    if let Some(map) = exec.as_object_mut() {
        map.insert("memory_policy".into(), json!(memory_policy_key(topology.memory.policy)));
        map.insert("memory_ceiling_bytes".into(), json!(topology.memory.resident_ceiling_bytes));
        map.insert("planned_working_set_bytes".into(), json!(measured_peak));
        map.insert("peak_working_set_bytes".into(), json!(measured_peak));
        map.insert("process_working_set_bytes".into(), json!(proc_ws));
        map.insert("process_peak_working_set_bytes".into(), json!(proc_peak_ws));
        map.insert("bytes_read".into(), json!(in_bytes));
        map.insert("bytes_computed".into(), json!(in_bytes.saturating_add(out_bytes)));
        map.insert("bytes_written".into(), json!(out_bytes));
        map.insert("bytes_processed".into(), json!(in_bytes.saturating_add(out_bytes)));
        map.insert("host_device_transfers".into(), json!(0));
        map.insert("host_device_transfer_bytes".into(), json!(0));
        map.insert("accelerator_dispatches".into(), json!(0));
        map.insert("fallback_used".into(), json!(false));
        map.insert("fallback_reason".into(), Value::Null);
        map.insert("elapsed_us".into(), json!(start.elapsed().as_micros() as u64));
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

fn resolve_video_codec(
    options: &Options,
    container: VideoContainer,
    src_bit_depth: u8,
    src_chroma: ChromaSubsampling,
    src_has_alpha: bool,
    src_color: ColorMetadata,
) -> Result<(VideoCodecChoice, u8, ChromaSubsampling, bool), String> {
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
                if container == VideoContainer::Avi && options.bit_depth == Some(16) {
                    return Err(
                        "AVI uncompressed DIB RGBA is 8-bit per channel; for 16-bit RGBA+Alpha use MOV (.mov) or MKV (.mkv)"
                            .into(),
                    );
                }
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

    match codec {
        VideoCodecChoice::Vp8 => {
            if container != VideoContainer::WebM {
                return Err("VP8 video codec requires WebM (.webm) container".into());
            }
            if options.bit_depth.is_some_and(|bd| bd > 8) {
                return Err(
                    "VP8 supports 8-bit 4:2:0 only; choose hevc_intra (10/12-bit), v210 (10-bit 4:2:2), yuv16 (16-bit YUV), or rgba16 (16-bit RGB+Alpha)"
                        .into(),
                );
            }
            if options.chroma.is_some_and(|c| c != ChromaSubsampling::Yuv420) {
                return Err(
                    "VP8 supports 4:2:0 chroma only; choose hevc_intra, v210, or yuv16 for 4:2:2/4:4:4"
                        .into(),
                );
            }
            Ok((codec, 8, ChromaSubsampling::Yuv420, false))
        }
        VideoCodecChoice::V210 => {
            if !matches!(
                container,
                VideoContainer::Mov | VideoContainer::Mkv | VideoContainer::Avi
            ) {
                return Err("v210 10-bit 4:2:2 codec requires MOV (.mov), MKV (.mkv), or AVI (.avi)".into());
            }
            if options.bit_depth.is_some_and(|bd| bd != 10) {
                return Err(format!(
                    "v210 is fixed 10-bit 4:2:2; cannot carry requested {}-bit depth (use yuv16 for 16-bit or hevc_intra for 8/10/12-bit)",
                    options.bit_depth.unwrap()
                ));
            }
            if options.chroma.is_some_and(|c| c != ChromaSubsampling::Yuv422) {
                return Err("v210 is fixed 4:2:2 chroma; use hevc_intra or yuv16 for 4:2:0/4:4:4".into());
            }
            Ok((codec, 10, ChromaSubsampling::Yuv422, false))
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
            Ok((codec, 16, target_chroma, false))
        }
        VideoCodecChoice::Rgba16 => {
            if !matches!(
                container,
                VideoContainer::Mov | VideoContainer::Mkv | VideoContainer::Avi
            ) {
                return Err("rgba16/b64a alpha codec requires MOV (.mov), MKV (.mkv), or AVI (.avi)".into());
            }
            if container == VideoContainer::Avi && options.bit_depth == Some(16) {
                return Err(
                    "AVI uncompressed DIB RGBA is 8-bit per channel; for 16-bit RGBA+Alpha use MOV (.mov) or MKV (.mkv)"
                        .into(),
                );
            }
            let out_bd = if container == VideoContainer::Avi { 8 } else { 16 };
            Ok((codec, out_bd, ChromaSubsampling::Yuv444, true))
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
            Ok((codec, out_bd, target_chroma, false))
        }
        VideoCodecChoice::H264 | VideoCodecChoice::H264Intra => {
            if container == VideoContainer::WebM {
                return Err("H.264 codec is not supported in WebM; use VP8 for WebM or MP4/MOV/MKV/AVI/TS/FLV for H.264".into());
            }
            if options.bit_depth.is_some_and(|bd| bd > 8) {
                return Err(format!(
                    "{} supports 8-bit 4:2:0 only (requested {}-bit); use hevc_intra (10/12-bit), v210 (10-bit 4:2:2), yuv16 (16-bit YUV), or rgba16 (16-bit RGB+Alpha)",
                    codec.key(),
                    options.bit_depth.unwrap()
                ));
            }
            if options.chroma.is_some_and(|c| c != ChromaSubsampling::Yuv420) {
                return Err(format!(
                    "{} supports 4:2:0 chroma only; use hevc_intra, v210, or yuv16 for 4:2:2/4:4:4",
                    codec.key()
                ));
            }
            Ok((codec, 8, ChromaSubsampling::Yuv420, false))
        }
        VideoCodecChoice::Auto => unreachable!(),
    }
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
        RateControlChoice::Crf => RateControlMode::Crf {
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
            RateControlMode::Crf {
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
                        writer.set_audio_frame_samples(idx, sample.samples_per_channel as u32);
                        writer.write_audio_sample(idx, &sample.data)?;
                    }
                    Ok(())
                })?;
                for sample in stream.finish() {
                    writer.set_audio_frame_samples(idx, sample.samples_per_channel as u32);
                    writer.write_audio_sample(idx, &sample.data)?;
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
                    let spc = (chunk.len() / ch) as u32;
                    let mut raw = Vec::with_capacity(chunk.len() * usize::from(bits / 8));
                    if bits == 24 {
                        for &s in chunk {
                            let v = (f64::from(s.clamp(-1.0, 1.0)) * 8_388_607.0).round() as i32;
                            let be = v.to_be_bytes();
                            raw.extend_from_slice(&be[1..4]);
                        }
                    } else {
                        for &s in chunk {
                            let v = (f64::from(s.clamp(-1.0, 1.0)) * 32_767.0).round() as i16;
                            raw.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    writer.write_audio_sample_with_duration(idx, &raw, spc)?;
                    Ok(())
                })?;
            }
        }
        AudioCodecChoice::Alac => {
            let mut encoded_tracks = Vec::with_capacity(metas.len());
            for (t_idx, meta) in metas.iter().enumerate() {
                let track = audio_store.load_track_full(t_idx)?;
                let pcm_track = PcmTrack {
                    sample_rate: track.sample_rate,
                    channels: track.channels,
                    samples: track.samples,
                    language: track.language,
                    name: track.name,
                };
                let (cookie, packets) = alac::encode_alac_packets(&pcm_track)?;
                let idx = writer.add_audio(AudioTrackSpec::alac(
                    &meta.name,
                    meta.language,
                    meta.sample_rate,
                    meta.channels as u16,
                    cookie,
                ));
                encoded_tracks.push((idx, packets));
            }
            for (idx, packets) in encoded_tracks {
                for (pkt, dur) in packets {
                    writer.write_audio_sample_with_duration(idx, &pkt, dur)?;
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
                    for (frame, spc) in enc.push_f32(chunk)? {
                        writer.set_audio_frame_samples(idx, spc);
                        writer.write_audio_sample(idx, &frame)?;
                    }
                    Ok(())
                })?;
                for (frame, spc) in enc.flush()? {
                    writer.set_audio_frame_samples(idx, spc);
                    writer.write_audio_sample(idx, &frame)?;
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

#[allow(clippy::too_many_arguments)]
fn render_chunk(
    reader: &mut PrecisionVideoReader,
    chunk: &[FrameSample],
    use_yuv_space: bool,
    out_bit_depth: u8,
    out_chroma: ChromaSubsampling,
    color: ColorMetadata,
    method: Interpolation,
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
    let groups: Vec<&[FrameSample]> = remapped
        .chunk_by(|a, b| a.source_frame == b.source_frame)
        .collect();
    let has_motion = method == Interpolation::Motion && chunk.iter().any(|s| s.fraction > 0.0);
    let motion_scratch_est = if has_motion {
        let pixels = (reader.header().width as u64).saturating_mul(reader.header().height as u64);
        let active_w = topology.default_workers.min(groups.len().max(1)) as u64;
        pixels.saturating_mul(128).saturating_mul(active_w)
    } else {
        0
    };

    if use_yuv_space {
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
        let _src_lease = telemetry.working_set.lease(local_bytes);
        let _motion_lease = telemetry.working_set.lease(motion_scratch_est);
        let (rendered, _) = parallel_map(topology, "time_remap_yuv", &groups, |group| {
            let smoother_fn =
                |buf: &[f64], w: u32, h: u32| hw_smooth_1d(accel_plan, telemetry, buf, w, h);
            let smoother: Option<PyramidSmoother<'_>> =
                if accel_plan.scheduled_devices.is_empty() {
                    None
                } else {
                    Some(&smoother_fn)
                };
            render_yuv_samples_with_smoother(&local_yuv, group, method, motion, smoother)
        });
        let mut out = Vec::with_capacity(chunk.len());
        let mut out_bytes = 0u64;
        for group in rendered {
            for pic in group.map_err(|e| e.to_string())? {
                out_bytes = out_bytes.saturating_add(yuv_picture_bytes(&pic));
                out.push(pic);
            }
        }
        telemetry
            .working_set
            .observe_peak_with_extra(reader.cache_resident_bytes().saturating_add(out_bytes));
        telemetry
            .bytes_computed
            .fetch_add(local_bytes.saturating_add(out_bytes), Ordering::Relaxed);
        Ok(RenderedChunk::Yuv(out))
    } else {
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
        let _src_lease = telemetry.working_set.lease(local_bytes);
        let _motion_lease = telemetry.working_set.lease(motion_scratch_est);
        let (rendered, _) = parallel_map(topology, "time_remap_rgb", &groups, |group| {
            let smoother_fn =
                |buf: &[f64], w: u32, h: u32| hw_smooth_1d(accel_plan, telemetry, buf, w, h);
            let smoother: Option<PyramidSmoother<'_>> =
                if accel_plan.scheduled_devices.is_empty() {
                    None
                } else {
                    Some(&smoother_fn)
                };
            render_samples_with_smoother(&local_rgb, group, method, motion, smoother)
        });
        let mut out = Vec::with_capacity(chunk.len());
        let mut out_bytes = 0u64;
        for group in rendered {
            for pic in group.map_err(|e| e.to_string())? {
                out_bytes = out_bytes.saturating_add(rgb16_picture_bytes(&pic));
                out.push(pic);
            }
        }
        telemetry
            .working_set
            .observe_peak_with_extra(reader.cache_resident_bytes().saturating_add(out_bytes));
        telemetry
            .bytes_computed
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
    samples: &[FrameSample],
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
            motion,
            topology,
            accel_plan,
            telemetry,
        )?;
        for i in 0..chunk.len() {
            let (p1_bits, p1_qp, luma8) = match &mut p1_enc {
                Pass1Encoder::H264(enc) => {
                    let (y, u, v) = rendered_to_yuv420p8_frame(&rendered, i, color);
                    let pts = (frame_idx as u128 * 1_000_000 * u128::from(out_fps.1)
                        / u128::from(out_fps.0)) as u64;
                    let force_key = frame_idx == 0 || video_codec == VideoCodecChoice::H264Intra;
                    let (coded, _) = enc.encode_yuv420p(topology, &y, &u, &v, pts, force_key);
                    ((coded.avcc_sample.len() as f64) * 8.0, coded.qp_used, y)
                }
                Pass1Encoder::Hevc(enc) => {
                    let yuv = rendered_to_yuv_frame(&rendered, i, out_bit_depth, out_chroma, color);
                    let (sample, qp_used) = enc.encode_idr_hvcc_rc(&yuv)?;
                    let shift = out_bit_depth.saturating_sub(8);
                    let y8: Vec<u8> = yuv.y().iter().map(|&v| (v >> shift) as u8).collect();
                    ((sample.len() as f64) * 8.0, qp_used, y8)
                }
                Pass1Encoder::Vp8(enc) => {
                    let (y, u, v) = rendered_to_yuv420p8_frame(&rendered, i, color);
                    let sample = enc.encode_keyframe(&y, &u, &v);
                    ((sample.len() as f64) * 8.0, enc.last_qp(), y)
                }
            };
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
    let mut src_rate = f64::from(header.fps.0) / f64::from(header.fps.1);
    let mut out_fps = options.target_fps.unwrap_or(header.fps);
    let mut out_rate = f64::from(out_fps.0) / f64::from(out_fps.1);

    let (video_codec, out_bit_depth, out_chroma, out_alpha) = resolve_video_codec(
        &options,
        container,
        header.bit_depth,
        header.chroma,
        header.has_alpha,
        header.color,
    )?;
    let effective_rc = validate_codec_rate_control(&options, video_codec)?;
    let audio_codec = resolve_audio_codec(&options, container, video_codec)?;

    let mut duration = header.frame_count as f64 / src_rate;
    let mut layout = options.layout(duration)?;
    let mut count = frame_count(&layout, out_rate)?;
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

    let mut samples = sample_frames(&layout, header.frame_count as u64, src_rate, out_rate)
        .map_err(|e| e.to_string())?;
    let mut topology = resolve_topology(options.accelerator);
    let is_yolo = topology.memory.policy == MemoryPolicy::Yolo;
    let ceiling = u128::from(topology.memory.resident_ceiling_bytes);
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
    let sample_table_bytes = (samples.len() as u128) * (size_of::<FrameSample>() as u128);
    let encoder_state_bytes = (pixels as u128) * 6;
    let has_motion =
        options.method == Interpolation::Motion && samples.iter().any(|s| s.fraction > 0.0);
    let motion_per_worker: u128 = if has_motion {
        (pixels as u128) * 128
    } else {
        0
    };
    let dur_scale = if duration > 0.0 {
        (layout.output_duration() / duration).clamp(0.1, 64.0)
    } else {
        1.0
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
    let total_resident_audio_est: u128 = est_retimed_audio_per_track.iter().copied().sum();
    let mut in_memory_audio_build_peak = 0u128;
    let mut max_single_track_spool_phase = 0u128;
    let mut running_prev_tracks = 0u128;
    for (&in_b, &out_b) in header
        .audio_track_estimated_bytes
        .iter()
        .zip(est_retimed_audio_per_track.iter())
    {
        let in_u = u128::from(in_b);
        let single_track_in_mem = if options.audio_mode == AudioStretchMode::Resample {
            in_u.saturating_add(out_b)
        } else {
            // Stereo-conservative 1-channel f64 scratch: (in_frames + out_frames) * 8 <= in_u + out_b.
            let scratch_1ch = in_u.saturating_add(out_b);
            in_u.saturating_add(out_b).saturating_add(scratch_1ch)
        };
        let single_track_spool = if options.audio_mode == AudioStretchMode::Resample {
            // Streaming chunked resample writes directly to disk with ~32 KiB working chunk.
            in_u.saturating_add(64 * 1024)
        } else {
            single_track_in_mem
        };
        in_memory_audio_build_peak =
            in_memory_audio_build_peak.max(running_prev_tracks.saturating_add(single_track_in_mem));
        max_single_track_spool_phase = max_single_track_spool_phase.max(single_track_spool);
        running_prev_tracks = running_prev_tracks.saturating_add(out_b);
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
                .min(u128::from(u64::MAX)) as u64;
            (chunk_c, header.frame_count.max(2), planned, "bounded-resident")
        };

    // 3. Open bounded streaming reader and resolve R20 accelerator route + single NPU scope.
    let mut reader = PrecisionVideoReader::open(Path::new(source), reader_cache_frames)?;
    if !header.supports_streaming
        && (reader.header().frame_count != header.frame_count || reader.header().fps != header.fps)
    {
        header = reader.header().clone();
        src_rate = f64::from(header.fps.0) / f64::from(header.fps.1.max(1));
        out_fps = options.target_fps.unwrap_or(header.fps);
        out_rate = f64::from(out_fps.0) / f64::from(out_fps.1.max(1));
        duration = header.frame_count as f64 / src_rate;
        layout = options.layout(duration)?;
        count = frame_count(&layout, out_rate)?;
        samples = sample_frames(&layout, header.frame_count as u64, src_rate, out_rate)
            .map_err(|e| e.to_string())?;
        if is_yolo {
            chunk_frames = count.max(1);
        } else {
            let actual_audio_est = u128::from(header.estimated_audio_bytes);
            let actual_sample_table = (samples.len() as u128) * (size_of::<FrameSample>() as u128);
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
                .min(u128::from(u64::MAX)) as u64;
        }
    }
    let mut motion = MotionSettings::for_picture(width, height);
    motion.refinements = options.refinements.unwrap_or(motion.refinements);
    motion.search_radius = options.search_radius.unwrap_or(motion.search_radius);
    motion.window_radius = options.window_radius.unwrap_or(motion.window_radius);

    let accel_plan = resolve_hw_smoother(options.accelerator);
    let _npu_session = if accel_plan.uses_npu {
        Some(disc_os_ffi::compute::npu_session_scope())
    } else {
        None
    };
    let telemetry = RemapExecTelemetry::new();
    let _sample_table_lease = telemetry
        .working_set
        .lease(sample_table_bytes.min(u128::from(u64::MAX)) as u64);

    // 4. Retime audio tracks sequentially within R16 budget and apply resync.
    //    When `spool_audio_to_disk` is active, each retimed track is written to
    //    an auto-cleaned disk spool and dropped from RAM BEFORE Pass 1 & video
    //    encoding so resident audio never overlaps the video working set uncounted.
    let track_budget_opt = if is_yolo {
        None
    } else {
        Some(topology.memory.resident_ceiling_bytes)
    };
    let audio_store = if header.audio_tracks == 0 {
        RetimedAudioStore::Memory(Vec::new())
    } else if spool_audio_to_disk {
        let mut spooled = Vec::with_capacity(header.audio_tracks);
        let mut sync_ms_resolved: Option<i64> = None;
        for t_idx in 0..header.audio_tracks {
            let raw_track = reader.read_audio_track(t_idx, track_budget_opt)?;
            let in_bytes = (raw_track.samples.len() * size_of::<f32>()) as u64;
            let raw_lease = telemetry.working_set.lease(in_bytes);
            if options.audio_mode == AudioStretchMode::Resample && options.sync_reference.is_none()
            {
                let effective_sync = match sync_ms_resolved {
                    Some(ms) => ms,
                    None => {
                        let ms = compute_resync_offset_ms_from_preview(&options, None)?;
                        sync_ms_resolved = Some(ms);
                        ms
                    }
                };
                let chunk_lease = telemetry.working_set.lease(64 * 1024);
                let (spool, out_bytes) = SpooledAudioTrack::create_streaming_resample(
                    &raw_track,
                    &layout,
                    effective_sync,
                )?;
                drop(chunk_lease);
                drop(raw_track);
                drop(raw_lease);
                telemetry
                    .bytes_computed
                    .fetch_add(in_bytes.saturating_add(out_bytes), Ordering::Relaxed);
                spooled.push(spool);
            } else {
                let retimed = soundtrack_with_budget(
                    raw_track,
                    &layout,
                    options.audio_mode,
                    options.accelerator,
                    track_budget_opt,
                )?;
                drop(raw_lease);
                let out_bytes = (retimed.samples.len() * size_of::<f32>()) as u64;
                let retimed_lease = telemetry.working_set.lease(out_bytes);
                telemetry
                    .bytes_computed
                    .fetch_add(in_bytes.saturating_add(out_bytes), Ordering::Relaxed);
                let effective_sync = match sync_ms_resolved {
                    Some(ms) => ms,
                    None => {
                        let preview = downsample_mono_2khz(&retimed);
                        let ms = compute_resync_offset_ms_from_preview(&options, Some(&preview))?;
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
            let raw_track = reader.read_audio_track(t_idx, rem_budget)?;
            let in_bytes = (raw_track.samples.len() * size_of::<f32>()) as u64;
            let raw_lease = telemetry.working_set.lease(in_bytes);
            let retimed = soundtrack_with_budget(
                raw_track,
                &layout,
                options.audio_mode,
                options.accelerator,
                rem_budget,
            )?;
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
                .bytes_computed
                .fetch_add(in_bytes.saturating_add(out_bytes), Ordering::Relaxed);
            tracks.push(retimed);
        }
        let effective_sync_ms = compute_resync_offset_ms(&options, &tracks)?;
        if effective_sync_ms != 0 {
            let prev_bytes = cumulative_audio_bytes;
            tracks = tracks
                .into_iter()
                .map(|track| apply_audio_sync_shift(track, effective_sync_ms))
                .collect();
            let new_bytes: u64 = tracks
                .iter()
                .map(|s| (s.samples.len() * size_of::<f32>()) as u64)
                .sum();
            telemetry.working_set.free(prev_bytes);
            telemetry.working_set.alloc(new_bytes);
        }
        RetimedAudioStore::Memory(tracks)
    };
    let resident_audio_bytes = audio_store.resident_bytes();
    let audio_residency_label = audio_store.residency_label();

    let video_frame_count = samples.len();
    let audio_frame_count = audio_store.max_frames();
    let audio_track_count = audio_store.len();
    let audio_metas = audio_store.metas();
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
            &samples,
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
    //    `OutputFileGuard` ensures any encode or strict-ceiling refusal cleans up
    //    partial output bytes and never leaves a non-compliant file behind.
    let out_guard = OutputFileGuard::new(output_path);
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
            writer.set_picture_rate(out_fps.0, out_fps.1)?;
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
                                motion,
                                &topology,
                                &accel_plan,
                                &telemetry,
                            )?;
                            for i in 0..chunk.len() {
                                if let Some(tp) = two_pass_ctrl.as_ref() {
                                    encoder.set_next_qp_override(tp.select_qp(idx));
                                }
                                let (y, u, v) =
                                    rendered_to_yuv420p8_frame(&rendered, i, header.color);
                                let pts = (idx as u128 * 1_000_000 * u128::from(out_fps.1)
                                    / u128::from(out_fps.0)) as u64;
                                let force_key =
                                    idx == 0 || video_codec == VideoCodecChoice::H264Intra;
                                let (coded, _) = encoder.encode_yuv420p_checked(
                                    &topology, &y, &u, &v, pts, force_key,
                                )?;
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
                                motion,
                                &topology,
                                &accel_plan,
                                &telemetry,
                            )?;
                            for i in 0..chunk.len() {
                                if let Some(tp) = two_pass_ctrl.as_ref() {
                                    enc.set_next_qp_override(tp.select_qp(idx));
                                }
                                let frame = rendered_to_yuv_frame(
                                    &rendered,
                                    i,
                                    out_bit_depth,
                                    out_chroma,
                                    header.color,
                                );
                                let (sample, _) = enc.encode_idr_hvcc_rc(&frame)?;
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
                                motion,
                                &topology,
                                &accel_plan,
                                &telemetry,
                            )?;
                            for i in 0..chunk.len() {
                                let frame = rendered_to_yuv_frame(
                                    &rendered,
                                    i,
                                    10,
                                    ChromaSubsampling::Yuv422,
                                    header.color,
                                );
                                let packed = pack_v210(&frame)?;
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
                                motion,
                                &topology,
                                &accel_plan,
                                &telemetry,
                            )?;
                            for i in 0..chunk.len() {
                                let frame = rendered_to_yuv_frame(
                                    &rendered,
                                    i,
                                    16,
                                    out_chroma,
                                    header.color,
                                );
                                let (_, packed) = pack_yuv16(&frame)?;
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
                                motion,
                                &topology,
                                &accel_plan,
                                &telemetry,
                            )?;
                            for i in 0..chunk.len() {
                                let pic = rendered_to_rgb16_frame(&rendered, i);
                                let packed = pack_b64a(&pic);
                                writer.write_video_sample(&packed, true)?;
                            }
                        }
                    }
                    _ => return Err("Unsupported video codec for MP4/MOV output".into()),
                }
            }
            reader.clear_cache();

            write_mp4_audio_tracks(
                &mut writer,
                &audio_store,
                audio_codec,
                audio_bitrate,
                options.audio_bit_depth,
                &telemetry,
            )?;
            writer.finish()?;
        }
        VideoContainer::Mkv
            if matches!(
                video_codec,
                VideoCodecChoice::HevcIntra
                    | VideoCodecChoice::V210
                    | VideoCodecChoice::Yuv16
                    | VideoCodecChoice::Rgba16
            ) =>
        {
            let mut enc_opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Matroska,
                header.width,
                header.height,
                out_fps,
                target_bitrate,
                audio_metas.first().map(|a| (a.sample_rate, a.channels)),
            );
            enc_opts.cfr = options.cfr;
            enc_opts.video_bit_depth = out_bit_depth;
            enc_opts.color_primaries = header.color.primaries;
            enc_opts.transfer_characteristics = header.color.transfer_characteristics;
            enc_opts.matrix_coefficients = header.color.matrix_coefficients;
            enc_opts.full_range = header.color.full_range;
            enc_opts.write_colr_nclx = true;
            enc_opts.audio_bitrate_kbps = audio_bitrate;
            enc_opts.audio_bit_depth = options.audio_bit_depth;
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
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            if let Some(tp) = two_pass_ctrl.as_ref() {
                                enc.set_next_qp_override(tp.select_qp(idx));
                            }
                            let frame = rendered_to_yuv_frame(
                                &rendered,
                                i,
                                out_bit_depth,
                                out_chroma,
                                header.color,
                            );
                            let (sample, _) = enc.encode_idr_hvcc_rc(&frame)?;
                            if let Some(tp) = two_pass_ctrl.as_mut() {
                                tp.record_frame(idx, (sample.len() as u64) * 8);
                            }
                            sink.write_video_frame(&sample, true)?;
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
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let frame = rendered_to_yuv_frame(
                                &rendered,
                                i,
                                10,
                                ChromaSubsampling::Yuv422,
                                header.color,
                            );
                            let packed = pack_v210(&frame)?;
                            sink.write_video_frame(&packed, true)?;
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
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let frame = rendered_to_yuv_frame(
                                &rendered,
                                i,
                                16,
                                out_chroma,
                                header.color,
                            );
                            let (_, packed) = pack_yuv16(&frame)?;
                            sink.write_video_frame(&packed, true)?;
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
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let pic = rendered_to_rgb16_frame(&rendered, i);
                            let packed = pack_b64a(&pic);
                            sink.write_video_frame(&packed, true)?;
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
                .map(|s| (s.sample_rate, s.channels, options.audio_bit_depth))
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
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let frame = rendered_to_yuv_frame(
                                &rendered,
                                i,
                                10,
                                ChromaSubsampling::Yuv422,
                                header.color,
                            );
                            writer.push_video_frame(&pack_v210(&frame)?)?;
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
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let frame = rendered_to_yuv_frame(
                                &rendered,
                                i,
                                16,
                                out_chroma,
                                header.color,
                            );
                            let (_, packed) = pack_yuv16(&frame)?;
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
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            let pic = rendered_to_rgb16_frame(&rendered, i);
                            writer.push_video_frame(&pack_bgra32_avi_frame(
                                &pic,
                                header.width,
                                header.height,
                            ))?;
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
                            motion,
                            &topology,
                            &accel_plan,
                            &telemetry,
                        )?;
                        for i in 0..chunk.len() {
                            if let Some(tp) = two_pass_ctrl.as_ref() {
                                encoder.set_next_qp_override(tp.select_qp(idx));
                            }
                            let (y, u, v) = rendered_to_yuv420p8_frame(&rendered, i, header.color);
                            let pts = (idx as u128 * 1_000_000 * u128::from(out_fps.1)
                                / u128::from(out_fps.0)) as u64;
                            let force_key =
                                idx == 0 || video_codec == VideoCodecChoice::H264Intra;
                            let (coded, _) = encoder.encode_yuv420p_checked(
                                &topology, &y, &u, &v, pts, force_key,
                            )?;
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
                        writer.push_audio_track(idx, sound, options.audio_bit_depth)?;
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
                            options.audio_bit_depth,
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
            enc_opts.cfr = options.cfr;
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
            enc_opts.audio_bit_depth = options.audio_bit_depth;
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
                        let (y, u, v) = rendered_to_yuv420p8_frame(&rendered, i, header.color);
                        let before_bytes = sink.segment_bytes_written();
                        sink.push_yuv420p(&y, &u, &v)?;
                        let after_bytes = sink.segment_bytes_written();
                        if let Some(tp) = two_pass_ctrl.as_mut() {
                            tp.record_frame(idx, after_bytes.saturating_sub(before_bytes) * 8);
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
                audio_store.stream_track(0, 4096, |chunk| sink.push_audio(chunk))?;
            }
            for ex_idx in 0..audio_metas.len().saturating_sub(1) {
                if ex_idx < sink.extra_audio_tracks_carried() {
                    let ch = audio_metas[ex_idx + 1].channels.max(1);
                    let _buf_lease = telemetry
                        .working_set
                        .lease((4096 * ch * size_of::<f32>()) as u64);
                    audio_store.stream_track(ex_idx + 1, 4096, |chunk| {
                        sink.push_extra_audio(ex_idx, chunk)
                    })?;
                }
            }
            let _ = sink.finish()?;
        }
    }
    out_guard.commit();
    telemetry.working_set.free(resident_audio_bytes);

    let bytes_read = reader.bytes_read();
    let bytes_written = std::fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
    telemetry.bytes_read.store(bytes_read, Ordering::Relaxed);
    telemetry.bytes_written.store(bytes_written, Ordering::Relaxed);

    let runtime_fallbacks = telemetry.runtime_fallbacks.load(Ordering::Relaxed);
    let dispatches = telemetry.accelerator_dispatches.load(Ordering::Relaxed);
    let transfers = telemetry.host_device_transfers.load(Ordering::Relaxed);
    let transfer_bytes = telemetry.host_device_transfer_bytes.load(Ordering::Relaxed);
    let bytes_computed = telemetry.bytes_computed.load(Ordering::Relaxed);
    let total_bytes = telemetry.total_bytes_processed();
    let measured_peak_ws = telemetry.working_set.peak_bytes();
    let (proc_ws, proc_peak_ws) = disc_os_ffi::fs::process_memory_usage().unwrap_or((0, 0));

    let fallback_used = accel_plan.fallback_used || runtime_fallbacks > 0;
    let fallback_reason = accel_plan.fallback_reason.or_else(|| {
        (runtime_fallbacks > 0)
            .then(|| format!("{runtime_fallbacks} accelerator dispatch(es) fell back to CPU"))
    });
    let (primary_accel, mut executed_devices) = telemetry.executed_devices_summary();
    let cpu_name = cpu_device_name();
    let cpu_row = json!({
        "id": "cpu:0",
        "name": cpu_name,
        "backend": "cpu",
        "unified_memory": true,
        "dispatches": video_frame_count.max(1),
        "host_device_transfers": 0,
        "transfer_bytes": 0,
    });
    executed_devices.push(cpu_row);

    let (effective_device_id, effective_device_name, effective_engine) =
        if let Some((id, name, backend)) = primary_accel {
            let engine = match backend.as_str() {
                "npu" => "owned-time-remap-npu-cpu",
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

    let precision = json!({
        "bit_depth": out_bit_depth,
        "chroma": out_chroma.label(),
        "alpha": out_alpha,
        "hdr": header.color.is_hdr(),
        "video_codec": video_codec.key(),
        "audio_codec": audio_codec.key(),
        "rate_control": effective_rc.key(),
    });
    let mut execution = json!({
        "device_id": effective_device_id,
        "device_name": effective_device_name,
        "engine": effective_engine,
        "accelerator_requested": options.accelerator.key(),
        "discovered_accelerators": accel_plan.discovered_ids,
        "discovered_devices": discovered_devices_json,
        "executed_devices": executed_devices,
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
        map.insert("process_working_set_bytes".into(), json!(proc_ws));
        map.insert("process_peak_working_set_bytes".into(), json!(proc_peak_ws));
        map.insert("chunk_frames".into(), json!(chunk_frames));
        map.insert("bytes_read".into(), json!(bytes_read));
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
