//! Multi-container media recording and muxing in owned Rust.
//!
//! Connects resolved runtime capture and `studio.json` output settings
//! (`output.container`, `output.video_encoder`, `output.rate_control`,
//! `output.qp_crf`, `output.video_bitrate_kbps`, `output.video_max_bitrate_kbps`,
//! `output.keyframe_interval_sec`, `output.bframes`, `output.profile`,
//! `output.encoder_preset`, `output.audio_encoder`, `output.audio_bitrate_kbps`,
//! `audio.sample_rate_hz`, `audio.bit_depth`, and `nle.*` color/aspect atoms)
//! directly to real container writers:
//!
//! - `mp4`: crash-safe fragmented MP4 during recording (`ftyp` + `moov`/`mvex` +
//!   durable `moof`/`mdat` fragments) finalized atomically to a standard
//!   faststart ISO Base Media File Format (`ftyp` + `moov` + `mdat`) on clean stop
//! - `hybrid_mp4`: crash-safe fragmented MP4 written through `crate::crash_safe_mp4`
//!   during recording (`ftyp` + `moov`/`mvex` + durable `moof`/`mdat` fragments)
//!   and atomically finalized to a faststart standard MP4 on clean stop
//! - `fmp4`: fragmented ISO Base Media File Format (`ftyp` + `moov`/`mvex` +
//!   durable `moof`/`mdat` fragments preserved on stop)
//! - `mkv`: EBML Matroska v4 (`0x1A45DFA3`, `DocType = "matroska"`, `Segment`,
//!   `Info`, `Tracks`, incremental `Cluster`/`SimpleBlock`, `Cues`)
//! - `mov`: QuickTime File Format (`ftyp qt  `, `mhlr` media handlers,
//!   `mdat` + `moov` sample tables and optional NCLX/`pasp` atoms)
//! - `ts`: ISO/IEC 13818-1 188-byte MPEG-2 Transport Stream (`0x47` sync,
//!   CRC-checked PAT/PMT, 27 MHz PCR, 90 kHz PES with Annex-B video + ADTS/AC-3 audio)
//! - `flv`: Flash Video v1 (`FLV\x01`, `onMetaData`, AVC + AAC/PCM tags)

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::crash_safe_mp4::{self, Sample as FragSample, Summary as FragSummary, Track as FragTrack};
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    ac3,
    color::{rgb24_to_yuv420p, rgb24_to_yuv420p_bt2020, rgb24_to_yuv420p_bt709},
    compute::ComputeTopology,
    vc3_mezzanine::{Vc3FrameInfo, Vc3Family, Vc3MezzanineEncoder, Vc3Picture, Vc3Settings},
    ffv1::Ffv1Encoder,
    h264::{
        analyze_frame_pass1, EncoderPreference as H264Pref, EnhancementMode, H264EncoderConfig,
        MultipassMode, MultipassStats, Pass1Analyzer, Pass1FrameStat, RateControlMode,
        RealH264Encoder, TextureCleanup, TwoPassTelemetry,
    },
    mp4::{AudioTrackSpec, Mp4Writer, SubtitleTrackSpec},
    prores::{ProResColorInfo, ProResEncoder, ProResProfile},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
    vorbis::VorbisStreamEncoder,
    vp8::Vp8Encoder,
};
use disc_library::mezzanine_codecs::{Ffv1Encoder as Ffv1IntraEncoder, ProRes422Encoder, ProResProfile as Profile422};

type R<T> = Result<T, String>;

/// Every operational recording container format supported end-to-end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingContainer {
    /// Standard faststart/indexed MP4 (`ftyp` + `moov` + `mdat`).
    Mp4,
    /// Crash-safe fragmented MP4 during recording, finalized to standard MP4 on stop.
    HybridMp4,
    /// Fragmented MP4 (`ftyp` + `moov`/`mvex` + `moof`/`mdat` fragments).
    FragmentedMp4,
    /// EBML Matroska (`.mkv`).
    Matroska,
    /// EBML WebM (`.webm`), the Matroska profile with the webm document type.
    WebM,
    /// Apple QuickTime (`.mov`).
    QuickTime,
    /// ISO/IEC 13818-1 MPEG-2 Transport Stream (`.ts`).
    MpegTs,
    /// Flash Video (`.flv`).
    Flv,
    /// Raw SMPTE ST 2019-1 VC-3 elementary stream (`.vc3`).
    Vc3,
}

impl RecordingContainer {

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mp4" => Some(Self::Mp4),
            "hybrid_mp4" | "hybrid-mp4" => Some(Self::HybridMp4),
            "fmp4" | "fragmented_mp4" => Some(Self::FragmentedMp4),
            "mkv" | "matroska" => Some(Self::Matroska),
            "webm" => Some(Self::WebM),
            "mov" | "qt" | "quicktime" => Some(Self::QuickTime),
            "ts" | "mpegts" | "mpeg-ts" | "m2ts" => Some(Self::MpegTs),
            "flv" => Some(Self::Flv),
            "vc3" | "smpte_vc3" => Some(Self::Vc3),
            _ => None,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::HybridMp4 => "hybrid_mp4",
            Self::FragmentedMp4 => "fmp4",
            Self::Matroska => "mkv",
            Self::WebM => "webm",
            Self::QuickTime => "mov",
            Self::MpegTs => "ts",
            Self::Flv => "flv",
            Self::Vc3 => "vc3",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Mp4 | Self::HybridMp4 | Self::FragmentedMp4 => "mp4",
            Self::Matroska => "mkv",
            Self::WebM => "webm",
            Self::QuickTime => "mov",
            Self::MpegTs => "ts",
            Self::Flv => "flv",
            Self::Vc3 => "vc3",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Mp4 => "Standard MP4",
            Self::HybridMp4 => "Hybrid MP4 (crash-safe fMP4 -> MP4)",
            Self::FragmentedMp4 => "Fragmented MP4 (fMP4)",
            Self::Matroska => "Matroska (MKV)",
            Self::WebM => "WebM (EBML)",
            Self::QuickTime => "QuickTime (MOV)",
            Self::MpegTs => "MPEG-TS",
            Self::Flv => "FLV",
            Self::Vc3 => "SMPTE VC-3 Elementary Stream (VC3)",
        }
    }
}

/// Inspect or recover an interrupted Hybrid MP4 recording on disk using
/// `crate::crash_safe_mp4`.
pub fn inspect_or_recover_hybrid_mp4(path: &Path, recover_in_place: bool) -> R<FragSummary> {
    if recover_in_place {
        crash_safe_mp4::recover(path)
    } else {
        crash_safe_mp4::inspect(path)
    }
}

/// Audio encoding format carried inside the recording container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingAudioCodec {
    Aac,
    Pcm,
    Flac,
    Ac3,
}

impl RecordingAudioCodec {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pcm" | "pcm_s16le" | "pcm_s24le" | "s16le" | "s24le" => Self::Pcm,
            "flac" => Self::Flac,
            "ac3" | "ac-3" => Self::Ac3,
            _ => Self::Aac,
        }
    }
}

/// Video codec carried inside the recording container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingVideoCodec {
    H264,
    /// All-Intra H.264 (keyframe_interval = 1, zero inter-frame dependency).
    H264Intra,
    /// Edit-ready All-Intra H.264 mezzanine (AVC-Intra; every picture is an independent IDR keyframe).
    AvcIntra,
    Hevc,
    /// Pure-Rust lossless AOMedia AV1 intraframe (`av01` / `av1C`).
    Av1,
    /// SMPTE RDD 36 ProRes 422 Proxy (`apco`) in QuickTime `.mov`.
    ProResProxy,
    /// SMPTE RDD 36 ProRes 422 LT (`apcs`) in QuickTime `.mov` / `.mkv`.
    ProResLt,
    /// Edit-ready 10-bit 4:2:2 intraframe mezzanine (`apcn`, SMPTE RDD 36).
    ProRes422,
    /// Edit-ready 10-bit 4:2:2 high-precision intraframe mezzanine (`apch`, SMPTE RDD 36).
    ProRes422Hq,
    /// Resolution-independent VC-3 HQ, 8-bit 4:2:2 (CID 1272, `AVdh`).
    DnxHrHq,
    /// SMPTE RDD 36 ProRes 4444 (`ap4h`) with full 4:4:4 chroma + alpha in QuickTime `.mov` / `.mkv`.
    ProRes4444,
    /// SMPTE RDD 36 ProRes 4444 XQ (`ap4x`) in QuickTime `.mov` / `.mkv`.
    ProRes4444Xq,
    /// Edit-ready SMPTE ST 2019 VC-3 DNxHR / DNxHD mezzanine codec (MOV / MP4 / MKV).
    Dnx(disc_library::mezzanine_codecs::DnxProfile),
    /// RFC 9043 FFV1 Version 3 lossless intraframe codec (`V_FFV1` in `.mkv`, `FFV1` in `.mov`).
    Ffv1,
    /// SMPTE ST 2019-1 VC-3 fixed broadcast raster intraframe mezzanine (`AVdn`).
    Vc3Hd,
    /// SMPTE ST 2019-1 VC-3 variable-raster intraframe mezzanine (`AVdh`).
    Vc3Hr,
    /// Edit-ready ISO/IEC 10918-1 Baseline DCT Motion JPEG intraframe mezzanine (`jpeg`).
    Mjpeg,
    Vp8,
}

impl RecordingVideoCodec {
    /// Alias for `ProRes422Hq` (`apch`).
    #[allow(non_upper_case_globals)]
    pub const ProResHq: Self = Self::ProRes422Hq;

    /// Every encoder profile [`Self::parse`] accepts, as canonical keys in
    /// declaration order (one entry per distinct [`Self::key`]). This is the
    /// shared encoder list: the operations widget generates its `video_codec`
    /// choice field from it, the parse error message is derived from it, and
    /// `--widget-diagnostics` verifies the shipped widget matches it.
    pub const ALL_KEYS: &[&str] = &[
        "h264",
        "h264_intra",
        "avc_intra",
        "hevc",
        "av1",
        "prores_proxy",
        "prores_lt",
        "prores",
        "prores_hq",
        "dnxhr_hq",
        "prores_4444",
        "prores_4444_xq",
        "dnxhr_lb",
        "dnxhr_sq",
        "dnxhr_hqx",
        "dnxhr_444",
        "dnxhd",
        "dnxhd_10bit",
        "ffv1",
        "vc3_hd",
        "vc3_hr",
        "mjpeg",
        "vp8",
    ];

    /// True when every [`Self::ALL_KEYS`] entry parses to the codec whose
    /// canonical [`Self::key`] is that entry, so the shared list cannot drift
    /// away from the parser and the `key` mapping.
    pub fn all_keys_consistent() -> bool {
        Self::ALL_KEYS
            .iter()
            .all(|key| Self::parse(key).is_ok_and(|codec| codec.key() == *key))
    }

    pub fn prores_profile(self) -> Option<Profile422> {
        match self {
            Self::ProResProxy => Some(Profile422::Proxy),
            Self::ProResLt => Some(Profile422::Lt),
            Self::ProRes422 => Some(Profile422::Standard),
            Self::ProResHq => Some(Profile422::Hq),
            _ => None,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::H264Intra => "h264_intra",
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
            Self::ProResProxy => Profile422::Proxy.key(),
            Self::ProResLt => Profile422::Lt.key(),
            Self::ProRes422 => Profile422::Standard.key(),
            Self::ProResHq => Profile422::Hq.key(),
            Self::DnxHrHq => "dnxhr_hq",
            Self::ProRes4444 => Profile422::Yuv4444.key(),
            Self::ProRes4444Xq => Profile422::Yuv4444Xq.key(),
            Self::Dnx(profile) => profile.label(),
            Self::Vc3Hd => "vc3_hd",
            Self::Vc3Hr => "vc3_hr",
            Self::Ffv1 => "ffv1",
            Self::AvcIntra => "avc_intra",
            Self::Mjpeg => "mjpeg",
            Self::Vp8 => "vp8",
        }
    }

    pub fn parse(raw: &str) -> R<Self> {
        use disc_library::mezzanine_codecs::DnxProfile;
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "h264" | "avc" | "avc1" => Ok(Self::H264),
            "h264_intra" | "h264-intra" => Ok(Self::H264Intra),
            "avc_intra" | "avc-intra" | "avcintra" | "avci" => Ok(Self::AvcIntra),
            "hevc" | "h265" | "hvc1" => Ok(Self::Hevc),
            "av1" | "av01" => Ok(Self::Av1),
            "vp8" | "vp08" => Ok(Self::Vp8),
            "prores_proxy" | "prores-proxy" | "prores_422_proxy" | "prores422proxy" | "apco" => {
                Ok(Self::ProResProxy)
            }
            "prores_lt" | "prores-lt" | "prores_422_lt" | "prores422lt" | "apcs" => {
                Ok(Self::ProResLt)
            }
            "prores" | "prores_422" | "prores-422" | "prores422" | "prores_standard" | "apcn" => {
                Ok(Self::ProRes422)
            }
            "prores_422_hq" | "prores_hq" | "prores-hq" | "prores422hq" | "apch" => {
                Ok(Self::ProRes422Hq)
            }
            "prores_4444" | "prores-4444" | "ap4h" => Ok(Self::ProRes4444),
            "prores_4444_xq" | "prores-4444-xq" | "ap4x" => Ok(Self::ProRes4444Xq),
            "dnxhr_lb" | "dnx_lb" => Ok(Self::Dnx(DnxProfile::DnxhrLb)),
            "dnxhr_sq" | "dnx_sq" => Ok(Self::Dnx(DnxProfile::DnxhrSq)),
            "dnxhr" | "dnxhr_hq" | "dnx_hq" | "avdn" => Ok(Self::Dnx(DnxProfile::DnxhrHq)),
            "dnxhr_hqx" | "dnx_hqx" => Ok(Self::Dnx(DnxProfile::DnxhrHqx)),
            "dnxhr_444" | "dnx_444" => Ok(Self::Dnx(DnxProfile::Dnxhr444)),
            "dnxhd" | "dnxhd_145" => Ok(Self::Dnx(DnxProfile::Dnxhd145)),
            "dnxhd_220x" | "dnxhd_10bit" => Ok(Self::Dnx(DnxProfile::Dnxhd220x)),
            "ffv1" | "v_ffv1" => Ok(Self::Ffv1),
            "vc3_hd" => Ok(Self::Vc3Hd),
            "vc3" | "vc3_hr" | "avdh" => Ok(Self::Vc3Hr),
            "mjpeg" | "jpeg" | "mjpg" => Ok(Self::Mjpeg),
            other => Err(format!(
                "Unsupported video encoder {other:?} (expected auto or one of {})",
                Self::ALL_KEYS.join(", ")
            )),
        }
    }

    /// Return the default video codec compatible with `container` when no
    /// explicit video codec is requested.
    pub fn default_for_container(container: RecordingContainer) -> Self {
        match container {
            RecordingContainer::WebM => Self::Vp8,
            RecordingContainer::Vc3 => Self::Vc3Hr,
            _ => Self::H264,
        }
    }

    /// Parse a video codec specification for `container`, resolving empty or
    /// `"auto"` to a container-compatible default while preserving explicit
    /// codec selections so incompatible codecs are rejected truthfully.
    pub fn parse_for_container(raw: &str, container: RecordingContainer) -> R<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            Ok(Self::default_for_container(container))
        } else {
            Self::parse(trimmed)
        }
    }

    /// Validate that this video codec can be truthfully carried in `container`
    /// without silent codec substitution.
    pub fn validate_for_container(self, container: RecordingContainer) -> R<()> {
        match (container, self) {
            (RecordingContainer::WebM, Self::Vp8 | Self::Av1) => Ok(()),
            (RecordingContainer::WebM, other) => Err(format!(
                "WebM container supports VP8 and AV1 video only; requested codec '{}' is incompatible with WebM (select vp8/av1 or switch container to mkv/mp4/mov)",
                other.key()
            )),
            (RecordingContainer::MpegTs, Self::H264 | Self::H264Intra | Self::AvcIntra | Self::Hevc | Self::Av1) => Ok(()),
            (RecordingContainer::MpegTs, other) => Err(format!(
                "MPEG-TS container supports H.264, HEVC and AV1 video only; requested codec '{}' is incompatible with MPEG-TS",
                other.key()
            )),
            (RecordingContainer::Flv, Self::H264 | Self::H264Intra | Self::AvcIntra | Self::Hevc | Self::Av1) => {
                Ok(())
            }
            (RecordingContainer::Flv, other) => Err(format!(
                "FLV container supports H.264, HEVC, and AV1 video only; requested codec '{}' is incompatible with FLV",
                other.key()
            )),
            (
                RecordingContainer::Mp4
                | RecordingContainer::HybridMp4
                | RecordingContainer::FragmentedMp4
                | RecordingContainer::QuickTime,
                Self::Vp8,
            ) => Err(format!(
                "{} container does not carry VP8 video; use WebM or Matroska (MKV) for VP8",
                container.label()
            )),
            (RecordingContainer::Vc3, Self::Vc3Hd | Self::Vc3Hr | Self::Dnx(_)) => Ok(()),
            (RecordingContainer::Vc3, other) => Err(format!(
                "SMPTE VC-3 elementary stream container supports VC-3 video only; requested codec '{}' is incompatible with vc3",
                other.key()
            )),
            (RecordingContainer::QuickTime, Self::DnxHrHq) => Ok(()),
            (_, Self::DnxHrHq) => Err("DNxHR HQ requires QuickTime MOV".into()),
            (
                RecordingContainer::Mp4
                | RecordingContainer::HybridMp4
                | RecordingContainer::FragmentedMp4
                | RecordingContainer::QuickTime
                | RecordingContainer::Matroska,
                _,
            ) => Ok(()),
        }
    }

    /// True when every coded picture is an independent intra keyframe.
    pub fn is_all_intra(self) -> bool {
        matches!(
            self,
            Self::H264Intra
                | Self::AvcIntra
                | Self::Hevc
                | Self::Av1
                | Self::ProResProxy
                | Self::ProResLt
                | Self::ProRes422
                | Self::ProRes422Hq
                | Self::DnxHrHq
                | Self::ProRes4444
                | Self::ProRes4444Xq
                | Self::Dnx(_)
                | Self::Ffv1
                | Self::Vc3Hd
                | Self::Vc3Hr
                | Self::Mjpeg
        )
    }

    /// Alias for `is_all_intra`.
    pub fn is_mezzanine_intra(self) -> bool {
        self.is_all_intra()
    }
}

/// Read the `vc3.*` settings into one SMPTE VC-3 description for a recording.
fn vc3_settings_from_registry(
    options: &ContainerEncodeOptions,
    reg: &disc_library::settings_registry::SettingsRegistry,
) -> R<Vc3Settings> {
    use disc_library::settings_registry::Origin;
    let mut base = vc3_settings_for(options);
    let profile = reg.get_text("vc3.profile").map_err(|e| e.to_string())?;
    if !profile.trim().is_empty() {
        base = Vc3Settings::from_json(&serde_json::json!({"profile": profile}))?;
        base.frame_rate = options.fps;
    }
    // A profile supplies the defaults. Only a setting actually selected by
    // the user can override them. Keep the tier even for overlapping rates.
    let mut fields = base.to_json();
    if let Some(obj) = fields.as_object_mut() {
        obj.remove("profile");
        if base.slice_count == 0 {
            obj.remove("slice_count");
        }
        if base.workers == 0 {
            obj.remove("workers");
        }
    }
    fields["frame_rate"] = base.frame_rate.0.into();
    fields["frame_rate_denominator"] = base.frame_rate.1.into();
    for descriptor in reg.descriptors() {
        let Some(field) = descriptor.key.strip_prefix("vc3.") else { continue };
        let (value, origin) = reg.get_with_origin(descriptor.key).map_err(|e| e.to_string())?;
        if field == "profile" || matches!(origin, Origin::BuiltInDefault | Origin::ModePreset) {
            continue;
        }
        let value = value.to_json();
        if matches!(field, "width" | "height" | "alpha_bit_depth") && value == 0 {
            continue;
        }
        fields[field] = value;
    }
    let mut settings = Vc3Settings::from_json(&fields)?;
    settings.profile_tier = base.profile_tier;
    settings.validate()?;
    Ok(settings)
}

fn vc3_settings_for(options: &ContainerEncodeOptions) -> Vc3Settings {
    options.vc3.clone().unwrap_or_else(|| Vc3Settings {
        family: match options.video_codec {
            RecordingVideoCodec::Vc3Hd => Vc3Family::Hd,
            _ => Vc3Family::Hr,
        },
        width: options.width as u32,
        height: options.height as u32,
        frame_rate: options.fps,
        bitrate_mbps: (options.video_bitrate_kbps / 1000).max(1),
        ..Vc3Settings::default()
    })
}

fn vc3_rgba_picture(
    pixels: &[[u16; 4]], settings: &Vc3Settings, options: &ContainerEncodeOptions,
) -> R<Vc3Picture> {
    use crate::media_pipeline::vc3_mezzanine::Vc3Chroma;
    use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, Colour, Picture, YuvPicture};
    let (width, height, depth) = (settings.width, settings.height, settings.bit_depth);
    let alpha_depth = settings.effective_alpha_bit_depth();
    let max = (1u32 << depth) - 1;
    let alpha_max = (1u32 << alpha_depth) - 1;
    let plane = |c: usize, m: u32| pixels.iter()
        .map(|px| ((u32::from(px[c]) * m + 32767) / 65535) as u16).collect();
    let alpha = settings.alpha.then(|| plane(3, alpha_max));
    let chroma = match settings.chroma {
        Vc3Chroma::Rgb => {
            let mut pic = Vc3Picture::new(width, height, depth, plane(1, max), plane(2, max), plane(0, max), alpha);
            if settings.alpha {
                pic = pic.with_alpha_bit_depth(alpha_depth);
            }
            return Ok(pic);
        }
        Vc3Chroma::Yuv444 => ChromaSubsampling::Yuv444,
        Vc3Chroma::Yuv422 => ChromaSubsampling::Yuv422,
        Vc3Chroma::Yuv420 => ChromaSubsampling::Yuv420,
    };
    let color = ColorMetadata {
        primaries: settings.color_primaries.map_or(options.color_primaries, u16::from),
        transfer_characteristics: settings.color_transfer.map_or(options.transfer_characteristics, u16::from),
        matrix_coefficients: settings.color_matrix.map_or(options.matrix_coefficients, u16::from),
        full_range: settings.full_range.unwrap_or(options.full_range),
    };
    let rgb = pixels.iter().map(|p| Colour::new(p[0], p[1], p[2])).collect();
    let picture = Picture::with_alpha(width, height, rgb, None).map_err(|e| e.to_string())?;
    let yuv_depth = match depth {
        8 | 10 | 12 | 16 => depth,
        _ => 16,
    };
    let yuv = YuvPicture::from_picture(&picture, yuv_depth, chroma, color);
    let scale_plane = |samples: &[u16]| -> Vec<u16> {
        if yuv_depth == depth {
            samples.to_vec()
        } else {
            samples
                .iter()
                .map(|&v| ((u32::from(v) * max + 32767) / 65535) as u16)
                .collect()
        }
    };
    let mut pic = Vc3Picture::new(
        width,
        height,
        depth,
        scale_plane(yuv.y()),
        scale_plane(yuv.cb()),
        scale_plane(yuv.cr()),
        alpha,
    );
    if settings.alpha {
        pic = pic.with_alpha_bit_depth(alpha_depth);
    }
    Ok(pic)
}

/// Truthful summary returned by [`ContainerMediaSink::finish_with_report`].
#[derive(Clone, Debug)]
pub struct ContainerEncodeReport {
    pub container: String,
    pub video_codec: String,
    pub rate_control: String,
    pub profile: String,
    pub profile_idc: Option<u8>,
    pub preset: String,
    pub sample_bit_depth: u8,
    pub high_depth_preserved: bool,
    pub multipass: String,
    pub passes_executed: u8,
    pub pass1_width: Option<usize>,
    pub pass1_height: Option<usize>,
    pub pass1_frames: u64,
    pub pass2_frames: u64,
    pub frames_encoded: u64,
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub achieved_bitrate_kbps: u32,
    pub qp_crf: u8,
    pub cfr: bool,
    pub fps: (u32, u32),
    pub keyframe_interval_frames: u32,
    pub video_bytes: u64,
}

/// Detailed two-pass report, sharing the measured summary type.
pub type TwoPassReport = TwoPassVbrReport;

/// Live or mixed audio source bound to a container audio track (per-source
/// multi-track audio routing including per-application WASAPI/PipeWire isolation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioTrackSource {
    /// Full system desktop loopback mix.
    SystemLoopback,
    /// Dedicated microphone input.
    Microphone,
    /// Per-application audio isolation (Windows WASAPI Process Loopback / Linux PipeWire-Pulse).
    ApplicationPid {
        pid: u32,
        name: String,
        include_tree: bool,
    },
    /// Named OS audio capture device.
    InputDevice(String),
    /// Named mixer bus or source passthrough track.
    MixBus(String),
    /// A track derived from another track of the same recording rather than
    /// from a capture device, so nothing opens it.
    Derived,
}

impl Default for AudioTrackSource {
    fn default() -> Self {
        Self::SystemLoopback
    }
}

/// Secondary audio track specification carried alongside the primary audio track.
#[derive(Clone, Debug)]
pub struct ExtraAudioTrackConfig {
    pub name: String,
    pub language: [u8; 3],
    pub sample_rate: u32,
    pub channels: usize,
    pub source: AudioTrackSource,
}

/// One timed subtitle sample carried into the output container.
#[derive(Clone, Debug)]
pub struct SubtitleCue {
    pub pts_ms: u64,
    pub duration_ms: u64,
    pub data: Vec<u8>,
}

/// Subtitle track carried through to container writers that support subtitles.
#[derive(Clone, Debug)]
pub struct PassthroughSubtitleConfig {
    pub name: String,
    pub language: [u8; 3],
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub palette_yuv: [u8; 64],
    pub enabled: bool,
    pub cues: Vec<SubtitleCue>,
}

/// User selection between hardware acceleration and pure-Rust software encoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContainerEncoderPreference {
    #[default]
    Auto,
    Software,
    Hardware,
}

impl ContainerEncoderPreference {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "software" => Self::Software,
            "hardware" => Self::Hardware,
            _ => Self::Auto,
        }
    }
}

/// Runtime encoding options resolved from `EngineSettings` and `SettingsRegistry`.
#[derive(Clone, Debug)]
pub struct ContainerEncodeOptions {
    pub container: RecordingContainer,
    pub video_codec: RecordingVideoCodec,
    /// The SMPTE VC-3 settings for VC-3 recordings.
    pub vc3: Option<Vc3Settings>,
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub cfr: bool,
    pub video_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub rate_control: String,
    pub qp_crf: u8,
    pub crf_tenths: Option<u16>,
    pub video_bit_depth: u8,
    pub keyframe_interval_frames: u32,
    pub bframes: u8,
    pub profile: String,
    pub preset: String,
    pub psycho_visual: bool,
    pub audio_format: Option<(u32, usize)>,
    pub primary_audio_name: String,
    pub primary_audio_language: [u8; 3],
    pub extra_audio_tracks: Vec<ExtraAudioTrackConfig>,
    /// The speech-boost derivation of the primary audio, carried as one more
    /// extra track beside it. `None` records no speech-boost track.
    pub speech_boost: Option<crate::speech_boost::SpeechBoostSettings>,
    /// True when `speech_boost.enabled` was set directly by the caller or an
    /// explicit registry override/profile/session rather than inherited from
    /// the built-in registry default. Standard FLV v1 carries a single legacy
    /// audio track (`0xAF` AAC or PCM); interleaving Enhanced FLV v2 multitrack
    /// audio tags (`0x95`) with legacy `0xAF` AAC causes standard FLV demuxers
    /// to interpret `0x95`'s lower nibble as 11.025 kHz / 8-bit audio and emit
    /// `PARAM_CHANGE` side data on every primary AAC frame. FLV therefore only
    /// enables the derived multitrack speech-boost stream when explicitly asked.
    speech_boost_explicit: bool,
    pub chapters: Vec<MarkerSpan>,
    pub subtitles: Vec<PassthroughSubtitleConfig>,
    pub target_sample_rate_hz: Option<u32>,
    pub target_audio_channels: Option<usize>,
    pub audio_sync_offset_ms: i64,
    pub audio_auto_sync: bool,
    pub audio_sync_reference: Option<PathBuf>,
    pub audio_codec: RecordingAudioCodec,
    pub audio_bitrate_kbps: u32,
    pub audio_bit_depth: u16,
    pub buffer_size_kbps: Option<u32>,
    pub multipass: String,
    /// Explicit two-pass toggle populated either directly from
    /// `hw_encoder_tuning::RateControlSettings::two_pass` or from `rate_control == "vbr_2pass"`
    /// or `multipass` (`"two_pass"`, `"full_res"`, `"quarter_res"`).
    pub two_pass: bool,
    pub split_mode: String,
    pub split_minutes: u32,
    pub split_megabytes: u32,
    pub fragment_frames: u64,
    pub fragment_bytes: u64,
    pub write_colr_nclx: bool,
    pub write_clean_aperture: bool,
    pub field_order: String,
    pub hdr_metadata_passthrough: bool,
    pub sdr_white_nits: u16,
    pub hdr_nominal_peak_nits: u16,
    pub color_primaries: u16,
    pub transfer_characteristics: u16,
    pub matrix_coefficients: u16,
    pub full_range: bool,
    pub par: (u32, u32),
    pub memory_budget_mb: u64,
    pub encoder_preference: ContainerEncoderPreference,
}

impl ContainerEncodeOptions {
    pub fn basic_default(
        container: RecordingContainer,
        width: usize,
        height: usize,
        fps: (u32, u32),
        video_bitrate_kbps: u32,
        audio_format: Option<(u32, usize)>,
    ) -> Self {
        let rounded_fps = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1.max(1))).max(1) as u32;
        let default_video_codec = RecordingVideoCodec::default_for_container(container);
        Self {
            container,
            video_codec: default_video_codec,
            vc3: None,
            width,
            height,
            fps: (fps.0.max(1), fps.1.max(1)),
            cfr: true,
            video_bitrate_kbps: video_bitrate_kbps.max(1),
            max_bitrate_kbps: None,
            rate_control: "vbr".into(),
            qp_crf: 18,
            crf_tenths: None,
            video_bit_depth: 8,
            keyframe_interval_frames: rounded_fps * 2,
            bframes: 0,
            profile: "high".into(),
            preset: "balanced".into(),
            psycho_visual: true,
            audio_format,
            primary_audio_name: "Sound".into(),
            primary_audio_language: *b"eng",
            extra_audio_tracks: Vec::new(),
            speech_boost: None,
            speech_boost_explicit: true,
            chapters: Vec::new(),
            subtitles: Vec::new(),
            target_sample_rate_hz: None,
            target_audio_channels: None,
            audio_sync_offset_ms: 0,
            audio_auto_sync: false,
            audio_sync_reference: None,
            audio_codec: RecordingAudioCodec::Aac,
            audio_bitrate_kbps: (video_bitrate_kbps / 8).clamp(96, 512),
            audio_bit_depth: 16,
            buffer_size_kbps: None,
            multipass: "single".into(),
            two_pass: false,
            split_mode: "none".into(),
            split_minutes: 0,
            split_megabytes: 0,
            fragment_frames: disc_library::settings_registry::CAPTURE_FRAGMENT_FRAMES as u64,
            fragment_bytes: disc_library::settings_registry::CAPTURE_FRAGMENT_BYTES as u64,
            write_colr_nclx: true,
            write_clean_aperture: false,
            field_order: "progressive".into(),
            hdr_metadata_passthrough: true,
            sdr_white_nits: 300,
            hdr_nominal_peak_nits: 1000,
            color_primaries: 1,
            transfer_characteristics: 1,
            matrix_coefficients: 1,
            full_range: false,
            par: (1, 1),
            memory_budget_mb: 0,
            encoder_preference: ContainerEncoderPreference::Auto,
        }
    }

    /// Apply negotiated `hw_encoder_tuning::RateControlSettings` directly into
    /// container encode options, wiring `two_pass`, `target_bitrate_kbps`,
    /// `max_bitrate_kbps`, `quantizer`, and `mode`.
    pub fn apply_rate_control_settings(
        &mut self,
        rc: &crate::hw_encoder_tuning::RateControlSettings,
    ) {
        use crate::hw_encoder_tuning::RateControlMode as HwRc;
        self.video_bitrate_kbps = rc.target_bitrate_kbps;
        self.max_bitrate_kbps = (rc.max_bitrate_kbps > 0).then_some(rc.max_bitrate_kbps);
        self.qp_crf = rc.quantizer.min(51);
        self.two_pass = rc.mode == HwRc::VariableBitrateTwoPass
            || (rc.two_pass && rc.mode == HwRc::VariableBitrate);
        self.rate_control = match rc.mode {
            HwRc::ConstantBitrate => "cbr".into(),
            HwRc::VariableBitrate => "vbr_1pass".into(),
            HwRc::VariableBitrateTwoPass => "vbr_2pass".into(),
            HwRc::ConstantRateFactor | HwRc::ConstantQuality => "crf".into(),
            HwRc::ConstantQuantizer => "cqp".into(),
        };
        if self.two_pass && self.multipass == "single" {
            self.multipass = "two_pass".into();
        }
    }

    /// True when real two-pass VBR analysis + global allocation + pass-2 encode is active.
    pub fn is_two_pass(&self) -> bool {
        Self::requests_two_pass(&self.rate_control, &self.multipass, self.two_pass)
    }

    pub(crate) fn requests_two_pass(rate_control: &str, multipass: &str, explicit: bool) -> bool {
        let rc = rate_control.trim().to_ascii_lowercase();
        let mp = multipass.trim().to_ascii_lowercase();
        let rc_allows_two_pass = matches!(
            rc.as_str(),
            "vbr" | "vbr_1pass" | "vbr_2pass" | "2pass" | "two_pass" | "abr" | ""
        );
        rc_allows_two_pass
            && (explicit
                || matches!(rc.as_str(), "vbr_2pass" | "2pass" | "two_pass")
                || matches!(mp.as_str(), "two_pass" | "2pass" | "full_res" | "quarter_res"))
    }

    /// True when Pass-1 complexity analysis uses quarter-resolution subsampling.
    pub fn is_quarter_res_pass1(&self) -> bool {
        self.multipass.eq_ignore_ascii_case("quarter_res")
    }

    /// Populate encoder, audio, color, and interchange options from `SettingsRegistry`.
    pub fn apply_registry(&mut self, reg: &disc_library::settings_registry::SettingsRegistry) -> R<()> {
        use disc_library::settings_registry::{Origin, SettingValue};
        let is_explicit = |k: &str| -> bool {
            reg.get_with_origin(k).is_ok_and(|(_, o)| {
                matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession)
            })
        };

        // Apply NLE delivery preset baseline first if explicitly chosen, before explicit encoder overrides.
        if is_explicit("nle.delivery_preset") {
            if let Ok(dp) = reg.get_text("nle.delivery_preset") {
                match dp.as_str() {
                    "broadcast_hd" => {
                        self.video_bitrate_kbps = 15_000;
                        self.color_primaries = 1;
                        self.transfer_characteristics = 1;
                        self.matrix_coefficients = 1;
                    }
                    "broadcast_uhd_hdr" => {
                        self.video_codec = RecordingVideoCodec::Hevc;
                        self.video_bitrate_kbps = 35_000;
                        self.color_primaries = 9;
                        self.transfer_characteristics = 16;
                        self.matrix_coefficients = 9;
                    }
                    "streaming_archive" => {
                        self.video_bitrate_kbps = 12_000;
                        self.audio_codec = RecordingAudioCodec::Flac;
                    }
                    "living_room_1080p" => {
                        self.video_bitrate_kbps = 8_000;
                    }
                    "living_room_4k" => {
                        self.video_codec = RecordingVideoCodec::Hevc;
                        self.video_bitrate_kbps = 22_000;
                    }
                    "mobile_compact" => {
                        self.video_bitrate_kbps = 2_500;
                        self.audio_bitrate_kbps = 128;
                    }
                    _ => {}
                }
            }
        }

        // A caller can already have selected a crash-safe container. Loading
        // unrelated encoder settings must not replace it with the registry default.
        if let Ok((SettingValue::Text(c), origin)) = reg.get_with_origin("output.container") {
            if !matches!(origin, Origin::BuiltInDefault | Origin::ModePreset) {
                self.container = RecordingContainer::parse(&c)
                    .ok_or_else(|| format!("Unknown recording container {c:?}"))?;
            }
        }
        if is_explicit("video.fps_num")
            || is_explicit("video.fps_den")
            || is_explicit("video.fps_mode")
        {
            let num = reg.get_int("video.fps_num").unwrap_or(self.fps.0 as i64).max(1) as u32;
            let den = reg.get_int("video.fps_den").unwrap_or(self.fps.1 as i64).max(1) as u32;
            let fps_mode = reg
                .get_text("video.fps_mode")
                .unwrap_or_else(|_| "common".to_owned());
            self.fps = match fps_mode.as_str() {
                "integer" => {
                    let rounded =
                        ((u64::from(num) + u64::from(den) / 2) / u64::from(den.max(1))).max(1)
                            as u32;
                    (rounded, 1)
                }
                "common" => {
                    let ratio = f64::from(num) / f64::from(den.max(1));
                    let common: &[(u32, u32)] = &[
                        (24_000, 1_001),
                        (24, 1),
                        (25, 1),
                        (30_000, 1_001),
                        (30, 1),
                        (50, 1),
                        (60_000, 1_001),
                        (60, 1),
                        (120, 1),
                    ];
                    common
                        .iter()
                        .copied()
                        .find(|&(cn, cd)| {
                            let cr = f64::from(cn) / f64::from(cd);
                            (cr - ratio).abs() <= cr * 0.004
                        })
                        .unwrap_or((num, den))
                }
                _ => (num, den),
            };
        }
        if let Ok(vc) = reg.get_text("output.video_encoder") {
            if is_explicit("output.video_encoder") {
                self.video_codec =
                    RecordingVideoCodec::parse_for_container(vc.trim(), self.container)?;
            } else if !is_explicit("nle.delivery_preset") {
                self.video_codec = RecordingVideoCodec::default_for_container(self.container);
            }
        }
        if is_explicit("enc.force_software") && reg.get_bool("enc.force_software").unwrap_or(false) {
            self.encoder_preference = ContainerEncoderPreference::Software;
        } else if is_explicit("cap.pro.encoder") {
            if let Ok(pref) = reg.get_text("cap.pro.encoder") {
                self.encoder_preference = ContainerEncoderPreference::parse(&pref);
            }
        } else if is_explicit("enc.device") {
            if let Ok(dev) = reg.get_text("enc.device") {
                if dev.trim().eq_ignore_ascii_case("cpu") {
                    self.encoder_preference = ContainerEncoderPreference::Software;
                }
            }
        }
        if matches!(
            self.video_codec,
            RecordingVideoCodec::Vc3Hd | RecordingVideoCodec::Vc3Hr
        ) {
            let settings = vc3_settings_from_registry(self, reg)?;
            self.width = settings.width as usize;
            self.height = settings.height as usize;
            self.fps = settings.frame_rate;
            self.video_codec = match settings.family {
                Vc3Family::Hd => RecordingVideoCodec::Vc3Hd,
                Vc3Family::Hr => RecordingVideoCodec::Vc3Hr,
            };
            self.vc3 = Some(settings);
        }
        if let Ok(rc) = reg.get_text("output.rate_control") {
            self.rate_control = rc;
        }
        if let Ok(qp) = reg.get_int("output.qp_crf") {
            self.qp_crf = qp.clamp(0, 51) as u8;
        }
        if is_explicit("output.video_bitrate_kbps") {
            if let Ok(vbr) = reg.get_int("output.video_bitrate_kbps") {
                if vbr > 0 {
                    self.video_bitrate_kbps = vbr as u32;
                }
            }
        }
        if let Ok(max_br) = reg.get_int("output.video_max_bitrate_kbps") {
            self.max_bitrate_kbps = (max_br > 0).then_some(max_br as u32);
        }
        if let Ok(buf_kb) = reg.get_int("output.buffer_size_kbps") {
            self.buffer_size_kbps = (buf_kb > 0).then_some(buf_kb as u32);
        }
        if let Ok(mp) = reg.get_text("output.multipass") {
            self.multipass = mp;
        }
        // A new registry snapshot supersedes any prior two-pass selection.
        self.two_pass = Self::requests_two_pass(&self.rate_control, &self.multipass, false);
        if let Ok(sm) = reg.get_text("output.split_mode") {
            self.split_mode = sm;
        }
        if let Ok(smin) = reg.get_int("output.split_minutes") {
            self.split_minutes = smin.max(0) as u32;
        }
        if let Ok(smb) = reg.get_int("output.split_megabytes") {
            self.split_megabytes = smb.max(0) as u32;
        }
        self.fragment_frames = reg.get_int("output.fragment_frames").map_err(|e| e.to_string())? as u64;
        self.fragment_bytes = reg.get_int("output.fragment_bytes").map_err(|e| e.to_string())? as u64;
        if let Ok(kf_sec) = reg.get_int("output.keyframe_interval_sec") {
            let rounded_fps =
                ((u64::from(self.fps.0) + u64::from(self.fps.1) / 2) / u64::from(self.fps.1.max(1)))
                    .max(1) as u32;
            if kf_sec > 0 {
                self.keyframe_interval_frames = (kf_sec as u32).saturating_mul(rounded_fps).max(1);
            }
        }
        if reg.get_bool("nle.gop_aligned_render").unwrap_or(true) {
            let rounded_fps =
                ((u64::from(self.fps.0) + u64::from(self.fps.1) / 2) / u64::from(self.fps.1.max(1)))
                    .max(1) as u32;
            if self.keyframe_interval_frames > rounded_fps {
                let gops = self.keyframe_interval_frames.div_ceil(rounded_fps).max(1);
                self.keyframe_interval_frames = gops.saturating_mul(rounded_fps);
            }
        }
        if let Ok(bf) = reg.get_int("output.bframes") {
            // No codec standard in this set defines a B-frame count limit, so
            // `output.bframes` is bounded only by its `u8` encoder field range
            // (`u8::MIN..=u8::MAX`, 0..=255), matching `SettingsRegistry`'s
            // `Rule::BoundedInt { min: 0, max: 255 }`.
            self.bframes = u8::try_from(bf).map_err(|_| {
                format!(
                    "output.bframes value {bf} is outside the 0..={} u8 encoder field range",
                    u8::MAX
                )
            })?;
        }
        if let Ok(prof) = reg.get_text("output.profile") {
            self.profile = prof;
        }
        if is_explicit("video.color_format") {
            if let Ok(cf) = reg.get_text("video.color_format") {
                match cf.as_str() {
                    "p010" | "p216" => {
                        if !is_explicit("output.profile") {
                            self.profile = "main10".to_owned();
                        }
                    }
                    "i444" | "rgba" | "bgra" => {
                        if !is_explicit("output.profile") {
                            self.profile = "high444".to_owned();
                        }
                        if matches!(cf.as_str(), "rgba" | "bgra")
                            && !is_explicit("video.color_range")
                        {
                            self.full_range = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Ok(preset) = reg.get_text("output.encoder_preset") {
            self.preset = preset;
        }
        if let Ok(psy) = reg.get_bool("output.psycho_visual_tuning") {
            self.psycho_visual = psy;
        }
        if is_explicit("nle.audio_codec") && !is_explicit("output.audio_encoder") {
            if let Ok(nac) = reg.get_text("nle.audio_codec") {
                match nac.as_str() {
                    "pcm_s24le" => {
                        self.audio_codec = RecordingAudioCodec::Pcm;
                        self.audio_bit_depth = 24;
                    }
                    "pcm_s16le" => {
                        self.audio_codec = RecordingAudioCodec::Pcm;
                        self.audio_bit_depth = 16;
                    }
                    "flac" => self.audio_codec = RecordingAudioCodec::Flac,
                    _ => self.audio_codec = RecordingAudioCodec::Aac,
                }
            }
        } else if let Ok(ac) = reg.get_text("output.audio_encoder") {
            if is_explicit("output.audio_encoder") || !is_explicit("nle.delivery_preset") {
                self.audio_codec = RecordingAudioCodec::parse(&ac);
            }
        }
        if let Ok(abr) = reg.get_int("output.audio_bitrate_kbps") {
            if abr > 0 && (is_explicit("output.audio_bitrate_kbps") || !is_explicit("nle.delivery_preset")) {
                self.audio_bitrate_kbps = u32::try_from(abr)
                    .map_err(|_| "Audio bitrate exceeds the encoder field range")?;
            }
        }
        if let Ok(depth) = reg.get_int("audio.bit_depth") {
            if !is_explicit("nle.audio_codec") || is_explicit("audio.bit_depth") {
                self.audio_bit_depth = if depth >= 24 { 24 } else { 16 };
            }
        }
        if is_explicit("audio.sample_rate_hz") {
            if let Ok(hz) = reg.get_int("audio.sample_rate_hz") {
                if hz >= 8_000 {
                    self.target_sample_rate_hz = Some(hz as u32);
                }
            }
        }
        if is_explicit("audio.channels") {
            if let Ok(ch_layout) = reg.get_text("audio.channels") {
                let ch = match ch_layout.as_str() {
                    "mono" => 1,
                    "stereo" => 2,
                    "surround_2_1" => 3,
                    "surround_4_0" => 4,
                    "surround_5_1" => 6,
                    "surround_7_1" => 8,
                    _ => 2,
                };
                self.target_audio_channels = Some(ch);
            }
        }
        if let Ok(sync_ms) = reg.get_int("audio.sync_offset_ms") {
            self.audio_sync_offset_ms = sync_ms.clamp(-10_000, 10_000);
        }
        if let Ok(auto_sync) = reg.get_bool("audio.auto_sync_enabled") {
            self.audio_auto_sync = auto_sync;
        }
        if let Ok(ref_path) = reg.get_text("audio.sync_reference_path") {
            let trimmed = ref_path.trim();
            self.audio_sync_reference = if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            };
        }
        self.primary_audio_language = disc_library::settings_registry::resolve_audio_track_language(
            Some(reg),
            1,
            self.primary_audio_language,
        );
        if let Ok(colr) = reg.get_bool("nle.write_nclx_colr_atom") {
            self.write_colr_nclx = colr;
        }
        if is_explicit("nle.write_clean_aperture") {
            if let Ok(clap) = reg.get_bool("nle.write_clean_aperture") {
                self.write_clean_aperture = clap;
            }
        }
        if let Ok(fo) = reg.get_text("nle.field_order") {
            self.field_order = fo;
        }
        if let Ok(hdr_pt) = reg.get_bool("nle.hdr_metadata_passthrough") {
            self.hdr_metadata_passthrough = hdr_pt;
        }
        if let Ok(sdr_nits) = reg.get_int("video.sdr_white_nits") {
            self.sdr_white_nits = sdr_nits.clamp(80, 10_000) as u16;
        }
        if let Ok(hdr_nits) = reg.get_int("video.hdr_nominal_peak_nits") {
            self.hdr_nominal_peak_nits = hdr_nits.clamp(100, 10_000) as u16;
        }
        if let Ok(range) = reg.get_text("video.color_range") {
            self.full_range = range == "full";
        }
        if is_explicit("video.color_space") && !is_explicit("nle.color_primaries") {
            if let Ok(cs) = reg.get_text("video.color_space") {
                match cs.as_str() {
                    "rec601" => {
                        self.color_primaries = 6;
                        self.transfer_characteristics = 6;
                        self.matrix_coefficients = 6;
                    }
                    "rec2020_pq" => {
                        self.color_primaries = 9;
                        self.transfer_characteristics = 16;
                        self.matrix_coefficients = 9;
                    }
                    "rec2020_hlg" => {
                        self.color_primaries = 9;
                        self.transfer_characteristics = 18;
                        self.matrix_coefficients = 9;
                    }
                    "srgb" => {
                        self.color_primaries = 1;
                        self.transfer_characteristics = 13;
                        self.matrix_coefficients = 1;
                        self.full_range = true;
                    }
                    _ => {
                        self.color_primaries = 1;
                        self.transfer_characteristics = 1;
                        self.matrix_coefficients = 1;
                    }
                }
            }
        } else {
            if let Ok(prim) = reg.get_text("nle.color_primaries") {
                self.color_primaries = match prim.as_str() {
                    "bt2020" => 9,
                    "bt601_ntsc" => 6,
                    "bt601_pal" => 5,
                    "dci_p3" => 12,
                    _ => 1,
                };
            }
            if let Ok(trc) = reg.get_text("nle.transfer_function") {
                self.transfer_characteristics = match trc.as_str() {
                    "pq_st2084" => 16,
                    "hlg" => 18,
                    "srgb" => 13,
                    "linear" => 8,
                    _ => 1,
                };
            }
            if let Ok(mat) = reg.get_text("nle.matrix_coefficients") {
                self.matrix_coefficients = match mat.as_str() {
                    "bt2020_ncl" => 9,
                    "bt601" => 6,
                    _ => 1,
                };
            }
        }
        if let Ok(par) = reg.get_text("nle.pixel_aspect_ratio") {
            self.par = match par.as_str() {
                "dv_ntsc_4_3" => (10, 11),
                "dv_ntsc_16_9" => (40, 33),
                "dv_pal_4_3" => (12, 11),
                "dv_pal_16_9" => (16, 11),
                "anamorphic_2_1" => (2, 1),
                _ => (1, 1),
            };
        }
        if let Ok(SettingValue::Int(mb)) = reg.get("compute.memory_budget_mb") {
            self.memory_budget_mb = mb.max(0) as u64;
        }
        // Per-application audio isolation & multi-track source routing (Tracks 2..=6).
        // Each track can target its own independent application PID/name/mode, falling back
        // to the global `audio.app_capture_*` defaults only when per-track settings are unset.
        let app_enabled = reg.get_bool("audio.app_capture_enabled").unwrap_or(false);
        let global_app_pid = reg.get_int("audio.app_capture_pid").unwrap_or(0).max(0) as u32;
        let global_app_name = reg.get_text("audio.app_capture_name").unwrap_or_default();
        let global_app_include_tree = reg
            .get_text("audio.app_capture_mode")
            .map(|m| m != "exclude_tree")
            .unwrap_or(true);
        let track_rate = self
            .target_sample_rate_hz
            .or_else(|| self.audio_format.map(|(r, _)| r))
            .unwrap_or(48_000);
        let track_ch = self
            .target_audio_channels
            .or_else(|| self.audio_format.map(|(_, c)| c))
            .unwrap_or(2)
            .clamp(1, 6);
        let track_specs = [
            (
                "audio.track_2_source",
                "audio.track_2_app_pid",
                "audio.track_2_app_name",
                "audio.track_2_app_mode",
                "Track 2",
            ),
            (
                "audio.track_3_source",
                "audio.track_3_app_pid",
                "audio.track_3_app_name",
                "audio.track_3_app_mode",
                "Track 3",
            ),
            (
                "audio.track_4_source",
                "audio.track_4_app_pid",
                "audio.track_4_app_name",
                "audio.track_4_app_mode",
                "Track 4",
            ),
            (
                "audio.track_5_source",
                "audio.track_5_app_pid",
                "audio.track_5_app_name",
                "audio.track_5_app_mode",
                "Track 5",
            ),
            (
                "audio.track_6_source",
                "audio.track_6_app_pid",
                "audio.track_6_app_name",
                "audio.track_6_app_mode",
                "Track 6",
            ),
        ];
        if self.extra_audio_tracks.is_empty() {
            let mut added_app_track = false;
            for &(key, pid_key, name_key, mode_key, label) in &track_specs {
                let has_per_track_app = is_explicit(pid_key)
                    || is_explicit(name_key)
                    || is_explicit(mode_key);
                if !is_explicit(key)
                    && !has_per_track_app
                    && !(app_enabled && key == "audio.track_4_source")
                {
                    continue;
                }
                let src_kind = if has_per_track_app && !is_explicit(key) {
                    "application".to_owned()
                } else {
                    match reg.get_text(key) {
                        Ok(s) => s,
                        Err(_) => continue,
                    }
                };
                let source = match src_kind.as_str() {
                    "disabled" => continue,
                    "desktop_loopback" => AudioTrackSource::SystemLoopback,
                    "microphone" => AudioTrackSource::Microphone,
                    "application" => {
                        added_app_track = true;
                        let track_pid = reg.get_int(pid_key).unwrap_or(0).max(0) as u32;
                        let pid = if track_pid > 0 {
                            track_pid
                        } else {
                            global_app_pid
                        };
                        let track_name = reg.get_text(name_key).unwrap_or_default();
                        let name = if !track_name.trim().is_empty() {
                            track_name
                        } else {
                            global_app_name.clone()
                        };
                        let include_tree = match reg.get_text(mode_key).unwrap_or_default().as_str()
                        {
                            "include_tree" => true,
                            "exclude_tree" => false,
                            _ => global_app_include_tree,
                        };
                        AudioTrackSource::ApplicationPid {
                            pid,
                            name,
                            include_tree,
                        }
                    }
                    "input_device" => {
                        let dev = reg.get_text("audio.mic_device_1").unwrap_or_default();
                        AudioTrackSource::InputDevice(dev)
                    }
                    _ => AudioTrackSource::MixBus(src_kind.clone()),
                };
                let track_name = match &source {
                    AudioTrackSource::ApplicationPid { name, pid, .. } => {
                        if !name.trim().is_empty() {
                            format!("{label} ({})", name.trim())
                        } else if *pid > 0 {
                            format!("{label} (PID {pid})")
                        } else {
                            format!("{label} (App Audio)")
                        }
                    }
                    AudioTrackSource::Microphone => format!("{label} (Microphone)"),
                    AudioTrackSource::SystemLoopback => format!("{label} (Desktop)"),
                    _ => label.to_owned(),
                };
                self.extra_audio_tracks.push(ExtraAudioTrackConfig {
                    name: track_name,
                    language: self.primary_audio_language,
                    sample_rate: track_rate,
                    channels: track_ch,
                    source,
                });
            }
            if app_enabled && !added_app_track {
                let name = if global_app_name.trim().is_empty() {
                    format!("App Audio (PID {global_app_pid})")
                } else {
                    global_app_name.trim().to_owned()
                };
                self.extra_audio_tracks.push(ExtraAudioTrackConfig {
                    name,
                    language: self.primary_audio_language,
                    sample_rate: track_rate,
                    channels: track_ch,
                    source: AudioTrackSource::ApplicationPid {
                        pid: global_app_pid,
                        name: global_app_name,
                        include_tree: global_app_include_tree,
                    },
                });
            }
        }
        // The extra speech-boost track is runtime-configurable, so a recording
        // reads its band, gate and front-end from the registry exactly as an
        // export does, and keeps the built-in default wherever the registry
        // holds nothing.
        let mut speech_boost = crate::speech_boost::SpeechBoostSettings::default();
        let number = |key: &str, target: &mut f64| {
            if let Ok(value) = reg.get_float(key) {
                *target = value;
            }
        };
        number("speech_boost.boost_db", &mut speech_boost.boost_db);
        number(
            "speech_boost.band_center_hz",
            &mut speech_boost.band_center_hz,
        );
        number(
            "speech_boost.band_width_hz",
            &mut speech_boost.band_width_hz,
        );
        number(
            "speech_boost.reduction_db",
            &mut speech_boost.reduction_db,
        );
        number("speech_boost.band_low_hz", &mut speech_boost.band_low_hz);
        number(
            "speech_boost.band_high_hz",
            &mut speech_boost.band_high_hz,
        );
        number(
            "speech_boost.gate_floor_db",
            &mut speech_boost.gate_floor_db,
        );
        number(
            "speech_boost.gate_ceiling_db",
            &mut speech_boost.gate_ceiling_db,
        );
        number("speech_boost.analysis_ms", &mut speech_boost.analysis_ms);
        number(
            "speech_boost.modulation_window_ms",
            &mut speech_boost.modulation_window_ms,
        );
        number(
            "speech_boost.modulation_floor",
            &mut speech_boost.modulation_floor,
        );
        number(
            "speech_boost.modulation_ceiling",
            &mut speech_boost.modulation_ceiling,
        );
        number("speech_boost.attack_ms", &mut speech_boost.attack_ms);
        number("speech_boost.release_ms", &mut speech_boost.release_ms);
        number(
            "speech_boost.rumble_cutoff_hz",
            &mut speech_boost.rumble_cutoff_hz,
        );
        number(
            "speech_boost.hum_frequency_hz",
            &mut speech_boost.hum_frequency_hz,
        );
        number(
            "speech_boost.hum_resonance",
            &mut speech_boost.hum_resonance,
        );
        number(
            "speech_boost.presence_frequency_hz",
            &mut speech_boost.presence_frequency_hz,
        );
        number(
            "speech_boost.presence_gain_db",
            &mut speech_boost.presence_gain_db,
        );
        number("speech_boost.trim_db", &mut speech_boost.trim_db);
        if let Ok(value) = reg.get_bool("speech_boost.limit") {
            speech_boost.limit = value;
        }
        number("speech_boost.ceiling_db", &mut speech_boost.ceiling_db);
        number(
            "speech_boost.limiter_attack_ms",
            &mut speech_boost.limiter_attack_ms,
        );
        number(
            "speech_boost.limiter_release_ms",
            &mut speech_boost.limiter_release_ms,
        );
        number(
            "speech_boost.limiter_lookahead_ms",
            &mut speech_boost.limiter_lookahead_ms,
        );
        let speech_boost_explicit = is_explicit("speech_boost.enabled");
        if let Ok(value) = reg.get_bool("speech_boost.enabled") {
            speech_boost.enabled = value;
        }
        if let Ok(value) = reg.get_int("speech_boost.hum_harmonics") {
            if let Ok(count) = usize::try_from(value) {
                speech_boost.hum_harmonics = count;
            }
        }
        if let Ok(text) = reg.get_text("speech_boost.name") {
            if !text.trim().is_empty() {
                speech_boost.name = text.trim().to_owned();
            }
        }
        if let Ok(text) = reg.get_text("speech_boost.language") {
            if let Ok(code) = disc_library::settings_registry::normalize_audio_language_code(&text)
            {
                speech_boost.language = code;
            }
        }
        crate::speech_boost::validate_structure(&speech_boost)?;
        if self.audio_format.is_some() {
            crate::speech_boost::validate(&speech_boost, track_rate)?;
        }
        self.speech_boost = Some(speech_boost);
        self.speech_boost_explicit = speech_boost_explicit;
        Ok(())
    }
}

/// Replace or append the canonical extension for `container` on `path`.
pub fn with_container_extension(path: &Path, container: RecordingContainer) -> PathBuf {
    let mut out = path.to_path_buf();
    out.set_extension(container.extension());
    out
}

// ---------------------------------------------------------------------------
// ITU-T H.265 / ISO/IEC 23008-2 Lossless 8x8 PCM-CU IDR Encoder (`hvc1`)
// ---------------------------------------------------------------------------

struct HevcBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl HevcBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn bit(&mut self, one: bool) {
        let byte_idx = self.bit_pos / 8;
        if byte_idx == self.bytes.len() {
            self.bytes.push(0);
        }
        if one {
            self.bytes[byte_idx] |= 1 << (7 - (self.bit_pos % 8));
        }
        self.bit_pos += 1;
    }

    fn bits(&mut self, count: usize, value: u64) {
        for shift in (0..count).rev() {
            self.bit(((value >> shift) & 1) != 0);
        }
    }

    fn zeroes(&mut self, count: usize) {
        for _ in 0..count {
            self.bit(false);
        }
    }

    fn ue(&mut self, value: u32) {
        let code = value + 1;
        let width = (32 - code.leading_zeros()) as usize;
        self.zeroes(width - 1);
        self.bits(width, u64::from(code));
    }

    fn se(&mut self, value: i32) {
        let code = if value <= 0 {
            ((-value) as u32) * 2
        } else {
            (value as u32) * 2 - 1
        };
        self.ue(code);
    }

    fn byte_align_one(&mut self) {
        self.bit(true);
        while self.bit_pos % 8 != 0 {
            self.bit(false);
        }
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.bit(true);
        while self.bit_pos % 8 != 0 {
            self.bit(false);
        }
        self.bytes
    }
}

/// Real ITU-T H.265 / ISO 23008-2 intra encoder using 16x16 PCM coding units
/// (`CtbLog2SizeY = 4`, `pcm_enabled_flag = 1`, `EncodeTerminate` CABAC coding).
pub(crate) struct HevcIntraEncoder {
    coded_w: usize,
    coded_h: usize,
    display_w: usize,
    display_h: usize,
    vps: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    hvcc: Vec<u8>,
}

impl HevcIntraEncoder {
    pub(crate) fn new(width: usize, height: usize, fps: (u32, u32)) -> Self {
        let coded_w = width.div_ceil(16) * 16;
        let coded_h = height.div_ceil(16) * 16;
        let vps = Self::build_vps();
        let sps = Self::build_sps(coded_w, coded_h, width, height, fps);
        let pps = Self::build_pps();
        let hvcc = crate::hevc_av1::build_hvcc(&crate::hevc_av1::HevcConfiguration {
            profile_tier_level: crate::hevc_av1::ProfileTierLevel {
                profile_idc: 1,
                level_idc: 120,
                ..crate::hevc_av1::ProfileTierLevel::default()
            },
            min_spatial_segmentation_idc: 0,
            parallelism_type: 0,
            chroma_format: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            average_frame_rate: 0,
            constant_frame_rate: 0,
            temporal_layers: 1,
            temporal_id_nested: true,
            nal_length_size: 4,
            arrays: vec![
                crate::hevc_av1::NalArray {
                    unit_type: crate::hevc_av1::VIDEO_PARAMETER_SET,
                    complete: true,
                    units: vec![vps.clone()],
                },
                crate::hevc_av1::NalArray {
                    unit_type: crate::hevc_av1::SEQUENCE_PARAMETER_SET,
                    complete: true,
                    units: vec![sps.clone()],
                },
                crate::hevc_av1::NalArray {
                    unit_type: crate::hevc_av1::PICTURE_PARAMETER_SET,
                    complete: true,
                    units: vec![pps.clone()],
                },
            ],
        });
        Self {
            coded_w,
            coded_h,
            display_w: width,
            display_h: height,
            vps,
            sps,
            pps,
            hvcc,
        }
    }

    fn wrap_nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
        let mut out = vec![unit_type << 1, 1];
        out.extend_from_slice(&crate::hevc_av1::insert_emulation_prevention(rbsp));
        out
    }

    fn build_vps() -> Vec<u8> {
        let mut b = HevcBitWriter::new();
        b.bits(4, 0);
        b.bit(true);
        b.bit(true);
        b.bits(6, 0);
        b.bits(3, 0);
        b.bit(true);
        b.bits(16, 0xffff);
        b.zeroes(3);
        b.bits(5, 1);
        b.bits(32, 0x6000_0000);
        b.bits(48, 0xB000_0000_0000);
        b.bits(8, 120);
        b.bit(true);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.bits(6, 0);
        b.ue(0);
        b.bit(false);
        b.bit(false);
        Self::wrap_nal(crate::hevc_av1::VIDEO_PARAMETER_SET, &b.finish_rbsp())
    }

    fn build_sps(
        coded_w: usize,
        coded_h: usize,
        display_w: usize,
        display_h: usize,
        fps: (u32, u32),
    ) -> Vec<u8> {
        let mut b = HevcBitWriter::new();
        b.bits(4, 0);
        b.bits(3, 0);
        b.bit(true);
        b.zeroes(3);
        b.bits(5, 1);
        b.bits(32, 0x6000_0000);
        b.bits(48, 0xB000_0000_0000);
        b.bits(8, 120);
        b.ue(0); // sps_seq_parameter_set_id
        b.ue(1); // chroma_format_idc = 4:2:0
        b.ue(coded_w as u32);
        b.ue(coded_h as u32);
        let need_crop = coded_w != display_w || coded_h != display_h;
        b.bit(need_crop);
        if need_crop {
            b.ue(0);
            b.ue(((coded_w - display_w) / 2) as u32);
            b.ue(0);
            b.ue(((coded_h - display_h) / 2) as u32);
        }
        b.ue(0); // bit_depth_luma_minus8
        b.ue(0); // bit_depth_chroma_minus8
        b.ue(0); // log2_max_pic_order_cnt_lsb_minus4
        b.bit(true);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.ue(1); // log2_min_luma_coding_block_size_minus3 = 1 (min CB = 16x16)
        b.ue(0); // log2_diff_max_min_luma_coding_block_size = 0 (CTB = 16x16, CtbLog2SizeY = 4)
        b.ue(0); // log2_min_luma_transform_block_size_minus2 = 0 (min TB = 4x4)
        b.ue(2); // log2_diff_max_min_luma_transform_block_size = 2 (max TB = 16x16)
        b.ue(0); // max_transform_hierarchy_depth_inter
        b.ue(0); // max_transform_hierarchy_depth_intra
        b.bit(false); // scaling_list_enabled_flag
        b.bit(false); // amp_enabled_flag
        b.bit(false); // sample_adaptive_offset_enabled_flag
        b.bit(true); // pcm_enabled_flag
        b.bits(4, 7); // pcm_sample_bit_depth_luma_minus1 = 7 (8-bit)
        b.bits(4, 7); // pcm_sample_bit_depth_chroma_minus1 = 7 (8-bit)
        b.ue(1); // log2_min_pcm_luma_coding_block_size_minus3 = 1 (16x16)
        b.ue(0); // log2_diff_max_min_pcm_luma_coding_block_size = 0 (16x16)
        b.bit(true); // pcm_loop_filter_disabled_flag
        b.ue(0); // num_short_term_ref_pic_sets
        b.bit(false); // long_term_ref_pics_present_flag
        b.bit(false); // sps_temporal_mvp_enabled_flag
        b.bit(false); // strong_intra_smoothing_enabled_flag
        b.bit(true); // vui_parameters_present_flag
        b.bit(false); // aspect_ratio_info_present_flag
        b.bit(false); // overscan_info_present_flag
        b.bit(false); // video_signal_type_present_flag
        b.bit(false); // chroma_loc_info_present_flag
        b.bit(false); // neutral_chroma_indication_flag
        b.bit(false); // field_seq_flag
        b.bit(false); // frame_field_info_present_flag
        b.bit(false); // default_display_window_flag
        b.bit(true); // vui_timing_info_present_flag
        b.bits(32, u64::from(fps.1.max(1)));
        b.bits(32, u64::from(fps.0.max(1)));
        b.bit(false); // vui_poc_proportional_to_timing_flag
        b.bit(false); // vui_hrd_parameters_present_flag
        b.bit(false); // bitstream_restriction_flag
        b.bit(false); // sps_extension_present_flag
        Self::wrap_nal(crate::hevc_av1::SEQUENCE_PARAMETER_SET, &b.finish_rbsp())
    }

    fn build_pps() -> Vec<u8> {
        let mut b = HevcBitWriter::new();
        b.ue(0);
        b.ue(0);
        b.bit(false);
        b.bit(false);
        b.bits(3, 0);
        b.bit(false);
        b.bit(false);
        b.ue(0);
        b.ue(0);
        b.se(0);
        b.bit(false);
        b.bit(false);
        b.bit(false);
        b.se(0);
        b.se(0);
        b.zeroes(10);
        b.ue(0);
        b.bit(false);
        b.bit(false);
        Self::wrap_nal(crate::hevc_av1::PICTURE_PARAMETER_SET, &b.finish_rbsp())
    }

    pub(crate) fn hvcc(&self) -> &[u8] {
        &self.hvcc
    }

    /// Encode one YUV420p picture into a 4-byte-length-prefixed `hvc1` IDR sample.
    pub(crate) fn encode_idr_hvcc(&self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let nal = self.encode_idr_nal(y, u, v);
        let mut out = Vec::with_capacity(4 + nal.len());
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(&nal);
        out
    }

    /// Encode one YUV420p picture into an IDR_W_RADL (NAL unit type 19) unit.
    ///
    /// Per ITU-T H.265 9.3.4.3.5, `pcm_flag` uses `EncodeTerminate(1)`:
    /// from the fresh/re-initialized CABAC engine (`ivlCurrRange = 510, ivlLow = 0`),
    /// `EncodeTerminate(1)` sets `ivlCurrRange = 2, ivlLow = 508`, writes 9 bits
    /// `0b111111100` (`508`) + stop bit `1` + zero alignment bits (`0b1111_1110, 0b0100_0000`),
    /// followed by raw 8-bit luma/chroma PCM samples and `InitCabac` (`ivlCurrRange = 510`)
    /// for the next CTU (`end_of_slice_segment_flag = 0` before each non-final CTU!).
    fn encode_idr_nal(&self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let mut b = HevcBitWriter::new();
        b.bit(true); // first_slice_segment_in_pic_flag = 1
        b.bit(false); // no_output_of_prior_pics_flag = 0
        b.ue(0); // slice_pic_parameter_set_id = 0
        b.ue(2); // slice_type = I (2)
        b.se(0); // slice_qp_delta = 0
        b.byte_align_one();

        let src_w = self.display_w;
        let src_h = self.display_h;
        let src_cw = src_w / 2;
        let src_ch = src_h / 2;
        let ctu_cols = self.coded_w / 16;
        let ctu_rows = self.coded_h / 16;
        let total_ctus = ctu_cols * ctu_rows;

        // Every 16x16 CTU is a single Coding Unit (`CtbLog2SizeY == MinCbLog2SizeY == 4`,
        // so `split_cu_flag` is absent).
        // - Before CTU 0: `InitCabac` (`range = 510`), `pcm_flag = 1` (`ivlOffset = 509 >= 508`),
        //   followed by 7 `pcm_alignment_zero_bit` zeros -> `[0xFE, 0x80]`.
        // - After each CTU's 384 PCM bytes, `InitCabac` (`range = 510`) runs:
        //   - For non-final CTUs (`idx + 1 < total_ctus`), `end_of_slice_segment_flag = 0`
        //     (`range = 510 -> 508`, `ivlOffset < 508`) and next CTU's `pcm_flag = 1`
        //     (`range = 508 -> 506`, `ivlOffset >= 506`) -> `ivlOffset = 507`, followed by
        //     7 `pcm_alignment_zero_bit` zeros -> `[0xFD, 0x80]`.
        //   - After the final CTU, `end_of_slice_segment_flag = 1` (`ivlOffset = 509 >= 508`,
        //     with bit 8 as `rbsp_stop_one_bit = 1` and 7 trailing zero bits) -> `[0xFE, 0x80]`.
        for idx in 0..total_ctus {
            let cy = idx / ctu_cols;
            let cx = idx % ctu_cols;
            let prefix = if idx == 0 { [0xFE, 0x80] } else { [0xFD, 0x80] };
            b.bytes.extend_from_slice(&prefix);
            b.bit_pos += 16;
            for dy in 0..16 {
                let py = (cy * 16 + dy).min(src_h - 1);
                for dx in 0..16 {
                    let px = (cx * 16 + dx).min(src_w - 1);
                    b.bytes.push(y[py * src_w + px]);
                    b.bit_pos += 8;
                }
            }
            for dy in 0..8 {
                let py = (cy * 8 + dy).min(src_ch - 1);
                for dx in 0..8 {
                    let px = (cx * 8 + dx).min(src_cw - 1);
                    b.bytes.push(u[py * src_cw + px]);
                    b.bit_pos += 8;
                }
            }
            for dy in 0..8 {
                let py = (cy * 8 + dy).min(src_ch - 1);
                for dx in 0..8 {
                    let px = (cx * 8 + dx).min(src_cw - 1);
                    b.bytes.push(v[py * src_cw + px]);
                    b.bit_pos += 8;
                }
            }
        }
        b.bytes.extend_from_slice(&[0xFE, 0x80]);
        b.bit_pos += 16;
        Self::wrap_nal(19, &b.bytes)
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust AV1 Intra Encoder (`av01` / `av1C`, AOMedia AV1 Specification v1.0.0)
// ---------------------------------------------------------------------------

struct Av1BitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl Av1BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn bit(&mut self, one: bool) {
        let byte_idx = self.bit_pos / 8;
        if byte_idx == self.bytes.len() {
            self.bytes.push(0);
        }
        if one {
            self.bytes[byte_idx] |= 1 << (7 - (self.bit_pos % 8));
        }
        self.bit_pos += 1;
    }

    fn u(&mut self, count: usize, value: u64) {
        for shift in (0..count).rev() {
            self.bit(((value >> shift) & 1) != 0);
        }
    }

    fn uvlc(&mut self, value: u64) {
        let code = value + 1;
        let leading = (63 - code.leading_zeros()) as usize;
        for _ in 0..leading {
            self.bit(false);
        }
        self.bit(true);
        if leading > 0 {
            self.u(leading, code - (1u64 << leading));
        }
    }

    fn byte_align_zero(&mut self) {
        while self.bit_pos % 8 != 0 {
            self.bit(false);
        }
    }

    fn finish_trailing_bits(mut self) -> Vec<u8> {
        self.bit(true);
        self.byte_align_zero();
        self.bytes
    }

    fn finish_aligned(mut self) -> Vec<u8> {
        self.byte_align_zero();
        self.bytes
    }
}

fn av1_leb128(mut value: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(4);
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
    out
}

fn av1_wrap_obu(unit_type: u8, payload: &[u8]) -> Vec<u8> {
    let size = av1_leb128(payload.len() as u64);
    let mut out = Vec::with_capacity(1 + size.len() + payload.len());
    out.push(((unit_type & 0x0F) << 3) | 0x02);
    out.extend_from_slice(&size);
    out.extend_from_slice(payload);
    out
}

/// AV1 Daala multi-symbol arithmetic range encoder (spec §8.2, `disable_cdf_update = 1`).
struct Av1MsacEncoder {
    low: u64,
    rng: u16,
    cnt: i16,
    precarry: Vec<u16>,
}

impl Av1MsacEncoder {
    fn new() -> Self {
        Self {
            low: 0,
            rng: 0x8000,
            cnt: -9,
            precarry: Vec::with_capacity(256),
        }
    }

    fn normalize(&mut self) {
        let d = self.rng.leading_zeros() as i16;
        self.low <<= d;
        self.rng <<= d;
        self.cnt += d;
        while self.cnt >= 0 {
            let shift = (self.cnt + 16) as u32;
            self.precarry.push((self.low >> shift) as u16);
            self.low &= (1u64 << shift) - 1;
            self.cnt -= 8;
        }
    }

    /// Encode `sym` in `0..n` using an ascending Q15 CDF slice (`cdf.len() >= n - 1`).
    fn put_symbol(&mut self, cdf: &[u16], sym: usize, n: usize) {
        let u = if sym == 0 {
            self.rng
        } else {
            let fl = 32_768u32.saturating_sub(u32::from(cdf[sym - 1]));
            (((u32::from(self.rng >> 8) * (fl >> 6)) >> 1) as u16)
                .wrapping_add(4 * (n - sym) as u16)
        };
        let v = if sym + 1 >= n {
            0
        } else {
            let fh = 32_768u32.saturating_sub(u32::from(cdf[sym]));
            (((u32::from(self.rng >> 8) * (fh >> 6)) >> 1) as u16)
                .wrapping_add(4 * (n - sym - 1) as u16)
        };
        self.low = self.low.wrapping_add(u64::from(self.rng - u));
        self.rng = u - v;
        self.normalize();
    }

    fn put_bool_cdf(&mut self, cdf0: u16, bit: bool) {
        let c = [cdf0];
        self.put_symbol(&c, usize::from(bit), 2);
    }

    fn put_bit_equiprobable(&mut self, bit: bool) {
        let v = (((u32::from(self.rng >> 8) * (16_384 >> 6)) >> 1) as u16) + 4;
        if bit {
            self.low = self.low.wrapping_add(u64::from(self.rng - v));
            self.rng = v;
        } else {
            self.rng -= v;
        }
        self.normalize();
    }

    fn put_golomb(&mut self, value: u32) {
        let x = value + 1;
        let bits = 32 - x.leading_zeros();
        let leading = bits.saturating_sub(1);
        for _ in 0..leading {
            self.put_bit_equiprobable(false);
        }
        self.put_bit_equiprobable(true);
        for shift in (0..leading).rev() {
            self.put_bit_equiprobable(((x >> shift) & 1) != 0);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        // Choose a value strictly inside [low, low + rng) with bit 14 (the
        // `exit_symbol` trailing bit at `trailingBitPosition`) equal to 1 and
        // all lower bits equal to 0. Because `rng >= 0x8000`, `e` always lies
        // strictly within `[low, low + rng)`.
        let mut e = (self.low + 0x3FFF) & !0x3FFF;
        if (e & 0x4000) == 0 {
            e += 0x4000;
        }
        e <<= 16;
        self.cnt += 16;
        while self.cnt >= 7 {
            let shift = (self.cnt + 16) as u32;
            self.precarry.push((e >> shift) as u16);
            e &= (1u64 << shift) - 1;
            self.cnt -= 8;
        }
        let mut out = vec![0u8; self.precarry.len()];
        let mut carry = 0u16;
        for i in (0..self.precarry.len()).rev() {
            let v = self.precarry[i] + carry;
            out[i] = (v & 0xFF) as u8;
            carry = v >> 8;
        }
        out
    }
}

// Verified AOMedia AV1 Specification v1.0.0 Section 9.3 default Q15 CDF tables
// (`qctx = 0`, `tx_size = TX_4X4`, `disable_cdf_update = 1`).
const AV1_PART_8X8_CDF: [[u16; 3]; 4] = [
    [19_132, 25_510, 30_392],
    [13_928, 19_855, 28_540],
    [12_522, 23_679, 28_629],
    [9_896, 18_783, 25_853],
];
const AV1_PART_16X16_CDF: [[u16; 9]; 4] = [
    [15_597, 20_929, 24_571, 26_706, 27_664, 28_821, 29_601, 30_571, 31_902],
    [7_925, 11_043, 16_785, 22_470, 23_971, 25_043, 26_651, 28_701, 29_834],
    [5_414, 13_269, 15_111, 20_488, 22_360, 24_500, 25_537, 26_336, 32_117],
    [2_662, 6_362, 8_614, 20_860, 23_053, 24_778, 26_436, 27_829, 31_171],
];
const AV1_PART_32X32_CDF: [[u16; 9]; 4] = [
    [18_462, 20_920, 23_124, 27_647, 28_227, 29_049, 29_519, 30_178, 31_544],
    [7_689, 9_060, 12_056, 24_992, 25_660, 26_182, 26_951, 28_041, 29_052],
    [6_015, 9_009, 10_062, 24_544, 25_409, 26_545, 27_071, 27_526, 32_047],
    [1_394, 2_208, 2_796, 28_614, 29_061, 29_466, 29_840, 30_185, 31_899],
];
const AV1_PART_64X64_CDF: [[u16; 9]; 4] = [
    [20_137, 21_547, 23_078, 29_566, 29_837, 30_261, 30_524, 30_892, 31_724],
    [6_732, 7_490, 9_497, 27_944, 28_250, 28_515, 28_969, 29_630, 30_104],
    [5_945, 7_663, 8_348, 28_683, 29_117, 29_749, 30_064, 30_298, 32_238],
    [870, 1_212, 1_487, 31_198, 31_394, 31_574, 31_743, 31_881, 32_332],
];
const AV1_SKIP_CDF: [u16; 3] = [31_671, 16_515, 4_576];
// Default_Intra_Frame_Y_Mode_Cdf[0][0] (above=DC_PRED, left=DC_PRED, Intra_Mode_Context[DC_PRED]=0)
const AV1_KF_Y_DC_CDF0: u16 = 15_588;
// Default_Uv_Mode_Cfl_Allowed_Cdf[DC_PRED][0] (Lossless=1 && BLOCK_8X8 chroma residual is BLOCK_4X4)
const AV1_UV_DC_CFL_ALLOWED_CDF0: u16 = 10_407;
const AV1_TXB_SKIP_4X4_Q0_CDF: [u16; 13] = [
    31_849, 5_892, 12_112, 21_935, 20_289, 27_473, 32_487, 7_654, 19_473, 29_984, 9_961, 30_242,
    32_117,
];
const AV1_EOB_PT_16_Q0_CDF: [[u16; 4]; 2] = [
    [840, 1_039, 1_980, 4_895],
    [3_247, 4_950, 9_688, 14_563],
];
// Default_Eob_Extra_Cdf[qctx=0][txSz=TX_4X4][ptype][0..3]
const AV1_EOB_EXTRA_4X4_Q0_CDF: [[u16; 3]; 2] = [
    [16_961, 17_223, 7_621],
    [19_069, 22_525, 13_377],
];
// Default_Dc_Sign_Cdf[qctx=0][ptype][ctx]
const AV1_DC_SIGN_Q0_CDF: [[u16; 3]; 2] = [
    [16_000, 13_056, 18_816],
    [15_232, 12_928, 17_280],
];
// Default_Coeff_Base_Eob_Cdf[qctx=0][txSz=TX_4X4][ptype][0..4]
const AV1_COEFF_BASE_EOB_4X4_Q0_CDF: [[[u16; 2]; 4]; 2] = [
    [
        [17_837, 29_055],
        [29_600, 31_446],
        [30_844, 31_878],
        [24_926, 28_948],
    ],
    [
        [21_365, 30_026],
        [30_512, 32_423],
        [31_658, 32_621],
        [29_630, 31_881],
    ],
];
// Default_Coeff_Base_Cdf[qctx=0][txSz=TX_4X4][ptype][0..26] (2D TX_4X4 uses contexts 0..=25)
const AV1_COEFF_BASE_4X4_Q0_CDF: [[[u16; 3]; 26]; 2] = [
    [
        [4_034, 8_930, 12_727],
        [18_082, 29_741, 31_877],
        [12_596, 26_124, 30_493],
        [9_446, 21_118, 27_005],
        [6_308, 15_141, 21_279],
        [2_463, 6_357, 9_783],
        [20_667, 30_546, 31_929],
        [13_043, 26_123, 30_134],
        [8_151, 18_757, 24_778],
        [5_255, 12_839, 18_632],
        [2_820, 7_206, 11_161],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [15_736, 27_553, 30_604],
        [11_210, 23_794, 28_787],
        [5_947, 13_874, 19_701],
        [4_215, 9_323, 13_891],
        [2_833, 6_462, 10_059],
    ],
    [
        [6_302, 16_444, 21_761],
        [23_040, 31_538, 32_475],
        [15_196, 28_452, 31_496],
        [10_020, 22_946, 28_514],
        [6_533, 16_862, 23_501],
        [3_538, 9_816, 15_076],
        [24_444, 31_875, 32_525],
        [15_881, 28_924, 31_635],
        [9_922, 22_873, 28_466],
        [6_527, 16_966, 23_691],
        [4_114, 11_303, 17_220],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [8_192, 16_384, 24_576],
        [20_201, 30_770, 32_209],
        [14_754, 28_071, 31_258],
        [8_378, 20_186, 26_517],
        [5_916, 15_299, 21_978],
        [4_268, 11_583, 17_901],
    ],
];
// Default_Coeff_Br_Cdf[qctx=0][txSz=TX_4X4][ptype][0..21]
const AV1_COEFF_BR_4X4_Q0_CDF: [[[u16; 3]; 21]; 2] = [
    [
        [14_298, 20_718, 24_174],
        [12_536, 19_601, 23_789],
        [8_712, 15_051, 19_503],
        [6_170, 11_327, 15_434],
        [4_742, 8_926, 12_538],
        [3_803, 7_317, 10_546],
        [1_696, 3_317, 4_871],
        [14_392, 19_951, 22_756],
        [15_978, 23_218, 26_818],
        [12_187, 19_474, 23_889],
        [9_176, 15_640, 20_259],
        [7_068, 12_655, 17_028],
        [5_656, 10_442, 14_472],
        [2_580, 4_992, 7_244],
        [12_136, 18_049, 21_426],
        [13_784, 20_721, 24_481],
        [10_836, 17_621, 21_900],
        [8_372, 14_444, 18_847],
        [6_523, 11_779, 16_000],
        [5_337, 9_898, 13_760],
        [3_034, 5_860, 8_462],
    ],
    [
        [15_967, 22_905, 26_286],
        [13_534, 20_654, 24_579],
        [9_504, 16_092, 20_535],
        [6_975, 12_568, 16_903],
        [5_364, 10_091, 14_020],
        [4_357, 8_370, 11_857],
        [2_506, 4_934, 7_218],
        [23_032, 28_815, 30_936],
        [19_540, 26_704, 29_719],
        [15_158, 22_969, 27_097],
        [11_408, 18_865, 23_650],
        [8_885, 15_448, 20_250],
        [7_108, 12_853, 17_416],
        [4_231, 8_041, 11_480],
        [19_823, 26_490, 29_156],
        [18_890, 25_929, 28_932],
        [15_660, 23_491, 27_433],
        [12_147, 19_776, 24_488],
        [9_728, 16_774, 21_649],
        [7_919, 14_277, 19_066],
        [5_440, 10_170, 14_185],
    ],
];
const AV1_DEFAULT_SCAN_4X4: [usize; 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
];
const AV1_COEFF_BASE_CTX_OFFSET_4X4: [[usize; 4]; 4] = [
    [0, 1, 6, 6],
    [1, 6, 6, 21],
    [6, 6, 21, 21],
    [6, 21, 21, 21],
];
const AV1_SIG_REF_DIFF_OFFSET_2D: [(isize, isize); 5] = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)];
const AV1_MAG_REF_OFFSET_2D: [(isize, isize); 3] = [(0, 1), (1, 0), (1, 1)];

/// AV1 Spec §8.3.2 `split_or_horz` / `split_or_vert` derived binary CDF0.
/// `horizontal_edge == true` means `!has_rows && has_cols` (`split_or_horz`);
/// `horizontal_edge == false` means `has_rows && !has_cols` (`split_or_vert`).
fn av1_part_split_prob(cdf: &[u16; 9], horizontal_edge: bool) -> u16 {
    let p_horz = cdf[1].saturating_sub(cdf[0]);
    let p_vert = cdf[2].saturating_sub(cdf[1]);
    let p_split = cdf[3].saturating_sub(cdf[2]);
    let p_horz_a = cdf[4].saturating_sub(cdf[3]);
    let p_horz_b = cdf[5].saturating_sub(cdf[4]);
    let p_vert_a = cdf[6].saturating_sub(cdf[5]);
    let p_vert_b = cdf[7].saturating_sub(cdf[6]);
    let p_horz_4 = cdf[8].saturating_sub(cdf[7]);
    let p_vert_4 = 32_768u16.saturating_sub(cdf[8]);
    let psum = if horizontal_edge {
        // split_or_horz
        p_vert
            .saturating_add(p_split)
            .saturating_add(p_horz_a)
            .saturating_add(p_vert_a)
            .saturating_add(p_vert_b)
            .saturating_add(p_vert_4)
    } else {
        // split_or_vert
        p_horz
            .saturating_add(p_split)
            .saturating_add(p_horz_a)
            .saturating_add(p_horz_b)
            .saturating_add(p_vert_a)
            .saturating_add(p_horz_4)
    };
    32_768u16.saturating_sub(psum).clamp(1, 32_767)
}

/// Exact reversible 1D forward 4-point Walsh-Hadamard transform (exact integer
/// inverse of AOMedia AV1 Specification §7.13.2.10 `iwht1d(shift = 0)`).
#[inline]
fn av1_fwht1d_4(x: [i32; 4]) -> [i32; 4] {
    let a1 = x[0] + x[1];
    let d1 = x[3] - x[2];
    let e = (a1 - d1) >> 1;
    let q3 = e - x[1];
    let q1 = e - x[2];
    let q0 = a1 - q1;
    let q2 = d1 + q3;
    [q0, q1, q2, q3]
}

/// Exact AOMedia AV1 Specification §7.13.2.10 1D inverse 4-point Walsh-Hadamard transform.
#[inline]
fn av1_iwht1d_4(t: [i32; 4], shift: u32) -> [i32; 4] {
    let mut a = t[0] >> shift;
    let mut c = t[1] >> shift;
    let mut d = t[2] >> shift;
    let mut b = t[3] >> shift;
    a += c;
    d -= b;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    [a, b, c, d]
}

/// Exact 2D forward 4×4 reversible Walsh-Hadamard transform for AV1 lossless
/// mode (`CodedLossless = 1`). Because AV1 §7.13.3 applies row `iwht(shift=2)`
/// on `Quant * 4` followed by column `iwht(shift=0)`, the exact inverse applies
/// column `fwht` first and row `fwht` second.
fn av1_fwht4x4_lossless(residual: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for col in 0..4 {
        let out = av1_fwht1d_4([
            residual[col],
            residual[4 + col],
            residual[8 + col],
            residual[12 + col],
        ]);
        tmp[col] = out[0];
        tmp[4 + col] = out[1];
        tmp[8 + col] = out[2];
        tmp[12 + col] = out[3];
    }
    let mut quant = [0i32; 16];
    for row in 0..4 {
        let out = av1_fwht1d_4([
            tmp[row * 4],
            tmp[row * 4 + 1],
            tmp[row * 4 + 2],
            tmp[row * 4 + 3],
        ]);
        quant[row * 4] = out[0];
        quant[row * 4 + 1] = out[1];
        quant[row * 4 + 2] = out[2];
        quant[row * 4 + 3] = out[3];
    }
    quant
}

/// Exact AOMedia AV1 Specification §7.13.3 2D inverse 4×4 Walsh-Hadamard
/// transform for lossless mode (`dc_q(0) = ac_q(0) = 4`, row `shift = 2`,
/// column `shift = 0`).
fn av1_iwht4x4_lossless(quant: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for row in 0..4 {
        let deq = [
            (quant[row * 4] * 4).clamp(-32_768, 32_767),
            (quant[row * 4 + 1] * 4).clamp(-32_768, 32_767),
            (quant[row * 4 + 2] * 4).clamp(-32_768, 32_767),
            (quant[row * 4 + 3] * 4).clamp(-32_768, 32_767),
        ];
        let out = av1_iwht1d_4(deq, 2);
        for col in 0..4 {
            tmp[row * 4 + col] = out[col].clamp(-32_768, 32_767);
        }
    }
    let mut residual = [0i32; 16];
    for col in 0..4 {
        let out = av1_iwht1d_4(
            [tmp[col], tmp[4 + col], tmp[8 + col], tmp[12 + col]],
            0,
        );
        residual[col] = out[0];
        residual[4 + col] = out[1];
        residual[8 + col] = out[2];
        residual[12 + col] = out[3];
    }
    residual
}

#[inline]
fn av1_coeff_base_eob_ctx_4x4(c: usize) -> usize {
    if c == 0 {
        0
    } else if c <= 2 {
        1
    } else if c <= 4 {
        2
    } else {
        3
    }
}

#[inline]
fn av1_coeff_base_ctx_4x4(pos: usize, levels: &[u32; 16]) -> usize {
    if pos == 0 {
        return 0;
    }
    let row = (pos >> 2) as isize;
    let col = (pos & 3) as isize;
    let mut mag = 0u32;
    for &(dr, dc) in &AV1_SIG_REF_DIFF_OFFSET_2D {
        let nr = row + dr;
        let nc = col + dc;
        if (0..4).contains(&nr) && (0..4).contains(&nc) {
            mag += levels[(nr as usize) * 4 + (nc as usize)].min(3);
        }
    }
    let ctx = ((mag + 1) >> 1).min(4) as usize;
    ctx + AV1_COEFF_BASE_CTX_OFFSET_4X4[row as usize][col as usize]
}

#[inline]
fn av1_coeff_br_ctx_4x4(pos: usize, levels: &[u32; 16]) -> usize {
    let row = (pos >> 2) as isize;
    let col = (pos & 3) as isize;
    let mut mag = 0u32;
    for &(dr, dc) in &AV1_MAG_REF_OFFSET_2D {
        let nr = row + dr;
        let nc = col + dc;
        if (0..4).contains(&nr) && (0..4).contains(&nc) {
            mag += levels[(nr as usize) * 4 + (nc as usize)].min(15);
        }
    }
    let mag_ctx = ((mag + 1) >> 1).min(6) as usize;
    if pos == 0 {
        mag_ctx
    } else if row < 2 && col < 2 {
        mag_ctx + 7
    } else {
        mag_ctx + 14
    }
}

/// Pure-Rust AV1 Main Profile (8-bit 4:2:0) all-intra encoder emitting spec-compliant
/// `OBU_SEQUENCE_HEADER`, `av1C`, `OBU_TEMPORAL_DELIMITER`, and bit-exact lossless
/// `TX_4X4` `WHT_WHT` `OBU_FRAME`s preserving every source luma and chroma sample.
struct Av1IntraEncoder {
    width: usize,
    height: usize,
    seq_obu: Vec<u8>,
    av1c: Vec<u8>,
    last_sample: Option<Vec<u8>>,
}

impl Av1IntraEncoder {
    fn new(options: &ContainerEncodeOptions) -> R<Self> {
        let width = options.width;
        let height = options.height;
        let fps = (options.fps.0.max(1), options.fps.1.max(1));
        let primaries = if options.write_colr_nclx {
            options.color_primaries.min(255) as u8
        } else {
            1
        };
        let transfer = if options.write_colr_nclx {
            options.transfer_characteristics.min(255) as u8
        } else {
            1
        };
        let matrix = if options.write_colr_nclx {
            options.matrix_coefficients.min(255) as u8
        } else {
            1
        };
        let seq_obu = Self::build_sequence_header(
            width,
            height,
            fps,
            primaries,
            transfer,
            matrix,
            options.full_range,
        );
        let av1c = crate::hevc_av1::build_av1c_from_sequence_header(&seq_obu)?;
        Ok(Self {
            width,
            height,
            seq_obu,
            av1c,
            last_sample: None,
        })
    }

    fn build_sequence_header(
        width: usize,
        height: usize,
        fps: (u32, u32),
        primaries: u8,
        transfer: u8,
        matrix: u8,
        full_range: bool,
    ) -> Vec<u8> {
        let mut b = Av1BitWriter::new();
        b.u(3, 0); // seq_profile = 0 (Main, 8-bit 4:2:0)
        b.u(1, 0); // still_picture = 0
        b.u(1, 0); // reduced_still_picture_header = 0
        b.u(1, 1); // timing_info_present_flag = 1
        b.u(32, u64::from(fps.1.max(1))); // num_units_in_display_tick
        b.u(32, u64::from(fps.0.max(1))); // time_scale
        b.u(1, 1); // equal_picture_interval = 1
        b.uvlc(0); // num_ticks_per_picture_minus_1 = 0
        b.u(1, 0); // decoder_model_info_present_flag = 0
        b.u(1, 0); // initial_display_delay_present_flag = 0
        b.u(5, 0); // operating_points_cnt_minus_1 = 0
        b.u(12, 0); // operating_point_idc[0] = 0
        let pixels = width.saturating_mul(height);
        let level_idx: u8 = if pixels <= 921_600 {
            4 // 3.0
        } else if pixels <= 2_073_600 {
            8 // 4.0
        } else {
            12 // 5.0
        };
        b.u(5, u64::from(level_idx));
        if level_idx > 7 {
            b.u(1, 0); // seq_tier[0] = Main
        }
        let w_m1 = (width.max(1) - 1) as u32;
        let h_m1 = (height.max(1) - 1) as u32;
        let w_bits = (32 - w_m1.leading_zeros()).clamp(1, 16) as usize;
        let h_bits = (32 - h_m1.leading_zeros()).clamp(1, 16) as usize;
        b.u(4, (w_bits - 1) as u64);
        b.u(4, (h_bits - 1) as u64);
        b.u(w_bits, u64::from(w_m1));
        b.u(h_bits, u64::from(h_m1));
        b.u(1, 0); // frame_id_numbers_present_flag = 0
        b.u(1, 0); // use_128x128_superblock = 0 (64x64)
        b.u(1, 0); // enable_filter_intra = 0
        b.u(1, 0); // enable_intra_edge_filter = 0
        b.u(1, 0); // enable_interintra_compound = 0
        b.u(1, 0); // enable_masked_compound = 0
        b.u(1, 0); // enable_warped_motion = 0
        b.u(1, 0); // enable_dual_filter = 0
        b.u(1, 0); // enable_order_hint = 0
        b.u(1, 0); // seq_choose_screen_content_tools = 0
        b.u(1, 0); // seq_force_screen_content_tools = 0
        b.u(1, 0); // enable_superres = 0
        b.u(1, 0); // enable_cdef = 0
        b.u(1, 0); // enable_restoration = 0
        // color_config()
        b.u(1, 0); // high_bitdepth = 0 (8-bit)
        b.u(1, 0); // mono_chrome = 0
        b.u(1, 1); // color_description_present_flag = 1
        b.u(8, u64::from(primaries));
        b.u(8, u64::from(transfer));
        b.u(8, u64::from(matrix));
        b.u(1, u64::from(full_range));
        b.u(2, 0); // chroma_sample_position = CSP_UNKNOWN
        b.u(1, 0); // separate_uv_delta_q = 0
        b.u(1, 0); // film_grain_params_present = 0
        av1_wrap_obu(crate::hevc_av1::OBU_SEQUENCE_HEADER, &b.finish_trailing_bits())
    }

    fn build_uncompressed_header(&self) -> Vec<u8> {
        let mut b = Av1BitWriter::new();
        b.u(1, 0); // show_existing_frame = 0
        b.u(2, 0); // frame_type = KEY_FRAME
        b.u(1, 1); // show_frame = 1
        b.u(1, 1); // disable_cdf_update = 1
        b.u(1, 0); // frame_size_override_flag = 0
        b.u(1, 0); // render_and_frame_size_different = 0
        // tile_info(): 1x1 uniform tile
        b.u(1, 1); // uniform_tile_spacing_flag = 1
        let mi_cols = 2 * ((self.width + 7) >> 3);
        let mi_rows = 2 * ((self.height + 7) >> 3);
        let sb_cols = mi_cols.div_ceil(16);
        let sb_rows = mi_rows.div_ceil(16);
        let max_tile_cols = sb_cols.min(64);
        let max_tile_rows = sb_rows.min(64);
        if max_tile_cols > 1 {
            b.u(1, 0); // increment_tile_cols_log2 = 0 (1 tile col)
        }
        if max_tile_rows > 1 {
            b.u(1, 0); // increment_tile_rows_log2 = 0 (1 tile row)
        }
        // quantization_params(): base_q_idx = 0 => CodedLossless = 1 (TX_4X4 WHT_WHT)
        b.u(8, 0); // base_q_idx = 0
        b.u(1, 0); // DeltaQYDc present = 0
        b.u(1, 0); // DeltaQUDc present = 0
        b.u(1, 0); // DeltaQUAc present = 0
        b.u(1, 0); // using_qmatrix = 0
        // segmentation_params()
        b.u(1, 0); // segmentation_enabled = 0
        // delta_q_params(), loop_filter_params(), read_tx_mode() omitted because CodedLossless == 1
        b.u(1, 0); // reduced_tx_set = 0
        b.finish_aligned()
    }

    /// Encode all 16 Walsh-Hadamard transform coefficients of a lossless `TX_4X4`
    /// block per AOMedia AV1 Specification v1.0.0 §5.11.39 (`coeffs()`), returning
    /// `(cul_level, dc_category)` for neighbor context updates.
    fn encode_tx4x4_lossless(
        ec: &mut Av1MsacEncoder,
        ptype: usize,
        txb_skip_ctx: usize,
        dc_sign_ctx: usize,
        quant: &[i32; 16],
    ) -> (u8, u8) {
        let mut eob = 0usize;
        for (c, &pos) in AV1_DEFAULT_SCAN_4X4.iter().enumerate() {
            if quant[pos] != 0 {
                eob = c + 1;
            }
        }
        if eob == 0 {
            ec.put_bool_cdf(AV1_TXB_SKIP_4X4_Q0_CDF[txb_skip_ctx], true);
            return (0, 0);
        }
        ec.put_bool_cdf(AV1_TXB_SKIP_4X4_Q0_CDF[txb_skip_ctx], false);

        // Signal `eob_pt_16` and optional `eob_extra` + equiprobable `eob_extra_bit`s.
        let (eob_pt, base_eob, extra_bits) = if eob == 1 {
            (1usize, 1usize, 0usize)
        } else if eob == 2 {
            (2, 2, 0)
        } else if eob <= 4 {
            (3, 3, 1)
        } else if eob <= 8 {
            (4, 5, 2)
        } else {
            (5, 9, 3)
        };
        ec.put_symbol(&AV1_EOB_PT_16_Q0_CDF[ptype], eob_pt - 1, 5);
        if extra_bits > 0 {
            let offset = eob - base_eob;
            let top_bit = ((offset >> (extra_bits - 1)) & 1) != 0;
            ec.put_bool_cdf(AV1_EOB_EXTRA_4X4_Q0_CDF[ptype][eob_pt - 3], top_bit);
            for shift in (0..(extra_bits - 1)).rev() {
                ec.put_bit_equiprobable(((offset >> shift) & 1) != 0);
            }
        }

        // Reverse-scan magnitude pass: `coeff_base_eob` / `coeff_base` + `coeff_br`.
        let mut coded_levels = [0u32; 16];
        for c in (0..eob).rev() {
            let pos = AV1_DEFAULT_SCAN_4X4[c];
            let abs_v = quant[pos].unsigned_abs();
            let mut level = if c == eob - 1 {
                let ctx = av1_coeff_base_eob_ctx_4x4(c);
                let sym = (abs_v.saturating_sub(1)).min(2) as usize;
                ec.put_symbol(&AV1_COEFF_BASE_EOB_4X4_Q0_CDF[ptype][ctx], sym, 3);
                (sym as u32) + 1
            } else {
                let ctx = av1_coeff_base_ctx_4x4(pos, &coded_levels);
                let sym = abs_v.min(3) as usize;
                ec.put_symbol(&AV1_COEFF_BASE_4X4_Q0_CDF[ptype][ctx], sym, 4);
                sym as u32
            };
            if level > 2 {
                let br_ctx = av1_coeff_br_ctx_4x4(pos, &coded_levels);
                for _ in 0..4 {
                    let rem = abs_v.saturating_sub(level);
                    let br = rem.min(3) as usize;
                    ec.put_symbol(&AV1_COEFF_BR_4X4_Q0_CDF[ptype][br_ctx], br, 4);
                    level += br as u32;
                    if br < 3 {
                        break;
                    }
                }
            }
            coded_levels[pos] = level;
        }

        // Forward-scan signs + exp-Golomb remainder for levels > NUM_BASE_LEVELS + COEFF_BASE_RANGE (14).
        let mut cul_level = 0u32;
        let mut dc_category = 0u8;
        for c in 0..eob {
            let pos = AV1_DEFAULT_SCAN_4X4[c];
            let val = quant[pos];
            let abs_v = val.unsigned_abs();
            if abs_v != 0 {
                if c == 0 {
                    ec.put_bool_cdf(AV1_DC_SIGN_Q0_CDF[ptype][dc_sign_ctx], val < 0);
                    dc_category = if val < 0 { 1 } else { 2 };
                } else {
                    ec.put_bit_equiprobable(val < 0);
                }
            }
            if coded_levels[pos] > 14 {
                ec.put_golomb(abs_v - 15);
            }
            cul_level = cul_level.saturating_add(abs_v & 0xFFFFF);
        }
        (cul_level.min(63) as u8, dc_category)
    }

    fn dc_predict_4x4(plane: &[u8], stride: usize, x: usize, y: usize) -> i32 {
        let have_above = y > 0;
        let have_left = x > 0;
        match (have_above, have_left) {
            (false, false) => 128,
            (true, false) => {
                let mut sum = 0i32;
                for dx in 0..4 {
                    sum += i32::from(plane[(y - 1) * stride + x + dx]);
                }
                (sum + 2) >> 2
            }
            (false, true) => {
                let mut sum = 0i32;
                for dy in 0..4 {
                    sum += i32::from(plane[(y + dy) * stride + (x - 1)]);
                }
                (sum + 2) >> 2
            }
            (true, true) => {
                let mut sum = 0i32;
                for dx in 0..4 {
                    sum += i32::from(plane[(y - 1) * stride + x + dx]);
                }
                for dy in 0..4 {
                    sum += i32::from(plane[(y + dy) * stride + (x - 1)]);
                }
                (sum + 4) >> 3
            }
        }
    }

    #[inline]
    fn luma_txb_skip_ctx_4x4(top: u8, left: u8) -> usize {
        if top == 0 && left == 0 {
            1
        } else if top == 0 || left == 0 {
            2 + usize::from(top.max(left) > 3)
        } else if top.max(left) <= 3 {
            4
        } else if top.min(left) <= 3 {
            5
        } else {
            6
        }
    }

    #[inline]
    fn dc_sign_ctx_from_categories(above_cat: u8, left_cat: u8) -> usize {
        let mut dc_sign = 0i32;
        for cat in [above_cat, left_cat] {
            if cat == 1 {
                dc_sign -= 1;
            } else if cat == 2 {
                dc_sign += 1;
            }
        }
        if dc_sign < 0 {
            1
        } else if dc_sign > 0 {
            2
        } else {
            0
        }
    }

    fn encode_partition_8x8_tree(
        ec: &mut Av1MsacEncoder,
        r: usize,
        c: usize,
        bsl: usize,
        mi_rows: usize,
        mi_cols: usize,
        src_y: &[u8],
        src_u: &[u8],
        src_v: &[u8],
        w: usize,
        h: usize,
        rec_y: &mut [u8],
        rec_u: &mut [u8],
        rec_v: &mut [u8],
        rec_w: usize,
        rec_cw: usize,
        lvl_y: &mut [u8],
        lvl_u: &mut [u8],
        lvl_v: &mut [u8],
        dc_y: &mut [u8],
        dc_u: &mut [u8],
        dc_v: &mut [u8],
        y4_cols: usize,
        c4_cols: usize,
    ) {
        if r >= mi_rows || c >= mi_cols {
            return;
        }
        let step = 1usize << bsl; // MI units (4px each): bsl 4=16 (64px), 3=8 (32px), 2=4 (16px), 1=2 (8px)
        let half = step >> 1;
        let has_rows = r + half < mi_rows;
        let has_cols = c + half < mi_cols;
        if bsl == 1 {
            // 8x8 block: always emit PARTITION_NONE (symbol 0), ctx = 0 because every neighbor is 8x8 (width_log2 == bsl).
            ec.put_symbol(&AV1_PART_8X8_CDF[0], 0, 4);
            // skip = 0 (ctx = 0 because no previous block skipped), y_mode = DC_PRED, uv_mode = UV_DC_PRED.
            ec.put_bool_cdf(AV1_SKIP_CDF[0], false);
            let y_cdf = [AV1_KF_Y_DC_CDF0];
            ec.put_symbol(&y_cdf, 0, 13);
            let uv_cdf = [AV1_UV_DC_CFL_ALLOWED_CDF0];
            ec.put_symbol(&uv_cdf, 0, 14);

            // Four 4x4 lossless WHT_WHT luma TUs inside this 8x8 block.
            let bx_px = c * 4;
            let by_px = r * 4;
            for ty in 0..2 {
                for tx in 0..2 {
                    let px = bx_px + tx * 4;
                    let py = by_px + ty * 4;
                    let t4x = px / 4;
                    let t4y = py / 4;
                    let pred = Self::dc_predict_4x4(rec_y, rec_w, px, py);
                    let mut residual = [0i32; 16];
                    for dy in 0..4 {
                        let sy = (py + dy).min(h - 1);
                        for dx in 0..4 {
                            let sx = (px + dx).min(w - 1);
                            let sample = i32::from(src_y[sy * w + sx]);
                            residual[dy * 4 + dx] = sample - pred;
                            rec_y[(py + dy) * rec_w + (px + dx)] = sample as u8;
                        }
                    }
                    let quant = av1_fwht4x4_lossless(&residual);
                    let top_lvl = if t4y > 0 { lvl_y[(t4y - 1) * y4_cols + t4x] } else { 0 };
                    let left_lvl = if t4x > 0 { lvl_y[t4y * y4_cols + (t4x - 1)] } else { 0 };
                    let skip_ctx = Self::luma_txb_skip_ctx_4x4(top_lvl, left_lvl);
                    let above_dc = if t4y > 0 { dc_y[(t4y - 1) * y4_cols + t4x] } else { 0 };
                    let left_dc = if t4x > 0 { dc_y[t4y * y4_cols + (t4x - 1)] } else { 0 };
                    let dc_sign_ctx = Self::dc_sign_ctx_from_categories(above_dc, left_dc);
                    let (cul, dc_cat) =
                        Self::encode_tx4x4_lossless(ec, 0, skip_ctx, dc_sign_ctx, &quant);
                    lvl_y[t4y * y4_cols + t4x] = cul;
                    dc_y[t4y * y4_cols + t4x] = dc_cat;
                }
            }
            // One 4x4 U TU and one 4x4 V TU (lossless WHT_WHT).
            let cx_px = bx_px / 2;
            let cy_px = by_px / 2;
            let c4x = cx_px / 4;
            let c4y = cy_px / 4;
            let cw = w / 2;
            let ch = h / 2;
            for (src_c, rec_c, lvl_c, dc_c) in [
                (src_u, rec_u, lvl_u, dc_u),
                (src_v, rec_v, lvl_v, dc_v),
            ] {
                let pred = Self::dc_predict_4x4(rec_c, rec_cw, cx_px, cy_px);
                let mut residual = [0i32; 16];
                for dy in 0..4 {
                    let sy = (cy_px + dy).min(ch - 1);
                    for dx in 0..4 {
                        let sx = (cx_px + dx).min(cw - 1);
                        let sample = i32::from(src_c[sy * cw + sx]);
                        residual[dy * 4 + dx] = sample - pred;
                        rec_c[(cy_px + dy) * rec_cw + (cx_px + dx)] = sample as u8;
                    }
                }
                let quant = av1_fwht4x4_lossless(&residual);
                let above_nz =
                    c4y > 0 && (lvl_c[(c4y - 1) * c4_cols + c4x] | dc_c[(c4y - 1) * c4_cols + c4x]) != 0;
                let left_nz =
                    c4x > 0 && (lvl_c[c4y * c4_cols + (c4x - 1)] | dc_c[c4y * c4_cols + (c4x - 1)]) != 0;
                let skip_ctx = 7 + usize::from(above_nz) + usize::from(left_nz);
                let above_dc = if c4y > 0 { dc_c[(c4y - 1) * c4_cols + c4x] } else { 0 };
                let left_dc = if c4x > 0 { dc_c[c4y * c4_cols + (c4x - 1)] } else { 0 };
                let dc_sign_ctx = Self::dc_sign_ctx_from_categories(above_dc, left_dc);
                let (cul, dc_cat) =
                    Self::encode_tx4x4_lossless(ec, 1, skip_ctx, dc_sign_ctx, &quant);
                lvl_c[c4y * c4_cols + c4x] = cul;
                dc_c[c4y * c4_cols + c4x] = dc_cat;
            }
            return;
        }

        // Larger blocks (16x16, 32x32, 64x64): always emit PARTITION_SPLIT (symbol 3).
        // Per AV1 §8.3.2: ctx = left * 2 + above.
        let ctx = 2 * usize::from(c > 0) + usize::from(r > 0);
        let cdf = match bsl {
            2 => &AV1_PART_16X16_CDF[ctx],
            3 => &AV1_PART_32X32_CDF[ctx],
            _ => &AV1_PART_64X64_CDF[ctx],
        };
        if has_rows && has_cols {
            ec.put_symbol(cdf, 3, 10);
        } else if has_rows {
            // split_or_vert: symbol 1 == PARTITION_SPLIT
            ec.put_bool_cdf(av1_part_split_prob(cdf, false), true);
        } else if has_cols {
            // split_or_horz: symbol 1 == PARTITION_SPLIT
            ec.put_bool_cdf(av1_part_split_prob(cdf, true), true);
        }
        // Recurse into the four sub-quadrants in raster order.
        for &(dr, dc) in &[(0, 0), (0, half), (half, 0), (half, half)] {
            Self::encode_partition_8x8_tree(
                ec,
                r + dr,
                c + dc,
                bsl - 1,
                mi_rows,
                mi_cols,
                src_y,
                src_u,
                src_v,
                w,
                h,
                rec_y,
                rec_u,
                rec_v,
                rec_w,
                rec_cw,
                lvl_y,
                lvl_u,
                lvl_v,
                dc_y,
                dc_u,
                dc_v,
                y4_cols,
                c4_cols,
            );
        }
    }

    fn encode_keyframe(&mut self, y: &[u8], u: &[u8], v: &[u8], include_seq_header: bool) -> Vec<u8> {
        let mi_cols = 2 * ((self.width + 7) >> 3);
        let mi_rows = 2 * ((self.height + 7) >> 3);
        let rec_w = mi_cols * 4;
        let rec_h = mi_rows * 4;
        let rec_cw = rec_w / 2;
        let rec_ch = rec_h / 2;
        let y4_cols = rec_w / 4;
        let y4_rows = rec_h / 4;
        let c4_cols = rec_cw / 4;
        let c4_rows = rec_ch / 4;

        let mut rec_y = vec![128u8; rec_w * rec_h];
        let mut rec_u = vec![128u8; rec_cw * rec_ch];
        let mut rec_v = vec![128u8; rec_cw * rec_ch];
        let mut lvl_y = vec![0u8; y4_cols * y4_rows];
        let mut lvl_u = vec![0u8; c4_cols * c4_rows];
        let mut lvl_v = vec![0u8; c4_cols * c4_rows];
        let mut dc_y = vec![0u8; y4_cols * y4_rows];
        let mut dc_u = vec![0u8; c4_cols * c4_rows];
        let mut dc_v = vec![0u8; c4_cols * c4_rows];

        let mut ec = Av1MsacEncoder::new();
        let sb_rows = mi_rows.div_ceil(16);
        let sb_cols = mi_cols.div_ceil(16);
        for sbr in 0..sb_rows {
            for sbc in 0..sb_cols {
                Self::encode_partition_8x8_tree(
                    &mut ec,
                    sbr * 16,
                    sbc * 16,
                    4,
                    mi_rows,
                    mi_cols,
                    y,
                    u,
                    v,
                    self.width,
                    self.height,
                    &mut rec_y,
                    &mut rec_u,
                    &mut rec_v,
                    rec_w,
                    rec_cw,
                    &mut lvl_y,
                    &mut lvl_u,
                    &mut lvl_v,
                    &mut dc_y,
                    &mut dc_u,
                    &mut dc_v,
                    y4_cols,
                    c4_cols,
                );
            }
        }
        let tile_data = ec.finish();
        let mut frame_payload = self.build_uncompressed_header();
        frame_payload.extend_from_slice(&tile_data);
        let frame_obu = av1_wrap_obu(6, &frame_payload); // OBU_FRAME = 6

        let mut sample = Vec::with_capacity(2 + self.seq_obu.len() + frame_obu.len());
        sample.extend_from_slice(&[0x12, 0x00]); // OBU_TEMPORAL_DELIMITER
        if include_seq_header {
            sample.extend_from_slice(&self.seq_obu);
        }
        sample.extend_from_slice(&frame_obu);
        self.last_sample = Some(sample.clone());
        sample
    }
}

// ---------------------------------------------------------------------------
// SMPTE RDD 36 10-bit 4:2:2 ProRes Intraframe Mezzanine Encoder (`apcn` / `apch`)
// ---------------------------------------------------------------------------

const PRORES_422_LUMA_QMAT: [u8; 64] = [
    4, 7, 9, 11, 13, 14, 15, 63, 7, 7, 11, 12, 14, 15, 63, 63, 9, 11, 13, 14, 15, 63, 63, 63, 11,
    11, 13, 14, 63, 63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63, 63, 63, 63, 13,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
];

const PRORES_422_CHROMA_QMAT: [u8; 64] = [
    4, 7, 9, 11, 13, 14, 63, 63, 7, 7, 11, 12, 14, 63, 63, 63, 9, 11, 13, 14, 63, 63, 63, 63, 11,
    11, 13, 14, 63, 63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63, 63, 63, 63, 13,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
];

const PRORES_422_HQ_QMAT: [u8; 64] = [4u8; 64];

const PRORES_PROGRESSIVE_SCAN: [usize; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27, 4, 5, 12, 20, 13, 6, 7, 14, 21, 28,
    29, 22, 15, 23, 30, 31, 32, 33, 40, 48, 41, 34, 35, 42, 49, 56, 57, 50, 43, 36, 37, 44, 51, 58,
    59, 52, 45, 38, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

// SMPTE RDD 36 Tables 6-8: (rice_order, exp_order, switch_bits)
const PRORES_DC_CODEBOOK: [(u8, u8, u8); 7] = [
    (0, 1, 0),
    (1, 2, 0),
    (2, 3, 0),
    (3, 4, 0),
    (4, 5, 0),
    (5, 6, 0),
    (6, 7, 0),
];
const PRORES_RUN_CODEBOOK: [(u8, u8, u8); 16] = [
    (2, 3, 0),
    (2, 3, 0),
    (1, 2, 0),
    (1, 2, 0),
    (0, 1, 0),
    (1, 2, 1),
    (1, 2, 1),
    (1, 2, 1),
    (1, 2, 1),
    (2, 3, 1),
    (2, 3, 1),
    (2, 3, 1),
    (2, 3, 1),
    (2, 3, 1),
    (2, 3, 1),
    (3, 4, 0),
];
const PRORES_LEV_CODEBOOK: [(u8, u8, u8); 10] = [
    (0, 1, 2),
    (0, 1, 1),
    (0, 1, 0),
    (1, 2, 0),
    (2, 3, 0),
    (2, 3, 0),
    (2, 3, 0),
    (2, 3, 0),
    (3, 4, 0),
    (4, 5, 0),
];

fn prores_write_codeword(bw: &mut Av1BitWriter, val: u32, (rice, exp, switch_bits): (u8, u8, u8)) {
    let first_exp = (u32::from(switch_bits) + 1) << rice;
    if val < first_exp {
        let q = val >> rice;
        let r = val & ((1u32 << rice) - 1);
        for _ in 0..q {
            bw.bit(false);
        }
        bw.bit(true);
        if rice > 0 {
            bw.u(usize::from(rice), u64::from(r));
        }
    } else {
        let adj = val - first_exp + (1u32 << exp);
        let len = (32 - adj.leading_zeros()) as usize;
        let zeros = len - usize::from(exp) + usize::from(switch_bits);
        for _ in 0..zeros {
            bw.bit(false);
        }
        bw.u(len, u64::from(adj));
    }
}

fn prores_signed_to_unsigned(v: i32) -> u32 {
    if v >= 0 {
        (v as u32) << 1
    } else {
        ((-v) as u32) * 2 - 1
    }
}

fn build_dct8_cos() -> [[f64; 8]; 8] {
    let mut cos = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let alpha = if u == 0 { (1.0f64 / 8.0).sqrt() } else { 0.5 };
        for x in 0..8 {
            cos[u][x] = alpha * (((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI) / 16.0).cos();
        }
    }
    cos
}

fn forward_dct_8x8(block: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for r in 0..8 {
        for c in 0..8 {
            let mut sum = 0.0;
            for k in 0..8 {
                sum += cos[r][k] * block[k * 8 + c];
            }
            tmp[r * 8 + c] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for r in 0..8 {
        for c in 0..8 {
            let mut sum = 0.0;
            for k in 0..8 {
                sum += tmp[r * 8 + k] * cos[c][k];
            }
            out[r * 8 + c] = sum;
        }
    }
    out
}

struct ProResIntraEncoder {
    width: usize,
    height: usize,
    hq: bool,
    qscale: u8,
    fps_code: u8,
    primaries: u8,
    transfer: u8,
    matrix: u8,
    cos: [[f64; 8]; 8],
    last_sample: Option<Vec<u8>>,
}

impl ProResIntraEncoder {
    fn new(options: &ContainerEncodeOptions, hq: bool) -> Self {
        let fps_f = f64::from(options.fps.0) / f64::from(options.fps.1.max(1));
        let fps_code = if (fps_f - 23.976).abs() < 0.05 {
            1
        } else if (fps_f - 24.0).abs() < 0.05 {
            2
        } else if (fps_f - 25.0).abs() < 0.05 {
            3
        } else if (fps_f - 29.97).abs() < 0.05 {
            4
        } else if (fps_f - 30.0).abs() < 0.05 {
            5
        } else if (fps_f - 50.0).abs() < 0.05 {
            6
        } else if (fps_f - 59.94).abs() < 0.05 {
            7
        } else if (fps_f - 60.0).abs() < 0.05 {
            8
        } else {
            5
        };
        let qscale = if hq {
            ((options.qp_crf / 6).max(2)).min(8)
        } else {
            ((options.qp_crf / 4).max(4)).min(16)
        };
        Self {
            width: options.width,
            height: options.height,
            hq,
            qscale,
            fps_code,
            primaries: options.color_primaries.min(255) as u8,
            transfer: options.transfer_characteristics.min(255) as u8,
            matrix: options.matrix_coefficients.min(255) as u8,
            cos: build_dct8_cos(),
            last_sample: None,
        }
    }

    fn fourcc(&self) -> [u8; 4] {
        if self.hq { *b"apch" } else { *b"apcn" }
    }

    fn qmats(&self) -> (&'static [u8; 64], &'static [u8; 64]) {
        if self.hq {
            (&PRORES_422_HQ_QMAT, &PRORES_422_HQ_QMAT)
        } else {
            (&PRORES_422_LUMA_QMAT, &PRORES_422_CHROMA_QMAT)
        }
    }

    fn encode_component_slice(blocks: &[[i32; 64]]) -> Vec<u8> {
        let mut bw = Av1BitWriter::new();
        if blocks.is_empty() {
            return Vec::new();
        }
        // DC coefficients (SMPTE RDD 36 §7.1.1.3)
        let first_dc = blocks[0][0];
        prores_write_codeword(&mut bw, prores_signed_to_unsigned(first_dc), (5, 6, 0));
        let mut prev_dc = first_dc;
        let mut prev_abs = 3usize;
        let mut prev_sign = 0i32;
        for blk in &blocks[1..] {
            let diff = blk[0] - prev_dc;
            let coded = if prev_sign < 0 { -diff } else { diff };
            prores_write_codeword(
                &mut bw,
                prores_signed_to_unsigned(coded),
                PRORES_DC_CODEBOOK[prev_abs.min(6)],
            );
            prev_dc = blk[0];
            prev_abs = diff.unsigned_abs() as usize;
            if diff != 0 {
                prev_sign = diff.signum();
            }
        }

        // AC coefficients interleaved across blocks per scan index (SMPTE RDD 36 §7.1.1.4)
        let mut prev_run = 4usize;
        let mut prev_level = 2usize;
        let mut run = 0u32;
        for &scan_pos in &PRORES_PROGRESSIVE_SCAN[1..] {
            for blk in blocks {
                let c = blk[scan_pos];
                if c == 0 {
                    run += 1;
                } else {
                    prores_write_codeword(&mut bw, run, PRORES_RUN_CODEBOOK[prev_run.min(15)]);
                    let abs_l = c.unsigned_abs();
                    prores_write_codeword(
                        &mut bw,
                        abs_l - 1,
                        PRORES_LEV_CODEBOOK[prev_level.min(9)],
                    );
                    bw.bit(c < 0);
                    prev_run = run as usize;
                    prev_level = abs_l as usize;
                    run = 0;
                }
            }
        }
        bw.finish_aligned()
    }

    fn encode_frame(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let (luma_qmat, chroma_qmat) = self.qmats();
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let slice_mbs_max = 8usize;
        let qscale_f = f64::from(self.qscale.max(1));

        let mut slices: Vec<Vec<u8>> = Vec::new();
        for mby in 0..mb_h {
            let mut mbx = 0usize;
            while mbx < mb_w {
                let rem = mb_w - mbx;
                let count = if rem >= slice_mbs_max {
                    slice_mbs_max
                } else if rem >= 4 {
                    4
                } else if rem >= 2 {
                    2
                } else {
                    1
                };
                let mut y_blocks = Vec::with_capacity(count * 4);
                let mut cb_blocks = Vec::with_capacity(count * 2);
                let mut cr_blocks = Vec::with_capacity(count * 2);
                for k in 0..count {
                    let bx = (mbx + k) * 16;
                    let by = mby * 16;
                    // Four 8x8 10-bit luma blocks
                    for &(ox, oy) in &[(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                        let mut blk = [0.0f64; 64];
                        for dy in 0..8 {
                            let sy = (by + oy + dy).min(h - 1);
                            for dx in 0..8 {
                                let sx = (bx + ox + dx).min(w - 1);
                                blk[dy * 8 + dx] = f64::from(u16::from(y[sy * w + sx]) << 2) - 512.0;
                            }
                        }
                        let dct = forward_dct_8x8(&blk, &self.cos);
                        let mut q = [0i32; 64];
                        for i in 0..64 {
                            let step = f64::from(luma_qmat[i]) * qscale_f / 4.0;
                            q[i] = (dct[i] / step.max(1.0)).round() as i32;
                        }
                        y_blocks.push(q);
                    }
                    // Two 8x8 10-bit 4:2:2 Cb and Cr blocks (upsampled vertically from 4:2:0)
                    let cbx = (mbx + k) * 8;
                    for &oy in &[0usize, 8] {
                        let mut cb_blk = [0.0f64; 64];
                        let mut cr_blk = [0.0f64; 64];
                        for dy in 0..8 {
                            let sy = ((by + oy + dy) / 2).min(ch - 1);
                            for dx in 0..8 {
                                let sx = (cbx + dx).min(cw - 1);
                                cb_blk[dy * 8 + dx] =
                                    f64::from(u16::from(u[sy * cw + sx]) << 2) - 512.0;
                                cr_blk[dy * 8 + dx] =
                                    f64::from(u16::from(v[sy * cw + sx]) << 2) - 512.0;
                            }
                        }
                        let dct_cb = forward_dct_8x8(&cb_blk, &self.cos);
                        let dct_cr = forward_dct_8x8(&cr_blk, &self.cos);
                        let mut qcb = [0i32; 64];
                        let mut qcr = [0i32; 64];
                        for i in 0..64 {
                            let step = f64::from(chroma_qmat[i]) * qscale_f / 4.0;
                            qcb[i] = (dct_cb[i] / step.max(1.0)).round() as i32;
                            qcr[i] = (dct_cr[i] / step.max(1.0)).round() as i32;
                        }
                        cb_blocks.push(qcb);
                        cr_blocks.push(qcr);
                    }
                }
                let y_bytes = Self::encode_component_slice(&y_blocks);
                let cb_bytes = Self::encode_component_slice(&cb_blocks);
                let cr_bytes = Self::encode_component_slice(&cr_blocks);
                let mut slice = Vec::with_capacity(6 + y_bytes.len() + cb_bytes.len() + cr_bytes.len());
                slice.push(6 << 3); // slice_header_size = 6 bytes
                slice.push(self.qscale);
                slice.extend_from_slice(&(y_bytes.len().min(usize::from(u16::MAX)) as u16).to_be_bytes());
                slice.extend_from_slice(&(cb_bytes.len().min(usize::from(u16::MAX)) as u16).to_be_bytes());
                slice.extend_from_slice(&y_bytes);
                slice.extend_from_slice(&cb_bytes);
                slice.extend_from_slice(&cr_bytes);
                slices.push(slice);
                mbx += count;
            }
        }

        let slice_data_len: usize = slices.iter().map(Vec::len).sum();
        let pic_header_len = 8usize;
        let slice_table_len = slices.len() * 2;
        let pic_size = (pic_header_len + slice_table_len + slice_data_len) as u32;
        let frame_header_size: u16 = 148;
        let frame_size = 8u32 + u32::from(frame_header_size) + pic_size;

        let mut out = Vec::with_capacity(frame_size as usize);
        // Frame container header (8 bytes)
        out.extend_from_slice(&frame_size.to_be_bytes());
        out.extend_from_slice(b"icpf");
        // Frame header (148 bytes: 20 fixed + 64 luma qmat + 64 chroma qmat)
        out.extend_from_slice(&frame_header_size.to_be_bytes());
        out.push(0); // bitstream version
        out.push(0); // reserved
        out.extend_from_slice(&[0u8; 4]); // unspecified creator id (no provenance)
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.push(0x80); // chroma_format=2 (4:2:2), progressive (0)
        out.push((1u8 << 4) | (self.fps_code & 0x0F)); // 1:1 aspect ratio + fps code
        out.push(self.primaries);
        out.push(self.transfer);
        out.push(self.matrix);
        out.push(0x00); // source_format=0, alpha=0
        out.push(0x00); // reserved
        out.push(0x03); // load_luma_qmat=1, load_chroma_qmat=1
        out.extend_from_slice(luma_qmat);
        out.extend_from_slice(chroma_qmat);
        // Picture header (8 bytes)
        out.push(8 << 3); // picture_header_size = 8
        out.extend_from_slice(&pic_size.to_be_bytes());
        out.extend_from_slice(&(slices.len().min(usize::from(u16::MAX)) as u16).to_be_bytes());
        out.push(0x30); // log2_desired_slice_size_in_mb = 3 (8 MBs)
        for s in &slices {
            out.extend_from_slice(&(s.len().min(usize::from(u16::MAX)) as u16).to_be_bytes());
        }
        for s in &slices {
            out.extend_from_slice(s);
        }
        self.last_sample = Some(out.clone());
        out
    }
}

// ---------------------------------------------------------------------------
// ISO/IEC 10918-1 Baseline DCT Motion JPEG Intraframe Mezzanine (`jpeg`)
// ---------------------------------------------------------------------------

const MJPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
const MJPEG_STD_LUM_Q: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const MJPEG_STD_CHR_Q: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];
const MJPEG_DC_LUM_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const MJPEG_DC_LUM_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const MJPEG_DC_CHR_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const MJPEG_DC_CHR_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const MJPEG_AC_LUM_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
const MJPEG_AC_LUM_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];
const MJPEG_AC_CHR_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
const MJPEG_AC_CHR_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

fn mjpeg_huffman_table(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
    let mut table = [(0u16, 0u8); 256];
    let mut code = 0u16;
    let mut idx = 0usize;
    for (i, &count) in bits.iter().enumerate() {
        let len = (i + 1) as u8;
        for _ in 0..count {
            table[vals[idx] as usize] = (code, len);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    table
}

fn mjpeg_scaled_q(base: &[u8; 64], quality: u32) -> [u8; 64] {
    let scale = if quality < 50 {
        5000 / quality.max(1)
    } else {
        200 - quality.min(100) * 2
    };
    let mut out = [1u8; 64];
    for (zz, &nat) in MJPEG_ZIGZAG.iter().enumerate() {
        out[zz] = ((u32::from(base[nat]) * scale + 50) / 100).clamp(1, 255) as u8;
    }
    out
}

struct MjpegBitWriter {
    bytes: Vec<u8>,
    bit_buf: u32,
    bit_len: u8,
}

impl MjpegBitWriter {
    fn new(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_len: 0,
        }
    }

    fn write_bits(&mut self, code: u16, len: u8) {
        if len == 0 {
            return;
        }
        self.bit_buf = (self.bit_buf << len) | (u32::from(code) & ((1u32 << len) - 1));
        self.bit_len += len;
        while self.bit_len >= 8 {
            self.bit_len -= 8;
            let byte = ((self.bit_buf >> self.bit_len) & 0xFF) as u8;
            self.bytes.push(byte);
            if byte == 0xFF {
                self.bytes.push(0x00);
            }
        }
    }

    fn flush_ones(&mut self) {
        if self.bit_len > 0 {
            let pad = 8 - self.bit_len;
            self.write_bits((1u16 << pad) - 1, pad);
        }
    }
}

fn mjpeg_cat_bits(v: i32) -> (u8, u16) {
    if v == 0 {
        return (0, 0);
    }
    let cat = (32 - v.unsigned_abs().leading_zeros()) as u8;
    let bits = if v > 0 { v as u16 } else { ((1i32 << cat) - 1 + v) as u16 };
    (cat, bits)
}

struct MjpegIntraEncoder {
    width: usize,
    height: usize,
    q_lum: [u8; 64],
    q_chr: [u8; 64],
    dc_lum: [(u16, u8); 256],
    dc_chr: [(u16, u8); 256],
    ac_lum: [(u16, u8); 256],
    ac_chr: [(u16, u8); 256],
    cos: [[f64; 8]; 8],
    last_sample: Option<Vec<u8>>,
}

impl MjpegIntraEncoder {
    fn new(width: usize, height: usize, qp_crf: u8) -> Self {
        let quality = (100u32.saturating_sub((u32::from(qp_crf.min(51)) * 3) / 2)).clamp(50, 96);
        Self {
            width,
            height,
            q_lum: mjpeg_scaled_q(&MJPEG_STD_LUM_Q, quality),
            q_chr: mjpeg_scaled_q(&MJPEG_STD_CHR_Q, quality),
            dc_lum: mjpeg_huffman_table(&MJPEG_DC_LUM_BITS, &MJPEG_DC_LUM_VALS),
            dc_chr: mjpeg_huffman_table(&MJPEG_DC_CHR_BITS, &MJPEG_DC_CHR_VALS),
            ac_lum: mjpeg_huffman_table(&MJPEG_AC_LUM_BITS, &MJPEG_AC_LUM_VALS),
            ac_chr: mjpeg_huffman_table(&MJPEG_AC_CHR_BITS, &MJPEG_AC_CHR_VALS),
            cos: build_dct8_cos(),
            last_sample: None,
        }
    }

    fn encode_block(
        block: &[f64; 64],
        cos: &[[f64; 8]; 8],
        q_zz: &[u8; 64],
        dc_tab: &[(u16, u8); 256],
        ac_tab: &[(u16, u8); 256],
        prev_dc: &mut i32,
        w: &mut MjpegBitWriter,
    ) {
        let dct = forward_dct_8x8(block, cos);
        let mut zz = [0i32; 64];
        for (i, &nat) in MJPEG_ZIGZAG.iter().enumerate() {
            zz[i] = (dct[nat] / f64::from(q_zz[i])).round() as i32;
        }
        let dc_diff = zz[0] - *prev_dc;
        *prev_dc = zz[0];
        let (cat, bits) = mjpeg_cat_bits(dc_diff);
        let (code, len) = dc_tab[cat as usize];
        w.write_bits(code, len);
        w.write_bits(bits, cat);
        let mut run = 0u8;
        for &ac in &zz[1..] {
            if ac == 0 {
                run += 1;
            } else {
                while run >= 16 {
                    let (zc, zl) = ac_tab[0xF0];
                    w.write_bits(zc, zl);
                    run -= 16;
                }
                let (c, b) = mjpeg_cat_bits(ac);
                let (hc, hl) = ac_tab[((run << 4) | c) as usize];
                w.write_bits(hc, hl);
                w.write_bits(b, c);
                run = 0;
            }
        }
        if run > 0 {
            let (ec, el) = ac_tab[0x00];
            w.write_bits(ec, el);
        }
    }

    fn encode_frame(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        let mut out = Vec::with_capacity((w * h / 2).max(1024));
        out.extend_from_slice(&[0xFF, 0xD8]); // SOI
        out.extend_from_slice(&[
            0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
            0x00, 0x01, 0x00, 0x00,
        ]);
        for (id, tab) in [(0u8, &self.q_lum), (1u8, &self.q_chr)] {
            out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, id]);
            out.extend_from_slice(tab);
        }
        // SOF0: Baseline DCT 8-bit 4:2:0 (Y=2x2, Cb=1x1, Cr=1x1)
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        for (info, bits, vals) in [
            (0x00u8, &MJPEG_DC_LUM_BITS, MJPEG_DC_LUM_VALS.as_slice()),
            (0x10u8, &MJPEG_AC_LUM_BITS, MJPEG_AC_LUM_VALS.as_slice()),
            (0x01u8, &MJPEG_DC_CHR_BITS, MJPEG_DC_CHR_VALS.as_slice()),
            (0x11u8, &MJPEG_AC_CHR_BITS, MJPEG_AC_CHR_VALS.as_slice()),
        ] {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            out.extend_from_slice(&[0xFF, 0xC4]);
            out.extend_from_slice(&len.to_be_bytes());
            out.push(info);
            out.extend_from_slice(bits);
            out.extend_from_slice(vals);
        }
        out.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00,
        ]);

        let mut bw = MjpegBitWriter::new((w * h / 2).max(512));
        let mut prev_y = 0i32;
        let mut prev_cb = 0i32;
        let mut prev_cr = 0i32;
        for mcu_y in (0..h).step_by(16) {
            for mcu_x in (0..w).step_by(16) {
                for &(ox, oy) in &[(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                    let mut by = [0.0f64; 64];
                    for dy in 0..8 {
                        let sy = (mcu_y + oy + dy).min(h - 1);
                        for dx in 0..8 {
                            let sx = (mcu_x + ox + dx).min(w - 1);
                            by[dy * 8 + dx] = f64::from(y[sy * w + sx]) - 128.0;
                        }
                    }
                    Self::encode_block(
                        &by,
                        &self.cos,
                        &self.q_lum,
                        &self.dc_lum,
                        &self.ac_lum,
                        &mut prev_y,
                        &mut bw,
                    );
                }
                let mut bcb = [0.0f64; 64];
                let mut bcr = [0.0f64; 64];
                let cx0 = mcu_x / 2;
                let cy0 = mcu_y / 2;
                for dy in 0..8 {
                    let sy = (cy0 + dy).min(ch - 1);
                    for dx in 0..8 {
                        let sx = (cx0 + dx).min(cw - 1);
                        bcb[dy * 8 + dx] = f64::from(u[sy * cw + sx]) - 128.0;
                        bcr[dy * 8 + dx] = f64::from(v[sy * cw + sx]) - 128.0;
                    }
                }
                Self::encode_block(
                    &bcb,
                    &self.cos,
                    &self.q_chr,
                    &self.dc_chr,
                    &self.ac_chr,
                    &mut prev_cb,
                    &mut bw,
                );
                Self::encode_block(
                    &bcr,
                    &self.cos,
                    &self.q_chr,
                    &self.dc_chr,
                    &self.ac_chr,
                    &mut prev_cr,
                    &mut bw,
                );
            }
        }
        bw.flush_ones();
        out.extend_from_slice(&bw.bytes);
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        self.last_sample = Some(out.clone());
        out
    }
}

// ---------------------------------------------------------------------------
// Real 2-Pass VBR Analysis, Global Rate Allocation & Pass-2 Spool
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Platform AV1 Encoder Wrapper (Windows Media Foundation / Linux NVENC & VA-API)
// ---------------------------------------------------------------------------
//
// Windows Media Foundation COM objects and Linux CUDA/NVENC contexts are
// thread-bound, while `ContainerMediaSink` is moved into capture worker
// threads (`Send`). Running the platform encoder on a dedicated single OS
// thread guarantees COM apartment / CUDA context affinity with zero `unsafe`.

#[cfg(any(windows, target_os = "linux"))]
enum Av1WorkerCmd {
    Encode {
        nv12: Vec<u8>,
        pts_us: u64,
        dur_us: u64,
        force_keyframe: bool,
        reply: std::sync::mpsc::SyncSender<R<Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame>>>,
    },
    Flush {
        reply: std::sync::mpsc::SyncSender<R<Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame>>>,
    },
}

#[cfg(windows)]
enum PlatformAv1Backend {
    Mf(disc_os_ffi::media_mf::MfLiveVideoEncoder),
}

#[cfg(target_os = "linux")]
enum PlatformAv1Backend {
    Nvenc(disc_os_ffi::media_linux::NvencLiveVideoEncoder),
    Vaapi(disc_os_ffi::media_linux::VaapiLiveVideoEncoder),
}

struct ContainerAv1Encoder {
    #[cfg(any(windows, target_os = "linux"))]
    cmd_tx: Option<std::sync::mpsc::SyncSender<Av1WorkerCmd>>,
    #[cfg(any(windows, target_os = "linux"))]
    worker: Option<std::thread::JoinHandle<()>>,
    width: usize,
    height: usize,
    fps: u32,
    av1c: Vec<u8>,
    last_sample: Option<Vec<u8>>,
    pending_timing: std::collections::VecDeque<(u64, u32)>,
}

impl Drop for ContainerAv1Encoder {
    fn drop(&mut self) {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.cmd_tx.take();
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
        }
    }
}

impl ContainerAv1Encoder {
    fn open(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        gop_frames: u32,
    ) -> R<Self> {
        let f = fps.max(1);
        let gop = gop_frames.max(1);
        let seq_obu = disc_os_ffi::h264_annexb::build_vaapi_av1_seq_header_obu(
            false,
            width as u32,
            height as u32,
            f,
        );
        let mut packer = disc_os_ffi::h264_annexb::Av1ObuPacker::new();
        let _ = packer.pack_obu_stream(&seq_obu);
        let mut initial_av1c = packer.av1c_record().unwrap_or_else(|| {
            let mut rec = vec![0x81, 0x08, 0x0C, 0x00];
            rec.extend_from_slice(&seq_obu);
            rec
        });

        #[cfg(any(windows, target_os = "linux"))]
        let (cmd_tx, worker) = {
            let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<R<Option<Vec<u8>>>>(1);
            let (cmd_tx, cmd_rx) = std::sync::mpsc::sync_channel::<Av1WorkerCmd>(1);
            let w_u32 = width as u32;
            let h_u32 = height as u32;
            let br = bitrate_kbps.max(128);
            let worker = std::thread::Builder::new()
                .name("dl-av1-encoder".into())
                .spawn(move || {
                    #[cfg(windows)]
                    let opened: R<(PlatformAv1Backend, Option<Vec<u8>>)> = (|| {
                        use disc_os_ffi::media_mf::{MfLiveVideoEncoder, PixelFormat, VideoCodec};
                        let enc = MfLiveVideoEncoder::open_codec(
                            VideoCodec::Av1,
                            PixelFormat::Nv12,
                            w_u32,
                            h_u32,
                            f,
                            br,
                            gop,
                            false,
                        )
                        .map_err(|e| {
                            format!(
                                "No AV1 encoder is available on this machine ({e}); select H.264, HEVC, ProRes 422, or FFV1"
                            )
                        })?;
                        let cfg = enc.config_record();
                        Ok((PlatformAv1Backend::Mf(enc), cfg))
                    })();

                    #[cfg(target_os = "linux")]
                    let opened: R<(PlatformAv1Backend, Option<Vec<u8>>)> = (|| {
                        use disc_os_ffi::media_linux::{
                            NvencLiveVideoEncoder, PixelFormat, VaapiLiveVideoEncoder, VideoCodec,
                        };
                        if let Ok(enc) = NvencLiveVideoEncoder::open_codec(
                            VideoCodec::Av1,
                            PixelFormat::Nv12,
                            w_u32,
                            h_u32,
                            f,
                            br,
                            gop,
                        ) {
                            let cfg = enc.config_record();
                            Ok((PlatformAv1Backend::Nvenc(enc), cfg))
                        } else if let Ok(enc) = VaapiLiveVideoEncoder::open_codec(
                            VideoCodec::Av1,
                            PixelFormat::Nv12,
                            w_u32,
                            h_u32,
                            f,
                            br,
                            gop,
                        ) {
                            Ok((PlatformAv1Backend::Vaapi(enc), None))
                        } else {
                            Err(
                                "No hardware AV1 encoder (NVENC or VA-API) is available on this machine; select H.264, HEVC, ProRes 422, or FFV1"
                                    .into(),
                            )
                        }
                    })();

                    let mut backend = match opened {
                        Ok((b, cfg)) => {
                            let _ = init_tx.send(Ok(cfg));
                            b
                        }
                        Err(e) => {
                            let _ = init_tx.send(Err(e));
                            return;
                        }
                    };

                    while let Ok(cmd) = cmd_rx.recv() {
                        match cmd {
                            Av1WorkerCmd::Encode {
                                nv12,
                                pts_us,
                                dur_us,
                                force_keyframe,
                                reply,
                            } => {
                                #[cfg(windows)]
                                let res = match &mut backend {
                                    PlatformAv1Backend::Mf(enc) => enc.encode_frame(
                                        &nv12,
                                        (pts_us as i64).saturating_mul(10),
                                        (dur_us as i64).saturating_mul(10),
                                        force_keyframe,
                                    ),
                                };
                                #[cfg(target_os = "linux")]
                                let res = match &mut backend {
                                    PlatformAv1Backend::Nvenc(enc) => {
                                        enc.encode_frame(&nv12, pts_us, dur_us, force_keyframe)
                                    }
                                    PlatformAv1Backend::Vaapi(enc) => {
                                        enc.encode_frame(&nv12, pts_us, dur_us, force_keyframe)
                                    }
                                };
                                let _ = reply.send(res);
                            }
                            Av1WorkerCmd::Flush { reply } => {
                                #[cfg(windows)]
                                let res = match &mut backend {
                                    PlatformAv1Backend::Mf(enc) => enc.flush_frames(),
                                };
                                #[cfg(target_os = "linux")]
                                let res = match &mut backend {
                                    PlatformAv1Backend::Nvenc(enc) => enc.flush_frames(),
                                    PlatformAv1Backend::Vaapi(enc) => enc.flush_frames(),
                                };
                                let _ = reply.send(res);
                            }
                        }
                    }
                })
                .map_err(|e| format!("Failed to spawn AV1 encoder thread: {e}"))?;

            match init_rx.recv() {
                Ok(Ok(Some(cfg))) => {
                    initial_av1c = cfg;
                }
                Ok(Ok(None)) => {}
                Ok(Err(e)) => {
                    let _ = worker.join();
                    return Err(e);
                }
                Err(_) => {
                    let _ = worker.join();
                    return Err("AV1 encoder worker terminated during initialization".into());
                }
            }
            (cmd_tx, worker)
        };

        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = (bitrate_kbps, gop, &mut initial_av1c);
            return Err(
                "No AV1 encoder is available on this platform; select H.264, HEVC, ProRes 422, or FFV1"
                    .into(),
            );
        }

        #[cfg(any(windows, target_os = "linux"))]
        Ok(Self {
            cmd_tx: Some(cmd_tx),
            worker: Some(worker),
            width,
            height,
            fps: f,
            av1c: initial_av1c,
            last_sample: None,
            pending_timing: std::collections::VecDeque::new(),
        })
    }

    fn encode_yuv420p(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        duration_ticks: u32,
        force_keyframe: bool,
    ) -> R<Vec<(Vec<u8>, bool, Option<Vec<u8>>, u64, u32)>> {
        let y_len = self.width * self.height;
        let uv_len = (self.width / 2) * (self.height / 2);
        let mut nv12 = Vec::with_capacity(y_len + uv_len * 2);
        nv12.extend_from_slice(&y[..y_len]);
        for i in 0..uv_len {
            nv12.push(u[i]);
            nv12.push(v[i]);
        }
        self.pending_timing.push_back((pts_us, duration_ticks));
        let dur_us = 1_000_000u64 / u64::from(self.fps.max(1));

        #[cfg(any(windows, target_os = "linux"))]
        let raw_frames = {
            let tx = self
                .cmd_tx
                .as_ref()
                .ok_or_else(|| "AV1 encoder channel closed".to_string())?;
            let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
            tx.send(Av1WorkerCmd::Encode {
                nv12,
                pts_us,
                dur_us,
                force_keyframe,
                reply: reply_tx,
            })
            .map_err(|_| "AV1 encoder thread stopped unexpectedly".to_string())?;
            reply_rx
                .recv()
                .map_err(|_| "AV1 encoder thread dropped reply".to_string())??
        };

        #[cfg(not(any(windows, target_os = "linux")))]
        let raw_frames: Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame> = {
            let _ = (nv12, dur_us, force_keyframe);
            Vec::new()
        };

        Ok(self.collect_emitted(raw_frames, pts_us, duration_ticks))
    }

    fn flush(&mut self, fallback_duration: u32) -> R<Vec<(Vec<u8>, bool, Option<Vec<u8>>, u64, u32)>> {
        #[cfg(any(windows, target_os = "linux"))]
        let raw_frames = {
            let tx = self
                .cmd_tx
                .as_ref()
                .ok_or_else(|| "AV1 encoder channel closed".to_string())?;
            let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
            tx.send(Av1WorkerCmd::Flush { reply: reply_tx })
                .map_err(|_| "AV1 encoder thread stopped unexpectedly".to_string())?;
            reply_rx
                .recv()
                .map_err(|_| "AV1 encoder thread dropped reply".to_string())??
        };
        #[cfg(not(any(windows, target_os = "linux")))]
        let raw_frames: Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame> = Vec::new();

        Ok(self.collect_emitted(raw_frames, 0, fallback_duration))
    }

    fn collect_emitted(
        &mut self,
        frames: Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame>,
        fallback_pts: u64,
        fallback_dur: u32,
    ) -> Vec<(Vec<u8>, bool, Option<Vec<u8>>, u64, u32)> {
        let mut out = Vec::with_capacity(frames.len());
        for f in frames {
            let updated_cfg = if let Some(cfg) = f.config_record {
                self.av1c = cfg.clone();
                Some(cfg)
            } else {
                None
            };
            self.last_sample = Some(f.sample.clone());
            let (pts, dur) = self
                .pending_timing
                .pop_front()
                .unwrap_or((fallback_pts, fallback_dur));
            out.push((f.sample, f.keyframe, updated_cfg, pts, dur));
        }
        out
    }
}

fn parse_avcc_sps_pps(avcc: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut sps = Vec::new();
    let mut pps = Vec::new();
    if avcc.len() < 7 {
        return (sps, pps);
    }
    let num_sps = usize::from(avcc[5] & 0x1F);
    let mut pos = 6usize;
    for _ in 0..num_sps {
        if pos + 2 > avcc.len() {
            return (sps, pps);
        }
        let len = usize::from(u16::from_be_bytes([avcc[pos], avcc[pos + 1]]));
        pos += 2;
        if pos + len > avcc.len() {
            return (sps, pps);
        }
        if sps.is_empty() {
            sps.extend_from_slice(&avcc[pos..pos + len]);
        }
        pos += len;
    }
    if pos >= avcc.len() {
        return (sps, pps);
    }
    let num_pps = usize::from(avcc[pos]);
    pos += 1;
    for _ in 0..num_pps {
        if pos + 2 > avcc.len() {
            break;
        }
        let len = usize::from(u16::from_be_bytes([avcc[pos], avcc[pos + 1]]));
        pos += 2;
        if pos + len > avcc.len() {
            break;
        }
        if pps.is_empty() {
            pps.extend_from_slice(&avcc[pos..pos + len]);
        }
        pos += len;
    }
    (sps, pps)
}

#[cfg(windows)]
enum PlatformH264Backend {
    Mf(disc_os_ffi::media_mf::MfLiveVideoEncoder),
}

#[cfg(target_os = "linux")]
enum PlatformH264Backend {
    Nvenc(disc_os_ffi::media_linux::NvencLiveVideoEncoder),
    Vulkan(disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder),
    Vaapi(disc_os_ffi::media_linux::VaapiLiveVideoEncoder),
}

struct ContainerPlatformH264Encoder {
    #[cfg(any(windows, target_os = "linux"))]
    cmd_tx: Option<std::sync::mpsc::SyncSender<Av1WorkerCmd>>,
    #[cfg(any(windows, target_os = "linux"))]
    worker: Option<std::thread::JoinHandle<()>>,
    width: usize,
    height: usize,
    fps: u32,
    avcc: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    hardware: bool,
    backend_name: String,
    last_nv12: Option<Vec<u8>>,
    pending_timing: std::collections::VecDeque<(u64, u32)>,
}

impl Drop for ContainerPlatformH264Encoder {
    fn drop(&mut self) {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.cmd_tx.take();
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
        }
    }
}

impl ContainerPlatformH264Encoder {
    fn open(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        gop_frames: u32,
        hardware_only: bool,
    ) -> R<Self> {
        let f = fps.max(1);
        let gop = gop_frames.max(1);

        #[cfg(any(windows, target_os = "linux"))]
        let (cmd_tx, worker, avcc, hardware, backend_name) = {
            let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<R<(Vec<u8>, bool, String)>>(1);
            let (cmd_tx, cmd_rx) = std::sync::mpsc::sync_channel::<Av1WorkerCmd>(1);
            let w_u32 = width as u32;
            let h_u32 = height as u32;
            let br = bitrate_kbps.max(128);
            let worker = std::thread::Builder::new()
                .name("dl-h264-hw-encoder".into())
                .spawn(move || {
                    #[cfg(windows)]
                    let opened: R<(PlatformH264Backend, Vec<u8>, bool, String)> = (|| {
                        use disc_os_ffi::media_mf::{MfLiveVideoEncoder, PixelFormat, VideoCodec};
                        let open_one = || {
                            MfLiveVideoEncoder::open_codec(
                                VideoCodec::H264,
                                PixelFormat::Nv12,
                                w_u32,
                                h_u32,
                                f,
                                br,
                                gop,
                                hardware_only,
                            )
                        };
                        let mut enc = open_one()?;
                        if hardware_only && !enc.is_hardware() {
                            return Err("No hardware H.264 Media Foundation MFT available".into());
                        }
                        let is_hw = enc.is_hardware();
                        let name = enc.friendly_name().to_owned();
                        let avcc = if let Some(cfg) = enc.avcc_record().filter(|c| c.len() >= 11) {
                            cfg
                        } else {
                            // Some hardware drivers defer SPS/PPS until the first IDR frame.
                            // Probe on the initial instance to capture the exact real avcC,
                            // then reopen a clean encoder so zero probe frames remain queued.
                            let y_len = (w_u32 as usize) * (h_u32 as usize);
                            let mut probe_nv12 = vec![16u8; y_len + y_len / 2];
                            probe_nv12[y_len..].fill(128);
                            let dur_hns = (10_000_000i64 / i64::from(f)).max(1);
                            let mut found = None;
                            for i in 0..4i64 {
                                if let Ok(frames) =
                                    enc.encode_frame(&probe_nv12, i * dur_hns, dur_hns, i == 0)
                                {
                                    if let Some(cfg) = frames
                                        .into_iter()
                                        .find_map(|fr| fr.config_record)
                                        .or_else(|| enc.avcc_record())
                                        .filter(|c| c.len() >= 11)
                                    {
                                        found = Some(cfg);
                                        break;
                                    }
                                }
                            }
                            if found.is_none() {
                                if let Ok(frames) = enc.flush_frames() {
                                    found = frames
                                        .into_iter()
                                        .find_map(|fr| fr.config_record)
                                        .or_else(|| enc.avcc_record())
                                        .filter(|c| c.len() >= 11);
                                }
                            }
                            let cfg = found.ok_or_else(|| {
                                "Hardware H.264 encoder did not emit an avcC header".to_string()
                            })?;
                            drop(enc);
                            enc = open_one()?;
                            cfg
                        };
                        Ok((PlatformH264Backend::Mf(enc), avcc, is_hw, name))
                    })();

                    #[cfg(target_os = "linux")]
                    let opened: R<(PlatformH264Backend, Vec<u8>, bool, String)> = (|| {
                        use disc_os_ffi::media_linux::{
                            NvencLiveVideoEncoder, PixelFormat, VaapiLiveVideoEncoder, VideoCodec,
                        };
                        fn probe_cfg<E>(
                            enc: &mut E,
                            w_u32: u32,
                            h_u32: u32,
                            f: u32,
                            initial: Option<Vec<u8>>,
                            encode_fn: impl Fn(
                                &mut E,
                                &[u8],
                                u64,
                                u64,
                                bool,
                            ) -> R<
                                Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame>,
                            >,
                            flush_fn: impl Fn(
                                &mut E,
                            ) -> R<
                                Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame>,
                            >,
                        ) -> Option<Vec<u8>> {
                            if let Some(cfg) = initial.filter(|c| c.len() >= 11) {
                                return Some(cfg);
                            }
                            let y_len = (w_u32 as usize) * (h_u32 as usize);
                            let mut probe_nv12 = vec![16u8; y_len + y_len / 2];
                            probe_nv12[y_len..].fill(128);
                            let dur_us = (1_000_000u64 / u64::from(f)).max(1);
                            for i in 0..4u64 {
                                if let Ok(frames) =
                                    encode_fn(enc, &probe_nv12, i * dur_us, dur_us, i == 0)
                                {
                                    if let Some(cfg) = frames
                                        .into_iter()
                                        .find_map(|fr| fr.config_record)
                                        .filter(|c| c.len() >= 11)
                                    {
                                        return Some(cfg);
                                    }
                                }
                            }
                            flush_fn(enc)
                                .ok()
                                .and_then(|frames| {
                                    frames
                                        .into_iter()
                                        .find_map(|fr| fr.config_record)
                                        .filter(|c| c.len() >= 11)
                                })
                        }
                        if let Ok(mut enc) = NvencLiveVideoEncoder::open_codec(
                            VideoCodec::H264,
                            PixelFormat::Nv12,
                            w_u32,
                            h_u32,
                            f,
                            br,
                            gop,
                        ) {
                            let initial = enc.config_record();
                            if let Some(cfg) = probe_cfg(
                                &mut enc,
                                w_u32,
                                h_u32,
                                f,
                                initial,
                                |e, nv, pts, dur, k| e.encode_frame(nv, pts, dur, k),
                                |e| e.flush_frames(),
                            ) {
                                drop(enc);
                                if let Ok(fresh) = NvencLiveVideoEncoder::open_codec(
                                    VideoCodec::H264,
                                    PixelFormat::Nv12,
                                    w_u32,
                                    h_u32,
                                    f,
                                    br,
                                    gop,
                                ) {
                                    return Ok((
                                        PlatformH264Backend::Nvenc(fresh),
                                        cfg,
                                        true,
                                        "NVENC H.264".into(),
                                    ));
                                }
                            }
                        }
                        if let Ok(mut enc) =
                            disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
                                VideoCodec::H264,
                                PixelFormat::Nv12,
                                w_u32,
                                h_u32,
                                f,
                                br,
                                gop,
                            )
                        {
                            if let Some(cfg) = probe_cfg(
                                &mut enc,
                                w_u32,
                                h_u32,
                                f,
                                None,
                                |e, nv, pts, dur, k| e.encode_frame(nv, pts, dur, k),
                                |e| e.flush_frames(),
                            ) {
                                drop(enc);
                                if let Ok(fresh) =
                                    disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
                                        VideoCodec::H264,
                                        PixelFormat::Nv12,
                                        w_u32,
                                        h_u32,
                                        f,
                                        br,
                                        gop,
                                    )
                                {
                                    return Ok((
                                        PlatformH264Backend::Vulkan(fresh),
                                        cfg,
                                        true,
                                        "Vulkan Video H.264".into(),
                                    ));
                                }
                            }
                        }
                        if let Ok(mut enc) = VaapiLiveVideoEncoder::open_codec(
                            VideoCodec::H264,
                            PixelFormat::Nv12,
                            w_u32,
                            h_u32,
                            f,
                            br,
                            gop,
                        ) {
                            if let Some(cfg) = probe_cfg(
                                &mut enc,
                                w_u32,
                                h_u32,
                                f,
                                None,
                                |e, nv, pts, dur, k| e.encode_frame(nv, pts, dur, k),
                                |e| e.flush_frames(),
                            ) {
                                drop(enc);
                                if let Ok(fresh) = VaapiLiveVideoEncoder::open_codec(
                                    VideoCodec::H264,
                                    PixelFormat::Nv12,
                                    w_u32,
                                    h_u32,
                                    f,
                                    br,
                                    gop,
                                ) {
                                    return Ok((
                                        PlatformH264Backend::Vaapi(fresh),
                                        cfg,
                                        true,
                                        "VA-API H.264".into(),
                                    ));
                                }
                            }
                        }
                        let _ = hardware_only;
                        Err("No hardware H.264 encoder available on Linux".into())
                    })();

                    let mut backend = match opened {
                        Ok((b, avcc, is_hw, name)) => {
                            let _ = init_tx.send(Ok((avcc, is_hw, name)));
                            b
                        }
                        Err(e) => {
                            let _ = init_tx.send(Err(e));
                            return;
                        }
                    };

                    while let Ok(cmd) = cmd_rx.recv() {
                        match cmd {
                            Av1WorkerCmd::Encode {
                                nv12,
                                pts_us,
                                dur_us,
                                force_keyframe,
                                reply,
                            } => {
                                #[cfg(windows)]
                                let res = match &mut backend {
                                    PlatformH264Backend::Mf(enc) => enc.encode_frame(
                                        &nv12,
                                        (pts_us as i64).saturating_mul(10),
                                        (dur_us as i64).saturating_mul(10),
                                        force_keyframe,
                                    ),
                                };
                                #[cfg(target_os = "linux")]
                                let res = match &mut backend {
                                    PlatformH264Backend::Nvenc(enc) => {
                                        enc.encode_frame(&nv12, pts_us, dur_us, force_keyframe)
                                    }
                                    PlatformH264Backend::Vulkan(enc) => {
                                        enc.encode_frame(&nv12, pts_us, dur_us, force_keyframe)
                                    }
                                    PlatformH264Backend::Vaapi(enc) => {
                                        enc.encode_frame(&nv12, pts_us, dur_us, force_keyframe)
                                    }
                                };
                                let _ = reply.send(res);
                            }
                            Av1WorkerCmd::Flush { reply } => {
                                #[cfg(windows)]
                                let res = match &mut backend {
                                    PlatformH264Backend::Mf(enc) => enc.flush_frames(),
                                };
                                #[cfg(target_os = "linux")]
                                let res = match &mut backend {
                                    PlatformH264Backend::Nvenc(enc) => enc.flush_frames(),
                                    PlatformH264Backend::Vulkan(enc) => enc.flush_frames(),
                                    PlatformH264Backend::Vaapi(enc) => enc.flush_frames(),
                                };
                                let _ = reply.send(res);
                            }
                        }
                    }
                })
                .map_err(|e| format!("Failed to spawn hardware H.264 encoder thread: {e}"))?;

            let (avcc, hardware, backend_name) = match init_rx.recv() {
                Ok(Ok(info)) => info,
                Ok(Err(e)) => {
                    let _ = worker.join();
                    return Err(e);
                }
                Err(_) => {
                    let _ = worker.join();
                    return Err("Hardware H.264 encoder worker terminated during initialization".into());
                }
            };
            (cmd_tx, worker, avcc, hardware, backend_name)
        };

        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = (bitrate_kbps, gop, hardware_only, f);
            return Err("No platform hardware H.264 encoder is available on this target".into());
        }

        #[cfg(any(windows, target_os = "linux"))]
        {
            let (sps, pps) = parse_avcc_sps_pps(&avcc);
            Ok(Self {
                cmd_tx: Some(cmd_tx),
                worker: Some(worker),
                width,
                height,
                fps: f,
                avcc,
                sps,
                pps,
                hardware,
                backend_name,
                last_nv12: None,
                pending_timing: std::collections::VecDeque::new(),
            })
        }
    }

    fn avcc_record(&self) -> Vec<u8> {
        self.avcc.clone()
    }

    fn sps_nal(&self) -> &[u8] {
        &self.sps
    }

    fn pps_nal(&self) -> &[u8] {
        &self.pps
    }

    fn is_hardware(&self) -> bool {
        self.hardware
    }

    fn backend_name(&self) -> &str {
        &self.backend_name
    }

    fn encode_nv12(
        &mut self,
        nv12: Vec<u8>,
        pts_us: u64,
        duration_ticks: u32,
        force_keyframe: bool,
    ) -> R<Vec<(Vec<u8>, bool, Option<Vec<u8>>, u64, u32)>> {
        self.last_nv12 = Some(nv12.clone());
        self.pending_timing.push_back((pts_us, duration_ticks));
        let dur_us = (1_000_000u64 / u64::from(self.fps.max(1))).max(1);

        #[cfg(any(windows, target_os = "linux"))]
        let raw_frames = {
            let tx = self
                .cmd_tx
                .as_ref()
                .ok_or_else(|| "Hardware H.264 encoder channel closed".to_string())?;
            let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
            tx.send(Av1WorkerCmd::Encode {
                nv12,
                pts_us,
                dur_us,
                force_keyframe,
                reply: reply_tx,
            })
            .map_err(|_| "Hardware H.264 encoder thread stopped unexpectedly".to_string())?;
            reply_rx
                .recv()
                .map_err(|_| "Hardware H.264 encoder thread dropped reply".to_string())??
        };

        #[cfg(not(any(windows, target_os = "linux")))]
        let raw_frames: Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame> = {
            let _ = (nv12, dur_us, force_keyframe);
            Vec::new()
        };

        Ok(self.collect_emitted(raw_frames, pts_us, duration_ticks))
    }

    fn encode_yuv420p(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        duration_ticks: u32,
        force_keyframe: bool,
    ) -> R<Vec<(Vec<u8>, bool, Option<Vec<u8>>, u64, u32)>> {
        let y_len = self.width * self.height;
        let uv_len = (self.width / 2) * (self.height / 2);
        let mut nv12 = Vec::with_capacity(y_len + uv_len * 2);
        nv12.extend_from_slice(&y[..y_len]);
        for i in 0..uv_len {
            nv12.push(u[i]);
            nv12.push(v[i]);
        }
        self.encode_nv12(nv12, pts_us, duration_ticks, force_keyframe)
    }

    fn encode_duplicate(
        &mut self,
        pts_us: u64,
        duration_ticks: u32,
    ) -> R<Vec<(Vec<u8>, bool, Option<Vec<u8>>, u64, u32)>> {
        let nv12 = self
            .last_nv12
            .clone()
            .ok_or_else(|| "No reference picture available to hold".to_string())?;
        self.encode_nv12(nv12, pts_us, duration_ticks, false)
    }

    fn flush(
        &mut self,
        fallback_duration: u32,
    ) -> R<Vec<(Vec<u8>, bool, Option<Vec<u8>>, u64, u32)>> {
        #[cfg(any(windows, target_os = "linux"))]
        let raw_frames = {
            let tx = self
                .cmd_tx
                .as_ref()
                .ok_or_else(|| "Hardware H.264 encoder channel closed".to_string())?;
            let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
            tx.send(Av1WorkerCmd::Flush { reply: reply_tx })
                .map_err(|_| "Hardware H.264 encoder thread stopped unexpectedly".to_string())?;
            reply_rx
                .recv()
                .map_err(|_| "Hardware H.264 encoder thread dropped reply".to_string())??
        };
        #[cfg(not(any(windows, target_os = "linux")))]
        let raw_frames: Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame> = Vec::new();

        Ok(self.collect_emitted(raw_frames, 0, fallback_duration))
    }

    fn collect_emitted(
        &mut self,
        frames: Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame>,
        fallback_pts: u64,
        fallback_dur: u32,
    ) -> Vec<(Vec<u8>, bool, Option<Vec<u8>>, u64, u32)> {
        let mut out = Vec::with_capacity(frames.len());
        for f in frames {
            let updated_cfg = if let Some(cfg) = f.config_record.filter(|c| c.len() >= 11) {
                let (sps, pps) = parse_avcc_sps_pps(&cfg);
                if !sps.is_empty() {
                    self.sps = sps;
                }
                if !pps.is_empty() {
                    self.pps = pps;
                }
                self.avcc = cfg.clone();
                Some(cfg)
            } else {
                None
            };
            let (pts, dur) = self
                .pending_timing
                .pop_front()
                .unwrap_or((fallback_pts, fallback_dur));
            out.push((f.sample, f.keyframe, updated_cfg, pts, dur));
        }
        out
    }
}

static TWO_PASS_SPOOL_SEQ: AtomicU64 = AtomicU64::new(1);

/// Summary produced when `ContainerMediaSink` completes a genuine two-pass VBR encode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwoPassVbrReport {
    pub mode: String,
    pub pass1_frames: u64,
    pub pass2_frames: u64,
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub pass1_avg_bitrate_kbps: u32,
    pub pass2_avg_bitrate_kbps: u32,
    pub pass2_peak_1s_kbps: u32,
    pub qp_min_used: u8,
    pub qp_max_used: u8,
    pub planned_qps: Vec<u8>,
    pub pass1_completed: bool,
    pub pass2_completed: bool,
    pub frames_analyzed: usize,
    pub scene_cuts_detected: usize,
    pub min_qp: u8,
    pub max_qp: u8,
    pub achieved_bitrate_kbps: u32,
    pub peak_1s_bitrate_kbps: u32,
    pub total_video_bytes: u64,
    pub per_frame_bytes: Vec<usize>,
    pub per_frame_qp: Vec<u8>,
}

#[derive(Clone, Debug)]
struct TwoPassFrameStat {
    pts_us: u64,
    duration_ticks: u32,
    force_idr: bool,
    is_idr: bool,
    pass1_bits: u64,
    pass1_qp: u8,
    complexity: f64,
}

struct TwoPassAudioPacket {
    pts_us: u64,
    /// `None` for primary audio track; `Some(idx)` for extra audio track `idx`.
    extra_index: Option<usize>,
    data: Vec<u8>,
    sample_frames: u32,
}

/// Stage each picture once. Keep the in-memory prefix within the active
/// resource policy and spill the remainder to an exclusively created file.
struct MultipassStaging {
    mode: String,
    quarter_res: bool,
    pass2_config: H264EncoderConfig,
    analyzer: Pass1Analyzer,
    ram_budget: Option<u64>,
    spool: TwoPassSpool,
    stats: Vec<TwoPassFrameStat>,
    buffered_audio: Vec<TwoPassAudioPacket>,
    prev_qres_y: Vec<u8>,
    last_yuv: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>,
}

impl MultipassStaging {
    fn new(
        pass2_config: H264EncoderConfig,
        ram_budget: Option<u64>,
        mode: String,
        output_path: &Path,
    ) -> Self {
        let analysis = pass2_config.multipass;
        let quarter_res = analysis == MultipassMode::QuarterRes;
        let ram_limit = ram_budget
            .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
            .unwrap_or(usize::MAX);
        let spool = TwoPassSpool::new(
            output_path,
            &mode,
            pass2_config.width,
            pass2_config.height,
            ram_limit,
            quarter_res,
        );
        Self {
            mode,
            quarter_res,
            analyzer: Pass1Analyzer::new(pass2_config.width, pass2_config.height, analysis),
            pass2_config,
            ram_budget,
            spool,
            stats: Vec::new(),
            buffered_audio: Vec::new(),
            prev_qres_y: Vec::new(),
            last_yuv: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spool_frame(
        &mut self,
        output_path: &Path,
        width: usize,
        height: usize,
        keyframe_interval: u32,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        duration_ticks: u32,
        force_idr: bool,
    ) -> R<()> {
        self.spool.push_frame(
            output_path,
            width,
            height,
            keyframe_interval,
            y,
            u,
            v,
            pts_us,
            duration_ticks,
            force_idr,
        )
    }

    fn analyze_quarter_res(&mut self, y: &[u8], w: usize, h: usize, force_idr: bool) -> (bool, u64, u8, f64) {
        let qw = (w / 2).max(1);
        let qh = (h / 2).max(1);
        let mut qy = vec![0u8; qw * qh];
        let mut spatial_diff = 0u64;
        for py in 0..qh {
            let r0 = (py * 2) * w;
            let r1 = (py * 2 + 1).min(h - 1) * w;
            for px in 0..qw {
                let c0 = px * 2;
                let c1 = (c0 + 1).min(w - 1);
                let avg = (u16::from(y[r0 + c0])
                    + u16::from(y[r0 + c1])
                    + u16::from(y[r1 + c0])
                    + u16::from(y[r1 + c1])
                    + 2)
                    >> 2;
                let v = avg as u8;
                qy[py * qw + px] = v;
                if px > 0 {
                    spatial_diff += u64::from(v.abs_diff(qy[py * qw + px - 1]));
                }
                if py > 0 {
                    spatial_diff += u64::from(v.abs_diff(qy[(py - 1) * qw + px]));
                }
            }
        }
        let mut temp_mad = 0.0f64;
        if self.prev_qres_y.len() == qy.len() {
            let sum: u64 = qy
                .iter()
                .zip(self.prev_qres_y.iter())
                .map(|(a, b)| u64::from(a.abs_diff(*b)))
                .sum();
            temp_mad = (sum as f64) / (qy.len().max(1) as f64);
        }
        let scene_cut = !self.prev_qres_y.is_empty() && temp_mad > 40.0;
        let is_idr = force_idr
            || self.stats.is_empty()
            || scene_cut
            || (self.stats.len() as u32 % self.pass2_config.keyframe_interval.max(1) == 0);
        self.prev_qres_y = qy;

        let spatial_avg = (spatial_diff as f64) / (2.0 * (qw * qh).max(1) as f64);
        let base_qp = self.pass2_config.qp_min.max(22).min(self.pass2_config.qp_max);
        let target_frame_bits = (f64::from(self.pass2_config.bitrate_kbps) * 1000.0)
            / f64::from(self.pass2_config.fps.max(1));
        let complexity = ((spatial_avg * 1.4 + temp_mad * 2.2 + 2.0) * if is_idr { 1.6 } else { 1.0 })
            .max(1.0);
        let est_bits = ((target_frame_bits * (complexity / 18.0).clamp(0.25, 3.5)).round() as u64)
            .max(256);
        (is_idr, est_bits, base_qp, complexity)
    }

    fn solve_pass2_schedule(
        stats: &[TwoPassFrameStat],
        target_bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        fps: u32,
        qp_min: u8,
        qp_max: u8,
    ) -> (Vec<u8>, Vec<f64>) {
        let n = stats.len();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        let fps_f = f64::from(fps.max(1));
        let duration_sec = (n as f64) / fps_f;
        let total_budget_bits = f64::from(target_bitrate_kbps) * 1000.0 * duration_sec;

        // Curve compression (qcomp = 0.60) with keyframe allocation boost.
        let weights: Vec<f64> = stats
            .iter()
            .map(|s| {
                let c = s.complexity.max(1.0).powf(0.60);
                if s.is_idr { c * 1.45 } else { c }
            })
            .collect();
        let sum_w: f64 = weights.iter().sum::<f64>().max(1.0);
        let mut target_bits: Vec<f64> = weights
            .iter()
            .map(|&w| (total_budget_bits * (w / sum_w)).max(256.0))
            .collect();

        // Enforce 1-second peak window maximum bitrate when configured (`output.video_max_bitrate_kbps`).
        if let Some(max_kbps) = max_bitrate_kbps {
            let win = (fps.max(1) as usize).min(n);
            let max_win_bits = f64::from(max_kbps.max(1)) * 1000.0 * (win as f64 / fps_f);
            for _ in 0..8 {
                let mut excess = 0.0f64;
                let mut clamped = vec![false; n];
                for start in 0..=n.saturating_sub(win) {
                    let win_sum: f64 = target_bits[start..start + win].iter().sum();
                    if win_sum > max_win_bits {
                        let scale = max_win_bits / win_sum;
                        for idx in start..start + win {
                            let new_b = (target_bits[idx] * scale).max(256.0);
                            excess += (target_bits[idx] - new_b).max(0.0);
                            target_bits[idx] = new_b;
                            clamped[idx] = true;
                        }
                    }
                }
                if excess < 1.0 {
                    break;
                }
                let free_sum: f64 = target_bits
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| !clamped[i])
                    .map(|(_, &b)| b)
                    .sum();
                if free_sum <= 1.0 {
                    break;
                }
                for (i, b) in target_bits.iter_mut().enumerate() {
                    if !clamped[i] {
                        *b += excess * (*b / free_sum);
                    }
                }
            }
        }

        // Convert Pass-1 (bits, qp) + Pass-2 target bits into Pass-2 slice QPs via R-Q law:
        // bits ~ 2^((qp1 - qp2) / 6) => qp2 = qp1 + 6 * log2(pass1_bits / target_bits).
        let qps: Vec<u8> = stats
            .iter()
            .zip(target_bits.iter())
            .map(|(s, &tb)| {
                let ratio = (s.pass1_bits.max(256) as f64) / tb.max(256.0);
                let qp_f = f64::from(s.pass1_qp) + 6.0 * ratio.log2();
                qp_f.round().clamp(f64::from(qp_min), f64::from(qp_max)) as u8
            })
            .collect();
        (qps, target_bits)
    }
}


// ---------------------------------------------------------------------------
// RFC 9639 Lossless FLAC Encoder (constant and verbatim subframes + CRC-8 / CRC-16)
// ---------------------------------------------------------------------------

struct FlacStreamEncoder {
    sample_rate: u32,
    channels: usize,
    bits_per_sample: u16,
    block_size: usize,
    pending_pcm: Vec<i32>,
    frame_number: u64,
    total_samples: u64,
}

impl FlacStreamEncoder {
    fn new(sample_rate: u32, channels: usize, bits_per_sample: u16) -> Self {
        let bps = match bits_per_sample {
            32 => 32,
            24.. => 24,
            _ => 16,
        };
        Self {
            sample_rate: sample_rate.clamp(1, 655_350),
            channels: channels.clamp(1, 8),
            bits_per_sample: bps,
            block_size: 1024,
            pending_pcm: Vec::new(),
            frame_number: 0,
            total_samples: 0,
        }
    }

    /// 34-byte FLAC `STREAMINFO` payload.
    fn streaminfo(&self) -> [u8; 34] {
        let mut s = [0u8; 34];
        let bs = self.block_size as u16;
        s[0..2].copy_from_slice(&bs.to_be_bytes());
        s[2..4].copy_from_slice(&bs.to_be_bytes());
        // s[4..10] = min/max frame size = 0 (unknown)
        let sr = self.sample_rate & 0xFFFFF;
        let ch_m1 = ((self.channels - 1) & 0x07) as u32;
        let bps_m1 = ((self.bits_per_sample - 1) & 0x1F) as u32;
        // A zero count means unknown. Never wrap a long recording's 36-bit count.
        let total = if self.total_samples < 1 << 36 { self.total_samples } else { 0 };
        let hi_total = (total >> 32) as u32;
        let packed = (sr << 12) | (ch_m1 << 9) | (bps_m1 << 4) | hi_total;
        s[10..14].copy_from_slice(&packed.to_be_bytes());
        s[14..18].copy_from_slice(&(total as u32).to_be_bytes());
        // s[18..34] = 16-byte MD5 (0 = unset per RFC 9639)
        s
    }

    /// Matroska `A_FLAC` CodecPrivate: `"fLaC"` + last-metadata-block `STREAMINFO` (42 bytes).
    fn mkv_codec_private(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(42);
        out.extend_from_slice(b"fLaC");
        out.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
        out.extend_from_slice(&self.streaminfo());
        out
    }

    /// ISO BMFF `dfLa` full box for `fLaC` sample entry.
    fn mp4_dfla_box(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(38);
        body.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
        body.extend_from_slice(&self.streaminfo());
        mp4_full_box(b"dfLa", 0, 0, &body)
    }

    fn push_f32(&mut self, interleaved: &[f32]) -> Vec<(Vec<u8>, u32)> {
        let scale = f64::from(1u32 << (self.bits_per_sample - 1));
        let mut frames = Vec::new();
        let stride = self.block_size * self.channels;
        for &s in interleaved {
            let v = (f64::from(s) * scale).round().clamp(-scale, scale - 1.0) as i32;
            self.pending_pcm.push(v);
            if self.pending_pcm.len() == stride {
                let mut chunk = std::mem::take(&mut self.pending_pcm);
                frames.push((self.encode_block(&chunk, self.block_size), self.block_size as u32));
                chunk.clear();
                self.pending_pcm = chunk;
            }
        }
        frames
    }

    fn flush(&mut self) -> Option<(Vec<u8>, u32)> {
        if self.pending_pcm.is_empty() {
            return None;
        }
        let count = self.pending_pcm.len() / self.channels;
        if count == 0 {
            self.pending_pcm.clear();
            return None;
        }
        let chunk: Vec<i32> = self.pending_pcm.drain(..count * self.channels).collect();
        Some((self.encode_block(&chunk, count), count as u32))
    }

    fn encode_block(&mut self, interleaved: &[i32], samples_per_ch: usize) -> Vec<u8> {
        let width = usize::from(self.bits_per_sample / 8);
        let mut out = Vec::with_capacity(32 + interleaved.len() * width);
        // Sync code 0xFFF8 (fixed blocksize = 0)
        out.push(0xFF);
        out.push(0xF8);
        // Block size code = 0b0111 (16-bit block_size - 1 at end of header),
        // Sample rate code = 0b1101 (16-bit sample rate in Hz at end of header when <= 65535, else 0b0000 from STREAMINFO)
        let explicit_sr = self.sample_rate <= 65_535;
        let sr_code = if explicit_sr { 0x0D } else { 0x00 };
        out.push(0x70 | sr_code);
        let ch_code = ((self.channels - 1) as u8) & 0x07;
        let bps_code = match self.bits_per_sample {
            16 => 0b100,
            24 => 0b110,
            _ => 0, // 32-bit PCM, precision supplied by STREAMINFO
        };
        out.push((ch_code << 4) | (bps_code << 1));
        write_flac_utf8_u64(&mut out, self.frame_number);
        self.frame_number += 1;
        self.total_samples += samples_per_ch as u64;
        out.extend_from_slice(&((samples_per_ch - 1) as u16).to_be_bytes());
        if explicit_sr {
            out.extend_from_slice(&(self.sample_rate as u16).to_be_bytes());
        }
        let crc8 = flac_crc8(&out);
        out.push(crc8);

        for ch in 0..self.channels {
            let channel = interleaved[ch..].iter().step_by(self.channels);
            let constant = channel.clone().all(|&sample| sample == interleaved[ch]);
            out.push(if constant { 0x00 } else { 0x02 });
            for &sample in channel.take(if constant { 1 } else { samples_per_ch }) {
                out.extend_from_slice(&sample.to_be_bytes()[4 - width..]);
            }
        }
        let crc16 = flac_crc16(&out);
        out.extend_from_slice(&crc16.to_be_bytes());
        out
    }
}

fn write_flac_utf8_u64(out: &mut Vec<u8>, v: u64) {
    // Fixed-block streams use the full 31-bit frame number. Four bytes alone
    // would repeat a frame number after about 12 hours at 48 kHz / 1024.
    let (prefix, extra) = match v {
        0..=0x7f => (0, 0),
        0x80..=0x7ff => (0xc0, 1),
        0x800..=0xffff => (0xe0, 2),
        0x1_0000..=0x1f_ffff => (0xf0, 3),
        0x20_0000..=0x3ff_ffff => (0xf8, 4),
        _ => (0xfc, 5),
    };
    out.push(prefix | (v >> (extra * 6)) as u8);
    for n in (0..extra).rev() {
        out.push(0x80 | ((v >> (n * 6)) as u8 & 0x3f));
    }
}


fn flac_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if (crc & 0x80) != 0 { (crc << 1) ^ 0x07 } else { crc << 1 };
        }
    }
    crc
}

fn flac_crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

// ---------------------------------------------------------------------------
// Unified ContainerMediaSink
// ---------------------------------------------------------------------------

enum VideoCoder {
    AudioOnly,
    H264(RealH264Encoder),
    PlatformH264(Box<ContainerPlatformH264Encoder>),
    Hevc(disc_library::media_pipeline::hevc::HevcPrecisionIntraEncoder),
    Av1(Av1IntraEncoder),
    PlatformAv1(Box<ContainerAv1Encoder>),
    ProRes422(Box<ProRes422Encoder>),
    Ffv1Intra(Box<Ffv1IntraEncoder>),
    ProRes(ProResEncoder),
    Vc3(crate::media_pipeline::vc3::Encoder),
    ProRes4444 {
        profile: disc_library::mezzanine_codecs::ProResProfile,
        last_sample: Option<Vec<u8>>,
    },
    Dnx {
        profile: disc_library::mezzanine_codecs::DnxProfile,
        last_sample: Option<Vec<u8>>,
    },
    Ffv1(Ffv1Encoder),
    Vc3Mezzanine(Vc3MezzanineEncoder),
    Mjpeg(MjpegIntraEncoder),
    Vp8(Vp8Encoder),
}

/// Bounded Pass-1 frame spool for real two-pass VBR encoding.
/// Keeps YUV420p frames in memory while under the active R16 RAM ceiling and spills
/// cleanly to a temporary file beside the output when larger, deleting the spool on drop.
struct TwoPassSpool {
    mode: String,
    frame_bytes: usize,
    ram_limit_bytes: usize,
    quarter_res: bool,
    stats: Vec<Pass1FrameStat>,
    frames_pts_us: Vec<(u64, u32, bool)>,
    ram_frames: Vec<Vec<u8>>,
    spill_path: Option<PathBuf>,
    spill_file: Option<File>,
    prev_y: Option<Vec<u8>>,
    frames_since_idr: u32,
}

impl TwoPassSpool {
    fn new(
        output_path: &Path,
        mode: &str,
        width: usize,
        height: usize,
        ram_limit_bytes: usize,
        quarter_res: bool,
    ) -> Self {
        let frame_bytes = width * height + (width / 2) * (height / 2) * 2;
        let _ = output_path;
        Self {
            mode: mode.to_owned(),
            frame_bytes,
            ram_limit_bytes,
            quarter_res,
            stats: Vec::new(),
            frames_pts_us: Vec::new(),
            ram_frames: Vec::new(),
            spill_path: None,
            spill_file: None,
            prev_y: None,
            frames_since_idr: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_frame(
        &mut self,
        output_path: &Path,
        width: usize,
        height: usize,
        keyframe_interval: u32,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        duration_ticks: u32,
        force_idr: bool,
    ) -> R<()> {
        let frame_index = self.stats.len() as u64;
        let stat = analyze_frame_pass1(
            y,
            self.prev_y.as_deref(),
            width,
            height,
            frame_index,
            pts_us,
            force_idr,
            self.frames_since_idr,
            keyframe_interval,
            self.quarter_res,
        );
        if stat.is_keyframe {
            self.frames_since_idr = 1;
        } else {
            self.frames_since_idr = self.frames_since_idr.saturating_add(1);
        }
        let prev = self.prev_y.get_or_insert_with(Vec::new);
        prev.clear();
        prev.try_reserve_exact(y.len()).map_err(|e| e.to_string())?;
        prev.extend_from_slice(y);
        self.stats.try_reserve(1).map_err(|e| e.to_string())?;
        self.frames_pts_us.try_reserve(1).map_err(|e| e.to_string())?;
        self.stats.push(stat);
        self.frames_pts_us.push((pts_us, duration_ticks, force_idr));

        let mut packed = Vec::new();
        let current_ram = self.ram_frames.len().saturating_mul(self.frame_bytes);
        if self.spill_file.is_none()
            && current_ram.saturating_add(self.frame_bytes) <= self.ram_limit_bytes
            && self.ram_frames.try_reserve(1).is_ok()
            && packed.try_reserve_exact(self.frame_bytes).is_ok()
        {
            packed.extend_from_slice(y);
            packed.extend_from_slice(u);
            packed.extend_from_slice(v);
            self.ram_frames.push(packed);
        } else {
            if self.spill_file.is_none() {
                let mut spool_path = output_path.to_path_buf();
                let fname = output_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("encode");
                let seq = TWO_PASS_SPOOL_SEQ.fetch_add(1, Ordering::Relaxed);
                spool_path.set_file_name(format!(".{fname}.pass1.{}.{}.yuv", std::process::id(), seq));
                let mut file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(&spool_path)
                    .map_err(|e| format!("create pass-1 spool {}: {e}", spool_path.display()))?;
                self.spill_path = Some(spool_path);
                for existing in self.ram_frames.drain(..) {
                    file.write_all(&existing).map_err(|e| e.to_string())?;
                }
                self.spill_file = Some(file);
            }
            if let Some(ref mut file) = self.spill_file {
                for plane in [y, u, v] {
                    file.write_all(plane).map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }

    fn frame_count(&self) -> usize {
        self.stats.len()
    }

    fn read_frame(&mut self, index: usize, buf: &mut Vec<u8>) -> R<()> {
        if let Some(ref mut file) = self.spill_file {
            file.seek(SeekFrom::Start((index as u64) * (self.frame_bytes as u64)))
                .map_err(|e| e.to_string())?;
            buf.resize(self.frame_bytes, 0);
            file.read_exact(buf).map_err(|e| e.to_string())?;
            Ok(())
        } else {
            let src = self
                .ram_frames
                .get(index)
                .ok_or("Pass-1 frame index out of bounds")?;
            buf.clear();
            buf.extend_from_slice(src);
            Ok(())
        }
    }

    fn cleanup(&mut self) {
        self.spill_file = None;
        if let Some(path) = self.spill_path.take() {
            let _ = std::fs::remove_file(path);
        }
        self.ram_frames.clear();
        self.prev_y = None;
    }
}

impl Drop for TwoPassSpool {
    fn drop(&mut self) {
        self.cleanup();
    }
}

enum AudioCoder {
    Aac {
        stream: AacPcmStream,
        asc: [u8; 2],
        bitrate_bps: u32,
    },
    Pcm {
        bits_per_sample: u16,
        pending: Vec<u8>,
        block_frames: usize,
    },
    Flac(FlacStreamEncoder),
    Ac3(ac3::Ac3StreamEncoder),
    Vorbis(VorbisStreamEncoder),
}

/// Telemetry snapshot for continuous live capture audio drift resynchronization.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveAudioResyncStats {
    pub anchors_observed: usize,
    pub measured_drift_ppm: f64,
    pub active_resample_ratio: f64,
    pub max_abs_sync_error_ms: f64,
    pub final_sync_error_ms: f64,
    pub resync_adjustments: u64,
}

/// Continuous live-capture audio clock drift tracker and phase-continuous fractional
/// resampler backed by [`crate::audio_loudness::DriftTracker`].
///
/// Tracks the incoming hardware audio clock against the recording's video reference
/// PTS over long captures, smoothly compensating crystal skew (ppm drift) without
/// clicks or zero-gap glitches and clamping severe hardware stalls cleanly.
struct LiveAudioResync {
    input_rate: u32,
    output_rate: u32,
    channels: usize,
    initial_offset_frames: f64,
    baseline_interleave_frames: Option<f64>,
    raw_anchors: std::collections::VecDeque<(i64, i64)>,
    last_video_pts_us: u64,
    last_anchor_video_us: u64,
    total_input_frames: u64,
    total_output_frames: u64,
    phase: f64,
    prev_frame: Vec<f32>,
    has_prev: bool,
    active_ratio: f64,
    measured_drift_ppm: f64,
    anchors_observed: usize,
    max_abs_sync_error_ms: f64,
    final_sync_error_ms: f64,
    resync_adjustments: u64,
}

/// Robust Theil-Sen median-slope clock-drift estimator over `(audio_90khz, video_90khz)`
/// anchor pairs (matching the 90 kHz drift model in `audio_loudness.rs`).
///
/// Returns `(rate_ticks_per_second, resample_ratio)` where a fast audio clock yields
/// `rate > 0` and `resample_ratio = 1.0 - rate / 90_000.0 < 1.0`.
fn estimate_theil_sen_clock_drift(anchors: &std::collections::VecDeque<(i64, i64)>) -> (f64, f64) {
    const CLOCK_HZ: f64 = 90_000.0;
    if anchors.len() < 2 {
        return (0.0, 1.0);
    }
    let first_video = anchors.front().map(|&(_, v)| v).unwrap_or(0);
    let points: Vec<(f64, f64)> = anchors
        .iter()
        .map(|&(a, v)| ((v - first_video) as f64 / CLOCK_HZ, (a - v) as f64))
        .collect();
    let count = points.len();
    let mut slopes = Vec::with_capacity(count * (count - 1) / 2);
    for i in 0..count {
        let (t0, o0) = points[i];
        for &(t1, o1) in &points[(i + 1)..] {
            if (t1 - t0).abs() > 1e-9 {
                slopes.push((o1 - o0) / (t1 - t0));
            }
        }
    }
    if slopes.is_empty() {
        return (0.0, 1.0);
    }
    slopes.sort_by(|a, b| a.total_cmp(b));
    let mid = slopes.len() / 2;
    let rate = if slopes.len() % 2 == 1 {
        slopes[mid]
    } else {
        0.5 * (slopes[mid - 1] + slopes[mid])
    };
    (rate, 1.0 - rate / CLOCK_HZ)
}

impl LiveAudioResync {
    fn new(input_rate: u32, output_rate: u32, channels: usize, offset_ms: i64) -> Self {
        let out_r = output_rate.max(1);
        Self {
            input_rate: input_rate.max(1),
            output_rate: out_r,
            channels: channels.max(1),
            initial_offset_frames: (offset_ms as f64) * f64::from(out_r) / 1000.0,
            baseline_interleave_frames: None,
            raw_anchors: std::collections::VecDeque::with_capacity(40),
            last_video_pts_us: 0,
            last_anchor_video_us: 0,
            total_input_frames: 0,
            total_output_frames: 0,
            phase: 0.0,
            prev_frame: vec![0.0; channels.max(1)],
            has_prev: false,
            active_ratio: 1.0,
            measured_drift_ppm: 0.0,
            anchors_observed: 0,
            max_abs_sync_error_ms: 0.0,
            final_sync_error_ms: 0.0,
            resync_adjustments: 0,
        }
    }

    fn stats(&self) -> LiveAudioResyncStats {
        LiveAudioResyncStats {
            anchors_observed: self.anchors_observed,
            measured_drift_ppm: self.measured_drift_ppm,
            active_resample_ratio: self.active_ratio,
            max_abs_sync_error_ms: self.max_abs_sync_error_ms,
            final_sync_error_ms: self.final_sync_error_ms,
            resync_adjustments: self.resync_adjustments,
        }
    }

    fn process_block(
        &mut self,
        mapped: &[f32],
        video_pts_us: Option<u64>,
    ) -> Vec<f32> {
        let ch = self.channels;
        let in_frames = mapped.len() / ch;
        if in_frames == 0 {
            return Vec::new();
        }
        self.total_input_frames += in_frames as u64;
        let base_ratio = f64::from(self.output_rate) / f64::from(self.input_rate);
        let mut drift_ratio = 1.0f64;
        let mut hard_pad_frames = 0usize;
        let mut hard_drop_frames = 0usize;

        if let Some(v_us) = video_pts_us {
            if v_us > self.last_video_pts_us {
                self.last_video_pts_us = v_us;
                // Record a bounded rolling window of 90 kHz clock anchors (~every >= 60 ms)
                // into DriftTracker so long captures stay O(1) CPU/memory.
                if self.anchors_observed == 0
                    || v_us.saturating_sub(self.last_anchor_video_us) >= 60_000
                {
                    let audio_ticks = ((self.total_input_frames as f64) * 90_000.0
                        / f64::from(self.input_rate))
                        .round() as i64;
                    let video_ticks = ((v_us as f64) * 0.09).round() as i64;
                    if self.raw_anchors.len() >= 32 {
                        self.raw_anchors.pop_front();
                    }
                    self.raw_anchors.push_back((audio_ticks, video_ticks));
                    self.last_anchor_video_us = v_us;
                    self.anchors_observed += 1;
                }

                let mut tracker_ratio = 1.0f64;
                if self.raw_anchors.len() >= 2 {
                    let (rate_ticks_per_sec, ratio) =
                        estimate_theil_sen_clock_drift(&self.raw_anchors);
                    self.measured_drift_ppm = rate_ticks_per_sec * 1_000_000.0 / 90_000.0;
                    tracker_ratio = ratio.clamp(0.98, 1.02);
                }

                // Continuous proportional phase servo against video timeline, preserving
                // any initial sub-100ms audio/video framing interleaving lead/lag.
                let video_frames = (v_us as f64) * f64::from(self.output_rate) / 1_000_000.0;
                if self.baseline_interleave_frames.is_none() {
                    let max_interleave = f64::from(self.output_rate) * 0.10;
                    let expected_nominal = video_frames + self.initial_offset_frames;
                    let actual_nominal =
                        (self.total_output_frames as f64) + (in_frames as f64) * base_ratio;
                    let lead =
                        (actual_nominal - expected_nominal).clamp(-max_interleave, max_interleave);
                    self.baseline_interleave_frames = Some(lead);
                }
                let target_out = video_frames
                    + self.initial_offset_frames
                    + self.baseline_interleave_frames.unwrap_or(0.0);
                let projected_out =
                    (self.total_output_frames as f64) + (in_frames as f64) * base_ratio * tracker_ratio;
                let err_frames = target_out - projected_out;
                let err_ms = err_frames * 1000.0 / f64::from(self.output_rate);
                self.final_sync_error_ms = err_ms;
                self.max_abs_sync_error_ms = self.max_abs_sync_error_ms.max(err_ms.abs());

                if err_ms.abs() > 180.0 && self.anchors_observed >= 4 {
                    // Severe capture stall / discontinuity: bounded step resync to within 25 ms.
                    let max_step = (self.output_rate as usize) / 2;
                    if err_frames > 0.0 {
                        hard_pad_frames = (err_frames.round() as usize).min(max_step);
                    } else {
                        hard_drop_frames = ((-err_frames).round() as usize).min(in_frames / 2);
                    }
                    self.resync_adjustments += 1;
                    drift_ratio = tracker_ratio;
                } else if err_ms.abs() > 1.5 || (tracker_ratio - 1.0).abs() > 1e-6 {
                    let servo_gain = (err_frames / (f64::from(self.output_rate) * 0.25))
                        .clamp(-0.02, 0.02);
                    drift_ratio = (tracker_ratio * (1.0 + servo_gain)).clamp(0.98, 1.02);
                    if (drift_ratio - 1.0).abs() > 1e-6 {
                        self.resync_adjustments += 1;
                    }
                }
            }
        }

        self.active_ratio = drift_ratio;
        let slice = if hard_drop_frames > 0 && hard_drop_frames < in_frames {
            &mapped[hard_drop_frames * ch..]
        } else {
            mapped
        };
        let eff_in_frames = slice.len() / ch;
        let total_ratio = base_ratio * drift_ratio;

        // Fast bit-exact passthrough when clocks are locked and rates match.
        if (total_ratio - 1.0).abs() < 1e-7
            && self.phase.abs() < 1e-7
            && hard_pad_frames == 0
        {
            if let Some(last) = slice.chunks_exact(ch).last() {
                self.prev_frame.copy_from_slice(last);
                self.has_prev = true;
            }
            self.total_output_frames += eff_in_frames as u64;
            return slice.to_vec();
        }

        // Phase-continuous linear interpolation resampler across block boundaries.
        let step = 1.0 / total_ratio.max(0.05);
        let est_out = ((eff_in_frames as f64) * total_ratio).ceil() as usize + hard_pad_frames + 4;
        let mut out = Vec::with_capacity(est_out * ch);
        if hard_pad_frames > 0 {
            out.resize(hard_pad_frames * ch, 0.0f32);
        }
        let mut pos = self.phase;
        let limit = eff_in_frames as f64;
        while pos < limit {
            let idx = pos.floor() as isize;
            let frac = pos - (idx as f64);
            for c in 0..ch {
                let s0 = if idx < 0 {
                    if self.has_prev {
                        self.prev_frame[c]
                    } else {
                        slice[c]
                    }
                } else {
                    slice[(idx as usize) * ch + c]
                };
                let next_idx = (idx + 1) as usize;
                let s1 = if next_idx < eff_in_frames {
                    slice[next_idx * ch + c]
                } else {
                    slice[(eff_in_frames - 1) * ch + c]
                };
                let v = f64::from(s0) * (1.0 - frac) + f64::from(s1) * frac;
                out.push(v.clamp(-1.0, 1.0) as f32);
            }
            pos += step;
        }
        self.phase = pos - limit;
        if let Some(last) = slice.chunks_exact(ch).last() {
            self.prev_frame.copy_from_slice(last);
            self.has_prev = true;
        }
        let produced_frames = out.len() / ch;
        self.total_output_frames += produced_frames as u64;

        // Recompute post-block residual sync error for truthful diagnostics.
        if let Some(v_us) = video_pts_us {
            if v_us > 0 {
                let target_out = ((v_us as f64) * f64::from(self.output_rate) / 1_000_000.0)
                    + self.initial_offset_frames
                    + self.baseline_interleave_frames.unwrap_or(0.0);
                let residual_ms = (target_out - self.total_output_frames as f64) * 1000.0
                    / f64::from(self.output_rate);
                self.final_sync_error_ms = residual_ms;
            }
        }
        out
    }
}

struct ExtraAudioTrackState {
    name: String,
    language: [u8; 3],
    input_rate: u32,
    output_rate: u32,
    input_channels: usize,
    audio_channels: usize,
    coder: AudioCoder,
    resync: LiveAudioResync,
    last_input: Vec<f32>,
    input_frames: u64,
    output_frames: u64,
    samples_pushed: u64,
    samples_emitted: u64,
    sync_prepend_frames: usize,
    sync_drop_frames: usize,
}

enum MuxBackend {
    StandardMp4(
        Mp4Writer,
        Option<usize>,
        Option<AudioTrackSpec>,
        Vec<(Option<usize>, Option<AudioTrackSpec>)>,
    ),
    CrashSafeMp4 {
        recorder: crash_safe_mp4::Recorder,
        finalize_to_mp4: bool,
        has_audio: bool,
        extra_audio_track_indices: Vec<usize>,
    },
    Matroska(MatroskaWriter),
    QuickTime(QuickTimeWriter),
    MpegTs(MpegTsWriter),
    Flv(FlvWriter),
    Vc3Elementary(File),
}

/// Receives a new output path on rotation and None on a clean stop.
type SegmentObserver = Box<dyn FnMut(Option<&Path>) + Send + Sync>;

/// Incremental standalone FLAC on an already reserved output handle. Only the
/// 34-byte STREAMINFO payload is rewritten after the last block has been emitted.
pub(crate) struct FlacFile {
    file: File,
    encoder: FlacStreamEncoder,
}

fn flac_vorbis_comment_block(tags: &[String]) -> Vec<u8> {
    let mut body = Vec::new();
    // Playback-only metadata: empty vendor string (zero provenance).
    body.extend_from_slice(&0u32.to_le_bytes());
    body.extend_from_slice(&(tags.len() as u32).to_le_bytes());
    for tag in tags {
        body.extend_from_slice(&(tag.len() as u32).to_le_bytes());
        body.extend_from_slice(tag.as_bytes());
    }
    let len = body.len();
    let mut block = Vec::with_capacity(4 + len);
    // Last-metadata-block flag (0x80) | block type 4 (VORBIS_COMMENT)
    block.push(0x84);
    block.push(((len >> 16) & 0xFF) as u8);
    block.push(((len >> 8) & 0xFF) as u8);
    block.push((len & 0xFF) as u8);
    block.extend_from_slice(&body);
    block
}

impl FlacFile {
    pub(crate) fn new(
        file: File,
        sample_rate: u32,
        channels: usize,
        bits_per_sample: u16,
    ) -> std::io::Result<Self> {
        Self::new_with_channel_mask(file, sample_rate, channels, bits_per_sample, 0)
    }

    pub(crate) fn new_with_channel_mask(
        mut file: File,
        sample_rate: u32,
        channels: usize,
        bits_per_sample: u16,
        channel_mask: u32,
    ) -> std::io::Result<Self> {
        let encoder = FlacStreamEncoder::new(sample_rate, channels, bits_per_sample);
        if encoder.channels != channels || encoder.sample_rate != sample_rate
            || encoder.bits_per_sample != bits_per_sample
        {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "Invalid FLAC format."));
        }
        let mut header = encoder.mkv_codec_private();
        if channels > 2 && channel_mask != 0 {
            // Clear is_last on STREAMINFO (byte 4) because VORBIS_COMMENT follows.
            header[4] &= 0x7F;
            let tag = format!("WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x{channel_mask:08X}");
            header.extend_from_slice(&flac_vorbis_comment_block(&[tag]));
        }
        file.write_all(&header)?;
        Ok(Self { file, encoder })
    }

    pub(crate) fn write(&mut self, samples: &[f32]) -> std::io::Result<()> {
        let stride = self.encoder.block_size * self.encoder.channels;
        for block in samples.chunks(stride) {
            let remaining = ((1u64 << 31) - self.encoder.frame_number) * stride as u64;
            if (self.encoder.pending_pcm.len() + block.len()) as u64 > remaining {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "The recording exceeds FLAC's 31-bit fixed block frame number.",
                ));
            }
            for (frame, _) in self.encoder.push_f32(block) {
                self.file.write_all(&frame)?;
            }
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> std::io::Result<File> {
        if self.encoder.pending_pcm.len() % self.encoder.channels != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Incomplete FLAC channel group.",
            ));
        }
        if let Some((frame, _)) = self.encoder.flush() {
            self.file.write_all(&frame)?;
        }
        // Rewrite only the 34-byte STREAMINFO body (bytes 8..42) so any
        // trailing VORBIS_COMMENT block (e.g. multichannel mask) is preserved.
        self.file.seek(std::io::SeekFrom::Start(8))?;
        self.file.write_all(&self.encoder.streaminfo())?;
        Ok(self.file)
    }
}

#[derive(Default)]
struct CaptureClock {
    previous_ms: Option<u64>,
    elapsed_us: u64,
    submitted: u64,
    pending: Vec<u8>,
}

pub struct ContainerMediaSink {
    capture_clock: CaptureClock,
    segment_observer: Option<SegmentObserver>,
    segment_submitted_frames: u64,
    base_path: PathBuf,
    segment_index: u32,
    segment_frames: u64,
    video_write_time: std::time::Duration,
    segment_bytes: u64,
    options: ContainerEncodeOptions,
    video_coder: VideoCoder,
    audio_coder: Option<AudioCoder>,
    extra_audio: Vec<ExtraAudioTrackState>,
    /// The live speech-boost derivation of the primary audio, when this
    /// recording carries an extra speech-boost track.
    speech_boost_stream: Option<crate::speech_boost::SpeechBoostStream>,
    /// Which extra track carries the speech-boost derivation.
    speech_boost_extra_index: Option<usize>,
    topology: ComputeTopology,
    backend: Option<MuxBackend>,
    frame_index: u64,
    input_rate: u32,
    output_rate: u32,
    input_channels: usize,
    audio_channels: usize,
    sync_prepend_frames: usize,
    sync_drop_frames: usize,
    audio_resync: LiveAudioResync,
    last_input: Vec<f32>,
    input_frames: u64,
    output_frames: u64,
    primary_audio_frames_pushed: u64,
    audio_samples_emitted: u64,
    vfr_durations: Vec<u32>,
    vfr_total_us: u64,
    last_hevc_sample: Option<Vec<u8>>,
    last_bgra: Option<Vec<u8>>,
    force_keyframe_next: bool,
    multipass_staging: Option<MultipassStaging>,
    pass_stats: MultipassStats,
    pass_report: Option<TwoPassVbrReport>,
    /// The live chapter marker session of this recording, when one is attached.
    markers: Option<crate::live_chapter_markers::SharedMarkers>,
    /// Where the segment being written begins on the whole-recording timeline.
    segment_base_ms: u64,
    /// The picture time of the segment being written, so a finished segment can
    /// be given the chapters that fall inside it.
    segment_video_ms: u64,
    /// The file the segment being written lives in.
    segment_path: PathBuf,
    /// Cumulative chapter markers embedded across completed segments.
    chapters_written: usize,
}

pub(crate) fn reject_symlink_ancestors(path: &Path) -> R<()> {
    if let Some(parent) = path.parent() {
        for ancestor in parent.ancestors() {
            if ancestor.as_os_str().is_empty() {
                break;
            }
            if ancestor.components().count() == 1
                && matches!(ancestor.components().next(), Some(Component::Prefix(_)))
            {
                break;
            }
            match std::fs::symlink_metadata(ancestor) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(format!(
                            "The output {} must not traverse a symbolic link ({})",
                            path.display(),
                            ancestor.display()
                        ));
                    }
                    if !meta.file_type().is_dir() {
                        return Err(format!(
                            "The output parent {} is not a directory",
                            ancestor.display()
                        ));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    return Err(format!(
                        "Cannot inspect output ancestor {}: {e}",
                        ancestor.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_safe_new_output_path(path: &Path) -> R<()> {
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "The output {} must not contain parent directory traversal (..)",
            path.display()
        ));
    }
    if path.file_name().is_none() {
        return Err(format!("The output {} must name a file", path.display()));
    }
    reject_symlink_ancestors(path)?;
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(format!(
            "The output {} must not be a symbolic link",
            path.display()
        )),
        Ok(_) => Err(format!(
            "The output {} already exists; refusing to overwrite",
            path.display()
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("Cannot inspect output {}: {e}", path.display())),
    }
}

fn open_exclusive_new_file(path: &Path) -> R<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm"
            )
        ),
        target_os = "macos"
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
        opts.custom_flags(0o400000);
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        opts.custom_flags(0o100000);
        #[cfg(target_os = "macos")]
        opts.custom_flags(0x0100);
    }
    opts.open(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => format!(
            "The output {} already exists; refusing to overwrite",
            path.display()
        ),
        _ => format!("{}: {e}", path.display()),
    })
}

impl ContainerMediaSink {
    pub fn create(path: &Path, options: ContainerEncodeOptions) -> R<Self> {
        Self::create_inner(path, None, options, false)
    }

    pub fn create_with_file(path: &Path, file: File, options: ContainerEncodeOptions) -> R<Self> {
        Self::create_inner(path, Some(file), options, false)
    }

    pub fn create_audio_only(path: &Path, mut options: ContainerEncodeOptions) -> R<Self> {
        if options.audio_format.is_none() {
            return Err("Audio-only container requires an audio format".into());
        }
        if !matches!(
            options.container,
            RecordingContainer::Mp4
                | RecordingContainer::QuickTime
                | RecordingContainer::Matroska
        ) {
            return Err("Audio-only profile output requires MP4, MOV, or MKV".into());
        }
        options.width = 0;
        options.height = 0;
        options.two_pass = false;
        options.multipass = "single".to_owned();
        Self::create_inner(path, None, options, true)
    }

    fn create_inner(
        path: &Path,
        staged_file: Option<File>,
        options: ContainerEncodeOptions,
        audio_only: bool,
    ) -> R<Self> {
        if !audio_only {
            if matches!(options.video_codec, RecordingVideoCodec::Vc3Hd | RecordingVideoCodec::Vc3Hr) {
                let settings = vc3_settings_for(&options);
                settings.validate()?;
                if (settings.width as usize, settings.height as usize, settings.frame_rate)
                    != (options.width, options.height, options.fps)
                {
                    return Err("VC-3 picture geometry or timebase differs from the recording track".into());
                }
            } else if options.width < 16 || options.height < 16 || options.width % 2 != 0 || options.height % 2 != 0 {
                return Err("Video capture requires even dimensions of at least 16x16".into());
            }
            if options.fps.0 == 0 || options.fps.1 == 0 || options.video_bitrate_kbps == 0 {
                return Err("Invalid frame rate or video bitrate".into());
            }
            // Truthfully validate container/codec compatibility before opening any file.
            // Never silently rewrite an incompatible user-selected codec (e.g. H.264/HEVC/ProRes/FFV1 in WebM).
            options.video_codec.validate_for_container(options.container)?;
        }
        if options.video_codec.prores_profile().is_some()
            && !matches!(
                options.container,
                RecordingContainer::QuickTime | RecordingContainer::Matroska
            )
        {
            return Err(
                "ProRes 422 mezzanine encoding requires a QuickTime (.mov) or Matroska (.mkv) container"
                    .into(),
            );
        }
        let multipass_mode = options.multipass.trim().to_ascii_lowercase();
        if matches!(multipass_mode.as_str(), "quarter_res" | "full_res")
            && (options.container == RecordingContainer::WebM
                || !matches!(
                    options.video_codec,
                    RecordingVideoCodec::H264 | RecordingVideoCodec::H264Intra
                ))
        {
            return Err(
                "Two-pass encoding (quarter_res/full_res) is supported for H.264 encoders; intraframe ProRes/FFV1/HEVC and WebM use single-pass encoding"
                    .into(),
            );
        }
        if staged_file.is_none() {
            validate_safe_new_output_path(path)?;
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        reject_symlink_ancestors(path)?;

        let rounded_fps = if audio_only {
            1
        } else {
            ((u64::from(options.fps.0) + u64::from(options.fps.1) / 2)
                / u64::from(options.fps.1.max(1)))
            .max(1) as u32
        };

        let resolved_max_br = options.max_bitrate_kbps.or_else(|| {
            options
                .buffer_size_kbps
                .map(|buf| options.video_bitrate_kbps.max(buf))
        });
        let parsed_rc = match options.rate_control.trim().to_ascii_lowercase().as_str() {
            "cbr" => RateControlMode::Cbr,
            "cqp" => RateControlMode::Cqp {
                qp: options.qp_crf.clamp(0, 51),
            },
            "crf" => match options.crf_tenths {
                Some(t) if t % 10 != 0 => RateControlMode::CrfTenths {
                    crf_tenths: t.min(510),
                },
                Some(t) => RateControlMode::Crf {
                    crf: (t / 10).min(51) as u8,
                },
                None => RateControlMode::Crf {
                    crf: options.qp_crf.clamp(0, 51),
                },
            },
            "lossless" => RateControlMode::Lossless,
            "vbr_2pass" | "vbr2" | "vbr-2pass" | "2pass" | "two_pass" => RateControlMode::Vbr2Pass,
            _ => {
                if options.is_two_pass() {
                    RateControlMode::Vbr2Pass
                } else {
                    RateControlMode::Vbr
                }
            }
        };

        let mut pass2_h264_config = None;
        let video_coder = if audio_only {
            VideoCoder::AudioOnly
        } else {
            match options.video_codec {
            RecordingVideoCodec::Vp8 => {
                if options.container == RecordingContainer::WebM
                    && parsed_rc == RateControlMode::Lossless
                {
                    return Err(
                        "VP8 in WebM does not support lossless rate_control; choose H.264, HEVC, or uncompressed mezzanine output"
                            .into(),
                    );
                }
                let mut vp8 = Vp8Encoder::with_rate_control(
                    options.width,
                    options.height,
                    rounded_fps,
                    options.video_bitrate_kbps,
                    resolved_max_br,
                    parsed_rc,
                );
                vp8.set_frame_rate(options.fps.0, options.fps.1);
                VideoCoder::Vp8(vp8)
            }
            RecordingVideoCodec::H264 | RecordingVideoCodec::H264Intra | RecordingVideoCodec::AvcIntra => {
                let is_intra = options.video_codec.is_all_intra();
                let mut hcfg = H264EncoderConfig::new(
                    options.width,
                    options.height,
                    rounded_fps,
                    options.video_bitrate_kbps,
                );
                hcfg.max_bitrate_kbps = resolved_max_br;
                hcfg.vbv_buffer_size_kbps = options.buffer_size_kbps;
                let is_lossless = parsed_rc == RateControlMode::Lossless;
                hcfg.keyframe_interval = if is_intra || is_lossless {
                    1
                } else {
                    options.keyframe_interval_frames.max(1)
                };
                hcfg.b_frames = if is_intra || is_lossless { 0 } else { options.bframes };
                if is_lossless {
                    hcfg.profile_idc = Some(244);
                    hcfg.use_cabac = false;
                } else if is_intra {
                    hcfg.profile_idc = Some(100);
                    hcfg.use_cabac = true;
                } else if options.profile.eq_ignore_ascii_case("baseline") {
                    hcfg.profile_idc = Some(66);
                    hcfg.use_cabac = false;
                } else if options.profile.eq_ignore_ascii_case("main") {
                    hcfg.profile_idc = Some(77);
                    hcfg.use_cabac = true;
                } else {
                    hcfg.profile_idc = Some(100);
                    hcfg.use_cabac = true;
                }
                let two_pass_req = !is_intra && options.is_two_pass();
                hcfg.rate_control = match parsed_rc {
                    RateControlMode::Lossless => {
                        hcfg.qp_min = 0;
                        hcfg.use_cabac = false;
                        hcfg.keyframe_interval = 1;
                        RateControlMode::Lossless
                    }
                    RateControlMode::Cbr => {
                        hcfg.qp_max = 51;
                        RateControlMode::Cbr
                    }
                    RateControlMode::Cqp { qp } => RateControlMode::Cqp { qp },
                    RateControlMode::Crf { crf } => {
                        if hcfg.max_bitrate_kbps.is_some() {
                            hcfg.qp_max = 51;
                        }
                        RateControlMode::Crf { crf }
                    }
                    RateControlMode::CrfTenths { crf_tenths } => {
                        if hcfg.max_bitrate_kbps.is_some() {
                            hcfg.qp_max = 51;
                        }
                        RateControlMode::CrfTenths { crf_tenths }
                    }
                    _ if is_intra => {
                        hcfg.qp_min = 0;
                        RateControlMode::Cqp { qp: options.qp_crf.min(51) }
                    }
                    RateControlMode::Vbr2Pass => {
                        if hcfg.max_bitrate_kbps.is_some() {
                            hcfg.qp_max = 51;
                        }
                        if two_pass_req {
                            RateControlMode::Vbr2Pass
                        } else {
                            RateControlMode::Vbr
                        }
                    }
                    RateControlMode::Vbr => {
                        if hcfg.max_bitrate_kbps.is_some() {
                            hcfg.qp_max = 51;
                        }
                        if two_pass_req {
                            RateControlMode::Vbr2Pass
                        } else {
                            RateControlMode::Vbr
                        }
                    }
                };
                if matches!(
                    hcfg.rate_control,
                    RateControlMode::Cqp { .. } | RateControlMode::Crf { .. }
                ) {
                    hcfg.qp_min = 0;
                    hcfg.qp_max = 51;
                }
                match options.preset.to_ascii_lowercase().as_str() {
                    "ultrafast" | "low_latency" => {
                        hcfg.max_ref_frames = 1;
                    }
                    "quality" | "max_quality" => {
                        hcfg.max_ref_frames = 2;
                        if options.psycho_visual {
                            hcfg.texture_cleanup = TextureCleanup::Grain;
                            hcfg.enhancement_mode = EnhancementMode::Adaptive;
                        }
                    }
                    _ => {
                        if options.psycho_visual {
                            hcfg.texture_cleanup = TextureCleanup::Balanced;
                        }
                    }
                }
                let use_two_pass_h264 =
                    two_pass_req && hcfg.rate_control == RateControlMode::Vbr2Pass;
                hcfg.multipass = if !use_two_pass_h264 {
                    MultipassMode::Single
                } else {
                    hcfg.max_ref_frames = hcfg.max_ref_frames.max(2);
                    hcfg.enhancement_mode = EnhancementMode::Adaptive;
                    if options.is_quarter_res_pass1() {
                        MultipassMode::QuarterRes
                    } else {
                        MultipassMode::FullRes
                    }
                };
                if options.write_colr_nclx {
                    hcfg.color_primaries = Some(options.color_primaries.min(255) as u8);
                    hcfg.transfer_characteristics =
                        Some(options.transfer_characteristics.min(255) as u8);
                    hcfg.matrix_coefficients =
                        Some(options.matrix_coefficients.min(255) as u8);
                    hcfg.full_range = options.full_range;
                }
                hcfg.encoder_preference = match options.encoder_preference {
                    ContainerEncoderPreference::Software => H264Pref::ForceSoftware,
                    ContainerEncoderPreference::Auto | ContainerEncoderPreference::Hardware => {
                        H264Pref::PreferHardware
                    }
                };
                if use_two_pass_h264 {
                    pass2_h264_config = Some(hcfg.clone());
                    // Measure unconstrained source complexity before applying the
                    // output budget to pass two.
                    hcfg.max_bitrate_kbps = None;
                    hcfg.rate_control = RateControlMode::Vbr;
                }
                let standard_sdr_live_h264 = options.video_codec == RecordingVideoCodec::H264
                    && !is_intra
                    && !use_two_pass_h264
                    && options.bframes == 0
                    && resolved_max_br.is_none()
                    && options.buffer_size_kbps.is_none()
                    && !matches!(
                        parsed_rc,
                        RateControlMode::Lossless
                            | RateControlMode::Crf { .. }
                            | RateControlMode::CrfTenths { .. }
                            | RateControlMode::Cqp { .. }
                    )
                    && options.color_primaries == 1
                    && options.transfer_characteristics == 1
                    && options.matrix_coefficients == 1
                    && !options.full_range;
                let probe_hw_h264 = standard_sdr_live_h264
                    && crate::overrides::accelerators_enabled()
                    && match options.encoder_preference {
                        ContainerEncoderPreference::Software => false,
                        ContainerEncoderPreference::Hardware => true,
                        ContainerEncoderPreference::Auto => {
                            options.width >= 128 && options.height >= 128
                        }
                    };
                if probe_hw_h264 {
                    match ContainerPlatformH264Encoder::open(
                        options.width,
                        options.height,
                        rounded_fps,
                        options.video_bitrate_kbps,
                        hcfg.keyframe_interval.max(1),
                        true,
                    ) {
                        Ok(hw) => VideoCoder::PlatformH264(Box::new(hw)),
                        Err(_) => {
                            let mut h264 = RealH264Encoder::with_config(hcfg);
                            h264.set_frame_rate(options.fps.0, options.fps.1);
                            VideoCoder::H264(h264)
                        }
                    }
                } else {
                    let mut h264 = RealH264Encoder::with_config(hcfg);
                    h264.set_frame_rate(options.fps.0, options.fps.1);
                    VideoCoder::H264(h264)
                }
            }
            RecordingVideoCodec::Hevc => {
                let color = disc_library::time_remap::ColorMetadata {
                    primaries: options.color_primaries,
                    transfer_characteristics: options.transfer_characteristics,
                    matrix_coefficients: options.matrix_coefficients,
                    full_range: options.full_range,
                };
                let hevc_rc = match parsed_rc {
                    RateControlMode::Cbr => {
                        disc_library::media_pipeline::h264::RateControlMode::Cbr
                    }
                    RateControlMode::Vbr | RateControlMode::Vbr2Pass => {
                        disc_library::media_pipeline::h264::RateControlMode::Vbr
                    }
                    RateControlMode::Cqp { qp } => {
                        disc_library::media_pipeline::h264::RateControlMode::Cqp { qp }
                    }
                    RateControlMode::Crf { crf } => {
                        disc_library::media_pipeline::h264::RateControlMode::Crf { crf }
                    }
                    RateControlMode::CrfTenths { crf_tenths } => {
                        disc_library::media_pipeline::h264::RateControlMode::CrfTenths {
                            crf_tenths,
                        }
                    }
                    RateControlMode::Lossless => {
                        disc_library::media_pipeline::h264::RateControlMode::Lossless
                    }
                };
                let hevc_enc =
                    disc_library::media_pipeline::hevc::HevcPrecisionIntraEncoder::with_rate_control(
                        options.width,
                        options.height,
                        options.fps,
                        8,
                        disc_library::time_remap::ChromaSubsampling::Yuv420,
                        color,
                        options.video_bitrate_kbps,
                        resolved_max_br,
                        hevc_rc,
                    )?;
                VideoCoder::Hevc(hevc_enc)
            }
            RecordingVideoCodec::Av1 => {
                // A fast live preset can use the OS encoder. The intra path also
                // handles hosts without hardware and bit-exact recording requests.
                let platform = if crate::overrides::accelerators_enabled()
                    && options.encoder_preference != ContainerEncoderPreference::Software
                    && matches!(options.preset.as_str(), "low_latency" | "ultrafast")
                    && !options.rate_control.eq_ignore_ascii_case("lossless")
                    && options.container != RecordingContainer::MpegTs
                {
                    ContainerAv1Encoder::open(
                        options.width, options.height, rounded_fps,
                        options.video_bitrate_kbps, options.keyframe_interval_frames.max(1),
                    ).ok()
                } else {
                    None
                };
                match platform {
                    Some(encoder) => VideoCoder::PlatformAv1(Box::new(encoder)),
                    None => VideoCoder::Av1(Av1IntraEncoder::new(&options)?),
                }
            }
            RecordingVideoCodec::ProResProxy
            | RecordingVideoCodec::ProResLt
            | RecordingVideoCodec::ProRes422
            | RecordingVideoCodec::ProRes422Hq => {
                if matches!(options.container, RecordingContainer::MpegTs | RecordingContainer::Flv) {
                    return Err(format!("ProRes cannot be muxed into {}", options.container.label()));
                }
                let interlace_mode = match options.field_order.to_ascii_lowercase().as_str() {
                    "tff" | "top_first" | "interlaced_tff" => 1,
                    "bff" | "bottom_first" | "interlaced_bff" => 2,
                    _ => 0,
                };
                if interlace_mode == 0 {
                    let profile = options.video_codec.prores_profile().ok_or("Missing ProRes profile")?;
                    VideoCoder::ProRes422(Box::new(ProRes422Encoder::new(
                        options.width, options.height, options.fps, profile,
                        options.color_primaries.min(255) as u8,
                        options.transfer_characteristics.min(255) as u8,
                        options.matrix_coefficients.min(255) as u8,
                    )))
                } else {
                    let profile = match options.video_codec {
                        RecordingVideoCodec::ProResProxy => ProResProfile::Proxy,
                        RecordingVideoCodec::ProResLt => ProResProfile::Lt,
                        RecordingVideoCodec::ProRes422 => ProResProfile::Standard,
                        _ => ProResProfile::Hq,
                    };
                    let color = ProResColorInfo {
                        primaries: options.color_primaries.min(255) as u8,
                        transfer: options.transfer_characteristics.min(255) as u8,
                        matrix: options.matrix_coefficients.min(255) as u8,
                        interlace_mode,
                    };
                    VideoCoder::ProRes(
                        ProResEncoder::new(options.width, options.height, profile)
                            .with_color(color),
                    )
                }
            }
            RecordingVideoCodec::Vc3Hd | RecordingVideoCodec::Vc3Hr => {
                VideoCoder::Vc3Mezzanine(Vc3MezzanineEncoder::new(
                    options.width,
                    options.height,
                    &vc3_settings_for(&options),
                )?)
            }
            RecordingVideoCodec::DnxHrHq => VideoCoder::Vc3(
                crate::media_pipeline::vc3::Encoder::new(options.width, options.height)?,
            ),
            RecordingVideoCodec::ProRes4444 | RecordingVideoCodec::ProRes4444Xq => {
                if matches!(
                    options.container,
                    RecordingContainer::MpegTs | RecordingContainer::Flv
                ) {
                    return Err(format!(
                        "ProRes cannot be muxed into {} (use MOV, MP4, or MKV)",
                        options.container.label()
                    ));
                }
                let profile = match options.video_codec {
                    RecordingVideoCodec::ProRes4444 => {
                        disc_library::mezzanine_codecs::ProResProfile::Yuv4444
                    }
                    _ => disc_library::mezzanine_codecs::ProResProfile::Yuv4444Xq,
                };
                VideoCoder::ProRes4444 {
                    profile,
                    last_sample: None,
                }
            }
            RecordingVideoCodec::Dnx(profile) => {
                if matches!(
                    options.container,
                    RecordingContainer::MpegTs | RecordingContainer::Flv
                ) {
                    return Err(format!(
                        "DNxHR/DNxHD cannot be muxed into {} (use MOV, MP4, or MKV)",
                        options.container.label()
                    ));
                }
                VideoCoder::Dnx {
                    profile,
                    last_sample: None,
                }
            }
            RecordingVideoCodec::Ffv1 if matches!(options.container, RecordingContainer::QuickTime | RecordingContainer::Matroska) => {
                VideoCoder::Ffv1Intra(Box::new(Ffv1IntraEncoder::new(options.width, options.height)))
            }
            RecordingVideoCodec::Ffv1 => {
                VideoCoder::Ffv1(Ffv1Encoder::new(options.width, options.height))
            }
            RecordingVideoCodec::Mjpeg => VideoCoder::Mjpeg(MjpegIntraEncoder::new(
                options.width,
                options.height,
                options.qp_crf,
            )),
        }
        };

        // Effective audio codec compatibility per container:
        // MPEG-TS carries AAC or AC-3; FLV carries AAC or 16-bit PCM;
        // StandardMp4 carries AAC or AC-3, while PCM/FLAC in MP4 route through
        // the ISO BMFF writer supporting uncompressed PCM (arbitrary channels).
        let (input_rate, input_channels) = options.audio_format.unwrap_or((0, 0));
        let desired_channels = options.target_audio_channels.unwrap_or(input_channels);
        let aac_channel_supported = |c: usize| matches!(c, 1 | 2 | 3 | 4 | 5 | 6 | 8);
        let any_aac_unsupported_ch = (desired_channels > 0 && !aac_channel_supported(desired_channels))
            || options
                .extra_audio_tracks
                .iter()
                .any(|e| e.channels > 0 && !aac_channel_supported(e.channels));
        let effective_audio_codec = match (options.container, options.audio_codec) {
            (RecordingContainer::MpegTs, RecordingAudioCodec::Pcm | RecordingAudioCodec::Flac) => {
                RecordingAudioCodec::Aac
            }
            (RecordingContainer::Flv, RecordingAudioCodec::Flac | RecordingAudioCodec::Ac3) => {
                RecordingAudioCodec::Aac
            }
            (
                RecordingContainer::HybridMp4 | RecordingContainer::FragmentedMp4,
                RecordingAudioCodec::Pcm,
            ) => RecordingAudioCodec::Aac,
            (RecordingContainer::Mp4, RecordingAudioCodec::Aac) if any_aac_unsupported_ch => {
                RecordingAudioCodec::Pcm
            }
            (_, chosen) => chosen,
        };

        let audio_channels = if input_channels == 0 {
            0
        } else if options.container == RecordingContainer::WebM {
            desired_channels.clamp(1, 8)
        } else {
            match effective_audio_codec {
                RecordingAudioCodec::Ac3 => desired_channels.clamp(1, 6),
                RecordingAudioCodec::Aac => {
                    if aac_channel_supported(desired_channels) {
                        desired_channels
                    } else {
                        desired_channels.clamp(1, 8)
                    }
                }
                RecordingAudioCodec::Flac => desired_channels.clamp(1, 8),
                RecordingAudioCodec::Pcm => {
                    if options.container == RecordingContainer::Flv {
                        desired_channels.clamp(1, 2)
                    } else {
                        u16::try_from(desired_channels.max(1))
                            .map_err(|_| "PCM channel count exceeds the container field")? as usize
                    }
                }
            }
        };
        let requested_rate = options.target_sample_rate_hz.unwrap_or(input_rate);
        let output_rate = if options.audio_format.is_some() {
            if options.container == RecordingContainer::WebM {
                if requested_rate >= 8_000 && requested_rate <= 192_000 {
                    requested_rate
                } else {
                    48_000
                }
            } else if effective_audio_codec == RecordingAudioCodec::Pcm && requested_rate > 0 {
                requested_rate
            } else if effective_audio_codec == RecordingAudioCodec::Ac3 {
                ac3::resolve_sample_rate(requested_rate)
            } else if effective_audio_codec == RecordingAudioCodec::Pcm {
                requested_rate.max(1)
            } else if matches!(
                requested_rate,
                8_000 | 16_000 | 22_050 | 24_000 | 32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
            ) {
                requested_rate
            } else {
                48_000
            }
        } else {
            0
        };
        let (sync_prepend_frames, sync_drop_frames) = if output_rate > 0 && options.audio_sync_offset_ms > 0 {
            (
                ((options.audio_sync_offset_ms as u64 * u64::from(output_rate)) / 1_000) as usize,
                0,
            )
        } else if input_rate > 0 && options.audio_sync_offset_ms < 0 {
            (
                0,
                ((options.audio_sync_offset_ms.unsigned_abs() * u64::from(input_rate)) / 1_000)
                    as usize,
            )
        } else {
            (0, 0)
        };

        let audio_coder = if options.audio_format.is_some() && audio_channels > 0 {
            if options.container == RecordingContainer::WebM {
                Some(AudioCoder::Vorbis(VorbisStreamEncoder::new(
                    output_rate,
                    audio_channels,
                    options.audio_bitrate_kbps.max(1),
                )))
            } else {
                Some(match effective_audio_codec {
                    RecordingAudioCodec::Aac => {
                        let enc = AacEncoder::new(
                            output_rate,
                            audio_channels as u16,
                            options.audio_bitrate_kbps.max(1),
                        );
                        let asc = enc.audio_specific_config();
                        AudioCoder::Aac {
                            stream: AacPcmStream::new(enc),
                            asc,
                            bitrate_bps: options.audio_bitrate_kbps.max(1).saturating_mul(1_000),
                        }
                    }
                    RecordingAudioCodec::Pcm => AudioCoder::Pcm {
                        bits_per_sample: if options.container == RecordingContainer::Flv {
                            16
                        } else if options.audio_bit_depth >= 24 {
                            24
                        } else {
                            16
                        },
                        pending: Vec::new(),
                        block_frames: 1024,
                    },
                    RecordingAudioCodec::Flac => {
                        AudioCoder::Flac(FlacStreamEncoder::new(
                            output_rate,
                            audio_channels.clamp(1, 8),
                            options.audio_bit_depth,
                        ))
                    }
                    RecordingAudioCodec::Ac3 => AudioCoder::Ac3(ac3::Ac3StreamEncoder::new(
                        output_rate,
                        audio_channels,
                        options.audio_bitrate_kbps,
                    )?),
                })
            }
        } else {
            None
        };

        // Validate speech-boost settings against the exact live output sample
        // rate before creating any backend file so live recording reports
        // invalid or Nyquist-violating settings identically to offline export.
        if let Some(settings) = options.speech_boost.as_ref() {
            crate::speech_boost::validate_structure(settings)?;
            if output_rate > 0 {
                crate::speech_boost::validate(settings, output_rate)?;
            }
        }

        // The speech-boost track is derived from the primary audio rather than
        // captured, so it joins the extra tracks with the primary's own geometry
        // and is fed from the primary's own samples.
        let mut extra_track_configs = options.extra_audio_tracks.clone();
        let speech_boost_enabled = options.speech_boost.as_ref().is_some_and(|settings| {
            settings.enabled
                && output_rate > 0
                && (options.container != RecordingContainer::Flv || options.speech_boost_explicit)
        });
        if speech_boost_enabled {
            if let Some(settings) = options.speech_boost.as_ref() {
                extra_track_configs.push(ExtraAudioTrackConfig {
                    name: settings.name.clone(),
                    language: settings.language,
                    sample_rate: output_rate,
                    channels: audio_channels.max(1),
                    source: AudioTrackSource::Derived,
                });
            }
        }

        let valid_extra_count = extra_track_configs
            .iter()
            .filter(|extra| extra.channels > 0 && extra.sample_rate > 0)
            .count();
        if options.container == RecordingContainer::Flv && valid_extra_count > 255 {
            return Err("FLV multitrack audio supports at most 255 extra audio tracks".into());
        }

        let mut speech_boost_extra_index = None;
        let mut extra_audio = Vec::with_capacity(valid_extra_count);
        for (cfg_idx, extra) in extra_track_configs.iter().enumerate() {
            if extra.channels == 0 || extra.sample_rate == 0 {
                continue;
            }
            let ex_channels = if options.container == RecordingContainer::WebM {
                extra.channels.clamp(1, 8)
            } else if options.container == RecordingContainer::Flv {
                if aac_channel_supported(extra.channels) {
                    extra.channels
                } else {
                    extra.channels.clamp(1, 8)
                }
            } else {
                match effective_audio_codec {
                    RecordingAudioCodec::Ac3 => extra.channels.clamp(1, 6),
                    RecordingAudioCodec::Aac => {
                        if aac_channel_supported(extra.channels) {
                            extra.channels
                        } else {
                            extra.channels.clamp(1, 8)
                        }
                    }
                    RecordingAudioCodec::Flac => extra.channels.clamp(1, 8),
                    RecordingAudioCodec::Pcm => u16::try_from(extra.channels)
                        .map_err(|_| "PCM track channel count exceeds the container field")? as usize,
                }
            };
            let ex_rate = if options.container == RecordingContainer::WebM {
                if (8_000..=192_000).contains(&extra.sample_rate) {
                    extra.sample_rate
                } else {
                    48_000
                }
            } else if options.container == RecordingContainer::Flv {
                if matches!(
                    extra.sample_rate,
                    8_000 | 16_000 | 22_050 | 24_000 | 32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
                ) {
                    extra.sample_rate
                } else {
                    48_000
                }
            } else if effective_audio_codec == RecordingAudioCodec::Pcm {
                extra.sample_rate
            } else if effective_audio_codec == RecordingAudioCodec::Ac3 {
                ac3::resolve_sample_rate(extra.sample_rate)
            } else if matches!(
                extra.sample_rate,
                8_000 | 16_000 | 22_050 | 24_000 | 32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
            ) {
                extra.sample_rate
            } else {
                48_000
            };
            let coder = if options.container == RecordingContainer::WebM {
                AudioCoder::Vorbis(VorbisStreamEncoder::new(
                    ex_rate,
                    ex_channels,
                    options.audio_bitrate_kbps.max(1),
                ))
            } else if options.container == RecordingContainer::Flv {
                let enc = AacEncoder::new(
                    ex_rate,
                    ex_channels as u16,
                    options.audio_bitrate_kbps.max(1),
                );
                let asc = enc.audio_specific_config();
                AudioCoder::Aac {
                    stream: AacPcmStream::new(enc),
                    asc,
                    bitrate_bps: options.audio_bitrate_kbps.max(1).saturating_mul(1_000),
                }
            } else {
                match effective_audio_codec {
                    RecordingAudioCodec::Aac => {
                        let enc = AacEncoder::new(
                            ex_rate,
                            ex_channels as u16,
                            options.audio_bitrate_kbps.max(1),
                        );
                        let asc = enc.audio_specific_config();
                        AudioCoder::Aac {
                            stream: AacPcmStream::new(enc),
                            asc,
                            bitrate_bps: options.audio_bitrate_kbps.max(1).saturating_mul(1_000),
                        }
                    }
                    RecordingAudioCodec::Pcm => AudioCoder::Pcm {
                        bits_per_sample: if options.audio_bit_depth >= 24 { 24 } else { 16 },
                        pending: Vec::new(),
                        block_frames: 1024,
                    },
                    RecordingAudioCodec::Flac => AudioCoder::Flac(FlacStreamEncoder::new(
                        ex_rate,
                        ex_channels.clamp(1, 8),
                        options.audio_bit_depth,
                    )),
                    RecordingAudioCodec::Ac3 => AudioCoder::Ac3(ac3::Ac3StreamEncoder::new(
                        ex_rate,
                        ex_channels,
                        options.audio_bitrate_kbps,
                    )?),
                }
            };
            if speech_boost_enabled && cfg_idx + 1 == extra_track_configs.len() {
                speech_boost_extra_index = Some(extra_audio.len());
            }
            extra_audio.push(ExtraAudioTrackState {
                name: if extra.name.trim().is_empty() {
                    format!("Sound {}", extra_audio.len() + 2)
                } else {
                    extra.name.clone()
                },
                language: extra.language,
                input_rate: extra.sample_rate,
                output_rate: ex_rate,
                input_channels: extra.channels,
                audio_channels: ex_channels,
                coder,
                resync: LiveAudioResync::new(extra.sample_rate, ex_rate, ex_channels, 0),
                last_input: Vec::new(),
                input_frames: 0,
                output_frames: 0,
                samples_pushed: 0,
                samples_emitted: 0,
                sync_prepend_frames: ((options.audio_sync_offset_ms.max(0) as u64
                    * u64::from(ex_rate)) / 1_000) as usize,
                sync_drop_frames: ((options.audio_sync_offset_ms.min(0).unsigned_abs()
                    * u64::from(extra.sample_rate)) / 1_000) as usize,
            });
        }
        if speech_boost_enabled && speech_boost_extra_index.is_none() {
            return Err("Enabled speech boost track could not be configured for this recording".into());
        }

        let speech_boost_stream = match (speech_boost_extra_index, options.speech_boost.as_ref()) {
            (Some(_), Some(settings)) if settings.enabled => Some(
                crate::speech_boost::SpeechBoostStream::new(
                    settings,
                    output_rate,
                    audio_channels.max(1),
                )?,
            ),
            _ => None,
        };

        let backend = if let Some(file) = staged_file {
            Self::open_backend_with_file(
                path,
                file,
                &options,
                rounded_fps,
                &video_coder,
                audio_coder.as_ref(),
                &extra_audio,
                output_rate,
                audio_channels,
            )?
        } else {
            Self::open_backend(
                path,
                &options,
                rounded_fps,
                &video_coder,
                audio_coder.as_ref(),
                &extra_audio,
                output_rate,
                audio_channels,
            )?
        };

        let shared_mem = crate::memory_budget::shared_system_policy();
        let mem_policy = match shared_mem.mode {
            crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
            crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
            crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        };
        let accelerators_enabled = crate::overrides::accelerators_enabled();
        let ceiling_override = if mem_policy == MemoryPolicy::Yolo {
            None
        } else {
            Some(shared_mem.system_ceiling())
        };
        let topology = ComputeTopology::discover_with_memory(
            shared_mem.capacity.system_total,
            ceiling_override,
            mem_policy,
            accelerators_enabled,
        );

        let multipass_staging = pass2_h264_config.map(|cfg| {
            let ram_budget = if mem_policy == MemoryPolicy::Yolo {
                None
            } else {
                let requested = options.memory_budget_mb.saturating_mul(1 << 20);
                let available = shared_mem.system_ceiling();
                Some(if requested == 0 { available / 8 } else { requested.min(available) })
            };
            let mode = match cfg.multipass {
                MultipassMode::QuarterRes => "quarter_res",
                _ if options.multipass.eq_ignore_ascii_case("full_res") => "full_res",
                _ => "vbr_2pass",
            };
            MultipassStaging::new(cfg, ram_budget, mode.to_owned(), path)
        });
        let audio_resync = LiveAudioResync::new(
            input_rate.max(1),
            output_rate.max(1),
            audio_channels.max(1),
            options.audio_sync_offset_ms,
        );
        Ok(Self {
            segment_observer: None,
            segment_submitted_frames: 0,
            base_path: path.to_path_buf(),
            segment_index: 1,
            segment_frames: 0,
            video_write_time: std::time::Duration::ZERO,
            segment_bytes: 0,
            capture_clock: CaptureClock::default(),
            options,
            video_coder,
            audio_coder,
            extra_audio,
            speech_boost_stream,
            speech_boost_extra_index,
            topology,
            backend: Some(backend),
            frame_index: 0,
            input_rate,
            output_rate,
            input_channels,
            audio_channels,
            sync_prepend_frames,
            sync_drop_frames,
            audio_resync,
            last_input: Vec::new(),
            input_frames: 0,
            output_frames: 0,
            primary_audio_frames_pushed: 0,
            audio_samples_emitted: 0,
            vfr_durations: Vec::new(),
            vfr_total_us: 0,
            last_hevc_sample: None,
            last_bgra: None,
            force_keyframe_next: false,
            multipass_staging,
            pass_stats: MultipassStats::default(),
            pass_report: None,
            markers: None,
            segment_base_ms: 0,
            segment_video_ms: 0,
            segment_path: path.to_path_buf(),
            chapters_written: 0,
        })
    }

    /// Require the next encoded video picture to be a keyframe.
    ///
    /// A resume after a pause calls this so the decoder can seek to the
    /// resumed span and the resumed pictures never reference dropped ones.
    pub fn request_keyframe(&mut self) {
        self.force_keyframe_next = true;
    }

    /// Supply a per-frame QP override for multi-pass VBR encoding.
    pub fn set_next_qp_override(&mut self, qp: Option<u8>) {
        match &mut self.video_coder {
            VideoCoder::H264(enc) => enc.set_next_qp_override(qp),
            VideoCoder::Hevc(enc) => enc.set_next_qp_override(qp),
            VideoCoder::Vp8(enc) => enc.set_next_qp_override(qp),
            VideoCoder::AudioOnly
            | VideoCoder::ProRes(_)
            | VideoCoder::ProRes422(_)
            | VideoCoder::Vc3(_)
            | VideoCoder::ProRes4444 { .. }
            | VideoCoder::Dnx { .. }
            | VideoCoder::Vc3Mezzanine(_)
            | VideoCoder::Ffv1(_)
            | VideoCoder::Ffv1Intra(_)
            | VideoCoder::Mjpeg(_)
            | VideoCoder::Av1(_)
            | VideoCoder::PlatformAv1(_)
            | VideoCoder::PlatformH264(_) => {}
        }
    }

    /// Return `(average_kbps, peak_window_kbps)` observed by the active H.264 rate controller.
    pub fn h264_bitrate_stats(&self) -> Option<(u32, u32)> {
        if let VideoCoder::H264(enc) = &self.video_coder {
            let rc = enc.rate_controller();
            Some((rc.average_bitrate_kbps(), rc.peak_window_bitrate_kbps()))
        } else {
            None
        }
    }

    /// Number of secondary audio tracks accepted and carried by this container.
    pub fn extra_audio_tracks_carried(&self) -> usize {
        self.extra_audio.len()
    }

    /// Number of caller-fed secondary audio tracks carried by this container,
    /// excluding tracks derived internally from the primary audio (such as the
    /// speech-boost track).
    pub fn external_extra_audio_tracks_carried(&self) -> usize {
        self.extra_audio
            .len()
            .saturating_sub(usize::from(self.speech_boost_extra_index.is_some()))
    }

    /// Number of subtitle tracks carried by this container.
    pub fn subtitles_carried(&self) -> usize {
        match self.options.container {
            RecordingContainer::Mp4
            | RecordingContainer::QuickTime
            | RecordingContainer::Matroska => self
                .options
                .subtitles
                .iter()
                .filter(|s| !s.cues.is_empty())
                .count(),
            _ => 0,
        }
    }

    /// Number of chapter markers carried by this container.
    pub fn chapters_carried(&self) -> usize {
        match self.options.container {
            RecordingContainer::Mp4 | RecordingContainer::QuickTime => self
                .options
                .chapters
                .iter()
                .filter(|m| m.kind == MarkerKind::Chapter)
                .take(255)
                .count(),
            RecordingContainer::Matroska | RecordingContainer::WebM => self
                .options
                .chapters
                .iter()
                .filter(|m| m.kind == MarkerKind::Chapter)
                .count(),
            _ => 0,
        }
    }

    /// Active compute topology discovered for this sink.
    pub fn topology(&self) -> &ComputeTopology {
        &self.topology
    }

    /// Total encoded media payload bytes written to the current segment so far.
    pub fn segment_bytes_written(&self) -> u64 {
        self.segment_bytes
    }

    /// Configured hardware/software encoder preference carried by this sink.
    pub fn encoder_preference(&self) -> ContainerEncoderPreference {
        self.options.encoder_preference
    }

    /// Resolved H.264 encoder preference for the active H.264 coder.
    pub fn h264_encoder_preference(&self) -> Option<H264Pref> {
        match &self.video_coder {
            VideoCoder::H264(enc) => Some(enc.config.encoder_preference),
            VideoCoder::PlatformH264(_) => Some(H264Pref::PreferHardware),
            _ => None,
        }
    }

    /// Configured consecutive B-frame count carried by this sink's encode options.
    pub fn configured_bframes(&self) -> u8 {
        self.options.bframes
    }

    /// Resolved B-frame count configured on the active software H.264 encoder.
    pub fn h264_bframes(&self) -> Option<u8> {
        match &self.video_coder {
            VideoCoder::H264(enc) => Some(enc.config.b_frames),
            _ => None,
        }
    }

    /// True when a platform hardware video encoder is actively encoding frames.
    pub fn video_encoder_is_hardware(&self) -> bool {
        match &self.video_coder {
            VideoCoder::PlatformH264(enc) => enc.is_hardware(),
            VideoCoder::PlatformAv1(_) => true,
            _ => false,
        }
    }

    /// Truthful human-readable label for the active video encoder backend.
    pub fn video_encoder_label(&self) -> String {
        match &self.video_coder {
            VideoCoder::AudioOnly => "Audio only".into(),
            VideoCoder::PlatformH264(enc) => format!("Hardware H.264 ({})", enc.backend_name()),
            VideoCoder::H264(_) => "Software H.264 (CPU)".into(),
            VideoCoder::Hevc(_) => "Software HEVC (CPU)".into(),
            VideoCoder::PlatformAv1(_) => "Hardware AV1".into(),
            VideoCoder::Av1(_) => "Software AV1 (CPU)".into(),
            VideoCoder::ProRes422(_) | VideoCoder::ProRes(_) | VideoCoder::ProRes4444 { .. } => {
                "ProRes".into()
            }
            VideoCoder::Vc3(_) => "DNxHR HQ (VC-3)".into(),
            VideoCoder::Dnx { .. } => "DNx".into(),
            VideoCoder::Vc3Mezzanine(_) => "VC-3".into(),
            VideoCoder::Ffv1Intra(_) | VideoCoder::Ffv1(_) => "FFV1".into(),
            VideoCoder::Mjpeg(_) => "MJPEG".into(),
            VideoCoder::Vp8(_) => "VP8".into(),
        }
    }

    pub fn multipass_stats(&self) -> Option<MultipassStats> {
        match &self.video_coder {
            VideoCoder::H264(_) if self.pass_stats.pass2_frames > 0 => Some(self.pass_stats.clone()),
            VideoCoder::H264(enc) => Some(enc.multipass_stats().clone()),
            _ => None,
        }
    }

    fn execute_two_pass(&mut self) -> R<()> {
        if let Some(tp) = self.multipass_staging.take() {
            self.pass_report = Some(self.execute_two_pass_pass2(tp, None)?);
        }
        Ok(())
    }


    /// Drain any pipelined frames from platform hardware/OS video encoders.
    fn flush_av1_encoder(&mut self) -> R<()> {
        let fallback_dur = self.options.fps.1.max(1);
        let (flushed, cfg_tag) = match &mut self.video_coder {
            VideoCoder::PlatformAv1(enc) => (enc.flush(fallback_dur)?, *b"av1C"),
            VideoCoder::PlatformH264(enc) => (enc.flush(fallback_dur)?, *b"avcC"),
            _ => return Ok(()),
        };
        for (sample_bytes, keyframe, updated_cfg, pts_us, dur_ticks) in flushed {
            if let Some(cfg) = updated_cfg {
                if let Some(MuxBackend::QuickTime(qt)) = self.backend.as_mut() {
                    qt.update_video_config(&cfg_tag, &cfg);
                }
            }
            self.write_video_sample_to_backend(&sample_bytes, keyframe, pts_us, dur_ticks)?;
        }
        Ok(())
    }

    pub(crate) fn observe_segments(&mut self, observer: SegmentObserver) {
        self.segment_observer = Some(observer);
    }

    /// Attach the live chapter marker session of this recording: the session
    /// becomes the one this process serves live actions for, and the segment
    /// being written is recorded as the first of the recording.
    pub fn attach_markers(&mut self, session: crate::live_chapter_markers::SharedMarkers) -> R<()> {
        if self.markers.is_some() {
            return Ok(());
        }
        let base_ms = self.segment_base_ms;
        let path = self.segment_path.clone();
        {
            let mut held = session.lock().map_err(|_| "The marker session is busy".to_string())?;
            held.set_split_supported(true);
            held.begin_segment(path, base_ms);
        }
        crate::live_chapter_markers::register(session.clone());
        self.markers = Some(session);
        Ok(())
    }

    /// Whether the control surface asked for a split on the next picture.
    fn split_requested(&self) -> bool {
        match &self.markers {
            Some(session) => session
                .lock()
                .map(|held| held.take_split())
                .unwrap_or(false),
            None => false,
        }
    }

    /// Write the chapters that fall inside the segment that just closed into
    /// its own file, when the recording is set to embed them. The count
    /// written is what the journal records as final.
    ///
    /// `end_ms` is snapshotted before file I/O begins so that rotating to the
    /// next segment at `base_ms = end_ms` loses no markers dropped during disk
    /// I/O.
    fn embed_segment_chapters(
        &mut self,
        base_ms: u64,
        end_ms: u64,
        inclusive_end: bool,
    ) -> R<usize> {
        let Some(session) = &self.markers else {
            return Ok(0);
        };
        let path = self.segment_path.clone();
        let chapters = {
            let held = session.lock().map_err(|_| "The marker session is busy".to_string())?;
            if !held.settings().embed_on_stop {
                return Ok(0);
            }
            held.chapters_for_range(base_ms, end_ms, inclusive_end)?
        };
        if chapters.is_empty() {
            return Ok(0);
        }
        if !crate::live_chapter_markers::container_of(&path)?.carries_chapters() {
            return Ok(0);
        }
        crate::live_chapter_markers::embed_in_place(&path, &chapters)
    }

    /// Snapshot the active marker session clock (or frame position when no
    /// session is attached), clamped to at least `floor_ms`.
    fn marker_clock_ms(&self, floor_ms: u64) -> u64 {
        match &self.markers {
            Some(session) => session
                .lock()
                .map(|held| held.now_ms().max(floor_ms))
                .unwrap_or_else(|_| self.segment_video_ms.max(floor_ms)),
            None => self.segment_video_ms.max(floor_ms),
        }
    }

    /// Stop serving live marker actions for this sink without finalizing its
    /// journal (used on zero-frame aborts or error paths).
    pub fn abort_marker_session(&mut self) {
        if let Some(session) = self.markers.take() {
            if let Ok(mut held) = session.lock() {
                held.mark_stopped();
            }
            crate::live_chapter_markers::clear_if_same(&session);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn open_backend(
        path: &Path,
        options: &ContainerEncodeOptions,
        rounded_fps: u32,
        video_coder: &VideoCoder,
        audio_coder: Option<&AudioCoder>,
        extra_audio: &[ExtraAudioTrackState],
        output_rate: u32,
        audio_channels: usize,
    ) -> R<MuxBackend> {
        validate_safe_new_output_path(path)?;
        let file = open_exclusive_new_file(path)?;
        let result = Self::open_backend_with_file(
            path,
            file,
            options,
            rounded_fps,
            video_coder,
            audio_coder,
            extra_audio,
            output_rate,
            audio_channels,
        );
        if result.is_err() {
            let _ = std::fs::remove_file(path);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn open_backend_with_file(
        path: &Path,
        file: File,
        options: &ContainerEncodeOptions,
        rounded_fps: u32,
        video_coder: &VideoCoder,
        audio_coder: Option<&AudioCoder>,
        extra_audio: &[ExtraAudioTrackState],
        output_rate: u32,
        audio_channels: usize,
    ) -> R<MuxBackend> {
        let (v_fourcc, v_config) = match video_coder {
            VideoCoder::AudioOnly => (*b"\0\0\0\0", Vec::new()),
            VideoCoder::H264(enc) => (*b"avc1", enc.avcc_record()),
            VideoCoder::PlatformH264(enc) => (*b"avc1", enc.avcc_record()),
            VideoCoder::Hevc(enc) => (*b"hvc1", enc.hvcc()),
            VideoCoder::PlatformAv1(enc) => (*b"av01", enc.av1c.clone()),
            VideoCoder::ProRes422(enc) => (enc.fourcc(), Vec::new()),
            VideoCoder::Ffv1Intra(enc) => (*b"FFV1", enc.config_record().to_vec()),
            VideoCoder::Av1(enc) => (*b"av01", enc.av1c.clone()),
            VideoCoder::ProRes(enc) => (enc.fourcc(), Vec::new()),
            VideoCoder::Vc3(_) => (*b"AVdh", Vec::new()),
            VideoCoder::ProRes4444 { profile, .. } => (profile.fourcc(), Vec::new()),
            VideoCoder::Dnx { .. } => (*b"AVdn", Vec::new()),
            VideoCoder::Ffv1(enc) => (*b"FFV1", enc.codec_private.clone()),
            VideoCoder::Vc3Mezzanine(enc) => (enc.fourcc(), Vec::new()),
            VideoCoder::Mjpeg(_) => (*b"jpeg", Vec::new()),
            VideoCoder::Vp8(_) => (*b"vp08", Vec::new()),
        };

        match options.container {
            RecordingContainer::Mp4
                if (matches!(video_coder, VideoCoder::AudioOnly)
                    || !options.subtitles.is_empty()
                    || !options.chapters.is_empty())
                    && matches!(
                        video_coder,
                        VideoCoder::H264(_) | VideoCoder::PlatformH264(_) | VideoCoder::AudioOnly
                    )
                    && !matches!(audio_coder, Some(AudioCoder::Flac(_) | AudioCoder::Pcm { .. }))
                    && !extra_audio
                        .iter()
                        .any(|ex| matches!(ex.coder, AudioCoder::Flac(_) | AudioCoder::Pcm { .. }))
                    && (matches!(video_coder, VideoCoder::AudioOnly)
                        || (!options.write_clean_aperture
                            && options.par == (1, 1)
                            && options.field_order == "progressive"
                            && !matches!(options.transfer_characteristics, 16 | 18))) =>
            {
                let is_audio_only = matches!(video_coder, VideoCoder::AudioOnly);
                let mut writer = Mp4Writer::create_with_file(
                    path,
                    file,
                    if is_audio_only { 0 } else { options.width as u32 },
                    if is_audio_only { 0 } else { options.height as u32 },
                    rounded_fps,
                    &MediaTags::default(),
                    &options.chapters,
                )?;
                if !is_audio_only {
                    if options.cfr {
                        writer.set_picture_rate(options.fps.0, options.fps.1)?;
                    } else {
                        writer.set_picture_rate(90_000, 1)?;
                    }
                    if options.write_colr_nclx {
                        writer.set_color_info(
                            options.color_primaries,
                            options.transfer_characteristics,
                            options.matrix_coefficients,
                            options.full_range,
                        );
                    }
                    writer.set_video_config(v_config);
                }
                let primary_name = if options.primary_audio_name.trim().is_empty() {
                    "Sound"
                } else {
                    options.primary_audio_name.as_str()
                };
                let pending_audio_spec = match audio_coder {
                    Some(AudioCoder::Aac { asc, .. }) => Some(AudioTrackSpec::aac(
                        primary_name,
                        options.primary_audio_language,
                        output_rate,
                        audio_channels as u16,
                        *asc,
                    )),
                    Some(AudioCoder::Ac3(_)) => Some(AudioTrackSpec::ac3(
                        primary_name,
                        options.primary_audio_language,
                        output_rate,
                        audio_channels as u16,
                    )),
                    _ => None,
                };
                let mut extra_specs = Vec::with_capacity(extra_audio.len());
                for ex in extra_audio {
                    let spec = match &ex.coder {
                        AudioCoder::Aac { asc, .. } => Some(AudioTrackSpec::aac(
                            &ex.name,
                            ex.language,
                            ex.output_rate,
                            ex.audio_channels as u16,
                            *asc,
                        )),
                        AudioCoder::Ac3(_) => Some(AudioTrackSpec::ac3(
                            &ex.name,
                            ex.language,
                            ex.output_rate,
                            ex.audio_channels as u16,
                        )),
                        _ => None,
                    };
                    extra_specs.push((None, spec));
                }
                for sub in &options.subtitles {
                    if sub.cues.is_empty() {
                        continue;
                    }
                    let spec = SubtitleTrackSpec {
                        name: sub.name.clone(),
                        language_iso639_2: sub.language,
                        width: sub.width.max(options.width as u32),
                        height: sub.height.max(options.height as u32),
                        palette_yuv: sub.palette_yuv,
                        enabled: sub.enabled,
                    };
                    let idx = if sub.codec == "mp4s" {
                        writer.add_subtitle(spec)
                    } else {
                        writer.add_text_subtitle(spec)
                    };
                    for cue in &sub.cues {
                        writer.write_subtitle_sample(idx, cue.pts_ms, cue.duration_ms, &cue.data)?;
                    }
                }
                Ok(MuxBackend::StandardMp4(
                    writer,
                    None,
                    pending_audio_spec,
                    extra_specs,
                ))
            }
            RecordingContainer::Mp4
                if !options.subtitles.is_empty()
                    || !options.chapters.is_empty()
                    || matches!(
                        video_coder,
                        VideoCoder::PlatformAv1(_) | VideoCoder::AudioOnly
                    )
                    || matches!(audio_coder, Some(AudioCoder::Pcm { .. }))
                    || extra_audio
                        .iter()
                        .any(|ex| matches!(ex.coder, AudioCoder::Pcm { .. })) =>
            {
                // Standard MP4 carrying static subtitles/chapters or dynamically updated
                // Platform AV1 config: write ISO BMFF `isom` via QuickTime/ISO writer.
                Ok(MuxBackend::QuickTime(QuickTimeWriter::create(
                    file,
                    false,
                    options,
                    v_fourcc,
                    &v_config,
                    audio_coder,
                    extra_audio,
                    output_rate,
                    audio_channels as u16,
                )?))
            }
            RecordingContainer::Mp4
            | RecordingContainer::HybridMp4
            | RecordingContainer::FragmentedMp4 => {
                let mut tracks = Vec::with_capacity(2 + extra_audio.len());
                let v_timescale = if options.cfr { options.fps.0 } else { 90_000 };
                let mut v_track = if v_fourcc == *b"avc1" {
                    FragTrack::picture(
                        options.width as u32,
                        options.height as u32,
                        v_timescale,
                        *b"eng",
                        &v_config,
                    )
                } else {
                    let cfg_tag: Option<&[u8; 4]> = if v_fourcc == *b"hvc1" {
                        Some(b"hvcC")
                    } else if v_fourcc == *b"av01" {
                        Some(b"av1C")
                    } else if v_fourcc == *b"FFV1" {
                        Some(b"glbl")
                    } else {
                        None
                    };
                    build_frag_video_track(
                        v_fourcc,
                        cfg_tag,
                        options.width as u32,
                        options.height as u32,
                        v_timescale,
                        *b"eng",
                        &v_config,
                    )
                };
                if options.write_colr_nclx {
                    v_track.sample_entry.extend_from_slice(&build_colr_nclx_box(
                        options.color_primaries,
                        options.transfer_characteristics,
                        options.matrix_coefficients,
                        options.full_range,
                    ));
                }
                if options.write_clean_aperture {
                    v_track.sample_entry.extend_from_slice(&build_clap_box(
                        options.width as u32,
                        options.height as u32,
                    ));
                }
                if let Some(fiel) = build_fiel_box(&options.field_order) {
                    v_track.sample_entry.extend_from_slice(&fiel);
                }
                if options.hdr_metadata_passthrough
                    && matches!(options.transfer_characteristics, 16 | 18)
                {
                    v_track.sample_entry.extend_from_slice(&build_clli_box(
                        options.hdr_nominal_peak_nits,
                        options.sdr_white_nits,
                    ));
                }
                if options.par != (1, 1) {
                    v_track
                        .sample_entry
                        .extend_from_slice(&build_pasp_box(options.par.0, options.par.1));
                }
                tracks.push(v_track);
                let primary_name = if options.primary_audio_name.trim().is_empty() {
                    "Sound"
                } else {
                    options.primary_audio_name.as_str()
                };
                let mut has_audio = false;
                if let Some(ac) = audio_coder {
                    if let Some(mut frag_a) = build_frag_audio_track(
                        ac,
                        primary_name,
                        output_rate,
                        audio_channels as u16,
                        options.primary_audio_language,
                    ) {
                        frag_a.name.clone_from(&options.primary_audio_name);
                        tracks.push(frag_a);
                        has_audio = true;
                    }
                }
                let mut extra_audio_track_indices = Vec::with_capacity(extra_audio.len());
                for ex in extra_audio {
                    if let Some(mut frag_a) = build_frag_audio_track(
                        &ex.coder,
                        &ex.name,
                        ex.output_rate,
                        ex.audio_channels as u16,
                        ex.language,
                    ) {
                        frag_a.name.clone_from(&ex.name);
                        extra_audio_track_indices.push(tracks.len());
                        tracks.push(frag_a);
                    }
                }
                let recorder = crash_safe_mp4::Recorder::create_with_file(path, file, &tracks)?;
                debug_assert!(recorder.track_count() >= 1);
                Ok(MuxBackend::CrashSafeMp4 {
                    recorder,
                    finalize_to_mp4: matches!(
                        options.container,
                        RecordingContainer::Mp4 | RecordingContainer::HybridMp4
                    ),
                    has_audio,
                    extra_audio_track_indices,
                })
            }
            RecordingContainer::Matroska | RecordingContainer::WebM => {
                Ok(MuxBackend::Matroska(MatroskaWriter::create(
                    file,
                    options,
                    v_fourcc,
                    &v_config,
                    audio_coder,
                    extra_audio,
                    output_rate,
                    audio_channels as u16,
                    false,
                )?))
            }
            RecordingContainer::QuickTime => Ok(MuxBackend::QuickTime(QuickTimeWriter::create(
                file,
                true,
                options,
                v_fourcc,
                &v_config,
                audio_coder,
                extra_audio,
                output_rate,
                audio_channels as u16,
            )?)),
            RecordingContainer::MpegTs => Ok(MuxBackend::MpegTs(MpegTsWriter::create(
                file,
                video_coder,
                audio_coder,
                extra_audio,
                output_rate,
                audio_channels as u16,
                options.primary_audio_language,
            )?)),
            RecordingContainer::Flv => Ok(MuxBackend::Flv(FlvWriter::create(
                file,
                options,
                &v_config,
                audio_coder,
                extra_audio,
                output_rate,
                audio_channels as u16,
            )?)),
            RecordingContainer::Vc3 => Ok(MuxBackend::Vc3Elementary(file)),
        }
    }

    /// Encode and mux one explicit SMPTE VC-3 picture (preserving bit depth,
    /// chroma sampling, RGB, and independent alpha).
    pub fn push_vc3_picture_with_info(
        &mut self, picture: &Vc3Picture, stop: Option<&std::sync::atomic::AtomicBool>,
    ) -> R<Vc3FrameInfo> {
        let frame = match &mut self.video_coder {
            VideoCoder::Vc3Mezzanine(enc) => enc.encode_with_info(picture, stop)?,
            _ => return Err("push_vc3_picture_with_info requires a VC-3 video coder".into()),
        };
        let seg_pts_us = (u128::from(self.segment_submitted_frames)
            * 1_000_000 * u128::from(self.options.fps.1) / u128::from(self.options.fps.0)) as u64;
        self.write_video_sample_to_backend(&frame.bytes, true, seg_pts_us, self.options.fps.1)?;
        self.segment_submitted_frames += 1;
        Ok(frame.info)
    }

    /// Number of row-band slices executed by the active VC-3 mezzanine encoder.
    pub fn last_vc3_slice_bands(&self) -> usize {
        match &self.video_coder {
            VideoCoder::Vc3Mezzanine(enc) => enc.last_slice_bands(),
            _ => 0,
        }
    }

    /// Number of worker threads used by the active VC-3 mezzanine encoder.
    pub fn last_vc3_workers_used(&self) -> usize {
        match &self.video_coder {
            VideoCoder::Vc3Mezzanine(enc) => enc.last_workers_used(),
            _ => 0,
        }
    }

    /// Encode and mux one planar YUV420p frame directly with zero RGB/BGRA round-trip,
    /// preserving BT.601, BT.709, and BT.2020 sample values end-to-end.
    pub fn push_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<()> {
        let pixels = self
            .options
            .width
            .checked_mul(self.options.height)
            .ok_or("Picture dimensions overflow")?;
        let chroma = pixels / 4;
        if y.len() < pixels || u.len() < chroma || v.len() < chroma {
            return Err("Planar YUV420p picture does not hold the planes it needs".into());
        }
        let (seg_pts_us, force_idr) = self.begin_planar_picture()?;
        self.encode_planar(y, u, v, seg_pts_us, force_idr)
    }

    /// Preserve all three source planes when converting between ProRes profiles.
    pub(crate) fn push_prores_422(&mut self, y: &[u16], cb: &[u16], cr: &[u16]) -> R<()> {
        let pixels = self
            .options
            .width
            .checked_mul(self.options.height)
            .ok_or("Picture size overflow")?;
        if y.len() != pixels || cb.len() != pixels / 2 || cr.len() != pixels / 2 {
            return Err("Incomplete 10-bit 4:2:2 picture".into());
        }
        let (pts, _) = self.begin_planar_picture()?;
        self.segment_submitted_frames += 1;
        let sample = match &mut self.video_coder {
            VideoCoder::ProRes(enc) => enc.encode_and_retain_422(y, cb, cr)?,
            VideoCoder::ProRes422(enc) => enc.encode_and_retain_422(y, cb, cr)?,
            _ => return Err("10-bit planar input needs a ProRes output".into()),
        };
        self.write_video_sample_to_backend(&sample, true, pts, self.options.fps.1)
    }

    fn begin_planar_picture(&mut self) -> R<(u64, bool)> {
        let pts_us = (u128::from(self.segment_submitted_frames) * 1_000_000 * u128::from(self.options.fps.1)
            / u128::from(self.options.fps.0)) as u64;
        let pts_ms = pts_us / 1_000;

        // Automatic or manual segment splitting (`output.split_mode` = `manual`, `time`, or `size`).
        let split_due = self.segment_submitted_frames > 0
            && (self.split_requested()
                || match self.options.split_mode.as_str() {
                    "time" if self.options.split_minutes > 0 => {
                        pts_ms >= u64::from(self.options.split_minutes) * 60_000
                    }
                    "size" if self.options.split_megabytes > 0 => {
                        self.segment_bytes >= u64::from(self.options.split_megabytes) * 1_048_576
                    }
                    _ => false,
                });
        if split_due {
            self.rotate_segment()?;
        }

        let seg_pts_us = (u128::from(self.segment_submitted_frames) * 1_000_000 * u128::from(self.options.fps.1)
            / u128::from(self.options.fps.0)) as u64;
        let force_idr = self.segment_submitted_frames == 0 || self.force_keyframe_next;
        self.force_keyframe_next = false;
        Ok((seg_pts_us, force_idr))
    }

    fn encode_planar(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        seg_pts_us: u64,
        force_idr: bool,
    ) -> R<()> {
        if let VideoCoder::Vc3Mezzanine(enc) = &mut self.video_coder {
            let sample = enc.encode_yuv420p(y, u, v)?;
            self.write_video_sample_to_backend(&sample, true, seg_pts_us, self.options.fps.1)?;
            self.segment_submitted_frames += 1;
            return Ok(());
        }
        self.segment_submitted_frames += 1;
        if self.multipass_staging.is_some() {
            return self.push_two_pass_pass1_frame(y, u, v, seg_pts_us, self.options.fps.1, force_idr);
        }

        if let VideoCoder::PlatformH264(enc) = &mut self.video_coder {
            let emitted = enc.encode_yuv420p(
                y,
                u,
                v,
                seg_pts_us,
                self.options.fps.1,
                force_idr,
            )?;
            for (sample_bytes, keyframe, updated_cfg, pts, dur) in emitted {
                if let Some(cfg) = updated_cfg {
                    if let Some(MuxBackend::QuickTime(qt)) = self.backend.as_mut() {
                        qt.update_video_config(b"avcC", &cfg);
                    }
                }
                self.write_video_sample_to_backend(&sample_bytes, keyframe, pts, dur)?;
            }
            return Ok(());
        }

        if let VideoCoder::PlatformAv1(enc) = &mut self.video_coder {
            let emitted = enc.encode_yuv420p(
                y,
                u,
                v,
                seg_pts_us,
                self.options.fps.1,
                force_idr,
            )?;
            for (sample_bytes, keyframe, updated_cfg, pts, dur) in emitted {
                if let Some(cfg) = updated_cfg {
                    if let Some(MuxBackend::QuickTime(qt)) = self.backend.as_mut() {
                        qt.update_video_config(b"av1C", &cfg);
                    }
                }
                self.write_video_sample_to_backend(&sample_bytes, keyframe, pts, dur)?;
            }
            return Ok(());
        }

        let (sample_bytes, keyframe) = match &mut self.video_coder {
            VideoCoder::AudioOnly => {
                return Err("Cannot push video pictures to an audio-only container".into());
            }
            VideoCoder::H264(enc) => {
                let (sample, _) =
                    enc.encode_yuv420p_checked(&self.topology, y, u, v, seg_pts_us, force_idr)?;
                (sample.avcc_sample, sample.keyframe)
            }
            VideoCoder::PlatformH264(_) => unreachable!(),
            VideoCoder::Hevc(enc) => {
                let (idr, _) = enc.encode_yuv420p8_hvcc(y, u, v)?;
                self.last_hevc_sample = Some(idr.clone());
                (idr, true)
            }
            VideoCoder::ProRes422(enc) => (enc.encode_yuv420p(y, u, v)?, true),
            VideoCoder::Ffv1Intra(enc) => (enc.encode_yuv420p(y, u, v)?, true),
            VideoCoder::PlatformAv1(_) => unreachable!(),
            VideoCoder::Av1(enc) => (enc.encode_keyframe(y, u, v, force_idr), true),
            VideoCoder::ProRes(enc) => (enc.encode_yuv420p(y, u, v), true),
            VideoCoder::Vc3(enc) => (enc.encode(&self.topology, y, u, v)?, true),
            VideoCoder::ProRes4444 { profile, last_sample } => {
                let pkt = disc_library::mezzanine_codecs::encode_prores_yuv420p(
                    y,
                    u,
                    v,
                    self.options.width,
                    self.options.height,
                    *profile,
                    self.options.color_primaries.min(255) as u8,
                    self.options.transfer_characteristics.min(255) as u8,
                    self.options.matrix_coefficients.min(255) as u8,
                )?;
                *last_sample = Some(pkt.clone());
                (pkt, true)
            }
            VideoCoder::Dnx { profile, last_sample } => {
                let pkt = disc_library::mezzanine_codecs::encode_dnx_yuv420p(
                    y,
                    u,
                    v,
                    self.options.width,
                    self.options.height,
                    *profile,
                    self.options.color_primaries.min(255) as u8,
                    self.options.transfer_characteristics.min(255) as u8,
                    self.options.matrix_coefficients.min(255) as u8,
                )?;
                *last_sample = Some(pkt.clone());
                (pkt, true)
            }
            VideoCoder::Ffv1(enc) => (enc.encode_yuv420p(y, u, v), true),
            VideoCoder::Vc3Mezzanine(_) => unreachable!("VC-3 handled before submission"),
            VideoCoder::Mjpeg(enc) => (enc.encode_frame(y, u, v), true),
            VideoCoder::Vp8(enc) => (enc.encode_keyframe_checked(y, u, v)?, true),
        };
        self.write_video_sample_to_backend(&sample_bytes, keyframe, seg_pts_us, self.options.fps.1)
    }

    fn push_two_pass_pass1_frame(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        seg_pts_us: u64,
        duration_ticks: u32,
        force_idr: bool,
    ) -> R<()> {
        let w = self.options.width;
        let h = self.options.height;
        let pixels = w * h;
        let chroma = pixels / 4;
        let y_slice = &y[..pixels];
        let u_slice = &u[..chroma];
        let v_slice = &v[..chroma];
        let tp = self.multipass_staging.as_mut().ok_or("Two-pass state missing")?;
        tp.spool_frame(
            &self.base_path,
            w,
            h,
            self.options.keyframe_interval_frames.max(1),
            y_slice,
            u_slice,
            v_slice,
            seg_pts_us,
            duration_ticks,
            force_idr,
        )?;
        tp.last_yuv = Some((y_slice.to_vec(), u_slice.to_vec(), v_slice.to_vec()));
        tp.analyzer.push_luma(y_slice, seg_pts_us, force_idr);
        let force_idr = force_idr || tp.analyzer.last_is_keyframe();
        let (is_idr, pass1_bits, pass1_qp, complexity) = if tp.quarter_res {
            tp.analyze_quarter_res(y_slice, w, h, force_idr)
        } else {
            match &mut self.video_coder {
                VideoCoder::H264(enc) => {
                    let (sample, _) = enc.try_encode_yuv420p(
                        &self.topology,
                        y_slice,
                        u_slice,
                        v_slice,
                        seg_pts_us,
                        force_idr,
                    )?;
                    let bits = ((sample.avcc_sample.len() as u64) * 8).max(256);
                    let comp = (bits as f64)
                        * 2.0_f64.powf((f64::from(sample.qp_used) - 24.0) / 6.0);
                    (sample.keyframe, bits, sample.qp_used, comp.max(1.0))
                }
                _ => tp.analyze_quarter_res(y_slice, w, h, force_idr),
            }
        };
        tp.stats.push(TwoPassFrameStat {
            pts_us: seg_pts_us,
            duration_ticks,
            force_idr,
            is_idr,
            pass1_bits,
            pass1_qp,
            complexity,
        });
        self.frame_index += 1;
        self.segment_frames += 1;
        self.segment_video_ms = self
            .segment_base_ms
            .saturating_add(seg_pts_us / 1_000)
            .saturating_add(if self.options.cfr {
                u64::from(duration_ticks) * 1000 / u64::from(self.options.fps.0)
            } else {
                u64::from(duration_ticks) / 90
            });
        Ok(())
    }

    // The studio emits a picture when the compositor finishes one. Its
    // timestamp, rather than the number of callbacks, shares the audio clock.
    pub(crate) fn push_capture_picture(&mut self, bgra: &[u8], pts_ms: u64) -> R<()> {
        let (num, den) = self.options.fps;
        let nominal = 1_000_000 * u64::from(den) / u64::from(num);
        let clock = &mut self.capture_clock;
        // A millisecond is 1000 us. A backward PTS advances zero time,
        // and the elapsed clock cannot represent more than u64::MAX us.
        let step = match clock.previous_ms.replace(pts_ms) {
            Some(prev) => pts_ms.saturating_sub(prev).saturating_mul(1000),
            None if clock.submitted > 0 => nominal, // resume without filling the paused interval
            None => 0,
        };
        let start = clock.elapsed_us;
        clock.elapsed_us = start.saturating_add(step);
        if self.options.cfr {
            // Millisecond timestamps quantize 30 Hz to 33 or 34 ms. Round to
            // the nearest slot so a 33 ms picture survives after 0 ms.
            let period = 1_000_000 * u128::from(den);
            let slot = (u128::from(clock.elapsed_us) * u128::from(num) + period / 2) / period;
            if slot < u128::from(clock.submitted) {
                return Ok(());
            }
            // Hold the preceding encoded frame through missed CFR slots.
            while u128::from(self.capture_clock.submitted) < slot {
                self.push_duplicate_frame()?;
                self.capture_clock.submitted += 1;
            }
            self.push_bgra(bgra)?;
        } else {
            // A variable-rate sample's duration becomes known at the next PTS.
            let mut previous = std::mem::take(&mut clock.pending);
            if !previous.is_empty() {
                self.push_bgra_vfr(&previous, start, step)?;
            }
            previous.clear();
            previous.extend_from_slice(bgra);
            self.capture_clock.pending = previous;
        }
        self.capture_clock.submitted += 1;
        Ok(())
    }

    pub(crate) fn interrupt_capture_picture(&mut self) {
        self.capture_clock.previous_ms = None;
    }

    pub(crate) fn flush_capture_picture(&mut self) -> R<()> {
        let last = std::mem::take(&mut self.capture_clock.pending);
        if !last.is_empty() {
            let (num, den) = self.options.fps;
            let duration = 1_000_000 * u64::from(den) / u64::from(num);
            self.push_bgra_vfr(&last, self.capture_clock.elapsed_us, duration)?;
        }
        Ok(())
    }

    /// Encode and mux one top-down BGRA8888 frame (`width * height * 4` bytes).
    pub fn push_bgra(&mut self, bgra: &[u8]) -> R<()> {
        let pixels = self
            .options
            .width
            .checked_mul(self.options.height)
            .ok_or("Picture dimensions overflow")?;
        if bgra.len() != pixels.checked_mul(4).ok_or("Picture dimensions overflow")? {
            return Err(format!(
                "Picture has invalid BGRA byte length {} (expected {})",
                bgra.len(),
                pixels * 4
            ));
        }
        if matches!(self.video_coder, VideoCoder::Vc3Mezzanine(_)) {
            let _input = disc_library::memory_budget::BudgetLease::reserve(
                "VC-3 BGRA conversion", pixels as u64 * 8, false,
            )?;
            if self.options.split_mode != "none" {
                self.last_bgra = Some(bgra.to_vec());
            }
            let rgba: Vec<_> = bgra.chunks_exact(4).map(|px| {
                [px[2], px[1], px[0], px[3]].map(|v| u16::from(v) * 257)
            }).collect();
            return self.push_rgba16(&rgba);
        }
        // True 4:4:4 (+ alpha) mezzanine path: bypass 4:2:0 subsampling completely.
        if matches!(&self.video_coder, VideoCoder::ProRes4444 { .. }) {
            if self.options.split_mode != "none" {
                self.last_bgra = Some(bgra.to_vec());
            }
            let pts_us = (u128::from(self.segment_frames) * 1_000_000 * u128::from(self.options.fps.1)
                / u128::from(self.options.fps.0)) as u64;
            let pts_ms = pts_us / 1_000;
            let split_due = self.segment_frames > 0
                && (self.split_requested()
                    || match self.options.split_mode.as_str() {
                        "time" if self.options.split_minutes > 0 => {
                            pts_ms >= u64::from(self.options.split_minutes) * 60_000
                        }
                        "size" if self.options.split_megabytes > 0 => {
                            self.segment_bytes >= u64::from(self.options.split_megabytes) * 1_048_576
                        }
                        _ => false,
                    });
            if split_due {
                self.rotate_segment()?;
            }
            let seg_pts_us = (u128::from(self.segment_frames) * 1_000_000 * u128::from(self.options.fps.1)
                / u128::from(self.options.fps.0)) as u64;
            self.force_keyframe_next = false;
            let mut rgba16 = Vec::with_capacity(pixels * 4);
            for px in bgra.chunks_exact(4) {
                rgba16.push(u16::from(px[2]) * 257);
                rgba16.push(u16::from(px[1]) * 257);
                rgba16.push(u16::from(px[0]) * 257);
                rgba16.push(u16::from(px[3]) * 257);
            }
            let sample_bytes = match &mut self.video_coder {
                VideoCoder::ProRes4444 { profile, last_sample } => {
                    let pkt = disc_library::mezzanine_codecs::encode_prores_rgba16(
                        &rgba16,
                        self.options.width,
                        self.options.height,
                        true,
                        *profile,
                        // SMPTE RDD 36 ProRes frame header color_primaries,
                        // transfer_characteristics, and matrix_coefficients carry
                        // 1-byte unsigned ITU-T H.273 code points (`0..=255`).
                        self.options.color_primaries.min(255) as u8,
                        self.options.transfer_characteristics.min(255) as u8,
                        self.options.matrix_coefficients.min(255) as u8,
                    )?;
                    *last_sample = Some(pkt.clone());
                    pkt
                }
                _ => unreachable!(),
            };
            return self.write_video_sample_to_backend(
                &sample_bytes,
                true,
                seg_pts_us,
                self.options.fps.1,
            );
        }
        let (y, u, v) = if !self.options.full_range
            && matches!(self.options.matrix_coefficients, 1 | 5 | 6 | 9)
        {
            let mut rgb = Vec::with_capacity(pixels * 3);
            for px in bgra.chunks_exact(4) {
                rgb.extend_from_slice(&[px[2], px[1], px[0]]);
            }
            match self.options.matrix_coefficients {
                1 => rgb24_to_yuv420p_bt709(&rgb, self.options.width, self.options.height)?,
                9 => rgb24_to_yuv420p_bt2020(&rgb, self.options.width, self.options.height)?,
                _ => rgb24_to_yuv420p(&rgb, self.options.width, self.options.height)?,
            }
        } else {
            bgra_to_yuv420p_with_color(
                bgra,
                self.options.width,
                self.options.height,
                self.options.matrix_coefficients,
                self.options.full_range,
            )
        };
        if self.options.split_mode != "none" {
            self.last_bgra = Some(bgra.to_vec());
        }
        self.push_yuv420p(&y, &u, &v)
    }

    /// Encode and mux one top-down 16-bit RGBA frame (`width * height` pixels),
    /// preserving full 10-bit precision when targeting ProRes.
    pub fn push_rgba16(&mut self, rgba16: &[[u16; 4]]) -> R<()> {
        let pixels = self
            .options
            .width
            .checked_mul(self.options.height)
            .ok_or("Picture dimensions overflow")?;
        if rgba16.len() != pixels {
            return Err(format!(
                "Picture has invalid RGBA16 pixel length {} (expected {})",
                rgba16.len(),
                pixels
            ));
        }
        if matches!(
            self.video_coder,
            VideoCoder::ProRes(_) | VideoCoder::ProRes422(_) | VideoCoder::ProRes4444 { .. }
                | VideoCoder::Vc3Mezzanine(_)
        ) {
            let pts_us = (u128::from(self.segment_frames) * 1_000_000 * u128::from(self.options.fps.1)
                / u128::from(self.options.fps.0)) as u64;
            let pts_ms = pts_us / 1_000;
            let split_due = self.segment_frames > 0
                && (self.split_requested()
                    || match self.options.split_mode.as_str() {
                        "time" if self.options.split_minutes > 0 => {
                            pts_ms >= u64::from(self.options.split_minutes) * 60_000
                        }
                        "size" if self.options.split_megabytes > 0 => {
                            self.segment_bytes >= u64::from(self.options.split_megabytes) * 1_048_576
                        }
                        _ => false,
                    });
            if split_due {
                self.rotate_segment()?;
            }
            let seg_pts_us = (u128::from(self.segment_frames) * 1_000_000 * u128::from(self.options.fps.1)
                / u128::from(self.options.fps.0)) as u64;
            self.force_keyframe_next = false;
            let sample_bytes = match &mut self.video_coder {
                VideoCoder::Vc3Mezzanine(enc) => {
                    let _input = disc_library::memory_budget::BudgetLease::reserve(
                        "VC-3 RGBA planes", pixels as u64 * 24, false,
                    )?;
                    let picture = vc3_rgba_picture(rgba16, enc.settings(), &self.options)?;
                    let sample = enc.encode_picture(&picture)?;
                    self.segment_submitted_frames += 1;
                    sample
                }
                VideoCoder::ProRes(enc) => enc.encode_rgba16(rgba16)?,
                VideoCoder::ProRes422(enc) => enc.encode_rgba16(rgba16)?,
                VideoCoder::ProRes4444 { profile, last_sample } => {
                    let mut flat = Vec::with_capacity(pixels * 4);
                    for &[r, g, b, a] in rgba16 {
                        flat.extend_from_slice(&[r, g, b, a]);
                    }
                    let pkt = disc_library::mezzanine_codecs::encode_prores_rgba16(
                        &flat,
                        self.options.width,
                        self.options.height,
                        true,
                        *profile,
                        // SMPTE RDD 36 ProRes frame header color_primaries,
                        // transfer_characteristics, and matrix_coefficients carry
                        // 1-byte unsigned ITU-T H.273 code points (`0..=255`).
                        self.options.color_primaries.min(255) as u8,
                        self.options.transfer_characteristics.min(255) as u8,
                        self.options.matrix_coefficients.min(255) as u8,
                    )?;
                    *last_sample = Some(pkt.clone());
                    pkt
                }
                _ => unreachable!(),
            };
            return self.write_video_sample_to_backend(&sample_bytes, true, seg_pts_us, self.options.fps.1);
        }
        let mut bgra = Vec::with_capacity(pixels * 4);
        for &[r, g, b, a] in rgba16 {
            bgra.push(((u32::from(b) * 255 + 32768) / 65535) as u8);
            bgra.push(((u32::from(g) * 255 + 32768) / 65535) as u8);
            bgra.push(((u32::from(r) * 255 + 32768) / 65535) as u8);
            bgra.push(((u32::from(a) * 255 + 32768) / 65535) as u8);
        }
        self.push_bgra(&bgra)
    }

    /// Encode and mux one top-down 16-bit RGBA frame with explicit VFR timing.
    pub fn push_rgba16_vfr(&mut self, rgba16: &[[u16; 4]], pts_us: u64, duration_us: u64) -> R<()> {
        let pixels = self
            .options
            .width
            .checked_mul(self.options.height)
            .ok_or("Picture dimensions overflow")?;
        if rgba16.len() != pixels {
            return Err(format!(
                "Picture has invalid RGBA16 pixel length {} (expected {})",
                rgba16.len(),
                pixels
            ));
        }
        if matches!(
            self.video_coder,
            VideoCoder::ProRes(_) | VideoCoder::ProRes422(_) | VideoCoder::ProRes4444 { .. }
                | VideoCoder::Vc3Mezzanine(_)
        ) {
            let split_due = self.segment_frames > 0
                && (self.split_requested()
                    || match self.options.split_mode.as_str() {
                        "time" if self.options.split_minutes > 0 => {
                            self.vfr_total_us / 1_000 >= u64::from(self.options.split_minutes) * 60_000
                        }
                        "size" if self.options.split_megabytes > 0 => {
                            self.segment_bytes >= u64::from(self.options.split_megabytes) * 1_048_576
                        }
                        _ => false,
                    });
            if split_due {
                self.rotate_segment()?;
            }
            let clamped_dur_us = duration_us.max(1_000);
            let seg_pts_us = if self.segment_index == 1 {
                pts_us
            } else {
                self.vfr_total_us
            };
            let duration_90k = ((u128::from(clamped_dur_us) * 90_000 + 500_000) / 1_000_000)
                .clamp(1, u128::from(u32::MAX)) as u32;
            self.force_keyframe_next = false;
            let sample_bytes = match &mut self.video_coder {
                VideoCoder::Vc3Mezzanine(enc) => {
                    let _input = disc_library::memory_budget::BudgetLease::reserve(
                        "VC-3 RGBA planes", pixels as u64 * 24, false,
                    )?;
                    let picture = vc3_rgba_picture(rgba16, enc.settings(), &self.options)?;
                    let sample = enc.encode_picture(&picture)?;
                    self.segment_submitted_frames += 1;
                    sample
                }
                VideoCoder::ProRes(enc) => enc.encode_rgba16(rgba16)?,
                VideoCoder::ProRes422(enc) => enc.encode_rgba16(rgba16)?,
                VideoCoder::ProRes4444 { profile, last_sample } => {
                    let mut flat = Vec::with_capacity(pixels * 4);
                    for &[r, g, b, a] in rgba16 {
                        flat.extend_from_slice(&[r, g, b, a]);
                    }
                    let pkt = disc_library::mezzanine_codecs::encode_prores_rgba16(
                        &flat,
                        self.options.width,
                        self.options.height,
                        true,
                        *profile,
                        // SMPTE RDD 36 ProRes frame header color_primaries,
                        // transfer_characteristics, and matrix_coefficients carry
                        // 1-byte unsigned ITU-T H.273 code points (`0..=255`).
                        self.options.color_primaries.min(255) as u8,
                        self.options.transfer_characteristics.min(255) as u8,
                        self.options.matrix_coefficients.min(255) as u8,
                    )?;
                    *last_sample = Some(pkt.clone());
                    pkt
                }
                _ => unreachable!(),
            };
            self.vfr_durations.push(duration_90k);
            self.vfr_total_us = self.vfr_total_us.saturating_add(clamped_dur_us);
            return self.write_video_sample_to_backend(&sample_bytes, true, seg_pts_us, duration_90k);
        }
        let mut bgra = Vec::with_capacity(pixels * 4);
        for &[r, g, b, a] in rgba16 {
            bgra.push(((u32::from(b) * 255 + 32768) / 65535) as u8);
            bgra.push(((u32::from(g) * 255 + 32768) / 65535) as u8);
            bgra.push(((u32::from(r) * 255 + 32768) / 65535) as u8);
            bgra.push(((u32::from(a) * 255 + 32768) / 65535) as u8);
        }
        self.push_bgra_vfr(&bgra, pts_us, duration_us)
    }

    /// Repeat the most recently encoded video picture for one CFR frame slot
    /// without re-running color conversion or motion estimation.
    pub fn push_duplicate_frame(&mut self) -> R<()> {
        if self.frame_index == 0 && self.segment_submitted_frames == 0 {
            return Err("Cannot duplicate a video frame before any frame has been written".into());
        }
        let pts_us = (u128::from(self.segment_submitted_frames) * 1_000_000 * u128::from(self.options.fps.1)
            / u128::from(self.options.fps.0)) as u64;
        let pts_ms = pts_us / 1_000;
        let split_due = self.segment_submitted_frames > 0
            && (self.split_requested()
                || match self.options.split_mode.as_str() {
                    "time" if self.options.split_minutes > 0 => {
                        pts_ms >= u64::from(self.options.split_minutes) * 60_000
                    }
                    "size" if self.options.split_megabytes > 0 => {
                        self.segment_bytes >= u64::from(self.options.split_megabytes) * 1_048_576
                    }
                    _ => false,
                });
        if split_due {
            self.rotate_segment()?;
        }

        if self.segment_submitted_frames == 0 {
            if let Some(bgra) = self.last_bgra.clone() {
                return self.push_bgra(&bgra);
            }
        }

        let seg_pts_us = (u128::from(self.segment_submitted_frames) * 1_000_000 * u128::from(self.options.fps.1)
            / u128::from(self.options.fps.0)) as u64;
        self.segment_submitted_frames += 1;
        if let Some((ly, lu, lv)) = self.multipass_staging.as_ref().and_then(|tp| tp.last_yuv.clone()) {
            return self.push_two_pass_pass1_frame(&ly, &lu, &lv, seg_pts_us, self.options.fps.1, false);
        }

        if let VideoCoder::PlatformH264(enc) = &mut self.video_coder {
            let emitted = enc.encode_duplicate(seg_pts_us, self.options.fps.1)?;
            for (sample_bytes, keyframe, updated_cfg, pts, dur) in emitted {
                if let Some(cfg) = updated_cfg {
                    if let Some(MuxBackend::QuickTime(qt)) = self.backend.as_mut() {
                        qt.update_video_config(b"avcC", &cfg);
                    }
                }
                self.write_video_sample_to_backend(&sample_bytes, keyframe, pts, dur)?;
            }
            return Ok(());
        }

        let (sample_bytes, keyframe) = match &mut self.video_coder {
            VideoCoder::AudioOnly => {
                return Err("Cannot duplicate video frames in an audio-only container".into());
            }
            VideoCoder::H264(enc) if enc.config.rate_control == RateControlMode::Lossless => {
                let (ry, ru, rv) = enc.recon_planes();
                let (ry, ru, rv) = (ry.to_vec(), ru.to_vec(), rv.to_vec());
                let (sample, _) =
                    enc.try_encode_yuv420p(&self.topology, &ry, &ru, &rv, seg_pts_us, true)?;
                (sample.avcc_sample, sample.keyframe)
            }
            VideoCoder::H264(enc) => {
                let sample = enc
                    .try_encode_duplicate_frame(seg_pts_us)?
                    .ok_or("No reference picture available to hold")?;
                (sample.avcc_sample, sample.keyframe)
            }
            VideoCoder::PlatformH264(_) => unreachable!(),
            VideoCoder::Hevc(_) => {
                let sample = self
                    .last_hevc_sample
                    .clone()
                    .ok_or("No encoded picture available to hold")?;
                (sample, true)
            }
            VideoCoder::PlatformAv1(enc) => {
                let sample = enc
                    .last_sample
                    .clone()
                    .ok_or("No encoded AV1 picture available to hold")?;
                (sample, false)
            }
            VideoCoder::ProRes422(enc) => {
                let sample = enc
                    .last_frame()
                    .map(ToOwned::to_owned)
                    .ok_or("No encoded ProRes picture available to hold")?;
                (sample, true)
            }
            VideoCoder::Ffv1Intra(enc) => {
                let sample = enc
                    .last_frame()
                    .map(ToOwned::to_owned)
                    .ok_or("No encoded FFV1 picture available to hold")?;
                (sample, true)
            }
            VideoCoder::Av1(enc) => {
                let sample = enc
                    .last_sample
                    .clone()
                    .ok_or("No encoded AV1 picture available to hold")?;
                (sample, true)
            }
            VideoCoder::ProRes(enc) => {
                let sample = enc
                    .last_frame()
                    .map(ToOwned::to_owned)
                    .ok_or("No encoded ProRes picture available to hold")?;
                (sample, true)
            }
            VideoCoder::Vc3(enc) => (
                enc.last_frame()
                    .ok_or("No DNxHR picture to hold")?
                    .to_vec(),
                true,
            ),
            VideoCoder::ProRes4444 { last_sample, .. } => {
                let sample = last_sample
                    .clone()
                    .ok_or("No encoded ProRes picture available to hold")?;
                (sample, true)
            }
            VideoCoder::Dnx { last_sample, .. } => {
                let sample = last_sample
                    .clone()
                    .ok_or("No encoded DNx picture available to hold")?;
                (sample, true)
            }
            VideoCoder::Ffv1(enc) => {
                let sample = enc
                    .last_frame()
                    .map(ToOwned::to_owned)
                    .ok_or("No encoded FFV1 picture available to hold")?;
                (sample, true)
            }
            VideoCoder::Vc3Mezzanine(enc) => {
                let sample = enc
                    .last_frame()
                    .map(ToOwned::to_owned)
                    .ok_or("No encoded VC-3 picture available to hold")?;
                (sample, true)
            }
            VideoCoder::Mjpeg(enc) => {
                let sample = enc
                    .last_sample
                    .clone()
                    .ok_or("No encoded MJPEG picture available to hold")?;
                (sample, true)
            }
            VideoCoder::Vp8(enc) => {
                let sample = enc
                    .last_frame()
                    .map(ToOwned::to_owned)
                    .ok_or("No encoded VP8 picture available to hold")?;
                (sample, true)
            }
        };
        self.write_video_sample_to_backend(&sample_bytes, keyframe, seg_pts_us, self.options.fps.1)
    }

    /// Hold the last picture across the soundtrack the capture already wrote.
    ///
    /// A live capture stamps its final picture with the compositor time taken
    /// at the start of that frame, while the capture device keeps delivering
    /// sound until the stop is observed. Left alone, the finished recording's
    /// picture track would end before its sound track. Only a capture whose
    /// pictures came from the live clock can leave that gap: an offline mux
    /// writes both tracks to completion before it is finished.
    fn hold_picture_over_soundtrack(&mut self) -> R<()> {
        if !self.options.cfr || self.capture_clock.submitted == 0 {
            return Ok(());
        }
        // Count output-rate PCM after drift correction and intentional delay.
        // AAC-LC packets carry 1024 samples (ISO/IEC 14496-3 GASpecificConfig,
        // frameLengthFlag = 0). The last packet's zero fill is not capture time.
        if self.primary_audio_frames_pushed == 0
            || self.output_rate == 0
            || matches!(self.video_coder, VideoCoder::AudioOnly)
        {
            return Ok(());
        }
        // Creation rejects zero fps terms. Round up once at the exact CFR
        // boundary, including a real partial frame even at fractional rates.
        let (num, den) = self.options.fps;
        let rate = u128::from(self.output_rate) * u128::from(den);
        let needed =
            (u128::from(self.primary_audio_frames_pushed) * u128::from(num)).div_ceil(rate);
        while u128::from(self.segment_frames) < needed {
            self.push_duplicate_frame()?;
        }
        Ok(())
    }

    /// Encode and mux one top-down BGRA8888 frame with an explicit VFR
    /// presentation timestamp and on-screen duration in microseconds.
    pub fn push_bgra_vfr(&mut self, bgra: &[u8], pts_us: u64, duration_us: u64) -> R<()> {
        let pixels = self
            .options
            .width
            .checked_mul(self.options.height)
            .ok_or("Picture dimensions overflow")?;
        if bgra.len() != pixels.checked_mul(4).ok_or("Picture dimensions overflow")? {
            return Err(format!(
                "Picture has invalid BGRA byte length {} (expected {})",
                bgra.len(),
                pixels * 4
            ));
        }
        if matches!(self.video_coder, VideoCoder::Vc3Mezzanine(_)) {
            let _input = disc_library::memory_budget::BudgetLease::reserve(
                "VC-3 BGRA conversion", pixels as u64 * 8, false,
            )?;
            if self.options.split_mode != "none" {
                self.last_bgra = Some(bgra.to_vec());
            }
            let rgba: Vec<_> = bgra.chunks_exact(4).map(|px| {
                [px[2], px[1], px[0], px[3]].map(|v| u16::from(v) * 257)
            }).collect();
            return self.push_rgba16_vfr(&rgba, pts_us, duration_us);
        }
        // True 4:4:4 (+ alpha) mezzanine path: bypass 4:2:0 subsampling completely.
        if matches!(&self.video_coder, VideoCoder::ProRes4444 { .. }) {
            if self.options.split_mode != "none" {
                self.last_bgra = Some(bgra.to_vec());
            }
            let split_due = self.segment_frames > 0
                && (self.split_requested()
                    || match self.options.split_mode.as_str() {
                        "time" if self.options.split_minutes > 0 => {
                            self.vfr_total_us / 1_000 >= u64::from(self.options.split_minutes) * 60_000
                        }
                        "size" if self.options.split_megabytes > 0 => {
                            self.segment_bytes >= u64::from(self.options.split_megabytes) * 1_048_576
                        }
                        _ => false,
                    });
            if split_due {
                self.rotate_segment()?;
            }
            let clamped_dur_us = duration_us.max(1);
            let seg_pts_us = if self.segment_index == 1 {
                pts_us
            } else {
                self.vfr_total_us
            };
            let start_90k = (u128::from(seg_pts_us) * 90_000 + 500_000) / 1_000_000;
            let end_90k =
                (u128::from(seg_pts_us.saturating_add(clamped_dur_us)) * 90_000 + 500_000)
                    / 1_000_000;
            // ISO/IEC 14496-12 `stts` `sample_delta` is unsigned int(32) and must be
            // positive (`1..=u32::MAX`) for monotonic VFR frame presentation intervals.
            let duration_90k = end_90k
                .saturating_sub(start_90k)
                .clamp(1, u128::from(u32::MAX)) as u32;
            self.force_keyframe_next = false;
            let mut rgba16 = Vec::with_capacity(pixels * 4);
            for px in bgra.chunks_exact(4) {
                rgba16.push(u16::from(px[2]) * 257);
                rgba16.push(u16::from(px[1]) * 257);
                rgba16.push(u16::from(px[0]) * 257);
                rgba16.push(u16::from(px[3]) * 257);
            }
            let sample_bytes = match &mut self.video_coder {
                VideoCoder::ProRes4444 { profile, last_sample } => {
                    let pkt = disc_library::mezzanine_codecs::encode_prores_rgba16(
                        &rgba16,
                        self.options.width,
                        self.options.height,
                        true,
                        *profile,
                        // SMPTE RDD 36 ProRes frame header color_primaries,
                        // transfer_characteristics, and matrix_coefficients carry
                        // 1-byte unsigned ITU-T H.273 code points (`0..=255`).
                        self.options.color_primaries.min(255) as u8,
                        self.options.transfer_characteristics.min(255) as u8,
                        self.options.matrix_coefficients.min(255) as u8,
                    )?;
                    *last_sample = Some(pkt.clone());
                    pkt
                }
                _ => unreachable!(),
            };
            self.vfr_durations.push(duration_90k);
            self.vfr_total_us = self.vfr_total_us.saturating_add(clamped_dur_us);
            return self.write_video_sample_to_backend(
                &sample_bytes,
                true,
                seg_pts_us,
                duration_90k,
            );
        }
        let (y, u, v) = if !self.options.full_range
            && matches!(self.options.matrix_coefficients, 1 | 5 | 6 | 9)
        {
            let mut rgb = Vec::with_capacity(pixels * 3);
            for px in bgra.chunks_exact(4) {
                rgb.extend_from_slice(&[px[2], px[1], px[0]]);
            }
            match self.options.matrix_coefficients {
                1 => rgb24_to_yuv420p_bt709(&rgb, self.options.width, self.options.height)?,
                9 => rgb24_to_yuv420p_bt2020(&rgb, self.options.width, self.options.height)?,
                _ => rgb24_to_yuv420p(&rgb, self.options.width, self.options.height)?,
            }
        } else {
            bgra_to_yuv420p_with_color(
                bgra,
                self.options.width,
                self.options.height,
                self.options.matrix_coefficients,
                self.options.full_range,
            )
        };

        self.push_yuv420p_vfr(&y, &u, &v, pts_us, duration_us)
    }

    /// Timed planar input for every container supported by the recording sink.
    pub fn push_yuv420p_timed(&mut self, y: &[u8], u: &[u8], v: &[u8], pts_ns: u64, duration_ns: u64) -> R<()> {
        let end_ns = pts_ns.checked_add(duration_ns).ok_or("Frame end overflow")?;
        let start_us = (u128::from(pts_ns) + 500) / 1_000;
        let end_us = (u128::from(end_ns) + 500) / 1_000;
        self.push_yuv420p_vfr(y, u, v, start_us as u64, end_us.saturating_sub(start_us).max(1) as u64)
    }

    fn push_yuv420p_vfr(&mut self, y: &[u8], u: &[u8], v: &[u8], pts_us: u64, duration_us: u64) -> R<()> {
        let pixels = self.options.width.checked_mul(self.options.height).ok_or("Picture dimensions overflow")?;
        if y.len() < pixels || u.len() < pixels / 4 || v.len() < pixels / 4 {
            return Err("Planar YUV420p picture does not hold the planes it needs".into());
        }

        let split_due = self.segment_submitted_frames > 0
            && (self.split_requested()
                || match self.options.split_mode.as_str() {
                    "time" if self.options.split_minutes > 0 => {
                        self.vfr_total_us / 1_000 >= u64::from(self.options.split_minutes) * 60_000
                    }
                    "size" if self.options.split_megabytes > 0 => {
                        self.segment_bytes >= u64::from(self.options.split_megabytes) * 1_048_576
                    }
                    _ => false,
                });
        if split_due {
            self.rotate_segment()?;
        }

        let clamped_dur_us = duration_us.max(1);
        let seg_pts_us = if self.segment_index == 1 {
            pts_us
        } else {
            self.vfr_total_us
        };
        let start_90k = (u128::from(seg_pts_us) * 90_000 + 500_000) / 1_000_000;
        let end_90k = (u128::from(seg_pts_us.saturating_add(clamped_dur_us)) * 90_000 + 500_000) / 1_000_000;
        let duration_90k = end_90k.saturating_sub(start_90k)
            .clamp(1, u128::from(u32::MAX)) as u32;
        let force_idr = self.segment_submitted_frames == 0 || self.force_keyframe_next;
        self.force_keyframe_next = false;

        if let VideoCoder::Vc3Mezzanine(enc) = &mut self.video_coder {
            let sample = enc.encode_yuv420p(y, u, v)?;
            self.write_video_sample_to_backend(&sample, true, seg_pts_us, duration_90k)?;
            self.segment_submitted_frames += 1;
            self.vfr_durations.push(duration_90k);
            self.vfr_total_us = self.vfr_total_us.saturating_add(clamped_dur_us);
            return Ok(());
        }
        self.segment_submitted_frames += 1;
        if self.multipass_staging.is_some() {
            self.vfr_durations.push(duration_90k);
            self.vfr_total_us = self.vfr_total_us.saturating_add(clamped_dur_us);
            return self.push_two_pass_pass1_frame(&y, &u, &v, seg_pts_us, duration_90k, force_idr);
        }

        if let VideoCoder::PlatformH264(enc) = &mut self.video_coder {
            let emitted = enc.encode_yuv420p(&y, &u, &v, seg_pts_us, duration_90k, force_idr)?;
            self.vfr_durations.push(duration_90k);
            self.vfr_total_us = self.vfr_total_us.saturating_add(clamped_dur_us);
            for (sample_bytes, keyframe, updated_cfg, pts, dur) in emitted {
                if let Some(cfg) = updated_cfg {
                    if let Some(MuxBackend::QuickTime(qt)) = self.backend.as_mut() {
                        qt.update_video_config(b"avcC", &cfg);
                    }
                }
                self.write_video_sample_to_backend(&sample_bytes, keyframe, pts, dur)?;
            }
            return Ok(());
        }

        if let VideoCoder::PlatformAv1(enc) = &mut self.video_coder {
            let emitted = enc.encode_yuv420p(&y, &u, &v, seg_pts_us, duration_90k, force_idr)?;
            self.vfr_durations.push(duration_90k);
            self.vfr_total_us = self.vfr_total_us.saturating_add(clamped_dur_us);
            for (sample_bytes, keyframe, updated_cfg, pts, dur) in emitted {
                if let Some(cfg) = updated_cfg {
                    if let Some(MuxBackend::QuickTime(qt)) = self.backend.as_mut() {
                        qt.update_video_config(b"av1C", &cfg);
                    }
                }
                self.write_video_sample_to_backend(&sample_bytes, keyframe, pts, dur)?;
            }
            return Ok(());
        }

        let (sample_bytes, keyframe) = match &mut self.video_coder {
            VideoCoder::AudioOnly => {
                return Err("Cannot push VFR video frames to an audio-only container".into());
            }
            VideoCoder::H264(enc) => {
                let (sample, _) =
                    enc.try_encode_yuv420p(&self.topology, &y, &u, &v, seg_pts_us, force_idr)?;
                (sample.avcc_sample, sample.keyframe)
            }
            VideoCoder::PlatformH264(_) => unreachable!(),
            VideoCoder::Hevc(enc) => {
                let (idr, _) = enc.encode_yuv420p8_hvcc(&y, &u, &v)?;
                self.last_hevc_sample = Some(idr.clone());
                (idr, true)
            }
            VideoCoder::ProRes422(enc) => (enc.encode_yuv420p(&y, &u, &v)?, true),
            VideoCoder::Ffv1Intra(enc) => (enc.encode_yuv420p(&y, &u, &v)?, true),
            VideoCoder::PlatformAv1(_) => unreachable!(),
            VideoCoder::Av1(enc) => (enc.encode_keyframe(&y, &u, &v, force_idr), true),
            VideoCoder::ProRes(enc) => (enc.encode_yuv420p(&y, &u, &v), true),
            VideoCoder::Vc3(enc) => (enc.encode(&self.topology, &y, &u, &v)?, true),
            VideoCoder::ProRes4444 { profile, last_sample } => {
                let pkt = disc_library::mezzanine_codecs::encode_prores_yuv420p(
                    &y,
                    &u,
                    &v,
                    self.options.width,
                    self.options.height,
                    *profile,
                    self.options.color_primaries.min(255) as u8,
                    self.options.transfer_characteristics.min(255) as u8,
                    self.options.matrix_coefficients.min(255) as u8,
                )?;
                *last_sample = Some(pkt.clone());
                (pkt, true)
            }
            VideoCoder::Dnx { profile, last_sample } => {
                let pkt = disc_library::mezzanine_codecs::encode_dnx_yuv420p(
                    &y,
                    &u,
                    &v,
                    self.options.width,
                    self.options.height,
                    *profile,
                    self.options.color_primaries.min(255) as u8,
                    self.options.transfer_characteristics.min(255) as u8,
                    self.options.matrix_coefficients.min(255) as u8,
                )?;
                *last_sample = Some(pkt.clone());
                (pkt, true)
            }
            VideoCoder::Ffv1(enc) => (enc.encode_yuv420p(&y, &u, &v), true),
            VideoCoder::Vc3Mezzanine(_) => unreachable!("VC-3 handled before submission"),
            VideoCoder::Mjpeg(enc) => (enc.encode_frame(&y, &u, &v), true),
            VideoCoder::Vp8(enc) => (enc.encode_keyframe(&y, &u, &v), true),
        };
        self.vfr_durations.push(duration_90k);
        self.vfr_total_us = self.vfr_total_us.saturating_add(clamped_dur_us);
        self.write_video_sample_to_backend(&sample_bytes, keyframe, seg_pts_us, duration_90k)
    }

    fn write_sample_bytes_to_backend(
        backend: &mut MuxBackend,
        video_coder: &VideoCoder,
        sample_bytes: &[u8],
        keyframe: bool,
        seg_pts_us: u64,
        duration_ticks: u32,
        _segment_frame_idx: u64,
        fragment_frames: u64,
        fragment_bytes: u64,
    ) -> R<()> {
        let seg_pts_ms = seg_pts_us / 1_000;
        match backend {
            MuxBackend::StandardMp4(writer, _, _, _) => {
                writer.write_video_sample(sample_bytes, keyframe)?;
            }
            MuxBackend::CrashSafeMp4 { recorder, .. } => {
                // Close the previous group before its successor's keyframe.
                if keyframe && recorder.pending_samples(0) > 0 {
                    recorder.flush_fragment()?;
                }
                recorder.add_sample(
                    0,
                    &FragSample {
                        data: sample_bytes,
                        duration: duration_ticks,
                        is_key: keyframe,
                        composition_offset: 0,
                    },
                )?;
                if recorder.pending_samples(0) as u64 >= fragment_frames
                    || recorder.pending_bytes() as u64 >= fragment_bytes
                {
                    recorder.flush_fragment()?;
                }
            }
            MuxBackend::Matroska(mkv) => {
                mkv.write_video(sample_bytes, seg_pts_ms, keyframe)?;
            }
            MuxBackend::QuickTime(qt) => {
                qt.write_video(sample_bytes, duration_ticks, keyframe)?;
            }
            MuxBackend::MpegTs(ts) => {
                ts.write_video(video_coder, sample_bytes, seg_pts_us, keyframe)?;
            }
            MuxBackend::Flv(flv) => {
                flv.write_video(sample_bytes, seg_pts_ms as u32, keyframe)?;
            }
            MuxBackend::Vc3Elementary(file) => {
                file.write_all(sample_bytes)
                    .map_err(|e| format!("VC-3 elementary write failed: {e}"))?;
            }
        }
        Ok(())
    }

    /// Cumulative time spent muxing and writing encoded video samples.
    /// Capture loops take deltas around submissions, including buffered codecs.
    pub(crate) fn video_write_time(&self) -> std::time::Duration {
        self.video_write_time
    }

    fn write_video_sample_to_backend(
        &mut self,
        sample_bytes: &[u8],
        keyframe: bool,
        seg_pts_us: u64,
        duration_ticks: u32,
    ) -> R<()> {
        self.segment_bytes += sample_bytes.len() as u64;
        let backend = self.backend.as_mut().ok_or("Recording already finished")?;
        let write_start = std::time::Instant::now();
        Self::write_sample_bytes_to_backend(
            backend,
            &self.video_coder,
            sample_bytes,
            keyframe,
            seg_pts_us,
            duration_ticks,
            self.segment_frames,
            self.options.fragment_frames,
            self.options.fragment_bytes,
        )?;
        self.video_write_time += write_start.elapsed();
        self.frame_index += 1;
        self.segment_frames += 1;
        let at_ms = self
            .segment_base_ms
            .saturating_add(seg_pts_us / 1_000)
            .saturating_add(u64::from(duration_ticks) / 90);
        self.segment_video_ms = at_ms;
        Ok(())
    }

    /// True when this sink is running production two-pass VBR H.264 encoding.
    pub fn is_two_pass_vbr(&self) -> bool {
        self.multipass_staging.is_some()
    }

    fn rotate_segment(&mut self) -> R<()> {
        self.flush_av1_encoder()?;
        let next_pass = self.multipass_staging.as_ref().map(|tp| {
            MultipassStaging::new(
                tp.pass2_config.clone(),
                tp.ram_budget,
                tp.mode.clone(),
                &self.base_path,
            )
        });
        self.execute_two_pass()?;
        let seg_video_ms = if !self.options.cfr && self.vfr_total_us > 0 {
            (self.vfr_total_us as f64) / 1_000.0
        } else {
            (u128::from(self.segment_frames)
                * 1_000
                * u128::from(self.options.fps.1)
                / u128::from(self.options.fps.0.max(1))) as f64
        };
        if let Some(mut prev) = self.backend.take() {
            if !self.options.cfr && !self.vfr_durations.is_empty() {
                if let MuxBackend::StandardMp4(ref mut writer, _, _, _) = prev {
                    writer.set_video_durations(&self.vfr_durations)?;
                }
            }
            Self::finalize_backend(prev, seg_video_ms)?;
        }
        let closed_base_ms = self.segment_base_ms;
        // Snapshot the split boundary BEFORE disk I/O so markers dropped while
        // the closed segment is being embedded land cleanly in the next segment
        // with zero loss window and zero overlap.
        let split_at_ms = self.marker_clock_ms(closed_base_ms);
        self.chapters_written += self.embed_segment_chapters(closed_base_ms, split_at_ms, false)?;
        self.segment_base_ms = split_at_ms;
        self.segment_video_ms = self.segment_base_ms;
        self.segment_index += 1;
        self.segment_frames = 0;
        self.segment_submitted_frames = 0;
        if let Some(tp) = next_pass {
            let mut config = tp.pass2_config.clone();
            config.max_bitrate_kbps = None;
            config.rate_control = RateControlMode::Vbr;
            self.video_coder = VideoCoder::H264(RealH264Encoder::with_config(config));
            self.multipass_staging = Some(tp);
        }
        self.segment_bytes = 0;
        self.primary_audio_frames_pushed = 0;
        self.audio_samples_emitted = 0;
        for ex in &mut self.extra_audio {
            ex.samples_pushed = 0;
            ex.samples_emitted = 0;
        }
        self.vfr_durations.clear();
        self.vfr_total_us = 0;
        let stem = self
            .base_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("capture");
        let ext = self.options.container.extension();
        let next_name = format!("{stem}_part{}.{ext}", self.segment_index);
        let next_path = self
            .base_path
            .parent()
            .map(|p| p.join(&next_name))
            .unwrap_or_else(|| PathBuf::from(&next_name));
        let rounded_fps = ((u64::from(self.options.fps.0) + u64::from(self.options.fps.1) / 2)
            / u64::from(self.options.fps.1.max(1)))
        .max(1) as u32;
        self.backend = Some(Self::open_backend(
            &next_path,
            &self.options,
            rounded_fps,
            &self.video_coder,
            self.audio_coder.as_ref(),
            &self.extra_audio,
            self.output_rate,
            self.audio_channels,
        )?);
        self.segment_path = next_path;
        if let Some(observer) = &mut self.segment_observer {
            observer(Some(&self.segment_path));
        }
        if let Some(session) = &self.markers {
            let mut held =
                session.lock().map_err(|_| "The marker session is busy".to_string())?;
            held.begin_segment(self.segment_path.clone(), self.segment_base_ms);
        }
        Ok(())
    }

    /// Current recorded video timeline position in microseconds.
    pub fn current_video_pts_us(&self) -> u64 {
        if !self.options.cfr && self.vfr_total_us > 0 {
            self.vfr_total_us
        } else {
            let num = u128::from(self.options.fps.0.max(1));
            let den = u128::from(self.options.fps.1.max(1));
            ((u128::from(self.frame_index) * 1_000_000 * den) / num) as u64
        }
    }

    /// Studio audio covers the interval ending at this compositor timestamp.
    /// The mux clock rounds pictures to slots and includes the current slot's
    /// duration. Its rounding jitter looks like device drift, especially when
    /// a long audio block arrives after a missed picture. Keep the timestamp
    /// clock for primary and stem resampling, including across cuts.
    fn audio_reference_us(&self) -> u64 {
        if self.capture_clock.submitted != 0 {
            self.capture_clock.elapsed_us
        } else {
            self.current_video_pts_us()
        }
    }

    /// Snapshot of continuous primary audio clock drift tracking and resync telemetry.
    pub fn audio_resync_stats(&self) -> LiveAudioResyncStats {
        self.audio_resync.stats()
    }

    /// Snapshot of continuous audio clock drift tracking for a secondary track.
    pub fn extra_audio_resync_stats(&self, extra_index: usize) -> Option<LiveAudioResyncStats> {
        self.extra_audio.get(extra_index).map(|t| t.resync.stats())
    }

    /// Encode and mux interleaved `f32` (`-1.0..=1.0`) audio samples, applying
    /// continuous live drift correction against the current video timeline PTS.
    pub fn push_audio(&mut self, samples: &[f32]) -> R<()> {
        let v_us = self.audio_reference_us();
        self.push_audio_internal(samples, (v_us > 0).then_some(v_us))
    }

    /// Encode and mux interleaved `f32` audio samples synced to an explicit
    /// live capture video reference timestamp (microseconds).
    pub fn push_audio_with_video_pts(&mut self, samples: &[f32], reference_video_us: u64) -> R<()> {
        self.push_audio_internal(samples, (reference_video_us > 0).then_some(reference_video_us))
    }

    /// Encode and mux pre-aligned offline interleaved `f32` audio samples without
    /// live capture drift resync warping.
    pub fn push_audio_exact(&mut self, samples: &[f32]) -> R<()> {
        self.push_audio_internal(samples, None)
    }

    fn push_audio_internal(&mut self, samples: &[f32], video_pts_us: Option<u64>) -> R<()> {
        if self.audio_coder.is_none() || self.audio_channels == 0 || self.input_channels == 0 {
            return Ok(());
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err("Audio stream contains a non-finite sample".into());
        }
        if samples.len() % self.input_channels != 0 {
            return Err("Audio samples are not channel-aligned".into());
        }

        // Apply initial negative `audio.sync_offset_ms` by dropping leading input frames.
        let mut slice = samples;
        if self.sync_drop_frames > 0 {
            let total_in_frames = slice.len() / self.input_channels;
            let drop_now = self.sync_drop_frames.min(total_in_frames);
            self.sync_drop_frames -= drop_now;
            slice = &slice[drop_now * self.input_channels..];
            if slice.is_empty() {
                return Ok(());
            }
        }

        // Remap channel count (`input_channels -> audio_channels`).
        let mapped: Vec<f32> = if self.input_channels == self.audio_channels {
            slice.to_vec()
        } else {
            let frames = slice.len() / self.input_channels;
            let mut remapped = Vec::with_capacity(frames * self.audio_channels);
            for f in slice.chunks_exact(self.input_channels) {
                let l = f[0];
                let r = if self.input_channels >= 2 { f[1] } else { f[0] };
                let mid = (l + r) * 0.5;
                match self.audio_channels {
                    1 => remapped.push(mid),
                    2 => {
                        remapped.push(l);
                        remapped.push(r);
                    }
                    3 => {
                        remapped.extend_from_slice(&[l, r, mid * 0.5]);
                    }
                    4 => {
                        remapped.extend_from_slice(&[l, r, l * 0.7, r * 0.7]);
                    }
                    6 => {
                        remapped.extend_from_slice(&[l, r, mid, mid * 0.35, l * 0.7, r * 0.7]);
                    }
                    n => {
                        for c in 0..n {
                            remapped.push(f[c % self.input_channels]);
                        }
                    }
                }
            }
            remapped
        };

        self.input_frames += (slice.len() / self.input_channels) as u64;

        // Apply positive `audio.sync_offset_ms` by prepending exact silence frames once
        // and accounting for them in the continuous drift controller's output frame count.
        let prepend = self.sync_prepend_frames;
        if prepend > 0 {
            self.sync_prepend_frames = 0;
            self.audio_resync.total_output_frames += prepend as u64;
        }
        let mut resampled_f32 = self.audio_resync.process_block(&mapped, video_pts_us);
        if prepend > 0 {
            let mut with_delay = vec![0.0f32; prepend * self.audio_channels];
            with_delay.extend_from_slice(&resampled_f32);
            resampled_f32 = with_delay;
        }

        if self.audio_channels > 0 {
            self.primary_audio_frames_pushed = self
                .primary_audio_frames_pushed
                .saturating_add((resampled_f32.len() / self.audio_channels) as u64);
        }
        let packets = self.encode_audio_packets(&resampled_f32, false);
        self.write_encoded_audio_packets(packets)?;
        // The speech-boost track is a derivation of the primary audio, so the
        // very block just encoded for the primary is shaped for it here.
        if let (Some(stream), Some(index)) =
            (self.speech_boost_stream.as_mut(), self.speech_boost_extra_index)
        {
            let boosted = stream.process(&resampled_f32)?;
            self.push_extra_audio_internal(index, &boosted, video_pts_us)?;
        }
        Ok(())
    }

    /// Encode and mux interleaved little-endian `i16` PCM audio bytes.
    pub fn push_audio_i16_le(&mut self, bytes: &[u8]) -> R<()> {
        let v_us = self.audio_reference_us();
        self.push_audio_i16_le_with_pts(bytes, v_us)
    }

    /// Encode and mux interleaved little-endian `i16` PCM audio bytes synced to
    /// an explicit live capture video reference timestamp (microseconds).
    pub fn push_audio_i16_le_with_pts(&mut self, bytes: &[u8], reference_video_us: u64) -> R<()> {
        if self.audio_coder.is_none() || bytes.len() < 2 {
            return Ok(());
        }
        let mut f32_samples = Vec::with_capacity(bytes.len() / 2);
        for pair in bytes.chunks_exact(2) {
            f32_samples.push(i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0);
        }
        let in_ch = self.input_channels.max(1);
        let aligned = (f32_samples.len() / in_ch) * in_ch;
        if aligned == 0 {
            return Ok(());
        }
        self.push_audio_internal(
            &f32_samples[..aligned],
            (reference_video_us > 0).then_some(reference_video_us),
        )
    }

    fn encode_audio_packets(&mut self, samples: &[f32], finish: bool) -> Vec<(Vec<u8>, u32)> {
        let Some(coder) = self.audio_coder.as_mut() else {
            return Vec::new();
        };
        encode_audio_coder_packets(coder, self.audio_channels, samples, finish)
    }

    fn reject_derived_extra_index(&self, extra_index: usize) -> R<()> {
        if self.speech_boost_extra_index == Some(extra_index) {
            return Err(format!(
                "Secondary audio track {extra_index} is derived from the primary audio"
            ));
        }
        Ok(())
    }

    /// Encode and mux interleaved `i16` PCM audio bytes for a secondary audio track.
    pub fn push_extra_audio_i16_le(&mut self, extra_index: usize, bytes: &[u8]) -> R<()> {
        let v_us = self.audio_reference_us();
        self.push_extra_audio_i16_le_with_pts(extra_index, bytes, v_us)
    }

    /// Encode and mux interleaved `i16` PCM audio bytes for a secondary track synced
    /// to an explicit live capture video reference timestamp (microseconds).
    pub fn push_extra_audio_i16_le_with_pts(
        &mut self,
        extra_index: usize,
        bytes: &[u8],
        reference_video_us: u64,
    ) -> R<()> {
        self.reject_derived_extra_index(extra_index)?;
        let Some(track) = self.extra_audio.get(extra_index) else {
            return Err(format!("No recording track for audio input {extra_index}"));
        };
        if bytes.len() < 2 {
            return Ok(());
        }
        let in_ch = track.input_channels.max(1);
        let mut f32_samples = Vec::with_capacity(bytes.len() / 2);
        for pair in bytes.chunks_exact(2) {
            f32_samples.push(i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0);
        }
        let aligned = (f32_samples.len() / in_ch) * in_ch;
        if aligned == 0 {
            return Ok(());
        }
        self.push_extra_audio_internal(
            extra_index,
            &f32_samples[..aligned],
            (reference_video_us > 0).then_some(reference_video_us),
        )
    }

    pub fn push_extra_audio(&mut self, extra_index: usize, samples: &[f32]) -> R<()> {
        self.reject_derived_extra_index(extra_index)?;
        let v_us = self.audio_reference_us();
        self.push_extra_audio_internal(extra_index, samples, (v_us > 0).then_some(v_us))
    }

    /// Encode and mux pre-aligned offline interleaved `f32` audio samples on a
    /// secondary track without live capture drift resync warping.
    pub fn push_extra_audio_exact(&mut self, extra_index: usize, samples: &[f32]) -> R<()> {
        self.reject_derived_extra_index(extra_index)?;
        self.push_extra_audio_internal(extra_index, samples, None)
    }

    fn push_extra_audio_internal(
        &mut self,
        extra_index: usize,
        samples: &[f32],
        video_pts_us: Option<u64>,
    ) -> R<()> {
        let Some(track) = self.extra_audio.get_mut(extra_index) else {
            return Err(format!("No recording track for audio input {extra_index}"));
        };
        if track.audio_channels == 0 || track.input_channels == 0 {
            return Err(format!(
                "Secondary audio track {extra_index} has invalid zero channel count"
            ));
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err("Secondary audio stream contains a non-finite sample".into());
        }
        if samples.len() % track.input_channels != 0 {
            return Err("Secondary audio samples are not channel-aligned".into());
        }
        let drop_now = track.sync_drop_frames.min(samples.len() / track.input_channels);
        track.sync_drop_frames -= drop_now;
        let samples = &samples[drop_now * track.input_channels..];
        if samples.is_empty() {
            return Ok(());
        }
        let mapped: Vec<f32> = if track.input_channels == track.audio_channels {
            samples.to_vec()
        } else {
            let frames = samples.len() / track.input_channels;
            let mut remapped = Vec::with_capacity(frames * track.audio_channels);
            for f in samples.chunks_exact(track.input_channels) {
                let l = f[0];
                let r = if track.input_channels >= 2 { f[1] } else { f[0] };
                let mid = (l + r) * 0.5;
                match track.audio_channels {
                    1 => remapped.push(mid),
                    2 => {
                        remapped.push(l);
                        remapped.push(r);
                    }
                    6 => remapped.extend_from_slice(&[l, r, mid, mid * 0.35, l * 0.7, r * 0.7]),
                    n => {
                        for c in 0..n {
                            remapped.push(f[c % track.input_channels]);
                        }
                    }
                }
            }
            remapped
        };
        let prepend = track.sync_prepend_frames;
        if prepend > 0 {
            track.sync_prepend_frames = 0;
            track.resync.total_output_frames += prepend as u64;
        }
        let mut resampled_f32 = track.resync.process_block(&mapped, video_pts_us);
        if prepend > 0 {
            let mut delayed = vec![0.0; prepend * track.audio_channels];
            delayed.extend_from_slice(&resampled_f32);
            resampled_f32 = delayed;
        }
        if track.audio_channels > 0 {
            track.samples_pushed = track
                .samples_pushed
                .saturating_add((resampled_f32.len() / track.audio_channels) as u64);
        }
        let packets =
            encode_audio_coder_packets(&mut track.coder, track.audio_channels, &resampled_f32, false);
        self.write_encoded_extra_audio_packets(extra_index, packets)
    }

    /// Emit `frames` input-rate silence frames onto secondary audio track `extra_index`
    /// so muted or inactive intervals keep exact timeline alignment with Track 1.
    pub fn push_extra_audio_silence(&mut self, extra_index: usize, frames: usize) -> R<()> {
        self.reject_derived_extra_index(extra_index)?;
        self.push_extra_audio_silence_internal(extra_index, frames)
    }

    fn push_extra_audio_silence_internal(&mut self, extra_index: usize, frames: usize) -> R<()> {
        let Some(in_ch) = self
            .extra_audio
            .get(extra_index)
            .map(|t| t.input_channels)
            .filter(|&c| c > 0)
        else {
            return Err(format!("No recording track for audio input {extra_index}"));
        };
        if frames == 0 {
            return Ok(());
        }
        const CHUNK_FRAMES: usize = 4096;
        let mut remaining = frames;
        let zero_chunk = vec![0.0f32; remaining.min(CHUNK_FRAMES) * in_ch];
        while remaining > 0 {
            let step = remaining.min(CHUNK_FRAMES);
            let v_us = self.audio_reference_us();
            self.push_extra_audio_internal(
                extra_index,
                &zero_chunk[..step * in_ch],
                (v_us > 0).then_some(v_us),
            )?;
            remaining -= step;
        }
        Ok(())
    }

    /// Pad secondary audio track `extra_index` with silence frames until its
    /// pushed sample position matches the primary audio timeline in the current segment.
    pub fn pad_extra_audio_to_primary(&mut self, extra_index: usize) -> R<()> {
        self.reject_derived_extra_index(extra_index)?;
        self.pad_extra_audio_to_primary_internal(extra_index)
    }

    fn pad_extra_audio_to_primary_internal(&mut self, extra_index: usize) -> R<()> {
        let Some((ex_rate, ex_in_rate, ex_pushed)) = self
            .extra_audio
            .get(extra_index)
            .map(|t| (t.output_rate.max(1), t.input_rate.max(1), t.samples_pushed))
        else {
            return Err(format!("No recording track for audio input {extra_index}"));
        };
        let primary_rate = self.output_rate.max(1);
        let target_ex_out = ((u128::from(self.primary_audio_frames_pushed) * u128::from(ex_rate))
            / u128::from(primary_rate)) as u64;
        if ex_pushed >= target_ex_out {
            return Ok(());
        }
        let missing_out = target_ex_out - ex_pushed;
        let missing_in = ((u128::from(missing_out) * u128::from(ex_in_rate))
            / u128::from(ex_rate))
            .max(1) as usize;
        self.push_extra_audio_silence_internal(extra_index, missing_in)
    }

    /// Total output-rate audio frames pushed to the primary track in the current segment.
    pub fn primary_audio_frames_pushed(&self) -> u64 {
        self.primary_audio_frames_pushed
    }

    /// Total output-rate audio frames pushed to secondary track `extra_index` in the current segment.
    pub fn extra_audio_frames_pushed(&self, extra_index: usize) -> u64 {
        self.extra_audio
            .get(extra_index)
            .map_or(0, |t| t.samples_pushed)
    }

    fn write_encoded_extra_audio_packets(
        &mut self,
        extra_index: usize,
        packets: Vec<(Vec<u8>, u32)>,
    ) -> R<()> {
        let sr = u64::from(
            self.extra_audio
                .get(extra_index)
                .ok_or_else(|| format!("No recording track for audio input {extra_index}"))?
                .output_rate
                .max(1),
        );
        if packets.is_empty() {
            return Ok(());
        }
        if let Some(tp) = self.multipass_staging.as_mut() {
            for (data, sample_frames) in packets {
                let emitted = &mut self.extra_audio[extra_index].samples_emitted;
                let pts_us = emitted.saturating_mul(1_000_000) / sr;
                *emitted += u64::from(sample_frames);
                tp.buffered_audio.push(TwoPassAudioPacket {
                    pts_us,
                    extra_index: Some(extra_index),
                    data,
                    sample_frames,
                });
            }
            return Ok(());
        }
        let backend = self.backend.as_mut().ok_or("Recording already finished")?;
        for (data, sample_frames) in packets {
            self.segment_bytes += data.len() as u64;
            let emitted = &mut self.extra_audio[extra_index].samples_emitted;
            let pts_us = emitted.saturating_mul(1_000_000) / sr;
            let pts_ms = pts_us / 1_000;
            *emitted += u64::from(sample_frames);
            match backend {
                MuxBackend::StandardMp4(writer, _, _, extra_slots) => {
                    let (track_opt, pending_spec) = extra_slots
                        .get_mut(extra_index)
                        .ok_or_else(|| format!("No MP4 recording track for audio input {extra_index}"))?;
                    if track_opt.is_none() {
                        if let Some(spec) = pending_spec.take() {
                            *track_opt = Some(writer.add_audio(spec));
                        }
                    }
                    let track = track_opt.as_ref().ok_or_else(|| {
                        format!("MP4 recording track {extra_index} could not be initialized")
                    })?;
                    writer.set_audio_frame_samples(*track, sample_frames.max(1));
                    writer.write_audio_sample_with_duration(
                        *track,
                        &data,
                        sample_frames.max(1),
                    )?;
                }
                MuxBackend::CrashSafeMp4 {
                    recorder,
                    extra_audio_track_indices,
                    ..
                } => {
                    let &track_idx = extra_audio_track_indices.get(extra_index).ok_or_else(|| {
                        format!("No fragmented MP4 recording track for audio input {extra_index}")
                    })?;
                    recorder.add_sample(
                        track_idx,
                        &FragSample {
                            data: &data,
                            duration: sample_frames,
                            is_key: true,
                            composition_offset: 0,
                        },
                    )?;
                }
                MuxBackend::Matroska(mkv) => {
                    mkv.write_extra_audio(extra_index, &data, pts_ms)?;
                }
                MuxBackend::QuickTime(qt) => {
                    qt.write_extra_audio(extra_index, &data, sample_frames)?;
                }
                MuxBackend::MpegTs(ts) => {
                    ts.write_extra_audio(extra_index, &data, pts_us)?;
                }
                MuxBackend::Flv(flv) => {
                    flv.write_extra_audio(extra_index, &data, pts_ms as u32)?;
                }
                MuxBackend::Vc3Elementary(_) => {}
            }
        }
        Ok(())
    }

    fn write_encoded_audio_packets(&mut self, packets: Vec<(Vec<u8>, u32)>) -> R<()> {
        if packets.is_empty() {
            return Ok(());
        }
        let sr = u64::from(self.output_rate.max(1));
        if let Some(tp) = self.multipass_staging.as_mut() {
            for (data, sample_frames) in packets {
                let pts_us = self.audio_samples_emitted.saturating_mul(1_000_000) / sr;
                self.audio_samples_emitted += u64::from(sample_frames);
                tp.buffered_audio.push(TwoPassAudioPacket {
                    pts_us,
                    extra_index: None,
                    data,
                    sample_frames,
                });
            }
            return Ok(());
        }
        let backend = self.backend.as_mut().ok_or("Recording already finished")?;
        for (data, sample_frames) in packets {
            self.segment_bytes += data.len() as u64;
            let pts_us = self.audio_samples_emitted.saturating_mul(1_000_000) / sr;
            let pts_ms = pts_us / 1_000;
            self.audio_samples_emitted += u64::from(sample_frames);
            match backend {
                MuxBackend::StandardMp4(writer, track_opt, pending_spec, _) => {
                    if track_opt.is_none() {
                        if let Some(spec) = pending_spec.take() {
                            *track_opt = Some(writer.add_audio(spec));
                        }
                    }
                    if let Some(track) = track_opt {
                        writer.set_audio_frame_samples(*track, sample_frames.max(1));
                        writer.write_audio_sample_with_duration(
                            *track,
                            &data,
                            sample_frames.max(1),
                        )?;
                    }
                }
                MuxBackend::CrashSafeMp4 {
                    recorder,
                    has_audio: true,
                    ..
                } => {
                    recorder.add_sample(
                        1,
                        &FragSample {
                            data: &data,
                            duration: sample_frames,
                            is_key: true,
                            composition_offset: 0,
                        },
                    )?;
                }
                MuxBackend::CrashSafeMp4 { .. } => {}
                MuxBackend::Matroska(mkv) => {
                    mkv.write_audio(&data, pts_ms)?;
                }
                MuxBackend::QuickTime(qt) => {
                    qt.write_audio(&data, sample_frames)?;
                }
                MuxBackend::MpegTs(ts) => {
                    ts.write_audio(&data, pts_us)?;
                }
                MuxBackend::Flv(flv) => {
                    flv.write_audio(&data, pts_ms as u32)?;
                }
                MuxBackend::Vc3Elementary(_) => {}
            }
        }
        Ok(())
    }

    pub fn finish(self) -> R<()> {
        self.finish_internal().map(|_| ())
    }

    /// Finalize the recording and return truthful encoding and multipass telemetry.
    pub fn finish_with_report(self) -> R<ContainerEncodeReport> {
        let container = self.options.container.key().to_owned();
        let video_codec = self.options.video_codec.key().to_owned();
        let rate_control = self.options.rate_control.clone();
        let profile = match &self.video_coder {
            VideoCoder::Vc3Mezzanine(enc) => enc.settings().profile_name(),
            _ => self.options.profile.clone(),
        };
        let profile_idc = match &self.video_coder {
            VideoCoder::H264(enc) => Some(enc.config.resolved_profile_idc()),
            _ => None,
        };
        let preset = self.options.preset.clone();
        let sample_bit_depth = match &self.video_coder {
            VideoCoder::ProRes(_) | VideoCoder::ProRes422(_) => 10,
            VideoCoder::ProRes4444 { profile, .. } => profile.bit_depth(),
            VideoCoder::Vc3Mezzanine(enc) => enc.settings().wire_bit_depth(),
            _ => 8,
        };
        let high_depth_preserved = sample_bit_depth > 8;
        let multipass = self.options.multipass.clone();
        let pass1_dims = if multipass.eq_ignore_ascii_case("quarter_res") {
            Some(((self.options.width / 2).max(16) & !1, (self.options.height / 2).max(16) & !1))
        } else if self.multipass_staging.is_some() {
            Some((self.options.width, self.options.height))
        } else {
            None
        };
        let qp_crf = self.options.qp_crf;
        let cfr = self.options.cfr;
        let fps = self.options.fps;
        let keyframe_interval_frames = if self.options.video_codec.is_all_intra()
            || self.options.rate_control.eq_ignore_ascii_case("lossless")
        {
            1
        } else {
            self.options.keyframe_interval_frames
        };
        let frames_encoded = self.frame_index;
        let video_bytes_before = self.segment_bytes;
        let (telemetry, two_pass_report, _) = self.finish_internal()?;
        let (pass1_frames, pass2_frames) = if let Some(ref rep) = two_pass_report {
            (rep.pass1_frames, rep.pass2_frames)
        } else {
            (0, frames_encoded)
        };
        Ok(ContainerEncodeReport {
            container,
            video_codec,
            rate_control,
            profile,
            profile_idc,
            preset,
            sample_bit_depth,
            high_depth_preserved,
            multipass,
            passes_executed: telemetry.passes_executed,
            pass1_width: pass1_dims.map(|(w, _)| w),
            pass1_height: pass1_dims.map(|(_, h)| h),
            pass1_frames,
            pass2_frames,
            frames_encoded,
            target_bitrate_kbps: telemetry.target_bitrate_kbps,
            max_bitrate_kbps: telemetry.max_bitrate_kbps,
            achieved_bitrate_kbps: telemetry.achieved_bitrate_kbps,
            qp_crf,
            cfr,
            fps,
            keyframe_interval_frames,
            video_bytes: video_bytes_before,
        })
    }

    /// Finalize the recording, executing Pass 2 when two-pass VBR is active,
    /// and returning the measured two-pass rate-control summary when applicable.
    pub fn finish_with_two_pass_report(self) -> R<Option<TwoPassReport>> {
        self.finish_internal().map(|(_, report, _)| report)
    }

    /// Finish encoding and return measured pass / bitrate / rate-control telemetry.
    /// When real two-pass VBR is active, executes Pass-2 encoding across all spooled
    /// frames before finalizing the container.
    pub fn finish_with_telemetry(self) -> R<TwoPassTelemetry> {
        self.finish_internal().map(|(telemetry, _, _)| telemetry)
    }

    /// A file source can supply matching audio as each pass-two picture is muxed.
    pub(crate) fn finish_interleaved(
        self,
        mut after_picture: impl FnMut(&mut Self, u64) -> R<()>,
    ) -> R<TwoPassTelemetry> {
        self.finish_internal_with_callback(Some(&mut after_picture))
            .map(|(telemetry, _, _)| telemetry)
    }

    /// Finalize the container and, when content-based waveform auto-sync is enabled
    /// with a reference soundtrack (`audio_auto_sync` + `audio_sync_reference`),
    /// run GCC-PHAT cross-correlation against the reference and apply lossless
    /// offset + drift alignment in place.
    pub fn finish_with_sync_report(
        self,
    ) -> R<Option<disc_library::media_pipeline::audio_sync::AutoSyncEstimate>> {
        self.finish_internal().map(|(_, _, estimate)| estimate)
    }

    fn finish_internal(
        self,
    ) -> R<(
        TwoPassTelemetry,
        Option<TwoPassVbrReport>,
        Option<disc_library::media_pipeline::audio_sync::AutoSyncEstimate>,
    )> {
        self.finish_internal_with_callback(None)
    }

    fn finish_internal_with_callback(
        mut self,
        mut after_picture: Option<&mut dyn FnMut(&mut Self, u64) -> R<()>>,
    ) -> R<(
        TwoPassTelemetry,
        Option<TwoPassVbrReport>,
        Option<disc_library::media_pipeline::audio_sync::AutoSyncEstimate>,
    )> {
        self.flush_av1_encoder()?;
        if !matches!(self.video_coder, VideoCoder::AudioOnly) && self.frame_index == 0 {
            return Err("The movie contains no pictures".into());
        }

        if after_picture.is_some() && self.multipass_staging.is_some() {
            let tp = self.multipass_staging.take().unwrap();
            self.pass_report = Some(self.execute_two_pass_pass2(tp, after_picture.take())?);
        }

        if self.audio_coder.is_some()
            && self.audio_samples_emitted == 0
            && self.input_frames == 0
            && self.input_channels > 0
        {
            let rate = u128::from(self.input_rate.max(48_000));
            let silent_frames = if !self.options.cfr && self.vfr_total_us > 0 {
                ((u128::from(self.vfr_total_us) * rate) / 1_000_000).max(1024) as usize
            } else {
                ((u128::from(self.segment_frames.max(1))
                    * rate
                    * u128::from(self.options.fps.1.max(1)))
                    / u128::from(self.options.fps.0.max(1)))
                .max(1024) as usize
            };
            let silence = vec![0.0f32; silent_frames * self.input_channels];
            self.push_audio(&silence)?;
        }
        let tail_audio = self.encode_audio_packets(&[], true);
        self.write_encoded_audio_packets(tail_audio)?;

        if let (Some(stream), Some(index)) = (
            self.speech_boost_stream.as_mut(),
            self.speech_boost_extra_index,
        ) {
            let tail = stream.flush()?;
            if !tail.is_empty() {
                self.push_extra_audio_internal(index, &tail, None)?;
            }
        }

        let extra_count = self.extra_audio.len();
        for idx in 0..extra_count {
            if self.audio_coder.is_some()
                && self.primary_audio_frames_pushed > 0
                && self.extra_audio[idx].samples_pushed == 0
            {
                self.pad_extra_audio_to_primary_internal(idx)?;
            }
            let extra_channels = self.extra_audio[idx].audio_channels;
            let tail = encode_audio_coder_packets(
                &mut self.extra_audio[idx].coder,
                extra_channels,
                &[],
                true,
            );
            self.write_encoded_extra_audio_packets(idx, tail)?;
        }

        self.execute_two_pass()?;
        let two_pass_report = self.pass_report.take();
        self.hold_picture_over_soundtrack()?;

        let total_video_ms = if matches!(self.video_coder, VideoCoder::AudioOnly) {
            let primary_ms = if self.output_rate > 0 {
                (self.primary_audio_frames_pushed as f64 * 1_000.0) / f64::from(self.output_rate)
            } else {
                0.0
            };
            let extra_ms = self
                .extra_audio
                .iter()
                .map(|t| {
                    if t.output_rate > 0 {
                        (t.samples_pushed as f64 * 1_000.0) / f64::from(t.output_rate)
                    } else {
                        0.0
                    }
                })
                .fold(0.0f64, f64::max);
            primary_ms.max(extra_ms).max(1.0)
        } else if !self.options.cfr && self.vfr_total_us > 0 {
            (self.vfr_total_us as f64) / 1_000.0
        } else {
            (u128::from(self.segment_frames)
                * 1_000
                * u128::from(self.options.fps.1)
                / u128::from(self.options.fps.0.max(1))) as f64
        };

        let telemetry = if let Some(ref rep) = two_pass_report {
            TwoPassTelemetry {
                passes_executed: 2,
                pass1_frames_analyzed: rep.pass1_frames,
                quarter_res_analysis: rep.mode == "quarter_res",
                target_bitrate_kbps: rep.target_bitrate_kbps,
                max_bitrate_kbps: rep.max_bitrate_kbps,
                achieved_bitrate_kbps: rep.pass2_avg_bitrate_kbps,
                peak_1s_bitrate_kbps: rep.pass2_peak_1s_kbps,
                rate_control: RateControlMode::Vbr2Pass,
            }
        } else {
            match &self.video_coder {
                VideoCoder::H264(enc) => TwoPassTelemetry {
                    passes_executed: 1,
                    pass1_frames_analyzed: 0,
                    quarter_res_analysis: false,
                    target_bitrate_kbps: self.options.video_bitrate_kbps,
                    max_bitrate_kbps: self.options.max_bitrate_kbps,
                    achieved_bitrate_kbps: enc.rate_controller().average_bitrate_kbps(),
                    peak_1s_bitrate_kbps: enc.rate_controller().peak_window_kbps,
                    rate_control: enc.rate_controller().mode,
                },
                _ => {
                    let (target_bitrate_kbps, dur_sec) = match &self.video_coder {
                        VideoCoder::Vc3Mezzanine(enc) => {
                            let seconds = if !self.options.cfr && self.vfr_total_us != 0 {
                                self.vfr_total_us as f64 / 1_000_000.0
                            } else {
                                let (n, d) = enc.settings().frame_rate;
                                self.segment_frames as f64 * f64::from(d) / f64::from(n)
                            };
                            (enc.settings().bitrate_mbps.saturating_mul(1000), seconds.max(f64::EPSILON))
                        }
                        _ => (self.options.video_bitrate_kbps, (total_video_ms / 1_000.0).max(0.001)),
                    };
                    let kbps =
                        (((self.segment_bytes as f64) * 8.0) / (dur_sec * 1000.0)).round() as u32;
                    TwoPassTelemetry {
                        passes_executed: 1,
                        pass1_frames_analyzed: 0,
                        quarter_res_analysis: false,
                        target_bitrate_kbps,
                        max_bitrate_kbps: self.options.max_bitrate_kbps,
                        achieved_bitrate_kbps: kbps,
                        peak_1s_bitrate_kbps: kbps,
                        rate_control: RateControlMode::Cqp {
                            qp: self.options.qp_crf,
                        },
                    }
                }
            }
        };

        let final_path = self.segment_path.clone();
        let auto_sync_ref = if self.options.audio_auto_sync {
            self.options
                .audio_sync_reference
                .clone()
                .filter(|p| !p.as_os_str().is_empty())
        } else {
            None
        };
        let container = self.options.container;

        let mut backend = self.backend.take().ok_or("Recording already finished")?;
        if !self.options.cfr && !self.vfr_durations.is_empty() {
            if let MuxBackend::StandardMp4(ref mut writer, _, _, _) = backend {
                writer.set_video_durations(&self.vfr_durations)?;
            }
        }
        if let Err(err) = Self::finalize_backend(backend, total_video_ms) {
            self.abort_marker_session();
            return Err(err);
        }
        self.close_marker_session()?;
        let mut sync_estimate = None;
        if let Some(ref_path) = auto_sync_ref {
            if matches!(container, RecordingContainer::Mp4 | RecordingContainer::HybridMp4) {
                let (estimate, _report) =
                    disc_library::media_pipeline::audio_sync::auto_resync_mp4_from_reference(
                        &final_path,
                        &ref_path,
                        &final_path,
                        true,
                        |_| Ok(()),
                    )?;
                sync_estimate = Some(estimate);
            }
        }
        if let Some(observer) = &mut self.segment_observer {
            observer(None);
        }
        Ok((telemetry, two_pass_report, sync_estimate))
    }

    fn execute_two_pass_pass2(
        &mut self,
        mut tp: MultipassStaging,
        mut after_picture: Option<&mut dyn FnMut(&mut Self, u64) -> R<()>>,
    ) -> R<TwoPassVbrReport> {
        let total_frames = tp.stats.len();
        if total_frames == 0 {
            return Err("Two-pass VBR received no pictures in pass 1".into());
        }
        let fps = tp.pass2_config.fps.max(1);
        let target_kbps = tp.pass2_config.max_bitrate_kbps.filter(|&m| m > 0)
            .map_or(tp.pass2_config.bitrate_kbps, |m| m.min(tp.pass2_config.bitrate_kbps));
        let max_kbps = tp.pass2_config.max_bitrate_kbps;
        let (planned_qps, planned_bits) = MultipassStaging::solve_pass2_schedule(
            &tp.stats,
            target_kbps,
            max_kbps,
            fps,
            tp.pass2_config.qp_min,
            tp.pass2_config.qp_max,
        );

        // Preserve the complexity allocation alongside the measured pass-one rate model.
        let quality_plan = crate::media_pipeline::h264::solve_two_pass_plan(
            &tp.spool.stats,
            f64::from(self.options.fps.0) / f64::from(self.options.fps.1.max(1)),
            target_kbps, max_kbps, self.options.buffer_size_kbps,
            tp.pass2_config.qp_min, tp.pass2_config.qp_max,
        );
        let pass1_total_bits: u64 = tp.stats.iter().map(|s| s.pass1_bits).sum();
        let pass1_avg_bitrate_kbps =
            ((pass1_total_bits.saturating_mul(u64::from(fps))) / (total_frames as u64) / 1000)
                as u32;

        // Read the bounded RAM-to-disk spool and run a fresh Pass-2 H.264 encoder.
        let mut pass2_enc = RealH264Encoder::with_config(tp.pass2_config.clone());
        let pixels = self.options.width * self.options.height;
        let chroma = pixels / 4;
        let mut raw_buf = Vec::new();
        raw_buf.try_reserve_exact(pixels + 2 * chroma).map_err(|e| e.to_string())?;

        // Reset counters before muxing Pass-2 video + interleaved audio into the container backend.
        self.frame_index = self.frame_index.saturating_sub(total_frames as u64);
        self.segment_frames = 0;
        self.segment_bytes = 0;
        // Pass two replays encoded packets, not PCM. Preserve the unpadded
        // primary duration for live picture alignment after the replay.
        self.audio_samples_emitted = 0;
        for ex in &mut self.extra_audio {
            ex.samples_pushed = 0;
            ex.samples_emitted = 0;
        }
        let mut buffered_audio = std::mem::take(&mut tp.buffered_audio);
        buffered_audio.sort_by_key(|p| p.pts_us);
        let mut audio_cursor = 0usize;

        let mut planned_cum_bits = 0.0f64;
        let mut actual_cum_bits = 0.0f64;
        let mut pass2_total_bits = 0u64;
        let mut qp_min_used = 51u8;
        let mut qp_max_used = 0u8;
        let mut win_bits: std::collections::VecDeque<u64> =
            std::collections::VecDeque::with_capacity(fps as usize + 1);
        let mut win_sum = 0u64;
        let mut peak_1s_bits = 0u64;
        let mut per_frame_bytes = Vec::with_capacity(total_frames);
        let mut per_frame_qp = Vec::with_capacity(total_frames);

        for (i, stat) in tp.stats.iter().enumerate() {
            tp.spool.read_frame(i, &mut raw_buf)?;
            let (y_buf, chroma_planes) = raw_buf.split_at(pixels);
            let (u_buf, v_buf) = chroma_planes.split_at(chroma);

            // Closed-loop cumulative bit-error correction around Pass-2 planned QP.
            let mut target_qp = i32::from(planned_qps[i].max(quality_plan[i].planned_qp));
            if i > 0 && planned_cum_bits > 0.0 {
                let err_ratio = (actual_cum_bits / planned_cum_bits).clamp(0.25, 4.0);
                let corr = (4.0 * err_ratio.log2()).round().clamp(-4.0, 6.0) as i32;
                target_qp += corr;
            }
            if let Some(mk) = max_kbps {
                let max_win_bits = u64::from(mk.max(1)) * 1000;
                if !win_bits.is_empty() {
                    let cur_1s = win_sum.saturating_mul(u64::from(fps)) / (win_bits.len() as u64);
                    if cur_1s > max_win_bits {
                        target_qp += 4;
                    }
                }
            }
            let clamped_qp = target_qp.clamp(
                i32::from(tp.pass2_config.qp_min),
                i32::from(tp.pass2_config.qp_max),
            ) as u8;

            let (sample, _) = pass2_enc.try_encode_yuv420p_with_qp(
                &self.topology,
                y_buf,
                u_buf,
                v_buf,
                stat.pts_us,
                stat.force_idr || stat.is_idr || quality_plan[i].force_keyframe,
                Some(clamped_qp),
            )?;
            let frame_bits = (sample.avcc_sample.len() as u64) * 8;
            per_frame_bytes.push(sample.avcc_sample.len());
            per_frame_qp.push(sample.qp_used);
            pass2_total_bits = pass2_total_bits.saturating_add(frame_bits);
            actual_cum_bits += frame_bits as f64;
            planned_cum_bits += planned_bits[i];
            qp_min_used = qp_min_used.min(sample.qp_used);
            qp_max_used = qp_max_used.max(sample.qp_used);
            self.pass_stats.frame_qps.push(sample.qp_used);

            win_bits.push_back(frame_bits);
            win_sum = win_sum.saturating_add(frame_bits);
            while win_bits.len() > fps as usize {
                if let Some(old) = win_bits.pop_front() {
                    win_sum = win_sum.saturating_sub(old);
                }
            }
            if win_sum > peak_1s_bits {
                peak_1s_bits = win_sum;
            }

            self.write_video_sample_to_backend(
                &sample.avcc_sample,
                sample.keyframe,
                stat.pts_us,
                stat.duration_ticks,
            )?;
            if let Some(cb) = after_picture.as_deref_mut() {
                cb(self, i as u64)?;
            }

            while audio_cursor < buffered_audio.len() && buffered_audio[audio_cursor].pts_us <= stat.pts_us
            {
                let pkt = &mut buffered_audio[audio_cursor];
                let data = std::mem::take(&mut pkt.data);
                let frames = pkt.sample_frames;
                let extra_idx = pkt.extra_index;
                audio_cursor += 1;
                if let Some(ei) = extra_idx {
                    self.write_encoded_extra_audio_packets(ei, vec![(data, frames)])?;
                } else {
                    self.write_encoded_audio_packets(vec![(data, frames)])?;
                }
            }
        }

        // Drain any remaining audio packets after the last video frame.
        while audio_cursor < buffered_audio.len() {
            let pkt = &mut buffered_audio[audio_cursor];
            let data = std::mem::take(&mut pkt.data);
            let frames = pkt.sample_frames;
            let extra_idx = pkt.extra_index;
            audio_cursor += 1;
            if let Some(ei) = extra_idx {
                self.write_encoded_extra_audio_packets(ei, vec![(data, frames)])?;
            } else {
                self.write_encoded_audio_packets(vec![(data, frames)])?;
            }
        }

        self.pass_stats.mode = tp.pass2_config.multipass;
        (self.pass_stats.pass1_width, self.pass_stats.pass1_height) = tp.analyzer.pass1_dimensions();
        self.pass_stats.pass1_frames += total_frames as u64;
        self.pass_stats.pass2_frames += total_frames as u64;
        self.pass_stats.total_pass1_complexity += tp.analyzer.total_complexity();
        self.pass_stats.pass2_target_bits += planned_bits.iter().sum::<f64>().round() as u64;
        self.pass_stats.pass2_actual_bits += pass2_total_bits;
        self.pass_stats.max_bitrate_clamps += pass2_enc.multipass_stats().max_bitrate_clamps;
        self.pass_stats.cap_exceeded_frames += pass2_enc.multipass_stats().cap_exceeded_frames;
        self.pass_stats.peak_window_bitrate_kbps = self.pass_stats.peak_window_bitrate_kbps
            .max((peak_1s_bits / 1000) as u32);
        self.video_coder = VideoCoder::H264(pass2_enc);
        let pass2_avg_bitrate_kbps =
            ((pass2_total_bits.saturating_mul(u64::from(fps))) / (total_frames as u64) / 1000)
                as u32;
        let report = TwoPassVbrReport {
            mode: tp.mode.clone(),
            pass1_frames: total_frames as u64,
            pass2_frames: total_frames as u64,
            target_bitrate_kbps: target_kbps,
            max_bitrate_kbps: max_kbps,
            pass1_avg_bitrate_kbps,
            pass2_avg_bitrate_kbps,
            pass2_peak_1s_kbps: (peak_1s_bits / 1000) as u32,
            qp_min_used,
            qp_max_used,
            planned_qps,
            pass1_completed: true,
            pass2_completed: true,
            frames_analyzed: total_frames,
            scene_cuts_detected: tp.spool.stats.iter().filter(|stat| stat.scene_cut).count(),
            min_qp: qp_min_used,
            max_qp: qp_max_used,
            achieved_bitrate_kbps: pass2_avg_bitrate_kbps,
            peak_1s_bitrate_kbps: (peak_1s_bits / 1000) as u32,
            total_video_bytes: pass2_total_bits / 8,
            per_frame_bytes,
            per_frame_qp,
        };
        drop(tp); // removes spool file immediately
        Ok(report)
    }

    /// Give the last segment of the recording its chapters, close its journal,
    /// and stop serving live actions for it. Always clears the active session
    /// even when chapter embedding fails so the global slot cannot stay stuck.
    fn close_marker_session(&mut self) -> R<()> {
        let Some(session) = self.markers.clone() else {
            return Ok(());
        };
        let base_ms = self.segment_base_ms;
        let end_ms = self.marker_clock_ms(base_ms);
        match self.embed_segment_chapters(base_ms, end_ms, true) {
            Ok(written) => {
                let total_written = self.chapters_written + written;
                let stop_res = match session.lock() {
                    Ok(mut held) => held.stop(total_written),
                    Err(_) => Err("The marker session is busy".to_string()),
                };
                self.markers = None;
                crate::live_chapter_markers::clear_if_same(&session);
                stop_res
            }
            Err(err) => {
                self.abort_marker_session();
                Err(err)
            }
        }
    }

    fn finalize_backend(backend: MuxBackend, total_video_ms: f64) -> R<()> {
        match backend {
            MuxBackend::StandardMp4(writer, _, _, _) => writer.finish(),
            MuxBackend::CrashSafeMp4 {
                recorder,
                finalize_to_mp4,
                ..
            } => {
                if finalize_to_mp4 {
                    let summary = recorder.finish()?;
                    debug_assert_eq!(summary.fragments, 0);
                    debug_assert!(summary.tracks.iter().all(|t| t.duration_ms > 0 || t.samples == 0));
                    let _ = summary.dropped_bytes;
                    if let Some(first) = summary.tracks.first() {
                        let _ = first.keyframes;
                    }
                    Ok(())
                } else {
                    let summary = recorder.finish_fragmented()?;
                    debug_assert!(summary.fragments >= 1);
                    Ok(())
                }
            }
            MuxBackend::Matroska(mkv) => mkv.finish(total_video_ms),
            MuxBackend::QuickTime(qt) => qt.finish(),
            MuxBackend::MpegTs(ts) => ts.finish(),
            MuxBackend::Flv(flv) => flv.finish(total_video_ms / 1_000.0),
            MuxBackend::Vc3Elementary(mut file) => {
                file.flush().map_err(|e| format!("VC-3 elementary flush failed: {e}"))
            }
        }
    }
}

impl Drop for ContainerMediaSink {
    fn drop(&mut self) {
        self.abort_marker_session();
    }
}

fn encode_audio_coder_packets(
    coder: &mut AudioCoder,
    audio_channels: usize,
    samples: &[f32],
    finish: bool,
) -> Vec<(Vec<u8>, u32)> {
    let mut out = Vec::new();
    match coder {
        AudioCoder::Aac { stream, .. } => {
            if !samples.is_empty() {
                let pcm_i16: Vec<i16> = samples
                    .iter()
                    .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                    .collect();
                for pkt in stream.push(&pcm_i16) {
                    out.push((pkt.data, pkt.samples_per_channel as u32));
                }
            }
            if finish {
                for pkt in stream.finish() {
                    out.push((pkt.data, pkt.samples_per_channel as u32));
                }
            }
        }
        AudioCoder::Pcm {
            bits_per_sample,
            pending,
            block_frames,
        } => {
            let bps = (*bits_per_sample / 8) as usize;
            let frame_bytes = bps * audio_channels;
            if *bits_per_sample == 24 {
                for &s in samples {
                    let v = (f64::from(s) * 8_388_608.0)
                        .round()
                        .clamp(-8_388_608.0, 8_388_607.0) as i32;
                    let b = v.to_le_bytes();
                    pending.extend_from_slice(&[b[0], b[1], b[2]]);
                }
            } else {
                for &s in samples {
                    let v = (s.clamp(-1.0, 1.0) * 32768.0).round() as i16;
                    pending.extend_from_slice(&v.to_le_bytes());
                }
            }
            let chunk_bytes = *block_frames * frame_bytes;
            while pending.len() >= chunk_bytes && chunk_bytes > 0 {
                let data: Vec<u8> = pending.drain(..chunk_bytes).collect();
                out.push((data, *block_frames as u32));
            }
            if finish && !pending.is_empty() && frame_bytes > 0 {
                let frames = pending.len() / frame_bytes;
                let data: Vec<u8> = pending.drain(..).collect();
                if frames > 0 {
                    out.push((data, frames as u32));
                }
            }
        }
        AudioCoder::Flac(flac) => {
            if !samples.is_empty() {
                out.extend(flac.push_f32(samples));
            }
            if finish {
                if let Some(last) = flac.flush() {
                    out.push(last);
                }
            }
        }
        AudioCoder::Ac3(ac3_enc) => {
            if !samples.is_empty() {
                if let Ok(frames) = ac3_enc.push_f32(samples) {
                    out.extend(frames);
                }
            }
            if finish {
                if let Ok(frames) = ac3_enc.flush() {
                    out.extend(frames);
                }
            }
        }
        AudioCoder::Vorbis(vorbis) => {
            if !samples.is_empty() {
                out.extend(vorbis.push_f32(samples));
            }
            if finish {
                out.extend(vorbis.flush());
            }
        }
    }
    out
}

fn build_frag_audio_track(
    ac: &AudioCoder,
    name: &str,
    output_rate: u32,
    audio_channels: u16,
    language: [u8; 3],
) -> Option<FragTrack> {
    let mut track = match ac {
        AudioCoder::Aac { asc, bitrate_bps, .. } => {
            let esds = build_esds_box(asc, *bitrate_bps);
            FragTrack::sound(*b"mp4a", output_rate, audio_channels, language, &esds)
        }
        AudioCoder::Flac(flac) => {
            let dfla = flac.mp4_dfla_box();
            FragTrack::sound(*b"fLaC", output_rate, audio_channels, language, &dfla)
        }
        AudioCoder::Ac3(ac3_enc) => {
            let sample_ac3 = ac3_enc.header_syncframe();
            let dac3 = build_dac3_box(&sample_ac3);
            FragTrack::sound(*b"ac-3", output_rate, audio_channels, language, &dac3)
        }
        AudioCoder::Pcm { .. } | AudioCoder::Vorbis(_) => return None,
    };
    if !name.trim().is_empty() {
        track.name = name.to_owned();
    }
    Some(track)
}

fn bgra_to_yuv420p_with_color(
    bgra: &[u8],
    w: usize,
    h: usize,
    matrix: u16,
    full_range: bool,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    // ITU-R BT.601 (6/5), BT.2020 (9), or BT.709 (1) luma weights.
    let (kr, kb) = match matrix {
        5 | 6 => (0.299f32, 0.114f32),
        9 => (0.2627f32, 0.0593f32),
        _ => (0.2126f32, 0.0722f32),
    };
    let kg = 1.0 - kr - kb;
    let cb_denom = 2.0 * (1.0 - kb);
    let cr_denom = 2.0 * (1.0 - kr);
    let mut y_plane = vec![0u8; w * h];
    let cw = w / 2;
    let ch = h / 2;
    let mut u_plane = vec![128u8; cw * ch];
    let mut v_plane = vec![128u8; cw * ch];

    for py in 0..h {
        let row = py * w * 4;
        for px in 0..w {
            let p = row + px * 4;
            let b = f32::from(bgra[p]) / 255.0;
            let g = f32::from(bgra[p + 1]) / 255.0;
            let r = f32::from(bgra[p + 2]) / 255.0;
            let y_lin = kr * r + kg * g + kb * b;
            let y_val = if full_range {
                (y_lin * 255.0).round().clamp(0.0, 255.0) as u8
            } else {
                (16.0 + y_lin * 219.0).round().clamp(16.0, 235.0) as u8
            };
            y_plane[py * w + px] = y_val;
        }
    }
    for cy in 0..ch {
        let r0 = (cy * 2) * w * 4;
        let r1 = (cy * 2 + 1) * w * 4;
        for cx in 0..cw {
            let c0 = cx * 2 * 4;
            let c1 = (cx * 2 + 1) * 4;
            let b = (f32::from(bgra[r0 + c0])
                + f32::from(bgra[r0 + c1])
                + f32::from(bgra[r1 + c0])
                + f32::from(bgra[r1 + c1]))
                / (4.0 * 255.0);
            let g = (f32::from(bgra[r0 + c0 + 1])
                + f32::from(bgra[r0 + c1 + 1])
                + f32::from(bgra[r1 + c0 + 1])
                + f32::from(bgra[r1 + c1 + 1]))
                / (4.0 * 255.0);
            let r = (f32::from(bgra[r0 + c0 + 2])
                + f32::from(bgra[r0 + c1 + 2])
                + f32::from(bgra[r1 + c0 + 2])
                + f32::from(bgra[r1 + c1 + 2]))
                / (4.0 * 255.0);
            let y_lin = kr * r + kg * g + kb * b;
            let cb = (b - y_lin) / cb_denom;
            let cr = (r - y_lin) / cr_denom;
            let (u_val, v_val) = if full_range {
                (
                    (128.0 + cb * 255.0).round().clamp(0.0, 255.0) as u8,
                    (128.0 + cr * 255.0).round().clamp(0.0, 255.0) as u8,
                )
            } else {
                (
                    (128.0 + cb * 224.0).round().clamp(16.0, 240.0) as u8,
                    (128.0 + cr * 224.0).round().clamp(16.0, 240.0) as u8,
                )
            };
            u_plane[cy * cw + cx] = u_val;
            v_plane[cy * cw + cx] = v_val;
        }
    }
    (y_plane, u_plane, v_plane)
}

// ---------------------------------------------------------------------------
// ISO BMFF / QuickTime Box Helpers (`mov`, `hybrid_mp4`, `fmp4`)
// ---------------------------------------------------------------------------

fn mp4_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let total = (8 + body.len()) as u32;
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn mp4_full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + body.len());
    inner.push(version);
    inner.push(((flags >> 16) & 0xFF) as u8);
    inner.push(((flags >> 8) & 0xFF) as u8);
    inner.push((flags & 0xFF) as u8);
    inner.extend_from_slice(body);
    mp4_box(fourcc, &inner)
}

fn build_esds_box(asc: &[u8], bitrate_bps: u32) -> Vec<u8> {
    let asc_len = asc.len();
    let dec_specific_total = 2 + asc_len;
    let dec_config_len = 13 + dec_specific_total;
    let es_len = 3 + (2 + dec_config_len) + 3;
    let mut body = Vec::with_capacity(es_len + 4);
    body.push(0x03);
    body.push(es_len as u8);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0x00);
    body.push(0x04);
    body.push(dec_config_len as u8);
    body.push(0x40); // ObjectTypeIndication: Audio ISO/IEC 14496-3
    body.push(0x15); // streamType: AudioStream (5 << 2 | 1)
    body.extend_from_slice(&[0x00, 0x06, 0x00]);
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.push(0x05);
    body.push(asc_len as u8);
    body.extend_from_slice(asc);
    body.push(0x06);
    body.push(0x01);
    body.push(0x02);
    mp4_full_box(b"esds", 0, 0, &body)
}

fn build_dac3_box(header: &[u8]) -> Vec<u8> {
    let mut fscod = 0u8;
    let mut bsid = 8u8;
    let mut bsmod = 0u8;
    let mut acmod = 2u8;
    let mut lfeon = 0u8;
    let mut bit_rate_code = 15u8;
    if header.len() >= 7 && header[0] == 0x0B && header[1] == 0x77 {
        fscod = (header[4] >> 6) & 0x03;
        bit_rate_code = ((header[4] & 0x3F) >> 1).min(18);
        bsid = (header[5] >> 3) & 0x1F;
        bsmod = header[5] & 0x07;
        acmod = (header[6] >> 5) & 0x07;
        let mut bit_pos = 3usize;
        if (acmod & 1) != 0 && acmod != 1 {
            bit_pos += 2;
        }
        if (acmod & 4) != 0 {
            bit_pos += 2;
        }
        if acmod == 2 {
            bit_pos += 2;
        }
        let byte_idx = 6 + (bit_pos / 8);
        let bit_in_byte = 7 - (bit_pos % 8);
        if byte_idx < header.len() {
            lfeon = (header[byte_idx] >> bit_in_byte) & 1;
        }
    }
    let val: u32 = (u32::from(fscod) << 22)
        | (u32::from(bsid) << 17)
        | (u32::from(bsmod) << 14)
        | (u32::from(acmod) << 11)
        | (u32::from(lfeon) << 10)
        | (u32::from(bit_rate_code) << 5);
    let b = val.to_be_bytes();
    mp4_box(b"dac3", &[b[1], b[2], b[3]])
}

fn build_colr_nclx_box(primaries: u16, transfer: u16, matrix: u16, full_range: bool) -> Vec<u8> {
    let mut body = Vec::with_capacity(11);
    body.extend_from_slice(b"nclx");
    body.extend_from_slice(&primaries.to_be_bytes());
    body.extend_from_slice(&transfer.to_be_bytes());
    body.extend_from_slice(&matrix.to_be_bytes());
    body.push(if full_range { 0x80 } else { 0x00 });
    mp4_box(b"colr", &body)
}

fn build_pasp_box(h_spacing: u32, v_spacing: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(8);
    body.extend_from_slice(&h_spacing.max(1).to_be_bytes());
    body.extend_from_slice(&v_spacing.max(1).to_be_bytes());
    mp4_box(b"pasp", &body)
}

fn build_clap_box(width: u32, height: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(32);
    for (num, den) in [(width, 1u32), (height, 1u32), (0, 1u32), (0, 1u32)] {
        body.extend_from_slice(&num.to_be_bytes());
        body.extend_from_slice(&den.to_be_bytes());
    }
    mp4_box(b"clap", &body)
}

fn build_fiel_box(field_order: &str) -> Option<Vec<u8>> {
    match field_order {
        "tff" => Some(mp4_box(b"fiel", &[2, 9])),
        "bff" => Some(mp4_box(b"fiel", &[2, 14])),
        _ => None,
    }
}

fn build_clli_box(max_cll: u16, max_fall: u16) -> Vec<u8> {
    let mut body = Vec::with_capacity(4);
    body.extend_from_slice(&max_cll.to_be_bytes());
    body.extend_from_slice(&max_fall.to_be_bytes());
    mp4_box(b"clli", &body)
}

fn build_frag_video_track(
    codec: [u8; 4],
    config_fourcc: Option<&[u8; 4]>,
    width: u32,
    height: u32,
    timescale: u32,
    language: [u8; 3],
    config_payload: &[u8],
) -> FragTrack {
    let mut entry = Vec::with_capacity(78 + 8 + config_payload.len());
    entry.extend_from_slice(&[0u8; 6]);
    entry.extend_from_slice(&1u16.to_be_bytes());
    entry.extend_from_slice(&[0u8; 16]);
    entry.extend_from_slice(&(width as u16).to_be_bytes());
    entry.extend_from_slice(&(height as u16).to_be_bytes());
    entry.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    entry.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    entry.extend_from_slice(&0u32.to_be_bytes());
    entry.extend_from_slice(&1u16.to_be_bytes());
    entry.extend_from_slice(&[0u8; 32]);
    entry.extend_from_slice(&0x0018u16.to_be_bytes());
    entry.extend_from_slice(&(-1i16).to_be_bytes());
    if let Some(tag) = config_fourcc {
        if !config_payload.is_empty() {
            entry.extend_from_slice(&mp4_box(tag, config_payload));
        }
    }
    FragTrack {
        name: "Picture".into(),
        handler: *b"vide",
        codec,
        timescale,
        media_start: 0,
        start_delay_ms: 0,
        width,
        height,
        language,
        sample_entry: entry,
    }
}

// ---------------------------------------------------------------------------
// Apple QuickTime (`.mov`) & Extended ISO BMFF Writer
// ---------------------------------------------------------------------------

struct QtSample {
    offset: u64,
    size: u32,
    duration: u32,
    keyframe: bool,
}

struct QtAudioTrack {
    name: String,
    language: [u8; 3],
    fourcc: [u8; 4],
    entry: Vec<u8>,
    timescale: u32,
    pcm_bytes_per_frame: Option<u32>,
    samples: Vec<QtSample>,
}

struct QtSubtitleTrack {
    name: String,
    fourcc: [u8; 4],
    handler: [u8; 4],
    entry: Vec<u8>,
    samples: Vec<QtSample>,
}

struct QuickTimeWriter {
    file: File,
    quicktime_brand: bool,
    mdat_size_pos: u64,
    mdat_payload_len: u64,
    width: u32,
    height: u32,
    video_timescale: u32,
    v_fourcc: [u8; 4],
    v_entry: Vec<u8>,
    v_config_range: Option<(usize, usize)>,
    v_samples: Vec<QtSample>,
    a_name: String,
    a_language: [u8; 3],
    a_fourcc: Option<[u8; 4]>,
    a_entry: Vec<u8>,
    a_timescale: u32,
    a_pcm_bytes_per_frame: Option<u32>,
    a_samples: Vec<QtSample>,
    extra_audio: Vec<QtAudioTrack>,
    subtitles: Vec<QtSubtitleTrack>,
    chapters: Vec<MarkerSpan>,
}

fn build_qt_audio_entry(
    quicktime_brand: bool,
    ac: &AudioCoder,
    audio_rate: u32,
    audio_channels: u16,
) -> Option<([u8; 4], Vec<u8>, Option<u32>)> {
    let mut a_entry = Vec::new();
    let mut a_pcm_bytes_per_frame = None;
    let a_fourcc = match ac {
        AudioCoder::Aac { asc, bitrate_bps, .. } => {
            a_entry.extend_from_slice(&[0u8; 6]);
            a_entry.extend_from_slice(&1u16.to_be_bytes());
            a_entry.extend_from_slice(&[0u8; 8]);
            a_entry.extend_from_slice(&audio_channels.to_be_bytes());
            a_entry.extend_from_slice(&16u16.to_be_bytes());
            a_entry.extend_from_slice(&0u16.to_be_bytes());
            a_entry.extend_from_slice(&0u16.to_be_bytes());
            a_entry.extend_from_slice(&(audio_rate << 16).to_be_bytes());
            let esds = build_esds_box(asc, *bitrate_bps);
            let _ = quicktime_brand;
            a_entry.extend_from_slice(&esds);
            *b"mp4a"
        }
        AudioCoder::Pcm { bits_per_sample, .. } => {
            let is_24 = *bits_per_sample >= 24;
            let bps = if is_24 { 24u16 } else { 16u16 };
            let bytes_per_sample = u32::from(bps / 8);
            let bytes_per_frame = bytes_per_sample * u32::from(audio_channels.max(1));
            a_pcm_bytes_per_frame = Some(bytes_per_frame);
            a_entry.extend_from_slice(&[0u8; 6]);
            a_entry.extend_from_slice(&1u16.to_be_bytes());
            if is_24 {
                a_entry.extend_from_slice(&1u16.to_be_bytes());
                a_entry.extend_from_slice(&0u16.to_be_bytes());
                a_entry.extend_from_slice(&0u32.to_be_bytes());
                a_entry.extend_from_slice(&audio_channels.to_be_bytes());
                a_entry.extend_from_slice(&16u16.to_be_bytes());
                a_entry.extend_from_slice(&0u16.to_be_bytes());
                a_entry.extend_from_slice(&0u16.to_be_bytes());
                a_entry.extend_from_slice(&(audio_rate << 16).to_be_bytes());
                a_entry.extend_from_slice(&1u32.to_be_bytes());
                a_entry.extend_from_slice(&bytes_per_sample.to_be_bytes());
                a_entry.extend_from_slice(&bytes_per_frame.to_be_bytes());
                a_entry.extend_from_slice(&bytes_per_sample.to_be_bytes());
                let mut wave = Vec::new();
                wave.extend_from_slice(&mp4_box(b"frma", b"in24"));
                wave.extend_from_slice(&mp4_box(b"enda", &1u16.to_be_bytes()));
                wave.extend_from_slice(&[0, 0, 0, 8, 0, 0, 0, 0]);
                a_entry.extend_from_slice(&mp4_box(b"wave", &wave));
                *b"in24"
            } else {
                a_entry.extend_from_slice(&[0u8; 8]);
                a_entry.extend_from_slice(&audio_channels.to_be_bytes());
                a_entry.extend_from_slice(&16u16.to_be_bytes());
                a_entry.extend_from_slice(&0u16.to_be_bytes());
                a_entry.extend_from_slice(&0u16.to_be_bytes());
                a_entry.extend_from_slice(&(audio_rate << 16).to_be_bytes());
                *b"sowt"
            }
        }
        AudioCoder::Flac(flac) => {
            a_entry.extend_from_slice(&[0u8; 6]);
            a_entry.extend_from_slice(&1u16.to_be_bytes());
            a_entry.extend_from_slice(&[0u8; 8]);
            a_entry.extend_from_slice(&audio_channels.to_be_bytes());
            a_entry.extend_from_slice(&flac.bits_per_sample.to_be_bytes());
            a_entry.extend_from_slice(&0u16.to_be_bytes());
            a_entry.extend_from_slice(&0u16.to_be_bytes());
            a_entry.extend_from_slice(&(audio_rate << 16).to_be_bytes());
            a_entry.extend_from_slice(&flac.mp4_dfla_box());
            *b"fLaC"
        }
        AudioCoder::Ac3(ac3_enc) => {
            a_entry.extend_from_slice(&[0u8; 6]);
            a_entry.extend_from_slice(&1u16.to_be_bytes());
            a_entry.extend_from_slice(&[0u8; 8]);
            a_entry.extend_from_slice(&audio_channels.to_be_bytes());
            a_entry.extend_from_slice(&16u16.to_be_bytes());
            a_entry.extend_from_slice(&0u16.to_be_bytes());
            a_entry.extend_from_slice(&0u16.to_be_bytes());
            a_entry.extend_from_slice(&(audio_rate << 16).to_be_bytes());
            let sample_ac3 = ac3_enc.header_syncframe();
            a_entry.extend_from_slice(&build_dac3_box(&sample_ac3));
            *b"ac-3"
        }
        AudioCoder::Vorbis(_) => return None,
    };
    Some((a_fourcc, a_entry, a_pcm_bytes_per_frame))
}

impl QuickTimeWriter {
    #[allow(clippy::too_many_arguments)]
    fn create(
        mut file: File,
        quicktime_brand: bool,
        options: &ContainerEncodeOptions,
        v_fourcc: [u8; 4],
        v_config: &[u8],
        audio_coder: Option<&AudioCoder>,
        extra_audio_in: &[ExtraAudioTrackState],
        audio_rate: u32,
        audio_channels: u16,
    ) -> R<Self> {
        let ftyp = if quicktime_brand {
            let mut body = Vec::with_capacity(12);
            body.extend_from_slice(b"qt  ");
            body.extend_from_slice(&0x0000_0200u32.to_be_bytes());
            body.extend_from_slice(b"qt  ");
            mp4_box(b"ftyp", &body)
        } else {
            let mut body = Vec::with_capacity(24);
            body.extend_from_slice(b"isom");
            body.extend_from_slice(&0x0000_0200u32.to_be_bytes());
            body.extend_from_slice(b"isom");
            body.extend_from_slice(b"iso2");
            body.extend_from_slice(b"mp41");
            mp4_box(b"ftyp", &body)
        };
        file.write_all(&ftyp).map_err(|e| e.to_string())?;
        // 16-byte extended-size `mdat` header so recordings > 4 GiB never overflow.
        let mdat_size_pos = ftyp.len() as u64;
        file.write_all(&1u32.to_be_bytes()).map_err(|e| e.to_string())?;
        file.write_all(b"mdat").map_err(|e| e.to_string())?;
        file.write_all(&16u64.to_be_bytes()).map_err(|e| e.to_string())?;

        let cfg_box_tag: Option<&[u8; 4]> = match &v_fourcc {
            b"hvc1" => Some(b"hvcC"),
            b"av01" => Some(b"av1C"),
            b"avc1" => Some(b"avcC"),
            b"FFV1" => Some(b"glbl"),
            _ => None,
        };
        let mut v_entry = Vec::with_capacity(110 + v_config.len());
        v_entry.extend_from_slice(&[0u8; 6]);
        v_entry.extend_from_slice(&1u16.to_be_bytes());
        v_entry.extend_from_slice(&[0u8; 16]);
        v_entry.extend_from_slice(&(options.width as u16).to_be_bytes());
        v_entry.extend_from_slice(&(options.height as u16).to_be_bytes());
        v_entry.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        v_entry.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        v_entry.extend_from_slice(&0u32.to_be_bytes());
        v_entry.extend_from_slice(&1u16.to_be_bytes());
        let mut comp_name = [0u8; 32];
        let label = match &v_fourcc {
            b"apco" => Some(Profile422::Proxy.compressor_name()),
            b"apcs" => Some(Profile422::Lt.compressor_name()),
            b"apcn" => Some(Profile422::Standard.compressor_name()),
            b"apch" => Some(Profile422::Hq.compressor_name()),
            _ => None,
        };
        if let Some(name) = label {
            let nb = name.as_bytes();
            let n = nb.len().min(31);
            comp_name[0] = n as u8;
            comp_name[1..1 + n].copy_from_slice(&nb[..n]);
        }
        v_entry.extend_from_slice(&comp_name);
        v_entry.extend_from_slice(&0x0018u16.to_be_bytes());
        v_entry.extend_from_slice(&(-1i16).to_be_bytes());
        let v_config_range = if v_fourcc == *b"AVdh" {
            // DNxHR (VC-3) carries pre-framed ACLR/APRG/ARES QuickTime atoms directly.
            if !v_config.is_empty() {
                let start = v_entry.len();
                v_entry.extend_from_slice(v_config);
                Some((start, v_entry.len()))
            } else {
                None
            }
        } else if let Some(tag) = cfg_box_tag {
            if !v_config.is_empty() {
                let start = v_entry.len();
                v_entry.extend_from_slice(&mp4_box(tag, v_config));
                Some((start, v_entry.len()))
            } else {
                None
            }
        } else {
            None
        };
        if options.write_colr_nclx {
            v_entry.extend_from_slice(&build_colr_nclx_box(
                options.color_primaries,
                options.transfer_characteristics,
                options.matrix_coefficients,
                options.full_range,
            ));
        }
        if options.write_clean_aperture {
            v_entry.extend_from_slice(&build_clap_box(options.width as u32, options.height as u32));
        }
        if let Some(fiel) = build_fiel_box(&options.field_order) {
            v_entry.extend_from_slice(&fiel);
        } else if quicktime_brand && matches!(&v_fourcc, b"apco" | b"apcs" | b"apcn" | b"apch") {
            // QuickTime ProRes progressive tracks carry `fiel(1, 0)` for ingest clarity.
            v_entry.extend_from_slice(&mp4_box(b"fiel", &[1, 0]));
        }
        if options.hdr_metadata_passthrough && matches!(options.transfer_characteristics, 16 | 18) {
            v_entry.extend_from_slice(&build_clli_box(
                options.hdr_nominal_peak_nits,
                options.sdr_white_nits,
            ));
        }
        if options.par != (1, 1) {
            v_entry.extend_from_slice(&build_pasp_box(options.par.0, options.par.1));
        }

        let (a_fourcc, a_entry, a_pcm_bytes_per_frame) = match audio_coder
            .and_then(|ac| build_qt_audio_entry(quicktime_brand, ac, audio_rate, audio_channels))
        {
            Some((fc, ent, bpf)) => (Some(fc), ent, bpf),
            None => (None, Vec::new(), None),
        };
        let mut extra_audio = Vec::with_capacity(extra_audio_in.len());
        for ex in extra_audio_in {
            if let Some((fourcc, entry, pcm_bytes_per_frame)) = build_qt_audio_entry(
                quicktime_brand,
                &ex.coder,
                ex.output_rate,
                ex.audio_channels as u16,
            ) {
                extra_audio.push(QtAudioTrack {
                    name: ex.name.clone(),
                    language: ex.language,
                    fourcc,
                    entry,
                    timescale: ex.output_rate.max(1),
                    pcm_bytes_per_frame,
                    samples: Vec::new(),
                });
            }
        }
        let mut mdat_payload_len = 0u64;
        let mut subtitles = Vec::new();
        for sub in &options.subtitles {
            if sub.cues.is_empty() {
                continue;
            }
            let mut tx3g = Vec::with_capacity(64);
            tx3g.extend_from_slice(&[0u8; 6]);
            tx3g.extend_from_slice(&1u16.to_be_bytes());
            tx3g.extend_from_slice(&0u32.to_be_bytes());
            tx3g.push(1);
            tx3g.push(0xFF);
            tx3g.extend_from_slice(&[0, 0, 0, 0]);
            tx3g.extend_from_slice(&0i16.to_be_bytes());
            tx3g.extend_from_slice(&0i16.to_be_bytes());
            tx3g.extend_from_slice(
                &(sub.height.max(options.height as u32).min(u32::from(i16::MAX as u16)) as i16)
                    .to_be_bytes(),
            );
            tx3g.extend_from_slice(
                &(sub.width.max(options.width as u32).min(u32::from(i16::MAX as u16)) as i16)
                    .to_be_bytes(),
            );
            tx3g.extend_from_slice(&0u16.to_be_bytes());
            tx3g.extend_from_slice(&0u16.to_be_bytes());
            tx3g.extend_from_slice(&1u16.to_be_bytes());
            tx3g.push(0);
            tx3g.push(18);
            tx3g.extend_from_slice(&[255, 255, 255, 255]);
            let mut ftab = Vec::new();
            ftab.extend_from_slice(&1u16.to_be_bytes());
            ftab.extend_from_slice(&1u16.to_be_bytes());
            ftab.push(4);
            ftab.extend_from_slice(b"Sans");
            tx3g.extend_from_slice(&mp4_box(b"ftab", &ftab));

            let mut samples = Vec::new();
            let mut cursor_ms = 0u64;
            for cue in &sub.cues {
                if cue.data.is_empty() {
                    continue;
                }
                if cue.pts_ms > cursor_ms {
                    let gap = (cue.pts_ms - cursor_ms).min(u64::from(u32::MAX)) as u32;
                    let offset = mdat_size_pos + 16 + mdat_payload_len;
                    file.write_all(&[0u8, 0u8]).map_err(|e| e.to_string())?;
                    mdat_payload_len += 2;
                    samples.push(QtSample {
                        offset,
                        size: 2,
                        duration: gap.max(1),
                        keyframe: true,
                    });
                    cursor_ms = cue.pts_ms;
                }
                let offset = mdat_size_pos + 16 + mdat_payload_len;
                file.write_all(&cue.data).map_err(|e| e.to_string())?;
                mdat_payload_len += cue.data.len() as u64;
                let dur = cue.duration_ms.clamp(1, u64::from(u32::MAX)) as u32;
                samples.push(QtSample {
                    offset,
                    size: cue.data.len() as u32,
                    duration: dur,
                    keyframe: true,
                });
                cursor_ms = cursor_ms.saturating_add(u64::from(dur));
            }
            if !samples.is_empty() {
                subtitles.push(QtSubtitleTrack {
                    name: if sub.name.is_empty() {
                        "Subtitles".to_owned()
                    } else {
                        sub.name.clone()
                    },
                    fourcc: *b"tx3g",
                    handler: *b"sbtl",
                    entry: tx3g,
                    samples,
                });
            }
        }

        Ok(Self {
            file,
            quicktime_brand,
            mdat_size_pos,
            mdat_payload_len,
            width: options.width as u32,
            height: options.height as u32,
            video_timescale: if options.cfr { options.fps.0.max(1) } else { 90_000 },
            v_fourcc,
            v_entry,
            v_config_range,
            v_samples: Vec::new(),
            a_name: options.primary_audio_name.clone(),
            a_language: options.primary_audio_language,
            a_fourcc,
            a_entry,
            a_timescale: audio_rate.max(1),
            a_pcm_bytes_per_frame,
            a_samples: Vec::new(),
            extra_audio,
            subtitles,
            chapters: options.chapters.clone(),
        })
    }

    fn write_extra_audio(&mut self, index: usize, data: &[u8], duration: u32) -> R<()> {
        let Some(track) = self.extra_audio.get_mut(index) else {
            return Err(format!("No recording track for audio input {index}"));
        };
        if data.is_empty() {
            return Ok(());
        }
        let offset = self.mdat_size_pos + 16 + self.mdat_payload_len;
        self.file.write_all(data).map_err(|e| e.to_string())?;
        self.mdat_payload_len += data.len() as u64;
        track.samples.push(QtSample {
            offset,
            size: data.len() as u32,
            duration,
            keyframe: true,
        });
        Ok(())
    }

    fn update_video_config(&mut self, cfg_box_tag: &[u8; 4], new_config: &[u8]) {
        if new_config.is_empty() {
            return;
        }
        let replacement = mp4_box(cfg_box_tag, new_config);
        if let Some((start, end)) = self.v_config_range {
            if end <= self.v_entry.len() {
                let new_end = start + replacement.len();
                self.v_entry.splice(start..end, replacement);
                self.v_config_range = Some((start, new_end));
            }
        }
    }

    fn write_video(&mut self, data: &[u8], duration: u32, keyframe: bool) -> R<()> {
        let offset = self.mdat_size_pos + 16 + self.mdat_payload_len;
        self.file.write_all(data).map_err(|e| e.to_string())?;
        self.mdat_payload_len += data.len() as u64;
        self.v_samples.push(QtSample {
            offset,
            size: data.len() as u32,
            duration,
            keyframe,
        });
        Ok(())
    }

    fn write_audio(&mut self, data: &[u8], duration: u32) -> R<()> {
        if self.a_fourcc.is_none() || data.is_empty() {
            return Ok(());
        }
        let offset = self.mdat_size_pos + 16 + self.mdat_payload_len;
        self.file.write_all(data).map_err(|e| e.to_string())?;
        self.mdat_payload_len += data.len() as u64;
        self.a_samples.push(QtSample {
            offset,
            size: data.len() as u32,
            duration,
            keyframe: true,
        });
        Ok(())
    }

    fn finish(mut self) -> R<()> {
        let mdat_total = 16 + self.mdat_payload_len;
        self.file
            .seek(SeekFrom::Start(self.mdat_size_pos + 8))
            .map_err(|e| e.to_string())?;
        self.file
            .write_all(&mdat_total.to_be_bytes())
            .map_err(|e| e.to_string())?;
        self.file.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;

        let has_video = !self.v_samples.is_empty();
        let v_ticks: u64 = self.v_samples.iter().map(|s| u64::from(s.duration)).sum();
        let v_ms = if has_video {
            ((v_ticks.saturating_mul(1000)) / u64::from(self.video_timescale.max(1))) as u32
        } else {
            0
        };
        let a_ticks: u64 = self.a_samples.iter().map(|s| u64::from(s.duration)).sum();
        let a_ms = if self.a_fourcc.is_some() {
            ((a_ticks.saturating_mul(1000)) / u64::from(self.a_timescale.max(1))) as u32
        } else {
            0
        };
        let mut movie_ms = v_ms.max(a_ms);
        for ex in &self.extra_audio {
            if !ex.samples.is_empty() {
                let ex_ticks: u64 = ex.samples.iter().map(|s| u64::from(s.duration)).sum();
                let ex_ms =
                    ((ex_ticks.saturating_mul(1000)) / u64::from(ex.timescale.max(1))) as u32;
                movie_ms = movie_ms.max(ex_ms);
            }
        }

        let mut moov_body = Vec::new();
        let mut mvhd = Vec::with_capacity(96);
        mvhd.extend_from_slice(&0u32.to_be_bytes());
        mvhd.extend_from_slice(&0u32.to_be_bytes());
        mvhd.extend_from_slice(&1000u32.to_be_bytes());
        mvhd.extend_from_slice(&movie_ms.to_be_bytes());
        mvhd.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        mvhd.extend_from_slice(&0x0100u16.to_be_bytes());
        mvhd.extend_from_slice(&[0u8; 10]);
        mvhd.extend_from_slice(&qt_identity_matrix());
        mvhd.extend_from_slice(&[0u8; 24]);
        let mut next_track_id = if has_video { 2u32 } else { 1u32 };
        if self.a_fourcc.is_some() && !self.a_samples.is_empty() {
            next_track_id += 1;
        }
        for ex in &self.extra_audio {
            if !ex.samples.is_empty() {
                next_track_id += 1;
            }
        }
        for sub in &self.subtitles {
            if !sub.samples.is_empty() {
                next_track_id += 1;
            }
        }
        mvhd.extend_from_slice(&next_track_id.to_be_bytes());
        moov_body.extend_from_slice(&mp4_full_box(b"mvhd", 0, 0, &mvhd));

        if has_video {
            moov_body.extend_from_slice(&build_qt_trak(
                1,
                self.quicktime_brand,
                *b"vide",
                "VideoHandler",
                self.width,
                self.height,
                self.video_timescale,
                v_ms,
                *b"eng",
                self.v_fourcc,
                &self.v_entry,
                &self.v_samples,
                None,
            ));
        }

        let mut track_id = if has_video { 2u32 } else { 1u32 };
        if let Some(afourcc) = self.a_fourcc {
            if !self.a_samples.is_empty() {
                moov_body.extend_from_slice(&build_qt_trak(
                    track_id,
                    self.quicktime_brand,
                    *b"soun",
                    &self.a_name,
                    0,
                    0,
                    self.a_timescale,
                    a_ms,
                    self.a_language,
                    afourcc,
                    &self.a_entry,
                    &self.a_samples,
                    self.a_pcm_bytes_per_frame,
                ));
                track_id += 1;
            }
        }
        for ex in &self.extra_audio {
            if ex.samples.is_empty() {
                continue;
            }
            let ex_ticks: u64 = ex.samples.iter().map(|s| u64::from(s.duration)).sum();
            let ex_ms = ((ex_ticks.saturating_mul(1000)) / u64::from(ex.timescale.max(1))) as u32;
            moov_body.extend_from_slice(&build_qt_trak(
                track_id,
                self.quicktime_brand,
                *b"soun",
                &ex.name,
                0,
                0,
                ex.timescale,
                ex_ms,
                ex.language,
                ex.fourcc,
                &ex.entry,
                &ex.samples,
                ex.pcm_bytes_per_frame,
            ));
            track_id += 1;
        }
        for sub in &self.subtitles {
            if sub.samples.is_empty() {
                continue;
            }
            let sub_ms: u32 = sub
                .samples
                .iter()
                .map(|s| s.duration)
                .fold(0u32, u32::saturating_add);
            moov_body.extend_from_slice(&build_qt_trak(
                track_id,
                self.quicktime_brand,
                sub.handler,
                &sub.name,
                self.width,
                self.height,
                1000,
                sub_ms.max(1),
                *b"eng",
                sub.fourcc,
                &sub.entry,
                &sub.samples,
                None,
            ));
            track_id += 1;
        }
        let chapter_list: Vec<&MarkerSpan> = self
            .chapters
            .iter()
            .filter(|m| m.kind == MarkerKind::Chapter)
            .take(255)
            .collect();
        if !chapter_list.is_empty() {
            let mut chpl = Vec::with_capacity(5 + chapter_list.len() * 24);
            chpl.extend_from_slice(&0u32.to_be_bytes());
            chpl.push(chapter_list.len() as u8);
            for ch in &chapter_list {
                let start_100ns = ch.start_ms.saturating_mul(10_000);
                chpl.extend_from_slice(&start_100ns.to_be_bytes());
                let label_bytes = ch.label.as_bytes();
                let n = label_bytes.len().min(255);
                chpl.push(n as u8);
                chpl.extend_from_slice(&label_bytes[..n]);
            }
            let chpl_box = mp4_full_box(b"chpl", 1, 0, &chpl);
            moov_body.extend_from_slice(&mp4_box(b"udta", &chpl_box));
        }

        let moov = mp4_box(b"moov", &moov_body);
        self.file.write_all(&moov).map_err(|e| e.to_string())?;
        self.file.sync_data().map_err(|e| e.to_string())?;
        Ok(())
    }
}

fn qt_identity_matrix() -> [u8; 36] {
    let mut m = [0u8; 36];
    m[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    m[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    m[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    m
}

#[allow(clippy::too_many_arguments)]
fn build_qt_trak(
    track_id: u32,
    quicktime_brand: bool,
    handler: [u8; 4],
    handler_name: &str,
    width: u32,
    height: u32,
    timescale: u32,
    duration_ms: u32,
    language: [u8; 3],
    sample_fourcc: [u8; 4],
    sample_entry: &[u8],
    samples: &[QtSample],
    pcm_bytes_per_frame: Option<u32>,
) -> Vec<u8> {
    let is_sound = handler == *b"soun";
    let mut tkhd = Vec::with_capacity(80);
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&track_id.to_be_bytes());
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&duration_ms.to_be_bytes());
    tkhd.extend_from_slice(&[0u8; 8]);
    tkhd.extend_from_slice(&0u16.to_be_bytes());
    tkhd.extend_from_slice(&if is_sound { 1u16 } else { 0u16 }.to_be_bytes());
    tkhd.extend_from_slice(&if is_sound { 0x0100u16 } else { 0u16 }.to_be_bytes());
    tkhd.extend_from_slice(&0u16.to_be_bytes());
    tkhd.extend_from_slice(&qt_identity_matrix());
    tkhd.extend_from_slice(&(width << 16).to_be_bytes());
    tkhd.extend_from_slice(&(height << 16).to_be_bytes());
    let tkhd_flags = if quicktime_brand { 0x0000_000F } else { 0x0000_0003 };
    let tkhd_box = mp4_full_box(b"tkhd", 0, tkhd_flags, &tkhd);

    let media_ticks: u64 = samples.iter().map(|s| u64::from(s.duration)).sum();
    let mut mdhd = Vec::with_capacity(20);
    mdhd.extend_from_slice(&0u32.to_be_bytes());
    mdhd.extend_from_slice(&0u32.to_be_bytes());
    mdhd.extend_from_slice(&timescale.to_be_bytes());
    mdhd.extend_from_slice(&(media_ticks.min(u64::from(u32::MAX)) as u32).to_be_bytes());
    // The movie media header uses legacy language code 0 for English
    // under the QuickTime brand. ISO BMFF mdhd uses three ISO 639-2
    // letters packed into 15 bits (ISO/IEC 14496-12, section 8.4.2).
    let packed_language = if quicktime_brand {
        0
    } else {
        disc_library::media_pipeline::mp4::pack_iso639_2(&language)
    };
    mdhd.extend_from_slice(&packed_language.to_be_bytes());
    mdhd.extend_from_slice(&0u16.to_be_bytes());
    let mdhd_box = mp4_full_box(b"mdhd", 0, 0, &mdhd);

    let mut hdlr = Vec::with_capacity(24 + handler_name.len());
    // QuickTime uses component_type `mhlr` ("media handler"); ISO BMFF uses 0.
    if quicktime_brand {
        hdlr.extend_from_slice(b"mhlr");
    } else {
        hdlr.extend_from_slice(&0u32.to_be_bytes());
    }
    hdlr.extend_from_slice(&handler);
    hdlr.extend_from_slice(&[0u8; 12]);
    if quicktime_brand {
        // QuickTime Pascal-style or NUL-terminated component name
        hdlr.push(handler_name.len() as u8);
        hdlr.extend_from_slice(handler_name.as_bytes());
    } else {
        hdlr.extend_from_slice(handler_name.as_bytes());
        hdlr.push(0);
    }
    let hdlr_box = mp4_full_box(b"hdlr", 0, 0, &hdlr);

    let mhd = if is_sound {
        mp4_full_box(b"smhd", 0, 0, &[0u8; 4])
    } else if handler == *b"vide" {
        mp4_full_box(b"vmhd", 0, 1, &[0u8; 8])
    } else {
        mp4_full_box(b"nmhd", 0, 0, &[])
    };

    let dref_child = if quicktime_brand {
        mp4_full_box(b"alis", 0, 1, &[])
    } else {
        mp4_full_box(b"url ", 0, 1, &[])
    };
    let mut dref = Vec::with_capacity(4 + dref_child.len());
    dref.extend_from_slice(&1u32.to_be_bytes());
    dref.extend_from_slice(&dref_child);
    let mut dinf = mp4_box(b"dinf", &mp4_full_box(b"dref", 0, 0, &dref));
    if quicktime_brand {
        // QuickTime also carries a `dhlr` (`alis`) handler inside `minf`.
        let mut dhlr = Vec::new();
        dhlr.extend_from_slice(b"dhlr");
        dhlr.extend_from_slice(b"alis");
        dhlr.extend_from_slice(&[0u8; 12]);
        dhlr.push(11);
        dhlr.extend_from_slice(b"DataHandler");
        let mut minf_d = mp4_full_box(b"hdlr", 0, 0, &dhlr);
        minf_d.extend_from_slice(&dinf);
        dinf = minf_d;
    }

    let entry_box = mp4_box(&sample_fourcc, sample_entry);
    let mut stsd = Vec::with_capacity(4 + entry_box.len());
    stsd.extend_from_slice(&1u32.to_be_bytes());
    stsd.extend_from_slice(&entry_box);
    let stsd_box = mp4_full_box(b"stsd", 0, 0, &stsd);

    let (stts_box, stsc_box, stsz_box, co64_box) = if let Some(bpf) = pcm_bytes_per_frame {
        // Uncompressed QuickTime PCM (`sowt` / `in24`): every PCM audio frame is 1 QuickTime sample
        // of size `bpf` and duration `1` tick at `timescale = sample_rate`, with one chunk per block!
        let total_frames: u32 = samples.iter().map(|s| s.duration).sum();
        let mut stts = Vec::with_capacity(12);
        stts.extend_from_slice(&1u32.to_be_bytes());
        stts.extend_from_slice(&total_frames.to_be_bytes());
        stts.extend_from_slice(&1u32.to_be_bytes());

        let mut stsc_entries = Vec::new();
        let mut idx = 0usize;
        while idx < samples.len() {
            let chunk_no = (idx + 1) as u32;
            let spc = samples[idx].duration;
            stsc_entries.extend_from_slice(&chunk_no.to_be_bytes());
            stsc_entries.extend_from_slice(&spc.to_be_bytes());
            stsc_entries.extend_from_slice(&1u32.to_be_bytes());
            idx += 1;
            while idx < samples.len() && samples[idx].duration == spc {
                idx += 1;
            }
        }
        let mut stsc = Vec::with_capacity(4 + stsc_entries.len());
        stsc.extend_from_slice(&((stsc_entries.len() / 12) as u32).to_be_bytes());
        stsc.extend_from_slice(&stsc_entries);

        let mut stsz = Vec::with_capacity(8);
        stsz.extend_from_slice(&bpf.to_be_bytes());
        stsz.extend_from_slice(&total_frames.to_be_bytes());

        let mut co64 = Vec::with_capacity(4 + samples.len() * 8);
        co64.extend_from_slice(&(samples.len() as u32).to_be_bytes());
        for s in samples {
            co64.extend_from_slice(&s.offset.to_be_bytes());
        }
        (
            mp4_full_box(b"stts", 0, 0, &stts),
            mp4_full_box(b"stsc", 0, 0, &stsc),
            mp4_full_box(b"stsz", 0, 0, &stsz),
            mp4_full_box(b"co64", 0, 0, &co64),
        )
    } else {
        // Packetized media (`avc1`, `hvc1`, `mp4a`, `fLaC`, `ac-3`): 1 sample per chunk.
        let mut stts_entries = Vec::new();
        let mut at = 0usize;
        while at < samples.len() {
            let mut end = at + 1;
            while end < samples.len() && samples[end].duration == samples[at].duration {
                end += 1;
            }
            stts_entries.extend_from_slice(&((end - at) as u32).to_be_bytes());
            stts_entries.extend_from_slice(&samples[at].duration.to_be_bytes());
            at = end;
        }
        let mut stts = Vec::with_capacity(4 + stts_entries.len());
        stts.extend_from_slice(&((stts_entries.len() / 8) as u32).to_be_bytes());
        stts.extend_from_slice(&stts_entries);

        let mut stsc = Vec::with_capacity(16);
        stsc.extend_from_slice(&1u32.to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());

        let mut stsz = Vec::with_capacity(8 + samples.len() * 4);
        stsz.extend_from_slice(&0u32.to_be_bytes());
        stsz.extend_from_slice(&(samples.len() as u32).to_be_bytes());
        for s in samples {
            stsz.extend_from_slice(&s.size.to_be_bytes());
        }

        let mut co64 = Vec::with_capacity(4 + samples.len() * 8);
        co64.extend_from_slice(&(samples.len() as u32).to_be_bytes());
        for s in samples {
            co64.extend_from_slice(&s.offset.to_be_bytes());
        }
        (
            mp4_full_box(b"stts", 0, 0, &stts),
            mp4_full_box(b"stsc", 0, 0, &stsc),
            mp4_full_box(b"stsz", 0, 0, &stsz),
            mp4_full_box(b"co64", 0, 0, &co64),
        )
    };

    let mut stbl = Vec::new();
    stbl.extend_from_slice(&stsd_box);
    stbl.extend_from_slice(&stts_box);
    if !is_sound && samples.iter().any(|s| !s.keyframe) {
        let keys: Vec<u32> = samples
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.keyframe.then_some((i + 1) as u32))
            .collect();
        let mut stss = Vec::with_capacity(4 + keys.len() * 4);
        stss.extend_from_slice(&(keys.len() as u32).to_be_bytes());
        for k in keys {
            stss.extend_from_slice(&k.to_be_bytes());
        }
        stbl.extend_from_slice(&mp4_full_box(b"stss", 0, 0, &stss));
    }
    stbl.extend_from_slice(&stsc_box);
    stbl.extend_from_slice(&stsz_box);
    stbl.extend_from_slice(&co64_box);

    let mut minf = Vec::new();
    minf.extend_from_slice(&mhd);
    minf.extend_from_slice(&dinf);
    minf.extend_from_slice(&mp4_box(b"stbl", &stbl));

    let mut mdia = Vec::new();
    mdia.extend_from_slice(&mdhd_box);
    mdia.extend_from_slice(&hdlr_box);
    mdia.extend_from_slice(&mp4_box(b"minf", &minf));

    let mut trak = Vec::new();
    trak.extend_from_slice(&tkhd_box);
    trak.extend_from_slice(&mp4_box(b"mdia", &mdia));
    mp4_box(b"trak", &trak)
}

// ---------------------------------------------------------------------------
// EBML Matroska v4 Writer (`.mkv`)
// ---------------------------------------------------------------------------

struct MatroskaCue {
    pts_ms: u64,
    cluster_rel_pos: u64,
}

struct MatroskaWriter {
    file: File,
    segment_size_pos: u64,
    segment_data_start: u64,
    duration_float_pos: u64,
    has_audio: bool,
    primary_audio_track_num: usize,
    extra_audio_track_numbers: Vec<usize>,
    subtitle_blocks: Vec<(usize, u64, Vec<u8>)>,
    chapters: Vec<MarkerSpan>,
    cluster_open: bool,
    cluster_start_ms: u64,
    cluster_buf: Vec<u8>,
    cues: Vec<MatroskaCue>,
    precision_timebase: bool,
    max_packet_end_ns: u64,
    previous_video_ns: Option<u64>,
}

fn push_ebml_audio_track(
    tracks_body: &mut Vec<u8>,
    track_number: u64,
    ac: &AudioCoder,
    audio_rate: u32,
    audio_channels: u16,
    language: [u8; 3],
    name: &str,
) {
    let mut a_track = Vec::new();
    ebml_push_uint(&mut a_track, 0xD7, track_number); // TrackNumber
    ebml_push_uint(&mut a_track, 0x73C5, track_number); // TrackUID
    ebml_push_uint(&mut a_track, 0x83, 2); // TrackType = 2 (audio)
    if language.iter().all(u8::is_ascii_lowercase) {
        ebml_push_bytes(&mut a_track, 0x22B59C, &language);
    }
    if !name.trim().is_empty() {
        ebml_push_bytes(&mut a_track, 0x536E, name.as_bytes());
    }
    let mut bit_depth_opt = None;
    match ac {
        AudioCoder::Aac { asc, .. } => {
            ebml_push_bytes(&mut a_track, 0x86, b"A_AAC");
            ebml_push_bytes(&mut a_track, 0x63A2, asc);
        }
        AudioCoder::Pcm { bits_per_sample, .. } => {
            ebml_push_bytes(&mut a_track, 0x86, b"A_PCM/INT/LIT");
            bit_depth_opt = Some(*bits_per_sample);
        }
        AudioCoder::Flac(flac) => {
            ebml_push_bytes(&mut a_track, 0x86, b"A_FLAC");
            ebml_push_bytes(&mut a_track, 0x63A2, &flac.mkv_codec_private());
            bit_depth_opt = Some(flac.bits_per_sample);
        }
        AudioCoder::Ac3(_) => {
            ebml_push_bytes(&mut a_track, 0x86, b"A_AC3");
        }
        AudioCoder::Vorbis(vorbis) => {
            ebml_push_bytes(&mut a_track, 0x86, b"A_VORBIS");
            ebml_push_bytes(&mut a_track, 0x63A2, vorbis.codec_private());
        }
    }
    let mut a_settings = Vec::new();
    a_settings.extend_from_slice(&[0xB5, 0x88]); // SamplingFrequency (f64)
    a_settings.extend_from_slice(&f64::from(audio_rate).to_be_bytes());
    ebml_push_uint(&mut a_settings, 0x9F, u64::from(audio_channels.max(1)));
    if let Some(bd) = bit_depth_opt {
        ebml_push_uint(&mut a_settings, 0x6264, u64::from(bd));
    }
    a_track.extend_from_slice(&ebml_elem(0xE1, &a_settings));
    tracks_body.extend_from_slice(&ebml_elem(0xAE, &a_track));
}

impl MatroskaWriter {
    #[allow(clippy::too_many_arguments)]
    fn create(
        mut file: File,
        options: &ContainerEncodeOptions,
        v_fourcc: [u8; 4],
        v_config: &[u8],
        audio_coder: Option<&AudioCoder>,
        extra_audio: &[ExtraAudioTrackState],
        audio_rate: u32,
        audio_channels: u16,
        precision_timebase: bool,
    ) -> R<Self> {

        // 1. EBML Header (0x1A45DFA3)
        let mut ebml_body = Vec::new();
        ebml_push_uint(&mut ebml_body, 0x4286, 1); // EBMLVersion = 1
        ebml_push_uint(&mut ebml_body, 0x42F7, 1); // EBMLReadVersion = 1
        ebml_push_uint(&mut ebml_body, 0x42F2, 4); // EBMLMaxIDLength = 4
        ebml_push_uint(&mut ebml_body, 0x42F3, 8); // EBMLMaxSizeLength = 8
        // WebM is the Matroska profile with its own document type; everything
        // else that reaches this writer is written as Matroska.
        let doc_type: &[u8] = if options.container == RecordingContainer::WebM {
            b"webm"
        } else {
            b"matroska"
        };
        ebml_push_bytes(&mut ebml_body, 0x4282, doc_type); // DocType
        ebml_push_uint(&mut ebml_body, 0x4287, 4); // DocTypeVersion = 4
        ebml_push_uint(&mut ebml_body, 0x4285, 2); // DocTypeReadVersion = 2
        let ebml_hdr = ebml_elem(0x1A45_DFA3, &ebml_body);
        file.write_all(&ebml_hdr).map_err(|e| e.to_string())?;

        // 2. Segment (0x18538067) with 8-byte unknown size during recording (crash-tolerant)
        file.write_all(&0x1853_8067u32.to_be_bytes())
            .map_err(|e| e.to_string())?;
        let segment_size_pos = ebml_hdr.len() as u64 + 4;
        file.write_all(&0x01FF_FFFF_FFFF_FFFFu64.to_be_bytes())
            .map_err(|e| e.to_string())?;
        let segment_data_start = segment_size_pos + 8;

        // 3. Info (0x1549A966): TimestampScale = 1_000_000 ns (1 ms), Duration = 8-byte f64 placeholder.
        // Omit provenance elements so Matroska and WebM outputs stay strictly playback-only.
        let mut info_body = Vec::new();
        ebml_push_uint(&mut info_body, 0x2AD7B1, if precision_timebase { 1 } else { 1_000_000 });
        // Duration (0x4489): 2-byte ID + 1-byte VINT size `0x88` + 8-byte f64
        let duration_rel_in_info = info_body.len() + 3;
        info_body.extend_from_slice(&[0x44, 0x89, 0x88]);
        info_body.extend_from_slice(&0.0f64.to_be_bytes());
        let info_hdr_prefix = 4 + ebml_vint_len(info_body.len());
        let duration_float_pos = segment_data_start + (info_hdr_prefix + duration_rel_in_info) as u64;
        let info_elem = ebml_elem(0x1549_A966, &info_body);
        file.write_all(&info_elem).map_err(|e| e.to_string())?;

        // 4. Tracks (0x1654AE6B)
        let mut tracks_body = Vec::new();
        let has_video = options.width > 0 && options.height > 0;
        let mut next_track_num = 1usize;
        if has_video {
            // Track 1: Video
            let mut v_track = Vec::new();
            ebml_push_uint(&mut v_track, 0xD7, 1); // TrackNumber = 1
            ebml_push_uint(&mut v_track, 0x73C5, 1); // TrackUID = 1
            ebml_push_uint(&mut v_track, 0x83, 1); // TrackType = 1 (video)
            let default_dur_ns =
                (1_000_000_000u64 * u64::from(options.fps.1.max(1))) / u64::from(options.fps.0.max(1));
            ebml_push_uint(&mut v_track, 0x23E383, default_dur_ns);
            let is_uncompressed = matches!(
                &v_fourcc,
                b"b64a" | b"v210" | b"P016" | b"Y216" | b"Y416"
            );
            let (codec_id, mkv_private): (&[u8], Vec<u8>) = if v_fourcc == *b"vp08" {
                (b"V_VP8", v_config.to_vec())
            } else if v_fourcc == *b"av01" {
                (b"V_AV1", v_config.to_vec())
            } else if v_fourcc == *b"hvc1" {
                (b"V_MPEGH/ISO/HEVC", v_config.to_vec())
            } else if is_uncompressed {
                (b"V_UNCOMPRESSED", v_config.to_vec())
            } else if v_fourcc == *b"FFV1" {
                (b"V_FFV1", v_config.to_vec())
            } else if v_fourcc == *b"jpeg" {
                (b"V_MJPEG", Vec::new())
            } else if matches!(&v_fourcc, b"apco" | b"apcs" | b"apcn" | b"apch" | b"ap4h" | b"ap4x") {
                // Standard 86-byte QuickTime ImageDescription for Matroska `V_QUICKTIME` ProRes.
                let mut img_desc = Vec::with_capacity(86);
                img_desc.extend_from_slice(&86u32.to_be_bytes());
                img_desc.extend_from_slice(&v_fourcc);
                img_desc.extend_from_slice(&[0u8; 6]);
                img_desc.extend_from_slice(&1u16.to_be_bytes());
                img_desc.extend_from_slice(&0u16.to_be_bytes());
                img_desc.extend_from_slice(&0u16.to_be_bytes());
                img_desc.extend_from_slice(&[0u8; 4]); // unspecified QuickTime vendor (no provenance)
                img_desc.extend_from_slice(&0u32.to_be_bytes());
                img_desc.extend_from_slice(&0x0000_0200u32.to_be_bytes());
                img_desc.extend_from_slice(&(options.width as u16).to_be_bytes());
                img_desc.extend_from_slice(&(options.height as u16).to_be_bytes());
                img_desc.extend_from_slice(&0x0048_0000u32.to_be_bytes());
                img_desc.extend_from_slice(&0x0048_0000u32.to_be_bytes());
                img_desc.extend_from_slice(&0u32.to_be_bytes());
                img_desc.extend_from_slice(&1u16.to_be_bytes());
                let mut name = [0u8; 32];
                let label = match &v_fourcc {
                    b"apco" => b"ProRes 422 Proxy".as_slice(),
                    b"apcs" => b"ProRes 422 LT".as_slice(),
                    b"apch" => b"ProRes 422 HQ".as_slice(),
                    b"ap4h" => b"ProRes 4444".as_slice(),
                    b"ap4x" => b"ProRes 4444 XQ".as_slice(),
                    _ => b"ProRes 422".as_slice(),
                };
                name[0] = label.len() as u8;
                name[1..1 + label.len()].copy_from_slice(label);
                img_desc.extend_from_slice(&name);
                img_desc.extend_from_slice(&0x0018u16.to_be_bytes());
                img_desc.extend_from_slice(&(-1i16).to_be_bytes());
                (b"V_QUICKTIME", img_desc)
            } else if matches!(&v_fourcc, b"AVdn" | b"AVdh") {
                let bih = if v_config.len() >= 40 && &v_config[16..20] == &v_fourcc {
                    v_config.to_vec()
                } else {
                    let mut bih = vec![0u8; 40];
                    bih[0..4].copy_from_slice(&40u32.to_le_bytes());
                    bih[4..8].copy_from_slice(&(options.width as i32).to_le_bytes());
                    bih[8..12].copy_from_slice(&(options.height as i32).to_le_bytes());
                    bih[12..14].copy_from_slice(&1u16.to_le_bytes());
                    bih[14..16].copy_from_slice(&24u16.to_le_bytes());
                    bih[16..20].copy_from_slice(&v_fourcc);
                    bih
                };
                (b"V_MS/VFW/FOURCC", bih)
            } else {
                (b"V_MPEG4/ISO/AVC", v_config.to_vec())
            };
            ebml_push_bytes(&mut v_track, 0x86, codec_id);
            if !mkv_private.is_empty() {
                ebml_push_bytes(&mut v_track, 0x63A2, &mkv_private); // CodecPrivate
            }
            let mut v_settings = Vec::new();
            ebml_push_uint(&mut v_settings, 0xB0, options.width as u64); // PixelWidth
            ebml_push_uint(&mut v_settings, 0xBA, options.height as u64); // PixelHeight
            if is_uncompressed {
                ebml_push_bytes(&mut v_settings, 0x2EB524, &v_fourcc); // UncompressedFourCC
            }
            if options.write_colr_nclx {
                let mut colour = Vec::new();
                ebml_push_uint(&mut colour, 0x55B1, u64::from(options.matrix_coefficients));
                if options.video_bit_depth > 8 {
                    ebml_push_uint(&mut colour, 0x55B2, u64::from(options.video_bit_depth));
                }
                ebml_push_uint(&mut colour, 0x55B9, if options.full_range { 2 } else { 1 });
                ebml_push_uint(&mut colour, 0x55BA, u64::from(options.transfer_characteristics));
                ebml_push_uint(&mut colour, 0x55BB, u64::from(options.color_primaries));
                v_settings.extend_from_slice(&ebml_elem(0x55B0, &colour));
            }
            v_track.extend_from_slice(&ebml_elem(0xE0, &v_settings));
            tracks_body.extend_from_slice(&ebml_elem(0xAE, &v_track));
            next_track_num = 2;
        }

        // Primary Audio (Track 2 with video, or Track 1 for audio-only)
        let mut has_audio = false;
        let primary_audio_track_num = next_track_num;
        if let Some(ac) = audio_coder {
            push_ebml_audio_track(
                &mut tracks_body,
                next_track_num as u64,
                ac,
                audio_rate,
                audio_channels,
                options.primary_audio_language,
                &options.primary_audio_name,
            );
            next_track_num = next_track_num.saturating_add(1);
            has_audio = true;
        }
        let mut extra_audio_track_numbers = Vec::with_capacity(extra_audio.len());
        for ex in extra_audio {
            push_ebml_audio_track(
                &mut tracks_body,
                next_track_num as u64,
                &ex.coder,
                ex.output_rate,
                ex.audio_channels as u16,
                ex.language,
                &ex.name,
            );
            extra_audio_track_numbers.push(next_track_num);
            next_track_num = next_track_num.saturating_add(1);
        }
        let mut subtitle_blocks = Vec::new();
        if options.container == RecordingContainer::Matroska {
            for sub in &options.subtitles {
                if sub.cues.is_empty() {
                    continue;
                }
                let mut s_track = Vec::new();
                ebml_push_uint(&mut s_track, 0xD7, next_track_num as u64);
                ebml_push_uint(&mut s_track, 0x73C5, next_track_num as u64);
                ebml_push_uint(&mut s_track, 0x83, 17); // TrackType = 17 (subtitle)
                if sub.language.iter().all(u8::is_ascii_lowercase) {
                    ebml_push_bytes(&mut s_track, 0x22B59C, &sub.language);
                }
                if !sub.name.trim().is_empty() {
                    ebml_push_bytes(&mut s_track, 0x536E, sub.name.as_bytes());
                }
                let codec_id: &[u8] = if sub.codec == "mp4s" {
                    b"S_VOBSUB"
                } else {
                    b"S_TEXT/UTF8"
                };
                ebml_push_bytes(&mut s_track, 0x86, codec_id);
                tracks_body.extend_from_slice(&ebml_elem(0xAE, &s_track));
                for cue in &sub.cues {
                    if !cue.data.is_empty() {
                        let payload = if sub.codec == "mp4s" {
                            cue.data.clone()
                        } else if cue.data.len() >= 2 {
                            let len = u16::from_be_bytes([cue.data[0], cue.data[1]]) as usize;
                            if 2 + len <= cue.data.len() && len > 0 {
                                cue.data[2..2 + len].to_vec()
                            } else {
                                cue.data.clone()
                            }
                        } else {
                            cue.data.clone()
                        };
                        subtitle_blocks.push((next_track_num, cue.pts_ms, payload));
                    }
                }
                next_track_num = next_track_num.saturating_add(1);
            }
        }
        let tracks_elem = ebml_elem(0x1654_AE6B, &tracks_body);
        file.write_all(&tracks_elem).map_err(|e| e.to_string())?;
        file.sync_data().map_err(|e| e.to_string())?;

        Ok(Self {
            file,
            segment_size_pos,
            segment_data_start,
            duration_float_pos,
            has_audio,
            primary_audio_track_num,
            extra_audio_track_numbers,
            subtitle_blocks,
            chapters: options.chapters.clone(),
            cluster_open: false,
            cluster_start_ms: 0,
            cluster_buf: Vec::new(),
            cues: Vec::new(),
            precision_timebase,
            max_packet_end_ns: 0,
            previous_video_ns: None,
        })
    }

    fn flush_cluster(&mut self) -> R<()> {
        if !self.cluster_open || self.cluster_buf.is_empty() {
            return Ok(());
        }
        let cluster_elem = ebml_elem(0x1F43_B675, &self.cluster_buf);
        self.file.write_all(&cluster_elem).map_err(|e| e.to_string())?;
        self.file.sync_data().map_err(|e| e.to_string())?;
        self.cluster_buf.clear();
        self.cluster_open = false;
        Ok(())
    }

    fn ensure_cluster(&mut self, pts_ms: u64, force_new_for_keyframe: bool) -> R<()> {
        let rel = pts_ms as i64 - self.cluster_start_ms as i64;
        if self.cluster_open
            && (force_new_for_keyframe
                || !(-30_000..=30_000).contains(&rel)
                || rel >= 1_000
                || self.cluster_buf.len() >= 256 * 1024)
        {
            self.flush_cluster()?;
        }
        if !self.cluster_open {
            let pos = self.file.stream_position().map_err(|e| e.to_string())?;
            self.cluster_start_ms = pts_ms;
            self.cluster_buf.clear();
            ebml_push_uint(&mut self.cluster_buf, 0xE7, pts_ms); // Cluster Timestamp
            self.cluster_open = true;
            if force_new_for_keyframe {
                self.cues.push(MatroskaCue {
                    pts_ms,
                    cluster_rel_pos: pos.saturating_sub(self.segment_data_start),
                });
            }
        }
        Ok(())
    }

    fn write_simple_block(&mut self, track_num: usize, pts_ms: u64, keyframe: bool, payload: &[u8]) {
        let rel = (pts_ms as i64 - self.cluster_start_ms as i64).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        // SimpleBlock track IDs are variable-width EBML integers.
        let mut block = Vec::with_capacity(ebml_vint_len(track_num) + 3 + payload.len());
        ebml_write_size(&mut block, track_num);
        block.extend_from_slice(&rel.to_be_bytes());
        block.push(if keyframe { 0x80 } else { 0x00 });
        block.extend_from_slice(payload);
        self.cluster_buf.extend_from_slice(&ebml_elem(0xA3, &block));
    }

    fn write_video(&mut self, sample: &[u8], pts_ms: u64, keyframe: bool) -> R<()> {
        self.ensure_cluster(pts_ms, keyframe)?;
        self.write_simple_block(1, pts_ms, keyframe, sample);
        Ok(())
    }

    fn write_audio(&mut self, sample: &[u8], pts_ms: u64) -> R<()> {
        if !self.has_audio || sample.is_empty() {
            return Ok(());
        }
        self.ensure_cluster(pts_ms, false)?;
        self.write_simple_block(self.primary_audio_track_num, pts_ms, true, sample);
        Ok(())
    }

    fn write_extra_audio(&mut self, extra_index: usize, sample: &[u8], pts_ms: u64) -> R<()> {
        let Some(&track_num) = self.extra_audio_track_numbers.get(extra_index) else {
            return Err(format!("No recording track for audio input {extra_index}"));
        };
        if sample.is_empty() {
            return Ok(());
        }
        self.ensure_cluster(pts_ms, false)?;
        self.write_simple_block(track_num, pts_ms, true, sample);
        Ok(())
    }

    fn write_timed_packet(&mut self, track: usize, packet: TimedPacket<'_>) -> R<()> {
        if !self.precision_timebase {
            return Err("Timed packets require a nanosecond Matroska timebase".into());
        }
        if packet.data.is_empty() || packet.duration_ns == 0 {
            return Err("Timed packet requires data and positive duration".into());
        }
        let end = packet.pts_ns.checked_add(packet.duration_ns).ok_or("Packet end overflow")?;
        self.max_packet_end_ns = self.max_packet_end_ns.max(end);
        // Each packet starts a cluster so the signed 16-bit Block timestamp is
        // exactly zero. This preserves arbitrary nanosecond PTS without rounding.
        self.flush_cluster()?;
        self.ensure_cluster(packet.pts_ns, track == 1 && packet.keyframe)?;
        let mut block = Vec::with_capacity(ebml_vint_len(track) + 3 + packet.data.len());
        ebml_write_size(&mut block, track);
        block.extend_from_slice(&0i16.to_be_bytes());
        block.push(0); // Block reserves the SimpleBlock keyframe flag.
        block.extend_from_slice(packet.data);
        let mut group = ebml_elem(0xA1, &block);
        ebml_push_uint(&mut group, 0x9B, packet.duration_ns);
        if !packet.keyframe {
            let previous = self.previous_video_ns.ok_or("Dependent frame has no reference")?;
            let delta = i64::try_from(i128::from(previous) - i128::from(packet.pts_ns))
                .map_err(|_| "Reference timestamp overflow")?;
            ebml_push_bytes(&mut group, 0xFB, &delta.to_be_bytes());
        }
        if track == 1 { self.previous_video_ns = Some(packet.pts_ns); }
        self.cluster_buf.extend_from_slice(&ebml_elem(0xA0, &group));
        Ok(())
    }

    fn finish(mut self, duration_ms: f64) -> R<()> {
        let subtitle_blocks = std::mem::take(&mut self.subtitle_blocks);
        for (track_num, pts_ms, payload) in subtitle_blocks {
            self.ensure_cluster(pts_ms, false)?;
            self.write_simple_block(track_num, pts_ms, true, &payload);
        }
        self.flush_cluster()?;

        let chapter_list: Vec<&MarkerSpan> = self
            .chapters
            .iter()
            .filter(|m| m.kind == MarkerKind::Chapter)
            .collect();
        if !chapter_list.is_empty() {
            let mut edition = Vec::new();
            for (idx, ch) in chapter_list.iter().enumerate() {
                let mut atom = Vec::new();
                ebml_push_uint(&mut atom, 0x73C4, (idx + 1) as u64); // ChapterUID
                ebml_push_uint(&mut atom, 0x91, ch.start_ms.saturating_mul(1_000_000)); // ChapterTimeStart (ns)
                if ch.end_ms > ch.start_ms {
                    ebml_push_uint(&mut atom, 0x92, ch.end_ms.saturating_mul(1_000_000)); // ChapterTimeEnd (ns)
                }
                let mut display = Vec::new();
                ebml_push_bytes(&mut display, 0x85, ch.label.as_bytes()); // ChapString
                atom.extend_from_slice(&ebml_elem(0x80, &display));
                edition.extend_from_slice(&ebml_elem(0xB6, &atom));
            }
            let chapters_body = ebml_elem(0x45B9, &edition);
            let chapters_elem = ebml_elem(0x1043_A770, &chapters_body);
            self.file
                .write_all(&chapters_elem)
                .map_err(|e| e.to_string())?;
        }

        // Append Cues (0x1C53BB6B) seek index
        if !self.cues.is_empty() {
            let mut cues_body = Vec::new();
            for cue in &self.cues {
                let mut track_pos = Vec::new();
                ebml_push_uint(&mut track_pos, 0xF7, 1); // CueTrack = 1
                ebml_push_uint(&mut track_pos, 0xF1, cue.cluster_rel_pos); // CueClusterPosition
                let mut point = Vec::new();
                ebml_push_uint(&mut point, 0xB3, cue.pts_ms); // CueTime
                point.extend_from_slice(&ebml_elem(0xB7, &track_pos));
                cues_body.extend_from_slice(&ebml_elem(0xBB, &point));
            }
            let cues_elem = ebml_elem(0x1C53_BB6B, &cues_body);
            self.file.write_all(&cues_elem).map_err(|e| e.to_string())?;
        }

        let end_pos = self.file.stream_position().map_err(|e| e.to_string())?;
        let segment_len = end_pos.saturating_sub(self.segment_data_start);

        // Backpatch Info.Duration (f64 milliseconds)
        self.file
            .seek(SeekFrom::Start(self.duration_float_pos))
            .map_err(|e| e.to_string())?;
        self.file
            .write_all(&duration_ms.max(1.0).to_be_bytes())
            .map_err(|e| e.to_string())?;

        // Backpatch 8-byte VINT Segment size
        let vint8 = 0x0100_0000_0000_0000u64 | (segment_len & 0x00FF_FFFF_FFFF_FFFF);
        self.file
            .seek(SeekFrom::Start(self.segment_size_pos))
            .map_err(|e| e.to_string())?;
        self.file
            .write_all(&vint8.to_be_bytes())
            .map_err(|e| e.to_string())?;
        self.file.sync_data().map_err(|e| e.to_string())?;
        Ok(())
    }
}

fn ebml_write_id(out: &mut Vec<u8>, id: u32) {
    if id > 0xFF_FFFF {
        out.extend_from_slice(&id.to_be_bytes());
    } else if id > 0xFFFF {
        let b = id.to_be_bytes();
        out.extend_from_slice(&[b[1], b[2], b[3]]);
    } else if id > 0xFF {
        out.extend_from_slice(&(id as u16).to_be_bytes());
    } else {
        out.push(id as u8);
    }
}

fn ebml_vint_len(len: usize) -> usize {
    if len < 0x7F {
        1
    } else if len < 0x3FFF {
        2
    } else if len < 0x1F_FFFF {
        3
    } else if len < 0x0FFF_FFFF {
        4
    } else {
        8
    }
}

fn ebml_write_size(out: &mut Vec<u8>, len: usize) {
    if len < 0x7F {
        out.push(0x80 | (len as u8));
    } else if len < 0x3FFF {
        out.extend_from_slice(&(0x4000u16 | (len as u16)).to_be_bytes());
    } else if len < 0x1F_FFFF {
        let v = 0x20_0000u32 | (len as u32);
        let b = v.to_be_bytes();
        out.extend_from_slice(&[b[1], b[2], b[3]]);
    } else if len < 0x0FFF_FFFF {
        out.extend_from_slice(&(0x1000_0000u32 | (len as u32)).to_be_bytes());
    } else {
        let v = 0x0100_0000_0000_0000u64 | (len as u64);
        out.extend_from_slice(&v.to_be_bytes());
    }
}

fn ebml_elem(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    ebml_write_id(&mut out, id);
    ebml_write_size(&mut out, body.len());
    out.extend_from_slice(body);
    out
}

fn ebml_push_bytes(out: &mut Vec<u8>, id: u32, bytes: &[u8]) {
    ebml_write_id(out, id);
    ebml_write_size(out, bytes.len());
    out.extend_from_slice(bytes);
}

fn ebml_push_uint(out: &mut Vec<u8>, id: u32, val: u64) {
    let b = val.to_be_bytes();
    let first_nz = b.iter().position(|&x| x != 0).unwrap_or(7);
    ebml_push_bytes(out, id, &b[first_nz..]);
}

// ---------------------------------------------------------------------------
// ISO/IEC 13818-1 MPEG-2 Transport Stream Writer (`.ts`)
// ---------------------------------------------------------------------------

const TS_PID_PAT: u16 = 0x0000;
const TS_PID_PMT: u16 = 0x1000;
const TS_PID_VIDEO: u16 = 0x0100;
const TS_PID_AUDIO: u16 = 0x0101;

struct TsExtraAudio {
    pid: u16,
    stream_type: u8,
    adts_profile_sr_ch: Option<(u8, u8)>,
    language: [u8; 3],
    cc: u8,
}

struct MpegTsWriter {
    file: File,
    video_stream_type: u8,
    audio_stream_type: Option<u8>,
    audio_language: [u8; 3],
    adts_profile_sr_ch: Option<(u8, u8)>,
    extra_audio: Vec<TsExtraAudio>,
    cc_pat: u8,
    cc_pmt: u8,
    cc_video: u8,
    cc_audio: u8,
}

fn ts_audio_descriptor(
    ac: &AudioCoder,
    audio_rate: u32,
    audio_channels: u16,
) -> Option<(u8, Option<(u8, u8)>)> {
    match ac {
        AudioCoder::Aac { .. } => {
            let sr_idx: u8 = match audio_rate {
                96_000 => 0,
                88_200 => 1,
                64_000 => 2,
                48_000 => 3,
                44_100 => 4,
                32_000 => 5,
                24_000 => 6,
                22_050 => 7,
                16_000 => 8,
                12_000 => 9,
                11_025 => 10,
                8_000 => 11,
                _ => 3,
            };
            Some((0x0F, Some((sr_idx, audio_channels.clamp(1, 7) as u8))))
        }
        AudioCoder::Ac3(_) => Some((0x81, None)),
        _ => None,
    }
}

impl MpegTsWriter {
    #[allow(clippy::too_many_arguments)]
    fn create(
        file: File,
        video_coder: &VideoCoder,
        audio_coder: Option<&AudioCoder>,
        extra_audio_in: &[ExtraAudioTrackState],
        audio_rate: u32,
        audio_channels: u16,
        audio_language: [u8; 3],
    ) -> R<Self> {
        let video_stream_type = match video_coder {
            VideoCoder::H264(_) | VideoCoder::PlatformH264(_) => 0x1B, // AVC
            VideoCoder::Hevc(_) => 0x24, // HEVC
            VideoCoder::Av1(_) | VideoCoder::PlatformAv1(_) => 0x06,  // Private data / AV1-in-MPEG-TS descriptor
            VideoCoder::ProRes(_) | VideoCoder::ProRes422(_) | VideoCoder::ProRes4444 { .. } => {
                return Err("MPEG-TS does not carry ProRes video; use MOV or MKV".into())
            }
            VideoCoder::Ffv1(_) | VideoCoder::Ffv1Intra(_) => {
                return Err("MPEG-TS does not carry FFV1 video; use MKV or MOV".into())
            }
            VideoCoder::Vp8(_) => return Err("MPEG-TS does not carry VP8 video".into()),
            VideoCoder::Dnx { .. } | VideoCoder::Vc3Mezzanine(_) => {
                return Err("MPEG-TS does not carry VC-3 video; use MOV or MKV".into())
            }
            VideoCoder::Vc3(_) => return Err("DNxHR HQ requires QuickTime MOV".into()),
            VideoCoder::Mjpeg(_) | VideoCoder::AudioOnly => {
                return Err("MPEG-TS carries H.264, HEVC, or AV1; use MOV, MP4, or MKV for mezzanine codecs".into());
            }
        };
        let (audio_stream_type, adts_profile_sr_ch) = match audio_coder
            .and_then(|ac| ts_audio_descriptor(ac, audio_rate, audio_channels))
        {
            Some((st, adts)) => (Some(st), adts),
            None => (None, None),
        };
        let mut extra_audio = Vec::with_capacity(extra_audio_in.len());
        for (idx, ex) in extra_audio_in.iter().enumerate() {
            if let Some((stream_type, adts)) =
                ts_audio_descriptor(&ex.coder, ex.output_rate, ex.audio_channels as u16)
            {
                extra_audio.push(TsExtraAudio {
                    pid: TS_PID_AUDIO + 1 + idx as u16,
                    stream_type,
                    adts_profile_sr_ch: adts,
                    language: ex.language,
                    cc: 0,
                });
            }
        }
        let mut writer = Self {
            file,
            video_stream_type,
            audio_stream_type,
            audio_language,
            adts_profile_sr_ch,
            extra_audio,
            cc_pat: 0,
            cc_pmt: 0,
            cc_video: 0,
            cc_audio: 0,
        };
        writer.emit_psi()?;
        Ok(writer)
    }

    fn emit_psi(&mut self) -> R<()> {
        // PAT section pointing program 1 -> PMT PID 0x1000
        let mut pat = vec![
            0x00, // table_id = PAT
            0xB0, 13, // section_syntax_indicator=1, section_length=13
            0x00, 0x01, // transport_stream_id = 1
            0xC1, // version=0, current_next=1
            0x00, // section_number = 0
            0x00, // last_section_number = 0
            0x00, 0x01, // program_number = 1
            0xE0 | ((TS_PID_PMT >> 8) as u8 & 0x1F),
            (TS_PID_PMT & 0xFF) as u8,
        ];
        let pat_crc = mpeg2_crc32(&pat);
        pat.extend_from_slice(&pat_crc.to_be_bytes());
        self.write_section_packet(TS_PID_PAT, true, &pat)?;

        // PMT section for program 1: PCR on video PID 0x0100
        let mut es_info = Vec::with_capacity(16 + self.extra_audio.len() * 12);
        es_info.push(self.video_stream_type);
        es_info.push(0xE0 | ((TS_PID_VIDEO >> 8) as u8 & 0x1F));
        es_info.push((TS_PID_VIDEO & 0xFF) as u8);
        es_info.extend_from_slice(&[0xF0, 0x00]);
        if let Some(a_type) = self.audio_stream_type {
            let lang = self.audio_language;
            es_info.push(a_type);
            es_info.push(0xE0 | ((TS_PID_AUDIO >> 8) as u8 & 0x1F));
            es_info.push((TS_PID_AUDIO & 0xFF) as u8);
            es_info.extend_from_slice(&[0xF0, 0x06, 0x0A, 0x04, lang[0], lang[1], lang[2], 0x00]);
        }
        for ex in &self.extra_audio {
            es_info.push(ex.stream_type);
            es_info.push(0xE0 | ((ex.pid >> 8) as u8 & 0x1F));
            es_info.push((ex.pid & 0xFF) as u8);
            es_info.extend_from_slice(&[
                0xF0,
                0x06,
                0x0A,
                0x04,
                ex.language[0],
                ex.language[1],
                ex.language[2],
                0x00,
            ]);
        }
        let section_len = (9 + es_info.len() + 4) as u16;
        let mut pmt = vec![
            0x02, // table_id = PMT
            0xB0 | ((section_len >> 8) as u8 & 0x0F),
            (section_len & 0xFF) as u8,
            0x00, 0x01, // program_number = 1
            0xC1, // version=0, current_next=1
            0x00,
            0x00,
            0xE0 | ((TS_PID_VIDEO >> 8) as u8 & 0x1F),
            (TS_PID_VIDEO & 0xFF) as u8,
            0xF0, 0x00, // program_info_length = 0
        ];
        pmt.extend_from_slice(&es_info);
        let pmt_crc = mpeg2_crc32(&pmt);
        pmt.extend_from_slice(&pmt_crc.to_be_bytes());
        self.write_section_packet(TS_PID_PMT, false, &pmt)
    }

    fn write_section_packet(&mut self, pid: u16, is_pat: bool, section: &[u8]) -> R<()> {
        let cc = if is_pat { &mut self.cc_pat } else { &mut self.cc_pmt };
        let mut pkt = [0xFFu8; 188];
        pkt[0] = 0x47;
        pkt[1] = 0x40 | ((pid >> 8) as u8 & 0x1F);
        pkt[2] = (pid & 0xFF) as u8;
        pkt[3] = 0x10 | (*cc & 0x0F);
        *cc = (*cc + 1) & 0x0F;
        pkt[4] = 0x00; // pointer_field = 0
        let copy_len = section.len().min(183);
        pkt[5..5 + copy_len].copy_from_slice(&section[..copy_len]);
        self.file.write_all(&pkt).map_err(|e| e.to_string())
    }

    fn write_video(
        &mut self,
        coder: &VideoCoder,
        length_prefixed_sample: &[u8],
        pts_us: u64,
        keyframe: bool,
    ) -> R<()> {
        if keyframe {
            self.emit_psi()?;
        }
        let mut annex_b = Vec::with_capacity(length_prefixed_sample.len() + 128);
        match coder {
            VideoCoder::H264(enc) => {
                // H.264 Access Unit Delimiter (AUD) required by ISO 13818-1 for AVC in MPEG-TS
                annex_b.extend_from_slice(&[0, 0, 0, 1, 0x09, 0xF0]);
                if keyframe {
                    annex_b.extend_from_slice(&[0, 0, 0, 1]);
                    annex_b.extend_from_slice(enc.sps_nal());
                    annex_b.extend_from_slice(&[0, 0, 0, 1]);
                    annex_b.extend_from_slice(enc.pps_nal());
                }
            }
            VideoCoder::PlatformH264(enc) => {
                annex_b.extend_from_slice(&[0, 0, 0, 1, 0x09, 0xF0]);
                if keyframe {
                    if !enc.sps_nal().is_empty() {
                        annex_b.extend_from_slice(&[0, 0, 0, 1]);
                        annex_b.extend_from_slice(enc.sps_nal());
                    }
                    if !enc.pps_nal().is_empty() {
                        annex_b.extend_from_slice(&[0, 0, 0, 1]);
                        annex_b.extend_from_slice(enc.pps_nal());
                    }
                }
            }
            VideoCoder::Hevc(enc) => {
                // HEVC AUD (NAL type 35) + VPS/SPS/PPS on keyframes
                annex_b.extend_from_slice(&[0, 0, 0, 1, 35 << 1, 1, 0x80]);
                if keyframe {
                    for ps in [enc.vps_nal(), enc.sps_nal(), enc.pps_nal()] {
                        annex_b.extend_from_slice(&[0, 0, 0, 1]);
                        annex_b.extend_from_slice(ps);
                    }
                }
            }
            VideoCoder::Av1(_) | VideoCoder::PlatformAv1(_) => {
                let pts_90k = (pts_us.saturating_mul(90)) / 1_000;
                let pes = build_pes_packet(0xE0, pts_90k, length_prefixed_sample, true);
                return self.packetize_pes(TS_PID_VIDEO, true, keyframe, Some(pts_90k), &pes);
            }
            VideoCoder::ProRes(_) | VideoCoder::ProRes422(_) | VideoCoder::ProRes4444 { .. } => {
                return Err("MPEG-TS does not carry ProRes video; use MOV or MKV".into());
            }
            VideoCoder::Ffv1(_) | VideoCoder::Ffv1Intra(_) => {
                return Err("MPEG-TS does not carry FFV1 video; use MKV or MOV".into());
            }
            VideoCoder::Vp8(_) => return Err("MPEG-TS does not carry VP8 video".into()),
            VideoCoder::Dnx { .. } | VideoCoder::Vc3Mezzanine(_) => {
                return Err("MPEG-TS does not carry VC-3 video; use MOV or MKV".into());
            }
            VideoCoder::Vc3(_) => return Err("DNxHR HQ requires QuickTime MOV".into()),
            VideoCoder::Mjpeg(_) | VideoCoder::AudioOnly => {
                return Err("MPEG-TS does not carry this video codec".into());
            }
        }
        let mut pos = 0usize;
        while pos + 4 <= length_prefixed_sample.len() {
            let nalu_len = u32::from_be_bytes([
                length_prefixed_sample[pos],
                length_prefixed_sample[pos + 1],
                length_prefixed_sample[pos + 2],
                length_prefixed_sample[pos + 3],
            ]) as usize;
            pos += 4;
            if pos + nalu_len > length_prefixed_sample.len() {
                break;
            }
            annex_b.extend_from_slice(&[0, 0, 0, 1]);
            annex_b.extend_from_slice(&length_prefixed_sample[pos..pos + nalu_len]);
            pos += nalu_len;
        }
        let pts_90k = (pts_us.saturating_mul(90)) / 1_000;
        let pes = build_pes_packet(0xE0, pts_90k, &annex_b, true);
        self.packetize_pes(TS_PID_VIDEO, true, keyframe, Some(pts_90k), &pes)
    }

    fn write_audio(&mut self, raw_audio: &[u8], pts_us: u64) -> R<()> {
        let Some(_a_type) = self.audio_stream_type else {
            return Ok(());
        };
        if raw_audio.is_empty() {
            return Ok(());
        }
        let payload = if let Some((sr_idx, ch)) = self.adts_profile_sr_ch {
            // Wrap raw AAC frame in 7-byte ADTS header (MPEG-4 AAC-LC profile_minus_1 = 1)
            let frame_len = (7 + raw_audio.len()) as u16;
            let mut adts = Vec::with_capacity(7 + raw_audio.len());
            adts.push(0xFF);
            adts.push(0xF1); // MPEG-4, Layer 0, protection_absent = 1
            adts.push((1u8 << 6) | ((sr_idx & 0x0F) << 2) | ((ch >> 2) & 0x01));
            adts.push(((ch & 0x03) << 6) | ((frame_len >> 11) as u8 & 0x03));
            adts.push(((frame_len >> 3) & 0xFF) as u8);
            adts.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
            adts.push(0xFC);
            adts.extend_from_slice(raw_audio);
            adts
        } else {
            raw_audio.to_vec()
        };
        let pts_90k = (pts_us.saturating_mul(90)) / 1_000;
        let stream_id = if self.adts_profile_sr_ch.is_some() { 0xC0 } else { 0xBD };
        let pes = build_pes_packet(stream_id, pts_90k, &payload, false);
        self.packetize_pes(TS_PID_AUDIO, false, true, None, &pes)
    }

    fn write_extra_audio(&mut self, extra_index: usize, raw_audio: &[u8], pts_us: u64) -> R<()> {
        let Some((pid, adts_cfg, cc_val)) = self
            .extra_audio
            .get(extra_index)
            .map(|e| (e.pid, e.adts_profile_sr_ch, e.cc))
        else {
            return Err(format!("No recording track for audio input {extra_index}"));
        };
        if raw_audio.is_empty() {
            return Ok(());
        }
        let payload = if let Some((sr_idx, ch)) = adts_cfg {
            let frame_len = (7 + raw_audio.len()) as u16;
            let mut adts = Vec::with_capacity(7 + raw_audio.len());
            adts.push(0xFF);
            adts.push(0xF1);
            adts.push((1u8 << 6) | ((sr_idx & 0x0F) << 2) | ((ch >> 2) & 0x01));
            adts.push(((ch & 0x03) << 6) | ((frame_len >> 11) as u8 & 0x03));
            adts.push(((frame_len >> 3) & 0xFF) as u8);
            adts.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
            adts.push(0xFC);
            adts.extend_from_slice(raw_audio);
            adts
        } else {
            raw_audio.to_vec()
        };
        let pts_90k = (pts_us.saturating_mul(90)) / 1_000;
        let stream_id = if adts_cfg.is_some() { 0xC0 } else { 0xBD };
        let pes = build_pes_packet(stream_id, pts_90k, &payload, false);
        let mut cc = cc_val;
        Self::packetize_pes_with_cc(&mut self.file, pid, &mut cc, true, None, &pes)?;
        if let Some(ex) = self.extra_audio.get_mut(extra_index) {
            ex.cc = cc;
        }
        Ok(())
    }

    fn packetize_pes(
        &mut self,
        pid: u16,
        is_video: bool,
        random_access: bool,
        pcr_90k: Option<u64>,
        pes: &[u8],
    ) -> R<()> {
        let mut cc = if is_video { self.cc_video } else { self.cc_audio };
        Self::packetize_pes_with_cc(&mut self.file, pid, &mut cc, random_access, pcr_90k, pes)?;
        if is_video {
            self.cc_video = cc;
        } else {
            self.cc_audio = cc;
        }
        Ok(())
    }

    fn packetize_pes_with_cc(
        file: &mut File,
        pid: u16,
        cc: &mut u8,
        random_access: bool,
        pcr_90k: Option<u64>,
        pes: &[u8],
    ) -> R<()> {
        let mut cursor = 0usize;
        let mut first = true;
        while cursor < pes.len() {
            let mut pkt = [0xFFu8; 188];
            pkt[0] = 0x47;
            pkt[1] = (if first { 0x40 } else { 0x00 }) | ((pid >> 8) as u8 & 0x1F);
            pkt[2] = (pid & 0xFF) as u8;

            let min_adapt = if first && pcr_90k.is_some() {
                8 // length byte (7) + flags byte + 6-byte PCR
            } else if first && random_access {
                2 // length byte (1) + flags byte
            } else {
                0
            };

            let remain = pes.len() - cursor;
            let max_payload_without_stuff = 184 - min_adapt;
            let (adapt_total, payload_take) = if remain >= max_payload_without_stuff {
                (min_adapt, max_payload_without_stuff)
            } else {
                let stuff_total = 184 - remain;
                (stuff_total.max(min_adapt), remain)
            };

            let adapt_ctrl = if adapt_total > 0 { 0x30 } else { 0x10 };
            pkt[3] = adapt_ctrl | (*cc & 0x0F);
            *cc = (*cc + 1) & 0x0F;

            if adapt_total > 0 {
                let adapt_len = (adapt_total - 1) as u8;
                pkt[4] = adapt_len;
                if adapt_len >= 1 {
                    let mut flags = 0u8;
                    if first && random_access {
                        flags |= 0x40;
                    }
                    if first && pcr_90k.is_some() && adapt_len >= 7 {
                        flags |= 0x10;
                    }
                    pkt[5] = flags;
                    if (flags & 0x10) != 0 {
                        let base = pcr_90k.unwrap_or(0) & 0x1_FFFF_FFFF;
                        pkt[6] = ((base >> 25) & 0xFF) as u8;
                        pkt[7] = ((base >> 17) & 0xFF) as u8;
                        pkt[8] = ((base >> 9) & 0xFF) as u8;
                        pkt[9] = ((base >> 1) & 0xFF) as u8;
                        pkt[10] = (((base & 1) as u8) << 7) | 0x7E;
                        pkt[11] = 0x00;
                    }
                }
            }

            let p_start = 4 + adapt_total;
            pkt[p_start..p_start + payload_take].copy_from_slice(&pes[cursor..cursor + payload_take]);
            file.write_all(&pkt).map_err(|e| e.to_string())?;
            cursor += payload_take;
            first = false;
        }
        Ok(())
    }

    fn finish(self) -> R<()> {
        self.file.sync_data().map_err(|e| e.to_string())
    }
}

fn build_pes_packet(stream_id: u8, pts_90k: u64, payload: &[u8], unbounded_video: bool) -> Vec<u8> {
    let pts = pts_90k & 0x1_FFFF_FFFF;
    let pts_bytes = [
        0x21 | (((pts >> 30) as u8 & 0x07) << 1),
        ((pts >> 22) & 0xFF) as u8,
        0x01 | (((pts >> 15) as u8 & 0x7F) << 1),
        ((pts >> 7) & 0xFF) as u8,
        0x01 | (((pts & 0x7F) as u8) << 1),
    ];
    let total_after_len = 3 + 5 + payload.len();
    let pes_len: u16 = if unbounded_video || total_after_len > usize::from(u16::MAX) {
        0
    } else {
        total_after_len as u16
    };
    let mut pes = Vec::with_capacity(14 + payload.len());
    pes.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
    pes.extend_from_slice(&pes_len.to_be_bytes());
    pes.extend_from_slice(&[0x84, 0x80, 0x05]); // data_alignment_indicator=1, PTS_DTS_flags=10, header_data_length=5
    pes.extend_from_slice(&pts_bytes);
    pes.extend_from_slice(payload);
    pes
}

fn mpeg2_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if (crc & 0x8000_0000) != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

// ---------------------------------------------------------------------------
// Flash Video v1 Writer (`.flv`)
// ---------------------------------------------------------------------------

struct FlvExtraAudioTrack {
    track_id: u8,
    fourcc: [u8; 4],
}

struct FlvWriter {
    video_codec: RecordingVideoCodec,
    file: File,
    duration_double_pos: u64,
    audio_is_aac: Option<bool>,
    audio_channels: u16,
    extra_tracks: Vec<FlvExtraAudioTrack>,
}

impl FlvWriter {
    fn create(
        mut file: File,
        options: &ContainerEncodeOptions,
        avcc: &[u8],
        audio_coder: Option<&AudioCoder>,
        extra_audio: &[ExtraAudioTrackState],
        audio_rate: u32,
        audio_channels: u16,
    ) -> R<Self> {
        let mut extra_init: Vec<(FlvExtraAudioTrack, &[u8])> =
            Vec::with_capacity(extra_audio.len());
        for (idx, ex) in extra_audio.iter().enumerate() {
            let track_id = u8::try_from(idx + 1)
                .map_err(|_| "FLV multitrack audio supports at most 255 extra audio tracks")?;
            let (fourcc, asc) = match &ex.coder {
                AudioCoder::Aac { asc, .. } => (*b"mp4a", asc.as_slice()),
                _ => {
                    return Err(format!(
                        "FLV multitrack extra audio track {idx} requires AAC encoding"
                    ));
                }
            };
            extra_init.push((FlvExtraAudioTrack { track_id, fourcc }, asc));
        }

        let has_primary_audio = audio_coder.is_some();
        let has_audio = has_primary_audio || !extra_audio.is_empty();
        let flags: u8 = 0x01 | if has_audio { 0x04 } else { 0x00 };
        file.write_all(&[b'F', b'L', b'V', 0x01, flags, 0, 0, 0, 9])
            .map_err(|e| e.to_string())?;
        file.write_all(&0u32.to_be_bytes())
            .map_err(|e| e.to_string())?;

        // Build AMF0 `onMetaData` script tag (0x12) with backpatchable `duration`
        let mut meta = Vec::new();
        amf0_push_str(&mut meta, "onMetaData");
        meta.push(0x08); // ECMA Array
        let prop_count: u32 = 4
            + if has_primary_audio { 3 } else { 0 }
            + if !extra_audio.is_empty() { 1 } else { 0 };
        meta.extend_from_slice(&prop_count.to_be_bytes());
        amf0_push_key(&mut meta, "duration");
        meta.push(0x00);
        let duration_rel = meta.len();
        meta.extend_from_slice(&0.0f64.to_be_bytes());
        amf0_push_num_prop(&mut meta, "width", options.width as f64);
        amf0_push_num_prop(&mut meta, "height", options.height as f64);
        let fps_f = f64::from(options.fps.0) / f64::from(options.fps.1.max(1));
        amf0_push_num_prop(&mut meta, "framerate", fps_f);
        if has_primary_audio {
            let a_id = if matches!(audio_coder, Some(AudioCoder::Pcm { .. })) { 3.0 } else { 10.0 };
            amf0_push_num_prop(&mut meta, "audiocodecid", a_id);
            amf0_push_num_prop(&mut meta, "audiosamplerate", f64::from(audio_rate));
            amf0_push_bool_prop(&mut meta, "stereo", audio_channels >= 2);
        }
        if !extra_audio.is_empty() {
            // Enhanced FLV multitrack audio descriptor map keyed by string trackId.
            amf0_push_key(&mut meta, "audioTrackIdInfoMap");
            meta.push(0x03); // AMF0 Object
            for (idx, ex) in extra_audio.iter().enumerate() {
                let track_id_str = (idx + 1).to_string();
                amf0_push_key(&mut meta, &track_id_str);
                meta.push(0x03); // AMF0 Object
                amf0_push_str_prop(&mut meta, "name", &ex.name);
                let lang = std::str::from_utf8(&ex.language).unwrap_or("und");
                amf0_push_str_prop(&mut meta, "language", lang);
                amf0_push_num_prop(&mut meta, "samplerate", f64::from(ex.output_rate));
                amf0_push_num_prop(&mut meta, "channels", ex.audio_channels as f64);
                amf0_push_str_prop(&mut meta, "fourcc", "mp4a");
                meta.extend_from_slice(&[0x00, 0x00, 0x09]);
            }
            meta.extend_from_slice(&[0x00, 0x00, 0x09]);
        }
        meta.extend_from_slice(&[0x00, 0x00, 0x09]);
        let duration_double_pos = 13 + 11 + duration_rel as u64;
        flv_write_tag(&mut file, 0x12, 0, &meta)?;

        // Video sequence header (CodecID = 7 AVC, or Enhanced FLV HEVC `hvc1` / AV1 `av01`)
        let mut v_seq = Vec::with_capacity(5 + avcc.len());
        if options.video_codec == RecordingVideoCodec::Hevc {
            v_seq.push(0x90); // IsExHeader(1) | Keyframe(1<<4) | PacketTypeSequenceStart(0)
            v_seq.extend_from_slice(b"hvc1");
            v_seq.extend_from_slice(avcc);
        } else if options.video_codec == RecordingVideoCodec::Av1 {
            v_seq.push(0x90); // IsExHeader(1) | Keyframe(1<<4) | PacketTypeSequenceStart(0)
            v_seq.extend_from_slice(b"av01");
            v_seq.extend_from_slice(avcc);
        } else {
            v_seq.extend_from_slice(&[0x17, 0x00, 0x00, 0x00, 0x00]);
            v_seq.extend_from_slice(avcc);
        }
        flv_write_tag(&mut file, 0x09, 0, &v_seq)?;

        let mut audio_is_aac = None;
        if let Some(ac) = audio_coder {
            match ac {
                AudioCoder::Aac { asc, .. } => {
                    let mut a_seq = vec![0xAF, 0x00];
                    a_seq.extend_from_slice(asc);
                    flv_write_tag(&mut file, 0x08, 0, &a_seq)?;
                    audio_is_aac = Some(true);
                }
                AudioCoder::Pcm { .. } => {
                    audio_is_aac = Some(false);
                }
                _ => {}
            }
        }

        // Enhanced FLV multitrack sequence headers (SoundFormat=9, Multitrack=5, OneTrack=0, SequenceStart=0).
        let mut extra_tracks = Vec::with_capacity(extra_init.len());
        for (track, asc) in extra_init {
            let mut seq = Vec::with_capacity(7 + asc.len());
            seq.push(0x95); // SoundFormat(9) | AudioPacketType::Multitrack(5)
            seq.push(0x00); // AvMultitrackType::OneTrack(0) | AudioPacketType::SequenceStart(0)
            seq.extend_from_slice(&track.fourcc);
            seq.push(track.track_id);
            seq.extend_from_slice(asc);
            flv_write_tag(&mut file, 0x08, 0, &seq)?;
            extra_tracks.push(track);
        }

        Ok(Self {
            video_codec: options.video_codec,
            file,
            duration_double_pos,
            audio_is_aac,
            audio_channels,
            extra_tracks,
        })
    }

    fn write_video(&mut self, sample: &[u8], pts_ms: u32, keyframe: bool) -> R<()> {
        let mut body = Vec::with_capacity(8 + sample.len());
        match self.video_codec {
            RecordingVideoCodec::Hevc => {
                // Enhanced FLV PacketTypeCodedFramesX (3): IsExHeader(1) | FrameType(1/2) | 3
                body.push(if keyframe { 0x93 } else { 0xA3 });
                body.extend_from_slice(b"hvc1");
                body.extend_from_slice(sample);
            }
            RecordingVideoCodec::Av1 => {
                // Enhanced FLV AV1 PacketTypeCodedFrames (1): IsExHeader(1) | FrameType(1/2) | 1
                body.push(if keyframe { 0x91 } else { 0xA1 });
                body.extend_from_slice(b"av01");
                body.extend_from_slice(sample);
            }
            _ => {
                body.push(if keyframe { 0x17 } else { 0x27 });
                body.push(0x01); // AVC NALU
                body.extend_from_slice(&[0x00, 0x00, 0x00]); // CTS = 0
                body.extend_from_slice(sample);
            }
        }
        flv_write_tag(&mut self.file, 0x09, pts_ms, &body)
    }

    fn write_audio(&mut self, sample: &[u8], pts_ms: u32) -> R<()> {
        let Some(is_aac) = self.audio_is_aac else {
            return Ok(());
        };
        if sample.is_empty() {
            return Ok(());
        }
        let mut body = Vec::with_capacity(2 + sample.len());
        if is_aac {
            body.push(0xAF);
            body.push(0x01); // AAC raw
            body.extend_from_slice(sample);
        } else {
            // SoundFormat=3 (PCM little-endian), SoundRate=3 (44kHz slot), SoundSize=1 (16-bit), SoundType=stereo
            let stereo_bit = u8::from(self.audio_channels >= 2);
            body.push((3 << 4) | (3 << 2) | (1 << 1) | stereo_bit);
            body.extend_from_slice(sample);
        }
        flv_write_tag(&mut self.file, 0x08, pts_ms, &body)
    }

    fn write_extra_audio(&mut self, extra_index: usize, sample: &[u8], pts_ms: u32) -> R<()> {
        let Some(track) = self.extra_tracks.get(extra_index) else {
            return Err(format!("No recording track for audio input {extra_index}"));
        };
        if sample.is_empty() {
            return Ok(());
        }
        let mut body = Vec::with_capacity(7 + sample.len());
        body.push(0x95); // SoundFormat(9) | AudioPacketType::Multitrack(5)
        body.push(0x01); // AvMultitrackType::OneTrack(0) | AudioPacketType::CodedFrames(1)
        body.extend_from_slice(&track.fourcc);
        body.push(track.track_id);
        body.extend_from_slice(sample);
        flv_write_tag(&mut self.file, 0x08, pts_ms, &body)
    }

    fn finish(mut self, duration_sec: f64) -> R<()> {
        self.file
            .seek(SeekFrom::Start(self.duration_double_pos))
            .map_err(|e| e.to_string())?;
        self.file
            .write_all(&duration_sec.max(0.001).to_be_bytes())
            .map_err(|e| e.to_string())?;
        self.file.sync_data().map_err(|e| e.to_string())
    }
}

fn flv_write_tag(file: &mut File, tag_type: u8, ts_ms: u32, payload: &[u8]) -> R<()> {
    let size = payload.len() as u32;
    let mut hdr = [0u8; 11];
    hdr[0] = tag_type;
    hdr[1] = ((size >> 16) & 0xFF) as u8;
    hdr[2] = ((size >> 8) & 0xFF) as u8;
    hdr[3] = (size & 0xFF) as u8;
    hdr[4] = ((ts_ms >> 16) & 0xFF) as u8;
    hdr[5] = ((ts_ms >> 8) & 0xFF) as u8;
    hdr[6] = (ts_ms & 0xFF) as u8;
    hdr[7] = ((ts_ms >> 24) & 0xFF) as u8;
    file.write_all(&hdr).map_err(|e| e.to_string())?;
    file.write_all(payload).map_err(|e| e.to_string())?;
    file.write_all(&(11 + size).to_be_bytes())
        .map_err(|e| e.to_string())
}

fn amf0_push_key(out: &mut Vec<u8>, key: &str) {
    out.extend_from_slice(&(key.len() as u16).to_be_bytes());
    out.extend_from_slice(key.as_bytes());
}

fn amf0_push_str(out: &mut Vec<u8>, s: &str) {
    out.push(0x02);
    amf0_push_key(out, s);
}

fn amf0_push_str_prop(out: &mut Vec<u8>, key: &str, v: &str) {
    amf0_push_key(out, key);
    amf0_push_str(out, v);
}

fn amf0_push_num_prop(out: &mut Vec<u8>, key: &str, v: f64) {
    amf0_push_key(out, key);
    out.push(0x00);
    out.extend_from_slice(&v.to_be_bytes());
}

fn amf0_push_bool_prop(out: &mut Vec<u8>, key: &str, b: bool) {
    amf0_push_key(out, key);
    out.push(0x01);
    out.push(u8::from(b));
}

/// Streaming Matroska (`.mkv`) sink for precision video access units (`hvc1`
/// 8/10/12-bit HEVC, `v210` 10-bit 4:2:2, `P016`/`Y216`/`Y416` 16-bit YUV,
/// `b64a` 16-bit RGBA+Alpha, or `avc1`) plus zero or more PCM/FLAC/AAC/AC-3
/// audio tracks with zero provenance metadata and O(1) frame residency.
pub struct PrecisionMatroskaSink {
    mkv: MatroskaWriter,
    options: ContainerEncodeOptions,
    primary_audio: Option<(u32, u16, AudioCoder)>,
    extra_audio: Vec<ExtraAudioTrackState>,
    max_end_ns: u64,
}

/// Encoded media payload with independent presentation time and duration.
pub struct TimedPacket<'a> {
    pub data: &'a [u8],
    pub pts_ns: u64,
    pub duration_ns: u64,
    pub keyframe: bool,
}

/// Pack a block of interleaved samples for the integer PCM track.
pub(crate) fn pcm_le_packet(samples: &[f32], bits: u16) -> Vec<u8> {
    let bytes = if bits >= 24 { 3 } else { 2 };
    let scale = 1i32 << (8 * bytes - 1);
    let mut packet = Vec::with_capacity(samples.len() * bytes);
    for &sample in samples {
        let v = (f64::from(sample) * f64::from(scale)).round() as i32;
        packet.extend_from_slice(&v.clamp(-scale, scale - 1).to_le_bytes()[..bytes]);
    }
    packet
}

impl PrecisionMatroskaSink {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        path: &Path,
        options: &ContainerEncodeOptions,
        v_fourcc: [u8; 4],
        v_config: &[u8],
        audio_meta: &[(u32, usize, [u8; 3], String)],
    ) -> R<Self> {
        validate_safe_new_output_path(path)?;
        let file = open_exclusive_new_file(path)?;
        Self::create_with_file(file, options, v_fourcc, v_config, audio_meta)
    }

    /// Stream into an already exclusively staged file, without reopening
    /// the user-selected destination during encoding.
    pub(crate) fn create_with_file(
        file: std::fs::File,
        options: &ContainerEncodeOptions,
        v_fourcc: [u8; 4],
        v_config: &[u8],
        audio_meta: &[(u32, usize, [u8; 3], String)],
    ) -> R<Self> {
        let make_audio_coder = |sample_rate: u32, channels: usize| -> R<(u32, u16, AudioCoder)> {
            let ch = match options.audio_codec {
                RecordingAudioCodec::Ac3 => channels.clamp(1, 6),
                RecordingAudioCodec::Aac => channels.clamp(1, 6),
                RecordingAudioCodec::Pcm => {
                    u16::try_from(channels).map_err(|_| "PCM channel count exceeds track format")?;
                    channels
                }
                RecordingAudioCodec::Flac => channels.clamp(1, 8),
            };
            let sr = match options.audio_codec {
                RecordingAudioCodec::Pcm | RecordingAudioCodec::Flac if sample_rate > 0 => sample_rate,
                RecordingAudioCodec::Aac if matches!(sample_rate, 7_350 | 11_025 | 12_000) => sample_rate,
                RecordingAudioCodec::Ac3 => ac3::resolve_sample_rate(sample_rate),
                _ if matches!(
                    sample_rate,
                    8_000 | 16_000 | 22_050 | 24_000 | 32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
                ) =>
                {
                    sample_rate
                }
                _ => 48_000,
            };
            let coder = match options.audio_codec {
                RecordingAudioCodec::Aac => {
                    let enc = AacEncoder::new(sr, ch as u16, options.audio_bitrate_kbps.max(64));
                    let asc = enc.audio_specific_config();
                    AudioCoder::Aac {
                        stream: AacPcmStream::new(enc),
                        asc,
                        bitrate_bps: options.audio_bitrate_kbps.max(64) * 1_000,
                    }
                }
                RecordingAudioCodec::Pcm => AudioCoder::Pcm {
                    bits_per_sample: if options.audio_bit_depth >= 24 { 24 } else { 16 },
                    pending: Vec::new(),
                    block_frames: 1024,
                },
                RecordingAudioCodec::Flac => {
                    AudioCoder::Flac(FlacStreamEncoder::new(sr, ch, options.audio_bit_depth))
                }
                RecordingAudioCodec::Ac3 => AudioCoder::Ac3(ac3::Ac3StreamEncoder::new(
                    sr,
                    ch,
                    options.audio_bitrate_kbps,
                )?),
            };
            Ok((sr, ch as u16, coder))
        };

        let mut primary_audio: Option<(u32, u16, AudioCoder)> = None;
        let mut extra_audio: Vec<ExtraAudioTrackState> = Vec::new();
        let mut mkv_opts = options.clone();
        for (idx, &(sample_rate, channels, language, ref name)) in audio_meta.iter().enumerate() {
            if channels == 0 || sample_rate == 0 {
                continue;
            }
            let (sr, ch, coder) = make_audio_coder(sample_rate, channels)?;
            if idx == 0 {
                mkv_opts.primary_audio_name = name.clone();
                mkv_opts.primary_audio_language = language;
                primary_audio = Some((sr, ch, coder));
            } else {
                extra_audio.push(ExtraAudioTrackState {
                    name: name.clone(),
                    language,
                    input_rate: sample_rate,
                    output_rate: sr,
                    input_channels: channels,
                    audio_channels: usize::from(ch),
                    coder,
                    resync: LiveAudioResync::new(sample_rate, sr, usize::from(ch), 0),
                    last_input: Vec::new(),
                    input_frames: 0,
                    output_frames: 0,
                    samples_emitted: 0,
                    samples_pushed: 0,
                    sync_prepend_frames: 0,
                    sync_drop_frames: 0,
                });
            }
        }

        let (primary_sr, primary_ch) = primary_audio.as_ref().map_or((0, 0), |(sr, ch, _)| (*sr, *ch));
        let mkv = MatroskaWriter::create(
            file,
            &mkv_opts,
            v_fourcc,
            v_config,
            primary_audio.as_ref().map(|(_, _, c)| c),
            &extra_audio,
            primary_sr,
            primary_ch,
            true,
        )?;
        Ok(Self {
            mkv,
            options: mkv_opts,
            primary_audio,
            extra_audio,
            max_end_ns: 0,
        })
    }

    pub fn write_video_packet(&mut self, packet: TimedPacket<'_>) -> R<()> {
        let end = packet.pts_ns.checked_add(packet.duration_ns).ok_or("Packet end overflow")?;
        self.mkv.write_timed_packet(1, packet)?;
        self.max_end_ns = self.max_end_ns.max(end);
        Ok(())
    }

    pub fn write_audio_packet(&mut self, track_index: usize, packet: TimedPacket<'_>) -> R<()> {
        let track = if track_index == 0 {
            if self.primary_audio.is_none() { return Err("Missing primary audio track".into()); }
            2
        } else {
            *self.mkv.extra_audio_track_numbers.get(track_index - 1).ok_or("Missing audio track")?
        };
        let end = packet.pts_ns.checked_add(packet.duration_ns).ok_or("Packet end overflow")?;
        self.mkv.write_timed_packet(track, packet)?;
        self.max_end_ns = self.max_end_ns.max(end);
        Ok(())
    }

    pub fn write_audio_tracks(&mut self, audio_tracks: &[disc_library::audio_codecs::PcmTrack]) -> R<()> {
        let options = &self.options;
        let encode_and_write_audio =
            |mkv: &mut MatroskaWriter,
             extra_index: Option<usize>,
             coder: &mut AudioCoder,
             sound: &disc_library::audio_codecs::PcmTrack,
             out_sr: u32,
             out_ch: usize|
             -> R<()> {
                let mut frames_f32: Vec<f32> = if sound.channels == out_ch {
                    sound.samples.clone()
                } else {
                    let n = sound.samples.len() / sound.channels.max(1);
                    let mut remapped = Vec::with_capacity(n * out_ch);
                    for f in 0..n {
                        for c in 0..out_ch {
                            remapped.push(sound.samples[f * sound.channels + c.min(sound.channels - 1)]);
                        }
                    }
                    remapped
                };
                if sound.sample_rate != out_sr {
                    frames_f32 = disc_library::audio_codecs::resample_f32(&frames_f32, out_ch, sound.sample_rate, out_sr);
                }
                let mut emitted = 0u64;
                let lead_ms = if options.audio_sync_offset_ms > 0 {
                    options.audio_sync_offset_ms as u64
                } else {
                    0
                };
                if options.audio_sync_offset_ms < 0 {
                    let drop_frames = ((options.audio_sync_offset_ms.unsigned_abs() * u64::from(out_sr))
                        / 1_000) as usize;
                    let drop_samples = (drop_frames * out_ch).min(frames_f32.len());
                    frames_f32.drain(..drop_samples);
                }
                let mut emit = |bytes: &[u8], spc: u32| -> R<()> {
                    let pts_ns = lead_ms.saturating_mul(1_000_000) +
                        ((u128::from(emitted) * 1_000_000_000) / u128::from(out_sr.max(1))) as u64;
                    emitted += u64::from(spc);
                    let end_ns = lead_ms.saturating_mul(1_000_000) +
                        ((u128::from(emitted) * 1_000_000_000) / u128::from(out_sr.max(1))) as u64;
                    let track = extra_index.map_or(2, |ex| mkv.extra_audio_track_numbers[ex]);
                    mkv.write_timed_packet(track,
                        TimedPacket { data: bytes, pts_ns, duration_ns: end_ns.saturating_sub(pts_ns), keyframe: true })
                };
                match coder {
                    AudioCoder::Aac { stream, .. } => {
                        let pcm: Vec<i16> = frames_f32
                            .iter()
                            .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                            .collect();
                        for sample in stream.push(&pcm) {
                            emit(&sample.data, sample.samples_per_channel as u32)?;
                        }
                        for sample in stream.finish() {
                            emit(&sample.data, sample.samples_per_channel as u32)?;
                        }
                    }
                    AudioCoder::Pcm { bits_per_sample, .. } => {
                        let chunk_samples = 1024 * out_ch;
                        for chunk in frames_f32.chunks(chunk_samples) {
                            let spc = (chunk.len() / out_ch) as u32;
                            let raw = pcm_le_packet(chunk, *bits_per_sample);
                            emit(&raw, spc)?;
                        }
                    }
                    AudioCoder::Flac(flac) => {
                        for (pkt, spc) in flac.push_f32(&frames_f32) {
                            emit(&pkt, spc)?;
                        }
                        if let Some((pkt, spc)) = flac.flush() {
                            emit(&pkt, spc)?;
                        }
                    }
                    AudioCoder::Ac3(ac3_enc) => {
                        for (frame, spc) in ac3_enc.push_audio(ac3::AudioBuffer { samples: &frames_f32, channels: out_ch, layout: ac3::ChannelLayout::Wave })? {
                            emit(&frame, spc)?;
                        }
                        for (frame, spc) in ac3_enc.flush()? {
                            emit(&frame, spc)?;
                        }
                    }
                    AudioCoder::Vorbis(_) => {}
                }
                Ok(())
            };

        if let Some((sr, ch, ref mut coder)) = self.primary_audio {
            if let Some(sound) = audio_tracks.first() {
                encode_and_write_audio(&mut self.mkv, None, coder, sound, sr, usize::from(ch))?;
            }
        }
        for (idx, ex) in self.extra_audio.iter_mut().enumerate() {
            if let Some(sound) = audio_tracks.get(idx + 1) {
                encode_and_write_audio(
                    &mut self.mkv,
                    Some(idx),
                    &mut ex.coder,
                    sound,
                    ex.output_rate,
                    ex.audio_channels,
                )?;
            }
        }
        Ok(())
    }

    /// Stream one audio track directly from a bounded chunk producer (such as a
    /// disk-spooled PCM file) without holding the full track in RAM.
    pub fn write_audio_track_streaming<F>(
        &mut self,
        track_index: usize,
        input_rate: u32,
        input_channels: usize,
        mut next_chunk: F,
    ) -> R<()>
    where
        F: FnMut(&mut Vec<f32>) -> R<bool>,
    {
        let (extra_index, out_sr, out_ch, coder): (Option<usize>, u32, usize, &mut AudioCoder) =
            if track_index == 0 {
                let Some((sr, ch, ref mut c)) = self.primary_audio else {
                    return Ok(());
                };
                (None, sr, usize::from(ch), c)
            } else {
                let Some(ex) = self.extra_audio.get_mut(track_index - 1) else {
                    return Ok(());
                };
                (Some(track_index - 1), ex.output_rate, ex.audio_channels, &mut ex.coder)
            };

        let mut emitted = 0u64;
        let lead_ms = if self.options.audio_sync_offset_ms > 0 {
            self.options.audio_sync_offset_ms as u64
        } else {
            0
        };
        let mut drop_remaining = if self.options.audio_sync_offset_ms < 0 {
            ((self.options.audio_sync_offset_ms.unsigned_abs() * u64::from(out_sr)) / 1_000)
                as usize
                * out_ch
        } else {
            0
        };
        let mkv = &mut self.mkv;
        let mut emit = |bytes: &[u8], spc: u32| -> R<()> {
            let pts_ns = lead_ms.saturating_mul(1_000_000) +
                ((u128::from(emitted) * 1_000_000_000) / u128::from(out_sr.max(1))) as u64;
            emitted += u64::from(spc);
            let end_ns = lead_ms.saturating_mul(1_000_000) +
                ((u128::from(emitted) * 1_000_000_000) / u128::from(out_sr.max(1))) as u64;
            let track = extra_index.map_or(2, |ex| mkv.extra_audio_track_numbers[ex]);
            mkv.write_timed_packet(track,
                TimedPacket { data: bytes, pts_ns, duration_ns: end_ns.saturating_sub(pts_ns), keyframe: true })
        };

        let mut raw_chunk: Vec<f32> = Vec::with_capacity(4096 * input_channels.max(1));
        while next_chunk(&mut raw_chunk)? {
            if raw_chunk.is_empty() {
                continue;
            }
            let mut frames_f32: Vec<f32> = if input_channels == out_ch {
                raw_chunk.clone()
            } else {
                let n = raw_chunk.len() / input_channels.max(1);
                let mut remapped = Vec::with_capacity(n * out_ch);
                for f in 0..n {
                    for c in 0..out_ch {
                        remapped.push(
                            raw_chunk[f * input_channels + c.min(input_channels.saturating_sub(1))],
                        );
                    }
                }
                remapped
            };
            if input_rate != out_sr && input_rate > 0 {
                frames_f32 = disc_library::audio_codecs::resample_f32(&frames_f32, out_ch, input_rate, out_sr);
            }
            if drop_remaining > 0 {
                let drop_now = drop_remaining.min(frames_f32.len());
                frames_f32.drain(..drop_now);
                drop_remaining -= drop_now;
            }
            if frames_f32.is_empty() {
                continue;
            }
            match coder {
                AudioCoder::Aac { stream, .. } => {
                    let pcm: Vec<i16> = frames_f32
                        .iter()
                        .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                        .collect();
                    for sample in stream.push(&pcm) {
                        emit(&sample.data, sample.samples_per_channel as u32)?;
                    }
                }
                AudioCoder::Pcm { bits_per_sample, .. } => {
                    let is_24 = *bits_per_sample >= 24;
                    let chunk_samples = 1024 * out_ch;
                    for chunk in frames_f32.chunks(chunk_samples) {
                        let spc = (chunk.len() / out_ch) as u32;
                        let mut raw = Vec::with_capacity(chunk.len() * if is_24 { 3 } else { 2 });
                        if is_24 {
                            for &s in chunk {
                                let v = (f64::from(s.clamp(-1.0, 1.0)) * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                                raw.extend_from_slice(&v.to_le_bytes()[..3]);
                            }
                        } else {
                            for &s in chunk {
                                let v = (f64::from(s.clamp(-1.0, 1.0)) * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16;
                                raw.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                        emit(&raw, spc)?;
                    }
                }
                AudioCoder::Flac(flac) => {
                    for (pkt, spc) in flac.push_f32(&frames_f32) {
                        emit(&pkt, spc)?;
                    }
                }
                AudioCoder::Ac3(ac3_enc) => {
                    for (frame, spc) in ac3_enc.push_audio(ac3::AudioBuffer { samples: &frames_f32, channels: out_ch, layout: ac3::ChannelLayout::Wave })? {
                        emit(&frame, spc)?;
                    }
                }
                AudioCoder::Vorbis(_) => {}
            }
        }
        match coder {
            AudioCoder::Aac { stream, .. } => {
                for sample in stream.finish() {
                    emit(&sample.data, sample.samples_per_channel as u32)?;
                }
            }
            AudioCoder::Flac(flac) => {
                if let Some((pkt, spc)) = flac.flush() {
                    emit(&pkt, spc)?;
                }
            }
            AudioCoder::Ac3(ac3_enc) => {
                for (frame, spc) in ac3_enc.flush()? {
                    emit(&frame, spc)?;
                }
            }
            AudioCoder::Pcm { .. } | AudioCoder::Vorbis(_) => {}
        }
        Ok(())
    }

    pub fn finish(self) -> R<()> {
        let end = self.max_end_ns.max(self.mkv.max_packet_end_ns);
        self.mkv.finish(end as f64)
    }
}

/// Write a playback-only Matroska (`.mkv`) file carrying pre-encoded video
/// access units (`hvc1` 8/10/12-bit HEVC, `v210` 10-bit 4:2:2, `P016`/`Y216`/`Y416`
/// 16-bit YUV, `b64a` 16-bit RGBA+Alpha, or `avc1`) plus zero or more
/// PCM/FLAC/AAC/AC-3 audio tracks with zero provenance metadata.
#[allow(clippy::too_many_arguments)]
pub fn write_precision_matroska(
    path: &Path,
    options: &ContainerEncodeOptions,
    v_fourcc: [u8; 4],
    v_config: &[u8],
    video_samples: &[(Vec<u8>, bool)],
    audio_tracks: &[disc_library::audio_codecs::PcmTrack],
) -> R<()> {
    let audio_meta: Vec<(u32, usize, [u8; 3], String)> = audio_tracks
        .iter()
        .map(|s| (s.sample_rate, s.channels, s.language, s.name.clone()))
        .collect();
    if !options.cfr || options.fps.0 == 0 || options.fps.1 == 0 {
        return Err("Untimed samples require a constant picture rate".into());
    }
    let mut sink = PrecisionMatroskaSink::create(path, options, v_fourcc, v_config, &audio_meta)?;
    let boundary = |index: usize| {
        let ticks = index as u128 * 1_000_000_000 * u128::from(options.fps.1);
        u64::try_from(ticks / u128::from(options.fps.0)).map_err(|_| "Timestamp overflow")
    };
    for (i, (data, keyframe)) in video_samples.iter().enumerate() {
        let pts_ns = boundary(i)?;
        sink.write_video_packet(TimedPacket { data, keyframe: *keyframe, pts_ns,
            duration_ns: boundary(i + 1)? - pts_ns })?;
    }
    sink.write_audio_tracks(audio_tracks)?;
    sink.finish()
}
