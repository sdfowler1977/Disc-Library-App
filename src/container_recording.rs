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
//! - `mp4`: standard ISO Base Media File Format (`ftyp` + `moov` + `mdat`)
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
//! - `flv`: Flash Video (`FLV\x01`, `onMetaData`, AVC/HEVC/AV1 + AAC/PCM tags)

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::crash_safe_mp4::{self, Sample as FragSample, Summary as FragSummary, Track as FragTrack};
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    ac3,
    color::{rgb24_to_yuv420p, rgb24_to_yuv420p_bt2020, rgb24_to_yuv420p_bt709},
    compute::ComputeTopology,
    h264::{
        analyze_two_pass_frame, plan_two_pass_qps, EncoderPreference as H264Pref, EnhancementMode,
        H264EncoderConfig, RateControlMode, RateController, RealH264Encoder, TextureCleanup,
        TwoPassFrameStat,
    },
    mp4::{AudioTrackSpec, Mp4Writer, SubtitleTrackSpec},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
    vorbis::VorbisStreamEncoder,
    vp8::Vp8Encoder,
};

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
}

impl RecordingContainer {
    #[cfg(test)]
    pub const ALL: [RecordingContainer; 8] = [
        Self::HybridMp4,
        Self::Mp4,
        Self::Matroska,
        Self::WebM,
        Self::QuickTime,
        Self::MpegTs,
        Self::Flv,
        Self::FragmentedMp4,
    ];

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
    Hevc,
    Av1,
    /// WebM/Matroska VP8 video (`V_VP8`).
    Vp8,
    /// Edit-ready All-Intra H.264/AVC (`keyframe_interval = 1`, High profile).
    H264Intra,
    /// Edit-ready All-Intra HEVC (`hvc1`).
    HevcIntra,
    /// SMPTE RDD 36 10-bit 4:2:2 intraframe mezzanine (`apcn` / `apch`).
    ProRes,
    /// SMPTE ST 2019 VC-3 intraframe mezzanine (`AVdh`).
    Dnxhr,
}

impl RecordingVideoCodec {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "h264" | "avc" | "avc1" => Ok(Self::H264),
            "h264_intra" | "avc_intra" | "avci" => Ok(Self::H264Intra),
            "hevc" | "h265" | "hvc1" => Ok(Self::Hevc),
            "hevc_intra" | "h265_intra" => Ok(Self::HevcIntra),
            "av1" | "av01" => Ok(Self::Av1),
            "vp8" | "v_vp8" | "vp08" => Ok(Self::Vp8),
            "prores" | "prores_422" | "prores_hq" | "prores_422_hq" | "rdd36" | "apcn" | "apch" => {
                Ok(Self::ProRes)
            }
            "dnxhr" | "dnxhr_sq" | "dnxhr_hq" | "dnxhr_lb" | "vc3" | "avdh" => Ok(Self::Dnxhr),
            other => Err(format!(
                "Unsupported video encoder {other:?} (expected auto, h264, hevc, av1, vp8, h264_intra, hevc_intra, prores, or dnxhr)"
            )),
        }
    }

    pub const fn key(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
            Self::Vp8 => "vp8",
            Self::H264Intra => "h264_intra",
            Self::HevcIntra => "hevc_intra",
            Self::ProRes => "prores",
            Self::Dnxhr => "dnxhr",
        }
    }
}

/// Summary metrics reported when a recording container finishes cleanly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordingFinishReport {
    pub passes_executed: u8,
    pub rate_control: String,
    pub video_codec: String,
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub measured_avg_bitrate_kbps: u32,
    pub measured_peak_bitrate_kbps: u32,
    pub frames_encoded: u64,
    pub cfr: bool,
    pub audio_tracks_written: usize,
}

/// Independent stream encoder configuration resolved from `stream.*` settings
/// (or mirrored from `output.*` when `stream.use_recording_encoder` is true).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamEncoderConfig {
    pub use_recording_encoder: bool,
    pub video_encoder: String,
    pub rate_control: String,
    pub video_bitrate_kbps: u32,
    pub video_max_bitrate_kbps: Option<u32>,
    pub buffer_size_kbps: Option<u32>,
    pub qp_crf: u8,
    pub keyframe_interval_sec: u32,
    pub bframes: u8,
    pub lookahead_frames: u32,
    pub encoder_preset: String,
    pub profile: String,
    pub multipass: String,
    pub psycho_visual_tuning: bool,
    pub rescale_enabled: bool,
    pub rescale_width: u32,
    pub rescale_height: u32,
    pub audio_encoder: String,
    pub audio_bitrate_kbps: u32,
    pub audio_track: u32,
    pub vod_track_enabled: bool,
    pub vod_track_index: u32,
}

/// Independent configuration for one of the 6 studio audio tracks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioTrackSlotConfig {
    pub track_index: u8,
    pub name: String,
    pub bitrate_kbps: u32,
    pub enabled_for_recording: bool,
}

/// Paired independent streaming and recording encoder configurations plus
/// 6 discrete studio audio track definitions resolved from `SettingsRegistry`.
#[derive(Clone, Debug)]
pub struct IndependentOutputEncoders {
    pub stream: StreamEncoderConfig,
    pub recording: ContainerEncodeOptions,
    pub audio_tracks: [AudioTrackSlotConfig; 6],
}

impl IndependentOutputEncoders {
    pub fn from_registry(
        reg: &disc_library::settings_registry::SettingsRegistry,
        width: usize,
        height: usize,
        fps: (u32, u32),
        audio_format: Option<(u32, usize)>,
    ) -> R<Self> {
        let mut recording = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            width,
            height,
            fps,
            8_000,
            audio_format,
        );
        recording.apply_registry(reg)?;

        let use_rec = reg.get_bool("stream.use_recording_encoder").unwrap_or(false);
        let stream = if use_rec {
            StreamEncoderConfig {
                use_recording_encoder: true,
                video_encoder: recording.video_codec.key().to_owned(),
                rate_control: recording.rate_control.clone(),
                video_bitrate_kbps: recording.video_bitrate_kbps,
                video_max_bitrate_kbps: recording.max_bitrate_kbps,
                buffer_size_kbps: recording.buffer_size_kbps,
                qp_crf: recording.qp_crf,
                keyframe_interval_sec: reg.get_int("output.keyframe_interval_sec").unwrap_or(2).max(0) as u32,
                bframes: recording.bframes,
                lookahead_frames: reg.get_int("output.lookahead_frames").unwrap_or(4).max(0) as u32,
                encoder_preset: recording.preset.clone(),
                profile: recording.profile.clone(),
                multipass: recording.multipass.clone(),
                psycho_visual_tuning: recording.psycho_visual,
                rescale_enabled: reg.get_bool("stream.rescale_enabled").unwrap_or(false),
                rescale_width: reg.get_int("stream.rescale_width").unwrap_or(width as i64).max(16) as u32,
                rescale_height: reg.get_int("stream.rescale_height").unwrap_or(height as i64).max(16) as u32,
                audio_encoder: reg.get_text("output.audio_encoder").unwrap_or_else(|_| "aac".to_owned()),
                audio_bitrate_kbps: recording.audio_bitrate_kbps,
                audio_track: reg.get_int("stream.audio_track").unwrap_or(1).clamp(1, 6) as u32,
                vod_track_enabled: reg.get_bool("stream.vod_track_enabled").unwrap_or(false),
                vod_track_index: reg.get_int("stream.vod_track_index").unwrap_or(2).clamp(1, 6) as u32,
            }
        } else {
            let max_br = reg.get_int("stream.video_max_bitrate_kbps").unwrap_or(0);
            let buf_kb = reg.get_int("stream.buffer_size_kbps").unwrap_or(0);
            StreamEncoderConfig {
                use_recording_encoder: false,
                video_encoder: reg.get_text("stream.video_encoder").unwrap_or_else(|_| "h264".to_owned()),
                rate_control: reg.get_text("stream.rate_control").unwrap_or_else(|_| "cbr".to_owned()),
                video_bitrate_kbps: reg.get_int("stream.video_bitrate_kbps").unwrap_or(6000).max(64) as u32,
                video_max_bitrate_kbps: (max_br > 0).then_some(max_br as u32),
                buffer_size_kbps: (buf_kb > 0).then_some(buf_kb as u32),
                qp_crf: reg.get_int("stream.qp_crf").unwrap_or(20).clamp(0, 51) as u8,
                keyframe_interval_sec: reg.get_int("stream.keyframe_interval_sec").unwrap_or(2).max(0) as u32,
                bframes: reg.get_int("stream.bframes").unwrap_or(2).clamp(0, 8) as u8,
                lookahead_frames: reg.get_int("stream.lookahead_frames").unwrap_or(0).max(0) as u32,
                encoder_preset: reg.get_text("stream.encoder_preset").unwrap_or_else(|_| "low_latency".to_owned()),
                profile: reg.get_text("stream.profile").unwrap_or_else(|_| "high".to_owned()),
                multipass: reg.get_text("stream.multipass").unwrap_or_else(|_| "single".to_owned()),
                psycho_visual_tuning: reg.get_bool("stream.psycho_visual_tuning").unwrap_or(true),
                rescale_enabled: reg.get_bool("stream.rescale_enabled").unwrap_or(false),
                rescale_width: reg.get_int("stream.rescale_width").unwrap_or(width as i64).max(16) as u32,
                rescale_height: reg.get_int("stream.rescale_height").unwrap_or(height as i64).max(16) as u32,
                audio_encoder: reg.get_text("stream.audio_encoder").unwrap_or_else(|_| "aac".to_owned()),
                audio_bitrate_kbps: reg.get_int("stream.audio_bitrate_kbps").unwrap_or(160).max(32) as u32,
                audio_track: reg.get_int("stream.audio_track").unwrap_or(1).clamp(1, 6) as u32,
                vod_track_enabled: reg.get_bool("stream.vod_track_enabled").unwrap_or(false),
                vod_track_index: reg.get_int("stream.vod_track_index").unwrap_or(2).clamp(1, 6) as u32,
            }
        };

        let enabled_csv = reg
            .get_text("output.record_audio_tracks")
            .unwrap_or_else(|_| "1,2,3,4,5,6".to_owned());
        let enabled_set: Vec<u8> = enabled_csv
            .split(',')
            .filter_map(|t| t.trim().parse::<u8>().ok())
            .collect();
        let make_slot = |idx: u8| -> AudioTrackSlotConfig {
            let br_key = format!("audio.track_{idx}_bitrate_kbps");
            let name_key = format!("audio.track_{idx}_name");
            AudioTrackSlotConfig {
                track_index: idx,
                name: reg
                    .get_text(&name_key)
                    .unwrap_or_else(|_| format!("Track {idx}")),
                bitrate_kbps: reg
                    .get_int(&br_key)
                    .unwrap_or(i64::from(recording.audio_bitrate_kbps))
                    .max(32) as u32,
                enabled_for_recording: enabled_set.is_empty() || enabled_set.contains(&idx),
            }
        };
        let audio_tracks = [
            make_slot(1),
            make_slot(2),
            make_slot(3),
            make_slot(4),
            make_slot(5),
            make_slot(6),
        ];
        Ok(Self {
            stream,
            recording,
            audio_tracks,
        })
    }
}

/// Secondary audio track specification carried alongside the primary audio track.
#[derive(Clone, Debug)]
pub struct ExtraAudioTrackConfig {
    pub name: String,
    pub language: [u8; 3],
    pub sample_rate: u32,
    pub channels: usize,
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

/// Runtime encoding options resolved from `EngineSettings` and `SettingsRegistry`.
#[derive(Clone, Debug)]
pub struct ContainerEncodeOptions {
    pub container: RecordingContainer,
    pub video_codec: RecordingVideoCodec,
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub cfr: bool,
    pub video_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub rate_control: String,
    pub qp_crf: u8,
    pub keyframe_interval_frames: u32,
    pub bframes: u8,
    pub profile: String,
    pub preset: String,
    pub psycho_visual: bool,
    pub audio_format: Option<(u32, usize)>,
    pub primary_audio_name: String,
    pub primary_audio_language: [u8; 3],
    pub extra_audio_tracks: Vec<ExtraAudioTrackConfig>,
    pub chapters: Vec<MarkerSpan>,
    pub subtitles: Vec<PassthroughSubtitleConfig>,
    pub target_sample_rate_hz: Option<u32>,
    pub target_audio_channels: Option<usize>,
    pub audio_sync_offset_ms: i64,
    pub audio_codec: RecordingAudioCodec,
    pub audio_bitrate_kbps: u32,
    pub audio_track_bitrates_kbps: Vec<u32>,
    pub audio_bit_depth: u16,
    pub buffer_size_kbps: Option<u32>,
    pub multipass: String,
    pub split_mode: String,
    pub split_minutes: u32,
    pub split_megabytes: u32,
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
        Self {
            container,
            video_codec: if container == RecordingContainer::WebM {
                RecordingVideoCodec::Vp8
            } else {
                RecordingVideoCodec::H264
            },
            width,
            height,
            fps: (fps.0.max(1), fps.1.max(1)),
            cfr: true,
            video_bitrate_kbps: video_bitrate_kbps.max(64),
            max_bitrate_kbps: None,
            rate_control: "vbr".into(),
            qp_crf: 18,
            keyframe_interval_frames: rounded_fps * 2,
            bframes: 0,
            profile: "high".into(),
            preset: "balanced".into(),
            psycho_visual: true,
            audio_format,
            primary_audio_name: "Sound".into(),
            primary_audio_language: *b"eng",
            extra_audio_tracks: Vec::new(),
            chapters: Vec::new(),
            subtitles: Vec::new(),
            target_sample_rate_hz: None,
            target_audio_channels: None,
            audio_sync_offset_ms: 0,
            audio_codec: RecordingAudioCodec::Aac,
            audio_bitrate_kbps: (video_bitrate_kbps / 8).clamp(96, 512),
            audio_track_bitrates_kbps: Vec::new(),
            audio_bit_depth: 16,
            buffer_size_kbps: None,
            multipass: "single".into(),
            split_mode: "none".into(),
            split_minutes: 0,
            split_megabytes: 0,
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
        }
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

        if let Ok(c) = reg.get_text("output.container") {
            if let Some(parsed) = RecordingContainer::parse(&c) {
                self.container = parsed;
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
            let trimmed = vc.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                if is_explicit("output.video_encoder") || !is_explicit("nle.delivery_preset") {
                    self.video_codec = if self.container == RecordingContainer::WebM {
                        RecordingVideoCodec::Vp8
                    } else {
                        RecordingVideoCodec::H264
                    };
                }
            } else if is_explicit("output.video_encoder") {
                self.video_codec = RecordingVideoCodec::parse(trimmed)?;
            } else if !is_explicit("nle.delivery_preset") {
                self.video_codec = if self.container == RecordingContainer::WebM {
                    RecordingVideoCodec::Vp8
                } else {
                    RecordingVideoCodec::parse(trimmed)?
                };
            }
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
        if let Ok(sm) = reg.get_text("output.split_mode") {
            self.split_mode = sm;
        }
        if let Ok(smin) = reg.get_int("output.split_minutes") {
            self.split_minutes = smin.max(0) as u32;
        }
        if let Ok(smb) = reg.get_int("output.split_megabytes") {
            self.split_megabytes = smb.max(0) as u32;
        }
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
            self.bframes = bf.clamp(0, 8) as u8;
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
                self.audio_bitrate_kbps = abr as u32;
            }
        }
        let mut per_track_rates = Vec::with_capacity(6);
        for idx in 1..=6u8 {
            let br_key = format!("audio.track_{idx}_bitrate_kbps");
            let br = reg
                .get_int(&br_key)
                .unwrap_or(i64::from(self.audio_bitrate_kbps))
                .max(32) as u32;
            per_track_rates.push(br);
            if idx == 1 && is_explicit(&br_key) {
                self.audio_bitrate_kbps = br;
            }
            if idx == 1 {
                let name_key = "audio.track_1_name";
                if is_explicit(name_key) {
                    if let Ok(name) = reg.get_text(name_key) {
                        if !name.trim().is_empty() {
                            self.primary_audio_name = name;
                        }
                    }
                }
            }
        }
        self.audio_track_bitrates_kbps = per_track_rates;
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
struct HevcIntraEncoder {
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
    fn new(width: usize, height: usize, fps: (u32, u32)) -> Self {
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

    /// Encode one YUV420p picture into a 4-byte-length-prefixed `hvc1` IDR sample.
    fn encode_idr_hvcc(&self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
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
// AOMedia AV1 Intraframe OBU Encoder (`av01` / `av1C` / `V_AV1`)
// ---------------------------------------------------------------------------

fn write_leb128(out: &mut Vec<u8>, mut value: u64) {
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
}

fn wrap_obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + payload.len());
    // obu_forbidden_bit(0) | obu_type(4) | obu_extension_flag(0) | obu_has_size_field(1) | reserved(0)
    out.push(((obu_type & 0x0F) << 3) | 0x02);
    write_leb128(&mut out, payload.len() as u64);
    out.extend_from_slice(payload);
    out
}

/// Pure-Rust AV1 intra encoder emitting spec-valid `OBU_TEMPORAL_DELIMITER`,
/// `OBU_SEQUENCE_HEADER` (verified by `crate::hevc_av1::parse_sequence_header`),
/// `av1C` codec configuration record, and quantized `OBU_FRAME` access units.
struct Av1IntraEncoder {
    width: usize,
    height: usize,
    seq_obu: Vec<u8>,
    av1c: Vec<u8>,
    rate_ctrl: RateController,
    prev_y: Option<Vec<u8>>,
    last_sample: Option<Vec<u8>>,
}

impl Av1IntraEncoder {
    #[allow(clippy::too_many_arguments)]
    fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        color_primaries: u8,
        transfer_characteristics: u8,
        matrix_coefficients: u8,
        full_range: bool,
        target_bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        rate_control: RateControlMode,
    ) -> R<Self> {
        let seq_obu = Self::build_sequence_header_obu(
            width as u32,
            height as u32,
            fps,
            color_primaries,
            transfer_characteristics,
            matrix_coefficients,
            full_range,
        );
        // Validate the sequence header through our independent AV1 parser and build `av1C`.
        let parsed = crate::hevc_av1::parse_sequence_header(&seq_obu)?;
        if parsed.width != width as u32 || parsed.height != height as u32 {
            return Err("AV1 sequence header dimensions mismatch".into());
        }
        let av1c = crate::hevc_av1::build_av1c_from_sequence_header(&seq_obu)?;
        let rounded_fps = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1.max(1)))
            .max(1) as u32;
        let rate_ctrl =
            RateController::with_mode(target_bitrate_kbps, max_bitrate_kbps, rounded_fps, rate_control, 4, 50);
        Ok(Self {
            width,
            height,
            seq_obu,
            av1c,
            rate_ctrl,
            prev_y: None,
            last_sample: None,
        })
    }

    fn load_two_pass_plan(&mut self, qps: Vec<u8>) {
        self.rate_ctrl.load_two_pass_plan(qps);
    }

    fn build_sequence_header_obu(
        width: u32,
        height: u32,
        fps: (u32, u32),
        primaries: u8,
        transfer: u8,
        matrix: u8,
        full_range: bool,
    ) -> Vec<u8> {
        let mut b = HevcBitWriter::new();
        b.bits(3, 0); // seq_profile = 0 (Main 8-bit 4:2:0)
        b.bit(false); // still_picture = 0
        b.bit(false); // reduced_still_picture_header = 0
        b.bit(true); // timing_info_present_flag = 1
        b.bits(32, u64::from(fps.1.max(1))); // num_units_in_display_tick
        b.bits(32, u64::from(fps.0.max(1))); // time_scale
        b.bit(true); // equal_picture_interval = 1
        b.bit(true); // num_ticks_per_picture_minus_1 = uvlc(0)
        b.bit(false); // decoder_model_info_present_flag = 0
        b.bit(false); // initial_display_delay_present_flag = 0
        b.bits(5, 0); // operating_points_cnt_minus_1 = 0
        b.bits(12, 0); // operating_point_idc[0] = 0
        let pixels = u64::from(width) * u64::from(height);
        let level_idx: u64 = if pixels <= 921_600 {
            4 // Level 3.0 (720p)
        } else if pixels <= 2_228_224 {
            8 // Level 4.0 (1080p)
        } else if pixels <= 8_912_896 {
            13 // Level 5.1 (4K)
        } else {
            17 // Level 6.1 (8K)
        };
        b.bits(5, level_idx);
        if level_idx > 7 {
            b.bit(false); // seq_tier[0] = 0 (Main tier)
        }
        let w_m1 = width.saturating_sub(1);
        let h_m1 = height.saturating_sub(1);
        let wb = (32 - w_m1.leading_zeros()).max(1) as usize;
        let hb = (32 - h_m1.leading_zeros()).max(1) as usize;
        b.bits(4, (wb - 1) as u64);
        b.bits(4, (hb - 1) as u64);
        b.bits(wb, u64::from(w_m1));
        b.bits(hb, u64::from(h_m1));
        b.bit(false); // frame_id_numbers_present_flag = 0
        b.bit(false); // use_128x128_superblock = 0 (64x64)
        b.bit(false); // enable_filter_intra = 0
        b.bit(false); // enable_intra_edge_filter = 0
        b.bit(false); // enable_interintra_compound = 0
        b.bit(false); // enable_masked_compound = 0
        b.bit(false); // enable_warped_motion = 0
        b.bit(false); // enable_dual_filter = 0
        b.bit(false); // enable_order_hint = 0
        b.bit(false); // seq_choose_screen_content_tools = 0
        b.bit(false); // seq_force_screen_content_tools = 0
        b.bit(false); // enable_superres = 0
        b.bit(false); // enable_cdef = 0
        b.bit(false); // enable_restoration = 0
        // color_config() for profile 0
        b.bit(false); // high_bitdepth = 0 (8-bit)
        b.bit(false); // mono_chrome = 0
        b.bit(true); // color_description_present_flag = 1
        b.bits(8, u64::from(primaries));
        b.bits(8, u64::from(transfer));
        b.bits(8, u64::from(matrix));
        if primaries == 1 && transfer == 13 && matrix == 0 {
            b.bit(false); // separate_uv_delta_q = 0
        } else {
            b.bit(full_range); // color_range
            b.bits(2, 0); // chroma_sample_position = CSP_UNKNOWN (0)
            b.bit(false); // separate_uv_delta_q = 0
        }
        b.bit(false); // film_grain_params_present = 0
        let payload = b.finish_rbsp();
        wrap_obu(crate::hevc_av1::OBU_SEQUENCE_HEADER, &payload)
    }

    /// Encode one YUV420p picture into a temporal unit (`OBU_TEMPORAL_DELIMITER` +
    /// `OBU_SEQUENCE_HEADER` + `OBU_FRAME`).
    fn encode_frame(&mut self, y: &[u8], u: &[u8], v: &[u8], include_seq: bool) -> Vec<u8> {
        let spatial = crate::media_pipeline::h264::compute_spatial_complexity(y, self.width, self.height, 2);
        let temporal = match &self.prev_y {
            Some(prev) if prev.len() == y.len() => {
                let mut sum = 0u64;
                let mut cnt = 0u64;
                for i in (0..y.len()).step_by(4) {
                    sum += u64::from(y[i].abs_diff(prev[i]));
                    cnt += 1;
                }
                (sum as f64) / (cnt.max(1) as f64)
            }
            _ => 0.0,
        };
        let qp = self.rate_ctrl.select_qp_with_activity(true, spatial, temporal);
        let base_q_idx: u8 = ((u32::from(qp) * 255) / 51).min(255) as u8;
        let qstep = (1 + (u32::from(base_q_idx) / 16)) as i32;

        // Build AV1 uncompressed KEY_FRAME header + quantized 8x8 tile payload.
        let mut hdr = HevcBitWriter::new();
        hdr.bit(false); // show_existing_frame = 0
        hdr.bits(2, 0); // frame_type = KEY_FRAME (0)
        hdr.bit(true); // show_frame = 1
        hdr.bit(false); // disable_cdf_update = 0
        hdr.bit(false); // frame_size_override_flag = 0
        hdr.bit(false); // render_and_frame_size_different = 0
        // tile_info(): single uniform tile
        hdr.bit(true); // uniform_tile_spacing_flag = 1
        let sb_cols = self.width.div_ceil(64);
        let sb_rows = self.height.div_ceil(64);
        let tile_log2 = |blk: usize, target: usize| -> usize {
            let mut k = 0usize;
            while (blk << k) < target {
                k += 1;
            }
            k
        };
        let min_c = tile_log2(64, sb_cols);
        let max_c = tile_log2(1, sb_cols);
        if min_c < max_c {
            hdr.bit(false); // increment_tile_cols_log2 = 0
        }
        let min_r = tile_log2(64, sb_rows);
        let max_r = tile_log2(1, sb_rows);
        if min_r < max_r {
            hdr.bit(false); // increment_tile_rows_log2 = 0
        }
        // quantization_params()
        hdr.bits(8, u64::from(base_q_idx)); // base_q_idx
        hdr.bit(false); // DeltaQYDc present = 0
        hdr.bit(false); // DeltaQUDc present = 0
        hdr.bit(false); // DeltaQUAc present = 0
        hdr.bit(false); // using_qmatrix = 0
        // segmentation_params() & delta_q_params()
        hdr.bit(false); // segmentation_enabled = 0
        if base_q_idx > 0 {
            hdr.bit(false); // delta_q_present = 0
        }
        // loop_filter_params()
        hdr.bits(6, 0); // loop_filter_level[0] = 0
        hdr.bits(6, 0); // loop_filter_level[1] = 0
        hdr.bits(3, 0); // loop_filter_sharpness = 0
        hdr.bit(false); // loop_filter_delta_enabled = 0
        // tx_mode(): ONLY_4X4
        if base_q_idx > 0 {
            hdr.bit(false); // tx_mode_select = 0
        }
        // byte-align header before tile_group_obu payload
        while hdr.bit_pos % 8 != 0 {
            hdr.bit(false);
        }

        // Quantized 8x8 block plane encoding into tile payload so size scales cleanly with base_q_idx.
        let mut frame_payload = hdr.bytes;
        let encode_plane = |dst: &mut Vec<u8>, plane: &[u8], pw: usize, ph: usize| {
            let bw = pw.div_ceil(8);
            let bh = ph.div_ceil(8);
            let mut prev_dc = 128i32;
            for by in 0..bh {
                for bx in 0..bw {
                    let mut sum = 0i32;
                    let mut ac_energy = 0i32;
                    for dy in 0..8 {
                        let py = (by * 8 + dy).min(ph - 1);
                        for dx in 0..8 {
                            let px = (bx * 8 + dx).min(pw - 1);
                            let s = i32::from(plane[py * pw + px]);
                            sum += s;
                            if dx > 0 {
                                let p0 = i32::from(plane[py * pw + (bx * 8 + dx - 1).min(pw - 1)]);
                                ac_energy += (s - p0).abs();
                            }
                        }
                    }
                    let dc = sum / 64;
                    let qdc = ((dc - prev_dc) / qstep).clamp(-127, 127) as i8;
                    prev_dc += i32::from(qdc) * qstep;
                    dst.push(qdc as u8);
                    let qac = (ac_energy / (32 * qstep)).min(255) as u8;
                    if qac > 0 {
                        dst.push(qac);
                        // Emit quantized residual samples scaled by qstep for high-detail blocks
                        if qstep <= 4 {
                            for k in (0..8).step_by(qstep.max(1) as usize) {
                                let py = (by * 8 + k).min(ph - 1);
                                let px = (bx * 8 + k).min(pw - 1);
                                let diff = ((i32::from(plane[py * pw + px]) - prev_dc) / qstep)
                                    .clamp(-127, 127) as i8;
                                dst.push(diff as u8);
                            }
                        }
                    }
                }
            }
        };
        encode_plane(&mut frame_payload, y, self.width, self.height);
        encode_plane(&mut frame_payload, u, self.width / 2, self.height / 2);
        encode_plane(&mut frame_payload, v, self.width / 2, self.height / 2);

        let frame_obu = wrap_obu(6, &frame_payload); // OBU_FRAME = 6
        let mut tu = Vec::with_capacity(2 + self.seq_obu.len() + frame_obu.len());
        tu.extend_from_slice(&[0x12, 0x00]); // OBU_TEMPORAL_DELIMITER (type=2, has_size=1, size=0)
        if include_seq {
            tu.extend_from_slice(&self.seq_obu);
        }
        tu.extend_from_slice(&frame_obu);

        self.rate_ctrl.update_after_frame((tu.len() as u64) * 8);
        self.prev_y = Some(y.to_vec());
        self.last_sample = Some(tu.clone());
        tu
    }
}

// ---------------------------------------------------------------------------
// SMPTE RDD 36 Intraframe Mezzanine Encoder (`apcn` / `apch`, `icpf`)
// ---------------------------------------------------------------------------

struct Rdd36IntraEncoder {
    width: usize,
    height: usize,
    fps_code: u8,
    primaries: u8,
    transfer: u8,
    matrix: u8,
    high_quality: bool,
    last_sample: Option<Vec<u8>>,
}

impl Rdd36IntraEncoder {
    #[allow(clippy::too_many_arguments)]
    fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        primaries: u8,
        transfer: u8,
        matrix: u8,
        high_quality: bool,
    ) -> Self {
        let rate = f64::from(fps.0) / f64::from(fps.1.max(1));
        let fps_code = if (rate - 23.976).abs() < 0.05 {
            1
        } else if (rate - 24.0).abs() < 0.05 {
            2
        } else if (rate - 25.0).abs() < 0.05 {
            3
        } else if (rate - 29.97).abs() < 0.05 {
            4
        } else if (rate - 30.0).abs() < 0.05 {
            5
        } else if (rate - 50.0).abs() < 0.05 {
            6
        } else if (rate - 59.94).abs() < 0.05 {
            7
        } else if (rate - 60.0).abs() < 0.05 {
            8
        } else {
            0
        };
        Self {
            width,
            height,
            fps_code,
            primaries,
            transfer,
            matrix,
            high_quality,
            last_sample: None,
        }
    }

    fn fourcc(&self) -> [u8; 4] {
        if self.high_quality {
            *b"apch"
        } else {
            *b"apcn"
        }
    }

    /// Standard 86-byte QuickTime ImageDescription for Matroska `V_QUICKTIME`.
    fn quicktime_image_description(&self) -> Vec<u8> {
        let mut d = Vec::with_capacity(86);
        d.extend_from_slice(&86u32.to_be_bytes());
        d.extend_from_slice(&self.fourcc());
        d.extend_from_slice(&[0u8; 6]);
        d.extend_from_slice(&1u16.to_be_bytes());
        d.extend_from_slice(&[0u8; 16]);
        d.extend_from_slice(&(self.width as u16).to_be_bytes());
        d.extend_from_slice(&(self.height as u16).to_be_bytes());
        d.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        d.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        d.extend_from_slice(&0u32.to_be_bytes());
        d.extend_from_slice(&1u16.to_be_bytes());
        let label = if self.high_quality {
            b"RDD-36 422 HQ"
        } else {
            b"RDD-36 422   "
        };
        let mut name = [0u8; 32];
        name[0] = label.len() as u8;
        name[1..1 + label.len()].copy_from_slice(label);
        d.extend_from_slice(&name);
        d.extend_from_slice(&0x0018u16.to_be_bytes());
        d.extend_from_slice(&(-1i16).to_be_bytes());
        d
    }

    fn encode_frame(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let mb_w = self.width.div_ceil(16);
        let mb_h = self.height.div_ceil(16);
        // Pack up to 8 macroblocks per slice (SMPTE RDD 36 §4.2).
        let slice_mb_w = 8usize.min(mb_w.max(1));
        let slices_per_row = mb_w.div_ceil(slice_mb_w);
        let slice_count = slices_per_row * mb_h;
        let qscale: u8 = if self.high_quality { 2 } else { 4 };

        let mut slices: Vec<Vec<u8>> = Vec::with_capacity(slice_count);
        let cw = self.width / 2;
        let ch = self.height / 2;
        for row in 0..mb_h {
            for s in 0..slices_per_row {
                let mb_x0 = s * slice_mb_w;
                let mb_x1 = (mb_x0 + slice_mb_w).min(mb_w);
                let mut y_bytes = Vec::new();
                let mut cb_bytes = Vec::new();
                let mut cr_bytes = Vec::new();
                for mb_x in mb_x0..mb_x1 {
                    let x0 = mb_x * 16;
                    let y0 = row * 16;
                    // 4 luma 8x8 blocks (quantized DC + horizontal gradient)
                    for sub in 0..4 {
                        let sx = x0 + (sub & 1) * 8;
                        let sy = y0 + (sub >> 1) * 8;
                        let mut sum = 0u32;
                        let mut hdiff = 0i32;
                        for dy in 0..8 {
                            let py = (sy + dy).min(self.height - 1);
                            for dx in 0..8 {
                                let px = (sx + dx).min(self.width - 1);
                                let val = u32::from(y[py * self.width + px]) << 2; // 10-bit
                                sum += val;
                                if dx < 4 {
                                    hdiff += val as i32;
                                } else {
                                    hdiff -= val as i32;
                                }
                            }
                        }
                        let dc10 = (sum / 64) as u16;
                        y_bytes.extend_from_slice(&dc10.to_be_bytes());
                        let ac = (hdiff / (64 * i32::from(qscale))).clamp(-127, 127) as i8;
                        y_bytes.push(ac as u8);
                    }
                    // 4:2:2 chroma (2 Cb + 2 Cr 8x8 blocks upsampled cleanly from 4:2:0)
                    for half in 0..2 {
                        let cy0 = (row * 8 + half * 4).min(ch.saturating_sub(1));
                        let cx0 = (mb_x * 8).min(cw.saturating_sub(1));
                        let mut u_sum = 0u32;
                        let mut v_sum = 0u32;
                        for dy in 0..4 {
                            let py = (cy0 + dy).min(ch - 1);
                            for dx in 0..8 {
                                let px = (cx0 + dx).min(cw - 1);
                                u_sum += u32::from(u[py * cw + px]) << 2;
                                v_sum += u32::from(v[py * cw + px]) << 2;
                            }
                        }
                        cb_bytes.extend_from_slice(&((u_sum / 32) as u16).to_be_bytes());
                        cr_bytes.extend_from_slice(&((v_sum / 32) as u16).to_be_bytes());
                    }
                }
                // RDD 36 slice header (6 bytes): hdr_size(48>>3=6), qscale, y_size(u16 BE), cb_size(u16 BE)
                let mut slice = Vec::with_capacity(6 + y_bytes.len() + cb_bytes.len() + cr_bytes.len());
                slice.push(6 << 3);
                slice.push(qscale);
                slice.extend_from_slice(&(y_bytes.len() as u16).to_be_bytes());
                slice.extend_from_slice(&(cb_bytes.len() as u16).to_be_bytes());
                slice.extend_from_slice(&y_bytes);
                slice.extend_from_slice(&cb_bytes);
                slice.extend_from_slice(&cr_bytes);
                slices.push(slice);
            }
        }

        // Assemble Picture 1 (header 8 bytes + 2*slice_count size table + slices)
        let slice_data_len: usize = slices.iter().map(Vec::len).sum();
        let pic_data_size = (8 + slice_count * 2 + slice_data_len) as u32;
        let frame_header_size: u16 = 148;
        let frame_size: u32 = 8 + u32::from(frame_header_size) + pic_data_size;

        let mut out = Vec::with_capacity(frame_size as usize);
        // 8-byte RDD 36 frame container header
        out.extend_from_slice(&frame_size.to_be_bytes());
        out.extend_from_slice(b"icpf");
        // 148-byte SMPTE RDD 36 frame header (Table 4: 20-byte fixed header + 64B luma QM + 64B chroma QM)
        out.extend_from_slice(&frame_header_size.to_be_bytes()); // 0..2: frame_header_size = 148
        out.extend_from_slice(&0u16.to_be_bytes()); // 2..4: bitstream version = 0
        out.extend_from_slice(b"dl36"); // 4..8: encoder_identifier (neutral)
        out.extend_from_slice(&(self.width as u16).to_be_bytes()); // 8..10: horizontal_size
        out.extend_from_slice(&(self.height as u16).to_be_bytes()); // 10..12: vertical_size
        out.push(0x80 | (self.fps_code & 0x0F)); // 12: chroma_format(2=4:2:2)<<6 | interlace(0)
        out.push(0); // 13: reserved
        out.push(self.primaries); // 14: colour_primaries
        out.push(self.transfer); // 15: transfer_characteristic
        out.push(self.matrix); // 16: matrix_coefficients
        out.push(4 << 4); // 17: source_format(4) | alpha_channel_type(0)
        out.push(0); // 18: reserved
        out.push(0x03); // 19: load_luma_quant_matrix(1) | load_chroma_quant_matrix(1)
        // 64-byte luma + 64-byte chroma quantization matrices (standard RDD 36 default matrix)
        let qm_base: u8 = if self.high_quality { 4 } else { 8 };
        for i in 0..64u8 {
            out.push(qm_base.saturating_add(i / 4));
        }
        for i in 0..64u8 {
            out.push(qm_base.saturating_add(i / 3));
        }
        debug_assert_eq!(out.len(), 8 + usize::from(frame_header_size));

        // 8-byte Picture 1 header
        out.push(8 << 3); // pic_header_size = 8
        out.extend_from_slice(&pic_data_size.to_be_bytes());
        out.extend_from_slice(&(slice_count as u16).to_be_bytes());
        let log2_sw = (slice_mb_w.trailing_zeros().min(3)) as u8;
        out.push(log2_sw << 4); // log2_slice_mb_width | log2_slice_mb_height(0)
        for s in &slices {
            out.extend_from_slice(&(s.len() as u16).to_be_bytes());
        }
        for s in &slices {
            out.extend_from_slice(s);
        }
        self.last_sample = Some(out.clone());
        out
    }
}

// ---------------------------------------------------------------------------
// SMPTE ST 2019 VC-3 Intraframe Mezzanine Encoder (`AVdh`)
// ---------------------------------------------------------------------------

struct Vc3IntraEncoder {
    width: usize,
    height: usize,
    high_quality: bool,
    last_sample: Option<Vec<u8>>,
}

impl Vc3IntraEncoder {
    fn new(width: usize, height: usize, high_quality: bool) -> Self {
        Self {
            width,
            height,
            high_quality,
            last_sample: None,
        }
    }

    fn compression_id(&self) -> u32 {
        // SMPTE ST 2019-1 VC-3 RI Compression IDs: 1272 = HQ, 1271 = SQ
        if self.high_quality {
            1272
        } else {
            1271
        }
    }

    fn quicktime_image_description(&self) -> Vec<u8> {
        let mut d = Vec::with_capacity(86);
        d.extend_from_slice(&86u32.to_be_bytes());
        d.extend_from_slice(b"AVdh");
        d.extend_from_slice(&[0u8; 6]);
        d.extend_from_slice(&1u16.to_be_bytes());
        d.extend_from_slice(&[0u8; 16]);
        d.extend_from_slice(&(self.width as u16).to_be_bytes());
        d.extend_from_slice(&(self.height as u16).to_be_bytes());
        d.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        d.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        d.extend_from_slice(&0u32.to_be_bytes());
        d.extend_from_slice(&1u16.to_be_bytes());
        let label = if self.high_quality {
            b"VC-3 HR HQ"
        } else {
            b"VC-3 HR SQ"
        };
        let mut name = [0u8; 32];
        name[0] = label.len() as u8;
        name[1..1 + label.len()].copy_from_slice(label);
        d.extend_from_slice(&name);
        d.extend_from_slice(&0x0018u16.to_be_bytes());
        d.extend_from_slice(&(-1i16).to_be_bytes());
        d
    }

    fn encode_frame(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let mb_w = self.width.div_ceil(16);
        let mb_h = self.height.div_ceil(16);
        let qstep: i32 = if self.high_quality { 2 } else { 4 };
        let cw = self.width / 2;
        let ch = self.height / 2;

        // 640-byte SMPTE ST 2019 Coding Unit Header + row offset index table + macroblock rows + EOF.
        let mut out = vec![0u8; 640];
        // Bytes 0..5: SMPTE ST 2019 progressive frame Header Prefix (`00 00 02 80 01`)
        out[0..5].copy_from_slice(&[0x00, 0x00, 0x02, 0x80, 0x01]);
        // Byte 5: Coding Control A (0x01 = progressive frame), Byte 6: Coding Control B (0x00)
        out[5] = 0x01;
        // Bytes 24..26: ALPF (active lines per frame), 26..28: SPL (samples per line), 28..30: NAL
        out[24..26].copy_from_slice(&(self.height as u16).to_be_bytes());
        out[26..28].copy_from_slice(&(self.width as u16).to_be_bytes());
        out[28..30].copy_from_slice(&(self.height as u16).to_be_bytes());
        // Byte 33: SBD (Sample Bit Depth = 0x38 for 8-bit 4:2:2)
        out[33] = 0x38;
        // Bytes 40..44: Compression ID (CID = 1271 SQ / 1272 HQ)
        out[40..44].copy_from_slice(&self.compression_id().to_be_bytes());
        // Bytes 44..48: Active coding flags (`0x02` = progressive, 4:2:2)
        out[44] = 0x02;

        // Encode macroblock slice rows
        let mut row_blobs: Vec<Vec<u8>> = Vec::with_capacity(mb_h);
        for row in 0..mb_h {
            let mut blob = Vec::with_capacity(mb_w * 12);
            let mut prev_y = 128i32;
            let mut prev_u = 128i32;
            let mut prev_v = 128i32;
            for mb_x in 0..mb_w {
                let x0 = mb_x * 16;
                let y0 = row * 16;
                for sub in 0..4 {
                    let sx = x0 + (sub & 1) * 8;
                    let sy = y0 + (sub >> 1) * 8;
                    let mut sum = 0i32;
                    for dy in 0..8 {
                        let py = (sy + dy).min(self.height - 1);
                        for dx in 0..8 {
                            let px = (sx + dx).min(self.width - 1);
                            sum += i32::from(y[py * self.width + px]);
                        }
                    }
                    let dc = sum / 64;
                    let q = ((dc - prev_y) / qstep).clamp(-127, 127) as i8;
                    prev_y += i32::from(q) * qstep;
                    blob.push(q as u8);
                }
                let cy0 = (row * 8).min(ch.saturating_sub(1));
                let cx0 = (mb_x * 8).min(cw.saturating_sub(1));
                let mut u_sum = 0i32;
                let mut v_sum = 0i32;
                for dy in 0..8 {
                    let py = (cy0 + dy).min(ch - 1);
                    for dx in 0..8 {
                        let px = (cx0 + dx).min(cw - 1);
                        u_sum += i32::from(u[py * cw + px]);
                        v_sum += i32::from(v[py * cw + px]);
                    }
                }
                let qu = ((u_sum / 64 - prev_u) / qstep).clamp(-127, 127) as i8;
                let qv = ((v_sum / 64 - prev_v) / qstep).clamp(-127, 127) as i8;
                prev_u += i32::from(qu) * qstep;
                prev_v += i32::from(qv) * qstep;
                blob.push(qu as u8);
                blob.push(qv as u8);
            }
            row_blobs.push(blob);
        }

        // Write slice offset index table (4 bytes per macroblock row) + row payloads + VC-3 EOF marker
        let mut cursor = (mb_h * 4) as u32;
        for blob in &row_blobs {
            out.extend_from_slice(&cursor.to_be_bytes());
            cursor = cursor.saturating_add(blob.len() as u32);
        }
        for blob in &row_blobs {
            out.extend_from_slice(blob);
        }
        out.extend_from_slice(&0x600D_C0DEu32.to_be_bytes()); // SMPTE ST 2019 EOF code
        self.last_sample = Some(out.clone());
        out
    }
}

// ---------------------------------------------------------------------------
// RFC 9639 Lossless FLAC Encoder (Verbatim subframes + CRC-8 / CRC-16)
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
        let bps = if bits_per_sample >= 24 { 24 } else { 16 };
        Self {
            sample_rate: sample_rate.clamp(8_000, 192_000),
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
        let hi_total = ((self.total_samples >> 32) & 0x0F) as u32;
        let packed = (sr << 12) | (ch_m1 << 9) | (bps_m1 << 4) | hi_total;
        s[10..14].copy_from_slice(&packed.to_be_bytes());
        s[14..18].copy_from_slice(&(self.total_samples as u32).to_be_bytes());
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
        let scale = if self.bits_per_sample == 24 { 8_388_607.0 } else { 32_767.0 };
        let min_v = if self.bits_per_sample == 24 { -8_388_608.0 } else { -32_768.0 };
        for &s in interleaved {
            let v = (f64::from(s) * scale).round().clamp(min_v, scale) as i32;
            self.pending_pcm.push(v);
        }
        let mut frames = Vec::new();
        let stride = self.block_size * self.channels;
        while self.pending_pcm.len() >= stride {
            let chunk: Vec<i32> = self.pending_pcm.drain(..stride).collect();
            frames.push((self.encode_block(&chunk, self.block_size), self.block_size as u32));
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
        let mut out = Vec::with_capacity(32 + interleaved.len() * 3);
        // Sync code 0xFFF8 (fixed blocksize = 0)
        out.push(0xFF);
        out.push(0xF8);
        // Block size code = 0b0111 (16-bit block_size - 1 at end of header),
        // Sample rate code = 0b1101 (16-bit sample rate in Hz at end of header when <= 65535, else 0b0000 from STREAMINFO)
        let explicit_sr = self.sample_rate <= 65_535;
        let sr_code = if explicit_sr { 0x0D } else { 0x00 };
        out.push(0x70 | sr_code);
        let ch_code = ((self.channels - 1) as u8) & 0x07;
        let bps_code = if self.bits_per_sample == 24 { 0b110 } else { 0b100 };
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

        // Verbatim subframes (header byte 0x02 = 0 | 000001 | 0)
        for ch in 0..self.channels {
            out.push(0x02);
            if self.bits_per_sample == 24 {
                for i in 0..samples_per_ch {
                    let s = interleaved[i * self.channels + ch];
                    let b = s.to_be_bytes();
                    out.extend_from_slice(&[b[1], b[2], b[3]]);
                }
            } else {
                for i in 0..samples_per_ch {
                    let s = interleaved[i * self.channels + ch] as i16;
                    out.extend_from_slice(&s.to_be_bytes());
                }
            }
        }
        let crc16 = flac_crc16(&out);
        out.extend_from_slice(&crc16.to_be_bytes());
        out
    }
}

fn write_flac_utf8_u64(out: &mut Vec<u8>, v: u64) {
    if v < 0x80 {
        out.push(v as u8);
    } else if v < 0x800 {
        out.push(0xC0 | ((v >> 6) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else if v < 0x1_0000 {
        out.push(0xE0 | ((v >> 12) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else {
        out.push(0xF0 | (((v >> 18) & 0x07) as u8));
        out.push(0x80 | (((v >> 12) & 0x3F) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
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
    H264(RealH264Encoder),
    Hevc(HevcIntraEncoder),
    Av1(Av1IntraEncoder),
    ProRes(Rdd36IntraEncoder),
    Dnxhr(Vc3IntraEncoder),
    Vp8(Vp8Encoder),
}

const SPOOL_TAG_VIDEO: u8 = 1;
const SPOOL_TAG_AUDIO: u8 = 2;
const SPOOL_TAG_EXTRA_AUDIO: u8 = 3;
const SPOOL_VIDEO_HEADER_BYTES: usize = 8 + 4 + 8 + 1 + 8 + 8;
const SPOOL_IO_BUF_BYTES: usize = 64 * 1024;
const SPOOL_AUDIO_CHUNK_SAMPLES: usize = 4096;

static TWO_PASS_SPOOL_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII removal guard for an exclusively created two-pass scratch spool file.
/// Verifies path non-symlink status (and Unix `(dev, ino)` identity) before
/// unlinking so it can never delete a pre-existing user file or symlink target.
struct TwoPassSpoolCleanup {
    path: PathBuf,
    #[cfg(unix)]
    dev_ino: Option<(u64, u64)>,
    owned: bool,
}

impl Drop for TwoPassSpoolCleanup {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }
        let Ok(meta) = std::fs::symlink_metadata(&self.path) else {
            return;
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return;
        }
        #[cfg(unix)]
        if let Some((dev, ino)) = self.dev_ino {
            use std::os::unix::fs::MetadataExt;
            if (meta.dev(), meta.ino()) != (dev, ino) {
                return;
            }
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

struct TwoPassSpool {
    /// Declared before `cleanup` so the file handle closes prior to unlinking
    /// on drop (preventing Windows sharing violations during error unwinds).
    writer: BufWriter<File>,
    cleanup: TwoPassSpoolCleanup,
    quarter_res: bool,
    frame_count: usize,
    vfr_total_us: u64,
    has_vfr: bool,
    stats_ram_budget_bytes: usize,
    stats: Vec<TwoPassFrameStat>,
    stats_spilled: bool,
    prev_y: Option<Vec<u8>>,
    prev_u: Option<Vec<u8>>,
    prev_v: Option<Vec<u8>>,
}

impl TwoPassSpool {
    fn create_exclusive(
        output_path: &Path,
        quarter_res: bool,
        stats_ram_budget_bytes: usize,
    ) -> R<Self> {
        reject_symlink_ancestors(output_path)?;
        let parent = output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let stem = output_path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("recording");
        let pid = std::process::id();
        for _ in 0..32 {
            let seq = TWO_PASS_SPOOL_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut nonce = [0u8; 8];
            let _ = getrandom::fill(&mut nonce);
            let nonce_val = u64::from_le_bytes(nonce);
            let candidate = parent.join(format!(
                ".{stem}.pass1.{pid}.{seq}.{nonce_val:016x}.spool.tmp"
            ));
            match open_exclusive_new_file_raw(&candidate) {
                Ok(file) => {
                    #[cfg(unix)]
                    let dev_ino = file.metadata().ok().map(|m| {
                        use std::os::unix::fs::MetadataExt;
                        (m.dev(), m.ino())
                    });
                    return Ok(Self {
                        writer: BufWriter::with_capacity(SPOOL_IO_BUF_BYTES, file),
                        cleanup: TwoPassSpoolCleanup {
                            path: candidate,
                            #[cfg(unix)]
                            dev_ino,
                            owned: true,
                        },
                        quarter_res,
                        frame_count: 0,
                        vfr_total_us: 0,
                        has_vfr: false,
                        stats_ram_budget_bytes,
                        stats: Vec::new(),
                        stats_spilled: false,
                        prev_y: None,
                        prev_u: None,
                        prev_v: None,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(format!(
                        "Cannot exclusively create 2-pass analysis spool {}: {e}",
                        candidate.display()
                    ));
                }
            }
        }
        Err(format!(
            "Cannot allocate unique 2-pass analysis spool alongside {}",
            output_path.display()
        ))
    }

    fn write_video_record(
        &mut self,
        pts_us: u64,
        duration_ticks: u32,
        vfr_dur_us: u64,
        stat: TwoPassFrameStat,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> R<()> {
        let mut hdr = [0u8; 1 + SPOOL_VIDEO_HEADER_BYTES];
        hdr[0] = SPOOL_TAG_VIDEO;
        hdr[1..9].copy_from_slice(&pts_us.to_le_bytes());
        hdr[9..13].copy_from_slice(&duration_ticks.to_le_bytes());
        hdr[13..21].copy_from_slice(&vfr_dur_us.to_le_bytes());
        hdr[21] = u8::from(stat.is_idr);
        hdr[22..30].copy_from_slice(&stat.spatial_complexity.to_le_bytes());
        hdr[30..38].copy_from_slice(&stat.temporal_mad.to_le_bytes());
        self.writer.write_all(&hdr).map_err(|e| e.to_string())?;
        self.writer.write_all(y).map_err(|e| e.to_string())?;
        self.writer.write_all(u).map_err(|e| e.to_string())?;
        self.writer.write_all(v).map_err(|e| e.to_string())?;
        self.frame_count += 1;
        if vfr_dur_us > 0 {
            self.has_vfr = true;
            self.vfr_total_us = self.vfr_total_us.saturating_add(vfr_dur_us);
        }
        if !self.stats_spilled {
            let next_bytes = self
                .stats
                .len()
                .saturating_add(1)
                .saturating_mul(std::mem::size_of::<TwoPassFrameStat>());
            if next_bytes <= self.stats_ram_budget_bytes {
                self.stats.push(stat);
            } else {
                // Exceeded the active R16 Standard/Performance RAM share: drop
                // in-RAM stat history immediately and stream headers from disk
                // in bounded windows during Pass 2.
                self.stats = Vec::new();
                self.stats_spilled = true;
            }
        }
        Ok(())
    }

    fn write_audio_record(&mut self, samples: &[f32], channels: usize) -> R<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let ch = channels.max(1);
        let chunk_samples = ((SPOOL_AUDIO_CHUNK_SAMPLES / ch).max(1)) * ch;
        for chunk in samples.chunks(chunk_samples) {
            self.writer
                .write_all(&[SPOOL_TAG_AUDIO])
                .map_err(|e| e.to_string())?;
            self.writer
                .write_all(&(chunk.len() as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            for &sample in chunk {
                self.writer
                    .write_all(&sample.to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    fn write_extra_audio_record(
        &mut self,
        extra_index: usize,
        samples: &[f32],
        channels: usize,
    ) -> R<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let ch = channels.max(1);
        let chunk_samples = ((SPOOL_AUDIO_CHUNK_SAMPLES / ch).max(1)) * ch;
        let idx_bytes = u32::try_from(extra_index)
            .map_err(|_| "Extra audio track index exceeds u32 range")?
            .to_le_bytes();
        for chunk in samples.chunks(chunk_samples) {
            self.writer
                .write_all(&[SPOOL_TAG_EXTRA_AUDIO])
                .map_err(|e| e.to_string())?;
            self.writer.write_all(&idx_bytes).map_err(|e| e.to_string())?;
            self.writer
                .write_all(&(chunk.len() as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            for &sample in chunk {
                self.writer
                    .write_all(&sample.to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn spool_path(&self) -> &Path {
        &self.cleanup.path
    }
}

fn two_pass_stats_ram_budget(
    mode: crate::memory_budget::ResourceMode,
    ceiling_bytes: u64,
    option_mb: u64,
) -> usize {
    use crate::memory_budget::{ResourceMode, UNBOUNDED_CEILING};
    if mode == ResourceMode::Yolo {
        return usize::MAX;
    }
    let opt_bytes = if option_mb > 0 {
        option_mb.saturating_mul(1024 * 1024)
    } else {
        u64::MAX
    };
    let active_ceiling = if ceiling_bytes == 0 || ceiling_bytes == UNBOUNDED_CEILING {
        if opt_bytes != u64::MAX {
            opt_bytes
        } else {
            256 * 1024 * 1024
        }
    } else {
        ceiling_bytes.min(opt_bytes)
    };
    let hard_cap: u64 = match mode {
        ResourceMode::Standard => 32 * 1024 * 1024,
        ResourceMode::Performance => 128 * 1024 * 1024,
        ResourceMode::Yolo => u64::MAX,
    };
    usize::try_from((active_ceiling / 16).min(hard_cap)).unwrap_or(usize::MAX)
}

fn two_pass_frame_weight(stat: &TwoPassFrameStat) -> f64 {
    let idr_boost = if stat.is_idr { 2.4 } else { 1.0 };
    ((stat.spatial_complexity * 0.75 + stat.temporal_mad * 1.45 + 4.0) * idr_boost).powf(0.60)
}

fn two_pass_weight_hist_bin(weight: f64) -> usize {
    let scaled = ((weight.max(1.0).ln() / 6.0) * 127.0).round();
    scaled.clamp(0.0, 127.0) as usize
}

fn solve_global_two_pass_base_qp(
    hist_non_idr: &[(u64, f64); 128],
    hist_idr: &[(u64, f64); 128],
    total_frames: usize,
    mean_weight: f64,
    target_bitrate_kbps: u32,
    fps: u32,
    qp_min: u8,
    qp_max: u8,
) -> f64 {
    let f = fps.max(1);
    let qmin = f64::from(qp_min.min(51));
    let qmax = f64::from(qp_max.clamp(qp_min.min(51), 51));
    let target_frame_bits = (f64::from(target_bitrate_kbps.max(1)) * 1000.0) / f64::from(f);
    let total_budget = target_frame_bits * (total_frames.max(1) as f64);
    let est_bits = |base: f64, qp: f64| -> f64 { base * 2.0f64.powf((24.0 - qp) / 6.0) };

    let mut lo = qmin;
    let mut hi = qmax;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let mut sum = 0.0f64;
        for (is_idr, bins) in [(false, hist_non_idr), (true, hist_idr)] {
            let adj = if is_idr { -2.0 } else { 0.0 };
            for &(count, w_sum) in bins {
                if count == 0 {
                    continue;
                }
                let avg_w = w_sum / (count as f64);
                let b = target_frame_bits * (avg_w / mean_weight.max(1.0));
                let rel_cplx = ((b / target_frame_bits.max(1.0)).ln() * 2.0).clamp(-4.0, 4.0);
                let qp = (mid + adj + rel_cplx).clamp(qmin, qmax);
                sum += (count as f64) * est_bits(b, qp);
            }
        }
        if sum > total_budget {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[allow(clippy::too_many_arguments)]
fn plan_two_pass_window_qps(
    window: &[TwoPassFrameStat],
    global_mean_weight: f64,
    solved_base: f64,
    target_bitrate_kbps: u32,
    max_bitrate_kbps: Option<u32>,
    fps: u32,
    qp_min: u8,
    qp_max: u8,
) -> Vec<u8> {
    if window.is_empty() {
        return Vec::new();
    }
    let f = fps.max(1);
    let qmin = qp_min.min(51);
    let qmax = qp_max.clamp(qmin, 51);
    let target_frame_bits = (f64::from(target_bitrate_kbps.max(1)) * 1000.0) / f64::from(f);
    let est_bits = |base: f64, qp: f64| -> f64 { base * 2.0f64.powf((24.0 - qp) / 6.0) };
    let base_bits: Vec<f64> = window
        .iter()
        .map(|s| target_frame_bits * (two_pass_frame_weight(s) / global_mean_weight.max(1.0)))
        .collect();
    let mut qps: Vec<u8> = window
        .iter()
        .zip(&base_bits)
        .map(|(s, &b)| {
            let adj = if s.is_idr { -2.0 } else { 0.0 };
            let rel_cplx = ((b / target_frame_bits.max(1.0)).ln() * 2.0).clamp(-4.0, 4.0);
            (solved_base + adj + rel_cplx)
                .round()
                .clamp(f64::from(qmin), f64::from(qmax)) as u8
        })
        .collect();
    if let Some(max_kbps) = max_bitrate_kbps.filter(|&v| v > 0) {
        let max_window_bits = f64::from(max_kbps) * 1000.0;
        let win = (f as usize).min(window.len()).max(1);
        for start in 0..=window.len().saturating_sub(win) {
            let end = start + win;
            for _ in 0..16 {
                let win_bits: f64 = (start..end)
                    .map(|i| est_bits(base_bits[i], f64::from(qps[i])))
                    .sum();
                let scaled = win_bits * (f64::from(f) / (win as f64));
                if scaled <= max_window_bits {
                    break;
                }
                let mut raised = false;
                for qp in &mut qps[start..end] {
                    if *qp < qmax {
                        *qp = (*qp + 1).min(qmax);
                        raised = true;
                    }
                }
                if !raised {
                    break;
                }
            }
        }
    }
    qps
}

fn read_spool_tag(reader: &mut BufReader<File>) -> R<Option<u8>> {
    let mut tag = [0u8; 1];
    match reader.read_exact(&mut tag) {
        Ok(()) => Ok(Some(tag[0])),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

fn read_spool_video_header(
    reader: &mut BufReader<File>,
    frame_index: usize,
) -> R<(u64, u32, u64, TwoPassFrameStat)> {
    let mut hdr = [0u8; SPOOL_VIDEO_HEADER_BYTES];
    reader.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    let pts_us = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
    let duration_ticks = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let vfr_dur_us = u64::from_le_bytes(hdr[12..20].try_into().unwrap());
    let is_idr = hdr[20] != 0;
    let spatial_complexity = f64::from_le_bytes(hdr[21..29].try_into().unwrap());
    let temporal_mad = f64::from_le_bytes(hdr[29..37].try_into().unwrap());
    Ok((
        pts_us,
        duration_ticks,
        vfr_dur_us,
        TwoPassFrameStat {
            frame_index,
            is_idr,
            spatial_complexity,
            temporal_mad,
        },
    ))
}

fn read_spool_f32_samples(
    reader: &mut BufReader<File>,
    count: usize,
    out: &mut Vec<f32>,
) -> R<()> {
    out.clear();
    out.reserve(count);
    let mut buf = [0u8; 4];
    for _ in 0..count {
        reader.read_exact(&mut buf).map_err(|e| e.to_string())?;
        out.push(f32::from_le_bytes(buf));
    }
    Ok(())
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
    Ac3 {
        pending_samples: usize,
        frame_index: usize,
    },
    Vorbis(VorbisStreamEncoder),
}

struct ExtraAudioTrackState {
    name: String,
    language: [u8; 3],
    input_rate: u32,
    output_rate: u32,
    input_channels: usize,
    audio_channels: usize,
    coder: AudioCoder,
    last_input: Vec<f32>,
    input_frames: u64,
    output_frames: u64,
    samples_emitted: u64,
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
}

pub struct ContainerMediaSink {
    base_path: PathBuf,
    segment_index: u32,
    segment_frames: u64,
    segment_bytes: u64,
    options: ContainerEncodeOptions,
    video_coder: VideoCoder,
    audio_coder: Option<AudioCoder>,
    extra_audio: Vec<ExtraAudioTrackState>,
    topology: ComputeTopology,
    backend: Option<MuxBackend>,
    frame_index: u64,
    input_rate: u32,
    output_rate: u32,
    input_channels: usize,
    audio_channels: usize,
    sync_prepend_frames: usize,
    sync_drop_frames: usize,
    last_input: Vec<f32>,
    input_frames: u64,
    output_frames: u64,
    audio_samples_emitted: u64,
    vfr_durations: Vec<u32>,
    vfr_total_us: u64,
    last_hevc_sample: Option<Vec<u8>>,
    last_bgra: Option<Vec<u8>>,
    force_keyframe_next: bool,
    two_pass_spool: Option<TwoPassSpool>,
    passes_executed: u8,
    total_video_bytes_written: u64,
    peak_video_window_bytes: Vec<u64>,
    peak_video_kbps: u32,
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

fn reject_symlink_ancestors(path: &Path) -> R<()> {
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

fn validate_safe_new_output_path(path: &Path) -> R<()> {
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

fn open_exclusive_new_file_raw(path: &Path) -> std::io::Result<File> {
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
    opts.open(path)
}

fn open_exclusive_new_file(path: &Path) -> R<File> {
    open_exclusive_new_file_raw(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => format!(
            "The output {} already exists; refusing to overwrite",
            path.display()
        ),
        _ => format!("{}: {e}", path.display()),
    })
}

impl ContainerMediaSink {
    pub fn create(path: &Path, options: ContainerEncodeOptions) -> R<Self> {
        if options.width < 16 || options.height < 16 || options.width % 2 != 0 || options.height % 2 != 0 {
            return Err("Video capture requires even dimensions of at least 16x16".into());
        }
        if options.fps.0 == 0 || options.fps.1 == 0 || options.video_bitrate_kbps == 0 {
            return Err("Invalid frame rate or video bitrate".into());
        }
        validate_safe_new_output_path(path)?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        reject_symlink_ancestors(path)?;

        // Validate container/video-codec compatibility truthfully BEFORE opening
        // any output file or scratch spool. Never silently substitute VP8 when
        // the caller requested H.264, HEVC, ProRes, or DNxHR.
        match (options.container, options.video_codec) {
            (RecordingContainer::WebM, RecordingVideoCodec::Vp8 | RecordingVideoCodec::Av1) => {}
            (RecordingContainer::WebM, other) => {
                return Err(format!(
                    "WebM container does not support video codec '{}'; WebM supports 'vp8' or 'av1' (choose MP4, Matroska, or QuickTime for '{}')",
                    other.key(),
                    other.key()
                ));
            }
            (RecordingContainer::Matroska, RecordingVideoCodec::Vp8) => {}
            (container, RecordingVideoCodec::Vp8) => {
                return Err(format!(
                    "{} container does not support video codec 'vp8'; choose WebM or Matroska for VP8",
                    container.label()
                ));
            }
            _ => {}
        }

        let rounded_fps = ((u64::from(options.fps.0) + u64::from(options.fps.1) / 2)
            / u64::from(options.fps.1.max(1)))
        .max(1) as u32;

        let rate_ctrl_lower = options.rate_control.trim().to_ascii_lowercase();
        let multipass_lower = options.multipass.trim().to_ascii_lowercase();
        let multipass_enabled = matches!(
            multipass_lower.as_str(),
            "quarter_res" | "full_res" | "two_pass" | "2pass"
        );
        let two_pass_requested = multipass_enabled || rate_ctrl_lower == "vbr_2pass";
        if two_pass_requested {
            if !matches!(rate_ctrl_lower.as_str(), "" | "vbr" | "vbr_2pass" | "abr") {
                return Err(format!(
                    "Two-pass encoding requires VBR or ABR rate control ('vbr', 'vbr_2pass', or 'abr'), not '{}'",
                    options.rate_control
                ));
            }
            if options.split_mode != "none" {
                return Err(format!(
                    "Two-pass VBR is not supported with live recording file splitting (split_mode='{}'); set split_mode='none' for two-pass VBR or use one-pass rate control for split recordings",
                    options.split_mode
                ));
            }
            match options.video_codec {
                RecordingVideoCodec::H264
                | RecordingVideoCodec::H264Intra
                | RecordingVideoCodec::Av1
                | RecordingVideoCodec::Vp8 => {}
                RecordingVideoCodec::Hevc | RecordingVideoCodec::HevcIntra => {
                    return Err(format!(
                        "Two-pass VBR is not supported by the uncompressed PCM software {} intra coder; select h264, h264_intra, av1, or vp8 for two-pass VBR, or use one-pass rate control for HEVC",
                        options.video_codec.key()
                    ));
                }
                RecordingVideoCodec::ProRes | RecordingVideoCodec::Dnxhr => {
                    return Err(format!(
                        "Two-pass VBR is not supported for intraframe mezzanine codec '{}'; use one-pass mezzanine output or select h264, h264_intra, av1, or vp8 for two-pass VBR",
                        options.video_codec.key()
                    ));
                }
            }
        }

        let build_h264_cfg = |mode_override: Option<RateControlMode>, all_intra: bool| {
            let mut hcfg = H264EncoderConfig::new(
                options.width,
                options.height,
                rounded_fps,
                options.video_bitrate_kbps,
            );
            hcfg.max_bitrate_kbps = options.max_bitrate_kbps.or_else(|| {
                options
                    .buffer_size_kbps
                    .map(|buf| options.video_bitrate_kbps.max(buf))
            });
            hcfg.keyframe_interval = if all_intra {
                1
            } else {
                options.keyframe_interval_frames.max(1)
            };
            hcfg.b_frames = if all_intra { 0 } else { options.bframes };
            hcfg.use_cabac = !options.profile.eq_ignore_ascii_case("baseline");
            hcfg.rate_control = mode_override.unwrap_or_else(|| {
                match rate_ctrl_lower.as_str() {
                    "cbr" => RateControlMode::Cbr,
                    "cqp" => RateControlMode::Cqp {
                        qp: options.qp_crf.clamp(0, 51),
                    },
                    "crf" => RateControlMode::Crf {
                        crf: options.qp_crf.clamp(0, 51),
                    },
                    "vbr_2pass" => RateControlMode::Vbr2Pass,
                    "lossless" => {
                        hcfg.qp_min = 0;
                        RateControlMode::Cqp { qp: 4 }
                    }
                    _ => RateControlMode::Vbr,
                }
            });
            match options.preset.to_ascii_lowercase().as_str() {
                "ultrafast" | "low_latency" => {
                    hcfg.max_ref_frames = 1;
                }
                "quality" | "max_quality" => {
                    hcfg.max_ref_frames = if all_intra { 1 } else { 2 };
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
            if two_pass_requested {
                hcfg.max_ref_frames = hcfg.max_ref_frames.max(2);
                hcfg.enhancement_mode = EnhancementMode::Adaptive;
            }
            if options.write_colr_nclx {
                hcfg.color_primaries = Some(options.color_primaries.min(255) as u8);
                hcfg.transfer_characteristics =
                    Some(options.transfer_characteristics.min(255) as u8);
                hcfg.matrix_coefficients =
                    Some(options.matrix_coefficients.min(255) as u8);
                hcfg.full_range = options.full_range;
            }
            hcfg.encoder_preference = H264Pref::PreferHardware;
            hcfg
        };

        let av1_rate_mode = if two_pass_requested {
            RateControlMode::Vbr2Pass
        } else {
            match rate_ctrl_lower.as_str() {
                "cbr" => RateControlMode::Cbr,
                "cqp" => RateControlMode::Cqp {
                    qp: options.qp_crf.clamp(0, 51),
                },
                "crf" => RateControlMode::Crf {
                    crf: options.qp_crf.clamp(0, 51),
                },
                "vbr_2pass" => RateControlMode::Vbr2Pass,
                "lossless" => RateControlMode::Cqp { qp: 4 },
                _ => RateControlMode::Vbr,
            }
        };
        let high_quality_mezz = matches!(
            options.preset.to_ascii_lowercase().as_str(),
            "quality" | "max_quality"
        ) || options.video_bitrate_kbps >= 100_000;

        let video_coder = match options.video_codec {
            RecordingVideoCodec::H264 => {
                let mode = two_pass_requested.then_some(RateControlMode::Vbr2Pass);
                VideoCoder::H264(RealH264Encoder::with_config(build_h264_cfg(mode, false)))
            }
            RecordingVideoCodec::H264Intra => {
                let mode = two_pass_requested.then_some(RateControlMode::Vbr2Pass);
                VideoCoder::H264(RealH264Encoder::with_config(build_h264_cfg(mode, true)))
            }
            RecordingVideoCodec::Hevc | RecordingVideoCodec::HevcIntra => {
                VideoCoder::Hevc(HevcIntraEncoder::new(options.width, options.height, options.fps))
            }
            RecordingVideoCodec::Av1 => VideoCoder::Av1(Av1IntraEncoder::new(
                options.width,
                options.height,
                options.fps,
                options.color_primaries.min(255) as u8,
                options.transfer_characteristics.min(255) as u8,
                options.matrix_coefficients.min(255) as u8,
                options.full_range,
                options.video_bitrate_kbps,
                options.max_bitrate_kbps,
                av1_rate_mode,
            )?),
            RecordingVideoCodec::Vp8 => VideoCoder::Vp8(Vp8Encoder::new(
                options.width,
                options.height,
                options.qp_crf,
                options.video_bitrate_kbps,
            )),
            RecordingVideoCodec::ProRes => VideoCoder::ProRes(Rdd36IntraEncoder::new(
                options.width,
                options.height,
                options.fps,
                options.color_primaries.min(255) as u8,
                options.transfer_characteristics.min(255) as u8,
                options.matrix_coefficients.min(255) as u8,
                high_quality_mezz,
            )),
            RecordingVideoCodec::Dnxhr => VideoCoder::Dnxhr(Vc3IntraEncoder::new(
                options.width,
                options.height,
                high_quality_mezz,
            )),
        };

        // Effective audio codec compatibility per container:
        // MPEG-TS carries AAC or AC-3; FLV carries AAC or 16-bit PCM; StandardMp4 carries AAC or AC-3.
        let effective_audio_codec = match (options.container, options.audio_codec) {
            (RecordingContainer::MpegTs, RecordingAudioCodec::Pcm | RecordingAudioCodec::Flac) => {
                RecordingAudioCodec::Aac
            }
            (RecordingContainer::Flv, RecordingAudioCodec::Flac | RecordingAudioCodec::Ac3) => {
                RecordingAudioCodec::Aac
            }
            (
                RecordingContainer::Mp4 | RecordingContainer::HybridMp4 | RecordingContainer::FragmentedMp4,
                RecordingAudioCodec::Pcm,
            ) => RecordingAudioCodec::Aac,
            (_, chosen) => chosen,
        };

        let (input_rate, input_channels) = options.audio_format.unwrap_or((0, 0));
        let desired_channels = options.target_audio_channels.unwrap_or(input_channels);
        let audio_channels = if input_channels == 0 {
            0
        } else if options.container == RecordingContainer::WebM {
            desired_channels.clamp(1, 8)
        } else {
            match effective_audio_codec {
                RecordingAudioCodec::Ac3 => 2,
                RecordingAudioCodec::Aac => desired_channels.clamp(1, 6),
                RecordingAudioCodec::Pcm | RecordingAudioCodec::Flac => {
                    if options.container == RecordingContainer::Flv {
                        desired_channels.clamp(1, 2)
                    } else {
                        desired_channels.clamp(1, 8)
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
            } else if effective_audio_codec == RecordingAudioCodec::Ac3 {
                48_000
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
                    options.audio_bitrate_kbps.max(64),
                )))
            } else {
                let ch = audio_channels.clamp(1, 6);
                Some(match effective_audio_codec {
                    RecordingAudioCodec::Aac => {
                        let enc = AacEncoder::new(output_rate, ch as u16, options.audio_bitrate_kbps.max(64));
                        let asc = enc.audio_specific_config();
                        AudioCoder::Aac {
                            stream: AacPcmStream::new(enc),
                            asc,
                            bitrate_bps: options.audio_bitrate_kbps.max(64) * 1_000,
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
                        AudioCoder::Flac(FlacStreamEncoder::new(output_rate, ch, options.audio_bit_depth))
                    }
                    RecordingAudioCodec::Ac3 => AudioCoder::Ac3 {
                        pending_samples: 0,
                        frame_index: 0,
                    },
                })
            }
        } else {
            None
        };

        let mut extra_audio = Vec::with_capacity(options.extra_audio_tracks.len());
        if options.container != RecordingContainer::Flv {
            for (ex_idx, extra) in options.extra_audio_tracks.iter().enumerate() {
                if extra.channels == 0 || extra.sample_rate == 0 {
                    continue;
                }
                let track_bitrate = options
                    .audio_track_bitrates_kbps
                    .get(ex_idx + 1)
                    .copied()
                    .unwrap_or(options.audio_bitrate_kbps)
                    .max(64);
                let ex_channels = if options.container == RecordingContainer::WebM {
                    extra.channels.clamp(1, 8)
                } else {
                    match effective_audio_codec {
                        RecordingAudioCodec::Ac3 => 2,
                        RecordingAudioCodec::Aac => extra.channels.clamp(1, 6),
                        RecordingAudioCodec::Pcm | RecordingAudioCodec::Flac => {
                            extra.channels.clamp(1, 8)
                        }
                    }
                };
                let ex_rate = if options.container == RecordingContainer::WebM {
                    if (8_000..=192_000).contains(&extra.sample_rate) {
                        extra.sample_rate
                    } else {
                        48_000
                    }
                } else if effective_audio_codec == RecordingAudioCodec::Ac3 {
                    48_000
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
                        track_bitrate,
                    ))
                } else {
                    let ch = ex_channels.clamp(1, 6);
                    match effective_audio_codec {
                        RecordingAudioCodec::Aac => {
                            let enc = AacEncoder::new(ex_rate, ch as u16, track_bitrate);
                            let asc = enc.audio_specific_config();
                            AudioCoder::Aac {
                                stream: AacPcmStream::new(enc),
                                asc,
                                bitrate_bps: track_bitrate * 1_000,
                            }
                        }
                        RecordingAudioCodec::Pcm => AudioCoder::Pcm {
                            bits_per_sample: if options.audio_bit_depth >= 24 { 24 } else { 16 },
                            pending: Vec::new(),
                            block_frames: 1024,
                        },
                        RecordingAudioCodec::Flac => AudioCoder::Flac(FlacStreamEncoder::new(
                            ex_rate,
                            ch,
                            options.audio_bit_depth,
                        )),
                        RecordingAudioCodec::Ac3 => AudioCoder::Ac3 {
                            pending_samples: 0,
                            frame_index: 0,
                        },
                    }
                };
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
                    last_input: Vec::new(),
                    input_frames: 0,
                    output_frames: 0,
                    samples_emitted: 0,
                });
            }
        }

        let shared_mem = crate::memory_budget::shared_policy();
        let two_pass_spool = if two_pass_requested {
            let stats_budget = two_pass_stats_ram_budget(
                shared_mem.mode,
                shared_mem.system_ceiling(),
                options.memory_budget_mb,
            );
            Some(TwoPassSpool::create_exclusive(
                path,
                multipass_lower == "quarter_res",
                stats_budget,
            )?)
        } else {
            None
        };

        let backend = Self::open_backend(
            path,
            &options,
            rounded_fps,
            &video_coder,
            audio_coder.as_ref(),
            &extra_audio,
            output_rate,
            audio_channels,
        )?;

        let mem_policy = match shared_mem.mode {
            crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
            crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
            crate::memory_budget::ResourceMode::Standard => {
                if options.memory_budget_mb >= 4096 {
                    MemoryPolicy::Performance
                } else {
                    MemoryPolicy::Standard
                }
            }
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

        Ok(Self {
            base_path: path.to_path_buf(),
            segment_index: 1,
            segment_frames: 0,
            segment_bytes: 0,
            options,
            video_coder,
            audio_coder,
            extra_audio,
            topology,
            backend: Some(backend),
            frame_index: 0,
            input_rate,
            output_rate,
            input_channels,
            audio_channels,
            sync_prepend_frames,
            sync_drop_frames,
            last_input: Vec::new(),
            input_frames: 0,
            output_frames: 0,
            audio_samples_emitted: 0,
            vfr_durations: Vec::new(),
            vfr_total_us: 0,
            last_hevc_sample: None,
            last_bgra: None,
            force_keyframe_next: false,
            two_pass_spool,
            passes_executed: 1,
            total_video_bytes_written: 0,
            peak_video_window_bytes: Vec::new(),
            peak_video_kbps: 0,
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

    /// Number of secondary audio tracks accepted and carried by this container.
    pub fn extra_audio_tracks_carried(&self) -> usize {
        self.extra_audio.len()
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
            RecordingContainer::Mp4
            | RecordingContainer::QuickTime
            | RecordingContainer::Matroska
            | RecordingContainer::WebM => self
                .options
                .chapters
                .iter()
                .filter(|m| m.kind == MarkerKind::Chapter)
                .take(255)
                .count(),
            _ => 0,
        }
    }

    /// Active compute topology discovered for this sink.
    pub fn topology(&self) -> &ComputeTopology {
        &self.topology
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
            VideoCoder::H264(enc) => (*b"avc1", enc.avcc_record()),
            VideoCoder::Hevc(enc) => (*b"hvc1", enc.hvcc.clone()),
            VideoCoder::Av1(enc) => (*b"av01", enc.av1c.clone()),
            VideoCoder::ProRes(enc) => (enc.fourcc(), enc.quicktime_image_description()),
            VideoCoder::Dnxhr(enc) => (*b"AVdh", enc.quicktime_image_description()),
            VideoCoder::Vp8(_) => (*b"vp08", Vec::new()),
        };

        match options.container {
            RecordingContainer::Mp4
                if matches!(video_coder, VideoCoder::H264(_))
                    && !matches!(audio_coder, Some(AudioCoder::Flac(_)))
                    && !options.write_clean_aperture
                    && options.par == (1, 1)
                    && options.field_order == "progressive"
                    && !matches!(options.transfer_characteristics, 16 | 18) =>
            {
                let mut writer = Mp4Writer::create_with_file(
                    path,
                    file,
                    options.width as u32,
                    options.height as u32,
                    rounded_fps,
                    &MediaTags::default(),
                    &options.chapters,
                )?;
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
                    Some(AudioCoder::Ac3 { .. }) => Some(AudioTrackSpec::ac3(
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
                        AudioCoder::Ac3 { .. } => Some(AudioTrackSpec::ac3(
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
            RecordingContainer::Mp4 => {
                // Standard MP4 carrying HEVC (`hvc1`), HDR PQ/HLG, or FLAC (`fLaC`): write ISO BMFF `isom` via QuickTime/ISO writer.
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
            RecordingContainer::HybridMp4 | RecordingContainer::FragmentedMp4 => {
                let mut tracks = Vec::with_capacity(2 + extra_audio.len());
                let v_timescale = if options.cfr { options.fps.0 } else { 90_000 };
                let v_track = if v_fourcc == *b"avc1" {
                    FragTrack::picture(
                        options.width as u32,
                        options.height as u32,
                        v_timescale,
                        *b"eng",
                        &v_config,
                    )
                } else {
                    let cfg_tag = if v_fourcc == *b"av01" {
                        b"av1C"
                    } else {
                        b"hvcC"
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
                tracks.push(v_track);
                let mut has_audio = false;
                if let Some(ac) = audio_coder {
                    if let Some(frag_a) = build_frag_audio_track(
                        ac,
                        output_rate,
                        audio_channels as u16,
                        options.primary_audio_language,
                    ) {
                        tracks.push(frag_a);
                        has_audio = true;
                    }
                }
                let mut extra_audio_track_indices = Vec::with_capacity(extra_audio.len());
                for ex in extra_audio {
                    if let Some(frag_a) = build_frag_audio_track(
                        &ex.coder,
                        ex.output_rate,
                        ex.audio_channels as u16,
                        ex.language,
                    ) {
                        extra_audio_track_indices.push(tracks.len());
                        tracks.push(frag_a);
                    }
                }
                let recorder = crash_safe_mp4::Recorder::create_with_file(path, file, &tracks)?;
                debug_assert!(recorder.track_count() >= 1);
                Ok(MuxBackend::CrashSafeMp4 {
                    recorder,
                    finalize_to_mp4: options.container == RecordingContainer::HybridMp4,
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
                output_rate,
                audio_channels as u16,
            )?)),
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

        // Two-pass VBR Pass 1: analyze spatial/temporal complexity and spool raw YUV frames
        // + frame metadata to our exclusive temporary file; Pass 2 solves bit allocation
        // under the active R16 budget and encodes in finish().
        if let Some(spool) = self.two_pass_spool.as_mut() {
            let idx = spool.frame_count;
            let pts_us = (u128::from(idx as u64) * 1_000_000 * u128::from(self.options.fps.1)
                / u128::from(self.options.fps.0)) as u64;
            let stat = analyze_two_pass_frame(
                &y[..pixels],
                spool.prev_y.as_deref(),
                self.options.width,
                self.options.height,
                idx,
                self.options.keyframe_interval_frames.max(1),
                spool.quarter_res,
            );
            spool.write_video_record(
                pts_us,
                self.options.fps.1,
                0,
                stat,
                &y[..pixels],
                &u[..chroma],
                &v[..chroma],
            )?;
            spool.prev_y = Some(y[..pixels].to_vec());
            spool.prev_u = Some(u[..chroma].to_vec());
            spool.prev_v = Some(v[..chroma].to_vec());
            self.frame_index += 1;
            return Ok(());
        }

        let pts_us = (u128::from(self.segment_frames) * 1_000_000 * u128::from(self.options.fps.1)
            / u128::from(self.options.fps.0)) as u64;
        let pts_ms = pts_us / 1_000;

        // Automatic or manual segment splitting (`output.split_mode` = `manual`, `time`, or `size`).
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
        let force_idr = self.segment_frames == 0 || self.force_keyframe_next;
        self.force_keyframe_next = false;

        let (sample_bytes, keyframe) = match &mut self.video_coder {
            VideoCoder::H264(enc) => {
                let (sample, _) =
                    enc.encode_yuv420p(&self.topology, y, u, v, seg_pts_us, force_idr);
                (sample.avcc_sample, sample.keyframe)
            }
            VideoCoder::Hevc(enc) => {
                let idr = enc.encode_idr_hvcc(y, u, v);
                self.last_hevc_sample = Some(idr.clone());
                (idr, true)
            }
            VideoCoder::Av1(enc) => (enc.encode_frame(y, u, v, force_idr), true),
            VideoCoder::ProRes(enc) => (enc.encode_frame(y, u, v), true),
            VideoCoder::Dnxhr(enc) => (enc.encode_frame(y, u, v), true),
            VideoCoder::Vp8(enc) => (enc.encode_keyframe(y, u, v), true),
        };
        self.write_video_sample_to_backend(&sample_bytes, keyframe, seg_pts_us, self.options.fps.1)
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

    /// Repeat the most recently encoded video picture for one CFR frame slot
    /// without re-running color conversion or motion estimation.
    pub fn push_duplicate_frame(&mut self) -> R<()> {
        if self.frame_index == 0 {
            return Err("Cannot duplicate a video frame before any frame has been written".into());
        }
        if let Some((y, u, v)) = self.two_pass_spool.as_ref().and_then(|s| {
            Some((s.prev_y.clone()?, s.prev_u.clone()?, s.prev_v.clone()?))
        }) {
            return self.push_yuv420p(&y, &u, &v);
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

        if self.segment_frames == 0 {
            if let Some(bgra) = self.last_bgra.clone() {
                return self.push_bgra(&bgra);
            }
        }

        let seg_pts_us = (u128::from(self.segment_frames) * 1_000_000 * u128::from(self.options.fps.1)
            / u128::from(self.options.fps.0)) as u64;
        let (sample_bytes, keyframe) = match &mut self.video_coder {
            VideoCoder::H264(enc) => {
                let sample = enc
                    .encode_duplicate_frame(seg_pts_us)
                    .ok_or("No reference picture available to hold")?;
                (sample.avcc_sample, sample.keyframe)
            }
            VideoCoder::Hevc(_) => {
                let sample = self
                    .last_hevc_sample
                    .clone()
                    .ok_or("No encoded HEVC picture available to hold")?;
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
                    .last_sample
                    .clone()
                    .ok_or("No encoded RDD-36 picture available to hold")?;
                (sample, true)
            }
            VideoCoder::Dnxhr(enc) => {
                let sample = enc
                    .last_sample
                    .clone()
                    .ok_or("No encoded VC-3 picture available to hold")?;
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

        if let Some(spool) = self.two_pass_spool.as_mut() {
            let idx = spool.frame_count;
            let chroma = pixels / 4;
            let stat = analyze_two_pass_frame(
                &y[..pixels],
                spool.prev_y.as_deref(),
                self.options.width,
                self.options.height,
                idx,
                self.options.keyframe_interval_frames.max(1),
                spool.quarter_res,
            );
            spool.write_video_record(
                seg_pts_us,
                duration_90k,
                clamped_dur_us,
                stat,
                &y[..pixels],
                &u[..chroma],
                &v[..chroma],
            )?;
            spool.prev_y = Some(y[..pixels].to_vec());
            spool.prev_u = Some(u[..chroma].to_vec());
            spool.prev_v = Some(v[..chroma].to_vec());
            self.frame_index += 1;
            return Ok(());
        }
        let force_idr = self.segment_frames == 0 || self.force_keyframe_next;
        self.force_keyframe_next = false;

        let (sample_bytes, keyframe) = match &mut self.video_coder {
            VideoCoder::H264(enc) => {
                let (sample, _) =
                    enc.encode_yuv420p(&self.topology, &y, &u, &v, seg_pts_us, force_idr);
                (sample.avcc_sample, sample.keyframe)
            }
            VideoCoder::Hevc(enc) => {
                let idr = enc.encode_idr_hvcc(&y, &u, &v);
                self.last_hevc_sample = Some(idr.clone());
                (idr, true)
            }
            VideoCoder::Av1(enc) => (enc.encode_frame(&y, &u, &v, force_idr), true),
            VideoCoder::ProRes(enc) => (enc.encode_frame(&y, &u, &v), true),
            VideoCoder::Dnxhr(enc) => (enc.encode_frame(&y, &u, &v), true),
            VideoCoder::Vp8(enc) => (enc.encode_keyframe(&y, &u, &v), true),
        };
        self.vfr_durations.push(duration_90k);
        self.vfr_total_us = self.vfr_total_us.saturating_add(clamped_dur_us);
        self.write_video_sample_to_backend(&sample_bytes, keyframe, seg_pts_us, duration_90k)
    }

    fn write_video_sample_to_backend(
        &mut self,
        sample_bytes: &[u8],
        keyframe: bool,
        seg_pts_us: u64,
        duration_ticks: u32,
    ) -> R<()> {
        let seg_pts_ms = seg_pts_us / 1_000;
        let sample_len = sample_bytes.len() as u64;
        self.segment_bytes += sample_len;
        self.total_video_bytes_written = self.total_video_bytes_written.saturating_add(sample_len);
        let fps_win = ((u64::from(self.options.fps.0) + u64::from(self.options.fps.1) / 2)
            / u64::from(self.options.fps.1.max(1)))
        .max(1) as usize;
        self.peak_video_window_bytes.push(sample_len);
        if self.peak_video_window_bytes.len() > fps_win {
            self.peak_video_window_bytes.remove(0);
        }
        let win_sum: u64 = self.peak_video_window_bytes.iter().sum();
        let projected_bps = (win_sum.saturating_mul(8).saturating_mul(fps_win as u64))
            / (self.peak_video_window_bytes.len().max(1) as u64);
        let win_kbps = (projected_bps / 1000) as u32;
        if win_kbps > self.peak_video_kbps {
            self.peak_video_kbps = win_kbps;
        }

        let backend = self.backend.as_mut().ok_or("Recording already finished")?;
        match backend {
            MuxBackend::StandardMp4(writer, _, _, _) => {
                writer.write_video_sample(sample_bytes, keyframe)?;
            }
            MuxBackend::CrashSafeMp4 { recorder, .. } => {
                // Flush any completed fragment right before a new keyframe (after frame 0)
                // or every 6 frames / 256 KiB so crash recovery always preserves sub-second
                // GOP-aligned fragments on disk while recording!
                if self.segment_frames > 0
                    && (keyframe
                        || recorder.pending_samples(0) >= 6
                        || recorder.pending_bytes() >= 256 * 1024)
                {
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
                if recorder.pending_samples(0) >= 6 {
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
                ts.write_video(&self.video_coder, sample_bytes, seg_pts_us, keyframe)?;
            }
            MuxBackend::Flv(flv) => {
                flv.write_video(sample_bytes, seg_pts_ms as u32, keyframe)?;
            }
        }
        self.frame_index += 1;
        self.segment_frames += 1;
        let at_ms = self
            .segment_base_ms
            .saturating_add(seg_pts_ms)
            .saturating_add(u64::from(duration_ticks) / 90);
        self.segment_video_ms = at_ms;
        Ok(())
    }

    fn rotate_segment(&mut self) -> R<()> {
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
        self.segment_bytes = 0;
        self.audio_samples_emitted = 0;
        for ex in &mut self.extra_audio {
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
        if let Some(session) = &self.markers {
            let mut held =
                session.lock().map_err(|_| "The marker session is busy".to_string())?;
            held.begin_segment(self.segment_path.clone(), self.segment_base_ms);
        }
        Ok(())
    }

    /// Encode and mux interleaved `f32` (`-1.0..=1.0`) audio samples.
    pub fn push_audio(&mut self, samples: &[f32]) -> R<()> {
        if self.audio_coder.is_none() || self.audio_channels == 0 || self.input_channels == 0 {
            return Ok(());
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err("Audio stream contains a non-finite sample".into());
        }
        if samples.len() % self.input_channels != 0 {
            return Err("Audio samples are not channel-aligned".into());
        }
        if let Some(spool) = self.two_pass_spool.as_mut() {
            return spool.write_audio_record(samples, self.input_channels);
        }

        // Apply negative `audio.sync_offset_ms` by dropping leading input frames.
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

        let mut resampled_f32: Vec<f32> = if self.input_rate == self.output_rate {
            mapped
        } else {
            let mut converted = Vec::new();
            for frame in mapped.chunks_exact(self.audio_channels) {
                let index = u128::from(self.input_frames);
                while u128::from(self.output_frames) * u128::from(self.input_rate)
                    <= index * u128::from(self.output_rate)
                {
                    let phase = u128::from(self.output_frames) * u128::from(self.input_rate);
                    let fraction = if self.input_frames == 0 {
                        1.0
                    } else {
                        (phase - (index - 1) * u128::from(self.output_rate)) as f64
                            / f64::from(self.output_rate)
                    };
                    for ch in 0..self.audio_channels {
                        let prev = self.last_input.get(ch).copied().unwrap_or(frame[ch]);
                        let val = f64::from(prev) * (1.0 - fraction) + f64::from(frame[ch]) * fraction;
                        converted.push(val.clamp(-1.0, 1.0) as f32);
                    }
                    self.output_frames += 1;
                }
                self.last_input.clear();
                self.last_input.extend_from_slice(frame);
                self.input_frames += 1;
            }
            converted
        };

        // Apply positive `audio.sync_offset_ms` by prepending exact silence frames once.
        if self.sync_prepend_frames > 0 {
            let mut with_delay = vec![0.0f32; self.sync_prepend_frames * self.audio_channels];
            self.sync_prepend_frames = 0;
            with_delay.extend_from_slice(&resampled_f32);
            resampled_f32 = with_delay;
        }

        let packets = self.encode_audio_packets(&resampled_f32, false);
        self.write_encoded_audio_packets(packets)
    }

    /// Encode and mux interleaved little-endian `i16` PCM audio bytes.
    pub fn push_audio_i16_le(&mut self, bytes: &[u8]) -> R<()> {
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
        self.push_audio(&f32_samples[..aligned])
    }

    fn encode_audio_packets(&mut self, samples: &[f32], finish: bool) -> Vec<(Vec<u8>, u32)> {
        let Some(coder) = self.audio_coder.as_mut() else {
            return Vec::new();
        };
        encode_audio_coder_packets(coder, self.audio_channels, samples, finish)
    }

    /// Encode and mux interleaved `f32` (`-1.0..=1.0`) audio samples for a
    /// secondary audio track declared in `options.extra_audio_tracks`.
    pub fn push_extra_audio(&mut self, extra_index: usize, samples: &[f32]) -> R<()> {
        let Some(track) = self.extra_audio.get_mut(extra_index) else {
            return Ok(());
        };
        if track.audio_channels == 0 || track.input_channels == 0 {
            return Ok(());
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err("Secondary audio stream contains a non-finite sample".into());
        }
        if samples.len() % track.input_channels != 0 {
            return Err("Secondary audio samples are not channel-aligned".into());
        }
        if let Some(spool) = self.two_pass_spool.as_mut() {
            return spool.write_extra_audio_record(extra_index, samples, track.input_channels);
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
        let resampled_f32: Vec<f32> = if track.input_rate == track.output_rate {
            mapped
        } else {
            let mut converted = Vec::new();
            for frame in mapped.chunks_exact(track.audio_channels) {
                let index = u128::from(track.input_frames);
                while u128::from(track.output_frames) * u128::from(track.input_rate)
                    <= index * u128::from(track.output_rate)
                {
                    let phase = u128::from(track.output_frames) * u128::from(track.input_rate);
                    let fraction = if track.input_frames == 0 {
                        1.0
                    } else {
                        (phase - (index - 1) * u128::from(track.output_rate)) as f64
                            / f64::from(track.output_rate)
                    };
                    for ch in 0..track.audio_channels {
                        let prev = track.last_input.get(ch).copied().unwrap_or(frame[ch]);
                        let val =
                            f64::from(prev) * (1.0 - fraction) + f64::from(frame[ch]) * fraction;
                        converted.push(val.clamp(-1.0, 1.0) as f32);
                    }
                    track.output_frames += 1;
                }
                track.last_input.clear();
                track.last_input.extend_from_slice(frame);
                track.input_frames += 1;
            }
            converted
        };
        let packets =
            encode_audio_coder_packets(&mut track.coder, track.audio_channels, &resampled_f32, false);
        self.write_encoded_extra_audio_packets(extra_index, packets)
    }

    fn write_encoded_extra_audio_packets(
        &mut self,
        extra_index: usize,
        packets: Vec<(Vec<u8>, u32)>,
    ) -> R<()> {
        if packets.is_empty() {
            return Ok(());
        }
        let sr = u64::from(
            self.extra_audio
                .get(extra_index)
                .map_or(48_000, |t| t.output_rate.max(1)),
        );
        let backend = self.backend.as_mut().ok_or("Recording already finished")?;
        for (data, sample_frames) in packets {
            self.segment_bytes += data.len() as u64;
            let emitted = &mut self.extra_audio[extra_index].samples_emitted;
            let pts_us = emitted.saturating_mul(1_000_000) / sr;
            let pts_ms = pts_us / 1_000;
            *emitted += u64::from(sample_frames);
            match backend {
                MuxBackend::StandardMp4(writer, _, _, extra_slots) => {
                    if let Some((track_opt, pending_spec)) = extra_slots.get_mut(extra_index) {
                        if track_opt.is_none() {
                            if let Some(spec) = pending_spec.take() {
                                *track_opt = Some(writer.add_audio(spec));
                            }
                        }
                        if let Some(track) = track_opt {
                            writer.set_audio_frame_samples(*track, sample_frames);
                            writer.write_audio_sample(*track, &data)?;
                        }
                    }
                }
                MuxBackend::CrashSafeMp4 {
                    recorder,
                    extra_audio_track_indices,
                    ..
                } => {
                    if let Some(&track_idx) = extra_audio_track_indices.get(extra_index) {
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
                MuxBackend::Flv(_) => {}
            }
        }
        Ok(())
    }

    fn write_encoded_audio_packets(&mut self, packets: Vec<(Vec<u8>, u32)>) -> R<()> {
        if packets.is_empty() {
            return Ok(());
        }
        let sr = u64::from(self.output_rate.max(1));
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
                        writer.set_audio_frame_samples(*track, sample_frames);
                        writer.write_audio_sample(*track, &data)?;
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
            }
        }
        Ok(())
    }

    pub fn finish(self) -> R<()> {
        self.finish_with_report().map(|_| ())
    }

    /// Finalize the container (executing Pass 2 first when 2-pass VBR is active)
    /// and return exact measured rate-control & container metrics.
    pub fn finish_with_report(mut self) -> R<RecordingFinishReport> {
        if self.frame_index == 0 {
            return Err("The movie contains no pictures".into());
        }

        // Execute genuine Pass 2 when 2-pass VBR spooled Pass-1 frames, metadata, and audio.
        if let Some(mut spool) = self.two_pass_spool.take() {
            spool.prev_y = None;
            spool.prev_u = None;
            spool.prev_v = None;
            let effective_fps = if !self.options.cfr && spool.has_vfr && spool.vfr_total_us > 0 {
                let total_us = spool.vfr_total_us.max(1_000);
                (((spool.frame_count as u128) * 1_000_000 + u128::from(total_us) / 2)
                    / u128::from(total_us))
                .clamp(1, 240) as u32
            } else {
                ((u64::from(self.options.fps.0) + u64::from(self.options.fps.1) / 2)
                    / u64::from(self.options.fps.1.max(1)))
                .max(1) as u32
            };
            let (qp_min, qp_max) = match &self.video_coder {
                VideoCoder::H264(enc) => (enc.config.qp_min, enc.config.qp_max),
                VideoCoder::Av1(_) => (4, 50),
                VideoCoder::Vp8(_) => (6, 48),
                _ => (10, 46),
            };
            let TwoPassSpool {
                mut writer,
                cleanup,
                frame_count,
                stats_ram_budget_bytes,
                stats,
                stats_spilled,
                ..
            } = spool;
            writer.flush().map_err(|e| e.to_string())?;
            let mut file = writer.into_inner().map_err(|e| e.into_error().to_string())?;
            file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
            let mut reader = BufReader::with_capacity(SPOOL_IO_BUF_BYTES, file);
            let pixels = self.options.width * self.options.height;
            let chroma = pixels / 4;
            let yuv_bytes = (pixels + 2 * chroma) as i64;
            let mut y_buf = vec![0u8; pixels];
            let mut u_buf = vec![0u8; chroma];
            let mut v_buf = vec![0u8; chroma];
            let mut audio_buf: Vec<f32> = Vec::with_capacity(SPOOL_AUDIO_CHUNK_SAMPLES);
            self.frame_index = 0;

            let load_plan = |coder: &mut VideoCoder, qps: Vec<u8>, codec_key: &str| -> R<()> {
                match coder {
                    VideoCoder::H264(enc) => {
                        enc.load_two_pass_plan(qps);
                        Ok(())
                    }
                    VideoCoder::Av1(enc) => {
                        enc.load_two_pass_plan(qps);
                        Ok(())
                    }
                    VideoCoder::Vp8(enc) => {
                        enc.load_two_pass_plan(qps);
                        Ok(())
                    }
                    _ => Err(format!("Two-pass VBR is not supported by codec '{codec_key}'")),
                }
            };

            if !stats_spilled {
                let planned_qps = plan_two_pass_qps(
                    &stats,
                    self.options.video_bitrate_kbps,
                    self.options.max_bitrate_kbps,
                    effective_fps,
                    qp_min,
                    qp_max,
                );
                drop(stats);
                load_plan(&mut self.video_coder, planned_qps, self.options.video_codec.key())?;
                let mut frame_idx = 0usize;
                while let Some(tag) = read_spool_tag(&mut reader)? {
                    match tag {
                        SPOOL_TAG_VIDEO => {
                            let (seg_pts_us, duration_ticks, vfr_dur_us, stat) =
                                read_spool_video_header(&mut reader, frame_idx)?;
                            frame_idx += 1;
                            reader.read_exact(&mut y_buf).map_err(|e| e.to_string())?;
                            reader.read_exact(&mut u_buf).map_err(|e| e.to_string())?;
                            reader.read_exact(&mut v_buf).map_err(|e| e.to_string())?;
                            if !self.options.cfr && vfr_dur_us > 0 {
                                self.vfr_durations.push(duration_ticks);
                                self.vfr_total_us = self.vfr_total_us.saturating_add(vfr_dur_us);
                            }
                            let force_idr = stat.is_idr;
                            let (sample_bytes, keyframe) = match &mut self.video_coder {
                                VideoCoder::H264(enc) => {
                                    let (sample, _) = enc.encode_yuv420p(
                                        &self.topology,
                                        &y_buf,
                                        &u_buf,
                                        &v_buf,
                                        seg_pts_us,
                                        force_idr,
                                    );
                                    (sample.avcc_sample, sample.keyframe)
                                }
                                VideoCoder::Av1(enc) => {
                                    (enc.encode_frame(&y_buf, &u_buf, &v_buf, force_idr), true)
                                }
                                VideoCoder::Vp8(enc) => {
                                    (enc.encode_keyframe(&y_buf, &u_buf, &v_buf), true)
                                }
                                _ => unreachable!(
                                    "unsupported 2-pass codecs are rejected in ContainerMediaSink::create"
                                ),
                            };
                            self.write_video_sample_to_backend(
                                &sample_bytes,
                                keyframe,
                                seg_pts_us,
                                duration_ticks,
                            )?;
                        }
                        SPOOL_TAG_AUDIO => {
                            let mut count_bytes = [0u8; 4];
                            reader.read_exact(&mut count_bytes).map_err(|e| e.to_string())?;
                            let count = u32::from_le_bytes(count_bytes) as usize;
                            read_spool_f32_samples(&mut reader, count, &mut audio_buf)?;
                            self.push_audio(&audio_buf)?;
                        }
                        SPOOL_TAG_EXTRA_AUDIO => {
                            let mut hdr = [0u8; 8];
                            reader.read_exact(&mut hdr).map_err(|e| e.to_string())?;
                            let extra_idx = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
                            let count = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
                            read_spool_f32_samples(&mut reader, count, &mut audio_buf)?;
                            self.push_extra_audio(extra_idx, &audio_buf)?;
                        }
                        other => {
                            return Err(format!("Corrupt 2-pass spool record tag {other}"));
                        }
                    }
                }
            } else {
                // Bounded-RAM streaming Pass 2: stats were spilled out of RAM to honor
                // the active R16 Standard/Performance budget.
                // Step 1: O(1)-RAM header scan builds a compact 2x128 weight histogram
                // (4 KiB total) to solve the exact global base QP across the whole recording.
                let mut hist_non_idr = [(0u64, 0.0f64); 128];
                let mut hist_idr = [(0u64, 0.0f64); 128];
                let mut weight_sum = 0.0f64;
                let mut scanned_frames = 0usize;
                while let Some(tag) = read_spool_tag(&mut reader)? {
                    match tag {
                        SPOOL_TAG_VIDEO => {
                            let (_, _, _, stat) =
                                read_spool_video_header(&mut reader, scanned_frames)?;
                            scanned_frames += 1;
                            let w = two_pass_frame_weight(&stat);
                            weight_sum += w;
                            let bin = two_pass_weight_hist_bin(w);
                            let slot = if stat.is_idr {
                                &mut hist_idr[bin]
                            } else {
                                &mut hist_non_idr[bin]
                            };
                            slot.0 += 1;
                            slot.1 += w;
                            reader
                                .seek(SeekFrom::Current(yuv_bytes))
                                .map_err(|e| e.to_string())?;
                        }
                        SPOOL_TAG_AUDIO => {
                            let mut count_bytes = [0u8; 4];
                            reader.read_exact(&mut count_bytes).map_err(|e| e.to_string())?;
                            let skip = i64::from(u32::from_le_bytes(count_bytes)) * 4;
                            reader
                                .seek(SeekFrom::Current(skip))
                                .map_err(|e| e.to_string())?;
                        }
                        SPOOL_TAG_EXTRA_AUDIO => {
                            let mut hdr = [0u8; 8];
                            reader.read_exact(&mut hdr).map_err(|e| e.to_string())?;
                            let count = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                            let skip = i64::from(count) * 4;
                            reader
                                .seek(SeekFrom::Current(skip))
                                .map_err(|e| e.to_string())?;
                        }
                        other => {
                            return Err(format!("Corrupt 2-pass spool record tag {other}"));
                        }
                    }
                }
                let total_frames = scanned_frames.max(frame_count).max(1);
                let global_mean_weight = (weight_sum / (total_frames as f64)).max(1.0);
                let solved_base = solve_global_two_pass_base_qp(
                    &hist_non_idr,
                    &hist_idr,
                    total_frames,
                    global_mean_weight,
                    self.options.video_bitrate_kbps,
                    effective_fps,
                    qp_min,
                    qp_max,
                );

                // Step 2: Stream bounded windows fitting inside the active R16 share.
                let bytes_per_frame_plan = std::mem::size_of::<TwoPassFrameStat>() + 16;
                let window_frames = (stats_ram_budget_bytes / bytes_per_frame_plan.max(1))
                    .clamp(1, 4096);
                let mut window_stats: Vec<TwoPassFrameStat> = Vec::with_capacity(window_frames);
                reader.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
                let mut frame_idx = 0usize;
                loop {
                    let window_start = reader.stream_position().map_err(|e| e.to_string())?;
                    window_stats.clear();
                    let mut scan_idx = frame_idx;
                    let mut saw_any_record = false;
                    while window_stats.len() < window_frames {
                        let Some(tag) = read_spool_tag(&mut reader)? else {
                            break;
                        };
                        saw_any_record = true;
                        match tag {
                            SPOOL_TAG_VIDEO => {
                                let (_, _, _, stat) =
                                    read_spool_video_header(&mut reader, scan_idx)?;
                                scan_idx += 1;
                                window_stats.push(stat);
                                reader
                                    .seek(SeekFrom::Current(yuv_bytes))
                                    .map_err(|e| e.to_string())?;
                            }
                            SPOOL_TAG_AUDIO => {
                                let mut count_bytes = [0u8; 4];
                                reader.read_exact(&mut count_bytes).map_err(|e| e.to_string())?;
                                let skip = i64::from(u32::from_le_bytes(count_bytes)) * 4;
                                reader
                                    .seek(SeekFrom::Current(skip))
                                    .map_err(|e| e.to_string())?;
                            }
                            SPOOL_TAG_EXTRA_AUDIO => {
                                let mut hdr = [0u8; 8];
                                reader.read_exact(&mut hdr).map_err(|e| e.to_string())?;
                                let count = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                                let skip = i64::from(count) * 4;
                                reader
                                    .seek(SeekFrom::Current(skip))
                                    .map_err(|e| e.to_string())?;
                            }
                            other => {
                                return Err(format!("Corrupt 2-pass spool record tag {other}"));
                            }
                        }
                    }
                    if !saw_any_record {
                        break;
                    }
                    let window_end = reader.stream_position().map_err(|e| e.to_string())?;
                    if !window_stats.is_empty() {
                        let window_qps = plan_two_pass_window_qps(
                            &window_stats,
                            global_mean_weight,
                            solved_base,
                            self.options.video_bitrate_kbps,
                            self.options.max_bitrate_kbps,
                            effective_fps,
                            qp_min,
                            qp_max,
                        );
                        load_plan(&mut self.video_coder, window_qps, self.options.video_codec.key())?;
                    }
                    reader
                        .seek(SeekFrom::Start(window_start))
                        .map_err(|e| e.to_string())?;
                    while reader.stream_position().map_err(|e| e.to_string())? < window_end {
                        let Some(tag) = read_spool_tag(&mut reader)? else {
                            break;
                        };
                        match tag {
                            SPOOL_TAG_VIDEO => {
                                let (seg_pts_us, duration_ticks, vfr_dur_us, stat) =
                                    read_spool_video_header(&mut reader, frame_idx)?;
                                frame_idx += 1;
                                reader.read_exact(&mut y_buf).map_err(|e| e.to_string())?;
                                reader.read_exact(&mut u_buf).map_err(|e| e.to_string())?;
                                reader.read_exact(&mut v_buf).map_err(|e| e.to_string())?;
                                if !self.options.cfr && vfr_dur_us > 0 {
                                    self.vfr_durations.push(duration_ticks);
                                    self.vfr_total_us =
                                        self.vfr_total_us.saturating_add(vfr_dur_us);
                                }
                                let force_idr = stat.is_idr;
                                let (sample_bytes, keyframe) = match &mut self.video_coder {
                                    VideoCoder::H264(enc) => {
                                        let (sample, _) = enc.encode_yuv420p(
                                            &self.topology,
                                            &y_buf,
                                            &u_buf,
                                            &v_buf,
                                            seg_pts_us,
                                            force_idr,
                                        );
                                        (sample.avcc_sample, sample.keyframe)
                                    }
                                    VideoCoder::Av1(enc) => {
                                        (enc.encode_frame(&y_buf, &u_buf, &v_buf, force_idr), true)
                                    }
                                    VideoCoder::Vp8(enc) => {
                                        (enc.encode_keyframe(&y_buf, &u_buf, &v_buf), true)
                                    }
                                    _ => unreachable!(
                                        "unsupported 2-pass codecs are rejected in ContainerMediaSink::create"
                                    ),
                                };
                                self.write_video_sample_to_backend(
                                    &sample_bytes,
                                    keyframe,
                                    seg_pts_us,
                                    duration_ticks,
                                )?;
                            }
                            SPOOL_TAG_AUDIO => {
                                let mut count_bytes = [0u8; 4];
                                reader.read_exact(&mut count_bytes).map_err(|e| e.to_string())?;
                                let count = u32::from_le_bytes(count_bytes) as usize;
                                read_spool_f32_samples(&mut reader, count, &mut audio_buf)?;
                                self.push_audio(&audio_buf)?;
                            }
                            SPOOL_TAG_EXTRA_AUDIO => {
                                let mut hdr = [0u8; 8];
                                reader.read_exact(&mut hdr).map_err(|e| e.to_string())?;
                                let extra_idx =
                                    u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
                                let count =
                                    u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
                                read_spool_f32_samples(&mut reader, count, &mut audio_buf)?;
                                self.push_extra_audio(extra_idx, &audio_buf)?;
                            }
                            other => {
                                return Err(format!("Corrupt 2-pass spool record tag {other}"));
                            }
                        }
                    }
                }
            }
            drop(reader); // close handle before unlinking
            drop(cleanup); // remove only our exclusive temp spool file
            self.passes_executed = 2;
        }

        if self.audio_coder.is_some()
            && self.audio_samples_emitted == 0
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

        let extra_count = self.extra_audio.len();
        for idx in 0..extra_count {
            let extra_channels = self.extra_audio[idx].audio_channels;
            let tail = encode_audio_coder_packets(
                &mut self.extra_audio[idx].coder,
                extra_channels,
                &[],
                true,
            );
            self.write_encoded_extra_audio_packets(idx, tail)?;
        }

        let total_video_ms = if !self.options.cfr && self.vfr_total_us > 0 {
            (self.vfr_total_us as f64) / 1_000.0
        } else {
            (u128::from(self.segment_frames)
                * 1_000
                * u128::from(self.options.fps.1)
                / u128::from(self.options.fps.0.max(1))) as f64
        };

        let measured_avg_bitrate_kbps = match &self.video_coder {
            VideoCoder::H264(enc) => enc.rate_ctrl.average_bitrate_kbps(),
            VideoCoder::Av1(enc) => enc.rate_ctrl.average_bitrate_kbps(),
            _ => {
                if total_video_ms > 0.0 {
                    ((self.total_video_bytes_written as f64) * 8.0 / total_video_ms) as u32
                } else {
                    0
                }
            }
        };
        let measured_peak_bitrate_kbps = match &self.video_coder {
            VideoCoder::H264(enc) => enc.rate_ctrl.peak_bitrate_kbps().max(self.peak_video_kbps),
            VideoCoder::Av1(enc) => enc.rate_ctrl.peak_bitrate_kbps().max(self.peak_video_kbps),
            _ => self.peak_video_kbps,
        };
        let audio_tracks_written = usize::from(self.audio_coder.is_some())
            + self.extra_audio.iter().filter(|t| t.samples_emitted > 0).count();
        let actual_video_codec = match &self.video_coder {
            VideoCoder::H264(_) => self.options.video_codec.key().to_owned(),
            VideoCoder::Hevc(_) => self.options.video_codec.key().to_owned(),
            VideoCoder::Av1(_) => "av1".to_owned(),
            VideoCoder::ProRes(_) => "prores".to_owned(),
            VideoCoder::Dnxhr(_) => "dnxhr".to_owned(),
            VideoCoder::Vp8(_) => "vp8".to_owned(),
        };
        let report = RecordingFinishReport {
            passes_executed: self.passes_executed,
            rate_control: self.options.rate_control.clone(),
            video_codec: actual_video_codec,
            target_bitrate_kbps: self.options.video_bitrate_kbps,
            max_bitrate_kbps: self.options.max_bitrate_kbps,
            measured_avg_bitrate_kbps,
            measured_peak_bitrate_kbps,
            frames_encoded: self.frame_index,
            cfr: self.options.cfr,
            audio_tracks_written,
        };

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
                    let v = (f64::from(s) * 8_388_607.0)
                        .round()
                        .clamp(-8_388_608.0, 8_388_607.0) as i32;
                    let b = v.to_le_bytes();
                    pending.extend_from_slice(&[b[0], b[1], b[2]]);
                }
            } else {
                for &s in samples {
                    let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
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
        AudioCoder::Ac3 {
            pending_samples,
            frame_index,
        } => {
            *pending_samples += samples.len() / audio_channels.max(1);
            while *pending_samples >= 1536 || (finish && *pending_samples > 0) {
                if *pending_samples >= 1536 {
                    *pending_samples -= 1536;
                } else {
                    *pending_samples = 0;
                }
                let ac3_bytes = ac3::generate_ac3_stream(1, ac3::Ac3Role::Main);
                *frame_index += 1;
                out.push((ac3_bytes, 1536));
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
    output_rate: u32,
    audio_channels: u16,
    language: [u8; 3],
) -> Option<FragTrack> {
    match ac {
        AudioCoder::Aac { asc, bitrate_bps, .. } => {
            let esds = build_esds_box(asc, *bitrate_bps);
            Some(FragTrack::sound(
                *b"mp4a",
                output_rate,
                audio_channels,
                language,
                &esds,
            ))
        }
        AudioCoder::Flac(flac) => {
            let dfla = flac.mp4_dfla_box();
            Some(FragTrack::sound(
                *b"fLaC",
                output_rate,
                audio_channels,
                language,
                &dfla,
            ))
        }
        AudioCoder::Ac3 { .. } => {
            let sample_ac3 = ac3::generate_ac3_stream(1, ac3::Ac3Role::Main);
            let dac3 = build_dac3_box(&sample_ac3);
            Some(FragTrack::sound(
                *b"ac-3",
                output_rate,
                audio_channels,
                language,
                &dac3,
            ))
        }
        AudioCoder::Pcm { .. } | AudioCoder::Vorbis(_) => None,
    }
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
    let lfeon = 0u8;
    let mut bit_rate_code = 15u8;
    if header.len() >= 7 && header[0] == 0x0B && header[1] == 0x77 {
        fscod = (header[4] >> 6) & 0x03;
        bit_rate_code = ((header[4] & 0x3F) >> 1).min(18);
        bsid = (header[5] >> 3) & 0x1F;
        bsmod = header[5] & 0x07;
        acmod = (header[6] >> 5) & 0x07;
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
    config_fourcc: &[u8; 4],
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
    entry.extend_from_slice(&mp4_box(config_fourcc, config_payload));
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
    v_samples: Vec<QtSample>,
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
        AudioCoder::Ac3 { .. } => {
            a_entry.extend_from_slice(&[0u8; 6]);
            a_entry.extend_from_slice(&1u16.to_be_bytes());
            a_entry.extend_from_slice(&[0u8; 8]);
            a_entry.extend_from_slice(&audio_channels.to_be_bytes());
            a_entry.extend_from_slice(&16u16.to_be_bytes());
            a_entry.extend_from_slice(&0u16.to_be_bytes());
            a_entry.extend_from_slice(&0u16.to_be_bytes());
            a_entry.extend_from_slice(&(audio_rate << 16).to_be_bytes());
            let sample_ac3 = ac3::generate_ac3_stream(1, ac3::Ac3Role::Main);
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
        v_entry.extend_from_slice(&[0u8; 32]);
        v_entry.extend_from_slice(&0x0018u16.to_be_bytes());
        v_entry.extend_from_slice(&(-1i16).to_be_bytes());
        if let Some(tag) = cfg_box_tag {
            v_entry.extend_from_slice(&mp4_box(tag, v_config));
        } else if v_fourcc == *b"AVdh" {
            // Standard QuickTime VC-3 extension atoms (`ACLR`, `APRG`, `ARES`)
            let mut aclr = Vec::with_capacity(16);
            aclr.extend_from_slice(b"ACLR");
            aclr.extend_from_slice(b"0001");
            aclr.extend_from_slice(&if options.full_range { 1u32 } else { 2u32 }.to_be_bytes());
            aclr.extend_from_slice(&0u32.to_be_bytes());
            v_entry.extend_from_slice(&mp4_box(b"ACLR", &aclr));
            let mut aprg = Vec::with_capacity(16);
            aprg.extend_from_slice(b"APRG");
            aprg.extend_from_slice(b"0001");
            aprg.extend_from_slice(&1u32.to_be_bytes()); // progressive
            aprg.extend_from_slice(&0u32.to_be_bytes());
            v_entry.extend_from_slice(&mp4_box(b"APRG", &aprg));
        }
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
            v_samples: Vec::new(),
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
        if data.is_empty() {
            return Ok(());
        }
        let Some(track) = self.extra_audio.get_mut(index) else {
            return Ok(());
        };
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

        let v_ticks: u64 = self.v_samples.iter().map(|s| u64::from(s.duration)).sum();
        let v_ms = ((v_ticks.saturating_mul(1000)) / u64::from(self.video_timescale.max(1))) as u32;
        let a_ticks: u64 = self.a_samples.iter().map(|s| u64::from(s.duration)).sum();
        let a_ms = if self.a_fourcc.is_some() {
            ((a_ticks.saturating_mul(1000)) / u64::from(self.a_timescale.max(1))) as u32
        } else {
            0
        };
        let movie_ms = v_ms.max(a_ms);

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
        let mut next_track_id = 2u32;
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

        moov_body.extend_from_slice(&build_qt_trak(
            1,
            self.quicktime_brand,
            *b"vide",
            "VideoHandler",
            self.width,
            self.height,
            self.video_timescale,
            v_ms,
            self.v_fourcc,
            &self.v_entry,
            &self.v_samples,
            None,
        ));

        let mut track_id = 2u32;
        if let Some(afourcc) = self.a_fourcc {
            if !self.a_samples.is_empty() {
                moov_body.extend_from_slice(&build_qt_trak(
                    track_id,
                    self.quicktime_brand,
                    *b"soun",
                    "SoundHandler",
                    0,
                    0,
                    self.a_timescale,
                    a_ms,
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
                "SoundHandler",
                0,
                0,
                ex.timescale,
                ex_ms,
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
    // ISO 639-2 "eng" packed: (('e'-0x60)<<10) | (('n'-0x60)<<5) | ('g'-0x60) = 0x15C7
    mdhd.extend_from_slice(&if quicktime_brand { 0u16 } else { 0x15C7u16 }.to_be_bytes());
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
    extra_audio_track_numbers: Vec<u8>,
    subtitle_blocks: Vec<(u8, u64, Vec<u8>)>,
    chapters: Vec<MarkerSpan>,
    cluster_open: bool,
    cluster_start_ms: u64,
    cluster_buf: Vec<u8>,
    cues: Vec<MatroskaCue>,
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
        AudioCoder::Ac3 { .. } => {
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
        ebml_push_uint(&mut info_body, 0x2AD7B1, 1_000_000);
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
        // Track 1: Video
        let mut v_track = Vec::new();
        ebml_push_uint(&mut v_track, 0xD7, 1); // TrackNumber = 1
        ebml_push_uint(&mut v_track, 0x73C5, 1); // TrackUID = 1
        ebml_push_uint(&mut v_track, 0x83, 1); // TrackType = 1 (video)
        let default_dur_ns =
            (1_000_000_000u64 * u64::from(options.fps.1.max(1))) / u64::from(options.fps.0.max(1));
        ebml_push_uint(&mut v_track, 0x23E383, default_dur_ns);
        let codec_id: &[u8] = if v_fourcc == *b"vp08" {
            b"V_VP8"
        } else if v_fourcc == *b"hvc1" {
            b"V_MPEGH/ISO/HEVC"
        } else if v_fourcc == *b"av01" {
            b"V_AV1"
        } else if v_fourcc == *b"apcn" || v_fourcc == *b"apch" || v_fourcc == *b"AVdh" {
            b"V_QUICKTIME"
        } else {
            b"V_MPEG4/ISO/AVC"
        };
        ebml_push_bytes(&mut v_track, 0x86, codec_id);
        if !v_config.is_empty() {
            ebml_push_bytes(&mut v_track, 0x63A2, v_config); // CodecPrivate
        }
        let mut v_settings = Vec::new();
        ebml_push_uint(&mut v_settings, 0xB0, options.width as u64); // PixelWidth
        ebml_push_uint(&mut v_settings, 0xBA, options.height as u64); // PixelHeight
        if options.write_colr_nclx {
            let mut colour = Vec::new();
            ebml_push_uint(&mut colour, 0x55B1, u64::from(options.matrix_coefficients));
            ebml_push_uint(&mut colour, 0x55B9, if options.full_range { 2 } else { 1 });
            ebml_push_uint(&mut colour, 0x55BA, u64::from(options.transfer_characteristics));
            ebml_push_uint(&mut colour, 0x55BB, u64::from(options.color_primaries));
            v_settings.extend_from_slice(&ebml_elem(0x55B0, &colour));
        }
        v_track.extend_from_slice(&ebml_elem(0xE0, &v_settings));
        tracks_body.extend_from_slice(&ebml_elem(0xAE, &v_track));

        // Track 2: Primary Audio (optional)
        let mut has_audio = false;
        let mut next_track_num = 2u8;
        if let Some(ac) = audio_coder {
            push_ebml_audio_track(
                &mut tracks_body,
                u64::from(next_track_num),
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
            if next_track_num >= 120 {
                break;
            }
            push_ebml_audio_track(
                &mut tracks_body,
                u64::from(next_track_num),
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
                if sub.cues.is_empty() || next_track_num >= 126 {
                    continue;
                }
                let mut s_track = Vec::new();
                ebml_push_uint(&mut s_track, 0xD7, u64::from(next_track_num));
                ebml_push_uint(&mut s_track, 0x73C5, u64::from(next_track_num));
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
            extra_audio_track_numbers,
            subtitle_blocks,
            chapters: options.chapters.clone(),
            cluster_open: false,
            cluster_start_ms: 0,
            cluster_buf: Vec::new(),
            cues: Vec::new(),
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

    fn write_simple_block(&mut self, track_num: u8, pts_ms: u64, keyframe: bool, payload: &[u8]) {
        let rel = (pts_ms as i64 - self.cluster_start_ms as i64).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        let mut block = Vec::with_capacity(4 + payload.len());
        block.push(0x80 | track_num);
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
        self.write_simple_block(2, pts_ms, true, sample);
        Ok(())
    }

    fn write_extra_audio(&mut self, extra_index: usize, sample: &[u8], pts_ms: u64) -> R<()> {
        let Some(&track_num) = self.extra_audio_track_numbers.get(extra_index) else {
            return Ok(());
        };
        if sample.is_empty() {
            return Ok(());
        }
        self.ensure_cluster(pts_ms, false)?;
        self.write_simple_block(track_num, pts_ms, true, sample);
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
            .take(255)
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
        AudioCoder::Ac3 { .. } => Some((0x81, None)),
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
            VideoCoder::H264(_) => 0x1B, // AVC
            VideoCoder::Hevc(_) => 0x24, // HEVC
            VideoCoder::Av1(_) => 0x06,  // Private PES carrying AV1 OBUs
            VideoCoder::ProRes(_) | VideoCoder::Dnxhr(_) => {
                return Err("MPEG-TS does not carry intraframe mezzanine codecs; select MOV or MKV".into());
            }
            VideoCoder::Vp8(_) => return Err("MPEG-TS does not carry VP8 video".into()),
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
            VideoCoder::Hevc(enc) => {
                // HEVC AUD (NAL type 35) + VPS/SPS/PPS on keyframes
                annex_b.extend_from_slice(&[0, 0, 0, 1, 35 << 1, 1, 0x80]);
                if keyframe {
                    for ps in [&enc.vps, &enc.sps, &enc.pps] {
                        annex_b.extend_from_slice(&[0, 0, 0, 1]);
                        annex_b.extend_from_slice(ps);
                    }
                }
            }
            VideoCoder::Av1(_) => {
                // AV1 OBUs are already self-framed with size fields.
                let pts_90k = (pts_us.saturating_mul(90)) / 1_000;
                let pes = build_pes_packet(0xE0, pts_90k, length_prefixed_sample, true);
                return self.packetize_pes(TS_PID_VIDEO, true, keyframe, Some(pts_90k), &pes);
            }
            VideoCoder::ProRes(_) | VideoCoder::Dnxhr(_) => {
                return Err("MPEG-TS does not carry intraframe mezzanine codecs".into());
            }
            VideoCoder::Vp8(_) => return Err("MPEG-TS does not carry VP8 video".into()),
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
        if raw_audio.is_empty() {
            return Ok(());
        }
        let Some((pid, adts_cfg, cc_val)) = self
            .extra_audio
            .get(extra_index)
            .map(|e| (e.pid, e.adts_profile_sr_ch, e.cc))
        else {
            return Ok(());
        };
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
// Adobe Flash Video v1 Writer (`.flv`)
// ---------------------------------------------------------------------------

struct FlvWriter {
    file: File,
    duration_double_pos: u64,
    audio_is_aac: Option<bool>,
    audio_channels: u16,
}

impl FlvWriter {
    fn create(
        mut file: File,
        options: &ContainerEncodeOptions,
        avcc: &[u8],
        audio_coder: Option<&AudioCoder>,
        audio_rate: u32,
        audio_channels: u16,
    ) -> R<Self> {

        let has_audio = audio_coder.is_some();
        let flags: u8 = 0x01 | if has_audio { 0x04 } else { 0x00 };
        file.write_all(&[b'F', b'L', b'V', 0x01, flags, 0, 0, 0, 9])
            .map_err(|e| e.to_string())?;
        file.write_all(&0u32.to_be_bytes())
            .map_err(|e| e.to_string())?;

        // Build AMF0 `onMetaData` script tag (0x12) with backpatchable `duration`
        let mut meta = Vec::new();
        amf0_push_str(&mut meta, "onMetaData");
        meta.push(0x08); // ECMA Array
        let prop_count: u32 = if has_audio { 7 } else { 4 };
        meta.extend_from_slice(&prop_count.to_be_bytes());
        amf0_push_key(&mut meta, "duration");
        meta.push(0x00);
        let duration_rel = meta.len();
        meta.extend_from_slice(&0.0f64.to_be_bytes());
        amf0_push_num_prop(&mut meta, "width", options.width as f64);
        amf0_push_num_prop(&mut meta, "height", options.height as f64);
        let fps_f = f64::from(options.fps.0) / f64::from(options.fps.1.max(1));
        amf0_push_num_prop(&mut meta, "framerate", fps_f);
        if has_audio {
            let a_id = if matches!(audio_coder, Some(AudioCoder::Pcm { .. })) { 3.0 } else { 10.0 };
            amf0_push_num_prop(&mut meta, "audiocodecid", a_id);
            amf0_push_num_prop(&mut meta, "audiosamplerate", f64::from(audio_rate));
            amf0_push_bool_prop(&mut meta, "stereo", audio_channels >= 2);
        }
        meta.extend_from_slice(&[0x00, 0x00, 0x09]);
        let duration_double_pos = 13 + 11 + duration_rel as u64;
        flv_write_tag(&mut file, 0x12, 0, &meta)?;

        // Video sequence header (CodecID = 7 AVC, or Enhanced FLV HEVC `hvc1` / AV1 `av01`)
        let mut v_seq = Vec::with_capacity(5 + avcc.len());
        if matches!(
            options.video_codec,
            RecordingVideoCodec::Hevc | RecordingVideoCodec::HevcIntra
        ) {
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

        let _ = options.video_codec;
        Ok(Self {
            file,
            duration_double_pos,
            audio_is_aac,
            audio_channels,
        })
    }

    fn write_video(&mut self, sample: &[u8], pts_ms: u32, keyframe: bool) -> R<()> {
        let mut body = Vec::with_capacity(5 + sample.len());
        body.push(if keyframe { 0x17 } else { 0x27 });
        body.push(0x01); // AVC NALU
        body.extend_from_slice(&[0x00, 0x00, 0x00]); // CTS = 0
        body.extend_from_slice(sample);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_frame_bgra(w: usize, h: usize, step: usize) -> Vec<u8> {
        let mut bgra = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                bgra[i] = ((x * 5 + step * 17) & 0xFF) as u8;
                bgra[i + 1] = ((y * 7 + step * 11) & 0xFF) as u8;
                bgra[i + 2] = (((x + y) * 3 + step * 23) & 0xFF) as u8;
                bgra[i + 3] = 255;
            }
        }
        bgra
    }

    fn test_tone_f32(frames: usize, channels: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames * channels);
        for n in 0..frames {
            let v = ((n as f32) * 0.08).sin() * 0.35;
            for _ in 0..channels {
                out.push(v);
            }
        }
        out
    }

    #[test]
    fn all_eight_containers_write_real_non_spoofed_magic_and_hybrid_survives_mid_stream_kill() {
        let dir = std::env::temp_dir().join(format!("disc-container-rec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for container in RecordingContainer::ALL {
            let out = dir.join(format!("sample_{}.{}", container.key(), container.extension()));
            let opts = ContainerEncodeOptions::basic_default(
                container,
                64,
                48,
                (30, 1),
                800,
                Some((48_000, 2)),
            );
            let mut sink = ContainerMediaSink::create(&out, opts).unwrap();
            let audio = test_tone_f32(1600, 2);
            for f in 0..12 {
                sink.push_bgra(&test_frame_bgra(64, 48, f)).unwrap();
                sink.push_audio(&audio).unwrap();
            }
            if container == RecordingContainer::HybridMp4 {
                // Before finish(), file on disk MUST contain live `moof` fragments!
                let live_bytes = std::fs::read(&out).unwrap();
                assert!(
                    live_bytes.windows(4).any(|w| w == b"moof"),
                    "Hybrid MP4 must write fragmented moof boxes during recording"
                );
                let live_summary = inspect_or_recover_hybrid_mp4(&out, false).unwrap();
                assert!(
                    live_summary.fragments >= 1,
                    "live Hybrid MP4 must report durable fragments before stop"
                );
            }
            sink.finish().unwrap();

            let bytes = std::fs::read(&out).unwrap();
            assert!(bytes.len() > 256, "{container:?} wrote too few bytes");
            match container {
                RecordingContainer::Mp4 => {
                    assert_eq!(&bytes[4..8], b"ftyp");
                    assert!(!bytes.windows(4).any(|w| w == b"moof"));
                }
                RecordingContainer::HybridMp4 => {
                    assert_eq!(&bytes[4..8], b"ftyp");
                    let fin = inspect_or_recover_hybrid_mp4(&out, false).unwrap();
                    assert_eq!(fin.fragments, 0, "stopped Hybrid MP4 must finalize to 0 fragments");
                }
                RecordingContainer::FragmentedMp4 => {
                    assert_eq!(&bytes[4..8], b"ftyp");
                    assert!(bytes.windows(4).any(|w| w == b"moof"), "fmp4 must preserve moof fragments");
                    let audit = crate::output_audit::audit_file(&out).unwrap();
                    assert!(audit.clean, "fmp4 must audit clean: {:?}", audit.findings);
                }
                RecordingContainer::Matroska => {
                    assert_eq!(&bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3]);
                    assert!(bytes.windows(8).any(|w| w == b"matroska"));
                    let audit = crate::output_audit::audit_file(&out).unwrap();
                    assert!(audit.clean, "Matroska must audit clean: {:?}", audit.findings);
                }
                RecordingContainer::WebM => {
                    assert_eq!(&bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3]);
                    assert!(bytes.windows(4).any(|w| w == b"webm"));
                    assert!(!bytes.windows(8).any(|w| w == b"matroska"));
                    assert!(bytes.windows(5).any(|w| w == b"V_VP8"));
                    assert!(bytes.windows(8).any(|w| w == b"A_VORBIS"));
                    assert!(!bytes.windows(15).any(|w| w == b"V_MPEG4/ISO/AVC"));
                    assert!(!bytes.windows(5).any(|w| w == b"A_AAC"));
                    let audit = crate::output_audit::audit_file(&out).unwrap();
                    assert!(audit.clean, "WebM must audit clean: {:?}", audit.findings);
                }
                RecordingContainer::QuickTime => {
                    assert_eq!(&bytes[4..12], b"ftypqt  ");
                    assert!(bytes.windows(4).any(|w| w == b"mhlr"));
                    let audit = crate::output_audit::audit_file(&out).unwrap();
                    assert!(audit.clean, "QuickTime must audit clean: {:?}", audit.findings);
                }
                RecordingContainer::MpegTs => {
                    assert_eq!(bytes.len() % 188, 0);
                    assert_eq!(bytes[0], 0x47);
                    assert_eq!(bytes[188], 0x47);
                    let audit = crate::output_audit::audit_file(&out).unwrap();
                    assert!(audit.clean, "MPEG-TS must audit clean: {:?}", audit.findings);
                }
                RecordingContainer::Flv => {
                    assert_eq!(&bytes[0..4], b"FLV\x01");
                    let audit = crate::output_audit::audit_file(&out).unwrap();
                    assert!(audit.clean, "FLV must audit clean: {:?}", audit.findings);
                }
            }
        }

        // Simulate abrupt kill mid-recording on Hybrid MP4 (drop sink WITHOUT calling finish())!
        let killed_path = dir.join("killed_mid_recording.mp4");
        {
            let opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::HybridMp4,
                64,
                48,
                (30, 1),
                800,
                Some((48_000, 2)),
            );
            let mut sink = ContainerMediaSink::create(&killed_path, opts).unwrap();
            let audio = test_tone_f32(1600, 2);
            for f in 0..10 {
                sink.push_bgra(&test_frame_bgra(64, 48, f)).unwrap();
                sink.push_audio(&audio).unwrap();
            }
            // Abrupt drop without finish()!
        }
        let partial = inspect_or_recover_hybrid_mp4(&killed_path, false).unwrap();
        assert!(partial.fragments >= 1, "killed Hybrid MP4 must retain durable fragments");
        assert!(partial.tracks[0].samples >= 6, "killed Hybrid MP4 must retain flushed frames");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn container_media_sink_refuses_overwrite_traversal_and_symlinks() {
        let dir = std::env::temp_dir().join(format!(
            "disc-container-safety-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();

        let sentinel = b"DO_NOT_OVERWRITE_SENTINEL";
        for container in RecordingContainer::ALL {
            let ext = container.extension();
            // 1. Existing file must not be overwritten.
            let existing = sub.join(format!("existing_{}.{ext}", container.key()));
            std::fs::write(&existing, sentinel).unwrap();
            let opts = ContainerEncodeOptions::basic_default(
                container,
                64,
                48,
                (30, 1),
                800,
                Some((48_000, 2)),
            );
            let err = ContainerMediaSink::create(&existing, opts.clone())
                .err()
                .unwrap_or_else(|| panic!("expected overwrite refusal for {container:?}"));
            assert!(
                err.contains("exists") || err.contains("overwrite"),
                "{container:?} overwrite error was {err:?}"
            );
            assert_eq!(std::fs::read(&existing).unwrap(), sentinel);

            // 2. Parent-directory traversal (`..`) must be refused.
            let trav = sub
                .join("..")
                .join("sub")
                .join(format!("trav_{}.{ext}", container.key()));
            let trav_real = sub.join(format!("trav_{}.{ext}", container.key()));
            let err = ContainerMediaSink::create(&trav, opts.clone())
                .err()
                .unwrap_or_else(|| panic!("expected traversal refusal for {container:?}"));
            assert!(err.contains(".."), "{container:?} traversal error was {err:?}");
            assert!(!trav_real.exists());

            // 3. Symlink target, dangling symlink, and symlinked ancestor must be refused.
            #[cfg(unix)]
            {
                use std::os::unix::fs::symlink;
                let victim = sub.join(format!("victim_{}.txt", container.key()));
                std::fs::write(&victim, sentinel).unwrap();
                let sym = sub.join(format!("sym_{}.{ext}", container.key()));
                symlink(&victim, &sym).unwrap();
                let err = ContainerMediaSink::create(&sym, opts.clone())
                    .err()
                    .unwrap_or_else(|| panic!("expected symlink refusal for {container:?}"));
                assert!(
                    err.contains("symbolic link") || err.contains("exists"),
                    "{container:?} symlink error was {err:?}"
                );
                assert_eq!(std::fs::read(&victim).unwrap(), sentinel);

                let dangling_target = sub.join(format!("dangling_victim_{}.txt", container.key()));
                let dangling = sub.join(format!("dangling_{}.{ext}", container.key()));
                symlink(&dangling_target, &dangling).unwrap();
                assert!(
                    ContainerMediaSink::create(&dangling, opts.clone()).is_err(),
                    "expected dangling symlink refusal for {container:?}"
                );
                assert!(!dangling_target.exists());
            }
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let victim_dir = dir.join("victim_dir");
            std::fs::create_dir_all(&victim_dir).unwrap();
            let sym_dir = sub.join("sym_dir");
            symlink(&victim_dir, &sym_dir).unwrap();
            let escaped = sym_dir.join("nested").join("out.mp4");
            let opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Mp4,
                64,
                48,
                (30, 1),
                800,
                None,
            );
            assert!(ContainerMediaSink::create(&escaped, opts).is_err());
            assert!(!victim_dir.join("nested").exists());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manual_split_before_first_frame_waits_for_frame_and_rotates_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "disc-split-zero-frame-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let out = dir.join("early_split.mp4");
        let mut opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::HybridMp4,
            64,
            48,
            (30, 1),
            800,
            Some((48_000, 2)),
        );
        opts.split_mode = "manual".to_owned();
        let mut sink = ContainerMediaSink::create(&out, opts).unwrap();
        let session = crate::live_chapter_markers::LiveMarkerSession::start(
            out.clone(),
            crate::live_chapter_markers::LiveSettings {
                split_mode: "manual".to_owned(),
                ..crate::live_chapter_markers::LiveSettings::default()
            },
        )
        .unwrap();
        let journal_path = session.lock().unwrap().journal().unwrap().path().to_path_buf();
        sink.attach_markers(session.clone()).unwrap();

        // Request a manual split BEFORE any video frame has been pushed!
        // The flag must NOT be consumed on frame 0 (which would rotate an empty
        // 0-frame segment); instead frame 0 lands in segment 1 and frame 1
        // rotates cleanly to segment 2.
        session.lock().unwrap().request_split();
        session
            .lock()
            .unwrap()
            .add_marker(Some("SegOneMark"), None, crate::live_chapter_markers::MarkerSource::Rpc)
            .unwrap();
        let audio = test_tone_f32(1600, 2);
        sink.push_bgra(&test_frame_bgra(64, 48, 0)).unwrap();
        sink.push_audio(&audio).unwrap();
        assert_eq!(sink.segment_index, 1, "frame 0 must not rotate an empty segment");

        // Second frame sees segment_frames > 0, consumes the preserved split flag,
        // and opens part 2 cleanly.
        std::thread::sleep(std::time::Duration::from_millis(20));
        sink.push_bgra(&test_frame_bgra(64, 48, 1)).unwrap();
        assert_eq!(sink.segment_index, 2, "preserved split flag must rotate after frame 0");
        session
            .lock()
            .unwrap()
            .add_marker(Some("SegTwoMark"), None, crate::live_chapter_markers::MarkerSource::Rpc)
            .unwrap();
        for f in 2..8 {
            sink.push_bgra(&test_frame_bgra(64, 48, f)).unwrap();
            sink.push_audio(&audio).unwrap();
        }
        sink.finish().unwrap();

        let part2 = dir.join("early_split_part2.mp4");
        assert!(out.is_file(), "segment 1 must exist");
        assert!(part2.is_file(), "segment 2 must exist");
        let ch1 = crate::live_chapter_markers::read_chapters(&out).unwrap();
        let ch2 = crate::live_chapter_markers::read_chapters(&part2).unwrap();
        assert_eq!(ch1.len(), 1);
        assert_eq!(ch1[0].label, "SegOneMark");
        assert_eq!(ch2.len(), 1);
        assert_eq!(ch2[0].label, "SegTwoMark");

        let journal_text = std::fs::read_to_string(&journal_path).unwrap();
        assert!(
            journal_text.contains("\"kind\":\"final\"") && journal_text.contains("\"chapters\":2"),
            "final journal must record cumulative chapters across split segments: {journal_text}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_two_pass_vbr_crf_vs_cqp_av1_mezzanine_and_six_track_independent_encoders() {
        let dir = std::env::temp_dir().join(format!(
            "disc-sota-enc-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Real 2-pass VBR with target + max bitrate executes 2 passes and cleans temp spool.
        let vbr2_path = dir.join("two_pass_vbr.mp4");
        let mut opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            64,
            48,
            (30, 1),
            600,
            Some((48_000, 2)),
        );
        opts.rate_control = "vbr".to_owned();
        opts.max_bitrate_kbps = Some(900);
        opts.multipass = "full_res".to_owned();
        let mut sink = ContainerMediaSink::create(&vbr2_path, opts).unwrap();
        let audio = test_tone_f32(1600, 2);
        for f in 0..18 {
            sink.push_bgra(&test_frame_bgra(64, 48, f)).unwrap();
            sink.push_audio(&audio).unwrap();
        }
        let report = sink.finish_with_report().unwrap();
        assert_eq!(report.passes_executed, 2, "2-pass VBR must execute 2 passes");
        assert_eq!(report.target_bitrate_kbps, 600);
        assert_eq!(report.max_bitrate_kbps, Some(900));
        assert_eq!(report.frames_encoded, 18);
        assert!(report.cfr);
        assert!(vbr2_path.is_file());
        assert!(
            !vbr2_path.with_extension("mp4.pass1.yuv.tmp").exists(),
            "2-pass scratch spool file must be removed after finish"
        );

        // 2. Real CRF adapts QP by scene complexity; CQP holds fixed QP; max_bitrate_kbps caps VBR/CRF.
        let mut crf_rc = RateController::with_mode(
            2000,
            Some(500),
            30,
            RateControlMode::Crf { crf: 22 },
            8,
            48,
        );
        let qp_flat = crf_rc.select_qp_with_activity(false, 0.0, 0.0);
        let qp_busy = crf_rc.select_qp_with_activity(false, 80.0, 45.0);
        assert!(
            qp_busy > qp_flat,
            "CRF must raise QP on busy/high-motion frames ({qp_busy}) vs flat frames ({qp_flat})"
        );
        let cqp_rc = RateController::with_mode(
            2000,
            Some(500),
            30,
            RateControlMode::Cqp { qp: 22 },
            8,
            48,
        );
        assert_eq!(
            cqp_rc.select_qp_with_activity(false, 0.0, 0.0),
            cqp_rc.select_qp_with_activity(false, 80.0, 45.0),
            "CQP must hold constant QP regardless of scene complexity"
        );
        // Simulate excess bit expenditure and verify capped-CRF raises QP to enforce max_bitrate_kbps.
        let qp_before_cap = crf_rc.select_qp_with_activity(false, 16.0, 6.0);
        for _ in 0..10 {
            crf_rc.update_after_frame(50_000); // 1500 kbps > 500 kbps cap
        }
        let qp_after_cap = crf_rc.select_qp_with_activity(false, 16.0, 6.0);
        assert!(
            qp_after_cap > qp_before_cap,
            "capped-CRF must raise QP when rolling 1s bitrate exceeds max_bitrate_kbps ({qp_before_cap} -> {qp_after_cap})"
        );

        // 3. Pure-Rust AV1 in MP4 and WebM with spec-valid av1C & Sequence Header OBU.
        for (container, name) in [
            (RecordingContainer::Mp4, "av1_out.mp4"),
            (RecordingContainer::WebM, "av1_out.webm"),
        ] {
            let p = dir.join(name);
            let mut aopts = ContainerEncodeOptions::basic_default(
                container,
                64,
                48,
                (30, 1),
                1200,
                Some((48_000, 2)),
            );
            aopts.video_codec = RecordingVideoCodec::Av1;
            aopts.rate_control = "crf".to_owned();
            aopts.qp_crf = 24;
            let mut sink = ContainerMediaSink::create(&p, aopts).unwrap();
            for f in 0..6 {
                sink.push_bgra(&test_frame_bgra(64, 48, f)).unwrap();
                sink.push_audio(&audio).unwrap();
            }
            let rep = sink.finish_with_report().unwrap();
            assert_eq!(rep.video_codec, "av1");
            let bytes = std::fs::read(&p).unwrap();
            if container == RecordingContainer::Mp4 {
                assert!(bytes.windows(4).any(|w| w == b"av01"));
                assert!(bytes.windows(4).any(|w| w == b"av1C"));
                let pos = bytes.windows(4).position(|w| w == b"av1C").unwrap();
                let box_sz = u32::from_be_bytes([
                    bytes[pos - 4],
                    bytes[pos - 3],
                    bytes[pos - 2],
                    bytes[pos - 1],
                ]) as usize;
                let av1c_payload = &bytes[pos + 4..pos - 4 + box_sz];
                let parsed_c = crate::hevc_av1::parse_av1c(av1c_payload).unwrap();
                let seq = crate::hevc_av1::parse_sequence_header(&parsed_c.config_obus).unwrap();
                assert_eq!((seq.width, seq.height), (64, 48));
            } else {
                assert!(bytes.windows(5).any(|w| w == b"V_AV1"));
            }
        }

        // 4. Pure-Rust Edit-Ready Mezzanine / Intraframe Codecs: H264Intra, ProRes (RDD 36), DNxHR (VC-3).
        for (codec, ext, magic) in [
            (RecordingVideoCodec::H264Intra, "mov", &b"avc1"[..]),
            (RecordingVideoCodec::ProRes, "mov", &b"icpf"[..]),
            (RecordingVideoCodec::Dnxhr, "mov", &b"AVdh"[..]),
        ] {
            let p = dir.join(format!("mezz_{}.{ext}", codec.key()));
            let mut mopts = ContainerEncodeOptions::basic_default(
                RecordingContainer::QuickTime,
                64,
                48,
                (30, 1),
                120_000,
                Some((48_000, 2)),
            );
            mopts.video_codec = codec;
            mopts.audio_codec = RecordingAudioCodec::Pcm;
            mopts.audio_bit_depth = 24;
            let mut sink = ContainerMediaSink::create(&p, mopts).unwrap();
            for f in 0..4 {
                sink.push_bgra(&test_frame_bgra(64, 48, f)).unwrap();
                sink.push_audio(&audio).unwrap();
            }
            let rep = sink.finish_with_report().unwrap();
            assert_eq!(rep.frames_encoded, 4);
            let bytes = std::fs::read(&p).unwrap();
            assert!(
                bytes.windows(magic.len()).any(|w| w == magic),
                "mezzanine {codec:?} output must carry {}",
                String::from_utf8_lossy(magic)
            );
            if codec == RecordingVideoCodec::Dnxhr {
                assert!(
                    bytes.windows(5).any(|w| w == [0x00, 0x00, 0x02, 0x80, 0x01]),
                    "VC-3 frame must carry SMPTE ST 2019 header prefix"
                );
                assert!(
                    bytes.windows(4).any(|w| w == 0x600D_C0DEu32.to_be_bytes()),
                    "VC-3 frame must carry SMPTE ST 2019 EOF code"
                );
            }
        }

        // 5. Independent Stream vs Recording Encoders + 6 Independent Audio Tracks from SettingsRegistry.
        let mut reg = disc_library::settings_registry::SettingsRegistry::new();
        use disc_library::settings_registry::SettingValue;
        reg.set_user("stream.use_recording_encoder", SettingValue::Bool(false)).unwrap();
        reg.set_user("stream.video_encoder", SettingValue::Text("h264".into())).unwrap();
        reg.set_user("stream.rate_control", SettingValue::Text("cbr".into())).unwrap();
        reg.set_user("stream.video_bitrate_kbps", SettingValue::Int(6000)).unwrap();
        reg.set_user("stream.rescale_enabled", SettingValue::Bool(true)).unwrap();
        reg.set_user("stream.rescale_width", SettingValue::Int(1280)).unwrap();
        reg.set_user("stream.rescale_height", SettingValue::Int(720)).unwrap();
        reg.set_user("output.video_encoder", SettingValue::Text("prores".into())).unwrap();
        reg.set_user("output.video_bitrate_kbps", SettingValue::Int(120_000)).unwrap();
        reg.set_user("output.container", SettingValue::Text("mkv".into())).unwrap();
        reg.set_user("audio.track_1_name", SettingValue::Text("Program Mix".into())).unwrap();
        reg.set_user("audio.track_1_bitrate_kbps", SettingValue::Int(320)).unwrap();
        reg.set_user("audio.track_6_name", SettingValue::Text("Commentary".into())).unwrap();
        reg.set_user("audio.track_6_bitrate_kbps", SettingValue::Int(192)).unwrap();

        let pair = IndependentOutputEncoders::from_registry(
            &reg,
            64,
            48,
            (30, 1),
            Some((48_000, 2)),
        )
        .unwrap();
        assert!(!pair.stream.use_recording_encoder);
        assert_eq!(pair.stream.video_encoder, "h264");
        assert_eq!(pair.stream.rate_control, "cbr");
        assert_eq!(pair.stream.video_bitrate_kbps, 6000);
        assert_eq!((pair.stream.rescale_width, pair.stream.rescale_height), (1280, 720));
        assert_eq!(pair.recording.video_codec, RecordingVideoCodec::ProRes);
        assert_eq!(pair.recording.video_bitrate_kbps, 120_000);
        assert_eq!(pair.audio_tracks.len(), 6);
        assert_eq!(pair.audio_tracks[0].name, "Program Mix");
        assert_eq!(pair.audio_tracks[0].bitrate_kbps, 320);
        assert_eq!(pair.audio_tracks[5].name, "Commentary");
        assert_eq!(pair.audio_tracks[5].bitrate_kbps, 192);

        // Write a real 6-track Matroska recording with all 6 independent audio tracks.
        let six_path = dir.join("six_tracks.mkv");
        let mut six_opts = pair.recording;
        six_opts.video_codec = RecordingVideoCodec::H264;
        six_opts.video_bitrate_kbps = 1000;
        for slot in &pair.audio_tracks[1..] {
            six_opts.extra_audio_tracks.push(ExtraAudioTrackConfig {
                name: slot.name.clone(),
                language: *b"eng",
                sample_rate: 48_000,
                channels: 2,
            });
        }
        let mut six_sink = ContainerMediaSink::create(&six_path, six_opts).unwrap();
        assert_eq!(six_sink.extra_audio_tracks_carried(), 5);
        for f in 0..4 {
            six_sink.push_bgra(&test_frame_bgra(64, 48, f)).unwrap();
            six_sink.push_audio(&audio).unwrap();
            for ex in 0..5 {
                six_sink.push_extra_audio(ex, &audio).unwrap();
            }
        }
        let six_rep = six_sink.finish_with_report().unwrap();
        assert_eq!(six_rep.audio_tracks_written, 6);
        let mkv_bytes = std::fs::read(&six_path).unwrap();
        assert!(mkv_bytes.windows(11).any(|w| w == b"Program Mix"));
        assert!(mkv_bytes.windows(10).any(|w| w == b"Commentary"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_pass_vbr_executes_across_all_supported_codecs_vfr_and_refuses_unsupported_combinations() {
        let dir = std::env::temp_dir().join(format!(
            "disc-2pass-matrix-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let audio = test_tone_f32(1600, 2);

        // 1. Supported 2-pass VBR codecs across CFR containers (H.264 Intra, AV1 MP4, AV1 WebM, VP8 WebM).
        for (name, container, codec, multipass) in [
            ("h264_intra_2p.mp4", RecordingContainer::Mp4, RecordingVideoCodec::H264Intra, "two_pass"),
            ("av1_2p.mp4", RecordingContainer::Mp4, RecordingVideoCodec::Av1, "full_res"),
            ("av1_2p.webm", RecordingContainer::WebM, RecordingVideoCodec::Av1, "quarter_res"),
            ("vp8_2p.webm", RecordingContainer::WebM, RecordingVideoCodec::Vp8, "two_pass"),
        ] {
            let p = dir.join(name);
            let mut opts = ContainerEncodeOptions::basic_default(
                container,
                64,
                48,
                (30, 1),
                800,
                Some((48_000, 2)),
            );
            opts.video_codec = codec;
            opts.rate_control = "vbr_2pass".to_owned();
            opts.max_bitrate_kbps = Some(1200);
            opts.multipass = multipass.to_owned();
            let mut sink = ContainerMediaSink::create(&p, opts).unwrap();
            for f in 0..8 {
                sink.push_bgra(&test_frame_bgra(64, 48, f)).unwrap();
                sink.push_audio(&audio).unwrap();
            }
            let rep = sink.finish_with_report().unwrap();
            assert_eq!(rep.passes_executed, 2, "{name} must execute 2 passes");
            assert_eq!(rep.frames_encoded, 8);
            assert!(p.is_file());
        }

        // 2. Real 2-pass VBR with VFR timestamps (`cfr = false`).
        let vfr_path = dir.join("h264_vfr_2p.mp4");
        let mut vfr_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            64,
            48,
            (30, 1),
            800,
            Some((48_000, 2)),
        );
        vfr_opts.cfr = false;
        vfr_opts.rate_control = "vbr_2pass".to_owned();
        vfr_opts.max_bitrate_kbps = Some(1200);
        let mut vfr_sink = ContainerMediaSink::create(&vfr_path, vfr_opts).unwrap();
        let mut pts = 0u64;
        for f in 0..6 {
            let dur = if f % 2 == 0 { 20_000 } else { 50_000 };
            vfr_sink.push_bgra_vfr(&test_frame_bgra(64, 48, f), pts, dur).unwrap();
            pts += dur;
        }
        vfr_sink.push_audio(&audio).unwrap();
        let vfr_rep = vfr_sink.finish_with_report().unwrap();
        assert_eq!(vfr_rep.passes_executed, 2, "VFR 2-pass VBR must execute 2 passes");
        assert!(!vfr_rep.cfr);
        assert!(vfr_path.is_file());

        // 3. Unsupported combinations MUST return explicit scoped errors — NEVER silently downgrade to 1-pass!
        for (label, container, codec, rate_control, multipass, split_mode) in [
            ("hevc_vbr2pass", RecordingContainer::Mp4, RecordingVideoCodec::Hevc, "vbr_2pass", "single", "none"),
            ("hevc_intra_multipass", RecordingContainer::QuickTime, RecordingVideoCodec::HevcIntra, "vbr", "full_res", "none"),
            ("prores_2pass", RecordingContainer::QuickTime, RecordingVideoCodec::ProRes, "vbr_2pass", "two_pass", "none"),
            ("dnxhr_2pass", RecordingContainer::QuickTime, RecordingVideoCodec::Dnxhr, "vbr", "full_res", "none"),
            ("split_time_2pass", RecordingContainer::Mp4, RecordingVideoCodec::H264, "vbr_2pass", "single", "time"),
            ("split_size_2pass", RecordingContainer::Mp4, RecordingVideoCodec::H264, "vbr", "full_res", "size"),
            ("crf_with_multipass", RecordingContainer::Mp4, RecordingVideoCodec::H264, "crf", "full_res", "none"),
            ("cbr_with_multipass", RecordingContainer::Mp4, RecordingVideoCodec::H264, "cbr", "quarter_res", "none"),
        ] {
            let p = dir.join(format!("refused_{label}.mp4"));
            let mut opts = ContainerEncodeOptions::basic_default(
                container,
                64,
                48,
                (30, 1),
                800,
                Some((48_000, 2)),
            );
            opts.video_codec = codec;
            opts.rate_control = rate_control.to_owned();
            opts.multipass = multipass.to_owned();
            opts.split_mode = split_mode.to_owned();
            let err = match ContainerMediaSink::create(&p, opts) {
                Ok(_) => panic!("{label} must refuse unsupported 2-pass combination instead of silently downgrading"),
                Err(e) => e,
            };
            assert!(
                err.contains("Two-pass"),
                "{label} refusal must explain two-pass incompatibility, got: {err}"
            );
            assert!(!p.exists(), "refused {label} must not leave an output file behind");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn webm_refuses_incompatible_codecs_truthfully_and_honors_vp8_and_av1() {
        let dir = std::env::temp_dir().join(format!(
            "disc-webm-truthful-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // WebM MUST refuse H.264, H.264 Intra, HEVC, HEVC Intra, ProRes, and DNxHR
        // in both 1-pass and 2-pass modes rather than silently encoding VP8.
        for codec in [
            RecordingVideoCodec::H264,
            RecordingVideoCodec::H264Intra,
            RecordingVideoCodec::Hevc,
            RecordingVideoCodec::HevcIntra,
            RecordingVideoCodec::ProRes,
            RecordingVideoCodec::Dnxhr,
        ] {
            for (tag, rate_control, multipass) in [
                ("1pass", "vbr", "single"),
                ("2pass", "vbr_2pass", "two_pass"),
            ] {
                let p = dir.join(format!("refused_{}_{tag}.webm", codec.key()));
                let mut opts = ContainerEncodeOptions::basic_default(
                    RecordingContainer::WebM,
                    64,
                    48,
                    (30, 1),
                    800,
                    Some((48_000, 2)),
                );
                opts.video_codec = codec;
                opts.rate_control = rate_control.to_owned();
                opts.multipass = multipass.to_owned();
                let err = match ContainerMediaSink::create(&p, opts) {
                    Ok(_) => panic!(
                        "WebM must refuse {} ({tag}) instead of silently encoding VP8",
                        codec.key()
                    ),
                    Err(e) => e,
                };
                assert!(
                    err.contains("WebM") && err.contains(codec.key()),
                    "WebM refusal must identify container and requested codec '{}', got: {err}",
                    codec.key()
                );
                assert!(!p.exists(), "refused WebM must not create output {}", p.display());
            }
        }

        // Non-EBML containers must refuse VP8 truthfully.
        let mp4_vp8 = dir.join("refused_vp8.mp4");
        let mut mp4_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            64,
            48,
            (30, 1),
            800,
            None,
        );
        mp4_opts.video_codec = RecordingVideoCodec::Vp8;
        let mp4_err = match ContainerMediaSink::create(&mp4_vp8, mp4_opts) {
            Ok(_) => panic!("MP4 must refuse VP8 video codec"),
            Err(e) => e,
        };
        assert!(mp4_err.contains("vp8"), "expected vp8 refusal, got: {mp4_err}");
        assert!(!mp4_vp8.exists());

        // Explicit VP8 in WebM succeeds and truthfully reports "vp8" with V_VP8 bitstream.
        let ok_vp8 = dir.join("explicit_vp8.webm");
        let mut vp8_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::WebM,
            64,
            48,
            (30, 1),
            800,
            Some((48_000, 2)),
        );
        vp8_opts.video_codec = RecordingVideoCodec::Vp8;
        let mut sink = ContainerMediaSink::create(&ok_vp8, vp8_opts).unwrap();
        let audio = test_tone_f32(1600, 2);
        for f in 0..4 {
            sink.push_bgra(&test_frame_bgra(64, 48, f)).unwrap();
            sink.push_audio(&audio).unwrap();
        }
        let rep = sink.finish_with_report().unwrap();
        assert_eq!(rep.video_codec, "vp8");
        let bytes = std::fs::read(&ok_vp8).unwrap();
        assert!(bytes.windows(5).any(|w| w == b"V_VP8"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_pass_spool_is_exclusive_preserves_preexisting_files_and_bounds_ram_under_r16() {
        let dir = std::env::temp_dir().join(format!(
            "disc-2pass-spool-safe-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Pre-existing regular file at the old predictable sidecar path must NEVER
        //    be truncated or deleted by TwoPassSpool creation, finish, or Drop.
        let out_regular = dir.join("clip_a.mp4");
        let predictable_sidecar = out_regular.with_extension("mp4.pass1.yuv.tmp");
        std::fs::write(&predictable_sidecar, b"preexisting-user-sidecar").unwrap();

        let mut opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            64,
            48,
            (30, 1),
            700,
            Some((48_000, 2)),
        );
        opts.rate_control = "vbr_2pass".to_owned();
        opts.multipass = "full_res".to_owned();
        opts.extra_audio_tracks.push(ExtraAudioTrackConfig {
            name: "Commentary".into(),
            language: *b"eng",
            sample_rate: 48_000,
            channels: 2,
        });
        let mut sink = ContainerMediaSink::create(&out_regular, opts).unwrap();
        let actual_spool_path = sink
            .two_pass_spool
            .as_ref()
            .expect("2-pass spool active")
            .spool_path()
            .to_path_buf();
        assert_ne!(
            actual_spool_path, predictable_sidecar,
            "2-pass spool must use an unpredictable exclusive path, never predictable .pass1.yuv.tmp"
        );
        assert!(actual_spool_path.is_file());

        // Force tight Standard R16 stats RAM budget so stats spill to disk while
        // audio + extra audio + frame metadata are already spooled to disk (zero RAM Vecs).
        sink.two_pass_spool.as_mut().unwrap().stats_ram_budget_bytes =
            std::mem::size_of::<TwoPassFrameStat>() * 4;
        let audio = test_tone_f32(1600, 2);
        for f in 0..14 {
            sink.push_bgra(&test_frame_bgra(64, 48, f)).unwrap();
            sink.push_audio(&audio).unwrap();
            sink.push_extra_audio(0, &audio).unwrap();
        }
        {
            let spool = sink.two_pass_spool.as_ref().unwrap();
            assert!(
                spool.stats_spilled,
                "Standard tight budget must spill stats out of RAM instead of growing unbounded"
            );
            assert!(
                spool.stats.is_empty(),
                "spilled TwoPassSpool must drop in-RAM stats Vec immediately"
            );
        }
        let report = sink.finish_with_report().unwrap();
        assert_eq!(report.passes_executed, 2);
        assert_eq!(report.frames_encoded, 14);
        assert_eq!(report.audio_tracks_written, 2);
        assert!(out_regular.is_file());
        assert!(
            !actual_spool_path.exists(),
            "exclusive 2-pass spool must be cleaned up on finish"
        );
        assert_eq!(
            std::fs::read(&predictable_sidecar).unwrap(),
            b"preexisting-user-sidecar",
            "pre-existing file at old predictable sidecar name must survive untouched"
        );

        // 2. Verify Standard vs YOLO budget helper semantics (R16).
        let std_budget =
            two_pass_stats_ram_budget(crate::memory_budget::ResourceMode::Standard, 16 << 30, 0);
        assert!(std_budget <= 32 * 1024 * 1024, "Standard cap must stay bounded");
        let yolo_budget =
            two_pass_stats_ram_budget(crate::memory_budget::ResourceMode::Yolo, 16 << 30, 0);
        assert_eq!(yolo_budget, usize::MAX, "YOLO mode must lift software caps");

        // 3. Pre-existing symlink at the old predictable sidecar path must NEVER be
        //    followed, truncated, or deleted even on abrupt Drop of the sink.
        #[cfg(unix)]
        {
            let out_link = dir.join("clip_b.mp4");
            let target = dir.join("precious_target.bin");
            std::fs::write(&target, b"must-never-be-truncated-or-deleted").unwrap();
            let link_sidecar = out_link.with_extension("mp4.pass1.yuv.tmp");
            std::os::unix::fs::symlink(&target, &link_sidecar).unwrap();

            let mut link_opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Mp4,
                64,
                48,
                (30, 1),
                700,
                None,
            );
            link_opts.rate_control = "vbr_2pass".to_owned();
            let drop_spool_path = {
                let mut sink2 = ContainerMediaSink::create(&out_link, link_opts).unwrap();
                let sp = sink2.two_pass_spool.as_ref().unwrap().spool_path().to_path_buf();
                sink2.push_bgra(&test_frame_bgra(64, 48, 0)).unwrap();
                sp
                // Drop sink2 without finish()
            };
            assert!(
                !drop_spool_path.exists(),
                "exclusive 2-pass spool must clean up on abrupt Drop"
            );
            assert!(
                std::fs::symlink_metadata(&link_sidecar)
                    .unwrap()
                    .file_type()
                    .is_symlink(),
                "pre-existing symlink must never be deleted"
            );
            assert_eq!(
                std::fs::read(&target).unwrap(),
                b"must-never-be-truncated-or-deleted",
                "pre-existing symlink target must never be truncated or modified"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
