//! Encoder configuration and the packet scheduler both outputs share.
//!
//! The Studio mode records and streams through one packet stream: a config
//! packet first, then key frames on a fixed cadence with delta frames in
//! between, and audio packets interleaved by their own timeline. This module
//! owns the configuration, the schedule and the recording file format; the
//! codec itself is the operating system's (Media Foundation on Windows, the
//! driver encoder when the user forces hardware), and the bytes it produces
//! ride inside the packets scheduled here.
//!
//! The profile the picture is coded with is worked out from what the
//! machine's own encoders offer: the high efficiency codec at ten bits is
//! asked for first, the newest codec is the next place the negotiation can
//! land, and the baseline codec at eight bits is the last. Every change the
//! negotiation makes is recorded and the receipt names the codec and the
//! picture format that will really be used, so a studio session never claims
//! a picture was made in a way it was not.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use super::super::analysis::AudioChunk;
use super::super::config::{StudioSettings, EncoderPreference};
use super::super::frame::R;

use crate::hw_encoder_tuning::{
    self, CodecAdjustment, CodecProfile, CodecSupport, EncodeReceipt, GopProfile, PictureFormat,
    PixelFormat, RateControlMode, RateControlSettings, RateProfile, VideoCodec,
};

/// The codecs the studio's own picture paths carry into a file.
///
/// The recording path hands the composited picture to the platform's media
/// writer, which codes the codec the negotiation settled on and takes the
/// picture in the format that codec's depth names. The streaming path
/// carries the sound only, so it does not narrow the picture. The studio
/// asks the machine for the best profile its writer can take and hands the
/// picture over in the format that profile names, which is what keeps the
/// receipt true.
const PATH_CODECS: &[VideoCodec] = &[
    VideoCodec::H264,
    VideoCodec::Hevc,
    VideoCodec::Av1,
    VideoCodec::H264Intra,
    VideoCodec::HevcIntra,
];

/// The depth the studio's own picture paths carry.
const PATH_DEPTH: u32 = 10;

/// The profile the studio records with.
///
/// The profile names the codec the picture is coded with, the format the
/// picture is fed to the encoder in, the depth of that format, the rate
/// settings the encoder is given and the cadence of the key pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderProfile {
    /// The codec the picture is coded with.
    pub codec: VideoCodec,
    /// The format the picture is fed to the encoder in.
    pub pixel_format: PixelFormat,
    /// The number of bits one sample of each colour plane carries.
    pub bit_depth: u32,
    /// The rate settings the encoder is given.
    pub rate: RateProfile,
    /// How far the encoder looks ahead.
    pub lookahead_frames: u32,
    /// Whether a hardware encoder does the work.
    pub hardware: bool,
    /// The number of pictures between two key pictures.
    pub keyframe_interval_frames: u32,
}

impl EncoderProfile {
    /// The picture the encoder is fed for a composited frame.
    ///
    /// The composited frame arrives as eight bit four two zero. A profile
    /// that names the ten bit format gets the picture widened: every sample
    /// keeps its exact value and is placed in the top of a sixteen bit word,
    /// which is where the format keeps a ten bit sample. A profile that
    /// names eight bits gets the picture as it is.
    ///
    /// The bytes are appended to the buffer the caller owns, so a live
    /// capture reuses one buffer for every frame.
    pub fn prepare_picture(
        &self,
        nv12: &[u8],
        width: u32,
        height: u32,
        into: &mut Vec<u8>,
    ) -> R<()> {
        into.clear();
        if self.bit_depth >= 10 {
            let words = hw_encoder_tuning::widen_picture(nv12, width, height)
                .ok_or("The composited picture is too short for the canvas")?;
            into.reserve(words.len() * 2);
            for word in words {
                into.extend_from_slice(&word.to_le_bytes());
            }
        } else {
            into.extend_from_slice(nv12);
        }
        Ok(())
    }
}

/// Every change the studio's negotiation had to make.
///
/// The configuration is copied around the session, so the changes are kept in
/// a form that travels with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProfileChanges {
    items: [Option<CodecAdjustment>; hw_encoder_tuning::MAX_ADJUSTMENTS],
    count: usize,
}

impl ProfileChanges {
    /// The changes the negotiation made.
    pub fn from_adjustments(changes: &[CodecAdjustment]) -> Self {
        let mut items = [None; hw_encoder_tuning::MAX_ADJUSTMENTS];
        let count = changes.len().min(items.len());
        for (slot, change) in items.iter_mut().zip(changes.iter()) {
            *slot = Some(*change);
        }
        Self { items, count }
    }

    /// Record one more change.
    ///
    /// The list of changes is bounded, so a change that does not fit is
    /// refused rather than dropped: a change that is not recorded is a
    /// change nobody can see.
    pub fn push(&mut self, change: CodecAdjustment) -> R<()> {
        if self.count >= self.items.len() {
            return Err("The negotiation already recorded every change it can hold".into());
        }
        self.items[self.count] = Some(change);
        self.count += 1;
        Ok(())
    }

    /// The changes as the list the receipt carries.
    pub fn adjustments(&self) -> Vec<CodecAdjustment> {
        self.items[..self.count]
            .iter()
            .filter_map(|change| *change)
            .collect()
    }

    /// Whether the negotiation had to change anything.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The changes, one line each.
    pub fn describe(&self) -> Vec<String> {
        self.adjustments()
            .iter()
            .map(|change| change.describe())
            .collect()
    }
}

/// Everything the encoder needs to know about one output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderConfig {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub video_bitrate_kbps: u32,
    pub audio_bitrate_kbps: u32,
    pub audio_sample_rate: u32,
    pub audio_channels: u16,
    pub preference: EncoderPreference,
    /// The profile the picture is coded with.
    pub profile: EncoderProfile,
    /// Every change the negotiation had to make.
    pub changes: ProfileChanges,
}

impl EncoderConfig {
    /// Build the output configuration from the persisted Studio settings
    /// and the composited canvas size. The audio side follows the WASAPI
    /// loopback the Basic mode already standardised on: 48 kHz stereo.
    ///
    /// The profile is worked out from what the machine's own encoders offer,
    /// so the configuration always says what the picture will really be
    /// coded with.
    pub fn from_settings(studio: &StudioSettings, width: u32, height: u32) -> R<Self> {
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return Err(format!(
                "The encoder needs an even, non-empty canvas, got {width}x{height}"
            ));
        }
        // Any positive rate, frame rate or audio rate works: the machine and
        // the encoder bound what a recording can really carry, never a
        // product ceiling.
        if studio.fps == 0 {
            return Err("The studio capture rate must be positive".into());
        }
        if studio.video_bitrate_kbps == 0 {
            return Err("The video bitrate must be positive".into());
        }
        if studio.audio_bitrate_kbps == 0 {
            return Err("The audio bitrate must be positive".into());
        }
        if let Some(max_kbps) = studio.video_max_bitrate_kbps {
            if max_kbps < studio.video_bitrate_kbps {
                return Err(
                    "The maximum video bitrate must be at least the target video bitrate".into(),
                );
            }
        }
        if !(1..=2).contains(&studio.vbr_passes) {
            return Err("The VBR pass count must be 1 or 2".into());
        }
        if let Some(crf) = studio.crf_quality {
            if crf > 51 {
                return Err("The CRF quality must be between 0 and 51".into());
            }
        }
        let (profile, changes) = negotiate_profile_for_settings(
            studio,
            width,
            height,
            &crate::media::encoder_families(),
            PATH_CODECS,
            PATH_DEPTH,
        );
        Ok(Self {
            width,
            height,
            fps: studio.fps,
            video_bitrate_kbps: studio.video_bitrate_kbps,
            audio_bitrate_kbps: studio.audio_bitrate_kbps,
            audio_sample_rate: 48_000,
            audio_channels: 2,
            preference: studio.encoder,
            profile,
            changes,
        })
    }

    /// The receipt for the picture the studio records.
    ///
    /// The receipt names the codec and the picture format that will really be
    /// used, together with every change the negotiation had to make.
    pub fn receipt(&self) -> EncodeReceipt {
        EncodeReceipt {
            platform: hw_encoder_tuning::EncoderPlatform::host(),
            codec: self.profile.codec,
            pixel_format: self.profile.pixel_format,
            bit_depth: self.profile.bit_depth,
            hardware: self.profile.hardware,
            bitrate_kbps: self.profile.rate.target_bitrate_kbps,
            rate_control: self.profile.rate.mode,
            lookahead_frames: self.profile.lookahead_frames,
            adjustments: self.changes.adjustments(),
        }
    }

    /// The announcement a recording file carries.
    ///
    /// The file states the codec and the picture format it holds, so what is
    /// inside a recording never has to be guessed at.
    pub fn announcement(&self) -> String {
        let receipt = self.receipt();
        let mut text = format!(
            "codec={} format={} depth={} rate={} hardware={} bitrate={} max_bitrate={} passes={} \
             lookahead={} keyframes={}",
            receipt.codec.label(),
            receipt.pixel_format.label(),
            receipt.bit_depth,
            hw_encoder_tuning::mode_label(receipt.rate_control),
            receipt.hardware,
            receipt.bitrate_kbps,
            self.profile.rate.max_bitrate_kbps,
            self.profile.rate.passes,
            receipt.lookahead_frames,
            self.profile.keyframe_interval_frames,
        );
        if let Some(crf) = self.profile.rate.crf_quality {
            text.push_str(&format!(" crf={crf}"));
        }
        for change in receipt.changes() {
            text.push_str(" | ");
            text.push_str(&change);
        }
        text
    }
}

fn parse_studio_codec(raw: &str) -> VideoCodec {
    match raw.trim().to_ascii_lowercase().as_str() {
        "hevc" | "h265" | "h.265" => VideoCodec::Hevc,
        "av1" | "av01" => VideoCodec::Av1,
        "h264_intra" | "h264-intra" | "avc_intra" | "avc-intra" => VideoCodec::H264Intra,
        "hevc_intra" | "hevc-intra" | "h265_intra" | "h265-intra" => VideoCodec::HevcIntra,
        _ => VideoCodec::H264,
    }
}

fn parse_studio_rate_control(raw: &str, vbr_passes: u8) -> RateControlMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cbr" | "constant" | "constantbitrate" => RateControlMode::ConstantBitrate,
        "vbr_2pass" | "vbr2" | "vbr-2pass" | "2pass" | "twopass" => {
            RateControlMode::VariableBitrate2Pass
        }
        "vbr" | "vbr_1pass" | "vbr1" | "vbr-1pass" | "variable" | "variablebitrate" => {
            if vbr_passes >= 2 {
                RateControlMode::VariableBitrate2Pass
            } else {
                RateControlMode::VariableBitrate
            }
        }
        "cqp" | "constantquantizer" | "cq" => RateControlMode::ConstantQuantizer,
        "crf" | "constantratefactor" => RateControlMode::ConstantRateFactor,
        "lossless" => RateControlMode::Lossless,
        _ => RateControlMode::VariableBitrate,
    }
}

/// Negotiate the live Studio encoder profile directly from the saved
/// `StudioSettings` (honoring chosen codec including edit-ready All-Intra
/// mezzanine options, rate-control mode, explicit target+max bitrate, 1/2-pass
/// VBR, CRF quality, lookahead depth, and keyframe interval).
fn negotiate_profile_for_settings(
    studio: &StudioSettings,
    width: u32,
    height: u32,
    families: &[CodecSupport],
    path_codecs: &[VideoCodec],
    path_depth: u32,
) -> (EncoderProfile, ProfileChanges) {
    let hardware = !matches!(studio.encoder, EncoderPreference::Software);
    let requested_codec = parse_studio_codec(&studio.video_codec);
    let requested_rate_control = parse_studio_rate_control(&studio.rate_control, studio.vbr_passes);
    let request = CodecProfile {
        codec: requested_codec,
        bit_depth: requested_codec.default_bit_depth(),
        rate_control: requested_rate_control,
        lookahead_frames: studio.lookahead_frames,
        hardware,
    };
    let mut codec = crate::media::negotiate(&request, families);
    let mut changes = codec.adjustments.clone();

    if !path_codecs.contains(&codec.codec) {
        let allowed = path_codecs[0];
        changes.push(CodecAdjustment::CarryPath {
            asked: codec.codec,
            allowed,
            asked_depth: codec.bit_depth,
            allowed_depth: path_depth,
        });
        codec.codec = allowed;
        codec.bit_depth = codec.bit_depth.min(path_depth);
        codec.pixel_format = PixelFormat::for_bit_depth(codec.bit_depth);
    }

    let entry = families
        .iter()
        .find(|entry| entry.codec == codec.codec && entry.hardware == codec.hardware)
        .or_else(|| families.iter().find(|entry| entry.codec == codec.codec));
    match entry {
        Some(entry) => {
            if entry.hardware != codec.hardware {
                changes.push(CodecAdjustment::SoftwarePath);
                codec.hardware = entry.hardware;
            }
            if !entry.rate_control_modes.is_empty()
                && !entry.rate_control_modes.contains(&codec.rate_control)
            {
                let allowed = entry.rate_control_modes[0];
                changes.push(CodecAdjustment::RateControl {
                    asked: codec.rate_control,
                    allowed,
                });
                codec.rate_control = allowed;
            }
            if codec.bit_depth > entry.max_bit_depth {
                changes.push(CodecAdjustment::BitDepth {
                    asked: codec.bit_depth,
                    allowed: entry.max_bit_depth,
                });
                codec.bit_depth = entry.max_bit_depth;
                codec.pixel_format = PixelFormat::for_bit_depth(codec.bit_depth);
            }
        }
        None => {
            codec.hardware = false;
            changes.push(CodecAdjustment::SoftwarePath);
        }
    }
    codec.adjustments = changes.clone();

    let effective_passes = if codec.rate_control == RateControlMode::VariableBitrate2Pass {
        2
    } else {
        studio.vbr_passes.clamp(1, 2)
    };
    let rate = RateProfile::for_bitrate_bounds(
        studio.video_bitrate_kbps,
        studio.video_max_bitrate_kbps,
        codec.rate_control,
        effective_passes,
        studio.crf_quality,
    );
    let settings = RateControlSettings::for_rate(&rate, &codec);
    let keyframe_interval_frames = if codec.codec.is_intraframe() {
        1
    } else if studio.keyframe_interval_frames > 0 {
        studio.keyframe_interval_frames
    } else {
        GopProfile::for_format(PictureFormat::new(width, height, studio.fps))
            .keyframe_interval_frames
    };
    (
        EncoderProfile {
            codec: codec.codec,
            pixel_format: codec.pixel_format,
            bit_depth: codec.bit_depth,
            rate,
            lookahead_frames: settings.lookahead_frames,
            hardware: codec.hardware,
            keyframe_interval_frames,
        },
        ProfileChanges::from_adjustments(&changes),
    )
}

/// The profile the studio records with, worked out from what the machine's
/// own encoders offer.
///
/// The high efficiency codec at ten bits is asked for first and the newest
/// codec is the next place the negotiation can land; the baseline codec at
/// eight bits is the last. Whatever the machine offers, the picture has to be
/// one the studio's own writers can take, so the result is bounded by the
/// codecs those writers carry. Every change the negotiation makes is
/// recorded, so nothing is given up quietly.
fn negotiate_profile(
    width: u32,
    height: u32,
    fps: u32,
    bitrate_kbps: u32,
    preference: EncoderPreference,
    families: &[CodecSupport],
) -> (EncoderProfile, ProfileChanges) {
    negotiate_profile_for_paths(
        width,
        height,
        fps,
        bitrate_kbps,
        preference,
        families,
        PATH_CODECS,
        PATH_DEPTH,
    )
}

/// The profile the studio records with, for writers that carry the given
/// codecs at the given depth.
///
/// The paths the picture travels on decide what the picture may be: a codec
/// a writer cannot take would be a quiet downgrade, so the picture is
/// carried by the codec the writer takes.
fn negotiate_profile_for_paths(
    width: u32,
    height: u32,
    fps: u32,
    bitrate_kbps: u32,
    preference: EncoderPreference,
    families: &[CodecSupport],
    path_codecs: &[VideoCodec],
    path_depth: u32,
) -> (EncoderProfile, ProfileChanges) {
    // The user may ask for the software path, or leave the choice to the
    // machine, which prefers the hardware encoder and falls back to the
    // software one on its own.
    let hardware = !matches!(preference, EncoderPreference::Software);
    let request = CodecProfile {
        codec: VideoCodec::Hevc,
        bit_depth: 10,
        rate_control: RateControlMode::VariableBitrate,
        // A live capture wants the encoder to see a few pictures ahead, so
        // the rate control knows what the picture is going to cost before
        // it spends the rate on it. A machine whose encoder does its own
        // looking ahead takes none of these, and says so.
        lookahead_frames: 4,
        hardware,
    };
    let mut codec = crate::media::negotiate(&request, families);
    let mut changes = codec.adjustments.clone();

    // The studio's own writers decide what the picture may be.
    if !path_codecs.contains(&codec.codec) {
        let allowed = path_codecs[0];
        changes.push(CodecAdjustment::CarryPath {
            asked: codec.codec,
            allowed,
            asked_depth: codec.bit_depth,
            allowed_depth: path_depth,
        });
        codec.codec = allowed;
        codec.bit_depth = codec.bit_depth.min(path_depth);
        codec.pixel_format = PixelFormat::for_bit_depth(codec.bit_depth);
    }

    // The entry that describes the codec the studio will use: the one that
    // agrees with the machine about the encoder that takes the picture.
    let entry = families
        .iter()
        .find(|entry| entry.codec == codec.codec && entry.hardware == codec.hardware)
        .or_else(|| families.iter().find(|entry| entry.codec == codec.codec));
    match entry {
        Some(entry) => {
            if entry.hardware != codec.hardware {
                changes.push(CodecAdjustment::SoftwarePath);
                codec.hardware = entry.hardware;
            }
            if !entry.rate_control_modes.is_empty()
                && !entry.rate_control_modes.contains(&codec.rate_control)
            {
                let allowed = entry.rate_control_modes[0];
                changes.push(CodecAdjustment::RateControl {
                    asked: codec.rate_control,
                    allowed,
                });
                codec.rate_control = allowed;
            }
            if codec.bit_depth > entry.max_bit_depth {
                changes.push(CodecAdjustment::BitDepth {
                    asked: codec.bit_depth,
                    allowed: entry.max_bit_depth,
                });
                codec.bit_depth = entry.max_bit_depth;
                codec.pixel_format = PixelFormat::for_bit_depth(codec.bit_depth);
            }
        }
        None => {
            codec.hardware = false;
            changes.push(CodecAdjustment::SoftwarePath);
        }
    }
    codec.adjustments = changes.clone();

    let rate = RateProfile::for_bitrate(bitrate_kbps, codec.rate_control);
    let settings = RateControlSettings::for_rate(&rate, &codec);
    let gop = GopProfile::for_format(PictureFormat::new(width, height, fps));
    (
        EncoderProfile {
            codec: codec.codec,
            pixel_format: codec.pixel_format,
            bit_depth: codec.bit_depth,
            rate,
            lookahead_frames: settings.lookahead_frames,
            hardware: codec.hardware,
            keyframe_interval_frames: gop.keyframe_interval_frames,
        },
        ProfileChanges::from_adjustments(&changes),
    )
}

/// The kinds of packet the stream carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketKind {
    /// The codec configuration (SPS/PPS equivalent), sent once before media.
    Config,
    /// A full picture: decoders can resynchronise here.
    KeyFrame,
    /// A difference from the previous picture.
    DeltaFrame,
    /// An audio block.
    Audio,
}

impl PacketKind {
    /// The wire byte for this kind.
    pub fn code(&self) -> u8 {
        match self {
            PacketKind::Config => 0,
            PacketKind::KeyFrame => 1,
            PacketKind::DeltaFrame => 2,
            PacketKind::Audio => 3,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => PacketKind::Config,
            1 => PacketKind::KeyFrame,
            2 => PacketKind::DeltaFrame,
            3 => PacketKind::Audio,
            _ => return None,
        })
    }
}

/// One scheduled packet: what it is, when it belongs, and its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    pub kind: PacketKind,
    pub pts_ms: u64,
    pub bytes: Vec<u8>,
}

/// The little-endian PCM payload of an audio chunk, the bytes an audio
/// packet carries.
pub fn audio_packet_bytes(chunk: &AudioChunk) -> Vec<u8> {
    let mut out = Vec::with_capacity(chunk.samples.len() * 2);
    for sample in &chunk.samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// The packetizer state machine: given presentation timestamps it decides
/// which packet kind goes out next and enforces that each stream's timestamps
/// only advance. Pure and deterministic, so the schedule is testable without
/// a codec, a socket or a file.
pub struct Packetizer {
    config: EncoderConfig,
    key_interval_frames: u32,
    key_interval_ms: u64,
    frames_since_key: u32,
    last_key_pts: Option<u64>,
    config_emitted: bool,
    video_started: bool,
    audio_started: bool,
    last_video_pts: u64,
    last_audio_pts: u64,
    video_packets: u64,
    audio_packets: u64,
}

impl Packetizer {
    /// A packetizer for one output. `key_interval_seconds` bounds how far a
    /// decoder can be from a resynchronisation point. Any positive bound
    /// works; the product holds no ceiling on it.
    pub fn new(config: EncoderConfig, key_interval_seconds: u32) -> R<Self> {
        if key_interval_seconds == 0 {
            return Err("The key frame interval must be positive".into());
        }
        // The cadence of the key pictures comes from the profile the
        // negotiation worked out, and the caller's interval bounds it: a
        // decoder is never further from a resynchronisation point than the
        // caller allows, measured in both frames and presentation time.
        let bound = key_interval_seconds.saturating_mul(config.fps);
        let key_interval_frames = config.profile.keyframe_interval_frames.min(bound).max(1);
        let profile_ms = (u64::from(key_interval_frames) * 1000 / u64::from(config.fps.max(1))).max(1);
        let key_interval_ms = u64::from(key_interval_seconds)
            .saturating_mul(1000)
            .min(profile_ms)
            .max(1);
        Ok(Self {
            config,
            key_interval_frames,
            key_interval_ms,
            // Seeded to the interval so the first media packet is a key frame.
            frames_since_key: key_interval_frames,
            last_key_pts: None,
            config_emitted: false,
            video_started: false,
            audio_started: false,
            last_video_pts: 0,
            last_audio_pts: 0,
            video_packets: 0,
            audio_packets: 0,
        })
    }

    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    pub fn video_packet_count(&self) -> u64 {
        self.video_packets
    }

    pub fn audio_packet_count(&self) -> u64 {
        self.audio_packets
    }

    /// The kind of the next video packet at `pts_ms`.
    pub fn next_video(&mut self, pts_ms: u64) -> R<PacketKind> {
        if self.video_started && pts_ms <= self.last_video_pts {
            return Err(format!(
                "video timestamps must advance: {pts_ms} after {}",
                self.last_video_pts
            ));
        }
        self.video_started = true;
        self.last_video_pts = pts_ms;
        let elapsed_since_key = self
            .last_key_pts
            .is_some_and(|last| pts_ms.saturating_sub(last) >= self.key_interval_ms);
        let kind = if !self.config_emitted {
            self.config_emitted = true;
            PacketKind::Config
        } else if self.frames_since_key.saturating_add(1) >= self.key_interval_frames
            || elapsed_since_key
        {
            // The frame about to be emitted is the key-interval-th frame
            // or has reached the time bound since the last key frame, so it
            // starts a new group.
            PacketKind::KeyFrame
        } else {
            PacketKind::DeltaFrame
        };
        if kind == PacketKind::KeyFrame {
            self.frames_since_key = 0;
            self.last_key_pts = Some(pts_ms);
        } else if kind == PacketKind::DeltaFrame {
            self.frames_since_key += 1;
        }
        self.video_packets += 1;
        Ok(kind)
    }

    /// The kind of the next audio packet at `pts_ms`. Audio keeps its own
    /// timeline; the engine interleaves the two streams by send order.
    pub fn next_audio(&mut self, pts_ms: u64) -> R<PacketKind> {
        if self.audio_started && pts_ms <= self.last_audio_pts {
            return Err(format!(
                "audio timestamps must advance: {pts_ms} after {}",
                self.last_audio_pts
            ));
        }
        self.audio_started = true;
        self.last_audio_pts = pts_ms;
        self.audio_packets += 1;
        Ok(PacketKind::Audio)
    }
}

/// Where scheduled packets go: a recording file, a stream connection, or a
/// test collector.
pub trait PacketSink {
    /// Accept one packet.
    fn write_packet(&mut self, packet: &Packet) -> R<()>;
    /// Flush and close. Idempotent.
    fn finish(&mut self) -> R<()>;
    /// Ask the next encoded picture to be a keyframe, where the sink encodes.
    fn request_keyframe(&mut self) {}
    /// Tell a sink how much wall time the recording has spent paused so a
    /// wall-clock stamped timeline can subtract it.
    fn set_paused_offset_ms(&mut self, _offset_ms: u64) {}
}

/// The recording file output: an eight-byte magic header, the announcement of
/// the profile the recording was made with, then length-prefixed packets -
/// the same stream a streaming sink sends over the wire, so a recording can
/// be replayed through the streaming path unchanged.
pub struct PacketFileSink {
    path: PathBuf,
    file: Option<File>,
    packets: u64,
    payload_bytes: u64,
}

const PACKET_FILE_MAGIC: &[u8; 8] = b"DSCPkt\x01\x00";

impl PacketFileSink {
    pub fn create(path: PathBuf, config: &EncoderConfig) -> R<Self> {
        let file = File::create(&path)
            .map_err(|e| format!("Could not create the packet file {}: {e}", path.display()))?;
        let mut sink = Self {
            path,
            file: Some(file),
            packets: 0,
            payload_bytes: 0,
        };
        let file = sink.file.as_mut().ok_or("The packet file is closed")?;
        file.write_all(PACKET_FILE_MAGIC)
            .map_err(|e| format!("Could not write the packet file header: {e}"))?;
        // The recording states the codec and the picture format it holds.
        let announcement = config.announcement();
        let length = u32::try_from(announcement.len())
            .map_err(|_| "The announcement of the recording is too long".to_string())?;
        file.write_all(&length.to_le_bytes())
            .map_err(|e| format!("Could not write the recording announcement: {e}"))?;
        file.write_all(announcement.as_bytes())
            .map_err(|e| format!("Could not write the recording announcement: {e}"))?;
        Ok(sink)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// (packets written, payload bytes written).
    pub fn stats(&self) -> (u64, u64) {
        (self.packets, self.payload_bytes)
    }
}

impl PacketSink for PacketFileSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let len = u32::try_from(packet.bytes.len())
            .map_err(|_| "A packet payload exceeds 4 GiB".to_string())?;
        let mut out = Vec::with_capacity(13 + packet.bytes.len());
        out.push(packet.kind.code());
        out.extend_from_slice(&packet.pts_ms.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&packet.bytes);
        let file = self.file.as_mut().ok_or("The packet file is closed")?;
        file.write_all(&out)
            .map_err(|e| format!("Could not write a packet to {}: {e}", self.path.display()))?;
        self.packets += 1;
        self.payload_bytes += packet.bytes.len() as u64;
        Ok(())
    }

    fn finish(&mut self) -> R<()> {
        // Dropping the file flushes and closes it; finishing twice is fine.
        self.file = None;
        Ok(())
    }
}

/// A recording file read back: the announcement it carried and the packets
/// it held.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PacketFile {
    /// The announcement of the profile the recording was made with.
    pub announcement: String,
    /// The packets the recording held.
    pub packets: Vec<Packet>,
}

/// Read a packet file back, the round-trip half of [`PacketFileSink`].
pub fn read_packet_file(path: &Path) -> R<PacketFile> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("Could not read the packet file: {e}"))?;
    if bytes.len() < PACKET_FILE_MAGIC.len() || &bytes[..PACKET_FILE_MAGIC.len()] != PACKET_FILE_MAGIC {
        return Err("The file is not a capture packet file".into());
    }
    let mut index = PACKET_FILE_MAGIC.len();
    if index + 4 > bytes.len() {
        return Err("The packet file holds no announcement".into());
    }
    let length = u32::from_le_bytes(bytes[index..index + 4].try_into().unwrap()) as usize;
    index += 4;
    if index + length > bytes.len() {
        return Err("The packet file holds a truncated announcement".into());
    }
    let announcement = String::from_utf8(bytes[index..index + length].to_vec())
        .map_err(|_| "The packet file holds an announcement that is not text".to_string())?;
    index += length;
    let mut packets = Vec::new();
    while index < bytes.len() {
        if index + 13 > bytes.len() {
            return Err("The packet file holds a truncated packet header".into());
        }
        let kind = PacketKind::from_code(bytes[index])
            .ok_or("The packet file holds an unknown packet kind")?;
        let pts_ms = u64::from_le_bytes(bytes[index + 1..index + 9].try_into().unwrap());
        let len = u32::from_le_bytes(bytes[index + 9..index + 13].try_into().unwrap()) as usize;
        if index + 13 + len > bytes.len() {
            return Err("The packet file holds a truncated packet payload".into());
        }
        packets.push(Packet {
            kind,
            pts_ms,
            bytes: bytes[index + 13..index + 13 + len].to_vec(),
        });
        index += 13 + len;
    }
    Ok(PacketFile {
        announcement,
        packets,
    })
}

/// A sink that keeps every packet in memory: the test seam for the whole
/// engine pipeline.
#[derive(Default)]
pub struct MemorySink {
    pub packets: Vec<Packet>,
    pub finished: bool,
}

impl PacketSink for MemorySink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        self.packets.push(packet.clone());
        Ok(())
    }

    fn finish(&mut self) -> R<()> {
        self.finished = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::config::StudioSettings;

    fn config() -> EncoderConfig {
        EncoderConfig::from_settings(&StudioSettings::default(), 1_920, 1_080).unwrap()
    }

    /// A machine whose encoders offer the high efficiency codec at ten bits.
    fn ten_bit_machine() -> Vec<CodecSupport> {
        vec![
            CodecSupport {
                codec: VideoCodec::Hevc,
                max_bit_depth: 10,
                rate_control_modes: &[
                    RateControlMode::ConstantBitrate,
                    RateControlMode::VariableBitrate,
                    RateControlMode::ConstantQuality,
                ],
                max_lookahead_frames: 4,
                hardware: true,
            },
            CodecSupport::baseline(),
        ]
    }

    /// The profile a ten bit machine settles on.
    fn ten_bit_machine_profile() -> EncoderProfile {
        negotiate_profile_for_paths(
            1_920,
            1_080,
            30,
            8_000,
            EncoderPreference::Hardware,
            &ten_bit_machine(),
            PATH_CODECS,
            PATH_DEPTH,
        )
        .0
    }

    #[test]
    fn encoder_config_comes_from_the_settings() {
        let studio = StudioSettings {
            fps: 60,
            video_bitrate_kbps: 12_000,
            audio_bitrate_kbps: 256,
            encoder: EncoderPreference::Hardware,
            ..StudioSettings::default()
        };
        let config = EncoderConfig::from_settings(&studio, 1_280, 720).unwrap();
        assert_eq!((config.width, config.height), (1_280, 720));
        assert_eq!(config.fps, 60);
        assert_eq!(config.video_bitrate_kbps, 12_000);
        assert_eq!(config.audio_bitrate_kbps, 256);
        assert_eq!(config.audio_sample_rate, 48_000);
        assert_eq!(config.audio_channels, 2);
        assert_eq!(config.preference, EncoderPreference::Hardware);
        // The rate the encoder is given is the rate the user asked for.
        assert_eq!(config.profile.rate.target_bitrate_kbps, 12_000);
        assert_eq!(config.profile.rate.max_bitrate_kbps, 18_000);
    }

    #[test]
    fn the_receipt_names_the_codec_and_the_picture_format() {
        let config = config();
        let receipt = config.receipt();
        assert_eq!(receipt.codec, config.profile.codec);
        assert_eq!(receipt.pixel_format, config.profile.pixel_format);
        assert_eq!(receipt.bit_depth, config.profile.bit_depth);
        assert_eq!(receipt.bitrate_kbps, config.profile.rate.target_bitrate_kbps);
        assert_eq!(receipt.rate_control, config.profile.rate.mode);
        // The recording states what it holds.
        let announcement = config.announcement();
        assert!(
            announcement.contains(&format!("codec={}", receipt.codec.label())),
            "{announcement}"
        );
        assert!(
            announcement.contains(&format!("format={}", receipt.pixel_format.label())),
            "{announcement}"
        );
    }

    #[test]
    fn a_machine_without_a_deeper_codec_falls_back_to_the_baseline() {
        let (profile, changes) = negotiate_profile_for_paths(
            1_920,
            1_080,
            30,
            8_000,
            EncoderPreference::Hardware,
            &[CodecSupport::baseline()],
            PATH_CODECS,
            PATH_DEPTH,
        );
        assert_eq!(profile.codec, VideoCodec::H264);
        assert_eq!(profile.pixel_format, PixelFormat::Nv12);
        assert_eq!(profile.bit_depth, 8);
        assert!(!profile.hardware);
        // Every change the negotiation made is named.
        assert!(!changes.is_empty());
        let changes = changes.describe();
        assert!(
            changes
                .iter()
                .any(|change| change.contains("HEVC is not on the machine")),
            "{changes:?}"
        );
        assert!(
            changes
                .iter()
                .any(|change| change.contains("10 bit was asked for, 8 bit is used")),
            "{changes:?}"
        );
    }

    #[test]
    fn a_machine_with_ten_bit_hevc_is_offered_the_ten_bit_picture() {
        let (profile, changes) = negotiate_profile_for_paths(
            1_920,
            1_080,
            30,
            8_000,
            EncoderPreference::Hardware,
            &ten_bit_machine(),
            &[VideoCodec::Hevc],
            10,
        );
        assert_eq!(profile.codec, VideoCodec::Hevc);
        assert_eq!(profile.pixel_format, PixelFormat::P010);
        assert_eq!(profile.bit_depth, 10);
        assert!(profile.hardware);
        assert_eq!(profile.lookahead_frames, 4);
        assert!(changes.is_empty(), "{:?}", changes.describe());
    }

    #[test]
    fn a_path_that_cannot_carry_the_codec_is_named_in_the_receipt() {
        let (profile, changes) = negotiate_profile_for_paths(
            1_920,
            1_080,
            30,
            8_000,
            EncoderPreference::Hardware,
            &ten_bit_machine(),
            &[VideoCodec::H264],
            8,
        );
        assert_eq!(profile.codec, VideoCodec::H264);
        assert_eq!(profile.pixel_format, PixelFormat::Nv12);
        assert_eq!(profile.bit_depth, 8);
        let changes = changes.describe();
        assert!(
            changes
                .iter()
                .any(|change| change.contains("the path that carries the picture")),
            "{changes:?}"
        );
    }

    #[test]
    fn the_studio_path_carries_the_ten_bit_picture() {
        let (profile, changes) = negotiate_profile_for_paths(
            1_920,
            1_080,
            30,
            8_000,
            EncoderPreference::Hardware,
            &ten_bit_machine(),
            PATH_CODECS,
            PATH_DEPTH,
        );
        assert_eq!(profile.codec, VideoCodec::Hevc);
        assert_eq!(profile.pixel_format, PixelFormat::P010);
        assert_eq!(profile.bit_depth, 10);
        assert!(changes.is_empty(), "{:?}", changes.describe());
    }

    #[test]
    fn a_ten_bit_profile_hands_the_writer_a_ten_bit_picture() {
        let profile = ten_bit_machine_profile();
        assert_eq!(profile.bit_depth, 10);
        // Four luma samples and one chroma pair, four two zero.
        let nv12 = vec![0u8, 16, 64, 128, 32, 32];
        let mut picture = Vec::new();
        profile
            .prepare_picture(&nv12, 2, 2, &mut picture)
            .unwrap();
        // Every sample keeps its value and is placed in the top of a
        // sixteen bit word, which is where the format keeps it.
        let words: Vec<u16> = picture
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        assert_eq!(
            words,
            vec![
                hw_encoder_tuning::pack_ten_bits(0),
                hw_encoder_tuning::pack_ten_bits(64),
                hw_encoder_tuning::pack_ten_bits(256),
                hw_encoder_tuning::pack_ten_bits(512),
                hw_encoder_tuning::pack_ten_bits(128),
                hw_encoder_tuning::pack_ten_bits(128),
            ]
        );
        assert_eq!(hw_encoder_tuning::unpack_ten_bits(words[0]), 0);
        assert_eq!(hw_encoder_tuning::unpack_ten_bits(words[3]), 512);
    }

    #[test]
    fn an_eight_bit_profile_hands_the_writer_the_picture_it_has() {
        let mut profile = ten_bit_machine_profile();
        profile.bit_depth = 8;
        let nv12 = vec![0u8, 16, 64, 128, 32, 32];
        let mut picture = Vec::new();
        profile
            .prepare_picture(&nv12, 2, 2, &mut picture)
            .unwrap();
        assert_eq!(picture, nv12);
    }

    #[test]
    fn the_key_cadence_follows_the_profile_and_the_callers_bound() {
        let config = config();
        // The profile places a key picture every two seconds, so a group is
        // sixty pictures long at thirty a second.
        assert_eq!(config.profile.keyframe_interval_frames, 60);
        let mut packetizer = Packetizer::new(config, 10).unwrap();
        assert_eq!(packetizer.next_video(0).unwrap(), PacketKind::Config);
        assert_eq!(packetizer.next_video(33).unwrap(), PacketKind::KeyFrame);
        for index in 0..59 {
            assert_eq!(
                packetizer.next_video(66 + index * 33).unwrap(),
                PacketKind::DeltaFrame,
                "frame {index}"
            );
        }
        assert_eq!(packetizer.next_video(66 + 59 * 33).unwrap(), PacketKind::KeyFrame);
    }

    #[test]
    fn a_short_bound_keeps_the_decoder_close_to_a_key_picture() {
        let mut packetizer = Packetizer::new(config(), 1).unwrap();
        assert_eq!(packetizer.next_video(0).unwrap(), PacketKind::Config);
        assert_eq!(packetizer.next_video(33).unwrap(), PacketKind::KeyFrame);
        // Thirty pictures later the group ends again, even though the
        // profile asks for sixty.
        for index in 0..29 {
            assert_eq!(
                packetizer.next_video(66 + index * 33).unwrap(),
                PacketKind::DeltaFrame,
                "frame {index}"
            );
        }
        assert_eq!(packetizer.next_video(66 + 29 * 33).unwrap(), PacketKind::KeyFrame);
    }

    #[test]
    fn encoder_config_refuses_unhonourable_outputs() {
        let settings = StudioSettings::default();
        assert!(EncoderConfig::from_settings(&settings, 1_921, 1_080).is_err());
        assert!(EncoderConfig::from_settings(&settings, 0, 1_080).is_err());
        let mut bad = settings.clone();
        bad.fps = 0;
        assert!(EncoderConfig::from_settings(&bad, 64, 64).is_err());
        let mut bad = settings.clone();
        bad.video_bitrate_kbps = 0;
        assert!(EncoderConfig::from_settings(&bad, 64, 64).is_err());
        let mut bad = settings.clone();
        bad.audio_bitrate_kbps = 0;
        assert!(EncoderConfig::from_settings(&bad, 64, 64).is_err());
    }

    #[test]
    fn an_uncapped_rate_and_frame_rate_reach_the_encoder_config() {
        // 250,000 kbps and 240 fps are far beyond any former product ceiling
        // and are carried whole; only a zero is refused.
        let studio = StudioSettings {
            fps: 240,
            video_bitrate_kbps: 250_000,
            audio_bitrate_kbps: 1_000,
            ..StudioSettings::default()
        };
        let config = EncoderConfig::from_settings(&studio, 3_840, 2_160).unwrap();
        assert_eq!(config.fps, 240);
        assert_eq!(config.video_bitrate_kbps, 250_000);
        assert_eq!(config.audio_bitrate_kbps, 1_000);
        assert_eq!(config.profile.rate.target_bitrate_kbps, 250_000);
        // The old ceilings that refused 4 fps and 100 kbps now admit them.
        let studio = StudioSettings {
            fps: 4,
            video_bitrate_kbps: 100,
            audio_bitrate_kbps: 16,
            ..StudioSettings::default()
        };
        let config = EncoderConfig::from_settings(&studio, 64, 64).unwrap();
        assert_eq!(config.fps, 4);
        assert_eq!(config.video_bitrate_kbps, 100);
        assert_eq!(config.audio_bitrate_kbps, 16);
    }

    #[test]
    fn packet_kinds_survive_the_wire_byte() {
        for kind in [
            PacketKind::Config,
            PacketKind::KeyFrame,
            PacketKind::DeltaFrame,
            PacketKind::Audio,
        ] {
            assert_eq!(PacketKind::from_code(kind.code()), Some(kind));
        }
        assert_eq!(PacketKind::from_code(7), None);
    }

    #[test]
    fn the_schedule_puts_config_first_then_keys_on_the_cadence() {
        let mut packetizer = Packetizer::new(config(), 2).unwrap();
        // First packet: the config packet.
        assert_eq!(packetizer.next_video(0).unwrap(), PacketKind::Config);
        // Second: the first key frame, so decoders can start anywhere.
        assert_eq!(packetizer.next_video(33).unwrap(), PacketKind::KeyFrame);
        // Then delta frames until the interval (2 seconds at 30 fps = 60) hits.
        for i in 0..59 {
            assert_eq!(
                packetizer.next_video(66 + i * 33).unwrap(),
                PacketKind::DeltaFrame,
                "frame {i}"
            );
        }
        assert_eq!(packetizer.next_video(66 + 59 * 33).unwrap(), PacketKind::KeyFrame);
        assert_eq!(packetizer.video_packet_count(), 62);
        // Timestamps must only advance, on video and on audio alike.
        assert!(packetizer.next_video(66 + 59 * 33).is_err());
        assert!(packetizer.next_video(10).is_err());
        assert!(packetizer.next_audio(100).is_ok());
        assert!(packetizer.next_audio(100).is_err());
        assert!(packetizer.next_audio(50).is_err());
    }

    #[test]
    fn audio_timestamps_start_free_and_then_advance() {
        let mut packetizer = Packetizer::new(config(), 2).unwrap();
        // The very first audio packet at pts 0 is legal.
        assert_eq!(packetizer.next_audio(0).unwrap(), PacketKind::Audio);
        assert!(packetizer.next_audio(0).is_err());
        assert_eq!(packetizer.next_audio(21).unwrap(), PacketKind::Audio);
        assert_eq!(packetizer.audio_packet_count(), 2);
    }

    #[test]
    fn packetizer_refuses_an_empty_key_interval() {
        assert!(Packetizer::new(config(), 0).is_err());
        // Any positive bound is carried through: the product holds no
        // ceiling on how far a decoder may sit from a key picture.
        assert!(Packetizer::new(config(), 1).is_ok());
        assert!(Packetizer::new(config(), 11).is_ok());
        assert!(Packetizer::new(config(), 600).is_ok());
    }

    #[test]
    fn audio_packet_bytes_are_little_endian_pcm() {
        let chunk = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![0x0102i16, -2i16, 0x7fff],
        };
        let bytes = audio_packet_bytes(&chunk);
        assert_eq!(bytes.len(), 6);
        assert_eq!(&bytes[..2], &[0x02, 0x01]);
        assert_eq!(&bytes[2..4], &[0xfe, 0xff]);
        assert_eq!(&bytes[4..6], &[0xff, 0x7f]);
    }

    #[test]
    fn the_packet_file_round_trips() {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "disc_capture_encoder_test-{}-{}.pkt",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let config = config();
        let mut sink = PacketFileSink::create(path.clone(), &config).unwrap();
        let packets = vec![
            Packet {
                kind: PacketKind::Config,
                pts_ms: 0,
                bytes: Vec::new(),
            },
            Packet {
                kind: PacketKind::KeyFrame,
                pts_ms: 0,
                bytes: vec![1, 2, 3, 4],
            },
            Packet {
                kind: PacketKind::Audio,
                pts_ms: 21,
                bytes: vec![0xff, 0x7f],
            },
        ];
        for packet in &packets {
            sink.write_packet(packet).unwrap();
        }
        assert_eq!(sink.stats(), (3, 6));
        sink.finish().unwrap();
        // Finishing twice is harmless.
        sink.finish().unwrap();

        let restored = read_packet_file(&path).unwrap();
        assert_eq!(restored.packets, packets);
        // The recording states the codec, the picture format and the
        // lookahead it holds: whatever this machine's own negotiation
        // landed on. A machine without a HEVC encoder falls back to AV1,
        // and a machine whose AV1 encoder takes the picture at ten bits
        // records a P010 picture; the announcement names the real profile
        // and the file carries it back unchanged.
        let receipt = config.receipt();
        assert_eq!(restored.announcement, config.announcement());
        assert!(
            restored
                .announcement
                .contains(&format!("codec={}", receipt.codec.label())),
            "{}",
            restored.announcement
        );
        assert!(
            restored
                .announcement
                .contains(&format!("format={}", receipt.pixel_format.label())),
            "{}",
            restored.announcement
        );
        assert!(
            restored
                .announcement
                .contains(&format!("lookahead={}", receipt.lookahead_frames)),
            "{}",
            restored.announcement
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn packet_file_reading_refuses_garbage() {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "disc_capture_encoder_bad-{}-{}.pkt",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::write(&path, b"not a packet file at all, friend").unwrap();
        assert!(read_packet_file(&path).unwrap_err().contains("not a capture packet file"));
        // A valid header with a truncated payload is caught.
        let mut bytes = PACKET_FILE_MAGIC.to_vec();
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.push(PacketKind::KeyFrame.code());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&10u32.to_le_bytes());
        bytes.extend_from_slice(&[1, 2, 3]);
        std::fs::write(&path, &bytes).unwrap();
        assert!(read_packet_file(&path).unwrap_err().contains("truncated"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn memory_sink_collects_and_finishes() {
        let mut sink = MemorySink::default();
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 5,
            bytes: vec![9],
        })
        .unwrap();
        assert!(!sink.finished);
        sink.finish().unwrap();
        assert!(sink.finished);
        assert_eq!(sink.packets.len(), 1);
    }

    #[test]
    fn slow_capture_cadence_still_forces_keyframes_by_presentation_time() {
        // 30 fps profile with a 2-second keyframe bound (60 frames), driven at
        // 4 fps (250 ms between frames). Keyframes must still arrive every 2 s
        // in presentation time rather than stretching to 15 seconds.
        let mut packetizer = Packetizer::new(config(), 2).unwrap();
        assert_eq!(packetizer.next_video(0).unwrap(), PacketKind::Config);
        assert_eq!(packetizer.next_video(250).unwrap(), PacketKind::KeyFrame);
        for i in 1..8u64 {
            assert_eq!(
                packetizer.next_video(250 + i * 250).unwrap(),
                PacketKind::DeltaFrame,
                "frame {i}"
            );
        }
        assert_eq!(
            packetizer.next_video(250 + 8 * 250).unwrap(),
            PacketKind::KeyFrame
        );
    }

    #[test]
    fn saved_rate_control_max_bitrate_passes_crf_and_mezzanine_codecs_reach_live_encoder() {
        // 1. VBR 2-pass with explicit target and max bitrate pair.
        let vbr2 = StudioSettings {
            video_codec: "h264".into(),
            rate_control: "vbr_2pass".into(),
            video_bitrate_kbps: 15_000,
            video_max_bitrate_kbps: Some(25_000),
            vbr_passes: 2,
            keyframe_interval_frames: 48,
            ..StudioSettings::default()
        };
        let cfg = EncoderConfig::from_settings(&vbr2, 1_920, 1_080).unwrap();
        assert_eq!(cfg.profile.codec, VideoCodec::H264);
        assert_eq!(cfg.profile.rate.mode, RateControlMode::VariableBitrate2Pass);
        assert_eq!(cfg.profile.rate.target_bitrate_kbps, 15_000);
        assert_eq!(cfg.profile.rate.max_bitrate_kbps, 25_000);
        assert_eq!(cfg.profile.rate.passes, 2);
        assert_eq!(cfg.profile.keyframe_interval_frames, 48);
        assert!(cfg.announcement().contains("max_bitrate=25000"));
        assert!(cfg.announcement().contains("passes=2"));

        // 2. CBR honors constant bitrate without inflating max_bitrate by 50%.
        let cbr = StudioSettings {
            video_codec: "h264".into(),
            rate_control: "cbr".into(),
            video_bitrate_kbps: 10_000,
            video_max_bitrate_kbps: None,
            ..StudioSettings::default()
        };
        let cbr_cfg = EncoderConfig::from_settings(&cbr, 1_920, 1_080).unwrap();
        assert_eq!(cbr_cfg.profile.rate.mode, RateControlMode::ConstantBitrate);
        assert_eq!(cbr_cfg.profile.rate.target_bitrate_kbps, 10_000);
        assert_eq!(cbr_cfg.profile.rate.max_bitrate_kbps, 10_000);

        // 3. CRF propagates explicit quality factor and mode.
        let crf = StudioSettings {
            video_codec: "h264".into(),
            rate_control: "crf".into(),
            crf_quality: Some(18),
            ..StudioSettings::default()
        };
        let crf_cfg = EncoderConfig::from_settings(&crf, 1_920, 1_080).unwrap();
        assert_eq!(crf_cfg.profile.rate.mode, RateControlMode::ConstantRateFactor);
        assert_eq!(crf_cfg.profile.rate.crf_quality, Some(18));
        assert!(crf_cfg.announcement().contains("crf=18"));

        // 4. Edit-ready intraframe mezzanine codecs enforce keyframe_interval_frames = 1.
        let h264_intra = StudioSettings {
            video_codec: "h264_intra".into(),
            rate_control: "vbr_1pass".into(),
            video_bitrate_kbps: 80_000,
            video_max_bitrate_kbps: Some(100_000),
            ..StudioSettings::default()
        };
        let intra_cfg = EncoderConfig::from_settings(&h264_intra, 1_920, 1_080).unwrap();
        assert_eq!(intra_cfg.profile.codec, VideoCodec::H264Intra);
        assert_eq!(intra_cfg.profile.keyframe_interval_frames, 1);
        assert_eq!(intra_cfg.profile.rate.max_bitrate_kbps, 100_000);

        let hevc_intra = StudioSettings {
            video_codec: "hevc_intra".into(),
            rate_control: "cqp".into(),
            crf_quality: Some(14),
            ..StudioSettings::default()
        };
        let hevc_cfg = EncoderConfig::from_settings(&hevc_intra, 1_920, 1_080).unwrap();
        assert_eq!(hevc_cfg.profile.codec, VideoCodec::HevcIntra);
        assert_eq!(hevc_cfg.profile.bit_depth, 10);
        assert_eq!(hevc_cfg.profile.pixel_format, PixelFormat::P010);
        assert_eq!(hevc_cfg.profile.keyframe_interval_frames, 1);
        assert_eq!(hevc_cfg.profile.rate.mode, RateControlMode::ConstantQuantizer);
    }
}
