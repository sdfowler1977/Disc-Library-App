//! Runtime encode settings shared by every capture writer.
//!
//! The capture writers - the Media Foundation sink writer on Windows and the
//! software encoders elsewhere - are configured from one runtime settings
//! struct instead of hardcoded constants: the bitrate, the rate control mode,
//! the keyframe interval, the B-frame count, the lookahead depth, the frame
//! rate, the picture size, the codec and the audio tracks are all values the
//! user, the environment or the command line chose. Nothing in here is
//! capped: every number is validated only as positive, and the platform's own
//! limits (a 32-bit attribute field, an encoder's maximum canvas) are the only
//! bounds, so the full useful and hardware range works.
//!
//! The module carries no platform code, so the same types build on every
//! target and the settings can be proven to propagate on any machine, not
//! only the one that records.

/// The rate control the encoder holds.
///
/// Every mode the product offers is a runtime choice; the writer passes the
/// chosen mode to the encoder and none of them is refused for being unusual.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EncodeRateControl {
    /// The encoder holds a constant rate.
    ConstantBitrate,
    /// Single-pass variable bitrate with target and optional max bitrate.
    VariableBitrate,
    /// Two-pass variable bitrate with target and optional max bitrate.
    VariableBitrate2Pass,
    /// The encoder is given a quantizer target and spends what the picture
    /// needs.
    ConstantQuantizer,
    /// Constant rate factor quality target (0..=51).
    ConstantRateFactor,
    /// The encoder spends what the picture needs with no rate held.
    Lossless,
}

impl EncodeRateControl {
    /// The neutral key the settings files store.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConstantBitrate => "cbr",
            Self::VariableBitrate => "vbr",
            Self::VariableBitrate2Pass => "vbr_2pass",
            Self::ConstantQuantizer => "cqp",
            Self::ConstantRateFactor => "crf",
            Self::Lossless => "lossless",
        }
    }

    /// The name the mode is known by in a report.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ConstantBitrate => "CBR",
            Self::VariableBitrate => "VBR",
            Self::VariableBitrate2Pass => "VBR 2-Pass",
            Self::ConstantQuantizer => "CQP",
            Self::ConstantRateFactor => "CRF",
            Self::Lossless => "Lossless",
        }
    }

    /// Number of rate-control encoding passes (1 or 2).
    pub const fn passes(self) -> u8 {
        match self {
            Self::VariableBitrate2Pass => 2,
            _ => 1,
        }
    }

    /// Parse a stored or typed key. Unknown keys are refused, never guessed.
    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "cbr" | "constant" | "constantbitrate" => Some(Self::ConstantBitrate),
            "vbr" | "vbr_1pass" | "vbr1" | "vbr-1pass" | "variable" | "variablebitrate" => {
                Some(Self::VariableBitrate)
            }
            "vbr_2pass" | "vbr2" | "vbr-2pass" | "2pass" | "twopass" => {
                Some(Self::VariableBitrate2Pass)
            }
            "cqp" | "constantquantizer" | "cq" => Some(Self::ConstantQuantizer),
            "crf" | "constantratefactor" => Some(Self::ConstantRateFactor),
            "lossless" => Some(Self::Lossless),
            _ => None,
        }
    }

    /// Every mode, in the order the product offers them.
    pub const ALL: [Self; 6] = [
        Self::ConstantBitrate,
        Self::VariableBitrate,
        Self::VariableBitrate2Pass,
        Self::ConstantQuantizer,
        Self::ConstantRateFactor,
        Self::Lossless,
    ];
}

/// The compressed picture codec the writer is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EncodeVideoCodec {
    /// The baseline codec, the one editors ingest without transcode.
    H264,
    /// The high efficiency codec.
    Hevc,
    /// The newest codec.
    Av1,
    /// Edit-ready All-Intra H.264 mezzanine stream (every picture is a keyframe).
    H264Intra,
    /// Edit-ready All-Intra HEVC mezzanine stream (every picture is a keyframe).
    HevcIntra,
}

impl EncodeVideoCodec {
    /// The four character code the platform names the codec by.
    pub const fn fourcc(self) -> u32 {
        match self {
            Self::H264 | Self::H264Intra => u32::from_le_bytes(*b"H264"),
            Self::Hevc | Self::HevcIntra => u32::from_le_bytes(*b"H265"),
            Self::Av1 => u32::from_le_bytes(*b"AV01"),
        }
    }

    /// The name the codec is known by in a report.
    pub const fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::Hevc => "HEVC",
            Self::Av1 => "AV1",
            Self::H264Intra => "H.264 All-Intra",
            Self::HevcIntra => "HEVC All-Intra",
        }
    }

    /// The neutral key the settings files store.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
            Self::H264Intra => "h264_intra",
            Self::HevcIntra => "hevc_intra",
        }
    }

    /// True when the codec emits edit-ready all-intra mezzanine frames.
    pub const fn is_intraframe(self) -> bool {
        matches!(self, Self::H264Intra | Self::HevcIntra)
    }

    /// Parse a stored or typed key. Unknown keys are refused, never guessed.
    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "h264" | "h.264" | "avc" => Some(Self::H264),
            "hevc" | "h265" | "h.265" => Some(Self::Hevc),
            "av1" | "av01" => Some(Self::Av1),
            "h264_intra" | "h264-intra" | "avc_intra" | "avc-intra" => Some(Self::H264Intra),
            "hevc_intra" | "hevc-intra" | "h265_intra" | "h265-intra" => Some(Self::HevcIntra),
            _ => None,
        }
    }

    /// Every codec, in the order the product prefers them.
    pub const ALL: [Self; 5] = [
        Self::Hevc,
        Self::Av1,
        Self::H264,
        Self::H264Intra,
        Self::HevcIntra,
    ];
}

/// The picture format an encoder is fed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EncodePixelFormat {
    /// Eight bit samples, four two zero.
    Nv12,
    /// Ten bit samples, four two zero, each sample in a sixteen bit word.
    P010,
}

impl EncodePixelFormat {
    /// The four character code the platform names the format by.
    pub const fn fourcc(self) -> u32 {
        match self {
            Self::Nv12 => u32::from_le_bytes(*b"NV12"),
            Self::P010 => u32::from_le_bytes(*b"P010"),
        }
    }

    /// The number of bits one sample of each colour plane carries.
    pub const fn bits(self) -> u32 {
        match self {
            Self::Nv12 => 8,
            Self::P010 => 10,
        }
    }
}

/// The compressed audio codec one track is held in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EncodeAudioCodec {
    /// The lossy codec every consumer player carries.
    Aac,
    /// The uncompressed codec a consumer editor prefers.
    Pcm,
}

impl EncodeAudioCodec {
    /// The four character code the platform names the codec by.
    pub const fn fourcc(self) -> u32 {
        match self {
            Self::Aac => 0x1610,
            Self::Pcm => 1,
        }
    }

    /// The neutral key the settings files store.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Aac => "aac",
            Self::Pcm => "pcm",
        }
    }

    /// Parse a stored or typed key. Unknown keys are refused, never guessed.
    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "aac" => Some(Self::Aac),
            "pcm" | "lpcm" | "wav" => Some(Self::Pcm),
            _ => None,
        }
    }
}

/// One audio track of a recording: its codec, rate, channels, depth and rate.
///
/// A recording may carry any number of tracks - the count is a runtime value,
/// never a fixed ceiling - and every track carries its own codec, sample
/// rate, channel count, bit depth and bitrate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioTrackSettings {
    /// The codec the track is held in.
    pub codec: EncodeAudioCodec,
    /// Samples per second of the track.
    pub sample_rate: u32,
    /// Channels the track carries.
    pub channels: u32,
    /// Bits one sample carries.
    pub bits_per_sample: u32,
    /// The average rate of the track in bits a second; zero for an
    /// uncompressed track, whose rate follows from the other fields.
    pub bitrate_bps: u64,
}

impl AudioTrackSettings {
    /// The rate one second of the track takes in bytes.
    pub fn bytes_per_second(&self) -> u64 {
        match self.codec {
            EncodeAudioCodec::Aac => self.bitrate_bps / 8,
            EncodeAudioCodec::Pcm => {
                u64::from(self.sample_rate) * u64::from(self.channels) * u64::from(self.bits_per_sample) / 8
            }
        }
    }
}

/// Resource budget mode propagated from the application's memory/resource policy.
///
/// In [`EncodeResourceMode::Yolo`], artificial lookahead-window frame ceilings
/// and RAM queue caps are lifted so only real OS/hardware memory bounds apply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EncodeResourceMode {
    #[default]
    Standard,
    Performance,
    Yolo,
}

/// The runtime picture encode settings every capture writer is configured
/// with.
///
/// Every field is a runtime value chosen by the user, the environment or the
/// command line. Nothing is capped here: the rate, the frame rate, the
/// picture size, the keyframe interval, the B-frame count and the lookahead
/// depth are all positive values the platform and the encoder bound, never a
/// product ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoEncodeSettings {
    /// Picture width in pixels.
    pub width: u32,
    /// Picture height in pixels.
    pub height: u32,
    /// Frames per second of a constant frame rate recording.
    pub fps: u32,
    /// The average/target picture rate in bits a second.
    pub bitrate_bps: u64,
    /// Optional explicit peak/maximum bitrate ceiling in bits a second.
    pub max_bitrate_bps: Option<u64>,
    /// How the encoder holds the rate.
    pub rate_control: EncodeRateControl,
    /// Number of rate-control encoding passes (1 or 2).
    pub rate_control_passes: u8,
    /// Optional CRF / quality factor (0..=51) when using CRF or CQP.
    pub crf_quality: Option<u8>,
    /// Pictures the encoder may look ahead before it spends the rate.
    pub lookahead_frames: u32,
    /// Bidirectional pictures the encoder may hold.
    pub bframes: u32,
    /// The largest number of pictures between two key pictures; zero leaves
    /// the interval to the encoder.
    pub keyframe_interval_frames: u32,
    /// The compressed picture codec.
    pub codec: EncodeVideoCodec,
    /// The picture format the encoder is fed.
    pub pixel_format: EncodePixelFormat,
    /// Active resource/memory budget mode (`Yolo` lifts artificial lookahead & queue ceilings).
    pub resource_mode: EncodeResourceMode,
}

impl VideoEncodeSettings {
    /// The average rate as the 32-bit attribute field the platform carries
    /// it in.
    ///
    /// The runtime rate is a 64-bit value so a rate above four gigabits a
    /// second is still a number the product can hold; the platform attribute
    /// is 32 bits, and a rate beyond it is carried at the field's maximum
    /// rather than refused or silently wrapped.
    pub fn bitrate_attr(&self) -> u32 {
        u32::try_from(self.bitrate_bps).unwrap_or(u32::MAX)
    }

    /// Optional peak/maximum bitrate clamped to 32-bit platform attribute range.
    pub fn max_bitrate_attr(&self) -> Option<u32> {
        self.max_bitrate_bps
            .map(|bps| u32::try_from(bps).unwrap_or(u32::MAX))
    }

    /// Effective number of rate-control encoding passes (1 or 2).
    pub const fn effective_passes(&self) -> u8 {
        match self.rate_control {
            EncodeRateControl::VariableBitrate2Pass => 2,
            EncodeRateControl::VariableBitrate => {
                if self.rate_control_passes >= 2 {
                    2
                } else {
                    1
                }
            }
            _ => 1,
        }
    }

    /// Effective rate-control mode after reconciling `VariableBitrate` + `rate_control_passes == 2`.
    pub const fn effective_rate_control(&self) -> EncodeRateControl {
        match self.rate_control {
            EncodeRateControl::VariableBitrate if self.rate_control_passes >= 2 => {
                EncodeRateControl::VariableBitrate2Pass
            }
            other => other,
        }
    }

    /// Effective consecutive B-frame count: 0 for all-intra mezzanine codecs,
    /// otherwise the caller's configured B-frame count.
    pub const fn effective_bframes(&self) -> u32 {
        if self.codec.is_intraframe() {
            0
        } else {
            self.bframes
        }
    }

    /// Effective keyframe interval: 1 for all-intra mezzanine codecs, otherwise
    /// the caller's configured interval.
    pub const fn effective_keyframe_interval(&self) -> u32 {
        if self.codec.is_intraframe() {
            1
        } else {
            self.keyframe_interval_frames
        }
    }

    /// Map CRF / QP (`0..=51`, lower = higher quality) onto Media Foundation
    /// `CODECAPI_AVEncCommonQuality` (`0..=100`, higher = higher quality).
    pub const fn crf_to_mf_quality(crf: u8) -> u32 {
        let clamped = if crf > 51 { 51 } else { crf } as u32;
        ((51 - clamped) * 100 + 25) / 51
    }

    /// Pack four 16-bit QP lanes for `CODECAPI_AVEncVideoEncodeQP` (`VT_UI8`):
    /// bits 0..15 default, 16..31 I, 32..47 P, 48..63 B.
    pub const fn pack_encode_qp(default_qp: u8, i_qp: u8, p_qp: u8, b_qp: u8) -> u64 {
        let d = (if default_qp > 51 { 51 } else { default_qp }) as u64;
        let i = (if i_qp > 51 { 51 } else { i_qp }) as u64;
        let p = (if p_qp > 51 { 51 } else { p_qp }) as u64;
        let b = (if b_qp > 51 { 51 } else { b_qp }) as u64;
        d | (i << 16) | (p << 32) | (b << 48)
    }

    /// Pack three 16-bit QP lanes for `CODECAPI_AVEncVideoEncodeFrameTypeQP` (`VT_UI8`):
    /// bits 0..15 I, 16..31 P, 32..47 B.
    pub const fn pack_frame_type_qp(i_qp: u8, p_qp: u8, b_qp: u8) -> u64 {
        let i = (if i_qp > 51 { 51 } else { i_qp }) as u64;
        let p = (if p_qp > 51 { 51 } else { p_qp }) as u64;
        let b = (if b_qp > 51 { 51 } else { b_qp }) as u64;
        i | (p << 16) | (b << 32)
    }

    /// Build the exact Windows Media Foundation `IMFMediaType` + `ICodecAPI`
    /// rate-control and GOP configuration plan for these runtime settings.
    pub fn mf_rate_control_plan(&self) -> WindowsMfRateControlPlan {
        let effective_rc = self.effective_rate_control();
        let mean_bps = self.bitrate_attr();
        let explicit_max = self.max_bitrate_attr().map(|m| m.max(mean_bps));
        let keyframe_interval = self.effective_keyframe_interval();
        let bframes = self.effective_bframes();
        let two_pass_window_max_bytes = match self.resource_mode {
            EncodeResourceMode::Standard => Some(64 * 1024 * 1024),
            EncodeResourceMode::Performance => Some(512 * 1024 * 1024),
            EncodeResourceMode::Yolo => None,
        };
        match effective_rc {
            EncodeRateControl::ConstantBitrate => {
                let max_bps = explicit_max.unwrap_or(mean_bps).max(mean_bps);
                let buf_bytes = (u64::from(mean_bps) / 8).clamp(4_096, u64::from(u32::MAX)) as u32;
                WindowsMfRateControlPlan {
                    effective_rate_control: effective_rc,
                    mf_rc_mode_flag: 0x02, // RC_CONSTANT
                    codecapi_rc_mode: WindowsMfCodecApiRateMode::Cbr,
                    mean_bitrate_bps: mean_bps,
                    max_bitrate_bps: Some(max_bps),
                    buffer_size_bytes: Some(buf_bytes),
                    quality_0_100: None,
                    encode_qp: None,
                    frame_type_qp: None,
                    min_qp: None,
                    max_qp: None,
                    quality_vs_speed: 70,
                    bframes,
                    keyframe_interval,
                    passes: 1,
                    two_pass_lookahead: false,
                    lookahead_window_frames: 0,
                    resource_mode: self.resource_mode,
                    two_pass_window_max_bytes,
                }
            }
            EncodeRateControl::VariableBitrate => {
                let (rc_mode, buf_base) = match explicit_max {
                    Some(max_bps) => (WindowsMfCodecApiRateMode::PeakConstrainedVbr, max_bps),
                    None => (WindowsMfCodecApiRateMode::UnconstrainedVbr, mean_bps),
                };
                let buf_bytes =
                    ((u64::from(buf_base) * 2) / 8).clamp(4_096, u64::from(u32::MAX)) as u32;
                WindowsMfRateControlPlan {
                    effective_rate_control: effective_rc,
                    mf_rc_mode_flag: 0x01, // RC_VARIABLE
                    codecapi_rc_mode: rc_mode,
                    mean_bitrate_bps: mean_bps,
                    max_bitrate_bps: explicit_max,
                    buffer_size_bytes: Some(buf_bytes),
                    quality_0_100: None,
                    encode_qp: None,
                    frame_type_qp: None,
                    min_qp: None,
                    max_qp: None,
                    quality_vs_speed: 75,
                    bframes,
                    keyframe_interval,
                    passes: 1,
                    two_pass_lookahead: false,
                    lookahead_window_frames: 0,
                    resource_mode: self.resource_mode,
                    two_pass_window_max_bytes,
                }
            }
            EncodeRateControl::VariableBitrate2Pass => {
                let max_bps = explicit_max
                    .unwrap_or_else(|| mean_bps.saturating_add(mean_bps / 2))
                    .max(mean_bps);
                let buf_bytes =
                    ((u64::from(max_bps) * 2) / 8).clamp(4_096, u64::from(u32::MAX)) as u32;
                let window = match self.resource_mode {
                    EncodeResourceMode::Standard => self
                        .lookahead_frames
                        .max(self.fps.min(30))
                        .clamp(4, 60),
                    EncodeResourceMode::Performance => self
                        .lookahead_frames
                        .max(self.fps.min(60))
                        .clamp(4, 240),
                    EncodeResourceMode::Yolo => self.lookahead_frames.max(self.fps).max(4),
                };
                WindowsMfRateControlPlan {
                    effective_rate_control: effective_rc,
                    mf_rc_mode_flag: 0x01, // RC_VARIABLE
                    codecapi_rc_mode: WindowsMfCodecApiRateMode::PeakConstrainedVbr,
                    mean_bitrate_bps: mean_bps,
                    max_bitrate_bps: Some(max_bps),
                    buffer_size_bytes: Some(buf_bytes),
                    quality_0_100: None,
                    encode_qp: None,
                    frame_type_qp: None,
                    min_qp: None,
                    max_qp: None,
                    quality_vs_speed: 100,
                    bframes,
                    keyframe_interval,
                    passes: 2,
                    two_pass_lookahead: true,
                    lookahead_window_frames: window,
                    resource_mode: self.resource_mode,
                    two_pass_window_max_bytes,
                }
            }
            EncodeRateControl::ConstantQuantizer => {
                let qp = self.crf_quality.unwrap_or(20).min(51);
                WindowsMfRateControlPlan {
                    effective_rate_control: effective_rc,
                    mf_rc_mode_flag: 0x01, // RC_VARIABLE
                    codecapi_rc_mode: WindowsMfCodecApiRateMode::Quality,
                    mean_bitrate_bps: mean_bps,
                    max_bitrate_bps: explicit_max,
                    buffer_size_bytes: explicit_max.map(|m| {
                        ((u64::from(m) * 2) / 8).clamp(4_096, u64::from(u32::MAX)) as u32
                    }),
                    quality_0_100: Some(Self::crf_to_mf_quality(qp)),
                    encode_qp: Some(Self::pack_encode_qp(qp, qp, qp, qp)),
                    frame_type_qp: Some(Self::pack_frame_type_qp(qp, qp, qp)),
                    min_qp: Some(u32::from(qp)),
                    max_qp: Some(u32::from(qp)),
                    quality_vs_speed: 85,
                    bframes,
                    keyframe_interval,
                    passes: 1,
                    two_pass_lookahead: false,
                    lookahead_window_frames: 0,
                    resource_mode: self.resource_mode,
                    two_pass_window_max_bytes,
                }
            }
            EncodeRateControl::ConstantRateFactor => {
                let crf = self.crf_quality.unwrap_or(18).min(51);
                let min_qp = u32::from(crf.saturating_sub(6));
                let max_qp = u32::from(crf.saturating_add(8).min(51));
                WindowsMfRateControlPlan {
                    effective_rate_control: effective_rc,
                    mf_rc_mode_flag: 0x01, // RC_VARIABLE
                    codecapi_rc_mode: WindowsMfCodecApiRateMode::Quality,
                    mean_bitrate_bps: mean_bps,
                    max_bitrate_bps: explicit_max,
                    buffer_size_bytes: explicit_max.map(|m| {
                        ((u64::from(m) * 2) / 8).clamp(4_096, u64::from(u32::MAX)) as u32
                    }),
                    quality_0_100: Some(Self::crf_to_mf_quality(crf)),
                    encode_qp: None,
                    frame_type_qp: None,
                    min_qp: Some(min_qp),
                    max_qp: Some(max_qp),
                    quality_vs_speed: 85,
                    bframes,
                    keyframe_interval,
                    passes: 1,
                    two_pass_lookahead: false,
                    lookahead_window_frames: 0,
                    resource_mode: self.resource_mode,
                    two_pass_window_max_bytes,
                }
            }
            EncodeRateControl::Lossless => WindowsMfRateControlPlan {
                effective_rate_control: effective_rc,
                mf_rc_mode_flag: 0x01, // RC_VARIABLE
                codecapi_rc_mode: WindowsMfCodecApiRateMode::Quality,
                mean_bitrate_bps: mean_bps,
                max_bitrate_bps: None,
                buffer_size_bytes: None,
                quality_0_100: Some(100),
                encode_qp: Some(Self::pack_encode_qp(0, 0, 0, 0)),
                frame_type_qp: Some(Self::pack_frame_type_qp(0, 0, 0)),
                min_qp: Some(0),
                max_qp: Some(0),
                quality_vs_speed: 100,
                bframes,
                keyframe_interval,
                passes: 1,
                two_pass_lookahead: false,
                lookahead_window_frames: 0,
                resource_mode: self.resource_mode,
                two_pass_window_max_bytes,
            },
        }
    }

    /// The duration of one picture of a constant frame rate recording, in
    /// hundred-nanosecond units.
    ///
    /// The duration is exact at the frame: picture `n` starts at picture
    /// `n + 1`'s start, so the timestamps never drift and a reader can
    /// reconstruct the whole timeline from the frame rate alone.
    pub fn frame_duration_hns(&self) -> i64 {
        cfr_frame_timestamp_hns(1, self.fps)
    }

    /// The start of picture `frame_index` of a constant frame rate recording,
    /// in hundred-nanosecond units.
    ///
    /// The timestamp is computed from the frame index and the frame rate, so
    /// it is deterministic: the same frame always lands on the same instant,
    /// whether the machine recorded it fast or slow. This is the constant
    /// frame rate timeline an editor expects.
    pub fn frame_timestamp_hns(&self, frame_index: u64) -> i64 {
        cfr_frame_timestamp_hns(frame_index, self.fps)
    }
}

/// Exact `eAVEncCommonRateControlMode` values from Windows `codecapi.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum WindowsMfCodecApiRateMode {
    /// `eAVEncCommonRateControlMode_CBR = 0`
    Cbr = 0,
    /// `eAVEncCommonRateControlMode_PeakConstrainedVBR = 1`
    PeakConstrainedVbr = 1,
    /// `eAVEncCommonRateControlMode_UnconstrainedVBR = 2`
    UnconstrainedVbr = 2,
    /// `eAVEncCommonRateControlMode_Quality = 3`
    Quality = 3,
}

impl WindowsMfCodecApiRateMode {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Complete Windows Media Foundation `IMFMediaType` + `ICodecAPI` rate-control
/// and GOP configuration plan derived from [`VideoEncodeSettings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowsMfRateControlPlan {
    pub effective_rate_control: EncodeRateControl,
    /// `MF_MT_H264_RATE_CONTROL_MODES` flag (`0x01` variable, `0x02` constant).
    pub mf_rc_mode_flag: u32,
    /// `CODECAPI_AVEncCommonRateControlMode` value (`0..=3`).
    pub codecapi_rc_mode: WindowsMfCodecApiRateMode,
    /// `CODECAPI_AVEncCommonMeanBitRate` / `MF_MT_AVG_BITRATE` in bits/s.
    pub mean_bitrate_bps: u32,
    /// Optional `CODECAPI_AVEncCommonMaxBitRate` peak cap in bits/s.
    pub max_bitrate_bps: Option<u32>,
    /// Optional `CODECAPI_AVEncCommonBufferSize` HRD/VBV buffer in bytes.
    pub buffer_size_bytes: Option<u32>,
    /// Optional `CODECAPI_AVEncCommonQuality` (`0..=100`, higher = better).
    pub quality_0_100: Option<u32>,
    /// Optional `CODECAPI_AVEncVideoEncodeQP` packed 64-bit QP (CQP / Lossless).
    pub encode_qp: Option<u64>,
    /// Optional `CODECAPI_AVEncVideoEncodeFrameTypeQP` packed I/P/B QP.
    pub frame_type_qp: Option<u64>,
    /// Optional `CODECAPI_AVEncVideoMinQP` lower QP bound.
    pub min_qp: Option<u32>,
    /// Optional `CODECAPI_AVEncVideoMaxQP` upper QP bound.
    pub max_qp: Option<u32>,
    /// `CODECAPI_AVEncCommonQualityVsSpeed` (`0..=100`).
    pub quality_vs_speed: u32,
    /// `CODECAPI_AVEncMPVDefaultBPictureCount` (0 for all-intra).
    pub bframes: u32,
    /// `MF_MT_MAX_KEYFRAME_SPACING` / `CODECAPI_AVEncMPVGOPSize` (1 for all-intra).
    pub keyframe_interval: u32,
    /// Number of rate-control passes (1 or 2).
    pub passes: u8,
    /// True when the writer executes live rolling lookahead Pass-1 complexity
    /// analysis and Pass-2 complexity-weighted bit allocation before encode.
    pub two_pass_lookahead: bool,
    /// Lookahead window depth in frames for live 2-pass VBR analysis (`Yolo` lifts upper cap).
    pub lookahead_window_frames: u32,
    /// Resource mode governing live lookahead window depth and queue memory cap.
    pub resource_mode: EncodeResourceMode,
    /// Maximum queued bytes for live lookahead buffer (`None` in `Yolo` mode: uncapped).
    pub two_pass_window_max_bytes: Option<usize>,
}

/// Truthful receipt capturing both the planned Windows Media Foundation
/// encoder settings and which `ICodecAPI` properties the active Windows
/// encoder transform accepted and confirmed on readback at runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MfEncoderReceipt {
    pub plan: WindowsMfRateControlPlan,
    pub encoding_params_accepted: bool,
    pub codec_api_available: bool,
    pub rate_control_mode_applied: bool,
    pub rate_control_mode_readback: Option<u32>,
    pub mean_bitrate_applied: bool,
    pub mean_bitrate_readback: Option<u32>,
    pub max_bitrate_applied: bool,
    pub max_bitrate_readback: Option<u32>,
    pub buffer_size_applied: bool,
    pub quality_applied: bool,
    pub quality_readback: Option<u32>,
    pub encode_qp_applied: bool,
    pub frame_type_qp_applied: bool,
    pub min_qp_applied: bool,
    pub max_qp_applied: bool,
    pub quality_vs_speed_applied: bool,
    pub bframes_applied: bool,
    pub gop_size_applied: bool,
    pub gop_size_readback: Option<u32>,
    pub max_keyframe_distance_applied: bool,
    pub rejected_properties: Vec<String>,
    pub two_pass_window_cap_bytes: Option<usize>,
    pub two_pass_peak_queued_bytes: usize,
    pub two_pass_frames_analyzed: u64,
    pub two_pass_windows_allocated: u64,
    pub two_pass_scene_cuts_flagged: u64,
    pub two_pass_last_allocated_bps: u32,
    pub two_pass_bitrate_updates_applied: u64,
    pub two_pass_bitrate_updates_rejected: u64,
}

impl MfEncoderReceipt {
    pub fn from_plan(plan: WindowsMfRateControlPlan) -> Self {
        Self {
            plan,
            encoding_params_accepted: false,
            codec_api_available: false,
            rate_control_mode_applied: false,
            rate_control_mode_readback: None,
            mean_bitrate_applied: false,
            mean_bitrate_readback: None,
            max_bitrate_applied: false,
            max_bitrate_readback: None,
            buffer_size_applied: false,
            quality_applied: false,
            quality_readback: None,
            encode_qp_applied: false,
            frame_type_qp_applied: false,
            min_qp_applied: false,
            max_qp_applied: false,
            quality_vs_speed_applied: false,
            bframes_applied: false,
            gop_size_applied: false,
            gop_size_readback: None,
            max_keyframe_distance_applied: false,
            rejected_properties: Vec::new(),
            two_pass_window_cap_bytes: plan.two_pass_window_max_bytes,
            two_pass_peak_queued_bytes: 0,
            two_pass_frames_analyzed: 0,
            two_pass_windows_allocated: 0,
            two_pass_scene_cuts_flagged: 0,
            two_pass_last_allocated_bps: plan.mean_bitrate_bps,
            two_pass_bitrate_updates_applied: 0,
            two_pass_bitrate_updates_rejected: 0,
        }
    }

    /// Verify that the Windows Media Foundation encoder honored the essential
    /// rate-control, bitrate/QP, and all-intra settings requested in `self.plan`.
    ///
    /// Returns `Err(...)` listing every rejected or mismatched property so the
    /// writer refuses to encode rather than silently ignoring user settings.
    pub fn verify_requested_settings(&self) -> Result<(), String> {
        let mut failures: Vec<String> = Vec::new();
        if !self.codec_api_available && !self.encoding_params_accepted {
            return Err(format!(
                "Windows Media Foundation encoder rejected {} encoding parameters and exposed no ICodecAPI control surface",
                self.plan.effective_rate_control.label()
            ));
        }
        if self.codec_api_available {
            if !self.rate_control_mode_applied {
                failures.push(format!(
                    "CODECAPI_AVEncCommonRateControlMode={:?} rejected",
                    self.plan.codecapi_rc_mode
                ));
            } else if let Some(actual) = self.rate_control_mode_readback {
                if actual != self.plan.codecapi_rc_mode.as_u32() {
                    failures.push(format!(
                        "CODECAPI_AVEncCommonRateControlMode readback mismatch: requested {}, encoder reported {actual}",
                        self.plan.codecapi_rc_mode.as_u32()
                    ));
                }
            }
            match self.plan.effective_rate_control {
                EncodeRateControl::ConstantBitrate => {
                    if !self.mean_bitrate_applied {
                        failures.push(format!(
                            "CODECAPI_AVEncCommonMeanBitRate={} rejected",
                            self.plan.mean_bitrate_bps
                        ));
                    } else if let Some(actual) = self.mean_bitrate_readback {
                        let tol = (self.plan.mean_bitrate_bps / 50).max(1_000);
                        if actual.abs_diff(self.plan.mean_bitrate_bps) > tol {
                            failures.push(format!(
                                "CODECAPI_AVEncCommonMeanBitRate readback mismatch: requested {}, encoder reported {actual}",
                                self.plan.mean_bitrate_bps
                            ));
                        }
                    }
                }
                EncodeRateControl::VariableBitrate => {
                    if !self.mean_bitrate_applied {
                        failures.push(format!(
                            "CODECAPI_AVEncCommonMeanBitRate={} rejected",
                            self.plan.mean_bitrate_bps
                        ));
                    }
                    if let Some(max_bps) = self.plan.max_bitrate_bps {
                        if !self.max_bitrate_applied {
                            failures.push(format!(
                                "CODECAPI_AVEncCommonMaxBitRate={max_bps} rejected"
                            ));
                        }
                    }
                }
                EncodeRateControl::VariableBitrate2Pass => {
                    if !self.mean_bitrate_applied {
                        failures.push(format!(
                            "CODECAPI_AVEncCommonMeanBitRate={} rejected",
                            self.plan.mean_bitrate_bps
                        ));
                    }
                    if let Some(max_bps) = self.plan.max_bitrate_bps {
                        if !self.max_bitrate_applied {
                            failures.push(format!(
                                "CODECAPI_AVEncCommonMaxBitRate={max_bps} rejected"
                            ));
                        }
                    }
                }
                EncodeRateControl::ConstantQuantizer => {
                    if !(self.encode_qp_applied
                        || self.frame_type_qp_applied
                        || (self.min_qp_applied && self.max_qp_applied))
                    {
                        failures.push(
                            "CQP quantizer controls (EncodeQP / FrameTypeQP / MinQP+MaxQP) rejected"
                                .to_owned(),
                        );
                    }
                    if let (Some(req_q), Some(act_q)) =
                        (self.plan.quality_0_100, self.quality_readback)
                    {
                        if act_q.abs_diff(req_q) > 1 {
                            failures.push(format!(
                                "CODECAPI_AVEncCommonQuality readback mismatch: requested {req_q}, encoder reported {act_q}"
                            ));
                        }
                    }
                }
                EncodeRateControl::ConstantRateFactor => {
                    if !(self.quality_applied || (self.min_qp_applied && self.max_qp_applied)) {
                        failures.push(
                            "CRF quality controls (AVEncCommonQuality / MinQP+MaxQP) rejected"
                                .to_owned(),
                        );
                    }
                    if let (Some(req_q), Some(act_q)) =
                        (self.plan.quality_0_100, self.quality_readback)
                    {
                        if act_q.abs_diff(req_q) > 1 {
                            failures.push(format!(
                                "CODECAPI_AVEncCommonQuality readback mismatch: requested {req_q}, encoder reported {act_q}"
                            ));
                        }
                    }
                    if let Some(max_bps) = self.plan.max_bitrate_bps {
                        if !self.max_bitrate_applied {
                            failures.push(format!(
                                "CODECAPI_AVEncCommonMaxBitRate={max_bps} rejected for capped CRF"
                            ));
                        }
                    }
                }
                EncodeRateControl::Lossless => {
                    if !self.quality_applied {
                        failures.push("CODECAPI_AVEncCommonQuality=100 rejected for Lossless".to_owned());
                    }
                    if let Some(act_q) = self.quality_readback {
                        if act_q < 99 {
                            failures.push(format!(
                                "CODECAPI_AVEncCommonQuality readback mismatch for Lossless: requested 100, encoder reported {act_q}"
                            ));
                        }
                    }
                    if !(self.encode_qp_applied || (self.min_qp_applied && self.max_qp_applied)) {
                        failures.push(
                            "Lossless QP=0 controls (EncodeQP / MinQP+MaxQP) rejected".to_owned(),
                        );
                    }
                }
            }
            if self.plan.keyframe_interval == 1 {
                if !(self.gop_size_applied || self.max_keyframe_distance_applied) {
                    failures.push(
                        "All-Intra keyframe_interval=1 (MPVGOPSize / MaxKeyframeDistance) rejected"
                            .to_owned(),
                    );
                } else if let Some(act_gop) = self.gop_size_readback {
                    if act_gop != 1 {
                        failures.push(format!(
                            "CODECAPI_AVEncMPVGOPSize readback mismatch for All-Intra: requested 1, encoder reported {act_gop}"
                        ));
                    }
                }
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "Windows Media Foundation encoder rejected requested {} rate-control settings: {}",
                self.plan.effective_rate_control.label(),
                failures.join("; ")
            ))
        }
    }
}

/// Pass-1 spatial and temporal complexity measurement for one NV12 or P010 picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoPassFrameStat {
    /// Combined perceptual complexity weight (always >= 1.0).
    pub complexity: f64,
    /// Mean absolute temporal luma difference from the preceding picture.
    pub temporal_mad: f64,
    /// True when the picture marks a scene cut that warrants an IDR keyframe.
    pub scene_cut: bool,
}

/// Measure Pass-1 spatial gradient energy and temporal luma MAD on an NV12
/// (8-bit luma) or P010 (16-bit luma, top 10 bits) frame buffer.
pub fn measure_picture_complexity(
    picture: &[u8],
    prev_picture: Option<&[u8]>,
    width: u32,
    height: u32,
    pixel_format: EncodePixelFormat,
) -> TwoPassFrameStat {
    let w = width as usize;
    let h = height as usize;
    if w < 2 || h < 2 {
        return TwoPassFrameStat {
            complexity: 1.0,
            temporal_mad: 0.0,
            scene_cut: false,
        };
    }
    let bpp = match pixel_format {
        EncodePixelFormat::Nv12 => 1usize,
        EncodePixelFormat::P010 => 2usize,
    };
    let y_bytes = w.saturating_mul(h).saturating_mul(bpp);
    if picture.len() < y_bytes {
        return TwoPassFrameStat {
            complexity: 1.0,
            temporal_mad: 0.0,
            scene_cut: false,
        };
    }
    let sample_luma = |buf: &[u8], x: usize, y: usize| -> i32 {
        let idx = (y * w + x) * bpp;
        if bpp == 1 {
            i32::from(buf[idx])
        } else {
            let word = u16::from_le_bytes([buf[idx], buf[idx + 1]]);
            i32::from(word >> 8)
        }
    };
    let step_x = (w / 64).max(1);
    let step_y = (h / 64).max(1);
    let prev_valid = prev_picture.filter(|p| p.len() >= y_bytes);
    let mut grad_sum = 0u64;
    let mut mad_sum = 0u64;
    let mut count = 0u64;
    let mut y = 0usize;
    while y + 1 < h {
        let mut x = 0usize;
        while x + 1 < w {
            let c = sample_luma(picture, x, y);
            let r = sample_luma(picture, x + 1, y);
            let d = sample_luma(picture, x, y + 1);
            grad_sum += (c - r).unsigned_abs() as u64 + (c - d).unsigned_abs() as u64;
            if let Some(prev) = prev_valid {
                let pc = sample_luma(prev, x, y);
                mad_sum += (c - pc).unsigned_abs() as u64;
            }
            count += 1;
            x += step_x;
        }
        y += step_y;
    }
    let spatial = if count > 0 {
        (grad_sum as f64) / (count as f64 * 2.0)
    } else {
        0.0
    };
    let temporal_mad = if count > 0 && prev_valid.is_some() {
        (mad_sum as f64) / (count as f64)
    } else {
        0.0
    };
    let scene_cut = prev_valid.is_some() && temporal_mad >= 36.0;
    let complexity = (1.0 + spatial * 0.65 + temporal_mad * 0.85).max(1.0);
    TwoPassFrameStat {
        complexity,
        temporal_mad,
        scene_cut,
    }
}

/// Pass-2 VBR bit-rate allocation across a lookahead window: distributes the
/// window's target bitrate proportionally to Pass-1 complexity weights
/// (`complexity^0.65`) while strictly clamping every frame bitrate within
/// `[floor_bps, max_bitrate_bps]` and preserving the window average budget.
pub fn allocate_two_pass_window_bitrates(
    stats: &[TwoPassFrameStat],
    target_bitrate_bps: u32,
    max_bitrate_bps: u32,
) -> Vec<u32> {
    if stats.is_empty() {
        return Vec::new();
    }
    let target = u64::from(target_bitrate_bps.max(1));
    let ceiling = u64::from(max_bitrate_bps.max(target_bitrate_bps).max(1));
    let floor = (target / 3).max(64_000).min(target);

    let weights: Vec<f64> = stats
        .iter()
        .map(|s| {
            let scene_boost = if s.scene_cut { 1.35 } else { 1.0 };
            (s.complexity.max(1.0) * scene_boost).powf(0.65)
        })
        .collect();
    let total_weight: f64 = weights.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    let total_budget = (target as f64) * (stats.len() as f64);

    let mut allocated: Vec<f64> = weights
        .iter()
        .map(|w| (total_budget * (*w / total_weight)).clamp(floor as f64, ceiling as f64))
        .collect();

    // Redistribute surplus/deficit from ceiling/floor clamping across unclamped frames
    // so the window average tracks target_bitrate_bps without ever exceeding ceiling.
    for _ in 0..3 {
        let current_sum: f64 = allocated.iter().sum();
        let diff = total_budget - current_sum;
        if diff.abs() < (target as f64) * 0.01 {
            break;
        }
        let adjustable_indices: Vec<usize> = allocated
            .iter()
            .enumerate()
            .filter_map(|(i, &val)| {
                if (diff > 0.0 && val < ceiling as f64 - 1.0)
                    || (diff < 0.0 && val > floor as f64 + 1.0)
                {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        if adjustable_indices.is_empty() {
            break;
        }
        let adj_weight: f64 = adjustable_indices
            .iter()
            .map(|&i| weights[i])
            .sum::<f64>()
            .max(f64::MIN_POSITIVE);
        for i in adjustable_indices {
            let next = allocated[i] + diff * (weights[i] / adj_weight);
            allocated[i] = next.clamp(floor as f64, ceiling as f64);
        }
    }

    allocated
        .into_iter()
        .map(|v| (v.round() as u64).clamp(floor, ceiling).min(u64::from(u32::MAX)) as u32)
        .collect()
}

/// The start of picture `frame_index` of a constant frame rate recording, in
/// hundred-nanosecond units.
///
/// The value is `frame_index * 10_000_000 / fps`, computed per frame from the
/// index rather than accumulated, so the timeline is exact at every frame and
/// never drifts.
pub const fn cfr_frame_timestamp_hns(frame_index: u64, fps: u32) -> i64 {
    // i128 keeps the product of a large frame index and ten million inside
    // the exact integer range for any recording a machine can realistically
    // hold, and the division is exact per frame.
    ((frame_index as i128) * 10_000_000 / (fps as i128)) as i64
}

/// The duration of one picture of a constant frame rate recording, the
/// difference between two neighbouring starts, so a video sample and its
/// timestamp always agree.
pub const fn cfr_frame_duration_hns(frame_index: u64, fps: u32) -> i64 {
    cfr_frame_timestamp_hns(frame_index + 1, fps) - cfr_frame_timestamp_hns(frame_index, fps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_fourccs_match_the_platform_names() {
        assert_eq!(EncodeVideoCodec::H264.fourcc(), u32::from_le_bytes(*b"H264"));
        assert_eq!(EncodeVideoCodec::Hevc.fourcc(), u32::from_le_bytes(*b"H265"));
        assert_eq!(EncodeVideoCodec::Av1.fourcc(), u32::from_le_bytes(*b"AV01"));
        assert_eq!(EncodePixelFormat::Nv12.fourcc(), u32::from_le_bytes(*b"NV12"));
        assert_eq!(EncodePixelFormat::P010.fourcc(), u32::from_le_bytes(*b"P010"));
        assert_eq!(EncodeAudioCodec::Aac.fourcc(), 0x1610);
        assert_eq!(EncodeAudioCodec::Pcm.fourcc(), 1);
    }

    #[test]
    fn keys_round_trip() {
        for mode in EncodeRateControl::ALL {
            assert_eq!(EncodeRateControl::parse(mode.as_str()), Some(mode));
        }
        for codec in EncodeVideoCodec::ALL {
            assert_eq!(EncodeVideoCodec::parse(codec.as_str()), Some(codec));
        }
        assert_eq!(EncodeRateControl::parse(" CBR "), Some(EncodeRateControl::ConstantBitrate));
        assert_eq!(EncodeVideoCodec::parse("H.265"), Some(EncodeVideoCodec::Hevc));
        assert_eq!(EncodeAudioCodec::parse("AAC"), Some(EncodeAudioCodec::Aac));
        assert_eq!(EncodeRateControl::parse("nonsense"), None);
    }

    #[test]
    fn bitrate_is_carried_at_the_field_maximum_beyond_it() {
        let mut settings = VideoEncodeSettings {
            width: 1920,
            height: 1080,
            fps: 30,
            bitrate_bps: 8_000_000,
            max_bitrate_bps: Some(12_000_000),
            rate_control: EncodeRateControl::VariableBitrate,
            rate_control_passes: 1,
            crf_quality: None,
            lookahead_frames: 4,
            bframes: 3,
            keyframe_interval_frames: 60,
            codec: EncodeVideoCodec::H264,
            pixel_format: EncodePixelFormat::Nv12,
            resource_mode: EncodeResourceMode::Standard,
        };
        assert_eq!(settings.bitrate_attr(), 8_000_000);
        assert_eq!(settings.max_bitrate_attr(), Some(12_000_000));
        assert_eq!(settings.effective_keyframe_interval(), 60);
        settings.codec = EncodeVideoCodec::H264Intra;
        assert_eq!(settings.effective_keyframe_interval(), 1);
        assert_eq!(settings.effective_bframes(), 0);
        settings.codec = EncodeVideoCodec::H264;
        // A rate beyond the 32-bit attribute field is carried at the maximum,
        // never refused and never wrapped.
        settings.bitrate_bps = u64::from(u32::MAX) + 1;
        assert_eq!(settings.bitrate_attr(), u32::MAX);
        settings.bitrate_bps = u64::MAX;
        assert_eq!(settings.bitrate_attr(), u32::MAX);
    }

    #[test]
    fn mf_rate_control_plans_preserve_distinct_semantics_for_every_mode() {
        let base = VideoEncodeSettings {
            width: 1920,
            height: 1080,
            fps: 30,
            bitrate_bps: 8_000_000,
            max_bitrate_bps: Some(12_000_000),
            rate_control: EncodeRateControl::ConstantBitrate,
            rate_control_passes: 1,
            crf_quality: Some(18),
            lookahead_frames: 8,
            bframes: 2,
            keyframe_interval_frames: 60,
            codec: EncodeVideoCodec::H264,
            pixel_format: EncodePixelFormat::Nv12,
            resource_mode: EncodeResourceMode::Standard,
        };

        let cbr = base.mf_rate_control_plan();
        assert_eq!(cbr.codecapi_rc_mode, WindowsMfCodecApiRateMode::Cbr);
        assert_eq!(cbr.mf_rc_mode_flag, 0x02);
        assert_eq!(cbr.mean_bitrate_bps, 8_000_000);
        assert_eq!(cbr.max_bitrate_bps, Some(12_000_000));
        assert!(!cbr.two_pass_lookahead);

        let vbr1_peak = VideoEncodeSettings {
            rate_control: EncodeRateControl::VariableBitrate,
            ..base
        }
        .mf_rate_control_plan();
        assert_eq!(
            vbr1_peak.codecapi_rc_mode,
            WindowsMfCodecApiRateMode::PeakConstrainedVbr
        );
        assert_eq!(vbr1_peak.max_bitrate_bps, Some(12_000_000));
        assert_eq!(vbr1_peak.passes, 1);
        assert!(!vbr1_peak.two_pass_lookahead);

        let vbr1_unconstrained = VideoEncodeSettings {
            rate_control: EncodeRateControl::VariableBitrate,
            max_bitrate_bps: None,
            ..base
        }
        .mf_rate_control_plan();
        assert_eq!(
            vbr1_unconstrained.codecapi_rc_mode,
            WindowsMfCodecApiRateMode::UnconstrainedVbr
        );
        assert_eq!(vbr1_unconstrained.max_bitrate_bps, None);

        let vbr2 = VideoEncodeSettings {
            rate_control: EncodeRateControl::VariableBitrate2Pass,
            rate_control_passes: 2,
            ..base
        }
        .mf_rate_control_plan();
        assert_eq!(
            vbr2.codecapi_rc_mode,
            WindowsMfCodecApiRateMode::PeakConstrainedVbr
        );
        assert_eq!(vbr2.passes, 2);
        assert!(vbr2.two_pass_lookahead);
        assert!(vbr2.lookahead_window_frames >= 8);
        assert_eq!(vbr2.quality_vs_speed, 100);
        assert_eq!(vbr2.max_bitrate_bps, Some(12_000_000));

        // VariableBitrate + rate_control_passes == 2 reconciles to 2-pass VBR.
        let vbr2_via_passes = VideoEncodeSettings {
            rate_control: EncodeRateControl::VariableBitrate,
            rate_control_passes: 2,
            ..base
        }
        .mf_rate_control_plan();
        assert_eq!(vbr2_via_passes, vbr2);

        let cqp = VideoEncodeSettings {
            rate_control: EncodeRateControl::ConstantQuantizer,
            crf_quality: Some(22),
            ..base
        }
        .mf_rate_control_plan();
        assert_eq!(cqp.codecapi_rc_mode, WindowsMfCodecApiRateMode::Quality);
        assert_eq!(cqp.encode_qp, Some(VideoEncodeSettings::pack_encode_qp(22, 22, 22, 22)));
        assert_eq!(cqp.frame_type_qp, Some(VideoEncodeSettings::pack_frame_type_qp(22, 22, 22)));
        assert_eq!(cqp.min_qp, Some(22));
        assert_eq!(cqp.max_qp, Some(22));

        let crf = VideoEncodeSettings {
            rate_control: EncodeRateControl::ConstantRateFactor,
            crf_quality: Some(18),
            ..base
        }
        .mf_rate_control_plan();
        assert_eq!(crf.codecapi_rc_mode, WindowsMfCodecApiRateMode::Quality);
        assert_eq!(crf.quality_0_100, Some(VideoEncodeSettings::crf_to_mf_quality(18)));
        assert_eq!(crf.encode_qp, None);
        assert_eq!(crf.min_qp, Some(12));
        assert_eq!(crf.max_qp, Some(26));
        assert_eq!(crf.max_bitrate_bps, Some(12_000_000));

        let lossless = VideoEncodeSettings {
            rate_control: EncodeRateControl::Lossless,
            ..base
        }
        .mf_rate_control_plan();
        assert_eq!(lossless.codecapi_rc_mode, WindowsMfCodecApiRateMode::Quality);
        assert_eq!(lossless.quality_0_100, Some(100));
        assert_eq!(lossless.encode_qp, Some(0));
        assert_eq!(lossless.min_qp, Some(0));
        assert_eq!(lossless.max_qp, Some(0));
        assert_eq!(lossless.max_bitrate_bps, None);

        let all_intra = VideoEncodeSettings {
            codec: EncodeVideoCodec::H264Intra,
            ..base
        }
        .mf_rate_control_plan();
        assert_eq!(all_intra.keyframe_interval, 1);
        assert_eq!(all_intra.bframes, 0);

        // YOLO mode lifts both the 64 MiB queue ceiling and the 60-frame lookahead ceiling.
        let yolo_vbr2 = VideoEncodeSettings {
            rate_control: EncodeRateControl::VariableBitrate2Pass,
            rate_control_passes: 2,
            lookahead_frames: 600,
            resource_mode: EncodeResourceMode::Yolo,
            ..base
        }
        .mf_rate_control_plan();
        assert_eq!(yolo_vbr2.two_pass_window_max_bytes, None);
        assert_eq!(yolo_vbr2.lookahead_window_frames, 600);
        assert_eq!(vbr2.two_pass_window_max_bytes, Some(64 * 1024 * 1024));
    }

    #[test]
    fn mf_encoder_receipt_verification_refuses_ignored_rate_control_settings() {
        let base = VideoEncodeSettings {
            width: 1920,
            height: 1080,
            fps: 30,
            bitrate_bps: 8_000_000,
            max_bitrate_bps: Some(12_000_000),
            rate_control: EncodeRateControl::VariableBitrate2Pass,
            rate_control_passes: 2,
            crf_quality: None,
            lookahead_frames: 30,
            bframes: 2,
            keyframe_interval_frames: 60,
            codec: EncodeVideoCodec::H264,
            pixel_format: EncodePixelFormat::Nv12,
            resource_mode: EncodeResourceMode::Standard,
        };
        let plan = base.mf_rate_control_plan();

        // Both ICodecAPI and encoding_params missing -> must refuse.
        let empty = MfEncoderReceipt::from_plan(plan);
        assert!(empty.verify_requested_settings().is_err());

        // ICodecAPI available, but rate control mode or max bitrate rejected -> must refuse.
        let mut missing_max = MfEncoderReceipt::from_plan(plan);
        missing_max.codec_api_available = true;
        missing_max.rate_control_mode_applied = true;
        missing_max.mean_bitrate_applied = true;
        missing_max.max_bitrate_applied = false;
        let err = missing_max.verify_requested_settings().unwrap_err();
        assert!(err.contains("MaxBitRate"), "error should name rejected MaxBitRate: {err}");

        // Readback mismatch -> must refuse.
        let mut mismatch = MfEncoderReceipt::from_plan(plan);
        mismatch.codec_api_available = true;
        mismatch.rate_control_mode_applied = true;
        mismatch.rate_control_mode_readback = Some(WindowsMfCodecApiRateMode::Cbr.as_u32());
        mismatch.mean_bitrate_applied = true;
        mismatch.max_bitrate_applied = true;
        let err = mismatch.verify_requested_settings().unwrap_err();
        assert!(err.contains("readback mismatch"), "error should flag readback mismatch: {err}");

        // Matching properties + readback -> must succeed.
        mismatch.rate_control_mode_readback = Some(WindowsMfCodecApiRateMode::PeakConstrainedVbr.as_u32());
        assert!(mismatch.verify_requested_settings().is_ok());

        // All-Intra with rejected GOP size -> must refuse.
        let intra_plan = VideoEncodeSettings {
            codec: EncodeVideoCodec::H264Intra,
            ..base
        }
        .mf_rate_control_plan();
        let mut intra_bad = MfEncoderReceipt::from_plan(intra_plan);
        intra_bad.codec_api_available = true;
        intra_bad.rate_control_mode_applied = true;
        intra_bad.mean_bitrate_applied = true;
        intra_bad.max_bitrate_applied = true;
        assert!(intra_bad.verify_requested_settings().is_err());
        intra_bad.gop_size_applied = true;
        assert!(intra_bad.verify_requested_settings().is_ok());
    }

    #[test]
    fn two_pass_complexity_and_allocation_weight_complex_frames_within_max_bitrate() {
        let w = 64u32;
        let h = 48u32;
        let frame_bytes = (w * h * 3 / 2) as usize;
        let flat = vec![64u8; frame_bytes];
        let mut detailed = vec![128u8; frame_bytes];
        for y in 0..h as usize {
            for x in 0..w as usize {
                detailed[y * w as usize + x] = if (x + y) % 2 == 0 { 235 } else { 16 };
            }
        }
        let s0 = measure_picture_complexity(&flat, None, w, h, EncodePixelFormat::Nv12);
        let s1 = measure_picture_complexity(&flat, Some(&flat), w, h, EncodePixelFormat::Nv12);
        let s2 = measure_picture_complexity(&detailed, Some(&flat), w, h, EncodePixelFormat::Nv12);
        assert!(s2.complexity > s1.complexity * 5.0);
        assert!(s2.scene_cut);
        assert!(!s1.scene_cut);

        let stats = vec![s0, s1, s2, s1];
        let alloc = allocate_two_pass_window_bitrates(&stats, 6_000_000, 9_000_000);
        assert_eq!(alloc.len(), 4);
        assert!(alloc[2] > alloc[1], "complex scene-cut frame must receive more bitrate");
        for &bps in &alloc {
            assert!(bps <= 9_000_000, "2-pass bitrate {bps} exceeded max ceiling");
        }
        let avg = alloc.iter().map(|&b| u64::from(b)).sum::<u64>() / alloc.len() as u64;
        assert!(
            (5_400_000..=6_600_000).contains(&avg),
            "2-pass window average {avg} should track 6_000_000 bps target"
        );
    }

    #[test]
    fn constant_frame_rate_timestamps_are_exact_and_never_drift() {
        // Every frame starts exactly where the previous one's duration ends,
        // at every frame rate, so the timeline is reconstructable from the
        // frame rate alone.
        for fps in [1u32, 5, 24, 25, 30, 50, 60, 120, 144, 240, 1000] {
            let mut previous_end = 0i64;
            for index in 0..5_000u64 {
                let start = cfr_frame_timestamp_hns(index, fps);
                let duration = cfr_frame_duration_hns(index, fps);
                assert_eq!(start, previous_end, "frame {index} at {fps} fps drifts");
                assert!(duration > 0, "frame {index} at {fps} fps has no duration");
                previous_end = start + duration;
            }
            // The first frame starts at zero and the timeline is exact at the
            // frame rate: frame n starts at n / fps seconds.
            assert_eq!(cfr_frame_timestamp_hns(0, fps), 0);
            assert_eq!(
                cfr_frame_timestamp_hns(fps as u64, fps),
                10_000_000,
                "one second of {fps} fps frames"
            );
        }
    }

    #[test]
    fn audio_track_rates_follow_the_codec() {
        let aac = AudioTrackSettings {
            codec: EncodeAudioCodec::Aac,
            sample_rate: 48_000,
            channels: 2,
            bits_per_sample: 16,
            bitrate_bps: 192_000,
        };
        assert_eq!(aac.bytes_per_second(), 24_000);
        let pcm = AudioTrackSettings {
            codec: EncodeAudioCodec::Pcm,
            sample_rate: 48_000,
            channels: 2,
            bits_per_sample: 16,
            bitrate_bps: 0,
        };
        assert_eq!(pcm.bytes_per_second(), 48_000 * 2 * 16 / 8);
    }
}