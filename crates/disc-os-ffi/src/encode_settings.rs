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
    /// Single-pass variable bitrate with target and optional peak bitrate.
    VariableBitrate,
    /// Two-pass variable bitrate with first-pass complexity analysis and peak bitrate cap.
    VariableBitrateTwoPass,
    /// Perceptual constant rate factor (content-adaptive quantization).
    ConstantRateFactor,
    /// The encoder is given a fixed quantizer target and spends what the picture
    /// needs.
    ConstantQuantizer,
    /// The encoder spends what the picture needs with no rate held.
    Lossless,
}

impl EncodeRateControl {
    /// The neutral key the settings files store.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConstantBitrate => "cbr",
            Self::VariableBitrate => "vbr",
            Self::VariableBitrateTwoPass => "vbr_2pass",
            Self::ConstantRateFactor => "crf",
            Self::ConstantQuantizer => "cqp",
            Self::Lossless => "lossless",
        }
    }

    /// The name the mode is known by in a report.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ConstantBitrate => "CBR",
            Self::VariableBitrate => "VBR 1-Pass",
            Self::VariableBitrateTwoPass => "VBR 2-Pass",
            Self::ConstantRateFactor => "CRF",
            Self::ConstantQuantizer => "CQP",
            Self::Lossless => "Lossless",
        }
    }

    /// Parse a stored or typed key. Unknown keys are refused, never guessed.
    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "cbr" | "constant" | "constantbitrate" => Some(Self::ConstantBitrate),
            "vbr" | "vbr_1pass" | "vbr1" | "variable" | "variablebitrate" => {
                Some(Self::VariableBitrate)
            }
            "vbr_2pass" | "vbr2" | "2pass" | "two_pass" => Some(Self::VariableBitrateTwoPass),
            "crf" | "constantratefactor" => Some(Self::ConstantRateFactor),
            "cqp" | "constantquantizer" | "cq" => Some(Self::ConstantQuantizer),
            "lossless" => Some(Self::Lossless),
            _ => None,
        }
    }

    /// Every mode, in the order the product offers them.
    pub const ALL: [Self; 6] = [
        Self::ConstantBitrate,
        Self::VariableBitrate,
        Self::VariableBitrateTwoPass,
        Self::ConstantRateFactor,
        Self::ConstantQuantizer,
        Self::Lossless,
    ];
}

/// The compressed picture codec the writer is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EncodeVideoCodec {
    /// The baseline codec, edit-ready in standard NLE workflows without transcode.
    H264,
    /// The high efficiency codec.
    Hevc,
    /// The newest codec.
    Av1,
    /// Edit-ready 10-bit 4:2:2 intraframe ProRes 422 mezzanine codec (SMPTE RDD 36).
    ProRes,
    /// Edit-ready intraframe DNxHR mezzanine codec (SMPTE ST 2019).
    DnxHr,
    /// All-intraframe H.264 edit-ready codec (GOP length 1, zero B-frames).
    H264Intra,
}

impl EncodeVideoCodec {
    /// The four character code the platform names the codec by.
    pub const fn fourcc(self) -> u32 {
        match self {
            Self::H264 | Self::H264Intra => u32::from_le_bytes(*b"H264"),
            Self::Hevc => u32::from_le_bytes(*b"H265"),
            Self::Av1 => u32::from_le_bytes(*b"AV01"),
            Self::ProRes => u32::from_le_bytes(*b"apcn"),
            Self::DnxHr => u32::from_le_bytes(*b"AVdh"),
        }
    }

    /// The name the codec is known by in a report.
    pub const fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::Hevc => "HEVC",
            Self::Av1 => "AV1",
            Self::ProRes => "ProRes 422",
            Self::DnxHr => "DNxHR",
            Self::H264Intra => "H.264 Intra",
        }
    }

    /// The neutral key the settings files store.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
            Self::ProRes => "prores",
            Self::DnxHr => "dnxhr",
            Self::H264Intra => "h264_intra",
        }
    }

    /// Parse a stored or typed key. Unknown keys are refused, never guessed.
    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "h264" | "h.264" | "avc" => Some(Self::H264),
            "hevc" | "h265" | "h.265" => Some(Self::Hevc),
            "av1" | "av01" => Some(Self::Av1),
            "prores" | "prores422" | "prores_422" | "apcn" => Some(Self::ProRes),
            "dnxhr" | "dnxhd" | "avdh" => Some(Self::DnxHr),
            "h264_intra" | "avc_intra" | "intra" => Some(Self::H264Intra),
            _ => None,
        }
    }

    /// Whether this codec is an all-intraframe mezzanine codec for NLE ingest.
    pub const fn is_mezzanine_intra(self) -> bool {
        matches!(self, Self::ProRes | Self::DnxHr | Self::H264Intra)
    }

    /// Every codec, in the order the product offers them.
    pub const ALL: [Self; 6] = [
        Self::Hevc,
        Self::Av1,
        Self::H264,
        Self::ProRes,
        Self::DnxHr,
        Self::H264Intra,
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
    /// The target average picture rate in bits a second.
    pub bitrate_bps: u64,
    /// Optional VBV peak picture rate in bits a second; zero leaves peak rate automatic.
    pub max_bitrate_bps: u64,
    /// How the encoder holds the rate.
    pub rate_control: EncodeRateControl,
    /// Number of VBR passes (`1` or `2`).
    pub vbr_passes: u8,
    /// Constant quality level for CQP / CRF (`0..=51`).
    pub qp_crf: u8,
    /// Signed audio resync offset in milliseconds (positive delays audio, negative advances audio).
    pub audio_sync_offset_ms: i64,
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

    /// The peak VBV rate as a 32-bit attribute field, or zero when automatic.
    pub fn max_bitrate_attr(&self) -> u32 {
        u32::try_from(self.max_bitrate_bps).unwrap_or(u32::MAX)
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
        assert_eq!(EncodeVideoCodec::ProRes.fourcc(), u32::from_le_bytes(*b"apcn"));
        assert_eq!(EncodeVideoCodec::DnxHr.fourcc(), u32::from_le_bytes(*b"AVdh"));
        assert_eq!(EncodeVideoCodec::H264Intra.fourcc(), u32::from_le_bytes(*b"H264"));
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
        assert_eq!(EncodeRateControl::parse("vbr_1pass"), Some(EncodeRateControl::VariableBitrate));
        assert_eq!(EncodeRateControl::parse("vbr_2pass"), Some(EncodeRateControl::VariableBitrateTwoPass));
        assert_eq!(EncodeRateControl::parse("crf"), Some(EncodeRateControl::ConstantRateFactor));
        assert_eq!(EncodeVideoCodec::parse("H.265"), Some(EncodeVideoCodec::Hevc));
        assert_eq!(EncodeVideoCodec::parse("prores"), Some(EncodeVideoCodec::ProRes));
        assert_eq!(EncodeVideoCodec::parse("dnxhr"), Some(EncodeVideoCodec::DnxHr));
        assert_eq!(EncodeVideoCodec::parse("h264_intra"), Some(EncodeVideoCodec::H264Intra));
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
            max_bitrate_bps: 12_000_000,
            rate_control: EncodeRateControl::VariableBitrate,
            vbr_passes: 1,
            qp_crf: 18,
            audio_sync_offset_ms: 0,
            lookahead_frames: 4,
            bframes: 3,
            keyframe_interval_frames: 60,
            codec: EncodeVideoCodec::H264,
            pixel_format: EncodePixelFormat::Nv12,
        };
        assert_eq!(settings.bitrate_attr(), 8_000_000);
        assert_eq!(settings.max_bitrate_attr(), 12_000_000);
        // A rate beyond the 32-bit attribute field is carried at the maximum,
        // never refused and never wrapped.
        settings.bitrate_bps = u64::from(u32::MAX) + 1;
        assert_eq!(settings.bitrate_attr(), u32::MAX);
        settings.bitrate_bps = u64::MAX;
        assert_eq!(settings.bitrate_attr(), u32::MAX);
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