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
    /// Single-pass variable bitrate up to the target/max rate.
    VariableBitrate,
    /// Two-pass variable bitrate: Pass 1 analyzes complexity and Pass 2 allocates
    /// bits globally against target and maximum bitrate.
    VariableBitrate2Pass,
    /// The encoder is given a quantizer target and spends what the picture
    /// needs.
    ConstantQuantizer,
    /// Psychovisual complexity-adaptive constant rate factor (distinct from fixed-QP CQP).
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
            Self::VariableBitrate => "VBR 1-Pass",
            Self::VariableBitrate2Pass => "VBR 2-Pass",
            Self::ConstantQuantizer => "CQP",
            Self::ConstantRateFactor => "CRF",
            Self::Lossless => "Lossless",
        }
    }

    /// Parse a stored or typed key. Unknown keys are refused, never guessed.
    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "cbr" | "constant" | "constantbitrate" => Some(Self::ConstantBitrate),
            "vbr" | "vbr_1pass" | "vbr-1pass" | "vbr1pass" | "1pass" | "abr" | "variable"
            | "variablebitrate" => Some(Self::VariableBitrate),
            "vbr_2pass"
            | "vbr-2pass"
            | "vbr2"
            | "vbr2pass"
            | "2pass"
            | "two_pass"
            | "twopass"
            | "variablebitratetwopass" => Some(Self::VariableBitrate2Pass),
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
    /// The baseline codec edited natively by non-linear editors without transcode.
    H264,
    /// Edit-ready all-intra H.264 (every frame is an IDR keyframe).
    H264Intra,
    /// The high efficiency codec.
    Hevc,
    /// The newest codec.
    Av1,
    /// SMPTE RDD 36 422 Proxy (10-bit 4:2:2 intraframe mezzanine, `apco`).
    ProResProxy,
    /// SMPTE RDD 36 422 LT (10-bit 4:2:2 intraframe mezzanine, `apcs`).
    ProResLt,
    /// SMPTE RDD 36 422 (10-bit 4:2:2 intraframe mezzanine, `apcn`).
    ProRes422,
    /// SMPTE RDD 36 422 HQ (10-bit 4:2:2 intraframe mezzanine, `apch`).
    ProRes422Hq,
    /// SMPTE RDD 36 4444 (10-bit 4:4:4 intraframe mezzanine, `ap4h`).
    ProRes4444,
    /// SMPTE RDD 36 4444 XQ (10-bit 4:4:4 intraframe mezzanine, `ap4x`).
    ProRes4444Xq,
}

impl EncodeVideoCodec {
    /// The four character code the platform names the codec by.
    pub const fn fourcc(self) -> u32 {
        match self {
            Self::H264 | Self::H264Intra => u32::from_le_bytes(*b"H264"),
            Self::Hevc => u32::from_le_bytes(*b"H265"),
            Self::Av1 => u32::from_le_bytes(*b"AV01"),
            Self::ProResProxy => u32::from_le_bytes(*b"apco"),
            Self::ProResLt => u32::from_le_bytes(*b"apcs"),
            Self::ProRes422 => u32::from_le_bytes(*b"apcn"),
            Self::ProRes422Hq => u32::from_le_bytes(*b"apch"),
            Self::ProRes4444 => u32::from_le_bytes(*b"ap4h"),
            Self::ProRes4444Xq => u32::from_le_bytes(*b"ap4x"),
        }
    }

    /// The name the codec is known by in a report.
    pub const fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::H264Intra => "H.264 All-Intra",
            Self::Hevc => "HEVC",
            Self::Av1 => "AV1",
            Self::ProResProxy => "SMPTE RDD 36 422 Proxy",
            Self::ProResLt => "SMPTE RDD 36 422 LT",
            Self::ProRes422 => "SMPTE RDD 36 422",
            Self::ProRes422Hq => "SMPTE RDD 36 422 HQ",
            Self::ProRes4444 => "SMPTE RDD 36 4444",
            Self::ProRes4444Xq => "SMPTE RDD 36 4444 XQ",
        }
    }

    /// The neutral key the settings files store.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::H264Intra => "h264_intra",
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
            Self::ProResProxy => "prores_proxy",
            Self::ProResLt => "prores_lt",
            Self::ProRes422 => "prores_422",
            Self::ProRes422Hq => "prores_422_hq",
            Self::ProRes4444 => "prores_4444",
            Self::ProRes4444Xq => "prores_4444_xq",
        }
    }

    /// Parse a stored or typed key. Unknown keys are refused, never guessed.
    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "h264" | "h.264" | "avc" => Some(Self::H264),
            "h264_intra" | "h264-intra" | "all_intra" | "avc_intra" | "avc-intra" => {
                Some(Self::H264Intra)
            }
            "hevc" | "h265" | "h.265" => Some(Self::Hevc),
            "av1" | "av01" => Some(Self::Av1),
            "prores_proxy" | "prores-proxy" | "apco" => Some(Self::ProResProxy),
            "prores_lt" | "prores-lt" | "apcs" => Some(Self::ProResLt),
            "prores" | "prores_422" | "prores-422" | "prores422" | "apcn" => Some(Self::ProRes422),
            "prores_422_hq" | "prores-422-hq" | "prores_hq" | "prores-hq" | "apch" => {
                Some(Self::ProRes422Hq)
            }
            "prores_4444" | "prores-4444" | "prores4444" | "ap4h" => Some(Self::ProRes4444),
            "prores_4444_xq" | "prores-4444-xq" | "prores4444xq" | "ap4x" => {
                Some(Self::ProRes4444Xq)
            }
            _ => None,
        }
    }

    /// Every codec, in the order the product prefers them.
    pub const ALL: [Self; 10] = [
        Self::Hevc,
        Self::Av1,
        Self::H264,
        Self::H264Intra,
        Self::ProRes4444Xq,
        Self::ProRes4444,
        Self::ProRes422Hq,
        Self::ProRes422,
        Self::ProResLt,
        Self::ProResProxy,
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
                u64::from(self.sample_rate)
                    * u64::from(self.channels)
                    * u64::from(self.bits_per_sample)
                    / 8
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
    /// The average picture rate in bits a second.
    pub bitrate_bps: u64,
    /// How the encoder holds the rate.
    pub rate_control: EncodeRateControl,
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

/// Normalize a live hardware CBR bitrate request in kilobits per second.
///
/// Hardware encoders honor runtime bitrates down to 1 kbps with no artificial
/// 128 kbps floor; zero is raised only to 1 kbps so rate-control fields stay
/// strictly positive.
pub const fn normalize_live_bitrate_kbps(bitrate_kbps: u32) -> u32 {
    if bitrate_kbps == 0 {
        1
    } else {
        bitrate_kbps
    }
}

/// Convert a live hardware CBR bitrate request (kbps) into bits per second for
/// 32-bit driver fields (NVENC, VA-API, Media Foundation) without an artificial
/// 128 kbps floor.
pub const fn live_bitrate_bps_u32(bitrate_kbps: u32) -> u32 {
    normalize_live_bitrate_kbps(bitrate_kbps).saturating_mul(1_000)
}

/// Convert a live hardware CBR bitrate request (kbps) into bits per second for
/// 64-bit driver fields (Vulkan Video) without an artificial 128 kbps floor.
pub const fn live_bitrate_bps_u64(bitrate_kbps: u32) -> u64 {
    (normalize_live_bitrate_kbps(bitrate_kbps) as u64) * 1_000
}

/// Convert an applied hardware bitrate in bits per second back to kilobits per
/// second for truthful receipt reporting.
pub const fn applied_bitrate_kbps_from_bps(bitrate_bps: u64) -> u32 {
    let kbps = bitrate_bps / 1_000;
    if kbps == 0 {
        1
    } else if kbps > u32::MAX as u64 {
        u32::MAX
    } else {
        kbps as u32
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
        assert_eq!(
            EncodeVideoCodec::H264.fourcc(),
            u32::from_le_bytes(*b"H264")
        );
        assert_eq!(
            EncodeVideoCodec::Hevc.fourcc(),
            u32::from_le_bytes(*b"H265")
        );
        assert_eq!(EncodeVideoCodec::Av1.fourcc(), u32::from_le_bytes(*b"AV01"));
        assert_eq!(
            EncodePixelFormat::Nv12.fourcc(),
            u32::from_le_bytes(*b"NV12")
        );
        assert_eq!(
            EncodePixelFormat::P010.fourcc(),
            u32::from_le_bytes(*b"P010")
        );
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
        assert_eq!(
            EncodeRateControl::parse(" CBR "),
            Some(EncodeRateControl::ConstantBitrate)
        );
        assert_eq!(
            EncodeVideoCodec::parse("H.265"),
            Some(EncodeVideoCodec::Hevc)
        );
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
            rate_control: EncodeRateControl::VariableBitrate,
            lookahead_frames: 4,
            bframes: 3,
            keyframe_interval_frames: 60,
            codec: EncodeVideoCodec::H264,
            pixel_format: EncodePixelFormat::Nv12,
        };
        assert_eq!(settings.bitrate_attr(), 8_000_000);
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

    #[test]
    fn live_hardware_bitrate_honors_sub_128_kbps_without_floor() {
        for kbps in [1u32, 16, 32, 64, 96, 127, 128, 2_500] {
            assert_eq!(normalize_live_bitrate_kbps(kbps), kbps);
            assert_eq!(live_bitrate_bps_u32(kbps), kbps * 1_000);
            assert_eq!(live_bitrate_bps_u64(kbps), u64::from(kbps) * 1_000);
            assert_eq!(applied_bitrate_kbps_from_bps(u64::from(kbps) * 1_000), kbps);
        }
        assert_eq!(normalize_live_bitrate_kbps(0), 1);
        assert_eq!(live_bitrate_bps_u32(0), 1_000);
        assert_eq!(live_bitrate_bps_u64(0), 1_000);
        assert_eq!(applied_bitrate_kbps_from_bps(0), 1);
    }
}
