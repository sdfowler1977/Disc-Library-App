//! Tuning profiles for the operating system's hardware video encoders.
//!
//! The product renders a disc into a video file. The operating system ships
//! hardware video encoders, and each of them wants the same four answers
//! before the first picture is submitted: how the rate is held, how large the
//! target is, how the pictures are grouped, and how the colour is described.
//! This module works those answers out from the measured picture format and
//! the quality step the user picked, and then negotiates the request against
//! what the platform's encoder family can actually do.
//!
//! Everything here is plain Rust: no operating system call, no pointer, no
//! third party runtime and no encoder of its own. The platform's encoder is
//! configured from the values produced here, and the values themselves are
//! computed here.
//!
//! Two encoder families are described:
//!
//! * `EncoderPlatform::WindowsMediaFoundation` is the system media encoder on
//!   Windows. The product writes through it, and it uses a hardware encoder
//!   when the machine has one.
//! * `EncoderPlatform::LinuxVaapi` is the video acceleration interface on
//!   Linux. Its encoder families are reached the same way, through the
//!   driver.
//!
//! The rate ladder is keyed to the picture height, the way the product's own
//! preset is, so the hardware path never spends less than the software path
//! on the same picture. The picture rate scales the target, because twice
//! the pictures a second needs twice the bits.

// Parts of this module are the settings a platform encoder is configured
// from. The encoder surface the product drives today takes the rate and
// nothing else, so the settings it does not take yet stay quiet rather than
// hiding the ones that matter.
#![allow(dead_code)]

/// The operating system encoder family a profile targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderPlatform {
    /// The system media encoder on Windows.
    WindowsMediaFoundation,
    /// The video acceleration interface on Linux.
    LinuxVaapi,
    /// The video acceleration interface on Linux, driven through the graphics
    /// interface the machine's driver stack publishes.
    LinuxVulkan,
}

impl EncoderPlatform {
    /// The encoder family this build talks to.
    pub const fn host() -> Self {
        if cfg!(target_os = "windows") {
            Self::WindowsMediaFoundation
        } else {
            Self::LinuxVaapi
        }
    }

    /// A short name for the family, for the report the user reads.
    pub const fn label(self) -> &'static str {
        match self {
            Self::WindowsMediaFoundation => "Windows hardware encoder",
            Self::LinuxVaapi => "Linux hardware encoder",
            Self::LinuxVulkan => "Linux graphics hardware encoder",
        }
    }

    /// Whether the product drives this family's hardware encoder.
    ///
    /// The Windows path writes through the system media encoder, which uses a
    /// hardware encoder when the machine has one. The Linux path encodes in
    /// process, so the interface's encoder is not driven and the profile is
    /// kept ready for it.
    pub const fn product_uses_hardware_encoder(self) -> bool {
        matches!(self, Self::WindowsMediaFoundation)
    }
}

/// The picture format an encoder works with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureFormat {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The number of pictures a second.
    pub frames_per_second: u32,
}

impl PictureFormat {
    /// A picture format.
    pub const fn new(width: u32, height: u32, frames_per_second: u32) -> Self {
        Self {
            width,
            height,
            frames_per_second,
        }
    }

    /// A picture format from a frame rate written as a fraction.
    ///
    /// A fraction that does not describe a rate becomes one picture a second,
    /// so the ladder never divides by nothing and two callers that read the
    /// same source agree on the rate.
    pub fn from_rational(width: u32, height: u32, numerator: u32, denominator: u32) -> Self {
        let rate = if denominator == 0 || numerator == 0 {
            1
        } else {
            ((f64::from(numerator) / f64::from(denominator)).round() as u32).max(1)
        };
        Self {
            width,
            height,
            frames_per_second: rate,
        }
    }

    /// The number of picture elements in one picture.
    pub const fn pixels(self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// The picture rate, never zero.
    pub const fn rate(self) -> u32 {
        if self.frames_per_second == 0 {
            1
        } else {
            self.frames_per_second
        }
    }

    /// Whether the picture is one an encoder can take at all.
    pub const fn is_encodable(self) -> bool {
        self.width >= 16 && self.height >= 16 && self.width <= 8192 && self.height <= 4320
    }
}

/// The bitrate step the user picked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RateStep {
    /// The default step.
    #[default]
    Standard,
    /// The step above the default.
    High,
    /// The highest step.
    Maximum,
}

impl RateStep {
    /// The step's name, as the settings file spells it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Standard => "normal",
            Self::High => "high",
            Self::Maximum => "maximum",
        }
    }

    /// The step's place in the ladder.
    pub const fn index(self) -> usize {
        match self {
            Self::Standard => 0,
            Self::High => 1,
            Self::Maximum => 2,
        }
    }

    /// The step at a place in the ladder.
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Standard),
            1 => Some(Self::High),
            2 => Some(Self::Maximum),
            _ => None,
        }
    }
}

/// The bitrate ladder.
///
/// The ladder holds a rate as a density: kilobits a second for every picture,
/// scaled by the size of the picture class. The size term is keyed to the
/// picture height, the way the product's own preset is, so a picture of the
/// same height is given the same budget whatever its width and the hardware
/// path cannot spend less than the software path on the same picture. The
/// picture rate scales the result, because twice the pictures a second needs
/// twice the bits.
///
/// The density is measured against the high definition class, where the
/// ladder spends 10 000, 14 000 and 20 000 kilobits a second at twenty four
/// pictures a second.
#[derive(Debug, Clone, Copy)]
pub struct QualityLadder {
    density: [u32; 3],
}

impl Default for QualityLadder {
    fn default() -> Self {
        Self {
            density: [201, 281, 402],
        }
    }
}

impl QualityLadder {
    /// A ladder with its own densities, in kilobits a second per reference
    /// megapixel per picture.
    pub const fn new(density: [u32; 3]) -> Self {
        Self { density }
    }

    /// The density a step spends on a picture, in kilobits a second per
    /// picture.
    pub fn density(&self, step: RateStep, format: PictureFormat) -> f64 {
        f64::from(self.density[step.index()]) * size_term(format.height)
    }

    /// The rate a step spends on a picture, in kilobits a second.
    pub fn target_bitrate_kbps(&self, step: RateStep, format: PictureFormat) -> u32 {
        self.bitrate_for_density(self.density(step, format), format)
    }

    /// The rate a density spends on a picture, in kilobits a second.
    pub fn bitrate_for_density(&self, density: f64, format: PictureFormat) -> u32 {
        let rate = (density * class_megapixels(format.height) * f64::from(format.rate())).round();
        rate.clamp(0.0, f64::from(u32::MAX)) as u32
    }
}

/// The size term the ladder applies to a picture height.
///
/// The three classes are the product's own preset classes: the factor that
/// goes with the class and the reference picture of the class.
fn size_term(height: u32) -> f64 {
    match height {
        0..=720 => 1.24,
        721..=1080 => 1.00,
        _ => 0.80,
    }
}

/// The reference picture size of a picture height, in megapixels.
fn class_megapixels(height: u32) -> f64 {
    match height {
        0..=720 => 0.921_6,
        721..=1080 => 2.073_6,
        _ => 8.294_4,
    }
}

/// How an encoder holds its rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateControlMode {
    /// Every picture group is given the same budget.
    ConstantBitrate,
    /// Single-pass variable bitrate with target and max ceiling.
    VariableBitrate,
    /// Two-pass variable bitrate with Pass-1 analysis and global target/max allocation.
    VariableBitrateTwoPass,
    /// True psychovisual Constant Rate Factor (complexity-adaptive rate factor).
    ConstantRateFactor,
    /// The encoder is given a quality target and works out the rate.
    ConstantQuality,
    /// The encoder is given a quantizer and spends what the picture needs.
    ConstantQuantizer,
}

/// Number of encoding passes for variable-bitrate (VBR) rate control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VbrPassMode {
    /// Single-pass VBR with real-time target and maximum bitrate VBV control.
    #[default]
    OnePass,
    /// Two-pass VBR: pass 1 measures per-frame complexity and coded bit cost;
    /// pass 2 allocates bits across the program under the target and max
    /// bitrate constraints.
    TwoPass,
}

/// The rate settings for one encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateProfile {
    /// How the encoder holds the target rate.
    pub mode: RateControlMode,
    /// The rate the encoder aims at, in kilobits a second.
    pub target_bitrate_kbps: u32,
    /// The highest rate the encoder may reach, in kilobits a second.
    pub max_bitrate_kbps: u32,
    /// The encoder's rate buffer, in kilobits.
    pub buffer_size_kbits: u32,
    /// The lowest quantizer the encoder may use.
    pub min_quantizer: u8,
    /// The highest quantizer the encoder may use.
    pub max_quantizer: u8,
}

impl RateProfile {
    /// The rate settings for a quality step and a picture.
    ///
    /// The ceiling is half again the target, and the buffer holds two
    /// seconds at the target rate, which is the pair of numbers the
    /// product's own encoder settings have always used.
    pub fn for_step(step: RateStep, format: PictureFormat, mode: RateControlMode) -> Self {
        let target = QualityLadder::default().target_bitrate_kbps(step, format);
        Self::for_bitrate(target, mode)
    }

    /// The rate settings for a rate the caller names itself.
    ///
    /// A caller that holds its own rate - a capture that records at the rate
    /// the user asked for - gets the same ceiling and buffer the quality
    /// ladder uses: the encoder may reach half again the target and the
    /// buffer holds two seconds at the target rate.
    pub fn for_bitrate(target_bitrate_kbps: u32, mode: RateControlMode) -> Self {
        Self {
            mode,
            target_bitrate_kbps,
            max_bitrate_kbps: target_bitrate_kbps + target_bitrate_kbps / 2,
            buffer_size_kbits: target_bitrate_kbps * 2,
            min_quantizer: 10,
            max_quantizer: 51,
        }
    }
}

/// The rate and distortion model the ladder and the controller share.
///
/// The classic relation between rate and distortion holds that the rate of a
/// picture group falls with the distortion as a power near one half, and the
/// distortion of a uniform quantizer grows with the square of the
/// quantizer. The rate therefore falls with the quantizer as a power near
/// one point two, and that is the slope the model uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateModel {
    /// The rate, in kilobits a second per picture, that the reference
    /// quantizer spends.
    pub reference_density: f64,
    /// The quantizer that spends the reference rate.
    pub reference_quantizer: u8,
    /// The slope of the rate against the quantizer.
    pub slope: f64,
}

impl Default for RateModel {
    fn default() -> Self {
        let ladder = QualityLadder::default();
        let reference = PictureFormat::new(1920, 1080, 24);
        Self {
            reference_density: ladder.density(RateStep::Standard, reference),
            reference_quantizer: 26,
            slope: 1.2,
        }
    }
}

impl RateModel {
    /// The quantizer that spends a rate on a picture.
    ///
    /// A higher rate needs a lower quantizer, so the quantizer falls as the
    /// rate rises.
    pub fn quantizer_for_density(&self, density: f64) -> u8 {
        let ratio = (density / self.reference_density).max(f64::MIN_POSITIVE);
        let quantizer = f64::from(self.reference_quantizer) * ratio.powf(-1.0 / self.slope);
        quantizer.round().clamp(1.0, 51.0) as u8
    }

    /// The rate a quantizer spends on a picture, in kilobits a second.
    pub fn rate_for_quantizer(&self, quantizer: u8, format: PictureFormat) -> u32 {
        let ratio = f64::from(quantizer) / f64::from(self.reference_quantizer);
        let density = self.reference_density * ratio.powf(self.slope);
        QualityLadder::default().bitrate_for_density(density, format)
    }
}

/// The controller that holds a target rate.
///
/// A quantizer step is worth about a twelfth of the rate, the customary rule
/// of thumb for H.264 rate control: raising the quantizer by one step takes
/// about twelve per cent off the rate. The controller moves the quantizer
/// with that rule, keeps it inside the range the encoder accepts, and leaves
/// it alone when the measured rate is already close to the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateController {
    target_bitrate_kbps: u32,
    quantizer: u8,
    min_quantizer: u8,
    max_quantizer: u8,
}

impl RateController {
    /// A controller that aims at a target rate with a starting quantizer.
    pub const fn new(
        target_bitrate_kbps: u32,
        quantizer: u8,
        min_quantizer: u8,
        max_quantizer: u8,
    ) -> Self {
        let low = if min_quantizer > max_quantizer {
            max_quantizer
        } else {
            min_quantizer
        };
        let high = if min_quantizer > max_quantizer {
            max_quantizer
        } else {
            max_quantizer
        };
        Self {
            target_bitrate_kbps,
            quantizer: if quantizer < low {
                low
            } else if quantizer > high {
                high
            } else {
                quantizer
            },
            min_quantizer: low,
            max_quantizer: high,
        }
    }

    /// The rate the controller aims at, in kilobits a second.
    pub const fn target_bitrate_kbps(&self) -> u32 {
        self.target_bitrate_kbps
    }

    /// The quantizer the encoder is running at.
    pub const fn quantizer(&self) -> u8 {
        self.quantizer
    }

    /// The lowest quantizer the encoder may use.
    pub const fn min_quantizer(&self) -> u8 {
        self.min_quantizer
    }

    /// The highest quantizer the encoder may use.
    pub const fn max_quantizer(&self) -> u8 {
        self.max_quantizer
    }

    /// Move the quantizer toward the target after a measured rate.
    ///
    /// A rate below the target lowers the quantizer and a rate above it
    /// raises the quantizer. A measured rate within about six per cent of the
    /// target leaves the quantizer alone, so the controller does not hunt.
    pub fn update(&mut self, measured_bitrate_kbps: u32) -> u8 {
        let target = f64::from(self.target_bitrate_kbps.max(1));
        let measured = f64::from(measured_bitrate_kbps.max(1));
        let steps = (target / measured).log2() / 1.12f64.log2();
        let whole = steps.round() as i32;
        if whole == 0 {
            return self.quantizer;
        }
        let next = self.quantizer as i32 - whole;
        self.quantizer = next.clamp(self.min_quantizer as i32, self.max_quantizer as i32) as u8;
        self.quantizer
    }
}

/// How the pictures are grouped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GopProfile {
    /// The number of pictures between two key pictures.
    pub keyframe_interval_frames: u32,
    /// The number of bi-directional pictures a group may hold.
    pub max_b_frames: u8,
    /// The number of reference pictures the encoder keeps for the group.
    pub reference_frames: u8,
    /// Whether a scene change starts a new group.
    pub scene_cut_keyframes: bool,
}

impl GopProfile {
    /// The group the product asks for at a picture rate.
    ///
    /// A key picture every two seconds keeps a disc easy to seek and gives
    /// the rate control a fresh start after a scene change. The cadence holds
    /// at every frame rate: no ceiling shortens it.
    pub fn for_format(format: PictureFormat) -> Self {
        Self {
            keyframe_interval_frames: (format.rate() * 2).max(1),
            max_b_frames: 2,
            reference_frames: 2,
            scene_cut_keyframes: true,
        }
    }
}

/// The colour system a picture is described in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorStandard {
    /// The colour system of standard definition television.
    Bt601,
    /// The colour system of high definition television.
    Bt709,
    /// The colour system of pictures above high definition.
    Bt2020,
}

/// The range the luma and chroma values cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorRange {
    /// The luma covers sixteen to two hundred and thirty five and the chroma
    /// covers sixteen to two hundred and forty.
    Limited,
    /// The luma and the chroma cover the whole range.
    Full,
}

/// The chroma sample location code for a picture whose chroma sits beside
/// the luma, the way a moving picture source carries it.
pub const CHROMA_LEFT: u8 = 0;

/// The chroma sample location code for a picture whose chroma sits between
/// the luma samples.
pub const CHROMA_CENTER: u8 = 1;

/// The colour description carried with the pictures.
///
/// The codes are the ones the picture coding standards publish for the
/// colour primaries, the transfer characteristics and the matrix
/// coefficients, so a platform encoder can be told the colour description
/// without anything being translated twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorProfile {
    /// The colour system.
    pub standard: ColorStandard,
    /// The range the values cover.
    pub range: ColorRange,
    /// The chroma sample location code.
    pub chroma_siting: u8,
    /// The picture lines the profile was chosen for. The standard definition
    /// codes differ between the 525 and the 625 line systems.
    pub picture_lines: u32,
}

impl ColorProfile {
    /// The colour description that matches a picture format.
    pub fn for_format(format: PictureFormat) -> Self {
        let standard = match format.height {
            0..=576 => ColorStandard::Bt601,
            577..=1080 => ColorStandard::Bt709,
            _ => ColorStandard::Bt2020,
        };
        Self {
            standard,
            range: ColorRange::Limited,
            chroma_siting: CHROMA_LEFT,
            picture_lines: format.height,
        }
    }

    /// The colour primaries code.
    pub const fn primaries(self) -> u8 {
        match self.standard {
            ColorStandard::Bt601 => {
                if self.picture_lines <= 480 {
                    6
                } else {
                    5
                }
            }
            ColorStandard::Bt709 => 1,
            ColorStandard::Bt2020 => 9,
        }
    }

    /// The transfer characteristics code.
    pub const fn transfer(self) -> u8 {
        match self.standard {
            ColorStandard::Bt601 => {
                if self.picture_lines <= 480 {
                    6
                } else {
                    5
                }
            }
            ColorStandard::Bt709 => 1,
            ColorStandard::Bt2020 => 14,
        }
    }

    /// The matrix coefficients code.
    pub const fn matrix(self) -> u8 {
        match self.standard {
            ColorStandard::Bt601 => {
                if self.picture_lines <= 480 {
                    6
                } else {
                    5
                }
            }
            ColorStandard::Bt709 => 1,
            ColorStandard::Bt2020 => 9,
        }
    }

    /// Whether the picture covers the whole range.
    pub const fn full_range(self) -> bool {
        matches!(self.range, ColorRange::Full)
    }
}

/// What an encoder family can do.
///
/// The values are the conservative common subset of the family: the largest
/// picture every encoder in the family takes, the rate control modes every
/// one of them offers, and the group sizes every one of them accepts. A
/// picture outside the subset is left to the software path, and a picture
/// inside it may still be refused by the encoder on the machine, which the
/// product's own fallback covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareCapabilities {
    /// The family the capabilities describe.
    pub platform: EncoderPlatform,
    /// The widest picture the family's encoder takes.
    pub max_width: u32,
    /// The tallest picture the family's encoder takes.
    pub max_height: u32,
    /// The fastest picture the family's encoder takes.
    pub max_frames_per_second: u32,
    /// The rate control modes the family offers.
    pub rate_control_modes: &'static [RateControlMode],
    /// The most bi-directional pictures a group may hold.
    pub max_b_frames: u8,
    /// The most reference pictures the encoder may keep.
    pub max_reference_frames: u8,
    /// Whether the family takes a key picture interval.
    pub accepts_keyframe_interval: bool,
    /// Whether the family takes a colour description.
    pub accepts_colour_description: bool,
    /// Whether the family offers a picture that covers the whole range.
    pub accepts_full_range: bool,
    /// The lowest quantizer the family's encoder uses.
    pub min_quantizer: u8,
    /// The highest quantizer the family's encoder uses.
    pub max_quantizer: u8,
}

impl HardwareCapabilities {
    /// The profile every encoder in the family meets.
    pub const fn for_platform(platform: EncoderPlatform) -> Self {
        match platform {
            EncoderPlatform::WindowsMediaFoundation => Self {
                platform,
                max_width: 4096,
                max_height: 2160,
                max_frames_per_second: 60,
                rate_control_modes: &[
                    RateControlMode::ConstantBitrate,
                    RateControlMode::VariableBitrate,
                    RateControlMode::ConstantQuality,
                ],
                max_b_frames: 3,
                max_reference_frames: 4,
                accepts_keyframe_interval: true,
                accepts_colour_description: true,
                accepts_full_range: true,
                min_quantizer: 0,
                max_quantizer: 51,
            },
            EncoderPlatform::LinuxVaapi => Self {
                platform,
                max_width: 4096,
                max_height: 2160,
                max_frames_per_second: 60,
                rate_control_modes: &[
                    RateControlMode::ConstantBitrate,
                    RateControlMode::VariableBitrate,
                    RateControlMode::ConstantQuality,
                    RateControlMode::ConstantQuantizer,
                ],
                max_b_frames: 2,
                max_reference_frames: 4,
                accepts_keyframe_interval: true,
                accepts_colour_description: true,
                accepts_full_range: true,
                min_quantizer: 0,
                max_quantizer: 51,
            },
            EncoderPlatform::LinuxVulkan => Self {
                platform,
                max_width: 4096,
                max_height: 2160,
                max_frames_per_second: 60,
                rate_control_modes: &[
                    RateControlMode::ConstantBitrate,
                    RateControlMode::VariableBitrate,
                    RateControlMode::ConstantQuality,
                    RateControlMode::ConstantQuantizer,
                ],
                max_b_frames: 2,
                max_reference_frames: 4,
                accepts_keyframe_interval: true,
                accepts_colour_description: true,
                accepts_full_range: true,
                min_quantizer: 0,
                max_quantizer: 51,
            },
        }
    }
}

/// The video codec an encoder is asked to produce.
///
/// Covers delivery codecs (H.264, HEVC, AV1) as well as edit-ready
/// all-intraframe mezzanine codecs (SMPTE RDD 36 ProRes 422/HQ/LT/Proxy/4444,
/// SMPTE ST 2019 DNxHR LB/SQ/HQ/HQX, and lossless FFV1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VideoCodec {
    /// The baseline delivery codec (ITU-T H.264 / AVC).
    H264,
    /// The high efficiency delivery codec (ITU-T H.265 / HEVC).
    Hevc,
    /// AOMedia Video 1 (AV1).
    Av1,
    /// ProRes 422 Proxy (SMPTE RDD 36, 10-bit 4:2:2 intraframe mezzanine).
    ProRes422Proxy,
    /// ProRes 422 LT (SMPTE RDD 36, 10-bit 4:2:2 intraframe mezzanine).
    ProRes422Lt,
    /// ProRes 422 (SMPTE RDD 36, 10-bit 4:2:2 intraframe mezzanine).
    ProRes422,
    /// ProRes 422 HQ (SMPTE RDD 36, 10-bit 4:2:2 intraframe mezzanine).
    ProRes422Hq,
    /// ProRes 4444 (SMPTE RDD 36, 10-bit 4:4:4 intraframe mezzanine).
    ProRes4444,
    /// DNxHR LB (SMPTE ST 2019, 8-bit 4:2:2 intraframe mezzanine).
    DnxhrLb,
    /// DNxHR SQ (SMPTE ST 2019, 8-bit 4:2:2 intraframe mezzanine).
    DnxhrSq,
    /// DNxHR HQ (SMPTE ST 2019, 8-bit 4:2:2 intraframe mezzanine).
    DnxhrHq,
    /// DNxHR HQX (SMPTE ST 2019, 10-bit 4:2:2 intraframe mezzanine).
    DnxhrHqx,
    /// FFV1 lossless intraframe archival mezzanine.
    Ffv1,
}

impl VideoCodec {
    /// The name the codec is known by in a record and in a report.
    pub const fn label(self) -> &'static str {
        match self {
            VideoCodec::H264 => "H.264",
            VideoCodec::Hevc => "HEVC",
            VideoCodec::Av1 => "AV1",
            VideoCodec::ProRes422Proxy => "ProRes 422 Proxy",
            VideoCodec::ProRes422Lt => "ProRes 422 LT",
            VideoCodec::ProRes422 => "ProRes 422",
            VideoCodec::ProRes422Hq => "ProRes 422 HQ",
            VideoCodec::ProRes4444 => "ProRes 4444",
            VideoCodec::DnxhrLb => "DNxHR LB",
            VideoCodec::DnxhrSq => "DNxHR SQ",
            VideoCodec::DnxhrHq => "DNxHR HQ",
            VideoCodec::DnxhrHqx => "DNxHR HQX",
            VideoCodec::Ffv1 => "FFV1",
        }
    }

    /// The name the codec's sample entry carries in a movie file.
    pub const fn sample_entry(self) -> &'static str {
        match self {
            VideoCodec::H264 => "avc1",
            VideoCodec::Hevc => "hvc1",
            VideoCodec::Av1 => "av01",
            VideoCodec::ProRes422Proxy => "apco",
            VideoCodec::ProRes422Lt => "apcs",
            VideoCodec::ProRes422 => "apcn",
            VideoCodec::ProRes422Hq => "apch",
            VideoCodec::ProRes4444 => "ap4h",
            VideoCodec::DnxhrLb
            | VideoCodec::DnxhrSq
            | VideoCodec::DnxhrHq
            | VideoCodec::DnxhrHqx => "AVdh",
            VideoCodec::Ffv1 => "FFV1",
        }
    }

    /// Whether this codec is an edit-ready all-intraframe mezzanine codec.
    pub const fn is_mezzanine(self) -> bool {
        matches!(
            self,
            VideoCodec::ProRes422Proxy
                | VideoCodec::ProRes422Lt
                | VideoCodec::ProRes422
                | VideoCodec::ProRes422Hq
                | VideoCodec::ProRes4444
                | VideoCodec::DnxhrLb
                | VideoCodec::DnxhrSq
                | VideoCodec::DnxhrHq
                | VideoCodec::DnxhrHqx
                | VideoCodec::Ffv1
        )
    }

    /// The depth the codec is used at when nothing deeper is asked for.
    pub const fn default_bit_depth(self) -> u32 {
        match self {
            VideoCodec::H264 | VideoCodec::DnxhrLb | VideoCodec::DnxhrSq | VideoCodec::DnxhrHq => 8,
            VideoCodec::Hevc
            | VideoCodec::Av1
            | VideoCodec::ProRes422Proxy
            | VideoCodec::ProRes422Lt
            | VideoCodec::ProRes422
            | VideoCodec::ProRes422Hq
            | VideoCodec::ProRes4444
            | VideoCodec::DnxhrHqx
            | VideoCodec::Ffv1 => 10,
        }
    }
}

/// The picture format an encoder is fed.
///
/// The two formats are the same four two zero colour layout at two depths:
/// eight bit samples held one to a byte, and ten bit samples held one to a
/// sixteen bit word with the value in the top of the word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// Eight bit samples, four two zero.
    Nv12,
    /// Ten bit samples, four two zero, each sample in a sixteen bit word.
    P010,
}

impl PixelFormat {
    /// The number of bits one sample of each colour plane carries.
    pub const fn bits_per_sample(self) -> u32 {
        match self {
            PixelFormat::Nv12 => 8,
            PixelFormat::P010 => 10,
        }
    }

    /// The name the format is known by in a record and in a report.
    pub const fn label(self) -> &'static str {
        match self {
            PixelFormat::Nv12 => "NV12",
            PixelFormat::P010 => "P010",
        }
    }

    /// The format that carries the given number of bits.
    pub const fn for_bit_depth(bits: u32) -> PixelFormat {
        match bits {
            0..=8 => PixelFormat::Nv12,
            _ => PixelFormat::P010,
        }
    }
}

/// The number of bytes one picture of the given size takes in the eight bit
/// four two zero layout.
///
/// The luma plane holds one sample for every pixel and the chroma planes hold
/// one sample for every two pixels in each direction, so the picture takes
/// one and a half bytes for every pixel.
pub const fn nv12_bytes(width: u32, height: u32) -> usize {
    let pixels = width as usize * height as usize;
    pixels + pixels / 2
}

/// The number of sixteen bit words one picture of the given size takes in the
/// ten bit four two zero layout.
///
/// The layout holds the same number of samples as the eight bit layout, so
/// the picture takes the same number of words.
pub const fn p010_words(width: u32, height: u32) -> usize {
    nv12_bytes(width, height)
}

/// Widen an eight bit sample to the ten bit value that holds it exactly.
///
/// The sample is moved up by two bits, so the value the eight bit sample
/// stands for is kept whole and the picture is not rounded on the way.
pub const fn widen_to_ten_bits(sample: u8) -> u16 {
    (sample as u16) << 2
}

/// Narrow a ten bit sample back to the eight bit value that holds it exactly.
///
/// This is the inverse of [`widen_to_ten_bits`] for every sample that came
/// from an eight bit picture, so a widened picture narrows back to the
/// picture it was made from.
pub const fn narrow_to_eight_bits(sample: u16) -> u8 {
    (sample >> 2) as u8
}

/// Put a ten bit sample into the sixteen bit word the format stores it in.
///
/// The value sits in the top ten bits of the word and the six bits below it
/// are clear, which is the layout the format publishes.
pub const fn pack_ten_bits(sample: u16) -> u16 {
    (sample & 0x03ff) << 6
}

/// Take the ten bit sample out of the sixteen bit word the format stores it
/// in.
pub const fn unpack_ten_bits(word: u16) -> u16 {
    (word >> 6) & 0x03ff
}

/// Widen an eight bit picture into the ten bit words that carry it.
///
/// Every sample keeps its exact value, so the picture that comes back out of
/// the words is the picture that went in. The result is `None` when the
/// picture handed over is too short to hold the picture that was asked for.
pub fn widen_picture(nv12: &[u8], width: u32, height: u32) -> Option<Vec<u16>> {
    let count = nv12_bytes(width, height);
    if nv12.len() < count {
        return None;
    }
    Some(
        nv12[..count]
            .iter()
            .map(|&sample| pack_ten_bits(widen_to_ten_bits(sample)))
            .collect(),
    )
}

/// Narrow a ten bit picture back into the eight bit bytes that carry it.
///
/// The narrowing keeps the value the eight bit picture was made from, so a
/// picture that was widened and narrowed again is the picture it started as.
/// The result is `None` when the words handed over are too few to hold the
/// picture that was asked for.
pub fn narrow_picture(p010: &[u16], width: u32, height: u32) -> Option<Vec<u8>> {
    let count = p010_words(width, height);
    if p010.len() < count {
        return None;
    }
    Some(
        p010[..count]
            .iter()
            .map(|&word| narrow_to_eight_bits(unpack_ten_bits(word)))
            .collect(),
    )
}

/// What one codec does on the machine.
///
/// The entry describes what was measured on the machine, not what the codec
/// could do in general: the depth the codec was driven at, the rate control
/// modes it was driven with, and how far it looked ahead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecSupport {
    /// The codec the entry is about.
    pub codec: VideoCodec,
    /// The deepest the codec was driven at on the machine.
    pub max_bit_depth: u32,
    /// The rate control modes the codec was driven with.
    pub rate_control_modes: &'static [RateControlMode],
    /// How far the encoder looked ahead before it spent the rate.
    pub max_lookahead_frames: u32,
    /// Whether a hardware encoder did the work.
    pub hardware: bool,
}

impl CodecSupport {
    /// The support every machine has for the baseline codec.
    ///
    /// The baseline codec at eight bits is the one path that is always there,
    /// so the fallback always has somewhere to land.
    pub const fn baseline() -> Self {
        Self {
            codec: VideoCodec::H264,
            max_bit_depth: 8,
            rate_control_modes: &[
                RateControlMode::ConstantBitrate,
                RateControlMode::VariableBitrate,
                RateControlMode::ConstantQuality,
            ],
            max_lookahead_frames: 0,
            hardware: false,
        }
    }
}

/// What the caller asks the codec to produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecProfile {
    /// The codec that was asked for.
    pub codec: VideoCodec,
    /// The number of bits one sample of each colour plane was asked for.
    pub bit_depth: u32,
    /// The rate control mode that was asked for.
    pub rate_control: RateControlMode,
    /// How far the encoder was asked to look ahead.
    pub lookahead_frames: u32,
    /// Whether a hardware encoder was asked for.
    pub hardware: bool,
}

/// The most changes one codec negotiation can record.
///
/// The negotiation changes the codec, the depth, the rate control mode, the
/// lookahead, the path the picture is carried by and whether a hardware
/// encoder took the picture, so six changes are the most one negotiation can
/// make. A writer that will not take the negotiated profile records one
/// more, so the list has room for that as well.
pub const MAX_ADJUSTMENTS: usize = 7;

/// One change the codec negotiation had to make.
///
/// Every change the negotiation makes is recorded, so a picture that was not
/// produced the way it was asked for is never passed off as if it had been.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecAdjustment {
    /// The codec that was asked for is not on the machine.
    Codec {
        /// The codec that was asked for.
        asked: VideoCodec,
        /// The codec that will be used instead.
        allowed: VideoCodec,
    },
    /// The depth that was asked for is deeper than the codec goes.
    BitDepth {
        /// The depth that was asked for.
        asked: u32,
        /// The depth that will be used instead.
        allowed: u32,
    },
    /// The rate control mode is not offered by the codec.
    RateControl {
        /// The mode that was asked for.
        asked: RateControlMode,
        /// The mode that will be used instead.
        allowed: RateControlMode,
    },
    /// The encoder cannot look ahead as far as was asked.
    Lookahead {
        /// The depth that was asked for.
        asked: u32,
        /// The depth that will be used instead.
        allowed: u32,
    },
    /// The path that carries the picture cannot take what was asked for.
    ///
    /// The machine may well hold the codec that was asked for, but the path
    /// the picture travels on takes another one, and the picture is carried
    /// by that path.
    CarryPath {
        /// The codec that was asked for.
        asked: VideoCodec,
        /// The codec the path carries.
        allowed: VideoCodec,
        /// The depth that was asked for.
        asked_depth: u32,
        /// The depth the path carries.
        allowed_depth: u32,
    },
    /// The work is done in process rather than by a hardware encoder.
    SoftwarePath,
}

impl CodecAdjustment {
    /// The change in one line, for the receipt the record keeps.
    pub fn describe(&self) -> String {
        match self {
            CodecAdjustment::Codec { asked, allowed } => {
                format!(
                    "{} is not on the machine, {} is used",
                    asked.label(),
                    allowed.label()
                )
            }
            CodecAdjustment::BitDepth { asked, allowed } => {
                format!("{} bit was asked for, {} bit is used", asked, allowed)
            }
            CodecAdjustment::RateControl { asked, allowed } => format!(
                "{} rate control was asked for, {} is used",
                mode_label(*asked),
                mode_label(*allowed)
            ),
            CodecAdjustment::Lookahead { asked, allowed } => {
                format!(
                    "the encoder looks ahead {} pictures, not the {} that were asked for",
                    allowed, asked
                )
            }
            CodecAdjustment::CarryPath {
                asked,
                allowed,
                asked_depth,
                allowed_depth,
            } => format!(
                "the path that carries the picture takes {} at {} bit, not {} at {} bit",
                allowed.label(),
                allowed_depth,
                asked.label(),
                asked_depth
            ),
            CodecAdjustment::SoftwarePath => "no hardware encoder took the picture".to_string(),
        }
    }
}

/// The name a rate control mode is known by in a record and in a report.
pub const fn mode_label(mode: RateControlMode) -> &'static str {
    match mode {
        RateControlMode::ConstantBitrate => "constant bitrate",
        RateControlMode::VariableBitrate => "variable bitrate",
        RateControlMode::VariableBitrateTwoPass => "variable bitrate 2-pass",
        RateControlMode::ConstantRateFactor => "constant rate factor",
        RateControlMode::ConstantQuality => "constant quality",
        RateControlMode::ConstantQuantizer => "constant quantizer",
    }
}

/// The codec and the picture format the encoder will produce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NegotiatedCodec {
    /// The codec the picture will be coded with.
    pub codec: VideoCodec,
    /// The format the picture will be fed to the encoder in.
    pub pixel_format: PixelFormat,
    /// The number of bits one sample of each colour plane will carry.
    pub bit_depth: u32,
    /// Whether a hardware encoder will do the work.
    pub hardware: bool,
    /// How the encoder will hold the rate.
    pub rate_control: RateControlMode,
    /// How far the encoder will look ahead.
    pub lookahead_frames: u32,
    /// Every change the negotiation had to make.
    pub adjustments: Vec<CodecAdjustment>,
}

/// Work out which codec and picture format the machine's encoder will use.
///
/// The request is matched against what was measured on the machine, and the
/// machine's entries are given in the order the caller prefers them. A codec
/// that is not there is replaced by the one that is: the first entry that
/// matches the kind of encoder that was asked for. A depth the codec does
/// not reach is lowered to the depth it does, a rate control mode the codec
/// does not offer is replaced by one it does, and a lookahead deeper than
/// the encoder takes is shortened to the depth it takes. Every one of those
/// changes is recorded, so nothing is quietly given up.
pub fn negotiate_codec(request: &CodecProfile, support: &[CodecSupport]) -> NegotiatedCodec {
    let mut adjustments = Vec::new();
    let mut chosen = support.iter().find(|entry| entry.codec == request.codec);

    if chosen.is_none() {
        let fallback = support
            .iter()
            .find(|entry| entry.hardware == request.hardware)
            .or_else(|| support.first());
        let allowed = fallback
            .map(|entry| entry.codec)
            .unwrap_or(VideoCodec::H264);
        adjustments.push(CodecAdjustment::Codec {
            asked: request.codec,
            allowed,
        });
        chosen = support.iter().find(|entry| entry.codec == allowed);
    }

    let entry = match chosen {
        Some(entry) => *entry,
        None => {
            return NegotiatedCodec {
                codec: VideoCodec::H264,
                pixel_format: PixelFormat::Nv12,
                bit_depth: 8,
                hardware: false,
                rate_control: request.rate_control,
                lookahead_frames: 0,
                adjustments: {
                    adjustments.push(CodecAdjustment::SoftwarePath);
                    adjustments
                },
            };
        }
    };

    if request.hardware && !entry.hardware {
        adjustments.push(CodecAdjustment::SoftwarePath);
    }

    let bit_depth = request.bit_depth.min(entry.max_bit_depth);
    if bit_depth != request.bit_depth {
        adjustments.push(CodecAdjustment::BitDepth {
            asked: request.bit_depth,
            allowed: bit_depth,
        });
    }

    let rate_control = if entry.rate_control_modes.is_empty()
        || entry.rate_control_modes.contains(&request.rate_control)
    {
        request.rate_control
    } else {
        let allowed = entry.rate_control_modes[0];
        adjustments.push(CodecAdjustment::RateControl {
            asked: request.rate_control,
            allowed,
        });
        allowed
    };

    let lookahead_frames = request.lookahead_frames.min(entry.max_lookahead_frames);
    if lookahead_frames != request.lookahead_frames {
        adjustments.push(CodecAdjustment::Lookahead {
            asked: request.lookahead_frames,
            allowed: lookahead_frames,
        });
    }

    NegotiatedCodec {
        codec: entry.codec,
        pixel_format: PixelFormat::for_bit_depth(bit_depth),
        bit_depth,
        hardware: entry.hardware,
        rate_control,
        lookahead_frames,
        adjustments,
    }
}

/// The rate settings an encoder is configured with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateControlSettings {
    /// How the encoder holds the target rate.
    pub mode: RateControlMode,
    /// The rate the encoder aims at, in kilobits a second.
    pub target_bitrate_kbps: u32,
    /// The highest rate the encoder may reach, in kilobits a second.
    pub max_bitrate_kbps: u32,
    /// The lowest rate the encoder may fall to, in kilobits a second.
    pub min_bitrate_kbps: u32,
    /// The quantizer or CRF target the encoder starts from.
    pub quantizer: u8,
    /// How many pictures the encoder looks at before it spends the rate.
    pub lookahead_frames: u32,
    /// Number of encoding passes (1 for CBR/1-pass VBR/CQP; 2 for 2-pass VBR/CRF).
    pub passes: u8,
    /// Whether the encoder makes two passes over the picture.
    pub two_pass: bool,
    /// Explicit VBR pass selection (`OnePass` vs `TwoPass`).
    pub vbr_pass_mode: VbrPassMode,
}

impl RateControlSettings {
    /// The settings a negotiated profile and codec work with.
    ///
    /// A quality target is met in two passes, because the encoder has to see
    /// the whole picture before it can work out what the picture costs. A
    /// rate target defaults to one pass unless explicit 2-pass VBR is selected.
    pub fn for_profile(profile: &NegotiatedProfile, codec: &NegotiatedCodec) -> Self {
        Self::for_rate(&profile.rate, codec)
    }

    /// The settings a rate and a negotiated codec work with.
    pub fn for_rate(rate: &RateProfile, codec: &NegotiatedCodec) -> Self {
        let default_passes = if matches!(
            codec.rate_control,
            RateControlMode::ConstantQuality | RateControlMode::VariableBitrateTwoPass
        ) {
            2
        } else {
            1
        };
        Self::for_rate_with_passes(rate, codec, default_passes)
    }

    /// The settings a rate, negotiated codec, and explicit VBR pass count (`1` or `2`) work with.
    pub fn for_rate_with_passes(
        rate: &RateProfile,
        codec: &NegotiatedCodec,
        vbr_passes: u8,
    ) -> Self {
        let passes = match codec.rate_control {
            RateControlMode::VariableBitrate => vbr_passes.clamp(1, 2),
            RateControlMode::VariableBitrateTwoPass => 2,
            RateControlMode::ConstantQuality => vbr_passes.clamp(1, 2),
            RateControlMode::ConstantRateFactor
            | RateControlMode::ConstantBitrate
            | RateControlMode::ConstantQuantizer => 1,
        };
        let two_pass = passes >= 2;
        Self {
            mode: codec.rate_control,
            target_bitrate_kbps: rate.target_bitrate_kbps,
            max_bitrate_kbps: rate.max_bitrate_kbps.max(rate.target_bitrate_kbps),
            min_bitrate_kbps: rate.target_bitrate_kbps / 2,
            quantizer: rate.max_quantizer,
            lookahead_frames: codec.lookahead_frames,
            passes,
            two_pass,
            vbr_pass_mode: if two_pass {
                VbrPassMode::TwoPass
            } else {
                VbrPassMode::OnePass
            },
        }
    }

    /// Explicit NLE-ingest VBR 1-pass or 2-pass settings with target and
    /// maximum bitrate ceilings.
    pub fn vbr(target_bitrate_kbps: u32, max_bitrate_kbps: u32, pass_mode: VbrPassMode) -> Self {
        let target = target_bitrate_kbps.max(1);
        let max_br = max_bitrate_kbps.max(target);
        let two_pass = pass_mode == VbrPassMode::TwoPass;
        Self {
            mode: RateControlMode::VariableBitrate,
            target_bitrate_kbps: target,
            max_bitrate_kbps: max_br,
            min_bitrate_kbps: target / 2,
            quantizer: 20,
            lookahead_frames: if two_pass { 32 } else { 4 },
            passes: if two_pass { 2 } else { 1 },
            two_pass,
            vbr_pass_mode: pass_mode,
        }
    }

    /// Explicit CBR settings.
    pub fn cbr(bitrate_kbps: u32) -> Self {
        let br = bitrate_kbps.max(1);
        Self {
            mode: RateControlMode::ConstantBitrate,
            target_bitrate_kbps: br,
            max_bitrate_kbps: br,
            min_bitrate_kbps: br,
            quantizer: 22,
            lookahead_frames: 0,
            passes: 1,
            two_pass: false,
            vbr_pass_mode: VbrPassMode::OnePass,
        }
    }

    /// Explicit content-adaptive CRF settings with optional VBV peak bitrate cap.
    pub fn crf(crf: u8, max_bitrate_kbps: Option<u32>) -> Self {
        let cap = max_bitrate_kbps.unwrap_or(0);
        Self {
            mode: RateControlMode::ConstantRateFactor,
            target_bitrate_kbps: cap,
            max_bitrate_kbps: cap,
            min_bitrate_kbps: 0,
            quantizer: crf.min(51),
            lookahead_frames: 4,
            passes: 1,
            two_pass: false,
            vbr_pass_mode: VbrPassMode::OnePass,
        }
    }

    /// Explicit Constant Quantizer (CQP) settings.
    pub fn cqp(qp: u8) -> Self {
        Self {
            mode: RateControlMode::ConstantQuantizer,
            target_bitrate_kbps: 0,
            max_bitrate_kbps: 0,
            min_bitrate_kbps: 0,
            quantizer: qp.min(51),
            lookahead_frames: 0,
            passes: 1,
            two_pass: false,
            vbr_pass_mode: VbrPassMode::OnePass,
        }
    }

    /// Apply these rate control settings directly onto an owned H.264 encoder
    /// configuration (`H264EncoderConfig`), wiring VBR 1-pass/2-pass, target &
    /// max bitrate, CBR, CRF, and CQP cleanly into the actual encoder.
    pub fn apply_to_h264(&self, cfg: &mut crate::media_pipeline::h264::H264EncoderConfig) {
        use crate::media_pipeline::h264::RateControlMode as H264Rc;
        if self.target_bitrate_kbps > 0 {
            cfg.bitrate_kbps = self.target_bitrate_kbps;
        }
        cfg.max_bitrate_kbps = (self.max_bitrate_kbps > 0).then_some(self.max_bitrate_kbps);
        cfg.vbr_two_pass = self.two_pass
            || self.passes >= 2
            || self.vbr_pass_mode == VbrPassMode::TwoPass
            || self.mode == RateControlMode::VariableBitrateTwoPass;
        cfg.rate_control = match self.mode {
            RateControlMode::ConstantBitrate => H264Rc::Cbr,
            RateControlMode::VariableBitrate => {
                if cfg.vbr_two_pass {
                    H264Rc::Vbr2Pass
                } else {
                    H264Rc::Vbr
                }
            }
            RateControlMode::VariableBitrateTwoPass => H264Rc::Vbr2Pass,
            RateControlMode::ConstantQuality | RateControlMode::ConstantRateFactor => H264Rc::Crf {
                crf: self.quantizer.min(51),
            },
            RateControlMode::ConstantQuantizer => H264Rc::Cqp {
                qp: self.quantizer.min(51),
            },
        };
    }

    /// Configure explicit VBR 2-pass (`quarter_res` or `full_res`) or 1-pass (`single`)
    /// from the studio `output.multipass` setting.
    pub fn for_vbr_multipass(rate: &RateProfile, codec: &NegotiatedCodec, multipass: &str) -> Self {
        let two_pass = matches!(
            multipass.trim().to_ascii_lowercase().as_str(),
            "quarter_res" | "full_res" | "two_pass" | "2pass"
        );
        Self::for_rate_with_passes(rate, codec, if two_pass { 2 } else { 1 })
    }

    /// Export `(target_bitrate_kbps, max_bitrate_kbps, quantizer, two_pass)`
    /// for direct consumption by `ContainerEncodeOptions::apply_rate_control_tuning`.
    pub const fn container_tuning_params(&self) -> (u32, u32, u8, bool) {
        (
            self.target_bitrate_kbps,
            self.max_bitrate_kbps,
            self.quantizer,
            self.two_pass,
        )
    }
}

/// What an encode produced, kept beside the record of the job.
///
/// The receipt names the codec and the picture format that were really used,
/// so a record never claims a picture was made in a way it was not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeReceipt {
    /// The family the encoder belonged to.
    pub platform: EncoderPlatform,
    /// The codec the picture was coded with.
    pub codec: VideoCodec,
    /// The format the picture was fed to the encoder in.
    pub pixel_format: PixelFormat,
    /// The number of bits one sample of each colour plane carried.
    pub bit_depth: u32,
    /// Whether a hardware encoder did the work.
    pub hardware: bool,
    /// The rate the encoder was given, in kilobits a second.
    pub bitrate_kbps: u32,
    /// How the encoder held the rate.
    pub rate_control: RateControlMode,
    /// How far the encoder looked ahead.
    pub lookahead_frames: u32,
    /// Every change the negotiation had to make.
    pub adjustments: Vec<CodecAdjustment>,
}

impl EncodeReceipt {
    /// The receipt in one line, naming the codec and the format that were used.
    pub fn summary(&self) -> String {
        let mut text = format!(
            "{} / {} ({} bit) at {} kbps, {} rate control",
            self.codec.label(),
            self.pixel_format.label(),
            self.bit_depth,
            self.bitrate_kbps,
            mode_label(self.rate_control),
        );
        if self.lookahead_frames > 0 {
            text.push_str(&format!(", {} picture lookahead", self.lookahead_frames));
        }
        text.push_str(if self.hardware {
            ", hardware encoder"
        } else {
            ", software encoder"
        });
        text.push_str(&format!(", {}", self.platform.label()));
        text
    }

    /// The changes the negotiation made, one per line.
    ///
    /// The list is empty when the picture was produced the way it was asked
    /// for.
    pub fn changes(&self) -> Vec<String> {
        self.adjustments
            .iter()
            .map(|change| change.describe())
            .collect()
    }
}

/// What the caller asks the platform's encoder to do.
#[derive(Debug, Clone)]
pub struct TuningRequest {
    /// The picture the encoder will work with.
    pub format: PictureFormat,
    /// The quality step the user picked.
    pub step: RateStep,
    /// The group of pictures the caller wants, if it has one.
    pub gop: Option<GopProfile>,
    /// The colour description the caller wants, if it has one.
    pub colour: Option<ColorProfile>,
}

/// One change the negotiation had to make.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Adjustment {
    /// The picture is wider than the encoder takes.
    PictureTooWide {
        /// The width that was asked for.
        asked: u32,
        /// The width the encoder takes.
        allowed: u32,
    },
    /// The picture is taller than the encoder takes.
    PictureTooTall {
        /// The height that was asked for.
        asked: u32,
        /// The height the encoder takes.
        allowed: u32,
    },
    /// The picture rate is faster than the encoder takes.
    PictureRateTooFast {
        /// The rate that was asked for.
        asked: u32,
        /// The rate the encoder takes.
        allowed: u32,
    },
    /// The family does not offer the rate control mode that was asked for.
    RateControlMode {
        /// The mode that was asked for.
        asked: RateControlMode,
        /// The mode the encoder will use.
        allowed: RateControlMode,
    },
    /// The group held more bi-directional pictures than the family accepts.
    BFrames {
        /// The number that was asked for.
        asked: u8,
        /// The number the encoder accepts.
        allowed: u8,
    },
    /// The group held more reference pictures than the family accepts.
    ReferenceFrames {
        /// The number that was asked for.
        asked: u8,
        /// The number the encoder accepts.
        allowed: u8,
    },
    /// The key picture interval was dropped because the family does not take
    /// one.
    KeyframeInterval {
        /// The interval that was asked for.
        asked: u32,
    },
    /// The colour range was narrowed to the limited range.
    ColourRange,
    /// The family does not carry a colour description.
    ColourDescription,
    /// The quantizer range was narrowed to the family's range.
    QuantizerRange {
        /// The lowest and highest quantizer that were asked for.
        asked: (u8, u8),
        /// The lowest and highest quantizer the encoder accepts.
        allowed: (u8, u8),
    },
}

/// What the platform's encoder was asked to do and what it will do.
#[derive(Debug, Clone)]
pub struct NegotiatedProfile {
    /// The family the profile belongs to.
    pub platform: EncoderPlatform,
    /// Whether the encoder can take the picture at all.
    pub accepted: bool,
    /// The rate settings.
    pub rate: RateProfile,
    /// The group of pictures.
    pub gop: GopProfile,
    /// The colour description, when the family carries one.
    pub colour: Option<ColorProfile>,
    /// Every change the negotiation had to make.
    pub adjustments: Vec<Adjustment>,
}

/// Work out what the platform's encoder can do with a request.
///
/// The result is the profile the encoder should run with, together with every
/// change the negotiation had to make. A picture the family cannot take is
/// reported as not accepted, and the caller falls back to the software path.
pub fn negotiate(
    platform: EncoderPlatform,
    request: &TuningRequest,
    capabilities: &HardwareCapabilities,
) -> NegotiatedProfile {
    let format = request.format;
    let mut adjustments = Vec::new();

    if format.width > capabilities.max_width {
        adjustments.push(Adjustment::PictureTooWide {
            asked: format.width,
            allowed: capabilities.max_width,
        });
    }
    if format.height > capabilities.max_height {
        adjustments.push(Adjustment::PictureTooTall {
            asked: format.height,
            allowed: capabilities.max_height,
        });
    }
    if format.rate() > capabilities.max_frames_per_second {
        adjustments.push(Adjustment::PictureRateTooFast {
            asked: format.rate(),
            allowed: capabilities.max_frames_per_second,
        });
    }
    let accepted = format.is_encodable()
        && format.width <= capabilities.max_width
        && format.height <= capabilities.max_height
        && format.rate() <= capabilities.max_frames_per_second;

    let mode = choose_mode(capabilities, &mut adjustments);
    let mut rate = RateProfile::for_step(request.step, format, mode);

    let mut gop = request
        .gop
        .unwrap_or_else(|| GopProfile::for_format(format));
    if gop.max_b_frames > capabilities.max_b_frames {
        adjustments.push(Adjustment::BFrames {
            asked: gop.max_b_frames,
            allowed: capabilities.max_b_frames,
        });
        gop.max_b_frames = capabilities.max_b_frames;
    }
    if gop.reference_frames > capabilities.max_reference_frames {
        adjustments.push(Adjustment::ReferenceFrames {
            asked: gop.reference_frames,
            allowed: capabilities.max_reference_frames,
        });
        gop.reference_frames = capabilities.max_reference_frames;
    }
    if gop.max_b_frames == 0 && gop.reference_frames > 1 {
        gop.reference_frames = 1;
    }
    if !capabilities.accepts_keyframe_interval && gop.keyframe_interval_frames > 0 {
        adjustments.push(Adjustment::KeyframeInterval {
            asked: gop.keyframe_interval_frames,
        });
        gop.keyframe_interval_frames = 0;
    }

    let mut colour = request
        .colour
        .unwrap_or_else(|| ColorProfile::for_format(format));
    if colour.range == ColorRange::Full && !capabilities.accepts_full_range {
        adjustments.push(Adjustment::ColourRange);
        colour.range = ColorRange::Limited;
    }
    let colour = if capabilities.accepts_colour_description {
        Some(colour)
    } else {
        adjustments.push(Adjustment::ColourDescription);
        None
    };

    let lowest = rate.min_quantizer.max(capabilities.min_quantizer);
    let highest = rate.max_quantizer.min(capabilities.max_quantizer);
    if lowest != rate.min_quantizer || highest != rate.max_quantizer {
        adjustments.push(Adjustment::QuantizerRange {
            asked: (rate.min_quantizer, rate.max_quantizer),
            allowed: (lowest, highest),
        });
        rate.min_quantizer = lowest;
        rate.max_quantizer = highest;
    }

    NegotiatedProfile {
        platform,
        accepted,
        rate,
        gop,
        colour,
        adjustments,
    }
}

/// The rate control mode the family will run with.
fn choose_mode(
    capabilities: &HardwareCapabilities,
    adjustments: &mut Vec<Adjustment>,
) -> RateControlMode {
    let wanted = RateControlMode::VariableBitrate;
    if capabilities.rate_control_modes.contains(&wanted) {
        return wanted;
    }
    let fallback = capabilities
        .rate_control_modes
        .first()
        .copied()
        .unwrap_or(RateControlMode::ConstantBitrate);
    adjustments.push(Adjustment::RateControlMode {
        asked: wanted,
        allowed: fallback,
    });
    fallback
}

/// What the caller wants the product to encode.
pub struct PlanRequest<'a> {
    /// The encoder family the platform uses.
    pub platform: EncoderPlatform,
    /// The picture the encoder will work with.
    pub format: PictureFormat,
    /// The quality step the user picked.
    pub step: RateStep,
    /// Whether the user asked for the hardware encoder.
    pub hardware_preferred: bool,
    /// The rate the product's own preset asks for.
    pub software_bitrate_kbps: u32,
    /// What the encoder family can do.
    pub capabilities: &'a HardwareCapabilities,
}

/// One encoder to try.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeAttempt {
    /// Whether the attempt uses the platform's hardware encoder.
    pub hardware: bool,
    /// The rate the attempt is given, in kilobits a second.
    pub bitrate_kbps: u32,
}

/// The encoders to try, in order, and the rate each one is given.
#[derive(Debug, Clone)]
pub struct EncodePlan {
    attempts: Vec<EncodeAttempt>,
    profile: NegotiatedProfile,
}

impl EncodePlan {
    /// The attempts to make, in order.
    pub fn attempts(&self) -> &[EncodeAttempt] {
        &self.attempts
    }

    /// The rate the disk reservation must cover.
    pub fn reservation_bitrate_kbps(&self) -> u32 {
        self.attempts
            .iter()
            .map(|attempt| attempt.bitrate_kbps)
            .max()
            .unwrap_or(0)
    }

    /// The rate a kind of attempt is given.
    ///
    /// A kind that the plan does not hold falls back to the plan's first
    /// attempt, so a caller that asks for the hardware encoder on a machine
    /// without one still gets a rate to work with.
    pub fn bitrate_for(&self, hardware: bool) -> u32 {
        self.attempts
            .iter()
            .find(|attempt| attempt.hardware == hardware)
            .or_else(|| self.attempts.first())
            .map(|attempt| attempt.bitrate_kbps)
            .unwrap_or(0)
    }

    /// What the platform's encoder was asked to do and what it will do.
    pub fn profile(&self) -> &NegotiatedProfile {
        &self.profile
    }
}

/// Work out which encoders to try and what rate each one is given.
///
/// The hardware encoder is tried first when the user asked for it, the
/// platform drives one, and the family can take the picture. The software
/// encoder is always tried afterwards and is the only attempt when the
/// hardware path is not wanted or not possible. The hardware path never
/// spends less than the software path, so the file the user asked for is
/// never smaller than the one the software encoder would have written.
pub fn plan(request: PlanRequest) -> EncodePlan {
    let profile = negotiate(
        request.platform,
        &TuningRequest {
            format: request.format,
            step: request.step,
            gop: None,
            colour: None,
        },
        request.capabilities,
    );
    let mut attempts = Vec::new();
    if request.hardware_preferred
        && request.platform.product_uses_hardware_encoder()
        && profile.accepted
    {
        attempts.push(EncodeAttempt {
            hardware: true,
            bitrate_kbps: profile
                .rate
                .target_bitrate_kbps
                .max(request.software_bitrate_kbps),
        });
    }
    attempts.push(EncodeAttempt {
        hardware: false,
        bitrate_kbps: request.software_bitrate_kbps,
    });
    EncodePlan { attempts, profile }
}

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// The module result alias.
pub type R<T> = Result<T, String>;

/// What the user asked the encoder negotiation to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NegotiationAction {
    /// Work out the encoder the machine drives for the delivery settings.
    Plan,
    /// Work it out again, because the encoder telemetry widget asked for it.
    Renegotiate,
}

impl NegotiationAction {
    /// The action's name, as the widget command spells it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Renegotiate => "renegotiate",
        }
    }
}

/// The delivery settings one encoder negotiation works from.
#[derive(Debug, Clone, Copy)]
pub struct TuningInput {
    /// What the user asked the negotiation to do.
    pub action: NegotiationAction,
    /// The codec the product asks for first.
    pub codec: VideoCodec,
    /// Whether the hardware encoder is preferred.
    pub hardware: bool,
    /// The quality step the user picked.
    pub step: RateStep,
    /// The picture the delivery encodes.
    pub format: PictureFormat,
    /// The rate the software encoder is given when the hardware path is
    /// refused.
    pub software_bitrate_kbps: u32,
    /// Optional explicit rate-control mode (`cbr`, `vbr`, `vbr_1pass`, `vbr_2pass`, `crf`, `cqp`).
    pub rate_control: Option<RateControlMode>,
    /// Requested VBR pass count (`1` or `2`).
    pub vbr_passes: u8,
    /// Optional explicit peak bitrate ceiling in kilobits per second.
    pub max_bitrate_kbps: Option<u32>,
}

/// The saved delivery settings the negotiation seeds from.
///
/// The caller reads them from the saved settings; the module stays plain and
/// names no store of its own.
#[derive(Debug, Clone, Copy)]
pub struct SavedDelivery {
    /// The saved output height in pixels; zero means the source height.
    pub output_height: u32,
    /// The saved video bitrate in kilobits a second.
    pub bitrate_kbps: u32,
}

/// The negotiated encoder: the plan, the codec the machine codes with, and
/// every change the codec negotiation had to make.
pub struct NegotiatedTuning {
    /// The settings the negotiation worked from.
    pub input: TuningInput,
    /// The encoders the plan holds, in the order they are tried.
    pub plan: EncodePlan,
    /// The codec and picture format the machine's encoder will use.
    pub codec: NegotiatedCodec,
}

const HW_ENCODER_TUNING_FIELDS: [&str; 11] = [
    "action",
    "codec",
    "hardware",
    "quality",
    "width",
    "height",
    "frame_rate",
    "bitrate_kbps",
    "rate_control",
    "vbr_passes",
    "max_bitrate_kbps",
];

fn tuning_text<'a>(
    map: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> R<Option<&'a str>> {
    match map.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(value)) => Ok(Some(value.as_str())),
        Some(_) => Err(format!("{key} must be a string")),
    }
}

fn tuning_bool(map: &serde_json::Map<String, serde_json::Value>, key: &str) -> R<Option<bool>> {
    match map.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("{key} must be a boolean")),
    }
}

fn tuning_positive_u32(
    map: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> R<Option<u32>> {
    match map.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(number)) => {
            let raw = number
                .as_u64()
                .ok_or_else(|| format!("{key} must be a positive integer"))?;
            if raw == 0 {
                return Err(format!("{key} must be at least 1"));
            }
            let val = u32::try_from(raw).map_err(|_| format!("{key} exceeds 32-bit range"))?;
            Ok(Some(val))
        }
        Some(_) => Err(format!("{key} must be a positive integer")),
    }
}

/// Read the delivery settings one encoder negotiation works from.
///
/// The saved output height and video bitrate seed the picture and the rate
/// when the input does not name them; every field can be named explicitly.
pub fn read_tuning_input(input: &serde_json::Value, saved: &SavedDelivery) -> R<TuningInput> {
    let map = input
        .as_object()
        .ok_or_else(|| "hw_encoder_tuning: expected a JSON object".to_string())?;
    let action = match tuning_text(map, "action")? {
        None | Some("plan") => NegotiationAction::Plan,
        Some("renegotiate") => NegotiationAction::Renegotiate,
        Some(other) => return Err(format!("Unknown action {other:?}")),
    };
    let codec = match tuning_text(map, "codec")? {
        None | Some("auto") => VideoCodec::Hevc,
        Some("h264") => VideoCodec::H264,
        Some("hevc") => VideoCodec::Hevc,
        Some("av1") => VideoCodec::Av1,
        Some(other) => return Err(format!("Unknown codec {other:?}")),
    };
    let hardware = tuning_bool(map, "hardware")?.unwrap_or(true);
    let step = match tuning_text(map, "quality")? {
        None | Some("normal") | Some("standard") => RateStep::Standard,
        Some("high") => RateStep::High,
        Some("maximum") => RateStep::Maximum,
        Some(other) => return Err(format!("Unknown quality step {other:?}")),
    };
    let height = match tuning_positive_u32(map, "height")? {
        Some(height) => height,
        None => {
            if saved.output_height > 0 {
                saved.output_height
            } else {
                1080
            }
        }
    };
    let width = match tuning_positive_u32(map, "width")? {
        Some(width) => width,
        None => ((u64::from(height) * 16 / 9).max(1)).min(u64::from(u32::MAX)) as u32,
    };
    let frame_rate = tuning_positive_u32(map, "frame_rate")?.unwrap_or(25);
    let software_bitrate_kbps =
        tuning_positive_u32(map, "bitrate_kbps")?.unwrap_or_else(|| saved.bitrate_kbps.max(1));
    let mut default_passes = 1u8;
    let rate_control = match tuning_text(map, "rate_control")? {
        None | Some("auto") => None,
        Some("cbr") => Some(RateControlMode::ConstantBitrate),
        Some("vbr") | Some("vbr_1pass") | Some("abr") => {
            default_passes = 1;
            Some(RateControlMode::VariableBitrate)
        }
        Some("vbr_2pass") => {
            default_passes = 2;
            Some(RateControlMode::VariableBitrate)
        }
        Some("crf") => {
            default_passes = 2;
            Some(RateControlMode::ConstantQuality)
        }
        Some("cqp") => {
            default_passes = 1;
            Some(RateControlMode::ConstantQuantizer)
        }
        Some(other) => return Err(format!("Unknown rate_control {other:?}")),
    };
    let vbr_passes = match tuning_positive_u32(map, "vbr_passes")? {
        None => default_passes,
        Some(1) => 1,
        Some(2) => 2,
        Some(other) => return Err(format!("vbr_passes must be 1 or 2, got {other}")),
    };
    let max_bitrate_kbps = tuning_positive_u32(map, "max_bitrate_kbps")?;
    Ok(TuningInput {
        action,
        codec,
        hardware,
        step,
        format: PictureFormat::new(width, height, frame_rate),
        software_bitrate_kbps,
        rate_control,
        vbr_passes,
        max_bitrate_kbps,
    })
}

/// Negotiate the encoder the machine drives for one set of delivery settings.
///
/// The plan works out which encoders are tried and what rate each is given;
/// the codec negotiation works out the codec and picture format the machine's
/// encoder will actually use, against the families the caller reports.
pub fn negotiate_tuning(input: &TuningInput, families: &[CodecSupport]) -> R<NegotiatedTuning> {
    let platform = EncoderPlatform::host();
    let capabilities = HardwareCapabilities::for_platform(platform);
    let mut plan = plan(PlanRequest {
        platform,
        format: input.format,
        step: input.step,
        hardware_preferred: input.hardware,
        software_bitrate_kbps: input.software_bitrate_kbps,
        capabilities: &capabilities,
    });
    if let Some(requested_mode) = input.rate_control {
        plan.profile.rate.mode = requested_mode;
    }
    if let Some(max_kbps) = input.max_bitrate_kbps {
        plan.profile.rate.max_bitrate_kbps = max_kbps.max(plan.profile.rate.target_bitrate_kbps);
    }
    let negotiated = negotiate_codec(
        &CodecProfile {
            codec: input.codec,
            bit_depth: input.codec.default_bit_depth(),
            rate_control: plan.profile().rate.mode,
            lookahead_frames: 0,
            hardware: input.hardware,
        },
        families,
    );
    Ok(NegotiatedTuning {
        input: *input,
        plan,
        codec: negotiated,
    })
}

/// The hardware encoder tuning operation: the CLI and the serve bridge drive
/// it to report the encoder the machine drives for the current delivery
/// settings.
///
/// The input names the delivery settings the negotiation works from; every
/// field is optional and the saved settings seed the ones that are omitted:
/// * `action` — "plan" (the default) or "renegotiate", the command the
///   encoder telemetry widget sends.
/// * `codec` — "auto" (the default; the high efficiency codec the product
///   asks for first), "h264", "hevc" or "av1".
/// * `hardware` — whether the hardware encoder is preferred; true by default.
/// * `quality` — "normal" (the default), "high" or "maximum".
/// * `width`, `height` — the picture size; the saved output height at
///   sixteen by nine when omitted.
/// * `frame_rate` — the picture rate; 25 by default.
/// * `bitrate_kbps` — the rate the software encoder is given; the saved
///   video bitrate when omitted.
///
/// The caller supplies the saved delivery settings and the encoder families
/// the machine reports, so the module names no store and no platform path of
/// its own.
pub fn operation(
    input: &serde_json::Value,
    saved: &SavedDelivery,
    families: &[CodecSupport],
) -> R<serde_json::Value> {
    let map = input
        .as_object()
        .ok_or_else(|| "hw_encoder_tuning: expected a JSON object".to_string())?;
    for key in map.keys() {
        if !HW_ENCODER_TUNING_FIELDS.contains(&key.as_str()) {
            return Err(format!("hw_encoder_tuning: unknown field {key:?}"));
        }
    }
    let tuning = negotiate_tuning(&read_tuning_input(input, saved)?, families)?;
    let input = &tuning.input;
    let profile = tuning.plan.profile();
    let rc_settings =
        RateControlSettings::for_rate_with_passes(&profile.rate, &tuning.codec, input.vbr_passes);
    let rate = serde_json::json!({
        "mode": mode_label(profile.rate.mode),
        "target_bitrate_kbps": profile.rate.target_bitrate_kbps,
        "max_bitrate_kbps": rc_settings.max_bitrate_kbps,
        "buffer_size_kbits": profile.rate.buffer_size_kbits,
        "min_quantizer": profile.rate.min_quantizer,
        "max_quantizer": profile.rate.max_quantizer,
        "passes": rc_settings.passes,
        "two_pass": rc_settings.two_pass,
    });
    let gop = serde_json::json!({
        "keyframe_interval_frames": profile.gop.keyframe_interval_frames,
        "max_b_frames": profile.gop.max_b_frames,
        "reference_frames": profile.gop.reference_frames,
        "scene_cut_keyframes": profile.gop.scene_cut_keyframes,
    });
    let codec = serde_json::json!({
        "codec": tuning.codec.codec.label(),
        "pixel_format": tuning.codec.pixel_format.label(),
        "bit_depth": tuning.codec.bit_depth,
        "hardware": tuning.codec.hardware,
        "rate_control": mode_label(tuning.codec.rate_control),
        "lookahead_frames": tuning.codec.lookahead_frames,
        "adjustments": tuning
            .codec
            .adjustments
            .iter()
            .map(|adjustment| serde_json::json!({
                "kind": adjustment_kind(adjustment),
                "detail": adjustment.describe(),
            }))
            .collect::<Vec<_>>(),
    });
    let attempts = tuning
        .plan
        .attempts
        .iter()
        .map(|attempt| {
            serde_json::json!({
                "hardware": attempt.hardware,
                "bitrate_kbps": attempt.bitrate_kbps,
            })
        })
        .collect::<Vec<_>>();
    let adjustments = profile
        .adjustments
        .iter()
        .map(|adjustment| {
            serde_json::json!({
                "kind": platform_adjustment_kind(adjustment),
                "detail": platform_adjustment_describe(adjustment),
            })
        })
        .collect::<Vec<_>>();
    Ok(serde_json::json!({
        "operation": "hw_encoder_tuning",
        "action": input.action.name(),
        "platform": profile.platform.label(),
        "accepted": profile.accepted,
        "hardware_preferred": input.hardware,
        "picture": {
            "width": input.format.width,
            "height": input.format.height,
            "frames_per_second": input.format.frames_per_second,
        },
        "quality_step": input.step.name(),
        "codec_request": input.codec.label(),
        "software_bitrate_kbps": input.software_bitrate_kbps,
        "attempts": attempts,
        "codec": codec,
        "rate": rate,
        "picture_group": gop,
        "adjustments": adjustments,
    }))
}

/// The codec adjustment's kind, for the report.
fn adjustment_kind(adjustment: &CodecAdjustment) -> &'static str {
    match adjustment {
        CodecAdjustment::Codec { .. } => "codec",
        CodecAdjustment::BitDepth { .. } => "bit_depth",
        CodecAdjustment::RateControl { .. } => "rate_control",
        CodecAdjustment::Lookahead { .. } => "lookahead",
        CodecAdjustment::CarryPath { .. } => "carry_path",
        CodecAdjustment::SoftwarePath => "software_path",
    }
}

/// The platform adjustment's kind, for the report.
fn platform_adjustment_kind(adjustment: &Adjustment) -> &'static str {
    match adjustment {
        Adjustment::PictureTooWide { .. } => "picture_too_wide",
        Adjustment::PictureTooTall { .. } => "picture_too_tall",
        Adjustment::PictureRateTooFast { .. } => "picture_rate_too_fast",
        Adjustment::RateControlMode { .. } => "rate_control_mode",
        Adjustment::BFrames { .. } => "b_frames",
        Adjustment::ReferenceFrames { .. } => "reference_frames",
        Adjustment::KeyframeInterval { .. } => "keyframe_interval",
        Adjustment::ColourRange => "colour_range",
        Adjustment::ColourDescription => "colour_description",
        Adjustment::QuantizerRange { .. } => "quantizer_range",
    }
}

/// The platform adjustment in one line, for the report the user reads.
fn platform_adjustment_describe(adjustment: &Adjustment) -> String {
    match adjustment {
        Adjustment::PictureTooWide { asked, allowed } => {
            format!(
                "{} pixels wide was asked for, {} pixels are taken",
                asked, allowed
            )
        }
        Adjustment::PictureTooTall { asked, allowed } => {
            format!(
                "{} pixels tall was asked for, {} pixels are taken",
                asked, allowed
            )
        }
        Adjustment::PictureRateTooFast { asked, allowed } => {
            format!(
                "{} pictures a second were asked for, {} are taken",
                asked, allowed
            )
        }
        Adjustment::RateControlMode { asked, allowed } => format!(
            "{} rate control was asked for, {} is used",
            mode_label(*asked),
            mode_label(*allowed)
        ),
        Adjustment::BFrames { asked, allowed } => {
            format!(
                "{} bi-directional pictures were asked for, {} are accepted",
                asked, allowed
            )
        }
        Adjustment::ReferenceFrames { asked, allowed } => {
            format!(
                "{} reference pictures were asked for, {} are accepted",
                asked, allowed
            )
        }
        Adjustment::KeyframeInterval { asked } => {
            format!("the key picture interval of {} pictures was dropped", asked)
        }
        Adjustment::ColourRange => "the colour range was narrowed to the limited range".into(),
        Adjustment::ColourDescription => "the family does not carry a colour description".into(),
        Adjustment::QuantizerRange { asked, allowed } => format!(
            "the quantizer range {}-{} was narrowed to {}-{}",
            asked.0, asked.1, allowed.0, allowed.1
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::h264::BitratePreset;

    fn step_preset_kbps(step: RateStep, height: u32) -> u32 {
        let preset = match step {
            RateStep::Standard => BitratePreset::Normal,
            RateStep::High => BitratePreset::High,
            RateStep::Maximum => BitratePreset::Maximum,
        };
        preset.bitrate_kbps(height as usize, false)
    }

    fn hd() -> PictureFormat {
        PictureFormat::new(1920, 1080, 24)
    }

    #[test]
    fn the_host_platform_is_the_one_this_build_talks_to() {
        if cfg!(target_os = "windows") {
            assert_eq!(
                EncoderPlatform::host(),
                EncoderPlatform::WindowsMediaFoundation
            );
        } else {
            assert_eq!(EncoderPlatform::host(), EncoderPlatform::LinuxVaapi);
        }
    }

    #[test]
    fn the_ladder_matches_the_products_own_preset() {
        let ladder = QualityLadder::default();
        let sizes = [
            (720u32, PictureFormat::new(1280, 720, 24)),
            (1080, PictureFormat::new(1920, 1080, 24)),
            (2160, PictureFormat::new(3840, 2160, 24)),
        ];
        for (height, format) in sizes {
            for step in [RateStep::Standard, RateStep::High, RateStep::Maximum] {
                let preset = step_preset_kbps(step, height);
                let ladder_rate = ladder.target_bitrate_kbps(step, format);
                let difference = (i64::from(ladder_rate) - i64::from(preset)).abs();
                assert!(
                    difference * 100 <= i64::from(preset) * 12,
                    "step {step:?} at {height} lines: the ladder spends {ladder_rate} against the \
                     product's {preset}"
                );
            }
        }
    }

    #[test]
    fn the_ladder_steps_are_ordered() {
        let ladder = QualityLadder::default();
        let standard = ladder.target_bitrate_kbps(RateStep::Standard, hd());
        let high = ladder.target_bitrate_kbps(RateStep::High, hd());
        let maximum = ladder.target_bitrate_kbps(RateStep::Maximum, hd());
        assert!(standard < high, "{standard} should be below {high}");
        assert!(high < maximum, "{high} should be below {maximum}");
    }

    #[test]
    fn the_ladder_scales_with_the_picture_rate() {
        let ladder = QualityLadder::default();
        let quarter = PictureFormat::new(1920, 1080, 12);
        let half = PictureFormat::new(1920, 1080, 24);
        let whole = PictureFormat::new(1920, 1080, 48);
        let quarter_rate = ladder.target_bitrate_kbps(RateStep::High, quarter);
        let half_rate = ladder.target_bitrate_kbps(RateStep::High, half);
        let whole_rate = ladder.target_bitrate_kbps(RateStep::High, whole);
        let half_difference = (i64::from(half_rate) - 2 * i64::from(quarter_rate)).abs();
        let whole_difference = (i64::from(whole_rate) - 2 * i64::from(half_rate)).abs();
        assert!(
            half_difference <= 1,
            "{quarter_rate} a second twice over is not {half_rate}"
        );
        assert!(
            whole_difference <= 1,
            "{half_rate} a second twice over is not {whole_rate}"
        );
    }

    #[test]
    fn the_ladder_spends_nothing_on_a_picture_that_has_no_rate() {
        let ladder = QualityLadder::default();
        let without_rate = PictureFormat::new(1920, 1080, 0);
        let one_a_second = PictureFormat::new(1920, 1080, 1);
        let spent = ladder.target_bitrate_kbps(RateStep::Standard, without_rate);
        assert!(spent > 0, "a picture with no rate still has to be encoded");
        assert_eq!(
            spent,
            ladder.target_bitrate_kbps(RateStep::Standard, one_a_second)
        );
    }

    #[test]
    fn a_fractional_rate_is_read_the_same_way_twice() {
        assert_eq!(
            PictureFormat::from_rational(1920, 1080, 24, 1).frames_per_second,
            24
        );
        assert_eq!(
            PictureFormat::from_rational(1920, 1080, 24000, 1001).frames_per_second,
            24
        );
        assert_eq!(
            PictureFormat::from_rational(1920, 1080, 30000, 1001).frames_per_second,
            30
        );
        assert_eq!(
            PictureFormat::from_rational(1920, 1080, 0, 0).frames_per_second,
            1
        );
    }

    #[test]
    fn the_rate_model_finds_the_quantizer_for_a_rate() {
        let ladder = QualityLadder::default();
        let model = RateModel::default();
        let standard = model.quantizer_for_density(ladder.density(RateStep::Standard, hd()));
        let maximum = model.quantizer_for_density(ladder.density(RateStep::Maximum, hd()));
        assert!(
            (18..=30).contains(&standard),
            "the default step should land near a middle quantizer, got {standard}"
        );
        assert!(
            maximum < standard,
            "the highest step should spend a lower quantizer than the default one"
        );
        let spent = model.rate_for_quantizer(standard, hd());
        let wanted = ladder.target_bitrate_kbps(RateStep::Standard, hd());
        let difference = (i64::from(spent) - i64::from(wanted)).abs();
        assert!(
            difference * 100 <= i64::from(wanted) * 10,
            "the model should give the default step's rate back, got {spent} against {wanted}"
        );
    }

    #[test]
    fn the_controller_lowers_the_quantizer_when_the_rate_is_low() {
        let mut controller = RateController::new(10_000, 26, 10, 51);
        let quantizer = controller.update(5_000);
        assert!(
            quantizer < 26,
            "a rate below the target needs a lower quantizer"
        );
        assert_eq!(controller.quantizer(), quantizer);
    }

    #[test]
    fn the_controller_raises_the_quantizer_when_the_rate_is_high() {
        let mut controller = RateController::new(10_000, 26, 10, 51);
        let quantizer = controller.update(20_000);
        assert!(
            quantizer > 26,
            "a rate above the target needs a higher quantizer"
        );
    }

    #[test]
    fn the_controller_leaves_the_quantizer_alone_inside_the_dead_band() {
        let mut controller = RateController::new(10_000, 26, 10, 51);
        assert_eq!(controller.update(10_000), 26);
        assert_eq!(controller.update(10_400), 26);
        assert_eq!(controller.quantizer(), 26);
    }

    #[test]
    fn the_controller_keeps_the_quantizer_inside_the_range() {
        let mut controller = RateController::new(10_000, 12, 10, 51);
        for _ in 0..40 {
            controller.update(100);
        }
        assert_eq!(controller.quantizer(), 10);
        for _ in 0..80 {
            controller.update(1_000_000);
        }
        assert_eq!(controller.quantizer(), 51);
    }

    #[test]
    fn the_group_places_a_key_picture_every_two_seconds() {
        assert_eq!(GopProfile::for_format(hd()).keyframe_interval_frames, 48);
        assert_eq!(
            GopProfile::for_format(PictureFormat::new(1920, 1080, 25)).keyframe_interval_frames,
            50
        );
        assert_eq!(
            GopProfile::for_format(PictureFormat::new(1920, 1080, 60)).keyframe_interval_frames,
            120
        );
        // The two second cadence holds at rates no former ceiling allowed:
        // 120 fps and 240 fps still place a key picture two seconds apart.
        assert_eq!(
            GopProfile::for_format(PictureFormat::new(3840, 2160, 120)).keyframe_interval_frames,
            240
        );
        assert_eq!(
            GopProfile::for_format(PictureFormat::new(3840, 2160, 240)).keyframe_interval_frames,
            480
        );
    }

    #[test]
    fn the_colour_description_follows_the_picture_height() {
        assert_eq!(
            ColorProfile::for_format(PictureFormat::new(720, 576, 25)).standard,
            ColorStandard::Bt601
        );
        assert_eq!(
            ColorProfile::for_format(PictureFormat::new(1920, 1080, 25)).standard,
            ColorStandard::Bt709
        );
        assert_eq!(
            ColorProfile::for_format(PictureFormat::new(3840, 2160, 25)).standard,
            ColorStandard::Bt2020
        );
    }

    #[test]
    fn the_colour_codes_are_the_published_ones() {
        let high = ColorProfile::for_format(PictureFormat::new(1920, 1080, 25));
        assert_eq!(high.primaries(), 1);
        assert_eq!(high.transfer(), 1);
        assert_eq!(high.matrix(), 1);
        assert!(!high.full_range());

        let ntsc = ColorProfile::for_format(PictureFormat::new(720, 480, 25));
        assert_eq!(ntsc.primaries(), 6);
        assert_eq!(ntsc.transfer(), 6);
        assert_eq!(ntsc.matrix(), 6);

        let pal = ColorProfile::for_format(PictureFormat::new(720, 576, 25));
        assert_eq!(pal.primaries(), 5);
        assert_eq!(pal.transfer(), 5);
        assert_eq!(pal.matrix(), 5);

        let wide = ColorProfile::for_format(PictureFormat::new(3840, 2160, 25));
        assert_eq!(wide.primaries(), 9);
        assert_eq!(wide.transfer(), 14);
        assert_eq!(wide.matrix(), 9);
    }

    #[test]
    fn the_negotiation_drops_a_picture_the_encoder_cannot_take() {
        let capabilities =
            HardwareCapabilities::for_platform(EncoderPlatform::WindowsMediaFoundation);
        let request = TuningRequest {
            format: PictureFormat::new(7680, 4320, 24),
            step: RateStep::High,
            gop: None,
            colour: None,
        };
        let profile = negotiate(
            EncoderPlatform::WindowsMediaFoundation,
            &request,
            &capabilities,
        );
        assert!(!profile.accepted);
        assert!(profile.adjustments.contains(&Adjustment::PictureTooTall {
            asked: 4320,
            allowed: 2160,
        }));
    }

    #[test]
    fn the_negotiation_lowers_the_group_to_what_the_family_accepts() {
        let mut capabilities = HardwareCapabilities::for_platform(EncoderPlatform::LinuxVaapi);
        capabilities.max_b_frames = 1;
        capabilities.max_reference_frames = 2;
        let request = TuningRequest {
            format: hd(),
            step: RateStep::High,
            gop: Some(GopProfile {
                keyframe_interval_frames: 48,
                max_b_frames: 4,
                reference_frames: 5,
                scene_cut_keyframes: true,
            }),
            colour: None,
        };
        let profile = negotiate(EncoderPlatform::LinuxVaapi, &request, &capabilities);
        assert!(profile.accepted);
        assert_eq!(profile.gop.max_b_frames, 1);
        assert_eq!(profile.gop.reference_frames, 2);
        assert!(profile.adjustments.contains(&Adjustment::BFrames {
            asked: 4,
            allowed: 1
        }));
        assert!(profile.adjustments.contains(&Adjustment::ReferenceFrames {
            asked: 5,
            allowed: 2
        }));
    }

    #[test]
    fn the_negotiation_reports_a_rate_control_mode_the_family_lacks() {
        let mut capabilities = HardwareCapabilities::for_platform(EncoderPlatform::LinuxVaapi);
        capabilities.rate_control_modes = &[RateControlMode::ConstantBitrate];
        let request = TuningRequest {
            format: hd(),
            step: RateStep::Standard,
            gop: None,
            colour: None,
        };
        let profile = negotiate(EncoderPlatform::LinuxVaapi, &request, &capabilities);
        assert_eq!(profile.rate.mode, RateControlMode::ConstantBitrate);
        assert!(profile.adjustments.contains(&Adjustment::RateControlMode {
            asked: RateControlMode::VariableBitrate,
            allowed: RateControlMode::ConstantBitrate,
        }));
    }

    #[test]
    fn the_negotiation_narrows_a_colour_range_the_family_lacks() {
        let mut capabilities =
            HardwareCapabilities::for_platform(EncoderPlatform::WindowsMediaFoundation);
        capabilities.accepts_full_range = false;
        let request = TuningRequest {
            format: hd(),
            step: RateStep::Standard,
            gop: None,
            colour: Some(ColorProfile {
                standard: ColorStandard::Bt709,
                range: ColorRange::Full,
                chroma_siting: CHROMA_LEFT,
                picture_lines: 1080,
            }),
        };
        let profile = negotiate(
            EncoderPlatform::WindowsMediaFoundation,
            &request,
            &capabilities,
        );
        let colour = profile
            .colour
            .expect("the family carries a colour description");
        assert_eq!(colour.range, ColorRange::Limited);
        assert!(profile.adjustments.contains(&Adjustment::ColourRange));
    }

    #[test]
    fn the_negotiation_drops_a_colour_description_the_family_lacks() {
        let mut capabilities =
            HardwareCapabilities::for_platform(EncoderPlatform::WindowsMediaFoundation);
        capabilities.accepts_colour_description = false;
        let request = TuningRequest {
            format: hd(),
            step: RateStep::Standard,
            gop: None,
            colour: None,
        };
        let profile = negotiate(
            EncoderPlatform::WindowsMediaFoundation,
            &request,
            &capabilities,
        );
        assert!(profile.colour.is_none());
        assert!(profile.adjustments.contains(&Adjustment::ColourDescription));
    }

    #[test]
    fn the_plan_tries_the_hardware_encoder_first_when_it_is_wanted() {
        let platform = EncoderPlatform::WindowsMediaFoundation;
        let capabilities = HardwareCapabilities::for_platform(platform);
        let plan = plan(PlanRequest {
            platform,
            format: hd(),
            step: RateStep::High,
            hardware_preferred: true,
            software_bitrate_kbps: 14_000,
            capabilities: &capabilities,
        });
        let attempts = plan.attempts();
        assert_eq!(attempts.len(), 2);
        assert!(attempts[0].hardware, "the hardware encoder is tried first");
        assert!(!attempts[1].hardware);
        assert_eq!(attempts[1].bitrate_kbps, 14_000);
    }

    #[test]
    fn the_plan_uses_the_software_path_when_the_platform_has_no_hardware_encoder() {
        let platform = EncoderPlatform::LinuxVaapi;
        let capabilities = HardwareCapabilities::for_platform(platform);
        let plan = plan(PlanRequest {
            platform,
            format: hd(),
            step: RateStep::High,
            hardware_preferred: true,
            software_bitrate_kbps: 14_000,
            capabilities: &capabilities,
        });
        let attempts = plan.attempts();
        assert_eq!(attempts.len(), 1);
        assert!(!attempts[0].hardware);
        assert_eq!(attempts[0].bitrate_kbps, 14_000);
    }

    #[test]
    fn the_plan_drops_the_hardware_path_for_a_picture_the_family_cannot_take() {
        let platform = EncoderPlatform::WindowsMediaFoundation;
        let capabilities = HardwareCapabilities::for_platform(platform);
        let plan = plan(PlanRequest {
            platform,
            format: PictureFormat::new(7680, 4320, 24),
            step: RateStep::High,
            hardware_preferred: true,
            software_bitrate_kbps: 14_000,
            capabilities: &capabilities,
        });
        let attempts = plan.attempts();
        assert_eq!(attempts.len(), 1);
        assert!(!attempts[0].hardware);
        assert!(!plan.profile().accepted);
    }

    #[test]
    fn the_hardware_path_never_spends_less_than_the_software_path() {
        let platform = EncoderPlatform::WindowsMediaFoundation;
        let capabilities = HardwareCapabilities::for_platform(platform);
        for step in [RateStep::Standard, RateStep::High, RateStep::Maximum] {
            for height in [576u32, 720, 1080, 2160] {
                for rate in [24u32, 25, 30, 50, 60] {
                    let format = PictureFormat::new(1920, height, rate);
                    let software = 14_000;
                    let plan = plan(PlanRequest {
                        platform,
                        format,
                        step,
                        hardware_preferred: true,
                        software_bitrate_kbps: software,
                        capabilities: &capabilities,
                    });
                    let hardware = plan.bitrate_for(true);
                    assert!(
                        hardware >= software,
                        "step {step:?} at {height} lines and {rate} a second: the hardware path \
                         spends {hardware} against the software path's {software}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_plan_reserves_for_the_largest_attempt() {
        let platform = EncoderPlatform::WindowsMediaFoundation;
        let capabilities = HardwareCapabilities::for_platform(platform);
        let plan = plan(PlanRequest {
            platform,
            format: hd(),
            step: RateStep::Maximum,
            hardware_preferred: true,
            software_bitrate_kbps: 20_000,
            capabilities: &capabilities,
        });
        let reserved = plan.reservation_bitrate_kbps();
        let largest = plan
            .attempts()
            .iter()
            .map(|attempt| attempt.bitrate_kbps)
            .max()
            .unwrap();
        assert_eq!(reserved, largest);
        assert!(reserved >= 20_000);
    }

    #[test]
    fn the_plan_gives_the_software_path_the_products_own_preset() {
        let platform = EncoderPlatform::WindowsMediaFoundation;
        let capabilities = HardwareCapabilities::for_platform(platform);
        let preset = step_preset_kbps(RateStep::Maximum, 1080);
        let plan = plan(PlanRequest {
            platform,
            format: hd(),
            step: RateStep::Maximum,
            hardware_preferred: false,
            software_bitrate_kbps: preset,
            capabilities: &capabilities,
        });
        assert_eq!(plan.bitrate_for(false), preset);
    }

    #[test]
    fn the_ten_bit_word_carries_every_ten_bit_value() {
        for value in 0u16..=1023 {
            let word = pack_ten_bits(value);
            assert_eq!(word & 0x003f, 0, "the six bits below the value stay clear");
            assert_eq!(unpack_ten_bits(word), value);
        }
    }

    #[test]
    fn the_ten_bit_word_holds_the_value_in_its_top_ten_bits() {
        // The format keeps a ten bit sample in the top of a sixteen bit
        // word, so the word for the value 64 is 0x1000 and the six bits
        // below it stay clear.
        assert_eq!(pack_ten_bits(64), 0x1000);
        assert_eq!(unpack_ten_bits(0x1000), 64);
        // An eight bit sample of 16 is the ten bit value 64, so it lands on
        // the same word.
        assert_eq!(pack_ten_bits(widen_to_ten_bits(16)), 0x1000);
    }

    #[test]
    fn an_eight_bit_sample_keeps_its_value_at_ten_bits() {
        for sample in 0u8..=255 {
            let wide = widen_to_ten_bits(sample);
            assert_eq!(wide, u16::from(sample) << 2);
            assert_eq!(narrow_to_eight_bits(wide), sample);
        }
    }

    #[test]
    fn a_picture_widened_and_narrowed_again_is_the_same_picture() {
        let width = 64u32;
        let height = 32u32;
        let picture: Vec<u8> = (0..nv12_bytes(width, height))
            .map(|index| (index % 256) as u8)
            .collect();
        let words = widen_picture(&picture, width, height).expect("the picture fits");
        assert_eq!(words.len(), p010_words(width, height));
        assert!(
            words.iter().all(|word| word & 0x003f == 0),
            "the six bits below the value stay clear"
        );
        let back = narrow_picture(&words, width, height).expect("the words fit");
        assert_eq!(back, picture, "the picture keeps every one of its values");
    }

    #[test]
    fn a_picture_that_is_too_short_is_refused() {
        assert!(widen_picture(&[0u8; 4], 64, 32).is_none());
        assert!(narrow_picture(&[0u16; 4], 64, 32).is_none());
    }

    #[test]
    fn the_negotiation_takes_the_high_efficiency_codec_at_ten_bits() {
        let support = [
            CodecSupport {
                codec: VideoCodec::Hevc,
                max_bit_depth: 10,
                rate_control_modes: &[RateControlMode::ConstantBitrate],
                max_lookahead_frames: 4,
                hardware: true,
            },
            CodecSupport::baseline(),
        ];
        let request = CodecProfile {
            codec: VideoCodec::Hevc,
            bit_depth: 10,
            rate_control: RateControlMode::ConstantBitrate,
            lookahead_frames: 4,
            hardware: true,
        };
        let negotiated = negotiate_codec(&request, &support);
        assert_eq!(negotiated.codec, VideoCodec::Hevc);
        assert_eq!(negotiated.pixel_format, PixelFormat::P010);
        assert_eq!(negotiated.bit_depth, 10);
        assert!(negotiated.hardware);
        assert_eq!(negotiated.lookahead_frames, 4);
        assert!(negotiated.adjustments.is_empty(), "nothing was given up");
    }

    #[test]
    fn the_negotiation_falls_back_to_the_baseline_codec_at_eight_bits() {
        let support = [CodecSupport::baseline()];
        let request = CodecProfile {
            codec: VideoCodec::Hevc,
            bit_depth: 10,
            rate_control: RateControlMode::VariableBitrate,
            lookahead_frames: 0,
            hardware: true,
        };
        let negotiated = negotiate_codec(&request, &support);
        assert_eq!(negotiated.codec, VideoCodec::H264);
        assert_eq!(negotiated.pixel_format, PixelFormat::Nv12);
        assert_eq!(negotiated.bit_depth, 8);
        assert!(!negotiated.hardware);
        assert!(
            negotiated.adjustments.contains(&CodecAdjustment::Codec {
                asked: VideoCodec::Hevc,
                allowed: VideoCodec::H264,
            }),
            "the codec that was given up is named"
        );
        assert!(
            negotiated.adjustments.contains(&CodecAdjustment::BitDepth {
                asked: 10,
                allowed: 8,
            }),
            "the depth that was given up is named"
        );
        assert!(
            negotiated
                .adjustments
                .contains(&CodecAdjustment::SoftwarePath),
            "the software path is named"
        );
    }

    #[test]
    fn the_negotiation_shortens_the_lookahead_and_the_rate_control() {
        let support = [CodecSupport {
            codec: VideoCodec::H264,
            max_bit_depth: 8,
            rate_control_modes: &[RateControlMode::ConstantBitrate],
            max_lookahead_frames: 2,
            hardware: true,
        }];
        let request = CodecProfile {
            codec: VideoCodec::H264,
            bit_depth: 8,
            rate_control: RateControlMode::ConstantQuality,
            lookahead_frames: 8,
            hardware: true,
        };
        let negotiated = negotiate_codec(&request, &support);
        assert_eq!(negotiated.rate_control, RateControlMode::ConstantBitrate);
        assert_eq!(negotiated.lookahead_frames, 2);
        assert!(
            negotiated
                .adjustments
                .contains(&CodecAdjustment::RateControl {
                    asked: RateControlMode::ConstantQuality,
                    allowed: RateControlMode::ConstantBitrate,
                }),
            "the rate control that was given up is named"
        );
        assert!(
            negotiated
                .adjustments
                .contains(&CodecAdjustment::Lookahead {
                    asked: 8,
                    allowed: 2,
                }),
            "the lookahead that was given up is named"
        );
    }

    #[test]
    fn the_rate_settings_of_a_caller_that_names_its_own_rate() {
        let rate = RateProfile::for_bitrate(8_000, RateControlMode::VariableBitrate);
        assert_eq!(rate.target_bitrate_kbps, 8_000);
        assert_eq!(rate.max_bitrate_kbps, 12_000);
        assert_eq!(rate.buffer_size_kbits, 16_000);
        assert_eq!(rate.mode, RateControlMode::VariableBitrate);
    }

    #[test]
    fn the_rate_control_settings_follow_the_rate_and_the_codec() {
        let rate = RateProfile::for_bitrate(8_000, RateControlMode::ConstantQuality);
        let codec = NegotiatedCodec {
            codec: VideoCodec::Hevc,
            pixel_format: PixelFormat::P010,
            bit_depth: 10,
            hardware: true,
            rate_control: RateControlMode::ConstantQuality,
            lookahead_frames: 3,
            adjustments: Vec::new(),
        };
        let settings = RateControlSettings::for_rate(&rate, &codec);
        assert_eq!(settings.mode, RateControlMode::ConstantQuality);
        assert_eq!(settings.target_bitrate_kbps, 8_000);
        assert_eq!(settings.max_bitrate_kbps, 12_000);
        assert_eq!(settings.min_bitrate_kbps, 4_000);
        assert_eq!(settings.lookahead_frames, 3);
        assert!(settings.two_pass, "a quality target is met in two passes");
        assert_eq!(settings.passes, 2);
    }

    #[test]
    fn vbr_supports_explicit_1pass_and_2pass_and_peak_bitrate() {
        let rate = RateProfile::for_bitrate(10_000, RateControlMode::VariableBitrate);
        let codec = NegotiatedCodec {
            codec: VideoCodec::H264,
            pixel_format: PixelFormat::Nv12,
            bit_depth: 8,
            hardware: false,
            rate_control: RateControlMode::VariableBitrate,
            lookahead_frames: 2,
            adjustments: Vec::new(),
        };
        let one = RateControlSettings::for_rate_with_passes(&rate, &codec, 1);
        assert_eq!(one.passes, 1);
        assert!(!one.two_pass);
        let two = RateControlSettings::for_rate_with_passes(&rate, &codec, 2);
        assert_eq!(two.passes, 2);
        assert!(two.two_pass);

        let saved = SavedDelivery {
            output_height: 1080,
            bitrate_kbps: 10_000,
        };
        let families = [CodecSupport {
            codec: VideoCodec::H264,
            max_bit_depth: 8,
            rate_control_modes: &[
                RateControlMode::VariableBitrate,
                RateControlMode::ConstantBitrate,
                RateControlMode::ConstantQuality,
                RateControlMode::ConstantQuantizer,
            ],
            max_lookahead_frames: 4,
            hardware: false,
        }];
        let out = operation(
            &serde_json::json!({
                "codec": "h264",
                "rate_control": "vbr_2pass",
                "bitrate_kbps": 10000,
                "max_bitrate_kbps": 18000,
            }),
            &saved,
            &families,
        )
        .expect("vbr_2pass operation");
        assert_eq!(out["rate"]["passes"], 2);
        assert_eq!(out["rate"]["two_pass"], true);
        assert_eq!(out["rate"]["max_bitrate_kbps"], 18000);
    }

    #[test]
    fn vbr_multipass_supports_explicit_one_pass_and_two_pass_modes() {
        let rate = RateProfile::for_bitrate(8_000, RateControlMode::VariableBitrate);
        let codec = NegotiatedCodec {
            codec: VideoCodec::H264,
            pixel_format: PixelFormat::Nv12,
            bit_depth: 8,
            hardware: true,
            rate_control: RateControlMode::VariableBitrate,
            lookahead_frames: 4,
            adjustments: Vec::new(),
        };
        let one_pass = RateControlSettings::for_vbr_multipass(&rate, &codec, "single");
        assert_eq!(one_pass.mode, RateControlMode::VariableBitrate);
        assert_eq!(one_pass.target_bitrate_kbps, 8_000);
        assert_eq!(one_pass.max_bitrate_kbps, 12_000);
        assert!(!one_pass.two_pass, "single multipass must stay 1-pass VBR");

        let qres = RateControlSettings::for_vbr_multipass(&rate, &codec, "quarter_res");
        assert!(qres.two_pass, "quarter_res must enable 2-pass VBR");
        assert_eq!(qres.target_bitrate_kbps, 8_000);
        assert_eq!(qres.max_bitrate_kbps, 12_000);

        let fres = RateControlSettings::for_vbr_multipass(&rate, &codec, "full_res");
        assert!(fres.two_pass, "full_res must enable 2-pass VBR");

        let explicit = RateControlSettings::for_rate_with_passes(&rate, &codec, 2);
        assert!(explicit.two_pass);
        assert_eq!(explicit.passes, 2);
    }
}
