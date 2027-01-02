//! Delivery profiles for batch transcode: the playback target a finished
//! file is delivered for, the encoder settings each target selects, and the
//! size a delivery is predicted to reach before the encode starts.
//!
//! Five playback profiles are published. Archival Master keeps the source
//! picture and delivers the fullest soundtrack. Home Theater 4K HDR
//! delivers a 2160 picture with a surround soundtrack. Living Room 1080p
//! delivers a 1080 picture for general playback. Portable delivers a small
//! picture with a stereo soundtrack. 8K Ready reaches a 4320 picture from
//! any source. Each profile selects a video picture rate from the bitrate
//! ladder, a group of pictures structure and an audio layout, and the
//! selection is a pure function of the profile and of what the probe read
//! from the source.
//!
//! The size estimate answers the free-space question before a batch is
//! queued: every source of a batch is planned, estimated and totalled, and
//! the total is checked against the free space of the volume holding the
//! delivery, with a reserve held back for the operating system and for other
//! writers. Nothing here starts a program and nothing here holds unsafe
//! code: the estimates are arithmetic over the published ladder.

use std::path::Path;

use crate::disc::R;
use crate::media_pipeline::aac::AacEncoderConfig;
use crate::media_pipeline::profile::Profile;

/// One playback target a finished file can be delivered for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackProfile {
    /// Keep the source picture and deliver the fullest soundtrack.
    ArchivalMaster,
    /// Deliver a 2160 picture with a surround soundtrack.
    HomeTheater4kHdr,
    /// Deliver a 1080 picture for general playback.
    LivingRoom1080p,
    /// Deliver a small picture with a stereo soundtrack.
    Portable,
    /// Reach a 4320 picture from any source.
    EightKReady,
}

impl PlaybackProfile {
    /// Every delivery profile, in catalog order.
    pub const ALL: [PlaybackProfile; 5] = [
        PlaybackProfile::ArchivalMaster,
        PlaybackProfile::HomeTheater4kHdr,
        PlaybackProfile::LivingRoom1080p,
        PlaybackProfile::Portable,
        PlaybackProfile::EightKReady,
    ];

    /// The stable identifier of the profile, for persistence and
    /// interchange.
    pub fn id(self) -> &'static str {
        match self {
            Self::ArchivalMaster => "archival-master",
            Self::HomeTheater4kHdr => "home-theater-4k-hdr",
            Self::LivingRoom1080p => "living-room-1080p",
            Self::Portable => "portable",
            Self::EightKReady => "8k-ready",
        }
    }

    /// The name of the profile as it is shown.
    pub fn label(self) -> &'static str {
        match self {
            Self::ArchivalMaster => "Archival Master",
            Self::HomeTheater4kHdr => "Home Theater 4K HDR",
            Self::LivingRoom1080p => "Living Room 1080p",
            Self::Portable => "Portable",
            Self::EightKReady => "8K Ready",
        }
    }

    /// The profile an identifier names, or None when no profile carries it.
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.id() == id)
    }

    /// The picture height a profile delivers for a source of
    /// `source_height` pictures: Archival Master keeps the source picture,
    /// the delivery profiles cap at their target height and never scale a
    /// picture up, and 8K Ready reaches its target from any source.
    pub fn target_height(self, source_height: u32) -> u32 {
        match self {
            Self::ArchivalMaster => source_height,
            Self::HomeTheater4kHdr => source_height.min(2_160),
            Self::LivingRoom1080p => source_height.min(1_080),
            Self::Portable => source_height.min(720),
            Self::EightKReady => 4_320,
        }
    }

    /// The group of pictures interval a profile asks for, in seconds at the
    /// plan's frame rate: the archival interval is the longest because an
    /// archival program is played end to end and few key frames carry the
    /// least bytes, the home theater and 8K intervals serve chapter seeking
    /// on a television, the living room interval serves general playback,
    /// and the portable interval is the shortest because a handheld device
    /// is scrubbed by touch.
    pub fn gop_seconds(self) -> u32 {
        match self {
            Self::ArchivalMaster => 10,
            Self::HomeTheater4kHdr => 4,
            Self::LivingRoom1080p => 2,
            Self::Portable => 1,
            Self::EightKReady => 4,
        }
    }

    /// The ladder column the profile occupies.
    fn column(self) -> usize {
        Self::ALL.iter().position(|p| *p == self).unwrap_or(0)
    }

    /// Select the delivery settings for one source.
    ///
    /// `source` is what the probe read from the file; `source_channels` is
    /// the number of channels its soundtrack carries, zero when the probe
    /// could not count them. The picture must hold between 16 and 8192 by
    /// 4320 pictures and a display aspect inside the quarter to four bounds
    /// the pipeline publishes, and the frame rate must be a positive rational
    /// of at most 120 pictures per second. A source whose frame rate the
    /// probe could not read falls back to the film rate the product
    /// publishes; one whose frame rate is malformed is refused.
    pub fn select(self, source: &Profile, source_channels: u32) -> R<DeliveryPlan> {
        let (w, h) = (source.width, source.height);
        if w < 16 || h < 16 || w > 8_192 || h > 4_320 {
            return Err(format!(
                "Unsupported picture size {w}x{h}: the pipeline carries pictures from 16 by 16 up to 8192 by 4320."
            ));
        }
        let (par_n, par_d) = source.pixel_aspect.unwrap_or((1, 1));
        let (par_n, par_d) = if par_n == 0 || par_d == 0 {
            (1, 1)
        } else {
            (par_n, par_d)
        };
        let coded_aspect = w as f64 / h as f64;
        let display_aspect = coded_aspect * par_n as f64 / par_d as f64;
        let aspect = if (0.25..=4.0).contains(&display_aspect) {
            display_aspect
        } else if (0.25..=4.0).contains(&coded_aspect) {
            coded_aspect
        } else {
            return Err(format!(
                "Invalid display aspect {display_aspect:.3}:1; the pipeline carries aspects from a quarter to four."
            ));
        };
        let frame_rate = match source.frame_rate {
            Some((n, d)) if n > 0 && d > 0 && n as f64 / d as f64 <= 120.0 => (n, d),
            Some((n, d)) => {
                return Err(format!(
                    "Invalid frame rate {n}: {d}; the pipeline carries rates up to 120 pictures per second."
                ))
            }
            None => DEFAULT_FRAME_RATE,
        };
        let fps = frame_rate.0 as f64 / frame_rate.1 as f64;
        let (width, height) = geometry(self.target_height(h), aspect);
        Ok(DeliveryPlan {
            profile: self,
            width,
            height,
            frame_rate,
            video_kbps: video_kbps(self, height, fps),
            gop: GopStructure::for_profile(self, fps),
            audio: select_audio(self, source_channels),
        })
    }
}

/// The picture rate ladder: one row per picture-height band, five columns
/// in [`PlaybackProfile::ALL`] order, kilobits per second before the frame
/// rate adjustment.
///
/// At the picture heights the quality settings publish, the Archival, Home
/// Theater and Living Room columns land on the maximum, high and normal
/// picture rates that ladder publishes at those heights. The Portable
/// column sits below the ladder on purpose: size is the point of that
/// profile. The 480 and 4320 bands are finer tiers derived from the
/// published rows, and the top band is set below four times the 4K band
/// because H.264 coding gains flatten at 8K picture sizes. Each profile
/// reaches only the bands its target picture height can land in: Archival
/// Master reaches every band, 8K Ready only the top one, and the delivery
/// profiles cap at their target heights.
const RATE_LADDER: [(u32, [u32; 5]); 5] = [
    (480, [6_000, 4_000, 2_800, 1_500, 6_000]),
    (720, [12_000, 8_000, 5_500, 3_200, 12_000]),
    (1_080, [20_000, 14_000, 10_000, 5_500, 20_000]),
    (2_160, [60_000, 45_000, 20_000, 8_000, 60_000]),
    (4_320, [200_000, 120_000, 80_000, 30_000, 160_000]),
];

/// The frame rate the published picture rates assume.
const REFERENCE_FPS: f64 = 24.0;

/// The frame rate factor applied to a published picture rate: a rate scales
/// with the square root of the frame rate ratio, bounded so a slow or a fast
/// program never leaves the ladder's range.
fn frame_rate_factor(fps: f64) -> f64 {
    (fps / REFERENCE_FPS).max(0.0).sqrt().clamp(0.75, 2.5)
}

/// The video picture rate a profile asks for at `height` pictures and `fps`
/// pictures per second, in kilobits per second.
///
/// A height above the top band uses the top band, and the factor is bounded,
/// so the result never leaves the ladder's range.
pub fn video_kbps(profile: PlaybackProfile, height: u32, fps: f64) -> u32 {
    let column = profile.column();
    let top = RATE_LADDER[RATE_LADDER.len() - 1].1;
    let row = RATE_LADDER
        .iter()
        .find(|(max, _)| height <= *max)
        .map_or(top, |(_, row)| *row);
    (row[column] as f64 * frame_rate_factor(fps)).round() as u32
}

/// The group of pictures structure a plan selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GopStructure {
    /// The distance between two key frames, in pictures. This is the value
    /// the encoder's key frame interval takes.
    pub interval_frames: u32,
}

impl GopStructure {
    /// The structure a profile asks for at `fps` pictures per second: the
    /// profile's interval in seconds converted to pictures, rounded to the
    /// nearest picture and never shorter than one.
    pub fn for_profile(profile: PlaybackProfile, fps: f64) -> Self {
        let frames = (profile.gop_seconds() as f64 * fps).round().max(1.0) as u32;
        Self {
            interval_frames: frames,
        }
    }

    /// The interval in seconds at `fps` pictures per second.
    pub fn seconds(self, fps: f64) -> f64 {
        self.interval_frames as f64 / fps
    }

    /// The number of key frames a program of `duration_seconds` seconds at
    /// `fps` pictures per second carries, counting the first picture.
    pub fn keyframe_count(self, duration_seconds: f64, fps: f64) -> u64 {
        let frames = (duration_seconds * fps).round().max(0.0) as u64;
        frames.div_ceil(self.interval_frames.max(1) as u64)
    }
}

/// The audio layout a plan selects: the channel layout, the codec, the
/// sample rate and the rate the soundtrack is encoded at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioLayout {
    /// The channel layout name: "stereo" or "surround-5-1".
    pub name: &'static str,
    /// The number of channels the layout carries.
    pub channels: u32,
    /// The codec the soundtrack is encoded with.
    pub codec: &'static str,
    /// The sample rate in hertz.
    pub sample_rate_hz: u32,
    /// The soundtrack rate in kilobits per second.
    pub bitrate_kbps: u32,
}

impl AudioLayout {
    fn stereo(bitrate_kbps: u32) -> Self {
        Self {
            name: "stereo",
            channels: 2,
            codec: "aac",
            sample_rate_hz: 48_000,
            bitrate_kbps,
        }
    }

    fn surround(bitrate_kbps: u32) -> Self {
        Self {
            name: "surround-5-1",
            channels: 6,
            codec: "aac",
            sample_rate_hz: 48_000,
            bitrate_kbps,
        }
    }

    /// The encoder configuration this layout selects, for the pipeline's
    /// AAC encoder.
    pub fn encoder_config(&self) -> AacEncoderConfig {
        AacEncoderConfig {
            sample_rate: self.sample_rate_hz,
            channels: self.channels as u16,
            bitrate_kbps: self.bitrate_kbps,
        }
    }
}

/// The audio layout a profile delivers when the source soundtrack carries
/// `source_channels` channels.
///
/// A source that carries six or more channels is delivered in the surround
/// layout the profile targets. A source that carries fewer channels, or that
/// the probe could not count, is delivered as stereo: the layout is never
/// padded to six channels, and the Portable profile always delivers stereo
/// because a handheld device is a stereo device.
pub fn select_audio(profile: PlaybackProfile, source_channels: u32) -> AudioLayout {
    let surround = source_channels >= 6 && profile != PlaybackProfile::Portable;
    match (profile, surround) {
        (PlaybackProfile::ArchivalMaster, true) => AudioLayout::surround(768),
        (PlaybackProfile::ArchivalMaster, false) => AudioLayout::stereo(384),
        (PlaybackProfile::HomeTheater4kHdr, true) => AudioLayout::surround(512),
        (PlaybackProfile::HomeTheater4kHdr, false) => AudioLayout::stereo(256),
        (PlaybackProfile::LivingRoom1080p, true) => AudioLayout::surround(384),
        (PlaybackProfile::LivingRoom1080p, false) => AudioLayout::stereo(192),
        (PlaybackProfile::Portable, _) => AudioLayout::stereo(128),
        (PlaybackProfile::EightKReady, true) => AudioLayout::surround(640),
        (PlaybackProfile::EightKReady, false) => AudioLayout::stereo(320),
    }
}

/// The frame rate a plan falls back to when the probe read none from the
/// source: 24000 over 1001, the film rate the product publishes.
const DEFAULT_FRAME_RATE: (u32, u32) = (24_000, 1_001);

/// Round a picture dimension to an even number of pictures, the way the
/// pipeline's geometry rounds every delivered dimension.
fn even(x: f64) -> u32 {
    (x * 0.5).round() as u32 * 2
}

/// The delivered picture geometry for a target picture height and a display
/// aspect: the height is capped so a wide picture stays inside the sixteen
/// by nine picture budget, and both dimensions are rounded to even pictures.
/// This is the geometry rule the encode path publishes.
fn geometry(height: u32, aspect: f64) -> (u32, u32) {
    let oh = (height as f64).min(height as f64 * 16.0 / 9.0 / aspect);
    (even(oh * aspect), even(oh))
}

/// The encoding settings one source is delivered with: the picture geometry,
/// the frame rate, the video picture rate, the group of pictures structure
/// and the audio layout a profile selected for it.
#[derive(Debug, Clone, PartialEq)]
pub struct DeliveryPlan {
    /// The profile the plan was selected for.
    pub profile: PlaybackProfile,
    /// The delivered picture width.
    pub width: u32,
    /// The delivered picture height.
    pub height: u32,
    /// The frame rate the plan encodes at, as a numerator and a denominator.
    pub frame_rate: (u32, u32),
    /// The video picture rate in kilobits per second.
    pub video_kbps: u32,
    /// The group of pictures structure.
    pub gop: GopStructure,
    /// The audio layout.
    pub audio: AudioLayout,
}

impl DeliveryPlan {
    /// The frame rate as a pictures-per-second count.
    pub fn frames_per_second(&self) -> f64 {
        self.frame_rate.0 as f64 / self.frame_rate.1 as f64
    }

    /// Predict the size of the encoded file for a program of
    /// `duration_seconds` seconds.
    ///
    /// The pictures are the plan's video picture rate over the length,
    /// scaled by the group of pictures factor; the soundtrack is the layout
    /// rate over the length; the container overhead is one hundredth of the
    /// two. The estimate is an arithmetic prediction over the published
    /// ladder, not a measurement: a complex program can exceed it, which is
    /// why the free-space check carries a reserve.
    pub fn estimate(&self, duration_seconds: f64) -> R<SizeEstimate> {
        if !duration_seconds.is_finite()
            || duration_seconds <= 0.0
            || duration_seconds > MAX_DURATION_SECONDS
        {
            return Err(format!(
                "Unsupported program length {duration_seconds} seconds; the estimate covers programs up to 100000 seconds."
            ));
        }
        let factor = gop_factor(self.gop.seconds(self.frames_per_second()));
        let video_bytes = (self.video_kbps as f64 * 125.0 * duration_seconds * factor).round() as u64;
        let audio_bytes = (self.audio.bitrate_kbps as f64 * 125.0 * duration_seconds).round() as u64;
        let overhead_bytes = (video_bytes + audio_bytes) / OVERHEAD_DIVISOR;
        Ok(SizeEstimate {
            video_bytes,
            audio_bytes,
            overhead_bytes,
            total_bytes: video_bytes + audio_bytes + overhead_bytes,
            duration_seconds,
        })
    }
}

/// The predicted size of an encoded delivery.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SizeEstimate {
    /// The pictures: the video picture rate over the program length, scaled
    /// by the group of pictures factor.
    pub video_bytes: u64,
    /// The soundtrack at the selected layout rate over the program length.
    pub audio_bytes: u64,
    /// The container overhead beside the media.
    pub overhead_bytes: u64,
    /// The total the free-space check must cover.
    pub total_bytes: u64,
    /// The program length the estimate was computed over.
    pub duration_seconds: f64,
}

/// The container overhead the estimate adds beside the media — the boxes,
/// the index and the playback-only metadata the muxer writes — as the
/// divisor of the encoded bytes it is held at: one hundredth of them.
const OVERHEAD_DIVISOR: u64 = 100;

/// The program length the estimate covers, in seconds: 100000, about 27.8
/// hours, beyond no single title.
const MAX_DURATION_SECONDS: f64 = 100_000.0;

/// The group of pictures interval, in seconds, the estimate treats as the
/// encoder's default: the two seconds the encoder's key frame interval
/// defaults to.
const GOP_REFERENCE_SECONDS: f64 = 2.0;

/// The share of the size a key frame costs over a predicted picture, as a
/// fraction of the interval ratio, and the bounds the factor is held
/// inside.
const GOP_SPREAD: f64 = 0.05;
const GOP_FACTOR_FLOOR: f64 = 0.90;
const GOP_FACTOR_CEIL: f64 = 1.10;

/// The size factor the group of pictures structure contributes: key frames
/// cost more than predicted pictures, so an interval shorter than the
/// encoder's two second default raises the estimate and a longer one lowers
/// it, held inside the spread the factor allows.
fn gop_factor(interval_seconds: f64) -> f64 {
    let raw = 1.0 + GOP_SPREAD * (GOP_REFERENCE_SECONDS / interval_seconds - 1.0);
    raw.clamp(GOP_FACTOR_FLOOR, GOP_FACTOR_CEIL)
}

/// One source of a batch transcode, as the probe and the track scan report
/// it.
#[derive(Debug, Clone)]
pub struct BatchSource {
    /// What the probe read from the source file.
    pub profile: Profile,
    /// The channels the soundtrack carries, zero when the probe could not
    /// count them.
    pub channels: u32,
}

/// One planned source of a batch estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchItem {
    /// The delivery plan selected for the source.
    pub plan: DeliveryPlan,
    /// The predicted size of the source.
    pub estimate: SizeEstimate,
}

/// The size estimate for a batch of sources delivered with one profile.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchEstimate {
    /// The per-source plans and estimates, in batch order.
    pub items: Vec<BatchItem>,
    /// The sum of the per-source totals, in bytes.
    pub total_bytes: u64,
}

/// Estimate every source of a batch delivered with one profile.
///
/// Every source must plan and carry a length: a source that fails either
/// stops the batch with its position named, because a batch total that is
/// missing one source would understate the delivery.
pub fn estimate_batch(profile: PlaybackProfile, sources: &[BatchSource]) -> R<BatchEstimate> {
    let mut items = Vec::with_capacity(sources.len());
    let mut total_bytes = 0u64;
    for (index, source) in sources.iter().enumerate() {
        let position = format!("Source {} of the batch", index + 1);
        let plan = profile
            .select(&source.profile, source.channels)
            .map_err(|e| format!("{position}: {e}"))?;
        let duration = source.profile.duration.ok_or_else(|| {
            format!("{position} carries no length; the estimate needs one.")
        })?;
        let estimate = plan
            .estimate(duration)
            .map_err(|e| format!("{position}: {e}"))?;
        total_bytes += estimate.total_bytes;
        items.push(BatchItem { plan, estimate });
    }
    Ok(BatchEstimate {
        items,
        total_bytes,
    })
}

/// The free-space verdict for a delivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceVerdict {
    /// The bytes the delivery needs: the estimate plus the reserve.
    pub required_bytes: u64,
    /// The bytes the volume reports free.
    pub free_bytes: u64,
    /// The reserve the check held back.
    pub reserve_bytes: u64,
    /// Whether the volume carries the delivery.
    pub fits: bool,
    /// The bytes the volume is short by, zero when it fits.
    pub shortfall_bytes: u64,
}

/// Check a predicted delivery against the free space of a volume.
///
/// The requirement is the estimate plus the reserve; the reserve is held
/// back for the operating system and for other writers, and the estimate is
/// a prediction, so a delivery that fits with the reserve still has room
/// for the encoder's overshoot.
pub fn space_check(total_bytes: u64, free_bytes: u64, reserve_bytes: u64) -> R<SpaceVerdict> {
    let required_bytes = total_bytes
        .checked_add(reserve_bytes)
        .ok_or_else(|| "The required free space overflows a byte count.".to_owned())?;
    let fits = free_bytes >= required_bytes;
    Ok(SpaceVerdict {
        required_bytes,
        free_bytes,
        reserve_bytes,
        fits,
        shortfall_bytes: required_bytes.saturating_sub(free_bytes),
    })
}

/// The free bytes on the volume holding a path, or an honest error.
#[cfg(windows)]
fn free_space(path: &Path) -> R<u64> {
    disc_os_ffi::fs::available_disk_bytes(path)
        .ok_or_else(|| format!("The free space of {} cannot be read.", path.display()))
}

/// The free bytes on the volume holding a path, or an honest error.
#[cfg(not(windows))]
fn free_space(path: &Path) -> R<u64> {
    disc_os_ffi::fs::available_disk_bytes(path)
}

/// Check a predicted delivery against the volume holding `path`, the
/// destination the delivery is written to.
pub fn check_volume(path: &Path, total_bytes: u64, reserve_bytes: u64) -> R<SpaceVerdict> {
    space_check(total_bytes, free_space(path)?, reserve_bytes)
}
