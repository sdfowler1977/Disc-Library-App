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

use std::path::{Path, PathBuf};

/// The result a delivery plan reports with.
pub type R<T> = Result<T, String>;

/// What the probe read from a source file: the picture geometry, the frame
/// rate and the program length a delivery plan is selected against.
///
/// The plan is chosen against these numbers alone, so the same plan is
/// reached from the library, from the command line and from the served
/// bridge whether the probe was the media pipeline's or the intake's.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SourceProfile {
    /// The picture width in pictures.
    pub width: u32,
    /// The picture height in pictures.
    pub height: u32,
    /// The pixel aspect as a numerator and a denominator, when the probe
    /// read one.
    pub pixel_aspect: Option<(u32, u32)>,
    /// The frame rate as a numerator and a denominator, when the probe read
    /// one.
    pub frame_rate: Option<(u32, u32)>,
    /// The program length in seconds, when the probe read one.
    pub duration: Option<f64>,
}

/// The soundtrack settings a layout selects for the AAC encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioEncoderConfig {
    /// The sample rate in hertz.
    pub sample_rate: u32,
    /// The channel count.
    pub channels: u16,
    /// The soundtrack rate in kilobits per second.
    pub bitrate_kbps: u32,
}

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
    pub fn select(self, source: &SourceProfile, source_channels: u32) -> R<DeliveryPlan> {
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
        let aspect = w as f64 * par_n as f64 / h as f64 / par_d as f64;
        if !(0.25..=4.0).contains(&aspect) {
            return Err(format!(
                "Invalid display aspect {aspect:.3}:1; the pipeline carries aspects from a quarter to four."
            ));
        }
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
    pub fn encoder_config(&self) -> AudioEncoderConfig {
        AudioEncoderConfig {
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
    pub profile: SourceProfile,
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

/// Locate the nearest existing directory holding a planned destination path.
///
/// Walks upward from `path` so a planned output file or nested directory that
/// has not been created yet resolves to its existing parent volume, while
/// rejecting empty paths, paths under regular files, and nonexistent root
/// paths.
fn resolve_volume_directory(path: &Path) -> R<PathBuf> {
    if path.as_os_str().is_empty() {
        return Err("The destination path is empty.".into());
    }
    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("Cannot resolve the working directory: {e}"))?
            .join(path)
    };
    let mut current: &Path = candidate.as_path();
    let mut at_target = true;
    #[cfg(not(windows))]
    let mut climbed_from_missing = false;
    loop {
        match std::fs::metadata(current) {
            Ok(meta) if meta.is_dir() => {
                #[cfg(not(windows))]
                if climbed_from_missing && current.parent().is_none() {
                    return Err(format!(
                        "The destination {} has no existing parent directory.",
                        path.display()
                    ));
                }
                return Ok(current.to_path_buf());
            }
            Ok(_) if at_target => {
                let Some(parent) = current.parent() else {
                    return Err(format!(
                        "The destination {} has no parent directory.",
                        path.display()
                    ));
                };
                if parent == current || parent.as_os_str().is_empty() {
                    return Err(format!(
                        "The destination {} has no parent directory.",
                        path.display()
                    ));
                }
                current = parent;
                at_target = false;
            }
            Ok(_) => {
                return Err(format!(
                    "The destination {} sits beneath a regular file.",
                    path.display()
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let Some(parent) = current.parent() else {
                    return Err(format!(
                        "The destination {} has no existing volume directory.",
                        path.display()
                    ));
                };
                if parent == current || parent.as_os_str().is_empty() {
                    return Err(format!(
                        "The destination {} has no existing volume directory.",
                        path.display()
                    ));
                }
                current = parent;
                at_target = false;
                #[cfg(not(windows))]
                {
                    climbed_from_missing = true;
                }
            }
            Err(e) => {
                return Err(format!(
                    "The free space of {} cannot be read: {e}",
                    path.display()
                ));
            }
        }
    }
}

/// The free bytes on the volume holding a path, or an honest error.
#[cfg(windows)]
fn free_space(path: &Path) -> R<u64> {
    let dir = resolve_volume_directory(path)?;
    disc_os_ffi::fs::available_disk_bytes(&dir)
        .ok_or_else(|| format!("The free space of {} cannot be read.", path.display()))
}

/// The free bytes on the volume holding a path, or an honest error.
#[cfg(not(windows))]
fn free_space(path: &Path) -> R<u64> {
    let dir = resolve_volume_directory(path)?;
    disc_os_ffi::fs::available_disk_bytes(&dir)
}

/// Check a predicted delivery against the volume holding `path`, the
/// destination the delivery is written to.
pub fn check_volume(path: &Path, total_bytes: u64, reserve_bytes: u64) -> R<SpaceVerdict> {
    space_check(total_bytes, free_space(path)?, reserve_bytes)
}

/// The command line the delivery plan is published with: the request its
/// arguments carry, which the plan answers.
///
/// The plan is named as `--delivery-profiles <action> <paths>`. The action
/// may be left out, and the paths alone plan the delivery the profile the
/// settings hold selects.
pub fn request(a: &[String]) -> R<Option<String>> {
    if a.get(1).map(String::as_str) != Some("--delivery-profiles") {
        return Ok(None);
    }
    crate::intake_cli::build("delivery_profiles", &a[2..]).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(width: u32, height: u32) -> SourceProfile {
        SourceProfile {
            width,
            height,
            pixel_aspect: None,
            frame_rate: Some((24_000, 1_001)),
            duration: Some(3_600.0),
        }
    }

    fn batch_source(width: u32, height: u32, duration: Option<f64>) -> BatchSource {
        let mut profile = source(width, height);
        profile.frame_rate = Some((24, 1));
        profile.duration = duration;
        BatchSource {
            profile,
            channels: 2,
        }
    }

    #[test]
    fn the_catalog_holds_the_five_profiles() {
        assert_eq!(PlaybackProfile::ALL.len(), 5);
        let mut ids: Vec<&str> = PlaybackProfile::ALL.iter().map(|p| p.id()).collect();
        let mut labels: Vec<&str> = PlaybackProfile::ALL.iter().map(|p| p.label()).collect();
        ids.sort_unstable();
        labels.sort_unstable();
        ids.dedup();
        labels.dedup();
        assert_eq!(ids.len(), 5, "the profile ids must be unique");
        assert_eq!(labels.len(), 5, "the profile labels must be unique");
    }

    #[test]
    fn every_id_resolves_back_to_its_profile() {
        for profile in PlaybackProfile::ALL {
            assert_eq!(PlaybackProfile::from_id(profile.id()), Some(profile));
        }
    }

    #[test]
    fn an_unknown_id_resolves_to_nothing() {
        assert_eq!(PlaybackProfile::from_id("no-such-profile"), None);
        assert_eq!(PlaybackProfile::from_id(""), None);
        assert_eq!(PlaybackProfile::from_id("ARCHIVAL-MASTER"), None);
    }

    #[test]
    fn the_profile_names_are_the_published_labels() {
        let published = [
            ("archival-master", "Archival Master"),
            ("home-theater-4k-hdr", "Home Theater 4K HDR"),
            ("living-room-1080p", "Living Room 1080p"),
            ("portable", "Portable"),
            ("8k-ready", "8K Ready"),
        ];
        for (profile, (id, label)) in PlaybackProfile::ALL.iter().zip(published) {
            assert_eq!(profile.id(), id);
            assert_eq!(profile.label(), label);
        }
    }

    #[test]
    fn archival_keeps_the_source_picture() {
        assert_eq!(PlaybackProfile::ArchivalMaster.target_height(480), 480);
        assert_eq!(PlaybackProfile::ArchivalMaster.target_height(2_160), 2_160);
        assert_eq!(PlaybackProfile::ArchivalMaster.target_height(4_320), 4_320);
    }

    #[test]
    fn the_delivery_profiles_cap_at_their_picture_height() {
        assert_eq!(
            PlaybackProfile::HomeTheater4kHdr.target_height(4_320),
            2_160
        );
        assert_eq!(
            PlaybackProfile::HomeTheater4kHdr.target_height(1_080),
            1_080
        );
        assert_eq!(PlaybackProfile::LivingRoom1080p.target_height(2_160), 1_080);
        assert_eq!(PlaybackProfile::LivingRoom1080p.target_height(480), 480);
        assert_eq!(PlaybackProfile::Portable.target_height(2_160), 720);
        assert_eq!(PlaybackProfile::Portable.target_height(480), 480);
        assert_eq!(PlaybackProfile::EightKReady.target_height(480), 4_320);
        assert_eq!(PlaybackProfile::EightKReady.target_height(4_320), 4_320);
    }

    #[test]
    fn select_produces_the_expected_geometry() {
        let src = source(3_840, 2_160);
        let ht = PlaybackProfile::HomeTheater4kHdr.select(&src, 2).unwrap();
        assert_eq!((ht.width, ht.height), (3_840, 2_160));
        let lr = PlaybackProfile::LivingRoom1080p.select(&src, 2).unwrap();
        assert_eq!((lr.width, lr.height), (1_920, 1_080));
        let portable = PlaybackProfile::Portable.select(&src, 2).unwrap();
        assert_eq!((portable.width, portable.height), (1_280, 720));
        let eight_k = PlaybackProfile::EightKReady.select(&src, 2).unwrap();
        assert_eq!((eight_k.width, eight_k.height), (7_680, 4_320));
        let archival = PlaybackProfile::ArchivalMaster.select(&src, 2).unwrap();
        assert_eq!((archival.width, archival.height), (3_840, 2_160));
    }

    #[test]
    fn the_delivery_profiles_never_scale_up() {
        let src = source(1_920, 1_080);
        let ht = PlaybackProfile::HomeTheater4kHdr.select(&src, 2).unwrap();
        assert_eq!((ht.width, ht.height), (1_920, 1_080));
        let lr = PlaybackProfile::LivingRoom1080p.select(&src, 2).unwrap();
        assert_eq!((lr.width, lr.height), (1_920, 1_080));
        let portable = PlaybackProfile::Portable.select(&src, 2).unwrap();
        assert_eq!((portable.width, portable.height), (1_280, 720));
    }

    #[test]
    fn a_wide_picture_is_delivered_inside_the_sixteen_by_nine_budget() {
        // A 2.35:1 picture: the cap holds the width at sixteen ninths of
        // the target height and the height shrinks with the aspect, so the
        // delivered picture keeps the source aspect.
        let src = source(2_350, 1_000);
        let plan = PlaybackProfile::LivingRoom1080p.select(&src, 2).unwrap();
        assert_eq!(plan.width, 1_778);
        assert_eq!(plan.height, 756);
        let delivered = plan.width as f64 / plan.height as f64;
        assert!(
            (delivered - 2.35).abs() < 0.01,
            "the delivered aspect {delivered} must stay at the source aspect"
        );
    }

    #[test]
    fn an_anamorphic_source_is_shaped_by_its_pixel_aspect() {
        // A 4:3 picture at a 2:1 pixel carries a 3:1 display aspect.
        let mut src = source(720, 480);
        src.pixel_aspect = Some((2, 1));
        let plan = PlaybackProfile::LivingRoom1080p.select(&src, 2).unwrap();
        assert_eq!((plan.width, plan.height), (854, 284));
    }

    #[test]
    fn an_out_of_range_picture_is_refused() {
        let small = source(8, 480);
        assert!(PlaybackProfile::Portable.select(&small, 2).is_err());
        let wide = source(10_000, 1_080);
        assert!(PlaybackProfile::LivingRoom1080p.select(&wide, 2).is_err());
        let tall = source(1_920, 5_000);
        assert!(PlaybackProfile::ArchivalMaster.select(&tall, 2).is_err());
        // The bounds themselves are carried.
        assert!(PlaybackProfile::Portable.select(&source(4_000, 1_000), 2).is_ok());
        assert!(PlaybackProfile::Portable.select(&source(250, 1_000), 2).is_ok());
    }

    #[test]
    fn a_missing_frame_rate_falls_back_to_the_film_rate() {
        let mut src = source(1_920, 1_080);
        src.frame_rate = None;
        let plan = PlaybackProfile::LivingRoom1080p.select(&src, 2).unwrap();
        assert_eq!(plan.frame_rate, (24_000, 1_001));
    }

    #[test]
    fn a_reported_frame_rate_is_carried() {
        let mut src = source(1_920, 1_080);
        src.frame_rate = Some((30_000, 1_001));
        let plan = PlaybackProfile::LivingRoom1080p.select(&src, 2).unwrap();
        assert_eq!(plan.frame_rate, (30_000, 1_001));
        assert!((plan.frames_per_second() - 29.97).abs() < 0.01);
    }

    #[test]
    fn a_malformed_frame_rate_is_refused() {
        let mut src = source(1_920, 1_080);
        src.frame_rate = Some((0, 1_001));
        assert!(PlaybackProfile::Portable.select(&src, 2).is_err());
        src.frame_rate = Some((60_000, 0));
        assert!(PlaybackProfile::Portable.select(&src, 2).is_err());
        // 240 pictures per second, past the published bound.
        src.frame_rate = Some((240_000, 1_001));
        assert!(PlaybackProfile::Portable.select(&src, 2).is_err());
    }

    #[test]
    fn the_ladder_is_monotonic_in_picture_height() {
        for profile in PlaybackProfile::ALL {
            let rates: Vec<u32> = [480, 720, 1_080, 2_160, 4_320]
                .iter()
                .map(|&h| video_kbps(profile, h, 24.0))
                .collect();
            for pair in rates.windows(2) {
                assert!(
                    pair[0] <= pair[1],
                    "{} must not fall as the picture grows: {rates:?}",
                    profile.id()
                );
            }
        }
    }

    #[test]
    fn the_profiles_rank_in_fidelity_order_in_every_band() {
        for max in [480, 720, 1_080, 2_160, 4_320] {
            let rate = |p: PlaybackProfile| video_kbps(p, max, 24.0);
            assert!(
                rate(PlaybackProfile::ArchivalMaster) >= rate(PlaybackProfile::EightKReady),
                "band {max}: archival must carry at least the 8K rate"
            );
            assert!(
                rate(PlaybackProfile::EightKReady) >= rate(PlaybackProfile::HomeTheater4kHdr),
                "band {max}: 8K must carry at least the home theater rate"
            );
            assert!(
                rate(PlaybackProfile::HomeTheater4kHdr) >= rate(PlaybackProfile::LivingRoom1080p),
                "band {max}: home theater must carry at least the living room rate"
            );
            assert!(
                rate(PlaybackProfile::LivingRoom1080p) >= rate(PlaybackProfile::Portable),
                "band {max}: living room must carry at least the portable rate"
            );
        }
    }

    #[test]
    fn the_published_rates_land_on_the_quality_ladder() {
        // At the heights the quality settings publish, the Archival, Home
        // Theater and Living Room columns land on the maximum, high and
        // normal picture rates of that ladder.
        assert_eq!(video_kbps(PlaybackProfile::ArchivalMaster, 720, 24.0), 12_000);
        assert_eq!(video_kbps(PlaybackProfile::HomeTheater4kHdr, 720, 24.0), 8_000);
        assert_eq!(video_kbps(PlaybackProfile::LivingRoom1080p, 720, 24.0), 5_500);
        assert_eq!(video_kbps(PlaybackProfile::ArchivalMaster, 1_080, 24.0), 20_000);
        assert_eq!(video_kbps(PlaybackProfile::HomeTheater4kHdr, 1_080, 24.0), 14_000);
        assert_eq!(video_kbps(PlaybackProfile::LivingRoom1080p, 1_080, 24.0), 10_000);
        assert_eq!(video_kbps(PlaybackProfile::ArchivalMaster, 2_160, 24.0), 60_000);
        assert_eq!(video_kbps(PlaybackProfile::HomeTheater4kHdr, 2_160, 24.0), 45_000);
    }

    #[test]
    fn the_frame_rate_factor_scales_the_rate() {
        let base = video_kbps(PlaybackProfile::LivingRoom1080p, 1_080, 24.0);
        assert_eq!(base, 10_000, "the film rate carries the published rate");
        let sixty = video_kbps(PlaybackProfile::LivingRoom1080p, 1_080, 60.0);
        assert!(sixty > base, "a faster program must carry a higher rate");
        let slow = video_kbps(PlaybackProfile::LivingRoom1080p, 1_080, 8.0);
        assert!(slow < base, "a slower program must carry a lower rate");
        assert_eq!(slow, 7_500, "the factor is bounded at 0.75");
        let fast = video_kbps(PlaybackProfile::LivingRoom1080p, 1_080, 400.0);
        assert_eq!(fast, 25_000, "the factor is bounded at 2.5");
    }

    #[test]
    fn a_height_above_the_top_band_uses_the_top_band() {
        assert_eq!(
            video_kbps(PlaybackProfile::ArchivalMaster, 8_000, 24.0),
            video_kbps(PlaybackProfile::ArchivalMaster, 4_320, 24.0)
        );
    }

    #[test]
    fn the_gop_matches_the_profile_interval() {
        let fps = 24_000.0 / 1_001.0;
        for profile in PlaybackProfile::ALL {
            let gop = GopStructure::for_profile(profile, fps);
            let expected = (profile.gop_seconds() as f64 * fps).round() as u32;
            assert_eq!(gop.interval_frames, expected, "{}", profile.id());
        }
        // The archival interval is the longest and the portable the
        // shortest.
        let archival = GopStructure::for_profile(PlaybackProfile::ArchivalMaster, fps);
        let home_theater = GopStructure::for_profile(PlaybackProfile::HomeTheater4kHdr, fps);
        let living_room = GopStructure::for_profile(PlaybackProfile::LivingRoom1080p, fps);
        let portable = GopStructure::for_profile(PlaybackProfile::Portable, fps);
        assert!(archival.interval_frames > home_theater.interval_frames);
        assert!(home_theater.interval_frames > living_room.interval_frames);
        assert!(living_room.interval_frames > portable.interval_frames);
    }

    #[test]
    fn a_slow_frame_rate_still_yields_one_picture() {
        let gop = GopStructure::for_profile(PlaybackProfile::Portable, 0.4);
        assert_eq!(gop.interval_frames, 1);
    }

    #[test]
    fn the_keyframe_count_counts_the_first_picture() {
        let gop = GopStructure { interval_frames: 48 };
        // A ten minute program at 24 pictures per second carries 14400
        // pictures and 300 key frames, counting the first.
        assert_eq!(gop.keyframe_count(600.0, 24.0), 300);
        // A program shorter than one interval carries its first picture.
        assert_eq!(gop.keyframe_count(1.0, 24.0), 1);
    }

    #[test]
    fn a_six_channel_source_gets_the_surround_layout() {
        for profile in [
            PlaybackProfile::ArchivalMaster,
            PlaybackProfile::HomeTheater4kHdr,
            PlaybackProfile::LivingRoom1080p,
            PlaybackProfile::EightKReady,
        ] {
            let layout = select_audio(profile, 6);
            assert_eq!(layout.name, "surround-5-1", "{}", profile.id());
            assert_eq!(layout.channels, 6);
            assert_eq!(layout.codec, "aac");
            assert_eq!(layout.sample_rate_hz, 48_000);
        }
        // The portable profile always delivers stereo.
        let portable = select_audio(PlaybackProfile::Portable, 6);
        assert_eq!(portable.name, "stereo");
        assert_eq!(portable.channels, 2);
    }

    #[test]
    fn a_fewer_channel_source_stays_stereo() {
        for channels in [0, 1, 2, 3, 4, 5] {
            for profile in PlaybackProfile::ALL {
                let layout = select_audio(profile, channels);
                assert_eq!(layout.name, "stereo", "{} at {channels} channels", profile.id());
                assert_eq!(layout.channels, 2);
            }
        }
    }

    #[test]
    fn the_audio_rates_rank_with_the_profiles() {
        let rate = |p: PlaybackProfile, ch: u32| select_audio(p, ch).bitrate_kbps;
        assert!(rate(PlaybackProfile::ArchivalMaster, 6) > rate(PlaybackProfile::EightKReady, 6));
        assert!(rate(PlaybackProfile::EightKReady, 6) > rate(PlaybackProfile::HomeTheater4kHdr, 6));
        assert!(rate(PlaybackProfile::HomeTheater4kHdr, 6) > rate(PlaybackProfile::LivingRoom1080p, 6));
        assert!(rate(PlaybackProfile::LivingRoom1080p, 6) > rate(PlaybackProfile::Portable, 6));
        assert!(rate(PlaybackProfile::ArchivalMaster, 2) > rate(PlaybackProfile::EightKReady, 2));
        assert!(rate(PlaybackProfile::EightKReady, 2) > rate(PlaybackProfile::HomeTheater4kHdr, 2));
        assert!(rate(PlaybackProfile::HomeTheater4kHdr, 2) > rate(PlaybackProfile::LivingRoom1080p, 2));
        assert!(rate(PlaybackProfile::LivingRoom1080p, 2) > rate(PlaybackProfile::Portable, 2));
    }

    #[test]
    fn the_layout_maps_to_the_encoder_configuration() {
        let layout = select_audio(PlaybackProfile::HomeTheater4kHdr, 6);
        let config = layout.encoder_config();
        assert_eq!(config.sample_rate, 48_000);
        assert_eq!(config.channels, 6);
        assert_eq!(config.bitrate_kbps, 512);
    }

    #[test]
    fn the_estimate_matches_the_published_rates() {
        let mut src = source(1_920, 1_080);
        src.frame_rate = Some((24, 1));
        let plan = PlaybackProfile::LivingRoom1080p.select(&src, 2).unwrap();
        // 1080p with a two channel source: 10000 kb/s video, 192 kb/s
        // audio, a two second interval (the neutral factor) over one
        // minute.
        let estimate = plan.estimate(60.0).unwrap();
        let video = 10_000u64 * 125 * 60;
        let audio = 192u64 * 125 * 60;
        let overhead = (video + audio) / 100;
        assert_eq!(estimate.video_bytes, video);
        assert_eq!(estimate.audio_bytes, audio);
        assert_eq!(estimate.overhead_bytes, overhead);
        assert_eq!(estimate.total_bytes, video + audio + overhead);
        assert_eq!(estimate.duration_seconds, 60.0);
    }

    #[test]
    fn the_estimate_grows_with_the_program_length() {
        let mut src = source(1_920, 1_080);
        src.frame_rate = Some((24, 1));
        let plan = PlaybackProfile::LivingRoom1080p.select(&src, 2).unwrap();
        let one = plan.estimate(60.0).unwrap();
        let two = plan.estimate(120.0).unwrap();
        assert_eq!(two.total_bytes, 2 * one.total_bytes);
        assert_eq!(two.video_bytes, 2 * one.video_bytes);
        assert_eq!(two.audio_bytes, 2 * one.audio_bytes);
    }

    #[test]
    fn a_short_interval_raises_the_estimate_and_a_long_one_lowers_it() {
        let mut src = source(1_920, 1_080);
        src.frame_rate = Some((24, 1));
        let base = PlaybackProfile::LivingRoom1080p.select(&src, 2).unwrap();
        let mut short = base.clone();
        short.gop = GopStructure { interval_frames: 24 };
        let mut long = base.clone();
        long.gop = GopStructure { interval_frames: 240 };
        let b = base.estimate(60.0).unwrap();
        let s = short.estimate(60.0).unwrap();
        let l = long.estimate(60.0).unwrap();
        assert!(s.video_bytes > b.video_bytes);
        assert!(l.video_bytes < b.video_bytes);
        // The factor is held inside its spread: one second raises by at
        // most ten percent and ten seconds lowers by at most ten.
        assert!(s.video_bytes <= (b.video_bytes as f64 * 1.10).round() as u64);
        assert!(l.video_bytes >= (b.video_bytes as f64 * 0.90).round() as u64);
        // The soundtrack does not move with the interval.
        assert_eq!(s.audio_bytes, b.audio_bytes);
        assert_eq!(l.audio_bytes, b.audio_bytes);
    }

    #[test]
    fn an_unsupported_program_length_is_refused() {
        let mut src = source(1_920, 1_080);
        src.frame_rate = Some((24, 1));
        let plan = PlaybackProfile::Portable.select(&src, 2).unwrap();
        assert!(plan.estimate(0.0).is_err());
        assert!(plan.estimate(-1.0).is_err());
        assert!(plan.estimate(f64::NAN).is_err());
        assert!(plan.estimate(f64::INFINITY).is_err());
        assert!(plan.estimate(100_001.0).is_err());
        assert!(plan.estimate(100_000.0).is_ok());
    }

    #[test]
    fn the_estimate_of_a_long_program_stays_within_a_byte_count() {
        let mut src = source(7_680, 4_320);
        src.frame_rate = Some((24, 1));
        let plan = PlaybackProfile::ArchivalMaster.select(&src, 6).unwrap();
        let estimate = plan.estimate(100_000.0).unwrap();
        // 200000 kb/s video at a ten second interval, 768 kb/s audio.
        let video = (200_000f64 * 125.0 * 100_000.0 * 0.96).round() as u64;
        let audio = 768u64 * 125 * 100_000;
        assert_eq!(estimate.video_bytes, video);
        assert_eq!(estimate.audio_bytes, audio);
        assert_eq!(estimate.total_bytes, video + audio + (video + audio) / 100);
    }

    #[test]
    fn the_check_refuses_what_the_volume_cannot_hold() {
        let verdict = space_check(1_000, 1_500, 600).unwrap();
        assert_eq!(verdict.required_bytes, 1_600);
        assert!(!verdict.fits);
        assert_eq!(verdict.shortfall_bytes, 100);
        assert_eq!(verdict.free_bytes, 1_500);
        assert_eq!(verdict.reserve_bytes, 600);
    }

    #[test]
    fn the_check_accepts_what_fits() {
        // Free space equal to the requirement carries the delivery.
        let exact = space_check(1_000, 1_600, 600).unwrap();
        assert!(exact.fits);
        assert_eq!(exact.shortfall_bytes, 0);
        // One byte short does not.
        let short = space_check(1_000, 1_599, 600).unwrap();
        assert!(!short.fits);
        assert_eq!(short.shortfall_bytes, 1);
    }

    #[test]
    fn an_overflowing_requirement_is_refused() {
        assert!(space_check(u64::MAX, 0, 1).is_err());
    }

    #[test]
    fn check_volume_reads_the_volume_it_is_given() {
        let path = std::env::temp_dir();
        let verdict = check_volume(&path, 0, 0).unwrap();
        assert!(verdict.fits);
        assert_eq!(verdict.shortfall_bytes, 0);
        let huge = check_volume(&path, u64::MAX / 2, 0).unwrap();
        assert!(!huge.fits);
        assert!(huge.shortfall_bytes > 0);
        // The verdict is consistent with the bytes it reports.
        assert_eq!(verdict.fits, verdict.free_bytes >= verdict.required_bytes);
    }

    #[test]
    fn check_volume_accepts_planned_nonexistent_output_paths_and_rejects_invalid_roots() {
        let base = std::env::temp_dir().join(format!(
            "disc-delivery-space-check-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&base).unwrap();

        // Planned non-existent file inside an existing directory succeeds.
        let planned_file = base.join("not-yet-created.mp4");
        assert!(!planned_file.exists());
        let verdict = check_volume(&planned_file, 1_024, 0).unwrap();
        assert!(verdict.fits);
        assert!(verdict.free_bytes > 0);

        // Planned nested non-existent subdirectories under an existing directory succeed.
        let nested_planned = base.join("nested").join("deeper").join("not-yet-created.mp4");
        assert!(!nested_planned.exists());
        let nested_verdict = check_volume(&nested_planned, 1_024, 0).unwrap();
        assert!(nested_verdict.fits);
        assert!(nested_verdict.free_bytes > 0);

        // Existing regular file succeeds, while a path beneath a regular file is rejected.
        let existing_file = base.join("existing.mp4");
        std::fs::write(&existing_file, b"placeholder").unwrap();
        assert!(check_volume(&existing_file, 1_024, 0).is_ok());
        assert!(check_volume(&existing_file.join("child.mp4"), 1_024, 0).is_err());

        // Empty destination path and nonexistent root paths are rejected.
        assert!(check_volume(Path::new(""), 1_024, 0).is_err());
        #[cfg(not(windows))]
        {
            assert!(
                check_volume(
                    Path::new("/definitely-nonexistent-volume-root-4307295/out.mp4"),
                    1_024,
                    0
                )
                .is_err()
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn the_batch_estimate_totals_every_source() {
        let sources = vec![
            batch_source(1_920, 1_080, Some(60.0)),
            batch_source(3_840, 2_160, Some(120.0)),
        ];
        let batch = estimate_batch(PlaybackProfile::LivingRoom1080p, &sources).unwrap();
        assert_eq!(batch.items.len(), 2);
        let sum: u64 = batch.items.iter().map(|i| i.estimate.total_bytes).sum();
        assert_eq!(batch.total_bytes, sum);
        assert!(batch.total_bytes > 0);
        // Both sources are delivered at the living room picture height.
        for item in &batch.items {
            assert_eq!(item.plan.height, 1_080);
            assert_eq!(item.plan.profile, PlaybackProfile::LivingRoom1080p);
        }
    }

    #[test]
    fn an_empty_batch_totals_zero() {
        let batch = estimate_batch(PlaybackProfile::Portable, &[]).unwrap();
        assert_eq!(batch.total_bytes, 0);
        assert!(batch.items.is_empty());
    }

    #[test]
    fn a_source_without_a_length_stops_the_batch() {
        let sources = vec![
            batch_source(1_920, 1_080, Some(60.0)),
            batch_source(1_920, 1_080, None),
        ];
        let err = estimate_batch(PlaybackProfile::LivingRoom1080p, &sources).unwrap_err();
        assert!(err.contains("Source 2 of the batch"), "{err}");
    }

    #[test]
    fn an_unsupported_source_stops_the_batch() {
        let sources = vec![batch_source(8, 8, Some(60.0))];
        let err = estimate_batch(PlaybackProfile::Portable, &sources).unwrap_err();
        assert!(err.contains("Source 1 of the batch"), "{err}");
    }

    #[test]
    fn a_batch_is_planned_estimated_and_checked_against_the_volume() {
        let sources = vec![batch_source(1_920, 1_080, Some(3_600.0))];
        let batch = estimate_batch(PlaybackProfile::LivingRoom1080p, &sources).unwrap();
        let verdict = check_volume(&std::env::temp_dir(), batch.total_bytes, 64 << 20).unwrap();
        assert!(verdict.fits, "the estimate must fit the volume: {verdict:?}");
        assert_eq!(verdict.required_bytes, batch.total_bytes + (64 << 20));
    }

    /// The product source holds no command and no unsafe: the purity check
    /// every module of the crate carries.
    #[test]
    fn the_module_starts_no_external_program_and_holds_no_unsafe() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/delivery_profiles.rs");
        let text = std::fs::read_to_string(path).expect("read the module source");
        let marker = "#[cfg(test)]";
        let cut = text.find(marker).expect("the test module marker");
        let product = &text[..cut];
        assert!(
            !product.contains("Command"),
            "the product source must not name a command"
        );
        assert!(
            !product.contains("unsafe {"),
            "the product source must hold no unsafe block"
        );
        assert!(
            !product.contains("std::process"),
            "the product source must not start a process"
        );
    }
}