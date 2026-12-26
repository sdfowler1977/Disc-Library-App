//! Delivery presets for export: the target a finished file is delivered
//! for, the encoder settings each target selects, the runtime overrides that
//! extend the catalog, and the exact prediction of the bitrate, size,
//! picture group and soundtrack a delivery carries.
//!
//! Nine presets are published across the six delivery categories. Archival
//! Master keeps a full picture for the archive. Broadcast Mastering delivers
//! a broadcast picture. VOD Upload 1080p and Live Broadcast 1080p60 deliver
//! the picture, the rate, the picture group and the soundtrack suited to
//! video-on-demand uploads and live streaming ingest. Web Streaming delivers
//! a picture for network playback. Mobile Playback delivers a small picture
//! for handheld devices. Optical Disc carries one preset per disc format, a
//! DVD and a Blu-ray, because the two formats share no picture rate, codec
//! or soundtrack limit. Editing Intermediate delivers an all-intra picture
//! for the edit suite. Each preset selects a picture geometry, a frame rate,
//! a video codec and rate, a picture group interval and a soundtrack layout.
//!
//! The catalog extends at runtime: a preset is added or replaced by its
//! identifier, and any field of any preset is overridden from the command
//! line or from a JSON file. Nothing here caps a bitrate, a frame rate or a
//! picture size: an override above a disc's published limits is carried in
//! the catalog and reported by the compatibility estimator rather than
//! refused. The estimator answers the playback and free-space questions
//! before an encode starts: the predicted size of a program of a given
//! length, and whether the delivery's bitrate, size, picture group and
//! soundtrack fit the target they are delivered to.
//!
//! The JSON export carries the product's readable format marker and nothing
//! else: no host, no user, no creation date, no path — the export names the
//! work and nothing that made it. Nothing here starts a program and nothing
//! here holds unsafe code: the catalog and the estimates are data and
//! arithmetic.

use serde_json::{json, Value};

pub type R<T> = Result<T, String>;

/// The readable format marker every delivery preset file carries.
pub const FORMAT_MARKER: &str = "disc-delivery-presets";

/// The fields that may be persisted as saved defaults for `delivery_presets`.
/// Request-specific fields (`action`, `preset`, `file`, `output`, `overwrite`)
/// belong to individual invocations and are rejected by both persistence
/// validation and runtime default loading through this shared allowlist.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &["catalog", "overrides", "duration_seconds"];

/// Maximum catalog file size accepted by `import`, in bytes (16 MiB).
pub const MAX_IMPORT_BYTES: u64 = 16 * 1024 * 1024;

/// Exact value of `2^64` in `f64`; any finite floating-point count at or above
/// this threshold cannot fit in `u64`.
const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;

/// One picture rate, carried as an exact rational so that 24000 over 1001
/// is never confused with a rounded 23.976.
#[derive(Debug, Clone, Copy, Eq)]
pub struct FrameRate {
    /// The numerator of the rate, in pictures.
    pub numerator: u32,
    /// The denominator of the rate, in seconds.
    pub denominator: u32,
}

impl FrameRate {
    /// The rate of `numerator` pictures per `denominator` seconds.
    pub const fn new(numerator: u32, denominator: u32) -> Self {
        Self { numerator, denominator }
    }

    /// The rate as a pictures-per-second count.
    pub fn frames_per_second(self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }

    /// The rate as the text `numerator/denominator`, the form the command
    /// line and the JSON file both carry it in.
    pub fn to_text(self) -> String {
        format!("{}/{}", self.numerator, self.denominator)
    }

    /// Read a rate from its `numerator/denominator` text. Both parts must be
    /// digit runs and both must be positive; a malformed rate is refused
    /// rather than guessed at.
    pub fn parse(text: &str) -> R<Self> {
        let parts: Vec<&str> = text.split('/').collect();
        if parts.len() != 2
            || !parts[0].bytes().all(|b| b.is_ascii_digit())
            || !parts[1].bytes().all(|b| b.is_ascii_digit())
        {
            return Err(format!(
                "The frame rate {text:?} is not a rate; a rate carries the form numerator/denominator."
            ));
        }
        let numerator = parts[0].parse::<u32>().map_err(|_| {
            format!("The frame rate {text:?} carries a numerator too large for a picture rate.")
        })?;
        let denominator = parts[1].parse::<u32>().map_err(|_| {
            format!("The frame rate {text:?} carries a denominator too large for a picture rate.")
        })?;
        if numerator == 0 || denominator == 0 {
            return Err(format!(
                "The frame rate {text:?} carries a zero part; a rate needs a positive numerator and denominator."
            ));
        }
        Ok(Self { numerator, denominator })
    }
}

/// Two rates are equal when they name the same rational rate, so that
/// 48000 over 2002 equals 24000 over 1001.
impl PartialEq for FrameRate {
    fn eq(&self, other: &Self) -> bool {
        (self.numerator as u64) * (other.denominator as u64) == (other.numerator as u64) * (self.denominator as u64)
    }
}

/// The picture a delivery encodes: the geometry, the frame rate, the codec,
/// the video rate in bits per second, and the picture group interval in
/// seconds.
///
/// No field carries a ceiling: a width, a height, a frame rate and a bitrate
/// are only as large as the user asks for. A value above a disc's published
/// limits is reported by the compatibility estimator, not refused.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoSpec {
    /// The delivered picture width, in pictures.
    pub width: u32,
    /// The delivered picture height, in pictures.
    pub height: u32,
    /// The frame rate the delivery encodes at.
    pub frame_rate: FrameRate,
    /// The video codec the delivery encodes with.
    pub codec: String,
    /// The video rate in bits per second.
    pub bitrate_bps: u64,
    /// The picture group interval in seconds: the distance between two key
    /// frames at the delivery's frame rate.
    pub gop_seconds: f64,
}

/// The soundtrack a delivery encodes: the codec, the channel count, the
/// sample rate in hertz and the soundtrack rate in bits per second.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioSpec {
    /// The soundtrack codec the delivery encodes with.
    pub codec: String,
    /// The number of soundtrack channels.
    pub channels: u32,
    /// The soundtrack sample rate in hertz.
    pub sample_rate_hz: u32,
    /// The soundtrack rate in bits per second.
    pub bitrate_bps: u64,
}

/// The target a delivery is made for. A file target carries any delivery;
/// the optical disc targets publish the limits their formats carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryTarget {
    /// A file on a volume: no published limit.
    File,
    /// A DVD-Video title.
    Dvd,
    /// An HD Blu-ray (BD-ROM) title.
    Bluray,
    /// An Ultra HD Blu-ray (UHD-BD) title.
    BlurayUhd,
}

impl DeliveryTarget {
    /// The stable identifier of the target, for persistence and interchange.
    pub fn id(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Dvd => "dvd",
            Self::Bluray => "bluray",
            Self::BlurayUhd => "bluray-uhd",
        }
    }

    /// The name of the target as it is shown.
    pub fn label(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Dvd => "DVD-Video",
            Self::Bluray => "Blu-ray",
            Self::BlurayUhd => "Ultra HD Blu-ray",
        }
    }

    /// The target an identifier names, or None when no target carries it.
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "file" => Some(Self::File),
            "dvd" => Some(Self::Dvd),
            "bluray" => Some(Self::Bluray),
            "bluray-uhd" => Some(Self::BlurayUhd),
            _ => None,
        }
    }

    /// The maximum picture group length in frames published by the target for
    /// a concrete video stream. BD-ROM and Ultra HD Blu-ray bound the GOP to
    /// 1 second above 15 Mbit/s and 2 seconds at or below 15 Mbit/s.
    pub fn max_gop_frames_for(self, video: &VideoSpec) -> Option<u64> {
        match self {
            Self::File | Self::Dvd => self.spec().max_gop_frames,
            Self::Bluray | Self::BlurayUhd => {
                let max_seconds = if video.bitrate_bps > 15_000_000 {
                    1.0
                } else {
                    2.0
                };
                let frames = (max_seconds * video.frame_rate.frames_per_second())
                    .round()
                    .max(1.0);
                if frames.is_finite() && frames < TWO_POW_64 {
                    Some(frames as u64)
                } else {
                    Some(u64::MAX)
                }
            }
        }
    }

    /// The published limits of the target.
    pub fn spec(self) -> TargetSpec {
        match self {
            // The limits a DVD-Video title carries: the highest video rate,
            // 9.8 megabits per second, and 10.08 megabits per second
            // multiplexed with the soundtrack; the highest picture, 720 by
            // 576; the three picture rates; the six channels and the 1536
            // kilobit soundtrack rate; the longest picture group, 18
            // pictures; and the 4.7 and 8.5 gigabyte stocks.
            Self::Dvd => TargetSpec {
                max_video_bitrate_bps: Some(9_800_000),
                max_muxed_bitrate_bps: Some(10_080_000),
                max_width: Some(720),
                max_height: Some(576),
                frame_rates: Some(&DVD_FRAME_RATES),
                max_audio_channels: Some(6),
                max_audio_bitrate_bps: Some(1_536_000),
                max_gop_frames: Some(18),
                disc_capacities_bytes: &[4_700_000_000, 8_500_000_000],
            },
            // The limits an HD Blu-ray (BD-ROM) title carries: 40 Mbit/s
            // primary video, 48 Mbit/s multiplexed transport stream, 1920 by
            // 1080 maximum picture, the six published HD picture rates, up to
            // 8 soundtrack channels and 27.648 Mbit/s LPCM, 1-second GOP
            // above 15 Mbit/s (2 seconds at or below 15 Mbit/s), and 25 and
            // 50 gigabyte disc stocks.
            Self::Bluray => TargetSpec {
                max_video_bitrate_bps: Some(40_000_000),
                max_muxed_bitrate_bps: Some(48_000_000),
                max_width: Some(1_920),
                max_height: Some(1_080),
                frame_rates: Some(&BLURAY_FRAME_RATES),
                max_audio_channels: Some(8),
                max_audio_bitrate_bps: Some(27_648_000),
                max_gop_frames: Some(60),
                disc_capacities_bytes: &[25_000_000_000, 50_000_000_000],
            },
            // The limits an Ultra HD Blu-ray (UHD-BD) title carries: 108
            // Mbit/s primary video, 128 Mbit/s multiplexed transport stream,
            // 3840 by 2160 maximum picture, the six progressive UHD picture
            // rates, up to 8 soundtrack channels and 27.648 Mbit/s LPCM,
            // 1-second GOP above 15 Mbit/s (2 seconds at or below 15 Mbit/s),
            // and 66 and 100 gigabyte disc stocks.
            Self::BlurayUhd => TargetSpec {
                max_video_bitrate_bps: Some(108_000_000),
                max_muxed_bitrate_bps: Some(128_000_000),
                max_width: Some(3_840),
                max_height: Some(2_160),
                frame_rates: Some(&BLURAY_UHD_FRAME_RATES),
                max_audio_channels: Some(8),
                max_audio_bitrate_bps: Some(27_648_000),
                max_gop_frames: Some(60),
                disc_capacities_bytes: &[66_000_000_000, 100_000_000_000],
            },
            // A file target publishes no limit: any bitrate, any picture,
            // any rate and any length.
            Self::File => TargetSpec {
                max_video_bitrate_bps: None,
                max_muxed_bitrate_bps: None,
                max_width: None,
                max_height: None,
                frame_rates: None,
                max_audio_channels: None,
                max_audio_bitrate_bps: None,
                max_gop_frames: None,
                disc_capacities_bytes: &[],
            },
        }
    }
}

/// The picture rates a DVD-Video title carries: the film rate, the field
/// rate and the field rate of the alternate color system.
const DVD_FRAME_RATES: [FrameRate; 3] = [
    FrameRate::new(24_000, 1_001),
    FrameRate::new(25, 1),
    FrameRate::new(30_000, 1_001),
];

/// The picture rates an HD Blu-ray title carries.
const BLURAY_FRAME_RATES: [FrameRate; 6] = [
    FrameRate::new(24_000, 1_001),
    FrameRate::new(24, 1),
    FrameRate::new(25, 1),
    FrameRate::new(30_000, 1_001),
    FrameRate::new(50, 1),
    FrameRate::new(60_000, 1_001),
];

/// The progressive picture rates an Ultra HD Blu-ray title carries.
const BLURAY_UHD_FRAME_RATES: [FrameRate; 6] = [
    FrameRate::new(24_000, 1_001),
    FrameRate::new(24, 1),
    FrameRate::new(25, 1),
    FrameRate::new(50, 1),
    FrameRate::new(60_000, 1_001),
    FrameRate::new(60, 1),
];

/// The published limits of one delivery target. A limit of None is a target
/// that publishes no limit: the estimator reports the absence of a limit
/// rather than inventing one, and a file target carries any delivery.
#[derive(Debug)]
pub struct TargetSpec {
    /// The highest video rate the target carries, in bits per second.
    pub max_video_bitrate_bps: Option<u64>,
    /// The highest rate the target carries multiplexed with the soundtrack,
    /// in bits per second.
    pub max_muxed_bitrate_bps: Option<u64>,
    /// The widest picture the target carries, in pictures.
    pub max_width: Option<u32>,
    /// The highest picture the target carries, in pictures.
    pub max_height: Option<u32>,
    /// The picture rates the target carries, or None when it publishes no
    /// rate limit.
    pub frame_rates: Option<&'static [FrameRate]>,
    /// The most soundtrack channels the target carries.
    pub max_audio_channels: Option<u32>,
    /// The highest soundtrack rate the target carries, in bits per second.
    pub max_audio_bitrate_bps: Option<u64>,
    /// The longest picture group the target carries, in pictures, or None
    /// when the target publishes no picture group limit.
    pub max_gop_frames: Option<u64>,
    /// The capacities the target's discs carry, in bytes, smallest first.
    pub disc_capacities_bytes: &'static [u64],
}

/// One delivery preset: the settings a delivery is encoded with and the
/// target it is made for.
#[derive(Debug, Clone, PartialEq)]
pub struct DeliveryPreset {
    /// The stable identifier of the preset, for persistence and interchange.
    /// An identifier carries no whitespace, dot, equals or comma, so that an
    /// override token always names exactly one preset and one field.
    pub id: String,
    /// The name of the preset as it is shown.
    pub label: String,
    /// The target the delivery is made for.
    pub target: DeliveryTarget,
    /// The container the delivery is written to.
    pub container: String,
    /// The picture the delivery encodes.
    pub video: VideoSpec,
    /// The soundtrack the delivery encodes.
    pub audio: AudioSpec,
}

impl DeliveryPreset {
    /// The shape a preset must carry before it enters the catalog. Every
    /// rule here is a floor, never a ceiling: the parts must be present and
    /// positive, and no part is capped.
    pub fn validate(&self) -> R<()> {
        if self.id.is_empty() {
            return Err("A delivery preset carries no identifier.".to_owned());
        }
        if self
            .id
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '.' | '=' | ','))
        {
            return Err(format!(
                "The preset identifier {:?} carries a character an override token cannot carry.",
                self.id
            ));
        }
        if self.label.trim().is_empty() {
            return Err(format!("The preset {} carries no name.", self.id));
        }
        if self.container.trim().is_empty() {
            return Err(format!("The preset {} carries no container.", self.id));
        }
        if self.video.codec.trim().is_empty() {
            return Err(format!("The preset {} carries no video codec.", self.id));
        }
        if self.video.width == 0 || self.video.height == 0 {
            return Err(format!("The preset {} carries no picture.", self.id));
        }
        if self.video.frame_rate.numerator == 0 || self.video.frame_rate.denominator == 0 {
            return Err(format!(
                "The frame rate of the preset {} carries a zero part.",
                self.id
            ));
        }
        if self.video.bitrate_bps == 0 {
            return Err(format!("The video rate of the preset {} carries no bits.", self.id));
        }
        if !self.video.gop_seconds.is_finite() || self.video.gop_seconds <= 0.0 {
            return Err(format!(
                "The picture group length of the preset {} is not positive.",
                self.id
            ));
        }
        if self.audio.codec.trim().is_empty() {
            return Err(format!("The preset {} carries no soundtrack codec.", self.id));
        }
        if self.audio.channels == 0 {
            return Err(format!("The soundtrack of the preset {} carries no channels.", self.id));
        }
        if self.audio.sample_rate_hz == 0 {
            return Err(format!(
                "The soundtrack of the preset {} carries no sample rate.",
                self.id
            ));
        }
        if self.audio.bitrate_bps == 0 {
            return Err(format!(
                "The soundtrack rate of the preset {} carries no bits.",
                self.id
            ));
        }
        Ok(())
    }

    /// Set one field of the preset from an override value. The field names
    /// are the paths the command line and the JSON file both carry: label,
    /// container, target, video.width, video.height, video.frame_rate,
    /// video.codec, video.bitrate_bps, video.gop_seconds, audio.codec,
    /// audio.channels, audio.sample_rate_hz and audio.bitrate_bps.
    pub fn apply_field(&mut self, field: &str, value: &str) -> R<()> {
        match field {
            "label" => self.label = parse_text(value, "name")?,
            "container" => self.container = parse_text(value, "container")?,
            "target" => self.target = DeliveryTarget::from_id(value).ok_or_else(|| {
                format!("The override names the target {value:?} which the product does not publish.")
            })?,
            "video.width" => self.video.width = parse_count(value, "picture width")?,
            "video.height" => self.video.height = parse_count(value, "picture height")?,
            "video.bitrate_bps" => self.video.bitrate_bps = parse_count(value, "video rate")?,
            "video.frame_rate" => self.video.frame_rate = FrameRate::parse(value)?,
            "video.codec" => self.video.codec = parse_text(value, "video codec")?,
            "video.gop_seconds" => {
                self.video.gop_seconds = parse_seconds(value, "picture group length")?
            }
            "audio.codec" => self.audio.codec = parse_text(value, "soundtrack codec")?,
            "audio.channels" => self.audio.channels = parse_count(value, "soundtrack channels")?,
            "audio.sample_rate_hz" => {
                self.audio.sample_rate_hz = parse_count(value, "sample rate")?
            }
            "audio.bitrate_bps" => self.audio.bitrate_bps = parse_count(value, "soundtrack rate")?,
            other => {
                return Err(format!(
                    "The override names the field {other:?} which a delivery preset does not carry."
                ))
            }
        }
        Ok(())
    }

    fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "label": self.label,
            "target": self.target.id(),
            "container": self.container,
            "video": {
                "width": self.video.width,
                "height": self.video.height,
                "frame_rate": self.video.frame_rate.to_text(),
                "codec": self.video.codec,
                "bitrate_bps": self.video.bitrate_bps,
                "gop_seconds": self.video.gop_seconds,
            },
            "audio": {
                "codec": self.audio.codec,
                "channels": self.audio.channels,
                "sample_rate_hz": self.audio.sample_rate_hz,
                "bitrate_bps": self.audio.bitrate_bps,
            },
        })
    }

    fn from_json(value: &Value) -> R<Self> {
        let video = value
            .get("video")
            .ok_or_else(|| "a preset carries no video object")?;
        let audio = value
            .get("audio")
            .ok_or_else(|| "a preset carries no audio object")?;
        let preset = Self {
            id: json_string(value, "id")?,
            label: json_string(value, "label")?,
            target: DeliveryTarget::from_id(&json_string(value, "target")?)
                .ok_or_else(|| "a preset carries the target which the product does not publish")?,
            container: json_string(value, "container")?,
            video: VideoSpec {
                width: json_u32(video, "width")?,
                height: json_u32(video, "height")?,
                frame_rate: FrameRate::parse(&json_string(video, "frame_rate")?)?,
                codec: json_string(video, "codec")?,
                bitrate_bps: json_u64(video, "bitrate_bps")?,
                gop_seconds: json_finite_f64(video, "gop_seconds")?,
            },
            audio: AudioSpec {
                codec: json_string(audio, "codec")?,
                channels: json_u32(audio, "channels")?,
                sample_rate_hz: json_u32(audio, "sample_rate_hz")?,
                bitrate_bps: json_u64(audio, "bitrate_bps")?,
            },
        };
        preset.validate()?;
        Ok(preset)
    }
}

fn json_string(value: &Value, name: &str) -> R<String> {
    value
        .get(name)
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map(str::to_owned)
        .ok_or_else(|| format!("the preset carries no {name} text"))
}

fn json_u32(value: &Value, name: &str) -> R<u32> {
    value
        .get(name)
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| format!("the preset carries no {name} count"))
}

fn json_u64(value: &Value, name: &str) -> R<u64> {
    value
        .get(name)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("the preset carries no {name} count"))
}

fn json_finite_f64(value: &Value, name: &str) -> R<f64> {
    value
        .get(name)
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite())
        .ok_or_else(|| format!("the preset carries no {name} value"))
}

fn parse_text(value: &str, field: &str) -> R<String> {
    if value.trim().is_empty() {
        return Err(format!("The override names an empty {field}."));
    }
    Ok(value.to_owned())
}

fn parse_count<T: std::str::FromStr>(value: &str, field: &str) -> R<T>
where
    T::Err: std::fmt::Display,
{
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "The override value {value:?} is not a {field} count; a count carries digits only."
        ));
    }
    value
        .parse::<T>()
        .map_err(|e| format!("The override value {value:?} is not a {field} count: {e}"))
}

fn parse_seconds(value: &str, field: &str) -> R<f64> {
    let parsed: f64 = value
        .parse()
        .map_err(|_| format!("The override value {value:?} is not a {field} value."))?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(format!(
            "The override value {value:?} is not a positive {field} value."
        ));
    }
    Ok(parsed)
}

/// The predicted size and picture group of a delivery: the bytes the video
/// and the soundtrack each carry over the program length, the total, and
/// the distance between two key frames in pictures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeliveryEstimate {
    /// The bytes the video carries over the program length.
    pub video_bytes: u64,
    /// The bytes the soundtrack carries over the program length.
    pub audio_bytes: u64,
    /// The total of the two.
    pub total_bytes: u64,
    /// The distance between two key frames, in pictures.
    pub gop_frames: u64,
    /// The program length the estimate was computed over, in seconds.
    pub duration_seconds: f64,
}

/// Predict the size and the picture group of a delivery over a program of
/// `duration_seconds` seconds.
///
/// The arithmetic is exact: each stream carries its rate over the length in
/// nanoseconds, and the bytes are the bits over eight, rounded to the nearest
/// byte. There is no artificial length ceiling, and every conversion from
/// 128-bit arithmetic into 64-bit byte counts is checked so a huge rate or
/// length is refused rather than silently wrapped.
pub fn estimate(preset: &DeliveryPreset, duration_seconds: f64) -> R<DeliveryEstimate> {
    if !duration_seconds.is_finite() || duration_seconds <= 0.0 {
        return Err(format!(
            "Unsupported program length {duration_seconds} seconds; the estimate needs a positive length."
        ));
    }
    let video_bytes = bytes_at(duration_seconds, preset.video.bitrate_bps)?;
    let audio_bytes = bytes_at(duration_seconds, preset.audio.bitrate_bps)?;
    let total_bytes = video_bytes
        .checked_add(audio_bytes)
        .ok_or_else(|| "The estimated size overflows a byte count.".to_owned())?;
    let gop_f64 = (preset.video.gop_seconds * preset.video.frame_rate.frames_per_second()).round();
    if !gop_f64.is_finite() || gop_f64 >= TWO_POW_64 {
        return Err("The picture group length overflows a frame count.".to_owned());
    }
    let gop_frames = gop_f64.max(1.0) as u64;
    Ok(DeliveryEstimate {
        video_bytes,
        audio_bytes,
        total_bytes,
        gop_frames,
        duration_seconds,
    })
}

/// The bytes one stream carries over `duration_seconds` at `bitrate_bps`,
/// rounded to the nearest byte, with checked conversion to `u64`.
fn bytes_at(duration_seconds: f64, bitrate_bps: u64) -> R<u64> {
    if bitrate_bps == 0 {
        return Ok(0);
    }
    if duration_seconds < 1e-9 {
        let approx = ((bitrate_bps as f64) * duration_seconds / 8.0).round();
        if !approx.is_finite() || approx < 0.0 || approx >= TWO_POW_64 {
            return Err("The estimated size overflows a byte count.".to_owned());
        }
        return Ok(approx as u64);
    }
    // Any whole-second count above 1.5e20 exceeds 8 * u64::MAX, so even at
    // 1 bit/s the resulting byte count overflows u64.
    const MAX_WHOLE_SECONDS: f64 = 150_000_000_000_000_000_000.0;
    let whole = duration_seconds.trunc();
    if whole > MAX_WHOLE_SECONDS {
        return Err("The estimated size overflows a byte count.".to_owned());
    }
    let frac = (duration_seconds - whole).max(0.0);
    let frac_ns = (frac * 1_000_000_000.0).round() as u128;
    let nanos = (whole as u128)
        .checked_mul(1_000_000_000)
        .and_then(|w| w.checked_add(frac_ns))
        .ok_or_else(|| "The estimated size overflows a byte count.".to_owned())?;
    let bits = (bitrate_bps as u128)
        .checked_mul(nanos)
        .ok_or_else(|| "The estimated size overflows a byte count.".to_owned())?;
    const DENOM: u128 = 8_000_000_000;
    let whole_bytes = bits / DENOM;
    let remainder = bits % DENOM;
    let rounded = whole_bytes
        .checked_add(u128::from(2 * remainder >= DENOM))
        .ok_or_else(|| "The estimated size overflows a byte count.".to_owned())?;
    u64::try_from(rounded).map_err(|_| "The estimated size overflows a byte count.".to_owned())
}

/// One compatibility finding: whether one published limit of the delivery
/// target is carried by the delivery, and the sentence that says so.
#[derive(Debug, Clone, PartialEq)]
pub struct CompatibilityCheck {
    /// The field the check reports: video bitrate, combined bitrate, picture
    /// width, picture height, frame rate, audio channels, audio bitrate,
    /// picture group or disc capacity.
    pub field: &'static str,
    /// Whether the target carries the delivery on this field.
    pub compatible: bool,
    /// The sentence that says what was measured against what the target
    /// publishes.
    pub detail: String,
}

/// The compatibility of one delivery against its target: every published
/// limit the delivery was measured against, and whether the target carries
/// the delivery as a whole.
#[derive(Debug, Clone, PartialEq)]
pub struct CompatibilityReport {
    /// The identifier of the preset the delivery carries.
    pub preset: String,
    /// Whether the target carries the delivery on every field.
    pub compatible: bool,
    /// The per-field findings, in the order the estimator measures them.
    pub checks: Vec<CompatibilityCheck>,
}

/// Measure one estimated delivery against the published limits of its
/// target.
///
/// Every check is reported, including the limits a target does not publish:
/// a file target carries any bitrate, any picture and any length, and the
/// report says so rather than omitting the field. The disc capacity check
/// measures the estimated total against the largest stock the format
/// publishes.
pub fn compatibility(preset: &DeliveryPreset, estimate: &DeliveryEstimate) -> CompatibilityReport {
    let spec = preset.target.spec();
    let target = preset.target.label();
    let mut checks: Vec<CompatibilityCheck> = Vec::new();
    let combined_bps =
        (preset.video.bitrate_bps as u128) + (preset.audio.bitrate_bps as u128);
    check_limit(
        &mut checks,
        "video bitrate",
        spec.max_video_bitrate_bps.map(u128::from),
        preset.video.bitrate_bps as u128,
        target,
        "bits per second",
    );
    check_limit(
        &mut checks,
        "combined bitrate",
        spec.max_muxed_bitrate_bps.map(u128::from),
        combined_bps,
        target,
        "bits per second",
    );
    check_limit(
        &mut checks,
        "picture width",
        spec.max_width.map(u128::from),
        preset.video.width as u128,
        target,
        "pictures",
    );
    check_limit(
        &mut checks,
        "picture height",
        spec.max_height.map(u128::from),
        preset.video.height as u128,
        target,
        "pictures",
    );
    match spec.frame_rates {
        None => checks.push(CompatibilityCheck {
            field: "frame rate",
            compatible: true,
            detail: format!("the {target} target publishes no frame rate limit"),
        }),
        Some(rates) if rates.contains(&preset.video.frame_rate) => checks.push(CompatibilityCheck {
            field: "frame rate",
            compatible: true,
            detail: format!(
                "the frame rate {} is among the rates the {target} target carries",
                preset.video.frame_rate.to_text()
            ),
        }),
        Some(rates) => {
            let list: Vec<String> = rates.iter().map(|rate| rate.to_text()).collect();
            checks.push(CompatibilityCheck {
                field: "frame rate",
                compatible: false,
                detail: format!(
                    "the frame rate {} is not among the rates the {target} target carries: {}",
                    preset.video.frame_rate.to_text(),
                    list.join(", ")
                ),
            })
        }
    }
    check_limit(
        &mut checks,
        "audio channels",
        spec.max_audio_channels.map(u128::from),
        preset.audio.channels as u128,
        target,
        "channels",
    );
    check_limit(
        &mut checks,
        "audio bitrate",
        spec.max_audio_bitrate_bps.map(u128::from),
        preset.audio.bitrate_bps as u128,
        target,
        "bits per second",
    );
    check_limit(
        &mut checks,
        "picture group",
        preset.target.max_gop_frames_for(&preset.video).map(u128::from),
        estimate.gop_frames as u128,
        target,
        "pictures",
    );
    match spec.disc_capacities_bytes.iter().max().copied() {
        None => checks.push(CompatibilityCheck {
            field: "disc capacity",
            compatible: true,
            detail: "a file target carries a program of any length".to_owned(),
        }),
        Some(largest) if estimate.total_bytes <= largest => checks.push(CompatibilityCheck {
            field: "disc capacity",
            compatible: true,
            detail: format!(
                "the estimated {} bytes fit the {largest} byte capacity the target publishes",
                estimate.total_bytes
            ),
        }),
        Some(largest) => checks.push(CompatibilityCheck {
            field: "disc capacity",
            compatible: false,
            detail: format!(
                "the estimated {} bytes exceed every capacity the target publishes, the largest being {largest} bytes",
                estimate.total_bytes
            ),
        }),
    }
    let compatible = checks.iter().all(|check| check.compatible);
    CompatibilityReport {
        preset: preset.id.clone(),
        compatible,
        checks,
    }
}

/// Record the finding of one measured limit against its published bound.
fn check_limit(
    checks: &mut Vec<CompatibilityCheck>,
    field: &'static str,
    limit: Option<u128>,
    actual: u128,
    target: &str,
    unit: &'static str,
) {
    match limit {
        None => checks.push(CompatibilityCheck {
            field,
            compatible: true,
            detail: format!("the {target} target publishes no {field} limit"),
        }),
        Some(limit) if actual <= limit => checks.push(CompatibilityCheck {
            field,
            compatible: true,
            detail: format!(
                "the {field} of {actual} {unit} sits inside the {limit} {unit} the {target} target carries"
            ),
        }),
        Some(limit) => checks.push(CompatibilityCheck {
            field,
            compatible: false,
            detail: format!(
                "the {field} of {actual} {unit} exceeds the {limit} {unit} the {target} target carries"
            ),
        }),
    }
}

/// The delivery preset catalog: the published presets and every preset the
/// runtime adds, keyed by identifier.
#[derive(Debug, Clone)]
pub struct PresetCatalog {
    presets: Vec<DeliveryPreset>,
}

impl PresetCatalog {
    /// An empty catalog carrying no presets.
    pub fn empty() -> Self {
        Self {
            presets: Vec::new(),
        }
    }

    /// The catalog the product publishes: every built-in preset, in catalog
    /// order.
    pub fn with_builtins() -> Self {
        Self {
            presets: builtins(),
        }
    }

    /// Read a complete catalog from JSON text carrying the readable format
    /// marker, replacing any built-in defaults with exactly the presets the
    /// document carries.
    pub fn from_json(text: &str) -> R<Self> {
        let mut catalog = Self::empty();
        catalog.import_json(text)?;
        Ok(catalog)
    }

    /// Every preset the catalog carries, in catalog order.
    pub fn presets(&self) -> &[DeliveryPreset] {
        &self.presets
    }

    /// The preset an identifier names, or None when the catalog carries no
    /// such preset.
    pub fn get(&self, id: &str) -> Option<&DeliveryPreset> {
        self.presets.iter().find(|preset| preset.id == id)
    }

    /// The identifier of every preset the catalog carries, in catalog order.
    pub fn ids(&self) -> Vec<&str> {
        self.presets.iter().map(|preset| preset.id.as_str()).collect()
    }

    /// Add a preset or replace the one that carries the same identifier.
    /// A preset that does not carry the shape the catalog requires is
    /// refused before the catalog changes.
    pub fn upsert(&mut self, preset: DeliveryPreset) -> R<()> {
        preset.validate()?;
        match self.presets.iter().position(|p| p.id == preset.id) {
            Some(index) => self.presets[index] = preset,
            None => self.presets.push(preset),
        }
        Ok(())
    }

    /// Take the preset an identifier names out of the catalog and hand it
    /// back. A catalog that carries no such preset is refused, and the
    /// catalog is left untouched.
    pub fn remove(&mut self, id: &str) -> R<DeliveryPreset> {
        let index = self
            .presets
            .iter()
            .position(|preset| preset.id == id)
            .ok_or_else(|| format!("The catalog carries no preset {id:?} to take out of it."))?;
        Ok(self.presets.remove(index))
    }

    /// Apply one command line override token, carried in the form
    /// `<preset>.<field>=<value>`. The override is refused, and the catalog
    /// is left untouched, when the token names no preset, no value, a field
    /// the preset does not carry or a value the field cannot hold.
    pub fn apply_override(&mut self, token: &str) -> R<()> {
        let (id, rest) = token.split_once('.').ok_or_else(|| {
            format!(
                "The override {token:?} names no preset; an override carries the form <preset>.<field>=<value>."
            )
        })?;
        let (field, value) = rest.split_once('=').ok_or_else(|| {
            format!(
                "The override {token:?} names no value; an override carries the form <preset>.<field>=<value>."
            )
        })?;
        let mut preset = self.get(id).cloned().ok_or_else(|| {
            format!("The override names the preset {id:?} which the catalog does not carry.")
        })?;
        preset.apply_field(field, value)?;
        self.upsert(preset)
    }

    /// Apply every command line override token in order. The tokens are all
    /// applied or none are: a token that is refused leaves the catalog as it
    /// was.
    pub fn apply_overrides(&mut self, tokens: &[String]) -> R<()> {
        let mut staged = self.clone();
        for token in tokens {
            staged.apply_override(token)?;
        }
        *self = staged;
        Ok(())
    }

    /// Encode the catalog as JSON carrying the readable format marker. The
    /// export names the presets and nothing that made them: no host, no
    /// user, no creation date, no path.
    pub fn export_json(&self) -> R<String> {
        let presets: Vec<Value> = self.presets.iter().map(|preset| preset.to_json()).collect();
        let document = json!({
            "format": FORMAT_MARKER,
            "presets": presets,
        });
        serde_json::to_string_pretty(&document)
            .map_err(|e| format!("encode the delivery presets: {e}"))
    }

    /// Read presets from JSON text carrying the readable format marker.
    /// Every preset the file carries is added to the catalog or replaces the
    /// one that shares its identifier, so a file extends the catalog at
    /// runtime. A file that carries no recognizable marker is refused rather
    /// than guessed at, and unknown extra fields are ignored, so a newer
    /// file still loads. Every preset is read and validated before the
    /// catalog changes, so a refused file leaves the catalog untouched.
    pub fn import_json(&mut self, text: &str) -> R<()> {
        let _ = self.import_json_counted(text)?;
        Ok(())
    }

    /// Like `import_json`, returning the number of presets loaded from the
    /// document.
    fn import_json_counted(&mut self, text: &str) -> R<usize> {
        let document: Value = serde_json::from_str(text)
            .map_err(|e| format!("parse the delivery preset file: {e}"))?;
        let format = document
            .get("format")
            .and_then(Value::as_str)
            .ok_or("the delivery preset file carries no format marker")?;
        if format != FORMAT_MARKER {
            return Err(format!(
                "the delivery preset file carries the unrecognized format marker {format:?}"
            ));
        }
        let entries = document
            .get("presets")
            .and_then(Value::as_array)
            .ok_or("the delivery preset file carries no presets array")?;
        let mut staged: Vec<DeliveryPreset> = Vec::with_capacity(entries.len());
        for (index, entry) in entries.iter().enumerate() {
            staged.push(DeliveryPreset::from_json(entry).map_err(|e| {
                format!("preset {} of the delivery preset file: {e}", index + 1)
            })?);
        }
        let imported = staged.len();
        for preset in staged {
            self.upsert(preset)?;
        }
        Ok(imported)
    }
}

/// The presets the product publishes: one per delivery category, with the
/// streaming category carrying dedicated VOD upload and live broadcast
/// profiles and the optical category carrying one preset per disc format.
///
/// The Archival Master holds a full picture at a mezzanine rate with a
/// 24-bit 5.1 soundtrack. Broadcast Mastering delivers a broadcast picture at
/// the broadcast rate with a one-second picture group and a 24-bit stereo
/// soundtrack. VOD Upload 1080p and Live Broadcast 1080p60 carry the picture,
/// the rate, the two-second picture group and the soundtrack layout for
/// video-on-demand uploads and 60 fps live streaming ingest. Web Streaming
/// delivers a network picture with a two-second picture group and a stereo
/// soundtrack. Mobile Playback delivers a small picture with a one-second
/// picture group for touch seeking and a stereo soundtrack. The DVD preset
/// delivers the picture rate, the codec and the soundtrack rate a DVD-Video
/// title carries, and the Blu-ray preset the picture rate, the codec and the
/// high-bitrate 24-bit 5.1 PCM soundtrack a Blu-ray title carries. The
/// Editing Intermediate delivers an all-intra picture: its picture group is
/// one picture at the frame rate, so every picture is a key frame.
fn builtins() -> Vec<DeliveryPreset> {
    vec![
        DeliveryPreset {
            id: "archival-master".to_owned(),
            label: "Archival Master".to_owned(),
            target: DeliveryTarget::File,
            container: "mov".to_owned(),
            video: VideoSpec {
                width: 3_840,
                height: 2_160,
                frame_rate: FrameRate::new(24, 1),
                codec: "hevc".to_owned(),
                bitrate_bps: 160_000_000,
                gop_seconds: 10.0,
            },
            audio: AudioSpec {
                codec: "pcm".to_owned(),
                channels: 6,
                sample_rate_hz: 48_000,
                // 24-bit, 48 kilohertz, five point one channels.
                bitrate_bps: 6_912_000,
            },
        },
        DeliveryPreset {
            id: "broadcast-mastering".to_owned(),
            label: "Broadcast Mastering".to_owned(),
            target: DeliveryTarget::File,
            container: "mxf".to_owned(),
            video: VideoSpec {
                width: 1_920,
                height: 1_080,
                frame_rate: FrameRate::new(25, 1),
                codec: "mpeg2".to_owned(),
                bitrate_bps: 50_000_000,
                gop_seconds: 1.0,
            },
            audio: AudioSpec {
                codec: "pcm".to_owned(),
                channels: 2,
                sample_rate_hz: 48_000,
                // 24-bit, 48 kilohertz, stereo.
                bitrate_bps: 2_304_000,
            },
        },
        DeliveryPreset {
            id: "web-streaming".to_owned(),
            label: "Web Streaming".to_owned(),
            target: DeliveryTarget::File,
            container: "mp4".to_owned(),
            video: VideoSpec {
                width: 1_920,
                height: 1_080,
                frame_rate: FrameRate::new(30, 1),
                codec: "h264".to_owned(),
                bitrate_bps: 8_000_000,
                gop_seconds: 2.0,
            },
            audio: AudioSpec {
                codec: "aac".to_owned(),
                channels: 2,
                sample_rate_hz: 48_000,
                bitrate_bps: 192_000,
            },
        },
        // Video-on-demand 1080p upload profile: 1080p30 at 8 Mbit/s,
        // two-second picture group and 384 kbit/s stereo AAC soundtrack.
        DeliveryPreset {
            id: "vod-upload-1080p".to_owned(),
            label: "VOD Upload 1080p".to_owned(),
            target: DeliveryTarget::File,
            container: "mp4".to_owned(),
            video: VideoSpec {
                width: 1_920,
                height: 1_080,
                frame_rate: FrameRate::new(30, 1),
                codec: "h264".to_owned(),
                bitrate_bps: 8_000_000,
                gop_seconds: 2.0,
            },
            audio: AudioSpec {
                codec: "aac".to_owned(),
                channels: 2,
                sample_rate_hz: 48_000,
                bitrate_bps: 384_000,
            },
        },
        // Live streaming ingest 1080p60 profile: 1080p60 at 6 Mbit/s,
        // two-second picture group for low-latency ingest buffers, and
        // 160 kbit/s stereo AAC soundtrack.
        DeliveryPreset {
            id: "live-broadcast-1080p60".to_owned(),
            label: "Live Broadcast 1080p60".to_owned(),
            target: DeliveryTarget::File,
            container: "mp4".to_owned(),
            video: VideoSpec {
                width: 1_920,
                height: 1_080,
                frame_rate: FrameRate::new(60, 1),
                codec: "h264".to_owned(),
                bitrate_bps: 6_000_000,
                gop_seconds: 2.0,
            },
            audio: AudioSpec {
                codec: "aac".to_owned(),
                channels: 2,
                sample_rate_hz: 48_000,
                bitrate_bps: 160_000,
            },
        },
        DeliveryPreset {
            id: "mobile-playback".to_owned(),
            label: "Mobile Playback".to_owned(),
            target: DeliveryTarget::File,
            container: "mp4".to_owned(),
            video: VideoSpec {
                width: 1_280,
                height: 720,
                frame_rate: FrameRate::new(30, 1),
                codec: "h264".to_owned(),
                bitrate_bps: 2_500_000,
                gop_seconds: 1.0,
            },
            audio: AudioSpec {
                codec: "aac".to_owned(),
                channels: 2,
                sample_rate_hz: 48_000,
                bitrate_bps: 128_000,
            },
        },
        DeliveryPreset {
            id: "optical-dvd".to_owned(),
            label: "Optical Disc DVD".to_owned(),
            target: DeliveryTarget::Dvd,
            container: "vob".to_owned(),
            video: VideoSpec {
                width: 720,
                height: 480,
                frame_rate: FrameRate::new(30_000, 1_001),
                codec: "mpeg2".to_owned(),
                bitrate_bps: 6_000_000,
                gop_seconds: 0.5,
            },
            audio: AudioSpec {
                codec: "ac3".to_owned(),
                channels: 6,
                sample_rate_hz: 48_000,
                bitrate_bps: 448_000,
            },
        },
        DeliveryPreset {
            id: "optical-bluray".to_owned(),
            label: "Optical Disc Blu-ray".to_owned(),
            target: DeliveryTarget::Bluray,
            container: "m2ts".to_owned(),
            video: VideoSpec {
                width: 1_920,
                height: 1_080,
                frame_rate: FrameRate::new(24_000, 1_001),
                codec: "h264".to_owned(),
                bitrate_bps: 30_000_000,
                gop_seconds: 1.0,
            },
            audio: AudioSpec {
                codec: "pcm".to_owned(),
                channels: 6,
                sample_rate_hz: 48_000,
                // 24-bit, 48 kilohertz, five point one channels: 24 * 48000 * 6.
                bitrate_bps: 6_912_000,
            },
        },
        DeliveryPreset {
            id: "editing-intermediate".to_owned(),
            label: "Editing Intermediate".to_owned(),
            target: DeliveryTarget::File,
            container: "mov".to_owned(),
            video: VideoSpec {
                width: 1_920,
                height: 1_080,
                frame_rate: FrameRate::new(25, 1),
                codec: "hevc".to_owned(),
                bitrate_bps: 100_000_000,
                // One picture at the frame rate: every picture is a key
                // frame, which is what an intermediate for the edit suite
                // carries.
                gop_seconds: 0.04,
            },
            audio: AudioSpec {
                codec: "pcm".to_owned(),
                channels: 2,
                sample_rate_hz: 48_000,
                // 24-bit, 48 kilohertz, stereo.
                bitrate_bps: 2_304_000,
            },
        },
    ]
}

/// The JSON surface of the delivery presets operation.
///
/// Every entry point - the command line, the served RPC and the operations
/// panel - carries this one request shape:
///
/// * `action`, optional and defaulting to `list`: `list` and `catalog` list
///   the catalog, `plan` estimates one preset over a program length, `add`
///   and `replace` extend or update the catalog by identifier, `remove`
///   takes a preset out of the catalog, `import` reads a catalog file into
///   the catalog and `export` carries the catalog in the shape `import`
///   reads.
/// * `overrides`, optional: the override tokens `<preset>.<field>=<value>`
///   applied to the working catalog, carried as a list of strings or as a
///   JSON text holding one.
/// * `preset`, required by `plan`, by `add` and by `replace`, and by
///   `remove`: the identifier a plan estimates, the preset an add or a
///   replace inserts, or the preset a remove takes out, carried as an object
///   or as a JSON text.
/// * `duration_seconds`, required by `plan`: the program length the estimate
///   covers.
/// * `file`, required by `import`: the path of the catalog file to read.
/// * `output` and `overwrite`, optional and read by `export`: the file the
///   catalog is written to, and the explicit consent that replaces a file
///   that already sits there.
/// * `catalog`, optional: a saved catalog carried by the settings, imported
///   over the built-in presets before the request runs. This is how the
///   runtime extension survives the request: an `add`, a `replace`, a
///   `remove` or an `import` returns the catalog it produced under
///   `catalog`, and the caller persists it so every later request loads it.
///
/// An `add` refuses an identifier the catalog already carries, a `replace`
/// refuses one it does not, and a `remove` refuses one the catalog does not
/// carry. Nothing here caps a bitrate, a frame rate or a picture size: an
/// override above a disc's published limits is carried in the catalog and
/// reported by the compatibility estimator rather than refused.
pub fn request(value: &Value) -> R<Value> {
    let action = match value.get("action") {
        None => "list",
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(
                    "The delivery preset action must not be empty; the operation carries list, catalog, plan, add, replace, remove, import and export."
                        .into(),
                );
            }
            trimmed
        }
        Some(_) => return Err("The delivery preset action must be text.".into()),
    };
    if !matches!(
        action,
        "list" | "catalog" | "plan" | "add" | "replace" | "remove" | "import" | "export"
    ) {
        return Err(format!(
            "The delivery preset action {action:?} is not carried; the operation carries list, catalog, plan, add, replace, remove, import and export."
        ));
    }
    // Load the authoritative base catalog: when a non-empty persisted catalog
    // is supplied it replaces the built-in seed so removed built-ins stay
    // removed across requests; an absent or blank catalog starts from the
    // published built-ins.
    let mut catalog = match value.get("catalog") {
        None => PresetCatalog::with_builtins(),
        Some(Value::String(text)) if text.trim().is_empty() => PresetCatalog::with_builtins(),
        Some(Value::String(text)) => PresetCatalog::from_json(text)?,
        Some(Value::Object(_)) => {
            let text = serde_json::to_string(&value["catalog"])
                .map_err(|e| format!("The saved catalog cannot be encoded: {e}"))?;
            PresetCatalog::from_json(&text)?
        }
        Some(_) => return Err("The saved catalog carries neither text nor an object".into()),
    };
    let tokens = match value.get("overrides") {
        None => Vec::new(),
        Some(tokens) => override_tokens(tokens)?,
    };
    // Apply transient overrides only to read/view/plan/export actions so write
    // actions never permanently bake transient overrides into the persisted
    // base catalog.
    if matches!(action, "list" | "catalog" | "plan" | "export") && !tokens.is_empty() {
        catalog.apply_overrides(&tokens)?;
    }
    match action {
        "list" | "catalog" => Ok(json!({
            "format": FORMAT_MARKER,
            "count": catalog.ids().len(),
            "ids": catalog.ids(),
            "presets": catalog.presets().iter().map(DeliveryPreset::to_json).collect::<Vec<_>>(),
        })),
        "export" => {
            let overwrite = match value.get("overwrite") {
                None => false,
                Some(Value::Bool(flag)) => *flag,
                Some(_) => {
                    return Err("The export overwrite flag must be a boolean true or false.".into());
                }
            };
            let output = match value.get("output") {
                None => None,
                Some(Value::String(text)) => {
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        None
                    } else {
                        Some(trimmed)
                    }
                }
                Some(_) => return Err("The export output path must be text.".into()),
            };
            let text = catalog.export_json()?;
            match output {
                None => Ok(json!({
                    "format": FORMAT_MARKER,
                    "action": "export",
                    "count": catalog.ids().len(),
                    "bytes": text.len(),
                    "catalog": text,
                })),
                Some(output) => {
                    let written = write_export(output, overwrite, &text)?;
                    Ok(json!({
                        "format": FORMAT_MARKER,
                        "action": "export",
                        "count": catalog.ids().len(),
                        "output": written,
                        "bytes": text.len(),
                    }))
                }
            }
        }
        "plan" => {
            let id = value
                .get("preset")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or("A plan names the preset it estimates")?;
            let preset = catalog
                .get(id)
                .cloned()
                .ok_or_else(|| format!("The catalog carries no preset {id:?}"))?;
            let duration = value
                .get("duration_seconds")
                .and_then(Value::as_f64)
                .ok_or("A plan names the program length it estimates in duration seconds")?;
            let estimate = estimate(&preset, duration)?;
            let report = compatibility(&preset, &estimate);
            Ok(json!({
                "format": FORMAT_MARKER,
                "action": "plan",
                "preset": preset.to_json(),
                "estimate": {
                    "video_bytes": estimate.video_bytes,
                    "audio_bytes": estimate.audio_bytes,
                    "total_bytes": estimate.total_bytes,
                    "gop_frames": estimate.gop_frames,
                    "duration_seconds": estimate.duration_seconds,
                },
                "compatibility": {
                    "preset": report.preset,
                    "compatible": report.compatible,
                    "checks": report
                        .checks
                        .iter()
                        .map(|check| json!({
                            "field": check.field,
                            "compatible": check.compatible,
                            "detail": check.detail,
                        }))
                        .collect::<Vec<_>>(),
                },
            }))
        }
        "add" | "replace" => {
            let document = preset_document(
                value.get("preset").ok_or(if action == "add" {
                    "An add carries the preset it inserts"
                } else {
                    "A replace carries the preset it updates"
                })?,
            )?;
            let preset = DeliveryPreset::from_json(&document)?;
            let carried = catalog.get(&preset.id).is_some();
            if action == "add" && carried {
                return Err(format!(
                    "The catalog already carries the preset {:?}; replace it to update it.",
                    preset.id
                ));
            }
            if action == "replace" && !carried {
                return Err(format!(
                    "The catalog carries no preset {:?}; add it to insert it.",
                    preset.id
                ));
            }
            catalog.upsert(preset.clone())?;
            Ok(json!({
                "format": FORMAT_MARKER,
                "action": action,
                "preset": preset.to_json(),
                "count": catalog.ids().len(),
                "catalog": catalog.export_json()?,
            }))
        }
        "remove" => {
            let id = value
                .get("preset")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or("A remove names the preset it takes out of the catalog")?;
            let removed = catalog.remove(id)?;
            Ok(json!({
                "format": FORMAT_MARKER,
                "action": "remove",
                "preset": removed.to_json(),
                "count": catalog.ids().len(),
                "catalog": catalog.export_json()?,
            }))
        }
        "import" => {
            let path = value
                .get("file")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|path| !path.is_empty())
                .ok_or("An import names the catalog file it reads")?;
            let text = read_import(path)?;
            let before = catalog.ids().len();
            let imported = catalog.import_json_counted(&text)?;
            Ok(json!({
                "format": FORMAT_MARKER,
                "action": "import",
                "file": path,
                "imported": imported,
                "count_before": before,
                "count": catalog.ids().len(),
                "catalog": catalog.export_json()?,
            }))
        }
        _ => Err(format!("The delivery preset action {action:?} is not carried.")),
    }
}

/// The override tokens a request carries, as a list of strings or as a JSON
/// text holding one. Empty or whitespace-only text carries no overrides.
fn override_tokens(value: &Value) -> R<Vec<String>> {
    let items = match value {
        Value::Array(items) => items.clone(),
        Value::String(text) => {
            if text.trim().is_empty() {
                return Ok(Vec::new());
            }
            match serde_json::from_str::<Value>(text)
                .map_err(|e| format!("The override list is not JSON: {e}"))?
            {
                Value::Array(items) => items,
                _ => return Err("The override list carries no array of tokens".into()),
            }
        }
        _ => return Err("The overrides carry a list of preset override tokens".into()),
    };
    items
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "An override token carries no text".to_owned())
        })
        .collect()
}

/// Validate one override token's syntax, preset identifier, field name, and
/// field value without requiring the target preset identifier to exist in the
/// built-in catalog (so overrides targeting custom runtime presets remain valid).
fn validate_override_token(token: &str) -> R<()> {
    let (id, rest) = token.split_once('.').ok_or_else(|| {
        format!(
            "The override {token:?} names no preset; an override carries the form <preset>.<field>=<value>."
        )
    })?;
    let (field, value) = rest.split_once('=').ok_or_else(|| {
        format!(
            "The override {token:?} names no value; an override carries the form <preset>.<field>=<value>."
        )
    })?;
    if id.is_empty()
        || id
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '.' | '=' | ','))
    {
        return Err(format!(
            "The override {token:?} carries an invalid preset identifier {id:?}."
        ));
    }
    let mut probe = builtins()
        .into_iter()
        .next()
        .expect("built-in delivery presets are non-empty");
    probe.id = id.to_owned();
    probe.apply_field(field, value)?;
    probe.validate()
}

/// Validate one saved operation defaults map against the `delivery_presets`
/// saved-defaults allowlist and value parsers.
///
/// Any key outside [`SAVED_DEFAULT_FIELDS`], any null value, any malformed
/// catalog JSON, any malformed override token list or token, or any
/// non-positive / non-finite `duration_seconds` is refused before it can be
/// written to `studio.json` or break later runs. Empty/blank `catalog` and
/// `overrides` strings remain valid reset-to-default values.
pub fn validate_defaults(values: &serde_json::Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "delivery_presets: Unknown delivery_presets field {key:?}"
            ));
        }
        if value.is_null() {
            return Err(format!(
                "delivery_presets: saved default `{key}` cannot be null"
            ));
        }
    }
    let parsed_catalog = match values.get("catalog") {
        None => None,
        Some(Value::String(text)) if text.trim().is_empty() => None,
        Some(Value::String(text)) => {
            Some(PresetCatalog::from_json(text).map_err(|e| format!("delivery_presets: {e}"))?)
        }
        Some(Value::Object(_)) => {
            let text = serde_json::to_string(&values["catalog"]).map_err(|e| {
                format!("delivery_presets: The saved catalog cannot be encoded: {e}")
            })?;
            Some(PresetCatalog::from_json(&text).map_err(|e| format!("delivery_presets: {e}"))?)
        }
        Some(_) => {
            return Err(
                "delivery_presets: The saved catalog carries neither text nor an object".into(),
            );
        }
    };
    if let Some(overrides_val) = values.get("overrides") {
        let tokens =
            override_tokens(overrides_val).map_err(|e| format!("delivery_presets: {e}"))?;
        for token in &tokens {
            validate_override_token(token).map_err(|e| format!("delivery_presets: {e}"))?;
        }
        if let Some(mut catalog) = parsed_catalog {
            catalog
                .apply_overrides(&tokens)
                .map_err(|e| format!("delivery_presets: {e}"))?;
        }
    }
    if let Some(duration_val) = values.get("duration_seconds") {
        match duration_val.as_f64() {
            Some(d) if d.is_finite() && d > 0.0 => {}
            _ => {
                return Err(
                    "delivery_presets: duration_seconds must be a positive finite number".into(),
                );
            }
        }
    }
    Ok(())
}

/// Validate one saved `delivery_presets` whole-JSON defaults string.
pub fn validate_defaults_json(text: &str) -> R<()> {
    let values = serde_json::from_str::<serde_json::Map<String, Value>>(text)
        .map_err(|e| format!("delivery_presets: {e}"))?;
    validate_defaults(&values)
}

/// Validate one dotted `delivery_presets.<field>` setting value using the
/// exact same [`validate_defaults`] rules enforced on whole-JSON saved
/// defaults.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut single = serde_json::Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// The preset a request carries, as an object or as a JSON text holding one.
fn preset_document(value: &Value) -> R<Value> {
    match value {
        Value::Object(_) => Ok(value.clone()),
        Value::String(text) => {
            let parsed: Value = serde_json::from_str(text)
                .map_err(|e| format!("The preset is not JSON: {e}"))?;
            if parsed.is_object() {
                Ok(parsed)
            } else {
                Err("The preset text carries no object".into())
            }
        }
        _ => Err("The preset carries a JSON object or a JSON text".into()),
    }
}

/// Read a catalog JSON file from `input` safely: reject parent segments,
/// symlinks, directories, FIFOs/devices, and files exceeding `MAX_IMPORT_BYTES`.
fn read_import(input: &str) -> R<String> {
    use std::io::Read;
    let path = std::path::Path::new(input);
    if path.as_os_str().is_empty() {
        return Err("An import names the catalog file it reads.".to_owned());
    }
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(format!(
            "The import path {input:?} carries a parent segment; an import names one file."
        ));
    }
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("The catalog file {input:?} cannot be read: {e}"))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "The catalog file {input:?} is a symbolic link and cannot be imported."
        ));
    }
    if !meta.file_type().is_file() {
        return Err(format!(
            "The catalog file {input:?} is not a regular file and cannot be imported."
        ));
    }
    if meta.len() > MAX_IMPORT_BYTES {
        return Err(format!(
            "The catalog file {input:?} exceeds the {MAX_IMPORT_BYTES} byte import limit."
        ));
    }
    let file = std::fs::File::open(path)
        .map_err(|e| format!("The catalog file {input:?} cannot be read: {e}"))?;
    let opened_meta = file
        .metadata()
        .map_err(|e| format!("The catalog file {input:?} cannot be read: {e}"))?;
    if !opened_meta.file_type().is_file() {
        return Err(format!(
            "The catalog file {input:?} is not a regular file and cannot be imported."
        ));
    }
    let mut buf = Vec::with_capacity((opened_meta.len().min(MAX_IMPORT_BYTES)) as usize);
    file.take(MAX_IMPORT_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("The catalog file {input:?} cannot be read: {e}"))?;
    if (buf.len() as u64) > MAX_IMPORT_BYTES {
        return Err(format!(
            "The catalog file {input:?} exceeds the {MAX_IMPORT_BYTES} byte import limit."
        ));
    }
    String::from_utf8(buf)
        .map_err(|e| format!("The catalog file {input:?} is not valid UTF-8: {e}"))
}

/// Create a unique sibling temporary file next to `path`, write `text`, and
/// flush it to durable storage before returning the temporary path.
fn write_sibling_temp(path: &std::path::Path, output: &str, text: &str) -> R<std::path::PathBuf> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .unwrap_or("catalog");
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{stem}.tmp-{pid}-{seq}"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut file) => {
                if let Err(e) = file.write_all(text.as_bytes()).and_then(|()| file.sync_all()) {
                    drop(file);
                    let _ = std::fs::remove_file(&candidate);
                    return Err(format!("The export file {output:?} cannot be written: {e}"));
                }
                return Ok(candidate);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "The export file {output:?} cannot be written: {e}"
                ));
            }
        }
    }
    Err(format!(
        "The export file {output:?} cannot allocate a temporary file."
    ))
}

/// Validate that `path` is safe to write: always refuse symlinks, directories,
/// and non-regular files regardless of `overwrite`, and refuse existing files
/// when `!overwrite`.
fn verify_export_target(path: &std::path::Path, output: &str, overwrite: bool) -> R<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "The export path {output:?} already holds a symbolic link and cannot be overwritten."
                ));
            }
            if meta.is_dir() || !meta.file_type().is_file() {
                return Err(format!(
                    "The export path {output:?} already holds a directory or special file and cannot be overwritten."
                ));
            }
            if !overwrite {
                return Err(format!(
                    "The export path {output:?} already holds a file; supply an explicit overwrite to replace it."
                ));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "The export path {output:?} cannot be inspected: {e}"
        )),
    }
}

/// Write the catalog text to `output` atomically without ever following a
/// symbolic link or clobbering a directory or special file.
///
/// A path carrying a `..` segment is refused outright. Symbolic links,
/// directories, and special files are always refused regardless of
/// `overwrite`. When `!overwrite`, creation is atomic and refuses an existing
/// file without a TOCTOU race. When `overwrite` is true, data is written and
/// synced to a sibling temporary file before being atomically renamed over the
/// verified regular file.
fn write_export(output: &str, overwrite: bool, text: &str) -> R<String> {
    let path = std::path::Path::new(output);
    if path.as_os_str().is_empty() {
        return Err("An export names the file it writes.".to_owned());
    }
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(format!(
            "The export path {output:?} carries a parent segment; an export names one file."
        ));
    }
    verify_export_target(path, output, overwrite)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("The export directory {} cannot be created: {e}", parent.display())
            })?;
        }
    }
    if !overwrite {
        #[cfg(unix)]
        {
            let tmp = write_sibling_temp(path, output, text)?;
            let link_result = std::fs::hard_link(&tmp, path);
            let _ = std::fs::remove_file(&tmp);
            match link_result {
                Ok(()) => {
                    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                        if let Ok(dir) = std::fs::File::open(parent) {
                            let _ = dir.sync_all();
                        }
                    }
                    return Ok(output.to_owned());
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    return Err(format!(
                        "The export path {output:?} already holds a file, a link or a directory; supply an explicit overwrite to replace it."
                    ));
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::Unsupported | std::io::ErrorKind::PermissionDenied
                    ) =>
                {
                    // Fallback for filesystems that do not support hard links:
                    // create_new(true) uses O_CREAT | O_EXCL and never follows symlinks.
                }
                Err(e) => {
                    return Err(format!(
                        "The export file {output:?} cannot be written: {e}"
                    ));
                }
            }
        }
        use std::io::Write;
        let mut file = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(format!(
                    "The export path {output:?} already holds a file, a link or a directory; supply an explicit overwrite to replace it."
                ));
            }
            Err(e) => {
                return Err(format!(
                    "The export file {output:?} cannot be written: {e}"
                ));
            }
        };
        file.write_all(text.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|e| format!("The export file {output:?} cannot be written: {e}"))?;
        return Ok(output.to_owned());
    }

    let tmp = write_sibling_temp(path, output, text)?;
    if let Err(err) = verify_export_target(path, output, true) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "The export file {output:?} cannot be written: {e}"
        ));
    }
    #[cfg(unix)]
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Ok(dir) = std::fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(output.to_owned())
}
